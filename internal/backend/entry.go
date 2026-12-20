package backend

import (
	"fmt"
	"maps"
	"math/big"
	"slices"
	"strings"

	"hilang/internal/core"
)

// The entry ABI (choices.md C18). The program's entry takes
//
//   - nothing;
//   - Int or Nat parameters (an untyped one is Int), refined or not:
//     parameter i is command-line argument i+1 in decimal (an optional
//     '-', then digits), 0 when absent; any other text, a negative Nat,
//     or a value its refinement does not admit exits with
//     argumentExitCode, and a value outside Int exits with
//     overflowExitCode; or
//   - one `Array String` (the cheapest form: one block of words, O(1)
//     access) or one `List String`: the command-line arguments after the
//     program name, each copied once from the initial stack into the
//     arena;
//
// and its result is the exit status: `Result e a` exits with Ok's value
// when a is Int or Nat and 0 otherwise, and an Err writes a String error
// and a newline to standard error and exits 1, exits with an Int or Nat
// error's value, or exits 1; a result whose word holds no address (Int,
// Nat, Bool, Char, Float, an enumeration, …: statusWord) is the status;
// Unit and every other result (strings, arrays, boxed data, closures)
// exit 0, since their word is an address, which differs between targets.
// Every exit writes the pending standard output first.

// argumentExitCode is the exit status of a command-line argument the
// entry's parameter type does not admit (EX_USAGE).
const argumentExitCode = 64

// EntryShape is how the entry receives its arguments and reports its
// result.
type EntryShape struct {
	// Ints lists the Int (false) and Nat (true) parameters; Args is set
	// for one `Array String` ("array") or `List String` ("list", with its
	// constructors) parameter instead.
	Ints      []bool
	Args      string
	Nil, Cons string
	// Checks are the refinements of the Int and Nat parameters, checked
	// on the parsed arguments before the call.
	Checks []*entryFormula
	// Result is the result's kind: "" when its word is the status,
	// "zero" when the program exits 0, or "result" with Ok and Err the
	// constructors, OkWord whether Ok's value is the status and ErrKind
	// "string", "word" or "".
	Result  string
	Ok, Err string
	OkWord  bool
	ErrKind string
	// Context is the std::bpf context type of an eBPF program's entry,
	// its only parameter (bpf_program.go).
	Context string
}

// entryFormula is a parameter refinement compiled for the entry wrapper.
// An atom is Σ cᵢ·argᵢ + k ⋈ 0 (terms, k, comp), evaluated exactly in
// 128-bit two's complement: entryRefinement admits an atom only when
// Σ|cᵢ|·2^63 + |k| < 2^127, which bounds its value for all word
// arguments.
type entryFormula struct {
	kind  core.LogicOp
	args  []*entryFormula
	terms []entryTerm
	k     [2]uint64 // low, high word
	comp  core.CompOp
}

// entryTerm is cᵢ·argᵢ: arg indexes the Int/Nat arguments.
type entryTerm struct {
	arg int
	c   int64
}

// entryRefinement compiles formula f, the refinement of Int/Nat argument
// self with binder name binder; args maps the names of the entry's Int
// and Nat parameters to their argument index.
func entryRefinement(f *core.Formula, binder string, self int, args map[string]int) (*entryFormula, error) {
	if f == nil {
		return &entryFormula{kind: core.FormTrue}, nil
	}
	switch f.Kind {
	case core.FormTrue, core.FormFalse:
		return &entryFormula{kind: f.Kind}, nil
	case core.FormAnd, core.FormOr, core.FormNot:
		out := &entryFormula{kind: f.Kind}
		for _, a := range f.Args {
			c, err := entryRefinement(a, binder, self, args)
			if err != nil {
				return nil, err
			}
			out.args = append(out.args, c)
		}
		return out, nil
	case core.FormAtom:
	default:
		return nil, fmt.Errorf("%s is quantified; a refinement checked at the entry is quantifier-free", f)
	}
	coeffs := map[int]*big.Int{}
	k := new(big.Int)
	side := func(l *core.LinExpr, sign int64) error {
		if l == nil {
			return nil
		}
		if len(l.Terms) > 0 {
			return fmt.Errorf("%s applies a function; a refinement checked at the entry is linear over the Int and Nat arguments", f)
		}
		k.Add(k, new(big.Int).Mul(big.NewInt(l.Const), big.NewInt(sign)))
		for name, c := range l.Coeff {
			if c == 0 {
				continue
			}
			i, ok := args[name]
			if name == binder {
				i, ok = self, true
			}
			if !ok {
				return fmt.Errorf("%s names %s, which is not an Int or Nat argument of the entry", f, name)
			}
			if coeffs[i] == nil {
				coeffs[i] = new(big.Int)
			}
			coeffs[i].Add(coeffs[i], new(big.Int).Mul(big.NewInt(c), big.NewInt(sign)))
		}
		return nil
	}
	if err := side(f.Left, 1); err != nil {
		return nil, err
	}
	if err := side(f.Right, -1); err != nil {
		return nil, err
	}
	out := &entryFormula{kind: core.FormAtom, comp: f.Comp}
	bound := new(big.Int).Abs(k)
	for _, i := range slices.Sorted(maps.Keys(coeffs)) {
		c := coeffs[i]
		if c.Sign() == 0 {
			continue
		}
		if !c.IsInt64() {
			return nil, fmt.Errorf("%s has a coefficient outside Int", f)
		}
		out.terms = append(out.terms, entryTerm{arg: i, c: c.Int64()})
		bound.Add(bound, new(big.Int).Lsh(new(big.Int).Abs(c), 63))
	}
	if bound.Cmp(new(big.Int).Lsh(big.NewInt(1), 127)) >= 0 {
		return nil, fmt.Errorf("%s may exceed 128 bits; a refinement checked at the entry stays within them", f)
	}
	word := new(big.Int).Lsh(big.NewInt(1), 64)
	twos := new(big.Int).Mod(k, new(big.Int).Lsh(big.NewInt(1), 128))
	out.k[0] = new(big.Int).Mod(twos, word).Uint64()
	out.k[1] = new(big.Int).Rsh(twos, 64).Uint64()
	return out, nil
}

// unwrapType strips computation, grade and multiplicity wrappers.
func unwrapType(t *core.Term) *core.Term {
	for t != nil && (t.Kind == core.KComputation || t.Kind == core.KGradeAnn || t.Kind == core.KMult) && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t
}

// baseType is t without wrappers and refinements.
func baseType(t *core.Term) *core.Term {
	t = unwrapType(t)
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = unwrapType(t.Args[0])
	}
	return t
}

func isCon(t *core.Term, name string, args int) bool {
	return t != nil && t.Kind == core.KCon && t.Name == name && len(t.Args) == args
}

// isWordInt reports an Int or Nat type, refined or not.
func isWordInt(t *core.Term) bool {
	t = baseType(t)
	return isCon(t, "Int", 0) || isCon(t, "Nat", 0)
}

// dataType is the declaration of the data type t names when it is an
// instance of the library type base (`std::list::List String`, or its
// monomorphized `std::list::List%String`), with its constructors' field
// types: before monomorphization instantiated by t's arguments.
func dataType(md core.ModuleData, t *core.Term, base string) (map[string][]*core.Term, bool) {
	if t == nil || t.Kind != core.KCon {
		return nil, false
	}
	if head, _, _ := strings.Cut(t.Name, "%"); head != base {
		return nil, false
	}
	_, ctors, ok := dataDecl(md, t)
	return ctors, ok
}

// dataDecl is the declaration of the data type t names, with its
// constructors' field types: before monomorphization instantiated by t's
// arguments.
func dataDecl(md core.ModuleData, t *core.Term) (*core.Decl, map[string][]*core.Term, bool) {
	if t == nil || t.Kind != core.KCon {
		return nil, nil, false
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "data" || d.Name != t.Name {
			continue
		}
		if len(d.Params) != len(t.Args) {
			return nil, nil, false
		}
		ctors := map[string][]*core.Term{}
		for _, c := range d.Ctors {
			fields, _ := ctorFields(c.Type)
			// Before monomorphization a constructor first binds the
			// type's parameters (erased).
			if len(fields) < len(d.Params) {
				return nil, nil, false
			}
			fields = slices.Clone(fields[len(d.Params):])
			for k, f := range fields {
				for j, p := range d.Params {
					if f.Kind == core.KVar && p != nil && f.Name == p.Name {
						fields[k] = t.Args[j]
					}
				}
			}
			ctors[c.Name] = fields
		}
		return d, ctors, true
	}
	return nil, nil, false
}

// statusWord reports whether a value of type t is a word that holds no
// address, so the same on every target: Int, Nat, Bool, Char, a file
// descriptor or Float (its bits), and data that buildDataLayout makes
// such a word: an enumeration's tag, a packed word of Int fields, and an
// unboxed or sentinel constructor's field when that is one.
func statusWord(md core.ModuleData, t *core.Term, depth int) bool {
	t = baseType(t)
	if t == nil || t.Kind != core.KCon || depth > maxLowerDepth {
		return false
	}
	switch t.Name {
	case "Int", "Nat", "Bool", "Char", "FD", "Float":
		return len(t.Args) == 0
	}
	d, ctors, ok := dataDecl(md, t)
	if !ok || len(ctors) == 0 {
		return false
	}
	hint, err := core.ReprOf(d)
	if err != nil {
		return false
	}
	if hint != nil && hint.Kind == "packed" {
		return true
	}
	var payload []*core.Term
	for _, fields := range ctors {
		payload = append(payload, fields...)
	}
	switch {
	case len(payload) == 0:
		return true
	case hint != nil && hint.Kind == "sentinel", len(ctors) == 1 && len(payload) == 1, hint != nil && hint.Kind == "unboxed":
		return len(payload) == 1 && statusWord(md, payload[0], depth+1)
	}
	return false
}

// ctorNamed is the constructor of ctors whose name, without its
// monomorphization suffix, is name.
func ctorNamed(ctors map[string][]*core.Term, name string) (string, []*core.Term, bool) {
	for c, fields := range ctors {
		if head, _, _ := strings.Cut(c, "%"); head == name {
			return c, fields, true
		}
	}
	return "", nil, false
}

// EntryShapeOf checks that d, a function of md, can be the program's
// entry and returns how it is called.
func EntryShapeOf(d *core.Decl, md core.ModuleData) (EntryShape, error) {
	var s EntryShape
	ints := map[string]int{}
	var words []*core.Binding
	for i, p := range d.Params {
		if p == nil {
			return s, fmt.Errorf("entry %s: parameter %d has no type", d.Name, i+1)
		}
		t := unwrapType(p.Type)
		switch base := baseType(p.Type); {
		case t != nil && t.Kind == core.KCap:
			// A capability the platform grants (cap<SBI>): it has no
			// runtime value, and cap-strip removes the parameter.
			continue
		case bpfIsContext(base):
			// The context of an eBPF program (std::bpf): the kernel passes
			// it in r1, and its type is the program type.
			if len(d.Params) != 1 {
				return s, fmt.Errorf("entry %s: the eBPF context %s is the entry's only parameter", d.Name, p.Name)
			}
			s.Context = base.Name
			continue
		case t == nil, isCon(base, "Int", 0), isCon(base, "Nat", 0):
			// An untyped parameter is a word, as classOf has it.
			ints[p.Name] = len(s.Ints)
			s.Ints = append(s.Ints, isCon(base, "Nat", 0))
			words = append(words, p)
			continue
		}
		if isCon(t, "Array", 1) && isCon(baseType(t.Args[0]), "String", 0) && len(d.Params) == 1 {
			s.Args = "array"
			continue
		}
		if ctors, ok := dataType(md, t, "std::list::List"); ok && len(d.Params) == 1 {
			nilCtor, nilFields, okNil := ctorNamed(ctors, "std::list::Nil")
			cons, fields, okCons := ctorNamed(ctors, "std::list::Cons")
			if okNil && okCons && len(nilFields) == 0 && len(fields) == 2 && isCon(baseType(fields[0]), "String", 0) {
				s.Args, s.Nil, s.Cons = "list", nilCtor, cons
				continue
			}
		}
		return s, fmt.Errorf("entry %s: parameter %s has type %v; an entry takes Int or Nat arguments, refined or not, or one Array String or List String", d.Name, p.Name, p.Type)
	}
	// Every argument is parsed before any refinement is checked, so a
	// refinement may name any Int or Nat parameter.
	for i, p := range words {
		for t := unwrapType(p.Type); t != nil && t.Kind == core.KRefine && len(t.Args) > 0; t = unwrapType(t.Args[0]) {
			f, err := entryRefinement(t.Formula, t.Name, i, ints)
			if err != nil {
				return s, fmt.Errorf("entry %s: parameter %s: the refinement %v", d.Name, p.Name, err)
			}
			s.Checks = append(s.Checks, f)
		}
	}
	r := baseType(d.Result)
	if isCon(r, "Unit", 0) {
		s.Result = "zero"
		return s, nil
	}
	if ctors, ok := dataType(md, r, "std::result::Result"); ok {
		ok1, okFields, found1 := ctorNamed(ctors, "std::result::Ok")
		err, errFields, found2 := ctorNamed(ctors, "std::result::Err")
		if found1 && found2 && len(okFields) == 1 && len(errFields) == 1 {
			s.Result, s.Ok, s.Err = "result", ok1, err
			s.OkWord = isWordInt(okFields[0])
			switch e := baseType(errFields[0]); {
			case isCon(e, "String", 0):
				s.ErrKind = "string"
			case isWordInt(e):
				s.ErrKind = "word"
			}
			return s, nil
		}
	}
	// An untyped result is a word, as an untyped parameter is (classOf).
	if d.Result != nil && !statusWord(md, d.Result, 0) {
		s.Result = "zero"
	}
	return s, nil
}

// checkArguments exits with argumentExitCode unless every refinement of
// the parsed Int and Nat arguments args holds.
func (b *builder) checkArguments(shape EntryShape, args []Value) {
	for _, f := range shape.Checks {
		b.argumentUnless(CondNe, b.holds(f, args), immValue(0))
	}
}

// holds evaluates f on args to 1 or 0. An atom's Σ cᵢ·argᵢ + k is
// accumulated in a (low, high) pair of words: each product is exact
// (OpMul, OpMulHi), the carry out of the low words is their unsigned
// comparison, made signed by flipping the sign bits.
func (b *builder) holds(f *entryFormula, args []Value) Value {
	not := func(v Value) Value { return b.op(OpXor, v, immValue(1)) }
	switch f.kind {
	case core.FormTrue:
		return immValue(1)
	case core.FormFalse:
		return immValue(0)
	case core.FormNot:
		return not(b.holds(f.args[0], args))
	case core.FormAnd, core.FormOr:
		op := OpAnd
		if f.kind == core.FormOr {
			op = OpOr
		}
		v := b.holds(f.args[0], args)
		for _, a := range f.args[1:] {
			v = b.op(op, v, b.holds(a, args))
		}
		return v
	}
	const sign = uint64(1) << 63
	lo, hi := immValue(f.k[0]), immValue(f.k[1])
	for _, t := range f.terms {
		c := immValue(uint64(t.c))
		plo, phi := b.op(OpMul, args[t.arg], c), b.op(OpMulHi, args[t.arg], c)
		sum := b.op(OpAdd, lo, plo)
		carry := b.op(OpSetLt, b.op(OpXor, sum, immValue(sign)), b.op(OpXor, plo, immValue(sign)))
		lo, hi = sum, b.op(OpAdd, b.op(OpAdd, hi, phi), carry)
	}
	negative := b.op(OpSetLt, hi, immValue(0))
	zero := b.op(OpSetEq, b.op(OpOr, hi, lo), immValue(0))
	switch f.comp {
	case core.CompLt:
		return negative
	case core.CompLe:
		return b.op(OpOr, negative, zero)
	case core.CompEq:
		return zero
	case core.CompNe:
		return not(zero)
	case core.CompGe:
		return not(negative)
	}
	return not(b.op(OpOr, negative, zero))
}

// constantExit ends the entry with its known constant status, after the
// arguments were parsed and checked: their malformed or inadmissible
// values exit with argumentExitCode whatever the body computes. It
// reports whether the status was known.
func (b *builder) constantExit(shape EntryShape) bool {
	if b.facts.Constant == nil || shape.Result == "result" {
		return false
	}
	status := *b.facts.Constant
	if shape.Result == "zero" {
		status = 0
	}
	b.current().Term = Term{Kind: TermExit, Value: immValue(status)}
	return true
}

// buildEntryWrapper builds the program entry: it obtains the arguments,
// calls the worker and exits with the status the result gives.
func buildEntryWrapper(d *core.Decl, shape EntryShape, worker string, facts Facts, layout *dataLayout, target Target) (Function, error) {
	b := newBuilder(d.Name, nil, facts)
	b.data = layout
	var args []Value
	switch {
	case target == BPF && shape.Args != "":
		return Function{}, limitf(CapArgv, "backend: eBPF programs receive a context pointer, not command-line arguments")
	case target == BPF:
		// No argument vector: every Int/Nat argument reads as absent (0).
		for range shape.Ints {
			args = append(args, immValue(0))
		}
		args = append(args, b.bpfContextArgs(shape)...)
	case shape.Context != "":
		return Function{}, limitf(CapBPFContext, "backend: entry %s takes the context of an eBPF program (%s); it runs only on bpfel-unknown-none", d.Name, shape.Context)
	case len(shape.Ints) > 0 || shape.Args != "":
		block := b.newVReg()
		b.emit(OpArgv, block, Value{}, Value{})
		for i, nat := range shape.Ints {
			args = append(args, b.intArgument(block, i, nat))
		}
		switch shape.Args {
		case "array":
			args = append(args, b.argumentArray(block))
		case "list":
			list, err := b.argumentList(block, shape)
			if err != nil {
				return Function{}, err
			}
			args = append(args, list)
		}
	}
	b.checkArguments(shape, args)
	if b.constantExit(shape) {
		return *b.fn, nil
	}
	if len(shape.Ints) == 1 && d.Body != nil && d.Body.Kind == core.KVar &&
		d.Params[0] != nil && d.Body.Name == d.Params[0].Name {
		b.programExit(args[0])
		return *b.fn, nil
	}
	result := b.newVReg()
	b.emitCall(result, worker, args)
	switch shape.Result {
	case "zero":
		b.programExit(immValue(0))
	case "result":
		failed := b.addBlock("entry_error")
		b.testCtor(shape.Ok, result, failed)
		status := Value(immValue(0))
		if shape.OkWord {
			status = b.field(shape.Ok, result, 0)
		}
		b.programExit(status)
		b.enter(failed)
		switch shape.ErrKind {
		case "string":
			b.programExit(immValue(1), b.field(shape.Err, result, 0), b.stringLiteral("\n"))
		case "word":
			b.programExit(b.field(shape.Err, result, 0))
		default:
			b.programExit(immValue(1))
		}
	default:
		b.programExit(result)
	}
	return *b.fn, nil
}

// intArgument parses command-line argument i+1 of the argument block
// (OpArgv): 0 when absent, an optional '-' and at least one digit
// otherwise. The digits accumulate negatively, so MinInt64 parses.
func (b *builder) intArgument(block Value, i int, nat bool) Value {
	argc := b.newVReg()
	b.emit(OpLoad, argc, block, immValue(0))
	present, absent := b.branch(CondGt, argc, immValue(uint64(i+1)), "arg_present", "arg_absent")
	join := b.addBlock("arg_parsed")
	b.enter(absent)
	b.current().Term = Term{Kind: TermBranch, Then: join}

	b.enter(present)
	p, first, minus := b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpLoad, p, block, immValue(uint64(i+2)))
	b.emit(OpLoadByte, first, p, immValue(0))
	b.emit(OpSetEq, minus, first, immValue('-'))
	// The digits start after the sign: at minus.
	lead := b.newVReg()
	b.emit(OpLoadByte, lead, p, minus)
	b.argumentUnless(CondNe, lead, immValue(0)) // no digits
	pre := b.current().Label
	head := b.addBlock("arg_digit")
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	k, acc := b.newVReg(), b.newVReg()
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: minus}}},
		Inst{Op: OpPhi, Dst: acc, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}})
	c := b.newVReg()
	b.emit(OpLoadByte, c, p, k)
	digit, done := b.branch(CondNe, c, immValue(0), "arg_more", "arg_end")
	b.enter(digit)
	d, tens, next, nextK := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpSub, d, c, immValue('0'))
	b.argumentUnless(CondGe, d, immValue(0))
	b.argumentUnless(CondLe, d, immValue(9))
	b.emit(OpMulChecked, tens, acc, immValue(10))
	b.emit(OpSubChecked, next, tens, d)
	b.emit(OpAdd, nextK, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	h := b.fn.Blocks[b.blockIdx[head]].Insts
	h[0].Phi = append(h[0].Phi, PhiArg{Pred: latch, Value: nextK})
	h[1].Phi = append(h[1].Phi, PhiArg{Pred: latch, Value: next})

	b.enter(done)
	negative, positive := b.branch(CondNe, minus, immValue(0), "arg_negative", "arg_positive")
	b.enter(negative)
	if nat {
		// −0 is the only negative spelling a Nat admits.
		b.argumentUnless(CondEq, acc, immValue(0))
	}
	negLatch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: join}
	b.enter(positive)
	value := b.newVReg()
	b.emit(OpSubChecked, value, immValue(0), acc)
	posLatch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: join}

	b.enter(join)
	return b.phi([]PhiArg{{Pred: absent, Value: immValue(0)}, {Pred: negLatch, Value: acc}, {Pred: posLatch, Value: value}})
}

// argumentUnless exits with argumentExitCode unless a cmp x holds.
func (b *builder) argumentUnless(cmp Cond, a, x Value) {
	b.trapUnlessCode(cmp, a, x, "bad_argument", argumentExitCode)
}

// argumentArray builds the Array String of the command-line arguments
// after the program name: one block of argc−1 words, each a string copied
// into the arena.
func (b *builder) argumentArray(block Value) Value {
	argc, n := b.newVReg(), b.newVReg()
	b.emit(OpLoad, argc, block, immValue(0))
	b.emit(OpSub, n, argc, immValue(1))
	// argc ≥ 1 (the program name), so n needs no length check.
	words, header, arr := b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpAdd, words, n, immValue(1))
	b.emit(OpAlloc, header, words, Value{})
	b.emit(OpStore, Value{}, header, immValue(0)).C = n
	b.emit(OpAdd, arr, header, immValue(8))
	return b.foldLoop(n, arr, func(k, acc Value) Value {
		word, p := b.newVReg(), b.newVReg()
		b.emit(OpAdd, word, k, immValue(2)) // argument k+1 is word k+2
		b.emit(OpLoad, p, block, word)
		str := b.cString(p)
		b.emit(OpStore, Value{}, acc, k).C = str
		return acc
	})
}

// argumentList builds the List String of the command-line arguments after
// the program name, from the last to the first, copying each string into
// the arena.
func (b *builder) argumentList(block Value, shape EntryShape) (Value, error) {
	if b.data.byCtor[shape.Nil] == nil || b.data.byCtor[shape.Cons] == nil {
		return Value{}, fmt.Errorf("backend: the entry takes a List String, but the module has no %s", strings.TrimSuffix(shape.Nil, "::Nil"))
	}
	argc, n := b.newVReg(), b.newVReg()
	b.emit(OpLoad, argc, block, immValue(0))
	b.emit(OpSub, n, argc, immValue(1))
	empty, err := b.construct(shape.Nil, nil)
	if err != nil {
		return Value{}, err
	}
	var failed error
	list := b.foldLoop(n, empty, func(k, acc Value) Value {
		word, p := b.newVReg(), b.newVReg()
		b.emit(OpSub, word, argc, k) // argument argc−1−k is word argc−k
		b.emit(OpLoad, p, block, word)
		s := b.cString(p)
		cell, err := b.construct(shape.Cons, []Value{s, acc})
		if err != nil {
			failed = err
		}
		return cell
	})
	return list, failed
}

// cString copies the NUL-terminated string at p into a fresh string.
func (b *builder) cString(p Value) Value {
	k := b.cStringLen(p)
	s := b.newString(k)
	b.copyBytes(s, immValue(0), p, immValue(0), k)
	return s
}
