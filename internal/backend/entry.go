package backend

import (
	"fmt"
	"strings"

	"hilang/internal/core"
)

// The entry ABI (choices.md C12). The program's entry takes
//
//   - nothing;
//   - Int or Nat parameters (an untyped one is Int): parameter i is command-line argument i+1 in
//     decimal (an optional '-', then digits), 0 when absent; any other
//     text, or a negative Nat, exits with argumentExitCode, and a value
//     outside Int exits with overflowExitCode; or
//   - one `Array String` (the cheapest form: one block of words, O(1)
//     access) or one `List String`: the command-line arguments after the
//     program name, each copied once from the initial stack into the
//     arena;
//
// and its result is the exit status: Unit exits 0; `Result e a` exits
// with Ok's value when a is Int or Nat and 0 otherwise, and an Err writes
// a String error and a newline to standard error and exits 1, exits with
// an Int or Nat error's value, or exits 1; any other result's word is the
// status. Every exit writes the pending standard output first.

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
	// Result is the result's kind: "" for a word, "unit", or "result"
	// with Ok and Err the constructors, OkWord whether Ok's value is the
	// status and ErrKind "string", "word" or "".
	Result  string
	Ok, Err string
	OkWord  bool
	ErrKind string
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
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "data" || d.Name != t.Name {
			continue
		}
		if len(d.Params) != len(t.Args) {
			return nil, false
		}
		ctors := map[string][]*core.Term{}
		for _, c := range d.Ctors {
			fields, _ := ctorFields(c.Type)
			// Before monomorphization a constructor first binds the
			// type's parameters (erased).
			if len(fields) < len(d.Params) {
				return nil, false
			}
			fields = fields[len(d.Params):]
			for k, f := range fields {
				for j, p := range d.Params {
					if f.Kind == core.KVar && p != nil && f.Name == p.Name {
						fields[k] = t.Args[j]
					}
				}
			}
			ctors[c.Name] = fields
		}
		return ctors, true
	}
	return nil, false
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
	for i, p := range d.Params {
		if p == nil {
			return s, fmt.Errorf("entry %s: parameter %d has no type", d.Name, i+1)
		}
		t := unwrapType(p.Type)
		switch {
		case t != nil && t.Kind == core.KCap:
			// A capability the platform grants (cap<SBI>): it has no
			// runtime value, and cap-strip removes the parameter.
			continue
		case t == nil, isCon(t, "Int", 0):
			// An untyped parameter is a word, as classOf has it.
			s.Ints = append(s.Ints, false)
			continue
		case isCon(t, "Nat", 0):
			s.Ints = append(s.Ints, true)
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
		return s, fmt.Errorf("entry %s: parameter %s has type %v; an entry takes Int or Nat arguments, or one Array String or List String", d.Name, p.Name, p.Type)
	}
	r := baseType(d.Result)
	if isCon(r, "Unit", 0) {
		s.Result = "unit"
		return s, nil
	}
	ctors, ok := dataType(md, r, "std::result::Result")
	if !ok {
		return s, nil
	}
	ok1, okFields, found1 := ctorNamed(ctors, "std::result::Ok")
	err, errFields, found2 := ctorNamed(ctors, "std::result::Err")
	if !found1 || !found2 || len(okFields) != 1 || len(errFields) != 1 {
		return s, nil
	}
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

// buildEntryWrapper builds the program entry: it obtains the arguments,
// calls the worker and exits with the status the result gives.
func buildEntryWrapper(d *core.Decl, shape EntryShape, worker string, facts Facts, layout *dataLayout, target Target) (Function, error) {
	b := newBuilder(d.Name, nil, facts)
	b.data = layout
	if facts.Constant != nil && shape.Result != "result" {
		b.current().Term = Term{Kind: TermExit, Value: immValue(*facts.Constant)}
		return *b.fn, nil
	}
	var args []Value
	switch {
	case target == BPF && shape.Args != "":
		return Function{}, fmt.Errorf("backend: eBPF programs receive a context pointer, not command-line arguments")
	case target == BPF:
		// No argument vector: every Int/Nat argument reads as absent (0).
		for range shape.Ints {
			args = append(args, immValue(0))
		}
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
	if len(shape.Ints) == 1 && d.Body != nil && d.Body.Kind == core.KVar &&
		d.Params[0] != nil && d.Body.Name == d.Params[0].Name {
		b.programExit(args[0])
		return *b.fn, nil
	}
	result := b.newVReg()
	b.emitCall(result, worker, args)
	switch shape.Result {
	case "unit":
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
	pre := b.current().Label
	head := b.addBlock("strlen")
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	k := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}})
	c := b.newVReg()
	b.emit(OpLoadByte, c, p, k)
	more, done := b.branch(CondNe, c, immValue(0), "strlen_more", "strlen_done")
	b.enter(more)
	next := b.newVReg()
	b.emit(OpAdd, next, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	h := &b.fn.Blocks[b.blockIdx[head]].Insts[0]
	h.Phi = append(h.Phi, PhiArg{Pred: latch, Value: next})
	b.enter(done)
	s := b.newString(k)
	b.copyBytes(s, immValue(0), p, immValue(0), k)
	return s
}
