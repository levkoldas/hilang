package backend

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/maphash"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// The reference lowering: the specification the build stage is validated
// against. Build's optimizing builder (build.go) folds constants and
// constant conditions, turns literal matches into constant tables,
// branches on comparisons directly, elides the guards of safe divisors
// and drops single-valued joins. The reference lowering does none of
// that: every CORE construct becomes one fixed MIR shape, so each is read
// off its case below. It shares with the builder only what defines the
// meaning of the operations rather than how a term is translated: the
// data layout (construct, field, testCtor and the patterns over them),
// the builtins' expansions (lowerBuiltin, lowerIo, channelOp, power's
// checked binary exponentiation), the expansion of whole-matrix
// expressions (tensor.go: a let-bound expression used once is fused into
// its use, the tree is rewritten by the matrix-ring identities,
// its result a tensor-equal claim of the function, and lowered to fused loops; its
// leaves are lowered here), the program exit (programExit: the pending
// standard output first) and the emission primitives of the builder
// (blocks, registers, instructions). The entry
// wrapper's argument parsing (choices.md C18) and the runtime functions
// (reference_runtime.go) have reference forms of their own.
//
// recordBuild proves each built function equal to its reference lowering
// by value-graph translation validation; the claim's checker re-runs the
// reference lowering from the CORE module and proves it again.

// refLowering generates a module's functions by the reference lowering.
var refLowering = lowering{function: refLowerFunction, wrapper: refEntryWrapper, runtime: refRuntimeFunction, partial: true}

// refLowerer lowers one declaration's body by the reference lowering.
type refLowerer struct {
	b       *builder
	byName  map[string]*core.Decl
	workers map[string]string
}

// refLowerFunction is the reference lowering of declaration d into the
// function name.
func refLowerFunction(d *core.Decl, name string, byName map[string]*core.Decl, workers map[string]string, facts Facts, layout *dataLayout, target Target) (*Function, error) {
	if fn, ok := bpfMapFunction(d, name, facts); ok {
		return fn, nil
	}
	b := newBuilder(name, d.Params, facts)
	b.fn.Result = classOf(d.Result)
	b.target = target
	b.data = layout
	r := &refLowerer{b: b, byName: byName, workers: workers}
	result, err := r.term(d.Body, 0)
	if err != nil {
		return nil, err
	}
	b.current().Term = Term{Kind: TermReturn, Value: result}
	return b.fn, nil
}

// errUncovered reports a construct the reference lowering does not
// translate; the functions using it stay unverified.
func errUncovered(what string) error {
	return fmt.Errorf("the reference lowering does not cover %s", what)
}

// terms lowers ts in order.
func (r *refLowerer) terms(ts []*core.Term, depth int) ([]Value, error) {
	out := make([]Value, len(ts))
	for i, t := range ts {
		v, err := r.term(t, depth+1)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

// join ends every arm (its last block and value) with a branch to a new
// block and returns the phi there: one argument per arm, also when the
// arms agree.
func (r *refLowerer) join(label string, arms []PhiArg) Value {
	b := r.b
	join := b.addBlock(label)
	for _, a := range arms {
		b.fn.Blocks[b.blockIdx[a.Pred]].Term = Term{Kind: TermBranch, Then: join}
	}
	b.enter(join)
	dst := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpPhi, Dst: dst, Phi: arms})
	return dst
}

// bind lowers body with name bound to v.
func (r *refLowerer) bind(name string, v Value, body *core.Term, depth int) (Value, error) {
	saved := bindValue(r.b.env, name, v)
	result, err := r.term(body, depth+1)
	saved.restore(r.b.env)
	return result, err
}

func (r *refLowerer) term(t *core.Term, depth int) (Value, error) {
	b := r.b
	if t == nil || depth > maxLowerDepth {
		return Value{}, fmt.Errorf("backend: CORE term is missing or nesting is too deep")
	}
	switch t.Kind {
	case core.KLit:
		// A literal is its word: integers as two's complement, true 1
		// and false 0, a float its IEEE-754 bits, a string the address
		// of its constant.
		switch t.Name {
		case "int", "nat", "char":
			return immValue(t.Value), nil
		case "bool":
			if strings.EqualFold(t.Text, "true") || (t.Text == "" && t.Value != 0) {
				return immValue(1), nil
			}
			return immValue(0), nil
		case "string":
			return b.stringLiteral(t.Text), nil
		case "float":
			f, err := strconv.ParseFloat(strings.ReplaceAll(t.Text, "_", ""), 64)
			if err != nil {
				return Value{}, fmt.Errorf("backend: float literal %q: %w", t.Text, err)
			}
			return immValue(math.Float64bits(f)), nil
		}
		return Value{}, errUncovered("the literal kind " + t.Name)
	case core.KVar:
		// A bound variable, a nullary constructor, or a parameterless
		// function, which is its call.
		if v, ok := b.env[t.Name]; ok {
			return v, nil
		}
		if b.data.byCtor[t.Name] != nil {
			return b.construct(t.Name, nil)
		}
		if d := r.byName[t.Name]; d != nil && len(d.Params) == 0 && r.workers[t.Name] != "" {
			dst := b.newVReg()
			b.emitCall(dst, r.workers[t.Name], nil)
			return dst, nil
		}
		return Value{}, fmt.Errorf("backend: unbound variable %q", t.Name)
	case core.KUnit, core.KAssume:
		// Unit and an assumption are 0.
		return immValue(0), nil
	case core.KProd, core.KInl, core.KInr:
		// A pair or an injection is built like the data it is (data.go).
		parts, err := r.terms(t.Args, depth)
		if err != nil {
			return Value{}, err
		}
		return b.construct(structuralCtor(t.Kind), parts)
	case core.KProj:
		if len(t.Args) != 1 || (t.Value != 1 && t.Value != 2) {
			return Value{}, fmt.Errorf("backend: malformed projection")
		}
		inner, err := r.term(t.Args[0], depth+1)
		if err != nil {
			return Value{}, err
		}
		return b.field(pairCtor, inner, int(t.Value-1)), nil
	case core.KBorrow:
		// The borrowed name is a 0 capability around the body.
		if len(t.Args) != 1 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, fmt.Errorf("backend: malformed borrow")
		}
		return r.bind(t.Binds[0].Name, immValue(0), t.Args[0], depth)
	case core.KNewRegion:
		// A region marks the arena; its exit reclaims what the body
		// allocated (regionExit: a reset, or an evacuation). A region
		// that keeps its memory (regionKeeps) takes no mark.
		if len(t.Args) != 1 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, fmt.Errorf("backend: malformed region")
		}
		keeps := b.regionKeeps(t.Args[0].Type)
		var mark Value
		if !keeps {
			mark = b.newVReg()
			b.emit(OpRegionEnter, mark, Value{}, Value{})
		}
		result, err := r.bind(t.Binds[0].Name, immValue(0), t.Args[0], depth)
		if err != nil || keeps {
			return result, err
		}
		return b.regionExit(mark, result, t.Args[0].Type), nil
	case core.KDrop:
		if len(t.Args) != 1 {
			return Value{}, fmt.Errorf("backend: malformed drop")
		}
		if _, err := r.term(t.Args[0], depth+1); err != nil {
			return Value{}, err
		}
		return immValue(0), nil
	case core.KProof, core.KCast, core.KGradeAnn, core.KTick:
		// Erased wrappers (a tick is a cost annotation): the wrapped
		// term, or 0 for a bare proof.
		if len(t.Args) >= 1 {
			return r.term(t.Args[0], depth+1)
		}
		if t.Kind == core.KProof {
			return immValue(0), nil
		}
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, fmt.Errorf("backend: malformed let binding")
		}
		if name := t.Binds[0].Name; b.fusibleLet(t, r.byName) {
			b.lazyTensor[name] = t.Args[0]
			result, err := r.term(t.Args[1], depth+1)
			if _, unused := b.lazyTensor[name]; unused && err == nil {
				err = fmt.Errorf("backend: fused tensor %q was not consumed", name)
			}
			delete(b.lazyTensor, name)
			return result, err
		}
		bound, err := r.term(t.Args[0], depth+1)
		if err != nil {
			return Value{}, err
		}
		return r.bind(t.Binds[0].Name, bound, t.Args[1], depth)
	case core.KPrim:
		return r.prim(t, depth)
	case core.KIf:
		// Branch on the condition's word being nonzero; the arms meet
		// in a join.
		if len(t.Args) != 3 {
			return Value{}, fmt.Errorf("backend: malformed conditional")
		}
		cond, err := r.term(t.Args[0], depth+1)
		if err != nil {
			return Value{}, err
		}
		then, els := b.addBlock("then"), b.addBlock("else")
		b.current().Term = Term{Kind: TermIf, Cmp: CondNZ, A: cond, Then: then, Else: els}
		arms := make([]PhiArg, 0, 2)
		for i, label := range []string{then, els} {
			b.enter(label)
			v, err := r.term(t.Args[1+i], depth+1)
			if err != nil {
				return Value{}, err
			}
			arms = append(arms, PhiArg{Pred: b.current().Label, Value: v})
		}
		return r.join("join", arms), nil
	case core.KMatch:
		if len(t.Args) != 1 || len(t.Cases) == 0 {
			return Value{}, fmt.Errorf("backend: malformed match")
		}
		scrut, err := r.term(t.Args[0], depth+1)
		if err != nil {
			return Value{}, err
		}
		return r.match(t, scrut, depth+1)
	case core.KApp:
		return r.app(t, depth)
	case core.KPerform:
		return r.perform(t, depth)
	case core.KAtomic:
		// An atomic section touching shared memory is bracketed by
		// full fences; one over exclusively owned arrays needs none.
		if len(t.Args) != 1 {
			break
		}
		fence := t.Text != core.AtomicExclusive && touchesMemory(t.Args[0])
		if fence {
			b.emit(OpFence, Value{}, Value{}, Value{})
		}
		v, err := r.term(t.Args[0], depth+1)
		if err == nil && fence {
			b.emit(OpFence, Value{}, Value{}, Value{})
		}
		return v, err
	}
	return Value{}, errUncovered(fmt.Sprintf("the CORE term %s %q", t.Kind, t.Name))
}

// prim lowers a primitive operation: one instruction per operation, with
// the checks choices.md C1 gives the source operators.
func (r *refLowerer) prim(t *core.Term, depth int) (Value, error) {
	b := r.b
	args, err := r.terms(t.Args, depth)
	if err != nil {
		return Value{}, err
	}
	dst := b.newVReg()
	if t.Name == "fneg" {
		// IEEE-754 negation flips the sign bit.
		if len(args) != 1 {
			return Value{}, fmt.Errorf("backend: malformed primitive %q", t.Name)
		}
		b.emit(OpXor, dst, args[0], immValue(1<<63))
		return dst, nil
	}
	if len(args) != 2 {
		return Value{}, fmt.Errorf("backend: malformed primitive %q", t.Name)
	}
	if fp, ok := floatPrimitives[t.Name]; ok {
		if fp.swap {
			args[0], args[1] = args[1], args[0]
		}
		b.emit(fp.op, dst, args[0], args[1])
		return dst, nil
	}
	op, ok := primitive(t.Name)
	if !ok {
		return Value{}, fmt.Errorf("backend: unsupported primitive %q", t.Name)
	}
	switch {
	case op == primPow:
		if args[1].Kind != Immediate || args[1].Imm > 63 {
			return Value{}, fmt.Errorf("backend: exponent must be a small immediate")
		}
		return b.power(args[0], args[1].Imm), nil
	case op == primDiv || op == primMod:
		return r.divide(op.arithmetic(), args[0], args[1]), nil
	case op.isComparison():
		b.emit(op.setcc(), dst, args[0], args[1])
	default:
		b.emit(op.arithmetic(), dst, args[0], args[1])
	}
	return dst, nil
}

// divide is the source language's / (OpDiv) and % (OpMod): a zero
// divisor exits with divZeroExitCode, a divisor of −1 negates with a
// checked subtraction (MinInt / −1 exits with overflowExitCode) or gives
// remainder 0, any other divisor is the machine division.
func (r *refLowerer) divide(op Opcode, a, d Value) Value {
	b := r.b
	b.trapUnlessCode(CondNe, d, immValue(0), "div_zero", divZeroExitCode)
	neg, by := b.branch(CondEq, d, immValue(^uint64(0)), "div_neg", "div_by")
	b.enter(neg)
	negated := immValue(0)
	if op == OpDiv {
		negated = b.newVReg()
		b.emit(OpSubChecked, negated, immValue(0), a)
	}
	b.enter(by)
	q := b.newVReg()
	b.emit(op, q, a, d)
	return r.join("div_join", []PhiArg{{Pred: neg, Value: negated}, {Pred: by, Value: q}})
}

// match tests the cases in order: each arm's pattern falls through to
// the next case on a mismatch, a value no case matches exits with
// trapExitCode, and the arms meet in a join.
func (r *refLowerer) match(t *core.Term, scrut Value, depth int) (Value, error) {
	b := r.b
	// A dense constant-result integer match lowers to a verified constant
	// word table (lookupTable); verify its exact mapping from t's arms.
	if v, ok := b.lookupTable(t, scrut); ok {
		return v, nil
	}
	var arms []PhiArg
	for _, c := range t.Cases {
		if c == nil || c.Pattern == nil {
			return Value{}, fmt.Errorf("backend: malformed match case")
		}
		next := b.addBlock("match_next")
		mark := len(b.patternBindings)
		if err := b.matchPattern(c.Pattern, scrut, next); err != nil {
			b.restorePatternBindings(mark)
			return Value{}, err
		}
		cells := b.enterArm(t, c, scrut)
		v, err := r.term(c.Body, depth+1)
		b.leaveArm(cells)
		b.restorePatternBindings(mark)
		if err != nil {
			return Value{}, err
		}
		arms = append(arms, PhiArg{Pred: b.current().Label, Value: v})
		b.enter(next)
	}
	b.current().Term = Term{Kind: TermExit, Value: immValue(trapExitCode)}
	return r.join("match_join", arms), nil
}

// app lowers an application: a constructor builds its value, a builtin
// is its expansion, any other function is called.
func (r *refLowerer) app(t *core.Term, depth int) (Value, error) {
	b := r.b
	if len(t.Args) == 1 && t.Args[0].Kind == core.KVar {
		return r.term(t.Args[0], depth+1)
	}
	if len(t.Args) < 2 || t.Args[0].Kind != core.KVar {
		return Value{}, fmt.Errorf("backend: malformed application")
	}
	name := t.Args[0].Name
	builtin := core.IsBuiltin(name) && r.byName[name] == nil
	switch {
	case builtin && tensorOps[name] > 0:
		return b.lowerTensor(t, r.byName, r.term, depth)
	case builtin && name == "matrix_get" && len(t.Args) == 4 && b.isTensorTerm(t.Args[1], r.byName):
		return b.lowerTensorPoint(t, r.byName, r.term, depth)
	}
	args, err := r.terms(t.Args[1:], depth)
	if err != nil {
		return Value{}, err
	}
	switch {
	case b.data.byCtor[name] != nil && r.byName[name] == nil:
		return b.constructAt(t, name, args)
	case builtin && name == "spawn":
		// The thread runs the worker of apply%1.
		worker := r.workers[spawnTarget]
		if worker == "" {
			return Value{}, fmt.Errorf("backend: spawn without %s", spawnTarget)
		}
		task, err := b.lowerBuiltin(name, args)
		if err != nil {
			return Value{}, err
		}
		insts := b.current().Insts
		insts[len(insts)-1].Target = worker
		return task, nil
	case builtin:
		return b.lowerBuiltin(name, args)
	case name == core.CallIndirectBuiltin:
		return b.lowerCallIndirect(t.Args[0], args)
	}
	callee := r.workers[name]
	if callee == "" {
		return Value{}, fmt.Errorf("backend: call to unknown function %q", name)
	}
	if args, err = b.closureABIArgs(name, args, r.workers); err != nil {
		return Value{}, err
	}
	dst := b.newVReg()
	b.emitCall(dst, callee, args)
	return dst, nil
}

// perform lowers the operations the backend implements: a session
// endpoint's protocol operations, std::io's Io (its default handler) and
// the uncaught throw, which leaves the program from a cold block (a
// String is written to standard error and exits 1, another value is the
// exit status).
func (r *refLowerer) perform(t *core.Term, depth int) (Value, error) {
	b := r.b
	if len(t.Args) >= 1 && isSessionEndpoint(t.Args[0]) {
		switch label := core.OperationName(t.Name); label {
		case "send", "select", "recv", "offer":
			args, err := r.terms(t.Args, depth)
			if err != nil {
				return Value{}, err
			}
			return b.channelOp(label, args)
		}
	}
	if core.OperationEffect(t.Name) == "Bpf" {
		return b.lowerBpf(t, func(a *core.Term) (Value, error) { return r.term(a, depth+1) })
	}
	if core.OperationEffect(t.Name) == "Io" {
		args, err := r.terms(t.Args, depth)
		if err != nil {
			return Value{}, err
		}
		return b.lowerIo(core.OperationName(t.Name), args)
	}
	if effectName(t.Name) != "throw" || len(t.Args) != 1 {
		return Value{}, fmt.Errorf("backend: operation %q has no native lowering", t.Name)
	}
	v, err := r.term(t.Args[0], depth+1)
	if err != nil {
		return Value{}, err
	}
	raise := b.addBlock("throw")
	b.fn.Blocks[b.blockIdx[raise]].Cold = true
	b.current().Term = Term{Kind: TermBranch, Then: raise}
	b.enter(raise)
	if isStringTerm(t.Args[0]) {
		b.programExit(immValue(uncaughtStringExitCode), v, b.stringLiteral("\n"))
	} else {
		b.programExit(v)
	}
	b.enter(b.addBlock("after_throw"))
	return immValue(0), nil
}

// refEntryWrapper is the reference program entry of choices.md C18: it
// parses the Int and Nat arguments (refArgument) and checks their
// refinements (checkArguments), copies an Array String or List String of
// the arguments into the arena, calls the worker and exits with the
// status its result gives. Arguments are parsed and checked first on
// every path: then a known constant result is the status itself (0 for
// a result that is not a status word), and an entry whose body is its
// one Int parameter exits with that argument.
func refEntryWrapper(d *core.Decl, shape EntryShape, worker string, facts Facts, layout *dataLayout, target Target) (Function, error) {
	b := newBuilder(d.Name, nil, facts)
	b.data = layout
	var args []Value
	switch {
	case target == BPF && shape.Args != "":
		return Function{}, limitf(CapArgv, "backend: eBPF programs receive a context pointer, not command-line arguments")
	case target == BPF:
		// No argument vector: every argument is absent.
		for range shape.Ints {
			args = append(args, immValue(0))
		}
		args = append(args, b.bpfContextArgs(shape)...)
	case shape.Context != "":
		return Function{}, fmt.Errorf("backend: entry %s takes the context of an eBPF program (%s); it runs only on bpfel-unknown-none", d.Name, shape.Context)
	case len(shape.Ints) > 0 || shape.Args != "":
		argv := b.newVReg()
		b.emit(OpArgv, argv, Value{}, Value{})
		for i, nat := range shape.Ints {
			args = append(args, refArgument(b, argv, i, nat))
		}
		switch shape.Args {
		case "array":
			args = append(args, b.argumentArray(argv))
		case "list":
			list, err := b.argumentList(argv, shape)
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
	if len(shape.Ints) == 1 && d.Body != nil && d.Body.Kind == core.KVar && d.Params[0] != nil && d.Body.Name == d.Params[0].Name {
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
		status := immValue(0)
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

// refArgument is command-line argument i+1 as Int (nat false) or Nat, read
// from the argument block argv (word 0 argc, word k+1 the address of
// argument k's NUL-terminated text), as choices.md C18 states it:
//
//   - absent (argc ≤ i+1): 0;
//   - otherwise an optional '-' then at least one decimal digit, else exit
//     argumentExitCode;
//   - the value accumulates as −(digits), each step a checked multiply by
//     10 and a checked subtraction, so every Int including MinInt64 parses
//     and a magnitude beyond it exits overflowExitCode;
//   - with '-' the value is the accumulator, which a Nat admits only when
//     0; without, its checked negation.
func refArgument(b *builder, argv Value, i int, nat bool) Value {
	argc := b.newVReg()
	b.emit(OpLoad, argc, argv, immValue(0))
	present, absent := b.branch(CondGt, argc, immValue(uint64(i+1)), "arg_present", "arg_absent")

	b.enter(present)
	text, first, minus, lead := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpLoad, text, argv, immValue(uint64(i+2)))
	b.emit(OpLoadByte, first, text, immValue(0))
	b.emit(OpSetEq, minus, first, immValue('-'))
	b.emit(OpLoadByte, lead, text, minus)
	b.trapUnlessCode(CondNe, lead, immValue(0), "bad_argument", argumentExitCode)
	entry := b.current().Label
	loop := b.addBlock("arg_digit")
	b.current().Term = Term{Kind: TermBranch, Then: loop}

	b.enter(loop)
	k, acc, c := b.newVReg(), b.newVReg(), b.newVReg()
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: entry, Value: minus}}},
		Inst{Op: OpPhi, Dst: acc, Phi: []PhiArg{{Pred: entry, Value: immValue(0)}}})
	b.emit(OpLoadByte, c, text, k)
	digit, end := b.branch(CondNe, c, immValue(0), "arg_more", "arg_end")

	b.enter(digit)
	d, tens, next, nextK := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpSub, d, c, immValue('0'))
	b.trapUnlessCode(CondGe, d, immValue(0), "bad_argument", argumentExitCode)
	b.trapUnlessCode(CondLe, d, immValue(9), "bad_argument", argumentExitCode)
	b.emit(OpMulChecked, tens, acc, immValue(10))
	b.emit(OpSubChecked, next, tens, d)
	b.emit(OpAdd, nextK, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: loop}
	head := b.fn.Blocks[b.blockIdx[loop]].Insts
	head[0].Phi = append(head[0].Phi, PhiArg{Pred: latch, Value: nextK})
	head[1].Phi = append(head[1].Phi, PhiArg{Pred: latch, Value: next})

	b.enter(end)
	negative, positive := b.branch(CondNe, minus, immValue(0), "arg_negative", "arg_positive")
	b.enter(negative)
	if nat {
		b.trapUnlessCode(CondEq, acc, immValue(0), "bad_argument", argumentExitCode)
	}
	negLatch := b.current().Label
	b.enter(positive)
	value := b.newVReg()
	b.emit(OpSubChecked, value, immValue(0), acc)
	posLatch := b.current().Label

	r := &refLowerer{b: b}
	return r.join("arg_parsed", []PhiArg{{Pred: absent, Value: immValue(0)}, {Pred: negLatch, Value: acc}, {Pred: posLatch, Value: value}})
}

// buildInputs are what Build lowered: the encoded CORE module and Build's
// other arguments.
type buildInputs struct {
	core      []byte
	target    Target
	cpu       Features
	constants map[string]uint64
}

// referenceModule builds the module of in by the reference lowering, with
// the reasons of the workers it does not cover. The CORE is decoded
// afresh: Build may rewrite the declarations it is given.
func referenceModule(in buildInputs) (*Module, map[string]string, error) {
	md, err := core.DecodeData(in.core)
	if err != nil {
		return nil, nil, err
	}
	return build(md, in.target, in.cpu, in.constants, refLowering)
}

// provedByReference proves fn equal to its reference lowering ref: the
// same text, or value-graph translation validation.
func provedByReference(ref, fn *Function) bool {
	if ref.Hash() == fn.Hash() {
		return true
	}
	_, ok := valueGraphProof(ref, fn, nil)
	return ok
}

// proveBuild proves each function of m (built from in) equal to its
// reference lowering. It returns the proved functions and, for the
// others, why not.
func proveBuild(m *Module, in buildInputs) (proved []*Function, unproved map[string]string) {
	unproved = map[string]string{}
	ref, uncovered, err := referenceModule(in)
	if err != nil {
		for i := range m.Functions {
			unproved[m.Functions[i].Name] = "has no reference lowering: " + err.Error()
		}
		return nil, unproved
	}
	refs := make(map[string]*Function, len(ref.Functions))
	for i := range ref.Functions {
		refs[ref.Functions[i].Name] = &ref.Functions[i]
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		r := refs[fn.Name]
		switch {
		case r == nil && uncovered[fn.Name] != "":
			unproved[fn.Name] = fn.Name + ": " + uncovered[fn.Name]
		case r == nil:
			unproved[fn.Name] = fn.Name + " has no reference lowering"
		case provedByReference(r, fn):
			proved = append(proved, fn)
		default:
			unproved[fn.Name] = fn.Name + " is not proved equal to its reference lowering"
		}
	}
	return proved, unproved
}

// encodeBuildPayload is the payload of a reference-lowering claim: the
// build inputs, then the text of every proved function.
func encodeBuildPayload(in buildInputs, proved []*Function) []byte {
	str := func(out []byte, s string) []byte {
		return append(binary.AppendUvarint(out, uint64(len(s))), s...)
	}
	out := str(nil, string(in.target))
	out = binary.AppendUvarint(out, uint64(in.cpu))
	names := slices.Sorted(maps.Keys(in.constants))
	out = binary.AppendUvarint(out, uint64(len(names)))
	for _, k := range names {
		out = binary.AppendUvarint(str(out, k), in.constants[k])
	}
	out = str(out, string(in.core))
	out = binary.AppendUvarint(out, uint64(len(proved)))
	for _, fn := range proved {
		out = str(out, string(fn.appendText(nil)))
	}
	return out
}

// decodeBuildPayload reads encodeBuildPayload's form.
func decodeBuildPayload(p []byte) (buildInputs, []string, error) {
	var in buildInputs
	bad := fmt.Errorf("backend: malformed reference-lowering payload")
	num := func() (uint64, bool) {
		v, n := binary.Uvarint(p)
		if n <= 0 {
			return 0, false
		}
		p = p[n:]
		return v, true
	}
	str := func() (string, bool) {
		l, ok := num()
		if !ok || l > uint64(len(p)) {
			return "", false
		}
		s := string(p[:l])
		p = p[l:]
		return s, true
	}
	target, ok := str()
	if !ok {
		return in, nil, bad
	}
	in.target = Target(target)
	cpu, ok := num()
	if !ok {
		return in, nil, bad
	}
	in.cpu = Features(cpu)
	n, ok := num()
	if !ok || n > uint64(len(p)) {
		return in, nil, bad
	}
	if n > 0 {
		in.constants = make(map[string]uint64, n)
	}
	for range n {
		k, ok1 := str()
		v, ok2 := num()
		if !ok1 || !ok2 {
			return in, nil, bad
		}
		in.constants[k] = v
	}
	coreText, ok := str()
	if !ok {
		return in, nil, bad
	}
	in.core = []byte(coreText)
	n, ok = num()
	if !ok || n > uint64(len(p)) {
		return in, nil, bad
	}
	texts := make([]string, 0, n)
	for range n {
		s, ok := str()
		if !ok {
			return in, nil, bad
		}
		texts = append(texts, s)
	}
	if len(p) != 0 {
		return in, nil, bad
	}
	return in, texts, nil
}

// checkBuildPayload re-checks a reference-lowering claim: it builds the
// reference lowering of the payload's CORE module, binds the CORE and target
// function digests to (beforeHash, afterHash), and proves every function text
// of the payload equal to the reference function of its name. Every
// function of a build claims the same payload, so the payload-wide part is
// done once per payload (builtPayloads).
func checkBuildPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	b := builtPayloadOf(payload)
	b.once.Do(func() { b.core, b.fns, b.err = checkBuiltFunctions(payload) })
	if b.err != nil {
		return b.err
	}
	if beforeHash != (hash.Hash{}) && b.core != beforeHash {
		return fmt.Errorf("backend: reference lowering: CORE bytes do not match claim digest")
	}
	if afterHash != (hash.Hash{}) && !b.fns[afterHash] {
		return fmt.Errorf("backend: reference lowering: claimed function digest not present in payload")
	}
	return nil
}

// builtPayloads holds the outcome of checkBuiltFunctions per payload, for
// the payloads of the latest builds. A payload is looked up by a seeded
// non-cryptographic hash and matched byte for byte against the copy kept
// with its outcome: a build's many claims of one large payload cost one
// fast pass over it each, not a cryptographic digest.
var builtPayloads struct {
	sync.Mutex
	seed maphash.Seed
	m    map[uint64][]*builtPayload
	n    int
}

type builtPayload struct {
	payload []byte // a copy of the checked bytes
	once    sync.Once
	core    hash.Hash          // digest of the CORE bytes
	fns     map[hash.Hash]bool // digests of the proved function texts
	err     error
}

func builtPayloadOf(payload []byte) *builtPayload {
	builtPayloads.Lock()
	defer builtPayloads.Unlock()
	if builtPayloads.m == nil {
		builtPayloads.seed = maphash.MakeSeed()
	}
	key := maphash.Bytes(builtPayloads.seed, payload)
	for _, b := range builtPayloads.m[key] {
		if bytes.Equal(b.payload, payload) {
			return b
		}
	}
	if builtPayloads.n >= 16 {
		builtPayloads.m, builtPayloads.n = nil, 0
	}
	if builtPayloads.m == nil {
		builtPayloads.m = map[uint64][]*builtPayload{}
	}
	b := &builtPayload{payload: bytes.Clone(payload)}
	builtPayloads.m[key] = append(builtPayloads.m[key], b)
	builtPayloads.n++
	return b
}

// checkBuiltFunctions builds the reference lowering of the payload's CORE
// module and proves every function text of the payload equal to its
// reference function. It returns the CORE digest and the texts' digests.
func checkBuiltFunctions(payload []byte) (hash.Hash, map[hash.Hash]bool, error) {
	in, texts, err := decodeBuildPayload(payload)
	if err != nil {
		return hash.Hash{}, nil, err
	}
	ref, _, err := referenceModule(in)
	if err != nil {
		return hash.Hash{}, nil, fmt.Errorf("backend: reference lowering: %w", err)
	}
	refs := make(map[string]*Function, len(ref.Functions))
	for i := range ref.Functions {
		refs[ref.Functions[i].Name] = &ref.Functions[i]
	}
	fns := make(map[hash.Hash]bool, len(texts))
	for _, text := range texts {
		fn, err := ParseFunction(text)
		if err != nil {
			return hash.Hash{}, nil, err
		}
		r := refs[fn.Name]
		if r == nil {
			return hash.Hash{}, nil, fmt.Errorf("backend: %s has no reference lowering", fn.Name)
		}
		if !provedByReference(r, fn) {
			return hash.Hash{}, nil, fmt.Errorf("backend: %s is not proved equal to its reference lowering", fn.Name)
		}
		fns[fn.Hash()] = true
	}
	return hash.Bytes(in.core), fns, nil
}
