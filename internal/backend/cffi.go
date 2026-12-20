package backend

import (
	"fmt"
	"slices"

	"hilang/internal/core"
)

// Foreign functions and functions C calls (choices.md C21, core ffi.go).
//
// A call to a foreign function is an OpCall of foreignTarget(name), an
// external function whose Signature carries the C placement (cabi.go)
// and the C symbol its relocation names. A HILANG function C calls — the
// target of a c_function, or one exported with @[export("c", sym)] — gets
// a C-callable function: cCallableName(worker) for c_function (its address
// is the builtin's value), sym itself for an export (a global symbol). It
// takes the C arguments by the C ABI, extends the narrow ones, calls the
// worker and returns its result by the C ABI; its prologue and epilogue
// (the encoders) keep the registers C's caller expects and take the arena
// over from the thread's arena record.

// foreignTarget is the IR target of calls to the foreign function name.
func foreignTarget(name string) string { return name + "$ffi" }

// cCallableName is the C-callable function running worker for c_function.
func cCallableName(worker string) string { return worker + "$c" }

// The arena record is per thread: three words (arena pointer, limit,
// profile counters' base) at a fixed offset from the thread pointer
// (link.X86ArenaRecord, link.Variant1ArenaRecord) in the thread's TLS
// area, which the startup object (codegen crt.go) installs for the main
// thread and spawn for every other one (concurrency.go). A C call stores
// the arena registers there before it calls and reloads the pointer when
// C returns; a function C calls loads them on entry and stores the
// pointer back on return, so a callback allocates from its own thread's
// arena.

// foreignPlan is what Build knows about a module's C interface.
type foreignPlan struct {
	// calls are the C calls of the foreign functions, by declaration.
	calls map[string]*cCall
	// exports are the @[export("c")] functions: their C symbols.
	exports map[string]string
}

// planForeign plans the C calls of md's foreign functions for target.
func planForeign(md core.ModuleData, target Target) (*foreignPlan, error) {
	plan := &foreignPlan{}
	structs := core.ModuleStructs(md)
	for i := range md.Decls {
		d := &md.Decls[i]
		if sym, ok, err := core.CExportAttr(d); err != nil {
			return nil, fmt.Errorf("backend: %s: %w", d.Name, err)
		} else if ok {
			if plan.exports == nil {
				plan.exports = map[string]string{}
			}
			plan.exports[d.Name] = sym
		}
		if !core.IsForeign(d) {
			continue
		}
		fd, err := core.ForeignOf(d, structs)
		if err != nil {
			return nil, fmt.Errorf("backend: foreign function %s: %w", d.Name, err)
		}
		cc, err := planCCall(target, fd)
		if err != nil {
			return nil, err
		}
		cc.sig.C.Symbol = fd.Symbol
		if plan.calls == nil {
			plan.calls = map[string]*cCall{}
		}
		plan.calls[d.Name] = cc
	}
	return plan, nil
}

// callable plans the C-callable function of d: its C signature (scalars
// only) placed as a call's.
func callable(target Target, d *core.Decl, md core.ModuleData) (*cCall, error) {
	fd, err := core.CallbackSignature(d, core.ModuleStructs(md))
	if err != nil {
		return nil, fmt.Errorf("backend: %s is called by C: %w", d.Name, err)
	}
	return planCCall(target, fd)
}

// closureEntrySignature is the C signature of the C-callable entry of a
// closure passed as callback t: t's parameters, then the environment (a
// pointer), and t's result.
func closureEntrySignature(t core.ForeignType) *core.ForeignDecl {
	params := append(slices.Clone(t.Params), core.ForeignType{Kind: core.ForeignPointer})
	return &core.ForeignDecl{Variadic: -1, Params: params, Result: *t.Result}
}

// cFunctionTargets appends to out the functions the c_function
// applications in t name.
func cFunctionTargets(t *core.Term, out []string) []string {
	if t == nil {
		return out
	}
	if name, ok := core.CFunctionTarget(t); ok {
		return append(out, name)
	}
	for _, a := range t.Args {
		out = cFunctionTargets(a, out)
	}
	for _, c := range t.Cases {
		if c != nil {
			out = cFunctionTargets(c.Body, out)
		}
	}
	return out
}

// foreignCall is the plan of calls to name when it is a foreign function.
func (b *builder) foreignCall(name string) *cCall {
	if b.data == nil || b.data.foreign == nil || b.env[name] != (Value{}) {
		return nil
	}
	return b.data.foreign.calls[name]
}

// funcAddr is the code address of function name.
func (b *builder) funcAddr(name string) Value {
	dst := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpFuncAddr, Dst: dst, Target: name})
	return dst
}

// cCallableFunction is the C-callable function name running worker,
// which takes d's parameters: each C argument extended to its HILANG
// value, the worker's result narrowed to its C word.
func cCallableFunction(name, worker string, cc *cCall, d *core.Decl, workerParams []Class, facts Facts) (Function, error) {
	if len(cc.decl.Params) != len(workerParams) {
		return Function{}, fmt.Errorf("backend: %s is called by C with %d arguments, but its code takes %d (a function C calls handles its own effects)", d.Name, len(cc.decl.Params), len(workerParams))
	}
	b := newBuilder(name, nil, Facts{Effects: slices.Clone(facts.Effects), EvidenceSlots: facts.EvidenceSlots, OpenRow: facts.OpenRow})
	b.fn.Params = cc.sig.Params
	b.fn.Result = cc.sig.Result
	b.fn.C = cc.sig.C
	b.target = cc.target
	b.fn.src = funcSource{name: d.Name}
	args := make([]Value, len(cc.decl.Params))
	for i, t := range cc.decl.Params {
		p := b.newVReg()
		b.emit(OpLoadParam, p, Value{}, immediate(uint64(i)))
		args[i] = b.cValue(t, p)
	}
	r := b.newVReg()
	b.emitCall(r, worker, args)
	b.current().Term = Term{Kind: TermReturn, Value: b.cArgWord(cc.decl.Result, r)}
	return *b.fn, nil
}

// lowerCCall lowers a call of the foreign function name, planned as cc,
// on the HILANG argument values args.
func (b *builder) lowerCCall(name string, cc *cCall, args []Value, workers map[string]string) (Value, error) {
	fd := cc.decl
	if len(args) != len(fd.Params) {
		return Value{}, fmt.Errorf("backend: foreign function %s takes %d arguments, got %d", name, len(fd.Params), len(args))
	}
	words := make([]Value, len(cc.sig.Params))
	var buf Value
	if cc.result == cResultRegs || cc.result == cResultMemory {
		buf = b.newVReg()
		b.emit(OpAlloc, buf, immValue(uint64(cStructWords(fd.Result))), Value{})
		if cc.sret >= 0 {
			words[cc.sret] = buf
		}
		if cc.result == cResultRegs {
			words[cc.sig.C.RetBuf] = buf
		}
	}
	for i, a := range cc.args {
		t := fd.Params[i]
		switch a.kind {
		case cArgScalar:
			words[a.first] = b.cArgWord(t, args[i])
		case cArgWords:
			copy(words[a.first:], b.cPack(t, args[i]))
		case cArgFields:
			for j, f := range t.Fields {
				words[a.first+j] = b.cArgWord(f, b.field(t.Ctor, args[i], j))
			}
		case cArgRef:
			packed := b.cPack(t, args[i])
			c := b.newVReg()
			b.emit(OpAlloc, c, immValue(uint64(len(packed))), Value{})
			for k, w := range packed {
				b.emit(OpStore, Value{}, c, immValue(uint64(k))).C = w
			}
			words[a.first] = c
		case cArgClosure:
			// The C-callable entry of closures of the callback's arity,
			// and the closure as its environment.
			entry := workers[core.ClosureEntryName(len(t.Params))]
			if entry == "" {
				return Value{}, fmt.Errorf("backend: %s takes a callback, but defunctionalization made no %s", name, core.ClosureEntryName(len(t.Params)))
			}
			words[a.first], words[a.first+1] = b.funcAddr(cCallableName(entry)), args[i]
		}
	}
	dst := b.newVReg()
	b.emitCall(dst, foreignTarget(name), words)
	switch cc.result {
	case cResultVoid:
		return immValue(0), nil
	case cResultScalar:
		v := b.cValue(fd.Result, dst)
		if fd.Result.NonNegative {
			b.trapUnlessCode(CondGe, v, immValue(0), "c_nat", foreignNatExitCode)
		}
		return v, nil
	}
	return b.cUnpack(fd.Result, buf)
}

// foreignNatExitCode is the exit status when a foreign function declared
// to return a Nat returns a negative value (choices.md C2).
const foreignNatExitCode = 80

// cArgWord is the C word of a HILANG scalar of C type t: the value itself,
// but on RISC-V a uint32_t is sign-extended from bit 31 (LP64).
func (b *builder) cArgWord(t core.ForeignType, v Value) Value {
	if b.target == RISCV64 && t.Kind == core.ForeignInt && t.Bits == 32 && !t.Signed {
		return b.signExtend(v, 32)
	}
	return v
}

// cValue is the HILANG value of a C word of type t whose bits above the
// type's width are unspecified: extended by the type's signedness, a
// _Bool made 0 or 1.
func (b *builder) cValue(t core.ForeignType, w Value) Value {
	switch t.Kind {
	case core.ForeignInt:
		switch {
		case t.Bits == 64:
			return w
		case t.Signed:
			return b.signExtend(w, t.Bits)
		}
		return b.zeroExtend(w, t.Bits)
	case core.ForeignBool:
		low := b.zeroExtend(w, 8)
		out := b.newVReg()
		b.emit(OpSetNe, out, low, immValue(0))
		return out
	}
	return w
}

func (b *builder) signExtend(v Value, bits int) Value {
	up, out := b.newVReg(), b.newVReg()
	b.emit(OpShl, up, v, immValue(uint64(64-bits)))
	b.emit(OpSar, out, up, immValue(uint64(64-bits)))
	return out
}

func (b *builder) zeroExtend(v Value, bits int) Value {
	out := b.newVReg()
	b.emit(OpAnd, out, v, immValue(uint64(1)<<bits-1))
	return out
}

// cPack is the words of struct value v's C layout: each field's low
// bytes at its offset, padding zero.
func (b *builder) cPack(t core.ForeignType, v Value) []Value {
	fields, size := cStructLayout(t)
	words := make([]Value, (size+7)/8)
	for i := range words {
		words[i] = immValue(0)
	}
	for j, f := range fields {
		x := b.field(t.Ctor, v, j)
		n := cScalarBytes(f.t)
		if n < 8 {
			x = b.zeroExtend(x, 8*n)
		}
		if s := 8 * (f.off % 8); s > 0 {
			shifted := b.newVReg()
			b.emit(OpShl, shifted, x, immValue(uint64(s)))
			x = shifted
		}
		w := &words[f.off/8]
		if w.Kind == Immediate && w.Imm == 0 {
			*w = x
			continue
		}
		joined := b.newVReg()
		b.emit(OpOr, joined, *w, x)
		*w = joined
	}
	return words
}

// cUnpack builds the HILANG structure of type t from its C layout in the
// block at buf.
func (b *builder) cUnpack(t core.ForeignType, buf Value) (Value, error) {
	fields, size := cStructLayout(t)
	words := make([]Value, (size+7)/8)
	for i := range words {
		words[i] = b.newVReg()
		b.emit(OpLoad, words[i], buf, immValue(uint64(i)))
	}
	vals := make([]Value, len(fields))
	for j, f := range fields {
		x := words[f.off/8]
		if s := 8 * (f.off % 8); s > 0 {
			shifted := b.newVReg()
			b.emit(OpSar, shifted, x, immValue(uint64(s)))
			x = shifted
		}
		vals[j] = b.cValue(f.t, x)
	}
	return b.construct(t.Ctor, vals)
}
