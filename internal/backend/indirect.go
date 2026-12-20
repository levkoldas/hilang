package backend

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
)

// Indirect calls and memory-mapped I/O.
//
// An OpCallIndirect names no callee: its Target is the signature it calls
// with, in the text of a function header's parameter and result classes
// ("(int, float) -> int"), so its arguments and result are placed like a
// direct call's of that signature. A code address comes from OpFuncAddr,
// whose function is then address-taken (addressTaken): under IBT its
// first instruction is endbr64. Indirect calls exist where a closure
// crosses an object boundary (the closure ABI of separate compilation,
// core/defunc.go) or C calls back into HILANG; within one object closures
// are defunctionalized and every call is direct.
//
// Device accesses (OpMMIORead, OpMMIOWrite, and OpFence with Target
// fenceIO) are volatile: every analysis treats them as effects the
// program observes, ordered with each other, with fences and with calls.

// fenceIO is the Target of an OpFence ordering device accesses too.
const fenceIO = "io"

// indirectTarget is what an OpCallIndirect's Target says about its unknown
// callee: the signature it is called with and the effect row its type
// declares (A10: the row is the call's mod/ref summary, no opaque
// clobber). Its text is the signature as in a function header, then the
// row's labels unless it is empty, ".." marking an open row:
//
//	(int, float) -> int
//	(int) -> int ! {alloc, io}
//	(int) -> int ! {..}
type indirectTarget struct {
	sig     Signature
	effects []string // sorted
	open    bool
}

func (t indirectTarget) String() string {
	var b strings.Builder
	b.WriteByte('(')
	for i, c := range t.sig.Params {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(classNames[c])
	}
	b.WriteString(") -> ")
	b.WriteString(classNames[t.sig.Result])
	if len(t.effects) > 0 || t.open {
		labels := t.effects
		if t.open {
			labels = append(slices.Clip(labels), "..")
		}
		b.WriteString(" ! {" + strings.Join(labels, ", ") + "}")
	}
	return b.String()
}

// parseIndirect inverts indirectTarget.String.
func parseIndirect(text string) (indirectTarget, error) {
	head, row, hasRow := strings.Cut(text, " ! {")
	params, result, ok := strings.Cut(head, ") -> ")
	params, paren := strings.CutPrefix(params, "(")
	if !ok || !paren {
		return indirectTarget{}, fmt.Errorf("indirect call %q: want (classes) -> class", text)
	}
	class := func(s string) (Class, error) {
		for c, name := range classNames {
			if name == s {
				return Class(c), nil
			}
		}
		return 0, fmt.Errorf("indirect call %q: unknown class %q", text, s)
	}
	var t indirectTarget
	if params != "" {
		for _, p := range strings.Split(params, ", ") {
			c, err := class(p)
			if err != nil {
				return indirectTarget{}, err
			}
			t.sig.Params = append(t.sig.Params, c)
		}
	}
	r, err := class(result)
	if err != nil {
		return indirectTarget{}, err
	}
	t.sig.Result = r
	if hasRow {
		labels, closed := strings.CutSuffix(row, "}")
		if !closed || labels == "" {
			return indirectTarget{}, fmt.Errorf("indirect call %q: malformed row", text)
		}
		for _, l := range strings.Split(labels, ", ") {
			if l == ".." {
				t.open = true
				continue
			}
			t.effects = append(t.effects, l)
		}
		if !slices.IsSorted(t.effects) || t.String() != text {
			return indirectTarget{}, fmt.Errorf("indirect call %q: row not in canonical order", text)
		}
	}
	return t, nil
}

// parseSig is the signature of an indirect call's Target.
func parseSig(text string) (Signature, error) {
	t, err := parseIndirect(text)
	return t.sig, err
}

// memoryEffect is what an indirect call's declared row lets its callee
// do to memory. Building a data value allocates under no effect label,
// so every callee may allocate, and the alloc it may perform updates
// the arrays passed to it in place: allocates is always set. A row of
// only alloc and abnormal endings writes nothing else; any other effect,
// or an open row, may write anything.
func (t indirectTarget) memoryEffect() (allocates, anything bool) {
	if t.open {
		return true, true
	}
	for _, e := range t.effects {
		if l := canonicalEffectLabel(e); l != "alloc" && !abnormalLabels[l] {
			return true, true
		}
	}
	return true, false
}

// callSig is the signature a call instruction places its arguments and
// result by: its callee's for OpCall, its own Target's for OpCallIndirect.
func callSig(sigs map[string]Signature, inst *Inst) (Signature, bool) {
	if inst.Op == OpCallIndirect {
		sig, err := parseSig(inst.Target)
		return sig, err == nil
	}
	sig, ok := sigs[inst.Target]
	return sig, ok
}

// isCall reports whether inst transfers control to a function and back:
// a direct or an indirect call.
func isCall(op Opcode) bool { return op == OpCall || op == OpCallIndirect }

// addressTaken is the set of m's functions whose address some OpFuncAddr
// takes, or that another object or the startup object enters by address
// (exports, interrupt handlers): the targets of indirect branches.
func addressTaken(m *Module) map[string]bool {
	taken := map[string]bool{}
	for _, name := range m.Exports {
		taken[name] = true
	}
	for i := range m.Functions {
		for _, b := range m.Functions[i].Blocks {
			for _, inst := range b.Insts {
				if inst.Op == OpFuncAddr {
					taken[inst.Target] = true
				}
			}
		}
	}
	return taken
}

// mmioWidth is an MMIO access's width in bytes (operand B).
func mmioWidth(inst *Inst) int { return int(inst.B.Imm) }

// validMMIOWidth reports whether w bytes is an access width.
func validMMIOWidth(w uint64) bool { return w == 1 || w == 2 || w == 4 || w == 8 }

// mmioMask is the value bits an access of w bytes transfers.
func mmioMask(w int) uint64 {
	if w >= 8 {
		return ^uint64(0)
	}
	return 1<<(8*w) - 1
}

// markMMIO marks the device access instruction at byte at (FuncMap.MMIO).
func (fm *FuncMap) markMMIO(at int) {
	if fm.MMIO == nil {
		fm.MMIO = map[int]bool{}
	}
	fm.MMIO[at] = true
}

// markIndirect records the indirect call of signature sig at byte at
// (FuncMap.Indirect).
func (fm *FuncMap) markIndirect(at int, sig string) {
	if fm.Indirect == nil {
		fm.Indirect = map[int]string{}
	}
	fm.Indirect[at] = sig
}

// lowerMMIO lowers a device access builtin (core mmio.go). Its first
// argument is the capability, the unit value at run time.
func (b *builder) lowerMMIO(name string, a core.MMIOAccess, args []Value) (Value, error) {
	if len(args) != a.Arity() {
		return Value{}, fmt.Errorf("backend: %s takes %d arguments, got %d", name, a.Arity(), len(args))
	}
	width := immValue(uint64(a.Width))
	switch {
	case a.Barrier:
		b.emit(OpFence, Value{}, Value{}, Value{}).Target = fenceIO
		return immValue(0), nil
	case a.Write:
		b.emit(OpMMIOWrite, Value{}, args[1], width).C = args[2]
		return immValue(0), nil
	}
	dst := b.newVReg()
	b.emit(OpMMIORead, dst, args[1], width)
	return dst, nil
}

// lowerCallIndirect lowers call%indirect code a1 … ak env (core
// closureabi.go): the code address called with every argument and the
// environment passed as an int, the closure ABI's convention, under the
// closure type's declared row (the head's Effect).
func (b *builder) lowerCallIndirect(head *core.Term, args []Value) (Value, error) {
	if len(args) < 2 {
		return Value{}, fmt.Errorf("backend: %s takes a code address and an environment", core.CallIndirectBuiltin)
	}
	t := indirectTarget{sig: Signature{Params: make([]Class, len(args)-1), Result: ClassInt}, open: head.Effect.Tail != ""}
	t.effects = slices.Compact(slices.Sorted(slices.Values(head.Effect.Labels)))
	dst := b.newVReg()
	inst := b.emit(OpCallIndirect, dst, args[0], Value{})
	inst.Target, inst.Args = t.String(), args[1:]
	return dst, nil
}

// closureABIArgs is the argument list of a call to name: when another
// HILANG object defines it with closure parameters (core closureabi.go),
// each closure argument becomes the code address of the closure ABI
// entry of its arity and the closure itself, its environment.
func (b *builder) closureABIArgs(name string, args []Value, workers map[string]string) ([]Value, error) {
	if b.data == nil || b.data.externClosures[name] == nil {
		return args, nil
	}
	ks := b.data.externClosures[name]
	if len(ks) != len(args) {
		return nil, fmt.Errorf("backend: %s takes %d arguments, got %d", name, len(ks), len(args))
	}
	out := make([]Value, 0, len(args)+len(ks))
	for i, a := range args {
		if ks[i] == 0 {
			out = append(out, a)
			continue
		}
		entry := workers[core.ClosureEntryName(ks[i])]
		if entry == "" {
			return nil, fmt.Errorf("backend: %s takes a closure of %d arguments, but defunctionalization made no %s", name, ks[i], core.ClosureEntryName(ks[i]))
		}
		out = append(out, b.funcAddr(entry), a)
	}
	return out, nil
}

// externSignature is the signature of a function another HILANG object
// defines: a closure parameter is two words (closureABIArgs).
func externSignature(d *core.Decl) Signature {
	ks := core.ClosureParams(d)
	sig := Signature{Params: make([]Class, 0, len(d.Params)), Result: classOf(d.Result)}
	for i, p := range d.Params {
		switch {
		case p == nil:
			sig.Params = append(sig.Params, ClassInt)
		case ks[i] > 0:
			sig.Params = append(sig.Params, ClassInt, ClassInt)
		default:
			sig.Params = append(sig.Params, classOf(p.Type))
		}
	}
	return sig
}

// indirectWrites is what an OpCallIndirect may write by its declared row:
// the arrays its arguments reach (allocates: in-place updates and fresh
// blocks), or anything.
func indirectWrites(inst *Inst) (allocates, anything bool) {
	t, err := parseIndirect(inst.Target)
	if err != nil {
		return true, true
	}
	return t.memoryEffect()
}
