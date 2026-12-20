package backend

import (
	"fmt"
	"math"
	"strings"

	"golang.org/x/arch/x86/x86asm"
)

// Lifting llc's x86-64 code (System V ABI) into MIR over the machine's
// locations, with a symbolic frame: the stack is words at offsets from
// the stack pointer at entry, which must be a known offset at every
// instruction. Each location of the lifted function is a VReg (the
// general-purpose registers 0–15 in x86asm order, XMM n at llcXMM0+n,
// the flags' operands at llcFlags, the upper lanes of the vector
// registers from llcLane1, each stack word from llcSlot0). An
// abstract interpretation to a fixpoint (llcState) knows at every
// instruction which locations hold a value the lifted function computes
// (llcDef), which the entry value of a callee-saved register or a stack
// address (copied around without being lifted: those may only be saved,
// restored and used as stack addresses), and which nothing (llcUndef:
// clobbered by a call, or never written). Reading a location that does
// not hold a lifted value as one fails the lift, so every value the
// lifted function reads is the machine's on every path; at a return the
// callee-saved registers must hold their entry values again and the
// stack pointer its entry value. A stack word is never an address the
// lifted function sees, so a callee reaches no stack word of its
// caller: what the stack holds the lifted function keeps in VRegs.
//
// A call to a MIR function is OpCall with the arguments of its
// signature (the integer and float argument registers, then stack
// words); a call to a runtime helper (llvm_runtime.go) is the operation
// it implements; a system call (syscall with a known number) is OpSys,
// or exit_group the exit. Loads of the constants fold to their bytes, as
// llvmReference folds them in the MIR; loads of hi.args are OpArgv and
// those and stores of hi.arena.ptr OpHeapMark and OpHeapReset.

const (
	llcXMM0  = 16 // XMM n (lane 0 of its vector register) is llcXMM0+n
	llcFlag0 = 32 // the flags' operands F0 and F1 (llcFlags)
	// Lane j (1–3) of vector register n is llcLane1+16(j−1)+n (laneLoc).
	llcLane1 = 34
	x86Locs  = llcLane1 + 48 // registers: general-purpose, XMM and vector lanes
)

var llcCalleeSaved = [...]int{x86RBX, x86RBP, x86R12, x86R13, x86R14, x86R15}

var llcCallerSaved = [...]int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9, x86R10, x86R11}

var llcIntArgs = [...]int{x86RDI, x86RSI, x86RDX, x86RCX, x86R8, x86R9}

type llcInst struct {
	pc  uint64
	x   x86asm.Inst
	vex *vexInst
}

// llcX86 lifts one function of llc's x86-64 code.
type llcX86 struct {
	llcLift
	insts []llcInst
	index map[uint64]int // instruction by address
}

// llcPops is the bytes a tailcc function of signature sig frees on
// return, its stack arguments' area rounded so that with the return
// address it keeps the stack pointer 16-byte aligned (LLVM's
// GetAlignedArgumentStackSize for x86-64): 8·words rounded up to 8 mod
// 16. The entry takes the C convention and frees nothing.
func (l *llcX86) llcPops(name string, sig Signature) int64 {
	if name == l.m.Entry {
		return 0
	}
	words := 0
	for _, loc := range paramLocs(sig) {
		if loc < 0 {
			words++
		}
	}
	return int64(8 * (words | 1))
}

// liftLLVMX86 lifts fn's llc code at symbol s.
func liftLLVMX86(o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData) (*Function, error) {
	code, err := o.code(s)
	if err != nil {
		return nil, err
	}
	l := &llcX86{llcLift: newLLCLift(o, m, fn, s, names, data), index: map[uint64]int{}}
	l.pops = l.llcPops(fn.Name, fn.Signature())
	l.params, l.argBase, l.argTop, l.redZone = paramLocs(fn.Signature()), 8, l.pops+8, 128
	l.block, l.entry = l.liftBlock, l.entryState()
	for at := 0; at < len(code); {
		mi := llcInst{pc: s.addr + uint64(at)}
		// In 64-bit mode c4 and c5 always begin a VEX prefix (LES and
		// LDS are invalid); x86asm v0.28.0 decodes few VEX instructions,
		// some at the wrong length, so decodeVEX decodes them all.
		if v, ok := decodeVEX(code[at:]); ok {
			mi.vex, mi.x = v, x86asm.Inst{Len: v.length}
		} else {
			in, err := x86asm.Decode(code[at:], 64)
			if err != nil {
				return nil, fmt.Errorf("%#x: undecodable instruction: %v", at, err)
			}
			signExtendDisp32(&in)
			mi.x = in
		}
		l.index[mi.pc] = len(l.insts)
		l.insts = append(l.insts, mi)
		at += mi.x.Len
	}
	if err := l.split(); err != nil {
		return nil, err
	}
	return l.lift()
}

// target is the branch target of a Rel operand.
func (mi *llcInst) target() (uint64, bool) {
	rel, ok := mi.x.Args[0].(x86asm.Rel)
	if !ok {
		return 0, false
	}
	return mi.pc + uint64(mi.x.Len) + uint64(int64(rel)), true
}

// ends reports whether an instruction ends a block: a jump, a return, a
// system call (which may be the exit), a trap or a call to the exit.
func (l *llcX86) ends(mi *llcInst) bool {
	switch mi.x.Op {
	case x86asm.RET, x86asm.UD2, x86asm.INT, x86asm.SYSCALL:
		return true
	case x86asm.CALL:
		t, ok := mi.target()
		return ok && l.symbolAt(t) == llvmExit
	}
	return mi.vex == nil && isJump(mi.x.Op)
}

func isJump(op x86asm.Op) bool {
	switch op {
	case x86asm.JMP, x86asm.JA, x86asm.JAE, x86asm.JB, x86asm.JBE, x86asm.JE, x86asm.JNE, x86asm.JL, x86asm.JLE,
		x86asm.JG, x86asm.JGE, x86asm.JO, x86asm.JNO, x86asm.JS, x86asm.JNS, x86asm.JP, x86asm.JNP:
		return true
	}
	return false
}

// split cuts the instructions into blocks at the entry, the targets of
// jumps inside the function and after every block end.
func (l *llcX86) split() error {
	starts := map[int]bool{0: true}
	for i := range l.insts {
		mi := &l.insts[i]
		if !l.ends(mi) {
			continue
		}
		if i+1 < len(l.insts) {
			starts[i+1] = true
		}
		if t, ok := mi.target(); ok && mi.x.Op != x86asm.CALL && l.inside(t) {
			k, ok := l.index[t]
			if !ok {
				return fmt.Errorf("%#x: jump into an instruction", mi.pc-l.sym.addr)
			}
			starts[k] = true
		}
	}
	l.splitAt(starts, len(l.insts))
	return nil
}

// paramLocs places each parameter of sig: an integer or float argument
// register, else (negative) the stack word at -(loc+1)·8 above the
// return address.
func paramLocs(sig Signature) []int {
	var locs []int
	ints, floats, stack := 0, 0, 0
	for _, c := range sig.Params {
		switch {
		case c == ClassFloat && floats < 8:
			locs = append(locs, llcXMM0+floats)
			floats++
		case c != ClassFloat && ints < len(llcIntArgs):
			locs = append(locs, llcIntArgs[ints])
			ints++
		default:
			locs = append(locs, -1-stack)
			stack++
		}
	}
	return locs
}

func (l *llcX86) entryState() *llcState {
	st := &llcState{slots: map[int64]llcVal{0: {kind: llcEntry, reg: -1}}}
	for _, r := range llcCalleeSaved {
		st.regs[r] = llcVal{kind: llcEntry, reg: int8(r)}
	}
	for _, loc := range l.params {
		if loc >= 0 {
			st.regs[loc] = llcAny
		} else {
			st.slots[l.paramSlot(loc)] = llcAny
		}
	}
	return st
}

// liftBlock lifts b's instructions from state st into l.out and returns its
// terminator.
func (l *llcX86) liftBlock(b *llcBlock, st *llcState) (Term, error) {
	for i := b.start; i < b.end; i++ {
		mi := &l.insts[i]
		term, done, err := l.step(st, mi, i)
		if err != nil {
			return Term{}, fmt.Errorf("%#x %v: %w", mi.pc-l.sym.addr, mi.x, err)
		}
		if done {
			return term, nil
		}
	}
	if b.end >= len(l.insts) {
		return Term{}, fmt.Errorf("control runs off the end of the code")
	}
	return Term{Kind: TermBranch, Then: llcLabel(b.end)}, nil
}

// gpr maps a general-purpose register operand to its location and size.
func gpr(a x86asm.Arg) (int, int, bool) {
	if r, isReg := a.(x86asm.Reg); isReg && r >= x86asm.AX && r <= x86asm.R15W {
		return int(r - x86asm.AX), 16, true
	}
	r, size, ok := x86AsmReg(a)
	if !ok || r >= 16 {
		return 0, 0, false
	}
	return r, size, true
}

func xmm(a x86asm.Arg) (int, bool) {
	r, ok := a.(x86asm.Reg)
	if !ok || r < x86asm.X0 || r > x86asm.X15 {
		return 0, false
	}
	return llcXMM0 + int(r-x86asm.X0), true
}

// mem resolves memory operand m of instruction mi.
func (l *llcX86) mem(st *llcState, mi *llcInst, m x86asm.Mem) (llcMem, error) {
	if m.Segment != 0 {
		// A module with threads keeps each thread's arena pointer at
		// %fs:0 (llvmRuntimeX86).
		if m.Segment != x86asm.FS || m.Base != 0 || m.Index != 0 || m.Disp != 0 || l.data.arena == nil {
			return llcMem{}, fmt.Errorf("segment override")
		}
		return llcMem{arena: true}, nil
	}
	if m.Base == x86asm.RIP {
		if m.Index != 0 {
			return llcMem{}, fmt.Errorf("indexed RIP-relative operand")
		}
		return llcMem{isGlobal: true, global: mi.pc + uint64(mi.x.Len) + uint64(m.Disp)}, nil
	}
	addr := llcMem{base: immediate(0), scale: m.Scale, disp: m.Disp}
	if m.Base != 0 {
		r, size, ok := gpr(m.Base)
		if !ok || size != 64 {
			return llcMem{}, fmt.Errorf("base %v", m.Base)
		}
		base := llcVal{kind: llcSP, off: st.sp}
		if r != x86RSP {
			base = st.regs[r]
		}
		if base.kind == llcSP {
			if m.Index != 0 {
				return llcMem{}, fmt.Errorf("indexed stack operand")
			}
			return llcMem{stack: true, off: base.off + m.Disp}, nil
		}
		if !base.word() {
			return llcMem{}, fmt.Errorf("base of %v holds no lifted value", m)
		}
		addr.base = regValue(r)
		if base.known {
			addr.base = immediate(base.c)
		}
	}
	if m.Index != 0 {
		r, size, ok := gpr(m.Index)
		if !ok || size != 64 || r == x86RSP {
			return llcMem{}, fmt.Errorf("index %v", m.Index)
		}
		if !st.regs[r].word() {
			return llcMem{}, fmt.Errorf("index of %v holds no lifted value", m)
		}
		addr.index, addr.indexed = regValue(r), true
	}
	return addr, nil
}

// read is operand a's low size bits, zero-extended, and what is known
// of them. Only lifted values are read.
func (l *llcX86) read(st *llcState, mi *llcInst, a x86asm.Arg, size int) (Value, llcVal, error) {
	switch a := a.(type) {
	case x86asm.Imm:
		v := uint64(int64(a)) & mask(size)
		return immediate(v), llcConst(v), nil
	case x86asm.Mem:
		m, err := l.mem(st, mi, a)
		if err != nil {
			return Value{}, llcVal{}, err
		}
		return l.load(st, m, size/8)
	case x86asm.Reg:
		if r, ok := xmm(a); ok {
			if !st.regs[r].word() {
				return Value{}, llcVal{}, fmt.Errorf("%v holds no lifted value", a)
			}
			return regValue(r), st.regs[r], nil
		}
		r, _, ok := gpr(a)
		if !ok || r == x86RSP {
			return Value{}, llcVal{}, fmt.Errorf("register %v", a)
		}
		v := st.regs[r]
		if v.kind != llcDef || int(v.bits) < size {
			return Value{}, llcVal{}, fmt.Errorf("%v holds no lifted value", a)
		}
		if v.known {
			c := v.c & mask(size)
			return immediate(c), llcConst(c), nil
		}
		if v.bits < 64 {
			t, lz := l.truncate(regValue(r), 0, size)
			return t, llcWord(lz), nil
		}
		t, lz := l.truncate(regValue(r), int(v.lz), size)
		return t, llcWord(lz), nil
	}
	return Value{}, llcVal{}, fmt.Errorf("operand %v", a)
}

// write sets operand a to v, the zero-extended result of a size-bit
// operation (a 32-bit write zero-extends; a byte or word write keeps the
// register's other bits).
func (l *llcX86) write(st *llcState, mi *llcInst, a x86asm.Arg, size int, v Value, info llcVal) error {
	switch a := a.(type) {
	case x86asm.Mem:
		m, err := l.mem(st, mi, a)
		if err != nil {
			return err
		}
		return l.store(st, m, size/8, v, info)
	case x86asm.Reg:
		if r, ok := xmm(a); ok {
			l.set(st, r, v, info)
			return nil
		}
		r, _, ok := gpr(a)
		if !ok || r == x86RSP {
			return fmt.Errorf("register %v", a)
		}
		if size >= 32 {
			l.set(st, r, v, info)
			return nil
		}
		old := st.regs[r]
		switch {
		case !old.word():
			// The other bits stay unknown: only the low ones are lifted.
			l.set(st, r, v, info)
			st.regs[r] = llcVal{kind: llcDef, bits: uint8(size)}
		case int(old.lz) >= 64-size || old.known && old.c&^mask(size) == 0:
			info.lz = max(info.lz, uint8(64-size))
			l.set(st, r, v, info)
		case old.known && info.known:
			l.set(st, r, v, llcConst(old.c&^mask(size)|info.c))
		default:
			keep := l.op(OpAnd, regValue(r), immediate(^mask(size)))
			l.set(st, r, l.op(OpOr, keep, v), llcWord(int(old.lz)))
		}
		return nil
	}
	return fmt.Errorf("destination %v", a)
}

// set moves v into location r.
func (l *llcX86) set(st *llcState, r int, v Value, info llcVal) {
	if info.known {
		v = immediate(info.c)
	}
	if v != regValue(r) {
		l.emit(Inst{Op: OpMov, Dst: regValue(r), A: v})
	}
	st.regs[r] = info
}

// setFlags records the flags of an operation of size bits over the
// lifted values f0 and f1.
func (l *llcX86) setFlags(st *llcState, kind llcFlagKind, size int, f0, f1 Value, i0, i1 llcVal) {
	l.emit(Inst{Op: OpMov, Dst: regValue(llcFlag0), A: f0})
	l.emit(Inst{Op: OpMov, Dst: regValue(llcFlag0 + 1), A: f1})
	st.flags = llcFlags{kind: kind, size: uint8(size), lz0: i0.lz, lz1: i1.lz, known1: i1.known, c1: i1.c}
}

// condition is the condition a jcc, setcc or cmovcc op tests on the
// current flags.
func (l *llcX86) condition(st *llcState, op x86asm.Op) (llcCond, error) {
	f := st.flags
	if f.kind == flagsNone {
		return llcCond{}, fmt.Errorf("flags not set by a lifted operation")
	}
	cc, ok := llcCondCode(op)
	if !ok {
		return llcCond{}, fmt.Errorf("condition of %v", op)
	}
	if f.kind == flagsZero && cc != "e" && cc != "ne" {
		return llcCond{}, fmt.Errorf("%s after a bit scan", cc)
	}
	if f.kind == flagsBit {
		// CF is the tested bit.
		switch cc {
		case "b":
			return llcCond{cmp: CondNZ, a: regValue(llcFlag0)}, nil
		case "ae":
			return llcCond{cmp: CondNZ, a: l.not(regValue(llcFlag0))}, nil
		}
		return llcCond{}, fmt.Errorf("%s after bt", cc)
	}
	size := int(f.size)
	f0, f1 := regValue(llcFlag0), regValue(llcFlag0+1)
	cmpSigned := func(c Cond, a Value, la int, b Value, lb int) llcCond {
		return llcCond{cmp: c, a: l.signExtend(a, la, size), b: l.signExtend(b, lb, size)}
	}
	cmpUnsigned := func(c Cond, a, b Value) llcCond {
		if size < 64 {
			return llcCond{cmp: c, a: a, b: b} // zero-extended: below 2⁶³
		}
		flip := func(v Value) Value {
			if v.Kind == Immediate {
				return immediate(v.Imm ^ 1<<63)
			}
			return l.op(OpXor, v, immediate(1<<63))
		}
		return llcCond{cmp: c, a: flip(a), b: flip(b)}
	}
	signOf := func(r Value) llcCond {
		if size == 64 {
			return llcCond{cmp: CondLt, a: r, b: immediate(0)}
		}
		return llcCond{cmp: CondNe, a: l.op(OpAnd, r, immediate(1<<uint(size-1))), b: immediate(0)}
	}
	result := func() Value {
		var r Value
		switch f.kind {
		case flagsSub:
			r = l.op(OpSub, f0, f1)
		case flagsAdd:
			r = l.op(OpAdd, f0, f1)
		case flagsInc:
			r = l.op(OpAdd, f0, immediate(1))
		case flagsDec:
			r = l.op(OpAdd, f0, immediate(^uint64(0)))
		case flagsNeg:
			r = l.op(OpSub, immediate(0), f0)
		default:
			return f0
		}
		r, _ = l.truncate(r, 0, size)
		return r
	}
	var c llcCond
	neg := false
	switch cc {
	case "e", "ne", "s", "ns":
		neg = cc == "ne" || cc == "ns"
		switch {
		case f.kind == flagsUcomi:
			return l.ucomi(cc)
		case f.kind == flagsSub && cc[len(cc)-1] == 'e':
			c = llcCond{cmp: CondEq, a: f0, b: f1}
			if f.known1 {
				c.b = immediate(f.c1)
			}
		case cc[len(cc)-1] == 'e' && (f.kind == flagsInc || f.kind == flagsDec || f.kind == flagsNeg ||
			f.kind == flagsAdd && f.known1):
			// The result is 0 exactly when F0 is its negated addend.
			zero := map[llcFlagKind]uint64{flagsInc: ^uint64(0), flagsDec: 1, flagsNeg: 0, flagsAdd: -f.c1}[f.kind]
			c = llcCond{cmp: CondEq, a: f0, b: immediate(zero & mask(size))}
		case cc[len(cc)-1] == 'e':
			c = llcCond{cmp: CondEq, a: result(), b: immediate(0)}
		default:
			c = signOf(result())
		}
	case "l", "ge", "le", "g":
		cmp := map[string]Cond{"l": CondLt, "ge": CondGe, "le": CondLe, "g": CondGt}[cc]
		switch f.kind {
		case flagsSub:
			return cmpSigned(cmp, f0, int(f.lz0), f1, int(f.lz1)), nil
		case flagsLogic:
			return cmpSigned(cmp, f0, int(f.lz0), immediate(0), 64), nil
		}
		return llcCond{}, fmt.Errorf("%s after %d", cc, f.kind)
	case "b", "ae", "be", "a":
		cmp := map[string]Cond{"b": CondLt, "ae": CondGe, "be": CondLe, "a": CondGt}[cc]
		switch f.kind {
		case flagsSub:
			return cmpUnsigned(cmp, f0, f1), nil
		case flagsUcomi:
			return l.ucomi(cc)
		case flagsAdd:
			// CF: the sum wrapped, so its truncation is below F0.
			if cc == "b" || cc == "ae" {
				return cmpUnsigned(cmp, result(), f0), nil
			}
		case flagsNeg:
			// CF = F0 ≠ 0 and ZF = F0 = 0: at most always holds.
			switch cc {
			case "b":
				return llcCond{cmp: CondNe, a: f0, b: immediate(0)}, nil
			case "ae":
				return llcCond{cmp: CondEq, a: f0, b: immediate(0)}, nil
			case "be":
				return llcCond{cmp: CondNZ, a: immediate(1)}, nil
			}
			return llcCond{cmp: CondNZ, a: immediate(0)}, nil
		case flagsLogic:
			// CF = 0: below never holds; at most is zero.
			switch cc {
			case "b":
				return llcCond{cmp: CondNZ, a: immediate(0)}, nil
			case "ae":
				return llcCond{cmp: CondNZ, a: immediate(1)}, nil
			case "be":
				return llcCond{cmp: CondEq, a: f0, b: immediate(0)}, nil
			}
			return llcCond{cmp: CondNe, a: f0, b: immediate(0)}, nil
		}
		return llcCond{}, fmt.Errorf("%s after %d", cc, f.kind)
	case "o", "no":
		if size != 64 {
			return llcCond{}, fmt.Errorf("overflow of a %d-bit operation", size)
		}
		neg = cc == "no"
		switch f.kind {
		case flagsSub:
			// (a ⊕ b) ∧ (a ⊕ r) negative.
			r := result()
			c = llcCond{cmp: CondLt, a: l.op(OpAnd, l.op(OpXor, f0, f1), l.op(OpXor, f0, r)), b: immediate(0)}
		case flagsAdd:
			r := result()
			c = llcCond{cmp: CondLt, a: l.op(OpAnd, l.op(OpXor, f0, r), l.op(OpXor, f1, r)), b: immediate(0)}
		case flagsLogic:
			c = llcCond{cmp: CondNZ, a: immediate(0)}
		case flagsNeg, flagsDec:
			// −F0 and F0 − 1 overflow exactly at F0 = −2⁶³.
			c = llcCond{cmp: CondEq, a: f0, b: immediate(1 << 63)}
		case flagsInc:
			c = llcCond{cmp: CondEq, a: f0, b: immediate(1<<63 - 1)}
		default:
			return llcCond{}, fmt.Errorf("%s after %d", cc, f.kind)
		}
	case "p", "np":
		if f.kind == flagsUcomi {
			return l.ucomi(cc)
		}
		return llcCond{}, fmt.Errorf("parity")
	default:
		return llcCond{}, fmt.Errorf("condition %s", cc)
	}
	if neg {
		if c.cmp == CondNZ {
			return llcCond{cmp: CondNZ, a: l.not(c.a)}, nil
		}
		c.cmp = negate(c.cmp)
	}
	return c, nil
}

// ucomi is a condition after ucomisd F0, F1 over P = F0 ≤ F1 and Q = F1
// ≤ F0 (fle), which hold together exactly when the operands are equal
// and both fail exactly when they are unordered: ZF = PF = CF = 1 when
// unordered, ZF when equal, CF when F0 < F1.
func (l *llcX86) ucomi(cc string) (llcCond, error) {
	f0, f1 := regValue(llcFlag0), regValue(llcFlag0+1)
	p, q := l.op(OpFLe, f0, f1), l.op(OpFLe, f1, f0)
	var v Value
	switch cc {
	case "a": // F0 > F1: Q ∧ ¬P
		v = l.op(OpAnd, q, l.not(p))
	case "ae": // ¬CF: Q
		v = q
	case "b": // CF: ¬Q
		v = l.not(q)
	case "be": // CF ∨ ZF: ¬(Q ∧ ¬P)
		v = l.not(l.op(OpAnd, q, l.not(p)))
	case "e": // ZF: P = Q
		v = l.not(l.op(OpXor, p, q))
	case "ne":
		v = l.op(OpXor, p, q)
	case "p": // unordered: ¬P ∧ ¬Q
		v = l.not(l.op(OpOr, p, q))
	case "np":
		v = l.op(OpOr, p, q)
	default:
		return llcCond{}, fmt.Errorf("%s after ucomisd", cc)
	}
	return llcCond{cmp: CondNZ, a: v}, nil
}

// llcCondCode is the condition-code suffix of a jcc, setcc or cmovcc.
func llcCondCode(op x86asm.Op) (string, bool) {
	s := op.String()
	for _, p := range []string{"CMOV", "SET", "J"} {
		if cc, ok := strings.CutPrefix(s, p); ok {
			switch cc {
			case "E", "NE", "S", "NS", "L", "GE", "LE", "G", "B", "AE", "BE", "A", "O", "NO", "P", "NP":
				return strings.ToLower(cc), true
			}
		}
	}
	return "", false
}

// operandSize is the size in bits of operand a of mi.
func operandSize(mi *llcInst, a x86asm.Arg) int {
	switch a := a.(type) {
	case x86asm.Reg:
		if _, size, ok := x86AsmReg(a); ok {
			return size
		}
		if a >= x86asm.AX && a <= x86asm.R15W {
			return 16
		}
	case x86asm.Mem:
		return mi.x.MemBytes * 8
	}
	return mi.x.DataSize
}

// clobberCall forgets what a call destroys: the caller-saved registers,
// every XMM register, the flags and the stack below the stack pointer.
func clobberCall(st *llcState) {
	for _, r := range llcCallerSaved {
		st.regs[r] = llcVal{}
	}
	for x := range 16 {
		for j := range 4 {
			st.regs[laneLoc(x, j)] = llcVal{}
		}
	}
	st.flags = llcFlags{}
	for k := range st.slots {
		if k < st.sp {
			delete(st.slots, k)
		}
	}
}

// returnState checks the frame at a return, or at a tail jump to a
// callee freeing calleePops bytes of stack arguments: the stack pointer
// is where the return address is, which the callee's return leaves
// where this function's would (callee-pops), the callee-saved registers
// hold their entry values.
func (l *llcX86) returnState(st *llcState, calleePops int64) error {
	if st.sp+calleePops != l.pops {
		return fmt.Errorf("stack pointer %+d at return, freeing %d of %d bytes", st.sp, calleePops, l.pops)
	}
	for _, r := range llcCalleeSaved {
		if v := st.regs[r]; v.kind != llcEntry || int(v.reg) != r {
			return fmt.Errorf("callee-saved register %d not restored", r)
		}
	}
	if v := st.slots[st.sp]; v.kind != llcEntry || v.reg != -1 {
		return fmt.Errorf("return address overwritten")
	}
	return nil
}

// resultLoc is the location of a result of class c.
func resultLoc(c Class) int {
	if c == ClassFloat {
		return llcXMM0
	}
	return x86RAX
}

// call lifts a call to the function at t (tail: a jump to it, which
// returns to the caller). A MIR callee frees its stack arguments
// (llcPops), a runtime helper none.
func (l *llcX86) call(st *llcState, t uint64, tail bool) (Term, bool, error) {
	name := l.symbolAt(t)
	if !tail && (st.sp-8)%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	word := func(r int) (Value, error) {
		if !st.regs[r].word() {
			return Value{}, fmt.Errorf("argument register %d holds no lifted value", r)
		}
		if st.regs[r].known {
			return immediate(st.regs[r].c), nil
		}
		return regValue(r), nil
	}
	if name == llvmExit {
		// The exit never returns: the frame is no matter.
		v, err := word(x86RDI)
		if err != nil {
			return Term{}, false, err
		}
		return Term{Kind: TermExit, Value: v}, true, nil
	}
	var result Class
	spawned := ""
	if l.data.arena != nil {
		for i, target := range l.m.SpawnTargets() {
			if name == LLVMSpawnHelper(i) {
				spawned = target
			}
		}
	}
	if spawned != "" || name == llvmJoin && l.data.arena != nil {
		// The runtime's thread helpers (llvmRuntimeX86) on the task in
		// rdi: spawn has no result, join's is in rax.
		if tail {
			if err := l.returnState(st, 0); err != nil {
				return Term{}, false, err
			}
		}
		task, err := word(x86RDI)
		if err != nil {
			return Term{}, false, err
		}
		inst := Inst{Op: OpJoin, Dst: regValue(x86RAX), Args: []Value{task}}
		if spawned != "" {
			inst = Inst{Op: OpSpawn, Target: spawned, Args: []Value{task}}
		}
		l.emit(inst)
		clobberCall(st)
		if name == llvmJoin {
			st.regs[x86RAX] = llcAny
		}
		if tail {
			if name != llvmJoin || l.fn.Result != ClassInt {
				return Term{}, false, fmt.Errorf("tail call of %s", name)
			}
			l.tailJumped = true
			return Term{Kind: TermReturn, Value: regValue(x86RAX)}, true, nil
		}
		return Term{}, false, nil
	}
	if op, ok := llvmHelperOps[name]; ok {
		if tail {
			if err := l.returnState(st, 0); err != nil {
				return Term{}, false, err
			}
		}
		a, err := word(x86RDI)
		if err != nil {
			return Term{}, false, err
		}
		inst := Inst{Op: op, Dst: regValue(x86RAX), A: a}
		if op != OpAlloc {
			if inst.B, err = word(x86RSI); err != nil {
				return Term{}, false, err
			}
		}
		l.emit(inst)
	} else if callee, ok := l.names[t]; ok {
		sig, _ := l.m.Signature(callee)
		pops := l.llcPops(callee, sig)
		if tail {
			if err := l.returnState(st, pops); err != nil {
				return Term{}, false, err
			}
		}
		args, err := l.args(st, sig, tail)
		if err != nil {
			return Term{}, false, err
		}
		l.emit(Inst{Op: OpCall, Dst: regValue(resultLoc(sig.Result)), Target: callee, Args: args})
		result = sig.Result
		if !tail {
			st.sp += pops
		}
	} else {
		return Term{}, false, fmt.Errorf("call of %#x (%s)", t, name)
	}
	clobberCall(st)
	st.regs[resultLoc(result)] = llcAny
	if tail {
		if result != l.fn.Result {
			return Term{}, false, fmt.Errorf("tail call with another result class")
		}
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(resultLoc(result))}, true, nil
	}
	return Term{}, false, nil
}

// args reads the arguments of a call by sig: registers, then the stack
// words from the stack pointer up, above the return address for a tail
// jump.
func (l *llcX86) args(st *llcState, sig Signature, tail bool) ([]Value, error) {
	base := st.sp
	if tail {
		base += 8
	}
	var out []Value
	for _, loc := range paramLocs(sig) {
		if loc >= 0 {
			if !st.regs[loc].word() {
				return nil, fmt.Errorf("argument register %d holds no lifted value", loc)
			}
			out = append(out, regValue(loc))
			continue
		}
		off := base + int64(8*(-1-loc))
		if v, ok := st.slots[off]; !ok || !v.word() {
			return nil, fmt.Errorf("stack argument at %d holds no lifted value", off)
		}
		out = append(out, l.slotValue(off))
	}
	return out, nil
}

// syscall lifts a system call: exit_group ends the program; any other
// is the OpSys whose number and constant arguments the registers hold.
func (l *llcX86) syscall(st *llcState) (Term, bool, error) {
	rax := st.regs[x86RAX]
	if !rax.word() || !rax.known {
		return Term{}, false, fmt.Errorf("system call with an unknown number")
	}
	if rax.c == x86ExitGroup {
		if !st.regs[x86RDI].word() {
			return Term{}, false, fmt.Errorf("exit status holds no lifted value")
		}
		return Term{Kind: TermExit, Value: regValue(x86RDI)}, true, nil
	}
	var found []Inst
	for kind, numbers := range linuxNumbers {
		if numbers[0] != rax.c {
			continue
		}
		call, err := linuxSyscall(kind, X86_64)
		if err != nil {
			return Term{}, false, err
		}
		args := map[int]Value{}
		ok := true
		for i, a := range call.args {
			r := x86SysRegs[i]
			v := st.regs[r]
			switch {
			case !v.word():
				ok = false
			case a.operand < 0:
				ok = ok && v.known && v.c == a.value
			default:
				if prev, seen := args[a.operand]; seen && !l.sameValue(prev.ID, r) {
					// One operand in two registers: both must be it.
					ok = false
				}
				args[a.operand] = regValue(r)
			}
		}
		// The operands the kernel reads, in order (llvmSysOperands).
		var operands []Value
		for _, i := range sysOperands(call) {
			operands = append(operands, args[i])
		}
		if ok {
			found = append(found, Inst{Op: OpSys, Dst: regValue(x86RAX), Target: kind, Args: operands})
		}
	}
	if len(found) != 1 {
		return Term{}, false, fmt.Errorf("system call %d matches %d operations", rax.c, len(found))
	}
	l.emit(found[0])
	st.regs[x86RAX] = llcAny
	st.regs[x86RCX], st.regs[x86R11] = llcVal{}, llcVal{}
	return Term{}, false, nil
}

// copyLoc moves what source holds (a lifted value, or an entry value or
// stack address the lift only tracks) into a 64-bit register or stack
// word.
func (l *llcX86) copyLoc(st *llcState, mi *llcInst, dst, src x86asm.Arg) (bool, error) {
	var info llcVal
	var v Value
	switch s := src.(type) {
	case x86asm.Reg:
		r, size, ok := gpr(s)
		if !ok || size != 64 {
			return false, nil
		}
		if r == x86RSP {
			info = llcVal{kind: llcSP, off: st.sp}
		} else {
			info, v = st.regs[r], regValue(r)
		}
	case x86asm.Mem:
		m, err := l.mem(st, mi, s)
		if err != nil || !m.stack || mi.x.MemBytes != 8 {
			return false, err
		}
		info, v = st.slots[m.off], l.slotValue(m.off)
	default:
		return false, nil
	}
	if info.word() {
		return false, nil
	}
	switch d := dst.(type) {
	case x86asm.Reg:
		r, size, ok := gpr(d)
		if !ok || size != 64 {
			return false, nil
		}
		if r == x86RSP {
			if info.kind != llcSP {
				return false, fmt.Errorf("stack pointer set to no stack address")
			}
			st.sp = info.off
			return true, nil
		}
		if info.kind == llcDef {
			// A partly lifted value: only its low bits are known.
			l.emit(Inst{Op: OpMov, Dst: regValue(r), A: v})
		}
		st.regs[r] = info
		return true, nil
	case x86asm.Mem:
		m, err := l.mem(st, mi, d)
		if err != nil || !m.stack || mi.x.MemBytes != 8 {
			return false, err
		}
		if info.kind == llcDef {
			return false, fmt.Errorf("partly lifted value stored")
		}
		return true, l.store(st, m, 8, v, info)
	}
	return false, nil
}

// step lifts one instruction; done reports the end of the block with
// term.
func (l *llcX86) step(st *llcState, mi *llcInst, i int) (term Term, done bool, err error) {
	in := &mi.x
	if mi.vex != nil {
		return Term{}, false, l.liftVEX(st, mi)
	}
	if in.Prefix[0] != 0 {
		for _, p := range in.Prefix {
			if p == 0 {
				break
			}
			if p&0xff == x86asm.PrefixLOCK&0xff {
				return l.locked(st, mi)
			}
		}
	}
	arg := func(k int) x86asm.Arg { return in.Args[k] }
	switch op := in.Op; op {
	case x86asm.NOP, x86asm.PREFETCHT0, x86asm.PREFETCHT1, x86asm.PREFETCHT2, x86asm.PREFETCHNTA:
		return Term{}, false, nil
	case x86asm.UD2, x86asm.INT:
		return l.fault(), true, nil
	case x86asm.MFENCE:
		l.emit(Inst{Op: OpFence})
		return Term{}, false, nil
	case x86asm.RET:
		// ret imm16 frees the stack arguments (llcPops).
		var freed int64
		if imm, ok := in.Args[0].(x86asm.Imm); ok {
			freed = int64(imm)
		}
		if freed != l.pops {
			return Term{}, false, fmt.Errorf("return freeing %d of %d bytes of stack arguments", freed, l.pops)
		}
		if err := l.returnState(st, l.pops); err != nil {
			return Term{}, false, err
		}
		r := resultLoc(l.fn.Result)
		if !st.regs[r].word() {
			return Term{}, false, fmt.Errorf("result holds no lifted value")
		}
		return Term{Kind: TermReturn, Value: regValue(r)}, true, nil
	case x86asm.SYSCALL:
		term, done, err := l.syscall(st)
		if err != nil || done {
			return term, done, err
		}
		return Term{Kind: TermBranch, Then: llcLabel(i + 1)}, true, nil
	case x86asm.CALL:
		t, ok := mi.target()
		if !ok {
			return l.callIndirect(st, mi, false)
		}
		term, done, err := l.call(st, t, false)
		return term, done, err
	case x86asm.JMP:
		t, ok := mi.target()
		switch {
		case !ok:
			// An indirect tail jump.
			return l.callIndirect(st, mi, true)
		case l.inside(t) && t != l.sym.addr:
			return Term{Kind: TermBranch, Then: llcLabel(l.index[t])}, true, nil
		case t == l.sym.addr:
			// A jump to the function's start runs it again (a self
			// tail call): the frame must be the entry's.
			if err := l.returnState(st, l.pops); err != nil {
				return Term{}, false, err
			}
			return Term{Kind: TermBranch, Then: llcLabel(0)}, true, nil
		}
		return l.call(st, t, true)
	case x86asm.PUSH:
		if st.sp-8 < -1<<20 {
			return Term{}, false, fmt.Errorf("frame too large")
		}
		if r, size, ok := gpr(arg(0)); ok && size == 64 && r != x86RSP {
			v := st.regs[r]
			if v.kind == llcDef && !v.word() {
				v = llcVal{}
			}
			st.sp -= 8
			return Term{}, false, l.store(st, llcMem{stack: true, off: st.sp}, 8, regValue(r), v)
		}
		// A memory source is addressed with the stack pointer before
		// the push decrements it (Intel SDM vol. 2, PUSH).
		v, info, err := l.read(st, mi, arg(0), 64)
		if err != nil {
			return Term{}, false, err
		}
		st.sp -= 8
		return Term{}, false, l.store(st, llcMem{stack: true, off: st.sp}, 8, v, info)
	case x86asm.POP:
		r, size, ok := gpr(arg(0))
		if !ok || size != 64 || r == x86RSP {
			return Term{}, false, fmt.Errorf("pop into %v", arg(0))
		}
		v := st.slots[st.sp]
		if v.kind == llcDef {
			l.emit(Inst{Op: OpMov, Dst: regValue(r), A: l.slotValue(st.sp)})
		}
		st.regs[r] = v
		st.sp += 8
		l.dropBelow(st)
		return Term{}, false, nil
	}
	switch in.Op {
	case x86asm.BSR, x86asm.BSF:
		return Term{}, false, l.bitScan(st, mi, i)
	case x86asm.SBB:
		return Term{}, false, l.sbb(st, mi)
	}
	if isJump(in.Op) {
		t, _ := mi.target()
		c, err := l.condition(st, in.Op)
		if err != nil {
			return Term{}, false, err
		}
		if !l.inside(t) {
			return Term{}, false, fmt.Errorf("conditional jump out of the function")
		}
		return Term{Kind: TermIf, Cmp: c.cmp, A: c.a, B: c.b, Then: llcLabel(l.index[t]), Else: llcLabel(i + 1)}, true, nil
	}
	return Term{}, false, l.data1(st, mi)
}

// dropBelow forgets the stack words below the red zone, which a signal
// handler may overwrite.
func (l *llcX86) dropBelow(st *llcState) {
	for k := range st.slots {
		if k < st.sp-128 {
			delete(st.slots, k)
		}
	}
}

// data1 lifts an instruction that computes: moves, arithmetic, compares,
// conditional moves and sets, floating point.
func (l *llcX86) data1(st *llcState, mi *llcInst) error {
	in := &mi.x
	arg := func(k int) x86asm.Arg { return in.Args[k] }
	if r, ok := arg(0).(x86asm.Reg); ok && r == x86asm.RSP {
		return l.stackPointer(st, mi)
	}
	switch op := in.Op; op {
	case x86asm.MOV:
		if done, err := l.copyLoc(st, mi, arg(0), arg(1)); done || err != nil {
			return err
		}
		size := operandSize(mi, arg(0))
		v, info, err := l.read(st, mi, arg(1), size)
		if err != nil {
			return err
		}
		return l.write(st, mi, arg(0), size, v, info)
	case x86asm.MOVZX, x86asm.MOVSX, x86asm.MOVSXD:
		from, to := operandSize(mi, arg(1)), operandSize(mi, arg(0))
		v, info, err := l.read(st, mi, arg(1), from)
		if err != nil {
			return err
		}
		if op != x86asm.MOVZX {
			v = l.signExtend(v, int(info.lz), from)
			info = llcAny
			if to == 32 {
				v, _ = l.truncate(v, 0, 32)
				info = llcWord(32)
			}
		}
		return l.write(st, mi, arg(0), max(to, 32), v, info)
	case x86asm.LEA:
		return l.lea(st, mi)
	case x86asm.ADD, x86asm.SUB, x86asm.AND, x86asm.OR, x86asm.XOR, x86asm.CMP, x86asm.TEST:
		return l.alu(st, mi)
	case x86asm.INC, x86asm.DEC, x86asm.NEG, x86asm.NOT:
		size := operandSize(mi, arg(0))
		a, ia, err := l.read(st, mi, arg(0), size)
		if err != nil {
			return err
		}
		var r Value
		kind := map[x86asm.Op]llcFlagKind{x86asm.INC: flagsInc, x86asm.DEC: flagsDec, x86asm.NEG: flagsNeg}[op]
		if op != x86asm.NOT {
			l.setFlags(st, kind, size, a, immediate(0), ia, llcConst(0))
		}
		switch op {
		case x86asm.INC:
			r = l.op(OpAdd, a, immediate(1))
		case x86asm.DEC:
			r = l.op(OpAdd, a, immediate(^uint64(0)))
		case x86asm.NEG:
			r = l.op(OpSub, immediate(0), a)
		default:
			r = l.op(OpXor, a, immediate(^uint64(0)))
		}
		r, lz := l.truncate(r, 0, size)
		return l.write(st, mi, arg(0), size, r, llcWord(lz))
	case x86asm.SHL, x86asm.SHR, x86asm.SAR:
		return l.shift(st, mi)
	case x86asm.IMUL:
		return l.imul(st, mi)
	case x86asm.MUL:
		return l.mulWide(st, mi, OpUMulHi)
	case x86asm.CQO:
		if !st.regs[x86RAX].word() {
			return fmt.Errorf("rax holds no lifted value")
		}
		l.set(st, x86RDX, l.op(OpSar, regValue(x86RAX), immediate(63)), llcAny)
		return nil
	case x86asm.CDQE:
		v, info, err := l.read(st, mi, x86asm.EAX, 32)
		if err != nil {
			return err
		}
		l.set(st, x86RAX, l.signExtend(v, int(info.lz), 32), llcAny)
		return nil
	case x86asm.POPCNT, x86asm.LZCNT, x86asm.TZCNT:
		size := operandSize(mi, arg(0))
		if size != 64 {
			return fmt.Errorf("%d-bit count", size)
		}
		a, _, err := l.read(st, mi, arg(1), 64)
		if err != nil {
			return err
		}
		ops := map[x86asm.Op]Opcode{x86asm.POPCNT: OpPopcnt, x86asm.LZCNT: OpClz, x86asm.TZCNT: OpCtz}
		t := l.newTemp()
		l.emit(Inst{Op: ops[op], Dst: t, A: a})
		st.flags = llcFlags{} // not lifted
		return l.write(st, mi, arg(0), 64, t, llcWord(57))
	case x86asm.XCHG:
		return l.xchg(st, mi)
	case x86asm.BT, x86asm.BTC, x86asm.BTS, x86asm.BTR:
		// CF = bit (offset mod size) of the operand (a register); btc,
		// bts and btr then complement, set or reset that bit.
		if _, isMem := arg(0).(x86asm.Mem); isMem {
			return fmt.Errorf("%v of memory", op)
		}
		size := operandSize(mi, arg(0))
		a, ia, err := l.read(st, mi, arg(0), size)
		if err != nil {
			return err
		}
		var n Value
		if r, _, ok := gpr(arg(1)); ok {
			n, _, err = l.lowByte(st, r)
		} else {
			n, _, err = l.read(st, mi, arg(1), size)
		}
		if err != nil {
			return err
		}
		at := l.op(OpAnd, n, immediate(uint64(size-1)))
		bit := l.op(OpAnd, l.op(OpSar, a, at), immediate(1))
		l.setFlags(st, flagsBit, 64, bit, immediate(0), llcWord(63), llcConst(0))
		if op == x86asm.BT {
			return nil
		}
		one := l.op(OpShl, immediate(1), at)
		var r Value
		lz := 64 - size
		switch op {
		case x86asm.BTC:
			r = l.op(OpXor, a, one)
		case x86asm.BTS:
			r = l.op(OpOr, a, one)
		default:
			r, lz = l.op(OpAnd, a, l.op(OpXor, one, immediate(^uint64(0)))), max(lz, int(ia.lz))
		}
		return l.write(st, mi, arg(0), size, r, llcWord(lz))
	}
	if _, ok := llcCondCode(in.Op); ok {
		if name := in.Op.String(); name[0] == 'S' {
			c, err := l.condition(st, in.Op)
			if err != nil {
				return err
			}
			return l.write(st, mi, arg(0), 8, l.boolean(c), llcWord(63))
		}
		return l.cmov(st, mi)
	}
	if v, ok, err := sseVector(mi); ok || err != nil {
		if err != nil {
			return err
		}
		return l.vector(st, mi, v)
	}
	return l.float(st, mi)
}

// stackPointer lifts an adjustment of the stack pointer by a constant.
func (l *llcX86) stackPointer(st *llcState, mi *llcInst) error {
	in := &mi.x
	imm, ok := in.Args[1].(x86asm.Imm)
	switch {
	case in.Op == x86asm.SUB && ok:
		st.sp -= int64(imm)
	case in.Op == x86asm.ADD && ok:
		st.sp += int64(imm)
	case in.Op == x86asm.LEA:
		m, ok := in.Args[1].(x86asm.Mem)
		if !ok {
			return fmt.Errorf("lea into rsp")
		}
		a, err := l.mem(st, mi, m)
		if err != nil || !a.stack {
			return fmt.Errorf("stack pointer set to no stack address")
		}
		st.sp = a.off
	case in.Op == x86asm.MOV:
		_, err := l.copyLoc(st, mi, in.Args[0], in.Args[1])
		return err
	default:
		return fmt.Errorf("stack pointer update")
	}
	// Up to the return address moved to the top of the function's own
	// stack arguments' area (before a tail jump to a callee taking fewer).
	if st.sp > l.pops || st.sp < -1<<20 || st.sp%8 != 0 {
		return fmt.Errorf("stack pointer %+d", st.sp)
	}
	st.flags = llcFlags{}
	l.dropBelow(st)
	return nil
}

// lea lifts an address computation: a stack address, a data or function
// address, or base + index·scale + disp.
func (l *llcX86) lea(st *llcState, mi *llcInst) error {
	in := &mi.x
	m, ok := in.Args[1].(x86asm.Mem)
	if !ok {
		return fmt.Errorf("lea of %v", in.Args[1])
	}
	r, size, ok := gpr(in.Args[0])
	if !ok || r == x86RSP {
		return fmt.Errorf("lea into %v", in.Args[0])
	}
	a, err := l.mem(st, mi, m)
	if err != nil {
		return err
	}
	switch {
	case a.stack:
		if size != 64 {
			return fmt.Errorf("truncated stack address")
		}
		st.regs[r] = llcVal{kind: llcSP, off: a.off}
		return nil
	case a.isGlobal:
		if size != 64 {
			return fmt.Errorf("truncated address")
		}
		if name, ok := l.names[a.global]; ok {
			t := l.newTemp()
			l.emit(Inst{Op: OpFuncAddr, Dst: t, Target: name})
			l.set(st, r, t, llcAny)
			return nil
		}
		g, ok := l.global(a.global)
		if !ok {
			return fmt.Errorf("address %#x", a.global)
		}
		v, err := l.dataAddr(g)
		if err != nil {
			return err
		}
		l.set(st, r, v, llcAny)
		return nil
	}
	var v Value
	switch {
	case !a.indexed && a.disp == 0:
		v = a.base
	case a.base.Kind == Immediate && a.base.Imm == 0:
		v = l.offset(a)
	default:
		v = l.op(OpAdd, a.base, l.offset(a))
	}
	v, lz := l.truncate(v, 0, size)
	l.set(st, r, v, llcWord(lz))
	return nil
}

// alu lifts the two-operand arithmetic and logic and the compares.
func (l *llcX86) alu(st *llcState, mi *llcInst) error {
	in := &mi.x
	size := operandSize(mi, in.Args[0])
	// xor r, r and sub r, r clear r without reading it.
	if (in.Op == x86asm.XOR || in.Op == x86asm.SUB) && in.Args[0] == in.Args[1] {
		if _, _, ok := gpr(in.Args[0]); ok {
			l.setFlags(st, flagsLogic, size, immediate(0), immediate(0), llcConst(0), llcConst(0))
			return l.write(st, mi, in.Args[0], max(size, 32), immediate(0), llcConst(0))
		}
	}
	a, ia, err := l.read(st, mi, in.Args[0], size)
	if err != nil {
		return err
	}
	b, ib, err := l.read(st, mi, in.Args[1], size)
	if err != nil {
		return err
	}
	var r Value
	lz := 0
	switch in.Op {
	case x86asm.CMP:
		l.setFlags(st, flagsSub, size, a, b, ia, ib)
		return nil
	case x86asm.SUB:
		l.setFlags(st, flagsSub, size, a, b, ia, ib)
		r = l.op(OpSub, a, b)
	case x86asm.ADD:
		l.setFlags(st, flagsAdd, size, a, b, ia, ib)
		r = l.op(OpAdd, a, b)
		lz = max(0, int(min(ia.lz, ib.lz))-1)
	case x86asm.AND, x86asm.TEST:
		if a == b {
			r = a
		} else {
			r = l.op(OpAnd, a, b)
		}
		lz = int(max(ia.lz, ib.lz))
	case x86asm.OR:
		r, lz = l.op(OpOr, a, b), int(min(ia.lz, ib.lz))
	case x86asm.XOR:
		r, lz = l.op(OpXor, a, b), int(min(ia.lz, ib.lz))
	}
	r, lz = l.truncate(r, lz, size)
	switch in.Op {
	case x86asm.AND, x86asm.OR, x86asm.XOR, x86asm.TEST:
		l.setFlags(st, flagsLogic, size, r, immediate(0), llcWord(lz), llcConst(0))
		if in.Op == x86asm.TEST {
			return nil
		}
	}
	return l.write(st, mi, in.Args[0], size, r, llcWord(lz))
}

// shift lifts shl, shr and sar by a constant or by cl.
func (l *llcX86) shift(st *llcState, mi *llcInst) error {
	in := &mi.x
	size := operandSize(mi, in.Args[0])
	a, ia, err := l.read(st, mi, in.Args[0], size)
	if err != nil {
		return err
	}
	var count Value
	var known uint64
	isConst := false
	switch c := in.Args[1].(type) {
	case x86asm.Imm:
		known, isConst = uint64(c)&63, true
		if size < 64 {
			known &= 31
		}
		count = immediate(known)
	case x86asm.Reg:
		if c != x86asm.CL || size != 64 && size != 32 {
			return fmt.Errorf("shift by %v", c)
		}
		// Only cl's low 6 (5) bits count, which OpShl and OpSar mask
		// themselves: a register lifted in its low byte only does.
		if v := st.regs[x86RCX]; v.kind != llcDef || v.bits < 8 {
			return fmt.Errorf("rcx holds no lifted value")
		}
		count = regValue(x86RCX)
		if v := st.regs[x86RCX]; v.known {
			count = immediate(v.c)
		}
		if size == 32 {
			count = l.op(OpAnd, count, immediate(31))
		}
	default:
		return fmt.Errorf("shift by %v", c)
	}
	if isConst && known == 0 {
		return nil // flags and operand unchanged
	}
	var r Value
	lz := 0
	switch in.Op {
	case x86asm.SHL:
		r = l.op(OpShl, a, count)
	case x86asm.SAR:
		r = l.op(OpSar, l.signExtend(a, int(ia.lz), size), count)
		if ia.lz > 0 && size == 64 {
			lz = int(ia.lz)
		}
	case x86asm.SHR:
		if !isConst {
			return fmt.Errorf("logical shift by a register")
		}
		// a ≥ 0 after clearing the bits sar shifted in.
		r = l.op(OpSar, a, count)
		if size == 64 && int(ia.lz) < int(known) {
			r = l.op(OpAnd, r, immediate(mask(64-int(known))))
		}
		lz = int(ia.lz) + int(known)
	}
	r, lz = l.truncate(r, lz, size)
	if isConst {
		// ZF and SF of the result; a shift by cl leaves the flags as they
		// were when cl is 0.
		l.setFlags(st, flagsShift, size, r, immediate(0), llcWord(lz), llcConst(0))
	} else {
		st.flags = llcFlags{}
	}
	return l.write(st, mi, in.Args[0], size, r, llcWord(lz))
}

// imul lifts the two- and three-operand multiplications and the
// one-operand signed high multiplication.
func (l *llcX86) imul(st *llcState, mi *llcInst) error {
	in := &mi.x
	if in.Args[1] == nil {
		return l.mulWide(st, mi, OpMulHi)
	}
	size := operandSize(mi, in.Args[0])
	src, factor := in.Args[0], in.Args[1]
	if in.Args[2] != nil {
		src, factor = in.Args[1], in.Args[2]
	}
	a, _, err := l.read(st, mi, src, size)
	if err != nil {
		return err
	}
	b, _, err := l.read(st, mi, factor, size)
	if err != nil {
		return err
	}
	r, lz := l.truncate(l.op(OpMul, a, b), 0, size)
	st.flags = llcFlags{}
	return l.write(st, mi, in.Args[0], size, r, llcWord(lz))
}

// mulWide lifts the one-operand multiplications: rdx gets the high word
// (op), rax the low.
func (l *llcX86) mulWide(st *llcState, mi *llcInst, op Opcode) error {
	if operandSize(mi, mi.x.Args[0]) != 64 || !st.regs[x86RAX].word() {
		return fmt.Errorf("wide multiplication")
	}
	b, _, err := l.read(st, mi, mi.x.Args[0], 64)
	if err != nil {
		return err
	}
	hi := l.op(op, regValue(x86RAX), b)
	lo := l.op(OpMul, regValue(x86RAX), b)
	l.set(st, x86RDX, hi, llcAny)
	l.set(st, x86RAX, lo, llcAny)
	st.flags = llcFlags{}
	return nil
}

// cmov lifts a conditional move: dst = cond ? src : dst.
func (l *llcX86) cmov(st *llcState, mi *llcInst) error {
	in := &mi.x
	size := operandSize(mi, in.Args[0])
	c, err := l.condition(st, in.Op)
	if err != nil {
		return err
	}
	a, ia, err := l.read(st, mi, in.Args[0], size)
	if err != nil {
		return err
	}
	b, ib, err := l.read(st, mi, in.Args[1], size)
	if err != nil {
		return err
	}
	t := l.newTemp()
	if c.cmp == CondNZ {
		l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondNe, A: c.a, B: immediate(0), C: b, D: a})
	} else {
		l.emit(Inst{Op: OpSelect, Dst: t, Cmp: c.cmp, A: c.a, B: c.b, C: b, D: a})
	}
	return l.write(st, mi, in.Args[0], size, t, llcWord(int(min(ia.lz, ib.lz))))
}

// xchg lifts a register exchange; with memory it is a seq_cst atomic
// exchange (xchg locks implicitly).
func (l *llcX86) xchg(st *llcState, mi *llcInst) error {
	in := &mi.x
	if m, ok := in.Args[0].(x86asm.Mem); ok {
		return l.atomic(st, mi, m, atomicSet, in.Args[1])
	}
	if m, ok := in.Args[1].(x86asm.Mem); ok {
		return l.atomic(st, mi, m, atomicSet, in.Args[0])
	}
	size := operandSize(mi, in.Args[0])
	if size != 64 {
		return fmt.Errorf("%d-bit exchange", size)
	}
	a, ia, err := l.read(st, mi, in.Args[0], 64)
	if err != nil {
		return err
	}
	b, ib, err := l.read(st, mi, in.Args[1], 64)
	if err != nil {
		return err
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpMov, Dst: t, A: a})
	if err := l.write(st, mi, in.Args[0], 64, b, ib); err != nil {
		return err
	}
	return l.write(st, mi, in.Args[1], 64, t, ia)
}

// locked lifts a lock-prefixed instruction: atomic add (xadd), compare
// and swap (cmpxchg), or a fence (lock or of zero into the stack top).
func (l *llcX86) locked(st *llcState, mi *llcInst) (Term, bool, error) {
	in := &mi.x
	m, ok := in.Args[0].(x86asm.Mem)
	if !ok {
		return Term{}, false, fmt.Errorf("lock without memory")
	}
	switch in.Op {
	case x86asm.XADD:
		return Term{}, false, l.atomic(st, mi, m, atomicAdd, in.Args[1])
	case x86asm.CMPXCHG:
		return Term{}, false, l.atomic(st, mi, m, atomicCAS, in.Args[1])
	case x86asm.ADD, x86asm.SUB, x86asm.INC, x86asm.DEC:
		// An atomic add whose old value only sets the flags.
		if mi.x.MemBytes != 8 {
			return Term{}, false, fmt.Errorf("%d-byte atomic", mi.x.MemBytes)
		}
		base, index, err := l.atomicAddr(st, mi, m)
		if err != nil {
			return Term{}, false, err
		}
		v, iv := immediate(1), llcConst(1)
		switch in.Op {
		case x86asm.DEC:
			v, iv = immediate(^uint64(0)), llcConst(^uint64(0))
		case x86asm.ADD, x86asm.SUB:
			if v, iv, err = l.read(st, mi, in.Args[1], 64); err != nil {
				return Term{}, false, err
			}
		}
		addend := v
		if in.Op == x86asm.SUB {
			addend = l.op(OpSub, immediate(0), v)
		}
		old := l.newTemp()
		l.emit(Inst{Op: OpAtomic, Dst: old, Target: atomicAdd, Args: []Value{base, index, addend}})
		kind := map[x86asm.Op]llcFlagKind{x86asm.ADD: flagsAdd, x86asm.SUB: flagsSub, x86asm.INC: flagsInc, x86asm.DEC: flagsDec}[in.Op]
		if in.Op == x86asm.DEC {
			v, iv = immediate(0), llcConst(0)
		}
		l.setFlags(st, kind, 64, old, v, llcAny, iv)
		return Term{}, false, nil
	case x86asm.OR:
		if imm, ok := in.Args[1].(x86asm.Imm); ok && imm == 0 {
			if a, err := l.mem(st, mi, m); err == nil && a.stack && a.off == st.sp {
				l.emit(Inst{Op: OpFence})
				st.flags = llcFlags{}
				return Term{}, false, nil
			}
		}
	}
	return Term{}, false, fmt.Errorf("locked %v", in.Op)
}

// atomicAddr is the word an atomic access of m reaches, as OpAtomic's
// base and word index: computed, or a word of the module's data.
func (l *llcX86) atomicAddr(st *llcState, mi *llcInst, m x86asm.Mem) (Value, Value, error) {
	a, err := l.mem(st, mi, m)
	if err != nil {
		return Value{}, Value{}, err
	}
	if a.isGlobal {
		g, ok := l.global(a.global)
		if !ok || g.sym != l.data.bss {
			return Value{}, Value{}, fmt.Errorf("atomic access of %#x", a.global)
		}
		if a, err = l.dataMem(g); err != nil {
			return Value{}, Value{}, err
		}
	}
	if a.stack {
		return Value{}, Value{}, fmt.Errorf("atomic access of the stack")
	}
	base, index := l.word(a)
	return base, index, nil
}

// atomic lifts a seq_cst read-modify-write of the word m (target names
// the MIR operation): its old value goes to reg (rax for cmpxchg).
func (l *llcX86) atomic(st *llcState, mi *llcInst, m x86asm.Mem, target string, reg x86asm.Arg) error {
	if mi.x.MemBytes != 8 {
		return fmt.Errorf("%d-byte atomic", mi.x.MemBytes)
	}
	base, index, err := l.atomicAddr(st, mi, m)
	if err != nil {
		return err
	}
	v, _, err := l.read(st, mi, reg, 64)
	if err != nil {
		return err
	}
	inst := Inst{Op: OpAtomic, Target: target, Args: []Value{base, index, v}}
	dst := reg
	if target == atomicCAS {
		expected, _, err := l.read(st, mi, x86asm.RAX, 64)
		if err != nil {
			return err
		}
		inst.Args = []Value{base, index, expected, v}
		dst = x86asm.RAX
	}
	t := l.newTemp()
	inst.Dst = t
	l.emit(inst)
	st.flags = llcFlags{}
	return l.write(st, mi, dst, 64, t, llcAny)
}

// float lifts the scalar binary64 instructions.
func (l *llcX86) float(st *llcState, mi *llcInst) error {
	in := &mi.x
	arg := func(k int) x86asm.Arg { return in.Args[k] }
	switch op := in.Op; op {
	case x86asm.ADDSD, x86asm.SUBSD, x86asm.MULSD, x86asm.DIVSD:
		a, _, err := l.read(st, mi, arg(0), 64)
		if err != nil {
			return err
		}
		b, _, err := l.read(st, mi, arg(1), 64)
		if err != nil {
			return err
		}
		ops := map[x86asm.Op]Opcode{x86asm.ADDSD: OpFAdd, x86asm.SUBSD: OpFSub, x86asm.MULSD: OpFMul, x86asm.DIVSD: OpFDiv}
		return l.write(st, mi, arg(0), 64, l.op(ops[op], a, b), llcAny)
	case x86asm.SQRTSD:
		b, _, err := l.read(st, mi, arg(1), 64)
		if err != nil {
			return err
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpFSqrt, Dst: t, A: b})
		return l.write(st, mi, arg(0), 64, t, llcAny)
	case x86asm.UCOMISD, x86asm.COMISD:
		a, _, err := l.read(st, mi, arg(0), 64)
		if err != nil {
			return err
		}
		b, _, err := l.read(st, mi, arg(1), 64)
		if err != nil {
			return err
		}
		l.setFlags(st, flagsUcomi, 64, a, b, llcAny, llcAny)
		return nil
	case x86asm.CVTTSD2SI:
		// The truncation when it fits in 64 bits, else (too large,
		// too small or NaN) the indefinite integer 2⁶³; ftoi saturates
		// instead, so the result is that unless x is not NaN (x ≤ x) and
		// below 2⁶³ (not 2⁶³ ≤ x). Below −2⁶³ both are −2⁶³.
		if operandSize(mi, arg(0)) != 64 {
			return fmt.Errorf("32-bit cvttsd2si")
		}
		x, _, err := l.read(st, mi, arg(1), 64)
		if err != nil {
			return err
		}
		return l.write(st, mi, arg(0), 64, l.truncateToInt(x), llcAny)
	case x86asm.CVTSI2SD:
		size := operandSize(mi, arg(1))
		b, ib, err := l.read(st, mi, arg(1), size)
		if err != nil {
			return err
		}
		b = l.signExtend(b, int(ib.lz), size)
		t := l.newTemp()
		l.emit(Inst{Op: OpIntToFloat, Dst: t, A: b})
		return l.write(st, mi, arg(0), 64, t, llcAny)
	}
	return fmt.Errorf("unsupported instruction")
}

// truncateToInt is cvttsd2si of the binary64 x into 64 bits (see
// float's CVTTSD2SI).
func (l *llcX86) truncateToInt(x Value) Value {
	ordered := l.op(OpFLe, x, x)
	big := l.op(OpFLe, immediate(math.Float64bits(1<<63)), x)
	fits := l.op(OpAnd, ordered, l.not(big))
	t := l.newTemp()
	l.emit(Inst{Op: OpFloatToInt, Dst: t, A: x})
	r := l.newTemp()
	l.emit(Inst{Op: OpSelect, Dst: r, Cmp: CondNe, A: fits, B: immediate(0), C: t, D: immediate(1 << 63)})
	return r
}

// bitScan lifts bsr (bsf): the destination becomes 63 − clz (ctz) of
// a nonzero source and keeps its value for zero, ZF telling which. The
// kept value is AMD's documented behaviour and Intel's, which llc relies
// on (it loads the value for zero, ctlz's 127 or cttz's 64, into the
// destination first). When the destination holds no lifted value, llc
// replaces the result for zero by a following cmove from ZF, with at
// most moves of constants into other registers between, and only that
// lifts: the lifted destination is then the formula at every source,
// which the cmove discards at zero.
func (l *llcX86) bitScan(st *llcState, mi *llcInst, i int) error {
	in := &mi.x
	dst, size, ok := gpr(in.Args[0])
	if !ok || size != 64 || dst == x86RSP {
		return fmt.Errorf("bit scan into %v", in.Args[0])
	}
	kept := st.regs[dst].word()
	if !kept && !l.zeroReplaced(dst, i) {
		return fmt.Errorf("bit scan whose result for zero is undefined")
	}
	src, _, err := l.read(st, mi, in.Args[1], 64)
	if err != nil {
		return err
	}
	var r Value
	if in.Op == x86asm.BSR {
		r = l.op(OpXor, l.op(OpClz, src, Value{}), immediate(63))
	} else {
		r = l.op(OpCtz, src, Value{})
	}
	if kept {
		t := l.newTemp()
		l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondEq, A: src, B: immediate(0), C: regValue(dst), D: r})
		r = t
	}
	l.setFlags(st, flagsZero, 64, src, immediate(0), llcAny, llcConst(0))
	l.set(st, dst, r, llcAny)
	return nil
}

// zeroReplaced reports whether the instructions after the i-th, in its
// block, move constants into registers other than dst until a cmove
// into dst (from ZF).
func (l *llcX86) zeroReplaced(dst, i int) bool {
	for k := i + 1; k < len(l.insts); k++ {
		nx := &l.insts[k]
		if _, starts := l.blocks[k]; starts || nx.vex != nil {
			return false
		}
		switch nx.x.Op {
		case x86asm.MOV:
			r, _, ok := gpr(nx.x.Args[0])
			if _, imm := nx.x.Args[1].(x86asm.Imm); !ok || !imm || r == dst {
				return false
			}
		case x86asm.CMOVE:
			r, size, ok := gpr(nx.x.Args[0])
			return ok && r == dst && size == 64
		default:
			return false
		}
	}
	return false
}

// sbb lifts subtraction with borrow after a compare or subtraction: a −
// b − CF, CF the unsigned a′ < b′ of the flags' operation.
func (l *llcX86) sbb(st *llcState, mi *llcInst) error {
	in := &mi.x
	size := operandSize(mi, in.Args[0])
	if size != 64 && size != 32 {
		return fmt.Errorf("%d-bit sbb", size)
	}
	c, err := l.condition(st, x86asm.JB)
	if err != nil {
		return err
	}
	cf := l.boolean(c)
	var a, b Value
	var ia llcVal
	if in.Args[0] == in.Args[1] {
		// sbb r, r is −CF whatever r holds.
		a, b, ia = immediate(0), immediate(0), llcConst(0)
	} else {
		var err error
		if a, ia, err = l.read(st, mi, in.Args[0], size); err != nil {
			return err
		}
		if b, _, err = l.read(st, mi, in.Args[1], size); err != nil {
			return err
		}
	}
	_ = ia
	r, lz := l.truncate(l.op(OpSub, l.op(OpSub, a, b), cf), 0, size)
	st.flags = llcFlags{}
	return l.write(st, mi, in.Args[0], size, r, llcWord(lz))
}

// lowByte reads general-purpose register r where only its low byte
// counts (a shift count, a bit offset, bzhi's index): a register lifted
// in its low byte alone does. The value's other bits are not its; a
// known value is its low byte.
func (l *llcX86) lowByte(st *llcState, r int) (Value, llcVal, error) {
	x := st.regs[r]
	switch {
	case x.kind != llcDef || x.bits < 8 || r == x86RSP:
		return Value{}, llcVal{}, fmt.Errorf("register %d holds no lifted value", r)
	case x.known:
		return immediate(x.c & 0xff), llcConst(x.c & 0xff), nil
	}
	return regValue(r), llcVal{kind: llcDef, bits: 8}, nil
}

// vexGPR lifts the VEX-encoded general-purpose instructions of BMI1 and
// BMI2 (Intel SDM vol. 2; VEX.W: 64-bit operands, else 32-bit ones
// whose results zero-extend): andn, blsr, blsmsk, blsi, bzhi, mulx,
// shlx, sarx, shrx and rorx. Each reads its operands through read (a
// register or a memory word) and writes its destination register
// through write. The flags they set are the result's ZF and SF (andn
// also CF = OF = 0); mulx, the shifts and rorx leave them. handled is
// false for any other VEX instruction.
func (l *llcX86) vexGPR(st *llcState, mi *llcInst) (handled bool, err error) {
	v := mi.vex
	size := 32
	if v.w {
		size = 64
	}
	reg := func(n int) x86asm.Arg {
		if size == 64 {
			return x86asm.RAX + x86asm.Reg(n)
		}
		return x86asm.EAX + x86asm.Reg(n)
	}
	rm := x86asm.Arg(v.mem)
	if v.rmReg >= 0 {
		rm = reg(v.rmReg)
	}
	type key struct{ m, pp, op byte }
	k := key{v.m, v.pp, v.op}
	switch {
	case k == key{2, 0, 0xf2}, k == key{2, 0, 0xf3} && v.ext >= 1 && v.ext <= 3, k == key{2, 0, 0xf5},
		k == key{2, 3, 0xf6}, k == key{2, 1, 0xf7}, k == key{2, 2, 0xf7}, k == key{2, 3, 0xf7}, k == key{3, 3, 0xf0}:
	default:
		return false, nil
	}
	if v.l {
		return true, fmt.Errorf("VEX.L general-purpose instruction")
	}
	src, isrc, err := l.read(st, mi, rm, size)
	if err != nil {
		return true, err
	}
	second := func() (Value, llcVal, error) { return l.read(st, mi, reg(v.vvvv), size) }
	low := func() (Value, llcVal, error) { return l.lowByte(st, v.vvvv) }
	var r Value
	lz := 0
	dst := reg(v.reg)
	switch {
	case k == key{2, 0, 0xf2}:
		// andn: dst = ¬vvvv ∧ r/m.
		a, _, err := second()
		if err != nil {
			return true, err
		}
		r, lz = l.op(OpAndNot, src, a), int(isrc.lz)
		r, lz = l.truncate(r, lz, size)
		l.setFlags(st, flagsLogic, size, r, immediate(0), llcWord(lz), llcConst(0))
	case k == key{2, 0, 0xf3}:
		// Group 17 into vvvv: blsr x ∧ (x − 1), blsmsk x ⊕ (x − 1),
		// blsi x ∧ −x.
		dst = reg(v.vvvv)
		less := l.op(OpSub, src, immediate(1))
		switch v.ext {
		case 1:
			r, lz = l.op(OpAnd, src, less), int(isrc.lz)
		case 2:
			r = l.op(OpXor, src, less)
		case 3:
			r, lz = l.op(OpAnd, src, l.op(OpSub, immediate(0), src)), int(isrc.lz)
		}
		r, lz = l.truncate(r, lz, size)
		l.setFlags(st, flagsShift, size, r, immediate(0), llcWord(lz), llcConst(0))
	case k == key{2, 0, 0xf5}:
		// bzhi: r/m with the bits from n = vvvv[7:0] up cleared, whole
		// when n ≥ the operand size.
		idx, iidx, err := low()
		if err != nil {
			return true, err
		}
		if iidx.known {
			n := iidx.c
			r, lz = src, int(isrc.lz)
			if n < uint64(size) {
				r, lz = l.op(OpAnd, src, immediate(mask(int(n)))), 64-int(n)
			}
		} else {
			n := l.op(OpAnd, idx, immediate(255))
			low := l.op(OpAnd, src, l.op(OpXor, l.op(OpShl, immediate(^uint64(0)), n), immediate(^uint64(0))))
			t := l.newTemp()
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondLt, A: n, B: immediate(uint64(size)), C: low, D: src})
			r, lz = t, int(isrc.lz)
		}
		r, lz = l.truncate(r, lz, size)
		l.setFlags(st, flagsShift, size, r, immediate(0), llcWord(lz), llcConst(0))
	case k == key{2, 3, 0xf6}:
		// mulx: the unsigned product of rdx and r/m, its low half into
		// vvvv, then its high half into the ModRM register.
		d, _, err := l.read(st, mi, reg(x86RDX), size)
		if err != nil {
			return true, err
		}
		var lo, hi Value
		if size == 64 {
			lo, hi = l.op(OpMul, d, src), l.op(OpUMulHi, d, src)
		} else {
			p := l.op(OpMul, d, src)
			lo, _ = l.truncate(p, 0, 32)
			hi = l.lshr(p, 32)
		}
		if err := l.write(st, mi, reg(v.vvvv), size, lo, llcWord(64-size)); err != nil {
			return true, err
		}
		return true, l.write(st, mi, dst, size, hi, llcWord(64-size))
	case k.m == 2 && k.op == 0xf7:
		// shlx, sarx, shrx: r/m shifted by vvvv modulo the operand size.
		count, icount, err := low()
		if err != nil {
			return true, err
		}
		n := l.op(OpAnd, count, immediate(uint64(size-1)))
		known := icount.known
		if known {
			n = immediate(icount.c & uint64(size-1))
		}
		switch k.pp {
		case 1:
			r = l.op(OpShl, src, n)
		case 2:
			r = l.op(OpSar, l.signExtend(src, int(isrc.lz), size), n)
			if isrc.lz > 0 {
				lz = int(isrc.lz)
			}
		case 3:
			switch {
			case size == 32 || isrc.lz > 0:
				// A value below 2⁶³ shifts in zeros either way.
				r, lz = l.op(OpSar, src, n), int(isrc.lz)
			case known && n.Imm == 0:
				r = src
			case known:
				r, lz = l.lshr(src, n.Imm), int(n.Imm)
			default:
				// The sign copies sar shifts in, masked off: ¬(−1 << (64 − n))
				// for n > 0.
				high := l.op(OpXor, l.op(OpShl, immediate(^uint64(0)), l.op(OpSub, immediate(64), n)), immediate(^uint64(0)))
				shifted := l.op(OpAnd, l.op(OpSar, src, n), high)
				t := l.newTemp()
				l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondEq, A: n, B: immediate(0), C: src, D: shifted})
				r = t
			}
		}
		r, lz = l.truncate(r, lz, size)
	default:
		// rorx: r/m rotated right by imm modulo the operand size.
		n := int(v.imm) & (size - 1)
		r, lz = src, int(isrc.lz)
		if n != 0 {
			var down Value
			if size == 32 {
				down = l.op(OpSar, src, immediate(uint64(n))) // zero-extended
			} else {
				down = l.lshr(src, uint64(n))
			}
			r, lz = l.op(OpOr, down, l.op(OpShl, src, immediate(uint64(size-n)))), 0
		}
		r, lz = l.truncate(r, lz, size)
	}
	return true, l.write(st, mi, dst, size, r, llcWord(lz))
}

// callIndirect lifts a call (tail: a jump) through a register or memory
// word: the MIR function's indirect calls must all have one signature,
// and their callee, a tailcc function, frees its stack arguments.
func (l *llcX86) callIndirect(st *llcState, mi *llcInst, tail bool) (Term, bool, error) {
	if l.indirect == "" || l.indirect == "\x00" {
		return Term{}, false, fmt.Errorf("indirect call without one MIR signature")
	}
	sig, err := parseSig(l.indirect)
	if err != nil {
		return Term{}, false, err
	}
	pops := l.llcPops("", sig)
	if tail {
		if err := l.returnState(st, pops); err != nil {
			return Term{}, false, err
		}
	} else if (st.sp-8)%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	target, _, err := l.read(st, mi, mi.x.Args[0], 64)
	if err != nil {
		return Term{}, false, err
	}
	args, err := l.args(st, sig, tail)
	if err != nil {
		return Term{}, false, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(resultLoc(sig.Result)), A: target, Target: l.indirect, Args: args})
	if !tail {
		// The callee freed, and may have written, its arguments' area:
		// clobberCall forgets it below the new stack pointer.
		st.sp += pops
	}
	clobberCall(st)
	st.regs[resultLoc(sig.Result)] = llcAny
	if tail {
		if sig.Result != l.fn.Result {
			return Term{}, false, fmt.Errorf("tail call with another result class")
		}
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(resultLoc(sig.Result))}, true, nil
	}
	return Term{}, false, nil
}
