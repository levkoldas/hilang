package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"sync"
)

// RISC-V lifting (mclift.go). Instructions are recognized by their RV64
// encodings (the unprivileged ISA manual's base, M, Zba and Zbb formats)
// after riscv64asm has decoded every word (level 1); fields come from the
// encoding. Machine register x<n> is lifted as color n, f<n> as 32+n.

// riscvLifter lifts one function's RISC-V code.
type riscvLifter struct {
	fm      FuncMap
	rf      *regFile
	locs    []int // each parameter's location (regFile.argLocs)
	byStart map[int]*FuncMap
	frame   int64 // bytes the prologue reserves
	// restore is the epilogue's register reloads (ld/fld words), the
	// mirror of the prologue's saves.
	restore []uint32
	// linkSaved: the prologue saved ra, which the epilogue before every
	// return reloads; linked: the block being lifted overwrote ra (a call
	// that returns, a write).
	linkSaved, linked bool
	temp              int
	liftOutput
	// Per-block facts, each dropped when its register is written:
	// konst known constants, set the operands of a register holding the
	// 0/1 of a comparison, xor the operands of an xor (which seqz/snez
	// turn into an equality), scaled the index of a register holding
	// index<<3, addr the base and index of a register holding
	// base + 8·index (an element address). addr and sum are kept only
	// for the scratch registers (riscvAddrScratch), where the encoder
	// computes the address of an indexed access; an add into an
	// allocated register is the MIR's own, and a load through it the
	// MIR's load at offset 0.
	konst  map[int]uint64
	set    map[int]riscvSet
	xor    map[int][2]Value
	xorReg map[int]int // the register an xor's second operand came from
	scaled map[int]Value
	addr   map[int][2]Value
	sum    map[int][2]Value // the operands of a register-register add (a byte address)
	// czero is a register a Zicond czero.eqz (nez false) or czero.nez
	// wrote: v kept unless cond is zero (resp. non-zero). The or of an
	// eqz and a nez on one condition is a select.
	czero map[int]riscvCzero
	// Without Zicond a select is mask arithmetic: mask is a register
	// holding −1 exactly when a predicate holds (neg or addi −1 of a
	// comparison's 0/1), masked one holding mask & (t ^ f).
	mask   map[int]riscvSet
	masked map[int]riscvMasked
	// feq is a register holding feq.d of the operands (which xori 1
	// turns into OpFNe).
	feq map[int][2]Value
	// out is the outgoing area's words ([sp + 8k] below the spill
	// slots) stored in this block.
	out outgoingArea
	// tail is what the frame teardown before a tail jump left its
	// callee, unwound whether this block's epilogue ran.
	tail    *liftTail
	unwound bool
	// arena: the entry mapped the arena before its first lifted block
	// (at bodyAt), which then starts by defining the registers mapArena
	// leaves.
	arena  bool
	bodyAt int
	// vectors are the RVV loops of fm.Vectors' programs and vectorInsts
	// their OpVectors (matchVector), made on first use.
	vectors     [][]uint32
	vectorInsts []Inst
}

// riscvMasked is a register holding mask(pred) & (t ^ f), f read from
// register fReg.
type riscvMasked struct {
	pred riscvSet
	t, f Value
	fReg int
}

// riscvCzero is a register holding czero.eqz/czero.nez of v on cond,
// whose comparison is set when known.
type riscvCzero struct {
	nez    bool
	reg    int // the condition register, whose write drops the fact
	cond   Value
	set    riscvSet
	hasSet bool
	v      Value
}

// riscvSet is a register holding Cmp(A, B) as 0 or 1.
type riscvSet struct {
	cmp  Cond
	a, b Value
}

// Word fields of the RV64 instruction formats.
func rvRd(w uint32) int     { return int(w >> 7 & 31) }
func rvRs1(w uint32) int    { return int(w >> 15 & 31) }
func rvRs2(w uint32) int    { return int(w >> 20 & 31) }
func rvF3(w uint32) uint32  { return w >> 12 & 7 }
func rvF7(w uint32) uint32  { return w >> 25 }
func rvImmI(w uint32) int64 { return int64(int32(w) >> 20) }
func rvImmS(w uint32) int64 { return int64(int32(w)>>25)<<5 | int64(w>>7&31) }

// rvSPSum recognizes rd = sp + delta: addi rd, sp, delta, or a loadImm of
// t0 (encode_riscv_isa.go) then add (or sub, which negates delta) rd,
// sp, t0. t0 is t0's value before insts, nil when unknown. It returns
// the words taken and delta.
func rvSPSum(insts []machineInst, rd int, t0 *uint64) (int, int64, bool) {
	if len(insts) == 0 {
		return 0, 0, false
	}
	if w := insts[0].rv.Enc; w&0x7f == riscvOpOpImm && rvF3(w) == riscvF3ADD && rvRd(w) == rd && rvRs1(w) == riscvSP {
		return 1, rvImmI(w), true
	}
	konst := map[int]uint64{}
	if t0 != nil {
		konst[riscvT0] = *t0
	}
	for n := range insts {
		w := insts[n].rv.Enc
		if w&0x7f == riscvOpOP && rvF3(w) == riscvF3ADD && (rvF7(w) == 0 || rvF7(w) == riscvF7SUB) &&
			rvRd(w) == rd && rvRs1(w) == riscvSP && rvRs2(w) == riscvT0 {
			v, ok := konst[riscvT0]
			if !ok {
				return 0, 0, false
			}
			if rvF7(w) == riscvF7SUB {
				return n + 1, -int64(v), true
			}
			return n + 1, int64(v), true
		}
		v, ok := riscvConst(w, konst)
		if !ok || rvRd(w) != riscvT0 {
			return 0, 0, false
		}
		konst[riscvT0] = v
	}
	return 0, 0, false
}

func liftRiscv64(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &riscvLifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	if !fm.Entry {
		l.locs = rf.argLocs(nil, fm.Sig)
	}
	if fm.Entry {
		// The stack guard and the arena's mapping are fixed,
		// position-independent runtime sequences (sys.go, mapArena),
		// lifted as axioms like the x86-64 and AArch64 ones: the guard
		// changes no register the program reads, the mapping leaves the
		// arena in s11/s10 and its system call registers unknown.
		if riscvWordsAt(insts, riscvStackGuardBytes()) {
			insts = insts[len(riscvStackGuardBytes())/4:]
		}
		if fm.Heap && riscvWordsAt(insts, riscvArenaBytes()) {
			insts = insts[len(riscvArenaBytes())/4:]
			l.arena = true
		}
	}
	body := 0
	// The frame: addi sp, sp, -frame, or li t0, frame; sub sp, sp, t0.
	if n, delta, ok := rvSPSum(insts, riscvSP, nil); ok && delta < 0 {
		l.frame = -delta
		body += n
	}
	// Saves: sd/fsd of callee-saved registers (and ra) at consecutive
	// offsets from sp upwards, ending where the spill slots start.
	callee := rf.calleeSaved() | 1<<riscvRA
	next := int64(-1)
	for body < len(insts) {
		w := insts[body].rv.Enc
		var r int
		switch {
		case w&0x7f == riscvOpStore && rvF3(w) == riscvF3SD && rvRs1(w) == riscvSP:
			r = rvRs2(w)
		case w&0x7f == riscvOpStoreFP && rvF3(w) == riscvF3D && rvRs1(w) == riscvSP:
			r = riscvF0 + rvRs2(w)
		default:
			r = -1
		}
		off := rvImmS(w)
		if r < 0 || callee&(1<<uint(r)) == 0 || next >= 0 && off != next || off < 0 || off >= int64(fm.SlotBase) {
			break
		}
		// The load form: opcode LOAD(-FP), rd = the register, the
		// I-type offset.
		load := uint32(riscvOpLoad)
		if r >= riscvF0 {
			load = riscvOpLoadFP
		}
		l.linkSaved = l.linkSaved || r == riscvRA
		l.restore = append(l.restore, uint32(off)<<20|riscvSP<<15|rvF3(w)<<12|uint32(r&31)<<7|load)
		next = off + 8
		body++
	}
	if next >= 0 && next != int64(fm.SlotBase) {
		return nil, fmt.Errorf("saved registers end at sp+%d, spill slots start at sp+%d", next, fm.SlotBase)
	}
	if body < len(insts) {
		l.bodyAt = insts[body].at
	}
	insts = l.collapseBuiltins(insts, body)
	ends := func(mi *machineInst) bool {
		// ret, an indirect tail jump and the jalr of a tail-jump pair
		// are jalr zero; the pair's auipc does not end the block.
		w := mi.rv.Enc
		return w&0x7fff == riscvOpJALR || w == riscvEcall || mi.hasTo && !mi.call && w&0x7f != riscvOpAUIPC
	}
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, l.locs, blocks, errs, &l.liftOutput)
}

// riscvWordsAt reports whether insts start with the instruction bytes
// code.
func riscvWordsAt(insts []machineInst, code []byte) bool {
	if len(insts) < len(code)/4 {
		return false
	}
	for i := range len(code) / 4 {
		if insts[i].rv.Enc != binary.LittleEndian.Uint32(code[4*i:]) {
			return false
		}
	}
	return true
}

// riscvArenaBytes is the entry's mapArena sequence; its branches are
// local and PC-relative.
var riscvArenaBytes = sync.OnceValue(func() []byte {
	e := &riscvEncoder{labels: map[string]int{}}
	e.mapArena()
	return e.code
})

// riscvConst evaluates one step of encode_riscv_isa.go's loadImm (li,
// lui, addiw, slli, addi on a known constant): the value w writes, when
// it is one with known inputs.
func riscvConst(w uint32, konst map[int]uint64) (uint64, bool) {
	rs1 := rvRs1(w)
	src, known := konst[rs1]
	if rs1 == riscvZero {
		src, known = 0, true
	}
	switch {
	case w&0x7f == riscvOpLUI:
		return uint64(int64(int32(w & 0xfffff000))), true
	case !known:
	case w&0x7f == riscvOpOpImm32 && rvF3(w) == riscvF3ADD: // addiw
		return uint64(int64(int32(uint32(src) + uint32(rvImmI(w))))), true
	case w&0x7f == riscvOpOpImm && rvF3(w) == riscvF3ADD: // addi, li
		return src + uint64(rvImmI(w)), true
	case w&0x7f == riscvOpOpImm && rvF3(w) == riscvF3SLL && w>>26 == 0: // slli
		return src << (w >> 20 & 63), true
	}
	return 0, false
}

func (l *riscvLifter) newTemp() Value {
	l.temp++
	return regValue(l.temp)
}

// reg is register r read as a data operand: x0 reads 0.
func (l *riscvLifter) reg(r int) Value {
	if r == riscvZero {
		return immediate(0)
	}
	if v, ok := l.konst[r]; ok {
		return immediate(v)
	}
	return regValue(r)
}

func (l *riscvLifter) copyOf(v Value) Value {
	if v.Kind == Immediate {
		return v
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpMov, Dst: t, A: v})
	return t
}

// define emits in writing register r (x0 discards it) and drops the
// facts about r.
func (l *riscvLifter) define(r int, in Inst) {
	l.linked = l.linked || r == riscvRA
	l.forget(r)
	if r == riscvZero {
		return
	}
	in.Dst = regValue(r)
	l.emit(in)
}

func (l *riscvLifter) forget(r int) {
	delete(l.konst, r)
	delete(l.set, r)
	delete(l.xor, r)
	delete(l.xorReg, r)
	delete(l.scaled, r)
	delete(l.addr, r)
	delete(l.sum, r)
	delete(l.czero, r)
	delete(l.mask, r)
	delete(l.masked, r)
	delete(l.feq, r)
	for k, f := range l.czero {
		if f.reg == r {
			delete(l.czero, k)
		}
	}
}

// resetFacts drops every per-block fact.
func (l *riscvLifter) resetFacts() {
	l.konst, l.set, l.xor, l.xorReg = map[int]uint64{}, map[int]riscvSet{}, map[int][2]Value{}, map[int]int{}
	l.scaled, l.addr, l.czero = map[int]Value{}, map[int][2]Value{}, map[int]riscvCzero{}
	l.sum = map[int][2]Value{}
	l.mask, l.masked = map[int]riscvSet{}, map[int]riscvMasked{}
	l.feq = map[int][2]Value{}
	l.out = outgoingArea{}
}

// setOf defines rd as Cmp(a, b) and remembers it.
func (l *riscvLifter) setOf(rd int, cmp Cond, a, b Value) {
	op, _ := SetOf(cmp)
	a, b = l.copyOf(a), l.copyOf(b)
	l.define(rd, Inst{Op: op, A: a, B: b})
	if rd != riscvZero {
		l.set[rd] = riscvSet{cmp, a, b}
	}
}

// storeOutgoing lifts a store of v at sp + off when off addresses word
// off/8 of the outgoing area (below the spill slots): a stack argument
// of the next call.
func (l *riscvLifter) storeOutgoing(off int64, v Value) bool {
	if off < 0 || off >= int64(l.fm.SlotBase) || off%8 != 0 {
		return false
	}
	l.out[int(off/8)] = l.copyOf(v)
	return true
}

// spOffset maps [sp + off] to a spill slot, or above the frame to an
// incoming stack parameter read into a temporary.
func (l *riscvLifter) spOffset(off int64) (Value, error) {
	if !l.fm.Entry && off >= l.frame && (off-l.frame)%8 == 0 {
		if i := slices.Index(l.locs, -1-int((off-l.frame)/8)); i >= 0 {
			t := l.newTemp()
			l.emit(Inst{Op: OpLoadParam, Dst: t, B: immediate(uint64(i))})
			return t, nil
		}
	}
	slot := off - int64(l.fm.SlotBase)
	if slot < 0 || slot%8 != 0 || off >= l.frame {
		return Value{}, fmt.Errorf("stack access at sp%+d", off)
	}
	return Value{Kind: StackSlot, ID: int(slot)}, nil
}

// riscvAddrScratch reports whether r is a scratch register the encoder
// computes indexed addresses in (t0–t2), never an allocated one.
func riscvAddrScratch(r int) bool { return r >= riscvT0 && r <= riscvT2 }

// element is the block and word index a doubleword access at base
// register r plus off reads: an element address computed in r, else r
// itself with off/8.
func (l *riscvLifter) element(r int, off int64) ([2]Value, error) {
	if off%8 != 0 {
		return [2]Value{}, fmt.Errorf("unaligned access at %d", off)
	}
	if a, ok := l.addr[r]; ok && off == 0 {
		return a, nil
	}
	return [2]Value{l.reg(r), immediate(uint64(off / 8))}, nil
}

// t0 is register t0's known value, nil when unknown.
func (l *riscvLifter) t0() *uint64 {
	if v, ok := l.konst[riscvT0]; ok {
		return &v
	}
	return nil
}

// epilogueAt reports whether insts start a frame teardown that is no
// register reload: the freeing of the frame or, before a tail jump, the
// callee's stack pointer computed into t0 for the stack-word copies.
func (l *riscvLifter) epilogueAt(insts []machineInst) bool {
	if n, delta, ok := rvSPSum(insts, riscvSP, l.t0()); ok && n == 1 && delta > 0 {
		return true
	}
	n, _, ok := rvTailBase(insts, l.t0())
	return ok && n == 1
}

// rvTailBase recognizes t0 = sp + shift followed by the first stack-word
// copy's ld t2, 8j(sp) (encoder tailCall); t0 is t0's value before insts
// when known. It returns the words taken and shift.
func rvTailBase(insts []machineInst, t0 *uint64) (int, int64, bool) {
	n, delta, ok := rvSPSum(insts, riscvT0, t0)
	if !ok || n >= len(insts) || insts[n].rv.Enc&0xfffff != riscvIType(0, riscvSP, riscvF3LD, riscvT2, riscvOpLoad) {
		return 0, 0, false
	}
	return n, delta, true
}

// indirectTail reports whether mi is an indirect tail jump, jalr zero,
// 0(t1) (encoder tailCall).
func (l *riscvLifter) indirectTail(mi *machineInst) bool {
	return mi.rv.Enc == riscvIType(0, riscvT1, 0, riscvZero, riscvOpJALR) && l.fm.Indirect[mi.at] != ""
}

// epilogue checks rest (from the first register reload or the frame
// teardown on) is the epilogue and returns how many instructions precede
// its ret or tail jump: the reloads of the saved registers, then before a
// tail jump the callee's stack words moved up from the outgoing area to
// its sp (t0 = sp + shift, then ld t2, 8j(sp); sd t2, 8j(t0) for j from
// words−1 down to 0), then sp raised. A ret frees the frame and the stack
// parameters (callee-pops); a tail jump frees shift bytes, which leaves
// the callee room for frame + popped − shift bytes of stack parameters
// (liftTail).
func (l *riscvLifter) epilogue(rest []machineInst) (int, error) {
	i := 0
	for _, w := range l.restore {
		if i >= len(rest) || rest[i].rv.Enc != w {
			return 0, fmt.Errorf("epilogue misses the reload %#08x", w)
		}
		i++
	}
	// The reloads write callee-saved registers only: t0 keeps its value.
	t0 := l.t0()
	shift, based := int64(0), false
	if n, delta, ok := rvTailBase(rest[i:], t0); ok {
		shift, based, t0 = delta, true, nil
		i += n
	}
	ldT2 := riscvIType(0, riscvSP, riscvF3LD, riscvT2, riscvOpLoad)
	words, copies := 0, 0
	for based && i+1 < len(rest) && rest[i].rv.Enc&0xfffff == ldT2 {
		j := rvImmI(rest[i].rv.Enc)
		if copies == 0 && j >= 0 && j%8 == 0 {
			words = int(j/8) + 1
		}
		if j != int64(8*(words-1-copies)) || rest[i+1].rv.Enc != riscvSType(uint32(j), riscvT2, riscvT0, riscvF3SD, riscvOpStore) {
			return 0, fmt.Errorf("tail call copies %#08x to %#08x", rest[i].rv.Enc, rest[i+1].rv.Enc)
		}
		copies++
		i += 2
	}
	if copies != words || based && words == 0 {
		return 0, fmt.Errorf("tail call copies %d of %d stack words", copies, words)
	}
	var freed int64
	if n, delta, ok := rvSPSum(rest[i:], riscvSP, t0); ok && delta > 0 {
		freed = delta
		i += n
	}
	pops := int64(8 * l.rf.popped(l.fm.Sig))
	switch {
	case i >= len(rest):
		return 0, fmt.Errorf("epilogue not followed by a return")
	case rest[i].rv.Enc == riscvRet:
		if based || freed != l.frame+pops {
			return 0, fmt.Errorf("return frees %d of %d bytes", freed, l.frame+pops)
		}
	case rest[i].hasTo && rest[i].jump && rest[i].rv.Enc&0x7f == riscvOpAUIPC && rvRd(rest[i].rv.Enc) == riscvT1 || l.indirectTail(&rest[i]):
		// Each word moves up by shift, from the top down: no copy
		// overwrites a word still to be read.
		room := l.frame + pops - freed
		if based && shift != freed || freed <= 0 || room < 0 || room%16 != 0 {
			return 0, fmt.Errorf("tail call frees %d of %d bytes", freed, l.frame+pops)
		}
		l.tail = &liftTail{words: words, pops: room, out: l.out}
	default:
		return 0, fmt.Errorf("epilogue not followed by a return")
	}
	l.unwound = true
	return i, nil
}

// repush checks that the call at insts[k], to a function of signature
// sig, is followed by sp lowered by 8·popped(sig) when the callee pops
// stack words: the frame is the same again. It returns the index of the
// last instruction it covers.
func (l *riscvLifter) repush(insts []machineInst, k int, sig Signature) (int, error) {
	pops := int64(8 * l.rf.popped(sig))
	if pops == 0 {
		return k, nil
	}
	n, delta, ok := rvSPSum(insts[k+1:], riscvSP, nil)
	if !ok || delta != -pops {
		return k, fmt.Errorf("a call popping %d bytes not followed by sp lowered by %d", pops, pops)
	}
	if n > 1 {
		l.define(riscvT0, riscvUnknown(riscvT0)) // li t0, pops
	}
	return k + n, nil
}

// isHalt reports whether mi is freestanding code's call of hi_halt.
func (l *riscvLifter) isHalt(mi *machineInst) bool {
	ext, ok := externCall(RISCV64, l.fm, mi)
	return ok && mi.call && ext.Symbol == rtHalt
}

// block emits one basic block's instructions (blockBody) and returns its
// terminator. A return or tail jump enters the caller through ra, so
// outside the entry, which never returns, a block that overwrote ra must
// end in an exit unless the prologue saved ra (the epilogue before every
// return reloads it).
func (l *riscvLifter) block(insts []machineInst, next string) (Term, error) {
	l.linked = false
	term, err := l.blockBody(insts, next)
	if err == nil && l.linked && !l.linkSaved && !l.fm.Entry && term.Kind != TermExit {
		return Term{}, fmt.Errorf("ra is overwritten without the prologue saving it: the return address is lost")
	}
	return term, err
}

func (l *riscvLifter) blockBody(insts []machineInst, next string) (Term, error) {
	l.resetFacts()
	l.tail, l.unwound = nil, false
	if l.arena && len(insts) > 0 && insts[0].at == l.bodyAt {
		for _, r := range []int{riscvT0, riscvA0, riscvA1, riscvA2, riscvA3, riscvA3 + 1, riscvA3 + 2, riscvA7, riscvS10, riscvS11} {
			// An unknown value: a register no code defines, read once.
			l.define(r, Inst{Op: OpMov, A: regValue(liftUnknown + r)})
		}
	}
	for k := 0; k < len(insts); k++ {
		mi := &insts[k]
		w := mi.rv.Enc
		word := func(i int) uint32 {
			if k+i < len(insts) && insts[k+i].builtin == nil {
				return insts[k+i].rv.Enc
			}
			return 0
		}
		switch {
		case mi.builtin != nil:
			if err := l.builtin(mi.builtin); err != nil {
				return Term{}, err
			}
			continue
		case w == riscvNop || isRISCVPrefetchR(w):
			continue // prefetch.r is OpPrefetch: a hint, no value
		case len(l.restore) > 0 && w == l.restore[0] || l.epilogueAt(insts[k:]):
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case w == riscvRet:
			if !l.unwound && (l.frame > 0 || len(l.restore) > 0 || l.rf.popped(l.fm.Sig) > 0) {
				return Term{}, fmt.Errorf("return without freeing the frame")
			}
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case mi.hasTo && mi.jump && w&0x7f == riscvOpAUIPC && rvRd(w) == riscvT0:
			if k+2 != len(insts) || word(1)&0xfffff != riscvIType(0, riscvT0, 0, riscvZero, riscvOpJALR) || mi.target < l.fm.Start || mi.target >= l.fm.End {
				return Term{}, fmt.Errorf("invalid local long jump at %#x", mi.at)
			}
			l.define(riscvT0, Inst{Op: OpMov, A: regValue(liftUnknown + riscvT0)})
			return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
		case mi.hasTo && mi.jump && w&0x7f == riscvOpAUIPC:
			// A tail jump (auipc t1 + jalr zero): the callee returns to
			// this function's caller.
			if l.tail == nil {
				l.tail = keptFrameTail(len(l.restore) > 0, l.frame, int64(8*l.rf.popped(l.fm.Sig)), l.out)
			}
			if l.tail == nil {
				return Term{}, fmt.Errorf("tail jump without freeing the frame")
			}
			sig, err := l.call(mi, l.tail.stack())
			if err != nil {
				return Term{}, err
			}
			if err := l.tail.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case l.indirectTail(mi):
			// An indirect tail jump (jalr zero, 0(t1)).
			if l.tail == nil {
				l.tail = keptFrameTail(len(l.restore) > 0, l.frame, int64(8*l.rf.popped(l.fm.Sig)), l.out)
			}
			if l.tail == nil {
				return Term{}, fmt.Errorf("tail jump without freeing the frame")
			}
			sig, err := l.callIndirect(l.reg(riscvT1), l.fm.Indirect[mi.at], l.tail.stack())
			if err != nil {
				return Term{}, err
			}
			if err := l.tail.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case w == riscvEcall:
			number, ok := l.konst[riscvA7]
			if !ok {
				return Term{}, fmt.Errorf("ecall with an unknown number")
			}
			if number == genericExitGroup {
				return Term{Kind: TermExit, Value: l.reg(riscvA0)}, nil
			}
			kind, args, err := liftLinuxSyscall(RISCV64, number, func(i int) Value { return l.reg(riscvA0 + i) },
				func(i int) (uint64, bool) { v, ok := l.konst[riscvA0+i]; return v, ok })
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpSys, Dst: regValue(riscvA0), Target: kind, Args: args})
			l.resetFacts()
			continue
		case w == riscvFenceRWRW && word(1) == riscvIType(0, riscvT0, riscvF3LD, riscvT1, riscvOpLoad) && word(2) == riscvFenceRRW:
			// The seq_cst load of atomic get: fence rw, rw; ld t1, (t0);
			// fence r, rw.
			if err := l.atomic(riscvT1, atomicGet); err != nil {
				return Term{}, err
			}
			k += 2
			continue
		case w == riscvFenceRWW && word(1) == riscvSType(0, riscvT1, riscvT0, riscvF3SD, riscvOpStore) && word(2) == riscvFenceRWRW:
			// The seq_cst store of atomic set: fence rw, w; sd t1, (t0);
			// fence rw, rw.
			if err := l.atomic(riscvZero, atomicSet, l.reg(riscvT1)); err != nil {
				return Term{}, err
			}
			k += 2
			continue
		case w == riscvFenceRWRW:
			l.emit(Inst{Op: OpFence})
			continue
		case w == riscvFenceIORW: // orders device accesses too
			l.emit(Inst{Op: OpFence, Target: fenceIO})
			continue
		case w&0x7f == riscvOpAUIPC && (l.fm.Data[mi.at] != "" || l.fm.Funcs[mi.at] != "") &&
			word(1)&0xfffff == riscvIType(0, uint32(rvRd(w)), riscvF3ADD, uint32(rvRd(w)), riscvOpOpImm):
			// auipc rd, %pcrel_hi(sym); addi rd, rd, %pcrel_lo: the
			// encoder's OpDataAddr or OpFuncAddr.
			in := Inst{Op: OpDataAddr, Target: l.fm.Data[mi.at]}
			if in.Target == "" {
				in = Inst{Op: OpFuncAddr, Target: l.fm.Funcs[mi.at]}
			}
			l.define(rvRd(w), in)
			k++
			continue
		case w&0x707f == riscvOpJALR && rvRd(w) == riscvRA && w>>20 == 0 && l.fm.Indirect[mi.at] != "":
			l.linked = true
			sig, err := l.callIndirect(l.reg(rvRs1(w)), l.fm.Indirect[mi.at], l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
			continue
		case l.fm.MMIO[mi.at]:
			if err := l.device(w); err != nil {
				return Term{}, err
			}
			continue
		case w&0xfff07fff == riscvFPType(0x61, 2, 0, riscvRoundRTZ, riscvT0) && word(1) == riscvFPType(0x51, uint32(rvRs1(w)), uint32(rvRs1(w)), 2, riscvT1) &&
			word(2) == riscvRType(riscvF7SUB, riscvT1, riscvZero, riscvF3ADD, riscvT1, riscvOpOP) &&
			word(3)&0xfffff07f == riscvRType(0, riscvT1, riscvT0, riscvF3AND, 0, riscvOpOP):
			// OpFloatToInt: fcvt.l.d t0, f, rtz saturates but makes NaN
			// MaxInt; feq.d t1, f, f is 0 only for NaN, and its negation
			// masks the result to 0 there.
			rd := rvRd(word(3))
			l.define(rd, Inst{Op: OpFloatToInt, A: regValue(riscvF0 + rvRs1(w))})
			for _, r := range [...]int{riscvT0, riscvT1} {
				if r != rd {
					l.define(r, riscvUnknown(r))
				}
			}
			k += 3
			continue
		case l.fm.Heap && rvRd(w) == riscvS11 && rvWritesRd(w):
			// A write of s11, the arena pointer, in an allocating module:
			// the heap reset once its value is complete.
			if err := l.inst(w); err != nil {
				return Term{}, err
			}
			if n := word(1); n == 0 || rvRd(n) != riscvS11 || !rvWritesRd(n) {
				l.emit(Inst{Op: OpHeapReset, A: l.reg(riscvS11)})
			}
			continue
		}
		switch {
		case l.isHalt(mi):
			return Term{Kind: TermExit, Value: l.reg(riscvA0)}, nil
		case mi.call:
			l.linked = true
			sig, err := l.call(mi, l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k+1 < len(insts) && insts[k+1].rv.Enc&0x7f == riscvOpJALR && w&0x7f == riscvOpAUIPC {
				k++ // the jalr of the auipc + jalr pair
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
		case mi.hasTo && mi.jump:
			if mi.target < l.fm.Start || mi.target >= l.fm.End {
				return Term{}, fmt.Errorf("jump out of the function")
			}
			return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
		case mi.hasTo:
			return l.branch(mi, next)
		default:
			if err := l.inst(w); err != nil {
				return Term{}, err
			}
		}
	}
	if next == "" {
		return Term{}, fmt.Errorf("falls off the function end")
	}
	return Term{Kind: TermBranch, Then: next}, nil
}

// branch lifts beq, bne, blt and bge (the unsigned forms only occur in
// runtime sequences).
func (l *riscvLifter) branch(mi *machineInst, next string) (Term, error) {
	w := mi.rv.Enc
	if next == "" || mi.target < l.fm.Start || mi.target >= l.fm.End || w&0x7f != riscvOpBranch {
		return Term{}, fmt.Errorf("unsupported branch %v", mi.rv)
	}
	conds := map[uint32]Cond{riscvF3BEQ: CondEq, riscvF3BNE: CondNe, riscvF3BLT: CondLt, riscvF3BGE: CondGe}
	c, ok := conds[rvF3(w)]
	if !ok {
		return Term{}, fmt.Errorf("unsupported branch %v", mi.rv)
	}
	return Term{Kind: TermIf, Cmp: c, A: l.copyOf(l.reg(rvRs1(w))), B: l.copyOf(l.reg(rvRs2(w))),
		Then: liftLabel(mi.target), Else: next}, nil
}

// call lifts auipc ra + jalr ra (or a jal ra, or a tail auipc t1 + jalr
// zero) to a function start or to a function of another object: the
// callee reads its stack words from stack. It returns the callee's
// signature.
func (l *riscvLifter) call(mi *machineInst, stack func(int) (Value, bool)) (Signature, error) {
	var name string
	var sig Signature
	if ext, ok := externCall(RISCV64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return Signature{}, fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig, stack)
	if err != nil {
		return Signature{}, err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(riscvA0), Target: sysWrite, Args: args})
	} else {
		l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig)), Target: name, Args: args})
	}
	l.resetFacts()
	return sig, nil
}

// maskOf reports whether one of registers a and b holds a mask and the
// other an xor.
func (l *riscvLifter) maskOf(a, b int) bool {
	_, ma := l.mask[a]
	_, mb := l.mask[b]
	_, xa := l.xor[a]
	_, xb := l.xor[b]
	return ma && xb || mb && xa
}

// isKnown reports whether register r holds a known constant.
func (l *riscvLifter) isKnown(r int) bool {
	_, ok := l.konst[r]
	return ok
}

// czeroPair reports whether registers a and b hold a czero.eqz and a
// czero.nez on one condition.
func (l *riscvLifter) czeroPair(a, b int) bool {
	x, okX := l.czero[a]
	y, okY := l.czero[b]
	return okX && okY && x.nez != y.nez && x.reg == y.reg
}

// riscvOps maps the OP (register-register) encodings, funct7<<3 |
// funct3, to the opcodes they compute.
var riscvOps = map[uint32]Opcode{
	riscvF3ADD: OpAdd, riscvF7SUB<<3 | riscvF3ADD: OpSub, riscvF3AND: OpAnd, riscvF3OR: OpOr,
	riscvF3SLL: OpShl, riscvF7SRA<<3 | riscvF3SRA: OpSar,
	riscvF7M<<3 | riscvF3MUL: OpMul, riscvF7M<<3 | riscvF3MULH: OpMulHi, riscvF7M<<3 | riscvF3MULHU: OpUMulHi,
	riscvF7M<<3 | riscvF3DIV: OpDiv, riscvF7M<<3 | riscvF3REM: OpMod,
	riscvF7Zbb<<3 | riscvF3AndN: OpAndNot,
}

// riscvImmOps maps the OP-IMM encodings (funct3; srai by its funct6) to
// the opcodes they compute with the immediate.
var riscvImmOps = map[uint32]Opcode{riscvF3ADD: OpAdd, riscvF3AND: OpAnd, riscvF3OR: OpOr, riscvF3XOR: OpXor}

// inst lifts one instruction that neither branches nor calls.
func (l *riscvLifter) inst(w uint32) error {
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	if v, ok := riscvConst(w, l.konst); ok {
		// A constant (or one step of building it).
		l.define(rd, Inst{Op: OpMov, A: immediate(v)})
		if rd != riscvZero {
			l.konst[rd] = v
		}
		return nil
	}
	switch w & 0x7f {
	case riscvOpOpImm:
		imm := rvImmI(w)
		switch f3 := rvF3(w); {
		case f3 == riscvF3ADD && imm == 0 && l.fm.Heap && rs1 == riscvS11:
			// mv rd, s11 in an allocating module: the heap mark.
			l.define(rd, Inst{Op: OpHeapMark})
		case f3 == riscvF3ADD && imm == 0: // mv
			a := l.reg(rs1)
			fact, isSet := l.set[rs1]
			x, isXor := l.xor[rs1]
			s, isScaled := l.scaled[rs1]
			addr, isAddr := l.addr[rs1]
			l.define(rd, Inst{Op: OpMov, A: a})
			switch {
			case isSet:
				l.set[rd] = fact
			case isXor:
				l.xor[rd] = x
			case isScaled:
				l.scaled[rd] = s
			case isAddr:
				l.addr[rd] = addr
			}
		case f3 == riscvF3XOR && imm == 1 && l.feq[rs1] != [2]Value{}:
			// feq.d's 0/1 inverted: IEEE's ne, true on unordered.
			f := l.feq[rs1]
			l.define(rd, Inst{Op: OpFNe, A: f[0], B: f[1]})
		case f3 == riscvF3XOR && imm == 1 && l.set[rs1] != riscvSet{}:
			// Inverting a comparison's 0/1.
			fact := l.set[rs1]
			inverse, _ := fact.cmp.Inverse()
			l.setOf(rd, inverse, fact.a, fact.b)
		case f3 == riscvF3ADD && imm == -1 && l.set[rs1] != riscvSet{}:
			// c − 1: −1 exactly when the comparison fails.
			fact := l.set[rs1]
			l.define(rd, Inst{Op: OpAdd, A: l.reg(rs1), B: immediate(uint64(imm))})
			if inverse, ok := fact.cmp.Inverse(); ok && rd != riscvZero {
				fact.cmp = inverse
				l.mask[rd] = fact
			}
		case f3 == riscvF3SLTU && imm == 1: // seqz
			if x, ok := l.xor[rs1]; ok {
				l.setOf(rd, CondEq, x[0], x[1])
			} else {
				l.setOf(rd, CondEq, l.reg(rs1), immediate(0))
			}
		case f3 == riscvF3SLT:
			l.setOf(rd, CondLt, l.reg(rs1), immediate(uint64(imm)))
		case f3 == riscvF3SLL && w>>26 == 0: // slli
			a := l.copyOf(l.reg(rs1))
			l.define(rd, Inst{Op: OpShl, A: a, B: immediate(uint64(imm & 63))})
			if imm&63 == 3 && rd != riscvZero {
				l.scaled[rd] = a
			}
		case f3 == riscvF3SRL && w>>26 == 0: // srli: (x >>s s) & (2^64−1 >>u s)
			s := uint64(imm & 63)
			t := l.newTemp()
			l.emit(Inst{Op: OpSar, Dst: t, A: l.reg(rs1), B: immediate(s)})
			l.define(rd, Inst{Op: OpAnd, A: t, B: immediate(^uint64(0) >> s)})
		case f3 == riscvF3SRA && w>>26 == riscvF7SRA>>1: // srai
			l.define(rd, Inst{Op: OpSar, A: l.reg(rs1), B: immediate(uint64(imm & 63))})
		case f3 == riscvF3SLL && w>>20 == 0x600:
			l.define(rd, Inst{Op: OpClz, A: l.reg(rs1)})
		case f3 == riscvF3SLL && w>>20 == 0x601:
			l.define(rd, Inst{Op: OpCtz, A: l.reg(rs1)})
		case f3 == riscvF3SLL && w>>20 == 0x602:
			l.define(rd, Inst{Op: OpPopcnt, A: l.reg(rs1)})
		default:
			op, ok := riscvImmOps[f3]
			if !ok {
				return fmt.Errorf("unsupported OP-IMM %#08x", w)
			}
			l.define(rd, Inst{Op: op, A: l.reg(rs1), B: immediate(uint64(imm))})
		}
		return nil
	case riscvOpOP:
		f7, f3 := rvF7(w), rvF3(w)
		switch {
		case f7 == 0 && f3 == riscvF3SLT:
			l.setOf(rd, CondLt, l.reg(rs1), l.reg(rs2))
		case f7 == 0 && f3 == riscvF3SLTU && rs1 == riscvZero: // snez
			if x, ok := l.xor[rs2]; ok {
				l.setOf(rd, CondNe, x[0], x[1])
			} else {
				l.setOf(rd, CondNe, l.reg(rs2), immediate(0))
			}
		case f7 == riscvF7SUB && f3 == riscvF3ADD && rs1 == riscvZero && l.set[rs2] != riscvSet{}:
			// neg c: −1 exactly when the comparison holds.
			fact := l.set[rs2]
			l.define(rd, Inst{Op: OpSub, A: immediate(0), B: l.reg(rs2)})
			if rd != riscvZero {
				l.mask[rd] = fact
			}
		case f7 == 0 && f3 == riscvF3AND && l.maskOf(rs1, rs2):
			m, x := l.mask[rs1], l.xor[rs2]
			if _, ok := l.mask[rs1]; !ok {
				m, x = l.mask[rs2], l.xor[rs1]
			}
			fReg := l.xorReg[rs2]
			if _, ok := l.mask[rs1]; !ok {
				fReg = l.xorReg[rs1]
			}
			l.define(rd, Inst{Op: OpAnd, A: l.reg(rs1), B: l.reg(rs2)})
			if rd != riscvZero {
				l.masked[rd] = riscvMasked{pred: m, t: x[0], f: x[1], fReg: fReg}
			}
		case f7 == 0 && f3 == riscvF3XOR && l.masked[rs1].fReg == rs2 && l.masked[rs1] != riscvMasked{}:
			// (mask & (t ^ f)) ^ f: the select.
			s := l.masked[rs1]
			l.define(rd, Inst{Op: OpSelect, Cmp: s.pred.cmp, A: s.pred.a, B: s.pred.b, C: s.t, D: s.f})
		case f7 == 0 && f3 == riscvF3XOR:
			a, b := l.copyOf(l.reg(rs1)), l.copyOf(l.reg(rs2))
			l.define(rd, Inst{Op: OpXor, A: a, B: b})
			if rd != riscvZero {
				l.xor[rd] = [2]Value{a, b}
				l.xorReg[rd] = rs2
			}
		case f7 == 0 && f3 == riscvF3ADD && rs1 == riscvSP && l.fm.Entry && l.konst[rs2] == uint64(l.frame) && l.isKnown(rs2):
			// sp + frame in the entry: the argument block (OpArgv).
			l.define(rd, Inst{Op: OpArgv})
		case f7 == 0 && f3 == riscvF3ADD && (l.scaled[rs2] != Value{} || l.scaled[rs1] != Value{}):
			// base + index<<3: an element address.
			base, index := l.copyOf(l.reg(rs1)), l.scaled[rs2]
			if index == (Value{}) {
				base, index = l.copyOf(l.reg(rs2)), l.scaled[rs1]
			}
			l.define(rd, Inst{Op: OpAdd, A: l.reg(rs1), B: l.reg(rs2)})
			if riscvAddrScratch(rd) {
				l.addr[rd] = [2]Value{base, index}
			}
		case f7 == riscvF7Zicond && (f3 == riscvF3CzEqz || f3 == riscvF3CzNez):
			nez := f3 == riscvF3CzNez
			fact := riscvCzero{nez: nez, reg: rs2, cond: l.copyOf(l.reg(rs2)), v: l.copyOf(l.reg(rs1))}
			fact.set, fact.hasSet = l.set[rs2]
			sel := Inst{Op: OpSelect, Cmp: CondNZ, A: fact.cond, C: fact.v, D: immediate(0)}
			if nez {
				sel.C, sel.D = immediate(0), fact.v
			}
			l.define(rd, sel)
			if rd != riscvZero {
				l.czero[rd] = fact
			}
		case f7 == 0 && f3 == riscvF3OR && l.czeroPair(rs1, rs2):
			x, y := l.czero[rs1], l.czero[rs2]
			if x.nez {
				x, y = y, x
			}
			sel := Inst{Op: OpSelect, Cmp: CondNZ, A: x.cond, C: x.v, D: y.v}
			if x.hasSet {
				sel.Cmp, sel.A, sel.B = x.set.cmp, x.set.a, x.set.b
			}
			l.define(rd, sel)
		case f7 == riscvF7Zba && f3 == riscvF3Sh3Add: // rd = rs2 + rs1<<3
			base, index := l.copyOf(l.reg(rs2)), l.copyOf(l.reg(rs1))
			t := l.newTemp()
			l.emit(Inst{Op: OpShl, Dst: t, A: index, B: immediate(3)})
			l.define(rd, Inst{Op: OpAdd, A: base, B: t})
			if riscvAddrScratch(rd) {
				l.addr[rd] = [2]Value{base, index}
			}
		case f7 == 0 && f3 == riscvF3ADD:
			a, b := l.copyOf(l.reg(rs1)), l.copyOf(l.reg(rs2))
			l.define(rd, Inst{Op: OpAdd, A: a, B: b})
			if riscvAddrScratch(rd) {
				l.sum[rd] = [2]Value{a, b}
				// base + 8·k for a constant k: an element address.
				if b.Kind == Immediate && int64(b.Imm)%8 == 0 {
					l.addr[rd] = [2]Value{a, immediate(uint64(int64(b.Imm) / 8))}
				}
			}
		default:
			op, ok := riscvOps[f7<<3|f3]
			if !ok {
				return fmt.Errorf("unsupported OP %#08x", w)
			}
			l.define(rd, Inst{Op: op, A: l.reg(rs1), B: l.reg(rs2)})
		}
		return nil
	case riscvOpLoad:
		if s, ok := l.sum[rs1]; ok && rvF3(w) == riscvF3LBU && rvImmI(w) == 0 {
			// lbu of base + index: the encoder's OpLoadByte.
			l.define(rd, Inst{Op: OpLoadByte, A: s[0], B: s[1]})
			return nil
		}
		if rvF3(w) != riscvF3LD {
			return fmt.Errorf("unsupported load %#08x", w)
		}
		off := rvImmI(w)
		if rs1 == riscvSP {
			loc, err := l.spOffset(off)
			if err != nil {
				return err
			}
			l.define(rd, Inst{Op: OpMov, A: loc})
			return nil
		}
		at, err := l.element(rs1, off)
		if err != nil {
			return err
		}
		l.define(rd, Inst{Op: OpLoad, A: at[0], B: at[1]})
		return nil
	case riscvOpStore:
		if s, ok := l.sum[rs1]; ok && rvF3(w) == 0 && rvImmS(w) == 0 {
			// sb at base + index: the encoder's OpStoreByte.
			l.emit(Inst{Op: OpStoreByte, A: s[0], B: s[1], C: l.reg(rs2)})
			return nil
		}
		if rvF3(w) != riscvF3SD {
			return fmt.Errorf("unsupported store %#08x", w)
		}
		off := rvImmS(w)
		if rs1 == riscvSP {
			if l.storeOutgoing(off, l.reg(rs2)) {
				return nil
			}
			loc, err := l.spOffset(off)
			if err != nil {
				return err
			}
			switch {
			case loc.Kind != StackSlot:
				return fmt.Errorf("store to an incoming parameter")
			case l.fm.Heap && rs2 == riscvS11:
				// The arena pointer to a spill slot: the heap mark.
				l.emit(Inst{Op: OpHeapMark, Dst: loc})
			default:
				l.emit(Inst{Op: OpMov, Dst: loc, A: l.reg(rs2)})
			}
			return nil
		}
		at, err := l.element(rs1, off)
		if err != nil {
			return err
		}
		l.emit(Inst{Op: OpStore, A: at[0], B: at[1], C: l.reg(rs2)})
		return nil
	case riscvOpLoadFP, riscvOpStoreFP:
		return l.fpMemory(w)
	case riscvOpFP:
		return l.fp(w)
	case riscvAMO:
		// amoadd.d.aqrl rd, rs2, (t0): the atomic fetch-and-add.
		if w != riscvRType(riscvAqRl, uint32(rs2), riscvT0, riscvF3D, uint32(rd), riscvAMO) {
			return fmt.Errorf("unsupported atomic %#08x", w)
		}
		return l.atomic(rd, atomicAdd, l.reg(rs2))
	}
	return fmt.Errorf("unsupported instruction %#08x", w)
}

// fpMemory lifts fld and fsd: a spill slot at sp, else an element.
func (l *riscvLifter) fpMemory(w uint32) error {
	if rvF3(w) != riscvF3D {
		return fmt.Errorf("unsupported floating-point access %#08x", w)
	}
	store := w&0x7f == riscvOpStoreFP
	rs1 := rvRs1(w)
	f, off := regValue(riscvF0+rvRd(w)), rvImmI(w)
	if store {
		f, off = regValue(riscvF0+rvRs2(w)), rvImmS(w)
	}
	if rs1 == riscvSP {
		if store && l.storeOutgoing(off, f) {
			return nil
		}
		loc, err := l.spOffset(off)
		if err != nil {
			return err
		}
		switch {
		case !store:
			l.define(f.ID, Inst{Op: OpMov, A: loc})
		case loc.Kind != StackSlot:
			return fmt.Errorf("store to an incoming parameter")
		default:
			l.emit(Inst{Op: OpMov, Dst: loc, A: f})
		}
		return nil
	}
	at, err := l.element(rs1, off)
	if err != nil {
		return err
	}
	if store {
		l.emit(Inst{Op: OpStore, A: at[0], B: at[1], C: f})
		return nil
	}
	l.define(f.ID, Inst{Op: OpLoad, A: at[0], B: at[1]})
	return nil
}

// fp lifts the D extension's moves, arithmetic (rounding to nearest,
// ties to even, as MIR's binary64 operations), comparisons and the
// conversion from an integer.
func (l *riscvLifter) fp(w uint32) error {
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	f := func(r int) Value { return regValue(riscvF0 + r) }
	f7, f3 := rvF7(w), rvF3(w)
	switch {
	case f7 == 0x79 && rs2 == 0 && f3 == 0: // fmv.d.x
		l.define(riscvF0+rd, Inst{Op: OpMov, A: l.reg(rs1)})
	case f7 == 0x71 && rs2 == 0 && f3 == 0: // fmv.x.d
		l.define(rd, Inst{Op: OpMov, A: f(rs1)})
	case f7 == 0x11 && f3 == 0 && rs1 == rs2: // fmv.d (fsgnj.d)
		l.define(riscvF0+rd, Inst{Op: OpMov, A: f(rs1)})
	case (f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0d) && f3 == riscvRoundRNE:
		op := map[uint32]Opcode{0x01: OpFAdd, 0x05: OpFSub, 0x09: OpFMul, 0x0d: OpFDiv}[f7]
		l.define(riscvF0+rd, Inst{Op: op, A: f(rs1), B: f(rs2)})
	case f7 == 0x2d && rs2 == 0 && f3 == riscvRoundRNE: // fsqrt.d
		l.define(riscvF0+rd, Inst{Op: OpFSqrt, A: f(rs1)})
	case f7 == 0x51 && f3 <= 2: // fle.d, flt.d, feq.d: false on unordered operands
		op := [...]Opcode{OpFLe, OpFLt, OpFEq}[f3]
		a, b := l.copyOf(f(rs1)), l.copyOf(f(rs2))
		l.define(rd, Inst{Op: op, A: a, B: b})
		if op == OpFEq && rd != riscvZero {
			l.feq[rd] = [2]Value{a, b}
		}
	case f7 == 0x69 && rs2 == 2 && f3 == riscvRoundRNE: // fcvt.d.l
		l.define(riscvF0+rd, Inst{Op: OpIntToFloat, A: l.reg(rs1)})
	default:
		return fmt.Errorf("unsupported floating-point instruction %#08x", w)
	}
	return nil
}
