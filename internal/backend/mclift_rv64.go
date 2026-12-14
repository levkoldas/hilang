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
	temp    int
	liftOutput
	// Per-block facts, each dropped when its register is written:
	// konst known constants, set the operands of a register holding the
	// 0/1 of a comparison, xor the operands of an xor (which seqz/snez
	// turn into an equality), scaled the index of a register holding
	// index<<3, addr the base and index of a register holding
	// base + 8·index (an element address).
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
	// arena: the entry mapped the arena before its first lifted block
	// (at bodyAt), which then starts by defining the registers mapArena
	// leaves.
	arena  bool
	bodyAt int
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

// rvSPAdjust recognizes addi sp, sp, imm and returns imm.
func rvSPAdjust(w uint32) (int64, bool) {
	if w&0x7f != riscvOpOpImm || rvF3(w) != riscvF3ADD || rvRd(w) != riscvSP || rvRs1(w) != riscvSP {
		return 0, false
	}
	return rvImmI(w), true
}

func liftRiscv64(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &riscvLifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	if !fm.Entry {
		l.locs = rf.argLocs(nil, fm.Sig.Params)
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
	if body < len(insts) {
		if imm, ok := rvSPAdjust(insts[body].rv.Enc); ok && imm < 0 {
			l.frame = -imm
			body++
		} else if n, frame, ok := l.bigSPAdjust(insts[body:], riscvF7SUB); ok {
			l.frame = frame
			body += n
		}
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
		l.restore = append(l.restore, uint32(off)<<20|riscvSP<<15|rvF3(w)<<12|uint32(r&31)<<7|load)
		next = off + 8
		body++
	}
	if next >= 0 && next != int64(fm.SlotBase) {
		return nil, fmt.Errorf("saved registers end at sp+%d, spill slots start at sp+%d", next, fm.SlotBase)
	}
	ends := func(mi *machineInst) bool {
		w := mi.rv.Enc
		return w == riscvRet || w == riscvEcall || mi.hasTo && !mi.call
	}
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	if body < len(insts) {
		l.bodyAt = insts[body].at
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, l.locs, blocks, errs)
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

// bigSPAdjust recognizes a frame too large for addi: loadImm(t0, frame)
// then sub (funct7 riscvF7SUB) or add sp, sp, t0. It returns the words
// taken and the frame.
func (l *riscvLifter) bigSPAdjust(insts []machineInst, funct7 uint32) (int, int64, bool) {
	konst := map[int]uint64{}
	for n := range insts {
		w := insts[n].rv.Enc
		if w&0x7f == riscvOpOP && rvF3(w) == riscvF3ADD && rvF7(w) == funct7 && rvRd(w) == riscvSP && rvRs1(w) == riscvSP && rvRs2(w) == riscvT0 {
			v, ok := konst[riscvT0]
			return n + 1, int64(v), ok && int64(v) > 0
		}
		v, ok := riscvConst(w, konst)
		if !ok || rvRd(w) != riscvT0 {
			return 0, 0, false
		}
		konst[riscvT0] = v
	}
	return 0, 0, false
}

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

// epilogue checks rest (from the first register reload or the sp
// adjustment on) is the epilogue and returns how many instructions
// precede its ret.
func (l *riscvLifter) epilogue(rest []machineInst) (int, error) {
	i := 0
	for _, w := range l.restore {
		if i >= len(rest) || rest[i].rv.Enc != w {
			return 0, fmt.Errorf("epilogue misses the reload %#08x", w)
		}
		i++
	}
	var freed int64
	if i < len(rest) {
		if imm, ok := rvSPAdjust(rest[i].rv.Enc); ok && imm > 0 {
			freed = imm
			i++
		} else if n, frame, ok := l.bigSPAdjust(rest[i:], 0); ok {
			freed = frame
			i += n
		}
	}
	if freed != l.frame || i >= len(rest) || rest[i].rv.Enc != riscvRet {
		return 0, fmt.Errorf("epilogue frees %d of %d bytes", freed, l.frame)
	}
	return i, nil
}

// isHalt reports whether mi is freestanding code's call of hi_halt.
func (l *riscvLifter) isHalt(mi *machineInst) bool {
	ext, ok := externCall(RISCV64, l.fm, mi)
	return ok && mi.call && ext.Symbol == rtHalt
}

// block emits one basic block's instructions and returns its terminator.
func (l *riscvLifter) block(insts []machineInst, next string) (Term, error) {
	l.resetFacts()
	if l.arena && len(insts) > 0 && insts[0].at == l.bodyAt {
		for _, r := range []int{riscvT0, riscvA0, riscvA1, riscvA2, riscvA3, riscvA3 + 1, riscvA3 + 2, riscvA7, riscvS10, riscvS11} {
			// An unknown value: a register no code defines, read once.
			l.define(r, Inst{Op: OpMov, A: regValue(liftUnknown + r)})
		}
	}
	for k := 0; k < len(insts); k++ {
		mi := &insts[k]
		w := mi.rv.Enc
		_, spFree := rvSPAdjust(w)
		switch {
		case w == riscvNop || isRISCVPrefetchR(w):
			continue // prefetch.r is OpPrefetch: a hint, no value
		case len(l.restore) > 0 && w == l.restore[0] || spFree && l.frame > 0:
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case w == riscvRet:
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig.Result))}, nil
		case w == riscvEcall:
			if v, ok := l.konst[riscvA7]; !ok || v != genericExitGroup {
				return Term{}, fmt.Errorf("unsupported ecall")
			}
			return Term{Kind: TermExit, Value: l.reg(riscvA0)}, nil
		case l.isHalt(mi):
			return Term{Kind: TermExit, Value: l.reg(riscvA0)}, nil
		case mi.call:
			if err := l.call(mi); err != nil {
				return Term{}, err
			}
			if k+1 < len(insts) && insts[k+1].rv.Enc&0x7f == riscvOpJALR && w&0x7f == riscvOpAUIPC {
				k++ // the jalr of the auipc + jalr pair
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

// call lifts auipc ra + jalr ra (or a jal ra) to a function start or to
// a function of another object.
func (l *riscvLifter) call(mi *machineInst) error {
	var name string
	var sig Signature
	if ext, ok := externCall(RISCV64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig)
	if err != nil {
		return err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(riscvA0), Target: sysWrite, Args: args})
	} else {
		l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig.Result)), Target: name, Args: args})
	}
	l.resetFacts()
	return nil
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
			if rd != riscvZero {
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
			if rd != riscvZero {
				l.addr[rd] = [2]Value{base, index}
			}
		case f7 == 0 && f3 == riscvF3ADD:
			a, b := l.copyOf(l.reg(rs1)), l.copyOf(l.reg(rs2))
			l.define(rd, Inst{Op: OpAdd, A: a, B: b})
			if rd != riscvZero {
				l.sum[rd] = [2]Value{a, b}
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
			loc, err := l.spOffset(off)
			if err != nil {
				return err
			}
			if loc.Kind != StackSlot {
				return fmt.Errorf("store to an incoming parameter")
			}
			l.emit(Inst{Op: OpMov, Dst: loc, A: l.reg(rs2)})
			return nil
		}
		at, err := l.element(rs1, off)
		if err != nil {
			return err
		}
		l.emit(Inst{Op: OpStore, A: at[0], B: at[1], C: l.reg(rs2)})
		return nil
	}
	return fmt.Errorf("unsupported instruction %#08x", w)
}
