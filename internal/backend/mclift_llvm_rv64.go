package backend

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/arch/riscv64/riscv64asm"
)

// Lifting llc's RISC-V code (RV64GC under LP64D, every function but the
// entry with the uniform prototype, LLVMUniform) into MIR over the
// machine's locations, as mclift_llvm_x86.go lifts x86-64's: the stack
// is words at offsets from the stack pointer at entry, which must be a
// known offset at every instruction, and an abstract interpretation to
// a fixpoint (llcState) knows at every instruction which locations hold
// a value the lifted function computes. The locations are the integer
// registers x0–x31 (0–31; x0 reads 0 and discards writes) and the
// floating-point registers f0–f31 (rvF0+n, binary64 values as their
// bits), and the stack words from llcSlot0. RISC-V has no flags: a
// branch compares two registers.
//
// A compressed instruction is lifted as the instruction it expands to
// (rvExpand). The return address is ra: it is an entry value like the
// callee-saved registers s0–s11 and fs0–fs11, and at every return and
// tail jump each holds its entry value again and the stack pointer is
// the entry's: under the C convention the caller frees the stack
// arguments, which a uniform function's tail call writes in its own
// incoming area (argTop). Linux has no red zone. A call clobbers ra,
// t0–t6, a0–a7, ft0–ft11 and fa0–fa7, the stack below the stack pointer
// and, calling a uniform function, its outgoing stack area.
//
// Addresses of the module's data and functions (auipc, then an addi, a
// load or store, or a jalr completing the PC-relative address) are
// tracked as llcAddr values and read as OpDataAddr and OpFuncAddr; tp
// is the thread pointer (llcTP), whose first word is the thread's arena
// pointer. Calls to MIR functions, to the runtime's helpers
// (llvmRuntimeRISCV) and system calls (ecall, the number in a7) lift as
// on x86-64.
//
// Atomics follow LLVM's mapping of seq_cst operations: amoswap.d.aqrl
// and amoadd.d.aqrl are OpAtomic set and add; a load bracketed by fence
// rw,rw and fence r,rw (with only register computations between) is an
// atomic get (rvSeqLoad); and an lr.d.aq … sc.d.rl pair retried by a
// bnez of its status (rvRegion) whose test of the loaded word is the
// pair's one exit is one OpAtomic compare-and-swap, its store-
// conditional succeeding on the lifted path, every earlier attempt
// having stored nothing.

const (
	rvF0   = 32 // floating-point register n is rvF0+n
	rvLocs = rvV0 + 32*rvVWords
	rvGP   = 3
	// rvUnimp is unimp (csrrw zero, cycle, zero), which c.unimp expands
	// to: an illegal-instruction trap.
	rvUnimp = 0xc0001073
)

// rvCalleeSaved are the callee-saved registers s0–s11 (x8, x9,
// x18–x27); the floating-point registers of the same numbers are
// fs0–fs11.
var rvCalleeSaved = [...]int{8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27}

// rvRegNames are the integer registers' ABI names.
var rvRegNames = [32]string{"zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
	"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
	"t3", "t4", "t5", "t6"}

type rvInst struct {
	pc uint64
	w  uint32 // the instruction; a compressed one expanded (rvExpand)
}

// rvRegion is an lr.d … sc.d pair lifted as one OpAtomic compare-and-
// swap: the lr's word at its base register, then end (the sc), whose
// status register the bnez at end+1 retries on. Its exit, the test of
// the loaded word against the expected value (register exp, x0 for 0),
// leaves the pair when they differ; src is the new value's register.
// Neither is written in the pair.
type rvRegion struct {
	end      int
	exp, src int
	writes   []int // registers the pair writes after the lr
}

// llcRV lifts one function of llc's RISC-V code.
type llcRV struct {
	llcLift
	insts   []rvInst
	index   map[uint64]int // instruction by address
	regions map[int]*rvRegion
	sc      map[int]bool // the store-conditionals ending regions
	// seqLoads are the loads of seq_cst load sequences, seqFences their
	// fences (rvSeqLoad).
	seqLoads, seqFences map[int]bool
	uniform             int
	pc                  uint64 // the address of the instruction being lifted
}

// rvParams places each parameter of a function of signature sig: with
// the uniform prototype, word i in a0+i and from the ninth on stack word
// i−8; under the C convention (the entry) integers in a0–a7, binary64
// values in fa0–fa7 and then in the integer registers left, the rest
// (negative) stack word −(loc+1) in order.
func rvParams(sig Signature, uniform bool) []int {
	var locs []int
	ints, floats, stack := 0, 0, 0
	for _, c := range sig.Params {
		switch {
		case c == ClassFloat && !uniform && floats < 8:
			locs = append(locs, rvF0+riscvA0+floats)
			floats++
		case ints < 8:
			locs = append(locs, riscvA0+ints)
			ints++
		default:
			locs = append(locs, -1-stack)
			stack++
		}
	}
	return locs
}

// rvResultLoc is the location of a result of class c: fa0 for a
// binary64 result under the C convention, else a0.
func rvResultLoc(c Class, uniform bool) int {
	if c == ClassFloat && !uniform {
		return rvF0 + riscvA0
	}
	return riscvA0
}

// liftLLVMRISCV lifts fn's llc code at symbol s.
func liftLLVMRISCV(o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData) (*Function, error) {
	code, err := o.code(s)
	if err != nil {
		return nil, err
	}
	uniform, err := LLVMUniform(m)
	if err != nil {
		return nil, err
	}
	l := &llcRV{llcLift: newLLCLift(o, m, fn, s, names, data), index: map[uint64]int{}, regions: map[int]*rvRegion{},
		sc: map[int]bool{}, seqLoads: map[int]bool{}, seqFences: map[int]bool{}, uniform: uniform}
	l.params = rvParams(fn.Signature(), l.isUniform())
	if l.isUniform() {
		l.argTop = int64(8 * max(0, uniform-8))
	} else {
		for _, loc := range l.params {
			if loc < 0 {
				l.argTop += 8
			}
		}
	}
	for at := 0; at < len(code); {
		if at+2 > len(code) {
			return nil, fmt.Errorf("%#x: truncated instruction", at)
		}
		n := 2
		if code[at]&3 == 3 {
			n = 4
		}
		if at+n > len(code) {
			return nil, fmt.Errorf("%#x: truncated instruction", at)
		}
		if _, err := riscv64asm.Decode(code[at : at+n]); err != nil {
			return nil, fmt.Errorf("%#x: undecodable instruction % x: %v", at, code[at:at+n], err)
		}
		var w uint32
		if n == 2 {
			var ok bool
			if w, ok = rvExpand(binary.LittleEndian.Uint16(code[at:])); !ok {
				return nil, fmt.Errorf("%#x: compressed instruction %04x", at, binary.LittleEndian.Uint16(code[at:]))
			}
		} else {
			w = binary.LittleEndian.Uint32(code[at:])
		}
		l.index[s.addr+uint64(at)] = len(l.insts)
		l.insts = append(l.insts, rvInst{pc: s.addr + uint64(at), w: w})
		at += n
	}
	starts, err := l.split()
	if err != nil {
		return nil, err
	}
	if err := l.reservations(); err != nil {
		return nil, err
	}
	l.seqCstLoads(starts)
	l.splitAt(starts, len(l.insts))
	l.block, l.entry = l.liftBlock, l.entryState()
	lifted, err := l.lift()
	if err != nil {
		return nil, err
	}
	foldDecidedBranches(lifted)
	return refineEqualEdges(lifted, func(r int) bool { return r < rvLocs }), nil
}

// isUniform reports whether the function has the uniform prototype:
// every function but the entry.
func (l *llcRV) isUniform() bool { return l.fn.Name != l.m.Entry }

// rvExpand is the 32-bit instruction compressed instruction h stands
// for (the RISC-V unprivileged ISA's RVC expansions for RV64 with D),
// or false for a reserved or unknown encoding. c.unimp is unimp.
func rvExpand(h uint16) (uint32, bool) {
	x := uint32(h)
	if x == 0 {
		return rvUnimp, true
	}
	bit := func(i uint) uint32 { return x >> i & 1 }
	field := func(hi, lo uint) uint32 { return x >> lo & (1<<(hi-lo+1) - 1) }
	sext := func(v uint32, n uint) uint32 { return uint32(int32(v<<(32-n)) >> (32 - n)) }
	rdp, rs1p := field(4, 2)+8, field(9, 7)+8 // rd′ or rs2′, rs1′ or rd′
	rd, rs2 := field(11, 7), field(6, 2)
	imm6 := sext(bit(12)<<5|rs2, 6)
	shamt := bit(12)<<5 | rs2
	dOff := field(12, 10)<<3 | field(6, 5)<<6 // c.ld, c.sd, c.fld, c.fsd
	wOff := field(12, 10)<<3 | bit(6)<<2 | bit(5)<<6
	switch x&3<<3 | field(15, 13) {
	case 0: // c.addi4spn
		imm := field(12, 11)<<4 | field(10, 7)<<6 | bit(6)<<2 | bit(5)<<3
		if imm == 0 {
			return 0, false
		}
		return riscvIType(imm, riscvSP, 0, rdp, 0x13), true
	case 1: // c.fld
		return riscvIType(dOff, rs1p, 3, rdp, 0x07), true
	case 2: // c.lw
		return riscvIType(wOff, rs1p, 2, rdp, 0x03), true
	case 3: // c.ld
		return riscvIType(dOff, rs1p, 3, rdp, 0x03), true
	case 5: // c.fsd
		return riscvSType(dOff, rdp, rs1p, 3, 0x27), true
	case 6: // c.sw
		return riscvSType(wOff, rdp, rs1p, 2, 0x23), true
	case 7: // c.sd
		return riscvSType(dOff, rdp, rs1p, 3, 0x23), true
	case 8: // c.addi, c.nop
		return riscvIType(imm6, rd, 0, rd, 0x13), true
	case 9: // c.addiw
		if rd == 0 {
			return 0, false
		}
		return riscvIType(imm6, rd, 0, rd, 0x1b), true
	case 10: // c.li
		return riscvIType(imm6, 0, 0, rd, 0x13), true
	case 11:
		if rd == riscvSP { // c.addi16sp
			imm := sext(bit(12)<<9|bit(6)<<4|bit(5)<<6|field(4, 3)<<7|bit(2)<<5, 10)
			if imm == 0 {
				return 0, false
			}
			return riscvIType(imm, riscvSP, 0, riscvSP, 0x13), true
		}
		if imm6 == 0 { // c.lui
			return 0, false
		}
		return riscvUType(imm6, rd, 0x37), true
	case 12:
		switch field(11, 10) {
		case 0: // c.srli
			return riscvIType(shamt, rs1p, 5, rs1p, 0x13), true
		case 1: // c.srai
			return riscvIType(0x400|shamt, rs1p, 5, rs1p, 0x13), true
		case 2: // c.andi
			return riscvIType(imm6, rs1p, 7, rs1p, 0x13), true
		}
		switch bit(12)<<2 | field(6, 5) {
		case 0: // c.sub
			return riscvRType(0x20, rdp, rs1p, 0, rs1p, 0x33), true
		case 1: // c.xor
			return riscvRType(0, rdp, rs1p, 4, rs1p, 0x33), true
		case 2: // c.or
			return riscvRType(0, rdp, rs1p, 6, rs1p, 0x33), true
		case 3: // c.and
			return riscvRType(0, rdp, rs1p, 7, rs1p, 0x33), true
		case 4: // c.subw
			return riscvRType(0x20, rdp, rs1p, 0, rs1p, 0x3b), true
		case 5: // c.addw
			return riscvRType(0, rdp, rs1p, 0, rs1p, 0x3b), true
		}
		return 0, false
	case 13: // c.j
		return riscvJType(rvcJumpOffset(x), 0, 0x6f), true
	case 14, 15: // c.beqz, c.bnez
		return riscvBType(rvcBranchOffset(x), 0, rs1p, field(15, 13)-6, 0x63), true
	case 16: // c.slli
		return riscvIType(shamt, rd, 1, rd, 0x13), true
	case 17: // c.fldsp
		return riscvIType(bit(12)<<5|field(6, 5)<<3|field(4, 2)<<6, riscvSP, 3, rd, 0x07), true
	case 18: // c.lwsp
		if rd == 0 {
			return 0, false
		}
		return riscvIType(bit(12)<<5|field(6, 4)<<2|field(3, 2)<<6, riscvSP, 2, rd, 0x03), true
	case 19: // c.ldsp
		if rd == 0 {
			return 0, false
		}
		return riscvIType(bit(12)<<5|field(6, 5)<<3|field(4, 2)<<6, riscvSP, 3, rd, 0x03), true
	case 20:
		switch {
		case bit(12) == 0 && rs2 == 0: // c.jr
			if rd == 0 {
				return 0, false
			}
			return riscvIType(0, rd, 0, 0, 0x67), true
		case bit(12) == 0: // c.mv
			return riscvRType(0, rs2, 0, 0, rd, 0x33), true
		case rd == 0 && rs2 == 0: // c.ebreak
			return 0x00100073, true
		case rs2 == 0: // c.jalr
			return riscvIType(0, rd, 0, riscvRA, 0x67), true
		}
		return riscvRType(0, rs2, rd, 0, rd, 0x33), true // c.add
	case 21: // c.fsdsp
		return riscvSType(field(12, 10)<<3|field(9, 7)<<6, rs2, riscvSP, 3, 0x27), true
	case 22: // c.swsp
		return riscvSType(field(12, 9)<<2|field(8, 7)<<6, rs2, riscvSP, 2, 0x23), true
	case 23: // c.sdsp
		return riscvSType(field(12, 10)<<3|field(9, 7)<<6, rs2, riscvSP, 3, 0x23), true
	}
	return 0, false
}

// rvcBranchOffset is the offset of c.beqz or c.bnez x:
// offset[8|4:3|7:6|2:1|5] in bits 12|11:10|6:5|4:3|2.
func rvcBranchOffset(x uint32) uint32 {
	v := x>>12&1<<8 | x>>10&3<<3 | x>>5&3<<6 | x>>3&3<<1 | x>>2&1<<5
	return uint32(int32(v<<23) >> 23)
}

// rvcBranchField places branch offset d in c.beqz's or c.bnez's bits.
func rvcBranchField(d uint64) uint64 {
	return d>>8&1<<12 | d>>3&3<<10 | d>>6&3<<5 | d>>1&3<<3 | d>>5&1<<2
}

// rvcJumpOffset is the offset of c.j x: offset[11|4|9:8|10|6|7|3:1|5]
// in bits 12|11|10:9|8|7|6|5:3|2.
func rvcJumpOffset(x uint32) uint32 {
	v := x>>12&1<<11 | x>>11&1<<4 | x>>9&3<<8 | x>>8&1<<10 | x>>7&1<<6 | x>>6&1<<7 | x>>3&7<<1 | x>>2&1<<5
	return uint32(int32(v<<20) >> 20)
}

// rvcJumpField places jump offset d in c.j's bits.
func rvcJumpField(d uint64) uint64 {
	return d>>11&1<<12 | d>>4&1<<11 | d>>8&3<<9 | d>>10&1<<8 | d>>6&1<<7 | d>>7&1<<6 | d>>1&7<<3 | d>>5&1<<2
}

func rvImmB(w uint32) int64 {
	return int64(int32(w&0x80000000|w<<23&0x40000000|w>>1&0x3f000000|w<<12&0x00f00000) >> 19)
}

func rvImmJ(w uint32) int64 {
	return int64(int32(w&0x80000000|w<<11&0x7f800000|w<<2&0x00400000|w>>9&0x003ff000) >> 11)
}

// target is the target of a branch or jal at mi.
func (mi *rvInst) target() (uint64, bool) {
	switch mi.w & 0x7f {
	case 0x63:
		return mi.pc + uint64(rvImmB(mi.w)), true
	case 0x6f:
		return mi.pc + uint64(rvImmJ(mi.w)), true
	}
	return 0, false
}

// callTarget is the target of the jalr at i completing the auipc of its
// base register just before it: a call (link ra) or a tail call (link
// zero) of a function.
func (l *llcRV) callTarget(i int) (uint64, bool) {
	w := l.insts[i].w
	if w&0x707f != 0x67 || i == 0 {
		return 0, false
	}
	p := l.insts[i-1]
	if p.w&0x7f != 0x17 || rvRd(p.w) != rvRs1(w) || rvRs1(w) == 0 {
		return 0, false
	}
	return p.pc + uint64(int64(int32(p.w&0xfffff000))) + uint64(rvImmI(w)), true
}

// ends reports whether an instruction ends a block: a branch, a jump, a
// return or tail call, a system call (which may be the exit), a trap or
// a call to the exit.
func (l *llcRV) ends(i int) bool {
	w := l.insts[i].w
	switch {
	case w&0x7f == 0x63, w&0x7f == 0x6f && rvRd(w) == 0, w&0x7f == 0x67 && rvRd(w) == 0:
		return true
	case w == 0x73, w == 0x00100073, w == rvUnimp: // ecall, ebreak, unimp
		return true
	case w&0x7f == 0x6f && rvRd(w) == riscvRA:
		t, _ := l.insts[i].target()
		return l.symbolAt(t) == llvmExit
	case w&0x7f == 0x67 && rvRd(w) == riscvRA:
		t, ok := l.callTarget(i)
		return ok && l.symbolAt(t) == llvmExit
	}
	return false
}

// split finds the block starts: the entry, the targets of branches and
// jumps inside the function and the instruction after every block end.
func (l *llcRV) split() (map[int]bool, error) {
	starts := map[int]bool{0: true}
	for i := range l.insts {
		mi := &l.insts[i]
		if !l.ends(i) {
			continue
		}
		if i+1 < len(l.insts) {
			starts[i+1] = true
		}
		if t, ok := mi.target(); ok && (mi.w&0x7f == 0x63 || rvRd(mi.w) == 0) && l.inside(t) {
			k, ok := l.index[t]
			if !ok {
				return nil, fmt.Errorf("%#x: branch into an instruction", mi.pc-l.sym.addr)
			}
			starts[k] = true
		}
	}
	return starts, nil
}

func (l *llcRV) entryState() *llcState {
	st := &llcState{slots: map[int64]llcVal{}}
	for _, r := range rvCalleeSaved {
		st.regs[r] = llcVal{kind: llcEntry, reg: int8(r)}
		st.regs[rvF0+r] = llcVal{kind: llcEntry, reg: int8(rvF0 + r)}
	}
	st.regs[riscvRA] = llcVal{kind: llcEntry, reg: riscvRA}
	if l.data.arena != nil {
		st.regs[riscvTP] = llcVal{kind: llcTP}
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

// rvPure reports whether w computes in registers alone: an integer
// operation (OP, OP-IMM and their 32-bit forms), lui or auipc.
func rvPure(w uint32) bool {
	switch w & 0x7f {
	case 0x13, 0x1b, 0x33, 0x3b, 0x37, 0x17:
		return true
	}
	return false
}

// reservations finds the lr.d … sc.d pairs (rvRegion) among the code's
// instructions: every lr.d must begin one and every sc.d end one.
func (l *llcRV) reservations() error {
	for j := range l.insts {
		if w := l.insts[j].w; w&0xf9f0707f != 0x1000302f { // lr.d
			continue
		}
		r, err := l.region(j)
		if err != nil {
			return fmt.Errorf("%#x: reserved pair: %w", l.insts[j].pc-l.sym.addr, err)
		}
		l.regions[j] = r
		l.sc[r.end] = true
	}
	for k := range l.insts {
		if w := l.insts[k].w; w&0xf800707f == 0x1800302f && !l.sc[k] {
			return fmt.Errorf("%#x: sc.d outside a reserved pair", l.insts[k].pc-l.sym.addr)
		}
	}
	return nil
}

// region recognizes the compare-and-swap pair beginning with the lr.d
// at j, which must acquire (and its sc.d release), as LLVM's seq_cst
// cmpxchg does.
func (l *llcRV) region(j int) (*rvRegion, error) {
	lw := l.insts[j].w
	dst, base := rvRd(lw), rvRs1(lw)
	if lw>>26&1 == 0 {
		return nil, fmt.Errorf("lr.d without acquire")
	}
	end := -1
	var exits []int
	for k := j + 1; k < len(l.insts) && k <= j+16; k++ {
		w := l.insts[k].w
		if w&0xf800707f == 0x1800302f && rvRs1(w) == base { // sc.d
			end = k
			break
		}
		if w&0x7f == 0x63 {
			exits = append(exits, k)
			continue
		}
		if !rvPure(w) {
			return nil, fmt.Errorf("%08x between lr.d and sc.d", w)
		}
	}
	if end < 0 || end+1 >= len(l.insts) {
		return nil, fmt.Errorf("no sc.d")
	}
	sw := l.insts[end].w
	if sw>>25&1 == 0 {
		return nil, fmt.Errorf("sc.d without release")
	}
	status := rvRd(sw)
	retry := &l.insts[end+1]
	if retry.w&0x01f0707f != 0x1063 || rvRs1(retry.w) != status { // bne status, zero
		return nil, fmt.Errorf("sc.d not retried")
	}
	if t, _ := retry.target(); !l.inside(t) || l.index[t] != j {
		return nil, fmt.Errorf("sc.d retried elsewhere")
	}
	for k := range l.insts {
		mi := &l.insts[k]
		if t, ok := mi.target(); ok && (mi.w&0x7f == 0x63 || rvRd(mi.w) == 0) && l.inside(t) && l.index[t] > j && l.index[t] <= end+1 {
			return nil, fmt.Errorf("branch at %#x into the pair", mi.pc-l.sym.addr)
		}
	}
	if len(exits) != 1 {
		return nil, fmt.Errorf("%d exits", len(exits))
	}
	e := exits[0]
	if t, _ := l.insts[e].target(); l.inside(t) && l.index[t] >= j && l.index[t] <= end+1 {
		return nil, fmt.Errorf("branch inside the pair")
	}
	r := &rvRegion{end: end, src: rvRs2(sw)}
	for k := j + 1; k < end; k++ {
		w := l.insts[k].w
		if w&0x7f == 0x63 {
			continue
		}
		d := rvRd(w)
		if d == riscvSP || d == base || d == dst && k < e {
			return nil, fmt.Errorf("%s written in the pair", rvRegNames[d])
		}
		if d != 0 && !slices.Contains(r.writes, d) {
			r.writes = append(r.writes, d)
		}
	}
	r.writes = append(r.writes, status)
	if dst == 0 || slices.Contains(r.writes, r.src) {
		return nil, fmt.Errorf("compare-and-swap's operands written in the pair")
	}
	// bne old, expected (either order): the exit when they differ.
	ew := l.insts[e].w
	if ew&0x707f != 0x1063 {
		return nil, fmt.Errorf("compare-and-swap's test %08x", ew)
	}
	switch a, b := rvRs1(ew), rvRs2(ew); {
	case a == dst && b != dst:
		r.exp = b
	case b == dst && a != dst:
		r.exp = a
	default:
		return nil, fmt.Errorf("compare-and-swap's test %08x", ew)
	}
	if slices.Contains(r.writes, r.exp) {
		return nil, fmt.Errorf("compare-and-swap's expected value written in the pair")
	}
	return r, nil
}

// seqCstLoads finds LLVM's seq_cst loads: fence rw,rw, then ld, then
// fence r,rw, within one block with only register computations
// (rvPure) between, and loads of read-only data (an auipc's address in a
// section not written), which no thread's store orders.
func (l *llcRV) seqCstLoads(starts map[int]bool) {
	const fenceRWRW, fenceRRW = 0x0330000f, 0x0230000f
	pure := func(from int, stop func(w uint32) bool) int {
		addrs := map[int]uint64{} // registers holding an auipc's address
		for k := from; k < len(l.insts); k++ {
			if k > from && starts[k] {
				return -1
			}
			w := l.insts[k].w
			if stop(w) {
				return k
			}
			if w&0x7f == 0x03 && rvF3(w) != 7 {
				a, ok := addrs[rvRs1(w)]
				if s, in := l.o.section(a + uint64(rvImmI(w))); !ok || !in || s.write {
					return -1
				}
			} else if !rvPure(w) {
				return -1
			}
			delete(addrs, rvRd(w))
			if w&0x7f == 0x17 {
				addrs[rvRd(w)] = l.insts[k].pc + uint64(int64(int32(w&0xfffff000)))
			}
		}
		return -1
	}
	for i := range l.insts {
		if l.insts[i].w != fenceRWRW || starts[i+1] {
			continue
		}
		ld := pure(i+1, func(w uint32) bool { return w&0x707f == 0x3003 })
		if ld < 0 || starts[ld+1] {
			continue
		}
		f := pure(ld+1, func(w uint32) bool { return w == fenceRRW })
		if f < 0 {
			continue
		}
		l.seqFences[i], l.seqLoads[ld], l.seqFences[f] = true, true, true
	}
}

// liftBlock lifts b's instructions from state st into l.out and returns
// its terminator.
func (l *llcRV) liftBlock(b *llcBlock, st *llcState) (Term, error) {
	for i := b.start; i < b.end; i++ {
		term, done, err := l.step(st, i)
		if err != nil {
			mi := &l.insts[i]
			var raw [4]byte
			binary.LittleEndian.PutUint32(raw[:], mi.w)
			text := fmt.Sprintf("%08x", mi.w)
			if in, derr := riscv64asm.Decode(raw[:]); derr == nil {
				text = riscv64asm.GNUSyntax(in)
			}
			return Term{}, fmt.Errorf("%#x %s: %w", mi.pc-l.sym.addr, text, err)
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

func rvLocName(r int) string {
	switch {
	case r < 32:
		return rvRegNames[r]
	case r >= rvV0:
		return fmt.Sprintf("v%d element %d", (r-rvV0)/rvVWords, (r-rvV0)%rvVWords)
	}
	return fmt.Sprintf("f%d", r-rvF0)
}

// value is the lifted value a location holds: a lifted word (its
// constant when known), or an address of the module (llcAddr) as
// OpDataAddr or OpFuncAddr.
func (l *llcRV) value(st *llcState, r int) (Value, llcVal, error) {
	if r == 0 {
		return immediate(0), llcConst(0), nil
	}
	v := st.regs[r]
	switch {
	case v.word() && v.known:
		return immediate(v.c), v, nil
	case v.word():
		return regValue(r), v, nil
	case v.kind == llcAddr:
		a, err := l.address(v.c)
		return a, llcAny, err
	}
	return Value{}, llcVal{}, fmt.Errorf("%s holds no lifted value", rvLocName(r))
}

// address materializes address a of the laid-out object: a MIR
// function's (OpFuncAddr) or a data item's plus a displacement.
func (l *llcRV) address(a uint64) (Value, error) {
	if name, ok := l.names[a]; ok {
		t := l.newTemp()
		l.emit(Inst{Op: OpFuncAddr, Dst: t, Target: name})
		return t, nil
	}
	g, ok := l.global(a)
	if !ok {
		return Value{}, fmt.Errorf("address %#x", a)
	}
	return l.dataAddr(g)
}

// set moves v, known to be info, into location r.
func (l *llcRV) set(st *llcState, r int, v Value, info llcVal) {
	if info.known {
		v = immediate(info.c)
	}
	if v != regValue(r) {
		l.emit(Inst{Op: OpMov, Dst: regValue(r), A: v})
	}
	st.regs[r] = info
}

// xw writes v (with lz leading zero bits) to integer register r: x0
// discards it; sp, gp and tp hold what the lift tracks alone.
func (l *llcRV) xw(st *llcState, r int, v Value, lz int) error {
	switch r {
	case 0:
		return nil
	case riscvSP, rvGP, riscvTP:
		return fmt.Errorf("%s set to a computed value", rvRegNames[r])
	}
	info := llcWord(lz)
	if v.Kind == Immediate {
		info = llcConst(v.Imm)
	}
	l.set(st, r, v, info)
	return nil
}

// copyLoc copies location src into dst: the VReg of a lifted value with
// it, what the lift only tracks as it is.
func (l *llcRV) copyLoc(st *llcState, dst, src int) error {
	switch dst {
	case 0:
		return nil
	case rvGP, riscvTP:
		return fmt.Errorf("%s set", rvRegNames[dst])
	}
	v := l.reg(st, src)
	if dst == riscvSP {
		if v.kind != llcSP {
			return fmt.Errorf("stack pointer set to no stack address")
		}
		return l.moveSP(st, v.off)
	}
	if v.kind == llcDef {
		if v.known {
			l.set(st, dst, immediate(v.c), v)
			return nil
		}
		if dst != src {
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: regValue(src)})
		}
	}
	st.regs[dst] = v
	return nil
}

// moveSP sets the stack pointer to the entry's plus off: 16-byte
// aligned, within the frame and up to the end of the stack arguments.
// The words below it are gone: a signal handler may overwrite them.
func (l *llcRV) moveSP(st *llcState, off int64) error {
	if off > 0 || off < -1<<20 || off%16 != 0 {
		return fmt.Errorf("stack pointer %+d", off)
	}
	st.sp = off
	for k := range st.slots {
		if k < st.sp {
			delete(st.slots, k)
		}
	}
	return nil
}

// reg is register r's state, the stack pointer an address of the stack.
func (l *llcRV) reg(st *llcState, r int) llcVal {
	switch r {
	case 0:
		return llcConst(0)
	case riscvSP:
		return llcVal{kind: llcSP, off: st.sp}
	}
	return st.regs[r]
}

// mem resolves base register rs1 plus off into a memory operand.
func (l *llcRV) mem(st *llcState, rs1 int, off int64) (llcMem, error) {
	v := l.reg(st, rs1)
	switch v.kind {
	case llcSP:
		return llcMem{stack: true, off: v.off + off}, nil
	case llcAddr:
		return llcMem{isGlobal: true, global: v.c + uint64(off)}, nil
	case llcTP:
		if off != 0 || l.data.arena == nil {
			return llcMem{}, fmt.Errorf("access at the thread pointer%+d", off)
		}
		return llcMem{arena: true}, nil
	}
	if !v.word() {
		return llcMem{}, fmt.Errorf("base %s holds no lifted value", rvLocName(rs1))
	}
	base := regValue(rs1)
	if v.known {
		return llcMem{base: immediate(v.c), disp: off, scale: 1}, nil
	}
	// An address the block just summed is accessed as the sum's base
	// and index, as the MIR writes it.
	if x, y, ok := l.sum(base); ok && x.Kind == VReg {
		if y.Kind == Immediate {
			return llcMem{base: x, disp: off + int64(y.Imm), scale: 1}, nil
		}
		return llcMem{base: x, index: y, indexed: true, disp: off, scale: 1}, nil
	}
	return llcMem{base: base, disp: off, scale: 1}, nil
}

// loadReg loads n bytes at m into location r (signed: sign-extended);
// a stack word holding what the lift only tracks (an entry value, a
// stack or object address) moves as it is.
func (l *llcRV) loadReg(st *llcState, r int, m llcMem, n int, signed bool) error {
	if r == riscvSP || r == rvGP || r == riscvTP {
		return fmt.Errorf("%s loaded", rvRegNames[r])
	}
	if m.stack && n == 8 && m.off%8 == 0 {
		if v, ok := st.slots[m.off]; ok && v.kind != llcDef && v.kind != llcUndef {
			if r != 0 {
				st.regs[r] = v
			}
			return nil
		}
	}
	v, info, err := l.load(st, m, n)
	if err != nil {
		return err
	}
	if signed && n < 8 {
		v, info = l.signExtend(v, int(info.lz), 8*n), llcAny
	}
	if r == 0 {
		return nil
	}
	if v.Kind == Immediate {
		info = llcConst(v.Imm)
	}
	l.set(st, r, v, info)
	return nil
}

// storeReg stores the low n bytes of location r at m. A location
// holding what the lift only tracks is stored to the stack as it is, an
// object address as its value elsewhere.
func (l *llcRV) storeReg(st *llcState, r int, m llcMem, n int) error {
	v := l.reg(st, r)
	if m.stack && n == 8 && v.kind != llcDef && v.kind != llcSP {
		return l.store(st, m, 8, regValue(r), v)
	}
	if v.kind == llcDef && int(v.bits) >= 8*n {
		val, info := regValue(r), v
		if v.known {
			val = immediate(v.c)
		}
		if n < 8 {
			info = llcWord(0)
		}
		return l.store(st, m, n, val, info)
	}
	val, info, err := l.value(st, r)
	if err != nil {
		return err
	}
	return l.store(st, m, n, val, info)
}

// arith is a op b, folded when both are constants.
func (l *llcRV) arith(op Opcode, a, b Value) Value {
	if a.Kind == Immediate && b.Kind == Immediate {
		x, y := a.Imm, b.Imm
		switch op {
		case OpAdd:
			return immediate(x + y)
		case OpSub:
			return immediate(x - y)
		case OpMul:
			return immediate(x * y)
		case OpAnd:
			return immediate(x & y)
		case OpOr:
			return immediate(x | y)
		case OpXor:
			return immediate(x ^ y)
		case OpShl:
			return immediate(x << (y & 63))
		case OpSar:
			return immediate(uint64(int64(x) >> (y & 63)))
		}
	}
	return l.op(op, a, b)
}

// sext32 is v's low 32 bits sign-extended (known lz leading zeros), and
// its leading zeros.
func (l *llcRV) sext32(v Value, lz int) (Value, int) {
	if v.Kind == Immediate {
		c := uint64(int64(int32(v.Imm)))
		return immediate(c), bits.LeadingZeros64(c)
	}
	if lz > 32 {
		return v, lz
	}
	return l.signExtend(v, lz, 32), 0
}

// zext32 is v's low 32 bits.
func (l *llcRV) zext32(v Value, lz int) (Value, int) {
	if v.Kind == Immediate {
		c := v.Imm & mask(32)
		return immediate(c), bits.LeadingZeros64(c)
	}
	return l.truncate(v, lz, 32)
}

// srl is a's logical right shift by the constant n < 64 (a known lz
// leading zeros).
func (l *llcRV) srl(a Value, lz int, n uint64) (Value, int) {
	switch {
	case n == 0:
		return a, lz
	case a.Kind == Immediate:
		c := a.Imm >> n
		return immediate(c), bits.LeadingZeros64(c)
	case lz > 0:
		return l.op(OpSar, a, immediate(n)), lz + int(n)
	}
	return l.lshr(a, n), int(n)
}

// srlVar is a's logical right shift by the register value n, 0 ≤ n < 64.
func (l *llcRV) srlVar(a Value, lz int, n Value) Value {
	if lz > 0 {
		return l.op(OpSar, a, n)
	}
	high := l.op(OpXor, l.op(OpShl, immediate(^uint64(0)), l.op(OpSub, immediate(64), n)), immediate(^uint64(0)))
	shifted := l.op(OpAnd, l.op(OpSar, a, n), high)
	t := l.newTemp()
	l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondEq, A: n, B: immediate(0), C: a, D: shifted})
	return t
}

// ult is the unsigned a < b as a signed comparison's operands.
func (l *llcRV) ult(a Value, la int, b Value, lb int) (Value, Value) {
	if la > 0 && lb > 0 {
		return a, b
	}
	flip := func(v Value) Value { return l.arith(OpXor, v, immediate(1<<63)) }
	return flip(a), flip(b)
}

// oriented is the comparison cmp of a and b with a constant operand on
// the right, as the MIR writes it: c < x is x > c.
func oriented(cmp Cond, a, b Value) llcCond {
	if a.Kind == Immediate && b.Kind != Immediate {
		mirror := map[Cond]Cond{CondEq: CondEq, CondNe: CondNe, CondLt: CondGt, CondLe: CondGe, CondGt: CondLt, CondGe: CondLe}
		return llcCond{cmp: mirror[cmp], a: b, b: a}
	}
	return llcCond{cmp: cmp, a: a, b: b}
}

// set01 is the 0/1 value of the signed comparison cmp of a and b.
func (l *llcRV) set01(cmp Cond, a, b Value) Value {
	if a.Kind == Immediate && b.Kind == Immediate {
		x, y := int64(a.Imm), int64(b.Imm)
		r := map[Cond]bool{CondEq: x == y, CondNe: x != y, CondLt: x < y, CondLe: x <= y, CondGt: x > y, CondGe: x >= y}[cmp]
		return immediate(b2u(r))
	}
	c := l.equality(oriented(cmp, a, b))
	return l.boolean(c)
}

// equality is c, an equality of x + k (computed in the block, x not
// written since) and 0, as the equality of x and −k: RISC-V compares
// with zero, the MIR with the constant.
func (l *llcRV) equality(c llcCond) llcCond {
	if c.cmp != CondEq && c.cmp != CondNe || c.b != immediate(0) {
		return c
	}
	if x, k, ok := l.sum(c.a); ok && k.Kind == Immediate {
		return llcCond{cmp: c.cmp, a: x, b: immediate(-k.Imm)}
	}
	return c
}

// sum is v as x + y when v is a register the block last set to that
// sum (directly or through a copy of a temporary), neither operand
// written since: the value it holds is x + y of the values x and y hold.
func (l *llcRV) sum(v Value) (x, y Value, ok bool) {
	if v.Kind != VReg {
		return Value{}, Value{}, false
	}
	def := func(r int) int {
		for k := len(l.out) - 1; k >= 0; k-- {
			if d := l.out[k].Dst; d.Kind == VReg && d.ID == r {
				return k
			}
		}
		return -1
	}
	k := def(v.ID)
	if k < 0 {
		return Value{}, Value{}, false
	}
	in := l.out[k]
	if in.Op == OpMov && in.A.Kind == VReg && in.A.ID >= llcTemp0 {
		if k = def(in.A.ID); k < 0 {
			return Value{}, Value{}, false
		}
		in = l.out[k]
	}
	if in.Op != OpAdd {
		return Value{}, Value{}, false
	}
	for _, o := range []Value{in.A, in.B} {
		if o.Kind == VReg && def(o.ID) > k {
			return Value{}, Value{}, false
		}
	}
	return in.A, in.B, true
}

// lastDef is the index in l.out of the last instruction writing VReg
// r, or -1.
func (l *llcRV) lastDef(r int) int {
	for k := len(l.out) - 1; k >= 0; k-- {
		if d := l.out[k].Dst; d.Kind == VReg && d.ID == r {
			return k
		}
	}
	return -1
}

// multiple is v as k·x when the block computed it as x shifted left or
// multiplied by a constant (directly or through a copy of a temporary),
// with at the index of that computation (-1: v is x itself, k 1).
func (l *llcRV) multiple(v Value) (x Value, k uint64, at int) {
	if v.Kind != VReg {
		return v, 1, -1
	}
	at = l.lastDef(v.ID)
	if at < 0 {
		return v, 1, -1
	}
	in := l.out[at]
	if in.Op == OpMov && in.A.Kind == VReg && in.A.ID >= llcTemp0 {
		if at = l.lastDef(in.A.ID); at < 0 {
			return v, 1, -1
		}
		in = l.out[at]
	}
	switch {
	case in.Op == OpShl && in.A.Kind == VReg && in.B.Kind == Immediate:
		return in.A, 1 << (in.B.Imm & 63), at
	case in.Op == OpMul && in.A.Kind == VReg && in.B.Kind == Immediate:
		return in.A, in.B.Imm, at
	}
	return v, 1, -1
}

// combine is a + b (op OpAdd) or a − b (OpSub): when both are constant
// multiples of one value x (multiple) that x held at both, the multiple
// of x by the constants' sum or difference, as the MIR multiplies where
// llc adds shifted copies.
func (l *llcRV) combine(op Opcode, a, b Value) Value {
	xa, ka, da := l.multiple(a)
	xb, kb, db := l.multiple(b)
	if xa.Kind != VReg || xa != xb || da < 0 && db < 0 {
		return l.arith(op, a, b)
	}
	// Both read one value of x: x is unwritten between the computations
	// (x itself is read now, after the other). A copy of it made before
	// the first stands for it, x being written since.
	first, second := min(da, db), max(da, db)
	if first < 0 {
		first, second = second, len(l.out)
	}
	for _, in := range l.out[first+1 : second] {
		if in.Dst == xa {
			return l.arith(op, a, b)
		}
	}
	k := ka + kb
	if op == OpSub {
		k = ka - kb
	}
	x := l.newTemp()
	l.out = slices.Insert(l.out, first, Inst{Op: OpMov, Dst: x, A: xa})
	return l.arith(OpMul, x, immediate(k))
}

// selectOf is c ? x : y.
func (l *llcRV) selectOf(cmp Cond, a, b, x, y Value) Value {
	t := l.newTemp()
	l.emit(Inst{Op: OpSelect, Dst: t, Cmp: cmp, A: a, B: b, C: x, D: y})
	return t
}

// step lifts the i-th instruction; done reports the end of the block
// with term.
func (l *llcRV) step(st *llcState, i int) (term Term, done bool, err error) {
	mi := &l.insts[i]
	w := mi.w
	l.pc = mi.pc
	next := llcLabel(i + 1)
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	switch w & 0x7f {
	case 0x37, 0x17, 0x13, 0x1b, 0x33, 0x3b:
		return Term{}, false, l.integer(st, w)
	case 0x03, 0x07: // loads
		if w&0x7f == 0x07 && rvF3(w) != 3 {
			if rvF3(w) == 2 {
				return Term{}, false, fmt.Errorf("single-precision load")
			}
			return Term{}, false, l.vmem(st, w, false)
		}
		f3 := rvF3(w)
		if f3 == 7 {
			return Term{}, false, fmt.Errorf("unsupported instruction")
		}
		if l.seqLoads[i] {
			base, index, err := l.atomicAddr(st, rs1, rvImmI(w))
			if err != nil {
				return Term{}, false, err
			}
			t := l.newTemp()
			l.emit(Inst{Op: OpAtomic, Dst: t, Target: atomicGet, Args: []Value{base, index}})
			return Term{}, false, l.xw(st, rd, t, 0)
		}
		m, err := l.mem(st, rs1, rvImmI(w))
		if err != nil {
			return Term{}, false, err
		}
		if w&0x7f == 0x07 {
			return Term{}, false, l.loadReg(st, rvF0+rd, m, 8, false)
		}
		if n := 1 << (f3 & 3); n == 2 || n == 4 {
			// Part of a word (load): at the address register itself.
			if m.indexed {
				m = llcMem{base: regValue(rs1), disp: rvImmI(w), scale: 1}
			}
		}
		return Term{}, false, l.loadReg(st, rd, m, 1<<(f3&3), f3 < 3)
	case 0x23, 0x27: // stores
		f3 := rvF3(w)
		if w&0x7f == 0x27 && f3 != 2 && f3 != 3 {
			return Term{}, false, l.vmem(st, w, true)
		}
		if w&0x7f == 0x27 && f3 != 3 || f3 > 3 {
			return Term{}, false, fmt.Errorf("unsupported store")
		}
		m, err := l.mem(st, rs1, rvImmS(w))
		if err != nil {
			return Term{}, false, err
		}
		if w&0x7f == 0x27 {
			return Term{}, false, l.storeReg(st, rvF0+rs2, m, 8)
		}
		return Term{}, false, l.storeReg(st, rs2, m, 1<<f3)
	case 0x63: // beq, bne, blt, bge, bltu, bgeu
		t, _ := mi.target()
		if !l.inside(t) {
			return Term{}, false, fmt.Errorf("conditional branch out of the function")
		}
		if t == l.sym.addr {
			// To the function's start, running it again (a self tail
			// call): the frame must be the entry's.
			if err := l.returnState(st); err != nil {
				return Term{}, false, err
			}
		}
		a, ia, err := l.value(st, rs1)
		if err != nil {
			return Term{}, false, err
		}
		b, ib, err := l.value(st, rs2)
		if err != nil {
			return Term{}, false, err
		}
		var c llcCond
		switch rvF3(w) {
		case 0:
			c = llcCond{cmp: CondEq, a: a, b: b}
		case 1:
			c = llcCond{cmp: CondNe, a: a, b: b}
		case 4:
			c = llcCond{cmp: CondLt, a: a, b: b}
		case 5:
			c = llcCond{cmp: CondGe, a: a, b: b}
		case 6, 7:
			x, y := l.ult(a, int(ia.lz), b, int(ib.lz))
			c = llcCond{cmp: CondLt, a: x, b: y}
			if rvF3(w) == 7 {
				c.cmp = CondGe
			}
		default:
			return Term{}, false, fmt.Errorf("unsupported instruction")
		}
		if c.a.Kind == Immediate && c.b.Kind == Immediate {
			if l.set01(c.cmp, c.a, c.b).Imm != 0 {
				return Term{Kind: TermBranch, Then: llcLabel(l.index[t])}, true, nil
			}
			return Term{Kind: TermBranch, Then: next}, true, nil
		}
		c = l.equality(oriented(c.cmp, c.a, c.b))
		return Term{Kind: TermIf, Cmp: c.cmp, A: c.a, B: c.b, Then: llcLabel(l.index[t]), Else: next}, true, nil
	case 0x6f: // jal
		t, _ := mi.target()
		switch rd {
		case 0:
			return l.jump(st, t)
		case riscvRA:
			return l.call(st, t, false)
		}
		return Term{}, false, fmt.Errorf("jal linking %s", rvRegNames[rd])
	case 0x67: // jalr
		if rvF3(w) != 0 || rd != 0 && rd != riscvRA {
			return Term{}, false, fmt.Errorf("unsupported jalr")
		}
		src := l.reg(st, rs1)
		switch {
		case src.kind == llcAddr:
			t := src.c + uint64(rvImmI(w))
			if rd == riscvRA {
				return l.call(st, t, false)
			}
			return l.jump(st, t)
		case rd == 0 && src.kind == llcEntry && src.reg == riscvRA && rvImmI(w) == 0: // ret
			if err := l.returnState(st); err != nil {
				return Term{}, false, err
			}
			v, _, err := l.value(st, rvResultLoc(l.fn.Result, l.isUniform()))
			if err != nil {
				return Term{}, false, fmt.Errorf("result: %w", err)
			}
			return Term{Kind: TermReturn, Value: v}, true, nil
		case src.word():
			target, _, err := l.value(st, rs1)
			if err != nil {
				return Term{}, false, err
			}
			if rvImmI(w) != 0 {
				target = l.arith(OpAdd, target, immediate(uint64(rvImmI(w))))
			}
			return l.callIndirect(st, target, rd == 0)
		}
		return Term{}, false, fmt.Errorf("jump through %s, which holds no code address", rvRegNames[rs1])
	case 0x73:
		switch w {
		case 0x73: // ecall
			term, done, err := l.syscall(st)
			if err != nil || done {
				return term, done, err
			}
			return Term{Kind: TermBranch, Then: next}, true, nil
		case 0x00100073, rvUnimp: // ebreak, unimp
			return l.fault(), true, nil
		}
		return Term{}, false, fmt.Errorf("unsupported instruction")
	case 0x0f:
		switch {
		case l.seqFences[i]:
			return Term{}, false, nil
		case w == 0x0330000f: // fence rw,rw
			l.emit(Inst{Op: OpFence})
			return Term{}, false, nil
		}
		return Term{}, false, fmt.Errorf("fence outside a seq_cst load")
	case 0x2f:
		return Term{}, false, l.atomic(st, i)
	case 0x53:
		return Term{}, false, l.float(st, w)
	case 0x57:
		return Term{}, false, l.vector(st, w)
	}
	return Term{}, false, fmt.Errorf("unsupported instruction")
}

// jump lifts a jump to t: a branch inside the function, else a tail call
// (to the function's start: running it again, from the entry's frame).
func (l *llcRV) jump(st *llcState, t uint64) (Term, bool, error) {
	switch {
	case l.inside(t) && t != l.sym.addr:
		return Term{Kind: TermBranch, Then: llcLabel(l.index[t])}, true, nil
	case t == l.sym.addr:
		if err := l.returnState(st); err != nil {
			return Term{}, false, err
		}
		return Term{Kind: TermBranch, Then: llcLabel(0)}, true, nil
	}
	return l.call(st, t, true)
}

// atomicAddr is the word an atomic access at base register rs1 plus
// off reaches, as OpAtomic's base and word index.
func (l *llcRV) atomicAddr(st *llcState, rs1 int, off int64) (Value, Value, error) {
	m, err := l.mem(st, rs1, off)
	if err != nil {
		return Value{}, Value{}, err
	}
	if m.isGlobal {
		g, ok := l.global(m.global)
		if !ok || g.sym != l.data.bss {
			return Value{}, Value{}, fmt.Errorf("atomic access of %#x", m.global)
		}
		if m, err = l.dataMem(g); err != nil {
			return Value{}, Value{}, err
		}
	}
	if m.stack || m.arena {
		return Value{}, Value{}, fmt.Errorf("atomic access of the stack or the arena pointer")
	}
	base, index := l.word(m)
	return base, index, nil
}

// atomic lifts the A extension's instruction at i: amoswap.d.aqrl and
// amoadd.d.aqrl, the old value to rd; an lr.d beginning a reserved pair
// as its compare-and-swap, the sc.d ending it as succeeding.
func (l *llcRV) atomic(st *llcState, i int) error {
	w := l.insts[i].w
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	if rvF3(w) != 3 {
		return fmt.Errorf("32-bit atomic")
	}
	switch w >> 27 {
	case 0x02: // lr.d
		r, ok := l.regions[i]
		if !ok {
			return fmt.Errorf("lr.d outside a reserved pair")
		}
		base, index, err := l.atomicAddr(st, rs1, 0)
		if err != nil {
			return err
		}
		e, _, err := l.value(st, r.exp)
		if err != nil {
			return err
		}
		n, _, err := l.value(st, r.src)
		if err != nil {
			return err
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpAtomic, Dst: t, Target: atomicCAS, Args: []Value{base, index, e, n}})
		for _, reg := range r.writes {
			st.regs[reg] = llcVal{}
		}
		return l.xw(st, rd, t, 0)
	case 0x03: // sc.d: the pair's store, which succeeds
		if !l.sc[i] {
			return fmt.Errorf("sc.d outside a reserved pair")
		}
		return l.xw(st, rd, immediate(0), 64)
	case 0x00, 0x01: // amoadd.d, amoswap.d
		if w>>25&3 != 3 {
			return fmt.Errorf("atomic without acquire and release")
		}
		base, index, err := l.atomicAddr(st, rs1, 0)
		if err != nil {
			return err
		}
		v, _, err := l.value(st, rs2)
		if err != nil {
			return err
		}
		op := atomicAdd
		if w>>27 == 0x01 {
			op = atomicSet
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpAtomic, Dst: t, Target: op, Args: []Value{base, index, v}})
		return l.xw(st, rd, t, 0)
	}
	return fmt.Errorf("unsupported atomic")
}

// returnState checks the frame at a return or tail jump: the stack
// pointer is the entry's, and the callee-saved registers and the
// return address hold their entry values.
func (l *llcRV) returnState(st *llcState) error {
	if st.sp != 0 {
		return fmt.Errorf("stack pointer %+d at return", st.sp)
	}
	for _, r := range rvCalleeSaved {
		for _, loc := range []int{r, rvF0 + r} {
			if v := st.regs[loc]; v.kind != llcEntry || int(v.reg) != loc {
				return fmt.Errorf("callee-saved register %s not restored", rvLocName(loc))
			}
		}
	}
	if v := st.regs[riscvRA]; v.kind != llcEntry || v.reg != riscvRA {
		return fmt.Errorf("return address not restored")
	}
	return nil
}

// clobber forgets what a call destroys: ra, t0–t6, a0–a7, ft0–ft11,
// fa0–fa7, the stack below the stack pointer and, when the callee is a
// uniform function (area), its outgoing stack area, which it may write.
func (l *llcRV) clobber(st *llcState, area bool) {
	for _, r := range []int{riscvRA, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31} {
		st.regs[r] = llcVal{}
	}
	for f := range 32 {
		if !slices.Contains(rvCalleeSaved[:], f) {
			st.regs[rvF0+f] = llcVal{}
		}
	}
	l.vclobber(st)
	top := st.sp
	if area {
		top += int64(8 * max(0, l.uniform-8))
	}
	for k := range st.slots {
		if k < top {
			delete(st.slots, k)
		}
	}
}

// args reads the arguments of a call of a uniform function by sig:
// registers, then the stack words from the stack pointer up.
func (l *llcRV) args(st *llcState, sig Signature) ([]Value, error) {
	var out []Value
	for _, loc := range rvParams(sig, true) {
		if loc >= 0 {
			v, _, err := l.value(st, loc)
			if err != nil {
				return nil, fmt.Errorf("argument: %w", err)
			}
			out = append(out, v)
			continue
		}
		off := st.sp + int64(8*(-1-loc))
		if v, ok := st.slots[off]; !ok || !v.word() {
			return nil, fmt.Errorf("stack argument at %d holds no lifted value", off)
		}
		out = append(out, l.slotValue(off))
	}
	return out, nil
}

// call lifts a call of the function at t (tail: a jump to it, which
// returns to the caller): a MIR function, which has the uniform
// prototype, or a runtime helper.
func (l *llcRV) call(st *llcState, t uint64, tail bool) (Term, bool, error) {
	name := l.symbolAt(t)
	if !tail && st.sp%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	word := func(r int) (Value, error) {
		v, _, err := l.value(st, r)
		return v, err
	}
	if name == llvmExit {
		v, err := word(riscvA0)
		if err != nil {
			return Term{}, false, err
		}
		return Term{Kind: TermExit, Value: v}, true, nil
	}
	spawned := ""
	if l.data.arena != nil {
		for i, target := range l.m.SpawnTargets() {
			if name == LLVMSpawnHelper(i) {
				spawned = target
			}
		}
	}
	result := ClassInt
	var inst Inst
	area := false
	switch op, helper := llvmHelperOps[name]; {
	case spawned != "" || name == llvmJoin && l.data.arena != nil:
		task, err := word(riscvA0)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: OpJoin, Dst: regValue(riscvA0), Args: []Value{task}}
		if spawned != "" {
			inst = Inst{Op: OpSpawn, Target: spawned, Args: []Value{task}}
		}
	case helper:
		a, err := word(riscvA0)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: op, Dst: regValue(riscvA0), A: a}
		if op != OpAlloc {
			if inst.B, err = word(riscvA0 + 1); err != nil {
				return Term{}, false, err
			}
		}
	default:
		callee, ok := l.names[t]
		if !ok || callee == l.m.Entry {
			return Term{}, false, fmt.Errorf("call of %#x (%s)", t, name)
		}
		sig, _ := l.m.Signature(callee)
		args, err := l.args(st, sig)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: OpCall, Dst: regValue(riscvA0), Target: callee, Args: args}
		result, area = sig.Result, true
	}
	if tail {
		if err := l.returnState(st); err != nil {
			return Term{}, false, err
		}
		if inst.Op == OpSpawn || result != l.fn.Result || !l.isUniform() {
			return Term{}, false, fmt.Errorf("tail call with another result")
		}
	}
	l.emit(inst)
	l.clobber(st, area)
	if inst.Op != OpSpawn {
		st.regs[riscvA0] = llcAny
	}
	if tail {
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(riscvA0)}, true, nil
	}
	return Term{}, false, nil
}

// callIndirect lifts a call (tail: a jump) of the code address target:
// the MIR function's indirect calls must all have one signature, and
// their callee the uniform prototype.
func (l *llcRV) callIndirect(st *llcState, target Value, tail bool) (Term, bool, error) {
	if l.indirect == "" || l.indirect == "\x00" {
		return Term{}, false, fmt.Errorf("indirect call without one MIR signature")
	}
	sig, err := parseSig(l.indirect)
	if err != nil {
		return Term{}, false, err
	}
	if tail {
		if err := l.returnState(st); err != nil {
			return Term{}, false, err
		}
		if sig.Result != l.fn.Result || !l.isUniform() {
			return Term{}, false, fmt.Errorf("tail call with another result")
		}
	} else if st.sp%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	args, err := l.args(st, sig)
	if err != nil {
		return Term{}, false, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(riscvA0), A: target, Target: l.indirect, Args: args})
	l.clobber(st, true)
	st.regs[riscvA0] = llcAny
	if tail {
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(riscvA0)}, true, nil
	}
	return Term{}, false, nil
}

// syscall lifts ecall: exit_group ends the program; any other is the
// OpSys whose number and constant arguments the registers hold (a7,
// a0–a5); the kernel returns in a0 and keeps every other register.
func (l *llcRV) syscall(st *llcState) (Term, bool, error) {
	a7 := st.regs[riscvA7]
	if !a7.word() || !a7.known {
		return Term{}, false, fmt.Errorf("system call with an unknown number")
	}
	if a7.c == genericExitGroup {
		v, _, err := l.value(st, riscvA0)
		if err != nil {
			return Term{}, false, fmt.Errorf("exit status: %w", err)
		}
		return Term{Kind: TermExit, Value: v}, true, nil
	}
	var found []Inst
	for kind, numbers := range linuxNumbers {
		if numbers[1] != a7.c {
			continue
		}
		call, err := linuxSyscall(kind, RISCV64)
		if err != nil {
			return Term{}, false, err
		}
		args := map[int]Value{}
		ok := true
		for i, a := range call.args {
			r := riscvA0 + i
			v := st.regs[r]
			switch {
			case v.kind == llcAddr:
				if _, seen := args[a.operand]; a.operand < 0 || seen {
					ok = false
					break
				}
				addr, err := l.address(v.c)
				if err != nil {
					return Term{}, false, err
				}
				args[a.operand] = addr
			case !v.word():
				ok = false
			case a.operand < 0:
				ok = ok && v.known && v.c == a.value
			default:
				val := regValue(r)
				if v.known {
					val = immediate(v.c)
				}
				if prev, seen := args[a.operand]; seen && prev != val && (prev.Kind != VReg || val.Kind != VReg || !l.sameValue(prev.ID, r)) {
					ok = false
				}
				args[a.operand] = val
			}
		}
		var operands []Value
		for _, i := range sysOperands(call) {
			operands = append(operands, args[i])
		}
		if ok {
			found = append(found, Inst{Op: OpSys, Dst: regValue(riscvA0), Target: kind, Args: operands})
		}
	}
	if len(found) != 1 {
		return Term{}, false, fmt.Errorf("system call %d matches %d operations", a7.c, len(found))
	}
	l.emit(found[0])
	st.regs[riscvA0] = llcAny
	l.vclobber(st)
	return Term{}, false, nil
}

// integer lifts lui, auipc and the integer computations (OP, OP-IMM and
// their 32-bit forms) of RV64IM, Zba, Zbb and Zicond.
func (l *llcRV) integer(st *llcState, w uint32) error {
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	f3, f7 := rvF3(w), rvF7(w)
	imm := rvImmI(w)
	switch w & 0x7f {
	case 0x37: // lui
		return l.xw(st, rd, immediate(uint64(int64(int32(w&0xfffff000)))), 0)
	case 0x17: // auipc: the address it forms, which an instruction completes
		if rd == riscvSP || rd == rvGP || rd == riscvTP {
			return fmt.Errorf("%s set", rvRegNames[rd])
		}
		if rd != 0 {
			st.regs[rd] = llcVal{kind: llcAddr, c: l.pc + uint64(int64(int32(w&0xfffff000))), reg: 1}
		}
		return nil
	}
	// add rd, zero, rs (c.mv) and add rd, rs, zero: a copy.
	if w&0xfe00707f == 0x33 && (rs1 == 0 || rs2 == 0) {
		return l.copyLoc(st, rd, rs1|rs2)
	}
	// Addresses: of the stack, of the object, the thread pointer, and
	// the entry values copied, which only additions and copies move.
	src := l.reg(st, rs1)
	addi := w&0x707f == 0x13
	if addi && (src.kind == llcSP || src.kind == llcAddr || src.kind != llcDef && imm == 0) {
		switch {
		case imm == 0:
			return l.copyLoc(st, rd, rs1)
		case src.kind == llcSP && rd == riscvSP:
			return l.moveSP(st, src.off+imm)
		case src.kind == llcSP:
			if rd == rvGP || rd == riscvTP {
				return fmt.Errorf("%s set", rvRegNames[rd])
			}
			if rd != 0 {
				st.regs[rd] = llcVal{kind: llcSP, off: src.off + imm}
			}
			return nil
		case src.kind == llcAddr && src.reg == 1:
			// auipc's address and the low 12 bits: the address.
			if rd == riscvSP || rd == rvGP || rd == riscvTP {
				return fmt.Errorf("%s set", rvRegNames[rd])
			}
			if rd != 0 {
				st.regs[rd] = llcVal{kind: llcAddr, c: src.c + uint64(imm)}
			}
			return nil
		case src.kind == llcAddr:
			// An address computed from another: a lifted value, which
			// a loop may carry.
			a, err := l.address(src.c + uint64(imm))
			if err != nil {
				return err
			}
			return l.xw(st, rd, a, 0)
		}
		return fmt.Errorf("%s holds no lifted value", rvLocName(rs1))
	}
	// The stack pointer moved by a register's constant (large frames).
	if w&0x7f == 0x33 && f7&^0x20 == 0 && f3 == 0 && (src.kind == llcSP || rd == riscvSP) {
		c := l.reg(st, rs2)
		if src.kind != llcSP || !c.word() || !c.known {
			return fmt.Errorf("stack pointer arithmetic")
		}
		off := src.off + int64(c.c)
		if f7 == 0x20 {
			off = src.off - int64(c.c)
		}
		if rd == riscvSP {
			return l.moveSP(st, off)
		}
		if rd == rvGP || rd == riscvTP {
			return fmt.Errorf("%s set", rvRegNames[rd])
		}
		if rd != 0 {
			st.regs[rd] = llcVal{kind: llcSP, off: off}
		}
		return nil
	}
	a, ia, err := l.value(st, rs1)
	if err != nil {
		return err
	}
	la := int(ia.lz)
	switch w & 0x7f {
	case 0x13: // OP-IMM
		c := immediate(uint64(imm))
		lc := bits.LeadingZeros64(uint64(imm))
		sh := uint64(imm & 63)
		switch {
		case f3 == 0: // addi
			lz := 0
			if imm == 0 {
				lz = la
			}
			return l.xw(st, rd, l.arith(OpAdd, a, c), lz)
		case f3 == 2: // slti
			return l.xw(st, rd, l.set01(CondLt, a, c), 63)
		case f3 == 3: // sltiu (seqz for 1)
			if imm == 1 {
				return l.xw(st, rd, l.set01(CondEq, a, immediate(0)), 63)
			}
			x, y := l.ult(a, la, c, lc)
			return l.xw(st, rd, l.set01(CondLt, x, y), 63)
		case f3 == 4: // xori
			return l.xw(st, rd, l.arith(OpXor, a, c), min(la, lc))
		case f3 == 6: // ori
			return l.xw(st, rd, l.arith(OpOr, a, c), min(la, lc))
		case f3 == 7: // andi
			return l.xw(st, rd, l.arith(OpAnd, a, c), max(la, lc))
		case f3 == 1 && imm>>6 == 0: // slli
			return l.xw(st, rd, l.arith(OpShl, a, immediate(sh)), 0)
		case f3 == 5 && imm>>6 == 0 && sh == 63 && a.Kind != Immediate: // srli 63: the sign
			return l.xw(st, rd, l.set01(CondLt, a, immediate(0)), 63)
		case f3 == 5 && imm>>6 == 0: // srli
			r, lz := l.srl(a, la, sh)
			return l.xw(st, rd, r, lz)
		case f3 == 5 && imm>>6 == 0x10: // srai
			r := l.arith(OpSar, a, immediate(sh))
			lz := 0
			if la > 0 {
				lz = la + int(sh)
			}
			return l.xw(st, rd, r, lz)
		case f3 == 5 && imm>>6 == 0x18: // rori
			if sh == 0 {
				return l.xw(st, rd, a, la)
			}
			down, _ := l.srl(a, la, sh)
			return l.xw(st, rd, l.arith(OpOr, down, l.arith(OpShl, a, immediate(64-sh))), 0)
		case f3 == 1 && w>>20 == 0x600: // clz
			return l.xw(st, rd, l.op(OpClz, a, Value{}), 57)
		case f3 == 1 && w>>20 == 0x601: // ctz
			return l.xw(st, rd, l.op(OpCtz, a, Value{}), 57)
		case f3 == 1 && w>>20 == 0x602: // cpop
			return l.xw(st, rd, l.op(OpPopcnt, a, Value{}), 57)
		case f3 == 1 && w>>20 == 0x604: // sext.b
			return l.xw(st, rd, l.signExtend(a, la, 8), 0)
		case f3 == 1 && w>>20 == 0x605: // sext.h
			return l.xw(st, rd, l.signExtend(a, la, 16), 0)
		}
	case 0x1b: // OP-IMM-32
		sh := uint64(imm & 31)
		switch {
		case f3 == 0: // addiw (sext.w for 0)
			r, lz := l.sext32(l.arith(OpAdd, a, immediate(uint64(imm))), map[bool]int{true: la, false: 0}[imm == 0])
			return l.xw(st, rd, r, lz)
		case f3 == 1 && imm>>5 == 0: // slliw
			r, lz := l.sext32(l.arith(OpShl, a, immediate(sh)), 0)
			return l.xw(st, rd, r, lz)
		case f3 == 5 && imm>>5 == 0: // srliw
			z, lz := l.zext32(a, la)
			r, lz := l.srl(z, lz, sh)
			r, lz = l.sext32(r, lz)
			return l.xw(st, rd, r, lz)
		case f3 == 5 && imm>>5 == 0x20: // sraiw
			x, _ := l.sext32(a, la)
			return l.xw(st, rd, l.arith(OpSar, x, immediate(sh)), 0)
		case f3 == 1 && imm>>6 == 0x02: // slli.uw
			z, _ := l.zext32(a, la)
			return l.xw(st, rd, l.arith(OpShl, z, immediate(uint64(imm&63))), 0)
		}
	case 0x33, 0x3b:
		b, ib, err := l.value(st, rs2)
		if err != nil {
			return err
		}
		lb := int(ib.lz)
		if w&0x7f == 0x3b {
			return l.integer32(st, w, a, la, b, lb)
		}
		switch f7<<3 | f3 {
		case 0: // add
			return l.xw(st, rd, l.combine(OpAdd, a, b), 0)
		case 0x20 << 3: // sub
			return l.xw(st, rd, l.combine(OpSub, a, b), 0)
		case 1: // sll
			return l.xw(st, rd, l.arith(OpShl, a, l.arith(OpAnd, b, immediate(63))), 0)
		case 2: // slt
			return l.xw(st, rd, l.set01(CondLt, a, b), 63)
		case 3: // sltu (snez for zero, x)
			if rs1 == 0 {
				return l.xw(st, rd, l.set01(CondNe, b, immediate(0)), 63)
			}
			x, y := l.ult(a, la, b, lb)
			return l.xw(st, rd, l.set01(CondLt, x, y), 63)
		case 4: // xor
			return l.xw(st, rd, l.arith(OpXor, a, b), min(la, lb))
		case 5: // srl
			n := l.arith(OpAnd, b, immediate(63))
			if n.Kind == Immediate {
				r, lz := l.srl(a, la, n.Imm)
				return l.xw(st, rd, r, lz)
			}
			return l.xw(st, rd, l.srlVar(a, la, n), la)
		case 0x20<<3 | 5: // sra
			return l.xw(st, rd, l.arith(OpSar, a, l.arith(OpAnd, b, immediate(63))), 0)
		case 6: // or
			return l.xw(st, rd, l.arith(OpOr, a, b), min(la, lb))
		case 7: // and
			return l.xw(st, rd, l.arith(OpAnd, a, b), max(la, lb))
		case 1<<3 | 0: // mul
			return l.xw(st, rd, l.arith(OpMul, a, b), 0)
		case 1<<3 | 1: // mulh
			return l.xw(st, rd, l.op(OpMulHi, a, b), 0)
		case 1<<3 | 3: // mulhu
			return l.xw(st, rd, l.op(OpUMulHi, a, b), 0)
		case 1<<3 | 2: // mulhsu: the unsigned high word less b when a is negative
			hi := l.op(OpUMulHi, a, b)
			return l.xw(st, rd, l.op(OpSub, hi, l.selectOf(CondLt, a, immediate(0), b, immediate(0))), 0)
		case 0x10<<3 | 2, 0x10<<3 | 4, 0x10<<3 | 6: // sh1add, sh2add, sh3add
			return l.xw(st, rd, l.combine(OpAdd, l.arith(OpShl, a, immediate(uint64(f3/2))), b), 0)
		case 0x20<<3 | 7: // andn
			return l.xw(st, rd, l.arith(OpAnd, a, l.arith(OpXor, b, immediate(^uint64(0)))), la)
		case 0x20<<3 | 6: // orn
			return l.xw(st, rd, l.arith(OpOr, a, l.arith(OpXor, b, immediate(^uint64(0)))), 0)
		case 0x20<<3 | 4: // xnor
			return l.xw(st, rd, l.arith(OpXor, l.arith(OpXor, a, b), immediate(^uint64(0))), 0)
		case 0x05<<3 | 4, 0x05<<3 | 6: // min, max
			cmp := map[uint32]Cond{4: CondLt, 6: CondGt}[f3]
			return l.xw(st, rd, l.selectOf(cmp, a, b, a, b), min(la, lb))
		case 0x05<<3 | 5, 0x05<<3 | 7: // minu, maxu
			cmp := map[uint32]Cond{5: CondLt, 7: CondGt}[f3]
			x, y := l.ult(a, la, b, lb)
			return l.xw(st, rd, l.selectOf(cmp, x, y, a, b), min(la, lb))
		case 0x30<<3 | 1, 0x30<<3 | 5: // rol, ror
			n := l.arith(OpAnd, b, immediate(63))
			back := l.arith(OpAnd, l.arith(OpSub, immediate(0), n), immediate(63))
			if f3 == 5 {
				n, back = back, n
			}
			up := l.arith(OpShl, a, n)
			return l.xw(st, rd, l.arith(OpOr, up, l.srlVar(a, la, back)), 0)
		case 0x07<<3 | 5: // czero.eqz: 0 when b is 0
			return l.xw(st, rd, l.selectOf(CondNZ, b, Value{}, a, immediate(0)), la)
		case 0x07<<3 | 7: // czero.nez: 0 when b is not 0
			return l.xw(st, rd, l.selectOf(CondNZ, b, Value{}, immediate(0), a), la)
		}
	}
	return fmt.Errorf("unsupported instruction")
}

// integer32 lifts OP-32: the 32-bit operations, their results
// sign-extended, and Zba's add.uw.
func (l *llcRV) integer32(st *llcState, w uint32, a Value, la int, b Value, lb int) error {
	rd := rvRd(w)
	word := func(v Value) error {
		r, lz := l.sext32(v, 0)
		return l.xw(st, rd, r, lz)
	}
	n := l.arith(OpAnd, b, immediate(31))
	switch rvF7(w)<<3 | rvF3(w) {
	case 0: // addw
		return word(l.arith(OpAdd, a, b))
	case 0x20 << 3: // subw
		return word(l.arith(OpSub, a, b))
	case 1: // sllw
		return word(l.arith(OpShl, a, n))
	case 5: // srlw
		z, _ := l.zext32(a, la)
		return word(l.arith(OpSar, z, n))
	case 0x20<<3 | 5: // sraw
		x, _ := l.sext32(a, la)
		return l.xw(st, rd, l.arith(OpSar, x, n), 0)
	case 1 << 3: // mulw
		return word(l.arith(OpMul, a, b))
	case 0x04 << 3: // add.uw (zext.w with zero)
		z, lz := l.zext32(a, la)
		if rvRs2(w) == 0 {
			return l.xw(st, rd, z, lz)
		}
		return l.xw(st, rd, l.arith(OpAdd, z, b), 0)
	case 0x04<<3 | 4: // zext.h
		if rvRs2(w) != 0 {
			break
		}
		r, lz := l.truncate(a, la, 16)
		return l.xw(st, rd, r, lz)
	case 0x10<<3 | 2, 0x10<<3 | 4, 0x10<<3 | 6: // sh1add.uw, sh2add.uw, sh3add.uw
		z, _ := l.zext32(a, la)
		return l.xw(st, rd, l.arith(OpAdd, l.arith(OpShl, z, immediate(uint64(rvF3(w)/2))), b), 0)
	}
	_ = lb
	return fmt.Errorf("unsupported instruction")
}

// float lifts the D extension's computations, comparisons, conversions
// and moves: a binary64 value is its bits, in a floating-point register
// or an integer one. Arithmetic rounds to nearest (rne, or dyn: the
// rounding mode is never changed from its initial rne).
func (l *llcRV) float(st *llcState, w uint32) error {
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	f3, f7 := rvF3(w), rvF7(w)
	fr := func(r int) (Value, error) {
		v, _, err := l.value(st, rvF0+r)
		return v, err
	}
	put := func(v Value) error {
		info := llcAny
		if v.Kind == Immediate {
			info = llcConst(v.Imm)
		}
		l.set(st, rvF0+rd, v, info)
		return nil
	}
	nearest := f3 == 0 || f3 == 7
	unary := func(op Opcode, a Value) Value {
		t := l.newTemp()
		l.emit(Inst{Op: op, Dst: t, A: a})
		return t
	}
	switch {
	case (f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0d) && nearest: // fadd, fsub, fmul, fdiv
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		b, err := fr(rs2)
		if err != nil {
			return err
		}
		return put(l.op(map[uint32]Opcode{0x01: OpFAdd, 0x05: OpFSub, 0x09: OpFMul, 0x0d: OpFDiv}[f7], a, b))
	case f7 == 0x2d && rs2 == 0 && nearest: // fsqrt
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		return put(unary(OpFSqrt, a))
	case f7 == 0x11 && f3 <= 2: // fsgnj, fsgnjn, fsgnjx: magnitude of a, sign from b
		if f3 == 0 && rs1 == rs2 { // fmv.d: a copy of what the register holds
			if v := st.regs[rvF0+rs1]; v.kind == llcEntry || v.kind == llcUndef {
				st.regs[rvF0+rd] = v
				return nil
			}
		}
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		b, err := fr(rs2)
		if err != nil {
			return err
		}
		const sign = uint64(1) << 63
		var s Value
		switch {
		case f3 == 0 && rs1 == rs2:
			return put(a)
		case f3 == 1 && rs1 == rs2: // fneg
			return put(l.arith(OpXor, a, immediate(sign)))
		case f3 == 2 && rs1 == rs2: // fabs
			return put(l.arith(OpAnd, a, immediate(sign-1)))
		case f3 == 0:
			s = l.arith(OpAnd, b, immediate(sign))
		case f3 == 1:
			s = l.arith(OpAnd, l.arith(OpXor, b, immediate(sign)), immediate(sign))
		default:
			s = l.arith(OpAnd, l.arith(OpXor, a, b), immediate(sign))
		}
		return put(l.arith(OpOr, l.arith(OpAnd, a, immediate(sign-1)), s))
	case f7 == 0x51 && f3 <= 2: // fle, flt, feq over P = a ≤ b and Q = b ≤ a
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		b, err := fr(rs2)
		if err != nil {
			return err
		}
		p := l.op(OpFLe, a, b)
		var r Value
		switch f3 {
		case 0:
			r = p
		case 1:
			r = l.op(OpAnd, p, l.op(OpXor, l.op(OpFLe, b, a), immediate(1)))
		default:
			r = l.op(OpAnd, p, l.op(OpFLe, b, a))
		}
		return l.xw(st, rd, r, 63)
	case f7 == 0x61 && rs2 == 2 && f3 == 1: // fcvt.l.d, rtz: saturating; NaN is 2⁶³ − 1
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		ordered := l.op(OpFLe, a, a)
		return l.xw(st, rd, l.selectOf(CondNe, ordered, immediate(0), unary(OpFloatToInt, a), immediate(1<<63-1)), 0)
	case f7 == 0x69 && (rs2 == 2 || rs2 == 0) && nearest: // fcvt.d.l, fcvt.d.w
		a, ia, err := l.value(st, rs1)
		if err != nil {
			return err
		}
		if rs2 == 0 {
			a, _ = l.sext32(a, int(ia.lz))
		}
		return put(unary(OpIntToFloat, a))
	case f7 == 0x71 && rs2 == 0 && f3 == 0: // fmv.x.d
		a, err := fr(rs1)
		if err != nil {
			return err
		}
		return l.xw(st, rd, a, 0)
	case f7 == 0x79 && rs2 == 0 && f3 == 0: // fmv.d.x
		a, _, err := l.value(st, rs1)
		if err != nil {
			return err
		}
		return put(a)
	}
	return fmt.Errorf("unsupported instruction")
}

// checkLLVMRuntimeRISCV checks the object's runtime functions
// instruction by instruction against llvmRuntimeRISCV: each symbol's
// code is exactly its listing's uncompressed instructions, each
// rendering as its want (llvmDecodedTextRV).
func checkLLVMRuntimeRISCV(o *llvmObject, m *Module, symbols map[string]string) error {
	uniform, err := LLVMUniform(m)
	if err != nil {
		return err
	}
	for _, rt := range llvmRuntimeRISCV(m, symbols, uniform) {
		s, ok := o.symbol(rt.name)
		if !ok {
			return fmt.Errorf("llc object: no runtime function %s", rt.name)
		}
		code, err := o.code(s)
		if err != nil {
			return fmt.Errorf("llc object: %w", err)
		}
		if len(code) != 4*len(rt.lines) {
			return fmt.Errorf("llc object: runtime function %s has %d bytes of code, want %d instructions", rt.name, len(code), len(rt.lines))
		}
		labels := map[uint64]string{}
		for i, l := range rt.lines {
			if l.label != "" {
				labels[s.addr+uint64(4*i)] = l.label
			}
		}
		hi, hiReg := uint64(0), -1
		for i, l := range rt.lines {
			w := binary.LittleEndian.Uint32(code[4*i:])
			pc := s.addr + uint64(4*i)
			if got := llvmDecodedTextRV(o, w, pc, labels, hiReg, hi); got != l.want {
				return fmt.Errorf("llc object: %s instruction %d is %q, want %q", rt.name, i, got, l.want)
			}
			hiReg = -1
			if w&0x7f == 0x17 {
				hiReg, hi = rvRd(w), pc+uint64(int64(int32(w&0xfffff000)))
			}
		}
	}
	return nil
}

// llvmDecodedTextRV renders runtime instruction w at pc as
// llvmRuntimeRISCV's wants list it: the base instructions the runtime
// uses with ABI register names, every field of the encoding shown; a
// branch's or jump's target is its label or symbol; auipc is
// "%pcrel_hi", and an offset completing the auipc just before it (of
// register hiReg, which formed address hi) is %pcrel_lo of the symbol
// at the address. Any other word renders as itself, which no want is.
func llvmDecodedTextRV(o *llvmObject, w uint32, pc uint64, labels map[uint64]string, hiReg int, hi uint64) string {
	if w&3 != 3 {
		return fmt.Sprintf("%#08x", w)
	}
	r := func(n int) string { return rvRegNames[n] }
	rd, rs1, rs2 := rvRd(w), rvRs1(w), rvRs2(w)
	f3, f7 := rvF3(w), rvF7(w)
	name := func(a uint64) string {
		if l, ok := labels[a]; ok {
			return l
		}
		var best *llvmSym
		for i := range o.syms {
			if s := &o.syms[i]; s.addr == a && (s.fn || s.object) && (best == nil || s.size < best.size) {
				best = s
			}
		}
		if best != nil {
			return best.name
		}
		return fmt.Sprintf("%#x", a)
	}
	off := func(imm int64) string {
		if rs1 == hiReg {
			return "%pcrel_lo(" + name(hi+uint64(imm)) + ")"
		}
		return strconv.FormatInt(imm, 10)
	}
	ops := func(names string) string { return strings.Fields(names)[f3] }
	switch w & 0x7f {
	case 0x37:
		return fmt.Sprintf("lui %s, %#x", r(rd), w>>12)
	case 0x17:
		return "auipc " + r(rd) + ", %pcrel_hi"
	case 0x13:
		imm := rvImmI(w)
		switch {
		case f3 == 1 && imm>>6 == 0:
			return fmt.Sprintf("slli %s, %s, %d", r(rd), r(rs1), imm)
		case f3 == 5 && imm>>6 == 0:
			return fmt.Sprintf("srli %s, %s, %d", r(rd), r(rs1), imm)
		case f3 == 5 && imm>>6 == 0x10:
			return fmt.Sprintf("srai %s, %s, %d", r(rd), r(rs1), imm&63)
		case f3 != 1 && f3 != 5:
			return fmt.Sprintf("%s %s, %s, %s", ops("addi - slti sltiu xori - ori andi"), r(rd), r(rs1), off(imm))
		}
	case 0x1b:
		if f3 == 0 {
			return fmt.Sprintf("addiw %s, %s, %d", r(rd), r(rs1), rvImmI(w))
		}
	case 0x33:
		var op string
		switch f7 {
		case 0:
			op = ops("add sll slt sltu xor srl or and")
		case 1:
			op = ops("mul mulh mulhsu mulhu div divu rem remu")
		case 0x20:
			op = map[uint32]string{0: "sub", 5: "sra"}[f3]
		}
		if op != "" {
			return fmt.Sprintf("%s %s, %s, %s", op, r(rd), r(rs1), r(rs2))
		}
	case 0x03:
		if f3 != 7 {
			return fmt.Sprintf("%s %s, %s(%s)", ops("lb lh lw ld lbu lhu lwu -"), r(rd), off(rvImmI(w)), r(rs1))
		}
	case 0x23:
		if f3 < 4 {
			return fmt.Sprintf("%s %s, %s(%s)", ops("sb sh sw sd"), r(rs2), off(rvImmS(w)), r(rs1))
		}
	case 0x63:
		if f3 != 2 && f3 != 3 {
			return fmt.Sprintf("%s %s, %s, %s", ops("beq bne - - blt bge bltu bgeu"), r(rs1), r(rs2), name(pc+uint64(rvImmB(w))))
		}
	case 0x6f:
		return fmt.Sprintf("jal %s, %s", r(rd), name(pc+uint64(rvImmJ(w))))
	case 0x67:
		if f3 == 0 {
			return fmt.Sprintf("jalr %s, %s(%s)", r(rd), off(rvImmI(w)), r(rs1))
		}
	case 0x73:
		switch w {
		case 0x73:
			return "ecall"
		case 0x00100073:
			return "ebreak"
		}
	case 0x0f:
		if w&0xf00fff80 == 0 {
			set := func(b uint32) string {
				var s string
				for i, c := range "iorw" {
					if b>>(3-i)&1 == 1 {
						s += string(c)
					}
				}
				return s
			}
			return fmt.Sprintf("fence %s, %s", set(w>>24&15), set(w>>20&15))
		}
	}
	return fmt.Sprintf("%#08x", w)
}
