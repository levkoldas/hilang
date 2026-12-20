package backend

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"

	"golang.org/x/arch/arm64/arm64asm"
)

// Lifting llc's AArch64 code (AAPCS64, LLVM's tailcc) into MIR over the
// machine's locations, as mclift_llvm_x86.go lifts x86-64's: the stack
// is words at offsets from the stack pointer at entry, which must be a
// known offset at every instruction, and an abstract interpretation to
// a fixpoint (llcState) knows at every instruction which locations hold
// a value the lifted function computes. The locations are the general
// registers x0–x30 (0–30), the two 64-bit lanes of each vector register
// (lane 0, the scalar binary64 Dn, at llaV0+n, lane 1 at llaLane1+n),
// the flags' operands (llaFlag0) and a conditional compare's condition
// (llaPass), and the stack words from llcSlot0.
//
// The return address is x30 (the link register): it is an entry value
// like the callee-saved registers x19–x29 and d8–d15 (lane 0 of v8–v15),
// and at every return and tail jump each holds its entry value again
// and the stack pointer is the entry's plus the stack arguments the
// function frees (llaPops: tailcc callees pop their stack arguments,
// 16-byte aligned). No store reaches below the stack pointer: AArch64
// Linux has no red zone. A call clobbers x0–x18, x30, the vector
// registers but lanes 0 of v8–v15, and the flags.
//
// Addresses of the module's data and functions (adrp, then an add or a
// load or store of the :lo12: offset) are tracked as llcAddr values and
// read as OpDataAddr and OpFuncAddr; the thread pointer (mrs
// TPIDR_EL0) is llcTP, whose first word is the thread's arena pointer.
// Calls to MIR functions, to the runtime's helpers (llvmRuntimeAArch64)
// and system calls (svc #0, the number in x8) lift as on x86-64.
//
// An exclusive pair (ldaxr … stlxr, cbnz retrying from the ldaxr) whose
// instructions between are register computations and at most one exit
// is one OpAtomic (llaRegion): its store-release succeeds on the lifted
// path, every earlier attempt having stored nothing; the LSE atomics
// (swpal, ldaddal, casal) are OpAtomic directly, ldar an atomic get.

const (
	llaV0    = 32 // lane 0 of vector register n (binary64 Dn) is llaV0+n
	llaLane1 = 64 // lane 1 of vector register n is llaLane1+n
	llaFlag0 = 96 // the flags' operands F0 and F1 (llcFlags)
	llaPass  = 98 // the condition a conditional compare passed (llcFlags.ccmp)
	llaLocs  = 99
	llaZR    = 31 // register number 31: the zero register or the stack pointer
	llaLR    = 30
)

// llaCalleeSaved are the callee-saved general registers x19–x29 (x29 the
// frame pointer); lanes 0 of v8–v15 are the callee-saved d8–d15.
var llaCalleeSaved = [...]int{19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29}

type llaInst struct {
	pc uint64
	w  uint32
}

// llaRegion is an exclusive pair lifted as one OpAtomic: the ldaxr's
// word at its base register, then end (the stlxr), whose status register
// the cbnz at end+1 retries on. op is the MIR operation; its operands
// are registers at the ldaxr (unwritten in the region) or immediates:
// set's value (src), add's addend (src, or imm when src < 0), cas's
// expected value (exp, or imm when exp < 0) and new value (src).
type llaRegion struct {
	end    int
	op     string
	src    int
	exp    int
	imm    uint64
	writes []int // registers the region writes after the ldaxr
}

// llcArm lifts one function of llc's AArch64 code.
type llcArm struct {
	llcLift
	insts   []llaInst
	index   map[uint64]int // instruction by address
	regions map[int]*llaRegion
	stlxr   map[int]bool // the stores ending regions
	pc      uint64       // the address of the instruction being lifted
}

// llaParams places each parameter of sig: x0–x7 for integers, d0–d7
// for binary64 values, else (negative) stack word −(loc+1).
func llaParams(sig Signature) []int {
	var locs []int
	ints, floats, stack := 0, 0, 0
	for _, c := range sig.Params {
		switch {
		case c == ClassFloat && floats < 8:
			locs = append(locs, llaV0+floats)
			floats++
		case c != ClassFloat && ints < 8:
			locs = append(locs, ints)
			ints++
		default:
			locs = append(locs, -1-stack)
			stack++
		}
	}
	return locs
}

// llaPops is the bytes a tailcc function of signature sig frees on
// return: its stack arguments, 16-byte aligned (LLVM's AArch64 lowering
// of a callee-popped argument area). The entry takes the C convention
// and frees nothing.
func (l *llcArm) llaPops(name string, sig Signature) int64 {
	if name == l.m.Entry {
		return 0
	}
	words := 0
	for _, loc := range llaParams(sig) {
		if loc < 0 {
			words++
		}
	}
	return int64(8*words+15) &^ 15
}

func llaResultLoc(c Class) int {
	if c == ClassFloat {
		return llaV0
	}
	return 0
}

// liftLLVMAArch64 lifts fn's llc code at symbol s.
func liftLLVMAArch64(o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData) (*Function, error) {
	code, err := o.code(s)
	if err != nil {
		return nil, err
	}
	if len(code)%4 != 0 {
		return nil, fmt.Errorf("code of %d bytes", len(code))
	}
	l := &llcArm{llcLift: newLLCLift(o, m, fn, s, names, data), index: map[uint64]int{}, regions: map[int]*llaRegion{}, stlxr: map[int]bool{}}
	l.pops = l.llaPops(fn.Name, fn.Signature())
	l.params, l.argBase, l.argTop, l.redZone = llaParams(fn.Signature()), 0, l.pops, 0
	for at := 0; at < len(code); at += 4 {
		w := binary.LittleEndian.Uint32(code[at:])
		if _, err := arm64asm.Decode(code[at : at+4]); err != nil && !llaLSE(w) {
			return nil, fmt.Errorf("%#x: undecodable instruction %08x: %v", at, w, err)
		}
		l.index[s.addr+uint64(at)] = len(l.insts)
		l.insts = append(l.insts, llaInst{pc: s.addr + uint64(at), w: w})
	}
	starts, err := l.split()
	if err != nil {
		return nil, err
	}
	if err := l.exclusive(); err != nil {
		return nil, err
	}
	l.splitAt(starts, len(l.insts))
	l.block, l.entry = l.liftBlock, l.entryState()
	lifted, err := l.lift()
	if err != nil {
		return nil, err
	}
	// Tests the paths into them decide go first: refining an edge
	// makes the location a join of the constant and its value, which a
	// later test of it would read.
	foldDecidedBranches(lifted)

	return refineEqualEdges(lifted, func(r int) bool { return r < llaFlag0 }), nil
}

// llaLSE reports whether w is one of the LSE atomics the lifter reads
// (arm64asm decodes ARMv8.0 only): 64-bit swpal, ldaddal or casal.
func llaLSE(w uint32) bool {
	switch w & 0xffe0fc00 {
	case 0xf8e08000, 0xf8e00000, 0xc8e0fc00:
		return true
	}
	return false
}

// branchTarget is the target of a direct branch (b, bl, b.cond, cbz,
// cbnz, tbz, tbnz) at mi.
func (mi *llaInst) branchTarget() (uint64, bool) {
	w := mi.w
	var off int64
	switch {
	case w&0x7c000000 == 0x14000000: // b, bl
		off = int64(int32(w<<6)>>6) * 4
	case w&0xff000010 == 0x54000000, w&0x7e000000 == 0x34000000: // b.cond, cbz, cbnz
		off = int64(int32(w<<8)>>13) * 4
	case w&0x7e000000 == 0x36000000: // tbz, tbnz
		off = int64(int32(w<<13)>>18) * 4
	default:
		return 0, false
	}
	return mi.pc + uint64(off), true
}

func llaIsBL(w uint32) bool { return w&0xfc000000 == 0x94000000 }

// ends reports whether an instruction ends a block: a branch, a return,
// a system call (which may be the exit), a trap or a call to the exit.
func (l *llcArm) ends(mi *llaInst) bool {
	w := mi.w
	switch {
	case w&0xfffffc1f == 0xd61f0000, w&0xfffffc1f == 0xd65f0000: // br, ret
		return true
	case w == 0xd4000001, w&0xffe0001f == 0xd4200000: // svc #0, brk
		return true
	case llaIsBL(w):
		t, _ := mi.branchTarget()
		return l.symbolAt(t) == llvmExit
	}
	_, ok := mi.branchTarget()
	return ok
}

// split finds the block starts: the entry, the targets of branches
// inside the function and the instruction after every block end.
func (l *llcArm) split() (map[int]bool, error) {
	starts := map[int]bool{0: true}
	for i := range l.insts {
		mi := &l.insts[i]
		if !l.ends(mi) {
			continue
		}
		if i+1 < len(l.insts) {
			starts[i+1] = true
		}
		if t, ok := mi.branchTarget(); ok && !llaIsBL(mi.w) && l.inside(t) {
			k, ok := l.index[t]
			if !ok {
				return nil, fmt.Errorf("%#x: branch into an instruction", mi.pc-l.sym.addr)
			}
			starts[k] = true
		}
	}
	return starts, nil
}

func (l *llcArm) entryState() *llcState {
	st := &llcState{slots: map[int64]llcVal{}}
	for _, r := range llaCalleeSaved {
		st.regs[r] = llcVal{kind: llcEntry, reg: int8(r)}
	}
	st.regs[llaLR] = llcVal{kind: llcEntry, reg: llaLR}
	for v := 8; v < 16; v++ {
		st.regs[llaV0+v] = llcVal{kind: llcEntry, reg: int8(llaV0 + v)}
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

// llaPure reports whether w is an integer data-processing instruction
// (op0 100x: immediate, x101: register), which reads and writes
// registers and the flags only.
func llaPure(w uint32) bool {
	return w>>26&7 == 4 || w>>25&7 == 5
}

// llaDest is the general register an instruction of llaPure's data
// processing writes (-1: none or the zero register), and whether it
// writes the stack pointer.
func llaDest(w uint32) (int, bool) {
	if !llaPure(w) {
		return -1, false
	}
	rd := int(w & 31)
	setsFlags := w>>29&1 == 1
	switch {
	case w>>23&0x3f == 0x22: // add/sub immediate: Rd = SP unless flag-setting
		if rd == llaZR {
			return -1, !setsFlags
		}
	case w>>23&0x3f == 0x24: // logical immediate: Rd = SP unless ands
		if rd == llaZR {
			return -1, w>>29&3 != 3
		}
	case w&0x1fe00000 == 0x1a400000: // ccmp, ccmn: flags only
		return -1, false
	case w>>24&0x1f == 0x0b && w>>21&1 == 1: // add/sub extended: Rd = SP unless flag-setting
		if rd == llaZR {
			return -1, !setsFlags
		}
	case rd == llaZR:
		return -1, false
	}
	return rd, false
}

// exclusive finds the exclusive pairs (llaRegion) among the code's
// instructions: every ldaxr must begin one and every stlxr end one.
// No branch but the retry may enter a region after its ldaxr, and its
// exits leave it.
func (l *llcArm) exclusive() error {
	targets := map[int]int{} // branch target → a branch to it
	for i := range l.insts {
		if t, ok := l.insts[i].branchTarget(); ok && !llaIsBL(l.insts[i].w) && l.inside(t) {
			targets[l.index[t]] = i
		}
	}
	for j := range l.insts {
		w := l.insts[j].w
		if w&0xfffffc00 != 0xc85ffc00 { // ldaxr xt, [xn]
			continue
		}
		r, err := l.region(j, targets)
		if err != nil {
			return fmt.Errorf("%#x: exclusive pair: %w", l.insts[j].pc-l.sym.addr, err)
		}
		l.regions[j] = r
		l.stlxr[r.end] = true
	}
	for k := range l.insts {
		if w := l.insts[k].w; w&0xffe0fc00 == 0xc800fc00 && !l.stlxr[k] {
			return fmt.Errorf("%#x: stlxr outside an exclusive pair", l.insts[k].pc-l.sym.addr)
		}
	}
	return nil
}

// region recognizes the exclusive pair beginning with the ldaxr at j.
func (l *llcArm) region(j int, targets map[int]int) (*llaRegion, error) {
	lw := l.insts[j].w
	dst, base := int(lw&31), lw>>5&31
	end := -1
	var exits []int
	for k := j + 1; k < len(l.insts) && k <= j+16; k++ {
		w := l.insts[k].w
		if w&0xffe0fc00 == 0xc800fc00 && w>>5&31 == base { // stlxr ws, xt, [xn]
			end = k
			break
		}
		if _, ok := l.insts[k].branchTarget(); ok && !llaIsBL(w) && w&0x7c000000 != 0x14000000 {
			exits = append(exits, k)
			continue
		}
		if !llaPure(w) {
			return nil, fmt.Errorf("%08x between ldaxr and stlxr", w)
		}
	}
	if end < 0 || end+1 >= len(l.insts) {
		return nil, fmt.Errorf("no stlxr")
	}
	sw := l.insts[end].w
	status := sw >> 16 & 31
	retry := l.insts[end+1].w
	if retry&0xff00001f != 0x35000000|status { // cbnz ws
		return nil, fmt.Errorf("stlxr not retried")
	}
	if t, _ := l.insts[end+1].branchTarget(); l.index[t] != j || !l.inside(t) {
		return nil, fmt.Errorf("stlxr retried elsewhere")
	}
	for t, from := range targets {
		if t > j && t <= end+1 {
			return nil, fmt.Errorf("branch at %#x into the pair", l.insts[from].pc-l.sym.addr)
		}
	}
	for _, e := range exits {
		t, _ := l.insts[e].branchTarget()
		if k := l.index[t]; l.inside(t) && k >= j && k <= end+1 {
			return nil, fmt.Errorf("branch inside the pair")
		}
	}
	r := &llaRegion{end: end, src: int(sw & 31), exp: -1}
	written := func(reg, from, to int) int { // the last writer of reg in [from, to), or -1
		last := -1
		for k := from; k < to; k++ {
			if d, sp := llaDest(l.insts[k].w); sp {
				return -2
			} else if d == reg {
				last = k
			}
		}
		return last
	}
	for k := j + 1; k < end; k++ {
		d, sp := llaDest(l.insts[k].w)
		if sp {
			return nil, fmt.Errorf("stack pointer written in the pair")
		}
		if _, isBranch := l.insts[k].branchTarget(); d >= 0 && !isBranch && !slices.Contains(r.writes, d) {
			r.writes = append(r.writes, d)
		}
		if d == int(base) {
			return nil, fmt.Errorf("address register written in the pair")
		}
	}
	r.writes = append(r.writes, int(status))
	if slices.Contains(r.writes, int(base)) {
		return nil, fmt.Errorf("address register written in the pair")
	}
	src := r.src
	switch len(exits) {
	case 0:
		p := written(src, j+1, end)
		if src == llaZR || p == -1 {
			r.op = atomicSet
			return r, nil
		}
		if p < 0 || dst == llaZR || written(dst, j+1, p) != -1 {
			return nil, fmt.Errorf("stored value not lifted")
		}
		w := l.insts[p].w
		switch {
		case w&0x9f800000 == 0x91000000 && int(w>>5&31) == dst: // add, adds, sub, subs xd, xn, #imm
			imm := uint64(w >> 10 & 0xfff)
			if w>>22&1 == 1 {
				imm <<= 12
			}
			if w>>30&1 == 1 { // sub, subs
				imm = -imm
			}
			r.op, r.src, r.imm = atomicAdd, -1, imm
			return r, nil
		case w&0xdfe0fc00 == 0x8b000000 && int(w>>5&31) == dst: // add, adds xd, xn, xm
			if m := int(w >> 16 & 31); m != llaZR && !slices.Contains(r.writes[:len(r.writes)-1], m) {
				r.op, r.src = atomicAdd, m
				return r, nil
			}
		}
		return nil, fmt.Errorf("stored value %08x", w)
	case 1:
		e := exits[0]
		if src != llaZR && slices.Contains(r.writes, src) {
			return nil, fmt.Errorf("compare-and-swap's new value written in the pair")
		}
		if dst == llaZR || written(dst, j+1, e) != -1 {
			return nil, fmt.Errorf("compare-and-swap's old value not tested")
		}
		w := l.insts[e].w
		switch {
		case w&0xff00001f == 0xb5000000|uint32(dst): // cbnz xd: expected 0
			r.op, r.imm = atomicCAS, 0
			return r, nil
		case w&0xff00001f == 0x54000001 && e > j+1: // b.ne after cmp xd, op
			c := l.insts[e-1].w
			switch {
			case c&0xff80001f == 0xf100001f && int(c>>5&31) == dst: // cmp xd, #imm
				imm := uint64(c >> 10 & 0xfff)
				if c>>22&1 == 1 {
					imm <<= 12
				}
				r.op, r.imm = atomicCAS, imm
				return r, nil
			case c&0xffe0fc1f == 0xeb00001f && int(c>>5&31) == dst: // cmp xd, xm
				if m := int(c >> 16 & 31); m != llaZR && !slices.Contains(r.writes, m) {
					r.op, r.exp = atomicCAS, m
					return r, nil
				}
			}
		}
		return nil, fmt.Errorf("compare-and-swap's test %08x", w)
	}
	return nil, fmt.Errorf("%d exits", len(exits))
}

// liftBlock lifts b's instructions from state st into l.out and returns
// its terminator.
func (l *llcArm) liftBlock(b *llcBlock, st *llcState) (Term, error) {
	for i := b.start; i < b.end; i++ {
		term, done, err := l.step(st, i)
		if err != nil {
			mi := &l.insts[i]
			text := fmt.Sprintf("%08x", mi.w)
			var raw [4]byte
			binary.LittleEndian.PutUint32(raw[:], mi.w)
			if in, derr := arm64asm.Decode(raw[:]); derr == nil {
				text = arm64asm.GNUSyntax(in)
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

// value is the lifted value a location holds: a lifted word (its
// constant when known), or an address of the module (llcAddr) as
// OpDataAddr or OpFuncAddr.
func (l *llcArm) value(st *llcState, r int) (Value, llcVal, error) {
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
	return Value{}, llcVal{}, fmt.Errorf("%s holds no lifted value", llaLocName(r))
}

// address materializes address a of the laid-out object: a MIR
// function's (OpFuncAddr) or a data item's plus a displacement.
func (l *llcArm) address(a uint64) (Value, error) {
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

func llaLocName(r int) string {
	switch {
	case r < 31:
		return fmt.Sprintf("x%d", r)
	case r >= llaV0 && r < llaLane1:
		return fmt.Sprintf("v%d", r-llaV0)
	case r >= llaLane1 && r < llaFlag0:
		return fmt.Sprintf("v%d.d[1]", r-llaLane1)
	}
	return fmt.Sprintf("location %d", r)
}

// xr reads general register r (31: the zero register) as a 64-bit (sf)
// or 32-bit value, zero-extended.
func (l *llcArm) xr(st *llcState, r uint32, sf bool) (Value, llcVal, error) {
	if r == llaZR {
		return immediate(0), llcConst(0), nil
	}
	v, info, err := l.value(st, int(r))
	if err != nil || sf {
		return v, info, err
	}
	if info.known {
		c := info.c & mask(32)
		return immediate(c), llcConst(c), nil
	}
	t, lz := l.truncate(v, int(info.lz), 32)
	return t, llcWord(lz), nil
}

// set moves v, known to be info, into location r.
func (l *llcArm) set(st *llcState, r int, v Value, info llcVal) {
	if info.known {
		v = immediate(info.c)
	}
	if v != regValue(r) {
		l.emit(Inst{Op: OpMov, Dst: regValue(r), A: v})
	}
	st.regs[r] = info
}

// xw writes v (with lz leading zero bits) to general register r (31:
// the zero register, which discards it): a 32-bit result zero-extends.
func (l *llcArm) xw(st *llcState, r uint32, sf bool, v Value, lz int) {
	if !sf {
		v, lz = l.truncate(v, lz, 32)
	}
	if r == llaZR {
		return
	}
	info := llcWord(lz)
	if v.Kind == Immediate {
		info = llcConst(v.Imm)
	}
	l.set(st, int(r), v, info)
}

// shiftOp applies a shift of type typ (LSL, LSR, ASR, ROR) by n to the
// size-bit value v (known lz leading zeros).
func (l *llcArm) shiftOp(v Value, lz, size int, typ, n uint32) (Value, int) {
	if n == 0 {
		return v, lz
	}
	switch typ {
	case 0:
		return l.truncate(l.op(OpShl, v, immediate(uint64(n))), 0, size)
	case 1:
		if size < 64 || lz > 0 {
			return l.op(OpSar, v, immediate(uint64(n))), lz + int(n)
		}
		return l.lshr(v, uint64(n)), int(n)
	case 2:
		return l.truncate(l.op(OpSar, l.signExtend(v, lz, size), immediate(uint64(n))), 0, size)
	}
	down := l.op(OpSar, v, immediate(uint64(n)))
	if size == 64 {
		down = l.lshr(v, uint64(n))
	}
	return l.truncate(l.op(OpOr, down, l.op(OpShl, v, immediate(uint64(size)-uint64(n)))), 0, size)
}

// operand2 is the shifted register operand of a data-processing
// (shifted register) instruction.
func (l *llcArm) operand2(st *llcState, w uint32, sf bool) (Value, int, error) {
	size := 32
	if sf {
		size = 64
	}
	v, info, err := l.xr(st, w>>16&31, sf)
	if err != nil {
		return Value{}, 0, err
	}
	n := w >> 10 & 63
	if !sf && n >= 32 {
		return Value{}, 0, fmt.Errorf("shift by %d", n)
	}
	r, lz := l.shiftOp(v, int(info.lz), size, w>>22&3, n)
	if v.Kind == Immediate && n == 0 {
		return v, int(info.lz), nil
	}
	return r, lz, nil
}

// extended is the extended register operand of add/sub (extended
// register): Rm extended by option, shifted left by imm3.
func (l *llcArm) extended(st *llcState, w uint32, sf bool) (Value, error) {
	option, shift := w>>13&7, w>>10&7
	if shift > 4 {
		return Value{}, fmt.Errorf("extend shift %d", shift)
	}
	v, info, err := l.xr(st, w>>16&31, option&3 == 3)
	if err != nil {
		return Value{}, err
	}
	from := 8 << (option & 3)
	if option < 4 {
		v, _ = l.truncate(v, int(info.lz), from)
	} else {
		v = l.signExtend(v, int(info.lz), from)
	}
	if shift > 0 {
		v = l.op(OpShl, v, immediate(uint64(shift)))
	}
	return v, nil
}

// setFlags records the flags of an operation of size bits over the
// lifted values f0 and f1.
func (l *llcArm) setFlags(st *llcState, kind llcFlagKind, size int, f0, f1 Value, i0, i1 llcVal) {
	l.emit(Inst{Op: OpMov, Dst: regValue(llaFlag0), A: f0})
	l.emit(Inst{Op: OpMov, Dst: regValue(llaFlag0 + 1), A: f1})
	st.flags = llcFlags{kind: kind, size: uint8(size), lz0: i0.lz, lz1: i1.lz, known1: i1.known, c1: i1.c}
}

// unsigned is the unsigned comparison c of the size-bit values a and b
// (zero-extended), as a signed one.
func (l *llcArm) unsigned(c Cond, a, b Value, size int) llcCond {
	if size < 64 {
		return llcCond{cmp: c, a: a, b: b}
	}
	flip := func(v Value) Value {
		if v.Kind == Immediate {
			return immediate(v.Imm ^ 1<<63)
		}
		return l.op(OpXor, v, immediate(1<<63))
	}
	return llcCond{cmp: c, a: flip(a), b: flip(b)}
}

// llaConstCond evaluates condition cc on the constant flags nzcv.
func llaConstCond(cc uint32, nzcv uint8) bool {
	n, z, c, v := nzcv&8 != 0, nzcv&4 != 0, nzcv&2 != 0, nzcv&1 != 0
	var r bool
	switch cc >> 1 {
	case 0:
		r = z
	case 1:
		r = c
	case 2:
		r = n
	case 3:
		r = v
	case 4:
		r = c && !z
	case 5:
		r = n == v
	case 6:
		r = !z && n == v
	default:
		return true
	}
	if cc&1 == 1 {
		return !r
	}
	return r
}

func (l *llcArm) negated(c llcCond) llcCond {
	if c.cmp == CondNZ && c.a.Kind == Immediate {
		return llcCond{cmp: CondNZ, a: immediate(b2u(c.a.Imm == 0))}
	}
	if c.cmp == CondNZ {
		return llcCond{cmp: CondNZ, a: l.not(c.a)}
	}
	c.cmp = negate(c.cmp)
	return c
}

// cond is condition cc (the Arm ARM's ConditionHolds) on the current
// flags.
func (l *llcArm) cond(st *llcState, cc uint32) (llcCond, error) {
	if cc>>1 == 7 {
		return llcCond{cmp: CondNZ, a: immediate(1)}, nil
	}
	f := st.flags
	if f.kind == flagsNone {
		return llcCond{}, fmt.Errorf("flags not set by a lifted operation")
	}
	c, err := l.flagCond(f, cc)
	if err != nil || !f.ccmp {
		return c, err
	}
	// A conditional compare's flags: its comparison's when it passed,
	// else the constant nzcv.
	pass := regValue(llaPass)
	if llaConstCond(cc, f.nzcv) {
		return llcCond{cmp: CondNZ, a: l.op(OpOr, l.not(pass), l.boolean(c))}, nil
	}
	return llcCond{cmp: CondNZ, a: l.op(OpAnd, pass, l.boolean(c))}, nil
}

// flagCond is condition cc on flags f, its conditional compare's
// condition aside.
func (l *llcArm) flagCond(f llcFlags, cc uint32) (llcCond, error) {
	size := int(f.size)
	f0, f1 := regValue(llaFlag0), regValue(llaFlag0+1)
	if f.known1 {
		f1 = immediate(f.c1)
	}
	signed := func(cmp Cond, a Value, la int, b Value, lb int) llcCond {
		return llcCond{cmp: cmp, a: l.signExtend(a, la, size), b: l.signExtend(b, lb, size)}
	}
	result := func() Value {
		var r Value
		switch f.kind {
		case flagsSub:
			r = l.op(OpSub, f0, f1)
		case flagsAdd:
			r = l.op(OpAdd, f0, f1)
		default:
			return f0
		}
		r, _ = l.truncate(r, 0, size)
		return r
	}
	negative := func(r Value) llcCond {
		if size == 64 {
			return llcCond{cmp: CondLt, a: r, b: immediate(0)}
		}
		return llcCond{cmp: CondNe, a: l.op(OpAnd, r, immediate(1<<uint(size-1))), b: immediate(0)}
	}
	boolOf := func(v Value) llcCond { return llcCond{cmp: CondNZ, a: v} }
	// The four flags as 0/1 values, for the conditions without a
	// comparison of their own.
	nzcv := func() (n, z, c, v Value) {
		r := result()
		n = l.boolean(negative(r))
		z = l.op(OpSetEq, r, immediate(0))
		switch f.kind {
		case flagsSub:
			c = l.boolean(l.unsigned(CondGe, f0, f1, size))
			v = l.boolean(negative(l.op(OpAnd, l.op(OpXor, f0, f1), l.op(OpXor, f0, r))))
		case flagsAdd:
			c = l.boolean(l.unsigned(CondLt, r, f0, size))
			v = l.boolean(negative(l.op(OpAnd, l.op(OpXor, f0, r), l.op(OpXor, f1, r))))
		default:
			c, v = immediate(0), immediate(0)
		}
		return
	}
	var c llcCond
	switch f.kind {
	case flagsUcomi:
		// fcmp: P = F0 ≤ F1 and Q = F1 ≤ F0 (fle): equal is P ∧ Q, less P
		// ∧ ¬Q, greater Q ∧ ¬P, unordered ¬P ∧ ¬Q (NZCV 0011).
		p, q := l.op(OpFLe, f0, f1), l.op(OpFLe, f1, f0)
		switch cc >> 1 {
		case 0: // eq: equal
			c = boolOf(l.op(OpAnd, p, q))
		case 1: // hs: not less
			c = boolOf(l.not(l.op(OpAnd, p, l.not(q))))
		case 2: // mi: less
			c = boolOf(l.op(OpAnd, p, l.not(q)))
		case 3: // vs: unordered
			c = boolOf(l.not(l.op(OpOr, p, q)))
		case 4: // hi: greater or unordered
			c = boolOf(l.not(p))
		case 5: // ge: greater or equal
			c = boolOf(q)
		case 6: // gt: greater
			c = boolOf(l.op(OpAnd, q, l.not(p)))
		}
	case flagsLogic:
		// N and Z of the result F0, C = V = 0.
		switch cc >> 1 {
		case 0:
			c = llcCond{cmp: CondEq, a: f0, b: immediate(0)}
		case 1, 3, 4: // C, V, C ∧ ¬Z: never
			c = boolOf(immediate(0))
		case 2:
			c = negative(f0)
		case 5:
			c = signed(CondGe, f0, int(f.lz0), immediate(0), 64)
		case 6:
			c = signed(CondGt, f0, int(f.lz0), immediate(0), 64)
		}
	case flagsSub:
		switch cc >> 1 {
		case 0:
			c = llcCond{cmp: CondEq, a: f0, b: f1}
		case 1: // hs: F0 ≥ F1 unsigned (C: no borrow)
			c = l.unsigned(CondGe, f0, f1, size)
		case 2:
			c = negative(result())
		case 3:
			_, _, _, v := nzcv()
			c = boolOf(v)
		case 4:
			c = l.unsigned(CondGt, f0, f1, size)
		case 5:
			c = signed(CondGe, f0, int(f.lz0), f1, int(f.lz1))
		case 6:
			c = signed(CondGt, f0, int(f.lz0), f1, int(f.lz1))
		}
	case flagsAdd:
		switch cc >> 1 {
		case 0:
			if f.known1 {
				c = llcCond{cmp: CondEq, a: f0, b: immediate(-f.c1 & mask(size))}
			} else {
				c = llcCond{cmp: CondEq, a: result(), b: immediate(0)}
			}
		case 1: // hs: the sum carries out
			c = l.unsigned(CondLt, result(), f0, size)
		case 2:
			c = negative(result())
		case 5, 6:
			// N = V: F0 + F1 ≥ 0 exactly, which for a constant F1 = k
			// whose negation is a size-bit value is F0 ≥ −k.
			cmp := map[uint32]Cond{5: CondGe, 6: CondGt}[cc>>1]
			if k := f.c1 & mask(size); f.known1 && k != 1<<uint(size-1) {
				neg := -k & mask(size)
				return l.maybeNegate(signed(cmp, f0, int(f.lz0), immediate(neg), bits.LeadingZeros64(neg)), cc), nil
			}
			n, z, _, v := nzcv()
			ge := l.not(l.op(OpXor, n, v))
			if cmp == CondGt {
				ge = l.op(OpAnd, ge, l.not(z))
			}
			c = boolOf(ge)
		default: // vs, hi
			_, z, cf, v := nzcv()
			if cc>>1 == 3 {
				c = boolOf(v)
			} else {
				c = boolOf(l.op(OpAnd, cf, l.not(z)))
			}
		}
	default:
		return llcCond{}, fmt.Errorf("condition after flags %d", f.kind)
	}
	return l.maybeNegate(c, cc), nil
}

// maybeNegate is c, the condition of cc's even half, for cc.
func (l *llcArm) maybeNegate(c llcCond, cc uint32) llcCond {
	if cc&1 == 1 {
		return l.negated(c)
	}
	return c
}

// mem resolves base register rn plus off into a memory operand.
func (l *llcArm) mem(st *llcState, rn uint32, off int64) (llcMem, error) {
	if rn == llaZR {
		return llcMem{stack: true, off: st.sp + off}, nil
	}
	v := st.regs[rn]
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
		return llcMem{}, fmt.Errorf("base x%d holds no lifted value", rn)
	}
	base := regValue(int(rn))
	if v.known {
		base = immediate(v.c)
	}
	return llcMem{base: base, disp: off, scale: 1}, nil
}

// writeback adds imm to base register rn after a pre- or post-indexed
// access.
func (l *llcArm) writeback(st *llcState, rn uint32, imm int64) error {
	if imm == 0 {
		return nil
	}
	if rn == llaZR {
		return l.moveSP(st, st.sp+imm)
	}
	v := st.regs[rn]
	switch {
	case v.kind == llcSP:
		st.regs[rn].off += imm
		return nil
	case v.kind == llcAddr:
		// An advancing pointer into the module's data: a lifted value,
		// which a loop may carry.
		a, err := l.address(v.c + uint64(imm))
		if err != nil {
			return err
		}
		l.xw(st, rn, true, a, 0)
		return nil
	case v.word():
		l.xw(st, rn, true, l.op(OpAdd, regValue(int(rn)), immediate(uint64(imm))), 0)
		return nil
	}
	return fmt.Errorf("base x%d holds no lifted value", rn)
}

// moveSP sets the stack pointer to the entry's plus off: 16-byte
// aligned, within the frame and up to the end of the stack arguments.
// The words below it are gone: a signal handler may overwrite them.
func (l *llcArm) moveSP(st *llcState, off int64) error {
	if off > l.pops || off < -1<<20 || off%16 != 0 {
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

// loadReg loads n bytes at m into location r (signed: sign-extended
// to size bits, else zero-extended); a stack word holding what the lift
// only tracks (an entry value, a stack or object address) moves as it
// is.
func (l *llcArm) loadReg(st *llcState, r int, m llcMem, n int, signed bool, size int) error {
	if m.stack && n == 8 && m.off%8 == 0 {
		if v, ok := st.slots[m.off]; ok && v.kind != llcDef && v.kind != llcUndef {
			if r >= 0 {
				st.regs[r] = v
			}
			return nil
		}
	}
	v, info, err := l.load(st, m, n)
	if err != nil {
		return err
	}
	if signed {
		v = l.signExtend(v, int(info.lz), 8*n)
		info = llcAny
		if size == 32 {
			var lz int
			v, lz = l.truncate(v, 0, 32)
			info = llcWord(lz)
		}
	}
	if r < 0 {
		return nil
	}
	if v.Kind == Immediate {
		info = llcConst(v.Imm)
	}
	l.set(st, r, v, info)
	return nil
}

// storeReg stores the low n bytes of location r (-1: zero) at m. A
// location holding what the lift only tracks is stored to the stack as
// it is, an object address as its value elsewhere.
func (l *llcArm) storeReg(st *llcState, r int, m llcMem, n int) error {
	if r < 0 {
		return l.store(st, m, n, immediate(0), llcConst(0))
	}
	v := st.regs[r]
	if m.stack && n == 8 && v.kind != llcDef && v.kind != llcRev && v.kind != llcCnt {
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

// gpLoc is the location of general register field r of a load or store
// (31: the zero register, -1).
func gpLoc(r uint32) int {
	if r == llaZR {
		return -1
	}
	return int(r)
}

// access lifts the transfer of one register (gpr or the lanes of vector
// register vec) with memory operand m: size bytes (16: a Q register's
// two lanes).
func (l *llcArm) access(st *llcState, load, fp bool, rt uint32, m llcMem, size int, signed bool, dsize int) error {
	if !fp {
		if load {
			return l.loadReg(st, gpLoc(rt), m, size, signed, dsize)
		}
		return l.storeReg(st, gpLoc(rt), m, size)
	}
	if size != 8 && size != 16 {
		return fmt.Errorf("%d-byte vector access", size)
	}
	lanes := []int{llaV0 + int(rt), llaLane1 + int(rt)}
	for j := range size / 8 {
		mj := m
		if mj.stack {
			mj.off += int64(8 * j)
		} else if mj.isGlobal {
			mj.global += uint64(8 * j)
		} else {
			mj.disp += int64(8 * j)
		}
		var err error
		if load {
			err = l.loadReg(st, lanes[j], mj, 8, false, 64)
		} else {
			err = l.storeReg(st, lanes[j], mj, 8)
		}
		if err != nil {
			return err
		}
	}
	if load && size == 8 {
		l.set(st, lanes[1], immediate(0), llcConst(0))
	}
	return nil
}

// loadStore lifts the loads and stores of general and vector registers:
// unsigned, unscaled and pre- or post-indexed immediate offsets,
// register offsets, and pairs.
func (l *llcArm) loadStore(st *llcState, w uint32) (bool, error) {
	rt, rn := w&31, w>>5&31
	fp := w>>26&1 == 1
	switch {
	case w&0x3b000000 == 0x39000000, w&0x3b200000 == 0x38000000 && w>>10&3 != 2, w&0x3b200c00 == 0x38200800:
		size, opc := 1<<(w>>30), w>>22&3
		load, signed, dsize := opc != 0, false, 64
		if fp {
			if opc >= 2 {
				size, load = 16, opc == 3
				if w>>30 != 0 {
					return true, fmt.Errorf("vector access %08x", w)
				}
			}
		} else if opc >= 2 {
			if size == 8 && opc == 2 && (w&0x3b000000 == 0x39000000 || w>>21&1 == 1 || w>>10&3 == 0) {
				// prfm: a hint no program observes.
				return true, nil
			}
			if size == 8 || size == 4 && opc == 3 {
				return true, fmt.Errorf("load %08x", w)
			}
			signed, load = true, true
			if opc == 3 {
				dsize = 32
			}
		}
		var m llcMem
		var err error
		var wb int64
		post := false
		switch {
		case w&0x3b000000 == 0x39000000:
			m, err = l.mem(st, rn, int64(w>>10&0xfff)*int64(size))
		case w&0x3b200c00 == 0x38200800:
			m, err = l.regOffset(st, w, size)
		default:
			imm := int64(int32(w<<11) >> 23)
			switch w >> 10 & 3 {
			case 0:
				m, err = l.mem(st, rn, imm)
			case 1:
				m, err = l.mem(st, rn, 0)
				wb, post = imm, true
			case 3:
				m, err = l.mem(st, rn, imm)
				wb = imm
			}
		}
		if err != nil {
			return true, err
		}
		if wb != 0 && rn == llaZR && !post {
			// A pre-indexed store pushing below the stack pointer moves
			// it first.
			if err := l.moveSP(st, st.sp+wb); err != nil {
				return true, err
			}
			wb = 0
		}
		if err := l.access(st, load, fp, rt, m, size, signed, dsize); err != nil {
			return true, err
		}
		return true, l.writeback(st, rn, wb)
	case w&0x3a000000 == 0x28000000: // ldp, stp (and ldpsw)
		opc, load, mode := w>>30, w>>22&1 == 1, w>>23&3
		size, signed := 4<<(opc>>1), false
		if fp {
			size = 4 << opc
		} else if opc == 1 {
			if !load {
				return true, fmt.Errorf("stgp")
			}
			size, signed = 4, true
		}
		imm := int64(int32(w<<10)>>25) * int64(size)
		rt2 := w >> 10 & 31
		var m llcMem
		var err error
		var wb int64
		switch mode {
		case 1: // post
			m, err = l.mem(st, rn, 0)
			wb = imm
		case 2, 0: // offset (or non-temporal)
			m, err = l.mem(st, rn, imm)
		case 3: // pre
			if rn == llaZR {
				if err := l.moveSP(st, st.sp+imm); err != nil {
					return true, err
				}
				m, err = l.mem(st, rn, 0)
			} else {
				m, err = l.mem(st, rn, imm)
				wb = imm
			}
		}
		if err != nil {
			return true, err
		}
		dsize := 64
		if size == 4 && !signed {
			dsize = 32
		}
		m2 := m
		switch {
		case m2.stack:
			m2.off += int64(size)
		case m2.isGlobal:
			m2.global += uint64(size)
		default:
			m2.disp += int64(size)
		}
		if load && rt == rt2 && !fp {
			return true, fmt.Errorf("ldp into one register")
		}
		if err := l.access(st, load, fp, rt, m, size, signed, dsize); err != nil {
			return true, err
		}
		if err := l.access(st, load, fp, rt2, m2, size, signed, dsize); err != nil {
			return true, err
		}
		return true, l.writeback(st, rn, wb)
	}
	return false, nil
}

// regOffset resolves [xn, xm/wm {, extend/lsl #s}] of an access of size
// bytes.
func (l *llcArm) regOffset(st *llcState, w uint32, size int) (llcMem, error) {
	option, s := w>>13&7, w>>12&1
	m, err := l.mem(st, w>>5&31, 0)
	if err != nil {
		return llcMem{}, err
	}
	if m.stack || m.isGlobal || m.arena {
		g := m
		if !m.isGlobal {
			return llcMem{}, fmt.Errorf("indexed access of the stack")
		}
		// A table of the module's data: its item's address plus the
		// index.
		gl, ok := l.global(g.global)
		if !ok {
			return llcMem{}, fmt.Errorf("indexed access of %#x", g.global)
		}
		if m, err = l.dataMem(gl); err != nil {
			return llcMem{}, err
		}
		m.scale = 1
	}
	if option&2 == 0 {
		return llcMem{}, fmt.Errorf("register offset option %d", option)
	}
	v, info, err := l.xr(st, w>>16&31, option&1 == 1)
	if err != nil {
		return llcMem{}, err
	}
	if option == 6 { // sxtw
		v = l.signExtend(v, int(info.lz), 32)
	}
	m.index, m.indexed = v, true
	m.scale = 1
	if s == 1 {
		m.scale = uint8(size)
	}
	return m, nil
}

// step lifts the i-th instruction; done reports the end of the block
// with term.
func (l *llcArm) step(st *llcState, i int) (term Term, done bool, err error) {
	mi := &l.insts[i]
	w := mi.w
	l.pc = mi.pc
	next := llcLabel(i + 1)
	branch := func(t uint64, c llcCond) (Term, bool, error) {
		if !l.inside(t) || t == l.sym.addr {
			return Term{}, false, fmt.Errorf("conditional branch out of the function")
		}
		if c.cmp == CondNZ && c.a.Kind == Immediate {
			if c.a.Imm != 0 {
				return Term{Kind: TermBranch, Then: llcLabel(l.index[t])}, true, nil
			}
			return Term{Kind: TermBranch, Then: next}, true, nil
		}
		return Term{Kind: TermIf, Cmp: c.cmp, A: c.a, B: c.b, Then: llcLabel(l.index[t]), Else: next}, true, nil
	}
	switch {
	case w == 0xd503201f, w&0xfffff0ff == 0xd503305f: // nop, clrex
		return Term{}, false, nil
	case w&0xffe0001f == 0xd4200000: // brk
		return l.fault(), true, nil
	case w == 0xd5033bbf: // dmb ish
		l.emit(Inst{Op: OpFence})
		return Term{}, false, nil
	case w == 0xd4000001: // svc #0
		term, done, err := l.syscall(st)
		if err != nil || done {
			return term, done, err
		}
		return Term{Kind: TermBranch, Then: next}, true, nil
	case w&0xffffffe0 == 0xd53bd040: // mrs xt, tpidr_el0
		if l.data.arena == nil {
			return Term{}, false, fmt.Errorf("thread pointer in a module without threads")
		}
		if w&31 != llaZR {
			st.regs[w&31] = llcVal{kind: llcTP}
		}
		return Term{}, false, nil
	case w == 0xd65f03c0: // ret
		if err := l.returnState(st, 0); err != nil {
			return Term{}, false, err
		}
		r := llaResultLoc(l.fn.Result)
		v, _, err := l.value(st, r)
		if err != nil {
			return Term{}, false, fmt.Errorf("result: %w", err)
		}
		return Term{Kind: TermReturn, Value: v}, true, nil
	case w&0xfc000000 == 0x14000000: // b
		t, _ := mi.branchTarget()
		switch {
		case l.inside(t) && t != l.sym.addr:
			return Term{Kind: TermBranch, Then: llcLabel(l.index[t])}, true, nil
		case t == l.sym.addr:
			// A branch to the function's start runs it again (a self
			// tail call): the frame must be the entry's.
			if err := l.returnState(st, l.pops); err != nil {
				return Term{}, false, err
			}
			return Term{Kind: TermBranch, Then: llcLabel(0)}, true, nil
		}
		return l.call(st, t, true)
	case llaIsBL(w):
		t, _ := mi.branchTarget()
		return l.call(st, t, false)
	case w&0xfffffc1f == 0xd63f0000: // blr
		return l.callIndirect(st, w>>5&31, false)
	case w&0xfffffc1f == 0xd61f0000: // br
		return l.callIndirect(st, w>>5&31, true)
	case w&0xff000010 == 0x54000000: // b.cond
		t, _ := mi.branchTarget()
		c, err := l.cond(st, w&15)
		if err != nil {
			return Term{}, false, err
		}
		return branch(t, c)
	case w&0x7e000000 == 0x34000000: // cbz, cbnz
		t, _ := mi.branchTarget()
		v, _, err := l.xr(st, w&31, w>>31 == 1)
		if err != nil {
			return Term{}, false, err
		}
		c := llcCond{cmp: CondEq, a: v, b: immediate(0)}
		if v.Kind == Immediate {
			c = llcCond{cmp: CondNZ, a: immediate(b2u(v.Imm == 0))}
		}
		if w>>24&1 == 1 {
			c = l.negated(c)
		}
		return branch(t, c)
	case w&0x7e000000 == 0x36000000: // tbz, tbnz
		t, _ := mi.branchTarget()
		bit := w>>31<<5 | w>>19&31
		v, info, err := l.xr(st, w&31, true)
		if err != nil {
			return Term{}, false, err
		}
		var c llcCond
		switch {
		case v.Kind == Immediate:
			c = llcCond{cmp: CondNZ, a: immediate(v.Imm >> bit & 1)}
		case bit == 63:
			c = llcCond{cmp: CondLt, a: v, b: immediate(0)}
		case int(info.lz) >= 64-int(bit):
			c = llcCond{cmp: CondNZ, a: immediate(0)}
		default:
			c = llcCond{cmp: CondNe, a: l.op(OpAnd, v, immediate(1<<bit)), b: immediate(0)}
		}
		if w>>24&1 == 0 {
			c = l.negated(c)
		}
		return branch(t, c)
	case w&0xfffffc00 == 0xc85ffc00: // ldaxr
		return Term{}, false, l.exclusiveLoad(st, i)
	case w&0xffe0fc00 == 0xc800fc00: // stlxr: the pair's store, which succeeds
		if !l.stlxr[i] {
			return Term{}, false, fmt.Errorf("stlxr outside an exclusive pair")
		}
		l.set(st, int(w>>16&31), immediate(0), llcConst(0))
		return Term{}, false, nil
	case w&0xfffffc00 == 0xc8dffc00: // ldar xt: a seq_cst load
		base, index, err := l.atomicAddr(st, w>>5&31)
		if err != nil {
			return Term{}, false, err
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpAtomic, Dst: t, Target: atomicGet, Args: []Value{base, index}})
		l.xw(st, w&31, true, t, 0)
		return Term{}, false, nil
	case w&0xfffffc00 == 0xc89ffc00: // stlr xt: a seq_cst store
		return Term{}, false, l.lse(st, w, atomicSet, -1)
	case w&0xffe0fc00 == 0xf8e08000: // swpal xs, xt, [xn]
		return Term{}, false, l.lse(st, w, atomicSet, int(w&31))
	case w&0xffe0fc00 == 0xf8e00000: // ldaddal xs, xt, [xn]
		return Term{}, false, l.lse(st, w, atomicAdd, int(w&31))
	case w&0xffe0fc00 == 0xc8e0fc00: // casal xs, xt, [xn]
		return Term{}, false, l.lse(st, w, atomicCAS, int(w>>16&31))
	}
	if handled, err := l.loadStore(st, w); handled || err != nil {
		return Term{}, false, err
	}
	if handled, err := l.fpSIMD(st, w); handled || err != nil {
		return Term{}, false, err
	}
	return Term{}, false, l.data1(st, w)
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

// atomicAddr is the word an atomic access through base register rn
// reaches, as OpAtomic's base and word index.
func (l *llcArm) atomicAddr(st *llcState, rn uint32) (Value, Value, error) {
	m, err := l.mem(st, rn, 0)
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

// lse lifts a single-instruction seq_cst atomic of xn: stlr (old < 0: no
// result), swpal, ldaddal and casal, whose old value goes to location
// old.
func (l *llcArm) lse(st *llcState, w uint32, op string, old int) error {
	base, index, err := l.atomicAddr(st, w>>5&31)
	if err != nil {
		return err
	}
	rs, rt := w>>16&31, w&31
	var args []Value
	switch op {
	case atomicSet:
		src := rs
		if old < 0 {
			src = rt
		}
		v, _, err := l.xr(st, src, true)
		if err != nil {
			return err
		}
		args = []Value{base, index, v}
	case atomicAdd:
		v, _, err := l.xr(st, rs, true)
		if err != nil {
			return err
		}
		args = []Value{base, index, v}
	case atomicCAS:
		e, _, err := l.xr(st, rs, true)
		if err != nil {
			return err
		}
		n, _, err := l.xr(st, rt, true)
		if err != nil {
			return err
		}
		args = []Value{base, index, e, n}
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpAtomic, Dst: t, Target: op, Args: args})
	if old >= 0 {
		l.xw(st, uint32(old), true, t, 0)
	}
	return nil
}

// exclusiveLoad lifts the exclusive pair beginning with the ldaxr at i
// (llaRegion) as its OpAtomic: the registers the pair writes hold
// nothing before it (an earlier attempt's values are not the lifted
// path's), and the ldaxr's register the old value.
func (l *llcArm) exclusiveLoad(st *llcState, i int) error {
	r, ok := l.regions[i]
	if !ok {
		return fmt.Errorf("ldaxr outside an exclusive pair")
	}
	w := l.insts[i].w
	base, index, err := l.atomicAddr(st, w>>5&31)
	if err != nil {
		return err
	}
	operand := func(reg int, imm uint64) (Value, error) {
		if reg < 0 {
			return immediate(imm), nil
		}
		v, _, err := l.xr(st, uint32(reg), true)
		return v, err
	}
	args := []Value{base, index}
	switch r.op {
	case atomicSet:
		v, err := operand(r.src, 0)
		if err != nil {
			return err
		}
		args = append(args, v)
	case atomicAdd:
		v, err := operand(r.src, r.imm)
		if err != nil {
			return err
		}
		args = append(args, v)
	case atomicCAS:
		e, err := operand(r.exp, r.imm)
		if err != nil {
			return err
		}
		n, err := operand(r.src, 0)
		if err != nil {
			return err
		}
		args = append(args, e, n)
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpAtomic, Dst: t, Target: r.op, Args: args})
	for _, reg := range r.writes {
		st.regs[reg] = llcVal{}
	}
	st.flags = llcFlags{}
	l.xw(st, w&31, true, t, 0)
	return nil
}

// returnState checks the frame at a return, or at a tail jump to a
// callee freeing calleePops bytes of stack arguments: the stack pointer
// is where the callee's return leaves it where this function's would,
// and the callee-saved registers and the link register hold their
// entry values.
func (l *llcArm) returnState(st *llcState, calleePops int64) error {
	if st.sp+calleePops != l.pops {
		return fmt.Errorf("stack pointer %+d at return, freeing %d of %d bytes", st.sp, calleePops, l.pops)
	}
	for _, r := range llaCalleeSaved {
		if v := st.regs[r]; v.kind != llcEntry || int(v.reg) != r {
			return fmt.Errorf("callee-saved register x%d not restored", r)
		}
	}
	for v := 8; v < 16; v++ {
		if x := st.regs[llaV0+v]; x.kind != llcEntry || int(x.reg) != llaV0+v {
			return fmt.Errorf("callee-saved register d%d not restored", v)
		}
	}
	if v := st.regs[llaLR]; v.kind != llcEntry || v.reg != llaLR {
		return fmt.Errorf("link register not restored")
	}
	return nil
}

// clobber forgets what a call destroys: x0–x18 and the link register,
// the vector registers but lanes 0 of v8–v15, the flags and the stack
// below the stack pointer.
func (l *llcArm) clobber(st *llcState) {
	for r := 0; r <= 18; r++ {
		st.regs[r] = llcVal{}
	}
	st.regs[llaLR] = llcVal{}
	for v := range 32 {
		if v < 8 || v >= 16 {
			st.regs[llaV0+v] = llcVal{}
		}
		st.regs[llaLane1+v] = llcVal{}
	}
	st.flags = llcFlags{}
	for k := range st.slots {
		if k < st.sp {
			delete(st.slots, k)
		}
	}
}

// args reads the arguments of a call by sig: registers, then the stack
// words from the stack pointer up.
func (l *llcArm) args(st *llcState, sig Signature) ([]Value, error) {
	var out []Value
	for _, loc := range llaParams(sig) {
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

// call lifts a call of the function at t (tail: a branch to it, which
// returns to the caller). A MIR callee frees its stack arguments
// (llaPops), a runtime helper takes none.
func (l *llcArm) call(st *llcState, t uint64, tail bool) (Term, bool, error) {
	name := l.symbolAt(t)
	if !tail && st.sp%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	word := func(r int) (Value, error) {
		v, _, err := l.value(st, r)
		return v, err
	}
	if name == llvmExit {
		v, err := word(0)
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
	pops := int64(0)
	switch op, helper := llvmHelperOps[name]; {
	case spawned != "" || name == llvmJoin && l.data.arena != nil:
		task, err := word(0)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: OpJoin, Dst: regValue(0), Args: []Value{task}}
		if spawned != "" {
			inst = Inst{Op: OpSpawn, Target: spawned, Args: []Value{task}}
		} else if tail && l.fn.Result != ClassInt {
			return Term{}, false, fmt.Errorf("tail call of %s", name)
		}
	case helper:
		a, err := word(0)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: op, Dst: regValue(0), A: a}
		if op != OpAlloc {
			if inst.B, err = word(1); err != nil {
				return Term{}, false, err
			}
		}
	default:
		callee, ok := l.names[t]
		if !ok {
			return Term{}, false, fmt.Errorf("call of %#x (%s)", t, name)
		}
		sig, _ := l.m.Signature(callee)
		pops = l.llaPops(callee, sig)
		args, err := l.args(st, sig)
		if err != nil {
			return Term{}, false, err
		}
		inst = Inst{Op: OpCall, Dst: regValue(llaResultLoc(sig.Result)), Target: callee, Args: args}
		result = sig.Result
	}
	if tail {
		if err := l.returnState(st, pops); err != nil {
			return Term{}, false, err
		}
		if inst.Op == OpSpawn || result != l.fn.Result {
			return Term{}, false, fmt.Errorf("tail call with another result class")
		}
	}
	l.emit(inst)
	if !tail {
		st.sp += pops
	}
	l.clobber(st)
	if inst.Op != OpSpawn {
		st.regs[llaResultLoc(result)] = llcAny
	}
	if tail {
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(llaResultLoc(result))}, true, nil
	}
	return Term{}, false, nil
}

// callIndirect lifts a call (tail: a branch) through register rn: the
// MIR function's indirect calls must all have one signature, and their
// callee, a tailcc function, frees its stack arguments.
func (l *llcArm) callIndirect(st *llcState, rn uint32, tail bool) (Term, bool, error) {
	if l.indirect == "" || l.indirect == "\x00" {
		return Term{}, false, fmt.Errorf("indirect call without one MIR signature")
	}
	sig, err := parseSig(l.indirect)
	if err != nil {
		return Term{}, false, err
	}
	pops := l.llaPops("", sig)
	if tail {
		if err := l.returnState(st, pops); err != nil {
			return Term{}, false, err
		}
	} else if st.sp%16 != 0 {
		return Term{}, false, fmt.Errorf("call with the stack misaligned (%+d)", st.sp)
	}
	target, _, err := l.xr(st, rn, true)
	if err != nil {
		return Term{}, false, err
	}
	args, err := l.args(st, sig)
	if err != nil {
		return Term{}, false, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(llaResultLoc(sig.Result)), A: target, Target: l.indirect, Args: args})
	if !tail {
		st.sp += pops
	}
	l.clobber(st)
	st.regs[llaResultLoc(sig.Result)] = llcAny
	if tail {
		if sig.Result != l.fn.Result {
			return Term{}, false, fmt.Errorf("tail call with another result class")
		}
		l.tailJumped = true
		return Term{Kind: TermReturn, Value: regValue(llaResultLoc(sig.Result))}, true, nil
	}
	return Term{}, false, nil
}

// syscall lifts svc #0: exit_group ends the program; any other is the
// OpSys whose number and constant arguments the registers hold (x8,
// x0–x5); the kernel returns in x0 and keeps every other register.
func (l *llcArm) syscall(st *llcState) (Term, bool, error) {
	x8 := st.regs[8]
	if !x8.word() || !x8.known {
		return Term{}, false, fmt.Errorf("system call with an unknown number")
	}
	if x8.c == genericExitGroup {
		v, _, err := l.value(st, 0)
		if err != nil {
			return Term{}, false, fmt.Errorf("exit status: %w", err)
		}
		return Term{Kind: TermExit, Value: v}, true, nil
	}
	var found []Inst
	for kind, numbers := range linuxNumbers {
		if numbers[1] != x8.c {
			continue
		}
		call, err := linuxSyscall(kind, AArch64)
		if err != nil {
			return Term{}, false, err
		}
		args := map[int]Value{}
		ok := true
		for i, a := range call.args {
			v := st.regs[i]
			switch {
			case v.kind == llcAddr:
				if a.operand < 0 {
					ok = false
					break
				}
				if _, seen := args[a.operand]; seen {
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
				val := regValue(i)
				if v.known {
					val = immediate(v.c)
				}
				if prev, seen := args[a.operand]; seen && prev != val && (prev.Kind != VReg || val.Kind != VReg || !l.sameValue(prev.ID, i)) {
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
			found = append(found, Inst{Op: OpSys, Dst: regValue(0), Target: kind, Args: operands})
		}
	}
	if len(found) != 1 {
		return Term{}, false, fmt.Errorf("system call %d matches %d operations", x8.c, len(found))
	}
	l.emit(found[0])
	st.regs[0] = llcAny
	return Term{}, false, nil
}

// data1 lifts the integer data-processing instructions.
func (l *llcArm) data1(st *llcState, w uint32) error {
	sf := w>>31 == 1
	size := 32
	if sf {
		size = 64
	}
	rd, rn, rm := w&31, w>>5&31, w>>16&31
	switch {
	case w>>23&0x3f == 0x22: // add, adds, sub, subs (immediate)
		return l.addSubImm(st, w)
	case w>>23&0x3f == 0x25: // movn, movz, movk
		opc, hw := w>>29&3, w>>21&3
		if !sf && hw > 1 || opc == 1 {
			return fmt.Errorf("move wide %08x", w)
		}
		v := uint64(w>>5&0xffff) << (16 * hw)
		switch opc {
		case 0:
			v = ^v & mask(size)
		case 3:
			old := st.regs[rd]
			if rd == llaZR || !old.word() {
				return fmt.Errorf("movk into a register holding no lifted value")
			}
			keep := ^(uint64(0xffff) << (16 * hw))
			if old.known {
				l.xw(st, rd, sf, immediate(old.c&keep|v), 0)
				return nil
			}
			l.xw(st, rd, sf, l.op(OpOr, l.op(OpAnd, regValue(int(rd)), immediate(keep&mask(size))), immediate(v)), 0)
			return nil
		}
		l.xw(st, rd, sf, immediate(v), 0)
		return nil
	case w>>23&0x3f == 0x24: // and, orr, eor, ands (immediate)
		if !sf && w>>22&1 == 1 {
			return fmt.Errorf("logical immediate %08x", w)
		}
		imm, ok := armDecodeBitmask(w>>22&1, w>>16&63, w>>10&63)
		if !ok {
			return fmt.Errorf("logical immediate %08x", w)
		}
		imm &= mask(size)
		opc := w >> 29 & 3
		if rd == llaZR && opc != 3 {
			return fmt.Errorf("logical immediate into sp")
		}
		a, ia, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		return l.logical(st, opc, sf, rd, a, int(ia.lz), immediate(imm), bits.LeadingZeros64(imm))
	case w>>23&0x3f == 0x26: // sbfm, bfm, ubfm
		return l.bitfield(st, w)
	case w>>23&0x3f == 0x27 && w>>21&1 == 0: // extr
		if (w>>22&1 == 1) != sf || !sf && w>>15&1 == 1 {
			return fmt.Errorf("extr %08x", w)
		}
		lsb := uint64(w >> 10 & 63)
		hi, _, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		lo, ilo, err := l.xr(st, rm, sf)
		if err != nil {
			return err
		}
		if lsb == 0 {
			l.xw(st, rd, sf, lo, int(ilo.lz))
			return nil
		}
		down := l.op(OpSar, lo, immediate(lsb))
		if sf {
			down = l.lshr(lo, lsb)
		}
		r, lz := l.truncate(l.op(OpOr, down, l.op(OpShl, hi, immediate(uint64(size)-lsb))), 0, size)
		l.xw(st, rd, sf, r, lz)
		return nil
	case w>>24&0x1f == 0x0a: // and, bic, orr, orn, eor, eon, ands, bics (shifted register)
		opc, n := w>>29&3, w>>21&1
		if opc == 1 && n == 0 && rn == llaZR && w>>10&63 == 0 && sf {
			// mov xd, xm: a copy of what xm holds.
			if rm == llaZR {
				l.xw(st, rd, true, immediate(0), 64)
				return nil
			}
			if rd != llaZR {
				l.copyLoc(st, int(rd), int(rm))
			}
			return nil
		}
		a, ia, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		b, lb, err := l.operand2(st, w, sf)
		if err != nil {
			return err
		}
		if n == 1 {
			b, lb = l.op(OpXor, b, immediate(mask(size))), 0
			if size == 32 {
				lb = 32
			}
		}
		return l.logical(st, opc, sf, rd, a, int(ia.lz), b, lb)
	case w>>24&0x1f == 0x0b: // add, adds, sub, subs (shifted or extended register)
		a, ia, err := l.xr(st, rn, sf)
		var b Value
		var ib int
		if w>>21&1 == 1 {
			if rn == llaZR {
				return fmt.Errorf("extended register from sp")
			}
			if w>>29&1 == 0 && rd == llaZR {
				return fmt.Errorf("extended register into sp")
			}
			if err != nil {
				return err
			}
			b, err = l.extended(st, w, sf)
		} else {
			if err != nil {
				return err
			}
			b, ib, err = l.operand2(st, w, sf)
		}
		if err != nil {
			return err
		}
		ibv := llcWord(ib)
		if b.Kind == Immediate {
			ibv = llcConst(b.Imm)
		}
		return l.addSub(st, w, sf, rd, a, ia, b, ibv)
	case w&0x1fe00000 == 0x1a400000: // ccmn, ccmp
		return l.condCompare(st, w)
	case w&0x1fe00800 == 0x1a800000 && w>>29&1 == 0: // csel, csinc, csinv, csneg
		c, err := l.cond(st, w>>12&15)
		if err != nil {
			return err
		}
		a, ia, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		b, ib, err := l.xr(st, rm, sf)
		if err != nil {
			return err
		}
		lz := int(min(ia.lz, ib.lz))
		switch kind := w>>30&1<<1 | w>>10&1; {
		case kind != 0 && b.Kind == Immediate: // of a constant: a constant
			v := map[uint32]uint64{1: b.Imm + 1, 2: ^b.Imm, 3: -b.Imm}[kind] & mask(size)
			b, lz = immediate(v), min(int(ia.lz), bits.LeadingZeros64(v))
		case kind == 1: // csinc
			b, lz = l.op(OpAdd, b, immediate(1)), 0
		case kind == 2: // csinv
			b, lz = l.op(OpXor, b, immediate(mask(size))), 0
		case kind == 3: // csneg
			b, lz = l.op(OpSub, immediate(0), b), 0
		}
		b, _ = l.truncate(b, 0, size)
		if size == 32 {
			lz = max(lz, 32)
		}
		if c.cmp == CondNZ && c.a.Kind == Immediate {
			if c.a.Imm != 0 {
				l.xw(st, rd, sf, a, int(ia.lz))
			} else {
				l.xw(st, rd, sf, b, lz)
			}
			return nil
		}
		t := l.newTemp()
		if c.cmp == CondNZ {
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondNe, A: c.a, B: immediate(0), C: a, D: b})
		} else {
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: c.cmp, A: c.a, B: c.b, C: a, D: b})
		}
		l.xw(st, rd, sf, t, lz)
		return nil
	case w>>24&0x1f == 0x1b: // madd, msub, smaddl, umaddl, smulh, umulh
		return l.multiply(st, w)
	case w&0x7fe00000 == 0x1ac00000: // udiv, sdiv, lslv, lsrv, asrv, rorv
		return l.variableShift(st, w)
	case w&0x7fffc000 == 0x5ac00000 && w>>10&15 < 6: // rbit, rev16, rev, clz, cls
		return l.oneSource(st, w)
	case w&0xfffffc00 == 0xdac01800, w&0xfffffc00 == 0xdac01c00, w&0xfffffc00 == 0xdac02000: // ctz, cnt, abs (CSSC)
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return err
		}
		switch w & 0xfffffc00 {
		case 0xdac01800:
			l.xw(st, rd, true, l.op(OpCtz, a, Value{}), 57)
		case 0xdac01c00:
			l.xw(st, rd, true, l.op(OpPopcnt, a, Value{}), 57)
		default:
			t := l.newTemp()
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondLt, A: a, B: immediate(0), C: l.op(OpSub, immediate(0), a), D: a})
			l.xw(st, rd, true, t, 0)
		}
		return nil
	case w&0x1f000000 == 0x10000000: // adr, adrp: an address of the object (adrp: its page)
		imm := int64(int32((w>>5&0x7ffff)<<2|w>>29&3)<<11) >> 11
		if rd == llaZR {
			return nil
		}
		a := l.pc + uint64(imm)
		if w>>31 == 1 {
			a = l.pc&^0xfff + uint64(imm<<12)
		}
		st.regs[rd] = llcVal{kind: llcAddr, c: a, reg: int8(w >> 31)}
		return nil
	}
	return fmt.Errorf("unsupported instruction")
}

// addSubImm lifts add, adds, sub and subs with an immediate, of the
// stack pointer and of addresses the lift tracks too.
func (l *llcArm) addSubImm(st *llcState, w uint32) error {
	sf, sub, s := w>>31 == 1, w>>30&1 == 1, w>>29&1 == 1
	rd, rn := w&31, w>>5&31
	imm := uint64(w >> 10 & 0xfff)
	if w>>22&1 == 1 {
		imm <<= 12
	}
	delta := int64(imm)
	if sub {
		delta = -delta
	}
	src := llcVal{kind: llcSP, off: st.sp}
	if rn != llaZR {
		src = st.regs[rn]
	}
	if !s && (src.kind == llcSP || src.kind == llcAddr) {
		if !sf {
			return fmt.Errorf("truncated address")
		}
		if rd == llaZR {
			if src.kind != llcSP {
				return fmt.Errorf("stack pointer set to no stack address")
			}
			return l.moveSP(st, src.off+delta)
		}
		out := src
		switch {
		case src.kind == llcSP:
			out.off += delta
		case src.reg == 1:
			// adrp's page and the :lo12: offset: the address.
			out.c, out.reg = src.c+uint64(delta), 0
		default:
			// An address computed from another: a lifted value, which
			// a loop may carry.
			a, err := l.address(src.c + uint64(delta))
			if err != nil {
				return err
			}
			l.xw(st, rd, true, a, 0)
			return nil
		}
		st.regs[rd] = out
		return nil
	}
	if rn == llaZR {
		return fmt.Errorf("arithmetic on the stack pointer")
	}
	if !s && rd == llaZR {
		return fmt.Errorf("stack pointer set to no stack address")
	}
	a, ia, err := l.xr(st, rn, sf)
	if err != nil {
		return err
	}
	return l.addSub(st, w, sf, rd, a, ia, immediate(imm), llcConst(imm))
}

// addSub lifts rd = a ± b (w's op and S bits), setting the flags for
// adds and subs.
func (l *llcArm) addSub(st *llcState, w uint32, sf bool, rd uint32, a Value, ia llcVal, b Value, ib llcVal) error {
	size := 32
	if sf {
		size = 64
	}
	sub, s := w>>30&1 == 1, w>>29&1 == 1
	var r Value
	lz := 0
	if sub {
		if s {
			l.setFlags(st, flagsSub, size, a, b, ia, ib)
		}
		r = l.op(OpSub, a, b)
		if b.Kind == Immediate && b.Imm == 0 {
			r, lz = a, int(ia.lz)
		}
	} else {
		if s {
			l.setFlags(st, flagsAdd, size, a, b, ia, ib)
		}
		r = l.op(OpAdd, a, b)
		lz = max(0, int(min(ia.lz, ib.lz))-1)
		if b.Kind == Immediate && b.Imm == 0 {
			r, lz = a, int(ia.lz)
		}
	}
	r, lz = l.truncate(r, lz, size)
	l.xw(st, rd, sf, r, lz)
	return nil
}

// logical lifts and (opc 0), orr (1), eor (2) and ands (3) of a and b.
func (l *llcArm) logical(st *llcState, opc uint32, sf bool, rd uint32, a Value, la int, b Value, lb int) error {
	size := 32
	if sf {
		size = 64
	}
	var r Value
	lz := 0
	switch opc {
	case 0, 3:
		r, lz = l.op(OpAnd, a, b), max(la, lb)
	case 1:
		r, lz = l.op(OpOr, a, b), min(la, lb)
		if a.Kind == Immediate && a.Imm == 0 {
			r, lz = b, lb
		}
	case 2:
		r, lz = l.op(OpXor, a, b), min(la, lb)
	}
	r, lz = l.truncate(r, lz, size)
	if opc == 3 {
		l.setFlags(st, flagsLogic, size, r, immediate(0), llcWord(lz), llcConst(0))
	}
	if r.Kind == Immediate {
		lz = bits.LeadingZeros64(r.Imm)
	}
	l.xw(st, rd, sf, r, lz)
	return nil
}

// condCompare lifts ccmp and ccmn (register or immediate): the flags of
// the comparison when cond holds, else nzcv.
func (l *llcArm) condCompare(st *llcState, w uint32) error {
	sf := w>>31 == 1
	size := 32
	if sf {
		size = 64
	}
	if w>>10&1 == 1 || w>>4&1 == 1 {
		return fmt.Errorf("conditional compare %08x", w)
	}
	c, err := l.cond(st, w>>12&15)
	if err != nil {
		return err
	}
	pass := l.boolean(c)
	a, ia, err := l.xr(st, w>>5&31, sf)
	if err != nil {
		return err
	}
	var b Value
	var ib llcVal
	if w>>11&1 == 1 {
		b, ib = immediate(uint64(w>>16&31)), llcConst(uint64(w>>16&31))
	} else if b, ib, err = l.xr(st, w>>16&31, sf); err != nil {
		return err
	}
	l.emit(Inst{Op: OpMov, Dst: regValue(llaPass), A: pass})
	kind := flagsAdd
	if w>>30&1 == 1 {
		kind = flagsSub
	}
	l.setFlags(st, kind, size, a, b, ia, ib)
	st.flags.ccmp, st.flags.nzcv = true, uint8(w&15)
	return nil
}

// bitfield lifts sbfm, bfm and ubfm (the shifts by a constant, the
// extensions, ubfx, sbfx, bfi and bfxil).
func (l *llcArm) bitfield(st *llcState, w uint32) error {
	sf := w>>31 == 1
	size := 32
	if sf {
		size = 64
	}
	if (w>>22&1 == 1) != sf {
		return fmt.Errorf("bitfield %08x", w)
	}
	opc, immr, imms := w>>29&3, int(w>>16&63), int(w>>10&63)
	if opc == 3 || immr >= size || imms >= size {
		return fmt.Errorf("bitfield %08x", w)
	}
	rd, rn := w&31, w>>5&31
	x, ix, err := l.xr(st, rn, sf)
	if err != nil {
		return err
	}
	lx := int(ix.lz)
	field := func(v Value, from, width int, lz int) (Value, int) { // bits [from, from+width) of v, at 0
		if from > 0 {
			if lz > 0 || size < 64 {
				v, lz = l.op(OpSar, v, immediate(uint64(from))), lz+from
			} else {
				v, lz = l.lshr(v, uint64(from)), from
			}
		}
		return l.truncate(v, lz, width)
	}
	var r Value
	lz := 0
	switch opc {
	case 2: // ubfm
		if imms >= immr { // ubfx (lsr)
			r, lz = field(x, immr, imms-immr+1, lx)
		} else { // ubfiz (lsl)
			low, llow := l.truncate(x, lx, imms+1)
			r, lz = l.truncate(l.op(OpShl, low, immediate(uint64(size-immr))), max(0, llow-(size-immr)), size)
		}
	case 0: // sbfm
		width, at := imms-immr+1, 0
		v := x
		if imms < immr {
			width, at = imms+1, size-immr
		} else if immr > 0 {
			v = l.op(OpShl, x, immediate(uint64(63-imms)))
			v = l.op(OpSar, v, immediate(uint64(64-width)))
			width = 64
		}
		if width < 64 {
			v = l.signExtend(v, lx, width)
		}
		if at > 0 {
			v = l.op(OpShl, v, immediate(uint64(at)))
		}
		r, lz = l.truncate(v, 0, size)
	case 1: // bfm: bits of rd outside the field kept
		old, iold, err := l.xr(st, rd, sf)
		if err != nil {
			return err
		}
		var f Value
		var keep uint64
		if imms >= immr { // bfxil
			width := imms - immr + 1
			f, _ = field(x, immr, width, lx)
			keep = ^mask(width)
		} else { // bfi
			width, at := imms+1, size-immr
			low, _ := l.truncate(x, lx, width)
			f = l.op(OpShl, low, immediate(uint64(at)))
			keep = ^(mask(width) << uint(at))
		}
		r = l.op(OpOr, l.op(OpAnd, old, immediate(keep&mask(size))), f)
		lz = 0
		if size == 32 {
			lz = 32
		}
		_ = iold
	}
	l.xw(st, rd, sf, r, lz)
	return nil
}

// multiply lifts madd, msub (mul and mneg), smaddl, umaddl, smulh and
// umulh.
func (l *llcArm) multiply(st *llcState, w uint32) error {
	sf := w>>31 == 1
	op31, o0 := w>>21&7, w>>15&1
	rd, rn, rm, ra := w&31, w>>5&31, w>>16&31, w>>10&31
	switch {
	case op31 == 0:
		a, _, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		b, _, err := l.xr(st, rm, sf)
		if err != nil {
			return err
		}
		c, _, err := l.xr(st, ra, sf)
		if err != nil {
			return err
		}
		p := l.op(OpMul, a, b)
		switch {
		case o0 == 1:
			p = l.op(OpSub, c, p)
		case ra != llaZR:
			p = l.op(OpAdd, c, p)
		}
		l.xw(st, rd, sf, p, 0)
		return nil
	case sf && (op31 == 1 || op31 == 5) && o0 == 0: // smaddl, umaddl
		a, ia, err := l.xr(st, rn, false)
		if err != nil {
			return err
		}
		b, ib, err := l.xr(st, rm, false)
		if err != nil {
			return err
		}
		if op31 == 1 {
			a, b = l.signExtend(a, int(ia.lz), 32), l.signExtend(b, int(ib.lz), 32)
		}
		c, _, err := l.xr(st, ra, true)
		if err != nil {
			return err
		}
		p := l.op(OpMul, a, b)
		if ra != llaZR {
			p = l.op(OpAdd, c, p)
		}
		l.xw(st, rd, true, p, 0)
		return nil
	case sf && (op31 == 2 || op31 == 6) && o0 == 0 && ra == llaZR: // smulh, umulh
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return err
		}
		b, _, err := l.xr(st, rm, true)
		if err != nil {
			return err
		}
		op := OpMulHi
		if op31 == 6 {
			op = OpUMulHi
		}
		l.xw(st, rd, true, l.op(op, a, b), 0)
		return nil
	}
	return fmt.Errorf("multiply %08x", w)
}

// variableShift lifts lslv, lsrv, asrv and rorv: the shift count is the
// second operand modulo the size. udiv and sdiv do not lift: their
// results at a zero divisor (0) and sdiv's at −2⁶³ / −1 are no MIR
// division's.
func (l *llcArm) variableShift(st *llcState, w uint32) error {
	sf := w>>31 == 1
	size := 32
	if sf {
		size = 64
	}
	opcode := w >> 10 & 63
	if opcode < 8 || opcode > 11 {
		return fmt.Errorf("division")
	}
	a, ia, err := l.xr(st, w>>5&31, sf)
	if err != nil {
		return err
	}
	c, ic, err := l.xr(st, w>>16&31, sf)
	if err != nil {
		return err
	}
	n := l.op(OpAnd, c, immediate(uint64(size-1)))
	known := ic.known
	if known {
		n = immediate(ic.c & uint64(size-1))
	}
	var r Value
	lz := 0
	switch opcode {
	case 8:
		r = l.op(OpShl, a, n)
	case 9:
		switch {
		case size == 32 || ia.lz > 0:
			r, lz = l.op(OpSar, a, n), int(ia.lz)
		case known && n.Imm == 0:
			r = a
		case known:
			r, lz = l.lshr(a, n.Imm), int(n.Imm)
		default:
			high := l.op(OpXor, l.op(OpShl, immediate(^uint64(0)), l.op(OpSub, immediate(64), n)), immediate(^uint64(0)))
			shifted := l.op(OpAnd, l.op(OpSar, a, n), high)
			t := l.newTemp()
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondEq, A: n, B: immediate(0), C: a, D: shifted})
			r = t
		}
	case 10:
		r = l.op(OpSar, l.signExtend(a, int(ia.lz), size), n)
	default:
		return fmt.Errorf("rotate by a register")
	}
	r, lz = l.truncate(r, lz, size)
	l.xw(st, w&31, sf, r, lz)
	return nil
}

// oneSource lifts clz and rbit: a bit-reversed register (llcRev) is
// read by clz alone, whose count of it is ctz of the value (llc's
// cttz).
func (l *llcArm) oneSource(st *llcState, w uint32) error {
	sf := w>>31 == 1
	rd, rn := w&31, w>>5&31
	switch w >> 10 & 63 {
	case 0: // rbit
		if !sf || rn == llaZR {
			return fmt.Errorf("32-bit rbit")
		}
		v, _, err := l.xr(st, rn, true)
		if err != nil {
			return err
		}
		if rd != llaZR {
			l.set(st, int(rd), v, llcAny)
			st.regs[rd] = llcVal{kind: llcRev}
		}
		return nil
	case 4: // clz
		if rn != llaZR && st.regs[rn].kind == llcRev {
			if !sf {
				return fmt.Errorf("32-bit clz of a bit reversal")
			}
			l.xw(st, rd, true, l.op(OpCtz, regValue(int(rn)), Value{}), 57)
			return nil
		}
		v, _, err := l.xr(st, rn, sf)
		if err != nil {
			return err
		}
		r := l.op(OpClz, v, Value{})
		if !sf {
			r = l.op(OpSub, r, immediate(32))
		}
		l.xw(st, rd, sf, r, 57)
		return nil
	}
	return fmt.Errorf("unsupported instruction")
}

// copyLoc copies location src into dst: the VReg of a value (a lifted
// one, or one the kind of whose location says what it is, llcRev and
// llcCnt) with it, what the lift only tracks as it is.
func (l *llcArm) copyLoc(st *llcState, dst, src int) {
	v := st.regs[src]
	switch v.kind {
	case llcDef, llcRev, llcCnt:
		if v.known {
			l.set(st, dst, immediate(v.c), v)
			return
		}
		if dst != src {
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: regValue(src)})
		}
	}
	st.regs[dst] = v
}

// lane is the location of lane j (0 or 1) of vector register v.
func lane(v uint32, j int) int {
	if j == 0 {
		return llaV0 + int(v)
	}
	return llaLane1 + int(v)
}

// llaExpandImm8 is the binary64 of an fmov immediate (the Arm ARM's
// VFPExpandImm).
func llaExpandImm8(imm8 uint32) uint64 {
	b6 := uint64(imm8 >> 6 & 1)
	exp := (b6^1)<<10 | b6*0xff<<2 | uint64(imm8>>4&3)
	return uint64(imm8>>7)<<63 | exp<<52 | uint64(imm8&15)<<48
}

// llaByteMask expands each bit of imm8 into a byte of ones (movi's
// 64-bit immediate).
func llaByteMask(imm8 uint32) uint64 {
	var v uint64
	for i := range 8 {
		if imm8>>i&1 == 1 {
			v |= 0xff << (8 * i)
		}
	}
	return v
}

// fpSIMD lifts the binary64 and vector instructions: a vector register
// is its two 64-bit lanes, and an instruction computes each lane of its
// destination with the scalar MIR operations of that lane; a scalar
// result (Dn) zeroes lane 1.
func (l *llcArm) fpSIMD(st *llcState, w uint32) (bool, error) {
	rd, rn, rm := w&31, w>>5&31, w>>16&31
	get := func(v uint32, j int) (Value, llcVal, error) { return l.value(st, lane(v, j)) }
	put := func(v uint32, j int, x Value) {
		info := llcAny
		if x.Kind == Immediate {
			info = llcConst(x.Imm)
		}
		l.set(st, lane(v, j), x, info)
	}
	scalar := func(x Value) {
		put(rd, 0, x)
		put(rd, 1, immediate(0))
	}
	unary := func(op Opcode, a Value) Value {
		t := l.newTemp()
		l.emit(Inst{Op: op, Dst: t, A: a})
		return t
	}
	// lanewise computes lanes (1 or 2) of rd from rn and rm; lane 1 is
	// zeroed when only lane 0 is computed.
	lanewise := func(lanes int, f func(a, b Value) Value, binary bool) error {
		var out [2]Value
		for j := range lanes {
			a, _, err := get(rn, j)
			if err != nil {
				return err
			}
			var b Value
			if binary {
				if b, _, err = get(rm, j); err != nil {
					return err
				}
			}
			out[j] = f(a, b)
		}
		for j := range lanes {
			put(rd, j, out[j])
		}
		if lanes == 1 {
			put(rd, 1, immediate(0))
		}
		return nil
	}
	op := func(o Opcode) func(a, b Value) Value { return func(a, b Value) Value { return l.op(o, a, b) } }
	q := 1 + int(w>>30&1) // the lanes of a vector instruction's Q bit
	switch {
	case w&0xfffffc00 == 0x9e660000: // fmov xd, dn
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		l.xw(st, rd, true, a, 0)
	case w&0xfffffc00 == 0x9eae0000: // fmov xd, vn.d[1]
		a, _, err := get(rn, 1)
		if err != nil {
			return true, err
		}
		l.xw(st, rd, true, a, 0)
	case w&0xfffffc00 == 0x9e670000: // fmov dd, xn
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return true, err
		}
		scalar(a)
	case w&0xfffffc00 == 0x9eaf0000: // fmov vd.d[1], xn
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return true, err
		}
		put(rd, 1, a)
	case w&0xfffffc00 == 0x1e604000: // fmov dd, dn
		if v := st.regs[lane(rn, 0)]; v.kind == llcEntry || v.kind == llcUndef {
			st.regs[lane(rd, 0)] = v
			put(rd, 1, immediate(0))
			return true, nil
		}
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		scalar(a)
	case w&0xffe01fe0 == 0x1e601000: // fmov dd, #imm
		scalar(immediate(llaExpandImm8(w >> 13 & 0xff)))
	case w&0xffe0fc00 == 0x1e602800, w&0xffe0fc00 == 0x1e603800, w&0xffe0fc00 == 0x1e600800, w&0xffe0fc00 == 0x1e601800:
		// fadd, fsub, fmul, fdiv (double)
		o := map[uint32]Opcode{0x2800: OpFAdd, 0x3800: OpFSub, 0x0800: OpFMul, 0x1800: OpFDiv}[w&0xfc00]
		return true, lanewise(1, op(o), true)
	case w&0xfffffc00 == 0x1e61c000: // fsqrt dd, dn
		return true, lanewise(1, func(a, _ Value) Value { return unary(OpFSqrt, a) }, false)
	case w&0xfffffc00 == 0x1e614000: // fneg dd, dn: the sign flipped
		return true, lanewise(1, func(a, _ Value) Value { return l.op(OpXor, a, immediate(1<<63)) }, false)
	case w&0xfffffc00 == 0x1e60c000: // fabs dd, dn: the sign cleared
		return true, lanewise(1, func(a, _ Value) Value { return l.op(OpAnd, a, immediate(1<<63-1)) }, false)
	case w&0xffe0fc07 == 0x1e602000: // fcmp, fcmpe dn, dm or #0.0
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		b, ib := immediate(0), llcConst(0)
		if w&8 == 0 {
			if b, ib, err = get(rm, 0); err != nil {
				return true, err
			}
		} else if rm != 0 {
			return true, fmt.Errorf("fcmp %08x", w)
		}
		l.setFlags(st, flagsUcomi, 64, a, b, llcAny, ib)
	case w&0xffe00c00 == 0x1e600c00: // fcsel dd, dn, dm, cond
		c, err := l.cond(st, w>>12&15)
		if err != nil {
			return true, err
		}
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		b, _, err := get(rm, 0)
		if err != nil {
			return true, err
		}
		t := l.newTemp()
		if c.cmp == CondNZ {
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: CondNe, A: c.a, B: immediate(0), C: a, D: b})
		} else {
			l.emit(Inst{Op: OpSelect, Dst: t, Cmp: c.cmp, A: c.a, B: c.b, C: a, D: b})
		}
		scalar(t)
	case w&0xfffffc00 == 0x9e780000: // fcvtzs xd, dn: truncates, saturates, NaN to 0
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		l.xw(st, rd, true, unary(OpFloatToInt, a), 0)
	case w&0xfffffc00 == 0x9e620000: // scvtf dd, xn
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return true, err
		}
		scalar(unary(OpIntToFloat, a))
	case w&0xfffffc00 == 0x4e080c00: // dup vd.2d, xn
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return true, err
		}
		put(rd, 0, a)
		put(rd, 1, a)
	case w&0xffeffc00 == 0x4e080400, w&0xffeffc00 == 0x5e080400: // dup vd.2d, vn.d[i]; mov dd, vn.d[i]
		a, _, err := get(rn, int(w>>20&1))
		if err != nil {
			return true, err
		}
		if w>>28&1 == 1 {
			scalar(a)
			return true, nil
		}
		put(rd, 0, a)
		put(rd, 1, a)
	case w&0xffeffc00 == 0x4e081c00: // mov vd.d[i], xn
		a, _, err := l.xr(st, rn, true)
		if err != nil {
			return true, err
		}
		put(rd, int(w>>20&1), a)
	case w&0xffeffc00 == 0x4e083c00: // mov xd, vn.d[i]
		a, _, err := get(rn, int(w>>20&1))
		if err != nil {
			return true, err
		}
		l.xw(st, rd, true, a, 0)
	case w&0xffe08400 == 0x6e000400 && w>>16&15 == 8: // mov vd.d[i], vn.d[j]
		if w>>11&7 != 0 {
			return true, fmt.Errorf("element move %08x", w)
		}
		a, _, err := get(rn, int(w>>14&1))
		if err != nil {
			return true, err
		}
		put(rd, int(w>>20&1), a)
	case w&0xbff8fc00 == 0x2f00e400: // movi dd or vd.2d, #imm
		v := immediate(llaByteMask(w>>11&0xe0 | w>>5&0x1f))
		put(rd, 0, v)
		if q == 2 {
			put(rd, 1, v)
		} else {
			put(rd, 1, immediate(0))
		}
	case w&0xffe0fc00 == 0x4ea01c00 && rn == rm: // mov vd.16b, vn.16b
		for j := range 2 {
			l.copyLoc(st, lane(rd, j), lane(rn, j))
		}
	case w&0xbfe0fc00 == 0x0e201c00, w&0xbfe0fc00 == 0x0e601c00, w&0xbfe0fc00 == 0x0ea01c00,
		w&0xbfe0fc00 == 0x0ee01c00, w&0xbfe0fc00 == 0x2e201c00:
		// and, bic, orr, orn, eor (8b, 16b): lane by lane
		var f func(a, b Value) Value
		switch w & 0xbfe0fc00 {
		case 0x0e201c00:
			f = op(OpAnd)
		case 0x0e601c00:
			f = func(a, b Value) Value { return l.op(OpAnd, a, l.op(OpXor, b, immediate(^uint64(0)))) }
		case 0x0ea01c00:
			f = op(OpOr)
		case 0x0ee01c00:
			f = func(a, b Value) Value { return l.op(OpOr, a, l.op(OpXor, b, immediate(^uint64(0)))) }
		default:
			if rn == rm { // eor v, v, v: zero
				for j := range 2 {
					put(rd, j, immediate(0))
				}
				return true, nil
			}
			f = op(OpXor)
		}
		return true, lanewise(q, f, true)
	case w&0xffe0fc00 == 0x4ee08400: // add vd.2d
		return true, lanewise(2, op(OpAdd), true)
	case w&0xffe0fc00 == 0x6ee08400: // sub vd.2d
		return true, lanewise(2, op(OpSub), true)
	case w&0xffe0fc00 == 0x4e60d400, w&0xffe0fc00 == 0x4ee0d400, w&0xffe0fc00 == 0x6e60dc00, w&0xffe0fc00 == 0x6e60fc00:
		// fadd, fsub, fmul, fdiv vd.2d
		o := map[uint32]Opcode{0x4e60d400: OpFAdd, 0x4ee0d400: OpFSub, 0x6e60dc00: OpFMul, 0x6e60fc00: OpFDiv}[w&0xffe0fc00]
		return true, lanewise(2, op(o), true)
	case w&0xfffffc00 == 0x6ee1f800: // fsqrt vd.2d
		return true, lanewise(2, func(a, _ Value) Value { return unary(OpFSqrt, a) }, false)
	case w&0xfffffc00 == 0x6ee0f800: // fneg vd.2d
		return true, lanewise(2, func(a, _ Value) Value { return l.op(OpXor, a, immediate(1<<63)) }, false)
	case w&0xfffffc00 == 0x4ee0f800: // fabs vd.2d
		return true, lanewise(2, func(a, _ Value) Value { return l.op(OpAnd, a, immediate(1<<63-1)) }, false)
	case w&0xfffffc00 == 0x6ee0b800: // neg vd.2d
		return true, lanewise(2, func(a, _ Value) Value { return l.op(OpSub, immediate(0), a) }, false)
	case w&0xffc0fc00 == 0x4f405400: // shl vd.2d, #s
		s := uint64(w >> 16 & 63)
		return true, lanewise(2, func(a, _ Value) Value { return l.op(OpShl, a, immediate(s)) }, false)
	case w&0xffc0fc00 == 0x6f400400, w&0xffc0fc00 == 0x4f400400: // ushr, sshr vd.2d, #s
		s := uint64(128 - w>>16&127)
		logical := w>>29&1 == 1
		return true, lanewise(2, func(a, _ Value) Value {
			switch {
			case !logical:
				return l.op(OpSar, a, immediate(min(s, 63)))
			case s == 64:
				return immediate(0)
			}
			return l.lshr(a, s)
		}, false)
	case w&0xfffffc00 == 0x5ef1b800: // addp dd, vn.2d
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		b, _, err := get(rn, 1)
		if err != nil {
			return true, err
		}
		scalar(l.op(OpAdd, a, b))
	case w&0xfffffc00 == 0x7e70d800: // faddp dd, vn.2d
		a, _, err := get(rn, 0)
		if err != nil {
			return true, err
		}
		b, _, err := get(rn, 1)
		if err != nil {
			return true, err
		}
		scalar(l.op(OpFAdd, a, b))
	case w&0xfffffc00 == 0x0e205800: // cnt vd.8b, vn.8b: per-byte counts of lane 0
		if _, _, err := get(rn, 0); err != nil {
			return true, err
		}
		l.copyLoc(st, lane(rd, 0), lane(rn, 0))
		st.regs[lane(rd, 0)] = llcVal{kind: llcCnt}
		put(rd, 1, immediate(0))
	case w&0xfffffc00 == 0x0e31b800, w&0xfffffc00 == 0x2e303800: // addv bd, uaddlv hd (vn.8b)
		if st.regs[lane(rn, 0)].kind != llcCnt {
			return true, fmt.Errorf("byte sum of no bit counts")
		}
		scalar(unary(OpPopcnt, regValue(lane(rn, 0))))
	default:
		if w>>25&7 == 7 { // the SIMD and floating-point group
			return true, fmt.Errorf("unsupported instruction")
		}
		return false, nil
	}
	return true, nil
}
