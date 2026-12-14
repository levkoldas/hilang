package backend

import "golang.org/x/arch/x86/x86asm"

// Runtime sequences of x86-64 code (encode.go) that implement one MIR
// operation with internal control flow and system calls: the arena
// reservation of an allocating entry (mapArena), allocation (alloc) and
// the AVX2 fill and copy loops of OpVector (vectorAVX2).
// Like the builtins of a verified compiler, they are axiomatized: the lifter recognizes each exact
// sequence (every opcode, register and constant checked) and lifts it as
// its MIR operation, so a deviating sequence is not lifted and the
// function keeps the level-1 check. The arena reservation has no MIR
// operation; its writes leave every register it touches unknown.

// builtinInst is a recognized runtime sequence lifted as insts.
type builtinInst struct {
	insts []Inst
}

// x86Match is a matcher over decoded instructions.
type x86Match struct {
	insts []machineInst
	at    int
	ok    bool
}

// op matches the next instruction's opcode and register/immediate
// arguments (nil skips an argument). No instruction is returned once the
// match has failed or the input is exhausted.
func (m *x86Match) op(op x86asm.Op, args ...x86asm.Arg) *x86asm.Inst {
	if !m.ok || m.at >= len(m.insts) || m.insts[m.at].bmi != nil {
		m.ok = false
		return nil
	}
	in := &m.insts[m.at].x86
	m.at++
	if in.Op != op {
		m.ok = false
		return nil
	}
	for i, a := range args {
		if a != nil && in.Args[i] != a {
			m.ok = false
			return nil
		}
	}
	return in
}

// target is the byte offset of instruction i of the match.
func (m *x86Match) offset(i int) int {
	if i >= len(m.insts) {
		m.ok = false
		return -1
	}
	return m.insts[i].at
}

// halt matches an exit the encoder makes with status code: a call of
// hi%flush when the module buffers its output (part of the exit, like the
// IR's trap blocks), mov edi, code, then exit_group or freestanding
// code's jump to hi_halt.
func (m *x86Match) halt(fm FuncMap, starts map[int]*FuncMap, code int64) {
	if m.ok && m.at < len(m.insts) && m.insts[m.at].call {
		if f := starts[m.insts[m.at].target]; f != nil && f.Name == rtFlush {
			m.at++
		}
	}
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(code))
	if m.ok && m.at < len(m.insts) && isHalt(fm, &m.insts[m.at]) {
		m.at++
		return
	}
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
}

// jump matches a branch with opcode op to the instruction at index to.
func (m *x86Match) jump(op x86asm.Op, to int) {
	mi := m.at
	m.op(op)
	if !m.ok || !m.insts[mi].hasTo || m.insts[mi].target != m.offset(to) {
		m.ok = false
	}
}

// collapseBuiltins replaces each runtime sequence in insts[from:] by one
// pseudo-instruction in place. The structural check has already used
// the original instructions, including those inside the builtin.
func (l *x86Lifter) collapseBuiltins(insts []machineInst, from int) []machineInst {
	to := from
	for i := from; i < len(insts); to++ {
		n, lifted := l.matchStackGuard(insts, i)
		if n == 0 {
			n, lifted = l.matchArena(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchAlloc(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchVector(insts, i)
		}
		if n == 0 {
			if to != i {
				insts[to] = insts[i]
			}
			i++
			continue
		}
		last := &insts[i+n-1]
		insts[to] = machineInst{at: insts[i].at, size: last.at + last.size - insts[i].at,
			builtin: &builtinInst{insts: lifted}}
		i += n
	}
	return insts[:to]
}

// matchArena recognizes mapArena at the entry: mmap of the arena with
// halving retries, exit 71 on failure, base in r15 and end in r14.
func (l *x86Lifter) matchArena(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Entry || !l.fm.Heap {
		return 0, nil
	}
	m := &x86Match{insts: insts, at: i, ok: true}
	m.op(x86asm.MOV, x86asm.RSI, x86asm.Imm(arenaReserve))
	if !m.ok {
		return 0, nil
	}
	loop := m.at
	m.op(x86asm.XOR, x86asm.EDI, x86asm.EDI)
	m.op(x86asm.MOV, x86asm.EDX, x86asm.Imm(mmapProt))
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(mmapFlags))
	m.op(x86asm.MOV, x86asm.R8, x86asm.Imm(-1))
	m.op(x86asm.XOR, x86asm.R9L, x86asm.R9L)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(9))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.CMP, x86asm.RAX, x86asm.Imm(-4096)) // errors are -4095..-1
	m.jump(x86asm.JB, i+16)
	m.op(x86asm.SHR, x86asm.RSI, x86asm.Imm(1))
	m.op(x86asm.CMP, x86asm.RSI, x86asm.Imm(arenaMinimum))
	m.jump(x86asm.JAE, loop)
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(allocTrapCode))
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.MOV, x86asm.R15, x86asm.RAX)
	m.op(x86asm.LEA, x86asm.R14, x86asm.Mem{Base: x86asm.RAX, Scale: 1, Index: x86asm.RSI})
	if !m.ok {
		return 0, nil
	}
	var lifted []Inst
	for _, r := range []int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9, x86R10, x86R11, x86R14, x86R15} {
		// An unknown value: a register no code defines, read once.
		lifted = append(lifted, Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)})
	}
	return m.at - i, lifted
}

// matchStackGuard recognizes installStackGuard at the entry: the skipped
// overflow handler, the alternate stack's mapping, sigaltstack and the
// SIGSEGV/SIGBUS actions. It installs a handler and leaves the system
// call registers unknown; rsp is restored.
func (l *x86Lifter) matchStackGuard(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Entry {
		return 0, nil
	}
	m := &x86Match{insts: insts, at: i, ok: true}
	// Under IBT the handler, an indirect-branch target, starts with endbr64.
	landing := i+1 < len(insts) && insts[i+1].endbr
	handlerLen := 4
	if landing {
		handlerLen = 5
	}
	m.jump(x86asm.JMP, i+handlerLen)
	if !m.ok {
		return 0, nil
	}
	handler := m.at
	if landing {
		m.at++
	}
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(stackOverflowExitCode))
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.XOR, x86asm.EDI, x86asm.EDI)
	m.op(x86asm.MOV, x86asm.ESI, x86asm.Imm(altStackBytes))
	m.op(x86asm.MOV, x86asm.EDX, x86asm.Imm(mmapProt))
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(mmapAnonFlags))
	m.op(x86asm.MOV, x86asm.R8, x86asm.Imm(-1))
	m.op(x86asm.XOR, x86asm.R9L, x86asm.R9L)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(9))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.CMP, x86asm.RAX, x86asm.Imm(-4096))
	m.jump(x86asm.JB, m.at+4)
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(allocTrapCode))
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.PUSH, x86asm.Imm(altStackBytes))
	m.op(x86asm.PUSH, x86asm.Imm(0))
	m.op(x86asm.PUSH, x86asm.RAX)
	m.op(x86asm.MOV, x86asm.RDI, x86asm.RSP)
	m.op(x86asm.XOR, x86asm.ESI, x86asm.ESI)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86Sigaltstack))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.PUSH, x86asm.Imm(0))
	at := m.at
	lea := m.op(x86asm.LEA, x86asm.RCX, nil)
	m.op(x86asm.PUSH, x86asm.RCX)
	m.op(x86asm.PUSH, x86asm.Imm(saOnStackRestorer))
	m.op(x86asm.PUSH, x86asm.RCX)
	m.op(x86asm.MOV, x86asm.RSI, x86asm.RSP)
	m.op(x86asm.XOR, x86asm.EDX, x86asm.EDX)
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(8))
	for _, sig := range []int64{sigSEGV, sigBUS} {
		m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(sig))
		m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86RtSigaction))
		m.op(x86asm.SYSCALL)
	}
	m.op(x86asm.ADD, x86asm.RSP, x86asm.Imm(56))
	if !m.ok {
		return 0, nil
	}
	addr, ok := lea.Args[1].(x86asm.Mem)
	if !ok || addr.Base != x86asm.RIP || addr.Index != 0 ||
		insts[at].at+insts[at].size+int(int32(addr.Disp)) != m.offset(handler) {
		return 0, nil
	}
	var lifted []Inst
	for _, r := range []int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9, x86R10, x86R11} {
		lifted = append(lifted, Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)})
	}
	return m.at - i, lifted
}

// liftUnknown numbers the never-defined registers whose entry values
// stand for the unknown results of the arena reservation.
const liftUnknown = 512

// matchAlloc recognizes alloc: words ≤ (r14 − r15)/8 or exit 71; dst =
// r15; r15 += 8·words, through r11 (and r10 for a word count in memory
// or a large constant).
func (l *x86Lifter) matchAlloc(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Heap {
		return 0, nil
	}
	m := &x86Match{insts: insts, at: i, ok: true}
	m.op(x86asm.MOV, x86asm.R11, x86asm.R14)
	m.op(x86asm.SUB, x86asm.R11, x86asm.R15)
	m.op(x86asm.SHR, x86asm.R11, x86asm.Imm(3))
	if !m.ok {
		return 0, nil
	}
	var words Value
	var count x86asm.Arg
	if m.at < len(insts) && insts[m.at].bmi == nil && insts[m.at].x86.Op == x86asm.MOV && insts[m.at].x86.Args[0] == x86asm.R10 {
		switch src := insts[m.at].x86.Args[1].(type) {
		case x86asm.Imm:
			words = immediate(uint64(int64(src)))
		case x86asm.Mem:
			v, err := l.slot(src)
			if err != nil {
				return 0, nil
			}
			words = v
		default:
			return 0, nil
		}
		m.at++
		count = x86asm.R10
	}
	cmp := m.op(x86asm.CMP, x86asm.R11, count)
	jae := m.at
	m.op(x86asm.JAE)
	m.halt(l.fm, l.byStart, allocTrapCode)
	if !m.ok || !insts[jae].hasTo || insts[jae].target != m.offset(m.at) {
		return 0, nil
	}
	lea := m.op(x86asm.LEA, x86asm.R11, nil)
	dst := m.op(x86asm.MOV, nil, x86asm.R15)
	m.op(x86asm.MOV, x86asm.R15, x86asm.R11)
	if !m.ok {
		return 0, nil
	}
	addr, _ := lea.Args[1].(x86asm.Mem)
	switch w := cmp.Args[1].(type) {
	case x86asm.Imm:
		if count != nil || addr != (x86asm.Mem{Base: x86asm.R15, Disp: 8 * int64(w)}) {
			return 0, nil
		}
		words = immediate(uint64(int64(w)))
	case x86asm.Reg:
		if addr != (x86asm.Mem{Base: x86asm.R15, Scale: 8, Index: w}) {
			return 0, nil
		}
		if count == nil {
			r, size, ok := x86AsmReg(w)
			if !ok || size != 64 {
				return 0, nil
			}
			words = regValue(r)
		}
	default:
		return 0, nil
	}
	d, err := l.location(dst.Args[0])
	if err != nil {
		return 0, nil
	}
	return m.at - i, []Inst{{Op: OpAlloc, Dst: d, A: words}}
}

// heapMove lifts a move from or to r15, the arena pointer of an
// allocating module, as the heap mark or reset it implements.
func (l *x86Lifter) heapMove(in *x86asm.Inst) (bool, error) {
	if !l.fm.Heap || in.Op != x86asm.MOV {
		return false, nil
	}
	switch {
	case in.Args[1] == x86asm.R15:
		d, err := l.location(in.Args[0])
		if err != nil {
			return true, err
		}
		l.define(Inst{Op: OpHeapMark, Dst: d})
		return true, nil
	case in.Args[0] == x86asm.R15:
		v, err := l.operand(in.Args[1])
		if err != nil {
			return true, err
		}
		l.emit(Inst{Op: OpHeapReset, A: v})
		return true, nil
	}
	return false, nil
}

// peek is the next instruction of the match, nil when there is none or
// it is not an x86asm instruction.
func (m *x86Match) peek() *x86asm.Inst {
	if !m.ok || m.at >= len(m.insts) || m.insts[m.at].bmi != nil || m.insts[m.at].builtin != nil {
		return nil
	}
	return &m.insts[m.at].x86
}

// matchVector recognizes an AVX2 fill or copy (vectorAVX2): r10 = 8·count
// (zero: done); for a fill the scalar broadcast from xmm2 to ymm2; then
// per iteration r10 −= 32 and the 32 bytes at base + r10 stored from ymm2
// (fill) or loaded from the source into ymm0 and stored (copy), until r10
// is 0; then vzeroupper. A base or scalar not in a register is read into
// r11 first. It lifts as the OpVector over the same operands; afterwards
// r10 is 0 and r11, xmm0 and xmm2 are unknown.
func (l *x86Lifter) matchVector(insts []machineInst, i int) (int, []Inst) {
	m := &x86Match{insts: insts, at: i, ok: true}
	count, ok := l.vectorSource(m, x86asm.R10, x86asm.R10L)
	if !ok {
		return 0, nil
	}
	m.op(x86asm.SHL, x86asm.R10, x86asm.Imm(3))
	jz := m.at
	m.op(x86asm.JE)
	if !m.ok {
		return 0, nil
	}
	v := Inst{Op: OpVector, D: count, Target: "copy:"}
	if in := m.peek(); in != nil && in.Op != x86asm.SUB {
		// A fill: the scalar, in a register or read into r11, to ymm2.
		v.Target = "fill:"
		c := x86asm.R11
		if in.Op == x86asm.VMOVQ {
			c, _ = in.Args[1].(x86asm.Reg)
			v.C, ok = l.vectorRegister(c)
		} else {
			v.C, ok = l.vectorSource(m, x86asm.R11, x86asm.R11L)
		}
		m.op(x86asm.VMOVQ, x86asm.X2, c)
		m.op(x86asm.VPBROADCASTQ, x86asm.Y2, x86asm.X2)
		if !ok || !m.ok {
			return 0, nil
		}
	}
	loop := m.at
	m.op(x86asm.SUB, x86asm.R10, x86asm.Imm(32))
	value := x86asm.Y2
	if v.Target == "copy:" {
		value = x86asm.Y0
		v.B, ok = l.vectorAccess(m, x86asm.Y0, false)
		if !ok {
			return 0, nil
		}
	}
	if v.A, ok = l.vectorAccess(m, value, true); !ok {
		return 0, nil
	}
	m.op(x86asm.TEST, x86asm.R10, x86asm.R10)
	m.jump(x86asm.JNE, loop)
	done := m.at
	m.op(x86asm.VZEROUPPER)
	if !m.ok || !insts[jz].hasTo || insts[jz].target != m.offset(done) {
		return 0, nil
	}
	return m.at - i, []Inst{v,
		{Op: OpMov, Dst: regValue(x86R10), A: immediate(0)},
		{Op: OpMov, Dst: regValue(x86R11), A: regValue(liftUnknown + x86R11)},
		{Op: OpMov, Dst: regValue(x86XMM0), A: regValue(liftUnknown + x86XMM0)},
		{Op: OpMov, Dst: regValue(x86XMM0 + 2), A: regValue(liftUnknown + x86XMM0 + 2)}}
}

// vectorSource matches the encoder's move of a value into r (r32 its
// low half): zero by xor, a constant, a register or a spill slot.
func (l *x86Lifter) vectorSource(m *x86Match, r, r32 x86asm.Reg) (Value, bool) {
	in := m.peek()
	if in == nil {
		m.ok = false
		return Value{}, false
	}
	m.at++
	switch {
	case in.Op == x86asm.XOR && in.Args[0] == r32 && in.Args[1] == r32:
		return immediate(0), true
	case in.Op == x86asm.MOV && in.Args[0] == r32:
		if imm, ok := in.Args[1].(x86asm.Imm); ok {
			return immediate(uint64(int64(imm)) & 0xffffffff), true
		}
	case in.Op == x86asm.MOV && in.Args[0] == r:
		switch a := in.Args[1].(type) {
		case x86asm.Imm:
			return immediate(uint64(int64(a))), true
		case x86asm.Mem:
			v, err := l.slot(a)
			return v, err == nil
		case x86asm.Reg:
			return l.vectorRegister(a)
		}
	}
	m.ok = false
	return Value{}, false
}

// vectorRegister is the value of 64-bit register a, which is neither the
// stack pointer nor a scratch register of the loop.
func (l *x86Lifter) vectorRegister(a x86asm.Reg) (Value, bool) {
	if a == x86asm.R10 || a == x86asm.R11 {
		return Value{}, false
	}
	v, err := l.location(a)
	return v, err == nil
}

// vectorAccess matches the loop's vmovdqu of ymm at base + r10 (a store,
// or a load into ymm), the base read into r11 first when it is in a spill
// slot, and returns the base.
func (l *x86Lifter) vectorAccess(m *x86Match, ymm x86asm.Reg, store bool) (Value, bool) {
	var base Value
	fromSlot := false
	if in := m.peek(); in != nil && in.Op == x86asm.MOV && in.Args[0] == x86asm.R11 {
		v, ok := l.vectorSource(m, x86asm.R11, x86asm.R11L)
		if !ok || v.Kind != StackSlot {
			return Value{}, false
		}
		base, fromSlot = v, true
	}
	in := m.op(x86asm.VMOVDQU)
	if in == nil {
		return Value{}, false
	}
	mem, reg := in.Args[1], in.Args[0]
	if store {
		mem, reg = in.Args[0], in.Args[1]
	}
	addr, ok := mem.(x86asm.Mem)
	if !ok || reg != ymm || addr.Segment != 0 || addr.Index != x86asm.R10 || addr.Scale != 1 || addr.Disp != 0 {
		return Value{}, false
	}
	if fromSlot {
		return base, addr.Base == x86asm.R11
	}
	return l.vectorRegister(addr.Base)
}
