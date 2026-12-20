package backend

import (
	"math/bits"
	"slices"

	"golang.org/x/arch/x86/x86asm"
)

// Runtime sequences of x86-64 code (encode.go) that implement one MIR
// operation with internal control flow and system calls: the arena
// reservation of an allocating entry (mapArena), allocation (alloc) and
// the AVX2 fill and copy loops of OpVector (vectorAVX2).
// Like the builtins of a verified compiler, they are axiomatized: the lifter recognizes each exact
// sequence (every opcode, register and constant checked) and lifts it as
// its MIR operation, so a deviating sequence is not lifted and the
// function keeps the level-1 check. The arena reservation has no MIR
// operation; its writes leave every register it touches unknown.

// builtinInst is a recognized runtime sequence lifted as insts, after
// words, instructions of it lifted as they are (RISC-V).
type builtinInst struct {
	insts []Inst
	words []uint32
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
			n, lifted = l.matchBitScan(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchFloatToInt(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchSpawn(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchJoin(insts, i)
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
	if !m.arena() {
		return 0, nil
	}
	var lifted []Inst
	for _, r := range []int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9, x86R10, x86R11, x86R14, x86R15} {
		// An unknown value: a register no code defines, read once.
		lifted = append(lifted, Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)})
	}
	return m.at - i, lifted
}

// arena matches the hosted mapArena sequence from m.at.
func (m *x86Match) arena() bool {
	start := m.at
	m.op(x86asm.MOV, x86asm.RSI, x86asm.Imm(arenaReserve))
	loop := m.at
	m.op(x86asm.XOR, x86asm.EDI, x86asm.EDI)
	m.op(x86asm.MOV, x86asm.EDX, x86asm.Imm(mmapProt))
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(mmapFlags))
	m.op(x86asm.MOV, x86asm.R8, x86asm.Imm(-1))
	m.op(x86asm.XOR, x86asm.R9L, x86asm.R9L)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(9))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.CMP, x86asm.RAX, x86asm.Imm(-4096)) // errors are -4095..-1
	m.jump(x86asm.JB, start+16)
	m.op(x86asm.SHR, x86asm.RSI, x86asm.Imm(1))
	m.op(x86asm.CMP, x86asm.RSI, x86asm.Imm(arenaMinimum))
	m.jump(x86asm.JAE, loop)
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(allocTrapCode))
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.MOV, x86asm.R15, x86asm.RAX)
	m.op(x86asm.LEA, x86asm.R14, x86asm.Mem{Base: x86asm.RAX, Scale: 1, Index: x86asm.RSI})
	return m.ok
}

// matchSpawn recognizes spawn (concurrency.go) from its push of the
// task in r11: mmap of the child's stack, with C code linked the child's
// TLS area (threadArea: the linker's __hi_tls_* symbols, the image copy
// loop, the TCB self pointer and the canary) and CLONE_SETTLS, clone with
// the task's tid word as parent and child tid, and the child's arena,
// call of the spawned function on the task's closure and argument,
// result store and thread exit; exit 71 when the mmap or the clone
// fails. The parent continues after it, every caller-saved register
// clobbered, as OpSpawn of the called function on the task.
func (l *x86Lifter) matchSpawn(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Heap {
		return 0, nil
	}
	m := &x86Match{insts: insts, at: i, ok: true}
	m.op(x86asm.PUSH, x86asm.R11)
	if !m.ok {
		return 0, nil
	}
	m.op(x86asm.XOR, x86asm.EDI, x86asm.EDI)
	m.op(x86asm.MOV, x86asm.ESI, x86asm.Imm(threadStackBytes))
	m.op(x86asm.MOV, x86asm.EDX, x86asm.Imm(mmapProt))
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(mmapFlags))
	m.op(x86asm.MOV, x86asm.R8, x86asm.Imm(-1))
	m.op(x86asm.XOR, x86asm.R9L, x86asm.R9L)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(9))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.POP, x86asm.RDX)
	m.op(x86asm.CMP, x86asm.RAX, x86asm.Imm(-4096))
	failMap := m.at
	m.op(x86asm.JAE)
	m.op(x86asm.LEA, x86asm.RSI, x86asm.Mem{Base: x86asm.RAX, Disp: threadStackBytes})
	flags, areas := int64(cloneFlags), m.ok && m.at < len(insts) && insts[m.at].x86.Op == x86asm.LEA
	if areas {
		l.threadArea(m)
		flags |= cloneSetTLS
	}
	m.op(x86asm.MOV, x86asm.R10, x86asm.RDX)
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(flags))
	if !areas {
		m.op(x86asm.XOR, x86asm.R8L, x86asm.R8L)
	}
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(56))
	m.op(x86asm.SYSCALL)
	m.op(x86asm.TEST, x86asm.RAX, x86asm.RAX)
	failClone := m.at
	m.op(x86asm.JS)
	parent := m.at
	m.op(x86asm.JNE)
	m.op(x86asm.MOV, x86asm.RBX, x86asm.R10)
	m.arena()
	m.op(x86asm.MOV, x86asm.RDI, x86asm.Mem{Base: x86asm.RBX, Disp: 16})
	m.op(x86asm.MOV, x86asm.RSI, x86asm.Mem{Base: x86asm.RBX, Disp: 24})
	call := m.at
	if !m.ok || call >= len(insts) || !insts[call].call {
		return 0, nil
	}
	callee := l.byStart[insts[call].target]
	if callee == nil {
		return 0, nil
	}
	m.at++
	m.op(x86asm.MOV, x86asm.Mem{Base: x86asm.RBX, Disp: 8}, x86asm.RAX)
	m.op(x86asm.XOR, x86asm.EDI, x86asm.EDI)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitThread))
	m.op(x86asm.SYSCALL)
	fail := m.at
	m.op(x86asm.MOV, x86asm.EDI, x86asm.Imm(allocTrapCode))
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(x86ExitGroup))
	m.op(x86asm.SYSCALL)
	if !m.ok {
		return 0, nil
	}
	done := m.at
	for _, j := range [...]struct{ at, to int }{{failMap, fail}, {failClone, fail}, {parent, done}} {
		target := l.fm.End
		if j.to < len(insts) {
			target = insts[j.to].at
		}
		if !insts[j.at].hasTo || insts[j.at].target != target {
			return 0, nil
		}
	}
	return m.at - i, []Inst{{Op: OpSpawn, Target: callee.Name, Args: []Value{regValue(x86R11)}}}
}

// threadArea matches the spawn's TLS area set-up (concurrency.go
// threadArea): rsi becomes the area's base below the stack top, r8 the
// child's thread pointer, every address one of the linker's symbols.
func (l *x86Lifter) threadArea(m *x86Match) {
	lea := func(r x86asm.Reg, sym string) {
		at := m.at
		in := m.op(x86asm.LEA, r)
		if !m.ok {
			return
		}
		if mem, ok := in.Args[1].(x86asm.Mem); !ok || mem.Base != x86asm.RIP || l.fm.Data[m.insts[at].at+m.insts[at].size-4] != sym {
			m.ok = false
		}
	}
	lea(x86asm.R9, "__hi_tls_area")
	lea(x86asm.RCX, "__hi_tls_area_end")
	m.op(x86asm.SUB, x86asm.RCX, x86asm.R9)
	m.op(x86asm.SUB, x86asm.RSI, x86asm.RCX)
	m.op(x86asm.AND, x86asm.RSI, x86asm.Imm(-4096))
	lea(x86asm.R8, "__hi_tls_block")
	m.op(x86asm.SUB, x86asm.R8, x86asm.R9)
	m.op(x86asm.ADD, x86asm.R8, x86asm.RSI)
	lea(x86asm.R10, "__hi_tls_image")
	lea(x86asm.R11, "__hi_tls_image_end")
	loop := m.at
	m.op(x86asm.CMP, x86asm.R10, x86asm.R11)
	m.jump(x86asm.JAE, loop+7)
	m.op(x86asm.MOVZX, x86asm.EAX, x86asm.Mem{Base: x86asm.R10})
	m.op(x86asm.MOV, x86asm.Mem{Base: x86asm.R8}, x86asm.AL)
	m.op(x86asm.INC, x86asm.R10)
	m.op(x86asm.INC, x86asm.R8)
	m.jump(x86asm.JMP, loop)
	lea(x86asm.R8, "__hi_tls_tp")
	m.op(x86asm.MOV, x86asm.RAX, x86asm.Mem{Base: x86asm.R8, Disp: 0x28})
	m.op(x86asm.SUB, x86asm.R8, x86asm.R9)
	m.op(x86asm.ADD, x86asm.R8, x86asm.RSI)
	m.op(x86asm.MOV, x86asm.Mem{Base: x86asm.R8}, x86asm.R8)
	m.op(x86asm.MOV, x86asm.Mem{Base: x86asm.R8, Disp: 0x28}, x86asm.RAX)
}

// matchJoin recognizes join's wait (concurrency.go) on the task in rdi:
// FUTEX_WAIT on the tid word while it is not 0, then the result word
// into rax, as OpJoin of the task into rax, every caller-saved register
// clobbered.
func (l *x86Lifter) matchJoin(insts []machineInst, i int) (int, []Inst) {
	m := &x86Match{insts: insts, at: i, ok: true}
	in := m.op(x86asm.MOV, x86asm.EDX, x86asm.Mem{Base: x86asm.RDI})
	if !m.ok || in.MemBytes != 4 {
		return 0, nil
	}
	m.op(x86asm.TEST, x86asm.EDX, x86asm.EDX)
	m.jump(x86asm.JE, i+8)
	m.op(x86asm.XOR, x86asm.ESI, x86asm.ESI)
	m.op(x86asm.XOR, x86asm.R10L, x86asm.R10L)
	m.op(x86asm.MOV, x86asm.EAX, x86asm.Imm(202))
	m.op(x86asm.SYSCALL)
	m.jump(x86asm.JMP, i)
	m.op(x86asm.MOV, x86asm.RAX, x86asm.Mem{Base: x86asm.RDI, Disp: 8})
	if !m.ok {
		return 0, nil
	}
	return m.at - i, []Inst{{Op: OpJoin, Dst: regValue(x86RAX), Args: []Value{regValue(x86RDI)}}}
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

// x86VectorEncoding is the encoder's code for one of the function's
// OpVector instructions over its allocated operands, decoded.
type x86VectorEncoding struct {
	inst  Inst
	insts []machineInst
}

// x86VectorEncodings encodes each of vectors (vector: SSE2, or AVX2 when
// with is set) with the function's spill-slot base. Both are encodings of
// the instruction; the CPU only decides which the encoder emitted.
func x86VectorEncodings(vectors []Inst, slotBase int32) []x86VectorEncoding {
	var out []x86VectorEncoding
	for _, v := range vectors {
		for _, cpu := range [...]Features{0, 1 << FeatureAVX2} {
			e := &x86Encoder{cpu: cpu, slotBase: slotBase}
			if e.vector(&v) != nil || len(e.calls) != 0 {
				continue
			}
			var d machineDecoder
			insts, err := d.decode(X86_64, e.code, 0, len(e.code))
			if err != nil {
				continue
			}
			out = append(out, x86VectorEncoding{inst: v, insts: slices.Clone(insts)})
		}
	}
	return out
}

// matchVector recognizes the code of one of the function's OpVector
// instructions (x86VectorEncodings): every instruction equal to the
// encoder's for the instruction over its allocated operands, branch
// offsets included. It lifts as that OpVector; afterwards r10, r11, the
// vector instruction's clobbers and XMM14–XMM15 (invariant registers)
// are unknown, except its result.
func (l *x86Lifter) matchVector(insts []machineInst, i int) (int, []Inst) {
	if l.vectors == nil {
		l.vectors = x86VectorEncodings(l.fm.Vectors, l.fm.SlotBase)
	}
	for _, enc := range l.vectors {
		if !sameX86Code(insts, i, enc.insts) {
			continue
		}
		v := enc.inst
		lifted := []Inst{v}
		mask := clobberMask(l.rf, &v) | 1<<x86R10 | 1<<x86R11 | 1<<(x86XMM0+14) | 1<<(x86XMM0+15)
		for ; mask != 0; mask &= mask - 1 {
			r := bits.TrailingZeros64(mask)
			if v.Dst.Kind == VReg && v.Dst.ID == r {
				continue
			}
			lifted = append(lifted, Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)})
		}
		return len(enc.insts), lifted
	}
	return 0, nil
}

// sameX86Code reports whether insts from i on begin with want, decoded at
// offset 0: the same instructions, branch targets at the same distance.
func sameX86Code(insts []machineInst, i int, want []machineInst) bool {
	if len(want) == 0 || i+len(want) > len(insts) {
		return false
	}
	base := insts[i].at
	for k := range want {
		got, w := &insts[i+k], &want[k]
		if got.builtin != nil || got.at-base != w.at || got.size != w.size || got.x86 != w.x86 ||
			got.endbr != w.endbr || (got.bmi == nil) != (w.bmi == nil) || got.bmi != nil && *got.bmi != *w.bmi ||
			got.hasTo != w.hasTo || got.hasTo && got.target-base != w.target {
			return false
		}
	}
	return true
}

// matchBitScan recognizes clz and ctz without LZCNT and BMI1 (bitCount):
// bsr r11, s; mov r10, −1; cmovz r11, r10; mov r10d, 63; sub r10, r11 is
// 63 − bsr with bsr taken as −1 for zero, clz s, into r10 (r11 unknown
// afterwards); bsf r11, s; mov r10d, 64; cmovz r11, r10 is ctz s into
// r11 (r10 = 64).
func (l *x86Lifter) matchBitScan(insts []machineInst, i int) (int, []Inst) {
	m := &x86Match{insts: insts, at: i, ok: true}
	in := m.peek()
	if in == nil || in.Op != x86asm.BSR && in.Op != x86asm.BSF || in.Args[0] != x86asm.R11 {
		return 0, nil
	}
	src, size, ok := x86AsmReg(in.Args[1])
	if !ok || size != 64 || src == x86RSP {
		return 0, nil
	}
	m.at++
	if in.Op == x86asm.BSF {
		m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(64))
		m.op(x86asm.CMOVE, x86asm.R11, x86asm.R10)
		if !m.ok {
			return 0, nil
		}
		return m.at - i, []Inst{{Op: OpCtz, Dst: regValue(x86R11), A: regValue(src)},
			{Op: OpMov, Dst: regValue(x86R10), A: immediate(64)}}
	}
	m.op(x86asm.MOV, x86asm.R10, x86asm.Imm(-1))
	m.op(x86asm.CMOVE, x86asm.R11, x86asm.R10)
	m.op(x86asm.MOV, x86asm.R10L, x86asm.Imm(63))
	m.op(x86asm.SUB, x86asm.R10, x86asm.R11)
	if !m.ok {
		return 0, nil
	}
	return m.at - i, []Inst{{Op: OpClz, Dst: regValue(x86R10), A: regValue(src)},
		{Op: OpMov, Dst: regValue(x86R11), A: regValue(liftUnknown + x86R11)}}
}

// matchFloatToInt recognizes floatToInt's saturating truncation of xmm
// register x into r10: cvttsd2si r10, x; mov r11, 2^63; cmp r10, r11;
// jne done; ucomisd x, x; jp nan; xorpd xmm14, xmm14; ucomisd x, xmm14;
// jbe done; dec r10; jmp done; nan: xor r10d, r10d; done. cvttsd2si
// gives MinInt for NaN and out-of-range inputs; NaN becomes 0 and a
// positive overflow MaxInt, as OpFloatToInt. r11 and xmm14 are unknown
// afterwards.
func (l *x86Lifter) matchFloatToInt(insts []machineInst, i int) (int, []Inst) {
	m := &x86Match{insts: insts, at: i, ok: true}
	in := m.op(x86asm.CVTTSD2SI, x86asm.R10)
	if !m.ok {
		return 0, nil
	}
	x, ok := in.Args[1].(x86asm.Reg)
	if !ok || x < x86asm.X0 || x > x86asm.X15 {
		return 0, nil
	}
	m.op(x86asm.MOV, x86asm.R11, x86asm.Imm(-1<<63))
	m.op(x86asm.CMP, x86asm.R10, x86asm.R11)
	jne := m.at
	m.op(x86asm.JNE)
	m.op(x86asm.UCOMISD, x, x)
	jp := m.at
	m.op(x86asm.JP)
	m.op(x86asm.XORPD, x86asm.X14, x86asm.X14)
	m.op(x86asm.UCOMISD, x, x86asm.X14)
	jbe := m.at
	m.op(x86asm.JBE)
	m.op(x86asm.DEC, x86asm.R10)
	jmp := m.at
	m.op(x86asm.JMP)
	nan := m.at
	m.op(x86asm.XOR, x86asm.R10L, x86asm.R10L)
	if !m.ok {
		return 0, nil
	}
	done := m.offset(m.at)
	for _, j := range [...]int{jne, jbe, jmp} {
		if !insts[j].hasTo || insts[j].target != done {
			return 0, nil
		}
	}
	if !insts[jp].hasTo || insts[jp].target != insts[nan].at {
		return 0, nil
	}
	return m.at - i, []Inst{{Op: OpFloatToInt, Dst: regValue(x86R10), A: regValue(x86XMM0 + int(x-x86asm.X0))},
		{Op: OpMov, Dst: regValue(x86R11), A: regValue(liftUnknown + x86R11)},
		{Op: OpMov, Dst: regValue(x86XMM0 + 14), A: regValue(liftUnknown + x86XMM0 + 14)}}
}
