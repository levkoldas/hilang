package backend

import (
	"encoding/binary"
	"fmt"
)

// Threads and sequentially consistent atomics.
//
// spawn f x runs apply%1(f, x) on a new kernel thread: the parent fills a
// task block [tid, result, closure, argument] in its arena, maps a stack
// and calls clone with CLONE_PARENT_SETTID and CLONE_CHILD_CLEARTID on the
// tid word. The child maps an arena of its own (its arena registers are
// its own), calls the function, stores the result and ends with exit; the
// kernel then clears the tid word and wakes it, so join waits on the word
// with FUTEX_WAIT until it is 0 and reads the result. Programs leave with
// exit_group, which ends every thread. A spawned function shares only
// values (arrays are copied on update unless linear, and a linear array
// passed to spawn is consumed) and Shared words, which are accessed only
// atomically: programs are data-race free, so sequentially consistent
// atomics give sequential consistency (DRF-SC).
//
// The atomics map to each target's C11 seq_cst sequence (Sewell et al.,
// "C/C++11 mappings to processors", https://www.cl.cam.ac.uk/~pes20/cpp/cpp0xmappings.html):
// x86-64 loads are plain, stores xchg and read-modify-writes lock-prefixed
// (checked against x86-TSO with the weakmem model in concurrency_test.go);
// AArch64 ldar/stlr, with read-modify-writes as ldaddal/casal when the
// target CPU has LSE and ldaxr/stlxr loops otherwise; RISC-V the fence mapping for
// loads and stores and amoadd.d.aqrl / lr.d.aqrl–sc.d.rl; Wasm its i64
// atomic instructions. Wasm runs a spawned function to completion at spawn
// (WASI preview1 has no threads): the result is the same, since spawned
// work shares only atomically accessed words.

const (
	atomicGet = "get"
	atomicSet = "set"
	atomicAdd = "add"
	atomicCAS = "cas"

	taskWords        = 4 // tid, result, closure, argument
	threadStackBytes = 8 << 20
	cloneFlags       = 0x100 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x40000 | 0x100000 | 0x200000 // VM FS FILES SIGHAND THREAD SYSVSEM PARENT_SETTID CHILD_CLEARTID
	futexWait        = 0
)

// spawnTarget is the function a spawned closure runs.
const spawnTarget = "apply%1"

// lowerConcurrency lowers the Shared, atomic and thread builtins; ok is
// false for other names.
func (b *builder) lowerConcurrency(name string, args []Value) (Value, bool) {
	switch name {
	case "shared_new":
		return b.newArray(args[0], immValue(0)), true
	case "atomic_get", "atomic_set", "atomic_add", "atomic_cas":
		b.boundsCheck(args[0], args[1])
		dst := b.newVReg()
		kind := name[len("atomic_"):]
		blk := b.current()
		blk.Insts = append(blk.Insts, Inst{Op: OpAtomic, Dst: dst, Target: kind, Args: args})
		if kind == atomicSet {
			return immValue(0), true
		}
		return dst, true
	case "spawn":
		task := b.newVReg()
		b.emit(OpAlloc, task, immValue(taskWords), Value{})
		for i, v := range []Value{immValue(0), immValue(0), args[0], args[1]} {
			b.emit(OpStore, Value{}, task, immValue(uint64(i))).C = v
		}
		blk := b.current()
		blk.Insts = append(blk.Insts, Inst{Op: OpSpawn, Target: spawnTarget, Args: []Value{task}})
		return task, true
	case "join":
		dst := b.newVReg()
		blk := b.current()
		blk.Insts = append(blk.Insts, Inst{Op: OpJoin, Dst: dst, Args: []Value{args[0]}})
		return dst, true
	}
	return Value{}, false
}

// --- x86-64 ---

// atomicAddress leaves the address of word index of base in R10.
func (e *x86Encoder) atomicAddress(inst *Inst) error {
	base, err := e.operand(inst.Args[0])
	if err != nil {
		return err
	}
	index, err := e.operand(inst.Args[1])
	if err != nil {
		return err
	}
	return e.memAddr(base, index)
}

func (e *x86Encoder) atomic(inst *Inst, dst x86Operand) error {
	if err := e.atomicAddress(inst); err != nil {
		return err
	}
	mem := []byte{0x00 | x86R10&7} // [r10]
	rex := func(reg int) byte { return rexByte(true, reg, 0, x86R10) }
	value := func(i int) (int, error) {
		op, err := e.operand(inst.Args[i])
		if err != nil {
			return 0, err
		}
		e.move(xreg(x86R11), op)
		return x86R11, nil
	}
	switch inst.Target {
	case atomicGet:
		e.emit(rex(x86R11), 0x8b, mem[0]|byte(x86R11&7)<<3) // mov r11, [r10]
	case atomicSet:
		r, err := value(2)
		if err != nil {
			return err
		}
		e.emit(rex(r), 0x87, mem[0]|byte(r&7)<<3) // xchg [r10], r11: implicitly locked
	case atomicAdd:
		r, err := value(2)
		if err != nil {
			return err
		}
		e.emit(0xf0, rex(r), 0x0f, 0xc1, mem[0]|byte(r&7)<<3) // lock xadd [r10], r11
	case atomicCAS:
		expected, err := e.operand(inst.Args[2])
		if err != nil {
			return err
		}
		e.move(xreg(x86RAX), expected)
		r, err := value(3)
		if err != nil {
			return err
		}
		e.emit(0xf0, rex(r), 0x0f, 0xb1, mem[0]|byte(r&7)<<3) // lock cmpxchg [r10], r11
		e.move(xreg(x86R11), xreg(x86RAX))                    // the previous value
	default:
		return fmt.Errorf("unknown atomic %q", inst.Target)
	}
	e.move(dst, xreg(x86R11))
	return nil
}

// spawn maps a stack, clones and, in the child, maps an arena, runs the
// function and exits the thread.
func (e *x86Encoder) spawn(inst *Inst) error {
	task, err := e.operand(inst.Args[0])
	if err != nil {
		return err
	}
	e.move(xreg(x86R11), task)
	e.emit(0x41, 0x53) // push r11: the task survives the mmap
	e.loadImm(x86RDI, 0)
	e.loadImm(x86RSI, threadStackBytes)
	e.loadImm(x86RDX, mmapProt)
	e.loadImm(x86R10, mmapFlags)
	e.loadImm(x86R8, ^uint64(0))
	e.loadImm(x86R9, 0)
	e.loadImm(x86RAX, 9) // mmap
	e.emit(0x0f, 0x05)
	e.emit(0x5a) // pop rdx: parent_tid = &task.tid
	e.alu(aluCmp, xreg(x86RAX), ximm(^uint64(4095)))
	// The failure exit lies past the child's arena reservation, beyond
	// rel8 reach: both failure branches are rel32.
	failMap := len(e.code)
	e.emit(0x0f, 0x83, 0, 0, 0, 0) // jae fail
	e.lea(x86RSI, x86RAX, -1, 1, threadStackBytes)
	e.move(xreg(x86R10), xreg(x86RDX)) // child_tid
	e.loadImm(x86RDI, cloneFlags)
	e.loadImm(x86R8, 0)   // tls
	e.loadImm(x86RAX, 56) // clone
	e.emit(0x0f, 0x05)
	e.rm(true, []byte{0x85}, x86RAX, xreg(x86RAX)) // test rax, rax
	failClone := len(e.code)
	e.emit(0x0f, 0x88, 0, 0, 0, 0) // js fail
	parent := len(e.code)
	e.emit(0x0f, 0x85, 0, 0, 0, 0) // jnz parent (rel32)
	// Child: rsp is the new stack, R10 the task.
	e.move(xreg(x86RBX), xreg(x86R10))
	e.mapArena()
	e.emit(0x48, 0x8b, 0x7b, 16) // mov rdi, [rbx+16]
	e.emit(0x48, 0x8b, 0x73, 24) // mov rsi, [rbx+24]
	e.emit(0xe8)
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target})
	e.emit32(0)
	e.emit(0x48, 0x89, 0x43, 8) // mov [rbx+8], rax
	e.loadImm(x86RDI, 0)
	e.loadImm(x86RAX, x86ExitThread)
	e.emit(0x0f, 0x05)
	fail := len(e.code)
	e.loadImm(x86RDI, allocTrapCode)
	e.loadImm(x86RAX, x86ExitGroup)
	e.emit(0x0f, 0x05)
	done := len(e.code)
	binary.LittleEndian.PutUint32(e.code[failMap+2:], uint32(fail-(failMap+6)))
	binary.LittleEndian.PutUint32(e.code[failClone+2:], uint32(fail-(failClone+6)))
	binary.LittleEndian.PutUint32(e.code[parent+2:], uint32(done-(parent+6)))
	return nil
}

// join waits until the kernel clears the task's tid word, then reads the
// result.
func (e *x86Encoder) join(inst *Inst, dst x86Operand) error {
	task, err := e.operand(inst.Args[0])
	if err != nil {
		return err
	}
	e.move(xreg(x86RDI), task)
	loop := len(e.code)
	e.emit(0x8b, 0x17)                              // mov edx, [rdi]
	e.rm(false, []byte{0x85}, x86RDX, xreg(x86RDX)) // test edx, edx
	jz := len(e.code)
	e.emit(0x74, 0)
	e.loadImm(x86RSI, futexWait)
	e.loadImm(x86R10, 0)
	e.loadImm(x86RAX, 202) // futex
	e.emit(0x0f, 0x05)
	back := len(e.code)
	e.emit(0xeb, byte(int8(loop-(back+2))))
	e.code[jz+1] = byte(len(e.code) - (jz + 2))
	e.emit(0x48, 0x8b, 0x47, 8) // mov rax, [rdi+8]
	e.move(dst, xreg(x86RAX))
	return nil
}

// --- AArch64 ---

// atomicAddress leaves the address of word index of base in x8; both
// operands are read before x8 is written.
func (e *armEncoder) atomicAddress(inst Inst) error {
	base, err := armOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	index, err := armOperandOf(inst.Args[1])
	if err != nil {
		return err
	}
	rb, err := e.intoReg(base, armX16)
	if err != nil {
		return err
	}
	ri, err := e.intoReg(index, armX17)
	if err != nil {
		return err
	}
	e.emitAddShift(armX8, rb, ri, 3) // x8 = base + index·8
	return nil
}

// atomic performs a seq_cst atomic on the word at x8, leaving the old
// value in x16. Operands stay where they are allocated (or in x17 / x10
// when constants or spilled); the exclusive-store status goes to w9.
func (e *armEncoder) atomic(inst Inst, dst armOperand) error {
	if err := e.atomicAddress(inst); err != nil {
		return err
	}
	operand := func(i, scratch int) (int, error) {
		op, err := armOperandOf(inst.Args[i])
		if err != nil {
			return 0, err
		}
		return e.intoReg(op, scratch)
	}
	const ldaxr, stlxr = 0xc85ffc00, 0xc800fc00 // 64-bit acquire / release exclusives
	switch inst.Target {
	case atomicGet:
		e.emitWord(0xc8dffc00 | armX8<<5 | armX16) // ldar x16, [x8]
	case atomicSet:
		v, err := operand(2, armX17)
		if err != nil {
			return err
		}
		e.emitWord(0xc89ffc00 | armX8<<5 | uint32(v)) // stlr v, [x8]
		return nil
	case atomicAdd:
		v, err := operand(2, armX17)
		if err != nil {
			return err
		}
		if e.cpu.Has(FeatureLSE) {
			e.emitWord(0xf8e00000 | uint32(v)<<16 | armX8<<5 | armX16) // ldaddal v, x16, [x8]
			break
		}
		if v != armX17 {
			// A retry rereads v: keep it out of x9/x10, which the loop writes.
			e.emitMovReg(armX17, v)
			v = armX17
		}
		loop := e.newLocalLabel()
		e.labels[loop] = len(e.code)
		e.emitWord(ldaxr | armX8<<5 | armX16)             // ldaxr x16, [x8]
		e.emitAddReg(armX10, armX16, v)                   // x10 = old + v
		e.emitWord(stlxr | armX9<<16 | armX8<<5 | armX10) // stlxr w9, x10, [x8]
		e.emitCBNZ(armX9, loop, false)                    // retry when the reservation was lost
	case atomicCAS:
		if e.cpu.Has(FeatureLSE) {
			expected, err := operand(2, armX16)
			if err != nil {
				return err
			}
			if expected != armX16 {
				e.emitMovReg(armX16, expected)
			}
			v, err := operand(3, armX17)
			if err != nil {
				return err
			}
			e.emitWord(0xc8e0fc00 | armX16<<16 | armX8<<5 | uint32(v)) // casal x16, v, [x8]: x16 ← old
			break
		}
		// A retry rereads both operands: keep them out of w9, which the
		// loop writes (the parallel copy reads both before writing).
		expectedOp, err := armOperandOf(inst.Args[2])
		if err != nil {
			return err
		}
		vOp, err := armOperandOf(inst.Args[3])
		if err != nil {
			return err
		}
		if err := e.parallelMove([]armMove{{dst: armRegOperand(armX10), src: expectedOp}, {dst: armRegOperand(armX17), src: vOp}}); err != nil {
			return err
		}
		expected, v := armX10, armX17
		loop, done := e.newLocalLabel(), e.newLocalLabel()
		e.labels[loop] = len(e.code)
		e.emitWord(ldaxr | armX8<<5 | armX16) // ldaxr x16, [x8]
		e.emitCmp(armX16, expected)
		ne, err := armCondCode(CondNe)
		if err != nil {
			return err
		}
		e.emitBCond(ne, done)
		e.emitWord(stlxr | armX9<<16 | armX8<<5 | uint32(v)) // stlxr w9, v, [x8]
		e.emitCBNZ(armX9, loop, false)
		e.labels[done] = len(e.code)
		e.emitWord(0xd5033f5f) // clrex: drop a reservation left by a failed compare
	default:
		return fmt.Errorf("unknown atomic %q", inst.Target)
	}
	return e.copy(dst, armRegOperand(armX16))
}

// spawn maps the child's stack, leaves the task pointer at its top and
// clones. The task lives in x9 in the parent (a call clobbers every
// caller-saved register, so the allocator keeps nothing there) and at
// [sp] in the child, which survives the child's own system calls and its
// call of the function.
func (e *armEncoder) spawn(inst Inst) error {
	task, err := armOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	if err := e.copy(armRegOperand(armX9), task); err != nil {
		return err
	}
	e.emitMovReg(armX0, armXZR)
	e.emitMovImm(armX1, threadStackBytes)
	e.emitMovImm(armX2, mmapProt)
	e.emitMovImm(3, mmapFlags)
	e.emitMovImm(4, ^uint64(0))
	e.emitMovReg(5, armXZR)
	e.emitMovImm(armX8, 222) // mmap
	e.emitWord(armSVC)
	fail, parent := e.newLocalLabel(), e.newLocalLabel()
	e.emitWord(0xb140041f) // cmn x0, #4096
	e.emitBCond(0x2, fail) // b.hs fail: −4095..−1 is an error
	e.emitMovImm(armX16, threadStackBytes-16)
	e.emitAddReg(armX1, armX0, armX16) // child stack top, the task below it
	if err := e.emitStoreReg(armX9, armX1, 0); err != nil {
		return err
	}
	e.emitMovImm(armX0, cloneFlags)
	e.emitMovReg(armX2, armX9) // parent_tid
	e.emitMovReg(3, armXZR)    // tls
	e.emitMovReg(4, armX9)     // child_tid
	e.emitMovImm(armX8, 220)   // clone
	e.emitWord(armSVC)
	e.emitWord(0xb140041f) // cmn x0, #4096
	e.emitBCond(0x2, fail) // b.hs fail: clone failed
	e.emitCBNZ(armX0, parent, true)
	// Child: sp is the new stack, [sp] the task.
	e.threadAltStack()
	e.mapArena()
	if err := e.emitLoadReg(armX9, armSP, 0); err != nil {
		return err
	}
	if err := e.emitLoadReg(armX0, armX9, 16); err != nil {
		return err
	}
	if err := e.emitLoadReg(armX1, armX9, 24); err != nil {
		return err
	}
	e.emitBL(inst.Target)
	if err := e.emitLoadReg(armX9, armSP, 0); err != nil {
		return err
	}
	if err := e.emitStoreReg(armX0, armX9, 8); err != nil {
		return err
	}
	e.emitMovReg(armX0, armXZR)
	e.emitMovImm(armX8, genericExit)
	e.emitWord(armSVC)
	e.labels[fail] = len(e.code)
	e.emitMovImm(armX0, allocTrapCode)
	e.emitMovImm(armX8, genericExitGroup)
	e.emitWord(armSVC)
	e.labels[parent] = len(e.code)
	return nil
}

// join waits with FUTEX_WAIT until the child's tid word is 0, then reads
// the result; the task stays in x9 across the system calls.
func (e *armEncoder) join(inst Inst, dst armOperand) error {
	task, err := armOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	if err := e.copy(armRegOperand(armX9), task); err != nil {
		return err
	}
	loop, done := e.newLocalLabel(), e.newLocalLabel()
	e.labels[loop] = len(e.code)
	e.emitWord(0x88dffc00 | armX9<<5 | armX2) // ldar w2, [x9]: acquire
	e.emitCBZ(armX2, done, false)
	e.emitMovReg(armX0, armX9)
	e.emitMovImm(armX1, futexWait)
	e.emitMovReg(3, armXZR)
	e.emitMovImm(armX8, 98) // futex
	e.emitWord(armSVC)
	e.emitB(loop)
	e.labels[done] = len(e.code)
	if err := e.emitLoadReg(armX16, armX9, 8); err != nil {
		return err
	}
	return e.copy(dst, armRegOperand(armX16))
}

// --- RISC-V ---

const (
	riscvAMO     = 0x2f
	riscvF3D     = 3
	riscvAqRl    = 3 // aq and rl bits of an AMO
	riscvOpFence = 0x0f
)

func (e *riscvEncoder) atomicAddress(inst Inst) error {
	base, err := riscvOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	index, err := riscvOperandOf(inst.Args[1])
	if err != nil {
		return err
	}
	if err := e.intoReg(base, riscvT0); err != nil {
		return err
	}
	if err := e.intoReg(index, riscvT1); err != nil {
		return err
	}
	e.addScaled(riscvT0, riscvT0, riscvT1) // t0 = base + index·8
	return nil
}

// fence emits fence pred, succ (bits: i o r w = 8 4 2 1).
func (e *riscvEncoder) fence(pred, succ uint32) {
	e.emitWord(pred<<24 | succ<<20 | riscvOpFence)
}

func (e *riscvEncoder) atomic(inst Inst) error {
	if err := e.atomicAddress(inst); err != nil {
		return err
	}
	value := func(i, reg int) error {
		op, err := riscvOperandOf(inst.Args[i])
		if err != nil {
			return err
		}
		return e.intoReg(op, reg)
	}
	const r, w = 2, 1
	amo := func(funct5, rs2, rs1, rd uint32) uint32 {
		return riscvRType(funct5<<2|riscvAqRl, rs2, rs1, riscvF3D, rd, riscvAMO)
	}
	switch inst.Target {
	case atomicGet:
		e.fence(r|w, r|w)
		e.emitWord(riscvIType(0, riscvT0, riscvF3LD, riscvT1, riscvOpLoad))
		e.fence(r, r|w)
	case atomicSet:
		if err := value(2, riscvT1); err != nil {
			return err
		}
		e.fence(r|w, w)
		e.emitWord(riscvSType(0, riscvT1, riscvT0, riscvF3SD, riscvOpStore))
		e.fence(r|w, r|w) // a later seq_cst load may not pass the store
		return nil
	case atomicAdd:
		if err := value(2, riscvT2); err != nil {
			return err
		}
		e.emitWord(amo(0x00, riscvT2, riscvT0, riscvT1)) // amoadd.d.aqrl t1, t2, (t0)
	case atomicCAS:
		// A retry rereads both operands, so they move (as one parallel
		// copy) into t2 and t4, which nothing else in the loop writes;
		// the store-conditional status goes to t3.
		expected, err := riscvOperandOf(inst.Args[2])
		if err != nil {
			return err
		}
		v, err := riscvOperandOf(inst.Args[3])
		if err != nil {
			return err
		}
		if err := e.parallelMove([]riscvMove{{dst: riscvReg(riscvT2), src: expected}, {dst: riscvReg(riscvT4), src: v}}); err != nil {
			return err
		}
		loop := len(e.code)
		e.emitWord(amo(0x02, 0, riscvT0, riscvT1)) // lr.d.aqrl t1, (t0)
		ne := len(e.code)
		e.emitWord(riscvBType(0, riscvT2, riscvT1, riscvF3BNE, riscvOpBranch))
		e.emitWord(riscvRType(0x03<<2|1, riscvT4, riscvT0, riscvF3D, riscvT3, riscvAMO)) // sc.d.rl t3, t4, (t0)
		back := len(e.code)
		e.emitWord(riscvBType(0, riscvZero, riscvT3, riscvF3BNE, riscvOpBranch)) // retry when it failed
		e.patchLocalBranch(back, loop)
		e.patchLocalBranch(ne, len(e.code))
	default:
		return fmt.Errorf("unknown atomic %q", inst.Target)
	}
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	return e.store(dst, riscvT1, riscvT2)
}

// spawn maps the child's stack, leaves the task pointer at its top and
// clones. The task lives in t3 in the parent (a spawn clobbers every
// caller-saved register) and at 0(sp) in the child.
func (e *riscvEncoder) spawn(inst Inst) error {
	task, err := riscvOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	if err := e.intoReg(task, riscvT3); err != nil {
		return err
	}
	e.loadImm(riscvA0, 0)
	e.loadImm(riscvA1, threadStackBytes)
	e.loadImm(riscvA2, mmapProt)
	e.loadImm(riscvA3, mmapFlags)
	e.loadImm(riscvA3+1, ^uint64(0))
	e.loadImm(riscvA3+2, 0)
	e.loadImm(riscvA7, genericMmap)
	e.emitWord(riscvEcall)
	e.loadImm(riscvT0, ^uint64(4095))
	failMap := len(e.code)
	e.emitWord(riscvBType(0, riscvT0, riscvA0, riscvF3BGEU, riscvOpBranch)) // bgeu a0, t0, fail
	e.loadImm(riscvT0, threadStackBytes-16)
	e.emitWord(riscvRType(0, riscvT0, riscvA0, riscvF3ADD, riscvA1, riscvOpOP)) // a1 = stack top, the task below it
	e.emitWord(riscvSType(0, riscvT3, riscvA1, riscvF3SD, riscvOpStore))        // sd t3, 0(a1)
	e.loadImm(riscvA0, cloneFlags)
	e.emitWord(riscvIType(0, riscvT3, riscvF3ADD, riscvA2, riscvOpOpImm))   // parent_tid
	e.loadImm(riscvA3, 0)                                                   // tls
	e.emitWord(riscvIType(0, riscvT3, riscvF3ADD, riscvA3+1, riscvOpOpImm)) // child_tid
	e.loadImm(riscvA7, 220)                                                 // clone
	e.emitWord(riscvEcall)
	failClone := len(e.code)
	e.emitWord(riscvBType(0, riscvZero, riscvA0, riscvF3BLT, riscvOpBranch)) // blt a0, zero, fail
	parent := len(e.code)
	e.emitWord(riscvBType(0, riscvZero, riscvA0, riscvF3BNE, riscvOpBranch)) // bne a0, zero, parent
	// Child: sp is the new stack, 0(sp) the task.
	e.threadAltStack()
	e.mapArena()
	e.emitWord(riscvIType(0, riscvSP, riscvF3LD, riscvT0, riscvOpLoad))
	e.emitWord(riscvIType(16, riscvT0, riscvF3LD, riscvA0, riscvOpLoad))
	e.emitWord(riscvIType(24, riscvT0, riscvF3LD, riscvA1, riscvOpLoad))
	at := len(e.code)
	e.emitWord(riscvUType(0, riscvRA, riscvOpAUIPC))
	e.emitWord(riscvIType(0, riscvRA, 0, riscvRA, riscvOpJALR))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchPCRel, at: at, target: inst.Target})
	e.emitWord(riscvIType(0, riscvSP, riscvF3LD, riscvT0, riscvOpLoad))
	e.emitWord(riscvSType(8, riscvA0, riscvT0, riscvF3SD, riscvOpStore))
	e.loadImm(riscvA0, 0)
	e.loadImm(riscvA7, genericExit)
	e.emitWord(riscvEcall)
	fail := len(e.code)
	e.loadImm(riscvA0, allocTrapCode)
	e.loadImm(riscvA7, genericExitGroup)
	e.emitWord(riscvEcall)
	e.patchLocalBranch(failMap, fail)
	e.patchLocalBranch(failClone, fail)
	e.patchLocalBranch(parent, len(e.code))
	return nil
}

func (e *riscvEncoder) join(inst Inst) error {
	task, err := riscvOperandOf(inst.Args[0])
	if err != nil {
		return err
	}
	if err := e.intoReg(task, riscvT3); err != nil {
		return err
	}
	loop := len(e.code)
	e.emitWord(riscvIType(0, riscvT3, riscvF3LW, riscvA2, riscvOpLoad)) // lw a2, 0(t3)
	e.fence(2, 3)                                                       // acquire
	done := len(e.code)
	e.emitWord(riscvBType(0, riscvZero, riscvA2, riscvF3BEQ, riscvOpBranch))
	e.emitWord(riscvIType(0, riscvT3, riscvF3ADD, riscvA0, riscvOpOpImm))
	e.loadImm(riscvA1, futexWait)
	e.loadImm(riscvA3, 0)
	e.loadImm(riscvA7, 98) // futex
	e.emitWord(riscvEcall)
	back := len(e.code)
	e.emitWord(riscvJType(0, riscvZero, riscvOpJAL))
	e.patchLocalJump(back, loop)
	e.patchLocalBranch(done, len(e.code))
	if inst.Dst.Kind == NoValue {
		return nil
	}
	e.emitWord(riscvIType(8, riscvT3, riscvF3LD, riscvT0, riscvOpLoad))
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	return e.store(dst, riscvT0, riscvT1)
}

// --- WebAssembly ---

// atomicAddress pushes the byte address of word index of base.
func (e *wasmEncoder) atomicAddress(inst Inst) error {
	return e.address(inst.Args[0], inst.Args[1])
}

func (e *wasmEncoder) atomic(inst Inst) error {
	op := func(code uint32) {
		e.emit(0xfe)
		e.uleb(uint64(code))
		e.emit(0x03, 0x00) // align 8, offset 0
	}
	if err := e.atomicAddress(inst); err != nil {
		return err
	}
	for _, v := range inst.Args[2:] {
		if err := e.push(v); err != nil {
			return err
		}
	}
	switch inst.Target {
	case atomicGet:
		op(0x11) // i64.atomic.load
	case atomicSet:
		op(0x18) // i64.atomic.store
		return nil
	case atomicAdd:
		op(0x1f) // i64.atomic.rmw.add
	case atomicCAS:
		op(0x49) // i64.atomic.rmw.cmpxchg
	default:
		return fmt.Errorf("unknown atomic %q", inst.Target)
	}
	return e.localSet(inst.Dst)
}

// spawn runs the function to completion: WASI preview1 has no threads.
func (e *wasmEncoder) spawn(inst Inst) error {
	index, ok := e.funcIndices[inst.Target]
	if !ok {
		return fmt.Errorf("unresolved Wasm call %q", inst.Target)
	}
	if err := e.address(inst.Args[0], immediate(1)); err != nil {
		return err
	}
	for _, word := range []uint64{2, 3} {
		if err := e.address(inst.Args[0], immediate(word)); err != nil {
			return err
		}
		e.emit(0x29, 0x03, 0x00) // i64.load
	}
	e.emit(0x10)
	e.uleb(uint64(index))
	e.emit(0x37, 0x03, 0x00) // i64.store: the result
	return nil
}

func (e *wasmEncoder) join(inst Inst) error {
	if err := e.address(inst.Args[0], immediate(1)); err != nil {
		return err
	}
	e.emit(0x29, 0x03, 0x00) // i64.load
	return e.localSet(inst.Dst)
}
