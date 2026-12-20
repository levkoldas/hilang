package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
)

// Threads and sequentially consistent atomics.
//
// In a program that links C code (Options.CRuntime) every thread needs a
// thread pointer of its own: C code reads its __thread variables and
// stack-protector canary through it, and HILANG keeps the thread's arena
// record there while C code runs (cffi.go). spawn then carves a TLS area
// laid out as the main thread's [__hi_tls_area, __hi_tls_area_end) from
// the top of the child's stack mapping (4 KiB aligned, the stack below
// it), copies the TLS image [__hi_tls_image, __hi_tls_image_end) to its
// block, and clones with CLONE_SETTLS at the area's thread pointer. On
// x86-64 it also writes the TCB's self pointer and copies the main
// thread's canary (AArch64 and RISC-V C code reads __stack_chk_guard).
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
// atomic instructions.
//
// Wasm under WASI preview1 has no threads: spawn runs the function to
// completion (the result is the same, since spawned work shares only
// atomically accessed words). wasm32-wasi-threads (FeatureThreads)
// follows the wasi-threads proposal: every thread is an instance of the
// module over one shared memory, which the module imports (env.memory),
// so globals — the arena pointer, limit and chunk base — are per thread,
// and so is the engine's stack, which holds every local and spill slot.
// The constant pool is a passive segment _start copies to address 0 and
// drops, since instantiating the module for a thread must leave the
// memory alone. spawn marks the task's tid word with the spawned function
// (wasmSpawnTargets) and calls wasi's thread-spawn with the task's
// address; the host instantiates the module and calls the export
// wasi_thread_start(tid, task), which takes a fresh arena chunk, runs the
// marked function on the closure and argument, stores the result, stores
// 0 to the tid word atomically and notifies it. join waits with
// memory.atomic.wait64 until the word is 0, then reads the result. A
// thread's arena is a chunk of the shared memory: growing it grows the
// memory, and when the new pages do not start at the chunk's end —
// another thread grew the memory since — the arena moves to them, its
// old chunk's rest abandoned. A heap reset to a mark below the chunk
// keeps the arena where it is, and regions keep a result that holds
// arena memory instead of evacuating it (evacuate.go regionExit).

const (
	atomicGet = "get"
	atomicSet = "set"
	atomicAdd = "add"
	atomicCAS = "cas"

	taskWords        = 4 // tid, result, closure, argument
	threadStackBytes = 8 << 20
	cloneFlags       = 0x100 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x40000 | 0x100000 | 0x200000 // VM FS FILES SIGHAND THREAD SYSVSEM PARENT_SETTID CHILD_CLEARTID
	futexWait        = 0
	cloneSetTLS      = 0x80000
)

// threadAreaSymbols are the linker's symbols for the main thread's TLS
// area that spawn copies the layout of (link tlsAreaSize).
var threadAreaSymbols = []string{"__hi_tls_area", "__hi_tls_area_end", "__hi_tls_block", "__hi_tls_tp", "__hi_tls_image", "__hi_tls_image_end"}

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
	flags := uint64(cloneFlags)
	if e.threadAreas {
		e.threadArea()
		flags |= cloneSetTLS
	}
	e.move(xreg(x86R10), xreg(x86RDX)) // child_tid
	e.loadImm(x86RDI, flags)
	if !e.threadAreas {
		e.loadImm(x86R8, 0) // tls
	}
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

// leaData emits lea r, [rip + sym] for a linker symbol.
func (e *x86Encoder) leaData(r int, sym string) {
	e.emit(rexByte(true, r, 0, 0), 0x8d, byte(r&7)<<3|0b101)
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: sym, data: true})
	e.emit32(0)
}

// threadArea makes the child's TLS area below the stack top in rsi:
// rsi becomes the area's (and the stack's) base, r8 its thread pointer.
// It uses rax, rcx and r8–r11; rdx (the task) survives.
func (e *x86Encoder) threadArea() {
	e.leaData(x86R9, "__hi_tls_area")
	e.leaData(x86RCX, "__hi_tls_area_end")
	e.emit(0x4c, 0x29, 0xc9)                         // sub rcx, r9: the area's size
	e.emit(0x48, 0x29, 0xce)                         // sub rsi, rcx
	e.emit(0x48, 0x81, 0xe6, 0x00, 0xf0, 0xff, 0xff) // and rsi, -4096
	e.leaData(x86R8, "__hi_tls_block")
	e.emit(0x4d, 0x29, 0xc8) // sub r8, r9
	e.emit(0x49, 0x01, 0xf0) // add r8, rsi: the child's block
	e.leaData(x86R10, "__hi_tls_image")
	e.leaData(x86R11, "__hi_tls_image_end")
	loop := len(e.code)
	e.emit(0x4d, 0x39, 0xda) // cmp r10, r11
	jae := len(e.code)
	e.emit(0x73, 0)
	e.emit(0x41, 0x0f, 0xb6, 0x02) // movzx eax, byte [r10]
	e.emit(0x41, 0x88, 0x00)       // mov [r8], al
	e.emit(0x49, 0xff, 0xc2)       // inc r10
	e.emit(0x49, 0xff, 0xc0)       // inc r8
	e.emit(0xeb, byte(int8(loop-(len(e.code)+2))))
	e.code[jae+1] = byte(len(e.code) - (jae + 2))
	e.leaData(x86R8, "__hi_tls_tp")
	e.emit(0x49, 0x8b, 0x40, 0x28) // mov rax, [r8+0x28]: the main thread's canary
	e.emit(0x4d, 0x29, 0xc8)       // sub r8, r9
	e.emit(0x49, 0x01, 0xf0)       // add r8, rsi: the child's thread pointer
	e.emit(0x4d, 0x89, 0x00)       // mov [r8], r8: the TCB's self pointer
	e.emit(0x49, 0x89, 0x40, 0x28) // mov [r8+0x28], rax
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
	flags := uint64(cloneFlags)
	if e.threadAreas {
		e.threadArea()
		flags |= cloneSetTLS
	} else {
		e.emitMovImm(armX16, threadStackBytes-16)
		e.emitAddReg(armX1, armX0, armX16) // child stack top, the task below it
	}
	if err := e.emitStoreReg(armX9, armX1, 0); err != nil {
		return err
	}
	e.emitMovImm(armX0, flags)
	e.emitMovReg(armX2, armX9) // parent_tid
	if !e.threadAreas {
		e.emitMovReg(3, armXZR) // tls
	}
	e.emitMovReg(4, armX9)   // child_tid
	e.emitMovImm(armX8, 220) // clone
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

// threadArea makes the child's TLS area at the top of the stack mapping
// at x0: x3 becomes its thread pointer and x1 the child's stack top (16
// bytes below the area, for the task). It uses x10–x16.
func (e *armEncoder) threadArea() {
	e.emitAddress(armX10, "__hi_tls_area")
	e.emitAddress(11, "__hi_tls_area_end")
	e.emitSubReg(11, 11, armX10) // the area's size
	e.emitMovImm(armX16, threadStackBytes)
	e.emitAddReg(armX1, armX0, armX16)
	e.emitSubReg(armX1, armX1, 11)
	e.emitWord(0x9274cc21) // and x1, x1, #~0xfff: the area's base
	e.emitAddress(12, "__hi_tls_block")
	e.emitSubReg(12, 12, armX10)
	e.emitAddReg(12, 12, armX1) // the child's block
	e.emitAddress(13, "__hi_tls_image")
	e.emitAddress(14, "__hi_tls_image_end")
	loop, done := e.newLocalLabel(), e.newLocalLabel()
	e.labels[loop] = len(e.code)
	e.emitCmp(13, 14)
	e.emitBCond(0x2, done) // b.hs done
	e.emitWord(0x384015af) // ldrb w15, [x13], #1
	e.emitWord(0x3800158f) // strb w15, [x12], #1
	e.emitB(loop)
	e.labels[done] = len(e.code)
	e.emitAddress(3, "__hi_tls_tp")
	e.emitSubReg(3, 3, armX10)
	e.emitAddReg(3, 3, armX1) // the child's thread pointer
	e.emitWord(0xd1004021)    // sub x1, x1, #16: the task's word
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
	flags := uint64(cloneFlags)
	if e.threadAreas {
		e.threadArea()
		flags |= cloneSetTLS
	} else {
		e.loadImm(riscvT0, threadStackBytes-16)
		e.emitWord(riscvRType(0, riscvT0, riscvA0, riscvF3ADD, riscvA1, riscvOpOP)) // a1 = stack top, the task below it
	}
	e.emitWord(riscvSType(0, riscvT3, riscvA1, riscvF3SD, riscvOpStore)) // sd t3, 0(a1)
	e.loadImm(riscvA0, flags)
	e.emitWord(riscvIType(0, riscvT3, riscvF3ADD, riscvA2, riscvOpOpImm)) // parent_tid
	if !e.threadAreas {
		e.loadImm(riscvA3, 0) // tls
	}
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

// threadArea makes the child's TLS area at the top of the stack mapping
// at a0: a3 becomes its thread pointer and a1 the child's stack top (16
// bytes below the area, for the task). It uses t0–t2 and t4–t6.
func (e *riscvEncoder) threadArea() {
	sub := func(rd, rs1, rs2 int) {
		e.emitWord(riscvRType(riscvF7SUB, uint32(rs2), uint32(rs1), riscvF3ADD, uint32(rd), riscvOpOP))
	}
	add := func(rd, rs1, rs2 int) {
		e.emitWord(riscvRType(0, uint32(rs2), uint32(rs1), riscvF3ADD, uint32(rd), riscvOpOP))
	}
	e.emitAddress(riscvT4, "__hi_tls_area")
	e.emitAddress(riscvT5, "__hi_tls_area_end")
	sub(riscvT5, riscvT5, riscvT4) // the area's size
	e.loadImm(riscvT0, threadStackBytes)
	add(riscvA1, riscvA0, riscvT0)
	sub(riscvA1, riscvA1, riscvT5)
	e.loadImm(riscvT0, ^uint64(4095))
	e.emitWord(riscvRType(0, riscvT0, riscvA1, riscvF3AND, riscvA1, riscvOpOP)) // the area's base
	e.emitAddress(riscvT6, "__hi_tls_block")
	sub(riscvT6, riscvT6, riscvT4)
	add(riscvT6, riscvT6, riscvA1) // the child's block
	e.emitAddress(riscvT1, "__hi_tls_image")
	e.emitAddress(riscvT2, "__hi_tls_image_end")
	loop := len(e.code)
	exit := len(e.code)
	e.emitWord(riscvBType(0, riscvT2, riscvT1, riscvF3BGEU, riscvOpBranch)) // bgeu t1, t2, done
	e.emitWord(riscvIType(0, riscvT1, riscvF3LBU, riscvT0, riscvOpLoad))    // lbu t0, 0(t1)
	e.emitWord(riscvSType(0, riscvT0, riscvT6, riscvF3SB, riscvOpStore))    // sb t0, 0(t6)
	e.emitWord(riscvIType(1, riscvT1, riscvF3ADD, riscvT1, riscvOpOpImm))
	e.emitWord(riscvIType(1, riscvT6, riscvF3ADD, riscvT6, riscvOpOpImm))
	back := len(e.code)
	e.emitWord(riscvJType(0, riscvZero, riscvOpJAL))
	e.patchLocalJump(back, loop)
	e.patchLocalBranch(exit, len(e.code))
	e.emitAddress(riscvA3, "__hi_tls_tp")
	sub(riscvA3, riscvA3, riscvT4)
	add(riscvA3, riscvA3, riscvA1)                                                    // the child's thread pointer
	e.emitWord(riscvIType(uint32(0xff0), riscvA1, riscvF3ADD, riscvA1, riscvOpOpImm)) // addi a1, a1, -16: the task's word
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

// spawn runs the function to completion under WASI preview1, which has
// no threads; on wasi-threads it starts a thread (spawnShared).
func (e *wasmEncoder) spawn(inst Inst) error {
	if e.threads {
		return e.spawnShared(inst)
	}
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
	if e.threads {
		// Wait until the thread stores 0 to the tid word: while it
		// holds the running mark v, wait64(word, v).
		e.emit(0x02, 0x40, 0x03, 0x40) // block; loop
		if err := e.address(inst.Args[0], immediate(0)); err != nil {
			return err
		}
		e.emit(0xfe, 0x11, 0x03, 0x00) // i64.atomic.load
		e.emit(0x50, 0x0d, 0x01)       // i64.eqz; br_if 1
		for range 2 {
			if err := e.address(inst.Args[0], immediate(0)); err != nil {
				return err
			}
		}
		e.emit(0xfe, 0x11, 0x03, 0x00) // i64.atomic.load: expected
		e.iconst(^uint64(0))           // no timeout
		e.emit(0xfe, 0x02, 0x03, 0x00) // memory.atomic.wait64
		e.emit(0x1a, 0x0c, 0x00)       // drop; br 0
		e.emit(0x0b, 0x0b)             // end loop; end block
	}
	if err := e.address(inst.Args[0], immediate(1)); err != nil {
		return err
	}
	e.emit(0x29, 0x03, 0x00) // i64.load
	return e.localSet(inst.Dst)
}

// --- WebAssembly threads (FeatureThreads) ---

const (
	// wasmThreadStart is the export a wasi-threads host calls in a new
	// thread's instance: wasi_thread_start(tid, start argument).
	wasmThreadStart = "wasi_thread_start"
	// wasiThreadSpawn is the kind of wasi's thread-spawn(start argument)
	// → tid (negative on failure) among a module's imports.
	wasiThreadSpawn = "thread-spawn"
	// threadChunkPages is the least a thread's arena grows by: a chunk
	// of 4 MiB, as the main thread's first.
	threadChunkPages = arenaBytes >> 16
	// wasmMaxPages is the shared memory's maximum: 4 GiB, all of wasm32.
	wasmMaxPages = 1 << 16
)

var wasiThreadSpawnImport = wasiImport{wasiThreadSpawn, "thread-spawn", []byte{0x7f}}

// wasmThreadGlobals reports whether m is a wasi-threads module and the
// index of its global holding the arena chunk's start: after the arena
// pointer, the limit and the profile counters' address.
func wasmThreadGlobals(m *Module) (bool, uint32) {
	base := uint32(2)
	if m.profileBytes > 0 {
		base = 3
	}
	return m.CPU.Has(FeatureThreads), base
}

// wasmSpawnTargets lists the functions funcs spawn, sorted: a task's tid
// word holds 1 + the index of its function here while it runs, which
// wasi_thread_start dispatches on.
func wasmSpawnTargets(funcs []Function) []string {
	var out []string
	for fi := range funcs {
		for bi := range funcs[fi].Blocks {
			for _, inst := range funcs[fi].Blocks[bi].Insts {
				if inst.Op == OpSpawn && !slices.Contains(out, inst.Target) {
					out = append(out, inst.Target)
				}
			}
		}
	}
	slices.Sort(out)
	return out
}

// localOp emits the local or global instruction op of index n.
func (e *wasmEncoder) localOp(op byte, n uint32) {
	e.emit(op)
	e.uleb(uint64(n))
}

// growShared emits the growth of a threaded arena by the pages (an i64)
// on the stack, inside the branch taken when the arena lacks room: the
// shared memory grows by those pages or threadChunkPages, whichever is
// more; when the new pages do not start at the chunk's end (the limit
// plus the WASI scratch space), another thread grew the memory since,
// and the arena and its chunk move to them. The limit becomes the new
// pages' end less the scratch space. proc_exit(71) when the engine
// refuses, after the pending output.
func (e *wasmEncoder) growShared() {
	pages, old := e.grow, e.grow+1
	e.localOp(0x22, pages) // local.tee
	e.iconst(threadChunkPages)
	e.localOp(0x20, pages)
	e.iconst(threadChunkPages)
	e.emit(0x56, 0x1b) // i64.gt_u; select: max(need, chunk)
	e.localOp(0x22, pages)
	e.emit(0xa7, 0x40, 0x00, 0xac) // i32.wrap_i64; memory.grow; i64.extend_i32_s
	e.localOp(0x22, old)
	e.iconst(^uint64(0))
	e.emit(0x51, 0x04, 0x40) // i64.eq; if
	if flush, ok := e.funcIndices[rtFlush]; ok && e.flush {
		e.emit(0x10) // call hi%flush: the pending output first
		e.uleb(uint64(flush))
		e.emit(0x1a) // drop
	}
	e.emit(0x41)
	e.body = appendWasmSLEB(e.body, allocTrapCode)
	e.emit(0x10, 0x00, 0x00, 0x0b) // call proc_exit; unreachable; end
	e.localOp(0x20, old)
	e.iconst(16)
	e.emit(0x86)       // i64.shl: the new pages' address
	e.emit(0x23, 0x01) // global.get limit
	e.iconst(wasiScratch)
	e.emit(0x7c)             // i64.add: the chunk's end
	e.emit(0x52, 0x04, 0x40) // i64.ne; if
	for _, global := range []uint32{0, e.baseGlobal} {
		e.localOp(0x20, old)
		e.iconst(16)
		e.emit(0x86)
		e.localOp(0x24, global) // the arena and its chunk start there
	}
	e.emit(0x0b) // end
	e.localOp(0x20, old)
	e.localOp(0x20, pages)
	e.emit(0x7c) // i64.add
	e.iconst(16)
	e.emit(0x86)
	e.iconst(wasiScratch)
	e.emit(0x7d, 0x24, 0x01) // i64.sub; global.set limit
}

// allocShared allocates inst.A words from a threaded arena: when they
// exceed (limit − pointer)/8 the arena grows (growShared) by the pages of
// the words and the scratch space, ⌈(8·words + 16)/65536⌉ = (words +
// 8193) >> 13 with words capped at 2^30 (more than 4 GiB: the growth
// fails).
func (e *wasmEncoder) allocShared(inst Inst) error {
	e.emit(0x23, 0x01, 0x23, 0x00, 0x7d) // limit − pointer
	e.iconst(3)
	e.emit(0x88) // i64.shr_u
	if err := e.push(inst.A); err != nil {
		return err
	}
	e.emit(0x54, 0x04, 0x40) // i64.lt_u: remaining < words; if
	for range 2 {
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.iconst(1 << 30)
	}
	e.emit(0x54, 0x1b) // i64.lt_u; select: min(words, 2^30)
	e.iconst(8193)
	e.emit(0x7c) // i64.add
	e.iconst(13)
	e.emit(0x88) // i64.shr_u
	e.growShared()
	e.emit(0x0b)                   // end
	e.emit(0x23, 0x00, 0x23, 0x00) // old pointer, twice
	if err := e.push(inst.A); err != nil {
		return err
	}
	e.iconst(3)
	e.emit(0x86, 0x7c)          // i64.shl; i64.add
	e.emit(0x24, 0x00)          // global.set pointer
	return e.localSet(inst.Dst) // dst = old pointer
}

// resetShared resets a threaded arena to the mark inst.A when the mark
// lies in the arena's chunk; a mark below it was taken before the arena
// moved to a fresh chunk, and the arena stays where it is.
func (e *wasmEncoder) resetShared(inst Inst) error {
	if err := e.push(inst.A); err != nil {
		return err
	}
	e.localOp(0x23, e.baseGlobal)
	e.emit(0x5a, 0x04, 0x40) // i64.ge_u; if
	if err := e.push(inst.A); err != nil {
		return err
	}
	e.emit(0x24, 0x00, 0x0b) // global.set pointer; end
	return nil
}

// spawnShared starts a thread for the task: its tid word becomes the
// running mark of the spawned function (wasmSpawnTargets), then
// thread-spawn(task) asks the host for a thread, which enters
// wasi_thread_start; proc_exit(71) when the host refuses.
func (e *wasmEncoder) spawnShared(inst Inst) error {
	mark := slices.Index(e.spawnTargets, inst.Target) + 1
	if mark == 0 {
		return fmt.Errorf("spawn of %q, which wasi_thread_start does not run", inst.Target)
	}
	spawn, ok := e.sysImports[wasiThreadSpawn]
	if !ok {
		return fmt.Errorf("spawn without the thread-spawn import")
	}
	if err := e.address(inst.Args[0], immediate(0)); err != nil {
		return err
	}
	e.iconst(uint64(mark))
	e.emit(0x37, 0x03, 0x00) // i64.store
	if err := e.address(inst.Args[0], immediate(0)); err != nil {
		return err
	}
	e.localOp(0x10, spawn)   // call thread-spawn
	e.emit(0x41, 0x00, 0x48) // i32.const 0; i32.lt_s
	e.emit(0x04, 0x40, 0x41) // if; i32.const
	e.body = appendWasmSLEB(e.body, allocTrapCode)
	e.emit(0x10, 0x00, 0x00, 0x0b) // call proc_exit; unreachable; end
	return nil
}

// wasmThreadStartBody is the code of wasi_thread_start(tid, task), local
// 2 the memory's old size: the thread's arena is a fresh chunk of
// threadChunkPages (proc_exit(71) when the memory cannot grow), then the
// task's result word gets f(closure, argument), f the spawn target its
// tid word marks, the tid word 0 (atomically) and its waiter a
// notification.
func wasmThreadStartBody(targets []string, indices map[string]uint32, baseGlobal uint32) ([]byte, error) {
	e := &wasmEncoder{}
	e.emit(0x01, 0x01, 0x7e) // one i64 local
	e.emit(0x41)
	e.body = appendWasmSLEB(e.body, threadChunkPages)
	e.emit(0x40, 0x00, 0xac) // memory.grow; i64.extend_i32_s
	e.localOp(0x22, 2)
	e.iconst(^uint64(0))
	e.emit(0x51, 0x04, 0x40, 0x41) // i64.eq; if; i32.const
	e.body = appendWasmSLEB(e.body, allocTrapCode)
	e.emit(0x10, 0x00, 0x00, 0x0b) // call proc_exit; unreachable; end
	for _, global := range []uint32{0, baseGlobal} {
		e.localOp(0x20, 2)
		e.iconst(16)
		e.emit(0x86) // i64.shl
		e.localOp(0x24, global)
	}
	e.localOp(0x20, 2)
	e.iconst(threadChunkPages)
	e.emit(0x7c) // i64.add
	e.iconst(16)
	e.emit(0x86)
	e.iconst(wasiScratch)
	e.emit(0x7d, 0x24, 0x01) // i64.sub; global.set limit
	word := func(i int64) {
		e.localOp(0x20, 1)
		e.emit(0x41)
		e.body = appendWasmSLEB(e.body, 8*i)
		e.emit(0x6a) // i32.add
	}
	for k, target := range targets {
		index, ok := indices[target]
		if !ok {
			return nil, fmt.Errorf("backend: wasm: unresolved spawn target %q", target)
		}
		e.localOp(0x20, 1)
		e.emit(0x29, 0x03, 0x00) // i64.load: the tid word
		e.iconst(uint64(k + 1))
		e.emit(0x51, 0x04, 0x40) // i64.eq; if
		word(1)
		for _, i := range []int64{2, 3} {
			word(i)
			e.emit(0x29, 0x03, 0x00) // i64.load
		}
		e.localOp(0x10, index)
		e.emit(0x37, 0x03, 0x00, 0x0b) // i64.store: the result; end
	}
	e.localOp(0x20, 1)
	e.iconst(0)
	e.emit(0xfe, 0x18, 0x03, 0x00) // i64.atomic.store: done
	e.localOp(0x20, 1)
	e.emit(0x41, 0x01)             // i32.const 1: the joining thread
	e.emit(0xfe, 0x00, 0x02, 0x00) // memory.atomic.notify
	e.emit(0x1a, 0x0b)             // drop; end
	return e.body, nil
}
