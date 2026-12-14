package backend

import (
	"fmt"
	"sync"
)

// Programs leave with exit_group, which ends every thread (exit ends only
// the calling one, which is how a spawned thread finishes).
const (
	x86ExitGroup     = 231
	x86ExitThread    = 60
	genericExitGroup = 94 // AArch64 and RISC-V
	genericExit      = 93
)

// System calls (OpSys Target). Results are negative on failure; the
// failure values themselves are platform specific.
const (
	sysWrite = "write" // write(fd, address, bytes) → bytes written
	sysRead  = "read"  // read(fd, address, bytes) → bytes read
	sysOpen  = "open"  // open(path address, path bytes) → fd; read-only, path NUL-terminated
	sysClose = "close" // close(fd) → 0
	// create(path address, path bytes) → fd: write-only, created or
	// truncated, mode 0644.
	sysCreate = "create"
	// mbind(start, bytes, node mask address): the Linux pages of
	// [start, start+bytes) prefer the nodes of the 64-bit mask, pages
	// already touched move there (MPOL_PREFERRED, MPOL_MF_MOVE).
	sysMbind = "mbind"
	// poll(pollfd address, timespec address): ppoll of one descriptor
	// with that timeout and no signal mask → the number ready.
	sysPoll = "poll"
)

// sysArity is the argument count of each system call.
var sysArity = map[string]int{sysWrite: 3, sysRead: 3, sysOpen: 2, sysClose: 1, sysCreate: 2, sysMbind: 3, sysPoll: 2}

// linuxSys is a Linux system call: its number and its register arguments,
// where a constant replaces an operand: Linux has no plain open on AArch64
// and RISC-V, so open is openat(AT_FDCWD, path, O_RDONLY, 0) everywhere.
type linuxSys struct {
	number uint64
	args   []sysArg
}

// sysArg is operand index operand of the OpSys, or the constant value when
// operand is -1.
type sysArg struct {
	operand int
	value   uint64
}

const atFDCWD = ^uint64(99) // -100

// linuxNumbers holds each system call's number on x86-64 and on the
// generic table AArch64 and RISC-V share.
var linuxNumbers = map[string][2]uint64{
	sysWrite: {1, 64}, sysRead: {0, 63}, sysOpen: {257, 56}, sysClose: {3, 57}, sysCreate: {257, 56},
	sysMbind: {237, 235}, sysPoll: {271, 73},
}

const (
	oCreateFlags = 0x241 // O_WRONLY | O_CREAT | O_TRUNC
	createMode   = 0o644
	// mbind's mode and flags, and its node-mask length in bits plus
	// the one the kernel drops (as libnuma passes it).
	mpolPreferred = 1
	mpolMFMove    = 2
	mbindMaxNode  = 65
	// ppoll's descriptor count and signal-set size (unused: no mask).
	pollOne        = 1
	pollSigsetSize = 8
)

func linuxSyscall(kind string, target Target) (linuxSys, error) {
	numbers, ok := linuxNumbers[kind]
	if !ok {
		return linuxSys{}, fmt.Errorf("backend: unknown system call %q", kind)
	}
	number := numbers[0]
	if target == AArch64 || target == RISCV64 {
		number = numbers[1]
	}
	op := func(i int) sysArg { return sysArg{operand: i} }
	constant := func(v uint64) sysArg { return sysArg{operand: -1, value: v} }
	args := []sysArg{op(0), op(1), op(2)}
	switch kind {
	case sysOpen:
		args = []sysArg{constant(atFDCWD), op(0), constant(0), constant(0)}
	case sysCreate:
		args = []sysArg{constant(atFDCWD), op(0), constant(oCreateFlags), constant(createMode)}
	case sysClose:
		args = []sysArg{op(0)}
	case sysMbind:
		args = []sysArg{op(0), op(1), constant(mpolPreferred), op(2), constant(mbindMaxNode), constant(mpolMFMove)}
	case sysPoll:
		args = []sysArg{op(0), constant(pollOne), op(1), constant(0), constant(pollSigsetSize)}
	}
	return linuxSys{number, args}, nil
}

// x86SysRegs are the Linux x86-64 system call argument registers.
var x86SysRegs = [...]int{x86RDI, x86RSI, x86RDX, x86R10, x86R8, x86R9}

// sys performs a Linux system call: operands move into their registers as
// one parallel copy, constants follow, and the result comes back in RAX.
// Freestanding code calls the startup object's hi_write instead (the
// only system call it has, see freestanding.go).
func (e *x86Encoder) sys(inst *Inst, dst x86Operand) error {
	if e.freestanding {
		moves := make([]x86Move, len(inst.Args))
		for i, arg := range inst.Args {
			src, err := e.operand(arg)
			if err != nil {
				return err
			}
			moves[i] = x86Move{dst: xreg(x86RegFile.argColor[i]), src: src}
		}
		e.parallelMove(moves)
		e.emit(0xe8) // call hi_write
		e.calls = append(e.calls, x86Patch{at: len(e.code), target: rtWrite})
		e.emit32(0)
		e.move(dst, xreg(x86RAX))
		return nil
	}
	call, err := linuxSyscall(inst.Target, X86_64)
	if err != nil {
		return err
	}
	var moves []x86Move
	for i, arg := range call.args {
		if arg.operand < 0 {
			continue
		}
		src, err := e.operand(inst.Args[arg.operand])
		if err != nil {
			return err
		}
		moves = append(moves, x86Move{dst: xreg(x86SysRegs[i]), src: src})
	}
	e.parallelMove(moves)
	for i, arg := range call.args {
		if arg.operand < 0 {
			e.loadImm(x86SysRegs[i], arg.value)
		}
	}
	e.loadImm(x86RAX, call.number)
	e.emit(0x0f, 0x05) // syscall
	e.move(dst, xreg(x86RAX))
	return nil
}

// sys performs a Linux system call on AArch64: operands move into x0–x5
// as one parallel copy (constants are part of it), the number goes to x8
// and the result comes back in x0.
func (e *armEncoder) sys(inst Inst, dst armOperand) error {
	if e.freestanding {
		// hi_write(fd, buffer, bytes), freestanding.go.
		moves := make([]armMove, len(inst.Args))
		for i, arg := range inst.Args {
			src, err := armOperandOf(arg)
			if err != nil {
				return err
			}
			moves[i] = armMove{dst: armRegOperand(armX0 + i), src: src}
		}
		if err := e.parallelMove(moves); err != nil {
			return err
		}
		e.emitBL(rtWrite)
		if dst.kind == armNone {
			return nil
		}
		return e.copy(dst, armRegOperand(armX0))
	}
	call, err := linuxSyscall(inst.Target, AArch64)
	if err != nil {
		return err
	}
	moves := make([]armMove, 0, len(call.args))
	for i, arg := range call.args {
		src := armImmOperand(arg.value)
		if arg.operand >= 0 {
			if src, err = armOperandOf(inst.Args[arg.operand]); err != nil {
				return err
			}
		}
		moves = append(moves, armMove{dst: armRegOperand(i), src: src})
	}
	if err := e.parallelMove(moves); err != nil {
		return err
	}
	e.emitMovImm(armX8, call.number)
	e.emitWord(armSVC)
	if dst.kind == armNone {
		return nil
	}
	return e.copy(dst, armRegOperand(armX0))
}

// sys performs a Linux system call on RISC-V: operands and constants move
// into a0–a5 as one parallel copy, the number goes to a7 and the result
// comes back in a0.
func (e *riscvEncoder) sys(inst Inst) error {
	if e.freestanding {
		// hi_write(fd, buffer, bytes), freestanding.go.
		moves := make([]riscvMove, len(inst.Args))
		for i, arg := range inst.Args {
			src, err := riscvOperandOf(arg)
			if err != nil {
				return err
			}
			moves[i] = riscvMove{dst: riscvReg(riscvA0 + i), src: src}
		}
		if err := e.parallelMove(moves); err != nil {
			return err
		}
		e.callSymbol(rtWrite)
		return e.sysResult(inst)
	}
	call, err := linuxSyscall(inst.Target, RISCV64)
	if err != nil {
		return err
	}
	moves := make([]riscvMove, 0, len(call.args))
	for i, arg := range call.args {
		src := riscvOperand{kind: riscvImmOperand, imm: arg.value}
		if arg.operand >= 0 {
			if src, err = riscvOperandOf(inst.Args[arg.operand]); err != nil {
				return err
			}
		}
		moves = append(moves, riscvMove{dst: riscvReg(riscvA0 + i), src: src})
	}
	if err := e.parallelMove(moves); err != nil {
		return err
	}
	e.loadImm(riscvA7, call.number)
	e.emitWord(riscvEcall)
	return e.sysResult(inst)
}

// sysResult moves a system call's result from a0 to its destination.
func (e *riscvEncoder) sysResult(inst Inst) error {
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	return e.store(dst, riscvA0, riscvT1)
}

// wasiImport is the WASI preview1 function behind an OpSys kind.
type wasiImport struct {
	kind   string
	name   string
	params []byte // value types; every function returns an i32 errno
}

// wasiImports lists the imports in module order.
var wasiImports = []wasiImport{
	{sysWrite, "fd_write", []byte{0x7f, 0x7f, 0x7f, 0x7f}},
	{sysRead, "fd_read", []byte{0x7f, 0x7f, 0x7f, 0x7f}},
	{sysOpen, "path_open", []byte{0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7e, 0x7e, 0x7f, 0x7f}},
	{sysClose, "fd_close", []byte{0x7f}},
	{wasiArgsSizes, "args_sizes_get", []byte{0x7f, 0x7f}},
	{wasiArgs, "args_get", []byte{0x7f, 0x7f}},
}

// The argument vector's WASI functions (OpArgv) share the import
// table with the system calls under these kinds.
const (
	wasiArgsSizes = "args_sizes_get"
	wasiArgs      = "args_get"
)

// wasiImportFor maps a system call kind to the WASI function behind it
// (create shares path_open with open).
func wasiImportFor(kind string) string {
	if kind == sysCreate {
		return sysOpen
	}
	return kind
}

const (
	// wasiPreopen is the first preopened directory, against which open
	// resolves relative paths.
	wasiPreopen = 3
	// wasiRightsRead are the rights open requests: fd_read and fd_seek;
	// wasiRightsWrite those create requests: fd_write.
	wasiRightsRead  = 0x6
	wasiRightsWrite = 0x40
	// wasiCreateTrunc are path_open's oflags for create: creat | trunc.
	wasiCreateTrunc = 0x9
	// wasiScratch is the space for iovecs and result words: above the
	// arena limit (at the arena pointer) in an allocating wasm32 module,
	// at the end of the constant pool in one without the arena, and at
	// address 0 of the WASI window on wasm64.
	wasiScratch = 16
	// wasiWindowMax bounds the bytes one wasm64 read or write moves
	// through the window: a larger request is a short read or write.
	wasiWindowMax = 1 << 30
)

// sys calls the WASI function for an OpSys. The result is the WASI result
// on success and −errno on failure.
//
// WASI preview1 takes 32-bit pointers into the memory exported as
// "memory". On wasm32 that is the program's memory: iovecs and result
// words go in the scratch space and the buffers are used in place. On
// wasm64 it is the WASI window, memory 1 (a 32-bit memory beside the
// 64-bit program memory, exported as "heap"): the iovec and result words
// take its first 16 bytes and the buffer or path is copied between the
// memories with memory.copy (to the window before write and open, back
// after a successful read), the window growing to fit.
func (e *wasmEncoder) sys(inst Inst) error {
	index, ok := e.sysImports[wasiImportFor(inst.Target)]
	if !ok {
		return fmt.Errorf("unknown system call %q", inst.Target)
	}
	push32 := func(v Value) error {
		if err := e.push(v); err != nil {
			return err
		}
		e.emit(0xa7) // i32.wrap_i64
		return nil
	}
	// scratch pushes the i32 address of the scratch space and memarg
	// encodes the alignment, memory and offset of an access to it.
	scratch := func() {
		switch {
		case e.memory64:
			e.emit(0x41, 0x00)
		case e.heap:
			e.emit(0x23, 0x00, 0xa7) // arena pointer as i32
		default:
			e.emit(0x41)
			e.body = appendWasmSLEB(e.body, e.scratchBase)
		}
	}
	memarg := func(align, offset uint64) {
		if e.memory64 {
			e.uleb(align | 0x40) // memory index follows
			e.uleb(wasiWindow)
		} else {
			e.uleb(align)
		}
		e.uleb(offset)
	}
	// The buffer (or path) is Args[a] with length Args[a+1]. On wasm64
	// window sets the local n to min(length, wasiWindowMax), grows the
	// window to fit and, when in is set, copies the buffer into it at
	// wasiScratch; address and length then push the buffer as WASI sees
	// it.
	n := uint64(e.i32Locals)
	window := func(a int, in bool) error {
		if !e.memory64 {
			return nil
		}
		for _, v := range []Value{inst.Args[a+1], immediate(wasiWindowMax), inst.Args[a+1]} {
			if err := e.push(v); err != nil {
				return err
			}
		}
		e.iconst(wasiWindowMax)
		e.emit(0x54, 0x1b, 0xa7, 0x21) // i64.lt_u; select; i32.wrap_i64; local.set n
		e.uleb(n)
		e.growWindow()
		if in {
			e.emit(0x41, wasiScratch)
			if err := e.push(inst.Args[a]); err != nil {
				return err
			}
			e.emit(0x20) // local.get n
			e.uleb(n)
			e.emit(0xfc, 0x0a, wasiWindow, 0x00) // memory.copy window ← heap
		}
		return nil
	}
	address := func(a int) error {
		if e.memory64 {
			e.emit(0x41, wasiScratch)
			return nil
		}
		return push32(inst.Args[a])
	}
	length := func(a int) error {
		if e.memory64 {
			e.emit(0x20) // local.get n
			e.uleb(n)
			return nil
		}
		return push32(inst.Args[a+1])
	}
	result := -1 // offset of the result word at the scratch space
	switch inst.Target {
	case sysWrite, sysRead:
		if err := window(1, inst.Target == sysWrite); err != nil {
			return err
		}
		// One iovec {buffer, length} at scratch, the count at scratch + 8.
		scratch()
		if err := address(1); err != nil {
			return err
		}
		e.emit(0x36) // i32.store
		memarg(2, 0)
		scratch()
		if err := length(1); err != nil {
			return err
		}
		e.emit(0x36) // i32.store
		memarg(2, 4)
		if err := push32(inst.Args[0]); err != nil {
			return err
		}
		scratch()
		e.emit(0x41, 0x01) // one iovec
		scratch()
		e.emit(0x41, 0x08, 0x6a)
		result = 8
	case sysOpen, sysCreate:
		if err := window(0, true); err != nil {
			return err
		}
		e.emit(0x41, wasiPreopen, 0x41, 0x01) // dirfd; lookup follows symlinks
		if err := address(0); err != nil {
			return err
		}
		if err := length(0); err != nil {
			return err
		}
		oflags, rights := uint64(0), uint64(wasiRightsRead)
		if inst.Target == sysCreate {
			oflags, rights = wasiCreateTrunc, wasiRightsWrite
		}
		e.emit(0x41, byte(oflags)) // oflags
		e.iconst(rights)
		e.iconst(rights)
		e.emit(0x41, 0x00) // fdflags
		scratch()
		e.emit(0x41, 0x08, 0x6a) // the opened fd at scratch + 8
		result = 8
	case sysClose:
		if err := push32(inst.Args[0]); err != nil {
			return err
		}
	}
	e.emit(0x10)
	e.uleb(uint64(index))
	copyBack := e.memory64 && inst.Target == sysRead
	if inst.Dst.Kind == NoValue && !copyBack {
		e.emit(0x1a) // drop the errno
		return nil
	}
	if inst.Dst.Kind == NoValue {
		e.emit(0x45, 0x04, 0x40) // i32.eqz; if: the read succeeded
	} else {
		e.emit(0xad) // i64.extend_i32_u
		if err := e.localSet(inst.Dst); err != nil {
			return err
		}
		if copyBack {
			if err := e.localGet(inst.Dst); err != nil {
				return err
			}
			e.emit(0x50, 0x04, 0x40) // i64.eqz; if: the read succeeded
		}
	}
	if copyBack {
		if err := e.push(inst.Args[1]); err != nil {
			return err
		}
		e.emit(0x41, wasiScratch)
		scratch()
		e.emit(0x28) // i32.load: the bytes read
		memarg(2, 8)
		e.emit(0xfc, 0x0a, 0x00, wasiWindow) // memory.copy heap ← window
		e.emit(0x0b)                         // end
	}
	if inst.Dst.Kind == NoValue {
		return nil
	}
	negErrno := func() error {
		e.iconst(0)
		if err := e.localGet(inst.Dst); err != nil {
			return err
		}
		e.emit(0x7d) // i64.sub
		return nil
	}
	if result < 0 {
		if err := negErrno(); err != nil {
			return err
		}
		return e.localSet(inst.Dst)
	}
	scratch()
	e.emit(0x35) // i64.load32_u
	memarg(2, uint64(result))
	if err := negErrno(); err != nil {
		return err
	}
	if err := e.localGet(inst.Dst); err != nil {
		return err
	}
	e.emit(0x50, 0x1b) // i64.eqz; select
	return e.localSet(inst.Dst)
}

// wasiWindow is the memory index of the wasm64 WASI window.
const wasiWindow = 1

// growWindow grows the WASI window until wasiScratch plus the i32 local
// n bytes fit (e.i32Locals is n, the next local scratch); proc_exit
// with allocTrapCode when the engine refuses.
func (e *wasmEncoder) growWindow() {
	n, c := uint64(e.i32Locals), uint64(e.i32Locals+1)
	e.emit(0x20) // local.get n
	e.uleb(n)
	e.emit(0x41, wasiScratch, 0x6a) // i32.add
	e.emit(0x3f, wasiWindow)        // memory.size
	e.emit(0x41, 0x10, 0x74, 0x6b)  // i32.shl 16; i32.sub: missing bytes
	e.emit(0x22)                    // local.tee c
	e.uleb(c)
	e.emit(0x41, 0x00, 0x4a, 0x04, 0x40) // i32.gt_s; if
	e.emit(0x20)
	e.uleb(c)
	e.emit(0x41)
	e.body = appendWasmSLEB(e.body, 0xffff)
	e.emit(0x6a, 0x41, 0x10, 0x76)       // i32.add; i32.shr_u 16: pages
	e.emit(0x40, wasiWindow)             // memory.grow
	e.emit(0x41, 0x7f, 0x46, 0x04, 0x40) // i32.const -1; i32.eq; if
	e.emit(0x41)
	e.body = appendWasmSLEB(e.body, allocTrapCode)
	e.emit(0x10, 0x00, 0x00, 0x0b, 0x0b) // call proc_exit; unreachable; end; end
}

// Linux generic system call numbers and flags shared by AArch64 and
// RISC-V for the stack guard (see installStackGuard in encode.go).
const (
	genericSigaltstack = 132
	genericRtSigaction = 134
	genericMmap        = 222
	saOnStack          = 0x08000000
	sigsetBytes        = 8
)

// --- AArch64 stack guard ---
//
// The sequences use only relative branches inside themselves, so their
// words do not depend on where they are placed; the lifter recognizes the
// entry's guard by comparing words (armStackGuardWords).

// armBCondAt patches the b.cond at word at to branch to word target.
func (e *armEncoder) armBCondAt(at, target int, cond uint32) {
	e.code[at] = 0x54000000 | uint32(target-at)&0x7ffff<<5 | cond
}

// mapAltStack maps an alternate signal stack of altStackBytes (exit 71
// when refused) and makes it the calling thread's signal stack. It
// clobbers x0–x5, x8 and x16 and leaves sp as it was.
func (e *armEncoder) mapAltStack() {
	e.emitMovReg(armX0, armXZR)
	e.emitMovImm(armX1, altStackBytes)
	e.emitMovImm(armX2, mmapProt)
	e.emitMovImm(3, mmapAnonFlags)
	e.emitMovImm(4, ^uint64(0))
	e.emitMovReg(5, armXZR)
	e.emitMovImm(armX8, genericMmap)
	e.emitWord(armSVC)
	e.emitWord(0xb140041f) // cmn x0, #4096: carry clear for addresses
	skip := len(e.code)
	e.emitWord(0) // b.cc mapped
	e.emitMovImm(armX0, allocTrapCode)
	e.emitMovImm(armX8, genericExitGroup)
	e.emitWord(armSVC)
	e.armBCondAt(skip, len(e.code), 0x3)
	// stack_t {ss_sp, ss_flags, ss_size} below sp.
	e.emitWord(0xd10083ff) // sub sp, sp, #32
	e.emitWord(0xf90003e0) // str x0, [sp]
	e.emitWord(0xf90007ff) // str xzr, [sp, #8]
	e.emitMovImm(armX16, altStackBytes)
	e.emitWord(0xf9000bf0) // str x16, [sp, #16]
	e.emitWord(0x910003e0) // add x0, sp, #0
	e.emitMovReg(armX1, armXZR)
	e.emitMovImm(armX8, genericSigaltstack)
	e.emitWord(armSVC)
	e.emitWord(0x910083ff) // add sp, sp, #32
}

// installStackGuard emits the entry's stack guard: the handler (skipped),
// the alternate stack, and rt_sigaction for SIGSEGV and SIGBUS with
// SA_ONSTACK, the struct sigaction {handler, flags, restorer, mask} built
// below sp. Nothing is live yet.
func (e *armEncoder) installStackGuard() {
	e.code = append(e.code, armStackGuardWords()...)
}

// armStackGuardWords is the stack guard sequence (installStackGuard).
var armStackGuardWords = sync.OnceValue(func() []uint32 {
	e := &armEncoder{labels: map[string]int{}}
	e.emitWord(0) // b over the handler
	handler := len(e.code)
	e.emitMovImm(armX0, stackOverflowExitCode)
	e.emitMovImm(armX8, genericExitGroup)
	e.emitWord(armSVC)
	e.code[0] = 0x14000000 | uint32(len(e.code))
	e.mapAltStack()
	e.emitWord(0xd10083ff) // sub sp, sp, #32
	rel := uint32(handler-len(e.code)) * 4
	e.emitWord(0x10000000 | rel&3<<29 | rel>>2&0x7ffff<<5 | armX16) // adr x16, handler
	e.emitWord(0xf90003f0)                                          // str x16, [sp]
	e.emitMovImm(armX16, saOnStack)
	e.emitWord(0xf90007f0) // str x16, [sp, #8]
	e.emitWord(0xf9000bff) // str xzr, [sp, #16]: no restorer
	e.emitWord(0xf9000fff) // str xzr, [sp, #24]: empty mask
	e.emitWord(0x910003e1) // add x1, sp, #0
	e.emitMovReg(armX2, armXZR)
	e.emitMovImm(3, sigsetBytes)
	e.emitMovImm(armX8, genericRtSigaction)
	for _, sig := range []uint64{sigSEGV, sigBUS} {
		e.emitMovImm(armX0, sig)
		e.emitWord(armSVC)
	}
	e.emitWord(0x910083ff) // add sp, sp, #32
	return e.code
})

// threadAltStack gives a spawned thread its own alternate signal stack:
// clone with CLONE_VM clears the child's, and the handler is shared.
func (e *armEncoder) threadAltStack() { e.mapAltStack() }

// --- RISC-V stack guard ---

// mapAltStack maps an alternate signal stack of altStackBytes (exit 71
// when refused) and makes it the calling thread's signal stack. It
// clobbers a0–a5, a7 and t0 and leaves sp as it was.
func (e *riscvEncoder) mapAltStack() {
	e.loadImm(riscvA0, 0)
	e.loadImm(riscvA1, altStackBytes)
	e.loadImm(riscvA2, mmapProt)
	e.loadImm(riscvA3, mmapAnonFlags)
	e.loadImm(riscvA3+1, ^uint64(0))
	e.loadImm(riscvA3+2, 0)
	e.loadImm(riscvA7, genericMmap)
	e.emitWord(riscvEcall)
	e.loadImm(riscvT0, ^uint64(4095))
	ok := len(e.code)
	e.emitWord(riscvBType(0, riscvT0, riscvA0, riscvF3BLTU, riscvOpBranch)) // bltu a0, t0, mapped
	e.loadImm(riscvA0, allocTrapCode)
	e.loadImm(riscvA7, genericExitGroup)
	e.emitWord(riscvEcall)
	e.patchLocalBranch(ok, len(e.code))
	// stack_t {ss_sp, ss_flags, ss_size} below sp.
	e.adjustSP(-32)
	e.emitWord(riscvSType(0, riscvA0, riscvSP, riscvF3SD, riscvOpStore))
	e.emitWord(riscvSType(8, riscvZero, riscvSP, riscvF3SD, riscvOpStore))
	e.emitWord(riscvSType(16, riscvA1, riscvSP, riscvF3SD, riscvOpStore)) // a1 still holds the size
	e.emitWord(riscvIType(0, riscvSP, riscvF3ADD, riscvA0, riscvOpOpImm))
	e.loadImm(riscvA1, 0)
	e.loadImm(riscvA7, genericSigaltstack)
	e.emitWord(riscvEcall)
	e.adjustSP(32)
}

// installStackGuard emits the entry's stack guard (see the x86-64 one):
// the handler (skipped), the alternate stack, and rt_sigaction for
// SIGSEGV and SIGBUS with SA_ONSTACK; RISC-V's struct sigaction is
// {handler, flags, mask}. Nothing is live yet.
func (e *riscvEncoder) installStackGuard() {
	e.code = append(e.code, riscvStackGuardBytes()...)
}

// riscvStackGuardBytes is the stack guard sequence: position independent,
// so the lifter recognizes it by its bytes.
var riscvStackGuardBytes = sync.OnceValue(func() []byte {
	e := &riscvEncoder{labels: map[string]int{}}
	over := len(e.code)
	e.emitWord(riscvJType(0, riscvZero, riscvOpJAL))
	handler := len(e.code)
	e.loadImm(riscvA0, stackOverflowExitCode)
	e.loadImm(riscvA7, genericExitGroup)
	e.emitWord(riscvEcall)
	e.patchLocalJump(over, len(e.code))
	e.mapAltStack()
	e.adjustSP(-32)
	rel := handler - len(e.code)
	e.emitWord(riscvUType(uint32((rel+0x800)>>12), riscvT0, riscvOpAUIPC)) // auipc t0, %hi(handler)
	e.emitWord(riscvIType(uint32(rel)&0xfff, riscvT0, riscvF3ADD, riscvT0, riscvOpOpImm))
	e.emitWord(riscvSType(0, riscvT0, riscvSP, riscvF3SD, riscvOpStore))
	e.loadImm(riscvT0, saOnStack)
	e.emitWord(riscvSType(8, riscvT0, riscvSP, riscvF3SD, riscvOpStore))
	e.emitWord(riscvSType(16, riscvZero, riscvSP, riscvF3SD, riscvOpStore)) // empty mask
	e.emitWord(riscvIType(0, riscvSP, riscvF3ADD, riscvA1, riscvOpOpImm))
	e.loadImm(riscvA2, 0)
	e.loadImm(riscvA3, sigsetBytes)
	e.loadImm(riscvA7, genericRtSigaction)
	for _, sig := range []uint64{sigSEGV, sigBUS} {
		e.loadImm(riscvA0, sig)
		e.emitWord(riscvEcall)
	}
	e.adjustSP(32)
	return e.code
})

// threadAltStack gives a spawned thread its own alternate signal stack.
func (e *riscvEncoder) threadAltStack() { e.mapAltStack() }
