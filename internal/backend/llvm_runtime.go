package backend

import (
	"fmt"
	"math"
	"math/bits"
	"strconv"
	"strings"
)

// The x86-64 runtime of the LLVM path (implementation.md §4.6): _start, the
// arena setup and the helpers translated MIR calls (the checked
// arithmetic, the divisions, the allocation and the exit), written once
// here as assembly. codegen places it in the IR as module assembly, and
// ValidateLLVMObject decodes the object llc assembled and checks every
// helper instruction by instruction against the same listing, as the
// custom backend's runtime is re-encoded (mclift_runtime.go): the
// helpers' semantics are the MIR operations they implement, and the
// lifter reads a call to one as that operation.

// rtLine is one runtime instruction: its assembly and its decoding as
// llvmDecodedText renders it. A label, when set, names the instruction
// for branches.
type rtLine struct {
	label, asm, want string
}

// rtFunc is one runtime function of the LLVM path.
type rtFunc struct {
	name   string
	global bool
	lines  []rtLine
}

// The runtime helpers and the MIR operations calls to them are.
const (
	llvmAddChecked = "hi.addck"
	llvmSubChecked = "hi.subck"
	llvmMulChecked = "hi.mulck"
	llvmDiv        = "hi.sdiv"
	llvmMod        = "hi.srem"
	llvmAlloc      = "hi.alloc"
	llvmExit       = "hi.exit"
	llvmSpawn      = "hi.spawn"
	llvmJoin       = "hi.join"
	llvmStart      = "hi.start"
	llvmEntry      = "hi.entry"
	// The runtime's data: the argument block's address, and the arena's
	// next free byte and end; in a module with threads (Module.Threads)
	// the main thread's arena record, the two words at %fs:0 and %fs:8
	// of each thread. A thread starts on LLVMSpawnHelper(i).
	llvmArgs      = "hi.args"
	llvmArenaPtr  = "hi.arena.ptr"
	llvmArenaEnd  = "hi.arena.end"
	llvmArena     = "hi.arena"
	llvmRodata    = "hi.rodata"
	llvmBSS       = "hi.bss"
	llvmStartProc = "_start"
)

// llvmHelperOps maps each helper a call reaches to the MIR operation it
// is: its operands in the first argument registers, its result in the
// result register.
var llvmHelperOps = map[string]Opcode{
	llvmAddChecked: OpAddChecked, llvmSubChecked: OpSubChecked, llvmMulChecked: OpMulChecked,
	llvmDiv: OpDiv, llvmMod: OpMod, llvmAlloc: OpAlloc,
}

// llvmRuntimeX86 is the x86-64 runtime of m: a trap first writes the
// pending output when m buffers it (flushBeforeTraps), as the custom
// backend's checked arithmetic and allocation do. In a module with
// threads every thread's arena pointer and end are the words at %fs:0
// and %fs:8: hi.start points the main thread's FS base at hi.arena, and
// hi.spawn gives each child a record of its own at the top of its stack
// mapping (CLONE_SETTLS), so threads allocate from arenas of their own
// as on the custom backend, whose arena registers are per thread.
// symbols maps each function to its object symbol (codegen.LLVMSymbols).
func llvmRuntimeX86(m *Module, symbols map[string]string) []rtFunc {
	flush := m.flushesOutput()
	threads := m.Threads()
	// The arena pointer and end as memory operands, as written and as
	// decoded.
	arenaPtr, arenaPtrWant := llvmArenaPtr+"(%rip)", llvmArenaPtr
	arenaEnd, arenaEndWant := llvmArenaEnd+"(%rip)", llvmArenaEnd
	if threads {
		arenaPtr, arenaPtrWant = "%fs:0", "%fs:"
		arenaEnd, arenaEndWant = "%fs:8", "%fs:0x8"
	}
	var fns []rtFunc
	var lines []rtLine
	label := ""
	ins := func(asm, want string) {
		lines = append(lines, rtLine{label: label, asm: asm, want: want})
		label = ""
	}
	end := func(name string, global bool) {
		fns = append(fns, rtFunc{name: name, global: global, lines: lines})
		lines = nil
	}
	exit := func(code int) {
		ins(fmt.Sprintf("movl $%d, %%edi", code), fmt.Sprintf("mov $%#x,%%edi", code))
		ins(fmt.Sprintf("movl $%d, %%eax", x86ExitGroup), fmt.Sprintf("mov $%#x,%%eax", x86ExitGroup))
		ins("syscall", "syscall")
	}
	// trap exits with code from a helper entered by a call: the push
	// aligns the stack for hi%flush.
	trap := func(name string, code int) {
		label = name
		if flush {
			ins("pushq %rax", "push %rax")
			ins(`callq "`+rtFlush+`"`, "call "+rtFlush)
		}
		exit(code)
	}

	ins("movq %rsp, %rdi", "mov %rsp,%rdi")
	ins("andq $-16, %rsp", "and $-0x10,%rsp")
	ins("callq "+llvmStart, "call "+llvmStart)
	ins("ud2", "ud2")
	end(llvmStartProc, true)

	// mapArena maps a thread's arena as the custom backend does
	// (mapArena): MAP_NORESERVE, halving the reservation (in size, a
	// callee-saved register) while the kernel refuses it, exit 71 below
	// the minimum; the pointer and end then go to the thread's record.
	mapArena := func(fn, size string) {
		mapLabel, mapped := ".L"+fn+".map", ".L"+fn+".mapped"
		ins(fmt.Sprintf("movabsq $%d, %%%s", arenaReserve, size), fmt.Sprintf("mov $%#x,%%%s", arenaReserve, size))
		label = mapLabel
		ins("movl $9, %eax", "mov $0x9,%eax")
		ins("xorl %edi, %edi", "xor %edi,%edi")
		ins("movq %"+size+", %rsi", "mov %"+size+",%rsi")
		ins(fmt.Sprintf("movl $%d, %%edx", mmapProt), fmt.Sprintf("mov $%#x,%%edx", mmapProt))
		ins(fmt.Sprintf("movl $%d, %%r10d", mmapFlags), fmt.Sprintf("mov $%#x,%%r10d", mmapFlags))
		ins("movq $-1, %r8", "mov $-0x1,%r8")
		ins("xorl %r9d, %r9d", "xor %r9d,%r9d")
		ins("syscall", "syscall")
		ins("cmpq $-4096, %rax", "cmp $-0x1000,%rax")
		ins("jbe "+mapped, "jbe "+mapped)
		ins("shrq %"+size, "shr %"+size)
		ins(fmt.Sprintf("cmpq $%d, %%%s", arenaMinimum, size), fmt.Sprintf("cmp $%#x,%%%s", arenaMinimum, size))
		ins("jae "+mapLabel, "jae "+mapLabel)
		exit(allocTrapCode)
		label = mapped
		ins("movq %rax, "+arenaPtr, "mov %rax,"+arenaPtrWant)
		ins("addq %"+size+", %rax", "add %"+size+",%rax")
		ins("movq %rax, "+arenaEnd, "mov %rax,"+arenaEndWant)
	}

	ins("pushq %rbx", "push %rbx")
	ins("movq %rdi, "+llvmArgs+"(%rip)", "mov %rdi,"+llvmArgs)
	if threads {
		// arch_prctl(ARCH_SET_FS, hi.arena): the main thread's record.
		ins("leaq "+llvmArena+"(%rip), %rsi", "lea "+llvmArena+",%rsi")
		ins(fmt.Sprintf("movl $%d, %%edi", archSetFS), fmt.Sprintf("mov $%#x,%%edi", archSetFS))
		ins(fmt.Sprintf("movl $%d, %%eax", x86ArchPrctl), fmt.Sprintf("mov $%#x,%%eax", x86ArchPrctl))
		ins("syscall", "syscall")
	}
	if m.Heap {
		mapArena(llvmStart, "rbx")
	}
	ins("callq "+llvmEntry, "call "+llvmEntry)
	ins("movq %rax, %rdi", "mov %rax,%rdi")
	ins(fmt.Sprintf("movl $%d, %%eax", x86ExitGroup), fmt.Sprintf("mov $%#x,%%eax", x86ExitGroup))
	ins("syscall", "syscall")
	end(llvmStart, false)

	ins(fmt.Sprintf("movl $%d, %%eax", x86ExitGroup), fmt.Sprintf("mov $%#x,%%eax", x86ExitGroup))
	ins("syscall", "syscall")
	end(llvmExit, false)

	for _, h := range []struct{ name, asm, want string }{
		{llvmAddChecked, "addq %rsi, %rax", "add %rsi,%rax"},
		{llvmSubChecked, "subq %rsi, %rax", "sub %rsi,%rax"},
		{llvmMulChecked, "imulq %rsi, %rax", "imul %rsi,%rax"},
	} {
		ovf := ".L" + h.name + ".ovf"
		ins("movq %rdi, %rax", "mov %rdi,%rax")
		ins(h.asm, h.want)
		ins("jo "+ovf, "jo "+ovf)
		ins("retq", "retq")
		trap(ovf, overflowExitCode)
		end(h.name, false)
	}

	for _, name := range []string{llvmDiv, llvmMod} {
		zero, ovf, ok := ".L"+name+".zero", ".L"+name+".ovf", ".L"+name+".ok"
		ins("testq %rsi, %rsi", "test %rsi,%rsi")
		ins("je "+zero, "je "+zero)
		ins("cmpq $-1, %rsi", "cmp $-0x1,%rsi")
		ins("jne "+ok, "jne "+ok)
		ins("movabsq $-9223372036854775808, %rax", "mov $-0x8000000000000000,%rax")
		ins("cmpq %rax, %rdi", "cmp %rax,%rdi")
		ins("je "+ovf, "je "+ovf)
		label = ok
		ins("movq %rdi, %rax", "mov %rdi,%rax")
		ins("cqto", "cqto")
		ins("idivq %rsi", "idiv %rsi")
		if name == llvmMod {
			ins("movq %rdx, %rax", "mov %rdx,%rax")
		}
		ins("retq", "retq")
		trap(zero, divZeroExitCode)
		trap(ovf, overflowExitCode)
		end(name, false)
	}

	full := ".Lhi.alloc.full"
	ins("movq "+arenaPtr+", %rax", "mov "+arenaPtrWant+",%rax")
	ins("movq "+arenaEnd+", %rdx", "mov "+arenaEndWant+",%rdx")
	ins("subq %rax, %rdx", "sub %rax,%rdx")
	ins("movq %rdi, %rcx", "mov %rdi,%rcx")
	ins("shrq $61, %rcx", "shr $0x3d,%rcx")
	ins("jne "+full, "jne "+full)
	ins("leaq (,%rdi,8), %rcx", "lea (,%rdi,8),%rcx")
	ins("cmpq %rdx, %rcx", "cmp %rdx,%rcx")
	ins("ja "+full, "ja "+full)
	ins("addq %rax, %rcx", "add %rax,%rcx")
	ins("movq %rcx, "+arenaPtr, "mov %rcx,"+arenaPtrWant)
	ins("retq", "retq")
	trap(full, allocTrapCode)
	end(llvmAlloc, false)
	if !threads {
		return fns
	}

	// LLVMSpawnHelper(i)(task) is OpSpawn of the i-th spawn target on
	// the task block
	// [tid, result, closure, argument] (concurrency.go): a stack
	// mapping whose top 16 bytes are the child's arena record (its FS
	// base) with the stack below, clone with the tid word as parent and
	// child tid, and in the child the arena, the call on the closure
	// and argument, the result store and the thread's exit; exit 71
	// when the mapping or the clone fails, as the custom backend's
	// spawn. The child's stack starts 32 bytes below the top: 16-byte
	// aligned at the call, with the word above it the stack-argument
	// area the tailcc callee frees on return.
	for i, target := range m.SpawnTargets() {
		helper := LLVMSpawnHelper(i)
		fail, parent := ".L"+helper+".fail", ".L"+helper+".parent"
		ins("pushq %rbx", "push %rbx")
		ins("movq %rdi, %rbx", "mov %rdi,%rbx")
		ins("xorl %edi, %edi", "xor %edi,%edi")
		ins(fmt.Sprintf("movl $%d, %%esi", threadStackBytes), fmt.Sprintf("mov $%#x,%%esi", threadStackBytes))
		ins(fmt.Sprintf("movl $%d, %%edx", mmapProt), fmt.Sprintf("mov $%#x,%%edx", mmapProt))
		ins(fmt.Sprintf("movl $%d, %%r10d", mmapFlags), fmt.Sprintf("mov $%#x,%%r10d", mmapFlags))
		ins("movq $-1, %r8", "mov $-0x1,%r8")
		ins("xorl %r9d, %r9d", "xor %r9d,%r9d")
		ins("movl $9, %eax", "mov $0x9,%eax")
		ins("syscall", "syscall")
		ins("cmpq $-4096, %rax", "cmp $-0x1000,%rax")
		ins("jae "+fail, "jae "+fail)
		ins(fmt.Sprintf("leaq %d(%%rax), %%rsi", threadStackBytes-32), fmt.Sprintf("lea %#x(%%rax),%%rsi", threadStackBytes-32))
		ins(fmt.Sprintf("leaq %d(%%rax), %%r8", threadStackBytes-16), fmt.Sprintf("lea %#x(%%rax),%%r8", threadStackBytes-16))
		ins("movq %rbx, %rdx", "mov %rbx,%rdx")
		ins("movq %rbx, %r10", "mov %rbx,%r10")
		ins(fmt.Sprintf("movl $%d, %%edi", cloneFlags|cloneSetTLS), fmt.Sprintf("mov $%#x,%%edi", cloneFlags|cloneSetTLS))
		ins("movl $56, %eax", "mov $0x38,%eax")
		ins("syscall", "syscall")
		ins("testq %rax, %rax", "test %rax,%rax")
		ins("js "+fail, "js "+fail)
		ins("jne "+parent, "jne "+parent)
		mapArena(helper, "r12")
		ins("movq 16(%rbx), %rdi", "mov 0x10(%rbx),%rdi")
		ins("movq 24(%rbx), %rsi", "mov 0x18(%rbx),%rsi")
		ins(`callq "`+symbols[target]+`"`, "call "+symbols[target])
		ins("movq %rax, 8(%rbx)", "mov %rax,0x8(%rbx)")
		ins("xorl %edi, %edi", "xor %edi,%edi")
		ins(fmt.Sprintf("movl $%d, %%eax", x86ExitThread), fmt.Sprintf("mov $%#x,%%eax", x86ExitThread))
		ins("syscall", "syscall")
		label = parent
		ins("popq %rbx", "pop %rbx")
		ins("retq", "retq")
		label = fail
		exit(allocTrapCode)
		end(helper, false)
	}

	// hi.join(task) is OpJoin: FUTEX_WAIT on the tid word while it is
	// not 0 (the kernel clears it and wakes the word when the child
	// exits), then the result word.
	wait, done := ".Lhi.join.wait", ".Lhi.join.done"
	label = wait
	ins("movl (%rdi), %edx", "mov (%rdi),%edx")
	ins("testl %edx, %edx", "test %edx,%edx")
	ins("je "+done, "je "+done)
	ins(fmt.Sprintf("movl $%d, %%esi", futexWait), fmt.Sprintf("mov $%#x,%%esi", futexWait))
	ins("xorl %r10d, %r10d", "xor %r10d,%r10d")
	ins("movl $202, %eax", "mov $0xca,%eax")
	ins("syscall", "syscall")
	ins("jmp "+wait, "jmp "+wait)
	label = done
	ins("movq 8(%rdi), %rax", "mov 0x8(%rdi),%rax")
	ins("retq", "retq")
	end(llvmJoin, false)
	return fns
}

// llvmRuntimeAArch64 is the AArch64 runtime of m, the x86-64 runtime's
// counterpart (llvmRuntimeX86) under the AAPCS64: helpers take their
// operands in x0 and x1 and return in x0, a system call's number is in
// x8 and the kernel returns in x0 (svc #0). A trap writes the pending
// output first when m buffers it. In a module with threads every
// thread's arena pointer and end are the two words at its thread
// pointer (TPIDR_EL0): hi.start points the main thread's at hi.arena,
// and hi.spawn gives each child a record of its own at the top of its
// stack mapping (CLONE_SETTLS). A want names a data symbol's page,
// :lo12: offset in an add and in a load or store as {page:S}, {lo12:S}
// and {mem:S}, which checkLLVMRuntimeAArch64 resolves in the object.
func llvmRuntimeAArch64(m *Module, symbols map[string]string) []rtFunc {
	flush := m.flushesOutput()
	threads := m.Threads()
	var fns []rtFunc
	var lines []rtLine
	label := ""
	ins := func(asm, want string) {
		lines = append(lines, rtLine{label: label, asm: asm, want: want})
		label = ""
	}
	end := func(name string, global bool) {
		fns = append(fns, rtFunc{name: name, global: global, lines: lines})
		lines = nil
	}
	exit := func(code int) {
		ins(fmt.Sprintf("mov x0, #%d", code), fmt.Sprintf("mov x0, #%#x", code))
		ins(fmt.Sprintf("mov x8, #%d", genericExitGroup), fmt.Sprintf("mov x8, #%#x", genericExitGroup))
		ins("svc #0", "svc #0x0")
	}
	// trap exits with code from a helper entered by a call, whose stack
	// pointer is 16-byte aligned for hi%flush.
	trap := func(name string, code int) {
		label = name
		if flush {
			ins(`bl "`+rtFlush+`"`, "bl "+rtFlush)
		}
		exit(code)
	}
	// page and lo12 address data symbol s: adrp, then the add or the
	// load or store with its :lo12: offset.
	page := func(reg, s string) {
		ins("adrp "+reg+", "+s, "adrp "+reg+", {page:"+s+"}")
	}

	ins("mov x0, sp", "mov x0, sp")
	ins("bl "+llvmStart, "bl "+llvmStart)
	ins("brk #0", "brk #0x0")
	end(llvmStartProc, true)

	// mapArena maps a thread's arena as the custom backend does
	// (mapArena): MAP_NORESERVE, halving the reservation (in size, a
	// callee-saved register) while the kernel refuses it, exit 71 below
	// the minimum; the pointer and end then go to the thread's record.
	mapArena := func(fn, size string) {
		mapLabel, mapped := ".L"+fn+".map", ".L"+fn+".mapped"
		ins(fmt.Sprintf("mov %s, #%d", size, arenaReserve), fmt.Sprintf("mov %s, #%#x", size, arenaReserve))
		label = mapLabel
		ins("mov x0, xzr", "mov x0, xzr")
		ins("mov x1, "+size, "mov x1, "+size)
		ins(fmt.Sprintf("mov x2, #%d", mmapProt), fmt.Sprintf("mov x2, #%#x", mmapProt))
		ins(fmt.Sprintf("mov x3, #%d", mmapFlags), fmt.Sprintf("mov x3, #%#x", mmapFlags))
		ins("mov x4, #-1", "mov x4, #0xffffffffffffffff")
		ins("mov x5, xzr", "mov x5, xzr")
		ins(fmt.Sprintf("mov x8, #%d", genericMmap), fmt.Sprintf("mov x8, #%#x", genericMmap))
		ins("svc #0", "svc #0x0")
		ins("cmn x0, #1, lsl #12", "cmn x0, #0x1, lsl #12")
		ins("b.ls "+mapped, "b.ls "+mapped)
		ins("lsr "+size+", "+size+", #1", "lsr "+size+", "+size+", #1")
		ins(fmt.Sprintf("cmp %s, #%d, lsl #12", size, arenaMinimum>>12), fmt.Sprintf("cmp %s, #%#x, lsl #12", size, arenaMinimum>>12))
		ins("b.hs "+mapLabel, "b.cs "+mapLabel)
		exit(allocTrapCode)
		label = mapped
		if threads {
			ins("mrs x9, tpidr_el0", "mrs x9, s3_3_c13_c0_2")
			ins("add x10, x0, "+size, "add x10, x0, "+size)
			ins("stp x0, x10, [x9]", "stp x0, x10, [x9]")
			return
		}
		page("x9", llvmArenaPtr)
		ins("str x0, [x9, :lo12:"+llvmArenaPtr+"]", "str x0, [x9{mem:"+llvmArenaPtr+"}]")
		ins("add x0, x0, "+size, "add x0, x0, "+size)
		page("x9", llvmArenaEnd)
		ins("str x0, [x9, :lo12:"+llvmArenaEnd+"]", "str x0, [x9{mem:"+llvmArenaEnd+"}]")
	}

	page("x8", llvmArgs)
	ins("str x0, [x8, :lo12:"+llvmArgs+"]", "str x0, [x8{mem:"+llvmArgs+"}]")
	if threads {
		page("x8", llvmArena)
		ins("add x8, x8, :lo12:"+llvmArena, "add x8, x8, #{lo12:"+llvmArena+"}")
		ins("msr tpidr_el0, x8", "msr s3_3_c13_c0_2, x8")
	}
	if m.Heap {
		mapArena(llvmStart, "x19")
	}
	ins("bl "+llvmEntry, "bl "+llvmEntry)
	ins(fmt.Sprintf("mov x8, #%d", genericExitGroup), fmt.Sprintf("mov x8, #%#x", genericExitGroup))
	ins("svc #0", "svc #0x0")
	end(llvmStart, false)

	ins(fmt.Sprintf("mov x8, #%d", genericExitGroup), fmt.Sprintf("mov x8, #%#x", genericExitGroup))
	ins("svc #0", "svc #0x0")
	end(llvmExit, false)

	for _, h := range []struct{ name, asm string }{
		{llvmAddChecked, "adds x0, x0, x1"},
		{llvmSubChecked, "subs x0, x0, x1"},
	} {
		ovf := ".L" + h.name + ".ovf"
		ins(h.asm, h.asm)
		ins("b.vs "+ovf, "b.vs "+ovf)
		ins("ret", "ret")
		trap(ovf, overflowExitCode)
		end(h.name, false)
	}
	// The product overflows exactly when its high word is not the sign
	// of its low word.
	ovf := ".L" + llvmMulChecked + ".ovf"
	ins("mul x8, x0, x1", "mul x8, x0, x1")
	ins("smulh x9, x0, x1", "smulh x9, x0, x1")
	ins("cmp x9, x8, asr #63", "cmp x9, x8, asr #63")
	ins("b.ne "+ovf, "b.ne "+ovf)
	ins("mov x0, x8", "mov x0, x8")
	ins("ret", "ret")
	trap(ovf, overflowExitCode)
	end(llvmMulChecked, false)

	for _, name := range []string{llvmDiv, llvmMod} {
		zero, ovf, ok := ".L"+name+".zero", ".L"+name+".ovf", ".L"+name+".ok"
		ins("cbz x1, "+zero, "cbz x1, "+zero)
		ins("cmn x1, #1", "cmn x1, #0x1")
		ins("b.ne "+ok, "b.ne "+ok)
		ins("mov x8, #-9223372036854775808", "mov x8, #0x8000000000000000")
		ins("cmp x0, x8", "cmp x0, x8")
		ins("b.eq "+ovf, "b.eq "+ovf)
		label = ok
		if name == llvmDiv {
			ins("sdiv x0, x0, x1", "sdiv x0, x0, x1")
		} else {
			ins("sdiv x8, x0, x1", "sdiv x8, x0, x1")
			ins("msub x0, x8, x1, x0", "msub x0, x8, x1, x0")
		}
		ins("ret", "ret")
		trap(zero, divZeroExitCode)
		trap(ovf, overflowExitCode)
		end(name, false)
	}

	full := ".Lhi.alloc.full"
	if threads {
		ins("mrs x9, tpidr_el0", "mrs x9, s3_3_c13_c0_2")
		ins("ldp x10, x11, [x9]", "ldp x10, x11, [x9]")
	} else {
		page("x9", llvmArenaPtr)
		ins("ldr x10, [x9, :lo12:"+llvmArenaPtr+"]", "ldr x10, [x9{mem:"+llvmArenaPtr+"}]")
		page("x11", llvmArenaEnd)
		ins("ldr x11, [x11, :lo12:"+llvmArenaEnd+"]", "ldr x11, [x11{mem:"+llvmArenaEnd+"}]")
	}
	ins("sub x11, x11, x10", "sub x11, x11, x10")
	ins("lsr x12, x0, #61", "lsr x12, x0, #61")
	ins("cbnz x12, "+full, "cbnz x12, "+full)
	ins("lsl x12, x0, #3", "lsl x12, x0, #3")
	ins("cmp x12, x11", "cmp x12, x11")
	ins("b.hi "+full, "b.hi "+full)
	ins("add x12, x10, x12", "add x12, x10, x12")
	if threads {
		ins("str x12, [x9]", "str x12, [x9]")
	} else {
		ins("str x12, [x9, :lo12:"+llvmArenaPtr+"]", "str x12, [x9{mem:"+llvmArenaPtr+"}]")
	}
	ins("mov x0, x10", "mov x0, x10")
	ins("ret", "ret")
	trap(full, allocTrapCode)
	end(llvmAlloc, false)
	if !threads {
		return fns
	}

	// LLVMSpawnHelper(i)(task) is OpSpawn of the i-th spawn target on
	// the task block [tid, result, closure, argument] (concurrency.go),
	// as on x86-64: a stack mapping whose top 16 bytes are the child's
	// arena record (its thread pointer) with the stack below, clone
	// (flags, stack, parent tid, tls, child tid) with the tid word as
	// both tids, and in the child the arena, the call on the closure
	// and argument, the result store and the thread's exit; exit 71
	// when the mapping or the clone fails. The task stays in x19, which
	// the child inherits; the child's stack starts 32 bytes below the
	// top, 16-byte aligned.
	flags := uint64(cloneFlags | cloneSetTLS)
	for i, target := range m.SpawnTargets() {
		helper := LLVMSpawnHelper(i)
		fail, parent := ".L"+helper+".fail", ".L"+helper+".parent"
		ins("stp x29, x30, [sp, #-32]!", "stp x29, x30, [sp,#-32]!")
		ins("stp x19, x20, [sp, #16]", "stp x19, x20, [sp,#16]")
		ins("mov x19, x0", "mov x19, x0")
		ins("mov x0, xzr", "mov x0, xzr")
		ins(fmt.Sprintf("mov x1, #%d", threadStackBytes), fmt.Sprintf("mov x1, #%#x", threadStackBytes))
		ins(fmt.Sprintf("mov x2, #%d", mmapProt), fmt.Sprintf("mov x2, #%#x", mmapProt))
		ins(fmt.Sprintf("mov x3, #%d", mmapFlags), fmt.Sprintf("mov x3, #%#x", mmapFlags))
		ins("mov x4, #-1", "mov x4, #0xffffffffffffffff")
		ins("mov x5, xzr", "mov x5, xzr")
		ins(fmt.Sprintf("mov x8, #%d", genericMmap), fmt.Sprintf("mov x8, #%#x", genericMmap))
		ins("svc #0", "svc #0x0")
		ins("cmn x0, #1, lsl #12", "cmn x0, #0x1, lsl #12")
		ins("b.hi "+fail, "b.hi "+fail)
		ins(fmt.Sprintf("add x1, x0, #%d, lsl #12", threadStackBytes>>12), fmt.Sprintf("add x1, x0, #%#x, lsl #12", threadStackBytes>>12))
		ins("sub x1, x1, #32", "sub x1, x1, #0x20")
		ins("add x3, x1, #16", "add x3, x1, #0x10")
		ins("mov x2, x19", "mov x2, x19")
		ins("mov x4, x19", "mov x4, x19")
		ins(fmt.Sprintf("mov x0, #%d", flags&0xffff), fmt.Sprintf("mov x0, #%#x", flags&0xffff))
		ins(fmt.Sprintf("movk x0, #%d, lsl #16", flags>>16), fmt.Sprintf("movk x0, #%#x, lsl #16", flags>>16))
		ins(fmt.Sprintf("mov x8, #%d", genericClone), fmt.Sprintf("mov x8, #%#x", genericClone))
		ins("svc #0", "svc #0x0")
		ins("cmn x0, #1, lsl #12", "cmn x0, #0x1, lsl #12")
		ins("b.hi "+fail, "b.hi "+fail)
		ins("cbnz x0, "+parent, "cbnz x0, "+parent)
		mapArena(helper, "x20")
		ins("ldp x0, x1, [x19, #16]", "ldp x0, x1, [x19,#16]")
		ins(`bl "`+symbols[target]+`"`, "bl "+symbols[target])
		ins("str x0, [x19, #8]", "str x0, [x19,#8]")
		ins("mov x0, xzr", "mov x0, xzr")
		ins(fmt.Sprintf("mov x8, #%d", genericExit), fmt.Sprintf("mov x8, #%#x", genericExit))
		ins("svc #0", "svc #0x0")
		label = parent
		ins("ldp x19, x20, [sp, #16]", "ldp x19, x20, [sp,#16]")
		ins("ldp x29, x30, [sp], #32", "ldp x29, x30, [sp],#32")
		ins("ret", "ret")
		label = fail
		exit(allocTrapCode)
		end(helper, false)
	}

	// hi.join(task) is OpJoin: FUTEX_WAIT on the tid word while it is
	// not 0 (the kernel clears it and wakes the word when the child
	// exits), then the result word. The acquiring load orders the
	// result's after the child's store of it.
	wait, done := ".Lhi.join.wait", ".Lhi.join.done"
	ins("mov x9, x0", "mov x9, x0")
	label = wait
	ins("ldar w2, [x9]", "ldar w2, [x9]")
	ins("cbz w2, "+done, "cbz w2, "+done)
	ins("mov x0, x9", "mov x0, x9")
	ins("mov x1, xzr", "mov x1, xzr")
	ins("mov x3, xzr", "mov x3, xzr")
	ins(fmt.Sprintf("mov x8, #%d", genericFutex), fmt.Sprintf("mov x8, #%#x", genericFutex))
	ins("svc #0", "svc #0x0")
	ins("b "+wait, "b "+wait)
	label = done
	ins("ldr x0, [x9, #8]", "ldr x0, [x9,#8]")
	ins("ret", "ret")
	end(llvmJoin, false)
	return fns
}

// llvmRuntimeRISCV is the RISC-V runtime of m, the x86-64 runtime's
// counterpart (llvmRuntimeX86) under the LP64D convention: helpers take
// their operands in a0 and a1 and return in a0, a system call's number
// is in a7 and the kernel returns in a0 (ecall), keeping every other
// register. A trap writes the pending output first when m buffers it.
// In a module with threads every thread's arena pointer and end are the
// two words at its thread pointer (tp): hi.start points the main
// thread's at hi.arena, and hi.spawn gives each child a record of its
// own at the top of its stack mapping (CLONE_SETTLS). The MIR functions
// the runtime calls (the entry aside) take uniform words of the uniform
// prototype (LLVMUniform), those beyond the eight argument registers in
// the caller's outgoing stack area, which the runtime reserves below
// the stack pointer before the call. Every instruction is uncompressed
// (.option norvc), and a data or code address is an auipc then the
// instruction completing it, whose want names the address's symbol as
// %pcrel_lo(S) (llvmDecodedTextRV).
func llvmRuntimeRISCV(m *Module, symbols map[string]string, uniform int) []rtFunc {
	flush := m.flushesOutput()
	threads := m.Threads()
	area := (8*max(0, uniform-8) + 15) &^ 15
	var fns []rtFunc
	var lines []rtLine
	label := ""
	ins := func(asm, want string) {
		lines = append(lines, rtLine{label: label, asm: asm, want: want})
		label = ""
	}
	end := func(name string, global bool) {
		fns = append(fns, rtFunc{name: name, global: global, lines: lines})
		lines = nil
	}
	// li loads the constant v (32-bit signed, or a power of two) into
	// reg: addi from zero, lui then addiw, or one shifted left.
	li := func(reg string, v int64) {
		switch {
		case v >= -2048 && v < 2048:
			ins(fmt.Sprintf("addi %s, zero, %d", reg, v), fmt.Sprintf("addi %s, zero, %d", reg, v))
		case v == int64(int32(v)):
			hi, lo := (v+0x800)>>12&0xfffff, v<<52>>52
			ins(fmt.Sprintf("lui %s, %#x", reg, hi), fmt.Sprintf("lui %s, %#x", reg, hi))
			if lo != 0 {
				ins(fmt.Sprintf("addiw %s, %s, %d", reg, reg, lo), fmt.Sprintf("addiw %s, %s, %d", reg, reg, lo))
			}
		default:
			s := bits.TrailingZeros64(uint64(v))
			ins(fmt.Sprintf("addi %s, zero, 1", reg), fmt.Sprintf("addi %s, zero, 1", reg))
			ins(fmt.Sprintf("slli %s, %s, %d", reg, reg, s), fmt.Sprintf("slli %s, %s, %d", reg, reg, s))
		}
	}
	// pcrel addresses symbol sym: an auipc of reg, then the instruction
	// op (whose operands format writes with the %pcrel_lo operand)
	// completing it. The auipc's label, its own unless it has one
	// already, anchors the %pcrel_lo.
	pcrels := 0
	pcrel := func(reg, sym, op, format string) {
		at := label
		if at == "" {
			pcrels++
			at = ".Lhi.pcrel." + strconv.Itoa(pcrels)
		}
		label = at
		ins(fmt.Sprintf("auipc %s, %%pcrel_hi(%s)", reg, sym), "auipc "+reg+", %pcrel_hi")
		ins(op+" "+fmt.Sprintf(format, "%pcrel_lo("+at+")"), op+" "+fmt.Sprintf(format, "%pcrel_lo("+strings.Trim(sym, `"`)+")"))
	}
	call := func(sym string) { pcrel("ra", sym, "jalr", "ra, %s(ra)") }
	syscall := func(number int64) {
		li("a7", number)
		ins("ecall", "ecall")
	}
	exit := func(code int) {
		li("a0", int64(code))
		syscall(genericExitGroup)
	}
	// trap exits with code from a helper entered by a call: hi%flush,
	// a uniform function, gets an outgoing stack area of its own.
	trap := func(name string, code int) {
		label = name
		if flush {
			if area > 0 {
				li("t0", int64(area))
				ins("sub sp, sp, t0", "sub sp, sp, t0")
			}
			call(`"` + rtFlush + `"`)
		}
		exit(code)
	}

	ins("addi a0, sp, 0", "addi a0, sp, 0")
	call(llvmStart)
	ins("ebreak", "ebreak")
	end(llvmStartProc, true)

	// mapArena maps a thread's arena as the custom backend does
	// (mapArena): MAP_NORESERVE, halving the reservation (in size, a
	// callee-saved register) while the kernel refuses it, exit 71 below
	// the minimum; the pointer and end then go to the thread's record.
	mapArena := func(fn, size string) {
		mapLabel, mapped := ".L"+fn+".map", ".L"+fn+".mapped"
		li(size, arenaReserve)
		label = mapLabel
		ins("addi a0, zero, 0", "addi a0, zero, 0")
		ins("addi a1, "+size+", 0", "addi a1, "+size+", 0")
		li("a2", mmapProt)
		li("a3", mmapFlags)
		li("a4", -1)
		li("a5", 0)
		syscall(genericMmap)
		li("t0", -4096)
		ins("bgeu t0, a0, "+mapped, "bgeu t0, a0, "+mapped)
		ins("srli "+size+", "+size+", 1", "srli "+size+", "+size+", 1")
		li("t0", arenaMinimum)
		ins("bgeu "+size+", t0, "+mapLabel, "bgeu "+size+", t0, "+mapLabel)
		exit(allocTrapCode)
		label = mapped
		if threads {
			ins("sd a0, 0(tp)", "sd a0, 0(tp)")
			ins("add a0, a0, "+size, "add a0, a0, "+size)
			ins("sd a0, 8(tp)", "sd a0, 8(tp)")
			return
		}
		pcrel("t0", llvmArenaPtr, "sd", "a0, %s(t0)")
		ins("add a0, a0, "+size, "add a0, a0, "+size)
		pcrel("t0", llvmArenaEnd, "sd", "a0, %s(t0)")
	}

	pcrel("t0", llvmArgs, "sd", "a0, %s(t0)")
	if threads {
		pcrel("t0", llvmArena, "addi", "t0, t0, %s")
		ins("addi tp, t0, 0", "addi tp, t0, 0")
	}
	if m.Heap {
		mapArena(llvmStart, "s1")
	}
	call(llvmEntry)
	syscall(genericExitGroup)
	end(llvmStart, false)

	syscall(genericExitGroup)
	end(llvmExit, false)

	// The sum overflows exactly when it is below a but b is not
	// negative, or not below a but b is; the difference when it is
	// below a but b is not positive, or not below a but b is.
	for _, h := range []struct{ name, op, sign string }{
		{llvmAddChecked, "add", "slti t2, a1, 0"},
		{llvmSubChecked, "sub", "slt t2, zero, a1"},
	} {
		ovf := ".L" + h.name + ".ovf"
		ins(h.op+" t0, a0, a1", h.op+" t0, a0, a1")
		ins("slt t1, t0, a0", "slt t1, t0, a0")
		ins(h.sign, h.sign)
		ins("bne t1, t2, "+ovf, "bne t1, t2, "+ovf)
		ins("addi a0, t0, 0", "addi a0, t0, 0")
		ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
		trap(ovf, overflowExitCode)
		end(h.name, false)
	}
	// The product overflows exactly when its high word is not the sign
	// of its low word.
	ovf := ".L" + llvmMulChecked + ".ovf"
	ins("mul t0, a0, a1", "mul t0, a0, a1")
	ins("mulh t1, a0, a1", "mulh t1, a0, a1")
	ins("srai t2, t0, 63", "srai t2, t0, 63")
	ins("bne t1, t2, "+ovf, "bne t1, t2, "+ovf)
	ins("addi a0, t0, 0", "addi a0, t0, 0")
	ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
	trap(ovf, overflowExitCode)
	end(llvmMulChecked, false)

	for _, name := range []string{llvmDiv, llvmMod} {
		zero, ovf, ok := ".L"+name+".zero", ".L"+name+".ovf", ".L"+name+".ok"
		op := "div"
		if name == llvmMod {
			op = "rem"
		}
		ins("beq a1, zero, "+zero, "beq a1, zero, "+zero)
		li("t0", -1)
		ins("bne a1, t0, "+ok, "bne a1, t0, "+ok)
		li("t0", math.MinInt64)
		ins("beq a0, t0, "+ovf, "beq a0, t0, "+ovf)
		label = ok
		ins(op+" a0, a0, a1", op+" a0, a0, a1")
		ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
		trap(zero, divZeroExitCode)
		trap(ovf, overflowExitCode)
		end(name, false)
	}

	full := ".Lhi.alloc.full"
	if threads {
		ins("ld t1, 0(tp)", "ld t1, 0(tp)")
		ins("ld t2, 8(tp)", "ld t2, 8(tp)")
	} else {
		pcrel("t1", llvmArenaPtr, "ld", "t1, %s(t1)")
		pcrel("t2", llvmArenaEnd, "ld", "t2, %s(t2)")
	}
	ins("sub t2, t2, t1", "sub t2, t2, t1")
	ins("srli t3, a0, 61", "srli t3, a0, 61")
	ins("bne t3, zero, "+full, "bne t3, zero, "+full)
	ins("slli t3, a0, 3", "slli t3, a0, 3")
	ins("bltu t2, t3, "+full, "bltu t2, t3, "+full)
	ins("add t3, t1, t3", "add t3, t1, t3")
	if threads {
		ins("sd t3, 0(tp)", "sd t3, 0(tp)")
	} else {
		pcrel("t0", llvmArenaPtr, "sd", "t3, %s(t0)")
	}
	ins("addi a0, t1, 0", "addi a0, t1, 0")
	ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
	trap(full, allocTrapCode)
	end(llvmAlloc, false)
	if !threads {
		return fns
	}

	// LLVMSpawnHelper(i)(task) is OpSpawn of the i-th spawn target on
	// the task block [tid, result, closure, argument] (concurrency.go),
	// as on x86-64: a stack mapping whose top 16 bytes are the child's
	// arena record (its thread pointer) with the stack below, clone
	// (flags, stack, parent tid, tls, child tid) with the tid word as
	// both tids, and in the child the arena, the call on the closure
	// and argument, the result store and the thread's exit; exit 71
	// when the mapping or the clone fails. The task stays in t0, which
	// the kernel keeps across both system calls and the child inherits,
	// which moves it to s1 for the call; the parent writes no
	// callee-saved register. The child's stack pointer is the record
	// less the target's outgoing stack area.
	flags := int64(cloneFlags | cloneSetTLS)
	for i, target := range m.SpawnTargets() {
		helper := LLVMSpawnHelper(i)
		fail, parent := ".L"+helper+".fail", ".L"+helper+".parent"
		ins("addi t0, a0, 0", "addi t0, a0, 0")
		li("a0", 0)
		li("a1", threadStackBytes)
		li("a2", mmapProt)
		li("a3", mmapFlags)
		li("a4", -1)
		li("a5", 0)
		syscall(genericMmap)
		li("t1", -4096)
		ins("bltu t1, a0, "+fail, "bltu t1, a0, "+fail)
		li("t1", threadStackBytes-16)
		ins("add a3, a0, t1", "add a3, a0, t1")
		li("t1", int64(area))
		ins("sub a1, a3, t1", "sub a1, a3, t1")
		ins("addi a2, t0, 0", "addi a2, t0, 0")
		ins("addi a4, t0, 0", "addi a4, t0, 0")
		li("a0", flags)
		syscall(genericClone)
		ins("blt a0, zero, "+fail, "blt a0, zero, "+fail)
		ins("bne a0, zero, "+parent, "bne a0, zero, "+parent)
		ins("addi s1, t0, 0", "addi s1, t0, 0")
		mapArena(helper, "s2")
		ins("ld a0, 16(s1)", "ld a0, 16(s1)")
		ins("ld a1, 24(s1)", "ld a1, 24(s1)")
		call(`"` + symbols[target] + `"`)
		ins("sd a0, 8(s1)", "sd a0, 8(s1)")
		li("a0", 0)
		syscall(genericExit)
		label = parent
		ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
		label = fail
		exit(allocTrapCode)
		end(helper, false)
	}

	// hi.join(task) is OpJoin: FUTEX_WAIT on the tid word while it is
	// not 0 (the kernel clears it and wakes the word when the child
	// exits), then the result word. The acquiring fence orders the
	// result's load after the child's store of it.
	wait, done := ".Lhi.join.wait", ".Lhi.join.done"
	ins("addi t0, a0, 0", "addi t0, a0, 0")
	label = wait
	ins("lw a2, 0(t0)", "lw a2, 0(t0)")
	ins("fence r, rw", "fence r, rw")
	ins("beq a2, zero, "+done, "beq a2, zero, "+done)
	ins("addi a0, t0, 0", "addi a0, t0, 0")
	li("a1", futexWait)
	li("a3", 0)
	syscall(genericFutex)
	ins("jal zero, "+wait, "jal zero, "+wait)
	label = done
	ins("ld a0, 8(t0)", "ld a0, 8(t0)")
	ins("jalr zero, 0(ra)", "jalr zero, 0(ra)")
	end(llvmJoin, false)
	return fns
}

// llvmRuntime is m's LLVM-path runtime on its target.
func llvmRuntime(m *Module, symbols map[string]string) ([]rtFunc, error) {
	switch m.Target {
	case AArch64:
		return llvmRuntimeAArch64(m, symbols), nil
	case RISCV64:
		uniform, err := LLVMUniform(m)
		if err != nil {
			return nil, err
		}
		return llvmRuntimeRISCV(m, symbols, uniform), nil
	}
	return llvmRuntimeX86(m, symbols), nil
}

// LLVMRuntimeAsm is the module assembly of m's LLVM-path runtime
// (llvmRuntimeX86, llvmRuntimeAArch64, llvmRuntimeRISCV), and the IR
// declarations of the helpers it defines for the translated functions
// to call.
func LLVMRuntimeAsm(m *Module, symbols map[string]string) (asm, declarations string, err error) {
	fns, err := llvmRuntime(m, symbols)
	if err != nil {
		return "", "", err
	}
	var b strings.Builder
	b.WriteString(".text\n")
	if m.Target == RISCV64 {
		// Uncompressed, with the multiplication the helpers use
		// whatever llc's default CPU: the listing is the code.
		b.WriteString(".option push\n.option norvc\n.option arch, +m\n")
	}
	for _, f := range fns {
		b.WriteString(".p2align 4\n")
		if f.global {
			fmt.Fprintf(&b, ".globl %s\n", f.name)
		}
		fmt.Fprintf(&b, ".type %s,@function\n%s:\n", f.name, f.name)
		for _, l := range f.lines {
			if l.label != "" {
				b.WriteString(l.label + ":\n")
			}
			b.WriteString("\t" + l.asm + "\n")
		}
		fmt.Fprintf(&b, ".size %s, .-%s\n", f.name, f.name)
	}
	if m.Target == RISCV64 {
		b.WriteString(".option pop\n")
	}
	decl := "declare void @hi.exit(i64) #1\n" +
		"declare i64 @hi.addck(i64, i64) #0\ndeclare i64 @hi.subck(i64, i64) #0\ndeclare i64 @hi.mulck(i64, i64) #0\n" +
		"declare i64 @hi.sdiv(i64, i64) #0\ndeclare i64 @hi.srem(i64, i64) #0\ndeclare i64 @hi.alloc(i64) #0\n"
	for i := range m.SpawnTargets() {
		decl += "declare void @" + LLVMSpawnHelper(i) + "(i64) #0\n"
	}
	if m.Threads() {
		decl += "declare i64 @" + llvmJoin + "(i64) #0\n"
	}
	return b.String(), decl, nil
}
