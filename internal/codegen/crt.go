package codegen

import (
	"fmt"

	"hilang/internal/link"
)

// The foreign-code startup object (choices.md C21) is linked into every
// hosted executable that contains C code (hic --link). It supplies what
// a C object compiled without a libc expects of its startup files:
//
//   - __hi_crt_start, the executable's entry point: it installs the main
//     thread's thread-local storage (copies the PT_TLS image to the static
//     block the linker reserves and points the thread pointer at it:
//     arch_prctl(ARCH_SET_FS) on x86-64, whose thread control block's
//     first word points at itself; tpidr_el0 on AArch64; tp on RISC-V;
//     the area also holds the main thread's arena record, backend
//     cffi.go, and spawn lays every other thread's out the same way),
//     sets the stack protector's canary from the 16 random bytes the
//     kernel passes (AT_RANDOM; the low byte zero, as glibc does) — at
//     %fs:0x28 on x86-64 and in __stack_chk_guard everywhere — runs the
//     constructors of .preinit_array and .init_array in order with
//     (argc, argv, envp), and jumps to the program's _start with the
//     process's initial stack untouched;
//   - __stack_chk_fail, which writes "*** stack smashing detected ***"
//     to standard error and exits with stackSmashExitCode;
//   - __stack_chk_guard (8 bytes).
//
// Destructors (.fini_array) do not run: a HILANG program ends with the
// exit system call, as C's _exit does.
const (
	CRTStartSymbol     = "__hi_crt_start"
	stackGuardSymbol   = "__stack_chk_guard"
	stackFailSymbol    = "__stack_chk_fail"
	smashMessage       = "*** stack smashing detected ***\n"
	atRandom           = 25 // auxiliary vector entry: 16 random bytes
	crtMessageSymbol   = ".Lhi_crt_smash"
	crtObjectName      = "hilang-crt.o"
	x86ArchSetFS       = 0x1002
	stackSmashExitCode = 81
)

// crtObject assembles the startup object for t.
func crtObject(t *target) (*link.Object, error) {
	var a asm
	switch t.machine {
	case link.EMX86_64:
		x86CRT(&a)
	case link.EMAArch64:
		arm64CRT(&a)
	case link.EMRISCV:
		riscvCRT(&a)
	default:
		return nil, fmt.Errorf("codegen: %s links no C code", t.triple)
	}
	if err := a.resolve(); err != nil {
		return nil, err
	}
	o := &link.Object{Name: crtObjectName, Machine: t.machine, OSABI: t.osabi}
	if t.machine == link.EMRISCV {
		o.Flags = 0x5 // EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE
	}
	text := o.AddSection(&link.Section{Name: ".text", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec, Data: a.code, Align: 16})
	ro := o.AddSection(&link.Section{Name: ".rodata", Type: link.SHTProgBits, Flags: link.SHFAlloc, Data: []byte(smashMessage), Align: 1})
	bss := o.AddSection(&link.Section{Name: ".bss", Type: link.SHTNoBits, Flags: link.SHFAlloc | link.SHFWrite, Size: 8, Align: 8})
	syms := map[string]int{
		CRTStartSymbol:   o.AddSymbol(link.Symbol{Name: CRTStartSymbol, Section: text, Value: uint64(a.labels[CRTStartSymbol]), Global: true, Type: link.STTFunc}),
		stackFailSymbol:  o.AddSymbol(link.Symbol{Name: stackFailSymbol, Section: text, Value: uint64(a.labels[stackFailSymbol]), Global: true, Type: link.STTFunc}),
		crtMessageSymbol: o.AddSymbol(link.Symbol{Name: crtMessageSymbol, Section: ro, Size: uint64(len(smashMessage)), Type: link.STTObject}),
		stackGuardSymbol: o.AddSymbol(link.Symbol{Name: stackGuardSymbol, Section: bss, Size: 8, Global: true, Type: link.STTObject}),
	}
	for name, at := range a.labels {
		if _, ok := syms[name]; !ok && name[0] == '.' {
			// RISC-V PCREL_LO12 relocations name their auipc's label.
			syms[name] = o.AddSymbol(link.Symbol{Name: name, Section: text, Value: uint64(at)})
		}
	}
	for _, r := range a.relocs {
		sym, ok := syms[r.symbol]
		if !ok {
			sym = o.AddSymbol(link.Symbol{Name: r.symbol, Section: link.Undef, Global: true})
			syms[r.symbol] = sym
		}
		o.Sections[text].Relocs = append(o.Sections[text].Relocs, link.Reloc{Offset: uint64(r.at), Type: r.typ, Symbol: sym, Addend: r.addend})
	}
	return o, nil
}

// x86CRT is the x86-64 startup object's code.
func x86CRT(a *asm) {
	lea := func(rex, modrm byte, sym string) {
		a.b(rex, 0x8d, modrm)
		a.rel(2, sym, -4) // R_X86_64_PC32
		a.b(0, 0, 0, 0)
	}
	a.label(CRTStartSymbol)
	a.b(0x49, 0x89, 0xe4) // mov r12, rsp: the initial stack (argc, argv, envp, auxv)
	lea(0x48, 0x3d, "__hi_tls_block")
	lea(0x48, 0x35, "__hi_tls_image")
	lea(0x48, 0x0d, "__hi_tls_image_end")
	a.b(0x48, 0x29, 0xf1) // sub rcx, rsi
	a.b(0xfc)             // cld
	a.b(0xf3, 0xa4)       // rep movsb
	lea(0x48, 0x1d, "__hi_tls_tp")
	a.b(0x48, 0x89, 0x1b) // mov [rbx], rbx: the TCB points at itself
	a.b(0x48, 0x89, 0xde) // mov rsi, rbx
	a.b(0xbf)             // mov edi, ARCH_SET_FS
	a.b(x86ArchSetFS&0xff, x86ArchSetFS>>8, 0, 0)
	a.b(0xb8, 158, 0, 0, 0) // mov eax, arch_prctl
	a.b(0x0f, 0x05)         // syscall
	// The auxiliary vector follows envp's NULL.
	a.b(0x49, 0x8b, 0x04, 0x24)       // mov rax, [r12]: argc
	a.b(0x49, 0x8d, 0x4c, 0xc4, 0x10) // lea rcx, [r12 + 8·argc + 16]: envp
	a.label(".env")
	a.b(0x48, 0x8b, 0x11) // mov rdx, [rcx]
	a.b(0x48, 0x83, 0xc1, 0x08)
	a.b(0x48, 0x85, 0xd2) // test rdx, rdx
	a.b(0x75)
	a.fix(0, ".env")
	a.b(0)
	a.label(".aux")
	a.b(0x48, 0x8b, 0x11) // mov rdx, [rcx]: the entry's type
	a.b(0x48, 0x85, 0xd2) // test rdx, rdx (AT_NULL)
	a.b(0x74)
	a.fix(0, ".ctors")
	a.b(0)
	a.b(0x48, 0x83, 0xfa, atRandom) // cmp rdx, AT_RANDOM
	a.b(0x74)
	a.fix(0, ".random")
	a.b(0)
	a.b(0x48, 0x83, 0xc1, 0x10) // add rcx, 16
	a.b(0xeb)
	a.fix(0, ".aux")
	a.b(0)
	a.label(".random")
	a.b(0x48, 0x8b, 0x51, 0x08) // mov rdx, [rcx+8]: the bytes' address
	a.b(0x48, 0x8b, 0x12)       // mov rdx, [rdx]
	a.b(0x30, 0xd2)             // xor dl, dl
	a.b(0x48, 0x89, 0x53, 0x28) // mov [rbx+0x28], rdx: %fs:0x28
	lea(0x48, 0x05, stackGuardSymbol)
	a.b(0x48, 0x89, 0x10) // mov [rax], rdx
	a.label(".ctors")
	for i, arr := range []string{"__preinit_array", "__init_array"} {
		loop, done := fmt.Sprintf(".ctor%d", i), fmt.Sprintf(".ctors%d", i)
		lea(0x4c, 0x2d, arr+"_start") // lea r13
		lea(0x4c, 0x35, arr+"_end")   // lea r14
		a.label(loop)
		a.b(0x4d, 0x39, 0xf5) // cmp r13, r14
		a.b(0x73)
		a.fix(0, done)
		a.b(0)
		a.b(0x49, 0x8b, 0x3c, 0x24)       // mov rdi, [r12]: argc
		a.b(0x49, 0x8d, 0x74, 0x24, 0x08) // lea rsi, [r12+8]: argv
		a.b(0x48, 0x8d, 0x54, 0xfe, 0x08) // lea rdx, [rsi + 8·argc + 8]: envp
		a.b(0x41, 0xff, 0x55, 0x00)       // call [r13]
		a.b(0x49, 0x83, 0xc5, 0x08)       // add r13, 8
		a.b(0xeb)
		a.fix(0, loop)
		a.b(0)
		a.label(done)
	}
	a.b(0xe9)
	a.rel(4, StartSymbol, -4) // R_X86_64_PLT32
	a.b(0, 0, 0, 0)

	a.label(stackFailSymbol)
	a.b(0xbf, 2, 0, 0, 0) // mov edi, 2
	lea(0x48, 0x35, crtMessageSymbol)
	a.b(0xba, byte(len(smashMessage)), 0, 0, 0) // mov edx, len
	a.b(0xb8, 1, 0, 0, 0)                       // mov eax, write
	a.b(0x0f, 0x05)
	a.b(0xbf, stackSmashExitCode, 0, 0, 0) // mov edi, code
	a.b(0xb8, 231, 0, 0, 0)                // mov eax, exit_group
	a.b(0x0f, 0x05)
}

// arm64CRT is the AArch64 startup object's code.
func arm64CRT(a *asm) {
	adr := func(rd uint32, sym string) {
		a.rel(275, sym, 0) // R_AARCH64_ADR_PREL_PG_HI21
		a.w(0x90000000 | rd)
		a.rel(277, sym, 0) // R_AARCH64_ADD_ABS_LO12_NC
		a.w(0x91000000 | rd<<5 | rd)
	}
	a.label(CRTStartSymbol)
	a.w(0x910003f3) // mov x19, sp: the initial stack
	adr(0, "__hi_tls_block")
	adr(1, "__hi_tls_image")
	adr(2, "__hi_tls_image_end")
	a.label(".tls")
	a.w(0xeb02003f) // cmp x1, x2
	a.fix(1, ".tp")
	a.w(0x54000002) // b.hs .tp
	a.w(0x38401423) // ldrb w3, [x1], #1
	a.w(0x38001403) // strb w3, [x0], #1
	a.fix(2, ".tls")
	a.w(0x14000000) // b .tls
	a.label(".tp")
	adr(0, "__hi_tls_tp")
	a.w(0xd51bd040) // msr tpidr_el0, x0
	a.w(0xf9400260) // ldr x0, [x19]: argc
	a.w(0x8b000e61) // add x1, x19, x0, lsl #3
	a.w(0x91004021) // add x1, x1, #16: envp
	a.label(".env")
	a.w(0xf8408422) // ldr x2, [x1], #8
	a.fix(1, ".env")
	a.w(0xb5000002) // cbnz x2, .env
	a.label(".aux")
	a.w(0xa8c10c22) // ldp x2, x3, [x1], #16
	a.fix(1, ".ctors")
	a.w(0xb4000002) // cbz x2, .ctors (AT_NULL)
	a.w(0xf100645f) // cmp x2, #AT_RANDOM
	a.fix(1, ".aux")
	a.w(0x54000001) // b.ne .aux
	a.w(0xf9400063) // ldr x3, [x3]
	a.w(0x9278dc63) // and x3, x3, #~0xff
	adr(4, stackGuardSymbol)
	a.w(0xf9000083) // str x3, [x4]
	a.label(".ctors")
	for i, arr := range []string{"__preinit_array", "__init_array"} {
		loop, done := fmt.Sprintf(".ctor%d", i), fmt.Sprintf(".ctors%d", i)
		adr(20, arr+"_start")
		adr(21, arr+"_end")
		a.label(loop)
		a.w(0xeb15029f) // cmp x20, x21
		a.fix(1, done)
		a.w(0x54000002) // b.hs done
		a.w(0xf8408689) // ldr x9, [x20], #8
		a.w(0xf9400260) // ldr x0, [x19]: argc
		a.w(0x91002261) // add x1, x19, #8: argv
		a.w(0x8b000c22) // add x2, x1, x0, lsl #3
		a.w(0x91002042) // add x2, x2, #8: envp
		a.w(0xd63f0120) // blr x9
		a.fix(2, loop)
		a.w(0x14000000) // b loop
		a.label(done)
	}
	a.rel(282, StartSymbol, 0) // R_AARCH64_JUMP26
	a.w(0x14000000)            // b _start

	a.label(stackFailSymbol)
	a.w(0xd2800040) // mov x0, #2
	adr(1, crtMessageSymbol)
	a.w(0xd2800002 | uint32(len(smashMessage))<<5) // mov x2, #len
	a.w(0xd2800808)                                // mov x8, #64 (write)
	a.w(0xd4000001)                                // svc #0
	a.w(0xd2800000 | stackSmashExitCode<<5)        // mov x0, #code
	a.w(0xd2800bc8)                                // mov x8, #94 (exit_group)
	a.w(0xd4000001)                                // svc #0
}

// riscvCRT is the RISC-V startup object's code.
func riscvCRT(a *asm) {
	const (
		zero, ra, sp, tp, t0, t1 = 0, 1, 2, 4, 5, 6
		s0, s1, a0, a1, a2, a3   = 8, 9, 10, 11, 12, 13
		a7, s2                   = 17, 18
	)
	la := func(rd uint32, sym string) {
		label := fmt.Sprintf(".la%d", len(a.code))
		a.label(label)
		a.rel(23, sym, 0) // R_RISCV_PCREL_HI20
		a.w(0x17 | rd<<7) // auipc rd, 0
		a.rel(24, label, 0)
		a.w(0x13 | rd<<7 | rd<<15) // addi rd, rd, 0
	}
	branch := func(funct3, rs1, rs2 uint32, label string) {
		a.fix(3, label)
		a.w(0x63 | funct3<<12 | rs1<<15 | rs2<<20)
	}
	jump := func(label string) {
		a.fix(4, label)
		a.w(0x6f) // jal zero, label
	}
	addi := func(rd, rs uint32, imm int32) { a.w(0x13 | rd<<7 | rs<<15 | uint32(imm)<<20) }
	ld := func(rd, rs uint32, imm int32) { a.w(0x03 | rd<<7 | 3<<12 | rs<<15 | uint32(imm)<<20) }
	sd := func(rs2, rs1 uint32) { a.w(0x23 | 3<<12 | rs1<<15 | rs2<<20) }
	slli3 := func(rd, rs uint32) { a.w(0x13 | rd<<7 | 1<<12 | rs<<15 | 3<<20) }
	add := func(rd, rs1, rs2 uint32) { a.w(0x33 | rd<<7 | rs1<<15 | rs2<<20) }
	ecall := func() { a.w(0x73) }

	a.label(CRTStartSymbol)
	addi(s0, sp, 0) // mv s0, sp: the initial stack
	la(a0, "__hi_tls_block")
	la(a1, "__hi_tls_image")
	la(a2, "__hi_tls_image_end")
	a.label(".tls")
	branch(7, a1, a2, ".tp")           // bgeu a1, a2, .tp
	a.w(0x03 | t0<<7 | 4<<12 | a1<<15) // lbu t0, 0(a1)
	a.w(0x23 | a0<<15 | t0<<20)        // sb t0, 0(a0)
	addi(a0, a0, 1)
	addi(a1, a1, 1)
	jump(".tls")
	a.label(".tp")
	la(tp, "__hi_tls_tp")
	ld(a0, s0, 0) // argc
	slli3(a1, a0)
	add(a1, a1, s0)
	addi(a1, a1, 16) // envp
	a.label(".env")
	ld(a2, a1, 0)
	addi(a1, a1, 8)
	branch(1, a2, zero, ".env") // bnez a2, .env
	a.label(".aux")
	ld(a2, a1, 0)
	branch(0, a2, zero, ".ctors") // beqz a2 (AT_NULL)
	addi(a3, zero, atRandom)
	branch(0, a2, a3, ".random") // beq a2, a3
	addi(a1, a1, 16)
	jump(".aux")
	a.label(".random")
	ld(a2, a1, 8)
	ld(a2, a2, 0)
	a.w(0x13 | a2<<7 | 7<<12 | a2<<15 | 0xf00<<20) // andi a2, a2, -256
	la(a3, stackGuardSymbol)
	sd(a2, a3)
	a.label(".ctors")
	for i, arr := range []string{"__preinit_array", "__init_array"} {
		loop, done := fmt.Sprintf(".ctor%d", i), fmt.Sprintf(".ctors%d", i)
		la(s1, arr+"_start")
		la(s2, arr+"_end")
		a.label(loop)
		branch(7, s1, s2, done) // bgeu s1, s2, done
		ld(t0, s1, 0)
		ld(a0, s0, 0)   // argc
		addi(a1, s0, 8) // argv
		slli3(a2, a0)
		add(a2, a2, a1)
		addi(a2, a2, 8)            // envp
		a.w(0x67 | ra<<7 | t0<<15) // jalr ra, 0(t0)
		addi(s1, s1, 8)
		jump(loop)
		a.label(done)
	}
	a.rel(19, StartSymbol, 0)    // R_RISCV_CALL_PLT
	a.w(0x17 | t1<<7)            // auipc t1, 0
	a.w(0x67 | zero<<7 | t1<<15) // jalr zero, 0(t1): tail _start

	a.label(stackFailSymbol)
	addi(a0, zero, 2)
	la(a1, crtMessageSymbol)
	addi(a2, zero, int32(len(smashMessage)))
	addi(a7, zero, 64) // write
	ecall()
	addi(a0, zero, stackSmashExitCode)
	addi(a7, zero, 94) // exit_group
	ecall()
}
