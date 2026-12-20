package codegen

import (
	"encoding/binary"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/link"
)

// The freestanding runtime (specification.md §5.5) is the object every
// -none-elf program is linked with, first, so a raw image starts with it:
//
//   - _start sets the stack pointer to the top of the runtime's stack,
//     clears .bss, copies .data from its load address to its run address
//     (a no-op when they agree), calls hi_main (the program's entry, which
//     takes no arguments: there is no command line) and passes its result
//     to hi_halt;
//   - hi_halt(code) is the halt effect: it powers the machine off where the
//     platform has a protocol for it, then parks the core forever;
//   - hi_write(fd, buf, len) writes the bytes to the console and returns
//     len: what print_string and print_int become without an OS;
//   - __hi_arena_start/__hi_arena_end delimit the arena (choices.md C6:
//     here a region in .bss of the program's size, Unit.Arena;
//     exhaustion traps with 71);
//   - on RISC-V, hi_sbi_call(eid, fid, a0, a1, a2) and hi_sbi_value make
//     one SBI call (ecall) and return its error (a0) or value (a1): the
//     sbi_call and sbi_value builtins.
//
// The interrupt vector table, __hi_vectors in .text.vectors, enters the
// program's interrupt handlers (`handler h : interrupt<n>`): the function
// the program object defines as __hi_interrupt_<n> (elf.go). The entry of
// a vector with a handler goes to a stub that saves every register the
// platform ABI lets a call destroy (the general and floating-point
// caller-saved registers, and on AArch64 and RISC-V the exception return
// state), calls the handler, restores them and returns from the
// exception (iretq, eret, sret); the entry of a vector without one halts
// with unhandledInterruptCode, so no exception ever runs unknown code.
//
//   - x86-64: __hi_vectors is 256 gate addresses; _start builds the IDT
//     (interrupt gates, the current code segment) in .bss from them and
//     loads it with lidt, then enables interrupts (sti) when a handler is
//     declared for an external vector (32–255). A stub drops the error
//     code the CPU pushes for vectors 8, 10–14, 17, 21, 29 and 30.
//   - AArch64: __hi_vectors is the 2 KiB-aligned table of 16 entries of
//     128 bytes (synchronous, IRQ, FIQ and SError, from the current EL
//     with SP_EL0, with SP_ELx, and from a lower EL in AArch64 and in
//     AArch32: vector n is entry n); _start enables the FP/SIMD unit
//     (CPACR_EL1.FPEN), sets VBAR_EL1 and unmasks IRQ, FIQ and SError
//     when a handler for one is declared.
//   - RISC-V: stvec in vectored mode: __hi_vectors (256-byte aligned) holds
//     16 jumps, entry 0 for every exception, entry n for interrupt cause
//     n (1 supervisor software, 5 supervisor timer, 9 supervisor
//     external); _start enables the FP unit (sstatus.FS), sets stvec,
//     enables each declared cause in sie and then interrupts (sstatus.SIE).
//
// There is no system call anywhere in a freestanding image.
const (
	rtStackSize = 1 << 20
	// DefaultArenaBytes is the arena of a freestanding program with no
	// proved allocation bound and no size of its own (choices.md C6):
	// 64 MiB, so the image, its stack and arena fit the 128 MiB of RAM a
	// QEMU machine (x86-64 pc, AArch64 and RISC-V virt) has by default
	// above its load address.
	DefaultArenaBytes = 64 << 20
	// rtIDTSize is the x86-64 IDT: 256 16-byte gates, then the 10-byte
	// IDTR lidt loads (rounded up to 16).
	rtIDTSize = 256*16 + 16
	// unhandledInterruptCode is hi_halt's code when an exception or
	// interrupt arrives through a vector without a handler (choices.md
	// C2).
	unhandledInterruptCode = 78
	// interruptPrefix names the program's handler of vector n:
	// __hi_interrupt_<n>.
	interruptPrefix = "__hi_interrupt_"
)

// interruptSymbol is the symbol of the handler of vector v.
func interruptSymbol(v int) string { return interruptPrefix + strconv.Itoa(v) }

// declaredInterrupts are the vectors objs define handlers for, as
// interrupt symbols (elf.go), in increasing order.
func declaredInterrupts(objs []*link.Object, vectors int) ([]bool, error) {
	declared := make([]bool, vectors)
	for _, o := range objs {
		for _, s := range o.Symbols {
			arg, ok := strings.CutPrefix(s.Name, interruptPrefix)
			if !ok || s.Section == link.Undef || !s.Global {
				continue
			}
			v, err := strconv.Atoi(arg)
			if err != nil || v < 0 || v >= vectors {
				return nil, fmt.Errorf("codegen: %s: the vector table has entries 0..%d", s.Name, vectors-1)
			}
			if declared[v] {
				return nil, fmt.Errorf("codegen: two objects handle interrupt<%d>", v)
			}
			declared[v] = true
		}
	}
	return declared, nil
}

// arenaBytesSymbol is the absolute symbol whose value is the program's
// arena size, defined by the object of the program's entry (elf.go).
const arenaBytesSymbol = "__hi_arena_bytes"

// arenaBytes is the arena size the program's object among objs gives.
func arenaBytes(objs []*link.Object) (uint64, error) {
	for _, o := range objs {
		for _, s := range o.Symbols {
			if s.Name == arenaBytesSymbol && s.Section == link.Abs && s.Global {
				return s.Value, nil
			}
		}
	}
	return 0, fmt.Errorf("codegen: no object gives the freestanding arena size (%s)", arenaBytesSymbol)
}

// asm is a minimal assembler for the runtime: bytes, local labels and
// relocations against named symbols.
type asm struct {
	code   []byte
	labels map[string]int
	fixups []asmFixup
	relocs []asmReloc
}

type asmFixup struct {
	at    int
	label string
	kind  int // 0: x86 rel8; 1: AArch64 imm19 (b.cond, cbz); 2: AArch64 imm26 (b, bl); 3: RISC-V B-type; 4: RISC-V J-type; 5: AArch64 imm14 (tbnz)
}

type asmReloc struct {
	at     int
	typ    uint32
	symbol string
	addend int64
}

func (a *asm) label(name string) {
	if a.labels == nil {
		a.labels = map[string]int{}
	}
	a.labels[name] = len(a.code)
}

func (a *asm) b(bytes ...byte) { a.code = append(a.code, bytes...) }
func (a *asm) w(words ...uint32) {
	for _, w := range words {
		a.code = binary.LittleEndian.AppendUint32(a.code, w)
	}
}

func (a *asm) fix(kind int, label string) {
	a.fixups = append(a.fixups, asmFixup{at: len(a.code), label: label, kind: kind})
}
func (a *asm) rel(typ uint32, sym string, add int64) {
	a.relocs = append(a.relocs, asmReloc{at: len(a.code), typ: typ, symbol: sym, addend: add})
}

func (a *asm) resolve() error {
	for _, f := range a.fixups {
		target, ok := a.labels[f.label]
		if !ok {
			return fmt.Errorf("codegen: runtime label %q is undefined", f.label)
		}
		switch f.kind {
		case 0:
			d := target - (f.at + 1)
			if d < -128 || d > 127 {
				return fmt.Errorf("codegen: runtime branch to %q out of range", f.label)
			}
			a.code[f.at] = byte(int8(d))
		default:
			d := target - f.at
			w := binary.LittleEndian.Uint32(a.code[f.at:])
			switch f.kind {
			case 1:
				w |= uint32(d/4) & 0x7ffff << 5
			case 2:
				w |= uint32(d/4) & 0x3ffffff
			case 5:
				w |= uint32(d/4) & 0x3fff << 5
			case 3:
				u := uint32(d)
				w |= (u>>12&1)<<31 | (u>>5&0x3f)<<25 | (u>>1&0xf)<<8 | (u>>11&1)<<7
			case 4:
				u := uint32(d)
				w |= (u>>20&1)<<31 | (u>>1&0x3ff)<<21 | (u>>11&1)<<20 | (u>>12&0xff)<<12
			}
			binary.LittleEndian.PutUint32(a.code[f.at:], w)
		}
	}
	return nil
}

// runtimeObject assembles the freestanding runtime for t, with the
// vector table of the interrupt handlers objs define and the arena the
// program's object sizes.
func runtimeObject(t *target, objs []*link.Object) (*link.Object, error) {
	arena, err := arenaBytes(objs)
	if err != nil {
		return nil, err
	}
	var a, v asm
	vectors, align := 0, uint64(16)
	switch t.machine {
	case link.EMX86_64:
		vectors = 256
	case link.EMAArch64:
		vectors, align = 16, 2048
	case link.EMRISCV:
		vectors, align = 16, 256
	default:
		return nil, fmt.Errorf("codegen: %s has no freestanding runtime", t.triple)
	}
	declared, err := declaredInterrupts(objs, vectors)
	if err != nil {
		return nil, err
	}
	switch t.machine {
	case link.EMX86_64:
		x86Runtime(&a, declared)
		x86Vectors(&v, declared)
	case link.EMAArch64:
		arm64Runtime(&a, declared)
		arm64Vectors(&v, declared)
	case link.EMRISCV:
		riscvRuntime(&a, declared)
		riscvVectors(&v, declared)
	}
	if err = a.resolve(); err != nil {
		return nil, err
	}
	if err = v.resolve(); err != nil {
		return nil, err
	}
	o := &link.Object{Name: "hilang-runtime.o", Machine: t.machine}
	if t.machine == link.EMRISCV {
		o.Flags = 0x5
	}
	text := o.AddSection(&link.Section{Name: ".text", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec, Data: a.code, Align: 16})
	vec := o.AddSection(&link.Section{Name: ".text.vectors", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec, Data: v.code, Align: align})
	arena = (arena + 15) &^ 15
	bssSize := rtStackSize + arena
	if t.machine == link.EMX86_64 {
		bssSize += rtIDTSize
	}
	bss := o.AddSection(&link.Section{Name: ".bss", Type: link.SHTNoBits, Flags: link.SHFAlloc | link.SHFWrite, Size: bssSize, Align: 16})
	syms := map[string]int{}
	define := func(name string, sec int, value uint64, global bool, typ byte) {
		syms[name] = o.AddSymbol(link.Symbol{Name: name, Section: sec, Value: value, Global: global, Type: typ})
	}
	globals := []string{StartSymbol, "hi_halt", "hi_write"}
	if t.machine == link.EMRISCV {
		globals = append(globals, "hi_sbi_call", "hi_sbi_value")
	}
	for _, name := range globals {
		define(name, text, uint64(a.labels[name]), true, link.STTFunc)
	}
	define("__hi_vectors", vec, 0, true, link.STTObject)
	define("__hi_stack_top", bss, rtStackSize, false, link.STTObject)
	define("__hi_arena_start", bss, rtStackSize, true, link.STTObject)
	define("__hi_arena_end", bss, rtStackSize+arena, true, link.STTObject)
	if t.machine == link.EMX86_64 {
		define("__hi_idt", bss, rtStackSize+arena, false, link.STTObject)
		define("__hi_idtr", bss, rtStackSize+arena+256*16, false, link.STTObject)
	}
	for _, part := range []struct {
		a   *asm
		sec int
	}{{&a, text}, {&v, vec}} {
		for _, name := range slices.Sorted(maps.Keys(part.a.labels)) {
			at := part.a.labels[name]
			if _, ok := syms[name]; !ok && name[0] == '.' {
				// RISC-V PCREL_LO12 relocations name their auipc's label.
				syms[name] = o.AddSymbol(link.Symbol{Name: name, Section: part.sec, Value: uint64(at)})
			}
		}
	}
	for _, part := range []struct {
		a   *asm
		sec int
	}{{&a, text}, {&v, vec}} {
		for _, r := range part.a.relocs {
			sym, ok := syms[r.symbol]
			if !ok {
				sym = o.AddSymbol(link.Symbol{Name: r.symbol, Section: link.Undef, Global: true})
				syms[r.symbol] = sym
			}
			o.Sections[part.sec].Relocs = append(o.Sections[part.sec].Relocs, link.Reloc{Offset: uint64(r.at), Type: r.typ, Symbol: sym, Addend: r.addend})
		}
	}
	return o, nil
}

// x86Runtime is the x86-64 runtime, entered in 64-bit mode with paging
// set up by the boot loader. hi_halt writes the code to QEMU's
// isa-debug-exit port (0xf4) before halting; hi_write polls COM1.
func x86Runtime(a *asm, declared []bool) {
	lea := func(modrm byte, sym string) {
		a.b(0x48, 0x8d, modrm)
		a.rel(2, sym, -4) // R_X86_64_PC32
		a.b(0, 0, 0, 0)
	}
	a.label(StartSymbol)
	lea(0x25, "__hi_stack_top") // lea rsp
	lea(0x3d, "__bss_start")    // lea rdi
	lea(0x0d, "__bss_end")      // lea rcx
	a.b(0x48, 0x29, 0xf9)       // sub rcx, rdi
	a.b(0x31, 0xc0)             // xor eax, eax
	a.b(0xfc)                   // cld
	a.b(0xf3, 0xaa)             // rep stosb
	lea(0x35, "__data_load")    // lea rsi
	lea(0x3d, "__data_start")   // lea rdi
	lea(0x0d, "__data_end")     // lea rcx
	a.b(0x48, 0x29, 0xf9)       // sub rcx, rdi
	a.b(0xf3, 0xa4)             // rep movsb
	// The IDT: one interrupt gate (present, DPL 0, type 0xe) per address
	// of __hi_vectors, in the current code segment.
	lea(0x35, "__hi_vectors") // lea rsi
	lea(0x3d, "__hi_idt")     // lea rdi
	a.b(0xb9, 0, 1, 0, 0)     // mov ecx, 256
	a.b(0x8c, 0xca)           // mov edx, cs
	a.label(".gate")
	a.b(0x48, 0x8b, 0x06)                   // mov rax, [rsi]
	a.b(0x66, 0x89, 0x07)                   // mov [rdi], ax (offset 15:0)
	a.b(0x66, 0x89, 0x57, 0x02)             // mov [rdi+2], dx (selector)
	a.b(0x66, 0xc7, 0x47, 0x04, 0x00, 0x8e) // mov word [rdi+4], 0x8e00
	a.b(0x48, 0xc1, 0xe8, 0x10)             // shr rax, 16
	a.b(0x66, 0x89, 0x47, 0x06)             // mov [rdi+6], ax (offset 31:16)
	a.b(0x48, 0xc1, 0xe8, 0x10)             // shr rax, 16
	a.b(0x89, 0x47, 0x08)                   // mov [rdi+8], eax (offset 63:32)
	a.b(0xc7, 0x47, 0x0c, 0, 0, 0, 0)       // mov dword [rdi+12], 0
	a.b(0x48, 0x83, 0xc6, 0x08)             // add rsi, 8
	a.b(0x48, 0x83, 0xc7, 0x10)             // add rdi, 16
	a.b(0xff, 0xc9)                         // dec ecx
	a.b(0x75)                               // jnz .gate
	a.fix(0, ".gate")
	a.b(0)
	lea(0x05, "__hi_idtr")            // lea rax
	a.b(0x66, 0xc7, 0x00, 0xff, 0x0f) // mov word [rax], 4095 (limit)
	lea(0x0d, "__hi_idt")             // lea rcx
	a.b(0x48, 0x89, 0x48, 0x02)       // mov [rax+2], rcx (base)
	a.b(0x0f, 0x01, 0x18)             // lidt [rax]
	if slices.Contains(declared[32:], true) {
		a.b(0xfb) // sti: a handler for an external interrupt
	}
	a.b(0xe8)                // call hi_main
	a.rel(4, MainSymbol, -4) // R_X86_64_PLT32
	a.b(0, 0, 0, 0)
	a.b(0x89, 0xc7) // mov edi, eax
	a.label("hi_halt")
	a.b(0x89, 0xf8) // mov eax, edi
	a.b(0xe6, 0xf4) // out 0xf4, al
	a.b(0xfa)       // cli
	a.label(".park")
	a.b(0xf4) // hlt
	a.b(0xeb) // jmp .park
	a.fix(0, ".park")
	a.b(0)
	a.label("hi_write")
	a.b(0x49, 0x89, 0xd0) // mov r8, rdx
	a.b(0x48, 0x89, 0xd1) // mov rcx, rdx
	a.b(0x48, 0x85, 0xc9) // test rcx, rcx
	a.b(0x74)             // jz .done
	a.fix(0, ".done")
	a.b(0)
	a.label(".byte")
	a.b(0x66, 0xba, 0xfd, 0x03) // mov dx, 0x3fd (line status)
	a.label(".wait")
	a.b(0xec)       // in al, dx
	a.b(0xa8, 0x20) // test al, 0x20 (transmitter empty)
	a.b(0x74)       // jz .wait
	a.fix(0, ".wait")
	a.b(0)
	a.b(0x66, 0xba, 0xf8, 0x03) // mov dx, 0x3f8 (data)
	a.b(0x8a, 0x06)             // mov al, [rsi]
	a.b(0xee)                   // out dx, al
	a.b(0x48, 0xff, 0xc6)       // inc rsi
	a.b(0x48, 0xff, 0xc9)       // dec rcx
	a.b(0x75)                   // jnz .byte
	a.fix(0, ".byte")
	a.b(0)
	a.label(".done")
	a.b(0x4c, 0x89, 0xc0) // mov rax, r8
	a.b(0xc3)             // ret
}

// arm64Runtime is the AArch64 runtime, entered at EL1 (the QEMU virt
// board's -kernel convention). hi_halt asks PSCI for SYSTEM_OFF; hi_write
// polls the virt board's PL011 UART at 0x09000000.
func arm64Runtime(a *asm, declared []bool) {
	adr := func(rd uint32, sym string) {
		a.rel(275, sym, 0) // R_AARCH64_ADR_PREL_PG_HI21
		a.w(0x90000000 | rd)
		a.rel(277, sym, 0) // R_AARCH64_ADD_ABS_LO12_NC
		a.w(0x91000000 | rd<<5 | rd)
	}
	a.label(StartSymbol)
	a.w(0xd2a00600) // mov x0, #(3 << 20)
	a.w(0xd5181040) // msr cpacr_el1, x0 (FPEN: FP/SIMD at EL1)
	a.w(0xd5033fdf) // isb
	adr(0, "__hi_vectors")
	a.w(0xd518c000) // msr vbar_el1, x0
	a.w(0xd5033fdf) // isb
	adr(0, "__hi_stack_top")
	a.w(0x9100001f) // mov sp, x0
	adr(0, "__bss_start")
	adr(1, "__bss_end")
	a.label(".clear")
	a.w(0xeb01001f) // cmp x0, x1
	a.fix(1, ".copy")
	a.w(0x54000002) // b.hs .copy
	a.w(0x3800141f) // strb wzr, [x0], #1
	a.fix(2, ".clear")
	a.w(0x14000000) // b .clear
	a.label(".copy")
	adr(0, "__data_load")
	adr(1, "__data_start")
	adr(2, "__data_end")
	a.label(".move")
	a.w(0xeb02003f) // cmp x1, x2
	a.fix(1, ".run")
	a.w(0x54000002) // b.hs .run
	a.w(0x38401403) // ldrb w3, [x0], #1
	a.w(0x38001423) // strb w3, [x1], #1
	a.fix(2, ".move")
	a.w(0x14000000) // b .move
	a.label(".run")
	// Interrupts start once the stack exists.
	for n, ok := range declared {
		if ok && n%4 != 0 {
			a.w(0xd50347ff) // msr daifclr, #7: unmask SError, IRQ and FIQ
			break
		}
	}
	a.rel(283, MainSymbol, 0) // R_AARCH64_CALL26
	a.w(0x94000000)           // bl hi_main
	a.label("hi_halt")
	a.w(0xd2800108, 0xf2b08008) // mov x8, #0x84000008 (movz #8; movk #0x8400, lsl #16)
	a.w(0xaa0803e0)             // mov x0, x8 (PSCI SYSTEM_OFF)
	a.w(0xd4000002)             // hvc #0
	a.label(".park")
	a.w(0xd503205f) // wfe
	a.fix(2, ".park")
	a.w(0x14000000) // b .park
	a.label("hi_write")
	a.w(0xaa0203e3) // mov x3, x2
	a.w(0xd2a12004) // mov x4, #0x09000000
	a.label(".next")
	a.fix(1, ".done")
	a.w(0xb4000002) // cbz x2, .done
	a.label(".busy")
	a.w(0xb9401885) // ldr w5, [x4, #0x18] (UARTFR)
	a.fix(5, ".busy")
	a.w(0x37280005) // tbnz w5, #5, .busy (TXFF)
	a.w(0x38401425) // ldrb w5, [x1], #1
	a.w(0xb9000085) // str w5, [x4] (UARTDR)
	a.w(0xd1000442) // sub x2, x2, #1
	a.fix(2, ".next")
	a.w(0x14000000) // b .next
	a.label(".done")
	a.w(0xaa0303e0) // mov x0, x3
	a.w(0xd65f03c0) // ret
}

// riscvRuntime is the RV64 runtime, entered in S-mode by an SBI
// implementation (OpenSBI). hi_halt calls the SBI System Reset extension
// (a non-zero code reports a system failure); hi_write uses the SBI Debug
// Console extension, falling back to the legacy console_putchar call.
func riscvRuntime(a *asm, declared []bool) {
	la := func(rd uint32, sym string) {
		label := fmt.Sprintf(".la%d", len(a.code))
		a.label(label)
		a.rel(23, sym, 0) // R_RISCV_PCREL_HI20
		a.w(0x17 | rd<<7) // auipc rd, 0
		a.rel(24, label, 0)
		a.w(0x13 | rd<<7 | rd<<15) // addi rd, rd, 0
	}
	const (
		zero, ra, sp, t0, t1, t2, t3 = 0, 1, 2, 5, 6, 7, 28
		a0, a1, a2, a3, a4, a6, a7   = 10, 11, 12, 13, 14, 16, 17
	)
	branch := func(funct3, rs1, rs2 uint32, label string) {
		a.fix(3, label)
		a.w(0x63 | funct3<<12 | rs1<<15 | rs2<<20)
	}
	jump := func(label string) {
		a.fix(4, label)
		a.w(0x6f) // jal zero, label
	}
	addi := func(rd, rs, imm uint32) { a.w(0x13 | rd<<7 | rs<<15 | imm<<20) }
	csr := func(funct3, csr, rd, rs uint32) { a.w(0x73 | rd<<7 | funct3<<12 | rs<<15 | csr<<20) }
	a.label(StartSymbol)
	a.w(0x37 | t0<<7 | 2<<12) // lui t0, 2: sstatus.FS = Initial (bit 13)
	csr(2, 0x100, zero, t0)   // csrs sstatus, t0
	la(t0, "__hi_vectors")
	a.w(0x13 | t0<<7 | 6<<12 | t0<<15 | 1<<20) // ori t0, t0, 1 (vectored)
	csr(1, 0x105, zero, t0)                    // csrw stvec, t0
	la(sp, "__hi_stack_top")
	la(t0, "__bss_start")
	la(t1, "__bss_end")
	a.label(".clear")
	branch(7, t0, t1, ".copy") // bgeu t0, t1
	a.w(0x23 | t0<<15)         // sb zero, 0(t0)
	addi(t0, t0, 1)
	jump(".clear")
	a.label(".copy")
	la(t0, "__data_load")
	la(t1, "__data_start")
	la(t2, "__data_end")
	a.label(".move")
	branch(7, t1, t2, ".run")          // bgeu t1, t2
	a.w(0x03 | t3<<7 | 4<<12 | t0<<15) // lbu t3, 0(t0)
	a.w(0x23 | t1<<15 | t3<<20)        // sb t3, 0(t1)
	addi(t0, t0, 1)
	addi(t1, t1, 1)
	jump(".move")
	a.label(".run")
	// Interrupts start once the stack exists. The timer starts disarmed
	// (the boot firmware may leave it pending): set_timer(-1).
	if declared[5] {
		a.w(0x37|a7<<7|0x54495<<12, 0x13|a7<<7|a7<<15|0xd45<<20) // li a7, 0x54494d45 ("TIME")
		addi(a6, zero, 0)
		addi(a0, zero, 0xfff) // li a0, -1
		a.w(0x73)             // ecall
	}
	mask := uint32(0)
	for n, ok := range declared[1:] {
		if ok {
			mask |= 1 << (n + 1)
		}
	}
	if mask != 0 {
		a.w(0x37 | t0<<7 | (mask+0x800)>>12<<12) // lui t0, %hi(mask)
		addi(t0, t0, mask&0xfff)                 // addi t0, t0, %lo(mask)
		csr(2, 0x104, zero, t0)                  // csrs sie, t0
		a.w(0x73 | 6<<12 | 2<<15 | 0x100<<20)    // csrsi sstatus, 2 (SIE)
	}
	a.rel(19, MainSymbol, 0)   // R_RISCV_CALL_PLT
	a.w(0x17 | ra<<7)          // auipc ra, 0
	a.w(0x67 | ra<<7 | ra<<15) // jalr ra, 0(ra)
	a.label("hi_halt")
	a.w(0x33 | a1<<7 | 3<<12 | zero<<15 | a0<<20) // sltu a1, zero, a0 (reason)
	addi(a0, zero, 0)                             // shutdown
	addi(a6, zero, 0)
	a.w(0x37|a7<<7|0x53525<<12, 0x13|a7<<7|a7<<15|0x354<<20) // li a7, 0x53525354 ("SRST")
	a.w(0x73)                                                // ecall
	a.label(".park")
	a.w(0x10500073) // wfi
	jump(".park")
	a.label("hi_write")
	addi(t0, a1, 0) // buf
	addi(t1, a2, 0) // len
	addi(a0, t1, 0)
	addi(a1, t0, 0)
	addi(a2, zero, 0)
	addi(a6, zero, 0)
	a.w(0x37|a7<<7|0x44424<<12, 0x13|a7<<7|a7<<15|0x34e<<20) // li a7, 0x4442434e ("DBCN")
	a.w(0x73)                                                // ecall
	branch(0, a0, zero, ".done")                             // beq a0, zero: written
	addi(t2, t1, 0)
	a.label(".put")
	branch(0, t2, zero, ".done")
	a.w(0x03 | a0<<7 | 4<<12 | t0<<15) // lbu a0, 0(t0)
	addi(a7, zero, 1)                  // legacy console_putchar
	a.w(0x73)                          // ecall
	addi(t0, t0, 1)
	addi(t2, t2, 0xfff) // addi t2, t2, -1
	jump(".put")
	a.label(".done")
	addi(a0, t1, 0)
	a.w(0x8067) // ret
	// hi_sbi_call(eid, fid, a0, a1, a2) and hi_sbi_value: the SBI calling
	// convention takes the extension in a7 and the function in a6.
	for _, name := range []string{"hi_sbi_call", "hi_sbi_value"} {
		a.label(name)
		addi(a7, a0, 0)
		addi(a6, a1, 0)
		addi(a0, a2, 0)
		addi(a1, a3, 0)
		addi(a2, a4, 0)
		a.w(0x73) // ecall: a0 error, a1 value
		if name == "hi_sbi_value" {
			addi(a0, a1, 0)
		}
		a.w(0x8067) // ret
	}
}

// x86ErrorCode reports the vectors whose exceptions push an error code.
func x86ErrorCode(v int) bool {
	switch v {
	case 8, 10, 11, 12, 13, 14, 17, 21, 29, 30:
		return true
	}
	return false
}

// x86Vectors is the x86-64 vector table: 256 gate addresses (each a stub
// or the shared unhandled one), then the stubs. The CPU pushes 40 bytes
// (and an error code) on a 16-byte aligned stack; with the error code
// dropped and the nine caller-saved registers pushed, the stack is
// aligned again for the call.
func x86Vectors(a *asm, declared []bool) {
	for n, ok := range declared {
		target := ".vec.unhandled"
		if ok {
			target = fmt.Sprintf(".vec.%d", n)
		}
		a.rel(1, target, 0) // R_X86_64_64
		a.b(0, 0, 0, 0, 0, 0, 0, 0)
	}
	saved := [][]byte{{0x50}, {0x51}, {0x52}, {0x56}, {0x57}, {0x41, 0x50}, {0x41, 0x51}, {0x41, 0x52}, {0x41, 0x53}} // push rax rcx rdx rsi rdi r8–r11
	movups := func(load bool, xmm int) {
		op := byte(0x11) // movups [rsp+disp32], xmm
		if load {
			op = 0x10
		}
		if xmm >= 8 {
			a.b(0x44)
		}
		a.b(0x0f, op, 0x84|byte(xmm&7)<<3, 0x24)
		a.b(binary.LittleEndian.AppendUint32(nil, uint32(16*xmm))...)
	}
	for n, ok := range declared {
		if !ok {
			continue
		}
		a.label(fmt.Sprintf(".vec.%d", n))
		if x86ErrorCode(n) {
			a.b(0x48, 0x83, 0xc4, 0x08) // add rsp, 8: drop the error code
		}
		for _, p := range saved {
			a.b(p...)
		}
		a.b(0x48, 0x81, 0xec, 0, 1, 0, 0) // sub rsp, 256
		for x := range 16 {
			movups(false, x)
		}
		a.b(0xfc)                        // cld (the ABI's direction flag)
		a.b(0xe8)                        // call the handler
		a.rel(4, interruptSymbol(n), -4) // R_X86_64_PLT32
		a.b(0, 0, 0, 0)
		for x := range 16 {
			movups(true, x)
		}
		a.b(0x48, 0x81, 0xc4, 0, 1, 0, 0) // add rsp, 256
		for i := len(saved) - 1; i >= 0; i-- {
			p := slices.Clone(saved[i])
			p[len(p)-1] += 8 // pop
			a.b(p...)
		}
		a.b(0x48, 0xcf) // iretq
	}
	a.label(".vec.unhandled")
	a.b(0xbf)
	a.b(binary.LittleEndian.AppendUint32(nil, unhandledInterruptCode)...) // mov edi, 78
	a.b(0xe9)                                                             // jmp hi_halt
	a.rel(2, "hi_halt", -4)
	a.b(0, 0, 0, 0)
}

// arm64Frame is the stub's frame: x0–x18, x29 and x30, ELR_EL1 and
// SPSR_EL1, then the caller-saved SIMD&FP registers v0–v7 and v16–v31.
const arm64Frame = 576

// arm64Vectors is the AArch64 exception vector table, 16 entries of 32
// instructions, and the stubs its entries branch to.
func arm64Vectors(a *asm, declared []bool) {
	for n, ok := range declared {
		start := len(a.code)
		if ok {
			a.fix(2, fmt.Sprintf(".vec.%d", n))
			a.w(0x14000000) // b stub
		} else {
			a.w(0xd2800000 | unhandledInterruptCode<<5) // mov x0, #78
			a.rel(282, "hi_halt", 0)                    // R_AARCH64_JUMP26
			a.w(0x14000000)                             // b hi_halt
		}
		for len(a.code) < start+128 {
			a.w(0xd4200000) // brk #0: never reached
		}
	}
	pairs := func(base uint32, first []uint32, offset uint32, size uint32) {
		for i, r := range first {
			off := offset + uint32(i)*2*size
			a.w(base | (off/size)&0x7f<<15 | (r+1)<<10 | 31<<5 | r)
		}
	}
	gprs := []uint32{0, 2, 4, 6, 8, 10, 12, 14, 16}               // x0/x1 … x16/x17
	qregs := []uint32{0, 2, 4, 6, 16, 18, 20, 22, 24, 26, 28, 30} // v0/v1 … v30/v31
	for n, ok := range declared {
		if !ok {
			continue
		}
		a.label(fmt.Sprintf(".vec.%d", n))
		a.w(0xd1000000 | arm64Frame<<10 | 31<<5 | 31)     // sub sp, sp, #frame
		pairs(0xa9000000, gprs, 0, 8)                     // stp x(2i), x(2i+1), [sp, #16i]
		a.w(0xa9000000 | 144/8<<15 | 29<<10 | 31<<5 | 18) // stp x18, x29, [sp, #144]
		a.w(0xf9000000 | 160/8<<10 | 31<<5 | 30)          // str x30, [sp, #160]
		a.w(0xd5384020)                                   // mrs x0, elr_el1
		a.w(0xd5384001)                                   // mrs x1, spsr_el1
		a.w(0xa9000000 | 176/8<<15 | 1<<10 | 31<<5 | 0)   // stp x0, x1, [sp, #176]
		pairs(0xad000000, qregs, 192, 16)                 // stp q, q, [sp, #192+32i]
		a.rel(283, interruptSymbol(n), 0)                 // R_AARCH64_CALL26
		a.w(0x94000000)                                   // bl handler
		pairs(0xad400000, qregs, 192, 16)                 // ldp q, q
		a.w(0xa9400000 | 176/8<<15 | 1<<10 | 31<<5 | 0)   // ldp x0, x1, [sp, #176]
		a.w(0xd5184020)                                   // msr elr_el1, x0
		a.w(0xd5184001)                                   // msr spsr_el1, x1
		a.w(0xf9400000 | 160/8<<10 | 31<<5 | 30)          // ldr x30, [sp, #160]
		a.w(0xa9400000 | 144/8<<15 | 29<<10 | 31<<5 | 18) // ldp x18, x29, [sp, #144]
		pairs(0xa9400000, gprs, 0, 8)                     // ldp x(2i), x(2i+1)
		a.w(0x91000000 | arm64Frame<<10 | 31<<5 | 31)     // add sp, sp, #frame
		a.w(0xd69f03e0)                                   // eret
	}
}

// riscvFrame is the stub's frame: ra, t0–t6 and a0–a7, sepc and sstatus,
// then the caller-saved F registers ft0–ft11 and fa0–fa7.
const riscvFrame = 304

// riscvVectors is the vectored-mode stvec table, 16 jumps, and the stubs.
func riscvVectors(a *asm, declared []bool) {
	const sp, ra, t0, t1, a0 = 2, 1, 5, 6, 10
	for n, ok := range declared {
		target := ".vec.unhandled"
		if ok {
			target = fmt.Sprintf(".vec.%d", n)
		}
		a.fix(4, target)
		a.w(0x6f) // j target
	}
	store := func(op, funct3, rs2, off uint32) {
		a.w(op | (off&0x1f)<<7 | funct3<<12 | sp<<15 | rs2<<20 | (off>>5)<<25)
	}
	load := func(op, funct3, rd, off uint32) { a.w(op | rd<<7 | funct3<<12 | sp<<15 | off<<20) }
	csr := func(funct3, csr, rd, rs uint32) { a.w(0x73 | rd<<7 | funct3<<12 | rs<<15 | csr<<20) }
	gprs := []uint32{1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31} // ra, t0–t2, a0–a7, t3–t6
	fprs := []uint32{0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31}
	for n, ok := range declared {
		if !ok {
			continue
		}
		a.label(fmt.Sprintf(".vec.%d", n))
		a.w(0x13 | sp<<7 | sp<<15 | (-riscvFrame&0xfff)<<20) // addi sp, sp, -frame
		for i, r := range gprs {
			store(0x23, 3, r, uint32(8*i)) // sd
		}
		csr(2, 0x141, t0, 0) // csrr t0, sepc
		csr(2, 0x100, t1, 0) // csrr t1, sstatus
		store(0x23, 3, t0, 128)
		store(0x23, 3, t1, 136)
		for i, r := range fprs {
			store(0x27, 3, r, uint32(144+8*i)) // fsd
		}
		a.rel(19, interruptSymbol(n), 0) // R_RISCV_CALL_PLT
		a.w(0x17 | ra<<7)                // auipc ra, 0
		a.w(0x67 | ra<<7 | ra<<15)       // jalr ra, 0(ra)
		for i, r := range fprs {
			load(0x07, 3, r, uint32(144+8*i)) // fld
		}
		load(0x03, 3, t0, 128)
		load(0x03, 3, t1, 136)
		csr(1, 0x141, 0, t0) // csrw sepc, t0
		csr(1, 0x100, 0, t1) // csrw sstatus, t1
		for i, r := range gprs {
			load(0x03, 3, r, uint32(8*i)) // ld
		}
		a.w(0x13 | sp<<7 | sp<<15 | riscvFrame<<20) // addi sp, sp, frame
		a.w(0x10200073)                             // sret
	}
	a.label(".vec.unhandled")
	a.w(0x13 | a0<<7 | unhandledInterruptCode<<20) // li a0, 78
	a.rel(19, "hi_halt", 0)                        // R_RISCV_CALL_PLT: tail hi_halt
	a.w(0x17 | t0<<7)                              // auipc t0, 0
	a.w(0x67 | t0<<15)                             // jr t0
}
