//! Freestanding bare-metal startup runtime object (`-none-elf` targets):
//! `_start`, `.bss` zeroing, `.data` copy, `hi_main` call, `hi_halt`,
//! COM1/PL011/SBI `hi_write`, interrupt vector tables / IDT stubs, and
//! `[__hi_arena_start, __hi_arena_end)`.

use std::collections::HashMap;

use object::elf;

use crate::asm::{Asm, FixupKind};
use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection, LinkSymbol, SymSection};
use crate::targets::{
    EF_RISCV_HILANG, EM_AARCH64, EM_RISCV, EM_X86_64, MAIN_SYMBOL, START_SYMBOL, TargetSpec,
};

/// Stack reserved in `.bss` for freestanding images (1 MiB).
pub const RT_STACK_SIZE: u64 = 1 << 20;

/// Default freestanding arena size (64 MiB).
pub const DEFAULT_ARENA_BYTES: u64 = 64 << 20;

/// x86-64 IDT (256 16-byte gates) + 16-byte padded IDTR.
const RT_IDT_SIZE: u64 = 256 * 16 + 16;

/// Halt code used when an unhandled exception/interrupt fires.
pub const UNHANDLED_INTERRUPT_CODE: u32 = 78;

/// Prefix of interrupt handler symbols exported by the program object.
pub const INTERRUPT_PREFIX: &str = "__hi_interrupt_";

/// Absolute symbol naming the program's freestanding arena size in bytes.
pub const ARENA_BYTES_SYMBOL: &str = "__hi_arena_bytes";

/// Returns the ELF symbol name for interrupt handler vector `v`.
#[must_use]
pub fn interrupt_symbol(v: i32) -> String {
    format!("{INTERRUPT_PREFIX}{v}")
}

fn declared_interrupts(objs: &[LinkObject], vectors: usize) -> Result<Vec<bool>, CodegenError> {
    let mut declared = vec![false; vectors];
    for o in objs {
        for s in &o.symbols {
            if !s.global || s.section == SymSection::Undef {
                continue;
            }
            let Some(arg) = s.name.strip_prefix(INTERRUPT_PREFIX) else {
                continue;
            };
            let v: usize = arg.parse().map_err(|_| {
                CodegenError::codegen(format!(
                    "{}: vector table has entries 0..{}",
                    s.name,
                    vectors - 1
                ))
            })?;
            if v >= vectors {
                return Err(CodegenError::codegen(format!(
                    "{}: vector table has entries 0..{}",
                    s.name,
                    vectors - 1
                )));
            }
            if declared[v] {
                return Err(CodegenError::codegen(format!(
                    "two objects handle interrupt<{v}>"
                )));
            }
            declared[v] = true;
        }
    }
    Ok(declared)
}

fn arena_bytes(objs: &[LinkObject]) -> Result<u64, CodegenError> {
    for o in objs {
        for s in &o.symbols {
            if s.name == ARENA_BYTES_SYMBOL && s.section == SymSection::Abs && s.global {
                return Ok(s.value);
            }
        }
    }
    Err(CodegenError::codegen(format!(
        "no object gives the freestanding arena size ({ARENA_BYTES_SYMBOL})"
    )))
}

/// Assembles the freestanding runtime [`LinkObject`] for `target` matching the
/// interrupt handlers and arena size declared by `objs`.
pub fn build_runtime_object(
    target: &TargetSpec,
    objs: &[LinkObject],
) -> Result<LinkObject, CodegenError> {
    let mut arena = arena_bytes(objs)?;
    let (vectors, vec_align) = match target.machine {
        EM_X86_64 => (256usize, 16u64),
        EM_AARCH64 => (16usize, 2048u64),
        EM_RISCV => (16usize, 256u64),
        _ => {
            return Err(CodegenError::codegen(format!(
                "{} has no freestanding runtime",
                target.triple
            )));
        }
    };
    let declared = declared_interrupts(objs, vectors)?;
    let mut a = Asm::default();
    let mut v = Asm::default();
    match target.machine {
        EM_X86_64 => {
            x86_runtime(&mut a, &declared);
            x86_vectors(&mut v, &declared);
        }
        EM_AARCH64 => {
            arm64_runtime(&mut a, &declared);
            arm64_vectors(&mut v, &declared);
        }
        EM_RISCV => {
            riscv_runtime(&mut a, &declared);
            riscv_vectors(&mut v, &declared);
        }
        _ => unreachable!(),
    }
    a.resolve()?;
    v.resolve()?;

    let flags = if target.machine == EM_RISCV {
        EF_RISCV_HILANG
    } else {
        0
    };
    let mut o = LinkObject::new("hilang-runtime.o", target.machine, 0, flags);
    let text_sec = o.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: a.code,
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let vec_sec = o.add_section(LinkSection {
        name: ".text.vectors".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: v.code,
        size: 0,
        align: vec_align,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    arena = (arena + 15) & !15;
    let mut bss_size = RT_STACK_SIZE + arena;
    if target.machine == EM_X86_64 {
        bss_size += RT_IDT_SIZE;
    }
    let bss_sec = o.add_section(LinkSection {
        name: ".bss".to_owned(),
        sh_type: elf::SHT_NOBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: Vec::new(),
        size: bss_size,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    let mut syms: HashMap<String, usize> = HashMap::new();
    let mut define = |name: &str, sec: usize, value: u64, global: bool, sym_type: u8| {
        let idx = o.add_symbol(LinkSymbol {
            name: name.to_owned(),
            section: SymSection::Section(sec),
            value,
            size: 0,
            global,
            weak: false,
            sym_type,
        });
        syms.insert(name.to_owned(), idx);
    };

    let mut globals = vec![START_SYMBOL, "hi_halt", "hi_write"];
    if target.machine == EM_RISCV {
        globals.extend_from_slice(&["hi_sbi_call", "hi_sbi_value"]);
    }
    for name in globals {
        let off = a.labels[name] as u64;
        define(name, text_sec, off, true, elf::STT_FUNC.0);
    }
    define("__hi_vectors", vec_sec, 0, true, elf::STT_OBJECT.0);
    define("__hi_stack_top", bss_sec, RT_STACK_SIZE, false, elf::STT_OBJECT.0);
    define("__hi_arena_start", bss_sec, RT_STACK_SIZE, true, elf::STT_OBJECT.0);
    define(
        "__hi_arena_end",
        bss_sec,
        RT_STACK_SIZE + arena,
        true,
        elf::STT_OBJECT.0,
    );
    if target.machine == EM_X86_64 {
        define("__hi_idt", bss_sec, RT_STACK_SIZE + arena, false, elf::STT_OBJECT.0);
        define(
            "__hi_idtr",
            bss_sec,
            RT_STACK_SIZE + arena + 256 * 16,
            false,
            elf::STT_OBJECT.0,
        );
    }

    // Export local `.` labels deterministically (BTreeMap iteration order) for relocations.
    for (labels, sec) in [(&a.labels, text_sec), (&v.labels, vec_sec)] {
        for (name, &at) in labels {
            if !syms.contains_key(name) && name.starts_with('.') {
                let idx = o.add_symbol(LinkSymbol {
                    name: name.clone(),
                    section: SymSection::Section(sec),
                    value: at as u64,
                    size: 0,
                    global: false,
                    weak: false,
                    sym_type: elf::STT_NOTYPE.0,
                });
                syms.insert(name.clone(), idx);
            }
        }
    }

    for (relocs, sec) in [(&a.relocs, text_sec), (&v.relocs, vec_sec)] {
        for r in relocs {
            let sym = if let Some(&s) = syms.get(&r.symbol) {
                s
            } else {
                let s = o.add_symbol(LinkSymbol {
                    name: r.symbol.clone(),
                    section: SymSection::Undef,
                    value: 0,
                    size: 0,
                    global: true,
                    weak: false,
                    sym_type: elf::STT_NOTYPE.0,
                });
                syms.insert(r.symbol.clone(), s);
                s
            };
            o.sections[sec].relocs.push(LinkReloc {
                offset: r.at as u64,
                r_type: r.r_type,
                symbol: Some(sym),
                addend: r.addend,
            });
        }
    }

    Ok(o)
}

fn x86_runtime(a: &mut Asm, declared: &[bool]) {
    let lea = |a: &mut Asm, modrm: u8, sym: &str| {
        a.bytes(&[0x48, 0x8d, modrm]);
        a.rel(elf::R_X86_64_PC32.0, sym, -4);
        a.bytes(&[0, 0, 0, 0]);
    };
    a.label(START_SYMBOL);
    lea(a, 0x25, "__hi_stack_top"); // lea rsp
    lea(a, 0x3d, "__bss_start"); // lea rdi
    lea(a, 0x0d, "__bss_end"); // lea rcx
    a.bytes(&[0x48, 0x29, 0xf9]); // sub rcx, rdi
    a.bytes(&[0x31, 0xc0]); // xor eax, eax
    a.byte(0xfc); // cld
    a.bytes(&[0xf3, 0xaa]); // rep stosb
    lea(a, 0x35, "__data_load"); // lea rsi
    lea(a, 0x3d, "__data_start"); // lea rdi
    lea(a, 0x0d, "__data_end"); // lea rcx
    a.bytes(&[0x48, 0x29, 0xf9]); // sub rcx, rdi
    a.bytes(&[0xf3, 0xa4]); // rep movsb

    // Build 256-entry 64-bit IDT from __hi_vectors.
    lea(a, 0x35, "__hi_vectors"); // lea rsi
    lea(a, 0x3d, "__hi_idt"); // lea rdi
    a.bytes(&[0xb9, 0, 1, 0, 0]); // mov ecx, 256
    a.bytes(&[0x8c, 0xca]); // mov edx, cs
    a.label(".gate");
    a.bytes(&[0x48, 0x8b, 0x06]); // mov rax, [rsi]
    a.bytes(&[0x66, 0x89, 0x07]); // mov [rdi], ax
    a.bytes(&[0x66, 0x89, 0x57, 0x02]); // mov [rdi+2], dx
    a.bytes(&[0x66, 0xc7, 0x47, 0x04, 0x00, 0x8e]); // mov word [rdi+4], 0x8e00
    a.bytes(&[0x48, 0xc1, 0xe8, 0x10]); // shr rax, 16
    a.bytes(&[0x66, 0x89, 0x47, 0x06]); // mov [rdi+6], ax
    a.bytes(&[0x48, 0xc1, 0xe8, 0x10]); // shr rax, 16
    a.bytes(&[0x89, 0x47, 0x08]); // mov [rdi+8], eax
    a.bytes(&[0xc7, 0x47, 0x0c, 0, 0, 0, 0]); // mov dword [rdi+12], 0
    a.bytes(&[0x48, 0x83, 0xc6, 0x08]); // add rsi, 8
    a.bytes(&[0x48, 0x83, 0xc7, 0x10]); // add rdi, 16
    a.bytes(&[0xff, 0xc9]); // dec ecx
    a.byte(0x75); // jnz .gate
    a.fix(FixupKind::X86Rel8, ".gate");
    a.byte(0);

    lea(a, 0x05, "__hi_idtr"); // lea rax
    a.bytes(&[0x66, 0xc7, 0x00, 0xff, 0x0f]); // mov word [rax], 4095
    lea(a, 0x0d, "__hi_idt"); // lea rcx
    a.bytes(&[0x48, 0x89, 0x48, 0x02]); // mov [rax+2], rcx
    a.bytes(&[0x0f, 0x01, 0x18]); // lidt [rax]
    if declared[32..].contains(&true) {
        a.byte(0xfb); // sti
    }
    a.byte(0xe8); // call hi_main
    a.rel(elf::R_X86_64_PLT32.0, MAIN_SYMBOL, -4);
    a.bytes(&[0, 0, 0, 0]);
    a.bytes(&[0x89, 0xc7]); // mov edi, eax

    a.label("hi_halt");
    a.bytes(&[0x89, 0xf8]); // mov eax, edi
    a.bytes(&[0xe6, 0xf4]); // out 0xf4, al (QEMU isa-debug-exit)
    a.byte(0xfa); // cli
    a.label(".park");
    a.byte(0xf4); // hlt
    a.byte(0xeb); // jmp .park
    a.fix(FixupKind::X86Rel8, ".park");
    a.byte(0);

    // COM1 UART (0x3f8 data, 0x3fd line status).
    a.label("hi_write");
    a.bytes(&[0x49, 0x89, 0xd0]); // mov r8, rdx
    a.bytes(&[0x48, 0x89, 0xd1]); // mov rcx, rdx
    a.bytes(&[0x48, 0x85, 0xc9]); // test rcx, rcx
    a.byte(0x74); // jz .done
    a.fix(FixupKind::X86Rel8, ".done");
    a.byte(0);
    a.label(".byte");
    a.bytes(&[0x66, 0xba, 0xfd, 0x03]); // mov dx, 0x3fd
    a.label(".wait");
    a.byte(0xec); // in al, dx
    a.bytes(&[0xa8, 0x20]); // test al, 0x20
    a.byte(0x74); // jz .wait
    a.fix(FixupKind::X86Rel8, ".wait");
    a.byte(0);
    a.bytes(&[0x66, 0xba, 0xf8, 0x03]); // mov dx, 0x3f8
    a.bytes(&[0x8a, 0x06]); // mov al, [rsi]
    a.byte(0xee); // out dx, al
    a.bytes(&[0x48, 0xff, 0xc6]); // inc rsi
    a.bytes(&[0x48, 0xff, 0xc9]); // dec rcx
    a.byte(0x75); // jnz .byte
    a.fix(FixupKind::X86Rel8, ".byte");
    a.byte(0);
    a.label(".done");
    a.bytes(&[0x4c, 0x89, 0xc0]); // mov rax, r8
    a.byte(0xc3); // ret
}

fn x86_has_error_code(v: usize) -> bool {
    matches!(v, 8 | 10 | 11 | 12 | 13 | 14 | 17 | 21 | 29 | 30)
}

fn x86_vectors(a: &mut Asm, declared: &[bool]) {
    for (n, &ok) in declared.iter().enumerate() {
        let target = if ok {
            format!(".vec.{n}")
        } else {
            ".vec.unhandled".to_owned()
        };
        a.rel(elf::R_X86_64_64.0, target, 0);
        a.bytes(&[0; 8]);
    }
    let saved: &[&[u8]] = &[
        &[0x50],
        &[0x51],
        &[0x52],
        &[0x56],
        &[0x57],
        &[0x41, 0x50],
        &[0x41, 0x51],
        &[0x41, 0x52],
        &[0x41, 0x53],
    ];
    let movups = |a: &mut Asm, load: bool, xmm: u32| {
        let op = if load { 0x10u8 } else { 0x11u8 };
        if xmm >= 8 {
            a.byte(0x44);
        }
        a.bytes(&[0x0f, op, 0x84 | (((xmm & 7) as u8) << 3), 0x24]);
        a.bytes(&(16 * xmm).to_le_bytes());
    };
    for (n, &ok) in declared.iter().enumerate() {
        if !ok {
            continue;
        }
        a.label(format!(".vec.{n}"));
        if x86_has_error_code(n) {
            a.bytes(&[0x48, 0x83, 0xc4, 0x08]); // add rsp, 8
        }
        for p in saved {
            a.bytes(p);
        }
        a.bytes(&[0x48, 0x81, 0xec, 0, 1, 0, 0]); // sub rsp, 256
        for x in 0..16 {
            movups(a, false, x);
        }
        a.byte(0xfc); // cld
        a.byte(0xe8); // call handler
        a.rel(elf::R_X86_64_PLT32.0, interrupt_symbol(n as i32), -4);
        a.bytes(&[0, 0, 0, 0]);
        for x in 0..16 {
            movups(a, true, x);
        }
        a.bytes(&[0x48, 0x81, 0xc4, 0, 1, 0, 0]); // add rsp, 256
        for p in saved.iter().rev() {
            let mut pop = (*p).to_vec();
            *pop.last_mut().unwrap() += 8;
            a.bytes(&pop);
        }
        a.bytes(&[0x48, 0xcf]); // iretq
    }
    a.label(".vec.unhandled");
    a.byte(0xbf);
    a.bytes(&UNHANDLED_INTERRUPT_CODE.to_le_bytes()); // mov edi, 78
    a.byte(0xe9); // jmp hi_halt
    a.rel(elf::R_X86_64_PC32.0, "hi_halt", -4);
    a.bytes(&[0, 0, 0, 0]);
}

fn arm64_runtime(a: &mut Asm, declared: &[bool]) {
    let adr = |a: &mut Asm, rd: u32, sym: &str| {
        a.rel(elf::R_AARCH64_ADR_PREL_PG_HI21.0, sym, 0);
        a.word(0x9000_0000 | rd);
        a.rel(elf::R_AARCH64_ADD_ABS_LO12_NC.0, sym, 0);
        a.word(0x9100_0000 | (rd << 5) | rd);
    };
    a.label(START_SYMBOL);
    a.word(0xd2a0_0600); // mov x0, #(3 << 20)
    a.word(0xd518_1040); // msr cpacr_el1, x0
    a.word(0xd503_3fdf); // isb
    adr(a, 0, "__hi_vectors");
    a.word(0xd518_c000); // msr vbar_el1, x0
    a.word(0xd503_3fdf); // isb
    adr(a, 0, "__hi_stack_top");
    a.word(0x9100_001f); // mov sp, x0
    adr(a, 0, "__bss_start");
    adr(a, 1, "__bss_end");
    a.label(".clear");
    a.word(0xeb01_001f); // cmp x0, x1
    a.fix(FixupKind::A64Imm19, ".copy");
    a.word(0x5400_0002); // b.hs .copy
    a.word(0x3800_141f); // strb wzr, [x0], #1
    a.fix(FixupKind::A64Imm26, ".clear");
    a.word(0x1400_0000); // b .clear
    a.label(".copy");
    adr(a, 0, "__data_load");
    adr(a, 1, "__data_start");
    adr(a, 2, "__data_end");
    a.label(".move");
    a.word(0xeb02_003f); // cmp x1, x2
    a.fix(FixupKind::A64Imm19, ".run");
    a.word(0x5400_0002); // b.hs .run
    a.word(0x3840_1403); // ldrb w3, [x0], #1
    a.word(0x3800_1423); // strb w3, [x1], #1
    a.fix(FixupKind::A64Imm26, ".move");
    a.word(0x1400_0000); // b .move
    a.label(".run");
    for (n, &ok) in declared.iter().enumerate() {
        if ok && n % 4 != 0 {
            a.word(0xd503_47ff); // msr daifclr, #7
            break;
        }
    }
    a.rel(elf::R_AARCH64_CALL26.0, MAIN_SYMBOL, 0);
    a.word(0x9400_0000); // bl hi_main
    a.label("hi_halt");
    a.words(&[0xd280_0108, 0xf2b0_8008]); // mov x8, #0x84000008 (PSCI SYSTEM_OFF)
    a.word(0xaa08_03e0); // mov x0, x8
    a.word(0xd400_0002); // hvc #0
    a.label(".park");
    a.word(0xd503_205f); // wfe
    a.fix(FixupKind::A64Imm26, ".park");
    a.word(0x1400_0000); // b .park

    // PL011 UART at 0x0900_0000.
    a.label("hi_write");
    a.word(0xaa02_03e3); // mov x3, x2
    a.word(0xd2a1_2004); // mov x4, #0x09000000
    a.label(".next");
    a.fix(FixupKind::A64Imm19, ".done");
    a.word(0xb400_0002); // cbz x2, .done
    a.label(".busy");
    a.word(0xb940_1885); // ldr w5, [x4, #0x18] (UARTFR)
    a.fix(FixupKind::A64Imm14, ".busy");
    a.word(0x3728_0005); // tbnz w5, #5, .busy (TXFF)
    a.word(0x3840_1425); // ldrb w5, [x1], #1
    a.word(0xb900_0085); // str w5, [x4] (UARTDR)
    a.word(0xd100_0442); // sub x2, x2, #1
    a.fix(FixupKind::A64Imm26, ".next");
    a.word(0x1400_0000); // b .next
    a.label(".done");
    a.word(0xaa03_03e0); // mov x0, x3
    a.word(0xd65f_03c0); // ret
}

const ARM64_FRAME: u32 = 576;

fn arm64_vectors(a: &mut Asm, declared: &[bool]) {
    for (n, &ok) in declared.iter().enumerate() {
        let start = a.code.len();
        if ok {
            a.fix(FixupKind::A64Imm26, format!(".vec.{n}"));
            a.word(0x1400_0000); // b stub
        } else {
            a.word(0xd280_0000 | (UNHANDLED_INTERRUPT_CODE << 5));
            a.rel(elf::R_AARCH64_JUMP26.0, "hi_halt", 0);
            a.word(0x1400_0000); // b hi_halt
        }
        while a.code.len() < start + 128 {
            a.word(0xd420_0000); // brk #0
        }
    }
    let pairs = |a: &mut Asm, base: u32, first: &[u32], offset: u32, size: u32| {
        for (i, &r) in first.iter().enumerate() {
            let off = offset + (i as u32) * 2 * size;
            a.word(base | (((off / size) & 0x7f) << 15) | ((r + 1) << 10) | (31 << 5) | r);
        }
    };
    let gprs = [0, 2, 4, 6, 8, 10, 12, 14, 16];
    let qregs = [0, 2, 4, 6, 16, 18, 20, 22, 24, 26, 28, 30];
    for (n, &ok) in declared.iter().enumerate() {
        if !ok {
            continue;
        }
        a.label(format!(".vec.{n}"));
        a.word(0xd100_0000 | (ARM64_FRAME << 10) | (31 << 5) | 31);
        pairs(a, 0xa900_0000, &gprs, 0, 8);
        a.word(0xa900_0000 | ((144 / 8) << 15) | (29 << 10) | (31 << 5) | 18);
        a.word(0xf900_0000 | ((160 / 8) << 10) | (31 << 5) | 30);
        a.word(0xd538_4020); // mrs x0, elr_el1
        a.word(0xd538_4001); // mrs x1, spsr_el1
        a.word(0xa900_0000 | ((176 / 8) << 15) | (1 << 10) | (31 << 5));
        pairs(a, 0xad00_0000, &qregs, 192, 16);
        a.rel(elf::R_AARCH64_CALL26.0, interrupt_symbol(n as i32), 0);
        a.word(0x9400_0000); // bl handler
        pairs(a, 0xad40_0000, &qregs, 192, 16);
        a.word(0xa940_0000 | ((176 / 8) << 15) | (1 << 10) | (31 << 5));
        a.word(0xd518_4020); // msr elr_el1, x0
        a.word(0xd518_4001); // msr spsr_el1, x1
        a.word(0xf940_0000 | ((160 / 8) << 10) | (31 << 5) | 30);
        a.word(0xa940_0000 | ((144 / 8) << 15) | (29 << 10) | (31 << 5) | 18);
        pairs(a, 0xa940_0000, &gprs, 0, 8);
        a.word(0x9100_0000 | (ARM64_FRAME << 10) | (31 << 5) | 31);
        a.word(0xd69f_03e0); // eret
    }
}

fn riscv_runtime(a: &mut Asm, declared: &[bool]) {
    const ZERO: u32 = 0;
    const RA: u32 = 1;
    const SP: u32 = 2;
    const T0: u32 = 5;
    const T1: u32 = 6;
    const T2: u32 = 7;
    const T3: u32 = 28;
    const A0: u32 = 10;
    const A1: u32 = 11;
    const A2: u32 = 12;
    const A3: u32 = 13;
    const A4: u32 = 14;
    const A6: u32 = 16;
    const A7: u32 = 17;

    let la = |a: &mut Asm, rd: u32, sym: &str| {
        let label = format!(".la{}", a.code.len());
        a.label(label.clone());
        a.rel(elf::R_RISCV_PCREL_HI20.0, sym, 0);
        a.word(0x17 | (rd << 7));
        a.rel(elf::R_RISCV_PCREL_LO12_I.0, label, 0);
        a.word(0x13 | (rd << 7) | (rd << 15));
    };
    let branch = |a: &mut Asm, funct3: u32, rs1: u32, rs2: u32, label: &str| {
        a.fix(FixupKind::RvBType, label);
        a.word(0x63 | (funct3 << 12) | (rs1 << 15) | (rs2 << 20));
    };
    let jump = |a: &mut Asm, label: &str| {
        a.fix(FixupKind::RvJType, label);
        a.word(0x6f);
    };
    let addi = |a: &mut Asm, rd: u32, rs: u32, imm: u32| {
        a.word(0x13 | (rd << 7) | (rs << 15) | ((imm & 0xfff) << 20));
    };
    let csr = |a: &mut Asm, funct3: u32, csr_num: u32, rd: u32, rs: u32| {
        a.word(0x73 | (rd << 7) | (funct3 << 12) | (rs << 15) | (csr_num << 20));
    };

    a.label(START_SYMBOL);
    a.word(0x37 | (T0 << 7) | (2 << 12)); // lui t0, 2 (sstatus.FS)
    csr(a, 2, 0x100, ZERO, T0); // csrs sstatus, t0
    la(a, T0, "__hi_vectors");
    a.word(0x13 | (T0 << 7) | (6 << 12) | (T0 << 15) | (1 << 20)); // ori t0, t0, 1
    csr(a, 1, 0x105, ZERO, T0); // csrw stvec, t0
    la(a, SP, "__hi_stack_top");
    la(a, T0, "__bss_start");
    la(a, T1, "__bss_end");
    a.label(".clear");
    branch(a, 7, T0, T1, ".copy");
    a.word(0x23 | (T0 << 15)); // sb zero, 0(t0)
    addi(a, T0, T0, 1);
    jump(a, ".clear");
    a.label(".copy");
    la(a, T0, "__data_load");
    la(a, T1, "__data_start");
    la(a, T2, "__data_end");
    a.label(".move");
    branch(a, 7, T1, T2, ".run");
    a.word(0x03 | (T3 << 7) | (4 << 12) | (T0 << 15)); // lbu t3, 0(t0)
    a.word(0x23 | (T1 << 15) | (T3 << 20)); // sb t3, 0(t1)
    addi(a, T0, T0, 1);
    addi(a, T1, T1, 1);
    jump(a, ".move");
    a.label(".run");
    if declared.get(5).copied().unwrap_or(false) {
        a.words(&[
            0x37 | (A7 << 7) | (0x54495 << 12),
            0x13 | (A7 << 7) | (A7 << 15) | (0xd45 << 20),
        ]);
        addi(a, A6, ZERO, 0);
        addi(a, A0, ZERO, 0xfff);
        a.word(0x73); // ecall
    }
    let mut mask = 0u32;
    for (n, &ok) in declared[1..].iter().enumerate() {
        if ok {
            mask |= 1 << (n + 1);
        }
    }
    if mask != 0 {
        a.word(0x37 | (T0 << 7) | (((mask + 0x800) >> 12) << 12));
        addi(a, T0, T0, mask & 0xfff);
        csr(a, 2, 0x104, ZERO, T0); // csrs sie, t0
        a.word(0x73 | (6 << 12) | (2 << 15) | (0x100 << 20)); // csrsi sstatus, 2
    }
    a.rel(elf::R_RISCV_CALL_PLT.0, MAIN_SYMBOL, 0);
    a.word(0x17 | (RA << 7));
    a.word(0x67 | (RA << 7) | (RA << 15));
    a.label("hi_halt");
    a.word(0x33 | (A1 << 7) | (3 << 12) | (ZERO << 15) | (A0 << 20)); // sltu a1, zero, a0
    addi(a, A0, ZERO, 0);
    addi(a, A6, ZERO, 0);
    a.words(&[
        0x37 | (A7 << 7) | (0x53525 << 12),
        0x13 | (A7 << 7) | (A7 << 15) | (0x354 << 20),
    ]); // SRST
    a.word(0x73);
    a.label(".park");
    a.word(0x1050_0073); // wfi
    jump(a, ".park");

    // SBI Debug Console + legacy console_putchar fallback.
    a.label("hi_write");
    addi(a, T0, A1, 0);
    addi(a, T1, A2, 0);
    addi(a, A0, T1, 0);
    addi(a, A1, T0, 0);
    addi(a, A2, ZERO, 0);
    addi(a, A6, ZERO, 0);
    a.words(&[
        0x37 | (A7 << 7) | (0x44424 << 12),
        0x13 | (A7 << 7) | (A7 << 15) | (0x34e << 20),
    ]); // DBCN
    a.word(0x73);
    branch(a, 0, A0, ZERO, ".done");
    addi(a, T2, T1, 0);
    a.label(".put");
    branch(a, 0, T2, ZERO, ".done");
    a.word(0x03 | (A0 << 7) | (4 << 12) | (T0 << 15)); // lbu a0, 0(t0)
    addi(a, A7, ZERO, 1); // legacy console_putchar
    a.word(0x73);
    addi(a, T0, T0, 1);
    addi(a, T2, T2, 0xfff);
    jump(a, ".put");
    a.label(".done");
    addi(a, A0, T1, 0);
    a.word(0x0000_8067); // ret

    for name in ["hi_sbi_call", "hi_sbi_value"] {
        a.label(name);
        addi(a, A7, A0, 0);
        addi(a, A6, A1, 0);
        addi(a, A0, A2, 0);
        addi(a, A1, A3, 0);
        addi(a, A2, A4, 0);
        a.word(0x73);
        if name == "hi_sbi_value" {
            addi(a, A0, A1, 0);
        }
        a.word(0x0000_8067); // ret
    }
}

const RISCV_FRAME: i32 = 304;

fn riscv_vectors(a: &mut Asm, declared: &[bool]) {
    const SP: u32 = 2;
    const RA: u32 = 1;
    const T0: u32 = 5;
    const T1: u32 = 6;
    const A0: u32 = 10;

    for (n, &ok) in declared.iter().enumerate() {
        let target = if ok {
            format!(".vec.{n}")
        } else {
            ".vec.unhandled".to_owned()
        };
        a.fix(FixupKind::RvJType, target);
        a.word(0x6f);
    }
    let store = |a: &mut Asm, op: u32, funct3: u32, rs2: u32, off: u32| {
        a.word(
            op | ((off & 0x1f) << 7)
                | (funct3 << 12)
                | (SP << 15)
                | (rs2 << 20)
                | ((off >> 5) << 25),
        );
    };
    let load = |a: &mut Asm, op: u32, funct3: u32, rd: u32, off: u32| {
        a.word(op | (rd << 7) | (funct3 << 12) | (SP << 15) | (off << 20));
    };
    let csr = |a: &mut Asm, funct3: u32, csr_num: u32, rd: u32, rs: u32| {
        a.word(0x73 | (rd << 7) | (funct3 << 12) | (rs << 15) | (csr_num << 20));
    };
    let gprs = [1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31];
    let fprs = [
        0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31,
    ];

    for (n, &ok) in declared.iter().enumerate() {
        if !ok {
            continue;
        }
        a.label(format!(".vec.{n}"));
        let neg = ((-RISCV_FRAME) as u32) & 0xfff;
        a.word(0x13 | (SP << 7) | (SP << 15) | (neg << 20));
        for (i, &r) in gprs.iter().enumerate() {
            store(a, 0x23, 3, r, (8 * i) as u32);
        }
        csr(a, 2, 0x141, T0, 0); // csrr t0, sepc
        csr(a, 2, 0x100, T1, 0); // csrr t1, sstatus
        store(a, 0x23, 3, T0, 128);
        store(a, 0x23, 3, T1, 136);
        for (i, &r) in fprs.iter().enumerate() {
            store(a, 0x27, 3, r, (144 + 8 * i) as u32); // fsd
        }
        a.rel(elf::R_RISCV_CALL_PLT.0, interrupt_symbol(n as i32), 0);
        a.word(0x17 | (RA << 7));
        a.word(0x67 | (RA << 7) | (RA << 15));
        for (i, &r) in fprs.iter().enumerate() {
            load(a, 0x07, 3, r, (144 + 8 * i) as u32); // fld
        }
        load(a, 0x03, 3, T0, 128);
        load(a, 0x03, 3, T1, 136);
        csr(a, 1, 0x141, 0, T0); // csrw sepc, t0
        csr(a, 1, 0x100, 0, T1); // csrw sstatus, t1
        for (i, &r) in gprs.iter().enumerate() {
            load(a, 0x03, 3, r, (8 * i) as u32);
        }
        a.word(0x13 | (SP << 7) | (SP << 15) | ((RISCV_FRAME as u32) << 20));
        a.word(0x1020_0073); // sret
    }
    a.label(".vec.unhandled");
    a.word(0x13 | (A0 << 7) | (UNHANDLED_INTERRUPT_CODE << 20));
    a.rel(elf::R_RISCV_CALL_PLT.0, "hi_halt", 0);
    a.word(0x17 | (T0 << 7));
    a.word(0x67 | (T0 << 15)); // jr t0
}
