//! Foreign C startup object (`hilang-crt.o`): `__hi_crt_start`, static `PT_TLS`
//! initialization, `AT_RANDOM` stack-protector canary (`%fs:0x28` and
//! `__stack_chk_guard`), `.preinit_array`/`.init_array` execution, and
//! `__stack_chk_fail`.

use std::collections::HashMap;

use hi_manifest::encode_elf_note_le;
use object::elf;

use crate::asm::{Asm, FixupKind};
use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection, LinkSymbol, SymSection};
use crate::targets::{
    EF_RISCV_HILANG, EM_AARCH64, EM_RISCV, EM_X86_64, START_SYMBOL, TargetSpec,
};

pub const CRT_START_SYMBOL: &str = "__hi_crt_start";
pub const STACK_GUARD_SYMBOL: &str = "__stack_chk_guard";
pub const STACK_FAIL_SYMBOL: &str = "__stack_chk_fail";
const SMASH_MESSAGE: &str = "*** stack smashing detected ***\n";
const AT_RANDOM: u8 = 25;
const CRT_MESSAGE_SYMBOL: &str = ".Lhi_crt_smash";
const CRT_OBJECT_NAME: &str = "hilang-crt.o";
const X86_ARCH_SET_FS: u16 = 0x1002;
pub const STACK_SMASH_EXIT_CODE: u8 = 81;
/// x86-64 CET Indirect Branch Tracking landing pad (`endbr64`, safe HINT-NOP on pre-CET CPUs).
const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];

fn crt_x86_cet_property() -> Vec<u8> {
    // GNU_PROPERTY_X86_FEATURE_1_AND = IBT (1) | SHSTK (2) = 3.
    let mut desc = Vec::with_capacity(16);
    desc.extend_from_slice(&0xc000_0002u32.to_le_bytes()); // GNU_PROPERTY_X86_FEATURE_1_AND
    desc.extend_from_slice(&4u32.to_le_bytes());
    desc.extend_from_slice(&3u32.to_le_bytes()); // IBT | SHSTK
    desc.extend_from_slice(&0u32.to_le_bytes()); // 8-byte alignment padding
    encode_elf_note_le("GNU", 5, &desc) // NT_GNU_PROPERTY_TYPE_0
}

/// Assembles the foreign-C startup [`LinkObject`] for a hosted Linux target.
pub fn build_crt_object(target: &TargetSpec) -> Result<LinkObject, CodegenError> {
    let mut a = Asm::default();
    match target.machine {
        EM_X86_64 => x86_crt(&mut a),
        EM_AARCH64 => arm64_crt(&mut a),
        EM_RISCV => riscv_crt(&mut a),
        _ => {
            return Err(CodegenError::codegen(format!(
                "{} links no C code",
                target.triple
            )));
        }
    }
    a.resolve()?;

    let flags = if target.machine == EM_RISCV {
        EF_RISCV_HILANG
    } else {
        0
    };
    let mut o = LinkObject::new(CRT_OBJECT_NAME, target.machine, target.osabi, flags);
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
    let ro_sec = o.add_section(LinkSection {
        name: ".rodata".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0,
        data: SMASH_MESSAGE.as_bytes().to_vec(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let bss_sec = o.add_section(LinkSection {
        name: ".bss".to_owned(),
        sh_type: elf::SHT_NOBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: Vec::new(),
        size: 8,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    let mut syms: HashMap<String, usize> = HashMap::new();
    let start_sym = o.add_symbol(LinkSymbol {
        name: CRT_START_SYMBOL.to_owned(),
        section: SymSection::Section(text_sec),
        value: a.labels[CRT_START_SYMBOL] as u64,
        size: 0,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let fail_sym = o.add_symbol(LinkSymbol {
        name: STACK_FAIL_SYMBOL.to_owned(),
        section: SymSection::Section(text_sec),
        value: a.labels[STACK_FAIL_SYMBOL] as u64,
        size: 0,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let msg_sym = o.add_symbol(LinkSymbol {
        name: CRT_MESSAGE_SYMBOL.to_owned(),
        section: SymSection::Section(ro_sec),
        value: 0,
        size: SMASH_MESSAGE.len() as u64,
        global: false,
        weak: false,
        sym_type: elf::STT_OBJECT.0,
    });
    let guard_sym = o.add_symbol(LinkSymbol {
        name: STACK_GUARD_SYMBOL.to_owned(),
        section: SymSection::Section(bss_sec),
        value: 0,
        size: 8,
        global: true,
        weak: false,
        sym_type: elf::STT_OBJECT.0,
    });
    syms.insert(CRT_START_SYMBOL.to_owned(), start_sym);
    syms.insert(STACK_FAIL_SYMBOL.to_owned(), fail_sym);
    syms.insert(CRT_MESSAGE_SYMBOL.to_owned(), msg_sym);
    syms.insert(STACK_GUARD_SYMBOL.to_owned(), guard_sym);

    for (name, &at) in &a.labels {
        if !syms.contains_key(name) && name.starts_with('.') {
            let idx = o.add_symbol(LinkSymbol {
                name: name.clone(),
                section: SymSection::Section(text_sec),
                value: at as u64,
                size: 0,
                global: false,
                weak: false,
                sym_type: elf::STT_NOTYPE.0,
            });
            syms.insert(name.clone(), idx);
        }
    }

    for r in &a.relocs {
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
        o.sections[text_sec].relocs.push(LinkReloc {
            offset: r.at as u64,
            r_type: r.r_type,
            symbol: Some(sym),
            addend: r.addend,
        });
    }

    if target.machine == EM_X86_64 {
        o.add_section(LinkSection {
            name: ".note.gnu.property".to_owned(),
            sh_type: elf::SHT_NOTE.0,
            flags: elf::SHF_ALLOC.0,
            data: crt_x86_cet_property(),
            size: 0,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
    }

    Ok(o)
}

fn x86_crt(a: &mut Asm) {
    let lea = |a: &mut Asm, rex: u8, modrm: u8, sym: &str| {
        a.bytes(&[rex, 0x8d, modrm]);
        a.rel(elf::R_X86_64_PC32.0, sym, -4);
        a.bytes(&[0, 0, 0, 0]);
    };
    a.label(CRT_START_SYMBOL);
    a.bytes(&ENDBR64);
    a.bytes(&[0x49, 0x89, 0xe4]); // mov r12, rsp
    lea(a, 0x48, 0x3d, "__hi_tls_block"); // lea rdi
    lea(a, 0x48, 0x35, "__hi_tls_image"); // lea rsi
    lea(a, 0x48, 0x0d, "__hi_tls_image_end"); // lea rcx
    a.bytes(&[0x48, 0x29, 0xf1]); // sub rcx, rsi
    a.byte(0xfc); // cld
    a.bytes(&[0xf3, 0xa4]); // rep movsb
    lea(a, 0x48, 0x1d, "__hi_tls_tp"); // lea rbx
    a.bytes(&[0x48, 0x89, 0x1b]); // mov [rbx], rbx (TCB self-pointer)
    a.bytes(&[0x48, 0x89, 0xde]); // mov rsi, rbx
    a.bytes(&[
        0xbf,
        (X86_ARCH_SET_FS & 0xff) as u8,
        (X86_ARCH_SET_FS >> 8) as u8,
        0,
        0,
    ]); // mov edi, ARCH_SET_FS
    a.bytes(&[0xb8, 158, 0, 0, 0]); // mov eax, arch_prctl
    a.bytes(&[0x0f, 0x05]); // syscall

    // Walk past argv and envp to find AT_RANDOM in auxv.
    a.bytes(&[0x49, 0x8b, 0x04, 0x24]); // mov rax, [r12]
    a.bytes(&[0x49, 0x8d, 0x4c, 0xc4, 0x10]); // lea rcx, [r12 + 8*argc + 16]
    a.label(".env");
    a.bytes(&[0x48, 0x8b, 0x11]); // mov rdx, [rcx]
    a.bytes(&[0x48, 0x83, 0xc1, 0x08]); // add rcx, 8
    a.bytes(&[0x48, 0x85, 0xd2]); // test rdx, rdx
    a.byte(0x75);
    a.fix(FixupKind::X86Rel8, ".env");
    a.byte(0);
    a.label(".aux");
    a.bytes(&[0x48, 0x8b, 0x11]); // mov rdx, [rcx]
    a.bytes(&[0x48, 0x85, 0xd2]); // test rdx, rdx (AT_NULL)
    a.byte(0x74);
    a.fix(FixupKind::X86Rel8, ".ctors");
    a.byte(0);
    a.bytes(&[0x48, 0x83, 0xfa, AT_RANDOM]); // cmp rdx, AT_RANDOM
    a.byte(0x74);
    a.fix(FixupKind::X86Rel8, ".random");
    a.byte(0);
    a.bytes(&[0x48, 0x83, 0xc1, 0x10]); // add rcx, 16
    a.byte(0xeb);
    a.fix(FixupKind::X86Rel8, ".aux");
    a.byte(0);
    a.label(".random");
    a.bytes(&[0x48, 0x8b, 0x51, 0x08]); // mov rdx, [rcx+8]
    a.bytes(&[0x48, 0x8b, 0x12]); // mov rdx, [rdx]
    a.bytes(&[0x30, 0xd2]); // xor dl, dl (NUL low byte)
    a.bytes(&[0x48, 0x89, 0x53, 0x28]); // mov [rbx+0x28], rdx (%fs:0x28)
    lea(a, 0x48, 0x05, STACK_GUARD_SYMBOL); // lea rax
    a.bytes(&[0x48, 0x89, 0x10]); // mov [rax], rdx

    a.label(".ctors");
    for (i, arr) in ["__preinit_array", "__init_array"].iter().enumerate() {
        let loop_lbl = format!(".ctor{i}");
        let done_lbl = format!(".ctors{i}");
        lea(a, 0x4c, 0x2d, &format!("{arr}_start")); // lea r13
        lea(a, 0x4c, 0x35, &format!("{arr}_end")); // lea r14
        a.label(loop_lbl.clone());
        a.bytes(&[0x4d, 0x39, 0xf5]); // cmp r13, r14
        a.byte(0x73);
        a.fix(FixupKind::X86Rel8, done_lbl.clone());
        a.byte(0);
        a.bytes(&[0x49, 0x8b, 0x3c, 0x24]); // mov rdi, [r12] (argc)
        a.bytes(&[0x49, 0x8d, 0x74, 0x24, 0x08]); // lea rsi, [r12+8] (argv)
        a.bytes(&[0x48, 0x8d, 0x54, 0xfe, 0x08]); // lea rdx, [rsi + 8*argc + 8] (envp)
        a.bytes(&[0x41, 0xff, 0x55, 0x00]); // call [r13]
        a.bytes(&[0x49, 0x83, 0xc5, 0x08]); // add r13, 8
        a.byte(0xeb);
        a.fix(FixupKind::X86Rel8, loop_lbl);
        a.byte(0);
        a.label(done_lbl);
    }
    a.byte(0xe9); // jmp _start
    a.rel(elf::R_X86_64_PLT32.0, START_SYMBOL, -4);
    a.bytes(&[0, 0, 0, 0]);

    a.label(STACK_FAIL_SYMBOL);
    a.bytes(&ENDBR64);
    a.bytes(&[0xbf, 2, 0, 0, 0]); // mov edi, 2 (stderr)
    lea(a, 0x48, 0x35, CRT_MESSAGE_SYMBOL); // lea rsi
    a.bytes(&[0xba, SMASH_MESSAGE.len() as u8, 0, 0, 0]); // mov edx, len
    a.bytes(&[0xb8, 1, 0, 0, 0]); // mov eax, write
    a.bytes(&[0x0f, 0x05]);
    a.bytes(&[0xbf, STACK_SMASH_EXIT_CODE, 0, 0, 0]);
    a.bytes(&[0xb8, 231, 0, 0, 0]); // exit_group
    a.bytes(&[0x0f, 0x05]);
}

fn arm64_crt(a: &mut Asm) {
    let adr = |a: &mut Asm, rd: u32, sym: &str| {
        a.rel(elf::R_AARCH64_ADR_PREL_PG_HI21.0, sym, 0);
        a.word(0x9000_0000 | rd);
        a.rel(elf::R_AARCH64_ADD_ABS_LO12_NC.0, sym, 0);
        a.word(0x9100_0000 | (rd << 5) | rd);
    };
    a.label(CRT_START_SYMBOL);
    a.word(0x9100_03f3); // mov x19, sp
    adr(a, 0, "__hi_tls_block");
    adr(a, 1, "__hi_tls_image");
    adr(a, 2, "__hi_tls_image_end");
    a.label(".tls");
    a.word(0xeb02_003f); // cmp x1, x2
    a.fix(FixupKind::A64Imm19, ".tp");
    a.word(0x5400_0002); // b.hs .tp
    a.word(0x3840_1423); // ldrb w3, [x1], #1
    a.word(0x3800_1403); // strb w3, [x0], #1
    a.fix(FixupKind::A64Imm26, ".tls");
    a.word(0x1400_0000); // b .tls
    a.label(".tp");
    adr(a, 0, "__hi_tls_tp");
    a.word(0xd51b_d040); // msr tpidr_el0, x0
    a.word(0xf940_0260); // ldr x0, [x19]
    a.word(0x8b00_0e61); // add x1, x19, x0, lsl #3
    a.word(0x9100_4021); // add x1, x1, #16
    a.label(".env");
    a.word(0xf840_8422); // ldr x2, [x1], #8
    a.fix(FixupKind::A64Imm19, ".env");
    a.word(0xb500_0002); // cbnz x2, .env
    a.label(".aux");
    a.word(0xa8c1_0c22); // ldp x2, x3, [x1], #16
    a.fix(FixupKind::A64Imm19, ".ctors");
    a.word(0xb400_0002); // cbz x2, .ctors
    a.word(0xf100_645f); // cmp x2, #AT_RANDOM
    a.fix(FixupKind::A64Imm19, ".aux");
    a.word(0x5400_0001); // b.ne .aux
    a.word(0xf940_0063); // ldr x3, [x3]
    a.word(0x9278_dc63); // and x3, x3, #~0xff
    adr(a, 4, STACK_GUARD_SYMBOL);
    a.word(0xf900_0083); // str x3, [x4]

    a.label(".ctors");
    for (i, arr) in ["__preinit_array", "__init_array"].iter().enumerate() {
        let loop_lbl = format!(".ctor{i}");
        let done_lbl = format!(".ctors{i}");
        adr(a, 20, &format!("{arr}_start"));
        adr(a, 21, &format!("{arr}_end"));
        a.label(loop_lbl.clone());
        a.word(0xeb15_029f); // cmp x20, x21
        a.fix(FixupKind::A64Imm19, done_lbl.clone());
        a.word(0x5400_0002); // b.hs done
        a.word(0xf840_8689); // ldr x9, [x20], #8
        a.word(0xf940_0260); // ldr x0, [x19]
        a.word(0x9100_2261); // add x1, x19, #8
        a.word(0x8b00_0c22); // add x2, x1, x0, lsl #3
        a.word(0x9100_2042); // add x2, x2, #8
        a.word(0xd63f_0120); // blr x9
        a.fix(FixupKind::A64Imm26, loop_lbl);
        a.word(0x1400_0000); // b loop
        a.label(done_lbl);
    }
    a.rel(elf::R_AARCH64_JUMP26.0, START_SYMBOL, 0);
    a.word(0x1400_0000); // b _start

    a.label(STACK_FAIL_SYMBOL);
    a.word(0xd280_0040); // mov x0, #2
    adr(a, 1, CRT_MESSAGE_SYMBOL);
    a.word(0xd280_0002 | ((SMASH_MESSAGE.len() as u32) << 5));
    a.word(0xd280_0808); // mov x8, #64 (write)
    a.word(0xd400_0001); // svc #0
    a.word(0xd280_0000 | ((STACK_SMASH_EXIT_CODE as u32) << 5));
    a.word(0xd280_0bc8); // mov x8, #94 (exit_group)
    a.word(0xd400_0001); // svc #0
}

fn riscv_crt(a: &mut Asm) {
    const ZERO: u32 = 0;
    const RA: u32 = 1;
    const SP: u32 = 2;
    const TP: u32 = 4;
    const T0: u32 = 5;
    const T1: u32 = 6;
    const S0: u32 = 8;
    const S1: u32 = 9;
    const A0: u32 = 10;
    const A1: u32 = 11;
    const A2: u32 = 12;
    const A3: u32 = 13;
    const A7: u32 = 17;
    const S2: u32 = 18;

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
    let addi = |a: &mut Asm, rd: u32, rs: u32, imm: i32| {
        a.word(0x13 | (rd << 7) | (rs << 15) | (((imm as u32) & 0xfff) << 20));
    };
    let ld = |a: &mut Asm, rd: u32, rs: u32, imm: i32| {
        a.word(0x03 | (rd << 7) | (3 << 12) | (rs << 15) | (((imm as u32) & 0xfff) << 20));
    };
    let sd = |a: &mut Asm, rs2: u32, rs1: u32| {
        a.word(0x23 | (3 << 12) | (rs1 << 15) | (rs2 << 20));
    };
    let slli3 = |a: &mut Asm, rd: u32, rs: u32| {
        a.word(0x13 | (rd << 7) | (1 << 12) | (rs << 15) | (3 << 20));
    };
    let add = |a: &mut Asm, rd: u32, rs1: u32, rs2: u32| {
        a.word(0x33 | (rd << 7) | (rs1 << 15) | (rs2 << 20));
    };

    a.label(CRT_START_SYMBOL);
    addi(a, S0, SP, 0);
    la(a, A0, "__hi_tls_block");
    la(a, A1, "__hi_tls_image");
    la(a, A2, "__hi_tls_image_end");
    a.label(".tls");
    branch(a, 7, A1, A2, ".tp");
    a.word(0x03 | (T0 << 7) | (4 << 12) | (A1 << 15)); // lbu t0, 0(a1)
    a.word(0x23 | (A0 << 15) | (T0 << 20)); // sb t0, 0(a0)
    addi(a, A0, A0, 1);
    addi(a, A1, A1, 1);
    jump(a, ".tls");
    a.label(".tp");
    la(a, TP, "__hi_tls_tp");
    ld(a, A0, S0, 0);
    slli3(a, A1, A0);
    add(a, A1, A1, S0);
    addi(a, A1, A1, 16);
    a.label(".env");
    ld(a, A2, A1, 0);
    addi(a, A1, A1, 8);
    branch(a, 1, A2, ZERO, ".env");
    a.label(".aux");
    ld(a, A2, A1, 0);
    branch(a, 0, A2, ZERO, ".ctors");
    addi(a, A3, ZERO, AT_RANDOM as i32);
    branch(a, 0, A2, A3, ".random");
    addi(a, A1, A1, 16);
    jump(a, ".aux");
    a.label(".random");
    ld(a, A2, A1, 8);
    ld(a, A2, A2, 0);
    a.word(0x13 | (A2 << 7) | (7 << 12) | (A2 << 15) | (0xf00 << 20)); // andi a2, a2, -256
    la(a, A3, STACK_GUARD_SYMBOL);
    sd(a, A2, A3);

    a.label(".ctors");
    for (i, arr) in ["__preinit_array", "__init_array"].iter().enumerate() {
        let loop_lbl = format!(".ctor{i}");
        let done_lbl = format!(".ctors{i}");
        la(a, S1, &format!("{arr}_start"));
        la(a, S2, &format!("{arr}_end"));
        a.label(loop_lbl.clone());
        branch(a, 7, S1, S2, &done_lbl);
        ld(a, T0, S1, 0);
        ld(a, A0, S0, 0);
        addi(a, A1, S0, 8);
        slli3(a, A2, A0);
        add(a, A2, A2, A1);
        addi(a, A2, A2, 8);
        a.word(0x67 | (RA << 7) | (T0 << 15)); // jalr ra, 0(t0)
        addi(a, S1, S1, 8);
        jump(a, &loop_lbl);
        a.label(done_lbl);
    }
    a.rel(elf::R_RISCV_CALL_PLT.0, START_SYMBOL, 0);
    a.word(0x17 | (T1 << 7));
    a.word(0x67 | (ZERO << 7) | (T1 << 15)); // tail _start

    a.label(STACK_FAIL_SYMBOL);
    addi(a, A0, ZERO, 2);
    la(a, A1, CRT_MESSAGE_SYMBOL);
    addi(a, A2, ZERO, SMASH_MESSAGE.len() as i32);
    addi(a, A7, ZERO, 64); // write
    a.word(0x73);
    addi(a, A0, ZERO, STACK_SMASH_EXIT_CODE as i32);
    addi(a, A7, ZERO, 94); // exit_group
    a.word(0x73);
}
