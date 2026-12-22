//! Symbolic assembly listing (`--emit=asm`) for all 6 HILANG targets:
//! - x86-64 (Intel syntax via `iced-x86`)
//! - AArch64 (GNU syntax via `disarm64`)
//! - RISC-V 64 (GNU syntax via `riscv-decode` + RV64D/Zba/Zbb/Zicond/Zicbop/RVV)
//! - eBPF (Linux kernel RFC 9669 syntax)
//! - WebAssembly `wasm32` / `wasm64` (WAT via `wasmparser`)
//!
//! Ported from Go `internal/backend/listing.go`. Every function receives a
//! `.globl` label, branch targets receive local `.L<fn>.<off>` labels, and
//! relocated instructions name their target symbols.

use std::collections::HashMap;
use std::fmt::Write as _;

use hi_mir::{Object, Reloc, Target};
use iced_x86::{Formatter, IntelFormatter, Mnemonic};
use wasmparser::{Parser, Payload};

use crate::EncodedObject;
use crate::decode::{
    DecodedArm64, DecodedBpf, DecodedRiscv64, DecodedX86, decode_aarch64, decode_bpf,
    decode_riscv64, decode_x86_64,
};
use crate::encode_bpf;

/// Formats an [`EncodedObject`] as a symbolic assembly listing (`--emit=asm`).
pub fn format_assembly(obj: &EncodedObject) -> String {
    format_object_assembly(obj.object())
}

/// Formats a raw [`Object`] as a symbolic assembly listing (`--emit=asm`).
pub fn format_object_assembly(obj: &Object) -> String {
    match obj.target {
        Target::Wasm32 | Target::Wasm64 => format_wasm_wat(&obj.text),
        Target::X86_64 => format_x86_64(obj),
        Target::AArch64 => format_aarch64(obj),
        Target::RiscV64 => format_riscv64(obj),
        Target::Bpf => format_bpf(obj),
    }
}

fn reloc_sym(r: &Reloc) -> String {
    if r.addend == 0 {
        r.symbol.clone()
    } else if r.addend > 0 {
        format!("{}+{}", r.symbol, r.addend)
    } else {
        format!("{}{}", r.symbol, r.addend)
    }
}

fn find_reloc<'a>(relocs: &'a HashMap<usize, &'a Reloc>, at: usize, size: usize) -> Option<&'a Reloc> {
    for o in at..at + size {
        if let Some(&r) = relocs.get(&o) {
            return Some(r);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// x86-64 Listing (`iced-x86`)
// ---------------------------------------------------------------------------

fn format_x86_64(obj: &Object) -> String {
    let relocs: HashMap<usize, &Reloc> = obj.relocs.iter().map(|r| (r.offset, r)).collect();
    let mut labels: HashMap<usize, String> = HashMap::new();
    for fm in &obj.funcs {
        labels.insert(fm.offset, fm.name.clone());
    }

    let mut decoded: Vec<Vec<DecodedX86>> = Vec::with_capacity(obj.funcs.len());
    for fm in &obj.funcs {
        let insts = decode_x86_64(&obj.text, fm.offset, fm.offset + fm.size).unwrap_or_default();
        for mi in &insts {
            if let Some(t) = mi.target
                && !mi.is_call
            {
                labels
                    .entry(t)
                    .or_insert_with(|| format!(".L{}.{:x}", fm.name, t.saturating_sub(fm.offset)));
            }
        }
        decoded.push(insts);
    }

    let mut fmt = IntelFormatter::new();
    let mut out = String::from("\t.text\n");
    let mut tmp = String::new();

    for (fi, fm) in obj.funcs.iter().enumerate() {
        let _ = writeln!(out, "\n\t.globl\t{}\n\t.p2align\t4\n{}:", fm.name, fm.name);
        for mi in &decoded[fi] {
            if mi.at != fm.offset
                && let Some(lbl) = labels.get(&mi.at)
            {
                let _ = writeln!(out, "{lbl}:");
            }
            if mi.is_endbr64 {
                out.push_str("\tendbr64\n");
                continue;
            }
            if let Some(r) = find_reloc(&relocs, mi.at, mi.size) {
                match mi.insn.mnemonic() {
                    Mnemonic::Call => {
                        let _ = writeln!(out, "\tcall {}", reloc_sym(r));
                        continue;
                    }
                    Mnemonic::Jmp => {
                        let _ = writeln!(out, "\tjmp {}", reloc_sym(r));
                        continue;
                    }
                    Mnemonic::Lea => {
                        tmp.clear();
                        fmt.format(&mi.insn, &mut tmp);
                        if let Some((dst, _)) = tmp.split_once(',') {
                            let _ = writeln!(out, "\t{dst}, [rip + {}]", reloc_sym(r));
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            tmp.clear();
            fmt.format(&mi.insn, &mut tmp);
            if let Some(t) = mi.target
                && let Some(lbl) = labels.get(&t)
                && let Some((mn, _)) = tmp.split_once(' ')
            {
                let _ = writeln!(out, "\t{mn} {lbl}");
                continue;
            }
            let _ = writeln!(out, "\t{tmp}");
        }
    }
    out
}

// ---------------------------------------------------------------------------
// AArch64 Listing (`disarm64`)
// ---------------------------------------------------------------------------

fn format_aarch64(obj: &Object) -> String {
    let relocs: HashMap<usize, &Reloc> = obj.relocs.iter().map(|r| (r.offset, r)).collect();
    let mut labels: HashMap<usize, String> = HashMap::new();
    for fm in &obj.funcs {
        labels.insert(fm.offset, fm.name.clone());
    }

    let mut decoded: Vec<Vec<DecodedArm64>> = Vec::with_capacity(obj.funcs.len());
    for fm in &obj.funcs {
        let insts = decode_aarch64(&obj.text, fm.offset, fm.offset + fm.size).unwrap_or_default();
        for mi in &insts {
            if mi.is_branch
                && !mi.is_call
                && let Some(t) = mi.target
            {
                labels
                    .entry(t)
                    .or_insert_with(|| format!(".L{}.{:x}", fm.name, t.saturating_sub(fm.offset)));
            }
        }
        decoded.push(insts);
    }

    let mut out = String::from("\t.text\n");
    for (fi, fm) in obj.funcs.iter().enumerate() {
        let _ = writeln!(out, "\n\t.globl\t{}\n\t.p2align\t4\n{}:", fm.name, fm.name);
        for mi in &decoded[fi] {
            if mi.at != fm.offset
                && let Some(lbl) = labels.get(&mi.at)
            {
                let _ = writeln!(out, "{lbl}:");
            }
            let line = format_arm_insn(mi, &labels, &relocs);
            let _ = writeln!(out, "\t{line}");
        }
    }
    out
}

fn format_arm_insn(
    mi: &DecodedArm64,
    labels: &HashMap<usize, String>,
    relocs: &HashMap<usize, &Reloc>,
) -> String {
    let w = mi.word;
    let rd = w & 31;
    let rn = (w >> 5) & 31;
    if let Some(&r) = relocs.get(&mi.at) {
        match r.kind {
            hi_mir::RelocKind::A64Call26 => return format!("bl {}", reloc_sym(r)),
            hi_mir::RelocKind::A64AdrPage => return format!("adrp x{rd}, {}", reloc_sym(r)),
            hi_mir::RelocKind::A64AddLo12 => {
                return format!("add x{rd}, x{rn}, :lo12:{}", reloc_sym(r));
            }
            _ => {}
        }
    }
    if mi.is_branch
        && let Some(t) = mi.target
        && let Some(lbl) = labels.get(&t)
    {
        if mi.is_call {
            return format!("bl {lbl}");
        }
        if mi.is_jump {
            return format!("b {lbl}");
        }
        if (w & 0xff00_0010) == 0x5400_0000 {
            const CONDS: [&str; 16] = [
                "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
                "al", "nv",
            ];
            let cc = CONDS[(w & 0xf) as usize];
            return format!("b.{cc} {lbl}");
        }
        if (w & 0x7e00_0000) == 0x3400_0000 {
            let mn = if (w & 0x0100_0000) != 0 { "cbnz" } else { "cbz" };
            let prefix = if (w >> 31) != 0 { "x" } else { "w" };
            return format!("{mn} {prefix}{rd}, {lbl}");
        }
    }
    if let Some(insn) = disarm64::decoder::decode(w) {
        return format!("{insn}");
    }
    // CSSC / LSE fallback formatting
    if (w & 0xffff_fc00) == 0xdac0_1800 {
        return format!("ctz x{rd}, x{rn}");
    }
    if (w & 0xffff_fc00) == 0xdac0_1c00 {
        return format!("cnt x{rd}, x{rn}");
    }
    if (w & 0xffe0_fc00) == 0xc8e0_fc00 {
        let rs = (w >> 16) & 31;
        return format!("casal x{rs}, x{rd}, [x{rn}]");
    }
    if (w & 0xffe0_fc00) == 0xf8e0_0000 {
        let rs = (w >> 16) & 31;
        return format!("ldaddal x{rs}, x{rd}, [x{rn}]");
    }
    format!(".word {w:#010x}")
}

// ---------------------------------------------------------------------------
// RISC-V 64 Listing (`riscv-decode` + extensions)
// ---------------------------------------------------------------------------

const RV_REGS: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

fn format_riscv64(obj: &Object) -> String {
    let relocs: HashMap<usize, &Reloc> = obj.relocs.iter().map(|r| (r.offset, r)).collect();
    let mut labels: HashMap<usize, String> = HashMap::new();
    for fm in &obj.funcs {
        labels.insert(fm.offset, fm.name.clone());
    }

    let mut decoded: Vec<Vec<DecodedRiscv64>> = Vec::with_capacity(obj.funcs.len());
    for fm in &obj.funcs {
        let insts = decode_riscv64(&obj.text, fm.offset, fm.offset + fm.size).unwrap_or_default();
        for mi in &insts {
            if mi.is_branch
                && !mi.is_call
                && let Some(t) = mi.target
            {
                labels
                    .entry(t)
                    .or_insert_with(|| format!(".L{}.{:x}", fm.name, t.saturating_sub(fm.offset)));
            }
        }
        decoded.push(insts);
    }

    let mut out = String::from("\t.text\n");
    for (fi, fm) in obj.funcs.iter().enumerate() {
        let _ = writeln!(out, "\n\t.globl\t{}\n\t.p2align\t4\n{}:", fm.name, fm.name);
        let insts = &decoded[fi];
        let mut k = 0usize;
        while k < insts.len() {
            let mi = &insts[k];
            if mi.at != fm.offset
                && let Some(lbl) = labels.get(&mi.at)
            {
                let _ = writeln!(out, "{lbl}:");
            }
            let (line, skip) = format_rv_insn(insts, k, &labels, &relocs);
            let _ = writeln!(out, "\t{line}");
            k += 1 + skip;
        }
    }
    out
}

fn format_rv_insn(
    insts: &[DecodedRiscv64],
    k: usize,
    labels: &HashMap<usize, String>,
    relocs: &HashMap<usize, &Reloc>,
) -> (String, usize) {
    let mi = &insts[k];
    let w = mi.word;
    let op = w & 0x7f;
    let rd = ((w >> 7) & 31) as usize;
    let f3 = (w >> 12) & 7;
    let rs1 = ((w >> 15) & 31) as usize;
    let rs2 = ((w >> 20) & 31) as usize;
    let f7 = w >> 25;

    // Paired `auipc + jalr` call/tail-jump
    if op == 0x17 && k + 1 < insts.len() && (insts[k + 1].word & 0x7f) == 0x67 {
        let next = &insts[k + 1];
        if let Some(&r) = relocs.get(&mi.at) {
            let mn = if next.is_call { "call" } else { "tail" };
            return (format!("{mn} {}", reloc_sym(r)), 1);
        }
        if let Some(t) = next.target
            && let Some(lbl) = labels.get(&t)
        {
            let mn = if next.is_call { "call" } else { "tail" };
            return (format!("{mn} {lbl}"), 1);
        }
    }
    if let Some(&r) = relocs.get(&mi.at) {
        match r.kind {
            hi_mir::RelocKind::RvPcRelHi20 => {
                return (format!("auipc {}, %pcrel_hi({})", RV_REGS[rd], reloc_sym(r)), 0);
            }
            hi_mir::RelocKind::RvPcRelLo12I => {
                return (
                    format!(
                        "addi {}, {}, %pcrel_lo({})",
                        RV_REGS[rd],
                        RV_REGS[rs1],
                        reloc_sym(r)
                    ),
                    0,
                );
            }
            hi_mir::RelocKind::RvCallPlt => return (format!("call {}", reloc_sym(r)), 0),
            _ => {}
        }
    }
    if w == crate::encode_riscv64::RV_RET {
        return ("ret".to_owned(), 0);
    }
    if w == crate::encode_riscv64::RV_NOP {
        return ("nop".to_owned(), 0);
    }
    if op == 0x63
        && let Some(t) = mi.target
        && let Some(lbl) = labels.get(&t)
    {
        let mn = match f3 {
            0 => "beq",
            1 => "bne",
            4 => "blt",
            5 => "bge",
            6 => "bltu",
            7 => "bgeu",
            _ => "b?",
        };
        return (format!("{mn} {}, {}, {lbl}", RV_REGS[rs1], RV_REGS[rs2]), 0);
    }
    if op == 0x6f
        && let Some(t) = mi.target
        && let Some(lbl) = labels.get(&t)
    {
        return (
            if rd == 0 {
                format!("j {lbl}")
            } else {
                format!("jal {}, {lbl}", RV_REGS[rd])
            },
            0,
        );
    }
    // Zba / Zbb / Zicond / RV64D / RVV symbolic formatting
    if op == 0x33 {
        match (f7, f3) {
            (0x10, 6) => return (format!("sh3add {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            (0x10, 4) => return (format!("sh2add {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            (0x10, 2) => return (format!("sh1add {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            (0x20, 7) => return (format!("andn {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            (0x07, 5) => return (format!("czero.eqz {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            (0x07, 7) => return (format!("czero.nez {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0),
            _ => {}
        }
    }
    if op == 0x13 && f3 == 1 {
        match w >> 20 {
            0x600 => return (format!("clz {}, {}", RV_REGS[rd], RV_REGS[rs1]), 0),
            0x601 => return (format!("ctz {}, {}", RV_REGS[rd], RV_REGS[rs1]), 0),
            0x602 => return (format!("cpop {}, {}", RV_REGS[rd], RV_REGS[rs1]), 0),
            _ => {}
        }
    }
    if op == 0x53 && (f7 & 3) == 1 {
        let mn = match f7 >> 2 {
            0x00 => "fadd.d",
            0x01 => "fsub.d",
            0x02 => "fmul.d",
            0x03 => "fdiv.d",
            0x0b => "fsqrt.d",
            0x14 => match f3 {
                2 => "feq.d",
                1 => "flt.d",
                0 => "fle.d",
                _ => "fcmp.d",
            },
            0x18 => "fcvt.l.d",
            0x1a => "fcvt.d.l",
            0x1c => "fmv.x.d",
            0x1e => "fmv.d.x",
            _ => "fp.d",
        };
        return (format!("{mn} f{rd}, f{rs1}, f{rs2}"), 0);
    }
    if op == 0x07 && f3 == 3 {
        let off = ((w as i32) >> 20) as i64;
        return (format!("fld f{rd}, {off}({})", RV_REGS[rs1]), 0);
    }
    if op == 0x27 && f3 == 3 {
        let raw = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
        let off = ((raw << 20) >> 20) as i64;
        return (format!("fsd f{rs2}, {off}({})", RV_REGS[rs1]), 0);
    }
    if op == 0x57 {
        return (format!("rvv.op {w:#010x}"), 0);
    }
    // Standard RV64I / M / A symbolic assembly (verified via riscv_decode::decode).
    if riscv_decode::decode(w).is_ok() {
        let imm_i = ((w as i32) >> 20) as i64;
        let imm_s = (((((w >> 25) << 5) | ((w >> 7) & 31)) as i32) << 20) >> 20;
        let imm_u = (w as i32) >> 12;
        let shamt = (w >> 20) & 63;
        match op {
            0x37 => return (format!("lui {}, {imm_u}", RV_REGS[rd]), 0),
            0x17 => return (format!("auipc {}, {imm_u}", RV_REGS[rd]), 0),
            0x13 => {
                let mn = match f3 {
                    0 => "addi",
                    1 => return (format!("slli {}, {}, {shamt}", RV_REGS[rd], RV_REGS[rs1]), 0),
                    2 => "slti",
                    3 => "sltiu",
                    4 => "xori",
                    5 => {
                        let mn = if (w >> 30) & 1 != 0 { "srai" } else { "srli" };
                        return (format!("{mn} {}, {}, {shamt}", RV_REGS[rd], RV_REGS[rs1]), 0);
                    }
                    6 => "ori",
                    7 => "andi",
                    _ => "opimm",
                };
                return (format!("{mn} {}, {}, {imm_i}", RV_REGS[rd], RV_REGS[rs1]), 0);
            }
            0x1b => {
                let mn = match f3 {
                    0 => "addiw",
                    1 => return (format!("slliw {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], shamt & 31), 0),
                    5 => {
                        let mn = if (w >> 30) & 1 != 0 { "sraiw" } else { "srliw" };
                        return (format!("{mn} {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], shamt & 31), 0);
                    }
                    _ => "opimm32",
                };
                return (format!("{mn} {}, {}, {imm_i}", RV_REGS[rd], RV_REGS[rs1]), 0);
            }
            0x33 => {
                let mn = match (f7, f3) {
                    (0x00, 0) => "add",
                    (0x20, 0) => "sub",
                    (0x00, 1) => "sll",
                    (0x00, 2) => "slt",
                    (0x00, 3) => "sltu",
                    (0x00, 4) => "xor",
                    (0x00, 5) => "srl",
                    (0x20, 5) => "sra",
                    (0x00, 6) => "or",
                    (0x00, 7) => "and",
                    (0x01, 0) => "mul",
                    (0x01, 1) => "mulh",
                    (0x01, 2) => "mulhsu",
                    (0x01, 3) => "mulhu",
                    (0x01, 4) => "div",
                    (0x01, 5) => "divu",
                    (0x01, 6) => "rem",
                    (0x01, 7) => "remu",
                    _ => "op",
                };
                return (format!("{mn} {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0);
            }
            0x3b => {
                let mn = match (f7, f3) {
                    (0x00, 0) => "addw",
                    (0x20, 0) => "subw",
                    (0x00, 1) => "sllw",
                    (0x00, 5) => "srlw",
                    (0x20, 5) => "sraw",
                    (0x01, 0) => "mulw",
                    (0x01, 4) => "divw",
                    (0x01, 5) => "divuw",
                    (0x01, 6) => "remw",
                    (0x01, 7) => "remuw",
                    _ => "op32",
                };
                return (format!("{mn} {}, {}, {}", RV_REGS[rd], RV_REGS[rs1], RV_REGS[rs2]), 0);
            }
            0x03 => {
                let mn = match f3 {
                    0 => "lb",
                    1 => "lh",
                    2 => "lw",
                    3 => "ld",
                    4 => "lbu",
                    5 => "lhu",
                    6 => "lwu",
                    _ => "load",
                };
                return (format!("{mn} {}, {imm_i}({})", RV_REGS[rd], RV_REGS[rs1]), 0);
            }
            0x23 => {
                let mn = match f3 {
                    0 => "sb",
                    1 => "sh",
                    2 => "sw",
                    3 => "sd",
                    _ => "store",
                };
                return (format!("{mn} {}, {imm_s}({})", RV_REGS[rs2], RV_REGS[rs1]), 0);
            }
            0x67 => {
                return (format!("jalr {}, {imm_i}({})", RV_REGS[rd], RV_REGS[rs1]), 0);
            }
            0x0f => return ("fence rw, rw".to_owned(), 0),
            0x73 => {
                if w == crate::encode_riscv64::RV_ECALL {
                    return ("ecall".to_owned(), 0);
                }
                if w == crate::encode_riscv64::RV_EBREAK {
                    return ("ebreak".to_owned(), 0);
                }
            }
            0x2f => {
                let f5 = f7 >> 2;
                let mn = match f5 {
                    0x00 => "amoadd.d",
                    0x01 => "amoswap.d",
                    0x02 => "lr.d",
                    0x03 => "sc.d",
                    _ => "amo.d",
                };
                return (format!("{mn} {}, {}, ({})", RV_REGS[rd], RV_REGS[rs2], RV_REGS[rs1]), 0);
            }
            _ => {}
        }
    }
    (format!(".word {w:#010x}"), 0)
}

// ---------------------------------------------------------------------------
// eBPF Listing (RFC 9669 Kernel Syntax)
// ---------------------------------------------------------------------------

fn format_bpf(obj: &Object) -> String {
    let relocs: HashMap<usize, &Reloc> = obj.relocs.iter().map(|r| (r.offset, r)).collect();
    let mut labels: HashMap<usize, String> = HashMap::new();
    for fm in &obj.funcs {
        labels.insert(fm.offset, fm.name.clone());
    }

    let mut decoded: Vec<Vec<DecodedBpf>> = Vec::with_capacity(obj.funcs.len());
    for fm in &obj.funcs {
        let insts = decode_bpf(&obj.text, fm.offset, fm.offset + fm.size).unwrap_or_default();
        for mi in &insts {
            if !mi.is_call
                && let Some(t) = mi.target
            {
                labels
                    .entry(t)
                    .or_insert_with(|| format!(".L{}.{:x}", fm.name, t.saturating_sub(fm.offset)));
            }
        }
        decoded.push(insts);
    }

    let mut out = String::from("\t.text\n");
    for (fi, fm) in obj.funcs.iter().enumerate() {
        let _ = writeln!(out, "\n\t.globl\t{}\n{}:", fm.name, fm.name);
        for mi in &decoded[fi] {
            if mi.at != fm.offset
                && let Some(lbl) = labels.get(&mi.at)
            {
                let _ = writeln!(out, "{lbl}:");
            }
            let line = format_bpf_insn(mi, &labels, &relocs);
            let _ = writeln!(out, "\t{line}");
        }
    }
    out
}

fn format_bpf_insn(
    mi: &DecodedBpf,
    labels: &HashMap<usize, String>,
    relocs: &HashMap<usize, &Reloc>,
) -> String {
    let op = mi.opcode;
    let d = mi.dst;
    let s = mi.src;
    let is_x = (op & encode_bpf::BPF_X) != 0;
    let rhs = if is_x {
        format!("r{s}")
    } else {
        format!("{}", mi.imm)
    };
    match op {
        encode_bpf::BPF_EXIT => "exit".to_owned(),
        encode_bpf::BPF_JA => {
            let tgt = mi
                .target
                .and_then(|t| labels.get(&t).cloned())
                .unwrap_or_else(|| format!("{:+}", mi.off));
            format!("goto {tgt}")
        }
        encode_bpf::BPF_CALL => {
            if s == encode_bpf::BPF_PSEUDO_CALL {
                let tgt = mi
                    .target
                    .and_then(|t| labels.get(&t).cloned())
                    .unwrap_or_else(|| format!("{:+}", mi.imm));
                format!("call {tgt}")
            } else {
                format!("call helper#{}", mi.imm)
            }
        }
        encode_bpf::BPF_LDDW => {
            if let Some(&r) = relocs.get(&mi.at) {
                format!("r{d} = map_fd({}) ll", reloc_sym(r))
            } else {
                format!("r{d} = {:#x} ll", mi.imm64)
            }
        }
        encode_bpf::BPF_MOV | 0xbf => format!("r{d} = {rhs}"),
        encode_bpf::BPF_ADD | 0x0f => format!("r{d} += {rhs}"),
        encode_bpf::BPF_SUB | 0x1f => format!("r{d} -= {rhs}"),
        encode_bpf::BPF_MUL | 0x2f => format!("r{d} *= {rhs}"),
        encode_bpf::BPF_DIV | 0x3f => {
            if mi.off == 1 {
                format!("r{d} s/= {rhs}")
            } else {
                format!("r{d} /= {rhs}")
            }
        }
        encode_bpf::BPF_MOD | 0x9f => {
            if mi.off == 1 {
                format!("r{d} s%= {rhs}")
            } else {
                format!("r{d} %= {rhs}")
            }
        }
        encode_bpf::BPF_OR | 0x4f => format!("r{d} |= {rhs}"),
        encode_bpf::BPF_AND | 0x5f => format!("r{d} &= {rhs}"),
        encode_bpf::BPF_LSH | 0x6f => format!("r{d} <<= {rhs}"),
        encode_bpf::BPF_XOR | 0xaf => format!("r{d} ^= {rhs}"),
        encode_bpf::BPF_ARSH | 0xcf => format!("r{d} s>>= {rhs}"),
        encode_bpf::BPF_LDXB => format!("r{d} = *(u8 *)(r{s} {:+})", mi.off),
        encode_bpf::BPF_LDXH => format!("r{d} = *(u16 *)(r{s} {:+})", mi.off),
        encode_bpf::BPF_LDXW => format!("r{d} = *(u32 *)(r{s} {:+})", mi.off),
        encode_bpf::BPF_LDXDW => format!("r{d} = *(u64 *)(r{s} {:+})", mi.off),
        encode_bpf::BPF_STB => format!("*(u8 *)(r{d} {:+}) = {}", mi.off, mi.imm),
        encode_bpf::BPF_STXB => format!("*(u8 *)(r{d} {:+}) = r{s}", mi.off),
        encode_bpf::BPF_STDW => format!("*(u64 *)(r{d} {:+}) = {}", mi.off, mi.imm),
        encode_bpf::BPF_STXDW => format!("*(u64 *)(r{d} {:+}) = r{s}", mi.off),
        encode_bpf::BPF_ATOMIC_ADD_DW => format!("lock *(u64 *)(r{d} {:+}) += r{s}", mi.off),
        encode_bpf::BPF_TO_BE => format!("r{d} = be{} r{d}", mi.imm),
        op if (op & 0x07) == 0x05 => {
            let cmp = match op & !encode_bpf::BPF_X {
                encode_bpf::BPF_JEQ => "==",
                encode_bpf::BPF_JNE => "!=",
                encode_bpf::BPF_JGT => ">",
                encode_bpf::BPF_JSGT => "s>",
                encode_bpf::BPF_JSGE => "s>=",
                encode_bpf::BPF_JSLT => "s<",
                encode_bpf::BPF_JSLE => "s<=",
                _ => "?=",
            };
            let tgt = mi
                .target
                .and_then(|t| labels.get(&t).cloned())
                .unwrap_or_else(|| format!("{:+}", mi.off));
            format!("if r{d} {cmp} {rhs} goto {tgt}")
        }
        _ => format!(".bpf {op:#04x} r{d}, r{s}, {}, {}", mi.off, mi.imm),
    }
}

// ---------------------------------------------------------------------------
// WebAssembly Listing (WAT via `wasmparser`)
// ---------------------------------------------------------------------------

fn format_wasm_wat(bytes: &[u8]) -> String {
    let mut out = String::from("(module\n");
    let mut func_names: HashMap<u32, String> = HashMap::new();
    let mut imported_funcs = 0u32;
    let mut fn_type_indices: Vec<u32> = Vec::new();
    let mut bodies: Vec<Vec<u8>> = Vec::new();

    for payload in Parser::new(0).parse_all(bytes).flatten() {
        match payload {
            Payload::TypeSection(reader) => {
                let mut idx = 0u32;
                for rec in reader.into_iter().flatten() {
                    for sub in rec.into_types() {
                        let _ = writeln!(out, "  (type (;{idx};) {:?})", sub.composite_type);
                        idx += 1;
                    }
                }
            }
            Payload::ImportSection(reader) => {
                for imp in reader.into_imports().flatten() {
                    match imp.ty {
                        wasmparser::TypeRef::Func(ty) => {
                            func_names.insert(imported_funcs, imp.name.to_owned());
                            let _ = writeln!(
                                out,
                                "  (import {:?} {:?} (func ${} (type {ty})))",
                                imp.module, imp.name, imp.name
                            );
                            imported_funcs += 1;
                        }
                        wasmparser::TypeRef::Memory(mem) => {
                            let _ = writeln!(
                                out,
                                "  (import {:?} {:?} (memory {} {}))",
                                imp.module,
                                imp.name,
                                mem.initial,
                                if mem.shared { "shared" } else { "" }
                            );
                        }
                        _ => {}
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for ty in reader.into_iter().flatten() {
                    fn_type_indices.push(ty);
                }
            }
            Payload::MemorySection(reader) => {
                for (i, mem) in reader.into_iter().flatten().enumerate() {
                    let kind = if mem.memory64 { "i64 " } else { "" };
                    let _ = writeln!(out, "  (memory (;{i};) {kind}{})", mem.initial);
                }
            }
            Payload::GlobalSection(reader) => {
                for (i, g) in reader.into_iter().flatten().enumerate() {
                    let _ = writeln!(out, "  (global (;{i};) {:?})", g.ty);
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader.into_iter().flatten() {
                    let _ = writeln!(out, "  (export {:?} ({:?} {}))", exp.name, exp.kind, exp.index);
                }
            }
            Payload::CodeSectionEntry(body) => {
                let r = body.range();
                bodies.push(bytes[r.start..r.end].to_vec());
            }
            Payload::CustomSection(sec) if sec.name() == "name" => {
                let reader = wasmparser::NameSectionReader::new(wasmparser::BinaryReader::new(
                    sec.data(),
                    sec.data_offset(),
                ));
                for sub in reader.flatten() {
                    if let wasmparser::Name::Function(map) = sub {
                        for naming in map.into_iter().flatten() {
                            func_names.insert(naming.index, naming.name.to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for (i, body_bytes) in bodies.iter().enumerate() {
        let fidx = imported_funcs + i as u32;
        let name = func_names
            .get(&fidx)
            .cloned()
            .unwrap_or_else(|| format!("f{fidx}"));
        let ty = fn_type_indices.get(i).copied().unwrap_or(0);
        let _ = writeln!(out, "  (func ${name} (type {ty})");
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(body_bytes, 0));
        if let Ok(ops) = body.get_operators_reader() {
            let mut depth = 2usize;
            for op in ops.into_iter().flatten() {
                if matches!(op, wasmparser::Operator::End | wasmparser::Operator::Else) {
                    depth = depth.saturating_sub(1).max(2);
                }
                let indent = "  ".repeat(depth);
                match &op {
                    wasmparser::Operator::Call { function_index } => {
                        let callee = func_names
                            .get(function_index)
                            .cloned()
                            .unwrap_or_else(|| format!("f{function_index}"));
                        let _ = writeln!(out, "{indent}call ${callee}");
                    }
                    wasmparser::Operator::ReturnCall { function_index } => {
                        let callee = func_names
                            .get(function_index)
                            .cloned()
                            .unwrap_or_else(|| format!("f{function_index}"));
                        let _ = writeln!(out, "{indent}return_call ${callee}");
                    }
                    _ => {
                        let _ = writeln!(out, "{indent}{op:?}");
                    }
                }
                if matches!(
                    op,
                    wasmparser::Operator::Block { .. }
                        | wasmparser::Operator::Loop { .. }
                        | wasmparser::Operator::If { .. }
                        | wasmparser::Operator::Else
                ) {
                    depth += 1;
                }
            }
        }
        out.push_str("  )\n");
    }

    out.push_str(")\n");
    out
}
