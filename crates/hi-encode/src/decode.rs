//! Level-1 independent machine-code decoders & structural verifiers for all 5
//! targets using state-of-the-art Rust ISA crates:
//! - x86-64: `iced-x86` (`Decoder` in 64-bit mode)
//! - AArch64: `disarm64` (`decoder::decode`)
//! - RISC-V 64: `riscv-decode` (`decode`) + RV64D / Zba / Zbb / Zicond / Zicbop / RVV 1.0
//! - WebAssembly: `wasmparser` (`Validator` + `Parser`) with Axiom A13 (no GC)
//! - eBPF: RFC 9669 little-endian 64-bit / 128-bit `LDDW` decoder

use std::collections::{HashMap, HashSet};

use hi_mir::{FuncMap, Reloc, RelocKind, Target};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction as X86Insn, Mnemonic};
use wasmparser::{Parser, Payload, Validator, WasmFeatures};

use crate::common::EncodeError;
use crate::encode_bpf;

/// Decoded x86-64 instruction with byte offset and resolved direct target.
#[derive(Debug, Clone)]
pub struct DecodedX86 {
    pub at: usize,
    pub size: usize,
    pub insn: X86Insn,
    pub target: Option<usize>,
    pub is_call: bool,
    pub is_jump: bool,
    pub is_endbr64: bool,
}

/// Decoded AArch64 instruction word with byte offset and resolved direct target.
#[derive(Debug, Clone)]
pub struct DecodedArm64 {
    pub at: usize,
    pub word: u32,
    pub target: Option<usize>,
    pub is_call: bool,
    pub is_jump: bool,
    pub is_branch: bool,
}

/// Decoded RISC-V 64 instruction word with byte offset and resolved direct target.
#[derive(Debug, Clone)]
pub struct DecodedRiscv64 {
    pub at: usize,
    pub word: u32,
    pub target: Option<usize>,
    pub is_call: bool,
    pub is_jump: bool,
    pub is_branch: bool,
}

/// Decoded RFC 9669 eBPF instruction (8 bytes, or 16 bytes for `LDDW`).
#[derive(Debug, Clone)]
pub struct DecodedBpf {
    pub at: usize,
    pub opcode: u8,
    pub dst: u8,
    pub src: u8,
    pub off: i16,
    pub imm: i32,
    pub imm64: u64,
    pub target: Option<usize>,
    pub is_call: bool,
}

// ---------------------------------------------------------------------------
// x86-64 Decoding & L1 Structural Validation (`iced-x86`)
// ---------------------------------------------------------------------------

pub fn decode_x86_64(code: &[u8], start: usize, end: usize) -> Result<Vec<DecodedX86>, EncodeError> {
    if start > end || end > code.len() {
        return Err(EncodeError::dec(format!(
            "x86-64 range [{start}, {end}) outside {} bytes",
            code.len()
        )));
    }
    let slice = &code[start..end];
    let mut decoder = Decoder::with_ip(64, slice, start as u64, DecoderOptions::NONE);
    let mut out = Vec::with_capacity(slice.len() / 3 + 1);
    let mut insn = X86Insn::default();
    while decoder.can_decode() {
        let at = decoder.ip() as usize;
        decoder.decode_out(&mut insn);
        if insn.is_invalid() {
            let preview_end = (at + 8).min(end);
            return Err(EncodeError::dec(format!(
                "undecodable x86-64 bytes {:02x?} at {at:#x}",
                &code[at..preview_end]
            )));
        }
        let size = insn.len();
        let fc = insn.flow_control();
        let is_call = matches!(fc, FlowControl::Call | FlowControl::IndirectCall);
        let is_jump = matches!(fc, FlowControl::UnconditionalBranch | FlowControl::IndirectBranch);
        let is_endbr64 = insn.mnemonic() == Mnemonic::Endbr64;
        let target = match fc {
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {
                if insn.op_count() > 0 && insn.near_branch_target() != 0 || matches!(fc, FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call) {
                    Some(insn.near_branch_target() as usize)
                } else {
                    None
                }
            }
            _ => None,
        };
        out.push(DecodedX86 {
            at,
            size,
            insn,
            target,
            is_call,
            is_jump,
            is_endbr64,
        });
    }
    Ok(out)
}

pub fn check_x86_64_structure(
    code: &[u8],
    fm: &FuncMap,
    func_starts: &HashSet<usize>,
    extern_reloc_offsets: &HashSet<usize>,
    single: bool,
) -> Result<Vec<DecodedX86>, EncodeError> {
    let start = fm.offset;
    let end = fm.offset + fm.size;
    let insts = decode_x86_64(code, start, end)?;
    let mut boundaries = HashSet::with_capacity(insts.len());
    for mi in &insts {
        boundaries.insert(mi.at);
    }
    let is_external_target = |t: usize| func_starts.contains(&t) || (single && (t < start || t >= end));

    for mi in &insts {
        let Some(target) = mi.target else {
            continue;
        };
        // Skip rel32 call/jmp whose disp32 field is an external relocation.
        let disp_at = mi.at + mi.size.saturating_sub(4);
        if extern_reloc_offsets.contains(&disp_at) {
            continue;
        }
        if mi.is_call {
            if !is_external_target(target) {
                return Err(EncodeError::dec(format!(
                    "x86-64 {}: call at {:#x} targets {:#x}, not a function start",
                    fm.name, mi.at, target
                )));
            }
        } else if target >= start && target < end {
            if !boundaries.contains(&target) {
                return Err(EncodeError::dec(format!(
                    "x86-64 {}: branch at {:#x} targets {:#x} inside an instruction",
                    fm.name, mi.at, target
                )));
            }
        } else if !is_external_target(target) {
            return Err(EncodeError::dec(format!(
                "x86-64 {}: branch at {:#x} leaves function to {:#x}",
                fm.name, mi.at, target
            )));
        }
    }
    Ok(insts)
}

// ---------------------------------------------------------------------------
// AArch64 Decoding & L1 Structural Validation (`disarm64`)
// ---------------------------------------------------------------------------

/// Recognizes Armv8.9 FEAT_CSSC (`ctz`, `cnt`) and FEAT_LSE (`casal`, `ldaddal`)
/// 64-bit instructions in case `disarm64` doesn't cover a specific encoding.
#[inline]
const fn arm_ext_recognized(w: u32) -> bool {
    (w & 0xffff_f800) == 0xdac0_1800
        || (w & 0xffe0_fc00) == 0xc8e0_fc00
        || (w & 0xffe0_fc00) == 0xf8e0_0000
}

#[inline]
const fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    (((val as u64) << shift) as i64) >> shift
}

pub fn decode_aarch64(
    code: &[u8],
    start: usize,
    end: usize,
) -> Result<Vec<DecodedArm64>, EncodeError> {
    if start > end || end > code.len() || !(end - start).is_multiple_of(4) {
        return Err(EncodeError::dec(format!(
            "aarch64 range [{start}, {end}) invalid for {} bytes",
            code.len()
        )));
    }
    let words = (end - start) / 4;
    let mut out: Vec<DecodedArm64> = Vec::with_capacity(words);
    for i in 0..words {
        let at = start + 4 * i;
        let w = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        if disarm64::decoder::decode(w).is_none() && !arm_ext_recognized(w) {
            return Err(EncodeError::dec(format!(
                "undecodable AArch64 word {w:#010x} at {at:#x}"
            )));
        }
        let (target, is_call, is_jump, is_branch) = if (w & 0xfc00_0000) == 0x1400_0000 {
            // B imm26
            let rel = sign_extend(w & 0x03ff_ffff, 26) * 4;
            (Some((at as i64 + rel) as usize), false, true, true)
        } else if (w & 0xfc00_0000) == 0x9400_0000 {
            // BL imm26
            let rel = sign_extend(w & 0x03ff_ffff, 26) * 4;
            (Some((at as i64 + rel) as usize), true, false, true)
        } else if (w & 0xff00_0010) == 0x5400_0000 {
            // B.cond imm19
            let rel = sign_extend((w >> 5) & 0x7_ffff, 19) * 4;
            (Some((at as i64 + rel) as usize), false, false, true)
        } else if (w & 0x7e00_0000) == 0x3400_0000 {
            // CBZ / CBNZ imm19
            let rel = sign_extend((w >> 5) & 0x7_ffff, 19) * 4;
            (Some((at as i64 + rel) as usize), false, false, true)
        } else if (w & 0x7e00_0000) == 0x3600_0000 {
            // TBZ / TBNZ imm14
            let rel = sign_extend((w >> 5) & 0x3fff, 14) * 4;
            (Some((at as i64 + rel) as usize), false, false, true)
        } else {
            (None, false, false, false)
        };

        out.push(DecodedArm64 {
            at,
            word: w,
            target,
            is_call,
            is_jump,
            is_branch,
        });
    }
    Ok(out)
}

pub fn check_aarch64_structure(
    code: &[u8],
    fm: &FuncMap,
    func_starts: &HashSet<usize>,
    extern_reloc_offsets: &HashSet<usize>,
    single: bool,
) -> Result<Vec<DecodedArm64>, EncodeError> {
    let start = fm.offset;
    let end = fm.offset + fm.size;
    let insts = decode_aarch64(code, start, end)?;
    let is_external_target =
        |t: usize| func_starts.contains(&t) || (single && (t < start || t >= end));

    for mi in &insts {
        if !mi.is_branch || extern_reloc_offsets.contains(&mi.at) {
            continue;
        }
        let Some(target) = mi.target else {
            continue;
        };
        if mi.is_call {
            if !is_external_target(target) {
                return Err(EncodeError::dec(format!(
                    "aarch64 {}: bl at {:#x} targets {:#x}, not a function start",
                    fm.name, mi.at, target
                )));
            }
        } else if target >= start && target < end {
            if !(target - start).is_multiple_of(4) {
                return Err(EncodeError::dec(format!(
                    "aarch64 {}: unaligned branch target {:#x}",
                    fm.name, target
                )));
            }
        } else if !is_external_target(target) {
            return Err(EncodeError::dec(format!(
                "aarch64 {}: branch at {:#x} leaves function to {:#x}",
                fm.name, mi.at, target
            )));
        }
    }
    Ok(insts)
}

// ---------------------------------------------------------------------------
// RISC-V 64 Decoding & L1 Structural Validation (`riscv-decode` + extensions)
// ---------------------------------------------------------------------------

/// Recognizes exact RV64D, Zba (`sh1add`/`sh2add`/`sh3add`), Zbb (`clz`/`ctz`/
/// `cpop`/`andn`), Zicond (`czero.eqz`/`czero.nez`), Zicbop (`prefetch.r`), and
/// RVV 1.0 instruction bitmasks that `riscv-decode` 0.2 (RV64IMAF) omits.
fn riscv_ext_recognized(w: u32) -> bool {
    let op = w & 0x7f;
    let f3 = (w >> 12) & 7;
    let rs2 = (w >> 20) & 31;
    let f7 = w >> 25;
    let f6 = w >> 26;
    let rm_ok = f3 <= 4 || f3 == 7;
    match op {
        // RV64D FLD/FSD (f3=3) or RVV 1.0 unit-stride VLE64.V/VSE64.V (f3=7, nf=0, mew=0, mop=0, lumop/sumop=0)
        0x07 | 0x27 => {
            f3 == 3 || (f3 == 7 && (w & 0xfff0_0000) == 0x0200_0000)
        }
        // RV64D OP-FP double precision (fmt = 0b01) with exact funct7/rs2/rm checks
        0x53 => match f7 {
            0x01 | 0x05 | 0x09 | 0x0d => rm_ok,             // fadd.d, fsub.d, fmul.d, fdiv.d
            0x11 => f3 <= 2,                                 // fsgnj.d, fsgnjn.d, fsgnjx.d
            0x15 => f3 <= 1,                                 // fmin.d, fmax.d
            0x2d => rs2 == 0 && rm_ok,                       // fsqrt.d
            0x51 => f3 <= 2,                                 // fle.d, flt.d, feq.d
            0x61 | 0x69 => rs2 <= 3 && rm_ok,                // fcvt.{w,wu,l,lu}.d & fcvt.d.{w,wu,l,lu}
            0x71 => rs2 == 0 && f3 <= 1,                     // fmv.x.d, fclass.d
            0x79 => rs2 == 0 && f3 == 0,                     // fmv.d.x
            _ => false,
        },
        // RVV 1.0 OP-V exact configuration & vector ALU/FP/reduction encodings
        0x57 => match f3 {
            // OPCFG: vsetvli (bit31=0), vsetivli (bits31:30=11), vsetvl (bits31:25=0x40)
            7 => (w >> 31) == 0 || (w >> 30) == 3 || f7 == 0x40,
            // OPIVV (0), OPIVI (3), OPIVX (4): add, sub, rsub, and, or, xor, vmv/vmerge, sll, srl, sra
            0 | 3 | 4 => matches!(
                f6,
                0x00 | 0x02 | 0x03 | 0x09 | 0x0a | 0x0b | 0x17 | 0x25 | 0x28 | 0x29
            ),
            // OPFVV (1), OPFVF (5): vfadd, vfsub, vfredosum, vfsgnj/n/x, vfsqrt (0x13), vfmv (0x17), vfdiv, vfmul
            1 | 5 => matches!(f6, 0x00 | 0x02 | 0x03 | 0x08 | 0x09 | 0x0a | 0x13 | 0x17 | 0x20 | 0x24),
            // OPMVV (2), OPMVX (6): vredsum/and/or/xor, vmv.x.s/vmv.s.x (0x10), vmul (0x25)
            2 | 6 => matches!(f6, 0x00 | 0x01 | 0x02 | 0x03 | 0x10 | 0x25),
            _ => false,
        },
        // Zbb clz/ctz/cpop (OP-IMM, funct3=1, imm=0x600..0x602) & Zicbop prefetch.r
        0x13 => {
            (f3 == 1 && matches!(w >> 20, 0x600..=0x602))
                || (w & 0xfff0_7fff) == crate::encode_riscv64::RV_PREFETCH_R
        }
        // Zba sh1add/sh2add/sh3add, Zbb andn, Zicond czero.eqz/czero.nez
        0x33 => {
            (f7 == 0x10 && matches!(f3, 2 | 4 | 6))
                || (f7 == 0x20 && f3 == 7)
                || (f7 == 0x07 && matches!(f3, 5 | 7))
        }
        _ => false,
    }
}

fn rv_b_imm(w: u32) -> i64 {
    let b12 = (w >> 31) & 1;
    let b10_5 = (w >> 25) & 0x3f;
    let b4_1 = (w >> 8) & 0xf;
    let b11 = (w >> 7) & 1;
    let raw = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1);
    sign_extend(raw, 13)
}

fn rv_j_imm(w: u32) -> i64 {
    let b20 = (w >> 31) & 1;
    let b10_1 = (w >> 21) & 0x3ff;
    let b11 = (w >> 20) & 1;
    let b19_12 = (w >> 12) & 0xff;
    let raw = (b20 << 20) | (b19_12 << 12) | (b11 << 11) | (b10_1 << 1);
    sign_extend(raw, 21)
}

pub fn decode_riscv64(
    code: &[u8],
    start: usize,
    end: usize,
) -> Result<Vec<DecodedRiscv64>, EncodeError> {
    if start > end || end > code.len() || !(end - start).is_multiple_of(4) {
        return Err(EncodeError::dec(format!(
            "riscv64 range [{start}, {end}) invalid for {} bytes",
            code.len()
        )));
    }
    let words = (end - start) / 4;
    let mut out: Vec<DecodedRiscv64> = Vec::with_capacity(words);
    for i in 0..words {
        let at = start + 4 * i;
        let w = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        if riscv_decode::decode(w).is_err() && !riscv_ext_recognized(w) {
            return Err(EncodeError::dec(format!(
                "undecodable RISC-V 64 word {w:#010x} at {at:#x}"
            )));
        }
        let op = w & 0x7f;
        let rd = (w >> 7) & 31;
        let (target, is_call, is_jump, is_branch) = match op {
            0x63 => {
                let rel = rv_b_imm(w);
                (Some((at as i64 + rel) as usize), false, false, true)
            }
            0x6f => {
                let rel = rv_j_imm(w);
                (Some((at as i64 + rel) as usize), rd != 0, rd == 0, true)
            }
            0x67 => {
                // JALR: check if preceded by AUIPC with same rs1 to compute PC-relative target!
                let rs1 = (w >> 15) & 31;
                let lo = sign_extend(w >> 20, 12);
                let paired_target = if i > 0 {
                    let prev_w = out[i - 1].word;
                    if (prev_w & 0x7f) == 0x17 && ((prev_w >> 7) & 31) == rs1 {
                        let hi = ((prev_w & 0xffff_f000) as i32) as i64;
                        let pair_at = out[i - 1].at as i64;
                        Some((pair_at + hi + lo) as usize)
                    } else {
                        None
                    }
                } else {
                    None
                };
                (paired_target, rd != 0, rd == 0 && rs1 != 1, paired_target.is_some())
            }
            _ => (None, false, false, false),
        };
        out.push(DecodedRiscv64 {
            at,
            word: w,
            target,
            is_call,
            is_jump,
            is_branch,
        });
    }
    Ok(out)
}

pub fn check_riscv64_structure(
    code: &[u8],
    fm: &FuncMap,
    func_starts: &HashSet<usize>,
    extern_reloc_offsets: &HashSet<usize>,
    single: bool,
) -> Result<Vec<DecodedRiscv64>, EncodeError> {
    let start = fm.offset;
    let end = fm.offset + fm.size;
    let insts = decode_riscv64(code, start, end)?;
    let is_external_target =
        |t: usize| func_starts.contains(&t) || (single && (t < start || t >= end));

    for (idx, mi) in insts.iter().enumerate() {
        if !mi.is_branch {
            continue;
        }
        // Check if this jalr's preceding auipc has an external RvCallPlt relocation.
        if (mi.word & 0x7f) == 0x67
            && idx > 0
            && extern_reloc_offsets.contains(&insts[idx - 1].at)
        {
            continue;
        }
        let Some(target) = mi.target else {
            continue;
        };
        if mi.is_call {
            if !is_external_target(target) {
                return Err(EncodeError::dec(format!(
                    "riscv64 {}: call at {:#x} targets {:#x}, not a function start",
                    fm.name, mi.at, target
                )));
            }
        } else if target >= start && target < end {
            if !(target - start).is_multiple_of(4) {
                return Err(EncodeError::dec(format!(
                    "riscv64 {}: unaligned branch target {:#x}",
                    fm.name, target
                )));
            }
        } else if !is_external_target(target) {
            return Err(EncodeError::dec(format!(
                "riscv64 {}: branch at {:#x} leaves function to {:#x}",
                fm.name, mi.at, target
            )));
        }
    }
    Ok(insts)
}

// ---------------------------------------------------------------------------
// RFC 9669 eBPF Decoding & L1 Structural Validation
// ---------------------------------------------------------------------------

/// Validates an eBPF opcode byte against RFC 9669 §3-§5 valid classes, ops, and modes.
pub fn bpf_check_opcode(op: u8) -> Result<(), EncodeError> {
    let class = op & 0x07;
    let code = op >> 4;
    let src_bit = op & 0x08;
    match class {
        // ALU (0x04) / ALU64 (0x07)
        0x04 | 0x07 => {
            if code > 0x0d {
                return Err(EncodeError::dec(format!("unknown bpf ALU opcode {op:#04x}")));
            }
            if code == 0x08 && src_bit != 0 {
                // NEG must have source bit 0
                return Err(EncodeError::dec(format!("invalid bpf NEG opcode {op:#04x}")));
            }
        }
        // JMP (0x05) / JMP32 (0x06)
        0x05 | 0x06 => {
            if code > 0x0d {
                return Err(EncodeError::dec(format!("unknown bpf JMP opcode {op:#04x}")));
            }
            if class == 0x06 && matches!(code, 0x00 | 0x08 | 0x09) {
                // JA32 exists in RFC 9669 v4 only with src=0; CALL/EXIT are JMP-only
                if code != 0x00 || src_bit != 0 {
                    return Err(EncodeError::dec(format!("invalid bpf JMP32 opcode {op:#04x}")));
                }
            }
            if class == 0x05 && matches!(code, 0x00 | 0x08 | 0x09) && src_bit != 0 {
                return Err(EncodeError::dec(format!("invalid bpf JMP opcode {op:#04x}")));
            }
        }
        // LD (0x00): only 64-bit immediate LDDW (0x18) is valid in RFC 9669
        0x00 => {
            if op != encode_bpf::BPF_LDDW {
                return Err(EncodeError::dec(format!("unknown bpf LD opcode {op:#04x}")));
            }
        }
        // LDX (0x01), ST (0x02), STX (0x03)
        0x01..=0x03 => {
            let mode = op & 0xe0;
            let valid_mode = mode == 0x60 || (class == 0x03 && mode == 0xc0);
            if !valid_mode {
                return Err(EncodeError::dec(format!(
                    "unknown bpf memory mode {op:#04x}"
                )));
            }
            // Atomic instructions only support 32-bit (W=0x00) and 64-bit (DW=0x18)
            if mode == 0xc0 {
                let sz = op & 0x18;
                if sz != 0x00 && sz != 0x18 {
                    return Err(EncodeError::dec(format!(
                        "invalid bpf atomic size in opcode {op:#04x}"
                    )));
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

pub fn decode_bpf(code: &[u8], start: usize, end: usize) -> Result<Vec<DecodedBpf>, EncodeError> {
    if start > end || end > code.len() || !(end - start).is_multiple_of(8) {
        return Err(EncodeError::dec(format!(
            "bpf range [{start}, {end}) invalid for {} bytes",
            code.len()
        )));
    }
    let mut out = Vec::with_capacity((end - start) / 8);
    let mut at = start;
    while at < end {
        let op = code[at];
        bpf_check_opcode(op)?;
        let regs = code[at + 1];
        let dst = regs & 0xf;
        let src = (regs >> 4) & 0xf;
        let off = i16::from_le_bytes(code[at + 2..at + 4].try_into().unwrap());
        let imm = i32::from_le_bytes(code[at + 4..at + 8].try_into().unwrap());
        if dst > 10 || src > 10 {
            return Err(EncodeError::dec(format!(
                "bpf invalid registers dst={dst} src={src} at {at:#x}"
            )));
        }
        if op == encode_bpf::BPF_LDDW {
            if at + 16 > end || code[at + 8] != 0 {
                return Err(EncodeError::dec(format!("truncated or malformed bpf LDDW at {at:#x}")));
            }
            let hi = u32::from_le_bytes(code[at + 12..at + 16].try_into().unwrap()) as u64;
            let imm64 = (imm as u32 as u64) | (hi << 32);
            out.push(DecodedBpf {
                at,
                opcode: op,
                dst,
                src,
                off,
                imm,
                imm64,
                target: None,
                is_call: false,
            });
            at += 16;
            continue;
        }
        let class = op & 0x07;
        let (target, is_call) = if op == encode_bpf::BPF_CALL {
            if src == encode_bpf::BPF_PSEUDO_CALL {
                let tgt = (at as i64 + 8 + (imm as i64) * 8) as usize;
                (Some(tgt), true)
            } else {
                (None, true)
            }
        } else if op == encode_bpf::BPF_JA {
            let tgt = (at as i64 + 8 + (off as i64) * 8) as usize;
            (Some(tgt), false)
        } else if op == encode_bpf::BPF_EXIT {
            (None, false)
        } else if class == 0x05 || class == 0x06 {
            // Conditional jump (JMP / JMP32)
            let tgt = (at as i64 + 8 + (off as i64) * 8) as usize;
            (Some(tgt), false)
        } else {
            (None, false)
        };
        out.push(DecodedBpf {
            at,
            opcode: op,
            dst,
            src,
            off,
            imm,
            imm64: imm as i64 as u64,
            target,
            is_call,
        });
        at += 8;
    }
    Ok(out)
}

pub fn check_bpf_structure(
    code: &[u8],
    fm: &FuncMap,
    func_starts: &HashSet<usize>,
    single: bool,
) -> Result<Vec<DecodedBpf>, EncodeError> {
    let start = fm.offset;
    let end = fm.offset + fm.size;
    let insts = decode_bpf(code, start, end)?;
    let boundaries: HashSet<usize> = insts.iter().map(|mi| mi.at).collect();
    let is_external_target =
        |t: usize| func_starts.contains(&t) || (single && (t < start || t >= end));

    for mi in &insts {
        let Some(target) = mi.target else {
            continue;
        };
        if mi.is_call {
            if !is_external_target(target) {
                return Err(EncodeError::dec(format!(
                    "bpf {}: call at {:#x} targets {:#x}, not a function start",
                    fm.name, mi.at, target
                )));
            }
        } else if target < start || target >= end || !boundaries.contains(&target) {
            return Err(EncodeError::dec(format!(
                "bpf {}: branch at {:#x} targets {:#x} outside valid instruction boundaries",
                fm.name, mi.at, target
            )));
        }
    }
    Ok(insts)
}

// ---------------------------------------------------------------------------
// WebAssembly Validation (`wasmparser::Validator` + Axiom A13)
// ---------------------------------------------------------------------------

/// Constructs the strict HILANG Wasm feature set: enables SIMD128, tail calls,
/// memory64, multi-memory, threads, bulk memory, and saturating float-to-int,
/// while explicitly FORBIDDING Wasm GC, function references, and exceptions
/// (Axiom A13).
pub fn hilang_wasm_features() -> WasmFeatures {
    WasmFeatures::WASM2
        .union(WasmFeatures::TAIL_CALL)
        .union(WasmFeatures::MULTI_MEMORY)
        .union(WasmFeatures::THREADS)
        .union(WasmFeatures::MEMORY64)
}

/// Validates a complete WebAssembly binary module with `wasmparser::Validator`
/// and verifies Axiom A13 (no GC/struct/array/non-funcref types) and `_start` export.
pub fn validate_wasm_binary(bytes: &[u8]) -> Result<(), EncodeError> {
    let mut validator = Validator::new_with_features(hilang_wasm_features());
    validator
        .validate_all(bytes)
        .map_err(|e| EncodeError::val(format!("wasmparser validation failed: {e}")))?;

    let mut has_start = false;
    let mut func_count = 0usize;
    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload.map_err(|e| EncodeError::val(format!("wasm parse error: {e}")))?;
        match payload {
            Payload::FunctionSection(reader) => {
                func_count = reader.count() as usize;
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.map_err(|e| EncodeError::val(format!("wasm export: {e}")))?;
                    if exp.name == "_start" && exp.kind == wasmparser::ExternalKind::Func {
                        has_start = true;
                    }
                }
            }
            _ => {}
        }
    }
    if func_count > 0 && !has_start {
        return Err(EncodeError::val("wasm module missing `_start` export"));
    }
    Ok(())
}

/// Collects external relocation offsets relevant for L1 branch/call checks.
pub fn extern_reloc_offsets(relocs: &[Reloc], target: Target) -> HashSet<usize> {
    let mut set = HashSet::new();
    for r in relocs {
        let relevant = match target {
            Target::X86_64 => r.kind == RelocKind::X86PLT32,
            Target::AArch64 => r.kind == RelocKind::A64Call26,
            Target::RiscV64 => r.kind == RelocKind::RvCallPlt,
            _ => false,
        };
        if relevant {
            set.insert(r.offset);
        }
    }
    set
}

/// Maps function start byte offsets to their `FuncMap`.
pub fn index_func_starts(funcs: &[FuncMap]) -> HashMap<usize, &FuncMap> {
    funcs.iter().map(|f| (f.offset, f)).collect()
}
