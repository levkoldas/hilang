//! DWARF Call Frame Information (`.eh_frame`) generator for x86-64, AArch64,
//! and RISC-V 64 relocatable ELF64 objects.

use std::collections::{BTreeMap, HashMap};

use hi_mir::Object as MirObject;
use object::elf;

use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection};
use crate::reloc::reloc_pc32;
use crate::targets::{EM_AARCH64, EM_RISCV, EM_X86_64, TargetSpec};

// DWARF Call Frame Instruction opcodes sourced from `gimli::constants`.
const DW_CFA_ADVANCE_LOC: u8 = gimli::DW_CFA_advance_loc.0;
const DW_CFA_OFFSET: u8 = gimli::DW_CFA_offset.0;
const DW_CFA_RESTORE: u8 = gimli::DW_CFA_restore.0;
const DW_CFA_OFFSET_EXTENDED: u8 = gimli::DW_CFA_offset_extended.0;
const DW_CFA_RESTORE_EXTENDED: u8 = gimli::DW_CFA_restore_extended.0;
const DW_CFA_ADVANCE_LOC1: u8 = gimli::DW_CFA_advance_loc1.0;
const DW_CFA_ADVANCE_LOC2: u8 = gimli::DW_CFA_advance_loc2.0;
const DW_CFA_ADVANCE_LOC4: u8 = gimli::DW_CFA_advance_loc4.0;
const DW_CFA_UNDEFINED: u8 = gimli::DW_CFA_undefined.0;
const DW_CFA_SAME_VALUE: u8 = gimli::DW_CFA_same_value.0;
const DW_CFA_REGISTER: u8 = gimli::DW_CFA_register.0;
const DW_CFA_REMEMBER_STATE: u8 = gimli::DW_CFA_remember_state.0;
const DW_CFA_RESTORE_STATE: u8 = gimli::DW_CFA_restore_state.0;
const DW_CFA_DEF_CFA: u8 = gimli::DW_CFA_def_cfa.0;
const DW_CFA_DEF_CFA_REGISTER: u8 = gimli::DW_CFA_def_cfa_register.0;
const DW_CFA_DEF_CFA_OFFSET: u8 = gimli::DW_CFA_def_cfa_offset.0;

/// Individual DWARF CFI instruction kind for a function frame row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfiOp {
    DefCfa,
    DefCfaRegister,
    DefCfaOffset,
    Offset,
    Restore,
    Remember,
    RestoreState,
    Register,
    SameValue,
}

/// One instruction-boundary CFI rule change inside a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfiRow {
    pub offset: usize,
    pub op: CfiOp,
    pub reg: i32,
    pub value: i64,
}

/// Complete CFI frame description for one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncCfi {
    pub name: String,
    pub outermost: bool,
    pub rows: Vec<CfiRow>,
}

struct FrameAbi {
    code_align: u64,
    ra: u64,
    sp: u64,
    cfa_offset: u64,
    ra_saved: bool,
}

const fn frame_abi_of(machine: u16) -> FrameAbi {
    match machine {
        EM_AARCH64 => FrameAbi {
            code_align: 4,
            ra: 30,
            sp: 31,
            cfa_offset: 0,
            ra_saved: false,
        },
        EM_RISCV => FrameAbi {
            code_align: 1,
            ra: 1,
            sp: 2,
            cfa_offset: 0,
            ra_saved: false,
        },
        _ => FrameAbi {
            code_align: 1,
            ra: 16,
            sp: 7,
            cfa_offset: 8,
            ra_saved: true,
        },
    }
}

pub(crate) fn append_uleb(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            buf.push(byte | 0x80);
        } else {
            buf.push(byte);
            break;
        }
    }
}

pub(crate) fn append_sleb(buf: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

/// Maps a `hi_mir` physical register color to its DWARF register number on `machine`.
///
/// On AArch64, SIMD/FP colors `32..64` (`v0..v31` / `d0..d31`) map to DWARF `64..95`
/// (so callee-saved `d8..d15` = colors `40..47` map to DWARF `72..79`); values already
/// `>= 64` are preserved as DWARF register numbers.
pub(crate) fn dwarf_reg_num(machine: u16, color: u32) -> u32 {
    match machine {
        EM_X86_64 => match color {
            0 => 0,               // RAX
            1 => 2,               // RCX
            2 => 1,               // RDX
            3 => 3,               // RBX
            4 => 7,               // RSP
            5 => 6,               // RBP
            6 => 4,               // RSI
            7 => 5,               // RDI
            8..=15 => color,      // R8..R15
            16..=31 => color + 1, // XMM0..XMM15 -> DWARF 17..32
            other => other,
        },
        EM_AARCH64 => {
            if (32..64).contains(&color) {
                color + 32 // V0..V31 / d0..d31 -> DWARF 64..95 (d8..d15 = 72..79)
            } else {
                color
            }
        }
        EM_RISCV => color,
        _ => color,
    }
}

/// Returns the ABI entry CFA offset (`CFA = SP + offset`) for `machine`.
pub(crate) const fn frame_abi_initial_cfa(machine: u16) -> i64 {
    frame_abi_of(machine).cfa_offset as i64
}

/// Converts a `hi_mir::FuncCfi` (rule-based frame description) into a
/// [`FuncCfi`] suitable for [`add_eh_frame`].
#[must_use]
pub fn func_cfi_from_mir(machine: u16, mir_cfi: &hi_mir::FuncCfi, outermost: bool) -> FuncCfi {
    let abi = frame_abi_of(machine);
    let mut cur_cfa_reg = abi.sp as u32;
    let mut cur_cfa_off = abi.cfa_offset as i64;
    let mut saved: BTreeMap<u32, i64> = BTreeMap::new();
    let mut rows = Vec::new();

    let mut rules = mir_cfi.rules.clone();
    rules.sort_by_key(|r| r.offset);

    let already_shifted = mir_cfi.start > 0
        && !rules.is_empty()
        && rules
            .iter()
            .all(|r| r.offset >= mir_cfi.start && r.offset <= mir_cfi.start.saturating_add(mir_cfi.size));

    for rule in rules {
        let abs_off = if already_shifted {
            rule.offset
        } else {
            mir_cfi.start.saturating_add(rule.offset)
        };

        let next_cfa_reg = if rule.cfa_reg == 0 {
            cur_cfa_reg
        } else {
            dwarf_reg_num(machine, rule.cfa_reg)
        };
        let next_cfa_off = rule.cfa_offset;

        if next_cfa_reg != cur_cfa_reg && next_cfa_off != cur_cfa_off {
            rows.push(CfiRow {
                offset: abs_off,
                op: CfiOp::DefCfa,
                reg: next_cfa_reg as i32,
                value: next_cfa_off,
            });
            cur_cfa_reg = next_cfa_reg;
            cur_cfa_off = next_cfa_off;
        } else if next_cfa_reg != cur_cfa_reg {
            rows.push(CfiRow {
                offset: abs_off,
                op: CfiOp::DefCfaRegister,
                reg: next_cfa_reg as i32,
                value: 0,
            });
            cur_cfa_reg = next_cfa_reg;
        } else if next_cfa_off != cur_cfa_off {
            rows.push(CfiRow {
                offset: abs_off,
                op: CfiOp::DefCfaOffset,
                reg: 0,
                value: next_cfa_off,
            });
            cur_cfa_off = next_cfa_off;
        }

        if rule.saved_regs.is_empty()
            && cur_cfa_reg == abi.sp as u32
            && cur_cfa_off == abi.cfa_offset as i64
            && !saved.is_empty()
        {
            for &dreg in saved.keys() {
                rows.push(CfiRow {
                    offset: abs_off,
                    op: CfiOp::Restore,
                    reg: dreg as i32,
                    value: 0,
                });
            }
            saved.clear();
        } else {
            for &(reg_color, cfa_off) in &rule.saved_regs {
                let dreg = dwarf_reg_num(machine, reg_color);
                if saved.get(&dreg) != Some(&cfa_off) {
                    rows.push(CfiRow {
                        offset: abs_off,
                        op: CfiOp::Offset,
                        reg: dreg as i32,
                        value: cfa_off,
                    });
                    saved.insert(dreg, cfa_off);
                }
            }
        }
    }

    FuncCfi {
        name: mir_cfi.name.clone(),
        outermost,
        rows,
    }
}

/// Emits `.eh_frame` directly from `hi_mir::FuncCfi` descriptions (converting
/// all `CfiRule`s and synthesizing minimal FDEs for any remaining functions in
/// `mir_obj.funcs`).
pub fn add_eh_frame_from_mir(
    target: &TargetSpec,
    out: &mut LinkObject,
    text_sec: usize,
    mir_obj: &MirObject,
    mir_cfi: &[hi_mir::FuncCfi],
) -> Result<(), CodegenError> {
    if mir_cfi.is_empty() {
        return add_eh_frame(target, out, text_sec, mir_obj, &[]);
    }
    let by_name: HashMap<&str, &hi_mir::FuncCfi> =
        mir_cfi.iter().map(|c| (c.name.as_str(), c)).collect();
    let mut converted = Vec::with_capacity(mir_obj.funcs.len().max(mir_cfi.len()));
    let mut seen = HashMap::new();
    for f in &mir_obj.funcs {
        let outermost = !mir_obj.entry.is_empty() && f.name == mir_obj.entry;
        if let Some(&mc) = by_name.get(f.name.as_str()) {
            converted.push(func_cfi_from_mir(target.machine, mc, outermost));
        } else {
            converted.push(FuncCfi {
                name: f.name.clone(),
                outermost,
                rows: Vec::new(),
            });
        }
        seen.insert(f.name.as_str(), ());
    }
    for mc in mir_cfi {
        if !seen.contains_key(mc.name.as_str()) {
            let outermost = !mir_obj.entry.is_empty() && mc.name == mir_obj.entry;
            converted.push(func_cfi_from_mir(target.machine, mc, outermost));
        }
    }
    add_eh_frame(target, out, text_sec, mir_obj, &converted)
}

/// Emits `.eh_frame` (one CIE + one FDE per function) into `out`.
///
/// If `explicit_cfi` is non-empty, its rows are emitted verbatim; otherwise,
/// minimal valid FDEs are synthesized for every function in `mir_obj.funcs`
/// (marking the entry function outermost with `DW_CFA_undefined RA`).
pub fn add_eh_frame(
    target: &TargetSpec,
    out: &mut LinkObject,
    text_sec: usize,
    mir_obj: &MirObject,
    explicit_cfi: &[FuncCfi],
) -> Result<(), CodegenError> {
    if explicit_cfi.is_empty() && mir_obj.funcs.is_empty() {
        return Ok(());
    }

    let abi = frame_abi_of(target.machine);
    let mut cie: Vec<u8> = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, b'z', b'R', 0];
    append_uleb(&mut cie, abi.code_align);
    append_sleb(&mut cie, -8);
    append_uleb(&mut cie, abi.ra);
    cie.extend_from_slice(&[1, 0x1b]); // aug len=1, FDE ptr enc = pcrel | sdata4
    cie.push(DW_CFA_DEF_CFA);
    append_uleb(&mut cie, abi.sp);
    append_uleb(&mut cie, abi.cfa_offset);
    if abi.ra_saved {
        cie.push(DW_CFA_OFFSET | (abi.ra as u8));
        append_uleb(&mut cie, 1);
    }
    while !cie.len().is_multiple_of(8) {
        cie.push(0); // DW_CFA_nop
    }
    let cie_body_len = (cie.len() - 4) as u32;
    cie[0..4].copy_from_slice(&cie_body_len.to_le_bytes());

    let mut frame = cie;
    let mut relocs = Vec::new();
    let text_sym = out.section_symbol(text_sec);
    let by_name: HashMap<&str, (usize, usize)> = mir_obj
        .funcs
        .iter()
        .map(|f| (f.name.as_str(), (f.offset, f.size)))
        .collect();

    let synthesized: Vec<FuncCfi>;
    let entries: &[FuncCfi] = if !explicit_cfi.is_empty() {
        explicit_cfi
    } else {
        synthesized = mir_obj
            .funcs
            .iter()
            .map(|f| FuncCfi {
                name: f.name.clone(),
                outermost: !mir_obj.entry.is_empty() && f.name == mir_obj.entry,
                rows: Vec::new(),
            })
            .collect();
        &synthesized
    };

    for entry in entries {
        let Some(&(f_start, f_size)) = by_name.get(entry.name.as_str()) else {
            return Err(CodegenError::codegen(format!(
                "CFI frame description for unknown function {:?}",
                entry.name
            )));
        };
        let start = frame.len();
        let mut fde = Vec::new();
        fde.extend_from_slice(&0u32.to_le_bytes()); // length (patched below)
        fde.extend_from_slice(&((start + 4) as u32).to_le_bytes()); // CIE pointer back to 0
        relocs.push(LinkReloc {
            offset: (start + 8) as u64,
            r_type: reloc_pc32(target.machine),
            symbol: Some(text_sym),
            addend: f_start as i64,
        });
        fde.extend_from_slice(&0u32.to_le_bytes()); // pc_begin (relocated)
        fde.extend_from_slice(&(f_size as u32).to_le_bytes()); // pc_range
        fde.push(0); // augmentation data length = 0

        if entry.outermost {
            fde.push(DW_CFA_UNDEFINED);
            append_uleb(&mut fde, abi.ra);
        }

        let mut rows = entry.rows.clone();
        rows.sort_by_key(|r| r.offset);
        let mut loc = f_start as u64;
        for r in rows {
            let roff = r.offset as u64;
            if roff < loc {
                return Err(CodegenError::codegen(format!(
                    "{}: CFI row at {roff:#x} before {loc:#x}",
                    entry.name
                )));
            }
            let delta = (roff - loc) / abi.code_align;
            if delta > 0 {
                if delta < 0x40 {
                    fde.push(DW_CFA_ADVANCE_LOC | (delta as u8));
                } else if delta <= 0xff {
                    fde.push(DW_CFA_ADVANCE_LOC1);
                    fde.push(delta as u8);
                } else if delta <= 0xffff {
                    fde.push(DW_CFA_ADVANCE_LOC2);
                    fde.extend_from_slice(&(delta as u16).to_le_bytes());
                } else {
                    fde.push(DW_CFA_ADVANCE_LOC4);
                    fde.extend_from_slice(&(delta as u32).to_le_bytes());
                }
            }
            loc = roff;
            match r.op {
                CfiOp::DefCfa => {
                    if r.reg < 0 || r.value < 0 {
                        return Err(CodegenError::codegen(format!(
                            "{}: invalid DW_CFA_def_cfa reg={} offset={}",
                            entry.name, r.reg, r.value
                        )));
                    }
                    fde.push(DW_CFA_DEF_CFA);
                    append_uleb(&mut fde, r.reg as u64);
                    append_uleb(&mut fde, r.value as u64);
                }
                CfiOp::DefCfaRegister => {
                    if r.reg < 0 {
                        return Err(CodegenError::codegen(format!(
                            "{}: invalid DW_CFA_def_cfa_register reg={}",
                            entry.name, r.reg
                        )));
                    }
                    fde.push(DW_CFA_DEF_CFA_REGISTER);
                    append_uleb(&mut fde, r.reg as u64);
                }
                CfiOp::DefCfaOffset => {
                    fde.push(DW_CFA_DEF_CFA_OFFSET);
                    append_uleb(&mut fde, r.value as u64);
                }
                CfiOp::Offset => {
                    if r.value % 8 != 0 || r.value > 0 || r.reg < 0 {
                        return Err(CodegenError::codegen(format!(
                            "{}: register {} saved at CFA{:+} is invalid",
                            entry.name, r.reg, r.value
                        )));
                    }
                    if r.reg < 64 {
                        fde.push(DW_CFA_OFFSET | (r.reg as u8));
                    } else {
                        fde.push(DW_CFA_OFFSET_EXTENDED);
                        append_uleb(&mut fde, r.reg as u64);
                    }
                    append_uleb(&mut fde, (-r.value / 8) as u64);
                }
                CfiOp::Restore => {
                    if r.reg < 0 {
                        return Err(CodegenError::codegen(format!(
                            "{}: invalid DW_CFA_restore reg={}",
                            entry.name, r.reg
                        )));
                    }
                    if r.reg < 64 {
                        fde.push(DW_CFA_RESTORE | (r.reg as u8));
                    } else {
                        fde.push(DW_CFA_RESTORE_EXTENDED);
                        append_uleb(&mut fde, r.reg as u64);
                    }
                }
                CfiOp::Remember => fde.push(DW_CFA_REMEMBER_STATE),
                CfiOp::RestoreState => fde.push(DW_CFA_RESTORE_STATE),
                CfiOp::Register => {
                    fde.push(DW_CFA_REGISTER);
                    append_uleb(&mut fde, r.reg as u64);
                    append_uleb(&mut fde, r.value as u64);
                }
                CfiOp::SameValue => {
                    fde.push(DW_CFA_SAME_VALUE);
                    append_uleb(&mut fde, r.reg as u64);
                }
            }
        }
        while !fde.len().is_multiple_of(8) {
            fde.push(0); // DW_CFA_nop
        }
        let fde_body_len = (fde.len() - 4) as u32;
        fde[0..4].copy_from_slice(&fde_body_len.to_le_bytes());
        frame.extend_from_slice(&fde);
    }

    out.add_section(LinkSection {
        name: ".eh_frame".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0,
        data: frame,
        size: 0,
        align: 8,
        entsize: 0,
        relocs,
        is_rel: false,
    });
    Ok(())
}
