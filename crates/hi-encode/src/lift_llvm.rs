//! Translation validation of `--backend=llvm` ELF64 relocatable objects
//! produced by `llc` for x86-64, AArch64, and RISC-V 64.
//!
//! Ported from Go `internal/backend/mclift_llvm*.go`:
//! 1. Parses the ELF64 `ET_REL` object, allocates each `SHF_ALLOC` section into
//!    a flat address space separated by `LLVM_SECTION_SPAN` (`1 << 24`), and
//!    applies intra-object `SHT_RELA` relocations while recording external
//!    relocations.
//! 2. Runs Level-1 independent ISA decoding & branch-boundary validation
//!    (`iced-x86`, `disarm64`, `riscv-decode`) on every function symbol.
//! 3. Runs Level-2 lifting + `prove_lifted` against `m.functions`, recording
//!    `REL_MACHINE_VALUE_GRAPH` or `REL_DECODED` claims in `Report`.

use std::collections::{HashMap, HashSet};

use hi_hash::Hash;
use hi_mir::{
    FuncMap, Function, MachineGap, Module, PassValidation, REL_MACHINE_VALUE_GRAPH, Reloc,
    RelocKind, Report, STAGE_ENCODE, Target, reg_file_of,
};

use crate::common::EncodeError;
use crate::decode::{
    check_aarch64_structure, check_riscv64_structure, check_x86_64_structure, extern_reloc_offsets,
    index_func_starts,
};
use crate::lift::{lift_aarch64, lift_riscv64, lift_x86_64};
use crate::validate::{REL_DECODED, encode_decoded_payload};
use crate::vg_alloc::prove_lifted;

// ELF64 constants
const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const EM_RISCV: u16 = 243;

const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STB_LOCAL: u8 = 0;

const SHN_UNDEF: u16 = 0;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_ABS: u16 = 0xfff1;

// Relocation types
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;

const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
const R_AARCH64_JUMP26: u32 = 282;
const R_AARCH64_CALL26: u32 = 283;
const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;

const R_RISCV_BRANCH: u32 = 16;
const R_RISCV_JAL: u32 = 17;
const R_RISCV_CALL: u32 = 18;
const R_RISCV_CALL_PLT: u32 = 19;
const R_RISCV_PCREL_HI20: u32 = 23;
const R_RISCV_PCREL_LO12_I: u32 = 24;
const R_RISCV_RELAX: u32 = 51;

const LLVM_SECTION_SPAN: u64 = 1 << 24;

#[derive(Debug, Clone)]
pub struct LlvmSection {
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub data: Vec<u8>,
    pub exec: bool,
    pub write: bool,
}

#[derive(Debug, Clone)]
pub struct LlvmSym {
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub sec: usize,
    pub is_func: bool,
    pub is_object: bool,
}

#[derive(Debug, Clone)]
pub struct LlvmObject {
    pub target: Target,
    pub sections: Vec<LlvmSection>,
    pub syms: Vec<LlvmSym>,
    pub by_name: HashMap<String, usize>,
    pub text: Vec<u8>,
    pub raw_text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub relocs: Vec<Reloc>,
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, EncodeError> {
    let slice = b
        .get(off..off + 2)
        .ok_or_else(|| EncodeError::val("llc object: truncated u16"))?;
    Ok(u16::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, EncodeError> {
    let slice = b
        .get(off..off + 4)
        .ok_or_else(|| EncodeError::val("llc object: truncated u32"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, EncodeError> {
    let slice = b
        .get(off..off + 8)
        .ok_or_else(|| EncodeError::val("llc object: truncated u64"))?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn read_cstr(strtab: &[u8], off: usize) -> String {
    if off >= strtab.len() {
        return String::new();
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

struct RawShdr {
    name_off: usize,
    sh_type: u32,
    flags: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: usize,
}

struct RawSym {
    name: String,
    info: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

/// Parses an ELF64 `ET_REL` object produced by `llc` for `target`, resolves
/// intra-object relocations, and flattens executable sections into `text` + `funcs`.
pub fn load_llvm_object(obj: &[u8], target: Target) -> Result<LlvmObject, EncodeError> {
    let want_machine = match target {
        Target::X86_64 => EM_X86_64,
        Target::AArch64 => EM_AARCH64,
        Target::RiscV64 => EM_RISCV,
        other => {
            return Err(EncodeError::val(format!(
                "llc object validation unsupported for target {other}"
            )));
        }
    };
    if obj.len() < 64 || obj[0..4] != ELF_MAGIC {
        return Err(EncodeError::val("llc object: not an ELF file"));
    }
    if obj[4] != ELFCLASS64 || obj[5] != ELFDATA2LSB {
        return Err(EncodeError::val("llc object: expected little-endian ELF64"));
    }
    let e_type = read_u16(obj, 16)?;
    let e_machine = read_u16(obj, 18)?;
    if e_type != ET_REL || e_machine != want_machine {
        return Err(EncodeError::val(format!(
            "llc object: type={e_type} machine={e_machine}, want ET_REL ({ET_REL}) machine={want_machine}"
        )));
    }
    let e_shoff = read_u64(obj, 40)? as usize;
    let e_shentsize = read_u16(obj, 58)? as usize;
    let e_shnum = read_u16(obj, 60)? as usize;
    let e_shstrndx = read_u16(obj, 62)? as usize;
    if e_shentsize < 64 || e_shnum == 0 || e_shoff + e_shentsize * e_shnum > obj.len() {
        return Err(EncodeError::val("llc object: invalid section header table"));
    }

    let mut raw_shdrs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let base = e_shoff + i * e_shentsize;
        raw_shdrs.push(RawShdr {
            name_off: read_u32(obj, base)? as usize,
            sh_type: read_u32(obj, base + 4)?,
            flags: read_u64(obj, base + 8)?,
            offset: read_u64(obj, base + 24)? as usize,
            size: read_u64(obj, base + 32)? as usize,
            link: read_u32(obj, base + 40)? as usize,
            info: read_u32(obj, base + 44)? as usize,
        });
    }

    let shstrtab: &[u8] = if e_shstrndx < raw_shdrs.len() {
        let s = &raw_shdrs[e_shstrndx];
        obj.get(s.offset..s.offset + s.size).unwrap_or(&[])
    } else {
        &[]
    };

    let mut sections = Vec::new();
    let mut sec_map: Vec<Option<usize>> = vec![None; e_shnum];
    for (i, s) in raw_shdrs.iter().enumerate() {
        if (s.flags & SHF_ALLOC) == 0 || s.size == 0 {
            continue;
        }
        if (s.size as u64) >= LLVM_SECTION_SPAN {
            return Err(EncodeError::val(format!(
                "llc object: section {} too large ({} bytes)",
                read_cstr(shstrtab, s.name_off),
                s.size
            )));
        }
        let data = if s.sh_type == SHT_NOBITS {
            vec![0u8; s.size]
        } else {
            obj.get(s.offset..s.offset + s.size)
                .ok_or_else(|| EncodeError::val("llc object: truncated section data"))?
                .to_vec()
        };
        let sec_idx = sections.len();
        sec_map[i] = Some(sec_idx);
        sections.push(LlvmSection {
            name: read_cstr(shstrtab, s.name_off),
            addr: ((sec_idx + 1) as u64) * LLVM_SECTION_SPAN,
            size: s.size as u64,
            data,
            exec: (s.flags & SHF_EXECINSTR) != 0,
            write: (s.flags & SHF_WRITE) != 0,
        });
    }

    // Parse SHT_SYMTAB
    let mut raw_syms = Vec::new();
    for s in &raw_shdrs {
        if s.sh_type != SHT_SYMTAB {
            continue;
        }
        if s.link >= raw_shdrs.len() || !s.size.is_multiple_of(24) {
            return Err(EncodeError::val("llc object: malformed symtab"));
        }
        let str_sh = &raw_shdrs[s.link];
        let strtab = obj
            .get(str_sh.offset..str_sh.offset + str_sh.size)
            .ok_or_else(|| EncodeError::val("llc object: truncated strtab"))?;
        let count = s.size / 24;
        for j in 0..count {
            let p = s.offset + j * 24;
            let st_name = read_u32(obj, p)? as usize;
            let st_info = *obj
                .get(p + 4)
                .ok_or_else(|| EncodeError::val("llc object: truncated sym"))?;
            let st_shndx = read_u16(obj, p + 6)?;
            let st_value = read_u64(obj, p + 8)?;
            let st_size = read_u64(obj, p + 16)?;
            raw_syms.push(RawSym {
                name: read_cstr(strtab, st_name),
                info: st_info,
                shndx: st_shndx,
                value: st_value,
                size: st_size,
            });
        }
        break;
    }

    let sym_addr = |rs: &RawSym, sections: &[LlvmSection]| -> Option<(u64, Option<usize>)> {
        if rs.shndx == SHN_ABS {
            return Some((rs.value, None));
        }
        if rs.shndx == SHN_UNDEF || rs.shndx >= SHN_LORESERVE {
            return None;
        }
        let sec_idx = *sec_map.get(rs.shndx as usize)?.as_ref()?;
        Some((sections[sec_idx].addr + rs.value, Some(sec_idx)))
    };

    let mut syms = Vec::new();
    let mut by_name = HashMap::new();
    for rs in &raw_syms {
        let Some((addr, Some(sec))) = sym_addr(rs, &sections) else {
            continue;
        };
        if rs.name.is_empty() {
            continue;
        }
        let st_type = rs.info & 0xf;
        let st_bind = rs.info >> 4;
        if !matches!(st_type, STT_FUNC | STT_OBJECT | STT_NOTYPE) {
            continue;
        }
        if st_type == STT_NOTYPE && st_bind == STB_LOCAL && rs.name.starts_with('$') {
            continue; // ARM/RISC-V mapping symbol ($x/$d)
        }
        let idx = syms.len();
        by_name.entry(rs.name.clone()).or_insert(idx);
        syms.push(LlvmSym {
            name: rs.name.clone(),
            addr,
            size: rs.size,
            sec,
            is_func: st_type == STT_FUNC,
            is_object: st_type == STT_OBJECT,
        });
    }

    // Build flat executable text layout for all exec sections so FuncMaps and
    // cross-function branch targets share one contiguous byte slice.
    let mut exec_base_in_text: HashMap<usize, usize> = HashMap::new();
    let mut text = Vec::new();
    for (si, sec) in sections.iter().enumerate() {
        if !sec.exec {
            continue;
        }
        while !text.len().is_multiple_of(16) {
            text.push(if target == Target::X86_64 { 0xcc } else { 0 });
        }
        exec_base_in_text.insert(si, text.len());
        text.extend_from_slice(&sec.data);
    }

    // Preserve unpatched pre-relocation `.text` bytes for manifest code binding.
    let raw_text = text.clone();

    // Apply SHT_RELA relocations to both `sections` and flattened `text`.
    let mut relocs = Vec::new();
    for s in &raw_shdrs {
        if s.sh_type == SHT_REL {
            return Err(EncodeError::val(format!(
                "llc object: unsupported SHT_REL section {}",
                read_cstr(shstrtab, s.name_off)
            )));
        }
        if s.sh_type != SHT_RELA {
            continue;
        }
        let Some(Some(target_sec)) = sec_map.get(s.info).copied() else {
            continue;
        };
        if !s.size.is_multiple_of(24) {
            return Err(EncodeError::val("llc object: malformed RELA table"));
        }
        let text_base = exec_base_in_text.get(&target_sec).copied();
        let count = s.size / 24;
        for j in 0..count {
            let p = s.offset + j * 24;
            let r_offset = read_u64(obj, p)? as usize;
            let r_info = read_u64(obj, p + 8)?;
            let r_addend = read_u64(obj, p + 16)? as i64;
            let r_sym = (r_info >> 32) as usize;
            let r_type = (r_info & 0xffff_ffff) as u32;
            let Some(rs) = raw_syms.get(r_sym) else {
                return Err(EncodeError::val(format!(
                    "llc object: reloc references out-of-range symbol {r_sym}"
                )));
            };
            let resolved = sym_addr(rs, &sections);
            let is_external = resolved.is_none();

            if let Some(tb) = text_base {
                let text_off = tb + r_offset;
                if is_external {
                    if let Some(kind) = map_elf_reloc_kind(target, r_type) {
                        relocs.push(Reloc {
                            offset: text_off,
                            kind,
                            symbol: rs.name.clone(),
                            addend: r_addend,
                        });
                    }
                    continue;
                }
                let (sym_a, sym_sec) = resolved.unwrap();
                // Compute flat text address if target is in an exec section, else section addr.
                let target_flat_addr = if let Some(sidx) = sym_sec
                    && let Some(&dst_tb) = exec_base_in_text.get(&sidx)
                {
                    dst_tb as i64 + (sym_a - sections[sidx].addr) as i64
                } else {
                    sym_a as i64
                };
                apply_text_reloc(
                    target,
                    r_type,
                    &mut text,
                    text_off,
                    target_flat_addr,
                    r_addend,
                    &rs.name,
                    &mut relocs,
                )?;
            }
        }
    }

    // Build FuncMaps for all STT_FUNC symbols in executable sections.
    let mut funcs = Vec::new();
    for sym in &syms {
        if !sym.is_func {
            continue;
        }
        let Some(&tb) = exec_base_in_text.get(&sym.sec) else {
            continue;
        };
        let rel = (sym.addr - sections[sym.sec].addr) as usize;
        let sz = if sym.size > 0 {
            sym.size as usize
        } else {
            sections[sym.sec].data.len().saturating_sub(rel)
        };
        if sz == 0 {
            continue;
        }
        funcs.push(FuncMap {
            name: sym.name.clone(),
            offset: tb + rel,
            size: sz,
        });
    }
    funcs.sort_by_key(|f| f.offset);

    Ok(LlvmObject {
        target,
        sections,
        syms,
        by_name,
        text,
        raw_text,
        funcs,
        relocs,
    })
}

fn map_elf_reloc_kind(target: Target, r_type: u32) -> Option<RelocKind> {
    match (target, r_type) {
        (Target::X86_64, R_X86_64_PC32) => Some(RelocKind::X86PC32),
        (Target::X86_64, R_X86_64_PLT32) => Some(RelocKind::X86PLT32),
        (Target::AArch64, R_AARCH64_ADR_PREL_PG_HI21) => Some(RelocKind::A64AdrPage),
        (Target::AArch64, R_AARCH64_ADD_ABS_LO12_NC | R_AARCH64_LDST64_ABS_LO12_NC) => {
            Some(RelocKind::A64AddLo12)
        }
        (Target::AArch64, R_AARCH64_CALL26 | R_AARCH64_JUMP26) => Some(RelocKind::A64Call26),
        (Target::RiscV64, R_RISCV_PCREL_HI20) => Some(RelocKind::RvPcRelHi20),
        (Target::RiscV64, R_RISCV_PCREL_LO12_I) => Some(RelocKind::RvPcRelLo12I),
        (Target::RiscV64, R_RISCV_CALL | R_RISCV_CALL_PLT) => Some(RelocKind::RvCallPlt),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_text_reloc(
    target: Target,
    r_type: u32,
    text: &mut [u8],
    at: usize,
    sym_addr: i64,
    addend: i64,
    sym_name: &str,
    relocs: &mut Vec<Reloc>,
) -> Result<(), EncodeError> {
    let val = sym_addr.wrapping_add(addend);
    match (target, r_type) {
        (Target::X86_64, R_X86_64_PC32 | R_X86_64_PLT32) => {
            let rel = val - at as i64;
            if at + 4 > text.len() {
                return Err(EncodeError::val("llc x86-64 reloc out of bounds"));
            }
            text[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        (Target::X86_64, R_X86_64_64) => {
            if at + 8 > text.len() {
                return Err(EncodeError::val("llc x86-64 reloc64 out of bounds"));
            }
            text[at..at + 8].copy_from_slice(&(val as u64).to_le_bytes());
        }
        (Target::X86_64, R_X86_64_32 | R_X86_64_32S) => {
            if at + 4 > text.len() {
                return Err(EncodeError::val("llc x86-64 reloc32 out of bounds"));
            }
            text[at..at + 4].copy_from_slice(&(val as u32).to_le_bytes());
        }
        (Target::AArch64, R_AARCH64_CALL26 | R_AARCH64_JUMP26) => {
            if at + 4 > text.len() {
                return Err(EncodeError::val("llc aarch64 reloc out of bounds"));
            }
            let w = u32::from_le_bytes(text[at..at + 4].try_into().unwrap());
            let disp = ((val - at as i64) >> 2) as u32 & 0x03ff_ffff;
            let patched = (w & 0xfc00_0000) | disp;
            text[at..at + 4].copy_from_slice(&patched.to_le_bytes());
        }
        (Target::AArch64, R_AARCH64_ADR_PREL_PG_HI21 | R_AARCH64_ADD_ABS_LO12_NC | R_AARCH64_LDST64_ABS_LO12_NC) => {
            if let Some(kind) = map_elf_reloc_kind(target, r_type) {
                relocs.push(Reloc {
                    offset: at,
                    kind,
                    symbol: sym_name.to_owned(),
                    addend,
                });
            }
        }
        (Target::RiscV64, R_RISCV_CALL | R_RISCV_CALL_PLT) => {
            if at + 8 > text.len() {
                return Err(EncodeError::val("llc riscv64 call reloc out of bounds"));
            }
            let rel = val - at as i64;
            let hi = ((rel + 0x800) >> 12) as u32 & 0xf_ffff;
            let lo = (rel as u32) & 0xfff;
            let w0 = u32::from_le_bytes(text[at..at + 4].try_into().unwrap());
            let w1 = u32::from_le_bytes(text[at + 4..at + 8].try_into().unwrap());
            text[at..at + 4].copy_from_slice(&((w0 & 0xfff) | (hi << 12)).to_le_bytes());
            text[at + 4..at + 8].copy_from_slice(&((w1 & 0x000f_ffff) | (lo << 20)).to_le_bytes());
        }
        (Target::RiscV64, R_RISCV_JAL) => {
            if at + 4 > text.len() {
                return Err(EncodeError::val("llc riscv64 jal reloc out of bounds"));
            }
            let rel = (val - at as i64) as u32;
            let w = u32::from_le_bytes(text[at..at + 4].try_into().unwrap()) & 0xfff;
            let imm = ((rel >> 20) & 1) << 31
                | ((rel >> 1) & 0x3ff) << 21
                | ((rel >> 11) & 1) << 20
                | ((rel >> 12) & 0xff) << 12;
            text[at..at + 4].copy_from_slice(&(w | imm).to_le_bytes());
        }
        (Target::RiscV64, R_RISCV_BRANCH | R_RISCV_RELAX) => {}
        (Target::RiscV64, R_RISCV_PCREL_HI20 | R_RISCV_PCREL_LO12_I) => {
            if let Some(kind) = map_elf_reloc_kind(target, r_type) {
                relocs.push(Reloc {
                    offset: at,
                    kind,
                    symbol: sym_name.to_owned(),
                    addend,
                });
            }
        }
        _ => {}
    }
    Ok(())
}

/// Validates an ELF64 relocatable object produced by `llc` (`--backend=llvm`)
/// against its source MIR [`Module`], running Level-1 structural decoding and
/// Level-2 lifting + `prove_lifted`, and appending validation records to `report`.
pub fn validate_llvm_object(
    m: &Module,
    obj_bytes: &[u8],
    report: &mut Report,
) -> Result<(), EncodeError> {
    let lo = load_llvm_object(obj_bytes, m.target)?;
    if lo.funcs.is_empty() {
        return Err(EncodeError::val("llc object: contains no STT_FUNC symbols"));
    }

    let starts = index_func_starts(&lo.funcs);
    let start_set: HashSet<usize> = starts.keys().copied().collect();
    let ext_relocs = extern_reloc_offsets(&lo.relocs, m.target);
    let relocs_by_off: HashMap<usize, &Reloc> =
        lo.relocs.iter().map(|r| (r.offset, r)).collect();
    let rf = reg_file_of(m);
    let fn_by_name: HashMap<String, &Function> = {
        let mut map = HashMap::new();
        for f in &m.functions {
            map.insert(f.name.clone(), f);
            if !m.entry.is_empty() && f.name == m.entry {
                map.insert("hi.entry".to_owned(), f);
            }
            if let Some(cc) = &f.c
                && !cc.symbol.is_empty()
            {
                map.insert(cc.symbol.clone(), f);
            }
            let mangled = format!(
                "hi.{}",
                f.name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                    .collect::<String>()
            );
            map.entry(mangled).or_insert(f);
        }
        map
    };

    for fm in &lo.funcs {
        let start = fm.offset;
        let end = fm.offset + fm.size;
        let raw_fn_bytes = &lo.raw_text[start..end];
        let orig = fn_by_name.get(&fm.name).copied();
        let before_hash = orig.map(Function::hash).unwrap_or(Hash::ZERO);
        let after_hash = Hash::bytes(raw_fn_bytes);

        let (lifted_res, cross_call_offsets) = match m.target {
            Target::X86_64 => {
                let insts = check_x86_64_structure(
                    &lo.text,
                    fm,
                    &start_set,
                    &ext_relocs,
                    lo.funcs.len() == 1,
                )?;
                let cross: Vec<usize> = insts
                    .iter()
                    .filter(|mi| {
                        (mi.is_call
                            || (mi.is_jump
                                && mi.target.is_some_and(|t| t < start || t >= end)))
                            && mi.target.is_some()
                    })
                    .map(|mi| mi.at - start)
                    .collect();
                let lifted = match orig {
                    Some(f) => {
                        lift_x86_64(&lo.text, &insts, fm, f, m, &starts, &relocs_by_off, rf)
                    }
                    None => Err("runtime helper symbol".to_owned()),
                };
                (lifted, cross)
            }
            Target::AArch64 => {
                let insts = check_aarch64_structure(
                    &lo.text,
                    fm,
                    &start_set,
                    &ext_relocs,
                    lo.funcs.len() == 1,
                )?;
                let cross: Vec<usize> = insts
                    .iter()
                    .filter(|mi| {
                        (mi.is_call
                            || (mi.is_jump
                                && mi.target.is_some_and(|t| t < start || t >= end)))
                            && mi.target.is_some()
                    })
                    .map(|mi| mi.at - start)
                    .collect();
                let lifted = match orig {
                    Some(f) => lift_aarch64(&insts, fm, f, m, &starts, &relocs_by_off, rf),
                    None => Err("runtime helper symbol".to_owned()),
                };
                (lifted, cross)
            }
            Target::RiscV64 => {
                let insts = check_riscv64_structure(
                    &lo.text,
                    fm,
                    &start_set,
                    &ext_relocs,
                    lo.funcs.len() == 1,
                )?;
                let cross: Vec<usize> = insts
                    .iter()
                    .filter(|mi| {
                        (mi.is_call
                            || (mi.is_jump
                                && mi.target.is_some_and(|t| t < start || t >= end)))
                            && mi.target.is_some()
                    })
                    .map(|mi| mi.at - start)
                    .collect();
                let lifted = match orig {
                    Some(f) => lift_riscv64(&insts, fm, f, m, &starts, &relocs_by_off, rf),
                    None => Err("runtime helper symbol".to_owned()),
                };
                (lifted, cross)
            }
            _ => unreachable!(),
        };

        let mut pv = PassValidation::new(STAGE_ENCODE, &fm.name, before_hash, after_hash);
        match (orig, lifted_res) {
            (Some(f), Ok(lifted)) => match prove_lifted(f, &lifted, rf, m.target) {
                Ok(proof) => {
                    pv.add_claim(REL_MACHINE_VALUE_GRAPH, Some(proof));
                    report.machine_proved.push(fm.name.clone());
                }
                Err(reason) => {
                    pv.add_claim(
                        REL_DECODED,
                        Some(encode_decoded_payload(
                            m.target,
                            raw_fn_bytes,
                            &cross_call_offsets,
                        )),
                    );
                    report.machine_decoded.push(MachineGap {
                        function: fm.name.clone(),
                        reason,
                    });
                }
            },
            (Some(_), Err(reason)) => {
                pv.add_claim(
                    REL_DECODED,
                    Some(encode_decoded_payload(
                        m.target,
                        raw_fn_bytes,
                        &cross_call_offsets,
                    )),
                );
                report.machine_decoded.push(MachineGap {
                    function: fm.name.clone(),
                    reason,
                });
            }
            (None, _) => {
                pv.add_claim(
                    REL_DECODED,
                    Some(encode_decoded_payload(
                        m.target,
                        raw_fn_bytes,
                        &cross_call_offsets,
                    )),
                );
            }
        }
        report.validation.push(pv);
    }

    Ok(())
}
