//! Mold-Style Deterministic 4-Pass Static ELF64 Linker and ELF64 `ET_REL`
//! Object Reader/Writer.
//!
//! Architecture:
//! - Pass 0: Fixpoint `.a` archive member selection (`select_members`).
//! - Pass 1 (`collect`): Deterministic section merging, COMDAT `SHT_GROUP`
//!   deduplication, `SHN_COMMON` handling, and priority-sorted init/fini arrays.
//! - Pass 2 (`resolve`): Global symbol resolution (strong vs weak) + all
//!   linker-defined reserved symbols.
//! - Pass 3 (`plan`): Relocation planning — GOT relaxation (`GOTPCRELX`,
//!   AArch64 `ADR_GOT_PAGE`, RISC-V `GOT_HI20`), TLS IE->LE relaxation,
//!   dynamic TLS rejection, and static PIE (`ET_DYN`) vs `ET_EXEC` selection.
//! - Pass 4 (`emit`): Page-aligned segment layout, Rayon-parallelized section
//!   copy + in-place relocation patching across disjoint output sections,
//!   `.eh_frame_hdr` construction, merged `.note.gnu.property`, deterministic
//!   `.note.gnu.build-id` (BLAKE2b-256 of raw manifest), and zero `PT_INTERP` /
//!   zero `PT_DYNAMIC` / zero `DT_NEEDED`.

use std::collections::{BTreeMap, BTreeSet};

use hashbrown::HashMap;
use hi_hash::Hash;
use object::elf;
use rayon::prelude::*;

use crate::archive::{Archive, select_members};
use crate::ehframe::{build_eh_frame_hdr, count_fdes_in_slice, eh_frame_active_len};
use crate::error::CodegenError;
use crate::reloc::{RelocClass, RelocContext, apply_reloc, can_relax_got, can_relax_ie, classify_reloc};
use crate::targets::{EM_AARCH64, EM_RISCV, EM_X86_64};

/// ELF64 structural sizes.
const EHDR_SIZE: usize = 64;
const PHDR_SIZE: usize = 56;
const SHDR_SIZE: usize = 64;
const SYM_SIZE: usize = 24;
const RELA_SIZE: usize = 24;
const REL_SIZE: usize = 16;

/// Clang's x86-64 unwind section type (`SHT_X86_64_UNWIND`).
const SHT_X86_64_UNWIND: u32 = 0x7000_0001;

/// Thread-local arena record layout constants (shared with `crt.rs`).
pub const ARENA_RECORD_BYTES: u64 = 32;
pub const X86_ARENA_RECORD_OFFSET: u64 = 0x40;
pub const VARIANT1_ARENA_RECORD_OFFSET: i64 = -(ARENA_RECORD_BYTES as i64);
const X86_TCB_BYTES: u64 = X86_ARENA_RECORD_OFFSET + ARENA_RECORD_BYTES;

/// All linker-defined reserved symbols.
pub const RESERVED_SYMBOLS: &[&str] = &[
    "__executable_start",
    "__ehdr_start",
    "__data_load",
    "__data_start",
    "__data_end",
    "__bss_start",
    "__bss_end",
    "_end",
    "_GLOBAL_OFFSET_TABLE_",
    "__preinit_array_start",
    "__preinit_array_end",
    "__init_array_start",
    "__init_array_end",
    "__fini_array_start",
    "__fini_array_end",
    "__hi_tls_image",
    "__hi_tls_image_end",
    "__hi_tls_block",
    "__hi_tls_tp",
    "__hi_tls_area",
    "__hi_tls_area_end",
];

#[must_use]
pub fn is_reserved_symbol(name: &str) -> bool {
    RESERVED_SYMBOLS.contains(&name)
}

/// Symbol section association in a [`LinkObject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymSection {
    /// Defined inside `LinkObject::sections[idx]`.
    Section(usize),
    /// Undefined external symbol (`SHN_UNDEF`).
    Undef,
    /// Absolute value (`SHN_ABS`).
    Abs,
}

/// One section inside a relocatable [`LinkObject`].
#[derive(Debug, Clone)]
pub struct LinkSection {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub data: Vec<u8>,
    /// Used for `SHT_NOBITS`; other sections use `data.len()`.
    pub size: u64,
    pub align: u64,
    pub entsize: u64,
    pub relocs: Vec<LinkReloc>,
    /// When true, emit relocations as `SHT_REL` (`.rel<name>`) without addends (eBPF ABI).
    pub is_rel: bool,
}

impl LinkSection {
    #[inline]
    pub fn byte_size(&self) -> u64 {
        if self.sh_type == elf::SHT_NOBITS.0 {
            self.size
        } else {
            self.data.len() as u64
        }
    }
}

/// One ELF symbol inside a [`LinkObject`].
#[derive(Debug, Clone)]
pub struct LinkSymbol {
    pub name: String,
    pub section: SymSection,
    pub value: u64,
    pub size: u64,
    pub global: bool,
    pub weak: bool,
    pub sym_type: u8,
}

/// One ELF relocation entry inside a [`LinkSection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkReloc {
    pub offset: u64,
    pub r_type: u32,
    /// Index into `LinkObject::symbols`, or `None` for symbol-less RISC-V hints.
    pub symbol: Option<usize>,
    pub addend: i64,
}

/// In-memory ELF64 little-endian relocatable object (`ET_REL`).
#[derive(Debug, Clone)]
pub struct LinkObject {
    pub name: String,
    pub machine: u16,
    pub osabi: u8,
    pub flags: u32,
    /// Maps member section index -> COMDAT group signature string.
    pub groups: BTreeMap<usize, String>,
    pub sections: Vec<LinkSection>,
    pub symbols: Vec<LinkSymbol>,
    sect_syms: BTreeMap<usize, usize>,
}

impl LinkObject {
    #[must_use]
    pub fn new(name: impl Into<String>, machine: u16, osabi: u8, flags: u32) -> Self {
        Self {
            name: name.into(),
            machine,
            osabi,
            flags,
            groups: BTreeMap::new(),
            sections: Vec::new(),
            symbols: Vec::new(),
            sect_syms: BTreeMap::new(),
        }
    }

    /// Appends a section and returns its index.
    pub fn add_section(&mut self, mut sec: LinkSection) -> usize {
        if sec.align == 0 {
            sec.align = 1;
        }
        let idx = self.sections.len();
        self.sections.push(sec);
        idx
    }

    /// Appends a symbol and returns its index.
    pub fn add_symbol(&mut self, sym: LinkSymbol) -> usize {
        let idx = self.symbols.len();
        self.symbols.push(sym);
        idx
    }

    /// Returns (or creates) the local `STT_SECTION` symbol for `sec`.
    pub fn section_symbol(&mut self, sec: usize) -> usize {
        if let Some(&idx) = self.sect_syms.get(&sec) {
            return idx;
        }
        let idx = self.add_symbol(LinkSymbol {
            name: String::new(),
            section: SymSection::Section(sec),
            value: 0,
            size: 0,
            global: false,
            weak: false,
            sym_type: elf::STT_SECTION.0,
        });
        self.sect_syms.insert(sec, idx);
        idx
    }

    /// Finds the first section named `name`.
    #[must_use]
    pub fn section_index(&self, name: &str) -> Option<usize> {
        self.sections.iter().position(|s| s.name == name)
    }

    /// Encodes this object as a deterministic little-endian ELF64 `ET_REL` byte stream.
    pub fn write_elf(&self) -> Result<Vec<u8>, CodegenError> {
        // ELF requires all local symbols before global/weak symbols.
        let mut order = Vec::with_capacity(self.symbols.len());
        for (i, s) in self.symbols.iter().enumerate() {
            if !s.global {
                order.push(i);
            }
        }
        let locals_count = order.len() + 1; // includes null symbol 0
        for (i, s) in self.symbols.iter().enumerate() {
            if s.global {
                order.push(i);
            }
        }
        let mut new_index = vec![0u32; self.symbols.len()];
        for (pos, &old_idx) in order.iter().enumerate() {
            new_index[old_idx] = (pos + 1) as u32;
        }

        let mut shstr = StringTable::new();
        let mut strtab = StringTable::new();

        struct OutSect {
            name: u32,
            sh_type: u32,
            flags: u64,
            size: u64,
            align: u64,
            entsize: u64,
            link: u32,
            info: u32,
            data: Vec<u8>,
            off: u64,
        }

        let mut secs = vec![OutSect {
            name: 0,
            sh_type: elf::SHT_NULL.0,
            flags: 0,
            size: 0,
            align: 0,
            entsize: 0,
            link: 0,
            info: 0,
            data: Vec::new(),
            off: 0,
        }];

        for s in &self.sections {
            secs.push(OutSect {
                name: shstr.add(&s.name),
                sh_type: s.sh_type,
                flags: s.flags,
                size: s.byte_size(),
                align: s.align,
                entsize: s.entsize,
                link: 0,
                info: 0,
                data: s.data.clone(),
                off: 0,
            });
        }

        let reloc_sec_count = self.sections.iter().filter(|s| !s.relocs.is_empty()).count();
        let symtab_index = (self.sections.len() + 1 + reloc_sec_count) as u32;

        for (i, s) in self.sections.iter().enumerate() {
            if s.relocs.is_empty() {
                continue;
            }
            let (entry_size, sh_type, prefix) = if s.is_rel {
                (REL_SIZE, elf::SHT_REL.0, ".rel")
            } else {
                (RELA_SIZE, elf::SHT_RELA.0, ".rela")
            };
            let mut blob = vec![0u8; entry_size * s.relocs.len()];
            for (k, r) in s.relocs.iter().enumerate() {
                let sym_idx = match r.symbol {
                    Some(si) if si < self.symbols.len() => new_index[si],
                    Some(si) => {
                        return Err(CodegenError::link(format!(
                            "{}: relocation against symbol {si} of {}",
                            s.name,
                            self.symbols.len()
                        )));
                    }
                    None => 0,
                };
                if s.is_rel && r.addend != 0 {
                    return Err(CodegenError::link(format!(
                        "{}: SHT_REL relocation cannot carry non-zero addend {}",
                        s.name, r.addend
                    )));
                }
                let base = k * entry_size;
                blob[base..base + 8].copy_from_slice(&r.offset.to_le_bytes());
                let r_info = ((sym_idx as u64) << 32) | (r.r_type as u64);
                blob[base + 8..base + 16].copy_from_slice(&r_info.to_le_bytes());
                if !s.is_rel {
                    blob[base + 16..base + 24].copy_from_slice(&(r.addend as u64).to_le_bytes());
                }
            }
            secs.push(OutSect {
                name: shstr.add(&format!("{prefix}{}", s.name)),
                sh_type,
                flags: elf::SHF_INFO_LINK.0,
                size: blob.len() as u64,
                align: 8,
                entsize: entry_size as u64,
                link: symtab_index,
                info: (i + 1) as u32,
                data: blob,
                off: 0,
            });
        }

        let mut symtab = vec![0u8; SYM_SIZE * (order.len() + 1)];
        for (pos, &old_idx) in order.iter().enumerate() {
            let s = &self.symbols[old_idx];
            let bind = if s.weak {
                elf::STB_WEAK.0
            } else if s.global {
                elf::STB_GLOBAL.0
            } else {
                elf::STB_LOCAL.0
            };
            let shndx = match s.section {
                SymSection::Undef => elf::SHN_UNDEF.0,
                SymSection::Abs => elf::SHN_ABS.0,
                SymSection::Section(si) if si < self.sections.len() => (si + 1) as u16,
                SymSection::Section(si) => {
                    return Err(CodegenError::link(format!(
                        "symbol {:?} in section {si} of {}",
                        s.name,
                        self.sections.len()
                    )));
                }
            };
            let name_off = strtab.add(&s.name);
            put_sym(
                &mut symtab[(pos + 1) * SYM_SIZE..(pos + 2) * SYM_SIZE],
                name_off,
                (bind << 4) | (s.sym_type & 0x0f),
                0,
                shndx,
                s.value,
                s.size,
            );
        }

        let strtab_index = (secs.len() + 1) as u32;
        secs.push(OutSect {
            name: shstr.add(".symtab"),
            sh_type: elf::SHT_SYMTAB.0,
            flags: 0,
            size: symtab.len() as u64,
            align: 8,
            entsize: SYM_SIZE as u64,
            link: strtab_index,
            info: locals_count as u32,
            data: symtab,
            off: 0,
        });
        let str_data = strtab.into_bytes();
        secs.push(OutSect {
            name: shstr.add(".strtab"),
            sh_type: elf::SHT_STRTAB.0,
            flags: 0,
            size: str_data.len() as u64,
            align: 1,
            entsize: 0,
            link: 0,
            info: 0,
            data: str_data,
            off: 0,
        });
        let shstr_index = secs.len();
        let shstr_name = shstr.add(".shstrtab");
        let shstr_data = shstr.into_bytes();
        secs.push(OutSect {
            name: shstr_name,
            sh_type: elf::SHT_STRTAB.0,
            flags: 0,
            size: shstr_data.len() as u64,
            align: 1,
            entsize: 0,
            link: 0,
            info: 0,
            data: shstr_data,
            off: 0,
        });

        let mut off = EHDR_SIZE as u64;
        for s in secs.iter_mut().skip(1) {
            off = align_up(off, s.align);
            s.off = off;
            if s.sh_type != elf::SHT_NOBITS.0 {
                off += s.size;
            }
        }
        let shoff = align_up(off, 8);
        let total_len = shoff as usize + secs.len() * SHDR_SIZE;
        let mut out = vec![0u8; total_len];

        put_ehdr(
            &mut out[..EHDR_SIZE],
            self.osabi,
            elf::ET_REL.0,
            self.machine,
            0,
            0,
            shoff,
            self.flags,
            0,
            secs.len(),
            shstr_index,
        );
        for (i, s) in secs.iter().enumerate() {
            if i > 0 && s.sh_type != elf::SHT_NOBITS.0 && !s.data.is_empty() {
                let start = s.off as usize;
                out[start..start + s.data.len()].copy_from_slice(&s.data);
            }
            let hdr_off = shoff as usize + i * SHDR_SIZE;
            put_shdr(
                &mut out[hdr_off..hdr_off + SHDR_SIZE],
                s.name,
                s.sh_type,
                s.flags,
                0,
                s.off,
                s.size,
                s.link,
                s.info,
                s.align,
                s.entsize,
            );
        }
        Ok(out)
    }

    /// Parses an ELF64 little-endian relocatable object (`ET_REL`).
    pub fn read_elf(name: &str, data: &[u8]) -> Result<Self, CodegenError> {
        if data.len() < EHDR_SIZE {
            return Err(CodegenError::link(format!("{name}: truncated ELF header")));
        }
        if &data[0..4] != b"\x7fELF" {
            return Err(CodegenError::link(format!("{name}: not an ELF file")));
        }
        if data[4] != elf::ELFCLASS64.0 || data[5] != elf::ELFDATA2LSB.0 {
            return Err(CodegenError::link(format!(
                "{name}: not a little-endian ELF64 file"
            )));
        }
        let osabi = data[7];
        let e_type = read_u16(data, 16);
        if e_type != elf::ET_REL.0 {
            return Err(CodegenError::link(format!(
                "{name}: not a relocatable object (e_type={e_type})"
            )));
        }
        let machine = read_u16(data, 18);
        let shoff = read_u64(data, 40) as usize;
        let flags = read_u32(data, 48);
        let shentsize = read_u16(data, 58) as usize;
        let mut shnum = read_u16(data, 60) as usize;
        let mut shstrndx = read_u16(data, 62) as usize;

        if shentsize < SHDR_SIZE {
            return Err(CodegenError::link(format!(
                "{name}: invalid section header entry size {shentsize}"
            )));
        }
        // Handle extended section numbering (SHN_XINDEX / shnum == 0).
        if shnum == 0 && shoff > 0 && shoff + SHDR_SIZE <= data.len() {
            shnum = read_u64(data, shoff + 32) as usize;
        }
        if shstrndx == elf::SHN_XINDEX.0 as usize && shoff > 0 && shoff + SHDR_SIZE <= data.len() {
            shstrndx = read_u32(data, shoff + 40) as usize;
        }

        let sh_end = shoff
            .checked_add(shnum.saturating_mul(shentsize))
            .ok_or_else(|| CodegenError::link(format!("{name}: section table overflow")))?;
        if sh_end > data.len() || shstrndx >= shnum {
            return Err(CodegenError::link(format!(
                "{name}: section header table out of bounds"
            )));
        }

        #[derive(Clone)]
        struct RawSec {
            name_off: u32,
            sh_type: u32,
            flags: u64,
            off: usize,
            size: usize,
            link: u32,
            info: u32,
            align: u64,
            entsize: u64,
        }

        let mut raw_secs = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let b = shoff + i * shentsize;
            raw_secs.push(RawSec {
                name_off: read_u32(data, b),
                sh_type: read_u32(data, b + 4),
                flags: read_u64(data, b + 8),
                off: read_u64(data, b + 24) as usize,
                size: read_u64(data, b + 32) as usize,
                link: read_u32(data, b + 40),
                info: read_u32(data, b + 44),
                align: read_u64(data, b + 48),
                entsize: read_u64(data, b + 56),
            });
        }

        let sec_slice = |rs: &RawSec| -> Result<&[u8], CodegenError> {
            if rs.sh_type == elf::SHT_NOBITS.0 {
                return Ok(&[]);
            }
            let end = rs
                .off
                .checked_add(rs.size)
                .ok_or_else(|| CodegenError::link(format!("{name}: section offset overflow")))?;
            if end > data.len() {
                return Err(CodegenError::link(format!(
                    "{name}: section data exceeds file size"
                )));
            }
            Ok(&data[rs.off..end])
        };

        let shstr_bytes = sec_slice(&raw_secs[shstrndx])?;
        let sec_names: Vec<String> = raw_secs
            .iter()
            .map(|rs| read_cstr(shstr_bytes, rs.name_off as usize).to_owned())
            .collect();

        let mut obj = Self::new(name, machine, osabi, flags);
        let mut sec_map: Vec<Option<usize>> = vec![None; shnum];
        let mut group_indices = Vec::new();
        let mut symtab_sec: Option<usize> = None;
        let mut symtab_shndx_sec: Option<usize> = None;

        for (i, rs) in raw_secs.iter().enumerate() {
            match elf::SectionType(rs.sh_type) {
                elf::SHT_NULL | elf::SHT_STRTAB | elf::SHT_RELA => continue,
                elf::SHT_SYMTAB => {
                    symtab_sec = Some(i);
                    continue;
                }
                elf::SHT_SYMTAB_SHNDX => {
                    symtab_shndx_sec = Some(i);
                    continue;
                }
                elf::SHT_REL => {
                    return Err(CodegenError::link(format!(
                        "{name}: REL section {} (only RELA is supported for native linking)",
                        sec_names[i]
                    )));
                }
                elf::SHT_GROUP => {
                    group_indices.push(i);
                    continue;
                }
                elf::SectionType(t) if (0x6fff_4c00..=0x6fff_4cff).contains(&t) => {
                    // LLVM address-significance tables / CG profiles.
                    continue;
                }
                _ => {}
            }
            let sh_type = if rs.sh_type == SHT_X86_64_UNWIND {
                elf::SHT_PROGBITS.0
            } else {
                rs.sh_type
            };
            let sec_data = if rs.sh_type == elf::SHT_NOBITS.0 {
                Vec::new()
            } else {
                sec_slice(rs)?.to_vec()
            };
            let idx = obj.add_section(LinkSection {
                name: sec_names[i].clone(),
                sh_type,
                flags: rs.flags & !elf::SHF_GROUP.0,
                data: sec_data,
                size: if rs.sh_type == elf::SHT_NOBITS.0 {
                    rs.size as u64
                } else {
                    0
                },
                align: rs.align.max(1),
                entsize: rs.entsize,
                relocs: Vec::new(),
                is_rel: false,
            });
            sec_map[i] = Some(idx);
        }

        // Parse symbol table (skipping symbol 0).
        struct RawSym {
            name: String,
            info: u8,
            shndx: u32,
            value: u64,
            size: u64,
        }
        let mut raw_syms: Vec<RawSym> = Vec::new();
        if let Some(st_idx) = symtab_sec {
            let st = &raw_secs[st_idx];
            let st_bytes = sec_slice(st)?;
            let str_idx = st.link as usize;
            if str_idx >= shnum {
                return Err(CodegenError::link(format!("{name}: bad .symtab sh_link")));
            }
            let str_bytes = sec_slice(&raw_secs[str_idx])?;
            let shndx_bytes = match symtab_shndx_sec {
                Some(idx) => Some(sec_slice(&raw_secs[idx])?),
                None => None,
            };
            let entsize = if st.entsize == 0 {
                SYM_SIZE
            } else {
                st.entsize as usize
            };
            let count = st_bytes.len() / entsize;
            for k in 1..count {
                let b = k * entsize;
                let st_name = read_u32(st_bytes, b) as usize;
                let info = st_bytes[b + 4];
                let shndx16 = read_u16(st_bytes, b + 6);
                let shndx = if shndx16 == elf::SHN_XINDEX.0 {
                    if let Some(sb) = shndx_bytes
                        && k * 4 + 4 <= sb.len()
                    {
                        read_u32(sb, k * 4)
                    } else {
                        shndx16 as u32
                    }
                } else {
                    shndx16 as u32
                };
                raw_syms.push(RawSym {
                    name: read_cstr(str_bytes, st_name).to_owned(),
                    info,
                    shndx,
                    value: read_u64(st_bytes, b + 8),
                    size: read_u64(st_bytes, b + 16),
                });
            }
        }

        // COMDAT groups.
        for gi in group_indices {
            let g = &raw_secs[gi];
            let blob = sec_slice(g)?;
            if blob.len() < 4 || g.info == 0 || (g.info as usize) > raw_syms.len() {
                return Err(CodegenError::link(format!(
                    "{name}: malformed section group {}",
                    sec_names[gi]
                )));
            }
            if (read_u32(blob, 0) & elf::GRP_COMDAT.0) == 0 {
                continue;
            }
            let signature = raw_syms[(g.info - 1) as usize].name.clone();
            let mut k = 4;
            while k + 4 <= blob.len() {
                let member = read_u32(blob, k) as usize;
                if let Some(Some(kept_idx)) = sec_map.get(member) {
                    obj.groups.insert(*kept_idx, signature.clone());
                }
                k += 4;
            }
        }

        // Build LinkSymbols (1-to-1 with raw_syms, index = ELF sym index - 1).
        for rs in &raw_syms {
            let bind = rs.info >> 4;
            let sym_type = rs.info & 0x0f;
            let global = bind != elf::STB_LOCAL.0;
            let mut weak = bind == elf::STB_WEAK.0;
            let mut value = rs.value;

            let section = match rs.shndx {
                x if x == elf::SHN_UNDEF.0 as u32 => SymSection::Undef,
                x if x == elf::SHN_ABS.0 as u32 => SymSection::Abs,
                x if x == elf::SHN_COMMON.0 as u32 => {
                    let common_sec = obj.add_section(LinkSection {
                        name: format!(".bss.common.{}", rs.name),
                        sh_type: elf::SHT_NOBITS.0,
                        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
                        data: Vec::new(),
                        size: rs.size,
                        align: rs.value.max(1),
                        entsize: 0,
                        relocs: Vec::new(),
                        is_rel: false,
                    });
                    value = 0;
                    weak = true;
                    SymSection::Section(common_sec)
                }
                x if (x as usize) < sec_map.len() => {
                    if let Some(kept) = sec_map[x as usize] {
                        SymSection::Section(kept)
                    } else if sym_type == elf::STT_SECTION.0 || !global {
                        // Local/section symbol pointing at a dropped section.
                        SymSection::Abs
                    } else {
                        return Err(CodegenError::link(format!(
                            "{name}: symbol {:?} in unsupported section {x}",
                            rs.name
                        )));
                    }
                }
                x => {
                    return Err(CodegenError::link(format!(
                        "{name}: symbol {:?} in out-of-range section {x}",
                        rs.name
                    )));
                }
            };

            obj.add_symbol(LinkSymbol {
                name: rs.name.clone(),
                section,
                value,
                size: rs.size,
                global,
                weak,
                sym_type,
            });
        }

        // Parse SHT_RELA sections.
        for (i, rs) in raw_secs.iter().enumerate() {
            if rs.sh_type != elf::SHT_RELA.0 {
                continue;
            }
            let target_raw = rs.info as usize;
            let Some(&Some(target_idx)) = sec_map.get(target_raw) else {
                if target_raw < raw_secs.len()
                    && (0x6fff_4c00..=0x6fff_4cff).contains(&raw_secs[target_raw].sh_type)
                {
                    continue;
                }
                return Err(CodegenError::link(format!(
                    "{name}: {} applies to no kept section",
                    sec_names[i]
                )));
            };
            let blob = sec_slice(rs)?;
            let mut k = 0;
            while k + RELA_SIZE <= blob.len() {
                let r_offset = read_u64(blob, k);
                let r_info = read_u64(blob, k + 8);
                let r_addend = read_u64(blob, k + 16) as i64;
                let r_sym = (r_info >> 32) as usize;
                let r_type = r_info as u32;
                k += RELA_SIZE;

                if r_sym == 0 {
                    if r_type == 0 {
                        continue; // R_*_NONE
                    }
                    if reloc_without_symbol(machine, r_type) {
                        obj.sections[target_idx].relocs.push(LinkReloc {
                            offset: r_offset,
                            r_type,
                            symbol: None,
                            addend: r_addend,
                        });
                        continue;
                    }
                    return Err(CodegenError::link(format!(
                        "{name}: {}: relocation type {r_type} against null symbol",
                        sec_names[i]
                    )));
                }
                let sym_idx = r_sym - 1;
                if sym_idx >= obj.symbols.len() {
                    return Err(CodegenError::link(format!(
                        "{name}: {}: relocation against symbol {r_sym} out of range",
                        sec_names[i]
                    )));
                }
                obj.sections[target_idx].relocs.push(LinkReloc {
                    offset: r_offset,
                    r_type,
                    symbol: Some(sym_idx),
                    addend: r_addend,
                });
            }
        }

        Ok(obj)
    }
}

fn reloc_without_symbol(machine: u16, r_type: u32) -> bool {
    machine == EM_RISCV && (r_type == elf::R_RISCV_RELAX.0 || r_type == elf::R_RISCV_ALIGN.0)
}

/// Options controlling one static link invocation.
#[derive(Debug, Clone, Default)]
pub struct LinkOptions {
    /// Entry point symbol name (e.g. `"_start"` or `"__hi_crt_start"`).
    pub entry: String,
    /// Freestanding `ET_EXEC` mode at fixed `base` (headers not loaded).
    pub exec: bool,
    /// Load base address for freestanding `ET_EXEC` images.
    pub base: u64,
    /// ELF `e_ident[EI_OSABI]`.
    pub osabi: u8,
    /// GNU build-id bytes (typically `Hash::bytes(raw_manifest)`). Empty hashes final image.
    pub build_id: Vec<u8>,
    /// Static `.a` archives resolved to fixpoint.
    pub archives: Vec<Archive>,
}

const fn hosted_base(machine: u16) -> u64 {
    if machine == EM_RISCV {
        0x10000
    } else {
        0x40_0000
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegKind {
    R = 0,
    RX = 1,
    RW = 2,
    None = 3,
}

#[derive(Debug, Clone, Copy)]
struct Part {
    obj: usize,
    sec: usize,
    off: u64,
    /// Active byte length copied into the output section (strips trailing `.eh_frame` zero terminator).
    len: usize,
}

struct OutSection {
    name: String,
    sh_type: u32,
    flags: u64,
    align: u64,
    entsize: u64,
    parts: Vec<Part>,
    data: Vec<u8>,
    size: u64,
    addr: u64,
    off: u64,
    index: usize,
    link: u32,
    info: u32,
}

impl OutSection {
    #[inline]
    fn is_alloc(&self) -> bool {
        (self.flags & elf::SHF_ALLOC.0) != 0
    }

    #[inline]
    fn segment_kind(&self) -> SegKind {
        if !self.is_alloc() {
            SegKind::None
        } else if (self.flags & elf::SHF_EXECINSTR.0) != 0 {
            SegKind::RX
        } else if (self.flags & elf::SHF_WRITE.0) != 0 {
            SegKind::RW
        } else {
            SegKind::R
        }
    }
}

fn output_section_name(name: &str) -> String {
    let prefixed = |base: &str| {
        name == base || (name.starts_with(base) && name.as_bytes().get(base.len()) == Some(&b'.'))
    };
    if name == ".text.vectors" {
        return name.to_owned();
    }
    if prefixed(".text") {
        return ".text".to_owned();
    }
    if prefixed(".rodata") || prefixed(".srodata") {
        return ".rodata".to_owned();
    }
    if prefixed(".data.rel.ro") {
        return ".data.rel.ro".to_owned();
    }
    if prefixed(".data") || prefixed(".sdata") {
        return ".data".to_owned();
    }
    if prefixed(".bss") || prefixed(".sbss") {
        return ".bss".to_owned();
    }
    if prefixed(".tdata") {
        return ".tdata".to_owned();
    }
    if prefixed(".tbss") {
        return ".tbss".to_owned();
    }
    if prefixed(".init_array") {
        return ".init_array".to_owned();
    }
    if prefixed(".fini_array") {
        return ".fini_array".to_owned();
    }
    if prefixed(".preinit_array") {
        return ".preinit_array".to_owned();
    }
    name.to_owned()
}

fn is_relro_section(name: &str) -> bool {
    matches!(
        name,
        ".preinit_array" | ".init_array" | ".fini_array" | ".data.rel.ro" | ".got"
    )
}

fn init_priority(name: &str) -> i32 {
    if let Some(dot) = name.rfind('.')
        && dot > 0
        && let Ok(n) = name[dot + 1..].parse::<i32>()
    {
        return n;
    }
    1 << 16
}

#[derive(Debug, Clone, Copy)]
struct ResolvedSym {
    obj: usize,
    sym: usize,
    weak: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RelocKey {
    obj: usize,
    sec: usize,
    idx: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GotKind {
    Addr,
    TpOff,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DefTarget {
    Defined { obj: usize, sym: usize },
    Special { name: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GotKey {
    target: DefTarget,
    kind: GotKind,
}

#[derive(Debug, Clone, Copy, Default)]
struct TlsImage {
    start: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
    present: bool,
}

struct Linker {
    opt: LinkOptions,
    objs: Vec<LinkObject>,
    machine: u16,
    flags: u32,
    sections: Vec<OutSection>,
    by_name: HashMap<String, usize>,
    /// Per object: input section index -> output section index.
    place: Vec<Vec<Option<usize>>>,
    /// Per object: input section index -> byte offset inside its output section.
    part_off: Vec<Vec<u64>>,
    /// Per object: discarded COMDAT input sections.
    discarded: Vec<Vec<bool>>,
    globals: HashMap<String, ResolvedSym>,
    reserved: BTreeMap<String, u64>,
    page_size: u64,
    fixed: bool,
    base: u64,
    got_sec: Option<usize>,
    got_index: HashMap<GotKey, usize>,
    got_keys: Vec<GotKey>,
    slot_of: HashMap<RelocKey, usize>,
    relaxed: HashMap<RelocKey, bool>,
    tls: TlsImage,
}

/// Links `objs` (and needed archive members from `opt.archives`) into a
/// deterministic static ELF64 executable (static PIE `ET_DYN` on Linux or
/// fixed-base `ET_EXEC` for freestanding / absolute relocations).
pub fn link_objects(objs: Vec<LinkObject>, opt: LinkOptions) -> Result<Vec<u8>, CodegenError> {
    if objs.is_empty() {
        return Err(CodegenError::link("no input objects"));
    }
    let objs = select_members(objs, &opt.archives);
    let machine = objs[0].machine;
    let flags = objs[0].flags;
    let page_size = if machine == EM_AARCH64 && !opt.exec {
        0x10000
    } else {
        0x1000
    };
    for o in &objs {
        if o.machine != machine {
            return Err(CodegenError::link(format!(
                "{} is for machine {}, {} for {}",
                o.name, o.machine, objs[0].name, machine
            )));
        }
    }

    let mut l = Linker {
        opt,
        objs,
        machine,
        flags,
        sections: Vec::new(),
        by_name: HashMap::new(),
        place: Vec::new(),
        part_off: Vec::new(),
        discarded: Vec::new(),
        globals: HashMap::new(),
        reserved: BTreeMap::new(),
        page_size,
        fixed: false,
        base: 0,
        got_sec: None,
        got_index: HashMap::new(),
        got_keys: Vec::new(),
        slot_of: HashMap::new(),
        relaxed: HashMap::new(),
        tls: TlsImage::default(),
    };

    l.collect()?;
    l.resolve()?;
    l.plan()?;
    if l.opt.exec {
        l.base = l.opt.base;
    } else if l.fixed {
        l.base = hosted_base(l.machine);
    }
    l.emit()
}

impl Linker {
    fn collect(&mut self) -> Result<(), CodegenError> {
        let num_objs = self.objs.len();
        self.place = self
            .objs
            .iter()
            .map(|o| vec![None; o.sections.len()])
            .collect();
        self.part_off = self
            .objs
            .iter()
            .map(|o| vec![0u64; o.sections.len()])
            .collect();
        self.discarded = self
            .objs
            .iter()
            .map(|o| vec![false; o.sections.len()])
            .collect();

        let mut kept_comdat: HashMap<String, usize> = HashMap::new();
        struct Pending {
            obj: usize,
            sec: usize,
            prio: i32,
            active_len: usize,
        }
        let mut inputs: Vec<Vec<Pending>> = Vec::new();

        for oi in 0..num_objs {
            // Deterministic COMDAT dedup (groups is a BTreeMap).
            for (&si, sig) in &self.objs[oi].groups {
                if let Some(&owner) = kept_comdat.get(sig) {
                    if owner != oi {
                        self.discarded[oi][si] = true;
                    }
                } else {
                    kept_comdat.insert(sig.clone(), oi);
                }
            }

            let num_secs = self.objs[oi].sections.len();
            for si in 0..num_secs {
                if self.discarded[oi][si] {
                    continue;
                }
                let s = &self.objs[oi].sections[si];
                if matches!(
                    s.name.as_str(),
                    ".note.gnu.build-id" | ".comment" | ".note.GNU-stack"
                ) {
                    continue;
                }
                if s.sh_type == elf::SHT_NOTE.0 && s.name == ".note.gnu.property" {
                    continue;
                }
                if (s.name.starts_with(".ctors") || s.name.starts_with(".dtors"))
                    && s.byte_size() != 0
                {
                    return Err(CodegenError::link(format!(
                        "{}: {} holds legacy constructors; compile for .init_array",
                        self.objs[oi].name, s.name
                    )));
                }

                let out_name = output_section_name(&s.name);
                let active_len = if out_name == ".eh_frame" {
                    eh_frame_active_len(&s.data)?
                } else {
                    s.data.len()
                };
                let mut flags = s.flags & !elf::SHF_INFO_LINK.0;
                let out_idx = if let Some(&idx) = self.by_name.get(&out_name) {
                    let out = &mut self.sections[idx];
                    let merge_mask = elf::SHF_MERGE.0 | elf::SHF_STRINGS.0;
                    if (out.flags & merge_mask) != (flags & merge_mask) || out.entsize != s.entsize
                    {
                        out.flags &= !merge_mask;
                        out.entsize = 0;
                        flags &= !merge_mask;
                    }
                    if out.sh_type == elf::SHT_NOBITS.0 && s.sh_type != elf::SHT_NOBITS.0 {
                        out.sh_type = s.sh_type;
                    }
                    out.flags |= flags;
                    out.align = out.align.max(s.align);
                    idx
                } else {
                    let idx = self.sections.len();
                    self.sections.push(OutSection {
                        name: out_name.clone(),
                        sh_type: s.sh_type,
                        flags,
                        align: s.align.max(1),
                        entsize: s.entsize,
                        parts: Vec::new(),
                        data: Vec::new(),
                        size: 0,
                        addr: 0,
                        off: 0,
                        index: 0,
                        link: 0,
                        info: 0,
                    });
                    self.by_name.insert(out_name, idx);
                    inputs.push(Vec::new());
                    idx
                };
                inputs[out_idx].push(Pending {
                    obj: oi,
                    sec: si,
                    prio: init_priority(&s.name),
                    active_len,
                });
            }
        }

        for (out_idx, mut parts) in inputs.into_iter().enumerate() {
            let is_array = matches!(
                self.sections[out_idx].name.as_str(),
                ".init_array" | ".fini_array" | ".preinit_array"
            );
            if is_array {
                parts.sort_by_key(|p| p.prio);
            }
            for p in parts {
                let s = &self.objs[p.obj].sections[p.sec];
                let out = &mut self.sections[out_idx];
                out.size = align_up(out.size, s.align);
                let part_off = out.size;
                out.parts.push(Part {
                    obj: p.obj,
                    sec: p.sec,
                    off: part_off,
                    len: p.active_len,
                });
                self.place[p.obj][p.sec] = Some(out_idx);
                self.part_off[p.obj][p.sec] = part_off;
                let contrib = if s.sh_type == elf::SHT_NOBITS.0 {
                    s.size
                } else {
                    p.active_len as u64
                };
                out.size += contrib;
            }
        }

        Ok(())
    }

    #[inline]
    fn is_live(&self, oi: usize, sym: &LinkSymbol) -> bool {
        match sym.section {
            SymSection::Undef => false,
            SymSection::Abs => true,
            SymSection::Section(si) => !self.discarded[oi][si],
        }
    }

    fn resolve(&mut self) -> Result<(), CodegenError> {
        for (oi, o) in self.objs.iter().enumerate() {
            for (si, s) in o.symbols.iter().enumerate() {
                if !s.global || s.name.is_empty() || !self.is_live(oi, s) {
                    continue;
                }
                match self.globals.get(&s.name).copied() {
                    None => {
                        self.globals.insert(
                            s.name.clone(),
                            ResolvedSym {
                                obj: oi,
                                sym: si,
                                weak: s.weak,
                            },
                        );
                    }
                    Some(prev) if prev.weak && !s.weak => {
                        self.globals.insert(
                            s.name.clone(),
                            ResolvedSym {
                                obj: oi,
                                sym: si,
                                weak: false,
                            },
                        );
                    }
                    Some(prev) if !prev.weak && !s.weak => {
                        return Err(CodegenError::DuplicateSymbol {
                            symbol: s.name.clone(),
                            first: self.objs[prev.obj].name.clone(),
                            second: o.name.clone(),
                        });
                    }
                    Some(_) => {}
                }
            }
        }

        let mut missing = BTreeSet::new();
        for (oi, o) in self.objs.iter().enumerate() {
            for s in &o.symbols {
                if self.is_live(oi, s) || s.name.is_empty() {
                    continue;
                }
                if self.globals.contains_key(&s.name) {
                    continue;
                }
                if is_reserved_symbol(&s.name) {
                    self.reserved.insert(s.name.clone(), 0);
                    continue;
                }
                if s.weak {
                    continue;
                }
                missing.insert(format!("{:?} (referenced by {})", s.name, o.name));
            }
        }
        if !missing.is_empty() {
            let list: Vec<String> = missing.into_iter().collect();
            return Err(CodegenError::UndefinedSymbols(list.join(", ")));
        }
        if !self.globals.contains_key(&self.opt.entry) {
            return Err(CodegenError::link(format!(
                "entry symbol {:?} is not defined",
                self.opt.entry
            )));
        }
        Ok(())
    }

    fn definition(&self, oi: usize, si: usize) -> DefTarget {
        let s = &self.objs[oi].symbols[si];
        if s.global
            && !s.name.is_empty()
            && let Some(r) = self.globals.get(&s.name)
        {
            return DefTarget::Defined {
                obj: r.obj,
                sym: r.sym,
            };
        }
        if self.is_live(oi, s) {
            return DefTarget::Defined { obj: oi, sym: si };
        }
        DefTarget::Special {
            name: s.name.clone(),
        }
    }

    fn is_absolute(&self, d: &DefTarget) -> bool {
        match d {
            DefTarget::Special { name } => !is_reserved_symbol(name),
            DefTarget::Defined { obj, sym } => {
                self.objs[*obj].symbols[*sym].section == SymSection::Abs
            }
        }
    }

    fn symbol_addr(&self, oi: usize, si: usize) -> Result<u64, CodegenError> {
        match self.definition(oi, si) {
            DefTarget::Special { name } => Ok(self.reserved.get(&name).copied().unwrap_or(0)),
            DefTarget::Defined { obj, sym } => {
                let s = &self.objs[obj].symbols[sym];
                match s.section {
                    SymSection::Abs => Ok(s.value),
                    SymSection::Undef => Ok(0),
                    SymSection::Section(sec) => {
                        let Some(out_idx) = self.place[obj][sec] else {
                            return Err(CodegenError::link(format!(
                                "{}: symbol {:?} is in a discarded section",
                                self.objs[obj].name, s.name
                            )));
                        };
                        Ok(self.sections[out_idx].addr + self.part_off[obj][sec] + s.value)
                    }
                }
            }
        }
    }

    fn plan(&mut self) -> Result<(), CodegenError> {
        let num_objs = self.objs.len();
        for oi in 0..num_objs {
            let num_secs = self.objs[oi].sections.len();
            for si in 0..num_secs {
                if self.place[oi][si].is_none() {
                    continue;
                }
                let alloc = (self.objs[oi].sections[si].flags & elf::SHF_ALLOC.0) != 0;
                let num_relocs = self.objs[oi].sections[si].relocs.len();
                for ri in 0..num_relocs {
                    let r = self.objs[oi].sections[si].relocs[ri];
                    let Some(sym_idx) = r.symbol else {
                        continue;
                    };
                    let key = RelocKey {
                        obj: oi,
                        sec: si,
                        idx: ri,
                    };
                    let def = self.definition(oi, sym_idx);
                    let sec_data = &self.objs[oi].sections[si].data;
                    match classify_reloc(self.machine, r.r_type) {
                        RelocClass::Got => {
                            if !self.is_absolute(&def)
                                && can_relax_got(self.machine, r.r_type, sec_data, r.offset)
                            {
                                self.relaxed.insert(key, true);
                            } else {
                                self.alloc_got_slot(key, def, GotKind::Addr);
                            }
                        }
                        RelocClass::GotTp => {
                            if can_relax_ie(self.machine, r.r_type, sec_data, r.offset) {
                                self.relaxed.insert(key, true);
                            } else {
                                self.alloc_got_slot(key, def, GotKind::TpOff);
                            }
                        }
                        RelocClass::Absolute => {
                            if alloc && !self.is_absolute(&def) {
                                self.fixed = true;
                            }
                        }
                        RelocClass::DynamicTls => {
                            return Err(CodegenError::link(format!(
                                "{}: {}: relocation type {} is a general- or local-dynamic TLS access, which requires a dynamic loader: compile with -ftls-model=initial-exec",
                                self.objs[oi].name, self.objs[oi].sections[si].name, r.r_type
                            )));
                        }
                        RelocClass::Plain => {}
                    }
                }
            }
        }
        for k in &self.got_keys {
            if k.kind == GotKind::Addr && !self.is_absolute(&k.target) {
                self.fixed = true;
            }
        }
        Ok(())
    }

    fn alloc_got_slot(&mut self, key: RelocKey, target: DefTarget, kind: GotKind) {
        let gk = GotKey { target, kind };
        let slot = if let Some(&existing) = self.got_index.get(&gk) {
            existing
        } else {
            let idx = self.got_keys.len();
            self.got_index.insert(gk.clone(), idx);
            self.got_keys.push(gk);
            idx
        };
        self.slot_of.insert(key, slot);
    }

    fn size_tls(&mut self) {
        let data_idx = self.by_name.get(".tdata").copied();
        let bss_idx = self.by_name.get(".tbss").copied();
        if data_idx.is_none() && bss_idx.is_none() {
            return;
        }
        let mut t = TlsImage {
            present: true,
            align: 1,
            ..TlsImage::default()
        };
        if let Some(di) = data_idx {
            t.filesz = self.sections[di].size;
            t.align = self.sections[di].align;
        }
        t.memsz = t.filesz;
        if let Some(bi) = bss_idx {
            let bss_align = self.sections[bi].align;
            let bss_size = self.sections[bi].size;
            t.align = t.align.max(bss_align);
            t.memsz = align_up(t.filesz, bss_align) + bss_size;
        }
        if let Some(di) = data_idx {
            self.sections[di].align = t.align;
        } else if let Some(bi) = bss_idx {
            self.sections[bi].align = t.align;
        }
        self.tls = t;
    }

    fn place_tls(&mut self) -> Result<(), CodegenError> {
        let data_idx = self.by_name.get(".tdata").copied();
        let bss_idx = self.by_name.get(".tbss").copied();
        match (data_idx, bss_idx) {
            (Some(di), _) => self.tls.start = self.sections[di].addr,
            (None, Some(bi)) => self.tls.start = self.sections[bi].addr,
            (None, None) => return Ok(()),
        }
        if let Some(bi) = bss_idx {
            let bss = &self.sections[bi];
            if bss.addr + bss.size != self.tls.start + self.tls.memsz {
                return Err(CodegenError::link(".tbss is not laid out after .tdata"));
            }
        }
        Ok(())
    }

    fn tls_bias(&self) -> i64 {
        let t = self.tls;
        match self.machine {
            EM_X86_64 => -(t.start as i64) - (align_up(t.memsz, t.align) as i64),
            EM_AARCH64 => (align_up(16, t.align) as i64) - (t.start as i64),
            _ => -(t.start as i64),
        }
    }

    fn tls_record_gap(&self) -> u64 {
        align_up(ARENA_RECORD_BYTES, self.tls.align.max(16))
    }

    fn tls_area_size(&self) -> u64 {
        let t = self.tls;
        match self.machine {
            EM_X86_64 => align_up(t.memsz, t.align.max(1)) + X86_TCB_BYTES,
            EM_AARCH64 => self.tls_record_gap() + align_up(16, t.align.max(1)) + t.memsz,
            _ => self.tls_record_gap() + t.memsz,
        }
    }

    fn gnu_property(&self) -> Option<Vec<u8>> {
        if self.machine != EM_X86_64 {
            return None;
        }
        const FEATURE_AND: u32 = 0xc000_0002;
        const ISA_NEEDED: u32 = 0xc000_8002;
        let mut and_val = u32::MAX;
        let mut or_val = 0u32;
        let mut any = false;
        for o in &self.objs {
            let Some(si) = o.section_index(".note.gnu.property") else {
                and_val = 0;
                continue;
            };
            any = true;
            let props = parse_gnu_properties(&o.sections[si].data);
            if let Some(&v) = props.get(&FEATURE_AND) {
                and_val &= v;
            } else {
                and_val = 0;
            }
            if let Some(&v) = props.get(&ISA_NEEDED) {
                or_val |= v;
            }
        }
        if !any || (and_val == 0 && or_val == 0) {
            return None;
        }
        let mut desc = Vec::new();
        if and_val != 0 {
            desc.extend_from_slice(&FEATURE_AND.to_le_bytes());
            desc.extend_from_slice(&4u32.to_le_bytes());
            desc.extend_from_slice(&and_val.to_le_bytes());
            desc.extend_from_slice(&0u32.to_le_bytes());
        }
        if or_val != 0 {
            desc.extend_from_slice(&ISA_NEEDED.to_le_bytes());
            desc.extend_from_slice(&4u32.to_le_bytes());
            desc.extend_from_slice(&or_val.to_le_bytes());
            desc.extend_from_slice(&0u32.to_le_bytes());
        }
        let mut note = Vec::with_capacity(16 + desc.len());
        note.extend_from_slice(&4u32.to_le_bytes());
        note.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        note.extend_from_slice(&5u32.to_le_bytes()); // NT_GNU_PROPERTY_TYPE_0
        note.extend_from_slice(b"GNU\0");
        note.extend_from_slice(&desc);
        Some(note)
    }

    fn emit(&mut self) -> Result<Vec<u8>, CodegenError> {
        // Synthesized sections.
        if let Some(prop) = self.gnu_property() {
            let len = prop.len() as u64;
            let idx = self.sections.len();
            self.sections.push(OutSection {
                name: ".note.gnu.property".to_owned(),
                sh_type: elf::SHT_NOTE.0,
                flags: elf::SHF_ALLOC.0,
                align: 8,
                entsize: 0,
                parts: Vec::new(),
                data: prop,
                size: len,
                addr: 0,
                off: 0,
                index: 0,
                link: 0,
                info: 0,
            });
            self.by_name.insert(".note.gnu.property".to_owned(), idx);
        }

        if let Some(&frame_idx) = self.by_name.get(".eh_frame") {
            self.sections[frame_idx].size += 4; // single zero terminator at end
            if self.sections[frame_idx].is_alloc() {
                let mut fde_count = 0usize;
                for p in &self.sections[frame_idx].parts {
                    fde_count += count_fdes_in_slice(&self.objs[p.obj].sections[p.sec].data)?;
                }
                let idx = self.sections.len();
                self.sections.push(OutSection {
                    name: ".eh_frame_hdr".to_owned(),
                    sh_type: elf::SHT_PROGBITS.0,
                    flags: elf::SHF_ALLOC.0,
                    align: 4,
                    entsize: 0,
                    parts: Vec::new(),
                    data: Vec::new(),
                    size: 12 + 8 * (fde_count as u64),
                    addr: 0,
                    off: 0,
                    index: 0,
                    link: 0,
                    info: 0,
                });
                self.by_name.insert(".eh_frame_hdr".to_owned(), idx);
            }
        }

        if !self.got_keys.is_empty() {
            let idx = self.sections.len();
            self.sections.push(OutSection {
                name: ".got".to_owned(),
                sh_type: elf::SHT_PROGBITS.0,
                flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
                align: 8,
                entsize: 0,
                parts: Vec::new(),
                data: Vec::new(),
                size: 8 * (self.got_keys.len() as u64),
                addr: 0,
                off: 0,
                index: 0,
                link: 0,
                info: 0,
            });
            self.by_name.insert(".got".to_owned(), idx);
            self.got_sec = Some(idx);
        }

        self.size_tls();

        let want_tls_area = [
            "__hi_tls_block",
            "__hi_tls_tp",
            "__hi_tls_area",
            "__hi_tls_area_end",
        ]
        .iter()
        .any(|&n| self.reserved.contains_key(n));
        if want_tls_area {
            let idx = self.sections.len();
            self.sections.push(OutSection {
                name: ".bss.hi_tls".to_owned(),
                sh_type: elf::SHT_NOBITS.0,
                flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
                align: self.tls.align.max(16),
                entsize: 0,
                parts: Vec::new(),
                data: Vec::new(),
                size: self.tls_area_size(),
                addr: 0,
                off: 0,
                index: 0,
                link: 0,
                info: 0,
            });
            self.by_name.insert(".bss.hi_tls".to_owned(), idx);
        }

        let id_size = if self.opt.build_id.is_empty() {
            32u64
        } else {
            self.opt.build_id.len() as u64
        };
        let build_id_size = 16 + align_up(id_size, 4);
        let build_id_orig = self.sections.len();
        self.sections.push(OutSection {
            name: ".note.gnu.build-id".to_owned(),
            sh_type: elf::SHT_NOTE.0,
            flags: 0,
            align: 4,
            entsize: 0,
            parts: Vec::new(),
            data: Vec::new(),
            size: build_id_size,
            addr: 0,
            off: 0,
            index: 0,
            link: 0,
            info: 0,
        });
        self.by_name
            .insert(".note.gnu.build-id".to_owned(), build_id_orig);

        let comment_bytes = b"HILANG link\0".to_vec();
        let comment_len = comment_bytes.len() as u64;
        let comment_orig = self.sections.len();
        self.sections.push(OutSection {
            name: ".comment".to_owned(),
            sh_type: elf::SHT_PROGBITS.0,
            flags: elf::SHF_MERGE.0 | elf::SHF_STRINGS.0,
            align: 1,
            entsize: 1,
            parts: Vec::new(),
            data: comment_bytes,
            size: comment_len,
            addr: 0,
            off: 0,
            index: 0,
            link: 0,
            info: 0,
        });
        self.by_name.insert(".comment".to_owned(), comment_orig);

        // Sort sections deterministically by segment class + within-segment rank,
        // updating `place`, `by_name`, and `got_sec`.
        let is_exec = self.opt.exec;
        let rank = |s: &OutSection| -> usize {
            let seg = match (is_exec, s.segment_kind()) {
                (false, SegKind::R) => 0,
                (false, SegKind::RX) => 1,
                (false, SegKind::RW) => 2,
                (false, SegKind::None) => 3,
                (true, SegKind::RX) => 0,
                (true, SegKind::R) => 1,
                (true, SegKind::RW) => 2,
                (true, SegKind::None) => 3,
            };
            let within = if s.sh_type == elf::SHT_NOBITS.0 && s.name != ".tbss" {
                9
            } else {
                match s.name.as_str() {
                    ".note.gnu.property"
                    | ".text"
                    | ".preinit_array"
                    | ".note.gnu.build-id" => 0,
                    ".text.vectors"
                    | ".rodata"
                    | ".init_array"
                    | ".note.hilang.manifest" => 1,
                    ".eh_frame_hdr" | ".fini_array" | ".comment" => 2,
                    ".eh_frame" | ".data.rel.ro" => 3,
                    ".got" => 4,
                    ".data" => 5,
                    ".tdata" => 7,
                    ".tbss" => 8,
                    _ => 6,
                }
            };
            seg * 16 + within
        };

        let mut perm: Vec<usize> = (0..self.sections.len()).collect();
        perm.sort_by_key(|&i| rank(&self.sections[i]));
        let mut old_to_new = vec![0usize; self.sections.len()];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }
        let mut old_sections: Vec<Option<OutSection>> =
            self.sections.drain(..).map(Some).collect();
        for &old_idx in &perm {
            self.sections.push(old_sections[old_idx].take().unwrap());
        }
        self.by_name.clear();
        for (i, s) in self.sections.iter().enumerate() {
            self.by_name.insert(s.name.clone(), i);
        }
        for obj_places in &mut self.place {
            for slot in obj_places.iter_mut() {
                if let Some(old_i) = *slot {
                    *slot = Some(old_to_new[old_i]);
                }
            }
        }
        if let Some(old_got) = self.got_sec {
            self.got_sec = Some(old_to_new[old_got]);
        }

        // Count program headers.
        let mut present = [false; 3];
        for s in &self.sections {
            match s.segment_kind() {
                SegKind::R => present[0] = true,
                SegKind::RX => present[1] = true,
                SegKind::RW => present[2] = true,
                SegKind::None => {}
            }
        }
        if !self.opt.exec {
            present[0] = true; // ELF + program headers live in the initial R segment
        }
        let has_eh_hdr = self.by_name.contains_key(".eh_frame_hdr");
        let has_prop = self.by_name.contains_key(".note.gnu.property");
        let has_relro = !self.opt.exec
            && self
                .sections
                .iter()
                .any(|s| s.segment_kind() == SegKind::RW && is_relro_section(&s.name));

        let mut phnum = 1usize; // PT_GNU_STACK
        if !self.opt.exec {
            phnum += 1; // PT_PHDR
        }
        for p in present {
            if p {
                phnum += 1;
            }
        }
        if self.tls.present {
            phnum += 1;
        }
        if has_eh_hdr {
            phnum += 1;
        }
        if has_relro {
            phnum += 1; // PT_GNU_RELRO
        }
        if has_prop {
            phnum += 2; // PT_NOTE + PT_GNU_PROPERTY
        }

        let header_end = (EHDR_SIZE + phnum * PHDR_SIZE) as u64;

        // Lay out allocatable segments and sections.
        struct Seg {
            kind: SegKind,
            off: u64,
            addr: u64,
            filesz: u64,
            memsz: u64,
        }
        let mut segs: Vec<Seg> = Vec::new();
        let (mut off, mut addr) = if self.opt.exec {
            (align_up(header_end, self.page_size), self.base)
        } else {
            segs.push(Seg {
                kind: SegKind::R,
                off: 0,
                addr: self.base,
                filesz: header_end,
                memsz: header_end,
            });
            (header_end, self.base + header_end)
        };

        let mut in_relro = false;
        let mut relro_ended = false;
        let mut relro_bounds: Option<(u64, u64, u64, u64)> = None;

        for s in &mut self.sections {
            let kind = s.segment_kind();
            if kind == SegKind::None {
                continue;
            }
            if kind == SegKind::RW && in_relro && !relro_ended && !is_relro_section(&s.name) {
                let next_addr = align_up(addr, self.page_size);
                let pad = next_addr - addr;
                addr = next_addr;
                if s.sh_type != elf::SHT_NOBITS.0 {
                    off += pad;
                }
                relro_ended = true;
            }
            off = align_up(off, s.align);
            let need_new = segs.last().is_none_or(|cur| cur.kind != kind);
            if need_new {
                if !segs.is_empty() {
                    addr = align_up(addr, self.page_size) + (off % self.page_size);
                }
                segs.push(Seg {
                    kind,
                    off,
                    addr,
                    filesz: 0,
                    memsz: 0,
                });
            }
            addr = align_up(addr, s.align);
            s.off = off;
            s.addr = addr;
            addr += s.size;
            let cur = segs.last_mut().unwrap();
            if s.sh_type != elf::SHT_NOBITS.0 {
                off += s.size;
                cur.filesz = off - cur.off;
            }
            cur.memsz = addr - cur.addr;
            if has_relro && kind == SegKind::RW && is_relro_section(&s.name) {
                in_relro = true;
                relro_bounds = Some(match relro_bounds {
                    None => (s.off, s.addr, s.off + s.size, s.addr + s.size),
                    Some((ro, ra, _, _)) => (ro, ra, s.off + s.size, s.addr + s.size),
                });
            }
        }

        self.place_tls()?;

        // Compute linker-defined reserved symbol addresses.
        let seg0_addr = segs.first().map_or(self.base, |s| s.addr);
        let (mut data_start, mut data_end) = (addr, addr);
        if let Some(&di) = self.by_name.get(".data") {
            data_start = self.sections[di].addr;
            data_end = data_start + self.sections[di].size;
        }
        let (mut bss_start, mut bss_end) = (addr, addr);
        if let Some(&bi) = self.by_name.get(".bss") {
            bss_start = self.sections[bi].addr;
            bss_end = bss_start + self.sections[bi].size;
            if !self.by_name.contains_key(".data") {
                data_start = bss_start;
                data_end = bss_start;
            }
        }
        let sec_bounds = |name: &str| -> (u64, u64) {
            if let Some(&idx) = self.by_name.get(name) {
                let s = &self.sections[idx];
                (s.addr, s.addr + s.size)
            } else {
                (seg0_addr, seg0_addr)
            }
        };
        let tls_area_info = self
            .by_name
            .get(".bss.hi_tls")
            .map(|&i| (self.sections[i].addr, self.sections[i].size));
        let got_addr = self.got_sec.map(|i| self.sections[i].addr);
        let tls_record_gap = self.tls_record_gap();
        let tls_img = self.tls;
        let machine = self.machine;

        for (name, val) in &mut self.reserved {
            *val = match name.as_str() {
                "__executable_start" | "__ehdr_start" => seg0_addr,
                "_GLOBAL_OFFSET_TABLE_" => got_addr.unwrap_or(seg0_addr),
                "__data_load" | "__data_start" => data_start,
                "__data_end" => data_end,
                "__bss_start" => bss_start,
                "__bss_end" | "_end" => bss_end,
                "__preinit_array_start" => sec_bounds(".preinit_array").0,
                "__preinit_array_end" => sec_bounds(".preinit_array").1,
                "__init_array_start" => sec_bounds(".init_array").0,
                "__init_array_end" => sec_bounds(".init_array").1,
                "__fini_array_start" => sec_bounds(".fini_array").0,
                "__fini_array_end" => sec_bounds(".fini_array").1,
                "__hi_tls_image" => {
                    if tls_img.present {
                        tls_img.start
                    } else {
                        tls_area_info.map_or(0, |(a, _)| a)
                    }
                }
                "__hi_tls_image_end" => {
                    let start = if tls_img.present {
                        tls_img.start
                    } else {
                        tls_area_info.map_or(0, |(a, _)| a)
                    };
                    start + tls_img.filesz
                }
                "__hi_tls_area" => tls_area_info.map_or(0, |(a, _)| a),
                "__hi_tls_area_end" => tls_area_info.map_or(0, |(a, sz)| a + sz),
                "__hi_tls_block" | "__hi_tls_tp" => {
                    let area_addr = tls_area_info.map_or(0, |(a, _)| a);
                    let (block, tp) = match machine {
                        EM_X86_64 => (
                            area_addr,
                            area_addr + align_up(tls_img.memsz, tls_img.align.max(1)),
                        ),
                        EM_AARCH64 => {
                            let tp = area_addr + tls_record_gap;
                            let block = tp + align_up(16, tls_img.align.max(1));
                            (block, tp)
                        }
                        _ => {
                            let tp = area_addr + tls_record_gap;
                            (tp, tp)
                        }
                    };
                    if name == "__hi_tls_block" { block } else { tp }
                }
                _ => 0,
            };
        }

        // Populate GOT entries.
        if let Some(got_idx) = self.got_sec {
            let mut got_data = vec![0u8; self.sections[got_idx].size as usize];
            let tp_bias = self.tls_bias();
            for (i, k) in self.got_keys.iter().enumerate() {
                let mut v = match &k.target {
                    DefTarget::Special { name } => self.reserved.get(name).copied().unwrap_or(0),
                    DefTarget::Defined { obj, sym } => self.symbol_addr(*obj, *sym)?,
                };
                if k.kind == GotKind::TpOff {
                    v = (v as i64).wrapping_add(tp_bias) as u64;
                }
                got_data[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
            self.sections[got_idx].data = got_data;
        }

        // Copy merged section bytes and apply relocations in parallel across
        // disjoint output sections (100% deterministic: each section owns its own Vec<u8>).
        let sec_addrs: Vec<u64> = self.sections.iter().map(|s| s.addr).collect();
        let tp_bias = if self.tls.present {
            self.tls_bias()
        } else {
            0
        };
        let dtp_bias = if self.tls.present {
            -(self.tls.start as i64)
        } else {
            0
        };
        let got_base = self.got_sec.map_or(0, |i| sec_addrs[i]);
        let objs_ref = &self.objs;
        let place_ref = &self.place;
        let part_off_ref = &self.part_off;
        let globals_ref = &self.globals;
        let reserved_ref = &self.reserved;
        let discarded_ref = &self.discarded;
        let slot_of_ref = &self.slot_of;
        let relaxed_ref = &self.relaxed;

        let resolve_sym_info = |oi: usize, si: usize| -> Result<(u64, u64), CodegenError> {
            let s = &objs_ref[oi].symbols[si];
            let (def_obj, def_sym) = if s.global
                && !s.name.is_empty()
                && let Some(r) = globals_ref.get(&s.name)
            {
                (Some(r.obj), r.sym)
            } else {
                let live = match s.section {
                    SymSection::Undef => false,
                    SymSection::Abs => true,
                    SymSection::Section(sec) => !discarded_ref[oi][sec],
                };
                if live { (Some(oi), si) } else { (None, 0) }
            };
            let Some(d_obj) = def_obj else {
                return Ok((reserved_ref.get(&s.name).copied().unwrap_or(0), 0));
            };
            let ds = &objs_ref[d_obj].symbols[def_sym];
            let addr = match ds.section {
                SymSection::Abs => ds.value,
                SymSection::Undef => 0,
                SymSection::Section(sec) => {
                    let Some(out_idx) = place_ref[d_obj][sec] else {
                        return Err(CodegenError::link(format!(
                            "{}: symbol {:?} is in a discarded section",
                            objs_ref[d_obj].name, ds.name
                        )));
                    };
                    sec_addrs[out_idx] + part_off_ref[d_obj][sec] + ds.value
                }
            };
            Ok((addr, ds.size))
        };

        let find_pcrel_hi = |p: Part, in_sec: &LinkSection, at: u64| -> Option<(i64, bool)> {
            for (ri, r) in in_sec.relocs.iter().enumerate() {
                if r.offset != at {
                    continue;
                }
                let Some(sym_idx) = r.symbol else {
                    continue;
                };
                let key = RelocKey {
                    obj: p.obj,
                    sec: p.sec,
                    idx: ri,
                };
                let mut target_got = 0u64;
                match elf::RelocationType(r.r_type) {
                    elf::R_RISCV_PCREL_HI20 => {}
                    elf::R_RISCV_GOT_HI20 | elf::R_RISCV_TLS_GOT_HI20 => {
                        if !relaxed_ref.get(&key).copied().unwrap_or(false) {
                            let slot = *slot_of_ref.get(&key)?;
                            target_got = got_base + 8 * (slot as u64);
                        }
                    }
                    _ => continue,
                }
                let out_idx = place_ref[p.obj][p.sec]?;
                let place = sec_addrs[out_idx] + p.off + at;
                if target_got != 0 {
                    return Some(((target_got as i64).wrapping_sub(place as i64), false));
                }
                let (sym_a, _) = resolve_sym_info(p.obj, sym_idx).ok()?;
                if r.r_type == elf::R_RISCV_TLS_GOT_HI20.0 {
                    return Some((
                        (sym_a as i64).wrapping_add(r.addend).wrapping_add(tp_bias),
                        true,
                    ));
                }
                return Some((
                    (sym_a as i64)
                        .wrapping_add(r.addend)
                        .wrapping_sub(place as i64),
                    r.r_type == elf::R_RISCV_GOT_HI20.0,
                ));
            }
            None
        };

        self.sections
            .par_iter_mut()
            .try_for_each(|sec| -> Result<(), CodegenError> {
                if sec.sh_type != elf::SHT_NOBITS.0 && sec.data.is_empty() && !sec.parts.is_empty() {
                    sec.data = vec![0u8; sec.size as usize];
                    for p in &sec.parts {
                        let src = &objs_ref[p.obj].sections[p.sec].data[..p.len];
                        let dst_start = p.off as usize;
                        sec.data[dst_start..dst_start + src.len()].copy_from_slice(src);
                    }
                }
                for p in &sec.parts {
                    let in_sec = &objs_ref[p.obj].sections[p.sec];
                    for (ri, r) in in_sec.relocs.iter().enumerate() {
                        let Some(sym_idx) = r.symbol else {
                            continue;
                        };
                        if sec.sh_type == elf::SHT_NOBITS.0 {
                            return Err(CodegenError::link(format!(
                                "{}: relocation in {}, which has no contents",
                                objs_ref[p.obj].name, in_sec.name
                            )));
                        }
                        if r.offset as usize >= p.len {
                            return Err(CodegenError::link(format!(
                                "{}: {}: relocation at {:#x} outside section",
                                objs_ref[p.obj].name, in_sec.name, r.offset
                            )));
                        }
                        let (sym_addr, sym_size) = match resolve_sym_info(p.obj, sym_idx) {
                            Ok(info) => info,
                            Err(e) => {
                                if (in_sec.flags & elf::SHF_EXECINSTR.0) != 0 {
                                    return Err(e);
                                }
                                (0, 0)
                            }
                        };
                        let at = (p.off + r.offset) as usize;
                        let key = RelocKey {
                            obj: p.obj,
                            sec: p.sec,
                            idx: ri,
                        };
                        let mut relaxed = relaxed_ref.get(&key).copied().unwrap_or(false);
                        let got_entry_addr = slot_of_ref
                            .get(&key)
                            .map_or(0, |&slot| got_base + 8 * (slot as u64));
                        let mut hi_value = 0i64;
                        if machine == EM_RISCV
                            && (r.r_type == elf::R_RISCV_PCREL_LO12_I.0
                                || r.r_type == elf::R_RISCV_PCREL_LO12_S.0)
                        {
                            let label_off = sym_addr.wrapping_sub(sec.addr + p.off);
                            let Some((hi, hi_relaxed)) = find_pcrel_hi(*p, in_sec, label_off)
                            else {
                                return Err(CodegenError::link(format!(
                                    "{}: {}: PCREL_LO12 at {:#x} has no HI20 at its label",
                                    objs_ref[p.obj].name, in_sec.name, r.offset
                                )));
                            };
                            hi_value = hi;
                            relaxed = hi_relaxed;
                        }
                        let mut ctx = RelocContext {
                            data: &mut sec.data,
                            at,
                            sym_addr,
                            sym_size,
                            addend: r.addend,
                            place: sec.addr + p.off + r.offset,
                            got_addr: got_entry_addr,
                            relaxed,
                            tp_bias,
                            dtp_bias,
                            hi_value,
                        };
                        apply_reloc(machine, r.r_type, &mut ctx).map_err(|e| {
                            CodegenError::link(format!(
                                "{}: {}+{:#x}: {e}",
                                objs_ref[p.obj].name, in_sec.name, r.offset
                            ))
                        })?;
                    }
                }
                Ok(())
            })?;

        // Build .eh_frame_hdr now that .eh_frame relocations are resolved.
        if let (Some(&frame_idx), Some(&hdr_idx)) =
            (self.by_name.get(".eh_frame"), self.by_name.get(".eh_frame_hdr"))
        {
            let hdr_data = build_eh_frame_hdr(
                &self.sections[frame_idx].data,
                self.sections[frame_idx].addr,
                self.sections[hdr_idx].addr,
            )?;
            self.sections[hdr_idx].data = hdr_data;
            self.sections[hdr_idx].size = self.sections[hdr_idx].data.len() as u64;
        }

        // Append .symtab, .strtab, .shstrtab.
        let sym_idx = self.sections.len();
        self.sections.push(OutSection {
            name: ".symtab".to_owned(),
            sh_type: elf::SHT_SYMTAB.0,
            flags: 0,
            align: 8,
            entsize: SYM_SIZE as u64,
            parts: Vec::new(),
            data: Vec::new(),
            size: 0,
            addr: 0,
            off: 0,
            index: 0,
            link: 0,
            info: 0,
        });
        let str_idx = self.sections.len();
        self.sections.push(OutSection {
            name: ".strtab".to_owned(),
            sh_type: elf::SHT_STRTAB.0,
            flags: 0,
            align: 1,
            entsize: 0,
            parts: Vec::new(),
            data: Vec::new(),
            size: 0,
            addr: 0,
            off: 0,
            index: 0,
            link: 0,
            info: 0,
        });
        let shstr_idx = self.sections.len();
        self.sections.push(OutSection {
            name: ".shstrtab".to_owned(),
            sh_type: elf::SHT_STRTAB.0,
            flags: 0,
            align: 1,
            entsize: 0,
            parts: Vec::new(),
            data: Vec::new(),
            size: 0,
            addr: 0,
            off: 0,
            index: 0,
            link: 0,
            info: 0,
        });

        for (i, s) in self.sections.iter_mut().enumerate() {
            s.index = i + 1;
        }

        let (symtab, strtab, locals_count) = self.build_symbol_table();
        self.sections[sym_idx].size = symtab.len() as u64;
        self.sections[sym_idx].data = symtab;
        self.sections[sym_idx].info = locals_count as u32;
        self.sections[sym_idx].link = self.sections[str_idx].index as u32;
        self.sections[str_idx].size = strtab.len() as u64;
        self.sections[str_idx].data = strtab;

        let mut shstr = StringTable::new();
        let sh_names: Vec<u32> = self
            .sections
            .iter()
            .map(|s| shstr.add(&s.name))
            .collect();
        let shstr_bytes = shstr.into_bytes();
        self.sections[shstr_idx].size = shstr_bytes.len() as u64;
        self.sections[shstr_idx].data = shstr_bytes;

        for s in &mut self.sections {
            if s.is_alloc() {
                continue;
            }
            off = align_up(off, s.align);
            s.off = off;
            off += s.size;
        }
        let shoff = align_up(off, 8);
        let total_size = shoff as usize + (self.sections.len() + 1) * SHDR_SIZE;
        let mut out = vec![0u8; total_size];

        let entry_res = self.globals[&self.opt.entry];
        let entry_addr = self.symbol_addr(entry_res.obj, entry_res.sym)?;
        let e_type = if self.opt.exec || self.fixed {
            elf::ET_EXEC.0
        } else {
            elf::ET_DYN.0
        };
        let shstr_section_num = self.sections[shstr_idx].index;
        put_ehdr(
            &mut out[..EHDR_SIZE],
            self.opt.osabi,
            e_type,
            self.machine,
            entry_addr,
            EHDR_SIZE as u64,
            shoff,
            self.flags,
            phnum,
            self.sections.len() + 1,
            shstr_section_num,
        );

        // Program headers.
        let mut ph_off = EHDR_SIZE;
        let mut emit_phdr =
            |p_type: u32, p_flags: u32, p_off: u64, p_addr: u64, p_filesz: u64, p_memsz: u64, p_align: u64| {
                put_phdr(
                    &mut out[ph_off..ph_off + PHDR_SIZE],
                    p_type,
                    p_flags,
                    p_off,
                    p_addr,
                    p_filesz,
                    p_memsz,
                    p_align,
                );
                ph_off += PHDR_SIZE;
            };

        if !self.opt.exec {
            let ph_bytes = (phnum * PHDR_SIZE) as u64;
            emit_phdr(
                elf::PT_PHDR.0,
                elf::PF_R.0,
                EHDR_SIZE as u64,
                self.base + EHDR_SIZE as u64,
                ph_bytes,
                ph_bytes,
                8,
            );
        }
        for sg in &segs {
            let p_flags = match sg.kind {
                SegKind::R => elf::PF_R.0,
                SegKind::RX => elf::PF_R.0 | elf::PF_X.0,
                SegKind::RW => elf::PF_R.0 | elf::PF_W.0,
                SegKind::None => 0,
            };
            emit_phdr(
                elf::PT_LOAD.0,
                p_flags,
                sg.off,
                sg.addr,
                sg.filesz,
                sg.memsz,
                self.page_size,
            );
        }
        if self.tls.present {
            let tls_sec_idx = self
                .by_name
                .get(".tdata")
                .or_else(|| self.by_name.get(".tbss"))
                .copied()
                .unwrap();
            let tls_off = self.sections[tls_sec_idx].off;
            emit_phdr(
                elf::PT_TLS.0,
                elf::PF_R.0,
                tls_off,
                self.tls.start,
                self.tls.filesz,
                self.tls.memsz,
                self.tls.align,
            );
        }
        if let Some(&hdr_idx) = self.by_name.get(".eh_frame_hdr") {
            let h = &self.sections[hdr_idx];
            emit_phdr(elf::PT_GNU_EH_FRAME.0, elf::PF_R.0, h.off, h.addr, h.size, h.size, 4);
        }
        // Non-executable stack (NX).
        emit_phdr(elf::PT_GNU_STACK.0, elf::PF_R.0 | elf::PF_W.0, 0, 0, 0, 0, 16);
        if let Some((ro_off, ro_addr, ro_end_off, ro_end_addr)) = relro_bounds {
            emit_phdr(
                elf::PT_GNU_RELRO.0,
                elf::PF_R.0,
                ro_off,
                ro_addr,
                ro_end_off - ro_off,
                ro_end_addr - ro_addr,
                1,
            );
        }
        if let Some(&prop_idx) = self.by_name.get(".note.gnu.property") {
            let p = &self.sections[prop_idx];
            emit_phdr(elf::PT_NOTE.0, elf::PF_R.0, p.off, p.addr, p.size, p.size, 8);
            emit_phdr(
                elf::PT_GNU_PROPERTY.0,
                elf::PF_R.0,
                p.off,
                p.addr,
                p.size,
                p.size,
                8,
            );
        }
        debug_assert_eq!(ph_off, header_end as usize);

        let build_id_idx = self.by_name[".note.gnu.build-id"];
        for (i, s) in self.sections.iter().enumerate() {
            if s.sh_type != elf::SHT_NOBITS.0 && i != build_id_idx && !s.data.is_empty() {
                let start = s.off as usize;
                out[start..start + s.data.len()].copy_from_slice(&s.data);
            }
            let hdr_pos = shoff as usize + (i + 1) * SHDR_SIZE;
            put_shdr(
                &mut out[hdr_pos..hdr_pos + SHDR_SIZE],
                sh_names[i],
                s.sh_type,
                s.flags,
                s.addr,
                s.off,
                s.size,
                s.link,
                s.info,
                s.align,
                s.entsize,
            );
        }

        // Write `.note.gnu.build-id` last (if empty, hash the complete image with zeroed desc).
        let bid_off = self.sections[build_id_idx].off as usize;
        out[bid_off..bid_off + 4].copy_from_slice(&4u32.to_le_bytes());
        out[bid_off + 4..bid_off + 8].copy_from_slice(&(id_size as u32).to_le_bytes());
        out[bid_off + 8..bid_off + 12].copy_from_slice(&3u32.to_le_bytes()); // NT_GNU_BUILD_ID
        out[bid_off + 12..bid_off + 16].copy_from_slice(b"GNU\0");
        if !self.opt.build_id.is_empty() {
            out[bid_off + 16..bid_off + 16 + self.opt.build_id.len()]
                .copy_from_slice(&self.opt.build_id);
        } else {
            let digest = Hash::bytes(&out);
            out[bid_off + 16..bid_off + 48].copy_from_slice(digest.as_bytes());
        }

        Ok(out)
    }

    fn build_symbol_table(&self) -> (Vec<u8>, Vec<u8>, usize) {
        struct Entry {
            name: String,
            info: u8,
            shndx: u16,
            value: u64,
            size: u64,
        }
        let mut strtab = StringTable::new();
        let mut locals = Vec::new();
        let mut globals = Vec::new();

        for (oi, o) in self.objs.iter().enumerate() {
            for (si, s) in o.symbols.iter().enumerate() {
                if s.name.is_empty()
                    || s.sym_type == elf::STT_SECTION.0
                    || s.sym_type == elf::STT_FILE.0
                {
                    continue;
                }
                let SymSection::Section(sec_idx) = s.section else {
                    continue;
                };
                let Some(out_idx) = self.place[oi][sec_idx] else {
                    continue;
                };
                let Ok(val) = self.symbol_addr(oi, si) else {
                    continue;
                };
                let shndx = self.sections[out_idx].index as u16;
                if s.global {
                    globals.push(Entry {
                        name: s.name.clone(),
                        info: (elf::STB_GLOBAL.0 << 4) | (s.sym_type & 0x0f),
                        shndx,
                        value: val,
                        size: s.size,
                    });
                } else {
                    locals.push(Entry {
                        name: s.name.clone(),
                        info: s.sym_type & 0x0f,
                        shndx,
                        value: val,
                        size: s.size,
                    });
                }
            }
        }

        let locals_count = locals.len() + 1;
        let total = locals.len() + globals.len();
        let mut blob = vec![0u8; SYM_SIZE * (total + 1)];
        for (i, e) in locals.into_iter().chain(globals).enumerate() {
            let name_off = strtab.add(&e.name);
            put_sym(
                &mut blob[(i + 1) * SYM_SIZE..(i + 2) * SYM_SIZE],
                name_off,
                e.info,
                0,
                e.shndx,
                e.value,
                e.size,
            );
        }
        (blob, strtab.into_bytes(), locals_count)
    }
}

fn parse_gnu_properties(mut note: &[u8]) -> BTreeMap<u32, u32> {
    let mut props = BTreeMap::new();
    while note.len() >= 16 {
        let namesz = read_u32(note, 0) as usize;
        let descsz = read_u32(note, 4) as usize;
        let desc_start = 12 + align_up(namesz as u64, 4) as usize;
        if desc_start + descsz > note.len() {
            break;
        }
        let mut d = &note[desc_start..desc_start + descsz];
        while d.len() >= 8 {
            let pr_type = read_u32(d, 0);
            let pr_datasz = read_u32(d, 4) as usize;
            if pr_datasz == 4 && d.len() >= 12 {
                props.insert(pr_type, read_u32(d, 8));
            }
            let step = 8 + align_up(pr_datasz as u64, 8) as usize;
            if step >= d.len() {
                break;
            }
            d = &d[step..];
        }
        let next = desc_start + align_up(descsz as u64, 4) as usize;
        if next >= note.len() {
            break;
        }
        note = &note[next..];
    }
    props
}

/// Deterministic deduplicating ELF string table.
struct StringTable {
    data: Vec<u8>,
    off: HashMap<String, u32>,
}

impl StringTable {
    fn new() -> Self {
        let mut off = HashMap::new();
        off.insert(String::new(), 0);
        Self {
            data: vec![0],
            off,
        }
    }

    fn add(&mut self, s: &str) -> u32 {
        if let Some(&o) = self.off.get(s) {
            return o;
        }
        let o = self.data.len() as u32;
        self.data.extend_from_slice(s.as_bytes());
        self.data.push(0);
        self.off.insert(s.to_owned(), o);
        o
    }

    fn into_bytes(self) -> Vec<u8> {
        self.data
    }
}

#[inline]
pub(crate) fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 {
        return v;
    }
    let rem = v % a;
    if rem == 0 { v } else { v + (a - rem) }
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn read_cstr(tab: &[u8], off: usize) -> &str {
    if off >= tab.len() {
        return "";
    }
    let slice = &tab[off..];
    let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    std::str::from_utf8(&slice[..end]).unwrap_or("")
}

fn put_sym(dst: &mut [u8], name: u32, info: u8, other: u8, shndx: u16, value: u64, size: u64) {
    dst[0..4].copy_from_slice(&name.to_le_bytes());
    dst[4] = info;
    dst[5] = other;
    dst[6..8].copy_from_slice(&shndx.to_le_bytes());
    dst[8..16].copy_from_slice(&value.to_le_bytes());
    dst[16..24].copy_from_slice(&size.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn put_shdr(
    dst: &mut [u8],
    name: u32,
    sh_type: u32,
    flags: u64,
    addr: u64,
    off: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
) {
    dst[0..4].copy_from_slice(&name.to_le_bytes());
    dst[4..8].copy_from_slice(&sh_type.to_le_bytes());
    dst[8..16].copy_from_slice(&flags.to_le_bytes());
    dst[16..24].copy_from_slice(&addr.to_le_bytes());
    dst[24..32].copy_from_slice(&off.to_le_bytes());
    dst[32..40].copy_from_slice(&size.to_le_bytes());
    dst[40..44].copy_from_slice(&link.to_le_bytes());
    dst[44..48].copy_from_slice(&info.to_le_bytes());
    dst[48..56].copy_from_slice(&align.to_le_bytes());
    dst[56..64].copy_from_slice(&entsize.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn put_phdr(
    dst: &mut [u8],
    p_type: u32,
    p_flags: u32,
    p_off: u64,
    p_addr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    dst[0..4].copy_from_slice(&p_type.to_le_bytes());
    dst[4..8].copy_from_slice(&p_flags.to_le_bytes());
    dst[8..16].copy_from_slice(&p_off.to_le_bytes());
    dst[16..24].copy_from_slice(&p_addr.to_le_bytes());
    dst[24..32].copy_from_slice(&p_addr.to_le_bytes());
    dst[32..40].copy_from_slice(&p_filesz.to_le_bytes());
    dst[40..48].copy_from_slice(&p_memsz.to_le_bytes());
    dst[48..56].copy_from_slice(&p_align.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn put_ehdr(
    dst: &mut [u8],
    osabi: u8,
    e_type: u16,
    machine: u16,
    entry: u64,
    phoff: u64,
    shoff: u64,
    flags: u32,
    phnum: usize,
    shnum: usize,
    shstrndx: usize,
) {
    dst[0..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, osabi]);
    dst[16..18].copy_from_slice(&e_type.to_le_bytes());
    dst[18..20].copy_from_slice(&machine.to_le_bytes());
    dst[20..24].copy_from_slice(&1u32.to_le_bytes());
    dst[24..32].copy_from_slice(&entry.to_le_bytes());
    dst[32..40].copy_from_slice(&phoff.to_le_bytes());
    dst[40..48].copy_from_slice(&shoff.to_le_bytes());
    dst[48..52].copy_from_slice(&flags.to_le_bytes());
    dst[52..54].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    if phnum > 0 {
        dst[54..56].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    }
    dst[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());
    dst[58..60].copy_from_slice(&(SHDR_SIZE as u16).to_le_bytes());
    dst[60..62].copy_from_slice(&(shnum as u16).to_le_bytes());
    dst[62..64].copy_from_slice(&(shstrndx as u16).to_le_bytes());
}
