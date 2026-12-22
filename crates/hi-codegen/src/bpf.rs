//! eBPF ELF64 (`EM_BPF = 247`) relocatable object and libbpf BTF / `.BTF.ext`
//! writer (`bpfel-unknown-none`).
//!
//! Emits:
//! - Program entry section (e.g. `"xdp"`, `"kprobe/..."`, or `".text"`),
//! - Remaining helpers in `".text"` with `SHT_REL` (`R_BPF_64_32`) cross-section calls,
//! - `".maps"` with zeroed libbpf BTF-defined map structs and `R_BPF_64_64` relocations,
//! - `"license"` NUL-terminated license section (`_license`),
//! - `".BTF"` (magic `0xeb9f`, `INT`/`PTR`/`ARRAY`/`STRUCT`/`VAR`/`DATASEC .maps`,
//!   `FUNC_PROTO`/`FUNC`),
//! - `".BTF.ext"` (`func_info` + optional `line_info`),
//! - `".note.hilang.manifest"` (`"hilang"`, type `1`).

use std::collections::{HashMap, HashSet};

use hi_manifest::{ELF_MANIFEST_SECTION, ELF_NOTE_NAME, ELF_NOTE_TYPE, encode_elf_note_le};
use hi_mir::{BPFMap, BPFProgram, FuncMap, Object as MirObject, RelocKind};
use object::elf;

use crate::dwarf::DebugUnit;
use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection, LinkSymbol, SymSection};
use crate::targets::EM_BPF;

/// Default GPL-compatible eBPF license.
pub const BPF_DEFAULT_LICENSE: &str = "Dual MIT/GPL";

/// Linux `BPF_MAP_TYPE_RINGBUF`.
pub const BPF_MAP_TYPE_RINGBUF: u32 = 27;

/// eBPF ELF relocation types (`SHT_REL`).
pub const R_BPF_64_64: u32 = 1;
pub const R_BPF_64_32: u32 = 10;

// BTF constants (include/uapi/linux/btf.h).
pub const BTF_MAGIC: u16 = 0xeb9f;
const BTF_KIND_INT: u32 = 1;
const BTF_KIND_PTR: u32 = 2;
const BTF_KIND_ARRAY: u32 = 3;
const BTF_KIND_STRUCT: u32 = 4;
const BTF_KIND_FUNC: u32 = 12;
const BTF_KIND_FUNC_PROTO: u32 = 13;
const BTF_KIND_VAR: u32 = 14;
const BTF_KIND_DATASEC: u32 = 15;
const BTF_INT_SIGNED: u32 = 1;
const BTF_FUNC_STATIC: u32 = 0;
const BTF_FUNC_GLOBAL: u32 = 1;
const BTF_VAR_GLOBAL: u32 = 1;

/// Converts a HILANG declaration name into a valid C/BTF identifier.
#[must_use]
pub fn bpf_symbol(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (i, b) in name.bytes().enumerate() {
        let ok = b == b'_'
            || b.is_ascii_lowercase()
            || b.is_ascii_uppercase()
            || (i > 0 && b.is_ascii_digit());
        out.push(if ok { b as char } else { '_' });
    }
    if out.is_empty() {
        out.push('_');
    }
    out
}

fn bpf_has_context(section: &str) -> bool {
    section == "xdp"
        || section.starts_with("xdp/")
        || section == "xdp.frags"
        || section == "socket"
        || section.starts_with("socket/")
        || section.starts_with("kprobe/")
        || section.starts_with("kretprobe/")
        || section.starts_with("tracepoint/")
        || section.starts_with("tp/")
}

fn bpf_map_def_size(m: &BPFMap) -> usize {
    if m.map_type == BPF_MAP_TYPE_RINGBUF {
        16 // type, max_entries
    } else {
        32 // type, max_entries, key, value
    }
}

fn bpf_func_names(funcs: &[FuncMap]) -> Vec<String> {
    let mut taken: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(funcs.len());
    for fm in funcs {
        let base = bpf_symbol(&fm.name);
        let mut candidate = base.clone();
        let mut n = 1usize;
        while taken.contains(&candidate) {
            candidate = format!("{base}_{n}");
            n += 1;
        }
        taken.insert(candidate.clone());
        out.push(candidate);
    }
    out
}

#[derive(Clone)]
struct CodeSec {
    name: String,
    start: usize,
    end: usize,
    sec_index: usize,
}

/// Emits a complete `EM_BPF (247)` `ET_REL` object with `.maps`, `license`,
/// `.BTF`, `.BTF.ext`, and `.note.hilang.manifest`.
pub fn emit_bpf_object(
    mir_obj: &MirObject,
    manifest_bytes: &[u8],
    debug: Option<&DebugUnit>,
) -> Result<Vec<u8>, CodegenError> {
    let default_prog = BPFProgram {
        section: String::new(),
        license: BPF_DEFAULT_LICENSE.to_owned(),
        maps: Vec::new(),
    };
    let prog = mir_obj.bpf.as_ref().unwrap_or(&default_prog);
    let license_str = if prog.license.is_empty() {
        BPF_DEFAULT_LICENSE
    } else {
        prog.license.as_str()
    };

    if mir_obj.funcs.is_empty() {
        return Err(CodegenError::bpf("no functions to emit"));
    }

    let mut obj = LinkObject::new("hilang.o", EM_BPF, 0, 0);
    let entry_end = if !prog.section.is_empty() {
        mir_obj.funcs[0].offset + mir_obj.funcs[0].size
    } else {
        mir_obj.text.len()
    };
    let entry_sec_name = if !prog.section.is_empty() {
        prog.section.clone()
    } else {
        ".text".to_owned()
    };

    let mut secs = vec![CodeSec {
        name: entry_sec_name,
        start: 0,
        end: entry_end,
        sec_index: 0,
    }];
    if entry_end < mir_obj.text.len() {
        secs.push(CodeSec {
            name: ".text".to_owned(),
            start: entry_end,
            end: mir_obj.text.len(),
            sec_index: 0,
        });
    }

    let mut text = mir_obj.text.clone();
    for s in &mut secs {
        let idx = obj.add_section(LinkSection {
            name: s.name.clone(),
            sh_type: elf::SHT_PROGBITS.0,
            flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
            data: text[s.start..s.end].to_vec(),
            size: 0,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: true,
        });
        s.sec_index = idx;
    }

    let sec_of = |off: usize| -> Option<usize> {
        secs.iter()
            .position(|s| off >= s.start && off < s.end)
    };

    let names = bpf_func_names(&mir_obj.funcs);
    let mut func_sym_by_start: HashMap<usize, usize> = HashMap::new();
    for (i, fm) in mir_obj.funcs.iter().enumerate() {
        let si = sec_of(fm.offset).ok_or_else(|| {
            CodegenError::bpf(format!(
                "function {:?} offset {:#x} outside text",
                fm.name, fm.offset
            ))
        })?;
        let is_entry = (!mir_obj.entry.is_empty() && fm.name == mir_obj.entry) || i == 0;
        let sym = obj.add_symbol(LinkSymbol {
            name: names[i].clone(),
            section: SymSection::Section(secs[si].sec_index),
            value: (fm.offset - secs[si].start) as u64,
            size: fm.size as u64,
            global: is_entry,
            weak: false,
            sym_type: elf::STT_FUNC.0,
        });
        func_sym_by_start.insert(fm.offset, sym);
    }

    // Rewrite cross-section BPF calls from entry section into .text as R_BPF_64_32.
    if secs.len() > 1 {
        let mut at = 0usize;
        while at + 8 <= entry_end {
            if text[at] == 0x18 {
                at += 16; // 16-byte lddw instruction
                continue;
            }
            if text[at] == 0x85 && (text[at + 1] >> 4) == 1 {
                let imm = i32::from_le_bytes(text[at + 4..at + 8].try_into().unwrap());
                let target = (at as isize) + 8 + 8 * (imm as isize);
                if target >= entry_end as isize {
                    let target_u = target as usize;
                    let &callee_sym = func_sym_by_start.get(&target_u).ok_or_else(|| {
                        CodegenError::bpf(format!(
                            "call at {at:#x} targets {target_u:#x}, which is not a function start"
                        ))
                    })?;
                    text[at + 4..at + 8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
                    obj.sections[secs[0].sec_index].data[at + 4..at + 8]
                        .copy_from_slice(&0xffff_ffffu32.to_le_bytes());
                    obj.sections[secs[0].sec_index].relocs.push(LinkReloc {
                        offset: at as u64,
                        r_type: R_BPF_64_32,
                        symbol: Some(callee_sym),
                        addend: 0,
                    });
                }
            }
            at += 8;
        }
    }

    // Emit `.maps` section and map symbols.
    let mut map_syms: HashMap<String, usize> = HashMap::new();
    if !prog.maps.is_empty() {
        let total_size: usize = prog.maps.iter().map(bpf_map_def_size).sum();
        let maps_sec = obj.add_section(LinkSection {
            name: ".maps".to_owned(),
            sh_type: elf::SHT_PROGBITS.0,
            flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
            data: vec![0u8; total_size],
            size: 0,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        let mut off = 0usize;
        for m in &prog.maps {
            let n = bpf_map_def_size(m);
            let sym_name = bpf_symbol(&m.name);
            let sym = obj.add_symbol(LinkSymbol {
                name: sym_name.clone(),
                section: SymSection::Section(maps_sec),
                value: off as u64,
                size: n as u64,
                global: true,
                weak: false,
                sym_type: elf::STT_OBJECT.0,
            });
            map_syms.insert(m.name.clone(), sym);
            map_syms.insert(sym_name, sym);
            off += n;
        }
    }

    // Emit R_BPF_64_64 map relocations.
    for r in &mir_obj.relocs {
        if r.kind != RelocKind::Bpf64 {
            return Err(CodegenError::bpf(format!(
                "unexpected relocation kind {:?}",
                r.kind
            )));
        }
        let &sym = map_syms.get(&r.symbol).ok_or_else(|| {
            CodegenError::bpf(format!("load of unknown map {:?}", r.symbol))
        })?;
        let si = sec_of(r.offset).ok_or_else(|| {
            CodegenError::bpf(format!("relocation offset {:#x} outside text", r.offset))
        })?;
        obj.sections[secs[si].sec_index].relocs.push(LinkReloc {
            offset: (r.offset - secs[si].start) as u64,
            r_type: R_BPF_64_64,
            symbol: Some(sym),
            addend: 0,
        });
    }

    // Emit `license` section.
    let mut lic_bytes = license_str.as_bytes().to_vec();
    lic_bytes.push(0);
    let lic_len = lic_bytes.len() as u64;
    let lic_sec = obj.add_section(LinkSection {
        name: "license".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: lic_bytes,
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    obj.add_symbol(LinkSymbol {
        name: "_license".to_owned(),
        section: SymSection::Section(lic_sec),
        value: 0,
        size: lic_len,
        global: true,
        weak: false,
        sym_type: elf::STT_OBJECT.0,
    });

    // Build `.BTF` and `.BTF.ext`.
    let (btf_blob, btf_ext_blob) = build_btf(mir_obj, prog, &names, &secs, debug)?;
    obj.add_section(LinkSection {
        name: ".BTF".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: btf_blob,
        size: 0,
        align: 4,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    obj.add_section(LinkSection {
        name: ".BTF.ext".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: btf_ext_blob,
        size: 0,
        align: 4,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    // Emit `.note.hilang.manifest`.
    obj.add_section(LinkSection {
        name: ELF_MANIFEST_SECTION.to_owned(),
        sh_type: elf::SHT_NOTE.0,
        flags: 0,
        data: encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, manifest_bytes),
        size: 0,
        align: 4,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    obj.write_elf()
}

struct BtfWriter {
    types: Vec<u8>,
    last_id: u32,
    strs: Vec<u8>,
    str_index: HashMap<String, u32>,
}

impl BtfWriter {
    fn new() -> Self {
        let mut str_index = HashMap::new();
        str_index.insert(String::new(), 0);
        Self {
            types: Vec::new(),
            last_id: 0,
            strs: vec![0],
            str_index,
        }
    }

    fn str_off(&mut self, s: &str) -> u32 {
        if let Some(&off) = self.str_index.get(s) {
            return off;
        }
        let off = self.strs.len() as u32;
        self.strs.extend_from_slice(s.as_bytes());
        self.strs.push(0);
        self.str_index.insert(s.to_owned(), off);
        off
    }

    fn add_type(&mut self, name: &str, kind: u32, vlen: u32, size_or_type: u32, extra: &[u32]) -> u32 {
        let name_off = self.str_off(name);
        self.types.extend_from_slice(&name_off.to_le_bytes());
        self.types
            .extend_from_slice(&((kind << 24) | (vlen & 0xffff)).to_le_bytes());
        self.types.extend_from_slice(&size_or_type.to_le_bytes());
        for &w in extra {
            self.types.extend_from_slice(&w.to_le_bytes());
        }
        self.last_id += 1;
        self.last_id
    }

    fn add_int(&mut self, name: &str, size_bytes: u32, signed: bool) -> u32 {
        let enc = if signed { BTF_INT_SIGNED } else { 0 };
        self.add_type(name, BTF_KIND_INT, 0, size_bytes, &[(enc << 24) | (size_bytes * 8)])
    }

    fn into_blob(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.types.len() + self.strs.len());
        out.extend_from_slice(&BTF_MAGIC.to_le_bytes());
        out.push(1); // version
        out.push(0); // flags
        out.extend_from_slice(&24u32.to_le_bytes()); // hdr_len
        out.extend_from_slice(&0u32.to_le_bytes()); // type_off
        out.extend_from_slice(&(self.types.len() as u32).to_le_bytes()); // type_len
        out.extend_from_slice(&(self.types.len() as u32).to_le_bytes()); // str_off
        out.extend_from_slice(&(self.strs.len() as u32).to_le_bytes()); // str_len
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.strs);
        out
    }
}

fn build_btf(
    mir_obj: &MirObject,
    prog: &BPFProgram,
    names: &[String],
    secs: &[CodeSec],
    debug: Option<&DebugUnit>,
) -> Result<(Vec<u8>, Vec<u8>), CodegenError> {
    let mut w = BtfWriter::new();
    let int_id = w.add_int("int", 4, true);
    let long_id = w.add_int("long long", 8, true);
    let _ulong_id = w.add_int("unsigned long long", 8, false);
    let uint_id = w.add_int("unsigned int", 4, false);

    // BTF-defined maps: struct { int (*type)[T]; int (*max_entries)[N]; K *key; V *value; }
    let mut vars = Vec::new();
    for m in &prog.maps {
        let type_arr = w.add_type("", BTF_KIND_ARRAY, 0, 0, &[int_id, uint_id, m.map_type]);
        let type_ptr = w.add_type("", BTF_KIND_PTR, 0, type_arr, &[]);
        let max_arr = w.add_type("", BTF_KIND_ARRAY, 0, 0, &[int_id, uint_id, m.max_entries]);
        let max_ptr = w.add_type("", BTF_KIND_PTR, 0, max_arr, &[]);

        let mut members = vec![
            w.str_off("type"),
            type_ptr,
            0,
            w.str_off("max_entries"),
            max_ptr,
            64,
        ];
        if m.map_type != BPF_MAP_TYPE_RINGBUF {
            let key_ty = if m.key_size == 4 { uint_id } else { long_id };
            let val_ty = if m.value_size == 4 { uint_id } else { long_id };
            let key_ptr = w.add_type("", BTF_KIND_PTR, 0, key_ty, &[]);
            let val_ptr = w.add_type("", BTF_KIND_PTR, 0, val_ty, &[]);
            members.extend_from_slice(&[
                w.str_off("key"),
                key_ptr,
                128,
                w.str_off("value"),
                val_ptr,
                192,
            ]);
        }
        let st = w.add_type(
            "",
            BTF_KIND_STRUCT,
            (members.len() / 3) as u32,
            bpf_map_def_size(m) as u32,
            &members,
        );
        let sym = bpf_symbol(&m.name);
        let var = w.add_type(&sym, BTF_KIND_VAR, 0, st, &[BTF_VAR_GLOBAL]);
        vars.push(var);
    }

    if !vars.is_empty() {
        let mut entries = Vec::with_capacity(vars.len() * 3);
        let mut off = 0u32;
        for (i, &var_id) in vars.iter().enumerate() {
            let n = bpf_map_def_size(&prog.maps[i]) as u32;
            entries.extend_from_slice(&[var_id, off, n]);
            off += n;
        }
        w.add_type(".maps", BTF_KIND_DATASEC, vars.len() as u32, off, &entries);
    }

    // Function prototypes & functions.
    let void_ptr = w.add_type("", BTF_KIND_PTR, 0, 0, &[]);
    let has_ctx = bpf_has_context(&prog.section);
    let mut func_ids = Vec::with_capacity(mir_obj.funcs.len());
    for (i, fm) in mir_obj.funcs.iter().enumerate() {
        let is_entry = (!mir_obj.entry.is_empty() && fm.name == mir_obj.entry) || i == 0;
        let mut params = Vec::new();
        let (ret_ty, linkage) = if is_entry {
            if has_ctx {
                params.push(w.str_off("ctx"));
                params.push(void_ptr);
            }
            (int_id, BTF_FUNC_GLOBAL)
        } else {
            if let Some(fd) = mir_obj.debug.funcs.get(i) {
                for p in &fd.params {
                    let pname = bpf_symbol(&p.name);
                    params.push(w.str_off(&pname));
                    params.push(long_id);
                }
            }
            (long_id, BTF_FUNC_STATIC)
        };
        let proto = w.add_type("", BTF_KIND_FUNC_PROTO, (params.len() / 2) as u32, ret_ty, &params);
        let fid = w.add_type(&names[i], BTF_KIND_FUNC, linkage, proto, &[]);
        func_ids.push(fid);
    }

    let ext = build_btf_ext(mir_obj, &mut w, &func_ids, secs, debug);
    Ok((w.into_blob(), ext))
}

fn build_btf_ext(
    mir_obj: &MirObject,
    w: &mut BtfWriter,
    func_ids: &[u32],
    secs: &[CodeSec],
    debug: Option<&DebugUnit>,
) -> Vec<u8> {
    let want_lines = debug.is_some_and(|d| !d.files.is_empty());
    let mut func_info = 8u32.to_le_bytes().to_vec(); // func_info_rec_size = 8
    let mut line_info = 16u32.to_le_bytes().to_vec(); // line_info_rec_size = 16

    #[derive(Clone, Copy)]
    struct LineRow {
        off: u32,
        file: u32,
        line: u32,
        col: u32,
    }

    let mut has_lines = false;
    let mut sorted_lines = mir_obj.debug.lines.clone();
    sorted_lines.sort_by_key(|l| l.offset);
    let mut k = 0usize;

    for s in secs {
        let mut fi_bytes = Vec::new();
        let mut rows: Vec<LineRow> = Vec::new();
        let mut nf = 0u32;

        for (i, fm) in mir_obj.funcs.iter().enumerate() {
            if fm.offset < s.start || fm.offset >= s.end {
                continue;
            }
            let fn_end = fm.offset + fm.size;
            fi_bytes.extend_from_slice(&((fm.offset - s.start) as u32).to_le_bytes());
            fi_bytes.extend_from_slice(&func_ids[i].to_le_bytes());
            nf += 1;

            if !want_lines {
                continue;
            }
            let dbg = debug.unwrap();
            let mut own: Vec<LineRow> = Vec::new();
            while k < sorted_lines.len() && sorted_lines[k].offset < fn_end {
                let row = sorted_lines[k];
                k += 1;
                if row.offset < fm.offset || row.span <= 0 || (row.span as usize) > dbg.positions.len() {
                    continue;
                }
                let p = dbg.positions[(row.span - 1) as usize];
                if p.file >= dbg.files.len() {
                    continue;
                }
                let lr = LineRow {
                    off: (row.offset - s.start) as u32,
                    file: w.str_off(&dbg.files[p.file]),
                    line: p.line,
                    col: p.col.min(0x3ff),
                };
                if let Some(last) = own.last_mut()
                    && last.off == lr.off
                {
                    *last = lr;
                } else {
                    own.push(lr);
                }
            }
            let start_off = (fm.offset - s.start) as u32;
            if own.first().is_none_or(|r| r.off != start_off) {
                let span = mir_obj.debug.funcs.get(i).map_or(0, |fd| fd.span);
                let fallback = if span > 0 && (span as usize) <= dbg.positions.len() {
                    let p = dbg.positions[(span - 1) as usize];
                    let fidx = p.file.min(dbg.files.len() - 1);
                    LineRow {
                        off: start_off,
                        file: w.str_off(&dbg.files[fidx]),
                        line: p.line,
                        col: p.col.min(0x3ff),
                    }
                } else if let Some(&first) = own.first() {
                    LineRow {
                        off: start_off,
                        ..first
                    }
                } else {
                    LineRow {
                        off: start_off,
                        file: w.str_off(&dbg.files[0]),
                        line: 1,
                        col: 0,
                    }
                };
                own.insert(0, fallback);
            }
            rows.extend(own);
        }

        let sec_name_off = w.str_off(&s.name);
        func_info.extend_from_slice(&sec_name_off.to_le_bytes());
        func_info.extend_from_slice(&nf.to_le_bytes());
        func_info.extend_from_slice(&fi_bytes);

        if !rows.is_empty() {
            has_lines = true;
            line_info.extend_from_slice(&sec_name_off.to_le_bytes());
            line_info.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for r in rows {
                line_info.extend_from_slice(&r.off.to_le_bytes());
                line_info.extend_from_slice(&r.file.to_le_bytes());
                line_info.extend_from_slice(&0u32.to_le_bytes()); // line_off (no source line text)
                line_info.extend_from_slice(&((r.line << 10) | r.col).to_le_bytes());
            }
        }
    }

    if !has_lines {
        line_info.clear();
    }

    let mut out = Vec::with_capacity(24 + func_info.len() + line_info.len());
    out.extend_from_slice(&BTF_MAGIC.to_le_bytes());
    out.push(1); // version
    out.push(0); // flags
    out.extend_from_slice(&24u32.to_le_bytes()); // hdr_len
    out.extend_from_slice(&0u32.to_le_bytes()); // func_info_off
    out.extend_from_slice(&(func_info.len() as u32).to_le_bytes());
    out.extend_from_slice(&(func_info.len() as u32).to_le_bytes()); // line_info_off
    out.extend_from_slice(&(line_info.len() as u32).to_le_bytes());
    out.extend_from_slice(&func_info);
    out.extend_from_slice(&line_info);
    out
}
