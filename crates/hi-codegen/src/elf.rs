//! Deterministic ELF64 relocatable object builder (`ET_REL`) turning a
//! compiled `hi_mir::Object` into a [`LinkObject`] with `.text`, `.rodata`,
//! `.bss`, `.rela.text`, `.note.gnu.property`, `.note.hilang.manifest`,
//! `.eh_frame`, and DWARF 5 sections.

use std::collections::{BTreeMap, HashMap, HashSet};

use hi_manifest::{ELF_MANIFEST_SECTION, ELF_NOTE_NAME, ELF_NOTE_TYPE, encode_elf_note_le};
use hi_mir::{DebugInfoExt, Features, Object as MirObject, RelocKind, pair_label, x86_isa_level};
use object::elf;

use crate::dwarf::{DebugUnit, add_dwarf5_ext};
use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection, LinkSymbol, SymSection};
use crate::runtime::{ARENA_BYTES_SYMBOL, DEFAULT_ARENA_BYTES, interrupt_symbol};
use crate::targets::{EM_AARCH64, EM_RISCV, EM_X86_64, TargetSpec, symbol_name};
use crate::unwind::{FuncCfi, add_eh_frame, add_eh_frame_from_mir};

/// Compilation unit handed to code generation.
#[derive(Debug, Clone)]
pub struct Unit<'a> {
    pub triple: &'a str,
    pub object: &'a MirObject,
    /// Canonical CBOR manifest bytes embedded into `.note.hilang.manifest` (or Wasm custom section).
    pub manifest: &'a [u8],
    /// Target CPU feature flags (for x86-64 `.note.gnu.property` CET + ISA level).
    pub cpu: Features,
    /// Optional source positions for DWARF 5 / `.BTF.ext` line info.
    pub debug: Option<&'a DebugUnit>,
    /// Optional explicit CFI frame rows; if empty, minimal valid FDEs are synthesized.
    pub cfi: &'a [FuncCfi],
    /// Freestanding arena size in bytes (`0` selects [`DEFAULT_ARENA_BYTES`]).
    pub arena: u64,
}

impl<'a> Unit<'a> {
    #[must_use]
    pub fn new(triple: &'a str, object: &'a MirObject, manifest: &'a [u8]) -> Self {
        Self {
            triple,
            object,
            manifest,
            cpu: Features::empty(),
            debug: None,
            cfi: &[],
            arena: 0,
        }
    }
}

/// Builds the relocatable [`LinkObject`] for a native ELF64 target (`x86_64`,
/// `aarch64`, or `riscv64`).
pub fn build_elf_object(target: &TargetSpec, unit: &Unit<'_>) -> Result<LinkObject, CodegenError> {
    build_elf_object_ext(target, unit, None)
}

/// Builds the relocatable [`LinkObject`] for a native ELF64 target, optionally
/// consuming [`hi_mir::DebugInfoExt`] (multi-range DWARF 5 parameter locations,
/// inlined parameter DIEs, and `hi_mir::FuncCfi` unwind tables).
pub fn build_elf_object_ext(
    target: &TargetSpec,
    unit: &Unit<'_>,
    debug_ext: Option<&DebugInfoExt>,
) -> Result<LinkObject, CodegenError> {
    let mir_obj = unit.object;
    if mir_obj.target != target.target {
        return Err(CodegenError::TargetMismatch(format!(
            "a {} object cannot be emitted for {}",
            mir_obj.target, target.triple
        )));
    }

    let mut out = LinkObject::new("hilang.o", target.machine, target.osabi, target.elf_flags);

    let text_sec = out.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: mir_obj.text.clone(),
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    let resolve_name = |fn_name: &str| -> String {
        if !mir_obj.entry.is_empty() && fn_name == mir_obj.entry {
            target.entry_symbol().to_owned()
        } else {
            symbol_name(fn_name, &mir_obj.entry)
        }
    };

    let exported: HashSet<&str> = mir_obj.exports.iter().map(String::as_str).collect();
    let mut vectors_by_func: BTreeMap<&str, Vec<i32>> = BTreeMap::new();
    for intr in &mir_obj.interrupts {
        vectors_by_func
            .entry(intr.func.as_str())
            .or_default()
            .push(intr.vector);
    }

    let mut func_syms: HashMap<&str, usize> = HashMap::new();
    for f in &mir_obj.funcs {
        let sym = resolve_name(&f.name);
        let global =
            (!mir_obj.entry.is_empty() && f.name == mir_obj.entry) || exported.contains(f.name.as_str());
        let sym_idx = out.add_symbol(LinkSymbol {
            name: sym,
            section: SymSection::Section(text_sec),
            value: f.offset as u64,
            size: f.size as u64,
            global,
            weak: false,
            sym_type: elf::STT_FUNC.0,
        });
        func_syms.insert(f.name.as_str(), sym_idx);
        if let Some(vecs) = vectors_by_func.get(f.name.as_str()) {
            for &v in vecs {
                out.add_symbol(LinkSymbol {
                    name: interrupt_symbol(v),
                    section: SymSection::Section(text_sec),
                    value: f.offset as u64,
                    size: f.size as u64,
                    global: true,
                    weak: false,
                    sym_type: elf::STT_FUNC.0,
                });
            }
        }
    }

    if target.freestanding && !mir_obj.entry.is_empty() {
        let arena = if unit.arena == 0 {
            DEFAULT_ARENA_BYTES
        } else {
            unit.arena
        };
        out.add_symbol(LinkSymbol {
            name: ARENA_BYTES_SYMBOL.to_owned(),
            section: SymSection::Abs,
            value: arena,
            size: 0,
            global: true,
            weak: false,
            sym_type: elf::STT_NOTYPE.0,
        });
    }

    let mut data_syms: HashMap<&str, usize> = HashMap::new();
    if !mir_obj.rodata.is_empty() {
        let ro_sec = out.add_section(LinkSection {
            name: ".rodata".to_owned(),
            sh_type: elf::SHT_PROGBITS.0,
            flags: elf::SHF_ALLOC.0,
            data: mir_obj.rodata.clone(),
            size: 0,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        for d in &mir_obj.data_syms {
            let idx = out.add_symbol(LinkSymbol {
                name: d.name.clone(),
                section: SymSection::Section(ro_sec),
                value: d.offset as u64,
                size: d.size as u64,
                global: false,
                weak: false,
                sym_type: elf::STT_OBJECT.0,
            });
            data_syms.insert(d.name.as_str(), idx);
        }
    }

    if mir_obj.bss != 0 {
        let bss_sec = out.add_section(LinkSection {
            name: ".bss".to_owned(),
            sh_type: elf::SHT_NOBITS.0,
            flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
            data: Vec::new(),
            size: mir_obj.bss as u64,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        for d in &mir_obj.bss_syms {
            let idx = out.add_symbol(LinkSymbol {
                name: d.name.clone(),
                section: SymSection::Section(bss_sec),
                value: d.offset as u64,
                size: d.size as u64,
                global: false,
                weak: false,
                sym_type: elf::STT_OBJECT.0,
            });
            data_syms.insert(d.name.as_str(), idx);
        }
    }

    let mut externs: HashMap<String, usize> = HashMap::new();
    let mut pair_labels: HashMap<usize, usize> = HashMap::new();

    for r in &mir_obj.relocs {
        let r_type = elf_reloc_type(target, r.kind)?;
        if r.kind == RelocKind::RvPcRelLo12I {
            let Some(at) = find_pair_offset(&mir_obj.relocs, &r.symbol) else {
                return Err(CodegenError::codegen(format!(
                    "PCREL_LO12_I at {:#x} has no matching PCREL_HI20",
                    r.offset
                )));
            };
            let sym = if let Some(&existing) = pair_labels.get(&at) {
                existing
            } else {
                let s = out.add_symbol(LinkSymbol {
                    name: pair_label(at),
                    section: SymSection::Section(text_sec),
                    value: at as u64,
                    size: 0,
                    global: false,
                    weak: false,
                    sym_type: elf::STT_NOTYPE.0,
                });
                pair_labels.insert(at, s);
                s
            };
            out.sections[text_sec].relocs.push(LinkReloc {
                offset: r.offset as u64,
                r_type,
                symbol: Some(sym),
                addend: 0,
            });
            continue;
        }

        let sym = if let Some(&s) = data_syms.get(r.symbol.as_str()) {
            s
        } else if let Some(&s) = func_syms.get(r.symbol.as_str()) {
            s
        } else {
            let ext_name = resolve_name(&r.symbol);
            if let Some(&s) = externs.get(&ext_name) {
                s
            } else {
                let s = out.add_symbol(LinkSymbol {
                    name: ext_name.clone(),
                    section: SymSection::Undef,
                    value: 0,
                    size: 0,
                    global: true,
                    weak: false,
                    sym_type: elf::STT_NOTYPE.0,
                });
                externs.insert(ext_name, s);
                s
            }
        };
        out.sections[text_sec].relocs.push(LinkReloc {
            offset: r.offset as u64,
            r_type,
            symbol: Some(sym),
            addend: r.addend,
        });
    }

    if target.machine == EM_X86_64 {
        out.add_section(LinkSection {
            name: ".note.gnu.property".to_owned(),
            sh_type: elf::SHT_NOTE.0,
            flags: elf::SHF_ALLOC.0,
            data: encode_x86_gnu_property(unit.cpu),
            size: 0,
            align: 8,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
    }

    out.add_section(LinkSection {
        name: ELF_MANIFEST_SECTION.to_owned(),
        sh_type: elf::SHT_NOTE.0,
        flags: 0,
        data: encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, unit.manifest),
        size: 0,
        align: 4,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    if !unit.cfi.is_empty() {
        add_eh_frame(target, &mut out, text_sec, mir_obj, unit.cfi)?;
    } else if let Some(ext) = debug_ext
        && !ext.cfi.is_empty()
    {
        add_eh_frame_from_mir(target, &mut out, text_sec, mir_obj, &ext.cfi)?;
    } else {
        add_eh_frame(target, &mut out, text_sec, mir_obj, &[])?;
    }

    if let Some(dbg) = unit.debug {
        add_dwarf5_ext(
            target,
            &mut out,
            text_sec,
            mir_obj,
            dbg,
            debug_ext,
            unit.cfi,
            &resolve_name,
        )?;
    }

    Ok(out)
}

fn find_pair_offset(relocs: &[hi_mir::Reloc], symbol: &str) -> Option<usize> {
    relocs.iter().find_map(|r| {
        if r.kind == RelocKind::RvPcRelHi20 && pair_label(r.offset) == symbol {
            Some(r.offset)
        } else {
            None
        }
    })
}

fn elf_reloc_type(target: &TargetSpec, kind: RelocKind) -> Result<u32, CodegenError> {
    let r = match (target.machine, kind) {
        (EM_X86_64, RelocKind::X86PC32) => elf::R_X86_64_PC32.0,
        (EM_X86_64, RelocKind::X86PLT32) => elf::R_X86_64_PLT32.0,
        (EM_AARCH64, RelocKind::A64AdrPage) => elf::R_AARCH64_ADR_PREL_PG_HI21.0,
        (EM_AARCH64, RelocKind::A64AddLo12) => elf::R_AARCH64_ADD_ABS_LO12_NC.0,
        (EM_AARCH64, RelocKind::A64Call26) => elf::R_AARCH64_CALL26.0,
        (EM_RISCV, RelocKind::RvPcRelHi20) => elf::R_RISCV_PCREL_HI20.0,
        (EM_RISCV, RelocKind::RvPcRelLo12I) => elf::R_RISCV_PCREL_LO12_I.0,
        (EM_RISCV, RelocKind::RvCallPlt) => elf::R_RISCV_CALL_PLT.0,
        _ => {
            return Err(CodegenError::codegen(format!(
                "relocation kind {kind:?} does not exist on {}",
                target.triple
            )));
        }
    };
    Ok(r)
}

/// Encodes `.note.gnu.property` for x86-64 carrying CET `GNU_PROPERTY_X86_FEATURE_1_AND`
/// (`IBT` / `SHSTK`) and micro-architecture level `GNU_PROPERTY_X86_ISA_1_NEEDED`.
#[must_use]
pub fn encode_x86_gnu_property(cpu: Features) -> Vec<u8> {
    let mut cet = 0u32;
    if cpu.contains(Features::IBT) {
        cet |= 1; // GNU_PROPERTY_X86_FEATURE_1_IBT
    }
    if cpu.contains(Features::SHSTK) {
        cet |= 2; // GNU_PROPERTY_X86_FEATURE_1_SHSTK
    }
    let mut desc = Vec::new();
    if cet != 0 {
        desc.extend_from_slice(&0xc000_0002u32.to_le_bytes()); // GNU_PROPERTY_X86_FEATURE_1_AND
        desc.extend_from_slice(&4u32.to_le_bytes());
        desc.extend_from_slice(&cet.to_le_bytes());
        desc.extend_from_slice(&0u32.to_le_bytes());
    }
    let level = x86_isa_level(cpu).max(1);
    desc.extend_from_slice(&0xc000_8002u32.to_le_bytes()); // GNU_PROPERTY_X86_ISA_1_NEEDED
    desc.extend_from_slice(&4u32.to_le_bytes());
    desc.extend_from_slice(&(1u32 << (level - 1)).to_le_bytes());
    desc.extend_from_slice(&0u32.to_le_bytes());
    encode_elf_note_le("GNU", 5, &desc) // NT_GNU_PROPERTY_TYPE_0
}
