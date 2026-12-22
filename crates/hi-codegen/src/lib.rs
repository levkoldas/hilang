//! `hi-codegen` — Target Codegen, DWARF 5, DWARF CFI Unwind, Wasm Manifest,
//! eBPF BTF, Freestanding Runtime & Firmware Images, Textual LLVM IR Emitter,
//! and Mold-Style Deterministic Static ELF64 Linker.

pub mod archive;
mod asm;
pub mod bpf;
pub mod crt;
pub mod dwarf;
pub mod ehframe;
pub mod elf;
pub mod error;
pub mod image;
pub mod link;
pub mod llvm;
pub mod reloc;
pub mod runtime;
pub mod targets;
pub mod unwind;
pub mod wasm;

use hi_hash::Hash;
use hi_manifest::ELF_MANIFEST_SECTION;

pub use archive::{Archive, is_archive, read_archive, select_members};
pub use bpf::{
    BPF_DEFAULT_LICENSE, BPF_MAP_TYPE_RINGBUF, BTF_MAGIC, R_BPF_64_32, R_BPF_64_64, bpf_symbol,
    emit_bpf_object,
};
pub use crt::{
    CRT_START_SYMBOL, STACK_FAIL_SYMBOL, STACK_GUARD_SYMBOL, STACK_SMASH_EXIT_CODE,
    build_crt_object,
};
pub use dwarf::{DebugUnit, SourcePosition, add_dwarf5, add_dwarf5_ext};
pub use ehframe::{EhRecord, build_eh_frame_hdr, count_fdes_in_slice, parse_eh_records};
pub use elf::{Unit, build_elf_object, build_elf_object_ext, encode_x86_gnu_property};
pub use error::CodegenError;
pub use image::{DecodedIntelHex, image_bin, image_hex, intel_hex_checksum, parse_intel_hex};
pub use link::{
    ARENA_RECORD_BYTES, LinkObject, LinkOptions, LinkReloc, LinkSection, LinkSymbol,
    RESERVED_SYMBOLS, SymSection, VARIANT1_ARENA_RECORD_OFFSET, X86_ARENA_RECORD_OFFSET,
    is_reserved_symbol, link_objects,
};
pub use llvm::{
    LlvmTextSymbol, compile_llvm_to_object, emit_llvm_ir, extract_llvm_text_symbols,
    link_llvm_object, llvm_symbols,
};
pub use reloc::{
    R_RISCV_SET_ULEB128, R_RISCV_SUB_ULEB128, RelocClass, RelocContext, apply_reloc, can_relax_got,
    can_relax_ie, classify_reloc, reloc_abs32, reloc_abs64, reloc_pc32,
};
pub use runtime::{
    ARENA_BYTES_SYMBOL, DEFAULT_ARENA_BYTES, INTERRUPT_PREFIX, RT_STACK_SIZE,
    UNHANDLED_INTERRUPT_CODE, build_runtime_object, interrupt_symbol,
};
pub use targets::{
    EF_RISCV_HILANG, ELFOSABI_GNU, EM_AARCH64, EM_BPF, EM_RISCV, EM_X86_64, MAIN_SYMBOL,
    START_SYMBOL, TARGETS, TargetSpec, is_freestanding, is_supported, lookup_target,
    supported_triples, symbol_name,
};
pub use unwind::{
    CfiOp, CfiRow, FuncCfi, add_eh_frame, add_eh_frame_from_mir, func_cfi_from_mir,
};
pub use wasm::emit_wasm_with_manifest;

/// A foreign C object (`.o`) or static library archive (`.a`) linked alongside
/// HILANG objects.
#[derive(Debug, Clone, Copy)]
pub struct ForeignInput<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
}

/// Emits the relocatable object for `unit`: an ELF64 `ET_REL` object for native
/// targets and eBPF, or a validated Wasm binary carrying `"hilang.manifest"`.
pub fn emit_object(unit: &Unit<'_>) -> Result<Vec<u8>, CodegenError> {
    emit_object_ext(unit, None)
}

/// Emits the relocatable object for `unit`, optionally consuming
/// [`hi_mir::DebugInfoExt`] (multi-range DWARF 5 location lists, inlined
/// parameter DIEs, and `hi_mir::FuncCfi` unwind tables).
pub fn emit_object_ext(
    unit: &Unit<'_>,
    debug_ext: Option<&hi_mir::DebugInfoExt>,
) -> Result<Vec<u8>, CodegenError> {
    let target = lookup_target(unit.triple)?;
    if target.is_wasm() {
        return emit_wasm_with_manifest(&unit.object.text, unit.manifest);
    }
    if target.is_bpf() {
        return emit_bpf_object(unit.object, unit.manifest, unit.debug);
    }
    let obj = build_elf_object_ext(target, unit, debug_ext)?;
    obj.write_elf()
}

/// Emits and links a standalone executable for `unit` together with any foreign
/// C objects or `.a` archives.
pub fn emit_executable(
    unit: &Unit<'_>,
    foreign: &[ForeignInput<'_>],
) -> Result<Vec<u8>, CodegenError> {
    emit_executable_ext(unit, foreign, None)
}

/// Emits and links a standalone executable for `unit`, optionally consuming
/// [`hi_mir::DebugInfoExt`] for DWARF 5 and `.eh_frame` emission.
pub fn emit_executable_ext(
    unit: &Unit<'_>,
    foreign: &[ForeignInput<'_>],
    debug_ext: Option<&hi_mir::DebugInfoExt>,
) -> Result<Vec<u8>, CodegenError> {
    let target = lookup_target(unit.triple)?;
    if !target.is_native() {
        if !foreign.is_empty() {
            return Err(CodegenError::codegen(format!(
                "{} programs link no C code",
                unit.triple
            )));
        }
        return emit_object_ext(unit, debug_ext);
    }
    let obj = build_elf_object_ext(target, unit, debug_ext)?;
    link_target_objects(target, vec![obj], unit.manifest, foreign)
}

/// Links separately compiled ELF64 relocatable objects (plus optional foreign
/// C objects and `.a` archives) into a single executable for `triple`.
pub fn link_artifact(
    triple: &str,
    objects: &[(&str, &[u8])],
    foreign: &[ForeignInput<'_>],
) -> Result<Vec<u8>, CodegenError> {
    let target = lookup_target(triple)?;
    if !target.is_native() {
        return Err(CodegenError::codegen(format!(
            "{triple} programs are not linked from objects"
        )));
    }
    let mut objs = Vec::with_capacity(objects.len());
    for &(name, data) in objects {
        let obj = LinkObject::read_elf(name, data)?;
        if obj.machine != target.machine {
            return Err(CodegenError::TargetMismatch(format!(
                "{name} is not a {triple} object"
            )));
        }
        objs.push(obj);
    }
    let (main_idx, manifest) = extract_program_manifest(&objs)?;
    if main_idx != 0 {
        let main_obj = objs.remove(main_idx);
        objs.insert(0, main_obj);
    }
    link_target_objects(target, objs, &manifest, foreign)
}

fn extract_program_manifest(objs: &[LinkObject]) -> Result<(usize, Vec<u8>), CodegenError> {
    for (idx, obj) in objs.iter().enumerate() {
        let defines_entry = obj.symbols.iter().any(|s| {
            s.global
                && matches!(s.section, SymSection::Section(_))
                && (s.name == START_SYMBOL || s.name == MAIN_SYMBOL)
        });
        if !defines_entry {
            continue;
        }
        if let Some(sec_idx) = obj.section_index(ELF_MANIFEST_SECTION) {
            let data = &obj.sections[sec_idx].data;
            if data.len() < 12 {
                return Err(CodegenError::codegen(format!(
                    "{}: truncated manifest note",
                    obj.name
                )));
            }
            let namesz = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
            let descsz = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
            let at = 12 + ((namesz + 3) & !3);
            if at + descsz > data.len() {
                return Err(CodegenError::codegen(format!(
                    "{}: malformed manifest note",
                    obj.name
                )));
            }
            return Ok((idx, data[at..at + descsz].to_vec()));
        }
    }
    Err(CodegenError::codegen(format!(
        "no object defines the program entry ({START_SYMBOL} or {MAIN_SYMBOL}) with {ELF_MANIFEST_SECTION}"
    )))
}

fn link_target_objects(
    target: &TargetSpec,
    mut objs: Vec<LinkObject>,
    manifest: &[u8],
    foreign: &[ForeignInput<'_>],
) -> Result<Vec<u8>, CodegenError> {
    let build_id = Hash::bytes(manifest).as_bytes().to_vec();
    let mut opt = LinkOptions {
        entry: START_SYMBOL.to_owned(),
        exec: false,
        base: 0,
        osabi: target.osabi,
        build_id,
        archives: Vec::new(),
    };

    let mut has_c = !foreign.is_empty();
    for obj in &objs {
        if obj.section_index(ELF_MANIFEST_SECTION).is_none() {
            has_c = true;
        }
    }

    for f in foreign {
        if is_archive(f.data) {
            let archive = read_archive(f.name, f.data)?;
            for m in &archive.members {
                if m.machine != target.machine {
                    return Err(CodegenError::TargetMismatch(format!(
                        "{} is not a {} object",
                        m.name, target.triple
                    )));
                }
            }
            opt.archives.push(archive);
        } else {
            let obj = LinkObject::read_elf(f.name, f.data)?;
            if obj.machine != target.machine {
                return Err(CodegenError::TargetMismatch(format!(
                    "{} is not a {} object",
                    f.name, target.triple
                )));
            }
            objs.push(obj);
        }
    }

    if target.freestanding && has_c {
        return Err(CodegenError::codegen(format!(
            "{} images link no C code: the foreign-code startup object requires Linux",
            target.triple
        )));
    } else if target.freestanding {
        let rt = build_runtime_object(target, &objs)?;
        objs.insert(0, rt);
        opt.exec = true;
        opt.base = target.base;
    } else if has_c {
        let crt = build_crt_object(target)?;
        objs.push(crt);
        opt.entry = CRT_START_SYMBOL.to_owned();
    }

    link_objects(objs, opt)
}
