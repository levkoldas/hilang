//! Axiom A13 No-GC / No-RC Binary Audit.
//!
//! Directly audits emitted ELF64/ELF32 and Wasm32/Wasm64 binaries for compliance
//! with HILANG Axiom A13 (deterministic memory reclamation; zero garbage
//! collection, zero reference counting, zero dynamic runtime hooks):
//! - **ELF**: rejects `PT_INTERP`, rejects `PT_DYNAMIC` with any `DT_NEEDED`
//!   shared library dependencies (or malformed dynamic table), scans all symbol
//!   tables (`.symtab` and `.dynsym`) for forbidden GC/RC substrings, and in
//!   strict mode rejects stripped ELFs lacking `.symtab` unless executable code
//!   is cryptographically bound by verified machine claims.
//! - **Wasm**: validates the full module via `wasmparser::Validator` with
//!   `WasmFeatures::GC` explicitly disabled, and additionally audits
//!   `TypeSection`, `ImportSection`, `TableSection`, `GlobalSection`, and
//!   `CodeSection` (locals, block types, and GC/ref instructions) to forbid
//!   WasmGC / non-`funcref` reference forms and any value types outside
//!   `{I32, I64, F32, F64, V128}`.

use object::elf;
use object::read::elf::{Dyn, ElfFile, ProgramHeader};
use object::{File, Object, ObjectSymbol};
use wasmparser::{
    AbstractHeapType, BlockType, CompositeInnerType, HeapType, Operator, Parser, Payload, RefType,
    TypeRef, ValType, Validator, WasmFeatures,
};

use crate::error::ManifestError;
use crate::extract::{ArtifactFormat, detect_format};

/// Case-insensitive symbol substrings forbidden by Axiom A13.
pub const FORBIDDEN_GCRC_SYMBOLS: &[&str] = &[
    "gc_alloc",
    "gc_collect",
    "boehm",
    "gc_malloc",
    "write_barrier",
    "rc_inc",
    "rc_dec",
    "refcount",
    "finalizer",
    "safepoint",
    "runtime.gc",
];

/// Audits an ELF or Wasm artifact for Axiom A13 compliance.
pub fn verify_no_gc_rc(artifact: &[u8]) -> Result<(), ManifestError> {
    match detect_format(artifact) {
        Some(ArtifactFormat::Elf) => audit_elf_no_gc_rc(artifact, false, false),
        Some(ArtifactFormat::Wasm) => audit_wasm_no_gc_rc(artifact),
        None => Err(ManifestError::UnsupportedFormat),
    }
}

/// Strict Axiom A13 audit for ELF and Wasm artifacts.
///
/// For ELF artifacts, rejects stripped binaries lacking `.symtab` unless
/// `code_bound_by_machine_proof` is `true` (blocking symbol-stripping bypasses
/// of GC/RC symbol scanning).
pub fn verify_no_gc_rc_strict(
    artifact: &[u8],
    code_bound_by_machine_proof: bool,
) -> Result<(), ManifestError> {
    match detect_format(artifact) {
        Some(ArtifactFormat::Elf) => {
            audit_elf_no_gc_rc(artifact, true, code_bound_by_machine_proof)
        }
        Some(ArtifactFormat::Wasm) => audit_wasm_no_gc_rc(artifact),
        None => Err(ManifestError::UnsupportedFormat),
    }
}

fn audit_elf_no_gc_rc(
    artifact: &[u8],
    strict: bool,
    code_bound_by_machine_proof: bool,
) -> Result<(), ManifestError> {
    let file = File::parse(artifact).map_err(|e| ManifestError::InvalidElf(e.to_string()))?;
    match file {
        File::Elf64(elf_file) => {
            audit_elf_typed(&elf_file, artifact, strict, code_bound_by_machine_proof)
        }
        File::Elf32(elf_file) => {
            audit_elf_typed(&elf_file, artifact, strict, code_bound_by_machine_proof)
        }
        _ => Err(ManifestError::UnsupportedFormat),
    }
}

fn audit_elf_typed<'data, Elf>(
    elf_file: &ElfFile<'data, Elf>,
    artifact: &'data [u8],
    strict: bool,
    code_bound_by_machine_proof: bool,
) -> Result<(), ManifestError>
where
    Elf: object::read::elf::FileHeader,
{
    let endian = elf_file.endian();

    // 1. Audit ELF program headers: reject PT_INTERP and PT_DYNAMIC with DT_NEEDED.
    for ph in elf_file.elf_program_headers() {
        let p_type = ph.p_type(endian);
        if p_type == elf::PT_INTERP {
            return Err(ManifestError::AxiomA13(
                "forbidden dynamic loader segment PT_INTERP (Axiom A13/A14)".into(),
            ));
        }
        if p_type == elf::PT_DYNAMIC {
            let entries = ph.dynamic(endian, artifact).map_err(|e| {
                ManifestError::AxiomA13(format!(
                    "unreadable PT_DYNAMIC segment (Axiom A13/A14): {e}"
                ))
            })?;
            let entries = entries.ok_or_else(|| {
                ManifestError::AxiomA13("empty/invalid PT_DYNAMIC segment (Axiom A13/A14)".into())
            })?;
            let mut needed_count = 0usize;
            for entry in entries {
                let tag = entry.d_tag(endian);
                if tag == elf::DT_NULL {
                    break;
                }
                if tag == elf::DT_NEEDED {
                    needed_count += 1;
                }
            }
            if needed_count > 0 {
                return Err(ManifestError::AxiomA13(format!(
                    "forbidden dynamic library dependencies ({needed_count} DT_NEEDED entries in PT_DYNAMIC; Axiom A13/A14)"
                )));
            }
        }
    }

    // Also audit SHT_DYNAMIC section (e.g., if a dynamic section exists without PT_DYNAMIC).
    if let Ok(Some((dyn_entries, _))) = elf_file.elf_section_table().dynamic(endian, artifact) {
        let mut needed_count = 0usize;
        for entry in dyn_entries {
            let tag = entry.d_tag(endian);
            if tag == elf::DT_NULL {
                break;
            }
            if tag == elf::DT_NEEDED {
                needed_count += 1;
            }
        }
        if needed_count > 0 {
            return Err(ManifestError::AxiomA13(format!(
                "forbidden dynamic library dependencies ({needed_count} DT_NEEDED entries in SHT_DYNAMIC; Axiom A13/A14)"
            )));
        }
    }

    // 2. In strict mode, reject stripped ELFs lacking `.symtab` unless code is
    //    bound by verified machine-level proofs (prevents symbol-stripping bypass).
    let has_symtab = elf_file.section_by_name(".symtab").is_some()
        && elf_file.symbols().any(|s| s.name().is_ok_and(|n| !n.is_empty()));
    if strict && !has_symtab && !code_bound_by_machine_proof {
        return Err(ManifestError::AxiomA13(
            "stripped ELF lacks .symtab and executable code is not bound by verified machine claims (Axiom A13)".into(),
        ));
    }

    // 3. Scan all symbol tables (.symtab and .dynsym) for forbidden GC/RC substrings.
    for sym in elf_file.symbols().chain(elf_file.dynamic_symbols()) {
        if let Ok(name) = sym.name() {
            check_symbol_name(name)?;
        }
    }

    Ok(())
}

fn check_symbol_name(name: &str) -> Result<(), ManifestError> {
    if name.is_empty() {
        return Ok(());
    }
    let lower = name.to_ascii_lowercase();
    for &forbidden in FORBIDDEN_GCRC_SYMBOLS {
        if lower.contains(forbidden) {
            return Err(ManifestError::AxiomA13(format!(
                "forbidden GC/RC symbol {name:?} (matches {forbidden:?}) violates Axiom A13"
            )));
        }
    }
    Ok(())
}

/// Strict HILANG Axiom A13 Wasm feature set: allows Wasm 2.0 + SIMD + tail
/// calls + multi-memory + threads + memory64, while explicitly disabling GC,
/// typed function references, and GC types.
fn axiom_a13_wasm_features() -> WasmFeatures {
    WasmFeatures::WASM2
        .union(WasmFeatures::TAIL_CALL)
        .union(WasmFeatures::MULTI_MEMORY)
        .union(WasmFeatures::THREADS)
        .union(WasmFeatures::MEMORY64)
        .difference(WasmFeatures::GC)
        .difference(WasmFeatures::FUNCTION_REFERENCES)
        .difference(WasmFeatures::GC_TYPES)
}

fn check_numeric_val_type(vt: ValType, context: &str) -> Result<(), ManifestError> {
    match vt {
        ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64 | ValType::V128 => Ok(()),
        ValType::Ref(rt) => Err(ManifestError::AxiomA13(format!(
            "forbidden WasmGC/ref value type `{rt}` in {context} violates Axiom A13"
        ))),
    }
}

/// Tables may only hold plain nullable `funcref` for standard `call_indirect`
/// dispatch; GC heap types (`externref`, `anyref`, `eqref`, `structref`,
/// `arrayref`, `i31ref`, concrete type refs, etc.) are forbidden.
fn check_table_ref_type(rt: RefType, context: &str) -> Result<(), ManifestError> {
    if rt == RefType::FUNCREF {
        Ok(())
    } else {
        Err(ManifestError::AxiomA13(format!(
            "forbidden WasmGC/ref table element type `{rt}` in {context} violates Axiom A13"
        )))
    }
}

fn check_non_gc_heap_type(ht: HeapType, context: &str) -> Result<(), ManifestError> {
    match ht {
        HeapType::Abstract {
            shared: false,
            ty: AbstractHeapType::Func,
        } => Ok(()),
        other => Err(ManifestError::AxiomA13(format!(
            "forbidden WasmGC/ref heap type `{other:?}` in {context} violates Axiom A13"
        ))),
    }
}

fn is_forbidden_gc_operator(op: &Operator<'_>) -> bool {
    matches!(
        op,
        Operator::StructNew { .. }
            | Operator::StructNewDefault { .. }
            | Operator::StructGet { .. }
            | Operator::StructGetS { .. }
            | Operator::StructGetU { .. }
            | Operator::StructSet { .. }
            | Operator::ArrayNew { .. }
            | Operator::ArrayNewDefault { .. }
            | Operator::ArrayNewFixed { .. }
            | Operator::ArrayNewData { .. }
            | Operator::ArrayNewElem { .. }
            | Operator::ArrayGet { .. }
            | Operator::ArrayGetS { .. }
            | Operator::ArrayGetU { .. }
            | Operator::ArraySet { .. }
            | Operator::ArrayLen
            | Operator::ArrayFill { .. }
            | Operator::ArrayCopy { .. }
            | Operator::ArrayInitData { .. }
            | Operator::ArrayInitElem { .. }
            | Operator::RefTestNonNull { .. }
            | Operator::RefTestNullable { .. }
            | Operator::RefCastNonNull { .. }
            | Operator::RefCastNullable { .. }
            | Operator::BrOnCast { .. }
            | Operator::BrOnCastFail { .. }
            | Operator::AnyConvertExtern
            | Operator::ExternConvertAny
            | Operator::RefI31
            | Operator::I31GetS
            | Operator::I31GetU
            | Operator::RefEq
            | Operator::RefAsNonNull
            | Operator::BrOnNull { .. }
            | Operator::BrOnNonNull { .. }
    )
}

fn audit_wasm_no_gc_rc(artifact: &[u8]) -> Result<(), ManifestError> {
    // 1. Structural & instruction-level Axiom A13 audit across all sections.
    for payload in Parser::new(0).parse_all(artifact) {
        let payload = payload.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
        match payload {
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    let rec_group =
                        rec_group.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    if rec_group.is_explicit_rec_group() {
                        return Err(ManifestError::AxiomA13(
                            "forbidden WasmGC explicit rec type group violates Axiom A13".into(),
                        ));
                    }
                    for sub_ty in rec_group.types() {
                        if !sub_ty.is_final || sub_ty.supertype_idx.is_some() {
                            return Err(ManifestError::AxiomA13(format!(
                                "forbidden WasmGC subtype form `{sub_ty}` violates Axiom A13"
                            )));
                        }
                        match &sub_ty.composite_type.inner {
                            CompositeInnerType::Func(func_ty) => {
                                for &vt in func_ty.params().iter().chain(func_ty.results().iter()) {
                                    check_numeric_val_type(vt, "TypeSection")?;
                                }
                            }
                            other => {
                                return Err(ManifestError::AxiomA13(format!(
                                    "forbidden WasmGC composite type `{other}` violates Axiom A13"
                                )));
                            }
                        }
                    }
                }
            }
            Payload::ImportSection(reader) => {
                for imp in reader.into_imports() {
                    let imp = imp.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    match imp.ty {
                        TypeRef::Table(tt) => {
                            check_table_ref_type(tt.element_type, "ImportSection table")?;
                        }
                        TypeRef::Global(gt) => {
                            check_numeric_val_type(gt.content_type, "ImportSection global")?;
                        }
                        _ => {}
                    }
                }
            }
            Payload::TableSection(reader) => {
                for table in reader {
                    let table = table.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    check_table_ref_type(table.ty.element_type, "TableSection")?;
                }
            }
            Payload::GlobalSection(reader) => {
                for global in reader {
                    let global = global.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    check_numeric_val_type(global.ty.content_type, "GlobalSection")?;
                }
            }
            Payload::CodeSectionEntry(body) => {
                let locals = body
                    .get_locals_reader()
                    .map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                for local in locals {
                    let (_, vt) = local.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    check_numeric_val_type(vt, "CodeSection local")?;
                }
                let mut ops = body
                    .get_operators_reader()
                    .map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                while !ops.eof() {
                    let op = ops
                        .read()
                        .map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
                    if is_forbidden_gc_operator(&op) {
                        return Err(ManifestError::AxiomA13(format!(
                            "forbidden WasmGC instruction `{op:?}` violates Axiom A13"
                        )));
                    }
                    match op {
                        Operator::RefNull { hty } => {
                            check_non_gc_heap_type(hty, "CodeSection ref.null")?;
                        }
                        Operator::TypedSelect { ty } => {
                            check_numeric_val_type(ty, "CodeSection typed select")?;
                        }
                        Operator::Block { blockty }
                        | Operator::Loop { blockty }
                        | Operator::If { blockty } => {
                            if let BlockType::Type(vt) = blockty {
                                check_numeric_val_type(vt, "CodeSection block type")?;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Full semantic validation under wasmparser with WasmFeatures::GC explicitly disabled.
    let mut validator = Validator::new_with_features(axiom_a13_wasm_features());
    validator.validate_all(artifact).map_err(|e| {
        ManifestError::AxiomA13(format!(
            "Wasm module failed strict Axiom A13 validation (GC disabled): {e}"
        ))
    })?;

    Ok(())
}
