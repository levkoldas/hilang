//! Independent Artifact Manifest Extractor & Strict Verifier (`hi-manifest`).
//!
//! Extracts, decodes, unpacks, audits, and independently verifies HILANG
//! artifact manifests embedded in ELF64/ELF32 (`.note.hilang.manifest`,
//! `.note.gnu.build-id`) and Wasm32/Wasm64 (`hilang.manifest`) binaries:
//! - Strict RFC 8949 §4.2.1 canonical CBOR manifest codec (`manifest`).
//! - Content-defined chunking (FastCDC) + single-frame Zstandard evidence
//!   packing with decompression-bomb protection (`evidence`).
//! - ELF & Wasm manifest extraction via `object` and `wasmparser` (`extract`).
//! - Axiom A13 No-GC/No-RC binary auditor (`nogcrc`).
//! - SLSA v1.1 / in-toto v1 provenance validation (`provenance`).
//! - Strategy proposal certificate verification (`strategy`).
//! - Independent parallel strict verifier powered by `rayon` and `hi-kernel` (`verify`).

pub mod error;
pub mod evidence;
pub mod extract;
pub mod manifest;
pub mod nogcrc;
pub mod provenance;
pub mod strategy;
pub mod verify;

#[cfg(test)]
mod tests;

pub use error::ManifestError;
pub use evidence::{
    BackendValidation, CHUNK_BITS, CHUNK_MAX, CHUNK_MIN, EVIDENCE_MAX, PackedValidation,
    Validation, next_chunk, pack_validation, pack_validation_struct, unpack_validation,
    unpack_validation_struct,
};
pub use extract::{
    ArtifactFormat, ELF_BUILD_ID_NAME, ELF_BUILD_ID_SECTION, ELF_BUILD_ID_TYPE,
    ELF_MANIFEST_SECTION, ELF_NOTE_NAME, ELF_NOTE_TYPE, ExtractedManifest, WASM_MANIFEST_SECTION,
    detect_format, encode_elf_note_le, extract_manifest, extract_manifest_unchecked,
    strip_wasm_manifest, verify_build_id,
};
pub use manifest::{
    Entry, KEY_BACKEND, KEY_BACKEND_REPORT, KEY_CERTIFICATE_CHAIN, KEY_CERTIFICATES, KEY_CONFIG,
    KEY_CORE, KEY_DOMAIN_REPORTS, KEY_EMIT, KEY_FINAL, KEY_FREESTANDING, KEY_GRADES, KEY_IMAGE,
    KEY_INTERFACE, KEY_MACHINE_VALIDATION, KEY_OBLIGATIONS, KEY_OPT, KEY_PASS_CHECKED,
    KEY_PASS_COUNT, KEY_PASS_DECLINED, KEY_PASS_DIAGNOSTICS, KEY_PASS_DOMAIN, KEY_PASS_ORDER,
    KEY_PASS_TRANSFORMED, KEY_PASS_UNVERIFIED, KEY_PROOFS_ERASED, KEY_PROVENANCE, KEY_SBOM,
    KEY_SOLVER, KEY_SOURCE, KEY_STRATEGY, KEY_STRATEGY_CERTIFICATE, KEY_SURF, KEY_TARGET,
    KEY_TARGET_CPU, KEY_TRANSLATION_VALIDATION, KEY_VALIDATION, KEY_VERSION, MANIFEST_VERSION,
    Manifest, PASS_CERT_CHECKER, PASS_CERT_SOLVER_PREFIX, SbomRef, certify_pass_addresses,
    chain_digest, check_pass_addresses, decode_manifest, encode_manifest, pass_proof_record,
    pipeline_certificate,
};
pub use nogcrc::{FORBIDDEN_GCRC_SYMBOLS, verify_no_gc_rc, verify_no_gc_rc_strict};
pub use provenance::{
    BUILD_TYPE, BuildDefinition, BuildMetadata, Builder, DIGEST_ALGORITHM, PREDICATE_TYPE,
    ResourceDescriptor, RunDetails, STATEMENT_TYPE, SlsaPredicate, Statement, check_statement,
    verify_embedded_provenance,
};
pub use strategy::{
    STRATEGY_CHECKER, STRATEGY_CRANELIFT_STYLE, STRATEGY_LLVM_COMPATIBLE, STRATEGY_SOLVER,
    StrategyProposal, check_strategy, strategy_certificate, strategy_env, strategy_goal,
};
pub use verify::{
    VerifyOptions, VerifyReport, verify_artifact, verify_artifact_code,
    verify_artifact_with_manifest,
};
