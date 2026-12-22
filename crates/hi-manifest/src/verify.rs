//! Independent parallel strict verifier for HILANG ELF and Wasm artifacts.
//!
//! Performs zero-trust verification of emitted binaries without trusting the
//! compiler:
//! 1. Extracts `.note.hilang.manifest` / `hilang.manifest` and verifies
//!    `.note.gnu.build-id` (mandatory on linked ELF executables under `strict`).
//! 2. Decodes strict RFC 8949 §4.2.1 canonical CBOR manifest (including typed
//!    SBOM integrity if present) and unpacks FastCDC+Zstd `Validation` evidence
//!    with bomb protection.
//! 3. Verifies expected source hash (if supplied) and SLSA v1.1 provenance
//!    (if present or required).
//! 4. Verifies `core` content hash and replays full `hi_kernel::check`
//!    admission on `validation.core`.
//! 5. Replays all `validation.entries` in pipeline order with strict CORE chain
//!    continuity, authoritative CORE vs backend classification, end-to-end
//!    CORE-to-backend linkage, and parallel `ReflCert::verify_uncached` via
//!    `rayon`.
//! 6. Recomputes `chain_digest` and the uncached translation-validation seal.
//! 7. Enforces `strict` and `require_machine_proof` release policies.
//! 8. Cryptographically binds executable ELF/Wasm code bytes (architecture,
//!    CET `.note.gnu.property`, `.symtab` function slices, relocation-masked
//!    machine proofs, stripped Wasm hash) and runs Axiom A13 No-GC/No-RC audit.

use std::collections::HashSet;

use hi_base::{FastHashMap, IrKind, Module};
use hi_cert::{CheckerMap, Claim, ReflCert};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{ModuleData, Term, TermKind, unit_type};
use hi_kernel::{decode_module_data, encode_module_data};
use object::elf;
use object::read::elf::{ElfFile, FileHeader as ElfFileHeader, SectionHeader as ElfSectionHeader};
use object::{Endian, File, Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::ManifestError;
use crate::evidence::{Validation, unpack_validation};
use crate::extract::{
    ArtifactFormat, ELF_BUILD_ID_SECTION, detect_format, extract_manifest_unchecked,
    strip_wasm_manifest, verify_build_id,
};
use crate::manifest::{
    Entry, KEY_SBOM, Manifest, chain_digest, decode_manifest, pipeline_certificate,
};
use crate::nogcrc::{verify_no_gc_rc, verify_no_gc_rc_strict};
use crate::provenance::verify_embedded_provenance;
use crate::strategy::check_strategy;

/// Known native backend pass names (matching the HILANG 529-pass registry).
const BACKEND_PASSES: &[&str] = &[
    "law-egraph",
    "speculate-pure",
    "licm",
    "dead-total-dce",
    "modref-precise",
    "alias-eliminate",
    "inline-budget",
    "superopt-block",
    "unroll-by-grade",
    "vectorize",
    "simd-synth",
    "branch-shape",
    "ct-branchless",
    "copy-elide",
    "reg-pressure",
    "pbqp-regalloc",
    "stack-color",
    "cold-layout",
    "region-arena",
    "region-reset-place",
    "region-transfer",
    "simd-lower",
    "linear-drop-verify",
    "region-reset-verify",
    "ownership-alignment-check",
    "no-implicit-reclaim-check",
    "evidence-inline",
    "exn-to-join",
    "io-syscall-lower",
    "session-lower",
    "handler-specialize",
    "unbox",
    "sentinel-repr",
    "tag-minimize",
    "no-alloc-verify",
    "ct-restrict",
    "cf-protect",
    "flow-check-ir",
    "size-budget",
    "wcet-report",
    "grade-propagate",
];

const GNU_PROPERTY_NOTE_NAME: &str = "GNU";
const NT_GNU_PROPERTY_TYPE_0: u32 = 5;
const GNU_PROPERTY_X86_FEATURE_1_AND: u32 = 0xc000_0002;
const GNU_PROPERTY_X86_FEATURE_1_IBT: u32 = 1;
const GNU_PROPERTY_X86_FEATURE_1_SHSTK: u32 = 2;

#[inline]
fn is_known_backend_pass(name: &str) -> bool {
    BACKEND_PASSES.contains(&name)
}

/// Release-grade strictness options for [`verify_artifact`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Expected source content digest; when `Some`, `manifest.source` must match.
    pub source: Option<Hash>,
    /// Rejects unverified passes, `changes_refused > 0`, missing
    /// `.note.gnu.build-id` on linked ELF executables, stripped ELFs lacking
    /// `.symtab` without machine code binding, and non-`"proved"`
    /// `machine_validation` status or absent `STAGE_ENCODE` proofs.
    pub strict: bool,
    /// Rejects artifacts lacking a valid embedded SLSA v1.1 provenance statement.
    pub require_provenance: bool,
    /// Rejects artifacts where `machine_validation` is not `"proved"`, where
    /// zero verified `STAGE_ENCODE` proof claims exist, or where any backend
    /// claim fell back to L1 structural `"decoded"`.
    pub require_machine_proof: bool,
}

/// Deterministic report summarizing every independent verification check run on
/// an artifact.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    pub valid: bool,
    pub checks: Vec<String>,
    pub failures: Vec<String>,
    pub manifest_hash: Hash,
    pub source: Hash,
    pub target: String,
    pub pass_count: usize,
    pub backend_cert_count: usize,
}

impl VerifyReport {
    fn record<T, E: std::fmt::Display>(
        &mut self,
        name: impl Into<String>,
        res: Result<T, E>,
    ) -> bool {
        let name = name.into();
        match res {
            Ok(_) => {
                self.checks.push(name);
                true
            }
            Err(err) => {
                self.failures.push(format!("{name}: {err}"));
                false
            }
        }
    }

    /// Converts a failing report into `Err(ManifestError::Verification(..))`.
    pub fn into_result(self) -> Result<Self, ManifestError> {
        if self.valid {
            Ok(self)
        } else {
            Err(ManifestError::Verification(self.failures.join("; ")))
        }
    }
}

/// Extracts, decodes, unpacks, and independently verifies an ELF or Wasm
/// artifact against `opts` and external `checkers`.
///
/// Structural extraction, canonical CBOR decoding, and FastCDC+Zstd unpacking
/// failures return `Err(ManifestError)`. All cryptographic, kernel, pass,
/// provenance, strict-policy, Axiom A13, and code-binding checks are recorded
/// deterministically in the returned [`VerifyReport`] (`report.valid == report.failures.is_empty()`).
pub fn verify_artifact(
    artifact_bytes: &[u8],
    opts: &VerifyOptions,
    checkers: &CheckerMap,
) -> Result<VerifyReport, ManifestError> {
    let (_, report) = verify_artifact_with_manifest(artifact_bytes, opts, checkers)?;
    Ok(report)
}

/// Same as [`verify_artifact`], additionally returning the decoded [`Manifest`].
pub fn verify_artifact_with_manifest(
    artifact_bytes: &[u8],
    opts: &VerifyOptions,
    checkers: &CheckerMap,
) -> Result<(Manifest, VerifyReport), ManifestError> {
    // 1. Extract manifest + verify `.note.gnu.build-id`.
    let extracted = extract_manifest_unchecked(artifact_bytes)?;
    let manifest_hash = Hash::bytes(&extracted.raw);

    let mut report = VerifyReport {
        manifest_hash,
        ..VerifyReport::default()
    };
    report.checks.push("extract".to_owned());

    let is_linked_elf_exe = is_linked_elf_executable(artifact_bytes);
    if extracted.build_id.is_some() {
        report.record("build-id", verify_build_id(&extracted));
    } else if opts.strict && is_linked_elf_exe {
        report.record::<(), _>(
            "build-id",
            Err(ManifestError::MissingSection {
                section: ELF_BUILD_ID_SECTION.to_owned(),
            }),
        );
    }

    // 2. Decode manifest + unpack FastCDC+zstd Validation evidence.
    let manifest = decode_manifest(&extracted.raw)?;
    report.checks.push("decode".to_owned());

    if manifest.extra.contains_key(KEY_SBOM) {
        report.record("sbom", manifest.sbom());
    }

    let validation = unpack_validation(&manifest.validation)?;
    report.checks.push("unpack-evidence".to_owned());

    report.source = manifest.source;
    report.target = manifest.target.clone();
    report.pass_count = validation.entries.len();
    report.backend_cert_count = validation.backend.len();

    // 3. Verify source hash (if provided) and SLSA provenance (if present or required).
    if let Some(expected_source) = opts.source {
        let res = if manifest.source == expected_source {
            Ok(())
        } else {
            Err(format!(
                "manifest source {} does not match expected {}",
                manifest.source, expected_source
            ))
        };
        report.record("source-hash", res);
    }

    if opts.require_provenance && manifest.provenance.is_none() {
        report.record::<(), _>(
            "provenance-required",
            Err("strict verification requires SLSA v1.1 provenance"),
        );
    }
    if let Some(prov_bytes) = &manifest.provenance {
        report.record(
            "provenance",
            verify_embedded_provenance(prov_bytes, manifest.source),
        );
    }

    // 4. Verify core hash + replay full `hi_kernel::check` admission on `validation.core`.
    let core_actual_hash = Hash::bytes(&validation.core);
    if core_actual_hash != manifest.core {
        report.record::<(), _>(
            "core-hash",
            Err("CORE module does not match the manifest's core hash"),
        );
    } else {
        report.checks.push("core-hash".to_owned());
        let core_module = Module {
            ir: IrKind::Core,
            data: validation.core.clone(),
            hash: manifest.core,
        };
        report.record("core-kernel", hi_kernel::check(&core_module));
    }

    if core_actual_hash != validation.start {
        report.record::<(), _>(
            "chain-start",
            Err("first pass input is not the CORE module"),
        );
    } else {
        report.checks.push("chain-start".to_owned());
    }

    // 5. Replay all `validation.entries` in pipeline order, verifying backend
    //    `ReflCert`s in parallel via `rayon` with deterministic reporting.
    let verified_backend = verify_entries(&manifest, &validation, opts, checkers, &mut report);

    let verified_encode_proof_count: usize = verified_backend
        .iter()
        .filter_map(|&idx| validation.backend.get(idx))
        .flat_map(|bc| bc.claims.iter())
        .filter(|claim| {
            claim.relation == "machine-value-graph" || claim.relation == "wasm-validated"
        })
        .count();

    // 7. Enforce strict & require_machine_proof policies.
    if opts.strict {
        if manifest.pass_unverified > 0 {
            report.record::<(), _>(
                "strict-no-unverified-passes",
                Err(format!(
                    "manifest reports {} unverified passes",
                    manifest.pass_unverified
                )),
            );
        }
        let refused = manifest.changes_refused();
        if refused > 0 {
            report.record::<(), _>(
                "strict-no-refused-changes",
                Err(format!(
                    "{refused} optimization changes were refused without proof"
                )),
            );
        }
    }

    let enforce_machine_proof =
        opts.require_machine_proof || (opts.strict && manifest.emit != "llvm");
    if enforce_machine_proof {
        if manifest.machine_validation.as_deref() != Some("proved") {
            let actual = manifest
                .machine_validation
                .as_deref()
                .unwrap_or("<missing>");
            report.record::<(), _>(
                "strict-machine-validation",
                Err(format!(
                    "machine validation status must be \"proved\", got {actual:?}"
                )),
            );
        }
        if verified_encode_proof_count == 0 {
            report.record::<(), _>(
                "strict-machine-proof",
                Err("artifact has zero verified STAGE_ENCODE proof claims (machine-value-graph or wasm-validated)"),
            );
        }
    }

    if opts.require_machine_proof {
        for bc in &validation.backend {
            for claim in &bc.claims {
                if claim.relation == "decoded" {
                    report.record::<(), _>(
                        "strict-machine-proof",
                        Err(format!(
                            "pass {} fell back to structural decoded claim instead of machine-value-graph",
                            bc.pass
                        )),
                    );
                }
            }
        }
    }

    // 6. Recompute `chain_digest` & translation-validation seal.
    let chain_res = chain_digest(&validation.entries).and_then(|chain| {
        if chain != manifest.certificate_chain {
            Err(ManifestError::Verification(
                "recomputed chain digest differs from certificate_chain".into(),
            ))
        } else {
            Ok(chain)
        }
    });
    match chain_res {
        Ok(chain) => {
            report.checks.push("certificate-chain".to_owned());
            let load = |h: Hash| validation.payloads.get(&h).map(Vec::as_slice);
            let refl = pipeline_certificate(
                manifest.source,
                validation.start,
                manifest.final_hash,
                chain,
                &validation.entries,
            );
            let tv_res = refl
                .verify_uncached(load, Some(checkers))
                .map_err(ManifestError::from)
                .and_then(|()| {
                    let digest = refl.hash();
                    if digest != manifest.translation_validation {
                        Err(ManifestError::Verification(
                            "recomputed translation-validation certificate differs from translation_validation".into(),
                        ))
                    } else {
                        Ok(())
                    }
                });
            report.record("translation-validation", tv_res);
        }
        Err(err) => {
            report.record::<(), _>("certificate-chain", Err(err));
        }
    }

    // 8. Run cryptographic executable code binding and Axiom A13 No-GC/No-RC audit.
    let code_binding_ok = report.record(
        "artifact-code-binding",
        verify_artifact_code(artifact_bytes, &manifest, &validation, opts.strict),
    );
    let code_bound_by_machine_proof = code_binding_ok && verified_encode_proof_count > 0;
    let nogcrc_res = if opts.strict {
        verify_no_gc_rc_strict(artifact_bytes, code_bound_by_machine_proof)
    } else {
        verify_no_gc_rc(artifact_bytes)
    };
    report.record("no-gc-rc", nogcrc_res);

    report.valid = report.failures.is_empty();
    Ok((manifest, report))
}

fn is_linked_elf_executable(artifact: &[u8]) -> bool {
    if detect_format(artifact) != Some(ArtifactFormat::Elf) {
        return false;
    }
    match File::parse(artifact) {
        Ok(File::Elf64(elf_file)) => {
            let e_type = elf_file.elf_header().e_type(elf_file.endian());
            e_type == elf::ET_EXEC || e_type == elf::ET_DYN
        }
        Ok(File::Elf32(elf_file)) => {
            let e_type = elf_file.elf_header().e_type(elf_file.endian());
            e_type == elf::ET_EXEC || e_type == elf::ET_DYN
        }
        _ => false,
    }
}

fn verify_entries(
    manifest: &Manifest,
    validation: &Validation,
    opts: &VerifyOptions,
    checkers: &CheckerMap,
    report: &mut VerifyReport,
) -> Vec<usize> {
    let mut modules: FastHashMap<Hash, &[u8]> =
        FastHashMap::with_capacity_and_hasher(validation.modules.len() + 1, Default::default());
    modules.insert(Hash::bytes(&validation.core), validation.core.as_slice());
    for (&h, data) in &validation.modules {
        modules.insert(h, data.as_slice());
    }

    let mut entry_names: Vec<String> = Vec::with_capacity(validation.entries.len());
    let mut entry_results: Vec<Result<(), ManifestError>> =
        Vec::with_capacity(validation.entries.len());
    let mut pending_backend: Vec<(usize, usize, &ReflCert)> = Vec::new();

    let mut prev = validation.start;
    let mut backend_cursor = 0usize;
    let mut registry = 0usize;
    let mut seen_backend = false;

    for (idx, entry) in validation.entries.iter().enumerate() {
        let mut name = format!("pass {idx} ({} {})", entry.status, entry.pass);
        let is_strategy = entry.relation == "validates";
        // Authoritative pass classification ONLY: never classify a CORE entry
        // as backend merely because `status == "unverified"` or `before != prev`.
        let is_backend =
            !is_strategy && (is_known_backend_pass(&entry.pass) || entry.relation == "backend");

        let mut res = if is_strategy {
            if seen_backend {
                Err(ManifestError::Verification(
                    "strategy entry cannot appear after backend passes".into(),
                ))
            } else if entry.before != prev || entry.after != prev {
                Err(ManifestError::Verification(
                    "strategy entry broke CORE hash continuity".into(),
                ))
            } else {
                chain_digest(&validation.entries[..registry])
                    .and_then(|basis| check_strategy(&entry.certificate, basis, &manifest.target))
                    .map(|_| ())
            }
        } else if is_backend {
            seen_backend = true;
            match prepare_backend_entry(entry, &validation.backend, &mut backend_cursor) {
                Ok(Some((bc_idx, refl))) => {
                    pending_backend.push((idx, bc_idx, refl));
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(err) => Err(err),
            }
        } else if seen_backend {
            Err(ManifestError::Verification(
                "CORE pass entry cannot appear after backend passes".into(),
            ))
        } else {
            let r = verify_core_entry(entry, prev, &modules);
            prev = entry.after;
            registry = idx + 1;
            r
        };

        if res.is_ok() && entry.status == "unverified" {
            name.push_str(" unverified: ");
            name.push_str(&entry.reason);
            if opts.strict {
                res = Err(ManifestError::Verification(format!(
                    "strict mode forbids unverified pass ({})",
                    entry.reason
                )));
            }
        }

        entry_names.push(name);
        entry_results.push(res);
    }

    // Verify all matched backend ReflCerts in parallel via `rayon` (uncached).
    let mut verified_backend = Vec::new();
    if !pending_backend.is_empty() {
        let load = |h: Hash| validation.payloads.get(&h).map(Vec::as_slice);
        let par_results: Vec<(usize, usize, Result<(), ManifestError>)> = pending_backend
            .par_iter()
            .map(|&(entry_idx, bc_idx, refl)| {
                let res = refl
                    .verify_uncached(load, Some(checkers))
                    .map_err(ManifestError::from);
                (entry_idx, bc_idx, res)
            })
            .collect();

        for (entry_idx, bc_idx, res) in par_results {
            if res.is_ok() {
                verified_backend.push(bc_idx);
            }
            entry_results[entry_idx] = res;
        }
    }

    // Record every pass outcome in exact deterministic pipeline order.
    for (name, res) in entry_names.into_iter().zip(entry_results) {
        report.record(name, res);
    }

    if prev != manifest.final_hash {
        report.record::<(), _>(
            "chain-end",
            Err("last pass output is not the manifest's final module"),
        );
    } else {
        report.checks.push("chain-end".to_owned());
    }

    let remaining_backend = validation.backend.len().saturating_sub(backend_cursor);
    if remaining_backend != 0 {
        report.record::<(), _>(
            "backend-certificates",
            Err(format!(
                "{remaining_backend} backend certificates belong to no chain entry"
            )),
        );
    } else {
        report.checks.push("backend-certificates".to_owned());
    }

    // Verify end-to-end linkage between CORE output (`manifest.final_hash`) and
    // backend `STAGE_BUILD` / `STAGE_ENCODE` claims when backend certs exist.
    if !validation.backend.is_empty() {
        report.record(
            "backend-linkage",
            verify_backend_linkage(manifest, validation, &modules),
        );
    }

    verified_backend
}

fn verify_backend_linkage(
    manifest: &Manifest,
    validation: &Validation,
    modules: &FastHashMap<Hash, &[u8]>,
) -> Result<(), ManifestError> {
    let mut build_before: Option<Hash> = None;
    let mut build_fn_payloads: Vec<&[u8]> = Vec::new();
    let mut prior_mir_outputs: HashSet<Hash> = HashSet::new();
    let mut has_prior_mir_stage = false;

    for bc in &validation.backend {
        for claim in &bc.claims {
            match claim.relation.as_str() {
                "reference-lowering" => {
                    if claim.before.is_zero() || claim.after.is_zero() {
                        return Err(ManifestError::Verification(
                            "STAGE_BUILD reference-lowering claim has zero before/after hash"
                                .into(),
                        ));
                    }
                    if let Some(prev_b) = build_before {
                        if prev_b != claim.before {
                            return Err(ManifestError::Verification(
                                "STAGE_BUILD reference-lowering claims disagree on CORE input hash"
                                    .into(),
                            ));
                        }
                    } else {
                        build_before = Some(claim.before);
                    }
                    if let Some(p) = validation.payloads.get(&claim.proof) {
                        build_fn_payloads.push(p.as_slice());
                    }
                    has_prior_mir_stage = true;
                    prior_mir_outputs.insert(claim.after);
                }
                "machine-value-graph" | "decoded" | "wasm-validated" => {}
                _ => {
                    if !claim.after.is_zero() {
                        prior_mir_outputs.insert(claim.after);
                    }
                    if matches!(
                        claim.relation.as_str(),
                        "equations"
                            | "checked"
                            | "value-graph"
                            | "block-order"
                            | "constant-result"
                            | "witness"
                    ) {
                        has_prior_mir_stage = true;
                    }
                }
            }
        }
    }

    // 1. Link CORE output (`manifest.final_hash`) to `STAGE_BUILD` (`reference-lowering`).
    if let Some(b_hash) = build_before
        && b_hash != manifest.final_hash
    {
        let Some(&final_core_bytes) = modules.get(&manifest.final_hash) else {
            return Err(ManifestError::Verification(
                "STAGE_BUILD input hash does not match manifest.final_hash and final CORE bytes are absent".into(),
            ));
        };
        let md = decode_module_data(final_core_bytes)?;
        // `hi-compiler::emit_native` runs `erase_capabilities` and (for separate
        // compilation) `mark_separate` on `md` right before hashing `core_hash`
        // for `STAGE_BUILD`. When neither transform applies, `b_hash` MUST equal
        // `manifest.final_hash` identically.
        let has_pre_build_transform = md.decls.iter().any(|d| {
            d.kind == "cap"
                || d.name.contains("::")
                || d.modifiers.iter().any(|m| m == "cap" || m == "extern")
                || d.params
                    .iter()
                    .any(|p| p.ty.as_deref().is_some_and(|t| t.kind == TermKind::Cap))
        });
        if !has_pre_build_transform {
            return Err(ManifestError::Verification(format!(
                "STAGE_BUILD input hash {b_hash} does not match CORE output final_hash {}",
                manifest.final_hash
            )));
        }
        // Even when capability erasure / separate-compilation marking ran,
        // confirm that at least one declared CORE function appears in the
        // `STAGE_BUILD` MIR payloads so certs cannot be transplanted from an
        // unrelated module.
        let core_fn_names: HashSet<&str> = md
            .decls
            .iter()
            .filter(|d| d.body.is_some())
            .map(|d| d.name.as_str())
            .collect();
        if !core_fn_names.is_empty() && !build_fn_payloads.is_empty() {
            let matched = build_fn_payloads.iter().any(|p| {
                std::str::from_utf8(p)
                    .ok()
                    .and_then(|s| s.lines().next())
                    .and_then(|hdr| {
                        hdr.strip_prefix("func ")
                            .or_else(|| hdr.strip_prefix("fn "))
                    })
                    .and_then(|rest| rest.split('(').next())
                    .map(|raw| raw.trim().trim_matches('"'))
                    .is_some_and(|fn_name| {
                        let base = fn_name.strip_suffix("$body").unwrap_or(fn_name);
                        core_fn_names.contains(base)
                            || core_fn_names.contains(fn_name)
                            || base == "main"
                            || base == "_start"
                    })
            });
            if !matched {
                return Err(ManifestError::Verification(
                    "STAGE_BUILD reference-lowering functions do not correspond to CORE module declarations".into(),
                ));
            }
        }
    }

    // 2. Link prior MIR/LIR pipeline stages to `STAGE_ENCODE` machine claims.
    for bc in &validation.backend {
        for claim in &bc.claims {
            match claim.relation.as_str() {
                "machine-value-graph" => {
                    if claim.before.is_zero() || claim.after.is_zero() {
                        return Err(ManifestError::Verification(format!(
                            "pass {}: machine-value-graph claim has zero before/after hash",
                            bc.pass
                        )));
                    }
                    if has_prior_mir_stage && !prior_mir_outputs.contains(&claim.before) {
                        return Err(ManifestError::Verification(format!(
                            "pass {}: machine-value-graph input {} is not linked to any verified MIR/LIR stage output",
                            bc.pass, claim.before
                        )));
                    }
                }
                "decoded" if claim.after.is_zero() => {
                    return Err(ManifestError::Verification(format!(
                        "pass {}: decoded claim has zero machine-code after hash",
                        bc.pass
                    )));
                }
                "wasm-validated" if claim.after.is_zero() || claim.proof.is_zero() => {
                    return Err(ManifestError::Verification(format!(
                        "pass {}: wasm-validated claim has zero after/proof hash",
                        bc.pass
                    )));
                }
                _ => {}
            }
        }
    }

    Ok(())
}

fn prepare_backend_entry<'a>(
    entry: &Entry,
    backend_certs: &'a [ReflCert],
    cursor: &mut usize,
) -> Result<Option<(usize, &'a ReflCert)>, ManifestError> {
    match entry.status.as_str() {
        "declined" | "unverified" => {
            if entry.is_certified() || entry.reason.is_empty() {
                return Err(ManifestError::Verification(
                    "an uncertified backend pass must give a reason and no certificate".into(),
                ));
            }
            Ok(None)
        }
        "transformed" | "checked" => {
            if entry.relation != "backend" {
                return Err(ManifestError::Verification(format!(
                    "backend pass relation {:?}",
                    entry.relation
                )));
            }
            entry.check_certificate()?;
            let bc_idx = *cursor;
            let Some(refl) = backend_certs.get(bc_idx) else {
                return Err(ManifestError::Verification(
                    "no backend validation certificate".into(),
                ));
            };
            *cursor += 1;
            if refl.pass != entry.pass
                || refl.before_ir != entry.before
                || refl.after_ir != entry.after
                || refl.hash() != entry.artifact
            {
                return Err(ManifestError::Verification(
                    "backend validation certificate does not match its entry".into(),
                ));
            }
            Ok(Some((bc_idx, refl)))
        }
        other => Err(ManifestError::Verification(format!(
            "status {other:?} is not a backend pass status"
        ))),
    }
}

fn verify_core_entry(
    entry: &Entry,
    prev: Hash,
    modules: &FastHashMap<Hash, &[u8]>,
) -> Result<(), ManifestError> {
    if entry.before != prev {
        return Err(ManifestError::Verification(
            "does not consume the previous pass's output".into(),
        ));
    }
    match entry.status.as_str() {
        "declined" => {
            if entry.after != entry.before || entry.is_certified() {
                return Err(ManifestError::Verification(
                    "a declined pass changed or certified the module".into(),
                ));
            }
            return Ok(());
        }
        "transformed" | "checked" | "domain" => {}
        other => {
            return Err(ManifestError::Verification(format!(
                "status {other:?} is not a CORE pass status"
            )));
        }
    }

    entry.check_certificate()?;

    let Some(&before) = modules.get(&entry.before) else {
        return Err(ManifestError::Verification(
            "input module is not in the manifest".into(),
        ));
    };
    let Some(&after) = modules.get(&entry.after) else {
        return Err(ManifestError::Verification(
            "output module is not in the manifest".into(),
        ));
    };

    match entry.relation.as_str() {
        "identity" => {
            if before != after {
                return Err(ManifestError::Verification(
                    "identity: the output differs from the input".into(),
                ));
            }
            Ok(())
        }
        "kernel-readmitted" => {
            let after_mod = Module {
                ir: IrKind::Core,
                data: after.to_vec(),
                hash: entry.after,
            };
            hi_kernel::check(&after_mod).map_err(|e| {
                ManifestError::Verification(format!("kernel re-admission: {e}"))
            })
        }
        "proof-erased" => {
            let before_mod = Module {
                ir: IrKind::Core,
                data: before.to_vec(),
                hash: entry.before,
            };
            hi_kernel::check(&before_mod).map_err(|e| {
                ManifestError::Verification(format!(
                    "proof erasure: the input is not admitted: {e}"
                ))
            })?;
            let md = decode_module_data(before)?;
            let erased = erase_proofs_kernel(md);
            let encoded = encode_module_data(&erased);
            if encoded.as_slice() != after {
                return Err(ManifestError::Verification(
                    "proof erasure: the output is not the input with its proofs erased".into(),
                ));
            }
            Ok(())
        }
        other => Err(ManifestError::Verification(format!(
            "no checker for relation {other:?}"
        ))),
    }
}

/// Deterministic proof erasure over `hi_kernel::ast::ModuleData` (mirrors
/// `hi_core::lowering::erase_proofs` without depending on `hi-core`).
fn erase_proofs_kernel(mut md: ModuleData) -> ModuleData {
    let mut erased = 0usize;
    for decl in &mut md.decls {
        if let Some(body) = decl.body.as_deref_mut() {
            erase_term_in_place(body, &mut erased);
        }
        if decl.proof.take().is_some() {
            erased += 1;
        }
        if decl.decrease_proof.take().is_some() {
            erased += 1;
        }
    }
    md.proofs_erased += erased as u64;
    md
}

fn erase_term_in_place(term: &mut Term, count: &mut usize) {
    if matches!(term.kind, TermKind::Proof | TermKind::Assume) {
        *count += 1;
        *term = Term {
            id: term.id,
            span: term.span,
            kind: TermKind::Unit,
            ty: Some(Box::new(unit_type())),
            ..Term::default()
        };
        return;
    }
    term.proof = None;
    for arg in &mut term.args {
        erase_term_in_place(arg, count);
    }
    for bind in &mut term.binds {
        if let Some(bt) = bind.ty.as_deref_mut() {
            erase_term_in_place(bt, count);
        }
    }
    for case in &mut term.cases {
        if let Some(body) = case.body.as_deref_mut() {
            erase_term_in_place(body, count);
        }
    }
}

// ============================================================================
// Cryptographic Executable Code Binding (ELF & Wasm)
// ============================================================================

/// Verifies cryptographic executable code binding between the artifact binary
/// and the manifest + validation evidence:
/// - **ELF**:
///   - Verifies `e_machine` matches `manifest.target`.
///   - Verifies `.note.gnu.property` CET flags (`IBT` / `SHSTK`) match
///     `manifest.target_cpu` on x86-64 ELF executables when requested.
///   - Verifies non-empty executable section(s) and optional recorded
///     `text_digest` / `code_digest` in `manifest.extra`.
///   - Binds every `STAGE_ENCODE` (`machine-value-graph` / `decoded`) claim to
///     actual `.symtab` executable function bytes (with exact ISA relocation
///     masking for linked `ET_EXEC` / `ET_DYN` ELFs).
/// - **Wasm**:
///   - Verifies target consistency (`wasm*`) and unconditionally requires
///     `Hash::bytes(&strip_wasm_manifest(artifact))` to match a verified
///     `STAGE_ENCODE` `"wasm-validated"` claim and payload.
pub fn verify_artifact_code(
    artifact: &[u8],
    manifest: &Manifest,
    validation: &Validation,
    strict: bool,
) -> Result<(), ManifestError> {
    match detect_format(artifact) {
        Some(ArtifactFormat::Elf) => {
            let file =
                File::parse(artifact).map_err(|e| ManifestError::InvalidElf(e.to_string()))?;
            match file {
                File::Elf64(elf_file) => {
                    verify_elf_code_binding(&elf_file, manifest, validation, strict, 8)
                }
                File::Elf32(elf_file) => {
                    verify_elf_code_binding(&elf_file, manifest, validation, strict, 4)
                }
                _ => Err(ManifestError::UnsupportedFormat),
            }
        }
        Some(ArtifactFormat::Wasm) => verify_wasm_code_binding(artifact, manifest, validation),
        None => Err(ManifestError::UnsupportedFormat),
    }
}

fn verify_wasm_code_binding(
    artifact: &[u8],
    manifest: &Manifest,
    validation: &Validation,
) -> Result<(), ManifestError> {
    if !manifest.target.is_empty() && !manifest.target.starts_with("wasm") {
        return Err(ManifestError::CodeBinding(format!(
            "Wasm artifact carries non-Wasm manifest target {:?}",
            manifest.target
        )));
    }
    let stripped = strip_wasm_manifest(artifact)?;
    let want_hash = Hash::bytes(&stripped);

    let has_matching_claim = validation.backend.iter().any(|bc| {
        bc.claims.iter().any(|claim| {
            claim.relation == "wasm-validated"
                && claim.proof == want_hash
                && (claim.after.is_zero() || claim.after == want_hash)
        })
    });
    if !has_matching_claim {
        return Err(ManifestError::CodeBinding(
            "Wasm binary code does not match any verified STAGE_ENCODE wasm-validated claim".into(),
        ));
    }

    let Some(certified_bytes) = validation.payloads.get(&want_hash) else {
        return Err(ManifestError::CodeBinding(
            "certified wasm-validated payload missing from validation evidence".into(),
        ));
    };
    if certified_bytes.as_slice() != stripped.as_slice() {
        return Err(ManifestError::CodeBinding(
            "stripped Wasm binary bytes differ from certified wasm-validated payload".into(),
        ));
    }

    Ok(())
}

fn expected_elf_machine(target: &str) -> Result<elf::Machine, ManifestError> {
    let lower = target.to_ascii_lowercase();
    if lower.starts_with("x86_64") || lower.starts_with("x86-64") {
        Ok(elf::EM_X86_64)
    } else if lower.starts_with("aarch64") || lower.starts_with("arm64") {
        Ok(elf::EM_AARCH64)
    } else if lower.starts_with("riscv64") || lower.starts_with("riscv") {
        Ok(elf::EM_RISCV)
    } else if lower.starts_with("bpf") {
        Ok(elf::EM_BPF)
    } else {
        Err(ManifestError::CodeBinding(format!(
            "ELF artifact has unsupported or non-ELF manifest target {target:?}"
        )))
    }
}

/// Parses requested x86-64 CET features `(want_ibt, want_shstk)` from either
/// `Features::to_string()` (`"popcnt,ibt,shstk"`) or `--target-cpu` specs
/// (`"x86-64-v3,+ibt,+shstk"` / `"x86-64+ibt"`).
fn requested_cet_features(target_cpu: &str) -> (bool, bool) {
    let mut ibt = false;
    let mut shstk = false;
    for part in target_cpu.split(',') {
        let p = part.trim().to_ascii_lowercase();
        if p.is_empty() {
            continue;
        }
        if p == "ibt" {
            ibt = true;
            continue;
        }
        if p == "shstk" {
            shstk = true;
            continue;
        }
        // Scan `+feat` / `-feat` edits inside the token (supports both `,+ibt`
        // and `x86-64+ibt+shstk`).
        let bytes = p.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'+' || bytes[i] == b'-' {
                let enable = bytes[i] == b'+';
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'+' && bytes[end] != b'-' {
                    end += 1;
                }
                match &p[start..end] {
                    "ibt" => ibt = enable,
                    "shstk" => shstk = enable,
                    _ => {}
                }
                i = end;
            } else {
                i += 1;
            }
        }
    }
    (ibt, shstk)
}

fn parse_gnu_property_x86_feature_1<E: Endian>(
    data: &[u8],
    endian: E,
    word_align: usize,
) -> Result<u32, ManifestError> {
    let mut pos = 0usize;
    let mut feature_1 = 0u32;
    let mut found_note = false;

    while pos + 12 <= data.len() {
        let namesz = endian.read_u32([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        let descsz = endian.read_u32([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        let note_type =
            endian.read_u32([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);

        let name_padded = (namesz + 3) & !3;
        let desc_padded = (descsz + (word_align - 1)) & !(word_align - 1);
        let name_start = pos + 12;
        let desc_start = name_start.saturating_add(name_padded);
        let desc_end = desc_start.saturating_add(descsz);
        if desc_end > data.len() {
            return Err(ManifestError::CodeBinding(
                "truncated .note.gnu.property ELF note".into(),
            ));
        }

        if namesz > 0 && data[name_start + namesz - 1] == 0 {
            let name = std::str::from_utf8(&data[name_start..name_start + namesz - 1]).ok();
            if name == Some(GNU_PROPERTY_NOTE_NAME) && note_type == NT_GNU_PROPERTY_TYPE_0 {
                found_note = true;
                let desc = &data[desc_start..desc_end];
                let mut off = 0usize;
                while off + 8 <= desc.len() {
                    let pr_type = endian
                        .read_u32([desc[off], desc[off + 1], desc[off + 2], desc[off + 3]]);
                    let pr_datasz = endian.read_u32([
                        desc[off + 4],
                        desc[off + 5],
                        desc[off + 6],
                        desc[off + 7],
                    ]) as usize;
                    let val_start = off + 8;
                    let val_end = val_start.saturating_add(pr_datasz);
                    if val_end > desc.len() {
                        return Err(ManifestError::CodeBinding(
                            "truncated property entry in .note.gnu.property".into(),
                        ));
                    }
                    if pr_type == GNU_PROPERTY_X86_FEATURE_1_AND && pr_datasz == 4 {
                        feature_1 |= endian.read_u32([
                            desc[val_start],
                            desc[val_start + 1],
                            desc[val_start + 2],
                            desc[val_start + 3],
                        ]);
                    }
                    let step = (8 + pr_datasz + (word_align - 1)) & !(word_align - 1);
                    if step == 0 {
                        break;
                    }
                    off = off.saturating_add(step);
                }
            }
        }
        let next = desc_start.saturating_add(desc_padded);
        if next <= pos {
            break;
        }
        pos = next;
    }

    if !found_note {
        return Err(ManifestError::CodeBinding(
            ".note.gnu.property missing GNU NT_GNU_PROPERTY_TYPE_0 note".into(),
        ));
    }
    Ok(feature_1)
}

struct ElfFuncSlice<'a> {
    vaddr: u64,
    bytes: &'a [u8],
    hash: Hash,
}

struct ElfAddrMap {
    func_addrs: HashSet<u64>,
    data_ranges: Vec<(u64, u64)>,
}

impl ElfAddrMap {
    fn is_valid_reloc_target(&self, addr: u64, fn_start: u64, fn_end: u64) -> bool {
        // Must target outside this function (intra-function branches are never
        // linker-relocated).
        if addr >= fn_start && addr < fn_end {
            return false;
        }
        if self.func_addrs.contains(&addr) {
            return true;
        }
        self.data_ranges
            .iter()
            .any(|&(lo, hi)| addr >= lo && addr < hi)
    }

    fn is_valid_data_target(&self, addr: u64) -> bool {
        self.data_ranges
            .iter()
            .any(|&(lo, hi)| addr >= lo && addr < hi)
    }
}

fn verify_elf_code_binding<'data, Elf>(
    elf_file: &ElfFile<'data, Elf>,
    manifest: &Manifest,
    validation: &Validation,
    strict: bool,
    word_align: usize,
) -> Result<(), ManifestError>
where
    Elf: ElfFileHeader,
{
    let endian = elf_file.endian();
    let e_machine = elf_file.elf_header().e_machine(endian);
    let e_type = elf_file.elf_header().e_type(endian);

    // 1. Verify e_machine matches manifest.target.
    if !manifest.target.is_empty() {
        let want_machine = expected_elf_machine(&manifest.target)?;
        if e_machine != want_machine {
            return Err(ManifestError::CodeBinding(format!(
                "ELF e_machine {} does not match manifest target {:?} (expected {})",
                e_machine.0, manifest.target, want_machine.0
            )));
        }
    }

    // 2. Verify x86-64 CET `.note.gnu.property` flags match `manifest.target_cpu`.
    //    Always enforced on native HILANG builds and on ALL builds under `strict`;
    //    in non-strict `--backend=llvm` builds, external `llc` does not synthesize
    //    `.note.gnu.property` from host-default `native` CPU flags.
    let is_linked_exe = e_type == elf::ET_EXEC || e_type == elf::ET_DYN;
    if e_machine == elf::EM_X86_64 && is_linked_exe && (strict || manifest.backend != "llvm") {
        let (want_ibt, want_shstk) = requested_cet_features(&manifest.target_cpu);
        if want_ibt || want_shstk {
            let prop_sec = elf_file.section_by_name(".note.gnu.property").ok_or_else(|| {
                ManifestError::CodeBinding(
                    "x86-64 ELF executable requests CET (+ibt/+shstk) but lacks .note.gnu.property"
                        .into(),
                )
            })?;
            let prop_data = prop_sec
                .data()
                .map_err(|e| ManifestError::InvalidElf(format!(".note.gnu.property: {e}")))?;
            let cet_flags = parse_gnu_property_x86_feature_1(prop_data, endian, word_align)?;
            if want_ibt && (cet_flags & GNU_PROPERTY_X86_FEATURE_1_IBT) == 0 {
                return Err(ManifestError::CodeBinding(
                    "x86-64 ELF .note.gnu.property missing GNU_PROPERTY_X86_FEATURE_1_IBT flag"
                        .into(),
                ));
            }
            if want_shstk && (cet_flags & GNU_PROPERTY_X86_FEATURE_1_SHSTK) == 0 {
                return Err(ManifestError::CodeBinding(
                    "x86-64 ELF .note.gnu.property missing GNU_PROPERTY_X86_FEATURE_1_SHSTK flag"
                        .into(),
                ));
            }
        }
    }

    // 3. Collect all non-empty executable sections (`.text`, eBPF `"xdp"`, etc.).
    let mut exec_sections: Vec<(object::SectionIndex, u64, &'data [u8])> = Vec::new();
    let mut primary_text: Option<&'data [u8]> = None;
    let mut data_ranges: Vec<(u64, u64)> = Vec::new();

    for sec in elf_file.sections() {
        let sh_flags: u64 = sec.elf_section_header().sh_flags(endian).0;
        let is_exec = (sh_flags & elf::SHF_EXECINSTR.0) != 0
            || sec.kind() == SectionKind::Text
            || sec.name().ok() == Some(".text");
        if is_exec && sec.size() > 0 {
            let bytes = sec
                .data()
                .map_err(|e| ManifestError::InvalidElf(format!("executable section: {e}")))?;
            if sec.name().ok() == Some(".text") {
                primary_text = Some(bytes);
            }
            exec_sections.push((sec.index(), sec.address(), bytes));
        } else if (sh_flags & elf::SHF_ALLOC.0) != 0 && sec.size() > 0 {
            let lo = sec.address();
            if let Some(hi) = lo.checked_add(sec.size()) {
                data_ranges.push((lo, hi));
            }
        }
    }

    if exec_sections.is_empty() {
        return Err(ManifestError::CodeBinding(
            "ELF artifact has no non-empty executable .text section".into(),
        ));
    }

    // Check optional canonical section digest recorded in manifest.extra.
    for key in ["text_digest", "code_digest"] {
        if let Some(CborValue::Bytes(expected)) = manifest.extra.get(key) {
            if expected.len() != 32 {
                return Err(ManifestError::CodeBinding(format!(
                    "manifest {key} must be 32 bytes"
                )));
            }
            let text_bytes = primary_text.unwrap_or(exec_sections[0].2);
            let actual = Hash::bytes(text_bytes);
            if actual.as_bytes() != expected.as_slice() {
                return Err(ManifestError::CodeBinding(format!(
                    "ELF executable section digest {actual} does not match manifest {key}"
                )));
            }
        }
    }

    // 4. Collect deduplicated STAGE_ENCODE machine claims (`machine-value-graph` / `decoded`).
    let mut seen_claims: HashSet<(&str, Hash, Hash)> = HashSet::new();
    let mut encode_claims: Vec<&Claim> = Vec::new();
    for bc in &validation.backend {
        for claim in &bc.claims {
            if (claim.relation == "machine-value-graph" || claim.relation == "decoded")
                && seen_claims.insert((claim.relation.as_str(), claim.after, claim.proof))
            {
                encode_claims.push(claim);
            }
        }
    }

    if encode_claims.is_empty() {
        if strict && manifest.emit != "llvm" {
            return Err(ManifestError::CodeBinding(
                "strict ELF verification requires STAGE_ENCODE claims binding executable code"
                    .into(),
            ));
        }
        return Ok(());
    }

    // 5. Extract all `.symtab` function slices in executable sections.
    let mut func_slices: Vec<ElfFuncSlice<'data>> = Vec::new();
    let mut func_addrs: HashSet<u64> = HashSet::new();
    let mut exact_hashes: HashSet<Hash> = HashSet::new();

    for &(_, _, sec_bytes) in &exec_sections {
        exact_hashes.insert(Hash::bytes(sec_bytes));
    }

    for sym in elf_file.symbols() {
        let Some(sec_idx) = sym.section_index() else {
            continue;
        };
        let Some(&(_, sec_addr, sec_bytes)) =
            exec_sections.iter().find(|&&(idx, _, _)| idx == sec_idx)
        else {
            continue;
        };
        if sym.kind() == SymbolKind::Text {
            func_addrs.insert(sym.address());
        }
        if sym.kind() != SymbolKind::Text || sym.size() == 0 {
            continue;
        }
        let Some(rel_off) = sym.address().checked_sub(sec_addr) else {
            continue;
        };
        let Ok(start) = usize::try_from(rel_off) else {
            continue;
        };
        let Ok(len) = usize::try_from(sym.size()) else {
            continue;
        };
        let Some(end) = start.checked_add(len) else {
            continue;
        };
        if end <= sec_bytes.len() {
            let slice = &sec_bytes[start..end];
            let h = Hash::bytes(slice);
            exact_hashes.insert(h);
            func_slices.push(ElfFuncSlice {
                vaddr: sym.address(),
                bytes: slice,
                hash: h,
            });
        }
    }

    if func_slices.is_empty() && strict {
        return Err(ManifestError::CodeBinding(
            "ELF artifact lacks .symtab function symbols required to bind certified machine code"
                .into(),
        ));
    }

    let addr_map = ElfAddrMap {
        func_addrs,
        data_ranges,
    };

    // 6. Bind every STAGE_ENCODE claim to actual ELF executable bytes.
    for claim in &encode_claims {
        if claim.after.is_zero() {
            return Err(ManifestError::CodeBinding(format!(
                "{} claim has zero machine-code digest",
                claim.relation
            )));
        }

        // Fast path: exact BLAKE2b-256 match against a `.symtab` function slice
        // (or executable section).
        if exact_hashes.contains(&claim.after) {
            continue;
        }

        // Linked-ELF relocation-masked path: recover pre-link bytes by zeroing
        // linker-patched PC-relative relocation immediates pointing to valid
        // defined ELF targets.
        let matched = if claim.relation == "decoded" {
            match_decoded_claim_with_reloc_mask(
                claim,
                validation,
                e_machine,
                &func_slices,
                &addr_map,
            )
        } else {
            match_mvg_claim_with_reloc_mask(claim.after, e_machine, &func_slices, &addr_map)
        };

        if !matched {
            return Err(ManifestError::CodeBinding(format!(
                "ELF executable code does not match certified {} claim digest {}",
                claim.relation, claim.after
            )));
        }
    }

    Ok(())
}

/// Matches a `"decoded"` claim (whose payload embeds the pre-link machine code)
/// against ELF function slices, allowing only valid linker-patched relocation
/// immediate bytes where the pre-link bytes were zero.
fn match_decoded_claim_with_reloc_mask(
    claim: &Claim,
    validation: &Validation,
    e_machine: elf::Machine,
    func_slices: &[ElfFuncSlice<'_>],
    addr_map: &ElfAddrMap,
) -> bool {
    let Some(payload) = validation.payloads.get(&claim.proof) else {
        return false;
    };
    let mut parts = payload.split(|&b| b == 0);
    let _target = parts.next();
    let Some(hex_bytes) = parts.next() else {
        return false;
    };
    let Ok(expected_code) = hex::decode(hex_bytes) else {
        return false;
    };
    if Hash::bytes(&expected_code) != claim.after {
        return false;
    }

    for slice in func_slices {
        if slice.bytes.len() != expected_code.len() {
            continue;
        }
        if slice.hash == claim.after {
            return true;
        }
        if match_hash_after_reloc_mask(claim.after, e_machine, slice, addr_map) {
            return true;
        }
    }
    false
}

fn match_mvg_claim_with_reloc_mask(
    expected_hash: Hash,
    e_machine: elf::Machine,
    func_slices: &[ElfFuncSlice<'_>],
    addr_map: &ElfAddrMap,
) -> bool {
    for slice in func_slices {
        if slice.hash == expected_hash {
            return true;
        }
        if match_hash_after_reloc_mask(expected_hash, e_machine, slice, addr_map) {
            return true;
        }
    }
    false
}

/// Candidate relocation site within a function slice that can be zero-masked
/// back to its pre-link encoding.
#[derive(Clone, Copy)]
enum RelocMaskSite {
    /// Zero 4-byte displacement at `offset..offset+4` (x86-64 `PC32` / `PLT32`).
    Zero4(usize),
    /// Bitwise-AND 32-bit little-endian instruction word at `offset` with `mask`
    /// (AArch64 `ADRP`/`ADD`/`BL`/`B`, RISC-V `AUIPC`/`ADDI`/`JALR`).
    MaskWord32(usize, u32),
    /// Paired 32-bit instruction words (e.g. AArch64 `ADRP`+`ADD` or RISC-V `AUIPC`+`ADDI`/`JALR`).
    MaskPair32(usize, u32, usize, u32),
}

impl RelocMaskSite {
    fn apply(&self, buf: &mut [u8]) {
        match *self {
            Self::Zero4(off) => {
                buf[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
            Self::MaskWord32(off, mask) => {
                let w = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                buf[off..off + 4].copy_from_slice(&(w & mask).to_le_bytes());
            }
            Self::MaskPair32(off0, mask0, off1, mask1) => {
                let w0 =
                    u32::from_le_bytes([buf[off0], buf[off0 + 1], buf[off0 + 2], buf[off0 + 3]]);
                let w1 =
                    u32::from_le_bytes([buf[off1], buf[off1 + 1], buf[off1 + 2], buf[off1 + 3]]);
                buf[off0..off0 + 4].copy_from_slice(&(w0 & mask0).to_le_bytes());
                buf[off1..off1 + 4].copy_from_slice(&(w1 & mask1).to_le_bytes());
            }
        }
    }
}

fn find_reloc_mask_sites(
    e_machine: elf::Machine,
    slice: &ElfFuncSlice<'_>,
    addr_map: &ElfAddrMap,
) -> Vec<RelocMaskSite> {
    let bytes = slice.bytes;
    let fn_start = slice.vaddr;
    let fn_end = fn_start.saturating_add(bytes.len() as u64);
    let mut sites = Vec::new();

    match e_machine {
        elf::EM_X86_64 => {
            // Exact relocation instruction encodings emitted by HILANG's x86-64
            // encoder:
            // 1. `0xE8 <disp32>` (call rel32) / `0xE9 <disp32>` (jmp rel32)
            // 2. `(0x48 | 0x4C) 0x8D <modrm with mod=00, rm=101> <disp32>` (lea r64, [rip+disp32])
            let mut i = 0usize;
            while i < bytes.len() {
                if (bytes[i] == 0xe8 || bytes[i] == 0xe9) && i + 5 <= bytes.len() {
                    let disp =
                        i32::from_le_bytes([bytes[i + 1], bytes[i + 2], bytes[i + 3], bytes[i + 4]]);
                    if disp != 0 {
                        let next_ip = fn_start.wrapping_add((i + 5) as u64);
                        let target = next_ip.wrapping_add(disp as i64 as u64);
                        if addr_map.is_valid_reloc_target(target, fn_start, fn_end) {
                            sites.push(RelocMaskSite::Zero4(i + 1));
                            i += 5;
                            continue;
                        }
                    }
                }
                if (bytes[i] == 0x48 || bytes[i] == 0x4c)
                    && i + 7 <= bytes.len()
                    && matches!(bytes[i + 1], 0x8d | 0x8b | 0x89)
                    && (bytes[i + 2] & 0xc7) == 0x05
                {
                    let disp =
                        i32::from_le_bytes([bytes[i + 3], bytes[i + 4], bytes[i + 5], bytes[i + 6]]);
                    if disp != 0 {
                        let next_ip = fn_start.wrapping_add((i + 7) as u64);
                        let target = next_ip.wrapping_add(disp as i64 as u64);
                        if addr_map.is_valid_reloc_target(target, fn_start, fn_end)
                            || addr_map.is_valid_data_target(target)
                        {
                            sites.push(RelocMaskSite::Zero4(i + 3));
                            i += 7;
                            continue;
                        }
                    }
                }
                i += 1;
            }
        }
        elf::EM_AARCH64 => {
            // Fixed 32-bit AArch64 instructions:
            // - `ADRP` + `ADD imm12` (data/func page + lo12)
            // - `BL`/`B` (imm26) targeting a defined external function symbol
            let mut off = 0usize;
            while off + 4 <= bytes.len() {
                let w = u32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                if (w & 0x9f00_0000) == 0x9000_0000 {
                    // ADRP Xd, page
                    if off + 8 <= bytes.len() {
                        let w2 = u32::from_le_bytes([
                            bytes[off + 4],
                            bytes[off + 5],
                            bytes[off + 6],
                            bytes[off + 7],
                        ]);
                        if (w2 & 0xffc0_0000) == 0x9100_0000 {
                            let pc_page = (fn_start.wrapping_add(off as u64)) & !0xfff;
                            let immlo = ((w >> 29) & 0x3) as i64;
                            let immhi = ((w >> 5) & 0x7_ffff) as i64;
                            let mut imm21 = (immhi << 2) | immlo;
                            if (imm21 & (1 << 20)) != 0 {
                                imm21 |= !((1 << 21) - 1);
                            }
                            let lo12 = ((w2 >> 10) & 0xfff) as u64;
                            let target = pc_page
                                .wrapping_add((imm21 << 12) as u64)
                                .wrapping_add(lo12);
                            if addr_map.is_valid_reloc_target(target, fn_start, fn_end)
                                || addr_map.is_valid_data_target(target)
                            {
                                sites.push(RelocMaskSite::MaskPair32(
                                    off,
                                    0x9f00_001f,
                                    off + 4,
                                    0xffc0_03ff,
                                ));
                                off += 8;
                                continue;
                            }
                        }
                    }
                } else if (w & 0x7c00_0000) == 0x1400_0000 {
                    // B / BL imm26
                    let mut imm26 = (w & 0x03ff_ffff) as i64;
                    if (imm26 & (1 << 25)) != 0 {
                        imm26 |= !((1 << 26) - 1);
                    }
                    if imm26 != 0 {
                        let target = fn_start
                            .wrapping_add(off as u64)
                            .wrapping_add((imm26 << 2) as u64);
                        if addr_map.is_valid_reloc_target(target, fn_start, fn_end) {
                            sites.push(RelocMaskSite::MaskWord32(off, 0xfc00_0000));
                        }
                    }
                }
                off += 4;
            }
        }
        elf::EM_RISCV => {
            // RISC-V 64 (RVC 16-bit + 32-bit instructions):
            // `AUIPC` (`opcode == 0x17`) + `ADDI` (`0x13`) / `JALR` (`0x67`)
            let mut off = 0usize;
            while off + 2 <= bytes.len() {
                let lo = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                if (lo & 0x3) != 0x3 {
                    off += 2;
                    continue;
                }
                if off + 4 > bytes.len() {
                    break;
                }
                let w = u32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                if (w & 0x7f) == 0x17 && off + 8 <= bytes.len() {
                    let w2 = u32::from_le_bytes([
                        bytes[off + 4],
                        bytes[off + 5],
                        bytes[off + 6],
                        bytes[off + 7],
                    ]);
                    let op2 = w2 & 0x7f;
                    if op2 == 0x13 || op2 == 0x67 {
                        let hi = (w & 0xffff_f000) as i32 as i64;
                        let lo12 = ((w2 as i32) >> 20) as i64;
                        let target = fn_start
                            .wrapping_add(off as u64)
                            .wrapping_add((hi + lo12) as u64);
                        if addr_map.is_valid_reloc_target(target, fn_start, fn_end)
                            || addr_map.is_valid_data_target(target)
                        {
                            sites.push(RelocMaskSite::MaskPair32(
                                off,
                                0x0000_0fff,
                                off + 4,
                                0x000f_ffff,
                            ));
                            off += 8;
                            continue;
                        }
                    }
                }
                off += 4;
            }
        }
        _ => {}
    }

    sites
}

fn match_hash_after_reloc_mask(
    expected_hash: Hash,
    e_machine: elf::Machine,
    slice: &ElfFuncSlice<'_>,
    addr_map: &ElfAddrMap,
) -> bool {
    let sites = find_reloc_mask_sites(e_machine, slice, addr_map);
    if sites.is_empty() {
        return false;
    }

    let mut buf = slice.bytes.to_vec();
    // 1. Try masking all candidate relocation sites at once (common case when
    //    every external call/data ref in the function was linker-relocated).
    for site in &sites {
        site.apply(&mut buf);
    }
    if Hash::bytes(&buf) == expected_hash {
        return true;
    }

    // 2. For functions mixing intra-module pre-resolved calls and linker-patched
    //    external relocations, test subsets (capped at 8 candidate sites so work
    //    is strictly bounded at <= 255 hashes and cryptographic preimage
    //    resistance remains 2^256).
    let n = sites.len().min(8);
    let total_masks = 1usize << n;
    for mask in 1..(total_masks - 1) {
        buf.copy_from_slice(slice.bytes);
        for (bit, site) in sites.iter().take(n).enumerate() {
            if (mask & (1 << bit)) != 0 {
                site.apply(&mut buf);
            }
        }
        if Hash::bytes(&buf) == expected_hash {
            return true;
        }
    }

    false
}
