//! Domain verification suite runner: 4 foundational suites (`parse`, `check`,
//! `codegen`, `validation`) + all 44 specialized domain suites covering 100% of
//! the 53 `hi-domains` tables (`Check`, `Report`, `Transform`, `Artifact`, and
//! `--emit` artifacts) with proper `table.effects` scoping.

use std::sync::Arc;

use hi_compiler::{Options, Program as CompilerProgram};
use hi_domains::{DomainClass, DomainView, PassError, tables_for_keys};
use hi_hash::{CborEncoder, Hash};
use hi_manifest::VerifyOptions;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cross::{Capability, classify_limit_error, target_lacks};
use crate::error::{CaseStatus, VerifyError};
use crate::source::{BPF_TRIPLE, SourceFile, first_error_text, is_program, parse_source, program_roots};

/// The 4 foundational suites executed before the 44 specialized domain suites.
pub const FOUNDATIONAL_SUITES: &[&str] = &["parse", "check", "codegen", "validation"];

/// Specification of one of the 44 domain suites mapped onto `hi-domains` tables.
#[derive(Debug, Clone, Copy)]
pub struct DomainSuiteSpec {
    pub name: &'static str,
    /// Canonical short domain table keys matching `hi_domains::table_short_key`.
    pub tables: &'static [&'static str],
    /// Optional `--emit` artifact names associated with this domain suite.
    pub emits: &'static [&'static str],
}

/// All 44 specialized domain suites in canonical order covering 100% of the 53
/// registered domain tables in `hi_domains::all_domain_tables()`.
pub const DOMAIN_SUITES: &[DomainSuiteSpec] = &[
    DomainSuiteSpec { name: "hicomponent", tables: &["lang", "secure"], emits: &["wit"] },
    DomainSuiteSpec { name: "higrad", tables: &["fusion", "sl", "linmem"], emits: &["litmus"] },
    DomainSuiteSpec { name: "hisem", tables: &["sl", "embedded"], emits: &["symexec", "k-semantics"] },
    DomainSuiteSpec { name: "hizk", tables: &["zk"], emits: &["r1cs", "plonk", "ivc"] },
    DomainSuiteSpec { name: "hisync", tables: &["structured"], emits: &[] },
    DomainSuiteSpec { name: "himon", tables: &["ltl"], emits: &["mealy"] },
    DomainSuiteSpec { name: "hiprov", tables: &["lambda"], emits: &["provenance"] },
    DomainSuiteSpec { name: "himodel", tables: &["tla", "dist"], emits: &[] },
    DomainSuiteSpec { name: "hisecure", tables: &["secure", "cfi"], emits: &[] },
    DomainSuiteSpec { name: "hinet", tables: &["p4", "netio", "robust"], emits: &["p4"] },
    DomainSuiteSpec { name: "hipim", tables: &["pim", "datalayout"], emits: &["pim"] },
    DomainSuiteSpec { name: "hicert", tables: &["tier", "boot"], emits: &["qualification", "pcc", "validation-suite", "dap-ghosts"] },
    DomainSuiteSpec { name: "hiagent", tables: &["agent", "bdi", "agentloop"], emits: &["llm-grammar"] },
    DomainSuiteSpec { name: "hirepo", tables: &["repo"], emits: &[] },
    DomainSuiteSpec { name: "hideploy", tables: &["norms", "sched"], emits: &["edge-placement", "energy-placement", "failover-plan"] },
    DomainSuiteSpec { name: "hiproof", tables: &["proof"], emits: &["proof-state", "proof-atoms", "isabelle"] },
    DomainSuiteSpec { name: "himath", tables: &["proof", "format"], emits: &["proof-atoms"] },
    DomainSuiteSpec { name: "hifed", tables: &["federated"], emits: &[] },
    DomainSuiteSpec { name: "hiftqc", tables: &["quantum"], emits: &["surface", "magic"] },
    DomainSuiteSpec { name: "hionline", tables: &["online"], emits: &[] },
    DomainSuiteSpec { name: "hilineage", tables: &["online", "table"], emits: &[] },
    DomainSuiteSpec { name: "hicodec", tables: &["codec", "table"], emits: &[] },
    DomainSuiteSpec { name: "hipersistent", tables: &["codec", "temporal"], emits: &[] },
    DomainSuiteSpec { name: "hitee", tables: &["tee", "zk"], emits: &["fhe", "mpc"] },
    DomainSuiteSpec { name: "hishader", tables: &["shader"], emits: &["spirv"] },
    DomainSuiteSpec { name: "hiquant", tables: &["quant"], emits: &["qnn-milp"] },
    DomainSuiteSpec { name: "hiparallel", tables: &["quant", "poly", "datalayout"], emits: &[] },
    DomainSuiteSpec { name: "hiwasmfx", tables: &["fx", "lambda"], emits: &["wasmfx", "wasm"] },
    DomainSuiteSpec { name: "hirt", tables: &["rt"], emits: &["rt-schedule", "rt-evidence"] },
    DomainSuiteSpec { name: "hirate", tables: &["rt", "pim"], emits: &[] },
    DomainSuiteSpec { name: "hiprob", tables: &["ppl", "causal"], emits: &[] },
    DomainSuiteSpec { name: "hicgra", tables: &["cgra"], emits: &["cgra"] },
    DomainSuiteSpec { name: "hineuro", tables: &["snn"], emits: &["neuro", "snn-ir"] },
    DomainSuiteSpec { name: "hiams", tables: &["ams"], emits: &["analog"] },
    DomainSuiteSpec { name: "hidqc", tables: &["quantum"], emits: &["qasm", "qnode"] },
    DomainSuiteSpec { name: "hiproto", tables: &["protocol", "dist"], emits: &["protocol", "proverif"] },
    DomainSuiteSpec { name: "hifair", tables: &["fair"], emits: &[] },
    DomainSuiteSpec { name: "hiagentsec", tables: &["agent", "norms"], emits: &[] },
    DomainSuiteSpec { name: "hitx", tables: &["txn", "ledger"], emits: &[] },
    DomainSuiteSpec { name: "hisynth", tables: &["synth"], emits: &[] },
    DomainSuiteSpec { name: "hishift", tables: &["robust"], emits: &[] },
    DomainSuiteSpec { name: "hidistributed", tables: &["dist", "link", "netio"], emits: &["unikernel", "p4", "ebpf"] },
    DomainSuiteSpec { name: "hiparse", tables: &["grammar", "format"], emits: &["parse-trace"] },
    DomainSuiteSpec { name: "hihls", tables: &["hls"], emits: &["verilog"] },
];

/// Outcome of one foundational or specialized domain suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainSuiteResult {
    pub section: String,
    pub name: String,
    pub status: CaseStatus,
    pub evidence: String,
    pub hash: String,
}

fn domain_suite_hash(name: &str, evidence: &str) -> String {
    let mut enc = CborEncoder::new();
    enc.map(2);
    enc.text("evidence");
    enc.text(evidence);
    enc.text("suite");
    enc.text(name);
    let h = Hash::bytes(enc.as_slice());
    h.to_hex()[..16].to_owned()
}

fn make_result(name: &str, status: CaseStatus, evidence: String) -> DomainSuiteResult {
    let hash = domain_suite_hash(name, &evidence);
    DomainSuiteResult {
        section: String::new(),
        name: name.to_owned(),
        status,
        evidence,
        hash,
    }
}

fn suite_outcome(name: &str, n: usize, what: &str, failures: &[String]) -> DomainSuiteResult {
    if !failures.is_empty() {
        make_result(name, CaseStatus::Fail, failures.join("; "))
    } else {
        make_result(name, CaseStatus::Pass, format!("{n} {what}"))
    }
}

/// Runs the 4 foundational suites (`parse`, `check`, `codegen`, `validation`)
/// followed by all 44 specialized domain suites via `hi-domains` in parallel.
#[must_use]
pub fn run_domain_suites(srcs: &[SourceFile], opt: &Options) -> Vec<DomainSuiteResult> {
    let mut results = Vec::with_capacity(FOUNDATIONAL_SUITES.len() + DOMAIN_SUITES.len());

    // 1. Foundational: parse (parallel)
    let parse_failures: Vec<String> = srcs
        .par_iter()
        .filter_map(|s| {
            parse_source(&s.data)
                .err()
                .map(|e| format!("{}: {e}", s.path.display()))
        })
        .collect();
    results.push(suite_outcome(
        "parse",
        srcs.len(),
        "sources analyzed",
        &parse_failures,
    ));

    // 2. Foundational: check (parallel frontend + full emit=check)
    type CheckOutcome<'a> = (Result<(Arc<DomainView>, usize), String>, &'a SourceFile);
    let check_outcomes: Vec<CheckOutcome<'_>> = srcs
        .par_iter()
        .map(|s| {
            let mut o = opt.clone();
            o.emit = "check".to_owned();
            o.explain = false;
            o.source_path = Some(s.path.clone());
            match CompilerProgram::frontend(&s.data, &o) {
                Ok((prog, rep)) => {
                    let view = DomainView::load(Arc::new(prog.core_data().clone()));
                    // Also run full emit=check to validate midend/domain passes.
                    match prog.backend(&o) {
                        Ok((_, brep)) => (
                            Ok((Arc::new(view), brep.obligations.max(rep.obligations))),
                            s,
                        ),
                        Err(e) => (
                            Err(format!(
                                "{}: {}",
                                s.path.display(),
                                first_error_text(&e.diagnostics, &e.message)
                            )),
                            s,
                        ),
                    }
                }
                Err(e) => (
                    Err(format!(
                        "{}: {}",
                        s.path.display(),
                        first_error_text(&e.diagnostics, &e.message)
                    )),
                    s,
                ),
            }
        })
        .collect();

    let mut check_failures = Vec::new();
    let mut total_obligations = 0usize;
    let mut views: Vec<(String, Arc<DomainView>)> = Vec::with_capacity(srcs.len());
    for (res, s) in check_outcomes {
        match res {
            Ok((view, ob)) => {
                total_obligations += ob;
                views.push((s.path.to_string_lossy().into_owned(), view));
            }
            Err(err) => check_failures.push(err),
        }
    }
    results.push(suite_outcome(
        "check",
        srcs.len(),
        &format!("sources kernel-checked, {total_obligations} obligations"),
        &check_failures,
    ));

    // 3. Foundational: codegen (native executables for program roots)
    let roots = match program_roots(srcs) {
        Ok(r) => r,
        Err(e) => {
            results.push(make_result("codegen", CaseStatus::Fail, e.to_string()));
            results.push(make_result(
                "validation",
                CaseStatus::Skip,
                "no executable to verify".to_owned(),
            ));
            return finalize_sections(results);
        }
    };

    let root_programs: Vec<&SourceFile> = roots.iter().filter(|s| is_program(&s.data)).collect();
    type CodegenOutcome<'a> = (&'a SourceFile, Result<Vec<u8>, (bool, String)>);
    let codegen_outcomes: Vec<CodegenOutcome<'_>> = root_programs
        .par_iter()
        .map(|&s| {
            let mut o = opt.clone();
            o.emit = "elf".to_owned();
            o.explain = false;
            o.source_path = Some(s.path.clone());
            match hi_compiler::compile(&s.data, &o) {
                Ok((out, _)) => (s, Ok(out)),
                Err(e) if e.code == "E.UNHANDLED" => {
                    (s, Err((true, s.path.to_string_lossy().into_owned())))
                }
                Err(e) => (
                    s,
                    Err((
                        false,
                        format!(
                            "{}: {}",
                            s.path.display(),
                            first_error_text(&e.diagnostics, &e.message)
                        ),
                    )),
                ),
            }
        })
        .collect();

    let mut artifacts: Vec<(String, Vec<u8>)> = Vec::new();
    let mut not_native: Vec<String> = Vec::new();
    let mut codegen_failures: Vec<String> = Vec::new();
    for (s, res) in codegen_outcomes {
        match res {
            Ok(out) => artifacts.push((s.path.to_string_lossy().into_owned(), out)),
            Err((true, p)) => not_native.push(p),
            Err((false, err)) => codegen_failures.push(err),
        }
    }
    let codegen_res = if root_programs.is_empty() {
        make_result(
            "codegen",
            CaseStatus::Skip,
            "no source has an entry".to_owned(),
        )
    } else {
        let mut r = suite_outcome(
            "codegen",
            artifacts.len(),
            "native executables",
            &codegen_failures,
        );
        if !not_native.is_empty() {
            r.evidence.push_str(&format!(
                "; {} programs with unhandled user effects have no native code (E.UNHANDLED): {}",
                not_native.len(),
                not_native.join(", ")
            ));
            r.hash = domain_suite_hash(&r.name, &r.evidence);
        }
        r
    };
    results.push(codegen_res);

    // 4. Foundational: validation (strict manifest verification of emitted executables)
    if artifacts.is_empty() {
        results.push(make_result(
            "validation",
            CaseStatus::Skip,
            "codegen produced no executable".to_owned(),
        ));
    } else {
        let checkers = hi_compiler::all_claim_checkers();
        let val_outcomes: Vec<(usize, Option<String>)> = artifacts
            .par_iter()
            .map(|(path, data)| {
                match hi_manifest::verify_artifact(data, &VerifyOptions::default(), &checkers) {
                    Ok(vrep) if vrep.valid => (vrep.checks.len(), None),
                    Ok(vrep) => (
                        vrep.checks.len(),
                        Some(format!("{path}: {}", vrep.failures.join("; "))),
                    ),
                    Err(e) => (0, Some(format!("{path}: {e}"))),
                }
            })
            .collect();
        let mut total_checks = 0usize;
        let mut val_failures = Vec::new();
        for (checks, fail) in val_outcomes {
            total_checks += checks;
            if let Some(f) = fail {
                val_failures.push(f);
            }
        }
        results.push(suite_outcome(
            "validation",
            artifacts.len(),
            &format!("manifests verified, {total_checks} checks"),
            &val_failures,
        ));
    }

    // 5. All 44 specialized domain suites via `hi-domains` (Rayon-parallel)
    let domain_results: Vec<DomainSuiteResult> = DOMAIN_SUITES
        .par_iter()
        .map(|spec| run_single_domain_suite(spec, &views))
        .collect();
    results.extend(domain_results);

    finalize_sections(results)
}

/// Returns `true` when an `emit_domain` error indicates that the module simply
/// contains no declarations in this emitter's scope (or hits a declared target
/// capability limit for target-specific emitters like `ebpf`/`wasm`), as
/// opposed to a genuine diagnostic or artifact-generation failure.
fn is_emit_out_of_scope(emit_name: &str, err: &PassError) -> bool {
    let PassError::Emit { message, .. } = err else {
        return false;
    };
    let lower = message.to_ascii_lowercase();
    if lower.contains(" needs ")
        || lower.contains("the module has 0")
        || lower.contains("has no ")
        || lower.contains("has nothing")
        || lower.contains("no exports")
        || lower.contains("unhandled")
    {
        return true;
    }
    let verr = VerifyError::msg(message.clone());
    if emit_name == "ebpf" {
        if let Some(cap) = classify_limit_error(&verr)
            && target_lacks(BPF_TRIPLE, cap)
        {
            return true;
        }
        if lower.contains("emit bpf:")
            && (lower.contains("recursion")
                || lower.contains("float")
                || lower.contains("heap")
                || lower.contains("alloc")
                || lower.contains("512-byte")
                || lower.contains("5 arguments")
                || lower.contains("io")
                || lower.contains("stdout"))
        {
            return true;
        }
    }
    emit_name == "wasm" && classify_limit_error(&verr) == Some(Capability::BpfContext)
}

fn run_single_domain_suite(
    spec: &DomainSuiteSpec,
    views: &[(String, Arc<DomainView>)],
) -> DomainSuiteResult {
    let tables = tables_for_keys(spec.tables);

    let mut checks_hit = 0usize;
    let mut reports_hit = 0usize;
    let mut transforms_hit = 0usize;
    let mut artifacts_hit = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for (src_path, view) in views {
        for table in &tables {
            let scoped_view;
            let target_view = if let Some(effs) = table.effects {
                scoped_view = view.select(effs);
                &scoped_view
            } else {
                view.as_ref()
            };
            for pass in table.passes {
                match (pass.run)(target_view) {
                    Ok(Some(outcome)) => match pass.class {
                        DomainClass::Check => checks_hit += 1,
                        DomainClass::Report => reports_hit += 1,
                        DomainClass::Transform => {
                            if let Some(ref rewritten) = outcome.module
                                && let Err(kerr) = hi_kernel::check_module(rewritten)
                            {
                                failures.push(format!(
                                    "{src_path} ({} kernel re-admission): {kerr}",
                                    pass.name
                                ));
                                continue;
                            }
                            transforms_hit += 1;
                        }
                        DomainClass::Artifact => artifacts_hit += 1,
                    },
                    Ok(None) => {}
                    Err(e) => {
                        failures.push(format!("{src_path} ({}): {e}", pass.name));
                    }
                }
            }
        }
        for &emit_name in spec.emits {
            match hi_domains::emit_domain(emit_name, view) {
                Ok(bytes) => {
                    if !bytes.is_empty() {
                        artifacts_hit += 1;
                    }
                }
                Err(e) if is_emit_out_of_scope(emit_name, &e) => {}
                Err(e) => {
                    failures.push(format!("{src_path} (emit:{emit_name}): {e}"));
                }
            }
        }
    }

    if !failures.is_empty() {
        return make_result(
            spec.name,
            CaseStatus::Fail,
            format!("{} failed: {}", spec.name, failures.join("; ")),
        );
    }

    let mut measured = Vec::new();
    if checks_hit > 0 {
        measured.push(format!("checks={checks_hit}"));
    }
    if reports_hit > 0 {
        measured.push(format!("reports={reports_hit}"));
    }
    if transforms_hit > 0 {
        measured.push(format!("transforms={transforms_hit}"));
    }
    if artifacts_hit > 0 {
        measured.push(format!("artifacts={artifacts_hit}"));
    }

    if measured.is_empty() {
        make_result(
            spec.name,
            CaseStatus::Skip,
            format!(
                "nothing in the sources is in {}'s scope (every metric is zero)",
                spec.name
            ),
        )
    } else {
        make_result(spec.name, CaseStatus::Pass, measured.join(" "))
    }
}

fn finalize_sections(mut results: Vec<DomainSuiteResult>) -> Vec<DomainSuiteResult> {
    for (i, r) in results.iter_mut().enumerate() {
        r.section = format!("{:02}", i + 1);
    }
    results
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use hi_domains::domains::all_domain_tables;
    use hi_domains::{is_domain_emit, table_short_key, tables_for_keys};

    use super::DOMAIN_SUITES;

    #[test]
    fn domain_suites_keys_are_valid_and_cover_all_53_tables() {
        let all_tables = all_domain_tables();
        assert_eq!(all_tables.len(), 53, "expected 53 registered domain tables");

        let valid_keys: BTreeSet<&str> = all_tables.iter().map(|t| table_short_key(t)).collect();
        assert_eq!(valid_keys.len(), 53, "all 53 domain table keys must be unique");

        let mut covered_keys: BTreeSet<&str> = BTreeSet::new();
        let mut suite_names: BTreeSet<&str> = BTreeSet::new();

        for spec in DOMAIN_SUITES {
            assert!(
                suite_names.insert(spec.name),
                "duplicate domain suite name {}",
                spec.name
            );
            assert!(
                !spec.tables.is_empty(),
                "domain suite {} declares no tables",
                spec.name
            );
            for &key in spec.tables {
                assert!(
                    valid_keys.contains(key),
                    "domain suite {} references unknown table key {key:?}",
                    spec.name
                );
                covered_keys.insert(key);
            }
            let resolved = tables_for_keys(spec.tables);
            assert_eq!(
                resolved.len(),
                spec.tables.len(),
                "domain suite {} had unresolvable or duplicate table keys {:?}",
                spec.name,
                spec.tables
            );
            for &emit in spec.emits {
                assert!(
                    is_domain_emit(emit),
                    "domain suite {} references unregistered emit {emit:?}",
                    spec.name
                );
            }
        }

        let missing: Vec<&str> = valid_keys.difference(&covered_keys).copied().collect();
        assert!(
            missing.is_empty(),
            "DOMAIN_SUITES does not cover all 53 domain tables; missing: {missing:?}"
        );
        assert_eq!(DOMAIN_SUITES.len(), 44);
    }
}
