//! Mid-end pass orchestration, backend translation-validation certificate
//! sealing, strategy proposal certificates, and chain aggregation.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use hi_base::{Diagnostic, Module};
use hi_cert::{Certificate, Claim, ReflCert};
use hi_domains::{Mechanism, PassStatus, Plan, domain::json_to_cbor};
use hi_hash::{CborEncoder, CborValue, Hash};
use hi_manifest::{
    Entry, STRATEGY_CRANELIFT_STYLE, STRATEGY_LLVM_COMPATIBLE, StrategyProposal, chain_digest,
    check_strategy, pipeline_certificate, strategy_certificate,
};
use hi_mir::Report as MirReport;
use hi_query::Store;
use serde::{Deserialize, Serialize};

use crate::diag::{CompileError, Locator, error_diag, fact, info_diag};
use crate::options::Config;

/// Counts how many passes transformed, checked, analyzed domain data, declined,
/// or ran unverified during one compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PassSummary {
    pub transformed: usize,
    pub checked: usize,
    pub domain: usize,
    pub declined: usize,
    pub unverified: usize,
}

impl PassSummary {
    pub fn add(&mut self, status: &str) {
        match status {
            "transformed" => self.transformed += 1,
            "checked" => self.checked += 1,
            "domain" => self.domain += 1,
            "declined" => self.declined += 1,
            "unverified" => self.unverified += 1,
            _ => {}
        }
    }

    #[must_use]
    pub const fn total(self) -> usize {
        self.transformed + self.checked + self.domain + self.declined + self.unverified
    }

    #[must_use]
    pub fn from_entries(entries: &[Entry]) -> Self {
        let mut s = Self::default();
        for e in entries {
            if !e.status.is_empty() {
                s.add(&e.status);
            }
        }
        s
    }
}

impl fmt::Display for PassSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} transformed, {} checked, {} domain, {} declined, {} unverified",
            self.transformed, self.checked, self.domain, self.declined, self.unverified
        )
    }
}

/// Output of the mid-end pass pipeline cached on [`crate::Program`] per opt level.
#[derive(Debug, Clone)]
pub(crate) struct MidEndRun {
    pub start: Hash,
    pub module: Module,
    pub plan: Plan,
    pub ran_names: Vec<String>,
    pub entries: Vec<Entry>,
    pub modules: BTreeMap<Hash, Vec<u8>>,
    pub diagnostics: Vec<Diagnostic>,
    pub domain_reports: BTreeMap<String, CborValue>,
    pub refused_changes: usize,
}

/// Runs the full non-backend mid-end pass pipeline at `opt` and constructs the
/// complete ordered manifest [`Entry`] list (including disabled passes as
/// `declined` with their reason).
pub(crate) fn run_midend(
    core_module: &Module,
    opt: u8,
    loc: &Locator,
) -> Result<MidEndRun, CompileError> {
    let start = Hash::bytes(&core_module.data);
    let mut start_mod = core_module.clone();
    start_mod.hash = start;

    let plan = hi_domains::plan_for(usize::from(opt));
    let pipe = hi_domains::run_midend_pipeline(start_mod, usize::from(opt)).map_err(|e| match e {
        hi_domains::PassError::DomainDiag { pass, diag } => {
            let span = loc.span(diag.span);
            let mut facts = vec![fact("kernel-code", &diag.code)];
            if !pass.is_empty() {
                facts.push(fact("pass", &pass));
            }
            let d = error_diag("E.PASS", &diag.message, span, facts);
            CompileError::new("E.PASS", diag.message, vec![d])
        }
        other => CompileError::simple("E.PASS", other.to_string()),
    })?;

    let mut entries = Vec::with_capacity(plan.steps.len());
    let mut ran_names = Vec::new();
    let mut modules: BTreeMap<Hash, Vec<u8>> = BTreeMap::new();
    let mut diagnostics = Vec::new();

    let mut cur_hash = start;
    let mut res_iter = pipe.results.into_iter();

    for step in &plan.steps {
        if hi_domains::mechanism_of(&step.name) == Mechanism::Backend {
            continue;
        }
        if !step.enabled {
            entries.push(Entry::declined(&step.name, &step.reason, cur_hash, cur_hash));
            continue;
        }
        let Some(res) = res_iter.next() else {
            return Err(CompileError::simple(
                "E.PASS",
                format!("mid-end pipeline omitted enabled step {}", step.name),
            ));
        };
        for d in &res.outcome.diagnostics {
            diagnostics.push(Diagnostic {
                severity: hi_base::Severity::Info,
                code: "I.PASS".to_owned(),
                span: loc.span(d.span),
                message: d.message.clone(),
                facts: vec![fact("pass", &step.name), fact("code", &d.code)],
                fixes: Vec::new(),
            });
        }

        if res.outcome.status == PassStatus::Declined {
            entries.push(Entry::declined(
                &step.name,
                &res.outcome.reason,
                cur_hash,
                cur_hash,
            ));
            continue;
        }

        let after_hash = Hash::bytes(&res.outcome.module.data);
        let artifact_hash = Hash::bytes(&res.outcome.artifact);
        let relation = res
            .relation
            .map(|r| r.as_str().to_owned())
            .unwrap_or_default();
        let cert = res
            .certificate
            .as_ref()
            .map(kernel_cert_to_cert)
            .unwrap_or_default();
        let cert_hash = cert.hash();

        entries.push(Entry {
            pass: step.name.clone(),
            status: res.outcome.status.as_str().to_owned(),
            reason: String::new(),
            relation,
            before: cur_hash,
            after: after_hash,
            artifact: artifact_hash,
            hash: cert_hash,
            certificate: cert,
        });

        if res.outcome.status == PassStatus::Transformed {
            modules.insert(after_hash, res.outcome.module.data.clone());
        }
        ran_names.push(step.name.clone());
        cur_hash = after_hash;
    }

    let mut domain_reports: BTreeMap<String, CborValue> = BTreeMap::new();
    for (pass_name, fields) in pipe.domain_reports {
        let mut pairs: Vec<(CborValue, CborValue)> = fields
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k), json_to_cbor(&v)))
            .collect();
        pairs.sort_by(|(a, _), (b, _)| match (a, b) {
            (CborValue::Text(ka), CborValue::Text(kb)) => hi_hash::cbor_key_cmp(ka, kb),
            _ => std::cmp::Ordering::Equal,
        });
        domain_reports.insert(pass_name, CborValue::Map(pairs));
    }

    Ok(MidEndRun {
        start,
        module: pipe.module,
        plan,
        ran_names,
        entries,
        modules,
        diagnostics,
        domain_reports,
        refused_changes: pipe.refused_changes,
    })
}

fn kernel_cert_to_cert(c: &hi_kernel::ast::Certificate) -> Certificate {
    Certificate {
        version: c.version,
        source: c.source,
        goal: c.goal,
        solver: c.solver.clone(),
        proof: c.proof.clone(),
        checker: c.checker.clone(),
        env_digest: c.env_digest,
    }
}

/// Sealed backend certificate bundle: manifest entries, `ReflCert`s, and proof payloads.
pub(crate) struct BackendCertBundle {
    pub entries: Vec<Entry>,
    pub refls: Vec<ReflCert>,
    pub payloads: BTreeMap<Hash, Vec<u8>>,
}

/// Seals backend pass validation records from `mir_report` into manifest
/// [`Entry`]s, [`ReflCert`]s, and content-addressed proof payloads stored in
/// `store` and returned for manifest evidence packing.
pub(crate) fn backend_certificates(
    plan: &Plan,
    mir_report: Option<&MirReport>,
    not_run_reason: &str,
    store: &Store,
) -> Result<BackendCertBundle, CompileError> {
    let mut entries = Vec::new();
    let mut refls = Vec::new();
    let mut payloads: BTreeMap<Hash, Vec<u8>> = BTreeMap::new();

    let checkers = hi_encode::all_claim_checkers();
    let mut stored: Vec<bool> = mir_report
        .map(|r| vec![false; r.validation.len()])
        .unwrap_or_default();
    let mut embedded: HashSet<Hash> = HashSet::new();

    for step in &plan.steps {
        if hi_domains::mechanism_of(&step.name) != Mechanism::Backend {
            continue;
        }
        let stages = hi_domains::backend_stages(&step.name).unwrap_or(&[]);
        if !step.enabled {
            entries.push(Entry::declined(
                &step.name,
                &step.reason,
                Hash::ZERO,
                Hash::ZERO,
            ));
            continue;
        }
        let Some(report) = mir_report else {
            entries.push(Entry::declined(
                &step.name,
                not_run_reason,
                Hash::ZERO,
                Hash::ZERO,
            ));
            continue;
        };

        let mut befores: Vec<Hash> = Vec::new();
        let mut afters: Vec<Hash> = Vec::new();
        let mut claims: Vec<Claim> = Vec::new();
        let mut changed = false;
        let mut unvalidated: Vec<String> = Vec::new();

        for (j, v) in report.validation.iter().enumerate() {
            if !stages.contains(&v.pass.as_str()) {
                continue;
            }
            befores.push(v.before);
            afters.push(v.after);
            changed = changed || v.before != v.after;

            if !v.unverified.is_empty() {
                let note = format!("{} {}", v.pass, v.unverified);
                if !unvalidated.contains(&note) {
                    unvalidated.push(note);
                }
            } else if v.before != v.after && v.claims.is_empty() {
                return Err(CompileError::simple(
                    "E.VALIDATION",
                    format!(
                        "backend pass {} ({}) changed {} without a proof claim",
                        step.name, v.pass, v.function
                    ),
                ));
            }
            claims.extend(v.claims.iter().cloned());

            if !stored[j] {
                for (i, payload) in v.proofs.iter().enumerate() {
                    if payload.is_empty() {
                        continue;
                    }
                    let h = store.put(payload).map_err(|e| {
                        CompileError::simple(
                            "E.VALIDATION",
                            format!("backend pass {}: proof store: {e}", step.name),
                        )
                    })?;
                    if i >= v.claims.len() || h != v.claims[i].proof {
                        return Err(CompileError::simple(
                            "E.VALIDATION",
                            format!(
                                "backend pass {}: proof payload does not match its claim",
                                step.name
                            ),
                        ));
                    }
                    if embedded.insert(h) {
                        payloads.insert(h, payload.clone());
                    }
                }
                stored[j] = true;
            }
        }

        let before = hash_digest_list(&befores);
        let after = hash_digest_list(&afters);

        if befores.is_empty() {
            entries.push(Entry::declined(
                &step.name,
                format!(
                    "backend stage {} made no record for this module",
                    stages.join("/")
                ),
                Hash::ZERO,
                Hash::ZERO,
            ));
            continue;
        }

        if !unvalidated.is_empty() {
            entries.push(Entry::unverified(
                &step.name,
                format!("backend stage {}", unvalidated.join("; ")),
                before,
                after,
            ));
            continue;
        }

        let refl = ReflCert {
            version: 1,
            function: Hash::ZERO,
            pass: step.name.clone(),
            before_ir: before,
            after_ir: after,
            precondition: Hash::ZERO,
            claims,
            solver_certificates: Vec::new(),
        };
        let digest = refl.seal_stored(store, Some(&checkers)).map_err(|e| {
            CompileError::simple("E.VALIDATION", format!("backend pass {}: {e}", step.name))
        })?;

        let status = if changed { "transformed" } else { "checked" };
        entries.push(Entry::certified(
            &step.name, status, "backend", before, after, digest,
        ));
        refls.push(refl);
    }

    Ok(BackendCertBundle {
        entries,
        refls,
        payloads,
    })
}

fn hash_digest_list(values: &[Hash]) -> Hash {
    let mut enc = CborEncoder::with_capacity(9 + 34 * values.len());
    enc.array(values.len());
    for h in values {
        enc.hash(h);
    }
    Hash::bytes(enc.as_slice())
}

/// Deterministic LLM strategy proposal bundle verified by `hi_manifest::check_strategy`.
#[derive(Debug, Clone)]
pub(crate) struct StrategyBundle {
    pub name: String,
    pub proposal: StrategyProposal,
    pub certificate: Certificate,
}

pub(crate) fn build_strategy(
    cfg: &Config,
    source: Hash,
    chain: Hash,
) -> Result<StrategyBundle, CompileError> {
    let (name, rules) = if chain.as_bytes()[0] & 1 == 0 {
        (
            STRATEGY_LLVM_COMPATIBLE.to_owned(),
            vec!["grade-cost-extraction".to_owned(), "law-egraph".to_owned()],
        )
    } else {
        (
            STRATEGY_CRANELIFT_STYLE.to_owned(),
            vec!["cfg-egraph".to_owned(), "branch-shape".to_owned()],
        )
    };
    let proposal = StrategyProposal {
        version: 1,
        source,
        basis: chain,
        target: cfg.target.clone(),
        config: cfg.digest(),
        name: name.clone(),
        rules,
        hash: Hash::ZERO,
    }
    .with_computed_hash();

    let cert = strategy_certificate(&proposal);
    check_strategy(&cert, chain, &cfg.target)
        .map_err(|e| CompileError::simple("E.STRATEGY", format!("strategy certificate: {e}")))?;

    Ok(StrategyBundle {
        name,
        proposal,
        certificate: cert,
    })
}

pub(crate) struct ValidationChain {
    pub chain: Hash,
    pub digest: Hash,
    pub refl: ReflCert,
}

/// Verifies every certified entry in `entries` and folds the chain into the
/// sealed pipeline translation-validation [`ReflCert`].
pub(crate) fn aggregate_certificates(
    source: Hash,
    start: Hash,
    end: Hash,
    target: &str,
    store: &Store,
    entries: &[Entry],
) -> Result<ValidationChain, CompileError> {
    if entries.is_empty() {
        return Err(CompileError::simple("E.VALIDATION", "empty certificate chain"));
    }
    for (i, e) in entries.iter().enumerate() {
        if !e.is_certified() {
            continue;
        }
        if e.relation == "validates" {
            let basis = chain_digest(&entries[..i])
                .map_err(|err| CompileError::simple("E.VALIDATION", err.to_string()))?;
            check_strategy(&e.certificate, basis, target).map_err(|err| {
                CompileError::simple(
                    "E.VALIDATION",
                    format!("certificate for {}: {err}", e.pass),
                )
            })?;
        } else {
            e.check_certificate().map_err(|err| {
                CompileError::simple(
                    "E.VALIDATION",
                    format!("certificate for {}: {err}", e.pass),
                )
            })?;
        }
    }

    let chain = chain_digest(entries)
        .map_err(|err| CompileError::simple("E.VALIDATION", err.to_string()))?;
    let refl = pipeline_certificate(source, start, end, chain, entries);
    let checkers = hi_encode::all_claim_checkers();
    let digest = refl
        .seal_stored(store, Some(&checkers))
        .map_err(|err| CompileError::simple("E.VALIDATION", format!("translation validation: {err}")))?;

    Ok(ValidationChain {
        chain,
        digest,
        refl,
    })
}

/// Computes the manifest `machine_validation` string and whether it satisfies `--strict`.
#[must_use]
pub(crate) fn machine_validation(cfg: &Config, report: &MirReport) -> (String, bool) {
    if cfg.emit == "llvm" {
        return (
            "none: --emit=llvm writes LLVM IR, no machine code".to_owned(),
            true,
        );
    }
    if report.machine_decoded.is_empty() {
        return ("proved".to_owned(), true);
    }
    let total = report.machine_proved.len() + report.machine_decoded.len();
    let mut s = format!(
        "partial: {} of {} functions machine-proved; not proved:",
        report.machine_proved.len(),
        total
    );
    for (i, gap) in report.machine_decoded.iter().enumerate() {
        if i > 0 {
            s.push(';');
        }
        s.push_str(&format!(" {} ({})", gap.function, gap.reason));
    }
    (s, false)
}

/// Builds the deterministic `I.EXPLAIN` diagnostic and formatted explain trace string.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_explain(
    cfg: &Config,
    surface_hash: Hash,
    core_hash: Hash,
    run: &MidEndRun,
    summary: PassSummary,
    source: Hash,
    obligations: usize,
    proofs_erased: usize,
    config_hash: Hash,
    chain: Hash,
    refl_hash: Hash,
    manifest_hash: Hash,
    output_len: usize,
) -> (Diagnostic, String) {
    let mut facts = vec![
        fact("source", source.to_hex()),
        fact("config", config_hash.to_hex()),
        fact("target", &cfg.target),
        fact("emit", &cfg.emit),
        fact("opt", cfg.opt.to_string()),
        fact("solver", &cfg.solver),
        fact("freestanding", cfg.freestanding.to_string()),
        fact("image", &cfg.image),
        fact(
            "modules",
            format!("{surface_hash} {core_hash} {}", run.module.hash),
        ),
        fact("passes", summary.to_string()),
        fact("obligations", obligations.to_string()),
        fact("proofs_erased", proofs_erased.to_string()),
        fact("certificate_chain", chain.to_hex()),
        fact("translation_validation", refl_hash.to_hex()),
        fact("manifest", manifest_hash.to_hex()),
        fact("output_bytes", output_len.to_string()),
    ];
    for name in &run.ran_names {
        if let Some(text) = hi_domains::explain(name) {
            facts.push(fact(format!("pass:{name}"), text));
        }
    }
    let trace = facts
        .iter()
        .map(|f| format!("{}={}", f.kind, f.value))
        .collect::<Vec<_>>()
        .join("\n");
    let diag = info_diag("I.EXPLAIN", "deterministic compilation decisions", facts);
    (diag, trace)
}

/// Computes canonical CBOR hash of a list of pass names (`pass_order` manifest field).
#[must_use]
pub(crate) fn hash_string_list(names: &[String]) -> Hash {
    let mut enc = CborEncoder::with_capacity(16 + names.len() * 16);
    enc.array(names.len());
    for n in names {
        enc.text(n);
    }
    Hash::bytes(enc.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::Options;
    use hi_mir::{MachineGap, PassValidation, STAGE_DCE};

    #[test]
    fn claimless_backend_ir_mutation_is_hard_validation_error() {
        let plan = hi_domains::plan_for(4);
        let store = Store::new(None).expect("in-memory store");
        let mut report = MirReport::default();
        report.validation.push(PassValidation::new(
            STAGE_DCE,
            "main",
            Hash::bytes(b"before-ir"),
            Hash::bytes(b"after-ir-mutated-without-claim"),
        ));

        let err = match backend_certificates(&plan, Some(&report), "", &store) {
            Ok(_) => panic!("claimless backend IR mutation must fail with E.VALIDATION"),
            Err(e) => e,
        };
        assert_eq!(err.code, "E.VALIDATION");
        assert!(
            err.message.contains("without a proof claim"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn llvm_backend_machine_validation_does_not_bypass_strict_for_elf_or_obj() {
        let mut opts = Options {
            backend: "llvm".to_owned(),
            emit: "elf".to_owned(),
            solver: "kernel".to_owned(),
            ..Options::default()
        };
        let cfg_elf = Config::from_options(&opts).expect("config elf");
        let mut report = MirReport::default();
        report.machine_decoded.push(MachineGap {
            function: "main".to_owned(),
            reason: "unproved jump".to_owned(),
        });

        let (status, complete) = machine_validation(&cfg_elf, &report);
        assert!(
            !complete,
            "--backend=llvm --emit=elf must not bypass strict machine_validation: {status}"
        );
        assert!(status.starts_with("partial:"));

        opts.emit = "llvm".to_owned();
        let cfg_ir = Config::from_options(&opts).expect("config llvm ir");
        let (ir_status, ir_complete) = machine_validation(&cfg_ir, &report);
        assert!(ir_complete);
        assert!(ir_status.starts_with("none:"));
    }
}
