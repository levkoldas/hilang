//! Admission certification (`certify_admission`) and post-rewrite recertification (`recertify`).
//!
//! Bridges `hi-core`'s untrusted proof search with `hi-kernel`'s strict TCB via
//! [`hi_kernel::CheckHooks`], recording every newly discharged obligation certificate and
//! every discovered termination measure until a fixed point where strict replay-only
//! admission (`hi_kernel::check`) succeeds with zero search.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{Certificate, CoreDiagnostic, KernelError, ModuleData, Obligation, Term};
use hi_kernel::formula::{formula_atoms, parse_formula};
use hi_kernel::vcgen::{Vc, VcGen, covered};
use hi_kernel::{CheckHooks, KEnv, ReplayOnlyHooks, check_module_with};
use parking_lot::Mutex;
use rayon::prelude::*;

use crate::prover::{DecisionMode, ProveOpts, certify, certify_with, new_certificate, proved_payload};
use crate::smtlib::SolverMode;
use crate::termsearch::propose_measures_for_group_explained;

/// Records obligations, certificates, and termination measures discovered during one
/// certifying pass of `hi_kernel::check_module_with`.
struct AdmissionRecorder<'a> {
    md: &'a ModuleData,
    source: Hash,
    solver_mode: SolverMode,
    state: Mutex<RecorderState>,
}

struct RecorderState {
    next_id: u64,
    seen: DetHashSet<Hash>,
    obligations: Vec<Obligation>,
    certificates: Vec<Certificate>,
    proposed_metrics: DetHashMap<String, Term>,
    measure_error: Option<KernelError>,
}

fn query_hash(goal: &str, hyps: &[String]) -> Hash {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(goal.len() as u64).to_le_bytes());
    buf.extend_from_slice(goal.as_bytes());
    for h in hyps {
        buf.extend_from_slice(&(h.len() as u64).to_le_bytes());
        buf.extend_from_slice(h.as_bytes());
    }
    Hash::bytes(&buf)
}

impl<'a> CheckHooks for AdmissionRecorder<'a> {
    fn query_oracle(
        &self,
        goal: &str,
        hyps: &[String],
        ints: &[String],
        explain: bool,
    ) -> Result<(), KernelError> {
        let (cert, used) = if let Some(payload) = proved_payload(goal, hyps) {
            (new_certificate(goal, hyps, payload, self.source), hyps.to_vec())
        } else if !explain && ints.is_empty() {
            return Err(KernelError::msg("the in-process prover does not prove it"));
        } else if self.solver_mode != SolverMode::Kernel {
            crate::prover::certify_with_solver(
                goal,
                hyps,
                ints,
                self.source,
                ProveOpts::with_mode(DecisionMode::Full),
                self.solver_mode,
            )?
        } else {
            certify_with(
                goal,
                hyps,
                ints,
                self.source,
                ProveOpts::with_mode(DecisionMode::Full),
            )?
        };

        let key = query_hash(goal, &used);
        let mut st = self.state.lock();
        if st.seen.insert(key) {
            let id = st.next_id;
            st.next_id += 1;
            let cert_hash = cert.content_hash();
            let solver = cert.solver.clone();
            st.obligations.push(Obligation {
                id,
                kind: "decision".to_string(),
                goal: goal.to_string(),
                assumptions: used,
                formula: parse_formula(goal).ok(),
                span: hi_base::Span::ZERO,
                cert_hash,
                discharged: true,
                solver,
            });
            st.certificates.push(cert);
        }
        Ok(())
    }

    fn propose_measures(&self, group_names: &[String]) -> Option<DetHashMap<String, Term>> {
        match propose_measures_for_group_explained(self.md, group_names) {
            Ok(assign) => {
                let mut st = self.state.lock();
                for (name, m) in &assign {
                    st.proposed_metrics
                        .entry(name.clone())
                        .or_insert_with(|| m.clone());
                }
                Some(assign)
            }
            Err(err) => {
                let mut st = self.state.lock();
                if st.measure_error.is_none() {
                    st.measure_error = Some(err);
                }
                None
            }
        }
    }
}

/// Runs `hi_kernel::check_module_with` in a fixed-point certification loop, recording
/// every obligation certificate and termination measure needed so that strict replay-only
/// `hi_kernel::check` admits the returned [`ModuleData`] with zero search.
pub fn certify_admission(md: ModuleData) -> Result<ModuleData, KernelError> {
    certify_admission_with_solver(md, SolverMode::Kernel)
}

/// Like [`certify_admission`], with an optional external SMT solver mode for Axiom A7
/// cross-checking and unsat-core focusing.
pub fn certify_admission_with_solver(
    mut out: ModuleData,
    solver_mode: SolverMode,
) -> Result<ModuleData, KernelError> {
    for _round in 0..16 {
        let recorder = AdmissionRecorder {
            md: &out,
            source: out.source,
            solver_mode,
            state: Mutex::new(RecorderState {
                next_id: (out.obligations.len() as u64) + 1,
                seen: det_set(),
                obligations: Vec::new(),
                certificates: Vec::new(),
                proposed_metrics: det_map(),
                measure_error: None,
            }),
        };
        if let Err(err) = check_module_with(&out, &recorder) {
            if let Some(merr) = recorder.state.into_inner().measure_error {
                return Err(merr);
            }
            return Err(err);
        }
        let st = recorder.state.into_inner();
        let mut measured = false;
        if !st.proposed_metrics.is_empty() {
            for d in &mut out.decls {
                if d.metric.is_none()
                    && let Some(m) = st.proposed_metrics.get(&d.name)
                {
                    d.metric = Some(Box::new(m.clone()));
                    measured = true;
                }
            }
        }
        if st.obligations.is_empty() && !measured {
            return Ok(out);
        }
        // Sort recorded obligations/certificates deterministically by (goal, assumptions)
        // because Rayon checked declarations in parallel.
        let mut pairs: Vec<(Obligation, Certificate)> = st
            .obligations
            .into_iter()
            .zip(st.certificates)
            .collect();
        pairs.sort_by(|(a, _), (b, _)| {
            a.goal
                .cmp(&b.goal)
                .then_with(|| a.assumptions.cmp(&b.assumptions))
        });
        let base_id = (out.obligations.len() as u64) + 1;
        for (idx, (mut ob, cert)) in pairs.into_iter().enumerate() {
            ob.id = base_id + idx as u64;
            out.obligations.push(ob);
            out.certificates.push(cert);
        }
    }
    Err(KernelError::msg(
        "certification did not reach a fixed point within 16 rounds",
    ))
}

/// Discharges all uncovered verification conditions of `md` in parallel via `rayon`,
/// then runs [`certify_admission`] so the resulting module is ready for `hi_kernel::check`.
pub fn recertify(md: ModuleData) -> Result<ModuleData, KernelError> {
    recertify_with_solver(md, SolverMode::Kernel)
}

/// Like [`recertify`], with an explicit [`SolverMode`].
pub fn recertify_with_solver(
    mut md: ModuleData,
    solver_mode: SolverMode,
) -> Result<ModuleData, KernelError> {
    let mut proved: DetHashMap<String, Vec<Obligation>> = det_map();
    for o in &md.obligations {
        if o.discharged {
            proved.entry(o.goal.clone()).or_default().push(o.clone());
        }
    }

    // Collect all uncovered VCs across all declarations in parallel.
    let raw_vcs: Vec<(usize, Vc)> = {
        let env = KEnv::build(&md, proved.clone(), &ReplayOnlyHooks);
        let vcgen = VcGen::new(&env);
        let mut all = Vec::new();
        for (idx, d) in md.decls.iter().enumerate() {
            if d.body.is_none() && d.clauses.is_empty() {
                continue;
            }
            for vc in vcgen.decl_vcs(d) {
                all.push((idx, vc));
            }
        }
        all
    };

    for (_, vc) in &raw_vcs {
        if let Some(ref e) = vc.err {
            return Err(KernelError::msg(format!(
                "{}: obligation {} cannot be stated: {e}",
                vc.decl, vc.kind
            )));
        }
    }

    let uncovered: Vec<(usize, Vc)> = raw_vcs
        .into_iter()
        .filter(|(_, vc)| !covered(&proved, &vc.goal, &vc.hyps, &vc.ints))
        .collect();

    type CertResult = Result<(Vc, Certificate, Vec<String>), KernelError>;
    // Certify all uncovered VCs in parallel via rayon, preserving deterministic order.
    let source = md.source;
    let results: Vec<CertResult> = uncovered
        .into_par_iter()
        .map(|(_, vc)| {
            let ints = relevant_vc_ints(&vc);
            let res = if solver_mode != SolverMode::Kernel {
                crate::prover::certify_with_solver(
                    &vc.goal,
                    &vc.hyps,
                    &ints,
                    source,
                    ProveOpts::full(),
                    solver_mode,
                )
            } else {
                certify(&vc.goal, &vc.hyps, &ints, source)
            };
            match res {
                Ok((cert, used)) => Ok((vc, cert, used)),
                Err(e) => Err(KernelError::Diag(CoreDiagnostic::new(
                    "core-refinement",
                    vc.span,
                    format!(
                        "{}: obligation {} not discharged after the rewrite: {}: {e}",
                        vc.decl, vc.kind, vc.goal
                    ),
                ))),
            }
        })
        .collect();

    let start_id = (md.obligations.len() as u64) + 1;
    for (next_id, r) in (start_id..).zip(results) {
        let (vc, cert, used) = r?;
        let cert_hash = cert.content_hash();
        let solver = cert.solver.clone();
        md.obligations.push(Obligation {
            id: next_id,
            kind: vc.kind,
            goal: vc.goal.clone(),
            assumptions: used,
            formula: parse_formula(&vc.goal).ok(),
            span: vc.span,
            cert_hash,
            discharged: true,
            solver,
        });
        md.certificates.push(cert);
    }

    certify_admission_with_solver(md, solver_mode)
}

/// Filters `vc.ints` to integer atoms mentioned in `vc.goal` or `vc.hyps`.
pub fn relevant_vc_ints(vc: &Vc) -> Vec<String> {
    let mut atoms = det_set();
    if let Ok(f) = parse_formula(&vc.goal) {
        formula_atoms(&f, &mut atoms);
    }
    for h in &vc.hyps {
        if let Ok(f) = parse_formula(h) {
            formula_atoms(&f, &mut atoms);
        }
    }
    let mut out = Vec::new();
    let mut seen = det_set();
    for x in &vc.ints {
        if atoms.contains(x) && seen.insert(x.as_str()) {
            out.push(x.clone());
        }
    }
    out
}
