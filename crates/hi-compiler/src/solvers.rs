//! Dual-solver cross-checking of kernel-admitted proof obligations (Axiom A7).

use std::collections::BTreeMap;

use hi_base::{DiagSpan, Diagnostic, Span};
use hi_kernel::ast::{Decl, ModuleData, Obligation};
use hi_solver::{DEFAULT_TIMEOUT, Status};
use rayon::prelude::*;

use crate::diag::{CompileError, fact, info_diag, warn_diag};

/// Cross-checks every proof obligation in `md` against the selected external
/// SMT solver(s) (`"z3"`, `"cvc5"`, `"both"`, or `"kernel"`), honoring any
/// per-declaration `solver` contract override.
///
/// Returns `(diagnostics, solvers_used)` on success, or `Err(CompileError)` with
/// code `"E.SOLVER"` if:
/// - `strict` is enabled and a requested external solver is unavailable (when obligations exist)
/// - Any external solver refutes a kernel-proved obligation (`Status::Sat`)
/// - Solvers disagree (`Sat` vs `Unsat`)
/// - `strict` is enabled and an external solver returns `Status::Unknown`
pub fn cross_check(
    choice: &str,
    strict: bool,
    md: &ModuleData,
) -> Result<(Vec<Diagnostic>, Vec<String>), CompileError> {
    let mut groups: BTreeMap<String, Vec<&Obligation>> = BTreeMap::new();
    for o in &md.obligations {
        let c = obligation_solver(&md.decls, o.span, choice);
        groups.entry(c).or_default().push(o);
    }
    if groups.is_empty() {
        groups.insert(choice.to_owned(), Vec::new());
    }

    let mut diags = Vec::new();
    let mut solvers_used = Vec::new();
    for (c, obligations) in groups {
        let (group_diags, used) = cross_check_with(&c, strict, &obligations)?;
        diags.extend(group_diags);
        for s in used {
            if !solvers_used.contains(&s) {
                solvers_used.push(s);
            }
        }
    }
    Ok((diags, solvers_used))
}

fn obligation_solver(decls: &[Decl], span: Span, default_choice: &str) -> String {
    let mut best: Option<&Decl> = None;
    for d in decls {
        if d.solver.is_empty()
            || d.span.file != span.file
            || d.span.lo > span.lo
            || span.hi > d.span.hi
        {
            continue;
        }
        let d_len = d.span.hi.saturating_sub(d.span.lo);
        let better = best.is_none_or(|b| d_len < b.span.hi.saturating_sub(b.span.lo));
        if better {
            best = Some(d);
        }
    }
    best.map_or_else(|| default_choice.to_owned(), |d| d.solver.clone())
}

fn cross_check_with(
    choice: &str,
    strict: bool,
    obligations: &[&Obligation],
) -> Result<(Vec<Diagnostic>, Vec<String>), CompileError> {
    let make_report = |method: &str, checked: usize, unsat: usize, unknown: usize| -> Diagnostic {
        info_diag(
            "I.SOLVER",
            "per-obligation solver decisions",
            vec![
                fact("method", method),
                fact("obligations", obligations.len().to_string()),
                fact("certified", obligations.len().to_string()),
                fact("checked", checked.to_string()),
                fact("unsat", unsat.to_string()),
                fact("sat", "0"),
                fact("unknown", unknown.to_string()),
            ],
        )
    };

    if choice == "kernel" {
        return Ok((vec![make_report("kernel", 0, 0, 0)], vec!["kernel".to_owned()]));
    }

    let requested: Vec<&str> = match choice {
        "both" => vec!["z3", "cvc5"],
        other => vec![other],
    };

    let mut diags = Vec::new();
    let mut installed: Vec<&str> = Vec::new();
    for &name in &requested {
        if hi_solver::available(&[name]).is_none() {
            if strict && !obligations.is_empty() {
                let msg = format!(
                    "strict mode requires requested solver {name}, which is not installed (pass --solver=kernel to use the in-process kernel prover alone)"
                );
                return Err(CompileError::new("E.SOLVER", msg, diags));
            }
            diags.push(warn_diag(
                "W.SOLVER",
                format!("{name} unavailable; obligations rest on the kernel's replayed certificates alone"),
                DiagSpan::default(),
                vec![fact("solver", name), fact("fallback", "kernel")],
            ));
            continue;
        }
        installed.push(name);
    }

    if installed.is_empty() || obligations.is_empty() {
        let method = if installed.is_empty() {
            "kernel".to_owned()
        } else {
            installed.join("+")
        };
        let used = if installed.is_empty() {
            vec!["kernel".to_owned()]
        } else {
            installed.iter().map(|s| (*s).to_owned()).collect()
        };
        diags.push(make_report(&method, 0, 0, 0));
        return Ok((diags, used));
    }

    // Render SMT-LIB2 scripts deterministically first.
    let mut scripts: Vec<String> = Vec::with_capacity(obligations.len());
    for o in obligations {
        let script = hi_core::render_smtlib(&o.goal, &o.assumptions).map_err(|e| {
            CompileError::new(
                "E.SOLVER",
                format!("obligation {} ({}): {e}", o.id, o.kind),
                diags.clone(),
            )
        })?;
        scripts.push(script);
    }

    // Run solvers across obligations in parallel via Rayon, preserving deterministic order.
    let decisions: Vec<Result<Vec<(String, hi_solver::Answer)>, String>> = obligations
        .par_iter()
        .zip(scripts.par_iter())
        .map(|(o, script)| {
            if installed.len() == 2 {
                let dual = hi_solver::cross_check_pair(
                    installed[0],
                    installed[1],
                    script,
                    false,
                    DEFAULT_TIMEOUT,
                )
                .map_err(|e| format!("obligation {} ({}: {}): {e}", o.id, o.kind, o.goal))?;
                Ok(vec![
                    (installed[0].to_owned(), dual.first),
                    (installed[1].to_owned(), dual.second),
                ])
            } else {
                let name = installed[0];
                let ans = hi_solver::decide(name, script, false, DEFAULT_TIMEOUT)
                    .map_err(|e| format!("obligation {} ({}: {}): {e}", o.id, o.kind, o.goal))?;
                Ok(vec![(name.to_owned(), ans)])
            }
        })
        .collect();

    let mut checked = 0usize;
    let mut unsat = 0usize;
    let mut unknown = 0usize;

    for (o, res) in obligations.iter().zip(decisions) {
        let answers = res.map_err(|msg| CompileError::new("E.SOLVER", msg, diags.clone()))?;
        for (solver_name, ans) in &answers {
            if ans.status == Status::Sat {
                let msg = format!(
                    "{solver_name} refutes obligation {} ({}: {} under {}), which the kernel's certificate proves; counterexample model: {}",
                    o.id,
                    o.kind,
                    o.goal,
                    format_hyps(&o.assumptions),
                    ans.model
                );
                return Err(CompileError::new("E.SOLVER", msg, diags));
            }
        }
        checked += 1;
        if answers.iter().all(|(_, a)| a.status == Status::Unsat) {
            unsat += 1;
        } else {
            unknown += 1;
            let statuses: Vec<&str> = answers.iter().map(|(_, a)| a.status.as_str()).collect();
            if strict {
                let msg = format!(
                    "strict mode: obligation {} ({}: {}) not confirmed by {} ({})",
                    o.id,
                    o.kind,
                    o.goal,
                    installed.join(", "),
                    statuses.join(", ")
                );
                return Err(CompileError::new("E.SOLVER", msg, diags));
            }
            diags.push(warn_diag(
                "W.SOLVER.UNKNOWN",
                format!(
                    "obligation {} ({}: {}) is not confirmed: {} answered {}",
                    o.id,
                    o.kind,
                    o.goal,
                    installed.join(", "),
                    statuses.join(", ")
                ),
                DiagSpan::default(),
                vec![fact("goal", &o.goal)],
            ));
        }
    }

    let method = installed.join("+");
    let used = installed.iter().map(|s| (*s).to_owned()).collect();
    diags.push(make_report(&method, checked, unsat, unknown));
    Ok((diags, used))
}

fn format_hyps(hyps: &[String]) -> String {
    if hyps.is_empty() {
        "no hypotheses".to_owned()
    } else {
        hyps.join("; ")
    }
}
