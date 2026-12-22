//! Kernel-replayed tactic engine for HILANG theorems, lemmas, and `decreasing_by` proofs.
//!
//! Supported tactics:
//! - `refl`, `assumption`, `linarith`, `omega`, `cegis`, `smt`
//! - `simp`, `rewrite`, `rw`, `unfold`, `exact`
//! - `induction`, `cases` (with optional variable generalization)
//! - `have`, `congr`, `intro`, and automatic `auto` (with `simp_close` + bounded case splitting)
//!
//! Every produced `hi_kernel::Proof` is verified by `hi_kernel::proofcheck::ProofEnv::check`.

use std::collections::BTreeMap;

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{
    Binding, CompOp, Decl, Formula, KernelError, LinExpr, LogicOp, PatternKind, Proof, ProofKind,
    Term, TermKind, int_type, is_int_type, is_nat_type, logical_builtin, type_base,
};
use hi_kernel::formula::{
    add_lin_checked, app_atom, atom_f, atom_vars, canon_text, conj, disj, div_value, formula_atoms,
    formula_key, formula_value, formula_vars, is_bound_name, is_const_lin, lin_atom, lin_const,
    lin_plus, mul_lin, negate_formula, parse_formula, parse_lin_text, parse_num, range_facts,
    rem_facts, single_atom, split_app, string_atom, string_atom_value, subst_formula, subst_lin,
    trivial,
};
use hi_kernel::proofcheck::{
    LawSig, PCtx, ProofEnv, STEP_DECIDE, STEP_HYP, STEP_HYP_REV, STEP_LAW, STEP_REVERT,
    STEP_THEORY, STEP_UNFOLD, theorem_goal,
};
use hi_kernel::KEnv;
use hi_solver::DEFAULT_TIMEOUT;
use hi_syntax::{Expr, ExprKind, Tactic};

use crate::prover::{DecisionMode, ProveOpts, certify_with, proves};
use crate::smtlib::render_smtlib;

const MAX_SIMP_STEPS: usize = 128;
const MAX_AUTO_SPLITS: usize = 2;
const MAX_UNFOLD_CASES: usize = 32;
const MAX_RESOLVE: usize = 32;
const MAX_THEORY_DEPTH: usize = 8;
const MAX_LITERAL_BYTES: usize = 4096;
const MAX_CONST_STEPS: usize = 64;

struct EvalCtx<'a> {
    known: &'a DetHashMap<String, LinExpr>,
    facts: Option<&'a [String]>,
    resolve: Option<&'a DetHashSet<String>>,
    speculate: Option<&'a mut DetHashSet<String>>,
    resolving: usize,
    resolved: usize,
}

impl<'a> EvalCtx<'a> {
    fn plain(known: &'a DetHashMap<String, LinExpr>) -> Self {
        Self {
            known,
            facts: None,
            resolve: None,
            speculate: None,
            resolving: 0,
            resolved: 0,
        }
    }

    fn drop_refuted(&self, guard: Option<&Formula>) -> bool {
        if self.resolving > 0 {
            return false;
        }
        let Some(g) = guard else {
            return false;
        };
        let Some(facts) = self.facts else {
            return false;
        };
        canon_text(&negate_formula(g))
            .ok()
            .is_some_and(|ng| proves(&ng, facts))
    }
}

/// Untrusted tactic prover synthesizing `hi_kernel::Proof` trees.
pub struct TacticProver<'a> {
    pub env: &'a KEnv<'a>,
    pub limit: usize,
    pub source: Hash,
    pub shared: bool,
    pub splits: usize,
    pub budget: Option<i64>,
    pub solvers: Vec<String>,
    pub canon: Option<&'a dyn Fn(&str) -> String>,
}

impl<'a> TacticProver<'a> {
    pub fn new(env: &'a KEnv<'a>, limit: usize, source: Hash) -> Self {
        Self {
            env,
            limit,
            source,
            shared: false,
            splits: 0,
            budget: None,
            solvers: Vec::new(),
            canon: None,
        }
    }

    pub fn with_budget(mut self, budget: u64) -> Self {
        if budget > 0 {
            self.budget = Some(budget.min(i32::MAX as u64) as i64);
        }
        self
    }

    pub fn with_solvers(mut self, solvers: Vec<String>) -> Self {
        self.solvers = solvers;
        self
    }

    fn step(&mut self) -> Result<(), KernelError> {
        if let Some(ref mut b) = self.budget {
            if *b <= 0 {
                return Err(KernelError::msg("proof budget exhausted"));
            }
            *b -= 1;
        }
        Ok(())
    }

    fn proof_env(&self) -> ProofEnv<'a> {
        ProofEnv::with_limit(self.env, self.limit)
    }

    /// Synthesizes a `Proof` for `goal` under `c` running `tactics` left-to-right.
    pub fn prove(
        &mut self,
        goal: &Formula,
        c: &PCtx,
        tactics: &[Tactic],
    ) -> Result<Proof, KernelError> {
        self.step()?;
        if tactics.is_empty() {
            return self.auto(goal, c);
        }
        let t = &tactics[0];
        let rest = &tactics[1..];

        let closing = |p: Proof, shared: bool| -> Result<Proof, KernelError> {
            if !rest.is_empty() && !shared {
                return Err(KernelError::msg(format!(
                    "{} closes the goal; no goal remains for {}",
                    t.name, rest[0].name
                )));
            }
            Ok(p)
        };

        match t.name.as_str() {
            "refl" => {
                if !trivial(goal) {
                    return Err(KernelError::msg(format!(
                        "refl does not prove {goal}: its sides are not equal"
                    )));
                }
                closing(
                    Proof {
                        kind: ProofKind::Refl,
                        span: t.span,
                        ..Proof::default()
                    },
                    self.shared,
                )
            }
            "assumption" => {
                let key = formula_key(goal);
                for h in &c.hyps {
                    if let Ok(f) = parse_formula(h)
                        && formula_key(&f) == key
                    {
                        return closing(
                            Proof {
                                kind: ProofKind::Assumption,
                                formula: h.clone(),
                                span: t.span,
                                ..Proof::default()
                            },
                            self.shared,
                        );
                    }
                }
                Err(KernelError::msg(format!(
                    "no hypothesis in context is {goal}"
                )))
            }
            "linarith" => {
                let p = self.decide(goal, c, &t.name, t.span, DecisionMode::Rational)?;
                closing(p, self.shared)
            }
            "omega" => {
                let p = self.decide(goal, c, &t.name, t.span, DecisionMode::Integer)?;
                closing(p, self.shared)
            }
            "cegis" => {
                let p = self.decide(goal, c, &t.name, t.span, DecisionMode::Cegis)?;
                closing(p, self.shared)
            }
            "smt" => {
                let p = self.smt(goal, c, t.span)?;
                closing(p, self.shared)
            }
            "simp" | "rewrite" | "rw" | "unfold" => {
                let (mut steps, cur, next_ctx) = self.rewrites(goal, c, t)?;
                let p = Proof {
                    kind: ProofKind::Simp,
                    args: steps.clone(),
                    span: t.span,
                    ..Proof::default()
                };
                if trivial(&cur) {
                    return closing(p, self.shared);
                }
                if rest.is_empty() && t.name == "simp" {
                    return Err(KernelError::msg(format!(
                        "simp could not prove {goal} (it reduces to {cur})"
                    )));
                }
                let mut next = self.prove(&cur, &next_ctx, rest).map_err(|e| {
                    if rest.is_empty() {
                        KernelError::msg(format!("{} leaves {cur} to prove: {e}", t.name))
                    } else {
                        e
                    }
                })?;
                next.goal = cur.to_string();
                steps.push(next);
                Ok(Proof {
                    kind: ProofKind::Simp,
                    args: steps,
                    span: t.span,
                    ..Proof::default()
                })
            }
            "exact" => {
                if t.args.is_empty() {
                    return Err(KernelError::msg("exact needs the name of a law"));
                }
                let rw_tac = Tactic {
                    name: "rewrite".to_string(),
                    args: t.args.clone(),
                    terms: Vec::new(),
                    span: t.span,
                };
                let (steps, cur, _) = self.rewrites(goal, c, &rw_tac).map_err(|e| {
                    KernelError::msg(format!("exact {}: {e}", t.args.join(" ")))
                })?;
                if !trivial(&cur) {
                    return Err(KernelError::msg(format!(
                        "exact {} leaves {cur}",
                        t.args.join(" ")
                    )));
                }
                closing(
                    Proof {
                        kind: ProofKind::Simp,
                        args: steps,
                        span: t.span,
                        ..Proof::default()
                    },
                    self.shared,
                )
            }
            "induction" | "cases" => {
                let x = induction_var(goal, c, t)?;
                let gen_vars: Vec<String> = if t.args.len() > 1 {
                    t.args[1..].to_vec()
                } else {
                    Vec::new()
                };
                let cases = self.induction_cases(goal, c, &x, &gen_vars)?;
                let mut args = Vec::with_capacity(cases.len());
                let saved = self.shared;
                self.shared = true;
                for (cname, cgoal, cctx) in cases {
                    let res = self.prove(&cgoal, &cctx, rest);
                    let mut sub = match res {
                        Ok(s) => s,
                        Err(e) => {
                            self.shared = saved;
                            return Err(KernelError::msg(format!(
                                "induction case {cname}: {e}"
                            )));
                        }
                    };
                    sub.goal = cgoal.to_string();
                    args.push(sub);
                }
                self.shared = saved;
                Ok(Proof {
                    kind: ProofKind::Induction,
                    tactic: x,
                    formula: gen_vars.join(" "),
                    args,
                    span: t.span,
                    ..Proof::default()
                })
            }
            "have" => self.have(goal, c, t, rest),
            "congr" => {
                let p = self.congr(goal, c, t.span)?;
                closing(p, self.shared)
            }
            "intro" => {
                if t.args.len() != 1 {
                    return Err(KernelError::msg(
                        "intro needs the name of the variable it introduces",
                    ));
                }
                let x = &t.args[0];
                let (body, cc) = self.intro_case(goal, c, x)?;
                let mut sub = self.prove(&body, &cc, rest)?;
                sub.goal = body.to_string();
                Ok(Proof {
                    kind: ProofKind::Intro,
                    tactic: x.clone(),
                    args: vec![sub],
                    span: t.span,
                    ..Proof::default()
                })
            }
            other => Err(KernelError::msg(format!("unsupported proof tactic {other:?}"))),
        }
    }

    pub fn auto(&mut self, goal: &Formula, c: &PCtx) -> Result<Proof, KernelError> {
        if trivial(goal) {
            return Ok(Proof {
                kind: ProofKind::Refl,
                ..Proof::default()
            });
        }
        let key = formula_key(goal);
        for h in &c.hyps {
            if let Ok(f) = parse_formula(h)
                && formula_key(&f) == key
            {
                return Ok(Proof {
                    kind: ProofKind::Assumption,
                    formula: h.clone(),
                    ..Proof::default()
                });
            }
        }
        match self.decide(goal, c, "auto", Span::ZERO, DecisionMode::Full) {
            Ok(p) => Ok(p),
            Err(e) if e.to_string().contains("budget exhausted") => Err(e),
            Err(_first_err) => {
                let simp_err = match self.simp_close(goal, c, &[]) {
                    Ok(p) => return Ok(p),
                    Err(e) => e,
                };
                let uh = self.unfolding_hyps(c);
                if !uh.is_empty()
                    && let Ok(p) = self.simp_close(goal, c, &uh)
                {
                    return Ok(p);
                }
                if let Ok(p) = self.split_cases(goal, c) {
                    return Ok(p);
                }
                Err(simp_err)
            }
        }
    }

    fn simp_close(
        &mut self,
        goal: &Formula,
        c: &PCtx,
        revert: &[String],
    ) -> Result<Proof, KernelError> {
        let mut cur = goal.clone();
        let mut ctx = c.clone();
        let mut steps = Vec::new();
        for h in revert {
            let step = Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_REVERT.to_string(),
                formula: h.clone(),
                ..Proof::default()
            };
            let next = self.apply_rewrite(&cur, &step, &ctx)?;
            steps.push(step);
            cur = next;
            ctx = ctx.without(h);
        }
        let simp_tac = Tactic {
            name: "simp".to_string(),
            args: Vec::new(),
            terms: Vec::new(),
            span: Span::ZERO,
        };
        let (more, cur, ctx) = self.rewrites(&cur, &ctx, &simp_tac)?;
        if steps.len() + more.len() == 0 {
            return Err(KernelError::msg(format!("cannot prove {goal}")));
        }
        steps.extend(more);
        if trivial(&cur) {
            return Ok(Proof {
                kind: ProofKind::Simp,
                args: steps,
                ..Proof::default()
            });
        }
        let mut closing = self
            .decide(&cur, &ctx, "auto", Span::ZERO, DecisionMode::Full)
            .map_err(|e| {
                KernelError::msg(format!("cannot prove {goal} (it reduces to {cur}): {e}"))
            })?;
        closing.goal = cur.to_string();
        steps.push(closing);
        Ok(Proof {
            kind: ProofKind::Simp,
            args: steps,
            ..Proof::default()
        })
    }

    fn unfolding_hyps(&self, c: &PCtx) -> Vec<String> {
        let mut out = Vec::new();
        for h in &c.hyps {
            let Ok(f) = parse_formula(h) else {
                continue;
            };
            let mut atoms = det_set();
            formula_atoms(&f, &mut atoms);
            for a in atoms {
                if let Some((head, _)) = split_app(&a)
                    && self.is_unfoldable(head)
                {
                    out.push(h.clone());
                    break;
                }
            }
        }
        out
    }

    fn split_cases(&mut self, goal: &Formula, c: &PCtx) -> Result<Proof, KernelError> {
        if self.splits >= MAX_AUTO_SPLITS {
            return Err(KernelError::msg("case analysis depth exhausted"));
        }
        let mut vars = det_set();
        formula_vars(goal, &mut vars);
        let mut cands = Vec::new();
        for x in vars {
            let Some(ty) = c.vars.get(&x) else {
                continue;
            };
            if is_int_type(ty) || is_nat_type(ty) {
                continue;
            }
            let b = type_base(ty);
            if b.kind == TermKind::Con && self.env.data.contains_key(&b.name) {
                cands.push(x);
            }
        }
        cands.sort_unstable();
        self.splits += 1;
        for x in cands {
            let Ok(cases) = self.induction_cases(goal, c, &x, &[]) else {
                continue;
            };
            let mut args = Vec::with_capacity(cases.len());
            let mut ok = true;
            for (_, cgoal, cctx) in cases {
                match self.auto(&cgoal, &cctx) {
                    Ok(mut sub) => {
                        sub.goal = cgoal.to_string();
                        args.push(sub);
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                self.splits -= 1;
                return Ok(Proof {
                    kind: ProofKind::Induction,
                    tactic: x,
                    args,
                    ..Proof::default()
                });
            }
        }
        self.splits -= 1;
        Err(KernelError::msg("no case analysis proves the goal"))
    }

    fn decide(
        &mut self,
        goal: &Formula,
        c: &PCtx,
        tactic_name: &str,
        span: Span,
        mode: DecisionMode,
    ) -> Result<Proof, KernelError> {
        let text = canon_text(goal)?;
        let mut hyps = c.hyps.clone();
        hyps.extend(context_facts(goal, c));
        let ints = relevant_ints(goal, c);
        let (cert, _) = certify_with(
            &text,
            &hyps,
            &ints,
            self.source,
            ProveOpts {
                mode,
                budget: self.budget.as_mut(),
            },
        )
        .map_err(|e| KernelError::msg(format!("{tactic_name} cannot prove {text}: {e}")))?;
        Ok(Proof {
            kind: ProofKind::Smt,
            goal: text,
            cert: Some(Box::new(cert)),
            span,
            ..Proof::default()
        })
    }

    fn smt(&mut self, goal: &Formula, c: &PCtx, span: Span) -> Result<Proof, KernelError> {
        let text = canon_text(goal)?;
        let mut names = self.solvers.clone();
        if names.is_empty()
            && let Some(n) = hi_solver::available(&["z3", "cvc5"])
        {
            names.push(n);
        }
        if names.is_empty() {
            return Err(KernelError::msg(
                "smt needs an external SMT solver (z3 or cvc5) on PATH, and none is installed; omega, linarith and cegis decide in-process",
            ));
        }
        let ints = relevant_ints(goal, c);
        let mut hyps = c.hyps.clone();
        hyps.extend(range_facts(&ints));
        let script = render_smtlib(&text, &hyps)
            .map_err(|e| KernelError::msg(format!("smt: {e}")))?;
        let mut in_core = det_set();
        for name in &names {
            if hi_solver::available(&[name.as_str()]).is_none() {
                return Err(KernelError::msg(format!(
                    "smt needs {name}, which is not installed"
                )));
            }
        }
        if names.len() == 2 {
            let dual_res = if names[0] == "z3" && names[1] == "cvc5" {
                hi_solver::cross_check_dual(&script, true, DEFAULT_TIMEOUT)
            } else {
                hi_solver::cross_check_pair(&names[0], &names[1], &script, true, DEFAULT_TIMEOUT)
            };
            let dual = match dual_res {
                Ok(d) => d,
                Err(hi_solver::SolverError::Disagreement {
                    first_solver,
                    first_status,
                    second_solver,
                    second_status,
                    ..
                }) => {
                    return Err(KernelError::msg(format!(
                        "smt: Axiom A7 solver disagreement on {text}: {first_solver} returned {first_status} while {second_solver} returned {second_status}"
                    )));
                }
                Err(e) => return Err(KernelError::msg(format!("smt: {e}"))),
            };
            for ans in [&dual.first, &dual.second] {
                if ans.status == hi_solver::Status::Sat {
                    return Err(KernelError::msg(format!(
                        "smt: {} refutes {text}; counterexample: {}",
                        ans.solver, ans.model
                    )));
                }
                if ans.status == hi_solver::Status::Unsat {
                    for label in &ans.core {
                        in_core.insert(label.clone());
                    }
                }
            }
            if dual.first.status != hi_solver::Status::Unsat
                && dual.second.status != hi_solver::Status::Unsat
            {
                return Err(KernelError::msg(format!(
                    "smt: {} cannot decide {text} (unknown)",
                    names.join(" and ")
                )));
            }
        } else {
            let mut saw_sat: Option<(String, String)> = None;
            let mut saw_unsat: Option<String> = None;
            let mut saw_unknown: Option<String> = None;
            for name in &names {
                let ans = hi_solver::decide(name, &script, true, DEFAULT_TIMEOUT)
                    .map_err(|e| KernelError::msg(format!("smt: {e}")))?;
                match ans.status {
                    hi_solver::Status::Sat => {
                        if saw_sat.is_none() {
                            saw_sat = Some((name.clone(), ans.model));
                        }
                    }
                    hi_solver::Status::Unsat => {
                        if saw_unsat.is_none() {
                            saw_unsat = Some(name.clone());
                        }
                        for label in ans.core {
                            in_core.insert(label);
                        }
                    }
                    hi_solver::Status::Unknown => {
                        if saw_unknown.is_none() {
                            saw_unknown = Some(name.clone());
                        }
                    }
                }
            }
            if let (Some((sat_name, _)), Some(unsat_name)) = (&saw_sat, &saw_unsat) {
                return Err(KernelError::msg(format!(
                    "smt: Axiom A7 solver disagreement on {text}: {sat_name} returned sat while {unsat_name} returned unsat"
                )));
            }
            if let Some((sat_name, model)) = saw_sat {
                return Err(KernelError::msg(format!(
                    "smt: {sat_name} refutes {text}; counterexample: {model}"
                )));
            }
            if saw_unsat.is_none() {
                let who = saw_unknown.unwrap_or_else(|| names.join(" and "));
                return Err(KernelError::msg(format!(
                    "smt: {who} cannot decide {text} (unknown)"
                )));
            }
        }
        let used: Vec<String> = c
            .hyps
            .iter()
            .enumerate()
            .filter(|(i, _)| in_core.contains(&format!("h{i}")))
            .map(|(_, h)| h.clone())
            .collect();
        let res = certify_with(
            &text,
            &used,
            &ints,
            self.source,
            ProveOpts {
                mode: DecisionMode::Cegis,
                budget: self.budget.as_mut(),
            },
        );
        let (cert, _) = match res {
            Ok(v) => v,
            Err(e) if !e.to_string().contains("budget exhausted") && used.len() < c.hyps.len() => {
                certify_with(
                    &text,
                    &c.hyps,
                    &ints,
                    self.source,
                    ProveOpts {
                        mode: DecisionMode::Cegis,
                        budget: self.budget.as_mut(),
                    },
                )
                .map_err(|e2| {
                    KernelError::msg(format!(
                        "smt: {} proves {text}, but no certificate the kernel replays was found: {e2}",
                        names.join(" and ")
                    ))
                })?
            }
            Err(e) => {
                return Err(KernelError::msg(format!(
                    "smt: {} proves {text}, but no certificate the kernel replays was found: {e}",
                    names.join(" and ")
                )));
            }
        };
        Ok(Proof {
            kind: ProofKind::Smt,
            goal: text,
            cert: Some(Box::new(cert)),
            span,
            ..Proof::default()
        })
    }

    fn congr(&mut self, goal: &Formula, c: &PCtx, span: Span) -> Result<Proof, KernelError> {
        let fail = || {
            KernelError::msg(format!(
                "congr proves an equation between applications of one function, not {goal}"
            ))
        };
        if goal.kind != LogicOp::Atom || goal.comp != CompOp::Eq {
            return Err(fail());
        }
        let l = goal.left.as_ref().and_then(single_atom).ok_or_else(fail)?;
        let r = goal.right.as_ref().and_then(single_atom).ok_or_else(fail)?;
        let (hl, al) = split_app(l).ok_or_else(fail)?;
        let (hr, ar) = split_app(r).ok_or_else(fail)?;
        if hl != hr || al.len() != ar.len() {
            return Err(fail());
        }
        let mut args = Vec::new();
        for (sa, sb) in al.into_iter().zip(ar) {
            if sa == sb {
                continue;
            }
            let a = parse_lin_text(sa)?;
            let b = parse_lin_text(sb)?;
            if single_atom(&a).is_none() {
                return Err(KernelError::msg(format!(
                    "congr: the argument {a} is not an atom"
                )));
            }
            let eq = atom_f(a, CompOp::Eq, b);
            let mut sub = self
                .prove(&eq, c, &[])
                .map_err(|e| KernelError::msg(format!("congr: {e}")))?;
            sub.goal = canon_text(&eq)?;
            args.push(sub);
        }
        if args.is_empty() {
            return Ok(Proof {
                kind: ProofKind::Refl,
                span,
                ..Proof::default()
            });
        }
        Ok(Proof {
            kind: ProofKind::Congr,
            args,
            span,
            ..Proof::default()
        })
    }

    fn have(
        &mut self,
        goal: &Formula,
        c: &PCtx,
        t: &Tactic,
        rest: &[Tactic],
    ) -> Result<Proof, KernelError> {
        let mut specs: Vec<(String, Vec<LinExpr>)> = Vec::new();
        for expr in &t.terms {
            match self.have_term(expr, c) {
                Ok(pair) => specs.push(pair),
                Err(e) => {
                    if self.shared {
                        continue;
                    }
                    return Err(e);
                }
            }
        }
        if specs.is_empty() && !t.args.is_empty() {
            let head = t.args[0].clone();
            let args: Vec<LinExpr> = t.args[1..]
                .iter()
                .map(|s| parse_lin_text(s))
                .collect::<Result<_, _>>()?;
            specs.push((head, args));
        }
        if specs.is_empty() {
            if self.shared {
                return self.prove(goal, c, rest);
            }
            return Err(KernelError::msg("have needs the law application to instantiate"));
        }

        let mut facts: Vec<(String, String)> = Vec::new();
        let mut cur = c.clone();
        for (raw_head, arg_lins) in specs {
            // If an argument references a case field not bound in this case (e.g. `x.1` in `Nil`),
            // skip this `have` when running a shared script across induction/cases branches.
            let all_args_bound = arg_lins.iter().all(|l| self.lin_vars_defined(l, &cur));
            if !all_args_bound {
                if self.shared {
                    continue;
                }
                return Err(KernelError::msg(format!(
                    "have {raw_head}: argument variable is not in scope"
                )));
            }
            let law = if cur.laws.contains_key(&raw_head) {
                raw_head
            } else if let Some(canon_fn) = self.canon {
                if self.env.decl_by_name(&raw_head).is_some() {
                    raw_head
                } else {
                    canon_fn(&raw_head)
                }
            } else {
                raw_head
            };
            let inst_str = if arg_lins.is_empty() {
                law.clone()
            } else {
                app_atom(&law, &arg_lins).to_string()
            };
            match self.have_fact(&law, &inst_str, &cur) {
                Ok(fact) => {
                    facts.push((law, inst_str));
                    cur = cur.add(&[fact]);
                }
                Err(e) => {
                    if self.shared {
                        continue;
                    }
                    return Err(e);
                }
            }
        }

        let mut p = self.prove(goal, &cur, rest)?;
        for (law, inst_str) in facts.into_iter().rev() {
            p.goal = goal.to_string();
            p = Proof {
                kind: ProofKind::Have,
                tactic: law,
                formula: inst_str,
                args: vec![p],
                span: t.span,
                ..Proof::default()
            };
        }
        Ok(p)
    }

    fn lin_vars_defined(&self, l: &LinExpr, c: &PCtx) -> bool {
        let mut vars = det_set();
        for k in l.coeff.keys() {
            atom_vars(k, &mut vars);
        }
        for v in vars {
            if !c.vars.contains_key(&v)
                && self.env.decl_by_name(&v).is_none()
                && !self.env.ctors.contains_key(&v)
                && hi_kernel::ast::builtin_type(&v).is_none()
            {
                return false;
            }
        }
        true
    }

    fn have_term(&self, e: &Expr, c: &PCtx) -> Result<(String, Vec<LinExpr>), KernelError> {
        let mut head_expr = e;
        let mut raw_args: Vec<&Expr> = Vec::new();
        while head_expr.kind == ExprKind::App {
            for a in head_expr.args.iter().rev() {
                raw_args.push(a);
            }
            let Some(fn_e) = head_expr.fn_expr.as_deref() else {
                break;
            };
            head_expr = fn_e;
        }
        raw_args.reverse();
        let head = dotted_name(head_expr).ok_or_else(|| {
            KernelError::msg("have expects a law or function application")
        })?;
        let mut lins = Vec::with_capacity(raw_args.len());
        for a in raw_args {
            lins.push(self.syntax_expr_to_lin(a, c)?);
        }
        Ok((head, lins))
    }

    fn syntax_expr_to_lin(&self, e: &Expr, c: &PCtx) -> Result<LinExpr, KernelError> {
        match e.kind {
            ExprKind::Lit => match e.lit {
                hi_syntax::LitKind::String => Ok(lin_atom(&string_atom(&e.text))),
                _ => {
                    let n = parse_num(&e.text)?;
                    Ok(lin_const(n))
                }
            },
            ExprKind::Ident | ExprKind::Field => {
                let n = dotted_name(e).ok_or_else(|| {
                    KernelError::msg("unsupported field expression in tactic term")
                })?;
                if c.vars.contains_key(&n) {
                    return Ok(lin_atom(&n));
                }
                if let Some(resolved) = resolve_case_field(&n, &c.vars) {
                    return Ok(lin_atom(&resolved));
                }
                let name = if self.env.decl_by_name(&n).is_some() {
                    n
                } else if let Some(canon_fn) = self.canon {
                    canon_fn(&n)
                } else {
                    n
                };
                Ok(lin_atom(&name))
            }
            ExprKind::Unary if e.name == "-" => {
                let val = e
                    .value
                    .as_deref()
                    .ok_or_else(|| KernelError::msg("malformed unary negation"))?;
                let l = self.syntax_expr_to_lin(val, c)?;
                let mut zero = LinExpr::default();
                add_lin_checked(&mut zero, &l, -1)?;
                Ok(zero)
            }
            ExprKind::Op if !e.args.is_empty() => {
                let lhs = e
                    .fn_expr
                    .as_deref()
                    .ok_or_else(|| KernelError::msg("malformed binary expression"))?;
                let l = self.syntax_expr_to_lin(lhs, c)?;
                let r = self.syntax_expr_to_lin(&e.args[0], c)?;
                match e.name.as_str() {
                    "+" => {
                        let mut out = l;
                        add_lin_checked(&mut out, &r, 1)?;
                        Ok(out)
                    }
                    "-" => {
                        let mut out = l;
                        add_lin_checked(&mut out, &r, -1)?;
                        Ok(out)
                    }
                    "*" => mul_lin(&l, &r),
                    "/" => div_value(&l, &r, false),
                    "%" => div_value(&l, &r, true),
                    other => Err(KernelError::msg(format!(
                        "unsupported operator {other:?} in tactic term"
                    ))),
                }
            }
            ExprKind::App => {
                let (mut head, args) = self.have_term(e, c)?;
                if !c.vars.contains_key(&head)
                    && self.env.decl_by_name(&head).is_none()
                    && let Some(canon_fn) = self.canon
                {
                    head = canon_fn(&head);
                }
                let head = logical_builtin(&head);
                Ok(app_atom(head, &args))
            }
            _ => Err(KernelError::msg("unsupported expression in tactic term")),
        }
    }

    fn rewrites(
        &mut self,
        goal: &Formula,
        c: &PCtx,
        t: &Tactic,
    ) -> Result<(Vec<Proof>, Formula, PCtx), KernelError> {
        let mut cur = goal.clone();
        let mut ctx = c.clone();
        if t.name != "simp" {
            let mut steps = Vec::new();
            for raw_name in &t.args {
                let name = if let Some(cf) = self.canon {
                    if self.env.decl_by_name(raw_name).is_some() {
                        raw_name.clone()
                    } else {
                        cf(raw_name)
                    }
                } else {
                    raw_name.clone()
                };
                let kind = if t.name == "unfold"
                    || self
                        .env
                        .decl_by_name(&name)
                        .is_some_and(|d| d.kind == "fn")
                {
                    STEP_UNFOLD
                } else {
                    STEP_LAW
                };
                let mut step = Proof {
                    kind: ProofKind::Rewrite,
                    tactic: kind.to_string(),
                    formula: name,
                    span: t.span,
                    ..Proof::default()
                };
                self.locate(&cur, &mut step, &ctx)?;
                let next = self.apply_rewrite(&cur, &step, &ctx)?;
                steps.push(step);
                cur = next;
            }
            for expr in &t.terms {
                if t.name != "unfold" {
                    return Err(KernelError::msg(format!(
                        "{} takes the names of the laws or functions to use",
                        t.name
                    )));
                }
                let (mut head, args) = self.have_term(expr, &ctx)?;
                if args.is_empty() {
                    return Err(KernelError::msg(format!(
                        "unfold ({head} …) names an application in full"
                    )));
                }
                if let Some(cf) = self.canon {
                    head = cf(&head);
                }
                let head_str = logical_builtin(&head).to_string();
                let at = app_atom(&head_str, &args).to_string();
                let hyps_snapshot = ctx.hyps.clone();
                for h in hyps_snapshot {
                    if let Ok(f) = parse_formula(&h)
                        && mentions_atom(&f, &at)
                    {
                        let step = Proof {
                            kind: ProofKind::Rewrite,
                            tactic: STEP_REVERT.to_string(),
                            formula: h.clone(),
                            span: t.span,
                            ..Proof::default()
                        };
                        let next = self.apply_rewrite(&cur, &step, &ctx)?;
                        steps.push(step);
                        cur = next;
                        ctx = ctx.without(&h);
                    }
                }
                if self.shared && !mentions_atom(&cur, &at) {
                    continue;
                }
                let step = if self.theory_cases(&at).is_some()
                    && self.env.decl_by_name(&head_str).is_none()
                {
                    Proof {
                        kind: ProofKind::Rewrite,
                        tactic: STEP_THEORY.to_string(),
                        goal: at,
                        span: t.span,
                        ..Proof::default()
                    }
                } else {
                    let resolved_steps = self
                        .unfold_speculate(&cur, &head_str, &ctx, &at)
                        .map(|(_, rs)| rs)
                        .unwrap_or_default();
                    Proof {
                        kind: ProofKind::Rewrite,
                        tactic: STEP_UNFOLD.to_string(),
                        formula: head_str,
                        goal: at,
                        args: resolved_steps,
                        span: t.span,
                        ..Proof::default()
                    }
                };
                let next = self.apply_rewrite(&cur, &step, &ctx)?;
                steps.push(step);
                cur = next;
            }
            if steps.is_empty() && !(self.shared && !t.terms.is_empty()) {
                return Err(KernelError::msg(format!(
                    "{} needs the names of the laws or functions to use",
                    t.name
                )));
            }
            return Ok((steps, cur, ctx));
        }

        // `simp` search loop
        let mut seen = det_set();
        seen.insert(formula_key(&cur));
        let mut steps = Vec::new();
        while steps.len() < MAX_SIMP_STEPS && !trivial(&cur) {
            let mut applied = false;
            for mut step in self.simp_candidates(&cur, &ctx, &t.args) {
                self.step()?;
                if self.locate(&cur, &mut step, &ctx).is_err() {
                    continue;
                }
                let Ok(next) = self.apply_rewrite(&cur, &step, &ctx) else {
                    continue;
                };
                if step.tactic == STEP_THEORY && mentions_atom(&next, &step.goal) {
                    continue;
                }
                let key = formula_key(&next);
                if !seen.insert(key) {
                    continue;
                }
                steps.push(step);
                cur = next;
                applied = true;
                break;
            }
            if !applied {
                break;
            }
        }
        if !trivial(&cur) {
            let step = Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_DECIDE.to_string(),
                ..Proof::default()
            };
            if let Ok(next) = self.apply_rewrite(&cur, &step, &ctx)
                && formula_key(&next) != formula_key(&cur)
            {
                steps.push(step);
                cur = next;
            }
        }
        Ok((steps, cur, ctx))
    }

    fn simp_candidates(&self, goal: &Formula, c: &PCtx, laws: &[String]) -> Vec<Proof> {
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        let mut out = Vec::new();

        for raw_l in laws {
            let l = if self.env.decl_by_name(raw_l).is_some() {
                raw_l.clone()
            } else if let Some(cf) = self.canon {
                cf(raw_l)
            } else {
                raw_l.clone()
            };
            out.push(Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_LAW.to_string(),
                formula: l,
                ..Proof::default()
            });
        }

        for h in &c.hyps {
            let Ok(f) = parse_formula(h) else {
                continue;
            };
            if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
                continue;
            }
            let (Some(fl), Some(fr)) = (&f.left, &f.right) else {
                continue;
            };
            for dir in [STEP_HYP, STEP_HYP_REV] {
                let (from, to) = if dir == STEP_HYP_REV {
                    (fr, fl)
                } else {
                    (fl, fr)
                };
                let Some(x) = single_atom(from) else {
                    continue;
                };
                if !atoms.contains(x) {
                    continue;
                }
                if self.count_calls(&to.to_string()) > self.count_calls(x) {
                    continue;
                }
                let mut inner = det_set();
                formula_atoms(&atom_f(to.clone(), CompOp::Eq, LinExpr::default()), &mut inner);
                if inner.contains(x) {
                    continue;
                }
                out.push(Proof {
                    kind: ProofKind::Rewrite,
                    tactic: dir.to_string(),
                    formula: h.clone(),
                    ..Proof::default()
                });
            }
        }

        // Theory candidates sorted by atom key
        let mut sorted_atoms: Vec<String> = atoms.iter().cloned().collect();
        sorted_atoms.sort_unstable();
        for a in &sorted_atoms {
            if self.theory_cases(a).is_some() {
                out.push(Proof {
                    kind: ProofKind::Rewrite,
                    tactic: STEP_THEORY.to_string(),
                    goal: a.clone(),
                    ..Proof::default()
                });
            }
        }

        // Unfoldable function heads sorted by name
        let mut heads = det_set();
        for k in &atoms {
            if let Some((h, _)) = split_app(k) {
                heads.insert(h.to_string());
            } else if let Some(d) = self.env.decl_by_name(k)
                && d.kind == "fn"
                && d.params.is_empty()
            {
                heads.insert(k.clone());
            }
        }
        let mut names: Vec<String> = heads.into_iter().collect();
        names.sort_unstable();
        for h in names {
            if self.is_unfoldable(&h) {
                out.push(Proof {
                    kind: ProofKind::Rewrite,
                    tactic: STEP_UNFOLD.to_string(),
                    formula: h,
                    ..Proof::default()
                });
            }
        }
        out
    }

    fn count_calls(&self, text: &str) -> usize {
        let bytes = text.as_bytes();
        let mut n = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if b != b'(' {
                continue;
            }
            let mut j = i;
            while j > 0 && !matches!(bytes[j - 1], b' ' | b'(' | b',' | b'*' | b'+' | b'-') {
                j -= 1;
            }
            let head = &text[j..i];
            if !head.is_empty() && !self.env.ctors.contains_key(head) {
                n += 1;
            }
        }
        n
    }

    fn is_unfoldable(&self, fn_name: &str) -> bool {
        let Some(d) = self.env.decl_by_name(fn_name) else {
            return false;
        };
        d.kind == "fn"
            && d.body.is_some()
            && !d.is_partial()
            && d.effect.tail.is_empty()
            && d.effect.labels.iter().all(|l| l == "alloc")
            && !d.has_modifier("instance")
    }

    fn locate(&self, goal: &Formula, step: &mut Proof, c: &PCtx) -> Result<(), KernelError> {
        match step.tactic.as_str() {
            STEP_LAW => {
                step.goal = self.find_law(goal, &step.formula, c)?;
            }
            STEP_UNFOLD => {
                let (at, resolved) = self.find_unfold(goal, &step.formula, c)?;
                step.goal = at;
                step.args = resolved;
            }
            _ => {}
        }
        Ok(())
    }

    fn find_law(&self, goal: &Formula, law: &str, c: &PCtx) -> Result<String, KernelError> {
        let mut last = KernelError::msg(format!("no instance of law {law} in the goal"));
        for k in sorted_atoms(goal) {
            if split_app(&k).is_none() {
                continue;
            }
            match self.law_in(goal, law, &k, c) {
                Ok(_) => return Ok(k),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    fn find_unfold(
        &self,
        goal: &Formula,
        fn_name: &str,
        c: &PCtx,
    ) -> Result<(String, Vec<Proof>), KernelError> {
        let mut last = KernelError::msg(format!("no application of {fn_name} to unfold"));
        let is_method = self.is_class_projection(fn_name);
        for k in sorted_atoms(goal) {
            let matches_head = split_app(&k).is_some_and(|(h, _)| h == fn_name) || k == fn_name;
            if !matches_head {
                continue;
            }
            let (alts, resolved) = match self.unfold_speculate(goal, fn_name, c, &k) {
                Ok(a) => a,
                Err(e) => {
                    last = e;
                    continue;
                }
            };
            let mut pruned = alts;
            if pruned.len() > 1 {
                let mut facts = c.hyps.clone();
                facts.extend(self.context_facts_with_results(goal, c));
                pruned = prune_cases(pruned, &facts);
            }
            let args: Vec<&str> = split_app(&k).map(|(_, a)| a).unwrap_or_default();
            if !is_method
                && pruned.len() > 1
                && recurses_in(&pruned, fn_name)
                && !self.has_ctor_arg(&args)
            {
                last = KernelError::msg(format!("{k} is recursive and its case is not decided"));
                continue;
            }
            return Ok((k, resolved));
        }
        Err(last)
    }

    fn is_class_projection(&self, name: &str) -> bool {
        let Some(d) = self.env.decl_by_name(name) else {
            return false;
        };
        if d.kind != "fn" || d.params.is_empty() {
            return false;
        }
        let Some(bt) = d.params[0].ty.as_deref() else {
            return false;
        };
        let b = type_base(bt);
        if b.kind != TermKind::Con {
            return false;
        }
        self.env
            .decl_by_name(&b.name)
            .is_some_and(|dd| dd.kind == "data" && dd.has_modifier("class"))
    }

    fn has_ctor_arg(&self, args: &[&str]) -> bool {
        for a in args {
            let Ok(l) = parse_lin_text(a) else {
                continue;
            };
            let Some(key) = single_atom(&l) else {
                continue;
            };
            let head = split_app(key).map_or(key, |(h, _)| h);
            if self.env.ctors.contains_key(head) {
                return true;
            }
        }
        false
    }

    // -----------------------------------------------------------------------
    // Mirror of hi-kernel's proofcheck rules for step evaluation
    // -----------------------------------------------------------------------

    fn apply_rewrite(&self, goal: &Formula, step: &Proof, c: &PCtx) -> Result<Formula, KernelError> {
        match step.tactic.as_str() {
            STEP_DECIDE => Ok(self.context_simplify(goal, c)),
            STEP_REVERT => {
                let h = step.formula.trim();
                if !c.hyps.iter().any(|x| x == h) {
                    return Err(KernelError::msg(format!(
                        "revert {h:?}, which is not a hypothesis in context"
                    )));
                }
                let f = parse_formula(h)?;
                Ok(disj(vec![negate_formula(&f), goal.clone()]))
            }
            STEP_HYP | STEP_HYP_REV => {
                let h = step.formula.trim();
                if !c.hyps.iter().any(|x| x == h) {
                    return Err(KernelError::msg(format!(
                        "rewrite with {h:?}, which is not a hypothesis in context"
                    )));
                }
                let f = parse_formula(h)?;
                if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
                    return Err(KernelError::msg(format!("hypothesis {h} is not an equation")));
                }
                let (from, to) = if step.tactic == STEP_HYP_REV {
                    (f.right.as_ref().unwrap(), f.left.as_ref().unwrap())
                } else {
                    (f.left.as_ref().unwrap(), f.right.as_ref().unwrap())
                };
                let x = single_atom(from).ok_or_else(|| {
                    KernelError::msg(format!("the rewritten side of {h} is not an atom"))
                })?;
                let mut sub = det_map();
                sub.insert(x.to_string(), to.clone());
                subst_formula(goal, &sub)
            }
            STEP_UNFOLD => {
                let mut resolve = det_set();
                for r in &step.args {
                    if r.kind == ProofKind::Rewrite
                        && r.tactic == STEP_UNFOLD
                        && !r.goal.is_empty()
                    {
                        resolve.insert(r.goal.clone());
                    }
                }
                let alts = self.unfold_in(goal, &step.formula, c, &step.goal, &resolve)?;
                self.split_at(goal, &step.goal, &alts, c)
            }
            STEP_THEORY => {
                let alts = self.theory_cases(&step.goal).ok_or_else(|| {
                    KernelError::msg(format!("theory: no builtin axiom applies to {}", step.goal))
                })?;
                let rewritten = split_atoms(goal, &step.goal, &alts)?;
                Ok(self.context_simplify(&rewritten, c))
            }
            STEP_LAW => {
                let val = self.law_in(goal, &step.formula, &step.goal, c)?;
                let mut sub = det_map();
                sub.insert(step.goal.clone(), val);
                subst_formula(goal, &sub)
            }
            other => Err(KernelError::msg(format!("unknown rewrite step {other:?}"))),
        }
    }

    fn split_at(
        &self,
        goal: &Formula,
        key: &str,
        alts: &[GVal],
        c: &PCtx,
    ) -> Result<Formula, KernelError> {
        let mut parts = Vec::with_capacity(alts.len());
        for alt in alts {
            let mut sub = det_map();
            sub.insert(key.to_string(), alt.val.clone());
            let g = subst_formula(goal, &sub)?;
            match &alt.guard {
                None => parts.push(g),
                Some(guard) => parts.push(disj(vec![negate_formula(guard), g])),
            }
        }
        Ok(self.context_simplify(&conj(parts), c))
    }

    fn context_simplify(&self, f: &Formula, c: &PCtx) -> Formula {
        let mut ctx = c.hyps.clone();
        ctx.extend(self.result_facts_of(f, c));
        simplify_rec(f, &ctx, &det_map())
    }

    fn result_facts_of(&self, f: &Formula, c: &PCtx) -> Vec<String> {
        let empty = PCtx::default();
        self.facts_for_atoms(f, &empty, c)
    }

    fn context_facts_with_results(&self, goal: &Formula, c: &PCtx) -> Vec<String> {
        self.facts_for_atoms(goal, c, c)
    }

    fn facts_for_atoms(&self, goal: &Formula, atom_ctx: &PCtx, _type_ctx: &PCtx) -> Vec<String> {
        let mut facts = context_facts(goal, atom_ctx);
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        for h in &atom_ctx.hyps {
            if let Ok(f) = parse_formula(h) {
                formula_atoms(&f, &mut atoms);
            }
        }
        let mut keys: Vec<String> = atoms.into_iter().collect();
        keys.sort_unstable();
        for k in &keys {
            let Some((head, texts)) = split_app(k) else {
                continue;
            };
            let Some(d) = self.env.decl_by_name(head) else {
                continue;
            };
            if d.kind != "fn" {
                continue;
            }
            let Some(res_ty) = d.result.as_deref() else {
                continue;
            };
            let rt_params: Vec<&Binding> = d
                .params
                .iter()
                .filter(|b| b.mult != Mult::Erased)
                .collect();
            if rt_params.len() != texts.len() {
                continue;
            }
            let Ok(arg_lins) = texts
                .into_iter()
                .map(parse_lin_text)
                .collect::<Result<Vec<_>, _>>()
            else {
                continue;
            };
            let mut sub = det_map();
            let mut guards = Vec::new();
            let mut ok = true;
            for (p, l) in rt_params.iter().zip(&arg_lins) {
                if let Some(pt) = p.ty.as_deref() {
                    let preds = hi_kernel::vcgen::preds_of(pt);
                    if let Ok(pfs) = hi_kernel::vcgen::inst_preds(&preds, l, &sub) {
                        for pf in pfs {
                            if !trivial(&pf) {
                                guards.push(pf);
                            }
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                sub.insert(p.name.clone(), l.clone());
            }
            if !ok {
                continue;
            }
            for ct in &d.contracts {
                if ct.kind == "requires"
                    && let Some(ref rf) = ct.formula
                    && let Ok(sf) = subst_formula(rf, &sub)
                    && !trivial(&sf)
                {
                    guards.push(sf);
                }
            }
            let mut rpreds = hi_kernel::vcgen::preds_of(res_ty);
            if hi_kernel::ast::is_bool_type(res_ty) {
                rpreds.push(hi_kernel::vcgen::Pred {
                    var: "$v".to_string(),
                    formula: atom_f(lin_atom("$v"), CompOp::Ge, lin_const(0)),
                });
                rpreds.push(hi_kernel::vcgen::Pred {
                    var: "$v".to_string(),
                    formula: atom_f(lin_atom("$v"), CompOp::Le, lin_const(1)),
                });
            }
            if let Ok(rfs) = hi_kernel::vcgen::inst_preds(&rpreds, &lin_atom(k), &sub) {
                let premise = if guards.is_empty() {
                    None
                } else {
                    Some(negate_formula(&conj(guards)))
                };
                for rf in rfs {
                    let full = match &premise {
                        Some(p) => disj(vec![p.clone(), rf]),
                        None => rf,
                    };
                    if let Ok(t) = canon_text(&full)
                        && !facts.contains(&t)
                    {
                        facts.push(t);
                    }
                }
            }
        }
        facts
    }

    fn law_in(
        &self,
        goal: &Formula,
        law_name: &str,
        at: &str,
        _c: &PCtx,
    ) -> Result<LinExpr, KernelError> {
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        if !atoms.contains(at) {
            return Err(KernelError::msg(format!(
                "law {law_name}: target {at:?} does not occur in goal"
            )));
        }
        let d = self
            .env
            .decl_by_name(law_name)
            .ok_or_else(|| KernelError::msg(format!("law {law_name} is not declared")))?;
        let idx = self
            .env
            .decl_order
            .get(law_name)
            .copied()
            .unwrap_or(usize::MAX);
        if idx >= self.limit {
            return Err(KernelError::msg(format!(
                "law {law_name} is not declared before this theorem"
            )));
        }
        if d.contracts.iter().any(|ct| ct.kind == "requires") {
            return Err(KernelError::msg(format!(
                "law {law_name} is conditional; use `have` instead of `simp`"
            )));
        }
        let stmt = theorem_goal(d)
            .ok_or_else(|| KernelError::msg(format!("{law_name} is not a proposition")))?;
        if stmt.kind != LogicOp::Atom || stmt.comp != CompOp::Eq {
            return Err(KernelError::msg(format!("{law_name} is not an equation")));
        }
        let pat_key = single_atom(stmt.left.as_ref().unwrap()).ok_or_else(|| {
            KernelError::msg(format!("left side of {law_name} is not an application"))
        })?;
        let param_set: DetHashSet<String> = d
            .params
            .iter()
            .filter(|b| b.mult != Mult::Erased)
            .map(|b| b.name.clone())
            .collect();
        let mut sub = det_map();
        if !match_atom_pattern(pat_key, at, &param_set, &mut sub) {
            return Err(KernelError::msg(format!(
                "law {law_name} ({pat_key}) does not match {at}"
            )));
        }
        subst_lin(stmt.right.as_ref().unwrap(), &sub)
    }

    fn call_definition(
        &self,
        key: &str,
    ) -> Result<(&Term, DetHashMap<String, LinExpr>), KernelError> {
        let (head, texts) = split_app(key).unwrap_or((key, Vec::new()));
        if !self.is_unfoldable(head) {
            return Err(KernelError::msg(format!(
                "{head} is partial, effectful, or an instance"
            )));
        }
        let d = self
            .env
            .decl_by_name(head)
            .ok_or_else(|| KernelError::msg(format!("{head} is not a function")))?;
        let args = texts
            .into_iter()
            .map(parse_lin_text)
            .collect::<Result<Vec<_>, _>>()?;
        let rt_params: Vec<&Binding> = d
            .params
            .iter()
            .filter(|b| b.mult != Mult::Erased)
            .collect();
        if rt_params.len() != args.len() {
            return Err(KernelError::msg(format!(
                "{head} takes {} runtime arguments, got {}",
                rt_params.len(),
                args.len()
            )));
        }
        let mut bind = det_map();
        for (b, a) in rt_params.into_iter().zip(args) {
            bind.insert(b.name.clone(), a);
        }
        Ok((d.body.as_deref().unwrap(), bind))
    }

    fn unfold_speculate(
        &self,
        goal: &Formula,
        fn_name: &str,
        c: &PCtx,
        at: &str,
    ) -> Result<(Vec<GVal>, Vec<Proof>), KernelError> {
        if !self.is_unfoldable(fn_name) {
            return Err(KernelError::msg(format!(
                "{fn_name} is partial, effectful, or an instance"
            )));
        }
        if let Some((info, _, _)) = self.projection_of_env(fn_name)
            && info.class
        {
            return Ok((self.unfold_method(goal, fn_name, c, at)?, Vec::new()));
        }
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        let head = split_app(at).map_or(at, |(h, _)| h);
        if !atoms.contains(at) || head != fn_name {
            return Err(KernelError::msg(format!(
                "no application {at:?} of {fn_name} to unfold"
            )));
        }
        let (body, bind) = self.call_definition(at)?;
        let known = self.ctor_equations(c);
        let mut facts = c.hyps.clone();
        facts.extend(self.context_facts_with_results(goal, c));
        let mut resolved = det_set();
        let mut ectx = EvalCtx {
            known: &known,
            facts: Some(&facts),
            resolve: None,
            speculate: Some(&mut resolved),
            resolving: 0,
            resolved: 0,
        };
        let alts = self.eval_definition(body, &bind, &mut ectx, 0)?;
        let mut keys: Vec<String> = resolved.into_iter().collect();
        keys.sort_unstable();
        let steps = keys
            .into_iter()
            .map(|k| Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_UNFOLD.to_string(),
                goal: k,
                ..Proof::default()
            })
            .collect();
        Ok((alts, steps))
    }

    fn unfold_in(
        &self,
        goal: &Formula,
        fn_name: &str,
        c: &PCtx,
        at: &str,
        resolve: &DetHashSet<String>,
    ) -> Result<Vec<GVal>, KernelError> {
        if !self.is_unfoldable(fn_name) {
            return Err(KernelError::msg(format!(
                "{fn_name} is partial, effectful, or an instance"
            )));
        }
        if let Some((info, _, _)) = self.projection_of_env(fn_name)
            && info.class
        {
            return self.unfold_method(goal, fn_name, c, at);
        }
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        let head = split_app(at).map_or(at, |(h, _)| h);
        if !atoms.contains(at) || head != fn_name {
            return Err(KernelError::msg(format!(
                "no application {at:?} of {fn_name} to unfold"
            )));
        }
        let (body, bind) = self.call_definition(at)?;
        let known = self.ctor_equations(c);
        let mut facts = c.hyps.clone();
        facts.extend(self.context_facts_with_results(goal, c));
        let mut ectx = EvalCtx {
            known: &known,
            facts: Some(&facts),
            resolve: Some(resolve),
            speculate: None,
            resolving: 0,
            resolved: 0,
        };
        self.eval_definition(body, &bind, &mut ectx, 0)
    }

    fn projection_of_env(
        &self,
        name: &str,
    ) -> Option<(&hi_kernel::data_term::DataInfo, &hi_kernel::data_term::CtorInfo, usize)> {
        let (struct_name, field) = name.rsplit_once('.')?;
        let info = self.env.data.get(struct_name)?;
        if !info.structure || info.ctors.len() != 1 {
            return None;
        }
        let ci = self.env.ctor_info.get(&info.ctors[0])?;
        let idx = ci.fields.iter().position(|f| f.name == field)?;
        Some((info, ci, idx))
    }

    fn unfold_method(
        &self,
        goal: &Formula,
        fn_name: &str,
        c: &PCtx,
        at: &str,
    ) -> Result<Vec<GVal>, KernelError> {
        let fail = || {
            KernelError::msg(format!(
                "{at:?} is no application of {fn_name} to a known instance to unfold"
            ))
        };
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        let Some((head, texts)) = split_app(at) else {
            return Err(fail());
        };
        if !atoms.contains(at) || head != fn_name || texts.is_empty() {
            return Err(fail());
        }
        let args: Vec<LinExpr> = texts
            .into_iter()
            .map(parse_lin_text)
            .collect::<Result<Vec<_>, _>>()?;
        let known = self.ctor_equations(c);
        let (h, rest) = self.method_call(fn_name, &args, true, &known, 0);
        if h == fn_name {
            return Err(fail());
        }
        if let Some(alts) = self.inline_method(&h, &rest, &known, 0) {
            return Ok(alts);
        }
        let (h2, _) = self.method_call(fn_name, &args, false, &known, 0);
        if h2 == fn_name {
            return Err(fail());
        }
        let val = if rest.is_empty() {
            lin_atom(&h)
        } else {
            app_atom(&h, &rest)
        };
        Ok(vec![GVal::plain(val)])
    }

    fn reduce_instance(
        &self,
        mut l: LinExpr,
        known: &DetHashMap<String, LinExpr>,
        inline: usize,
    ) -> LinExpr {
        for _ in 0..8 {
            let Some(x) = single_atom(&l) else {
                return l;
            };
            let Some((head, texts)) = split_app(x) else {
                return l;
            };
            if texts.len() != 1 {
                return l;
            }
            let Some((info, ci, idx)) = self.projection_of_env(head) else {
                return l;
            };
            if !info.class || !ci.fields[idx].instance {
                return l;
            }
            let Ok(arg) = parse_lin_text(texts[0]) else {
                return l;
            };
            let (h, rest) = self.method_call(head, &[arg], true, known, inline);
            if h == head {
                return l;
            }
            l = if rest.is_empty() {
                lin_atom(&h)
            } else {
                app_atom(&h, &rest)
            };
        }
        l
    }

    fn method_call(
        &self,
        head: &str,
        args: &[LinExpr],
        allow_params: bool,
        known: &DetHashMap<String, LinExpr>,
        inline: usize,
    ) -> (String, Vec<LinExpr>) {
        let Some((info, ci, idx)) = self.projection_of_env(head) else {
            return (head.to_string(), args.to_vec());
        };
        if !info.class || args.is_empty() {
            return (head.to_string(), args.to_vec());
        }
        let red = self.reduce_instance(args[0].clone(), known, inline);
        let Some(inst) = single_atom(&red) else {
            return (head.to_string(), args.to_vec());
        };
        let (name, texts) = split_app(inst).unwrap_or((inst, Vec::new()));
        let Some(d) = self.env.decl_by_name(name) else {
            return (head.to_string(), args.to_vec());
        };
        if !d.has_modifier("instance")
            || d.body.is_none()
            || (!d.params.is_empty() && !allow_params && !ci.fields[idx].instance)
        {
            return (head.to_string(), args.to_vec());
        }
        let b = d.body.as_deref().unwrap();
        if b.kind != TermKind::App
            || b.args.len() != 1 + ci.params.len() + ci.fields.len()
            || b.args[0].kind != TermKind::Var
            || b.args[0].name != ci.name
        {
            return (head.to_string(), args.to_vec());
        }
        let Ok(inst_args) = texts
            .into_iter()
            .map(parse_lin_text)
            .collect::<Result<Vec<_>, _>>()
        else {
            return (head.to_string(), args.to_vec());
        };
        let rt_params: Vec<&Binding> = d
            .params
            .iter()
            .filter(|p| p.mult != Mult::Erased)
            .collect();
        if rt_params.len() != inst_args.len() {
            return (head.to_string(), args.to_vec());
        }
        let mut bind = det_map();
        for (p, a) in rt_params.into_iter().zip(inst_args) {
            bind.insert(p.name.clone(), a);
        }
        let f = &b.args[1 + ci.params.len() + idx];
        match f.kind {
            TermKind::Var => {
                if let Some(v) = bind.get(&f.name) {
                    if let Some(x) = single_atom(v) {
                        return (x.to_string(), args[1..].to_vec());
                    }
                    return (head.to_string(), args.to_vec());
                }
                if !bind.is_empty() || d.params.iter().any(|p| p.name == f.name) {
                    return (head.to_string(), args.to_vec());
                }
                (f.name.clone(), args[1..].to_vec())
            }
            TermKind::App if !f.args.is_empty() && f.args[0].kind == TermKind::Var => {
                let h = f.args[0].name.clone();
                let erased = self.erased_args(&h);
                let mut out = Vec::new();
                for (k, a) in f.args[1..].iter().enumerate() {
                    if erased.get(k).copied().unwrap_or(false) {
                        continue;
                    }
                    let mut plain = EvalCtx::plain(known);
                    let Ok(vs) = self.eval_definition(a, &bind, &mut plain, inline) else {
                        return (head.to_string(), args.to_vec());
                    };
                    if vs.len() != 1 || vs[0].guard.is_some() {
                        return (head.to_string(), args.to_vec());
                    }
                    out.push(vs[0].val.clone());
                }
                out.extend_from_slice(&args[1..]);
                (h, out)
            }
            _ => (head.to_string(), args.to_vec()),
        }
    }

    fn inlinable(&self, name: &str) -> Option<&hi_kernel::ast::Decl> {
        let d = self.env.decl_by_name(name)?;
        if d.kind != "fn" || d.body.is_none() || d.is_partial() || !d.effect.labels.is_empty() {
            return None;
        }
        if name.ends_with(".default") {
            return Some(d);
        }
        let (prefix, _) = name.rsplit_once('.')?;
        let inst = self.env.decl_by_name(prefix)?;
        if inst.has_modifier("instance") {
            Some(d)
        } else {
            None
        }
    }

    fn inline_method(
        &self,
        h: &str,
        args: &[LinExpr],
        known: &DetHashMap<String, LinExpr>,
        inline: usize,
    ) -> Option<Vec<GVal>> {
        if inline >= 8 {
            return None;
        }
        let d = self.inlinable(h)?;
        let rt_params: Vec<&Binding> = d
            .params
            .iter()
            .filter(|p| p.mult != Mult::Erased)
            .collect();
        if rt_params.len() != args.len() {
            return None;
        }
        let mut bind = det_map();
        for (p, a) in rt_params.into_iter().zip(args) {
            bind.insert(p.name.clone(), a.clone());
        }
        let mut plain = EvalCtx::plain(known);
        self.eval_definition(d.body.as_deref()?, &bind, &mut plain, inline + 1)
            .ok()
    }

    fn ctor_equations(&self, c: &PCtx) -> DetHashMap<String, LinExpr> {
        let mut out = det_map();
        for h in &c.hyps {
            let Ok(hf) = parse_formula(h) else {
                continue;
            };
            let mut cs = Vec::new();
            flatten_conjuncts(&hf, &mut cs);
            for f in cs {
                if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
                    continue;
                }
                let (Some(l), Some(r)) = (&f.left, &f.right) else {
                    continue;
                };
                let mut d = l.clone();
                if add_lin_checked(&mut d, r, -1).is_err() || d.const_val != 0 {
                    continue;
                }
                let nz: Vec<(&String, i64)> = d
                    .coeff
                    .iter()
                    .filter(|&(_, &v)| v != 0)
                    .map(|(k, &v)| (k, v))
                    .collect();
                if nz.len() != 2 || nz[0].1 != -nz[1].1 || nz[0].1.abs() != 1 {
                    continue;
                }
                let (k0, k1) = (nz[0].0.as_str(), nz[1].0.as_str());
                if self.is_ctor_atom(k0) && !self.is_ctor_atom(k1) {
                    out.insert(k1.to_string(), lin_atom(k0));
                } else if self.is_ctor_atom(k1) && !self.is_ctor_atom(k0) {
                    out.insert(k0.to_string(), lin_atom(k1));
                }
            }
        }
        out
    }

    fn is_ctor_atom(&self, key: &str) -> bool {
        let head = split_app(key).map_or(key, |(h, _)| h);
        self.env.ctors.contains_key(head)
    }

    fn resolve_call(&self, s: GVal, ectx: &mut EvalCtx<'_>) -> Result<Vec<GVal>, KernelError> {
        let Some(key) = single_atom(&s.val).map(str::to_string) else {
            return Ok(vec![s]);
        };
        let speculative = ectx.speculate.is_some();
        if !speculative {
            if !ectx.resolve.is_some_and(|r| r.contains(&key)) {
                return Ok(vec![s]);
            }
            if ectx.resolving == 0 {
                ectx.resolved = 0;
            }
            if ectx.resolved >= MAX_RESOLVE {
                return Err(KernelError::msg(format!(
                    "resolving {key} evaluates more than {MAX_RESOLVE} calls"
                )));
            }
            let (body, bind) = self.call_definition(&key)?;
            ectx.resolving += 1;
            ectx.resolved += 1;
            let res = (|| -> Result<Vec<GVal>, KernelError> {
                let vs = self.eval_definition(body, &bind, ectx, 0)?;
                let mut out = Vec::new();
                for v in vs {
                    let rs = self.resolve_call(
                        GVal {
                            guard: guard_and(s.guard.clone(), v.guard),
                            val: v.val,
                        },
                        ectx,
                    )?;
                    out.extend(rs);
                    if out.len() > MAX_UNFOLD_CASES {
                        return Err(KernelError::msg("unfolding produces too many cases"));
                    }
                }
                Ok(out)
            })();
            ectx.resolving -= 1;
            return res;
        }

        // Speculative resolution (proposer search)
        if ectx.resolving == 0 {
            ectx.resolved = 0;
        }
        if ectx.resolved >= MAX_RESOLVE {
            return Ok(vec![s]);
        }
        let Ok((body, bind)) = self.call_definition(&key) else {
            return Ok(vec![s]);
        };
        ectx.resolving += 1;
        ectx.resolved += 1;
        let res = (|| -> Result<Option<Vec<GVal>>, KernelError> {
            let Ok(vs) = self.eval_definition(body, &bind, ectx, 0) else {
                return Ok(None);
            };
            let mut out = Vec::new();
            for v in vs {
                let rs = self.resolve_call(
                    GVal {
                        guard: guard_and(s.guard.clone(), v.guard),
                        val: v.val,
                    },
                    ectx,
                )?;
                out.extend(rs);
                if out.len() > MAX_UNFOLD_CASES {
                    return Ok(None);
                }
            }
            Ok(Some(out))
        })();
        ectx.resolving -= 1;
        match res? {
            Some(out) => {
                if let Some(ref mut spec) = ectx.speculate {
                    spec.insert(key);
                }
                Ok(out)
            }
            None => Ok(vec![s]),
        }
    }

    fn eval_definition(
        &self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        ectx: &mut EvalCtx<'_>,
        inline: usize,
    ) -> Result<Vec<GVal>, KernelError> {
        match t.kind {
            TermKind::Unit => Ok(vec![GVal::plain(lin_const(0))]),
            TermKind::Lit => match t.name.as_str() {
                "int" => Ok(vec![GVal::plain(lin_const(parse_num(&t.text)?))]),
                "bool" => Ok(vec![GVal::plain(lin_const(if t.text == "true" { 1 } else { 0 }))]),
                "string" => Ok(vec![GVal::plain(lin_atom(&string_atom(&t.text)))]),
                "char" => Ok(vec![GVal::plain(lin_const(t.value as i64))]),
                _ => Err(KernelError::msg(format!("cannot unfold literal {}", t.text))),
            },
            TermKind::Var => {
                if let Some(v) = env.get(&t.name) {
                    return Ok(vec![GVal::plain(v.clone())]);
                }
                if t.name == "true" {
                    return Ok(vec![GVal::plain(lin_const(1))]);
                }
                if t.name == "false" {
                    return Ok(vec![GVal::plain(lin_const(0))]);
                }
                Ok(vec![GVal::plain(lin_atom(&t.name))])
            }
            TermKind::Cast | TermKind::Borrow | TermKind::Tick | TermKind::GradeAnn => {
                if let Some(inner) = t.args.first() {
                    self.eval_definition(inner, env, ectx, inline)
                } else {
                    Ok(vec![GVal::plain(lin_const(0))])
                }
            }
            TermKind::Let if !t.binds.is_empty() && t.args.len() >= 2 => {
                let vals = self.eval_definition(&t.args[0], env, ectx, inline)?;
                let mut out = Vec::new();
                for v in vals {
                    let mut next = env.clone();
                    next.insert(t.binds[0].name.clone(), v.val);
                    let bvs = match self.eval_definition(&t.args[1], &next, ectx, inline) {
                        Ok(bvs) => bvs,
                        Err(_) if ectx.drop_refuted(v.guard.as_ref()) => continue,
                        Err(e) => return Err(e),
                    };
                    for bv in bvs {
                        out.push(GVal {
                            guard: guard_and(v.guard.clone(), bv.guard),
                            val: bv.val,
                        });
                        if out.len() > MAX_UNFOLD_CASES {
                            return Err(KernelError::msg("unfolding produces too many cases"));
                        }
                    }
                }
                Ok(out)
            }
            TermKind::If if t.args.len() >= 3 => {
                let conds = self.eval_cond(&t.args[0], env, ectx, inline)?;
                let mut out = Vec::new();
                for (g, truth) in conds {
                    let branch = if truth { &t.args[1] } else { &t.args[2] };
                    let bvs = match self.eval_definition(branch, env, ectx, inline) {
                        Ok(bvs) => bvs,
                        Err(_) if ectx.drop_refuted(g.as_ref()) => continue,
                        Err(e) => return Err(e),
                    };
                    for bv in bvs {
                        out.push(GVal {
                            guard: guard_and(g.clone(), bv.guard),
                            val: bv.val,
                        });
                        if out.len() > MAX_UNFOLD_CASES {
                            return Err(KernelError::msg("unfolding produces too many cases"));
                        }
                    }
                }
                Ok(out)
            }
            TermKind::Match if !t.args.is_empty() => {
                let raw_scruts = self.eval_definition(&t.args[0], env, ectx, inline)?;
                let mut scruts = Vec::new();
                for sv in raw_scruts {
                    if let Some(k) = single_atom(&sv.val)
                        && let Some(eq_v) = ectx.known.get(k)
                    {
                        scruts.push(GVal {
                            guard: sv.guard,
                            val: eq_v.clone(),
                        });
                    } else {
                        scruts.extend(self.resolve_call(sv, ectx)?);
                    }
                }
                let mut out = Vec::new();
                for sv in scruts {
                    let mut cur = sv.val.clone();
                    if let Some(k) = single_atom(&cur)
                        && let Some(eq_v) = ectx.known.get(k)
                    {
                        cur = eq_v.clone();
                    }
                    let mut matched_any = false;
                    let mut prior_fail: Vec<Formula> = Vec::new();
                    for c in &t.cases {
                        let Some(pat) = c.pattern.as_ref() else {
                            continue;
                        };
                        let Some(body) = c.body.as_deref() else {
                            continue;
                        };
                        match match_pattern_lin(pat, &cur, env) {
                            PatMatch::Yes(next_env) => {
                                matched_any = true;
                                let g = if prior_fail.is_empty() {
                                    sv.guard.clone()
                                } else {
                                    guard_and(sv.guard.clone(), Some(conj(prior_fail.clone())))
                                };
                                let bvs = match self.eval_definition(body, &next_env, ectx, inline)
                                {
                                    Ok(bvs) => bvs,
                                    Err(_) if ectx.drop_refuted(g.as_ref()) => break,
                                    Err(e) => return Err(e),
                                };
                                for bv in bvs {
                                    out.push(GVal {
                                        guard: guard_and(g.clone(), bv.guard),
                                        val: bv.val,
                                    });
                                }
                                break;
                            }
                            PatMatch::Cond(cond, next_env) => {
                                matched_any = true;
                                let cond = *cond;
                                let mut gs = prior_fail.clone();
                                gs.push(cond.clone());
                                let g = guard_and(sv.guard.clone(), Some(conj(gs)));
                                let bvs = match self.eval_definition(body, &next_env, ectx, inline)
                                {
                                    Ok(bvs) => bvs,
                                    Err(_) if ectx.drop_refuted(g.as_ref()) => {
                                        prior_fail.push(negate_formula(&cond));
                                        continue;
                                    }
                                    Err(e) => return Err(e),
                                };
                                for bv in bvs {
                                    out.push(GVal {
                                        guard: guard_and(g.clone(), bv.guard),
                                        val: bv.val,
                                    });
                                }
                                prior_fail.push(negate_formula(&cond));
                            }
                            PatMatch::No => {}
                        }
                    }
                    if !matched_any {
                        if ectx.drop_refuted(sv.guard.as_ref()) {
                            continue;
                        }
                        return Err(KernelError::msg("match scrutinee did not reduce"));
                    }
                }
                Ok(out)
            }
            TermKind::Prim => {
                let mut arg_sets = vec![(None, Vec::new())];
                for a in &t.args {
                    let avs = self.eval_definition(a, env, ectx, inline)?;
                    let mut next = Vec::new();
                    for (g, vs) in &arg_sets {
                        for av in &avs {
                            let mut nvs = vs.clone();
                            nvs.push(av.val.clone());
                            next.push((guard_and(g.clone(), av.guard.clone()), nvs));
                        }
                    }
                    arg_sets = next;
                }
                let comp_op = match t.name.as_str() {
                    "=" | "==" | "≡" => Some(CompOp::Eq),
                    "!=" | "≠" => Some(CompOp::Ne),
                    "<" => Some(CompOp::Lt),
                    "<=" | "≤" => Some(CompOp::Le),
                    ">" => Some(CompOp::Gt),
                    ">=" | "≥" => Some(CompOp::Ge),
                    _ => None,
                };
                let mut out = Vec::new();
                for (g, vs) in arg_sets {
                    if let (Some(op), [a, b]) = (comp_op, vs.as_slice()) {
                        let f = atom_f(a.clone(), op, b.clone());
                        match formula_value(&f) {
                            Some(true) => out.push(GVal {
                                guard: g,
                                val: lin_const(1),
                            }),
                            Some(false) => out.push(GVal {
                                guard: g,
                                val: lin_const(0),
                            }),
                            None => {
                                out.push(GVal {
                                    guard: guard_and(g.clone(), Some(f.clone())),
                                    val: lin_const(1),
                                });
                                out.push(GVal {
                                    guard: guard_and(g, Some(negate_formula(&f))),
                                    val: lin_const(0),
                                });
                            }
                        }
                        continue;
                    }
                    let v = match (t.name.as_str(), vs.as_slice()) {
                        ("+", [a, b]) => {
                            let mut s = a.clone();
                            add_lin_checked(&mut s, b, 1)?;
                            s
                        }
                        ("-", [a, b]) => {
                            let mut s = a.clone();
                            add_lin_checked(&mut s, b, -1)?;
                            s
                        }
                        ("-", [a]) | ("neg", [a]) => {
                            let mut s = LinExpr::default();
                            add_lin_checked(&mut s, a, -1)?;
                            s
                        }
                        ("*", [a, b]) => mul_lin(a, b)?,
                        ("/", [a, b]) => div_value(a, b, false)?,
                        ("%", [a, b]) => div_value(a, b, true)?,
                        _ => {
                            return Err(KernelError::msg(format!(
                                "cannot evaluate primitive {} in definition",
                                t.name
                            )));
                        }
                    };
                    out.push(GVal { guard: g, val: v });
                }
                Ok(out)
            }
            TermKind::App if !t.args.is_empty() => {
                let mut head_name = if t.args[0].kind == TermKind::Var {
                    logical_builtin(&t.args[0].name).to_string()
                } else {
                    return Err(KernelError::msg("cannot unfold higher-order call"));
                };
                let erased = self.erased_args(&t.args[0].name);
                let mut arg_sets = vec![(None, Vec::new())];
                for (i, a) in t.args[1..].iter().enumerate() {
                    if erased.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    let avs = self.eval_definition(a, env, ectx, inline)?;
                    let mut next = Vec::new();
                    for (g, vs) in &arg_sets {
                        for av in &avs {
                            let mut nvs = vs.clone();
                            nvs.push(av.val.clone());
                            next.push((guard_and(g.clone(), av.guard.clone()), nvs));
                        }
                    }
                    arg_sets = next;
                }
                let mut prefix: Vec<LinExpr> = Vec::new();
                if let Some(v) = env.get(&head_name) {
                    let key = single_atom(v).ok_or_else(|| {
                        KernelError::msg(format!("{head_name} is applied but bound to {v}"))
                    })?;
                    if let Some((h, pargs)) = split_app(key) {
                        head_name = h.to_string();
                        prefix = pargs
                            .into_iter()
                            .map(parse_lin_text)
                            .collect::<Result<Vec<_>, _>>()?;
                    } else {
                        head_name = key.to_string();
                    }
                }
                let mut out = Vec::new();
                for (g, vs) in arg_sets {
                    let mut all_args = prefix.clone();
                    all_args.extend(vs);
                    let (mh, mvs) =
                        self.method_call(&head_name, &all_args, false, ectx.known, inline);
                    if mh != head_name
                        && let Some(inlined) = self.inline_method(&mh, &mvs, ectx.known, inline)
                    {
                        for mut iv in inlined {
                            iv.guard = guard_and(g.clone(), iv.guard);
                            out.push(iv);
                        }
                        continue;
                    }
                    let v = if mvs.is_empty() {
                        lin_atom(&mh)
                    } else {
                        app_atom(&mh, &mvs)
                    };
                    if let Some(key) = single_atom(&v)
                        && let Some(bval) = self.eval_builtin(key)
                    {
                        out.push(GVal {
                            guard: g,
                            val: bval,
                        });
                        continue;
                    }
                    out.push(GVal { guard: g, val: v });
                }
                Ok(out)
            }
            _ => Err(KernelError::msg(format!("cannot unfold term {t}"))),
        }
    }

    fn eval_cond(
        &self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        ectx: &mut EvalCtx<'_>,
        inline: usize,
    ) -> Result<Vec<(Option<Formula>, bool)>, KernelError> {
        if t.kind == TermKind::Prim && t.args.len() == 2 {
            let comp = match t.name.as_str() {
                "==" | "=" | "≡" => Some(CompOp::Eq),
                "!=" | "≠" => Some(CompOp::Ne),
                "<" => Some(CompOp::Lt),
                "<=" | "≤" => Some(CompOp::Le),
                ">" => Some(CompOp::Gt),
                ">=" | "≥" => Some(CompOp::Ge),
                _ => None,
            };
            if let Some(op) = comp {
                let ls = self.eval_definition(&t.args[0], env, ectx, inline)?;
                let rs = self.eval_definition(&t.args[1], env, ectx, inline)?;
                let mut out = Vec::new();
                for l in &ls {
                    for r in &rs {
                        let g = guard_and(l.guard.clone(), r.guard.clone());
                        let f = atom_f(l.val.clone(), op, r.val.clone());
                        match formula_value(&f) {
                            Some(v) => out.push((g, v)),
                            None => {
                                out.push((guard_and(g.clone(), Some(f.clone())), true));
                                out.push((guard_and(g, Some(negate_formula(&f))), false));
                            }
                        }
                    }
                }
                return Ok(out);
            }
        }
        let vs = self.eval_definition(t, env, ectx, inline)?;
        let mut out = Vec::new();
        for v in vs {
            if is_const_lin(&v.val) {
                out.push((v.guard, v.val.const_val != 0));
            } else {
                let eq1 = atom_f(v.val.clone(), CompOp::Eq, lin_const(1));
                let eq0 = atom_f(v.val, CompOp::Eq, lin_const(0));
                out.push((guard_and(v.guard.clone(), Some(eq1)), true));
                out.push((guard_and(v.guard, Some(eq0)), false));
            }
        }
        Ok(out)
    }

    fn erased_args(&self, name: &str) -> Vec<bool> {
        if let Some(d) = self.env.decl_by_name(name) {
            return d.params.iter().map(|b| b.mult == Mult::Erased).collect();
        }
        if let Some(ty) = self.env.global_type(name) {
            let mut out = Vec::new();
            let mut cur = ty;
            while cur.kind == TermKind::Pi && !cur.binds.is_empty() && !cur.args.is_empty() {
                for b in &cur.binds {
                    out.push(b.mult == Mult::Erased);
                }
                cur = cur.args[0].clone();
            }
            return out;
        }
        Vec::new()
    }

    fn eval_builtin(&self, key: &str) -> Option<LinExpr> {
        let cs = self.theory_cases(key)?;
        if cs.len() == 1 && cs[0].guard.is_none() {
            Some(cs[0].val.clone())
        } else {
            None
        }
    }

    fn const_value(&self, l: &LinExpr) -> Option<i64> {
        let mut cur = l.clone();
        for _ in 0..MAX_CONST_STEPS {
            if is_const_lin(&cur) {
                return Some(cur.const_val);
            }
            let key = single_atom(&cur)?;
            cur = self.eval_builtin(key)?;
        }
        None
    }

    fn builtin_of(&self, l: &LinExpr) -> Option<(&'static str, Vec<LinExpr>)> {
        let key = single_atom(l)?;
        let (head, texts) = split_app(key)?;
        let canon_head = match head {
            "len" => "len",
            "array_get" => "array_get",
            "array_set" => "array_set",
            "array_new" => "array_new",
            "array_resize" => "array_resize",
            "string_len" => "string_len",
            "string_byte" => "string_byte",
            "string_concat" => "string_concat",
            "string_slice" => "string_slice",
            "string_eq" => "string_eq",
            "string_of_bytes" => "string_of_bytes",
            "char_code" => "char_code",
            "char_of_code" => "char_of_code",
            _ => return None,
        };
        if self.env.decl_by_name(canon_head).is_some() {
            return None;
        }
        let args = texts
            .into_iter()
            .map(parse_lin_text)
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        Some((canon_head, args))
    }

    fn theory_cases(&self, key: &str) -> Option<Vec<GVal>> {
        let cs = self.axiom_cases(key)?;
        if cs.len() == 1 && cs[0].guard.is_none() && cs[0].val.to_string() == key {
            return None;
        }
        Some(cs)
    }

    fn axiom_cases(&self, key: &str) -> Option<Vec<GVal>> {
        let (head, texts) = split_app(key)?;
        if self.env.decl_by_name(head).is_some() {
            return None;
        }
        let args: Vec<LinExpr> = texts
            .into_iter()
            .map(parse_lin_text)
            .collect::<Result<_, _>>()
            .ok()?;
        let self_lin = lin_atom(key);

        match head {
            "len" if args.len() == 1 => Some(self.len_cases(&args[0], 0)),
            "string_len" if args.len() == 1 => Some(self.str_len_cases(&args[0], 0)),
            "array_get" if args.len() == 2 => {
                self.array_get_cases(&args[0], &args[1], &self_lin)
            }
            "string_byte" if args.len() == 2 => {
                self.string_byte_cases(&args[0], &args[1], &self_lin)
            }
            "string_concat" if args.len() == 2 => {
                let (a, b) = (&args[0], &args[1]);
                let la = single_atom(a).and_then(string_atom_value);
                let lb = single_atom(b).and_then(string_atom_value);
                if let (Some(sa), Some(sb)) = (&la, &lb) {
                    return Some(vec![GVal::plain(lin_atom(&string_atom(&format!(
                        "{sa}{sb}"
                    ))))]);
                }
                if la.as_deref() == Some("") {
                    return Some(vec![GVal::plain(b.clone())]);
                }
                if lb.as_deref() == Some("") {
                    return Some(vec![GVal::plain(a.clone())]);
                }
                if let Some(("string_concat", inner)) = self.builtin_of(a)
                    && inner.len() == 2
                {
                    let rhs = app_atom("string_concat", &[inner[1].clone(), b.clone()]);
                    return Some(vec![GVal::plain(app_atom(
                        "string_concat",
                        &[inner[0].clone(), rhs],
                    ))]);
                }
                if let Some(sa) = la
                    && let Some(("string_concat", inner)) = self.builtin_of(b)
                    && inner.len() == 2
                    && let Some(l1) = single_atom(&inner[0]).and_then(string_atom_value)
                {
                    let fused = lin_atom(&string_atom(&format!("{sa}{l1}")));
                    return Some(vec![GVal::plain(app_atom(
                        "string_concat",
                        &[fused, inner[1].clone()],
                    ))]);
                }
                None
            }
            "string_slice" if args.len() == 3 => {
                let (s, i, j) = (&args[0], &args[1], &args[2]);
                if let Some(lit) = single_atom(s).and_then(string_atom_value)
                    && is_const_lin(i)
                    && is_const_lin(j)
                {
                    if 0 <= i.const_val
                        && i.const_val <= j.const_val
                        && (j.const_val as usize) <= lit.len()
                    {
                        let sub = &lit.as_bytes()[i.const_val as usize..j.const_val as usize];
                        let sub_str = String::from_utf8_lossy(sub);
                        return Some(vec![GVal::plain(lin_atom(&string_atom(&sub_str)))]);
                    }
                    return None;
                }
                let mut defined = Vec::new();
                for c in self.str_len_cases(s, 0) {
                    let whole = conj(vec![
                        atom_f(i.clone(), CompOp::Eq, lin_const(0)),
                        atom_f(j.clone(), CompOp::Eq, c.val),
                    ]);
                    defined.push(GVal {
                        guard: guard_and(c.guard, Some(whole)),
                        val: s.clone(),
                    });
                }
                Some(with_residual(defined, &self_lin))
            }
            "string_eq" if args.len() == 2 => {
                if let (Some(la), Some(lb)) = (
                    single_atom(&args[0]).and_then(string_atom_value),
                    single_atom(&args[1]).and_then(string_atom_value),
                ) {
                    return Some(vec![GVal::plain(lin_const(if la == lb { 1 } else { 0 }))]);
                }
                let same = atom_f(args[0].clone(), CompOp::Eq, args[1].clone());
                Some(vec![
                    GVal {
                        guard: Some(same.clone()),
                        val: lin_const(1),
                    },
                    GVal {
                        guard: Some(negate_formula(&same)),
                        val: lin_const(0),
                    },
                ])
            }
            "string_of_bytes" if args.len() == 3 => {
                let (arr, i, j) = (&args[0], &args[1], &args[2]);
                let n = self.const_value(&app_atom("len", std::slice::from_ref(arr)))?;
                if !is_const_lin(i)
                    || !is_const_lin(j)
                    || i.const_val < 0
                    || i.const_val > j.const_val
                    || j.const_val > n
                    || (j.const_val - i.const_val) as usize > MAX_LITERAL_BYTES
                {
                    return None;
                }
                let mut bytes = Vec::with_capacity((j.const_val - i.const_val) as usize);
                for k in i.const_val..j.const_val {
                    let v = self.const_value(&app_atom(
                        "array_get",
                        &[arr.clone(), lin_const(k)],
                    ))?;
                    bytes.push(v as u8);
                }
                let s = String::from_utf8_lossy(&bytes);
                Some(vec![GVal::plain(lin_atom(&string_atom(&s)))])
            }
            "char_code" if args.len() == 1 => Some(vec![GVal::plain(args[0].clone())]),
            "char_of_code" if args.len() == 1 => {
                let n = &args[0];
                let scalar = conj(vec![
                    atom_f(lin_const(0), CompOp::Le, n.clone()),
                    atom_f(n.clone(), CompOp::Le, lin_const(0x10_FFFF)),
                    disj(vec![
                        atom_f(n.clone(), CompOp::Lt, lin_const(0xD800)),
                        atom_f(n.clone(), CompOp::Gt, lin_const(0xDFFF)),
                    ]),
                ]);
                Some(with_residual(
                    vec![GVal {
                        guard: Some(scalar),
                        val: n.clone(),
                    }],
                    &self_lin,
                ))
            }
            _ => None,
        }
    }

    fn array_get_cases(&self, a: &LinExpr, j: &LinExpr, self_lin: &LinExpr) -> Option<Vec<GVal>> {
        let (ih, ia) = self.builtin_of(a)?;
        match ih {
            "array_set" if ia.len() == 3 => {
                let (b, i, x) = (&ia[0], &ia[1], &ia[2]);
                let lens = self.len_cases(b, 1);
                let in_i = any_case(&lens, |n| within_f(i, n));
                let in_j = any_case(&lens, |n| within_f(j, n));
                let hit = conj(vec![in_i.clone(), atom_f(j.clone(), CompOp::Eq, i.clone())]);
                let miss = conj(vec![
                    in_i,
                    in_j,
                    atom_f(j.clone(), CompOp::Ne, i.clone()),
                ]);
                Some(with_residual(
                    vec![
                        GVal {
                            guard: Some(hit),
                            val: x.clone(),
                        },
                        GVal {
                            guard: Some(miss),
                            val: app_atom("array_get", &[b.clone(), j.clone()]),
                        },
                    ],
                    self_lin,
                ))
            }
            "array_new" if ia.len() == 2 => Some(with_residual(
                vec![GVal {
                    guard: Some(within_f(j, &ia[0])),
                    val: ia[1].clone(),
                }],
                self_lin,
            )),
            "array_resize" if ia.len() == 3 => {
                let (b, n, x) = (&ia[0], &ia[1], &ia[2]);
                let lens = self.len_cases(b, 1);
                let below = any_case(&lens, |m| atom_f(j.clone(), CompOp::Lt, m.clone()));
                let above = any_case(&lens, |m| atom_f(j.clone(), CompOp::Ge, m.clone()));
                let j_ok = within_f(j, n);
                Some(with_residual(
                    vec![
                        GVal {
                            guard: Some(conj(vec![j_ok.clone(), below])),
                            val: app_atom("array_get", &[b.clone(), j.clone()]),
                        },
                        GVal {
                            guard: Some(conj(vec![j_ok, above])),
                            val: x.clone(),
                        },
                    ],
                    self_lin,
                ))
            }
            _ => None,
        }
    }

    fn string_byte_cases(
        &self,
        s: &LinExpr,
        k: &LinExpr,
        self_lin: &LinExpr,
    ) -> Option<Vec<GVal>> {
        if let Some(lit) = single_atom(s).and_then(string_atom_value) {
            if is_const_lin(k) && k.const_val >= 0 && (k.const_val as usize) < lit.len() {
                return Some(vec![GVal::plain(lin_const(
                    lit.as_bytes()[k.const_val as usize] as i64,
                ))]);
            }
            return None;
        }
        let (ih, ia) = self.builtin_of(s)?;
        let mut defined = Vec::new();
        match ih {
            "string_concat" if ia.len() == 2 => {
                let (a, b) = (&ia[0], &ia[1]);
                let la = self.str_len_cases(a, 1);
                let lb = self.str_len_cases(b, 1);
                for ca in &la {
                    defined.push(GVal {
                        guard: guard_and(ca.guard.clone(), Some(within_f(k, &ca.val))),
                        val: app_atom("string_byte", &[a.clone(), k.clone()]),
                    });
                }
                for ca in &la {
                    for cb in &lb {
                        let end = lin_plus(&ca.val, &cb.val, 1)?;
                        let off = lin_plus(k, &ca.val, -1)?;
                        let g = conj(vec![
                            atom_f(k.clone(), CompOp::Ge, ca.val.clone()),
                            atom_f(k.clone(), CompOp::Lt, end),
                        ]);
                        defined.push(GVal {
                            guard: guard_and(guard_and(ca.guard.clone(), cb.guard.clone()), Some(g)),
                            val: app_atom("string_byte", &[b.clone(), off]),
                        });
                    }
                }
            }
            "string_slice" | "string_of_bytes" if ia.len() == 3 => {
                let (src, i, j) = (&ia[0], &ia[1], &ia[2]);
                let width = lin_plus(j, i, -1)?;
                let at = lin_plus(i, k, 1)?;
                if ih == "string_of_bytes" {
                    let elem_atom = app_atom("array_get", &[src.clone(), at.clone()]);
                    let elems = self
                        .array_get_cases(src, &at, &elem_atom)
                        .unwrap_or_else(|| vec![GVal::plain(elem_atom)]);
                    for c in self.len_cases(src, 1) {
                        for el in &elems {
                            let in_range = conj(vec![
                                atom_f(el.val.clone(), CompOp::Ge, lin_const(0)),
                                atom_f(el.val.clone(), CompOp::Le, lin_const(255)),
                            ]);
                            let g = guard_and(
                                guard_and(c.guard.clone(), el.guard.clone()),
                                Some(conj(vec![
                                    slicing_f(i, j, &c.val),
                                    within_f(k, &width),
                                    in_range,
                                ])),
                            );
                            defined.push(GVal {
                                guard: g,
                                val: el.val.clone(),
                            });
                        }
                    }
                } else {
                    let val = app_atom("string_byte", &[src.clone(), at]);
                    for c in self.str_len_cases(src, 1) {
                        defined.push(GVal {
                            guard: guard_and(
                                c.guard,
                                Some(conj(vec![slicing_f(i, j, &c.val), within_f(k, &width)])),
                            ),
                            val: val.clone(),
                        });
                    }
                }
            }
            _ => return None,
        }
        if defined.len() > MAX_UNFOLD_CASES {
            return None;
        }
        Some(with_residual(defined, self_lin))
    }

    fn str_len_cases(&self, s: &LinExpr, depth: usize) -> Vec<GVal> {
        if let Some(lit) = single_atom(s).and_then(string_atom_value) {
            return vec![GVal::plain(lin_const(lit.len() as i64))];
        }
        let self_lin = app_atom("string_len", std::slice::from_ref(s));
        if depth > MAX_THEORY_DEPTH {
            return vec![GVal::plain(self_lin)];
        }
        let Some((ih, ia)) = self.builtin_of(s) else {
            return vec![GVal::plain(self_lin)];
        };
        match (ih, ia.as_slice()) {
            ("string_concat", [a, b]) => {
                let mut out = Vec::new();
                for ca in self.str_len_cases(a, depth + 1) {
                    for cb in self.str_len_cases(b, depth + 1) {
                        let Some(v) = lin_plus(&ca.val, &cb.val, 1) else {
                            return vec![GVal::plain(self_lin)];
                        };
                        out.push(GVal {
                            guard: guard_and(ca.guard.clone(), cb.guard),
                            val: v,
                        });
                    }
                }
                if out.len() > MAX_UNFOLD_CASES {
                    return vec![GVal::plain(self_lin)];
                }
                out
            }
            ("string_slice" | "string_of_bytes", [src, i, j]) => {
                let Some(width) = lin_plus(j, i, -1) else {
                    return vec![GVal::plain(self_lin)];
                };
                let lens = if ih == "string_of_bytes" {
                    self.len_cases(src, depth + 1)
                } else {
                    self.str_len_cases(src, depth + 1)
                };
                let mut defined = Vec::new();
                for c in lens {
                    defined.push(GVal {
                        guard: guard_and(c.guard, Some(slicing_f(i, j, &c.val))),
                        val: width.clone(),
                    });
                }
                with_residual(defined, &self_lin)
            }
            _ => vec![GVal::plain(self_lin)],
        }
    }

    fn len_cases(&self, a: &LinExpr, depth: usize) -> Vec<GVal> {
        let self_lin = app_atom("len", std::slice::from_ref(a));
        if depth > MAX_THEORY_DEPTH {
            return vec![GVal::plain(self_lin)];
        }
        let Some((ih, ia)) = self.builtin_of(a) else {
            return vec![GVal::plain(self_lin)];
        };
        match (ih, ia.as_slice()) {
            ("array_new", [n, _]) | ("array_resize", [_, n, _]) => with_residual(
                vec![GVal {
                    guard: Some(atom_f(n.clone(), CompOp::Ge, lin_const(0))),
                    val: n.clone(),
                }],
                &self_lin,
            ),
            ("array_set", [b, i, _]) => {
                let mut defined = Vec::new();
                for lc in self.len_cases(b, depth + 1) {
                    defined.push(GVal {
                        guard: guard_and(lc.guard, Some(within_f(i, &lc.val))),
                        val: lc.val,
                    });
                }
                with_residual(defined, &self_lin)
            }
            _ => vec![GVal::plain(self_lin)],
        }
    }

    fn induction_cases(
        &self,
        goal: &Formula,
        c: &PCtx,
        var: &str,
        generalized: &[String],
    ) -> Result<Vec<(String, Formula, PCtx)>, KernelError> {
        let ty = c
            .vars
            .get(var)
            .ok_or_else(|| KernelError::msg(format!("induction variable {var} is not in scope")))?;
        let mut rest = Vec::new();
        let mut about = Vec::new();
        for h in &c.hyps {
            if let Ok(hf) = parse_formula(h) {
                let mut fvs = det_set();
                formula_vars(&hf, &mut fvs);
                if fvs.contains(var) || generalized.iter().any(|g| fvs.contains(g)) {
                    about.push(hf);
                } else {
                    rest.push(hf);
                }
            }
        }
        let gparams: Vec<Binding> = generalized
            .iter()
            .filter_map(|g| {
                c.vars
                    .get(g)
                    .map(|t| Binding::new(g.clone(), Mult::Unrestricted, t.clone()))
            })
            .collect();
        let laws_at = |val: &LinExpr| -> Result<DetHashMap<String, LawSig>, KernelError> {
            if c.laws.is_empty() {
                return Ok(c.laws.clone());
            }
            let mut sub = det_map();
            sub.insert(var.to_string(), val.clone());
            let mut out = det_map();
            for (k, l) in &c.laws {
                if l.params.iter().any(|b| b.name == var) {
                    out.insert(k.clone(), l.clone());
                    continue;
                }
                let mut n = l.clone();
                n.requires = l
                    .requires
                    .iter()
                    .map(|r| subst_formula(r, &sub))
                    .collect::<Result<Vec<_>, _>>()?;
                n.goal = subst_formula(&l.goal, &sub)?;
                out.insert(k.clone(), n);
            }
            Ok(out)
        };
        let hyps_at = |val: &LinExpr| -> Result<Vec<Formula>, KernelError> {
            let mut sub = det_map();
            sub.insert(var.to_string(), val.clone());
            about
                .iter()
                .map(|h| subst_formula(h, &sub))
                .collect::<Result<Vec<_>, _>>()
        };

        if is_nat_type(ty) {
            let zero = lin_const(0);
            let mut sub0 = det_map();
            sub0.insert(var.to_string(), zero.clone());
            let base_goal = subst_formula(goal, &sub0)?;
            let base_about = hyps_at(&zero)?;
            let base_ctx = PCtx {
                hyps: Vec::new(),
                ints: c.ints.clone(),
                vars: c.vars.clone(),
                laws: laws_at(&zero)?,
            }
            .add(&rest)
            .add(&base_about);

            let mut var_plus_1 = lin_atom(var);
            var_plus_1.const_val = 1;
            let mut step_sub = det_map();
            step_sub.insert(var.to_string(), var_plus_1.clone());
            let step_goal = subst_formula(goal, &step_sub)?;
            let step_about = hyps_at(&var_plus_1)?;
            let mut step_ctx = PCtx {
                hyps: Vec::new(),
                ints: c.ints.clone(),
                vars: c.vars.clone(),
                laws: laws_at(&var_plus_1)?,
            }
            .add(&rest)
            .add(&[atom_f(lin_atom(var), CompOp::Ge, lin_const(0))]);
            if !generalized.is_empty() {
                let field_key = format!("ih${var}");
                step_ctx.laws.insert(
                    field_key.clone(),
                    LawSig {
                        name: field_key,
                        params: gparams.clone(),
                        requires: about.clone(),
                        goal: goal.clone(),
                    },
                );
                step_ctx.laws.insert(
                    "ih".to_string(),
                    LawSig {
                        name: "ih".to_string(),
                        params: gparams,
                        requires: about.clone(),
                        goal: goal.clone(),
                    },
                );
            } else {
                let ih = if about.is_empty() {
                    goal.clone()
                } else {
                    disj(vec![negate_formula(&conj(about.clone())), goal.clone()])
                };
                step_ctx = step_ctx.add(&[ih]);
            }
            step_ctx = step_ctx.add(&step_about);
            return Ok(vec![
                (format!("{var} = 0"), base_goal, base_ctx),
                (format!("{var} + 1"), step_goal, step_ctx),
            ]);
        }

        let base_ty = type_base(ty);
        if base_ty.kind == TermKind::Con
            && let Some(info) = self.env.data.get(&base_ty.name)
        {
            let mut out = Vec::with_capacity(info.ctors.len());
            for cname in &info.ctors {
                let Some(ci) = self.env.ctor_info.get(cname) else {
                    continue;
                };
                let mut field_atoms = Vec::new();
                let mut case_vars = c.vars.clone();
                let mut case_ints = c.ints.clone();
                let mut field_facts: Vec<Formula> = Vec::new();
                let mut ihs: Vec<(String, LinExpr, Formula)> = Vec::new();
                for (i, fb) in ci.fields.iter().enumerate() {
                    let fname = format!("{var}${i}");
                    let mut fty = fb.ty.as_deref().cloned().unwrap_or_else(int_type);
                    if base_ty.args.len() == info.tele.len() {
                        for (tb, arg) in info.tele.iter().zip(&base_ty.args) {
                            fty = hi_kernel::ast::subst_term(&fty, &tb.name, arg);
                        }
                    }
                    case_vars.insert(fname.clone(), fty.clone());
                    field_facts.extend(hi_kernel::proofcheck::var_facts(&fname, &fty));
                    if is_int_type(&fty) && !case_ints.contains(&fname) {
                        case_ints.push(fname.clone());
                    }
                    let fa = lin_atom(&fname);
                    field_atoms.push(fa.clone());
                    let ftb = type_base(&fty);
                    if ftb.kind == TermKind::Con && ftb.name == info.name {
                        let mut ih_sub = det_map();
                        ih_sub.insert(var.to_string(), fa.clone());
                        ihs.push((fname, fa, subst_formula(goal, &ih_sub)?));
                    }
                }
                let ctor_expr = if field_atoms.is_empty() {
                    lin_atom(cname)
                } else {
                    app_atom(cname, &field_atoms)
                };
                let mut sub = det_map();
                sub.insert(var.to_string(), ctor_expr.clone());
                let case_goal = subst_formula(goal, &sub)?;
                let case_about = hyps_at(&ctor_expr)?;
                let mut case_ctx = PCtx {
                    hyps: Vec::new(),
                    ints: case_ints,
                    vars: case_vars,
                    laws: laws_at(&ctor_expr)?,
                }
                .add(&rest)
                .add(&field_facts);
                if !generalized.is_empty() {
                    for (rfield, fa, ih_goal) in &ihs {
                        let sub_reqs = hyps_at(fa)?;
                        let field_key = format!("ih${rfield}");
                        case_ctx.laws.insert(
                            field_key.clone(),
                            LawSig {
                                name: field_key,
                                params: gparams.clone(),
                                requires: sub_reqs.clone(),
                                goal: ih_goal.clone(),
                            },
                        );
                        case_ctx.laws.insert(
                            "ih".to_string(),
                            LawSig {
                                name: "ih".to_string(),
                                params: gparams.clone(),
                                requires: sub_reqs,
                                goal: ih_goal.clone(),
                            },
                        );
                    }
                } else {
                    for (_, fa, ih_goal) in &ihs {
                        let sub_reqs = hyps_at(fa)?;
                        let ih = if sub_reqs.is_empty() {
                            ih_goal.clone()
                        } else {
                            disj(vec![negate_formula(&conj(sub_reqs)), ih_goal.clone()])
                        };
                        case_ctx = case_ctx.add(&[ih]);
                    }
                }
                case_ctx = case_ctx.add(&case_about);
                out.push((cname.clone(), case_goal, case_ctx));
            }
            return Ok(out);
        }
        Err(KernelError::msg(format!(
            "induction on {var} needs a Nat or data type, not {ty}"
        )))
    }

    fn have_fact(&self, law: &str, inst: &str, c: &PCtx) -> Result<Formula, KernelError> {
        let sig = if let Some(ih) = c.laws.get(law) {
            ih.clone()
        } else if let Some(d) = self.env.decl_by_name(law) {
            let goal = theorem_goal(d)
                .ok_or_else(|| KernelError::msg(format!("have: {law} is not a proposition")))?;
            let mut requires: Vec<Formula> = d
                .contracts
                .iter()
                .filter(|ct| ct.kind == "requires")
                .filter_map(|ct| ct.formula.clone())
                .collect();
            let mut val_params = Vec::new();
            for b in &d.params {
                if b.mult == Mult::Erased {
                    continue;
                }
                if let Some(bt) = b.ty.as_deref()
                    && is_prop_param(bt)
                {
                    if let Some(ref f) = type_base(bt).formula {
                        requires.push(f.clone());
                    }
                    continue;
                }
                val_params.push(b.clone());
            }
            LawSig {
                name: d.name.clone(),
                params: val_params,
                requires,
                goal,
            }
        } else if let Some(bl) = builtin_law_sig(law) {
            bl
        } else {
            return Err(KernelError::msg(format!("have: unknown law {law}")));
        };
        let args = if let Some((_, texts)) = split_app(inst.trim()) {
            texts
                .into_iter()
                .map(parse_lin_text)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        if args.len() != sig.params.len() {
            return Err(KernelError::msg(format!(
                "have {law}: expected {} arguments, got {}",
                sig.params.len(),
                args.len()
            )));
        }
        let mut sub = det_map();
        for (p, a) in sig.params.iter().zip(args) {
            sub.insert(p.name.clone(), a);
        }
        let allowed = c.allowed();
        let mut premises = Vec::new();
        for req in &sig.requires {
            let inst_req = subst_formula(req, &sub)?;
            let mut parts = Vec::new();
            flatten_conjuncts(&inst_req, &mut parts);
            for part in parts {
                if trivial(&part) {
                    continue;
                }
                let text = canon_text(&part)?;
                if !allowed.contains(&text) && !proves(&text, &c.hyps) {
                    premises.push(part);
                }
            }
        }
        let stmt = subst_formula(&sig.goal, &sub)?;
        if premises.is_empty() {
            Ok(stmt)
        } else {
            Ok(disj(vec![negate_formula(&conj(premises)), stmt]))
        }
    }

    fn intro_case(
        &self,
        goal: &Formula,
        c: &PCtx,
        x: &str,
    ) -> Result<(Formula, PCtx), KernelError> {
        if goal.kind != LogicOp::Forall || goal.args.len() != 1 {
            return Err(KernelError::msg(format!(
                "intro proves a universal, not {goal}"
            )));
        }
        if x.is_empty()
            || is_bound_name(x)
            || x.contains(['(', ')', ',', ' ', '+', '-', '*', '%'])
        {
            return Err(KernelError::msg(format!(
                "intro needs a variable name, not {x:?}"
            )));
        }
        let mut used = det_set();
        collect_atom_heads(goal, &mut used);
        for h in &c.hyps {
            if let Ok(f) = parse_formula(h) {
                collect_atom_heads(&f, &mut used);
            }
        }
        if c.vars.contains_key(x)
            || used.contains(x)
            || self.env.decl_by_name(x).is_some()
            || hi_kernel::ast::builtin_type(x).is_some()
        {
            return Err(KernelError::msg(format!("intro's variable {x} is not fresh")));
        }
        let v = lin_atom(x);
        let mut sub = det_map();
        sub.insert(goal.var.clone(), v.clone());
        let body = subst_formula(&goal.args[0], &sub)?;
        let mut vars = c.vars.clone();
        vars.insert(x.to_string(), int_type());
        let mut bounds = Vec::new();
        if let Some(ref lo) = goal.left {
            bounds.push(atom_f(lo.clone(), CompOp::Le, v.clone()));
        }
        if let Some(ref hi) = goal.right {
            bounds.push(atom_f(v, CompOp::Le, hi.clone()));
        }
        let cc = PCtx {
            hyps: c.hyps.clone(),
            ints: c.ints.clone(),
            vars,
            laws: c.laws.clone(),
        }
        .add(&bounds);
        Ok((body, cc))
    }

    /// Synthesizes and kernel-checks a theorem/lemma proof from its tactic script.
    pub fn prove_and_check(
        &mut self,
        d: &Decl,
        tactics: &[Tactic],
    ) -> Result<Proof, KernelError> {
        let goal = theorem_goal(d).ok_or_else(|| {
            KernelError::msg(format!("{} does not state a proposition", d.name))
        })?;
        let ctx = hi_kernel::proofcheck::decl_context(d);
        let proof = self.prove(&goal, &ctx, tactics)?;
        self.proof_env().check(&proof, &goal, &ctx, 0)?;
        Ok(proof)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct GVal {
    guard: Option<Formula>,
    val: LinExpr,
}

impl GVal {
    fn plain(val: LinExpr) -> Self {
        Self { guard: None, val }
    }
}

enum PatMatch {
    Yes(DetHashMap<String, LinExpr>),
    Cond(Box<Formula>, DetHashMap<String, LinExpr>),
    No,
}

fn match_pattern_lin(
    pat: &hi_kernel::ast::Pattern,
    scrut: &LinExpr,
    env: &DetHashMap<String, LinExpr>,
) -> PatMatch {
    match pat.kind {
        PatternKind::Wildcard => PatMatch::Yes(env.clone()),
        PatternKind::Var => {
            let mut next = env.clone();
            if !pat.name.is_empty() && pat.name != "_" {
                next.insert(pat.name.clone(), scrut.clone());
            }
            PatMatch::Yes(next)
        }
        PatternKind::Literal => {
            let Ok(v) = parse_num(&pat.lit) else {
                return PatMatch::No;
            };
            let target = lin_const(v);
            if is_const_lin(scrut) {
                if scrut.const_val == v {
                    PatMatch::Yes(env.clone())
                } else {
                    PatMatch::No
                }
            } else {
                PatMatch::Cond(
                    Box::new(atom_f(scrut.clone(), CompOp::Eq, target)),
                    env.clone(),
                )
            }
        }
        PatternKind::Ctor => {
            let Some(k) = single_atom(scrut) else {
                return PatMatch::No;
            };
            let (head, args) = split_app(k).unwrap_or((k, Vec::new()));
            if head != pat.name {
                return PatMatch::No;
            }
            let rt_args: Vec<&hi_kernel::ast::Pattern> =
                pat.args.iter().skip(pat.implicit).collect();
            if args.len() != rt_args.len() {
                return PatMatch::No;
            }
            let mut cur_env = env.clone();
            let mut conds = Vec::new();
            for (sub_p, a_text) in rt_args.into_iter().zip(args) {
                let Ok(al) = parse_lin_text(a_text) else {
                    return PatMatch::No;
                };
                match match_pattern_lin(sub_p, &al, &cur_env) {
                    PatMatch::Yes(e) => cur_env = e,
                    PatMatch::Cond(c, e) => {
                        conds.push(*c);
                        cur_env = e;
                    }
                    PatMatch::No => return PatMatch::No,
                }
            }
            if conds.is_empty() {
                PatMatch::Yes(cur_env)
            } else {
                PatMatch::Cond(Box::new(conj(conds)), cur_env)
            }
        }
        PatternKind::Tuple | PatternKind::Inl | PatternKind::Inr => PatMatch::No,
    }
}

fn guard_and(a: Option<Formula>, b: Option<Formula>) -> Option<Formula> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(conj(vec![x, y])),
    }
}

fn within_f(i: &LinExpr, n: &LinExpr) -> Formula {
    conj(vec![
        atom_f(i.clone(), CompOp::Ge, lin_const(0)),
        atom_f(i.clone(), CompOp::Lt, n.clone()),
    ])
}

fn slicing_f(i: &LinExpr, j: &LinExpr, n: &LinExpr) -> Formula {
    conj(vec![
        atom_f(i.clone(), CompOp::Ge, lin_const(0)),
        atom_f(i.clone(), CompOp::Le, j.clone()),
        atom_f(j.clone(), CompOp::Le, n.clone()),
    ])
}

fn any_case(cs: &[GVal], f: impl Fn(&LinExpr) -> Formula) -> Formula {
    let parts: Vec<Formula> = cs
        .iter()
        .map(|c| {
            let p = f(&c.val);
            match &c.guard {
                Some(g) => conj(vec![g.clone(), p]),
                None => p,
            }
        })
        .collect();
    disj(parts)
}

fn with_residual(defined: Vec<GVal>, self_lin: &LinExpr) -> Vec<GVal> {
    let mut kept = Vec::new();
    let mut guards = Vec::new();
    for gv in defined {
        if let Some(ref g) = gv.guard {
            match formula_value(g) {
                Some(true) => return vec![GVal::plain(gv.val)],
                Some(false) => continue,
                None => guards.push(g.clone()),
            }
        } else {
            return vec![gv];
        }
        kept.push(gv);
    }
    if kept.is_empty() {
        return vec![GVal::plain(self_lin.clone())];
    }
    let res_guard = negate_formula(&disj(guards));
    if formula_value(&res_guard) != Some(false) {
        kept.push(GVal {
            guard: Some(res_guard),
            val: self_lin.clone(),
        });
    }
    kept
}

fn split_atoms(f: &Formula, key: &str, alts: &[GVal]) -> Result<Formula, KernelError> {
    let split = |target: &Formula| -> Result<Formula, KernelError> {
        let mut parts = Vec::with_capacity(alts.len());
        for alt in alts {
            let mut sub = det_map();
            sub.insert(key.to_string(), alt.val.clone());
            let mut g = subst_formula(target, &sub)?;
            if let Some(ref guard) = alt.guard {
                g = disj(vec![negate_formula(guard), g]);
            }
            parts.push(g);
        }
        Ok(conj(parts))
    };
    match f.kind {
        LogicOp::Atom => {
            if !mentions_atom(f, key) {
                return Ok(f.clone());
            }
            split(f)
        }
        LogicOp::And | LogicOp::Or | LogicOp::Not => {
            let mut args = Vec::with_capacity(f.args.len());
            for a in &f.args {
                args.push(split_atoms(a, key, alts)?);
            }
            Ok(Formula {
                kind: f.kind,
                args,
                ..Formula::default()
            })
        }
        LogicOp::Forall | LogicOp::Exists if f.args.len() == 1 => {
            let bounds = Formula {
                kind: LogicOp::Atom,
                comp: CompOp::Eq,
                left: f.left.clone(),
                right: f.right.clone(),
                ..Formula::default()
            };
            if mentions_atom(&bounds, key) {
                return split(f);
            }
            let body = split_atoms(&f.args[0], key, alts)?;
            Ok(Formula {
                kind: f.kind,
                var: f.var.clone(),
                left: f.left.clone(),
                right: f.right.clone(),
                args: vec![body],
                span: f.span,
                ..Formula::default()
            })
        }
        _ => Ok(f.clone()),
    }
}

fn sorted_atoms(goal: &Formula) -> Vec<String> {
    let mut atoms = det_set();
    formula_atoms(goal, &mut atoms);
    let mut keys: Vec<String> = atoms.into_iter().collect();
    keys.sort_unstable();
    keys
}

fn mentions_atom(f: &Formula, atom: &str) -> bool {
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    atoms.contains(atom)
}

fn prune_cases(alts: Vec<GVal>, facts: &[String]) -> Vec<GVal> {
    let mut out = Vec::new();
    for a in alts {
        if let Some(ref g) = a.guard
            && let Ok(ng) = canon_text(&negate_formula(g))
            && proves(&ng, facts)
        {
            continue;
        }
        out.push(a);
    }
    if out.len() == 1 {
        out[0].guard = None;
    }
    out
}

fn recurses_in(alts: &[GVal], fn_name: &str) -> bool {
    let prefix = format!("{fn_name}(");
    alts.iter().any(|a| a.val.to_string().contains(&prefix))
}

fn orient_equation(f: &Formula) -> Option<(String, LinExpr)> {
    if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
        return None;
    }
    let (fl, fr) = (f.left.as_ref()?, f.right.as_ref()?);
    let l = single_atom(fl);
    let r = single_atom(fr);
    let is_app = |k: &str| split_app(k).is_some();
    let mentions = |key: &str, other: &LinExpr| {
        let mut atoms = det_set();
        formula_atoms(&atom_f(other.clone(), CompOp::Eq, LinExpr::default()), &mut atoms);
        atoms.iter().any(|a| a.contains(key))
    };
    match (l, r) {
        (Some(mut lk), Some(mut rk)) => {
            if lk.len() < rk.len() || (lk.len() == rk.len() && lk < rk) {
                std::mem::swap(&mut lk, &mut rk);
            }
            if rk.contains(lk) || !is_app(lk) {
                return None;
            }
            Some((lk.to_string(), lin_atom(rk)))
        }
        (Some(lk), None) if is_app(lk) && !mentions(lk, fr) => Some((lk.to_string(), fr.clone())),
        (None, Some(rk)) if is_app(rk) && !mentions(rk, fl) => Some((rk.to_string(), fl.clone())),
        _ => None,
    }
}

fn flatten_conjuncts(f: &Formula, out: &mut Vec<Formula>) {
    if f.kind == LogicOp::And {
        for a in &f.args {
            flatten_conjuncts(a, out);
        }
    } else {
        out.push(f.clone());
    }
}

fn simplify_rec(f: &Formula, ctx: &[String], sub: &DetHashMap<String, LinExpr>) -> Formula {
    if let Some(v) = formula_value(f) {
        return if v {
            Formula::true_f()
        } else {
            Formula::false_f()
        };
    }
    match f.kind {
        LogicOp::And | LogicOp::Or => {
            let is_and = f.kind == LogicOp::And;
            let mut out = Vec::new();
            let mut inner_ctx = ctx.to_vec();
            let mut inner_sub = sub.clone();
            for a in &f.args {
                let sa = simplify_rec(a, &inner_ctx, &inner_sub);
                if (is_and && sa.kind == LogicOp::False) || (!is_and && sa.kind == LogicOp::True) {
                    return sa;
                }
                if (is_and && sa.kind == LogicOp::True) || (!is_and && sa.kind == LogicOp::False) {
                    continue;
                }
                let known = if is_and {
                    sa.clone()
                } else {
                    negate_formula(&sa)
                };
                out.push(sa);
                let mut cs = Vec::new();
                flatten_conjuncts(&known, &mut cs);
                for k in cs {
                    if k.kind != LogicOp::Atom {
                        continue;
                    }
                    if let Ok(t) = canon_text(&k)
                        && !inner_ctx.contains(&t)
                    {
                        inner_ctx.push(t);
                    }
                    if let Some((from, to)) = orient_equation(&k) {
                        inner_sub.insert(from, to);
                    }
                }
            }
            if is_and { conj(out) } else { disj(out) }
        }
        LogicOp::Not if f.args.len() == 1 => {
            let inner = simplify_rec(&f.args[0], ctx, sub);
            negate_formula(&inner)
        }
        LogicOp::Atom => {
            let cur = if !sub.is_empty() {
                subst_formula(f, sub).unwrap_or_else(|_| f.clone())
            } else {
                f.clone()
            };
            if let Some(v) = formula_value(&cur) {
                return if v {
                    Formula::true_f()
                } else {
                    Formula::false_f()
                };
            }
            if let Ok(t) = canon_text(&cur) {
                if ctx.iter().any(|h| h == &t) || proves(&t, ctx) {
                    return Formula::true_f();
                }
                if let Ok(nt) = canon_text(&negate_formula(&cur))
                    && (ctx.iter().any(|h| h == &nt) || proves(&nt, ctx))
                {
                    return Formula::false_f();
                }
            }
            cur
        }
        _ => f.clone(),
    }
}

fn match_atom_pattern(
    pat: &str,
    target: &str,
    params: &DetHashSet<String>,
    sub: &mut DetHashMap<String, LinExpr>,
) -> bool {
    if params.contains(pat) {
        let Ok(t) = parse_lin_text(target) else {
            return false;
        };
        if let Some(prev) = sub.get(pat) {
            return prev.to_string() == t.to_string();
        }
        sub.insert(pat.to_string(), t);
        return true;
    }
    let Some((ph, pargs)) = split_app(pat) else {
        return pat == target;
    };
    let Some((th, targs)) = split_app(target) else {
        return false;
    };
    if ph != th || pargs.len() != targs.len() {
        return false;
    }
    for (pa, ta) in pargs.into_iter().zip(targs) {
        if !match_atom_pattern(pa, ta, params, sub) {
            return false;
        }
    }
    true
}

fn context_facts(goal: &Formula, c: &PCtx) -> Vec<String> {
    let mut atoms = det_set();
    formula_atoms(goal, &mut atoms);
    for h in &c.hyps {
        if let Ok(f) = parse_formula(h) {
            formula_atoms(&f, &mut atoms);
        }
    }
    let mut keys: Vec<String> = atoms.into_iter().collect();
    keys.sort_unstable();
    let mut facts = Vec::new();
    let mut str_lits = Vec::new();
    for k in &keys {
        if string_atom_value(k).is_some() {
            str_lits.push(k.clone());
            continue;
        }
        if let Some((head, args)) = split_app(k) {
            match head {
                "len" | "string_len" => {
                    if let Ok(t) = canon_text(&atom_f(lin_atom(k), CompOp::Ge, lin_const(0))) {
                        facts.push(t);
                    }
                }
                "string_byte" => {
                    if let Ok(t) = canon_text(&atom_f(lin_atom(k), CompOp::Ge, lin_const(0))) {
                        facts.push(t);
                    }
                    if let Ok(t) = canon_text(&atom_f(lin_atom(k), CompOp::Le, lin_const(255))) {
                        facts.push(t);
                    }
                }
                "string_eq" => {
                    if let Ok(t) = canon_text(&atom_f(lin_atom(k), CompOp::Ge, lin_const(0))) {
                        facts.push(t);
                    }
                    if let Ok(t) = canon_text(&atom_f(lin_atom(k), CompOp::Le, lin_const(1))) {
                        facts.push(t);
                    }
                }
                "$mod" if args.len() == 2 => {
                    if let (Ok(a), Ok(b)) = (parse_lin_text(args[0]), parse_lin_text(args[1]))
                        && let Ok(rf) = rem_facts(&a, &b, &lin_atom(k))
                    {
                        for f in rf {
                            if let Ok(t) = canon_text(&f) {
                                facts.push(t);
                            }
                        }
                    }
                }
                "$div" if args.len() == 2 => {
                    if let (Ok(a), Ok(b)) = (parse_lin_text(args[0]), parse_lin_text(args[1]))
                        && let Ok(bq) = mul_lin(&b, &lin_atom(k))
                    {
                        let mut r = a.clone();
                        if add_lin_checked(&mut r, &bq, -1).is_ok()
                            && let Ok(rf) = rem_facts(&a, &b, &r)
                        {
                            for f in rf {
                                if let Ok(t) = canon_text(&f) {
                                    facts.push(t);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for i in 0..str_lits.len() {
        for j in (i + 1)..str_lits.len() {
            facts.push(format!("{} ≠ {}", str_lits[i], str_lits[j]));
        }
    }
    facts
}

pub fn relevant_ints(goal: &Formula, c: &PCtx) -> Vec<String> {
    let mut atoms = det_set();
    formula_atoms(goal, &mut atoms);
    for h in &c.hyps {
        if let Ok(f) = parse_formula(h) {
            formula_atoms(&f, &mut atoms);
        }
    }
    let mut out = Vec::new();
    let mut seen = det_set();
    for x in &c.ints {
        if atoms.contains(x) && seen.insert(x.as_str()) {
            out.push(x.clone());
        }
    }
    out
}

fn induction_var(goal: &Formula, c: &PCtx, t: &Tactic) -> Result<String, KernelError> {
    if let Some(v) = t.args.first() {
        return Ok(v.clone());
    }
    let mut vars = det_set();
    formula_vars(goal, &mut vars);
    let mut cands = Vec::new();
    for x in vars {
        if let Some(ty) = c.vars.get(&x)
            && (is_nat_type(ty) || (type_base(ty).kind == TermKind::Con && !is_int_type(ty)))
        {
            cands.push(x);
        }
    }
    cands.sort_unstable();
    if cands.len() != 1 {
        return Err(KernelError::msg(format!(
            "name the induction variable (candidates: {})",
            cands.join(", ")
        )));
    }
    Ok(cands.remove(0))
}

fn collect_atom_heads(f: &Formula, out: &mut DetHashSet<String>) {
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    for a in atoms {
        if let Some((h, _)) = split_app(&a) {
            out.insert(h.to_string());
        } else {
            out.insert(a);
        }
    }
}

/// Ensures `LinExpr` coefficients are canonical.
pub fn normalize_lin(mut l: LinExpr) -> LinExpr {
    l.coeff.retain(|_, v| *v != 0);
    if l.coeff.is_empty() {
        l.coeff = BTreeMap::new();
    }
    l
}

fn dotted_name(e: &Expr) -> Option<String> {
    match e.kind {
        ExprKind::Ident => Some(e.name.clone()),
        ExprKind::Field => {
            let prefix = dotted_name(e.value.as_deref()?)?;
            Some(format!("{prefix}.{}", e.name))
        }
        _ => None,
    }
}

/// Resolves surface induction case field access `x.1`, `x.2` (1-based) against `vars`
/// (supporting both 0-based `x$0`/`x$1` and 1-based `x$1`/`x$2` kernel naming).
fn resolve_case_field(n: &str, vars: &DetHashMap<String, Term>) -> Option<String> {
    let parts: Vec<&str> = n.split('.').collect();
    if parts.len() < 2 {
        return None;
    }
    let mut cur = parts[0].to_string();
    for seg in &parts[1..] {
        if let Ok(k) = seg.parse::<usize>()
            && k >= 1
        {
            let zero_base = format!("{cur}$0");
            let cand0 = format!("{cur}${}", k - 1);
            let cand1 = format!("{cur}${k}");
            if vars.contains_key(&zero_base) && vars.contains_key(&cand0) {
                cur = cand0;
                continue;
            }
            if vars.contains_key(&cand1) {
                cur = cand1;
                continue;
            }
            return None;
        }
        let cand = format!("{cur}${seg}");
        if vars.contains_key(&cand) {
            cur = cand;
        } else {
            return None;
        }
    }
    vars.contains_key(&cur).then_some(cur)
}

fn is_prop_param(ty: &Term) -> bool {
    let b = type_base(ty);
    if b.kind == TermKind::Refine && !b.args.is_empty() {
        let inner = type_base(&b.args[0]);
        return matches!(inner.kind, TermKind::Prop | TermKind::SProp)
            || (inner.kind == TermKind::Con && (inner.name == "Prop" || inner.name == "SProp"));
    }
    matches!(b.kind, TermKind::Prop | TermKind::SProp)
        || (b.kind == TermKind::Con && (b.name == "Prop" || b.name == "SProp"))
}

fn builtin_law_sig(name: &str) -> Option<LawSig> {
    let (param_specs, req_str, stmt_str): (&[(&str, Term)], &str, &str) = match name {
        "string_ext" => (
            &[("s", hi_kernel::ast::con("String")), ("t", hi_kernel::ast::con("String"))],
            "",
            "(string_eq(s,t) = 1 ∨ string_len(s) ≠ string_len(t) ∨ (∃ %0 ∈ [0, -1 + string_len(s)], string_byte(s,%0) ≠ string_byte(t,%0)))",
        ),
        "string_concat_assoc" => (
            &[
                ("s", hi_kernel::ast::con("String")),
                ("t", hi_kernel::ast::con("String")),
                ("u", hi_kernel::ast::con("String")),
            ],
            "",
            "string_concat(string_concat(s,t),u) = string_concat(s,string_concat(t,u))",
        ),
        "string_concat_bytes" => (
            &[("s", hi_kernel::ast::con("String")), ("t", hi_kernel::ast::con("String"))],
            "",
            "(string_len(string_concat(s,t)) = string_len(s) + string_len(t) ∧ (∀ %0 ∈ [0, -1 + string_len(s)], string_byte(string_concat(s,t),%0) = string_byte(s,%0)) ∧ (∀ %0 ∈ [0, -1 + string_len(t)], string_byte(string_concat(s,t),%0 + string_len(s)) = string_byte(t,%0)))",
        ),
        "string_slice_bytes" => (
            &[
                ("s", hi_kernel::ast::con("String")),
                ("i", int_type()),
                ("j", int_type()),
            ],
            "(0 ≤ i ∧ i ≤ j ∧ j ≤ string_len(s))",
            "(string_len(string_slice(s,i,j)) = j - i ∧ (∀ %0 ∈ [0, -1 + j - i], string_byte(string_slice(s,i,j),%0) = string_byte(s,i + %0)))",
        ),
        "string_of_bytes_bytes" => (
            &[
                ("a", hi_kernel::ast::array_of(int_type())),
                ("i", int_type()),
                ("j", int_type()),
            ],
            "(0 ≤ i ∧ i ≤ j ∧ j ≤ len(a))",
            "(string_len(string_of_bytes(a,i,j)) = j - i ∧ (∀ %0 ∈ [0, -1 + j - i], (array_get(a,i + %0) < 0 ∨ array_get(a,i + %0) > 255 ∨ string_byte(string_of_bytes(a,i,j),%0) = array_get(a,i + %0))))",
        ),
        _ => return None,
    };
    let goal = parse_formula(stmt_str).ok()?;
    let mut requires = Vec::new();
    if !req_str.is_empty() {
        requires.push(parse_formula(req_str).ok()?);
    }
    let params = param_specs
        .iter()
        .map(|(n, ty)| Binding::new((*n).to_string(), Mult::Unrestricted, ty.clone()))
        .collect();
    Some(LawSig {
        name: name.to_string(),
        params,
        requires,
        goal,
    })
}
