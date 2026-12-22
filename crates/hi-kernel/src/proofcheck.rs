//! Kernel proof term verifier: replays all 13 `ProofKind` forms, all 7 `PRewrite`
//! step kinds (`hyp`, `hyp←`, `unfold`, `law`, `revert`, `decide`, `theory`),
//! builtin array/string/char theories, structural induction, and class/instance laws.

use hi_base::{DetHashMap, DetHashSet, Mult, det_map, det_set};

use crate::ast::{
    Binding, Certificate, CompOp, Decl, Formula, KernelError, LinExpr, LogicOp, Pattern,
    PatternKind, Proof, ProofKind, Term, TermKind, array_of, con, int_type, is_bool_type,
    is_int_type, is_nat_type, logical_builtin, pi_head, subst_term, type_base, unwrap_computation,
    value_base,
};
use crate::cert_replay::{certificate_hyps, verify_certificate};
use crate::data_term::{CtorInfo, DataInfo};
use crate::formula::{
    FLOAT_ORD, FLOAT_ORD_INF, FLOAT_ORD_NAN, add_lin_checked, app_atom, app_key, atom_f,
    canon_formula, canon_text, conj, disj, div_value, formula_atoms, formula_key, formula_value,
    formula_vars, is_bound_name, is_const_lin, lin_args, lin_atom, lin_const, lin_plus, lin_sub,
    monomial_factors, mul_lin, negate_formula, parse_formula, parse_lin_text, parse_num,
    range_facts, rem_facts, single_atom, split_app, string_atom, string_atom_value, subst_formula,
    subst_lin, trivial,
};
use crate::vcgen::{Pred, inst_preds, preds_of};
use crate::KEnv;

const MAX_PROOF_DEPTH: usize = 256;
const MAX_EVAL_CASES: usize = 64;
const MAX_INLINE: usize = 8;
const MAX_RESOLVE: usize = 32;
const MAX_THEORY_DEPTH: usize = 4;
const MAX_CONST_STEPS: usize = 64;
const MAX_LITERAL_BYTES: usize = 4096;

struct EvalCtx<'a> {
    known: &'a DetHashMap<String, LinExpr>,
    facts: Option<&'a [String]>,
    resolve: Option<&'a DetHashSet<String>>,
    resolving: usize,
    resolved: usize,
}

impl<'a> EvalCtx<'a> {
    fn plain(known: &'a DetHashMap<String, LinExpr>) -> Self {
        Self {
            known,
            facts: None,
            resolve: None,
            resolving: 0,
            resolved: 0,
        }
    }

    fn drop_refuted(&self, env: &KEnv<'_>, guard: Option<&Formula>) -> bool {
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
            .is_some_and(|ng| facts.iter().any(|h| h == &ng) || env.oracle.proves(&ng, facts))
    }
}

// Rewrite step kinds (`Proof.tactic` on a `ProofKind::Rewrite` node).
pub const STEP_HYP: &str = "hyp";
pub const STEP_HYP_REV: &str = "hyp←";
pub const STEP_UNFOLD: &str = "unfold";
pub const STEP_LAW: &str = "law";
pub const STEP_REVERT: &str = "revert";
pub const STEP_DECIDE: &str = "decide";
pub const STEP_THEORY: &str = "theory";

// ---------------------------------------------------------------------------
// Logical Context & Law Signature
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LawSig {
    pub name: String,
    pub params: Vec<Binding>,
    pub requires: Vec<Formula>,
    pub goal: Formula,
}

#[derive(Debug, Clone, Default)]
pub struct PCtx {
    pub hyps: Vec<String>,
    pub ints: Vec<String>,
    pub vars: DetHashMap<String, Term>,
    pub laws: DetHashMap<String, LawSig>,
}

impl PCtx {
    pub fn allowed(&self) -> DetHashSet<String> {
        let mut out = det_set();
        for h in &self.hyps {
            out.insert(h.clone());
        }
        for h in range_facts(&self.ints) {
            out.insert(h);
        }
        out
    }

    pub fn add(&self, fs: &[Formula]) -> Self {
        let mut n = self.clone();
        for f in fs {
            if f.kind == LogicOp::True {
                continue;
            }
            if let Ok(t) = canon_text(f)
                && !n.hyps.contains(&t)
            {
                n.hyps.push(t);
            }
        }
        n
    }

    pub fn without(&self, h: &str) -> Self {
        let mut n = self.clone();
        n.hyps.retain(|x| x != h);
        n
    }
}

pub fn var_facts(x: &str, ty: &Term) -> Vec<Formula> {
    let v = lin_atom(x);
    let mut fs = inst_preds(&preds_of(ty), &v, &det_map()).unwrap_or_default();
    if is_bool_type(ty) {
        fs.push(atom_f(lin_const(0), CompOp::Le, v.clone()));
        fs.push(atom_f(v.clone(), CompOp::Le, lin_const(1)));
    }
    let b = value_base(ty);
    if b.kind == TermKind::Con {
        if b.name == "String" && b.args.is_empty() {
            fs.push(atom_f(
                app_atom("string_len", &[v]),
                CompOp::Le,
                lin_const(i64::MAX),
            ));
        } else if b.name == "Array" && b.args.len() == 1 {
            fs.push(atom_f(
                app_atom("len", &[v]),
                CompOp::Le,
                lin_const(i64::MAX),
            ));
        }
    }
    fs
}

pub fn decl_context(d: &Decl) -> PCtx {
    let mut c = PCtx::default();
    for b in &d.params {
        if let Some(bt) = b.ty.as_deref() {
            c.vars.insert(b.name.clone(), bt.clone());
            c = c.add(&var_facts(&b.name, bt));
            if is_int_type(bt) {
                c.ints.push(b.name.clone());
            }
        }
    }
    for ct in &d.contracts {
        if ct.kind == "requires"
            && let Some(ref f) = ct.formula
        {
            c = c.add(std::slice::from_ref(f));
        }
    }
    c
}

pub fn theorem_goal(d: &Decl) -> Option<Formula> {
    let res = d.result.as_deref()?;
    let t = type_base(res);
    if t.kind != TermKind::Refine || t.args.is_empty() {
        return None;
    }
    let f = t.formula.as_ref()?;
    let b = type_base(&t.args[0]);
    if b.kind != TermKind::Prop && !(b.kind == TermKind::Con && b.name == "Prop") {
        return None;
    }
    canon_formula(f).ok()
}

// ---------------------------------------------------------------------------
// Guarded Values (for definition unfolding & builtin theory rewrites)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct GVal {
    guard: Option<Formula>,
    val: LinExpr,
}

fn guard_and(a: Option<Formula>, b: Option<Formula>) -> Option<Formula> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(conj(vec![x, y])),
    }
}

// ---------------------------------------------------------------------------
// Proof Environment & Checker
// ---------------------------------------------------------------------------

pub struct ProofEnv<'a> {
    pub env: &'a KEnv<'a>,
    pub limit: usize,
}

impl<'a> ProofEnv<'a> {
    pub fn new(env: &'a KEnv<'a>) -> Self {
        Self {
            env,
            limit: env.decls_len,
        }
    }

    pub fn with_limit(env: &'a KEnv<'a>, limit: usize) -> Self {
        Self { env, limit }
    }

    pub fn check_theorem(&self, d: &Decl) -> Result<(), KernelError> {
        if d.has_modifier("class_law") {
            return self.check_class_law(d);
        }
        if d.is_partial() {
            return Err(KernelError::msg(format!(
                "{} {} cannot be partial",
                d.kind, d.name
            )));
        }
        if !d.effect.is_empty() {
            return Err(KernelError::msg(format!(
                "{} {} must have an empty effect row, not {}",
                d.kind, d.name, d.effect
            )));
        }
        let proof = d
            .proof
            .as_deref()
            .ok_or_else(|| KernelError::msg("theorem has no proof"))?;
        let Some(goal) = theorem_goal(d) else {
            if proof.kind == ProofKind::Exact && d.body.is_some() {
                check_term_proof_totality(self.env, d)?;
                return Ok(());
            }
            let res = d
                .result
                .as_deref()
                .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
            return Err(KernelError::msg(format!(
                "statement {res} is not a proposition of the refinement logic"
            )));
        };
        if proof.kind == ProofKind::Exact {
            return Err(KernelError::msg(
                "a proposition needs a proof, not a value",
            ));
        }
        let limit = self.env.decl_order.get(&d.name).copied().unwrap_or(self.limit);
        let scoped = ProofEnv::with_limit(self.env, limit);
        scoped.check(proof, &goal, &decl_context(d), 0)?;
        if d.law_lhs.is_some() {
            scoped.check_law_sides(d, &goal)?;
        }
        Ok(())
    }

    pub fn check(
        &self,
        p: &Proof,
        goal: &Formula,
        c: &PCtx,
        depth: usize,
    ) -> Result<(), KernelError> {
        if depth > MAX_PROOF_DEPTH {
            return Err(KernelError::msg("proof nesting too deep"));
        }
        match p.kind {
            ProofKind::Refl => {
                if !trivial(goal) {
                    return Err(KernelError::msg(format!(
                        "refl does not prove {goal}: its sides are not equal"
                    )));
                }
                Ok(())
            }
            ProofKind::Sym => {
                if goal.kind != LogicOp::Atom || p.args.len() != 1 {
                    return Err(KernelError::msg(format!(
                        "sym needs one proof of an atomic goal, not {goal}"
                    )));
                }
                let flipped = atom_f(
                    goal.right.clone().unwrap_or_default(),
                    goal.comp.flip(),
                    goal.left.clone().unwrap_or_default(),
                );
                self.check(&p.args[0], &flipped, c, depth + 1)
            }
            ProofKind::Trans => self.check_trans(p, goal, c, depth),
            ProofKind::Congr => self.check_congr(p, goal, c, depth),
            ProofKind::Assumption => {
                let h = p.formula.trim();
                if !c.allowed().contains(h) {
                    return Err(KernelError::msg(format!(
                        "assumption {h:?} is not a hypothesis in context"
                    )));
                }
                let f = parse_formula(h)?;
                if formula_key(&f) != formula_key(goal) {
                    return Err(KernelError::msg(format!(
                        "hypothesis {h} is not the goal {goal}"
                    )));
                }
                Ok(())
            }
            ProofKind::Smt => {
                let text = canon_text(goal)?;
                let mut allowed = c.allowed();
                for f in self.context_facts(goal, c) {
                    allowed.insert(f);
                }
                check_certificate_in(p.cert.as_deref(), &text, &allowed)
            }
            ProofKind::Simp => self.check_simp(p, goal, c, depth),
            ProofKind::Rewrite => Err(KernelError::msg(
                "a rewrite step is valid only inside simp",
            )),
            ProofKind::Induction => {
                let gen_vars: Vec<String> = p
                    .formula
                    .split_whitespace()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                let cases = self.induction_cases(goal, c, &p.tactic, &gen_vars)?;
                if p.args.len() != cases.len() {
                    return Err(KernelError::msg(format!(
                        "induction on {} has {} cases, proof gives {}",
                        p.tactic,
                        cases.len(),
                        p.args.len()
                    )));
                }
                for (arg, (name, case_goal, case_ctx)) in p.args.iter().zip(cases) {
                    self.check(arg, &case_goal, &case_ctx, depth + 1)
                        .map_err(|e| KernelError::msg(format!("induction case {name}: {e}")))?;
                }
                Ok(())
            }
            ProofKind::Exact => Err(KernelError::msg(
                "a value is a proof only of a declaration's statement",
            )),
            ProofKind::Decrease => Err(KernelError::msg(
                "a termination proof proves the decrease goals of a function, not a proposition",
            )),
            ProofKind::Have => {
                if p.args.len() != 1 {
                    return Err(KernelError::msg("have needs the proof that uses it"));
                }
                let h = self.have_fact(&p.tactic, &p.formula, c)?;
                self.check(&p.args[0], goal, &c.add(&[h]), depth + 1)
            }
            ProofKind::Intro => {
                if p.args.len() != 1 {
                    return Err(KernelError::msg("intro needs the proof of the body"));
                }
                let (body, cc) = self.intro_case(goal, c, &p.tactic)?;
                self.check(&p.args[0], &body, &cc, depth + 1)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Trans & Congr
    // -----------------------------------------------------------------------

    fn check_trans(
        &self,
        p: &Proof,
        goal: &Formula,
        c: &PCtx,
        depth: usize,
    ) -> Result<(), KernelError> {
        if goal.kind != LogicOp::Atom || p.args.len() != 2 {
            return Err(KernelError::msg(format!(
                "trans needs two proofs of an atomic goal, not {goal}"
            )));
        }
        let first = claim(&p.args[0])?;
        let second = claim(&p.args[1])?;
        if first.kind != LogicOp::Atom || second.kind != LogicOp::Atom {
            return Err(KernelError::msg("trans composes comparisons only"));
        }
        let gl = goal.left.as_ref().unwrap();
        let gr = goal.right.as_ref().unwrap();
        let fl = first.left.as_ref().unwrap();
        let fr = first.right.as_ref().unwrap();
        let sl = second.left.as_ref().unwrap();
        let sr = second.right.as_ref().unwrap();
        if !same_value(fl, gl) || !same_value(sr, gr) || !same_value(fr, sl) {
            return Err(KernelError::msg(format!(
                "trans steps {first} and {second} do not chain to {goal}"
            )));
        }
        let (Some(r1), Some(r2)) = (rel_of(first.comp), rel_of(second.comp)) else {
            return Err(KernelError::msg("trans does not compose ≠"));
        };
        let Some(r) = compose_rel(r1, r2) else {
            return Err(KernelError::msg(format!(
                "{} then {} does not give {}",
                first.comp, second.comp, goal.comp
            )));
        };
        if !entails_rel(r, goal.comp) {
            return Err(KernelError::msg(format!(
                "{} then {} does not give {}",
                first.comp, second.comp, goal.comp
            )));
        }
        self.check(&p.args[0], &first, c, depth + 1)?;
        self.check(&p.args[1], &second, c, depth + 1)
    }

    fn check_congr(
        &self,
        p: &Proof,
        goal: &Formula,
        c: &PCtx,
        depth: usize,
    ) -> Result<(), KernelError> {
        if goal.kind != LogicOp::Atom || goal.comp != CompOp::Eq || p.args.is_empty() {
            return Err(KernelError::msg(format!(
                "congr proves an equation from equations, not {goal}"
            )));
        }
        let mut claims = Vec::with_capacity(p.args.len());
        let mut sub = det_map();
        let mut atomic = true;
        for a in &p.args {
            let f = claim(a)?;
            if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
                return Err(KernelError::msg("congr premises must be equations"));
            }
            if let Some(x) = f.left.as_ref().and_then(single_atom) {
                sub.insert(x.to_string(), f.right.clone().unwrap_or_default());
            } else {
                atomic = false;
            }
            claims.push(f);
        }
        let gl = goal.left.as_ref().unwrap();
        let gr = goal.right.as_ref().unwrap();
        let mut ok = false;
        if atomic
            && let Ok(l) = subst_lin(gl, &sub)
            && same_value(&l, gr)
        {
            ok = true;
        }
        if !ok
            && claims.len() == 1
            && let (Ok(d), Ok(e)) = (
                lin_sub(gl, gr),
                lin_sub(
                    claims[0].left.as_ref().unwrap(),
                    claims[0].right.as_ref().unwrap(),
                ),
            )
        {
            ok = constant_multiple(&d, &e);
        }
        if !ok {
            return Err(KernelError::msg(format!(
                "congr: {goal} does not follow from its premises"
            )));
        }
        for (a, cl) in p.args.iter().zip(&claims) {
            self.check(a, cl, c, depth + 1)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Simp & Rewrite (all 7 step kinds)
    // -----------------------------------------------------------------------

    fn check_simp(
        &self,
        p: &Proof,
        goal: &Formula,
        c: &PCtx,
        depth: usize,
    ) -> Result<(), KernelError> {
        let mut cur = goal.clone();
        let mut ctx = c.clone();
        for (i, step) in p.args.iter().enumerate() {
            if step.kind != ProofKind::Rewrite {
                if i != p.args.len() - 1 {
                    return Err(KernelError::msg("simp's closing proof must come last"));
                }
                return self.check(step, &cur, &ctx, depth + 1);
            }
            let next = self.rewrite(&cur, step, &ctx)?;
            if step.tactic == STEP_REVERT {
                ctx = ctx.without(step.formula.trim());
            }
            cur = next;
        }
        if !trivial(&cur) {
            return Err(KernelError::msg(format!("simp leaves {cur} unproved")));
        }
        Ok(())
    }

    fn rewrite(&self, goal: &Formula, step: &Proof, c: &PCtx) -> Result<Formula, KernelError> {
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
                    if r.kind != ProofKind::Rewrite || r.tactic != STEP_UNFOLD || r.goal.is_empty()
                    {
                        return Err(KernelError::msg(
                            "an unfold step's arguments name the calls it resolves",
                        ));
                    }
                    resolve.insert(r.goal.clone());
                }
                let (key, alts) = self.unfold_in(goal, &step.formula, c, &step.goal, &resolve)?;
                self.split_at(goal, &key, &alts, c)
            }
            STEP_THEORY => self.theory_rewrite(goal, c, &step.goal),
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

    fn unfold_in(
        &self,
        goal: &Formula,
        fn_name: &str,
        c: &PCtx,
        at: &str,
        resolve: &DetHashSet<String>,
    ) -> Result<(String, Vec<GVal>), KernelError> {
        let d = self.env.decl_by_name(fn_name).ok_or_else(|| {
            KernelError::msg(format!("{fn_name} is not a function with a definition"))
        })?;
        if d.kind != "fn" || d.body.is_none() {
            return Err(KernelError::msg(format!(
                "{fn_name} is not a function with a definition"
            )));
        }
        if d.is_partial()
            || !d.effect.tail.is_empty()
            || d.effect.labels.iter().any(|l| l != "alloc")
        {
            return Err(KernelError::msg(format!(
                "{fn_name} is partial or effectful; its definition is not an equation"
            )));
        }
        if d.has_modifier("instance") {
            return Err(KernelError::msg(format!("{fn_name} is an instance")));
        }
        let known = self.ctor_equations(c);
        if let Some((info, _, _)) = projection_of(self.env, fn_name)
            && info.class
        {
            return self.unfold_method(goal, fn_name, at, &known);
        }
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        let head = split_app(at).map_or(at, |(h, _)| h);
        if !atoms.contains(at) || head != fn_name {
            return Err(KernelError::msg(format!(
                "no application {at:?} of {fn_name} to unfold"
            )));
        }
        let args = if let Some((_, texts)) = split_app(at) {
            lin_args(&texts)?
        } else {
            Vec::new()
        };
        let Some(bind) = bind_runtime(&d.params, &args) else {
            let rt_len = d.params.iter().filter(|b| b.mult != Mult::Erased).count();
            return Err(KernelError::msg(format!(
                "{fn_name} takes {rt_len} runtime arguments, got {}",
                args.len()
            )));
        };
        let mut facts = c.hyps.clone();
        facts.extend(range_facts(&c.ints));
        facts.extend(self.context_facts(goal, c));
        let mut ectx = EvalCtx {
            known: &known,
            facts: Some(&facts),
            resolve: if resolve.is_empty() {
                None
            } else {
                Some(resolve)
            },
            resolving: 0,
            resolved: 0,
        };
        let alts = self.eval_definition_at(d.body.as_deref().unwrap(), &bind, &mut ectx, 0)?;
        Ok((at.to_string(), alts))
    }

    fn unfold_method(
        &self,
        goal: &Formula,
        fn_name: &str,
        at: &str,
        known: &DetHashMap<String, LinExpr>,
    ) -> Result<(String, Vec<GVal>), KernelError> {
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
        let args = lin_args(&texts)?;
        let (h, rest) = self.method_call(fn_name, &args, true, known, 0);
        if h == fn_name {
            return Err(fail());
        }
        if let Some(alts) = self.inline_method(&h, &rest, known, 0) {
            return Ok((at.to_string(), alts));
        }
        // A method of a parameterized instance unfolds only to its definition.
        let (h2, _) = self.method_call(fn_name, &args, false, known, 0);
        if h2 == fn_name {
            return Err(fail());
        }
        let key = if rest.is_empty() {
            h
        } else {
            app_key(&h, &rest)
        };
        Ok((
            at.to_string(),
            vec![GVal {
                guard: None,
                val: lin_atom(&key),
            }],
        ))
    }

    fn method_call(
        &self,
        head: &str,
        args: &[LinExpr],
        params: bool,
        known: &DetHashMap<String, LinExpr>,
        inline_depth: usize,
    ) -> (String, Vec<LinExpr>) {
        let Some((info, ci, field_idx)) = projection_of(self.env, head) else {
            return (head.to_string(), args.to_vec());
        };
        if !info.class || args.is_empty() {
            return (head.to_string(), args.to_vec());
        }
        let reduced = self.reduce_instance(&args[0], known, inline_depth);
        let Some(inst) = single_atom(&reduced) else {
            return (head.to_string(), args.to_vec());
        };
        let (name, texts) = split_app(inst).unwrap_or((inst, Vec::new()));
        let Some(d) = self.env.decl_by_name(name) else {
            return (head.to_string(), args.to_vec());
        };
        if !d.has_modifier("instance")
            || d.body.is_none()
            || (!d.params.is_empty() && !params && !ci.fields[field_idx].instance)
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
        let Ok(inst_args) = lin_args(&texts) else {
            return (head.to_string(), args.to_vec());
        };
        let Some(bind) = bind_runtime(&d.params, &inst_args) else {
            return (head.to_string(), args.to_vec());
        };
        let f = &b.args[1 + ci.params.len() + field_idx];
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
                let h = &f.args[0].name;
                let erased = self.erased_args(h);
                let mut out = Vec::new();
                for (k, a) in f.args[1..].iter().enumerate() {
                    if erased.get(k).copied().unwrap_or(false) {
                        continue;
                    }
                    let mut plain = EvalCtx::plain(known);
                    let Ok(vs) = self.eval_definition_at(a, &bind, &mut plain, inline_depth) else {
                        return (head.to_string(), args.to_vec());
                    };
                    if vs.len() != 1 || vs[0].guard.is_some() {
                        return (head.to_string(), args.to_vec());
                    }
                    out.push(vs[0].val.clone());
                }
                out.extend_from_slice(&args[1..]);
                (h.clone(), out)
            }
            _ => (head.to_string(), args.to_vec()),
        }
    }

    fn reduce_instance(
        &self,
        l: &LinExpr,
        known: &DetHashMap<String, LinExpr>,
        inline_depth: usize,
    ) -> LinExpr {
        let mut cur = l.clone();
        for _ in 0..MAX_INLINE {
            let Some(x) = single_atom(&cur) else {
                return cur;
            };
            let Some((head, texts)) = split_app(x) else {
                return cur;
            };
            if texts.len() != 1 {
                return cur;
            }
            let Some((info, ci, i)) = projection_of(self.env, head) else {
                return cur;
            };
            if !info.class || !ci.fields[i].instance {
                return cur;
            }
            let Ok(arg) = parse_lin_text(texts[0]) else {
                return cur;
            };
            let (h, rest) = self.method_call(head, &[arg], true, known, inline_depth);
            if h == head {
                return cur;
            }
            cur = if rest.is_empty() {
                lin_atom(&h)
            } else {
                lin_atom(&app_key(&h, &rest))
            };
        }
        cur
    }

    fn inlinable(&self, name: &str) -> Option<&'a Decl> {
        let d = self.env.decl_by_name(name)?;
        if d.kind != "fn" || d.body.is_none() || d.is_partial() || !d.effect.labels.is_empty() {
            return None;
        }
        if name.ends_with(".default") {
            return Some(d);
        }
        if let Some((prefix, _)) = name.rsplit_once('.')
            && let Some(inst) = self.env.decl_by_name(prefix)
            && inst.has_modifier("instance")
        {
            return Some(d);
        }
        None
    }

    fn inline_method(
        &self,
        h: &str,
        args: &[LinExpr],
        known: &DetHashMap<String, LinExpr>,
        inline_depth: usize,
    ) -> Option<Vec<GVal>> {
        if inline_depth >= MAX_INLINE {
            return None;
        }
        let d = self.inlinable(h)?;
        let bind = bind_runtime(&d.params, args)?;
        let mut plain = EvalCtx::plain(known);
        self.eval_definition_at(d.body.as_deref()?, &bind, &mut plain, inline_depth + 1)
            .ok()
    }

    fn eval_builtin(&self, key: &str) -> Option<LinExpr> {
        let cs = self.theory_cases(key)?;
        if cs.len() == 1 && cs[0].guard.is_none() {
            Some(cs[0].val.clone())
        } else {
            None
        }
    }

    fn ctor_equations(&self, c: &PCtx) -> DetHashMap<String, LinExpr> {
        let mut out = det_map();
        for h in &c.hyps {
            let Ok(hf) = parse_formula(h) else {
                continue;
            };
            let mut cs = Vec::new();
            collect_conjuncts(&hf, &mut cs);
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

    fn eval_definition(
        &self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        known: &DetHashMap<String, LinExpr>,
    ) -> Result<Vec<GVal>, KernelError> {
        let mut plain = EvalCtx::plain(known);
        self.eval_definition_at(t, env, &mut plain, 0)
    }

    fn call_definition(
        &self,
        at: &str,
    ) -> Result<(&'a Term, DetHashMap<String, LinExpr>), KernelError> {
        let (fn_name, texts) = split_app(at).unwrap_or((at, Vec::new()));
        let d = self.env.decl_by_name(fn_name).ok_or_else(|| {
            KernelError::msg(format!("{fn_name} is not a function with a definition"))
        })?;
        if d.kind != "fn"
            || d.body.is_none()
            || d.is_partial()
            || !d.effect.tail.is_empty()
            || d.effect.labels.iter().any(|l| l != "alloc")
            || d.has_modifier("instance")
        {
            return Err(KernelError::msg(format!("{fn_name} is not unfoldable")));
        }
        let args = lin_args(&texts)?;
        let bind = bind_runtime(&d.params, &args).ok_or_else(|| {
            let rt_len = d.params.iter().filter(|b| b.mult != Mult::Erased).count();
            KernelError::msg(format!(
                "{fn_name} takes {rt_len} runtime arguments, got {}",
                args.len()
            ))
        })?;
        Ok((d.body.as_deref().unwrap(), bind))
    }

    fn resolve_call(&self, s: GVal, ectx: &mut EvalCtx<'_>) -> Result<Vec<GVal>, KernelError> {
        let Some(key) = single_atom(&s.val).map(str::to_string) else {
            return Ok(vec![s]);
        };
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
            let vs = self.eval_definition_at(body, &bind, ectx, 0)?;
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
                if out.len() > MAX_EVAL_CASES {
                    return Err(KernelError::msg("definition unfolds to too many cases"));
                }
            }
            Ok(out)
        })();
        ectx.resolving -= 1;
        res
    }

    fn eval_definition_at(
        &self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        ectx: &mut EvalCtx<'_>,
        inline_depth: usize,
    ) -> Result<Vec<GVal>, KernelError> {
        match t.kind {
            TermKind::Var => {
                if let Some(v) = env.get(&t.name) {
                    return Ok(vec![GVal {
                        guard: None,
                        val: v.clone(),
                    }]);
                }
                if t.name == "true" {
                    return Ok(vec![GVal {
                        guard: None,
                        val: lin_const(1),
                    }]);
                }
                if t.name == "false" {
                    return Ok(vec![GVal {
                        guard: None,
                        val: lin_const(0),
                    }]);
                }
                Ok(vec![GVal {
                    guard: None,
                    val: lin_atom(&t.name),
                }])
            }
            TermKind::Lit => {
                let v = match t.name.as_str() {
                    "bool" => lin_const(if t.text == "true" { 1 } else { 0 }),
                    "string" => lin_atom(&string_atom(&t.text)),
                    "char" => lin_const(t.value as i64),
                    _ => lin_const(parse_num(&t.text).unwrap_or(t.value as i64)),
                };
                Ok(vec![GVal {
                    guard: None,
                    val: v,
                }])
            }
            TermKind::Unit => Ok(vec![GVal {
                guard: None,
                val: lin_const(0),
            }]),
            TermKind::Cast | TermKind::Borrow | TermKind::Tick | TermKind::GradeAnn
                if !t.args.is_empty() =>
            {
                self.eval_definition_at(&t.args[0], env, ectx, inline_depth)
            }
            TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                let vals = self.eval_definition_at(&t.args[0], env, ectx, inline_depth)?;
                let mut out = Vec::new();
                for v in vals {
                    let mut inner = env.clone();
                    inner.insert(t.binds[0].name.clone(), v.val);
                    let bvs = match self.eval_definition_at(&t.args[1], &inner, ectx, inline_depth)
                    {
                        Ok(bvs) => bvs,
                        Err(_) if ectx.drop_refuted(self.env, v.guard.as_ref()) => continue,
                        Err(e) => return Err(e),
                    };
                    for mut r in bvs {
                        r.guard = guard_and(v.guard.clone(), r.guard);
                        out.push(r);
                    }
                    if out.len() > MAX_EVAL_CASES {
                        return Err(KernelError::msg("definition unfolds to too many cases"));
                    }
                }
                Ok(out)
            }
            TermKind::If if t.args.len() == 3 => {
                let conds = self.eval_cond_at(&t.args[0], env, ectx, inline_depth)?;
                let mut out = Vec::new();
                for (cg, truth) in conds {
                    let branch = if truth { &t.args[1] } else { &t.args[2] };
                    let bvs = match self.eval_definition_at(branch, env, ectx, inline_depth) {
                        Ok(bvs) => bvs,
                        Err(_) if ectx.drop_refuted(self.env, cg.as_ref()) => continue,
                        Err(e) => return Err(e),
                    };
                    for mut r in bvs {
                        r.guard = guard_and(cg.clone(), r.guard);
                        out.push(r);
                    }
                    if out.len() > MAX_EVAL_CASES {
                        return Err(KernelError::msg("definition unfolds to too many cases"));
                    }
                }
                Ok(out)
            }
            TermKind::Prim if t.args.len() == 1 && matches!(t.name.as_str(), "-" | "neg") => {
                let as_v = self.eval_definition_at(&t.args[0], env, ectx, inline_depth)?;
                let mut out = Vec::with_capacity(as_v.len());
                for a in as_v {
                    let mut s = LinExpr::default();
                    add_lin_checked(&mut s, &a.val, -1)?;
                    out.push(GVal {
                        guard: a.guard,
                        val: s,
                    });
                }
                Ok(out)
            }
            TermKind::Prim if t.args.len() == 2 => {
                let as_v = self.eval_definition_at(&t.args[0], env, ectx, inline_depth)?;
                let bs_v = self.eval_definition_at(&t.args[1], env, ectx, inline_depth)?;
                let mut out = Vec::new();
                for a in &as_v {
                    for b in &bs_v {
                        let g = guard_and(a.guard.clone(), b.guard.clone());
                        match t.name.as_str() {
                            "+" => {
                                let mut s = a.val.clone();
                                add_lin_checked(&mut s, &b.val, 1)?;
                                out.push(GVal { guard: g, val: s });
                            }
                            "-" => {
                                let mut s = a.val.clone();
                                add_lin_checked(&mut s, &b.val, -1)?;
                                out.push(GVal { guard: g, val: s });
                            }
                            "*" => {
                                let p = mul_lin(&a.val, &b.val)?;
                                out.push(GVal { guard: g, val: p });
                            }
                            "/" => {
                                let q = div_value(&a.val, &b.val, false)?;
                                out.push(GVal { guard: g, val: q });
                            }
                            "%" => {
                                let r = div_value(&a.val, &b.val, true)?;
                                out.push(GVal { guard: g, val: r });
                            }
                            "=" | "==" | "≡" | "≠" | "!=" | "<" | "≤" | "<=" | ">" | "≥" | ">=" => {
                                let comp = prim_to_comp(&t.name).unwrap();
                                let f = atom_f(a.val.clone(), comp, b.val.clone());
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
                            }
                            _ => {
                                return Err(KernelError::msg(format!(
                                    "cannot evaluate primitive {} in definition",
                                    t.name
                                )));
                            }
                        }
                    }
                }
                Ok(out)
            }
            TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                let raw_name = &t.args[0].name;
                let mut head = logical_builtin(raw_name).to_string();
                let erased = self.erased_args(raw_name);
                let mut arg_sets: Vec<Vec<GVal>> = Vec::new();
                for (i, a) in t.args[1..].iter().enumerate() {
                    if erased.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    arg_sets.push(self.eval_definition_at(a, env, ectx, inline_depth)?);
                }
                let mut combos: Vec<(Option<Formula>, Vec<LinExpr>)> = vec![(None, Vec::new())];
                for aset in arg_sets {
                    let mut next = Vec::new();
                    for (g0, xs) in &combos {
                        for gv in &aset {
                            let mut nxs = xs.clone();
                            nxs.push(gv.val.clone());
                            next.push((guard_and(g0.clone(), gv.guard.clone()), nxs));
                        }
                    }
                    combos = next;
                    if combos.len() > MAX_EVAL_CASES {
                        return Err(KernelError::msg("definition unfolds to too many cases"));
                    }
                }
                // Uncurry partial applications bound in `env` (`f(a...)` applied to `b...`).
                let mut prefix: Vec<LinExpr> = Vec::new();
                if let Some(v) = env.get(&head) {
                    let key = single_atom(v).ok_or_else(|| {
                        KernelError::msg(format!("{head} is applied but bound to {v}"))
                    })?;
                    if let Some((h, pargs)) = split_app(key) {
                        head = h.to_string();
                        prefix = lin_args(&pargs)?;
                    } else {
                        head = key.to_string();
                    }
                }
                let mut out = Vec::with_capacity(combos.len());
                for (g, xs) in combos {
                    let mut all_args = prefix.clone();
                    all_args.extend(xs);
                    let (h, margs) =
                        self.method_call(&head, &all_args, false, ectx.known, inline_depth);
                    if h != head
                        && let Some(vs) =
                            self.inline_method(&h, &margs, ectx.known, inline_depth)
                    {
                        for v in vs {
                            out.push(GVal {
                                guard: guard_and(g.clone(), v.guard),
                                val: v.val,
                            });
                        }
                        continue;
                    }
                    let key = if margs.is_empty() {
                        h
                    } else {
                        app_key(&h, &margs)
                    };
                    if let Some(bval) = self.eval_builtin(&key) {
                        out.push(GVal { guard: g, val: bval });
                        continue;
                    }
                    out.push(GVal {
                        guard: g,
                        val: lin_atom(&key),
                    });
                }
                if out.len() > MAX_EVAL_CASES {
                    return Err(KernelError::msg("definition unfolds to too many cases"));
                }
                Ok(out)
            }
            TermKind::Match if !t.args.is_empty() => {
                let raw_scruts = self.eval_definition_at(&t.args[0], env, ectx, inline_depth)?;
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
                    let cur = single_atom(&sv.val)
                        .and_then(|k| ectx.known.get(k))
                        .unwrap_or(&sv.val);
                    let mut matched_one = false;
                    let mut prior_fail: Vec<Formula> = Vec::new();
                    for cs in &t.cases {
                        let Some(pat) = cs.pattern.as_ref() else {
                            continue;
                        };
                        let Some(body) = cs.body.as_deref() else {
                            continue;
                        };
                        match match_pattern_lin(pat, cur, env) {
                            PatMatch::Yes(next_env) => {
                                matched_one = true;
                                let g = if prior_fail.is_empty() {
                                    sv.guard.clone()
                                } else {
                                    guard_and(sv.guard.clone(), Some(conj(prior_fail.clone())))
                                };
                                let bvs = match self.eval_definition_at(
                                    body,
                                    &next_env,
                                    ectx,
                                    inline_depth,
                                ) {
                                    Ok(bvs) => bvs,
                                    Err(_) if ectx.drop_refuted(self.env, g.as_ref()) => break,
                                    Err(e) => return Err(e),
                                };
                                for mut r in bvs {
                                    r.guard = guard_and(g.clone(), r.guard);
                                    out.push(r);
                                }
                                break;
                            }
                            PatMatch::Cond(cond, next_env) => {
                                matched_one = true;
                                let cond = *cond;
                                let mut gs = prior_fail.clone();
                                gs.push(cond.clone());
                                let g = guard_and(sv.guard.clone(), Some(conj(gs)));
                                let bvs = match self.eval_definition_at(
                                    body,
                                    &next_env,
                                    ectx,
                                    inline_depth,
                                ) {
                                    Ok(bvs) => bvs,
                                    Err(_) if ectx.drop_refuted(self.env, g.as_ref()) => {
                                        prior_fail.push(negate_formula(&cond));
                                        continue;
                                    }
                                    Err(e) => return Err(e),
                                };
                                for mut r in bvs {
                                    r.guard = guard_and(g.clone(), r.guard);
                                    out.push(r);
                                }
                                prior_fail.push(negate_formula(&cond));
                            }
                            PatMatch::No => {}
                        }
                    }
                    if !matched_one {
                        if ectx.drop_refuted(self.env, sv.guard.as_ref()) {
                            continue;
                        }
                        return Err(KernelError::msg(format!(
                            "match on {cur} does not reduce during unfolding"
                        )));
                    }
                }
                Ok(out)
            }
            _ => Err(KernelError::msg(format!(
                "cannot evaluate {t} during unfolding"
            ))),
        }
    }

    fn eval_cond_at(
        &self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        ectx: &mut EvalCtx<'_>,
        inline_depth: usize,
    ) -> Result<Vec<(Option<Formula>, bool)>, KernelError> {
        if t.kind == TermKind::Prim
            && t.args.len() == 2
            && let Some(comp) = prim_to_comp(&t.name)
        {
            let as_v = self.eval_definition_at(&t.args[0], env, ectx, inline_depth)?;
            let bs_v = self.eval_definition_at(&t.args[1], env, ectx, inline_depth)?;
            let mut out = Vec::new();
            for a in &as_v {
                for b in &bs_v {
                    let g = guard_and(a.guard.clone(), b.guard.clone());
                    let f = atom_f(a.val.clone(), comp, b.val.clone());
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
        let vs = self.eval_definition_at(t, env, ectx, inline_depth)?;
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

    fn law_in(
        &self,
        goal: &Formula,
        law_name: &str,
        at: &str,
        c: &PCtx,
    ) -> Result<LinExpr, KernelError> {
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        if !atoms.contains(at) {
            return Err(KernelError::msg(format!(
                "law {law_name}: target {at:?} does not occur in goal"
            )));
        }
        let d = self.env.decl_by_name(law_name).ok_or_else(|| {
            KernelError::msg(format!("law {law_name} is not declared"))
        })?;
        let idx = self.env.decl_order.get(law_name).copied().unwrap_or(usize::MAX);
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
        let stmt = theorem_goal(d).ok_or_else(|| {
            KernelError::msg(format!("{law_name} is not a proposition"))
        })?;
        if stmt.kind != LogicOp::Atom || stmt.comp != CompOp::Eq {
            return Err(KernelError::msg(format!("{law_name} is not an equation")));
        }
        let lhs = stmt.left.as_ref().unwrap();
        let rhs = stmt.right.as_ref().unwrap();
        let pat_key = single_atom(lhs).ok_or_else(|| {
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
        let _ = c;
        subst_lin(rhs, &sub)
    }

    // -----------------------------------------------------------------------
    // Contextual Simplification & Builtin Theories
    // -----------------------------------------------------------------------

    fn context_facts(&self, goal: &Formula, c: &PCtx) -> Vec<String> {
        let mut fs = vec![goal.clone()];
        for h in &c.hyps {
            if let Ok(f) = parse_formula(h) {
                fs.push(f);
            }
        }
        self.result_facts(&conj(fs), c)
    }

    fn result_facts(&self, f: &Formula, c: &PCtx) -> Vec<String> {
        let mut atoms = det_set();
        formula_atoms(f, &mut atoms);
        let mut keys: Vec<String> = Vec::new();
        for a in &atoms {
            for m in monomial_factors(a) {
                keys.push(m.to_string());
            }
        }
        keys.sort();
        let mut out = Vec::new();
        let mut seen = det_set();
        let mut str_lits = Vec::new();
        for a in &atoms {
            if string_atom_value(a).is_some() {
                str_lits.push(a.clone());
            }
        }
        str_lits.sort();
        for key in &keys {
            let Some((head, args)) = split_app(key) else {
                continue;
            };
            if !seen.insert(key.clone()) {
                continue;
            }
            let Some(d) = self.env.decl_by_name(head) else {
                out.extend(builtin_facts(head, key, &args));
                continue;
            };
            if d.kind != "fn" || d.result.is_none() {
                continue;
            }
            let mut params: Vec<Binding> = d
                .params
                .iter()
                .filter(|b| b.mult != Mult::Erased)
                .cloned()
                .collect();
            let mut result = d.result.as_deref().unwrap().clone();
            let mut extra = args.len() as isize - params.len() as isize;
            let mut curried = false;
            while extra > 0 {
                let Some((b, rest)) = pi_head(unwrap_computation(&result)) else {
                    break;
                };
                curried = true;
                if !b.implicit {
                    params.push(b);
                    extra -= 1;
                }
                result = rest;
            }
            if extra != 0 {
                continue;
            }
            let Some((sub, guard)) = self.call_premises(d, &params, &args, c) else {
                continue;
            };
            let mut preds: Vec<Pred> = if !curried {
                preds_of(d.result.as_deref().unwrap())
            } else {
                Vec::new()
            };
            if is_nat_type(&result) {
                preds.push(Pred {
                    var: "$v".to_string(),
                    formula: atom_f(lin_atom("$v"), CompOp::Ge, lin_const(0)),
                });
            } else if is_bool_type(&result) {
                preds.push(Pred {
                    var: "$v".to_string(),
                    formula: atom_f(lin_atom("$v"), CompOp::Ge, lin_const(0)),
                });
                preds.push(Pred {
                    var: "$v".to_string(),
                    formula: atom_f(lin_atom("$v"), CompOp::Le, lin_const(1)),
                });
            }
            let Ok(fs) = inst_preds(&preds, &lin_atom(key), &sub) else {
                continue;
            };
            let premise = if guard.is_empty() {
                None
            } else {
                Some(negate_formula(&conj(guard)))
            };
            for mut g in fs {
                if let Some(ref prem) = premise {
                    g = disj(vec![prem.clone(), g]);
                }
                if let Ok(t) = canon_text(&g)
                    && !out.contains(&t)
                {
                    out.push(t);
                }
            }
        }
        for i in 0..str_lits.len() {
            for j in (i + 1)..str_lits.len() {
                out.push(format!("{} ≠ {}", str_lits[i], str_lits[j]));
            }
        }
        out
    }

    fn call_premises(
        &self,
        d: &Decl,
        params: &[Binding],
        args: &[&str],
        c: &PCtx,
    ) -> Option<(DetHashMap<String, LinExpr>, Vec<Formula>)> {
        let mut sub = det_map();
        let mut guard = Vec::new();
        let allowed = c.allowed();
        for (b, a_text) in params.iter().zip(args) {
            let l = parse_lin_text(a_text).ok()?;
            if let Some(bt) = b.ty.as_deref() {
                let already_typed = single_atom(&l)
                    .and_then(|x| c.vars.get(x))
                    .is_some_and(|vt| {
                        (is_nat_type(bt) && is_nat_type(vt))
                            || crate::ast::alpha_equal(type_base(vt), type_base(bt))
                    });
                if !already_typed {
                    let ps = inst_preds(&preds_of(bt), &l, &sub).ok()?;
                    for p in ps {
                        if !trivial(&p)
                            && canon_text(&p).is_ok_and(|t| !allowed.contains(&t))
                        {
                            guard.push(p);
                        }
                    }
                }
            }
            sub.insert(b.name.clone(), l);
        }
        for ct in &d.contracts {
            if ct.kind == "requires"
                && let Some(ref f) = ct.formula
            {
                let sf = subst_formula(f, &sub).ok()?;
                if !trivial(&sf) && canon_text(&sf).is_ok_and(|t| !allowed.contains(&t)) {
                    guard.push(sf);
                }
            }
        }
        Some((sub, guard))
    }

    fn context_simplify(&self, f: &Formula, c: &PCtx) -> Formula {
        let mut ctx = c.hyps.clone();
        ctx.extend(self.result_facts(f, c));
        let mut memo = det_map();
        self.simplify_rec(f, &ctx, &det_map(), &mut memo)
    }

    fn simplify_rec(
        &self,
        f: &Formula,
        ctx: &[String],
        sub: &DetHashMap<String, LinExpr>,
        memo: &mut DetHashMap<String, i8>,
    ) -> Formula {
        match f.kind {
            LogicOp::Atom => {
                let cur = if sub.is_empty() {
                    f.clone()
                } else {
                    subst_formula(f, sub).unwrap_or_else(|_| f.clone())
                };
                if let Some(v) = formula_value(&cur) {
                    return if v {
                        Formula::true_f()
                    } else {
                        Formula::false_f()
                    };
                }
                let Ok(text) = canon_text(&cur) else {
                    return cur;
                };
                let mut key = text.clone();
                for h in ctx {
                    key.push('\0');
                    key.push_str(h);
                }
                let v = if let Some(&cached) = memo.get(&key) {
                    cached
                } else {
                    let neg = canon_text(&negate_formula(&cur)).ok();
                    let val = if ctx.iter().any(|h| h == &text)
                        || self.env.oracle.proves(&text, ctx)
                    {
                        1
                    } else if let Some(ref nt) = neg
                        && (ctx.iter().any(|h| h == nt) || self.env.oracle.proves(nt, ctx))
                    {
                        -1
                    } else {
                        0
                    };
                    memo.insert(key, val);
                    val
                };
                match v {
                    1 => Formula::true_f(),
                    -1 => Formula::false_f(),
                    _ => cur,
                }
            }
            LogicOp::Not if f.args.len() == 1 => {
                negate_formula(&self.simplify_rec(&f.args[0], ctx, sub, memo))
            }
            LogicOp::And | LogicOp::Or => {
                let is_and = f.kind == LogicOp::And;
                let mut out = Vec::with_capacity(f.args.len());
                let mut inner_ctx = ctx.to_vec();
                let mut inner_sub = sub.clone();
                for a in &f.args {
                    let g = self.simplify_rec(a, &inner_ctx, &inner_sub, memo);
                    if (is_and && g.kind == LogicOp::False)
                        || (!is_and && g.kind == LogicOp::True)
                    {
                        return g;
                    }
                    if (is_and && g.kind == LogicOp::True)
                        || (!is_and && g.kind == LogicOp::False)
                    {
                        continue;
                    }
                    let known = if is_and { g.clone() } else { negate_formula(&g) };
                    out.push(g);
                    let mut ks = Vec::new();
                    collect_conjuncts(&known, &mut ks);
                    for k in ks {
                        if k.kind != LogicOp::Atom {
                            continue;
                        }
                        if let Ok(t) = canon_text(&k) {
                            inner_ctx.push(t);
                        }
                        if let Some((from, to)) = orient_equation(&k) {
                            inner_sub.insert(from, to);
                        }
                    }
                }
                if is_and { conj(out) } else { disj(out) }
            }
            _ => f.clone(),
        }
    }

    /// Rewrites a builtin application `at` in `goal` by the builtin array/string/char theory axioms.
    fn theory_rewrite(&self, goal: &Formula, c: &PCtx, at: &str) -> Result<Formula, KernelError> {
        let mut atoms = det_set();
        formula_atoms(goal, &mut atoms);
        if !atoms.contains(at) {
            return Err(KernelError::msg(format!(
                "theory: application {at:?} does not occur in goal"
            )));
        }
        let alts = self.theory_cases(at).ok_or_else(|| {
            KernelError::msg(format!("theory: no builtin axiom applies to {at}"))
        })?;
        let f = split_atoms(goal, at, &alts)?;
        Ok(self.context_simplify(&f, c))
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
        let args = lin_args(&texts).ok()?;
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
        let args = lin_args(&texts).ok()?;
        let self_lin = lin_atom(key);
        let plain = |val: LinExpr| GVal { guard: None, val };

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
                    return Some(vec![plain(lin_atom(&string_atom(&format!("{sa}{sb}"))))]);
                }
                if la.as_deref() == Some("") {
                    return Some(vec![plain(b.clone())]);
                }
                if lb.as_deref() == Some("") {
                    return Some(vec![plain(a.clone())]);
                }
                if let Some(("string_concat", inner)) = self.builtin_of(a)
                    && inner.len() == 2
                {
                    let rhs = app_atom("string_concat", &[inner[1].clone(), b.clone()]);
                    return Some(vec![plain(app_atom(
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
                    return Some(vec![plain(app_atom(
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
                        return Some(vec![plain(lin_atom(&string_atom(&sub_str)))]);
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
                    return Some(vec![plain(lin_const(if la == lb { 1 } else { 0 }))]);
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
                Some(vec![plain(lin_atom(&string_atom(&s)))])
            }
            "char_code" if args.len() == 1 => Some(vec![plain(args[0].clone())]),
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
                return Some(vec![GVal {
                    guard: None,
                    val: lin_const(lit.as_bytes()[k.const_val as usize] as i64),
                }]);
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
                            guard: guard_and(
                                guard_and(ca.guard.clone(), cb.guard.clone()),
                                Some(g),
                            ),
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
                        .unwrap_or_else(|| {
                            vec![GVal {
                                guard: None,
                                val: elem_atom,
                            }]
                        });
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
        if defined.len() > MAX_EVAL_CASES {
            return None;
        }
        Some(with_residual(defined, self_lin))
    }

    fn str_len_cases(&self, s: &LinExpr, depth: usize) -> Vec<GVal> {
        let plain = |val: LinExpr| GVal { guard: None, val };
        if let Some(lit) = single_atom(s).and_then(string_atom_value) {
            return vec![plain(lin_const(lit.len() as i64))];
        }
        let self_lin = app_atom("string_len", std::slice::from_ref(s));
        if depth > MAX_THEORY_DEPTH {
            return vec![plain(self_lin)];
        }
        let Some((ih, ia)) = self.builtin_of(s) else {
            return vec![plain(self_lin)];
        };
        match (ih, ia.as_slice()) {
            ("string_concat", [a, b]) => {
                let mut out = Vec::new();
                for ca in self.str_len_cases(a, depth + 1) {
                    for cb in self.str_len_cases(b, depth + 1) {
                        let Some(v) = lin_plus(&ca.val, &cb.val, 1) else {
                            return vec![plain(self_lin)];
                        };
                        out.push(GVal {
                            guard: guard_and(ca.guard.clone(), cb.guard),
                            val: v,
                        });
                    }
                }
                if out.len() > MAX_EVAL_CASES {
                    return vec![plain(self_lin)];
                }
                out
            }
            ("string_slice" | "string_of_bytes", [src, i, j]) => {
                let Some(width) = lin_plus(j, i, -1) else {
                    return vec![plain(self_lin)];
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
            _ => vec![plain(self_lin)],
        }
    }

    fn len_cases(&self, a: &LinExpr, depth: usize) -> Vec<GVal> {
        let self_lin = app_atom("len", std::slice::from_ref(a));
        let plain = |val: LinExpr| GVal { guard: None, val };
        if depth > MAX_THEORY_DEPTH {
            return vec![plain(self_lin)];
        }
        let Some((ih, ia)) = self.builtin_of(a) else {
            return vec![plain(self_lin)];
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
            _ => vec![plain(self_lin)],
        }
    }

    // -----------------------------------------------------------------------
    // Structural Induction, Have, Intro
    // -----------------------------------------------------------------------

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
        // Partition hypotheses into those mentioning `var` or any generalized variable (`about`)
        // vs independent hypotheses (`rest`), matching Go `internal/core/proofcheck.go:2081`.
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

        // Nat induction: base case 0 and step case n + 1 with IH at n.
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
                ("0".to_string(), base_goal, base_ctx),
                ("succ".to_string(), step_goal, step_ctx),
            ]);
        }
        // Inductive data family induction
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
                            fty = subst_term(&fty, &tb.name, arg);
                        }
                    }
                    case_vars.insert(fname.clone(), fty.clone());
                    field_facts.extend(var_facts(&fname, &fty));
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
            "cannot do structural induction on {var} of type {ty}"
        )))
    }

    fn have_fact(&self, law: &str, inst: &str, c: &PCtx) -> Result<Formula, KernelError> {
        let sig = if let Some(ih) = c.laws.get(law) {
            ih.clone()
        } else if let Some(d) = self.env.decl_by_name(law) {
            let goal = theorem_goal(d).ok_or_else(|| {
                KernelError::msg(format!("have: {law} is not a proposition"))
            })?;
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
        } else if let Some(bsig) = builtin_law_sig(law) {
            bsig
        } else {
            return Err(KernelError::msg(format!("have: unknown law {law}")));
        };
        let args = if let Some((_, texts)) = split_app(inst.trim()) {
            lin_args(&texts)?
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
        let mut unmet = Vec::new();
        for req in &sig.requires {
            let inst_req = subst_formula(req, &sub)?;
            let mut parts = Vec::new();
            collect_conjuncts(&inst_req, &mut parts);
            for part in parts {
                if trivial(&part) {
                    continue;
                }
                let text = canon_text(&part)?;
                if !allowed.contains(&text) && !self.env.oracle.proves(&text, &c.hyps) {
                    unmet.push(part);
                }
            }
        }
        let stmt = subst_formula(&sig.goal, &sub)?;
        if unmet.is_empty() {
            Ok(stmt)
        } else {
            Ok(disj(vec![negate_formula(&conj(unmet)), stmt]))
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
            let f = parse_formula(h)?;
            collect_atom_heads(&f, &mut used);
        }
        if c.vars.contains_key(x)
            || used.contains(x)
            || self.env.decl_by_name(x).is_some()
            || crate::ast::builtin_type(x).is_some()
        {
            return Err(KernelError::msg(format!(
                "intro's variable {x} is not fresh"
            )));
        }
        let v = lin_atom(x);
        let mut sub = det_map();
        sub.insert(goal.var.clone(), v.clone());
        let body = subst_formula(&goal.args[0], &sub)?;
        let mut vars = c.vars.clone();
        vars.insert(x.to_string(), int_type());
        let mut bounds = Vec::new();
        if let Some(lo) = &goal.left {
            bounds.push(atom_f(lo.clone(), CompOp::Le, v.clone()));
        }
        if let Some(hi) = &goal.right {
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

    // -----------------------------------------------------------------------
    // Lawful Classes, Instance Laws & Data-Law Sides
    // -----------------------------------------------------------------------

    pub fn check_class_data(&self, d: &Decl) -> Result<(), KernelError> {
        let Some(info) = self.env.data.get(&d.name) else {
            return Ok(());
        };
        if !info.class {
            return Ok(());
        }
        for law_name in &info.laws {
            let Some(ld) = self.env.decl_by_name(law_name) else {
                return Err(KernelError::type_err(
                    d.span,
                    format!("class {} declares missing law {law_name}", d.name),
                ));
            };
            if ld.kind != "theorem" && ld.kind != "lemma" {
                return Err(KernelError::type_err(
                    d.span,
                    format!("class {} law {law_name} is not a theorem", d.name),
                ));
            }
        }
        Ok(())
    }

    fn check_class_law(&self, d: &Decl) -> Result<(), KernelError> {
        if theorem_goal(d).is_none() {
            return Err(KernelError::type_err(
                d.span,
                format!("class law {} must state a proposition", d.name),
            ));
        }
        Ok(())
    }

    pub fn check_instance_laws(&self, d: &Decl) -> Result<(), KernelError> {
        let Some(res) = d.result.as_deref() else {
            return Ok(());
        };
        let rt = type_base(res);
        if rt.kind != TermKind::Con {
            return Ok(());
        }
        let Some(info) = self.env.data.get(&rt.name) else {
            return Ok(());
        };
        if !info.class || info.laws.is_empty() {
            return Ok(());
        }
        for law_name in &info.laws {
            let short = law_name
                .strip_prefix(&format!("{}.", info.name))
                .unwrap_or(law_name);
            let expected = format!("{}.{short}", d.name);
            let Some(proof_decl) = self.env.decl_by_name(&expected) else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "instance {} of lawful class {} is missing proof of law {short} ({expected})",
                        d.name, info.name
                    ),
                ));
            };
            if proof_decl.proof.is_none() {
                return Err(KernelError::type_err(
                    proof_decl.span,
                    format!("instance law {expected} has no proof"),
                ));
            }
        }
        Ok(())
    }

    fn check_law_sides(&self, d: &Decl, goal: &Formula) -> Result<(), KernelError> {
        let (Some(lhs), Some(rhs)) = (d.law_lhs.as_deref(), d.law_rhs.as_deref()) else {
            return Err(KernelError::msg(format!(
                "law {}: missing side",
                d.name
            )));
        };
        let mut params = det_set();
        let mut bind = det_map();
        for b in &d.params {
            params.insert(b.name.clone());
            bind.insert(b.name.clone(), lin_atom(&b.name));
        }
        if lhs.kind != TermKind::App
            || lhs.args.is_empty()
            || lhs.args[0].kind != TermKind::Var
            || params.contains(&lhs.args[0].name)
        {
            return Err(KernelError::msg(format!(
                "law {}: the left side is not a call of a function",
                d.name
            )));
        }
        let known = det_map();
        let l_alts = self.eval_definition(lhs, &bind, &known)?;
        let r_alts = self.eval_definition(rhs, &bind, &known)?;
        if l_alts.len() != 1
            || r_alts.len() != 1
            || l_alts[0].guard.is_some()
            || r_alts[0].guard.is_some()
        {
            return Err(KernelError::msg(format!(
                "law {}: a side is not a term of the statement",
                d.name
            )));
        }
        let got = canon_text(&atom_f(
            l_alts[0].val.clone(),
            CompOp::Eq,
            r_alts[0].val.clone(),
        ))?;
        let want = canon_text(goal)?;
        if got != want {
            return Err(KernelError::msg(format!(
                "law {}: its sides {got} are not its statement {want}",
                d.name
            )));
        }
        Ok(())
    }
}

/// Rejects direct construction of a lawful class dictionary outside an `instance` declaration.
pub fn check_class_construction(env: &KEnv<'_>, d: &Decl) -> Result<(), KernelError> {
    if d.has_modifier("instance") || d.body.is_none() {
        return Ok(());
    }
    let mut err: Option<KernelError> = None;
    crate::ast::visit_terms(d.body.as_deref().unwrap(), &mut |t| {
        if err.is_some() {
            return false;
        }
        let cname = if t.kind == TermKind::Var {
            Some(t.name.as_str())
        } else if t.kind == TermKind::App && !t.args.is_empty() && t.args[0].kind == TermKind::Var {
            Some(t.args[0].name.as_str())
        } else {
            None
        };
        if let Some(c) = cname
            && let Some(info) = env.ctor_data(c)
            && info.class
            && !info.laws.is_empty()
        {
            err = Some(KernelError::type_err(
                t.span,
                format!(
                    "cannot construct lawful class {} directly outside an instance declaration",
                    info.name
                ),
            ));
            return false;
        }
        true
    });
    if let Some(e) = err { Err(e) } else { Ok(()) }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub fn check_certificate_in(
    c: Option<&Certificate>,
    goal: &str,
    allowed: &DetHashSet<String>,
) -> Result<(), KernelError> {
    let c = c.ok_or_else(|| KernelError::cert("smt proof has no certificate"))?;
    let hyps = certificate_hyps(&c.proof)?;
    for h in &hyps {
        if !allowed.contains(h) {
            return Err(KernelError::cert(format!(
                "certificate assumes {h:?}, which is not a hypothesis in context"
            )));
        }
    }
    verify_certificate(c, goal, &hyps)
}

#[derive(Debug, Clone, Copy)]
struct Rel {
    dir: i8, // 0 eq, 1 increasing (≤ <), -1 decreasing (≥ >)
    strict: bool,
}

fn rel_of(c: CompOp) -> Option<Rel> {
    match c {
        CompOp::Eq => Some(Rel {
            dir: 0,
            strict: false,
        }),
        CompOp::Le => Some(Rel {
            dir: 1,
            strict: false,
        }),
        CompOp::Lt => Some(Rel {
            dir: 1,
            strict: true,
        }),
        CompOp::Ge => Some(Rel {
            dir: -1,
            strict: false,
        }),
        CompOp::Gt => Some(Rel {
            dir: -1,
            strict: true,
        }),
        CompOp::Ne => None,
    }
}

fn compose_rel(a: Rel, b: Rel) -> Option<Rel> {
    if a.dir == 0 {
        Some(b)
    } else if b.dir == 0 {
        Some(a)
    } else if a.dir == b.dir {
        Some(Rel {
            dir: a.dir,
            strict: a.strict || b.strict,
        })
    } else {
        None
    }
}

fn entails_rel(r: Rel, c: CompOp) -> bool {
    match c {
        CompOp::Eq => r.dir == 0,
        CompOp::Ne => r.dir != 0 && r.strict,
        CompOp::Le => r.dir >= 0,
        CompOp::Lt => r.dir == 1 && r.strict,
        CompOp::Ge => r.dir <= 0,
        CompOp::Gt => r.dir == -1 && r.strict,
    }
}

fn same_value(a: &LinExpr, b: &LinExpr) -> bool {
    lin_sub(a, b).is_ok_and(|d| is_const_lin(&d) && d.const_val == 0)
}

fn claim(p: &Proof) -> Result<Formula, KernelError> {
    if p.goal.trim().is_empty() {
        return Err(KernelError::msg("subproof does not record its goal"));
    }
    canon_formula(&parse_formula(&p.goal)?)
}

fn constant_multiple(d: &LinExpr, e: &LinExpr) -> bool {
    if is_const_lin(e) {
        return is_const_lin(d) && d.const_val == 0;
    }
    let mut k: Option<i64> = None;
    for (x, &ex) in &e.coeff {
        if ex == 0 {
            continue;
        }
        let dx = d.coeff.get(x).copied().unwrap_or(0);
        if dx % ex != 0 {
            return false;
        }
        let q = dx / ex;
        if let Some(prev) = k
            && prev != q
        {
            return false;
        }
        k = Some(q);
    }
    for (x, &dx) in &d.coeff {
        if dx != 0 && e.coeff.get(x).copied().unwrap_or(0) == 0 {
            return false;
        }
    }
    let k = k.unwrap_or(0);
    e.const_val.checked_mul(k) == Some(d.const_val)
}

fn prim_to_comp(op: &str) -> Option<CompOp> {
    match op {
        "=" | "==" | "≡" => Some(CompOp::Eq),
        "≠" | "!=" => Some(CompOp::Ne),
        "<" => Some(CompOp::Lt),
        "≤" | "<=" => Some(CompOp::Le),
        ">" => Some(CompOp::Gt),
        "≥" | ">=" => Some(CompOp::Ge),
        _ => None,
    }
}

fn collect_atom_heads(f: &Formula, out: &mut DetHashSet<String>) {
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    for a in atoms {
        for fac in monomial_factors(&a) {
            if let Some((h, _)) = split_app(fac) {
                out.insert(h.to_string());
            } else {
                out.insert(fac.to_string());
            }
        }
    }
}

fn match_atom_pattern(
    pat: &str,
    target: &str,
    params: &DetHashSet<String>,
    sub: &mut DetHashMap<String, LinExpr>,
) -> bool {
    if params.contains(pat) {
        let Ok(val) = parse_lin_text(target) else {
            return false;
        };
        if let Some(prev) = sub.get(pat) {
            return same_value(prev, &val);
        }
        sub.insert(pat.to_string(), val);
        return true;
    }
    let (Some((ph, pargs)), Some((th, targs))) = (split_app(pat), split_app(target)) else {
        return pat == target;
    };
    if ph != th || pargs.len() != targs.len() {
        return false;
    }
    pargs
        .iter()
        .zip(targs)
        .all(|(p, t)| match_atom_pattern(p, t, params, sub))
}

fn projection_of<'a>(env: &'a KEnv<'a>, name: &str) -> Option<(&'a DataInfo, &'a CtorInfo, usize)> {
    let (struct_name, field_name) = name.rsplit_once('.')?;
    if struct_name.is_empty() {
        return None;
    }
    let info = env.data.get(struct_name)?;
    if !info.structure || info.ctors.len() != 1 {
        return None;
    }
    let ci = env.ctor_info.get(&info.ctors[0])?;
    let idx = ci.fields.iter().position(|f| f.name == field_name)?;
    Some((info, ci, idx))
}

fn bind_runtime(params: &[Binding], args: &[LinExpr]) -> Option<DetHashMap<String, LinExpr>> {
    let mut bind = det_map();
    let mut n = 0usize;
    for b in params {
        if b.mult == Mult::Erased {
            continue;
        }
        if n == args.len() {
            return None;
        }
        bind.insert(b.name.clone(), args[n].clone());
        n += 1;
    }
    if n == args.len() { Some(bind) } else { None }
}

fn builtin_facts(head: &str, key: &str, args: &[&str]) -> Vec<String> {
    let at = lin_atom(key);
    let mut fs: Vec<Formula> = Vec::new();
    match (head, args.len()) {
        ("len" | "string_len", 1) => {
            fs.push(atom_f(at, CompOp::Ge, lin_const(0)));
        }
        ("string_byte", 2) => {
            fs.push(atom_f(at.clone(), CompOp::Ge, lin_const(0)));
            fs.push(atom_f(at, CompOp::Le, lin_const(255)));
        }
        ("string_eq", 2) => {
            fs.push(atom_f(at.clone(), CompOp::Ge, lin_const(0)));
            fs.push(atom_f(at, CompOp::Le, lin_const(1)));
        }
        (h, 1) if h == FLOAT_ORD => {
            fs.push(atom_f(lin_const(-FLOAT_ORD_INF), CompOp::Le, at.clone()));
            fs.push(atom_f(at, CompOp::Le, lin_const(FLOAT_ORD_NAN)));
        }
        ("$mod", 2) => {
            if let (Ok(a), Ok(b)) = (parse_lin_text(args[0]), parse_lin_text(args[1]))
                && let Ok(rf) = rem_facts(&a, &b, &at)
            {
                fs.extend(rf);
            }
        }
        ("$div", 2) => {
            if let (Ok(a), Ok(b)) = (parse_lin_text(args[0]), parse_lin_text(args[1]))
                && let Ok(bq) = mul_lin(&b, &at)
                && let Ok(r) = lin_sub(&a, &bq)
                && let Ok(rf) = rem_facts(&a, &b, &r)
            {
                fs.extend(rf);
            }
        }
        _ => {}
    }
    fs.iter().filter_map(|f| canon_text(f).ok()).collect()
}

fn collect_conjuncts(f: &Formula, out: &mut Vec<Formula>) {
    if f.kind != LogicOp::And {
        out.push(f.clone());
        return;
    }
    for a in &f.args {
        collect_conjuncts(a, out);
    }
}

/// Orients a context equality `a = b` (with an application atom on one side) as a rewrite
/// from the larger application atom to the smaller equivalent expression.
fn orient_equation(f: &Formula) -> Option<(String, LinExpr)> {
    if f.kind != LogicOp::Atom || f.comp != CompOp::Eq {
        return None;
    }
    let lhs = f.left.as_ref()?;
    let rhs = f.right.as_ref()?;
    let l = single_atom(lhs);
    let r = single_atom(rhs);
    let is_app = |k: &str| split_app(k).is_some();
    let mentions_in = |key: &str, other: &LinExpr| -> bool {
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
        (Some(lk), None) if is_app(lk) && !mentions_in(lk, rhs) => {
            Some((lk.to_string(), rhs.clone()))
        }
        (None, Some(rk)) if is_app(rk) && !mentions_in(rk, lhs) => {
            Some((rk.to_string(), lhs.clone()))
        }
        _ => None,
    }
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
            &[("s", con("String")), ("t", con("String"))],
            "",
            "(string_eq(s,t) = 1 ∨ string_len(s) ≠ string_len(t) ∨ (∃ %0 ∈ [0, -1 + string_len(s)], string_byte(s,%0) ≠ string_byte(t,%0)))",
        ),
        "string_concat_assoc" => (
            &[
                ("s", con("String")),
                ("t", con("String")),
                ("u", con("String")),
            ],
            "",
            "string_concat(string_concat(s,t),u) = string_concat(s,string_concat(t,u))",
        ),
        "string_concat_bytes" => (
            &[("s", con("String")), ("t", con("String"))],
            "",
            "(string_len(string_concat(s,t)) = string_len(s) + string_len(t) ∧ (∀ %0 ∈ [0, -1 + string_len(s)], string_byte(string_concat(s,t),%0) = string_byte(s,%0)) ∧ (∀ %0 ∈ [0, -1 + string_len(t)], string_byte(string_concat(s,t),%0 + string_len(s)) = string_byte(t,%0)))",
        ),
        "string_slice_bytes" => (
            &[("s", con("String")), ("i", int_type()), ("j", int_type())],
            "(0 ≤ i ∧ i ≤ j ∧ j ≤ string_len(s))",
            "(string_len(string_slice(s,i,j)) = j - i ∧ (∀ %0 ∈ [0, -1 + j - i], string_byte(string_slice(s,i,j),%0) = string_byte(s,i + %0)))",
        ),
        "string_of_bytes_bytes" => (
            &[
                ("a", array_of(int_type())),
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

enum PatMatch {
    Yes(DetHashMap<String, LinExpr>),
    Cond(Box<Formula>, DetHashMap<String, LinExpr>),
    No,
}

fn match_pattern_lin(
    pat: &Pattern,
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
            let rt_args: Vec<&Pattern> = pat.args.iter().skip(pat.implicit).collect();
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
                Some(true) => {
                    return vec![GVal {
                        guard: None,
                        val: gv.val,
                    }];
                }
                Some(false) => continue,
                None => guards.push(g.clone()),
            }
        } else {
            return vec![gv];
        }
        kept.push(gv);
    }
    if kept.is_empty() {
        return vec![GVal {
            guard: None,
            val: self_lin.clone(),
        }];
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

fn mentions_atom(f: &Formula, key: &str) -> bool {
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    atoms.contains(key)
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

/// Verifies that a term-proof `theorem` / `lemma` body does not recurse
/// (directly or mutually, including through helper `fn`s) and does not depend
/// on any `partial` or `div` declaration.
pub(crate) fn check_term_proof_totality(env: &KEnv<'_>, d: &Decl) -> Result<(), KernelError> {
    let Some(body) = d.body.as_deref() else {
        return Ok(());
    };
    let my_order = env.decl_order.get(&d.name).copied();
    let collect_free_refs = |decl: &Decl, term: &Term| -> DetHashSet<String> {
        fn walk(t: &Term, bound: &DetHashSet<String>, out: &mut DetHashSet<String>) {
            match t.kind {
                TermKind::Var => {
                    if !bound.contains(&t.name) {
                        out.insert(t.name.clone());
                    }
                }
                TermKind::Let if !t.binds.is_empty() && t.args.len() >= 2 => {
                    walk(&t.args[0], bound, out);
                    let mut inner = bound.clone();
                    inner.insert(t.binds[0].name.clone());
                    walk(&t.args[1], &inner, out);
                }
                _ => {
                    let inner = if t.binds.is_empty() {
                        bound.clone()
                    } else {
                        let mut b = bound.clone();
                        for bind in &t.binds {
                            b.insert(bind.name.clone());
                        }
                        b
                    };
                    for a in &t.args {
                        walk(a, &inner, out);
                    }
                    for cs in &t.cases {
                        if let Some(cb) = cs.body.as_deref() {
                            let mut cbound = inner.clone();
                            if let Some(ref p) = cs.pattern {
                                crate::ast::pattern_names(p, &mut cbound);
                            }
                            walk(cb, &cbound, out);
                        }
                    }
                }
            }
        }
        let mut bound = det_set();
        for p in &decl.params {
            bound.insert(p.name.clone());
        }
        let mut refs = det_set();
        walk(term, &bound, &mut refs);
        refs
    };

    let mut visited = det_set();
    let mut stack: Vec<String> = collect_free_refs(d, body).into_iter().collect();
    while let Some(name) = stack.pop() {
        if name == d.name {
            return Err(KernelError::msg(format!(
                "{} {} cannot be recursive (self-reference or mutual recursion in term proof)",
                d.kind, d.name
            )));
        }
        if !visited.insert(name.clone()) {
            continue;
        }
        let Some(target) = env.decl_by_name(&name) else {
            continue;
        };
        if target.is_partial() || target.effect.contains("div") {
            return Err(KernelError::msg(format!(
                "{} {} cannot depend on partial or divergent declaration {}",
                d.kind, d.name, target.name
            )));
        }
        if (target.kind == "theorem" || target.kind == "lemma")
            && let (Some(mine), Some(theirs)) = (my_order, env.decl_order.get(&target.name).copied())
            && theirs >= mine
        {
            return Err(KernelError::msg(format!(
                "{} {} cannot depend on later or mutual {} {}",
                d.kind, d.name, target.kind, target.name
            )));
        }
        if let Some(tbody) = target.body.as_deref() {
            for r in collect_free_refs(target, tbody) {
                stack.push(r);
            }
        }
    }
    Ok(())
}
