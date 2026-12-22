//! All 10 CORE mid-end optimization passes (`MIDEND_PASSES`) with parallel per-function
//! rewrites via `rayon`, `MidendReport` (all 14 counters), and `run_midend_pass` with
//! `recertify` + `hi_kernel::check_module` re-admission.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_kernel::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, ATOMIC_EXCLUSIVE, Binding, CELL_REUSE,
    CompOp, DIV_UNCHECKED, Decl, Formula, KernelError, LinExpr, LogicOp, MOD_UNCHECKED,
    ModuleData, PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Term, TermKind,
    alpha_equal, array_call, array_elem, bool_type, builtin_type, free_names, int_lit, int_type,
    is_int_type, is_nat_type, mentions, pattern_names, subst_term, type_base, unit_type,
    unwrap_computation, var_term,
};
use hi_kernel::data_term::{CtorInfo, is_authority_prim};
use hi_kernel::formula::{
    add_lin_checked, app_atom, atom_f, canon_text, conj, disj, formula_atoms, lin_atom, lin_const,
    monomial_factors, mul_lin, negate_formula, parse_formula, parse_num, range_facts, split_app,
    subst_formula,
};
use hi_kernel::qtt::{UniqueFn, UniqueTable, compute_uniqueness, exposed_functions};
use hi_kernel::{KEnv, ReplayOnlyHooks, check_module};
use rayon::prelude::*;

use crate::certify::recertify;
use crate::prover::proves;

/// All 10 CORE mid-end passes in exact specification order.
pub const MIDEND_PASSES: &[&str] = &[
    "proof-rewrite",
    "bce",
    "contract-specialize",
    "pre-minversion",
    "smt-peephole",
    "effect-fuse",
    "atom-linearize",
    "inplace-update",
    "lifetime-place",
    "cap-strip",
];

const SPEC_CLONE_SUFFIX: &str = "$spec";
const MAX_LAW_REWRITES: usize = 8;

/// Counts all 14 categories of CORE mid-end rewrites.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MidendReport {
    pub bounds_checks_eliminated: usize,
    pub in_place_updates: usize,
    pub cells_reused: usize,
    pub values_reused: usize,
    pub casts_erased: usize,
    pub branches_decided: usize,
    pub specialized: usize,
    pub versioned: usize,
    pub arrays_released: usize,
    pub caps_stripped: usize,
    pub arith_checks_eliminated: usize,
    pub state_ops_fused: usize,
    pub fences_elided: usize,
    pub laws_applied: usize,
}

impl MidendReport {
    pub fn merge(&mut self, other: Self) {
        self.bounds_checks_eliminated += other.bounds_checks_eliminated;
        self.in_place_updates += other.in_place_updates;
        self.cells_reused += other.cells_reused;
        self.values_reused += other.values_reused;
        self.casts_erased += other.casts_erased;
        self.branches_decided += other.branches_decided;
        self.specialized += other.specialized;
        self.versioned += other.versioned;
        self.arrays_released += other.arrays_released;
        self.caps_stripped += other.caps_stripped;
        self.arith_checks_eliminated += other.arith_checks_eliminated;
        self.state_ops_fused += other.state_ops_fused;
        self.fences_elided += other.fences_elided;
        self.laws_applied += other.laws_applied;
    }

    pub fn total(&self) -> usize {
        self.bounds_checks_eliminated
            + self.in_place_updates
            + self.cells_reused
            + self.values_reused
            + self.casts_erased
            + self.branches_decided
            + self.specialized
            + self.versioned
            + self.arrays_released
            + self.caps_stripped
            + self.arith_checks_eliminated
            + self.state_ops_fused
            + self.fences_elided
            + self.laws_applied
    }

    pub fn pass_rewrites(&self, name: &str) -> usize {
        match name {
            "proof-rewrite" => self.laws_applied + self.values_reused + self.casts_erased,
            "bce" => self.bounds_checks_eliminated,
            "contract-specialize" => self.specialized,
            "pre-minversion" => self.versioned,
            "smt-peephole" => self.branches_decided + self.arith_checks_eliminated,
            "effect-fuse" => self.state_ops_fused,
            "atom-linearize" => self.fences_elided,
            "inplace-update" => self.in_place_updates + self.cells_reused,
            "lifetime-place" => self.arrays_released,
            "cap-strip" => self.caps_stripped,
            _ => 0,
        }
    }
}

pub fn is_midend_pass(name: &str) -> bool {
    MIDEND_PASSES.contains(&name)
}

/// Runs all 10 CORE mid-end passes in document order.
pub fn midend(mut md: ModuleData) -> Result<(ModuleData, MidendReport), KernelError> {
    let mut total = MidendReport::default();
    for &pass in MIDEND_PASSES {
        let (next, rep) = apply_midend_pass_raw(pass, md);
        md = next;
        total.merge(rep);
    }
    Ok((md, total))
}

/// Runs one named CORE mid-end pass, recertifies any newly arising verification
/// conditions, and re-admits the module through `hi_kernel::check_module`.
pub fn run_midend_pass(
    name: &str,
    md: ModuleData,
) -> Result<(ModuleData, MidendReport), KernelError> {
    if !is_midend_pass(name) {
        return Err(KernelError::msg(format!("unknown mid-end pass {name:?}")));
    }
    let (rewritten, rep) = apply_midend_pass_raw(name, md);
    let recertified = recertify(rewritten)?;
    check_module(&recertified)?;
    Ok((recertified, rep))
}

/// Runs a single mid-end pass without recertification (used by `midend` and `run_midend_pass`).
pub fn apply_midend_pass_raw(name: &str, mut md: ModuleData) -> (ModuleData, MidendReport) {
    let mut rep = MidendReport::default();
    match name {
        "effect-fuse" => {
            rep.state_ops_fused += fuse_state_effects(&mut md);
            return (md, rep);
        }
        "cap-strip" => {
            // Strip only unused capability parameters (iterating to a fixpoint so
            // forwarding-only capabilities become unused in turn), keeping the
            // module 100% kernel-readmittable until codegen `erase_capabilities`.
            loop {
                let n = strip_unused_capabilities(&mut md);
                if n == 0 {
                    break;
                }
                rep.caps_stripped += n;
            }
            return (md, rep);
        }
        "contract-specialize" => {
            let out = specialize_contracts(md, &mut rep);
            return (out, rep);
        }
        _ => {}
    }

    if name == "proof-rewrite" {
        rewrite_with_laws(&mut md, &mut rep);
    }

    if name == "inplace-update" {
        split_shared_calls(&mut md);
    }

    let need_uniq = matches!(name, "inplace-update" | "lifetime-place" | "atom-linearize");
    let (uniq, ctor_info, ctor_names): (
        Option<UniqueTable>,
        DetHashMap<String, CtorInfo>,
        DetHashSet<String>,
    ) = if need_uniq {
        let env = KEnv::build(&md, det_map(), &ReplayOnlyHooks);
        let ut = compute_uniqueness(&md, &env);
        let ci = env.ctor_info.clone();
        let cn: DetHashSet<String> = env.ctors.keys().cloned().collect();
        (Some(ut), ci, cn)
    } else {
        (None, det_map(), det_set())
    };

    let fns: DetHashMap<String, Decl> = md
        .decls
        .iter()
        .filter(|d| d.kind == "fn" && d.body.is_some())
        .map(|d| (d.name.clone(), d.clone()))
        .collect();

    let clones: DetHashMap<String, Decl> = if name == "pre-minversion" {
        fns.iter()
            .filter_map(|(k, d)| {
                k.strip_suffix(SPEC_CLONE_SUFFIX)
                    .filter(|base| fns.contains_key(*base))
                    .map(|base| (base.to_string(), d.clone()))
            })
            .collect()
    } else {
        det_map()
    };

    // Parallelize per-function rewrites via rayon, merging reports deterministically.
    let results: Vec<(Option<Term>, MidendReport)> = md
        .decls
        .par_iter()
        .map(|d| {
            if d.kind != "fn" || d.body.is_none() {
                return (None, MidendReport::default());
            }
            let mut local_rep = MidendReport::default();
            let mut opt = Optimizer {
                enabled: name,
                self_name: &d.name,
                fns: &fns,
                clones: &clones,
                uniq: uniq.as_ref(),
                ctor_info: &ctor_info,
                ctor_names: &ctor_names,
                rep: &mut local_rep,
            };
            let new_body = opt.rewrite_decl_body(d, &[]);
            (Some(new_body), local_rep)
        })
        .collect();

    for (d, (new_body, local_rep)) in md.decls.iter_mut().zip(results) {
        if let Some(b) = new_body {
            d.body = Some(Box::new(b));
        }
        rep.merge(local_rep);
    }

    (md, rep)
}

/// Removes all capability parameters, call arguments, and authority primitives (codegen helper).
pub fn erase_capabilities(mut md: ModuleData) -> ModuleData {
    strip_all_capabilities(&mut md);
    md
}

// ---------------------------------------------------------------------------
// Term-Level @[law] Pattern-Matching Rewriting (`proof-rewrite`)
// ---------------------------------------------------------------------------

struct TermLaw {
    lhs: Term,
    rhs: Term,
    params: DetHashSet<String>,
}

fn rewrite_with_laws(md: &mut ModuleData, rep: &mut MidendReport) {
    let laws: Vec<TermLaw> = md
        .decls
        .iter()
        .filter(|d| d.has_attr("law") && d.law_lhs.is_some() && d.law_rhs.is_some())
        .map(|d| TermLaw {
            lhs: d.law_lhs.as_deref().unwrap().clone(),
            rhs: d.law_rhs.as_deref().unwrap().clone(),
            params: d.params.iter().map(|b| b.name.clone()).collect(),
        })
        .collect();
    if laws.is_empty() {
        return;
    }

    for d in &mut md.decls {
        if d.kind != "fn" {
            continue;
        }
        if let Some(body) = d.body.as_deref() {
            let mut count = 0usize;
            let next = apply_laws(body, &laws, &mut count);
            if count > 0 {
                d.body = Some(Box::new(next));
                rep.laws_applied += count;
            }
        }
    }
}

fn apply_laws(t: &Term, laws: &[TermLaw], count: &mut usize) -> Term {
    let mut cur = t.clone();
    cur.args = t.args.iter().map(|a| apply_laws(a, laws, count)).collect();
    for cs in &mut cur.cases {
        if let Some(b) = cs.body.as_deref() {
            cs.body = Some(Box::new(apply_laws(b, laws, count)));
        }
    }

    let mut seen: DetHashSet<String> = det_set();
    seen.insert(cur.to_string());
    for _ in 0..MAX_LAW_REWRITES {
        let mut applied = false;
        for law in laws {
            let mut sub: DetHashMap<String, Term> = det_map();
            if match_law(&law.lhs, &cur, &law.params, &mut sub) {
                let next = instantiate_law(&law.rhs, &sub, cur.span);
                let key = next.to_string();
                if !seen.insert(key) {
                    continue;
                }
                cur = next;
                *count += 1;
                applied = true;
                break;
            }
        }
        if !applied {
            break;
        }
    }
    cur
}

fn match_law(
    pat: &Term,
    term: &Term,
    params: &DetHashSet<String>,
    sub: &mut DetHashMap<String, Term>,
) -> bool {
    if pat.kind == TermKind::Var && params.contains(&pat.name) {
        if let Some(existing) = sub.get(&pat.name) {
            return alpha_equal(existing, term);
        }
        sub.insert(pat.name.clone(), term.clone());
        return true;
    }
    if pat.kind != TermKind::App {
        return alpha_equal(pat, term);
    }
    if term.kind != TermKind::App || pat.args.len() != term.args.len() {
        return false;
    }
    for (pa, ta) in pat.args.iter().zip(&term.args) {
        if !match_law(pa, ta, params, sub) {
            return false;
        }
    }
    true
}

fn instantiate_law(t: &Term, sub: &DetHashMap<String, Term>, span: Span) -> Term {
    if t.kind == TermKind::Var
        && let Some(bound) = sub.get(&t.name)
    {
        return bound.clone();
    }
    let ty = t
        .ty
        .as_deref()
        .map(|inner| Box::new(subst_at_once(inner, sub)));
    if t.kind != TermKind::App {
        let mut out = t.clone();
        out.ty = ty;
        return out;
    }
    let mut out = t.clone();
    out.span = span;
    out.ty = ty;
    out.args = t
        .args
        .iter()
        .map(|a| instantiate_law(a, sub, span))
        .collect();
    out
}

fn subst_at_once(t: &Term, sub: &DetHashMap<String, Term>) -> Term {
    if sub.is_empty() {
        return t.clone();
    }
    let mut free = det_set();
    free_names(t, &mut free);
    let mut names: Vec<&String> = sub.keys().filter(|k| free.contains(*k)).collect();
    if names.is_empty() {
        return t.clone();
    }
    names.sort();
    let mut cur = t.clone();
    let mut temps: Vec<(String, &Term)> = Vec::with_capacity(names.len());
    for (i, n) in names.into_iter().enumerate() {
        let tmp = format!("\0law{i}");
        cur = subst_term(&cur, n, &var_term(&tmp));
        temps.push((tmp, &sub[n]));
    }
    for (tmp, val) in temps {
        cur = subst_term(&cur, &tmp, val);
    }
    cur
}

// ---------------------------------------------------------------------------
// Dynamic Use Counting (`count_uses`, for `lifetime-place`)
// ---------------------------------------------------------------------------

/// Computes the maximum dynamic occurrences along any control-flow path of
/// each free variable of `t`, respecting shadowing in `Let`, `Lam`, and `Match`.
fn count_uses(t: &Term, uses: &mut DetHashMap<String, usize>) {
    match t.kind {
        TermKind::Var => {
            *uses.entry(t.name.clone()).or_insert(0) += 1;
            return;
        }
        TermKind::If if t.args.len() == 3 => {
            count_uses(&t.args[0], uses);
            let mut then_u = det_map();
            let mut else_u = det_map();
            count_uses(&t.args[1], &mut then_u);
            count_uses(&t.args[2], &mut else_u);
            merge_max_uses(uses, &[then_u, else_u]);
            return;
        }
        TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
            count_uses(&t.args[0], uses);
            let mut body_u = det_map();
            count_uses(&t.args[1], &mut body_u);
            body_u.remove(&t.binds[0].name);
            for (k, n) in body_u {
                *uses.entry(k).or_insert(0) += n;
            }
            return;
        }
        TermKind::Lam => {
            let mut body_u = det_map();
            for a in &t.args {
                count_uses(a, &mut body_u);
            }
            for b in &t.binds {
                body_u.remove(&b.name);
            }
            // A closure may run multiple times, so a captured variable is
            // never a single-use last read.
            for (k, n) in body_u {
                *uses.entry(k).or_insert(0) += n + 1;
            }
            return;
        }
        TermKind::Match => {
            if let Some(scrut) = t.args.first() {
                count_uses(scrut, uses);
            }
            if !t.cases.is_empty() {
                let mut branches = Vec::with_capacity(t.cases.len());
                for cs in &t.cases {
                    let mut bu = det_map();
                    if let Some(body) = cs.body.as_deref() {
                        count_uses(body, &mut bu);
                    }
                    if let Some(ref pat) = cs.pattern {
                        let mut pnames = det_set();
                        pattern_names(pat, &mut pnames);
                        for n in pnames {
                            bu.remove(&n);
                        }
                    }
                    branches.push(bu);
                }
                merge_max_uses(uses, &branches);
                return;
            }
        }
        _ => {}
    }
    for a in &t.args {
        count_uses(a, uses);
    }
    for cs in &t.cases {
        if let Some(body) = cs.body.as_deref() {
            count_uses(body, uses);
        }
    }
}

fn merge_max_uses(dst: &mut DetHashMap<String, usize>, branches: &[DetHashMap<String, usize>]) {
    let mut peak: DetHashMap<String, usize> = det_map();
    for b in branches {
        for (k, &n) in b {
            let e = peak.entry(k.clone()).or_insert(0);
            if n > *e {
                *e = n;
            }
        }
    }
    for (k, n) in peak {
        *dst.entry(k).or_insert(0) += n;
    }
}

// ---------------------------------------------------------------------------
// Uniqueness Judgment Matching `hi_kernel::qtt`
// ---------------------------------------------------------------------------

fn is_fresh_builtin(name: &str) -> bool {
    matches!(
        name,
        "array_new"
            | "array_set"
            | ARRAY_SET_UNCHECKED
            | "array_resize"
            | "matrix_new"
            | "matrix_set"
            | "matrix_add"
            | "matrix_sub"
            | "matrix_mul"
            | "matrix_transpose"
            | "matrix_scale"
    )
}

fn memory_free(ty: Option<&Term>) -> bool {
    let Some(t) = ty else { return false };
    let b = type_base(unwrap_computation(t));
    b.kind == TermKind::Con
        && matches!(
            b.name.as_str(),
            "Int" | "Nat" | "Bool" | "Unit" | "Char" | "Float" | "Never"
        )
}

fn is_unique_term_local(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    uniq: &UniqueTable,
    ctor_info: &DetHashMap<String, CtorInfo>,
    ctor_names: &DetHashSet<String>,
) -> bool {
    if memory_free(t.ty.as_deref()) {
        return true;
    }
    match t.kind {
        TermKind::Lit | TermKind::Unit | TermKind::Lam | TermKind::Drop | TermKind::Reset => true,
        TermKind::Var => {
            if let Some(&u) = locals.get(&t.name) {
                return u;
            }
            is_fresh_builtin(&t.name)
                || ctor_names.contains(&t.name)
                || uniq.fns.get(&t.name).is_some_and(|f| f.ret)
        }
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let head = &t.args[0].name;
            if locals.contains_key(head) {
                return false;
            }
            if let Some((name, rt)) = array_call(t)
                && (name == ARRAY_SET_IN_PLACE || name == ARRAY_SET_IN_PLACE_UNCHECKED)
            {
                return rt
                    .first()
                    .is_some_and(|a| is_unique_term_local(a, locals, uniq, ctor_info, ctor_names));
            }
            if is_fresh_builtin(head) {
                return true;
            }
            if let Some(ci) = ctor_info.get(head) {
                let offset = ci.params.len() + ci.locals.len();
                let args = &t.args[1..];
                for (i, f) in ci.fields.iter().enumerate() {
                    if f.mult == Mult::Linear
                        && let Some(a) = args.get(offset + i)
                        && !is_unique_term_local(a, locals, uniq, ctor_info, ctor_names)
                    {
                        return false;
                    }
                }
                return true;
            }
            uniq.fns.get(head).is_some_and(|f| f.ret)
        }
        TermKind::Prod | TermKind::Inl | TermKind::Inr => t
            .args
            .iter()
            .all(|a| is_unique_term_local(a, locals, uniq, ctor_info, ctor_names)),
        TermKind::Cast | TermKind::Tick | TermKind::GradeAnn | TermKind::Atomic => t
            .args
            .first()
            .is_some_and(|a| is_unique_term_local(a, locals, uniq, ctor_info, ctor_names)),
        TermKind::Prim if t.name == "consume" && t.args.len() == 1 => {
            is_unique_term_local(&t.args[0], locals, uniq, ctor_info, ctor_names)
        }
        TermKind::Perform => t.name == "throw",
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            let u = t.binds[0].mult == Mult::Linear
                && is_unique_term_local(&t.args[0], locals, uniq, ctor_info, ctor_names);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            is_unique_term_local(&t.args[1], &inner, uniq, ctor_info, ctor_names)
        }
        TermKind::NewRegion if !t.args.is_empty() => {
            let mut inner = locals.clone();
            for b in &t.binds {
                inner.insert(b.name.clone(), false);
            }
            is_unique_term_local(&t.args[0], &inner, uniq, ctor_info, ctor_names)
        }
        TermKind::If if t.args.len() == 3 => {
            is_unique_term_local(&t.args[1], locals, uniq, ctor_info, ctor_names)
                && is_unique_term_local(&t.args[2], locals, uniq, ctor_info, ctor_names)
        }
        TermKind::Match if !t.args.is_empty() => {
            let scrut_u = is_unique_term_local(&t.args[0], locals, uniq, ctor_info, ctor_names);
            t.cases.iter().all(|cs| {
                let mut inner = locals.clone();
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, ctor_info, &mut inner);
                }
                cs.body
                    .as_deref()
                    .is_none_or(|b| is_unique_term_local(b, &inner, uniq, ctor_info, ctor_names))
            })
        }
        _ => false,
    }
}

fn bind_unique_pattern(
    p: &Pattern,
    scrut_u: bool,
    ctor_info: &DetHashMap<String, CtorInfo>,
    locals: &mut DetHashMap<String, bool>,
) {
    match p.kind {
        PatternKind::Var => {
            locals.insert(p.name.clone(), scrut_u);
        }
        PatternKind::Ctor => {
            let impl_n = p.implicit.min(p.args.len());
            let ci = ctor_info.get(&p.name);
            for (i, a) in p.args[impl_n..].iter().enumerate() {
                let owned = ci
                    .and_then(|c| c.fields.get(i))
                    .is_some_and(|f| f.mult == Mult::Linear);
                bind_unique_pattern(a, scrut_u && owned, ctor_info, locals);
            }
        }
        PatternKind::Tuple | PatternKind::Inl | PatternKind::Inr => {
            for a in &p.args {
                bind_unique_pattern(a, scrut_u, ctor_info, locals);
            }
        }
        _ => {}
    }
}

const SHARED_CLONE_SUFFIX: &str = "$shared";

/// Specializes functions by caller argument uniqueness: any call to a non-exposed
/// function that passes a shared (non-unique) value to a linear parameter is
/// redirected to a `$shared` clone so the original keeps unique linear parameters
/// for its linear callers (e.g., `std::vec::push` / `std::hashmap::insert`).
fn split_shared_calls(md: &mut ModuleData) {
    let (ctor_info, ctor_names, exposed, base_uniq) = {
        let env = KEnv::build(md, det_map(), &ReplayOnlyHooks);
        let ut = compute_uniqueness(md, &env);
        let ci = env.ctor_info.clone();
        let cn: DetHashSet<String> = env.ctors.keys().cloned().collect();
        let exp = exposed_functions(md);
        (ci, cn, exp, ut)
    };

    let mut orig_decls: DetHashMap<String, Decl> = det_map();
    let mut fn_names: Vec<String> = Vec::new();
    let mut opt_fns: DetHashMap<String, UniqueFn> = det_map();

    for d in &md.decls {
        if d.kind != "fn" || d.body.is_none() {
            continue;
        }
        orig_decls.insert(d.name.clone(), d.clone());
        fn_names.push(d.name.clone());
        let params: Vec<bool> = if exposed.contains(&d.name) {
            base_uniq
                .fns
                .get(&d.name)
                .map(|u| u.params.clone())
                .unwrap_or_else(|| vec![false; d.params.len()])
        } else {
            d.params.iter().map(|b| b.mult == Mult::Linear).collect()
        };
        opt_fns.insert(d.name.clone(), UniqueFn { params, ret: true });
    }
    fn_names.sort_unstable();

    // Compute optimistic return uniqueness (shared-arg calls go to `$shared` clones).
    loop {
        let mut changed = false;
        let opt_table = UniqueTable {
            fns: opt_fns.clone(),
        };
        for name in &fn_names {
            let d = &orig_decls[name];
            let mut locals: DetHashMap<String, bool> = det_map();
            let uf = &opt_table.fns[name];
            for (i, b) in d.params.iter().enumerate() {
                locals.insert(b.name.clone(), uf.params.get(i).copied().unwrap_or(false));
            }
            let r = is_unique_term_local(
                d.body.as_deref().unwrap(),
                &locals,
                &opt_table,
                &ctor_info,
                &ctor_names,
            );
            if let Some(slot) = opt_fns.get_mut(name)
                && slot.ret
                && !r
            {
                slot.ret = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let opt = UniqueTable { fns: opt_fns };
    let mut cloned_set: DetHashSet<String> = md.decls.iter().map(|d| d.name.clone()).collect();
    let mut work: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    let mut new_clones: Vec<Decl> = Vec::new();

    // Redirect calls in original functions under their optimistic parameter uniqueness.
    for d in &mut md.decls {
        if d.kind != "fn" || d.body.is_none() {
            continue;
        }
        let mut locals: DetHashMap<String, bool> = det_map();
        if let Some(uf) = opt.fns.get(&d.name) {
            for (i, b) in d.params.iter().enumerate() {
                locals.insert(b.name.clone(), uf.params.get(i).copied().unwrap_or(false));
            }
        }
        if let Some(body) = d.body.as_deref() {
            let (nb, did) = redirect_shared_calls(
                body,
                &locals,
                &opt,
                &exposed,
                &ctor_info,
                &ctor_names,
                &orig_decls,
                &mut cloned_set,
                &mut work,
            );
            if did {
                d.body = Some(Box::new(nb));
            }
        }
    }

    // Materialize `$shared` clones and redirect their own calls under all-shared parameters.
    while let Some(orig_name) = work.pop_front() {
        let Some(orig) = orig_decls.get(&orig_name) else {
            continue;
        };
        let mut clone_decl = orig.clone();
        clone_decl.name = format!("{orig_name}{SHARED_CLONE_SUFFIX}");
        let mut locals: DetHashMap<String, bool> = det_map();
        for b in &clone_decl.params {
            locals.insert(b.name.clone(), false);
        }
        if let Some(body) = clone_decl.body.as_deref() {
            let (nb, _) = redirect_shared_calls(
                body,
                &locals,
                &opt,
                &exposed,
                &ctor_info,
                &ctor_names,
                &orig_decls,
                &mut cloned_set,
                &mut work,
            );
            clone_decl.body = Some(Box::new(nb));
        }
        new_clones.push(clone_decl);
    }

    if !new_clones.is_empty() {
        md.decls.extend(new_clones);
    }
}

#[allow(clippy::too_many_arguments)]
fn redirect_shared_calls(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    opt: &UniqueTable,
    exposed: &DetHashSet<String>,
    ctor_info: &DetHashMap<String, CtorInfo>,
    ctor_names: &DetHashSet<String>,
    orig_decls: &DetHashMap<String, Decl>,
    cloned_set: &mut DetHashSet<String>,
    work: &mut std::collections::VecDeque<String>,
) -> (Term, bool) {
    match t.kind {
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            let (rhs, c0) = redirect_shared_calls(
                &t.args[0],
                locals,
                opt,
                exposed,
                ctor_info,
                ctor_names,
                orig_decls,
                cloned_set,
                work,
            );
            let u = t.binds[0].mult == Mult::Linear
                && is_unique_term_local(&t.args[0], locals, opt, ctor_info, ctor_names);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            let (body, c1) = redirect_shared_calls(
                &t.args[1],
                &inner,
                opt,
                exposed,
                ctor_info,
                ctor_names,
                orig_decls,
                cloned_set,
                work,
            );
            if !c0 && !c1 {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.args = vec![rhs, body];
            (out, true)
        }
        TermKind::Match if !t.args.is_empty() => {
            let (scrut, mut changed) = redirect_shared_calls(
                &t.args[0],
                locals,
                opt,
                exposed,
                ctor_info,
                ctor_names,
                orig_decls,
                cloned_set,
                work,
            );
            let scrut_u = is_unique_term_local(&t.args[0], locals, opt, ctor_info, ctor_names);
            let mut out = t.clone();
            out.args[0] = scrut;
            for cs in &mut out.cases {
                let mut inner = locals.clone();
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, ctor_info, &mut inner);
                }
                if let Some(b) = cs.body.as_deref() {
                    let (nb, c) = redirect_shared_calls(
                        b,
                        &inner,
                        opt,
                        exposed,
                        ctor_info,
                        ctor_names,
                        orig_decls,
                        cloned_set,
                        work,
                    );
                    if c {
                        cs.body = Some(Box::new(nb));
                        changed = true;
                    }
                }
            }
            (out, changed)
        }
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(t.args.len());
            new_args.push(t.args[0].clone());
            for a in &t.args[1..] {
                let (na, c) = redirect_shared_calls(
                    a,
                    locals,
                    opt,
                    exposed,
                    ctor_info,
                    ctor_names,
                    orig_decls,
                    cloned_set,
                    work,
                );
                changed |= c;
                new_args.push(na);
            }
            let head = &t.args[0].name;
            if !locals.contains_key(head)
                && !exposed.contains(head)
                && !head.ends_with(SHARED_CLONE_SUFFIX)
                && let Some(uf) = opt.fns.get(head)
                && t.args.len() - 1 == uf.params.len()
                && orig_decls.contains_key(head)
            {
                let has_shared_arg = t.args[1..].iter().enumerate().any(|(i, a)| {
                    uf.params.get(i).copied().unwrap_or(false)
                        && !is_unique_term_local(a, locals, opt, ctor_info, ctor_names)
                });
                if has_shared_arg {
                    let cname = format!("{head}{SHARED_CLONE_SUFFIX}");
                    if cloned_set.insert(cname.clone()) {
                        work.push_back(head.clone());
                    }
                    new_args[0].name = cname;
                    changed = true;
                }
            }
            if !changed {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.args = new_args;
            (out, true)
        }
        _ => {
            let mut inner = locals.clone();
            for b in &t.binds {
                inner.insert(b.name.clone(), false);
            }
            let mut changed = false;
            let mut new_args = Vec::with_capacity(t.args.len());
            for a in &t.args {
                let (na, c) = redirect_shared_calls(
                    a,
                    &inner,
                    opt,
                    exposed,
                    ctor_info,
                    ctor_names,
                    orig_decls,
                    cloned_set,
                    work,
                );
                changed |= c;
                new_args.push(na);
            }
            let mut out = t.clone();
            out.args = new_args;
            for cs in &mut out.cases {
                let mut arm = inner.clone();
                if let Some(ref p) = cs.pattern {
                    let mut pnames = det_set();
                    pattern_names(p, &mut pnames);
                    for pn in pnames {
                        arm.insert(pn, false);
                    }
                }
                if let Some(b) = cs.body.as_deref() {
                    let (nb, c) = redirect_shared_calls(
                        b,
                        &arm,
                        opt,
                        exposed,
                        ctor_info,
                        ctor_names,
                        orig_decls,
                        cloned_set,
                        work,
                    );
                    if c {
                        cs.body = Some(Box::new(nb));
                        changed = true;
                    }
                }
            }
            (out, changed)
        }
    }
}

fn is_exclusive_atomic_body(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    uniq: &UniqueTable,
    ctor_info: &DetHashMap<String, CtorInfo>,
    ctor_names: &DetHashSet<String>,
) -> bool {
    match t.kind {
        TermKind::Perform | TermKind::Handle | TermKind::Resume => return false,
        TermKind::App => {
            let Some(head) = t.args.first().filter(|a| a.kind == TermKind::Var) else {
                return false;
            };
            if locals.contains_key(&head.name) || builtin_type(&head.name).is_none() {
                return false;
            }
            if matches!(
                head.name.as_str(),
                "atomic_get" | "atomic_set" | "atomic_add" | "atomic_cas"
            ) {
                return false;
            }
        }
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            if !is_exclusive_atomic_body(&t.args[0], locals, uniq, ctor_info, ctor_names) {
                return false;
            }
            let u = t.binds[0].mult == Mult::Linear
                && is_unique_term_local(&t.args[0], locals, uniq, ctor_info, ctor_names);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            return is_exclusive_atomic_body(&t.args[1], &inner, uniq, ctor_info, ctor_names);
        }
        TermKind::Match if !t.args.is_empty() => {
            if !is_exclusive_atomic_body(&t.args[0], locals, uniq, ctor_info, ctor_names) {
                return false;
            }
            let scrut_u = is_unique_term_local(&t.args[0], locals, uniq, ctor_info, ctor_names);
            return t.cases.iter().all(|cs| {
                let mut inner = locals.clone();
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, ctor_info, &mut inner);
                }
                cs.body.as_deref().is_none_or(|b| {
                    is_exclusive_atomic_body(b, &inner, uniq, ctor_info, ctor_names)
                })
            });
        }
        _ => {}
    }
    if let Some((aname, rt)) = array_call(t)
        && aname != "array_new"
        && let Some(arr) = rt.first()
        && !is_unique_term_local(arr, locals, uniq, ctor_info, ctor_names)
    {
        return false;
    }
    for a in &t.args {
        if !is_exclusive_atomic_body(a, locals, uniq, ctor_info, ctor_names) {
            return false;
        }
    }
    for cs in &t.cases {
        if let Some(b) = cs.body.as_deref()
            && !is_exclusive_atomic_body(b, locals, uniq, ctor_info, ctor_names)
        {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// FP² Cell Reuse (`reuse_cells`, matching `hi_kernel::qtt::check_cell_reuse`)
// ---------------------------------------------------------------------------

fn reuse_paths<'t>(
    t: &'t Term,
    name: &str,
    own: bool,
    sites: &mut Vec<&'t Term>,
) -> (usize, bool) {
    let add = |a: usize, b: usize| (a + b).min(2);
    match t.kind {
        TermKind::Var => return (0, t.name == name),
        TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
            let (n, o) = reuse_paths(&t.args[0], name, own, sites);
            if t.binds[0].name == name {
                return (n, o);
            }
            let (m, p) = reuse_paths(&t.args[1], name, own, sites);
            return (add(n, m), o || p);
        }
        TermKind::If if t.args.len() == 3 => {
            let (c, o) = reuse_paths(&t.args[0], name, own, sites);
            let (a, p) = reuse_paths(&t.args[1], name, own, sites);
            let (b, q) = reuse_paths(&t.args[2], name, own, sites);
            return (add(c, a.max(b)), o || p || q);
        }
        TermKind::Match if t.args.len() == 1 => {
            let (n, mut o) = reuse_paths(&t.args[0], name, own, sites);
            let mut arms = 0usize;
            for cs in &t.cases {
                if let Some(ref pat) = cs.pattern {
                    let mut pnames = det_set();
                    pattern_names(pat, &mut pnames);
                    if pnames.contains(name) {
                        continue;
                    }
                }
                if let Some(body) = cs.body.as_deref() {
                    let (m, p) = reuse_paths(body, name, own && t.text != CELL_REUSE, sites);
                    arms = arms.max(m);
                    o |= p;
                }
            }
            return (add(n, arms), o);
        }
        _ => {}
    }
    if t.binds.iter().any(|b| b.name == name) {
        return (0, false);
    }
    let mut n = 0usize;
    let mut o = false;
    for a in &t.args {
        let (m, p) = reuse_paths(a, name, own, sites);
        n = add(n, m);
        o |= p;
    }
    for cs in &t.cases {
        if let Some(ref pat) = cs.pattern {
            let mut pnames = det_set();
            pattern_names(pat, &mut pnames);
            if pnames.contains(name) {
                continue;
            }
        }
        if let Some(body) = cs.body.as_deref() {
            let (m, p) = reuse_paths(body, name, own, sites);
            n = add(n, m);
            o |= p;
        }
    }
    if own && t.kind == TermKind::App && t.text == CELL_REUSE {
        n = add(n, 1);
        sites.push(t);
    }
    if matches!(t.kind, TermKind::Lam | TermKind::Handle) && n > 0 {
        n = 2;
    }
    (n, o)
}

fn mark_cell_reuse(
    t: &Term,
    name: &str,
    old_data: &str,
    old_arity: usize,
    ctor_info: &DetHashMap<String, CtorInfo>,
) -> (Term, bool) {
    match t.kind {
        TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 && t.binds[0].name != name => {
            let (body, ok) = mark_cell_reuse(&t.args[1], name, old_data, old_arity, ctor_info);
            if !ok {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.args[1] = body;
            (out, true)
        }
        TermKind::If if t.args.len() == 3 => {
            let (a, ok_a) = mark_cell_reuse(&t.args[1], name, old_data, old_arity, ctor_info);
            let (b, ok_b) = mark_cell_reuse(&t.args[2], name, old_data, old_arity, ctor_info);
            if !ok_a && !ok_b {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.args[1] = a;
            out.args[2] = b;
            (out, true)
        }
        TermKind::Match if t.args.len() == 1 && t.text != CELL_REUSE => {
            let mut changed = false;
            let mut out = t.clone();
            for cs in &mut out.cases {
                if let Some(ref pat) = cs.pattern {
                    let mut pnames = det_set();
                    pattern_names(pat, &mut pnames);
                    if pnames.contains(name) {
                        continue;
                    }
                }
                if let Some(b) = cs.body.as_deref() {
                    let (nb, ok) = mark_cell_reuse(b, name, old_data, old_arity, ctor_info);
                    if ok {
                        cs.body = Some(Box::new(nb));
                        changed = true;
                    }
                }
            }
            (out, changed)
        }
        TermKind::Cast | TermKind::Tick | TermKind::GradeAnn if !t.args.is_empty() => {
            let (inner, ok) = mark_cell_reuse(&t.args[0], name, old_data, old_arity, ctor_info);
            if !ok {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.args[0] = inner;
            (out, true)
        }
        TermKind::App if t.args.len() >= 2 && t.args[0].kind == TermKind::Var && t.text.is_empty() => {
            let new_ctor = &t.args[0].name;
            let Some(new_ci) = ctor_info.get(new_ctor) else {
                return (t.clone(), false);
            };
            let new_arity = new_ci.fields.len();
            let app_arity = t.args.len() - 1;
            let full_arity = new_ci.params.len() + new_ci.locals.len() + new_arity;
            if new_ci.data_name != old_data
                || new_arity > old_arity
                || (app_arity != new_arity && app_arity != full_arity)
            {
                return (t.clone(), false);
            }
            let mut out = t.clone();
            out.text = CELL_REUSE.to_string();
            (out, true)
        }
        _ => (t.clone(), false),
    }
}

// ---------------------------------------------------------------------------
// Per-Function Fact-Driven Optimizer
// ---------------------------------------------------------------------------

struct Optimizer<'a> {
    enabled: &'a str,
    self_name: &'a str,
    fns: &'a DetHashMap<String, Decl>,
    clones: &'a DetHashMap<String, Decl>,
    uniq: Option<&'a UniqueTable>,
    ctor_info: &'a DetHashMap<String, CtorInfo>,
    ctor_names: &'a DetHashSet<String>,
    rep: &'a mut MidendReport,
}

#[derive(Clone, Default)]
struct FactCtx {
    hyps: Vec<String>,
    ints: DetHashSet<String>,
    /// All locals in scope mapped to `true` iff provably unique according to `UniqueTable` + fresh allocations.
    locals_unique: DetHashMap<String, bool>,
    /// Maximum dynamic uses along any path (for `lifetime-place`).
    uses: DetHashMap<String, usize>,
    /// Cached pure array reads: `(arr_name, idx_text)` -> `(bound_var, idx_term)`.
    known_reads: DetHashMap<(String, String), (String, Term)>,
    /// Nesting depth inside closures, handlers, or regions (disables cell reuse).
    no_reuse: usize,
}

impl FactCtx {
    fn is_unique_var(&self, name: &str) -> bool {
        self.locals_unique.get(name).copied().unwrap_or(false)
    }

    fn invalidate_shadowed(&mut self, name: &str) {
        self.known_reads.retain(|(arr, _), (bound_v, idx_t)| {
            arr != name && bound_v != name && !mentions(idx_t, name)
        });
    }
}

impl<'a> Optimizer<'a> {
    fn want(&self, pass: &str) -> bool {
        self.enabled.is_empty() || self.enabled == pass
    }

    fn uses_facts(&self) -> bool {
        self.want("bce") || self.want("smt-peephole") || !self.clones.is_empty()
    }

    fn proves_with_ranges(&self, goal: &str, fctx: &FactCtx) -> bool {
        let Ok(f) = parse_formula(goal) else {
            return false;
        };
        if proves(goal, &fctx.hyps) {
            return true;
        }
        let mut atoms = det_set();
        formula_atoms(&f, &mut atoms);
        let has_product = atoms.iter().any(|a| monomial_factors(a).len() > 1);
        if has_product {
            for text in &fctx.hyps {
                if let Ok(g) = parse_formula(text) {
                    formula_atoms(&g, &mut atoms);
                }
            }
        }
        let mut ints: Vec<String> = Vec::new();
        for a in atoms {
            let is_len = split_app(&a).is_some_and(|(h, _)| h == "len");
            if fctx.ints.contains(&a) || is_len {
                ints.push(a);
            }
        }
        if ints.is_empty() {
            return false;
        }
        ints.sort_unstable();
        let mut with_ranges = fctx.hyps.clone();
        with_ranges.extend(range_facts(&ints));
        proves(goal, &with_ranges)
    }

    fn rewrite_decl_body(&mut self, d: &Decl, extra_hyps: &[Formula]) -> Term {
        let mut fctx = FactCtx::default();
        let body = d.body.as_deref().unwrap();
        count_uses(body, &mut fctx.uses);

        let uf = self.uniq.and_then(|ut| ut.fns.get(&d.name));
        for (i, b) in d.params.iter().enumerate() {
            // Compute uniqueness strictly from `hi_kernel::UniqueTable` (never from `Mult::Linear` alone).
            let is_u = uf.and_then(|f| f.params.get(i).copied()).unwrap_or(false);
            fctx.locals_unique.insert(b.name.clone(), is_u);

            if let Some(bt) = b.ty.as_deref() {
                if is_int_type(bt) {
                    fctx.ints.insert(b.name.clone());
                }
                if is_nat_type(bt) {
                    fctx.hyps.push(format!("{} ≥ 0", b.name));
                }
                let preds = hi_kernel::vcgen::preds_of(bt);
                if !preds.is_empty()
                    && let Ok(fs) =
                        hi_kernel::vcgen::inst_preds(&preds, &lin_atom(&b.name), &det_map())
                {
                    for f in fs {
                        if let Ok(text) = canon_text(&f) {
                            fctx.hyps.push(text);
                        }
                    }
                }
            }
        }
        // Only add explicit `extra_hyps` (e.g. `requires` inside a `$spec` clone),
        // never `d.contracts` unconditionally, so `contract-specialize` measures real gain.
        for f in extra_hyps {
            if let Ok(text) = canon_text(f) {
                fctx.hyps.push(text);
            }
        }
        self.rewrite_term(body, &fctx)
    }

    fn rewrite_term(&mut self, t: &Term, fctx: &FactCtx) -> Term {
        // 1. proof-rewrite: redundant cast erasure
        if self.want("proof-rewrite")
            && t.kind == TermKind::Cast
            && !t.args.is_empty()
            && let (Some(a_ty), Some(t_ty)) = (t.args[0].ty.as_deref(), t.ty.as_deref())
            && alpha_equal(unwrap_computation(a_ty), unwrap_computation(t_ty))
        {
            self.rep.casts_erased += 1;
            return self.rewrite_term(&t.args[0], fctx);
        }

        // 2. atom-linearize: mark ATOMIC_EXCLUSIVE on unique arrays (never delete TermKind::Atomic!)
        if t.kind == TermKind::Atomic && t.args.len() == 1 {
            let inner = self.rewrite_term(&t.args[0], fctx);
            let mut out = t.clone();
            out.args = vec![inner];
            if self.want("atom-linearize")
                && let Some(ut) = self.uniq
                && is_exclusive_atomic_body(
                    &out.args[0],
                    &fctx.locals_unique,
                    ut,
                    self.ctor_info,
                    self.ctor_names,
                )
            {
                if out.text != ATOMIC_EXCLUSIVE {
                    out.text = ATOMIC_EXCLUSIVE.to_string();
                }
                self.rep.fences_elided += 1;
            }
            return out;
        }

        match t.kind {
            TermKind::Let if !t.binds.is_empty() && t.args.len() == 2 => {
                let val = self.rewrite_term(&t.args[0], fctx);
                let mut next = fctx.clone();
                let bname = &t.binds[0].name;
                let shadowed = fctx.locals_unique.contains_key(bname);

                // Invalidate any cached reads mentioning the shadowed variable!
                next.invalidate_shadowed(bname);
                if shadowed {
                    // Drop hypotheses that might mention the shadowed outer variable.
                    next.hyps.clear();
                }

                // Compute uniqueness strictly via `is_unique_term_local` (never just `Mult::Linear`).
                let is_u = t.binds[0].mult == Mult::Linear
                    && self.uniq.is_some_and(|ut| {
                        is_unique_term_local(
                            &val,
                            &fctx.locals_unique,
                            ut,
                            self.ctor_info,
                            self.ctor_names,
                        )
                    });
                next.locals_unique.insert(bname.clone(), is_u);

                if t.binds[0].ty.as_deref().is_some_and(is_int_type) {
                    next.ints.insert(bname.clone());
                } else {
                    next.ints.remove(bname);
                }

                if t.binds[0].mult == Mult::Linear {
                    let mut body_u = det_map();
                    count_uses(&t.args[1], &mut body_u);
                    let cnt = body_u.get(bname).copied().unwrap_or(0);
                    next.uses.insert(bname.clone(), cnt);
                } else {
                    next.uses.remove(bname);
                }

                if !shadowed {
                    if let Some((aname, rargs)) = array_call(&val) {
                        match aname {
                            "array_new" if !rargs.is_empty() && self.uses_facts() => {
                                if let Some(n) = term_to_lin(&rargs[0]) {
                                    let eq = atom_f(
                                        app_atom("len", &[lin_atom(bname)]),
                                        CompOp::Eq,
                                        n,
                                    );
                                    if let Ok(s) = canon_text(&eq) {
                                        next.hyps.push(s);
                                    }
                                }
                            }
                            "array_set"
                            | ARRAY_SET_UNCHECKED
                            | ARRAY_SET_IN_PLACE
                            | ARRAY_SET_IN_PLACE_UNCHECKED
                                if !rargs.is_empty() && self.uses_facts() =>
                            {
                                if let Some(src) = term_to_lin(&rargs[0]) {
                                    let eq = atom_f(
                                        app_atom("len", &[lin_atom(bname)]),
                                        CompOp::Eq,
                                        app_atom("len", &[src]),
                                    );
                                    if let Ok(s) = canon_text(&eq) {
                                        next.hyps.push(s);
                                    }
                                }
                            }
                            "array_get" | ARRAY_GET_UNCHECKED
                                if self.want("proof-rewrite")
                                    && rargs.len() >= 2
                                    && rargs[0].kind == TermKind::Var
                                    && is_pure_value(&rargs[1]) =>
                            {
                                next.known_reads.insert(
                                    (rargs[0].name.clone(), rargs[1].to_string()),
                                    (bname.clone(), rargs[1].clone()),
                                );
                            }
                            _ => {}
                        }
                    }
                    if self.uses_facts()
                        && val.kind != TermKind::Var
                        && let Some(vl) = term_to_lin(&val)
                    {
                        let eq = atom_f(lin_atom(bname), CompOp::Eq, vl);
                        if let Ok(s) = canon_text(&eq) {
                            next.hyps.push(s);
                        }
                    }
                }
                let body = self.rewrite_term(&t.args[1], &next);
                let mut out = t.clone();
                out.args = vec![val, body];
                out
            }
            TermKind::If if t.args.len() == 3 => {
                let cond = self.rewrite_term(&t.args[0], fctx);
                if self.want("smt-peephole")
                    && discardable_condition(&cond)
                    && let Some(cf) = cond_formula(&cond)
                {
                    if let Ok(ct) = canon_text(&cf)
                        && proves(&ct, &fctx.hyps)
                    {
                        self.rep.branches_decided += 1;
                        let mut taken = fctx.clone();
                        taken.hyps.push(ct);
                        return self.rewrite_term(&t.args[1], &taken);
                    }
                    if let Ok(nt) = canon_text(&negate_formula(&cf))
                        && proves(&nt, &fctx.hyps)
                    {
                        self.rep.branches_decided += 1;
                        let mut taken = fctx.clone();
                        taken.hyps.push(nt);
                        return self.rewrite_term(&t.args[2], &taken);
                    }
                }
                let mut then_ctx = fctx.clone();
                let mut else_ctx = fctx.clone();
                if let Some(cf) = cond_formula(&cond) {
                    if let Ok(ct) = canon_text(&cf) {
                        then_ctx.hyps.push(ct);
                    }
                    if let Ok(nt) = canon_text(&negate_formula(&cf)) {
                        else_ctx.hyps.push(nt);
                    }
                }
                let then_b = self.rewrite_term(&t.args[1], &then_ctx);
                let else_b = self.rewrite_term(&t.args[2], &else_ctx);
                let mut out = t.clone();
                out.args = vec![cond, then_b, else_b];
                out
            }
            TermKind::Prim if t.args.len() == 2 => {
                let a = self.rewrite_term(&t.args[0], fctx);
                let b = self.rewrite_term(&t.args[1], fctx);
                let mut out = t.clone();
                out.args = vec![a, b];

                if self.want("smt-peephole") {
                    if let Some(unchecked) = self.uncheck_arith(t, &out, fctx) {
                        return unchecked;
                    }
                    if !fctx.hyps.is_empty()
                        && discardable_condition(&out)
                        && let Some(cf) = cond_formula(&out)
                    {
                        if let Ok(ct) = canon_text(&cf)
                            && proves(&ct, &fctx.hyps)
                        {
                            self.rep.branches_decided += 1;
                            return bool_lit(true, t.span);
                        }
                        if let Ok(nt) = canon_text(&negate_formula(&cf))
                            && proves(&nt, &fctx.hyps)
                        {
                            self.rep.branches_decided += 1;
                            return bool_lit(false, t.span);
                        }
                    }
                }
                out
            }
            TermKind::App if !t.args.is_empty() => {
                let mut out = t.clone();
                out.args = t.args.iter().map(|a| self.rewrite_term(a, fctx)).collect();

                // proof-rewrite: array value reuse
                if self.want("proof-rewrite")
                    && let Some((aname, rargs)) = array_call(&out)
                    && matches!(aname, "array_get" | ARRAY_GET_UNCHECKED)
                    && rargs.len() >= 2
                    && rargs[0].kind == TermKind::Var
                    && is_pure_value(&rargs[1])
                    && let Some((bound_v, _)) = fctx
                        .known_reads
                        .get(&(rargs[0].name.clone(), rargs[1].to_string()))
                {
                    self.rep.values_reused += 1;
                    return Term {
                        kind: TermKind::Var,
                        name: bound_v.clone(),
                        ty: t.ty.clone(),
                        span: t.span,
                        ..Term::default()
                    };
                }

                // bce: eliminate bounds check when 0 <= i < len(a) is proved (on original logical args)
                if self.want("bce")
                    && let Some((aname, rargs)) = array_call(&out)
                    && let Some((_, logical_args)) = array_call(t)
                    && matches!(
                        aname,
                        "array_get" | "array_set" | ARRAY_SET_IN_PLACE | ARRAY_GET_LAST
                    )
                    && rargs.len() >= 2
                    && logical_args.len() >= 2
                    && let (Some(al), Some(il)) =
                        (term_to_lin(&logical_args[0]), term_to_lin(&logical_args[1]))
                {
                    let len_a = app_atom("len", &[al]);
                    let bounds = conj(vec![
                        atom_f(il.clone(), CompOp::Ge, lin_const(0)),
                        atom_f(il, CompOp::Lt, len_a),
                    ]);
                    if let Ok(goal) = canon_text(&bounds)
                        && proves(&goal, &fctx.hyps)
                    {
                        let new_name = match aname {
                            "array_get" => ARRAY_GET_UNCHECKED,
                            "array_set" => ARRAY_SET_UNCHECKED,
                            ARRAY_SET_IN_PLACE => ARRAY_SET_IN_PLACE_UNCHECKED,
                            ARRAY_GET_LAST => ARRAY_GET_LAST_UNCHECKED,
                            _ => aname,
                        };
                        if new_name != aname {
                            out.args[0].name = new_name.to_string();
                            self.rep.bounds_checks_eliminated += 1;
                        }
                    }
                }

                // inplace-update: array_set on provably unique array -> array_set%inplace
                if self.want("inplace-update")
                    && let Some(ut) = self.uniq
                    && let Some((aname, rargs)) = array_call(&out)
                    && matches!(aname, "array_set" | ARRAY_SET_UNCHECKED)
                    && !rargs.is_empty()
                    && is_unique_term_local(
                        &rargs[0],
                        &fctx.locals_unique,
                        ut,
                        self.ctor_info,
                        self.ctor_names,
                    )
                {
                    out.args[0].name = if aname == ARRAY_SET_UNCHECKED {
                        ARRAY_SET_IN_PLACE_UNCHECKED
                    } else {
                        ARRAY_SET_IN_PLACE
                    }
                    .to_string();
                    self.rep.in_place_updates += 1;
                }

                // lifetime-place: provably unique array read on its provably final use -> array_get%last
                if self.want("lifetime-place")
                    && let Some((aname, rargs)) = array_call(&out)
                    && matches!(aname, "array_get" | ARRAY_GET_UNCHECKED)
                    && !rargs.is_empty()
                    && rargs[0].kind == TermKind::Var
                    && fctx.is_unique_var(&rargs[0].name)
                    && fctx.uses.get(&rargs[0].name).copied() == Some(1)
                {
                    out.args[0].name = if aname == ARRAY_GET_UNCHECKED {
                        ARRAY_GET_LAST_UNCHECKED
                    } else {
                        ARRAY_GET_LAST
                    }
                    .to_string();
                    self.rep.arrays_released += 1;
                }

                // contract-specialize: redirect calls that prove callee's precondition to `$spec`
                if self.want("contract-specialize")
                    && out.args[0].kind == TermKind::Var
                    && !fctx.locals_unique.contains_key(&out.args[0].name)
                    && let Some(clone) = self.clones.get(&out.args[0].name)
                    && let Some(orig) = self.fns.get(&out.args[0].name)
                    && call_proves_precondition(orig, &t.args[1..], &fctx.hyps)
                {
                    out.args[0].name = clone.name.clone();
                    self.rep.specialized += 1;
                }

                // pre-minversion: guard call to clone when precondition isn't statically proved
                if self.want("pre-minversion")
                    && out.args[0].kind == TermKind::Var
                    && !fctx.locals_unique.contains_key(&out.args[0].name)
                    && !self.clones.contains_key(self.self_name)
                    && let Some(clone) = self.clones.get(&out.args[0].name)
                    && let Some(orig) = self.fns.get(&out.args[0].name)
                    && !call_proves_precondition(orig, &t.args[1..], &fctx.hyps)
                    && let Some(guard) = runtime_precondition_guard(orig, &t.args[1..])
                {
                    let mut fast_call = out.clone();
                    fast_call.args[0].name = clone.name.clone();
                    self.rep.versioned += 1;
                    return Term {
                        kind: TermKind::If,
                        args: vec![guard, fast_call, out],
                        ty: t.ty.clone(),
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    };
                }

                out
            }
            TermKind::Match if !t.args.is_empty() => {
                let scrut = self.rewrite_term(&t.args[0], fctx);
                let scrut_u = self.uniq.is_some_and(|ut| {
                    is_unique_term_local(
                        &t.args[0],
                        &fctx.locals_unique,
                        ut,
                        self.ctor_info,
                        self.ctor_names,
                    )
                });
                let mut out = t.clone();
                out.args = vec![scrut];
                for cs in &mut out.cases {
                    let mut arm_ctx = fctx.clone();
                    if let Some(ref pat) = cs.pattern {
                        let mut pnames = det_set();
                        pattern_names(pat, &mut pnames);
                        for pn in &pnames {
                            arm_ctx.invalidate_shadowed(pn);
                            arm_ctx.locals_unique.insert(pn.clone(), false);
                        }
                        if self.uniq.is_some() {
                            bind_unique_pattern(pat, scrut_u, self.ctor_info, &mut arm_ctx.locals_unique);
                        }
                    }
                    if let Some(b) = cs.body.as_deref() {
                        cs.body = Some(Box::new(self.rewrite_term(b, &arm_ctx)));
                    }
                }

                // FP² cell reuse: unique variable scrutinee with matching constructor arm
                if self.want("inplace-update")
                    && fctx.no_reuse == 0
                    && out.text != CELL_REUSE
                    && t.args[0].kind == TermKind::Var
                    && fctx.is_unique_var(&t.args[0].name)
                {
                    let scrut_name = &t.args[0].name;
                    let mut marked_any = false;
                    for cs in &mut out.cases {
                        let Some(ref pat) = cs.pattern else {
                            continue;
                        };
                        if pat.kind != PatternKind::Ctor {
                            continue;
                        }
                        let Some(old_ci) = self.ctor_info.get(&pat.name) else {
                            continue;
                        };
                        let Some(body) = cs.body.as_deref() else {
                            continue;
                        };
                        let mut sites = Vec::new();
                        let (n, other) = reuse_paths(body, scrut_name, true, &mut sites);
                        if n > 0 || other {
                            continue;
                        }
                        let (reused_body, ok) = mark_cell_reuse(
                            body,
                            scrut_name,
                            &old_ci.data_name,
                            old_ci.fields.len(),
                            self.ctor_info,
                        );
                        if ok {
                            cs.body = Some(Box::new(reused_body));
                            self.rep.cells_reused += 1;
                            marked_any = true;
                        }
                    }
                    if marked_any {
                        out.text = CELL_REUSE.to_string();
                    }
                }
                out
            }
            TermKind::Lam => {
                let mut inner = fctx.clone();
                inner.hyps.clear(); // closure may run anywhere
                inner.no_reuse += 1;
                for b in &t.binds {
                    inner.invalidate_shadowed(&b.name);
                    inner.locals_unique.insert(b.name.clone(), false);
                }
                let mut out = t.clone();
                out.args = t.args.iter().map(|a| self.rewrite_term(a, &inner)).collect();
                out
            }
            TermKind::Handle | TermKind::NewRegion => {
                let mut inner = fctx.clone();
                inner.no_reuse += 1;
                for b in &t.binds {
                    inner.invalidate_shadowed(&b.name);
                    inner.locals_unique.insert(b.name.clone(), false);
                }
                let mut out = t.clone();
                out.args = t.args.iter().map(|a| self.rewrite_term(a, &inner)).collect();
                out
            }
            _ => {
                let mut inner = fctx.clone();
                for b in &t.binds {
                    inner.invalidate_shadowed(&b.name);
                    inner.locals_unique.insert(b.name.clone(), false);
                }
                let mut out = t.clone();
                out.args = t.args.iter().map(|a| self.rewrite_term(a, &inner)).collect();
                for c in &mut out.cases {
                    if let Some(b) = c.body.as_deref() {
                        c.body = Some(Box::new(self.rewrite_term(b, &inner)));
                    }
                }
                out
            }
        }
    }

    fn uncheck_arith(&mut self, orig: &Term, out: &Term, fctx: &FactCtx) -> Option<Term> {
        let new_name = match orig.name.as_str() {
            "+" => PRIM_ADD_WRAP,
            "-" => PRIM_SUB_WRAP,
            "*" => PRIM_MUL_WRAP,
            "/" => DIV_UNCHECKED,
            "%" => MOD_UNCHECKED,
            _ => return None,
        };
        if orig.args.len() != 2 {
            return None;
        }
        if let Some(ty) = orig.ty.as_deref()
            && !is_int_type(ty)
        {
            return None;
        }
        let goal = match orig.name.as_str() {
            "/" | "%" => {
                let a = term_to_lin(&orig.args[0])?;
                let d = term_to_lin(&orig.args[1])?;
                let not_min = atom_f(a, CompOp::Ge, lin_const(i64::MIN + 1));
                let safe = conj(vec![
                    atom_f(d.clone(), CompOp::Ne, lin_const(0)),
                    disj(vec![atom_f(d, CompOp::Ne, lin_const(-1)), not_min]),
                ]);
                canon_text(&safe).ok()?
            }
            _ => {
                let l = term_to_lin(orig)?;
                canon_text(&in_range_formula(&l)).ok()?
            }
        };
        if !self.proves_with_ranges(&goal, fctx) {
            return None;
        }
        self.rep.arith_checks_eliminated += 1;
        let mut res = out.clone();
        res.name = new_name.to_string();
        Some(res)
    }
}

fn in_range_formula(l: &LinExpr) -> Formula {
    let mut v = l.clone();
    let c = v.const_val;
    v.const_val = 0;
    let (mut lo, mut hi) = (i64::MIN, i64::MAX);
    if c <= 0 {
        lo = lo.saturating_sub(c);
    } else {
        hi = hi.saturating_sub(c);
    }
    conj(vec![
        atom_f(v.clone(), CompOp::Ge, lin_const(lo)),
        atom_f(v, CompOp::Le, lin_const(hi)),
    ])
}

fn is_pure_value(t: &Term) -> bool {
    match t.kind {
        TermKind::Var | TermKind::Lit | TermKind::Unit => true,
        TermKind::Cast if !t.args.is_empty() => is_pure_value(&t.args[0]),
        _ => false,
    }
}

fn discardable_condition(t: &Term) -> bool {
    match t.kind {
        TermKind::Lit | TermKind::Var => true,
        TermKind::Prim => match t.name.as_str() {
            "∧" | "&&" | "∨" | "||" | "≤" | "<" | "≥" | ">" | "=" | "==" | "≡" | "≠" | "!=" => {
                t.args.len() == 2
                    && discardable_condition(&t.args[0])
                    && discardable_condition(&t.args[1])
            }
            _ => false,
        },
        TermKind::App => {
            if let Some((name, rt)) = array_call(t)
                && name == "array_len"
                && rt.len() == 1
            {
                return rt[0].kind == TermKind::Var;
            }
            t.args.len() == 2
                && t.args[0].kind == TermKind::Var
                && t.args[0].name == "string_len"
                && t.args[1].kind == TermKind::Var
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Contract Specialization (`contract-specialize`)
// ---------------------------------------------------------------------------

fn specialize_contracts(mut md: ModuleData, rep: &mut MidendReport) -> ModuleData {
    let fns: DetHashMap<String, Decl> = md
        .decls
        .iter()
        .filter(|d| d.kind == "fn" && d.body.is_some())
        .map(|d| (d.name.clone(), d.clone()))
        .collect();
    let (uniq, ctor_info, ctor_names) = {
        let env = KEnv::build(&md, det_map(), &ReplayOnlyHooks);
        let ut = compute_uniqueness(&md, &env);
        let ci = env.ctor_info.clone();
        let cn: DetHashSet<String> = env.ctors.keys().cloned().collect();
        (ut, ci, cn)
    };
    let mut clones: DetHashMap<String, Decl> = det_map();
    let mut names: Vec<String> = fns.keys().cloned().collect();
    names.sort_unstable();

    let gain_score = |r: &MidendReport| {
        r.bounds_checks_eliminated
            + r.branches_decided
            + r.arith_checks_eliminated
            + r.in_place_updates
            + r.specialized
    };

    loop {
        let mut found = false;
        for name in &names {
            let d = &fns[name];
            let pre: Vec<Formula> = d
                .contracts
                .iter()
                .filter(|c| c.kind == "requires")
                .filter_map(|c| c.formula.clone())
                .collect();
            if pre.is_empty()
                || clones.contains_key(name)
                || name.ends_with(SPEC_CLONE_SUFFIX)
                || fns.contains_key(&format!("{name}{SPEC_CLONE_SUFFIX}"))
            {
                continue;
            }
            let mut gain = MidendReport::default();
            {
                let mut opt = Optimizer {
                    enabled: "",
                    self_name: name,
                    fns: &fns,
                    clones: &clones,
                    uniq: Some(&uniq),
                    ctor_info: &ctor_info,
                    ctor_names: &ctor_names,
                    rep: &mut gain,
                };
                let _ = opt.rewrite_decl_body(d, &pre);
            }
            if gain_score(&gain) == 0 {
                continue;
            }
            let mut base = MidendReport::default();
            {
                let mut opt = Optimizer {
                    enabled: "",
                    self_name: name,
                    fns: &fns,
                    clones: &clones,
                    uniq: Some(&uniq),
                    ctor_info: &ctor_info,
                    ctor_names: &ctor_names,
                    rep: &mut base,
                };
                let _ = opt.rewrite_decl_body(d, &[]);
            }
            if gain_score(&gain) <= gain_score(&base) {
                continue;
            }
            let mut clone = d.clone();
            clone.name = format!("{name}{SPEC_CLONE_SUFFIX}");
            clones.insert(name.clone(), clone);
            rep.specialized += 1;
            found = true;
        }
        if !found {
            break;
        }
    }

    if clones.is_empty() {
        return md;
    }

    for d in &mut md.decls {
        if d.kind == "fn" && d.body.is_some() {
            let mut opt = Optimizer {
                enabled: "contract-specialize",
                self_name: &d.name,
                fns: &fns,
                clones: &clones,
                uniq: Some(&uniq),
                ctor_info: &ctor_info,
                ctor_names: &ctor_names,
                rep,
            };
            d.body = Some(Box::new(opt.rewrite_decl_body(d, &[])));
        }
    }

    let mut clone_names: Vec<String> = clones.keys().cloned().collect();
    clone_names.sort_unstable();
    for name in clone_names {
        let orig = &fns[&name];
        let pre: Vec<Formula> = orig
            .contracts
            .iter()
            .filter(|c| c.kind == "requires")
            .filter_map(|c| c.formula.clone())
            .collect();
        let mut clone = clones[&name].clone();
        let mut dummy = MidendReport::default();
        let mut opt = Optimizer {
            enabled: "",
            self_name: &clone.name,
            fns: &fns,
            clones: &clones,
            uniq: Some(&uniq),
            ctor_info: &ctor_info,
            ctor_names: &ctor_names,
            rep: &mut dummy,
        };
        clone.body = Some(Box::new(opt.rewrite_decl_body(orig, &pre)));
        md.decls.push(clone);
    }
    md
}

fn call_proves_precondition(callee: &Decl, args: &[Term], hyps: &[String]) -> bool {
    if args.len() != callee.params.len() {
        return false;
    }
    let mut sub = det_map();
    for (p, a) in callee.params.iter().zip(args) {
        if let Some(l) = term_to_lin(a) {
            sub.insert(p.name.clone(), l);
        } else {
            let opaque = format!("unbound%arg{}", p.name);
            sub.insert(p.name.clone(), lin_atom(&opaque));
            if let Some(n) = array_length_lin(a) {
                sub.insert(format!("len({opaque})"), n);
            }
        }
    }
    let mut has_pre = false;
    for c in &callee.contracts {
        if c.kind == "requires"
            && let Some(ref f) = c.formula
        {
            has_pre = true;
            let Ok(inst) = subst_formula(f, &sub) else {
                return false;
            };
            let Ok(text) = canon_text(&inst) else {
                return false;
            };
            if text.contains("unbound%arg") || !proves(&text, hyps) {
                return false;
            }
        }
    }
    has_pre
}

fn array_length_lin(t: &Term) -> Option<LinExpr> {
    if t.kind == TermKind::Var {
        return Some(app_atom("len", &[lin_atom(&t.name)]));
    }
    let (name, rt) = array_call(t)?;
    if rt.is_empty() {
        return None;
    }
    if name == "array_new" {
        term_to_lin(&rt[0])
    } else if name.starts_with("array_set") {
        array_length_lin(&rt[0])
    } else {
        None
    }
}

fn runtime_precondition_guard(callee: &Decl, args: &[Term]) -> Option<Term> {
    if args.len() != callee.params.len() {
        return None;
    }
    let mut sub: DetHashMap<String, Term> = det_map();
    for (p, a) in callee.params.iter().zip(args) {
        sub.insert(p.name.clone(), a.clone());
    }
    let mut guards = Vec::new();
    for c in &callee.contracts {
        if c.kind == "requires"
            && let Some(ref f) = c.formula
        {
            guards.push(formula_to_runtime_term(f, &sub)?);
        }
    }
    guards.into_iter().reduce(|acc, g| Term {
        kind: TermKind::Prim,
        name: "&&".to_string(),
        args: vec![acc, g],
        ty: Some(Box::new(bool_type())),
        ..Term::default()
    })
}

fn formula_to_runtime_term(f: &Formula, sub: &DetHashMap<String, Term>) -> Option<Term> {
    match f.kind {
        LogicOp::Atom => {
            let l = lin_to_runtime_term(f.left.as_ref()?, sub)?;
            let r = lin_to_runtime_term(f.right.as_ref()?, sub)?;
            let op = match f.comp {
                CompOp::Le => "<=",
                CompOp::Lt => "<",
                CompOp::Eq => "==",
                CompOp::Ne => "!=",
                CompOp::Ge => ">=",
                CompOp::Gt => ">",
            };
            Some(Term {
                kind: TermKind::Prim,
                name: op.to_string(),
                args: vec![l, r],
                ty: Some(Box::new(bool_type())),
                ..Term::default()
            })
        }
        LogicOp::And if !f.args.is_empty() => {
            let mut acc = formula_to_runtime_term(&f.args[0], sub)?;
            for a in &f.args[1..] {
                let g = formula_to_runtime_term(a, sub)?;
                acc = Term {
                    kind: TermKind::Prim,
                    name: "&&".to_string(),
                    args: vec![acc, g],
                    ty: Some(Box::new(bool_type())),
                    ..Term::default()
                };
            }
            Some(acc)
        }
        _ => None,
    }
}

fn lin_to_runtime_term(l: &LinExpr, sub: &DetHashMap<String, Term>) -> Option<Term> {
    let mut parts = Vec::new();
    if l.const_val != 0 || l.coeff.is_empty() {
        parts.push(int_lit(l.const_val));
    }
    let mut keys: Vec<&String> = l.coeff.keys().collect();
    keys.sort();
    for k in keys {
        let c = l.coeff[k];
        if c == 0 {
            continue;
        }
        let base = if let Some(arr_name) = k.strip_prefix("len(").and_then(|s| s.strip_suffix(')')) {
            let arr_term = sub.get(arr_name)?.clone();
            let elem_ty = arr_term.ty.as_deref().and_then(array_elem)?;
            Term {
                kind: TermKind::App,
                args: vec![var_term("array_len"), elem_ty.clone(), arr_term],
                ty: Some(Box::new(int_type())),
                ..Term::default()
            }
        } else {
            sub.get(k)?.clone()
        };
        let term = if c == 1 {
            base
        } else {
            Term {
                kind: TermKind::Prim,
                name: "*".to_string(),
                args: vec![int_lit(c), base],
                ty: Some(Box::new(int_type())),
                ..Term::default()
            }
        };
        parts.push(term);
    }
    parts.into_iter().reduce(|acc, t| Term {
        kind: TermKind::Prim,
        name: "+".to_string(),
        args: vec![acc, t],
        ty: Some(Box::new(int_type())),
        ..Term::default()
    })
}

// ---------------------------------------------------------------------------
// State Effect Fusion (`effect-fuse`)
// ---------------------------------------------------------------------------

fn fuse_state_effects(md: &mut ModuleData) -> usize {
    let state_effs: DetHashSet<String> = md
        .decls
        .iter()
        .filter(|d| d.kind == "effect" && d.has_attr("state"))
        .map(|d| d.name.clone())
        .collect();
    if state_effs.is_empty() {
        return 0;
    }
    let mut fused = 0usize;
    for d in &mut md.decls {
        if d.kind == "fn"
            && let Some(body) = d.body.as_deref_mut()
        {
            fuse_state_in_term(body, &state_effs, &mut det_map(), &mut fused);
        }
    }
    fused
}

fn fuse_state_in_term(
    t: &mut Term,
    state_effs: &DetHashSet<String>,
    known: &mut DetHashMap<String, Term>,
    fused: &mut usize,
) {
    if t.kind == TermKind::Let && !t.binds.is_empty() && t.args.len() == 2 {
        let bname = t.binds[0].name.clone();
        if t.args[0].kind == TermKind::Perform
            && let Some(eff) = state_op_effect(&t.args[0].name, "put", state_effs)
            && !t.args[0].args.is_empty()
        {
            let put_val = t.args[0].args[0].clone();
            if t.args[1].kind == TermKind::Let
                && t.args[1].args.len() == 2
                && t.args[1].args[0].kind == TermKind::Perform
                && state_op_effect(&t.args[1].args[0].name, "put", state_effs).as_deref()
                    == Some(eff.as_str())
                && (bname == "_" || !mentions(&t.args[1], &bname))
            {
                *fused += 1;
                *t = t.args[1].clone();
                fuse_state_in_term(t, state_effs, known, fused);
                return;
            }
            known.retain(|_, v| !mentions(v, &bname));
            known.insert(eff, put_val);
            fuse_state_in_term(&mut t.args[1], state_effs, known, fused);
            return;
        }
        if t.args[0].kind == TermKind::Perform
            && let Some(eff) = state_op_effect(&t.args[0].name, "get", state_effs)
            && let Some(val) = known.get(&eff).cloned()
        {
            *fused += 1;
            t.args[0] = val;
        }
        known.retain(|_, v| !mentions(v, &bname));
        fuse_state_in_term(&mut t.args[1], state_effs, known, fused);
        return;
    }
    if t.kind == TermKind::Perform
        && let Some(eff) = state_op_effect(&t.name, "get", state_effs)
        && let Some(val) = known.get(&eff).cloned()
    {
        *fused += 1;
        *t = val;
        return;
    }
    if matches!(t.kind, TermKind::App | TermKind::If | TermKind::Match) {
        known.clear();
    }
    for a in &mut t.args {
        let mut sub_known = known.clone();
        fuse_state_in_term(a, state_effs, &mut sub_known, fused);
    }
}

fn state_op_effect(label: &str, op: &str, state_effs: &DetHashSet<String>) -> Option<String> {
    let (eff, oname) = hi_kernel::ast::split_label(label);
    if oname == op && state_effs.contains(hi_kernel::ast::effect_base(eff)) {
        Some(eff.to_string())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Kernel-Readmittable Unused Capability Stripping (`cap-strip`)
// ---------------------------------------------------------------------------

fn strip_unused_capabilities(md: &mut ModuleData) -> usize {
    // Identify functions referenced outside saturated direct calls (cannot safely change arity).
    let fn_arities: DetHashMap<String, usize> = md
        .decls
        .iter()
        .filter(|d| d.kind == "fn" && d.body.is_some())
        .map(|d| (d.name.clone(), d.params.len()))
        .collect();
    let mut non_direct: DetHashSet<String> = det_set();
    for d in &md.decls {
        if d.kind == "fn"
            && (d.name == "main"
                || d.has_modifier("pub")
                || d.has_modifier("export")
                || d.has_modifier("instance")
                || !d.attributes.is_empty())
        {
            non_direct.insert(d.name.clone());
        }
        if let Some(b) = d.body.as_deref() {
            collect_non_direct_fn_refs(b, &fn_arities, &mut non_direct);
        }
        for cl in &d.clauses {
            if let Some(b) = cl.body.as_deref() {
                collect_non_direct_fn_refs(b, &fn_arities, &mut non_direct);
            }
        }
        if let Some(m) = d.metric.as_deref() {
            collect_non_direct_fn_refs(m, &fn_arities, &mut non_direct);
        }
    }

    let mut strip: DetHashMap<String, DetHashSet<usize>> = det_map();
    let mut count = 0usize;
    for d in &mut md.decls {
        if d.kind != "fn" || d.body.is_none() || non_direct.contains(&d.name) {
            continue;
        }
        let body = d.body.as_deref().unwrap();
        let mut drop_idxs = det_set();
        for (j, p) in d.params.iter().enumerate() {
            let is_cap = p
                .ty
                .as_deref()
                .is_some_and(|t| unwrap_computation(t).kind == TermKind::Cap);
            if !is_cap {
                continue;
            }
            // Unique/linear capabilities must be consumed, so if unused it wouldn't pass linearity;
            // only strip unrestricted capabilities that are completely unreferenced in body, result,
            // metric, contracts, and subsequent parameter types.
            let used_in_body = mentions(body, &p.name);
            let used_in_result = d.result.as_deref().is_some_and(|r| mentions(r, &p.name));
            let used_in_metric = d.metric.as_deref().is_some_and(|m| mentions(m, &p.name));
            let used_in_other_params = d.params.iter().skip(j + 1).any(|op| {
                op.ty.as_deref().is_some_and(|t| mentions(t, &p.name))
            });
            let used_in_contracts = d.contracts.iter().any(|c| c.text.contains(&p.name));
            if !used_in_body
                && !used_in_result
                && !used_in_metric
                && !used_in_other_params
                && !used_in_contracts
            {
                drop_idxs.insert(j);
            }
        }
        if !drop_idxs.is_empty() {
            let mut kept = Vec::with_capacity(d.params.len() - drop_idxs.len());
            for (j, p) in d.params.iter().enumerate() {
                if !drop_idxs.contains(&j) {
                    kept.push(p.clone());
                }
            }
            count += drop_idxs.len();
            d.params = kept;
            strip.insert(d.name.clone(), drop_idxs);
        }
    }

    if strip.is_empty() {
        return 0;
    }

    for d in &mut md.decls {
        let mut bound: DetHashSet<String> = d.params.iter().map(|p| p.name.clone()).collect();
        if let Some(body) = d.body.as_deref_mut() {
            drop_stripped_call_args(body, &strip, &mut bound);
        }
        for cl in &mut d.clauses {
            if let Some(body) = cl.body.as_deref_mut() {
                let mut cbound = bound.clone();
                for pat in cl.patterns.iter().flatten() {
                    pattern_names(pat, &mut cbound);
                }
                drop_stripped_call_args(body, &strip, &mut cbound);
            }
        }
    }
    count
}

fn collect_non_direct_fn_refs(
    t: &Term,
    fn_arities: &DetHashMap<String, usize>,
    out: &mut DetHashSet<String>,
) {
    match t.kind {
        TermKind::Var => {
            if fn_arities.contains_key(&t.name) {
                out.insert(t.name.clone());
            }
            return;
        }
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let head = &t.args[0].name;
            if let Some(&arity) = fn_arities.get(head)
                && t.args.len() - 1 != arity
            {
                out.insert(head.clone());
            }
            for a in &t.args[1..] {
                collect_non_direct_fn_refs(a, fn_arities, out);
            }
            return;
        }
        _ => {}
    }
    for a in &t.args {
        collect_non_direct_fn_refs(a, fn_arities, out);
    }
    for cs in &t.cases {
        if let Some(b) = cs.body.as_deref() {
            collect_non_direct_fn_refs(b, fn_arities, out);
        }
    }
}

fn drop_stripped_call_args(
    t: &mut Term,
    strip: &DetHashMap<String, DetHashSet<usize>>,
    bound: &mut DetHashSet<String>,
) {
    if t.kind == TermKind::App
        && !t.args.is_empty()
        && t.args[0].kind == TermKind::Var
        && !bound.contains(&t.args[0].name)
        && let Some(drop) = strip.get(&t.args[0].name)
    {
        let mut new_args = Vec::with_capacity(t.args.len());
        for (i, mut a) in std::mem::take(&mut t.args).into_iter().enumerate() {
            if i > 0 && drop.contains(&(i - 1)) {
                continue;
            }
            drop_stripped_call_args(&mut a, strip, bound);
            new_args.push(a);
        }
        t.args = new_args;
        return;
    }
    if t.kind == TermKind::Let && !t.binds.is_empty() && t.args.len() == 2 {
        drop_stripped_call_args(&mut t.args[0], strip, bound);
        let inserted = bound.insert(t.binds[0].name.clone());
        drop_stripped_call_args(&mut t.args[1], strip, bound);
        if inserted {
            bound.remove(&t.binds[0].name);
        }
        return;
    }
    for a in &mut t.args {
        drop_stripped_call_args(a, strip, bound);
    }
    for cs in &mut t.cases {
        if let Some(b) = cs.body.as_deref_mut() {
            let mut cbound = bound.clone();
            if let Some(ref pat) = cs.pattern {
                pattern_names(pat, &mut cbound);
            }
            drop_stripped_call_args(b, strip, &mut cbound);
        }
    }
}

// ---------------------------------------------------------------------------
// Full Capability Erasure for Codegen (`erase_capabilities`)
// ---------------------------------------------------------------------------

fn strip_all_capabilities(md: &mut ModuleData) -> usize {
    let mut strip: DetHashMap<String, DetHashSet<usize>> = det_map();
    let mut cap_vars: Vec<DetHashSet<String>> = vec![det_set(); md.decls.len()];
    let mut count = 0usize;

    for (i, d) in md.decls.iter_mut().enumerate() {
        if d.kind != "fn" || d.body.is_none() {
            continue;
        }
        let mut kept = Vec::with_capacity(d.params.len());
        for (j, p) in d.params.iter().enumerate() {
            if p.ty
                .as_deref()
                .is_some_and(|t| unwrap_computation(t).kind == TermKind::Cap)
            {
                cap_vars[i].insert(p.name.clone());
                strip.entry(d.name.clone()).or_default().insert(j);
                count += 1;
            } else {
                kept.push(p.clone());
            }
        }
        if kept.len() != d.params.len() {
            d.params = kept;
        }
    }

    let mut local_decls: DetHashSet<String> = det_set();
    for d in &md.decls {
        local_decls.insert(d.name.clone());
        for c in &d.ctors {
            local_decls.insert(c.name.clone());
        }
    }

    for (i, d) in md.decls.iter_mut().enumerate() {
        if let Some(body) = d.body.as_deref_mut() {
            let mut bound: DetHashSet<String> = d.params.iter().map(|p| p.name.clone()).collect();
            strip_all_caps_in_term(body, &strip, &cap_vars[i], &local_decls, &mut bound);
        }
    }
    count
}

fn strip_all_caps_in_term(
    t: &mut Term,
    strip: &DetHashMap<String, DetHashSet<usize>>,
    caps: &DetHashSet<String>,
    local_decls: &DetHashSet<String>,
    bound: &mut DetHashSet<String>,
) {
    if t.kind == TermKind::Prim && is_authority_prim(&t.name) {
        if t.name == "consume"
            && t.ty
                .as_deref()
                .is_some_and(|ty| unwrap_computation(ty).kind != TermKind::Cap)
            && !t.args.is_empty()
        {
            let mut inner = t.args.remove(0);
            strip_all_caps_in_term(&mut inner, strip, caps, local_decls, bound);
            *t = inner;
            return;
        }
        *t = Term {
            kind: TermKind::Unit,
            span: t.span,
            ty: Some(Box::new(unit_type())),
            ..Term::default()
        };
        return;
    }

    if t.kind == TermKind::App && !t.args.is_empty() && t.args[0].kind == TermKind::Var {
        let name = t.args[0].name.clone();
        let drop = strip.get(&name);
        let is_builtin = !local_decls.contains(&name)
            && !bound.contains(&name)
            && builtin_type(&name).is_some();
        let is_imported = drop.is_none()
            && !caps.is_empty()
            && !local_decls.contains(&name)
            && !bound.contains(&name)
            && !is_builtin;
        let mut new_args = Vec::with_capacity(t.args.len());
        for (i, mut a) in std::mem::take(&mut t.args).into_iter().enumerate() {
            if i > 0
                && (drop.is_some_and(|d| d.contains(&(i - 1)))
                    || (is_imported && a.kind == TermKind::Var && caps.contains(&a.name)))
            {
                continue;
            }
            if i > 0 && is_builtin && a.kind == TermKind::Var && caps.contains(&a.name) {
                new_args.push(Term {
                    kind: TermKind::Unit,
                    span: a.span,
                    ty: Some(Box::new(unit_type())),
                    ..Term::default()
                });
                continue;
            }
            strip_all_caps_in_term(&mut a, strip, caps, local_decls, bound);
            new_args.push(a);
        }
        t.args = new_args;
        return;
    }

    if t.kind == TermKind::Let && !t.binds.is_empty() && t.args.len() == 2 {
        strip_all_caps_in_term(&mut t.args[0], strip, caps, local_decls, bound);
        let inserted = bound.insert(t.binds[0].name.clone());
        strip_all_caps_in_term(&mut t.args[1], strip, caps, local_decls, bound);
        if inserted {
            bound.remove(&t.binds[0].name);
        }
        return;
    }

    for a in &mut t.args {
        strip_all_caps_in_term(a, strip, caps, local_decls, bound);
    }
    for c in &mut t.cases {
        if let Some(b) = c.body.as_deref_mut() {
            strip_all_caps_in_term(b, strip, caps, local_decls, bound);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn bool_lit(v: bool, span: Span) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "bool".to_string(),
        text: if v { "true" } else { "false" }.to_string(),
        ty: Some(Box::new(bool_type())),
        span,
        ..Term::default()
    }
}

fn cond_formula(t: &Term) -> Option<Formula> {
    if t.kind != TermKind::Prim || t.args.len() != 2 {
        return None;
    }
    match t.name.as_str() {
        "∧" | "&&" => {
            let a = cond_formula(&t.args[0])?;
            let b = cond_formula(&t.args[1])?;
            return Some(conj(vec![a, b]));
        }
        "∨" | "||" => {
            let a = cond_formula(&t.args[0])?;
            let b = cond_formula(&t.args[1])?;
            return Some(disj(vec![a, b]));
        }
        _ => {}
    }
    let op = match t.name.as_str() {
        "==" | "=" | "≡" => CompOp::Eq,
        "!=" | "≠" => CompOp::Ne,
        "<" => CompOp::Lt,
        "<=" | "≤" => CompOp::Le,
        ">" => CompOp::Gt,
        ">=" | "≥" => CompOp::Ge,
        _ => return None,
    };
    let l = term_to_lin(&t.args[0])?;
    let r = term_to_lin(&t.args[1])?;
    Some(atom_f(l, op, r))
}

fn term_to_lin(t: &Term) -> Option<LinExpr> {
    match t.kind {
        TermKind::Var => Some(lin_atom(&t.name)),
        TermKind::Lit if t.name == "int" => parse_num(&t.text).ok().map(lin_const),
        TermKind::Cast if !t.args.is_empty() => term_to_lin(&t.args[0]),
        TermKind::Prim => match (t.name.as_str(), t.args.as_slice()) {
            ("+", [a, b]) => {
                let mut l = term_to_lin(a)?;
                add_lin_checked(&mut l, &term_to_lin(b)?, 1).ok()?;
                Some(l)
            }
            ("-", [a, b]) => {
                let mut l = term_to_lin(a)?;
                add_lin_checked(&mut l, &term_to_lin(b)?, -1).ok()?;
                Some(l)
            }
            ("*", [a, b]) => mul_lin(&term_to_lin(a)?, &term_to_lin(b)?).ok(),
            _ => None,
        },
        TermKind::App if !t.args.is_empty() => {
            if let Some((aname, rargs)) = array_call(t)
                && aname == "array_len"
                && !rargs.is_empty()
            {
                return Some(app_atom("len", &[term_to_lin(&rargs[0])?]));
            }
            if t.args.len() == 2
                && t.args[0].kind == TermKind::Var
                && t.args[0].name == "string_len"
                && t.args[1].kind == TermKind::Var
            {
                return Some(app_atom("string_len", &[lin_atom(&t.args[1].name)]));
            }
            None
        }
        _ => None,
    }
}

#[allow(dead_code)]
fn _keep_binding(_b: &Binding) {}
