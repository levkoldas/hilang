//! Bidirectional type checker, universe hierarchy, subsumption, `Prop`/`SProp`
//! large elimination, structure projections, Maranget pattern-match coverage,
//! Volpano-Smith-Irvine information-flow checking, and borrow-escape checks.

use hi_base::{DetHashMap, DetHashSet, Mult, det_map, det_set};

use crate::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, Binding, CompOp, CoreDiagnostic,
    DIV_UNCHECKED, Decl, Formula, Grade, KernelError, LinExpr, LogicOp, MOD_UNCHECKED,
    PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Row, Term, TermKind,
    alpha_equal, alpha_fresh, array_call, bool_type, con, ctor_signature, effect_label_name,
    erase_refinements, exn_label, int_type, is_builtin_type_name, is_nat_type, is_session_type,
    mentions, mmio_builtin, named_binder, operation_name, pair_type, pair_types, pattern_names,
    pattern_shape, pi_head, prim_result_type, prop_type, result_type_of, subst_term, type_base,
    type_sort, unit_type, unwrap_computation, value_base, var_term,
};
use crate::data_term::{
    DataInfo, cap_mismatch, cap_subsumes, check_cap_type, infer_authority_prim, is_authority_prim,
};
use crate::effects::{
    ATOMIC_ROW, check_row_bounds, grade_join, grade_seq, has_open_row, instantiate_effect,
    latent_grade, latent_row, row_includes, row_instantiation, row_subst, row_union, subst_rows,
};
use crate::formula::{
    add_lin_checked, atom_f, canon_formula, canon_text, formula_vars, is_bound_name, lin_atom,
    lin_const, mul_lin, parse_formula, parse_num,
};
use crate::nbe::{def_eq_in, whnf_type};
use crate::proofcheck::{PCtx, ProofEnv};
use crate::vcgen::{inst_preds, preds_of};
use crate::Ctx;

// ---------------------------------------------------------------------------
// Universes & Propositional Sorts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SortInfo {
    pub prop: bool,
    pub sprop: bool,
    pub level: u32,
}

impl SortInfo {
    pub fn is_prop(self) -> bool {
        self.prop || self.sprop
    }

    pub fn term(self) -> Term {
        if self.sprop {
            Term {
                kind: TermKind::SProp,
                ..Term::default()
            }
        } else if self.prop {
            prop_type()
        } else {
            type_sort(self.level)
        }
    }
}

pub fn sort_of_sort(t: &Term) -> Result<SortInfo, KernelError> {
    let b = type_base(t);
    match b.kind {
        TermKind::Type => Ok(SortInfo {
            prop: false,
            sprop: false,
            level: b.universe,
        }),
        TermKind::Prop => Ok(SortInfo {
            prop: true,
            sprop: false,
            level: 0,
        }),
        TermKind::SProp => Ok(SortInfo {
            prop: false,
            sprop: true,
            level: 0,
        }),
        TermKind::Con if b.name == "Prop" => Ok(SortInfo {
            prop: true,
            sprop: false,
            level: 0,
        }),
        TermKind::Con if b.name == "SProp" => Ok(SortInfo {
            prop: false,
            sprop: true,
            level: 0,
        }),
        _ => Err(KernelError::msg(format!("{b} is not a universe"))),
    }
}

pub fn ends_in_sprop(t: &Term) -> bool {
    let mut cur = unwrap_computation(t);
    while cur.kind == TermKind::Pi && !cur.args.is_empty() {
        cur = unwrap_computation(&cur.args[0]);
    }
    cur.kind == TermKind::SProp
}

pub fn sprop_type(ctx: &Ctx<'_>, ty: &Term) -> bool {
    let mut cur = whnf_type(ctx, unwrap_computation(ty));
    while cur.kind == TermKind::Pi && !cur.args.is_empty() {
        cur = whnf_type(ctx, unwrap_computation(&cur.args[0]));
    }
    match cur.kind {
        TermKind::Con => ctx
            .env
            .data
            .get(&cur.name)
            .is_some_and(|info| sort_of_sort(&info.sort).is_ok_and(|s| s.sprop)),
        TermKind::Var | TermKind::App => {
            let mut head = &cur;
            while head.kind == TermKind::App && !head.args.is_empty() {
                head = &head.args[0];
            }
            if head.kind != TermKind::Var {
                return false;
            }
            ctx.lookup(&head.name)
                .and_then(|b| b.ty.as_ref())
                .is_some_and(ends_in_sprop)
        }
        _ => false,
    }
}

/// Reports whether a family admits large elimination into `Type`.
/// - `SProp`: only empty families (`False`).
/// - `Prop`: only syntactic subsingletons (≤ 1 constructor, every field is a prop or occurs in indices).
/// - `Type u`: always.
pub fn large_elim(ctx: &Ctx<'_>, info: &DataInfo) -> bool {
    let Ok(s) = sort_of_sort(&info.sort) else {
        return true;
    };
    if !s.is_prop() {
        return true;
    }
    if s.sprop {
        return info.ctors.is_empty();
    }
    if info.ctors.len() > 1 {
        return false;
    }
    for cn in &info.ctors {
        let Some(ci) = ctx.env.ctor_info.get(cn) else {
            return false;
        };
        let mut ck = ctx.clone();
        for b in ci.params.iter().chain(&ci.locals) {
            ck = ck.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
        }
        for f in &ci.fields {
            let fs = f.ty.as_deref().and_then(|ft| infer_sort(&ck, ft).ok());
            ck = ck.bind(f.name.clone(), f.ty.as_deref().cloned(), f.mult);
            if fs.is_some_and(SortInfo::is_prop) {
                continue;
            }
            let in_index = info
                .indices
                .iter()
                .any(|&i| ci.result.args.get(i).is_some_and(|a| mentions(a, &f.name)));
            if !in_index {
                return false;
            }
        }
    }
    true
}

pub fn elim_sort(ctx: &Ctx<'_>, info: &DataInfo) -> Term {
    if large_elim(ctx, info) {
        type_sort(0)
    } else {
        sort_of_sort(&info.sort)
            .map(SortInfo::term)
            .unwrap_or_else(|_| prop_type())
    }
}

fn check_elimination(
    ctx: &Ctx<'_>,
    t: &Term,
    scrut_ty: &Term,
    result: &Term,
) -> Result<(), KernelError> {
    let st = whnf_type(ctx, unwrap_computation(scrut_ty));
    if st.kind != TermKind::Con {
        return Ok(());
    }
    let Some(info) = ctx.env.data.get(&st.name) else {
        return Ok(());
    };
    if large_elim(ctx, info) {
        return Ok(());
    }
    let r = unwrap_computation(result);
    if r.kind == TermKind::Con && r.name == "Never" {
        return Ok(());
    }
    let s = infer_sort(ctx, r)?;
    if s.is_prop() {
        return Ok(());
    }
    let ds = sort_of_sort(&info.sort)
        .map(SortInfo::term)
        .unwrap_or_else(|_| prop_type());
    Err(KernelError::type_err(
        t.span,
        format!(
            "a proof of {st} (in {ds}) cannot be eliminated into {r}, a Type: {} admits only elimination into propositions (large elimination needs a subsingleton family)",
            st.name
        ),
    ))
}

// ---------------------------------------------------------------------------
// Subsumption & Bidirectional Type Checking
// ---------------------------------------------------------------------------

pub fn check_type(ctx: &Ctx<'_>, t: &Term) -> Result<(), KernelError> {
    infer_sort(ctx, t).map(|_| ())
}

pub fn infer_sort(ctx: &Ctx<'_>, t: &Term) -> Result<SortInfo, KernelError> {
    let ty = infer(ctx, t)?;
    let w = whnf_type(ctx, unwrap_computation(&ty));
    sort_of_sort(&w).map_err(|_| {
        KernelError::type_err(t.span, format!("{t} is not a type (its type is {ty})"))
    })
}

pub fn base_compatible(ctx: &Ctx<'_>, got: &Term, want: &Term) -> bool {
    let g = unwrap_computation(got);
    let w = unwrap_computation(want);
    if g.kind == TermKind::Con && g.name == "Never" {
        return true;
    }
    if def_eq_in(ctx, g, w) || sub_arrow(ctx, g, w) {
        return true;
    }
    let wg = whnf_type(ctx, g);
    let ww = whnf_type(ctx, w);
    if wg.kind == TermKind::Cap && ww.kind == TermKind::Cap {
        return cap_subsumes(ctx, &wg, &ww);
    }
    // View<T> is compatible with T when read inside a borrow (borrow-escape rejects return)
    if wg.kind == TermKind::Con
        && wg.name == "View"
        && wg.args.len() == 1
        && base_compatible(ctx, &wg.args[0], &ww)
    {
        return true;
    }
    // Refinement types and Nat/Int share their value base; VCs verify the predicates.
    let eg = erase_refinements(g);
    let ew = erase_refinements(w);
    if def_eq_in(ctx, eg, ew) {
        return true;
    }
    let vg = value_base(g);
    let vw = value_base(w);
    def_eq_in(ctx, &vg, &vw)
}

pub fn subsumes(ctx: &Ctx<'_>, got: &Term, want: &Term) -> bool {
    if base_compatible(ctx, got, want) {
        return true;
    }
    let g = whnf_type(ctx, unwrap_computation(got));
    let w = whnf_type(ctx, unwrap_computation(want));
    g.kind == TermKind::Type && w.kind == TermKind::Type && g.universe <= w.universe
}

pub fn sub_arrow(ctx: &Ctx<'_>, got: &Term, want: &Term) -> bool {
    let g = whnf_type(ctx, unwrap_computation(got));
    let w = whnf_type(ctx, unwrap_computation(want));
    let (Some((gb, mut gr)), Some((wb, mut wr))) = (pi_head(&g), pi_head(&w)) else {
        return false;
    };
    if gb.mult != wb.mult || gb.implicit != wb.implicit || gb.instance != wb.instance {
        return false;
    }
    let (Some(gbt), Some(wbt)) = (gb.ty.as_deref(), wb.ty.as_deref()) else {
        return false;
    };
    if !row_includes(&latent_row(&w), &latent_row(&g)) || !within_type(ctx, wbt, gbt) {
        return false;
    }
    let mut name = wb.name.clone();
    if gb.name != wb.name {
        let base = if named_binder(&wb.name) {
            wb.name.as_str()
        } else {
            gb.name.as_str()
        };
        if named_binder(base) {
            name = alpha_fresh(base, &g, &w);
            if named_binder(&gb.name) {
                gr = subst_term(&gr, &gb.name, &var_term(&name));
            }
            if named_binder(&wb.name) {
                wr = subst_term(&wr, &wb.name, &var_term(&name));
            }
        }
    }
    let inner = if named_binder(&name) {
        ctx.bind(name, Some(wbt.clone()), wb.mult)
    } else {
        ctx.clone()
    };
    within_type(&inner, &gr, &wr)
}

fn within_type(ctx: &Ctx<'_>, got: &Term, want: &Term) -> bool {
    def_eq_in(ctx, got, want) || sub_arrow(ctx, got, want)
}

fn mismatch_err(ctx: &Ctx<'_>, t: &Term, got: &Term, want: &Term) -> KernelError {
    let g = whnf_type(ctx, unwrap_computation(got));
    let w = whnf_type(ctx, unwrap_computation(want));
    if g.kind == TermKind::Type && w.kind == TermKind::Type {
        return KernelError::type_err(
            t.span,
            format!("universe inconsistency: {t} has type {g}, which is not contained in {w}"),
        );
    }
    if g.kind == TermKind::Cap && w.kind == TermKind::Cap {
        return KernelError::type_err(t.span, format!("{t}: {}", cap_mismatch(ctx, &g, &w)));
    }
    KernelError::type_err(
        t.span,
        format!(
            "expected {} but found {}",
            unwrap_computation(want),
            unwrap_computation(got)
        ),
    )
}

pub fn branch_join(ctx: &Ctx<'_>, a: &Term, b: &Term) -> Result<Term, KernelError> {
    let is_never = |t: &Term| {
        let u = unwrap_computation(t);
        u.kind == TermKind::Con && u.name == "Never"
    };
    if is_never(a) {
        return Ok(b.clone());
    }
    if is_never(b) {
        return Ok(a.clone());
    }
    if def_eq_in(ctx, unwrap_computation(a), unwrap_computation(b)) {
        return Ok(a.clone());
    }
    let ea = erase_refinements(a);
    let eb = erase_refinements(b);
    if def_eq_in(ctx, ea, eb) {
        return Ok(ea.clone());
    }
    let va = value_base(a);
    let vb = value_base(b);
    if def_eq_in(ctx, &va, &vb) {
        return Ok(va);
    }
    Err(KernelError::msg(format!(
        "branches have different types: {a} and {b}"
    )))
}

/// Checks `t` against optional expected type `want` (synthesis when `None`).
pub fn check(ctx: &Ctx<'_>, t: &Term, want: Option<&Term>) -> Result<Term, KernelError> {
    let Some(want) = want else {
        return infer(ctx, t);
    };
    let w = unwrap_computation(want);
    match t.kind {
        TermKind::Lam => {
            let pi = whnf_type(ctx, w);
            if pi.kind == TermKind::Pi {
                return check_lam(ctx, t, &pi);
            }
        }
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            let inner = bind_let(ctx, t)?;
            check(&inner, &t.args[1], Some(w))?;
            return Ok(w.clone());
        }
        TermKind::If if t.args.len() == 3 => {
            check(ctx, &t.args[0], Some(&bool_type()))?;
            check(ctx, &t.args[1], Some(w))?;
            check(ctx, &t.args[2], Some(w))?;
            return Ok(w.clone());
        }
        TermKind::Match if !t.args.is_empty() => {
            return check_match(ctx, t, w);
        }
        TermKind::Inl | TermKind::Inr if !t.args.is_empty() => {
            let sum = whnf_type(ctx, w);
            if sum.kind == TermKind::Sum && sum.args.len() == 2 {
                let idx = usize::from(t.kind == TermKind::Inr);
                check(ctx, &t.args[0], Some(&sum.args[idx]))?;
                return Ok(w.clone());
            }
        }
        TermKind::Prod if t.args.len() == 2 => {
            let sigma = whnf_type(ctx, w);
            if sigma.kind == TermKind::Sigma {
                let (first, _) = pair_types(&sigma, None)
                    .ok_or_else(|| KernelError::type_err(t.span, format!("malformed Σ type {sigma}")))?;
                check(ctx, &t.args[0], Some(&first))?;
                let (_, second) = pair_types(&sigma, Some(&t.args[0])).unwrap();
                check(ctx, &t.args[1], Some(&second))?;
                return Ok(w.clone());
            }
        }
        TermKind::Perform if t.name == "throw" && ctx.env.find_operation("throw").is_none() => {
            infer(ctx, t)?;
            return Ok(w.clone());
        }
        _ => {}
    }
    let got = infer(ctx, t)?;
    if !subsumes(ctx, &got, want) {
        return Err(mismatch_err(ctx, t, &got, want));
    }
    Ok(unwrap_computation(&got).clone())
}

fn check_lam(ctx: &Ctx<'_>, t: &Term, pi: &Term) -> Result<Term, KernelError> {
    let mut inner = ctx.clone();
    let mut cur = pi.clone();
    for b in &t.binds {
        cur = whnf_type(&inner, &cur);
        let Some((pb, mut next)) = pi_head(&cur) else {
            return Err(KernelError::type_err(
                t.span,
                format!("λ has more binders than {pi} has arguments"),
            ));
        };
        let pbt = pb.ty.as_deref().ok_or_else(|| {
            KernelError::type_err(t.span, format!("Π binder {} has no type", pb.name))
        })?;
        if let Some(bt) = b.ty.as_deref()
            && !def_eq_in(&inner, bt, pbt)
        {
            return Err(KernelError::type_err(
                t.span,
                format!("λ binder {} has type {bt}, expected {pbt}", b.name),
            ));
        }
        if b.mult != pb.mult {
            return Err(KernelError::type_err(
                t.span,
                format!(
                    "λ binder {} has multiplicity {}, expected {}",
                    b.name, b.mult, pb.mult
                ),
            ));
        }
        inner = inner.bind(b.name.clone(), Some(pbt.clone()), b.mult);
        if named_binder(&pb.name) && pb.name != b.name {
            next = subst_term(&next, &pb.name, &var_term(&b.name));
        }
        cur = next;
    }
    let body = t
        .args
        .first()
        .ok_or_else(|| KernelError::type_err(t.span, "lambda missing body"))?;
    check(&inner, body, Some(&cur))?;
    Ok(pi.clone())
}

pub fn bind_let<'a>(ctx: &Ctx<'a>, t: &Term) -> Result<Ctx<'a>, KernelError> {
    let b = &t.binds[0];
    let ty = check(ctx, &t.args[0], b.ty.as_deref())?;
    let bound_ty = b.ty.as_deref().cloned().unwrap_or(ty);
    Ok(ctx.define(b.name.clone(), Some(bound_ty), t.args[0].clone(), b.mult))
}

fn check_match(ctx: &Ctx<'_>, t: &Term, want: &Term) -> Result<Term, KernelError> {
    let scrut_ty = infer(ctx, &t.args[0])?;
    check_elimination(ctx, t, &scrut_ty, want)?;
    for c in &t.cases {
        let (inner, absurd) =
            pattern_context(ctx, c.pattern.as_ref(), unwrap_computation(&scrut_ty), Some(&t.args[0]))?;
        if absurd {
            continue;
        }
        if let Some(body) = c.body.as_deref() {
            check(&inner, body, Some(want))?;
        }
    }
    Ok(want.clone())
}

/// Computes the arm's context and whether a constructor pattern is absurd given `scrut_ty`.
pub fn pattern_context<'a>(
    ctx: &Ctx<'a>,
    p: Option<&Pattern>,
    scrut_ty: &Term,
    scrut: Option<&Term>,
) -> Result<(Ctx<'a>, bool), KernelError> {
    let Some(p) = p else {
        return Ok((ctx.clone(), false));
    };
    match p.kind {
        PatternKind::Var => Ok((
            ctx.bind(p.name.clone(), Some(scrut_ty.clone()), Mult::Unrestricted),
            false,
        )),
        PatternKind::Wildcard | PatternKind::Literal => Ok((ctx.clone(), false)),
        PatternKind::Ctor => {
            let Some(ci) = ctx.env.ctor_info.get(&p.name) else {
                if p.args.is_empty() && matches!(p.name.as_str(), "()" | "Unit" | "true" | "false")
                {
                    return Ok((ctx.clone(), false));
                }
                return Err(KernelError::type_err(
                    p.span,
                    format!("unknown constructor {} in pattern", p.name),
                ));
            };
            let st = whnf_type(ctx, scrut_ty);
            let Some(info) = ctx.env.data.get(&ci.data_name) else {
                return Ok((ctx.clone(), false));
            };
            // Check family match and build parameter/local/field substitutions.
            if st.kind == TermKind::Con && st.name != info.name {
                return Err(KernelError::type_err(
                    p.span,
                    format!("constructor {} does not build {}", p.name, st),
                ));
            }
            let mut inner = ctx.clone();
            let mut sub: Vec<(String, Term)> = Vec::new();
            if st.kind == TermKind::Con && st.args.len() == info.tele.len() {
                for (j, &pos) in info.params.iter().enumerate() {
                    if let Some(pb) = ci.params.get(j) {
                        sub.push((pb.name.clone(), st.args[pos].clone()));
                    }
                }
            }
            let apply_sub = |mut ty: Term, sub: &[(String, Term)]| -> Term {
                for (k, v) in sub {
                    ty = subst_term(&ty, k, v);
                }
                ty
            };
            // Bind index variables (implicit pattern args)
            let impl_n = p.implicit.min(p.args.len());
            for (i, lb) in ci.locals.iter().enumerate() {
                let lt = lb
                    .ty
                    .as_deref()
                    .map(|ty| apply_sub(ty.clone(), &sub))
                    .unwrap_or_else(unit_type);
                let name = p
                    .args
                    .get(i)
                    .filter(|a| a.kind == PatternKind::Var && !a.name.is_empty())
                    .map(|a| a.name.clone())
                    .unwrap_or_else(|| lb.name.clone());
                if name != lb.name {
                    sub.push((lb.name.clone(), var_term(&name)));
                }
                inner = inner.bind(name, Some(lt), Mult::Erased);
            }
            // Check index compatibility (absurdity) & record index definitions
            let mut absurd = false;
            if st.kind == TermKind::Con && st.args.len() == info.tele.len() {
                for &idx_pos in &info.indices {
                    let want_idx = &st.args[idx_pos];
                    let Some(raw_ctor_idx) = ci.result.args.get(idx_pos) else {
                        continue;
                    };
                    let ctor_idx = apply_sub(raw_ctor_idx.clone(), &sub);
                    let w_nf = whnf_type(&inner, want_idx);
                    let c_nf = whnf_type(&inner, &ctor_idx);
                    if distinct_heads(&w_nf, &c_nf) || index_mismatch_absurd(&inner, &w_nf, &c_nf) {
                        absurd = true;
                    } else {
                        let (c_peeled, w_peeled) = peel_offsets(&c_nf, &w_nf);
                        if c_peeled.kind == TermKind::Var && inner.lookup(&c_peeled.name).is_some() {
                            inner = inner.define(
                                c_peeled.name.clone(),
                                None,
                                w_peeled.clone(),
                                Mult::Erased,
                            );
                        } else if w_peeled.kind == TermKind::Var
                            && inner.lookup(&w_peeled.name).is_some()
                        {
                            inner = inner.define(
                                w_peeled.name.clone(),
                                None,
                                c_peeled.clone(),
                                Mult::Erased,
                            );
                        }
                    }
                }
            }
            if absurd {
                return Ok((inner, true));
            }
            // Bind fields and recurse into nested sub-patterns
            let field_pats = &p.args[impl_n..];
            for (i, fb) in ci.fields.iter().enumerate() {
                let ft = fb
                    .ty
                    .as_deref()
                    .map(|ty| apply_sub(ty.clone(), &sub))
                    .unwrap_or_else(unit_type);
                let Some(ap) = field_pats.get(i) else {
                    break;
                };
                match ap.kind {
                    PatternKind::Var => {
                        if named_binder(&fb.name) && fb.name != ap.name {
                            sub.push((fb.name.clone(), var_term(&ap.name)));
                        }
                        inner = inner.bind(ap.name.clone(), Some(ft), fb.mult);
                    }
                    PatternKind::Wildcard => {}
                    _ => {
                        let (next, sub_absurd) = pattern_context(&inner, Some(ap), &ft, None)?;
                        if sub_absurd {
                            return Ok((next, true));
                        }
                        inner = next;
                    }
                }
            }
            // Dependent scrutinee refinement
            if let Some(sc) = scrut
                && sc.kind == TermKind::Var
                && inner.lookup(&sc.name).is_some()
                && p.args.iter().all(|a| a.kind == PatternKind::Var && a.name != sc.name)
                && has_dependent_fields(&ci.fields)
                && st.kind == TermKind::Con
                && st.args.len() == info.tele.len()
            {
                let mut args = vec![var_term(&p.name)];
                for &pos in &info.params {
                    args.push(st.args[pos].clone());
                }
                for a in &p.args {
                    args.push(var_term(&a.name));
                }
                let val = Term {
                    kind: TermKind::App,
                    args,
                    ..Term::default()
                };
                inner = inner.define(sc.name.clone(), Some(scrut_ty.clone()), val, Mult::Unrestricted);
            }
            Ok((inner, false))
        }
        PatternKind::Inl | PatternKind::Inr | PatternKind::Tuple => {
            let st = whnf_type(ctx, scrut_ty);
            let (parts, subs): (Vec<Term>, Vec<Option<Term>>) =
                if st.kind == TermKind::Sum && st.args.len() == 2 && p.kind != PatternKind::Tuple && p.args.len() == 1 {
                    let idx = usize::from(p.kind == PatternKind::Inr);
                    (vec![st.args[idx].clone()], vec![None])
                } else if st.kind == TermKind::Sigma && p.kind == PatternKind::Tuple && p.args.len() == 2 {
                    let subs = match scrut {
                        Some(sc) => vec![
                            Some(Term {
                                kind: TermKind::Proj,
                                value: 1,
                                args: vec![sc.clone()],
                                ..Term::default()
                            }),
                            Some(Term {
                                kind: TermKind::Proj,
                                value: 2,
                                args: vec![sc.clone()],
                                ..Term::default()
                            }),
                        ],
                        None => vec![None, None],
                    };
                    let fst = if p.args[0].kind == PatternKind::Var && !p.args[0].name.is_empty() {
                        Some(var_term(&p.args[0].name))
                    } else {
                        subs[0].clone()
                    };
                    let (first, second) = pair_types(&st, fst.as_ref()).ok_or_else(|| {
                        KernelError::type_err(p.span, format!("malformed Σ type {st}"))
                    })?;
                    (vec![first, second], subs)
                } else {
                    return Err(KernelError::type_err(
                        p.span,
                        format!(
                            "pattern {} does not match a value of type {scrut_ty}",
                            pattern_shape(Some(p))
                        ),
                    ));
                };
            let mut inner = ctx.clone();
            for ((a, pt), sub_s) in p.args.iter().zip(&parts).zip(&subs) {
                let (next, absurd) = pattern_context(&inner, Some(a), pt, sub_s.as_ref())?;
                if absurd {
                    return Ok((next, true));
                }
                inner = next;
            }
            Ok((inner, false))
        }
    }
}

fn has_dependent_fields(fields: &[Binding]) -> bool {
    for (j, f) in fields.iter().enumerate() {
        let Some(ft) = f.ty.as_deref() else { continue };
        for g in &fields[..j] {
            if named_binder(&g.name) && mentions(ft, &g.name) {
                return true;
            }
        }
    }
    false
}

fn peel_offsets<'a>(mut a: &'a Term, mut b: &'a Term) -> (&'a Term, &'a Term) {
    while a.kind == TermKind::Prim
        && b.kind == TermKind::Prim
        && a.name == "+"
        && b.name == "+"
        && a.args.len() == 2
        && b.args.len() == 2
        && a.args[1].kind == TermKind::Lit
        && b.args[1].kind == TermKind::Lit
        && a.args[1].text == b.args[1].text
    {
        a = &a.args[0];
        b = &b.args[0];
    }
    (a, b)
}

fn distinct_heads(a: &Term, b: &Term) -> bool {
    match (a.kind, b.kind) {
        (TermKind::Lit, TermKind::Lit) => a.text != b.text,
        (TermKind::Con, TermKind::Con) => a.name != b.name,
        (TermKind::Var, TermKind::Var) => false,
        (TermKind::App, TermKind::App) => {
            if let (Some(ha), Some(hb)) = (a.args.first(), b.args.first())
                && ha.kind == TermKind::Var
                && hb.kind == TermKind::Var
                && ha.name != hb.name
            {
                return true;
            }
            false
        }
        (TermKind::Lit, TermKind::Prim) | (TermKind::Prim, TermKind::Lit) => {
            // e.g. 0 vs n + 1 where n is Nat (conservative: only reject exact literal mismatch)
            false
        }
        _ => false,
    }
}

fn term_to_index_lin(t: &Term) -> Option<LinExpr> {
    match t.kind {
        TermKind::Var => Some(lin_atom(&t.name)),
        TermKind::Lit => {
            if t.name == "bool" {
                Some(lin_const(if t.text == "true" { 1 } else { 0 }))
            } else {
                parse_num(&t.text).ok().map(lin_const)
            }
        }
        TermKind::Prim if t.args.len() == 2 => {
            let mut a = term_to_index_lin(&t.args[0])?;
            let b = term_to_index_lin(&t.args[1])?;
            match t.name.as_str() {
                "+" | "add" => {
                    add_lin_checked(&mut a, &b, 1).ok()?;
                    Some(a)
                }
                "-" | "sub" => {
                    add_lin_checked(&mut a, &b, -1).ok()?;
                    Some(a)
                }
                "*" | "mul" => mul_lin(&a, &b).ok(),
                _ => None,
            }
        }
        _ => None,
    }
}

fn index_mismatch_absurd(ctx: &Ctx<'_>, w_nf: &Term, c_nf: &Term) -> bool {
    let (Some(wl), Some(cl)) = (term_to_index_lin(w_nf), term_to_index_lin(c_nf)) else {
        return false;
    };
    let mut nonneg = det_set();
    let mut hyps = Vec::new();
    let mut seen = det_set();
    for b in ctx.locals.iter().rev() {
        if !seen.insert(b.name.as_str()) {
            continue;
        }
        if let Some(ty) = b.ty.as_ref() {
            if is_nat_type(ty) {
                nonneg.insert(b.name.clone());
                let f = format!("{} ≥ 0", b.name);
                if !hyps.contains(&f) {
                    hyps.push(f);
                }
            }
            if let Ok(fs) = inst_preds(&preds_of(ty), &lin_atom(&b.name), &det_map()) {
                for f in fs {
                    if let Ok(text) = canon_text(&f)
                        && !hyps.contains(&text)
                    {
                        hyps.push(text);
                    }
                }
            }
        }
    }
    // Structural check: w_lin - c_lin = k + sum(c_i * v_i) with k > 0 and all c_i > 0, v_i >= 0
    // (or symmetrically k < 0 and all c_i < 0, v_i >= 0) cannot be 0.
    let mut diff = wl.clone();
    if add_lin_checked(&mut diff, &cl, -1).is_ok() {
        if diff.coeff.is_empty() && diff.const_val != 0 {
            return true;
        }
        if diff.const_val > 0
            && diff
                .coeff
                .iter()
                .all(|(v, &c)| c > 0 && nonneg.contains(v))
        {
            return true;
        }
        if diff.const_val < 0
            && diff
                .coeff
                .iter()
                .all(|(v, &c)| c < 0 && nonneg.contains(v))
        {
            return true;
        }
    }
    if let Ok(goal) = canon_text(&atom_f(wl, CompOp::Ne, cl))
        && ctx.env.oracle.proves(&goal, &hyps)
    {
        return true;
    }
    false
}

/// Synthesizes the type of `t`.
pub fn infer(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    match t.kind {
        TermKind::Var => {
            if let Some(b) = ctx.lookup(&t.name) {
                return b.ty.clone().ok_or_else(|| {
                    KernelError::type_err(t.span, format!("variable {} has no type", t.name))
                });
            }
            if let Some(g) = ctx.env.global_type(&t.name) {
                return Ok(g);
            }
            if is_builtin_type_name(&t.name) {
                return Ok(type_sort(0));
            }
            Err(KernelError::type_err(
                t.span,
                format!("unbound variable {}", t.name),
            ))
        }
        TermKind::Lit => Ok(match t.name.as_str() {
            "string" => con("String"),
            "char" => con("Char"),
            "bool" => bool_type(),
            "float" => con("Float"),
            _ => int_type(),
        }),
        TermKind::Unit => Ok(unit_type()),
        TermKind::Type => Ok(type_sort(t.universe + 1)),
        TermKind::Prop | TermKind::SProp => Ok(type_sort(0)),
        TermKind::Pi | TermKind::Sigma => {
            let body = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, format!("missing body in {}", t.kind)))?;
            let mut inner = ctx.clone();
            let mut level = 0u32;
            for b in &t.binds {
                let bt = b.ty.as_deref().ok_or_else(|| {
                    KernelError::type_err(t.span, format!("binder {} missing type", b.name))
                })?;
                let s = infer_sort(&inner, bt)?;
                level = level.max(s.level);
                inner = inner.bind(b.name.clone(), Some(bt.clone()), b.mult);
            }
            let s = infer_sort(&inner, body)?;
            if t.kind == TermKind::Pi && s.is_prop() {
                return Ok(s.term()); // impredicative Prop / SProp
            }
            Ok(type_sort(level.max(s.level)))
        }
        TermKind::Refine => {
            let base = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "refinement missing base type"))?;
            let s = infer_sort(ctx, base)?;
            let f = t
                .formula
                .as_ref()
                .ok_or_else(|| KernelError::type_err(t.span, "refinement missing predicate"))?;
            let pred_ctx = if !t.name.is_empty() {
                ctx.bind(t.name.clone(), Some(base.clone()), Mult::Unrestricted)
            } else {
                ctx.clone()
            };
            check_formula(&pred_ctx, f)?;
            Ok(s.term())
        }
        TermKind::Con => infer_type_con(ctx, t),
        TermKind::Sum => {
            let mut level = 0u32;
            for a in &t.args {
                let s = infer_sort(ctx, a)?;
                level = level.max(s.level);
            }
            Ok(type_sort(level))
        }
        TermKind::Computation | TermKind::GradeAnn | TermKind::Mult => {
            let a = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "missing type operand"))?;
            Ok(infer_sort(ctx, a)?.term())
        }
        TermKind::Cap => {
            check_cap_type(ctx, t)?;
            Ok(type_sort(0))
        }
        TermKind::Grade | TermKind::Row | TermKind::Sess => Ok(type_sort(0)),
        TermKind::Lam => {
            if t.binds.is_empty() || t.args.is_empty() {
                return Err(KernelError::type_err(
                    t.span,
                    "lambda missing binder or body",
                ));
            }
            let mut inner = ctx.clone();
            for b in &t.binds {
                let bt = b.ty.as_deref().ok_or_else(|| {
                    KernelError::type_err(t.span, format!("λ binder {} needs a type", b.name))
                })?;
                check_type(&inner, bt)?;
                inner = inner.bind(b.name.clone(), Some(bt.clone()), b.mult);
            }
            let body = infer(&inner, &t.args[0])?;
            Ok(Term {
                kind: TermKind::Pi,
                binds: t.binds.clone(),
                args: vec![unwrap_computation(&body).clone()],
                effect: t.effect.clone(),
                grade: t.grade.clone(),
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            })
        }
        TermKind::App => infer_app(ctx, t),
        TermKind::Let => {
            if t.args.len() < 2 || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed let"));
            }
            let inner = bind_let(ctx, t)?;
            infer(&inner, &t.args[1])
        }
        TermKind::If => {
            if t.args.len() != 3 {
                return Err(KernelError::type_err(t.span, "malformed if"));
            }
            check(ctx, &t.args[0], Some(&bool_type()))?;
            let a = infer(ctx, &t.args[1])?;
            let b = infer(ctx, &t.args[2])?;
            let mut out = branch_join(ctx, &a, &b).map_err(|e| KernelError::type_err(t.span, e.to_string()))?;
            out.effect = row_union(&t.args[1].effect, &t.args[2].effect);
            out.grade = grade_join(&t.args[1].grade, &t.args[2].grade);
            Ok(out)
        }
        TermKind::Match => {
            let scrut = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "match missing scrutinee"))?;
            let scrut_ty = infer(ctx, scrut)?;
            let mut first: Option<Term> = None;
            let mut row = Row::empty();
            let mut grade = Grade::default();
            for c in &t.cases {
                let (inner, absurd) =
                    pattern_context(ctx, c.pattern.as_ref(), unwrap_computation(&scrut_ty), Some(scrut))?;
                if absurd {
                    continue;
                }
                let Some(body) = c.body.as_deref() else {
                    continue;
                };
                let ty = infer(&inner, body)?;
                first = match first {
                    None => Some(ty),
                    Some(prev) => Some(branch_join(&inner, &prev, &ty).map_err(|e| {
                        KernelError::type_err(c.span, format!("{e} (annotate the match's type)"))
                    })?),
                };
                row = row_union(&row, &body.effect);
                grade = grade_join(&grade, &body.grade);
            }
            let mut out = first.unwrap_or_else(|| con("Never"));
            check_elimination(ctx, t, &scrut_ty, &out)?;
            out.effect = row;
            out.grade = grade;
            Ok(out)
        }
        TermKind::Prod => {
            if t.args.len() != 2 {
                return Err(KernelError::type_err(
                    t.span,
                    format!("a pair has two components, not {}", t.args.len()),
                ));
            }
            let first = infer(ctx, &t.args[0])?;
            let second = infer(ctx, &t.args[1])?;
            Ok(pair_type(
                unwrap_computation(&first).clone(),
                unwrap_computation(&second).clone(),
            ))
        }
        TermKind::Proj => {
            if t.args.len() != 1 || (t.value != 1 && t.value != 2) {
                return Err(KernelError::type_err(
                    t.span,
                    "a projection takes component 1 or 2 of a pair",
                ));
            }
            let ty = infer(ctx, &t.args[0])?;
            let w = whnf_type(ctx, unwrap_computation(&ty));
            let fst_proj = Term {
                kind: TermKind::Proj,
                value: 1,
                args: t.args.clone(),
                ..Term::default()
            };
            let (first, second) = pair_types(&w, Some(&fst_proj)).ok_or_else(|| {
                KernelError::type_err(t.span, format!("cannot project {w}, which is not a Σ type"))
            })?;
            Ok(if t.value == 1 { first } else { second })
        }
        TermKind::Perform => infer_perform(ctx, t),
        TermKind::Handle => {
            let body_term = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "handler missing body"))?;
            let body = infer(ctx, body_term)?;
            let h_arg = t
                .args
                .get(1)
                .ok_or_else(|| KernelError::type_err(t.span, "handle missing handler"))?;
            let (h_ref, h_params): (&Term, &[Term]) =
                if h_arg.kind == TermKind::App && !h_arg.args.is_empty() {
                    (&h_arg.args[0], &h_arg.args[1..])
                } else {
                    (h_arg, &[])
                };
            if h_ref.kind != TermKind::Var {
                return Err(KernelError::type_err(
                    h_arg.span,
                    "handle expects a handler name",
                ));
            }
            if let Some(h_decl) = ctx.env.handlers.get(&h_ref.name) {
                if h_params.len() != h_decl.params.len() {
                    return Err(KernelError::type_err(
                        h_arg.span,
                        format!(
                            "handler {} takes {} parameters, given {}",
                            h_decl.name,
                            h_decl.params.len(),
                            h_params.len()
                        ),
                    ));
                }
                for (arg, param) in h_params.iter().zip(&h_decl.params) {
                    check(ctx, arg, param.ty.as_deref())?;
                }
                if let Some(hres) = h_decl.result.as_deref() {
                    let got = unwrap_computation(&body);
                    if !subsumes(ctx, got, hres) {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "handle: body has type {got} but handler {} answers {hres}",
                                h_decl.name
                            ),
                        ));
                    }
                    return Ok(hres.clone());
                }
                return Ok(body);
            }
            if !ctx.env.globals.contains_key(&h_ref.name) {
                return Err(KernelError::type_err(
                    t.span,
                    format!("unknown handler {}", h_ref.name),
                ));
            }
            Err(KernelError::type_err(
                t.span,
                format!("{} is not a handler", h_ref.name),
            ))
        }
        TermKind::Resume => {
            if t.args.is_empty() {
                return Err(KernelError::type_err(t.span, "resume missing argument"));
            }
            let b = ctx.lookup("k").ok_or_else(|| {
                KernelError::type_err(
                    t.span,
                    "resume used outside a handler clause (continuation k is not bound)",
                )
            })?;
            let bt = b.ty.as_ref().ok_or_else(|| {
                KernelError::type_err(t.span, "continuation k has no type")
            })?;
            let ty = unwrap_computation(bt);
            if ty.kind != TermKind::Pi || ty.args.is_empty() || ty.binds.is_empty() {
                return Err(KernelError::type_err(
                    t.span,
                    format!("continuation k has non-function type {bt}"),
                ));
            }
            if t.args.len() > ty.binds.len() {
                return Err(KernelError::type_err(
                    t.span,
                    format!(
                        "resume passes {} values; the continuation takes {}",
                        t.args.len(),
                        ty.binds.len()
                    ),
                ));
            }
            for (a, kb) in t.args.iter().zip(&ty.binds) {
                check(ctx, a, kb.ty.as_deref())?;
            }
            Ok(ty.args[0].clone())
        }
        TermKind::NewRegion => {
            if t.args.len() != 1 || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed region"));
            }
            let inner = ctx.bind(t.binds[0].name.clone(), Some(con("Region")), Mult::Linear);
            infer(&inner, &t.args[0])
        }
        TermKind::Reset | TermKind::Drop => {
            if t.kind == TermKind::Drop {
                if t.args.len() != 1 {
                    return Err(KernelError::type_err(t.span, "drop missing argument"));
                }
                infer(ctx, &t.args[0])?;
            }
            Ok(unit_type())
        }
        TermKind::Borrow => {
            if t.args.len() != 1 || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed borrow"));
            }
            let name = &t.binds[0].name;
            let orig = ctx.lookup(name).ok_or_else(|| {
                KernelError::type_err(
                    t.span,
                    format!("borrow of {name}, which is not a variable in scope"),
                )
            })?;
            let mut view = con("View");
            if let Some(ot) = &orig.ty {
                view.args.push(ot.clone());
            }
            let inner = ctx.bind(name.clone(), Some(view), Mult::Unrestricted);
            let ty = infer(&inner, &t.args[0])?;
            check_borrow_escape(ctx, t, &ty)?;
            Ok(ty)
        }
        TermKind::Proof => {
            if let Some(p) = t.proof.as_deref() {
                let goal = if p.goal.trim().is_empty() {
                    Formula::true_f()
                } else {
                    canon_formula(&parse_formula(&p.goal).map_err(|e| {
                        KernelError::type_err(t.span, e.to_string())
                    })?)?
                };
                let penv = ProofEnv::new(ctx.env);
                penv.check(p, &goal, &PCtx::default(), 0)
                    .map_err(|e| KernelError::type_err(t.span, e.to_string()))?;
            }
            Ok(prop_type())
        }
        TermKind::Assume => {
            let f = t.formula.as_ref().ok_or_else(|| {
                KernelError::type_err(t.span, "assume missing formula")
            })?;
            check_formula(ctx, f).map_err(|e| KernelError::type_err(t.span, e.to_string()))?;
            Ok(prop_type())
        }
        TermKind::Cast => {
            if t.args.len() != 2 {
                return Err(KernelError::type_err(
                    t.span,
                    "cast needs a term and a type",
                ));
            }
            check_type(ctx, &t.args[1])?;
            check(ctx, &t.args[0], Some(&t.args[1]))?;
            Ok(t.args[1].clone())
        }
        TermKind::Inl | TermKind::Inr => {
            let a0 = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "sum injection missing value"))?;
            let ty = infer(ctx, a0)?;
            let other = if let Some(a1) = t.args.get(1) {
                check_type(ctx, a1)?;
                a1.clone()
            } else {
                con("Never")
            };
            let args = if t.kind == TermKind::Inl {
                vec![unwrap_computation(&ty).clone(), other]
            } else {
                vec![other, unwrap_computation(&ty).clone()]
            };
            Ok(Term {
                kind: TermKind::Sum,
                args,
                ..Term::default()
            })
        }
        TermKind::Prim => {
            if is_authority_prim(&t.name) {
                return infer_authority_prim(ctx, t);
            }
            infer_prim(ctx, t)
        }
        TermKind::Atomic => {
            if t.args.len() == 1 {
                let ty = infer(ctx, &t.args[0])?;
                let mut out = unwrap_computation(&ty).clone();
                out.effect = row_union(&ty.effect, &ATOMIC_ROW());
                return Ok(out);
            }
            Ok(unit_type())
        }
        TermKind::Tick => {
            if t.args.len() != 1 {
                return Err(KernelError::type_err(t.span, "tick takes one computation"));
            }
            infer(ctx, &t.args[0])
        }
    }
}

fn infer_prim(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    if t.args.len() == 1 {
        let mut out = match t.name.as_str() {
            "-" => {
                let a = check(ctx, &t.args[0], Some(&int_type()))?;
                let mut res = int_type();
                res.effect = unwrap_computation(&a).effect.clone();
                res
            }
            "fneg" => {
                let a = check(ctx, &t.args[0], Some(&con("Float")))?;
                let mut res = con("Float");
                res.effect = unwrap_computation(&a).effect.clone();
                res
            }
            "!" | "¬" | "not" => {
                let a = check(ctx, &t.args[0], Some(&bool_type()))?;
                let mut res = bool_type();
                res.effect = unwrap_computation(&a).effect.clone();
                res
            }
            _ => {
                return Err(KernelError::type_err(
                    t.span,
                    format!("unknown unary primitive {}", t.name),
                ));
            }
        };
        out.effect = row_union(&out.effect, &t.args[0].effect);
        return Ok(out);
    }
    if t.args.len() != 2 {
        return Err(KernelError::type_err(
            t.span,
            format!(
                "unknown or malformed primitive {} with {} arguments",
                t.name,
                t.args.len()
            ),
        ));
    }
    match t.name.as_str() {
        "fadd" | "fsub" | "fmul" | "fdiv" => {
            let a = check(ctx, &t.args[0], Some(&con("Float")))?;
            let b = check(ctx, &t.args[1], Some(&con("Float")))?;
            let mut out = con("Float");
            out.effect = row_union(&unwrap_computation(&a).effect, &unwrap_computation(&b).effect);
            Ok(out)
        }
        "feq" | "fne" | "flt" | "fle" | "fgt" | "fge" => {
            let a = check(ctx, &t.args[0], Some(&con("Float")))?;
            let b = check(ctx, &t.args[1], Some(&con("Float")))?;
            let mut out = bool_type();
            out.effect = row_union(&unwrap_computation(&a).effect, &unwrap_computation(&b).effect);
            Ok(out)
        }
        "&&" | "||" | "∧" | "∨" => {
            let a = check(ctx, &t.args[0], Some(&bool_type()))?;
            let b = check(ctx, &t.args[1], Some(&bool_type()))?;
            let mut out = bool_type();
            out.effect = row_union(&unwrap_computation(&a).effect, &unwrap_computation(&b).effect);
            Ok(out)
        }
        "=" | "≡" | "≠" | "==" | "!=" | "≤" | "≥" | "<" | ">" | "<=" | ">=" => {
            let a = infer(ctx, &t.args[0])?;
            let b = infer(ctx, &t.args[1])?;
            if !base_compatible(ctx, &a, &b) && !base_compatible(ctx, &b, &a) {
                return Err(KernelError::type_err(
                    t.span,
                    format!(
                        "cannot compare values of incompatible types {} and {}",
                        unwrap_computation(&a),
                        unwrap_computation(&b)
                    ),
                ));
            }
            let mut out = bool_type();
            out.effect = row_union(&unwrap_computation(&a).effect, &unwrap_computation(&b).effect);
            Ok(out)
        }
        "+" | "-" | "*" | "/" | "%" | PRIM_ADD_WRAP | PRIM_SUB_WRAP | PRIM_MUL_WRAP
        | DIV_UNCHECKED | MOD_UNCHECKED | "&" | "|" | "^" | "<<" | ">>" | "pow" | "**" => {
            let a = infer(ctx, &t.args[0])?;
            let b = infer(ctx, &t.args[1])?;
            if !crate::effects::is_answer_placeholder(&a) && !subsumes(ctx, &a, &int_type()) {
                return Err(mismatch_err(ctx, &t.args[0], &a, &int_type()));
            }
            if !crate::effects::is_answer_placeholder(&b) && !subsumes(ctx, &b, &int_type()) {
                return Err(mismatch_err(ctx, &t.args[1], &b, &int_type()));
            }
            let mut out = prim_result_type(&t.name, &a, &b, t.ty.as_deref());
            out.effect = row_union(&unwrap_computation(&a).effect, &unwrap_computation(&b).effect);
            Ok(out)
        }
        _ => Err(KernelError::type_err(
            t.span,
            format!("unknown primitive {}", t.name),
        )),
    }
}

fn infer_type_con(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    if let Some(info) = ctx.env.data.get(&t.name) {
        if t.args.len() != info.tele.len() {
            return Err(KernelError::type_err(
                t.span,
                format!(
                    "{} takes {} arguments, given {}",
                    t.name,
                    info.tele.len(),
                    t.args.len()
                ),
            ));
        }
        for (i, b) in info.tele.iter().enumerate() {
            if let Some(mut ty) = b.ty.as_deref().cloned() {
                for j in 0..i {
                    ty = subst_term(&ty, &info.tele[j].name, &t.args[j]);
                }
                check(ctx, &t.args[i], Some(&ty))?;
            }
        }
        return Ok(info.sort.clone());
    }
    if !is_builtin_type_name(&t.name) && !ctx.env.globals.contains_key(&t.name) {
        return Err(KernelError::type_err(
            t.span,
            format!("unknown type constructor {}", t.name),
        ));
    }
    let mut level = 0u32;
    for a in &t.args {
        let ty = infer(ctx, a)?;
        if let Ok(s) = sort_of_sort(&whnf_type(ctx, unwrap_computation(&ty))) {
            level = level.max(s.level);
        }
    }
    Ok(type_sort(level))
}

fn infer_app(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    let fn_term = t
        .args
        .first()
        .ok_or_else(|| KernelError::type_err(t.span, "application missing function"))?;
    let fn_ty = infer(ctx, fn_term)?;
    let mut current = whnf_type(ctx, unwrap_computation(&fn_ty));
    if current.kind != TermKind::Pi {
        return Err(KernelError::type_err(
            t.span,
            format!("cannot apply non-function {fn_ty}"),
        ));
    }
    let mut row = fn_ty.effect.clone();
    let mut grade = fn_ty.grade.clone();
    let mut rows: DetHashMap<String, Row> = det_map();
    for arg in &t.args[1..] {
        current = whnf_type(ctx, unwrap_computation(&current));
        let Some((b, mut result)) = pi_head(&current) else {
            return Err(KernelError::type_err(
                t.span,
                format!("{fn_term} is applied to too many arguments"),
            ));
        };
        row = row_union(&row, &latent_row(&current));
        grade = grade_seq(&grade, &latent_grade(&current));
        let mut param_ty = b.ty.as_deref().cloned();
        if let Some(ref pt) = param_ty
            && has_open_row(pt)
            && let Ok(at) = infer(ctx, arg)
        {
            row_instantiation(pt, &at, &mut rows);
            param_ty = Some(subst_rows(pt, &rows));
        }
        let arg_ty = check(ctx, arg, param_ty.as_ref())?;
        result = subst_term(&result, &b.name, arg);
        row = row_union(&row, &arg_ty.effect);
        grade = grade_seq(&grade, &arg_ty.grade);
        current = result;
    }
    check_row_bounds(&rows, |e| ctx.env.native.contains(e))
        .map_err(|e| KernelError::type_err(t.span, e.to_string()))?;
    let mut out = subst_rows(&current, &rows);
    out.effect = row_subst(&row, &rows);
    out.grade = grade;
    Ok(out)
}

fn infer_perform(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    if t.name == "throw" && t.args.len() == 1 && ctx.env.find_operation("throw").is_none() {
        let payload = infer(ctx, &t.args[0])?;
        let mut out = con("Never");
        out.effect = Row::single(exn_label(&payload));
        out.grade = Grade::one();
        return Ok(out);
    }
    let op = ctx
        .env
        .find_operation(effect_label_name(&t.name))
        .ok_or_else(|| {
            KernelError::type_err(t.span, format!("effect operation {} is not declared", t.name))
        })?;
    let op_ty = op.ty.as_deref().ok_or_else(|| {
        KernelError::type_err(t.span, format!("effect operation {} has no type", t.name))
    })?;
    let mut ty = instantiate_effect(op_ty, &t.binds);
    while let Some((b, rest)) = pi_head(&ty) {
        if !b.implicit {
            break;
        }
        ty = rest;
    }
    let mut args = t.args.as_slice();
    let mut session = false;
    if let Some(a0) = args.first()
        && a0.kind == TermKind::Var
        && ctx
            .lookup(&a0.name)
            .and_then(|b| b.ty.as_ref())
            .is_some_and(is_session_type)
        && !pi_head(&ty).is_some_and(|(b, _)| b.ty.as_deref().is_some_and(is_session_type))
    {
        args = &args[1..];
        session = true;
    }
    for (idx, a) in args.iter().enumerate() {
        let Some((b, rest)) = pi_head(&ty) else {
            return Err(KernelError::type_err(
                t.span,
                format!(
                    "operation {} takes {idx} arguments, given {}",
                    t.name,
                    args.len()
                ),
            ));
        };
        check(ctx, a, b.ty.as_deref())?;
        ty = subst_term(&rest, &b.name, a);
    }
    if session {
        ty = result_type_of(&ty);
    }
    let mut out = ty;
    out.effect = row_union(&t.effect, &Row::single(&t.name));
    out.grade = Grade::one();
    Ok(out)
}

fn check_formula(ctx: &Ctx<'_>, f: &Formula) -> Result<(), KernelError> {
    match f.kind {
        LogicOp::True | LogicOp::False => Ok(()),
        LogicOp::And | LogicOp::Or => {
            if f.args.is_empty() {
                return Err(KernelError::msg("empty connective"));
            }
            for a in &f.args {
                check_formula(ctx, a)?;
            }
            Ok(())
        }
        LogicOp::Not => {
            if f.args.len() != 1 {
                return Err(KernelError::msg("malformed negation"));
            }
            check_formula(ctx, &f.args[0])
        }
        LogicOp::Forall | LogicOp::Exists => {
            if f.args.len() != 1 || !is_bound_name(&f.var) {
                return Err(KernelError::msg("malformed quantifier"));
            }
            for side in [&f.left, &f.right].into_iter().flatten() {
                let dummy = Formula::atom(side.clone(), crate::ast::CompOp::Eq, Default::default());
                check_formula_vars(ctx, &dummy)?;
            }
            check_formula(ctx, &f.args[0])
        }
        LogicOp::Atom => {
            if f.left.is_none() || f.right.is_none() {
                return Err(KernelError::msg("malformed atom"));
            }
            check_formula_vars(ctx, f)
        }
    }
}

fn check_formula_vars(ctx: &Ctx<'_>, f: &Formula) -> Result<(), KernelError> {
    let mut vars = det_set();
    formula_vars(f, &mut vars);
    for name in vars {
        if ctx.lookup(&name).is_none()
            && ctx.env.global_type(&name).is_none()
            && !ctx.env.ctors.contains_key(&name)
        {
            return Err(KernelError::msg(format!(
                "unbound refinement variable {name}"
            )));
        }
    }
    Ok(())
}

/// Rejects any `View` type escaping the scope of a `KBorrow`.
fn check_borrow_escape(ctx: &Ctx<'_>, t: &Term, ty: &Term) -> Result<(), KernelError> {
    fn contains_view(ctx: &Ctx<'_>, ty: &Term) -> bool {
        let w = whnf_type(ctx, unwrap_computation(ty));
        if w.kind == TermKind::Con && w.name == "View" {
            return true;
        }
        if w.args.iter().any(|a| contains_view(ctx, a)) {
            return true;
        }
        w.binds
            .iter()
            .any(|b| b.ty.as_deref().is_some_and(|bt| contains_view(ctx, bt)))
    }
    if contains_view(ctx, ty) {
        return Err(KernelError::type_err(
            t.span,
            format!("borrowed View escapes borrow scope with type {ty}"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Structure Projections
// ---------------------------------------------------------------------------

/// Verifies that every structure/class projection `S.f` matches the structure's field signature.
pub fn check_projections(ctx: &Ctx<'_>) -> Result<(), KernelError> {
    for info in ctx.env.data.values() {
        if !info.structure || info.ctors.len() != 1 {
            continue;
        }
        let Some(ci) = ctx.env.ctor_info.get(&info.ctors[0]) else {
            continue;
        };
        for f in &ci.fields {
            if !named_binder(&f.name) {
                continue;
            }
            let proj_name = format!("{}.{}", info.name, f.name);
            if let Some(d) = ctx.env.functions.get(&proj_name) {
                let expected_params = info.params.len() + 1;
                if d.params.len() != expected_params {
                    return Err(KernelError::type_err(
                        d.span,
                        format!(
                            "projection {proj_name} has {} parameters, expected {expected_params}",
                            d.params.len()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Maranget Pattern-Match Coverage (Usefulness Algorithm)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Head {
    key: String,
    arity: usize,
}

struct Coverage {
    ctors: DetHashMap<String, (Head, Term)>,
    data: DetHashMap<String, Vec<String>>,
    excluded: DetHashSet<String>,
}

impl Coverage {
    fn new(ctx: &Ctx<'_>, excluded: DetHashSet<String>) -> Self {
        let mut ctors = det_map();
        let mut data: DetHashMap<String, Vec<String>> = det_map();
        for (name, sig) in &ctx.env.ctors {
            let (arity, result) = if let Some(ci) = ctx.env.ctor_info.get(name) {
                (ci.locals.len() + ci.fields.len(), ci.result.clone())
            } else {
                let (fields, res) = ctor_signature(sig);
                (fields.len(), res)
            };
            ctors.insert(
                name.clone(),
                (
                    Head {
                        key: format!("c:{name}"),
                        arity,
                    },
                    result.clone(),
                ),
            );
            if result.kind == TermKind::Con {
                data.entry(result.name.clone()).or_default().push(name.clone());
            }
        }
        for v in data.values_mut() {
            v.sort();
        }
        Self {
            ctors,
            data,
            excluded,
        }
    }

    fn is_wild(p: Option<&Pattern>) -> bool {
        p.is_none_or(|p| matches!(p.kind, PatternKind::Var | PatternKind::Wildcard))
    }

    fn head_of(&self, p: &Pattern) -> Head {
        match p.kind {
            PatternKind::Ctor => self
                .ctors
                .get(&p.name)
                .map(|(h, _)| h.clone())
                .unwrap_or_else(|| Head {
                    key: format!("c:{}", p.name),
                    arity: 0,
                }),
            PatternKind::Literal => Head {
                key: format!("l:{}", p.lit),
                arity: 0,
            },
            PatternKind::Tuple => Head {
                key: "tuple".to_string(),
                arity: p.args.len(),
            },
            PatternKind::Inl => Head {
                key: "inl".to_string(),
                arity: 1,
            },
            PatternKind::Inr => Head {
                key: "inr".to_string(),
                arity: 1,
            },
            _ => Head {
                key: String::new(),
                arity: 0,
            },
        }
    }

    fn complete(&self, heads: &DetHashMap<String, Head>) -> Option<Vec<Head>> {
        for (k, h) in heads {
            if h.key == "tuple" || k == "l:()" {
                return Some(vec![h.clone()]);
            }
            if k == "inl" || k == "inr" {
                return if heads.contains_key("inl") && heads.contains_key("inr") {
                    Some(vec![heads["inl"].clone(), heads["inr"].clone()])
                } else {
                    None
                };
            }
            if k == "l:true" || k == "l:false" {
                return if heads.contains_key("l:true") && heads.contains_key("l:false") {
                    Some(vec![heads["l:true"].clone(), heads["l:false"].clone()])
                } else {
                    None
                };
            }
            if let Some(cname) = k.strip_prefix("c:") {
                let (_, res) = self.ctors.get(cname)?;
                if res.kind != TermKind::Con {
                    return None;
                }
                let family_ctors = self.data.get(&res.name)?;
                let mut all = Vec::new();
                for name in family_ctors {
                    if self.excluded.contains(name) {
                        continue;
                    }
                    let key = &self.ctors[name].0.key;
                    let h = heads.get(key)?;
                    all.push(h.clone());
                }
                return Some(all);
            }
        }
        None
    }

    fn specialize<'p>(
        &self,
        rows: &[Vec<Option<&'p Pattern>>],
        h: &Head,
    ) -> Vec<Vec<Option<&'p Pattern>>> {
        let mut out = Vec::new();
        for r in rows {
            let p = r[0];
            if Self::is_wild(p) {
                let mut nr = vec![None; h.arity];
                nr.extend_from_slice(&r[1..]);
                out.push(nr);
            } else if let Some(pat) = p
                && self.head_of(pat) == *h
            {
                let mut nr: Vec<Option<&'p Pattern>> = pat.args.iter().map(Some).collect();
                nr.extend_from_slice(&r[1..]);
                out.push(nr);
            }
        }
        out
    }

    fn useful(
        &self,
        rows: &[Vec<Option<&Pattern>>],
        q: &[Option<&Pattern>],
        witness: bool,
    ) -> (bool, Vec<String>) {
        if q.is_empty() {
            return (rows.is_empty(), Vec::new());
        }
        if rows.is_empty() && !witness {
            return (true, Vec::new());
        }
        if let Some(q0) = q[0]
            && !Self::is_wild(Some(q0))
        {
            let h = self.head_of(q0);
            let mut qs: Vec<Option<&Pattern>> = q0.args.iter().map(Some).collect();
            qs.extend_from_slice(&q[1..]);
            let spec = self.specialize(rows, &h);
            let (ok, w) = self.useful(&spec, &qs, witness);
            if !ok || !witness {
                return (ok, Vec::new());
            }
            return (true, rebuild_witness(&h, w));
        }
        let mut heads: DetHashMap<String, Head> = det_map();
        for r in rows {
            if let Some(p) = r[0]
                && !Self::is_wild(Some(p))
            {
                let h = self.head_of(p);
                heads.insert(h.key.clone(), h);
            }
        }
        if let Some(all) = self.complete(&heads) {
            for h in all {
                let mut qs = vec![None; h.arity];
                qs.extend_from_slice(&q[1..]);
                let spec = self.specialize(rows, &h);
                let (ok, w) = self.useful(&spec, &qs, witness);
                if ok {
                    if !witness {
                        return (true, Vec::new());
                    }
                    return (true, rebuild_witness(&h, w));
                }
            }
            return (false, Vec::new());
        }
        let def: Vec<Vec<Option<&Pattern>>> = rows
            .iter()
            .filter(|r| Self::is_wild(r[0]))
            .map(|r| r[1..].to_vec())
            .collect();
        let (ok, mut w) = self.useful(&def, &q[1..], witness);
        if !ok || !witness {
            return (ok, Vec::new());
        }
        let mut out = vec![self.missing(&heads)];
        out.append(&mut w);
        (true, out)
    }

    fn missing(&self, heads: &DetHashMap<String, Head>) -> String {
        for k in heads.keys() {
            if let Some(cname) = k.strip_prefix("c:")
                && let Some((_, res)) = self.ctors.get(cname)
                && let Some(family_ctors) = self.data.get(&res.name)
            {
                for name in family_ctors {
                    let h = &self.ctors[name].0;
                    if !heads.contains_key(&h.key) && !self.excluded.contains(name) {
                        return format!("{name}{}", " _".repeat(h.arity));
                    }
                }
            }
            if k == "l:true" {
                return "false".to_string();
            }
            if k == "l:false" {
                return "true".to_string();
            }
            if k == "inl" {
                return "inr _".to_string();
            }
            if k == "inr" {
                return "inl _".to_string();
            }
        }
        "_".to_string()
    }

    fn check_match(
        &self,
        t: &Term,
        partial: bool,
        diags: &mut Vec<CoreDiagnostic>,
    ) -> Result<(), KernelError> {
        let mut rows: Vec<Vec<Option<&Pattern>>> = Vec::with_capacity(t.cases.len());
        let mut covered = false;
        for cs in &t.cases {
            let p = cs.pattern.as_ref();
            let ok = if covered {
                false
            } else if Self::is_wild(p) {
                let (u, _) = self.useful(&rows, &[None], false);
                covered = true;
                u
            } else {
                let (u, _) = self.useful(&rows, &[p], false);
                rows.push(vec![p]);
                u
            };
            if !ok {
                let span = cs.body.as_deref().map_or(cs.span, |b| b.span);
                diags.push(CoreDiagnostic::new(
                    "core-coverage",
                    span,
                    "inaccessible match arm: earlier arms cover every value it matches",
                ));
            }
        }
        if !partial && !covered {
            let (ok, w) = self.useful(&rows, &[None], true);
            if ok {
                let missing = w.first().map_or("_", String::as_str);
                return Err(KernelError::type_err(
                    t.span,
                    format!("non-exhaustive match: {missing} is not covered"),
                ));
            }
        }
        Ok(())
    }
}

fn rebuild_witness(h: &Head, mut w: Vec<String>) -> Vec<String> {
    let rest = w.split_off(h.arity.min(w.len()));
    let s = if h.key == "tuple" {
        format!("({})", w.join(", "))
    } else if h.key == "inl" || h.key == "inr" {
        let a = w.first().map_or("_", String::as_str);
        format!("{} {}", h.key, paren_witness(a))
    } else {
        let name = h
            .key
            .strip_prefix("c:")
            .or_else(|| h.key.strip_prefix("l:"))
            .unwrap_or(&h.key);
        let mut parts = vec![name.to_string()];
        for a in w {
            parts.push(paren_witness(&a));
        }
        parts.join(" ")
    };
    let mut out = vec![s];
    out.extend(rest);
    out
}

fn paren_witness(s: &str) -> String {
    if s.contains(' ') && !s.starts_with('(') {
        format!("({s})")
    } else {
        s.to_string()
    }
}

pub fn check_coverage(ctx: &Ctx<'_>, d: &Decl) -> Result<Vec<CoreDiagnostic>, KernelError> {
    let mut inner = ctx.clone();
    for b in &d.params {
        inner = inner.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
    }
    let Some(body) = d.body.as_deref() else {
        return Ok(Vec::new());
    };
    let mut diags = Vec::new();
    walk_coverage(&inner, body, d.is_partial(), &mut diags)?;
    Ok(diags)
}

fn walk_coverage(
    ctx: &Ctx<'_>,
    t: &Term,
    partial: bool,
    diags: &mut Vec<CoreDiagnostic>,
) -> Result<(), KernelError> {
    match t.kind {
        TermKind::Match if !t.args.is_empty() => {
            let mut excluded = det_set();
            let scrut_ty = infer(ctx, &t.args[0]).ok();
            if let Some(ref sty) = scrut_ty {
                let st = whnf_type(ctx, unwrap_computation(sty));
                if st.kind == TermKind::Con
                    && let Some(info) = ctx.env.data.get(&st.name)
                {
                    for cname in &info.ctors {
                        if let Some(ci) = ctx.env.ctor_info.get(cname) {
                            let mut args = Vec::with_capacity(ci.locals.len() + ci.fields.len());
                            for l in &ci.locals {
                                args.push(Pattern {
                                    kind: PatternKind::Var,
                                    name: format!("{}'", l.name),
                                    ..Pattern::default()
                                });
                            }
                            for _ in &ci.fields {
                                args.push(Pattern {
                                    kind: PatternKind::Wildcard,
                                    ..Pattern::default()
                                });
                            }
                            let pat = Pattern {
                                kind: PatternKind::Ctor,
                                name: cname.clone(),
                                implicit: ci.locals.len(),
                                args,
                                ..Pattern::default()
                            };
                            if let Ok((_, true)) = pattern_context(ctx, Some(&pat), sty, None) {
                                excluded.insert(cname.clone());
                            }
                        }
                    }
                }
            }
            let cov = Coverage::new(ctx, excluded);
            cov.check_match(t, partial, diags)?;
            walk_coverage(ctx, &t.args[0], partial, diags)?;
            for cs in &t.cases {
                let arm_ctx = if let Some(ref sty) = scrut_ty {
                    match pattern_context(
                        ctx,
                        cs.pattern.as_ref(),
                        unwrap_computation(sty),
                        Some(&t.args[0]),
                    ) {
                        Ok((_, true)) => continue,
                        Ok((c, false)) => c,
                        Err(_) => ctx.clone(),
                    }
                } else {
                    ctx.clone()
                };
                if let Some(body) = cs.body.as_deref() {
                    walk_coverage(&arm_ctx, body, partial, diags)?;
                }
            }
            return Ok(());
        }
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            walk_coverage(ctx, &t.args[0], partial, diags)?;
            let inner = bind_let(ctx, t).unwrap_or_else(|_| {
                ctx.bind(
                    t.binds[0].name.clone(),
                    t.binds[0].ty.as_deref().cloned(),
                    t.binds[0].mult,
                )
            });
            return walk_coverage(&inner, &t.args[1], partial, diags);
        }
        TermKind::Lam | TermKind::NewRegion | TermKind::Borrow => {
            let mut inner = ctx.clone();
            for b in &t.binds {
                let ty = if t.kind == TermKind::NewRegion {
                    Some(con("Region"))
                } else {
                    b.ty.as_deref().cloned()
                };
                inner = inner.bind(b.name.clone(), ty, b.mult);
            }
            for a in &t.args {
                walk_coverage(&inner, a, partial, diags)?;
            }
            return Ok(());
        }
        _ => {}
    }
    for a in &t.args {
        walk_coverage(ctx, a, partial, diags)?;
    }
    for cs in &t.cases {
        if let Some(b) = cs.body.as_deref() {
            walk_coverage(ctx, b, partial, diags)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Volpano-Smith-Irvine Information-Flow Control (Public ⊑ Secret)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SecLevel {
    Public = 0,
    Secret = 1,
}

impl SecLevel {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "Public" => Some(Self::Public),
            "Secret" => Some(Self::Secret),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Public => "Public",
            Self::Secret => "Secret",
        }
    }

    fn join(self, other: Self) -> Self {
        self.max(other)
    }

    fn flows_to(self, other: Self) -> bool {
        self <= other
    }
}

#[derive(Debug, Clone)]
struct FlowLabel {
    level: SecLevel,
    parts: Vec<FlowLabel>,
}

impl FlowLabel {
    fn leaf(level: SecLevel) -> Self {
        Self {
            level,
            parts: Vec::new(),
        }
    }

    fn raise(&self, pc: SecLevel) -> Self {
        Self {
            level: self.level.join(pc),
            parts: self.parts.iter().map(|p| p.raise(pc)).collect(),
        }
    }

    fn join(&self, other: &Self) -> Self {
        let parts = if !self.parts.is_empty() && self.parts.len() == other.parts.len() {
            self.parts
                .iter()
                .zip(&other.parts)
                .map(|(a, b)| a.join(b))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            level: self.level.join(other.level),
            parts,
        }
    }
}

pub fn check_flow(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    let mut clauses = Vec::new();
    for c in &d.contracts {
        if c.kind != "flow" {
            continue;
        }
        if c.values.len() != 4 {
            return Err(KernelError::type_err(c.span, "malformed flow contract"));
        }
        let src_l = SecLevel::parse(&c.values[1]).ok_or_else(|| {
            KernelError::type_err(
                c.span,
                format!(
                    "unknown security label {:?} (the lattice is Public ⊑ Secret)",
                    c.values[1]
                ),
            )
        })?;
        let sink_l = SecLevel::parse(&c.values[3]).ok_or_else(|| {
            KernelError::type_err(
                c.span,
                format!(
                    "unknown security label {:?} (the lattice is Public ⊑ Secret)",
                    c.values[3]
                ),
            )
        })?;
        clauses.push((c.values[0].as_str(), src_l, c.values[2].as_str(), sink_l));
    }
    let Some(body) = d.body.as_deref() else {
        return Ok(());
    };
    if clauses.is_empty() {
        return Ok(());
    }
    let params: DetHashSet<&str> = d.params.iter().map(|b| b.name.as_str()).collect();
    let mut sinks: DetHashMap<String, SecLevel> = det_map();
    let mut env: DetHashMap<String, FlowLabel> = det_map();
    let checker = FlowChecker {
        decl: d,
        ctx,
        sinks: det_map(),
    };
    for (src, sl, sink, kl) in clauses {
        if !params.contains(src) {
            return Err(KernelError::type_err(
                d.span,
                format!("flow source {src} is not a parameter of {}", d.name),
            ));
        }
        checker.check_sink(sink)?;
        let cur = env
            .get(src)
            .map_or(SecLevel::Public, |l| l.level)
            .join(sl);
        env.insert(src.to_string(), FlowLabel::leaf(cur));
        sinks
            .entry(sink.to_string())
            .and_modify(|prev| *prev = (*prev).min(kl))
            .or_insert(kl);
    }
    for b in &d.params {
        env.entry(b.name.clone())
            .or_insert_with(|| FlowLabel::leaf(SecLevel::Public));
    }
    let checker = FlowChecker { decl: d, ctx, sinks };
    let mut visited = det_set();
    let result = checker.label(body, &env, SecLevel::Public, &mut visited)?;
    for (sink, &bound) in &checker.sinks {
        let Some(path) = sink.strip_prefix("result") else {
            continue;
        };
        if !path.is_empty() && !path.starts_with('.') {
            continue;
        }
        let mut got = &result;
        let mut cur_ty = d.result.as_deref().cloned();
        for step in path.trim_start_matches('.').split('.').filter(|s| !s.is_empty()) {
            let Some(ty) = cur_ty.as_ref() else {
                break;
            };
            let Some((i, next_ty)) = checker.component_at(ty, step) else {
                break;
            };
            cur_ty = Some(next_ty);
            if i < got.parts.len() {
                got = &got.parts[i];
            } else {
                break;
            }
        }
        if !got.level.flows_to(bound) {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "flow violation in {}: {sink} is {} but its sink is {}",
                    d.name,
                    got.level.name(),
                    bound.name()
                ),
            ));
        }
    }
    Ok(())
}

struct FlowChecker<'a> {
    decl: &'a Decl,
    ctx: &'a Ctx<'a>,
    sinks: DetHashMap<String, SecLevel>,
}

impl<'a> FlowChecker<'a> {
    fn check_sink(&self, sink: &str) -> Result<(), KernelError> {
        if let Some(path) = sink.strip_prefix("result")
            && (path.is_empty() || path.starts_with('.'))
        {
            let steps: Vec<&str> = path
                .trim_start_matches('.')
                .split('.')
                .filter(|s| !s.is_empty())
                .collect();
            if !steps.is_empty() {
                let mut cur_ty = self.decl.result.as_deref().cloned().ok_or_else(|| {
                    KernelError::type_err(
                        self.decl.span,
                        format!(
                            "flow sink {sink}: {} has no result type",
                            self.decl.name
                        ),
                    )
                })?;
                for step in steps {
                    let Some((_, next_ty)) = self.component_at(&cur_ty, step) else {
                        return Err(KernelError::type_err(
                            self.decl.span,
                            format!(
                                "flow sink {sink}: {step} is not a component of {cur_ty}"
                            ),
                        ));
                    };
                    cur_ty = next_ty;
                }
            }
            return Ok(());
        }
        if self.ctx.env.find_operation(sink).is_some()
            || self.ctx.env.find_operation(operation_name(sink)).is_some()
        {
            return Ok(());
        }
        Err(KernelError::type_err(
            self.decl.span,
            format!(
                "flow sink {sink} is neither the result (or a component of it) nor an effect operation"
            ),
        ))
    }

    /// Resolves one dotted projection step `step` against `cur_ty`, returning
    /// `(field_index, projected_field_type)` so chained paths like `result.a.b`
    /// thread the exact projected struct/pair field type at every step.
    fn component_at(&self, cur_ty: &Term, step: &str) -> Option<(usize, Term)> {
        let w = whnf_type(self.ctx, unwrap_computation(cur_ty));
        if w.kind == TermKind::Sigma {
            let (first, second) = pair_types(&w, None)?;
            return match step {
                "1" => Some((0, first)),
                "2" => Some((1, second)),
                _ => {
                    if let Some(b0) = w.binds.first()
                        && b0.name == step
                    {
                        Some((0, first))
                    } else {
                        None
                    }
                }
            };
        }
        if w.kind != TermKind::Con {
            return None;
        }
        let info = self.ctx.env.data.get(&w.name)?;
        if info.ctors.len() != 1 {
            return None;
        }
        let ci = self.ctx.env.ctor_info.get(&info.ctors[0])?;
        let idx = if let Ok(n) = step.parse::<usize>() {
            let i = n.checked_sub(1)?;
            if i < ci.fields.len() { i } else { return None }
        } else {
            ci.fields.iter().position(|f| f.name == step)?
        };
        let mut fty = ci.fields[idx].ty.as_deref()?.clone();
        if w.args.len() == info.tele.len() {
            for (j, &pos) in info.params.iter().enumerate() {
                if let Some(pb) = ci.params.get(j) {
                    fty = subst_term(&fty, &pb.name, &w.args[pos]);
                }
            }
        }
        Some((idx, fty))
    }

    fn check_sink_row(
        &self,
        span: hi_base::Span,
        row: &Row,
        level: SecLevel,
        callee_desc: &str,
    ) -> Result<(), KernelError> {
        for label in &row.labels {
            let op = operation_name(label);
            for (sink, &bound) in &self.sinks {
                if (sink == label || sink == op || sink.ends_with(&format!(".{op}")))
                    && !level.flows_to(bound)
                {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "flow violation in {}: {callee_desc} performs {label} with {} information but its sink is {}",
                            self.decl.name,
                            level.name(),
                            bound.name()
                        ),
                    ));
                }
            }
        }
        if !row.tail.is_empty() {
            for (sink, &bound) in &self.sinks {
                if !sink.starts_with("result") && !level.flows_to(bound) {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "flow violation in {}: {callee_desc} has open effect row {row} under {} context while sink {sink} is {}",
                            self.decl.name,
                            level.name(),
                            bound.name()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn label(
        &self,
        t: &Term,
        env: &DetHashMap<String, FlowLabel>,
        pc: SecLevel,
        visited: &mut DetHashSet<(String, SecLevel, Vec<SecLevel>)>,
    ) -> Result<FlowLabel, KernelError> {
        match t.kind {
            TermKind::Var => {
                if let Some(l) = env.get(&t.name) {
                    return Ok(l.raise(pc));
                }
                if let Some(callee) = self.ctx.env.functions.get(&t.name).copied()
                    && callee.params.is_empty()
                {
                    return self.check_callee(t.span, callee, &[], pc, visited);
                }
                Ok(FlowLabel::leaf(pc))
            }
            TermKind::Lit
            | TermKind::Unit
            | TermKind::Type
            | TermKind::Con
            | TermKind::Pi
            | TermKind::Sigma
            | TermKind::Refine
            | TermKind::Proof
            | TermKind::Assume => Ok(FlowLabel::leaf(pc)),
            TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                let v = self.label(&t.args[0], env, pc, visited)?;
                let mut inner = env.clone();
                inner.insert(t.binds[0].name.clone(), v);
                self.label(&t.args[1], &inner, pc, visited)
            }
            TermKind::Lam => {
                let mut inner = env.clone();
                for b in &t.binds {
                    inner.insert(b.name.clone(), FlowLabel::leaf(SecLevel::Public));
                }
                self.join_args(&t.args, &inner, pc, visited)
            }
            TermKind::If if t.args.len() == 3 => {
                let c = self.label(&t.args[0], env, pc, visited)?;
                let inner_pc = pc.join(c.level);
                let a = self.label(&t.args[1], env, inner_pc, visited)?;
                let b = self.label(&t.args[2], env, inner_pc, visited)?;
                Ok(a.join(&b).raise(c.level))
            }
            TermKind::Match if !t.args.is_empty() => {
                let s = self.label(&t.args[0], env, pc, visited)?;
                let (inner_pc, tag) = if self.single_shape(t) {
                    (pc, pc)
                } else {
                    (pc.join(s.level), s.level)
                };
                let mut out: Option<FlowLabel> = None;
                for cs in &t.cases {
                    let mut scope = env.clone();
                    if let Some(p) = &cs.pattern {
                        self.bind_pattern(p, &s, &mut scope);
                    }
                    if let Some(body) = cs.body.as_deref() {
                        let l = self.label(body, &scope, inner_pc, visited)?;
                        out = Some(match out {
                            None => l,
                            Some(prev) => prev.join(&l),
                        });
                    }
                }
                Ok(out
                    .unwrap_or_else(|| FlowLabel::leaf(inner_pc))
                    .raise(tag))
            }
            TermKind::Prod => {
                let mut level = pc;
                let mut parts = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    let l = self.label(a, env, pc, visited)?;
                    level = level.join(l.level);
                    parts.push(l);
                }
                Ok(FlowLabel { level, parts })
            }
            TermKind::Proj if t.args.len() == 1 => {
                let x = self.label(&t.args[0], env, pc, visited)?;
                let idx = (t.value as usize).saturating_sub(1);
                if let Some(part) = x.parts.get(idx) {
                    Ok(part.clone())
                } else {
                    Ok(FlowLabel::leaf(x.level))
                }
            }
            TermKind::App if !t.args.is_empty() => {
                if let Some(head) = t.args.first()
                    && head.kind == TermKind::Var
                    && !env.contains_key(&head.name)
                {
                    if let Some(ci) = self.ctx.env.ctor_info.get(&head.name)
                        && t.args.len() > ci.fields.len()
                    {
                        let mut level = pc;
                        let mut parts = Vec::with_capacity(ci.fields.len());
                        for a in &t.args[t.args.len() - ci.fields.len()..] {
                            let l = self.label(a, env, pc, visited)?;
                            level = level.join(l.level);
                            parts.push(l);
                        }
                        return Ok(FlowLabel { level, parts });
                    }
                    if let Some(callee) = self.ctx.env.functions.get(&head.name).copied() {
                        let mut arg_labels = Vec::with_capacity(t.args.len() - 1);
                        for a in &t.args[1..] {
                            arg_labels.push(self.label(a, env, pc, visited)?);
                        }
                        return self.check_callee(t.span, callee, &arg_labels, pc, visited);
                    }
                }
                let joined = self.join_args(&t.args, env, pc, visited)?;
                if let Some(head) = t.args.first()
                    && let Ok(hty) = infer(self.ctx, head)
                {
                    let u = unwrap_computation(&hty);
                    if u.kind == TermKind::Pi {
                        self.check_sink_row(t.span, &latent_row(u), joined.level, "indirect call")?;
                    }
                }
                Ok(joined)
            }
            TermKind::Perform => {
                let l = self.join_args(&t.args, env, pc, visited)?;
                let op = operation_name(&t.name);
                for (sink, &bound) in &self.sinks {
                    if (sink == &t.name || sink == op || sink.ends_with(&format!(".{op}")))
                        && !l.level.flows_to(bound)
                    {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "flow violation in {}: {} receives {} information but its sink is {}",
                                self.decl.name,
                                t.name,
                                l.level.name(),
                                bound.name()
                            ),
                        ));
                    }
                }
                Ok(l)
            }
            _ => {
                let mut l = self.join_args(&t.args, env, pc, visited)?;
                for cs in &t.cases {
                    if let Some(b) = cs.body.as_deref() {
                        let cl = self.label(b, env, pc, visited)?;
                        l = FlowLabel::leaf(l.level.join(cl.level));
                    }
                }
                Ok(l)
            }
        }
    }

    fn check_callee(
        &self,
        span: hi_base::Span,
        callee: &Decl,
        arg_labels: &[FlowLabel],
        pc: SecLevel,
        visited: &mut DetHashSet<(String, SecLevel, Vec<SecLevel>)>,
    ) -> Result<FlowLabel, KernelError> {
        let mut combined = pc;
        for al in arg_labels {
            combined = combined.join(al.level);
        }
        let Some(body) = callee.body.as_deref() else {
            self.check_sink_row(span, &callee.effect, combined, &callee.name)?;
            return Ok(FlowLabel::leaf(combined));
        };
        if arg_labels.len() < callee.params.len() {
            self.check_sink_row(span, &callee.effect, combined, &callee.name)?;
            return Ok(FlowLabel::leaf(combined));
        }
        let key = (
            callee.name.clone(),
            pc,
            arg_labels.iter().map(|a| a.level).collect::<Vec<_>>(),
        );
        if !visited.insert(key.clone()) {
            self.check_sink_row(span, &callee.effect, combined, &callee.name)?;
            return Ok(FlowLabel::leaf(combined));
        }
        let mut callee_env: DetHashMap<String, FlowLabel> = det_map();
        for (p, al) in callee.params.iter().zip(arg_labels) {
            callee_env.insert(p.name.clone(), al.raise(pc));
        }
        let res = self.label(body, &callee_env, pc, visited)?;
        visited.remove(&key);
        Ok(res)
    }

    fn join_args(
        &self,
        args: &[Term],
        env: &DetHashMap<String, FlowLabel>,
        pc: SecLevel,
        visited: &mut DetHashSet<(String, SecLevel, Vec<SecLevel>)>,
    ) -> Result<FlowLabel, KernelError> {
        let mut level = pc;
        for a in args {
            let l = self.label(a, env, pc, visited)?;
            level = level.join(l.level);
        }
        Ok(FlowLabel::leaf(level))
    }

    fn bind_pattern(
        &self,
        p: &Pattern,
        s: &FlowLabel,
        scope: &mut DetHashMap<String, FlowLabel>,
    ) {
        match p.kind {
            PatternKind::Var => {
                scope.insert(p.name.clone(), s.clone());
            }
            PatternKind::Tuple => {
                for (i, a) in p.args.iter().enumerate() {
                    let part = s
                        .parts
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| FlowLabel::leaf(s.level));
                    self.bind_pattern(a, &part, scope);
                }
            }
            PatternKind::Ctor => {
                let fields = &p.args[p.implicit.min(p.args.len())..];
                for (i, a) in fields.iter().enumerate() {
                    let part = if s.parts.len() == fields.len() {
                        s.parts[i].clone()
                    } else {
                        FlowLabel::leaf(s.level)
                    };
                    self.bind_pattern(a, &part, scope);
                }
            }
            _ => {
                let mut names = det_set();
                pattern_names(p, &mut names);
                for n in names {
                    scope.insert(n, FlowLabel::leaf(s.level));
                }
            }
        }
    }

    fn single_shape(&self, m: &Term) -> bool {
        m.cases.len() == 1 && self.irrefutable(m.cases[0].pattern.as_ref())
    }

    fn irrefutable(&self, p: Option<&Pattern>) -> bool {
        let Some(p) = p else { return true };
        match p.kind {
            PatternKind::Var | PatternKind::Wildcard => return true,
            PatternKind::Tuple => {}
            PatternKind::Ctor => {
                let Some(info) = self.ctx.env.ctor_data(&p.name) else {
                    return false;
                };
                if info.ctors.len() != 1 {
                    return false;
                }
            }
            _ => return false,
        }
        p.args.iter().all(|a| self.irrefutable(Some(a)))
    }
}

// ---------------------------------------------------------------------------
// Constant-Time Non-Interference (`constant_time(term)`)
// ---------------------------------------------------------------------------

/// Enforces `constant_time(term)` contracts in `hi-kernel`: no value derived from
/// any secret/marked term may control a branch (`if`, refutable `match`), an array /
/// string / matrix / MMIO memory index, or a variable-latency division/modulo op,
/// including interprocedurally through callees.
pub fn check_constant_time(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    let mut secret_params: DetHashSet<String> = det_set();
    let mut secret_terms: Vec<Term> = Vec::new();
    let param_names: DetHashSet<&str> = d.params.iter().map(|b| b.name.as_str()).collect();
    let mut has_ct = false;

    for c in &d.contracts {
        if c.kind != "constant_time" {
            continue;
        }
        has_ct = true;
        if let Some(term) = c.term.as_deref() {
            if term.kind == TermKind::Var {
                if !param_names.contains(term.name.as_str()) {
                    return Err(KernelError::type_err(
                        c.span,
                        format!(
                            "constant_time source {} is not a parameter of {}",
                            term.name, d.name
                        ),
                    ));
                }
                secret_params.insert(term.name.clone());
            } else {
                secret_terms.push(term.clone());
            }
        } else if !c.text.trim().is_empty() {
            let name = c.text.trim();
            if !param_names.contains(name) {
                return Err(KernelError::type_err(
                    c.span,
                    format!("constant_time source {name} is not a parameter of {}", d.name),
                ));
            }
            secret_params.insert(name.to_string());
        } else {
            return Err(KernelError::type_err(
                c.span,
                format!("malformed constant_time contract on {}", d.name),
            ));
        }
    }
    if !has_ct {
        return Ok(());
    }
    let Some(body) = d.body.as_deref() else {
        return Err(KernelError::type_err(
            d.span,
            format!("constant_time on {} needs a body", d.name),
        ));
    };
    let mut env: DetHashMap<String, FlowLabel> = det_map();
    for b in &d.params {
        let lvl = if secret_params.contains(&b.name) {
            SecLevel::Secret
        } else {
            SecLevel::Public
        };
        env.insert(b.name.clone(), FlowLabel::leaf(lvl));
    }
    let ct = CtChecker {
        decl: d,
        ctx,
        secret_terms,
    };
    let mut visited = det_set();
    ct.check_term(body, &env, &mut visited)?;
    Ok(())
}

struct CtChecker<'a> {
    decl: &'a Decl,
    ctx: &'a Ctx<'a>,
    secret_terms: Vec<Term>,
}

impl<'a> CtChecker<'a> {
    fn is_marked_term(&self, t: &Term) -> bool {
        self.secret_terms.iter().any(|st| alpha_equal(t, st))
    }

    fn single_shape(&self, m: &Term) -> bool {
        fn irrefutable(ctx: &Ctx<'_>, p: Option<&Pattern>) -> bool {
            let Some(p) = p else { return true };
            match p.kind {
                PatternKind::Var | PatternKind::Wildcard => return true,
                PatternKind::Tuple => {}
                PatternKind::Ctor => {
                    let Some(info) = ctx.env.ctor_data(&p.name) else {
                        return false;
                    };
                    if info.ctors.len() != 1 {
                        return false;
                    }
                }
                _ => return false,
            }
            p.args.iter().all(|a| irrefutable(ctx, Some(a)))
        }
        m.cases.len() == 1 && irrefutable(self.ctx, m.cases[0].pattern.as_ref())
    }

    fn bind_pattern(
        p: &Pattern,
        s: &FlowLabel,
        scope: &mut DetHashMap<String, FlowLabel>,
    ) {
        match p.kind {
            PatternKind::Var => {
                scope.insert(p.name.clone(), s.clone());
            }
            PatternKind::Tuple => {
                for (i, a) in p.args.iter().enumerate() {
                    let part = s
                        .parts
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| FlowLabel::leaf(s.level));
                    Self::bind_pattern(a, &part, scope);
                }
            }
            PatternKind::Ctor => {
                let fields = &p.args[p.implicit.min(p.args.len())..];
                for (i, a) in fields.iter().enumerate() {
                    let part = if s.parts.len() == fields.len() {
                        s.parts[i].clone()
                    } else {
                        FlowLabel::leaf(s.level)
                    };
                    Self::bind_pattern(a, &part, scope);
                }
            }
            _ => {
                let mut names = det_set();
                pattern_names(p, &mut names);
                for n in names {
                    scope.insert(n, FlowLabel::leaf(s.level));
                }
            }
        }
    }

    fn check_term(
        &self,
        t: &Term,
        env: &DetHashMap<String, FlowLabel>,
        visited: &mut DetHashSet<(String, Vec<SecLevel>)>,
    ) -> Result<FlowLabel, KernelError> {
        let marked = self.is_marked_term(t);
        let res = match t.kind {
            TermKind::Var => {
                if let Some(l) = env.get(&t.name) {
                    l.clone()
                } else {
                    FlowLabel::leaf(SecLevel::Public)
                }
            }
            TermKind::Lit
            | TermKind::Unit
            | TermKind::Type
            | TermKind::Prop
            | TermKind::SProp
            | TermKind::Con
            | TermKind::Pi
            | TermKind::Sigma
            | TermKind::Refine
            | TermKind::Proof
            | TermKind::Assume => FlowLabel::leaf(SecLevel::Public),
            TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                let v = self.check_term(&t.args[0], env, visited)?;
                let mut inner = env.clone();
                inner.insert(t.binds[0].name.clone(), v);
                self.check_term(&t.args[1], &inner, visited)?
            }
            TermKind::Lam => {
                let mut inner = env.clone();
                for b in &t.binds {
                    inner.insert(b.name.clone(), FlowLabel::leaf(SecLevel::Public));
                }
                let mut lvl = SecLevel::Public;
                for a in &t.args {
                    lvl = lvl.join(self.check_term(a, &inner, visited)?.level);
                }
                FlowLabel::leaf(lvl)
            }
            TermKind::If if t.args.len() == 3 => {
                let c = self.check_term(&t.args[0], env, visited)?;
                if c.level == SecLevel::Secret {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "constant_time violation in {}: branch condition depends on secret",
                            self.decl.name
                        ),
                    ));
                }
                let a = self.check_term(&t.args[1], env, visited)?;
                let b = self.check_term(&t.args[2], env, visited)?;
                a.join(&b)
            }
            TermKind::Match if !t.args.is_empty() => {
                let s = self.check_term(&t.args[0], env, visited)?;
                if s.level == SecLevel::Secret && !self.single_shape(t) {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "constant_time violation in {}: match branches on secret scrutinee",
                            self.decl.name
                        ),
                    ));
                }
                let mut out: Option<FlowLabel> = None;
                for cs in &t.cases {
                    let mut scope = env.clone();
                    if let Some(ref p) = cs.pattern {
                        Self::bind_pattern(p, &s, &mut scope);
                    }
                    if let Some(body) = cs.body.as_deref() {
                        let l = self.check_term(body, &scope, visited)?;
                        out = Some(match out {
                            None => l,
                            Some(prev) => prev.join(&l),
                        });
                    }
                }
                out.unwrap_or_else(|| FlowLabel::leaf(SecLevel::Public))
            }
            TermKind::Prod => {
                let mut level = SecLevel::Public;
                let mut parts = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    let l = self.check_term(a, env, visited)?;
                    level = level.join(l.level);
                    parts.push(l);
                }
                FlowLabel { level, parts }
            }
            TermKind::Proj if t.args.len() == 1 => {
                let x = self.check_term(&t.args[0], env, visited)?;
                let idx = (t.value as usize).saturating_sub(1);
                if let Some(part) = x.parts.get(idx) {
                    part.clone()
                } else {
                    FlowLabel::leaf(x.level)
                }
            }
            TermKind::Prim => {
                let mut lvl = SecLevel::Public;
                for a in &t.args {
                    lvl = lvl.join(self.check_term(a, env, visited)?.level);
                }
                if matches!(
                    t.name.as_str(),
                    "/" | "%" | DIV_UNCHECKED | MOD_UNCHECKED | "fdiv"
                ) && lvl == SecLevel::Secret
                {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "constant_time violation in {}: secret operand to variable-latency {}",
                            self.decl.name, t.name
                        ),
                    ));
                }
                FlowLabel::leaf(lvl)
            }
            TermKind::App if !t.args.is_empty() => {
                let mut arg_labels = Vec::with_capacity(t.args.len() - 1);
                let mut joined = SecLevel::Public;
                for a in &t.args[1..] {
                    let l = self.check_term(a, env, visited)?;
                    joined = joined.join(l.level);
                    arg_labels.push(l);
                }
                // Check array indexing / allocation length with secret index.
                if let Some((aname, rt_args)) = array_call(t) {
                    let offset = t.args.len() - 1 - rt_args.len();
                    match aname {
                        "array_get"
                        | ARRAY_GET_UNCHECKED
                        | ARRAY_GET_LAST
                        | ARRAY_GET_LAST_UNCHECKED
                        | "array_set"
                        | ARRAY_SET_UNCHECKED
                        | ARRAY_SET_IN_PLACE
                        | ARRAY_SET_IN_PLACE_UNCHECKED
                        | "array_prefetch"
                            if rt_args.len() >= 2
                                && arg_labels[offset + 1].level == SecLevel::Secret =>
                        {
                            return Err(KernelError::type_err(
                                t.span,
                                format!(
                                    "constant_time violation in {}: secret-dependent array index in {aname}",
                                    self.decl.name
                                ),
                            ));
                        }
                        "array_new"
                            if !rt_args.is_empty()
                                && arg_labels[offset].level == SecLevel::Secret =>
                        {
                            return Err(KernelError::type_err(
                                t.span,
                                format!(
                                    "constant_time violation in {}: secret-dependent allocation length in array_new",
                                    self.decl.name
                                ),
                            ));
                        }
                        "array_resize"
                            if rt_args.len() >= 2
                                && arg_labels[offset + 1].level == SecLevel::Secret =>
                        {
                            return Err(KernelError::type_err(
                                t.span,
                                format!(
                                    "constant_time violation in {}: secret-dependent length in array_resize",
                                    self.decl.name
                                ),
                            ));
                        }
                        _ => {}
                    }
                }
                if t.args[0].kind == TermKind::Var && !env.contains_key(&t.args[0].name) {
                    let hname = &t.args[0].name;
                    if hname == "string_byte"
                        && arg_labels.len() >= 2
                        && arg_labels[1].level == SecLevel::Secret
                    {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "constant_time violation in {}: secret-dependent string index",
                                self.decl.name
                            ),
                        ));
                    }
                    if hname == "matrix_get"
                        && arg_labels.len() >= 3
                        && (arg_labels[1].level == SecLevel::Secret
                            || arg_labels[2].level == SecLevel::Secret)
                    {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "constant_time violation in {}: secret-dependent matrix index",
                                self.decl.name
                            ),
                        ));
                    }
                    if let Some(mmio) = mmio_builtin(hname)
                        && !mmio.barrier
                    {
                        let addr_idx = if t.args.len() == mmio.arity() + 2 {
                            Some(2)
                        } else if t.args.len() == mmio.arity() + 1 {
                            Some(1)
                        } else {
                            None
                        };
                        if let Some(idx) = addr_idx
                            && arg_labels.get(idx).is_some_and(|l| l.level == SecLevel::Secret)
                        {
                            return Err(KernelError::type_err(
                                t.span,
                                format!(
                                    "constant_time violation in {}: secret-dependent MMIO address in {hname}",
                                    self.decl.name
                                ),
                            ));
                        }
                    }
                    if let Some(ci) = self.ctx.env.ctor_info.get(hname)
                        && t.args.len() > ci.fields.len()
                    {
                        let start = arg_labels.len() - ci.fields.len();
                        let parts = arg_labels[start..].to_vec();
                        let level = parts
                            .iter()
                            .fold(SecLevel::Public, |acc, l| acc.join(l.level));
                        return Ok(if marked {
                            FlowLabel::leaf(SecLevel::Secret)
                        } else {
                            FlowLabel { level, parts }
                        });
                    }
                    if let Some(callee) = self.ctx.env.functions.get(hname).copied()
                        && let Some(cbody) = callee.body.as_deref()
                        && arg_labels.len() >= callee.params.len()
                        && joined == SecLevel::Secret
                    {
                        let key = (
                            callee.name.clone(),
                            arg_labels.iter().map(|l| l.level).collect::<Vec<_>>(),
                        );
                        if visited.insert(key.clone()) {
                            let mut callee_env = det_map();
                            for (p, al) in callee.params.iter().zip(&arg_labels) {
                                callee_env.insert(p.name.clone(), al.clone());
                            }
                            let ct_callee = CtChecker {
                                decl: self.decl,
                                ctx: self.ctx,
                                secret_terms: Vec::new(),
                            };
                            let out = ct_callee.check_term(cbody, &callee_env, visited)?;
                            visited.remove(&key);
                            return Ok(if marked {
                                out.raise(SecLevel::Secret)
                            } else {
                                out
                            });
                        }
                    }
                }
                let head_l = self.check_term(&t.args[0], env, visited)?;
                FlowLabel::leaf(joined.join(head_l.level))
            }
            _ => {
                let mut lvl = SecLevel::Public;
                for a in &t.args {
                    lvl = lvl.join(self.check_term(a, env, visited)?.level);
                }
                for cs in &t.cases {
                    if let Some(b) = cs.body.as_deref() {
                        lvl = lvl.join(self.check_term(b, env, visited)?.level);
                    }
                }
                FlowLabel::leaf(lvl)
            }
        };
        Ok(if marked {
            res.raise(SecLevel::Secret)
        } else {
            res
        })
    }
}
