//! ACUI effect rows, independent `effect_of` recomputation, handler admission
//! (including one-shot `max_resumes <= 1`), ordered grade semiring comparison,
//! constructor byte model, and resource contracts (`no_alloc`, `no_syscall`,
//! `no_race`, `allocation ≤ g`, `stack ≤ g`).

use hi_base::{DetHashMap, DetHashSet, GradeOp, Mult, det_map, det_set};

use crate::ast::{
    Binding, Decl, Grade, KernelError, LinExpr, Pattern, PatternKind, Row, SPAWN_ROW_VAR, Term,
    TermKind, bool_type, con, effect_base, effect_label_name, exn_label, int_type, pi_head,
    split_label, subst_term, type_base, unit_type, unwrap_computation, var_term, visit_terms,
};
use crate::formula::{
    add_lin_checked, app_key, is_const_lin, lin_atom, lin_const, monomial_factors, mul_lin,
    parse_lin_text, parse_num,
};
pub use crate::resources::{ByteModel, allocation_bound, check_contracts};
use crate::typecheck::{check_type, infer, pattern_context, subsumes};
use crate::{Ctx, KEnv, Oracle};

pub const ROW_TAIL_SEP: &str = "+";

#[allow(non_snake_case)]
pub fn ATOMIC_ROW() -> Row {
    Row::single("atom")
}

// ---------------------------------------------------------------------------
// ACUI Effect Rows
// ---------------------------------------------------------------------------

pub fn row_tails(r: &Row) -> Vec<&str> {
    if r.tail.is_empty() {
        Vec::new()
    } else {
        r.tail.split(ROW_TAIL_SEP).collect()
    }
}

pub fn join_tails(mut tails: Vec<&str>) -> String {
    if tails.is_empty() {
        return String::new();
    }
    tails.sort();
    tails.dedup();
    tails.join(ROW_TAIL_SEP)
}

pub fn row_union(a: &Row, b: &Row) -> Row {
    let mut labels = Vec::with_capacity(a.labels.len() + b.labels.len());
    labels.extend(a.labels.iter().cloned());
    labels.extend(b.labels.iter().cloned());
    let (tail, closed) = if a.tail.is_empty() && b.tail.is_empty() {
        (String::new(), a.closed && b.closed)
    } else if a.tail.is_empty() || a.tail == b.tail {
        (b.tail.clone(), false)
    } else if b.tail.is_empty() {
        (a.tail.clone(), false)
    } else {
        let mut ts = row_tails(a);
        ts.extend(row_tails(b));
        (join_tails(ts), false)
    };
    Row {
        labels,
        tail,
        closed,
    }
    .normalize()
}

pub fn row_subtract(r: &Row, labels: &DetHashSet<String>) -> Row {
    Row {
        labels: r
            .labels
            .iter()
            .filter(|l| !labels.contains(*l))
            .cloned()
            .collect(),
        tail: r.tail.clone(),
        closed: r.closed,
    }
    .normalize()
}

pub fn row_includes(have: &Row, need: &Row) -> bool {
    for l in &need.labels {
        if !have.contains(l) {
            return false;
        }
    }
    if need.tail.is_empty() || need.tail == have.tail {
        return true;
    }
    let have_tails = row_tails(have);
    row_tails(need).iter().all(|v| have_tails.contains(v))
}

pub fn label_base(label: &str) -> &str {
    label.split(['<', '[']).next().unwrap_or(label)
}

pub fn row_mentions<'a>(r: &'a Row, bases: &[&str]) -> Option<&'a str> {
    r.labels
        .iter()
        .find(|l| bases.contains(&label_base(l)))
        .map(String::as_str)
}

pub fn match_rows(want: &Row, have: &Row, s: &mut DetHashMap<String, Row>) {
    let extra = Row {
        labels: have
            .labels
            .iter()
            .filter(|l| !want.contains(l))
            .cloned()
            .collect(),
        tail: have.tail.clone(),
        closed: false,
    }
    .normalize();
    for v in row_tails(want) {
        s.entry(v.to_string())
            .and_modify(|prev| *prev = row_union(prev, &extra))
            .or_insert_with(|| extra.clone());
    }
}

pub fn row_subst(r: &Row, s: &DetHashMap<String, Row>) -> Row {
    if r.tail.is_empty() || s.is_empty() {
        return r.normalize();
    }
    let mut labels = r.labels.clone();
    let mut tails: Vec<&str> = Vec::new();
    for v in row_tails(r) {
        if let Some(sol) = s.get(v) {
            labels.extend(sol.labels.iter().cloned());
            tails.extend(row_tails(sol));
        } else {
            tails.push(v);
        }
    }
    let tail = join_tails(tails);
    let closed = tail.is_empty();
    Row {
        labels,
        tail,
        closed,
    }
    .normalize()
}

pub fn latent_row(pi: &Term) -> Row {
    if pi.binds.len() > 1 {
        return Row::empty();
    }
    let mut r = pi.effect.clone();
    if let Some(a0) = pi.args.first()
        && a0.kind == TermKind::Computation
    {
        r = row_union(&r, &a0.effect);
    }
    r
}

pub fn latent_grade(pi: &Term) -> Grade {
    if pi.binds.len() > 1 {
        Grade::default()
    } else {
        pi.grade.clone()
    }
}

pub fn has_open_row(t: &Term) -> bool {
    if matches!(t.kind, TermKind::Pi | TermKind::Computation) && !t.effect.tail.is_empty() {
        return true;
    }
    t.args.iter().any(has_open_row)
        || t.binds
            .iter()
            .any(|b| b.ty.as_deref().is_some_and(has_open_row))
}

pub fn subst_rows(t: &Term, s: &DetHashMap<String, Row>) -> Term {
    if s.is_empty() || !has_open_row(t) {
        return t.clone();
    }
    let mut c = t.clone();
    if matches!(c.kind, TermKind::Pi | TermKind::Computation) {
        c.effect = row_subst(&c.effect, s);
    }
    c.args = t.args.iter().map(|a| subst_rows(a, s)).collect();
    c.binds = t
        .binds
        .iter()
        .map(|b| {
            let mut nb = b.clone();
            nb.ty = b.ty.as_deref().map(|ty| Box::new(subst_rows(ty, s)));
            nb
        })
        .collect();
    c
}

pub fn row_instantiation(param: &Term, arg: &Term, s: &mut DetHashMap<String, Row>) {
    let mut p = unwrap_computation(param).clone();
    let mut a = unwrap_computation(arg).clone();
    while p.kind == TermKind::Pi && a.kind == TermKind::Pi {
        let want = latent_row(&p);
        if !want.tail.is_empty() {
            match_rows(&want, &latent_row(&a), s);
        }
        let (Some((_, pr)), Some((_, ar))) = (pi_head(&p), pi_head(&a)) else {
            return;
        };
        p = unwrap_computation(&pr).clone();
        a = unwrap_computation(&ar).clone();
    }
}

pub fn check_row_bounds(
    rows: &DetHashMap<String, Row>,
    native: impl Fn(&str) -> bool,
) -> Result<(), KernelError> {
    let Some(sol) = rows.get(SPAWN_ROW_VAR) else {
        return Ok(());
    };
    const THREAD_EFFECTS: &str = "alloc, ffi, io, par, shared and std::io's native Io";
    if !sol.tail.is_empty() {
        return Err(KernelError::msg(format!(
            "spawn's function performs the effects of row variable {}, which a spawned thread cannot run: its row must name only {THREAD_EFFECTS}",
            sol.tail.replace(ROW_TAIL_SEP, ", ")
        )));
    }
    for l in &sol.labels {
        let allowed = matches!(
            label_base(l),
            "alloc" | "ffi" | "io" | "par" | "shared"
        ) || {
            let (eff, _) = split_label(l);
            effect_base(eff) == "Io" && native(effect_base(eff))
        };
        if !allowed {
            return Err(KernelError::msg(format!(
                "spawn's function performs {l}, which a spawned thread cannot run: its row must name only {THREAD_EFFECTS}"
            )));
        }
    }
    Ok(())
}

pub fn instantiate_effect(ty: &Term, inst: &[Binding]) -> Term {
    let mut cur = ty.clone();
    for b in inst {
        if let Some(arg) = b.ty.as_deref() {
            cur = subst_term(&cur, &b.name, arg);
        }
    }
    cur
}

pub fn instance_label(eff_base: &str, inst: &[Binding]) -> String {
    if inst.is_empty() {
        return eff_base.to_string();
    }
    let parts: Vec<String> = inst
        .iter()
        .map(|b| {
            b.ty.as_deref()
                .map_or_else(|| "_".to_string(), ToString::to_string)
        })
        .collect();
    format!("{eff_base}<{}>", parts.join(", "))
}

// ---------------------------------------------------------------------------
// Independent Effect Recomputation (`effect_of`)
// ---------------------------------------------------------------------------

/// Recomputes the effect row of `t` independently of elaborator annotations.
pub fn effect_of(ctx: &Ctx<'_>, t: &Term) -> Result<Row, KernelError> {
    match t.kind {
        TermKind::Lam
        | TermKind::Pi
        | TermKind::Type
        | TermKind::Prop
        | TermKind::SProp
        | TermKind::Con
        | TermKind::Sigma
        | TermKind::Refine
        | TermKind::Proof
        | TermKind::Assume
        | TermKind::Lit
        | TermKind::Unit => Ok(Row::empty()),
        TermKind::Var => {
            if ctx.lookup(&t.name).is_some() {
                return Ok(Row::empty());
            }
            if let Some(g) = ctx.env.global_type(&t.name)
                && unwrap_computation(&g).kind != TermKind::Pi
            {
                return Ok(g.effect);
            }
            Ok(Row::empty())
        }
        TermKind::Perform => {
            let label = if t.name == "throw" && t.args.len() == 1 {
                let payload = infer(ctx, &t.args[0])?;
                exn_label(&payload)
            } else {
                t.name.clone()
            };
            let sub = effect_of_all(ctx, &t.args)?;
            Ok(row_union(&Row::single(label), &sub))
        }
        TermKind::Atomic => {
            let sub = effect_of_all(ctx, &t.args)?;
            Ok(row_union(&sub, &ATOMIC_ROW()))
        }
        TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
            let v = effect_of(ctx, &t.args[0])?;
            let inner = ctx.bind(
                t.binds[0].name.clone(),
                t.binds[0].ty.as_deref().cloned(),
                t.binds[0].mult,
            );
            let b = effect_of(&inner, &t.args[1])?;
            Ok(row_union(&v, &b))
        }
        TermKind::NewRegion if !t.binds.is_empty() && !t.args.is_empty() => {
            let inner = ctx.bind(
                t.binds[0].name.clone(),
                Some(crate::ast::con("Region")),
                Mult::Linear,
            );
            effect_of(&inner, &t.args[0])
        }
        TermKind::Borrow if !t.binds.is_empty() && !t.args.is_empty() => {
            let name = &t.binds[0].name;
            let ty = t
                .binds[0]
                .ty
                .as_deref()
                .cloned()
                .or_else(|| ctx.lookup(name).and_then(|b| b.ty.clone()));
            let inner = ctx.bind(name.clone(), ty, Mult::Unrestricted);
            effect_of(&inner, &t.args[0])
        }
        TermKind::App => {
            let r = effect_of_all(ctx, &t.args)?;
            if t.args.is_empty() {
                return Ok(r);
            }
            let mut fn_ty = if t.args[0].kind == TermKind::Var {
                ctx.lookup(&t.args[0].name)
                    .and_then(|b| b.ty.clone())
                    .or_else(|| ctx.env.global_type(&t.args[0].name))
            } else {
                None
            };
            let mut latent = Row::empty();
            let mut inst = det_map();
            for arg in &t.args[1..] {
                let Some(ct) = fn_ty else { break };
                let u = unwrap_computation(&ct).clone();
                if u.kind != TermKind::Pi {
                    break;
                }
                latent = row_union(&latent, &latent_row(&u));
                if let Some((b, rest)) = pi_head(&u) {
                    if let (Some(bt), Ok(at)) = (b.ty.as_deref(), infer(ctx, arg)) {
                        row_instantiation(bt, &at, &mut inst);
                    }
                    fn_ty = Some(rest);
                } else {
                    break;
                }
            }
            Ok(row_union(&r, &row_subst(&latent, &inst)))
        }
        TermKind::Handle if !t.args.is_empty() => {
            let body = effect_of(ctx, &t.args[0])?;
            if let Some(h_arg) = t.args.get(1) {
                let (h_ref, params_row) = if h_arg.kind == TermKind::App && !h_arg.args.is_empty() {
                    (&h_arg.args[0], effect_of_all(ctx, &h_arg.args[1..])?)
                } else {
                    (h_arg, Row::empty())
                };
                if h_ref.kind == TermKind::Var
                    && let Some(h) = ctx.env.handlers.get(&h_ref.name)
                {
                    let ops: DetHashSet<String> =
                        h.clauses.iter().map(|c| c.name.clone()).collect();
                    let discharged = discharged_labels(ctx.env, &body, &ops);
                    let rem = row_subtract(&body, &discharged);
                    return Ok(row_union(&row_union(&rem, &h.effect), &params_row));
                }
            }
            Ok(body)
        }
        TermKind::Match if !t.args.is_empty() => {
            let mut r = effect_of(ctx, &t.args[0])?;
            let scrut_ty = infer(ctx, &t.args[0]).ok();
            for c in &t.cases {
                let inner = if let Some(ref st) = scrut_ty {
                    let (ic, absurd) =
                        pattern_context(ctx, c.pattern.as_ref(), unwrap_computation(st), Some(&t.args[0]))?;
                    if absurd {
                        continue;
                    }
                    ic
                } else {
                    ctx.clone()
                };
                if let Some(b) = c.body.as_deref() {
                    r = row_union(&r, &effect_of(&inner, b)?);
                }
            }
            Ok(r)
        }
        _ => {
            let mut r = effect_of_all(ctx, &t.args)?;
            for c in &t.cases {
                if let Some(b) = c.body.as_deref() {
                    r = row_union(&r, &effect_of(ctx, b)?);
                }
            }
            Ok(r)
        }
    }
}

fn effect_of_all(ctx: &Ctx<'_>, args: &[Term]) -> Result<Row, KernelError> {
    let mut r = Row::empty();
    for a in args {
        r = row_union(&r, &effect_of(ctx, a)?);
    }
    Ok(r)
}

fn discharged_labels(
    env: &KEnv<'_>,
    body: &Row,
    clause_ops: &DetHashSet<String>,
) -> DetHashSet<String> {
    let mut out = det_set();
    for l in &body.labels {
        if clause_ops.contains(l) {
            out.insert(l.clone());
            continue;
        }
        // Match bare op name `op` against qualified `E.op` (or vice versa) when unambiguous
        let (leff, lop) = split_label(l);
        for c in clause_ops {
            let (ceff, cop) = split_label(c);
            if cop == lop
                && (leff.is_empty()
                    || ceff.is_empty()
                    || effect_base(leff) == effect_base(ceff))
                && (!leff.is_empty() || env.find_operation(lop).is_some())
            {
                out.insert(l.clone());
            }
        }
        // An effect label `E`, `E<...>`, or `state<E>` is discharged when the handler
        // covers every operation declared by effect `E`.
        let inner_eff = l
            .strip_prefix("state<")
            .and_then(|s| s.strip_suffix('>'))
            .unwrap_or(l.as_str());
        let eff_name = effect_base(inner_eff);
        if let Some(ops) = env.effects.get(eff_name)
            && !ops.is_empty()
            && ops.iter().all(|op| {
                clause_ops.iter().any(|c| {
                    let (ceff, cop) = split_label(c);
                    cop == op.name && (ceff.is_empty() || effect_base(ceff) == eff_name)
                })
            })
        {
            out.insert(l.clone());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Handler Admission (`check_handler`, one-shot `max_resumes <= 1`)
// ---------------------------------------------------------------------------

const ANSWER_PLACEHOLDER_PREFIX: &str = "$answer%";

fn answer_placeholder(name: &str) -> Term {
    con(format!("{ANSWER_PLACEHOLDER_PREFIX}{name}"))
}

pub(crate) fn is_answer_placeholder(t: &Term) -> bool {
    let u = unwrap_computation(t);
    u.kind == TermKind::Con && u.name.starts_with(ANSWER_PLACEHOLDER_PREFIX)
}

/// Computes the maximum number of times `t` may execute `resume` along any path.
/// A `resume` inside a lambda counts as unbounded (`2`, failing one-shot `<= 1`).
pub fn max_resumes(t: &Term) -> usize {
    match t.kind {
        TermKind::Resume => 1 + t.args.iter().map(max_resumes).sum::<usize>(),
        TermKind::Lam => {
            if t.args.iter().map(max_resumes).sum::<usize>() > 0 {
                2
            } else {
                0
            }
        }
        TermKind::If if t.args.len() == 3 => {
            max_resumes(&t.args[0]) + max_resumes(&t.args[1]).max(max_resumes(&t.args[2]))
        }
        TermKind::Match if !t.args.is_empty() => {
            let scrut = max_resumes(&t.args[0]);
            let arm_max = t
                .cases
                .iter()
                .filter_map(|c| c.body.as_deref())
                .map(max_resumes)
                .max()
                .unwrap_or(0);
            scrut + arm_max
        }
        _ => t.args.iter().map(max_resumes).sum(),
    }
}

pub fn check_handler(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    let mut inst = Vec::with_capacity(d.fields.len());
    for (i, f) in d.fields.iter().enumerate() {
        let Some(ft) = f.ty.as_deref() else {
            return Err(KernelError::msg(format!(
                "handler instance argument {i} has no type"
            )));
        };
        check_type(ctx, ft)?;
        inst.push(Binding::new(f.name.clone(), Mult::Erased, ft.clone()));
    }
    let answer = d
        .result
        .as_deref()
        .cloned()
        .unwrap_or_else(|| answer_placeholder(&d.name));
    let multishot = d.is_multishot();
    let mut seen = det_set();
    for c in &d.clauses {
        let Some(body) = c.body.as_deref() else {
            return Err(KernelError::msg("a clause has no body"));
        };
        if !seen.insert(c.name.clone()) {
            return Err(KernelError::msg(format!("two clauses handle {}", c.name)));
        }
        let op = ctx.env.find_operation(&c.name).ok_or_else(|| {
            KernelError::msg(format!("clause {} handles no declared operation", c.name))
        })?;
        let (eff, _) = split_label(&c.name);
        if !eff.is_empty() {
            let want = instance_label(effect_base(eff), &inst);
            if eff != want {
                return Err(KernelError::msg(format!(
                    "clause {} handles an instance other than the handler's {want}",
                    c.name
                )));
            }
        }
        let op_ty = op.ty.as_deref().ok_or_else(|| {
            KernelError::msg(format!("operation {} has no type", c.name))
        })?;
        let mut ty = instantiate_effect(op_ty, &inst);
        while let Some((b, rest)) = pi_head(&ty) {
            if !b.implicit {
                break;
            }
            ty = rest;
        }
        let mut ck = ctx.clone();
        for (i, p) in c.patterns.iter().enumerate() {
            let Some((b, rest)) = pi_head(&ty) else {
                return Err(KernelError::msg(format!(
                    "clause {} binds {} arguments; the operation takes {i}",
                    c.name,
                    c.patterns.len()
                )));
            };
            match p {
                Some(pat) if pat.kind == PatternKind::Var => {
                    ck = ck.bind(pat.name.clone(), b.ty.as_deref().cloned(), b.mult);
                    ty = subst_term(&rest, &b.name, &var_term(&pat.name));
                }
                None | Some(Pattern { kind: PatternKind::Wildcard, .. }) => {
                    ty = rest;
                }
                Some(pat) => {
                    let param_ty = b.ty.as_deref().cloned().unwrap_or_else(unit_type);
                    if pat.kind == PatternKind::Literal {
                        let lit_ty = if pat.lit == "true" || pat.lit == "false" {
                            bool_type()
                        } else if parse_num(&pat.lit).is_ok() {
                            int_type()
                        } else {
                            con("String")
                        };
                        if !subsumes(&ck, &lit_ty, &param_ty) {
                            return Err(KernelError::msg(format!(
                                "clause {} literal pattern {} does not match parameter type {param_ty}",
                                c.name, pat.lit
                            )));
                        }
                    } else {
                        let before_len = ck.locals.len();
                        let (mut next_ck, _absurd) =
                            pattern_context(&ck, Some(pat), &param_ty, None)?;
                        for lb in &mut next_ck.locals[before_len..] {
                            lb.mult = b.mult.mul(lb.mult);
                        }
                        ck = next_ck;
                    }
                    ty = rest;
                }
            }
        }
        if let Some((b, _)) = pi_head(&ty)
            && !b.implicit
        {
            return Err(KernelError::msg(format!(
                "clause {} binds {} arguments; the operation takes more",
                c.name,
                c.patterns.len()
            )));
        }
        let k_mult = if multishot {
            Mult::Unrestricted
        } else {
            Mult::Linear
        };
        let mut k_binds = vec![Binding::new(
            "_",
            Mult::Unrestricted,
            unwrap_computation(&ty).clone(),
        )];
        for p in &d.params {
            if let Some(pt) = p.ty.as_deref() {
                k_binds.push(Binding::new("_", Mult::Unrestricted, pt.clone()));
            }
        }
        let k_ty = Term {
            kind: TermKind::Pi,
            binds: k_binds,
            args: vec![answer.clone()],
            ..Term::default()
        };
        ck = ck.bind("k".to_string(), Some(k_ty), k_mult);
        if !multishot && max_resumes(body) > 1 {
            return Err(KernelError::msg(format!(
                "clause {} resumes its one-shot continuation more than once",
                c.name
            )));
        }
        let mut bad: Option<KernelError> = None;
        visit_terms(body, &mut |t| {
            if bad.is_some() || t.kind != TermKind::Resume {
                return bad.is_none();
            }
            let params = &t.args[1..];
            if !params.is_empty() && params.len() != d.params.len() {
                bad = Some(KernelError::msg(format!(
                    "clause {} resumes with {} parameter values; the handler has {}",
                    c.name,
                    params.len(),
                    d.params.len()
                )));
                return false;
            }
            true
        });
        if let Some(e) = bad {
            return Err(e);
        }
        let got = infer(&ck, body).map_err(|e| KernelError::msg(format!("clause {}: {e}", c.name)))?;
        let clause_row = effect_of(&ck, body)
            .map_err(|e| KernelError::msg(format!("clause {}: {e}", c.name)))?;
        if !row_includes(&d.effect, &clause_row) {
            return Err(KernelError::msg(format!(
                "clause {} performs {clause_row} outside the handler's row {}",
                c.name, d.effect
            )));
        }
        if let Some(res) = d.result.as_deref()
            && !is_answer_placeholder(&got)
        {
            let g = unwrap_computation(&got);
            if !subsumes(&ck, g, res) {
                return Err(KernelError::msg(format!(
                    "clause {} answers {g}; the handler answers {res}",
                    c.name
                )));
            }
        }
    }
    Ok(())
}

/// Validates an `@[interrupt(n)]` handler declaration (specification §5.5 / C15):
/// valid 16-bit vector number, capability-only parameters, `Unit` return type,
/// non-partial / non-multishot, and closed effect row restricted to `{sbi}`.
pub fn check_interrupt_handler(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    if !d.has_attr("interrupt") {
        return Ok(());
    }
    let args = d.attr_args("interrupt").unwrap_or_default();
    if args.len() != 1 || args[0].parse::<u16>().is_err() {
        return Err(KernelError::type_err(
            d.span,
            format!(
                "interrupt handler {}: @[interrupt(n)] requires one 16-bit natural vector number",
                d.name
            ),
        ));
    }
    if d.kind != "fn" {
        return Err(KernelError::type_err(
            d.span,
            format!(
                "interrupt handler {}: @[interrupt] is valid only on fn declarations",
                d.name
            ),
        ));
    }
    if d.is_partial() || d.is_multishot() {
        return Err(KernelError::type_err(
            d.span,
            format!(
                "interrupt handler {}: cannot be partial or multishot",
                d.name
            ),
        ));
    }
    for p in &d.params {
        let is_cap = p
            .ty
            .as_deref()
            .map(|t| type_base(unwrap_computation(t)))
            .is_some_and(|t| t.kind == TermKind::Cap);
        if !is_cap {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "interrupt handler {}: parameter {} is not a capability",
                    d.name, p.name
                ),
            ));
        }
    }
    let is_unit = d
        .result
        .as_deref()
        .map(|t| type_base(unwrap_computation(t)))
        .is_some_and(|t| t.kind == TermKind::Unit || (t.kind == TermKind::Con && t.name == "Unit"));
    if !is_unit {
        return Err(KernelError::type_err(
            d.span,
            format!(
                "interrupt handler {}: return type must be Unit",
                d.name
            ),
        ));
    }
    let check_row = |row: &Row| -> Result<(), KernelError> {
        if !row.tail.is_empty() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "interrupt handler {}: effect row {row} must be closed",
                    d.name
                ),
            ));
        }
        for l in &row.labels {
            if effect_label_name(l) != "sbi" {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "interrupt handler {}: cannot perform {l} (may perform only sbi)",
                        d.name
                    ),
                ));
            }
        }
        Ok(())
    };
    check_row(&d.effect)?;
    if let Some(body) = d.body.as_deref() {
        let body_row = effect_of(ctx, body)?;
        check_row(&body_row)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Ordered Grade Semiring Operations
// ---------------------------------------------------------------------------

pub fn grade_seq(a: &Grade, b: &Grade) -> Grade {
    if a.op == GradeOp::Zero {
        return b.clone();
    }
    if b.op == GradeOp::Zero || b.op == GradeOp::One {
        return a.clone();
    }
    if a.op == GradeOp::One {
        return b.clone();
    }
    if a.op == GradeOp::Inf || b.op == GradeOp::Inf {
        return Grade::inf();
    }
    Grade {
        op: GradeOp::Mul,
        args: vec![a.clone(), b.clone()],
        ..Grade::default()
    }
}

pub fn grade_join(a: &Grade, b: &Grade) -> Grade {
    if a.op == GradeOp::Zero {
        return b.clone();
    }
    if b.op == GradeOp::Zero {
        return a.clone();
    }
    Grade {
        op: GradeOp::Max,
        args: vec![a.clone(), b.clone()],
        ..Grade::default()
    }
}

#[derive(Debug, Clone)]
pub(crate) enum GradeBound {
    Inf,
    Lin(LinExpr),
    Min(Box<GradeBound>, Box<GradeBound>),
    Max(Box<GradeBound>, Box<GradeBound>),
}

pub(crate) fn to_bound_with(
    g: &Grade,
    leaf: &dyn Fn(&Grade) -> Result<LinExpr, KernelError>,
) -> Result<GradeBound, KernelError> {
    match g.op {
        GradeOp::Zero => Ok(GradeBound::Lin(LinExpr::default())),
        GradeOp::One => Ok(GradeBound::Lin(lin_const(1))),
        GradeOp::Inf => Ok(GradeBound::Inf),
        GradeOp::Var | GradeOp::Ceil => Ok(GradeBound::Lin(leaf(g)?)),
        GradeOp::Literal => {
            let n = i64::try_from(g.value)
                .map_err(|_| KernelError::msg(format!("grade {} is out of range", g.value)))?;
            Ok(GradeBound::Lin(lin_const(n)))
        }
        GradeOp::Add | GradeOp::Mul | GradeOp::Min | GradeOp::Max => {
            if g.args.is_empty() {
                return Err(KernelError::msg(format!("grade {g} has no operands")));
            }
            let mut acc = to_bound_with(&g.args[0], leaf)?;
            for a in &g.args[1..] {
                let next = to_bound_with(a, leaf)?;
                acc = match g.op {
                    GradeOp::Add => add_bound(acc, next)?,
                    GradeOp::Mul => mul_bound(acc, next)?,
                    GradeOp::Min => min_max_bound(true, acc, next),
                    GradeOp::Max => min_max_bound(false, acc, next),
                    _ => unreachable!(),
                };
            }
            Ok(acc)
        }
    }
}

fn to_bound(g: &Grade, vars: &mut DetHashSet<String>) -> Result<GradeBound, KernelError> {
    let mut collected: Vec<String> = Vec::new();
    let res = to_bound_with(g, &|gr| match gr.op {
        GradeOp::Var => {
            let name = if gr.name.is_empty() {
                &gr.text
            } else {
                &gr.name
            };
            Ok(lin_atom(name))
        }
        GradeOp::Ceil => ceil_lin(&gr.text),
        _ => unreachable!(),
    })?;
    fn gather_vars(b: &GradeBound, out: &mut Vec<String>) {
        match b {
            GradeBound::Inf => {}
            GradeBound::Lin(l) => {
                for atom in l.coeff.keys() {
                    for x in monomial_factors(atom) {
                        out.push(x.to_string());
                    }
                }
            }
            GradeBound::Min(x, y) | GradeBound::Max(x, y) => {
                gather_vars(x, out);
                gather_vars(y, out);
            }
        }
    }
    gather_vars(&res, &mut collected);
    for v in collected {
        vars.insert(v);
    }
    Ok(res)
}

pub(crate) fn ceil_lin(text: &str) -> Result<LinExpr, KernelError> {
    let t = strip_parens(text.trim());
    for log_prefix in ["log₂", "log2"] {
        if let Some(inner) = t.strip_prefix(log_prefix) {
            let l = parse_lin_text(strip_parens(inner.trim()))?;
            if is_const_lin(&l) {
                if l.const_val <= 1 {
                    return Ok(LinExpr::default());
                }
                let bits = (u64::BITS - ((l.const_val - 1) as u64).leading_zeros()) as i64;
                return Ok(lin_const(bits));
            }
            return Ok(lin_atom(&app_key("log2", &[l])));
        }
    }
    let l = parse_lin_text(t)?;
    for atom in l.coeff.keys() {
        if atom.contains(['(', ')']) {
            return Err(KernelError::msg(format!(
                "⌈{text}⌉ is not linear arithmetic: {atom} is not a variable"
            )));
        }
    }
    Ok(l)
}

fn strip_parens(mut t: &str) -> &str {
    while t.starts_with('(') && t.ends_with(')') {
        let mut depth = 0usize;
        let mut encloses_all = true;
        for (i, ch) in t.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && i < t.len() - 1 {
                        encloses_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if !encloses_all {
            break;
        }
        t = t[1..t.len() - 1].trim();
    }
    t
}

fn min_max_bound(is_min: bool, a: GradeBound, b: GradeBound) -> GradeBound {
    match (&a, &b) {
        (GradeBound::Inf, _) => return if is_min { b } else { a },
        (_, GradeBound::Inf) => return if is_min { a } else { b },
        (GradeBound::Lin(la), GradeBound::Lin(lb)) if is_const_lin(la) && is_const_lin(lb) => {
            return if is_min == (la.const_val <= lb.const_val) {
                a
            } else {
                b
            };
        }
        _ => {}
    }
    if is_min {
        GradeBound::Min(Box::new(a), Box::new(b))
    } else {
        GradeBound::Max(Box::new(a), Box::new(b))
    }
}

fn add_bound(a: GradeBound, b: GradeBound) -> Result<GradeBound, KernelError> {
    match (a, b) {
        (GradeBound::Inf, _) | (_, GradeBound::Inf) => Ok(GradeBound::Inf),
        (GradeBound::Lin(mut la), GradeBound::Lin(lb)) => {
            add_lin_checked(&mut la, &lb, 1)?;
            Ok(GradeBound::Lin(la))
        }
        (GradeBound::Min(x, y), other) | (other, GradeBound::Min(x, y)) => Ok(min_max_bound(
            true,
            add_bound(*x, other.clone())?,
            add_bound(*y, other)?,
        )),
        (GradeBound::Max(x, y), other) | (other, GradeBound::Max(x, y)) => Ok(min_max_bound(
            false,
            add_bound(*x, other.clone())?,
            add_bound(*y, other)?,
        )),
    }
}

fn mul_bound(a: GradeBound, b: GradeBound) -> Result<GradeBound, KernelError> {
    let is_zero =
        |x: &GradeBound| matches!(x, GradeBound::Lin(l) if is_const_lin(l) && l.const_val == 0);
    if is_zero(&a) || is_zero(&b) {
        return Ok(GradeBound::Lin(LinExpr::default()));
    }
    match (a, b) {
        (GradeBound::Inf, _) | (_, GradeBound::Inf) => Ok(GradeBound::Inf),
        (GradeBound::Lin(la), GradeBound::Lin(lb)) => Ok(GradeBound::Lin(mul_lin(&la, &lb)?)),
        (GradeBound::Min(x, y), GradeBound::Lin(c))
        | (GradeBound::Lin(c), GradeBound::Min(x, y))
            if is_const_lin(&c) =>
        {
            let cb = GradeBound::Lin(c);
            Ok(min_max_bound(
                true,
                mul_bound(*x, cb.clone())?,
                mul_bound(*y, cb)?,
            ))
        }
        (GradeBound::Max(x, y), GradeBound::Lin(c))
        | (GradeBound::Lin(c), GradeBound::Max(x, y))
            if is_const_lin(&c) =>
        {
            let cb = GradeBound::Lin(c);
            Ok(min_max_bound(
                false,
                mul_bound(*x, cb.clone())?,
                mul_bound(*y, cb)?,
            ))
        }
        _ => Err(KernelError::msg(
            "non-linear grade product with min/max is outside linear arithmetic",
        )),
    }
}

impl GradeBound {
    pub(crate) fn paths(&self) -> Vec<(LinExpr, Vec<String>)> {
        match self {
            Self::Lin(l) => vec![(l.clone(), Vec::new())],
            Self::Max(a, b) => {
                let mut out = a.paths();
                out.extend(b.paths());
                out
            }
            Self::Min(a, b) => match (a.as_ref(), b.as_ref()) {
                (Self::Lin(x), Self::Lin(y)) => vec![
                    (x.clone(), vec![format!("{x} ≤ {y}")]),
                    (y.clone(), vec![format!("{y} < {x}")]),
                ],
                (Self::Inf, _) => b.paths(),
                _ => a.paths(),
            },
            Self::Inf => Vec::new(),
        }
    }

    pub(crate) fn goal(&self, amount: &LinExpr) -> Option<String> {
        match self {
            Self::Inf => None,
            Self::Lin(l) => {
                if let Ok(d) = crate::formula::lin_sub(amount, l)
                    && is_const_lin(&d)
                    && d.const_val <= 0
                {
                    return None; // trivially satisfied
                }
                Some(format!("{amount} ≤ {l}"))
            }
            Self::Min(a, b) => match (a.goal(amount), b.goal(amount)) {
                (None, x) | (x, None) => x,
                (Some(x), Some(y)) => Some(format!("({x}) ∧ ({y})")),
            },
            Self::Max(a, b) => match (a.goal(amount), b.goal(amount)) {
                (None, _) | (_, None) => None,
                (Some(x), Some(y)) => Some(format!("({x}) ∨ ({y})")),
            },
        }
    }
}

/// Checks `a ≤ b` in the ordered grade semiring using `oracle` (replay-only during admission).
pub fn grade_at_most(a: &Grade, b: &Grade, oracle: &Oracle<'_>) -> Result<(), KernelError> {
    let mut vars = det_set();
    let actual = to_bound(a, &mut vars)?;
    let allowed = to_bound(b, &mut vars)?;
    if matches!(allowed, GradeBound::Inf) {
        return Ok(());
    }
    if matches!(actual, GradeBound::Inf) {
        return Err(KernelError::msg("infinite grade exceeds finite bound"));
    }
    let mut nat_hyps: Vec<String> = vars.into_iter().map(|x| format!("{x} ≥ 0")).collect();
    nat_hyps.sort();
    for (amount, conds) in actual.paths() {
        if let Some(goal) = allowed.goal(&amount) {
            let mut hyps = nat_hyps.clone();
            hyps.extend(conds);
            if !oracle.proves(&goal, &hyps) {
                return Err(KernelError::msg(format!(
                    "grade {a} exceeds bound {b} (unproved: {goal})"
                )));
            }
        }
    }
    Ok(())
}
