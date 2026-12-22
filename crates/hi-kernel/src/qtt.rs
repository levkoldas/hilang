//! Quantitative Type Theory (QTT `{0, 1, ω}`) linearity & erasure checker,
//! two-phase borrowed array reads, region reset discipline, whole-module GFP
//! uniqueness analysis, and in-place / cell-reuse soundness verification.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};

use crate::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, ATOMIC_EXCLUSIVE, Binding, CELL_REUSE, Decl,
    KernelError, ModuleData, Pattern, PatternKind, Term, TermKind, array_call, array_elem,
    effect_label_name, is_session_type, pattern_names, pi_head, type_base, unwrap_computation,
    visit_terms,
};
use crate::data_term::{is_authority_prim, is_unique_cap};
use crate::effects::instantiate_effect;
use crate::KEnv;

// ---------------------------------------------------------------------------
// QTT Usage Tracking ({0, 1, ω} Semiring)
// ---------------------------------------------------------------------------

const SCALE_ZERO: u8 = 0;
const SCALE_ONE: u8 = 1;
const SCALE_MANY: u8 = 2;

fn scale_of(m: Mult) -> u8 {
    match m {
        Mult::Erased => SCALE_ZERO,
        Mult::Linear => SCALE_ONE,
        Mult::Unrestricted => SCALE_MANY,
    }
}

fn scale_mul(a: u8, b: u8) -> u8 {
    if a == SCALE_ZERO || b == SCALE_ZERO {
        SCALE_ZERO
    } else if a == SCALE_ONE {
        b
    } else {
        SCALE_MANY
    }
}

#[derive(Debug, Clone, Default)]
struct Usage {
    counts: DetHashMap<String, usize>,
    moved: DetHashMap<String, String>,
    resets: DetHashSet<String>,
    regions: DetHashSet<String>,
    borrows: DetHashSet<String>,
    never: bool,
}

#[derive(Clone)]
struct QCtx<'a> {
    env: &'a KEnv<'a>,
    mults: DetHashMap<String, Mult>,
    types: DetHashMap<String, Option<Term>>,
    scale: u8,
    why: String,
    closure: bool,
}

impl<'a> QCtx<'a> {
    fn with(&self, scale: u8, why: String) -> Self {
        let mut n = self.clone();
        n.scale = scale;
        n.why = why;
        n
    }

    fn bind(&self, names: &[String], mults: &[Mult], types: &[Option<Term>]) -> Self {
        let mut n = self.clone();
        for ((name, &m), ty) in names.iter().zip(mults).zip(types) {
            n.mults.insert(name.clone(), m);
            n.types.insert(name.clone(), ty.clone());
        }
        n
    }

    fn arg_scales(&self, t: &Term) -> (Vec<u8>, Vec<String>) {
        let n = t.args.len().saturating_sub(1);
        let mut scales = vec![SCALE_MANY; n];
        let mut whys = vec![String::new(); n];
        let fn_term = &t.args[0];
        let mut callee = "the callee";
        let ty = match fn_term.kind {
            TermKind::Var => {
                callee = fn_term.name.as_str();
                if self.mults.contains_key(&fn_term.name) {
                    self.types.get(&fn_term.name).and_then(Option::clone)
                } else {
                    self.env.global_type(&fn_term.name)
                }
            }
            TermKind::Lam => Some(Term {
                kind: TermKind::Pi,
                binds: fn_term.binds.clone(),
                args: vec![Term {
                    kind: TermKind::Unit,
                    ..Term::default()
                }],
                ..Term::default()
            }),
            _ => None,
        };
        let mut i = 0usize;
        let mut cur = ty;
        while i < n
            && let Some(ref ct) = cur
        {
            let u = unwrap_computation(ct);
            if u.kind != TermKind::Pi || u.args.is_empty() {
                break;
            }
            for b in &u.binds {
                if i == n {
                    break;
                }
                scales[i] = scale_mul(self.scale, scale_of(b.mult));
                whys[i] = if self.scale == SCALE_MANY {
                    self.why.clone()
                } else {
                    format!(
                        "argument {} of {callee} is an unrestricted (ω) parameter",
                        i + 1
                    )
                };
                i += 1;
            }
            cur = Some(u.args[0].clone());
        }
        while i < n {
            scales[i] = scale_mul(self.scale, SCALE_MANY);
            whys[i] = if self.scale == SCALE_MANY {
                self.why.clone()
            } else {
                format!(
                    "argument {} of {callee} is passed to a function of unknown multiplicity",
                    i + 1
                )
            };
            i += 1;
        }
        (scales, whys)
    }

    /// Two-phase borrowed array read: `array_len`, `array_get` (non-last), `array_prefetch`
    /// on a linear array variable borrow it without consuming it (outside closures).
    fn borrowed_read<'t>(&self, t: &'t Term) -> Option<&'t str> {
        if self.closure || self.scale == SCALE_ZERO {
            return None;
        }
        let (name, args) = array_call(t)?;
        if !matches!(
            name,
            "array_len" | "array_get" | ARRAY_GET_UNCHECKED | "array_prefetch"
        ) {
            return None;
        }
        let a0 = args.first()?;
        if a0.kind != TermKind::Var {
            return None;
        }
        if self.mults.get(&a0.name) != Some(&Mult::Linear) {
            return None;
        }
        let ty = self.types.get(&a0.name).and_then(Option::as_ref)?;
        array_elem(ty)?;
        Some(&a0.name)
    }
}

/// Reports whether a linear value of type `ty` may be implicitly dropped if unused.
/// Capabilities, session endpoints, and regions are non-droppable linear resources.
pub fn droppable(ty: Option<&Term>) -> bool {
    let Some(t) = ty else { return true };
    let u = type_base(unwrap_computation(t));
    match u.kind {
        TermKind::Cap | TermKind::Sess => false,
        TermKind::Con if u.name == "Region" => false,
        _ => true,
    }
}

/// Checks QTT `{0, 1, ω}` linearity, erasure, regions, and borrows for one declaration
/// (including every clause of a `handler` declaration).
pub fn check_linearity(env: &KEnv<'_>, d: &Decl) -> Result<(), KernelError> {
    if d.body.is_none() && d.clauses.is_empty() {
        return Ok(());
    }
    let names: Vec<String> = d.params.iter().map(|b| b.name.clone()).collect();
    let mults: Vec<Mult> = d.params.iter().map(|b| b.mult).collect();
    let types: Vec<Option<Term>> = d.params.iter().map(|b| b.ty.as_deref().cloned()).collect();
    let base = QCtx {
        env,
        mults: det_map(),
        types: det_map(),
        scale: SCALE_ONE,
        why: String::new(),
        closure: false,
    }
    .bind(&names, &mults, &types);
    if let Some(body) = d.body.as_deref() {
        let results = walk_usage(body, Usage::default(), &base)?;
        check_end_usage(d.span, &results, &d.params, &[])?;
    }
    if !d.clauses.is_empty() {
        let inst: Vec<Binding> = d
            .fields
            .iter()
            .filter_map(|f| {
                f.ty.as_deref()
                    .map(|ft| Binding::new(f.name.clone(), Mult::Erased, ft.clone()))
            })
            .collect();
        let k_mult = if d.is_multishot() {
            Mult::Unrestricted
        } else {
            Mult::Linear
        };
        for cl in &d.clauses {
            let Some(cbody) = cl.body.as_deref() else {
                continue;
            };
            let mut pnames = Vec::new();
            let mut pmults = Vec::new();
            let mut ptypes = Vec::new();
            let mut op_ty = env
                .find_operation(&cl.name)
                .and_then(|op| op.ty.as_deref())
                .map(|ty| {
                    let mut t = instantiate_effect(ty, &inst);
                    while let Some((b, rest)) = pi_head(&t) {
                        if !b.implicit {
                            break;
                        }
                        t = rest;
                    }
                    t
                });
            for pat_opt in &cl.patterns {
                let (pmult, pty) = if let Some(cur) = op_ty.take()
                    && let Some((b, rest)) = pi_head(&cur)
                {
                    op_ty = Some(rest);
                    (b.mult, b.ty.as_deref().cloned())
                } else {
                    (Mult::Unrestricted, None)
                };
                if let Some(p) = pat_opt {
                    if p.kind == PatternKind::Var {
                        pnames.push(p.name.clone());
                        pmults.push(pmult);
                        ptypes.push(pty);
                    } else {
                        collect_pat_mults(env, p, pmult, &mut pnames, &mut pmults, &mut ptypes);
                    }
                }
            }
            let mut clause_names = pnames.clone();
            let mut clause_mults = pmults.clone();
            let mut clause_types = ptypes.clone();
            clause_names.push("k".to_string());
            clause_mults.push(k_mult);
            clause_types.push(None); // k is droppable (abortive clauses may skip resume)
            let clause_ctx = base.bind(&clause_names, &clause_mults, &clause_types);
            let results = walk_usage(cbody, Usage::default(), &clause_ctx)?;
            let pat_binds: Vec<(String, Mult, Option<Term>)> = pnames
                .into_iter()
                .zip(pmults)
                .zip(ptypes)
                .map(|((n, m), ty)| (n, m, ty))
                .collect();
            check_end_usage(cl.span, &results, &d.params, &pat_binds)?;
        }
    }
    Ok(())
}

fn check_end_usage(
    span: Span,
    results: &[Usage],
    params: &[Binding],
    extra: &[(String, Mult, Option<Term>)],
) -> Result<(), KernelError> {
    for end in results {
        if end.never {
            continue;
        }
        for b in params {
            if b.mult == Mult::Linear && !droppable(b.ty.as_deref()) {
                let used = end.counts.get(&b.name).copied().unwrap_or(0);
                if used != 1 {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "linear parameter {} used {used} times (expected exactly once)",
                            b.name
                        ),
                    ));
                }
            }
        }
        for (name, m, ty) in extra {
            if *m == Mult::Linear && !droppable(ty.as_ref()) {
                let used = end.counts.get(name).copied().unwrap_or(0);
                if used != 1 {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "linear clause parameter {name} used {used} times (expected exactly once)"
                        ),
                    ));
                }
            }
        }
        for region in &end.regions {
            if !end.resets.contains(region) {
                return Err(KernelError::type_err(
                    span,
                    format!("region {region} has no explicit reset on every path"),
                ));
            }
        }
    }
    Ok(())
}

fn walk_seq(
    ts: &[Term],
    scales: &[u8],
    whys: &[String],
    mut states: Vec<Usage>,
    c: &QCtx<'_>,
) -> Result<Vec<Usage>, KernelError> {
    for (i, a) in ts.iter().enumerate() {
        let mut next = Vec::with_capacity(states.len());
        let sc = c.with(scales[i], whys[i].clone());
        for s in states {
            if s.never {
                next.push(s);
                continue;
            }
            next.extend(walk_usage(a, s, &sc)?);
        }
        states = next;
    }
    Ok(states)
}

fn walk_usage(t: &Term, mut u: Usage, c: &QCtx<'_>) -> Result<Vec<Usage>, KernelError> {
    if u.never {
        return Ok(vec![u]);
    }
    match t.kind {
        TermKind::Var => {
            let Some(&m) = c.mults.get(&t.name) else {
                return Ok(vec![u]);
            };
            if c.scale == SCALE_ZERO {
                return Ok(vec![u]);
            }
            if let Some(why) = u.moved.get(&t.name) {
                return Err(KernelError::type_err(
                    t.span,
                    format!("{} is used after {why}({}) ended it", t.name, t.name),
                ));
            }
            match m {
                Mult::Erased => {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("erased variable {} used at runtime", t.name),
                    ));
                }
                Mult::Linear => {
                    if u.borrows.contains(&t.name) {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("linear variable {} used while borrowed", t.name),
                        ));
                    }
                    if c.scale == SCALE_MANY {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("linear variable {} is duplicated: {}", t.name, c.why),
                        ));
                    }
                    let cnt = u.counts.entry(t.name.clone()).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("linear variable {} used more than once", t.name),
                        ));
                    }
                }
                Mult::Unrestricted => {}
            }
            Ok(vec![u])
        }
        TermKind::Proof
        | TermKind::Assume
        | TermKind::Type
        | TermKind::Prop
        | TermKind::SProp
        | TermKind::Pi
        | TermKind::Sigma
        | TermKind::Con
        | TermKind::Refine
        | TermKind::Cap
        | TermKind::Sess
        | TermKind::Grade
        | TermKind::Row
        | TermKind::Sum
        | TermKind::Computation
        | TermKind::GradeAnn
        | TermKind::Mult
        | TermKind::Lit
        | TermKind::Unit => Ok(vec![u]),
        TermKind::Drop => {
            if t.args.len() == 1 && t.args[0].kind == TermKind::Var {
                let name = &t.args[0].name;
                if c.scale != SCALE_ZERO {
                    if let Some(why) = u.moved.get(name) {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("{name} is dropped after {why}({name}) ended it"),
                        ));
                    }
                    if u.borrows.contains(name) {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("linear variable {name} dropped while borrowed"),
                        ));
                    }
                    match c.mults.get(name).copied() {
                        Some(Mult::Erased) => {
                            return Err(KernelError::type_err(
                                t.span,
                                format!("erased variable {name} dropped at runtime"),
                            ));
                        }
                        Some(Mult::Linear) => {
                            if c.scale == SCALE_MANY {
                                return Err(KernelError::type_err(
                                    t.span,
                                    format!("linear variable {name} is duplicated by drop: {}", c.why),
                                ));
                            }
                            let cnt = u.counts.entry(name.clone()).or_insert(0);
                            *cnt += 1;
                            if *cnt > 1 {
                                return Err(KernelError::type_err(
                                    t.span,
                                    format!("linear variable {name} used or dropped more than once"),
                                ));
                            }
                        }
                        _ => {}
                    }
                }
                if u.regions.contains(name) {
                    u.resets.insert(name.clone());
                }
                return Ok(vec![u]);
            }
            if let Some(a0) = t.args.first() {
                walk_usage(a0, u, c)
            } else {
                Ok(vec![u])
            }
        }
        TermKind::Reset => {
            let name = if !t.name.is_empty() {
                t.name.as_str()
            } else if let Some(a0) = t.args.first()
                && a0.kind == TermKind::Var
            {
                a0.name.as_str()
            } else {
                return Err(KernelError::type_err(t.span, "reset without a region"));
            };
            if !u.regions.contains(name) {
                return Err(KernelError::type_err(
                    t.span,
                    format!("reset of region {name} outside its scope"),
                ));
            }
            u.resets.insert(name.to_string());
            Ok(vec![u])
        }
        TermKind::Prim if is_authority_prim(&t.name) && !t.args.is_empty() => {
            if t.args[0].kind == TermKind::Var {
                let name = &t.args[0].name;
                if let Some(why) = u.moved.get(name) {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("{name} is used after {why}({name}) ended it"),
                    ));
                }
                if c.mults.get(name) == Some(&Mult::Linear) && c.scale != SCALE_ZERO {
                    let cnt = u.counts.entry(name.clone()).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("linear variable {name} used more than once"),
                        ));
                    }
                }
                u.moved.insert(name.clone(), t.name.clone());
            }
            Ok(vec![u])
        }
        TermKind::Perform => {
            let mut scales = vec![c.scale; t.args.len()];
            let mut whys = vec![c.why.clone(); t.args.len()];
            if let Some(op) = c.env.find_operation(effect_label_name(&t.name))
                && let Some(op_ty) = op.ty.as_deref()
            {
                let mut ty = op_ty.clone();
                while let Some((b, rest)) = pi_head(&ty) {
                    if !b.implicit {
                        break;
                    }
                    ty = rest;
                }
                let mut i = 0usize;
                if let Some(a0) = t.args.first()
                    && a0.kind == TermKind::Var
                    && c.types
                        .get(&a0.name)
                        .and_then(Option::as_ref)
                        .is_some_and(is_session_type)
                    && !pi_head(&ty).is_some_and(|(b, _)| b.ty.as_deref().is_some_and(is_session_type))
                {
                    i = 1;
                }
                while i < t.args.len()
                    && let Some((b, rest)) = pi_head(&ty)
                {
                    scales[i] = scale_mul(c.scale, scale_of(b.mult));
                    whys[i] = format!(
                        "argument {} of operation {} is an unrestricted (ω) parameter",
                        i + 1,
                        t.name
                    );
                    ty = rest;
                    i += 1;
                }
            }
            let mut states = walk_seq(&t.args, &scales, &whys, vec![u], c)?;
            if t.name == "throw" {
                for s in &mut states {
                    s.never = true;
                }
            }
            Ok(states)
        }
        TermKind::App => {
            if t.args.is_empty() {
                return Ok(vec![u]);
            }
            if let Some(arr) = c.borrowed_read(t) {
                if u.counts.get(arr).copied().unwrap_or(0) > 0 {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("linear array {arr} is read after it was consumed"),
                    ));
                }
                if u.borrows.contains(arr) {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("linear variable {arr} used while borrowed"),
                    ));
                }
                let (_, rt_args) = array_call(t).unwrap();
                let rest = &rt_args[1..];
                let scales = vec![c.scale; rest.len()];
                let whys = vec![c.why.clone(); rest.len()];
                return walk_seq(rest, &scales, &whys, vec![u], c);
            }
            let (scales, whys) = c.arg_scales(t);
            let mut states = walk_seq(
                &t.args[..1],
                &[c.scale],
                std::slice::from_ref(&c.why),
                vec![u],
                c,
            )?;
            let args = &t.args[1..];
            let mut early = Vec::new();
            let mut late = Vec::new();
            for (i, a) in args.iter().enumerate() {
                if a.kind == TermKind::Var && c.mults.get(&a.name) == Some(&Mult::Linear) {
                    late.push(i);
                } else {
                    early.push(i);
                }
            }
            for group in [early, late] {
                let ts: Vec<Term> = group.iter().map(|&i| args[i].clone()).collect();
                let ss: Vec<u8> = group.iter().map(|&i| scales[i]).collect();
                let ws: Vec<String> = group.iter().map(|&i| whys[i].clone()).collect();
                states = walk_seq(&ts, &ss, &ws, states, c)?;
            }
            Ok(states)
        }
        TermKind::Let => {
            if t.binds.is_empty() || t.args.len() < 2 {
                return Err(KernelError::type_err(t.span, "malformed let"));
            }
            let b = &t.binds[0];
            let val_scale = if b.mult == Mult::Unrestricted && c.scale != SCALE_ZERO {
                c.scale
            } else {
                scale_mul(c.scale, scale_of(b.mult))
            };
            let before = u.clone();
            let states = walk_usage(&t.args[0], u, &c.with(val_scale, c.why.clone()))?;
            let mut out = Vec::new();
            for mut s in states {
                if s.never {
                    out.push(s);
                    continue;
                }
                let mut mult = b.mult;
                if mult == Mult::Unrestricted
                    && holds_linear(&t.args[0], b.ty.as_deref(), &before, &s, c)
                {
                    mult = Mult::Linear;
                }
                let inner = c.bind(
                    std::slice::from_ref(&b.name),
                    &[mult],
                    &[b.ty.as_deref().cloned()],
                );
                let saved_count = s.counts.remove(&b.name);
                let saved_moved = s.moved.remove(&b.name);
                let mut body_states = walk_usage(&t.args[1], s, &inner)?;
                for end in &mut body_states {
                    if !end.never
                        && mult == Mult::Linear
                        && !droppable(b.ty.as_deref())
                        && c.scale != SCALE_ZERO
                    {
                        let used = end.counts.get(&b.name).copied().unwrap_or(0);
                        if used != 1 {
                            return Err(KernelError::type_err(
                                t.span,
                                format!("linear let binding {} used {used} times", b.name),
                            ));
                        }
                    }
                    end.counts.remove(&b.name);
                    if let Some(prev) = saved_count {
                        end.counts.insert(b.name.clone(), prev);
                    }
                    end.moved.remove(&b.name);
                    if let Some(ref why) = saved_moved {
                        end.moved.insert(b.name.clone(), why.clone());
                    }
                }
                out.extend(body_states);
            }
            Ok(out)
        }
        TermKind::Lam => {
            if t.args.is_empty() || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed binder form"));
            }
            let names: Vec<String> = t.binds.iter().map(|b| b.name.clone()).collect();
            let mults: Vec<Mult> = t.binds.iter().map(|b| b.mult).collect();
            let types: Vec<Option<Term>> = t.binds.iter().map(|b| b.ty.as_deref().cloned()).collect();
            let mut inner = c.bind(&names, &mults, &types);
            inner.closure = true;
            let saved: Vec<(String, Option<usize>, Option<String>)> = names
                .iter()
                .map(|n| (n.clone(), u.counts.remove(n), u.moved.remove(n)))
                .collect();
            let mut ends = walk_usage(&t.args[0], u, &inner)?;
            for end in &mut ends {
                if !end.never && c.scale != SCALE_ZERO {
                    for b in &t.binds {
                        if b.mult == Mult::Linear && !droppable(b.ty.as_deref()) {
                            let used = end.counts.get(&b.name).copied().unwrap_or(0);
                            if used != 1 {
                                return Err(KernelError::type_err(
                                    t.span,
                                    format!("linear lambda parameter {} used {used} times", b.name),
                                ));
                            }
                        }
                    }
                }
                for (n, sc, sm) in &saved {
                    end.counts.remove(n);
                    if let Some(prev) = sc {
                        end.counts.insert(n.clone(), *prev);
                    }
                    end.moved.remove(n);
                    if let Some(why) = sm {
                        end.moved.insert(n.clone(), why.clone());
                    }
                }
            }
            Ok(ends)
        }
        TermKind::NewRegion => {
            if t.args.is_empty() || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed region"));
            }
            let rname = t.binds[0].name.clone();
            let rmult = if t.binds[0].mult == Mult::Erased {
                Mult::Erased
            } else {
                Mult::Linear
            };
            let saved_count = u.counts.remove(&rname);
            let saved_moved = u.moved.remove(&rname);
            let inner = c.bind(
                std::slice::from_ref(&rname),
                &[rmult],
                &[Some(crate::ast::con("Region"))],
            );
            u.regions.insert(rname.clone());
            let mut ends = walk_usage(&t.args[0], u, &inner)?;
            for end in &mut ends {
                if !end.never && !end.resets.contains(&rname) {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("region {rname} has no explicit reset on every path"),
                    ));
                }
                end.regions.remove(&rname);
                end.resets.remove(&rname);
                end.counts.remove(&rname);
                if let Some(prev) = saved_count {
                    end.counts.insert(rname.clone(), prev);
                }
                end.moved.remove(&rname);
                if let Some(ref why) = saved_moved {
                    end.moved.insert(rname.clone(), why.clone());
                }
            }
            Ok(ends)
        }
        TermKind::Handle if !t.args.is_empty() => {
            let mut states = vec![u];
            let mut multishot_name: Option<String> = None;
            if let Some(h_arg) = t.args.get(1) {
                let (h_ref, h_params): (&Term, &[Term]) =
                    if h_arg.kind == TermKind::App && !h_arg.args.is_empty() {
                        (&h_arg.args[0], &h_arg.args[1..])
                    } else {
                        (h_arg, &[])
                    };
                if h_ref.kind == TermKind::Var
                    && let Some(h_decl) = c.env.handlers.get(&h_ref.name)
                {
                    if h_decl.is_multishot() {
                        multishot_name = Some(h_decl.name.clone());
                    }
                    if !h_params.is_empty() {
                        let mut scales = Vec::with_capacity(h_params.len());
                        let mut whys = Vec::with_capacity(h_params.len());
                        for (i, _) in h_params.iter().enumerate() {
                            let pm = h_decl
                                .params
                                .get(i)
                                .map_or(Mult::Unrestricted, |p| p.mult);
                            scales.push(scale_mul(c.scale, scale_of(pm)));
                            whys.push(format!(
                                "handler {} parameter {} is unrestricted (ω)",
                                h_decl.name,
                                i + 1
                            ));
                        }
                        states = walk_seq(h_params, &scales, &whys, states, c)?;
                    }
                } else if !h_params.is_empty() {
                    let scales = vec![c.scale; h_params.len()];
                    let whys = vec![c.why.clone(); h_params.len()];
                    states = walk_seq(h_params, &scales, &whys, states, c)?;
                }
            }
            let body_ctx = if let Some(ref hname) = multishot_name
                && c.scale != SCALE_ZERO
            {
                c.with(
                    SCALE_MANY,
                    format!("linear value captured across multishot handler {hname}"),
                )
            } else {
                c.clone()
            };
            let mut out = Vec::new();
            for s in states {
                if s.never {
                    out.push(s);
                    continue;
                }
                out.extend(walk_usage(&t.args[0], s, &body_ctx)?);
            }
            Ok(out)
        }
        TermKind::Borrow => {
            if t.args.is_empty() || t.binds.is_empty() {
                return Err(KernelError::type_err(t.span, "malformed borrow"));
            }
            let bname = t.binds[0].name.clone();
            if u.counts.get(&bname).copied().unwrap_or(0) > 0 {
                return Err(KernelError::type_err(
                    t.span,
                    format!("cannot borrow linear variable {bname} after it was consumed"),
                ));
            }
            let was_borrowed = u.borrows.contains(&bname);
            u.borrows.insert(bname.clone());
            let inner = c.bind(
                std::slice::from_ref(&bname),
                &[Mult::Unrestricted],
                &[None],
            );
            let mut ends = walk_usage(&t.args[0], u, &inner)?;
            for end in &mut ends {
                if !was_borrowed {
                    end.borrows.remove(&bname);
                }
            }
            Ok(ends)
        }
        TermKind::If if t.args.len() == 3 => {
            let cond_states = walk_usage(&t.args[0], u, c)?;
            let mut out = Vec::new();
            for cs in cond_states {
                if cs.never {
                    out.push(cs);
                    continue;
                }
                let left = walk_usage(&t.args[1], cs.clone(), c)?;
                let right = walk_usage(&t.args[2], cs, c)?;
                check_branch_consistency(t.span, &[&left, &right], c)?;
                out.extend(left);
                out.extend(right);
            }
            Ok(out)
        }
        TermKind::Match if !t.args.is_empty() => {
            let scrut_states = walk_usage(&t.args[0], u, c)?;
            let scrut_mult = if t.args[0].kind == TermKind::Var {
                c.mults
                    .get(&t.args[0].name)
                    .copied()
                    .unwrap_or(Mult::Unrestricted)
            } else {
                Mult::Unrestricted
            };
            let mut out = Vec::new();
            for ss in scrut_states {
                if ss.never {
                    out.push(ss);
                    continue;
                }
                let mut arm_groups: Vec<Vec<Usage>> = Vec::new();
                for cs in &t.cases {
                    let mut pnames = Vec::new();
                    let mut pmults = Vec::new();
                    let mut ptypes = Vec::new();
                    if let Some(ref p) = cs.pattern {
                        collect_pat_mults(c.env, p, scrut_mult, &mut pnames, &mut pmults, &mut ptypes);
                    }
                    let inner = c.bind(&pnames, &pmults, &ptypes);
                    let mut arm_u = ss.clone();
                    let saved: Vec<(String, Option<usize>)> = pnames
                        .iter()
                        .map(|n| (n.clone(), arm_u.counts.remove(n)))
                        .collect();
                    if let Some(body) = cs.body.as_deref() {
                        let mut arm_ends = walk_usage(body, arm_u, &inner)?;
                        for end in &mut arm_ends {
                            if !end.never && c.scale != SCALE_ZERO {
                                for ((n, &m), ty) in pnames.iter().zip(&pmults).zip(&ptypes) {
                                    if m == Mult::Linear && !droppable(ty.as_ref()) {
                                        let used = end.counts.get(n).copied().unwrap_or(0);
                                        if used != 1 {
                                            return Err(KernelError::type_err(
                                                cs.span,
                                                format!("linear pattern variable {n} used {used} times"),
                                            ));
                                        }
                                    }
                                }
                            }
                            for (n, sc) in &saved {
                                end.counts.remove(n);
                                if let Some(prev) = sc {
                                    end.counts.insert(n.clone(), *prev);
                                }
                            }
                        }
                        arm_groups.push(arm_ends);
                    }
                }
                let refs: Vec<&[Usage]> = arm_groups.iter().map(Vec::as_slice).collect();
                check_branch_consistency(t.span, &refs, c)?;
                for g in arm_groups {
                    out.extend(g);
                }
            }
            Ok(out)
        }
        _ => {
            let scales = vec![c.scale; t.args.len()];
            let whys = vec![c.why.clone(); t.args.len()];
            walk_seq(&t.args, &scales, &whys, vec![u], c)
        }
    }
}

fn holds_linear(
    val: &Term,
    ty: Option<&Term>,
    before: &Usage,
    after: &Usage,
    c: &QCtx<'_>,
) -> bool {
    match val.kind {
        TermKind::Var
        | TermKind::Lam
        | TermKind::Prod
        | TermKind::Inl
        | TermKind::Inr
        | TermKind::Cast => {}
        TermKind::App | TermKind::Perform => {
            let is_ctor = val.kind == TermKind::App
                && !val.args.is_empty()
                && val.args[0].kind == TermKind::Var
                && c.env.ctors.contains_key(&val.args[0].name);
            if !is_ctor && is_scalar(ty) {
                return false;
            }
        }
        TermKind::Prim => {
            if val.name == "revise" {
                return val.args.len() == 2 && is_unique_cap(&val.args[1]);
            }
            if val.name != "consume" {
                return false;
            }
        }
        _ => return false,
    }
    for (name, &cnt) in &after.counts {
        if cnt > before.counts.get(name).copied().unwrap_or(0)
            && c.mults.get(name) == Some(&Mult::Linear)
        {
            return true;
        }
    }
    false
}

fn is_scalar(t: Option<&Term>) -> bool {
    let Some(mut cur) = t else {
        return false;
    };
    cur = type_base(unwrap_computation(cur));
    while cur.kind == TermKind::Refine && !cur.args.is_empty() {
        cur = type_base(&cur.args[0]);
    }
    cur.kind == TermKind::Con
        && matches!(
            cur.name.as_str(),
            "Int" | "Nat" | "Bool" | "Char" | "Float" | "String" | "Unit"
        )
}

fn check_branch_consistency(
    span: Span,
    branches: &[&[Usage]],
    c: &QCtx<'_>,
) -> Result<(), KernelError> {
    if c.scale == SCALE_ZERO || branches.len() < 2 {
        return Ok(());
    }
    let mut linear_res: Vec<&str> = c
        .mults
        .iter()
        .filter(|(name, m)| {
            **m == Mult::Linear && !droppable(c.types.get(name.as_str()).and_then(Option::as_ref))
        })
        .map(|(name, _)| name.as_str())
        .collect();
    if linear_res.is_empty() {
        return Ok(());
    }
    linear_res.sort_unstable();
    let live_branches: Vec<&Usage> = branches
        .iter()
        .filter_map(|b| b.iter().find(|u| !u.never))
        .collect();
    if live_branches.len() < 2 {
        return Ok(());
    }
    let first = live_branches[0];
    for name in linear_res {
        let c0 = first.counts.get(name).copied().unwrap_or(0);
        for other in &live_branches[1..] {
            let c1 = other.counts.get(name).copied().unwrap_or(0);
            if c0 != c1 {
                return Err(KernelError::type_err(
                    span,
                    format!(
                        "linear resource {name} has inconsistent usage across branches ({c0} vs {c1})"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn collect_pat_mults(
    env: &KEnv<'_>,
    p: &Pattern,
    scrut_mult: Mult,
    names: &mut Vec<String>,
    mults: &mut Vec<Mult>,
    types: &mut Vec<Option<Term>>,
) {
    match p.kind {
        PatternKind::Var => {
            names.push(p.name.clone());
            mults.push(scrut_mult);
            types.push(None);
        }
        PatternKind::Ctor => {
            let impl_n = p.implicit.min(p.args.len());
            for a in &p.args[..impl_n] {
                if a.kind == PatternKind::Var {
                    names.push(a.name.clone());
                    mults.push(Mult::Erased);
                    types.push(None);
                }
            }
            let ci = env.ctor_info.get(&p.name);
            for (i, a) in p.args[impl_n..].iter().enumerate() {
                let fmult = ci
                    .and_then(|c| c.fields.get(i))
                    .map_or(Mult::Unrestricted, |f| f.mult);
                let combined = scrut_mult.mul(fmult);
                let fty = ci
                    .and_then(|c| c.fields.get(i))
                    .and_then(|f| f.ty.as_deref().cloned());
                if a.kind == PatternKind::Var {
                    names.push(a.name.clone());
                    mults.push(combined);
                    types.push(fty);
                } else {
                    collect_pat_mults(env, a, combined, names, mults, types);
                }
            }
        }
        _ => {
            for a in &p.args {
                collect_pat_mults(env, a, scrut_mult, names, mults, types);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Whole-Module GFP Uniqueness Analysis & Checking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniqueFn {
    pub params: Vec<bool>,
    pub ret: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UniqueTable {
    pub fns: DetHashMap<String, UniqueFn>,
}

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

fn releases_unique(name: &str) -> bool {
    matches!(
        name,
        ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED
    )
}

pub(crate) fn memory_free(ty: Option<&Term>) -> bool {
    let Some(t) = ty else { return false };
    let b = type_base(unwrap_computation(t));
    b.kind == TermKind::Con
        && matches!(
            b.name.as_str(),
            "Int" | "Nat" | "Bool" | "Unit" | "Char" | "Float" | "Never"
        )
}

/// Computes the set of functions in `md` that may be called outside direct
/// saturated calls within function bodies (entry points, exports, exposing
/// attributes, instances, address-taken/partially-applied functions, or
/// functions referenced in handler clauses). Theorems and lemmas are erased
/// at runtime and never expose a function.
pub fn exposed_functions(md: &ModuleData) -> DetHashSet<String> {
    let mut fn_arities: DetHashMap<String, usize> = det_map();
    let mut exposed: DetHashSet<String> = det_set();

    for d in &md.decls {
        if d.kind != "fn" || d.body.is_none() {
            continue;
        }
        let is_exposed = matches!(d.name.as_str(), "main" | "hi_main" | "@main")
            || d.has_modifier("pub")
            || d.has_modifier("export")
            || d.has_modifier("extern")
            || d.has_modifier("instance")
            || d.attributes.iter().any(|a| {
                let name = a.split('(').next().unwrap_or(a.as_str()).trim();
                matches!(
                    name,
                    "extern"
                        | "export"
                        | "interrupt"
                        | "section"
                        | "ebpf"
                        | "wasm"
                        | "pcc"
                        | "property"
                        | "litmus"
                )
            });
        if is_exposed {
            exposed.insert(d.name.clone());
        }
        fn_arities.insert(d.name.clone(), d.params.len());
    }

    // Mark functions used as values, partially applied, or referenced outside direct calls as exposed.
    for d in &md.decls {
        if d.kind == "theorem" || d.kind == "lemma" {
            continue;
        }
        let mut locals: DetHashSet<String> = d.params.iter().map(|p| p.name.clone()).collect();
        if let Some(b) = d.body.as_deref() {
            if d.kind == "fn" {
                mark_non_direct_uses(b, &fn_arities, &mut locals, &mut exposed);
            } else {
                mark_all_fn_refs(b, &fn_arities, &mut locals, &mut exposed);
            }
        }
        for cl in &d.clauses {
            if let Some(b) = cl.body.as_deref() {
                let mut cl_locals = locals.clone();
                for pat in cl.patterns.iter().flatten() {
                    pattern_names(pat, &mut cl_locals);
                }
                cl_locals.insert("k".to_string());
                mark_all_fn_refs(b, &fn_arities, &mut cl_locals, &mut exposed);
            }
        }
    }

    exposed
}

/// Computes the greatest fixed point of `(param_is_unique, return_is_unique)` across the module.
pub fn compute_uniqueness(md: &ModuleData, env: &KEnv<'_>) -> UniqueTable {
    let exposed = exposed_functions(md);
    let mut fns: DetHashMap<String, UniqueFn> = det_map();

    for d in &md.decls {
        if d.kind != "fn" || d.body.is_none() {
            continue;
        }
        let is_exposed = exposed.contains(&d.name);
        let params: Vec<bool> = d
            .params
            .iter()
            .map(|b| !is_exposed && b.mult == Mult::Linear)
            .collect();
        fns.insert(d.name.clone(), UniqueFn { params, ret: true });
    }

    // Greatest fixed-point iteration until stabilization.
    loop {
        let mut changed = false;
        // 1. Update return uniqueness for every function.
        for d in &md.decls {
            if d.kind != "fn" || d.body.is_none() {
                continue;
            }
            let locals = fn_unique_locals(d, &fns);
            let r = is_unique_term(d.body.as_deref().unwrap(), &locals, &fns, env);
            if let Some(uf) = fns.get_mut(&d.name)
                && uf.ret
                && !r
            {
                uf.ret = false;
                changed = true;
            }
        }
        // 2. Narrow parameter uniqueness at every direct call site.
        for d in &md.decls {
            if d.kind != "fn" || d.body.is_none() {
                continue;
            }
            let locals = fn_unique_locals(d, &fns);
            let mut dropped: Vec<(String, usize)> = Vec::new();
            collect_non_unique_calls(
                d.body.as_deref().unwrap(),
                &locals,
                &fns,
                env,
                &mut dropped,
            );
            for (callee, idx) in dropped {
                if let Some(uf) = fns.get_mut(&callee)
                    && idx < uf.params.len()
                    && uf.params[idx]
                {
                    uf.params[idx] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    UniqueTable { fns }
}

fn mark_all_fn_refs(
    t: &Term,
    fn_arities: &DetHashMap<String, usize>,
    locals: &mut DetHashSet<String>,
    exposed: &mut DetHashSet<String>,
) {
    if t.kind == TermKind::Var && !locals.contains(&t.name) && fn_arities.contains_key(&t.name) {
        exposed.insert(t.name.clone());
    }
    let mut inner = locals.clone();
    for b in &t.binds {
        inner.insert(b.name.clone());
    }
    for a in &t.args {
        mark_all_fn_refs(a, fn_arities, &mut inner, exposed);
    }
    for cs in &t.cases {
        let mut arm = inner.clone();
        if let Some(ref p) = cs.pattern {
            pattern_names(p, &mut arm);
        }
        if let Some(b) = cs.body.as_deref() {
            mark_all_fn_refs(b, fn_arities, &mut arm, exposed);
        }
    }
}

fn mark_non_direct_uses(
    t: &Term,
    fn_arities: &DetHashMap<String, usize>,
    locals: &mut DetHashSet<String>,
    exposed: &mut DetHashSet<String>,
) {
    match t.kind {
        TermKind::Var => {
            if !locals.contains(&t.name) && fn_arities.contains_key(&t.name) {
                exposed.insert(t.name.clone());
            }
        }
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let head = &t.args[0].name;
            if !locals.contains(head)
                && let Some(&arity) = fn_arities.get(head)
                && t.args.len() - 1 != arity
            {
                exposed.insert(head.clone());
            }
            for a in &t.args[1..] {
                mark_non_direct_uses(a, fn_arities, locals, exposed);
            }
        }
        TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
            mark_non_direct_uses(&t.args[0], fn_arities, locals, exposed);
            let mut inner = locals.clone();
            for b in &t.binds {
                inner.insert(b.name.clone());
            }
            mark_non_direct_uses(&t.args[1], fn_arities, &mut inner, exposed);
        }
        TermKind::Match if !t.args.is_empty() => {
            mark_non_direct_uses(&t.args[0], fn_arities, locals, exposed);
            for cs in &t.cases {
                let mut arm = locals.clone();
                if let Some(ref p) = cs.pattern {
                    pattern_names(p, &mut arm);
                }
                if let Some(b) = cs.body.as_deref() {
                    mark_non_direct_uses(b, fn_arities, &mut arm, exposed);
                }
            }
        }
        _ => {
            let mut inner = locals.clone();
            for b in &t.binds {
                inner.insert(b.name.clone());
            }
            for a in &t.args {
                mark_non_direct_uses(a, fn_arities, &mut inner, exposed);
            }
            for cs in &t.cases {
                let mut arm = inner.clone();
                if let Some(ref p) = cs.pattern {
                    pattern_names(p, &mut arm);
                }
                if let Some(b) = cs.body.as_deref() {
                    mark_non_direct_uses(b, fn_arities, &mut arm, exposed);
                }
            }
        }
    }
}

fn fn_unique_locals(d: &Decl, fns: &DetHashMap<String, UniqueFn>) -> DetHashMap<String, bool> {
    let mut locals = det_map();
    let uf = fns.get(&d.name);
    for (i, b) in d.params.iter().enumerate() {
        let u = uf.and_then(|f| f.params.get(i).copied()).unwrap_or(false);
        locals.insert(b.name.clone(), u);
    }
    locals
}

fn is_unique_term(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    fns: &DetHashMap<String, UniqueFn>,
    env: &KEnv<'_>,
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
                || env.ctors.contains_key(&t.name)
                || fns.get(&t.name).is_some_and(|f| f.ret)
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
                    .is_some_and(|a| is_unique_term(a, locals, fns, env));
            }
            if is_fresh_builtin(head) {
                return true;
            }
            if let Some(ci) = env.ctor_info.get(head) {
                let offset = ci.params.len() + ci.locals.len();
                let args = &t.args[1..];
                for (i, f) in ci.fields.iter().enumerate() {
                    if f.mult == Mult::Linear
                        && let Some(a) = args.get(offset + i)
                        && !is_unique_term(a, locals, fns, env)
                    {
                        return false;
                    }
                }
                return true;
            }
            fns.get(head).is_some_and(|f| f.ret)
        }
        TermKind::Prod | TermKind::Inl | TermKind::Inr => {
            t.args.iter().all(|a| is_unique_term(a, locals, fns, env))
        }
        TermKind::Cast | TermKind::Tick | TermKind::GradeAnn | TermKind::Atomic => {
            t.args
                .first()
                .is_some_and(|a| is_unique_term(a, locals, fns, env))
        }
        TermKind::Prim if t.name == "consume" && t.args.len() == 1 => {
            is_unique_term(&t.args[0], locals, fns, env)
        }
        TermKind::Perform => t.name == "throw",
        TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
            let u = t.binds[0].mult == Mult::Linear && is_unique_term(&t.args[0], locals, fns, env);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            is_unique_term(&t.args[1], &inner, fns, env)
        }
        TermKind::NewRegion if !t.args.is_empty() => {
            let mut inner = locals.clone();
            for b in &t.binds {
                inner.insert(b.name.clone(), false);
            }
            is_unique_term(&t.args[0], &inner, fns, env)
        }
        TermKind::If if t.args.len() == 3 => {
            is_unique_term(&t.args[1], locals, fns, env)
                && is_unique_term(&t.args[2], locals, fns, env)
        }
        TermKind::Match if !t.args.is_empty() => {
            let scrut_u = is_unique_term(&t.args[0], locals, fns, env);
            t.cases.iter().all(|cs| {
                let mut inner = locals.clone();
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, env, &mut inner);
                }
                cs.body
                    .as_deref()
                    .is_none_or(|b| is_unique_term(b, &inner, fns, env))
            })
        }
        _ => false,
    }
}

fn bind_unique_pattern(
    p: &Pattern,
    scrut_u: bool,
    env: &KEnv<'_>,
    locals: &mut DetHashMap<String, bool>,
) {
    match p.kind {
        PatternKind::Var => {
            locals.insert(p.name.clone(), scrut_u);
        }
        PatternKind::Ctor => {
            let impl_n = p.implicit.min(p.args.len());
            let ci = env.ctor_info.get(&p.name);
            for (i, a) in p.args[impl_n..].iter().enumerate() {
                let owned = ci
                    .and_then(|c| c.fields.get(i))
                    .is_some_and(|f| f.mult == Mult::Linear);
                bind_unique_pattern(a, scrut_u && owned, env, locals);
            }
        }
        PatternKind::Tuple | PatternKind::Inl | PatternKind::Inr => {
            for a in &p.args {
                bind_unique_pattern(a, scrut_u, env, locals);
            }
        }
        _ => {}
    }
}

fn collect_non_unique_calls(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    fns: &DetHashMap<String, UniqueFn>,
    env: &KEnv<'_>,
    dropped: &mut Vec<(String, usize)>,
) {
    match t.kind {
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let head = &t.args[0].name;
            if !locals.contains_key(head)
                && let Some(uf) = fns.get(head)
            {
                for (i, a) in t.args[1..].iter().enumerate() {
                    if uf.params.get(i).copied().unwrap_or(false)
                        && !is_unique_term(a, locals, fns, env)
                    {
                        dropped.push((head.clone(), i));
                    }
                }
            }
            for a in &t.args {
                collect_non_unique_calls(a, locals, fns, env, dropped);
            }
        }
        TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
            collect_non_unique_calls(&t.args[0], locals, fns, env, dropped);
            let u = t.binds[0].mult == Mult::Linear && is_unique_term(&t.args[0], locals, fns, env);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            collect_non_unique_calls(&t.args[1], &inner, fns, env, dropped);
        }
        TermKind::Match if !t.args.is_empty() => {
            collect_non_unique_calls(&t.args[0], locals, fns, env, dropped);
            let scrut_u = is_unique_term(&t.args[0], locals, fns, env);
            for cs in &t.cases {
                let mut inner = locals.clone();
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, env, &mut inner);
                }
                if let Some(b) = cs.body.as_deref() {
                    collect_non_unique_calls(b, &inner, fns, env, dropped);
                }
            }
        }
        _ => {
            for a in &t.args {
                collect_non_unique_calls(a, locals, fns, env, dropped);
            }
            for cs in &t.cases {
                if let Some(b) = cs.body.as_deref() {
                    collect_non_unique_calls(b, locals, fns, env, dropped);
                }
            }
        }
    }
}

pub(crate) fn is_unique_term_with(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    unique: &UniqueTable,
    env: &KEnv<'_>,
) -> bool {
    is_unique_term(t, locals, &unique.fns, env)
}

/// Verifies every in-place array operation (`array_set%inplace`, `array_get%last`),
/// `AtomicExclusive`, and `CellReuse` in `d` (including handler clauses) operates
/// only on provably unique values.
pub fn check_uniqueness(
    env: &KEnv<'_>,
    d: &Decl,
    unique: &UniqueTable,
) -> Result<(), KernelError> {
    if d.body.is_none() && d.clauses.is_empty() {
        return Ok(());
    }
    let locals = fn_unique_locals(d, &unique.fns);
    if let Some(body) = d.body.as_deref() {
        check_unique_term(body, &locals, &unique.fns, env, None)?;
    }
    for cl in &d.clauses {
        if let Some(cbody) = cl.body.as_deref() {
            let mut clause_locals = locals.clone();
            for pat in cl.patterns.iter().flatten() {
                bind_unique_pattern(pat, false, env, &mut clause_locals);
            }
            clause_locals.insert("k".to_string(), false);
            check_unique_term(cbody, &clause_locals, &unique.fns, env, None)?;
        }
    }
    Ok(())
}

fn check_cell_reuse(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    env: &KEnv<'_>,
) -> Result<(), KernelError> {
    let Some(scrut) = t.args.first() else {
        return Err(KernelError::type_err(
            t.span,
            "a match that reuses its scrutinee's cell matches a variable",
        ));
    };
    if scrut.kind != TermKind::Var {
        return Err(KernelError::type_err(
            t.span,
            "a match that reuses its scrutinee's cell matches a variable",
        ));
    }
    if locals.get(&scrut.name) != Some(&true) {
        return Err(KernelError::type_err(
            t.span,
            format!(
                "a match reuses the cell of {}, which is not unique: another binding may still refer to it",
                scrut.name
            ),
        ));
    }
    for cs in &t.cases {
        let Some(body) = cs.body.as_deref() else {
            continue;
        };
        let mut sites: Vec<&Term> = Vec::new();
        let (n, other) = reuse_paths(body, &scrut.name, true, &mut sites);
        if sites.is_empty() {
            continue;
        }
        if other {
            return Err(KernelError::type_err(
                cs.span,
                format!(
                    "an arm that reuses the cell of {} refers to {}",
                    scrut.name, scrut.name
                ),
            ));
        }
        if n > 1 {
            return Err(KernelError::type_err(
                cs.span,
                format!("an arm may reuse the cell of {} more than once", scrut.name),
            ));
        }
        let Some(pat) = cs.pattern.as_ref().filter(|p| p.kind == PatternKind::Ctor) else {
            return Err(KernelError::type_err(
                cs.span,
                format!(
                    "an arm that reuses the cell of {} must match a constructor",
                    scrut.name
                ),
            ));
        };
        let Some(old_ci) = env.ctor_info.get(&pat.name) else {
            return Err(KernelError::type_err(
                cs.span,
                format!("cell reuse pattern constructor {} is unknown", pat.name),
            ));
        };
        let old_data = &old_ci.data_name;
        let old_arity = old_ci.fields.len();
        for s in sites {
            let new_ctor = s
                .args
                .first()
                .filter(|a| a.kind == TermKind::Var)
                .map(|a| a.name.as_str())
                .unwrap_or("");
            let Some(new_ci) = env.ctor_info.get(new_ctor) else {
                return Err(KernelError::type_err(
                    s.span,
                    format!(
                        "{new_ctor} does not fit the cell of {}, built by {}",
                        scrut.name, pat.name
                    ),
                ));
            };
            let new_arity = new_ci.fields.len();
            let app_arity = s.args.len().saturating_sub(1);
            let full_arity = new_ci.params.len() + new_ci.locals.len() + new_arity;
            if &new_ci.data_name != old_data
                || new_arity > old_arity
                || (app_arity != new_arity && app_arity != full_arity)
            {
                return Err(KernelError::type_err(
                    s.span,
                    format!(
                        "{new_ctor} (family {}, {new_arity} fields) does not fit the cell of {}, built by {} (family {old_data}, {old_arity} fields)",
                        new_ci.data_name, scrut.name, pat.name
                    ),
                ));
            }
        }
    }
    Ok(())
}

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
        n = 2; // closure or handler body may execute the reuse more than once
    }
    (n, o)
}

fn check_unique_term(
    t: &Term,
    locals: &DetHashMap<String, bool>,
    fns: &DetHashMap<String, UniqueFn>,
    env: &KEnv<'_>,
    reuse_cell: Option<&str>,
) -> Result<(), KernelError> {
    match t.kind {
        TermKind::App => {
            if let Some((name, rt)) = array_call(t)
                && releases_unique(name)
            {
                let Some(arr) = rt.first() else {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("{name} missing array argument"),
                    ));
                };
                if !is_unique_term(arr, locals, fns, env) {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "{name} requires a unique array; {arr} may be shared"
                        ),
                    ));
                }
            }
            if t.text == CELL_REUSE {
                let Some(cell_ctor) = reuse_cell else {
                    return Err(KernelError::type_err(
                        t.span,
                        "cell reuse constructor outside a unique reusable match arm",
                    ));
                };
                let new_ctor = t
                    .args
                    .first()
                    .filter(|a| a.kind == TermKind::Var)
                    .map(|a| a.name.as_str())
                    .unwrap_or("");
                let (Some(old_ci), Some(new_ci)) =
                    (env.ctor_info.get(cell_ctor), env.ctor_info.get(new_ctor))
                else {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("cell reuse unknown constructor {cell_ctor} or {new_ctor}"),
                    ));
                };
                if old_ci.data_name != new_ci.data_name || new_ci.fields.len() > old_ci.fields.len()
                {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "cell reuse mismatch: {new_ctor} ({}, {} fields) does not fit {cell_ctor} ({}, {} fields)",
                            new_ci.data_name,
                            new_ci.fields.len(),
                            old_ci.data_name,
                            old_ci.fields.len()
                        ),
                    ));
                }
            }
            for a in &t.args {
                check_unique_term(a, locals, fns, env, reuse_cell)?;
            }
            Ok(())
        }
        TermKind::Lam | TermKind::Handle => {
            // Never propagate a surrounding match arm's reuse cell into a closure or handler.
            for a in &t.args {
                check_unique_term(a, locals, fns, env, None)?;
            }
            Ok(())
        }
        TermKind::Atomic => {
            if t.text == ATOMIC_EXCLUSIVE {
                // Every array referenced in an exclusive atomic section must be unique.
                let mut bad: Option<KernelError> = None;
                visit_terms(t, &mut |sub| {
                    if bad.is_some() {
                        return false;
                    }
                    if let Some((_, rt)) = array_call(sub)
                        && let Some(arr) = rt.first()
                        && !is_unique_term(arr, locals, fns, env)
                    {
                        bad = Some(KernelError::type_err(
                            sub.span,
                            format!(
                                "exclusive atomic section accesses non-unique array {arr}"
                            ),
                        ));
                        return false;
                    }
                    true
                });
                if let Some(e) = bad {
                    return Err(e);
                }
            }
            for a in &t.args {
                check_unique_term(a, locals, fns, env, reuse_cell)?;
            }
            Ok(())
        }
        TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
            check_unique_term(&t.args[0], locals, fns, env, reuse_cell)?;
            let u = t.binds[0].mult == Mult::Linear && is_unique_term(&t.args[0], locals, fns, env);
            let mut inner = locals.clone();
            inner.insert(t.binds[0].name.clone(), u);
            check_unique_term(&t.args[1], &inner, fns, env, reuse_cell)
        }
        TermKind::Match if !t.args.is_empty() => {
            check_unique_term(&t.args[0], locals, fns, env, reuse_cell)?;
            let scrut_u = is_unique_term(&t.args[0], locals, fns, env);
            if t.text == CELL_REUSE {
                check_cell_reuse(t, locals, env)?;
            }
            for cs in &t.cases {
                let mut inner = locals.clone();
                let arm_cell = if t.text == CELL_REUSE {
                    cs.pattern
                        .as_ref()
                        .filter(|p| p.kind == PatternKind::Ctor)
                        .map(|p| p.name.as_str())
                } else {
                    reuse_cell
                };
                if let Some(ref p) = cs.pattern {
                    bind_unique_pattern(p, scrut_u, env, &mut inner);
                }
                if let Some(b) = cs.body.as_deref() {
                    check_unique_term(b, &inner, fns, env, arm_cell)?;
                }
            }
            Ok(())
        }
        _ => {
            for a in &t.args {
                check_unique_term(a, locals, fns, env, reuse_cell)?;
            }
            for cs in &t.cases {
                if let Some(b) = cs.body.as_deref() {
                    check_unique_term(b, locals, fns, env, reuse_cell)?;
                }
            }
            Ok(())
        }
    }
}
