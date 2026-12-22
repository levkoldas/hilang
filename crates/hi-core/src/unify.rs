//! Miller pattern unification and metavariable store for implicit argument inference.
//!
//! Supports first-order unification over CORE terms extended with Miller's pattern
//! fragment (`?m x₁ … xₙ := λx₁…xₙ. t` for distinct bound variables `xᵢ`),
//! capture-avoiding α-renaming of binders and match arms, offset solving
//! (`x + c ≡ d` → `x ≡ d - c`), proof irrelevance, NbE definitional equality fallback
//! via `hi_kernel::nbe::def_eq_in`, and β-reducing `zonk`.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_kernel::ast::{
    Binding, Case, Formula, KernelError, LinExpr, Pattern, PatternKind, Row, Term, TermKind,
    alpha_fresh, free_names, pattern_names, pattern_order, pattern_shape, subst_term,
    unwrap_computation, var_term,
};
use hi_kernel::effects::row_includes;
use hi_kernel::formula::{
    add_lin_checked, canon_text, formula_atoms, formula_vars, key_mentions, lin_atom, lin_const,
    mul_lin, parse_num, rename_formula, subst_formula,
};
use hi_kernel::nbe::def_eq_in;
use hi_kernel::Ctx;

/// An unresolved typeclass instance argument `[C τ]` generated during elaboration.
#[derive(Debug, Clone)]
pub struct InstanceGoal {
    pub meta: String,
    pub ty: Term,
    pub span: Span,
    pub locals: Vec<(String, Term)>,
}

/// Metavariable store tracking `?1`, `?2`, ... solutions and pending instance goals.
pub struct MetaStore {
    next: usize,
    pub sol: DetHashMap<String, Term>,
    pub goals: Vec<InstanceGoal>,
}

impl Default for MetaStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MetaStore {
    pub fn new() -> Self {
        Self {
            next: 0,
            sol: det_map(),
            goals: Vec::new(),
        }
    }

    pub fn fresh(&mut self, span: Span) -> Term {
        self.next += 1;
        Term {
            kind: TermKind::Var,
            name: format!("?{}", self.next),
            span,
            ..Term::default()
        }
    }

    /// Replaces solved metavariables and β-reduces pattern solutions.
    /// Returns `(zonked_term, has_unsolved_metas)`.
    pub fn zonk(&self, t: &Term) -> (Term, bool) {
        if is_meta(t) {
            if let Some(s) = self.sol.get(&t.name) {
                let (mut z, pending) = self.zonk(s);
                if t.span != Span::ZERO && z.span != t.span {
                    z.span = t.span;
                }
                return (z, pending);
            }
            return (t.clone(), true);
        }

        let mut pending = false;
        let ty = t.ty.as_deref().map(|inner| {
            let (z, p) = self.zonk(inner);
            pending |= p;
            Box::new(z)
        });
        let args: Vec<Term> = t
            .args
            .iter()
            .map(|a| {
                let (z, p) = self.zonk(a);
                pending |= p;
                z
            })
            .collect();
        let binds: Vec<Binding> = t
            .binds
            .iter()
            .map(|b| {
                let bt = b.ty.as_deref().map(|inner| {
                    let (z, p) = self.zonk(inner);
                    pending |= p;
                    Box::new(z)
                });
                Binding {
                    ty: bt,
                    ..b.clone()
                }
            })
            .collect();
        let cases: Vec<Case> = t
            .cases
            .iter()
            .map(|c| {
                let body = c.body.as_deref().map(|inner| {
                    let (z, p) = self.zonk(inner);
                    pending |= p;
                    Box::new(z)
                });
                Case {
                    body,
                    ..c.clone()
                }
            })
            .collect();
        let formula = t.formula.as_ref().map(|f| {
            let (zf, p) = self.zonk_formula(f);
            pending |= p;
            zf
        });

        if t.kind == TermKind::App && args.len() > 1 && args[0].kind == TermKind::Lam {
            let reduced = beta_reduce(&args[0], &args[1..]);
            return self.zonk(&reduced);
        }

        let mut out = t.clone();
        out.ty = ty;
        out.args = args;
        out.binds = binds;
        out.cases = cases;
        out.formula = formula;
        (out, pending)
    }

    fn zonk_formula(&self, f: &Formula) -> (Formula, bool) {
        let mut vars = det_set();
        formula_vars(f, &mut vars);
        let mut sub: DetHashMap<String, LinExpr> = det_map();
        let mut pending = false;
        for v in &vars {
            if !v.starts_with('?') {
                continue;
            }
            if let Some(sol) = self.sol.get(v) {
                let (z, p) = self.zonk(sol);
                pending |= p;
                if let Some(lin) = term_to_lin_expr(&z) {
                    sub.insert(v.clone(), lin);
                } else {
                    pending = true;
                }
            } else {
                pending = true;
            }
        }
        if sub.is_empty() {
            return (f.clone(), pending);
        }
        match subst_formula(f, &sub) {
            Ok(zf) => {
                if formula_has_meta(&zf) {
                    pending = true;
                }
                (zf, pending)
            }
            Err(_) => (f.clone(), true),
        }
    }

    /// Unifies `a` and `b` under bound variables `bound` (which may not escape into solutions),
    /// optionally falling back to NbE definitional equality in `ctx`.
    pub fn unify(
        &mut self,
        a: &Term,
        b: &Term,
        bound: &DetHashSet<String>,
        ctx: Option<&Ctx<'_>>,
    ) -> Result<(), KernelError> {
        let (za, _) = self.zonk(a);
        let (zb, _) = self.zonk(b);
        let a = unwrap_computation(&za);
        let b = unwrap_computation(&zb);

        if is_proof_like(a) && is_proof_like(b) {
            return Ok(());
        }
        if is_meta(a) && is_meta(b) && a.name == b.name {
            return Ok(());
        }
        if is_meta(a) {
            return self.solve(&a.name, &[], b, bound);
        }
        if is_meta(b) {
            return self.solve(&b.name, &[], a, bound);
        }
        if let Some(vars) = pattern_spine(a, bound) {
            return self.solve(&a.args[0].name, &vars, b, bound);
        }
        if let Some(vars) = pattern_spine(b, bound) {
            return self.solve(&b.args[0].name, &vars, a, bound);
        }
        if let Some([lhs, rhs]) = offset_solution(a, b) {
            return self.unify(&lhs, &rhs, bound, ctx);
        }
        if let Some([lhs, rhs]) = offset_solution(b, a) {
            return self.unify(&lhs, &rhs, bound, ctx);
        }

        if a.kind != b.kind
            || a.name != b.name
            || a.text != b.text
            || a.value != b.value
            || a.universe != b.universe
            || a.mult != b.mult
            || !same_row(&a.effect, &b.effect)
            || (a.kind != TermKind::Pi && a.grade != b.grade)
            || a.formula.is_some() != b.formula.is_some()
            || a.args.len() != b.args.len()
            || a.binds.len() != b.binds.len()
        {
            if let Some(c) = ctx
                && bound.is_empty()
                && !occurs_meta(a)
                && !occurs_meta(b)
                && def_eq_in(c, a, b)
            {
                return Ok(());
            }
            return Err(KernelError::msg(format!("cannot unify {a} with {b}")));
        }

        if a.kind == TermKind::Let && !a.binds.is_empty() && !a.args.is_empty() {
            // The bound value is outside the binder's scope.
            self.unify(&a.args[0], &b.args[0], bound, ctx)?;
            let la = Term {
                kind: TermKind::Lam,
                binds: a.binds.clone(),
                args: a.args[1..].to_vec(),
                ..Term::default()
            };
            let lb = Term {
                kind: TermKind::Lam,
                binds: b.binds.clone(),
                args: b.args[1..].to_vec(),
                ..Term::default()
            };
            return self.unify(&la, &lb, bound, ctx);
        }

        let mut inner = bound.clone();
        let mut a_binds = a.binds.clone();
        let mut b_binds = b.binds.clone();
        let mut a_args = a.args.clone();
        let mut b_args = b.args.clone();
        let mut a_formula = a.formula.clone();
        let mut b_formula = b.formula.clone();

        if !a_binds.is_empty() {
            for i in 0..a_binds.len() {
                match (a_binds[i].ty.as_deref(), b_binds[i].ty.as_deref()) {
                    (Some(at), Some(bt)) => self.unify(at, bt, &inner, ctx)?,
                    (None, None) => {}
                    _ => return Err(KernelError::msg(format!("cannot unify {a} with {b}"))),
                }
                let mut name = a_binds[i].name.clone();
                let bn = b_binds[i].name.clone();
                if bn != name {
                    name = fresh_avoiding(&name, a, b, &inner);
                    let old_a = a_binds[i].name.clone();
                    rename_in(&mut a_binds, &mut a_args, i, &old_a, &name);
                    rename_in(&mut b_binds, &mut b_args, i, &bn, &name);
                    if let Some(ref fa) = a_formula {
                        let mut ren = det_map();
                        ren.insert(old_a, name.clone());
                        a_formula = Some(rename_formula(fa, &ren));
                    }
                    if let Some(ref fb) = b_formula {
                        let mut ren = det_map();
                        ren.insert(bn, name.clone());
                        b_formula = Some(rename_formula(fb, &ren));
                    }
                }
                inner.insert(name);
            }
        }

        for (aa, ba) in a_args.iter().zip(&b_args) {
            self.unify(aa, ba, &inner, ctx)?;
        }

        if let (Some(fa), Some(fb)) = (a_formula.as_ref(), b_formula.as_ref()) {
            let eq = match (canon_text(fa), canon_text(fb)) {
                (Ok(ta), Ok(tb)) => ta == tb,
                _ => fa == fb,
            };
            if !eq {
                if let Some(c) = ctx
                    && bound.is_empty()
                    && !occurs_meta(a)
                    && !occurs_meta(b)
                    && def_eq_in(c, a, b)
                {
                    return Ok(());
                }
                return Err(KernelError::msg(format!("cannot unify {a} with {b}")));
            }
        }

        if a.cases.len() != b.cases.len() {
            return Err(KernelError::msg(format!("cannot unify {a} with {b}")));
        }
        for (ca, cb) in a.cases.iter().zip(&b.cases) {
            if pattern_shape(ca.pattern.as_ref()) != pattern_shape(cb.pattern.as_ref()) {
                return Err(KernelError::msg(format!("cannot unify {a} with {b}")));
            }
            let va = pattern_order(ca.pattern.as_ref());
            let vb = pattern_order(cb.pattern.as_ref());
            let mut arm_bound = inner.clone();
            let (Some(mut ba), Some(mut bb)) = (ca.body.as_deref().cloned(), cb.body.as_deref().cloned()) else {
                if ca.body.is_none() && cb.body.is_none() {
                    continue;
                }
                return Err(KernelError::msg(format!("cannot unify {a} with {b}")));
            };
            for (na, nb) in va.iter().zip(&vb) {
                let mut name = na.clone();
                if nb != &name {
                    name = fresh_avoiding(&name, &ba, &bb, &arm_bound);
                    let v = var_term(&name);
                    ba = subst_term(&ba, na, &v);
                    bb = subst_term(&bb, nb, &v);
                }
                arm_bound.insert(name);
            }
            self.unify(&ba, &bb, &arm_bound, ctx)?;
        }

        Ok(())
    }

    fn solve(
        &mut self,
        name: &str,
        vars: &[String],
        t: &Term,
        bound: &DetHashSet<String>,
    ) -> Result<(), KernelError> {
        if occurs(name, t) {
            return Err(KernelError::msg(format!(
                "cannot solve {name} with {t}: it occurs in its own solution"
            )));
        }
        let mut allowed = det_set();
        for v in vars {
            allowed.insert(v.as_str());
        }
        let mut free = det_set();
        free_names(t, &mut free);
        for v in &free {
            if bound.contains(v) && !allowed.contains(v.as_str()) {
                return Err(KernelError::msg(format!(
                    "cannot solve {name}: {v} would escape its scope"
                )));
            }
        }
        let mut sol = t.clone();
        for v in vars.iter().rev() {
            sol = Term {
                kind: TermKind::Lam,
                binds: vec![Binding {
                    name: v.clone(),
                    mult: Mult::Unrestricted,
                    ..Binding::default()
                }],
                args: vec![sol],
                ..Term::default()
            };
        }
        self.sol.insert(name.to_string(), sol);
        Ok(())
    }
}

pub fn is_meta(t: &Term) -> bool {
    t.kind == TermKind::Var && t.name.starts_with('?')
}

pub fn is_proof_like(t: &Term) -> bool {
    matches!(t.kind, TermKind::Proof | TermKind::Assume)
}

pub fn occurs_meta(t: &Term) -> bool {
    if is_meta(t) {
        return true;
    }
    if t.ty.as_deref().is_some_and(occurs_meta) {
        return true;
    }
    if t.args.iter().any(occurs_meta) {
        return true;
    }
    if t.binds
        .iter()
        .any(|b| b.ty.as_deref().is_some_and(occurs_meta))
    {
        return true;
    }
    if t.cases
        .iter()
        .any(|c| c.body.as_deref().is_some_and(occurs_meta))
    {
        return true;
    }
    t.formula.as_ref().is_some_and(formula_has_meta)
}

pub fn occurs(name: &str, t: &Term) -> bool {
    if t.kind == TermKind::Var && t.name == name {
        return true;
    }
    if t.ty.as_deref().is_some_and(|inner| occurs(name, inner)) {
        return true;
    }
    if t.args.iter().any(|a| occurs(name, a)) {
        return true;
    }
    if t.binds
        .iter()
        .any(|b| b.ty.as_deref().is_some_and(|inner| occurs(name, inner)))
    {
        return true;
    }
    if t.cases.iter().any(|c| {
        if let Some(ref p) = c.pattern
            && pattern_binds_name(p, name)
        {
            return false;
        }
        c.body.as_deref().is_some_and(|b| occurs(name, b))
    }) {
        return true;
    }
    t.formula
        .as_ref()
        .is_some_and(|f| formula_mentions(f, name))
}

fn same_row(a: &Row, b: &Row) -> bool {
    row_includes(a, b) && row_includes(b, a)
}

fn pattern_binds_name(p: &Pattern, name: &str) -> bool {
    if p.kind == PatternKind::Var && p.name == name {
        return true;
    }
    let mut names = det_set();
    pattern_names(p, &mut names);
    names.contains(name)
}

fn formula_has_meta(f: &Formula) -> bool {
    let mut vars = det_set();
    formula_vars(f, &mut vars);
    if vars.iter().any(|v| v.starts_with('?')) {
        return true;
    }
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    atoms.iter().any(|a| a.contains('?'))
}

fn formula_mentions(f: &Formula, name: &str) -> bool {
    let mut vars = det_set();
    formula_vars(f, &mut vars);
    if vars.contains(name) {
        return true;
    }
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    atoms.iter().any(|a| key_mentions(a, name))
}

fn term_to_lin_expr(t: &Term) -> Option<LinExpr> {
    match t.kind {
        TermKind::Var => Some(lin_atom(&t.name)),
        TermKind::Lit if t.name == "int" => parse_num(&t.text).ok().map(lin_const),
        TermKind::Cast if !t.args.is_empty() => term_to_lin_expr(&t.args[0]),
        TermKind::Prim => match (t.name.as_str(), t.args.as_slice()) {
            ("+", [a, b]) => {
                let mut l = term_to_lin_expr(a)?;
                add_lin_checked(&mut l, &term_to_lin_expr(b)?, 1).ok()?;
                Some(l)
            }
            ("-", [a, b]) => {
                let mut l = term_to_lin_expr(a)?;
                add_lin_checked(&mut l, &term_to_lin_expr(b)?, -1).ok()?;
                Some(l)
            }
            ("*", [a, b]) => mul_lin(&term_to_lin_expr(a)?, &term_to_lin_expr(b)?).ok(),
            _ => None,
        },
        _ => None,
    }
}

/// Applies a λ-term from a pattern solution to arguments.
pub fn beta_reduce(fn_term: &Term, args: &[Term]) -> Term {
    let mut cur = fn_term.clone();
    let mut rest = args;
    while !rest.is_empty()
        && cur.kind == TermKind::Lam
        && !cur.binds.is_empty()
        && !cur.args.is_empty()
    {
        cur = subst_term(&cur.args[0], &cur.binds[0].name, &rest[0]);
        rest = &rest[1..];
    }
    if rest.is_empty() {
        return cur;
    }
    let mut all = Vec::with_capacity(1 + rest.len());
    all.push(cur);
    all.extend_from_slice(rest);
    Term {
        kind: TermKind::App,
        args: all,
        ..Term::default()
    }
}

/// Reduces `x + c ≡ d` (`c, d` natural literals, `d ≥ c`) to `x ≡ d − c`.
fn offset_solution(a: &Term, b: &Term) -> Option<[Term; 2]> {
    if a.kind != TermKind::Prim
        || a.name != "+"
        || a.args.len() != 2
        || b.kind != TermKind::Lit
        || b.name != "int"
    {
        return None;
    }
    let c = &a.args[1];
    if c.kind != TermKind::Lit || c.name != "int" {
        return None;
    }
    let cv = parse_int_text(&c.text)?;
    let dv = parse_int_text(&b.text)?;
    if cv < 0 || dv < cv {
        return None;
    }
    let n = dv - cv;
    let lit = Term {
        kind: TermKind::Lit,
        name: "int".to_string(),
        text: n.to_string(),
        value: n as u64,
        ty: b.ty.clone(),
        ..Term::default()
    };
    Some([a.args[0].clone(), lit])
}

fn parse_int_text(s: &str) -> Option<i64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).ok()
    } else {
        s.parse::<i64>().ok()
    }
}

/// Recognizes `?m x₁ … xₙ` where `xᵢ` are distinct bound variables.
fn pattern_spine(t: &Term, bound: &DetHashSet<String>) -> Option<Vec<String>> {
    if t.kind != TermKind::App || t.args.len() < 2 || !is_meta(&t.args[0]) {
        return None;
    }
    let mut seen = det_set();
    let mut vars = Vec::with_capacity(t.args.len() - 1);
    for a in &t.args[1..] {
        if a.kind != TermKind::Var || !bound.contains(&a.name) || !seen.insert(a.name.as_str()) {
            return None;
        }
        vars.push(a.name.clone());
    }
    Some(vars)
}

fn rename_in(binds: &mut [Binding], args: &mut [Term], idx: usize, old: &str, name: &str) {
    let to = var_term(name);
    binds[idx].name = name.to_string();
    for b in &mut binds[idx + 1..] {
        if let Some(ty) = b.ty.as_deref() {
            b.ty = Some(Box::new(subst_term(ty, old, &to)));
        }
    }
    for a in args {
        *a = subst_term(a, old, &to);
    }
}

fn fresh_avoiding(base: &str, a: &Term, b: &Term, bound: &DetHashSet<String>) -> String {
    let mut avoid = det_set();
    free_names(a, &mut avoid);
    free_names(b, &mut avoid);
    for k in bound {
        avoid.insert(k.clone());
    }
    if !avoid.contains(base) {
        return base.to_string();
    }
    let candidate = alpha_fresh(base, a, b);
    if !avoid.contains(&candidate) {
        return candidate;
    }
    let stem = if base.is_empty() || base == "_" {
        "x"
    } else {
        base
    };
    let mut i = 1usize;
    loop {
        let name = format!("{stem}${i}");
        if !avoid.contains(&name) {
            return name;
        }
        i += 1;
    }
}
