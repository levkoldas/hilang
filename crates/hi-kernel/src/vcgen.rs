//! Pure verification-condition (VC) derivation shared directly between `hi-kernel`
//! and `hi-core` so that elaborated obligations and kernel-checked goals/hypotheses
//! are guaranteed 100% identical.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};

use crate::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, CompOp, DIV_UNCHECKED, Decl, Formula,
    KernelError, LinExpr, LogicOp, MMIO_RESOURCE, MOD_UNCHECKED, Obligation, PRIM_ADD_WRAP,
    PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Term, TermKind, array_call,
    builtin_stripped, builtin_type, con, is_bool_type, is_int_type, is_nat_type, logical_builtin,
    mmio_builtin, named_binder, pi_head, subst_term, type_base, unit_type, unwrap_computation,
    var_term,
};
use crate::formula::{
    WRAP_MODULUS, add_lin_checked, app_atom, app_key, atom_f, canon_text, conj, disj, div_facts,
    div_value, float_app, float_compare, lin_atom, lin_const, lin_plus, mul_lin, negate_formula,
    negate_lin, parse_formula, parse_num, range_facts, rem_facts, single_atom, string_atom,
    subst_formula, trivial, wrap_modulus_fact,
};
use crate::{Ctx, KEnv};

/// One verification condition derived from a declaration.
#[derive(Debug, Clone)]
pub struct Vc {
    pub kind: String,
    pub decl: String,
    pub goal: String,
    pub hyps: Vec<String>,
    pub ints: Vec<String>,
    pub span: Span,
    pub err: Option<KernelError>,
}

#[derive(Debug, Clone)]
pub struct Pred {
    pub var: String,
    pub formula: Formula,
}

/// Lists the refinement predicates of `t`, outermost first (including `Nat` → `v ≥ 0`).
pub fn preds_of(t: &Term) -> Vec<Pred> {
    let mut out = Vec::new();
    let mut cur = type_base(t);
    loop {
        if cur.kind == TermKind::Refine
            && !cur.args.is_empty()
            && let Some(ref f) = cur.formula
        {
            let v = if cur.name.is_empty() || cur.name == "_" {
                "v".to_string()
            } else {
                cur.name.clone()
            };
            out.push(Pred {
                var: v,
                formula: f.clone(),
            });
            cur = type_base(&cur.args[0]);
            continue;
        }
        if cur.kind == TermKind::Con && cur.name == "Nat" {
            out.push(Pred {
                var: "v".to_string(),
                formula: atom_f(lin_atom("v"), CompOp::Ge, LinExpr::default()),
            });
        }
        return out;
    }
}

/// Instantiates every predicate in `preds` at value `val` under parameter substitution `sub`.
pub fn inst_preds(
    preds: &[Pred],
    val: &LinExpr,
    sub: &DetHashMap<String, LinExpr>,
) -> Result<Vec<Formula>, KernelError> {
    let mut out = Vec::with_capacity(preds.len());
    for p in preds {
        let mut m = sub.clone();
        m.insert(p.var.clone(), val.clone());
        out.push(subst_formula(&p.formula, &m)?);
    }
    Ok(out)
}

#[derive(Clone)]
struct LCtx<'a> {
    hyps: Vec<String>,
    ints: Vec<String>,
    names: DetHashMap<String, LinExpr>,
    ctx: Ctx<'a>,
}

impl<'a> LCtx<'a> {
    fn new(env: &'a KEnv<'a>) -> Self {
        Self {
            hyps: Vec::new(),
            ints: Vec::new(),
            names: det_map(),
            ctx: Ctx::new(env),
        }
    }

    fn with_formulas(&self, fs: &[Formula]) -> Self {
        let mut n = self.clone();
        for f in fs {
            if f.kind == LogicOp::True {
                continue;
            }
            if let Ok(text) = canon_text(f) {
                n.hyps.push(text);
            }
        }
        n
    }

    fn with_ints(&self, ints: &[String]) -> Self {
        if ints.is_empty() {
            return self.clone();
        }
        let mut n = self.clone();
        n.ints.extend(ints.iter().cloned());
        n
    }

    fn bind(&self, name: String, val: LinExpr, ty: Option<Term>) -> Self {
        let mut n = self.clone();
        n.names.insert(name.clone(), val);
        n.ctx = n.ctx.bind(
            name,
            Some(ty.unwrap_or_else(unit_type)),
            Mult::Unrestricted,
        );
        n
    }
}

#[derive(Debug, Clone, Default)]
struct SymVal {
    lin: Option<LinExpr>,
    facts: Vec<Formula>,
    ints: Vec<String>,
    cond: Option<Formula>,
    never: bool,
}

/// Pure VC generator parameterized by an immutable shared `&KEnv`.
pub struct VcGen<'a> {
    env: &'a KEnv<'a>,
}

impl<'a> VcGen<'a> {
    pub fn new(env: &'a KEnv<'a>) -> Self {
        Self { env }
    }

    /// Derives all verification conditions for declaration `d`.
    pub fn decl_vcs(&self, d: &Decl) -> Vec<Vc> {
        let mut st = DeclVcState {
            env: self.env,
            decl: d.name.clone(),
            out: Vec::new(),
            fresh: 0,
            used: det_set(),
        };
        let mut lctx = LCtx::new(self.env);
        for b in &d.params {
            st.used.insert(b.name.clone());
            let v = lin_atom(&b.name);
            let bt = b.ty.as_deref().cloned();
            lctx = lctx.bind(b.name.clone(), v.clone(), bt.clone());
            if let Some(ref ty) = bt {
                if let Ok(fs) = inst_preds(&preds_of(ty), &v, &det_map()) {
                    lctx = lctx.with_formulas(&fs);
                }
                if is_int_type(ty) {
                    lctx = lctx.with_ints(std::slice::from_ref(&b.name));
                }
                if is_bool_type(ty) {
                    lctx = lctx.with_formulas(&[
                        atom_f(lin_const(0), CompOp::Le, v.clone()),
                        atom_f(v, CompOp::Le, lin_const(1)),
                    ]);
                }
            }
        }
        for c in &d.contracts {
            if c.kind == "requires"
                && let Some(ref f) = c.formula
            {
                lctx = lctx.with_formulas(std::slice::from_ref(f));
            }
        }
        if let Some(body) = d.body.as_deref() {
            let mut ensures: Vec<Pred> = Vec::new();
            if let Some(res) = d.result.as_deref() {
                ensures.extend(preds_of(res));
            }
            for c in &d.contracts {
                if c.kind == "ensures"
                    && let Some(ref f) = c.formula
                {
                    ensures.push(Pred {
                        var: "result".to_string(),
                        formula: f.clone(),
                    });
                }
            }
            st.check_expr(&lctx, body, &ensures, "result");
        }
        for cl in &d.clauses {
            if let Some(body) = cl.body.as_deref() {
                st.eval(&lctx, body);
            }
        }
        st.out
    }
}

struct DeclVcState<'a> {
    env: &'a KEnv<'a>,
    decl: String,
    out: Vec<Vc>,
    fresh: usize,
    used: DetHashSet<String>,
}

impl<'a> DeclVcState<'a> {
    fn fresh_atom(&mut self, base: &str) -> String {
        let base = if base.is_empty() || base.contains(['(', ')', ' ', '*', ',']) {
            "t"
        } else {
            base
        };
        loop {
            self.fresh += 1;
            let name = format!("{base}${}", self.fresh);
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }

    fn emit(&mut self, ctx: &LCtx<'a>, kind: &str, goal: Option<&Formula>, span: Span, err: Option<KernelError>) {
        let mut vc = Vc {
            kind: kind.to_string(),
            decl: self.decl.clone(),
            goal: String::new(),
            hyps: Vec::new(),
            ints: Vec::new(),
            span,
            err,
        };
        if vc.err.is_none()
            && let Some(g) = goal
        {
            if trivial(g) {
                return;
            }
            match canon_text(g) {
                Ok(t) => vc.goal = t,
                Err(e) => vc.err = Some(e),
            }
        }
        let mut seen = det_set();
        for h in &ctx.hyps {
            if seen.insert(h.clone()) {
                vc.hyps.push(h.clone());
            }
        }
        let mut seen_ints = det_set();
        for i in &ctx.ints {
            if seen_ints.insert(i.clone()) {
                vc.ints.push(i.clone());
            }
        }
        self.out.push(vc);
    }

    fn check_expr(&mut self, ctx: &LCtx<'a>, t: &Term, want: &[Pred], kind: &str) {
        match t.kind {
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let b = &t.binds[0];
                let sv = self.eval(ctx, &t.args[0]);
                if sv.never {
                    return;
                }
                let at = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let val = sv.lin.unwrap_or_else(|| lin_atom(&self.fresh_atom(&b.name)));
                if let Some(bt) = b.ty.as_deref() {
                    let bpreds = preds_of(bt);
                    if !bpreds.is_empty() {
                        match inst_preds(&bpreds, &val, &det_map()) {
                            Ok(fs) => {
                                for f in &fs {
                                    self.emit(&at, "refinement", Some(f), t.args[0].span, None);
                                }
                            }
                            Err(e) => self.emit(&at, "refinement", None, t.args[0].span, Some(e)),
                        }
                    }
                }
                let mut inner = at.bind(b.name.clone(), val.clone(), b.ty.as_deref().cloned());
                if let Some(bt) = b.ty.as_deref() {
                    if let Ok(fs) = inst_preds(&preds_of(bt), &val, &det_map()) {
                        inner = inner.with_formulas(&fs);
                    }
                    if is_int_type(bt)
                        && let Some(a) = single_atom(&val)
                    {
                        inner = inner.with_ints(&[a.to_string()]);
                    }
                }
                self.check_expr(&inner, &t.args[1], want, kind);
            }
            TermKind::If if t.args.len() == 3 => {
                let cv = self.eval(ctx, &t.args[0]);
                if cv.never {
                    return;
                }
                let at = ctx.with_formulas(&cv.facts).with_ints(&cv.ints);
                let (t_ctx, f_ctx) = if let Some(ref cf) = cv.cond {
                    (
                        at.with_formulas(std::slice::from_ref(cf)),
                        at.with_formulas(&[negate_formula(cf)]),
                    )
                } else {
                    (at.clone(), at)
                };
                self.check_expr(&t_ctx, &t.args[1], want, kind);
                self.check_expr(&f_ctx, &t.args[2], want, kind);
            }
            TermKind::Match if !t.args.is_empty() => {
                let sv = self.eval(ctx, &t.args[0]);
                if sv.never {
                    return;
                }
                let at = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let mut skipped: Vec<Formula> = Vec::new();
                for cs in &t.cases {
                    let mut arm = at.with_formulas(&skipped);
                    if let Some(ref pat) = cs.pattern {
                        match pat.kind {
                            PatternKind::Var => {
                                let v = sv
                                    .lin
                                    .clone()
                                    .unwrap_or_else(|| lin_atom(&self.fresh_atom(&pat.name)));
                                arm = arm.bind(pat.name.clone(), v, None);
                            }
                            PatternKind::Literal => {
                                if let (Some(sl), Ok(n)) = (&sv.lin, parse_num(&pat.lit)) {
                                    arm = arm.with_formulas(&[atom_f(
                                        sl.clone(),
                                        CompOp::Eq,
                                        lin_const(n),
                                    )]);
                                    skipped.push(atom_f(sl.clone(), CompOp::Ne, lin_const(n)));
                                }
                            }
                            PatternKind::Ctor => {
                                arm = self.bind_ctor_pattern(arm, pat, &t.args[0], sv.lin.as_ref());
                            }
                            PatternKind::Inl | PatternKind::Inr | PatternKind::Tuple => {
                                let scrut_ty = t.args[0]
                                    .ty
                                    .as_deref()
                                    .map(unwrap_computation)
                                    .cloned()
                                    .or_else(|| {
                                        crate::typecheck::infer(&arm.ctx, &t.args[0])
                                            .ok()
                                            .map(|ty| unwrap_computation(&ty).clone())
                                    });
                                arm = self.bind_structural_pattern(arm, pat, scrut_ty.as_ref());
                            }
                            _ => {}
                        }
                    }
                    if let Some(body) = cs.body.as_deref() {
                        self.check_expr(&arm, body, want, kind);
                    }
                }
            }
            _ => {
                let sv = self.eval(ctx, t);
                if sv.never || want.is_empty() {
                    return;
                }
                let at = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let val = sv.lin.unwrap_or_else(|| lin_atom(&self.fresh_atom("res")));
                match inst_preds(want, &val, &det_map()) {
                    Ok(fs) => {
                        for f in &fs {
                            self.emit(&at, kind, Some(f), t.span, None);
                        }
                    }
                    Err(e) => self.emit(&at, kind, None, t.span, Some(e)),
                }
            }
        }
    }

    fn bind_ctor_pattern(
        &mut self,
        mut arm: LCtx<'a>,
        pat: &Pattern,
        scrut: &Term,
        sv_lin: Option<&LinExpr>,
    ) -> LCtx<'a> {
        let impl_n = pat.implicit.min(pat.args.len());
        let ci = self.env.ctor_info.get(&pat.name);
        let mut term_sub: Vec<(String, Term)> = Vec::new();
        if let Some(ci) = ci
            && let Some(info) = self.env.data.get(&ci.data_name)
        {
            let scrut_ty = scrut
                .ty
                .as_deref()
                .map(unwrap_computation)
                .cloned()
                .or_else(|| {
                    crate::typecheck::infer(&arm.ctx, scrut)
                        .ok()
                        .map(|ty| unwrap_computation(&ty).clone())
                });
            if let Some(ref raw_st) = scrut_ty {
                let st = type_base(raw_st);
                if st.kind == TermKind::Con && st.args.len() == info.tele.len() {
                    for (j, &pos) in info.params.iter().enumerate() {
                        if let Some(pb) = ci.params.get(j) {
                            term_sub.push((pb.name.clone(), st.args[pos].clone()));
                        }
                    }
                }
            }
        }
        let apply_sub = |mut ty: Term, sub: &[(String, Term)]| -> Term {
            for (k, v) in sub {
                ty = subst_term(&ty, k, v);
            }
            ty
        };
        let mut sub = arm.names.clone();
        // Bind erased index pattern variables
        for (i, a) in pat.args[..impl_n].iter().enumerate() {
            let lb = ci.and_then(|c| c.locals.get(i));
            let ity = lb
                .and_then(|b| b.ty.as_deref())
                .map(|ty| apply_sub(ty.clone(), &term_sub));
            let iname = if a.kind == PatternKind::Var {
                a.name.clone()
            } else {
                self.fresh_atom("i")
            };
            let il = lin_atom(&iname);
            if let Some(lb) = lb
                && named_binder(&lb.name)
                && lb.name != iname
            {
                term_sub.push((lb.name.clone(), var_term(&iname)));
                sub.insert(lb.name.clone(), il.clone());
            }
            sub.insert(iname.clone(), il.clone());
            arm = arm.bind(iname.clone(), il.clone(), ity.clone());
            if let Some(ref ty) = ity {
                if let Ok(fs) = inst_preds(&preds_of(ty), &il, &sub) {
                    arm = arm.with_formulas(&fs);
                }
                if is_int_type(ty) {
                    arm = arm.with_ints(&[iname]);
                }
            }
        }
        let mut field_lins = Vec::new();
        for (i, a) in pat.args[impl_n..].iter().enumerate() {
            let fb = ci.and_then(|c| c.fields.get(i));
            let fty = fb
                .and_then(|f| f.ty.as_deref())
                .map(|ty| apply_sub(ty.clone(), &term_sub));
            let fname = if a.kind == PatternKind::Var {
                a.name.clone()
            } else {
                self.fresh_atom("f")
            };
            let fl = lin_atom(&fname);
            field_lins.push(fl.clone());
            if let Some(fb) = fb
                && named_binder(&fb.name)
                && fb.name != fname
            {
                term_sub.push((fb.name.clone(), var_term(&fname)));
                sub.insert(fb.name.clone(), fl.clone());
            }
            sub.insert(fname.clone(), fl.clone());
            arm = arm.bind(fname.clone(), fl.clone(), fty.clone());
            if let Some(ref ty) = fty {
                if let Ok(fs) = inst_preds(&preds_of(ty), &fl, &sub) {
                    arm = arm.with_formulas(&fs);
                }
                if is_int_type(ty) {
                    arm = arm.with_ints(&[fname]);
                }
            }
        }
        if let Some(sl) = sv_lin {
            let ctor_val = if field_lins.is_empty() {
                lin_atom(&pat.name)
            } else {
                app_atom(&pat.name, &field_lins)
            };
            arm = arm.with_formulas(&[atom_f(sl.clone(), CompOp::Eq, ctor_val)]);
        }
        arm
    }

    fn bind_structural_pattern(
        &mut self,
        mut arm: LCtx<'a>,
        pat: &Pattern,
        scrut_ty: Option<&Term>,
    ) -> LCtx<'a> {
        let ty = scrut_ty.map(|t| type_base(unwrap_computation(t)));
        match pat.kind {
            PatternKind::Var => {
                let v = lin_atom(&pat.name);
                arm = arm.bind(pat.name.clone(), v.clone(), scrut_ty.cloned());
                if let Some(t) = scrut_ty {
                    let sub = arm.names.clone();
                    if let Ok(fs) = inst_preds(&preds_of(t), &v, &sub) {
                        arm = arm.with_formulas(&fs);
                    }
                    if is_int_type(t) {
                        arm = arm.with_ints(std::slice::from_ref(&pat.name));
                    }
                }
                arm
            }
            PatternKind::Wildcard => arm,
            PatternKind::Inl if !pat.args.is_empty() => {
                let elem_ty = ty.filter(|t| t.kind == TermKind::Sum).and_then(|t| t.args.first());
                self.bind_structural_pattern(arm, &pat.args[0], elem_ty)
            }
            PatternKind::Inr if !pat.args.is_empty() => {
                let elem_ty = ty.filter(|t| t.kind == TermKind::Sum).and_then(|t| t.args.get(1));
                self.bind_structural_pattern(arm, &pat.args[0], elem_ty)
            }
            PatternKind::Tuple if pat.args.len() >= 2 => {
                let (fst_ty, snd_ty, binder_name) = match ty {
                    Some(st) if st.kind == TermKind::Sigma && !st.args.is_empty() => {
                        let b = st.binds.first();
                        (
                            b.and_then(|bb| bb.ty.as_deref()),
                            st.args.first(),
                            b.map(|bb| bb.name.as_str()).unwrap_or(""),
                        )
                    }
                    Some(st) if st.kind == TermKind::Prod && st.args.len() >= 2 => {
                        (st.args.first(), st.args.get(1), "")
                    }
                    _ => (None, None, ""),
                };
                // Bind first component (even if wildcard, bind a fresh witness if Sigma binder is named!)
                let fst_witness = if pat.args[0].kind == PatternKind::Var {
                    pat.args[0].name.clone()
                } else if !binder_name.is_empty() && binder_name != "_" {
                    binder_name.to_string()
                } else {
                    String::new()
                };
                arm = self.bind_structural_pattern(arm, &pat.args[0], fst_ty);
                if pat.args[0].kind == PatternKind::Wildcard && !fst_witness.is_empty() {
                    let wl = lin_atom(&fst_witness);
                    arm = arm.bind(fst_witness.clone(), wl.clone(), fst_ty.cloned());
                    if let Some(ft) = fst_ty {
                        let sub = arm.names.clone();
                        if let Ok(fs) = inst_preds(&preds_of(ft), &wl, &sub) {
                            arm = arm.with_formulas(&fs);
                        }
                        if is_int_type(ft) {
                            arm = arm.with_ints(std::slice::from_ref(&fst_witness));
                        }
                    }
                }
                let subbed_snd = snd_ty.map(|st| {
                    if !binder_name.is_empty() && !fst_witness.is_empty() && binder_name != fst_witness {
                        subst_term(st, binder_name, &var_term(&fst_witness))
                    } else {
                        st.clone()
                    }
                });
                self.bind_structural_pattern(arm, &pat.args[1], subbed_snd.as_ref())
            }
            _ => arm,
        }
    }

    fn eval(&mut self, ctx: &LCtx<'a>, t: &Term) -> SymVal {
        match t.kind {
            TermKind::Proj if !t.args.is_empty() => {
                let sv = self.eval(ctx, &t.args[0]);
                let mut proj_ty = t.ty.as_deref().cloned();
                if proj_ty.is_none() {
                    let st = t.args[0]
                        .ty
                        .as_deref()
                        .map(unwrap_computation)
                        .cloned()
                        .or_else(|| {
                            crate::typecheck::infer(&ctx.ctx, &t.args[0])
                                .ok()
                                .map(|ty| unwrap_computation(&ty).clone())
                        });
                    if let Some(ref st) = st {
                        let base = type_base(st);
                        match base.kind {
                            TermKind::Sigma if !base.args.is_empty() => {
                                if t.value == 1 {
                                    proj_ty = base.binds.first().and_then(|b| b.ty.as_deref().cloned());
                                } else if t.value == 2 {
                                    proj_ty = base.args.first().cloned();
                                }
                            }
                            TermKind::Prod => {
                                let idx = (t.value as usize).saturating_sub(1);
                                proj_ty = base.args.get(idx).cloned();
                            }
                            _ => {}
                        }
                    }
                }
                let mut r = self.opaque("proj", proj_ty.as_ref());
                r.facts.extend(sv.facts);
                r.ints.extend(sv.ints);
                r
            }
            TermKind::Var => {
                if let Some(v) = ctx.names.get(&t.name) {
                    return SymVal {
                        lin: Some(v.clone()),
                        ..SymVal::default()
                    };
                }
                if ctx.ctx.lookup(&t.name).is_some() || self.env.ctors.contains_key(&t.name) {
                    return SymVal {
                        lin: Some(lin_atom(&t.name)),
                        ..SymVal::default()
                    };
                }
                if let Some(ty) = self.env.global_type(&t.name)
                    && type_base(unwrap_computation(&ty)).kind != TermKind::Pi
                {
                    let mut facts = Vec::new();
                    let mut ints = Vec::new();
                    let res_lin = lin_atom(&t.name);
                    if let Some(d) = self.env.decl_by_name(&t.name) {
                        for c in &d.contracts {
                            if c.kind == "requires"
                                && let Some(ref f) = c.formula
                            {
                                self.emit(ctx, "requires", Some(f), t.span, None);
                            }
                        }
                        for c in &d.contracts {
                            if c.kind == "ensures"
                                && let Some(ref f) = c.formula
                            {
                                let mut esub = det_map();
                                esub.insert("result".to_string(), res_lin.clone());
                                if let Ok(sf) = subst_formula(f, &esub) {
                                    facts.push(sf);
                                }
                            }
                        }
                    }
                    let res_ty = unwrap_computation(&ty);
                    if let Ok(fs) = inst_preds(&preds_of(res_ty), &res_lin, &det_map()) {
                        facts.extend(fs);
                    }
                    if is_int_type(res_ty) {
                        ints.push(t.name.clone());
                    }
                    return SymVal {
                        lin: Some(res_lin),
                        facts,
                        ints,
                        ..SymVal::default()
                    };
                }
                SymVal {
                    lin: Some(lin_atom(&t.name)),
                    ..SymVal::default()
                }
            }
            TermKind::Lit => {
                let lin = match t.name.as_str() {
                    "bool" => Some(lin_const(if t.text == "true" { 1 } else { 0 })),
                    "string" => Some(lin_atom(&string_atom(&t.text))),
                    "char" => Some(lin_const(t.value as i64)),
                    "float" => t
                        .text
                        .replace('_', "")
                        .parse::<f64>()
                        .ok()
                        .map(|f| lin_const(f.to_bits() as i64)),
                    _ => parse_num(&t.text).ok().map(lin_const),
                };
                let cond = if t.name == "bool" {
                    Some(if t.text == "true" {
                        Formula::true_f()
                    } else {
                        Formula::false_f()
                    })
                } else {
                    None
                };
                SymVal {
                    lin,
                    cond,
                    ..SymVal::default()
                }
            }
            TermKind::Unit => SymVal {
                lin: Some(lin_const(0)),
                ..SymVal::default()
            },
            TermKind::Assume => {
                if let Some(ref f) = t.formula {
                    self.emit(ctx, "assume", Some(f), t.span, None);
                } else {
                    self.emit(
                        ctx,
                        "assume",
                        None,
                        t.span,
                        Some(KernelError::type_err(t.span, "assume missing formula")),
                    );
                }
                self.opaque("assume", t.ty.as_deref())
            }
            TermKind::Cast if t.args.len() == 2 => {
                let sv = self.eval(ctx, &t.args[0]);
                if sv.never {
                    return sv;
                }
                let at = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let preds = preds_of(&t.args[1]);
                if !preds.is_empty() {
                    let val = sv.lin.clone().unwrap_or_else(|| lin_atom(&self.fresh_atom("cast")));
                    match inst_preds(&preds, &val, &det_map()) {
                        Ok(fs) => {
                            for f in &fs {
                                self.emit(&at, "cast", Some(f), t.span, None);
                            }
                        }
                        Err(e) => self.emit(&at, "cast", None, t.span, Some(e)),
                    }
                }
                sv
            }
            TermKind::Tick | TermKind::GradeAnn if !t.args.is_empty() => {
                self.eval(ctx, &t.args[0])
            }
            TermKind::Perform => {
                let mut facts = Vec::new();
                let mut ints = Vec::new();
                for a in &t.args {
                    let av = self.eval(ctx, a);
                    if av.never {
                        return av;
                    }
                    facts.extend(av.facts);
                    ints.extend(av.ints);
                }
                if t.name == "throw" {
                    return SymVal {
                        facts,
                        ints,
                        never: true,
                        ..SymVal::default()
                    };
                }
                let mut op = self.opaque("perf", t.ty.as_deref());
                op.facts.splice(0..0, facts);
                op.ints.splice(0..0, ints);
                op
            }
            TermKind::Prim => self.eval_prim(ctx, t),
            TermKind::App => self.eval_app(ctx, t),
            TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                let b = &t.binds[0];
                let sv = self.eval(ctx, &t.args[0]);
                if sv.never {
                    return sv;
                }
                let at = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let val = sv.lin.unwrap_or_else(|| lin_atom(&self.fresh_atom(&b.name)));
                if let Some(bt) = b.ty.as_deref() {
                    let bpreds = preds_of(bt);
                    if !bpreds.is_empty() {
                        match inst_preds(&bpreds, &val, &det_map()) {
                            Ok(fs) => {
                                for f in &fs {
                                    self.emit(&at, "refinement", Some(f), t.args[0].span, None);
                                }
                            }
                            Err(e) => self.emit(&at, "refinement", None, t.args[0].span, Some(e)),
                        }
                    }
                }
                let mut inner = at.bind(b.name.clone(), val.clone(), b.ty.as_deref().cloned());
                if let Some(bt) = b.ty.as_deref()
                    && let Ok(fs) = inst_preds(&preds_of(bt), &val, &det_map())
                {
                    inner = inner.with_formulas(&fs);
                }
                let mut res = self.eval(&inner, &t.args[1]);
                res.facts.extend(sv.facts);
                res.ints.extend(sv.ints);
                res
            }
            TermKind::If if t.args.len() == 3 => {
                let cv = self.eval(ctx, &t.args[0]);
                if cv.never {
                    return cv;
                }
                let at = ctx.with_formulas(&cv.facts).with_ints(&cv.ints);
                let (tc, fc) = if let Some(ref cf) = cv.cond {
                    (
                        at.with_formulas(std::slice::from_ref(cf)),
                        at.with_formulas(&[negate_formula(cf)]),
                    )
                } else {
                    (at.clone(), at)
                };
                let a = self.eval(&tc, &t.args[1]);
                let b = self.eval(&fc, &t.args[2]);
                if a.never && b.never {
                    return SymVal {
                        never: true,
                        ..SymVal::default()
                    };
                }
                let mut r = self.opaque("if", t.ty.as_deref());
                r.facts.extend(cv.facts);
                r.ints.extend(cv.ints);
                r.ints.extend(a.ints);
                r.ints.extend(b.ints);
                let r_lin = r.lin.clone().unwrap();
                let mut alts = Vec::new();
                if !a.never {
                    let mut parts = Vec::new();
                    if let Some(ref cf) = cv.cond {
                        parts.push(cf.clone());
                    }
                    if let Some(al) = a.lin {
                        parts.push(atom_f(r_lin.clone(), CompOp::Eq, al));
                    }
                    parts.extend(a.facts);
                    alts.push(conj(parts));
                }
                if !b.never {
                    let mut parts = Vec::new();
                    if let Some(ref cf) = cv.cond {
                        parts.push(negate_formula(cf));
                    }
                    if let Some(bl) = b.lin {
                        parts.push(atom_f(r_lin, CompOp::Eq, bl));
                    }
                    parts.extend(b.facts);
                    alts.push(conj(parts));
                }
                if !alts.is_empty() {
                    r.facts.push(disj(alts));
                }
                r
            }
            TermKind::Match if !t.args.is_empty() => {
                let sv = self.eval(ctx, &t.args[0]);
                if sv.never {
                    return sv;
                }
                let base = ctx.with_formulas(&sv.facts).with_ints(&sv.ints);
                let mut r = self.opaque("match", t.ty.as_deref());
                r.facts.extend(sv.facts);
                r.ints.extend(sv.ints);
                let r_lin = r.lin.clone().unwrap();
                let mut skipped: Vec<Formula> = Vec::new();
                let mut arms: Vec<Formula> = Vec::new();
                let mut all_never = true;
                for cs in &t.cases {
                    let mut arm_ctx = base.with_formulas(&skipped);
                    if let Some(ref pat) = cs.pattern {
                        match pat.kind {
                            PatternKind::Var => {
                                let v = sv
                                    .lin
                                    .clone()
                                    .unwrap_or_else(|| lin_atom(&self.fresh_atom(&pat.name)));
                                arm_ctx = arm_ctx.bind(pat.name.clone(), v, None);
                            }
                            PatternKind::Literal => {
                                if let (Some(sl), Ok(n)) = (&sv.lin, parse_num(&pat.lit)) {
                                    arm_ctx = arm_ctx.with_formulas(&[atom_f(
                                        sl.clone(),
                                        CompOp::Eq,
                                        lin_const(n),
                                    )]);
                                    skipped.push(atom_f(sl.clone(), CompOp::Ne, lin_const(n)));
                                }
                            }
                            PatternKind::Ctor => {
                                arm_ctx = self.bind_ctor_pattern(
                                    arm_ctx,
                                    pat,
                                    &t.args[0],
                                    sv.lin.as_ref(),
                                );
                            }
                            PatternKind::Inl | PatternKind::Inr | PatternKind::Tuple => {
                                let scrut_ty = t.args[0]
                                    .ty
                                    .as_deref()
                                    .map(unwrap_computation)
                                    .cloned()
                                    .or_else(|| {
                                        crate::typecheck::infer(&arm_ctx.ctx, &t.args[0])
                                            .ok()
                                            .map(|ty| unwrap_computation(&ty).clone())
                                    });
                                arm_ctx =
                                    self.bind_structural_pattern(arm_ctx, pat, scrut_ty.as_ref());
                            }
                            _ => {}
                        }
                    }
                    let Some(body) = cs.body.as_deref() else {
                        continue;
                    };
                    let b = self.eval(&arm_ctx, body);
                    if b.never {
                        continue;
                    }
                    all_never = false;
                    let mut parts: Vec<Formula> = arm_ctx.hyps[base.hyps.len()..]
                        .iter()
                        .filter_map(|h| parse_formula(h).ok())
                        .collect();
                    if let Some(bl) = b.lin {
                        parts.push(atom_f(r_lin.clone(), CompOp::Eq, bl));
                    }
                    parts.extend(b.facts);
                    arms.push(conj(parts));
                    r.ints.extend_from_slice(&arm_ctx.ints[base.ints.len()..]);
                    r.ints.extend(b.ints);
                }
                if all_never && !t.cases.is_empty() {
                    return SymVal {
                        never: true,
                        ..SymVal::default()
                    };
                }
                if !arms.is_empty() {
                    r.facts.push(disj(arms));
                }
                r
            }
            _ => {
                for a in &t.args {
                    self.eval(ctx, a);
                }
                self.opaque("v", t.ty.as_deref())
            }
        }
    }

    fn opaque(&mut self, base: &str, ty: Option<&Term>) -> SymVal {
        let name = self.fresh_atom(base);
        let lin = lin_atom(&name);
        let mut facts = Vec::new();
        let mut ints = Vec::new();
        if let Some(ty) = ty {
            if let Ok(fs) = inst_preds(&preds_of(ty), &lin, &det_map()) {
                facts.extend(fs);
            }
            if is_int_type(ty) {
                ints.push(name);
            }
        }
        SymVal {
            lin: Some(lin),
            facts,
            ints,
            cond: None,
            never: false,
        }
    }

    fn eval_prim(&mut self, ctx: &LCtx<'a>, t: &Term) -> SymVal {
        if t.args.len() != 2 {
            let mut facts = Vec::new();
            let mut ints = Vec::new();
            let mut arg_vals = Vec::with_capacity(t.args.len());
            for a in &t.args {
                let av = self.eval(ctx, a);
                if av.never {
                    return av;
                }
                facts.extend(av.facts.clone());
                ints.extend(av.ints.clone());
                arg_vals.push(av);
            }
            if t.args.len() == 1 {
                let av = &arg_vals[0];
                match t.name.as_str() {
                    "fneg" => {
                        if let Some(ref la) = av.lin {
                            return SymVal {
                                lin: Some(float_app("$fneg", std::slice::from_ref(la))),
                                facts,
                                ints,
                                ..SymVal::default()
                            };
                        }
                    }
                    "-" => {
                        if let Some(mut la) = av.lin.clone()
                            && negate_lin(&mut la).is_ok()
                        {
                            return SymVal {
                                lin: Some(la),
                                facts,
                                ints,
                                ..SymVal::default()
                            };
                        }
                    }
                    "!" | "¬" | "not" => {
                        let mut op = self.opaque("not", t.ty.as_deref());
                        op.facts.splice(0..0, facts);
                        op.ints.splice(0..0, ints);
                        op.cond = av.cond.as_ref().map(negate_formula);
                        return op;
                    }
                    _ => {}
                }
            }
            let mut op = self.opaque("p", t.ty.as_deref());
            op.facts.splice(0..0, facts);
            op.ints.splice(0..0, ints);
            return op;
        }
        let a = self.eval(ctx, &t.args[0]);
        if a.never {
            return a;
        }
        let b = self.eval(ctx, &t.args[1]);
        if b.never {
            return b;
        }
        let mut facts = a.facts;
        facts.extend(b.facts);
        let mut ints = a.ints;
        ints.extend(b.ints);
        let at = ctx.with_formulas(&facts).with_ints(&ints);
        let (Some(la), Some(lb)) = (a.lin, b.lin) else {
            if t.name == "-" && t.ty.as_deref().is_some_and(is_nat_type) {
                self.emit(
                    &at,
                    "nat-sub",
                    None,
                    t.span,
                    Some(KernelError::type_err(
                        t.span,
                        "Nat subtraction operand is not representable in linear arithmetic",
                    )),
                );
            }
            if matches!(t.name.as_str(), DIV_UNCHECKED | MOD_UNCHECKED) {
                self.emit(
                    &at,
                    "precondition",
                    None,
                    t.span,
                    Some(KernelError::type_err(
                        t.span,
                        format!("{} operand is not representable in linear arithmetic", t.name),
                    )),
                );
            }
            let mut op = self.opaque("p", t.ty.as_deref());
            op.facts.splice(0..0, facts);
            op.ints.splice(0..0, ints);
            return op;
        };
        // Float primitives
        match t.name.as_str() {
            "fadd" | "fsub" | "fmul" | "fdiv" => {
                let head = match t.name.as_str() {
                    "fadd" => "$fadd",
                    "fsub" => "$fsub",
                    "fmul" => "$fmul",
                    _ => "$fdiv",
                };
                return SymVal {
                    lin: Some(float_app(head, &[la, lb])),
                    facts,
                    ints,
                    ..SymVal::default()
                };
            }
            "feq" | "fne" | "flt" | "fle" | "fgt" | "fge" => {
                let op = match t.name.as_str() {
                    "feq" => CompOp::Eq,
                    "fne" => CompOp::Ne,
                    "flt" => CompOp::Lt,
                    "fle" => CompOp::Le,
                    "fgt" => CompOp::Gt,
                    _ => CompOp::Ge,
                };
                return SymVal {
                    lin: Some(lin_atom(&self.fresh_atom("fcmp"))),
                    facts,
                    ints,
                    cond: Some(float_compare(&la, op, &lb)),
                    never: false,
                };
            }
            _ => {}
        }
        match t.name.as_str() {
            "+" => {
                let mut res = la;
                if add_lin_checked(&mut res, &lb, 1).is_ok() {
                    SymVal {
                        lin: Some(res),
                        facts,
                        ints,
                        ..SymVal::default()
                    }
                } else {
                    let mut op = self.opaque("add", t.ty.as_deref());
                    op.facts.splice(0..0, facts);
                    op.ints.splice(0..0, ints);
                    op
                }
            }
            "-" => {
                let mut res = la;
                if add_lin_checked(&mut res, &lb, -1).is_ok() {
                    if t.ty.as_deref().is_some_and(is_nat_type) {
                        self.emit(
                            &at,
                            "nat-sub",
                            Some(&atom_f(res.clone(), CompOp::Ge, lin_const(0))),
                            t.span,
                            None,
                        );
                    }
                    SymVal {
                        lin: Some(res),
                        facts,
                        ints,
                        ..SymVal::default()
                    }
                } else {
                    if t.ty.as_deref().is_some_and(is_nat_type) {
                        self.emit(
                            &at,
                            "nat-sub",
                            None,
                            t.span,
                            Some(KernelError::type_err(
                                t.span,
                                "Nat subtraction overflows linear arithmetic",
                            )),
                        );
                    }
                    let mut op = self.opaque("sub", t.ty.as_deref());
                    op.facts.splice(0..0, facts);
                    op.ints.splice(0..0, ints);
                    op
                }
            }
            "*" => match mul_lin(&la, &lb) {
                Ok(l) => SymVal {
                    lin: Some(l),
                    facts,
                    ints,
                    ..SymVal::default()
                },
                Err(_) => {
                    let mut op = self.opaque("mul", t.ty.as_deref());
                    op.facts.splice(0..0, facts);
                    op.ints.splice(0..0, ints);
                    op
                }
            },
            PRIM_ADD_WRAP | PRIM_SUB_WRAP => {
                let sign = if t.name == PRIM_SUB_WRAP { -1 } else { 1 };
                let mut exact = la.clone();
                if add_lin_checked(&mut exact, &lb, sign).is_err() {
                    let mut op = self.opaque("wrap", Some(&con("Int")));
                    op.facts.splice(0..0, facts);
                    op.ints.splice(0..0, ints);
                    return op;
                }
                let head = if t.name == PRIM_ADD_WRAP {
                    "$wrapadd"
                } else {
                    "$wrapsub"
                };
                let w = app_key(head, &[la, lb]);
                ints.push(w.clone());
                let mut cases = Vec::with_capacity(3);
                for k in [0i64, -2, 2] {
                    let mut e = exact.clone();
                    if k != 0 && add_lin_checked(&mut e, &lin_atom(WRAP_MODULUS), k).is_err() {
                        continue;
                    }
                    cases.push(atom_f(lin_atom(&w), CompOp::Eq, e));
                }
                facts.push(wrap_modulus_fact());
                facts.push(disj(cases));
                for rf in range_facts(std::slice::from_ref(&w)) {
                    if let Ok(f) = parse_formula(&rf) {
                        facts.push(f);
                    }
                }
                SymVal {
                    lin: Some(lin_atom(&w)),
                    facts,
                    ints,
                    ..SymVal::default()
                }
            }
            PRIM_MUL_WRAP => {
                let w = app_key("$wrapmul", &[la.clone(), lb.clone()]);
                ints.push(w.clone());
                if let Ok(p) = mul_lin(&la, &lb) {
                    let mut lo = p.clone();
                    let mut hi = p.clone();
                    if add_lin_checked(&mut lo, &lin_atom(WRAP_MODULUS), 1).is_ok()
                        && add_lin_checked(&mut hi, &lin_atom(WRAP_MODULUS), -1).is_ok()
                    {
                        facts.push(wrap_modulus_fact());
                        facts.push(disj(vec![
                            atom_f(lo, CompOp::Lt, lin_const(0)),
                            atom_f(hi, CompOp::Ge, lin_const(0)),
                            atom_f(lin_atom(&w), CompOp::Eq, p),
                        ]));
                    }
                }
                SymVal {
                    lin: Some(lin_atom(&w)),
                    facts,
                    ints,
                    ..SymVal::default()
                }
            }
            "/" | "%" | DIV_UNCHECKED | MOD_UNCHECKED => {
                let div = matches!(t.name.as_str(), "/" | DIV_UNCHECKED);
                if matches!(t.name.as_str(), DIV_UNCHECKED | MOD_UNCHECKED) {
                    self.emit(
                        &at,
                        "precondition",
                        Some(&atom_f(lb.clone(), CompOp::Ne, lin_const(0))),
                        t.span,
                        None,
                    );
                    let no_overflow = Formula {
                        kind: LogicOp::Not,
                        args: vec![conj(vec![
                            atom_f(la.clone(), CompOp::Eq, lin_const(i64::MIN)),
                            atom_f(lb.clone(), CompOp::Eq, lin_const(-1)),
                        ])],
                        span: t.span,
                        ..Formula::default()
                    };
                    self.emit(&at, "precondition", Some(&no_overflow), t.span, None);
                }
                let q = app_key("$div", &[la.clone(), lb.clone()]);
                ints.push(q.clone());
                let Ok(v) = div_value(&la, &lb, !div) else {
                    let mut op = self.opaque("div", t.ty.as_deref());
                    op.facts.splice(0..0, facts);
                    op.ints.splice(0..0, ints);
                    return op;
                };
                if let Ok(df) = div_facts(&la, &lb, &lin_atom(&q)) {
                    facts.extend(df);
                }
                if !div
                    && let Some(r_key) = single_atom(&v)
                    && r_key.starts_with("$mod(")
                {
                    ints.push(r_key.to_string());
                    if let Ok(rf) = rem_facts(&la, &lb, &v) {
                        facts.extend(rf);
                    }
                }
                SymVal {
                    lin: Some(v),
                    facts,
                    ints,
                    ..SymVal::default()
                }
            }
            "=" | "==" | "≡" | "≠" | "!=" | "<" | "≤" | "<=" | ">" | "≥" | ">=" => {
                let comp = match t.name.as_str() {
                    "=" | "==" | "≡" => CompOp::Eq,
                    "≠" | "!=" => CompOp::Ne,
                    "<" => CompOp::Lt,
                    "≤" | "<=" => CompOp::Le,
                    ">" => CompOp::Gt,
                    _ => CompOp::Ge,
                };
                SymVal {
                    lin: Some(lin_atom(&self.fresh_atom("cmp"))),
                    facts,
                    ints,
                    cond: Some(atom_f(la, comp, lb)),
                    never: false,
                }
            }
            _ => {
                let mut op = self.opaque("p", t.ty.as_deref());
                op.facts.splice(0..0, facts);
                op.ints.splice(0..0, ints);
                op
            }
        }
    }

    fn eval_app(&mut self, ctx: &LCtx<'a>, t: &Term) -> SymVal {
        if t.args.is_empty() {
            return self.opaque("app", t.ty.as_deref());
        }
        let mut arg_vals = Vec::with_capacity(t.args.len() - 1);
        let mut facts = Vec::new();
        let mut ints = Vec::new();
        for a in &t.args[1..] {
            let av = self.eval(ctx, a);
            if av.never {
                return av;
            }
            facts.extend(av.facts.clone());
            ints.extend(av.ints.clone());
            arg_vals.push(av);
        }
        let at = ctx.with_formulas(&facts).with_ints(&ints);
        if t.args[0].kind != TermKind::Var {
            return SymVal {
                lin: Some(lin_atom(&self.fresh_atom("app"))),
                facts,
                ints,
                ..SymVal::default()
            };
        }
        let callee_name = &t.args[0].name;
        // MMIO range & alignment VCs (both unstripped `arity + 2` and post-mono `arity + 1` forms)
        if let Some(mmio) = mmio_builtin(callee_name)
            && !mmio.barrier
        {
            let indices = if t.args.len() == mmio.arity() + 2 {
                Some((2usize, 2usize))
            } else if t.args.len() == mmio.arity() + 1 {
                Some((1usize, 1usize))
            } else {
                None
            };
            if let Some((cap_idx, addr_val_idx)) = indices {
                let cap_term = &t.args[cap_idx];
                if let Some(ref addr) = arg_vals[addr_val_idx].lin {
                    self.emit_mmio_vcs(&at, callee_name, mmio, cap_term, addr, t.span);
                } else {
                    self.emit(
                        &at,
                        "precondition",
                        None,
                        t.span,
                        Some(KernelError::type_err(
                            t.span,
                            format!("{callee_name} address is not representable in linear arithmetic"),
                        )),
                    );
                }
            } else {
                self.emit(
                    &at,
                    "precondition",
                    None,
                    t.span,
                    Some(KernelError::type_err(
                        t.span,
                        format!(
                            "{callee_name} called with {} arguments (expected {} or {})",
                            t.args.len() - 1,
                            mmio.arity(),
                            mmio.arity() + 1
                        ),
                    )),
                );
            }
        }
        // Unchecked array access bounds VCs
        if let Some((aname, rt_args)) = array_call(t)
            && matches!(
                aname,
                ARRAY_GET_UNCHECKED
                    | ARRAY_SET_UNCHECKED
                    | ARRAY_SET_IN_PLACE_UNCHECKED
                    | ARRAY_GET_LAST_UNCHECKED
            )
        {
            if rt_args.len() < 2 {
                self.emit(
                    &at,
                    "bounds",
                    None,
                    t.span,
                    Some(KernelError::type_err(
                        t.span,
                        format!("{aname} missing array or index operand"),
                    )),
                );
            } else {
                let offset = t.args.len() - 1 - rt_args.len();
                if let (Some(arr_l), Some(idx_l)) =
                    (&arg_vals[offset].lin, &arg_vals[offset + 1].lin)
                {
                    let len_a = app_atom("len", std::slice::from_ref(arr_l));
                    let bounds = conj(vec![
                        atom_f(idx_l.clone(), CompOp::Ge, lin_const(0)),
                        atom_f(idx_l.clone(), CompOp::Lt, len_a),
                    ]);
                    self.emit(&at, "bounds", Some(&bounds), t.span, None);
                } else {
                    self.emit(
                        &at,
                        "bounds",
                        None,
                        t.span,
                        Some(KernelError::type_err(
                            t.span,
                            format!("{aname} bounds operand is not representable in linear arithmetic"),
                        )),
                    );
                }
            }
        }
        // Check callee parameter refinements and requires contracts
        if let Some(d) = self.env.functions.get(callee_name) {
            let mut sub = det_map();
            for (p, av) in d.params.iter().zip(&arg_vals) {
                let preds = p
                    .ty
                    .as_deref()
                    .map(preds_of)
                    .unwrap_or_default();
                if let Some(ref l) = av.lin {
                    sub.insert(p.name.clone(), l.clone());
                    if !preds.is_empty() {
                        match inst_preds(&preds, l, &sub) {
                            Ok(fs) => {
                                for f in &fs {
                                    self.emit(&at, "precondition", Some(f), t.span, None);
                                }
                            }
                            Err(e) => self.emit(&at, "precondition", None, t.span, Some(e)),
                        }
                    }
                } else {
                    let fresh_l = lin_atom(&self.fresh_atom(&p.name));
                    sub.insert(p.name.clone(), fresh_l);
                    if !preds.is_empty() {
                        self.emit(
                            &at,
                            "precondition",
                            None,
                            t.span,
                            Some(KernelError::type_err(
                                t.span,
                                format!(
                                    "argument for refined parameter {} of {callee_name} is not linear",
                                    p.name
                                ),
                            )),
                        );
                    }
                }
            }
            for c in &d.contracts {
                if c.kind == "requires"
                    && let Some(ref f) = c.formula
                {
                    match subst_formula(f, &sub) {
                        Ok(sf) => self.emit(&at, "requires", Some(&sf), t.span, None),
                        Err(e) => self.emit(&at, "requires", None, t.span, Some(e)),
                    }
                }
            }
            let rt_lins: Vec<LinExpr> = d
                .params
                .iter()
                .zip(&arg_vals)
                .filter(|(p, _)| p.mult != Mult::Erased)
                .filter_map(|(_, av)| av.lin.clone())
                .collect();
            let res_lin = if d.effect.is_empty() || d.effect.labels == ["alloc"] {
                if rt_lins.is_empty() {
                    lin_atom(callee_name)
                } else {
                    app_atom(callee_name, &rt_lins)
                }
            } else {
                lin_atom(&self.fresh_atom(callee_name))
            };
            if let Some(res_ty) = d.result.as_deref()
                && let Ok(fs) = inst_preds(&preds_of(res_ty), &res_lin, &sub)
            {
                facts.extend(fs);
            }
            for c in &d.contracts {
                if c.kind == "ensures"
                    && let Some(ref f) = c.formula
                {
                    let mut esub = sub.clone();
                    esub.insert("result".to_string(), res_lin.clone());
                    if let Ok(ef) = subst_formula(f, &esub) {
                        facts.push(ef);
                    }
                }
            }
            return SymVal {
                lin: Some(res_lin),
                facts,
                ints,
                ..SymVal::default()
            };
        }
        // Builtin postcondition facts (array_len, array_new, array_set, array_resize,
        // string_len, string_byte, popcount/clz/ctz, char_code, generation_check, mmio_read*)
        if let Some(mut bval) = self.eval_builtin_call(callee_name, t, &arg_vals) {
            bval.facts.extend(facts);
            bval.ints.extend(ints);
            return bval;
        }
        // Fallback deterministic application atom
        let lhead = logical_builtin(callee_name);
        let rt_lins: Vec<LinExpr> = if let Some((_, rt)) = array_call(t) {
            let offset = t.args.len() - 1 - rt.len();
            arg_vals[offset..]
                .iter()
                .filter_map(|av| av.lin.clone())
                .collect()
        } else {
            arg_vals.iter().filter_map(|av| av.lin.clone()).collect()
        };
        let lin = if rt_lins.is_empty() {
            lin_atom(lhead)
        } else {
            app_atom(lhead, &rt_lins)
        };
        SymVal {
            lin: Some(lin),
            facts,
            ints,
            ..SymVal::default()
        }
    }

    fn eval_builtin_call(
        &mut self,
        name: &str,
        t: &Term,
        arg_vals: &[SymVal],
    ) -> Option<SymVal> {
        if builtin_type(name).is_none() || self.env.functions.contains_key(name) {
            return None;
        }
        // Strip leading erased type argument when unstripped (array_*, generation_check, mmio_*).
        let rt_slice = if let Some((_, rt)) = array_call(t) {
            let offset = t.args.len() - 1 - rt.len();
            &arg_vals[offset..]
        } else if (name == "generation_check" || mmio_builtin(name).is_some())
            && !builtin_stripped(name, arg_vals.len())
            && !arg_vals.is_empty()
        {
            &arg_vals[1..]
        } else {
            arg_vals
        };
        let lins: Vec<Option<LinExpr>> = rt_slice.iter().map(|a| a.lin.clone()).collect();
        let all_lins: Option<Vec<LinExpr>> = lins.iter().cloned().collect();
        match name {
            "array_len" | "string_len" | "matrix_rows" | "matrix_cols" => {
                let head = match name {
                    "array_len" => "len",
                    "string_len" => "string_len",
                    "matrix_rows" => "rows",
                    _ => "cols",
                };
                let ls = all_lins?;
                let key = app_key(head, &ls);
                Some(SymVal {
                    lin: Some(lin_atom(&key)),
                    ints: vec![key.clone()],
                    facts: vec![atom_f(lin_atom(&key), CompOp::Ge, lin_const(0))],
                    ..SymVal::default()
                })
            }
            "array_new" => {
                let r = lin_atom(&self.fresh_atom("a"));
                let mut facts = Vec::new();
                if let Some(Some(n)) = lins.first() {
                    facts.push(atom_f(n.clone(), CompOp::Ge, lin_const(0)));
                    facts.push(atom_f(
                        app_atom("len", std::slice::from_ref(&r)),
                        CompOp::Eq,
                        n.clone(),
                    ));
                }
                Some(SymVal {
                    lin: Some(r),
                    facts,
                    ..SymVal::default()
                })
            }
            "array_resize" => {
                let r = lin_atom(&self.fresh_atom("a"));
                let mut facts = Vec::new();
                if let Some(Some(n)) = lins.get(1) {
                    facts.push(atom_f(n.clone(), CompOp::Ge, lin_const(0)));
                    facts.push(atom_f(
                        app_atom("len", std::slice::from_ref(&r)),
                        CompOp::Eq,
                        n.clone(),
                    ));
                }
                Some(SymVal {
                    lin: Some(r),
                    facts,
                    ..SymVal::default()
                })
            }
            "array_set" | ARRAY_SET_UNCHECKED | ARRAY_SET_IN_PLACE
            | ARRAY_SET_IN_PLACE_UNCHECKED => {
                let r = lin_atom(&self.fresh_atom("a"));
                let mut facts = Vec::new();
                if let Some(Some(a)) = lins.first() {
                    facts.push(atom_f(
                        app_atom("len", std::slice::from_ref(&r)),
                        CompOp::Eq,
                        app_atom("len", std::slice::from_ref(a)),
                    ));
                }
                Some(SymVal {
                    lin: Some(r),
                    facts,
                    ..SymVal::default()
                })
            }
            "array_get" | ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED
            | "string_byte" | "popcount" | "clz" | "ctz" | "mulhi" | "umulhi" | "matrix_get"
            | "char_code" => {
                let ls = all_lins?;
                let key = app_key(logical_builtin(name), &ls);
                let mut facts = Vec::new();
                match name {
                    "popcount" | "clz" | "ctz" => {
                        facts.push(atom_f(lin_atom(&key), CompOp::Ge, lin_const(0)));
                        facts.push(atom_f(lin_atom(&key), CompOp::Le, lin_const(64)));
                    }
                    "string_byte" => {
                        facts.push(atom_f(lin_atom(&key), CompOp::Ge, lin_const(0)));
                        facts.push(atom_f(lin_atom(&key), CompOp::Le, lin_const(255)));
                    }
                    "char_code" => {
                        facts.push(atom_f(lin_atom(&key), CompOp::Ge, lin_const(0)));
                        facts.push(atom_f(lin_atom(&key), CompOp::Le, lin_const(0x10_FFFF)));
                    }
                    _ => {}
                }
                Some(SymVal {
                    lin: Some(lin_atom(&key)),
                    ints: vec![key],
                    facts,
                    ..SymVal::default()
                })
            }
            "generation_check" if rt_slice.len() >= 3 => {
                let mut s = rt_slice[2].clone();
                if let (Some(g), Some(e)) = (&lins[0], &lins[1]) {
                    s.facts.push(atom_f(g.clone(), CompOp::Eq, e.clone()));
                }
                Some(s)
            }
            "mmio_read8" | "mmio_read16" | "mmio_read32" => {
                let key = self.fresh_atom("mmio");
                let a = mmio_builtin(name)?;
                Some(SymVal {
                    lin: Some(lin_atom(&key)),
                    ints: vec![key.clone()],
                    facts: vec![
                        atom_f(lin_atom(&key), CompOp::Ge, lin_const(0)),
                        atom_f(
                            lin_atom(&key),
                            CompOp::Lt,
                            lin_const(1i64 << (8 * a.width)),
                        ),
                    ],
                    ..SymVal::default()
                })
            }
            "mmio_read64" => {
                let key = self.fresh_atom("mmio");
                Some(SymVal {
                    lin: Some(lin_atom(&key)),
                    ints: vec![key],
                    ..SymVal::default()
                })
            }
            _ => None,
        }
    }

    fn emit_mmio_vcs(
        &mut self,
        at: &LCtx<'a>,
        name: &str,
        a: crate::ast::MmioAccess,
        cap_term: &Term,
        addr: &LinExpr,
        span: Span,
    ) {
        let cap_ty = if cap_term.kind == TermKind::Var {
            at.ctx.lookup(&cap_term.name).and_then(|b| b.ty.clone())
        } else {
            cap_term.ty.as_deref().cloned()
        }
        .or_else(|| crate::typecheck::infer(&at.ctx, cap_term).ok());
        let Some(ty) = cap_ty else {
            self.emit(
                at,
                "precondition",
                None,
                span,
                Some(KernelError::type_err(
                    span,
                    format!("{name} capability argument has unknown type"),
                )),
            );
            return;
        };
        let u = type_base(unwrap_computation(&ty));
        if u.kind != TermKind::Cap || u.name != MMIO_RESOURCE || u.args.len() != 2 {
            self.emit(
                at,
                "precondition",
                None,
                span,
                Some(KernelError::type_err(
                    span,
                    format!("{name} needs a cap<MMIO(base, len)>"),
                )),
            );
            return;
        }
        let base = self.eval(at, &u.args[0]);
        let size = self.eval(at, &u.args[1]);
        let inner = at
            .with_formulas(&base.facts)
            .with_formulas(&size.facts)
            .with_ints(&base.ints)
            .with_ints(&size.ints);
        let (Some(bl), Some(sl)) = (base.lin, size.lin) else {
            self.emit(
                &inner,
                "precondition",
                None,
                span,
                Some(KernelError::type_err(
                    span,
                    format!("the MMIO capability range of {name} is not linear"),
                )),
            );
            return;
        };
        let (Some(end), Some(limit)) = (
            lin_plus(addr, &lin_const(a.width as i64), 1),
            lin_plus(&bl, &sl, 1),
        ) else {
            self.emit(
                &inner,
                "precondition",
                None,
                span,
                Some(KernelError::type_err(
                    span,
                    format!("the range of MMIO access {name} overflows"),
                )),
            );
            return;
        };
        self.emit(
            &inner,
            "precondition",
            Some(&conj(vec![
                atom_f(addr.clone(), CompOp::Ge, bl),
                atom_f(end, CompOp::Le, limit),
            ])),
            span,
            None,
        );
        if a.width > 1 {
            let w = lin_const(a.width as i64);
            match div_value(addr, &w, true) {
                Ok(r) => {
                    let mut align_ctx = inner;
                    if let Some(rn) = single_atom(&r) {
                        align_ctx = align_ctx.with_ints(&[rn.to_string()]);
                    }
                    if let Ok(rf) = rem_facts(addr, &w, &r) {
                        align_ctx = align_ctx.with_formulas(&rf);
                    }
                    self.emit(
                        &align_ctx,
                        "precondition",
                        Some(&atom_f(r, CompOp::Eq, lin_const(0))),
                        span,
                        None,
                    );
                }
                Err(e) => {
                    self.emit(
                        &inner,
                        "precondition",
                        None,
                        span,
                        Some(KernelError::type_err(
                            span,
                            format!("the alignment of MMIO access {name}: {e}"),
                        )),
                    );
                }
            }
        }
    }
}

/// Checks whether a proved obligation covers `goal` using only hypotheses in `hyps ∪ range_facts(ints)`.
pub fn covered(
    proved: &DetHashMap<String, Vec<Obligation>>,
    goal: &str,
    hyps: &[String],
    ints: &[String],
) -> bool {
    let Some(obligations) = proved.get(goal) else {
        return false;
    };
    let rf = range_facts(ints);
    let mut allowed = det_set();
    for h in hyps {
        allowed.insert(h.as_str());
    }
    for h in &rf {
        allowed.insert(h.as_str());
    }
    obligations
        .iter()
        .any(|o| o.assumptions.iter().all(|a| allowed.contains(a.as_str())))
}

/// Requires every derived VC to be covered by a replayed certificate in `proved`.
pub fn check_vcs(
    vcs: &[Vc],
    proved: &DetHashMap<String, Vec<Obligation>>,
) -> Result<(), KernelError> {
    for vc in vcs {
        if let Some(ref e) = vc.err {
            return Err(KernelError::msg(format!(
                "obligation {} cannot be stated: {e}",
                vc.kind
            )));
        }
        if !covered(proved, &vc.goal, &vc.hyps, &vc.ints) {
            return Err(KernelError::msg(format!(
                "obligation {} ({}) has no certificate proved under its hypotheses",
                vc.kind, vc.goal
            )));
        }
    }
    Ok(())
}

/// Helper to unwrap a Pi binder list when checking VC preconditions on higher-order terms.
#[allow(dead_code)]
fn _pi_ref(t: &Term) -> Option<(&crate::ast::Binding, Term)> {
    pi_head(t).map(|_| unreachable!())
}
