//! Path-sensitive affine resource contract checker (`allocation ≤ g`, `stack ≤ g`,
//! `no_alloc`, `no_syscall`, `no_race`) ported from Go `HEAD:internal/core/resources.go`.
//!
//! Measures arena byte allocations and call-stack frame depth across call-graph SCCs
//! using `UniqueTable`:
//! - Unique in-place `array_set` costs 0 bytes; shared `array_set` copies `8 * len(a) + 8`
//!   (or unbounded when the length is unknown).
//! - Boxed constructors, pairs (`Prod`), and injections (`Inl`/`Inr`) cost their arena layout
//!   bytes; enums, single-field structs, and `@[repr(...)]` hints cost 0 bytes.
//! - Regions returning non-memory-free values pay evacuation cost `3*b + 16` bytes (and
//!   unbounded stack depth).
//! - Closures, indirect calls, partial applications, and unknown effect operations are unbounded.
//! - Recursive calls within an SCC apply the callee's declared bound as an induction hypothesis
//!   with call-site argument substitution.

use hi_base::{DetHashMap, DetHashSet, GradeOp, Mult, Span, det_map, det_set};

use crate::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, CompOp, Contract, DIV_UNCHECKED, Decl,
    Grade, KernelError, LinExpr, PRIM_ADD_WRAP, PRIM_SUB_WRAP, PatternKind, Term, TermKind,
    array_call, builtin_type, format_int, is_int_type, is_nat_type, pattern_names,
};
use crate::data_term::{project_instance, recursion_group, repr_of};
use crate::effects::{GradeBound, ceil_lin, effect_of, row_mentions, to_bound_with};
use crate::formula::{
    WRAP_MODULUS, add_lin_checked, atom_f, atom_vars, canon_text, disj, div_facts, formula_atoms,
    is_const_lin, is_zero_lin, lin_atom, lin_const, log2_facts, mul_lin, parse_formula, parse_num,
    range_facts, subst_formula, subst_lin, wrap_modulus_fact,
};
use crate::proofcheck::decl_context;
use crate::qtt::{UniqueTable, is_unique_term_with, memory_free};
use crate::{Ctx, KEnv, Oracle};

const ARENA_WORD: i64 = 8;
const MAX_USE_PATHS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Resource {
    Alloc,
    Stack,
}

impl Resource {
    const fn name(self) -> &'static str {
        match self {
            Self::Alloc => "allocation",
            Self::Stack => "stack",
        }
    }

    const fn unit(self) -> &'static str {
        match self {
            Self::Alloc => "bytes",
            Self::Stack => "frames",
        }
    }

    const fn verb(self) -> &'static str {
        match self {
            Self::Alloc => "allocate",
            Self::Stack => "occupy",
        }
    }
}

/// Arena byte model of a module's constructors plus whether a user `Io` shadows native `Io`.
#[derive(Debug, Clone, Default)]
pub struct ByteModel {
    pub boxed: DetHashMap<String, i64>,
    pub user_io: bool,
}

impl ByteModel {
    pub fn build(decls: &[Decl], oracle: &Oracle<'_>) -> Result<Self, KernelError> {
        let mut boxed = det_map();
        let mut user_io = false;
        for d in decls {
            if d.kind == "effect" && d.name == "Io" && !d.has_attr("native") {
                user_io = true;
            }
            if d.kind != "data" || d.ctors.is_empty() {
                continue;
            }
            let hint = repr_of(d, oracle)
                .map_err(|e| KernelError::type_err(d.span, format!("{}: {e}", d.name)))?;
            let mut arities = Vec::with_capacity(d.ctors.len());
            let mut all_nullary = true;
            for c in &d.ctors {
                let n = c.ty.as_deref().map_or(0, runtime_fields);
                arities.push((c.name.clone(), n));
                all_nullary &= n == 0;
            }
            for (cname, n) in arities {
                let words = if hint.is_some() || all_nullary || (d.ctors.len() == 1 && n == 1) {
                    0
                } else if d.ctors.len() > 1 {
                    n + 1
                } else {
                    n
                };
                boxed.insert(cname, words * ARENA_WORD);
            }
        }
        Ok(Self { boxed, user_io })
    }
}

fn runtime_fields(mut t: &Term) -> i64 {
    let mut n = 0i64;
    while t.kind == TermKind::Pi && !t.binds.is_empty() && !t.args.is_empty() {
        for b in &t.binds {
            if b.mult != Mult::Erased {
                n += 1;
            }
        }
        t = &t.args[0];
    }
    n
}

fn built_bytes(t: &Term) -> Option<i64> {
    match t.kind {
        TermKind::Prod => Some((t.args.len() as i64) * ARENA_WORD),
        TermKind::Inl | TermKind::Inr => Some(2 * ARENA_WORD),
        _ => None,
    }
}

const NON_ALLOCATING_BUILTINS: &[&str] = &[
    "array_len",
    "array_get",
    ARRAY_GET_UNCHECKED,
    ARRAY_GET_LAST,
    ARRAY_GET_LAST_UNCHECKED,
    ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED,
    "matrix_rows",
    "matrix_cols",
    "matrix_get",
    "string_len",
    "string_byte",
    "string_eq",
    "print_int",
    "print_string",
    "atomic_get",
    "atomic_set",
    "atomic_add",
    "atomic_cas",
    "join",
    "channel_peer",
    "float_of_int",
    "int_of_float",
    "float_sqrt",
    "float_bits",
    "float_from_bits",
    "popcount",
    "clz",
    "ctz",
    "mulhi",
    "umulhi",
    "sbi_call",
    "sbi_value",
    "char_code",
    "char_of_code",
    "array_prefetch",
    "generation_check",
    "numa_bind",
    "mmio_read8",
    "mmio_read16",
    "mmio_read32",
    "mmio_read64",
    "mmio_write8",
    "mmio_write16",
    "mmio_write32",
    "mmio_write64",
    "mmio_barrier",
];

fn is_non_allocating_op(name: &str) -> bool {
    matches!(name, "Io.write" | "Io.writeInt" | "Io.poll")
}

/// Checks effect exclusions (`no_alloc`, `no_syscall`, `no_race`) and affine
/// resource bounds (`allocation ≤ g`, `stack ≤ g`, `no_alloc` ⇒ `allocation ≤ 0`).
pub fn check_contracts(
    ctx: &Ctx<'_>,
    d: &Decl,
    model: &ByteModel,
    unique: &UniqueTable,
) -> Result<(), KernelError> {
    if d.contracts.is_empty() {
        return Ok(());
    }
    let body_row = if let Some(b) = d.body.as_deref() {
        Some(effect_of(ctx, b)?)
    } else {
        None
    };

    // 1. Effect exclusion contracts.
    for c in &d.contracts {
        let bases: &[&str] = match c.kind.as_str() {
            "no_alloc" => &["alloc"],
            "no_syscall" => &["io", "net", "sbi"],
            "no_race" => &["shared", "atom"],
            _ => continue,
        };
        if let Some(l) = row_mentions(&d.effect, bases)
            .or_else(|| body_row.as_ref().and_then(|r| row_mentions(r, bases)))
        {
            return Err(KernelError::type_err(
                c.span,
                format!("{}: {} performs {l}", c.kind, d.name),
            ));
        }
    }

    // 2. Quantitative resource bounds (`allocation`, `stack`, `no_alloc`).
    let mut consts: Option<DetHashMap<String, LinExpr>> = None;
    for c in &d.contracts {
        let (res, grade) = match c.kind.as_str() {
            "allocation" => (Resource::Alloc, c.grade.clone()),
            "stack" => (Resource::Stack, c.grade.clone()),
            "no_alloc" => (Resource::Alloc, Some(Grade::zero())),
            _ => continue,
        };
        let Some(grade) = grade else {
            return Err(KernelError::type_err(
                c.span,
                format!("{} has no bound", c.kind),
            ));
        };
        if d.body.is_none() {
            return Err(KernelError::type_err(
                c.span,
                format!("{} needs a body to measure", c.kind),
            ));
        }
        let bound = contract_bound(d, &grade).map_err(|e| {
            KernelError::type_err(c.span, format!("{} bound of {}: {e}", c.kind, d.name))
        })?;
        if matches!(bound, GradeBound::Inf) {
            continue;
        }
        let const_map = consts.get_or_insert_with(|| module_constants(ctx.env));
        let mut rc = ResourceCheck {
            env: ctx.env,
            res,
            model,
            consts: const_map,
            unique,
            group: det_set(),
            memo: det_map(),
            active: det_set(),
            hit: det_set(),
            fresh: 0,
        };
        rc.prove(d, c, &grade, &bound)?;
    }
    Ok(())
}

/// Returns the constant arena byte bound declared by `d` (`no_alloc` → 0, or constant `allocation ≤ c`).
pub fn allocation_bound(d: &Decl) -> Option<u64> {
    for c in &d.contracts {
        if c.kind == "no_alloc" {
            return Some(0);
        }
        if c.kind == "allocation"
            && let Some(ref g) = c.grade
            && let Ok(GradeBound::Lin(l)) = contract_bound(d, g)
            && is_const_lin(&l)
        {
            return Some(l.const_val.max(0) as u64);
        }
    }
    None
}

fn contract_bound(d: &Decl, g: &Grade) -> Result<GradeBound, KernelError> {
    let mut params = det_set();
    for b in &d.params {
        if b.ty
            .as_deref()
            .is_some_and(|ty| is_int_type(ty) || is_nat_type(ty))
        {
            params.insert(b.name.as_str());
        }
    }
    to_bound_with(g, &|gr| {
        let l = if gr.op == GradeOp::Var {
            let name = if gr.name.is_empty() {
                &gr.text
            } else {
                &gr.name
            };
            lin_atom(name)
        } else {
            ceil_lin(&gr.text)?
        };
        let mut vars = det_set();
        for atom in l.coeff.keys() {
            atom_vars(atom, &mut vars);
        }
        for x in vars {
            if !params.contains(x.as_str()) {
                return Err(KernelError::msg(format!(
                    "grade variable {x} is not an Int or Nat parameter of {}",
                    d.name
                )));
            }
        }
        Ok(l)
    })
}

fn module_constants(env: &KEnv<'_>) -> DetHashMap<String, LinExpr> {
    let mut out = det_map();
    for (name, d) in &env.functions {
        if !d.params.is_empty() {
            continue;
        }
        if let Some(body) = d.body.as_deref()
            && let Some(l) = term_to_lin(body)
            && is_const_lin(&l)
        {
            out.insert(name.clone(), l);
        }
    }
    out
}

fn may_be_negative(l: &LinExpr) -> bool {
    l.const_val < 0 || l.coeff.values().any(|&c| c < 0)
}

#[derive(Debug, Clone)]
struct UsePath {
    amount: LinExpr,
    conds: Vec<String>,
    site: Span,
}

#[derive(Debug, Clone)]
struct ResUse {
    paths: Vec<UsePath>,
    why: String,
    at: Span,
}

impl ResUse {
    fn zero() -> Self {
        Self {
            paths: vec![UsePath {
                amount: LinExpr::default(),
                conds: Vec::new(),
                site: Span::default(),
            }],
            why: String::new(),
            at: Span::default(),
        }
    }

    fn amount(l: LinExpr, at: Span) -> Self {
        Self {
            paths: vec![UsePath {
                amount: l,
                conds: Vec::new(),
                site: at,
            }],
            why: String::new(),
            at: Span::default(),
        }
    }

    fn unbounded(at: Span, why: impl Into<String>) -> Self {
        Self {
            paths: Vec::new(),
            why: why.into(),
            at,
        }
    }

    fn bounded(&self) -> bool {
        self.why.is_empty()
    }

    fn is_zero(&self) -> bool {
        self.bounded() && self.paths.iter().all(|p| is_zero_lin(&p.amount))
    }
}

fn join_use(a: ResUse, b: ResUse) -> ResUse {
    if !a.bounded() {
        return a;
    }
    if !b.bounded() {
        return b;
    }
    if a.is_zero() {
        return b;
    }
    if b.is_zero() {
        return a;
    }
    let mut combined = a.paths;
    combined.extend(b.paths);
    compact_use(combined)
}

fn under_use(mut u: ResUse, cond: &str) -> ResUse {
    if !u.bounded() || cond.is_empty() {
        return u;
    }
    for p in &mut u.paths {
        p.conds.push(cond.to_string());
    }
    u
}

fn compact_use(paths: Vec<UsePath>) -> ResUse {
    let mut seen = det_set();
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let key = format!("{}|{}", p.amount, p.conds.join("∧"));
        if seen.insert(key) {
            out.push(p);
        }
    }
    if out.len() <= MAX_USE_PATHS {
        return ResUse {
            paths: out,
            why: String::new(),
            at: Span::default(),
        };
    }
    let mut merged = Vec::new();
    let mut by_amount = det_set();
    let mut top: Option<UsePath> = None;
    for p in out {
        if is_const_lin(&p.amount) {
            if top
                .as_ref()
                .is_none_or(|t| p.amount.const_val > t.amount.const_val)
            {
                top = Some(UsePath {
                    amount: p.amount,
                    conds: Vec::new(),
                    site: p.site,
                });
            }
            continue;
        }
        let key = p.amount.to_string();
        if by_amount.insert(key) {
            merged.push(UsePath {
                amount: p.amount,
                conds: Vec::new(),
                site: p.site,
            });
        }
    }
    if let Some(t) = top {
        merged.push(t);
    }
    if merged.len() > MAX_USE_PATHS {
        return ResUse::unbounded(
            merged[0].site,
            format!("the amount differs along more than {MAX_USE_PATHS} paths"),
        );
    }
    ResUse {
        paths: merged,
        why: String::new(),
        at: Span::default(),
    }
}

struct ResourceCheck<'a> {
    env: &'a KEnv<'a>,
    res: Resource,
    model: &'a ByteModel,
    consts: &'a DetHashMap<String, LinExpr>,
    unique: &'a UniqueTable,
    group: DetHashSet<String>,
    memo: DetHashMap<String, ResUse>,
    active: DetHashSet<String>,
    hit: DetHashSet<String>,
    fresh: usize,
}

impl<'a> ResourceCheck<'a> {
    fn declared_bound(&self, d: &Decl) -> Result<Option<GradeBound>, KernelError> {
        for ct in &d.contracts {
            if ct.kind == self.res.name()
                && let Some(ref g) = ct.grade
            {
                return Ok(Some(contract_bound(d, g)?));
            }
            if ct.kind == "no_alloc" && self.res == Resource::Alloc {
                return Ok(Some(GradeBound::Lin(LinExpr::default())));
            }
        }
        Ok(None)
    }

    fn prove(
        &mut self,
        d: &Decl,
        ct: &Contract,
        grade: &Grade,
        bound: &GradeBound,
    ) -> Result<(), KernelError> {
        self.group.clear();
        if !d.is_partial() && !d.effect.contains("div") {
            for g in recursion_group(self.env, d) {
                self.group.insert(g.name.clone());
            }
        }
        let u = self.measure_function(d);
        if !u.bounded() {
            let at = if u.at == Span::default() {
                ct.span
            } else {
                u.at
            };
            return Err(KernelError::type_err(
                at,
                format!("{} ≤ {grade} of {} not proved: {}", ct.kind, d.name, u.why),
            ));
        }
        let dctx = decl_context(d);
        // Non-negativity of bounds containing subtraction.
        for (bp_amount, bp_conds) in bound.paths() {
            if !may_be_negative(&bp_amount) {
                continue;
            }
            let raw_goal = format!("0 ≤ {bp_amount}");
            let goal = parse_formula(&raw_goal)
                .and_then(|f| canon_text(&f))
                .map_err(|e| {
                    KernelError::type_err(
                        ct.span,
                        format!("{} ≤ {grade} of {} cannot be stated: {e}", ct.kind, d.name),
                    )
                })?;
            let mut hyps = dctx.hyps.clone();
            hyps.extend(bp_conds);
            let mut atoms = det_set();
            for text in std::iter::once(&goal).chain(hyps.iter()) {
                if let Ok(f) = parse_formula(text) {
                    formula_atoms(&f, &mut atoms);
                }
            }
            hyps.extend(log2_facts(&atoms));
            self.env
                .oracle
                .certified(&goal, &hyps, &dctx.ints)
                .map_err(|e| {
                    KernelError::type_err(
                        ct.span,
                        format!(
                            "{} ≤ {grade} of {}: the bound {bp_amount} may be negative: {e}",
                            ct.kind, d.name
                        ),
                    )
                })?;
        }
        for p in &u.paths {
            let Some(raw_goal) = bound.goal(&p.amount) else {
                continue;
            };
            let goal = parse_formula(&raw_goal)
                .and_then(|f| canon_text(&f))
                .map_err(|e| {
                    KernelError::type_err(
                        ct.span,
                        format!("{} ≤ {grade} of {} cannot be stated: {e}", ct.kind, d.name),
                    )
                })?;
            let mut hyps = dctx.hyps.clone();
            hyps.extend(p.conds.iter().cloned());
            let mut atoms = det_set();
            for text in std::iter::once(&goal).chain(hyps.iter()) {
                if let Ok(f) = parse_formula(text) {
                    formula_atoms(&f, &mut atoms);
                }
            }
            hyps.extend(log2_facts(&atoms));
            if self.env.oracle.certified(&goal, &hyps, &dctx.ints).is_err() {
                let at = if p.site == Span::default() {
                    ct.span
                } else {
                    p.site
                };
                let where_clause = if p.conds.is_empty() {
                    String::new()
                } else {
                    format!(" when {}", p.conds.join(" ∧ "))
                };
                return Err(KernelError::type_err(
                    at,
                    format!(
                        "{} ≤ {grade} of {} not proved: it may {} {} {}{where_clause}",
                        ct.kind,
                        d.name,
                        self.res.verb(),
                        p.amount,
                        self.res.unit()
                    ),
                ));
            }
        }
        Ok(())
    }

    fn measure_function(&mut self, d: &Decl) -> ResUse {
        self.active.insert(d.name.clone());
        let mut env = self.consts.clone();
        let mut unique_locals: DetHashMap<String, bool> = det_map();
        let facts = self.unique.fns.get(&d.name).map(|f| f.params.as_slice());
        for (i, p) in d.params.iter().enumerate() {
            env.insert(p.name.clone(), lin_atom(&p.name));
            let is_u = p.mult == Mult::Linear
                && facts.and_then(|fs| fs.get(i).copied()).unwrap_or(false);
            unique_locals.insert(p.name.clone(), is_u);
        }
        let mut u = if let Some(body) = d.body.as_deref() {
            self.measure(body, &env, &unique_locals)
        } else {
            ResUse::zero()
        };
        self.active.remove(&d.name);
        if self.hit.remove(&d.name) && !u.is_zero() && u.bounded() {
            u = ResUse::unbounded(
                d.span,
                format!(
                    "{} is recursive and allocates on each call; declare its allocation bound",
                    d.name
                ),
            );
        }
        if self.res == Resource::Stack && u.bounded() {
            u = self.seq_add(u, ResUse::amount(lin_const(1), Span::default()));
        }
        u
    }

    fn seq(&self, a: ResUse, b: ResUse) -> ResUse {
        if self.res == Resource::Stack {
            join_use(a, b)
        } else {
            self.seq_add(a, b)
        }
    }

    fn seq_add(&self, a: ResUse, b: ResUse) -> ResUse {
        if !a.bounded() {
            return a;
        }
        if !b.bounded() {
            return b;
        }
        if a.is_zero() {
            return b;
        }
        if b.is_zero() {
            return a;
        }
        let mut out = Vec::with_capacity(a.paths.len() * b.paths.len());
        for p in &a.paths {
            for q in &b.paths {
                let mut amount = p.amount.clone();
                if add_lin_checked(&mut amount, &q.amount, 1).is_err() {
                    return ResUse::unbounded(q.site, "the amount overflows");
                }
                let site = if is_zero_lin(&p.amount) {
                    q.site
                } else {
                    p.site
                };
                let mut conds = p.conds.clone();
                conds.extend(q.conds.iter().cloned());
                out.push(UsePath {
                    amount,
                    conds,
                    site,
                });
            }
        }
        compact_use(out)
    }

    fn fresh_atom(&mut self) -> LinExpr {
        self.fresh += 1;
        lin_atom(&format!("r${}", self.fresh))
    }

    fn lin(&self, t: &Term, env: &DetHashMap<String, LinExpr>) -> Option<LinExpr> {
        let l = mid_lin(t)?;
        subst_lin(&l, env).ok()
    }

    fn lin_facts(
        &mut self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
    ) -> (Option<LinExpr>, Vec<String>) {
        quotient_lin(t, env, &mut self.fresh)
    }

    fn cond(&self, t: &Term, env: &DetHashMap<String, LinExpr>) -> Option<String> {
        let text = mid_cond(t)?;
        let f = parse_formula(&text).ok()?;
        let sf = subst_formula(&f, env).ok()?;
        canon_text(&sf).ok()
    }

    fn bind_unknowns(
        &mut self,
        env: &DetHashMap<String, LinExpr>,
        names: &[String],
    ) -> DetHashMap<String, LinExpr> {
        if names.is_empty() {
            return env.clone();
        }
        let mut out = env.clone();
        for n in names {
            out.insert(n.clone(), self.fresh_atom());
        }
        out
    }

    fn measure(
        &mut self,
        t: &Term,
        env: &DetHashMap<String, LinExpr>,
        unique: &DetHashMap<String, bool>,
    ) -> ResUse {
        match t.kind {
            TermKind::Prod | TermKind::Inl | TermKind::Inr => {
                let u = self.measure_args(&t.args, env, unique);
                if self.res == Resource::Stack {
                    return u;
                }
                let bytes = built_bytes(t).unwrap_or(0);
                self.seq(u, ResUse::amount(lin_const(bytes), t.span))
            }
            TermKind::Lam => {
                if self.res == Resource::Alloc {
                    ResUse::unbounded(t.span, "a closure is allocated")
                } else {
                    ResUse::zero()
                }
            }
            TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
                let rhs = self.measure(&t.args[0], env, unique);
                let name = &t.binds[0].name;
                let mut inner = env.clone();
                let (l, facts) = self.lin_facts(&t.args[0], env);
                inner.insert(name.clone(), l.unwrap_or_else(|| self.fresh_atom()));
                let is_u = t.binds[0].mult == Mult::Linear
                    && is_unique_term_with(&t.args[0], unique, self.unique, self.env);
                let mut inner_unique = unique.clone();
                inner_unique.insert(name.clone(), is_u);
                let mut body = self.measure(&t.args[1], &inner, &inner_unique);
                for f in &facts {
                    body = under_use(body, f);
                }
                self.seq(rhs, body)
            }
            TermKind::If if t.args.len() == 3 => {
                let test = self.measure(&t.args[0], env, unique);
                let mut then_u = self.measure(&t.args[1], env, unique);
                let mut else_u = self.measure(&t.args[2], env, unique);
                if let Some(f) = self.cond(&t.args[0], env) {
                    then_u = under_use(then_u, &f);
                    else_u = under_use(else_u, &format!("¬({f})"));
                }
                self.seq(test, join_use(then_u, else_u))
            }
            TermKind::Match => {
                let mut u = ResUse::zero();
                for a in &t.args {
                    let au = self.measure(a, env, unique);
                    u = self.seq(u, au);
                }
                let scrut = t.args.first().and_then(|a| self.lin(a, env));
                if t.cases.is_empty() {
                    return u;
                }
                let mut arms: Option<ResUse> = None;
                for cs in &t.cases {
                    let (arm, cond) = self.measure_arm(cs, scrut.as_ref(), env, unique);
                    let arm = under_use(arm, &cond);
                    arms = Some(match arms {
                        None => arm,
                        Some(prev) => join_use(prev, arm),
                    });
                }
                self.seq(u, arms.unwrap_or_else(ResUse::zero))
            }
            TermKind::Perform => {
                let u = self.measure_args(&t.args, env, unique);
                if self.model.user_io || !is_non_allocating_op(&t.name) {
                    return ResUse::unbounded(
                        t.span,
                        format!("operation {} runs a handler not known here", t.name),
                    );
                }
                u
            }
            TermKind::App if !t.args.is_empty() => {
                if let Some(proj) = project_instance(self.env, t) {
                    return self.measure(&proj, env, unique);
                }
                let args_u = self.measure_args(&t.args[1..], env, unique);
                let head = &t.args[0];
                if head.kind != TermKind::Var {
                    let head_u = self.measure(head, env, unique);
                    let combined = self.seq(head_u, args_u);
                    return self.seq(
                        combined,
                        ResUse::unbounded(t.span, "a call of a function value"),
                    );
                }
                let call_u = self.measure_call(&head.name, &t.args[1..], t, env, unique);
                self.seq(args_u, call_u)
            }
            TermKind::Var => {
                if env.contains_key(&t.name) {
                    return ResUse::zero();
                }
                if let Some(d) = self.env.functions.get(&t.name)
                    && d.params.is_empty()
                {
                    return self.measure_call(&t.name, &[], t, env, unique);
                }
                if self.res == Resource::Alloc
                    && let Some(&bytes) = self.model.boxed.get(&t.name)
                    && bytes > 0
                {
                    return ResUse::amount(lin_const(bytes), t.span);
                }
                ResUse::zero()
            }
            _ => {
                let (inner, inner_unique) = if !t.binds.is_empty() {
                    let names: Vec<String> = t.binds.iter().map(|b| b.name.clone()).collect();
                    let ie = self.bind_unknowns(env, &names);
                    let iu = shadow_unique(unique, &names);
                    (ie, iu)
                } else {
                    (env.clone(), unique.clone())
                };
                let mut u = self.measure_args(&t.args, &inner, &inner_unique);
                if !t.cases.is_empty() {
                    let mut arms: Option<ResUse> = None;
                    for cs in &t.cases {
                        let (arm, _) = self.measure_arm(cs, None, &inner, &inner_unique);
                        arms = Some(match arms {
                            None => arm,
                            Some(prev) => join_use(prev, arm),
                        });
                    }
                    if let Some(a) = arms {
                        u = self.seq(u, a);
                    }
                }
                if t.kind == TermKind::NewRegion
                    && t.args.len() == 1
                    && !memory_free(t.args[0].ty.as_deref())
                {
                    if self.res == Resource::Stack {
                        return self.seq(
                            u,
                            ResUse::unbounded(
                                t.span,
                                "the evacuation of a region's value recurses as deep as the value",
                            ),
                        );
                    }
                    u = evacuation_use(u);
                }
                u
            }
        }
    }

    fn measure_args(
        &mut self,
        ts: &[Term],
        env: &DetHashMap<String, LinExpr>,
        unique: &DetHashMap<String, bool>,
    ) -> ResUse {
        let mut u = ResUse::zero();
        for a in ts {
            if !a.is_type() {
                let au = self.measure(a, env, unique);
                u = self.seq(u, au);
            }
        }
        u
    }

    fn measure_arm(
        &mut self,
        cs: &crate::ast::Case,
        scrut: Option<&LinExpr>,
        env: &DetHashMap<String, LinExpr>,
        unique: &DetHashMap<String, bool>,
    ) -> (ResUse, String) {
        let mut cond = String::new();
        let mut names = Vec::new();
        let inner = match cs.pattern.as_ref() {
            None => env.clone(),
            Some(p) if p.kind == PatternKind::Var => {
                names.push(p.name.clone());
                let mut ie = env.clone();
                if let Some(s) = scrut {
                    ie.insert(p.name.clone(), s.clone());
                } else {
                    ie.insert(p.name.clone(), self.fresh_atom());
                }
                ie
            }
            Some(p) if p.kind == PatternKind::Literal => {
                if let Some(s) = scrut
                    && let Ok(n) = parse_num(&p.lit)
                {
                    cond = format!("{s} = {}", format_int(n));
                }
                env.clone()
            }
            Some(p) => {
                let mut pset = det_set();
                pattern_names(p, &mut pset);
                names = pset.into_iter().collect();
                names.sort();
                self.bind_unknowns(env, &names)
            }
        };
        let iu = shadow_unique(unique, &names);
        let u = cs
            .body
            .as_deref()
            .map_or_else(ResUse::zero, |b| self.measure(b, &inner, &iu));
        (u, cond)
    }

    fn measure_call(
        &mut self,
        name: &str,
        args: &[Term],
        at: &Term,
        env: &DetHashMap<String, LinExpr>,
        unique: &DetHashMap<String, bool>,
    ) -> ResUse {
        if env.contains_key(name) {
            if args.is_empty() {
                return ResUse::zero();
            }
            return ResUse::unbounded(at.span, format!("a call of the function value {name}"));
        }
        if let Some(&bytes) = self.model.boxed.get(name) {
            if self.res == Resource::Alloc && bytes > 0 {
                return ResUse::amount(lin_const(bytes), at.span);
            }
            return ResUse::zero();
        }
        let Some(d) = self.env.functions.get(name).copied() else {
            if builtin_type(name).is_some() {
                return self.measure_builtin(name, at, env, unique);
            }
            return ResUse::zero();
        };
        if args.len() < d.params.len() {
            if self.res == Resource::Alloc {
                return ResUse::unbounded(
                    at.span,
                    format!("the partial application of {name} allocates a closure"),
                );
            }
            return ResUse::zero();
        }
        if d.body.is_none() {
            return ResUse::unbounded(at.span, format!("{name} has no body to measure"));
        }
        let declared = match self.declared_bound(d) {
            Ok(b) => b,
            Err(e) => {
                return ResUse::unbounded(
                    at.span,
                    format!("the {} bound of {name}: {e}", self.res.name()),
                );
            }
        };
        if self.group.contains(name) {
            let Some(ref bound) = declared else {
                return ResUse::unbounded(
                    at.span,
                    format!("{name} is recursive and declares no {} bound", self.res.name()),
                );
            };
            return self.bound_use(bound, d, args, at, env);
        }
        if self.active.contains(name) {
            if self.res == Resource::Stack {
                return ResUse::unbounded(
                    at.span,
                    format!("{name} is recursive and declares no stack bound"),
                );
            }
            self.hit.insert(name.to_string());
            return ResUse::zero();
        }
        if let Some(ref bound) = declared {
            return self.bound_use(bound, d, args, at, env);
        }
        let u = if let Some(cached) = self.memo.get(name) {
            cached.clone()
        } else {
            let computed = self.measure_function(d);
            if self.hit.is_empty() {
                self.memo.insert(name.to_string(), computed.clone());
            }
            computed
        };
        if !u.bounded() {
            return ResUse::unbounded(u.at, format!("via {name}: {}", u.why));
        }
        self.instantiate(&u, d, args, at, env)
    }

    fn bound_use(
        &mut self,
        b: &GradeBound,
        d: &Decl,
        args: &[Term],
        at: &Term,
        env: &DetHashMap<String, LinExpr>,
    ) -> ResUse {
        if matches!(b, GradeBound::Inf) {
            return ResUse::unbounded(
                at.span,
                format!("{} declares no finite {} bound", d.name, self.res.name()),
            );
        }
        let paths: Vec<UsePath> = b
            .paths()
            .into_iter()
            .map(|(amount, conds)| UsePath {
                amount,
                conds,
                site: Span::default(),
            })
            .collect();
        let u = ResUse {
            paths,
            why: String::new(),
            at: Span::default(),
        };
        self.instantiate(&u, d, args, at, env)
    }

    fn instantiate(
        &mut self,
        u: &ResUse,
        d: &Decl,
        args: &[Term],
        at: &Term,
        env: &DetHashMap<String, LinExpr>,
    ) -> ResUse {
        let mut sub: DetHashMap<String, LinExpr> = det_map();
        let mut facts = Vec::new();
        for (i, p) in d.params.iter().enumerate() {
            let (l, fs) = self.lin_facts(&args[i], env);
            sub.insert(p.name.clone(), l.unwrap_or_else(|| self.fresh_atom()));
            facts.extend(fs);
        }
        // Rename the callee's own `r$N` unknowns apart from caller unknowns.
        let collect_local = |atom: &str, fresh: &mut usize, sub: &mut DetHashMap<String, LinExpr>| {
            let mut rest = atom;
            while let Some(pos) = rest.find("r$") {
                let after = &rest[pos + 2..];
                let digits = after.bytes().take_while(u8::is_ascii_digit).count();
                let x = &rest[pos..pos + 2 + digits];
                if !sub.contains_key(x) {
                    *fresh += 1;
                    sub.insert(x.to_string(), lin_atom(&format!("r${}", *fresh)));
                }
                rest = &after[digits..];
            }
        };
        for p in &u.paths {
            for a in p.amount.coeff.keys() {
                collect_local(a, &mut self.fresh, &mut sub);
            }
            for cond in &p.conds {
                if let Ok(f) = parse_formula(cond) {
                    let mut atoms = det_set();
                    formula_atoms(&f, &mut atoms);
                    for a in atoms {
                        collect_local(&a, &mut self.fresh, &mut sub);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(u.paths.len());
        for p in &u.paths {
            let Ok(amount) = subst_lin(&p.amount, &sub) else {
                return ResUse::unbounded(
                    at.span,
                    format!("the amount of {} at this call overflows", d.name),
                );
            };
            let mut conds = facts.clone();
            for cond in &p.conds {
                if let Ok(f) = parse_formula(cond)
                    && let Ok(sf) = subst_formula(&f, &sub)
                    && let Ok(text) = canon_text(&sf)
                {
                    conds.push(text);
                }
            }
            out.push(UsePath {
                amount,
                conds,
                site: at.span,
            });
        }
        compact_use(out)
    }

    fn measure_builtin(
        &mut self,
        name: &str,
        at: &Term,
        env: &DetHashMap<String, LinExpr>,
        unique: &DetHashMap<String, bool>,
    ) -> ResUse {
        if self.res == Resource::Stack || NON_ALLOCATING_BUILTINS.contains(&name) {
            return ResUse::zero();
        }
        if let Some((aname, args)) = array_call(at) {
            match aname {
                "array_new" if !args.is_empty() => {
                    let Some(n) = self.lin(&args[0], env) else {
                        return ResUse::unbounded(
                            at.span,
                            format!("array length {} is not linear arithmetic", args[0]),
                        );
                    };
                    if is_const_lin(&n) {
                        let bytes = n
                            .const_val
                            .max(0)
                            .saturating_add(1)
                            .saturating_mul(ARENA_WORD);
                        return ResUse::amount(lin_const(bytes), at.span);
                    }
                    let Ok(mut bytes) = mul_lin(&n, &lin_const(ARENA_WORD)) else {
                        return ResUse::unbounded(
                            at.span,
                            format!("the length of {} overflows", args[0]),
                        );
                    };
                    if add_lin_checked(&mut bytes, &lin_const(ARENA_WORD), 1).is_err() {
                        return ResUse::unbounded(
                            at.span,
                            format!("the length of {} overflows", args[0]),
                        );
                    }
                    let non_neg = format!("{n} ≥ 0");
                    return join_use(
                        under_use(ResUse::amount(bytes, at.span), &non_neg),
                        under_use(
                            ResUse::amount(lin_const(ARENA_WORD), at.span),
                            &format!("¬({non_neg})"),
                        ),
                    );
                }
                "array_set" | ARRAY_SET_UNCHECKED if !args.is_empty() => {
                    let a = &args[0];
                    if is_unique_term_with(a, unique, self.unique, self.env) {
                        return ResUse::zero();
                    }
                    let Some(atom) = pure_atom(a) else {
                        return ResUse::unbounded(
                            at.span,
                            "array_set may copy an array of unknown length",
                        );
                    };
                    let Ok(length) = subst_lin(&lin_atom(&format!("len({atom})")), env) else {
                        return ResUse::unbounded(
                            at.span,
                            "array_set may copy an array of unknown length",
                        );
                    };
                    let Ok(mut bytes) = mul_lin(&length, &lin_const(ARENA_WORD)) else {
                        return ResUse::unbounded(
                            at.span,
                            "array_set may copy an array of unknown length",
                        );
                    };
                    if add_lin_checked(&mut bytes, &lin_const(ARENA_WORD), 1).is_err() {
                        return ResUse::unbounded(
                            at.span,
                            "array_set may copy an array of unknown length",
                        );
                    }
                    return ResUse::amount(bytes, at.span);
                }
                _ => {}
            }
        }
        ResUse::unbounded(
            at.span,
            format!("builtin {name} allocates an amount not known at compile time"),
        )
    }
}

/// Region evacuation upper bound: `3 * b + 16` bytes for body allocation `b`.
fn evacuation_use(mut u: ResUse) -> ResUse {
    if !u.bounded() {
        return u;
    }
    for p in &mut u.paths {
        let orig = p.amount.clone();
        if add_lin_checked(&mut p.amount, &orig, 2).is_err()
            || add_lin_checked(&mut p.amount, &lin_const(16), 1).is_err()
        {
            return ResUse::unbounded(p.site, "the amount overflows");
        }
    }
    u
}

fn shadow_unique(
    unique: &DetHashMap<String, bool>,
    names: &[String],
) -> DetHashMap<String, bool> {
    let mut out = unique.clone();
    for n in names {
        out.insert(n.clone(), false);
    }
    out
}

fn term_to_lin(t: &Term) -> Option<LinExpr> {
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
            let mut a = term_to_lin(&t.args[0])?;
            let b = term_to_lin(&t.args[1])?;
            match t.name.as_str() {
                "+" => {
                    add_lin_checked(&mut a, &b, 1).ok()?;
                    Some(a)
                }
                "-" => {
                    add_lin_checked(&mut a, &b, -1).ok()?;
                    Some(a)
                }
                "*" => mul_lin(&a, &b).ok(),
                _ => None,
            }
        }
        TermKind::Cast | TermKind::Tick | TermKind::GradeAnn if !t.args.is_empty() => {
            term_to_lin(&t.args[0])
        }
        _ => None,
    }
}

fn pure_atom(t: &Term) -> Option<String> {
    match t.kind {
        TermKind::Var => Some(t.name.clone()),
        TermKind::App if t.args.len() >= 2 && t.args[0].kind == TermKind::Var => {
            if !t.effect.is_empty() {
                return None;
            }
            let mut args = Vec::new();
            for a in &t.args[1..] {
                if a.is_type() {
                    continue;
                }
                if a.kind == TermKind::Var {
                    args.push(a.name.clone());
                } else {
                    return None;
                }
            }
            Some(format!("{}({})", t.args[0].name, args.join(",")))
        }
        _ => None,
    }
}

fn mid_lin(t: &Term) -> Option<LinExpr> {
    if let Some((name, args)) = array_call(t)
        && name == "array_len"
        && args.len() == 1
        && let Some(atom) = pure_atom(&args[0])
    {
        return Some(lin_atom(&format!("len({atom})")));
    }
    if t.kind == TermKind::App
        && t.args.len() == 2
        && t.args[0].kind == TermKind::Var
        && t.args[0].name == "string_len"
        && let Some(atom) = pure_atom(&t.args[1])
    {
        return Some(lin_atom(&format!("string_len({atom})")));
    }
    if t.kind == TermKind::Prim && t.args.len() == 2 && matches!(t.name.as_str(), "+" | "-") {
        let mut a = mid_lin(&t.args[0])?;
        let b = mid_lin(&t.args[1])?;
        let sign = if t.name == "-" { -1 } else { 1 };
        add_lin_checked(&mut a, &b, sign).ok()?;
        return Some(a);
    }
    term_to_lin(t)
}

fn mid_cond(t: &Term) -> Option<String> {
    if t.kind != TermKind::Prim || t.args.len() != 2 {
        return None;
    }
    match t.name.as_str() {
        "∧" | "&&" | "∨" | "||" => {
            let a = mid_cond(&t.args[0])?;
            let b = mid_cond(&t.args[1])?;
            let op = if matches!(t.name.as_str(), "∨" | "||") {
                " ∨ "
            } else {
                " ∧ "
            };
            Some(format!("({a}){op}({b})"))
        }
        "≤" | "<" | "<=" | "≥" | ">" | ">=" | "=" | "==" | "≡" | "≠" | "!=" => {
            for (i, lit) in t.args.iter().enumerate() {
                if lit.kind == TermKind::Lit && lit.name == "bool" {
                    let c = mid_cond(&t.args[1 - i])?;
                    let mut positive = lit.text == "true";
                    if matches!(t.name.as_str(), "≠" | "!=") {
                        positive = !positive;
                    } else if !matches!(t.name.as_str(), "=" | "==" | "≡") {
                        return None;
                    }
                    return Some(if positive { c } else { format!("¬({c})") });
                }
            }
            let a = mid_lin(&t.args[0])?;
            let b = mid_lin(&t.args[1])?;
            let op = match t.name.as_str() {
                "==" | "≡" => "=",
                "!=" => "≠",
                "<=" => "≤",
                ">=" => "≥",
                other => other,
            };
            Some(format!("{a} {op} {b}"))
        }
        _ => None,
    }
}

fn quotient_lin(
    t: &Term,
    env: &DetHashMap<String, LinExpr>,
    fresh: &mut usize,
) -> (Option<LinExpr>, Vec<String>) {
    if let Some(l) = mid_lin(t).and_then(|x| subst_lin(&x, env).ok()) {
        return (Some(l), Vec::new());
    }
    if t.kind != TermKind::Prim || t.args.len() != 2 {
        return (None, Vec::new());
    }
    let (Some(a), mut fa) = quotient_lin(&t.args[0], env, fresh) else {
        return (None, Vec::new());
    };
    match t.name.as_str() {
        "+" | "-" => {
            let (Some(b), fb) = quotient_lin(&t.args[1], env, fresh) else {
                return (None, Vec::new());
            };
            let sign = if t.name == "-" { -1 } else { 1 };
            let mut out = a;
            if add_lin_checked(&mut out, &b, sign).is_err() {
                return (None, Vec::new());
            }
            fa.extend(fb);
            (Some(out), fa)
        }
        "/" | DIV_UNCHECKED | ">>" => {
            let Some(mut k) = term_to_lin(&t.args[1]) else {
                return (None, Vec::new());
            };
            if !is_const_lin(&k) || k.const_val <= 0 {
                return (None, Vec::new());
            }
            let floor = t.name == ">>";
            if floor {
                if k.const_val > 62 {
                    return (None, Vec::new());
                }
                k = lin_const(1i64 << k.const_val);
            }
            *fresh += 1;
            let q = lin_atom(&format!("r${}", *fresh));
            if !floor {
                let Ok(fs) = div_facts(&a, &k, &q) else {
                    return (None, Vec::new());
                };
                for f in fs {
                    let Ok(text) = canon_text(&f) else {
                        return (None, Vec::new());
                    };
                    fa.push(text);
                }
                return (Some(q), fa);
            }
            let Ok(kq) = mul_lin(&q, &k) else {
                return (None, Vec::new());
            };
            fa.push(format!(
                "({kq} ≤ {a} ∧ {a} ≤ {kq} + {})",
                format_int(k.const_val - 1)
            ));
            (Some(q), fa)
        }
        PRIM_ADD_WRAP | PRIM_SUB_WRAP => {
            let (Some(b), fb) = quotient_lin(&t.args[1], env, fresh) else {
                return (None, Vec::new());
            };
            let sign = if t.name == PRIM_SUB_WRAP { -1 } else { 1 };
            let mut exact = a;
            if add_lin_checked(&mut exact, &b, sign).is_err() {
                return (None, Vec::new());
            }
            *fresh += 1;
            let wname = format!("r${}", *fresh);
            let w = lin_atom(&wname);
            let mut cases = Vec::with_capacity(3);
            for k in [0i64, -2, 2] {
                let mut e = exact.clone();
                if k != 0 && add_lin_checked(&mut e, &lin_atom(WRAP_MODULUS), k).is_err() {
                    continue;
                }
                cases.push(atom_f(w.clone(), CompOp::Eq, e));
            }
            fa.extend(fb);
            for f in [wrap_modulus_fact(), disj(cases)] {
                let Ok(text) = canon_text(&f) else {
                    return (None, Vec::new());
                };
                fa.push(text);
            }
            fa.extend(range_facts(&[wname]));
            (Some(w), fa)
        }
        _ => (None, Vec::new()),
    }
}
