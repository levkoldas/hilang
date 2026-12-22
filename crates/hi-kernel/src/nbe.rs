//! Normalization-by-Evaluation (NbE) for kernel definitional equality.
//!
//! Performs β (λ application), ζ (let), ι (match on ctor/lit/inl/inr/pair/unit,
//! if on bool, pair projection, joint recursor `D.rec` on ctor), smart δ-unfolding
//! of total pure functions (capped at 16384 steps, reverting if stuck on a neutral),
//! literal arithmetic, polynomial read-back, λ-η, structure-η, and `SProp` strict
//! definitional proof irrelevance.

use std::fmt::Write as _;
use std::rc::Rc;

use hi_base::{DetHashMap, Mult, det_map, det_set};

use crate::ast::{
    Binding, Decl, LinExpr, Pattern, PatternKind, Row, Term, TermKind, is_builtin_type_name,
    pattern_order, pattern_shape, type_base,
};
use crate::data_term::{data_block, rec_layout_of, split_recursor};
use crate::effects::latent_row;
use crate::formula::{
    add_lin_checked, formula_key, formula_vars, lin_atom, lin_const, mul_lin, parse_num,
    subst_formula,
};
use crate::typecheck::{ends_in_sprop, sort_of_sort, sprop_type};
use crate::{Ctx, KEnv};

pub const MAX_UNFOLDS: usize = 1 << 14; // 16384
pub const MAX_EVAL_DEPTH: usize = 256;

// ---------------------------------------------------------------------------
// Semantic Domain
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Value {
    Neu {
        name: String,
        level: i32, // >= 0 local de Bruijn level, -1 global, -2 non-neutral head in `head`
        head: Option<Box<Value>>,
        spine: Vec<Elim>,
    },
    Lam {
        dom: Option<Box<Value>>,
        clo: Closure,
    },
    Pi {
        dom: Option<Box<Value>>,
        clo: Closure,
        mult: Mult,
        implicit: bool,
        row_key: String,
        effect: Row,
    },
    Sigma {
        dom: Option<Box<Value>>,
        clo: Closure,
        mult: Mult,
        implicit: bool,
    },
    Sort {
        name: &'static str,
        level: u32,
    },
    TyCon {
        name: String,
        args: Vec<Value>,
    },
    Ctor {
        name: String,
        args: Vec<Value>,
    },
    Lit(String),
    Pair(Vec<Value>),
    Inl(Box<Value>),
    Inr(Box<Value>),
    Refine {
        base: Box<Value>,
        pred_key: String,
    },
    Unit,
    Proof,
    Prim {
        name: String,
        args: Vec<Value>,
    },
    Misc {
        key: String,
        args: Vec<Value>,
    },
}

#[derive(Debug, Clone)]
struct Closure {
    env: Option<Rc<VEnv>>,
    body: Term,
    name: String,
}

#[derive(Debug, Clone)]
struct VEnv {
    name: String,
    val: Value,
    parent: Option<Rc<VEnv>>,
}

#[derive(Debug, Clone)]
enum Elim {
    App(Value),
    Proj(u64),
    If { term: Term, env: Option<Rc<VEnv>> },
    Match { term: Term, env: Option<Rc<VEnv>> },
}

fn venv_extend(parent: Option<Rc<VEnv>>, name: String, val: Value) -> Option<Rc<VEnv>> {
    Some(Rc::new(VEnv { name, val, parent }))
}

fn venv_lookup<'a>(mut env: Option<&'a Rc<VEnv>>, name: &str) -> Option<&'a Value> {
    while let Some(node) = env {
        if node.name == name {
            return Some(&node.val);
        }
        env = node.parent.as_ref();
    }
    None
}

fn neutral_var(level: i32, name: &str) -> Value {
    Value::Neu {
        name: name.to_string(),
        level,
        head: None,
        spine: Vec::new(),
    }
}

fn with_elim(v: Value, el: Elim) -> Value {
    match v {
        Value::Neu {
            name,
            level,
            head,
            mut spine,
        } => {
            spine.push(el);
            Value::Neu {
                name,
                level,
                head,
                spine,
            }
        }
        other => Value::Neu {
            name: String::new(),
            level: -2,
            head: Some(Box::new(other)),
            spine: vec![el],
        },
    }
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

pub struct Evaluator<'a, 'b> {
    ctx: &'b Ctx<'a>,
    stuck: usize,
    unfolds: usize,
    pub exhausted: bool,
    depth: usize,
    sprops: DetHashMap<usize, bool>,
    gsprops: DetHashMap<String, bool>,
}

impl<'a, 'b> Evaluator<'a, 'b> {
    pub fn new(ctx: &'b Ctx<'a>) -> Self {
        Self {
            ctx,
            stuck: 0,
            unfolds: MAX_UNFOLDS,
            exhausted: false,
            depth: 0,
            sprops: det_map(),
            gsprops: det_map(),
        }
    }

    fn env(&self) -> &'a KEnv<'a> {
        self.ctx.env
    }

    fn sprop_binding(&mut self, i: usize) -> bool {
        if let Some(&v) = self.sprops.get(&i) {
            return v;
        }
        self.sprops.insert(i, false);
        let prefix = self.ctx.prefix(i);
        let v = self.ctx.locals[i]
            .ty
            .as_ref()
            .is_some_and(|ty| sprop_type(&prefix, ty));
        self.sprops.insert(i, v);
        v
    }

    fn sprop_global(&mut self, name: &str) -> bool {
        if let Some(&v) = self.gsprops.get(name) {
            return v;
        }
        self.gsprops.insert(name.to_string(), false);
        let empty = Ctx::new(self.ctx.env);
        let v = self
            .env()
            .globals
            .get(name)
            .is_some_and(|ty| sprop_type(&empty, ty));
        self.gsprops.insert(name.to_string(), v);
        v
    }

    fn sprop_ctor(&self, name: &str) -> bool {
        let Some(info) = self.env().ctor_data(name) else {
            return false;
        };
        sort_of_sort(&info.sort).is_ok_and(|s| s.sprop)
    }

    fn sprop_value(&self, v: Option<&Value>) -> bool {
        let Some(v) = v else { return false };
        match v {
            Value::TyCon { name, .. } => self
                .env()
                .data
                .get(name)
                .is_some_and(|info| sort_of_sort(&info.sort).is_ok_and(|s| s.sprop)),
            Value::Neu { level, .. } if *level >= 0 => {
                let idx = *level as usize;
                self.ctx
                    .locals
                    .get(idx)
                    .and_then(|b| b.ty.as_ref())
                    .is_some_and(ends_in_sprop)
            }
            _ => false,
        }
    }

    fn eval(&mut self, t: &Term, env: &Option<Rc<VEnv>>) -> Value {
        if self.depth >= MAX_EVAL_DEPTH {
            self.stuck += 1;
            self.exhausted = true;
            return Value::Misc {
                key: format!("depth:{t}"),
                args: Vec::new(),
            };
        }
        self.depth += 1;
        let res = self.eval_inner(t, env);
        self.depth -= 1;
        res
    }

    fn eval_inner(&mut self, t: &Term, env: &Option<Rc<VEnv>>) -> Value {
        match t.kind {
            TermKind::Var => {
                if let Some(v) = venv_lookup(env.as_ref(), &t.name) {
                    return v.clone();
                }
                for i in (0..self.ctx.locals.len()).rev() {
                    if self.ctx.locals[i].name != t.name {
                        continue;
                    }
                    if let Some(val) = self.ctx.locals[i].value.clone() {
                        let prefix = self.ctx.prefix(i);
                        let mut sub = Evaluator::new(&prefix);
                        sub.unfolds = self.unfolds;
                        let res = sub.eval(&val, &None);
                        self.unfolds = sub.unfolds;
                        self.exhausted |= sub.exhausted;
                        self.stuck += sub.stuck;
                        return res;
                    }
                    if self.sprop_binding(i) {
                        return Value::Proof;
                    }
                    return neutral_var(i as i32, &t.name);
                }
                self.global(&t.name)
            }
            TermKind::Lit => literal_value(t),
            TermKind::Unit => Value::Unit,
            TermKind::Lam | TermKind::Pi | TermKind::Sigma => {
                if t.binds.is_empty() || t.args.is_empty() {
                    return Value::Misc {
                        key: t.kind.as_str().to_string(),
                        args: Vec::new(),
                    };
                }
                let b = &t.binds[0];
                let body = if t.binds.len() > 1 {
                    let mut rest = t.clone();
                    rest.binds.remove(0);
                    rest
                } else {
                    t.args[0].clone()
                };
                let dom = b.ty.as_deref().map(|ty| Box::new(self.eval(ty, env)));
                let clo = Closure {
                    env: env.clone(),
                    body,
                    name: b.name.clone(),
                };
                match t.kind {
                    TermKind::Lam => Value::Lam { dom, clo },
                    TermKind::Pi => {
                        let row = if t.binds.len() == 1 {
                            latent_row(t)
                        } else {
                            Row::empty()
                        };
                        let row_key = row.canonical_key();
                        Value::Pi {
                            dom,
                            clo,
                            mult: b.mult,
                            implicit: b.implicit,
                            row_key,
                            effect: row,
                        }
                    }
                    TermKind::Sigma => Value::Sigma {
                        dom,
                        clo,
                        mult: b.mult,
                        implicit: b.implicit,
                    },
                    _ => unreachable!(),
                }
            }
            TermKind::App => {
                if t.args.is_empty() {
                    return Value::Unit;
                }
                let mut f = self.eval(&t.args[0], env);
                for a in &t.args[1..] {
                    let av = self.eval(a, env);
                    f = self.apply(f, av);
                }
                f
            }
            TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                let v = self.eval(&t.args[0], env);
                let inner = venv_extend(env.clone(), t.binds[0].name.clone(), v);
                self.eval(&t.args[1], &inner)
            }
            TermKind::If if t.args.len() == 3 => {
                let c = self.eval(&t.args[0], env);
                if let Value::Lit(ref s) = c {
                    if s == "bool:true" {
                        return self.eval(&t.args[1], env);
                    }
                    if s == "bool:false" {
                        return self.eval(&t.args[2], env);
                    }
                }
                self.stuck += 1;
                with_elim(
                    c,
                    Elim::If {
                        term: t.clone(),
                        env: env.clone(),
                    },
                )
            }
            TermKind::Match if !t.args.is_empty() => {
                let s = self.eval(&t.args[0], env);
                if let Some(v) = self.iota(t, &s, env) {
                    return v;
                }
                self.stuck += 1;
                with_elim(
                    s,
                    Elim::Match {
                        term: t.clone(),
                        env: env.clone(),
                    },
                )
            }
            TermKind::Prod => Value::Pair(t.args.iter().map(|a| self.eval(a, env)).collect()),
            TermKind::Proj if !t.args.is_empty() => {
                let v = self.eval(&t.args[0], env);
                self.project(v, t.value)
            }
            TermKind::Inl if !t.args.is_empty() => Value::Inl(Box::new(self.eval(&t.args[0], env))),
            TermKind::Inr if !t.args.is_empty() => Value::Inr(Box::new(self.eval(&t.args[0], env))),
            TermKind::Con => Value::TyCon {
                name: t.name.clone(),
                args: t.args.iter().map(|a| self.eval(a, env)).collect(),
            },
            TermKind::Sum => Value::TyCon {
                name: "+".to_string(),
                args: t.args.iter().map(|a| self.eval(a, env)).collect(),
            },
            TermKind::Type => Value::Sort {
                name: "Type",
                level: t.universe,
            },
            TermKind::Prop => Value::Sort {
                name: "Prop",
                level: 0,
            },
            TermKind::SProp => Value::Sort {
                name: "SProp",
                level: 0,
            },
            TermKind::Refine if !t.args.is_empty() => {
                let base = Box::new(self.eval(&t.args[0], env));
                let pred_key = self.pred_key(t, env);
                Value::Refine { base, pred_key }
            }
            TermKind::Computation if !t.args.is_empty() => self.eval(&t.args[0], env),
            TermKind::GradeAnn | TermKind::Mult if !t.args.is_empty() => {
                let mut key = format!(
                    "{}{}{}",
                    t.kind.as_str(),
                    t.effect.canonical_key(),
                    t.grade.canonical_key()
                );
                if t.kind == TermKind::Mult {
                    key.push_str(t.mult.as_str());
                }
                Value::Misc {
                    key,
                    args: vec![self.eval(&t.args[0], env)],
                }
            }
            TermKind::Prim => {
                let args: Vec<Value> = t.args.iter().map(|a| self.eval(a, env)).collect();
                prim_value(&t.name, args)
            }
            TermKind::Proof | TermKind::Assume => Value::Proof,
            TermKind::Cast | TermKind::Tick if !t.args.is_empty() => self.eval(&t.args[0], env),
            _ => Value::Misc {
                key: format!("opaque:{t}"),
                args: Vec::new(),
            },
        }
    }

    fn global(&mut self, name: &str) -> Value {
        if self.env().ctors.contains_key(name) {
            if self.sprop_ctor(name) {
                return Value::Proof;
            }
            return Value::Ctor {
                name: name.to_string(),
                args: Vec::new(),
            };
        }
        if self.env().data.contains_key(name) || is_builtin_type_name(name) {
            return Value::TyCon {
                name: name.to_string(),
                args: Vec::new(),
            };
        }
        if self.sprop_global(name) {
            return Value::Proof;
        }
        let v = neutral_var(-1, name);
        if let Some(d) = self.definition(name)
            && d.params.is_empty()
        {
            return self.unfold(v, d);
        }
        v
    }

    fn definition(&self, name: &str) -> Option<&'a Decl> {
        let d = self.env().defs.get(name).copied()?;
        if d.body.is_none() || d.is_partial() || !d.effect.is_empty() {
            return None;
        }
        Some(d)
    }

    fn unfold(&mut self, call: Value, d: &'a Decl) -> Value {
        if self.unfolds == 0 {
            self.exhausted = true;
            return call;
        }
        let Value::Neu { ref spine, .. } = call else {
            return call;
        };
        let mut env: Option<Rc<VEnv>> = None;
        let mut apps = 0usize;
        for el in spine {
            let Elim::App(arg) = el else { return call };
            if apps >= d.params.len() {
                break;
            }
            env = venv_extend(env, d.params[apps].name.clone(), arg.clone());
            apps += 1;
        }
        if apps != d.params.len() {
            return call;
        }
        self.unfolds -= 1;
        let saved_stuck = self.stuck;
        let body = d.body.as_deref().unwrap();
        let mut v = self.eval(body, &env);
        if self.stuck != saved_stuck {
            self.stuck = saved_stuck;
            return call;
        }
        let extra: Vec<Elim> = spine[apps..].to_vec();
        for el in extra {
            v = self.apply_elim(v, el);
        }
        v
    }

    fn apply_elim(&mut self, v: Value, el: Elim) -> Value {
        match el {
            Elim::App(a) => self.apply(v, a),
            Elim::Proj(idx) => self.project(v, idx),
            other => with_elim(v, other),
        }
    }

    fn apply(&mut self, f: Value, a: Value) -> Value {
        match f {
            Value::Lam { clo, .. } => {
                let inner = venv_extend(clo.env, clo.name, a);
                self.eval(&clo.body, &inner)
            }
            Value::Proof => Value::Proof,
            Value::Ctor { name, mut args } => {
                args.push(a);
                Value::Ctor { name, args }
            }
            Value::TyCon { name, mut args } => {
                args.push(a);
                Value::TyCon { name, args }
            }
            Value::Neu {
                name,
                level,
                head,
                mut spine,
            } => {
                let is_ctor_arg = matches!(a, Value::Ctor { .. });
                spine.push(Elim::App(a));
                let out = Value::Neu {
                    name: name.clone(),
                    level,
                    head,
                    spine,
                };
                if level == -1 && !name.is_empty() {
                    if let Some(d) = self.definition(&name) {
                        return self.unfold(out, d);
                    }
                    if is_ctor_arg
                        && split_recursor(&name).is_some()
                        && let Some(reduced) = self.reduce_recursor(&out)
                    {
                        return reduced;
                    }
                }
                out
            }
            other => with_elim(other, Elim::App(a)),
        }
    }

    /// ι-reduction for a joint/nested recursor `D.rec` or `D.rec_j`: when applied to
    /// `params motives minors indices (C params locals fields)`, reduces to C's minor
    /// premise applied to its index variables, fields, and recursive IH calls evaluated
    /// under the constructor's binding environment (ported from Go `HEAD:internal/core/nested.go`).
    fn reduce_recursor(&mut self, call: &Value) -> Option<Value> {
        let Value::Neu { name, spine, .. } = call else {
            return None;
        };
        let (family, aux) = split_recursor(name)?;
        let info = self.env().data.get(family)?;
        let block = data_block(self.env(), family);
        let layout = rec_layout_of(self.ctx, info, &block);
        let mut target = layout.member(info)?;
        if let Some(j) = aux {
            if target != 0 || layout.block + j > layout.members.len() {
                return None;
            }
            target = layout.block + j - 1;
        }
        let m = &layout.members[target];
        let shared = layout.params.len() + layout.members.len() + layout.nctors;
        let needed = shared + m.indices.len() + 1;
        if spine.len() < needed {
            return None;
        }
        let mut args = Vec::with_capacity(needed);
        for el in &spine[..needed] {
            let Elim::App(a) = el else { return None };
            args.push(a.clone());
        }
        let major = &args[needed - 1];
        let Value::Ctor {
            name: ctor_name,
            args: ctor_args,
        } = major
        else {
            return None;
        };
        let ord = m.ctors.iter().position(|c| c.ctor_name == *ctor_name)?;
        let c = &m.ctors[ord];
        if ctor_args.len() != c.ctor_params_len + c.locals.len() + c.fields.len() {
            return None;
        }
        let own = &ctor_args[c.ctor_params_len..];
        let mut out = args[layout.params.len() + layout.members.len() + m.first + ord].clone();
        for a in own {
            out = self.apply(out, a.clone());
        }
        let mut env: Option<Rc<VEnv>> = None;
        for (q, p) in layout.params.iter().enumerate() {
            env = venv_extend(env, p.clone(), args[q].clone());
        }
        for (i, b) in c.locals.iter().chain(&c.fields).enumerate() {
            env = venv_extend(env, b.name.clone(), own[i].clone());
        }
        for ih in &c.ihs {
            let mut rec = neutral_var(-1, &layout.members[ih.member].rec);
            for a in &args[..shared] {
                rec = with_elim(rec, Elim::App(a.clone()));
            }
            for ix in &ih.index {
                let iv = self.eval(ix, &env);
                rec = with_elim(rec, Elim::App(iv));
            }
            rec = with_elim(rec, Elim::App(own[c.locals.len() + ih.field].clone()));
            if let Some(reduced) = self.reduce_recursor(&rec) {
                rec = reduced;
            }
            out = self.apply(out, rec);
        }
        for extra in &spine[needed..] {
            out = self.apply_elim(out, extra.clone());
        }
        Some(out)
    }

    fn project(&self, v: Value, idx: u64) -> Value {
        if let Value::Pair(ref args) = v
            && idx >= 1
            && (idx as usize) <= args.len()
        {
            return args[(idx - 1) as usize].clone();
        }
        with_elim(v, Elim::Proj(idx))
    }

    fn iota(&mut self, t: &Term, s: &Value, env: &Option<Rc<VEnv>>) -> Option<Value> {
        match s {
            Value::Ctor { .. }
            | Value::Lit(_)
            | Value::Inl(_)
            | Value::Inr(_)
            | Value::Pair(_)
            | Value::Unit => {}
            _ => return None,
        }
        for c in &t.cases {
            let (bound, matched, decided) = self.match_pattern(c.pattern.as_ref(), s);
            if !decided {
                return None;
            }
            if !matched {
                continue;
            }
            let mut inner = env.clone();
            for (n, v) in bound {
                inner = venv_extend(inner, n, v);
            }
            return c.body.as_deref().map(|b| self.eval(b, &inner));
        }
        None
    }

    fn match_pattern(&self, p: Option<&Pattern>, v: &Value) -> (Vec<(String, Value)>, bool, bool) {
        let Some(p) = p else {
            return (Vec::new(), true, true);
        };
        match p.kind {
            PatternKind::Wildcard => (Vec::new(), true, true),
            PatternKind::Var => (vec![(p.name.clone(), v.clone())], true, true),
            PatternKind::Literal => {
                let Value::Lit(ref s) = *v else {
                    return (Vec::new(), false, false);
                };
                let lit_kind = if p.lit == "true" || p.lit == "false" {
                    "bool"
                } else if p.lit.starts_with('-')
                    || p.lit.as_bytes().first().is_some_and(u8::is_ascii_digit)
                {
                    "int"
                } else {
                    "string"
                };
                let lit = literal_value(&Term {
                    kind: TermKind::Lit,
                    name: lit_kind.to_string(),
                    text: p.lit.clone(),
                    ..Term::default()
                });
                let matched = matches!(lit, Value::Lit(ref ls) if ls == s);
                (Vec::new(), matched, true)
            }
            PatternKind::Ctor => {
                if matches!(v, Value::Unit)
                    && p.args.is_empty()
                    && (p.name == "()" || p.name == "Unit")
                {
                    return (Vec::new(), true, true);
                }
                let Value::Ctor { name, args } = v else {
                    let decided = matches!(v, Value::Lit(_) | Value::Inl(_) | Value::Inr(_));
                    return (Vec::new(), false, decided);
                };
                if name != &p.name {
                    return (Vec::new(), false, true);
                }
                let np = self
                    .env()
                    .ctor_data(&p.name)
                    .map_or(0, |info| info.params.len());
                let slice = if np <= args.len() { &args[np..] } else { args };
                if slice.len() != p.args.len() {
                    return (Vec::new(), false, false);
                }
                let mut out = Vec::new();
                for (ap, av) in p.args.iter().zip(slice) {
                    let (b, ok, decided) = self.match_pattern(Some(ap), av);
                    if !decided || !ok {
                        return (Vec::new(), ok, decided);
                    }
                    out.extend(b);
                }
                (out, true, true)
            }
            PatternKind::Inl | PatternKind::Inr => {
                let want_inl = p.kind == PatternKind::Inl;
                match v {
                    Value::Inl(inner) if want_inl => {
                        if let Some(a) = p.args.first() {
                            self.match_pattern(Some(a), inner)
                        } else {
                            (Vec::new(), true, true)
                        }
                    }
                    Value::Inr(inner) if !want_inl => {
                        if let Some(a) = p.args.first() {
                            self.match_pattern(Some(a), inner)
                        } else {
                            (Vec::new(), true, true)
                        }
                    }
                    Value::Inl(_) | Value::Inr(_) => (Vec::new(), false, true),
                    _ => (Vec::new(), false, false),
                }
            }
            PatternKind::Tuple => {
                let Value::Pair(args) = v else {
                    return (Vec::new(), false, false);
                };
                if args.len() != p.args.len() {
                    return (Vec::new(), false, false);
                }
                let mut out = Vec::new();
                for (ap, av) in p.args.iter().zip(args) {
                    let (b, ok, decided) = self.match_pattern(Some(ap), av);
                    if !decided || !ok {
                        return (Vec::new(), ok, decided);
                    }
                    out.extend(b);
                }
                (out, true, true)
            }
        }
    }

    fn pred_key(&mut self, t: &Term, env: &Option<Rc<VEnv>>) -> String {
        let Some(ref f) = t.formula else {
            return String::new();
        };
        let v = if t.name.is_empty() || t.name == "_" {
            "v"
        } else {
            &t.name
        };
        let mut vars = det_set();
        formula_vars(f, &mut vars);
        let mut names: Vec<String> = vars.into_iter().collect();
        names.sort();
        let mut sub = det_map();
        sub.insert(v.to_string(), lin_atom("$v"));
        for x in names {
            if x == v {
                continue;
            }
            let val = self.eval(
                &Term {
                    kind: TermKind::Var,
                    name: x.clone(),
                    ..Term::default()
                },
                env,
            );
            if let Value::Lit(ref s) = val
                && let Some(rest) = s.strip_prefix("int:")
                && let Ok(n) = rest.parse::<i64>()
            {
                sub.insert(x, lin_const(n));
                continue;
            }
            if let Some(p) = self.poly(&val, 1 << 20) {
                sub.insert(x, p);
            }
        }
        match subst_formula(f, &sub) {
            Ok(sf) => formula_key(&sf),
            Err(_) => format!("!{f}"),
        }
    }

    // -----------------------------------------------------------------------
    // Read-back & Conversion
    // -----------------------------------------------------------------------

    fn quote(&mut self, v: &Value, lvl: i32) -> String {
        let mut out = String::new();
        self.quote_to(&mut out, v, lvl);
        out
    }

    fn quote_to(&mut self, b: &mut String, v: &Value, lvl: i32) {
        match v {
            Value::Lam { .. } => {
                let x = neutral_var(lvl, "");
                b.push_str("λ.");
                let applied = self.apply(v.clone(), x);
                self.quote_to(b, &applied, lvl + 1);
            }
            Value::Pi {
                dom,
                clo,
                mult,
                implicit,
                row_key,
                ..
            } => {
                b.push('Π');
                b.push_str(mult.as_str());
                if *implicit {
                    b.push('{');
                }
                b.push_str(row_key);
                b.push('(');
                if let Some(d) = dom {
                    self.quote_to(b, d, lvl);
                }
                b.push_str(").");
                let inner = venv_extend(clo.env.clone(), clo.name.clone(), neutral_var(lvl, ""));
                let body = self.eval(&clo.body, &inner);
                self.quote_to(b, &body, lvl + 1);
            }
            Value::Sigma {
                dom,
                clo,
                mult,
                implicit,
            } => {
                b.push('Σ');
                b.push_str(mult.as_str());
                if *implicit {
                    b.push('{');
                }
                b.push('(');
                if let Some(d) = dom {
                    self.quote_to(b, d, lvl);
                }
                b.push_str(").");
                let inner = venv_extend(clo.env.clone(), clo.name.clone(), neutral_var(lvl, ""));
                let body = self.eval(&clo.body, &inner);
                self.quote_to(b, &body, lvl + 1);
            }
            Value::Sort { name, level } => {
                b.push_str(name);
                if *name == "Type" {
                    let _ = write!(b, "{level}");
                }
            }
            Value::Lit(s) => b.push_str(s),
            Value::Unit => b.push_str("()"),
            Value::Proof => b.push_str("proof"),
            Value::Refine { base, pred_key } => {
                b.push('{');
                self.quote_to(b, base, lvl);
                b.push('|');
                b.push_str(pred_key);
                b.push('}');
            }
            Value::TyCon { name, args } => {
                b.push_str("T:");
                b.push_str(name);
                self.quote_args(b, args, lvl);
            }
            Value::Ctor { name, args } => {
                if let Some(inner) = self.eta_contract(name, args, lvl) {
                    self.quote_to(b, &inner, lvl);
                    return;
                }
                b.push_str("C:");
                b.push_str(name);
                self.quote_args(b, args, lvl);
            }
            Value::Pair(args) => {
                b.push_str("pair");
                self.quote_args(b, args, lvl);
            }
            Value::Inl(a) => {
                b.push_str("inl(");
                self.quote_to(b, a, lvl);
                b.push(')');
            }
            Value::Inr(a) => {
                b.push_str("inr(");
                self.quote_to(b, a, lvl);
                b.push(')');
            }
            Value::Misc { key, args } => {
                b.push_str("M:");
                b.push_str(key);
                self.quote_args(b, args, lvl);
            }
            Value::Prim { name, args } => {
                if let Some(p) = self.poly(v, lvl) {
                    b.push('#');
                    b.push_str(&p.to_string());
                    return;
                }
                b.push_str("P:");
                b.push_str(name);
                self.quote_args(b, args, lvl);
            }
            Value::Neu {
                name,
                level,
                head,
                spine,
            } => {
                if *level >= 0 {
                    let _ = write!(b, "${level}");
                } else if *level == -1 {
                    b.push('@');
                    b.push_str(name);
                } else if let Some(h) = head {
                    self.quote_to(b, h, lvl);
                }
                for el in spine {
                    match el {
                        Elim::App(arg) => {
                            b.push_str(" (");
                            self.quote_to(b, arg, lvl);
                            b.push(')');
                        }
                        Elim::Proj(idx) => {
                            let _ = write!(b, ".{idx}");
                        }
                        Elim::If { term, env } => {
                            b.push_str(" ?(");
                            let t1 = self.eval(&term.args[1], env);
                            self.quote_to(b, &t1, lvl);
                            b.push_str(")(");
                            let t2 = self.eval(&term.args[2], env);
                            self.quote_to(b, &t2, lvl);
                            b.push(')');
                        }
                        Elim::Match { term, env } => {
                            b.push_str(" match{");
                            for c in &term.cases {
                                let names = pattern_order(c.pattern.as_ref());
                                let mut inner = env.clone();
                                for (i, n) in names.iter().enumerate() {
                                    inner = venv_extend(
                                        inner,
                                        n.clone(),
                                        neutral_var(lvl + i as i32, ""),
                                    );
                                }
                                b.push_str(&pattern_shape(c.pattern.as_ref()));
                                b.push_str("=>");
                                if let Some(body) = c.body.as_deref() {
                                    let bv = self.eval(body, &inner);
                                    self.quote_to(b, &bv, lvl + names.len() as i32);
                                }
                                b.push(';');
                            }
                            b.push('}');
                        }
                    }
                }
            }
        }
    }

    fn quote_args(&mut self, b: &mut String, args: &[Value], lvl: i32) {
        b.push('(');
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                b.push(',');
            }
            self.quote_to(b, a, lvl);
        }
        b.push(')');
    }

    /// Structure-η: `S.mk p... (S.f₁ p... x) ... (S.fₙ p... x)` contracts to `x`.
    fn eta_contract(&mut self, ctor_name: &str, args: &[Value], lvl: i32) -> Option<Value> {
        let info = self.env().ctor_data(ctor_name)?;
        if !info.structure {
            return None;
        }
        let ci = self.env().ctor_info.get(ctor_name)?;
        let np = ci.params.len();
        if ci.fields.is_empty() || args.len() != np + ci.fields.len() {
            return None;
        }
        let mut inner: Option<Value> = None;
        let mut inner_key = String::new();
        for (i, f) in ci.fields.iter().enumerate() {
            let Value::Neu {
                name,
                level: -1,
                spine,
                ..
            } = &args[np + i]
            else {
                return None;
            };
            if *name != format!("{}.{}", info.name, f.name) || spine.len() != np + 1 {
                return None;
            }
            for (j, el) in spine.iter().enumerate() {
                let Elim::App(a) = el else { return None };
                if j < np && self.quote(a, lvl) != self.quote(&args[j], lvl) {
                    return None;
                }
            }
            let Elim::App(x) = &spine[np] else {
                return None;
            };
            let xk = self.quote(x, lvl);
            if inner.is_none() {
                inner = Some(x.clone());
                inner_key = xk;
            } else if xk != inner_key {
                return None;
            }
        }
        inner
    }

    fn poly(&mut self, v: &Value, lvl: i32) -> Option<LinExpr> {
        match v {
            Value::Lit(s) => s.strip_prefix("int:")?.parse::<i64>().ok().map(lin_const),
            Value::Prim { name, args }
                if args.len() == 2 && matches!(name.as_str(), "+" | "-" | "*") =>
            {
                let mut a = self.poly(&args[0], lvl)?;
                let b = self.poly(&args[1], lvl)?;
                match name.as_str() {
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
            Value::Neu { .. } => Some(lin_atom(&format!("({})", self.quote(v, lvl)))),
            _ => None,
        }
    }

    fn conv(&mut self, a: &Value, b: &Value, lvl: i32) -> bool {
        if matches!(a, Value::Lam { .. }) || matches!(b, Value::Lam { .. }) {
            let dom = match (a, b) {
                (Value::Lam { dom, .. }, _) => dom.as_deref(),
                (_, Value::Lam { dom, .. }) => dom.as_deref(),
                _ => None,
            };
            let x = if self.sprop_value(dom) {
                Value::Proof
            } else {
                neutral_var(lvl, "")
            };
            let fa = self.apply(a.clone(), x.clone());
            let fb = self.apply(b.clone(), x);
            return self.conv(&fa, &fb, lvl + 1);
        }
        if matches!(a, Value::Proof) || matches!(b, Value::Proof) {
            return matches!((a, b), (Value::Proof, Value::Proof));
        }
        self.quote(a, lvl) == self.quote(b, lvl)
    }

    fn read_type(&mut self, v: &Value) -> Option<Term> {
        match v {
            Value::TyCon { name, args } => {
                let mut out = if name == "+" {
                    Term {
                        kind: TermKind::Sum,
                        ..Term::default()
                    }
                } else {
                    Term {
                        kind: TermKind::Con,
                        name: name.clone(),
                        ..Term::default()
                    }
                };
                for a in args {
                    out.args.push(self.read_term(a)?);
                }
                Some(out)
            }
            Value::Sort { name, level } => Some(match *name {
                "Prop" => Term {
                    kind: TermKind::Prop,
                    ..Term::default()
                },
                "SProp" => Term {
                    kind: TermKind::SProp,
                    ..Term::default()
                },
                _ => Term {
                    kind: TermKind::Type,
                    universe: *level,
                    ..Term::default()
                },
            }),
            Value::Pi {
                dom,
                clo,
                mult,
                implicit,
                effect,
                ..
            } => {
                let dom_t = dom.as_deref().and_then(|d| self.read_term(d))?;
                let bname = if clo.name.is_empty() {
                    "_".to_string()
                } else {
                    clo.name.clone()
                };
                let inner = venv_extend(clo.env.clone(), clo.name.clone(), neutral_var(-1, &bname));
                let body_v = self.eval(&clo.body, &inner);
                let body_t = self.read_term(&body_v)?;
                let mut b = Binding::new(bname, *mult, dom_t);
                b.implicit = *implicit;
                Some(Term {
                    kind: TermKind::Pi,
                    binds: vec![b],
                    args: vec![body_t],
                    effect: effect.clone(),
                    ..Term::default()
                })
            }
            Value::Sigma {
                dom,
                clo,
                mult,
                implicit,
            } => {
                let dom_t = dom.as_deref().and_then(|d| self.read_term(d))?;
                let bname = if clo.name.is_empty() {
                    "_".to_string()
                } else {
                    clo.name.clone()
                };
                let inner = venv_extend(clo.env.clone(), clo.name.clone(), neutral_var(-1, &bname));
                let body_v = self.eval(&clo.body, &inner);
                let body_t = self.read_term(&body_v)?;
                let mut b = Binding::new(bname, *mult, dom_t);
                b.implicit = *implicit;
                Some(Term {
                    kind: TermKind::Sigma,
                    binds: vec![b],
                    args: vec![body_t],
                    ..Term::default()
                })
            }
            _ => None,
        }
    }

    fn read_term(&mut self, v: &Value) -> Option<Term> {
        match v {
            Value::TyCon { .. }
            | Value::Sort { .. }
            | Value::Pi { .. }
            | Value::Sigma { .. } => self.read_type(v),
            Value::Lit(s) => {
                let (kind_name, text) = s.split_once(':')?;
                let value = if kind_name == "int" {
                    text.parse::<i64>().unwrap_or(0) as u64
                } else {
                    0
                };
                Some(Term {
                    kind: TermKind::Lit,
                    name: kind_name.to_string(),
                    text: text.to_string(),
                    value,
                    ..Term::default()
                })
            }
            Value::Ctor { name, args } => {
                if args.is_empty() {
                    return Some(Term {
                        kind: TermKind::Var,
                        name: name.clone(),
                        ..Term::default()
                    });
                }
                let mut out = vec![Term {
                    kind: TermKind::Var,
                    name: name.clone(),
                    ..Term::default()
                }];
                for a in args {
                    out.push(self.read_term(a)?);
                }
                Some(Term {
                    kind: TermKind::App,
                    args: out,
                    ..Term::default()
                })
            }
            Value::Prim { name, args } => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.read_term(a)?);
                }
                Some(Term {
                    kind: TermKind::Prim,
                    name: name.clone(),
                    args: out,
                    ..Term::default()
                })
            }
            Value::Unit => Some(Term {
                kind: TermKind::Unit,
                ..Term::default()
            }),
            Value::Neu {
                name, level, spine, ..
            } if spine.is_empty() => {
                if *level >= 0 {
                    let b = self.ctx.locals.get(*level as usize)?;
                    Some(Term {
                        kind: TermKind::Var,
                        name: b.name.clone(),
                        ..Term::default()
                    })
                } else if *level == -1 {
                    Some(Term {
                        kind: TermKind::Var,
                        name: name.clone(),
                        ..Term::default()
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn literal_value(t: &Term) -> Value {
    match t.name.as_str() {
        "bool" => Value::Lit(format!("bool:{}", t.text)),
        "string" => Value::Lit(format!("string:{}", t.text)),
        "char" => Value::Lit(format!("int:{}", t.value)),
        "float" => Value::Lit(format!("float:{}", t.text)),
        _ => {
            if let Ok(n) = parse_num(&t.text) {
                Value::Lit(format!("int:{n}"))
            } else {
                Value::Lit(format!("int:{}", t.value))
            }
        }
    }
}

fn prim_value(op: &str, args: Vec<Value>) -> Value {
    if args.len() == 2
        && let (Value::Lit(sa), Value::Lit(sb)) = (&args[0], &args[1])
        && let (Some(ra), Some(rb)) = (sa.strip_prefix("int:"), sb.strip_prefix("int:"))
        && let (Ok(a), Ok(b)) = (ra.parse::<i64>(), rb.parse::<i64>())
    {
        match op {
            "+" => {
                if let Some(n) = a.checked_add(b) {
                    return Value::Lit(format!("int:{n}"));
                }
            }
            "-" => {
                if let Some(n) = a.checked_sub(b) {
                    return Value::Lit(format!("int:{n}"));
                }
            }
            "*" => {
                if let Some(n) = a.checked_mul(b) {
                    return Value::Lit(format!("int:{n}"));
                }
            }
            "=" | "==" | "≡" => return Value::Lit(format!("bool:{}", a == b)),
            "≠" | "!=" => return Value::Lit(format!("bool:{}", a != b)),
            "<" => return Value::Lit(format!("bool:{}", a < b)),
            "≤" | "<=" => return Value::Lit(format!("bool:{}", a <= b)),
            ">" => return Value::Lit(format!("bool:{}", a > b)),
            "≥" | ">=" => return Value::Lit(format!("bool:{}", a >= b)),
            _ => {}
        }
    }
    Value::Prim {
        name: op.to_string(),
        args,
    }
}

/// Fast path for first-order terms before allocating an NbE evaluator.
fn simple_def_eq(a: &Term, b: &Term) -> Option<bool> {
    if a.kind != b.kind {
        return None;
    }
    match a.kind {
        TermKind::Var if a.name == b.name => Some(true),
        TermKind::Lit => {
            let (Value::Lit(va), Value::Lit(vb)) = (literal_value(a), literal_value(b)) else {
                return None;
            };
            Some(va == vb)
        }
        TermKind::Type => Some(a.universe == b.universe),
        TermKind::Prop | TermKind::SProp => Some(true),
        TermKind::Con | TermKind::Prod if a.args.len() == b.args.len() => {
            let mut eq = a.kind == TermKind::Prod || a.name == b.name;
            for (x, y) in a.args.iter().zip(&b.args) {
                eq &= simple_def_eq(x, y)?;
            }
            Some(eq)
        }
        _ => None,
    }
}

/// Decides definitional equality `Γ ⊢ a ≡ b` via NbE.
pub fn def_eq_in(ctx: &Ctx<'_>, a: &Term, b: &Term) -> bool {
    if let Some(eq) = simple_def_eq(a, b) {
        return eq;
    }
    let mut ev = Evaluator::new(ctx);
    let lvl = ctx.locals.len() as i32;
    let va = ev.eval(a, &None);
    let vb = ev.eval(b, &None);
    ev.conv(&va, &vb, lvl)
}

/// Normalizes a type to weak head normal form for bidirectional checking.
pub fn whnf_type(ctx: &Ctx<'_>, t: &Term) -> Term {
    let base = type_base(t);
    if matches!(
        base.kind,
        TermKind::Var
            | TermKind::App
            | TermKind::Let
            | TermKind::If
            | TermKind::Match
            | TermKind::Proj
    ) {
        let mut ev = Evaluator::new(ctx);
        let v = ev.eval(base, &None);
        if let Some(r) = ev.read_type(&v) {
            return r;
        }
    }
    base.clone()
}
