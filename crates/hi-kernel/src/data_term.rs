//! Inductive families (positivity, nested inductives, joint recursors),
//! recursion-group termination verification (structural + linear/lex metrics),
//! capabilities / MMIO / FFI ABI checks, session type protocol & fidelity checks,
//! representation hints (`sentinel`, `packed`, `unboxed`), and algebraic laws.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};

use crate::ast::{
    ALL_RIGHTS, Binding, C_FUNCTION_BUILTIN, Case, CompOp, DIV_UNCHECKED, Decl, FFI_LABEL, Formula,
    KernelError, LinExpr, MMIO_RESOURCE, ModuleData, PRIM_ADD_WRAP, PRIM_SUB_WRAP,
    PatternKind, ProofKind, RIGHT_EXEC, RIGHT_READ, RIGHT_WRITE, Term, TermKind, alpha_equal,
    array_call, array_elem, cap_string, ctor_signature, is_int_type, is_nat_type, is_session_type,
    mentions, mentions_free, mmio_builtin, pattern_names, rename_pat_var, rights_string,
    subst_free_name, subst_term, type_base, type_sort, unit_type, unwrap_computation, var_term,
    visit_terms,
};
use crate::formula::{
    WRAP_MODULUS, add_lin_checked, atom_f, canon_text, conj, disj, is_const_lin, lin_atom,
    lin_const, mul_lin, negate_formula, negate_lin, parse_formula, parse_num, range_facts,
    subst_formula, wrap_modulus_fact,
};
use crate::nbe::def_eq_in;
use crate::proofcheck::{PCtx, ProofEnv, decl_context};
use crate::typecheck::{bind_let, check_type, elim_sort, infer, infer_sort, pattern_context, sort_of_sort};
use crate::vcgen::{inst_preds, preds_of};
use crate::{Ctx, KEnv, Oracle};

// ---------------------------------------------------------------------------
// Inductive Families, Strict Positivity, Nested Inductives & Joint Recursors
// ---------------------------------------------------------------------------

const MAX_NESTING: usize = 16;
const MAX_AUX_MEMBERS: usize = 64;

#[derive(Debug, Clone)]
pub struct DataInfo {
    pub name: String,
    pub tele: Vec<Binding>,
    pub params: Vec<usize>,
    pub indices: Vec<usize>,
    pub sort: Term,
    pub ctors: Vec<String>,
    pub order: usize,
    pub structure: bool,
    pub class: bool,
    pub laws: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CtorInfo {
    pub name: String,
    pub data_name: String,
    pub params: Vec<Binding>,
    pub locals: Vec<Binding>,
    pub fields: Vec<Binding>,
    pub result: Term,
}

pub fn split_recursor(name: &str) -> Option<(&str, Option<usize>)> {
    if let Some(fam) = name.strip_suffix(".rec") {
        if fam.is_empty() {
            return None;
        }
        return Some((fam, None));
    }
    let (fam, rest) = name.rsplit_once(".rec_")?;
    if fam.is_empty() {
        return None;
    }
    let idx: usize = rest.parse().ok()?;
    if idx < 1 || idx.to_string() != rest {
        return None;
    }
    Some((fam, Some(idx)))
}

pub fn data_info_of(
    d: &Decl,
    order: usize,
) -> Result<(DataInfo, DetHashMap<String, CtorInfo>), KernelError> {
    let structure = d.has_modifier("structure") || d.has_modifier("class");
    let class = d.has_modifier("class");
    let laws = if class {
        d.fields.iter().map(|f| f.name.clone()).collect()
    } else {
        Vec::new()
    };
    let sort = d
        .result
        .as_deref()
        .cloned()
        .unwrap_or_else(|| type_sort(0));
    let mut info = DataInfo {
        name: d.name.clone(),
        tele: d.params.clone(),
        params: Vec::new(),
        indices: Vec::new(),
        sort,
        ctors: Vec::new(),
        order,
        structure,
        class,
        laws,
    };
    let mut raws = Vec::with_capacity(d.ctors.len());
    let mut ctors = det_map();
    for c in &d.ctors {
        info.ctors.push(c.name.clone());
        let mut ci = CtorInfo {
            name: c.name.clone(),
            data_name: d.name.clone(),
            params: Vec::new(),
            locals: Vec::new(),
            fields: Vec::new(),
            result: Term::default(),
        };
        let mut cur = c.ty.as_deref().cloned().unwrap_or_default();
        while cur.kind == TermKind::Pi && cur.binds.len() == 1 && cur.binds[0].implicit {
            let b = cur.binds[0].clone();
            if ci.params.len() < d.params.len()
                && d.params.iter().any(|p| p.name == b.name)
                && ci.locals.is_empty()
            {
                ci.params.push(b);
            } else {
                ci.locals.push(b);
            }
            cur = cur.args.into_iter().next().unwrap_or_default();
        }
        while cur.kind == TermKind::Pi && !cur.binds.is_empty() && !cur.args.is_empty() {
            ci.fields.extend(cur.binds);
            cur = cur.args.into_iter().next().unwrap_or_default();
        }
        if cur.kind != TermKind::Con || cur.name != d.name || cur.args.len() != d.params.len() {
            return Err(KernelError::type_err(
                c.span,
                format!(
                    "constructor {} must build {} applied to its {} telescope arguments, not {cur}",
                    c.name,
                    d.name,
                    d.params.len()
                ),
            ));
        }
        ci.result = cur.clone();
        raws.push(cur);
        ctors.insert(c.name.clone(), ci);
    }
    if d.ctors.is_empty() {
        info.params = (0..d.params.len()).collect();
    } else {
        for (i, b) in d.params.iter().enumerate() {
            let is_param = raws.iter().all(|r| {
                r.kind == TermKind::Con
                    && i < r.args.len()
                    && r.args[i].kind == TermKind::Var
                    && r.args[i].name == b.name
            });
            if is_param {
                info.params.push(i);
            } else {
                info.indices.push(i);
            }
        }
    }
    for c in &d.ctors {
        let ci = ctors.get_mut(&c.name).unwrap();
        let all: Vec<Binding> = ci
            .params
            .drain(..)
            .chain(ci.locals.drain(..))
            .collect();
        for b in all {
            if ci.params.len() < info.params.len()
                && b.name == d.params[info.params[ci.params.len()]].name
            {
                ci.params.push(b);
            } else {
                ci.locals.push(b);
            }
        }
        if ci.params.len() != info.params.len() {
            return Err(KernelError::type_err(
                c.span,
                format!(
                    "constructor {} does not abstract {}'s parameters",
                    c.name, d.name
                ),
            ));
        }
    }
    Ok((info, ctors))
}

pub fn data_type_of(info: &DataInfo) -> Term {
    let mut ty = info.sort.clone();
    for b in info.tele.iter().rev() {
        let mut nb = b.clone();
        nb.implicit = false;
        ty = Term {
            kind: TermKind::Pi,
            binds: vec![nb],
            args: vec![ty],
            ty: Some(Box::new(type_sort(0))),
            ..Term::default()
        };
    }
    ty
}

/// Generates the dependent eliminator type `D.rec` for family `info` (including
/// joint mutual motives/minors and nested auxiliary members).
pub fn recursor_type(ctx: &Ctx<'_>, info: &DataInfo) -> Term {
    let mut block = data_block(ctx.env, &info.name);
    if block.is_empty() || block.iter().any(|m| same_parameters(info, m).is_err()) {
        block = vec![info];
    }
    let layout = rec_layout_of(ctx, info, &block);
    let target = layout.member(info).unwrap_or(0);
    layout.recursor_type(target)
}

/// Computes all recursor global entries (`D.rec` and nested auxiliary `D.rec_j`)
/// for every data family registered in `ctx.env`.
pub(crate) fn all_recursor_entries(ctx: &Ctx<'_>) -> Vec<(String, Term)> {
    let mut names: Vec<&String> = ctx.env.data.keys().collect();
    names.sort();
    let mut entries = Vec::new();
    for name in names {
        let info = &ctx.env.data[name];
        let mut block = data_block(ctx.env, name);
        if block.is_empty() || block.iter().any(|m| same_parameters(info, m).is_err()) {
            block = vec![info];
        }
        let layout = rec_layout_of(ctx, info, &block);
        let Some(target) = layout.member(info) else {
            continue;
        };
        entries.push((format!("{name}.rec"), layout.recursor_type(target)));
        if target == 0 {
            for j in layout.block..layout.members.len() {
                entries.push((layout.members[j].rec.clone(), layout.recursor_type(j)));
            }
        }
    }
    entries
}

/// Telescope of a constructor's argument binders and result, supporting
/// capture-avoiding renaming and simultaneous parameter instantiation.
struct Telescope {
    binds: Vec<Binding>,
    result: Option<Term>,
}

impl Telescope {
    fn new(binds: Vec<Binding>, result: Option<Term>) -> Self {
        Self { binds, result }
    }

    fn replace(&mut self, from: usize, old: &str, to: &Term) {
        for j in from..self.binds.len() {
            if let Some(ty) = self.binds[j].ty.as_deref() {
                self.binds[j].ty = Some(Box::new(subst_term(ty, old, to)));
            }
            if self.binds[j].name == old {
                return;
            }
        }
        if let Some(ref res) = self.result {
            self.result = Some(subst_term(res, old, to));
        }
    }

    fn rename(&mut self, i: usize, name: String) {
        let old = self.binds[i].name.clone();
        self.binds[i].name = name.clone();
        if !old.is_empty() && old != "_" {
            self.replace(i + 1, &old, &var_term(&name));
        }
    }

    fn instantiate(&mut self, params: &[String], args: &[Term]) {
        for (j, p) in params.iter().enumerate() {
            self.replace(0, p, &var_term(format!("$p{j}")));
        }
        for (j, arg) in args.iter().enumerate() {
            self.replace(0, &format!("$p{j}"), arg);
        }
    }
}

fn field_name(b: &Binding, idx: usize) -> String {
    if b.name.is_empty() || b.name == "_" {
        format!("$f{idx}")
    } else {
        b.name.clone()
    }
}

fn param_args(info: &DataInfo, t: &Term) -> Vec<Term> {
    info.params.iter().map(|&i| t.args[i].clone()).collect()
}

fn index_args(info: &DataInfo, t: &Term) -> Vec<Term> {
    info.indices.iter().map(|&i| t.args[i].clone()).collect()
}

fn nested_same(a_name: &str, a_args: &[Term], b_name: &str, b_args: &[Term]) -> bool {
    a_name == b_name
        && a_args.len() == b_args.len()
        && a_args.iter().zip(b_args).all(|(x, y)| alpha_equal(x, y))
}

fn inst_ctor(
    ci: &CtorInfo,
    args: &[Term],
    fresh: &mut dyn FnMut() -> String,
) -> (Vec<Binding>, Vec<Binding>, Term) {
    let nl = ci.locals.len();
    let mut binds = Vec::with_capacity(nl + ci.fields.len());
    binds.extend(ci.locals.iter().cloned());
    binds.extend(ci.fields.iter().cloned());
    let mut tl = Telescope::new(binds, Some(ci.result.clone()));
    for i in 0..tl.binds.len() {
        let name = fresh();
        tl.rename(i, name);
    }
    let params: Vec<String> = ci.params.iter().map(|b| b.name.clone()).collect();
    tl.instantiate(&params, args);
    let fields = tl.binds.split_off(nl);
    (tl.binds, fields, tl.result.unwrap_or_default())
}

fn inst_indices(
    info: &DataInfo,
    args: &[Term],
    name_fn: &mut dyn FnMut(usize) -> String,
) -> Vec<Binding> {
    let binds: Vec<Binding> = info.indices.iter().map(|&i| info.tele[i].clone()).collect();
    let mut tl = Telescope::new(binds, None);
    for i in 0..tl.binds.len() {
        let name = name_fn(i);
        tl.rename(i, name);
    }
    let params: Vec<String> = info.params.iter().map(|&i| info.tele[i].name.clone()).collect();
    tl.instantiate(&params, args);
    for b in &mut tl.binds {
        b.implicit = false;
    }
    tl.binds
}

/// Induction hypothesis for one recursive field of a constructor in a joint/nested recursor.
#[derive(Debug, Clone)]
pub(crate) struct RecIh {
    pub field: usize,
    pub member: usize,
    pub index: Vec<Term>,
}

/// Instantiated constructor within a joint/nested recursor layout.
#[derive(Debug, Clone)]
pub(crate) struct RecCtor {
    pub ctor_name: String,
    pub ctor_params_len: usize,
    pub locals: Vec<Binding>,
    pub fields: Vec<Binding>,
    pub result: Term,
    pub ihs: Vec<RecIh>,
}

/// One member (declared family or nested auxiliary container instance) of a recursor block.
#[derive(Debug, Clone)]
pub(crate) struct RecMember {
    pub data_name: String,
    pub data_tele_len: usize,
    pub data_params: Vec<usize>,
    pub data_indices: Vec<usize>,
    pub args: Option<Vec<Term>>,
    pub indices: Vec<Binding>,
    pub sort: Term,
    pub ctors: Vec<RecCtor>,
    pub first: usize,
    pub rec: String,
}

/// Complete joint/nested recursor layout (ported from Go `HEAD:internal/core/nested.go`).
#[derive(Debug, Clone)]
pub(crate) struct RecLayout {
    pub info_tele: Vec<Binding>,
    pub info_params: Vec<usize>,
    pub params: Vec<String>,
    pub members: Vec<RecMember>,
    pub block: usize,
    pub nctors: usize,
}

pub(crate) fn rec_layout_of(ctx: &Ctx<'_>, info: &DataInfo, block: &[&DataInfo]) -> RecLayout {
    let params: Vec<String> = info
        .params
        .iter()
        .map(|&i| info.tele[i].name.clone())
        .collect();
    let vars: Vec<Term> = params.iter().map(var_term).collect();
    let mut fresh_n = 0usize;
    let mut fresh = || -> String {
        fresh_n += 1;
        format!("$v{fresh_n}")
    };
    let clash = |m: &DataInfo, tl: &mut Telescope, fresh: &mut dyn FnMut() -> String| {
        if m.name == info.name {
            return;
        }
        for i in 0..tl.binds.len() {
            if params.iter().any(|p| p == &tl.binds[i].name) {
                let n = fresh();
                tl.rename(i, n);
            }
        }
    };

    let mut layout = RecLayout {
        info_tele: info.tele.clone(),
        info_params: info.params.clone(),
        params: params.clone(),
        members: Vec::new(),
        block: block.len(),
        nctors: 0,
    };

    for &m in block {
        let mut mem = RecMember {
            data_name: m.name.clone(),
            data_tele_len: m.tele.len(),
            data_params: m.params.clone(),
            data_indices: m.indices.clone(),
            args: None,
            indices: Vec::new(),
            sort: elim_sort(ctx, m),
            ctors: Vec::new(),
            first: 0,
            rec: format!("{}.rec", m.name),
        };
        let mp: Vec<String> = m.params.iter().map(|&i| m.tele[i].name.clone()).collect();
        let ib: Vec<Binding> = m.indices.iter().map(|&i| m.tele[i].clone()).collect();
        let mut tl = Telescope::new(ib, None);
        clash(m, &mut tl, &mut fresh);
        if mp.len() == vars.len() {
            tl.instantiate(&mp, &vars);
        }
        mem.indices = tl.binds;
        for cn in &m.ctors {
            let Some(ci) = ctx.env.ctor_info.get(cn) else {
                continue;
            };
            if ci.params.len() != vars.len() {
                continue;
            }
            let nl = ci.locals.len();
            let mut binds = Vec::with_capacity(nl + ci.fields.len());
            binds.extend(ci.locals.iter().cloned());
            binds.extend(ci.fields.iter().cloned());
            let mut tl = Telescope::new(binds, Some(ci.result.clone()));
            for (i, f) in ci.fields.iter().enumerate() {
                tl.rename(nl + i, field_name(f, i));
            }
            clash(m, &mut tl, &mut fresh);
            let cp: Vec<String> = ci.params.iter().map(|b| b.name.clone()).collect();
            tl.instantiate(&cp, &vars);
            let fields = tl.binds.split_off(nl);
            mem.ctors.push(RecCtor {
                ctor_name: ci.name.clone(),
                ctor_params_len: ci.params.len(),
                locals: tl.binds,
                fields,
                result: tl.result.unwrap_or_default(),
                ihs: Vec::new(),
            });
        }
        layout.members.push(mem);
    }

    // Discover recursive fields and nested auxiliary members via worklist loop.
    let mut j = 0usize;
    while j < layout.members.len() {
        let ctor_count = layout.members[j].ctors.len();
        for c_idx in 0..ctor_count {
            let mut bound = det_set();
            for b in layout.members[j].ctors[c_idx]
                .locals
                .iter()
                .chain(&layout.members[j].ctors[c_idx].fields)
            {
                bound.insert(b.name.clone());
            }
            let field_tys: Vec<Option<Term>> = layout.members[j].ctors[c_idx]
                .fields
                .iter()
                .map(|f| f.ty.as_deref().cloned())
                .collect();
            let mut ihs = Vec::new();
            for (i, fty) in field_tys.iter().enumerate() {
                if let Some(ft) = fty
                    && let Some((target_mem, idx_terms)) =
                        layout.classify_recursive(ctx, ft, &bound, j, &mut fresh)
                {
                    ihs.push(RecIh {
                        field: i,
                        member: target_mem,
                        index: idx_terms,
                    });
                }
            }
            layout.members[j].ctors[c_idx].ihs = ihs;
        }
        j += 1;
    }

    let mut total = 0usize;
    for m in &mut layout.members {
        m.first = total;
        total += m.ctors.len();
    }
    layout.nctors = total;
    layout
}

impl RecLayout {
    fn mentions_block(&self, t: &Term) -> bool {
        (0..self.block).any(|j| mentions(t, &self.members[j].data_name))
    }

    fn classify_recursive(
        &mut self,
        ctx: &Ctx<'_>,
        t: &Term,
        bound: &DetHashSet<String>,
        owner: usize,
        fresh: &mut dyn FnMut() -> String,
    ) -> Option<(usize, Vec<Term>)> {
        let r = type_base(t);
        if r.kind != TermKind::Con {
            return None;
        }
        for j in 0..self.block {
            let m = &self.members[j];
            if m.data_name != r.name {
                continue;
            }
            if r.args.len() != m.data_tele_len {
                return None;
            }
            for (q, &pos) in m.data_params.iter().enumerate() {
                let a = &r.args[pos];
                if a.kind != TermKind::Var || a.name != self.params[q] || bound.contains(&a.name) {
                    return None;
                }
            }
            let idx: Vec<Term> = m.data_indices.iter().map(|&i| r.args[i].clone()).collect();
            return Some((j, idx));
        }
        let f = ctx.env.data.get(&r.name)?;
        if r.args.len() != f.tele.len() {
            return None;
        }
        let args = param_args(f, r);
        let mut nested = false;
        for a in &args {
            if mentions_free(a, bound) {
                return None;
            }
            nested |= self.mentions_block(a);
        }
        if !nested {
            return None;
        }
        for &i in &f.indices {
            if self.mentions_block(&r.args[i]) {
                return None;
            }
        }
        for (j, mem) in self.members.iter().enumerate().skip(self.block) {
            if let Some(ref margs) = mem.args
                && nested_same(&mem.data_name, margs, &f.name, &args)
            {
                return Some((j, index_args(f, r)));
            }
        }
        if self.members.len() - self.block >= MAX_AUX_MEMBERS {
            return None;
        }
        let aux_num = self.members.len() - self.block + 1;
        let rec_name = format!("{}.rec_{aux_num}", self.members[0].data_name);
        let owner_sort = self.members[owner].sort.clone();
        let indices = inst_indices(f, &args, &mut |_| fresh());
        let mut ctors = Vec::new();
        for cn in &f.ctors {
            let Some(ci) = ctx.env.ctor_info.get(cn) else {
                continue;
            };
            if ci.params.len() != args.len() {
                continue;
            }
            let (locals, fields, result) = inst_ctor(ci, &args, fresh);
            ctors.push(RecCtor {
                ctor_name: ci.name.clone(),
                ctor_params_len: ci.params.len(),
                locals,
                fields,
                result,
                ihs: Vec::new(),
            });
        }
        self.members.push(RecMember {
            data_name: f.name.clone(),
            data_tele_len: f.tele.len(),
            data_params: f.params.clone(),
            data_indices: f.indices.clone(),
            args: Some(args),
            indices,
            sort: owner_sort,
            ctors,
            first: 0,
            rec: rec_name,
        });
        Some((self.members.len() - 1, index_args(f, r)))
    }

    pub(crate) fn member(&self, info: &DataInfo) -> Option<usize> {
        (0..self.block).find(|&j| self.members[j].data_name == info.name)
    }

    fn family(&self, m: &RecMember, index: &[Term]) -> Term {
        let mut args = vec![Term::default(); m.data_tele_len];
        for (q, &pos) in m.data_params.iter().enumerate() {
            args[pos] = if let Some(ref margs) = m.args {
                margs[q].clone()
            } else {
                var_term(&self.params[q])
            };
        }
        for (j, &pos) in m.data_indices.iter().enumerate() {
            args[pos] = index[j].clone();
        }
        Term {
            kind: TermKind::Con,
            name: m.data_name.clone(),
            args,
            ..Term::default()
        }
    }

    fn motive(&self, j: usize) -> String {
        if self.members.len() == 1 {
            "$motive".to_string()
        } else {
            format!("$motive{j}")
        }
    }

    pub(crate) fn recursor_type(&self, target: usize) -> Term {
        let pi = |b: Binding, body: Term| -> Term {
            Term {
                kind: TermKind::Pi,
                binds: vec![b],
                args: vec![body],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            }
        };
        let app = |f: Term, mut args: Vec<Term>| -> Term {
            if args.is_empty() {
                f
            } else {
                let mut all = Vec::with_capacity(args.len() + 1);
                all.push(f);
                all.append(&mut args);
                Term {
                    kind: TermKind::App,
                    args: all,
                    ..Term::default()
                }
            }
        };
        let index_vars = |m: &RecMember| -> Vec<Term> {
            m.indices.iter().map(|b| var_term(&b.name)).collect()
        };

        let t = &self.members[target];
        let mut res_args = index_vars(t);
        res_args.push(var_term("$x"));
        let mut ty = pi(
            Binding::new("$x", Mult::Unrestricted, self.family(t, &index_vars(t))),
            app(var_term(self.motive(target)), res_args),
        );
        for b in t.indices.iter().rev() {
            let mut nb = b.clone();
            nb.implicit = true;
            ty = pi(nb, ty);
        }
        for j in (0..self.members.len()).rev() {
            let m = &self.members[j];
            for (c_idx, c) in m.ctors.iter().enumerate().rev() {
                ty = pi(
                    Binding::new(
                        format!("$minor{}", m.first + c_idx),
                        Mult::Unrestricted,
                        self.minor_premise(j, c),
                    ),
                    ty,
                );
            }
        }
        for j in (0..self.members.len()).rev() {
            let m = &self.members[j];
            let mut motive_ty = pi(
                Binding::new("$x", Mult::Unrestricted, self.family(m, &index_vars(m))),
                m.sort.clone(),
            );
            for b in m.indices.iter().rev() {
                let mut nb = b.clone();
                nb.implicit = false;
                motive_ty = pi(nb, motive_ty);
            }
            ty = pi(
                Binding::new(self.motive(j), Mult::Unrestricted, motive_ty),
                ty,
            );
        }
        for &p_idx in self.info_params.iter().rev() {
            let mut b = self.info_tele[p_idx].clone();
            b.implicit = true;
            b.mult = Mult::Erased;
            ty = pi(b, ty);
        }
        ty
    }

    fn minor_premise(&self, j: usize, c: &RecCtor) -> Term {
        let pi = |b: Binding, body: Term| -> Term {
            Term {
                kind: TermKind::Pi,
                binds: vec![b],
                args: vec![body],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            }
        };
        let app = |f: Term, mut args: Vec<Term>| -> Term {
            if args.is_empty() {
                f
            } else {
                let mut all = Vec::with_capacity(args.len() + 1);
                all.push(f);
                all.append(&mut args);
                Term {
                    kind: TermKind::App,
                    args: all,
                    ..Term::default()
                }
            }
        };

        let m = &self.members[j];
        let mut ctor_args = Vec::new();
        if let Some(ref margs) = m.args {
            ctor_args.extend(margs.iter().cloned());
        } else {
            for p in &self.params {
                ctor_args.push(var_term(p));
            }
        }
        for b in &c.locals {
            ctor_args.push(var_term(&b.name));
        }
        for f in &c.fields {
            ctor_args.push(var_term(&f.name));
        }
        let mut res_args: Vec<Term> = m
            .data_indices
            .iter()
            .filter_map(|&pos| c.result.args.get(pos).cloned())
            .collect();
        res_args.push(app(var_term(&c.ctor_name), ctor_args));
        let mut body = app(var_term(self.motive(j)), res_args);

        for ih in c.ihs.iter().rev() {
            let mut hyp_args = ih.index.clone();
            hyp_args.push(var_term(&c.fields[ih.field].name));
            let hyp = app(var_term(self.motive(ih.member)), hyp_args);
            body = pi(
                Binding::new(format!("$ih{}", ih.field), Mult::Unrestricted, hyp),
                body,
            );
        }
        for f in c.fields.iter().rev() {
            body = pi(f.clone(), body);
        }
        for l in c.locals.iter().rev() {
            body = pi(l.clone(), body);
        }
        body
    }
}

pub fn data_block<'a>(env: &'a KEnv<'a>, name: &str) -> Vec<&'a DataInfo> {
    let reach = |from: &str| -> DetHashSet<String> {
        let mut seen = det_set();
        seen.insert(from.to_string());
        let mut stack = vec![from.to_string()];
        while let Some(n) = stack.pop() {
            let Some(d) = env.data.get(&n) else { continue };
            for cn in &d.ctors {
                let Some(ci) = env.ctor_info.get(cn) else {
                    continue;
                };
                for other in env.data.keys() {
                    if seen.contains(other) {
                        continue;
                    }
                    if ci
                        .fields
                        .iter()
                        .any(|f| f.ty.as_deref().is_some_and(|ft| mentions(ft, other)))
                    {
                        seen.insert(other.clone());
                        stack.push(other.clone());
                    }
                }
            }
        }
        seen
    };
    let forward = reach(name);
    let mut block: Vec<&DataInfo> = forward
        .iter()
        .filter(|other| other.as_str() == name || reach(other).contains(name))
        .filter_map(|other| env.data.get(other))
        .collect();
    block.sort_by_key(|d| d.order);
    block
}

fn same_parameters(a: &DataInfo, b: &DataInfo) -> Result<(), KernelError> {
    if a.name == b.name {
        return Ok(());
    }
    if a.params.len() != b.params.len() {
        return Err(KernelError::msg(format!(
            "mutually inductive types {} and {} must have the same parameters",
            a.name, b.name
        )));
    }
    for j in 0..a.params.len() {
        let pa = &a.tele[a.params[j]];
        let pb = &b.tele[b.params[j]];
        let (Some(mut ta), Some(tb)) = (pa.ty.as_deref().cloned(), pb.ty.as_deref()) else {
            continue;
        };
        for i in 0..j {
            ta = subst_term(&ta, &a.tele[a.params[i]].name, &var_term(&b.tele[b.params[i]].name));
        }
        if !alpha_equal(&ta, tb) {
            return Err(KernelError::msg(format!(
                "mutually inductive types {} and {} have differing parameter types",
                a.name, b.name
            )));
        }
    }
    Ok(())
}

/// Checks a `data` declaration: well-formed telescope, constructor signatures,
/// strict positivity (including nested inductives & Array), and universe levels.
pub fn check_data(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    let order = ctx.env.data.get(&d.name).map_or(0, |i| i.order);
    let (info, ctors) = data_info_of(d, order)?;
    let mut inner = ctx.clone();
    for b in &d.params {
        let bt = b.ty.as_deref().ok_or_else(|| {
            KernelError::type_err(
                d.span,
                format!("telescope binder {} of {} has no type", b.name, d.name),
            )
        })?;
        check_type(&inner, bt)?;
        inner = inner.bind(b.name.clone(), Some(bt.clone()), Mult::Erased);
    }
    let data_sort = sort_of_sort(&info.sort)
        .map_err(|_| KernelError::type_err(d.span, format!("{}'s type {} is not a universe", d.name, info.sort)))?;
    if info.structure && (d.ctors.len() != 1 || !info.indices.is_empty()) {
        return Err(KernelError::type_err(
            d.span,
            format!(
                "structure {} must have exactly one constructor and no indices",
                d.name
            ),
        ));
    }
    let mut members = det_set();
    members.insert(d.name.clone());
    if ctx.env.data.contains_key(&d.name) {
        for m in data_block(ctx.env, &d.name) {
            members.insert(m.name.clone());
            same_parameters(&info, m).map_err(|e| KernelError::type_err(d.span, e.to_string()))?;
        }
    }
    for c in &d.ctors {
        let ci = &ctors[&c.name];
        let cty = c.ty.as_deref().ok_or_else(|| {
            KernelError::type_err(c.span, format!("constructor {} has no type", c.name))
        })?;
        check_type(ctx, cty).map_err(|e| {
            KernelError::type_err(c.span, format!("constructor {}: {e}", c.name))
        })?;
        for (j, &pos) in info.params.iter().enumerate() {
            let a = &ci.result.args[pos];
            if a.kind != TermKind::Var || a.name != ci.params[j].name {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "constructor {} must leave the parameter {} of {} in place",
                        c.name, info.tele[pos].name, d.name
                    ),
                ));
            }
        }
        let mut ck = ctx.clone();
        for b in ci.params.iter().chain(&ci.locals) {
            ck = ck.bind(b.name.clone(), b.ty.as_deref().cloned(), Mult::Erased);
        }
        let mut pos_chk = Positivity {
            env: ctx.env,
            block: &members,
            open: Vec::new(),
        };
        let mut bound = det_set();
        for b in &ci.locals {
            bound.insert(b.name.clone());
        }
        for f in &ci.fields {
            let ft = f.ty.as_deref().ok_or_else(|| {
                KernelError::type_err(c.span, format!("constructor {} field has no type", c.name))
            })?;
            pos_chk.check_field(ft, &bound).map_err(|e| {
                KernelError::type_err(c.span, format!("constructor {}: {e}", c.name))
            })?;
            if !f.name.is_empty() && f.name != "_" {
                bound.insert(f.name.clone());
            }
            let s = infer_sort(&ck, ft).map_err(|e| {
                KernelError::type_err(c.span, format!("constructor {}: {e}", c.name))
            })?;
            if !data_sort.prop && !s.prop && !s.sprop && s.level > data_sort.level {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "universe inconsistency: constructor {} of {} : {} has a field of type {ft} : Type {}, too large for {}",
                        c.name, d.name, info.sort, s.level, info.sort
                    ),
                ));
            }
            ck = ck.bind(f.name.clone(), Some(ft.clone()), f.mult);
        }
        for &idx in &info.indices {
            if let Some(m) = first_mentioned(&ci.result.args[idx], &members) {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "constructor {}: {m} occurs in an index of {}",
                        c.name, d.name
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn first_mentioned<'a>(t: &Term, names: &'a DetHashSet<String>) -> Option<&'a str> {
    let mut keys: Vec<&str> = names.iter().map(String::as_str).collect();
    keys.sort();
    keys.into_iter().find(|&n| mentions(t, n))
}

struct Positivity<'a> {
    env: &'a KEnv<'a>,
    block: &'a DetHashSet<String>,
    open: Vec<(String, Vec<Term>)>,
}

impl<'a> Positivity<'a> {
    fn check_field(&mut self, t: &Term, bound: &DetHashSet<String>) -> Result<(), String> {
        let b = type_base(t);
        match b.kind {
            TermKind::Pi => {
                let mut inner = bound.clone();
                for bind in &b.binds {
                    if let Some(bt) = bind.ty.as_deref()
                        && let Some(d) = first_mentioned(bt, self.block)
                    {
                        return Err(format!(
                            "{d} occurs negatively (to the left of an arrow) in {b}: the type is not strictly positive"
                        ));
                    }
                    if !bind.name.is_empty() && bind.name != "_" {
                        inner.insert(bind.name.clone());
                    }
                }
                if let Some(cod) = b.args.first() {
                    return self.check_field(cod, &inner);
                }
                Ok(())
            }
            TermKind::Con => {
                if self.block.contains(&b.name) {
                    for a in &b.args {
                        if let Some(d) = first_mentioned(a, self.block) {
                            return Err(format!(
                                "{d} occurs inside the arguments of {} in {b}",
                                b.name
                            ));
                        }
                    }
                    return Ok(());
                }
                if first_mentioned(b, self.block).is_some() {
                    return self.check_nested(b, bound);
                }
                Ok(())
            }
            TermKind::Sigma => {
                let mut inner = bound.clone();
                for bind in &b.binds {
                    if let Some(bt) = bind.ty.as_deref() {
                        self.check_field(bt, &inner)?;
                    }
                    if !bind.name.is_empty() && bind.name != "_" {
                        inner.insert(bind.name.clone());
                    }
                }
                if let Some(cod) = b.args.first() {
                    self.check_field(cod, &inner)?;
                }
                Ok(())
            }
            TermKind::Sum => {
                for a in &b.args {
                    self.check_field(a, bound)?;
                }
                Ok(())
            }
            TermKind::Refine => {
                if let Some(base) = b.args.first() {
                    return self.check_field(base, bound);
                }
                Ok(())
            }
            _ => {
                if let Some(d) = first_mentioned(b, self.block) {
                    return Err(format!(
                        "{d} occurs nested in {b}; only direct, function-codomain and container-parameter occurrences are strictly positive"
                    ));
                }
                Ok(())
            }
        }
    }

    fn check_nested(&mut self, t: &Term, bound: &DetHashSet<String>) -> Result<(), String> {
        for a in &t.args {
            if first_mentioned(a, self.block).is_some() && mentions_free(a, bound) {
                return Err(format!(
                    "the nested occurrence {t} depends on the constructor's own arguments"
                ));
            }
        }
        if t.name == "Array" {
            if t.args.len() != 1 {
                return Err(format!("{t} is not an array type"));
            }
            return self.check_field(&t.args[0], bound);
        }
        let info = self.env.data.get(&t.name).ok_or_else(|| {
            let d = first_mentioned(t, self.block).unwrap_or("type");
            format!("{d} occurs nested in {t}, which is neither an inductive type nor Array")
        })?;
        if t.args.len() != info.tele.len() {
            return Err(format!(
                "{} is applied to {} arguments, not its {}",
                t.name,
                t.args.len(),
                info.tele.len()
            ));
        }
        for &idx in &info.indices {
            if let Some(d) = first_mentioned(&t.args[idx], self.block) {
                return Err(format!(
                    "{d} occurs in the index {} of {} in {t}: a nested occurrence must be at a parameter",
                    info.tele[idx].name, t.name
                ));
            }
        }
        let param_args: Vec<Term> = info.params.iter().map(|&p| t.args[p].clone()).collect();
        if self.open.iter().any(|(n, args)| {
            n == &t.name
                && args.len() == param_args.len()
                && args.iter().zip(&param_args).all(|(a, b)| alpha_equal(a, b))
        }) {
            return Ok(());
        }
        if self.open.len() >= MAX_NESTING {
            return Err(format!(
                "the nested occurrence {t} expands more than {MAX_NESTING} levels deep"
            ));
        }
        self.open.push((t.name.clone(), param_args.clone()));
        let res = (|| {
            for cn in &info.ctors {
                let ci = self.env.ctor_info.get(cn).ok_or_else(|| {
                    format!("{}'s constructor {cn} is not registered", t.name)
                })?;
                let mut inner = det_set();
                for f in &ci.fields {
                    if let Some(mut ft) = f.ty.as_deref().cloned() {
                        for (pb, arg) in ci.params.iter().zip(&param_args) {
                            ft = subst_term(&ft, &pb.name, arg);
                        }
                        self.check_field(&ft, &inner).map_err(|e| {
                            format!("{e} (in {}'s constructor {cn} at {t})", t.name)
                        })?;
                    }
                    if !f.name.is_empty() && f.name != "_" {
                        inner.insert(f.name.clone());
                    }
                }
            }
            Ok(())
        })();
        self.open.pop();
        res
    }
}

// ---------------------------------------------------------------------------
// Capabilities, MMIO & FFI
// ---------------------------------------------------------------------------

pub fn unique_role(role: &str) -> bool {
    matches!(role, "iso" | "trn")
}

pub fn is_unique_cap(t: &Term) -> bool {
    let u = unwrap_computation(t);
    u.kind == TermKind::Cap && unique_role(&u.text)
}

fn role_rights(role: &str) -> u64 {
    match role {
        "val" | "box" => RIGHT_READ,
        "tag" => 0,
        _ => ALL_RIGHTS,
    }
}

fn role_sub(a: &str, b: &str) -> bool {
    match a {
        "iso" => matches!(b, "iso" | "trn" | "ref" | "val" | "box" | "tag"),
        "trn" => matches!(b, "trn" | "ref" | "val" | "box" | "tag"),
        "ref" => matches!(b, "ref" | "box" | "tag"),
        "val" => matches!(b, "val" | "box" | "tag"),
        "box" => matches!(b, "box" | "tag"),
        "tag" => b == "tag",
        _ => false,
    }
}

pub fn check_cap_type(ctx: &Ctx<'_>, t: &Term) -> Result<(), KernelError> {
    if t.name.is_empty() {
        return Err(KernelError::type_err(t.span, "capability without a resource"));
    }
    if !matches!(t.text.as_str(), "iso" | "trn" | "ref" | "val" | "box" | "tag") {
        return Err(KernelError::type_err(
            t.span,
            format!("capability role {:?} is not one of iso, trn, ref, val, box, tag", t.text),
        ));
    }
    if (t.value & !ALL_RIGHTS) != 0 {
        return Err(KernelError::type_err(
            t.span,
            format!("capability rights {:#x} are not a set of R, W and X", t.value),
        ));
    }
    let extra = t.value & !role_rights(&t.text);
    if extra != 0 {
        return Err(KernelError::type_err(
            t.span,
            format!(
                "{}: role {} denies {}",
                cap_string(t),
                t.text,
                rights_string(extra)
            ),
        ));
    }
    for a in &t.args {
        infer(ctx, a)?;
    }
    Ok(())
}

fn same_resource(ctx: &Ctx<'_>, a: &Term, b: &Term) -> bool {
    a.name == b.name
        && a.args.len() == b.args.len()
        && a.args
            .iter()
            .zip(&b.args)
            .all(|(x, y)| def_eq_in(ctx, x, y))
}

pub fn cap_subsumes(ctx: &Ctx<'_>, got: &Term, want: &Term) -> bool {
    same_resource(ctx, got, want)
        && (want.value & !got.value) == 0
        && role_sub(&got.text, &want.text)
}

pub fn cap_mismatch(ctx: &Ctx<'_>, got: &Term, want: &Term) -> String {
    if !same_resource(ctx, got, want) {
        return format!(
            "the capability {} is for another resource than {}",
            cap_string(got),
            cap_string(want)
        );
    }
    let missing = want.value & !got.value;
    if missing != 0 {
        return format!(
            "the capability {} lacks the rights {} that {} needs",
            cap_string(got),
            rights_string(missing),
            cap_string(want)
        );
    }
    format!(
        "a capability of role {} cannot be used as role {} ({})",
        got.text,
        want.text,
        cap_string(want)
    )
}

pub fn is_authority_prim(name: &str) -> bool {
    matches!(name, "revoke" | "revise" | "consume")
}

pub fn infer_authority_prim(ctx: &Ctx<'_>, t: &Term) -> Result<Term, KernelError> {
    let want = if t.name == "revise" { 2 } else { 1 };
    if t.args.len() != want || t.args[0].kind != TermKind::Var {
        return Err(KernelError::type_err(
            t.span,
            format!("{} takes a variable", t.name),
        ));
    }
    let x = &t.args[0];
    let b = ctx.lookup(&x.name).ok_or_else(|| {
        KernelError::type_err(
            x.span,
            format!("{}({}): {} is not a variable in scope", t.name, x.name, x.name),
        )
    })?;
    if b.mult == Mult::Erased {
        return Err(KernelError::type_err(
            x.span,
            format!("{}({}): {} is erased", t.name, x.name, x.name),
        ));
    }
    let ty = b
        .ty
        .as_ref()
        .map(unwrap_computation)
        .cloned()
        .unwrap_or_else(unit_type);
    if t.name == "consume" {
        return Ok(ty);
    }
    if !is_unique_cap(&ty) {
        return Err(KernelError::type_err(
            t.span,
            format!(
                "{}({}) needs a unique (iso or trn) capability; {} has type {ty}",
                t.name, x.name, x.name
            ),
        ));
    }
    if t.name == "revoke" {
        return Ok(unit_type());
    }
    let target = unwrap_computation(&t.args[1]);
    if target.kind != TermKind::Cap {
        return Err(KernelError::type_err(
            t.span,
            format!("revise({}, {}): the target must be a capability type", x.name, t.args[1]),
        ));
    }
    check_cap_type(ctx, target)?;
    if !cap_subsumes(ctx, &ty, target) {
        return Err(KernelError::type_err(
            t.span,
            format!(
                "revise({}, …) can only attenuate: {}",
                x.name,
                cap_mismatch(ctx, &ty, target)
            ),
        ));
    }
    Ok(target.clone())
}

pub fn check_capabilities(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    check_foreign(ctx, d)?;
    for b in &d.params {
        if let Some(bt) = b.ty.as_deref()
            && is_unique_cap(bt)
            && b.mult != Mult::Linear
        {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "unique capability {} : {} must be bound with multiplicity 1",
                    b.name,
                    unwrap_computation(bt)
                ),
            ));
        }
    }
    let Some(body) = d.body.as_deref() else {
        return Ok(());
    };
    let mut lam_err: Option<KernelError> = None;
    visit_terms(body, &mut |t| {
        if lam_err.is_some() {
            return false;
        }
        if t.kind == TermKind::Lam {
            for b in &t.binds {
                if let Some(bt) = b.ty.as_deref()
                    && is_unique_cap(bt)
                    && b.mult != Mult::Linear
                {
                    lam_err = Some(KernelError::type_err(
                        t.span,
                        format!(
                            "unique capability {} : {} must be bound with multiplicity 1",
                            b.name,
                            unwrap_computation(bt)
                        ),
                    ));
                    return false;
                }
            }
        }
        true
    });
    if let Some(e) = lam_err {
        return Err(e);
    }
    let mut kk = ctx.clone();
    let mut live: DetHashMap<String, Term> = det_map();
    for b in &d.params {
        kk = kk.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
        if let Some(bt) = b.ty.as_deref() {
            let u = unwrap_computation(bt);
            if u.kind == TermKind::Cap {
                live.insert(b.name.clone(), u.clone());
            }
        }
    }
    walk_caps(body, &kk, live)?;
    Ok(())
}

fn is_sbi_builtin(t: &Term, ctx: &Ctx<'_>) -> bool {
    t.kind == TermKind::App
        && !t.args.is_empty()
        && t.args[0].kind == TermKind::Var
        && matches!(t.args[0].name.as_str(), "sbi_call" | "sbi_value")
        && !ctx.env.defs.contains_key(&t.args[0].name)
        && ctx.lookup(&t.args[0].name).is_none()
}

fn is_mmio_call(t: &Term, ctx: &Ctx<'_>) -> Option<crate::ast::MmioAccess> {
    if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
        return None;
    }
    let name = &t.args[0].name;
    let a = mmio_builtin(name)?;
    if ctx.env.defs.contains_key(name) || ctx.lookup(name).is_some() {
        return None;
    }
    Some(a)
}

fn walk_caps(
    t: &Term,
    ctx: &Ctx<'_>,
    mut live: DetHashMap<String, Term>,
) -> Result<DetHashMap<String, Term>, KernelError> {
    match t.kind {
        TermKind::Var => {
            if live.get(&t.name).is_some_and(|c| unique_role(&c.text)) {
                live.remove(&t.name);
            }
            Ok(live)
        }
        TermKind::Prim if is_authority_prim(&t.name) && !t.args.is_empty() => {
            live.remove(&t.args[0].name);
            Ok(live)
        }
        TermKind::App => {
            if is_sbi_builtin(t, ctx) {
                let held = live
                    .values()
                    .any(|c| c.name == "SBI" && (c.value & RIGHT_EXEC) != 0);
                if !held {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "{} needs a live cap<SBI> granting X (no ambient authority)",
                            t.args[0].name
                        ),
                    ));
                }
            }
            if let Some(a) = is_mmio_call(t, ctx) {
                let name = &t.args[0].name;
                if t.args.len() != a.arity() + 2 {
                    return Err(KernelError::type_err(
                        t.span,
                        format!(
                            "{name} takes a capability and {} more arguments",
                            a.arity() - 1
                        ),
                    ));
                }
                let c_arg = &t.args[2];
                if c_arg.kind != TermKind::Var {
                    return Err(KernelError::type_err(
                        c_arg.span,
                        format!("{name}: the capability argument must be a capability variable"),
                    ));
                }
                let ty = live.get(&c_arg.name).ok_or_else(|| {
                    KernelError::type_err(
                        c_arg.span,
                        format!("{name}: {} is not a live capability", c_arg.name),
                    )
                })?;
                if ty.name != MMIO_RESOURCE || ty.args.len() != 2 {
                    return Err(KernelError::type_err(
                        c_arg.span,
                        format!("{name} needs a cap<MMIO(base, len)>, not {}", cap_string(ty)),
                    ));
                }
                if a.barrier {
                    if (ty.value & (RIGHT_READ | RIGHT_WRITE)) == 0 {
                        return Err(KernelError::type_err(
                            c_arg.span,
                            format!("{name}: {} grants neither R nor W", cap_string(ty)),
                        ));
                    }
                } else {
                    let need = if a.write { RIGHT_WRITE } else { RIGHT_READ };
                    if (need & !ty.value) != 0 {
                        return Err(KernelError::type_err(
                            c_arg.span,
                            format!(
                                "{name}: {} lacks the right {}",
                                cap_string(ty),
                                rights_string(need)
                            ),
                        ));
                    }
                }
            }
            for a in &t.args {
                live = walk_caps(a, ctx, live)?;
            }
            Ok(live)
        }
        TermKind::Let if !t.binds.is_empty() && t.args.len() >= 2 => {
            live = walk_caps(&t.args[0], ctx, live)?;
            let inner = bind_let(ctx, t)?;
            let name = &t.binds[0].name;
            let saved = live.remove(name);
            if let Some(b) = inner.lookup(name)
                && let Some(bt) = b.ty.as_ref()
            {
                let u = unwrap_computation(bt);
                if u.kind == TermKind::Cap {
                    live.insert(name.clone(), u.clone());
                }
            }
            let mut out = walk_caps(&t.args[1], &inner, live)?;
            out.remove(name);
            if let Some(prev) = saved {
                out.insert(name.clone(), prev);
            }
            Ok(out)
        }
        TermKind::NewRegion if !t.binds.is_empty() && !t.args.is_empty() => {
            let name = &t.binds[0].name;
            let inner = ctx.bind(
                name.clone(),
                Some(crate::ast::con("Region")),
                Mult::Linear,
            );
            let saved = live.remove(name);
            let mut out = walk_caps(&t.args[0], &inner, live)?;
            out.remove(name);
            if let Some(prev) = saved {
                out.insert(name.clone(), prev);
            }
            Ok(out)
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
            walk_caps(&t.args[0], &inner, live)
        }
        TermKind::Lam if !t.binds.is_empty() && !t.args.is_empty() => {
            let mut inner = ctx.clone();
            let mut saved: Vec<(String, Option<Term>)> = Vec::with_capacity(t.binds.len());
            for b in &t.binds {
                inner = inner.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
                let prev = live.remove(&b.name);
                if let Some(bt) = b.ty.as_deref() {
                    let u = unwrap_computation(bt);
                    if u.kind == TermKind::Cap {
                        live.insert(b.name.clone(), u.clone());
                    }
                }
                saved.push((b.name.clone(), prev));
            }
            let mut out = walk_caps(&t.args[0], &inner, live)?;
            for (name, prev) in saved {
                out.remove(&name);
                if let Some(p) = prev {
                    out.insert(name, p);
                }
            }
            Ok(out)
        }
        TermKind::If if t.args.len() == 3 => {
            live = walk_caps(&t.args[0], ctx, live)?;
            let a = walk_caps(&t.args[1], ctx, live.clone())?;
            let b = walk_caps(&t.args[2], ctx, live)?;
            Ok(a.into_iter().filter(|(k, _)| b.contains_key(k)).collect())
        }
        TermKind::Match if !t.args.is_empty() => {
            live = walk_caps(&t.args[0], ctx, live)?;
            let scrut_ty = infer(ctx, &t.args[0])?;
            let mut out: Option<DetHashMap<String, Term>> = None;
            for c in &t.cases {
                let (inner, absurd) = pattern_context(
                    ctx,
                    c.pattern.as_ref(),
                    unwrap_computation(&scrut_ty),
                    Some(&t.args[0]),
                )?;
                if absurd {
                    continue;
                }
                if let Some(body) = c.body.as_deref() {
                    let res = walk_caps(body, &inner, live.clone())?;
                    out = Some(match out {
                        None => res,
                        Some(prev) => prev
                            .into_iter()
                            .filter(|(k, _)| res.contains_key(k))
                            .collect(),
                    });
                }
            }
            Ok(out.unwrap_or(live))
        }
        _ => {
            for a in &t.args {
                live = walk_caps(a, ctx, live)?;
            }
            Ok(live)
        }
    }
}

fn valid_c_symbol(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().enumerate().all(|(i, b)| {
            b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit())
        })
}

fn check_foreign(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    if let Some(args) = d.attr_args("extern") {
        let sym = args.get(1).map_or(d.name.as_str(), String::as_str);
        if !valid_c_symbol(sym) {
            return Err(KernelError::type_err(
                d.span,
                format!("@[extern]: {sym:?} is not a C identifier"),
            ));
        }
        if d.body.is_some() {
            return Err(KernelError::type_err(
                d.span,
                format!("foreign function {} cannot have a body", d.name),
            ));
        }
        if !d.effect.contains(FFI_LABEL) {
            return Err(KernelError::type_err(
                d.span,
                format!("foreign function {} must declare the {FFI_LABEL} effect", d.name),
            ));
        }
        if d.contracts.iter().any(|c| c.kind == "ensures") {
            return Err(KernelError::type_err(
                d.span,
                format!("foreign function {} cannot declare an ensures contract", d.name),
            ));
        }
        for p in &d.params {
            if let Some(pt) = p.ty.as_deref() {
                check_foreign_type(ctx, pt, false, d.span)?;
            }
        }
        if let Some(rt) = d.result.as_deref() {
            check_foreign_type(ctx, rt, true, d.span)?;
        }
    }
    if let Some(args) = d.attr_args("variadic") {
        if !d.has_attr("extern") {
            return Err(KernelError::type_err(
                d.span,
                "@[variadic] applies only to a foreign (@[extern(\"c\")]) function",
            ));
        }
        let n: usize = args
            .first()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| KernelError::type_err(d.span, "invalid @[variadic] argument"))?;
        if n > d.params.len() {
            return Err(KernelError::type_err(
                d.span,
                format!("@[variadic({n})]: {} has only {} parameters", d.name, d.params.len()),
            ));
        }
    }
    if let Some(body) = d.body.as_deref() {
        let mut err: Option<KernelError> = None;
        visit_terms(body, &mut |t| {
            if err.is_some() {
                return false;
            }
            if t.kind == TermKind::App
                && t.args.len() >= 2
                && t.args[0].kind == TermKind::Var
                && t.args[0].name == C_FUNCTION_BUILTIN
            {
                let arg = t.args.last().unwrap();
                if arg.kind != TermKind::Var || !ctx.env.functions.contains_key(&arg.name) {
                    err = Some(KernelError::type_err(
                        t.span,
                        "c_function requires a top-level function name",
                    ));
                    return false;
                }
            }
            true
        });
        if let Some(e) = err {
            return Err(e);
        }
    }
    Ok(())
}

fn check_foreign_type(
    ctx: &Ctx<'_>,
    t: &Term,
    allow_void: bool,
    span: Span,
) -> Result<(), KernelError> {
    let b = type_base(unwrap_computation(t));
    match b.kind {
        TermKind::Con => match b.name.as_str() {
            "Int" | "Nat" | "Bool" | "Float" | "String" | "Array" => Ok(()),
            "Unit" if allow_void => Ok(()),
            name => {
                if let Some(info) = ctx.env.data.get(name)
                    && info.structure
                    && info.ctors.len() == 1
                {
                    return Ok(());
                }
                Err(KernelError::type_err(
                    span,
                    format!("type {b} cannot cross the C FFI boundary"),
                ))
            }
        },
        TermKind::Refine => Ok(()),
        TermKind::Pi if !allow_void => Ok(()),
        _ => Err(KernelError::type_err(
            span,
            format!("type {b} cannot cross the C FFI boundary"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Session Types (Protocol Compatibility & Fidelity)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionType {
    End,
    Send {
        peer: String,
        payload: Term,
        next: Box<SessionType>,
    },
    Recv {
        peer: String,
        payload: Term,
        next: Box<SessionType>,
    },
    Select {
        peer: String,
        branches: Vec<(String, SessionType)>,
    },
    Offer {
        peer: String,
        branches: Vec<(String, SessionType)>,
    },
    Rec {
        name: String,
        body: Box<SessionType>,
    },
    Var(String),
}

#[derive(Debug, Clone)]
pub struct ProtocolRole {
    pub protocol: String,
    pub role: String,
    pub roles: Vec<String>,
    pub ty: SessionType,
}

pub fn session_from_term(t: &Term) -> Result<SessionType, KernelError> {
    if t.kind != TermKind::Sess {
        return Err(KernelError::type_err(
            t.span,
            format!("expected session type, found {t}"),
        ));
    }
    match t.text.as_str() {
        "end" => Ok(SessionType::End),
        "send" | "!" => {
            if t.args.len() != 2 {
                return Err(KernelError::type_err(t.span, "malformed send session type"));
            }
            Ok(SessionType::Send {
                peer: t.name.clone(),
                payload: t.args[0].clone(),
                next: Box::new(session_from_term(&t.args[1])?),
            })
        }
        "recv" | "?" => {
            if t.args.len() != 2 {
                return Err(KernelError::type_err(t.span, "malformed recv session type"));
            }
            Ok(SessionType::Recv {
                peer: t.name.clone(),
                payload: t.args[0].clone(),
                next: Box::new(session_from_term(&t.args[1])?),
            })
        }
        "select" | "⊕" | "offer" | "&" => {
            let mut branches = Vec::with_capacity(t.binds.len());
            for b in &t.binds {
                let bt = b.ty.as_deref().ok_or_else(|| {
                    KernelError::type_err(t.span, format!("branch {} has no continuation", b.name))
                })?;
                branches.push((b.name.clone(), session_from_term(bt)?));
            }
            if matches!(t.text.as_str(), "select" | "⊕") {
                Ok(SessionType::Select {
                    peer: t.name.clone(),
                    branches,
                })
            } else {
                Ok(SessionType::Offer {
                    peer: t.name.clone(),
                    branches,
                })
            }
        }
        "rec" | "μ" => {
            let body = t
                .args
                .first()
                .ok_or_else(|| KernelError::type_err(t.span, "malformed μ session type"))?;
            Ok(SessionType::Rec {
                name: t.name.clone(),
                body: Box::new(session_from_term(body)?),
            })
        }
        "var" => Ok(SessionType::Var(t.name.clone())),
        other => Err(KernelError::type_err(
            t.span,
            format!("unknown session operator {other:?}"),
        )),
    }
}

fn session_subst(s: &SessionType, var: &str, replacement: &SessionType) -> SessionType {
    match s {
        SessionType::End => SessionType::End,
        SessionType::Send {
            peer,
            payload,
            next,
        } => SessionType::Send {
            peer: peer.clone(),
            payload: payload.clone(),
            next: Box::new(session_subst(next, var, replacement)),
        },
        SessionType::Recv {
            peer,
            payload,
            next,
        } => SessionType::Recv {
            peer: peer.clone(),
            payload: payload.clone(),
            next: Box::new(session_subst(next, var, replacement)),
        },
        SessionType::Select { peer, branches } => SessionType::Select {
            peer: peer.clone(),
            branches: branches
                .iter()
                .map(|(l, next)| (l.clone(), session_subst(next, var, replacement)))
                .collect(),
        },
        SessionType::Offer { peer, branches } => SessionType::Offer {
            peer: peer.clone(),
            branches: branches
                .iter()
                .map(|(l, next)| (l.clone(), session_subst(next, var, replacement)))
                .collect(),
        },
        SessionType::Rec { name, body } => {
            if name == var {
                s.clone()
            } else {
                SessionType::Rec {
                    name: name.clone(),
                    body: Box::new(session_subst(body, var, replacement)),
                }
            }
        }
        SessionType::Var(name) => {
            if name == var {
                replacement.clone()
            } else {
                s.clone()
            }
        }
    }
}

fn session_unfold(s: &SessionType) -> Result<SessionType, KernelError> {
    let mut cur = s.clone();
    for _ in 0..64 {
        match cur {
            SessionType::Rec { ref name, ref body } => {
                cur = session_subst(body, name, &cur);
            }
            SessionType::Var(ref name) => {
                return Err(KernelError::msg(format!(
                    "unbound recursion variable {name} in session type"
                )));
            }
            other => return Ok(other),
        }
    }
    Err(KernelError::msg("non-contractive recursive session type"))
}

fn check_session_contractive(s: &SessionType, guarded: bool, bound: &DetHashSet<String>) -> Result<(), KernelError> {
    match s {
        SessionType::End => Ok(()),
        SessionType::Send { next, .. } | SessionType::Recv { next, .. } => {
            check_session_contractive(next, true, bound)
        }
        SessionType::Select { branches, .. } | SessionType::Offer { branches, .. } => {
            if branches.is_empty() {
                return Err(KernelError::msg("session choice/offer must have at least one branch"));
            }
            let mut seen = det_set();
            for (lbl, next) in branches {
                if !seen.insert(lbl.clone()) {
                    return Err(KernelError::msg(format!("duplicate session branch label {lbl}")));
                }
                check_session_contractive(next, true, bound)?;
            }
            Ok(())
        }
        SessionType::Rec { name, body } => {
            let mut inner = bound.clone();
            inner.insert(name.clone());
            check_session_contractive(body, false, &inner)
        }
        SessionType::Var(name) => {
            if !bound.contains(name) {
                return Err(KernelError::msg(format!(
                    "unbound recursion variable {name} in session type"
                )));
            }
            if !guarded {
                return Err(KernelError::msg(format!(
                    "unguarded recursion variable {name} in session type"
                )));
            }
            Ok(())
        }
    }
}

pub fn register_protocols(md: &ModuleData) -> DetHashMap<String, Vec<ProtocolRole>> {
    let mut out: DetHashMap<String, Vec<ProtocolRole>> = det_map();
    for d in &md.decls {
        if d.kind != "protocol" {
            continue;
        }
        let roles: Vec<String> = d.fields.iter().map(|f| f.name.clone()).collect();
        for f in &d.fields {
            if let Some(ft) = f.ty.as_deref()
                && let Ok(st) = session_from_term(ft)
            {
                let pr = ProtocolRole {
                    protocol: d.name.clone(),
                    role: f.name.clone(),
                    roles: roles.clone(),
                    ty: st,
                };
                out.entry(f.name.clone()).or_default().push(pr);
            }
        }
    }
    out
}

/// Checks a protocol declaration: contractiveness, valid peers, and synchronous product
/// compatibility / deadlock freedom (duality for 2 roles, multiparty compatibility for ≥ 2).
pub fn check_session_protocol(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    if d.fields.len() < 2 {
        return Err(KernelError::type_err(
            d.span,
            format!("protocol {} must declare at least 2 roles", d.name),
        ));
    }
    let roles: Vec<String> = d.fields.iter().map(|f| f.name.clone()).collect();
    let mut states = Vec::with_capacity(d.fields.len());
    for f in &d.fields {
        let ft = f.ty.as_deref().ok_or_else(|| {
            KernelError::type_err(f.span, format!("role {} has no session type", f.name))
        })?;
        let st = session_from_term(ft)?;
        check_session_contractive(&st, true, &det_set())
            .map_err(|e| KernelError::type_err(f.span, format!("role {}: {e}", f.name)))?;
        states.push(st);
    }
    let resolve_peer = |role_idx: usize, peer: &str| -> Result<usize, KernelError> {
        if peer.is_empty() && roles.len() == 2 {
            return Ok(1 - role_idx);
        }
        roles
            .iter()
            .position(|r| r == peer)
            .filter(|&i| i != role_idx)
            .ok_or_else(|| {
                KernelError::type_err(
                    d.span,
                    format!("role {} references unknown or self peer {peer:?}", roles[role_idx]),
                )
            })
    };
    let mut visited = det_set();
    let mut worklist = vec![states];
    while let Some(cfg) = worklist.pop() {
        let unfolded: Vec<SessionType> = cfg
            .iter()
            .map(session_unfold)
            .collect::<Result<_, _>>()?;
        let key = format!("{unfolded:?}");
        if !visited.insert(key) {
            continue;
        }
        if unfolded.iter().all(|s| matches!(s, SessionType::End)) {
            continue;
        }
        let mut stepped = false;
        for (i, si) in unfolded.iter().enumerate() {
            match si {
                SessionType::Send { peer, payload, next } => {
                    let j = resolve_peer(i, peer)?;
                    if let SessionType::Recv {
                        peer: rpeer,
                        payload: rpay,
                        next: rnext,
                    } = &unfolded[j]
                        && resolve_peer(j, rpeer)? == i
                    {
                        if !def_eq_in(ctx, payload, rpay) {
                            return Err(KernelError::type_err(
                                d.span,
                                format!(
                                    "protocol {} payload mismatch between {} ({payload}) and {} ({rpay})",
                                    d.name, roles[i], roles[j]
                                ),
                            ));
                        }
                        let mut nxt = unfolded.clone();
                        nxt[i] = (**next).clone();
                        nxt[j] = (**rnext).clone();
                        worklist.push(nxt);
                        stepped = true;
                    }
                }
                SessionType::Select { peer, branches } => {
                    let j = resolve_peer(i, peer)?;
                    if let SessionType::Offer {
                        peer: opeer,
                        branches: obranches,
                    } = &unfolded[j]
                        && resolve_peer(j, opeer)? == i
                    {
                        if branches.len() != obranches.len() {
                            return Err(KernelError::type_err(
                                d.span,
                                format!(
                                    "protocol {} branch mismatch between {} and {}",
                                    d.name, roles[i], roles[j]
                                ),
                            ));
                        }
                        for (lbl, s_next) in branches {
                            let Some((_, o_next)) = obranches.iter().find(|(l, _)| l == lbl) else {
                                return Err(KernelError::type_err(
                                    d.span,
                                    format!(
                                        "protocol {} role {} does not offer label {lbl}",
                                        d.name, roles[j]
                                    ),
                                ));
                            };
                            let mut nxt = unfolded.clone();
                            nxt[i] = s_next.clone();
                            nxt[j] = o_next.clone();
                            worklist.push(nxt);
                        }
                        stepped = true;
                    }
                }
                _ => {}
            }
        }
        if !stepped {
            if roles.len() == 2 {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "session endpoints {} and {} of protocol {} are not dual",
                        roles[0], roles[1], d.name
                    ),
                ));
            }
            return Err(KernelError::type_err(
                d.span,
                format!("protocol {}: deadlock", d.name),
            ));
        }
    }
    Ok(())
}

fn session_display(s: &SessionType) -> String {
    match s {
        SessionType::End => "end".to_string(),
        SessionType::Send {
            peer,
            payload,
            next,
        } => format!("{peer}!{payload}.{}", session_display_tail(next)),
        SessionType::Recv {
            peer,
            payload,
            next,
        } => format!("{peer}?{payload}.{}", session_display_tail(next)),
        SessionType::Select { peer, branches } => {
            let parts: Vec<String> = branches
                .iter()
                .map(|(l, n)| format!("{l}: {}", session_display_tail(n)))
                .collect();
            format!("{peer}⊕{{{}}}", parts.join(", "))
        }
        SessionType::Offer { peer, branches } => {
            let parts: Vec<String> = branches
                .iter()
                .map(|(l, n)| format!("{l}: {}", session_display_tail(n)))
                .collect();
            format!("{peer}&{{{}}}", parts.join(", "))
        }
        SessionType::Rec { name, body } => {
            format!("μ{name}.{}", session_display_tail(body))
        }
        SessionType::Var(name) => name.clone(),
    }
}

fn session_display_tail(s: &SessionType) -> String {
    match s {
        SessionType::Rec { name, .. } => name.clone(),
        other => session_display(other),
    }
}

fn session_label_name(raw: &str) -> &str {
    raw.rsplit_once(['.', ':']).map_or(raw, |(_, tail)| tail)
}

fn merge_sessions(
    span: Span,
    outs: &[DetHashMap<String, SessionType>],
) -> Result<DetHashMap<String, SessionType>, KernelError> {
    if outs.is_empty() {
        return Ok(det_map());
    }
    let mut names: Vec<String> = outs
        .iter()
        .flat_map(|m| m.keys().cloned())
        .collect::<DetHashSet<_>>()
        .into_iter()
        .collect();
    names.sort();
    let mut merged = det_map();
    for ep in names {
        let mut states: Vec<Option<SessionType>> = Vec::with_capacity(outs.len());
        for m in outs {
            match m.get(&ep) {
                None => states.push(None),
                Some(st) => {
                    let unf = session_unfold(st)?;
                    states.push(Some(unf));
                }
            }
        }
        let is_done = |s: &Option<SessionType>| {
            matches!(s, None | Some(SessionType::End))
        };
        let state_text = |s: &Option<SessionType>| match s {
            None | Some(SessionType::End) => "end".to_string(),
            Some(st) => session_display(st),
        };
        let first = &states[0];
        let mut all_done = is_done(first);
        let mut handed = first.is_none();
        for other in &states[1..] {
            if is_done(first) && is_done(other) {
                handed = handed || other.is_none();
                continue;
            }
            all_done = false;
            if first != other {
                return Err(KernelError::type_err(
                    span,
                    format!(
                        "session endpoint {ep} is in state {} after one branch and {} after another (branches must agree)",
                        state_text(first),
                        state_text(other)
                    ),
                ));
            }
        }
        if all_done {
            if !handed {
                merged.insert(ep, SessionType::End);
            }
        } else if let Some(st) = first {
            merged.insert(ep, st.clone());
        }
    }
    Ok(merged)
}

/// Checks session fidelity in function `d`: every session endpoint progresses
/// according to its protocol and terminates at `end` (or is handed on cleanly).
pub fn check_session_use(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    let Some(body) = d.body.as_deref() else {
        return Ok(());
    };
    let mut endpoints: DetHashMap<String, SessionType> = det_map();
    for b in &d.params {
        if let Some(bt) = b.ty.as_deref()
            && is_session_type(bt)
        {
            let u = unwrap_computation(bt);
            if let Some(roles) = ctx.env.protocols.get(&u.name)
                && let Some(pr) = roles.first()
            {
                endpoints.insert(b.name.clone(), pr.ty.clone());
            }
        }
    }
    if endpoints.is_empty() {
        return Ok(());
    }
    let end_state = walk_session(body, endpoints)?;
    for (ep, st) in end_state {
        let unf = session_unfold(&st)?;
        if !matches!(unf, SessionType::End) {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "session endpoint {ep} not completed (remaining protocol: {})",
                    session_display(&unf)
                ),
            ));
        }
    }
    Ok(())
}

fn walk_session(
    t: &Term,
    mut eps: DetHashMap<String, SessionType>,
) -> Result<DetHashMap<String, SessionType>, KernelError> {
    match t.kind {
        TermKind::Perform if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            let ep = &t.args[0].name;
            if let Some(st) = eps.get(ep).cloned() {
                let unf = session_unfold(&st)?;
                let op = crate::ast::operation_name(&t.name);
                let payloads = &t.args[1..];
                match (op, &unf) {
                    ("send", SessionType::Send { next, .. }) if payloads.len() == 1 => {
                        eps.insert(ep.clone(), (**next).clone());
                    }
                    ("recv", SessionType::Recv { next, .. }) if payloads.is_empty() => {
                        eps.insert(ep.clone(), (**next).clone());
                    }
                    ("close", SessionType::End) => {
                        eps.remove(ep);
                    }
                    ("select" | "choose", SessionType::Select { branches, .. }) => {
                        let raw = payloads
                            .first()
                            .map(|a| {
                                if a.kind == TermKind::Var {
                                    a.name.as_str()
                                } else {
                                    a.text.as_str()
                                }
                            })
                            .unwrap_or("");
                        let lbl = session_label_name(raw);
                        let Some((_, next)) = branches.iter().find(|(l, _)| l == lbl) else {
                            return Err(KernelError::type_err(
                                t.span,
                                format!(
                                    "{} selects {lbl} on {ep}, whose state {} does not offer it",
                                    t.name,
                                    session_display(&unf)
                                ),
                            ));
                        };
                        eps.insert(ep.clone(), next.clone());
                    }
                    (_, SessionType::Recv { .. }) if !payloads.is_empty() => {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "{} sends on {ep}, whose state {} receives",
                                t.name,
                                session_display(&unf)
                            ),
                        ));
                    }
                    (_, SessionType::Send { .. }) if payloads.is_empty() => {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "{}({ep}) receives, but {ep}'s state {} sends",
                                t.name,
                                session_display(&unf)
                            ),
                        ));
                    }
                    (_, other) => {
                        return Err(KernelError::type_err(
                            t.span,
                            format!(
                                "session {ep}: operation {} invalid in state {}",
                                t.name,
                                session_display(other)
                            ),
                        ));
                    }
                }
            }
            for a in &t.args[1..] {
                eps = walk_session(a, eps)?;
            }
            Ok(eps)
        }
        TermKind::Var => {
            // Returning or handing off an endpoint transfers its remaining state.
            eps.remove(&t.name);
            Ok(eps)
        }
        TermKind::Let if t.args.len() >= 2 => {
            eps = walk_session(&t.args[0], eps)?;
            walk_session(&t.args[1], eps)
        }
        TermKind::If if t.args.len() == 3 => {
            eps = walk_session(&t.args[0], eps)?;
            let a = walk_session(&t.args[1], eps.clone())?;
            let b = walk_session(&t.args[2], eps)?;
            merge_sessions(t.span, &[a, b])
        }
        TermKind::Match if !t.args.is_empty() => {
            let scrut = &t.args[0];
            if scrut.kind == TermKind::Perform
                && !scrut.args.is_empty()
                && scrut.args[0].kind == TermKind::Var
                && let Some(st) = eps.get(&scrut.args[0].name).cloned()
                && let Ok(SessionType::Offer { branches, .. }) = session_unfold(&st)
            {
                let ep = &scrut.args[0].name;
                if scrut.args.len() != 1 {
                    return Err(KernelError::type_err(
                        scrut.span,
                        format!(
                            "{} sends on {ep}, whose state offers a choice",
                            scrut.name
                        ),
                    ));
                }
                let mut covered = det_set();
                let mut outs = Vec::with_capacity(t.cases.len());
                for cs in &t.cases {
                    let Some(ref pat) = cs.pattern else {
                        return Err(KernelError::type_err(
                            cs.span,
                            format!("an arm on the choice of {ep} must name one of its labels"),
                        ));
                    };
                    if pat.kind != PatternKind::Ctor || !pat.args.is_empty() {
                        return Err(KernelError::type_err(
                            cs.span,
                            format!("an arm on the choice of {ep} must name one of its labels"),
                        ));
                    }
                    let lbl = session_label_name(&pat.name);
                    let Some((_, next)) = branches.iter().find(|(l, _)| l == lbl) else {
                        return Err(KernelError::type_err(
                            cs.span,
                            format!("{lbl} is not a label of {ep}'s choice"),
                        ));
                    };
                    if !covered.insert(lbl.to_string()) {
                        return Err(KernelError::type_err(
                            cs.span,
                            format!("label {lbl} of {ep}'s choice is matched twice"),
                        ));
                    }
                    let mut arm_eps = eps.clone();
                    arm_eps.insert(ep.clone(), next.clone());
                    if let Some(body) = cs.body.as_deref() {
                        outs.push(walk_session(body, arm_eps)?);
                    } else {
                        outs.push(arm_eps);
                    }
                }
                for (lbl, _) in &branches {
                    if !covered.contains(lbl) {
                        return Err(KernelError::type_err(
                            t.span,
                            format!("the match on {ep}'s choice has no arm for the label {lbl}"),
                        ));
                    }
                }
                return merge_sessions(t.span, &outs);
            }
            eps = walk_session(scrut, eps)?;
            if t.cases.is_empty() {
                return Ok(eps);
            }
            let mut outs = Vec::with_capacity(t.cases.len());
            for cs in &t.cases {
                if let Some(body) = cs.body.as_deref() {
                    outs.push(walk_session(body, eps.clone())?);
                }
            }
            merge_sessions(t.span, &outs)
        }
        _ => {
            for a in &t.args {
                eps = walk_session(a, eps)?;
            }
            Ok(eps)
        }
    }
}

// ---------------------------------------------------------------------------
// Termination Checking (Recursion-Group SCC, Structural & Metric Decrease)
// ---------------------------------------------------------------------------

pub fn check_termination(ctx: &Ctx<'_>, d: &Decl) -> Result<(), KernelError> {
    if d.has_modifier("total") {
        if d.effect.contains("div") {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "{} is declared total but its effect row has div: a total function terminates",
                    d.name
                ),
            ));
        }
        if d.is_partial() {
            return Err(KernelError::type_err(
                d.span,
                format!("{} is declared both total and partial", d.name),
            ));
        }
    }
    if d.kind != "fn" || d.body.is_none() || d.is_partial() || d.effect.contains("div") {
        if d.decrease_proof.is_some() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "decreasing_by of {} proves nothing: {} has no termination obligation",
                    d.name, d.name
                ),
            ));
        }
        return Ok(());
    }
    let group = recursion_group(ctx.env, d);
    let members: DetHashSet<&str> = group.iter().map(|g| g.name.as_str()).collect();
    let calls = collect_rec_calls(ctx, d, &members);
    if group.len() == 1 && calls.is_empty() {
        if d.decrease_proof.is_some() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "decreasing_by of {} proves nothing: {} makes no recursive call",
                    d.name, d.name
                ),
            ));
        }
        return Ok(());
    }
    // Check that every member in the group has a metric (or obtain proposed metrics via hooks).
    let mut metrics: DetHashMap<String, Term> = det_map();
    let mut missing = false;
    for g in &group {
        if let Some(m) = g.metric.as_deref() {
            metrics.insert(g.name.clone(), m.clone());
        } else {
            missing = true;
        }
    }
    if missing {
        let names: Vec<String> = group.iter().map(|g| g.name.clone()).collect();
        if let Some(proposed) = ctx.env.hooks.propose_measures(&names) {
            metrics = proposed;
        } else {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "termination of {} not proved: the module records no measure for it",
                    d.name
                ),
            ));
        }
    }
    let Some(my_metric) = metrics.get(&d.name) else {
        return Err(KernelError::type_err(
            d.span,
            format!("termination of {} not proved: missing measure", d.name),
        ));
    };
    let parts = tuple_components(my_metric);
    let base_ctx = decl_context(d);
    let mut goals: Vec<(Formula, PCtx, String)> = Vec::new();
    if let Some(pos) = structural_param(ctx.env, d, &parts[0]) {
        // Structural termination check: every recursive call must pass a strict subterm
        // of parameter `pos` (or the parameter itself when a lexicographic linear
        // tie-breaker is present), plus any array-index bounds obligations.
        let pname = &d.params[pos].name;
        let mut ties: Vec<&RecCall> = Vec::new();
        for call in &calls {
            let callee_decl = ctx.env.functions.get(&call.callee).copied().unwrap_or(d);
            let callee_metric = metrics.get(&call.callee).unwrap_or(my_metric);
            let callee_parts = tuple_components(callee_metric);
            let Some(mg_pos) = structural_param(ctx.env, callee_decl, &callee_parts[0]) else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: {pname} does not shrink structurally at every call",
                        d.name
                    ),
                ));
            };
            let Some(arg) = call.args.get(mg_pos) else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: {pname} does not shrink structurally at every call",
                        d.name
                    ),
                ));
            };
            let (strict, obs, ok) = call_subterm(call, arg, pname);
            if ok && strict {
                let call_str = call.display_call();
                for ob in obs {
                    let f = parse_formula(&ob.goal).map_err(|e| {
                        KernelError::type_err(
                            d.span,
                            format!("termination of {} not proved: {e}", d.name),
                        )
                    })?;
                    let mut ob_ctx = base_ctx.clone();
                    for cond in &ob.conds {
                        if !ob_ctx.hyps.contains(cond) {
                            ob_ctx.hyps.push(cond.clone());
                        }
                    }
                    goals.push((f, ob_ctx, call_str.clone()));
                }
            } else if ok && parts.len() > 1 && callee_parts.len() > 1 {
                ties.push(call);
            } else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: {pname} does not shrink structurally at every call",
                        d.name
                    ),
                ));
            }
        }
        if !ties.is_empty() {
            let tie_my = if parts.len() == 2 {
                parts[1].clone()
            } else {
                Term {
                    kind: TermKind::Prod,
                    args: parts[1..].to_vec(),
                    ..Term::default()
                }
            };
            collect_linear_goals(
                ctx,
                d,
                &tie_my,
                &|callee| {
                    let cm = metrics.get(callee).unwrap_or(my_metric);
                    let cp = tuple_components(cm);
                    if cp.len() == 2 {
                        cp[1].clone()
                    } else {
                        Term {
                            kind: TermKind::Prod,
                            args: cp[1..].to_vec(),
                            ..Term::default()
                        }
                    }
                },
                &ties,
                &base_ctx,
                &mut goals,
            )?;
        }
    } else {
        let all_calls: Vec<&RecCall> = calls.iter().collect();
        collect_linear_goals(
            ctx,
            d,
            my_metric,
            &|callee| metrics.get(callee).unwrap_or(my_metric).clone(),
            &all_calls,
            &base_ctx,
            &mut goals,
        )?;
    }
    // Replay DecreaseProof if present; otherwise require oracle certificates
    if let Some(dp) = d.decrease_proof.as_deref() {
        if goals.is_empty() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "decreasing_by of {} proves nothing: {} has no decrease obligations",
                    d.name, d.name
                ),
            ));
        }
        if dp.kind != ProofKind::Decrease || dp.args.len() != goals.len() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "the decrease proof of {} proves {} goals, not its {} decrease goals",
                    d.name,
                    dp.args.len(),
                    goals.len()
                ),
            ));
        }
        let penv = ProofEnv::new(ctx.env);
        for (p, (g, gctx, call_str)) in dp.args.iter().zip(&goals) {
            penv.check(p, g, gctx, 0).map_err(|e| {
                KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: {my_metric}: the call {call_str} does not decrease {my_metric}: {g} fails: {e}",
                        d.name
                    ),
                )
            })?;
        }
        return Ok(());
    }
    for (g, gctx, call_str) in &goals {
        if crate::formula::trivial(g) {
            continue;
        }
        let text = canon_text(g)?;
        ctx.env
            .oracle
            .certified(&text, &gctx.hyps, &gctx.ints)
            .map_err(|e| {
                KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: {my_metric}: the call {call_str} does not decrease {my_metric}: {text} fails: {e}",
                        d.name
                    ),
                )
            })?;
    }
    Ok(())
}

/// Computes the exact linear decrease obligations (goals + hypothesis contexts) for
/// `d` under `my_metric`, identical to `check_termination` so `hi-core`'s tactic proof
/// synthesizer generates certificates matching the kernel's exact context.
pub fn linear_decrease_goals(
    ctx: &Ctx<'_>,
    d: &Decl,
    my_metric: &Term,
) -> Result<Vec<(Formula, PCtx)>, KernelError> {
    let group = recursion_group(ctx.env, d);
    let members: DetHashSet<&str> = group.iter().map(|g| g.name.as_str()).collect();
    let calls = collect_rec_calls(ctx, d, &members);
    if calls.is_empty() {
        return Ok(Vec::new());
    }
    let mut metrics: DetHashMap<String, Term> = det_map();
    for g in &group {
        if let Some(m) = g.metric.as_deref() {
            metrics.insert(g.name.clone(), m.clone());
        }
    }
    metrics.insert(d.name.clone(), my_metric.clone());
    let base_ctx = decl_context(d);
    let all_calls: Vec<&RecCall> = calls.iter().collect();
    let mut goals: Vec<(Formula, PCtx, String)> = Vec::new();
    collect_linear_goals(
        ctx,
        d,
        my_metric,
        &|callee| metrics.get(callee).unwrap_or(my_metric).clone(),
        &all_calls,
        &base_ctx,
        &mut goals,
    )?;
    Ok(goals.into_iter().map(|(f, c, _)| (f, c)).collect())
}

fn collect_linear_goals(
    ctx: &Ctx<'_>,
    d: &Decl,
    my_metric: &Term,
    callee_metric_of: &dyn Fn(&str) -> Term,
    calls: &[&RecCall],
    base_ctx: &PCtx,
    goals: &mut Vec<(Formula, PCtx, String)>,
) -> Result<(), KernelError> {
    let caller_comps = metric_to_lins(my_metric)?;
    let mut quotients = 0usize;
    for call in calls {
        let callee_decl = ctx.env.functions.get(&call.callee).copied().unwrap_or(d);
        let callee_metric = callee_metric_of(&call.callee);
        let callee_parts = tuple_components(&callee_metric);
        if callee_parts.len() != caller_comps.len() {
            return Err(KernelError::type_err(
                d.span,
                format!(
                    "the metrics of {} and {} have different lengths",
                    d.name, call.callee
                ),
            ));
        }
        let mut call_ctx = base_ctx.clone();
        for cond in &call.conds {
            if !call_ctx.hyps.contains(cond) {
                call_ctx.hyps.push(cond.clone());
            }
        }
        let mut after_comps = Vec::with_capacity(callee_parts.len());
        for p in &callee_parts {
            // Simultaneous parameter substitution through fresh $argN placeholders so an
            // argument naming another parameter is not substituted into.
            let mut e = p.clone();
            for (j, b) in callee_decl.params.iter().enumerate() {
                if j < call.args.len() {
                    e = subst_term(&e, &b.name, &var_term(format!("$arg{j}")));
                }
            }
            for (j, arg) in call.args.iter().enumerate().take(callee_decl.params.len()) {
                e = subst_term(&e, &format!("$arg{j}"), arg);
            }
            let Some((l, extra_facts)) = quotient_lin(&e, &mut || {
                quotients += 1;
                lin_atom(&format!("q${quotients}"))
            }) else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "termination of {} not proved: recursive call argument is not linear arithmetic",
                        d.name
                    ),
                ));
            };
            after_comps.push(l);
            for fact in extra_facts {
                if !call_ctx.hyps.contains(&fact) {
                    call_ctx.hyps.push(fact);
                }
            }
        }
        // Every caller component must be non-negative
        let call_str = call.display_call();
        for c in &caller_comps {
            goals.push((
                atom_f(c.clone(), CompOp::Ge, lin_const(0)),
                call_ctx.clone(),
                call_str.clone(),
            ));
        }
        // Lexicographic strict decrease: ∨_i (∧_{j<i} next_j = cur_j ∧ next_i < cur_i)
        let mut lex_alts = Vec::new();
        for i in 0..caller_comps.len() {
            let mut eqs = Vec::new();
            for j in 0..i {
                eqs.push(atom_f(
                    after_comps[j].clone(),
                    CompOp::Eq,
                    caller_comps[j].clone(),
                ));
            }
            eqs.push(atom_f(
                after_comps[i].clone(),
                CompOp::Lt,
                caller_comps[i].clone(),
            ));
            lex_alts.push(conj(eqs));
        }
        goals.push((disj(lex_alts), call_ctx, call_str));
    }
    Ok(())
}

fn instance_fields(env: &KEnv<'_>, t: &Term, depth: usize) -> Option<Vec<Term>> {
    if depth > 16 {
        return None;
    }
    let (head, args): (&str, &[Term]) = match t.kind {
        TermKind::Var => (&t.name, &[]),
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            (&t.args[0].name, &t.args[1..])
        }
        _ => return None,
    };
    if let Some((struct_name, field)) = head.rsplit_once('.')
        && let Some(info) = env.data.get(struct_name)
        && info.class
        && info.ctors.len() == 1
        && args.len() == info.tele.len() + 1
    {
        let ci = env.ctor_info.get(&info.ctors[0])?;
        let idx = ci.fields.iter().position(|f| f.name == field)?;
        let fields = instance_fields(env, &args[info.tele.len()], depth + 1)?;
        return instance_fields(env, fields.get(idx)?, depth + 1);
    }
    let d = env.functions.get(head)?;
    if !d.has_modifier("instance") || args.len() != d.params.len() {
        return None;
    }
    let body = d.body.as_deref()?;
    if body.kind != TermKind::App || body.args.is_empty() || body.args[0].kind != TermKind::Var {
        return None;
    }
    let ci = env.ctor_info.get(&body.args[0].name)?;
    let info = env.data.get(&ci.data_name)?;
    if !info.class || body.args.len() != 1 + info.tele.len() + ci.fields.len() {
        return None;
    }
    let mut fields = Vec::with_capacity(ci.fields.len());
    for raw in &body.args[1 + info.tele.len()..] {
        let mut f = raw.clone();
        for (p, a) in d.params.iter().zip(args) {
            f = subst_term(&f, &p.name, a);
        }
        fields.push(f);
    }
    Some(fields)
}

pub(crate) fn project_instance(env: &KEnv<'_>, t: &Term) -> Option<Term> {
    if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
        return None;
    }
    let (struct_name, field) = t.args[0].name.rsplit_once('.')?;
    let info = env.data.get(struct_name)?;
    if !info.class || info.ctors.len() != 1 || t.args.len() < info.tele.len() + 2 {
        return None;
    }
    let ci = env.ctor_info.get(&info.ctors[0])?;
    let idx = ci.fields.iter().position(|f| f.name == field)?;
    let fields = instance_fields(env, &t.args[1 + info.tele.len()], 0)?;
    let f = fields.get(idx)?.clone();
    let rest = &t.args[2 + info.tele.len()..];
    if rest.is_empty() {
        return Some(f);
    }
    let mut out_args = if f.kind == TermKind::App {
        f.args
    } else {
        vec![f]
    };
    out_args.extend_from_slice(rest);
    Some(Term {
        kind: TermKind::App,
        span: t.span,
        ty: t.ty.clone(),
        effect: t.effect.clone(),
        grade: t.grade.clone(),
        args: out_args,
        ..Term::default()
    })
}

pub(crate) fn recursion_group<'a>(env: &'a KEnv<'a>, d: &'a Decl) -> Vec<&'a Decl> {
    fn walk_direct(
        env: &KEnv<'_>,
        t: &Term,
        bound: &DetHashSet<String>,
        out: &mut DetHashSet<String>,
    ) {
        if t.kind == TermKind::App {
            if let Some(proj) = project_instance(env, t) {
                walk_direct(env, &proj, bound, out);
                return;
            }
            if !t.args.is_empty() && t.args[0].kind == TermKind::Var {
                let h = &t.args[0].name;
                if !bound.contains(h)
                    && let Some(g) = env.functions.get(h)
                    && !g.is_partial()
                    && !g.effect.contains("div")
                    && t.args.len() > g.params.len()
                {
                    out.insert(h.clone());
                }
                for a in &t.args[1..] {
                    walk_direct(env, a, bound, out);
                }
                return;
            }
        }
        if t.kind == TermKind::Var
            && !bound.contains(&t.name)
            && let Some(g) = env.functions.get(&t.name)
            && !g.is_partial()
            && !g.effect.contains("div")
            && g.params.is_empty()
        {
            out.insert(t.name.clone());
            return;
        }
        if t.kind == TermKind::Let && !t.binds.is_empty() && t.args.len() >= 2 {
            walk_direct(env, &t.args[0], bound, out);
            let mut inner = bound.clone();
            inner.insert(t.binds[0].name.clone());
            walk_direct(env, &t.args[1], &inner, out);
            return;
        }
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
            walk_direct(env, a, &inner, out);
        }
        for cs in &t.cases {
            if let Some(body) = cs.body.as_deref() {
                let mut cbound = inner.clone();
                if let Some(ref pat) = cs.pattern {
                    pattern_names(pat, &mut cbound);
                }
                walk_direct(env, body, &cbound, out);
            }
        }
    }
    let direct = |fn_decl: &Decl| -> DetHashSet<String> {
        let mut out = det_set();
        if let Some(b) = fn_decl.body.as_deref() {
            let mut bound = det_set();
            for p in &fn_decl.params {
                bound.insert(p.name.clone());
            }
            walk_direct(env, b, &bound, &mut out);
        }
        out
    };
    let reach = |start: &str| -> DetHashSet<String> {
        let mut seen = det_set();
        let mut stack = vec![start.to_string()];
        while let Some(n) = stack.pop() {
            let Some(fd) = env.functions.get(&n) else {
                continue;
            };
            for nxt in direct(fd) {
                if seen.insert(nxt.clone()) {
                    stack.push(nxt);
                }
            }
        }
        seen
    };
    let fwd = reach(&d.name);
    let mut group: Vec<&Decl> = vec![d];
    for other in &fwd {
        if other != &d.name
            && reach(other).contains(&d.name)
            && let Some(od) = env.functions.get(other)
        {
            group.push(od);
        }
    }
    group.sort_by(|a, b| a.name.cmp(&b.name));
    group
}

#[derive(Debug, Clone)]
struct TermObligation {
    goal: String,
    conds: Vec<String>,
}

struct RecCall {
    callee: String,
    args: Vec<Term>,
    conds: Vec<String>,
    smaller: DetHashMap<String, String>,
    guards: DetHashMap<String, Vec<TermObligation>>,
}

impl RecCall {
    fn display_call(&self) -> String {
        if self.args.is_empty() {
            self.callee.clone()
        } else {
            let args: Vec<String> = self.args.iter().map(ToString::to_string).collect();
            format!("{} {}", self.callee, args.join(" "))
        }
    }
}

fn call_subterm(call: &RecCall, arg: &Term, root: &str) -> (bool, Vec<TermObligation>, bool) {
    if arg.kind == TermKind::Var {
        if arg.name == root {
            return (false, Vec::new(), true);
        }
        if call.smaller.get(&arg.name).is_some_and(|p| p == root) {
            return (
                true,
                call.guards.get(&arg.name).cloned().unwrap_or_default(),
                true,
            );
        }
        return (false, Vec::new(), false);
    }
    let mut roots = det_set();
    roots.insert(root.to_string());
    if let Some((r, obs)) = array_element(arg, &roots, &call.smaller, &call.guards, &call.conds)
        && r == root
    {
        return (true, obs, true);
    }
    (false, Vec::new(), false)
}

fn array_element(
    t: &Term,
    roots: &DetHashSet<String>,
    smaller: &DetHashMap<String, String>,
    guards: &DetHashMap<String, Vec<TermObligation>>,
    conds: &[String],
) -> Option<(String, Vec<TermObligation>)> {
    let (name, args) = array_call(t)?;
    if !matches!(name, "array_get" | "array_get%unchecked") || args.len() != 2 {
        return None;
    }
    let (xs, idx) = (&args[0], &args[1]);
    let (root, mut obs) = if xs.kind == TermKind::Var && roots.contains(&xs.name) {
        (xs.name.clone(), Vec::new())
    } else if xs.kind == TermKind::Var
        && let Some(r) = smaller.get(&xs.name)
    {
        (
            r.clone(),
            guards.get(&xs.name).cloned().unwrap_or_default(),
        )
    } else {
        array_element(xs, roots, smaller, guards, conds)?
    };
    let len_term = Term {
        kind: TermKind::App,
        args: vec![var_term("array_len"), xs.clone()],
        ..Term::default()
    };
    let length = term_to_metric_lin(&len_term).ok()?;
    let index = term_to_metric_lin(idx).ok()?;
    obs.push(TermObligation {
        goal: format!("0 ≤ {index}"),
        conds: conds.to_vec(),
    });
    obs.push(TermObligation {
        goal: format!("{index} < {length}"),
        conds: conds.to_vec(),
    });
    Some((root, obs))
}

fn is_pure_value(t: &Term) -> bool {
    t.effect.labels.is_empty() && t.effect.tail.is_empty()
}

fn apart_name(name: &str, scope: &DetHashSet<String>, renamed: &mut usize) -> String {
    loop {
        *renamed += 1;
        let cand = format!("{name}${renamed}");
        if !scope.contains(&cand) {
            return cand;
        }
    }
}

fn apart_case(c: &Case, scope: &DetHashSet<String>, renamed: &mut usize) -> Case {
    let mut out = c.clone();
    let Some(ref pat) = out.pattern else {
        return out;
    };
    let mut names = det_set();
    pattern_names(pat, &mut names);
    let mut sorted: Vec<String> = names.into_iter().collect();
    sorted.sort();
    for v in sorted {
        if scope.contains(&v) {
            let n = apart_name(&v, scope, renamed);
            out.pattern = out.pattern.as_ref().map(|p| rename_pat_var(p, &v, &n));
            out.body = out
                .body
                .as_deref()
                .map(|b| Box::new(subst_free_name(b, &v, &n)));
        }
    }
    out
}

fn expand_lets(mut t: Term, lets: &[(String, Term)]) -> Term {
    for (name, val) in lets.iter().rev() {
        t = subst_term(&t, name, val);
    }
    t
}

fn collect_rec_calls(ctx: &Ctx<'_>, d: &Decl, members: &DetHashSet<&str>) -> Vec<RecCall> {
    let Some(body) = d.body.as_deref() else {
        return Vec::new();
    };
    let mut params = det_set();
    let mut fn_ctx = ctx.clone();
    for b in &d.params {
        params.insert(b.name.clone());
        fn_ctx = fn_ctx.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
    }
    let scope = params.clone();
    let mut out = Vec::new();
    let mut lets = Vec::new();
    let mut renamed = 0usize;
    let smaller = det_map();
    let guards = det_map();
    let locals = det_set();
    walk_rec_calls(
        &fn_ctx,
        body,
        members,
        &params,
        &[],
        &smaller,
        &guards,
        &scope,
        &locals,
        &mut lets,
        &mut renamed,
        &mut out,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn walk_rec_calls(
    ctx: &Ctx<'_>,
    t: &Term,
    members: &DetHashSet<&str>,
    params: &DetHashSet<String>,
    conds: &[String],
    smaller: &DetHashMap<String, String>,
    guards: &DetHashMap<String, Vec<TermObligation>>,
    scope: &DetHashSet<String>,
    locals: &DetHashSet<String>,
    lets: &mut Vec<(String, Term)>,
    renamed: &mut usize,
    out: &mut Vec<RecCall>,
) {
    if t.kind == TermKind::App
        && let Some(proj) = project_instance(ctx.env, t)
    {
        walk_rec_calls(
            ctx, &proj, members, params, conds, smaller, guards, scope, locals, lets, renamed, out,
        );
        return;
    }
    match t.kind {
        TermKind::App
            if !t.args.is_empty()
                && t.args[0].kind == TermKind::Var
                && members.contains(t.args[0].name.as_str())
                && !locals.contains(&t.args[0].name)
                && ctx
                    .env
                    .functions
                    .get(&t.args[0].name)
                    .is_none_or(|g| t.args.len() > g.params.len()) =>
        {
            let args: Vec<Term> = if lets.is_empty() {
                t.args[1..].to_vec()
            } else {
                t.args[1..]
                    .iter()
                    .map(|a| expand_lets(a.clone(), lets))
                    .collect()
            };
            out.push(RecCall {
                callee: t.args[0].name.clone(),
                args,
                conds: conds.to_vec(),
                smaller: smaller.clone(),
                guards: guards.clone(),
            });
            for a in &t.args[1..] {
                walk_rec_calls(
                    ctx, a, members, params, conds, smaller, guards, scope, locals, lets, renamed,
                    out,
                );
            }
        }
        TermKind::If if t.args.len() == 3 => {
            walk_rec_calls(
                ctx, &t.args[0], members, params, conds, smaller, guards, scope, locals, lets,
                renamed, out,
            );
            let expanded_cond = if lets.is_empty() {
                t.args[0].clone()
            } else {
                expand_lets(t.args[0].clone(), lets)
            };
            let cond_f = term_to_cond_formula(&expanded_cond);
            let mut tc = conds.to_vec();
            let mut fc = conds.to_vec();
            if let Some(cf) = cond_f {
                if let Ok(s) = canon_text(&cf) {
                    tc.push(s);
                }
                if let Ok(s) = canon_text(&negate_formula(&cf)) {
                    fc.push(s);
                }
            }
            walk_rec_calls(
                ctx, &t.args[1], members, params, &tc, smaller, guards, scope, locals, lets,
                renamed, out,
            );
            walk_rec_calls(
                ctx, &t.args[2], members, params, &fc, smaller, guards, scope, locals, lets,
                renamed, out,
            );
        }
        TermKind::Let if !t.binds.is_empty() && t.args.len() >= 2 => {
            walk_rec_calls(
                ctx, &t.args[0], members, params, conds, smaller, guards, scope, locals, lets,
                renamed, out,
            );
            let b = &t.binds[0];
            let (bound_name, body_term, let_term) = if scope.contains(&b.name) {
                let n = apart_name(&b.name, scope, renamed);
                let new_body = subst_free_name(&t.args[1], &b.name, &n);
                let mut nb = b.clone();
                nb.name = n.clone();
                let mut yt = t.clone();
                yt.binds[0] = nb;
                yt.args[1] = new_body.clone();
                (n, new_body, yt)
            } else {
                (b.name.clone(), t.args[1].clone(), t.clone())
            };
            let mut inner_scope = scope.clone();
            inner_scope.insert(bound_name.clone());
            let mut inner_locals = locals.clone();
            inner_locals.insert(bound_name.clone());
            let mut inner_smaller = smaller.clone();
            inner_smaller.remove(&bound_name);
            let mut inner_guards = guards.clone();
            inner_guards.remove(&bound_name);
            let inner_ctx = bind_let(ctx, &let_term).unwrap_or_else(|_| {
                ctx.bind(
                    bound_name.clone(),
                    let_term.binds[0].ty.as_deref().cloned(),
                    let_term.binds[0].mult,
                )
            });
            if is_pure_value(&t.args[0]) {
                lets.push((bound_name, t.args[0].clone()));
                walk_rec_calls(
                    &inner_ctx,
                    &body_term,
                    members,
                    params,
                    conds,
                    &inner_smaller,
                    &inner_guards,
                    &inner_scope,
                    &inner_locals,
                    lets,
                    renamed,
                    out,
                );
                lets.pop();
            } else {
                walk_rec_calls(
                    &inner_ctx,
                    &body_term,
                    members,
                    params,
                    conds,
                    &inner_smaller,
                    &inner_guards,
                    &inner_scope,
                    &inner_locals,
                    lets,
                    renamed,
                    out,
                );
            }
        }
        TermKind::Match if !t.args.is_empty() => {
            walk_rec_calls(
                ctx, &t.args[0], members, params, conds, smaller, guards, scope, locals, lets,
                renamed, out,
            );
            let mut root: Option<String> = None;
            let mut root_guards: Vec<TermObligation> = Vec::new();
            let scrut = &t.args[0];
            if scrut.kind == TermKind::Var {
                if params.contains(&scrut.name) {
                    root = Some(scrut.name.clone());
                } else if let Some(r) = smaller.get(&scrut.name) {
                    root = Some(r.clone());
                    root_guards = guards.get(&scrut.name).cloned().unwrap_or_default();
                }
            } else {
                let expanded_scrut = if lets.is_empty() {
                    scrut.clone()
                } else {
                    expand_lets(scrut.clone(), lets)
                };
                if let Some((r, obs)) =
                    array_element(&expanded_scrut, params, smaller, guards, conds)
                {
                    root = Some(r);
                    root_guards = obs;
                }
            }
            let scrut_ty = infer(ctx, scrut).ok();
            for raw_cs in &t.cases {
                let cs = apart_case(raw_cs, scope, renamed);
                let mut names = det_set();
                if let Some(ref pat) = cs.pattern {
                    pattern_names(pat, &mut names);
                }
                let mut cscope = scope.clone();
                let mut clocals = locals.clone();
                for v in &names {
                    cscope.insert(v.clone());
                    clocals.insert(v.clone());
                }
                let mut inner_sm = smaller.clone();
                let mut inner_gd = guards.clone();
                if let (Some(orig), Some(pat)) = (&root, &cs.pattern)
                    && pat.kind == PatternKind::Ctor
                {
                    for v in &names {
                        inner_sm.insert(v.clone(), orig.clone());
                        if !root_guards.is_empty() {
                            inner_gd.insert(v.clone(), root_guards.clone());
                        } else {
                            inner_gd.remove(v);
                        }
                    }
                }
                let mut ck = ctx.clone();
                let mut arm_conds = conds.to_vec();
                if let Some(ref st) = scrut_ty
                    && let Ok((pctx, absurd)) = pattern_context(
                        ctx,
                        cs.pattern.as_ref(),
                        unwrap_computation(st),
                        Some(scrut),
                    )
                {
                    if absurd {
                        continue;
                    }
                    ck = pctx;
                    for lb in &ck.locals[ctx.locals.len()..] {
                        if let Some(ref val) = lb.value
                            && let Ok(vl) = term_to_metric_lin(val)
                            && let Ok(text) = canon_text(&atom_f(lin_atom(&lb.name), CompOp::Eq, vl))
                            && !arm_conds.contains(&text)
                        {
                            arm_conds.push(text);
                        }
                    }
                    for v in &names {
                        if let Some(b) = ck.lookup(v)
                            && let Some(bt) = b.ty.as_ref()
                        {
                            if is_nat_type(bt) {
                                let f = format!("{v} ≥ 0");
                                if !arm_conds.contains(&f) {
                                    arm_conds.push(f);
                                }
                            }
                            if let Ok(fs) = inst_preds(&preds_of(bt), &lin_atom(v), &det_map()) {
                                for f in fs {
                                    if let Ok(text) = canon_text(&f)
                                        && !arm_conds.contains(&text)
                                    {
                                        arm_conds.push(text);
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(b) = cs.body.as_deref() {
                    walk_rec_calls(
                        &ck,
                        b,
                        members,
                        params,
                        &arm_conds,
                        &inner_sm,
                        &inner_gd,
                        &cscope,
                        &clocals,
                        lets,
                        renamed,
                        out,
                    );
                }
            }
        }
        _ => {
            if !t.binds.is_empty() {
                let mut inner_scope = scope.clone();
                let mut inner_locals = locals.clone();
                let mut inner_args = t.args.clone();
                let mut inner_cases = t.cases.clone();
                for b in &t.binds {
                    if inner_scope.contains(&b.name) {
                        let n = apart_name(&b.name, &inner_scope, renamed);
                        for a in &mut inner_args {
                            *a = subst_free_name(a, &b.name, &n);
                        }
                        for cs in &mut inner_cases {
                            cs.body = cs
                                .body
                                .as_deref()
                                .map(|body| Box::new(subst_free_name(body, &b.name, &n)));
                        }
                        inner_scope.insert(n.clone());
                        inner_locals.insert(n);
                    } else {
                        inner_scope.insert(b.name.clone());
                        inner_locals.insert(b.name.clone());
                    }
                }
                for a in &inner_args {
                    walk_rec_calls(
                        ctx,
                        a,
                        members,
                        params,
                        conds,
                        smaller,
                        guards,
                        &inner_scope,
                        &inner_locals,
                        lets,
                        renamed,
                        out,
                    );
                }
                for raw_cs in &inner_cases {
                    let cs = apart_case(raw_cs, &inner_scope, renamed);
                    let mut cscope = inner_scope.clone();
                    let mut clocals = inner_locals.clone();
                    if let Some(ref pat) = cs.pattern {
                        let mut names = det_set();
                        pattern_names(pat, &mut names);
                        for v in names {
                            cscope.insert(v.clone());
                            clocals.insert(v);
                        }
                    }
                    if let Some(b) = cs.body.as_deref() {
                        walk_rec_calls(
                            ctx, b, members, params, conds, smaller, guards, &cscope, &clocals,
                            lets, renamed, out,
                        );
                    }
                }
                return;
            }
            for a in &t.args {
                walk_rec_calls(
                    ctx, a, members, params, conds, smaller, guards, scope, locals, lets, renamed,
                    out,
                );
            }
            for raw_cs in &t.cases {
                let cs = apart_case(raw_cs, scope, renamed);
                let mut cscope = scope.clone();
                let mut clocals = locals.clone();
                if let Some(ref pat) = cs.pattern {
                    let mut names = det_set();
                    pattern_names(pat, &mut names);
                    for v in names {
                        cscope.insert(v.clone());
                        clocals.insert(v);
                    }
                }
                if let Some(b) = cs.body.as_deref() {
                    walk_rec_calls(
                        ctx, b, members, params, conds, smaller, guards, &cscope, &clocals, lets,
                        renamed, out,
                    );
                }
            }
        }
    }
}

fn tuple_components(t: &Term) -> Vec<Term> {
    if t.kind == TermKind::Prod {
        t.args.clone()
    } else {
        vec![t.clone()]
    }
}

fn structural_param(env: &KEnv<'_>, d: &Decl, t: &Term) -> Option<usize> {
    if t.kind != TermKind::Var {
        return None;
    }
    let pos = d.params.iter().position(|b| b.name == t.name)?;
    let ty = d.params[pos].ty.as_deref()?;
    let b = type_base(unwrap_computation(ty));
    if (b.kind == TermKind::Con && env.data.contains_key(&b.name)) || array_elem(ty).is_some() {
        Some(pos)
    } else {
        None
    }
}

fn metric_to_lins(t: &Term) -> Result<Vec<LinExpr>, KernelError> {
    tuple_components(t)
        .iter()
        .map(term_to_metric_lin)
        .collect()
}

fn pure_atom(t: &Term) -> Option<String> {
    if t.kind == TermKind::Var {
        return Some(t.name.clone());
    }
    if t.kind != TermKind::App || t.args.len() < 2 || t.args[0].kind != TermKind::Var {
        return None;
    }
    if !t.effect.labels.is_empty() || !t.effect.tail.is_empty() {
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

fn term_to_metric_lin(t: &Term) -> Result<LinExpr, KernelError> {
    if let Some((name, args)) = array_call(t)
        && name == "array_len"
        && args.len() == 1
        && let Some(atom) = pure_atom(&args[0])
    {
        return Ok(lin_atom(&format!("len({atom})")));
    }
    if t.kind == TermKind::App
        && t.args.len() == 2
        && t.args[0].kind == TermKind::Var
        && t.args[0].name == "string_len"
        && let Some(atom) = pure_atom(&t.args[1])
    {
        return Ok(lin_atom(&format!("string_len({atom})")));
    }
    match t.kind {
        TermKind::Var => Ok(lin_atom(&t.name)),
        TermKind::Lit => match t.name.as_str() {
            "bool" => Ok(lin_const(if t.text == "true" { 1 } else { 0 })),
            _ => Ok(lin_const(parse_num(&t.text).unwrap_or(t.value as i64))),
        },
        TermKind::Prim if t.args.len() == 2 => {
            let mut a = term_to_metric_lin(&t.args[0])?;
            let b = term_to_metric_lin(&t.args[1])?;
            match t.name.as_str() {
                "+" | "add" => {
                    add_lin_checked(&mut a, &b, 1)?;
                    Ok(a)
                }
                "-" | "sub" => {
                    add_lin_checked(&mut a, &b, -1)?;
                    Ok(a)
                }
                "*" | "mul" => mul_lin(&a, &b),
                _ => Err(KernelError::msg(format!(
                    "unsupported metric operator {}",
                    t.name
                ))),
            }
        }
        _ => Err(KernelError::msg(format!("metric {t} is not a linear term"))),
    }
}

fn div_rem_facts(a: &LinExpr, b: &LinExpr, q: &LinExpr) -> Result<Vec<Formula>, KernelError> {
    let bq = mul_lin(b, q)?;
    let mut r = a.clone();
    add_lin_checked(&mut r, &bq, -1)?;
    let signed = |m: &LinExpr| -> Result<Vec<Formula>, KernelError> {
        let mut neg_m = m.clone();
        negate_lin(&mut neg_m)?;
        Ok(vec![
            disj(vec![
                atom_f(a.clone(), CompOp::Lt, lin_const(0)),
                conj(vec![
                    atom_f(r.clone(), CompOp::Ge, lin_const(0)),
                    atom_f(r.clone(), CompOp::Lt, m.clone()),
                ]),
            ]),
            disj(vec![
                atom_f(a.clone(), CompOp::Gt, lin_const(0)),
                conj(vec![
                    atom_f(r.clone(), CompOp::Le, lin_const(0)),
                    atom_f(r.clone(), CompOp::Gt, neg_m),
                ]),
            ]),
        ])
    };
    let mut neg_b = b.clone();
    negate_lin(&mut neg_b)?;
    if is_const_lin(b) {
        if b.const_val > 0 {
            return signed(b);
        }
        if b.const_val < 0 {
            return signed(&neg_b);
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for f in signed(b)? {
        out.push(disj(vec![atom_f(b.clone(), CompOp::Le, lin_const(0)), f]));
    }
    for f in signed(&neg_b)? {
        out.push(disj(vec![atom_f(b.clone(), CompOp::Ge, lin_const(0)), f]));
    }
    Ok(out)
}

fn quotient_lin(t: &Term, fresh: &mut dyn FnMut() -> LinExpr) -> Option<(LinExpr, Vec<String>)> {
    if let Ok(l) = term_to_metric_lin(t) {
        return Some((l, Vec::new()));
    }
    if t.kind != TermKind::Prim || t.args.len() != 2 {
        return None;
    }
    let (a, mut fa) = quotient_lin(&t.args[0], fresh)?;
    match t.name.as_str() {
        "+" | "-" => {
            let (b, fb) = quotient_lin(&t.args[1], fresh)?;
            let sign = if t.name == "-" { -1 } else { 1 };
            let mut out = a;
            add_lin_checked(&mut out, &b, sign).ok()?;
            fa.extend(fb);
            Some((out, fa))
        }
        "/" | DIV_UNCHECKED | ">>" => {
            let mut k = term_to_metric_lin(&t.args[1]).ok()?;
            if !is_const_lin(&k) || k.const_val <= 0 {
                return None;
            }
            let floor = t.name == ">>";
            if floor {
                if k.const_val > 62 {
                    return None;
                }
                k = lin_const(1i64 << k.const_val);
            }
            let q = fresh();
            if !floor {
                let fs = div_rem_facts(&a, &k, &q).ok()?;
                for f in fs {
                    fa.push(canon_text(&f).ok()?);
                }
                return Some((q, fa));
            }
            let kq = mul_lin(&q, &k).ok()?;
            let mut kq_hi = kq.clone();
            add_lin_checked(&mut kq_hi, &lin_const(k.const_val - 1), 1).ok()?;
            let bound = conj(vec![
                atom_f(kq, CompOp::Le, a.clone()),
                atom_f(a, CompOp::Le, kq_hi),
            ]);
            fa.push(canon_text(&bound).ok()?);
            Some((q, fa))
        }
        PRIM_ADD_WRAP | PRIM_SUB_WRAP => {
            let (b, fb) = quotient_lin(&t.args[1], fresh)?;
            let sign = if t.name == PRIM_SUB_WRAP { -1 } else { 1 };
            let mut exact = a;
            add_lin_checked(&mut exact, &b, sign).ok()?;
            let w = fresh();
            let mut cases = Vec::with_capacity(3);
            for k in [0i64, -2, 2] {
                let mut e = exact.clone();
                if k != 0 {
                    add_lin_checked(&mut e, &lin_atom(WRAP_MODULUS), k).ok()?;
                }
                cases.push(atom_f(w.clone(), CompOp::Eq, e));
            }
            fa.extend(fb);
            fa.push(canon_text(&wrap_modulus_fact()).ok()?);
            fa.push(canon_text(&disj(cases)).ok()?);
            let w_names: Vec<String> = w.coeff.keys().cloned().collect();
            fa.extend(range_facts(&w_names));
            Some((w, fa))
        }
        _ => None,
    }
}

fn term_to_cond_formula(t: &Term) -> Option<Formula> {
    if t.kind != TermKind::Prim || t.args.len() != 2 {
        return None;
    }
    match t.name.as_str() {
        "∧" | "&&" => {
            let a = term_to_cond_formula(&t.args[0])?;
            let b = term_to_cond_formula(&t.args[1])?;
            Some(conj(vec![a, b]))
        }
        "∨" | "||" => {
            let a = term_to_cond_formula(&t.args[0])?;
            let b = term_to_cond_formula(&t.args[1])?;
            Some(disj(vec![a, b]))
        }
        "=" | "==" | "≡" | "≠" | "!=" | "<" | "≤" | "<=" | ">" | "≥" | ">=" => {
            for (i, lit) in t.args.iter().enumerate() {
                if lit.kind != TermKind::Lit || lit.name != "bool" {
                    continue;
                }
                let c = term_to_cond_formula(&t.args[1 - i])?;
                let mut positive = lit.text == "true";
                if matches!(t.name.as_str(), "≠" | "!=") {
                    positive = !positive;
                } else if !matches!(t.name.as_str(), "=" | "==" | "≡") {
                    return None;
                }
                return Some(if positive { c } else { negate_formula(&c) });
            }
            let comp = match t.name.as_str() {
                "=" | "==" | "≡" => CompOp::Eq,
                "≠" | "!=" => CompOp::Ne,
                "<" => CompOp::Lt,
                "≤" | "<=" => CompOp::Le,
                ">" => CompOp::Gt,
                "≥" | ">=" => CompOp::Ge,
                _ => return None,
            };
            let a = term_to_metric_lin(&t.args[0]).ok()?;
            let b = term_to_metric_lin(&t.args[1]).ok()?;
            Some(atom_f(a, comp, b))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Representation Hints (`sentinel`, `packed`, `unboxed`) & Algebraic Laws
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReprHint {
    pub kind: String,
    pub value: i64,
}

pub fn repr_of(d: &Decl, oracle: &Oracle<'_>) -> Result<Option<ReprHint>, KernelError> {
    let Some(args) = d.attr_args("repr") else {
        return Ok(None);
    };
    let kind = args.first().cloned().unwrap_or_default();
    let value = match kind.as_str() {
        "sentinel" | "packed" => {
            if args.len() != 2 {
                return Err(KernelError::type_err(
                    d.span,
                    format!("repr({kind}, n) takes one integer"),
                ));
            }
            args[1].parse::<i64>().map_err(|e| {
                KernelError::type_err(d.span, format!("repr({kind}, n): {e}"))
            })?
        }
        "unboxed" => {
            if args.len() != 1 {
                return Err(KernelError::type_err(
                    d.span,
                    "repr(unboxed) takes no arguments",
                ));
            }
            0
        }
        _ => {
            return Err(KernelError::type_err(
                d.span,
                format!("unknown representation {kind:?}"),
            ));
        }
    };
    let hint = ReprHint { kind, value };
    check_repr(d, &hint, oracle)
        .map_err(|e| KernelError::type_err(d.span, format!("repr({}) of {}: {e}", hint.kind, d.name)))?;
    Ok(Some(hint))
}

fn field_refinement(t: &Term) -> Result<Option<String>, KernelError> {
    if t.kind == TermKind::Con && t.name == "Int" {
        return Ok(None);
    }
    if t.kind == TermKind::Refine
        && let Some(ref f) = t.formula
    {
        let renamed = if !t.name.is_empty() && t.name != "v" {
            let mut sub = det_map();
            sub.insert(t.name.clone(), lin_atom("v"));
            subst_formula(f, &sub)?
        } else {
            f.clone()
        };
        return Ok(Some(canon_text(&renamed)?));
    }
    Err(KernelError::msg(format!("field type {t} is not an Int")))
}

fn check_repr(d: &Decl, h: &ReprHint, oracle: &Oracle<'_>) -> Result<(), KernelError> {
    match h.kind.as_str() {
        "unboxed" => {
            if d.ctors.len() != 1 {
                return Err(KernelError::msg(format!(
                    "needs exactly one constructor, has {}",
                    d.ctors.len()
                )));
            }
            let fields = d.ctors[0]
                .ty
                .as_deref()
                .map_or(0, |ty| ctor_signature(ty).0.len());
            if fields != 1 {
                return Err(KernelError::msg(format!(
                    "constructor {} needs exactly one field, has {fields}",
                    d.ctors[0].name
                )));
            }
            Ok(())
        }
        "sentinel" => {
            let (mut nullary, mut unary) = (0usize, 0usize);
            let mut payload: Option<String> = None;
            for c in &d.ctors {
                let fields = c
                    .ty
                    .as_deref()
                    .map_or_else(Vec::new, |ty| ctor_signature(ty).0);
                match fields.len() {
                    0 => nullary += 1,
                    1 => {
                        unary += 1;
                        payload = field_refinement(&fields[0])?;
                    }
                    n => {
                        return Err(KernelError::msg(format!(
                            "constructor {} has {n} fields",
                            c.name
                        )));
                    }
                }
            }
            if nullary != 1 || unary != 1 {
                return Err(KernelError::msg(
                    "needs one nullary and one unary constructor",
                ));
            }
            let Some(phi) = payload else {
                return Err(KernelError::msg(
                    "the payload is an unrefined Int, so no value is free for the sentinel",
                ));
            };
            let goal = format!("v ≠ {}", h.value);
            if !oracle.proves(&goal, std::slice::from_ref(&phi)) {
                return Err(KernelError::msg(format!(
                    "the refinement {phi} does not exclude the sentinel {}",
                    h.value
                )));
            }
            Ok(())
        }
        "packed" => {
            if !(1..=64).contains(&h.value) {
                return Err(KernelError::msg(format!(
                    "width {} is outside 1..64",
                    h.value
                )));
            }
            let tag_bits = if d.ctors.len() <= 1 {
                0
            } else {
                (usize::BITS - (d.ctors.len() - 1).leading_zeros()) as i64
            };
            for c in &d.ctors {
                let fields = c
                    .ty
                    .as_deref()
                    .map_or_else(Vec::new, |ty| ctor_signature(ty).0);
                if fields.is_empty() {
                    continue;
                }
                let share = (h.value - tag_bits) / (fields.len() as i64);
                if share < 1 {
                    return Err(KernelError::msg(format!(
                        "constructor {}: {} fields do not fit beside a {tag_bits}-bit tag",
                        c.name,
                        fields.len()
                    )));
                }
                for (i, f) in fields.iter().enumerate() {
                    let Some(phi) = field_refinement(f)? else {
                        return Err(KernelError::msg(format!(
                            "constructor {} field {i} is an unrefined Int and needs 64 bits",
                            c.name
                        )));
                    };
                    let hi = 1i64 << share;
                    let unsigned_ok = oracle.proves("v ≥ 0", std::slice::from_ref(&phi))
                        && oracle.proves(&format!("v < {hi}"), std::slice::from_ref(&phi));
                    let signed_ok = oracle.proves(&format!("v ≥ {}", -hi / 2), std::slice::from_ref(&phi))
                        && oracle.proves(&format!("v < {}", hi / 2), std::slice::from_ref(&phi));
                    if !unsigned_ok && !signed_ok {
                        return Err(KernelError::msg(format!(
                            "constructor {} field {i}: {phi} does not bound the value to {share} bits",
                            c.name
                        )));
                    }
                }
            }
            Ok(())
        }
        _ => Err(KernelError::msg("unknown representation")),
    }
}

/// Validates all `@[law]` integer algebraic laws of a module.
pub fn check_laws(md: &ModuleData) -> Result<(), KernelError> {
    for d in &md.decls {
        if !d.has_attr("law") {
            continue;
        }
        let all_int = d
            .params
            .iter()
            .all(|b| b.ty.as_deref().is_some_and(is_int_type));
        if !all_int {
            continue;
        }
        if d.contracts.iter().any(|c| c.kind == "requires") {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: is conditional; optimizer laws must hold unconditionally", d.name),
            ));
        }
        let Some(res) = d.result.as_deref() else {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: statement is not an equation", d.name),
            ));
        };
        if res.kind != TermKind::Refine || res.formula.is_none() {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: statement is not an equation", d.name),
            ));
        }
        let f = res.formula.as_ref().unwrap();
        if f.kind != crate::ast::LogicOp::Atom || f.comp != CompOp::Eq {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: statement is not a single equation", d.name),
            ));
        }
    }
    Ok(())
}
