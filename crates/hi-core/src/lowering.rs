//! CORE lowering passes: `monomorphize`, `defunctionalize`, `specialize_known_closures`,
//! `lower_effects`, `erase_proofs`, and `seal`.

use std::collections::VecDeque;

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_hash::{CborEncoder, Hash};
use hi_kernel::ast::{
    Binding, C_FUNCTION_BUILTIN, Case, Ctor, Decl, Grade, KernelError, ModuleData, Pattern,
    PatternKind, Proof, Row, Term, TermKind, builtin_type, con, free_names, int_type,
    pattern_names, pi_head, subst_term, unit_type, unwrap_computation, var_term, visit_terms,
};
use hi_kernel::data_term::DataInfo;
use hi_kernel::{KEnv, ReplayOnlyHooks, decode_module_data};

use crate::closureabi::{
    CODE_FIELD, ENV_FIELD, MODIFIER_EXTERN, build_closure_entries, closure_params, indirect_call,
    passes_closures, split_closure_exports,
};

/// Generated closure data type name (`Fn%`).
pub const FN_DATA_NAME: &str = "Fn%";
/// Opaque field type for defunctionalized closure environments.
pub const FN_OPAQUE: &str = "Fn%opaque";
const CLOSURE_ARG: &str = "f%";
const APPLY_PREFIX: &str = "apply%";

/// Statistics returned by [`lower_effects`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EffectStats {
    pub closures: usize,
    pub known_closures: usize,
    pub handlers: usize,
    pub specialized: usize,
    pub continuations: usize,
}

// ---------------------------------------------------------------------------
// Proof Erasure (`erase_proofs`)
// ---------------------------------------------------------------------------

/// Removes runtime proof terms and declaration proof witnesses (including inside handler clauses),
/// returning `(erased_md, count)`.
pub fn erase_proofs(mut md: ModuleData) -> (ModuleData, usize) {
    let mut erased = 0usize;
    for d in &mut md.decls {
        if let Some(body) = d.body.as_deref_mut() {
            erase_term_in_place(body, &mut erased);
        }
        for c in &mut d.clauses {
            if let Some(body) = c.body.as_deref_mut() {
                erase_term_in_place(body, &mut erased);
            }
        }
        if d.proof.take().is_some() {
            erased += 1;
        }
        if d.decrease_proof.take().is_some() {
            erased += 1;
        }
    }
    md.proofs_erased += erased as u64;
    (md, erased)
}

fn erase_term_in_place(t: &mut Term, count: &mut usize) {
    if matches!(t.kind, TermKind::Proof | TermKind::Assume) {
        *count += 1;
        *t = Term {
            id: t.id,
            span: t.span,
            kind: TermKind::Unit,
            ty: Some(Box::new(unit_type())),
            ..Term::default()
        };
        return;
    }
    t.proof = None;
    for a in &mut t.args {
        erase_term_in_place(a, count);
    }
    for b in &mut t.binds {
        if let Some(bt) = b.ty.as_deref_mut() {
            erase_term_in_place(bt, count);
        }
    }
    for c in &mut t.cases {
        if let Some(b) = c.body.as_deref_mut() {
            erase_term_in_place(b, count);
        }
    }
}

// ---------------------------------------------------------------------------
// Module Interface Seal (`seal`, `interface_seal`)
// ---------------------------------------------------------------------------

/// Hashes the public interface of an encoded CORE/ELAB module (excluding function bodies).
pub fn seal(m: &hi_base::Module) -> Result<Hash, KernelError> {
    let md = decode_module_data(&m.data)?;
    Ok(interface_seal(&md))
}

/// Computes the deterministic canonical-CBOR interface hash of `md`.
pub fn interface_seal(md: &ModuleData) -> Hash {
    Hash::from_cbor(|e: &mut CborEncoder| {
        e.array(md.decls.len());
        for d in &md.decls {
            let mut entries: Vec<(&str, Vec<u8>)> = Vec::with_capacity(11);
            let enc_text = |s: &str| {
                let mut enc = CborEncoder::new();
                enc.text(s);
                enc.into_vec()
            };
            entries.push(("kind", enc_text(&d.kind)));
            entries.push(("name", enc_text(&d.name)));
            entries.push(("grade", enc_text(&d.grade.to_string())));
            if let Some(p) = d.proof.as_deref() {
                let mut enc = CborEncoder::new();
                enc.array(proof_node_count(p));
                append_proof_seal(&mut enc, p);
                entries.push(("proof", enc.into_vec()));
            }
            entries.push(("effect", enc_text(&d.effect.to_string())));
            {
                let mut enc = CborEncoder::new();
                enc.array(d.params.len());
                for b in &d.params {
                    enc.array(3);
                    enc.text(&b.name);
                    enc.text(b.mult.as_str());
                    enc.text(&b.ty.as_deref().map_or_else(String::new, ToString::to_string));
                }
                entries.push(("params", enc.into_vec()));
            }
            entries.push((
                "result",
                enc_text(
                    &d.result
                        .as_deref()
                        .map_or_else(String::new, ToString::to_string),
                ),
            ));
            {
                let mut enc = CborEncoder::new();
                enc.array(d.ops.len() + d.ctors.len() + d.fields.len());
                for op in &d.ops {
                    enc.array(3);
                    enc.text("op");
                    enc.text(&op.name);
                    enc.text(&op.ty.as_deref().map_or_else(String::new, ToString::to_string));
                }
                for c in &d.ctors {
                    enc.array(3);
                    enc.text("ctor");
                    enc.text(&c.name);
                    enc.text(&c.ty.as_deref().map_or_else(String::new, ToString::to_string));
                }
                for f in &d.fields {
                    enc.array(3);
                    enc.text("field");
                    enc.text(&f.name);
                    enc.text(&f.ty.as_deref().map_or_else(String::new, ToString::to_string));
                }
                entries.push(("members", enc.into_vec()));
            }
            {
                let mut enc = CborEncoder::new();
                enc.array(d.contracts.len());
                for c in &d.contracts {
                    enc.array(2);
                    enc.text(&c.kind);
                    enc.text(&c.text);
                }
                entries.push(("contracts", enc.into_vec()));
            }
            {
                let mut enc = CborEncoder::new();
                enc.array(d.modifiers.len());
                for m in &d.modifiers {
                    enc.text(m);
                }
                entries.push(("modifiers", enc.into_vec()));
            }
            {
                let mut enc = CborEncoder::new();
                enc.array(d.attributes.len());
                for a in &d.attributes {
                    enc.text(a);
                }
                entries.push(("attributes", enc.into_vec()));
            }
            // Canonical CBOR key order: by UTF-8 length, then lexicographically.
            entries.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            e.map(entries.len());
            for (k, v_raw) in entries {
                e.text(k);
                e.raw(&v_raw);
            }
        }
    })
}

fn proof_node_count(p: &Proof) -> usize {
    1 + p.args.iter().map(proof_node_count).sum::<usize>()
}

fn append_proof_seal(e: &mut CborEncoder, p: &Proof) {
    let digest = p
        .cert
        .as_deref()
        .map_or(Hash::ZERO, hi_kernel::ast::Certificate::content_hash);
    e.array(3);
    e.text(p.kind.as_str());
    e.text(&p.goal);
    e.bytes(digest.as_bytes());
    for a in &p.args {
        append_proof_seal(e, a);
    }
}

// ---------------------------------------------------------------------------
// Monomorphization & Erasure (`monomorphize`)
// ---------------------------------------------------------------------------

/// Erases multiplicity-0 binders/arguments/witnesses and specializes polymorphic
/// functions, inductive families, typeclass instances, and rank-n arguments into
/// concrete monomorphic declarations.
pub fn monomorphize(md: ModuleData) -> Result<ModuleData, KernelError> {
    let (data_out, out) = {
        let env = KEnv::build(&md, det_map(), &ReplayOnlyHooks);
        let mut decls_by_name: DetHashMap<String, &Decl> = det_map();
        for d in &md.decls {
            if !d.name.is_empty() {
                decls_by_name.entry(d.name.clone()).or_insert(d);
            }
        }

        let mut m = MonoState {
            env: &env,
            decls: decls_by_name,
            done: det_set(),
            queue: VecDeque::new(),
            data_out: Vec::new(),
            out: Vec::new(),
        };

        for d in &md.decls {
            if d.kind == "data" {
                if !m.spec_param_indices(d).is_empty() {
                    continue;
                }
                m.instantiate_family(&d.name, &[])?;
            } else if (d.body.is_some()
                && (!m.spec_param_indices(d).is_empty() || m.on_demand(d)))
                || ((d.kind == "theorem" || d.kind == "lemma") && m.mentions_polymorphic(d))
            {
                continue;
            } else {
                let nd = m.lower_decl(d, &det_map(), &d.name)?;
                m.out.push(nd);
            }
        }

        while let Some(req) = m.queue.pop_front() {
            if let Some(&d) = m.decls.get(&req.name) {
                let nd = m.lower_decl(d, &req.sigma, &req.mangled)?;
                m.out.push(nd);
            }
        }

        (m.data_out, m.out)
    };

    let mut result = md;
    let mut all_decls = data_out;
    all_decls.extend(out);
    result.decls = all_decls;
    Ok(result)
}

struct MonoReq {
    name: String,
    mangled: String,
    sigma: DetHashMap<String, Term>,
}

struct MonoState<'a> {
    env: &'a KEnv<'a>,
    decls: DetHashMap<String, &'a Decl>,
    done: DetHashSet<String>,
    queue: VecDeque<MonoReq>,
    data_out: Vec<Decl>,
    out: Vec<Decl>,
}

impl<'a> MonoState<'a> {
    fn on_demand(&self, d: &Decl) -> bool {
        if d.has_modifier("instance") {
            return true;
        }
        if let Some(dot) = d.name.rfind('.')
            && let Some(info) = self.env.data.get(&d.name[..dot])
        {
            return info.class;
        }
        false
    }

    fn spec_param_indices(&self, d: &Decl) -> Vec<usize> {
        if d.kind == "data" {
            let Some(info) = self.env.data.get(&d.name) else {
                return Vec::new();
            };
            return info
                .params
                .iter()
                .copied()
                .filter(|&i| {
                    info.tele
                        .get(i)
                        .and_then(|b| b.ty.as_deref())
                        .is_some_and(is_sort_type)
                })
                .collect();
        }
        d.params
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                (b.mult == Mult::Erased && b.ty.as_deref().is_some_and(is_sort_type))
                    || b.instance
                    || is_rank_n_param(b)
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn mentions_polymorphic(&self, d: &Decl) -> bool {
        !self.spec_param_indices(d).is_empty()
    }

    fn instantiate_family(&mut self, name: &str, type_args: &[Term]) -> Result<String, KernelError> {
        let mangled = mangle_name(name, type_args);
        if !self.done.insert(mangled.clone()) {
            return Ok(mangled);
        }
        let Some(&orig) = self.decls.get(name) else {
            return Ok(mangled);
        };
        let Some(info) = self.env.data.get(name) else {
            return Ok(mangled);
        };
        let mut sigma = det_map();
        let spec_idxs = self.spec_param_indices(orig);
        for (&pi, arg) in spec_idxs.iter().zip(type_args) {
            if let Some(b) = info.tele.get(pi) {
                sigma.insert(b.name.clone(), arg.clone());
            }
        }
        let mut nd = orig.clone();
        nd.name = mangled.clone();
        nd.params.clear();
        nd.ctors = Vec::with_capacity(orig.ctors.len());
        for c in &orig.ctors {
            let cmangled = mangle_name(&c.name, type_args);
            let mut cty = c.ty.as_deref().cloned().unwrap_or_else(unit_type);
            for (k, v) in &sigma {
                cty = subst_term(&cty, k, v);
            }
            let erased_ty = self.erase_pi_type(&cty)?;
            nd.ctors.push(Ctor {
                name: cmangled,
                ty: Some(Box::new(erased_ty)),
                span: c.span,
            });
        }
        self.data_out.push(nd);
        Ok(mangled)
    }

    fn queue_fn(&mut self, name: &str, spec_args: &[Term]) -> Result<String, KernelError> {
        let mangled = mangle_name(name, spec_args);
        if !self.done.insert(mangled.clone()) {
            return Ok(mangled);
        }
        let Some(&d) = self.decls.get(name) else {
            return Ok(mangled);
        };
        let spec_idxs = self.spec_param_indices(d);
        let mut sigma = det_map();
        for (&pi, arg) in spec_idxs.iter().zip(spec_args) {
            if let Some(b) = d.params.get(pi) {
                sigma.insert(b.name.clone(), arg.clone());
            }
        }
        self.queue.push_back(MonoReq {
            name: name.to_string(),
            mangled: mangled.clone(),
            sigma,
        });
        Ok(mangled)
    }

    fn lower_decl(
        &mut self,
        d: &Decl,
        sigma: &DetHashMap<String, Term>,
        mangled: &str,
    ) -> Result<Decl, KernelError> {
        let mut nd = d.clone();
        nd.name = mangled.to_string();
        let spec_set: DetHashSet<usize> = self.spec_param_indices(d).into_iter().collect();

        // Keep only runtime non-specialized parameters.
        let mut kept_params = Vec::new();
        for (i, b) in d.params.iter().enumerate() {
            if spec_set.contains(&i) || b.mult == Mult::Erased {
                continue;
            }
            let mut nb = b.clone();
            if let Some(bt) = b.ty.as_deref() {
                let subbed = subst_all(bt, sigma);
                nb.ty = Some(Box::new(self.lower_type(&subbed)?));
            }
            kept_params.push(nb);
        }
        nd.params = kept_params;
        if let Some(res) = d.result.as_deref() {
            let subbed = subst_all(res, sigma);
            nd.result = Some(Box::new(self.lower_type(&subbed)?));
        }
        if let Some(body) = d.body.as_deref() {
            let subbed = subst_all(body, sigma);
            nd.body = Some(Box::new(self.lower_term(&subbed)?));
        }
        nd.clauses = d
            .clauses
            .iter()
            .map(|c| {
                let mut nc = c.clone();
                if let Some(b) = c.body.as_deref() {
                    let subbed = subst_all(b, sigma);
                    nc.body = Some(Box::new(self.lower_term(&subbed)?));
                }
                Ok(nc)
            })
            .collect::<Result<Vec<_>, KernelError>>()?;
        Ok(nd)
    }

    fn erase_pi_type(&mut self, ty: &Term) -> Result<Term, KernelError> {
        if ty.kind == TermKind::Pi && !ty.binds.is_empty() && !ty.args.is_empty() {
            let b = &ty.binds[0];
            if b.mult == Mult::Erased || b.instance {
                return self.erase_pi_type(&ty.args[0]);
            }
            let mut nb = b.clone();
            if let Some(bt) = b.ty.as_deref() {
                nb.ty = Some(Box::new(self.lower_type(bt)?));
            }
            let rest = self.erase_pi_type(&ty.args[0])?;
            return Ok(Term {
                kind: TermKind::Pi,
                binds: vec![nb],
                args: vec![rest],
                effect: ty.effect.clone(),
                grade: ty.grade.clone(),
                ty: ty.ty.clone(),
                ..Term::default()
            });
        }
        self.lower_type(ty)
    }

    fn lower_type(&mut self, t: &Term) -> Result<Term, KernelError> {
        match t.kind {
            TermKind::Con => {
                if let Some(info) = self.env.data.get(&t.name)
                    && !info.params.is_empty()
                {
                    let mut type_args = Vec::new();
                    for &pi in &info.params {
                        if info
                            .tele
                            .get(pi)
                            .and_then(|b| b.ty.as_deref())
                            .is_some_and(is_sort_type)
                            && let Some(a) = t.args.get(pi)
                        {
                            type_args.push(self.lower_type(a)?);
                        }
                    }
                    if !type_args.is_empty() {
                        let mangled = self.instantiate_family(&t.name, &type_args)?;
                        return Ok(Term {
                            kind: TermKind::Con,
                            name: mangled,
                            span: t.span,
                            ..Term::default()
                        });
                    }
                }
                let mut out = t.clone();
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.lower_type(a))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(out)
            }
            TermKind::Pi | TermKind::Sigma => {
                let mut out = t.clone();
                out.binds = t
                    .binds
                    .iter()
                    .filter(|b| b.mult != Mult::Erased)
                    .map(|b| {
                        let mut nb = b.clone();
                        if let Some(bt) = b.ty.as_deref() {
                            nb.ty = Some(Box::new(self.lower_type(bt)?));
                        }
                        Ok(nb)
                    })
                    .collect::<Result<Vec<_>, KernelError>>()?;
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.lower_type(a))
                    .collect::<Result<Vec<_>, _>>()?;
                if out.binds.is_empty() && out.args.len() == 1 {
                    return Ok(out.args.remove(0));
                }
                Ok(out)
            }
            TermKind::Computation | TermKind::GradeAnn | TermKind::Refine => {
                let mut out = t.clone();
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.lower_type(a))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(out)
            }
            _ => Ok(t.clone()),
        }
    }

    fn lower_term(&mut self, t: &Term) -> Result<Term, KernelError> {
        // Reduce class method projections of known instances before lowering.
        if let Some(reduced) = self.project_instance(t) {
            return self.lower_term(&reduced);
        }

        match t.kind {
            TermKind::Let if !t.binds.is_empty() && t.args.len() == 2 => {
                if t.binds[0].mult == Mult::Erased {
                    return self.lower_term(&t.args[1]);
                }
                let mut out = t.clone();
                let mut nb = t.binds[0].clone();
                if let Some(bt) = nb.ty.as_deref() {
                    nb.ty = Some(Box::new(self.lower_type(bt)?));
                }
                out.binds = vec![nb];
                out.args = vec![self.lower_term(&t.args[0])?, self.lower_term(&t.args[1])?];
                if let Some(ty) = t.ty.as_deref() {
                    out.ty = Some(Box::new(self.lower_type(ty)?));
                }
                Ok(out)
            }
            TermKind::Lam => {
                let kept_binds: Vec<Binding> = t
                    .binds
                    .iter()
                    .filter(|b| b.mult != Mult::Erased)
                    .map(|b| {
                        let mut nb = b.clone();
                        if let Some(bt) = b.ty.as_deref() {
                            nb.ty = Some(Box::new(self.lower_type(bt)?));
                        }
                        Ok(nb)
                    })
                    .collect::<Result<Vec<_>, KernelError>>()?;
                let body = self.lower_term(&t.args[0])?;
                if kept_binds.is_empty() {
                    return Ok(body);
                }
                let mut out = t.clone();
                out.binds = kept_binds;
                out.args = vec![body];
                if let Some(ty) = t.ty.as_deref() {
                    out.ty = Some(Box::new(self.lower_type(ty)?));
                }
                Ok(out)
            }
            TermKind::App if !t.args.is_empty() => {
                // Flatten nested applications `App [App [f, a..], b..]` -> `App [f, a.., b..]`.
                if t.args[0].kind == TermKind::App && !t.args[0].args.is_empty() {
                    let mut flat = t.args[0].args.clone();
                    flat.extend_from_slice(&t.args[1..]);
                    let next = Term {
                        kind: TermKind::App,
                        args: flat,
                        ty: t.ty.clone(),
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    };
                    return self.lower_term(&next);
                }

                // β-reduce lambda applications directly: erased binders substitute directly;
                // runtime binders lower to `Let` bindings so no `App(Lam, ...)` reaches MIR.
                if t.args[0].kind == TermKind::Lam
                    && !t.args[0].binds.is_empty()
                    && t.args.len() >= 2
                {
                    let b0 = t.args[0].binds[0].clone();
                    let lam_body = if t.args[0].binds.len() == 1 {
                        t.args[0].args[0].clone()
                    } else {
                        let mut rem_lam = t.args[0].clone();
                        rem_lam.binds.remove(0);
                        rem_lam
                    };
                    if b0.mult == Mult::Erased {
                        let subbed = subst_term(&lam_body, &b0.name, &t.args[1]);
                        if t.args.len() == 2 {
                            return self.lower_term(&subbed);
                        }
                        let mut rest_args = vec![subbed];
                        rest_args.extend_from_slice(&t.args[2..]);
                        let next = Term {
                            kind: TermKind::App,
                            args: rest_args,
                            ty: t.ty.clone(),
                            effect: t.effect.clone(),
                            grade: t.grade.clone(),
                            span: t.span,
                            ..Term::default()
                        };
                        return self.lower_term(&next);
                    }
                    let cont = if t.args.len() == 2 {
                        lam_body
                    } else {
                        let mut rest_args = vec![lam_body];
                        rest_args.extend_from_slice(&t.args[2..]);
                        Term {
                            kind: TermKind::App,
                            args: rest_args,
                            ty: t.ty.clone(),
                            effect: t.effect.clone(),
                            grade: t.grade.clone(),
                            span: t.span,
                            ..Term::default()
                        }
                    };
                    let let_term = Term {
                        kind: TermKind::Let,
                        binds: vec![b0],
                        args: vec![t.args[1].clone(), cont],
                        ty: t.ty.clone(),
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    };
                    return self.lower_term(&let_term);
                }

                // Constructor application: mangle by data family type arguments & erase mult-0 args.
                if t.args[0].kind == TermKind::Var
                    && let Some(ci) = self.env.ctor_info.get(&t.args[0].name)
                {
                    let info = self.env.data.get(&ci.data_name).unwrap();
                    let n_params = ci.params.len();
                    let n_locals = ci.locals.len();
                    let mut type_args = Vec::new();
                    for (j, pb) in ci.params.iter().enumerate() {
                        if pb.ty.as_deref().is_some_and(is_sort_type)
                            && let Some(a) = t.args.get(1 + j)
                        {
                            type_args.push(self.lower_type(a)?);
                        }
                    }
                    let _ = self.instantiate_family(&info.name, &type_args)?;
                    let cmangled = mangle_name(&ci.name, &type_args);
                    let mut new_args = vec![var_term(&cmangled)];
                    let skip = n_params + n_locals;
                    for (j, a) in t.args.iter().skip(1 + skip).enumerate() {
                        if ci.fields.get(j).is_some_and(|f| f.mult == Mult::Erased) {
                            continue;
                        }
                        new_args.push(self.lower_term(a)?);
                    }
                    let ty = t
                        .ty
                        .as_deref()
                        .map(|tt| self.lower_type(tt))
                        .transpose()?
                        .map(Box::new);
                    if new_args.len() == 1 {
                        return Ok(Term {
                            kind: TermKind::Var,
                            name: cmangled,
                            ty,
                            span: t.span,
                            ..Term::default()
                        });
                    }
                    return Ok(Term {
                        kind: TermKind::App,
                        args: new_args,
                        ty,
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    });
                }

                // Declared function call: specialize on type/instance/rank-n args & erase mult-0 args.
                if t.args[0].kind == TermKind::Var
                    && let Some(&callee) = self.decls.get(&t.args[0].name)
                    && callee.kind == "fn"
                {
                    let spec_idxs = self.spec_param_indices(callee);
                    let spec_set: DetHashSet<usize> = spec_idxs.iter().copied().collect();
                    let has_enough = spec_idxs.iter().all(|&i| 1 + i < t.args.len());
                    if has_enough && (!spec_idxs.is_empty() || self.on_demand(callee)) {
                        let mut spec_args = Vec::with_capacity(spec_idxs.len());
                        for &si in &spec_idxs {
                            let raw = &t.args[1 + si];
                            let lowered = if callee.params[si].mult == Mult::Erased {
                                self.lower_type(raw)?
                            } else if is_rank_n_param(&callee.params[si]) {
                                raw.clone()
                            } else {
                                self.lower_term(raw)?
                            };
                            spec_args.push(lowered);
                        }
                        let mangled = self.queue_fn(&callee.name, &spec_args)?;
                        let mut new_args = vec![var_term(&mangled)];
                        for (i, a) in t.args[1..].iter().enumerate() {
                            if spec_set.contains(&i)
                                || callee.params.get(i).is_some_and(|b| b.mult == Mult::Erased)
                            {
                                continue;
                            }
                            new_args.push(self.lower_term(a)?);
                        }
                        let ty = t
                            .ty
                            .as_deref()
                            .map(|tt| self.lower_type(tt))
                            .transpose()?
                            .map(Box::new);
                        if new_args.len() == 1 {
                            return Ok(Term {
                                kind: TermKind::Var,
                                name: mangled,
                                ty,
                                effect: t.effect.clone(),
                                grade: t.grade.clone(),
                                span: t.span,
                                ..Term::default()
                            });
                        }
                        return Ok(Term {
                            kind: TermKind::App,
                            args: new_args,
                            ty,
                            effect: t.effect.clone(),
                            grade: t.grade.clone(),
                            span: t.span,
                            ..Term::default()
                        });
                    }
                    // Monomorphic function with erased (non-sort) params (e.g. proof args).
                    let mut new_args = vec![self.lower_term(&t.args[0])?];
                    for (i, a) in t.args[1..].iter().enumerate() {
                        if callee.params.get(i).is_some_and(|b| b.mult == Mult::Erased) {
                            continue;
                        }
                        new_args.push(self.lower_term(a)?);
                    }
                    let ty = t
                        .ty
                        .as_deref()
                        .map(|tt| self.lower_type(tt))
                        .transpose()?
                        .map(Box::new);
                    if new_args.len() == 1 {
                        let mut head = new_args.remove(0);
                        head.ty = ty;
                        return Ok(head);
                    }
                    return Ok(Term {
                        kind: TermKind::App,
                        args: new_args,
                        ty,
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    });
                }

                // Builtin application: drop erased leading type arguments.
                if t.args[0].kind == TermKind::Var
                    && let Some(bty) = builtin_type(&t.args[0].name)
                {
                    let mut cur = bty;
                    let mut erased_mask = Vec::new();
                    while let Some((b, rest)) = pi_head(unwrap_computation(&cur)) {
                        erased_mask.push(b.mult == Mult::Erased);
                        cur = rest;
                    }
                    let mut new_args = vec![t.args[0].clone()];
                    for (i, a) in t.args[1..].iter().enumerate() {
                        if erased_mask.get(i).copied().unwrap_or(false) {
                            continue;
                        }
                        new_args.push(self.lower_term(a)?);
                    }
                    let ty = t
                        .ty
                        .as_deref()
                        .map(|tt| self.lower_type(tt))
                        .transpose()?
                        .map(Box::new);
                    return Ok(Term {
                        kind: TermKind::App,
                        args: new_args,
                        ty,
                        effect: t.effect.clone(),
                        grade: t.grade.clone(),
                        span: t.span,
                        ..Term::default()
                    });
                }

                let mut out = t.clone();
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.lower_term(a))
                    .collect::<Result<Vec<_>, _>>()?;
                if let Some(ty) = t.ty.as_deref() {
                    out.ty = Some(Box::new(self.lower_type(ty)?));
                }
                Ok(out)
            }
            TermKind::Match if !t.args.is_empty() => {
                let scrut = self.lower_term(&t.args[0])?;
                let mut scrut_type_args = t.args[0]
                    .ty
                    .as_deref()
                    .or(scrut.ty.as_deref())
                    .map(|st| self.extract_family_type_args(unwrap_computation(st)))
                    .transpose()?
                    .unwrap_or_default();
                // If scrutinee lowered to a concrete constructor application, match directly or
                // recover its family type suffix for dictionary projections like `Display.mk`.
                let scrut_ctor: Option<(&str, &[Term])> = match scrut.kind {
                    TermKind::Var => Some((scrut.name.as_str(), &[])),
                    TermKind::App
                        if !scrut.args.is_empty() && scrut.args[0].kind == TermKind::Var =>
                    {
                        Some((scrut.args[0].name.as_str(), &scrut.args[1..]))
                    }
                    _ => None,
                };
                if let Some((cname, cargs)) = scrut_ctor {
                    for c in &t.cases {
                        if let Some(ref pat) = c.pattern
                            && pat.kind == PatternKind::Ctor
                            && let Some(ci) = self.env.ctor_info.get(&pat.name)
                            && (cname == pat.name
                                || cname
                                    .strip_prefix(&pat.name)
                                    .is_some_and(|rest| rest.starts_with('%')))
                        {
                            let rt_pats: Vec<&Pattern> = pat
                                .args
                                .iter()
                                .skip(pat.implicit)
                                .enumerate()
                                .filter(|(j, _)| {
                                    ci.fields.get(*j).is_none_or(|f| f.mult != Mult::Erased)
                                })
                                .map(|(_, a)| a)
                                .collect();
                            if rt_pats.len() == cargs.len()
                                && rt_pats.iter().all(|p| {
                                    matches!(p.kind, PatternKind::Var | PatternKind::Wildcard)
                                })
                                && let Some(mut body) = c.body.as_deref().cloned()
                            {
                                body = self.lower_term(&body)?;
                                for (p, arg) in rt_pats.iter().zip(cargs) {
                                    if p.kind == PatternKind::Var && !p.name.is_empty() {
                                        body = subst_term(&body, &p.name, arg);
                                    }
                                }
                                return Ok(body);
                            }
                        }
                    }
                }
                // Ensure the matched data family is instantiated in `data_out`.
                for c in &t.cases {
                    if let Some(ref pat) = c.pattern
                        && pat.kind == PatternKind::Ctor
                        && let Some(ci) = self.env.ctor_info.get(&pat.name)
                    {
                        if scrut_type_args.is_empty()
                            && let Some(st) = scrut.ty.as_deref().map(unwrap_computation)
                            && st.kind == TermKind::Con
                            && let Some(suffix) = st.name.strip_prefix(&ci.data_name)
                            && let Some(rest) = suffix.strip_prefix('%')
                            && !rest.is_empty()
                        {
                            scrut_type_args = vec![Term {
                                kind: TermKind::Con,
                                name: rest.to_string(),
                                ..Term::default()
                            }];
                        }
                        let _ = self.instantiate_family(&ci.data_name, &scrut_type_args)?;
                    }
                }
                let mut cases = Vec::with_capacity(t.cases.len());
                for c in &t.cases {
                    let pat = c
                        .pattern
                        .as_ref()
                        .map(|p| self.lower_pattern(p, &scrut_type_args));
                    let body = c
                        .body
                        .as_deref()
                        .map(|b| self.lower_term(b))
                        .transpose()?
                        .map(Box::new);
                    cases.push(Case {
                        pattern: pat,
                        body,
                        span: c.span,
                    });
                }
                let mut out = t.clone();
                out.args = vec![scrut];
                out.cases = cases;
                if let Some(ty) = t.ty.as_deref() {
                    out.ty = Some(Box::new(self.lower_type(ty)?));
                }
                Ok(out)
            }
            _ => {
                let mut out = t.clone();
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.lower_term(a))
                    .collect::<Result<Vec<_>, _>>()?;
                for c in &mut out.cases {
                    if let Some(b) = c.body.as_deref() {
                        c.body = Some(Box::new(self.lower_term(b)?));
                    }
                }
                if let Some(ty) = t.ty.as_deref() {
                    out.ty = Some(Box::new(self.lower_type(ty)?));
                }
                Ok(out)
            }
        }
    }

    fn extract_family_type_args(&mut self, ty: &Term) -> Result<Vec<Term>, KernelError> {
        if ty.kind != TermKind::Con {
            return Ok(Vec::new());
        }
        let Some(info) = self.env.data.get(&ty.name) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for &pi in &info.params {
            if info
                .tele
                .get(pi)
                .and_then(|b| b.ty.as_deref())
                .is_some_and(is_sort_type)
                && let Some(a) = ty.args.get(pi)
            {
                out.push(self.lower_type(a)?);
            }
        }
        Ok(out)
    }

    fn lower_pattern(&self, p: &Pattern, type_args: &[Term]) -> Pattern {
        let mut out = p.clone();
        if p.kind == PatternKind::Ctor {
            if let Some(ci) = self.env.ctor_info.get(&p.name) {
                out.name = mangle_name(&p.name, type_args);
                let rt_args: Vec<Pattern> = p
                    .args
                    .iter()
                    .skip(p.implicit)
                    .enumerate()
                    .filter(|(j, _)| ci.fields.get(*j).is_none_or(|f| f.mult != Mult::Erased))
                    .map(|(_, a)| self.lower_pattern(a, &[]))
                    .collect();
                out.args = rt_args;
                out.implicit = 0;
            }
        } else {
            out.args = p.args.iter().map(|a| self.lower_pattern(a, &[])).collect();
        }
        out
    }

    fn project_instance(&self, t: &Term) -> Option<Term> {
        if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
            return None;
        }
        let dot = t.args[0].name.rfind('.')?;
        let info = self.env.data.get(&t.args[0].name[..dot])?;
        if !info.class || info.ctors.len() != 1 {
            return None;
        }
        let ci = self.env.ctor_info.get(&info.ctors[0])?;
        let fname = &t.args[0].name[dot + 1..];
        let fidx = ci.fields.iter().position(|f| f.name == fname)?;
        let inst_pos = 1 + info.tele.len();
        if t.args.len() <= inst_pos {
            return None;
        }
        let fields = self.instance_fields(&t.args[inst_pos], 0)?;
        let f = fields.get(fidx)?.clone();
        let rest = &t.args[inst_pos + 1..];
        if rest.is_empty() {
            return Some(f);
        }
        let mut args = if f.kind == TermKind::App {
            f.args
        } else {
            vec![f]
        };
        args.extend_from_slice(rest);
        Some(Term {
            kind: TermKind::App,
            args,
            ty: t.ty.clone(),
            effect: t.effect.clone(),
            grade: t.grade.clone(),
            span: t.span,
            ..Term::default()
        })
    }

    fn instance_fields(&self, self_t: &Term, depth: usize) -> Option<Vec<Term>> {
        if depth > 16 {
            return None;
        }
        let (head, args): (&Term, &[Term]) = if self_t.kind == TermKind::App && !self_t.args.is_empty()
        {
            (&self_t.args[0], &self_t.args[1..])
        } else {
            (self_t, &[])
        };
        if head.kind != TermKind::Var {
            return None;
        }
        if let Some(dot) = head.name.rfind('.')
            && let Some(info) = self.env.data.get(&head.name[..dot])
            && info.class
            && info.ctors.len() == 1
            && args.len() == info.tele.len() + 1
        {
            let ci = self.env.ctor_info.get(&info.ctors[0])?;
            let fidx = ci
                .fields
                .iter()
                .position(|f| f.name == head.name[dot + 1..])?;
            let fields = self.instance_fields(&args[info.tele.len()], depth + 1)?;
            return self.instance_fields(fields.get(fidx)?, depth + 1);
        }
        let &d = self.decls.get(&head.name)?;
        if !d.has_modifier("instance") || args.len() != d.params.len() {
            return None;
        }
        let body = d.body.as_deref()?;
        if body.kind != TermKind::App || body.args.is_empty() || body.args[0].kind != TermKind::Var {
            return None;
        }
        let ci = self.env.ctor_info.get(&body.args[0].name)?;
        let info: &DataInfo = self.env.data.get(&ci.data_name)?;
        if !info.class || body.args.len() != 1 + ci.params.len() + ci.fields.len() {
            return None;
        }
        let mut sub = det_map();
        for (b, a) in d.params.iter().zip(args) {
            sub.insert(b.name.clone(), a.clone());
        }
        Some(
            body.args[1 + ci.params.len()..]
                .iter()
                .map(|f| subst_all(f, &sub))
                .collect(),
        )
    }
}

fn is_sort_type(t: &Term) -> bool {
    matches!(t.kind, TermKind::Type | TermKind::Prop | TermKind::SProp)
}

fn is_rank_n_param(b: &Binding) -> bool {
    if b.mult == Mult::Erased || b.instance {
        return false;
    }
    b.ty.as_deref().is_some_and(|t| {
        pi_head(unwrap_computation(t))
            .is_some_and(|(h, _)| h.mult == Mult::Erased && h.ty.as_deref().is_some_and(is_sort_type))
    })
}

fn subst_all(t: &Term, sigma: &DetHashMap<String, Term>) -> Term {
    let mut cur = t.clone();
    for (k, v) in sigma {
        cur = subst_term(&cur, k, v);
    }
    cur
}

fn mangle_name(base: &str, args: &[Term]) -> String {
    if args.is_empty() {
        return base.to_string();
    }
    let mut out = base.to_string();
    for a in args {
        out.push('%');
        let s = a.to_string();
        for ch in s.chars() {
            if ch.is_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Reynolds Defunctionalization (`defunctionalize`) & Known-Closure Specialization
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ClosureDesc {
    name: String,
    fields: Vec<String>,
    types: Vec<Option<Term>>,
    arity: usize,
    lambda: Option<Term>,
    global: Option<String>,
    base_idx: Option<usize>,
    caps: Vec<String>,
    imported: bool,
    row: Row,
}

/// Whole-program Reynolds defunctionalization with partial application (under-application),
/// over-application splitting, and C22 cross-object/C callback closure ABI (`closure%entry%k`).
pub fn defunctionalize(md: ModuleData) -> Result<(ModuleData, usize), KernelError> {
    let mut out = md;
    let mut st = DefuncState {
        fns: det_map(),
        closures: Vec::new(),
        globals: det_map(),
        partial: det_map(),
        arities: det_set(),
        entries: det_set(),
    };

    // C22 Closure ABI: split exported functions taking closures into `(code, env)` wrappers
    // + `name%ho`, and clear bodies of `extern` closure-passing declarations.
    split_closure_exports(&mut out, |arity, row| {
        st.new_closure(ClosureDesc {
            name: String::new(),
            fields: vec![CODE_FIELD.to_string(), ENV_FIELD.to_string()],
            types: vec![Some(int_type()), Some(int_type())],
            arity,
            lambda: None,
            global: None,
            base_idx: None,
            caps: Vec::new(),
            imported: true,
            row,
        })
    });
    for d in &mut out.decls {
        if d.kind == "fn" && d.has_modifier(MODIFIER_EXTERN) && passes_closures(d) {
            d.body = None;
            d.clauses.clear();
        }
    }
    for d in &out.decls {
        if d.kind == "fn" {
            st.fns.insert(d.name.clone(), d.clone());
        }
    }

    for d in &mut out.decls {
        let mut scope: DetHashSet<String> = d.params.iter().map(|p| p.name.clone()).collect();
        if let Some(body) = d.body.as_deref_mut() {
            *body = st.rewrite(body, &scope)?;
        }
        for c in &mut d.clauses {
            let mut cscope = scope.clone();
            for p in c.patterns.iter().flatten() {
                pattern_names(p, &mut cscope);
            }
            if let Some(b) = c.body.as_deref_mut() {
                *b = st.rewrite(b, &cscope)?;
            }
        }
        scope.clear();
    }

    if st.closures.is_empty() {
        return Ok((out, 0));
    }

    let entries = {
        let entry_set = st.entries.clone();
        build_closure_entries(&entry_set, |head, args| st.apply_call(head, args))
    };
    let applies = st.apply_functions()?;
    let created = st.closures.len();
    out.decls.push(st.build_fn_data_decl());
    out.decls.extend(applies);
    out.decls.extend(entries);
    Ok((out, created))
}

struct DefuncState {
    fns: DetHashMap<String, Decl>,
    closures: Vec<ClosureDesc>,
    globals: DetHashMap<String, usize>,
    partial: DetHashMap<(usize, usize), usize>, // (base_idx, k) -> partial_idx
    arities: DetHashSet<usize>,
    entries: DetHashSet<usize>,
}

impl DefuncState {
    fn new_closure(&mut self, mut c: ClosureDesc) -> String {
        let idx = self.closures.len();
        c.name = format!("Clo%{idx}");
        let name = c.name.clone();
        self.closures.push(c);
        name
    }

    fn is_global_fn(&self, name: &str, scope: &DetHashSet<String>) -> bool {
        self.fns.contains_key(name) && !scope.contains(name)
    }

    fn global_closure(&mut self, name: &str) -> String {
        if let Some(&idx) = self.globals.get(name) {
            return self.closures[idx].name.clone();
        }
        let arity = self.fns[name].params.len();
        let idx = self.closures.len();
        let cname = self.new_closure(ClosureDesc {
            name: String::new(),
            fields: Vec::new(),
            types: Vec::new(),
            arity,
            lambda: None,
            global: Some(name.to_string()),
            base_idx: None,
            caps: Vec::new(),
            imported: false,
            row: Row::empty(),
        });
        self.globals.insert(name.to_string(), idx);
        cname
    }

    fn apply_call(&mut self, head: Term, mut args: Vec<Term>) -> Term {
        let k = args.len();
        self.arities.insert(k);
        let mut full = Vec::with_capacity(k + 2);
        full.push(var_term(format!("{APPLY_PREFIX}{k}")));
        full.push(head);
        full.append(&mut args);
        Term {
            kind: TermKind::App,
            args: full,
            ..Term::default()
        }
    }

    fn rewrite(&mut self, t: &Term, scope: &DetHashSet<String>) -> Result<Term, KernelError> {
        if t.is_type() {
            return Ok(t.clone());
        }
        match t.kind {
            TermKind::Lam => {
                if t.args.len() != 1 || t.binds.is_empty() {
                    return Err(KernelError::msg("core: defunctionalize: malformed lambda"));
                }
                let mut inner_scope = scope.clone();
                for b in &t.binds {
                    inner_scope.insert(b.name.clone());
                }
                let body = self.rewrite(&t.args[0], &inner_scope)?;
                let mut lam_rewritten = t.clone();
                lam_rewritten.args = vec![body];

                let mut free = det_set();
                free_names(&lam_rewritten, &mut free);
                let mut captures: Vec<String> =
                    free.into_iter().filter(|n| scope.contains(n)).collect();
                captures.sort_unstable();
                let types = occurrence_types(&lam_rewritten, &captures);
                let arity = lam_rewritten.binds.len();

                let cname = self.new_closure(ClosureDesc {
                    name: String::new(),
                    fields: captures.clone(),
                    types,
                    arity,
                    lambda: Some(lam_rewritten),
                    global: None,
                    base_idx: None,
                    caps: Vec::new(),
                    imported: false,
                    row: Row::empty(),
                });
                if captures.is_empty() {
                    Ok(Term {
                        kind: TermKind::Var,
                        name: cname,
                        ty: Some(Box::new(con(FN_DATA_NAME))),
                        span: t.span,
                        ..Term::default()
                    })
                } else {
                    let mut args = vec![var_term(&cname)];
                    for cap in captures {
                        args.push(var_term(&cap));
                    }
                    Ok(Term {
                        kind: TermKind::App,
                        args,
                        ty: Some(Box::new(con(FN_DATA_NAME))),
                        span: t.span,
                        ..Term::default()
                    })
                }
            }
            TermKind::Var if !scope.contains(&t.name) => {
                if let Some(d) = self.fns.get(&t.name)
                    && !d.params.is_empty()
                {
                    let cname = self.global_closure(&t.name);
                    return Ok(Term {
                        kind: TermKind::Var,
                        name: cname,
                        ty: Some(Box::new(con(FN_DATA_NAME))),
                        span: t.span,
                        ..Term::default()
                    });
                }
                Ok(t.clone())
            }
            TermKind::App if !t.args.is_empty() => {
                // `c_function f` names a top-level function for C FFI, not a closure value.
                if t.args[0].kind == TermKind::Var
                    && t.args[0].name == C_FUNCTION_BUILTIN
                    && !scope.contains(&t.args[0].name)
                {
                    return Ok(t.clone());
                }
                let mut rw_args = Vec::with_capacity(t.args.len() - 1);
                for a in &t.args[1..] {
                    rw_args.push(self.rewrite(a, scope)?);
                }
                let head = &t.args[0];
                if head.kind == TermKind::Var && self.is_global_fn(&head.name, scope) {
                    let fn_decl = self.fns[&head.name].clone();
                    if rw_args.len() == fn_decl.params.len() || has_implicit(&fn_decl) {
                        if passes_closures(&fn_decl) {
                            for k in closure_params(&fn_decl) {
                                if k > 0 {
                                    self.entries.insert(k);
                                    self.arities.insert(k);
                                }
                            }
                        }
                        let mut out = t.clone();
                        out.args = Vec::with_capacity(1 + rw_args.len());
                        out.args.push(head.clone());
                        out.args.extend(rw_args);
                        return Ok(out);
                    }
                    // Under-application (rw_args.len() < arity) or over-application (> arity):
                    // route through `apply%k` on the global closure constructor!
                    let gname = self.global_closure(&head.name);
                    let mut call = self.apply_call(var_term(gname), rw_args);
                    call.ty = t.ty.clone();
                    call.effect = t.effect.clone();
                    call.grade = t.grade.clone();
                    call.span = t.span;
                    return Ok(call);
                }
                if head.kind == TermKind::Var
                    && head.name == "spawn"
                    && !scope.contains(&head.name)
                    && !self.fns.contains_key(&head.name)
                {
                    self.arities.insert(1);
                }
                if head.kind == TermKind::Var && !scope.contains(&head.name) {
                    // Constructor, builtin, or declared operation.
                    let mut out = t.clone();
                    out.args = Vec::with_capacity(1 + rw_args.len());
                    out.args.push(head.clone());
                    out.args.extend(rw_args);
                    return Ok(out);
                }
                let h = self.rewrite(head, scope)?;
                let mut call = self.apply_call(h, rw_args);
                call.ty = t.ty.clone();
                call.effect = t.effect.clone();
                call.grade = t.grade.clone();
                call.span = t.span;
                Ok(call)
            }
            TermKind::Let if !t.binds.is_empty() && t.args.len() == 2 => {
                let v = self.rewrite(&t.args[0], scope)?;
                let mut inner = scope.clone();
                for b in &t.binds {
                    inner.insert(b.name.clone());
                }
                let b = self.rewrite(&t.args[1], &inner)?;
                let mut out = t.clone();
                out.args = vec![v, b];
                Ok(out)
            }
            _ => {
                let mut inner = scope.clone();
                for b in &t.binds {
                    inner.insert(b.name.clone());
                }
                let mut out = t.clone();
                out.args = t
                    .args
                    .iter()
                    .map(|a| self.rewrite(a, &inner))
                    .collect::<Result<Vec<_>, _>>()?;
                for c in &mut out.cases {
                    let mut cscope = inner.clone();
                    if let Some(ref p) = c.pattern {
                        pattern_names(p, &mut cscope);
                    }
                    if let Some(b) = c.body.as_deref() {
                        c.body = Some(Box::new(self.rewrite(b, &cscope)?));
                    }
                }
                Ok(out)
            }
        }
    }

    fn param_types(&self, idx: usize) -> Vec<Option<Term>> {
        let c = &self.closures[idx];
        let mut out = vec![None; c.arity];
        if let Some(ref lam) = c.lambda {
            for (i, b) in lam.binds.iter().enumerate() {
                if i < out.len() {
                    out[i] = b.ty.as_deref().cloned();
                }
            }
        } else if let Some(ref g) = c.global {
            if let Some(d) = self.fns.get(g) {
                for (i, p) in d.params.iter().enumerate() {
                    if i < out.len() {
                        out[i] = p.ty.as_deref().cloned();
                    }
                }
            }
        } else if let Some(bidx) = c.base_idx {
            let base = self.param_types(bidx);
            let skip = base.len().saturating_sub(c.arity);
            for (dst, src) in out.iter_mut().zip(base.into_iter().skip(skip)) {
                *dst = src;
            }
        }
        out
    }

    fn partial_of(&mut self, base_idx: usize, k: usize) -> usize {
        if let Some(&pidx) = self.partial.get(&(base_idx, k)) {
            return pidx;
        }
        let base_fields = self.closures[base_idx].fields.clone();
        let base_types = self.closures[base_idx].types.clone();
        let base_arity = self.closures[base_idx].arity;
        let ptypes = self.param_types(base_idx);
        let pidx = self.closures.len();
        let pname = format!("Clo%{pidx}");
        let caps: Vec<String> = (0..k).map(|i| format!("{pname}%c{i}")).collect();
        let mut fields = base_fields;
        fields.extend(caps.iter().cloned());
        let mut types = base_types;
        types.extend(ptypes.into_iter().take(k));
        self.closures.push(ClosureDesc {
            name: pname,
            fields,
            types,
            arity: base_arity - k,
            lambda: None,
            global: None,
            base_idx: Some(base_idx),
            caps,
            imported: false,
            row: Row::empty(),
        });
        self.partial.insert((base_idx, k), pidx);
        pidx
    }

    fn saturated(&self, idx: usize, args: Vec<Term>) -> Term {
        let c = &self.closures[idx];
        if let Some(ref lam) = c.lambda {
            let mut body = lam.args[0].clone();
            for (b, a) in lam.binds.iter().zip(args).rev() {
                let ty = body.ty.clone();
                body = Term {
                    kind: TermKind::Let,
                    binds: vec![b.clone()],
                    args: vec![a, body],
                    ty,
                    ..Term::default()
                };
            }
            body
        } else if let Some(bidx) = c.base_idx {
            let mut full: Vec<Term> = c.caps.iter().map(var_term).collect();
            full.extend(args);
            self.saturated(bidx, full)
        } else if c.imported {
            indirect_call(c.row.clone(), args)
        } else if let Some(ref g) = c.global {
            let mut full = vec![var_term(g)];
            full.extend(args);
            Term {
                kind: TermKind::App,
                args: full,
                ..Term::default()
            }
        } else {
            Term {
                kind: TermKind::Unit,
                ..Term::default()
            }
        }
    }

    fn apply_case(&mut self, cidx: usize, k: usize) -> Case {
        let args: Vec<Term> = (0..k).map(|i| var_term(format!("a%{}", i + 1))).collect();
        let c_arity = self.closures[cidx].arity;
        let c_name = self.closures[cidx].name.clone();
        let c_fields = self.closures[cidx].fields.clone();

        let body = if k == c_arity {
            self.saturated(cidx, args)
        } else if k < c_arity {
            let pidx = self.partial_of(cidx, k);
            let pname = self.closures[pidx].name.clone();
            let mut call_args = vec![var_term(&pname)];
            for f in &c_fields {
                call_args.push(var_term(f));
            }
            call_args.extend(args);
            if call_args.len() == 1 {
                call_args.remove(0)
            } else {
                Term {
                    kind: TermKind::App,
                    args: call_args,
                    ty: Some(Box::new(con(FN_DATA_NAME))),
                    ..Term::default()
                }
            }
        } else {
            let first = self.saturated(cidx, args[..c_arity].to_vec());
            self.apply_call(first, args[c_arity..].to_vec())
        };

        let pat = Pattern {
            kind: PatternKind::Ctor,
            name: c_name,
            args: c_fields
                .iter()
                .map(|f| Pattern {
                    kind: PatternKind::Var,
                    name: f.clone(),
                    lit: f.clone(),
                    ..Pattern::default()
                })
                .collect(),
            ..Pattern::default()
        };
        Case {
            pattern: Some(pat),
            body: Some(Box::new(body)),
            span: Span::ZERO,
        }
    }

    fn apply_functions(&mut self) -> Result<Vec<Decl>, KernelError> {
        let mut cases: DetHashMap<usize, Vec<Case>> = det_map();
        let mut done: DetHashSet<(usize, usize)> = det_set();
        loop {
            let mut changed = false;
            let mut ks: Vec<usize> = self.arities.iter().copied().collect();
            ks.sort_unstable();
            for k in ks {
                let mut i = 0;
                while i < self.closures.len() {
                    if done.insert((i, k)) {
                        changed = true;
                        let cs = self.apply_case(i, k);
                        cases.entry(k).or_default().push(cs);
                    }
                    i += 1;
                }
            }
            if !changed {
                break;
            }
        }

        let mut ks: Vec<usize> = cases.keys().copied().collect();
        ks.sort_unstable();
        let mut decls = Vec::with_capacity(ks.len());
        for k in ks {
            if k == 0 {
                return Err(KernelError::msg(
                    "core: defunctionalize: application without arguments",
                ));
            }
            let mut params = vec![Binding::new(
                CLOSURE_ARG,
                Mult::Unrestricted,
                con(FN_DATA_NAME),
            )];
            for i in 0..k {
                params.push(Binding::new(
                    format!("a%{}", i + 1),
                    Mult::Unrestricted,
                    int_type(),
                ));
            }
            let cs = cases.remove(&k).unwrap_or_default();
            decls.push(Decl {
                kind: "fn".to_string(),
                name: format!("{APPLY_PREFIX}{k}"),
                params,
                result: Some(Box::new(int_type())),
                effect: Row::empty(),
                grade: Grade::zero(),
                body: Some(Box::new(Term {
                    kind: TermKind::Match,
                    args: vec![var_term(CLOSURE_ARG)],
                    cases: cs,
                    ..Term::default()
                })),
                ..Decl::default()
            });
        }
        Ok(decls)
    }

    fn build_fn_data_decl(&self) -> Decl {
        let mut ctors = Vec::with_capacity(self.closures.len());
        for cl in &self.closures {
            let mut ty = con(FN_DATA_NAME);
            for (i, f) in cl.fields.iter().enumerate().rev() {
                let field_ty = cl
                    .types
                    .get(i)
                    .and_then(Option::clone)
                    .unwrap_or_else(|| con(FN_OPAQUE));
                ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding::new(f.clone(), Mult::Unrestricted, field_ty)],
                    args: vec![ty],
                    ..Term::default()
                };
            }
            ctors.push(Ctor {
                name: cl.name.clone(),
                ty: Some(Box::new(ty)),
                span: Span::ZERO,
            });
        }
        Decl {
            kind: "data".to_string(),
            name: FN_DATA_NAME.to_string(),
            ctors,
            ..Decl::default()
        }
    }
}

fn has_implicit(d: &Decl) -> bool {
    d.params.iter().any(|p| p.implicit)
}

fn occurrence_types(t: &Term, names: &[String]) -> Vec<Option<Term>> {
    let mut at: DetHashMap<&str, usize> = det_map();
    for (i, n) in names.iter().enumerate() {
        at.insert(n.as_str(), i);
    }
    let mut out = vec![None; names.len()];
    visit_terms(t, &mut |sub| {
        if sub.kind == TermKind::Var
            && let Some(&idx) = at.get(sub.name.as_str())
            && out[idx].is_none()
            && let Some(ty) = sub.ty.as_deref()
        {
            out[idx] = Some(ty.clone());
        }
        true
    });
    out
}

/// Inlines `apply%k` calls whose closure constructor is statically known at the call site.
pub fn specialize_known_closures(mut md: ModuleData) -> (ModuleData, usize) {
    let mut ctor_fields: DetHashMap<String, usize> = det_map();
    let mut apply_bodies: DetHashMap<String, (Vec<String>, Vec<Case>)> = det_map();
    for d in &md.decls {
        if d.kind == "data" && d.name == FN_DATA_NAME {
            for c in &d.ctors {
                let mut n = 0usize;
                let mut cur = c.ty.as_deref();
                while let Some(ty) = cur {
                    if ty.kind == TermKind::Pi && ty.args.len() == 1 {
                        n += 1;
                        cur = Some(&ty.args[0]);
                    } else {
                        break;
                    }
                }
                ctor_fields.insert(c.name.clone(), n);
            }
        } else if d.kind == "fn"
            && d.name.starts_with(APPLY_PREFIX)
            && let Some(body) = d.body.as_deref()
            && body.kind == TermKind::Match
        {
            let pnames: Vec<String> = d.params.iter().map(|p| p.name.clone()).collect();
            apply_bodies.insert(d.name.clone(), (pnames, body.cases.clone()));
        }
    }
    if apply_bodies.is_empty() || ctor_fields.is_empty() {
        return (md, 0);
    }
    let mut specialized = 0usize;
    for d in &mut md.decls {
        if d.kind == "fn"
            && !d.name.starts_with(APPLY_PREFIX)
            && let Some(body) = d.body.as_deref_mut()
        {
            inline_known_apply(body, &ctor_fields, &apply_bodies, &mut specialized);
        }
    }
    (md, specialized)
}

fn inline_known_apply(
    t: &mut Term,
    ctor_fields: &DetHashMap<String, usize>,
    applies: &DetHashMap<String, (Vec<String>, Vec<Case>)>,
    count: &mut usize,
) {
    for a in &mut t.args {
        inline_known_apply(a, ctor_fields, applies, count);
    }
    for c in &mut t.cases {
        if let Some(b) = c.body.as_deref_mut() {
            inline_known_apply(b, ctor_fields, applies, count);
        }
    }
    if t.kind == TermKind::App
        && t.args.len() >= 2
        && t.args[0].kind == TermKind::Var
        && let Some((pnames, cases)) = applies.get(&t.args[0].name)
    {
        let (ctor_name, cap_args): (&str, &[Term]) = match t.args[1].kind {
            TermKind::Var if ctor_fields.get(&t.args[1].name) == Some(&0) => (&t.args[1].name, &[]),
            TermKind::App
                if !t.args[1].args.is_empty()
                    && t.args[1].args[0].kind == TermKind::Var
                    && ctor_fields.get(&t.args[1].args[0].name) == Some(&(t.args[1].args.len() - 1)) =>
            {
                (&t.args[1].args[0].name, &t.args[1].args[1..])
            }
            _ => return,
        };
        for c in cases {
            if let Some(ref pat) = c.pattern
                && pat.kind == PatternKind::Ctor
                && pat.name == ctor_name
                && pat.args.len() == cap_args.len()
                && let Some(cbody) = c.body.as_deref()
            {
                let mut res = cbody.clone();
                for (fp, cv) in pat.args.iter().zip(cap_args) {
                    res = subst_term(&res, &fp.name, cv);
                }
                for (pn, av) in pnames.iter().skip(1).zip(&t.args[2..]) {
                    res = subst_term(&res, pn, av);
                }
                *t = res;
                *count += 1;
                inline_known_apply(t, ctor_fields, applies, count);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Effect Handler Lowering (`lower_effects`)
// ---------------------------------------------------------------------------

/// Lowers algebraic effect handlers via full Xie–Leijen generalized evidence passing
/// (`crate::evidence::lower_effects`).
pub fn lower_effects(md: ModuleData, entry: &str) -> Result<(ModuleData, EffectStats), KernelError> {
    crate::evidence::lower_effects(md, entry)
}
