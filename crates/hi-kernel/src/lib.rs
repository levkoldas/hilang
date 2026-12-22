//! `hi-kernel` — Strict Trusted Computing Base (TCB) for HILANG.
//!
//! Sole admission gate (`check`, `check_and_decode`, `check_module_with`) for CORE/ELAB modules.
//! Enforces strict TCB isolation (§8.1): zero proof search, zero tactics, zero external processes.
//! Uses `rayon` to replay all obligation certificates in parallel and check declarations in
//! parallel against a shared immutable `KEnv`, reporting errors deterministically by index.

pub mod ast;
pub mod cert_replay;
pub mod data_term;
pub mod effects;
pub mod formula;
pub mod nbe;
pub mod proofcheck;
pub mod qtt;
pub mod resources;
pub mod typecheck;
pub mod vcgen;
pub mod wire;

use std::sync::OnceLock;

use dashmap::DashMap;
use hi_base::{DetHashMap, DetHashSet, IrKind, Module, Mult, det_map, det_set};
use hi_hash::Hash;
use rayon::prelude::*;

pub use ast::{
    Binding, Case, Certificate, Clause, CompOp, Contract, CoreDiagnostic, Ctor, Decl, Field,
    Formula, Grade, KernelError, LinExpr, LogicOp, ModuleData, Obligation, Op, Pattern,
    PatternKind, Proof, ProofKind, Row, Term, TermKind,
};
pub use cert_replay::{replay_certificate, verify_certificate};
pub use vcgen::{Vc, VcGen, check_vcs, covered};
pub use wire::{certificate_hash, decode_module_data, encode_certificate, encode_module_data};

use crate::ast::{builtin_type, con, effect_base, signature_of, split_label};
use crate::data_term::{
    CtorInfo, DataInfo, ProtocolRole, all_recursor_entries, check_capabilities, check_data,
    check_laws, check_session_protocol, check_session_use, check_termination, data_info_of,
    data_type_of, register_protocols, repr_of,
};
use crate::effects::{
    ByteModel, check_contracts, check_handler, check_interrupt_handler, effect_of, row_includes,
};
use crate::proofcheck::{ProofEnv, check_class_construction};
use crate::qtt::{UniqueTable, check_linearity, check_uniqueness, compute_uniqueness};
use crate::typecheck::{
    check as check_term, check_constant_time, check_coverage, check_flow, check_projections,
    check_type,
};

// ---------------------------------------------------------------------------
// CheckHooks (hi-core CertifyAdmission / Recertify Integration Point)
// ---------------------------------------------------------------------------

/// Extension hook allowing `hi-core` to observe missing oracle queries or propose
/// termination measures during `CertifyAdmission` / `Recertify` without putting
/// ANY search logic inside `hi-kernel`.
///
/// Admission ALWAYS runs with [`ReplayOnlyHooks`], which performs zero search.
pub trait CheckHooks: Sync {
    /// Invoked only when no replayed module certificate covers `(goal, hyps, ints)`.
    fn query_oracle(
        &self,
        goal: &str,
        _hyps: &[String],
        _ints: &[String],
        _explain: bool,
    ) -> Result<(), KernelError> {
        Err(KernelError::msg(format!(
            "no certificate of the module proves {goal} under its hypotheses"
        )))
    }

    /// Invoked only when a recursive group lacks a recorded `metric`.
    fn propose_measures(&self, _group_names: &[String]) -> Option<DetHashMap<String, Term>> {
        None
    }
}

/// Default TCB admission hooks: strict replay only, zero search.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReplayOnlyHooks;

impl CheckHooks for ReplayOnlyHooks {}

// ---------------------------------------------------------------------------
// Oracle & Immutable Shared Kernel Environment
// ---------------------------------------------------------------------------

/// Replay-only oracle backed by the module's replayed obligations + optional hooks.
pub struct Oracle<'a> {
    pub proved: DetHashMap<String, Vec<Obligation>>,
    pub hooks: &'a dyn CheckHooks,
}

impl<'a> Oracle<'a> {
    pub fn replay_only(proved: DetHashMap<String, Vec<Obligation>>) -> Self {
        static DEFAULT_HOOKS: ReplayOnlyHooks = ReplayOnlyHooks;
        Self {
            proved,
            hooks: &DEFAULT_HOOKS,
        }
    }

    pub fn with_hooks(
        proved: DetHashMap<String, Vec<Obligation>>,
        hooks: &'a dyn CheckHooks,
    ) -> Self {
        Self { proved, hooks }
    }

    pub fn certified(
        &self,
        goal: &str,
        hyps: &[String],
        ints: &[String],
    ) -> Result<(), KernelError> {
        if covered(&self.proved, goal, hyps, ints) {
            return Ok(());
        }
        self.hooks.query_oracle(goal, hyps, ints, true)
    }

    pub fn proves(&self, goal: &str, hyps: &[String]) -> bool {
        if covered(&self.proved, goal, hyps, &[]) {
            return true;
        }
        self.hooks.query_oracle(goal, hyps, &[], false).is_ok()
    }
}

/// Immutable module-level kernel environment shared across all Rayon worker threads.
pub struct KEnv<'a> {
    pub file: Hash,
    pub globals: DetHashMap<String, Term>,
    pub effects: DetHashMap<String, Vec<Op>>,
    pub ctors: DetHashMap<String, Term>,
    pub protocols: DetHashMap<String, Vec<ProtocolRole>>,
    pub defs: DetHashMap<String, &'a Decl>,
    pub functions: DetHashMap<String, &'a Decl>,
    pub handlers: DetHashMap<String, &'a Decl>,
    pub decls_by_name: DetHashMap<String, &'a Decl>,
    pub decl_order: DetHashMap<String, usize>,
    pub decls_len: usize,
    pub data: DetHashMap<String, DataInfo>,
    pub ctor_info: DetHashMap<String, CtorInfo>,
    pub native: DetHashSet<String>,
    pub oracle: Oracle<'a>,
    pub hooks: &'a dyn CheckHooks,
}

impl<'a> KEnv<'a> {
    pub fn build(
        md: &'a ModuleData,
        proved: DetHashMap<String, Vec<Obligation>>,
        hooks: &'a dyn CheckHooks,
    ) -> Self {
        let mut env = Self {
            file: md.source,
            globals: det_map(),
            effects: det_map(),
            ctors: det_map(),
            protocols: register_protocols(md),
            defs: det_map(),
            functions: det_map(),
            handlers: det_map(),
            decls_by_name: det_map(),
            decl_order: det_map(),
            decls_len: md.decls.len(),
            data: det_map(),
            ctor_info: det_map(),
            native: det_set(),
            oracle: Oracle::with_hooks(proved, hooks),
            hooks,
        };
        for (i, d) in md.decls.iter().enumerate() {
            if !d.name.is_empty() {
                env.decls_by_name.insert(d.name.clone(), d);
                env.decl_order.insert(d.name.clone(), i);
            }
            match d.kind.as_str() {
                "fn" => {
                    env.defs.insert(d.name.clone(), d);
                    env.functions.insert(d.name.clone(), d);
                }
                "handler" => {
                    env.handlers.insert(d.name.clone(), d);
                }
                _ => {}
            }
        }
        for d in &md.decls {
            match d.kind.as_str() {
                "effect" => {
                    env.effects.insert(d.name.clone(), d.ops.clone());
                    if d.has_attr("native") {
                        env.native.insert(d.name.clone());
                    }
                }
                "data" => {
                    let order = env.data.len();
                    match data_info_of(d, order) {
                        Ok((info, ctors)) => {
                            env.globals.insert(d.name.clone(), data_type_of(&info));
                            env.data.insert(d.name.clone(), info);
                            for c in &d.ctors {
                                if let Some(ty) = c.ty.as_deref() {
                                    env.ctors.insert(c.name.clone(), ty.clone());
                                    env.globals.insert(c.name.clone(), ty.clone());
                                }
                                if let Some(ci) = ctors.get(&c.name) {
                                    env.ctor_info.insert(c.name.clone(), ci.clone());
                                }
                            }
                        }
                        Err(_) => {
                            // Malformed data declaration is reported by `check_data`.
                            for c in &d.ctors {
                                if let Some(ty) = c.ty.as_deref() {
                                    env.ctors.insert(c.name.clone(), ty.clone());
                                    env.globals.insert(c.name.clone(), ty.clone());
                                }
                            }
                        }
                    }
                }
                "protocol" => {
                    env.globals.insert(
                        d.name.clone(),
                        Term {
                            kind: TermKind::Sess,
                            name: d.name.clone(),
                            ..Term::default()
                        },
                    );
                }
                "handler" => {
                    env.globals.insert(d.name.clone(), con("Handler"));
                }
                "measure" => {
                    env.globals.insert(d.name.clone(), con("Measure"));
                }
                _ => {
                    env.globals.insert(d.name.clone(), signature_of(d));
                }
            }
        }
        // Register joint/nested family recursors `D.rec` and `D.rec_j` after all families are present.
        let rec_entries: Vec<(String, Term)> = {
            let ctx = Ctx::new(&env);
            all_recursor_entries(&ctx)
        };
        for (name, ty) in rec_entries {
            env.globals.insert(name, ty);
        }
        env
    }

    pub fn global_type(&self, name: &str) -> Option<Term> {
        if let Some(t) = self.globals.get(name) {
            return Some(t.clone());
        }
        builtin_type(name)
    }

    pub fn ctor_data(&self, name: &str) -> Option<&DataInfo> {
        let ci = self.ctor_info.get(name)?;
        self.data.get(&ci.data_name)
    }

    pub fn decl_by_name(&self, name: &str) -> Option<&'a Decl> {
        self.decls_by_name.get(name).copied()
    }

    pub fn find_operation(&self, name: &str) -> Option<&Op> {
        let (eff, op_name) = split_label(name);
        if !eff.is_empty() {
            return self
                .effects
                .get(effect_base(eff))?
                .iter()
                .find(|o| o.name == op_name);
        }
        if let Some(ops) = self.effects.get(name)
            && let Some(first) = ops.first()
        {
            return Some(first);
        }
        let mut found: Option<&Op> = None;
        for ops in self.effects.values() {
            for op in ops {
                if op.name == name {
                    if found.is_some() {
                        return None; // ambiguous bare operation name
                    }
                    found = Some(op);
                }
            }
        }
        found
    }
}

/// Local variable binding inside a declaration's checking context.
#[derive(Debug, Clone)]
pub struct LocalBinding {
    pub name: String,
    pub ty: Option<Term>,
    pub mult: Mult,
    pub value: Option<Term>,
}

/// Per-declaration typing/evaluation context referencing immutable shared `&KEnv`.
#[derive(Clone)]
pub struct Ctx<'a> {
    pub env: &'a KEnv<'a>,
    pub locals: Vec<LocalBinding>,
}

impl<'a> Ctx<'a> {
    pub fn new(env: &'a KEnv<'a>) -> Self {
        Self {
            env,
            locals: Vec::new(),
        }
    }

    pub fn prefix(&self, len: usize) -> Self {
        Self {
            env: self.env,
            locals: self.locals[..len.min(self.locals.len())].to_vec(),
        }
    }

    pub fn bind(&self, name: String, ty: Option<Term>, mult: Mult) -> Self {
        let mut next = self.clone();
        next.locals.push(LocalBinding {
            name,
            ty,
            mult,
            value: None,
        });
        next
    }

    pub fn define(&self, name: String, ty: Option<Term>, val: Term, mult: Mult) -> Self {
        let mut next = self.clone();
        next.locals.push(LocalBinding {
            name,
            ty,
            mult,
            value: Some(val),
        });
        next
    }

    pub fn lookup(&self, name: &str) -> Option<&LocalBinding> {
        self.locals.iter().rev().find(|b| b.name == name)
    }
}

// ---------------------------------------------------------------------------
// Process-Local Admitted Hash Cache
// ---------------------------------------------------------------------------

fn admitted_cache() -> &'static DashMap<Hash, ()> {
    static CACHE: OnceLock<DashMap<Hash, ()>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

// ---------------------------------------------------------------------------
// Sole Admission Entry Points
// ---------------------------------------------------------------------------

/// Sole CORE/ELAB admission gate. Verifies content hash, replays all certificates
/// in parallel, and re-checks every declaration in parallel.
pub fn check(m: &Module) -> Result<(), KernelError> {
    if matches!(m.ir, IrKind::Core | IrKind::Elab)
        && admitted_cache().contains_key(&m.hash)
        && Hash::bytes(&m.data) == m.hash
    {
        return Ok(());
    }
    check_and_decode(m).map(|_| ())
}

/// Admits a CORE/ELAB module and returns its decoded `ModuleData`.
pub fn check_and_decode(m: &Module) -> Result<ModuleData, KernelError> {
    if !matches!(m.ir, IrKind::Core | IrKind::Elab) {
        return Err(KernelError::msg(format!(
            "cannot check IR layer {}",
            m.ir
        )));
    }
    if Hash::bytes(&m.data) != m.hash {
        return Err(KernelError::msg(
            "module hash does not match its payload",
        ));
    }
    let md = decode_module_data(&m.data)?;
    if admitted_cache().contains_key(&m.hash) {
        return Ok(md);
    }
    check_module_with(&md, &ReplayOnlyHooks)?;
    admitted_cache().insert(m.hash, ());
    Ok(md)
}

/// Validates an already-decoded `ModuleData` using strict replay-only admission.
pub fn check_module(md: &ModuleData) -> Result<(), KernelError> {
    check_module_with(md, &ReplayOnlyHooks)
}

/// Validates `md` using `hooks` (strict [`ReplayOnlyHooks`] during admission;
/// `hi-core` supplies custom hooks during `CertifyAdmission` / `Recertify`).
pub fn check_module_with(md: &ModuleData, hooks: &dyn CheckHooks) -> Result<(), KernelError> {
    if md.version != 1 {
        return Err(KernelError::msg(format!(
            "unsupported module version {}",
            md.version
        )));
    }

    // 1. Replay every obligation's certificate in parallel via rayon.
    let proved = check_certificates_parallel(md)?;

    // 2. Build immutable shared KEnv, UniqueTable, and ByteModel once.
    let env = KEnv::build(md, proved, hooks);
    let root_ctx = Ctx::new(&env);
    check_projections(&root_ctx)?;
    let model = ByteModel::build(&md.decls, &env.oracle)?;
    let unique = compute_uniqueness(md, &env);
    let vcs = VcGen::new(&env);
    let proofs = ProofEnv::new(&env);

    // 3. Check all declarations in parallel via rayon, collecting errors
    //    deterministically sorted by declaration index.
    let mut decl_errors: Vec<(usize, KernelError)> = md
        .decls
        .par_iter()
        .enumerate()
        .filter_map(|(idx, d)| {
            check_one_decl(&env, &proofs, &vcs, &model, &unique, d)
                .err()
                .map(|e| (idx, e))
        })
        .collect();
    if !decl_errors.is_empty() {
        decl_errors.sort_by_key(|(idx, _)| *idx);
        return Err(decl_errors.into_iter().next().unwrap().1);
    }

    // 4. Module-wide algebraic law & representation checks.
    check_laws(md)?;
    for d in &md.decls {
        repr_of(d, &env.oracle)?;
    }

    Ok(())
}

/// Replays all obligation certificates in parallel via `rayon::par_iter`,
/// returning errors deterministically sorted by obligation index.
fn check_certificates_parallel(
    md: &ModuleData,
) -> Result<DetHashMap<String, Vec<Obligation>>, KernelError> {
    let mut by_hash: DetHashMap<Hash, &Certificate> = det_map();
    for c in &md.certificates {
        by_hash.entry(c.content_hash()).or_insert(c);
    }

    let mut errors: Vec<(usize, KernelError)> = md
        .obligations
        .par_iter()
        .enumerate()
        .filter_map(|(idx, o)| {
            if !o.discharged {
                return Some((
                    idx,
                    KernelError::msg(format!(
                        "obligation {} ({}) is not discharged",
                        o.id, o.kind
                    )),
                ));
            }
            let Some(c) = by_hash.get(&o.cert_hash) else {
                return Some((
                    idx,
                    KernelError::msg(format!(
                        "obligation {} has no matching certificate",
                        o.id
                    )),
                ));
            };
            if let Err(e) = verify_certificate(c, &o.goal, &o.assumptions) {
                return Some((
                    idx,
                    KernelError::msg(format!("obligation {}: {e}", o.id)),
                ));
            }
            None
        })
        .collect();

    if !errors.is_empty() {
        errors.sort_by_key(|(idx, _)| *idx);
        return Err(errors.into_iter().next().unwrap().1);
    }

    let mut proved: DetHashMap<String, Vec<Obligation>> = det_map();
    for o in &md.obligations {
        proved.entry(o.goal.clone()).or_default().push(o.clone());
    }
    Ok(proved)
}

fn check_one_decl(
    env: &KEnv<'_>,
    proofs: &ProofEnv<'_>,
    vcs: &VcGen<'_>,
    model: &ByteModel,
    unique: &UniqueTable,
    d: &Decl,
) -> Result<(), KernelError> {
    let root = Ctx::new(env);
    if d.kind == "data" {
        check_data(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
        proofs.check_class_data(d)?;
        return Ok(());
    }
    if d.kind == "protocol" {
        check_session_protocol(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
        return Ok(());
    }
    let mut k = root.clone();
    for b in &d.params {
        let bt = b.ty.as_deref().ok_or_else(|| {
            KernelError::type_err(d.span, format!("parameter {} has no type", b.name))
        })?;
        check_type(&k, bt)?;
        k = k.bind(b.name.clone(), Some(bt.clone()), b.mult);
    }
    if let Some(res) = d.result.as_deref() {
        check_type(&k, res)?;
    }
    if let Some(body) = d.body.as_deref() {
        check_term(&k, body, d.result.as_deref()).map_err(|e| KernelError::in_decl(&d.name, e))?;
        check_coverage(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
        check_flow(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
        check_constant_time(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
        if d.kind == "fn" {
            let row = effect_of(&k, body).map_err(|e| KernelError::in_decl(&d.name, e))?;
            if !row_includes(&d.effect, &row) {
                return Err(KernelError::in_decl(
                    &d.name,
                    KernelError::msg(format!(
                        "body performs {row} outside its row {}",
                        d.effect
                    )),
                ));
            }
        } else if d.kind == "theorem" || d.kind == "lemma" {
            let row = effect_of(&k, body).map_err(|e| KernelError::in_decl(&d.name, e))?;
            if !row.is_empty() {
                return Err(KernelError::in_decl(
                    &d.name,
                    KernelError::msg(format!(
                        "{} {} performs {row}; theorem proofs must be pure",
                        d.kind, d.name
                    )),
                ));
            }
        }
    }
    check_interrupt_handler(&k, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
    if d.kind == "handler" {
        check_handler(&k, d).map_err(|e| KernelError::msg(format!("handler {}: {e}", d.name)))?;
    }
    if d.kind == "theorem" || d.kind == "lemma" {
        proofs
            .check_theorem(d)
            .map_err(|e| KernelError::msg(format!("proof of {}: {e}", d.name)))?;
    } else if d.proof.is_some() {
        return Err(KernelError::msg(format!(
            "{} {} carries a proof but states no theorem",
            d.kind, d.name
        )));
    }
    if d.has_modifier("instance") {
        proofs.check_instance_laws(d)?;
    }
    check_class_construction(env, d)?;
    if d.body.is_some() || !d.clauses.is_empty() {
        let derived = vcs.decl_vcs(d);
        check_vcs(&derived, &env.oracle.proved).map_err(|e| KernelError::in_decl(&d.name, e))?;
    }
    if let Some(metric) = d.metric.as_deref() {
        check_term(&k, metric, None)?;
    }
    check_linearity(env, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
    check_uniqueness(env, d, unique).map_err(|e| KernelError::in_decl(&d.name, e))?;
    check_capabilities(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
    check_session_use(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
    check_termination(&root, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
    check_contracts(&k, d, model, unique).map_err(|e| KernelError::in_decl(&d.name, e))?;
    Ok(())
}

#[cfg(test)]
mod tests;
