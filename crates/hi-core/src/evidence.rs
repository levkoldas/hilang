//! Full Xie–Leijen Generalized Evidence Passing (`lower_effects`).
//!
//! Direct Rust port of Go `internal/core/evidence.go` + `handlers.go`:
//! - Whole-program defunctionalization + known-closure specialization
//! - 0-CFA closure flow analysis + polyvariant operation analysis
//! - Reachability from `entry` (plus `export` / `address-taken` / `interrupt` / C-callable / `spawn`)
//!   emitting `E.UNHANDLED` for any unhandled non-native operation (choices.md C17)
//! - Transitive callee specialization (`f%eN`) for functions called inside `handle h with body`
//!   (matching both bare `op` and qualified `E.op` / `E<T>.op` labels)
//! - Arena state cells for parameterised handlers (`resume k v with e₁, …, eₙ`)
//! - Tail-resumptive in-place calls (with small-clause inlining)
//! - Selective yield bubbling + defunctionalized join continuations (`Cont%`, `Kid%`, `Kcomp%`,
//!   `K%N`, `Kp%N`, `cont%apply`) for non-tail-resumptive / abort / `multishot` handlers,
//!   supporting general clause pattern matching and rejecting linear captures across multishot yields
//! - Post-lowering verification ensuring zero residual handled `Perform` / `Resume` / `Handle` / `Lam`.

use std::collections::{BTreeMap, BTreeSet};

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_kernel::ast::{
    ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE_UNCHECKED, Binding, C_FUNCTION_BUILTIN, Case, Clause,
    CoreDiagnostic, Ctor, Decl, KernelError, ModuleData, Pattern, PatternKind, Row, Term, TermKind,
    array_of, bool_type, con, effect_base, int_lit, int_type, is_session_type, operation_name,
    pattern_names, pi_head, split_label, subst_term, var_term, visit_terms,
};
use hi_kernel::effects::{max_resumes, row_union};

use crate::attributes::ATTR_INTERRUPT;
use crate::closureabi::{MODIFIER_ADDRESS_TAKEN, MODIFIER_EXPORT};
use crate::lowering::{
    EffectStats, FN_DATA_NAME, defunctionalize, specialize_known_closures,
};

pub const CONT_DATA: &str = "Cont%";
pub const CONT_APPLY: &str = "cont%apply";
pub const CONT_IDENTITY: &str = "Kid%";
pub const CONT_COMPOSE: &str = "Kcomp%";
pub const EVIDENCE_LABEL: &str = "evidence%";
pub const YC_PARAM: &str = "yc%";

const APPLY_PREFIX: &str = "apply%";
const YC_TAG: i64 = 0;
const YC_CONT: i64 = 1;
const YC_ARGS: i64 = 2;
const INLINE_CLAUSE_SIZE: usize = 48;
const INLINE_REST_SIZE: usize = 96;

/// Lowers algebraic effect handlers via Xie–Leijen generalized evidence passing
/// with selective yield bubbling and defunctionalized continuations.
pub fn lower_effects(md: ModuleData, entry: &str) -> Result<(ModuleData, EffectStats), KernelError> {
    let mut stats = EffectStats::default();
    let (out, closures) = defunctionalize(md)?;
    stats.closures = closures;
    let (out, known) = specialize_known_closures(out);
    stats.known_closures = known;
    let out = explicit_nullary_calls(out);

    let mut l = EffLower::new(out);
    if !l.has_effects() {
        let mut res = l.md;
        res.decls.retain(|d| d.kind != "handler");
        verify_lowered(&res, &l.effects)?;
        return Ok((res, stats));
    }

    l.prepare()?;
    l.flow_analysis();
    l.classify();
    let lowered = l.run(entry)?;
    verify_lowered(&lowered, &l.effects)?;

    stats.handlers = l.handles;
    stats.specialized = l.specialized;
    stats.continuations = l.cont_ctors.len();
    Ok((lowered, stats))
}

/// Rewrites references to parameterless module functions into nullary calls so
/// evidence specialization tracks and specializes them like any other callee.
fn explicit_nullary_calls(mut md: ModuleData) -> ModuleData {
    let nullary: Vec<String> = md
        .decls
        .iter()
        .filter(|d| d.kind == "fn" && d.body.is_some() && d.params.is_empty())
        .map(|d| d.name.clone())
        .collect();
    if nullary.is_empty() {
        return md;
    }
    for d in &mut md.decls {
        if let Some(body) = d.body.as_deref_mut() {
            for name in &nullary {
                let call = Term {
                    kind: TermKind::App,
                    args: vec![var_term(name)],
                    ..Term::default()
                };
                *body = subst_term(body, name, &call);
            }
        }
    }
    md
}

/// Post-lowering verification: guarantees zero residual `handler` decls, `Handle`,
/// `Resume`, `Lam`, or handled/non-native `Perform` remain in the lowered module.
fn verify_lowered(
    md: &ModuleData,
    effects: &DetHashMap<String, Decl>,
) -> Result<(), KernelError> {
    let mut err: Option<KernelError> = None;
    for d in &md.decls {
        if d.kind == "handler" {
            return Err(KernelError::msg(format!(
                "lower_effects: residual handler declaration {}",
                d.name
            )));
        }
        let Some(body) = d.body.as_deref() else {
            continue;
        };
        visit_terms(body, &mut |t| {
            if err.is_some() {
                return false;
            }
            match t.kind {
                TermKind::Handle => {
                    err = Some(KernelError::msg(format!(
                        "lower_effects: residual handle in {}",
                        d.name
                    )));
                    return false;
                }
                TermKind::Resume => {
                    err = Some(KernelError::msg(format!(
                        "lower_effects: residual resume in {}",
                        d.name
                    )));
                    return false;
                }
                TermKind::Lam => {
                    err = Some(KernelError::msg(format!(
                        "lower_effects: residual lambda in {}",
                        d.name
                    )));
                    return false;
                }
                TermKind::Perform => {
                    let is_sess = t
                        .args
                        .first()
                        .and_then(|a| a.ty.as_deref())
                        .is_some_and(is_session_type);
                    let is_throw = t.name == "throw";
                    let (eff, _) = split_label(&t.name);
                    let is_native = !eff.is_empty()
                        && effects
                            .get(effect_base(eff))
                            .is_some_and(|ed| ed.has_attr("native"));
                    if !is_sess && !is_throw && !is_native {
                        err = Some(KernelError::msg(format!(
                            "lower_effects: residual handled perform {} in {}",
                            t.name, d.name
                        )));
                        return false;
                    }
                }
                _ => {}
            }
            true
        });
        if let Some(e) = err {
            return Err(e);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core Data Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OpInfo {
    name: String,
    arity: usize,
    tag: usize,
}

#[derive(Debug, Clone)]
struct HandlerInfo {
    decl: Decl,
    clauses: DetHashMap<String, Clause>,
    ops: Vec<String>,
    in_place: DetHashMap<String, bool>,
}

type OpSet = BTreeSet<String>;
type ClosureSet = BTreeSet<String>;
type AbsEnv = DetHashMap<String, ClosureSet>;
type Evidence = BTreeMap<String, String>; // canonical op -> handler name

fn ev_restrict(ev: &Evidence, ops: &OpSet) -> Evidence {
    let mut out = Evidence::new();
    for op in ops {
        if let Some(h) = ev.get(op) {
            out.insert(op.clone(), h.clone());
        }
    }
    out
}

fn ev_key(ev: &Evidence) -> String {
    let mut out = String::new();
    for (op, h) in ev {
        out.push_str(op);
        out.push('=');
        out.push_str(h);
        out.push(';');
    }
    out
}

fn set_key(s: &ClosureSet) -> String {
    s.iter().cloned().collect::<Vec<_>>().join(",")
}

fn parse_set(s: &str) -> ClosureSet {
    if s.is_empty() {
        return ClosureSet::new();
    }
    s.split(',').map(str::to_string).collect()
}

fn call_key(fn_name: &str, sets: &[String]) -> String {
    format!("{fn_name}({})", sets.join("|"))
}

#[derive(Debug, Clone)]
struct Spec {
    name: String,
    fn_name: String,
    sets: Vec<String>,
    ev: Evidence,
    cells: Vec<String>,
    monadic: bool,
    root: String,
}

#[derive(Debug, Clone)]
struct JoinFn {
    name: String,
    ctor: String,
    fields: Vec<String>,
}

#[derive(Debug, Clone)]
struct PromptFn {
    name: String,
    handler: String,
    ev: Evidence,
    cells: Vec<String>,
    prop: Vec<String>,
    monadic: bool,
    clause_fns: DetHashMap<String, String>,
    frame: String,
}

#[derive(Debug, Clone)]
struct Region {
    key: String,
    has_handle: bool,
    handler: Option<String>,
    pf: Option<PromptFn>,
    cell: String,
    outer_cells: Vec<String>,
}

#[derive(Debug, Clone)]
struct ClauseEnv {
    general: bool,
    handler: String,
    pf: Option<PromptFn>,
    cell: String,
    snaps: Vec<String>,
    k: String,
    rest: Option<Term>,
    x: String,
}

#[derive(Clone)]
struct TEnv {
    fn_key: String,
    root: String,
    scope: String,
    vars: DetHashMap<String, Term>,
    abs: AbsEnv,
    ev: Evidence,
    cells: DetHashMap<String, String>,
    yc: String,
    reg: Region,
    clause: Option<ClauseEnv>,
    salt: String,
}

impl TEnv {
    fn with(&self, src: &str, atom: Term, s: Option<ClosureSet>) -> Self {
        let mut n = self.clone();
        n.vars.insert(src.to_string(), atom);
        if let Some(cs) = s {
            n.abs.insert(src.to_string(), cs);
        } else {
            n.abs.remove(src);
        }
        n
    }
}

/// Shared mutable local-name / multiplicity table for one translated function family.
#[derive(Default)]
struct FamilyLocals {
    locals: DetHashSet<String>,
    mults: DetHashMap<String, Mult>,
}

type ContFn = Box<dyn FnOnce(&mut EffLower, &mut FamilyLocals, Term) -> Term>;
type Cont = Option<ContFn>;
type ArgsCont = Box<dyn FnOnce(&mut EffLower, &mut FamilyLocals, Vec<Term>) -> Term>;

enum OpsJob {
    Call { fn_name: String, sets: Vec<String> },
    Clause { handler: String, op: String },
}

enum WorkItem {
    Prompt(PromptFn),
    InPlaceClause { handler: String, op: String, name: String },
}

struct EffLower {
    md: ModuleData,
    fns: DetHashMap<String, Decl>,
    fn_order: Vec<String>,
    handlers: DetHashMap<String, HandlerInfo>,
    effects: DetHashMap<String, Decl>,
    ops: DetHashMap<String, OpInfo>,
    bare_to_canon: DetHashMap<String, String>,
    ctors: DetHashSet<String>,
    closures: DetHashSet<String>,
    max_arity: usize,

    // Analyses
    flow: DetHashMap<String, ClosureSet>,
    spawn_set: ClosureSet,
    ops_memo: DetHashMap<String, OpSet>,
    ops_keys: Vec<String>,
    ops_jobs: DetHashMap<String, OpsJob>,
    ops_dirty: bool,

    // Translation
    site_counter: usize,
    specs: DetHashMap<String, Spec>,
    spec_order: Vec<String>,
    queue: Vec<String>,
    work: Vec<WorkItem>,
    prompts: DetHashMap<String, PromptFn>,
    clause_fns: DetHashMap<String, String>,
    generated: Vec<Decl>,
    cont_ctors: Vec<Ctor>,
    cont_cases: Vec<Case>,
    segment: String,
    names: usize,
    handles: usize,
    specialized: usize,
    err: Option<KernelError>,
}

impl EffLower {
    fn new(md: ModuleData) -> Self {
        let mut l = Self {
            md,
            fns: det_map(),
            fn_order: Vec::new(),
            handlers: det_map(),
            effects: det_map(),
            ops: det_map(),
            bare_to_canon: det_map(),
            ctors: det_set(),
            closures: det_set(),
            max_arity: 0,
            flow: det_map(),
            spawn_set: ClosureSet::new(),
            ops_memo: det_map(),
            ops_keys: Vec::new(),
            ops_jobs: det_map(),
            ops_dirty: false,
            site_counter: 0,
            specs: det_map(),
            spec_order: Vec::new(),
            queue: Vec::new(),
            work: Vec::new(),
            prompts: det_map(),
            clause_fns: det_map(),
            generated: Vec::new(),
            cont_ctors: Vec::new(),
            cont_cases: Vec::new(),
            segment: String::new(),
            names: 0,
            handles: 0,
            specialized: 0,
            err: None,
        };

        let mut bare_counts: DetHashMap<String, Vec<String>> = det_map();
        for d in &l.md.decls {
            match d.kind.as_str() {
                "effect" => {
                    l.effects.insert(d.name.clone(), d.clone());
                    for op in &d.ops {
                        bare_counts
                            .entry(op.name.clone())
                            .or_default()
                            .push(format!("{}.{}", d.name, op.name));
                    }
                }
                "handler" => {
                    l.handlers.insert(
                        d.name.clone(),
                        HandlerInfo {
                            decl: d.clone(),
                            clauses: det_map(),
                            ops: Vec::new(),
                            in_place: det_map(),
                        },
                    );
                }
                "data" => {
                    for c in &d.ctors {
                        l.ctors.insert(c.name.clone());
                        if d.name == FN_DATA_NAME {
                            l.closures.insert(c.name.clone());
                        }
                    }
                }
                _ if d.body.is_some() => {
                    l.fns.insert(d.name.clone(), d.clone());
                    l.fn_order.push(d.name.clone());
                }
                _ => {}
            }
        }
        for (bare, canons) in bare_counts {
            if canons.len() == 1 {
                l.bare_to_canon.insert(bare, canons[0].clone());
            }
        }
        l
    }

    fn fail(&mut self, err: KernelError) {
        if self.err.is_none() {
            self.err = Some(err);
        }
    }

    fn new_name(&mut self, prefix: &str) -> String {
        self.names += 1;
        format!("{prefix}%{}", self.names)
    }

    fn fresh_local(&mut self, fl: &mut FamilyLocals, base: &str, mult: Mult) -> String {
        self.site_counter += 1;
        let name = format!("{base}%{}", self.site_counter);
        fl.locals.insert(name.clone());
        if mult == Mult::Linear {
            fl.mults.insert(name.clone(), mult);
        }
        name
    }

    fn canonical_label(&self, label: &str) -> String {
        let (eff, _) = split_label(label);
        if !eff.is_empty() {
            return label.to_string();
        }
        if let Some(c) = self.bare_to_canon.get(label) {
            return c.clone();
        }
        // Check if any handler has a clause for `<Eff>.label` when unambiguous.
        let mut matches: Vec<String> = Vec::new();
        for h in self.handlers.values() {
            for cl in &h.decl.clauses {
                if operation_name(&cl.name) == label && !matches.contains(&cl.name) {
                    matches.push(cl.name.clone());
                }
            }
        }
        if matches.len() == 1 {
            return matches.remove(0);
        }
        label.to_string()
    }

    fn label_op(&mut self, raw_label: &str) -> Option<OpInfo> {
        let label = self.canonical_label(raw_label);
        if let Some(op) = self.ops.get(&label) {
            return Some(op.clone());
        }
        let (eff, op_name) = split_label(&label);
        if eff.is_empty() {
            return None;
        }
        let ed = self.effects.get(effect_base(eff))?;
        let op_decl = ed.ops.iter().find(|o| o.name == op_name)?;
        let info = OpInfo {
            name: label.clone(),
            arity: op_arity(op_decl.ty.as_deref()),
            tag: 0,
        };
        self.ops.insert(label, info.clone());
        Some(info)
    }

    fn native(&self, label: &str) -> bool {
        let (eff, _) = split_label(label);
        !eff.is_empty()
            && self
                .effects
                .get(effect_base(eff))
                .is_some_and(|d| d.has_attr("native"))
    }

    fn user_op(&mut self, t: &Term) -> Option<OpInfo> {
        if t.kind != TermKind::Perform {
            return None;
        }
        if t.args
            .first()
            .and_then(|a| a.ty.as_deref())
            .is_some_and(is_session_type)
        {
            return None;
        }
        if let Some(op) = self.label_op(&t.name) {
            return Some(op);
        }
        let canon = self.canonical_label(&t.name);
        if let Some(op) = self.ops.get(&canon) {
            return Some(op.clone());
        }
        let mut matched: Option<(String, usize)> = None;
        for h in self.handlers.values() {
            for c in &h.decl.clauses {
                if c.name == t.name || c.name == canon || operation_name(&c.name) == operation_name(&t.name) {
                    matched = Some((self.canonical_label(&c.name), c.patterns.len()));
                    break;
                }
            }
            if matched.is_some() {
                break;
            }
        }
        if let Some((name, arity)) = matched {
            let info = OpInfo {
                name: name.clone(),
                arity,
                tag: 0,
            };
            self.ops.insert(name, info.clone());
            return Some(info);
        }
        None
    }

    fn clause_op(&mut self, c: &Clause) -> OpInfo {
        if let Some(op) = self.label_op(&c.name) {
            return op;
        }
        let name = self.canonical_label(&c.name);
        if let Some(op) = self.ops.get(&name) {
            return op.clone();
        }
        let info = OpInfo {
            name: name.clone(),
            arity: c.patterns.len(),
            tag: 0,
        };
        self.ops.insert(name, info.clone());
        info
    }

    fn has_effects(&mut self) -> bool {
        let fns: Vec<Term> = self
            .fn_order
            .iter()
            .filter_map(|n| self.fns[n].body.as_deref().cloned())
            .collect();
        for body in &fns {
            let mut performs = Vec::new();
            let mut found_hr = false;
            visit_terms(body, &mut |t| {
                match t.kind {
                    TermKind::Handle | TermKind::Resume => {
                        found_hr = true;
                        return false;
                    }
                    TermKind::Perform => performs.push(t.clone()),
                    _ => {}
                }
                true
            });
            if found_hr {
                return true;
            }
            for p in performs {
                if self.user_op(&p).is_some() {
                    return true;
                }
            }
        }
        false
    }

    fn prepare(&mut self) -> Result<(), KernelError> {
        let mut hnames: Vec<String> = self.handlers.keys().cloned().collect();
        hnames.sort_unstable();
        for hname in hnames {
            let decl = self.handlers[&hname].decl.clone();
            let mut clauses_map: DetHashMap<String, Clause> = det_map();
            let mut h_ops: Vec<String> = Vec::new();
            for c in &decl.clauses {
                if c.body.is_none() {
                    return Err(KernelError::msg(format!(
                        "core: handler {hname}: clause {} has no body",
                        c.name
                    )));
                }
                let op = self.clause_op(c);
                if op.arity != c.patterns.len() {
                    return Err(KernelError::msg(format!(
                        "core: handler {hname}: clause {} binds {} arguments; {} takes {}",
                        c.name,
                        c.patterns.len(),
                        op.name,
                        op.arity
                    )));
                }
                let mut nc = c.clone();
                nc.name = op.name.clone();
                clauses_map.insert(op.name.clone(), nc);
                h_ops.push(op.name);
            }
            h_ops.sort_unstable();
            if let Some(h) = self.handlers.get_mut(&hname) {
                h.clauses = clauses_map;
                h.ops = h_ops;
            }
        }

        // Also register ops performed anywhere in function bodies so tags are complete.
        let bodies: Vec<Term> = self
            .fn_order
            .iter()
            .filter_map(|n| self.fns[n].body.as_deref().cloned())
            .collect();
        for body in &bodies {
            let mut performs = Vec::new();
            visit_terms(body, &mut |t| {
                if t.kind == TermKind::Perform {
                    performs.push(t.clone());
                }
                true
            });
            for p in performs {
                let _ = self.user_op(&p);
            }
        }

        let mut op_names: Vec<String> = self.ops.keys().cloned().collect();
        op_names.sort_unstable();
        for (i, name) in op_names.into_iter().enumerate() {
            if let Some(op) = self.ops.get_mut(&name) {
                op.tag = i + 1;
                self.max_arity = self.max_arity.max(op.arity);
            }
        }
        Ok(())
    }

    fn handler_of(&self, t: &Term) -> Result<(String, Vec<Term>), KernelError> {
        if t.args.len() != 2 {
            return Err(KernelError::msg("core: malformed handle"));
        }
        let (ref_t, args): (&Term, Vec<Term>) =
            if t.args[1].kind == TermKind::App && !t.args[1].args.is_empty() {
                (&t.args[1].args[0], t.args[1].args[1..].to_vec())
            } else {
                (&t.args[1], Vec::new())
            };
        if ref_t.kind != TermKind::Var || !self.handlers.contains_key(&ref_t.name) {
            return Err(KernelError::msg(format!(
                "core: unknown handler {:?}",
                ref_t.to_string()
            )));
        }
        let h = &self.handlers[&ref_t.name];
        if args.len() != h.decl.params.len() {
            return Err(KernelError::msg(format!(
                "core: handler {} takes {} parameters, given {}",
                ref_t.name,
                h.decl.params.len(),
                args.len()
            )));
        }
        Ok((ref_t.name.clone(), args))
    }

    // -----------------------------------------------------------------------
    // 0-CFA Closure Flow Analysis
    // -----------------------------------------------------------------------

    fn flow_analysis(&mut self) {
        let mut sets: DetHashMap<String, ClosureSet> = det_map();
        let mut sorted_handlers: Vec<String> = self.handlers.keys().cloned().collect();
        sorted_handlers.sort_unstable();
        let fn_order = self.fn_order.clone();

        loop {
            let mut changed = false;
            for name in &fn_order {
                let d = self.fns[name].clone();
                let scope = format!("v:{name}:");
                let addr_taken = d.has_modifier(MODIFIER_ADDRESS_TAKEN);
                for (i, p) in d.params.iter().enumerate() {
                    if addr_taken
                        && let Some(heap) = sets.get("heap").cloned()
                    {
                        changed |= flow_add(&mut sets, &format!("p:{name}:{i}"), &heap);
                    }
                    if let Some(ps) = sets.get(&format!("p:{name}:{i}")).cloned() {
                        changed |= flow_add(&mut sets, &format!("{scope}{}", p.name), &ps);
                    }
                }
                if let Some(body) = d.body.as_deref() {
                    let res = self.flow_val(body, &scope, &mut sets, &mut changed);
                    changed |= flow_add(&mut sets, &format!("r:{name}"), &res);
                }
            }
            for hname in &sorted_handlers {
                let h = self.handlers[hname].clone();
                let scope = format!("h:{hname}:");
                for c in h.clauses.values() {
                    if let Some(body) = c.body.as_deref() {
                        let res = self.flow_val(body, &scope, &mut sets, &mut changed);
                        changed |= flow_add(&mut sets, &format!("hans:{hname}"), &res);
                    }
                }
            }
            if !changed {
                break;
            }
        }

        if let Some(sp) = sets.get("spawn") {
            for c in sp {
                if self.closures.contains(c) {
                    self.spawn_set.insert(c.clone());
                }
            }
        }
        self.flow = sets;
    }

    fn flow_val(
        &mut self,
        t: &Term,
        scope: &str,
        sets: &mut DetHashMap<String, ClosureSet>,
        changed: &mut bool,
    ) -> ClosureSet {
        match t.kind {
            TermKind::Var => {
                if self.closures.contains(&t.name) {
                    let mut s = ClosureSet::new();
                    s.insert(t.name.clone());
                    return s;
                }
                if self.ctors.contains(&t.name) {
                    return ClosureSet::new();
                }
                if self.fns.contains_key(&t.name) {
                    return sets.get(&format!("r:{}", t.name)).cloned().unwrap_or_default();
                }
                sets.get(&format!("{scope}{}", t.name))
                    .cloned()
                    .unwrap_or_default()
            }
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let v = self.flow_val(&t.args[0], scope, sets, changed);
                *changed |= flow_add(sets, &format!("{scope}{}", t.binds[0].name), &v);
                self.flow_val(&t.args[1], scope, sets, changed)
            }
            TermKind::Match if !t.args.is_empty() => {
                let s = self.flow_val(&t.args[0], scope, sets, changed);
                let mut out = ClosureSet::new();
                for c in &t.cases {
                    if let Some(ref pat) = c.pattern {
                        flow_bind_pattern(pat, &s, scope, sets, changed);
                    }
                    if let Some(b) = c.body.as_deref() {
                        out.extend(self.flow_val(b, scope, sets, changed));
                    }
                }
                out
            }
            TermKind::If if t.args.len() == 3 => {
                let _ = self.flow_val(&t.args[0], scope, sets, changed);
                let mut out = self.flow_val(&t.args[1], scope, sets, changed);
                out.extend(self.flow_val(&t.args[2], scope, sets, changed));
                out
            }
            TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                let head = &t.args[0].name;
                let args = &t.args[1..];
                if self.fns.contains_key(head) {
                    for (i, a) in args.iter().enumerate() {
                        let v = self.flow_val(a, scope, sets, changed);
                        *changed |= flow_add(sets, &format!("p:{head}:{i}"), &v);
                    }
                    return sets.get(&format!("r:{head}")).cloned().unwrap_or_default();
                }
                if self.ctors.contains(head) {
                    for (i, a) in args.iter().enumerate() {
                        let v = self.flow_val(a, scope, sets, changed);
                        *changed |= flow_add(sets, &format!("c:{head}:{i}"), &v);
                    }
                    if self.closures.contains(head) {
                        let mut s = ClosureSet::new();
                        s.insert(head.clone());
                        return s;
                    }
                    return ClosureSet::new();
                }
                if head == "spawn" && args.len() == 2 {
                    let fn_s = self.flow_val(&args[0], scope, sets, changed);
                    let arg_s = self.flow_val(&args[1], scope, sets, changed);
                    *changed |= flow_add(sets, "spawn", &fn_s);
                    *changed |= flow_add(sets, &format!("p:{APPLY_PREFIX}1:0"), &fn_s);
                    *changed |= flow_add(sets, &format!("p:{APPLY_PREFIX}1:1"), &arg_s);
                    return ClosureSet::new();
                }
                for a in args {
                    let v = self.flow_val(a, scope, sets, changed);
                    *changed |= flow_add(sets, "heap", &v);
                }
                sets.get("heap").cloned().unwrap_or_default()
            }
            TermKind::Perform => {
                if let Some(op) = self.user_op(t) {
                    let mut hnames: Vec<String> = self.handlers.keys().cloned().collect();
                    hnames.sort_unstable();
                    for hname in hnames {
                        let Some(c) = self.handlers[&hname].clauses.get(&op.name).cloned() else {
                            continue;
                        };
                        let hscope = format!("h:{hname}:");
                        for (i, a) in t.args.iter().enumerate() {
                            let v = self.flow_val(a, scope, sets, changed);
                            if let Some(Some(pat)) = c.patterns.get(i) {
                                flow_bind_pattern(pat, &v, &hscope, sets, changed);
                            }
                        }
                    }
                    return sets
                        .get(&format!("op:{}", op.name))
                        .cloned()
                        .unwrap_or_default();
                }
                for a in &t.args {
                    let v = self.flow_val(a, scope, sets, changed);
                    *changed |= flow_add(sets, "heap", &v);
                }
                sets.get("heap").cloned().unwrap_or_default()
            }
            TermKind::Handle => {
                if let Ok((hname, hargs)) = self.handler_of(t) {
                    let params = self.handlers[&hname].decl.params.clone();
                    for (i, a) in hargs.iter().enumerate() {
                        let v = self.flow_val(a, scope, sets, changed);
                        if let Some(p) = params.get(i) {
                            *changed |= flow_add(sets, &format!("h:{hname}:{}", p.name), &v);
                        }
                    }
                    let mut out = self.flow_val(&t.args[0], scope, sets, changed);
                    if let Some(hans) = sets.get(&format!("hans:{hname}")) {
                        out.extend(hans.iter().cloned());
                    }
                    return out;
                }
                ClosureSet::new()
            }
            TermKind::Resume => {
                if let Some(hname) = scope.strip_prefix("h:").and_then(|s| s.strip_suffix(':'))
                    && let Some(info) = self.handlers.get(hname).cloned()
                    && !t.args.is_empty()
                {
                    let v0 = self.flow_val(&t.args[0], scope, sets, changed);
                    for op_name in &info.ops {
                        *changed |= flow_add(sets, &format!("op:{op_name}"), &v0);
                    }
                    for (i, a) in t.args[1..].iter().enumerate() {
                        let vi = self.flow_val(a, scope, sets, changed);
                        if let Some(p) = info.decl.params.get(i) {
                            *changed |= flow_add(sets, &format!("{scope}{}", p.name), &vi);
                        }
                    }
                    return sets
                        .get(&format!("hans:{hname}"))
                        .cloned()
                        .unwrap_or_default();
                }
                ClosureSet::new()
            }
            TermKind::Prod => {
                for a in &t.args {
                    let v = self.flow_val(a, scope, sets, changed);
                    *changed |= flow_add(sets, "tuple", &v);
                }
                ClosureSet::new()
            }
            TermKind::Proj if !t.args.is_empty() => {
                let _ = self.flow_val(&t.args[0], scope, sets, changed);
                sets.get("tuple").cloned().unwrap_or_default()
            }
            _ => {
                let mut out = ClosureSet::new();
                for a in &t.args {
                    out.extend(self.flow_val(a, scope, sets, changed));
                }
                for c in &t.cases {
                    if let Some(b) = c.body.as_deref() {
                        out.extend(self.flow_val(b, scope, sets, changed));
                    }
                }
                out
            }
        }
    }

    // -----------------------------------------------------------------------
    // Polyvariant Operation Analysis
    // -----------------------------------------------------------------------

    fn abs_of(&self, t: &Term, scope: &str, a: &AbsEnv) -> Option<ClosureSet> {
        let s: Option<ClosureSet> = match t.kind {
            TermKind::Var => {
                if let Some(v) = a.get(&t.name) {
                    Some(v.clone())
                } else if self.closures.contains(&t.name) {
                    let mut cs = ClosureSet::new();
                    cs.insert(t.name.clone());
                    Some(cs)
                } else {
                    self.flow.get(&format!("{scope}{}", t.name)).cloned()
                }
            }
            TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                if self.closures.contains(&t.args[0].name) {
                    let mut cs = ClosureSet::new();
                    cs.insert(t.args[0].name.clone());
                    Some(cs)
                } else {
                    None
                }
            }
            TermKind::Cast | TermKind::Tick if !t.args.is_empty() => {
                return self.abs_of(&t.args[0], scope, a);
            }
            _ => None,
        };
        s.filter(|cs| !cs.is_empty())
    }

    fn arm_live(&self, c: &Case, s: Option<&ClosureSet>) -> bool {
        let Some(cs) = s else { return true };
        let Some(ref pat) = c.pattern else {
            return true;
        };
        if pat.kind != PatternKind::Ctor || !self.closures.contains(&pat.name) {
            return true;
        }
        cs.contains(&pat.name)
    }

    fn param_sets(&self, fn_name: &str, args: Option<&[Option<ClosureSet>]>) -> Vec<String> {
        let d = &self.fns[fn_name];
        let mut out = vec![String::new(); d.params.len()];
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(global) = self.flow.get(&format!("p:{fn_name}:{i}")) else {
                continue;
            };
            if global.is_empty() {
                continue;
            }
            let mut chosen = global.clone();
            if let Some(arg_sets) = args
                && let Some(Some(arg_cs)) = arg_sets.get(i)
            {
                let meet: ClosureSet = arg_cs
                    .iter()
                    .filter(|c| global.contains(*c))
                    .cloned()
                    .collect();
                if !meet.is_empty() {
                    chosen = meet;
                }
            }
            *slot = set_key(&chosen);
        }
        out
    }

    fn ops_call_job(&mut self, fn_name: &str, sets: Vec<String>) -> OpSet {
        let key = call_key(fn_name, &sets);
        if let Some(existing) = self.ops_memo.get(&key) {
            return existing.clone();
        }
        self.ops_memo.insert(key.clone(), OpSet::new());
        self.ops_keys.push(key.clone());
        self.ops_jobs.insert(
            key,
            OpsJob::Call {
                fn_name: fn_name.to_string(),
                sets,
            },
        );
        self.ops_dirty = true;
        OpSet::new()
    }

    fn ops_clause_job(&mut self, handler: &str, op: &str) -> OpSet {
        let key = format!("clause:{handler}:{op}");
        if let Some(existing) = self.ops_memo.get(&key) {
            return existing.clone();
        }
        self.ops_memo.insert(key.clone(), OpSet::new());
        self.ops_keys.push(key.clone());
        self.ops_jobs.insert(
            key,
            OpsJob::Clause {
                handler: handler.to_string(),
                op: op.to_string(),
            },
        );
        self.ops_dirty = true;
        OpSet::new()
    }

    fn settle(&mut self) {
        while self.ops_dirty {
            self.ops_dirty = false;
            let mut idx = 0usize;
            while idx < self.ops_keys.len() {
                let key = self.ops_keys[idx].clone();
                idx += 1;
                let s = match &self.ops_jobs[&key] {
                    OpsJob::Call { fn_name, sets } => {
                        let fn_name = fn_name.clone();
                        let sets = sets.clone();
                        let d = self.fns[&fn_name].clone();
                        let mut a = AbsEnv::default();
                        for (i, p) in d.params.iter().enumerate() {
                            if !sets[i].is_empty() {
                                a.insert(p.name.clone(), parse_set(&sets[i]));
                            }
                        }
                        let mut acc = OpSet::new();
                        if let Some(body) = d.body.as_deref() {
                            self.abs_walk(body, &format!("v:{fn_name}:"), &a, &mut acc);
                        }
                        acc
                    }
                    OpsJob::Clause { handler, op } => {
                        let handler = handler.clone();
                        let op = op.clone();
                        let mut acc = OpSet::new();
                        if let Some(body) = self
                            .handlers
                            .get(&handler)
                            .and_then(|h| h.clauses.get(&op))
                            .and_then(|c| c.body.as_deref())
                            .cloned()
                        {
                            self.abs_walk(&body, &format!("h:{handler}:"), &AbsEnv::default(), &mut acc);
                        }
                        acc
                    }
                };
                if self.ops_memo.get(&key) != Some(&s) {
                    self.ops_memo.insert(key, s);
                    self.ops_dirty = true;
                }
            }
        }
    }

    fn call_ops(&mut self, fn_name: &str, sets: &[String]) -> OpSet {
        let key = call_key(fn_name, sets);
        let _ = self.ops_call_job(fn_name, sets.to_vec());
        self.settle();
        self.ops_memo.get(&key).cloned().unwrap_or_default()
    }

    fn clause_ops(&mut self, handler: &str, op: &str) -> OpSet {
        let key = format!("clause:{handler}:{op}");
        let _ = self.ops_clause_job(handler, op);
        self.settle();
        self.ops_memo.get(&key).cloned().unwrap_or_default()
    }

    fn handler_clause_ops(&mut self, handler: &str) -> OpSet {
        let ops = self.handlers[handler].ops.clone();
        let mut s = OpSet::new();
        for op in ops {
            s.extend(self.clause_ops(handler, &op));
        }
        s
    }

    fn abs_walk(&mut self, t: &Term, scope: &str, a: &AbsEnv, acc: &mut OpSet) {
        if t.is_type() {
            return;
        }
        match t.kind {
            TermKind::Perform => {
                if let Some(op) = self.user_op(t) {
                    acc.insert(op.name);
                }
            }
            TermKind::Handle => {
                if let Ok((hname, hargs)) = self.handler_of(t) {
                    for x in &hargs {
                        self.abs_walk(x, scope, a, acc);
                    }
                    let mut body_ops = OpSet::new();
                    self.abs_walk(&t.args[0], scope, a, &mut body_ops);
                    let handled: DetHashSet<String> = self.handlers[&hname]
                        .clauses
                        .keys()
                        .cloned()
                        .collect();
                    for k in body_ops {
                        if !handled.contains(&k) {
                            acc.insert(k);
                        }
                    }
                    let hops = self.handlers[&hname].ops.clone();
                    for op in hops {
                        let cops = self.ops_clause_job(&hname, &op);
                        acc.extend(cops);
                    }
                    return;
                }
            }
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                self.abs_walk(&t.args[0], scope, a, acc);
                let mut inner = a.clone();
                if let Some(cs) = self.abs_of(&t.args[0], scope, a) {
                    inner.insert(t.binds[0].name.clone(), cs);
                } else {
                    inner.remove(&t.binds[0].name);
                }
                self.abs_walk(&t.args[1], scope, &inner, acc);
                return;
            }
            TermKind::Match if !t.args.is_empty() => {
                self.abs_walk(&t.args[0], scope, a, acc);
                let s = self.abs_of(&t.args[0], scope, a);
                for c in &t.cases {
                    if !self.arm_live(c, s.as_ref()) {
                        continue;
                    }
                    let mut inner = a.clone();
                    if let Some(ref pat) = c.pattern {
                        let mut pnames = det_set();
                        pattern_names(pat, &mut pnames);
                        for n in pnames {
                            inner.remove(&n);
                        }
                    }
                    if let Some(b) = c.body.as_deref() {
                        self.abs_walk(b, scope, &inner, acc);
                    }
                }
                return;
            }
            TermKind::App
                if !t.args.is_empty()
                    && t.args[0].kind == TermKind::Var
                    && self.fns.contains_key(&t.args[0].name) =>
            {
                let fn_name = t.args[0].name.clone();
                let mut sets = Vec::with_capacity(t.args.len() - 1);
                for x in &t.args[1..] {
                    self.abs_walk(x, scope, a, acc);
                    sets.push(self.abs_of(x, scope, a));
                }
                let psets = self.param_sets(&fn_name, Some(&sets));
                let cops = self.ops_call_job(&fn_name, psets);
                acc.extend(cops);
                return;
            }
            _ => {}
        }
        for x in &t.args {
            self.abs_walk(x, scope, a, acc);
        }
        for c in &t.cases {
            if let Some(b) = c.body.as_deref() {
                self.abs_walk(b, scope, a, acc);
            }
        }
    }

    fn classify(&mut self) {
        let hnames: Vec<String> = self.handlers.keys().cloned().collect();
        for hname in hnames {
            let ops = self.handlers[&hname].ops.clone();
            for op in ops {
                let body = self.handlers[&hname].clauses[&op].body.as_deref().cloned();
                let tail_res = body.as_ref().is_some_and(tail_resumptive);
                let cops = self.clause_ops(&hname, &op);
                let is_in_place = tail_res && cops.is_empty();
                if let Some(h) = self.handlers.get_mut(&hname) {
                    h.in_place.insert(op, is_in_place);
                }
            }
        }
    }

    fn general(&self, h: &str, op: &str) -> bool {
        self.handlers
            .get(h)
            .is_some_and(|info| !info.in_place.get(op).copied().unwrap_or(false))
    }

    fn yields(&self, ops: &OpSet, ev: &Evidence) -> bool {
        ops.iter()
            .any(|op| ev.get(op).is_some_and(|h| self.general(h, op)))
    }

    fn multishot_in(&self, ops: &OpSet, ev: &Evidence) -> bool {
        ops.iter().any(|op| {
            ev.get(op).is_some_and(|h| {
                self.general(h, op) && self.handlers[h].decl.is_multishot()
            })
        })
    }

    fn cell_handlers(&self, ev: &Evidence) -> Vec<String> {
        let mut out: BTreeSet<String> = BTreeSet::new();
        for h in ev.values() {
            if !self.handlers[h].decl.params.is_empty() {
                out.insert(h.clone());
            }
        }
        out.into_iter().collect()
    }

    fn ops_in(&mut self, t: &Term, e: &TEnv) -> OpSet {
        loop {
            let mut acc = OpSet::new();
            self.abs_walk(t, &e.scope, &e.abs, &mut acc);
            if !self.ops_dirty {
                return acc;
            }
            self.settle();
        }
    }

    fn may_yield(&mut self, t: &Term, e: &TEnv) -> bool {
        if let Some(ref ce) = e.clause
            && ce.general
            && ce.pf.as_ref().is_some_and(|pf| pf.monadic)
            && contains_resume(t)
        {
            return true;
        }
        let ops = self.ops_in(t, e);
        self.yields(&ops, &e.ev)
    }

    fn is_inline_region(&self, e: &TEnv) -> bool {
        e.reg.has_handle && self.segment != e.reg.key
    }

    // -----------------------------------------------------------------------
    // Specialization Queue & Entry Driver
    // -----------------------------------------------------------------------

    fn spec_for(&mut self, fn_name: &str, ev: &Evidence, sets: Vec<String>, root: &str) -> Spec {
        let ops = self.call_ops(fn_name, &sets);
        let ev = ev_restrict(ev, &ops);
        let key = format!("{}|{}", call_key(fn_name, &sets), ev_key(&ev));
        if let Some(s) = self.specs.get(&key) {
            return s.clone();
        }
        let default_sets = self.param_sets(fn_name, None);
        let spawned = fn_name == format!("{APPLY_PREFIX}1") && !self.spawn_set.is_empty();
        let name = if (spawned
            && ev.is_empty()
            && sets.first().is_some_and(|s0| s0 == &set_key(&self.spawn_set)))
            || (!spawned && ev.is_empty() && sets == default_sets)
        {
            fn_name.to_string()
        } else {
            self.names += 1;
            self.specialized += 1;
            format!("{fn_name}%e{}", self.names)
        };
        let s = Spec {
            name,
            fn_name: fn_name.to_string(),
            sets,
            cells: self.cell_handlers(&ev),
            monadic: self.yields(&ops, &ev),
            ev,
            root: root.to_string(),
        };
        self.specs.insert(key.clone(), s.clone());
        self.spec_order.push(key.clone());
        self.queue.push(key);
        s
    }

    fn run(&mut self, entry: &str) -> Result<ModuleData, KernelError> {
        let mut seeded_roots = 0usize;
        if !entry.is_empty() {
            if !self.fns.contains_key(entry) {
                return Err(KernelError::msg(format!(
                    "core: entry {entry:?} has no body"
                )));
            }
            let sets = self.param_sets(entry, None);
            self.spec_for(entry, &Evidence::new(), sets, entry);
            seeded_roots += 1;
        }

        let mut called_by_c: DetHashSet<String> = det_set();
        for d in &self.md.decls {
            if d.has_attr("export") {
                called_by_c.insert(d.name.clone());
            }
            if let Some(body) = d.body.as_deref() {
                visit_terms(body, &mut |t| {
                    if t.kind == TermKind::App
                        && t.args.len() >= 2
                        && t.args[0].kind == TermKind::Var
                        && t.args[0].name == C_FUNCTION_BUILTIN
                        && let Some(target) = t.args.last()
                        && target.kind == TermKind::Var
                    {
                        called_by_c.insert(target.name.clone());
                    }
                    true
                });
            }
        }

        let decls_snapshot = self.md.decls.clone();
        for d in &decls_snapshot {
            if d.name != entry && self.fns.contains_key(&d.name) {
                let is_root = d.has_attr(ATTR_INTERRUPT)
                    || called_by_c.contains(&d.name)
                    || d.has_modifier(MODIFIER_EXPORT)
                    || d.has_modifier(MODIFIER_ADDRESS_TAKEN);
                if is_root {
                    let sets = self.param_sets(&d.name, None);
                    self.spec_for(&d.name, &Evidence::new(), sets, &d.name);
                    seeded_roots += 1;
                }
            }
        }

        let apply1 = format!("{APPLY_PREFIX}1");
        if !self.spawn_set.is_empty() && self.fns.contains_key(&apply1) {
            let mut sets = self.param_sets(&apply1, Some(&[Some(self.spawn_set.clone())]));
            if !sets.is_empty() {
                sets[0] = set_key(&self.spawn_set);
            }
            self.spec_for(&apply1, &Evidence::new(), sets, &apply1);
            seeded_roots += 1;
        }

        // Library mode with no explicit entry or export roots: seed all top-level functions
        // whose effects are already handled internally (or native), so library tests lower cleanly.
        if entry.is_empty() && seeded_roots == 0 {
            let fn_names = self.fn_order.clone();
            for fname in fn_names {
                let sets = self.param_sets(&fname, None);
                let ops = self.call_ops(&fname, &sets);
                let all_native = ops.iter().all(|op| self.native(op));
                if all_native {
                    self.spec_for(&fname, &Evidence::new(), sets, &fname);
                }
            }
        }

        let mut bodies: DetHashMap<String, Decl> = det_map();
        while (!self.queue.is_empty() || !self.work.is_empty()) && self.err.is_none() {
            if !self.work.is_empty() {
                let item = self.work.remove(0);
                match item {
                    WorkItem::Prompt(pf) => self.gen_prompt(&pf),
                    WorkItem::InPlaceClause { handler, op, name } => {
                        self.gen_in_place_clause(&handler, &op, &name);
                    }
                }
                continue;
            }
            let key = self.queue.remove(0);
            let spec = self.specs[&key].clone();
            let decl = self.translate_spec(&spec);
            bodies.insert(key, decl);
        }

        if let Some(e) = self.err.take() {
            return Err(e);
        }

        let mut out = self.md.clone();
        out.decls.clear();
        let mut emitted: DetHashSet<String> = det_set();
        let mut by_name: DetHashMap<String, String> = det_map();
        for key in &self.spec_order {
            let s = &self.specs[key];
            by_name.insert(s.name.clone(), key.clone());
        }
        for d in &self.md.decls {
            if d.kind == "handler" {
                continue;
            }
            if self.fns.contains_key(&d.name) {
                if let Some(key) = by_name.get(&d.name)
                    && let Some(body_decl) = bodies.get(key)
                {
                    out.decls.push(body_decl.clone());
                    emitted.insert(key.clone());
                }
            } else {
                out.decls.push(d.clone());
            }
        }
        for key in &self.spec_order {
            if !emitted.contains(key)
                && let Some(body_decl) = bodies.get(key)
            {
                out.decls.push(body_decl.clone());
            }
        }
        out.decls.extend(self.generated.clone());
        if !self.cont_ctors.is_empty() {
            out.decls.push(Decl {
                kind: "data".to_string(),
                name: CONT_DATA.to_string(),
                ctors: self.cont_ctors.clone(),
                ..Decl::default()
            });
            out.decls.push(Decl {
                kind: "fn".to_string(),
                name: CONT_APPLY.to_string(),
                params: vec![
                    Binding::new("c%".to_string(), Mult::Unrestricted, con(CONT_DATA)),
                    Binding::new("v%".to_string(), Mult::Unrestricted, int_type()),
                    Binding::new(YC_PARAM.to_string(), Mult::Unrestricted, array_of(int_type())),
                ],
                result: Some(Box::new(int_type())),
                effect: Row::single(EVIDENCE_LABEL),
                body: Some(Box::new(Term {
                    kind: TermKind::Match,
                    args: vec![var_term("c%")],
                    cases: self.cont_cases.clone(),
                    ..Term::default()
                })),
                ..Decl::default()
            });
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Term Translation (Compile-Time Selective CPS + Join Continuations)
    // -----------------------------------------------------------------------

    fn translate_spec(&mut self, s: &Spec) -> Decl {
        let mut d = self.fns[&s.fn_name].clone();
        let mut fl = FamilyLocals::default();
        let mut e = TEnv {
            fn_key: s.name.clone(),
            root: s.root.clone(),
            scope: format!("v:{}:", s.fn_name),
            vars: det_map(),
            abs: AbsEnv::default(),
            ev: s.ev.clone(),
            cells: det_map(),
            yc: String::new(),
            reg: Region {
                key: format!("{}|fn", s.name),
                has_handle: false,
                handler: None,
                pf: None,
                cell: String::new(),
                outer_cells: Vec::new(),
            },
            clause: None,
            salt: String::new(),
        };
        let mut params = d.params.clone();
        for (i, p) in d.params.iter().enumerate() {
            if let Some(set_str) = s.sets.get(i)
                && !set_str.is_empty()
            {
                e.abs.insert(p.name.clone(), parse_set(set_str));
            }
            fl.locals.insert(p.name.clone());
            if p.mult == Mult::Linear {
                fl.mults.insert(p.name.clone(), Mult::Linear);
            }
        }
        for hn in &s.cells {
            let name = format!("ev%{hn}");
            e.cells.insert(hn.clone(), name.clone());
            fl.locals.insert(name.clone());
            params.push(Binding::new(name, Mult::Unrestricted, array_of(int_type())));
        }
        if s.monadic {
            e.yc = YC_PARAM.to_string();
            fl.locals.insert(YC_PARAM.to_string());
            params.push(Binding::new(
                YC_PARAM.to_string(),
                Mult::Unrestricted,
                array_of(int_type()),
            ));
        }
        d.name = s.name.clone();
        d.params = params;
        let orig_body = d.body.as_deref().cloned().unwrap_or_default();
        d.body = Some(Box::new(self.tr(&orig_body, &e, &mut fl, None)));
        if !s.cells.is_empty() || s.monadic {
            d.effect = row_union(&d.effect, &Row::single(EVIDENCE_LABEL));
        }
        d
    }

    fn bind_atom(&mut self, v: Term, fl: &mut FamilyLocals, k: Cont) -> Term {
        let Some(kfn) = k else {
            return v;
        };
        if is_atom(&v) {
            return kfn(self, fl, v);
        }
        let name = self.fresh_local(fl, "t", Mult::Unrestricted);
        let atom = Term {
            kind: TermKind::Var,
            name: name.clone(),
            ty: v.ty.clone(),
            ..Term::default()
        };
        let rest = kfn(self, fl, atom);
        mk_let(name, v, rest)
    }

    fn tr(&mut self, t: &Term, e: &TEnv, fl: &mut FamilyLocals, k: Cont) -> Term {
        if self.err.is_some() {
            return unit_node();
        }
        if !self.may_yield(t, e) {
            let v = self.pure(t, e, fl);
            return self.bind_atom(v, fl, k);
        }
        match t.kind {
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let b = t.binds[0].clone();
                let set = self.abs_of(&t.args[0], &e.scope, &e.abs);
                let body_term = t.args[1].clone();
                let e_clone = e.clone();
                let cont: Cont = Some(Box::new(move |l: &mut Self, fl: &mut FamilyLocals, v: Term| {
                    let name = l.fresh_local(fl, &b.name, b.mult);
                    let atom = Term {
                        kind: TermKind::Var,
                        name: name.clone(),
                        ty: b.ty.clone(),
                        ..Term::default()
                    };
                    let inner_e = e_clone.with(&b.name, atom, set);
                    let body = l.tr(&body_term, &inner_e, fl, k);
                    mk_let(name, v, body)
                }));
                self.tr(&t.args[0], e, fl, cont)
            }
            TermKind::If if t.args.len() == 3 => {
                let ops = self.ops_in(t, e);
                let ms = self.multishot_in(&ops, &e.ev);
                let join = k.map(|kf| self.materialize(kf, e, fl, ms));
                let then_t = t.args[1].clone();
                let else_t = t.args[2].clone();
                let e_clone = e.clone();
                let cont: Cont = Some(Box::new(move |l: &mut Self, fl: &mut FamilyLocals, c: Term| {
                    let a = match join.clone() {
                        Some(j) => {
                            let e_a = e_clone.clone();
                            l.tr(
                                &then_t,
                                &e_clone,
                                fl,
                                Some(Box::new(move |l2, fl2, v| l2.join_call(&j, v, &e_a, fl2))),
                            )
                        }
                        None => l.tr(&then_t, &e_clone, fl, None),
                    };
                    let b = match join {
                        Some(j) => {
                            let e_b = e_clone.clone();
                            l.tr(
                                &else_t,
                                &e_clone,
                                fl,
                                Some(Box::new(move |l2, fl2, v| l2.join_call(&j, v, &e_b, fl2))),
                            )
                        }
                        None => l.tr(&else_t, &e_clone, fl, None),
                    };
                    mk_if(c, a, b)
                }));
                self.tr(&t.args[0], e, fl, cont)
            }
            TermKind::Match if !t.args.is_empty() => {
                let ops = self.ops_in(t, e);
                let ms = self.multishot_in(&ops, &e.ev);
                let join = k.map(|kf| self.materialize(kf, e, fl, ms));
                let live = self.abs_of(&t.args[0], &e.scope, &e.abs);
                let cases_src = t.cases.clone();
                let res_ty = t.ty.clone();
                let e_clone = e.clone();
                let cont: Cont = Some(Box::new(move |l: &mut Self, fl: &mut FamilyLocals, s: Term| {
                    let mut out_cases = Vec::new();
                    for c in &cases_src {
                        if !l.arm_live(c, live.as_ref()) {
                            continue;
                        }
                        let (pat, ce) = l.rename_pattern(c.pattern.as_ref(), &e_clone, fl);
                        let cbody_src = c.body.as_deref().cloned().unwrap_or_else(unit_node);
                        let body = match join.clone() {
                            Some(j) => {
                                let e_c = e_clone.clone();
                                l.tr(
                                    &cbody_src,
                                    &ce,
                                    fl,
                                    Some(Box::new(move |l2, fl2, v| l2.join_call(&j, v, &e_c, fl2))),
                                )
                            }
                            None => l.tr(&cbody_src, &ce, fl, None),
                        };
                        out_cases.push(Case {
                            pattern: pat,
                            body: Some(Box::new(body)),
                            span: c.span,
                        });
                    }
                    Term {
                        kind: TermKind::Match,
                        args: vec![s],
                        cases: out_cases,
                        ty: res_ty,
                        ..Term::default()
                    }
                }));
                self.tr(&t.args[0], e, fl, cont)
            }
            TermKind::Perform => {
                let t_clone = t.clone();
                let e_clone = e.clone();
                self.tr_args(
                    t.args.clone(),
                    e,
                    fl,
                    Box::new(move |l, fl, args| l.perform(&t_clone, args, &e_clone, fl, k)),
                )
            }
            TermKind::App if !t.args.is_empty() => {
                let t_clone = t.clone();
                let e_clone = e.clone();
                self.tr_args(
                    t.args[1..].to_vec(),
                    e,
                    fl,
                    Box::new(move |l, fl, args| l.call(&t_clone, args, &e_clone, fl, k)),
                )
            }
            TermKind::Handle => self.handle(t, e, fl, k),
            TermKind::Resume => self.resume(t, e, fl, k),
            TermKind::NewRegion | TermKind::Borrow | TermKind::Atomic | TermKind::Lam => {
                self.fail(KernelError::msg(format!(
                    "core: an operation handled outside a {} is performed inside it; its continuation cannot leave it",
                    t.kind
                )));
                unit_node()
            }
            _ => {
                if !t.cases.is_empty() || !t.binds.is_empty() {
                    self.fail(KernelError::msg(format!(
                        "core: cannot lower effects through {}",
                        t.kind
                    )));
                    return unit_node();
                }
                let t_clone = t.clone();
                self.tr_args(
                    t.args.clone(),
                    e,
                    fl,
                    Box::new(move |l, fl, args| {
                        let mut n = t_clone;
                        n.args = args;
                        l.bind_atom(n, fl, k)
                    }),
                )
            }
        }
    }

    fn tr_args(
        &mut self,
        args: Vec<Term>,
        e: &TEnv,
        fl: &mut FamilyLocals,
        done: ArgsCont,
    ) -> Term {
        let cap = args.len();
        self.tr_args_step(args, 0, Vec::with_capacity(cap), e, fl, done)
    }

    fn tr_args_step(
        &mut self,
        args: Vec<Term>,
        i: usize,
        mut acc: Vec<Term>,
        e: &TEnv,
        fl: &mut FamilyLocals,
        done: ArgsCont,
    ) -> Term {
        if i == args.len() {
            return done(self, fl, acc);
        }
        let a = args[i].clone();
        if !self.may_yield(&a, e) {
            let v = self.pure(&a, e, fl);
            let later = args[i + 1..].iter().any(|b| self.may_yield(b, e));
            if !later || is_atom(&v) {
                acc.push(v);
                return self.tr_args_step(args, i + 1, acc, e, fl, done);
            }
            let name = self.fresh_local(fl, "t", Mult::Unrestricted);
            let atom = Term {
                kind: TermKind::Var,
                name: name.clone(),
                ty: v.ty.clone(),
                ..Term::default()
            };
            acc.push(atom);
            let rest = self.tr_args_step(args, i + 1, acc, e, fl, done);
            return mk_let(name, v, rest);
        }
        let e_clone = e.clone();
        let cont: Cont = Some(Box::new(move |l: &mut Self, fl: &mut FamilyLocals, x: Term| {
            acc.push(x);
            l.tr_args_step(args, i + 1, acc, &e_clone, fl, done)
        }));
        self.tr(&a, e, fl, cont)
    }

    fn pure(&mut self, t: &Term, e: &TEnv, fl: &mut FamilyLocals) -> Term {
        if self.err.is_some() || t.is_type() {
            return t.clone();
        }
        match t.kind {
            TermKind::Var => {
                if let Some(a) = e.vars.get(&t.name) {
                    let mut v = a.clone();
                    if t.ty.is_some() {
                        v.ty = t.ty.clone();
                    }
                    return v;
                }
                t.clone()
            }
            TermKind::Lit | TermKind::Unit => t.clone(),
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let b = &t.binds[0];
                let value = self.pure(&t.args[0], e, fl);
                let name = self.fresh_local(fl, &b.name, b.mult);
                let mut nb = b.clone();
                nb.name = name.clone();
                let set = self.abs_of(&t.args[0], &e.scope, &e.abs);
                let inner_e = e.with(
                    &b.name,
                    Term {
                        kind: TermKind::Var,
                        name,
                        ty: b.ty.clone(),
                        ..Term::default()
                    },
                    set,
                );
                let body = self.pure(&t.args[1], &inner_e, fl);
                let mut out = t.clone();
                out.binds = vec![nb];
                out.args = vec![value, body];
                out
            }
            TermKind::Match if !t.args.is_empty() => {
                let mut out = t.clone();
                out.args = vec![self.pure(&t.args[0], e, fl)];
                out.cases.clear();
                let live = self.abs_of(&t.args[0], &e.scope, &e.abs);
                for c in &t.cases {
                    if !self.arm_live(c, live.as_ref()) {
                        continue;
                    }
                    let (pat, ce) = self.rename_pattern(c.pattern.as_ref(), e, fl);
                    let body = c
                        .body
                        .as_deref()
                        .map(|b| Box::new(self.pure(b, &ce, fl)));
                    out.cases.push(Case {
                        pattern: pat,
                        body,
                        span: c.span,
                    });
                }
                out
            }
            TermKind::NewRegion | TermKind::Borrow
                if !t.binds.is_empty() && t.args.len() == 1 =>
            {
                let b = &t.binds[0];
                let name = self.fresh_local(fl, &b.name, b.mult);
                let mut nb = b.clone();
                nb.name = name.clone();
                let inner_e = e.with(
                    &b.name,
                    Term {
                        kind: TermKind::Var,
                        name,
                        ty: b.ty.clone(),
                        ..Term::default()
                    },
                    None,
                );
                let mut out = t.clone();
                out.binds = vec![nb];
                out.args = vec![self.pure(&t.args[0], &inner_e, fl)];
                out
            }
            TermKind::Lam => {
                self.fail(KernelError::msg("core: lambda survived defunctionalization"));
                t.clone()
            }
            TermKind::Perform => {
                let args: Vec<Term> = t.args.iter().map(|a| self.pure(a, e, fl)).collect();
                self.perform(t, args, e, fl, None)
            }
            TermKind::App if !t.args.is_empty() => {
                let args: Vec<Term> = t.args[1..].iter().map(|a| self.pure(a, e, fl)).collect();
                self.call(t, args, e, fl, None)
            }
            TermKind::Handle => self.handle(t, e, fl, None),
            TermKind::Resume => self.resume(t, e, fl, None),
            _ => {
                let mut out = t.clone();
                out.args = t.args.iter().map(|a| self.pure(a, e, fl)).collect();
                for c in &mut out.cases {
                    if let Some(b) = c.body.as_deref() {
                        c.body = Some(Box::new(self.pure(b, e, fl)));
                    }
                }
                out
            }
        }
    }

    fn rename_pattern(
        &mut self,
        p: Option<&Pattern>,
        e: &TEnv,
        fl: &mut FamilyLocals,
    ) -> (Option<Pattern>, TEnv) {
        let Some(pat) = p else {
            return (None, e.clone());
        };
        let mut np = pat.clone();
        let mut cur_e = e.clone();
        if pat.kind == PatternKind::Var {
            let name = self.fresh_local(fl, &pat.name, Mult::Unrestricted);
            np.name = name.clone();
            cur_e = cur_e.with(&pat.name, var_term(name), None);
        }
        if !pat.args.is_empty() {
            let mut new_args = Vec::with_capacity(pat.args.len());
            for a in &pat.args {
                let (na, next_e) = self.rename_pattern(Some(a), &cur_e, fl);
                cur_e = next_e;
                new_args.push(na.unwrap());
            }
            np.args = new_args;
        }
        (Some(np), cur_e)
    }

    fn materialize(
        &mut self,
        k: ContFn,
        e: &TEnv,
        fl: &mut FamilyLocals,
        multishot: bool,
    ) -> JoinFn {
        self.names += 1;
        let id = self.names;
        let jname = format!("j%{id}");
        let ctor = format!("K%{id}");
        let x = self.fresh_local(fl, "x", Mult::Unrestricted);
        let saved = std::mem::replace(&mut self.segment, e.reg.key.clone());
        let body = k(self, fl, var_term(&x));
        self.segment = saved;

        let mut free: BTreeSet<String> = BTreeSet::new();
        free_locals(&body, &fl.locals, &mut det_map(), &mut free);
        free.remove(&x);
        free.remove(&e.yc);
        let fields: Vec<String> = free.into_iter().collect();

        if multishot {
            for f in &fields {
                if fl.mults.get(f) == Some(&Mult::Linear) {
                    let base = f.split('%').next().unwrap_or(f);
                    self.fail(KernelError::msg(format!(
                        "core: the continuation of a multishot handler's operation captures the linear value {base}; it could be used twice"
                    )));
                }
            }
        }

        let mut jparams = fields.clone();
        jparams.push(x);
        jparams.push(e.yc.clone());
        self.emit_fn(jname.clone(), jparams, body, true);

        let pat = Pattern {
            kind: PatternKind::Ctor,
            name: ctor.clone(),
            args: fields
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
        let mut call_args: Vec<Term> = fields.iter().map(var_term).collect();
        call_args.push(var_term("v%"));
        call_args.push(var_term(YC_PARAM));
        self.add_cont(
            ctor.clone(),
            fields.len(),
            Case {
                pattern: Some(pat),
                body: Some(Box::new(mk_app(&jname, call_args))),
                span: Span::ZERO,
            },
        );
        JoinFn {
            name: jname,
            ctor,
            fields,
        }
    }

    fn join_call(&mut self, j: &JoinFn, v: Term, e: &TEnv, fl: &mut FamilyLocals) -> Term {
        let mut args: Vec<Term> = j.fields.iter().map(var_term).collect();
        args.push(v);
        args.push(var_term(&e.yc));
        let call = mk_app(&j.name, args);
        if !self.is_inline_region(e) {
            return call;
        }
        let r = self.new_name("r");
        fl.locals.insert(r.clone());
        let prompt = self.prompt_call(&e.reg, int_lit(0), e);
        mk_let(
            r.clone(),
            call,
            mk_if(tag_is_zero(&e.yc), var_term(r), prompt),
        )
    }

    fn cont_value(
        &mut self,
        k: Cont,
        e: &TEnv,
        fl: &mut FamilyLocals,
        multishot: bool,
    ) -> Term {
        let Some(kf) = k else {
            self.ensure_identity();
            return var_term(CONT_IDENTITY);
        };
        let j = self.materialize(kf, e, fl, multishot);
        if j.fields.is_empty() {
            return var_term(j.ctor);
        }
        let args: Vec<Term> = j.fields.iter().map(var_term).collect();
        mk_app(&j.ctor, args)
    }

    fn emit_fn(&mut self, name: String, params: Vec<String>, body: Term, effectful: bool) {
        let bs = params
            .into_iter()
            .map(|p| Binding::new(p, Mult::Unrestricted, int_type()))
            .collect();
        self.generated.push(Decl {
            kind: "fn".to_string(),
            name,
            params: bs,
            result: Some(Box::new(int_type())),
            effect: if effectful {
                Row::single(EVIDENCE_LABEL)
            } else {
                Row::empty()
            },
            body: Some(Box::new(body)),
            ..Decl::default()
        });
    }

    fn add_cont(&mut self, ctor: String, fields: usize, arm: Case) {
        let mut ty = con(CONT_DATA);
        for i in (0..fields).rev() {
            ty = Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new(
                    format!("f{i}"),
                    Mult::Unrestricted,
                    int_type(),
                )],
                args: vec![ty],
                ..Term::default()
            };
        }
        self.cont_ctors.push(Ctor {
            name: ctor,
            ty: Some(Box::new(ty)),
            span: Span::ZERO,
        });
        self.cont_cases.push(arm);
    }

    fn ensure_identity(&mut self) {
        if self.cont_ctors.iter().any(|c| c.name == CONT_IDENTITY) {
            return;
        }
        self.add_cont(
            CONT_IDENTITY.to_string(),
            0,
            Case {
                pattern: Some(Pattern {
                    kind: PatternKind::Ctor,
                    name: CONT_IDENTITY.to_string(),
                    ..Pattern::default()
                }),
                body: Some(Box::new(var_term("v%"))),
                span: Span::ZERO,
            },
        );
        let first = mk_app(
            CONT_APPLY,
            vec![var_term("k1%"), var_term("v%"), var_term(YC_PARAM)],
        );
        let then = mk_app(
            CONT_APPLY,
            vec![var_term("k2%"), var_term("r%"), var_term(YC_PARAM)],
        );
        let compose = cell_set(
            YC_PARAM,
            YC_CONT,
            mk_app(
                CONT_COMPOSE,
                vec![cell_get(YC_PARAM, YC_CONT), var_term("k2%")],
            ),
            int_lit(0),
        );
        self.add_cont(
            CONT_COMPOSE.to_string(),
            2,
            Case {
                pattern: Some(Pattern {
                    kind: PatternKind::Ctor,
                    name: CONT_COMPOSE.to_string(),
                    args: vec![
                        Pattern {
                            kind: PatternKind::Var,
                            name: "k1%".to_string(),
                            lit: "k1%".to_string(),
                            ..Pattern::default()
                        },
                        Pattern {
                            kind: PatternKind::Var,
                            name: "k2%".to_string(),
                            lit: "k2%".to_string(),
                            ..Pattern::default()
                        },
                    ],
                    ..Pattern::default()
                }),
                body: Some(Box::new(mk_let(
                    "r%".to_string(),
                    first,
                    mk_if(tag_is_zero(YC_PARAM), then, compose),
                ))),
                span: Span::ZERO,
            },
        );
    }

    fn yield_to(&self, op: &OpInfo, args: Vec<Term>, kk: Term, e: &TEnv, tail: Term) -> Term {
        let mut body = tail;
        for (i, a) in args.into_iter().enumerate().rev() {
            body = cell_set(&e.yc, YC_ARGS + i as i64, a, body);
        }
        body = cell_set(&e.yc, YC_CONT, kk, body);
        cell_set(&e.yc, YC_TAG, int_lit(op.tag as i64), body)
    }

    fn after_yield(&self, e: &TEnv) -> Term {
        if self.is_inline_region(e) {
            self.prompt_call(&e.reg, int_lit(0), e)
        } else {
            int_lit(0)
        }
    }

    fn prompt_call(&self, r: &Region, v: Term, e: &TEnv) -> Term {
        let pf = r.pf.as_ref().expect("inline region must have promptFn");
        let mut args = vec![v];
        if !r.cell.is_empty() {
            args.push(var_term(&r.cell));
        }
        for c in &r.outer_cells {
            args.push(var_term(c));
        }
        args.push(var_term(&e.yc));
        mk_app(&pf.name, args)
    }

    fn bind_yield(
        &mut self,
        c: Term,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
        multishot: bool,
    ) -> Term {
        if k.is_none() && !self.is_inline_region(e) {
            return c;
        }
        let r = self.fresh_local(fl, "r", Mult::Unrestricted);
        let (normal, yielded) = match k {
            None => (var_term(&r), self.after_yield(e)),
            Some(kf) => {
                let j = self.materialize(kf, e, fl, multishot);
                let norm = self.join_call(&j, var_term(&r), e, fl);
                let kk = if j.fields.is_empty() {
                    var_term(&j.ctor)
                } else {
                    mk_app(&j.ctor, j.fields.iter().map(var_term).collect())
                };
                self.ensure_identity();
                let y = cell_set(
                    &e.yc,
                    YC_CONT,
                    mk_app(CONT_COMPOSE, vec![cell_get(&e.yc, YC_CONT), kk]),
                    self.after_yield(e),
                );
                (norm, y)
            }
        };
        mk_let(r, c, mk_if(tag_is_zero(&e.yc), normal, yielded))
    }

    fn unhandled(&mut self, op: &str, e: &TEnv, span: Span) {
        let (eff, _) = split_label(op);
        let op_name = operation_name(op);
        let eff_name = if eff.is_empty() { op } else { eff };
        self.fail(KernelError::Diag(CoreDiagnostic {
            code: "E.UNHANDLED".to_string(),
            message: format!(
                "entry {} performs {op_name} of effect {eff_name}, which no handler handles; native code needs a handler or a built-in effect",
                e.root
            ),
            span,
        }));
    }

    // -----------------------------------------------------------------------
    // Perform, Call, Handle, Resume
    // -----------------------------------------------------------------------

    fn perform(
        &mut self,
        t: &Term,
        args: Vec<Term>,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
    ) -> Term {
        let Some(op) = self.user_op(t) else {
            let mut n = t.clone();
            n.args = args;
            return self.bind_atom(n, fl, k);
        };
        if args.len() != op.arity {
            self.fail(KernelError::msg(format!(
                "core: {} is performed with {} arguments; it takes {}",
                op.name,
                args.len(),
                op.arity
            )));
            return unit_node();
        }
        let Some(hn) = e.ev.get(&op.name).cloned() else {
            if self.native(&op.name) {
                let mut n = t.clone();
                n.args = args;
                return self.bind_atom(n, fl, k);
            }
            self.unhandled(&op.name, e, t.span);
            return unit_node();
        };
        let h = self.handlers[&hn].clone();
        if h.in_place.get(&op.name).copied().unwrap_or(false) {
            let clause = &h.clauses[&op.name];
            if clause.body.as_deref().is_some_and(|b| term_size(b) <= INLINE_CLAUSE_SIZE) {
                return self.inline_clause(&h, &op.name, args, e, fl, k);
            }
            let cname = self.in_place_clause(&hn, &op.name);
            let mut call_args = args;
            if let Some(c) = e.cells.get(&hn) {
                call_args.push(var_term(c));
            }
            let mut call = mk_app(&cname, call_args);
            call.ty = t.ty.clone();
            return self.bind_atom(call, fl, k);
        }

        let multishot = h.decl.is_multishot();
        if self.is_inline_region(e)
            && e.reg.handler.as_deref() == Some(hn.as_str())
            && h.clauses.contains_key(&op.name)
        {
            if k.is_none()
                && let Some(code) = self.inline_general(&h, &op, &args, e, fl)
            {
                return code;
            }
            let pf = e.reg.pf.as_ref().unwrap().clone();
            let has_res = h.clauses[&op.name]
                .body
                .as_deref()
                .is_some_and(contains_resume);
            let kk = if has_res {
                self.cont_value(k, e, fl, multishot)
            } else {
                int_lit(0)
            };
            let mut call_args = args;
            call_args.push(kk);
            if !e.reg.cell.is_empty() {
                call_args.push(var_term(&e.reg.cell));
            }
            for c in &e.reg.outer_cells {
                call_args.push(var_term(c));
            }
            if self.clause_yields(&pf, &op.name) {
                call_args.push(var_term(&e.yc));
            }
            return mk_app(&pf.clause_fns[&op.name], call_args);
        }

        let kk = self.cont_value(k, e, fl, multishot);
        let tail = self.after_yield(e);
        self.yield_to(&op, args, kk, e, tail)
    }

    fn call(
        &mut self,
        t: &Term,
        args: Vec<Term>,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
    ) -> Term {
        let head = &t.args[0];
        if head.kind != TermKind::Var || !self.fns.contains_key(&head.name) {
            let mut n = t.clone();
            let mut full = Vec::with_capacity(args.len() + 1);
            full.push(self.pure(head, e, fl));
            full.extend(args);
            n.args = full;
            return self.bind_atom(n, fl, k);
        }
        let arg_sets: Vec<Option<ClosureSet>> = t.args[1..]
            .iter()
            .map(|a| self.abs_of(a, &e.scope, &e.abs))
            .collect();
        let sets = self.param_sets(&head.name, Some(&arg_sets));
        let ops = self.call_ops(&head.name, &sets);
        for op in &ops {
            if !e.ev.contains_key(op) && !self.native(op) {
                self.unhandled(op, e, t.span);
                return unit_node();
            }
        }
        let s = self.spec_for(&head.name, &e.ev, sets, &e.root);
        let mut call_args = Vec::with_capacity(args.len() + s.cells.len() + 2);
        call_args.push(var_term(&s.name));
        call_args.extend(args);
        for h in &s.cells {
            call_args.push(var_term(&e.cells[h]));
        }
        if s.monadic {
            call_args.push(var_term(&e.yc));
        }
        let c = if call_args.len() == 1 {
            Term {
                kind: TermKind::Var,
                name: s.name.clone(),
                ty: t.ty.clone(),
                ..Term::default()
            }
        } else {
            Term {
                kind: TermKind::App,
                args: call_args,
                ty: t.ty.clone(),
                ..Term::default()
            }
        };
        if !s.monadic {
            return self.bind_atom(c, fl, k);
        }
        let ms = self.multishot_in(&ops, &e.ev);
        self.bind_yield(c, e, fl, k, ms)
    }

    fn handle(
        &mut self,
        t: &Term,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
    ) -> Term {
        let (hname, hargs) = match self.handler_of(t) {
            Ok(v) => v,
            Err(err) => {
                self.fail(err);
                return unit_node();
            }
        };
        self.handles += 1;
        let t_clone = t.clone();
        let e_clone = e.clone();
        self.tr_args(
            hargs,
            e,
            fl,
            Box::new(move |l, fl, params| {
                let h = l.handlers[&hname].clone();
                let mut cell = String::new();
                let n_params = params.len();
                if n_params > 0 {
                    cell = l.fresh_local(fl, "ev", Mult::Unrestricted);
                }
                let wrap_cell = |mut code: Term| -> Term {
                    if n_params > 0 {
                        for (i, p) in params.iter().enumerate().rev() {
                            code = cell_set(&cell, i as i64, p.clone(), code);
                        }
                        code = mk_let(
                            cell.clone(),
                            mk_app("array_new", vec![int_lit(n_params as i64), int_lit(0)]),
                            code,
                        );
                    }
                    code
                };

                let mut inner = e_clone.clone();
                for op in &h.ops {
                    inner.ev.insert(op.clone(), hname.clone());
                }
                if !cell.is_empty() {
                    inner.cells.insert(hname.clone(), cell.clone());
                }
                let body = &t_clone.args[0];
                let body_ops = l.ops_in(body, &inner);
                if !l.yields(&body_ops, &inner.ev) {
                    let code = wrap_cell(l.pure(body, &inner, fl));
                    return l.bind_atom(code, fl, k);
                }
                let Some(pf) = l.prompt_for(&hname, &e_clone, &body_ops, t_clone.span) else {
                    return unit_node();
                };
                let mut own_yc = String::new();
                if inner.yc.is_empty() {
                    own_yc = l.fresh_local(fl, "yc", Mult::Unrestricted);
                    inner.yc = own_yc.clone();
                }
                let outer_cells: Vec<String> = pf
                    .cells
                    .iter()
                    .map(|hn| e_clone.cells[hn].clone())
                    .collect();
                l.site_counter += 1;
                let reg_id = l.site_counter;
                inner.reg = Region {
                    key: format!("{}|h{reg_id}", e_clone.fn_key),
                    has_handle: true,
                    handler: Some(hname.clone()),
                    pf: Some(pf.clone()),
                    cell: cell.clone(),
                    outer_cells,
                };
                let mut code = l.tr(body, &inner, fl, None);
                if !own_yc.is_empty() {
                    let mut used: BTreeSet<String> = BTreeSet::new();
                    free_locals(&code, &fl.locals, &mut det_map(), &mut used);
                    if used.contains(&own_yc) {
                        code = mk_let(
                            own_yc,
                            mk_app(
                                "array_new",
                                vec![int_lit(YC_ARGS + l.max_arity as i64), int_lit(0)],
                            ),
                            code,
                        );
                    }
                }
                code = wrap_cell(code);
                if pf.monadic {
                    let t_ops = l.ops_in(&t_clone, &e_clone);
                    let ms = l.multishot_in(&t_ops, &e_clone.ev);
                    l.bind_yield(code, &e_clone, fl, k, ms)
                } else {
                    l.bind_atom(code, fl, k)
                }
            }),
        )
    }

    fn resume(
        &mut self,
        t: &Term,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
    ) -> Term {
        let Some(ce) = e.clause.clone() else {
            self.fail(KernelError::msg("core: resume outside a handler clause"));
            return unit_node();
        };
        if t.args.is_empty() {
            self.fail(KernelError::msg("core: malformed resume"));
            return unit_node();
        }
        let e_clone = e.clone();
        self.tr_args(
            t.args.clone(),
            e,
            fl,
            Box::new(move |l, fl, vals| {
                let v = vals[0].clone();
                let ps = &vals[1..];
                if let Some(ref rest) = ce.rest {
                    let mut body = mk_let(ce.x.clone(), v, rest.clone());
                    for (i, snap) in ce.snaps.iter().enumerate().rev() {
                        let p = if !ps.is_empty() {
                            ps[i].clone()
                        } else {
                            var_term(snap)
                        };
                        body = cell_set(&ce.cell, i as i64, p, body);
                    }
                    return l.bind_atom(body, fl, k);
                }
                if !ce.general {
                    if ps.is_empty() {
                        return l.bind_atom(v, fl, k);
                    }
                    let r = l.fresh_local(fl, "r", Mult::Unrestricted);
                    let mut body = var_term(&r);
                    for (i, p) in ps.iter().enumerate().rev() {
                        body = cell_set(&ce.cell, i as i64, p.clone(), body);
                    }
                    return l.bind_atom(mk_let(r, v, body), fl, k);
                }
                let pf = ce.pf.as_ref().unwrap();
                let mut args = vec![mk_app(
                    CONT_APPLY,
                    vec![var_term(&ce.k), v, var_term(&e_clone.yc)],
                )];
                if !ce.cell.is_empty() {
                    args.push(var_term(&ce.cell));
                }
                for hn in &pf.cells {
                    args.push(var_term(&e_clone.cells[hn]));
                }
                args.push(var_term(&e_clone.yc));
                let mut code = mk_app(&pf.name, args);
                for (i, snap) in ce.snaps.iter().enumerate().rev() {
                    let p = if !ps.is_empty() {
                        ps[i].clone()
                    } else {
                        var_term(snap)
                    };
                    code = cell_set(&ce.cell, i as i64, p, code);
                }
                if pf.monadic {
                    let prop_set: OpSet = pf.prop.iter().cloned().collect();
                    let ms = l.multishot_in(&prop_set, &pf.ev)
                        || l.handlers[&ce.handler].decl.is_multishot();
                    l.bind_yield(code, &e_clone, fl, k, ms)
                } else {
                    l.bind_atom(code, fl, k)
                }
            }),
        )
    }

    // -----------------------------------------------------------------------
    // Prompts, Frames, General Clauses, In-Place Clauses
    // -----------------------------------------------------------------------

    fn prompt_for(
        &mut self,
        hname: &str,
        e: &TEnv,
        body_ops: &OpSet,
        span: Span,
    ) -> Option<PromptFn> {
        let h = self.handlers[hname].clone();
        let mut prop: Vec<String> = Vec::new();
        for op in body_ops {
            if !h.clauses.contains_key(op)
                && let Some(outer_h) = e.ev.get(op)
                && self.general(outer_h, op)
            {
                prop.push(op.clone());
            }
        }
        let clause_ops = self.handler_clause_ops(hname);
        for op in &clause_ops {
            if !e.ev.contains_key(op) && !self.native(op) {
                self.unhandled(op, e, span);
                return None;
            }
        }
        let mut need = clause_ops.clone();
        for op in &prop {
            need.insert(op.clone());
        }
        let ev = ev_restrict(&e.ev, &need);
        let key = format!("{hname}|{}|{}", ev_key(&ev), prop.join(","));
        if let Some(pf) = self.prompts.get(&key) {
            return Some(pf.clone());
        }
        self.names += 1;
        let n = self.names;
        let mut clause_fns = det_map();
        for op in &h.ops {
            if !h.in_place.get(op).copied().unwrap_or(false) {
                clause_fns.insert(
                    op.clone(),
                    format!("clause%{hname}%{}%{n}", operation_name(op)),
                );
            }
        }
        let pf = PromptFn {
            name: format!("prompt%{hname}%{n}"),
            handler: hname.to_string(),
            monadic: !prop.is_empty() || self.yields(&clause_ops, &ev),
            cells: self.cell_handlers(&ev),
            ev,
            prop,
            clause_fns,
            frame: format!("Kp%{n}"),
        };
        self.prompts.insert(key, pf.clone());
        self.work.push(WorkItem::Prompt(pf.clone()));
        Some(pf)
    }

    fn clause_yields(&self, pf: &PromptFn, op: &str) -> bool {
        pf.monadic
            || self.handlers[&pf.handler].clauses[op]
                .body
                .as_deref()
                .is_some_and(contains_resume)
    }

    fn prompt_params(&self, pf: &PromptFn) -> Vec<String> {
        let mut ps = Vec::new();
        if !self.handlers[&pf.handler].decl.params.is_empty() {
            ps.push("cell%".to_string());
        }
        for hn in &pf.cells {
            ps.push(format!("ev%{hn}"));
        }
        ps.push(YC_PARAM.to_string());
        ps
    }

    fn clause_rest(&self, pf: &PromptFn, op: &str) -> Vec<String> {
        let mut rest = self.prompt_params(pf);
        if !self.clause_yields(pf, op) {
            rest.pop();
        }
        rest
    }

    fn gen_prompt(&mut self, pf: &PromptFn) {
        let h = self.handlers[&pf.handler].clone();
        let rest = self.prompt_params(pf);
        let general_ops: Vec<String> = h
            .ops
            .iter()
            .filter(|op| !h.in_place.get(*op).copied().unwrap_or(false))
            .cloned()
            .collect();

        let mut dispatch: Option<Term> = None;
        if !pf.prop.is_empty() {
            let mut frame_args = Vec::new();
            let mut snaps = Vec::new();
            if !h.decl.params.is_empty() {
                frame_args.push(var_term("cell%"));
                for i in 0..h.decl.params.len() {
                    let s = format!("s%{i}");
                    snaps.push(s.clone());
                    frame_args.push(var_term(s));
                }
            }
            for hn in &pf.cells {
                frame_args.push(var_term(format!("ev%{hn}")));
            }
            frame_args.push(cell_get(YC_PARAM, YC_CONT));
            let mut d = cell_set(
                YC_PARAM,
                YC_CONT,
                mk_app(&pf.frame, frame_args),
                int_lit(0),
            );
            for (i, s) in snaps.into_iter().enumerate().rev() {
                d = mk_let(s, cell_get("cell%", i as i64), d);
            }
            dispatch = Some(d);
            self.gen_frame(pf, &rest);
        }

        for op_name in general_ops.iter().rev() {
            let op = self.ops[op_name].clone();
            let mut args = Vec::with_capacity(op.arity + rest.len() + 1);
            for a in 0..op.arity {
                args.push(cell_get(YC_PARAM, YC_ARGS + a as i64));
            }
            args.push(cell_get(YC_PARAM, YC_CONT));
            for p in self.clause_rest(pf, op_name) {
                args.push(var_term(p));
            }
            let run = cell_set(
                YC_PARAM,
                YC_TAG,
                int_lit(0),
                mk_app(&pf.clause_fns[op_name], args),
            );
            dispatch = match dispatch {
                None => Some(run),
                Some(prev) => {
                    let test = Term {
                        kind: TermKind::Prim,
                        name: "≡".to_string(),
                        args: vec![var_term("tag%"), int_lit(op.tag as i64)],
                        ty: Some(Box::new(bool_type())),
                        ..Term::default()
                    };
                    Some(mk_if(test, run, prev))
                }
            };
        }

        let Some(disp) = dispatch else {
            self.fail(KernelError::msg(format!(
                "core: handler {} has a prompt but no clause reached by yielding",
                h.decl.name
            )));
            return;
        };
        let body = mk_let(
            "tag%".to_string(),
            cell_get(YC_PARAM, YC_TAG),
            mk_if(
                Term {
                    kind: TermKind::Prim,
                    name: "≡".to_string(),
                    args: vec![var_term("tag%"), int_lit(0)],
                    ty: Some(Box::new(bool_type())),
                    ..Term::default()
                },
                var_term("r%"),
                disp,
            ),
        );
        let mut params = vec!["r%".to_string()];
        params.extend(rest);
        self.emit_fn(pf.name.clone(), params, body, true);

        for op_name in &general_ops {
            let c_rest = self.clause_rest(pf, op_name);
            self.gen_clause(pf, op_name, c_rest);
        }
    }

    fn gen_frame(&mut self, pf: &PromptFn, rest: &[String]) {
        let h = self.handlers[&pf.handler].clone();
        let mut pat_args = Vec::new();
        let mut snaps = Vec::new();
        if !h.decl.params.is_empty() {
            pat_args.push(Pattern {
                kind: PatternKind::Var,
                name: "cell%".to_string(),
                lit: "cell%".to_string(),
                ..Pattern::default()
            });
            for i in 0..h.decl.params.len() {
                let s = format!("s%{i}");
                pat_args.push(Pattern {
                    kind: PatternKind::Var,
                    name: s.clone(),
                    lit: s.clone(),
                    ..Pattern::default()
                });
                snaps.push((i as i64, s));
            }
        }
        for hn in &pf.cells {
            let pn = format!("ev%{hn}");
            pat_args.push(Pattern {
                kind: PatternKind::Var,
                name: pn.clone(),
                lit: pn,
                ..Pattern::default()
            });
        }
        pat_args.push(Pattern {
            kind: PatternKind::Var,
            name: "pk%".to_string(),
            lit: "pk%".to_string(),
            ..Pattern::default()
        });
        let fields = pat_args.len();
        let resumed = mk_app(
            CONT_APPLY,
            vec![var_term("pk%"), var_term("v%"), var_term(YC_PARAM)],
        );
        let mut call_args = vec![resumed];
        for p in rest {
            call_args.push(var_term(p));
        }
        let mut body = mk_app(&pf.name, call_args);
        for (i, s) in snaps.into_iter().rev() {
            body = cell_set("cell%", i, var_term(s), body);
        }
        self.add_cont(
            pf.frame.clone(),
            fields,
            Case {
                pattern: Some(Pattern {
                    kind: PatternKind::Ctor,
                    name: pf.frame.clone(),
                    args: pat_args,
                    ..Pattern::default()
                }),
                body: Some(Box::new(body)),
                span: Span::ZERO,
            },
        );
    }

    fn gen_clause(&mut self, pf: &PromptFn, op: &str, rest: Vec<String>) {
        let h = self.handlers[&pf.handler].clone();
        let c = h.clauses[op].clone();
        let fn_name = pf.clause_fns[op].clone();
        let mut fl = FamilyLocals::default();
        let mut e = TEnv {
            fn_key: fn_name.clone(),
            root: pf.name.clone(),
            scope: format!("h:{}:", h.decl.name),
            vars: det_map(),
            abs: AbsEnv::default(),
            ev: pf.ev.clone(),
            cells: det_map(),
            yc: if self.clause_yields(pf, op) {
                YC_PARAM.to_string()
            } else {
                String::new()
            },
            reg: Region {
                key: format!("{fn_name}|fn"),
                has_handle: false,
                handler: None,
                pf: None,
                cell: String::new(),
                outer_cells: Vec::new(),
            },
            clause: None,
            salt: String::new(),
        };
        for hn in &pf.cells {
            e.cells.insert(hn.clone(), format!("ev%{hn}"));
        }
        let mut params = Vec::new();
        let mut complex_pats: Vec<(String, Pattern)> = Vec::new();
        for (i, p_opt) in c.patterns.iter().enumerate() {
            let pname = format!("a%{i}");
            params.push(pname.clone());
            if let Some(p) = p_opt {
                match p.kind {
                    PatternKind::Var => {
                        e.vars.insert(p.name.clone(), var_term(&pname));
                    }
                    PatternKind::Wildcard => {}
                    _ => complex_pats.push((pname, p.clone())),
                }
            }
        }
        params.push("k%".to_string());
        params.extend(rest);
        for p in &params {
            fl.locals.insert(p.clone());
        }
        let cell = if h.decl.params.is_empty() {
            String::new()
        } else {
            "cell%".to_string()
        };
        let loads = self.param_loads(&mut e, &mut fl, &h, &c);
        e.clause = Some(ClauseEnv {
            general: true,
            handler: h.decl.name.clone(),
            pf: Some(pf.clone()),
            cell: cell.clone(),
            snaps: loads.clone(),
            k: "k%".to_string(),
            rest: None,
            x: String::new(),
        });
        let raw_body = wrap_complex_clause_patterns(
            c.body.as_deref().cloned().unwrap_or_else(unit_node),
            complex_pats,
        );
        let body = self.tr(&raw_body, &e, &mut fl, None);
        let body = load_params(body, &cell, &loads, &fl.locals);
        self.emit_fn(fn_name, params, body, true);
    }

    fn in_place_clause(&mut self, hname: &str, op: &str) -> String {
        let key = format!("{hname}|{op}");
        if let Some(name) = self.clause_fns.get(&key) {
            return name.clone();
        }
        let tag = self.ops[op].tag;
        let name = format!("clause%{hname}%{}%{tag}", operation_name(op));
        self.clause_fns.insert(key, name.clone());
        self.work.push(WorkItem::InPlaceClause {
            handler: hname.to_string(),
            op: op.to_string(),
            name: name.clone(),
        });
        name
    }

    fn gen_in_place_clause(&mut self, hname: &str, op: &str, name: &str) {
        let h = self.handlers[hname].clone();
        let c = h.clauses[op].clone();
        let mut fl = FamilyLocals::default();
        let mut e = TEnv {
            fn_key: name.to_string(),
            root: name.to_string(),
            scope: format!("h:{hname}:"),
            vars: det_map(),
            abs: AbsEnv::default(),
            ev: Evidence::new(),
            cells: det_map(),
            yc: String::new(),
            reg: Region {
                key: format!("{name}|fn"),
                has_handle: false,
                handler: None,
                pf: None,
                cell: String::new(),
                outer_cells: Vec::new(),
            },
            clause: None,
            salt: String::new(),
        };
        let mut params = Vec::new();
        let mut complex_pats = Vec::new();
        for (i, p_opt) in c.patterns.iter().enumerate() {
            let pname = format!("a%{i}");
            params.push(pname.clone());
            if let Some(p) = p_opt {
                match p.kind {
                    PatternKind::Var => {
                        e.vars.insert(p.name.clone(), var_term(&pname));
                    }
                    PatternKind::Wildcard => {}
                    _ => complex_pats.push((pname, p.clone())),
                }
            }
        }
        let cell = if h.decl.params.is_empty() {
            String::new()
        } else {
            params.push("cell%".to_string());
            "cell%".to_string()
        };
        for p in &params {
            fl.locals.insert(p.clone());
        }
        let loads = self.param_loads(&mut e, &mut fl, &h, &c);
        e.clause = Some(ClauseEnv {
            general: false,
            handler: hname.to_string(),
            pf: None,
            cell: cell.clone(),
            snaps: loads.clone(),
            k: String::new(),
            rest: None,
            x: String::new(),
        });
        let raw_body = wrap_complex_clause_patterns(
            c.body.as_deref().cloned().unwrap_or_else(unit_node),
            complex_pats,
        );
        let body = self.tr(&raw_body, &e, &mut fl, None);
        let body = load_params(body, &cell, &loads, &fl.locals);
        self.emit_fn(name.to_string(), params, body, !h.decl.params.is_empty());
    }

    fn inline_clause(
        &mut self,
        h: &HandlerInfo,
        op: &str,
        args: Vec<Term>,
        e: &TEnv,
        fl: &mut FamilyLocals,
        k: Cont,
    ) -> Term {
        let c = h.clauses[op].clone();
        self.site_counter += 1;
        let site = format!("@{}", self.site_counter);
        let mut ie = TEnv {
            fn_key: e.fn_key.clone(),
            root: e.root.clone(),
            scope: format!("h:{}:", h.decl.name),
            vars: det_map(),
            abs: AbsEnv::default(),
            ev: Evidence::new(),
            cells: det_map(),
            yc: String::new(),
            reg: Region {
                key: format!("{}|inline{site}", e.fn_key),
                has_handle: false,
                handler: None,
                pf: None,
                cell: String::new(),
                outer_cells: Vec::new(),
            },
            clause: None,
            salt: format!("{}{site}", e.salt),
        };
        let mut binds: Vec<(String, Term)> = Vec::new();
        let mut complex_pats: Vec<(String, Pattern)> = Vec::new();
        for (i, p_opt) in c.patterns.iter().enumerate() {
            let mut a = args[i].clone();
            if !is_atom(&a) {
                let aname = self.fresh_local(fl, "a", Mult::Unrestricted);
                binds.push((aname.clone(), a));
                a = var_term(aname);
            }
            if let Some(p) = p_opt {
                match p.kind {
                    PatternKind::Var => {
                        ie.vars.insert(p.name.clone(), a);
                    }
                    PatternKind::Wildcard => {}
                    _ => {
                        let aname = if a.kind == TermKind::Var {
                            a.name.clone()
                        } else {
                            let n = self.fresh_local(fl, "a", Mult::Unrestricted);
                            binds.push((n.clone(), a));
                            n
                        };
                        complex_pats.push((aname, p.clone()));
                    }
                }
            }
        }
        let cell = e.cells.get(&h.decl.name).cloned().unwrap_or_default();
        let loads = self.param_loads(&mut ie, fl, h, &c);
        ie.clause = Some(ClauseEnv {
            general: false,
            handler: h.decl.name.clone(),
            pf: None,
            cell: cell.clone(),
            snaps: loads.clone(),
            k: String::new(),
            rest: None,
            x: String::new(),
        });
        let raw_body = wrap_complex_clause_patterns(
            c.body.as_deref().cloned().unwrap_or_else(unit_node),
            complex_pats,
        );
        let body = self.tr(&raw_body, &ie, fl, None);
        let mut body = load_params(body, &cell, &loads, &fl.locals);
        for (bn, bv) in binds.into_iter().rev() {
            body = mk_let(bn, bv, body);
        }
        self.bind_atom(body, fl, k)
    }

    fn inline_general(
        &mut self,
        h: &HandlerInfo,
        op: &OpInfo,
        args: &[Term],
        e: &TEnv,
        fl: &mut FamilyLocals,
    ) -> Option<Term> {
        let pf = e.reg.pf.as_ref()?;
        let c = h.clauses[&op.name].clone();
        if !self.clause_ops(&h.decl.name, &op.name).is_empty()
            || pf.monadic
            || c.body.as_deref().is_none_or(|b| term_size(b) > INLINE_CLAUSE_SIZE)
        {
            return None;
        }
        let x = self.fresh_local(fl, "x", Mult::Unrestricted);
        let rest = var_term(&x);
        let resumes = c.body.as_deref().map_or(0, max_resumes).max(1);
        if term_size(&rest) * resumes > INLINE_REST_SIZE {
            return None;
        }
        self.site_counter += 1;
        let site = format!("@{}", self.site_counter);
        let mut ie = TEnv {
            fn_key: e.fn_key.clone(),
            root: e.root.clone(),
            scope: format!("h:{}:", h.decl.name),
            vars: det_map(),
            abs: AbsEnv::default(),
            ev: Evidence::new(),
            cells: det_map(),
            yc: String::new(),
            reg: Region {
                key: format!("{}|inline{site}", e.fn_key),
                has_handle: false,
                handler: None,
                pf: None,
                cell: String::new(),
                outer_cells: Vec::new(),
            },
            clause: None,
            salt: format!("{}{site}", e.salt),
        };
        let mut binds: Vec<(String, Term)> = Vec::new();
        let mut complex_pats: Vec<(String, Pattern)> = Vec::new();
        for (i, p_opt) in c.patterns.iter().enumerate() {
            let mut a = args[i].clone();
            if !is_atom(&a) {
                let aname = self.fresh_local(fl, "a", Mult::Unrestricted);
                binds.push((aname.clone(), a));
                a = var_term(aname);
            }
            if let Some(p) = p_opt {
                match p.kind {
                    PatternKind::Var => {
                        ie.vars.insert(p.name.clone(), a);
                    }
                    PatternKind::Wildcard => {}
                    _ => {
                        let aname = if a.kind == TermKind::Var {
                            a.name.clone()
                        } else {
                            let n = self.fresh_local(fl, "a", Mult::Unrestricted);
                            binds.push((n.clone(), a));
                            n
                        };
                        complex_pats.push((aname, p.clone()));
                    }
                }
            }
        }
        let loads = self.param_loads(&mut ie, fl, h, &c);
        ie.clause = Some(ClauseEnv {
            general: false,
            handler: h.decl.name.clone(),
            pf: None,
            cell: e.reg.cell.clone(),
            snaps: loads.clone(),
            k: String::new(),
            rest: Some(rest),
            x,
        });
        let raw_body = wrap_complex_clause_patterns(
            c.body.as_deref().cloned().unwrap_or_else(unit_node),
            complex_pats,
        );
        let body = self.tr(&raw_body, &ie, fl, None);
        let mut body = load_params(body, &e.reg.cell, &loads, &fl.locals);
        for (bn, bv) in binds.into_iter().rev() {
            body = mk_let(bn, bv, body);
        }
        Some(body)
    }

    fn param_loads(
        &mut self,
        e: &mut TEnv,
        fl: &mut FamilyLocals,
        h: &HandlerInfo,
        c: &Clause,
    ) -> Vec<String> {
        let mut bound_by_clause = det_set();
        for p in c.patterns.iter().flatten() {
            pattern_names(p, &mut bound_by_clause);
        }
        let mut loads = Vec::with_capacity(h.decl.params.len());
        for p in &h.decl.params {
            let lname = self.fresh_local(fl, &p.name, Mult::Unrestricted);
            if !bound_by_clause.contains(&p.name) {
                e.vars.insert(
                    p.name.clone(),
                    Term {
                        kind: TermKind::Var,
                        name: lname.clone(),
                        ty: p.ty.clone(),
                        ..Term::default()
                    },
                );
            }
            loads.push(lname);
        }
        loads
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn wrap_complex_clause_patterns(mut body: Term, complex_pats: Vec<(String, Pattern)>) -> Term {
    for (param_name, pat) in complex_pats.into_iter().rev() {
        let ty = body.ty.clone();
        body = Term {
            kind: TermKind::Match,
            args: vec![var_term(param_name)],
            cases: vec![Case {
                pattern: Some(pat),
                body: Some(Box::new(body)),
                span: Span::ZERO,
            }],
            ty,
            ..Term::default()
        };
    }
    body
}

fn load_params(
    mut body: Term,
    cell: &str,
    loads: &[String],
    locals: &DetHashSet<String>,
) -> Term {
    if loads.is_empty() || cell.is_empty() {
        return body;
    }
    let mut used = BTreeSet::new();
    free_locals(&body, locals, &mut det_map(), &mut used);
    for (i, lname) in loads.iter().enumerate().rev() {
        if used.contains(lname) {
            body = mk_let(lname.clone(), cell_get(cell, i as i64), body);
        }
    }
    body
}

fn flow_add(
    sets: &mut DetHashMap<String, ClosureSet>,
    node: &str,
    s: &ClosureSet,
) -> bool {
    if s.is_empty() {
        return false;
    }
    let dst = sets.entry(node.to_string()).or_default();
    let mut changed = false;
    for k in s {
        if dst.insert(k.clone()) {
            changed = true;
        }
    }
    changed
}

fn flow_bind_pattern(
    p: &Pattern,
    s: &ClosureSet,
    scope: &str,
    sets: &mut DetHashMap<String, ClosureSet>,
    changed: &mut bool,
) {
    match p.kind {
        PatternKind::Var => {
            *changed |= flow_add(sets, &format!("{scope}{}", p.name), s);
        }
        PatternKind::Ctor => {
            for (i, a) in p.args.iter().enumerate() {
                let cs = sets
                    .get(&format!("c:{}:{i}", p.name))
                    .cloned()
                    .unwrap_or_default();
                flow_bind_pattern(a, &cs, scope, sets, changed);
            }
        }
        _ => {
            let tup = sets.get("tuple").cloned().unwrap_or_default();
            for a in &p.args {
                flow_bind_pattern(a, &tup, scope, sets, changed);
            }
        }
    }
}

fn op_arity(ty: Option<&Term>) -> usize {
    let Some(mut cur) = ty.cloned() else {
        return 0;
    };
    let mut n = 0usize;
    while let Some((b, rest)) = pi_head(&cur) {
        if !b.implicit {
            n += 1;
        }
        cur = rest;
    }
    n
}

fn contains_resume(t: &Term) -> bool {
    let mut found = false;
    visit_terms(t, &mut |sub| {
        if sub.kind == TermKind::Resume {
            found = true;
            return false;
        }
        true
    });
    found
}

fn tail_resumptive(t: &Term) -> bool {
    match t.kind {
        TermKind::Resume => !t.args.is_empty() && t.args.iter().all(|a| !contains_resume(a)),
        TermKind::If if t.args.len() == 3 => {
            !contains_resume(&t.args[0])
                && tail_resumptive(&t.args[1])
                && tail_resumptive(&t.args[2])
        }
        TermKind::Let if t.args.len() == 2 => {
            !contains_resume(&t.args[0]) && tail_resumptive(&t.args[1])
        }
        TermKind::Match if !t.args.is_empty() && !t.cases.is_empty() => {
            !contains_resume(&t.args[0])
                && t.cases
                    .iter()
                    .all(|c| c.body.as_deref().is_some_and(tail_resumptive))
        }
        _ => false,
    }
}

fn term_size(t: &Term) -> usize {
    let mut n = 0usize;
    visit_terms(t, &mut |_| {
        n += 1;
        true
    });
    n
}

fn free_locals(
    t: &Term,
    locals: &DetHashSet<String>,
    bound: &mut DetHashMap<String, usize>,
    out: &mut BTreeSet<String>,
) {
    if t.is_type() {
        return;
    }
    match t.kind {
        TermKind::Var => {
            if locals.contains(&t.name) && bound.get(&t.name).copied().unwrap_or(0) == 0 {
                out.insert(t.name.clone());
            }
            return;
        }
        TermKind::Let | TermKind::NewRegion | TermKind::Borrow => {
            let mut slice = t.args.as_slice();
            if t.kind == TermKind::Let && !slice.is_empty() {
                free_locals(&slice[0], locals, bound, out);
                slice = &slice[1..];
            }
            for b in &t.binds {
                *bound.entry(b.name.clone()).or_insert(0) += 1;
            }
            for a in slice {
                free_locals(a, locals, bound, out);
            }
            for b in &t.binds {
                if let Some(c) = bound.get_mut(&b.name) {
                    *c = c.saturating_sub(1);
                }
            }
            return;
        }
        TermKind::Match if !t.args.is_empty() => {
            free_locals(&t.args[0], locals, bound, out);
            for c in &t.cases {
                let mut names = det_set();
                if let Some(ref pat) = c.pattern {
                    pattern_names(pat, &mut names);
                }
                for n in &names {
                    *bound.entry(n.clone()).or_insert(0) += 1;
                }
                if let Some(b) = c.body.as_deref() {
                    free_locals(b, locals, bound, out);
                }
                for n in &names {
                    if let Some(cnt) = bound.get_mut(n) {
                        *cnt = cnt.saturating_sub(1);
                    }
                }
            }
            return;
        }
        _ => {}
    }
    for a in &t.args {
        free_locals(a, locals, bound, out);
    }
    for c in &t.cases {
        if let Some(b) = c.body.as_deref() {
            free_locals(b, locals, bound, out);
        }
    }
}

fn unit_node() -> Term {
    Term {
        kind: TermKind::Unit,
        ..Term::default()
    }
}

fn is_atom(t: &Term) -> bool {
    matches!(t.kind, TermKind::Var | TermKind::Lit | TermKind::Unit)
}

fn mk_app(fn_name: &str, mut args: Vec<Term>) -> Term {
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push(var_term(fn_name));
    full.append(&mut args);
    Term {
        kind: TermKind::App,
        args: full,
        ..Term::default()
    }
}

fn mk_let(name: String, value: Term, body: Term) -> Term {
    let ty = body.ty.clone();
    Term {
        kind: TermKind::Let,
        binds: vec![Binding {
            name,
            mult: Mult::Unrestricted,
            ..Binding::default()
        }],
        args: vec![value, body],
        ty,
        ..Term::default()
    }
}

fn mk_if(c: Term, a: Term, b: Term) -> Term {
    let ty = a.ty.clone();
    Term {
        kind: TermKind::If,
        args: vec![c, a, b],
        ty,
        ..Term::default()
    }
}

fn cell_get(cell: &str, i: i64) -> Term {
    mk_app(ARRAY_GET_UNCHECKED, vec![var_term(cell), int_lit(i)])
}

fn cell_set(cell: &str, i: i64, v: Term, body: Term) -> Term {
    mk_let(
        "_".to_string(),
        mk_app(
            ARRAY_SET_IN_PLACE_UNCHECKED,
            vec![var_term(cell), int_lit(i), v],
        ),
        body,
    )
}

fn tag_is_zero(yc: &str) -> Term {
    Term {
        kind: TermKind::Prim,
        name: "≡".to_string(),
        args: vec![cell_get(yc, YC_TAG), int_lit(0)],
        ty: Some(Box::new(bool_type())),
        ..Term::default()
    }
}
