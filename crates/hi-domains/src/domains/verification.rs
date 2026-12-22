//! Verification & Formal Methods domain family:
//! - `ltl`: runtime verification (LTL3 monitor synthesis, monitorability, shields),
//!   matrix shape/rank inference & logical region splitting/locality, and
//!   resilience (supervision trees, DSU quiescence, approximate error composition,
//!   QoS monitor generation).
//! - `norms`: institutional deontic norms (consistency, role-mission, liveness,
//!   conflict resolution, sanction lowering) and device/fog/cloud edge placement
//!   (topology typecheck, QoS/energy/failover planning, shadow replica consistency).
//! - `proof`: kernel-replayed proof engineering (proof state serialization,
//!   MCTS proof search, tactic policy verification, double replay, failed attempt
//!   reuse, declaration atoms, atom indexing, axiom/vacuity taint tracking,
//!   external kernel check, certificate binding, compression, provenance reuse).
//! - `repo`: proof-aware repository graph, spec indexing, TF-IDF lemma retrieval,
//!   and kernel-driven LSP verification repair loop.
//! - `sl`: formal foundations — separation logic (Smallfoot fragment), persistent
//!   memory crash consistency, x86-64 typed assembly (STAL) & ELF PCC notes,
//!   structural row subtyping, finite-model lens laws & reversibility, Omega-test
//!   quotient respect, univariate binomial AARA, NbE normalization, interval
//!   abstract interpretation, Omega-pruned symbolic execution, and K-style rewrite
//!   semantics with differential MIR oracle validation.
//! - `temporal`: bitemporal data histories (append-only lifespan keys, valid-time
//!   non-overlap, snapshot query erasure, and truth/belief query typing).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use hi_base::{DetHashMap, DetHashSet, IrKind, Module, Mult, Span, det_map, det_set};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{
    Binding, Case, Certificate, CompOp, CoreDiagnostic, Decl, Formula, LogicOp, ModuleData,
    Obligation, Pattern, PatternKind, Proof, ProofKind, Term, TermKind, PRIM_ADD_WRAP,
    PRIM_MUL_WRAP, PRIM_SUB_WRAP,
};
use hi_presburger::{Constraint, Problem};
use serde::Serialize;

use crate::dfg::{Dfg, DfgKind};
use crate::domain::{
    DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
    cbor_map, json_to_cbor, require_single,
};
use crate::rewrite::{call_fn, rewrite_module};
use crate::splice;
use crate::view::{
    DomainView, Event, Trace, Value, ValueKind, ValueReader, base_name, diagnostic, int_list,
    type_head, walk_term,
};

/// Returns the 6 Verification & Formal Methods domain tables.
pub fn tables() -> &'static [&'static DomainTable] {
    static TABLES: &[&DomainTable] = &[
        &ltl_domain::TABLE,
        &norms_domain::TABLE,
        &proof_domain::TABLE,
        &repo_domain::TABLE,
        &sl_domain::TABLE,
        &temporal_domain::TABLE,
    ];
    TABLES
}

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

/// Parses all occurrences of `@[name]` or `@[name(arg1, arg2)]` on `d`.
fn attr_each(d: &Decl, name: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw in &d.attributes {
        let s = raw.trim();
        if s == name {
            out.push(Vec::new());
        } else if let Some(rest) = s.strip_prefix(name)
            && let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
        {
            let args: Vec<String> = inner
                .split(',')
                .map(|a| a.trim().trim_matches('"').to_string())
                .filter(|a| !a.is_empty())
                .collect();
            out.push(args);
        }
    }
    out
}

/// Returns the first argument of `@[name(arg)]` on `d`, if present.
fn attr_arg(d: &Decl, name: &str) -> Option<String> {
    d.attr_args(name)?.into_iter().next()
}

/// Strips both `::` module prefixes and `.` structure prefixes.
fn short_name(n: &str) -> &str {
    let n = base_name(n);
    match n.rfind('.') {
        Some(i) => &n[i + 1..],
        None => n,
    }
}

/// Reports whether `name` is a valid HILANG identifier for generated functions.
fn is_ident(name: &str) -> bool {
    let Some(first) = name.bytes().next() else {
        return false;
    };
    if first.is_ascii_digit() {
        return false;
    }
    name.bytes()
        .all(|b| b == b'_' || b.is_ascii_alphabetic() || b.is_ascii_digit())
}

/// Flattens a possibly curried application term into `(head_var_name, all_args)`.
fn applied_flat(mut t: &Term) -> Option<(&str, Vec<&Term>)> {
    let mut chunks: Vec<&[Term]> = Vec::new();
    while t.kind == TermKind::App && !t.args.is_empty() {
        chunks.push(&t.args[1..]);
        t = &t.args[0];
    }
    if t.kind != TermKind::Var || chunks.is_empty() {
        return None;
    }
    let mut args = Vec::new();
    for chunk in chunks.into_iter().rev() {
        args.extend(chunk.iter());
    }
    Some((&t.name, args))
}

/// Formats a string slice in Go `%v` style: `[a b c]`.
fn fmt_go_strs(xs: &[String]) -> String {
    format!("[{}]", xs.join(" "))
}

/// Formats an `i64` slice in Go `%v` style: `[0 1 5]`.
fn fmt_go_ints(xs: &[i64]) -> String {
    let parts: Vec<String> = xs.iter().map(ToString::to_string).collect();
    format!("[{}]", parts.join(" "))
}

/// Formats a JSON-serializable map/value into canonical CBOR.
fn serde_to_cbor<T: Serialize>(v: &T) -> CborValue {
    match serde_json::to_value(v) {
        Ok(jv) => json_to_cbor(&jv),
        Err(_) => CborValue::Null,
    }
}

fn cbor_i64(n: i64) -> CborValue {
    if n >= 0 {
        CborValue::Uint(n as u64)
    } else {
        CborValue::NegInt(n)
    }
}

fn cbor_str_vec(xs: &[String]) -> CborValue {
    CborValue::Array(xs.iter().cloned().map(CborValue::Text).collect())
}

fn cbor_str_map(m: &BTreeMap<String, CborValue>) -> CborValue {
    CborValue::Map(
        m.iter()
            .map(|(k, v)| (CborValue::Text(k.clone()), v.clone()))
            .collect(),
    )
}

fn hash_cbor_map(v: &CborValue) -> Hash {
    Hash::bytes(&crate::domain::encode_cbor(v))
}

fn quote_hi_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

// ===========================================================================
// 1. LTL, Shape & Resilience Domain (`internal/domains/ltl`)
// ===========================================================================

mod ltl_domain {
    use super::*;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::ltl",
        subject: "std::temporal property, matrix code, std::shape region or std::resilience operation for this pass",
        effects: Some(&["Temporal", "Regions", "Resilience"]),
        passes: &[
            DomainPassSpec {
                name: "locality-infer",
                class: DomainClass::Report,
                run: run_locality_infer,
            },
            DomainPassSpec {
                name: "logical-region-split",
                class: DomainClass::Check,
                run: run_logical_region_split,
            },
            DomainPassSpec {
                name: "size-type-infer",
                class: DomainClass::Check,
                run: run_size_type_infer,
            },
            DomainPassSpec {
                name: "rank-infer",
                class: DomainClass::Transform,
                run: run_rank_infer,
            },
            DomainPassSpec {
                name: "monitorability-check",
                class: DomainClass::Check,
                run: run_monitorability_check,
            },
            DomainPassSpec {
                name: "ltl-monitor-gen",
                class: DomainClass::Transform,
                run: run_ltl_monitor_gen,
            },
            DomainPassSpec {
                name: "supervisor-lower",
                class: DomainClass::Transform,
                run: run_supervisor_lower,
            },
            DomainPassSpec {
                name: "dsu-check",
                class: DomainClass::Check,
                run: run_dsu_check,
            },
            DomainPassSpec {
                name: "approx-error-verify",
                class: DomainClass::Check,
                run: run_approx_error_verify,
            },
            DomainPassSpec {
                name: "qos-monitor-gen",
                class: DomainClass::Transform,
                run: run_qos_monitor_gen,
            },
            DomainPassSpec {
                name: "shield-gen",
                class: DomainClass::Transform,
                run: run_shield_gen,
            },
            DomainPassSpec {
                name: "shield-verify",
                class: DomainClass::Check,
                run: run_shield_verify,
            },
        ],
        emitters: &[],
    };

    // --- LTL3 Monitor & Shield Engine ---

    const LTL_CODE: &str = "domain-ltl";
    const VIOLATED_STATE: i64 = -1;
    const SATISFIED_STATE: i64 = -2;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum LtlF {
        True,
        False,
        Atom(String),
        Not(Box<LtlF>),
        And(Box<LtlF>, Box<LtlF>),
        Or(Box<LtlF>, Box<LtlF>),
        Next(Box<LtlF>),
        Always(Box<LtlF>),
        Eventually(Box<LtlF>),
        Until(Box<LtlF>, Box<LtlF>),
    }

    impl fmt::Display for LtlF {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Atom(a) => f.write_str(a),
                Self::True => f.write_str("true"),
                Self::False => f.write_str("false"),
                Self::Not(x) => write!(f, "(! {x})"),
                Self::Next(x) => write!(f, "(X {x})"),
                Self::Always(x) => write!(f, "(G {x})"),
                Self::Eventually(x) => write!(f, "(F {x})"),
                Self::And(l, r) => write!(f, "(& {l} {r})"),
                Self::Or(l, r) => write!(f, "(| {l} {r})"),
                Self::Until(l, r) => write!(f, "(U {l} {r})"),
            }
        }
    }

    impl LtlF {
        fn not(a: Self) -> Self {
            match a {
                Self::True => Self::False,
                Self::False => Self::True,
                Self::Not(inner) => *inner,
                other => Self::Not(Box::new(other)),
            }
        }

        fn and(a: Self, b: Self) -> Self {
            if matches!(a, Self::False) || matches!(b, Self::False) {
                return Self::False;
            }
            if matches!(a, Self::True) {
                return b;
            }
            if matches!(b, Self::True) {
                return a;
            }
            if a.to_string() == b.to_string() {
                return a;
            }
            let mut parts = Vec::new();
            Self::flatten_and(&a, &mut parts);
            Self::flatten_and(&b, &mut parts);
            Self::rebuild(parts, true)
        }

        fn or(a: Self, b: Self) -> Self {
            if matches!(a, Self::True) || matches!(b, Self::True) {
                return Self::True;
            }
            if matches!(a, Self::False) {
                return b;
            }
            if matches!(b, Self::False) {
                return a;
            }
            if a.to_string() == b.to_string() {
                return a;
            }
            let mut parts = Vec::new();
            Self::flatten_or(&a, &mut parts);
            Self::flatten_or(&b, &mut parts);
            Self::rebuild(parts, false)
        }

        fn flatten_and(f: &Self, out: &mut Vec<Self>) {
            match f {
                Self::And(l, r) => {
                    Self::flatten_and(l, out);
                    Self::flatten_and(r, out);
                }
                _ => out.push(f.clone()),
            }
        }

        fn flatten_or(f: &Self, out: &mut Vec<Self>) {
            match f {
                Self::Or(l, r) => {
                    Self::flatten_or(l, out);
                    Self::flatten_or(r, out);
                }
                _ => out.push(f.clone()),
            }
        }

        fn rebuild(parts: Vec<Self>, is_and: bool) -> Self {
            let mut seen: BTreeMap<String, Self> = BTreeMap::new();
            for p in parts {
                seen.insert(p.to_string(), p);
            }
            let mut iter = seen.into_values();
            let mut acc = iter.next().expect("non-empty parts");
            for item in iter {
                acc = if is_and {
                    Self::And(Box::new(acc), Box::new(item))
                } else {
                    Self::Or(Box::new(acc), Box::new(item))
                };
            }
            acc
        }

        fn progress(&self, e: &str) -> Self {
            match self {
                Self::True => Self::True,
                Self::False => Self::False,
                Self::Atom(a) => {
                    if a == e {
                        Self::True
                    } else {
                        Self::False
                    }
                }
                Self::Not(x) => Self::not(x.progress(e)),
                Self::And(l, r) => Self::and(l.progress(e), r.progress(e)),
                Self::Or(l, r) => Self::or(l.progress(e), r.progress(e)),
                Self::Next(x) => (**x).clone(),
                Self::Always(x) => Self::and(x.progress(e), self.clone()),
                Self::Eventually(x) => Self::or(x.progress(e), self.clone()),
                Self::Until(l, r) => Self::or(r.progress(e), Self::and(l.progress(e), self.clone())),
            }
        }
    }

    struct LtlSpec<'a> {
        decl: String,
        span: Span,
        formulas: BTreeMap<String, LtlF>,
        spans: BTreeMap<String, Span>,
        alphabet: Vec<String>,
        events_decl: Option<&'a Decl>,
        traces: Vec<Vec<String>>,
    }

    impl<'a> LtlSpec<'a> {
        fn read_event(&mut self, view: &'a DomainView, e: &Value) -> Result<String, CoreDiagnostic> {
            let ctor_opt = view.ctor(&e.name);
            if e.kind != ValueKind::Ctor || ctor_opt.is_none() || !e.fields.is_empty() {
                return Err(diagnostic(
                    LTL_CODE,
                    e.span,
                    format!(
                        "{}: an event is a constructor without arguments, not {e}",
                        self.decl
                    ),
                ));
            }
            let (data, _, _) = ctor_opt.unwrap();
            match self.events_decl {
                None => {
                    if !data.params.is_empty() {
                        return Err(diagnostic(
                            LTL_CODE,
                            e.span,
                            format!("{}: event type {} has parameters", self.decl, data.name),
                        ));
                    }
                    for k in &data.ctors {
                        if k.ty.as_deref().is_some_and(|t| t.kind == TermKind::Pi) {
                            return Err(diagnostic(
                                LTL_CODE,
                                e.span,
                                format!(
                                    "{}: event type {} has a constructor {} with arguments",
                                    self.decl, data.name, k.name
                                ),
                            ));
                        }
                        self.alphabet.push(k.name.clone());
                    }
                    self.events_decl = Some(data);
                }
                Some(prev) if prev.name != data.name => {
                    return Err(diagnostic(
                        LTL_CODE,
                        e.span,
                        format!(
                            "{}: event {} is a {}; the alphabet is {}",
                            self.decl, e.name, data.name, prev.name
                        ),
                    ));
                }
                _ => {}
            }
            Ok(e.name.clone())
        }

        fn read_formula(&mut self, view: &'a DomainView, x: &Value) -> Result<LtlF, CoreDiagnostic> {
            if x.kind != ValueKind::Ctor {
                return Err(diagnostic(
                    LTL_CODE,
                    x.span,
                    format!(
                        "{}: a formula is a constructor tree, not {}",
                        self.decl, x.kind
                    ),
                ));
            }
            let name = base_name(&x.name);
            match name {
                "Atom" => {
                    if x.fields.len() != 1 {
                        return Err(diagnostic(
                            LTL_CODE,
                            x.span,
                            format!("{}: Atom takes one event", self.decl),
                        ));
                    }
                    let ev = self.read_event(view, &x.fields[0])?;
                    Ok(LtlF::Atom(ev))
                }
                "Top" => {
                    if !x.fields.is_empty() {
                        return Err(diagnostic(
                            LTL_CODE,
                            x.span,
                            format!("{}: Top takes 0 formulas", self.decl),
                        ));
                    }
                    Ok(LtlF::True)
                }
                "Bottom" => {
                    if !x.fields.is_empty() {
                        return Err(diagnostic(
                            LTL_CODE,
                            x.span,
                            format!("{}: Bottom takes 0 formulas", self.decl),
                        ));
                    }
                    Ok(LtlF::False)
                }
                "Not" | "Next" | "Always" | "Eventually" => {
                    if x.fields.len() != 1 {
                        return Err(diagnostic(
                            LTL_CODE,
                            x.span,
                            format!("{}: {name} takes 1 formulas", self.decl),
                        ));
                    }
                    let sub = Box::new(self.read_formula(view, &x.fields[0])?);
                    Ok(match name {
                        "Not" => LtlF::Not(sub),
                        "Next" => LtlF::Next(sub),
                        "Always" => LtlF::Always(sub),
                        _ => LtlF::Eventually(sub),
                    })
                }
                "And" | "Or" | "Until" => {
                    if x.fields.len() != 2 {
                        return Err(diagnostic(
                            LTL_CODE,
                            x.span,
                            format!("{}: {name} takes 2 formulas", self.decl),
                        ));
                    }
                    let l = Box::new(self.read_formula(view, &x.fields[0])?);
                    let r = Box::new(self.read_formula(view, &x.fields[1])?);
                    Ok(match name {
                        "And" => LtlF::And(l, r),
                        "Or" => LtlF::Or(l, r),
                        _ => LtlF::Until(l, r),
                    })
                }
                _ => Err(diagnostic(
                    LTL_CODE,
                    x.span,
                    format!("{}: {name} is not an LTL operator", self.decl),
                )),
            }
        }

        fn read_run(&mut self, view: &'a DomainView, x: &Value) -> Result<Vec<String>, CoreDiagnostic> {
            let reader = ValueReader::new(view, LTL_CODE);
            let events = reader.list(x, x.span, &format!("{}: an observed run", self.decl))?;
            let mut out = Vec::with_capacity(events.len());
            for e in events {
                out.push(self.read_event(view, e)?);
            }
            Ok(out)
        }
    }

    fn extract_ltl(view: &DomainView) -> Result<Vec<LtlSpec<'_>>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in &view.traces {
            let mut spec = LtlSpec {
                decl: t.decl.clone(),
                span: t.span,
                formulas: BTreeMap::new(),
                spans: BTreeMap::new(),
                alphabet: Vec::new(),
                events_decl: None,
                traces: Vec::new(),
            };
            let mut active = false;
            for ev in &t.events {
                match ev.op.as_str() {
                    "property" => {
                        if ev.values.len() != 2 || ev.values[0].kind != ValueKind::Str {
                            return Err(diagnostic(
                                LTL_CODE,
                                ev.span,
                                format!("{}: property takes a String name and a formula", t.decl),
                            ));
                        }
                        let name = &ev.values[0];
                        let formula = &ev.values[1];
                        if spec.formulas.contains_key(&name.str_val) {
                            return Err(diagnostic(
                                LTL_CODE,
                                name.span,
                                format!(
                                    "{}: property {} is declared twice",
                                    t.decl, name.str_val
                                ),
                            ));
                        }
                        let f = spec.read_formula(view, formula)?;
                        spec.formulas.insert(name.str_val.clone(), f);
                        spec.spans
                            .insert(name.str_val.clone(), formula.span_or(ev.span));
                        active = true;
                    }
                    "observed" => {
                        if ev.values.len() != 1 {
                            return Err(diagnostic(
                                LTL_CODE,
                                ev.span,
                                format!("{}: observed takes one run", t.decl),
                            ));
                        }
                        let run = spec.read_run(view, &ev.values[0])?;
                        spec.traces.push(run);
                        active = true;
                    }
                    _ => {}
                }
            }
            if active {
                out.push(spec);
            }
        }
        Ok(out)
    }

    struct LtlMonitor {
        states: Vec<String>,
        verdict: BTreeMap<String, &'static str>,
        delta: BTreeMap<String, BTreeMap<String, String>>,
        initial: String,
    }

    impl LtlMonitor {
        fn synthesize(f: &LtlF, alphabet: &[String]) -> Result<Self, String> {
            let init_key = f.to_string();
            let mut states = Vec::new();
            let mut verdict = BTreeMap::new();
            let mut delta: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
            let mut forms: DetHashMap<String, LtlF> = det_map();
            forms.insert(init_key.clone(), f.clone());
            let mut work = std::collections::VecDeque::new();
            work.push_back(init_key.clone());

            while let Some(k) = work.pop_front() {
                if delta.contains_key(&k) {
                    continue;
                }
                let cur = forms[&k].clone();
                states.push(k.clone());
                let v = match cur {
                    LtlF::True => "true",
                    LtlF::False => "false",
                    _ => "?",
                };
                verdict.insert(k.clone(), v);
                let mut trans = BTreeMap::new();
                for e in alphabet {
                    let next_f = cur.progress(e);
                    let nk = next_f.to_string();
                    trans.insert(e.clone(), nk.clone());
                    if !forms.contains_key(&nk) {
                        forms.insert(nk.clone(), next_f);
                        work.push_back(nk);
                    }
                }
                delta.insert(k, trans);
                if forms.len() > 4096 {
                    return Err("ltl: monitor exceeds 4096 states".to_string());
                }
            }
            states.sort();
            Ok(Self {
                states,
                verdict,
                delta,
                initial: init_key,
            })
        }

        fn monitorable(&self) -> (Vec<String>, bool) {
            let mut good: DetHashSet<&str> = det_set();
            for (s, &v) in &self.verdict {
                if v != "?" {
                    good.insert(s.as_str());
                }
            }
            let mut changed = true;
            while changed {
                changed = false;
                for (s, out) in &self.delta {
                    if good.contains(s.as_str()) {
                        continue;
                    }
                    if out.values().any(|t| good.contains(t.as_str())) {
                        good.insert(s.as_str());
                        changed = true;
                    }
                }
            }
            let stuck: Vec<String> = self
                .states
                .iter()
                .filter(|s| !good.contains(s.as_str()))
                .cloned()
                .collect();
            let ok = stuck.is_empty();
            (stuck, ok)
        }

        fn run(&self, trace: &[String]) -> Result<&'static str, String> {
            let mut s = self.initial.as_str();
            for e in trace {
                let Some(next) = self.delta.get(s).and_then(|m| m.get(e)) else {
                    return Err(format!("ltl: event {e:?} outside the alphabet"));
                };
                s = next.as_str();
            }
            Ok(self.verdict.get(s).copied().unwrap_or("?"))
        }

        fn shield(&self) -> BTreeMap<String, Vec<String>> {
            let mut out = BTreeMap::new();
            for s in &self.states {
                let mut blocked = Vec::new();
                if let Some(trans) = self.delta.get(s) {
                    for (e, n) in trans {
                        if self.verdict.get(n).copied() == Some("false") {
                            blocked.push(e.clone());
                        }
                    }
                }
                blocked.sort();
                if !blocked.is_empty() {
                    out.insert(s.clone(), blocked);
                }
            }
            out
        }

        fn verify_shield(&self, alphabet: &[String], k: usize) -> Result<usize, String> {
            let sh = self.shield();
            let is_blocked = |s: &str, e: &str| -> bool {
                sh.get(s)
                    .is_some_and(|list| list.iter().any(|b| b == e))
            };
            for s in &self.states {
                if self.verdict.get(s).copied() == Some("false") {
                    continue;
                }
                let allowed = alphabet.iter().filter(|e| !is_blocked(s, e)).count();
                if allowed == 0 {
                    return Err(format!("ltl: shield deadlocks in state {s}"));
                }
            }
            let mut runs = 0usize;
            fn rec(
                m: &LtlMonitor,
                alphabet: &[String],
                sh: &BTreeMap<String, Vec<String>>,
                s: &str,
                depth: usize,
                k: usize,
                runs: &mut usize,
            ) -> Result<(), String> {
                *runs += 1;
                if depth == k {
                    return Ok(());
                }
                let s_false = m.verdict.get(s).copied() == Some("false");
                for e in alphabet {
                    let n = m
                        .delta
                        .get(s)
                        .and_then(|t| t.get(e))
                        .map(String::as_str)
                        .unwrap_or("");
                    let n_false = m.verdict.get(n).copied() == Some("false");
                    let blocked = sh
                        .get(s)
                        .is_some_and(|list| list.iter().any(|b| b == e));
                    let violates = n_false && !s_false;
                    if blocked != violates {
                        return Err(format!("ltl: shield decision for {e} in {s} is wrong"));
                    }
                    if blocked {
                        continue;
                    }
                    if n_false {
                        return Err("ltl: shielded run reaches a violation".to_string());
                    }
                    rec(m, alphabet, sh, n, depth + 1, k, runs)?;
                }
                Ok(())
            }
            rec(self, alphabet, &sh, &self.initial, 0, k, &mut runs)?;
            Ok(runs)
        }

        fn numbering(&self) -> BTreeMap<String, i64> {
            let mut out = BTreeMap::new();
            let mut next = 0i64;
            let mut assign = |s: &str| {
                if out.contains_key(s) {
                    return;
                }
                let num = match self.verdict.get(s).copied() {
                    Some("false") => VIOLATED_STATE,
                    Some("true") => SATISFIED_STATE,
                    _ => {
                        let cur = next;
                        next += 1;
                        cur
                    }
                };
                out.insert(s.to_string(), num);
            };
            assign(&self.initial);
            for s in &self.states {
                assign(s);
            }
            out
        }

        fn code(&self, name: &str, events: &Decl, span: Span) -> Decl {
            let number = self.numbering();
            let mut inconc: Vec<&String> = self
                .states
                .iter()
                .filter(|s| number[*s] >= 0)
                .collect();
            inconc.sort_by_key(|s| number[*s]);
            let decided = inconc.len() < self.states.len();
            let g = LtlCodeGen { span };
            let ev_ty = Term {
                kind: TermKind::Con,
                name: events.name.clone(),
                span,
                ..Term::default()
            };
            let mut cases = Vec::with_capacity(events.ctors.len());
            for c in &events.ctors {
                let mut body = if inconc.is_empty() {
                    g.var("s", g.int_ty())
                } else {
                    let next_nums: Vec<i64> = inconc
                        .iter()
                        .map(|s| number[&self.delta[*s][&c.name]])
                        .collect();
                    let tbl = g.table("s", &next_nums);
                    if decided {
                        let neg = Term {
                            kind: TermKind::Prim,
                            name: "<".to_string(),
                            span,
                            ty: Some(Box::new(g.bool_ty())),
                            args: vec![g.var("s", g.int_ty()), g.int_lit(0)],
                            ..Term::default()
                        };
                        Term {
                            kind: TermKind::If,
                            span,
                            ty: Some(Box::new(g.int_ty())),
                            args: vec![neg, g.var("s", g.int_ty()), tbl],
                            ..Term::default()
                        }
                    } else {
                        tbl
                    }
                };
                body.span = span;
                cases.push(Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: c.name.clone(),
                        span,
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(body)),
                    span,
                });
            }
            Decl {
                kind: "fn".to_string(),
                name: format!("{name}_monitor"),
                modifiers: vec!["total".to_string()],
                params: vec![g.param("s", g.int_ty()), g.param("e", ev_ty.clone())],
                result: Some(Box::new(g.int_ty())),
                body: Some(Box::new(Term {
                    kind: TermKind::Match,
                    span,
                    ty: Some(Box::new(g.int_ty())),
                    args: vec![g.var("e", ev_ty)],
                    cases,
                    ..Term::default()
                })),
                span,
                ..Decl::default()
            }
        }

        fn shield_code(&self, name: &str, events: &Decl, span: Span) -> Decl {
            let number = self.numbering();
            let g = LtlCodeGen { span };
            let ev_ty = Term {
                kind: TermKind::Con,
                name: events.name.clone(),
                span,
                ..Term::default()
            };
            let mut cases = Vec::with_capacity(events.ctors.len());
            for c in &events.ctors {
                let mut blocked: Vec<i64> = self
                    .states
                    .iter()
                    .filter(|st| {
                        self.verdict.get(*st).copied() == Some("?")
                            && self.verdict.get(&self.delta[*st][&c.name]).copied() == Some("false")
                    })
                    .map(|st| number[st])
                    .collect();
                blocked.sort_unstable();
                let mut body = g.bool_lit(true);
                for &b in blocked.iter().rev() {
                    let cond = Term {
                        kind: TermKind::Prim,
                        name: "=".to_string(),
                        span,
                        ty: Some(Box::new(g.bool_ty())),
                        args: vec![g.var("s", g.int_ty()), g.int_lit(b)],
                        ..Term::default()
                    };
                    body = Term {
                        kind: TermKind::If,
                        span,
                        ty: Some(Box::new(g.bool_ty())),
                        args: vec![cond, g.bool_lit(false), body],
                        ..Term::default()
                    };
                }
                cases.push(Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: c.name.clone(),
                        span,
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(body)),
                    span,
                });
            }
            Decl {
                kind: "fn".to_string(),
                name: format!("{name}_shield"),
                modifiers: vec!["total".to_string()],
                params: vec![g.param("s", g.int_ty()), g.param("e", ev_ty.clone())],
                result: Some(Box::new(g.bool_ty())),
                body: Some(Box::new(Term {
                    kind: TermKind::Match,
                    span,
                    ty: Some(Box::new(g.bool_ty())),
                    args: vec![g.var("e", ev_ty)],
                    cases,
                    ..Term::default()
                })),
                span,
                ..Decl::default()
            }
        }
    }

    struct LtlCodeGen {
        span: Span,
    }

    impl LtlCodeGen {
        fn int_ty(&self) -> Term {
            Term {
                kind: TermKind::Con,
                name: "Int".to_string(),
                span: self.span,
                ..Term::default()
            }
        }

        fn bool_ty(&self) -> Term {
            Term {
                kind: TermKind::Con,
                name: "Bool".to_string(),
                span: self.span,
                ..Term::default()
            }
        }

        fn var(&self, name: &str, ty: Term) -> Term {
            Term {
                kind: TermKind::Var,
                name: name.to_string(),
                ty: Some(Box::new(ty)),
                span: self.span,
                ..Term::default()
            }
        }

        fn bool_lit(&self, b: bool) -> Term {
            Term {
                kind: TermKind::Lit,
                name: "bool".to_string(),
                text: b.to_string(),
                ty: Some(Box::new(self.bool_ty())),
                span: self.span,
                ..Term::default()
            }
        }

        fn int_lit(&self, n: i64) -> Term {
            Term {
                kind: TermKind::Lit,
                name: "int".to_string(),
                text: n.to_string(),
                value: n as u64,
                ty: Some(Box::new(self.int_ty())),
                span: self.span,
                ..Term::default()
            }
        }

        fn param(&self, name: &str, ty: Term) -> Binding {
            Binding {
                name: name.to_string(),
                mult: Mult::Unrestricted,
                ty: Some(Box::new(ty)),
                implicit: false,
                instance: false,
                span: self.span,
            }
        }

        fn table(&self, s: &str, out: &[i64]) -> Term {
            let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
            for &x in out {
                *counts.entry(x).or_insert(0) += 1;
            }
            let mut common = out[0];
            for &x in out {
                if counts[&x] > counts[&common] || (counts[&x] == counts[&common] && x < common) {
                    common = x;
                }
            }
            let mut body = self.int_lit(common);
            for (i, &val) in out.iter().enumerate().rev() {
                if val == common {
                    continue;
                }
                let cond = Term {
                    kind: TermKind::Prim,
                    name: "=".to_string(),
                    span: self.span,
                    ty: Some(Box::new(self.bool_ty())),
                    args: vec![self.var(s, self.int_ty()), self.int_lit(i as i64)],
                    ..Term::default()
                };
                body = Term {
                    kind: TermKind::If,
                    span: self.span,
                    ty: Some(Box::new(self.int_ty())),
                    args: vec![cond, self.int_lit(val), body],
                    ..Term::default()
                };
            }
            body
        }
    }

    fn run_monitorability_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let specs = extract_ltl(view)?;
        if specs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(specs.len());
        for s in specs {
            if s.alphabet.is_empty() {
                return Err(diagnostic(
                    LTL_CODE,
                    s.span,
                    format!("{}: the properties name no event", s.decl),
                )
                .into());
            }
            let mut res = BTreeMap::new();
            for (name, f) in &s.formulas {
                let m = LtlMonitor::synthesize(f, &s.alphabet).map_err(|e| {
                    diagnostic(LTL_CODE, s.spans[name], format!("{}: {name}: {e}", s.decl))
                })?;
                let (stuck, ok) = m.monitorable();
                if !ok {
                    return Err(diagnostic(
                        LTL_CODE,
                        s.spans[name],
                        format!(
                            "{}: property {name} is not monitorable: from states {} no finite run reaches a verdict",
                            s.decl,
                            fmt_go_strs(&stuck)
                        ),
                    )
                    .into());
                }
                res.insert(
                    name.clone(),
                    cbor_map([("states", CborValue::Uint(m.states.len() as u64))]),
                );
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(s.decl)),
                ("result", cbor_str_map(&res)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_shield_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let specs = extract_ltl(view)?;
        if specs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(specs.len());
        for s in specs {
            if s.alphabet.is_empty() {
                return Err(diagnostic(
                    LTL_CODE,
                    s.span,
                    format!("{}: the properties name no event", s.decl),
                )
                .into());
            }
            let mut res = BTreeMap::new();
            for (name, f) in &s.formulas {
                let m = LtlMonitor::synthesize(f, &s.alphabet).map_err(|e| {
                    diagnostic(LTL_CODE, s.spans[name], format!("{}: {name}: {e}", s.decl))
                })?;
                let runs = m.verify_shield(&s.alphabet, 6).map_err(|e| {
                    diagnostic(
                        LTL_CODE,
                        s.spans[name],
                        format!("{}: shield of {name}: {e}", s.decl),
                    )
                })?;
                res.insert(
                    name.clone(),
                    cbor_map([("runs", CborValue::Uint(runs as u64))]),
                );
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(s.decl)),
                ("result", cbor_str_map(&res)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_ltl_monitor_gen(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_monitor_gen(view, false)
    }

    fn run_shield_gen(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_monitor_gen(view, true)
    }

    fn run_monitor_gen(
        view: &DomainView,
        shields: bool,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let specs = extract_ltl(view)?;
        if specs.is_empty() {
            return Ok(None);
        }
        let mut out_mod = (*view.data).clone();
        let mut record = Vec::with_capacity(specs.len());
        for s in specs {
            if !s.formulas.is_empty() && (s.alphabet.is_empty() || s.events_decl.is_none()) {
                return Err(diagnostic(
                    LTL_CODE,
                    s.span,
                    format!("{}: the properties name no event", s.decl),
                )
                .into());
            }
            let mut result = BTreeMap::new();
            for (name, f) in &s.formulas {
                let events_decl = s.events_decl.unwrap();
                let fspan = s.spans[name];
                let m = LtlMonitor::synthesize(f, &s.alphabet).map_err(|e| {
                    diagnostic(LTL_CODE, fspan, format!("{}: {name}: {e}", s.decl))
                })?;
                if !is_ident(name) {
                    return Err(diagnostic(
                        LTL_CODE,
                        fspan,
                        format!(
                            "{}: property name {name:?} cannot name its monitor functions",
                            s.decl
                        ),
                    )
                    .into());
                }
                let code = if shields {
                    m.shield_code(name, events_decl, fspan)
                } else {
                    m.code(name, events_decl, fspan)
                };
                if out_mod.decls.iter().any(|d| d.name == code.name) {
                    let kind = if shields { "shield" } else { "monitor" };
                    return Err(diagnostic(
                        LTL_CODE,
                        fspan,
                        format!(
                            "{}: the {kind} of {name} would redefine {}",
                            s.decl, code.name
                        ),
                    )
                    .into());
                }
                let fn_name = code.name.clone();
                out_mod.decls.push(code);
                let number = m.numbering();
                let states_cbor = CborValue::Map(
                    number
                        .iter()
                        .map(|(st, &k)| (CborValue::Text(st.clone()), cbor_i64(k)))
                        .collect(),
                );
                let mut entry = BTreeMap::new();
                entry.insert("function".to_string(), CborValue::Text(fn_name));
                entry.insert("initial".to_string(), cbor_i64(number[&m.initial]));
                entry.insert("states".to_string(), states_cbor);
                if shields {
                    let mut blocked_map = BTreeMap::new();
                    for (st, es) in m.shield() {
                        if m.verdict.get(&st).copied() == Some("?") {
                            blocked_map.insert(st, cbor_str_vec(&es));
                        }
                    }
                    entry.insert("blocked".to_string(), cbor_str_map(&blocked_map));
                } else {
                    let mut verdicts = Vec::with_capacity(s.traces.len());
                    for tr in &s.traces {
                        let v = m.run(tr).map_err(DomainError::Message)?;
                        verdicts.push(CborValue::Text(v.to_string()));
                    }
                    entry.insert("verdicts".to_string(), CborValue::Array(verdicts));
                }
                result.insert(name.clone(), cbor_str_map(&entry));
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(s.decl)),
                ("result", cbor_str_map(&result)),
            ]));
        }
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(record),
            out_mod,
        )))
    }

    // --- Shape & Regions Engine ---

    const SHAPE_CODE: &str = "domain-shape";
    const SUM_COLS: &str = "std::shape::sumCols";
    const SUM_ROWS: &str = "std::shape::sumRows";
    const REDUCE_AXIS: &str = "std::shape::reduceAxis";

    #[derive(Clone)]
    struct Piece {
        lo: i64,
        hi: i64,
    }

    struct Partition {
        name: String,
        size: i64,
        pieces: Vec<Piece>,
        span: Span,
    }

    struct RegionUse {
        task: String,
        space: String,
        piece: i64,
        write: bool,
        span: Span,
    }

    struct Access {
        task: String,
        locale: String,
        datum: String,
        count: i64,
        span: Span,
    }

    struct ShapeProgram {
        decl: String,
        partitions: Vec<Partition>,
        uses: Vec<RegionUse>,
        accesses: Vec<Access>,
    }

    fn extract_shape(view: &DomainView) -> Result<Vec<ShapeProgram>, CoreDiagnostic> {
        let r = ValueReader::new(view, SHAPE_CODE);
        let mut out = Vec::new();
        for t in &view.traces {
            let mut g = ShapeProgram {
                decl: t.decl.clone(),
                partitions: Vec::new(),
                uses: Vec::new(),
                accesses: Vec::new(),
            };
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "partition" => {
                        let name = r.str_field(x, "name", ev.span)?;
                        let size = r.int_field(x, "size", ev.span)?;
                        let pv = r.field(x, "pieces", ev.span)?;
                        let p_vals = r.list(&pv, ev.span, "pieces")?;
                        let mut pieces = Vec::with_capacity(p_vals.len());
                        for pc in p_vals {
                            let lo = r.int_field(pc, "lo", ev.span)?;
                            let hi = r.int_field(pc, "hi", ev.span)?;
                            pieces.push(Piece { lo, hi });
                        }
                        g.partitions.push(Partition {
                            name,
                            size,
                            pieces,
                            span: x.span_or(ev.span),
                        });
                    }
                    "use" => {
                        let task = r.str_field(x, "task", ev.span)?;
                        let space = r.str_field(x, "space", ev.span)?;
                        let piece = r.int_field(x, "piece", ev.span)?;
                        let pr = r.field(x, "privilege", ev.span)?;
                        let write = pr.ctor_base() != "ReadOnly";
                        g.uses.push(RegionUse {
                            task,
                            space,
                            piece,
                            write,
                            span: x.span_or(ev.span),
                        });
                    }
                    "access" => {
                        let task = r.str_field(x, "task", ev.span)?;
                        let locale = r.str_field(x, "locale", ev.span)?;
                        let datum = r.str_field(x, "datum", ev.span)?;
                        let count = r.int_field(x, "count", ev.span)?;
                        g.accesses.push(Access {
                            task,
                            locale,
                            datum,
                            count,
                            span: x.span_or(ev.span),
                        });
                    }
                    _ => {}
                }
            }
            if !g.partitions.is_empty() || !g.uses.is_empty() || !g.accesses.is_empty() {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl ShapeProgram {
        fn split_regions(&self) -> Result<BTreeMap<String, Vec<[String; 2]>>, CoreDiagnostic> {
            let mut by_name: DetHashMap<&str, &Partition> = det_map();
            for p in &self.partitions {
                if by_name.contains_key(p.name.as_str()) {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        p.span,
                        format!("{}: partition {} is declared twice", self.decl, p.name),
                    ));
                }
                by_name.insert(p.name.as_str(), p);
                let mut sorted = p.pieces.clone();
                sorted.sort_by_key(|pc| pc.lo);
                let mut at = 0i64;
                for pc in &sorted {
                    if pc.lo != at || pc.hi <= pc.lo {
                        return Err(diagnostic(
                            SHAPE_CODE,
                            p.span,
                            format!(
                                "{}: partition {} is not a disjoint tiling at {at}",
                                self.decl, p.name
                            ),
                        ));
                    }
                    at = pc.hi;
                }
                if at != p.size {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        p.span,
                        format!(
                            "{}: partition {} covers [0,{at}) of {}",
                            self.decl, p.name, p.size
                        ),
                    ));
                }
            }
            let mut deps: BTreeMap<String, Vec<[String; 2]>> = BTreeMap::new();
            for (i, a) in self.uses.iter().enumerate() {
                let Some(p) = by_name.get(a.space.as_str()) else {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        a.span,
                        format!(
                            "{}: task {} uses undeclared partition {}",
                            self.decl, a.task, a.space
                        ),
                    ));
                };
                if a.piece < 0 || (a.piece as usize) >= p.pieces.len() {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        a.span,
                        format!(
                            "{}: task {} uses piece {} of {}, which has {} pieces",
                            self.decl,
                            a.task,
                            a.piece,
                            a.space,
                            p.pieces.len()
                        ),
                    ));
                }
                for b in &self.uses[i + 1..] {
                    if a.task != b.task
                        && a.space == b.space
                        && a.piece == b.piece
                        && (a.write || b.write)
                    {
                        deps.entry(a.space.clone())
                            .or_default()
                            .push([a.task.clone(), b.task.clone()]);
                    }
                }
            }
            Ok(deps)
        }

        fn locality(&self) -> Result<(BTreeMap<String, String>, i64), CoreDiagnostic> {
            let mut runs: DetHashMap<&str, &str> = det_map();
            let mut by_datum: BTreeMap<&str, BTreeMap<&str, i64>> = BTreeMap::new();
            let mut total = 0i64;
            for a in &self.accesses {
                if let Some(&loc) = runs.get(a.task.as_str())
                    && loc != a.locale
                {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        a.span,
                        format!(
                            "{}: task {} runs on {loc} but records an access from {}",
                            self.decl, a.task, a.locale
                        ),
                    ));
                }
                runs.insert(a.task.as_str(), a.locale.as_str());
                *by_datum
                    .entry(a.datum.as_str())
                    .or_default()
                    .entry(a.locale.as_str())
                    .or_insert(0) += a.count;
                total += a.count;
            }
            let mut place = BTreeMap::new();
            let mut local = 0i64;
            for (d, locs) in by_datum {
                let mut best = "";
                let mut bc = -1i64;
                for (l, c) in locs {
                    if c > bc {
                        best = l;
                        bc = c;
                    }
                }
                place.insert(d.to_string(), best.to_string());
                local += bc;
            }
            let grade = if total > 0 { local * 1000 / total } else { 1000 };
            Ok((place, grade))
        }
    }

    fn run_logical_region_split(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_shape(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let deps = g.split_regions()?;
            let mut out = BTreeMap::new();
            for (r, ps) in deps {
                let pairs = ps
                    .into_iter()
                    .map(|[p0, p1]| {
                        CborValue::Array(vec![CborValue::Text(p0), CborValue::Text(p1)])
                    })
                    .collect();
                out.insert(r, CborValue::Array(pairs));
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                (
                    "result",
                    cbor_map([("serialized_pairs", cbor_str_map(&out))]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_locality_infer(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_shape(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in gs {
            let (place, grade) = g.locality()?;
            let res_json = serde_json::json!({
                "placement": place,
                "locality_permille": grade,
            });
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl.clone())),
                ("result", json_to_cbor(&res_json)),
            ]));
            fields.insert(g.decl, res_json);
        }
        Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
    }

    // Matrix shape inference & rank specialization

    struct DimUf {
        parent: DetHashMap<String, String>,
    }

    impl DimUf {
        fn new() -> Self {
            Self { parent: det_map() }
        }

        fn find(&mut self, x: &str) -> String {
            let cur = match self.parent.get(x) {
                Some(p) if !p.is_empty() && p != x => p.clone(),
                _ => {
                    self.parent.insert(x.to_string(), x.to_string());
                    return x.to_string();
                }
            };
            let root = self.find(&cur);
            self.parent.insert(x.to_string(), root.clone());
            root
        }

        fn is_const(x: &str) -> bool {
            x.parse::<i64>().is_ok()
        }

        fn union(&mut self, a: &str, b: &str) -> Result<(), String> {
            let ra = self.find(a);
            let rb = self.find(b);
            if ra == rb {
                return Ok(());
            }
            if Self::is_const(&ra) && Self::is_const(&rb) {
                return Err(format!("{ra} ≠ {rb}"));
            }
            if Self::is_const(&ra) {
                self.parent.insert(rb, ra);
            } else {
                self.parent.insert(ra, rb);
            }
            Ok(())
        }
    }

    struct MatrixShape {
        name: String,
        shape: [String; 2],
    }

    struct ShapeFunction {
        decl: String,
        matrices: Vec<MatrixShape>,
    }

    struct ShapeSolver<'a> {
        view: &'a DomainView,
        uf: DimUf,
        decl: &'a Decl,
        fresh: usize,
        used: bool,
        bound: Vec<MatrixShape>,
    }

    impl<'a> ShapeSolver<'a> {
        fn unknown(&mut self) -> String {
            self.fresh += 1;
            format!("?{}", self.fresh)
        }

        fn dim(&mut self, t: &Term) -> String {
            if t.kind == TermKind::Var && self.decl.params.iter().any(|p| p.name == t.name) {
                return t.name.clone();
            }
            if let Some(val) = self.view.eval(t)
                && matches!(val.kind, ValueKind::Int | ValueKind::Nat)
            {
                return val.int.to_string();
            }
            self.unknown()
        }

        fn index(&self, t: &Term) -> Option<i64> {
            let val = self.view.eval(t)?;
            if matches!(val.kind, ValueKind::Int | ValueKind::Nat) {
                Some(val.int)
            } else {
                None
            }
        }

        fn unify(&mut self, t: &Term, what: &str, a: &str, b: &str) -> Result<(), CoreDiagnostic> {
            self.uf.union(a, b).map_err(|e| {
                diagnostic(
                    SHAPE_CODE,
                    t.span,
                    format!("{}: {what}: dimensions {e}", self.decl.name),
                )
            })
        }

        fn check_index(
            &mut self,
            m: &[String; 2],
            i: &Term,
            j: &Term,
        ) -> Result<(), CoreDiagnostic> {
            for (k, ix) in [i, j].into_iter().enumerate() {
                let Some(n) = self.index(ix) else { continue };
                let bound = self.uf.find(&m[k]);
                if n < 0 {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        ix.span,
                        format!("{}: negative index {n}", self.decl.name),
                    ));
                }
                if let Ok(b) = bound.parse::<i64>()
                    && n >= b
                {
                    return Err(diagnostic(
                        SHAPE_CODE,
                        ix.span,
                        format!(
                            "{}: index {n} outside dimension {b} of the matrix",
                            self.decl.name
                        ),
                    ));
                }
            }
            Ok(())
        }

        fn walk(
            &mut self,
            t: &Term,
            env: &DetHashMap<String, [String; 2]>,
        ) -> Result<Option<[String; 2]>, CoreDiagnostic> {
            match t.kind {
                TermKind::Var => return Ok(env.get(&t.name).cloned()),
                TermKind::Let if t.args.len() >= 2 && !t.binds.is_empty() => {
                    let m = self.walk(&t.args[0], env)?;
                    let bname = &t.binds[0].name;
                    if let Some(sh) = m {
                        let mut inner = env.clone();
                        inner.insert(bname.clone(), sh.clone());
                        self.bound.push(MatrixShape {
                            name: bname.clone(),
                            shape: sh,
                        });
                        return self.walk(&t.args[1], &inner);
                    } else if env.contains_key(bname) {
                        let mut inner = env.clone();
                        inner.remove(bname);
                        return self.walk(&t.args[1], &inner);
                    }
                    return self.walk(&t.args[1], env);
                }
                TermKind::If if t.args.len() == 3 => {
                    self.walk(&t.args[0], env)?;
                    let a = self.walk(&t.args[1], env)?;
                    let b = self.walk(&t.args[2], env)?;
                    if let (Some(sa), Some(sb)) = (&a, &b) {
                        for k in 0..2 {
                            self.unify(t, "the branches", &sa[k], &sb[k])?;
                        }
                    }
                    return Ok(a.or(b));
                }
                TermKind::Match => {
                    if let Some(scrut) = t.args.first() {
                        self.walk(scrut, env)?;
                    }
                    let mut out: Option<[String; 2]> = None;
                    for c in &t.cases {
                        let Some(body) = c.body.as_deref() else {
                            continue;
                        };
                        let m = self.walk(body, env)?;
                        if let (Some(so), Some(sm)) = (&out, &m) {
                            for k in 0..2 {
                                self.unify(t, "the match arms", &so[k], &sm[k])?;
                            }
                        }
                        if out.is_none() {
                            out = m;
                        }
                    }
                    return Ok(out);
                }
                TermKind::App => return self.app(t, env),
                _ => {}
            }
            for a in &t.args {
                self.walk(a, env)?;
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    self.walk(body, env)?;
                }
            }
            Ok(None)
        }

        fn app(
            &mut self,
            t: &Term,
            env: &DetHashMap<String, [String; 2]>,
        ) -> Result<Option<[String; 2]>, CoreDiagnostic> {
            let Some((head, args)) = applied_flat(t) else {
                for a in &t.args {
                    self.walk(a, env)?;
                }
                return Ok(None);
            };
            let mut shapes: Vec<Option<[String; 2]>> = Vec::with_capacity(args.len());
            for a in &args {
                shapes.push(self.walk(a, env)?);
            }
            let get_mat = |solver: &mut Self, shapes: &mut [Option<[String; 2]>], i: usize| -> [String; 2] {
                if let Some(s) = &shapes[i] {
                    s.clone()
                } else {
                    let s = [solver.unknown(), solver.unknown()];
                    shapes[i] = Some(s.clone());
                    s
                }
            };
            match head {
                "matrix_new" if args.len() == 2 => {
                    self.used = true;
                    let r = self.dim(args[0]);
                    let c = self.dim(args[1]);
                    return Ok(Some([r, c]));
                }
                "matrix_mul" if args.len() == 2 => {
                    self.used = true;
                    let a = get_mat(self, &mut shapes, 0);
                    let b = get_mat(self, &mut shapes, 1);
                    self.unify(t, "matrix_mul inner", &a[1], &b[0])?;
                    return Ok(Some([a[0].clone(), b[1].clone()]));
                }
                "matrix_add" | "matrix_sub" if args.len() == 2 => {
                    self.used = true;
                    let a = get_mat(self, &mut shapes, 0);
                    let b = get_mat(self, &mut shapes, 1);
                    for k in 0..2 {
                        self.unify(t, head, &a[k], &b[k])?;
                    }
                    return Ok(Some(a));
                }
                "matrix_transpose" if args.len() == 1 => {
                    self.used = true;
                    let a = get_mat(self, &mut shapes, 0);
                    return Ok(Some([a[1].clone(), a[0].clone()]));
                }
                "matrix_scale" if args.len() == 2 => {
                    return Ok(Some(get_mat(self, &mut shapes, 1)));
                }
                "matrix_set" if args.len() == 4 => {
                    let m = get_mat(self, &mut shapes, 0);
                    self.check_index(&m, args[1], args[2])?;
                    return Ok(Some(m));
                }
                "matrix_get" if args.len() == 3 => {
                    let m = get_mat(self, &mut shapes, 0);
                    self.check_index(&m, args[1], args[2])?;
                    return Ok(None);
                }
                SUM_COLS if args.len() == 1 => {
                    self.used = true;
                    let m = get_mat(self, &mut shapes, 0);
                    return Ok(Some(["1".to_string(), m[1].clone()]));
                }
                SUM_ROWS if args.len() == 1 => {
                    self.used = true;
                    let m = get_mat(self, &mut shapes, 0);
                    return Ok(Some([m[0].clone(), "1".to_string()]));
                }
                REDUCE_AXIS if args.len() == 2 => {
                    self.used = true;
                    let m = get_mat(self, &mut shapes, 1);
                    let Some(axis) = self.index(args[0]) else {
                        return Ok(Some([self.unknown(), self.unknown()]));
                    };
                    if axis == 0 {
                        return Ok(Some(["1".to_string(), m[1].clone()]));
                    }
                    return Ok(Some([m[0].clone(), "1".to_string()]));
                }
                _ => {}
            }
            if t.ty.as_deref().is_some_and(|ty| type_head(ty) == "Matrix") {
                return Ok(Some([self.unknown(), self.unknown()]));
            }
            Ok(None)
        }
    }

    fn infer_shapes(view: &DomainView) -> Result<Vec<ShapeFunction>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in &view.data.decls {
            if d.kind != "fn" || d.body.is_none() || d.name.contains("::") {
                continue;
            }
            let mut solver = ShapeSolver {
                view,
                uf: DimUf::new(),
                decl: d,
                fresh: 0,
                used: false,
                bound: Vec::new(),
            };
            let mut env: DetHashMap<String, [String; 2]> = det_map();
            for p in &d.params {
                if p.ty.as_deref().is_some_and(|ty| type_head(ty) == "Matrix") {
                    let sh = [format!("{}.rows", p.name), format!("{}.cols", p.name)];
                    env.insert(p.name.clone(), sh.clone());
                    solver.bound.push(MatrixShape {
                        name: p.name.clone(),
                        shape: sh,
                    });
                }
            }
            solver.walk(d.body.as_deref().unwrap(), &env)?;
            if !solver.used {
                continue;
            }
            let matrices = solver
                .bound
                .into_iter()
                .map(|m| MatrixShape {
                    name: m.name,
                    shape: [solver.uf.find(&m.shape[0]), solver.uf.find(&m.shape[1])],
                })
                .collect();
            out.push(ShapeFunction {
                decl: d.name.clone(),
                matrices,
            });
        }
        Ok(out)
    }

    fn run_size_type_infer(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fs = infer_shapes(view)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(fs.len());
        for f in fs {
            let mut shapes = BTreeMap::new();
            for m in f.matrices {
                let [s0, s1] = m.shape;
                shapes.insert(
                    m.name,
                    CborValue::Array(vec![CborValue::Text(s0), CborValue::Text(s1)]),
                );
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(f.decl)),
                ("shapes", cbor_str_map(&shapes)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_rank_infer(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        infer_shapes(view)?;
        let mut done: Vec<(Span, i64)> = Vec::new();
        let mut failed: Option<CoreDiagnostic> = None;
        let (rewritten, _) = rewrite_module(&view.data, |t| {
            if failed.is_some() {
                return None;
            }
            let (head, args) = applied_flat(t)?;
            if head != REDUCE_AXIS || args.len() != 2 {
                return None;
            }
            let axis = view.eval(args[0])?;
            if !matches!(axis.kind, ValueKind::Int | ValueKind::Nat) {
                return None;
            }
            let target = if axis.int == 0 { SUM_COLS } else { SUM_ROWS };
            let Some(d) = view.decl(target) else {
                failed = Some(diagnostic(
                    SHAPE_CODE,
                    t.span,
                    format!("{target} is not in the module"),
                ));
                return None;
            };
            done.push((t.span, axis.int));
            Some(call_fn(d, t.span, vec![args[1].clone()]))
        });
        if let Some(err) = failed {
            return Err(err.into());
        }
        if done.is_empty() {
            return Ok(None);
        }
        let record = done
            .into_iter()
            .map(|(sp, ax)| cbor_map([("at", CborValue::Uint(sp.lo as u64)), ("axis", cbor_i64(ax))]))
            .collect();
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(record),
            rewritten,
        )))
    }

    // --- Resilience Engine ---

    const RESIL_CODE: &str = "domain-resilience";

    struct Supervisor {
        name: String,
        strategy: String,
        children: Vec<String>,
        max_restarts: i64,
        window: i64,
        span: Span,
    }

    struct Crash {
        child: String,
        at: i64,
        span: Span,
    }

    struct Stage {
        name: String,
        error_ppm: i64,
        rel_ppm: i64,
        span: Span,
    }

    struct Goal {
        max_error_ppm: i64,
        min_rel_ppm: i64,
        span: Span,
    }

    impl Goal {
        fn min_runs(&self) -> i64 {
            1_000_000 / (1_000_000 - self.min_rel_ppm).max(1)
        }
    }

    struct Observation {
        error_ppm: i64,
    }

    struct ResilienceProgram {
        decl: String,
        span: Span,
        supervisors: Vec<Supervisor>,
        crashes: Vec<Crash>,
        stages: Vec<Stage>,
        goal: Option<Goal>,
        observations: Vec<Observation>,
    }

    fn extract_resilience(view: &DomainView) -> Result<Vec<ResilienceProgram>, CoreDiagnostic> {
        let r = ValueReader::new(view, RESIL_CODE);
        let mut out = Vec::new();
        for t in &view.traces {
            let mut g = ResilienceProgram {
                decl: t.decl.clone(),
                span: t.span,
                supervisors: Vec::new(),
                crashes: Vec::new(),
                stages: Vec::new(),
                goal: None,
                observations: Vec::new(),
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.is_empty() {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "supervise" => {
                        let name = r.str_field(x, "name", ev.span)?;
                        let st = r.field(x, "strategy", ev.span)?;
                        let strategy = st.ctor_base().to_string();
                        let children = r.strs_field(x, "children", ev.span)?;
                        let max_restarts = r.int_field(x, "maxRestarts", ev.span)?;
                        let window = r.int_field(x, "window", ev.span)?;
                        g.supervisors.push(Supervisor {
                            name,
                            strategy,
                            children,
                            max_restarts,
                            window,
                            span: x.span_or(ev.span),
                        });
                        active = true;
                    }
                    "crash" => {
                        if ev.values.len() != 2 {
                            continue;
                        }
                        let child = r.str_val(x, ev.span, "the crashed child")?;
                        let at = r.int(&ev.values[1], ev.span, "the crash time")?;
                        g.crashes.push(Crash {
                            child,
                            at,
                            span: ev.span,
                        });
                        active = true;
                    }
                    "stage" => {
                        let name = r.str_field(x, "name", ev.span)?;
                        let error_ppm = r.int_field(x, "errorPpm", ev.span)?;
                        let rel_ppm = r.int_field(x, "reliabilityPpm", ev.span)?;
                        g.stages.push(Stage {
                            name,
                            error_ppm,
                            rel_ppm,
                            span: x.span_or(ev.span),
                        });
                        active = true;
                    }
                    "goal" => {
                        let max_error_ppm = r.int_field(x, "maxErrorPpm", ev.span)?;
                        let min_rel_ppm = r.int_field(x, "minReliabilityPpm", ev.span)?;
                        g.goal = Some(Goal {
                            max_error_ppm,
                            min_rel_ppm,
                            span: x.span_or(ev.span),
                        });
                        active = true;
                    }
                    "observe" => {
                        let error_ppm = r.int(x, ev.span, "the observed error")?;
                        g.observations.push(Observation { error_ppm });
                        active = true;
                    }
                    _ => {}
                }
            }
            if active {
                out.push(g);
            }
        }
        Ok(out)
    }

    type SupTree<'a> = (DetHashMap<&'a str, &'a Supervisor>, DetHashMap<&'a str, &'a str>);

    impl ResilienceProgram {
        fn tree(&self) -> Result<SupTree<'_>, CoreDiagnostic> {
            let mut sups: DetHashMap<&str, &Supervisor> = det_map();
            let mut parent: DetHashMap<&str, &str> = det_map();
            for s in &self.supervisors {
                if !matches!(s.strategy.as_str(), "OneForOne" | "OneForAll" | "RestForOne") {
                    return Err(diagnostic(
                        RESIL_CODE,
                        s.span,
                        format!("{}: supervisor {} has no restart strategy", self.decl, s.name),
                    ));
                }
                if sups.contains_key(s.name.as_str()) {
                    return Err(diagnostic(
                        RESIL_CODE,
                        s.span,
                        format!("{}: supervisor {} is declared twice", self.decl, s.name),
                    ));
                }
                if s.window <= 0 {
                    return Err(diagnostic(
                        RESIL_CODE,
                        s.span,
                        format!("{}: supervisor {} has an empty restart window", self.decl, s.name),
                    ));
                }
                sups.insert(s.name.as_str(), s);
                for c in &s.children {
                    if let Some(&p) = parent.get(c.as_str()) {
                        return Err(diagnostic(
                            RESIL_CODE,
                            s.span,
                            format!(
                                "{}: {c} is supervised by both {p} and {}",
                                self.decl, s.name
                            ),
                        ));
                    }
                    parent.insert(c.as_str(), s.name.as_str());
                }
            }
            Ok((sups, parent))
        }

        fn supervise(&self) -> Result<(BTreeMap<String, u64>, Vec<String>), CoreDiagnostic> {
            let (sups, parent) = self.tree()?;
            let mut restarts: BTreeMap<String, u64> = BTreeMap::new();
            let mut history: DetHashMap<String, Vec<i64>> = det_map();
            let mut escalated: Vec<String> = Vec::new();

            fn fail(
                name: &str,
                at: i64,
                sups: &DetHashMap<&str, &Supervisor>,
                parent: &DetHashMap<&str, &str>,
                restarts: &mut BTreeMap<String, u64>,
                history: &mut DetHashMap<String, Vec<i64>>,
                escalated: &mut Vec<String>,
            ) {
                let Some(&sup_name) = parent.get(name) else {
                    escalated.push(name.to_string());
                    return;
                };
                let sup = sups[sup_name];
                let to_restart: Vec<&str> = match sup.strategy.as_str() {
                    "OneForOne" => vec![name],
                    "OneForAll" => sup.children.iter().map(String::as_str).collect(),
                    "RestForOne" => {
                        let idx = sup.children.iter().position(|c| c == name).unwrap_or(0);
                        sup.children[idx..].iter().map(String::as_str).collect()
                    }
                    _ => Vec::new(),
                };
                let mut recent: Vec<i64> = history
                    .get(sup_name)
                    .into_iter()
                    .flatten()
                    .copied()
                    .chain(std::iter::once(at))
                    .filter(|&t| t > at - sup.window)
                    .collect();
                if (recent.len() as i64) > sup.max_restarts {
                    history.remove(sup_name);
                    fail(sup_name, at, sups, parent, restarts, history, escalated);
                    return;
                }
                history.insert(sup_name.to_string(), std::mem::take(&mut recent));
                for c in to_restart {
                    *restarts.entry(c.to_string()).or_insert(0) += 1;
                }
            }

            for c in &self.crashes {
                if !parent.contains_key(c.child.as_str()) {
                    return Err(diagnostic(
                        RESIL_CODE,
                        c.span,
                        format!("{}: crash of unsupervised {}", self.decl, c.child),
                    ));
                }
                fail(
                    &c.child,
                    c.at,
                    &sups,
                    &parent,
                    &mut restarts,
                    &mut history,
                    &mut escalated,
                );
            }
            Ok((restarts, escalated))
        }

        fn supervisor_source(&self, module: &str) -> Result<String, CoreDiagnostic> {
            self.tree()?;
            let mut b = format!("module generated::{module} where\n");
            for s in &self.supervisors {
                if !is_ident(&s.name) {
                    return Err(diagnostic(
                        RESIL_CODE,
                        s.span,
                        format!(
                            "{}: supervisor name {:?} cannot name its restart functions",
                            self.decl, s.name
                        ),
                    ));
                }
                let restarts = match s.strategy.as_str() {
                    "OneForOne" => "child = crashed",
                    "OneForAll" => "child ≥ 0",
                    _ => "child ≥ crashed",
                };
                b.push_str(&format!(
                    "  /// {}: whether child (in start order, of {}) restarts when crashed fails.\n",
                    s.strategy,
                    s.children.len()
                ));
                b.push_str(&format!(
                    "  total fn {}_restarts (crashed : Int) (child : Int) : Bool = {restarts}\n",
                    s.name
                ));
                b.push_str(&format!(
                    "  /// Whether recent restarts within the window exceed the budget of {}.\n",
                    s.max_restarts
                ));
                b.push_str(&format!(
                    "  total fn {}_escalates (recent : Int) : Bool = recent > {}\n",
                    s.name, s.max_restarts
                ));
                b.push_str("  /// Whether a restart at t counts against the budget at now.\n");
                b.push_str(&format!(
                    "  total fn {}_inWindow (now : Int) (t : Int) : Bool = t > now - {}\n",
                    s.name, s.window
                ));
            }
            Ok(b)
        }

        fn compose(&self) -> Result<(i64, i64), CoreDiagnostic> {
            if self.stages.is_empty() {
                return Ok((0, 1_000_000));
            }
            let mut err_bound: i128 = 1_000_000;
            let mut rel: i128 = 1_000_000;
            for s in &self.stages {
                if s.error_ppm < 0 || s.rel_ppm < 0 || s.rel_ppm > 1_000_000 {
                    return Err(diagnostic(
                        RESIL_CODE,
                        s.span,
                        format!("{}: stage {} has invalid bounds", self.decl, s.name),
                    ));
                }
                err_bound = (err_bound * (1_000_000 + s.error_ppm as i128) + 999_999) / 1_000_000;
                rel = (rel * s.rel_ppm as i128) / 1_000_000;
            }
            let eppm = (err_bound - 1_000_000) as i64;
            let rel_i = rel as i64;
            if let Some(q) = &self.goal {
                if eppm > q.max_error_ppm {
                    return Err(diagnostic(
                        RESIL_CODE,
                        q.span,
                        format!(
                            "{}: composed error {eppm} ppm exceeds the goal's {}",
                            self.decl, q.max_error_ppm
                        ),
                    ));
                }
                if rel_i < q.min_rel_ppm {
                    return Err(diagnostic(
                        RESIL_CODE,
                        q.span,
                        format!(
                            "{}: composed reliability {rel_i} ppm is below the goal's {}",
                            self.decl, q.min_rel_ppm
                        ),
                    ));
                }
            }
            Ok((eppm, rel_i))
        }

        fn monitor_source(&self) -> Result<String, CoreDiagnostic> {
            let Some(q) = &self.goal else {
                return Err(diagnostic(
                    RESIL_CODE,
                    self.span,
                    format!("{}: QoS observations without a goal", self.decl),
                ));
            };
            let name = base_name(&self.decl);
            let mut b = format!("module generated::{name}_qos where\n");
            b.push_str(&format!(
                "  /// The in-bound run count after an observation (error bound {} ppm).\n",
                q.max_error_ppm
            ));
            b.push_str(&format!(
                "  total fn {name}_qosWithin (within : Int) (errPpm : Int) : Int = if errPpm ≤ {} then within + 1 else within\n",
                q.max_error_ppm
            ));
            b.push_str(&format!(
                "  /// Whether an observation raises the alarm (reliability target {} ppm after {} runs).\n",
                q.min_rel_ppm,
                q.min_runs()
            ));
            b.push_str(&format!(
                "  total fn {name}_qosAlarm (runs : Int) (within : Int) (errPpm : Int) : Bool\n"
            ));
            b.push_str(&format!(
                "    = if errPpm > {} then true else if runs ≥ {} then within * 1000000 < runs * {} else false\n",
                q.max_error_ppm,
                q.min_runs(),
                q.min_rel_ppm
            ));
            Ok(b)
        }

        fn alarms(&self) -> Vec<u64> {
            let Some(q) = &self.goal else {
                return Vec::new();
            };
            let mut runs = 0i64;
            let mut within = 0i64;
            let mut out = Vec::new();
            for (i, o) in self.observations.iter().enumerate() {
                runs += 1;
                if o.error_ppm <= q.max_error_ppm {
                    within += 1;
                }
                if o.error_ppm > q.max_error_ppm
                    || (runs >= q.min_runs()
                        && (within as i128) * 1_000_000 < (runs as i128) * (q.min_rel_ppm as i128))
                {
                    out.push((i + 1) as u64);
                }
            }
            out
        }
    }

    fn run_supervisor_lower(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs: Vec<_> = extract_resilience(view)?
            .into_iter()
            .filter(|g| !g.supervisors.is_empty())
            .collect();
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out_mod = (*view.data).clone();
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (restarts, escalated) = g.supervise()?;
            let src = g.supervisor_source(&format!("{}_supervisors", g.decl))?;
            let gen_mod = splice::elaborate(&src).map_err(DomainError::Message)?;
            let names = splice::add(&mut out_mod, gen_mod, g.supervisors[0].span)?;
            let counts: BTreeMap<String, CborValue> = restarts
                .into_iter()
                .map(|(k, v)| (k, CborValue::Uint(v)))
                .collect();
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                ("functions", cbor_str_vec(&names)),
                (
                    "result",
                    cbor_map([
                        ("restarts", cbor_str_map(&counts)),
                        ("escalated", cbor_str_vec(&escalated)),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(record),
            out_mod,
        )))
    }

    fn run_approx_error_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs: Vec<_> = extract_resilience(view)?
            .into_iter()
            .filter(|g| !g.stages.is_empty() || g.goal.is_some())
            .collect();
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (e, r) = g.compose()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                (
                    "result",
                    cbor_map([("error_ppm", cbor_i64(e)), ("reliability_ppm", cbor_i64(r))]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_qos_monitor_gen(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs: Vec<_> = extract_resilience(view)?
            .into_iter()
            .filter(|g| !g.observations.is_empty())
            .collect();
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out_mod = (*view.data).clone();
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let src = g.monitor_source()?;
            let span = g.goal.as_ref().map_or(g.span, |q| q.span);
            let gen_mod = splice::elaborate(&src).map_err(DomainError::Message)?;
            let names = splice::add(&mut out_mod, gen_mod, span)?;
            let alarms: Vec<CborValue> = g.alarms().into_iter().map(CborValue::Uint).collect();
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                ("functions", cbor_str_vec(&names)),
                ("result", cbor_map([("alarms_at", CborValue::Array(alarms))])),
            ]));
        }
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(record),
            out_mod,
        )))
    }

    fn same_type(old: &Decl, nw: &Decl) -> Result<(), String> {
        if old.params.len() != nw.params.len() {
            return Err(format!(
                "{} parameters for {}",
                nw.params.len(),
                old.params.len()
            ));
        }
        for (i, (op, np)) in old.params.iter().zip(&nw.params).enumerate() {
            let a = op
                .ty
                .as_deref()
                .map_or_else(String::new, ToString::to_string);
            let b = np
                .ty
                .as_deref()
                .map_or_else(String::new, ToString::to_string);
            if a != b {
                return Err(format!("parameter {} has type {b} for {a}", i + 1));
            }
        }
        let a = old
            .result
            .as_deref()
            .map_or_else(String::new, ToString::to_string);
        let b = nw
            .result
            .as_deref()
            .map_or_else(String::new, ToString::to_string);
        if a != b {
            return Err(format!("result type {b} for {a}"));
        }
        for l in &nw.effect.labels {
            if !old.effect.labels.iter().any(|x| x == l) {
                return Err(format!("effect {l} that {} does not have", old.name));
            }
        }
        Ok(())
    }

    fn reachable_fns(view: &DomainView, start: &str) -> Vec<String> {
        let mut seen: DetHashSet<String> = det_set();
        seen.insert(start.to_string());
        let mut order = vec![start.to_string()];
        let mut idx = 0usize;
        while idx < order.len() {
            let cur = order[idx].clone();
            idx += 1;
            let Some(d) = view.decl(&cur) else { continue };
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            walk_term(body, &mut |t| {
                if t.kind == TermKind::Var
                    && !seen.contains(&t.name)
                    && let Some(c) = view.decl(&t.name)
                    && c.kind == "fn"
                {
                    seen.insert(t.name.clone());
                    order.push(t.name.clone());
                }
            });
        }
        order
    }

    fn run_dsu_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut ups: Vec<(&Decl, &Decl)> = Vec::new();
        for d in view.attributed("upgrade") {
            let Some(old_name) = attr_arg(d, "upgrade") else {
                continue;
            };
            let Some(old) = view.decl(&old_name).filter(|x| x.kind == "fn") else {
                return Err(diagnostic(
                    RESIL_CODE,
                    d.span,
                    format!(
                        "{} replaces {old_name}, which is not a function of the module",
                        d.name
                    ),
                )
                .into());
            };
            if let Err(e) = same_type(old, d) {
                return Err(diagnostic(
                    RESIL_CODE,
                    d.span,
                    format!("{} cannot replace {}: {e}", d.name, old.name),
                )
                .into());
            }
            ups.push((d, old));
        }
        if ups.is_empty() {
            return Ok(None);
        }
        let mut points: DetHashMap<&str, Vec<Span>> = det_map();
        for t in &view.traces {
            for ev in &t.events {
                if ev.op == "upgrade" {
                    points.entry(t.decl.as_str()).or_default().push(ev.span);
                }
            }
        }
        for &(nw, old) in &ups {
            for f in reachable_fns(view, &old.name) {
                if let Some(spans) = points.get(f.as_str())
                    && !spans.is_empty()
                {
                    return Err(diagnostic(
                        RESIL_CODE,
                        spans[0],
                        format!(
                            "update point in {f}, reached from {}: {} is active when it is replaced by {}",
                            old.name, old.name, nw.name
                        ),
                    )
                    .into());
                }
            }
        }
        let record: BTreeMap<String, CborValue> = ups
            .into_iter()
            .map(|(nw, old)| (nw.name.clone(), CborValue::Text(old.name.clone())))
            .collect();
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }
}

// ===========================================================================
// 2. Norms & Edge Placement Domain (`internal/domains/norms`)
// ===========================================================================

mod norms_domain {
    use super::*;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::norms",
        subject: "",
        effects: Some(&["Institutional", "Edge"]),
        passes: &[
            DomainPassSpec {
                name: "deontic-consistency",
                class: DomainClass::Check,
                run: run_deontic_consistency,
            },
            DomainPassSpec {
                name: "role-mission-check",
                class: DomainClass::Check,
                run: run_role_mission_check,
            },
            DomainPassSpec {
                name: "obligation-liveness",
                class: DomainClass::Check,
                run: run_obligation_liveness,
            },
            DomainPassSpec {
                name: "norm-conflict-check",
                class: DomainClass::Check,
                run: run_norm_conflict_check,
            },
            DomainPassSpec {
                name: "sanction-lower",
                class: DomainClass::Transform,
                run: run_sanction_lower,
            },
            DomainPassSpec {
                name: "topology-typecheck",
                class: DomainClass::Check,
                run: run_topology_typecheck,
            },
            DomainPassSpec {
                name: "qos-solve",
                class: DomainClass::Report,
                run: run_qos_solve,
            },
            DomainPassSpec {
                name: "edge-place",
                class: DomainClass::Artifact,
                run: run_edge_place,
            },
            DomainPassSpec {
                name: "failover-plan",
                class: DomainClass::Artifact,
                run: run_failover_plan,
            },
            DomainPassSpec {
                name: "shadow-replica-check",
                class: DomainClass::Check,
                run: run_shadow_replica_check,
            },
            DomainPassSpec {
                name: "energy-place",
                class: DomainClass::Artifact,
                run: run_energy_place,
            },
            DomainPassSpec {
                name: "placement-verify",
                class: DomainClass::Check,
                run: run_placement_verify,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "edge-placement",
                emit: emit_edge_placement,
            },
            DomainEmitterSpec {
                name: "energy-placement",
                emit: emit_energy_placement,
            },
            DomainEmitterSpec {
                name: "failover-plan",
                emit: emit_failover_plan,
            },
        ],
    };

    // --- Institutional Norms ---

    const NORMS_CODE: &str = "domain-norms";

    struct NormObligation {
        role: String,
        action: String,
        deadline: i64,
        span: Span,
    }

    struct Act {
        agent: String,
        action: String,
        time: i64,
    }

    struct Institution {
        decl: String,
        span: Span,
        roles: BTreeSet<String>,
        plays: BTreeMap<String, Vec<String>>,
        play_span: BTreeMap<(String, String), Span>,
        missions: BTreeMap<String, String>,
        mission_span: BTreeMap<String, Span>,
        permit: BTreeMap<(String, String), Span>,
        forbid: BTreeMap<(String, String), Span>,
        obligations: Vec<NormObligation>,
        priority: BTreeSet<(String, String)>,
        acts: Vec<Act>,
        sanctions: BTreeMap<(String, String), String>,
    }

    fn extract_institutions(view: &DomainView) -> Result<Vec<Institution>, CoreDiagnostic> {
        let r = ValueReader::new(view, NORMS_CODE);
        let mut out = Vec::new();
        for t in &view.traces {
            let mut inst = Institution {
                decl: t.decl.clone(),
                span: Span::ZERO,
                roles: BTreeSet::new(),
                plays: BTreeMap::new(),
                play_span: BTreeMap::new(),
                missions: BTreeMap::new(),
                mission_span: BTreeMap::new(),
                permit: BTreeMap::new(),
                forbid: BTreeMap::new(),
                obligations: Vec::new(),
                priority: BTreeSet::new(),
                acts: Vec::new(),
                sanctions: BTreeMap::new(),
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "establish" => {
                        inst.read(r, x, ev.span)?;
                        active = true;
                    }
                    "does" => {
                        let agent = r.str_field(x, "agent", ev.span)?;
                        let action = r.str_field(x, "action", ev.span)?;
                        let time = r.int_field(x, "at", ev.span)?;
                        inst.acts.push(Act {
                            agent,
                            action,
                            time,
                        });
                        active = true;
                    }
                    _ => {}
                }
            }
            if active && inst.span != Span::ZERO {
                out.push(inst);
            }
        }
        Ok(out)
    }

    impl Institution {
        fn read(&mut self, r: ValueReader<'_>, x: &Value, at: Span) -> Result<(), CoreDiagnostic> {
            self.span = x.span_or(at);
            let roles_v = r.field(x, "roles", at)?;
            for rv in r.list(&roles_v, at, "roles")? {
                self.roles.insert(r.str_val(rv, at, "a role")?);
            }
            let agents_v = r.field(x, "agents", at)?;
            for a in r.list(&agents_v, at, "agents")? {
                let agent = r.str_field(a, "agent", at)?;
                let role = r.str_field(a, "role", at)?;
                self.plays.entry(agent.clone()).or_default().push(role.clone());
                self.play_span.insert((agent, role), a.span_or(at));
            }
            let missions_v = r.field(x, "missions", at)?;
            for m in r.list(&missions_v, at, "missions")? {
                let name = r.str_field(m, "name", at)?;
                let role = r.str_field(m, "role", at)?;
                self.missions.insert(name.clone(), role);
                self.mission_span.insert(name, m.span_or(at));
            }
            let norms_v = r.field(x, "norms", at)?;
            for n in r.list(&norms_v, at, "norms")? {
                let role = r.str_field(n, "role", at)?;
                let action = r.str_field(n, "action", at)?;
                let m = r.field(n, "modality", at)?;
                let span = n.span_or(at);
                let key = (role.clone(), action.clone());
                match m.ctor_base() {
                    "May" => {
                        self.permit.insert(key, span);
                    }
                    "MustNot" => {
                        self.forbid.insert(key, span);
                    }
                    "Must" if !m.fields.is_empty() => {
                        let deadline = r.int(&m.fields[0], span, "the deadline")?;
                        self.obligations.push(NormObligation {
                            role,
                            action,
                            deadline,
                            span,
                        });
                    }
                    _ => {
                        return Err(diagnostic(
                            NORMS_CODE,
                            span,
                            format!("a norm needs a modality, found {m}"),
                        ));
                    }
                }
            }
            let prec_v = r.field(x, "precedence", at)?;
            for p in r.list(&prec_v, at, "precedence")? {
                let over = r.str_field(p, "over", at)?;
                let under = r.str_field(p, "under", at)?;
                self.priority.insert((over, under));
            }
            let sanc_v = r.field(x, "sanctions", at)?;
            for sv in r.list(&sanc_v, at, "sanctions")? {
                let role = r.str_field(sv, "role", at)?;
                let action = r.str_field(sv, "action", at)?;
                let penalty = r.str_field(sv, "penalty", at)?;
                self.sanctions.insert((role, action), penalty);
            }
            Ok(())
        }

        fn check_consistency(&self) -> Result<usize, CoreDiagnostic> {
            let check_role = |role: &str, span: Span| -> Result<(), CoreDiagnostic> {
                if !self.roles.contains(role) {
                    return Err(diagnostic(
                        NORMS_CODE,
                        span,
                        format!("{}: undeclared role {role}", self.decl),
                    ));
                }
                Ok(())
            };
            for (k, &sp) in &self.permit {
                check_role(&k.0, sp)?;
                if let Some(&fsp) = self.forbid.get(k) {
                    return Err(diagnostic(
                        NORMS_CODE,
                        fsp,
                        format!(
                            "{}: {} is both permitted and forbidden to {}",
                            self.decl, k.0, k.1
                        ),
                    ));
                }
            }
            for (k, &sp) in &self.forbid {
                check_role(&k.0, sp)?;
            }
            for o in &self.obligations {
                check_role(&o.role, o.span)?;
                if self.forbid.contains_key(&(o.role.clone(), o.action.clone())) {
                    return Err(diagnostic(
                        NORMS_CODE,
                        o.span,
                        format!(
                            "{}: {} is obliged to {} but forbidden to",
                            self.decl, o.role, o.action
                        ),
                    ));
                }
            }
            Ok(self.permit.len() + self.forbid.len() + self.obligations.len())
        }

        fn check_missions(&self) -> Result<BTreeMap<String, Vec<String>>, CoreDiagnostic> {
            let mut players: BTreeMap<&str, Vec<String>> = BTreeMap::new();
            for (a, rs) in &self.plays {
                for r in rs {
                    if !self.roles.contains(r) {
                        let sp = self
                            .play_span
                            .get(&(a.clone(), r.clone()))
                            .copied()
                            .unwrap_or(self.span);
                        return Err(diagnostic(
                            NORMS_CODE,
                            sp,
                            format!("{}: {a} plays undeclared role {r}", self.decl),
                        ));
                    }
                    players.entry(r.as_str()).or_default().push(a.clone());
                }
            }
            let mut out = BTreeMap::new();
            for (m, r) in &self.missions {
                let ps = players.get(r.as_str()).cloned().unwrap_or_default();
                if ps.is_empty() {
                    let sp = self.mission_span.get(m).copied().unwrap_or(self.span);
                    return Err(diagnostic(
                        NORMS_CODE,
                        sp,
                        format!("{}: mission {m} has no agent in role {r}", self.decl),
                    ));
                }
                out.insert(m.clone(), ps);
            }
            Ok(out)
        }

        fn check_liveness(&self) -> Result<BTreeMap<String, String>, CoreDiagnostic> {
            let mut out = BTreeMap::new();
            for (a, rs) in &self.plays {
                for r in rs {
                    for o in &self.obligations {
                        if o.role != *r {
                            continue;
                        }
                        let key = format!("{a}:{}", o.action);
                        let done = self
                            .acts
                            .iter()
                            .any(|x| x.agent == *a && x.action == o.action && x.time <= o.deadline);
                        if done {
                            out.insert(key, "fulfilled".to_string());
                        } else if let Some(pen) =
                            self.sanctions.get(&(r.clone(), o.action.clone()))
                            && !pen.is_empty()
                        {
                            out.insert(key, format!("sanctioned: {pen}"));
                        } else {
                            return Err(diagnostic(
                                NORMS_CODE,
                                o.span,
                                format!(
                                    "{}: {a}'s obligation as {r} to {} by {} is neither fulfilled nor sanctioned",
                                    self.decl, o.action, o.deadline
                                ),
                            ));
                        }
                    }
                }
            }
            Ok(out)
        }

        fn above(&self, a: &str, b: &str) -> bool {
            if a == b {
                return false;
            }
            let mut seen: DetHashSet<&str> = det_set();
            let mut stack = vec![a];
            while let Some(x) = stack.pop() {
                if x == b {
                    return true;
                }
                if !seen.insert(x) {
                    continue;
                }
                for (over, under) in &self.priority {
                    if over == x {
                        stack.push(under.as_str());
                    }
                }
            }
            false
        }

        fn check_conflicts(&self) -> Result<Vec<String>, CoreDiagnostic> {
            let mut resolved = Vec::new();
            for (a, rs) in &self.plays {
                for r1 in rs {
                    for r2 in rs {
                        if r1 == r2 {
                            continue;
                        }
                        for ((frole, action), &fsp) in &self.forbid {
                            if frole != r2 {
                                continue;
                            }
                            let required = self
                                .permit
                                .contains_key(&(r1.clone(), action.clone()))
                                || self
                                    .obligations
                                    .iter()
                                    .any(|o| o.role == *r1 && o.action == *action);
                            if !required {
                                continue;
                            }
                            if self.above(r1, r2) {
                                resolved.push(format!("{a}: {r1} over {r2} on {action}"));
                            } else if self.above(r2, r1) {
                                resolved.push(format!("{a}: {r2} over {r1} on {action}"));
                            } else {
                                return Err(diagnostic(
                                    NORMS_CODE,
                                    fsp,
                                    format!(
                                        "{}: agent {a}: {r1} requires {action}, {r2} forbids it, and no precedence orders them",
                                        self.decl
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            resolved.sort();
            Ok(resolved)
        }

        fn sanction_source(&self) -> String {
            let name = base_name(&self.decl);
            let mut b = format!("module generated::{name}_sanctions where\n");
            b.push_str(
                "  /// The penalty for a role failing its obligation to an action, or the empty string.\n",
            );
            b.push_str(&format!(
                "  total fn {name}_penalty (role : String) (action : String) : String\n    = "
            ));
            for ((role, action), pen) in &self.sanctions {
                b.push_str(&format!(
                    "if string_eq role {} && string_eq action {} then {} else ",
                    quote_hi_string(role),
                    quote_hi_string(action),
                    quote_hi_string(pen),
                ));
            }
            b.push_str("\"\"\n");
            b.push_str(
                "  /// Whether an act at time at meets the deadline of every obligation to its action.\n",
            );
            b.push_str(&format!(
                "  total fn {name}_onTime (action : String) (at : Int) : Bool\n    = "
            ));
            for o in &self.obligations {
                b.push_str(&format!(
                    "if string_eq action {} then at ≤ {} else ",
                    quote_hi_string(&o.action),
                    o.deadline
                ));
            }
            b.push_str("true\n");
            b
        }
    }

    fn run_deontic_consistency(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let is = extract_institutions(view)?;
        if is.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(is.len());
        for inst in is {
            let n = inst.check_consistency()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(inst.decl)),
                ("result", cbor_map([("norms", CborValue::Uint(n as u64))])),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_role_mission_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let is = extract_institutions(view)?;
        if is.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(is.len());
        for inst in is {
            let m = inst.check_missions()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(inst.decl)),
                ("result", serde_to_cbor(&m)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_obligation_liveness(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let is = extract_institutions(view)?;
        if is.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(is.len());
        for inst in is {
            let m = inst.check_liveness()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(inst.decl)),
                ("result", serde_to_cbor(&m)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_norm_conflict_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let is = extract_institutions(view)?;
        if is.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(is.len());
        for inst in is {
            let resolved = inst.check_conflicts()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(inst.decl)),
                ("result", cbor_map([("resolved", cbor_str_vec(&resolved))])),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_sanction_lower(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let is = extract_institutions(view)?;
        if is.is_empty() {
            return Ok(None);
        }
        let mut out_mod = (*view.data).clone();
        let mut record = Vec::with_capacity(is.len());
        for inst in is {
            inst.check_consistency()?;
            let src = inst.sanction_source();
            let gen_mod = splice::elaborate(&src).map_err(DomainError::Message)?;
            let names = splice::add(&mut out_mod, gen_mod, inst.span)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(inst.decl)),
                ("functions", cbor_str_vec(&names)),
                (
                    "result",
                    cbor_map([("sanctions", CborValue::Uint(inst.sanctions.len() as u64))]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(record),
            out_mod,
        )))
    }

    // --- Edge Placement ---

    const EDGE_CODE: &str = "domain-edge";

    #[derive(Clone)]
    struct EdgeNode {
        name: String,
        tier: String,
        capacity: i64,
        speed: i64,
        mw: i64,
        span: Span,
    }

    #[derive(Clone)]
    struct EdgeTask {
        name: String,
        ops: i64,
        deps: Vec<String>,
        out_bytes: i64,
        span: Span,
    }

    #[derive(Clone, Copy)]
    struct EdgeLink {
        latency: i64,
        bandwidth: i64,
        span: Span,
    }

    struct RepEvent {
        kind: String,
        task: String,
        seq: i64,
        span: Span,
    }

    struct EdgeProgram {
        decl: String,
        span: Span,
        nodes: Vec<EdgeNode>,
        links: BTreeMap<(String, String), EdgeLink>,
        tasks: Vec<EdgeTask>,
        pins: BTreeMap<String, String>,
        qos: BTreeMap<String, i64>,
        shadows: BTreeSet<String>,
        history: Vec<RepEvent>,
    }

    fn extract_edge(view: &DomainView) -> Result<Vec<EdgeProgram>, CoreDiagnostic> {
        let r = ValueReader::new(view, EDGE_CODE);
        let mut out = Vec::new();
        for t in &view.traces {
            let mut g = EdgeProgram {
                decl: t.decl.clone(),
                span: t.span,
                nodes: Vec::new(),
                links: BTreeMap::new(),
                tasks: Vec::new(),
                pins: BTreeMap::new(),
                qos: BTreeMap::new(),
                shadows: BTreeSet::new(),
                history: Vec::new(),
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "deploy" => {
                        g.read_topology(r, x, ev.span)?;
                        active = true;
                    }
                    "service" => {
                        g.read_service(r, x, ev.span)?;
                        active = true;
                    }
                    "replicate" => {
                        let span = x.span_or(ev.span);
                        if x.fields.is_empty() {
                            return Err(diagnostic(
                                EDGE_CODE,
                                span,
                                format!("{}: a replication event names its service", t.decl),
                            ));
                        }
                        let task = r.str_val(&x.fields[0], span, "the replicated service")?;
                        let seq = if x.fields.len() == 2 {
                            r.int(&x.fields[1], span, "the write number")?
                        } else {
                            0
                        };
                        g.history.push(RepEvent {
                            kind: x.ctor_base().to_string(),
                            task,
                            seq,
                            span,
                        });
                        active = true;
                    }
                    _ => {}
                }
            }
            if active {
                out.push(g);
            }
        }
        Ok(out)
    }

    type EdgePathMaps = (
        DetHashMap<(String, String), i64>,
        DetHashMap<(String, String), i64>,
    );
    type FailoverMaps = (BTreeMap<String, String>, BTreeMap<String, i64>);

    impl EdgeProgram {
        fn read_topology(
            &mut self,
            r: ValueReader<'_>,
            x: &Value,
            at: Span,
        ) -> Result<(), CoreDiagnostic> {
            let nv = r.field(x, "nodes", at)?;
            for n in r.list(&nv, at, "nodes")? {
                let name = r.str_field(n, "name", at)?;
                let tier_v = r.field(n, "tier", at)?;
                let tier = tier_v.ctor_base().to_string();
                let capacity = r.int_field(n, "capacity", at)?;
                let speed = r.int_field(n, "opsPerUs", at)?;
                let mw = r.int_field(n, "milliwatts", at)?;
                self.nodes.push(EdgeNode {
                    name,
                    tier,
                    capacity,
                    speed,
                    mw,
                    span: n.span_or(at),
                });
            }
            let lv = r.field(x, "links", at)?;
            for l in r.list(&lv, at, "links")? {
                let a = r.str_field(l, "a", at)?;
                let b = r.str_field(l, "b", at)?;
                let latency = r.int_field(l, "latencyUs", at)?;
                let bandwidth = r.int_field(l, "bytesPerUs", at)?;
                let lk = EdgeLink {
                    latency,
                    bandwidth,
                    span: l.span_or(at),
                };
                self.links.insert((a.clone(), b.clone()), lk);
                self.links.insert((b, a), lk);
            }
            Ok(())
        }

        fn read_service(
            &mut self,
            r: ValueReader<'_>,
            x: &Value,
            at: Span,
        ) -> Result<(), CoreDiagnostic> {
            let span = x.span_or(at);
            let name = r.str_field(x, "name", at)?;
            let ops = r.int_field(x, "ops", at)?;
            let deps = r.strs_field(x, "after", at)?;
            let out_bytes = r.int_field(x, "outBytes", at)?;
            let pin = r.field(x, "pin", at)?;
            if pin.ctor_base() == "Some" && !pin.fields.is_empty() {
                let p = r.str_val(&pin.fields[0], span, "the pinned node")?;
                self.pins.insert(name.clone(), p);
            }
            let dl = r.field(x, "deadlineUs", at)?;
            if dl.ctor_base() == "Some" && !dl.fields.is_empty() {
                let d = r.int(&dl.fields[0], span, "the deadline")?;
                self.qos.insert(name.clone(), d);
            }
            let sh = r.field(x, "shadow", at)?;
            if sh.kind == ValueKind::Bool && sh.bool_val {
                self.shadows.insert(name.clone());
            }
            self.tasks.push(EdgeTask {
                name,
                ops,
                deps,
                out_bytes,
                span,
            });
            Ok(())
        }

        fn check_topology(&self) -> Result<(), CoreDiagnostic> {
            let mut names: DetHashSet<&str> = det_set();
            for n in &self.nodes {
                if n.capacity <= 0 || n.speed <= 0 {
                    return Err(diagnostic(
                        EDGE_CODE,
                        n.span,
                        format!(
                            "{}: node {} needs a positive capacity and speed",
                            self.decl, n.name
                        ),
                    ));
                }
                if !names.insert(n.name.as_str()) {
                    return Err(diagnostic(
                        EDGE_CODE,
                        n.span,
                        format!("{}: node {} is declared twice", self.decl, n.name),
                    ));
                }
            }
            for ((a, b), l) in &self.links {
                if !names.contains(a.as_str()) || !names.contains(b.as_str()) {
                    return Err(diagnostic(
                        EDGE_CODE,
                        l.span,
                        format!("{}: link {a}–{b} to an undeclared node", self.decl),
                    ));
                }
                if l.bandwidth <= 0 {
                    return Err(diagnostic(
                        EDGE_CODE,
                        l.span,
                        format!("{}: link {a}–{b} has no bandwidth", self.decl),
                    ));
                }
            }
            if let Some(first) = self.nodes.first() {
                let mut seen: DetHashSet<&str> = det_set();
                seen.insert(first.name.as_str());
                let mut work = vec![first.name.as_str()];
                while let Some(x) = work.pop() {
                    for (a, b) in self.links.keys() {
                        if a == x && seen.insert(b.as_str()) {
                            work.push(b.as_str());
                        }
                    }
                }
                for n in &self.nodes {
                    if !seen.contains(n.name.as_str()) {
                        return Err(diagnostic(
                            EDGE_CODE,
                            n.span,
                            format!(
                                "{}: node {} is not connected to {}",
                                self.decl, n.name, first.name
                            ),
                        ));
                    }
                }
            }
            let task_names: DetHashSet<&str> =
                self.tasks.iter().map(|t| t.name.as_str()).collect();
            for t in &self.tasks {
                for d in &t.deps {
                    if !task_names.contains(d.as_str()) {
                        return Err(diagnostic(
                            EDGE_CODE,
                            t.span,
                            format!(
                                "{}: service {} reads undeclared service {d}",
                                self.decl, t.name
                            ),
                        ));
                    }
                }
                if let Some(p) = self.pins.get(&t.name)
                    && !names.contains(p.as_str())
                {
                    return Err(diagnostic(
                        EDGE_CODE,
                        t.span,
                        format!(
                            "{}: service {} is pinned to undeclared node {p}",
                            self.decl, t.name
                        ),
                    ));
                }
            }
            Ok(())
        }

        fn paths(&self) -> EdgePathMaps {
            let mut lat: DetHashMap<(String, String), i64> = det_map();
            let mut bw: DetHashMap<(String, String), i64> = det_map();
            for a in &self.nodes {
                for b in &self.nodes {
                    let k = (a.name.clone(), b.name.clone());
                    if a.name == b.name {
                        lat.insert(k.clone(), 0);
                        bw.insert(k, i64::MAX);
                    } else if let Some(l) = self.links.get(&k) {
                        lat.insert(k.clone(), l.latency);
                        bw.insert(k, l.bandwidth);
                    } else {
                        lat.insert(k.clone(), i64::MAX / 4);
                        bw.insert(k, 0);
                    }
                }
            }
            for m in &self.nodes {
                for a in &self.nodes {
                    for b in &self.nodes {
                        let am = (a.name.clone(), m.name.clone());
                        let mb = (m.name.clone(), b.name.clone());
                        let ab = (a.name.clone(), b.name.clone());
                        let cand = lat[&am].saturating_add(lat[&mb]);
                        if cand < lat[&ab] {
                            lat.insert(ab.clone(), cand);
                            bw.insert(ab, bw[&am].min(bw[&mb]));
                        }
                    }
                }
            }
            (lat, bw)
        }

        fn node(&self, name: &str) -> Option<&EdgeNode> {
            self.nodes.iter().find(|n| n.name == name)
        }

        fn task(&self, name: &str) -> Option<&EdgeTask> {
            self.tasks.iter().find(|t| t.name == name)
        }

        fn latencies(
            &self,
            place: &BTreeMap<String, String>,
        ) -> Result<BTreeMap<String, i64>, CoreDiagnostic> {
            let (lat, bw) = self.paths();
            let by_name: DetHashMap<&str, &EdgeTask> =
                self.tasks.iter().map(|t| (t.name.as_str(), t)).collect();
            let mut done: BTreeMap<String, i64> = BTreeMap::new();

            #[allow(clippy::too_many_arguments)]
            fn visit(
                g: &EdgeProgram,
                t: &EdgeTask,
                depth: usize,
                place: &BTreeMap<String, String>,
                lat: &DetHashMap<(String, String), i64>,
                bw: &DetHashMap<(String, String), i64>,
                by_name: &DetHashMap<&str, &EdgeTask>,
                done: &mut BTreeMap<String, i64>,
            ) -> Result<i64, CoreDiagnostic> {
                if let Some(&v) = done.get(&t.name) {
                    return Ok(v);
                }
                if depth > g.tasks.len() {
                    return Err(diagnostic(
                        EDGE_CODE,
                        t.span,
                        format!("{}: the service graph has a cycle through {}", g.decl, t.name),
                    ));
                }
                let mut start = 0i64;
                for d in &t.deps {
                    let Some(&dt) = by_name.get(d.as_str()) else {
                        return Err(diagnostic(
                            EDGE_CODE,
                            t.span,
                            format!("{}: {} reads undeclared service {d}", g.decl, t.name),
                        ));
                    };
                    let end = visit(g, dt, depth + 1, place, lat, bw, by_name, done)?;
                    let pd = &place[d];
                    let pt = &place[&t.name];
                    let xfer = if pd != pt {
                        let k = (pd.clone(), pt.clone());
                        let b = bw.get(&k).copied().unwrap_or(0);
                        if b == 0 {
                            return Err(diagnostic(
                                EDGE_CODE,
                                t.span,
                                format!(
                                    "{}: no path {pd}→{pt} for the input of {}",
                                    g.decl, t.name
                                ),
                            ));
                        }
                        lat[&k] + (dt.out_bytes + b - 1) / b
                    } else {
                        0
                    };
                    start = start.max(end + xfer);
                }
                let speed = g.node(&place[&t.name]).map_or(1, |n| n.speed);
                let v = start + (t.ops + speed - 1) / speed;
                done.insert(t.name.clone(), v);
                Ok(v)
            }

            for t in &self.tasks {
                visit(self, t, 0, place, &lat, &bw, &by_name, &mut done)?;
            }
            Ok(done)
        }

        fn feasible(
            &self,
            place: &BTreeMap<String, String>,
            unpinned: &str,
        ) -> Result<(), String> {
            let mut load: DetHashMap<&str, i64> = det_map();
            for t in &self.tasks {
                let Some(n) = place.get(&t.name) else {
                    return Err(format!("edge: {}: {} unplaced", self.decl, t.name));
                };
                if let Some(p) = self.pins.get(&t.name)
                    && p != n
                    && t.name != unpinned
                {
                    return Err(format!(
                        "edge: {}: {} pinned to {p}, placed on {n}",
                        self.decl, t.name
                    ));
                }
                *load.entry(n.as_str()).or_insert(0) += t.ops;
            }
            for (n, l) in load {
                let cap = self.node(n).map_or(0, |x| x.capacity);
                if l > cap {
                    return Err(format!(
                        "edge: {}: node {n} overloaded ({l} > {cap})",
                        self.decl
                    ));
                }
            }
            let lat = self.latencies(place).map_err(|e| e.to_string())?;
            for (t, &bound) in &self.qos {
                let actual = lat.get(t).copied().unwrap_or(0);
                if actual > bound {
                    return Err(format!(
                        "edge: {}: {t} completes at {actual}µs, QoS bound {bound}µs",
                        self.decl
                    ));
                }
            }
            Ok(())
        }

        fn energy(&self, place: &BTreeMap<String, String>) -> i64 {
            let mut e = 0i64;
            for t in &self.tasks {
                if let Some(n) = self.node(&place[&t.name]) {
                    e += ((t.ops + n.speed - 1) / n.speed) * n.mw;
                }
            }
            e
        }

        fn place(&self, minimize: bool) -> Result<(BTreeMap<String, String>, i64), CoreDiagnostic> {
            if self.tasks.len() > 12 {
                return Err(diagnostic(
                    EDGE_CODE,
                    self.span,
                    format!(
                        "{}: exact placement is limited to 12 services, the program has {}",
                        self.decl,
                        self.tasks.len()
                    ),
                ));
            }
            let mut nodes = self.nodes.clone();
            let tier_rank = |tier: &str| match tier {
                "Device" | "device" => 0,
                "Fog" | "fog" => 1,
                "Cloud" | "cloud" => 2,
                _ => 3,
            };
            nodes.sort_by_key(|n| tier_rank(&n.tier));

            let mut cur: BTreeMap<String, String> = BTreeMap::new();
            let mut load: DetHashMap<String, i64> = det_map();
            let mut best: Option<(BTreeMap<String, String>, i64)> = None;

            fn rec(
                g: &EdgeProgram,
                nodes: &[EdgeNode],
                i: usize,
                minimize: bool,
                cur: &mut BTreeMap<String, String>,
                load: &mut DetHashMap<String, i64>,
                best: &mut Option<(BTreeMap<String, String>, i64)>,
            ) -> bool {
                if i == g.tasks.len() {
                    if g.feasible(cur, "").is_err() {
                        return false;
                    }
                    let e = g.energy(cur);
                    if best.as_ref().is_none_or(|(_, be)| e < *be) {
                        *best = Some((cur.clone(), e));
                    }
                    return !minimize;
                }
                let t = &g.tasks[i];
                for n in nodes {
                    if let Some(p) = g.pins.get(&t.name)
                        && p != &n.name
                    {
                        continue;
                    }
                    let l = load.get(&n.name).copied().unwrap_or(0);
                    if l + t.ops > n.capacity {
                        continue;
                    }
                    cur.insert(t.name.clone(), n.name.clone());
                    load.insert(n.name.clone(), l + t.ops);
                    let stop = rec(g, nodes, i + 1, minimize, cur, load, best);
                    load.insert(n.name.clone(), l);
                    cur.remove(&t.name);
                    if stop {
                        return true;
                    }
                }
                false
            }

            rec(self, &nodes, 0, minimize, &mut cur, &mut load, &mut best);
            match best {
                Some((p, e)) => {
                    if let Err(err) = self.feasible(&p, "") {
                        return Err(diagnostic(
                            EDGE_CODE,
                            self.span,
                            format!("{}: the placement is infeasible: {err}", self.decl),
                        ));
                    }
                    Ok((p, e))
                }
                None => Err(diagnostic(
                    EDGE_CODE,
                    self.span,
                    format!(
                        "{}: no placement satisfies the capacities, pins and deadlines",
                        self.decl
                    ),
                )),
            }
        }

        fn tiers(&self, place: &BTreeMap<String, String>) -> BTreeMap<String, Vec<String>> {
            let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (t, n) in place {
                let tier = self.node(n).map_or_else(String::new, |x| x.tier.clone());
                out.entry(tier).or_default().push(t.clone());
            }
            for xs in out.values_mut() {
                xs.sort();
            }
            out
        }

        fn failover(
            &self,
            place: &BTreeMap<String, String>,
        ) -> Result<FailoverMaps, CoreDiagnostic> {
            let (lat, _) = self.paths();
            let mut standby = BTreeMap::new();
            let mut bound = BTreeMap::new();
            for t in &self.shadows {
                let Some(primary) = place.get(t) else {
                    return Err(diagnostic(
                        EDGE_CODE,
                        self.span,
                        format!("{}: shadowed {t} is unplaced", self.decl),
                    ));
                };
                let mut found = false;
                for n in &self.nodes {
                    if &n.name == primary {
                        continue;
                    }
                    let mut trial = place.clone();
                    trial.insert(t.clone(), n.name.clone());
                    if self.feasible(&trial, t).is_ok() {
                        standby.insert(t.clone(), n.name.clone());
                        bound.insert(t.clone(), lat[&(primary.clone(), n.name.clone())]);
                        found = true;
                        break;
                    }
                }
                if !found {
                    let sp = self.task(t).map_or(self.span, |x| x.span);
                    return Err(diagnostic(
                        EDGE_CODE,
                        sp,
                        format!(
                            "{}: no standby node for {t} keeps every deadline when {primary} fails",
                            self.decl
                        ),
                    ));
                }
            }
            Ok((standby, bound))
        }

        fn check_replicas(&self) -> Result<BTreeMap<String, i64>, CoreDiagnostic> {
            let mut synced: BTreeMap<String, i64> = BTreeMap::new();
            let mut committed: BTreeMap<String, i64> = BTreeMap::new();
            for e in &self.history {
                match e.kind.as_str() {
                    "Sync" => {
                        let prev = synced.get(&e.task).copied().unwrap_or(0);
                        if e.seq != prev + 1 {
                            return Err(diagnostic(
                                EDGE_CODE,
                                e.span,
                                format!(
                                    "{}: the shadow of {} syncs write {} after {prev}",
                                    self.decl, e.task, e.seq
                                ),
                            ));
                        }
                        synced.insert(e.task.clone(), e.seq);
                    }
                    "Commit" => {
                        let cur_sync = synced.get(&e.task).copied().unwrap_or(0);
                        if e.seq > cur_sync {
                            return Err(diagnostic(
                                EDGE_CODE,
                                e.span,
                                format!(
                                    "{}: {} commits write {} before its shadow has it",
                                    self.decl, e.task, e.seq
                                ),
                            ));
                        }
                        let c = committed.entry(e.task.clone()).or_insert(0);
                        *c = (*c).max(e.seq);
                    }
                    "Failover" => {
                        let cur_sync = synced.get(&e.task).copied().unwrap_or(0);
                        let cur_comm = committed.get(&e.task).copied().unwrap_or(0);
                        if cur_sync < cur_comm {
                            return Err(diagnostic(
                                EDGE_CODE,
                                e.span,
                                format!(
                                    "{}: the failover of {} would lose committed writes",
                                    self.decl, e.task
                                ),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            Ok(synced)
        }
    }

    fn placements(view: &DomainView) -> Result<Vec<EdgeProgram>, CoreDiagnostic> {
        let gs: Vec<_> = extract_edge(view)?
            .into_iter()
            .filter(|g| !g.nodes.is_empty())
            .collect();
        for g in &gs {
            g.check_topology()?;
        }
        Ok(gs)
    }

    fn run_topology_typecheck(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                (
                    "result",
                    cbor_map([
                        ("nodes", CborValue::Uint(g.nodes.len() as u64)),
                        ("links", CborValue::Uint((g.links.len() / 2) as u64)),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_qos_solve(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in gs {
            let (place, _) = g.place(false)?;
            let lat = g.latencies(&place)?;
            let res_json = serde_json::json!({
                "placement": place,
                "latency_us": lat,
            });
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl.clone())),
                ("result", json_to_cbor(&res_json)),
            ]));
            fields.insert(g.decl, res_json);
        }
        Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
    }

    fn run_edge_place(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (place, _) = g.place(false)?;
            let tiers = g.tiers(&place);
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                ("result", serde_to_cbor(&tiers)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_failover_plan(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (place, _) = g.place(false)?;
            let (standby, bound) = g.failover(&place)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                (
                    "result",
                    cbor_map([
                        ("standby", serde_to_cbor(&standby)),
                        ("failover_us", serde_to_cbor(&bound)),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_shadow_replica_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs: Vec<_> = extract_edge(view)?
            .into_iter()
            .filter(|g| !g.history.is_empty())
            .collect();
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let synced = g.check_replicas()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                ("result", serde_to_cbor(&synced)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_energy_place(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (place, e) = g.place(true)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                (
                    "result",
                    cbor_map([("placement", serde_to_cbor(&place)), ("energy", cbor_i64(e))]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_placement_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = placements(view)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in gs {
            let (place, _) = g.place(true)?;
            let lat = g.latencies(&place)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl)),
                ("result", serde_to_cbor(&lat)),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn placement_text(
        what: &str,
        g: &EdgeProgram,
        place: &BTreeMap<String, String>,
        extra: impl Fn(&str) -> String,
    ) -> Vec<u8> {
        let mut out = format!("# {what} of {}\n", g.decl);
        for t in &g.tasks {
            let node = place.get(&t.name).map(String::as_str).unwrap_or("");
            out.push_str(&format!("{} {node}{}\n", t.name, extra(&t.name)));
        }
        out.into_bytes()
    }

    fn emit_edge_placement(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = placements(view)?;
        require_single("edge-placement", "std::edge topology", gs.len())?;
        let g = &gs[0];
        let (place, _) = g.place(false)?;
        let tiers = g.tiers(&place);
        Ok(placement_text("placement", g, &place, |s| {
            for (tier, ss) in &tiers {
                if ss.iter().any(|x| x == s) {
                    return format!(" {tier}");
                }
            }
            String::new()
        }))
    }

    fn emit_energy_placement(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = placements(view)?;
        require_single("energy-placement", "std::edge topology", gs.len())?;
        let g = &gs[0];
        let (place, e) = g.place(true)?;
        let mut out = placement_text("energy-optimal placement", g, &place, |_| String::new());
        out.extend_from_slice(format!("# energy {e}\n").as_bytes());
        Ok(out)
    }

    fn emit_failover_plan(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = placements(view)?;
        require_single("failover-plan", "std::edge topology", gs.len())?;
        let g = &gs[0];
        let (place, _) = g.place(false)?;
        let (standby, bound) = g.failover(&place)?;
        Ok(placement_text("failover plan", g, &place, |s| {
            if let Some(n) = standby.get(s) {
                format!(" standby {n} within {} us", bound[s])
            } else {
                String::new()
            }
        }))
    }
}

// ===========================================================================
// 3. Proof Engineering Domain (`internal/domains/proof`)
// ===========================================================================

mod proof_domain {
    use super::*;
    use hi_core::TacticProver;
    use hi_kernel::proofcheck::{ProofEnv, decl_context, theorem_goal};
    use hi_kernel::{KEnv, ReplayOnlyHooks, verify_certificate};
    use hi_syntax::Tactic;
    use rayon::prelude::*;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::proof",
        subject: "theorem or proof obligation",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "proof-state-serialize",
                class: DomainClass::Artifact,
                run: run_proof_state_serialize,
            },
            DomainPassSpec {
                name: "mcts-proof-search",
                class: DomainClass::Report,
                run: run_mcts_proof_search,
            },
            DomainPassSpec {
                name: "tactic-policy-verify",
                class: DomainClass::Check,
                run: run_tactic_policy_verify,
            },
            DomainPassSpec {
                name: "proof-replay-verify",
                class: DomainClass::Check,
                run: run_proof_replay_verify,
            },
            DomainPassSpec {
                name: "failed-attempt-reuse",
                class: DomainClass::Report,
                run: run_failed_attempt_reuse,
            },
            DomainPassSpec {
                name: "declaration-artifact-export",
                class: DomainClass::Artifact,
                run: run_declaration_artifact_export,
            },
            DomainPassSpec {
                name: "proof-atom-index",
                class: DomainClass::Report,
                run: run_proof_atom_index,
            },
            DomainPassSpec {
                name: "axiom-taint-track",
                class: DomainClass::Check,
                run: run_axiom_taint_track,
            },
            DomainPassSpec {
                name: "external-kernel-check",
                class: DomainClass::Check,
                run: run_external_kernel_check,
            },
            DomainPassSpec {
                name: "zk-cert-check",
                class: DomainClass::Check,
                run: run_zk_cert_check,
            },
            DomainPassSpec {
                name: "proof-compress-verify",
                class: DomainClass::Report,
                run: run_proof_compress_verify,
            },
            DomainPassSpec {
                name: "provenance-safe-reuse",
                class: DomainClass::Report,
                run: run_provenance_safe_reuse,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "proof-state",
                emit: emit_proof_state,
            },
            DomainEmitterSpec {
                name: "proof-atoms",
                emit: emit_proof_atoms,
            },
        ],
    };

    pub const PROOF_CODE: &str = "domain-proof";
    const BOUNDARY: &str = "certifies that the kernel's checker accepts the refutation of this goal under these hypotheses; not the program's behaviour beyond the statement";
    const SEARCH_BUDGET: usize = 48;
    const MAX_DEPTH: usize = 3;

    #[derive(Clone)]
    pub struct TacticStep {
        pub name: String,
        pub args: Vec<String>,
    }

    #[derive(Clone)]
    pub struct Script {
        pub text: String,
        pub tactics: Vec<TacticStep>,
    }

    impl Script {
        pub fn render(&self) -> String {
            render_tactics(&self.tactics)
        }
    }

    pub fn render_tactics(ts: &[TacticStep]) -> String {
        ts.iter()
            .map(|t| {
                if t.args.is_empty() {
                    t.name.clone()
                } else {
                    format!("{} {}", t.name, t.args.join(" "))
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    pub fn parse_script(text: &str) -> Result<Script, String> {
        let mut tactics = Vec::new();
        for part in text.split(';') {
            let fs: Vec<&str> = part.split_whitespace().collect();
            if fs.is_empty() {
                continue;
            }
            tactics.push(TacticStep {
                name: fs[0].to_string(),
                args: fs[1..].iter().map(|s| (*s).to_string()).collect(),
            });
        }
        if tactics.is_empty() {
            return Err("empty tactic script".to_string());
        }
        Ok(Script {
            text: text.to_string(),
            tactics,
        })
    }

    pub fn render_proof(p: &Proof) -> String {
        fn walk(p: &Proof, b: &mut String) {
            b.push_str(&p.kind.to_string());
            if !p.tactic.is_empty() {
                b.push(' ');
                b.push_str(&p.tactic);
            }
            if !p.formula.is_empty() {
                b.push_str(" [");
                b.push_str(&p.formula);
                b.push(']');
            }
            if let Some(cert) = p.cert.as_deref() {
                let h = cert.content_hash().to_string();
                let prefix = &h[..h.len().min(16)];
                b.push_str(" #");
                b.push_str(prefix);
            }
            if !p.args.is_empty() {
                b.push_str(" (");
                for (i, a) in p.args.iter().enumerate() {
                    if i > 0 {
                        b.push_str(", ");
                    }
                    walk(a, b);
                }
                b.push(')');
            }
        }
        let mut b = String::new();
        walk(p, &mut b);
        b
    }

    pub fn proof_size(p: &Proof) -> usize {
        1 + p.args.iter().map(proof_size).sum::<usize>()
    }

    /// Lightweight wrapper around `hi_kernel::KEnv` + `ProofEnv` + `hi_core::TacticProver`.
    pub struct ProofKernel<'a> {
        md: &'a ModuleData,
        kenv: KEnv<'a>,
    }

    impl<'a> ProofKernel<'a> {
        pub fn new(md: &'a ModuleData) -> Self {
            let mut proved: DetHashMap<String, Vec<Obligation>> = det_map();
            for o in &md.obligations {
                if o.discharged {
                    proved.entry(o.goal.clone()).or_default().push(o.clone());
                }
            }
            let kenv = KEnv::build(md, proved, &ReplayOnlyHooks);
            Self { md, kenv }
        }

        fn find_theorem(&self, name: &str) -> Result<(&'a Decl, usize), String> {
            for (i, d) in self.md.decls.iter().enumerate() {
                if d.name == name && (d.kind == "theorem" || d.kind == "lemma") {
                    return Ok((d, i));
                }
            }
            Err(format!("core: {name} is not a theorem of the module"))
        }

        pub fn statement(&self, name: &str) -> Result<Option<(String, Vec<String>)>, String> {
            let (d, _) = self.find_theorem(name)?;
            let Some(f) = theorem_goal(d) else {
                return Ok(None);
            };
            Ok(Some((f.to_string(), decl_context(d).hyps)))
        }

        pub fn prove(&self, name: &str, script: &[TacticStep]) -> Result<Proof, String> {
            let (d, idx) = self.find_theorem(name)?;
            let Some(goal) = theorem_goal(d) else {
                return Err(format!("core: the statement of {name} is not a proposition"));
            };
            let tactics: Vec<Tactic> = script
                .iter()
                .map(|t| Tactic {
                    name: t.name.clone(),
                    args: t.args.clone(),
                    terms: Vec::new(),
                    span: d.span,
                })
                .collect();
            let mut tp = TacticProver::new(&self.kenv, idx, self.md.source);
            let mut proof = tp
                .prove(&goal, &decl_context(d), &tactics)
                .map_err(|e| e.to_string())?;
            proof.goal = goal.to_string();
            let mut candidate = d.clone();
            candidate.proof = Some(Box::new(proof.clone()));
            ProofEnv::with_limit(&self.kenv, idx)
                .check_theorem(&candidate)
                .map_err(|e| e.to_string())?;
            Ok(proof)
        }

        pub fn check(&self, name: &str) -> Result<(), String> {
            let (d, _) = self.find_theorem(name)?;
            ProofEnv::new(&self.kenv)
                .check_theorem(d)
                .map_err(|e| e.to_string())
        }

        pub fn vacuous(&self, name: &str) -> Result<bool, String> {
            let (d, _) = self.find_theorem(name)?;
            let c = decl_context(d);
            if c.hyps.is_empty() {
                return Ok(false);
            }
            Ok(hi_core::certify("false", &c.hyps, &c.ints, Hash::ZERO).is_ok())
        }
    }

    pub struct Theorem<'a> {
        pub decl: &'a Decl,
        pub statement: String,
        pub hyps: Vec<String>,
        pub local: bool,
        pub type_deps: Vec<String>,
        pub proof_deps: Vec<String>,
        pub certificates: Vec<String>,
        pub proposed: Vec<Script>,
        pub failed: Vec<Script>,
    }

    pub struct Library<'a> {
        pub module: String,
        pub data: &'a ModuleData,
        pub theorems: Vec<Theorem<'a>>,
        pub prover: ProofKernel<'a>,
    }

    fn applied_names(s: &str) -> Vec<String> {
        let chars: Vec<char> = s.chars().collect();
        let is_id = |c: char| c == '_' || c == '\'' || c.is_ascii_alphanumeric();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if !is_id(chars[i]) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < chars.len()
                && (is_id(chars[j])
                    || (chars[j] == ':' && j + 1 < chars.len() && chars[j + 1] == ':')
                    || (chars[j] == ':' && j > 0 && chars[j - 1] == ':'))
            {
                j += 1;
            }
            if j < chars.len() && chars[j] == '(' {
                out.push(chars[i..j].iter().collect());
            }
            i = j + 1;
        }
        out
    }

    fn globals_of_theorem(view: &DomainView, d: &Decl) -> Vec<String> {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        fn walk_ty(t: &Term, dname: &str, view: &DomainView, seen: &mut BTreeSet<String>) {
            if t.kind == TermKind::Var && t.name != dname && view.decl(&t.name).is_some() {
                seen.insert(t.name.clone());
            }
            if let Some(ref f) = t.formula {
                for fname in applied_names(&f.to_string()) {
                    if view.decl(&fname).is_some() {
                        seen.insert(fname);
                    }
                }
            }
            for a in &t.args {
                walk_ty(a, dname, view, seen);
            }
            for b in &t.binds {
                if let Some(bt) = b.ty.as_deref() {
                    walk_ty(bt, dname, view, seen);
                }
            }
        }
        if let Some(res) = d.result.as_deref() {
            walk_ty(res, &d.name, view, &mut seen);
        }
        for p in &d.params {
            if let Some(pt) = p.ty.as_deref() {
                walk_ty(pt, &d.name, view, &mut seen);
            }
        }
        seen.into_iter().collect()
    }

    fn collect_proof_deps(p: &Proof, proof_deps: &mut Vec<String>, certs: &mut Vec<String>) {
        if p.kind == ProofKind::Rewrite
            && !p.formula.is_empty()
            && (p.tactic == "unfold" || p.tactic == "law")
            && !proof_deps.iter().any(|x| x == &p.formula)
        {
            proof_deps.push(p.formula.clone());
        }
        if p.kind == ProofKind::Smt
            && let Some(c) = p.cert.as_deref()
        {
            certs.push(c.content_hash().to_string());
        }
        for a in &p.args {
            collect_proof_deps(a, proof_deps, certs);
        }
        proof_deps.sort();
    }

    pub fn extract_library(view: &DomainView) -> Result<Option<Library<'_>>, DomainError> {
        let mut theorems = Vec::new();
        for d in &view.data.decls {
            if (d.kind != "theorem" && d.kind != "lemma") || d.proof.is_none() {
                continue;
            }
            let mut proof_deps = Vec::new();
            let mut certificates = Vec::new();
            if let Some(p) = d.proof.as_deref() {
                collect_proof_deps(p, &mut proof_deps, &mut certificates);
            }
            let mut proposed = Vec::new();
            let mut failed = Vec::new();
            for (attr, into) in [("propose", &mut proposed), ("failed", &mut failed)] {
                for args in attr_each(d, attr) {
                    let Some(text) = args.first() else {
                        continue;
                    };
                    let sc = parse_script(text).map_err(|e| {
                        diagnostic(PROOF_CODE, d.span, format!("@[{attr}({text:?})]: {e}"))
                    })?;
                    into.push(sc);
                }
            }
            theorems.push(Theorem {
                decl: d,
                statement: String::new(),
                hyps: Vec::new(),
                local: !d.name.contains("::"),
                type_deps: globals_of_theorem(view, d),
                proof_deps,
                certificates,
                proposed,
                failed,
            });
        }
        if theorems.is_empty() && view.data.obligations.is_empty() {
            return Ok(None);
        }
        let prover = ProofKernel::new(&view.data);
        for t in &mut theorems {
            match prover.statement(&t.decl.name).map_err(DomainError::Message)? {
                Some((goal, hyps)) => {
                    t.statement = goal;
                    t.hyps = hyps;
                }
                None => {
                    t.statement = t
                        .decl
                        .result
                        .as_deref()
                        .map_or_else(String::new, ToString::to_string);
                }
            }
        }
        Ok(Some(Library {
            module: view.module.clone(),
            data: &view.data,
            theorems,
            prover,
        }))
    }

    #[derive(Serialize)]
    struct ProofState {
        kind: String,
        name: String,
        hypotheses: Vec<String>,
        goal: String,
        #[serde(skip_serializing_if = "String::is_empty")]
        certificate: String,
    }

    #[derive(Serialize)]
    struct Attempt {
        script: String,
        proved: bool,
        #[serde(skip_serializing_if = "String::is_empty")]
        diagnostic: String,
    }

    #[derive(Serialize)]
    #[derive(Clone)]
    struct SearchResult {
        script: String,
        kernel_calls: usize,
        avoided: usize,
        proof_size: usize,
        recorded_size: usize,
    }

    struct CachedProofSearch(BTreeMap<String, SearchResult>);

    #[derive(Serialize)]
    struct Atom {
        name: String,
        kind: String,
        statement: String,
        hypotheses: Vec<String>,
        proof: String,
        type_deps: Vec<String>,
        proof_deps: Vec<String>,
        certificates: Vec<String>,
        status: String,
        env: String,
        hash: String,
    }

    impl Atom {
        fn digest(&self) -> Hash {
            let v = cbor_map([
                ("name", CborValue::Text(self.name.clone())),
                ("kind", CborValue::Text(self.kind.clone())),
                ("statement", CborValue::Text(self.statement.clone())),
                ("hypotheses", cbor_str_vec(&self.hypotheses)),
                ("proof", CborValue::Text(self.proof.clone())),
                ("type_deps", cbor_str_vec(&self.type_deps)),
                ("proof_deps", cbor_str_vec(&self.proof_deps)),
                ("certificates", cbor_str_vec(&self.certificates)),
                ("status", CborValue::Text(self.status.clone())),
                ("env", CborValue::Text(self.env.clone())),
            ]);
            hash_cbor_map(&v)
        }
    }

    struct CertBoundary {
        obligation: String,
        goal: String,
        checker: String,
        boundary: &'static str,
    }

    struct Compression {
        script: String,
        before: usize,
        after: usize,
        compressed: bool,
    }

    struct MctsNode {
        script: Vec<TacticStep>,
        children: Vec<usize>,
        visits: usize,
        value: f64,
        expanded: bool,
        closed: bool,
    }

    impl<'a> Library<'a> {
        fn obligation_diag(o: &Obligation, msg: impl fmt::Display) -> CoreDiagnostic {
            diagnostic(
                PROOF_CODE,
                o.span,
                format!("obligation {} ({}, {}): {msg}", o.id, o.kind, o.goal),
            )
        }

        fn certificates(&self) -> DetHashMap<Hash, &'a Certificate> {
            self.data
                .certificates
                .iter()
                .map(|c| (c.content_hash(), c))
                .collect()
        }

        fn verify_obligations(&self) -> Result<(), CoreDiagnostic> {
            let certs = self.certificates();
            for o in &self.data.obligations {
                let Some(&c) = certs.get(&o.cert_hash) else {
                    return Err(Self::obligation_diag(o, "no certificate discharges it"));
                };
                if !o.discharged {
                    return Err(Self::obligation_diag(o, "no certificate discharges it"));
                }
                if let Err(e) = verify_certificate(c, &o.goal, &o.assumptions) {
                    return Err(Self::obligation_diag(o, e));
                }
            }
            Ok(())
        }

        fn states(&self) -> Vec<ProofState> {
            let mut out = Vec::new();
            for o in &self.data.obligations {
                out.push(ProofState {
                    kind: "obligation".to_string(),
                    name: format!("{}:{}", o.id, o.kind),
                    hypotheses: o.assumptions.clone(),
                    goal: o.goal.clone(),
                    certificate: o.cert_hash.to_string(),
                });
            }
            for t in &self.theorems {
                if t.local {
                    out.push(ProofState {
                        kind: t.decl.kind.clone(),
                        name: t.decl.name.clone(),
                        hypotheses: t.hyps.clone(),
                        goal: t.statement.clone(),
                        certificate: String::new(),
                    });
                }
            }
            out
        }

        fn check_states(&self, states: &[ProofState]) -> Result<(), String> {
            let certs: DetHashMap<String, &Certificate> = self
                .data
                .certificates
                .iter()
                .map(|c| (c.content_hash().to_string(), c))
                .collect();
            for s in states {
                if s.kind == "obligation" {
                    let Some(&c) = certs.get(&s.certificate) else {
                        return Err(format!(
                            "proof: obligation {}: no certificate {} in the module",
                            s.name, s.certificate
                        ));
                    };
                    verify_certificate(c, &s.goal, &s.hypotheses)
                        .map_err(|e| format!("proof: obligation {}: {e}", s.name))?;
                    continue;
                }
                if let Some((goal, _)) = self.prover.statement(&s.name)?
                    && goal != s.goal
                {
                    return Err(format!(
                        "proof: {}: serialized goal {}, the kernel's is {goal}",
                        s.name, s.goal
                    ));
                }
            }
            Ok(())
        }

        fn attempt(&self, name: &str, tactics: &[TacticStep]) -> (Attempt, Option<Proof>) {
            match self.prover.prove(name, tactics) {
                Ok(p) => (
                    Attempt {
                        script: render_tactics(tactics),
                        proved: true,
                        diagnostic: String::new(),
                    },
                    Some(p),
                ),
                Err(e) => (
                    Attempt {
                        script: render_tactics(tactics),
                        proved: false,
                        diagnostic: e,
                    },
                    None,
                ),
            }
        }

        fn check_proposals(&self) -> Result<Option<BTreeMap<String, Vec<String>>>, CoreDiagnostic> {
            let mut out = BTreeMap::new();
            for t in &self.theorems {
                if t.proposed.is_empty() {
                    continue;
                }
                let mut admitted = Vec::with_capacity(t.proposed.len());
                for s in &t.proposed {
                    let (a, _) = self.attempt(&t.decl.name, &s.tactics);
                    if !a.proved {
                        return Err(diagnostic(
                            PROOF_CODE,
                            t.decl.span,
                            format!(
                                "{}: the proposed script {:?} is not admitted: {}",
                                t.decl.name, s.text, a.diagnostic
                            ),
                        ));
                    }
                    admitted.push(s.render());
                }
                out.insert(t.decl.name.clone(), admitted);
            }
            if out.is_empty() {
                Ok(None)
            } else {
                Ok(Some(out))
            }
        }

        fn failed_attempts(&self) -> BTreeMap<String, Vec<Attempt>> {
            let mut out: BTreeMap<String, Vec<Attempt>> = BTreeMap::new();
            for t in &self.theorems {
                for s in &t.failed {
                    let (a, _) = self.attempt(&t.decl.name, &s.tactics);
                    out.entry(t.decl.name.clone()).or_default().push(a);
                }
            }
            out
        }

        fn actions(&self, t: &Theorem<'_>) -> Vec<TacticStep> {
            let mut acts = vec![
                TacticStep {
                    name: "omega".to_string(),
                    args: Vec::new(),
                },
                TacticStep {
                    name: "simp".to_string(),
                    args: Vec::new(),
                },
                TacticStep {
                    name: "refl".to_string(),
                    args: Vec::new(),
                },
                TacticStep {
                    name: "assumption".to_string(),
                    args: Vec::new(),
                },
            ];
            for p in &t.decl.params {
                if p.mult == Mult::Erased {
                    continue;
                }
                if let Some(ty) = p.ty.as_deref()
                    && ty.kind == TermKind::Con
                    && (ty.name == "Nat"
                        || self
                            .data
                            .decls
                            .iter()
                            .any(|d| d.name == ty.name && d.kind == "data"))
                {
                    acts.push(TacticStep {
                        name: "induction".to_string(),
                        args: vec![p.name.clone()],
                    });
                }
            }
            for f in &t.type_deps {
                if self
                    .data
                    .decls
                    .iter()
                    .any(|d| d.name == *f && d.kind == "fn" && d.body.is_some())
                {
                    acts.push(TacticStep {
                        name: "unfold".to_string(),
                        args: vec![f.clone()],
                    });
                }
            }
            let mut laws = 0usize;
            for o in &self.theorems {
                if std::ptr::eq(o.decl, t.decl) {
                    break;
                }
                if o.local && o.hyps.is_empty() && laws < 6 {
                    acts.push(TacticStep {
                        name: "simp".to_string(),
                        args: vec![o.decl.name.clone()],
                    });
                    laws += 1;
                }
            }
            acts
        }

        fn search(&self) -> BTreeMap<String, SearchResult> {
            let results: Vec<(String, SearchResult)> = self
                .theorems
                .par_iter()
                .filter_map(|t| {
                    let recorded_proof = t.decl.proof.as_deref()?;
                    if !t.local || t.statement.is_empty() || recorded_proof.kind == ProofKind::Exact
                    {
                        return None;
                    }
                    let avoid: DetHashSet<String> = t.failed.iter().map(Script::render).collect();
                    let actions = self.actions(t);
                    let mut nodes = vec![MctsNode {
                        script: Vec::new(),
                        children: Vec::new(),
                        visits: 0,
                        value: 0.0,
                        expanded: false,
                        closed: false,
                    }];
                    let mut res = SearchResult {
                        script: String::new(),
                        kernel_calls: 0,
                        avoided: 0,
                        proof_size: 0,
                        recorded_size: proof_size(recorded_proof),
                    };

                    while res.kernel_calls < SEARCH_BUDGET && res.script.is_empty() {
                        let mut path = vec![0usize];
                        let mut cur = 0usize;
                        while nodes[cur].expanded && !nodes[cur].children.is_empty() {
                            let parent_visits = nodes[cur].visits;
                            let mut best_child = None;
                            let mut best_score = f64::NEG_INFINITY;
                            for &ci in &nodes[cur].children {
                                let c = &nodes[ci];
                                if c.closed && c.value < 1.0 {
                                    continue;
                                }
                                let score = if c.visits == 0 {
                                    f64::INFINITY
                                } else {
                                    c.value / (c.visits as f64)
                                        + std::f64::consts::SQRT_2
                                            * (((parent_visits + 1) as f64).ln()
                                                / (c.visits as f64))
                                                .sqrt()
                                };
                                if score > best_score {
                                    best_score = score;
                                    best_child = Some(ci);
                                }
                            }
                            if let Some(ci) = best_child {
                                cur = ci;
                                path.push(cur);
                            } else {
                                nodes[cur].closed = true;
                                break;
                            }
                        }

                        if nodes[cur].closed || nodes[cur].script.len() >= MAX_DEPTH {
                            nodes[cur].closed = true;
                            for &ni in &path {
                                nodes[ni].visits += 1;
                            }
                            if all_closed(&mut nodes, 0) {
                                break;
                            }
                            continue;
                        }

                        nodes[cur].expanded = true;
                        let base_script = nodes[cur].script.clone();
                        let mut reward = 0.0f64;
                        for a in &actions {
                            if res.kernel_calls >= SEARCH_BUDGET {
                                break;
                            }
                            if base_script
                                .iter()
                                .any(|prev| prev.name == a.name && prev.args == a.args)
                            {
                                continue;
                            }
                            let mut s = base_script.clone();
                            s.push(a.clone());
                            let key = render_tactics(&s);
                            if avoid.contains(&key) {
                                res.avoided += 1;
                                continue;
                            }
                            let ci = nodes.len();
                            nodes.push(MctsNode {
                                script: s.clone(),
                                children: Vec::new(),
                                visits: 0,
                                value: 0.0,
                                expanded: false,
                                closed: false,
                            });
                            nodes[cur].children.push(ci);
                            res.kernel_calls += 1;
                            let (att, proof_opt) = self.attempt(&t.decl.name, &s);
                            if att.proved {
                                res.script = key;
                                res.proof_size = proof_opt.as_ref().map_or(0, proof_size);
                                nodes[ci].closed = true;
                                nodes[ci].value = 1.0;
                                nodes[ci].visits = 1;
                                reward = 1.0;
                                break;
                            } else if att.diagnostic.contains("reduces to")
                                || att.diagnostic.contains("leaves")
                            {
                                nodes[ci].value = 0.5;
                                nodes[ci].visits = 1;
                                reward = reward.max(0.5);
                            } else {
                                nodes[ci].closed = true;
                                nodes[ci].visits = 1;
                            }
                        }
                        if nodes[cur].children.is_empty() {
                            nodes[cur].closed = true;
                        }
                        for &ni in &path {
                            nodes[ni].visits += 1;
                            nodes[ni].value += reward;
                        }
                        if all_closed(&mut nodes, 0) {
                            break;
                        }
                    }
                    Some((t.decl.name.clone(), res))
                })
                .collect();
            results.into_iter().collect()
        }

        fn cached_search(
            &self,
            view: &DomainView,
        ) -> Result<std::sync::Arc<CachedProofSearch>, DomainError> {
            view.get_or_try_init_cached(|| Ok(CachedProofSearch(self.search())))
        }

        fn taint(&self) -> Result<BTreeMap<String, &'static str>, String> {
            let mut out: BTreeMap<String, &'static str> = BTreeMap::new();
            for t in &self.theorems {
                let vac = self.prover.vacuous(&t.decl.name)?;
                let status = if vac {
                    "vacuous"
                } else if !t.local {
                    "imported"
                } else if !t.hyps.is_empty() {
                    "conditional"
                } else {
                    "proved"
                };
                out.insert(t.decl.name.clone(), status);
            }
            let mut changed = true;
            while changed {
                changed = false;
                for t in &self.theorems {
                    if out.get(&t.decl.name).copied() == Some("vacuous") {
                        continue;
                    }
                    if t.proof_deps
                        .iter()
                        .any(|d| out.get(d).copied() == Some("vacuous"))
                    {
                        out.insert(t.decl.name.clone(), "vacuous");
                        changed = true;
                    }
                }
            }
            Ok(out)
        }

        fn check_taint(&self) -> Result<BTreeMap<String, &'static str>, DomainError> {
            let taint = self.taint().map_err(DomainError::Message)?;
            for t in &self.theorems {
                if t.local && taint.get(&t.decl.name).copied() == Some("vacuous") {
                    return Err(diagnostic(
                        PROOF_CODE,
                        t.decl.span,
                        format!(
                            "{} holds only vacuously: its hypotheses {} contradict each other (or it cites a theorem whose hypotheses do)",
                            t.decl.name,
                            t.hyps.join(", ")
                        ),
                    )
                    .into());
                }
            }
            Ok(taint)
        }

        fn env_digest(&self, mut names: Vec<String>) -> Hash {
            names.sort();
            names.dedup();
            let mut md = ModuleData {
                module: self.module.clone(),
                ..ModuleData::default()
            };
            for n in names {
                for d in &self.data.decls {
                    if d.name == n {
                        md.decls.push(d.clone());
                    }
                }
            }
            Hash::bytes(&hi_kernel::encode_module_data(&md))
        }

        fn atoms(&self) -> Result<Vec<Atom>, String> {
            let taint = self.taint()?;
            let mut out = Vec::new();
            for t in &self.theorems {
                if !t.local {
                    continue;
                }
                let mut deps = t.type_deps.clone();
                deps.extend(t.proof_deps.iter().cloned());
                let env = self.env_digest(deps).to_string();
                let mut a = Atom {
                    name: t.decl.name.clone(),
                    kind: t.decl.kind.clone(),
                    statement: t.statement.clone(),
                    hypotheses: t.hyps.clone(),
                    proof: t
                        .decl
                        .proof
                        .as_deref()
                        .map_or_else(String::new, render_proof),
                    type_deps: t.type_deps.clone(),
                    proof_deps: t.proof_deps.clone(),
                    certificates: t.certificates.clone(),
                    status: taint.get(&t.decl.name).copied().unwrap_or("proved").to_string(),
                    env,
                    hash: String::new(),
                };
                a.hash = a.digest().to_string();
                out.push(a);
            }
            Ok(out)
        }

        fn verified_atoms(&self) -> Result<Vec<Atom>, String> {
            let atoms = self.atoms()?;
            for a in &atoms {
                if a.digest().to_string() != a.hash {
                    return Err(format!(
                        "proof: atom {}: digest {} is not its content address",
                        a.name, a.hash
                    ));
                }
                self.prover.check(&a.name)?;
            }
            Ok(atoms)
        }

        fn replay(&self) -> Result<CborValue, DomainError> {
            let data = hi_kernel::encode_module_data(self.data);
            let env = Hash::bytes(&data);
            for run in 0..2 {
                let md = hi_kernel::decode_module_data(&data)
                    .map_err(|e| DomainError::Message(e.to_string()))?;
                let again = Hash::bytes(&hi_kernel::encode_module_data(&md));
                if again != env {
                    return Err(DomainError::Message(format!(
                        "proof: run {run}: the module re-encodes to {again}, not {env}"
                    )));
                }
                let p = ProofKernel::new(&md);
                for t in &self.theorems {
                    if let Err(e) = p.check(&t.decl.name) {
                        return Err(diagnostic(
                            PROOF_CODE,
                            t.decl.span,
                            format!("{} does not replay: {e}", t.decl.name),
                        )
                        .into());
                    }
                    if let Some((goal, _)) = p.statement(&t.decl.name).map_err(DomainError::Message)?
                        && goal != t.statement
                    {
                        return Err(diagnostic(
                            PROOF_CODE,
                            t.decl.span,
                            format!(
                                "{} replays to the statement {goal}, not {}",
                                t.decl.name, t.statement
                            ),
                        )
                        .into());
                    }
                }
            }
            self.verify_obligations()?;
            Ok(cbor_map([
                ("env", CborValue::Text(env.to_string())),
                ("theorems", CborValue::Uint(self.theorems.len() as u64)),
                (
                    "obligations",
                    CborValue::Uint(self.data.obligations.len() as u64),
                ),
            ]))
        }

        fn external_check(&self) -> Result<CborValue, DomainError> {
            let data = hi_kernel::encode_module_data(self.data);
            let m = Module::new(IrKind::Core, data);
            hi_kernel::check(&m).map_err(|e| {
                DomainError::Message(format!(
                    "proof: the independent kernel run rejects the module: {e}"
                ))
            })?;
            self.verify_obligations()?;
            Ok(cbor_map([
                ("theorems", CborValue::Uint(self.theorems.len() as u64)),
                (
                    "certificates",
                    CborValue::Uint(self.data.certificates.len() as u64),
                ),
            ]))
        }

        fn check_certs(&self) -> Result<Vec<CertBoundary>, CoreDiagnostic> {
            let certs = self.certificates();
            let mut out = Vec::new();
            for o in &self.data.obligations {
                let Some(&c) = certs.get(&o.cert_hash) else {
                    return Err(Self::obligation_diag(o, "no certificate discharges it"));
                };
                if c.goal != Hash::bytes(o.goal.as_bytes()) {
                    return Err(Self::obligation_diag(
                        o,
                        format!(
                            "its certificate proves the statement with digest {}, not this goal",
                            c.goal
                        ),
                    ));
                }
                if let Err(e) = verify_certificate(c, &o.goal, &o.assumptions) {
                    return Err(Self::obligation_diag(o, e));
                }
                out.push(CertBoundary {
                    obligation: format!("{}:{}", o.id, o.kind),
                    goal: c.goal.to_string(),
                    checker: c.checker.clone(),
                    boundary: BOUNDARY,
                });
            }
            Ok(out)
        }

        fn compress(
            &self,
            found: &BTreeMap<String, SearchResult>,
        ) -> Result<BTreeMap<String, Compression>, String> {
            let mut out = BTreeMap::new();
            for (name, r) in found {
                let mut c = Compression {
                    script: String::new(),
                    before: r.recorded_size,
                    after: r.recorded_size,
                    compressed: false,
                };
                if !r.script.is_empty() && r.proof_size < r.recorded_size {
                    let s = parse_script(&r.script)?;
                    let p = self.prover.prove(name, &s.tactics).map_err(|e| {
                        format!("proof: {name}: the compressed proof does not recheck: {e}")
                    })?;
                    c.script = r.script.clone();
                    c.after = proof_size(&p);
                    c.compressed = true;
                }
                out.insert(name.clone(), c);
            }
            Ok(out)
        }

        fn reuse(&self) -> Result<BTreeMap<String, BTreeMap<String, &'static str>>, String> {
            let taint = self.taint()?;
            let mut out = BTreeMap::new();
            for t in &self.theorems {
                if !t.local {
                    continue;
                }
                let mut deps = BTreeMap::new();
                for d in &t.proof_deps {
                    let status = match taint.get(d).copied() {
                        None => "definition",
                        Some("conditional" | "vacuous") => "assumed",
                        Some(s) => s,
                    };
                    deps.insert(d.clone(), status);
                }
                out.insert(t.decl.name.clone(), deps);
            }
            Ok(out)
        }
    }

    fn all_closed(nodes: &mut [MctsNode], idx: usize) -> bool {
        if !nodes[idx].expanded {
            return nodes[idx].closed;
        }
        let children = nodes[idx].children.clone();
        for c in children {
            if !nodes[c].closed && !all_closed(nodes, c) {
                return false;
            }
        }
        nodes[idx].closed = true;
        true
    }

    fn run_proof_state_serialize(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let states = lib.states();
        lib.check_states(&states).map_err(DomainError::Message)?;
        Ok(Some(DomainOutcome::checked(cbor_map([(
            "states",
            CborValue::Uint(states.len() as u64),
        )]))))
    }

    fn run_mcts_proof_search(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let found = lib.cached_search(view)?;
        let mut fields = BTreeMap::new();
        for (name, r) in &found.0 {
            fields.insert(
                name.clone(),
                serde_json::json!({
                    "script": r.script,
                    "kernel_calls": r.kernel_calls as u64,
                    "avoided": r.avoided as u64,
                    "proof_size": r.proof_size as u64,
                    "recorded_size": r.recorded_size as u64,
                }),
            );
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn run_tactic_policy_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let Some(admitted) = lib.check_proposals()? else {
            return Ok(None);
        };
        Ok(Some(DomainOutcome::checked(serde_to_cbor(&admitted))))
    }

    fn run_proof_replay_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let r = lib.replay()?;
        Ok(Some(DomainOutcome::checked(r)))
    }

    fn run_failed_attempt_reuse(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let attempts = lib.failed_attempts();
        if attempts.is_empty() {
            return Ok(None);
        }
        let mut fields = BTreeMap::new();
        for (name, as_) in &attempts {
            let items: Vec<serde_json::Value> = as_
                .iter()
                .map(|a| {
                    serde_json::json!({
                        "script": a.script,
                        "proved": a.proved,
                        "diagnostic": a.diagnostic,
                    })
                })
                .collect();
            fields.insert(name.clone(), serde_json::Value::Array(items));
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn run_declaration_artifact_export(
        view: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let atoms = lib.verified_atoms().map_err(DomainError::Message)?;
        let hashes: BTreeMap<String, CborValue> = atoms
            .into_iter()
            .map(|a| (a.name, CborValue::Text(a.hash)))
            .collect();
        Ok(Some(DomainOutcome::checked(cbor_str_map(&hashes))))
    }

    fn run_proof_atom_index(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let atoms = lib.atoms().map_err(DomainError::Message)?;
        let mut by_stmt: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut by_dep: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for a in atoms {
            let k = Hash::bytes(a.statement.as_bytes()).to_string();
            by_stmt.entry(k).or_default().push(a.name.clone());
            for d in a.type_deps.into_iter().chain(a.proof_deps) {
                by_dep.entry(d).or_default().push(a.name.clone());
            }
        }
        for xs in by_stmt.values_mut().chain(by_dep.values_mut()) {
            xs.sort();
        }
        let mut fields = BTreeMap::new();
        fields.insert(
            "by_obligation".to_string(),
            serde_json::to_value(&by_stmt).unwrap_or(serde_json::Value::Null),
        );
        fields.insert(
            "by_dependency".to_string(),
            serde_json::to_value(&by_dep).unwrap_or(serde_json::Value::Null),
        );
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn run_axiom_taint_track(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let taint = lib.check_taint()?;
        let out: BTreeMap<String, CborValue> = taint
            .into_iter()
            .map(|(k, s)| (k, CborValue::Text(s.to_string())))
            .collect();
        Ok(Some(DomainOutcome::checked(cbor_str_map(&out))))
    }

    fn run_external_kernel_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let r = lib.external_check()?;
        Ok(Some(DomainOutcome::checked(r)))
    }

    fn run_zk_cert_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let bs = lib.check_certs()?;
        let items: Vec<CborValue> = bs
            .into_iter()
            .map(|b| {
                cbor_map([
                    ("obligation", CborValue::Text(b.obligation)),
                    ("goal_digest", CborValue::Text(b.goal)),
                    ("checker", CborValue::Text(b.checker)),
                    ("boundary", CborValue::Text(b.boundary.to_string())),
                ])
            })
            .collect();
        Ok(Some(DomainOutcome::checked(CborValue::Array(items))))
    }

    fn run_proof_compress_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let found = lib.cached_search(view)?;
        let cs = lib.compress(&found.0).map_err(DomainError::Message)?;
        let mut fields = BTreeMap::new();
        for (name, c) in cs {
            fields.insert(
                name,
                serde_json::json!({
                    "before": c.before as u64,
                    "after": c.after as u64,
                    "compressed": c.compressed,
                    "script": c.script,
                }),
            );
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn run_provenance_safe_reuse(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let reuse = lib.reuse().map_err(DomainError::Message)?;
        let mut fields = BTreeMap::new();
        for (name, deps) in reuse {
            fields.insert(
                name,
                serde_json::to_value(&deps).unwrap_or(serde_json::Value::Null),
            );
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn emit_proof_state(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Err(DomainError::Message(
                "--emit proof-state needs a theorem or proof obligation".to_string(),
            ));
        };
        let states = lib.states();
        lib.check_states(&states).map_err(DomainError::Message)?;
        serde_json::to_vec_pretty(&states).map_err(|e| DomainError::Message(e.to_string()))
    }

    fn emit_proof_atoms(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Err(DomainError::Message(
                "--emit proof-atoms needs a theorem".to_string(),
            ));
        };
        let atoms = lib.verified_atoms().map_err(DomainError::Message)?;
        serde_json::to_vec_pretty(&atoms).map_err(|e| DomainError::Message(e.to_string()))
    }
}

// ===========================================================================
// 4. Proof-Aware Repository Domain (`internal/domains/repo`)
// ===========================================================================

mod repo_domain {
    use super::proof_domain::{
        Library, TacticStep, Theorem, extract_library, render_proof, render_tactics,
    };
    use super::*;
    use rayon::prelude::*;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::repo",
        subject: "theorem for this pass",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "repo-graph-build",
                class: DomainClass::Report,
                run: run_repo_graph_build,
            },
            DomainPassSpec {
                name: "spec-index",
                class: DomainClass::Report,
                run: run_spec_index,
            },
            DomainPassSpec {
                name: "proof-state-retrieve",
                class: DomainClass::Report,
                run: run_proof_state_retrieve,
            },
            DomainPassSpec {
                name: "lsp-verify-loop",
                class: DomainClass::Report,
                run: run_lsp_verify_loop,
            },
        ],
        emitters: &[],
    };

    const OPERATORS: &[&str] = &[
        "≤", "≥", "≠", "<", ">", "=", "+", "-", "*", "/", "%", "∧", "∨", "¬", "→",
    ];
    const TOP_K: usize = 3;

    struct Repo<'a> {
        view: &'a DomainView,
        lib: Library<'a>,
        deps: BTreeMap<String, Vec<String>>,
        lemma_indices: Vec<usize>,
    }

    fn extract_repo(view: &DomainView) -> Result<Option<Repo<'_>>, DomainError> {
        let Some(lib) = extract_library(view)? else {
            return Ok(None);
        };
        let lemma_indices: Vec<usize> = lib
            .theorems
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.local.then_some(i))
            .collect();
        if lemma_indices.is_empty() {
            return Ok(None);
        }
        let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for d in &view.data.decls {
            deps.insert(d.name.clone(), references(view, d));
        }
        for &i in &lemma_indices {
            let t = &lib.theorems[i];
            let entry = deps.entry(t.decl.name.clone()).or_default();
            entry.extend(t.type_deps.iter().cloned());
            entry.extend(t.proof_deps.iter().cloned());
            entry.sort();
            entry.dedup();
        }
        Ok(Some(Repo {
            view,
            lib,
            deps,
            lemma_indices,
        }))
    }

    fn references(view: &DomainView, d: &Decl) -> Vec<String> {
        let mut out = Vec::new();
        let mut visit = |t: &Term| {
            walk_term(t, &mut |s| {
                if s.kind == TermKind::Var && s.name != d.name && view.decl(&s.name).is_some() {
                    out.push(s.name.clone());
                }
            });
        };
        for p in &d.params {
            if let Some(pt) = p.ty.as_deref() {
                visit(pt);
            }
        }
        if let Some(res) = d.result.as_deref() {
            visit(res);
        }
        if let Some(body) = d.body.as_deref() {
            visit(body);
        }
        out.sort();
        out.dedup();
        out
    }

    fn decl_type_text(d: &Decl) -> String {
        let mut b = String::new();
        for p in &d.params {
            let ty = p
                .ty
                .as_deref()
                .map_or_else(String::new, ToString::to_string);
            b.push_str(&format!("{}:{ty} ", p.name));
        }
        if let Some(res) = d.result.as_deref() {
            b.push_str(&res.to_string());
        }
        b
    }

    impl<'a> Repo<'a> {
        fn module_of(&self, name: &str) -> String {
            match name.rfind("::") {
                Some(i) => name[..i].to_string(),
                None => self.view.module.clone(),
            }
        }

        fn lemmas(&self) -> Vec<&Theorem<'a>> {
            self.lemma_indices
                .iter()
                .map(|&i| &self.lib.theorems[i])
                .collect()
        }

        fn terms(&self, t: &Theorem<'_>) -> Vec<String> {
            let mut out = t.type_deps.clone();
            for &op in OPERATORS {
                for _ in 0..t.statement.matches(op).count() {
                    out.push(op.to_string());
                }
            }
            out
        }

        fn idf(&self) -> BTreeMap<String, f64> {
            let lemmas = self.lemmas();
            let mut df: BTreeMap<String, usize> = BTreeMap::new();
            for t in &lemmas {
                let mut ws = self.terms(t);
                ws.sort();
                ws.dedup();
                for w in ws {
                    *df.entry(w).or_insert(0) += 1;
                }
            }
            let n = lemmas.len() as f64;
            df.into_iter()
                .map(|(w, d)| (w, ((n + 1.0) / (d as f64 + 1.0)).ln() + 1.0))
                .collect()
        }

        fn vector(words: &[String], idf: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
            let mut v = BTreeMap::new();
            for w in words {
                if let Some(&weight) = idf.get(w) {
                    *v.entry(w.clone()).or_insert(0.0) += weight;
                }
            }
            v
        }

        fn cosine(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
            let mut dot = 0.0;
            let mut na = 0.0;
            let mut nb = 0.0;
            for (w, &x) in a {
                if let Some(&y) = b.get(w) {
                    dot += x * y;
                }
                na += x * x;
            }
            for &y in b.values() {
                nb += y * y;
            }
            if na == 0.0 || nb == 0.0 {
                0.0
            } else {
                dot / (na * nb).sqrt()
            }
        }

        fn retrieve(&self) -> BTreeMap<String, Vec<(String, f64)>> {
            let lemmas = self.lemmas();
            let idf = self.idf();
            let mut out = BTreeMap::new();
            for (gi, goal) in lemmas.iter().enumerate() {
                let q = Self::vector(&self.terms(goal), &idf);
                let mut hits = Vec::new();
                for l in &lemmas[..gi] {
                    let s = Self::cosine(&q, &Self::vector(&self.terms(l), &idf));
                    if s > 0.0 {
                        hits.push((l.decl.name.clone(), (s * 1000.0).round() / 1000.0));
                    }
                }
                hits.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                hits.truncate(TOP_K);
                out.insert(goal.decl.name.clone(), hits);
            }
            out
        }
    }

    fn report_from_fields(fields: BTreeMap<String, serde_json::Value>) -> DomainOutcome {
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        DomainOutcome::report(art, fields)
    }

    fn run_repo_graph_build(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(r) = extract_repo(view)? else {
            return Ok(None);
        };
        let mut modules: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut digests: BTreeMap<String, String> = BTreeMap::new();
        let mut rev: DetHashMap<String, Vec<String>> = det_map();
        let mut local = Vec::new();

        for d in &view.data.decls {
            let from = r.module_of(&d.name);
            modules.entry(from.clone()).or_default();
            if let Some(ds) = r.deps.get(&d.name) {
                for dep in ds {
                    let to = r.module_of(dep);
                    if to != from {
                        modules.entry(from.clone()).or_default().push(to);
                    }
                    rev.entry(dep.clone()).or_default().push(d.name.clone());
                }
            }
            if !d.name.contains("::") {
                local.push(d.name.clone());
                let mut body = d
                    .body
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                if let Some(p) = d.proof.as_deref() {
                    body.push_str(&render_proof(p));
                }
                let dep_list = r.deps.get(&d.name).cloned().unwrap_or_default();
                let v = cbor_map([
                    ("name", CborValue::Text(d.name.clone())),
                    ("kind", CborValue::Text(d.kind.clone())),
                    ("type", CborValue::Text(decl_type_text(d))),
                    ("body", CborValue::Text(body)),
                    ("deps", cbor_str_vec(&dep_list)),
                ]);
                digests.insert(d.name.clone(), hash_cbor_map(&v).to_string());
            }
        }
        for ms in modules.values_mut() {
            ms.sort();
            ms.dedup();
        }
        let mut invalidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for name in &local {
            let mut seen: DetHashSet<&str> = det_set();
            seen.insert(name.as_str());
            let mut work = vec![name.as_str()];
            while let Some(x) = work.pop() {
                if let Some(users) = rev.get(x) {
                    for u in users {
                        if seen.insert(u.as_str()) {
                            work.push(u.as_str());
                        }
                    }
                }
            }
            let inv: Vec<String> = local
                .iter()
                .filter(|l| seen.contains(l.as_str()))
                .cloned()
                .collect();
            invalidates.insert(name.clone(), inv);
        }
        let mut fields = BTreeMap::new();
        fields.insert(
            "modules".to_string(),
            serde_json::to_value(&modules).unwrap_or(serde_json::Value::Null),
        );
        fields.insert(
            "digests".to_string(),
            serde_json::to_value(&digests).unwrap_or(serde_json::Value::Null),
        );
        fields.insert(
            "invalidates".to_string(),
            serde_json::to_value(&invalidates).unwrap_or(serde_json::Value::Null),
        );
        Ok(Some(report_from_fields(fields)))
    }

    fn run_spec_index(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(r) = extract_repo(view)? else {
            return Ok(None);
        };
        let mut inv: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for t in r.lemmas() {
            let mut ws = r.terms(t);
            ws.sort();
            ws.dedup();
            for w in ws {
                inv.entry(w).or_default().push(t.decl.name.clone());
            }
        }
        let fields = inv
            .into_iter()
            .map(|(k, v)| (k, serde_json::to_value(&v).unwrap_or(serde_json::Value::Null)))
            .collect();
        Ok(Some(report_from_fields(fields)))
    }

    fn run_proof_state_retrieve(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(r) = extract_repo(view)? else {
            return Ok(None);
        };
        let mut fields = BTreeMap::new();
        for (goal, hits) in r.retrieve() {
            let names: Vec<String> = hits.into_iter().map(|(l, _)| l).collect();
            fields.insert(
                goal,
                serde_json::to_value(&names).unwrap_or(serde_json::Value::Null),
            );
        }
        Ok(Some(report_from_fields(fields)))
    }

    fn run_lsp_verify_loop(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(r) = extract_repo(view)? else {
            return Ok(None);
        };
        let hits = r.retrieve();
        let lemmas = r.lemmas();
        let results: Vec<(String, serde_json::Value)> = lemmas
            .par_iter()
            .map(|t| {
                let mut candidates: Vec<Vec<TacticStep>> = vec![Vec::new()];
                if let Some(hs) = hits.get(&t.decl.name) {
                    for (lemma, _) in hs {
                        candidates.push(vec![TacticStep {
                            name: "simp".to_string(),
                            args: vec![lemma.clone()],
                        }]);
                    }
                }
                for p in &t.decl.params {
                    if let Some(ty) = p.ty.as_deref()
                        && let Some(d) = view.decl(type_head(ty))
                        && d.kind == "data"
                    {
                        candidates.push(vec![
                            TacticStep {
                                name: "induction".to_string(),
                                args: vec![p.name.clone()],
                            },
                            TacticStep {
                                name: "simp".to_string(),
                                args: Vec::new(),
                            },
                        ]);
                    }
                }
                let mut rounds = 0u64;
                let mut proved = false;
                let mut script = String::new();
                let mut diagnostics = Vec::new();
                for c in candidates {
                    rounds += 1;
                    match r.lib.prover.prove(&t.decl.name, &c) {
                        Ok(_) => {
                            proved = true;
                            script = if c.is_empty() {
                                "(automation)".to_string()
                            } else {
                                render_tactics(&c)
                            };
                            break;
                        }
                        Err(e) => diagnostics.push(e),
                    }
                }
                (
                    t.decl.name.clone(),
                    serde_json::json!({
                        "rounds": rounds,
                        "proved": proved,
                        "script": script,
                        "diagnostics": diagnostics,
                    }),
                )
            })
            .collect();
        let fields: BTreeMap<String, serde_json::Value> = results.into_iter().collect();
        Ok(Some(report_from_fields(fields)))
    }
}

// ===========================================================================
// 5. Formal Foundations Domain (`internal/domains/sl`)
//    SL, Pmem, TAL/PCC, Row Subtyping, Lens, Reversible, Quotients, AARA,
//    NbE, AbsInt, SymExec, K-Semantics
// ===========================================================================

mod sl_domain {
    use super::*;
    use hi_codegen::{EM_X86_64, LinkObject, LinkSection};
    use hi_mir::{Class, Target};
    use serde::Deserialize;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::sl",
        subject: "@[sl] or @[pmem] function, @[pcc] declaration, @[subtype] type, std::lens constant, @[reversible] or @[quotient] function, list recursion, total function, @[fuzz] function or @[oracle] entry for this pass",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "sl-check",
                class: DomainClass::Check,
                run: run_sl_check,
            },
            DomainPassSpec {
                name: "pcc-emit",
                class: DomainClass::Artifact,
                run: run_pcc_emit,
            },
            DomainPassSpec {
                name: "tal-check",
                class: DomainClass::Check,
                run: run_tal_check,
            },
            DomainPassSpec {
                name: "cubical-check",
                class: DomainClass::Check,
                run: run_cubical_check,
            },
            DomainPassSpec {
                name: "nbe-normalize",
                class: DomainClass::Report,
                run: run_nbe_normalize,
            },
            DomainPassSpec {
                name: "aara-infer",
                class: DomainClass::Report,
                run: run_aara_infer,
            },
            DomainPassSpec {
                name: "absint-precheck",
                class: DomainClass::Report,
                run: run_absint_precheck,
            },
            DomainPassSpec {
                name: "symexec",
                class: DomainClass::Artifact,
                run: run_symexec,
            },
            DomainPassSpec {
                name: "pmem-check",
                class: DomainClass::Check,
                run: run_pmem_check,
            },
            DomainPassSpec {
                name: "k-sem-gen",
                class: DomainClass::Artifact,
                run: run_k_sem_gen,
            },
            DomainPassSpec {
                name: "row-subtyping",
                class: DomainClass::Check,
                run: run_row_subtyping,
            },
            DomainPassSpec {
                name: "lens-law-check",
                class: DomainClass::Check,
                run: run_lens_law_check,
            },
            DomainPassSpec {
                name: "reversible-check",
                class: DomainClass::Check,
                run: run_reversible_check,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "pcc",
                emit: emit_pcc,
            },
            DomainEmitterSpec {
                name: "symexec",
                emit: emit_symexec,
            },
            DomainEmitterSpec {
                name: "k-semantics",
                emit: emit_k_semantics,
            },
        ],
    };

    // --- Separation Logic (Smallfoot Fragment) ---

    const SL_CODE: &str = "domain-sl";
    const HEAP_EFFECT: &str = "std::heap::Heap";
    const PMEM_EFFECT: &str = "std::pmem::Pmem";

    #[derive(Debug, Clone)]
    struct SlAtom {
        kind: &'static str, // "pts" or "lseg"
        x: String,
        y: String,
    }

    #[derive(Debug, Clone, Default)]
    struct SlHeap {
        spatial: Vec<SlAtom>,
        eq: Vec<[String; 2]>,
        neq: Vec<[String; 2]>,
    }

    impl fmt::Display for SlHeap {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let parts: Vec<String> = if self.spatial.is_empty() {
                vec!["emp".to_string()]
            } else {
                self.spatial
                    .iter()
                    .map(|a| {
                        if a.kind == "pts" {
                            format!("{}|->{}", a.x, a.y)
                        } else {
                            format!("lseg({},{})", a.x, a.y)
                        }
                    })
                    .collect()
            };
            f.write_str(&parts.join(" * "))?;
            for e in &self.eq {
                write!(f, " & {}=={}", e[0], e[1])?;
            }
            for e in &self.neq {
                write!(f, " & {}!={}", e[0], e[1])?;
            }
            Ok(())
        }
    }

    struct SlUf(DetHashMap<String, String>);

    impl SlUf {
        fn new() -> Self {
            Self(det_map())
        }

        fn find(&self, x: &str) -> String {
            let mut cur = x;
            while let Some(next) = self.0.get(cur) {
                if next.is_empty() || next == cur {
                    break;
                }
                cur = next.as_str();
            }
            cur.to_string()
        }

        fn union(&mut self, a: &str, b: &str) {
            let ra = self.find(a);
            let rb = self.find(b);
            if ra == rb {
                return;
            }
            if rb == "nil" {
                self.0.insert(ra, rb);
            } else {
                self.0.insert(rb, ra);
            }
        }
    }

    impl SlHeap {
        fn normalize(&self) -> (Self, bool) {
            let mut u = SlUf::new();
            for e in &self.eq {
                u.union(&e[0], &e[1]);
            }
            let mut out = SlHeap::default();
            let mut alloc: BTreeSet<String> = BTreeSet::new();
            for a in &self.spatial {
                let x = u.find(&a.x);
                let y = u.find(&a.y);
                if a.kind == "lseg" && x == y {
                    continue;
                }
                if a.kind == "pts" {
                    if x == "nil" || alloc.contains(&x) {
                        return (out, false);
                    }
                    alloc.insert(x.clone());
                }
                out.spatial.push(SlAtom {
                    kind: a.kind,
                    x,
                    y,
                });
            }
            for n in &self.neq {
                let a = u.find(&n[0]);
                let b = u.find(&n[1]);
                if a == b {
                    return (out, false);
                }
                out.neq.push([a, b]);
            }
            for x in alloc {
                out.neq.push([x, "nil".to_string()]);
            }
            (out, true)
        }

        fn distinct(&self, a: &str, b: &str) -> bool {
            if a == b {
                return false;
            }
            if self
                .neq
                .iter()
                .any(|n| (n[0] == a && n[1] == b) || (n[0] == b && n[1] == a))
            {
                return true;
            }
            let ca = self.spatial.iter().any(|s| s.kind == "pts" && s.x == a);
            let cb = self.spatial.iter().any(|s| s.kind == "pts" && s.x == b);
            ca && cb
        }
    }

    fn sl_entails(p: &SlHeap, q: &SlHeap) -> Result<(), String> {
        let (np, ok) = p.normalize();
        if !ok {
            return Ok(());
        }
        let mut u = SlUf::new();
        for e in &p.eq {
            u.union(&e[0], &e[1]);
        }
        let mut rest = np.spatial.clone();
        let take = |rest: &mut Vec<SlAtom>, kind: &str, x: &str| -> Option<SlAtom> {
            let pos = rest
                .iter()
                .position(|a| a.x == x && (kind.is_empty() || a.kind == kind))?;
            Some(rest.remove(pos))
        };
        for qa in &q.spatial {
            let x = u.find(&qa.x);
            let y = u.find(&qa.y);
            if qa.kind == "pts" {
                let Some(a) = take(&mut rest, "pts", &x) else {
                    return Err(format!("sl: cannot find {x}|->{y} in {np}"));
                };
                if u.find(&a.y) != y {
                    return Err(format!("sl: cannot find {x}|->{y} in {np}"));
                }
                continue;
            }
            let mut cur = x.clone();
            while cur != y {
                if !np.distinct(&cur, &y) && y != "nil" {
                    return Err(format!(
                        "sl: cannot fold lseg({x},{y}): {cur} may alias {y}"
                    ));
                }
                let Some(a) = take(&mut rest, "", &cur) else {
                    return Err(format!("sl: lseg({x},{y}) has no cell at {cur} in {np}"));
                };
                cur = a.y;
            }
        }
        if !rest.is_empty() {
            return Err(format!(
                "sl: leftover heap {:?} not described by the postcondition",
                rest
            ));
        }
        for n in &q.neq {
            if !np.distinct(&u.find(&n[0]), &u.find(&n[1])) {
                return Err(format!("sl: cannot prove {} != {}", n[0], n[1]));
            }
        }
        Ok(())
    }

    struct SlCommand {
        op: String,
        args: Vec<String>,
        span: Span,
    }

    struct SlFunction<'a> {
        decl: &'a Decl,
        pre: SlHeap,
        post: SlHeap,
        commands: Vec<SlCommand>,
    }

    fn sl_symbol(
        a: &Value,
        params: &DetHashSet<&str>,
        at: Span,
    ) -> Result<String, CoreDiagnostic> {
        match a.kind {
            ValueKind::Ref => return Ok(format!("r{}", a.event_ref)),
            ValueKind::Int | ValueKind::Nat if a.int == 0 => return Ok("nil".to_string()),
            ValueKind::Term => {
                if let Some(t) = a.term.as_ref()
                    && t.kind == TermKind::Var
                    && params.contains(t.name.as_str())
                {
                    return Ok(t.name.clone());
                }
            }
            _ => {}
        }
        Err(diagnostic(
            SL_CODE,
            at,
            format!("{a} is not a location (a parameter, an earlier heap result or 0)"),
        ))
    }

    fn sl_result(d: &Decl, events: &[Event]) -> String {
        let mut lets: DetHashMap<&str, &Term> = det_map();
        let mut body = d.body.as_deref();
        while let Some(b) = body
            && b.kind == TermKind::Let
            && b.args.len() == 2
            && !b.binds.is_empty()
        {
            lets.insert(b.binds[0].name.as_str(), &b.args[0]);
            body = Some(&b.args[1]);
        }
        let Some(b) = body else {
            return String::new();
        };
        if b.kind == TermKind::Perform {
            if let Some(k) = events.iter().position(|e| e.span == b.span) {
                return format!("r{k}");
            }
            return String::new();
        }
        if b.kind != TermKind::Var {
            return String::new();
        }
        if let Some(&val) = lets.get(b.name.as_str()) {
            if let Some(k) = events.iter().position(|e| e.span == val.span) {
                return format!("r{k}");
            }
            return String::new();
        }
        if d.params.iter().any(|p| p.name == b.name) {
            return b.name.clone();
        }
        String::new()
    }

    fn extract_sl(view: &DomainView) -> Result<Vec<SlFunction<'_>>, CoreDiagnostic> {
        let traces: DetHashMap<String, Trace> = view
            .events(&["Heap", HEAP_EFFECT])
            .into_iter()
            .map(|t| (t.decl.clone(), t))
            .collect();
        let r = ValueReader::new(view, SL_CODE);
        let mut out = Vec::new();
        for d in view.attributed("sl") {
            let Some(spec_name) = attr_arg(d, "sl") else {
                continue;
            };
            let Some(sd) = view.decl(&spec_name) else {
                return Err(diagnostic(
                    SL_CODE,
                    d.span,
                    format!("@[sl({spec_name})]: no specification constant {spec_name}"),
                ));
            };
            let var = Term {
                kind: TermKind::Var,
                name: sd.name.clone(),
                ty: sd.result.clone(),
                span: sd.span,
                ..Term::default()
            };
            let Some(val) = view.eval(&var) else {
                return Err(diagnostic(
                    SL_CODE,
                    sd.span,
                    format!("{} is not a constant std::heap Spec", sd.name),
                ));
            };
            let params: DetHashSet<&str> = d.params.iter().map(|p| p.name.as_str()).collect();
            let evs: &[Event] = traces.get(&d.name).map_or(&[], |t| t.events.as_slice());
            let res_loc = sl_result(d, evs);

            fn read_loc(
                x: &Value,
                r: ValueReader<'_>,
                sd: &Decl,
                d: &Decl,
                params: &DetHashSet<&str>,
                res_loc: &str,
            ) -> Result<String, CoreDiagnostic> {
                match x.ctor_base() {
                    "Null" => Ok("nil".to_string()),
                    "Var" if !x.fields.is_empty() => {
                        let name = r.str_val(&x.fields[0], sd.span, "location name")?;
                        if name == "result" {
                            if res_loc.is_empty() {
                                return Err(diagnostic(
                                    SL_CODE,
                                    sd.span,
                                    format!(
                                        "{} mentions result, but {} returns no location",
                                        sd.name, d.name
                                    ),
                                ));
                            }
                            return Ok(res_loc.to_string());
                        }
                        if !params.contains(name.as_str()) {
                            return Err(diagnostic(
                                SL_CODE,
                                sd.span,
                                format!(
                                    "{} mentions {name}, which is not a parameter of {}",
                                    sd.name, d.name
                                ),
                            ));
                        }
                        Ok(name)
                    }
                    _ => Err(diagnostic(
                        SL_CODE,
                        sd.span,
                        format!("{}: {x} is not a std::heap location", sd.name),
                    )),
                }
            }

            fn read_assert(
                x: &Value,
                h: &mut SlHeap,
                r: ValueReader<'_>,
                sd: &Decl,
                d: &Decl,
                params: &DetHashSet<&str>,
                res_loc: &str,
            ) -> Result<(), CoreDiagnostic> {
                match x.ctor_base() {
                    "Emp" => Ok(()),
                    "Star" if x.fields.len() == 2 => {
                        read_assert(&x.fields[0], h, r, sd, d, params, res_loc)?;
                        read_assert(&x.fields[1], h, r, sd, d, params, res_loc)
                    }
                    c @ ("PointsTo" | "Lseg" | "Distinct") if x.fields.len() == 2 => {
                        let a = read_loc(&x.fields[0], r, sd, d, params, res_loc)?;
                        let b = read_loc(&x.fields[1], r, sd, d, params, res_loc)?;
                        match c {
                            "PointsTo" => h.spatial.push(SlAtom {
                                kind: "pts",
                                x: a,
                                y: b,
                            }),
                            "Lseg" => h.spatial.push(SlAtom {
                                kind: "lseg",
                                x: a,
                                y: b,
                            }),
                            _ => h.neq.push([a, b]),
                        }
                        Ok(())
                    }
                    _ => Err(diagnostic(
                        SL_CODE,
                        sd.span,
                        format!("{}: {x} is not a std::heap assertion", sd.name),
                    )),
                }
            }

            let mut pre = SlHeap::default();
            let mut post = SlHeap::default();
            let pre_v = r.field(&val, "pre", sd.span)?;
            read_assert(&pre_v, &mut pre, r, sd, d, &params, &res_loc)?;
            let post_v = r.field(&val, "post", sd.span)?;
            read_assert(&post_v, &mut post, r, sd, d, &params, &res_loc)?;

            let mut commands = Vec::with_capacity(evs.len());
            for ev in evs {
                if !ev.guards.is_empty() {
                    return Err(diagnostic(
                        SL_CODE,
                        ev.span,
                        format!(
                            "{}: a heap operation under a conditional is outside the checked fragment",
                            d.name
                        ),
                    ));
                }
                let mut args = Vec::with_capacity(ev.values.len());
                for a in &ev.values {
                    args.push(sl_symbol(a, &params, ev.span)?);
                }
                commands.push(SlCommand {
                    op: ev.op.clone(),
                    args,
                    span: ev.span,
                });
            }
            out.push(SlFunction {
                decl: d,
                pre,
                post,
                commands,
            });
        }
        Ok(out)
    }

    impl<'a> SlFunction<'a> {
        fn check(&self) -> Result<String, CoreDiagnostic> {
            let mut cur = self.pre.clone();
            let mut fresh = 0usize;
            for (k, c) in self.commands.iter().enumerate() {
                let res = format!("r{k}");
                match c.op.as_str() {
                    "new" if !c.args.is_empty() => {
                        cur.spatial.push(SlAtom {
                            kind: "pts",
                            x: res,
                            y: c.args[0].clone(),
                        });
                    }
                    "load" | "store" | "free" if !c.args.is_empty() => {
                        let x = &c.args[0];
                        let (norm, ok) = cur.normalize();
                        if !ok {
                            break;
                        }
                        cur = norm;
                        let idx = if let Some(i) =
                            cur.spatial.iter().position(|a| a.x == *x && a.kind == "pts")
                        {
                            i
                        } else if let Some(i) = cur
                            .spatial
                            .iter()
                            .position(|a| a.x == *x && a.kind == "lseg" && cur.distinct(&a.x, &a.y))
                        {
                            fresh += 1;
                            let v = format!("_v{fresh}");
                            let y = cur.spatial[i].y.clone();
                            cur.spatial[i] = SlAtom {
                                kind: "pts",
                                x: x.clone(),
                                y: v.clone(),
                            };
                            cur.spatial.push(SlAtom {
                                kind: "lseg",
                                x: v,
                                y,
                            });
                            i
                        } else {
                            return Err(diagnostic(
                                SL_CODE,
                                c.span,
                                format!(
                                    "{}: the cell at {x} is not provably owned here ({cur})",
                                    self.decl.name
                                ),
                            ));
                        };
                        match c.op.as_str() {
                            "load" => {
                                let y = cur.spatial[idx].y.clone();
                                cur.eq.push([res, y]);
                            }
                            "store" if c.args.len() >= 2 => {
                                cur.spatial[idx].y = c.args[1].clone();
                            }
                            "free" => {
                                cur.spatial.remove(idx);
                            }
                            _ => {}
                        }
                    }
                    _ => {
                        return Err(diagnostic(
                            SL_CODE,
                            c.span,
                            format!("{}: {} is not a std::heap operation", self.decl.name, c.op),
                        ));
                    }
                }
            }
            if let Err(e) = sl_entails(&cur, &self.post) {
                return Err(diagnostic(
                    SL_CODE,
                    self.decl.span,
                    format!(
                        "{}: the final heap {cur} does not entail the postcondition {}: {e}",
                        self.decl.name, self.post
                    ),
                ));
            }
            Ok(cur.to_string())
        }
    }

    fn run_sl_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fs = extract_sl(view)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut record = BTreeMap::new();
        for f in fs {
            let fin = f.check()?;
            record.insert(f.decl.name.clone(), CborValue::Text(fin));
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    // --- Persistent Memory Crash Consistency (`pmem-check`) ---

    struct PStep {
        op: String,
        cell: usize,
        val: i64,
        span: Span,
    }

    struct Persistent<'a> {
        decl: &'a Decl,
        steps: Vec<PStep>,
        initial: Vec<i64>,
        recover: Value,
        invariant: Value,
    }

    fn extract_pmem(view: &DomainView) -> Result<Vec<Persistent<'_>>, CoreDiagnostic> {
        let traces: DetHashMap<String, Trace> = view
            .events(&["Pmem", PMEM_EFFECT])
            .into_iter()
            .map(|t| (t.decl.clone(), t))
            .collect();
        let r = ValueReader::new(view, SL_CODE);
        let mut out = Vec::new();
        for d in view.attributed("pmem") {
            let Some(name) = attr_arg(d, "pmem") else {
                continue;
            };
            let Some(rd) = view.decl(&name) else {
                return Err(diagnostic(
                    SL_CODE,
                    d.span,
                    format!("@[pmem({name})]: no recovery constant {name}"),
                ));
            };
            let var = Term {
                kind: TermKind::Var,
                name: rd.name.clone(),
                ty: rd.result.clone(),
                span: rd.span,
                ..Term::default()
            };
            let Some(val) = view.eval(&var) else {
                return Err(diagnostic(
                    SL_CODE,
                    rd.span,
                    format!("{} is not a constant std::pmem Recovery", rd.name),
                ));
            };
            let initial = r.ints_field(&val, "initial", rd.span)?;
            let recover = r.field(&val, "recover", rd.span)?;
            let invariant = r.field(&val, "invariant", rd.span)?;
            let mut steps = Vec::new();
            if let Some(t) = traces.get(&d.name) {
                for ev in &t.events {
                    if !ev.guards.is_empty() {
                        return Err(diagnostic(
                            SL_CODE,
                            ev.span,
                            format!(
                                "{}: a persistent operation under a conditional is outside the checked fragment",
                                d.name
                            ),
                        ));
                    }
                    let mut step = PStep {
                        op: ev.op.clone(),
                        cell: 0,
                        val: 0,
                        span: ev.span,
                    };
                    if ev.op == "store" || ev.op == "flush" {
                        let c = r.int(&ev.values[0], ev.span, "cell")?;
                        if c < 0 || (c as usize) >= initial.len() {
                            return Err(diagnostic(
                                SL_CODE,
                                ev.span,
                                format!(
                                    "{}: cell {c} is outside the region's {} cells",
                                    d.name,
                                    initial.len()
                                ),
                            ));
                        }
                        step.cell = c as usize;
                    }
                    if ev.op == "store" {
                        step.val = r.int(&ev.values[1], ev.span, "stored value")?;
                    }
                    steps.push(step);
                }
            }
            out.push(Persistent {
                decl: d,
                steps,
                initial,
                recover,
                invariant,
            });
        }
        Ok(out)
    }

    impl<'a> Persistent<'a> {
        fn check_crashes(&self, view: &DomainView) -> Result<usize, CoreDiagnostic> {
            let mut ev = view.evaluator();
            let mut durable = self.initial.clone();
            let mut pending: Vec<Vec<i64>> = vec![Vec::new(); durable.len()];
            let mut flushed: Vec<usize> = vec![0; durable.len()];
            let mut is_flushed: Vec<bool> = vec![false; durable.len()];
            let mut states = 0usize;

            let check_point = |after: Span,
                               what: &str,
                               durable: &[i64],
                               pending: &[Vec<i64>],
                               states: &mut usize,
                               ev: &mut crate::view::Evaluator<'_>|
             -> Result<(), CoreDiagnostic> {
                let mut options: Vec<Vec<i64>> = Vec::with_capacity(durable.len());
                for c in 0..durable.len() {
                    let mut opts = Vec::with_capacity(1 + pending[c].len());
                    opts.push(durable[c]);
                    opts.extend_from_slice(&pending[c]);
                    options.push(opts);
                }
                let mut state = vec![0i64; durable.len()];
                #[allow(clippy::too_many_arguments)]
                fn rec(
                    c: usize,
                    options: &[Vec<i64>],
                    state: &mut [i64],
                    states: &mut usize,
                    p: &Persistent<'_>,
                    after: Span,
                    what: &str,
                    ev: &mut crate::view::Evaluator<'_>,
                ) -> Result<(), CoreDiagnostic> {
                    if c == options.len() {
                        *states += 1;
                        let Some(rv) = ev.apply(p.recover.clone(), &[int_list(state)]) else {
                            return Err(diagnostic(
                                SL_CODE,
                                after,
                                format!(
                                    "{}: recover does not evaluate on {}",
                                    p.decl.name,
                                    fmt_go_ints(state)
                                ),
                            ));
                        };
                        let Some(iv) = ev.apply(p.invariant.clone(), &[rv]) else {
                            return Err(diagnostic(
                                SL_CODE,
                                after,
                                format!(
                                    "{}: the invariant does not evaluate on the recovered {}",
                                    p.decl.name,
                                    fmt_go_ints(state)
                                ),
                            ));
                        };
                        if iv.kind != ValueKind::Bool {
                            return Err(diagnostic(
                                SL_CODE,
                                after,
                                format!(
                                    "{}: the invariant does not evaluate on the recovered {}",
                                    p.decl.name,
                                    fmt_go_ints(state)
                                ),
                            ));
                        }
                        if !iv.bool_val {
                            return Err(diagnostic(
                                SL_CODE,
                                after,
                                format!(
                                    "{}: a crash {what} can leave {}, whose recovery breaks the invariant",
                                    p.decl.name,
                                    fmt_go_ints(state)
                                ),
                            ));
                        }
                        return Ok(());
                    }
                    for &x in &options[c] {
                        state[c] = x;
                        rec(c + 1, options, state, states, p, after, what, ev)?;
                    }
                    Ok(())
                }
                rec(0, &options, &mut state, states, self, after, what, ev)
            };

            check_point(
                self.decl.span,
                "before the first operation",
                &durable,
                &pending,
                &mut states,
                &mut ev,
            )?;
            for s in &self.steps {
                match s.op.as_str() {
                    "store" => pending[s.cell].push(s.val),
                    "flush" => {
                        if let Some(last) = pending[s.cell].len().checked_sub(1) {
                            flushed[s.cell] = last;
                            is_flushed[s.cell] = true;
                        }
                    }
                    "fence" => {
                        for c in 0..durable.len() {
                            if is_flushed[c] {
                                let k = flushed[c];
                                durable[c] = pending[c][k];
                                pending[c] = pending[c][k + 1..].to_vec();
                                is_flushed[c] = false;
                            }
                        }
                    }
                    _ => {
                        return Err(diagnostic(
                            SL_CODE,
                            s.span,
                            format!("{}: {} is not a std::pmem operation", self.decl.name, s.op),
                        ));
                    }
                }
                check_point(
                    s.span,
                    &format!("after this {}", s.op),
                    &durable,
                    &pending,
                    &mut states,
                    &mut ev,
                )?;
            }
            Ok(states)
        }
    }

    fn run_pmem_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_pmem(view)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut record = BTreeMap::new();
        for p in ps {
            let n = p.check_crashes(view)?;
            record.insert(
                p.decl.name.clone(),
                cbor_map([("crash_states", CborValue::Uint(n as u64))]),
            );
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    // --- Typed Assembly Language (`tal-check`) & Proof-Carrying Code (`pcc-emit`) ---

    const TAL_CODE: &str = "domain-tal";
    const PCC_NOTE_TYPE: u32 = 0x4849_0001;
    const SHT_NOTE: u32 = 7;
    const SHF_ALLOC: u64 = 2;
    const RED_ZONE: i32 = 128;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct TalInterface {
        name: String,
        frame: usize,
        saves: Vec<String>,
        labels: BTreeMap<String, i32>,
        calls: Vec<String>,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct PccEvidence {
        code: String,
        interfaces: Vec<TalInterface>,
        certificates: Vec<String>,
        chain: String,
    }

    struct TalCode {
        obj: hi_mir::Object,
        globals: Vec<u8>,
    }

    const X86_REG_NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    const CALLEE_SAVED_REGS: [u8; 6] = [3, 5, 12, 13, 14, 15]; // rbx, rbp, r12..r15

    #[derive(Debug, Clone, Copy)]
    enum X86InsnKind {
        PushReg(u8),
        PushOther,
        PopReg(u8),
        PopMem,
        SubRsp(i32),
        AddRsp(i32),
        LeaRsp(i32),
        AndRsp,
        WriteRspComputed,
        WriteReg(u8, Option<i64>),
        XchgRegs(u8, u8),
        CallRel(i32),
        CallIndirect,
        JmpRel(i32),
        JmpIndirect,
        JccRel(i32),
        Ret,
        Syscall,
        Other,
    }

    #[derive(Debug, Clone)]
    struct DecodedX86Op {
        offset: usize,
        size: usize,
        kind: X86InsnKind,
        rsp_access: Option<(i32, i32, bool)>, // (disp, access_size, simple)
    }

    type ModRmDecoded = (u8, u8, bool, Option<(i32, i32, bool)>);

    fn decode_modrm(
        bytes: &[u8],
        pos: &mut usize,
        rex_b: u8,
        rex_x: u8,
        rex_r: u8,
        access_size: i32,
    ) -> Result<ModRmDecoded, String> {
        if *pos >= bytes.len() {
            return Err("truncated ModRM".to_string());
        }
        let modrm = bytes[*pos];
        *pos += 1;
        let md = modrm >> 6;
        let reg = ((modrm >> 3) & 7) | (rex_r << 3);
        let rm_low = modrm & 7;
        let rm = rm_low | (rex_b << 3);
        if md == 3 {
            return Ok((reg, rm, true, None));
        }
        let mut is_rsp_base = false;
        let mut simple = true;
        let mut disp_size = match md {
            0 => 0usize,
            1 => 1usize,
            2 => 4usize,
            _ => 0,
        };
        if rm_low == 4 {
            if *pos >= bytes.len() {
                return Err("truncated SIB".to_string());
            }
            let sib = bytes[*pos];
            *pos += 1;
            let index = ((sib >> 3) & 7) | (rex_x << 3);
            let base_low = sib & 7;
            let base = base_low | (rex_b << 3);
            if md == 0 && base_low == 5 {
                disp_size = 4;
            } else if base == 4 {
                is_rsp_base = true;
                simple = index == 4; // index==4 means no index register in SIB
            }
        } else if md == 0 && rm_low == 5 {
            disp_size = 4; // RIP-relative
        } else if rm == 4 {
            is_rsp_base = true;
        }
        if *pos + disp_size > bytes.len() {
            return Err("truncated displacement".to_string());
        }
        let disp = match disp_size {
            0 => 0i32,
            1 => bytes[*pos] as i8 as i32,
            4 => i32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()),
            _ => 0,
        };
        *pos += disp_size;
        let rsp_acc = is_rsp_base.then_some((disp, access_size, simple));
        Ok((reg, rm, false, rsp_acc))
    }

    fn decode_x86_func(bytes: &[u8]) -> Result<Vec<DecodedX86Op>, String> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let start = i;
            let mut op66 = false;
            let mut f2 = false;
            let mut f3 = false;
            let mut rex = 0u8;

            // Legacy prefixes
            loop {
                if i >= bytes.len() {
                    return Err("truncated prefix".to_string());
                }
                match bytes[i] {
                    0x66 => {
                        op66 = true;
                        i += 1;
                    }
                    0xf2 => {
                        f2 = true;
                        i += 1;
                    }
                    0xf3 => {
                        f3 = true;
                        i += 1;
                    }
                    0xf0 | 0x2e | 0x3e | 0x26 | 0x36 | 0x64 | 0x65 | 0x67 => {
                        i += 1;
                    }
                    _ => break,
                }
            }
            if i >= bytes.len() {
                return Err("truncated opcode".to_string());
            }
            // VEX 2-byte / 3-byte prefixes (AVX/AVX2/BMI)
            if bytes[i] == 0xc5 || bytes[i] == 0xc4 {
                let (map, op_pos) = if bytes[i] == 0xc5 {
                    if i + 2 >= bytes.len() {
                        return Err("truncated VEX2".to_string());
                    }
                    (1u8, i + 2)
                } else {
                    if i + 3 >= bytes.len() {
                        return Err("truncated VEX3".to_string());
                    }
                    (bytes[i + 1] & 0x1f, i + 3)
                };
                let b1 = if bytes[i] == 0xc4 { bytes[i + 1] } else { 0xe0 };
                let vex_r = ((b1 >> 7) & 1) ^ 1;
                let vex_x = ((b1 >> 6) & 1) ^ 1;
                let vex_b = ((b1 >> 5) & 1) ^ 1;
                i = op_pos;
                let op = bytes[i];
                i += 1;
                let (_, _, _, rsp_acc) = decode_modrm(bytes, &mut i, vex_b, vex_x, vex_r, 32)?;
                if map == 3 || matches!(op, 0x70..=0x73 | 0x00..=0x0f if map == 3) {
                    if i >= bytes.len() {
                        return Err("truncated VEX imm8".to_string());
                    }
                    i += 1;
                }
                out.push(DecodedX86Op {
                    offset: start,
                    size: i - start,
                    kind: X86InsnKind::Other,
                    rsp_access: rsp_acc,
                });
                continue;
            }

            if (0x40..=0x4f).contains(&bytes[i]) {
                rex = bytes[i];
                i += 1;
                if i >= bytes.len() {
                    return Err("truncated REX opcode".to_string());
                }
            }
            let rex_w = (rex & 8) != 0;
            let rex_r = (rex >> 2) & 1;
            let rex_x = (rex >> 1) & 1;
            let rex_b = rex & 1;
            let op = bytes[i];
            i += 1;
            let mut rsp_acc = None;
            let kind: X86InsnKind;

            let default_size = if rex_w { 8 } else if op66 { 2 } else { 4 };

            match op {
                0x50..=0x57 => {
                    kind = X86InsnKind::PushReg((op - 0x50) | (rex_b << 3));
                }
                0x58..=0x5f => {
                    kind = X86InsnKind::PopReg((op - 0x58) | (rex_b << 3));
                }
                0x6a => {
                    if i >= bytes.len() {
                        return Err("truncated push imm8".to_string());
                    }
                    i += 1;
                    kind = X86InsnKind::PushOther;
                }
                0x68 => {
                    if i + 4 > bytes.len() {
                        return Err("truncated push imm32".to_string());
                    }
                    i += 4;
                    kind = X86InsnKind::PushOther;
                }
                0x8f => {
                    let (_, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 8)?;
                    rsp_acc = acc;
                    kind = if is_reg {
                        X86InsnKind::PopReg(rm)
                    } else {
                        X86InsnKind::PopMem
                    };
                }
                0xc3 => kind = X86InsnKind::Ret,
                0xc2 => {
                    if i + 2 > bytes.len() {
                        return Err("truncated ret imm16".to_string());
                    }
                    i += 2;
                    kind = X86InsnKind::Ret;
                }
                0x90 | 0x99 | 0xcc | 0xf4 | 0xfa | 0xfb => {
                    kind = X86InsnKind::Other;
                }
                0x91..=0x97 => {
                    let r = (op - 0x90) | (rex_b << 3);
                    kind = X86InsnKind::XchgRegs(0, r);
                }
                0xe8 => {
                    if i + 4 > bytes.len() {
                        return Err("truncated call rel32".to_string());
                    }
                    let rel = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
                    i += 4;
                    kind = X86InsnKind::CallRel(rel);
                }
                0xe9 => {
                    if i + 4 > bytes.len() {
                        return Err("truncated jmp rel32".to_string());
                    }
                    let rel = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
                    i += 4;
                    kind = X86InsnKind::JmpRel(rel);
                }
                0xeb => {
                    if i >= bytes.len() {
                        return Err("truncated jmp rel8".to_string());
                    }
                    let rel = bytes[i] as i8 as i32;
                    i += 1;
                    kind = X86InsnKind::JmpRel(rel);
                }
                0x70..=0x7f => {
                    if i >= bytes.len() {
                        return Err("truncated jcc rel8".to_string());
                    }
                    let rel = bytes[i] as i8 as i32;
                    i += 1;
                    kind = X86InsnKind::JccRel(rel);
                }
                0xb0..=0xb7 => {
                    if i >= bytes.len() {
                        return Err("truncated mov r8, imm8".to_string());
                    }
                    let imm = bytes[i] as i64;
                    i += 1;
                    let r = (op - 0xb0) | (rex_b << 3);
                    kind = X86InsnKind::WriteReg(r, Some(imm));
                }
                0xb8..=0xbf => {
                    let imm_len = if rex_w { 8 } else if op66 { 2 } else { 4 };
                    if i + imm_len > bytes.len() {
                        return Err("truncated mov r, imm".to_string());
                    }
                    let imm = match imm_len {
                        2 => u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as i64,
                        4 => u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as i64,
                        _ => i64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()),
                    };
                    i += imm_len;
                    let r = (op - 0xb8) | (rex_b << 3);
                    kind = if r == 4 {
                        X86InsnKind::WriteRspComputed
                    } else {
                        X86InsnKind::WriteReg(r, Some(imm))
                    };
                }
                0x8d => {
                    // LEA
                    let (reg, _, _, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 8)?;
                    kind = if reg == 4 {
                        if let Some((disp, _, true)) = acc {
                            X86InsnKind::LeaRsp(disp)
                        } else {
                            X86InsnKind::WriteRspComputed
                        }
                    } else {
                        X86InsnKind::WriteReg(reg, None)
                    };
                }
                0x80 | 0x81 | 0x83 => {
                    let sz = if op == 0x80 { 1 } else { default_size };
                    let (subop, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    let imm_len = if op == 0x81 {
                        if op66 && !rex_w { 2 } else { 4 }
                    } else {
                        1
                    };
                    if i + imm_len > bytes.len() {
                        return Err("truncated ALU imm".to_string());
                    }
                    let imm = match imm_len {
                        1 => bytes[i] as i8 as i32,
                        2 => i16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as i32,
                        _ => i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()),
                    };
                    i += imm_len;
                    let sub = subop & 7;
                    if sub == 7 || !is_reg {
                        // cmp or memory dst
                        kind = X86InsnKind::Other;
                    } else if rm == 4 {
                        kind = match sub {
                            0 => X86InsnKind::AddRsp(imm),
                            4 => X86InsnKind::AndRsp,
                            5 => X86InsnKind::SubRsp(imm),
                            _ => X86InsnKind::WriteRspComputed,
                        };
                    } else {
                        kind = X86InsnKind::WriteReg(rm, None);
                    }
                }
                0xc6 | 0xc7 => {
                    let sz = if op == 0xc6 { 1 } else { default_size };
                    let (_, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    let imm_len = if op == 0xc6 {
                        1
                    } else if op66 && !rex_w {
                        2
                    } else {
                        4
                    };
                    if i + imm_len > bytes.len() {
                        return Err("truncated mov r/m, imm".to_string());
                    }
                    let imm = match imm_len {
                        1 => bytes[i] as i8 as i64,
                        2 => i16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as i64,
                        _ => i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as i64,
                    };
                    i += imm_len;
                    kind = if is_reg {
                        if rm == 4 {
                            X86InsnKind::WriteRspComputed
                        } else {
                            X86InsnKind::WriteReg(rm, Some(imm))
                        }
                    } else {
                        X86InsnKind::Other
                    };
                }
                0x88 | 0x89 | 0x8a | 0x8b | 0x63 => {
                    let sz = if matches!(op, 0x88 | 0x8a) {
                        1
                    } else if op == 0x63 {
                        4
                    } else {
                        default_size
                    };
                    let (reg, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    let dst = if matches!(op, 0x88 | 0x89) {
                        if is_reg { Some(rm) } else { None }
                    } else {
                        Some(reg)
                    };
                    kind = match dst {
                        Some(4) => X86InsnKind::WriteRspComputed,
                        Some(r) => X86InsnKind::WriteReg(r, None),
                        None => X86InsnKind::Other,
                    };
                }
                0x86 | 0x87 => {
                    let sz = if op == 0x86 { 1 } else { default_size };
                    let (reg, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    kind = if is_reg {
                        X86InsnKind::XchgRegs(reg, rm)
                    } else {
                        X86InsnKind::WriteReg(reg, None)
                    };
                }
                0x00..=0x3d if (op & 7) <= 5 => {
                    let low = op & 7;
                    let is_cmp = (op >> 3) == 7;
                    if low == 4 {
                        if i >= bytes.len() {
                            return Err("truncated ALU al, imm8".to_string());
                        }
                        i += 1;
                        kind = if is_cmp {
                            X86InsnKind::Other
                        } else {
                            X86InsnKind::WriteReg(0, None)
                        };
                    } else if low == 5 {
                        let ilen = if op66 && !rex_w { 2 } else { 4 };
                        if i + ilen > bytes.len() {
                            return Err("truncated ALU ax, imm".to_string());
                        }
                        i += ilen;
                        kind = if is_cmp {
                            X86InsnKind::Other
                        } else {
                            X86InsnKind::WriteReg(0, None)
                        };
                    } else {
                        let sz = if low == 0 || low == 2 { 1 } else { default_size };
                        let (reg, rm, is_reg, acc) =
                            decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                        rsp_acc = acc;
                        if is_cmp {
                            kind = X86InsnKind::Other;
                        } else {
                            let dst = if low < 2 {
                                if is_reg { Some(rm) } else { None }
                            } else {
                                Some(reg)
                            };
                            kind = match dst {
                                Some(4) => X86InsnKind::WriteRspComputed,
                                Some(r) => X86InsnKind::WriteReg(r, None),
                                None => X86InsnKind::Other,
                            };
                        }
                    }
                }
                0x84 | 0x85 => {
                    let sz = if op == 0x84 { 1 } else { default_size };
                    let (_, _, _, acc) = decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    kind = X86InsnKind::Other;
                }
                0xa8 => {
                    if i >= bytes.len() {
                        return Err("truncated test al, imm8".to_string());
                    }
                    i += 1;
                    kind = X86InsnKind::Other;
                }
                0xa9 => {
                    let ilen = if op66 && !rex_w { 2 } else { 4 };
                    if i + ilen > bytes.len() {
                        return Err("truncated test ax, imm".to_string());
                    }
                    i += ilen;
                    kind = X86InsnKind::Other;
                }
                0x69 | 0x6b => {
                    let (reg, _, _, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, default_size)?;
                    rsp_acc = acc;
                    let ilen = if op == 0x6b {
                        1
                    } else if op66 && !rex_w {
                        2
                    } else {
                        4
                    };
                    if i + ilen > bytes.len() {
                        return Err("truncated imul imm".to_string());
                    }
                    i += ilen;
                    kind = if reg == 4 {
                        X86InsnKind::WriteRspComputed
                    } else {
                        X86InsnKind::WriteReg(reg, None)
                    };
                }
                0xc0 | 0xc1 | 0xd0..=0xd3 => {
                    let sz = if matches!(op, 0xc0 | 0xd0 | 0xd2) {
                        1
                    } else {
                        default_size
                    };
                    let (_, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    if matches!(op, 0xc0 | 0xc1) {
                        if i >= bytes.len() {
                            return Err("truncated shift imm8".to_string());
                        }
                        i += 1;
                    }
                    kind = if is_reg {
                        if rm == 4 {
                            X86InsnKind::WriteRspComputed
                        } else {
                            X86InsnKind::WriteReg(rm, None)
                        }
                    } else {
                        X86InsnKind::Other
                    };
                }
                0xf6 | 0xf7 => {
                    let sz = if op == 0xf6 { 1 } else { default_size };
                    let (subop, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    let sub = subop & 7;
                    if sub <= 1 {
                        let ilen = if op == 0xf6 {
                            1
                        } else if op66 && !rex_w {
                            2
                        } else {
                            4
                        };
                        if i + ilen > bytes.len() {
                            return Err("truncated test imm".to_string());
                        }
                        i += ilen;
                        kind = X86InsnKind::Other;
                    } else if sub <= 3 {
                        kind = if is_reg {
                            if rm == 4 {
                                X86InsnKind::WriteRspComputed
                            } else {
                                X86InsnKind::WriteReg(rm, None)
                            }
                        } else {
                            X86InsnKind::Other
                        };
                    } else {
                        // mul/imul/div/idiv writes rax/rdx
                        kind = X86InsnKind::WriteReg(0, None);
                    }
                }
                0xfe | 0xff => {
                    let sz = if op == 0xfe { 1 } else { 8 };
                    let (subop, rm, is_reg, acc) =
                        decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                    rsp_acc = acc;
                    let sub = subop & 7;
                    kind = match (op, sub) {
                        (0xff, 2) => X86InsnKind::CallIndirect,
                        (0xff, 4) => X86InsnKind::JmpIndirect,
                        (0xff, 6) => X86InsnKind::PushOther,
                        (_, 0 | 1) if is_reg => {
                            if rm == 4 {
                                X86InsnKind::WriteRspComputed
                            } else {
                                X86InsnKind::WriteReg(rm, None)
                            }
                        }
                        _ => X86InsnKind::Other,
                    };
                }
                0x0f => {
                    if i >= bytes.len() {
                        return Err("truncated 0F opcode".to_string());
                    }
                    let op2 = bytes[i];
                    i += 1;
                    match op2 {
                        0x05 => kind = X86InsnKind::Syscall,
                        0x0b => kind = X86InsnKind::Other,
                        0x1e | 0x1f | 0xae => {
                            let (_, _, _, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 8)?;
                            rsp_acc = acc;
                            kind = X86InsnKind::Other;
                        }
                        0x80..=0x8f => {
                            if i + 4 > bytes.len() {
                                return Err("truncated jcc rel32".to_string());
                            }
                            let rel = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
                            i += 4;
                            kind = X86InsnKind::JccRel(rel);
                        }
                        0x90..=0x9f => {
                            let (_, rm, is_reg, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 1)?;
                            rsp_acc = acc;
                            kind = if is_reg {
                                X86InsnKind::WriteReg(rm, None)
                            } else {
                                X86InsnKind::Other
                            };
                        }
                        0x40..=0x4f | 0xaf | 0xb6 | 0xb7 | 0xb8 | 0xbc..=0xbf => {
                            let sz = match op2 {
                                0xb6 | 0xbe => 1,
                                0xb7 | 0xbf => 2,
                                _ => default_size,
                            };
                            let (reg, _, _, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                            rsp_acc = acc;
                            kind = if reg == 4 {
                                X86InsnKind::WriteRspComputed
                            } else {
                                X86InsnKind::WriteReg(reg, None)
                            };
                        }
                        0xa3 | 0xab | 0xb3 | 0xbb => {
                            let (_, rm, is_reg, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, default_size)?;
                            rsp_acc = acc;
                            kind = if op2 != 0xa3 && is_reg {
                                X86InsnKind::WriteReg(rm, None)
                            } else {
                                X86InsnKind::Other
                            };
                        }
                        0xba | 0xa4 | 0xac => {
                            let (_, rm, is_reg, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, default_size)?;
                            rsp_acc = acc;
                            if i >= bytes.len() {
                                return Err("truncated 0F imm8".to_string());
                            }
                            i += 1;
                            kind = if is_reg {
                                X86InsnKind::WriteReg(rm, None)
                            } else {
                                X86InsnKind::Other
                            };
                        }
                        0xb0 | 0xb1 | 0xc0 | 0xc1 => {
                            let sz = if matches!(op2, 0xb0 | 0xc0) {
                                1
                            } else {
                                default_size
                            };
                            let (reg, rm, is_reg, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                            rsp_acc = acc;
                            kind = if is_reg {
                                X86InsnKind::XchgRegs(reg, rm)
                            } else {
                                X86InsnKind::WriteReg(reg, None)
                            };
                        }
                        0x38 => {
                            if i >= bytes.len() {
                                return Err("truncated 0F 38".to_string());
                            }
                            i += 1;
                            let (_, _, _, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 16)?;
                            rsp_acc = acc;
                            kind = X86InsnKind::Other;
                        }
                        0x3a => {
                            if i >= bytes.len() {
                                return Err("truncated 0F 3A".to_string());
                            }
                            i += 1;
                            let (_, _, _, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 16)?;
                            rsp_acc = acc;
                            if i >= bytes.len() {
                                return Err("truncated 0F 3A imm8".to_string());
                            }
                            i += 1;
                            kind = X86InsnKind::Other;
                        }
                        0xc8..=0xcf => {
                            let r = (op2 - 0xc8) | (rex_b << 3);
                            kind = X86InsnKind::WriteReg(r, None);
                        }
                        // SSE / SSE2 scalar & packed operations
                        0x10..=0x17
                        | 0x28..=0x2f
                        | 0x51..=0x5f
                        | 0x60..=0x6f
                        | 0x74..=0x76
                        | 0x7e
                        | 0x7f
                        | 0xd4..=0xdf
                        | 0xe0..=0xff => {
                            let sz = if f2 || f3 { 8 } else { 16 };
                            let (reg, rm, is_reg, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, sz)?;
                            rsp_acc = acc;
                            // cvttsd2si (f2 0f 2c) / movq r64, xmm (66 0f 7e) writes GPR
                            kind = if (f2 && op2 == 0x2c) || (f3 && op2 == 0x2c) {
                                X86InsnKind::WriteReg(reg, None)
                            } else if op66 && op2 == 0x7e && is_reg {
                                X86InsnKind::WriteReg(rm, None)
                            } else {
                                X86InsnKind::Other
                            };
                        }
                        0x70..=0x73 | 0xc2 | 0xc4..=0xc6 => {
                            let (_, _, _, acc) =
                                decode_modrm(bytes, &mut i, rex_b, rex_x, rex_r, 16)?;
                            rsp_acc = acc;
                            if i >= bytes.len() {
                                return Err("truncated SSE imm8".to_string());
                            }
                            i += 1;
                            kind = X86InsnKind::Other;
                        }
                        _ => {
                            return Err(format!("unsupported 0F {op2:02x} at +{start:#x}"));
                        }
                    }
                }
                _ => {
                    return Err(format!("unsupported opcode {op:02x} at +{start:#x}"));
                }
            }
            out.push(DecodedX86Op {
                offset: start,
                size: i - start,
                kind,
                rsp_access: rsp_acc,
            });
        }
        Ok(out)
    }

    #[derive(Clone)]
    struct TalState {
        depth: i32,
        regs: [Option<u8>; 16], // Some(r) means holds caller's value of register r
        slots: BTreeMap<i32, Option<u8>>,
    }

    fn tal_compile(view: &DomainView, opt: usize) -> Result<TalCode, String> {
        let opts = crate::native::options(opt)?;
        let encoded = hi_kernel::encode_module_data(&view.data);
        let core_hash = Hash::bytes(&encoded);
        let (lir_mod, mut report) =
            hi_mir::compile_to_lir((*view.data).clone(), core_hash, &opts)
                .map_err(|e| format!("tal compile: {e}"))?;
        let obj = hi_encode::encode_object(&lir_mod).map_err(|e| format!("tal encode: {e}"))?;
        hi_encode::validate_machine(&lir_mod, &obj, &mut report)
            .map_err(|e| format!("tal validate: {e}"))?;
        hi_encode::validate_cf_protect(&lir_mod, &obj, &mut report)
            .map_err(|e| format!("tal cf-protect: {e}"))?;
        view.note_refused(report.changes_refused);
        let globals = if lir_mod.heap { vec![14, 15] } else { Vec::new() };
        Ok(TalCode { obj, globals })
    }

    fn tal_check_code(code: &TalCode) -> Result<Vec<TalInterface>, String> {
        let func_by_offset: DetHashMap<usize, &str> = code
            .obj
            .funcs
            .iter()
            .map(|f| (f.offset, f.name.as_str()))
            .collect();
        let reloc_by_offset: DetHashMap<usize, &str> = code
            .obj
            .relocs
            .iter()
            .map(|r| (r.offset, r.symbol.as_str()))
            .collect();
        let saved_regs: Vec<u8> = CALLEE_SAVED_REGS
            .iter()
            .copied()
            .filter(|r| !code.globals.contains(r))
            .collect();

        let mut out = Vec::with_capacity(code.obj.funcs.len());
        for fm in &code.obj.funcs {
            let is_entry = !code.obj.entry.is_empty() && fm.name == code.obj.entry;
            let slice = &code.obj.text[fm.offset..fm.offset + fm.size];
            let insns = decode_x86_func(slice)
                .map_err(|e| format!("tal: {}: decode: {e}", fm.name))?;
            let idx_by_off: DetHashMap<usize, usize> = insns
                .iter()
                .enumerate()
                .map(|(i, ins)| (ins.offset, i))
                .collect();

            // Collect intra-function branch target indices as labels.
            let mut label_targets: BTreeSet<usize> = BTreeSet::new();
            for ins in &insns {
                match ins.kind {
                    X86InsnKind::JmpRel(rel) | X86InsnKind::JccRel(rel) => {
                        let next_rel = (ins.offset + ins.size) as isize + rel as isize;
                        if next_rel >= 0
                            && (next_rel as usize) < fm.size
                            && let Some(&ti) = idx_by_off.get(&(next_rel as usize))
                        {
                            label_targets.insert(ti);
                        }
                    }
                    _ => {}
                }
            }

            let mut entry_regs = [None; 16];
            for &r in &saved_regs {
                entry_regs[r as usize] = Some(r);
            }
            let entry_state = TalState {
                depth: 0,
                regs: entry_regs,
                slots: BTreeMap::new(),
            };
            let mut at: BTreeMap<usize, TalState> = BTreeMap::new();
            at.insert(0, entry_state);
            let mut work = vec![0usize];
            let mut saves: BTreeSet<u8> = BTreeSet::new();
            let mut calls: BTreeSet<String> = BTreeSet::new();
            let mut frame = 0i32;

            let check_return = |s: &TalState, idx: usize| -> Result<(), String> {
                if s.depth != 0 {
                    return Err(format!(
                        "tal: {}: +{:#x}: leaves the function with {} bytes on its stack",
                        fm.name, insns[idx].offset, s.depth
                    ));
                }
                for &r in &saved_regs {
                    if s.regs[r as usize] != Some(r) {
                        return Err(format!(
                            "tal: {}: +{:#x}: leaves the function with the callee-saved {} not restored",
                            fm.name, insns[idx].offset, X86_REG_NAMES[r as usize]
                        ));
                    }
                }
                Ok(())
            };

            let merge = |target: usize,
                         s: &TalState,
                         at: &mut BTreeMap<usize, TalState>,
                         work: &mut Vec<usize>|
             -> Result<(), String> {
                if let Some(old) = at.get_mut(&target) {
                    if old.depth != s.depth {
                        return Err(format!(
                            "tal: {}: +{:#x}: stack types disagree at a join: depth {} and {}",
                            fm.name, insns[target].offset, old.depth, s.depth
                        ));
                    }
                    let mut changed = false;
                    for &r in &saved_regs {
                        if old.regs[r as usize] != s.regs[r as usize] && old.regs[r as usize].is_some()
                        {
                            old.regs[r as usize] = None;
                            changed = true;
                        }
                    }
                    let drop_keys: Vec<i32> = old
                        .slots
                        .iter()
                        .filter(|&(d, v)| s.slots.get(d) != Some(v))
                        .map(|(&d, _)| d)
                        .collect();
                    if !drop_keys.is_empty() {
                        for d in drop_keys {
                            old.slots.remove(&d);
                        }
                        changed = true;
                    }
                    if changed {
                        work.push(target);
                    }
                    Ok(())
                } else {
                    at.insert(target, s.clone());
                    work.push(target);
                    Ok(())
                }
            };

            while let Some(start) = work.pop() {
                let mut s = at[&start].clone();
                let mut eax_imm: Option<i64> = None;
                let mut i = start;
                while i < insns.len() {
                    if i != start && label_targets.contains(&i) {
                        merge(i, &s, &mut at, &mut work)?;
                        break;
                    }
                    let ins = &insns[i];
                    frame = frame.max(s.depth);
                    if let Some((disp, sz, simple)) = ins.rsp_access {
                        if !simple {
                            return Err(format!(
                                "tal: {}: +{:#x}: a computed stack address",
                                fm.name, ins.offset
                            ));
                        }
                        if !is_entry && (disp + sz > s.depth || disp < -RED_ZONE) {
                            return Err(format!(
                                "tal: {}: +{:#x}: stack access at rsp{disp:+} outside the frame of {} bytes",
                                fm.name, ins.offset, s.depth
                            ));
                        }
                    }
                    match ins.kind {
                        X86InsnKind::PushReg(r) => {
                            s.depth += 8;
                            let held = s.regs[r as usize];
                            s.slots.insert(s.depth, held);
                            if held == Some(r) && saved_regs.contains(&r) {
                                saves.insert(r);
                            }
                        }
                        X86InsnKind::PushOther => {
                            s.depth += 8;
                            s.slots.insert(s.depth, None);
                        }
                        X86InsnKind::PopReg(r) => {
                            if s.depth < 8 {
                                return Err(format!(
                                    "tal: {}: +{:#x}: pop below the frame",
                                    fm.name, ins.offset
                                ));
                            }
                            if saved_regs.contains(&r) {
                                s.regs[r as usize] = s.slots.get(&s.depth).copied().flatten();
                            }
                            s.slots.remove(&s.depth);
                            s.depth -= 8;
                        }
                        X86InsnKind::PopMem => {
                            return Err(format!(
                                "tal: {}: +{:#x}: pop into memory",
                                fm.name, ins.offset
                            ));
                        }
                        X86InsnKind::SubRsp(n) => {
                            s.depth += n;
                        }
                        X86InsnKind::AddRsp(n) => {
                            if n > s.depth && !is_entry {
                                return Err(format!(
                                    "tal: {}: +{:#x}: releases {n} bytes of a {}-byte frame",
                                    fm.name, ins.offset, s.depth
                                ));
                            }
                            s.depth -= n;
                        }
                        X86InsnKind::LeaRsp(disp) => {
                            s.depth -= disp;
                        }
                        X86InsnKind::AndRsp => {
                            if !is_entry {
                                return Err(format!(
                                    "tal: {}: +{:#x}: the stack pointer is replaced",
                                    fm.name, ins.offset
                                ));
                            }
                        }
                        X86InsnKind::WriteRspComputed => {
                            if !is_entry {
                                return Err(format!(
                                    "tal: {}: +{:#x}: the stack pointer is replaced",
                                    fm.name, ins.offset
                                ));
                            }
                        }
                        X86InsnKind::WriteReg(r, imm) => {
                            if saved_regs.contains(&r) {
                                s.regs[r as usize] = None;
                            }
                            if r == 0 {
                                eax_imm = imm;
                            }
                        }
                        X86InsnKind::XchgRegs(a, b) => {
                            if saved_regs.contains(&a) {
                                s.regs[a as usize] = None;
                            }
                            if saved_regs.contains(&b) {
                                s.regs[b as usize] = None;
                            }
                            if a == 0 || b == 0 {
                                eax_imm = None;
                            }
                        }
                        X86InsnKind::Ret => {
                            check_return(&s, i)?;
                            break;
                        }
                        X86InsnKind::Syscall => {
                            if matches!(eax_imm, Some(0xe7 | 0x3c)) {
                                break;
                            }
                            eax_imm = None;
                        }
                        X86InsnKind::CallRel(rel) => {
                            let abs_target = (fm.offset + ins.offset + ins.size) as isize + rel as isize;
                            if let Some(&sym) = reloc_by_offset.get(&(fm.offset + ins.offset + ins.size - 4))
                            {
                                calls.insert(sym.to_string());
                            } else if abs_target >= 0
                                && let Some(&fname) = func_by_offset.get(&(abs_target as usize))
                            {
                                calls.insert(fname.to_string());
                            }
                            eax_imm = None;
                        }
                        X86InsnKind::CallIndirect => {
                            return Err(format!(
                                "tal: {}: +{:#x}: an indirect call",
                                fm.name, ins.offset
                            ));
                        }
                        X86InsnKind::JmpRel(rel) => {
                            let local_target = (ins.offset + ins.size) as isize + rel as isize;
                            let abs_target = (fm.offset + ins.offset + ins.size) as isize + rel as isize;
                            if local_target >= 0
                                && (local_target as usize) < fm.size
                                && let Some(&ti) = idx_by_off.get(&(local_target as usize))
                            {
                                merge(ti, &s, &mut at, &mut work)?;
                            } else if abs_target >= 0
                                && let Some(&fname) = func_by_offset.get(&(abs_target as usize))
                            {
                                check_return(&s, i)?;
                                calls.insert(fname.to_string());
                            } else if let Some(&sym) =
                                reloc_by_offset.get(&(fm.offset + ins.offset + ins.size - 4))
                            {
                                check_return(&s, i)?;
                                calls.insert(sym.to_string());
                            } else {
                                return Err(format!(
                                    "tal: {}: +{:#x}: a jump without a static target",
                                    fm.name, ins.offset
                                ));
                            }
                            break;
                        }
                        X86InsnKind::JmpIndirect => {
                            return Err(format!(
                                "tal: {}: +{:#x}: a jump without a static target",
                                fm.name, ins.offset
                            ));
                        }
                        X86InsnKind::JccRel(rel) => {
                            let local_target = (ins.offset + ins.size) as isize + rel as isize;
                            if local_target >= 0
                                && (local_target as usize) < fm.size
                                && let Some(&ti) = idx_by_off.get(&(local_target as usize))
                            {
                                merge(ti, &s, &mut at, &mut work)?;
                            } else {
                                return Err(format!(
                                    "tal: {}: +{:#x}: a conditional jump outside the function",
                                    fm.name, ins.offset
                                ));
                            }
                        }
                        X86InsnKind::Other => {}
                    }
                    i += 1;
                }
            }

            let mut labels = BTreeMap::new();
            for &li in &label_targets {
                let Some(st) = at.get(&li) else {
                    return Err(format!(
                        "tal: {}: +{:#x}: the label is unreachable from the entry",
                        fm.name, insns[li].offset
                    ));
                };
                labels.insert(format!(".L{:x}", insns[li].offset), st.depth);
            }
            let saves_names: Vec<String> = saved_regs
                .iter()
                .filter(|r| saves.contains(r))
                .map(|&r| X86_REG_NAMES[r as usize].to_string())
                .collect();
            out.push(TalInterface {
                name: fm.name.clone(),
                frame: frame.max(0) as usize,
                saves: saves_names,
                labels,
                calls: calls.into_iter().collect(),
            });
        }
        Ok(out)
    }

    fn new_pcc_evidence(md: &ModuleData, code: &TalCode, itfs: Vec<TalInterface>) -> PccEvidence {
        let mut certs: Vec<String> = md
            .certificates
            .iter()
            .map(|c| c.content_hash().to_string())
            .collect();
        certs.sort();
        let mut chain_bytes = Vec::new();
        for c in &certs {
            chain_bytes.extend_from_slice(c.as_bytes());
        }
        PccEvidence {
            code: Hash::bytes(&code.obj.text).to_string(),
            interfaces: itfs,
            certificates: certs,
            chain: Hash::bytes(&chain_bytes).to_string(),
        }
    }

    fn write_pcc_object(e: &PccEvidence) -> Result<Vec<u8>, String> {
        let desc = serde_json::to_vec(e).map_err(|err| err.to_string())?;
        let name = b"HILANG\0";
        let mut note = Vec::with_capacity(12 + name.len() + desc.len() + 8);
        note.extend_from_slice(&(name.len() as u32).to_le_bytes());
        note.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        note.extend_from_slice(&PCC_NOTE_TYPE.to_le_bytes());
        note.extend_from_slice(name);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }
        note.extend_from_slice(&desc);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }
        let mut obj = LinkObject::new("pcc.o", EM_X86_64, 0, 0);
        obj.add_section(LinkSection {
            name: ".note.hilang.pcc".to_string(),
            sh_type: SHT_NOTE,
            flags: SHF_ALLOC,
            data: note,
            size: 0,
            align: 4,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        obj.write_elf().map_err(|err| err.to_string())
    }

    fn read_pcc_object(bytes: &[u8]) -> Result<PccEvidence, String> {
        let o = LinkObject::read_elf("pcc.o", bytes).map_err(|err| err.to_string())?;
        let Some(idx) = o.section_index(".note.hilang.pcc") else {
            return Err("tal: the object has no PCC note".to_string());
        };
        let sec = &o.sections[idx];
        if sec.sh_type != SHT_NOTE {
            return Err("tal: the object has no PCC note".to_string());
        }
        let data = &sec.data;
        if data.len() < 12 {
            return Err("tal: truncated PCC note".to_string());
        }
        let namesz = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let descsz = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let typ = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let at = 12 + ((namesz + 3) & !3);
        const WANT: &[u8] = b"HILANG\0";
        if typ != PCC_NOTE_TYPE
            || namesz != WANT.len()
            || data.len() < 12 + namesz
            || &data[12..12 + namesz] != WANT
            || at + descsz > data.len()
        {
            return Err("tal: foreign or malformed PCC note".to_string());
        }
        serde_json::from_slice(&data[at..at + descsz]).map_err(|err| format!("tal: PCC note: {err}"))
    }

    fn pcc_object(view: &DomainView) -> Result<(Vec<u8>, PccEvidence), String> {
        let code = tal_compile(view, 2)?;
        let itfs = tal_check_code(&code)?;
        let ev = new_pcc_evidence(&view.data, &code, itfs);
        let obj = write_pcc_object(&ev)?;
        let back = read_pcc_object(&obj)?;
        let want = new_pcc_evidence(&view.data, &code, Vec::new());
        if back.code != want.code {
            return Err("tal: the PCC evidence describes other code".to_string());
        }
        if back.chain != want.chain || back.certificates.len() != want.certificates.len() {
            return Err("tal: the PCC certificate chain is not the module's".to_string());
        }
        let recheck = tal_check_code(&code)?;
        if recheck != back.interfaces {
            return Err(
                "tal: the code does not check against the interfaces in the PCC note".to_string(),
            );
        }
        Ok((obj, ev))
    }

    fn run_tal_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let pcc = view.attributed("pcc");
        if pcc.is_empty() {
            return Ok(None);
        }
        let code = tal_compile(view, 2).map_err(|e| diagnostic(TAL_CODE, pcc[0].span, e))?;
        let itfs = tal_check_code(&code).map_err(|e| diagnostic(TAL_CODE, pcc[0].span, e))?;
        let mut record = BTreeMap::new();
        record.insert("functions".to_string(), CborValue::Uint(itfs.len() as u64));
        record.insert(
            "code".to_string(),
            CborValue::Uint(code.obj.text.len() as u64),
        );
        for itf in itfs {
            record.insert(
                itf.name,
                cbor_map([
                    ("frame", CborValue::Uint(itf.frame as u64)),
                    ("saves", cbor_str_vec(&itf.saves)),
                    ("calls", cbor_str_vec(&itf.calls)),
                ]),
            );
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    fn run_pcc_emit(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if view.attributed("pcc").is_empty() {
            return Ok(None);
        }
        let (obj, e) = pcc_object(view).map_err(DomainError::Message)?;
        Ok(Some(DomainOutcome::checked(cbor_map([
            ("object_bytes", CborValue::Uint(obj.len() as u64)),
            ("chain", CborValue::Text(e.chain)),
            ("code", CborValue::Text(e.code)),
            ("functions", CborValue::Uint(e.interfaces.len() as u64)),
            ("certificates", CborValue::Uint(e.certificates.len() as u64)),
        ]))))
    }

    fn emit_pcc(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (obj, _) = pcc_object(view).map_err(DomainError::Message)?;
        Ok(obj)
    }

    // --- Type-Level Checks (`types`: Subtyping, Lenses, Reversibility, Quotients, AARA) ---

    const TYPES_CODE: &str = "domain-types";
    const LENS_TYPE: &str = "std::lens::Lens";
    const SAMPLE_DOMAIN: &[i64] = &[-2, -1, 0, 1, 3];

    fn ctor_fields(mut ty: Option<&Term>) -> Vec<&Binding> {
        let mut out = Vec::new();
        while let Some(t) = ty
            && t.kind == TermKind::Pi
        {
            for b in &t.binds {
                if b.mult != Mult::Erased {
                    out.push(b);
                }
            }
            ty = t.args.first();
        }
        out
    }

    fn is_structure(d: &Decl) -> bool {
        d.kind == "data" && d.has_modifier("structure") && d.ctors.len() == 1
    }

    fn strip_refine(mut t: Option<&Term>) -> (Option<&Term>, Vec<String>) {
        let mut preds = Vec::new();
        while let Some(cur) = t
            && cur.kind == TermKind::Refine
            && !cur.args.is_empty()
        {
            if let Some(ref f) = cur.formula {
                preds.push(f.to_string());
            }
            t = cur.args.first();
        }
        (t, preds)
    }

    fn check_struct_subtype(
        view: &DomainView,
        s: &Decl,
        t: &Decl,
        assumed: &mut DetHashSet<(String, String)>,
    ) -> Result<(), String> {
        if s.name == t.name || !assumed.insert((s.name.clone(), t.name.clone())) {
            return Ok(());
        }
        let have: DetHashMap<&str, &Binding> = ctor_fields(s.ctors[0].ty.as_deref())
            .into_iter()
            .map(|f| (f.name.as_str(), f))
            .collect();
        for f in ctor_fields(t.ctors[0].ty.as_deref()) {
            let Some(&g) = have.get(f.name.as_str()) else {
                return Err(format!("it has no field {}", f.name));
            };
            check_field_subtype(view, g.ty.as_deref(), f.ty.as_deref(), assumed)
                .map_err(|e| format!("field {}: {e}", f.name))?;
        }
        Ok(())
    }

    fn check_field_subtype(
        view: &DomainView,
        a: Option<&Term>,
        b: Option<&Term>,
        assumed: &mut DetHashSet<(String, String)>,
    ) -> Result<(), String> {
        let (ab, ap) = strip_refine(a);
        let (bb, bp) = strip_refine(b);
        let (Some(ab), Some(bb)) = (ab, bb) else {
            return Err("a field has no type".to_string());
        };
        for p in bp {
            if !ap.iter().any(|x| x == &p) {
                let a_str = a.map_or_else(String::new, ToString::to_string);
                return Err(format!("{a_str} does not imply {p}"));
            }
        }
        if ab.kind == TermKind::Con && bb.kind == TermKind::Con {
            if ab.name == bb.name || (ab.name == "Nat" && bb.name == "Int") {
                return Ok(());
            }
            if let (Some(sd), Some(td)) = (view.decl(&ab.name), view.decl(&bb.name))
                && is_structure(sd)
                && is_structure(td)
            {
                return check_struct_subtype(view, sd, td, assumed);
            }
            return Err(format!("{ab} is not a subtype of {bb}"));
        }
        if ab.to_string() != bb.to_string() {
            let a_str = a.map_or_else(String::new, ToString::to_string);
            let b_str = b.map_or_else(String::new, ToString::to_string);
            return Err(format!("{a_str} is not a subtype of {b_str}"));
        }
        Ok(())
    }

    fn run_row_subtyping(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let sub_decls = view.attributed("subtype");
        if sub_decls.is_empty() {
            return Ok(None);
        }
        let mut record = BTreeMap::new();
        for d in sub_decls {
            let Some(super_name) = attr_arg(d, "subtype") else {
                continue;
            };
            let t = view.decl(&super_name);
            if !is_structure(d) || t.is_none_or(|td| !is_structure(td)) {
                return Err(diagnostic(
                    TYPES_CODE,
                    d.span,
                    format!("@[subtype({super_name})] relates two structures"),
                )
                .into());
            }
            let t = t.unwrap();
            let mut assumed = det_set();
            if let Err(e) = check_struct_subtype(view, d, t, &mut assumed) {
                return Err(diagnostic(
                    TYPES_CODE,
                    d.span,
                    format!("{} is not a subtype of {}: {e}", d.name, t.name),
                )
                .into());
            }
            record.insert(
                d.name.clone(),
                cbor_map([
                    ("super", CborValue::Text(t.name.clone())),
                    ("kind", CborValue::Text("record".to_string())),
                ]),
            );
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    fn sample_structure(d: &Decl, dom: &[i64]) -> Result<Vec<Value>, String> {
        if !is_structure(d) {
            return Err(format!("{} is not a structure", d.name));
        }
        let fs = ctor_fields(d.ctors[0].ty.as_deref());
        let mut choices: Vec<Vec<Value>> = Vec::with_capacity(fs.len());
        for f in &fs {
            let (b, _) = strip_refine(f.ty.as_deref());
            let Some(b) = b.filter(|x| x.kind == TermKind::Con) else {
                return Err(format!(
                    "field {} of {} is not Int, Nat or Bool",
                    f.name, d.name
                ));
            };
            match b.name.as_str() {
                "Int" | "Nat" => {
                    let mut c = Vec::new();
                    for &x in dom {
                        if b.name == "Nat" && x < 0 {
                            continue;
                        }
                        c.push(Value::int(x, Span::ZERO));
                    }
                    choices.push(c);
                }
                "Bool" => {
                    choices.push(vec![
                        Value::bool(false, Span::ZERO),
                        Value::bool(true, Span::ZERO),
                    ]);
                }
                _ => {
                    return Err(format!(
                        "field {} of {} is not Int, Nat or Bool",
                        f.name, d.name
                    ));
                }
            }
        }
        let mut out = Vec::new();
        let mut cur = vec![Value::default(); fs.len()];
        fn rec(
            i: usize,
            choices: &[Vec<Value>],
            cur: &mut [Value],
            ctor_name: &str,
            out: &mut Vec<Value>,
        ) {
            if i == choices.len() {
                out.push(Value::ctor(ctor_name, cur.to_vec(), Span::ZERO));
                return;
            }
            for c in &choices[i] {
                cur[i] = c.clone();
                rec(i + 1, choices, cur, ctor_name, out);
            }
        }
        rec(0, &choices, &mut cur, &d.ctors[0].name, &mut out);
        Ok(out)
    }

    fn type_args(t: Option<&Term>) -> &[Term] {
        match t {
            Some(x) if x.kind == TermKind::App && !x.args.is_empty() => &x.args[1..],
            Some(x) if x.kind == TermKind::Con => &x.args,
            _ => &[],
        }
    }

    fn values_of_type(view: &DomainView, t: &Term) -> Result<Vec<Value>, String> {
        let (b, _) = strip_refine(Some(t));
        let Some(b) = b.filter(|x| x.kind == TermKind::Con) else {
            return Err(format!("{t} is not a type the check samples"));
        };
        match b.name.as_str() {
            "Int" | "Nat" => Ok(SAMPLE_DOMAIN
                .iter()
                .copied()
                .filter(|&x| b.name != "Nat" || x >= 0)
                .map(|x| Value::int(x, Span::ZERO))
                .collect()),
            "Bool" => Ok(vec![
                Value::bool(false, Span::ZERO),
                Value::bool(true, Span::ZERO),
            ]),
            _ => {
                let Some(d) = view.decl(&b.name) else {
                    return Err(format!("{t} is not a type the check samples"));
                };
                sample_structure(d, SAMPLE_DOMAIN)
            }
        }
    }

    fn values_equal(a: &Value, b: &Value) -> bool {
        let ka = if a.kind == ValueKind::Nat {
            ValueKind::Int
        } else {
            a.kind
        };
        let kb = if b.kind == ValueKind::Nat {
            ValueKind::Int
        } else {
            b.kind
        };
        if ka != kb
            || a.int != b.int
            || a.bool_val != b.bool_val
            || a.str_val != b.str_val
            || a.name != b.name
            || a.fields.len() != b.fields.len()
        {
            return false;
        }
        a.fields
            .iter()
            .zip(&b.fields)
            .all(|(x, y)| values_equal(x, y))
    }

    fn show_val(v: &Value) -> String {
        match v.kind {
            ValueKind::Int | ValueKind::Nat => v.int.to_string(),
            ValueKind::Bool => v.bool_val.to_string(),
            ValueKind::Ctor => {
                let mut parts = vec![short_name(&v.name).to_string()];
                for f in &v.fields {
                    parts.push(show_val(f));
                }
                format!("({})", parts.join(" "))
            }
            _ => v.to_string(),
        }
    }

    fn run_lens_law_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let globals = view.globals_of_type(LENS_TYPE);
        if globals.is_empty() {
            return Ok(None);
        }
        let r = ValueReader::new(view, TYPES_CODE);
        let mut record = BTreeMap::new();
        for g in globals {
            let at = g.decl.span;
            let args = type_args(g.decl.result.as_deref());
            if !g.constant || args.len() != 2 {
                return Err(diagnostic(
                    TYPES_CODE,
                    at,
                    format!(
                        "{} must be a constant lens of a whole and a part type",
                        g.decl.name
                    ),
                )
                .into());
            }
            let get = r.field(&g.value, "get", at)?;
            let put = r.field(&g.value, "put", at)?;
            let wholes = values_of_type(view, &args[0])
                .map_err(|e| diagnostic(TYPES_CODE, at, format!("{}: {e}", g.decl.name)))?;
            let parts = values_of_type(view, &args[1])
                .map_err(|e| diagnostic(TYPES_CODE, at, format!("{}: {e}", g.decl.name)))?;
            let mut ev = view.evaluator();
            let mut apply = |f: &Value, xs: &[Value]| -> Result<Value, CoreDiagnostic> {
                ev.apply(f.clone(), xs).ok_or_else(|| {
                    diagnostic(
                        TYPES_CODE,
                        at,
                        format!("{} does not evaluate on {xs:?}", g.decl.name),
                    )
                })
            };
            let mut cases = 0u64;
            for s in &wholes {
                let a = apply(&get, std::slice::from_ref(s))?;
                let back = apply(&put, &[s.clone(), a])?;
                if !values_equal(&back, s) {
                    return Err(diagnostic(
                        TYPES_CODE,
                        at,
                        format!(
                            "{} breaks GetPut: put s (get s) = {} for s = {}",
                            g.decl.name,
                            show_val(&back),
                            show_val(s)
                        ),
                    )
                    .into());
                }
                for x in &parts {
                    let s2 = apply(&put, &[s.clone(), x.clone()])?;
                    let got = apply(&get, std::slice::from_ref(&s2))?;
                    if !values_equal(&got, x) {
                        return Err(diagnostic(
                            TYPES_CODE,
                            at,
                            format!(
                                "{} breaks PutGet: get (put s {}) = {} for s = {}",
                                g.decl.name,
                                show_val(x),
                                show_val(&got),
                                show_val(s)
                            ),
                        )
                        .into());
                    }
                    for y in &parts {
                        let s3 = apply(&put, &[s2.clone(), y.clone()])?;
                        let direct = apply(&put, &[s.clone(), y.clone()])?;
                        if !values_equal(&s3, &direct) {
                            return Err(diagnostic(
                                TYPES_CODE,
                                at,
                                format!(
                                    "{} breaks PutPut: put (put s {}) {} ≠ put s {} for s = {}",
                                    g.decl.name,
                                    show_val(x),
                                    show_val(y),
                                    show_val(y),
                                    show_val(s)
                                ),
                            )
                            .into());
                        }
                        cases += 1;
                    }
                }
            }
            record.insert(g.decl.name.clone(), CborValue::Uint(cases));
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    fn run_reversible_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let rev_decls = view.attributed("reversible");
        if rev_decls.is_empty() {
            return Ok(None);
        }
        let mut record = BTreeMap::new();
        for d in rev_decls {
            let Some(inv) = attr_arg(d, "reversible") else {
                continue;
            };
            let Some(id) = view.decl(&inv).filter(|x| x.kind == "fn") else {
                return Err(diagnostic(
                    TYPES_CODE,
                    d.span,
                    format!("@[reversible({inv})]: {inv} is not a function"),
                )
                .into());
            };
            if d.params.len() != 1 || d.params[0].ty.is_none() {
                return Err(diagnostic(
                    TYPES_CODE,
                    d.span,
                    format!("{}: a reversible function takes one state", d.name),
                )
                .into());
            }
            let states = values_of_type(view, d.params[0].ty.as_deref().unwrap())
                .map_err(|e| diagnostic(TYPES_CODE, d.span, format!("{}: {e}", d.name)))?;
            let mut ev = view.evaluator();
            let fv = Value {
                kind: ValueKind::Global,
                name: d.name.clone(),
                ..Value::default()
            };
            let gv = Value {
                kind: ValueKind::Global,
                name: id.name.clone(),
                ..Value::default()
            };
            for s in &states {
                for (first, second) in [(&fv, &gv), (&gv, &fv)] {
                    let Some(y) = ev.apply(first.clone(), std::slice::from_ref(s)) else {
                        return Err(diagnostic(
                            TYPES_CODE,
                            d.span,
                            format!("{} does not evaluate on {}", first.name, show_val(s)),
                        )
                        .into());
                    };
                    let back = ev.apply(second.clone(), std::slice::from_ref(&y));
                    if back.as_ref().is_none_or(|b| !values_equal(b, s)) {
                        let back_str = back
                            .as_ref()
                            .map_or_else(|| "<err>".to_string(), show_val);
                        return Err(diagnostic(
                            TYPES_CODE,
                            d.span,
                            format!(
                                "{} is not reversible: {} ({} {}) = {back_str}",
                                d.name,
                                second.name,
                                first.name,
                                show_val(s)
                            ),
                        )
                        .into());
                    }
                }
            }
            record.insert(d.name.clone(), CborValue::Uint(states.len() as u64));
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    // --- Quotients (`cubical-check`) via Pugh's Omega Test ---

    #[derive(Clone)]
    struct LinearForm {
        coef: Vec<i64>,
        c: i64,
    }

    impl LinearForm {
        fn add(&self, b: &Self, k: i64) -> Self {
            let mut coef = self.coef.clone();
            for (slot, &bc) in coef.iter_mut().zip(&b.coef) {
                *slot += k * bc;
            }
            Self {
                coef,
                c: self.c + k * b.c,
            }
        }
    }

    fn dfg_affine(g: &Dfg, i: usize, vars: &[usize], n: usize) -> Option<LinearForm> {
        let node = &g.nodes[i];
        match node.kind {
            DfgKind::Const => Some(LinearForm {
                coef: vec![0; n],
                c: node.value,
            }),
            DfgKind::Param => {
                let k = g.params.iter().position(|&p| p == i)?;
                let mut coef = vec![0; n];
                coef[vars[k]] = 1;
                Some(LinearForm { coef, c: 0 })
            }
            DfgKind::Prim if node.args.len() == 2 => {
                let a = dfg_affine(g, node.args[0], vars, n)?;
                let b = dfg_affine(g, node.args[1], vars, n)?;
                match node.op.as_str() {
                    "+" => Some(a.add(&b, 1)),
                    "-" => Some(a.add(&b, -1)),
                    "*" => {
                        if a.coef.iter().all(|&c| c == 0) {
                            Some(LinearForm {
                                coef: vec![0; n],
                                c: 0,
                            }
                            .add(&b, a.c))
                        } else if b.coef.iter().all(|&c| c == 0) {
                            Some(LinearForm {
                                coef: vec![0; n],
                                c: 0,
                            }
                            .add(&a, b.c))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn dfg_conditions(g: &Dfg, i: usize, vars: &[usize], n: usize) -> Option<Vec<Constraint>> {
        let node = &g.nodes[i];
        if node.kind != DfgKind::Prim || node.args.len() != 2 {
            return None;
        }
        if matches!(node.op.as_str(), "&&" | "∧") {
            let mut a = dfg_conditions(g, node.args[0], vars, n)?;
            let b = dfg_conditions(g, node.args[1], vars, n)?;
            a.extend(b);
            return Some(a);
        }
        let l = dfg_affine(g, node.args[0], vars, n)?;
        let r = dfg_affine(g, node.args[1], vars, n)?;
        let d = l.add(&r, -1);
        let neg_coef: Vec<i64> = d.coef.iter().map(|&c| -c).collect();
        match node.op.as_str() {
            "=" | "==" => Some(vec![Constraint::eq(d.coef, d.c)]),
            "≥" | ">=" => Some(vec![Constraint::ge(d.coef, d.c)]),
            ">" => Some(vec![Constraint::ge(d.coef, d.c - 1)]),
            "≤" | "<=" => Some(vec![Constraint::ge(neg_coef, -d.c)]),
            "<" => Some(vec![Constraint::ge(neg_coef, -d.c - 1)]),
            _ => None,
        }
    }

    fn presburger_valid_eq(hyps: &[Constraint], d: &LinearForm, n: usize) -> Result<bool, String> {
        for sign in [1i64, -1i64] {
            let coef: Vec<i64> = d.coef.iter().map(|&c| sign * c).collect();
            let mut cons = hyps.to_vec();
            cons.push(Constraint::ge(coef, sign * d.c - 1));
            let p = Problem::with_constraints(n, cons);
            if p.satisfiable().map_err(|e| e.to_string())? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn presburger_implied(hyps: &[Constraint], c: &Constraint, n: usize) -> bool {
        let make_neg = |sign: i64, k: i64| -> Constraint {
            let coef: Vec<i64> = c.coef.iter().map(|&x| sign * x).collect();
            Constraint::ge(coef, sign * c.const_ + k)
        };
        let negs = if c.eq {
            vec![make_neg(1, -1), make_neg(-1, -1)]
        } else {
            vec![make_neg(-1, -1)]
        };
        for x in negs {
            let mut cons = hyps.to_vec();
            cons.push(x);
            let p = Problem::with_constraints(n, cons);
            match p.satisfiable() {
                Ok(false) => {}
                _ => return false,
            }
        }
        true
    }

    fn run_cubical_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let qdecls = view.attributed("quotient");
        if qdecls.is_empty() {
            return Ok(None);
        }
        let mut record = BTreeMap::new();
        for d in qdecls {
            let Some(rel_name) = attr_arg(d, "quotient") else {
                continue;
            };
            let fail = |msg: String| -> DomainError {
                diagnostic(TYPES_CODE, d.span, format!("{}: {msg}", d.name)).into()
            };
            let Some(rd) = view.decl(&rel_name) else {
                return Err(fail(format!("@[quotient({rel_name})] names no relation")));
            };
            let fg = Dfg::build(&view.data, d).map_err(|e| fail(e.to_string()))?;
            let rg = Dfg::build(&view.data, rd).map_err(|e| fail(e.to_string()))?;
            let k = fg.params.len();
            if rg.params.len() != 2 * k {
                return Err(fail(format!(
                    "the relation {rel_name} takes {} values, two tuples of {k}",
                    rg.params.len()
                )));
            }
            let n = 2 * k;
            let xs: Vec<usize> = (0..k).collect();
            let ys: Vec<usize> = (k..2 * k).collect();
            let mut xy = xs.clone();
            xy.extend_from_slice(&ys);
            let Some(rel) = dfg_conditions(&rg, rg.result, &xy, n) else {
                return Err(fail(format!(
                    "the relation {rel_name} is not a conjunction of linear comparisons"
                )));
            };
            let Some(fx) = dfg_affine(&fg, fg.result, &xs, n) else {
                return Err(fail("its result is not linear in its parameters".to_string()));
            };
            let Some(fy) = dfg_affine(&fg, fg.result, &ys, n) else {
                return Err(fail("its result is not linear in its parameters".to_string()));
            };
            let ok = presburger_valid_eq(&rel, &fx.add(&fy, -1), n).map_err(fail)?;
            if !ok {
                return Err(fail(format!(
                    "it does not respect {rel_name}: two related arguments give different results"
                )));
            }
            let mut xx = xs.clone();
            xx.extend_from_slice(&xs);
            if let Some(refl) = dfg_conditions(&rg, rg.result, &xx, n) {
                for c in &refl {
                    if !presburger_implied(&[], c, n) {
                        return Err(fail(format!("{rel_name} is not reflexive")));
                    }
                }
            }
            let mut yx = ys.clone();
            yx.extend_from_slice(&xs);
            if let Some(swapped) = dfg_conditions(&rg, rg.result, &yx, n) {
                for c in &swapped {
                    if !presburger_implied(&rel, c, n) {
                        return Err(fail(format!("{rel_name} is not symmetric")));
                    }
                }
            }
            record.insert(
                d.name.clone(),
                cbor_map([
                    ("relation", CborValue::Text(rel_name)),
                    ("paths", CborValue::Uint(3)),
                    ("erasable", CborValue::Bool(true)),
                ]),
            );
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(cbor_str_map(&record))))
    }

    // --- Univariate Binomial AARA (`aara-infer`) ---

    #[derive(Clone, Default)]
    struct AaraPath {
        cost: i64,
        calls: Vec<String>,
    }

    struct AaraEq<'a> {
        decl: &'a Decl,
        nil_cost: i64,
        cons_paths: Vec<AaraPath>,
        unbounded: String,
    }

    fn list_param(d: &Decl) -> Option<usize> {
        let body = d.body.as_deref()?;
        if body.kind != TermKind::Match || body.args.len() != 1 || body.args[0].kind != TermKind::Var
        {
            return None;
        }
        let scrut = &body.args[0].name;
        for (i, p) in d.params.iter().enumerate() {
            if p.name == *scrut {
                let (b, _) = strip_refine(p.ty.as_deref());
                if let Some(bt) = b
                    && short_name(type_head(bt)) == "List"
                {
                    return Some(i);
                }
            }
        }
        None
    }

    fn alt_paths(mut xs: Vec<AaraPath>, ys: Vec<AaraPath>) -> Vec<AaraPath> {
        for y in ys {
            if let Some(slot) = xs.iter_mut().find(|p| p.calls == y.calls) {
                slot.cost = slot.cost.max(y.cost);
            } else {
                xs.push(y);
            }
        }
        xs
    }

    fn seq_paths(xs: Vec<AaraPath>, ys: Vec<AaraPath>) -> Vec<AaraPath> {
        let mut out = Vec::new();
        for x in &xs {
            for y in &ys {
                let mut calls = x.calls.clone();
                calls.extend(y.calls.iter().cloned());
                calls.sort();
                out = alt_paths(
                    out,
                    vec![AaraPath {
                        cost: x.cost + y.cost,
                        calls,
                    }],
                );
            }
        }
        out
    }

    fn aara_paths(
        t: Option<&Term>,
        tail: &str,
        fns: &DetHashMap<String, usize>,
        unbounded: &mut String,
    ) -> Vec<AaraPath> {
        let Some(t) = t else {
            return vec![AaraPath::default()];
        };
        match t.kind {
            TermKind::If if t.args.len() == 3 => {
                let cond = aara_paths(Some(&t.args[0]), tail, fns, unbounded);
                let th = aara_paths(Some(&t.args[1]), tail, fns, unbounded);
                let el = aara_paths(Some(&t.args[2]), tail, fns, unbounded);
                return seq_paths(cond, alt_paths(th, el));
            }
            TermKind::Match => {
                let mut ps = vec![AaraPath::default()];
                for s in &t.args {
                    ps = seq_paths(ps, aara_paths(Some(s), tail, fns, unbounded));
                }
                let mut arms = Vec::new();
                for c in &t.cases {
                    arms = alt_paths(arms, aara_paths(c.body.as_deref(), tail, fns, unbounded));
                }
                return if arms.is_empty() {
                    ps
                } else {
                    seq_paths(ps, arms)
                };
            }
            _ => {}
        }
        let mut ps = vec![AaraPath::default()];
        match t.kind {
            TermKind::Prim => ps[0].cost += 1,
            TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                let head = &t.args[0].name;
                if let Some(&k) = fns.get(head) {
                    let rt: Vec<&Term> = t.args[1..].iter().filter(|x| !x.is_type()).collect();
                    if !tail.is_empty()
                        && k < rt.len()
                        && rt[k].kind == TermKind::Var
                        && rt[k].name == tail
                    {
                        ps[0].calls.push(head.clone());
                        for (i, x) in rt.iter().enumerate() {
                            if i != k {
                                ps = seq_paths(ps, aara_paths(Some(x), tail, fns, unbounded));
                            }
                        }
                        return ps;
                    }
                    if unbounded.is_empty() {
                        *unbounded = format!(
                            "{head} is applied to a list whose length the analysis does not know"
                        );
                    }
                }
                ps[0].cost += 1;
            }
            _ => {}
        }
        for x in &t.args {
            if !x.is_type() {
                ps = seq_paths(ps, aara_paths(Some(x), tail, fns, unbounded));
            }
        }
        for c in &t.cases {
            ps = seq_paths(ps, aara_paths(c.body.as_deref(), tail, fns, unbounded));
        }
        ps
    }

    fn aara_equations(view: &DomainView) -> Vec<AaraEq<'_>> {
        let mut cands = Vec::new();
        let mut names: DetHashMap<String, usize> = det_map();
        for d in &view.data.decls {
            if d.kind == "fn"
                && d.body.is_some()
                && !d.name.contains("::")
                && let Some(lp) = list_param(d)
            {
                names.insert(d.name.clone(), lp);
                cands.push(d);
            }
        }
        let mut out = Vec::with_capacity(cands.len());
        for d in cands {
            let mut eq = AaraEq {
                decl: d,
                nil_cost: 0,
                cons_paths: Vec::new(),
                unbounded: String::new(),
            };
            if let Some(body) = d.body.as_deref() {
                for c in &body.cases {
                    let Some(pat) = c.pattern.as_ref() else {
                        continue;
                    };
                    if pat.kind != PatternKind::Ctor {
                        continue;
                    }
                    match short_name(&pat.name) {
                        "Nil" => {
                            for p in aara_paths(c.body.as_deref(), "", &names, &mut eq.unbounded) {
                                eq.nil_cost = eq.nil_cost.max(p.cost);
                            }
                        }
                        "Cons" => {
                            let args = if pat.implicit <= pat.args.len() {
                                &pat.args[pat.implicit..]
                            } else {
                                &pat.args[..]
                            };
                            let tail = if args.len() == 2 && args[1].kind == PatternKind::Var {
                                args[1].name.as_str()
                            } else {
                                ""
                            };
                            eq.cons_paths =
                                aara_paths(c.body.as_deref(), tail, &names, &mut eq.unbounded);
                        }
                        _ => {}
                    }
                }
            }
            out.push(eq);
        }
        out
    }

    fn add_poly(a: &[i64], b: &[i64]) -> Vec<i64> {
        let n = a.len().max(b.len());
        let mut out = vec![0i64; n];
        for (i, slot) in out.iter_mut().enumerate() {
            if i < a.len() {
                *slot += a[i];
            }
            if i < b.len() {
                *slot += b[i];
            }
        }
        out
    }

    fn max_poly(a: &[i64], b: &[i64]) -> Vec<i64> {
        let n = a.len().max(b.len());
        let mut out = vec![0i64; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let av = a.get(i).copied().unwrap_or(0);
            let bv = b.get(i).copied().unwrap_or(0);
            *slot = av.max(bv);
        }
        out
    }

    fn eval_binomial(cs: &[i64], n: usize) -> i64 {
        let mut p = 0i64;
        let mut binom = 1i64;
        for (i, &c) in cs.iter().enumerate() {
            if i > 0 {
                binom = binom * ((n as i64) - (i as i64) + 1) / (i as i64);
            }
            p += c * binom;
        }
        p
    }

    fn run_aara_infer(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let eqs = aara_equations(view);
        if eqs.is_empty() {
            return Ok(None);
        }
        let by_name: DetHashMap<&str, &AaraEq<'_>> =
            eqs.iter().map(|e| (e.decl.name.as_str(), e)).collect();
        let mut bounds: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        let mut unbounded: BTreeMap<String, String> = BTreeMap::new();
        let mut state: DetHashMap<String, u8> = det_map();

        fn solve(
            f: &str,
            by_name: &DetHashMap<&str, &AaraEq<'_>>,
            bounds: &mut BTreeMap<String, Vec<i64>>,
            unbounded: &mut BTreeMap<String, String>,
            state: &mut DetHashMap<String, u8>,
        ) -> bool {
            match state.get(f).copied().unwrap_or(0) {
                1 => {
                    unbounded.insert(
                        f.to_string(),
                        "its cost recurrence is mutually recursive on the same list".to_string(),
                    );
                    return false;
                }
                2 => return !unbounded.contains_key(f),
                _ => {}
            }
            state.insert(f.to_string(), 1);
            let e = by_name[f];
            if !e.unbounded.is_empty() {
                unbounded.insert(f.to_string(), e.unbounded.clone());
                state.insert(f.to_string(), 2);
                return false;
            }
            let mut q = vec![e.nil_cost];
            for p in &e.cons_paths {
                let mut self_calls = 0usize;
                let mut sum = vec![p.cost];
                for g in &p.calls {
                    if g == f {
                        self_calls += 1;
                        continue;
                    }
                    if !solve(g, by_name, bounds, unbounded, state) {
                        unbounded
                            .entry(f.to_string())
                            .or_insert_with(|| format!("it calls {g}, which has no bound"));
                        state.insert(f.to_string(), 2);
                        return false;
                    }
                    sum = add_poly(&sum, &bounds[g]);
                }
                match self_calls {
                    0 => q = max_poly(&q, &sum),
                    1 => {
                        let mut shifted = Vec::with_capacity(sum.len() + 1);
                        shifted.push(0);
                        shifted.extend_from_slice(&sum);
                        q = max_poly(&q, &shifted);
                    }
                    _ => {
                        unbounded.insert(
                            f.to_string(),
                            format!(
                                "a path calls {f} {self_calls} times on the tail: its cost is exponential in the length"
                            ),
                        );
                        state.insert(f.to_string(), 2);
                        return false;
                    }
                }
            }
            while q.len() > 1 && *q.last().unwrap() == 0 {
                q.pop();
            }
            bounds.insert(f.to_string(), q);
            state.insert(f.to_string(), 2);
            true
        }

        let mut names: Vec<&str> = eqs.iter().map(|e| e.decl.name.as_str()).collect();
        names.sort_unstable();
        for f in &names {
            solve(f, &by_name, &mut bounds, &mut unbounded, &mut state);
        }

        let mut worst: DetHashMap<String, Vec<i64>> = det_map();
        fn worst_case(
            f: &str,
            by_name: &DetHashMap<&str, &AaraEq<'_>>,
            memo: &mut DetHashMap<String, Vec<i64>>,
        ) -> Vec<i64> {
            if let Some(v) = memo.get(f) {
                return v.clone();
            }
            const N: usize = 24;
            let e = by_name[f];
            let mut vals = vec![0i64; N + 1];
            vals[0] = e.nil_cost;
            let mut callees: DetHashMap<String, Vec<i64>> = det_map();
            for p in &e.cons_paths {
                for g in &p.calls {
                    if g != f && !callees.contains_key(g) {
                        callees.insert(g.clone(), worst_case(g, by_name, memo));
                    }
                }
            }
            for n in 1..=N {
                for p in &e.cons_paths {
                    let mut c = p.cost;
                    for g in &p.calls {
                        if g == f {
                            c += vals[n - 1];
                        } else {
                            c += callees[g][n - 1];
                        }
                    }
                    vals[n] = vals[n].max(c);
                }
            }
            memo.insert(f.to_string(), vals.clone());
            vals
        }

        for &f in &names {
            if let Some(cs) = bounds.get(f) {
                let vals = worst_case(f, &by_name, &mut worst);
                for (n, &c) in vals.iter().enumerate() {
                    let p = eval_binomial(cs, n);
                    if p < c {
                        return Err(DomainError::Message(format!(
                            "types: the potential {cs:?} of {f} gives {p} at length {n}, below its worst-case cost {c}"
                        )));
                    }
                }
            }
        }

        let mut fields = BTreeMap::new();
        for (f, cs) in bounds {
            fields.insert(
                f,
                serde_json::to_value(&cs).unwrap_or(serde_json::Value::Null),
            );
        }
        for (f, why) in unbounded {
            fields.insert(f, serde_json::Value::String(format!("no bound: {why}")));
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    // --- Semantic Tooling (`sem`: NbE, AbsInt, SymExec, K-Semantics) ---

    const SEM_CODE: &str = "domain-sem";
    const SYM_BOX: i64 = 16;
    const MAX_PATHS: usize = 64;
    const MAX_NBE_UNFOLDS: usize = 1 << 14;
    const MAX_NBE_DEPTH: usize = 128;

    fn total_fns(md: &ModuleData) -> Vec<&Decl> {
        md.decls
            .iter()
            .filter(|d| {
                d.kind == "fn"
                    && d.body.is_some()
                    && !d.params.is_empty()
                    && d.has_modifier("total")
                    && d.effect.is_empty()
                    && !d.name.contains("::")
            })
            .collect()
    }

    // Smart-unfolding NbE normalizer over CORE for `nbe-normalize` (mirrors
    // Lean 4 smart δ-unfolding & `internal/core/nbe.go`):
    // - Neutral `if` / `match` increment `self.stuck` and defer branch evaluation
    //   until read-back (`quote`).
    // - Defining-function δ-unfolding reverts to the folded neutral call whenever
    //   evaluating the body gets stuck on a neutral argument, keeping recursive
    //   definitions folded instead of exponentially unrolling them.
    #[derive(Clone)]
    struct StuckIfData {
        cond: NbeVal,
        then_t: Term,
        else_t: Term,
        env: BTreeMap<String, NbeVal>,
    }

    #[derive(Clone)]
    struct StuckMatchData {
        scrut: NbeVal,
        cases: Vec<hi_kernel::ast::Case>,
        env: BTreeMap<String, NbeVal>,
    }

    #[derive(Clone)]
    struct LamData {
        params: Vec<String>,
        body: Term,
        env: BTreeMap<String, NbeVal>,
    }

    #[derive(Clone)]
    enum NbeVal {
        Neu(String),
        Lit(String),
        Prim(String, Vec<NbeVal>),
        Ctor(String, Vec<NbeVal>),
        Pair(Vec<NbeVal>),
        Inl(Box<NbeVal>),
        Inr(Box<NbeVal>),
        StuckIf(Box<StuckIfData>),
        StuckMatch(Box<StuckMatchData>),
        Lam(Box<LamData>),
    }

    struct NbeEval<'a> {
        defs: DetHashMap<&'a str, &'a Decl>,
        ctors: DetHashSet<&'a str>,
        stuck: usize,
        unfolds: usize,
        depth: usize,
    }

    impl<'a> NbeEval<'a> {
        fn new(md: &'a ModuleData) -> Self {
            let mut defs = det_map();
            let mut ctors = det_set();
            for d in &md.decls {
                if d.kind == "fn"
                    && d.body.is_some()
                    && d.has_modifier("total")
                    && d.effect.is_empty()
                {
                    defs.insert(d.name.as_str(), d);
                } else if d.kind == "data" {
                    for c in &d.ctors {
                        ctors.insert(c.name.as_str());
                    }
                }
            }
            Self {
                defs,
                ctors,
                stuck: 0,
                unfolds: MAX_NBE_UNFOLDS,
                depth: 0,
            }
        }

        fn eval(&mut self, t: &Term, env: &BTreeMap<String, NbeVal>) -> NbeVal {
            if self.depth >= MAX_NBE_DEPTH {
                self.stuck += 1;
                return NbeVal::Neu(t.to_string());
            }
            self.depth += 1;
            let res = self.eval_inner(t, env);
            self.depth -= 1;
            res
        }

        fn eval_inner(&mut self, t: &Term, env: &BTreeMap<String, NbeVal>) -> NbeVal {
            match t.kind {
                TermKind::Var => {
                    if let Some(v) = env.get(&t.name) {
                        return v.clone();
                    }
                    if self.ctors.contains(t.name.as_str()) {
                        return NbeVal::Ctor(t.name.clone(), Vec::new());
                    }
                    if let Some(&d) = self.defs.get(t.name.as_str())
                        && d.params.is_empty()
                        && self.unfolds > 0
                        && let Some(body) = d.body.as_deref()
                    {
                        self.unfolds -= 1;
                        let saved = self.stuck;
                        let v = self.eval(body, &BTreeMap::new());
                        if self.stuck == saved {
                            return v;
                        }
                        self.stuck = saved;
                    }
                    NbeVal::Neu(t.name.clone())
                }
                TermKind::Lit => NbeVal::Lit(t.text.clone()),
                TermKind::Unit => NbeVal::Lit("()".to_string()),
                TermKind::Prod => {
                    let elems = t.args.iter().map(|a| self.eval(a, env)).collect();
                    NbeVal::Pair(elems)
                }
                TermKind::Proj if !t.args.is_empty() => {
                    let v = self.eval(&t.args[0], env);
                    let idx = t.value as usize;
                    if let NbeVal::Pair(ref elems) = v
                        && idx >= 1
                        && idx <= elems.len()
                    {
                        return elems[idx - 1].clone();
                    }
                    let q = self.quote(&v);
                    NbeVal::Neu(format!("{q}.{}", t.value))
                }
                TermKind::Inl if !t.args.is_empty() => {
                    NbeVal::Inl(Box::new(self.eval(&t.args[0], env)))
                }
                TermKind::Inr if !t.args.is_empty() => {
                    NbeVal::Inr(Box::new(self.eval(&t.args[0], env)))
                }
                TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                    let v = self.eval(&t.args[0], env);
                    let mut inner = env.clone();
                    inner.insert(t.binds[0].name.clone(), v);
                    self.eval(&t.args[1], &inner)
                }
                TermKind::If if t.args.len() == 3 => {
                    let c = self.eval(&t.args[0], env);
                    if let NbeVal::Lit(ref s) = c {
                        if s == "true" {
                            return self.eval(&t.args[1], env);
                        }
                        if s == "false" {
                            return self.eval(&t.args[2], env);
                        }
                    }
                    self.stuck += 1;
                    NbeVal::StuckIf(Box::new(StuckIfData {
                        cond: c,
                        then_t: t.args[1].clone(),
                        else_t: t.args[2].clone(),
                        env: env.clone(),
                    }))
                }
                TermKind::Match if !t.args.is_empty() => {
                    let scrut = self.eval(&t.args[0], env);
                    if let Some(reduced) = self.try_iota(&t.cases, &scrut, env) {
                        return reduced;
                    }
                    self.stuck += 1;
                    NbeVal::StuckMatch(Box::new(StuckMatchData {
                        scrut,
                        cases: t.cases.clone(),
                        env: env.clone(),
                    }))
                }
                TermKind::Prim => {
                    let args: Vec<NbeVal> = t.args.iter().map(|a| self.eval(a, env)).collect();
                    if args.len() == 2
                        && let (NbeVal::Lit(la), NbeVal::Lit(lb)) = (&args[0], &args[1])
                        && let (Ok(a), Ok(b)) = (la.parse::<i64>(), lb.parse::<i64>())
                    {
                        match t.name.as_str() {
                            "+" => {
                                if let Some(n) = a.checked_add(b) {
                                    return NbeVal::Lit(n.to_string());
                                }
                            }
                            "-" => {
                                if let Some(n) = a.checked_sub(b) {
                                    return NbeVal::Lit(n.to_string());
                                }
                            }
                            "*" => {
                                if let Some(n) = a.checked_mul(b) {
                                    return NbeVal::Lit(n.to_string());
                                }
                            }
                            "=" | "==" | "≡" => return NbeVal::Lit((a == b).to_string()),
                            "≠" | "!=" => return NbeVal::Lit((a != b).to_string()),
                            "<" => return NbeVal::Lit((a < b).to_string()),
                            "≤" | "<=" => return NbeVal::Lit((a <= b).to_string()),
                            ">" => return NbeVal::Lit((a > b).to_string()),
                            "≥" | ">=" => return NbeVal::Lit((a >= b).to_string()),
                            _ => {}
                        }
                    }
                    NbeVal::Prim(t.name.clone(), args)
                }
                TermKind::Lam if t.args.len() == 1 => NbeVal::Lam(Box::new(LamData {
                    params: t.binds.iter().map(|b| b.name.clone()).collect(),
                    body: t.args[0].clone(),
                    env: env.clone(),
                })),
                TermKind::App if !t.args.is_empty() => {
                    if t.args[0].kind == TermKind::Var
                        && self.ctors.contains(t.args[0].name.as_str())
                    {
                        let args: Vec<NbeVal> =
                            t.args[1..].iter().map(|a| self.eval(a, env)).collect();
                        return NbeVal::Ctor(t.args[0].name.clone(), args);
                    }
                    if t.args[0].kind == TermKind::Var
                        && let Some(&d) = self.defs.get(t.args[0].name.as_str())
                        && d.params.len() == t.args.len() - 1
                        && self.unfolds > 0
                        && let Some(body) = d.body.as_deref()
                    {
                        let args: Vec<NbeVal> =
                            t.args[1..].iter().map(|a| self.eval(a, env)).collect();
                        self.unfolds -= 1;
                        let saved = self.stuck;
                        let mut callee = BTreeMap::new();
                        for (p, a) in d.params.iter().zip(&args) {
                            callee.insert(p.name.clone(), a.clone());
                        }
                        let v = self.eval(body, &callee);
                        if self.stuck == saved {
                            return v;
                        }
                        // Smart unfolding: body got stuck on a neutral, keep folded.
                        self.stuck = saved;
                        let mut parts = Vec::with_capacity(1 + args.len());
                        parts.push(d.name.clone());
                        for a in &args {
                            parts.push(self.quote(a));
                        }
                        return NbeVal::Neu(format!("({})", parts.join(" ")));
                    }
                    let f = self.eval(&t.args[0], env);
                    let args: Vec<NbeVal> =
                        t.args[1..].iter().map(|a| self.eval(a, env)).collect();
                    if let NbeVal::Lam(ref lam) = f
                        && lam.params.len() == args.len()
                    {
                        let mut next_clo = lam.env.clone();
                        for (p, a) in lam.params.iter().zip(args) {
                            next_clo.insert(p.clone(), a);
                        }
                        return self.eval(&lam.body, &next_clo);
                    }
                    if let NbeVal::Ctor(ref cname, ref cargs) = f {
                        let mut combined = cargs.clone();
                        combined.extend(args);
                        return NbeVal::Ctor(cname.clone(), combined);
                    }
                    let mut parts = vec![self.quote(&f)];
                    for a in &args {
                        parts.push(self.quote(a));
                    }
                    NbeVal::Neu(format!("({})", parts.join(" ")))
                }
                _ => NbeVal::Neu(t.to_string()),
            }
        }

        fn try_iota(
            &mut self,
            cases: &[hi_kernel::ast::Case],
            scrut: &NbeVal,
            env: &BTreeMap<String, NbeVal>,
        ) -> Option<NbeVal> {
            match scrut {
                NbeVal::Ctor(..)
                | NbeVal::Lit(..)
                | NbeVal::Pair(..)
                | NbeVal::Inl(..)
                | NbeVal::Inr(..) => {}
                _ => return None,
            }
            for c in cases {
                let Some(body) = c.body.as_deref() else {
                    continue;
                };
                let mut bound = Vec::new();
                match Self::match_pat(c.pattern.as_ref(), scrut, &mut bound) {
                    Some(true) => {
                        let mut inner = env.clone();
                        for (k, v) in bound {
                            inner.insert(k, v);
                        }
                        return Some(self.eval(body, &inner));
                    }
                    Some(false) => continue,
                    None => return None,
                }
            }
            None
        }

        fn match_pat(
            pat: Option<&hi_kernel::ast::Pattern>,
            v: &NbeVal,
            out: &mut Vec<(String, NbeVal)>,
        ) -> Option<bool> {
            let Some(p) = pat else {
                return Some(true);
            };
            match p.kind {
                PatternKind::Wildcard => Some(true),
                PatternKind::Var => {
                    out.push((p.name.clone(), v.clone()));
                    Some(true)
                }
                PatternKind::Literal => {
                    if let NbeVal::Lit(s) = v {
                        Some(s == &p.lit)
                    } else {
                        None
                    }
                }
                PatternKind::Ctor => {
                    if let NbeVal::Lit(s) = v
                        && s == "()"
                        && p.args.is_empty()
                        && (p.name == "()" || p.name == "Unit")
                    {
                        return Some(true);
                    }
                    let NbeVal::Ctor(cname, cargs) = v else {
                        return match v {
                            NbeVal::Lit(_) | NbeVal::Inl(_) | NbeVal::Inr(_) => Some(false),
                            _ => None,
                        };
                    };
                    if cname != &p.name {
                        return Some(false);
                    }
                    let start = cargs.len().saturating_sub(p.args.len());
                    let runtime = &cargs[start..];
                    if runtime.len() != p.args.len() {
                        return None;
                    }
                    for (sub_p, sub_v) in p.args.iter().zip(runtime) {
                        if !Self::match_pat(Some(sub_p), sub_v, out)? {
                            return Some(false);
                        }
                    }
                    Some(true)
                }
                PatternKind::Inl => {
                    let NbeVal::Inl(inner) = v else {
                        return if matches!(v, NbeVal::Inr(_)) {
                            Some(false)
                        } else {
                            None
                        };
                    };
                    if p.args.is_empty() {
                        Some(true)
                    } else {
                        Self::match_pat(Some(&p.args[0]), inner, out)
                    }
                }
                PatternKind::Inr => {
                    let NbeVal::Inr(inner) = v else {
                        return if matches!(v, NbeVal::Inl(_)) {
                            Some(false)
                        } else {
                            None
                        };
                    };
                    if p.args.is_empty() {
                        Some(true)
                    } else {
                        Self::match_pat(Some(&p.args[0]), inner, out)
                    }
                }
                PatternKind::Tuple => {
                    let NbeVal::Pair(elems) = v else {
                        return None;
                    };
                    if elems.len() != p.args.len() {
                        return Some(false);
                    }
                    for (sub_p, sub_v) in p.args.iter().zip(elems) {
                        if !Self::match_pat(Some(sub_p), sub_v, out)? {
                            return Some(false);
                        }
                    }
                    Some(true)
                }
            }
        }

        fn quote(&mut self, v: &NbeVal) -> String {
            match v {
                NbeVal::Neu(s) | NbeVal::Lit(s) => s.clone(),
                NbeVal::Prim(op, args) => {
                    let qs: Vec<String> = args.iter().map(|a| self.quote(a)).collect();
                    format!("({op} {})", qs.join(" "))
                }
                NbeVal::Ctor(name, args) => {
                    if args.is_empty() {
                        name.clone()
                    } else {
                        let qs: Vec<String> = args.iter().map(|a| self.quote(a)).collect();
                        format!("({name} {})", qs.join(" "))
                    }
                }
                NbeVal::Pair(elems) => {
                    let qs: Vec<String> = elems.iter().map(|a| self.quote(a)).collect();
                    format!("({})", qs.join(", "))
                }
                NbeVal::Inl(inner) => format!("(inl {})", self.quote(inner)),
                NbeVal::Inr(inner) => format!("(inr {})", self.quote(inner)),
                NbeVal::StuckIf(data) => {
                    let qc = self.quote(&data.cond);
                    let tv = self.eval(&data.then_t, &data.env);
                    let qt = self.quote(&tv);
                    let ev = self.eval(&data.else_t, &data.env);
                    let qe = self.quote(&ev);
                    format!("(if {qc} {qt} {qe})")
                }
                NbeVal::StuckMatch(data) => {
                    let qs = self.quote(&data.scrut);
                    let mut arms = Vec::with_capacity(data.cases.len());
                    for c in &data.cases {
                        let mut inner = data.env.clone();
                        let mut pvars = Vec::new();
                        if let Some(p) = &c.pattern {
                            collect_pat_vars(p, &mut pvars);
                        }
                        for name in pvars {
                            inner.insert(name.clone(), NbeVal::Neu(name));
                        }
                        let qb = if let Some(body) = c.body.as_deref() {
                            let bv = self.eval(body, &inner);
                            self.quote(&bv)
                        } else {
                            String::new()
                        };
                        arms.push(qb);
                    }
                    format!("(match {qs} {{{}}})", arms.join("; "))
                }
                NbeVal::Lam(lam) => {
                    format!("(λ {} . {})", lam.params.join(" "), lam.body)
                }
            }
        }
    }

    fn collect_pat_vars(p: &hi_kernel::ast::Pattern, out: &mut Vec<String>) {
        if p.kind == PatternKind::Var {
            out.push(p.name.clone());
        }
        for a in &p.args {
            collect_pat_vars(a, out);
        }
    }

    fn run_nbe_normalize(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fns = total_fns(&view.data);
        if fns.is_empty() {
            return Ok(None);
        }
        let mut fields = BTreeMap::new();
        for d in fns {
            let mut ev = NbeEval::new(&view.data);
            let mut env = BTreeMap::new();
            for p in &d.params {
                env.insert(p.name.clone(), NbeVal::Neu(p.name.clone()));
            }
            let val = ev.eval(d.body.as_deref().unwrap(), &env);
            let nf = ev.quote(&val);
            let cost = (MAX_NBE_UNFOLDS - ev.unfolds) as u64;
            fields.insert(
                d.name.clone(),
                serde_json::json!({
                    "norm_cost": cost,
                    "normal_form": nf,
                }),
            );
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    // --- Interval Abstract Interpretation (`absint-precheck`) ---

    #[derive(Debug, Clone, Copy)]
    struct SemInterval {
        lo: i64,
        hi: i64,
    }

    impl SemInterval {
        const TOP: Self = Self {
            lo: i64::MIN,
            hi: i64::MAX,
        };

        fn bounded(self) -> bool {
            self.lo != i64::MIN && self.hi != i64::MAX
        }
    }

    impl fmt::Display for SemInterval {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "[{}, {}]", self.lo, self.hi)
        }
    }

    fn flip_comp(c: CompOp) -> CompOp {
        match c {
            CompOp::Le => CompOp::Ge,
            CompOp::Lt => CompOp::Gt,
            CompOp::Ge => CompOp::Le,
            CompOp::Gt => CompOp::Lt,
            other => other,
        }
    }

    fn apply_bound(iv: &mut SemInterval, a: &Formula, refine: &Term) {
        if a.kind != LogicOp::Atom {
            return;
        }
        let (Some(left), Some(right)) = (&a.left, &a.right) else {
            return;
        };
        let v = refine
            .binds
            .first()
            .map(|b| b.name.as_str())
            .unwrap_or(refine.name.as_str());
        if v.is_empty() {
            return;
        }
        let coef = left.coeff.get(v).copied().unwrap_or(0)
            - right.coeff.get(v).copied().unwrap_or(0);
        if left.coeff.iter().any(|(n, &c)| n != v && c != 0)
            || right.coeff.iter().any(|(n, &c)| n != v && c != 0)
            || !left.terms.is_empty()
            || !right.terms.is_empty()
            || (coef != 1 && coef != -1)
        {
            return;
        }
        let mut k = left.const_val - right.const_val;
        let mut comp = a.comp;
        if coef == -1 {
            k = -k;
            comp = flip_comp(comp);
        }
        let b = -k;
        match comp {
            CompOp::Ge => iv.lo = iv.lo.max(b),
            CompOp::Gt => iv.lo = iv.lo.max(b.saturating_add(1)),
            CompOp::Le => iv.hi = iv.hi.min(b),
            CompOp::Lt => iv.hi = iv.hi.min(b.saturating_sub(1)),
            CompOp::Eq => {
                iv.lo = iv.lo.max(b);
                iv.hi = iv.hi.min(b);
            }
            CompOp::Ne => {}
        }
    }

    fn collect_conjuncts<'a>(f: &'a Formula, out: &mut Vec<&'a Formula>) {
        if f.kind == LogicOp::And {
            for a in &f.args {
                collect_conjuncts(a, out);
            }
        } else {
            out.push(f);
        }
    }

    fn param_interval(b: &Binding) -> SemInterval {
        let mut iv = SemInterval::TOP;
        let mut t = b.ty.as_deref();
        while let Some(cur) = t
            && cur.kind == TermKind::Refine
            && !cur.args.is_empty()
        {
            if let Some(ref f) = cur.formula {
                let mut cs = Vec::new();
                collect_conjuncts(f, &mut cs);
                for a in cs {
                    apply_bound(&mut iv, a, cur);
                }
            }
            t = cur.args.first();
        }
        if let Some(cur) = t
            && cur.kind == TermKind::Con
            && cur.name == "Nat"
        {
            iv.lo = iv.lo.max(0);
        }
        iv
    }

    fn sat_i64(x: f64) -> i64 {
        if x >= i64::MAX as f64 {
            i64::MAX
        } else if x <= i64::MIN as f64 {
            i64::MIN
        } else {
            x as i64
        }
    }

    fn negate_op(op: &str) -> &'static str {
        match op {
            "<" => "≥",
            "≤" | "<=" => ">",
            ">" => "≤",
            "≥" | ">=" => "<",
            "=" | "==" => "≠",
            _ => "?",
        }
    }

    fn mirror_op(op: &str) -> &str {
        match op {
            "<" => ">",
            "≤" | "<=" => "≥",
            ">" => "<",
            "≥" | ">=" => "≤",
            _ => op,
        }
    }

    fn narrow_interval(
        g: &Dfg,
        cond: usize,
        params: &DetHashMap<usize, SemInterval>,
    ) -> (DetHashMap<usize, SemInterval>, DetHashMap<usize, SemInterval>) {
        let c = &g.nodes[cond];
        if c.kind != DfgKind::Prim || c.args.len() != 2 {
            return (params.clone(), params.clone());
        }
        let (mut p, mut k, mut op) = (c.args[0], c.args[1], c.op.as_str());
        if g.nodes[p].kind == DfgKind::Const && g.nodes[k].kind == DfgKind::Param {
            std::mem::swap(&mut p, &mut k);
            op = mirror_op(op);
        }
        if g.nodes[p].kind != DfgKind::Param || g.nodes[k].kind != DfgKind::Const {
            return (params.clone(), params.clone());
        }
        let x = g.nodes[k].value;
        let cut = |op: &str| -> DetHashMap<usize, SemInterval> {
            let mut iv = params.get(&p).copied().unwrap_or(SemInterval::TOP);
            match op {
                "<" => iv.hi = iv.hi.min(x.saturating_sub(1)),
                "≤" | "<=" => iv.hi = iv.hi.min(x),
                ">" => iv.lo = iv.lo.max(x.saturating_add(1)),
                "≥" | ">=" => iv.lo = iv.lo.max(x),
                "=" | "==" => {
                    iv.lo = iv.lo.max(x);
                    iv.hi = iv.hi.min(x);
                }
                _ => return params.clone(),
            }
            let mut out = params.clone();
            out.insert(p, iv);
            out
        };
        (cut(op), cut(negate_op(op)))
    }

    fn prim_interval(op: &str, a: SemInterval, b: SemInterval) -> SemInterval {
        let bool_iv = SemInterval { lo: 0, hi: 1 };
        match op {
            "+" | PRIM_ADD_WRAP => {
                if !a.bounded() || !b.bounded() {
                    return SemInterval::TOP;
                }
                SemInterval {
                    lo: sat_i64(a.lo as f64 + b.lo as f64),
                    hi: sat_i64(a.hi as f64 + b.hi as f64),
                }
            }
            "-" | PRIM_SUB_WRAP => {
                if !a.bounded() || !b.bounded() {
                    return SemInterval::TOP;
                }
                SemInterval {
                    lo: sat_i64(a.lo as f64 - b.hi as f64),
                    hi: sat_i64(a.hi as f64 - b.lo as f64),
                }
            }
            "*" | PRIM_MUL_WRAP => {
                if !a.bounded() || !b.bounded() {
                    return SemInterval::TOP;
                }
                let ps = [
                    a.lo as f64 * b.lo as f64,
                    a.lo as f64 * b.hi as f64,
                    a.hi as f64 * b.lo as f64,
                    a.hi as f64 * b.hi as f64,
                ];
                let lo = ps.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = ps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                SemInterval {
                    lo: sat_i64(lo),
                    hi: sat_i64(hi),
                }
            }
            "<" => {
                if a.hi < b.lo {
                    SemInterval { lo: 1, hi: 1 }
                } else if a.lo >= b.hi {
                    SemInterval { lo: 0, hi: 0 }
                } else {
                    bool_iv
                }
            }
            "≤" | "<=" => {
                if a.hi <= b.lo {
                    SemInterval { lo: 1, hi: 1 }
                } else if a.lo > b.hi {
                    SemInterval { lo: 0, hi: 0 }
                } else {
                    bool_iv
                }
            }
            ">" => prim_interval("<", b, a),
            "≥" | ">=" => prim_interval("≤", b, a),
            "=" | "==" | "≠" | "!=" | "&&" | "||" | "∧" | "∨" => bool_iv,
            _ => SemInterval::TOP,
        }
    }

    fn abstract_eval(
        g: &Dfg,
        i: usize,
        params: &DetHashMap<usize, SemInterval>,
        budget: &mut i32,
    ) -> SemInterval {
        *budget -= 1;
        if *budget < 0 {
            return SemInterval::TOP;
        }
        let n = &g.nodes[i];
        match n.kind {
            DfgKind::Param => params.get(&i).copied().unwrap_or(SemInterval::TOP),
            DfgKind::Const => SemInterval {
                lo: n.value,
                hi: n.value,
            },
            DfgKind::Select if n.args.len() == 3 => {
                let c = abstract_eval(g, n.args[0], params, budget);
                let (then_env, else_env) = narrow_interval(g, n.args[0], params);
                if c.lo == 1 && c.hi == 1 {
                    return abstract_eval(g, n.args[1], &then_env, budget);
                }
                if c.lo == 0 && c.hi == 0 {
                    return abstract_eval(g, n.args[2], &else_env, budget);
                }
                let a = abstract_eval(g, n.args[1], &then_env, budget);
                let b = abstract_eval(g, n.args[2], &else_env, budget);
                SemInterval {
                    lo: a.lo.min(b.lo),
                    hi: a.hi.max(b.hi),
                }
            }
            DfgKind::Prim if n.args.len() == 2 => {
                let a = abstract_eval(g, n.args[0], params, budget);
                let b = abstract_eval(g, n.args[1], params, budget);
                prim_interval(&n.op, a, b)
            }
            _ => SemInterval::TOP,
        }
    }

    fn decided_by_intervals(f: &Formula, ivs: &DetHashMap<String, SemInterval>) -> bool {
        match f.kind {
            LogicOp::True => true,
            LogicOp::And => f.args.iter().all(|a| decided_by_intervals(a, ivs)),
            LogicOp::Atom => {
                let (Some(left), Some(right)) = (&f.left, &f.right) else {
                    return false;
                };
                if !left.terms.is_empty() || !right.terms.is_empty() {
                    return false;
                }
                let mut lo = (left.const_val - right.const_val) as f64;
                let mut hi = lo;
                for (coeff, sign) in [(&left.coeff, 1.0f64), (&right.coeff, -1.0f64)] {
                    for (v, &c) in coeff {
                        let Some(&iv) = ivs.get(v) else {
                            return false;
                        };
                        if !iv.bounded() {
                            return false;
                        }
                        let x = sign * (c as f64) * (iv.lo as f64);
                        let y = sign * (c as f64) * (iv.hi as f64);
                        lo += x.min(y);
                        hi += x.max(y);
                    }
                }
                match f.comp {
                    CompOp::Ge => lo >= 0.0,
                    CompOp::Gt => lo > 0.0,
                    CompOp::Le => hi <= 0.0,
                    CompOp::Lt => hi < 0.0,
                    CompOp::Eq => lo == 0.0 && hi == 0.0,
                    CompOp::Ne => lo > 0.0 || hi < 0.0,
                }
            }
            _ => false,
        }
    }

    fn run_absint_precheck(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut fields = BTreeMap::new();
        for d in total_fns(&view.data) {
            let refined = d
                .params
                .iter()
                .any(|b| b.ty.as_deref().is_some_and(|t| t.kind == TermKind::Refine));
            if !refined {
                continue;
            }
            let Ok(g) = Dfg::build(&view.data, d) else {
                continue;
            };
            let mut ivs: DetHashMap<String, SemInterval> = det_map();
            let mut params: DetHashMap<usize, SemInterval> = det_map();
            let mut names = Vec::new();
            for &p in &g.params {
                let pname = &g.nodes[p].name;
                for b in &d.params {
                    if b.name == *pname {
                        let iv = param_interval(b);
                        ivs.insert(pname.clone(), iv);
                        params.insert(p, iv);
                        names.push(format!("{pname} ∈ {iv}"));
                    }
                }
            }
            let mut budget = 1 << 14;
            let result = abstract_eval(&g, g.result, &params, &mut budget).to_string();
            let mut obligations = 0u64;
            let mut pruned = 0u64;
            for o in &view.data.obligations {
                if o.span.lo < d.span.lo || o.span.hi > d.span.hi {
                    continue;
                }
                let Some(ref formula) = o.formula else {
                    continue;
                };
                obligations += 1;
                if decided_by_intervals(formula, &ivs) {
                    pruned += 1;
                }
            }
            fields.insert(
                d.name.clone(),
                serde_json::json!({
                    "params": names,
                    "result": result,
                    "obligations": obligations,
                    "pruned": pruned,
                }),
            );
        }
        if fields.is_empty() {
            return Ok(None);
        }
        let art = json_to_cbor(&serde_json::Value::Object(
            fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ));
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    // --- Symbolic Execution (`symexec`) ---

    #[derive(Serialize)]
    struct SymPath {
        decisions: BTreeMap<String, bool>,
        witness: Vec<i64>,
        result: i64,
    }

    fn sym_linear(g: &Dfg, i: usize, nparams: usize) -> Option<LinearForm> {
        let vars: Vec<usize> = (0..nparams).collect();
        dfg_affine(g, i, &vars, nparams)
    }

    fn sym_feasible(g: &Dfg, dec: &BTreeMap<usize, bool>, nparams: usize) -> bool {
        let mut cons = Vec::new();
        for (&s, &want) in dec {
            let c = &g.nodes[g.nodes[s].args[0]];
            if c.kind != DfgKind::Prim || c.args.len() != 2 {
                continue;
            }
            let (Some(l), Some(r)) = (
                sym_linear(g, c.args[0], nparams),
                sym_linear(g, c.args[1], nparams),
            ) else {
                continue;
            };
            let d = l.add(&r, -1);
            let neg_coef: Vec<i64> = d.coef.iter().map(|&x| -x).collect();
            let op = if want { c.op.as_str() } else { negate_op(&c.op) };
            match op {
                "≥" | ">=" => cons.push(Constraint::ge(d.coef, d.c)),
                ">" => cons.push(Constraint::ge(d.coef, d.c - 1)),
                "≤" | "<=" => cons.push(Constraint::ge(neg_coef, -d.c)),
                "<" => cons.push(Constraint::ge(neg_coef, -d.c - 1)),
                "=" | "==" => cons.push(Constraint::eq(d.coef, d.c)),
                _ => {}
            }
        }
        let p = Problem::with_constraints(nparams, cons);
        p.satisfiable().unwrap_or(true)
    }

    fn sym_taken(g: &Dfg, dec: &BTreeMap<usize, bool>, args: &[i64]) -> bool {
        for (&s, &want) in dec {
            let sub = Dfg {
                decl: g.decl.clone(),
                params: g.params.clone(),
                nodes: g.nodes.clone(),
                result: g.nodes[s].args[0],
                span: g.span,
            };
            let Some(c) = sub.eval(args) else {
                return false;
            };
            if (c != 0) != want {
                return false;
            }
        }
        true
    }

    fn sym_witness(
        g: &Dfg,
        dec: &BTreeMap<usize, bool>,
        params: &[SemInterval],
    ) -> Option<(Vec<i64>, i64)> {
        let mut args = vec![0i64; params.len()];
        fn rec(
            k: usize,
            g: &Dfg,
            dec: &BTreeMap<usize, bool>,
            params: &[SemInterval],
            args: &mut [i64],
        ) -> Option<(Vec<i64>, i64)> {
            if k == args.len() {
                let r = g.eval(args)?;
                if sym_taken(g, dec, args) {
                    return Some((args.to_vec(), r));
                }
                return None;
            }
            for x in params[k].lo..=params[k].hi {
                args[k] = x;
                if let Some(found) = rec(k + 1, g, dec, params, args) {
                    return Some(found);
                }
            }
            None
        }
        rec(0, g, dec, params, &mut args)
    }

    fn symexec_fn(view: &DomainView, d: &Decl) -> Result<(Vec<SymPath>, usize), CoreDiagnostic> {
        let g = Dfg::build(&view.data, d)?;
        if g.params.len() > 3 {
            return Err(diagnostic(
                SEM_CODE,
                d.span,
                format!("{}: symbolic execution takes at most three parameters", d.name),
            ));
        }
        let mut params = vec![
            SemInterval {
                lo: -SYM_BOX,
                hi: SYM_BOX,
            };
            g.params.len()
        ];
        for (i, &p) in g.params.iter().enumerate() {
            for b in &d.params {
                if b.name == g.nodes[p].name {
                    let iv = param_interval(b);
                    params[i] = SemInterval {
                        lo: iv.lo.max(-SYM_BOX),
                        hi: iv.hi.min(SYM_BOX),
                    };
                }
            }
        }
        let mut all: Vec<BTreeMap<usize, bool>> = Vec::new();
        fn explore(
            g: &Dfg,
            d: &Decl,
            mut stack: Vec<usize>,
            dec: BTreeMap<usize, bool>,
            all: &mut Vec<BTreeMap<usize, bool>>,
        ) -> Result<(), CoreDiagnostic> {
            if all.len() > MAX_PATHS {
                return Err(diagnostic(
                    SEM_CODE,
                    d.span,
                    format!("{} has more than {MAX_PATHS} paths", d.name),
                ));
            }
            let Some(i) = stack.pop() else {
                all.push(dec);
                return Ok(());
            };
            let n = &g.nodes[i];
            if n.kind != DfgKind::Select {
                stack.extend_from_slice(&n.args);
                return explore(g, d, stack, dec, all);
            }
            if let Some(&taken) = dec.get(&i) {
                stack.push(if taken { n.args[1] } else { n.args[2] });
                return explore(g, d, stack, dec, all);
            }
            for taken in [true, false] {
                let mut next = dec.clone();
                next.insert(i, taken);
                let mut next_stack = stack.clone();
                next_stack.push(if taken { n.args[1] } else { n.args[2] });
                next_stack.push(n.args[0]);
                explore(g, d, next_stack, next, all)?;
            }
            Ok(())
        }
        explore(&g, d, vec![g.result], BTreeMap::new(), &mut all)?;

        let mut paths = Vec::new();
        let mut pruned = 0usize;
        for dec in all {
            if !sym_feasible(&g, &dec, g.params.len()) {
                pruned += 1;
                continue;
            }
            let Some((w, r)) = sym_witness(&g, &dec, &params) else {
                pruned += 1;
                continue;
            };
            let decisions = dec
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            paths.push(SymPath {
                decisions,
                witness: w,
                result: r,
            });
        }
        let mut ev = view.evaluator();
        for p in &paths {
            let mut app_args = vec![Term {
                kind: TermKind::Var,
                name: d.name.clone(),
                ty: d.result.clone(),
                ..Term::default()
            }];
            let mut env = det_map();
            for (i, &x) in p.witness.iter().enumerate() {
                let wname = format!("w%{i}");
                env.insert(wname.clone(), Value::int(x, Span::ZERO));
                app_args.push(Term {
                    kind: TermKind::Var,
                    name: wname,
                    ..Term::default()
                });
            }
            let app = Term {
                kind: TermKind::App,
                args: app_args,
                ty: d.result.clone(),
                ..Term::default()
            };
            let got = ev.eval(&app, &env);
            if got.is_none_or(|v| v.int != p.result) {
                return Err(diagnostic(
                    SEM_CODE,
                    d.span,
                    format!(
                        "{}: the witness {} does not replay on CORE",
                        d.name,
                        fmt_go_ints(&p.witness)
                    ),
                ));
            }
        }
        Ok((paths, pruned))
    }

    fn symexec_seeds(view: &DomainView) -> Result<Option<serde_json::Value>, CoreDiagnostic> {
        let fs = view.attributed("fuzz");
        if fs.is_empty() {
            return Ok(None);
        }
        let mut map = serde_json::Map::new();
        for d in fs {
            let (paths, pruned) = symexec_fn(view, d)?;
            map.insert(
                d.name.clone(),
                serde_json::json!({
                    "paths": paths,
                    "pruned": pruned as u64,
                }),
            );
        }
        Ok(Some(serde_json::Value::Object(map)))
    }

    fn run_symexec(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(seeds) = symexec_seeds(view)? else {
            return Ok(None);
        };
        Ok(Some(DomainOutcome::checked(json_to_cbor(&seeds))))
    }

    fn emit_symexec(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let Some(seeds) = symexec_seeds(view)? else {
            return Err(DomainError::Message(
                "--emit symexec needs a @[fuzz] function".to_string(),
            ));
        };
        serde_json::to_vec_pretty(&seeds).map_err(|e| DomainError::Message(e.to_string()))
    }

    // --- K-Style Rewrite Semantics & Differential MIR Oracle (`k-sem-gen`) ---

    fn k_module_name(raw: &str) -> String {
        let mut out = String::new();
        let mut prev_dash = true;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() {
                out.push(ch.to_ascii_uppercase());
                prev_dash = false;
            } else if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        }
        let trimmed = out.trim_matches('-').to_string();
        if trimmed.is_empty() || !trimmed.chars().next().unwrap().is_ascii_alphabetic() {
            format!("HILANG-{trimmed}")
                .trim_end_matches('-')
                .to_string()
        } else {
            trimmed
        }
    }

    fn k_ident(raw: &str) -> String {
        let base = raw.rsplit("::").next().unwrap_or(raw);
        let mut out = String::with_capacity(base.len());
        for ch in base.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        if out.is_empty() {
            "fn_item".to_string()
        } else {
            out
        }
    }

    fn k_var_name(raw: &str) -> String {
        let base = raw.split('%').next().unwrap_or(raw);
        let mut out = String::with_capacity(base.len() + 2);
        for ch in base.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch.to_ascii_uppercase());
            } else {
                out.push('_');
            }
        }
        if out.is_empty() || !out.chars().next().unwrap().is_ascii_alphabetic() {
            format!("V_{out}")
        } else {
            out
        }
    }

    fn k_sort_of_type(ty: Option<&Term>, data_sorts: &BTreeSet<String>) -> String {
        let Some(mut t) = ty else {
            return "Int".to_string();
        };
        while matches!(t.kind, TermKind::Computation | TermKind::Refine) {
            if let Some(inner) = t.args.first() {
                t = inner;
            } else {
                return "Int".to_string();
            }
        }
        match t.kind {
            TermKind::Con => {
                let base = t.name.rsplit("::").next().unwrap_or(&t.name);
                match base {
                    "Int" | "Nat" | "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" => {
                        "Int".to_string()
                    }
                    "Bool" => "Bool".to_string(),
                    "String" => "String".to_string(),
                    "Unit" => "Val".to_string(),
                    other if data_sorts.contains(other) => other.to_string(),
                    _ => "KItem".to_string(),
                }
            }
            TermKind::App => k_sort_of_type(t.args.first(), data_sorts),
            _ => "KItem".to_string(),
        }
    }

    fn k_ctor_arg_sorts(ty: Option<&Term>, data_sorts: &BTreeSet<String>) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = ty;
        while let Some(t) = cur {
            match t.kind {
                TermKind::Computation => cur = t.args.first(),
                TermKind::Pi => {
                    for b in &t.binds {
                        if b.mult != Mult::Erased {
                            out.push(k_sort_of_type(b.ty.as_deref(), data_sorts));
                        }
                    }
                    cur = t.args.first();
                }
                _ => break,
            }
        }
        out
    }

    fn k_pattern(p: Option<&Pattern>, env: &mut BTreeMap<String, String>) -> String {
        let Some(p) = p else {
            return "_".to_string();
        };
        match p.kind {
            PatternKind::Var => {
                if p.name.is_empty() || p.name == "_" {
                    "_".to_string()
                } else {
                    let kv = k_var_name(&p.name);
                    env.insert(p.name.clone(), kv.clone());
                    kv
                }
            }
            PatternKind::Literal => p.lit.clone(),
            PatternKind::Ctor => {
                let args = if p.implicit <= p.args.len() {
                    &p.args[p.implicit..]
                } else {
                    &p.args[..]
                };
                let cname = k_ident(&p.name);
                if args.is_empty() {
                    cname
                } else {
                    let parts: Vec<String> = args.iter().map(|a| k_pattern(Some(a), env)).collect();
                    format!("{cname}({})", parts.join(", "))
                }
            }
            _ => "_".to_string(),
        }
    }

    fn is_k_type_arg(t: &Term) -> bool {
        matches!(t.kind, TermKind::Con | TermKind::Pi | TermKind::Type | TermKind::Prop)
            || (t.kind == TermKind::App
                && t.args.first().is_some_and(is_k_type_arg))
    }

    fn k_term(t: &Term, env: &BTreeMap<String, String>, fn_names: &BTreeSet<String>) -> String {
        match t.kind {
            TermKind::Var => {
                if let Some(kv) = env.get(&t.name) {
                    kv.clone()
                } else if fn_names.contains(&t.name) {
                    format!("{}()", k_ident(&t.name))
                } else {
                    k_ident(&t.name)
                }
            }
            TermKind::Lit => t.text.clone(),
            TermKind::Unit => "unit".to_string(),
            TermKind::Prim => {
                if t.args.len() == 1 {
                    let a = k_term(&t.args[0], env, fn_names);
                    match t.name.as_str() {
                        "-" | "neg" => format!("(0 -Int {a})"),
                        "!" | "not" => format!("(notBool {a})"),
                        op => format!("{}({a})", k_ident(op)),
                    }
                } else if t.args.len() == 2 {
                    let a = k_term(&t.args[0], env, fn_names);
                    let b = k_term(&t.args[1], env, fn_names);
                    let kop = match t.name.as_str() {
                        "+" | "+%" => "+Int",
                        "-" | "-%" => "-Int",
                        "*" | "*%" => "*Int",
                        "/" | "div_unchecked" => "/Int",
                        "%" | "mod_unchecked" => "%Int",
                        "=" | "==" => "==Int",
                        "!=" | "≠" => "=/=Int",
                        "<" => "<Int",
                        "<=" | "≤" => "<=Int",
                        ">" => ">Int",
                        ">=" | "≥" => ">=Int",
                        "&&" | "∧" => "andBool",
                        "||" | "∨" => "orBool",
                        "&" => "&Int",
                        "|" => "|Int",
                        "^" => "xorInt",
                        "<<" => "<<Int",
                        ">>" => ">>Int",
                        _ => "+Int",
                    };
                    format!("({a} {kop} {b})")
                } else {
                    let args: Vec<String> =
                        t.args.iter().map(|a| k_term(a, env, fn_names)).collect();
                    format!("{}({})", k_ident(&t.name), args.join(", "))
                }
            }
            TermKind::If if t.args.len() == 3 => {
                let c = k_term(&t.args[0], env, fn_names);
                let a = k_term(&t.args[1], env, fn_names);
                let b = k_term(&t.args[2], env, fn_names);
                format!("(#if {c} #then {a} #else {b} #fi)")
            }
            TermKind::Let if t.args.len() == 2 => {
                let val = k_term(&t.args[0], env, fn_names);
                let mut inner = env.clone();
                if let Some(b) = t.binds.first() {
                    let kv = k_var_name(&b.name);
                    inner.insert(b.name.clone(), kv.clone());
                    let body = k_term(&t.args[1], &inner, fn_names);
                    format!("(#fun({kv} => {body})({val}))")
                } else {
                    k_term(&t.args[1], env, fn_names)
                }
            }
            TermKind::App if !t.args.is_empty() => {
                let head = &t.args[0];
                let runtime_args: Vec<String> = t.args[1..]
                    .iter()
                    .filter(|a| !is_k_type_arg(a))
                    .map(|a| k_term(a, env, fn_names))
                    .collect();
                let hname = match head.kind {
                    TermKind::Var | TermKind::Con => k_ident(&head.name),
                    _ => k_term(head, env, fn_names),
                };
                if runtime_args.is_empty() {
                    if head.kind == TermKind::Var && fn_names.contains(&head.name) {
                        format!("{hname}()")
                    } else {
                        hname
                    }
                } else {
                    format!("{hname}({})", runtime_args.join(", "))
                }
            }
            TermKind::Prod if t.args.len() == 2 => {
                let a = k_term(&t.args[0], env, fn_names);
                let b = k_term(&t.args[1], env, fn_names);
                format!("pair({a}, {b})")
            }
            TermKind::Proj if !t.args.is_empty() => {
                let base = k_term(&t.args[0], env, fn_names);
                let proj_fn = if t.name == "0" || t.name == "fst" {
                    "fst"
                } else {
                    "snd"
                };
                format!("{proj_fn}({base})")
            }
            TermKind::Match if !t.args.is_empty() && !t.cases.is_empty() => {
                let scrut = k_term(&t.args[0], env, fn_names);
                let mut expr = "0".to_string();
                for (idx, c) in t.cases.iter().enumerate().rev() {
                    let mut inner = env.clone();
                    let pat = k_pattern(c.pattern.as_ref(), &mut inner);
                    let body = c
                        .body
                        .as_deref()
                        .map_or_else(|| "0".to_string(), |b| k_term(b, &inner, fn_names));
                    if idx + 1 == t.cases.len() && (pat == "_" || c.pattern.as_ref().is_some_and(|p| p.kind == PatternKind::Var)) {
                        expr = body;
                    } else {
                        expr = format!("(#if ({scrut} ==K {pat}) #then {body} #else {expr} #fi)");
                    }
                }
                expr
            }
            _ => "0".to_string(),
        }
    }

    fn k_rules(md: &ModuleData) -> Vec<String> {
        let mut data_sorts = BTreeSet::new();
        for d in &md.decls {
            if d.kind == "data" && !d.name.contains("::") {
                data_sorts.insert(k_ident(&d.name));
            }
        }
        let fns = total_fns(md);
        let fn_names: BTreeSet<String> = fns.iter().map(|d| d.name.clone()).collect();
        let mut out = Vec::new();
        for d in fns {
            let fname = k_ident(&d.name);
            let params: Vec<(&str, String)> = d
                .params
                .iter()
                .filter(|b| b.mult != Mult::Erased)
                .map(|b| (b.name.as_str(), k_sort_of_type(b.ty.as_deref(), &data_sorts)))
                .collect();
            let mut base_env = BTreeMap::new();
            for (p, _) in &params {
                base_env.insert((*p).to_string(), k_var_name(p));
            }
            let lhs = |sub: Option<(&str, &str)>| -> String {
                let args: Vec<String> = params
                    .iter()
                    .map(|(p, sort)| match sub {
                        Some((k, v)) if k == *p => v.to_string(),
                        _ => format!("{}:{sort}", base_env[*p]),
                    })
                    .collect();
                format!("{fname}({})", args.join(", "))
            };
            let body = d.body.as_deref().unwrap();
            if body.kind == TermKind::Match
                && body.args.len() == 1
                && body.args[0].kind == TermKind::Var
                && params.iter().any(|(p, _)| *p == body.args[0].name.as_str())
            {
                let x = body.args[0].name.as_str();
                for k in &body.cases {
                    let mut case_env = base_env.clone();
                    let pat = k_pattern(k.pattern.as_ref(), &mut case_env);
                    let btxt = k
                        .body
                        .as_deref()
                        .map_or_else(|| "0".to_string(), |b| k_term(b, &case_env, &fn_names));
                    out.push(format!("  rule {} => {btxt}", lhs(Some((x, &pat)))));
                }
            } else {
                let rhs = k_term(body, &base_env, &fn_names);
                out.push(format!("  rule {} => {rhs}", lhs(None)));
            }
        }
        out
    }

    fn render_k_module(md: &ModuleData) -> String {
        let mut data_sorts = BTreeSet::new();
        let mut data_decls = Vec::new();
        for d in &md.decls {
            if d.kind == "data" && !d.name.contains("::") {
                data_sorts.insert(k_ident(&d.name));
                data_decls.push(d);
            }
        }

        let mod_name = k_module_name(&md.module);
        let mut out = String::new();
        out.push_str(&format!("module {mod_name}\n"));
        out.push_str("  imports INT\n");
        out.push_str("  imports BOOL\n");
        out.push_str("  imports STRING\n\n");
        out.push_str("  syntax Val ::= Int | Bool | String | \"unit\"\n");
        out.push_str("  syntax KResult ::= Val\n");
        out.push_str("  syntax Val ::= pair(KItem, KItem)\n");
        out.push_str("  syntax KItem ::= fst(Val) [function] | snd(Val) [function]\n");
        out.push_str("  rule fst(pair(A, _)) => A\n");
        out.push_str("  rule snd(pair(_, B)) => B\n\n");

        for d in data_decls {
            let sort = k_ident(&d.name);
            out.push_str(&format!("  syntax {sort}\n"));
            out.push_str(&format!("  syntax Val ::= {sort}\n"));
            for c in &d.ctors {
                let cname = k_ident(&c.name);
                let arg_sorts = k_ctor_arg_sorts(c.ty.as_deref(), &data_sorts);
                if arg_sorts.is_empty() {
                    out.push_str(&format!("  syntax {sort} ::= \"{cname}\"\n"));
                } else {
                    out.push_str(&format!(
                        "  syntax {sort} ::= {cname}({})\n",
                        arg_sorts.join(", ")
                    ));
                }
            }
        }

        for d in total_fns(md) {
            let fname = k_ident(&d.name);
            let ret_sort = k_sort_of_type(d.result.as_deref(), &data_sorts);
            let param_sorts: Vec<String> = d
                .params
                .iter()
                .filter(|b| b.mult != Mult::Erased)
                .map(|b| k_sort_of_type(b.ty.as_deref(), &data_sorts))
                .collect();
            out.push_str(&format!(
                "  syntax {ret_sort} ::= {fname}({}) [function, total]\n",
                param_sorts.join(", ")
            ));
        }

        let rules = k_rules(md);
        if !rules.is_empty() {
            out.push('\n');
            for r in rules {
                out.push_str(&r);
                out.push('\n');
            }
        }
        out.push_str("endmodule\n");
        out
    }

    fn pick_entry(md: &ModuleData) -> Option<&Decl> {
        let funcs: Vec<&Decl> = md
            .decls
            .iter()
            .filter(|d| d.kind != "handler" && d.body.is_some() && !d.name.contains("::"))
            .collect();
        for name in ["main", "hi_main", "@main"] {
            if let Some(&d) = funcs.iter().find(|d| d.name == name) {
                return Some(d);
            }
        }
        funcs
            .iter()
            .copied()
            .find(|d| d.params.len() == 1)
            .or_else(|| funcs.iter().copied().find(|d| d.params.is_empty()))
            .or_else(|| funcs.first().copied())
    }

    struct OracleValidation {
        entry: String,
        inputs: Vec<Vec<i64>>,
    }

    fn run_oracle(view: &DomainView) -> Result<OracleValidation, String> {
        let Some(entry) = pick_entry(&view.data) else {
            return Err(
                "sem: the entry is not a total Int function of at most two Int parameters the oracle evaluates"
                    .to_string(),
            );
        };
        if entry.params.len() > 2
            || !entry.effect.is_empty()
            || !entry.has_modifier("total")
            || entry.params.iter().any(|p| {
                !p.ty
                    .as_deref()
                    .is_some_and(|t| t.kind == TermKind::Con && (t.name == "Int" || t.name == "Nat"))
            })
        {
            return Err(
                "sem: the entry is not a total Int function of at most two Int parameters the oracle evaluates"
                    .to_string(),
            );
        }
        let mir_mod = crate::native::lower(view, &view.data, 0)
            .map_err(|e| format!("lambda: lowering {}: {e}", entry.name))?;
        let mut inputs: Vec<Vec<i64>> = vec![Vec::new()];
        for _ in &entry.params {
            let mut next = Vec::new();
            for inp in &inputs {
                for x in [0i64, 1, 5] {
                    let mut row = inp.clone();
                    row.push(x);
                    next.push(row);
                }
            }
            inputs = next;
        }
        let mut ev = view.evaluator();
        let mut checked_inputs = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let mut env = det_map();
            let call_term = if inp.is_empty() {
                Term {
                    kind: TermKind::Var,
                    name: entry.name.clone(),
                    ty: entry.result.clone(),
                    ..Term::default()
                }
            } else {
                let mut args = vec![Term {
                    kind: TermKind::Var,
                    name: entry.name.clone(),
                    ty: entry.result.clone(),
                    ..Term::default()
                }];
                for (i, &x) in inp.iter().enumerate() {
                    let aname = format!("arg%{i}");
                    env.insert(aname.clone(), Value::int(x, Span::ZERO));
                    args.push(Term {
                        kind: TermKind::Var,
                        name: aname,
                        ..Term::default()
                    });
                }
                Term {
                    kind: TermKind::App,
                    args,
                    ty: entry.result.clone(),
                    ..Term::default()
                }
            };
            let Some(want) = ev.eval(&call_term, &env) else {
                return Err(
                    "sem: the entry is not a total Int function of at most two Int parameters the oracle evaluates"
                        .to_string(),
                );
            };
            if !matches!(want.kind, ValueKind::Int | ValueKind::Nat) {
                return Err(
                    "sem: the entry is not a total Int function of at most two Int parameters the oracle evaluates"
                        .to_string(),
                );
            }
            let uargs: Vec<u64> = inp.iter().map(|&x| x as u64).collect();
            let run = hi_mir::interpret(&mir_mod, &uargs, 1 << 22)
                .map_err(|e| format!("lambda: running the lowered {} on {inp:?}: {e}", entry.name))?;
            if run.trapped || (run.exit as i64) != want.int {
                return Err(format!(
                    "lambda: the lowered {} computes {} on {inp:?}, its CORE {}",
                    entry.name, run.exit as i64, want.int
                ));
            }
            checked_inputs.push(inp);
        }
        let _ = (Target::X86_64, Class::Int);
        Ok(OracleValidation {
            entry: entry.name.clone(),
            inputs: checked_inputs,
        })
    }

    fn run_k_sem_gen(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if view.attributed("oracle").is_empty() {
            return Ok(None);
        }
        let val = run_oracle(view).map_err(DomainError::Message)?;
        let rules = k_rules(&view.data);
        Ok(Some(DomainOutcome::checked(cbor_map([
            ("rules", CborValue::Uint(rules.len() as u64)),
            ("oracle_entry", CborValue::Text(val.entry)),
            ("oracle_runs", CborValue::Uint(val.inputs.len() as u64)),
        ]))))
    }

    fn emit_k_semantics(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let _ = run_oracle(view).map_err(DomainError::Message)?;
        Ok(render_k_module(&view.data).into_bytes())
    }
}

// ===========================================================================
// 6. Bitemporal Data Domain (`internal/domains/temporal`)
// ===========================================================================

mod temporal_domain {
    use super::*;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/verification.rs::temporal",
        subject: "std::bitemporal history or query",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "temporal-key-check",
                class: DomainClass::Check,
                run: run_temporal_key_check,
            },
            DomainPassSpec {
                name: "bitemporal-nonoverlap",
                class: DomainClass::Check,
                run: run_bitemporal_nonoverlap,
            },
            DomainPassSpec {
                name: "temporal-query-type",
                class: DomainClass::Check,
                run: run_temporal_query_type,
            },
            DomainPassSpec {
                name: "snapshot-equiv",
                class: DomainClass::Check,
                run: run_snapshot_equiv,
            },
        ],
        emitters: &[],
    };

    const TEMPORAL_CODE: &str = "domain-temporal";
    const LIB: &str = "std::bitemporal::";

    struct Fact {
        key: i64,
        from: i64,
        to: i64,
        recorded: i64,
        value: String,
        span: Span,
    }

    struct History {
        decl: String,
        span: Span,
        facts: Vec<Fact>,
    }

    fn extract_histories(view: &DomainView) -> Result<Vec<History>, CoreDiagnostic> {
        let r = ValueReader::new(view, TEMPORAL_CODE);
        let mut out = Vec::new();
        for g in view.globals_of_type("std::bitemporal::Bitemporal") {
            if !g.constant {
                continue;
            }
            if g.value.ctor_base() != "History" || g.value.fields.len() != 1 {
                return Err(diagnostic(
                    TEMPORAL_CODE,
                    g.decl.span,
                    format!("{}: a history must be a constant History", g.decl.name),
                ));
            }
            let fact_vals = r.list(&g.value.fields[0], g.decl.span, "a history's facts")?;
            let mut facts = Vec::with_capacity(fact_vals.len());
            for f in fact_vals {
                let sp = f.span_or(g.decl.span);
                let key = r.int_field(f, "key", sp)?;
                let from = r.int_field(f, "validFrom", sp)?;
                let to = r.int_field(f, "validTo", sp)?;
                let recorded = r.int_field(f, "recordedAt", sp)?;
                let val = r.field(f, "value", sp)?;
                facts.push(Fact {
                    key,
                    from,
                    to,
                    recorded,
                    value: val.to_string(),
                    span: sp,
                });
            }
            out.push(History {
                decl: g.decl.name.clone(),
                span: g.decl.span,
                facts,
            });
        }
        Ok(out)
    }

    fn int_term(x: i64, span: Span) -> Term {
        Term {
            kind: TermKind::Lit,
            name: "int".to_string(),
            text: x.to_string(),
            value: x as u64,
            span,
            ty: Some(Box::new(Term {
                kind: TermKind::Con,
                name: "Int".to_string(),
                ..Term::default()
            })),
            ..Term::default()
        }
    }

    fn decode_option_str(v: &Value) -> Result<Option<String>, String> {
        match v.ctor_base() {
            "None" => Ok(None),
            "Some" if v.fields.len() == 1 => Ok(Some(v.fields[0].to_string())),
            _ => Err(format!("not an Option: {v}")),
        }
    }

    fn show_opt(v: Option<&str>) -> &str {
        v.unwrap_or("nothing")
    }

    impl History {
        fn check_keys(&self) -> Result<(), CoreDiagnostic> {
            for (i, f) in self.facts.iter().enumerate() {
                if f.from >= f.to {
                    return Err(diagnostic(
                        TEMPORAL_CODE,
                        f.span,
                        format!(
                            "{}: key {} holds during the empty interval [{}, {})",
                            self.decl, f.key, f.from, f.to
                        ),
                    ));
                }
                if f.recorded < 0 {
                    return Err(diagnostic(
                        TEMPORAL_CODE,
                        f.span,
                        format!(
                            "{}: key {} is recorded at {}, before the clock starts",
                            self.decl, f.key, f.recorded
                        ),
                    ));
                }
                if i > 0 && f.recorded > self.facts[i - 1].recorded {
                    return Err(diagnostic(
                        TEMPORAL_CODE,
                        f.span,
                        format!(
                            "{}: a record at {} follows one at {}: the history is newest first and append-only",
                            self.decl,
                            f.recorded,
                            self.facts[i - 1].recorded
                        ),
                    ));
                }
            }
            Ok(())
        }

        fn check_non_overlap(&self) -> Result<usize, CoreDiagnostic> {
            let mut pairs = 0usize;
            for (i, a) in self.facts.iter().enumerate() {
                for b in &self.facts[i + 1..] {
                    if a.key != b.key || a.recorded != b.recorded {
                        continue;
                    }
                    pairs += 1;
                    if a.from < b.to && b.from < a.to {
                        return Err(diagnostic(
                            TEMPORAL_CODE,
                            b.span,
                            format!(
                                "{}: the transaction at {} records key {} over [{}, {}) and [{}, {}), which overlap",
                                self.decl, a.recorded, a.key, a.from, a.to, b.from, b.to
                            ),
                        ));
                    }
                }
            }
            Ok(pairs)
        }

        fn at(&self, key: i64, vt: i64, tx: i64) -> Option<&str> {
            for f in &self.facts {
                if f.key == key && f.recorded <= tx && f.from <= vt && vt < f.to {
                    return Some(f.value.as_str());
                }
            }
            None
        }

        fn probes(&self) -> (Vec<i64>, Vec<i64>) {
            let mut ks = BTreeSet::new();
            let mut ts = BTreeSet::new();
            for f in &self.facts {
                ks.insert(f.key);
                for t in [f.from, f.to, f.recorded] {
                    ts.insert(t);
                    ts.insert(t - 1);
                }
            }
            (ks.into_iter().collect(), ts.into_iter().collect())
        }

        fn check_erasure(&self, view: &DomainView) -> Result<usize, CoreDiagnostic> {
            let (keys, times) = self.probes();
            let b = Term {
                kind: TermKind::Var,
                name: self.decl.clone(),
                span: self.span,
                ..Term::default()
            };
            let mut ev = view.evaluator();
            let empty_env = det_map();
            let mut n = 0usize;
            for &k in &keys {
                for &vt in &times {
                    for &tx in &times {
                        let want = self.at(k, vt, tx);
                        let kt = int_term(k, self.span);
                        let vtt = int_term(vt, self.span);
                        let txt = int_term(tx, self.span);
                        let queries = [
                            (
                                "bitemporalAt",
                                view.apply_term(
                                    "std::bitemporal::bitemporalAt",
                                    self.span,
                                    vec![kt.clone(), vtt.clone(), txt.clone(), b.clone()],
                                ),
                            ),
                            (
                                "holdsAt (asOf)",
                                view.apply_term(
                                    "std::bitemporal::holdsAt",
                                    self.span,
                                    vec![
                                        vtt.clone(),
                                        view.apply_term(
                                            "std::bitemporal::asOf",
                                            self.span,
                                            vec![kt.clone(), txt.clone(), b.clone()],
                                        ),
                                    ],
                                ),
                            ),
                            (
                                "believedBy (validAt)",
                                view.apply_term(
                                    "std::bitemporal::believedBy",
                                    self.span,
                                    vec![
                                        txt.clone(),
                                        view.apply_term(
                                            "std::bitemporal::validAt",
                                            self.span,
                                            vec![kt.clone(), vtt.clone(), b.clone()],
                                        ),
                                    ],
                                ),
                            ),
                        ];
                        for (name, q) in queries {
                            let Some(val) = ev.eval(&q, &empty_env) else {
                                return Err(diagnostic(
                                    TEMPORAL_CODE,
                                    self.span,
                                    format!(
                                        "{}: {name} does not evaluate on the history",
                                        self.decl
                                    ),
                                ));
                            };
                            let got = decode_option_str(&val).map_err(|e| {
                                diagnostic(
                                    TEMPORAL_CODE,
                                    self.span,
                                    format!("{}: {name}: {e}", self.decl),
                                )
                            })?;
                            if got.as_deref() != want {
                                return Err(diagnostic(
                                    TEMPORAL_CODE,
                                    self.span,
                                    format!(
                                        "{}: {name} of key {k} at valid time {vt} as of {tx} is {}, the snapshot holds {}",
                                        self.decl,
                                        show_opt(got.as_deref()),
                                        show_opt(want)
                                    ),
                                ));
                            }
                            n += 1;
                        }
                    }
                }
            }
            Ok(n)
        }
    }

    fn run_temporal_key_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let hs = extract_histories(view)?;
        if hs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(hs.len());
        for h in hs {
            h.check_keys()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(h.decl)),
                (
                    "result",
                    cbor_map([("facts", CborValue::Uint(h.facts.len() as u64))]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_bitemporal_nonoverlap(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let hs = extract_histories(view)?;
        if hs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(hs.len());
        for h in hs {
            let n = h.check_non_overlap()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(h.decl)),
                ("result", cbor_map([("pairs", CborValue::Uint(n as u64))])),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_snapshot_equiv(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let hs = extract_histories(view)?;
        if hs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(hs.len());
        for h in hs {
            h.check_keys()?;
            let n = h.check_erasure(view)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(h.decl)),
                ("result", cbor_map([("probes", CborValue::Uint(n as u64))])),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn run_temporal_query_type(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        for (ctor, desc) in [
            ("ValidHistory", "valid-time"),
            ("TxHistory", "transaction-time"),
        ] {
            let calls = view.calls_of(&format!("{LIB}{ctor}"));
            if let Some(c) = calls.first() {
                return Err(diagnostic(
                    TEMPORAL_CODE,
                    c.term.span,
                    format!(
                        "{}: {ctor} builds a {desc} history the bitemporal queries did not produce",
                        c.decl.name
                    ),
                )
                .into());
            }
        }
        let mut record = Vec::new();
        for (kind, want) in [
            ("asOf", "std::bitemporal::Valid"),
            ("validAt", "std::bitemporal::Tx"),
            ("bitemporalAt", "std::option::Option"),
        ] {
            for c in view.calls_of(&format!("{LIB}{kind}")) {
                let got = c.term.ty.as_deref().map_or("", type_head);
                if got != want {
                    return Err(diagnostic(
                        TEMPORAL_CODE,
                        c.term.span,
                        format!("{}: {kind} returns {got}, not {want}", c.decl.name),
                    )
                    .into());
                }
                record.push(cbor_map([
                    ("decl", CborValue::Text(c.decl.name.clone())),
                    ("query", CborValue::Text(kind.to_string())),
                    ("type", CborValue::Text(got.to_string())),
                ]));
            }
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn load_view(rel: &str) -> (String, DomainView) {
        let path = repo_root().join(rel);
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let bytes = src.as_bytes();
        let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
            .unwrap_or_else(|e| panic!("elaborate {rel}: {e}"));
        let md = hi_kernel::check_and_decode(&m)
            .unwrap_or_else(|e| panic!("kernel check {rel}: {e}"));
        (src, DomainView::from_module(md))
    }

    fn line_of(src: &str, lo: u32) -> usize {
        let idx = (lo as usize).min(src.len());
        src[..idx].bytes().filter(|&b| b == b'\n').count() + 1
    }

    fn run_all_verification_passes(view: &DomainView) -> Result<(usize, usize), CoreDiagnostic> {
        let mut ran = 0usize;
        let mut transformed = 0usize;
        for table in tables() {
            let scoped;
            let tv = if let Some(effs) = table.effects {
                scoped = view.select(effs);
                &scoped
            } else {
                view
            };
            for p in table.passes {
                match (p.run)(tv) {
                    Ok(None) => {}
                    Ok(Some(out)) => {
                        ran += 1;
                        if p.class == DomainClass::Transform {
                            let rewritten = out
                                .module
                                .unwrap_or_else(|| panic!("transform {} returned no module", p.name));
                            let recert = hi_core::recertify(rewritten).unwrap_or_else(|e| {
                                panic!("transform {} recertify failed: {e}", p.name)
                            });
                            let encoded = hi_kernel::encode_module_data(&recert);
                            let m = Module::new(IrKind::Core, encoded);
                            hi_kernel::check(&m).unwrap_or_else(|e| {
                                panic!("transform {} kernel re-admission failed: {e}", p.name)
                            });
                            transformed += 1;
                        }
                    }
                    Err(DomainError::Diagnostic(d)) => return Err(d),
                    Err(DomainError::Message(msg)) => {
                        panic!("unexpected non-diagnostic error in pass {}: {msg}", p.name)
                    }
                }
            }
        }
        Ok((ran, transformed))
    }

    fn emit_from_tables(name: &str, view: &DomainView) -> Vec<u8> {
        for table in tables() {
            for em in table.emitters {
                if em.name == name {
                    let scoped;
                    let tv = if let Some(effs) = table.effects {
                        scoped = view.select(effs);
                        &scoped
                    } else {
                        view
                    };
                    return (em.emit)(tv).unwrap_or_else(|e| panic!("emit {name} failed: {e}"));
                }
            }
        }
        panic!("emitter {name} not registered");
    }

    #[test]
    fn table_inventory_counts() {
        let ts = tables();
        assert_eq!(ts.len(), 6);
        let pass_count: usize = ts.iter().map(|t| t.passes.len()).sum();
        let emit_count: usize = ts.iter().map(|t| t.emitters.len()).sum();
        assert_eq!(pass_count, 57);
        assert_eq!(emit_count, 8);
    }

    fn with_large_stack<F: FnOnce() + Send + 'static>(f: F) {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .expect("spawn test thread")
            .join()
            .unwrap();
    }

    #[test]
    fn all_25_reject_fixtures() {
        with_large_stack(|| {
            let cases: &[(&str, &str, usize, &str)] = &[
            (
                "testdata/reject/ltl_shield_deadlock.hi",
                "domain-ltl",
                12,
                "spec: shield of stuck: ltl: shield deadlocks in state (& (G (& (! Open) (X Open))) Open)",
            ),
            (
                "testdata/reject/ltl_unmonitorable.hi",
                "domain-ltl",
                11,
                "spec: property fair is not monitorable: from states [(& (F Ack) (G (F Ack))) (G (F Ack))]",
            ),
            (
                "testdata/reject/matrix_shape.hi",
                "domain-shape",
                6,
                "main: matrix_mul inner: dimensions 3 ≠ 2",
            ),
            (
                "testdata/reject/region_overlap.hi",
                "domain-shape",
                7,
                "grid: partition cells is not a disjoint tiling at 30",
            ),
            (
                "testdata/reject/shape_mismatch.hi",
                "domain-shape",
                7,
                "product: matrix_mul inner: dimensions 3 ≠ 2",
            ),
            (
                "testdata/reject/approx_goal.hi",
                "domain-resilience",
                9,
                "pipeline: composed error 6009 ppm exceeds the goal's 5000",
            ),
            (
                "testdata/reject/dsu_active.hi",
                "domain-resilience",
                5,
                "update point in swap, reached from get1: get1 is active when it is replaced by get2",
            ),
            (
                "testdata/reject/norms_conflict.hi",
                "domain-norms",
                11,
                "hospital: agent ann: doctor requires read-record, auditor forbids it, and no precedence",
            ),
            (
                "testdata/reject/norms_inconsistent.hi",
                "domain-norms",
                10,
                "hospital: doctor is both permitted and forbidden to read-record",
            ),
            (
                "testdata/reject/norms_unfulfilled.hi",
                "domain-norms",
                10,
                "hospital: bob's obligation as doctor to sign-chart by 10 is neither fulfilled nor sanctioned",
            ),
            (
                "testdata/reject/norms_unstaffed.hi",
                "domain-norms",
                9,
                "hospital: mission audit has no agent in role auditor",
            ),
            (
                "testdata/reject/edge_deadline.hi",
                "domain-edge",
                12,
                "camera: no placement satisfies the capacities, pins and deadlines",
            ),
            (
                "testdata/reject/edge_disconnected.hi",
                "domain-edge",
                8,
                "camera: node dc is not connected to cam",
            ),
            (
                "testdata/reject/edge_replica.hi",
                "domain-edge",
                10,
                "camera: detect commits write 2 before its shadow has it",
            ),
            (
                "testdata/reject/proof_proposal.hi",
                "domain-proof",
                5,
                "double_twice: the proposed script \"refl\" is not admitted: core: refl does not prove",
            ),
            (
                "testdata/reject/proof_vacuous.hi",
                "domain-proof",
                3,
                "bogus holds only vacuously: its hypotheses x > 0, x < 0 contradict each other (or it",
            ),
            (
                "testdata/reject/pmem_fence.hi",
                "domain-sl",
                23,
                "update: a crash after this store can leave [0 1 5], whose recovery breaks the invariant",
            ),
            (
                "testdata/reject/sl_pop.hi",
                "domain-sl",
                10,
                "pop: the cell at x is not provably owned here (lseg(x,nil))",
            ),
            (
                "testdata/reject/types_lens.hi",
                "domain-types",
                14,
                "xLens breaks GetPut: put s (get s) = (mk -2 0) for s = (mk -2 -2)",
            ),
            (
                "testdata/reject/types_quotient.hi",
                "domain-types",
                6,
                "first: it does not respect sameDiff: two related arguments give different results",
            ),
            (
                "testdata/reject/types_reversible.hi",
                "domain-types",
                7,
                "shear is not reversible: unshear (shear (mk -2 -2)) = (mk -6 -2)",
            ),
            (
                "testdata/reject/types_subtype.hi",
                "domain-types",
                7,
                "Tick is not a subtype of Point: it has no field y",
            ),
            (
                "testdata/reject/temporal_forged.hi",
                "domain-temporal",
                18,
                "forged: ValidHistory builds a valid-time history the bitemporal queries did not produce",
            ),
            (
                "testdata/reject/temporal_overlap.hi",
                "domain-temporal",
                9,
                "salaries: the transaction at 2 records key 1 over [1, 10) and [5, 20), which overlap",
            ),
            (
                "testdata/reject/temporal_rewrite.hi",
                "domain-temporal",
                9,
                "salaries: a record at 7 follows one at 2: the history is newest first and append-only",
            ),
        ];

        for &(path, want_code, want_line, want_msg) in cases {
            let (src, view) = load_view(path);
            let err = run_all_verification_passes(&view)
                .expect_err(&format!("{path}: expected rejection {want_code}"));
            assert_eq!(err.code, want_code, "{path}: wrong diagnostic code ({err})");
            let got_line = line_of(&src, err.span.lo);
            assert_eq!(
                got_line, want_line,
                "{path}: wrong line (got {got_line}, want {want_line}) for diag: {err}"
            );
            assert!(
                err.message.contains(want_msg),
                "{path}: message mismatch:\n  got:  {}\n  want: {want_msg}",
                err.message
            );
        }
        });
    }

    #[test]
    fn positive_fixtures_and_all_8_emitters() {
        with_large_stack(|| {
        for (path, min_ran, min_transforms) in [
            ("testdata/runtime.hi", 10, 5),
            ("testdata/institution.hi", 12, 1),
            ("testdata/lemmas.hi", 14, 0),
            ("testdata/switch_repo.hi", 12, 0),
            ("testdata/assurance.hi", 2, 0),
            ("testdata/pcc.hi", 2, 0),
            ("testdata/typelevel.hi", 5, 0),
            ("testdata/semantics.hi", 4, 0),
            ("testdata/lifetimes_temporal.hi", 4, 0),
        ] {
            let (_, view) = load_view(path);
            let (ran, transformed) = run_all_verification_passes(&view)
                .unwrap_or_else(|e| panic!("{path}: unexpected diagnostic: {e}"));
            assert!(
                ran >= min_ran,
                "{path}: expected at least {min_ran} verification passes to run, got {ran}"
            );
            assert!(
                transformed >= min_transforms,
                "{path}: expected at least {min_transforms} transforms, got {transformed}"
            );
        }

        // Test all 8 --emit emitters
        let (_, inst_view) = load_view("testdata/institution.hi");
        let ep = String::from_utf8(emit_from_tables("edge-placement", &inst_view)).unwrap();
        assert!(ep.contains("# placement of camera"));
        let en = String::from_utf8(emit_from_tables("energy-placement", &inst_view)).unwrap();
        assert!(en.contains("# energy "));
        let fp = String::from_utf8(emit_from_tables("failover-plan", &inst_view)).unwrap();
        assert!(fp.contains("standby "));

        let (_, lemmas_view) = load_view("testdata/lemmas.hi");
        let ps = emit_from_tables("proof-state", &lemmas_view);
        assert!(String::from_utf8(ps).unwrap().contains("double_twice"));
        let pa = emit_from_tables("proof-atoms", &lemmas_view);
        assert!(String::from_utf8(pa).unwrap().contains("double_twice"));

        let (_, pcc_view) = load_view("testdata/pcc.hi");
        let pcc = emit_from_tables("pcc", &pcc_view);
        assert!(pcc.starts_with(b"\x7fELF"));

        let (_, sem_view) = load_view("testdata/semantics.hi");
        let sym = String::from_utf8(emit_from_tables("symexec", &sem_view)).unwrap();
        assert!(sym.contains("classify"));
        let ks = String::from_utf8(emit_from_tables("k-semantics", &sem_view)).unwrap();
        assert!(ks.contains("rule "));
        });
    }
}
