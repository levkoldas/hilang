//! Hardware domain family (`ams`, `cgra`, `hls`, `p4`, `shader`):
//! 42 domain passes and 6 `--emit` artifact emitters (`analog`, `cgra`,
//! `verilog`, `mealy`, `p4`, `spirv`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{
    Binding, CompOp, CoreDiagnostic, DIV_UNCHECKED, Decl, Formula, LogicOp, MOD_UNCHECKED,
    ModuleData, PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Term, TermKind,
};
use serde::Serialize;

use crate::dfg::{Dfg, DfgKind, DfgNode};
use crate::domain::{
    DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
    cbor_map, json_to_cbor, require_single,
};
use crate::external::{ExternalResult, run_external};
use crate::sat::SatFormula;
use crate::splice;
use crate::view::{
    DomainView, Value, ValueKind, ValueReader, base_name, decode_list, diagnostic, operation_parts,
};

/// Returns all 5 hardware domain tables (`ams`, `cgra`, `hls`, `p4`, `shader`).
pub fn tables() -> &'static [&'static DomainTable] {
    static TABLES: &[&DomainTable] =
        &[&AMS_TABLE, &CGRA_TABLE, &HLS_TABLE, &P4_TABLE, &SHADER_TABLE];
    TABLES
}

// ===========================================================================
// Shared helpers
// ===========================================================================

fn cbor_i64(n: i64) -> CborValue {
    if n >= 0 {
        CborValue::Uint(n as u64)
    } else {
        CborValue::NegInt(n)
    }
}

fn cbor_usize(n: usize) -> CborValue {
    CborValue::Uint(n as u64)
}

fn milli(x: f64) -> i64 {
    (x * 1000.0).round() as i64
}

fn fmt_go_slice<T: fmt::Display>(xs: &[T]) -> String {
    let mut out = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&x.to_string());
    }
    out.push(']');
    out
}

fn fmt_go_map(m: &BTreeMap<String, String>) -> String {
    let mut out = String::from("map[");
    for (i, (k, v)) in m.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(k);
        out.push(':');
        out.push_str(v);
    }
    out.push(']');
    out
}

/// Returns every occurrence of `@[name]` or `@[name(a, b)]` on `d`.
fn attr_each(d: &Decl, name: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw in &d.attributes {
        let s = raw.trim();
        if s == name {
            out.push(Vec::new());
            continue;
        }
        if let Some(rest) = s.strip_prefix(name)
            && let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
        {
            let args = inner
                .split(',')
                .map(|a| a.trim().trim_matches('"').to_string())
                .filter(|a| !a.is_empty())
                .collect();
            out.push(args);
        }
    }
    out
}

fn eval_prim_checked(op: &str, a: i64, b: i64) -> Result<i64, String> {
    match op {
        "+" => a.checked_add(b).ok_or_else(|| "integer overflow".to_string()),
        PRIM_ADD_WRAP => Ok(a.wrapping_add(b)),
        "-" => a.checked_sub(b).ok_or_else(|| "integer overflow".to_string()),
        PRIM_SUB_WRAP => Ok(a.wrapping_sub(b)),
        "*" => a.checked_mul(b).ok_or_else(|| "integer overflow".to_string()),
        PRIM_MUL_WRAP => Ok(a.wrapping_mul(b)),
        "/" | DIV_UNCHECKED => {
            if b == 0 {
                Err("division by zero".to_string())
            } else {
                a.checked_div(b).ok_or_else(|| "integer overflow".to_string())
            }
        }
        "%" | MOD_UNCHECKED => {
            if b == 0 {
                Err("remainder by zero".to_string())
            } else {
                a.checked_rem(b).ok_or_else(|| "integer overflow".to_string())
            }
        }
        "&" => Ok(a & b),
        "|" => Ok(a | b),
        "^" => Ok(a ^ b),
        "=" | "==" | "≡" => Ok(i64::from(a == b)),
        "≠" | "!=" => Ok(i64::from(a != b)),
        "<" => Ok(i64::from(a < b)),
        "≤" | "<=" => Ok(i64::from(a <= b)),
        ">" => Ok(i64::from(a > b)),
        "≥" | ">=" => Ok(i64::from(a >= b)),
        "&&" | "∧" => Ok(i64::from(a != 0 && b != 0)),
        "||" | "∨" => Ok(i64::from(a != 0 || b != 0)),
        _ => Err(format!("unsupported operator {op}")),
    }
}

/// Deterministic SplitMix64 PRNG for differential fuzzing & RTL simulation.
struct Rng(u64);

impl Rng {
    fn new(seed1: u64, seed2: u64) -> Self {
        let mut r = Self(seed1.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(seed2));
        let _ = r.next_u64();
        r
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            0
        } else {
            self.next_u64() % bound
        }
    }
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

// ===========================================================================
// 1. AMS — Analog / Mixed-Signal & Hybrid Systems (§42.2)
// ===========================================================================

const AMS_DIAG_CODE: &str = "domain-ams";
const AMS_Q: i64 = 1 << 20;

static AMS_TABLE: DomainTable = DomainTable {
    location: "crates/hi-domains/src/domains/hardware.rs::ams",
    subject: "",
    effects: Some(&["Analog"]),
    passes: &[
        DomainPassSpec {
            name: "hybrid-type-check",
            class: DomainClass::Check,
            run: ams_hybrid_type_check,
        },
        DomainPassSpec {
            name: "zero-crossing-verify",
            class: DomainClass::Check,
            run: ams_zero_crossing_verify,
        },
        DomainPassSpec {
            name: "ode-refine-check",
            class: DomainClass::Check,
            run: ams_ode_refine_check,
        },
        DomainPassSpec {
            name: "clock-domain-verify",
            class: DomainClass::Check,
            run: ams_clock_domain_verify,
        },
        DomainPassSpec {
            name: "ams-semantic-check",
            class: DomainClass::Check,
            run: ams_semantic_check,
        },
        DomainPassSpec {
            name: "hybrid-codegen",
            class: DomainClass::Transform,
            run: ams_hybrid_codegen,
        },
        DomainPassSpec {
            name: "analog-approx-lower",
            class: DomainClass::Artifact,
            run: ams_analog_approx_lower,
        },
        DomainPassSpec {
            name: "reachability-verify",
            class: DomainClass::Check,
            run: ams_reachability_verify,
        },
    ],
    emitters: &[DomainEmitterSpec {
        name: "analog",
        emit: emit_analog,
    }],
};

#[derive(Debug, Clone)]
struct AmsTransition {
    from: i64,
    to: i64,
    threshold: f64,
    span: Span,
}

#[derive(Debug, Clone)]
struct AmsInterval {
    lo: f64,
    hi: f64,
    span: Span,
}

#[derive(Debug, Clone)]
struct AmsCrossing {
    from: i64,
    to: i64,
    synchronized: bool,
    span: Span,
}

#[derive(Debug, Clone)]
struct AmsModel {
    decl: String,
    name: String,
    span: Span,
    rhs: String,
    a: f64,
    b: f64,
    initial: f64,
    horizon: f64,
    modes: Vec<i64>,
    mode_spans: Vec<Span>,
    transitions: Vec<AmsTransition>,
    bounds: Vec<AmsInterval>,
    unsafe_sets: Vec<AmsInterval>,
    clocks: BTreeMap<i64, i64>,
    crossings: Vec<AmsCrossing>,
    tolerance: f64,
    horizon_span: Span,
}

struct AmsReader<'a> {
    view: &'a DomainView,
    decl: &'a str,
}

impl<'a> AmsReader<'a> {
    fn field(&self, s: &Value, name: &str) -> Result<Value, CoreDiagnostic> {
        self.view.field(s, name).ok_or_else(|| {
            diagnostic(
                AMS_DIAG_CODE,
                s.span,
                format!("{}: {} has no field {name}", self.decl, s.name),
            )
        })
    }

    fn integer(&self, s: &Value, name: &str) -> Result<(i64, Span), CoreDiagnostic> {
        let f = self.field(s, name)?;
        if !matches!(f.kind, ValueKind::Int | ValueKind::Nat) {
            return Err(diagnostic(
                AMS_DIAG_CODE,
                f.span,
                format!("{}: {name} is not a constant integer", self.decl),
            ));
        }
        Ok((f.int, f.span))
    }

    fn list(&self, s: &Value, name: &str) -> Result<Vec<Value>, CoreDiagnostic> {
        let mut f = self.field(s, name)?;
        let mut out = Vec::new();
        while f.kind == ValueKind::Ctor && f.name.ends_with("Cons") && f.fields.len() == 2 {
            out.push(f.fields[0].clone());
            f = f.fields[1].clone();
        }
        Ok(out)
    }
}

fn ams_affine(g: &Dfg) -> Result<(i64, i64), String> {
    if g.params.len() != 1 {
        return Err(format!("{} takes the state alone", g.decl));
    }
    let mut vals = vec![(0i64, 0i64); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        match n.kind {
            DfgKind::Param => vals[i] = (1, 0),
            DfgKind::Const => vals[i] = (0, n.value),
            DfgKind::Prim => {
                if n.args.len() != 2 {
                    return Err(format!("{} uses {}: the dynamics is not affine", g.decl, n.op));
                }
                let (mut xa, mut xb) = vals[n.args[0]];
                let (mut ya, mut yb) = vals[n.args[1]];
                match n.op.as_str() {
                    "+" | "-" => {
                        let ra = eval_prim_checked(&n.op, xa, ya)?;
                        let rb = eval_prim_checked(&n.op, xb, yb)?;
                        vals[i] = (ra, rb);
                    }
                    "*" => {
                        if xa != 0 && ya != 0 {
                            return Err(format!(
                                "{} multiplies the state by itself: the dynamics is not affine",
                                g.decl
                            ));
                        }
                        if xa == 0 {
                            std::mem::swap(&mut xa, &mut ya);
                            std::mem::swap(&mut xb, &mut yb);
                        }
                        let ra = eval_prim_checked("*", xa, yb)?;
                        let rb = eval_prim_checked("*", xb, yb)?;
                        vals[i] = (ra, rb);
                    }
                    _ => {
                        return Err(format!("{} uses {}: the dynamics is not affine", g.decl, n.op));
                    }
                }
            }
            _ => {
                return Err(format!(
                    "{} uses a {} node: the dynamics is not affine",
                    g.decl, n.kind
                ));
            }
        }
    }
    Ok(vals[g.result])
}

fn ams_extract(v: &DomainView) -> Result<Vec<AmsModel>, CoreDiagnostic> {
    let mut out = Vec::new();
    for t in &v.traces {
        for ev in &t.events {
            if base_name(&ev.effect) != "Analog" || ev.op != "hybrid" {
                continue;
            }
            if ev.values.len() != 1 || ev.values[0].kind != ValueKind::Ctor {
                return Err(diagnostic(
                    AMS_DIAG_CODE,
                    ev.span,
                    format!("{}: hybrid takes a constant Hybrid value", t.decl),
                ));
            }
            out.push(ams_read_model(v, &t.decl, &ev.values[0])?);
        }
    }
    Ok(out)
}

fn ams_read_model(v: &DomainView, decl: &str, val: &Value) -> Result<AmsModel, CoreDiagnostic> {
    let r = AmsReader { view: v, decl };
    let name = if val.via.is_empty() {
        decl.to_string()
    } else {
        val.via.clone()
    };
    let rhs = r.field(val, "rhs")?;
    if rhs.kind != ValueKind::Global {
        return Err(diagnostic(
            AMS_DIAG_CODE,
            rhs.span,
            format!("{decl}: the right-hand side is a named total function"),
        ));
    }
    let rhs_decl = v.decl(&rhs.name).ok_or_else(|| {
        diagnostic(
            AMS_DIAG_CODE,
            rhs.span,
            format!("{decl}: unknown right-hand side {}", rhs.name),
        )
    })?;
    let g = Dfg::build(&v.data, rhs_decl)?;
    let (a, b) = ams_affine(&g).map_err(|e| diagnostic(AMS_DIAG_CODE, rhs.span, format!("{decl}: {e}")))?;

    let (x0, _) = r.integer(val, "initial")?;
    let (h, horizon_span) = r.integer(val, "horizon")?;
    let (tol, _) = r.integer(val, "tolerance")?;

    let mut modes = Vec::new();
    let mut mode_spans = Vec::new();
    for md in r.list(val, "modes")? {
        if !matches!(md.kind, ValueKind::Int | ValueKind::Nat) {
            return Err(diagnostic(
                AMS_DIAG_CODE,
                md.span,
                format!("{decl}: a mode is a constant number"),
            ));
        }
        modes.push(md.int);
        mode_spans.push(md.span);
    }

    let mut transitions = Vec::new();
    for tr in r.list(val, "transitions")? {
        let (src, _) = r.integer(&tr, "src")?;
        let (dst, _) = r.integer(&tr, "dst")?;
        let (threshold, _) = r.integer(&tr, "threshold")?;
        transitions.push(AmsTransition {
            from: src,
            to: dst,
            threshold: threshold as f64,
            span: tr.span,
        });
    }

    let read_intervals = |field: &str| -> Result<Vec<AmsInterval>, CoreDiagnostic> {
        let mut items = Vec::new();
        for it in r.list(val, field)? {
            let (lo, _) = r.integer(&it, "lo")?;
            let (hi, _) = r.integer(&it, "hi")?;
            items.push(AmsInterval {
                lo: lo as f64,
                hi: hi as f64,
                span: it.span,
            });
        }
        Ok(items)
    };
    let bounds = read_intervals("bounds")?;
    let unsafe_sets = read_intervals("unsafe")?;

    let mut clocks = BTreeMap::new();
    for c in r.list(val, "clocks")? {
        let (d, _) = r.integer(&c, "domain")?;
        let (hz, _) = r.integer(&c, "hertz")?;
        clocks.insert(d, hz);
    }

    let mut crossings = Vec::new();
    for c in r.list(val, "crossings")? {
        let (from, _) = r.integer(&c, "src")?;
        let (to, _) = r.integer(&c, "dst")?;
        let sync = r.field(&c, "synchronized")?;
        if sync.kind != ValueKind::Bool {
            return Err(diagnostic(
                AMS_DIAG_CODE,
                sync.span,
                format!("{decl}: synchronized is a constant Bool"),
            ));
        }
        crossings.push(AmsCrossing {
            from,
            to,
            synchronized: sync.bool_val,
            span: c.span,
        });
    }

    Ok(AmsModel {
        decl: decl.to_string(),
        name,
        span: val.span,
        rhs: rhs.name,
        a: a as f64,
        b: b as f64,
        initial: x0 as f64,
        horizon: h as f64,
        modes,
        mode_spans,
        transitions,
        bounds,
        unsafe_sets,
        clocks,
        crossings,
        tolerance: (tol as f64) / 1e6,
        horizon_span,
    })
}

impl AmsModel {
    fn rate(&self) -> f64 {
        self.a / 1000.0
    }

    fn offset(&self) -> f64 {
        self.b / 1000.0
    }

    fn at(&self, t: f64) -> f64 {
        let (r, c) = (self.rate(), self.offset());
        if r == 0.0 {
            self.initial + c * t
        } else {
            (self.initial + c / r) * (r * t).exp() - c / r
        }
    }

    fn range(&self) -> (f64, f64) {
        let (a, b) = (self.at(0.0), self.at(self.horizon));
        (a.min(b), a.max(b))
    }

    fn diag(&self, span: Span, msg: String) -> CoreDiagnostic {
        let at = if span == Span::ZERO { self.span } else { span };
        diagnostic(AMS_DIAG_CODE, at, format!("{}: {msg}", self.decl))
    }

    fn check_types(&self) -> Result<(), CoreDiagnostic> {
        let mut declared: DetHashSet<i64> = det_set();
        for (i, &id) in self.modes.iter().enumerate() {
            if !declared.insert(id) {
                return Err(self.diag(self.mode_spans[i], format!("mode {id} declared twice")));
            }
        }
        for tr in &self.transitions {
            if !declared.contains(&tr.from) || !declared.contains(&tr.to) {
                return Err(self.diag(
                    tr.span,
                    format!("transition {}→{} between undeclared modes", tr.from, tr.to),
                ));
            }
        }
        Ok(())
    }

    fn crossing_times(&self) -> Vec<f64> {
        let (r, c) = (self.rate(), self.offset());
        self.transitions
            .iter()
            .map(|tr| {
                let t = if r != 0.0 {
                    let base = self.initial + c / r;
                    let ratio = (tr.threshold + c / r) / base;
                    if base == 0.0 || ratio <= 0.0 {
                        return -1.0;
                    }
                    ratio.ln() / r
                } else if c != 0.0 {
                    (tr.threshold - self.initial) / c
                } else {
                    return -1.0;
                };
                if t >= 0.0 && t <= self.horizon {
                    t
                } else {
                    -1.0
                }
            })
            .collect()
    }

    fn check_refinements(&self) -> Result<(), CoreDiagnostic> {
        let (lo, hi) = self.range();
        for b in &self.bounds {
            if lo < b.lo || hi > b.hi {
                return Err(self.diag(
                    b.span,
                    format!(
                        "x ranges over [{lo}, {hi}], outside bound [{}, {}]",
                        b.lo, b.hi
                    ),
                ));
            }
        }
        Ok(())
    }

    fn check_clock_domains(&self) -> Result<(), CoreDiagnostic> {
        for c in &self.crossings {
            let (Some(&fa), Some(&fb)) = (self.clocks.get(&c.from), self.clocks.get(&c.to)) else {
                return Err(self.diag(
                    c.span,
                    format!("crossing {}→{} names an undeclared clock", c.from, c.to),
                ));
            };
            if c.from != c.to && fa != fb && !c.synchronized {
                return Err(self.diag(
                    c.span,
                    format!("unsynchronized crossing from {fa} Hz to {fb} Hz"),
                ));
            }
        }
        Ok(())
    }

    fn check_semantics(&self) -> Result<(), CoreDiagnostic> {
        if self.horizon <= 0.0 {
            return Err(self.diag(self.horizon_span, "non-positive horizon".to_string()));
        }
        if !self.at(self.horizon).is_finite() {
            return Err(self.diag(
                self.horizon_span,
                "solution diverges on the horizon".to_string(),
            ));
        }
        Ok(())
    }

    fn verify_reachability(&self) -> Result<(), CoreDiagnostic> {
        let (lo, hi) = self.range();
        for u in &self.unsafe_sets {
            if hi >= u.lo && lo <= u.hi {
                return Err(self.diag(
                    u.span,
                    format!(
                        "reachable [{lo}, {hi}] meets unsafe [{}, {}]",
                        u.lo, u.hi
                    ),
                ));
            }
        }
        Ok(())
    }

    fn lower_analog(&self) -> Result<(f64, f64), CoreDiagnostic> {
        let (lo, hi) = self.range();
        let full = lo.abs().max(hi.abs());
        if full == 0.0 {
            return Ok((0.0, 0.0));
        }
        let rel = full / 256.0 / 2.0 / full;
        if rel > self.tolerance {
            return Err(self.diag(
                self.span,
                format!(
                    "8-bit analog error {:.0} ppm exceeds the {} ppm budget",
                    rel * 1e6,
                    self.tolerance * 1e6
                ),
            ));
        }
        Ok((full, rel * 1e6))
    }

    fn step_function(&self) -> Decl {
        let span = self.span;
        let int_t = || Term {
            kind: TermKind::Con,
            name: "Int".to_string(),
            span,
            ..Term::default()
        };
        let v = |name: &str| Term {
            kind: TermKind::Var,
            name: name.to_string(),
            ty: Some(Box::new(int_t())),
            span,
            ..Term::default()
        };
        let lit = |n: i64| Term {
            kind: TermKind::Lit,
            name: "int".to_string(),
            text: n.to_string(),
            value: n as u64,
            ty: Some(Box::new(int_t())),
            span,
            ..Term::default()
        };
        let prim = |op: &str, a: Term, b: Term| Term {
            kind: TermKind::Prim,
            name: op.to_string(),
            args: vec![a, b],
            ty: Some(Box::new(int_t())),
            span,
            ..Term::default()
        };
        let app_rhs = |arg: Term| Term {
            kind: TermKind::App,
            args: vec![
                Term {
                    kind: TermKind::Var,
                    name: self.rhs.clone(),
                    span,
                    ..Term::default()
                },
                arg,
            ],
            ty: Some(Box::new(int_t())),
            span,
            ..Term::default()
        };
        let let_in = |name: &str, value: Term, body: Term| Term {
            kind: TermKind::Let,
            binds: vec![Binding {
                name: name.to_string(),
                mult: Mult::Unrestricted,
                ty: Some(Box::new(int_t())),
                span,
                ..Binding::default()
            }],
            args: vec![value, body],
            ty: Some(Box::new(int_t())),
            span,
            ..Term::default()
        };
        let f_of = |x: Term| prim("+", app_rhs(x), prim("*", app_rhs(lit(0)), lit(AMS_Q - 1)));
        let ahead = |k: Term, den: i64| prim("+", v("x"), prim("/", prim("*", v("h"), k), lit(den)));
        let sum = prim(
            "+",
            prim("+", v("k1"), prim("*", lit(2), v("k2"))),
            prim("+", prim("*", lit(2), v("k3")), v("k4")),
        );
        let body = let_in(
            "k1",
            f_of(v("x")),
            let_in(
                "k2",
                f_of(ahead(v("k1"), 2_000_000)),
                let_in(
                    "k3",
                    f_of(ahead(v("k2"), 2_000_000)),
                    let_in(
                        "k4",
                        f_of(ahead(v("k3"), 1_000_000)),
                        prim("+", v("x"), prim("/", prim("*", v("h"), sum), lit(6_000_000))),
                    ),
                ),
            ),
        );
        let param = |n: &str| Binding {
            name: n.to_string(),
            mult: Mult::Unrestricted,
            ty: Some(Box::new(int_t())),
            span,
            ..Binding::default()
        };
        Decl {
            kind: "fn".to_string(),
            name: format!("{}_step", self.name),
            modifiers: vec!["total".to_string()],
            params: vec![param("x"), param("h")],
            result: Some(Box::new(int_t())),
            body: Some(Box::new(body)),
            span,
            ..Decl::default()
        }
    }

    fn generate_simulation(
        &self,
        md: &ModuleData,
    ) -> Result<(Decl, i64, i64, Vec<i64>, f64), CoreDiagnostic> {
        let d = self.step_function();
        let mut ext = md.clone();
        ext.decls.push(d.clone());
        let ev_view = DomainView::from_module(ext);
        let mut ev = ev_view.evaluator();
        let empty_env = det_map();
        let int_t = Term {
            kind: TermKind::Con,
            name: "Int".to_string(),
            ..Term::default()
        };
        let eval_step = |ev: &mut crate::view::Evaluator<'_>, x: i64, h: i64| -> Option<i64> {
            let call = Term {
                kind: TermKind::App,
                args: vec![
                    Term {
                        kind: TermKind::Var,
                        name: d.name.clone(),
                        ..Term::default()
                    },
                    Term {
                        kind: TermKind::Lit,
                        name: "int".to_string(),
                        text: x.to_string(),
                        value: x as u64,
                        ty: Some(Box::new(int_t.clone())),
                        ..Term::default()
                    },
                    Term {
                        kind: TermKind::Lit,
                        name: "int".to_string(),
                        text: h.to_string(),
                        value: h as u64,
                        ty: Some(Box::new(int_t.clone())),
                        ..Term::default()
                    },
                ],
                ..Term::default()
            };
            let r = ev.eval(&call, &empty_env)?;
            (r.kind == ValueKind::Int).then_some(r.int)
        };

        let scale = self.at(0.0).abs().max(self.at(self.horizon).abs());
        let horizon = (self.horizon * 1000.0) as i64;
        let mut steps = 4i64;
        while steps <= (1 << 12) {
            if horizon % steps == 0 {
                let h = horizon / steps;
                let mut x = (self.initial * (AMS_Q as f64)) as i64;
                let mut worst = 0.0f64;
                let mut samples = Vec::new();
                let mut ok = true;
                for i in 1..=steps {
                    let Some(next) = eval_step(&mut ev, x, h) else {
                        ok = false;
                        break;
                    };
                    x = next;
                    let exact = self.at(((i * h) as f64) / 1000.0);
                    worst = worst.max(((x as f64) / (AMS_Q as f64) - exact).abs());
                    if samples.len() < 64 {
                        samples.push(x);
                    }
                }
                if ok && ((scale == 0.0 && worst == 0.0) || (scale > 0.0 && worst / scale <= self.tolerance))
                {
                    let max_err = worst / scale.max(1e-300);
                    return Ok((d, h, steps, samples, max_err));
                }
            }
            steps *= 2;
        }
        Err(self.diag(
            self.horizon_span,
            "no step size dividing the horizon meets the tolerance in fixed point".to_string(),
        ))
    }
}

fn ams_each_model(
    v: &DomainView,
    f: impl Fn(&AmsModel) -> Result<CborValue, CoreDiagnostic>,
) -> Result<Option<DomainOutcome>, DomainError> {
    let ms = ams_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ms.len());
    for m in &ms {
        let res = f(m)?;
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            ("result", res),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn ams_hybrid_type_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        m.check_types()?;
        Ok(cbor_map([
            ("modes", cbor_usize(m.modes.len())),
            ("transitions", cbor_usize(m.transitions.len())),
        ]))
    })
}

fn ams_zero_crossing_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        let times = m.crossing_times();
        let mut out = Vec::with_capacity(times.len());
        for (i, t) in times.into_iter().enumerate() {
            if t < 0.0 {
                let tr = &m.transitions[i];
                return Err(diagnostic(
                    AMS_DIAG_CODE,
                    tr.span,
                    format!(
                        "{}: x never crosses {} on the horizon: transition {}→{} is never taken",
                        m.decl, tr.threshold, tr.from, tr.to
                    ),
                ));
            }
            out.push(cbor_i64(milli(t)));
        }
        Ok(cbor_map([("crossing_milli", CborValue::Array(out))]))
    })
}

fn ams_ode_refine_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        m.check_refinements()?;
        let (lo, hi) = m.range();
        Ok(cbor_map([(
            "range_milli",
            CborValue::Array(vec![cbor_i64(milli(lo)), cbor_i64(milli(hi))]),
        )]))
    })
}

fn ams_clock_domain_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        m.check_clock_domains()?;
        Ok(cbor_map([("crossings", cbor_usize(m.crossings.len()))]))
    })
}

fn ams_semantic_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        m.check_semantics()?;
        Ok(cbor_map([
            ("rate_milli", cbor_i64(milli(m.a / 1000.0))),
            ("offset_milli", cbor_i64(milli(m.b / 1000.0))),
        ]))
    })
}

fn ams_reachability_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    ams_each_model(v, |m| {
        m.verify_reachability()?;
        Ok(cbor_map([("unsafe_sets", cbor_usize(m.unsafe_sets.len()))]))
    })
}

fn ams_hybrid_codegen(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ms = ams_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut record = Vec::with_capacity(ms.len());
    for m in &ms {
        let (step, h, steps, samples, max_err) = m.generate_simulation(&v.data)?;
        if out.decls.iter().any(|d| d.name == step.name) {
            return Err(diagnostic(
                AMS_DIAG_CODE,
                m.span,
                format!(
                    "{}: the simulation step {} would redefine a declaration",
                    m.decl, step.name
                ),
            )
            .into());
        }
        let fn_name = step.name.clone();
        out.decls.push(step);
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            (
                "result",
                cbor_map([
                    ("function", CborValue::Text(fn_name)),
                    ("step_milli", cbor_i64(h)),
                    ("steps", cbor_i64(steps)),
                    (
                        "samples_q20",
                        CborValue::Array(samples.into_iter().map(cbor_i64).collect()),
                    ),
                    ("max_error_ppm", cbor_i64((max_err * 1e6).round() as i64)),
                ]),
            ),
        ]));
    }
    Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
}

#[derive(Debug, Clone, Serialize)]
struct AnalogConfig {
    decl: String,
    gain_milli: i64,
    offset_milli: i64,
    initial_milli: i64,
    full_scale_milli: i64,
    converter_bits: usize,
    error_ppm: i64,
}

fn check_analog(m: &AmsModel, cfg: &AnalogConfig) -> Result<(), DomainError> {
    let full = (cfg.full_scale_milli as f64) / 1000.0;
    if full == 0.0 {
        return Ok(());
    }
    let lsb = full / ((1usize << cfg.converter_bits) as f64);
    let mut worst = 0.0f64;
    for i in 0..=256 {
        let x = m.at(m.horizon * (i as f64) / 256.0);
        let q = (x / lsb).round() * lsb;
        worst = worst.max((q - x).abs());
    }
    let rel = worst / full;
    if rel * 1e6 > (cfg.error_ppm as f64) + 1.0 || rel > m.tolerance {
        return Err(DomainError::Message(format!(
            "analog: {}: quantization error {:.0} ppm exceeds the configured {} ppm or the tolerance",
            m.decl,
            rel * 1e6,
            cfg.error_ppm
        )));
    }
    Ok(())
}

fn analog_configs(v: &DomainView) -> Result<(Vec<AnalogConfig>, Vec<CoreDiagnostic>), DomainError> {
    let ms = ams_extract(v)?;
    let mut configs = Vec::new();
    let mut unlowered = Vec::new();
    for m in &ms {
        m.check_semantics()?;
        match m.lower_analog() {
            Ok((full_scale, error_ppm)) => {
                let cfg = AnalogConfig {
                    decl: m.decl.clone(),
                    gain_milli: m.a as i64,
                    offset_milli: m.b as i64,
                    initial_milli: milli(m.initial),
                    full_scale_milli: milli(full_scale),
                    converter_bits: 8,
                    error_ppm: error_ppm.ceil() as i64,
                };
                check_analog(m, &cfg)?;
                configs.push(cfg);
            }
            Err(d) => unlowered.push(d),
        }
    }
    Ok((configs, unlowered))
}

fn ams_analog_approx_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let (configs, _) = analog_configs(v)?;
    if configs.is_empty() {
        return Ok(None);
    }
    let jv = serde_json::to_value(&configs).map_err(|e| DomainError::Message(e.to_string()))?;
    Ok(Some(DomainOutcome::checked(json_to_cbor(&jv))))
}

fn emit_analog(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let (configs, unlowered) = analog_configs(v)?;
    if configs.is_empty() {
        if let Some(first) = unlowered.into_iter().next() {
            return Err(DomainError::Diagnostic(first));
        }
        return Err(DomainError::Message(
            "--emit analog needs at least one approximable Analog.hybrid model, the module has 0"
                .to_string(),
        ));
    }
    serde_json::to_vec_pretty(&configs).map_err(|e| DomainError::Message(e.to_string()))
}

// ===========================================================================
// 2. CGRA — Coarse-Grained Reconfigurable Array (§40.2)
// ===========================================================================

const CGRA_DIAG_CODE: &str = "domain-cgra";

static CGRA_TABLE: DomainTable = DomainTable {
    location: "crates/hi-domains/src/domains/hardware.rs::cgra",
    subject: "@[cgra] kernel",
    effects: None,
    passes: &[
        DomainPassSpec {
            name: "dfg-extract",
            class: DomainClass::Report,
            run: cgra_dfg_extract,
        },
        DomainPassSpec {
            name: "mrrg-build",
            class: DomainClass::Report,
            run: cgra_mrrg_build,
        },
        DomainPassSpec {
            name: "ii-select",
            class: DomainClass::Report,
            run: cgra_ii_select,
        },
        DomainPassSpec {
            name: "modulo-schedule",
            class: DomainClass::Report,
            run: cgra_modulo_schedule,
        },
        DomainPassSpec {
            name: "pe-place",
            class: DomainClass::Transform,
            run: cgra_pe_place,
        },
        DomainPassSpec {
            name: "route-lower",
            class: DomainClass::Artifact,
            run: cgra_route_lower,
        },
        DomainPassSpec {
            name: "graph-minor-verify",
            class: DomainClass::Check,
            run: cgra_graph_minor_verify,
        },
        DomainPassSpec {
            name: "branch-dim-lower",
            class: DomainClass::Transform,
            run: cgra_branch_dim_lower,
        },
    ],
    emitters: &[DomainEmitterSpec {
        name: "cgra",
        emit: emit_cgra,
    }],
};

#[derive(Debug, Clone, Copy, Serialize)]
struct CgraArray {
    rows: usize,
    cols: usize,
    regs: usize,
    #[serde(rename = "memCols")]
    mem_cols: usize,
}

const DEFAULT_CGRA_ARRAY: CgraArray = CgraArray {
    rows: 4,
    cols: 4,
    regs: 2,
    mem_cols: 1,
};

impl CgraArray {
    fn pes(self) -> usize {
        self.rows * self.cols
    }

    fn supports(self, pe: usize, class: &str) -> bool {
        class != "mem" || (pe % self.cols) < self.mem_cols
    }

    fn distance(self, p: usize, q: usize) -> usize {
        let dr = (p / self.cols).abs_diff(q / self.cols);
        let dc = (p % self.cols).abs_diff(q % self.cols);
        dr + dc
    }

    fn neighbors(self, p: usize) -> Vec<usize> {
        let (r, c) = (p / self.cols, p % self.cols);
        let mut out = Vec::with_capacity(4);
        if r > 0 {
            out.push(p - self.cols);
        }
        if r + 1 < self.rows {
            out.push(p + self.cols);
        }
        if c > 0 {
            out.push(p - 1);
        }
        if c + 1 < self.cols {
            out.push(p + 1);
        }
        out
    }

    fn unsupported(self, g: &CgraDfg) -> Option<usize> {
        for (i, n) in g.nodes.iter().enumerate() {
            if !(0..self.pes()).any(|p| self.supports(p, n.class)) {
                return Some(i);
            }
        }
        None
    }
}

fn cgra_latency(class: &str) -> usize {
    match class {
        "mul" | "mem" => 2,
        _ => 1,
    }
}

#[derive(Debug, Clone)]
struct CgraNode {
    op: String,
    class: &'static str,
    arms: BTreeMap<usize, usize>,
    span: Span,
}

fn cgra_exclusive(a: &CgraNode, b: &CgraNode) -> bool {
    a.arms
        .iter()
        .any(|(s, &arm)| b.arms.get(s).is_some_and(|&other| other != arm))
}

#[derive(Debug, Clone)]
struct CgraDfg {
    decl: String,
    span: Span,
    target: CgraArray,
    nodes: Vec<CgraNode>,
    preds: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct CgraRoute {
    from: usize,
    to: usize,
    start: usize,
    path: Vec<usize>,
}

#[derive(Debug, Clone)]
struct CgraMapping {
    ii: usize,
    time: Vec<usize>,
    pe: Vec<usize>,
    routes: Vec<CgraRoute>,
}

struct CgraKernel {
    g: CgraDfg,
    m: CgraMapping,
    mii: usize,
}

fn cgra_target(v: &DomainView, d: &Decl, name: &str) -> Result<CgraArray, CoreDiagnostic> {
    let bad = |msg: &str| {
        diagnostic(
            CGRA_DIAG_CODE,
            d.span,
            format!("{}: target {name}: {msg}", d.name),
        )
    };
    let Some(g) = v.decl(name) else {
        return Err(bad("not a global value"));
    };
    let Some(body) = g.body.as_deref() else {
        return Err(bad("not a global value"));
    };
    if !g.params.is_empty() {
        return Err(bad("not a global value"));
    }
    let Some(val) = v.eval(body) else {
        return Err(bad("not a constant"));
    };
    let mut f = [0i64; 4];
    for (i, field) in ["rows", "cols", "regs", "memCols"].iter().enumerate() {
        let Some(x) = v.field(&val, field) else {
            return Err(bad("not a std::hw.CgraTarget value"));
        };
        f[i] = x.int;
    }
    if f[0] < 1 || f[1] < 1 || f[2] < 0 || f[3] < 0 || f[3] > f[1] {
        return Err(bad(
            "a fabric has at least one row and column and at most cols memory columns",
        ));
    }
    Ok(CgraArray {
        rows: f[0] as usize,
        cols: f[1] as usize,
        regs: f[2] as usize,
        mem_cols: f[3] as usize,
    })
}

fn cgra_extract_kernel(v: &DomainView, d: &Decl) -> Result<CgraDfg, CoreDiagnostic> {
    let target = if let Some(args) = d.attr_args("cgra")
        && args.len() == 1
    {
        cgra_target(v, d, &args[0])?
    } else {
        DEFAULT_CGRA_ARRAY
    };
    let g = Dfg::build(&v.data, d)?;
    let mut uses = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            uses[a].push(i);
        }
    }
    let mut arms: Vec<Option<BTreeMap<usize, usize>>> = vec![None; g.nodes.len()];
    arms[g.result] = Some(BTreeMap::new());
    for id in (0..g.nodes.len()).rev() {
        if id == g.result {
            continue;
        }
        let mut common: Option<BTreeMap<usize, usize>> = None;
        for &u in &uses[id] {
            let Some(u_arms) = &arms[u] else {
                continue;
            };
            let mut mine = u_arms.clone();
            if g.nodes[u].kind == DfgKind::Select {
                let args = &g.nodes[u].args;
                if let Some(k) = args.iter().position(|&a| a == id)
                    && k > 0
                    && !args[k + 1..].contains(&id)
                {
                    mine.insert(u, k);
                }
            }
            common = Some(match common {
                None => mine,
                Some(prev) => prev
                    .into_iter()
                    .filter(|(s, arm)| mine.get(s) == Some(arm))
                    .collect(),
            });
        }
        arms[id] = common;
    }

    let mut op_map: DetHashMap<usize, usize> = det_map();
    let mut nodes = Vec::new();
    let mut preds = Vec::new();
    for (id, n) in g.nodes.iter().enumerate() {
        let class = match n.kind {
            DfgKind::Param | DfgKind::Const => continue,
            DfgKind::Prim if n.op == "*" || n.op == PRIM_MUL_WRAP => "mul",
            DfgKind::Prim | DfgKind::Select => "alu",
            DfgKind::Builtin if n.op.starts_with("array_") => "mem",
            _ => {
                return Err(diagnostic(
                    CGRA_DIAG_CODE,
                    n.span,
                    format!(
                        "{}: {} {} does not run on a processing element",
                        d.name, n.kind, n.op
                    ),
                ));
            }
        };
        let name = if n.kind == DfgKind::Select {
            "select".to_string()
        } else {
            n.op.clone()
        };
        let mut node_preds = Vec::new();
        for &a in &n.args {
            if let Some(&p) = op_map.get(&a)
                && !node_preds.contains(&p)
            {
                node_preds.push(p);
            }
        }
        node_preds.sort_unstable();
        op_map.insert(id, nodes.len());
        nodes.push(CgraNode {
            op: name,
            class,
            arms: arms[id].clone().unwrap_or_default(),
            span: n.span,
        });
        preds.push(node_preds);
    }
    for node in &mut nodes {
        let renamed = node
            .arms
            .iter()
            .filter_map(|(&s, &arm)| op_map.get(&s).map(|&idx| (idx, arm)))
            .collect();
        node.arms = renamed;
    }
    if nodes.is_empty() {
        return Err(diagnostic(
            CGRA_DIAG_CODE,
            d.span,
            format!("{} performs no operation", d.name),
        ));
    }
    Ok(CgraDfg {
        decl: d.name.clone(),
        span: d.span,
        target,
        nodes,
        preds,
    })
}

fn cgra_all_exclusive(g: &CgraDfg, members: &[usize], i: usize) -> bool {
    members
        .iter()
        .all(|&m| cgra_exclusive(&g.nodes[m], &g.nodes[i]))
}

fn cgra_mii(a: CgraArray, g: &CgraDfg) -> usize {
    let mut units: BTreeMap<&str, usize> = BTreeMap::new();
    for p in 0..a.pes() {
        for c in ["alu", "mul", "mem"] {
            if a.supports(p, c) {
                *units.entry(c).or_insert(0) += 1;
            }
        }
    }
    let mut by_class: BTreeMap<&str, Vec<Vec<usize>>> = BTreeMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let groups = by_class.entry(n.class).or_default();
        if let Some(grp) = groups.iter_mut().find(|grp| cgra_all_exclusive(g, grp, i)) {
            grp.push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    let mut mii = 1usize;
    for (class, groups) in by_class {
        let u = *units.get(class).unwrap_or(&1);
        let need = groups.len().div_ceil(u);
        mii = mii.max(need);
    }
    mii
}

fn cgra_schedule(a: CgraArray, g: &CgraDfg, ii: usize) -> Option<Vec<usize>> {
    let n = g.nodes.len();
    let mut units: BTreeMap<&str, usize> = BTreeMap::new();
    for p in 0..a.pes() {
        for c in ["alu", "mul", "mem"] {
            if a.supports(p, c) {
                *units.entry(c).or_insert(0) += 1;
            }
        }
    }
    let mut mrt: BTreeMap<&str, Vec<Vec<Vec<usize>>>> = BTreeMap::new();
    let mut time = vec![0usize; n];
    for v in 0..n {
        let class = g.nodes[v].class;
        let table = mrt.entry(class).or_insert_with(|| vec![Vec::new(); ii]);
        let est = g.preds[v]
            .iter()
            .map(|&u| time[u] + cgra_latency(g.nodes[u].class))
            .max()
            .unwrap_or(0);
        let mut placed = false;
        let cap = *units.get(class).unwrap_or(&0);
        for t in est..est + ii {
            let slot = &mut table[t % ii];
            if let Some(grp) = slot.iter_mut().find(|grp| cgra_all_exclusive(g, grp, v)) {
                grp.push(v);
                placed = true;
            } else if slot.len() < cap {
                slot.push(vec![v]);
                placed = true;
            }
            if placed {
                time[v] = t;
                break;
            }
        }
        if !placed {
            return None;
        }
    }
    Some(time)
}

#[allow(clippy::too_many_arguments)]
fn cgra_route(
    a: CgraArray,
    ii: usize,
    src: usize,
    dst: usize,
    start: usize,
    end: usize,
    u: usize,
    regs: &DetHashMap<(usize, usize), usize>,
    links: &DetHashMap<(usize, usize, usize), usize>,
    used_regs: &DetHashMap<(usize, usize), usize>,
    used_links: &DetHashMap<(usize, usize, usize), usize>,
) -> Option<Vec<usize>> {
    if start > end {
        return None;
    }
    let mut prev: DetHashMap<(usize, usize), (usize, usize)> = det_map();
    let mut queue = VecDeque::new();
    let mut seen: DetHashSet<(usize, usize)> = det_set();
    let mut starts: DetHashSet<(usize, usize)> = det_set();

    let mut push_start = |pe: usize| {
        let s = (pe, start);
        if seen.insert(s) {
            starts.insert(s);
            queue.push_back(s);
        }
    };
    push_start(src);
    for q in a.neighbors(src) {
        push_start(q);
    }

    while let Some(s) = queue.pop_front() {
        if s.0 == dst && s.1 == end {
            let mut path = Vec::new();
            let mut cur = s;
            loop {
                path.push(cur.0);
                if starts.contains(&cur) {
                    path.reverse();
                    return Some(path);
                }
                cur = prev[&cur];
            }
        }
        if s.1 == end {
            continue;
        }
        let mut next = Vec::with_capacity(5);
        next.push((s.0, s.1 + 1));
        for q in a.neighbors(s.0) {
            next.push((q, s.1 + 1));
        }
        for x in next {
            if seen.contains(&x) || a.distance(x.0, dst) > end - x.1 {
                continue;
            }
            if x.0 == s.0 {
                let k = (x.0, x.1 % ii);
                let used = regs.get(&k).copied().unwrap_or(0)
                    + used_regs.get(&k).copied().unwrap_or(0);
                if used >= a.regs {
                    continue;
                }
            } else {
                let k = (s.0, x.0, s.1 % ii);
                if links.get(&k).is_some_and(|&owner| owner != u) {
                    continue;
                }
                if used_links.get(&k).is_some_and(|&owner| owner != u) {
                    continue;
                }
            }
            seen.insert(x);
            prev.insert(x, s);
            queue.push_back(x);
        }
    }
    None
}

fn cgra_reserve(
    ii: usize,
    r: &CgraRoute,
    regs: &mut DetHashMap<(usize, usize), usize>,
    links: &mut DetHashMap<(usize, usize, usize), usize>,
) {
    for i in 1..r.path.len() {
        let t = r.start + i - 1;
        if r.path[i] == r.path[i - 1] {
            *regs.entry((r.path[i], (t + 1) % ii)).or_insert(0) += 1;
        } else {
            links.insert((r.path[i - 1], r.path[i], t % ii), r.from);
        }
    }
}

fn cgra_place_and_route(a: CgraArray, g: &CgraDfg, ii: usize) -> Option<CgraMapping> {
    let n = g.nodes.len();
    let mut time = vec![0usize; n];
    let mut pe = vec![usize::MAX; n];
    let mut fu: DetHashMap<(usize, usize), Vec<usize>> = det_map();
    let mut regs: DetHashMap<(usize, usize), usize> = det_map();
    let mut links: DetHashMap<(usize, usize, usize), usize> = det_map();
    let mut routes = Vec::new();

    for v in 0..n {
        let est = g.preds[v]
            .iter()
            .map(|&u| time[u] + cgra_latency(g.nodes[u].class))
            .max()
            .unwrap_or(0);
        let mut best: Option<(usize, usize, Vec<CgraRoute>)> = None;
        for t in est..=est + ii {
            if best.is_some() {
                break;
            }
            time[v] = t;
            for p in 0..a.pes() {
                if !a.supports(p, g.nodes[v].class) {
                    continue;
                }
                let key = (p, t % ii);
                if let Some(occ) = fu.get(&key)
                    && !occ.is_empty()
                    && !cgra_all_exclusive(g, occ, v)
                {
                    continue;
                }
                let mut cost = 0usize;
                let mut trial = Vec::new();
                let mut ok = true;
                let mut used_regs: DetHashMap<(usize, usize), usize> = det_map();
                let mut used_links: DetHashMap<(usize, usize, usize), usize> = det_map();
                for &u in &g.preds[v] {
                    let start = time[u] + cgra_latency(g.nodes[u].class);
                    let Some(path) = cgra_route(
                        a,
                        ii,
                        pe[u],
                        p,
                        start,
                        t,
                        u,
                        &regs,
                        &links,
                        &used_regs,
                        &used_links,
                    ) else {
                        ok = false;
                        break;
                    };
                    cost += path.len();
                    let r = CgraRoute {
                        from: u,
                        to: v,
                        start,
                        path,
                    };
                    cgra_reserve(ii, &r, &mut used_regs, &mut used_links);
                    trial.push(r);
                }
                if !ok {
                    continue;
                }
                if best.as_ref().is_none_or(|&(_, bc, _)| cost < bc) {
                    best = Some((p, cost, trial));
                }
            }
        }
        let (best_pe, _, best_routes) = best?;
        pe[v] = best_pe;
        fu.entry((best_pe, time[v] % ii)).or_default().push(v);
        for r in &best_routes {
            cgra_reserve(ii, r, &mut regs, &mut links);
        }
        routes.extend(best_routes);
    }

    Some(CgraMapping {
        ii,
        time,
        pe,
        routes,
    })
}

fn cgra_map(a: CgraArray, g: &CgraDfg) -> Result<(CgraMapping, usize), CoreDiagnostic> {
    if let Some(i) = a.unsupported(g) {
        return Err(diagnostic(
            CGRA_DIAG_CODE,
            g.nodes[i].span,
            format!(
                "{}: no PE of the {}×{} array executes {} ({})",
                g.decl, a.rows, a.cols, g.nodes[i].op, g.nodes[i].class
            ),
        ));
    }
    let mii = cgra_mii(a, g);
    for ii in mii..=mii + 32 {
        if cgra_schedule(a, g, ii).is_none() {
            continue;
        }
        if let Some(m) = cgra_place_and_route(a, g, ii) {
            return Ok((m, mii));
        }
    }
    Err(diagnostic(
        CGRA_DIAG_CODE,
        g.span,
        format!(
            "{} does not map onto the {}×{} array within II {}",
            g.decl,
            a.rows,
            a.cols,
            mii + 32
        ),
    ))
}

fn cgra_verify(a: CgraArray, g: &CgraDfg, m: &CgraMapping) -> Result<(), String> {
    if m.time.len() != g.nodes.len() || m.pe.len() != g.nodes.len() || m.ii < 1 {
        return Err(format!("cgra: {}: incomplete mapping", g.decl));
    }
    let mut fu: DetHashMap<(usize, usize), Vec<usize>> = det_map();
    for v in 0..g.nodes.len() {
        if !a.supports(m.pe[v], g.nodes[v].class) {
            return Err(format!(
                "cgra: {}: node {v} on a PE without {}",
                g.decl, g.nodes[v].class
            ));
        }
        let key = (m.pe[v], m.time[v] % m.ii);
        let occ = fu.entry(key).or_default();
        if !cgra_all_exclusive(g, occ, v) {
            return Err(format!(
                "cgra: {}: function unit conflict at PE{} slot {}",
                g.decl, key.0, key.1
            ));
        }
        occ.push(v);
    }
    let mut routed: DetHashSet<(usize, usize)> = det_set();
    let mut regs: DetHashMap<(usize, usize), usize> = det_map();
    let mut links: DetHashMap<(usize, usize, usize), usize> = det_map();
    for r in &m.routes {
        if r.path.is_empty()
            || a.distance(r.path[0], m.pe[r.from]) > 1
            || *r.path.last().unwrap() != m.pe[r.to]
        {
            return Err(format!(
                "cgra: {}: route {}→{} does not connect its endpoints",
                g.decl, r.from, r.to
            ));
        }
        if r.start != m.time[r.from] + cgra_latency(g.nodes[r.from].class)
            || r.start + r.path.len() - 1 != m.time[r.to]
        {
            return Err(format!(
                "cgra: {}: route {}→{} has wrong timing",
                g.decl, r.from, r.to
            ));
        }
        for i in 1..r.path.len() {
            let t = r.start + i - 1;
            if r.path[i] == r.path[i - 1] {
                let k = (r.path[i], (t + 1) % m.ii);
                let cnt = regs.entry(k).or_insert(0);
                *cnt += 1;
                if *cnt > a.regs {
                    return Err(format!(
                        "cgra: {}: register file of PE{} full in slot {}",
                        g.decl, k.0, k.1
                    ));
                }
                continue;
            }
            if a.distance(r.path[i], r.path[i - 1]) != 1 {
                return Err(format!(
                    "cgra: {}: route {}→{} jumps between non-adjacent PEs",
                    g.decl, r.from, r.to
                ));
            }
            let k = (r.path[i - 1], r.path[i], t % m.ii);
            if links.get(&k).is_some_and(|&owner| owner != r.from) {
                return Err(format!("cgra: {}: link conflict", g.decl));
            }
            links.insert(k, r.from);
        }
        routed.insert((r.from, r.to));
    }
    for (v, ps) in g.preds.iter().enumerate() {
        for &u in ps {
            if !routed.contains(&(u, v)) {
                return Err(format!(
                    "cgra: {}: dependence {u}→{v} is not routed",
                    g.decl
                ));
            }
        }
    }
    Ok(())
}

fn cgra_shared_pairs(g: &CgraDfg, m: &CgraMapping) -> Vec<[usize; 2]> {
    let mut out = Vec::new();
    for i in 0..g.nodes.len() {
        for j in (i + 1)..g.nodes.len() {
            if m.pe[i] == m.pe[j] && m.time[i] % m.ii == m.time[j] % m.ii {
                out.push([i, j]);
            }
        }
    }
    out
}

fn cgra_build_mrrg(a: CgraArray, ii: usize) -> (usize, usize, usize) {
    let links: usize = (0..a.pes()).map(|p| a.neighbors(p).len()).sum();
    let per_slot_nodes = 3 * a.pes();
    let per_slot_edges = a.pes() * 4 + links * 2;
    (ii, per_slot_nodes * ii, per_slot_edges * ii)
}

fn cgra_kernels(v: &DomainView) -> Result<std::sync::Arc<Vec<CgraKernel>>, DomainError> {
    v.get_or_try_init_cached(|| {
        let decls = v.attributed("cgra");
        if decls.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(decls.len());
        for d in decls {
            let g = cgra_extract_kernel(v, d)?;
            let (m, mii) = cgra_map(g.target, &g)?;
            cgra_verify(g.target, &g, &m).map_err(DomainError::Message)?;
            out.push(CgraKernel { g, m, mii });
        }
        Ok(out)
    })
}

fn cgra_report(
    v: &DomainView,
    pick: impl Fn(&CgraKernel) -> serde_json::Value,
) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = cgra_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let mut fields = BTreeMap::new();
    let mut record = Vec::with_capacity(ks.len());
    for k in ks.iter() {
        let val = pick(k);
        record.push(cbor_map([
            ("decl", CborValue::Text(k.g.decl.clone())),
            ("result", json_to_cbor(&val)),
        ]));
        fields.insert(k.g.decl.clone(), val);
    }
    Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
}

fn cgra_dfg_extract(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    cgra_report(v, |k| {
        let ops: Vec<serde_json::Value> = k
            .g
            .nodes
            .iter()
            .map(|n| serde_json::json!({ "op": n.op, "class": n.class }))
            .collect();
        let mut edges: Vec<[usize; 2]> = Vec::new();
        for (v_idx, ps) in k.g.preds.iter().enumerate() {
            for &u in ps {
                edges.push([u, v_idx]);
            }
        }
        serde_json::json!({ "ops": ops, "edges": edges })
    })
}

fn cgra_mrrg_build(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    cgra_report(v, |k| {
        let (ii, nodes, edges) = cgra_build_mrrg(k.g.target, k.m.ii);
        serde_json::json!({ "ii": ii, "nodes": nodes, "edges": edges })
    })
}

fn cgra_ii_select(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    cgra_report(v, |k| serde_json::json!({ "mii": k.mii, "ii": k.m.ii }))
}

fn cgra_modulo_schedule(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    cgra_report(v, |k| serde_json::json!({ "ii": k.m.ii, "time": k.m.time }))
}

fn cgra_pe_place(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = cgra_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut fields = BTreeMap::new();
    let mut record = Vec::with_capacity(ks.len());
    for k in ks.iter() {
        let val = serde_json::json!({ "pe": k.m.pe });
        record.push(cbor_map([
            ("decl", CborValue::Text(k.g.decl.clone())),
            ("result", json_to_cbor(&val)),
        ]));
        fields.insert(k.g.decl.clone(), val);
        let attr = format!("cgra_pe_placed(ii={},ops={})", k.m.ii, k.m.pe.len());
        crate::splice::attach_attr_if_safe(&mut out, &k.g.decl, &attr);
        let entries: Vec<(i64, i64)> = k
            .m
            .pe
            .iter()
            .enumerate()
            .map(|(idx, &pe)| (idx as i64, pe as i64))
            .collect();
        let wname = format!("__hi_cgra_pe_{}", crate::splice::sanitize_ident(&k.g.decl));
        crate::splice::splice_int_dispatch(
            &mut out,
            wname,
            "op",
            &entries,
            -1,
            vec![attr],
            k.g.span,
        );
    }
    Ok(Some(DomainOutcome::transform_with_fields(
        CborValue::Array(record),
        out,
        fields,
    )))
}

fn cgra_branch_dim_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = cgra_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut fields = BTreeMap::new();
    let mut record = Vec::with_capacity(ks.len());
    for k in ks.iter() {
        let shared = cgra_shared_pairs(&k.g, &k.m);
        let val = serde_json::json!({ "shared": shared });
        record.push(cbor_map([
            ("decl", CborValue::Text(k.g.decl.clone())),
            ("result", json_to_cbor(&val)),
        ]));
        fields.insert(k.g.decl.clone(), val);
        let attr = format!("cgra_branch_dim(shared={})", shared.len());
        crate::splice::attach_attr_if_safe(&mut out, &k.g.decl, &attr);
        let wname = format!(
            "__hi_cgra_branch_dim_{}",
            crate::splice::sanitize_ident(&k.g.decl)
        );
        crate::splice::splice_int_witness(
            &mut out,
            wname,
            shared.len() as i64,
            vec![attr],
            k.g.span,
        );
    }
    Ok(Some(DomainOutcome::transform_with_fields(
        CborValue::Array(record),
        out,
        fields,
    )))
}

fn cgra_route_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = cgra_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let record: Vec<CborValue> = ks
        .iter()
        .map(|k| {
            let routes: Vec<CborValue> = k
                .m
                .routes
                .iter()
                .map(|r| {
                    cbor_map([
                        ("from", cbor_usize(r.from)),
                        ("to", cbor_usize(r.to)),
                        ("start", cbor_usize(r.start)),
                        (
                            "path",
                            CborValue::Array(r.path.iter().copied().map(cbor_usize).collect()),
                        ),
                    ])
                })
                .collect();
            cbor_map([
                ("decl", CborValue::Text(k.g.decl.clone())),
                (
                    "result",
                    cbor_map([("ii", cbor_usize(k.m.ii)), ("routes", CborValue::Array(routes))]),
                ),
            ])
        })
        .collect();
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn cgra_graph_minor_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = cgra_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let record: Vec<CborValue> = ks
        .iter()
        .map(|k| {
            cbor_map([
                ("decl", CborValue::Text(k.g.decl.clone())),
                (
                    "result",
                    cbor_map([
                        ("embedded", CborValue::Bool(true)),
                        ("ii", cbor_usize(k.m.ii)),
                    ]),
                ),
            ])
        })
        .collect();
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

#[derive(Serialize)]
struct CgraConfigOut<'a> {
    kernel: &'a str,
    target: CgraArray,
    ii: usize,
    ops: Vec<CgraOpOut<'a>>,
    routes: Vec<CgraRouteOut<'a>>,
}

#[derive(Serialize)]
struct CgraOpOut<'a> {
    op: &'a str,
    class: &'a str,
    pe: usize,
    cycle: usize,
}

#[derive(Serialize)]
struct CgraRouteOut<'a> {
    from: usize,
    to: usize,
    start: usize,
    path: &'a [usize],
}

fn emit_cgra(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let ks = cgra_kernels(v)?;
    require_single("cgra", "@[cgra] kernel", ks.len())?;
    let k = &ks[0];
    let cfg = CgraConfigOut {
        kernel: &k.g.decl,
        target: k.g.target,
        ii: k.m.ii,
        ops: k
            .g
            .nodes
            .iter()
            .enumerate()
            .map(|(v, n)| CgraOpOut {
                op: &n.op,
                class: n.class,
                pe: k.m.pe[v],
                cycle: k.m.time[v],
            })
            .collect(),
        routes: k
            .m
            .routes
            .iter()
            .map(|r| CgraRouteOut {
                from: r.from,
                to: r.to,
                start: r.start,
                path: &r.path,
            })
            .collect(),
    };
    serde_json::to_vec_pretty(&cfg).map_err(|e| DomainError::Message(e.to_string()))
}

// ===========================================================================
// 3. HLS — High-Level Synthesis & Hardware Lowering (§52.2, §17.9)
// ===========================================================================

const HLS_DIAG_CODE: &str = "domain-hls";

static HLS_TABLE: DomainTable = DomainTable {
    location: "crates/hi-domains/src/domains/hardware.rs::hls",
    subject: "@[hls], @[hw] or @[fsm] function",
    effects: None,
    passes: &[
        DomainPassSpec {
            name: "hw-lower",
            class: DomainClass::Artifact,
            run: hls_hw_lower,
        },
        DomainPassSpec {
            name: "time-affine-typecheck",
            class: DomainClass::Check,
            run: hls_time_affine_typecheck,
        },
        DomainPassSpec {
            name: "hls-schedule-verify",
            class: DomainClass::Check,
            run: hls_schedule_verify,
        },
        DomainPassSpec {
            name: "sat-validate-hls",
            class: DomainClass::Check,
            run: hls_sat_validate,
        },
        DomainPassSpec {
            name: "resource-share-verify",
            class: DomainClass::Check,
            run: hls_resource_share_verify,
        },
        DomainPassSpec {
            name: "device-calc-lower",
            class: DomainClass::Artifact,
            run: hls_device_calc_lower,
        },
        DomainPassSpec {
            name: "rewire-effect-verify",
            class: DomainClass::Check,
            run: hls_rewire_effect_verify,
        },
        DomainPassSpec {
            name: "fsm-extract",
            class: DomainClass::Transform,
            run: hls_fsm_extract,
        },
        DomainPassSpec {
            name: "rtl-emit",
            class: DomainClass::Artifact,
            run: hls_rtl_emit,
        },
        DomainPassSpec {
            name: "hls-correctness-cert",
            class: DomainClass::Report,
            run: hls_correctness_cert,
        },
    ],
    emitters: &[
        DomainEmitterSpec {
            name: "verilog",
            emit: emit_verilog,
        },
        DomainEmitterSpec {
            name: "mealy",
            emit: emit_mealy,
        },
    ],
};

#[derive(Debug, Clone, Copy)]
struct HlsUnit {
    count: usize,
    latency: usize,
}

#[derive(Debug, Clone)]
struct HlsNode {
    name: String,
    op: &'static str,
    args: Vec<String>,
}

impl HlsNode {
    fn unit(&self) -> &'static str {
        hls_unit_of(self.op)
    }
}

fn hls_unit_of(op: &str) -> &'static str {
    match op {
        "add" => "add",
        "sub" => "sub",
        "mul" => "mul",
        "and" => "and",
        "or" => "or",
        "xor" => "xor",
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => "compare",
        "mux" => "select",
        _ => "add",
    }
}

fn hls_arity(op: &str) -> usize {
    if op == "mux" { 3 } else { 2 }
}

fn hls_default_units() -> BTreeMap<&'static str, HlsUnit> {
    BTreeMap::from([
        ("add", HlsUnit { count: 1, latency: 1 }),
        ("sub", HlsUnit { count: 1, latency: 1 }),
        ("mul", HlsUnit { count: 1, latency: 2 }),
        ("and", HlsUnit { count: 1, latency: 1 }),
        ("or", HlsUnit { count: 1, latency: 1 }),
        ("xor", HlsUnit { count: 1, latency: 1 }),
        ("compare", HlsUnit { count: 1, latency: 1 }),
        ("select", HlsUnit { count: 1, latency: 1 }),
    ])
}

fn hls_op_of(prim: &str) -> Option<&'static str> {
    Some(match prim {
        "+" | PRIM_ADD_WRAP => "add",
        "-" | PRIM_SUB_WRAP => "sub",
        "*" | PRIM_MUL_WRAP => "mul",
        "&" | "∧" | "&&" => "and",
        "|" | "∨" | "||" => "or",
        "^" => "xor",
        "<" => "lt",
        "≤" | "<=" => "le",
        ">" => "gt",
        "≥" | ">=" => "ge",
        "=" | "==" | "≡" => "eq",
        "≠" | "!=" => "ne",
        _ => return None,
    })
}

fn hls_eval_op(op: &str, a: &[u64]) -> u64 {
    match op {
        "lt" => u64::from((a[0] as i64) < (a[1] as i64)),
        "le" => u64::from((a[0] as i64) <= (a[1] as i64)),
        "gt" => u64::from((a[0] as i64) > (a[1] as i64)),
        "ge" => u64::from((a[0] as i64) >= (a[1] as i64)),
        "eq" => u64::from(a[0] == a[1]),
        "ne" => u64::from(a[0] != a[1]),
        "mux" => {
            if a[0] != 0 {
                a[1]
            } else {
                a[2]
            }
        }
        _ => {
            let mut acc = a[0];
            for &v in &a[1..] {
                match op {
                    "sub" => acc = acc.wrapping_sub(v),
                    "mul" => acc = acc.wrapping_mul(v),
                    "and" => acc &= v,
                    "or" => acc |= v,
                    "xor" => acc ^= v,
                    _ => acc = acc.wrapping_add(v),
                }
            }
            acc
        }
    }
}

fn verilog_expr(op: &str, args: &[String]) -> String {
    match op {
        "mux" => format!("{} ? {} : {}", args[0], args[1], args[2]),
        "lt" | "le" | "gt" | "ge" => {
            let sym = match op {
                "lt" => " < ",
                "le" => " <= ",
                "gt" => " > ",
                "ge" => " >= ",
                _ => unreachable!(),
            };
            format!("$signed({}){}$signed({})", args[0], sym, args[1])
        }
        _ => {
            let sym = match op {
                "add" => " + ",
                "sub" => " - ",
                "mul" => " * ",
                "and" => " & ",
                "or" => " | ",
                "xor" => " ^ ",
                "eq" => " == ",
                "ne" => " != ",
                _ => " + ",
            };
            args.join(sym)
        }
    }
}

fn is_int_type(mut t: Option<&Term>) -> bool {
    while let Some(cur) = t {
        if cur.kind == TermKind::Refine && !cur.args.is_empty() {
            t = Some(&cur.args[0]);
        } else {
            return cur.kind == TermKind::Con && (cur.name == "Int" || cur.name == "Nat");
        }
    }
    false
}

fn is_bool_type(t: Option<&Term>) -> bool {
    t.is_some_and(|cur| cur.kind == TermKind::Con && cur.name == "Bool")
}

#[derive(Clone)]
struct HlsDesign {
    decl: String,
    span: Span,
    units: BTreeMap<&'static str, HlsUnit>,
    nodes: Vec<HlsNode>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    consts: BTreeMap<String, u64>,
    spans: BTreeMap<String, Span>,
    latency: usize,
    area: usize,
    high: BTreeSet<String>,
    high_result: bool,
    index: BTreeMap<String, usize>,
    dfg: Dfg,
}

#[derive(Debug, Clone)]
struct HlsSchedule {
    start: Vec<usize>,
    latency: usize,
}

#[derive(Debug, Clone)]
struct HlsBinding {
    instance: Vec<usize>,
    registers: Vec<usize>,
    reg_count: usize,
}

#[derive(Debug, Clone)]
struct HlsSatCert {
    variables: usize,
    clauses: usize,
    optimal: bool,
}

#[derive(Default)]
struct HlsSynthCache {
    scheduled: Option<(HlsSchedule, HlsBinding, bool)>,
    rtl: Option<String>,
    sat: Option<(HlsSatCert, usize, bool)>,
}

fn hls_cache() -> &'static Mutex<DetHashMap<String, Arc<Mutex<HlsSynthCache>>>> {
    static CACHE: OnceLock<Mutex<DetHashMap<String, Arc<Mutex<HlsSynthCache>>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(det_map()))
}

fn hls_units_of(
    v: &DomainView,
    d: &Decl,
    name: &str,
) -> Result<BTreeMap<&'static str, HlsUnit>, CoreDiagnostic> {
    let bad = |msg: String| {
        diagnostic(
            HLS_DIAG_CODE,
            d.span,
            format!("{}: units {name}: {msg}", d.name),
        )
    };
    let Some(g) = v.decl(name) else {
        return Err(bad("not a global value".to_string()));
    };
    let Some(body) = g.body.as_deref() else {
        return Err(bad("not a global value".to_string()));
    };
    if !g.params.is_empty() {
        return Err(bad("not a global value".to_string()));
    }
    let Some(val) = v.eval(body) else {
        return Err(bad("not a constant".to_string()));
    };
    let mut out = BTreeMap::new();
    let specs: &[(&str, &[&str])] = &[
        ("add", &["add"]),
        ("sub", &["sub"]),
        ("mul", &["mul"]),
        ("logic", &["and", "or", "xor"]),
        ("compare", &["compare"]),
        ("select", &["select"]),
    ];
    for &(field, classes) in specs {
        let Some(u) = v.field(&val, field) else {
            return Err(bad("not a std::hw.Units value".to_string()));
        };
        let (Some(count), Some(lat)) = (v.field(&u, "count"), v.field(&u, "latency")) else {
            return Err(bad(format!(
                "the {field} units need a count and a latency of at least 1"
            )));
        };
        if count.int < 1 || lat.int < 1 {
            return Err(bad(format!(
                "the {field} units need a count and a latency of at least 1"
            )));
        }
        for &c in classes {
            out.insert(
                c,
                HlsUnit {
                    count: count.int as usize,
                    latency: lat.int as usize,
                },
            );
        }
    }
    Ok(out)
}

fn hls_extract_one(v: &DomainView, d: &Decl, attr: &str) -> Result<HlsDesign, CoreDiagnostic> {
    let mut units = hls_default_units();
    let mut latency = 0usize;
    let mut area = 0usize;
    let mut high = BTreeSet::new();
    let mut high_result = false;

    for args in attr_each(d, "secret") {
        for x in args {
            if x == "result" {
                high_result = true;
                continue;
            }
            if !d.params.iter().any(|p| p.name == x) {
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    d.span,
                    format!("{}: @[secret({x})] names no parameter", d.name),
                ));
            }
            high.insert(x);
        }
    }

    if let Some(args) = d.attr_args(attr) {
        for (i, x) in args.iter().enumerate() {
            if i == 2 {
                units = hls_units_of(v, d, x)?;
                continue;
            }
            if i >= 2 {
                continue;
            }
            let Ok(n) = x.parse::<i64>() else {
                let kind = if i == 0 { "latency" } else { "area" };
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    d.span,
                    format!("{}: the {kind} budget {x:?} is not a positive integer", d.name),
                ));
            };
            if n < 1 {
                let kind = if i == 0 { "latency" } else { "area" };
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    d.span,
                    format!("{}: the {kind} budget {x:?} is not a positive integer", d.name),
                ));
            }
            if i == 0 {
                latency = n as usize;
            } else {
                area = n as usize;
            }
        }
    }

    if !is_int_type(d.result.as_deref()) {
        let res_str = d
            .result
            .as_deref()
            .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
        return Err(diagnostic(
            HLS_DIAG_CODE,
            d.span,
            format!("{} returns {res_str}: a datapath computes an Int", d.name),
        ));
    }

    let g = Dfg::build(&v.data, d)?;
    let mut name_map: DetHashMap<usize, String> = det_map();
    let mut inputs = Vec::new();
    for &id in &g.params {
        let n = &g.nodes[id];
        if !is_int_type(n.ty.as_ref()) {
            let ty_str = n
                .ty
                .as_ref()
                .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
            return Err(diagnostic(
                HLS_DIAG_CODE,
                n.span,
                format!(
                    "{}: input {} has type {ty_str}; datapath inputs are Int",
                    d.name, n.name
                ),
            ));
        }
        name_map.insert(id, n.name.clone());
        inputs.push(n.name.clone());
    }

    let mut consts = BTreeMap::new();
    let mut spans = BTreeMap::new();
    let mut index = BTreeMap::new();
    let mut nodes = Vec::new();
    for (id, n) in g.nodes.iter().enumerate() {
        if name_map.contains_key(&id) {
            continue;
        }
        if n.kind == DfgKind::Const && (is_int_type(n.ty.as_ref()) || is_bool_type(n.ty.as_ref())) {
            let lit = format!("64'd{}", n.value as u64);
            consts.insert(lit.clone(), n.value as u64);
            name_map.insert(id, lit);
            continue;
        }
        let op = if n.kind == DfgKind::Select {
            Some("mux")
        } else if n.kind == DfgKind::Prim {
            hls_op_of(&n.op)
        } else {
            None
        };
        let Some(op) = op.filter(|&o| n.args.len() == hls_arity(o)) else {
            let mut what = n.kind.as_str().to_string();
            if !n.op.is_empty() {
                what.push(' ');
                what.push_str(&n.op);
            }
            return Err(diagnostic(
                HLS_DIAG_CODE,
                n.span,
                format!(
                    "{}: {what} has no fixed-latency unit: a datapath uses +, -, *, &, |, ^, comparisons, ∧, ∨ and conditionals on Int",
                    d.name
                ),
            ));
        };
        let nm = format!("n{id}");
        index.insert(nm.clone(), nodes.len());
        let args = n.args.iter().map(|a| name_map[a].clone()).collect();
        nodes.push(HlsNode {
            name: nm.clone(),
            op,
            args,
        });
        spans.insert(nm.clone(), n.span);
        name_map.insert(id, nm);
    }

    let res_name = name_map
        .get(&g.result)
        .cloned()
        .unwrap_or_default();
    if !index.contains_key(&res_name) {
        return Err(diagnostic(
            HLS_DIAG_CODE,
            d.span,
            format!(
                "{} computes no operation: its result is an input or a constant",
                d.name
            ),
        ));
    }

    Ok(HlsDesign {
        decl: d.name.clone(),
        span: d.span,
        units,
        nodes,
        inputs,
        outputs: vec![res_name],
        consts,
        spans,
        latency,
        area,
        high,
        high_result,
        index,
        dfg: g,
    })
}

fn hls_designs(v: &DomainView, attr: &str) -> Result<Vec<HlsDesign>, DomainError> {
    let mut out = Vec::new();
    for d in v.attributed(attr) {
        let des = hls_extract_one(v, d, attr)?;
        des.typecheck().map_err(DomainError::Message)?;
        out.push(des);
    }
    Ok(out)
}

impl HlsDesign {
    fn preds(&self) -> Vec<Vec<usize>> {
        self.nodes
            .iter()
            .map(|n| {
                n.args
                    .iter()
                    .filter_map(|a| self.index.get(a).copied())
                    .collect()
            })
            .collect()
    }

    fn typecheck(&self) -> Result<(), String> {
        for (i, n) in self.nodes.iter().enumerate() {
            if !self.units.contains_key(n.unit()) {
                return Err(format!(
                    "hls: {}: node {} uses undeclared unit {}",
                    self.decl,
                    n.name,
                    n.unit()
                ));
            }
            for a in &n.args {
                if let Some(&j) = self.index.get(a)
                    && j >= i
                {
                    return Err(format!(
                        "hls: {}: node {} reads {a} before it is computed",
                        self.decl, n.name
                    ));
                }
            }
        }
        for o in &self.outputs {
            if !self.index.contains_key(o) {
                return Err(format!("hls: {}: output {o} is not a node", self.decl));
            }
        }
        Ok(())
    }

    fn fingerprint(&self) -> String {
        let mut s = format!("{}|{}|{}|", self.decl, self.latency, self.area);
        for (c, u) in &self.units {
            s.push_str(&format!("{c}={}/{},", u.count, u.latency));
        }
        for n in &self.nodes {
            s.push_str(&format!("{}={}({});", n.name, n.op, n.args.join(",")));
        }
        for (c, v) in &self.consts {
            s.push_str(&format!("{c}={v};"));
        }
        s.push_str(&self.outputs.join(","));
        s
    }

    fn cache_entry(&self) -> Arc<Mutex<HlsSynthCache>> {
        let key = self.fingerprint();
        let mut map = hls_cache().lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 1024 && !map.contains_key(&key) {
            map.clear();
        }
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(HlsSynthCache::default()))),
        )
    }

    fn timing(&self) -> Result<(usize, usize), CoreDiagnostic> {
        let preds = self.preds();
        let n = self.nodes.len();
        let mut done = vec![0usize; n];
        let mut critical = 0usize;
        for i in 0..n {
            let start = preds[i].iter().map(|&p| done[p]).max().unwrap_or(0);
            done[i] = start + self.units[self.nodes[i].unit()].latency;
            critical = critical.max(done[i]);
        }
        if self.latency == 0 {
            return Ok((critical, 0));
        }
        let mut latest = vec![self.latency; n];
        let mut slack = 0usize;
        for i in (0..n).rev() {
            if latest[i] < done[i] {
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    self.spans.get(&self.nodes[i].name).copied().unwrap_or(self.span),
                    format!(
                        "{}: this operation completes at cycle {} at the earliest, after the latency budget of {} cycles",
                        self.decl, done[i], self.latency
                    ),
                ));
            }
            let lat = self.units[self.nodes[i].unit()].latency;
            let begin = latest[i].saturating_sub(lat);
            slack += latest[i] - done[i];
            for &p in &preds[i] {
                latest[p] = latest[p].min(begin);
            }
        }
        Ok((critical, slack))
    }

    fn list_schedule(&self) -> HlsSchedule {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let n = self.nodes.len();
        let preds = self.preds();
        let mut succs = vec![Vec::new(); n];
        let mut pending = vec![0usize; n];
        let mut asap_done = vec![0usize; n];
        let mut length = 0usize;
        for i in 0..n {
            let mut st = 0usize;
            for &p in &preds[i] {
                st = st.max(asap_done[p]);
                succs[p].push(i);
                pending[i] += 1;
            }
            asap_done[i] = st + self.units[self.nodes[i].unit()].latency;
            length = length.max(asap_done[i]);
        }
        let mut alap = vec![0usize; n];
        for i in (0..n).rev() {
            let lat = self.units[self.nodes[i].unit()].latency;
            let mut a = length.saturating_sub(lat);
            for &j in &succs[i] {
                a = a.min(alap[j].saturating_sub(lat));
            }
            alap[i] = a;
        }

        let mut class_ids: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut unit_list: Vec<HlsUnit> = Vec::new();
        let mut node_class = vec![0usize; n];
        for (i, nd) in self.nodes.iter().enumerate() {
            let c = *class_ids.entry(nd.unit()).or_insert_with(|| {
                let id = unit_list.len();
                unit_list.push(self.units[nd.unit()]);
                id
            });
            node_class[i] = c;
        }

        let mut ready: Vec<BinaryHeap<Reverse<(usize, usize)>>> =
            (0..unit_list.len()).map(|_| BinaryHeap::new()).collect();
        let mut running = vec![0usize; unit_list.len()];
        let mut queued = vec![false; unit_list.len()];
        let mut eligible = Vec::new();

        for i in 0..n {
            if pending[i] == 0 {
                let c = node_class[i];
                ready[c].push(Reverse((alap[i], i)));
                if !queued[c] {
                    queued[c] = true;
                    eligible.push(c);
                }
            }
        }

        let mut start = vec![0usize; n];
        let mut events: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
        let mut cycle = 0usize;
        let mut total = 0usize;
        let mut remaining = n;

        while remaining > 0 {
            let batch = std::mem::take(&mut eligible);
            for cid in batch {
                queued[cid] = false;
                let u = unit_list[cid];
                while !ready[cid].is_empty() && (u.latency == 0 || running[cid] < u.count) {
                    let Reverse((_, i)) = ready[cid].pop().unwrap();
                    start[i] = cycle;
                    total = total.max(cycle + u.latency);
                    remaining -= 1;
                    running[cid] += 1;
                    events.push(Reverse((cycle + u.latency.max(1), i)));
                }
            }
            if remaining == 0 {
                break;
            }
            if let Some(&Reverse((next_cycle, _))) = events.peek() {
                cycle = next_cycle;
                while let Some(&Reverse((ev_c, _))) = events.peek() {
                    if ev_c != cycle {
                        break;
                    }
                    let Reverse((_, i)) = events.pop().unwrap();
                    let cid = node_class[i];
                    running[cid] -= 1;
                    if !ready[cid].is_empty() && !queued[cid] {
                        queued[cid] = true;
                        eligible.push(cid);
                    }
                    for &j in &succs[i] {
                        pending[j] -= 1;
                        if pending[j] == 0 {
                            let c2 = node_class[j];
                            ready[c2].push(Reverse((alap[j], j)));
                            if !queued[c2] {
                                queued[c2] = true;
                                eligible.push(c2);
                            }
                        }
                    }
                }
            } else {
                break;
            }
        }

        HlsSchedule {
            start,
            latency: total,
        }
    }

    fn verify_schedule(&self, s: &HlsSchedule) -> Result<(), String> {
        let preds = self.preds();
        let mut usage: BTreeMap<(&'static str, usize), usize> = BTreeMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let u = self.units[n.unit()];
            for &p in &preds[i] {
                let p_lat = self.units[self.nodes[p].unit()].latency;
                if s.start[i] < s.start[p] + p_lat {
                    return Err(format!(
                        "hls: {}: {} starts before operand {} is ready",
                        self.decl, n.name, self.nodes[p].name
                    ));
                }
            }
            for k in 0..u.latency {
                let cnt = usage.entry((n.unit(), s.start[i] + k)).or_insert(0);
                *cnt += 1;
                if *cnt > u.count {
                    return Err(format!(
                        "hls: {}: more than {} {} units busy in cycle {}",
                        self.decl,
                        u.count,
                        n.unit(),
                        s.start[i] + k
                    ));
                }
            }
        }
        Ok(())
    }

    fn encode_sat(&self, bound: usize) -> (SatFormula, Vec<Vec<i32>>) {
        let mut f = SatFormula::new();
        let preds = self.preds();
        let lat = |i: usize| self.units[self.nodes[i].unit()].latency;
        let mut x = vec![Vec::with_capacity(bound); self.nodes.len()];
        for (i, xi) in x.iter_mut().enumerate() {
            for c in 0..bound {
                let v = f.new_var();
                if c + lat(i) > bound {
                    f.add([-v]);
                }
                xi.push(v);
            }
            f.exactly_one(xi);
        }
        for i in 0..self.nodes.len() {
            for &p in &preds[i] {
                let lp = lat(p);
                for c in 0..bound {
                    for cp in 0..bound {
                        if c < cp + lp {
                            f.add([-x[i][c], -x[p][cp]]);
                        }
                    }
                }
            }
        }
        let mut by_class: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            by_class.entry(n.unit()).or_default().push(i);
        }
        for (class, members) in by_class {
            let u = self.units[class];
            for cycle in 0..bound {
                let mut busy = Vec::new();
                for &i in &members {
                    let lo = cycle.saturating_sub(u.latency.saturating_sub(1));
                    for &lit in &x[i][lo..=cycle] {
                        busy.push(lit);
                    }
                }
                sat_at_most(&mut f, &busy, u.count);
            }
        }
        (f, x)
    }

    fn schedule_within(&self, bound: usize) -> Option<HlsSchedule> {
        let (f, x) = self.encode_sat(bound);
        let model = f.solve()?;
        let mut start = vec![0usize; self.nodes.len()];
        let mut latency = 0usize;
        for i in 0..self.nodes.len() {
            for (c, &lit) in x[i].iter().enumerate() {
                if model[lit as usize] {
                    start[i] = c;
                    latency = latency.max(c + self.units[self.nodes[i].unit()].latency);
                    break;
                }
            }
        }
        Some(HlsSchedule { start, latency })
    }

    fn validate_with_sat(&self, s: &HlsSchedule) -> Result<HlsSatCert, String> {
        let (f, x) = self.encode_sat(s.latency);
        let mut fixed = f.clone();
        for i in 0..self.nodes.len() {
            for (c, &lit) in x[i].iter().enumerate().take(s.latency) {
                if c == s.start[i] {
                    fixed.add([lit]);
                } else {
                    fixed.add([-lit]);
                }
            }
        }
        let Some(model) = fixed.solve() else {
            return Err(format!("hls: {}: schedule violates its SAT encoding", self.decl));
        };
        if !f.satisfies(&model) {
            return Err(format!("hls: {}: schedule violates its SAT encoding", self.decl));
        }
        let mut optimal = false;
        if s.latency > 1 && f.vars < 4000 {
            let (shorter, _) = self.encode_sat(s.latency - 1);
            optimal = shorter.solve().is_none();
        }
        Ok(HlsSatCert {
            variables: f.vars,
            clauses: f.clauses.len(),
            optimal,
        })
    }

    fn lifetimes(&self, s: &HlsSchedule) -> (Vec<usize>, Vec<usize>) {
        let n = self.nodes.len();
        let mut born = vec![0usize; n];
        let mut last_use = vec![0usize; n];
        for (i, nd) in self.nodes.iter().enumerate() {
            born[i] = s.start[i] + self.units[nd.unit()].latency;
            last_use[i] = if self.outputs.iter().any(|o| o == &nd.name) {
                s.latency
            } else {
                born[i]
            };
        }
        for (i, ps) in self.preds().iter().enumerate() {
            let use_cycle = s.start[i] + self.units[self.nodes[i].unit()].latency - 1;
            for &p in ps {
                last_use[p] = last_use[p].max(use_cycle);
            }
        }
        (born, last_use)
    }

    fn bind(&self, s: &HlsSchedule) -> HlsBinding {
        let n = self.nodes.len();
        let mut instance = vec![0usize; n];
        let mut registers = vec![0usize; n];
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| s.start[i]);

        let mut free_at: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
        for &i in &order {
            let class = self.nodes[i].unit();
            let slots = free_at.entry(class).or_default();
            let end = s.start[i] + self.units[class].latency;
            if let Some((k, t)) = slots.iter_mut().enumerate().find(|(_, t)| **t <= s.start[i]) {
                *t = end;
                instance[i] = k;
            } else {
                instance[i] = slots.len();
                slots.push(end);
            }
        }

        let (born, last_use) = self.lifetimes(s);
        let mut by_birth = order;
        by_birth.sort_by_key(|&i| born[i]);
        let mut reg_free: Vec<usize> = Vec::new();
        for &i in &by_birth {
            if let Some((k, t)) = reg_free.iter_mut().enumerate().find(|(_, t)| **t < born[i]) {
                *t = last_use[i];
                registers[i] = k;
            } else {
                registers[i] = reg_free.len();
                reg_free.push(last_use[i]);
            }
        }

        HlsBinding {
            instance,
            registers,
            reg_count: reg_free.len(),
        }
    }

    fn verify_binding(&self, s: &HlsSchedule, b: &HlsBinding) -> Result<(), String> {
        for i in 0..self.nodes.len() {
            for j in (i + 1)..self.nodes.len() {
                if self.nodes[i].unit() != self.nodes[j].unit() || b.instance[i] != b.instance[j] {
                    continue;
                }
                let li = self.units[self.nodes[i].unit()].latency;
                let lj = self.units[self.nodes[j].unit()].latency;
                if s.start[i] < s.start[j] + lj && s.start[j] < s.start[i] + li {
                    return Err(format!(
                        "hls: {}: {} and {} share an instance while both busy",
                        self.decl, self.nodes[i].name, self.nodes[j].name
                    ));
                }
            }
        }
        if b.reg_count > self.nodes.len() {
            return Err(format!("hls: {}: more registers than values", self.decl));
        }
        let (born, last_use) = self.lifetimes(s);
        for i in 0..self.nodes.len() {
            for j in 0..self.nodes.len() {
                if i != j
                    && b.registers[i] == b.registers[j]
                    && born[i] <= born[j]
                    && born[j] <= last_use[i]
                {
                    return Err(format!(
                        "hls: {}: {} overwrites {}'s register while it is live",
                        self.decl, self.nodes[j].name, self.nodes[i].name
                    ));
                }
            }
        }
        Ok(())
    }

    fn instances(&self, b: &HlsBinding) -> usize {
        let mut seen: BTreeSet<(&'static str, usize)> = BTreeSet::new();
        for (i, nd) in self.nodes.iter().enumerate() {
            seen.insert((nd.unit(), b.instance[i]));
        }
        seen.len()
    }

    fn scheduled(&self) -> Result<(HlsSchedule, HlsBinding, bool), String> {
        let entry = self.cache_entry();
        {
            let guard = entry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = &guard.scheduled {
                return Ok(cached.clone());
            }
        }
        let mut s = self.list_schedule();
        if self.latency > 0 && s.latency > self.latency {
            if let Some(within) = self.schedule_within(self.latency) {
                s = within;
            } else {
                let b = self.bind(&s);
                let res = (s, b, false);
                entry.lock().unwrap_or_else(|e| e.into_inner()).scheduled = Some(res.clone());
                return Ok(res);
            }
        }
        self.verify_schedule(&s)?;
        let b = self.bind(&s);
        self.verify_binding(&s, &b)?;
        let res = (s, b, true);
        entry.lock().unwrap_or_else(|e| e.into_inner()).scheduled = Some(res.clone());
        Ok(res)
    }

    fn scheduled_within(&self) -> Result<(HlsSchedule, HlsBinding), DomainError> {
        let (s, b, ok) = self.scheduled().map_err(DomainError::Message)?;
        if !ok {
            return Err(diagnostic(
                HLS_DIAG_CODE,
                self.span,
                format!(
                    "{}: the datapath needs {} cycles on its units; the latency budget is {}",
                    self.decl, s.latency, self.latency
                ),
            )
            .into());
        }
        Ok((s, b))
    }

    fn sat_validated(&self) -> Result<(HlsSatCert, usize, bool), String> {
        let entry = self.cache_entry();
        {
            let guard = entry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = &guard.sat {
                return Ok(cached.clone());
            }
        }
        let (s, _, ok) = self.scheduled()?;
        if !ok {
            let res = (
                HlsSatCert {
                    variables: 0,
                    clauses: 0,
                    optimal: false,
                },
                s.latency,
                false,
            );
            entry.lock().unwrap_or_else(|e| e.into_inner()).sat = Some(res.clone());
            return Ok(res);
        }
        let cert = self.validate_with_sat(&s)?;
        let res = (cert, s.latency, true);
        entry.lock().unwrap_or_else(|e| e.into_inner()).sat = Some(res.clone());
        Ok(res)
    }

    fn check_security(&self) -> Result<(), CoreDiagnostic> {
        if self.high_result || self.high.is_empty() {
            return Ok(());
        }
        let mut tainted: BTreeSet<String> = self.high.clone();
        let mut entry = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            for a in &n.args {
                if tainted.contains(a) {
                    if self.high.contains(a) {
                        entry.push(i);
                    }
                    tainted.insert(n.name.clone());
                }
            }
        }
        let out = &self.outputs[0];
        if !tainted.contains(out) {
            return Ok(());
        }
        let mut reaches = BTreeSet::new();
        reaches.insert(out.clone());
        for n in self.nodes.iter().rev() {
            if reaches.contains(&n.name) {
                for a in &n.args {
                    reaches.insert(a.clone());
                }
            }
        }
        for i in entry {
            let n = &self.nodes[i];
            if reaches.contains(&n.name) {
                let mut secret = Vec::new();
                for a in &n.args {
                    if self.high.contains(a) && !secret.contains(a) {
                        secret.push(a.clone());
                    }
                }
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    self.spans.get(&n.name).copied().unwrap_or(self.span),
                    format!(
                        "{}: secret {} flows here into the public result",
                        self.decl,
                        fmt_go_slice(&secret)
                    ),
                ));
            }
        }
        Err(diagnostic(
            HLS_DIAG_CODE,
            self.span,
            format!("{}: secret data flows into the public result", self.decl),
        ))
    }

    fn verilog(&self, s: &HlsSchedule, b: &HlsBinding) -> String {
        let operand = |a: &str| -> String {
            if let Some(&j) = self.index.get(a) {
                format!("r[{}]", b.registers[j])
            } else {
                a.to_string()
            }
        };
        let mod_name = self.decl.replace(['$', ':'], "_");
        let mut w = format!("module {mod_name}(input clk, input rst");
        let mut seen_inputs: DetHashSet<&str> = det_set();
        for n in &self.nodes {
            for a in &n.args {
                if self.consts.contains_key(a) || self.index.contains_key(a) {
                    continue;
                }
                if seen_inputs.insert(a.as_str()) {
                    w.push_str(", input [63:0] ");
                    w.push_str(a);
                }
            }
        }
        for o in &self.outputs {
            w.push_str(", output [63:0] out_");
            w.push_str(o);
        }
        let max_reg = b.reg_count.saturating_sub(1);
        w.push_str(&format!(
            ");\n  reg [31:0] state;\n  reg [63:0] r [0:{max_reg}];\n  always @(posedge clk) begin\n    if (rst) state <= 0; else state <= state + 1;\n    case (state)\n"
        ));
        let mut by_cycle: Vec<Vec<usize>> = vec![Vec::new(); s.latency];
        for (i, n) in self.nodes.iter().enumerate() {
            let end = s.start[i] + self.units[n.unit()].latency - 1;
            if end < s.latency {
                by_cycle[end].push(i);
            }
        }
        for (c, ops) in by_cycle.iter().enumerate() {
            w.push_str(&format!("      {c}: begin\n"));
            for &i in ops {
                let n = &self.nodes[i];
                let args: Vec<String> = n.args.iter().map(|a| operand(a)).collect();
                w.push_str(&format!(
                    "        r[{}] <= {};\n",
                    b.registers[i],
                    verilog_expr(n.op, &args)
                ));
            }
            w.push_str("      end\n");
        }
        w.push_str("    endcase\n  end\n");
        for o in &self.outputs {
            w.push_str(&format!("  assign out_{o} = {};\n", operand(o)));
        }
        w.push_str("endmodule\n");
        w
    }

    fn run_dataflow(&self, val: &mut DetHashMap<String, u64>) {
        for (name, &v) in &self.consts {
            val.insert(name.clone(), v);
        }
        for n in &self.nodes {
            let args: Vec<u64> = n.args.iter().map(|a| val[a]).collect();
            val.insert(n.name.clone(), hls_eval_op(n.op, &args));
        }
    }

    fn check_function(&self, val: &DetHashMap<String, u64>) -> Result<(), String> {
        let args: Vec<i64> = self.inputs.iter().map(|name| val[name] as i64).collect();
        let Some(want) = self.dfg.eval(&args) else {
            return Ok(());
        };
        let got = val[&self.outputs[0]];
        if got != (want as u64) {
            return Err(format!(
                "hls: {}: the datapath computes {}, the function {want}, on {}",
                self.decl,
                got as i64,
                fmt_go_slice(&args)
            ));
        }
        Ok(())
    }

    fn check_verilog(&self, src: &str) -> Result<(), String> {
        let m = parse_rtl(src)?;
        let mut values = vec![0u64; m.slots];
        let mut next = vec![0u64; m.max_writes];
        let mut got: DetHashMap<String, u64> = det_map();
        let mut val: DetHashMap<String, u64> = det_map();
        let mut rng = Rng::new(self.nodes.len() as u64, 1);
        for trial in 0..64 {
            for slot in &mut values[m.inputs.len()..] {
                *slot = 0;
            }
            for &(slot, v) in &m.consts {
                values[slot] = v;
            }
            val.clear();
            for (i, name) in m.inputs.iter().enumerate() {
                let v = if trial == 0 { 0 } else { rng.next_u64() };
                values[i] = v;
                val.insert(name.clone(), v);
            }
            for name in &self.inputs {
                val.entry(name.clone()).or_insert(0);
            }
            m.run(&mut values, &mut next, &mut got)?;
            self.run_dataflow(&mut val);
            self.check_function(&val)?;
            for o in &self.outputs {
                let want = val[o];
                let actual = got.get(o).copied().unwrap_or(0);
                if actual != want {
                    return Err(format!(
                        "hls: {}: the RTL computes {o} = {actual}, the design {want}",
                        self.decl
                    ));
                }
            }
        }
        Ok(())
    }

    fn verified_verilog(&self) -> Result<String, DomainError> {
        self.check_security()?;
        let (s, b) = self.scheduled_within()?;
        let entry = self.cache_entry();
        {
            let guard = entry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(src) = &guard.rtl {
                return Ok(src.clone());
            }
        }
        let src = self.verilog(&s, &b);
        self.check_verilog(&src).map_err(DomainError::Message)?;
        entry.lock().unwrap_or_else(|e| e.into_inner()).rtl = Some(src.clone());
        Ok(src)
    }

    fn lower_mealy(&self, s: &HlsSchedule, b: &HlsBinding) -> HlsMealy {
        let mut states = vec![Vec::new(); s.latency];
        for (i, n) in self.nodes.iter().enumerate() {
            let end = s.start[i] + self.units[n.unit()].latency - 1;
            let srcs = n
                .args
                .iter()
                .map(|x| {
                    if let Some(&j) = self.index.get(x) {
                        MealyOperand::Register {
                            register: b.registers[j],
                        }
                    } else if let Some(&v) = self.consts.get(x) {
                        MealyOperand::Const {
                            const_val: v.to_string(),
                        }
                    } else {
                        MealyOperand::Input { input: x.clone() }
                    }
                })
                .collect();
            states[end].push(MealyAction {
                unit: n.unit().to_string(),
                instance: b.instance[i],
                node: n.name.clone(),
                op: n.op.to_string(),
                dest: b.registers[i],
                srcs,
            });
        }
        HlsMealy {
            module: self.decl.clone(),
            inputs: self.inputs.clone(),
            registers: b.reg_count,
            states,
            output: b.registers[self.index[&self.outputs[0]]],
        }
    }

    fn check_mealy(&self, m: &HlsMealy) -> Result<(), String> {
        let mut val: DetHashMap<String, u64> = det_map();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for trial in 0..32 {
            val.clear();
            let mut in_map: DetHashMap<String, u64> = det_map();
            for name in &self.inputs {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = if trial == 0 { 0 } else { x };
                in_map.insert(name.clone(), v);
                val.insert(name.clone(), v);
            }
            let got = m.run(&in_map)?;
            self.run_dataflow(&mut val);
            let want = val[&self.outputs[0]];
            if got != want {
                return Err(format!(
                    "hls: {}: the Mealy machine computes {got}, the design {want}",
                    self.decl
                ));
            }
        }
        Ok(())
    }
}

/// Sinz sequential counter encoding `Σ lits ≤ k`.
fn sat_at_most(f: &mut SatFormula, lits: &[i32], k: usize) {
    if lits.len() <= k {
        return;
    }
    if k == 0 {
        for &l in lits {
            f.add([-l]);
        }
        return;
    }
    let mut s = vec![vec![0i32; k]; lits.len()];
    for row in &mut s {
        for slot in row {
            *slot = f.new_var();
        }
    }
    f.add([-lits[0], s[0][0]]);
    for &lit in s[0].iter().take(k).skip(1) {
        f.add([-lit]);
    }
    for i in 1..lits.len() {
        f.add([-lits[i], s[i][0]]);
        f.add([-s[i - 1][0], s[i][0]]);
        for j in 1..k {
            f.add([-lits[i], -s[i - 1][j - 1], s[i][j]]);
            f.add([-s[i - 1][j], s[i][j]]);
        }
        f.add([-lits[i], -s[i - 1][k - 1]]);
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum MealyOperand {
    Input { input: String },
    Const { #[serde(rename = "const")] const_val: String },
    Register { register: usize },
}

#[derive(Debug, Clone, Serialize)]
struct MealyAction {
    unit: String,
    instance: usize,
    node: String,
    op: String,
    dest: usize,
    srcs: Vec<MealyOperand>,
}

#[derive(Debug, Clone, Serialize)]
struct HlsMealy {
    module: String,
    inputs: Vec<String>,
    registers: usize,
    states: Vec<Vec<MealyAction>>,
    output: usize,
}

impl HlsMealy {
    fn run(&self, inputs: &DetHashMap<String, u64>) -> Result<u64, String> {
        let mut regs = vec![0u64; self.registers.max(1)];
        let mut next = Vec::new();
        for (c, acts) in self.states.iter().enumerate() {
            next.clear();
            for a in acts {
                let mut vals = Vec::with_capacity(a.srcs.len());
                for src in &a.srcs {
                    match src {
                        MealyOperand::Register { register } => vals.push(regs[*register]),
                        MealyOperand::Const { const_val } => {
                            let v = const_val
                                .parse::<u64>()
                                .map_err(|e| format!("hls: mealy {}: bad const: {e}", self.module))?;
                            vals.push(v);
                        }
                        MealyOperand::Input { input } => {
                            let Some(&v) = inputs.get(input) else {
                                return Err(format!(
                                    "hls: mealy {}: state {c} reads unknown input {input}",
                                    self.module
                                ));
                            };
                            vals.push(v);
                        }
                    }
                }
                next.push(hls_eval_op(&a.op, &vals));
            }
            for (k, a) in acts.iter().enumerate() {
                regs[a.dest] = next[k];
            }
        }
        Ok(regs[self.output])
    }
}

// --- Cycle-accurate Verilog RTL simulator ---

struct RtlExpr {
    start: usize,
    end: usize,
    op: &'static str,
    err: Option<String>,
}

struct RtlWrite {
    dest: usize,
    rhs: RtlExpr,
}

struct RtlModule {
    inputs: Vec<String>,
    consts: Vec<(usize, u64)>,
    args: Vec<usize>,
    writes: Vec<RtlWrite>,
    ends: Vec<usize>,
    outputs: BTreeMap<String, RtlExpr>,
    slots: usize,
    max_writes: usize,
}

impl RtlExpr {
    fn eval(&self, args: &[usize], values: &[u64]) -> Result<u64, String> {
        if let Some(err) = &self.err {
            return Err(err.clone());
        }
        let operands = &args[self.start..self.end];
        if self.op.is_empty() {
            return Ok(values[operands[0]]);
        }
        let vals: Vec<u64> = operands.iter().map(|&slot| values[slot]).collect();
        Ok(hls_eval_op(self.op, &vals))
    }
}

impl RtlModule {
    fn run(
        &self,
        values: &mut [u64],
        next: &mut [u64],
        out: &mut DetHashMap<String, u64>,
    ) -> Result<(), String> {
        let mut start = 0usize;
        for &end in &self.ends {
            let writes = &self.writes[start..end];
            for (i, w) in writes.iter().enumerate() {
                next[i] = w.rhs.eval(&self.args, values)?;
            }
            for (i, w) in writes.iter().enumerate() {
                values[w.dest] = next[i];
            }
            start = end;
        }
        for (name, expr) in &self.outputs {
            out.insert(name.clone(), expr.eval(&self.args, values)?);
        }
        Ok(())
    }
}

fn parse_rtl(src: &str) -> Result<RtlModule, String> {
    let mut inputs = Vec::new();
    let mut updates: Vec<(usize, usize, String)> = Vec::new();
    let mut outputs_raw: BTreeMap<String, String> = BTreeMap::new();
    let mut state: Option<usize> = None;
    let mut limit = 0usize;

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.starts_with("module ") {
            if let Some(start) = line.find('(')
                && let Some(end) = line.rfind(')')
            {
                for part in line[start + 1..end].split(',') {
                    let p = part.trim();
                    if let Some(name) = p.strip_prefix("input [63:0] ") {
                        inputs.push(name.trim().to_string());
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("r[") {
            if let Some(idx_end) = rest.find("] <= ")
                && let Some(rhs) = rest[idx_end + 5..].strip_suffix(';')
            {
                let Some(st) = state else {
                    return Err(format!("hls: rtl: register update outside a state: {line:?}"));
                };
                let reg: usize = rest[..idx_end]
                    .parse()
                    .map_err(|_| format!("hls: rtl: bad register in {line:?}"))?;
                updates.push((st, reg, rhs.to_string()));
            }
        } else if let Some(rest) = line.strip_prefix("assign out_") {
            if let Some(eq) = rest.find(" = ")
                && let Some(rhs) = rest[eq + 3..].strip_suffix(';')
            {
                outputs_raw.insert(rest[..eq].to_string(), rhs.to_string());
            }
        } else if let Some(prefix) = line.strip_suffix(": begin")
            && let Ok(st) = prefix.parse::<usize>()
        {
            state = Some(st);
            limit = limit.max(st + 1);
        }
    }

    let mut slots = inputs.len();
    let mut registers: DetHashMap<usize, usize> = det_map();
    let mut consts: Vec<(usize, u64)> = Vec::new();
    let mut args: Vec<usize> = Vec::new();
    let input_slots: DetHashMap<String, usize> = inputs
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    let reg_slot = |reg: usize, registers: &mut DetHashMap<usize, usize>, slots: &mut usize| {
        if let Some(&slot) = registers.get(&reg) {
            return slot;
        }
        let slot = *slots;
        *slots += 1;
        registers.insert(reg, slot);
        slot
    };

    let operand = |raw: &str,
                   registers: &mut DetHashMap<usize, usize>,
                   consts: &mut Vec<(usize, u64)>,
                   slots: &mut usize|
     -> Result<usize, String> {
        let s = raw.trim();
        if let Some(k) = s.strip_prefix("r[").and_then(|x| x.strip_suffix(']')) {
            let reg: usize = k
                .parse()
                .map_err(|_| format!("hls: rtl: bad register {s:?}"))?;
            return Ok(reg_slot(reg, registers, slots));
        }
        if let Some(&slot) = input_slots.get(s) {
            return Ok(slot);
        }
        if let Some(k) = s.strip_prefix("64'd") {
            let v: u64 = k
                .parse()
                .map_err(|_| format!("hls: rtl: bad constant {s:?}"))?;
            let slot = *slots;
            *slots += 1;
            consts.push((slot, v));
            return Ok(slot);
        }
        Err(format!("hls: rtl: unknown operand {s:?}"))
    };

    let compile = |expr_src: &str,
                   registers: &mut DetHashMap<usize, usize>,
                   consts: &mut Vec<(usize, u64)>,
                   args: &mut Vec<usize>,
                   slots: &mut usize|
     -> RtlExpr {
        let start = args.len();
        let mut push_all = |op: &'static str, parts: &[&str]| -> RtlExpr {
            let mut err = None;
            for p in parts {
                match operand(p, registers, consts, slots) {
                    Ok(slot) => args.push(slot),
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            RtlExpr {
                start,
                end: args.len(),
                op,
                err,
            }
        };
        if let Some((cond, rest)) = expr_src.split_once(" ? ")
            && let Some((a, b)) = rest.split_once(" : ")
        {
            return push_all("mux", &[cond, a, b]);
        }
        for (sym, op) in [
            (" <= ", "le"),
            (" >= ", "ge"),
            (" < ", "lt"),
            (" > ", "gt"),
        ] {
            if let Some((l, r)) = expr_src.split_once(sym)
                && let Some(l_inner) = l.strip_prefix("$signed(").and_then(|s| s.strip_suffix(')'))
                && let Some(r_inner) = r.strip_prefix("$signed(").and_then(|s| s.strip_suffix(')'))
            {
                return push_all(op, &[l_inner, r_inner]);
            }
        }
        for (sym, op) in [(" == ", "eq"), (" != ", "ne")] {
            if let Some((l, r)) = expr_src.split_once(sym) {
                return push_all(op, &[l, r]);
            }
        }
        for (sym, op) in [
            (" + ", "add"),
            (" - ", "sub"),
            (" * ", "mul"),
            (" & ", "and"),
            (" | ", "or"),
            (" ^ ", "xor"),
        ] {
            if expr_src.contains(sym) {
                let parts: Vec<&str> = expr_src.split(sym).collect();
                return push_all(op, &parts);
            }
        }
        push_all("", &[expr_src])
    };

    updates.sort_by_key(|u| u.0);
    let mut writes = Vec::with_capacity(updates.len());
    let mut ends = Vec::new();
    let mut max_writes = 0usize;
    let mut i = 0;
    while i < updates.len() && updates[i].0 < limit {
        let st = updates[i].0;
        let w_start = writes.len();
        while i < updates.len() && updates[i].0 == st {
            let dest = reg_slot(updates[i].1, &mut registers, &mut slots);
            let rhs = compile(
                &updates[i].2,
                &mut registers,
                &mut consts,
                &mut args,
                &mut slots,
            );
            writes.push(RtlWrite { dest, rhs });
            i += 1;
        }
        ends.push(writes.len());
        max_writes = max_writes.max(writes.len() - w_start);
    }

    let mut outputs = BTreeMap::new();
    for (name, expr_src) in outputs_raw {
        let expr = compile(
            &expr_src,
            &mut registers,
            &mut consts,
            &mut args,
            &mut slots,
        );
        outputs.insert(name, expr);
    }

    Ok(RtlModule {
        inputs,
        consts,
        args,
        writes,
        ends,
        outputs,
        slots,
        max_writes,
    })
}

// --- FSM extraction & synthesis ---

struct HlsFsm {
    decl: String,
    span: Span,
    states: Vec<String>,
    inputs: Vec<Vec<String>>,
    next: Vec<usize>,
}

fn finite_values(v: &DomainView, t: Option<&Term>) -> Option<(Vec<Term>, Vec<String>)> {
    let t = t?;
    if t.kind != TermKind::Con || !t.args.is_empty() {
        return None;
    }
    if t.name == "Bool" {
        let mk = |b: &str| Term {
            kind: TermKind::Lit,
            name: "bool".to_string(),
            text: b.to_string(),
            ty: Some(Box::new(t.clone())),
            ..Term::default()
        };
        return Some((
            vec![mk("false"), mk("true")],
            vec!["false".to_string(), "true".to_string()],
        ));
    }
    let d = v.decl(&t.name)?;
    if d.kind != "data" || d.ctors.is_empty() {
        return None;
    }
    let mut terms = Vec::with_capacity(d.ctors.len());
    let mut names = Vec::with_capacity(d.ctors.len());
    for c in &d.ctors {
        if c.ty.as_deref().is_some_and(|ct| ct.kind == TermKind::Pi) {
            return None;
        }
        terms.push(Term {
            kind: TermKind::Var,
            name: c.name.clone(),
            ty: Some(Box::new(t.clone())),
            ..Term::default()
        });
        names.push(c.name.clone());
    }
    Some((terms, names))
}

fn hls_extract_fsms(v: &DomainView) -> Result<Vec<HlsFsm>, CoreDiagnostic> {
    let mut out = Vec::new();
    for d in v.attributed("fsm") {
        let bad = |msg: String| diagnostic(HLS_DIAG_CODE, d.span, format!("{}: {msg}", d.name));
        if d.params.is_empty() || d.body.is_none() {
            return Err(bad("an FSM is a function of its state".to_string()));
        }
        let Some((state_terms, states)) = finite_values(v, d.params[0].ty.as_deref()) else {
            return Err(bad(
                "an FSM maps a state of an enumeration to the next state of the same type"
                    .to_string(),
            ));
        };
        let state_ty_str = d.params[0]
            .ty
            .as_deref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let res_ty_str = d
            .result
            .as_deref()
            .map(ToString::to_string)
            .unwrap_or_default();
        if res_ty_str != state_ty_str {
            return Err(bad(
                "an FSM maps a state of an enumeration to the next state of the same type"
                    .to_string(),
            ));
        }

        let mut domain = vec![state_terms];
        let mut inputs = Vec::new();
        for p in &d.params[1..] {
            let Some((terms, names)) = finite_values(v, p.ty.as_deref()) else {
                let ty_str = p
                    .ty
                    .as_deref()
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                return Err(diagnostic(
                    HLS_DIAG_CODE,
                    p.span,
                    format!(
                        "{}: input {} has type {ty_str}; FSM inputs are enumerations or Bool",
                        d.name, p.name
                    ),
                ));
            };
            domain.push(terms);
            inputs.push(names);
        }

        let state_index: DetHashMap<String, usize> = states
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        let mut next = Vec::new();
        let mut cur_args = vec![Term::default(); domain.len()];
        let mut ev = v.evaluator();
        let empty = det_map();

        struct FsmWalkCtx<'a, 'b, 'c> {
            d: &'a Decl,
            domain: &'c [Vec<Term>],
            ev: &'b mut crate::view::Evaluator<'a>,
            empty: &'c DetHashMap<String, Value>,
            state_index: &'c DetHashMap<String, usize>,
            next: &'b mut Vec<usize>,
        }

        fn walk_fsm(
            k: usize,
            cur_args: &mut [Term],
            ctx: &mut FsmWalkCtx<'_, '_, '_>,
        ) -> Result<(), CoreDiagnostic> {
            if k == ctx.domain.len() {
                let mut args = Vec::with_capacity(1 + cur_args.len());
                args.push(Term {
                    kind: TermKind::Var,
                    name: ctx.d.name.clone(),
                    ..Term::default()
                });
                args.extend(cur_args.iter().cloned());
                let call = Term {
                    kind: TermKind::App,
                    args,
                    ..Term::default()
                };
                let Some(r) = ctx.ev.eval(&call, ctx.empty) else {
                    return Err(diagnostic(
                        HLS_DIAG_CODE,
                        ctx.d.span,
                        format!("{}: cannot evaluate {call}", ctx.d.name),
                    ));
                };
                if r.kind != ValueKind::Ctor {
                    return Err(diagnostic(
                        HLS_DIAG_CODE,
                        ctx.d.span,
                        format!("{}: cannot evaluate {call}", ctx.d.name),
                    ));
                }
                let &idx = ctx.state_index.get(r.name.as_str()).ok_or_else(|| {
                    diagnostic(
                        HLS_DIAG_CODE,
                        ctx.d.span,
                        format!("{}: unexpected state {}", ctx.d.name, r.name),
                    )
                })?;
                ctx.next.push(idx);
                return Ok(());
            }
            for t in &ctx.domain[k] {
                cur_args[k] = t.clone();
                walk_fsm(k + 1, cur_args, ctx)?;
            }
            Ok(())
        }

        let mut walk_ctx = FsmWalkCtx {
            d,
            domain: &domain,
            ev: &mut ev,
            empty: &empty,
            state_index: &state_index,
            next: &mut next,
        };
        walk_fsm(0, &mut cur_args, &mut walk_ctx)?;
        out.push(HlsFsm {
            decl: d.name.clone(),
            span: d.span,
            states,
            inputs,
            next,
        });
    }
    Ok(out)
}

impl HlsFsm {
    fn code(&self) -> Decl {
        let span = self.span;
        let int_t = || Term {
            kind: TermKind::Con,
            name: "Int".to_string(),
            span,
            ..Term::default()
        };
        let bool_t = Term {
            kind: TermKind::Con,
            name: "Bool".to_string(),
            span,
            ..Term::default()
        };
        let mut names = vec!["s".to_string()];
        let mut sizes = vec![self.states.len()];
        for (i, inp) in self.inputs.iter().enumerate() {
            names.push(format!("x{}", i + 1));
            sizes.push(inp.len());
        }

        #[allow(clippy::too_many_arguments)]
        fn build_table(
            k: usize,
            lo: usize,
            width: usize,
            names: &[String],
            sizes: &[usize],
            next: &[usize],
            span: Span,
            bool_t: &Term,
        ) -> Term {
            let int_t = Term {
                kind: TermKind::Con,
                name: "Int".to_string(),
                span,
                ..Term::default()
            };
            let lit = |n: usize| Term {
                kind: TermKind::Lit,
                name: "int".to_string(),
                text: n.to_string(),
                value: n as u64,
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            if k == names.len() {
                return lit(next[lo]);
            }
            let step = width / sizes[k];
            let mut body = build_table(
                k + 1,
                lo + (sizes[k] - 1) * step,
                step,
                names,
                sizes,
                next,
                span,
                bool_t,
            );
            for x in (0..sizes[k] - 1).rev() {
                let cond = Term {
                    kind: TermKind::Prim,
                    name: "=".to_string(),
                    args: vec![
                        Term {
                            kind: TermKind::Var,
                            name: names[k].clone(),
                            ty: Some(Box::new(int_t.clone())),
                            span,
                            ..Term::default()
                        },
                        lit(x),
                    ],
                    ty: Some(Box::new(bool_t.clone())),
                    span,
                    ..Term::default()
                };
                let then_arm = build_table(k + 1, lo + x * step, step, names, sizes, next, span, bool_t);
                body = Term {
                    kind: TermKind::If,
                    args: vec![cond, then_arm, body],
                    ty: Some(Box::new(int_t.clone())),
                    span,
                    ..Term::default()
                };
            }
            body
        }

        let params: Vec<Binding> = names
            .iter()
            .map(|n| Binding {
                name: n.clone(),
                mult: Mult::Unrestricted,
                ty: Some(Box::new(int_t())),
                span,
                ..Binding::default()
            })
            .collect();
        let body = build_table(0, 0, self.next.len(), &names, &sizes, &self.next, span, &bool_t);
        Decl {
            kind: "fn".to_string(),
            name: format!("{}_encoded", self.decl),
            modifiers: vec!["total".to_string()],
            params,
            result: Some(Box::new(int_t())),
            body: Some(Box::new(body)),
            span,
            ..Decl::default()
        }
    }
}

// --- HLS Pass Implementations ---

fn hls_each(
    v: &DomainView,
    attr: &str,
    f: impl Fn(&HlsDesign) -> Result<CborValue, DomainError>,
) -> Result<Option<DomainOutcome>, DomainError> {
    let ds = hls_designs(v, attr)?;
    if ds.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ds.len());
    for d in &ds {
        let res = f(d)?;
        record.push(cbor_map([
            ("decl", CborValue::Text(d.decl.clone())),
            ("result", res),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn hls_time_affine_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        let (critical, slack) = d.timing()?;
        Ok(cbor_map([
            ("operations", cbor_usize(d.nodes.len())),
            (
                "inputs",
                CborValue::Array(d.inputs.iter().map(|s| CborValue::Text(s.clone())).collect()),
            ),
            ("critical_path", cbor_usize(critical)),
            ("slack", cbor_usize(slack)),
        ]))
    })
}

fn hls_schedule_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        let (s, _) = d.scheduled_within()?;
        Ok(cbor_map([
            (
                "start",
                CborValue::Array(s.start.iter().copied().map(cbor_usize).collect()),
            ),
            ("latency", cbor_usize(s.latency)),
        ]))
    })
}

fn hls_sat_validate_one(d: &HlsDesign) -> Result<serde_json::Value, DomainError> {
    let (cert, latency, ok) = d.sat_validated().map_err(DomainError::Message)?;
    if !ok {
        return Err(diagnostic(
            HLS_DIAG_CODE,
            d.span,
            format!(
                "{}: no schedule meets the latency budget of {} cycles: its SAT encoding is unsatisfiable",
                d.decl, d.latency
            ),
        )
        .into());
    }
    Ok(serde_json::json!({
        "variables": cert.variables,
        "clauses": cert.clauses,
        "optimal": cert.optimal,
        "latency": latency,
    }))
}

fn hls_sat_validate(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| Ok(json_to_cbor(&hls_sat_validate_one(d)?)))
}

fn hls_resource_share_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        let (_, b) = d.scheduled_within()?;
        let n = d.instances(&b);
        if d.area > 0 && n > d.area {
            return Err(diagnostic(
                HLS_DIAG_CODE,
                d.span,
                format!(
                    "{}: the shared datapath needs {n} functional units; the area budget is {}",
                    d.decl, d.area
                ),
            )
            .into());
        }
        Ok(cbor_map([
            (
                "instance",
                CborValue::Array(b.instance.iter().copied().map(cbor_usize).collect()),
            ),
            (
                "registers",
                CborValue::Array(b.registers.iter().copied().map(cbor_usize).collect()),
            ),
            ("units", cbor_usize(n)),
        ]))
    })
}

fn hls_rewire_effect_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        d.check_security()?;
        Ok(cbor_map([
            ("secret_inputs", cbor_usize(d.high.len())),
            ("secret_result", CborValue::Bool(d.high_result)),
        ]))
    })
}

fn hls_device_calc_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        let (s, b) = d.scheduled_within()?;
        let m = d.lower_mealy(&s, &b);
        d.check_mealy(&m).map_err(DomainError::Message)?;
        Ok(cbor_map([
            ("states", cbor_usize(m.states.len())),
            ("registers", cbor_usize(m.registers)),
        ]))
    })
}

fn hls_rtl_emit(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hls", |d| {
        let src = d.verified_verilog()?;
        Ok(cbor_map([("verilog", CborValue::Text(src))]))
    })
}

fn hls_hw_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    hls_each(v, "hw", |d| {
        let src = d.verified_verilog()?;
        let (s, b) = d.scheduled_within()?;
        Ok(cbor_map([
            ("verilog", CborValue::Text(src)),
            (
                "area",
                cbor_map([
                    ("units", cbor_usize(d.instances(&b))),
                    ("registers", cbor_usize(b.reg_count)),
                ]),
            ),
            ("timing_cycles", cbor_usize(s.latency)),
        ]))
    })
}

fn hls_fsm_extract(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let fsms = hls_extract_fsms(v)?;
    if fsms.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut record = Vec::with_capacity(fsms.len());
    for f in &fsms {
        let code = f.code();
        if out.decls.iter().any(|d| d.name == code.name) {
            return Err(diagnostic(
                HLS_DIAG_CODE,
                f.span,
                format!(
                    "{}: its encoded controller would redefine {}",
                    f.decl, code.name
                ),
            )
            .into());
        }
        let fn_name = code.name.clone();
        out.decls.push(code);
        record.push(cbor_map([
            ("decl", CborValue::Text(f.decl.clone())),
            (
                "result",
                cbor_map([
                    ("function", CborValue::Text(fn_name)),
                    (
                        "states",
                        CborValue::Array(f.states.iter().map(|s| CborValue::Text(s.clone())).collect()),
                    ),
                    (
                        "inputs",
                        CborValue::Array(
                            f.inputs
                                .iter()
                                .map(|xs| {
                                    CborValue::Array(
                                        xs.iter().map(|s| CborValue::Text(s.clone())).collect(),
                                    )
                                })
                                .collect(),
                        ),
                    ),
                    (
                        "next",
                        CborValue::Array(f.next.iter().copied().map(cbor_usize).collect()),
                    ),
                ]),
            ),
        ]));
    }
    Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
}

fn hls_correctness_cert(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ds = hls_designs(v, "hls")?;
    if ds.is_empty() {
        return Ok(None);
    }
    let mut fields = BTreeMap::new();
    let mut record = Vec::with_capacity(ds.len());
    for d in &ds {
        let sat = hls_sat_validate_one(d)?;
        let src = d.verified_verilog()?;
        let (_, b) = d.scheduled_within()?;
        let val = serde_json::json!({
            "sat": sat,
            "units": d.instances(&b),
            "registers": b.reg_count,
            "flow": {
                "secret_inputs": d.high.len(),
                "secret_result": d.high_result,
            },
            "rtl": Hash::bytes(src.as_bytes()).to_string(),
        });
        record.push(cbor_map([
            ("decl", CborValue::Text(d.decl.clone())),
            ("result", json_to_cbor(&val)),
        ]));
        fields.insert(d.decl.clone(), val);
    }
    Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
}

fn hls_single_hardware(emit: &str, v: &DomainView) -> Result<HlsDesign, DomainError> {
    let mut all = hls_designs(v, "hls")?;
    all.extend(hls_designs(v, "hw")?);
    require_single(emit, "@[hls] or @[hw] function", all.len())?;
    Ok(all.into_iter().next().unwrap())
}

fn emit_verilog(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let d = hls_single_hardware("verilog", v)?;
    Ok(d.verified_verilog()?.into_bytes())
}

fn emit_mealy(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let d = hls_single_hardware("mealy", v)?;
    let (s, b) = d.scheduled_within()?;
    let m = d.lower_mealy(&s, &b);
    d.check_mealy(&m).map_err(DomainError::Message)?;
    serde_json::to_vec_pretty(&m).map_err(|e| DomainError::Message(e.to_string()))
}

// ===========================================================================
// 4. P4 & Mechanism Design (§28.4)
// ===========================================================================

const P4_DIAG_CODE: &str = "domain-p4";
const MECH_DIAG_CODE: &str = "domain-mech";

static P4_TABLE: DomainTable = DomainTable {
    location: "crates/hi-domains/src/domains/hardware.rs::p4",
    subject: "",
    effects: Some(&["P4", "Market"]),
    passes: &[
        DomainPassSpec {
            name: "p4-parse-verify",
            class: DomainClass::Check,
            run: p4_parse_verify,
        },
        DomainPassSpec {
            name: "match-action-verify",
            class: DomainClass::Check,
            run: p4_match_action_verify,
        },
        DomainPassSpec {
            name: "stateful-packet-verify",
            class: DomainClass::Check,
            run: p4_stateful_packet_verify,
        },
        DomainPassSpec {
            name: "whole-switch-verify",
            class: DomainClass::Check,
            run: p4_whole_switch_verify,
        },
        DomainPassSpec {
            name: "ic-refinement-check",
            class: DomainClass::Check,
            run: mech_ic_refinement_check,
        },
        DomainPassSpec {
            name: "monotonicity-infer",
            class: DomainClass::Check,
            run: mech_monotonicity_infer,
        },
        DomainPassSpec {
            name: "payment-synth",
            class: DomainClass::Transform,
            run: mech_payment_synth,
        },
        DomainPassSpec {
            name: "tie-break-verify",
            class: DomainClass::Check,
            run: mech_tie_break_verify,
        },
    ],
    emitters: &[DomainEmitterSpec {
        name: "p4",
        emit: emit_p4,
    }],
};

#[derive(Debug, Clone)]
struct P4State {
    field: String,
    next: BTreeMap<String, String>,
    default: String,
}

#[derive(Debug, Clone)]
struct P4Table {
    name: String,
    field: String,
    entries: BTreeMap<String, String>,
    default: String,
    span: Span,
}

#[derive(Debug, Clone)]
struct P4Policy {
    field: String,
    value: String,
    decision: String,
    span: Span,
}

#[derive(Debug, Clone)]
struct P4Program {
    decl: String,
    span: Span,
    parsers: BTreeMap<String, BTreeMap<String, P4State>>,
    parser_spans: BTreeMap<String, Span>,
    tables: Vec<P4Table>,
    actions: BTreeMap<String, Vec<String>>,
    action_order: Vec<String>,
    registers: BTreeMap<String, i64>,
    policies: Vec<P4Policy>,
    recirc: usize,
}

type Packet = BTreeMap<String, String>;

fn p4_next(r: ValueReader<'_>, x: &Value, at: Span) -> Result<String, CoreDiagnostic> {
    match x.ctor_base() {
        "Accept" => Ok("accept".to_string()),
        "Reject" => Ok("reject".to_string()),
        "Goto" if !x.fields.is_empty() => r.str_val(&x.fields[0], at, "the next state"),
        _ => Err(diagnostic(
            P4_DIAG_CODE,
            x.span_or(at),
            format!("a parser successor is Goto, Accept or Reject, not {x}"),
        )),
    }
}

fn p4_extract(v: &DomainView) -> Result<Vec<P4Program>, CoreDiagnostic> {
    let r = ValueReader::new(v, P4_DIAG_CODE);
    let mut out = Vec::new();
    for t in &v.traces {
        for ev in &t.events {
            if ev.op != "install" || ev.values.len() != 1 {
                continue;
            }
            out.push(p4_read(r, &t.decl, &ev.values[0], ev.span)?);
        }
    }
    Ok(out)
}

fn p4_read(
    r: ValueReader<'_>,
    decl: &str,
    x: &Value,
    at: Span,
) -> Result<P4Program, CoreDiagnostic> {
    let read_list = |val: &Value, field: &str| -> Result<Vec<Value>, CoreDiagnostic> {
        let f = r.field(val, field, at)?;
        Ok(r.list(&f, at, field)?.into_iter().cloned().collect())
    };
    let mut parsers = BTreeMap::new();
    let mut parser_spans = BTreeMap::new();
    for pv in read_list(x, "parsers")? {
        let name = r.str_field(&pv, "name", at)?;
        if parsers.contains_key(&name) {
            return Err(diagnostic(
                P4_DIAG_CODE,
                pv.span_or(at),
                format!("{decl}: parser {name} is declared twice"),
            ));
        }
        let mut states = BTreeMap::new();
        for sv in read_list(&pv, "states")? {
            let sname = r.str_field(&sv, "name", at)?;
            let field = r.str_field(&sv, "extract", at)?;
            let mut next = BTreeMap::new();
            for tr in read_list(&sv, "select")? {
                let val = r.int_field(&tr, "value", at)?;
                let nv = r.field(&tr, "next", at)?;
                next.insert(val.to_string(), p4_next(r, &nv, at)?);
            }
            let ov = r.field(&sv, "otherwise", at)?;
            let default = p4_next(r, &ov, at)?;
            states.insert(
                sname,
                P4State {
                    field,
                    next,
                    default,
                },
            );
        }
        parsers.insert(name.clone(), states);
        parser_spans.insert(name, pv.span_or(at));
    }

    let mut tables = Vec::new();
    for tv in read_list(x, "tables")? {
        let name = r.str_field(&tv, "name", at)?;
        let field = r.str_field(&tv, "field", at)?;
        let default = r.str_field(&tv, "otherwise", at)?;
        let mut entries = BTreeMap::new();
        for e in read_list(&tv, "entries")? {
            let key = r.int_field(&e, "key", at)?;
            let action = r.str_field(&e, "action", at)?;
            entries.insert(key.to_string(), action);
        }
        tables.push(P4Table {
            name,
            field,
            entries,
            default,
            span: tv.span_or(at),
        });
    }

    let mut actions = BTreeMap::new();
    let mut action_order = Vec::new();
    for av in read_list(x, "actions")? {
        let name = r.str_field(&av, "name", at)?;
        let mut prims = Vec::new();
        for p in read_list(&av, "body")? {
            match p.ctor_base() {
                "SetField" if p.fields.len() == 2 => {
                    let f = r.str_val(&p.fields[0], at, "the set field")?;
                    let val = r.int(&p.fields[1], at, "the set value")?;
                    prims.push(format!("set {f} {val}"));
                }
                "Forward" if p.fields.len() == 1 => {
                    let port = r.int(&p.fields[0], at, "the port")?;
                    prims.push(format!("fwd {port}"));
                }
                "Drop" => prims.push("drop".to_string()),
                "Count" if p.fields.len() == 1 => {
                    let reg = r.str_val(&p.fields[0], at, "the counted register")?;
                    prims.push(format!("count {reg}"));
                }
                "Recirculate" => prims.push("recirc".to_string()),
                "NoOp" => prims.push("nop".to_string()),
                _ => {
                    return Err(diagnostic(
                        P4_DIAG_CODE,
                        p.span_or(at),
                        format!("{decl}: unknown primitive {p}"),
                    ));
                }
            }
        }
        actions.insert(name.clone(), prims);
        action_order.push(name);
    }

    let mut registers = BTreeMap::new();
    for rv in read_list(x, "registers")? {
        let name = r.str_field(&rv, "name", at)?;
        let lim = r.int_field(&rv, "limit", at)?;
        registers.insert(name, lim);
    }

    let mut policies = Vec::new();
    for pv in read_list(x, "policies")? {
        let field = r.str_field(&pv, "field", at)?;
        let val = r.int_field(&pv, "value", at)?;
        let dv = r.field(&pv, "decision", at)?;
        let decision = match dv.ctor_base() {
            "Dropped" => "drop".to_string(),
            "ForwardedTo" if dv.fields.len() == 1 => {
                let port = r.int(&dv.fields[0], at, "the port")?;
                format!("fwd {port}")
            }
            _ => String::new(),
        };
        policies.push(P4Policy {
            field,
            value: val.to_string(),
            decision,
            span: pv.span_or(at),
        });
    }

    let rc = r.int_field(x, "recirculations", at)?;
    Ok(P4Program {
        decl: decl.to_string(),
        span: x.span_or(at),
        parsers,
        parser_spans,
        tables,
        actions,
        action_order,
        registers,
        policies,
        recirc: rc.max(0) as usize,
    })
}

impl P4Program {
    fn parse(&self, parser: &str, pkt: &Packet) -> Result<(bool, Vec<String>), CoreDiagnostic> {
        let states = &self.parsers[parser];
        let pspan = self.parser_spans[parser];
        let mut cur = "start";
        let mut fields = Vec::new();
        for steps in 0.. {
            if cur == "accept" {
                return Ok((true, fields));
            }
            if cur == "reject" {
                return Ok((false, fields));
            }
            let Some(st) = states.get(cur) else {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    pspan,
                    format!("{}: parser {parser} has no state {cur}", self.decl),
                ));
            };
            if steps > states.len() {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    pspan,
                    format!("{}: parser {parser} does not terminate", self.decl),
                ));
            }
            fields.push(st.field.clone());
            let v = pkt.get(&st.field).map(String::as_str).unwrap_or("");
            cur = st.next.get(v).map(String::as_str).unwrap_or(&st.default);
        }
        unreachable!()
    }

    fn check_parser_termination(&self, parser: &str) -> Result<(), CoreDiagnostic> {
        let states = &self.parsers[parser];
        let pspan = self.parser_spans[parser];
        let mut color: BTreeMap<&str, u8> = BTreeMap::new();
        fn dfs<'a>(
            decl: &str,
            parser: &str,
            pspan: Span,
            states: &'a BTreeMap<String, P4State>,
            color: &mut BTreeMap<&'a str, u8>,
            s: &'a str,
        ) -> Result<(), CoreDiagnostic> {
            if s == "accept" || s == "reject" {
                return Ok(());
            }
            let Some(st) = states.get(s) else {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    pspan,
                    format!("{decl}: parser {parser} goes to missing state {s}"),
                ));
            };
            color.insert(s, 1);
            let mut nexts: Vec<&str> = st.next.values().map(String::as_str).collect();
            nexts.sort_unstable();
            nexts.push(st.default.as_str());
            for n in nexts {
                match color.get(n).copied().unwrap_or(0) {
                    1 => {
                        return Err(diagnostic(
                            P4_DIAG_CODE,
                            pspan,
                            format!("{decl}: parser {parser} loops through {s}→{n}"),
                        ));
                    }
                    0 => dfs(decl, parser, pspan, states, color, n)?,
                    _ => {}
                }
            }
            color.insert(s, 2);
            Ok(())
        }
        dfs(&self.decl, parser, pspan, states, &mut color, "start")
    }

    fn domain(&self) -> BTreeMap<String, Vec<String>> {
        let mut set: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut add = |f: &str, v: &str| {
            let entry = set.entry(f.to_string()).or_insert_with(|| {
                let mut s = BTreeSet::new();
                s.insert("*".to_string());
                s
            });
            entry.insert(v.to_string());
        };
        for ps in self.parsers.values() {
            for st in ps.values() {
                add(&st.field, "*");
                for v in st.next.keys() {
                    add(&st.field, v);
                }
            }
        }
        for tb in &self.tables {
            add(&tb.field, "*");
            for v in tb.entries.keys() {
                add(&tb.field, v);
            }
        }
        for a in self.actions.values() {
            for p in a {
                let f: Vec<&str> = p.split_whitespace().collect();
                if f.len() == 3 && f[0] == "set" {
                    add(f[1], f[2]);
                }
            }
        }
        for p in &self.policies {
            add(&p.field, &p.value);
        }
        set.into_iter()
            .map(|(k, vs)| (k, vs.into_iter().collect()))
            .collect()
    }

    fn packets(&self) -> Result<Vec<Packet>, CoreDiagnostic> {
        let dom = self.domain();
        let fields: Vec<String> = dom.keys().cloned().collect();
        let mut total = 1usize;
        for f in &fields {
            total = total.saturating_mul(dom[f].len());
            if total > 100_000 {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    self.span,
                    format!("{}: the packet space exceeds 100000 packets", self.decl),
                ));
            }
        }
        let mut out = Vec::with_capacity(total);
        fn rec(
            i: usize,
            fields: &[String],
            dom: &BTreeMap<String, Vec<String>>,
            cur: &mut Packet,
            out: &mut Vec<Packet>,
        ) {
            if i == fields.len() {
                out.push(cur.clone());
                return;
            }
            for v in &dom[&fields[i]] {
                cur.insert(fields[i].clone(), v.clone());
                rec(i + 1, fields, dom, cur, out);
            }
        }
        rec(0, &fields, &dom, &mut Packet::new(), &mut out);
        Ok(out)
    }

    fn parsers_equivalent(&self, a: &str, b: &str) -> Result<usize, CoreDiagnostic> {
        let pkts = self.packets()?;
        for p in &pkts {
            let (oka, fa) = self.parse(a, p)?;
            let (okb, fb) = self.parse(b, p)?;
            if oka != okb || (oka && fa != fb) {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    self.parser_spans[b],
                    format!(
                        "{}: parsers {a} and {b} differ on {}",
                        self.decl,
                        fmt_go_map(p)
                    ),
                ));
            }
        }
        Ok(pkts.len())
    }

    fn pipeline(
        &self,
        pkt: &Packet,
        regs: &mut BTreeMap<String, i64>,
    ) -> Result<(String, usize), CoreDiagnostic> {
        let mut p = pkt.clone();
        let mut decision = String::new();
        for pass in 1.. {
            let mut recirc = false;
            for tb in &self.tables {
                let field_val = p.get(&tb.field).map(String::as_str).unwrap_or("");
                let action = tb
                    .entries
                    .get(field_val)
                    .map(String::as_str)
                    .unwrap_or(&tb.default);
                let Some(prims) = self.actions.get(action) else {
                    return Err(diagnostic(
                        P4_DIAG_CODE,
                        tb.span,
                        format!(
                            "{}: table {} uses unknown action {action}",
                            self.decl, tb.name
                        ),
                    ));
                };
                for prim in prims {
                    let f: Vec<&str> = prim.split_whitespace().collect();
                    match f.as_slice() {
                        ["set", field, val] => {
                            p.insert((*field).to_string(), (*val).to_string());
                        }
                        ["fwd", port] => {
                            if decision != "drop" {
                                decision = format!("fwd {port}");
                            }
                        }
                        ["drop"] => {
                            decision = "drop".to_string();
                        }
                        ["count", reg] => {
                            let Some(&lim) = self.registers.get(*reg) else {
                                return Err(diagnostic(
                                    P4_DIAG_CODE,
                                    tb.span,
                                    format!(
                                        "{}: action {action} of table {} counts in unknown register {reg}",
                                        self.decl, tb.name
                                    ),
                                ));
                            };
                            let val = regs.entry((*reg).to_string()).or_insert(0);
                            if *val >= lim {
                                decision = "drop".to_string();
                            } else {
                                *val += 1;
                            }
                        }
                        ["recirc"] => recirc = true,
                        ["nop"] => {}
                        _ => {
                            return Err(diagnostic(
                                P4_DIAG_CODE,
                                tb.span,
                                format!("{}: unknown primitive {prim:?}", self.decl),
                            ));
                        }
                    }
                }
            }
            if !recirc || decision == "drop" {
                if decision.is_empty() {
                    decision = "drop".to_string();
                }
                return Ok((decision, pass));
            }
            if pass > self.recirc {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    self.span,
                    format!(
                        "{}: packet {} recirculates more than {} times",
                        self.decl,
                        fmt_go_map(pkt),
                        self.recirc
                    ),
                ));
            }
        }
        unreachable!()
    }

    fn check_policies_on(&self, pkt: &Packet, decision: &str) -> Result<(), CoreDiagnostic> {
        for pol in &self.policies {
            if pkt.get(&pol.field).map(String::as_str) == Some(pol.value.as_str())
                && decision != pol.decision
            {
                return Err(diagnostic(
                    P4_DIAG_CODE,
                    pol.span,
                    format!(
                        "{}: the packet {} ends {:?}, the policy requires {:?}",
                        self.decl,
                        fmt_go_map(pkt),
                        decision,
                        pol.decision
                    ),
                ));
            }
        }
        Ok(())
    }

    fn check_policies(&self) -> Result<usize, CoreDiagnostic> {
        let pkts = self.packets()?;
        for p in &pkts {
            let mut regs = BTreeMap::new();
            let (dec, _) = self.pipeline(p, &mut regs)?;
            self.check_policies_on(p, &dec)?;
        }
        Ok(pkts.len())
    }

    fn reachable(&self) -> Result<Vec<BTreeMap<String, i64>>, CoreDiagnostic> {
        let pkts = self.packets()?;
        let names: Vec<String> = self.registers.keys().cloned().collect();
        let state_key = |m: &BTreeMap<String, i64>| -> Vec<i64> {
            names.iter().map(|r| *m.get(r).unwrap_or(&0)).collect()
        };
        let start = BTreeMap::new();
        let mut seen: DetHashSet<Vec<i64>> = det_set();
        seen.insert(state_key(&start));
        let mut all = vec![start];
        let mut i = 0;
        while i < all.len() {
            let cur = all[i].clone();
            for p in &pkts {
                let mut next = cur.clone();
                let _ = self.pipeline(p, &mut next)?;
                for r in &names {
                    let v = *next.get(r).unwrap_or(&0);
                    let lim = self.registers[r];
                    if v < 0 || v > lim {
                        return Err(diagnostic(
                            P4_DIAG_CODE,
                            self.span,
                            format!(
                                "{}: register {r} reaches {v} outside [0, {lim}]",
                                self.decl
                            ),
                        ));
                    }
                }
                let k = state_key(&next);
                if seen.insert(k) {
                    all.push(next);
                }
            }
            i += 1;
        }
        Ok(all)
    }

    fn check_stateful(&self) -> Result<usize, CoreDiagnostic> {
        let states = self.reachable()?;
        let pkts = self.packets()?;
        for regs in &states {
            for p in &pkts {
                let mut m = regs.clone();
                let (dec, _) = self.pipeline(p, &mut m)?;
                self.check_policies_on(p, &dec)?;
            }
        }
        Ok(states.len())
    }

    fn check_switch(&self) -> Result<usize, CoreDiagnostic> {
        let parsers: Vec<String> = self.parsers.keys().cloned().collect();
        for p in &parsers {
            self.check_parser_termination(p)?;
        }
        let states = self.reachable()?;
        let pkts = self.packets()?;
        let mut checked = 0usize;
        for regs in &states {
            for p in &pkts {
                let accepted = if let Some(first) = parsers.first() {
                    self.parse(first, p)?.0
                } else {
                    true
                };
                let dec = if accepted {
                    let mut m = regs.clone();
                    self.pipeline(p, &mut m)?.0
                } else {
                    "drop".to_string()
                };
                self.check_policies_on(p, &dec)?;
                checked += 1;
            }
        }
        Ok(checked)
    }

    fn emit_p4_source(&self) -> Result<String, String> {
        if self.parsers.is_empty() {
            return Err(format!("p4: {}: the pipeline has no parser", self.decl));
        }
        let parsers: Vec<String> = self.parsers.keys().cloned().collect();
        for p in &parsers {
            self.check_parser_termination(p).map_err(|e| e.to_string())?;
        }
        let mut names: Vec<&str> = Vec::new();
        for p in &parsers {
            names.push(p);
            for (st, s) in &self.parsers[p] {
                names.push(st);
                names.push(&s.field);
            }
        }
        for tb in &self.tables {
            names.push(&tb.name);
            names.push(&tb.field);
        }
        for a in &self.action_order {
            names.push(a);
        }
        for r in self.registers.keys() {
            names.push(r);
        }
        for n in names {
            if !is_ident(n) {
                return Err(format!("p4: {}: {n:?} cannot name a P4 object", self.decl));
            }
        }

        let main = &self.parsers[&parsers[0]];
        let mut headers: Vec<String> = Vec::new();
        let mut seen: DetHashSet<String> = det_set();
        fn walk_hdr(
            st: &str,
            main: &BTreeMap<String, P4State>,
            seen: &mut DetHashSet<String>,
            headers: &mut Vec<String>,
        ) {
            let Some(s) = main.get(st) else {
                return;
            };
            if !seen.insert(st.to_string()) {
                return;
            }
            if !headers.contains(&s.field) {
                headers.push(s.field.clone());
            }
            for target in s.next.values() {
                walk_hdr(target, main, seen, headers);
            }
            walk_hdr(&s.default, main, seen, headers);
        }
        walk_hdr("start", main, &mut seen, &mut headers);

        let mut meta: Vec<String> = Vec::new();
        let mut add_meta = |f: &str| {
            if !headers.iter().any(|h| h == f) && !meta.iter().any(|m| m == f) {
                meta.push(f.to_string());
            }
        };
        for tb in &self.tables {
            add_meta(&tb.field);
        }
        for a in &self.action_order {
            if let Some(prims) = self.actions.get(a) {
                for p in prims {
                    let f: Vec<&str> = p.split_whitespace().collect();
                    if f.len() == 3 && f[0] == "set" {
                        add_meta(f[1]);
                    }
                }
            }
        }
        let field_ref = |f: &str| -> String {
            if headers.iter().any(|h| h == f) {
                format!("hdr.h_{f}.v")
            } else {
                format!("meta.m_{f}")
            }
        };
        let p4_state_name = |s: &str| -> String {
            match s {
                "start" | "accept" | "reject" => s.to_string(),
                _ => format!("s_{s}"),
            }
        };

        let mut b = String::new();
        b.push_str(&format!(
            "// {}: generated by hic --emit p4 from the std::p4 pipeline.\n",
            self.decl
        ));
        b.push_str("#include <core.p4>\n#include <v1model.p4>\n\n");
        for h in &headers {
            b.push_str(&format!("header h_{h}_t {{\n    bit<32> v;\n}}\n\n"));
        }
        b.push_str("struct headers_t {\n");
        for h in &headers {
            b.push_str(&format!("    h_{h}_t h_{h};\n"));
        }
        b.push_str("}\n\nstruct metadata_t {\n");
        for m in &meta {
            b.push_str(&format!("    @field_list(0)\n    bit<32> m_{m};\n"));
        }
        b.push_str(
            "    @field_list(0)\n    bit<1> dropped;\n    bit<1> recirc;\n    @field_list(0)\n    bit<32> passes;\n}\n\n",
        );

        for p in &parsers {
            b.push_str(&format!(
                "parser P_{p}(packet_in packet, out headers_t hdr, inout metadata_t meta, inout standard_metadata_t standard_metadata) {{\n"
            ));
            for (st, s) in &self.parsers[p] {
                b.push_str(&format!("    state {} {{\n", p4_state_name(st)));
                let r = field_ref(&s.field);
                if r.starts_with("hdr.") {
                    b.push_str(&format!("        packet.extract(hdr.h_{});\n", s.field));
                }
                b.push_str(&format!("        transition select({r}) {{\n"));
                let mut keys: Vec<&String> = s.next.keys().collect();
                keys.sort_by_key(|k| k.parse::<i64>().unwrap_or(0));
                for k in keys {
                    b.push_str(&format!(
                        "            {k} : {};\n",
                        p4_state_name(&s.next[k])
                    ));
                }
                b.push_str(&format!(
                    "            default : {};\n        }}\n    }}\n",
                    p4_state_name(&s.default)
                ));
            }
            b.push_str("}\n\n");
        }

        b.push_str("control NoChecksum(inout headers_t hdr, inout metadata_t meta) {\n    apply { }\n}\n\n");
        b.push_str("control SwitchIngress(inout headers_t hdr, inout metadata_t meta, inout standard_metadata_t standard_metadata) {\n");
        for r in self.registers.keys() {
            b.push_str(&format!("    register<bit<32>>(1) r_{r};\n"));
        }
        for a in &self.action_order {
            b.push_str(&format!("    action a_{a}() {{\n"));
            if let Some(prims) = self.actions.get(a) {
                for (k, p) in prims.iter().enumerate() {
                    let f: Vec<&str> = p.split_whitespace().collect();
                    match f.as_slice() {
                        ["set", field, val] => {
                            b.push_str(&format!("        {} = {val};\n", field_ref(field)));
                        }
                        ["fwd", port] => {
                            b.push_str(&format!(
                                "        if (meta.dropped == 0) {{\n            standard_metadata.egress_spec = {port};\n        }}\n"
                            ));
                        }
                        ["drop"] => {
                            b.push_str("        meta.dropped = 1;\n        mark_to_drop(standard_metadata);\n");
                        }
                        ["count", reg] => {
                            let n = format!("n{k}_{reg}");
                            let lim = self.registers.get(*reg).copied().unwrap_or(0);
                            b.push_str(&format!(
                                "        bit<32> {n};\n        r_{reg}.read({n}, 0);\n        if ({n} >= {lim}) {{\n            meta.dropped = 1;\n            mark_to_drop(standard_metadata);\n        }} else {{\n            r_{reg}.write(0, {n} + 1);\n        }}\n"
                            ));
                        }
                        ["recirc"] => b.push_str("        meta.recirc = 1;\n"),
                        _ => {}
                    }
                }
            }
            b.push_str("    }\n");
        }
        for tb in &self.tables {
            b.push_str(&format!(
                "    table t_{} {{\n        key = {{\n            {} : exact;\n        }}\n        actions = {{\n",
                tb.name,
                field_ref(&tb.field)
            ));
            for a in &self.action_order {
                b.push_str(&format!("            a_{a};\n"));
            }
            b.push_str("        }\n        const entries = {\n");
            let mut keys: Vec<&String> = tb.entries.keys().collect();
            keys.sort_by_key(|k| k.parse::<i64>().unwrap_or(0));
            for k in keys {
                b.push_str(&format!("            {k} : a_{}();\n", tb.entries[k]));
            }
            b.push_str(&format!(
                "        }}\n        default_action = a_{}();\n    }}\n",
                tb.default
            ));
        }
        b.push_str("    apply {\n        meta.recirc = 0;\n");
        for tb in &self.tables {
            b.push_str(&format!("        t_{}.apply();\n", tb.name));
        }
        b.push_str("        if (meta.dropped == 0 && meta.recirc == 0 && standard_metadata.egress_spec == 0) {\n            mark_to_drop(standard_metadata);\n        }\n    }\n}\n\n");
        b.push_str("control SwitchEgress(inout headers_t hdr, inout metadata_t meta, inout standard_metadata_t standard_metadata) {\n");
        b.push_str(&format!(
            "    apply {{\n        if (meta.recirc == 1 && meta.dropped == 0 && meta.passes < {}) {{\n            meta.passes = meta.passes + 1;\n            recirculate_preserving_field_list(0);\n        }}\n    }}\n}}\n\n",
            self.recirc
        ));
        b.push_str("control SwitchDeparser(packet_out packet, in headers_t hdr) {\n    apply {\n");
        for h in &headers {
            b.push_str(&format!("        packet.emit(hdr.h_{h});\n"));
        }
        b.push_str("    }\n}\n\n");
        b.push_str(&format!(
            "V1Switch(P_{}(), NoChecksum(), SwitchIngress(), SwitchEgress(), NoChecksum(), SwitchDeparser()) main;\n",
            parsers[0]
        ));
        Ok(b)
    }
}

fn validate_p4_structural(src: &str) -> Result<(), String> {
    let mut brace = 0i32;
    let mut paren = 0i32;
    for (i, ch) in src.char_indices() {
        match ch {
            '{' => brace += 1,
            '(' => paren += 1,
            '}' => {
                brace -= 1;
                if brace < 0 {
                    return Err(format!("unbalanced }} at byte {i}"));
                }
            }
            ')' => {
                paren -= 1;
                if paren < 0 {
                    return Err(format!("unbalanced ) at byte {i}"));
                }
            }
            _ => {}
        }
    }
    if brace != 0 {
        return Err("unclosed {".to_string());
    }
    if paren != 0 {
        return Err("unclosed (".to_string());
    }

    let lines: Vec<&str> = src.lines().collect();
    let parser_starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.starts_with("parser ").then_some(i))
        .collect();
    for &start_line in &parser_starts {
        let mut depth = 0i32;
        let mut seen_open = false;
        let mut end_line = lines.len();
        for (li, l) in lines.iter().enumerate().skip(start_line) {
            for b in l.bytes() {
                if b == b'{' {
                    depth += 1;
                    seen_open = true;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if seen_open && depth == 0 {
                end_line = li + 1;
                break;
            }
        }
        let parser_name = lines[start_line]
            .strip_prefix("parser ")
            .and_then(|s| s.split('(').next())
            .unwrap_or("");
        let mut states: DetHashSet<&str> = det_set();
        states.insert("accept");
        states.insert("reject");
        for &l in &lines[start_line..end_line] {
            let t = l.trim();
            if let Some(rest) = t.strip_prefix("state ")
                && let Some(name) = rest.strip_suffix(" {")
            {
                states.insert(name.trim());
            }
        }
        if !states.contains("start") {
            return Err(format!("parser {parser_name} has no start state"));
        }
        for &l in &lines[start_line..end_line] {
            let t = l.trim();
            if let Some((lhs, rhs)) = t.split_once(" : ")
                && let Some(target) = rhs.strip_suffix(';')
                && (lhs == "default" || lhs.chars().all(|c| c.is_ascii_digit()))
                && !states.contains(target)
            {
                return Err(format!(
                    "parser {parser_name} goes to undeclared state {target}"
                ));
            }
        }
    }

    let mut actions: DetHashSet<&str> = det_set();
    let mut tables: DetHashSet<&str> = det_set();
    for &l in &lines {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("action ")
            && let Some(name) = rest.strip_suffix("() {")
        {
            actions.insert(name);
        }
        if let Some(rest) = t.strip_prefix("table ")
            && let Some(name) = rest.strip_suffix(" {")
        {
            tables.insert(name);
        }
    }
    for &l in &lines {
        let t = l.trim();
        if let Some((lhs, rhs)) = t.split_once(" : ")
            && lhs.chars().all(|c| c.is_ascii_digit())
            && !lhs.is_empty()
            && let Some(act) = rhs.strip_suffix("();")
            && !actions.contains(act)
        {
            return Err(format!("table uses undeclared action {act}"));
        }
        if let Some(act) = t
            .strip_prefix("default_action = ")
            .and_then(|s| s.strip_suffix("();"))
            && !actions.contains(act)
        {
            return Err(format!("table uses undeclared action {act}"));
        }
        if let Some(tb) = t.strip_suffix(".apply();")
            && !tables.contains(tb)
        {
            return Err(format!("apply of undeclared table {tb}"));
        }
    }
    if src.matches(") main;").count() != 1 {
        return Err("the program does not declare exactly one main package".to_string());
    }
    Ok(())
}

fn validate_p4(src: &str) -> Result<ExternalResult, String> {
    validate_p4_structural(src)?;
    let (ext, _) = run_external("p4test", "switch.p4", src.as_bytes(), &[])?;
    Ok(ext)
}

fn switch_p4(g: &P4Program) -> Result<(String, usize, ExternalResult), DomainError> {
    let n = g.check_switch()?;
    let src = g
        .emit_p4_source()
        .map_err(|e| diagnostic(P4_DIAG_CODE, g.span, e))?;
    let ext = validate_p4(&src).map_err(|e| {
        diagnostic(
            P4_DIAG_CODE,
            g.span,
            format!("{}: the generated P4 is invalid: {e}", g.decl),
        )
    })?;
    Ok((src, n, ext))
}

fn p4_each(
    v: &DomainView,
    f: impl Fn(&P4Program) -> Result<CborValue, DomainError>,
) -> Result<Option<DomainOutcome>, DomainError> {
    let gs = p4_extract(v)?;
    if gs.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(gs.len());
    for g in &gs {
        let res = f(g)?;
        record.push(cbor_map([
            ("decl", CborValue::Text(g.decl.clone())),
            ("result", res),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn p4_parse_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    p4_each(v, |g| {
        let names: Vec<String> = g.parsers.keys().cloned().collect();
        for n in &names {
            g.check_parser_termination(n)?;
        }
        let mut entries = vec![(
            "parsers",
            CborValue::Array(names.iter().map(|n| CborValue::Text(n.clone())).collect()),
        )];
        if names.len() > 1 {
            let mut last_k = 0usize;
            for n in &names[1..] {
                last_k = g.parsers_equivalent(&names[0], n)?;
            }
            entries.push(("equivalent_on_packets", cbor_usize(last_k)));
        }
        Ok(cbor_map(entries))
    })
}

fn p4_match_action_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    p4_each(v, |g| {
        let n = g.check_policies()?;
        Ok(cbor_map([("packets", cbor_usize(n))]))
    })
}

fn p4_stateful_packet_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    p4_each(v, |g| {
        let n = g.check_stateful()?;
        Ok(cbor_map([("register_states", cbor_usize(n))]))
    })
}

fn p4_whole_switch_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    p4_each(v, |g| {
        let (src, n, ext) = switch_p4(g)?;
        Ok(cbor_map([
            ("cases", cbor_usize(n)),
            (
                "p4_digest",
                CborValue::Text(Hash::bytes(src.as_bytes()).to_string()),
            ),
            ("external", ext.to_cbor()),
        ]))
    })
}

fn emit_p4(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let gs = p4_extract(v)?;
    require_single("p4", "std::p4 pipeline", gs.len())?;
    let (src, _, _) = switch_p4(&gs[0])?;
    Ok(src.into_bytes())
}

// --- Mechanism Design (`std::mech`, Market effect) ---

struct Market<'a> {
    decl: String,
    span: Span,
    n: usize,
    k: usize,
    v_max: usize,
    rule: Value,
    pricing: String,
    pay: Option<Value>,
    lowest: bool,
    view: &'a DomainView,
    ev: crate::view::Evaluator<'a>,
    alloc_cache: DetHashMap<Vec<i64>, Vec<bool>>,
    pay_cache: DetHashMap<(Vec<i64>, usize), i64>,
}

fn mech_int_list_term(v: &DomainView, xs: &[i64]) -> Term {
    let ctor = |short: &str, args: Vec<Term>| -> Term {
        let name = if v.ctor(short).is_some() {
            short.to_string()
        } else {
            format!("std::list::{short}")
        };
        let mut head = vec![Term {
            kind: TermKind::Var,
            name: name.clone(),
            ..Term::default()
        }];
        if let Some((_, c, _)) = v.ctor(&name) {
            let mut ty = c.ty.as_deref();
            while let Some(t) = ty {
                if t.kind == TermKind::Pi
                    && !t.binds.is_empty()
                    && t.binds[0].mult == Mult::Erased
                {
                    head.push(Term {
                        kind: TermKind::Con,
                        name: "Int".to_string(),
                        ..Term::default()
                    });
                    ty = t.args.first();
                } else {
                    break;
                }
            }
        }
        if head.len() == 1 && args.is_empty() {
            return head.pop().unwrap();
        }
        head.extend(args);
        Term {
            kind: TermKind::App,
            args: head,
            ..Term::default()
        }
    };
    let mut out = ctor("Nil", Vec::new());
    for &x in xs.iter().rev() {
        out = ctor(
            "Cons",
            vec![
                Term {
                    kind: TermKind::Lit,
                    name: "int".to_string(),
                    text: x.to_string(),
                    value: x as u64,
                    ..Term::default()
                },
                out,
            ],
        );
    }
    out
}

fn mech_extract<'a>(v: &'a DomainView) -> Result<Vec<Market<'a>>, CoreDiagnostic> {
    let r = ValueReader::new(v, MECH_DIAG_CODE);
    let mut out = Vec::new();
    for t in &v.traces {
        for ev in &t.events {
            if ev.op != "auction" || ev.values.len() != 1 {
                continue;
            }
            let x = &ev.values[0];
            let span = x.span_or(ev.span);
            let n = r.int_field(x, "bidders", ev.span)?;
            let k = r.int_field(x, "items", ev.span)?;
            let grid = r.int_field(x, "grid", ev.span)?;
            let rule = r.field(x, "allocate", ev.span)?;
            let pay_val = r.field(x, "payment", ev.span)?;
            let pricing = pay_val.ctor_base().to_string();
            let pay = if pricing == "PayBy" && !pay_val.fields.is_empty() {
                Some(pay_val.fields[0].clone())
            } else {
                None
            };
            let ties = r.field(x, "ties", ev.span)?;
            let lowest = ties.ctor_base() == "LowestIndex";
            if !(1..=4).contains(&n) || !(1..=12).contains(&grid) {
                return Err(diagnostic(
                    MECH_DIAG_CODE,
                    span,
                    format!(
                        "{}: exhaustive checking needs 1 ≤ bidders ≤ 4 and 1 ≤ grid ≤ 12",
                        t.decl
                    ),
                ));
            }
            if k < 1 || k > n {
                return Err(diagnostic(
                    MECH_DIAG_CODE,
                    span,
                    format!("{}: {k} items for {n} bidders", t.decl),
                ));
            }
            out.push(Market {
                decl: t.decl.clone(),
                span,
                n: n as usize,
                k: k as usize,
                v_max: grid as usize,
                rule,
                pricing,
                pay,
                lowest,
                view: v,
                ev: v.evaluator(),
                alloc_cache: det_map(),
                pay_cache: det_map(),
            });
        }
    }
    Ok(out)
}

impl<'a> Market<'a> {
    fn call(&mut self, f: Value, args: Vec<Term>) -> Result<Value, CoreDiagnostic> {
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(Term {
            kind: TermKind::Var,
            name: "f".to_string(),
            ..Term::default()
        });
        all.extend(args);
        let t = Term {
            kind: TermKind::App,
            args: all,
            ..Term::default()
        };
        let mut env = det_map();
        env.insert("f".to_string(), f);
        self.ev.eval(&t, &env).ok_or_else(|| {
            diagnostic(
                MECH_DIAG_CODE,
                self.span,
                format!("{}: the mechanism's rule does not evaluate on {t}", self.decl),
            )
        })
    }

    fn allocate(&mut self, bids: &[i64]) -> Result<Vec<bool>, CoreDiagnostic> {
        if let Some(w) = self.alloc_cache.get(bids) {
            return Ok(w.clone());
        }
        let rule = self.rule.clone();
        let list_t = mech_int_list_term(self.view, bids);
        let val = self.call(rule, vec![list_t])?;
        let xs = decode_list(&val, MECH_DIAG_CODE, self.span, "the allocation")?;
        if xs.len() != bids.len() {
            return Err(diagnostic(
                MECH_DIAG_CODE,
                self.span,
                format!(
                    "{}: the allocation of {} has {} entries for {} bidders",
                    self.decl,
                    fmt_go_slice(bids),
                    xs.len(),
                    bids.len()
                ),
            ));
        }
        let mut w = Vec::with_capacity(xs.len());
        let mut winners = 0usize;
        for x in xs {
            if x.kind != ValueKind::Bool {
                return Err(diagnostic(
                    MECH_DIAG_CODE,
                    self.span,
                    format!(
                        "{}: the allocation of {} is not a list of Bool",
                        self.decl,
                        fmt_go_slice(bids)
                    ),
                ));
            }
            w.push(x.bool_val);
            if x.bool_val {
                winners += 1;
            }
        }
        if winners > self.k {
            return Err(diagnostic(
                MECH_DIAG_CODE,
                self.span,
                format!(
                    "{}: the allocation of {} gives {winners} items, the mechanism has {}",
                    self.decl,
                    fmt_go_slice(bids),
                    self.k
                ),
            ));
        }
        self.alloc_cache.insert(bids.to_vec(), w.clone());
        Ok(w)
    }

    fn critical(&mut self, bids: &[i64], i: usize) -> Result<Option<i64>, CoreDiagnostic> {
        let mut b = bids.to_vec();
        for v in 0..=(self.v_max as i64) {
            b[i] = v;
            let w = self.allocate(&b)?;
            if w[i] {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    fn payment_with(&mut self, pricing: &str, bids: &[i64], i: usize) -> Result<i64, CoreDiagnostic> {
        let w = self.allocate(bids)?;
        match pricing {
            "FirstPrice" => Ok(if w[i] { bids[i] } else { 0 }),
            "CriticalValue" => {
                if !w[i] {
                    return Ok(0);
                }
                Ok(self.critical(bids, i)?.unwrap_or(0))
            }
            "PayBy" => {
                let key = (bids.to_vec(), i);
                if let Some(&p) = self.pay_cache.get(&key) {
                    return Ok(p);
                }
                let Some(pay_fn) = self.pay.clone() else {
                    return Err(diagnostic(
                        MECH_DIAG_CODE,
                        self.span,
                        format!("{}: the mechanism has no payment rule", self.decl),
                    ));
                };
                let list_t = mech_int_list_term(self.view, bids);
                let i_t = Term {
                    kind: TermKind::Lit,
                    name: "int".to_string(),
                    text: i.to_string(),
                    value: i as u64,
                    ..Term::default()
                };
                let val = self.call(pay_fn, vec![list_t, i_t])?;
                if !matches!(val.kind, ValueKind::Int | ValueKind::Nat) {
                    return Err(diagnostic(
                        MECH_DIAG_CODE,
                        self.span,
                        format!("{}: the payment is not an integer", self.decl),
                    ));
                }
                self.pay_cache.insert(key, val.int);
                Ok(val.int)
            }
            _ => Err(diagnostic(
                MECH_DIAG_CODE,
                self.span,
                format!("{}: the mechanism has no payment rule", self.decl),
            )),
        }
    }

    fn profiles(&self) -> Vec<Vec<i64>> {
        let mut out = Vec::new();
        let mut cur = vec![0i64; self.n];
        fn rec(i: usize, n: usize, v_max: i64, cur: &mut [i64], out: &mut Vec<Vec<i64>>) {
            if i == n {
                out.push(cur.to_vec());
                return;
            }
            for v in 0..=v_max {
                cur[i] = v;
                rec(i + 1, n, v_max, cur, out);
            }
        }
        rec(0, self.n, self.v_max as i64, &mut cur, &mut out);
        out
    }

    fn check_monotone(&mut self) -> Result<usize, CoreDiagnostic> {
        let profiles = self.profiles();
        let mut thresholds = 0usize;
        for b in profiles {
            for i in 0..b.len() {
                if b[i] != 0 {
                    continue;
                }
                let mut won = false;
                let mut c = b.clone();
                for v in 0..=(self.v_max as i64) {
                    c[i] = v;
                    let w = self.allocate(&c)?;
                    if won && !w[i] {
                        return Err(diagnostic(
                            MECH_DIAG_CODE,
                            self.span,
                            format!(
                                "{}: the allocation is not monotone: bidder {i} wins at a lower bid but loses at {v} against {}",
                                self.decl,
                                fmt_go_slice(&c)
                            ),
                        ));
                    }
                    won = won || w[i];
                }
                thresholds += 1;
            }
        }
        Ok(thresholds)
    }

    fn utility_with(
        &mut self,
        pricing: &str,
        bids: &[i64],
        i: usize,
        value: i64,
    ) -> Result<i64, CoreDiagnostic> {
        let w = self.allocate(bids)?;
        if !w[i] {
            return Ok(0);
        }
        let p = self.payment_with(pricing, bids, i)?;
        Ok(value - p)
    }

    fn check_ic_with(&mut self, pricing: &str) -> Result<usize, CoreDiagnostic> {
        let profiles = self.profiles();
        let mut checks = 0usize;
        for b in profiles {
            for i in 0..b.len() {
                let v = b[i];
                let truth = self.utility_with(pricing, &b, i, v)?;
                if truth < 0 {
                    return Err(diagnostic(
                        MECH_DIAG_CODE,
                        self.span,
                        format!(
                            "{}: not individually rational: bidder {i} bidding its value {v} against {} has utility {truth}",
                            self.decl,
                            fmt_go_slice(&b)
                        ),
                    ));
                }
                let mut c = b.clone();
                for r in 0..=(self.v_max as i64) {
                    c[i] = r;
                    let u = self.utility_with(pricing, &c, i, v)?;
                    if u > truth {
                        return Err(diagnostic(
                            MECH_DIAG_CODE,
                            self.span,
                            format!(
                                "{}: not truthful: bidder {i} with value {v} gains by bidding {r} (utility {u} > {truth}) against {}",
                                self.decl,
                                fmt_go_slice(&b)
                            ),
                        ));
                    }
                    checks += 1;
                }
            }
        }
        Ok(checks)
    }

    fn check_ties(&mut self) -> Result<usize, CoreDiagnostic> {
        let profiles = self.profiles();
        let mut ties = 0usize;
        for b in profiles {
            let w = self.allocate(&b)?;
            for i in 0..b.len() {
                for j in (i + 1)..b.len() {
                    if b[i] != b[j] || w[i] == w[j] {
                        continue;
                    }
                    ties += 1;
                    if w[i] != self.lowest {
                        let (rule, winner) = if self.lowest {
                            ("LowestIndex", j)
                        } else {
                            ("HighestIndex", i)
                        };
                        return Err(diagnostic(
                            MECH_DIAG_CODE,
                            self.span,
                            format!(
                                "{}: on {} bidders {i} and {j} tie and {winner} wins, against {rule}",
                                self.decl,
                                fmt_go_slice(&b)
                            ),
                        ));
                    }
                }
            }
        }
        Ok(ties)
    }

    fn payment_source(&self) -> (String, String) {
        let name = format!("{}_payment", base_name(&self.decl));
        let src = format!(
            "module generated::{name} where\n  @[open] import std::list\n  @[open] import std::mech\n\n  /// The critical-value payment of bidder i on the grid 0..{}.\n  total fn {name} (allocate : List Int -> List Bool) (bids : List Int) (i : Int) : Int = criticalPayment allocate {} bids i\n",
            self.v_max, self.v_max
        );
        (src, name)
    }
}

fn mech_ic_refinement_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let mut ms = mech_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ms.len());
    for m in &mut ms {
        let pricing = m.pricing.clone();
        let n = m.check_ic_with(&pricing)?;
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            ("result", cbor_map([("deviations_checked", cbor_usize(n))])),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn mech_monotonicity_infer(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let mut ms = mech_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ms.len());
    for m in &mut ms {
        let n = m.check_monotone()?;
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            ("result", cbor_map([("thresholds", cbor_usize(n))])),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn mech_tie_break_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let mut ms = mech_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ms.len());
    for m in &mut ms {
        let n = m.check_ties()?;
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            ("result", cbor_map([("ties", cbor_usize(n))])),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn mech_payment_synth(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let mut ms = mech_extract(v)?;
    if ms.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut record = Vec::with_capacity(ms.len());
    for m in &mut ms {
        let (src, name) = m.payment_source();
        let gen_mod = splice::elaborate(&src).map_err(DomainError::Message)?;
        let names = splice::add(&mut out, gen_mod, m.span)?;
        let gv = DomainView::from_module(out.clone());
        let mut ev = gv.evaluator();

        m.check_monotone()?;
        let n = m.check_ic_with("CriticalValue")?;
        let profiles = m.profiles();
        let mut env = det_map();
        env.insert("allocate".to_string(), m.rule.clone());
        for b in profiles {
            for i in 0..b.len() {
                let want = m.payment_with("CriticalValue", &b, i)?;
                let call = Term {
                    kind: TermKind::App,
                    args: vec![
                        Term {
                            kind: TermKind::Var,
                            name: name.clone(),
                            ..Term::default()
                        },
                        Term {
                            kind: TermKind::Var,
                            name: "allocate".to_string(),
                            ..Term::default()
                        },
                        mech_int_list_term(&gv, &b),
                        Term {
                            kind: TermKind::Lit,
                            name: "int".to_string(),
                            text: i.to_string(),
                            value: i as u64,
                            ..Term::default()
                        },
                    ],
                    ..Term::default()
                };
                let Some(got) = ev.eval(&call, &env) else {
                    return Err(diagnostic(
                        MECH_DIAG_CODE,
                        m.span,
                        format!(
                            "{}: the synthesized payment does not evaluate on {}",
                            m.decl,
                            fmt_go_slice(&b)
                        ),
                    )
                    .into());
                };
                if got.int != want {
                    return Err(diagnostic(
                        MECH_DIAG_CODE,
                        m.span,
                        format!(
                            "{}: the synthesized payment of bidder {i} on {} is {}, the critical value {want}",
                            m.decl,
                            fmt_go_slice(&b),
                            got.int
                        ),
                    )
                    .into());
                }
            }
        }
        record.push(cbor_map([
            ("decl", CborValue::Text(m.decl.clone())),
            (
                "functions",
                CborValue::Array(names.into_iter().map(CborValue::Text).collect()),
            ),
            ("result", cbor_map([("deviations_checked", cbor_usize(n))])),
        ]));
    }
    Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
}

// ===========================================================================
// 5. Shader — GPU Compute Kernels, Workgroups, Geometry & SPIR-V (§35.3)
// ===========================================================================

const SHADER_DIAG_CODE: &str = "domain-shader";

static SHADER_TABLE: DomainTable = DomainTable {
    location: "crates/hi-domains/src/domains/hardware.rs::shader",
    subject: "@[shader] kernel, @[differentiable] function, frame-typed geometry or operation of effect Gpu, Shader for this pass",
    effects: Some(&["Gpu", "Shader"]),
    passes: &[
        DomainPassSpec {
            name: "uniformity-check",
            class: DomainClass::Check,
            run: shader_uniformity_check,
        },
        DomainPassSpec {
            name: "geometry-type-check",
            class: DomainClass::Check,
            run: shader_geometry_type_check,
        },
        DomainPassSpec {
            name: "shader-ad-type-check",
            class: DomainClass::Check,
            run: shader_ad_type_check,
        },
        DomainPassSpec {
            name: "barrier-sync-verify",
            class: DomainClass::Check,
            run: shader_barrier_sync_verify,
        },
        DomainPassSpec {
            name: "warp-divergence-check",
            class: DomainClass::Report,
            run: shader_warp_divergence_check,
        },
        DomainPassSpec {
            name: "shader-numeric-check",
            class: DomainClass::Check,
            run: shader_numeric_check,
        },
        DomainPassSpec {
            name: "shader-fusion-metamorphic",
            class: DomainClass::Transform,
            run: shader_fusion_metamorphic,
        },
        DomainPassSpec {
            name: "shader-backend-fuzz",
            class: DomainClass::Check,
            run: shader_backend_fuzz,
        },
    ],
    emitters: &[DomainEmitterSpec {
        name: "spirv",
        emit: emit_spirv,
    }],
};

#[derive(Debug, Clone, Copy)]
struct ShaderInterval {
    lo: i64,
    hi: i64,
}

const I32_INTERVAL: ShaderInterval = ShaderInterval {
    lo: i32::MIN as i64,
    hi: i32::MAX as i64,
};

impl ShaderInterval {
    fn within(self, other: Self) -> bool {
        self.lo >= other.lo && self.hi <= other.hi
    }
}

struct ShaderKernel {
    decl: String,
    span: Span,
    graph: Dfg,
    ranges: Vec<ShaderInterval>,
}

fn param_range(p: &Binding) -> ShaderInterval {
    let mut r = I32_INTERVAL;
    let Some(t) = p.ty.as_deref() else {
        return r;
    };
    if t.kind != TermKind::Refine {
        return r;
    }
    let Some(formula) = t.formula.as_ref() else {
        return r;
    };
    let var_name = t
        .binds
        .first()
        .map(|b| b.name.as_str())
        .unwrap_or(t.name.as_str());

    fn visit(f: &Formula, var_name: &str, r: &mut ShaderInterval) {
        match f.kind {
            LogicOp::And => {
                for a in &f.args {
                    visit(a, var_name, r);
                }
            }
            LogicOp::Atom => {
                let (Some(left), Some(right)) = (&f.left, &f.right) else {
                    return;
                };
                if left.coeff.keys().any(|k| k != var_name)
                    || right.coeff.keys().any(|k| k != var_name)
                {
                    return;
                }
                let c = left.coeff.get(var_name).copied().unwrap_or(0)
                    - right.coeff.get(var_name).copied().unwrap_or(0);
                let k = left.const_val - right.const_val;
                if c != 1 && c != -1 {
                    return;
                }
                let bound = -k * c;
                let comp = if c == -1 { f.comp.flip() } else { f.comp };
                match comp {
                    CompOp::Le => r.hi = r.hi.min(bound),
                    CompOp::Lt => r.hi = r.hi.min(bound - 1),
                    CompOp::Ge => r.lo = r.lo.max(bound),
                    CompOp::Gt => r.lo = r.lo.max(bound + 1),
                    CompOp::Eq => {
                        r.lo = r.lo.max(bound);
                        r.hi = r.hi.min(bound);
                    }
                    CompOp::Ne => {}
                }
            }
            _ => {}
        }
    }
    visit(formula, var_name, &mut r);
    r
}

fn shader_kernels(v: &DomainView) -> Result<Vec<ShaderKernel>, CoreDiagnostic> {
    let mut out = Vec::new();
    for d in v.attributed("shader") {
        let g = Dfg::build(&v.data, d)?;
        let ranges = d
            .params
            .iter()
            .filter(|p| p.mult != Mult::Erased)
            .map(param_range)
            .collect();
        out.push(ShaderKernel {
            decl: d.name.clone(),
            span: d.span,
            graph: g,
            ranges,
        });
    }
    Ok(out)
}

fn prim_interval(op: &str, a: ShaderInterval, b: ShaderInterval) -> Result<ShaderInterval, String> {
    let corners = |f: fn(f64, f64) -> f64| -> ShaderInterval {
        let vs = [
            f(a.lo as f64, b.lo as f64),
            f(a.lo as f64, b.hi as f64),
            f(a.hi as f64, b.lo as f64),
            f(a.hi as f64, b.hi as f64),
        ];
        let lo = vs.into_iter().fold(f64::INFINITY, f64::min);
        let hi = vs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        ShaderInterval {
            lo: lo.max((i64::MIN / 2) as f64) as i64,
            hi: hi.min((i64::MAX / 2) as f64) as i64,
        }
    };
    match op {
        "+" | PRIM_ADD_WRAP => Ok(ShaderInterval {
            lo: a.lo + b.lo,
            hi: a.hi + b.hi,
        }),
        "-" | PRIM_SUB_WRAP => Ok(ShaderInterval {
            lo: a.lo - b.hi,
            hi: a.hi - b.lo,
        }),
        "*" | PRIM_MUL_WRAP => Ok(corners(|x, y| x * y)),
        "/" | "%" | DIV_UNCHECKED | MOD_UNCHECKED => {
            if b.lo <= 0 && b.hi >= 0 {
                return Err(format!(
                    "the divisor ranges over [{}, {}], which contains 0",
                    b.lo, b.hi
                ));
            }
            if op == "/" || op == DIV_UNCHECKED {
                return Ok(corners(|x, y| (x / y).trunc()));
            }
            let m = b.lo.abs().max(b.hi.abs()) - 1;
            let lo = if a.lo >= 0 { 0 } else { -m };
            let hi = if a.hi <= 0 { 0 } else { m };
            let am = a.lo.abs().max(a.hi.abs());
            Ok(ShaderInterval {
                lo: lo.max(-am),
                hi: hi.min(am),
            })
        }
        "&" | "|" | "^" => {
            if a.lo < 0 || b.lo < 0 {
                return Ok(I32_INTERVAL);
            }
            let mut top = 1i64;
            while top <= a.hi.max(b.hi) {
                top <<= 1;
            }
            if op == "&" {
                Ok(ShaderInterval {
                    lo: 0,
                    hi: a.hi.min(b.hi),
                })
            } else {
                Ok(ShaderInterval { lo: 0, hi: top - 1 })
            }
        }
        "=" | "==" | "≡" | "≠" | "!=" | "<" | "≤" | "<=" | ">" | "≥" | ">=" | "&&" | "∧"
        | "||" | "∨" => Ok(ShaderInterval { lo: 0, hi: 1 }),
        _ => Err(format!("the operator {op} has no GPU lowering")),
    }
}

fn dfg_node_text(n: &DfgNode) -> String {
    if n.kind == DfgKind::Prim {
        format!("this {}", n.op)
    } else {
        format!("this {}", n.kind)
    }
}

impl ShaderKernel {
    fn check(&self) -> Result<Vec<ShaderInterval>, CoreDiagnostic> {
        let g = &self.graph;
        let mut iv = vec![ShaderInterval { lo: 0, hi: 0 }; g.nodes.len()];
        for (i, &p) in g.params.iter().enumerate() {
            iv[p] = self.ranges[i];
        }
        for (i, n) in g.nodes.iter().enumerate() {
            match n.kind {
                DfgKind::Param => continue,
                DfgKind::Const => iv[i] = ShaderInterval { lo: n.value, hi: n.value },
                DfgKind::Select => {
                    let (a, b) = (iv[n.args[1]], iv[n.args[2]]);
                    iv[i] = ShaderInterval {
                        lo: a.lo.min(b.lo),
                        hi: a.hi.max(b.hi),
                    };
                }
                DfgKind::Prim => {
                    let r = prim_interval(&n.op, iv[n.args[0]], iv[n.args[1]]).map_err(|e| {
                        diagnostic(SHADER_DIAG_CODE, n.span, format!("{}: {e}", self.decl))
                    })?;
                    iv[i] = r;
                }
                _ => {
                    return Err(diagnostic(
                        SHADER_DIAG_CODE,
                        n.span,
                        format!(
                            "{}: a {} node ({}) has no GPU lowering",
                            self.decl, n.kind, n.op
                        ),
                    ));
                }
            }
            if !iv[i].within(I32_INTERVAL) {
                return Err(diagnostic(
                    SHADER_DIAG_CODE,
                    n.span,
                    format!(
                        "{}: {} ranges over [{}, {}], beyond the 32-bit lanes",
                        self.decl,
                        dfg_node_text(n),
                        iv[i].lo,
                        iv[i].hi
                    ),
                ));
            }
        }
        Ok(iv)
    }

    fn emit_spirv(&self) -> Result<Vec<u8>, DomainError> {
        self.check()?;
        let g = &self.graph;
        let mut a = SpvAssembler::default();
        let (main, gid) = (a.id(), a.id());
        let (t_void, t_bool, t_int, t_uint, t_v3) = (a.id(), a.id(), a.id(), a.id(), a.id());
        let (t_fn, t_arr, t_struct, t_ptr_sb, t_ptr_int, t_ptr_in) =
            (a.id(), a.id(), a.id(), a.id(), a.id(), a.id());
        let (in_var, out_var) = (a.id(), a.id());

        a.op(SPV_OP_CAPABILITY, &[SPV_CAP_SHADER]);
        a.op(SPV_OP_EXTENSION, &spv_str("SPV_KHR_storage_buffer_storage_class"));
        a.op(SPV_OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![SPV_MODEL_GLCOMPUTE, main];
        ep.extend(spv_str("main"));
        ep.push(gid);
        a.op(SPV_OP_ENTRY_POINT, &ep);
        a.op(
            SPV_OP_EXECUTION_MODE,
            &[main, SPV_MODE_LOCAL_SIZE, SPV_LOCAL_SIZE, 1, 1],
        );
        let mut nm = vec![main];
        nm.extend(spv_str(&self.decl));
        a.op(SPV_OP_NAME, &nm);
        a.op(
            SPV_OP_DECORATE,
            &[gid, SPV_DECOR_BUILTIN, SPV_BUILTIN_GLOBAL_INVOCATION],
        );
        a.op(SPV_OP_DECORATE, &[t_arr, SPV_DECOR_ARRAY_STRIDE, 4]);
        a.op(SPV_OP_MEMBER_DECORATE, &[t_struct, 0, SPV_DECOR_OFFSET, 0]);
        a.op(SPV_OP_DECORATE, &[t_struct, SPV_DECOR_BLOCK]);
        a.op(SPV_OP_DECORATE, &[in_var, SPV_DECOR_DESCRIPTOR_SET, 0]);
        a.op(SPV_OP_DECORATE, &[in_var, SPV_DECOR_BINDING, 0]);
        a.op(SPV_OP_DECORATE, &[out_var, SPV_DECOR_DESCRIPTOR_SET, 0]);
        a.op(SPV_OP_DECORATE, &[out_var, SPV_DECOR_BINDING, 1]);
        a.op(SPV_OP_TYPE_VOID, &[t_void]);
        a.op(SPV_OP_TYPE_BOOL, &[t_bool]);
        a.op(SPV_OP_TYPE_INT, &[t_int, 32, 1]);
        a.op(SPV_OP_TYPE_INT, &[t_uint, 32, 0]);
        a.op(SPV_OP_TYPE_VECTOR, &[t_v3, t_uint, 3]);
        a.op(SPV_OP_TYPE_FUNCTION, &[t_fn, t_void]);
        a.op(SPV_OP_TYPE_RUNTIME_ARRAY, &[t_arr, t_int]);
        a.op(SPV_OP_TYPE_STRUCT, &[t_struct, t_arr]);
        a.op(SPV_OP_TYPE_POINTER, &[t_ptr_sb, SPV_STORAGE_BUFFER, t_struct]);
        a.op(SPV_OP_TYPE_POINTER, &[t_ptr_int, SPV_STORAGE_BUFFER, t_int]);
        a.op(SPV_OP_TYPE_POINTER, &[t_ptr_in, SPV_STORAGE_INPUT, t_v3]);

        let mut consts: DetHashMap<i64, u32> = det_map();
        let mut constant = |a: &mut SpvAssembler, v: i64| -> u32 {
            if let Some(&id) = consts.get(&v) {
                return id;
            }
            let id = a.id();
            consts.insert(v, id);
            a.op(SPV_OP_CONSTANT, &[t_int, id, (v as i32) as u32]);
            id
        };
        let mut uconsts: DetHashMap<u32, u32> = det_map();
        let mut uconst = |a: &mut SpvAssembler, v: u32| -> u32 {
            if let Some(&id) = uconsts.get(&v) {
                return id;
            }
            let id = a.id();
            uconsts.insert(v, id);
            a.op(SPV_OP_CONSTANT, &[t_uint, id, v]);
            id
        };

        let zero = constant(&mut a, 0);
        let one = constant(&mut a, 1);
        let u_zero = uconst(&mut a, 0);
        for i in 0..g.params.len() {
            let _ = uconst(&mut a, i as u32);
        }
        let u_nparams = uconst(&mut a, g.params.len() as u32);
        for n in &g.nodes {
            if n.kind == DfgKind::Const {
                let _ = constant(&mut a, n.value);
            }
        }
        a.op(SPV_OP_VARIABLE, &[t_ptr_in, gid, SPV_STORAGE_INPUT]);
        a.op(SPV_OP_VARIABLE, &[t_ptr_sb, in_var, SPV_STORAGE_BUFFER]);
        a.op(SPV_OP_VARIABLE, &[t_ptr_sb, out_var, SPV_STORAGE_BUFFER]);

        a.op(SPV_OP_FUNCTION, &[t_void, main, 0, t_fn]);
        let lbl = a.id();
        a.op(SPV_OP_LABEL, &[lbl]);
        let v3 = a.id();
        a.op(SPV_OP_LOAD, &[t_v3, v3, gid]);
        let x = a.id();
        a.op(SPV_OP_COMPOSITE_EXTRACT, &[t_uint, x, v3, 0]);
        let base = a.id();
        a.op(SPV_OP_IMUL, &[t_uint, base, x, u_nparams]);
        let mut vals = vec![0u32; g.nodes.len()];
        for (i, &p) in g.params.iter().enumerate() {
            let idx = a.id();
            let ptr = a.id();
            let v = a.id();
            let ui = uconst(&mut a, i as u32);
            a.op(SPV_OP_IADD, &[t_uint, idx, base, ui]);
            a.op(SPV_OP_ACCESS_CHAIN, &[t_ptr_int, ptr, in_var, u_zero, idx]);
            a.op(SPV_OP_LOAD, &[t_int, v, ptr]);
            vals[p] = v;
        }
        let as_bool = |a: &mut SpvAssembler, v: u32| -> u32 {
            let b = a.id();
            a.op(SPV_OP_INOT_EQUAL, &[t_bool, b, v, zero]);
            b
        };
        for (i, n) in g.nodes.iter().enumerate() {
            match n.kind {
                DfgKind::Param => {}
                DfgKind::Const => vals[i] = constant(&mut a, n.value),
                DfgKind::Select => {
                    let cond = as_bool(&mut a, vals[n.args[0]]);
                    let r = a.id();
                    a.op(SPV_OP_SELECT, &[t_int, r, cond, vals[n.args[1]], vals[n.args[2]]]);
                    vals[i] = r;
                }
                DfgKind::Prim => {
                    let (l, r) = (vals[n.args[0]], vals[n.args[1]]);
                    let res = a.id();
                    if let Some(op) = spv_int_op(&n.op) {
                        a.op(op, &[t_int, res, l, r]);
                    } else if let Some(op) = spv_cmp_op(&n.op) {
                        let b = a.id();
                        a.op(op, &[t_bool, b, l, r]);
                        a.op(SPV_OP_SELECT, &[t_int, res, b, one, zero]);
                    } else if let Some(op) = spv_logic_op(&n.op) {
                        let bl = as_bool(&mut a, l);
                        let br = as_bool(&mut a, r);
                        let b = a.id();
                        a.op(op, &[t_bool, b, bl, br]);
                        a.op(SPV_OP_SELECT, &[t_int, res, b, one, zero]);
                    } else {
                        return Err(DomainError::Message(format!(
                            "spirv: {}: no instruction for {}",
                            self.decl, n.op
                        )));
                    }
                    vals[i] = res;
                }
                _ => {
                    return Err(DomainError::Message(format!(
                        "spirv: {}: no instruction for a {} node",
                        self.decl, n.kind
                    )));
                }
            }
        }
        let ptr = a.id();
        a.op(SPV_OP_ACCESS_CHAIN, &[t_ptr_int, ptr, out_var, u_zero, x]);
        a.op(SPV_OP_STORE, &[ptr, vals[g.result]]);
        a.op(SPV_OP_RETURN, &[]);
        a.op(SPV_OP_FUNCTION_END, &[]);

        let mut words = Vec::with_capacity(5 + a.words.len());
        words.extend_from_slice(&[SPV_MAGIC, SPV_VERSION, 0, a.bound + 1, 0]);
        words.extend_from_slice(&a.words);
        let mut buf = Vec::with_capacity(4 * words.len());
        for w in words {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        Ok(buf)
    }

    fn fuzz(&self, module: &[u8], n: usize, seed: u64) -> Result<usize, CoreDiagnostic> {
        let g = &self.graph;
        let mut rng = Rng::new(seed, g.nodes.len() as u64);
        let mut pick = |iv: ShaderInterval, idx: usize| -> i64 {
            match idx {
                0 => iv.lo,
                1 => iv.hi,
                _ => {
                    let span = (iv.hi as i128 - iv.lo as i128 + 1) as u64;
                    iv.lo.wrapping_add(rng.range_u64(span) as i64)
                }
            }
        };
        for c in 0..n {
            let mut args = Vec::with_capacity(g.params.len());
            let mut input = Vec::with_capacity(g.params.len());
            for (i, &iv) in self.ranges.iter().enumerate() {
                let v = pick(iv, (c + i) % n.max(3));
                args.push(v);
                input.push(v as i32);
            }
            let want = match eval_all_dfg(g, &args) {
                Ok(v) => v,
                Err((node, err)) => {
                    let nname = if node.kind == DfgKind::Prim {
                        node.op.as_str()
                    } else {
                        node.kind.as_str()
                    };
                    return Err(diagnostic(
                        SHADER_DIAG_CODE,
                        node.span,
                        format!(
                            "{}: on input {} this {nname} traps ({err})",
                            self.decl,
                            fmt_go_slice(&args)
                        ),
                    ));
                }
            };
            let got = run_spirv(module, &input, 0).map_err(|e| {
                diagnostic(
                    SHADER_DIAG_CODE,
                    self.span,
                    format!(
                        "{}: on input {} the SPIR-V lowering fails: {e}",
                        self.decl,
                        fmt_go_slice(&args)
                    ),
                )
            })?;
            if i64::from(got) != want {
                return Err(diagnostic(
                    SHADER_DIAG_CODE,
                    self.span,
                    format!(
                        "{}: on input {} HILANG computes {want}, the SPIR-V lowering {got}",
                        self.decl,
                        fmt_go_slice(&args)
                    ),
                ));
            }
        }
        Ok(n)
    }
}

fn eval_all_dfg<'a>(g: &'a Dfg, args: &[i64]) -> Result<i64, (&'a DfgNode, String)> {
    let mut vals = vec![0i64; g.nodes.len()];
    for (i, &p) in g.params.iter().enumerate() {
        vals[p] = args[i];
    }
    for (i, n) in g.nodes.iter().enumerate() {
        match n.kind {
            DfgKind::Param => {}
            DfgKind::Const => vals[i] = n.value,
            DfgKind::Select => {
                vals[i] = if vals[n.args[0]] != 0 {
                    vals[n.args[1]]
                } else {
                    vals[n.args[2]]
                };
            }
            DfgKind::Prim => {
                vals[i] = eval_prim_checked(&n.op, vals[n.args[0]], vals[n.args[1]])
                    .map_err(|e| (n, e))?;
            }
            _ => return Err((n, format!("unsupported node {}", n.kind))),
        }
    }
    Ok(vals[g.result])
}

// --- SPIR-V 1.3 assembler, structural validator, and interpreter ---

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION: u32 = 0x0001_0300;
const SPV_LOCAL_SIZE: u32 = 64;

const SPV_OP_NAME: u32 = 5;
const SPV_OP_EXTENSION: u32 = 10;
const SPV_OP_MEMORY_MODEL: u32 = 14;
const SPV_OP_ENTRY_POINT: u32 = 15;
const SPV_OP_EXECUTION_MODE: u32 = 16;
const SPV_OP_CAPABILITY: u32 = 17;
const SPV_OP_TYPE_VOID: u32 = 19;
const SPV_OP_TYPE_BOOL: u32 = 20;
const SPV_OP_TYPE_INT: u32 = 21;
const SPV_OP_TYPE_VECTOR: u32 = 23;
const SPV_OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const SPV_OP_TYPE_STRUCT: u32 = 30;
const SPV_OP_TYPE_POINTER: u32 = 32;
const SPV_OP_TYPE_FUNCTION: u32 = 33;
const SPV_OP_CONSTANT: u32 = 43;
const SPV_OP_FUNCTION: u32 = 54;
const SPV_OP_FUNCTION_END: u32 = 56;
const SPV_OP_VARIABLE: u32 = 59;
const SPV_OP_LOAD: u32 = 61;
const SPV_OP_STORE: u32 = 62;
const SPV_OP_ACCESS_CHAIN: u32 = 65;
const SPV_OP_DECORATE: u32 = 71;
const SPV_OP_MEMBER_DECORATE: u32 = 72;
const SPV_OP_COMPOSITE_EXTRACT: u32 = 81;
const SPV_OP_IADD: u32 = 128;
const SPV_OP_ISUB: u32 = 130;
const SPV_OP_IMUL: u32 = 132;
const SPV_OP_SDIV: u32 = 135;
const SPV_OP_SREM: u32 = 138;
const SPV_OP_LOGICAL_OR: u32 = 166;
const SPV_OP_LOGICAL_AND: u32 = 167;
const SPV_OP_SELECT: u32 = 169;
const SPV_OP_IEQUAL: u32 = 170;
const SPV_OP_INOT_EQUAL: u32 = 171;
const SPV_OP_SGREATER_THAN: u32 = 173;
const SPV_OP_SGREATER_THAN_EQUAL: u32 = 175;
const SPV_OP_SLESS_THAN: u32 = 177;
const SPV_OP_SLESS_THAN_EQUAL: u32 = 179;
const SPV_OP_BITWISE_OR: u32 = 197;
const SPV_OP_BITWISE_XOR: u32 = 198;
const SPV_OP_BITWISE_AND: u32 = 199;
const SPV_OP_LABEL: u32 = 248;
const SPV_OP_RETURN: u32 = 253;

const SPV_CAP_SHADER: u32 = 1;
const SPV_STORAGE_INPUT: u32 = 1;
const SPV_STORAGE_BUFFER: u32 = 12;
const SPV_DECOR_BLOCK: u32 = 2;
const SPV_DECOR_ARRAY_STRIDE: u32 = 6;
const SPV_DECOR_BUILTIN: u32 = 11;
const SPV_DECOR_BINDING: u32 = 33;
const SPV_DECOR_DESCRIPTOR_SET: u32 = 34;
const SPV_DECOR_OFFSET: u32 = 35;
const SPV_BUILTIN_GLOBAL_INVOCATION: u32 = 28;
const SPV_MODEL_GLCOMPUTE: u32 = 5;
const SPV_MODE_LOCAL_SIZE: u32 = 17;

fn spv_int_op(op: &str) -> Option<u32> {
    Some(match op {
        "+" | PRIM_ADD_WRAP => SPV_OP_IADD,
        "-" | PRIM_SUB_WRAP => SPV_OP_ISUB,
        "*" | PRIM_MUL_WRAP => SPV_OP_IMUL,
        "/" | DIV_UNCHECKED => SPV_OP_SDIV,
        "%" | MOD_UNCHECKED => SPV_OP_SREM,
        "&" => SPV_OP_BITWISE_AND,
        "|" => SPV_OP_BITWISE_OR,
        "^" => SPV_OP_BITWISE_XOR,
        _ => return None,
    })
}

fn spv_cmp_op(op: &str) -> Option<u32> {
    Some(match op {
        "=" | "==" | "≡" => SPV_OP_IEQUAL,
        "≠" | "!=" => SPV_OP_INOT_EQUAL,
        "<" => SPV_OP_SLESS_THAN,
        "≤" | "<=" => SPV_OP_SLESS_THAN_EQUAL,
        ">" => SPV_OP_SGREATER_THAN,
        "≥" | ">=" => SPV_OP_SGREATER_THAN_EQUAL,
        _ => return None,
    })
}

fn spv_logic_op(op: &str) -> Option<u32> {
    Some(match op {
        "&&" | "∧" => SPV_OP_LOGICAL_AND,
        "||" | "∨" => SPV_OP_LOGICAL_OR,
        _ => return None,
    })
}

#[derive(Default)]
struct SpvAssembler {
    words: Vec<u32>,
    bound: u32,
}

impl SpvAssembler {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound
    }

    fn op(&mut self, code: u32, operands: &[u32]) {
        self.words
            .push((((operands.len() + 1) as u32) << 16) | code);
        self.words.extend_from_slice(operands);
    }
}

fn spv_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

struct SpvInstr {
    op: u32,
    words: Vec<u32>,
}

fn decode_spirv(module: &[u8]) -> Result<(Vec<SpvInstr>, u32), String> {
    if !module.len().is_multiple_of(4) || module.len() < 20 {
        return Err(format!("spirv: {} bytes is not a module", module.len()));
    }
    let w: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    if w[0] != SPV_MAGIC || w[1] != SPV_VERSION || w[4] != 0 {
        return Err(format!("spirv: bad header {:#x} {:#x}", w[0], w[1]));
    }
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return Err(format!("spirv: bad word count at word {i}"));
        }
        out.push(SpvInstr {
            op: w[i] & 0xffff,
            words: w[i + 1..i + n].to_vec(),
        });
        i += n;
    }
    Ok((out, w[3]))
}

fn spv_result_pos(op: u32) -> Option<usize> {
    match op {
        SPV_OP_TYPE_VOID
        | SPV_OP_TYPE_BOOL
        | SPV_OP_TYPE_INT
        | SPV_OP_TYPE_VECTOR
        | SPV_OP_TYPE_RUNTIME_ARRAY
        | SPV_OP_TYPE_STRUCT
        | SPV_OP_TYPE_POINTER
        | SPV_OP_TYPE_FUNCTION
        | SPV_OP_LABEL => Some(0),
        SPV_OP_CONSTANT
        | SPV_OP_VARIABLE
        | SPV_OP_FUNCTION
        | SPV_OP_LOAD
        | SPV_OP_ACCESS_CHAIN
        | SPV_OP_COMPOSITE_EXTRACT
        | SPV_OP_SELECT
        | SPV_OP_LOGICAL_AND
        | SPV_OP_LOGICAL_OR
        | SPV_OP_IADD
        | SPV_OP_ISUB
        | SPV_OP_IMUL
        | SPV_OP_SDIV
        | SPV_OP_SREM
        | SPV_OP_BITWISE_AND
        | SPV_OP_BITWISE_OR
        | SPV_OP_BITWISE_XOR
        | SPV_OP_IEQUAL
        | SPV_OP_INOT_EQUAL
        | SPV_OP_SLESS_THAN
        | SPV_OP_SLESS_THAN_EQUAL
        | SPV_OP_SGREATER_THAN
        | SPV_OP_SGREATER_THAN_EQUAL => Some(1),
        _ => None,
    }
}

fn validate_spirv_structural(module: &[u8]) -> Result<(), String> {
    let (ins, bound) = decode_spirv(module)?;
    let mut defined: DetHashSet<u32> = det_set();
    for instr in &ins {
        let Some(p) = spv_result_pos(instr.op) else {
            continue;
        };
        if p >= instr.words.len() {
            return Err(format!("spirv: opcode {} lacks its result", instr.op));
        }
        let id = instr.words[p];
        if id == 0 || id >= bound || !defined.insert(id) {
            return Err(format!(
                "spirv: result id {id} is out of bounds or defined twice"
            ));
        }
    }
    let mut seen: DetHashSet<u32> = det_set();
    let mut in_fn = false;
    for instr in &ins {
        if instr.op == SPV_OP_FUNCTION {
            in_fn = true;
        }
        let p = spv_result_pos(instr.op);
        if in_fn && p == Some(1) && instr.op != SPV_OP_FUNCTION {
            let last_idx = instr.words.len().saturating_sub(1);
            for (idx, &x) in instr.words.iter().enumerate().skip(2) {
                if instr.op == SPV_OP_COMPOSITE_EXTRACT && idx == last_idx {
                    continue;
                }
                if !seen.contains(&x) {
                    return Err(format!("spirv: id {x} used before its definition"));
                }
            }
        }
        if let Some(pos) = p {
            seen.insert(instr.words[pos]);
        }
    }
    Ok(())
}

fn validate_spirv(module: &[u8]) -> Result<ExternalResult, String> {
    validate_spirv_structural(module)?;
    let (ext, _) = run_external(
        "spirv-val",
        "kernel.spv",
        module,
        &["--target-env", "vulkan1.1"],
    )?;
    Ok(ext)
}

fn run_spirv(module: &[u8], input: &[i32], gid: u32) -> Result<i32, String> {
    let (ins, _) = decode_spirv(module)?;
    let mut val: DetHashMap<u32, i64> = det_map();
    let mut in_buf = 0u32;
    let mut out_buf = 0u32;
    let mut gid_var = 0u32;
    let mut out = 0i32;
    let mut stored = false;

    for instr in &ins {
        let w = &instr.words;
        match instr.op {
            SPV_OP_CONSTANT => {
                val.insert(w[1], i64::from(w[2] as i32));
            }
            SPV_OP_VARIABLE => match w[2] {
                SPV_STORAGE_INPUT => gid_var = w[1],
                SPV_STORAGE_BUFFER => {
                    if in_buf == 0 {
                        in_buf = w[1];
                    } else {
                        out_buf = w[1];
                    }
                }
                _ => {}
            },
            SPV_OP_LOAD => {
                if w[2] == gid_var {
                    val.insert(w[1], i64::from(gid));
                    continue;
                }
                let i = val.get(&w[2]).copied().unwrap_or(0);
                if i < 0 || (i as usize) >= input.len() {
                    return Err(format!("spirv: input index {i} out of bounds"));
                }
                val.insert(w[1], i64::from(input[i as usize]));
            }
            SPV_OP_COMPOSITE_EXTRACT => {
                val.insert(w[1], val.get(&w[2]).copied().unwrap_or(0));
            }
            SPV_OP_ACCESS_CHAIN => {
                let idx = val.get(&w[4]).copied().unwrap_or(0);
                if w[2] == in_buf {
                    val.insert(w[1], idx);
                } else if w[2] == out_buf {
                    val.insert(w[1], -1 - idx);
                }
            }
            SPV_OP_STORE => {
                out = val.get(&w[1]).copied().unwrap_or(0) as i32;
                stored = true;
            }
            SPV_OP_IADD => {
                let (a, b) = (val[&w[2]], val[&w[3]]);
                val.insert(w[1], i64::from((a.wrapping_add(b)) as i32));
            }
            SPV_OP_ISUB => {
                let (a, b) = (val[&w[2]], val[&w[3]]);
                val.insert(w[1], i64::from((a.wrapping_sub(b)) as i32));
            }
            SPV_OP_IMUL => {
                let (a, b) = (val[&w[2]], val[&w[3]]);
                val.insert(w[1], i64::from((a.wrapping_mul(b)) as i32));
            }
            SPV_OP_SDIV | SPV_OP_SREM => {
                let (a, d) = (val[&w[2]], val[&w[3]]);
                if d == 0 {
                    return Err("spirv: division by zero is undefined".to_string());
                }
                let res = if instr.op == SPV_OP_SDIV {
                    (a.wrapping_div(d)) as i32
                } else {
                    (a.wrapping_rem(d)) as i32
                };
                val.insert(w[1], i64::from(res));
            }
            SPV_OP_BITWISE_AND => {
                val.insert(w[1], i64::from((val[&w[2]] & val[&w[3]]) as i32));
            }
            SPV_OP_BITWISE_OR => {
                val.insert(w[1], i64::from((val[&w[2]] | val[&w[3]]) as i32));
            }
            SPV_OP_BITWISE_XOR => {
                val.insert(w[1], i64::from((val[&w[2]] ^ val[&w[3]]) as i32));
            }
            SPV_OP_IEQUAL => {
                val.insert(w[1], i64::from(val[&w[2]] == val[&w[3]]));
            }
            SPV_OP_INOT_EQUAL => {
                val.insert(w[1], i64::from(val[&w[2]] != val[&w[3]]));
            }
            SPV_OP_SLESS_THAN => {
                val.insert(w[1], i64::from(val[&w[2]] < val[&w[3]]));
            }
            SPV_OP_SLESS_THAN_EQUAL => {
                val.insert(w[1], i64::from(val[&w[2]] <= val[&w[3]]));
            }
            SPV_OP_SGREATER_THAN => {
                val.insert(w[1], i64::from(val[&w[2]] > val[&w[3]]));
            }
            SPV_OP_SGREATER_THAN_EQUAL => {
                val.insert(w[1], i64::from(val[&w[2]] >= val[&w[3]]));
            }
            SPV_OP_LOGICAL_AND => {
                val.insert(w[1], i64::from(val[&w[2]] != 0 && val[&w[3]] != 0));
            }
            SPV_OP_LOGICAL_OR => {
                val.insert(w[1], i64::from(val[&w[2]] != 0 || val[&w[3]] != 0));
            }
            SPV_OP_SELECT => {
                let res = if val[&w[2]] != 0 {
                    val[&w[3]]
                } else {
                    val[&w[4]]
                };
                val.insert(w[1], res);
            }
            _ => {}
        }
    }
    if !stored {
        return Err("spirv: the kernel stores no result".to_string());
    }
    Ok(out)
}

// --- Workgroup uniformity & barrier race analysis ---

struct WorkgroupUse {
    span: Span,
    non_uniform: bool,
}

struct Workgroup {
    decl: String,
    barriers: Vec<WorkgroupUse>,
    races: Vec<Span>,
    depth: usize,
}

struct UniformityAnalyzer {
    barriers: Vec<WorkgroupUse>,
    races: Vec<Span>,
    depth: usize,
    stored: bool,
}

impl UniformityAnalyzer {
    fn value(
        &mut self,
        t: &Term,
        env: &DetHashMap<String, bool>,
        div: bool,
        depth: usize,
    ) -> bool {
        self.depth = self.depth.max(depth);
        match t.kind {
            TermKind::Var => return env.get(&t.name).copied().unwrap_or(false),
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let x = self.value(&t.args[0], env, div, depth);
                let mut inner = env.clone();
                inner.insert(t.binds[0].name.clone(), x);
                return self.value(&t.args[1], &inner, div, depth);
            }
            TermKind::If if t.args.len() == 3 => {
                let c = self.value(&t.args[0], env, div, depth);
                let d = if c { depth + 1 } else { depth };
                let x = self.value(&t.args[1], env, div || c, d);
                let y = self.value(&t.args[2], env, div || c, d);
                return c || x || y;
            }
            TermKind::Perform => {
                let mut arg = false;
                for x in &t.args {
                    arg = self.value(x, env, div, depth) || arg;
                }
                let (eff, op) = operation_parts(&t.name);
                if base_name(eff) != "Gpu" {
                    return arg;
                }
                return match op {
                    "invocation" => true,
                    "uniform" => false,
                    "barrier" => {
                        self.barriers.push(WorkgroupUse {
                            span: t.span,
                            non_uniform: div,
                        });
                        self.stored = false;
                        false
                    }
                    "store" => {
                        self.stored = true;
                        false
                    }
                    "load" => {
                        if self.stored {
                            self.races.push(t.span);
                        }
                        true
                    }
                    _ => arg,
                };
            }
            _ => {}
        }
        let mut any = false;
        for x in &t.args {
            any = self.value(x, env, div, depth) || any;
        }
        for c in &t.cases {
            if let Some(body) = c.body.as_deref() {
                any = self.value(body, env, div, depth) || any;
            }
        }
        any
    }
}

fn shader_workgroups(v: &DomainView) -> Vec<Workgroup> {
    let mut out = Vec::new();
    for t in &v.traces {
        if !t.events.iter().any(|e| base_name(&e.effect) == "Gpu") {
            continue;
        }
        let Some(d) = v.decl(&t.decl) else {
            continue;
        };
        let Some(body) = d.body.as_deref() else {
            continue;
        };
        let mut a = UniformityAnalyzer {
            barriers: Vec::new(),
            races: Vec::new(),
            depth: 0,
            stored: false,
        };
        a.value(body, &det_map(), false, 0);
        out.push(Workgroup {
            decl: d.name.clone(),
            barriers: a.barriers,
            races: a.races,
            depth: a.depth,
        });
    }
    out
}

// --- Frame-typed geometry check ---

fn frame_of(mut t: Option<&Term>) -> String {
    while let Some(cur) = t {
        if matches!(cur.kind, TermKind::Computation | TermKind::Refine) && !cur.args.is_empty() {
            t = Some(&cur.args[0]);
        } else {
            if cur.kind == TermKind::Con
                && cur.args.len() == 1
                && (cur.name == "std::shader::Point" || cur.name == "std::shader::Dir")
            {
                return cur.args[0].to_string();
            }
            return String::new();
        }
    }
    String::new()
}

fn collect_pat_names(p: &Pattern, out: &mut Vec<String>) {
    if p.kind == PatternKind::Var {
        out.push(p.name.clone());
    }
    for a in &p.args {
        collect_pat_names(a, out);
    }
}

struct GeometryChecker<'a> {
    decl: &'a str,
    used: bool,
}

impl<'a> GeometryChecker<'a> {
    fn frames(&self, t: &Term, env: &DetHashMap<String, String>) -> String {
        if t.kind == TermKind::Var {
            return env.get(&t.name).cloned().unwrap_or_default();
        }
        for x in &t.args {
            let f = self.frames(x, env);
            if !f.is_empty() {
                return f;
            }
        }
        String::new()
    }

    fn term(&mut self, t: &Term, env: &DetHashMap<String, String>) -> Result<(), CoreDiagnostic> {
        if !frame_of(t.ty.as_deref()).is_empty() {
            self.used = true;
        }
        match t.kind {
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                self.term(&t.args[0], env)?;
                let mut inner = env.clone();
                let f = self.frames(&t.args[0], env);
                inner.insert(t.binds[0].name.clone(), f);
                return self.term(&t.args[1], &inner);
            }
            TermKind::Match if t.args.len() == 1 => {
                self.term(&t.args[0], env)?;
                let f = frame_of(t.args[0].ty.as_deref());
                for c in &t.cases {
                    let mut inner = env.clone();
                    let mut pnames = Vec::new();
                    if let Some(p) = &c.pattern {
                        collect_pat_names(p, &mut pnames);
                    }
                    if !f.is_empty() {
                        self.used = true;
                        for n in pnames {
                            inner.insert(n, f.clone());
                        }
                    } else {
                        for n in pnames {
                            inner.remove(&n);
                        }
                    }
                    if let Some(body) = c.body.as_deref() {
                        self.term(body, &inner)?;
                    }
                }
                return Ok(());
            }
            TermKind::App
                if !t.args.is_empty()
                    && t.args[0].kind == TermKind::Var
                    && (t.args[0].name == "std::shader::Pt"
                        || t.args[0].name == "std::shader::Dv") =>
            {
                self.used = true;
                let want = frame_of(t.ty.as_deref());
                for x in &t.args[1..] {
                    let f = self.frames(x, env);
                    if !f.is_empty() && f != want {
                        return Err(diagnostic(
                            SHADER_DIAG_CODE,
                            t.span,
                            format!(
                                "{}: a coordinate of frame {f} builds a value of frame {want}; only transform changes frames",
                                self.decl
                            ),
                        ));
                    }
                }
            }
            _ => {}
        }
        for x in &t.args {
            self.term(x, env)?;
        }
        for c in &t.cases {
            if let Some(body) = c.body.as_deref() {
                self.term(body, env)?;
            }
        }
        Ok(())
    }
}

// --- Kernel fusion ---

struct ShaderFusion {
    first: String,
    second: String,
    graph: Dfg,
    span: Span,
}

fn compose_dfg(a: &Dfg, b: &Dfg) -> Dfg {
    let mut nodes = a.nodes.clone();
    let mut remap = vec![0usize; b.nodes.len()];
    for (i, n) in b.nodes.iter().enumerate() {
        if n.kind == DfgKind::Param {
            remap[i] = a.result;
            continue;
        }
        let mut cloned = n.clone();
        cloned.args = n.args.iter().map(|&x| remap[x]).collect();
        remap[i] = nodes.len();
        nodes.push(cloned);
    }
    Dfg {
        decl: format!("{}_{}_fused", a.decl, b.decl),
        params: a.params.clone(),
        nodes,
        result: remap[b.result],
        span: a.span,
    }
}

fn shader_fusions(v: &DomainView) -> Result<Vec<ShaderFusion>, CoreDiagnostic> {
    let mut out = Vec::new();
    for t in &v.traces {
        for ev in &t.events {
            if base_name(&ev.effect) != "Shader" || ev.op != "fuse" {
                continue;
            }
            if ev.values.len() != 2
                || ev.values[0].kind != ValueKind::Global
                || ev.values[1].kind != ValueKind::Global
            {
                return Err(diagnostic(
                    SHADER_DIAG_CODE,
                    ev.span,
                    format!("{}: fuse takes two named kernels", t.decl),
                ));
            }
            let mut gs = Vec::with_capacity(2);
            for val in &ev.values {
                let d = v.decl(&val.name).ok_or_else(|| {
                    diagnostic(
                        SHADER_DIAG_CODE,
                        val.span,
                        format!("{}: unknown kernel {}", t.decl, val.name),
                    )
                })?;
                let g = Dfg::build(&v.data, d)?;
                if g.params.len() != 1 {
                    return Err(diagnostic(
                        SHADER_DIAG_CODE,
                        val.span,
                        format!("{}: a fused kernel takes one input", t.decl),
                    ));
                }
                gs.push(g);
            }
            let composed = compose_dfg(&gs[0], &gs[1]);
            out.push(ShaderFusion {
                first: gs[0].decl.clone(),
                second: gs[1].decl.clone(),
                graph: composed,
                span: ev.span,
            });
        }
    }
    Ok(out)
}

impl ShaderFusion {
    fn function(&self, first: &Decl, second: &Decl) -> Result<Decl, CoreDiagnostic> {
        let g = &self.graph;
        let param = first.params[0].clone();
        let result_ty = second
            .result
            .as_deref()
            .or(first.result.as_deref())
            .cloned()
            .unwrap_or_else(|| Term {
                kind: TermKind::Con,
                name: "Int".to_string(),
                span: self.span,
                ..Term::default()
            });
        let node_ref = |idx: usize| -> Term {
            let n = &g.nodes[idx];
            if n.kind == DfgKind::Param {
                Term {
                    kind: TermKind::Var,
                    name: param.name.clone(),
                    ty: param.ty.clone(),
                    span: n.span,
                    ..Term::default()
                }
            } else {
                Term {
                    kind: TermKind::Var,
                    name: format!("_n{idx}"),
                    ty: n.ty.clone().map(Box::new),
                    span: n.span,
                    ..Term::default()
                }
            }
        };
        let mut terms = Vec::with_capacity(g.nodes.len());
        for n in &g.nodes {
            let ty = n.ty.clone().map(Box::new);
            let term = match n.kind {
                DfgKind::Param => Term {
                    kind: TermKind::Var,
                    name: param.name.clone(),
                    ty: param.ty.clone(),
                    span: n.span,
                    ..Term::default()
                },
                DfgKind::Const => {
                    if is_bool_type(n.ty.as_ref()) {
                        Term {
                            kind: TermKind::Lit,
                            name: "bool".to_string(),
                            text: (n.value != 0).to_string(),
                            ty,
                            span: n.span,
                            ..Term::default()
                        }
                    } else {
                        Term {
                            kind: TermKind::Lit,
                            name: "int".to_string(),
                            text: n.value.to_string(),
                            value: n.value as u64,
                            ty,
                            span: n.span,
                            ..Term::default()
                        }
                    }
                }
                DfgKind::Prim => Term {
                    kind: TermKind::Prim,
                    name: n.op.clone(),
                    args: vec![node_ref(n.args[0]), node_ref(n.args[1])],
                    ty,
                    span: n.span,
                    ..Term::default()
                },
                DfgKind::Select => Term {
                    kind: TermKind::If,
                    args: vec![
                        node_ref(n.args[0]),
                        node_ref(n.args[1]),
                        node_ref(n.args[2]),
                    ],
                    ty,
                    span: n.span,
                    ..Term::default()
                },
                _ => {
                    return Err(diagnostic(
                        SHADER_DIAG_CODE,
                        n.span,
                        format!("{}: a {} node cannot be fused", g.decl, n.kind),
                    ));
                }
            };
            terms.push(term);
        }

        let mut body = if g.nodes[g.result].kind == DfgKind::Param {
            terms[g.result].clone()
        } else {
            node_ref(g.result)
        };
        for i in (0..g.nodes.len()).rev() {
            if g.nodes[i].kind == DfgKind::Param {
                continue;
            }
            let n = &g.nodes[i];
            body = Term {
                kind: TermKind::Let,
                binds: vec![Binding {
                    name: format!("_n{i}"),
                    mult: Mult::Unrestricted,
                    ty: n.ty.clone().map(Box::new),
                    span: n.span,
                    ..Binding::default()
                }],
                args: vec![terms[i].clone(), body],
                ty: Some(Box::new(result_ty.clone())),
                span: n.span,
                ..Term::default()
            };
        }

        Ok(Decl {
            kind: "fn".to_string(),
            name: g.decl.clone(),
            modifiers: vec!["total".to_string()],
            params: vec![param],
            result: Some(Box::new(result_ty)),
            body: Some(Box::new(body)),
            span: self.span,
            ..Decl::default()
        })
    }
}

// --- Shader Pass Implementations ---

fn shader_uniformity_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ws = shader_workgroups(v);
    if ws.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ws.len());
    for w in &ws {
        for b in &w.barriers {
            if b.non_uniform {
                return Err(diagnostic(
                    SHADER_DIAG_CODE,
                    b.span,
                    format!(
                        "{}: a barrier under control flow that diverges across invocations",
                        w.decl
                    ),
                )
                .into());
            }
        }
        record.push(cbor_map([
            ("decl", CborValue::Text(w.decl.clone())),
            ("result", cbor_map([("barriers", cbor_usize(w.barriers.len()))])),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn shader_barrier_sync_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ws = shader_workgroups(v);
    if ws.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ws.len());
    for w in &ws {
        if let Some(&span) = w.races.first() {
            return Err(diagnostic(
                SHADER_DIAG_CODE,
                span,
                format!(
                    "{}: this load reads shared memory stored since the last barrier",
                    w.decl
                ),
            )
            .into());
        }
        record.push(cbor_map([
            ("decl", CborValue::Text(w.decl.clone())),
            ("result", cbor_map([("race_free", CborValue::Bool(true))])),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn shader_warp_divergence_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ws = shader_workgroups(v);
    if ws.is_empty() {
        return Ok(None);
    }
    let mut fields = BTreeMap::new();
    let mut record = Vec::with_capacity(ws.len());
    for w in &ws {
        let val = serde_json::json!({ "grade": w.depth });
        record.push(cbor_map([
            ("decl", CborValue::Text(w.decl.clone())),
            ("result", json_to_cbor(&val)),
        ]));
        fields.insert(w.decl.clone(), val);
    }
    Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
}

fn shader_geometry_type_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let mut checked = 0usize;
    for d in &v.data.decls {
        if d.name.contains("::") {
            continue;
        }
        let Some(body) = d.body.as_deref() else {
            continue;
        };
        let mut g = GeometryChecker {
            decl: &d.name,
            used: false,
        };
        g.term(body, &det_map())?;
        if g.used {
            checked += 1;
        }
    }
    if checked == 0 {
        return Ok(None);
    }
    Ok(Some(DomainOutcome::checked(cbor_map([(
        "functions",
        cbor_usize(checked),
    )]))))
}

fn shader_ad_type_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let decls = v.attributed("differentiable");
    if decls.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(decls.len());
    for d in decls {
        let g = Dfg::build(&v.data, d)?;
        let mut active = vec![false; g.nodes.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            active[i] = match n.kind {
                DfgKind::Param => true,
                DfgKind::Select => active[n.args[1]] || active[n.args[2]],
                _ => n.args.iter().any(|&a| active[a]),
            };
        }
        let mut need = vec![false; g.nodes.len()];
        need[g.result] = true;
        let mut tangents = 0usize;
        for i in (0..g.nodes.len()).rev() {
            if !need[i] || !active[i] {
                continue;
            }
            let n = &g.nodes[i];
            match n.kind {
                DfgKind::Param => {}
                DfgKind::Select => {
                    need[n.args[1]] = true;
                    need[n.args[2]] = true;
                }
                DfgKind::Prim => {
                    let is_diff = matches!(
                        n.op.as_str(),
                        "+" | "-" | "*" | PRIM_ADD_WRAP | PRIM_SUB_WRAP | PRIM_MUL_WRAP
                    );
                    if !is_diff {
                        return Err(diagnostic(
                            SHADER_DIAG_CODE,
                            n.span,
                            format!(
                                "{}: {} is not differentiable, and the result depends on it through a parameter",
                                d.name, n.op
                            ),
                        )
                        .into());
                    }
                    for &a in &n.args {
                        need[a] = true;
                    }
                }
                _ => {
                    return Err(diagnostic(
                        SHADER_DIAG_CODE,
                        n.span,
                        format!("{}: a {} node ({}) has no derivative", d.name, n.kind, n.op),
                    )
                    .into());
                }
            }
            tangents += 1;
        }
        out.push(cbor_map([
            ("decl", CborValue::Text(d.name.clone())),
            ("tangent_nodes", cbor_usize(tangents)),
            ("parameters", cbor_usize(g.params.len())),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(out))))
}

fn shader_numeric_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = shader_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ks.len());
    for k in &ks {
        let iv = k.check()?;
        let r = iv[k.graph.result];
        record.push(cbor_map([
            ("decl", CborValue::Text(k.decl.clone())),
            (
                "result",
                cbor_map([
                    (
                        "result_range",
                        CborValue::Array(vec![cbor_i64(r.lo), cbor_i64(r.hi)]),
                    ),
                    ("lanes", CborValue::Uint(32)),
                ]),
            ),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn shader_backend_fuzz(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let ks = shader_kernels(v)?;
    if ks.is_empty() {
        return Ok(None);
    }
    let mut record = Vec::with_capacity(ks.len());
    for k in &ks {
        let module = k.emit_spirv()?;
        let ext = validate_spirv(&module).map_err(|e| {
            diagnostic(
                SHADER_DIAG_CODE,
                k.span,
                format!("{}: the SPIR-V module is invalid: {e}", k.decl),
            )
        })?;
        let n = k.fuzz(&module, 256, 35)?;
        record.push(cbor_map([
            ("decl", CborValue::Text(k.decl.clone())),
            (
                "result",
                cbor_map([("cases", cbor_usize(n)), ("external", ext.to_cbor())]),
            ),
        ]));
    }
    Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
}

fn shader_fusion_metamorphic(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
    let fs = shader_fusions(v)?;
    if fs.is_empty() {
        return Ok(None);
    }
    let mut out = (*v.data).clone();
    let mut record = Vec::with_capacity(fs.len());
    for f in &fs {
        let first = v.decl(&f.first).ok_or_else(|| {
            diagnostic(
                SHADER_DIAG_CODE,
                f.span,
                format!("unknown kernel {}", f.first),
            )
        })?;
        let second = v.decl(&f.second).ok_or_else(|| {
            diagnostic(
                SHADER_DIAG_CODE,
                f.span,
                format!("unknown kernel {}", f.second),
            )
        })?;
        let d = f.function(first, second)?;
        if out.decls.iter().any(|x| x.name == d.name) {
            return Err(diagnostic(
                SHADER_DIAG_CODE,
                f.span,
                format!("the fused kernel {} would redefine a declaration", d.name),
            )
            .into());
        }

        // Metamorphic equivalence check on 128 random 16-bit inputs.
        let mut ext = (*v.data).clone();
        ext.decls.push(d.clone());
        let ev_view = DomainView::from_module(ext);
        let mut ev = ev_view.evaluator();
        let empty = det_map();
        let int_t = Term {
            kind: TermKind::Con,
            name: "Int".to_string(),
            ..Term::default()
        };
        let mut rng = Rng::new(35, 3);
        let mut checked = 0usize;
        for _ in 0..128 {
            let n = (rng.range_u64(1 << 16) as i64) - (1 << 15);
            let x = Term {
                kind: TermKind::Lit,
                name: "int".to_string(),
                text: n.to_string(),
                value: n as u64,
                ty: Some(Box::new(int_t.clone())),
                ..Term::default()
            };
            let call_first = Term {
                kind: TermKind::App,
                args: vec![
                    Term {
                        kind: TermKind::Var,
                        name: f.first.clone(),
                        ..Term::default()
                    },
                    x.clone(),
                ],
                ty: Some(Box::new(int_t.clone())),
                ..Term::default()
            };
            let call_comp = Term {
                kind: TermKind::App,
                args: vec![
                    Term {
                        kind: TermKind::Var,
                        name: f.second.clone(),
                        ..Term::default()
                    },
                    call_first,
                ],
                ty: Some(Box::new(int_t.clone())),
                ..Term::default()
            };
            let Some(want) = ev.eval(&call_comp, &empty) else {
                continue;
            };
            let call_fused = Term {
                kind: TermKind::App,
                args: vec![
                    Term {
                        kind: TermKind::Var,
                        name: d.name.clone(),
                        ..Term::default()
                    },
                    x,
                ],
                ty: Some(Box::new(int_t.clone())),
                ..Term::default()
            };
            let got = ev.eval(&call_fused, &empty);
            if got.is_none_or(|g| g.int != want.int || g.bool_val != want.bool_val) {
                return Err(diagnostic(
                    SHADER_DIAG_CODE,
                    f.span,
                    format!(
                        "the fused kernel {} differs from {} ∘ {} on {n}",
                        d.name, f.second, f.first
                    ),
                )
                .into());
            }
            checked += 1;
        }
        if checked == 0 {
            return Err(diagnostic(
                SHADER_DIAG_CODE,
                f.span,
                format!("{} ∘ {} traps on every sampled input", f.second, f.first),
            )
            .into());
        }

        let name = d.name.clone();
        out.decls.push(d);
        record.push(cbor_map([
            ("decl", CborValue::Text(name)),
            (
                "result",
                cbor_map([
                    ("nodes", cbor_usize(f.graph.nodes.len())),
                    ("checked_inputs", cbor_usize(checked)),
                ]),
            ),
        ]));
    }
    Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
}

fn emit_spirv(v: &DomainView) -> Result<Vec<u8>, DomainError> {
    let ks = shader_kernels(v)?;
    require_single("spirv", "@[shader] kernel", ks.len())?;
    let module = ks[0].emit_spirv()?;
    validate_spirv(&module).map_err(DomainError::Message)?;
    ks[0].fuzz(&module, 256, 35)?;
    Ok(module)
}
