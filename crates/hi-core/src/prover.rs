//! Arithmetic v4 CBOR certificate producer for HILANG.
//!
//! Produces self-contained, canonical-CBOR refutation certificates replayed in exact
//! arbitrary-precision arithmetic by `hi_kernel::cert_replay::verify_certificate`.
//!
//! Capabilities:
//! - Rational Farkas refutations (`DecisionMode::Rational` / `linarith`)
//! - Integer-complete cuts + splits (`DecisionMode::Integer` / `omega`) via fast
//!   dense `hi_presburger::FmSmall` (native `i128`) + exact `dashu_int::IBig` fallback
//!   and `hi_presburger::Problem::satisfiable` / `solve_model`
//! - Lazy DPLL disjunction splitting with backjumping (`uses_case`)
//! - Model-based theory combination for uninterpreted functions (`MAX_CONGRUENCES = 256`)
//! - Nonlinear product lemmas (`u·v ≥ 0`, `u·u ≥ 0`, `MAX_LEMMA_PROBES = 64`,
//!   plus relational bounding rows)
//! - E-matching quantifier instantiation (`GROUND_ROUNDS = 3`), literal range expansion
//!   (`≤ 64`), and counterexample-guided instantiation (`DecisionMode::Cegis`,
//!   `MAX_CEGIS_ROUNDS = 8`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use dashmap::DashMap;
use dashu_int::ops::{DivRemEuclid, Gcd, UnsignedAbs};
use dashu_int::{IBig, UBig};
use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{Certificate, CompOp, Formula, KernelError, LinExpr, LogicOp, format_int};
use hi_kernel::cert_replay::{
    CERT_CHECKER, CERT_SOLVER, CERT_VERSION, MAX_CONGRUENCES, MAX_GROUND_INSTANCES,
    MAX_QUANTIFIER_INSTANCES, MAX_TREE_NODES, cert_env_digest, replay_certificate,
};
use hi_kernel::formula::{
    FLOAT_ORD, atom_diff, atom_f, cert_term, conj, disj, float_facts, formula_atoms, formula_key,
    formula_value, is_const_lin, lin_atom, lin_const, lin_sub, monomial_factors, mul_lin,
    negate_formula, negate_lin, parse_formula, parse_lin_text, range_facts, single_atom,
    skolem_name, split_app, subst_formula,
};
use hi_presburger::{
    Constraint, FmBoundsOutcome, FmLoadOutcome, FmOutcome, FmSmall, Problem, RowId, RowOrigin,
};

use crate::smtlib::{
    ExternalVerdict, SolverMode, decide_with_solver_mode, select_core_hyps,
};

const MAX_SPLIT_DEPTH: usize = 24;
const INT_ROW_BUDGET: usize = 2048;
const REFINEMENT_ROW_BUDGET: usize = 2048;
const MAX_LEMMA_PROBES: usize = 64;
const MAX_RELATIONAL_BOUNDS: usize = 4;
const MAX_CEGIS_ROUNDS: usize = 8;
const MAX_CEGIS_TERMS: usize = 8;
const GROUND_ROUNDS: usize = 3;
const MODERATE_LIMIT: i64 = 1i64 << 40;
const MAX_RANGE_NODES: usize = 64;
const FRESH_GAP: i64 = 1i64 << 20;

/// Selects the arithmetic decision procedure level (mapped directly to tactics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecisionMode {
    /// Rational Farkas refutations (`linarith`).
    Rational = 0,
    /// Linear integer arithmetic with CG cuts, splits, and Omega (`omega`).
    Integer = 1,
    /// Full automatic prover: `Integer` + E-matching + congruence + product lemmas.
    Full = 2,
    /// `Full` + counterexample-guided quantifier instantiation (`cegis`).
    Cegis = 3,
}

/// Configuration for a single certificate search.
pub struct ProveOpts<'a> {
    pub mode: DecisionMode,
    pub budget: Option<&'a mut i64>,
}

impl<'a> ProveOpts<'a> {
    pub fn full() -> Self {
        Self {
            mode: DecisionMode::Full,
            budget: None,
        }
    }

    pub fn with_mode(mode: DecisionMode) -> Self {
        Self { mode, budget: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchErrKind {
    Budget,
    Other,
}

#[derive(Debug, Clone)]
struct SearchErr {
    kind: SearchErrKind,
    err: KernelError,
}

impl SearchErr {
    fn budget() -> Self {
        Self {
            kind: SearchErrKind::Budget,
            err: KernelError::msg("proof budget exhausted"),
        }
    }

    fn other(e: KernelError) -> Self {
        Self {
            kind: SearchErrKind::Other,
            err: e,
        }
    }

    fn msg(s: impl Into<String>) -> Self {
        Self::other(KernelError::msg(s))
    }

    fn is_budget(&self) -> bool {
        self.kind == SearchErrKind::Budget
    }
}

impl From<KernelError> for SearchErr {
    fn from(e: KernelError) -> Self {
        Self::other(e)
    }
}

// ---------------------------------------------------------------------------
// Exact Big-Integer Linear Rows (Σ c_i·a_i + c ≤ 0)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct IRow {
    coef: BTreeMap<String, IBig>,
    c: IBig,
    from: Vec<(usize, i64)>, // indices into a local derivation pool when emitted
    key_cache: String,
}

impl IRow {
    fn new(coef: BTreeMap<String, IBig>, c: IBig) -> Self {
        let key_cache = compute_row_key(&coef, &c);
        Self {
            coef,
            c,
            from: Vec::new(),
            key_cache,
        }
    }

    fn from_lin(l: &LinExpr) -> Self {
        let mut coef = BTreeMap::new();
        for (k, &v) in &l.coeff {
            if v != 0 {
                coef.insert(k.clone(), IBig::from(v));
            }
        }
        Self::new(coef, IBig::from(l.const_val))
    }

    fn contradiction(&self) -> bool {
        self.coef.is_empty() && self.c > IBig::ZERO
    }

    fn negated(&self) -> Self {
        let coef = self.coef.iter().map(|(k, v)| (k.clone(), -v)).collect();
        Self::new(coef, -&self.c)
    }

    fn key(&self) -> &str {
        &self.key_cache
    }

    fn tighten_cloned(&self) -> (Self, bool) {
        let mut coef = self.coef.clone();
        let mut c = self.c.clone();
        let changed = tighten_big(&mut coef, &mut c);
        (Self::new(coef, c), changed)
    }
}

fn compute_row_key(coef: &BTreeMap<String, IBig>, c: &IBig) -> String {
    let mut s = String::new();
    for (k, v) in coef {
        s.push_str(&v.to_string());
        s.push('*');
        s.push_str(k);
        s.push(' ');
    }
    s.push_str(&c.to_string());
    s
}

fn tighten_big(coef: &mut BTreeMap<String, IBig>, c: &mut IBig) -> bool {
    let mut g = UBig::ZERO;
    for v in coef.values() {
        g = g.gcd(v.unsigned_abs());
    }
    if g == UBig::ZERO || g == UBig::ONE {
        return false;
    }
    let g_big = IBig::from(g);
    for v in coef.values_mut() {
        *v = &*v / &g_big;
    }
    let (q, rem) = (&*c).div_rem_euclid(&g_big);
    *c = if rem == UBig::ZERO { q } else { q + IBig::ONE };
    true
}

fn atom_rows(f: &Formula) -> Result<Vec<IRow>, KernelError> {
    let l = f
        .left
        .as_ref()
        .ok_or_else(|| KernelError::msg("malformed atom"))?;
    let r = f
        .right
        .as_ref()
        .ok_or_else(|| KernelError::msg("malformed atom"))?;
    let mut coef = BTreeMap::new();
    for (k, &v) in &l.coeff {
        if v != 0 {
            coef.insert(k.clone(), IBig::from(v));
        }
    }
    for (k, &v) in &r.coeff {
        if v == 0 {
            continue;
        }
        let next = match coef.remove(k) {
            Some(cur) => cur - IBig::from(v),
            None => -IBig::from(v),
        };
        if next != IBig::ZERO {
            coef.insert(k.clone(), next);
        }
    }
    let c = IBig::from(l.const_val) - IBig::from(r.const_val);
    let d = IRow::new(coef, c);
    match f.comp {
        CompOp::Le => Ok(vec![d]),
        CompOp::Lt => Ok(vec![IRow::new(d.coef, d.c + IBig::ONE)]),
        CompOp::Ge => Ok(vec![d.negated()]),
        CompOp::Gt => {
            let neg = d.negated();
            Ok(vec![IRow::new(neg.coef, neg.c + IBig::ONE)])
        }
        CompOp::Eq => {
            let neg = d.negated();
            Ok(vec![d, neg])
        }
        CompOp::Ne => Err(KernelError::msg("unexpected disequality in atom_rows")),
    }
}

fn clamped_rows(rows: &[IRow]) -> (Vec<LinExpr>, bool) {
    let mut exact = true;
    let mut clamp = |v: &IBig| -> i64 {
        if let Ok(n) = i64::try_from(v) {
            n
        } else {
            exact = false;
            if *v > IBig::ZERO { i64::MAX } else { -i64::MAX }
        }
    };
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let mut coeff = BTreeMap::new();
        for (k, v) in &r.coef {
            let cv = clamp(v);
            if cv != 0 {
                coeff.insert(k.clone(), cv);
            }
        }
        out.push(LinExpr {
            const_val: clamp(&r.c),
            coeff,
            terms: Vec::new(),
        });
    }
    (out, exact)
}

fn small_rows(rows: &[IRow]) -> Option<Vec<LinExpr>> {
    let (out, exact) = clamped_rows(rows);
    if exact { Some(out) } else { None }
}

fn has_monomial(rows: &[LinExpr]) -> bool {
    rows.iter()
        .any(|r| r.coeff.keys().any(|k| monomial_factors(k).len() > 1))
}

fn moderate_indices(rows: &[LinExpr]) -> Vec<usize> {
    let small = |v: i64| v > -MODERATE_LIMIT && v < MODERATE_LIMIT;
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if small(r.const_val) && r.coeff.values().all(|&c| small(c)) {
            out.push(i);
        }
    }
    out
}

fn moderate_rows(rows: &[LinExpr]) -> Vec<LinExpr> {
    moderate_indices(rows)
        .into_iter()
        .map(|i| rows[i].clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Pugh Omega Test Bridge (`hi_presburger::Problem`)
// ---------------------------------------------------------------------------

fn build_omega_problem(rows: &[LinExpr]) -> Result<(Problem, Vec<String>), ()> {
    let mut names = Vec::new();
    let mut ids: DetHashMap<&str, usize> = det_map();
    for r in rows {
        for k in r.coeff.keys() {
            if !ids.contains_key(k.as_str()) {
                let id = names.len();
                ids.insert(k.as_str(), id);
                names.push(k.clone());
            }
        }
    }
    let mut prob = Problem::new(names.len());
    for r in rows {
        let mut coef = hi_base::SmallVec::<[i64; 8]>::from_elem(0, names.len());
        // Σ c·x + c₀ ≤ 0  ⇔  −Σ c·x − c₀ ≥ 0
        for (k, &c) in &r.coeff {
            if c == 0 {
                continue;
            }
            if c == i64::MIN {
                return Err(());
            }
            coef[ids[k.as_str()]] = -c;
        }
        if r.const_val == i64::MIN {
            return Err(());
        }
        prob.cons.push(Constraint::ge(coef, -r.const_val));
    }
    Ok((prob, names))
}

fn omega_satisfiable(rows: &[LinExpr]) -> Result<bool, ()> {
    let (prob, _) = build_omega_problem(rows)?;
    prob.satisfiable().map_err(|_| ())
}

fn omega_model(rows: &[LinExpr]) -> Option<DetHashMap<String, i64>> {
    let (prob, names) = build_omega_problem(rows).ok()?;
    if let Ok(Some(vals)) = prob.solve_model() {
        let mut m = det_map();
        for (name, val) in names.into_iter().zip(vals) {
            m.insert(name, val);
        }
        return Some(m);
    }
    // Fallback to iterative bound projection if solve_model hit overflow.
    omega_model_fallback(rows)
}

fn omega_model_fallback(rows: &[LinExpr]) -> Option<DetHashMap<String, i64>> {
    let mut names_set = det_set();
    for r in rows {
        for k in r.coeff.keys() {
            names_set.insert(k.clone());
        }
    }
    let mut names: Vec<String> = names_set.into_iter().collect();
    names.sort_unstable();
    let mut cur = rows.to_vec();
    let mut model = det_map();
    for x in names {
        let bigs: Vec<IRow> = cur.iter().map(IRow::from_lin).collect();
        let (lo, hi, contra) = project_bounds_big(&bigs, &x);
        if contra.is_some() {
            return None;
        }
        let mut start_big = IBig::ZERO;
        if let Some(ref l) = lo
            && start_big < *l
        {
            start_big = l.clone();
        }
        if let Some(ref h) = hi
            && start_big > *h
        {
            start_big = h.clone();
        }
        let start = i64::try_from(&start_big).ok()?;
        let mut found = false;
        for i in 0..(2 * MAX_QUANTIFIER_INSTANCES) {
            let mut off = (i + 1) / 2;
            if i % 2 == 0 {
                off = -off;
            }
            let Some(v) = start.checked_add(off) else {
                continue;
            };
            if v == i64::MIN {
                continue;
            }
            let vb = IBig::from(v);
            if lo.as_ref().is_some_and(|l| vb < *l) || hi.as_ref().is_some_and(|h| vb > *h) {
                continue;
            }
            let mut test = cur.clone();
            let mut c1 = BTreeMap::new();
            c1.insert(x.clone(), 1);
            let mut c2 = BTreeMap::new();
            c2.insert(x.clone(), -1);
            test.push(LinExpr {
                const_val: -v,
                coeff: c1,
                terms: Vec::new(),
            });
            test.push(LinExpr {
                const_val: v,
                coeff: c2,
                terms: Vec::new(),
            });
            if omega_satisfiable(&test).unwrap_or(false) {
                cur = test;
                model.insert(x.clone(), v);
                found = true;
                break;
            }
        }
        if !found {
            return None;
        }
    }
    Some(model)
}

// ---------------------------------------------------------------------------
// Fast Rational Farkas Refutation (Fourier–Motzkin over ℚ, no CG tightening)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FmTerm {
    index: usize,
    weight: i64,
}

#[derive(Clone, Copy)]
struct FmRow {
    constant: i64,
    start: usize,
    split: usize,
    end: usize,
}

#[derive(Default)]
struct FmRational {
    terms: Vec<FmTerm>,
    rows: Vec<FmRow>,
    positive: Vec<FmRow>,
    negative: Vec<FmRow>,
    names: Vec<String>,
    ids: DetHashMap<String, usize>,
    order: Vec<usize>,
}

thread_local! {
    static FM_RATIONAL: RefCell<FmRational> = RefCell::new(FmRational::default());
    static FM_SMALL: RefCell<FmSmall> = RefCell::new(FmSmall::new());
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.saturating_abs();
    b = b.saturating_abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn add_scaled(sum: i64, x: i64, scale: i64) -> Option<i64> {
    let prod = if scale == 1 {
        x
    } else {
        x.checked_mul(scale)?
    };
    sum.checked_add(prod)
}

fn append_fm_terms(
    out: &mut Vec<FmTerm>,
    a_start: usize,
    a_end: usize,
    k: i64,
    b_start: usize,
    b_end: usize,
    m: i64,
) -> bool {
    let mut ai = a_start;
    let mut bi = b_start;
    while ai < a_end || bi < b_end {
        let (index, weight) = if bi == b_end || (ai < a_end && out[ai].index < out[bi].index) {
            let t = out[ai];
            ai += 1;
            let Some(w) = add_scaled(0, t.weight, k) else {
                return false;
            };
            (t.index, w)
        } else if ai == a_end || out[bi].index < out[ai].index {
            let t = out[bi];
            bi += 1;
            let Some(w) = add_scaled(0, t.weight, m) else {
                return false;
            };
            (t.index, w)
        } else {
            let ta = out[ai];
            let tb = out[bi];
            ai += 1;
            bi += 1;
            let Some(w0) = add_scaled(0, ta.weight, k) else {
                return false;
            };
            let Some(w) = add_scaled(w0, tb.weight, m) else {
                return false;
            };
            (ta.index, w)
        };
        if weight != 0 {
            out.push(FmTerm { index, weight });
        }
    }
    true
}

impl FmRational {
    fn combine(&mut self, a: FmRow, k: i64, b: FmRow, m: i64) -> Option<FmRow> {
        let c0 = add_scaled(0, a.constant, k)?;
        let mut constant = add_scaled(c0, b.constant, m)?;
        let start = self.terms.len();
        if !append_fm_terms(&mut self.terms, a.start, a.split, k, b.start, b.split, m) {
            return None;
        }
        let split = self.terms.len();
        if !append_fm_terms(&mut self.terms, a.split, a.end, k, b.split, b.end, m) {
            return None;
        }
        let end = self.terms.len();
        let mut g = constant.checked_abs()?;
        for t in &self.terms[start..end] {
            if g == 1 {
                break;
            }
            g = gcd_i64(g, t.weight.checked_abs()?);
        }
        if g > 1 {
            constant /= g;
            for t in &mut self.terms[start..end] {
                t.weight /= g;
            }
        }
        Some(FmRow {
            constant,
            start,
            split,
            end,
        })
    }

    fn start_case(&mut self, inputs: &[LinExpr]) -> Option<Vec<FmTerm>> {
        self.terms.clear();
        self.rows.clear();
        self.names.clear();
        self.ids.clear();

        for (i, inp) in inputs.iter().enumerate() {
            let start = self.terms.len();
            for (name, &c) in &inp.coeff {
                if c == 0 {
                    continue;
                }
                let id = if let Some(&existing) = self.ids.get(name) {
                    existing
                } else {
                    let id = self.names.len();
                    self.ids.insert(name.clone(), id);
                    self.names.push(name.clone());
                    id
                };
                self.terms.push(FmTerm {
                    index: id,
                    weight: c,
                });
            }
            let split = self.terms.len();
            self.terms.push(FmTerm {
                index: i,
                weight: 1,
            });
            if start == split && inp.const_val > 0 {
                return Some(self.terms[split..].to_vec());
            }
            self.rows.push(FmRow {
                constant: inp.const_val,
                start,
                split,
                end: split + 1,
            });
        }

        self.names.sort_unstable();
        self.order.resize(self.names.len(), 0);
        for (i, name) in self.names.iter().enumerate() {
            self.order[self.ids[name]] = i;
        }
        for r in &self.rows {
            let coeff = &mut self.terms[r.start..r.split];
            for t in coeff.iter_mut() {
                t.index = self.order[t.index];
            }
            coeff.sort_unstable_by_key(|t| t.index);
        }
        None
    }

    fn compact(&mut self) {
        let mut off = 0usize;
        for r in &mut self.rows {
            let delta = r.start - off;
            if delta != 0 {
                self.terms.copy_within(r.start..r.end, off);
                r.start -= delta;
                r.split -= delta;
                r.end -= delta;
            }
            off = r.end;
        }
        self.terms.truncate(off);
    }

    fn refute(&mut self, inputs: &[LinExpr], budget: usize) -> Option<Vec<FmTerm>> {
        if let Some(w) = self.start_case(inputs) {
            return Some(w);
        }
        let mut dead = 0usize;
        let num_pivots = self.names.len();
        for pivot in 0..num_pivots {
            self.positive.clear();
            self.negative.clear();
            let mut keep_len = 0usize;
            for i in 0..self.rows.len() {
                let r = self.rows[i];
                if r.start == r.split || self.terms[r.start].index != pivot {
                    self.rows[keep_len] = r;
                    keep_len += 1;
                    continue;
                }
                dead += r.end - r.start;
                if self.terms[r.start].weight > 0 {
                    self.positive.push(r);
                } else {
                    self.negative.push(r);
                }
            }
            self.rows.truncate(keep_len);
            for pi in 0..self.positive.len() {
                let p = self.positive[pi];
                let m = self.terms[p.start].weight;
                for ni in 0..self.negative.len() {
                    let n = self.negative[ni];
                    let neg_w = self.terms[n.start].weight.checked_neg()?;
                    let r = self.combine(p, neg_w, n, m)?;
                    if r.start == r.split && r.constant > 0 {
                        return Some(self.terms[r.split..r.end].to_vec());
                    }
                    self.rows.push(r);
                    if self.rows.len() > budget {
                        return None;
                    }
                }
            }
            if dead >= 256 && dead >= self.terms.len() / 2 {
                self.compact();
                dead = 0;
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Refutation Cases & Proof Trees
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Pending {
    alts: Vec<Formula>,
    key: String,
}

impl Pending {
    fn new(alts: Vec<Formula>) -> Self {
        let key = alts
            .iter()
            .map(formula_key)
            .collect::<Vec<_>>()
            .join("|");
        Self { alts, key }
    }
}

#[derive(Debug, Clone, Default)]
struct RState {
    rows: Vec<IRow>,
    pend: Vec<Pending>,
}

impl RState {
    fn from_formulas(fs: &[Formula]) -> Result<Self, KernelError> {
        let mut s = Self::default();
        for f in fs {
            s.assume_in_place(f)?;
        }
        Ok(s)
    }

    fn with_row(&self, r: IRow) -> Self {
        let mut next = self.clone();
        next.rows.push(r);
        next
    }

    fn assume_in_place(&mut self, f: &Formula) -> Result<(), KernelError> {
        match f.kind {
            LogicOp::True => Ok(()),
            LogicOp::False => {
                self.rows.push(IRow::new(BTreeMap::new(), IBig::ONE));
                Ok(())
            }
            LogicOp::Not if f.args.len() == 1 => {
                let neg = negate_formula(&f.args[0]);
                self.assume_in_place(&neg)
            }
            LogicOp::Atom => {
                if f.comp == CompOp::Ne {
                    let l = f
                        .left
                        .as_ref()
                        .ok_or_else(|| KernelError::msg("malformed atom"))?;
                    let r = f
                        .right
                        .as_ref()
                        .ok_or_else(|| KernelError::msg("malformed atom"))?;
                    self.pend.push(Pending::new(vec![
                        atom_f(l.clone(), CompOp::Lt, r.clone()),
                        atom_f(l.clone(), CompOp::Gt, r.clone()),
                    ]));
                    return Ok(());
                }
                self.rows.extend(atom_rows(f)?);
                Ok(())
            }
            LogicOp::And => {
                for a in &f.args {
                    self.assume_in_place(a)?;
                }
                Ok(())
            }
            LogicOp::Or => match f.args.len() {
                0 => self.assume_in_place(&Formula::false_f()),
                1 => self.assume_in_place(&f.args[0]),
                _ => {
                    self.pend.push(Pending::new(f.args.clone()));
                    Ok(())
                }
            },
            _ => Err(KernelError::msg(format!(
                "{f} is not a quantifier-free formula"
            ))),
        }
    }

    fn assume(&self, f: &Formula) -> Result<Self, KernelError> {
        let mut next = self.clone();
        next.assume_in_place(f)?;
        Ok(next)
    }

    fn case_of(&self, d: usize, j: usize) -> Result<Self, KernelError> {
        let alt = self.pend[d].alts[j].clone();
        let mut next_pend = Vec::with_capacity(self.pend.len() - 1);
        next_pend.extend_from_slice(&self.pend[..d]);
        next_pend.extend_from_slice(&self.pend[d + 1..]);
        let mut next = Self {
            rows: self.rows.clone(),
            pend: next_pend,
        };
        next.assume_in_place(&alt)?;
        Ok(next)
    }
}

#[derive(Debug, Clone)]
enum PTree {
    Farkas {
        pairs: Vec<(String, i64)>, // (row_key, weight)
    },
    Cut {
        pairs: Vec<(String, i64)>,
        row: IRow,
        child: Box<PTree>,
    },
    Split {
        split: LinExpr,
        row: IRow,
        alt: IRow,
        left: Box<PTree>,
        right: Box<PTree>,
    },
    Case {
        pend_key: String,
        kids: Vec<PTree>,
    },
}

fn farkas_tree(rows: &[IRow]) -> Option<PTree> {
    let small = small_rows(rows)?;
    let witness = FM_RATIONAL.with(|cell| {
        let mut w = cell.borrow_mut();
        w.refute(&small, REFINEMENT_ROW_BUDGET)
    })?;
    let pairs = witness
        .into_iter()
        .map(|t| (rows[t.index].key().to_string(), t.weight))
        .collect();
    Some(PTree::Farkas { pairs })
}

fn uses_case(t: &PTree, s: &RState, c: &RState) -> bool {
    let mut have = det_set();
    for r in &s.rows {
        have.insert(r.key());
    }
    let mut added = det_set();
    for r in &c.rows[s.rows.len()..] {
        if !have.contains(r.key()) {
            added.insert(r.key());
        }
    }
    let mut open = det_set();
    for e in &s.pend {
        open.insert(e.key.as_str());
    }
    let mut added_pend = det_set();
    for e in &c.pend {
        if !open.contains(e.key.as_str()) {
            added_pend.insert(e.key.as_str());
        }
    }
    if added.is_empty() && added_pend.is_empty() {
        return false;
    }

    fn walk(t: &PTree, added: &DetHashSet<&str>, added_pend: &DetHashSet<&str>) -> bool {
        match t {
            PTree::Farkas { pairs } => pairs.iter().any(|(k, _)| added.contains(k.as_str())),
            PTree::Cut { pairs, child, .. } => {
                pairs.iter().any(|(k, _)| added.contains(k.as_str()))
                    || walk(child, added, added_pend)
            }
            PTree::Split { left, right, .. } => {
                walk(left, added, added_pend) || walk(right, added, added_pend)
            }
            PTree::Case { pend_key, kids } => {
                added_pend.contains(pend_key.as_str())
                    || kids.iter().any(|k| walk(k, added, added_pend))
            }
        }
    }

    walk(t, &added, &added_pend)
}

// ---------------------------------------------------------------------------
// Fast Dense FmSmall Bridge & IBig Fallback
// ---------------------------------------------------------------------------

fn collect_sorted_vars(base: &[IRow]) -> (Vec<String>, DetHashMap<String, usize>) {
    let mut set = det_set();
    for r in base {
        for k in r.coef.keys() {
            set.insert(k.clone());
        }
    }
    let mut names: Vec<String> = set.into_iter().collect();
    names.sort_unstable();
    let mut idx = det_map();
    for (i, n) in names.iter().enumerate() {
        idx.insert(n.clone(), i);
    }
    (names, idx)
}

fn load_into_fm_small(
    fm: &mut FmSmall,
    base: &[IRow],
    names: &[String],
    idx: &DetHashMap<String, usize>,
) -> FmLoadOutcome {
    fm.load_sparse_big(
        names.len(),
        base.iter().map(|r| {
            (
                r.coef.iter().map(|(k, v)| (idx[k], v)),
                &r.c,
            )
        }),
    )
}

fn irow_from_fm_small(fm: &FmSmall, id: RowId, names: &[String]) -> IRow {
    let mut coef = BTreeMap::new();
    for (i, &c) in fm.row_coefs(id).iter().enumerate() {
        if c != 0 {
            coef.insert(names[i].clone(), IBig::from(c));
        }
    }
    IRow::new(coef, IBig::from(fm.row_const(id)))
}

fn emit_tree_from_fm_small(fm: &FmSmall, base: &[IRow], names: &[String], contra: RowId) -> PTree {
    let mut order: Vec<RowId> = Vec::new();
    let mut visited = det_set();

    fn visit(fm: &FmSmall, id: RowId, visited: &mut DetHashSet<u32>, order: &mut Vec<RowId>) {
        if !visited.insert(id.0) {
            return;
        }
        match fm.row_origin(id) {
            RowOrigin::Base { tightened: false, .. } => return,
            RowOrigin::Base { tightened: true, .. } => {}
            RowOrigin::Combined { parents, .. } => {
                visit(fm, parents[0], visited, order);
                visit(fm, parents[1], visited, order);
            }
        }
        order.push(id);
    }

    visit(fm, contra, &mut visited, &mut order);

    let key_of = |id: RowId| -> String {
        match fm.row_origin(id) {
            RowOrigin::Base {
                base_idx,
                tightened: false,
            } => base[base_idx].key().to_string(),
            _ => irow_from_fm_small(fm, id, names).key().to_string(),
        }
    };

    let mut node = PTree::Farkas {
        pairs: vec![(key_of(contra), 1)],
    };
    for &id in order.iter().rev() {
        let row = irow_from_fm_small(fm, id, names);
        let pairs = match fm.row_origin(id) {
            RowOrigin::Base {
                base_idx,
                tightened: true,
            } => vec![(base[base_idx].key().to_string(), 1)],
            RowOrigin::Combined {
                parents, weights, ..
            } => vec![
                (key_of(parents[0]), weights[0]),
                (key_of(parents[1]), weights[1]),
            ],
            RowOrigin::Base {
                tightened: false, ..
            } => continue,
        };
        node = PTree::Cut {
            pairs,
            row,
            child: Box::new(node),
        };
    }
    node
}

fn fm_tightened_tree(base: &[IRow]) -> Option<PTree> {
    let (names, idx) = collect_sorted_vars(base);
    let fast = FM_SMALL.with(|cell| {
        let mut fm = cell.borrow_mut();
        match load_into_fm_small(&mut fm, base, &names, &idx) {
            FmLoadOutcome::Contradiction(id) => {
                Some(Some(emit_tree_from_fm_small(&fm, base, &names, id)))
            }
            FmLoadOutcome::Loaded => match fm.eliminate(None) {
                FmOutcome::Contradiction(id) => {
                    Some(Some(emit_tree_from_fm_small(&fm, base, &names, id)))
                }
                FmOutcome::Done => Some(None),
                FmOutcome::Overflow | FmOutcome::BudgetExceeded => None,
            },
            FmLoadOutcome::Overflow | FmLoadOutcome::ArityMismatch { .. } => None,
        }
    });
    if let Some(res) = fast {
        return res;
    }
    let (pool, active, contra) = fm_project_big(base, None);
    let _ = active;
    contra.map(|cid| emit_tree_from_pool(base, &pool, cid))
}

fn fm_project_big(base: &[IRow], keep: Option<&str>) -> (Vec<IRow>, Vec<usize>, Option<usize>) {
    let mut pool: Vec<IRow> = base.to_vec();
    let mut rows: Vec<usize> = Vec::with_capacity(base.len());
    let mut seen: DetHashSet<String> = det_set();

    for (bi, r) in base.iter().enumerate() {
        let (cr, changed) = r.tighten_cloned();
        let id = if changed {
            let mut derived = cr;
            derived.from = vec![(bi, 1)];
            let id = pool.len();
            pool.push(derived);
            id
        } else {
            bi
        };
        if pool[id].contradiction() {
            return (pool, vec![id], Some(id));
        }
        if pool[id].coef.is_empty() {
            continue;
        }
        if seen.insert(pool[id].key().to_string()) {
            rows.push(id);
        }
    }

    loop {
        let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for &rid in &rows {
            for (k, v) in &pool[rid].coef {
                if keep == Some(k.as_str()) {
                    continue;
                }
                let e = counts.entry(k.clone()).or_insert((0, 0));
                if *v > IBig::ZERO {
                    e.0 += 1;
                } else {
                    e.1 += 1;
                }
            }
        }
        if counts.is_empty() {
            return (pool, rows, None);
        }
        let mut best_x = String::new();
        let mut best_prod = usize::MAX;
        for (k, (p, n)) in &counts {
            let prod = p * n;
            if prod < best_prod {
                best_prod = prod;
                best_x = k.clone();
            }
        }

        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut next = Vec::new();
        for &rid in &rows {
            match pool[rid].coef.get(&best_x) {
                None => next.push(rid),
                Some(v) if *v > IBig::ZERO => pos.push(rid),
                Some(_) => neg.push(rid),
            }
        }

        for &pid in &pos {
            for &nid in &neg {
                let a = pool[pid].coef[&best_x].clone();
                let b = -&pool[nid].coef[&best_x];
                let g = IBig::from(a.clone().unsigned_abs().gcd(b.clone().unsigned_abs()));
                let wa_big = &b / &g;
                let wb_big = &a / &g;
                let (Ok(wa), Ok(wb)) = (i64::try_from(&wa_big), i64::try_from(&wb_big)) else {
                    continue;
                };
                let mut combined = combine_rows_big(&pool[pid], wa, &pool[nid], wb);
                combined.from = vec![(pid, wa), (nid, wb)];
                let cid = pool.len();
                let is_contra = combined.contradiction();
                let is_empty = combined.coef.is_empty();
                let key = combined.key().to_string();
                pool.push(combined);
                if is_contra {
                    return (pool, vec![cid], Some(cid));
                }
                if is_empty {
                    continue;
                }
                if seen.insert(key) {
                    next.push(cid);
                }
                if next.len() > INT_ROW_BUDGET {
                    return (pool, Vec::new(), None);
                }
            }
        }
        rows = next;
    }
}

fn combine_rows_big(a: &IRow, wa: i64, b: &IRow, wb: i64) -> IRow {
    let xa = IBig::from(wa);
    let xb = IBig::from(wb);
    let mut coef: BTreeMap<String, IBig> = BTreeMap::new();
    for (k, v) in &a.coef {
        coef.insert(k.clone(), v * &xa);
    }
    for (k, v) in &b.coef {
        let s = v * &xb;
        let next = match coef.remove(k) {
            Some(cur) => cur + s,
            None => s,
        };
        if next != IBig::ZERO {
            coef.insert(k.clone(), next);
        }
    }
    let mut c = &a.c * &xa + &b.c * &xb;
    tighten_big(&mut coef, &mut c);
    IRow::new(coef, c)
}

fn emit_tree_from_pool(base: &[IRow], pool: &[IRow], contra: usize) -> PTree {
    let base_len = base.len();
    let mut order = Vec::new();
    let mut visited = det_set();

    fn visit(
        id: usize,
        base_len: usize,
        pool: &[IRow],
        visited: &mut DetHashSet<usize>,
        order: &mut Vec<usize>,
    ) {
        if id < base_len || !visited.insert(id) {
            return;
        }
        for &(pid, _) in &pool[id].from {
            visit(pid, base_len, pool, visited, order);
        }
        order.push(id);
    }

    visit(contra, base_len, pool, &mut visited, &mut order);
    let mut node = PTree::Farkas {
        pairs: vec![(pool[contra].key().to_string(), 1)],
    };
    for &id in order.iter().rev() {
        let pairs = pool[id]
            .from
            .iter()
            .map(|&(pid, w)| (pool[pid].key().to_string(), w))
            .collect();
        node = PTree::Cut {
            pairs,
            row: pool[id].clone(),
            child: Box::new(node),
        };
    }
    node
}

fn floor_div_big(a: &IBig, b: &IBig) -> IBig {
    let (q, rem) = a.div_rem_euclid(b);
    let _ = rem;
    q
}

fn ceil_div_big(a: &IBig, b: &IBig) -> IBig {
    -floor_div_big(&-a, b)
}

fn narrow_bounds_big(
    mut lo: Option<IBig>,
    mut hi: Option<IBig>,
    a: &IBig,
    c: &IBig,
) -> (Option<IBig>, Option<IBig>) {
    if *a > IBig::ZERO {
        let b = floor_div_big(&-c, a);
        if hi.as_ref().is_none_or(|cur| b < *cur) {
            hi = Some(b);
        }
    } else {
        let neg_a = -a;
        let b = ceil_div_big(c, &neg_a);
        if lo.as_ref().is_none_or(|cur| b > *cur) {
            lo = Some(b);
        }
    }
    (lo, hi)
}

fn project_bounds_big(base: &[IRow], x: &str) -> (Option<IBig>, Option<IBig>, Option<PTree>) {
    let (pool, active, contra) = fm_project_big(base, Some(x));
    if let Some(cid) = contra {
        return (None, None, Some(emit_tree_from_pool(base, &pool, cid)));
    }
    let mut lo = None;
    let mut hi = None;
    for rid in active {
        let r = &pool[rid];
        if r.coef.len() == 1
            && let Some(a) = r.coef.get(x)
        {
            (lo, hi) = narrow_bounds_big(lo, hi, a, &r.c);
        }
    }
    (lo, hi, None)
}

fn choose_split(base: &[IRow]) -> (Option<(String, IBig)>, Option<PTree>) {
    let (names, idx) = collect_sorted_vars(base);
    if names.is_empty() {
        return (None, None);
    }

    let mut best_x = String::new();
    let mut best_lo: Option<IBig> = None;
    let mut best_hi: Option<IBig> = None;
    let mut best_width: Option<IBig> = None;

    let mut contra_tree: Option<PTree> = None;

    FM_SMALL.with(|cell| {
        let mut fm = cell.borrow_mut();
        let small_loaded = match load_into_fm_small(&mut fm, base, &names, &idx) {
            FmLoadOutcome::Contradiction(id) => {
                contra_tree = Some(emit_tree_from_fm_small(&fm, base, &names, id));
                return;
            }
            FmLoadOutcome::Loaded => true,
            FmLoadOutcome::Overflow | FmLoadOutcome::ArityMismatch { .. } => false,
        };

        for (vi, x) in names.iter().enumerate() {
            let (lo, hi) = if small_loaded {
                match fm.project_bounds(vi) {
                    FmBoundsOutcome::Bounds { lo, hi } => {
                        (lo.map(IBig::from), hi.map(IBig::from))
                    }
                    FmBoundsOutcome::Contradiction(id) => {
                        contra_tree = Some(emit_tree_from_fm_small(&fm, base, &names, id));
                        return;
                    }
                    FmBoundsOutcome::Overflow | FmBoundsOutcome::BudgetExceeded => {
                        let (l, h, c) = project_bounds_big(base, x);
                        if let Some(t) = c {
                            contra_tree = Some(t);
                            return;
                        }
                        (l, h)
                    }
                }
            } else {
                let (l, h, c) = project_bounds_big(base, x);
                if let Some(t) = c {
                    contra_tree = Some(t);
                    return;
                }
                (l, h)
            };

            let (Some(lo), Some(hi)) = (lo, hi) else {
                continue;
            };
            if lo >= hi {
                continue;
            }
            let w = &hi - &lo;
            if best_width.as_ref().is_none_or(|bw| w < *bw) {
                best_x = x.clone();
                best_lo = Some(lo);
                best_hi = Some(hi);
                best_width = Some(w);
            }
        }
    });

    if contra_tree.is_some() {
        return (None, contra_tree);
    }
    if let (Some(lo), Some(hi)) = (best_lo, best_hi) {
        let mid = floor_div_big(&(lo + hi), &IBig::from(2));
        return (Some((best_x, mid)), None);
    }
    (None, None)
}

// ---------------------------------------------------------------------------
// Quantifier Grounding & E-Matching
// ---------------------------------------------------------------------------

fn has_quantifier(f: &Formula) -> bool {
    matches!(f.kind, LogicOp::Forall | LogicOp::Exists) || f.args.iter().any(has_quantifier)
}

fn literal_range(q: &Formula) -> Option<(i64, i64)> {
    let lo_l = q.left.as_ref()?;
    let hi_l = q.right.as_ref()?;
    if !is_const_lin(lo_l) || !is_const_lin(hi_l) {
        return None;
    }
    let (lo, hi) = (lo_l.const_val, hi_l.const_val);
    if hi < lo {
        return Some((lo, lo - 1));
    }
    let diff = hi.checked_sub(lo)?;
    if diff >= MAX_QUANTIFIER_INSTANCES {
        return None;
    }
    Some((lo, hi))
}

fn range_atoms(q: &Formula, t: &LinExpr) -> Vec<Formula> {
    let mut out = Vec::with_capacity(2);
    if let Some(ref lo) = q.left {
        out.push(atom_f(lo.clone(), CompOp::Le, t.clone()));
    }
    if let Some(ref hi) = q.right {
        out.push(atom_f(t.clone(), CompOp::Le, hi.clone()));
    }
    out
}

fn instantiate_universal(q: &Formula, t: &LinExpr) -> Result<Formula, KernelError> {
    let mut sub = det_map();
    sub.insert(q.var.clone(), t.clone());
    let body = subst_formula(&q.args[0], &sub)?;
    let mut parts = Vec::new();
    for r in range_atoms(q, t) {
        if let Some(v) = formula_value(&r) {
            if !v {
                return Ok(Formula::true_f());
            }
            continue;
        }
        parts.push(negate_formula(&r));
    }
    parts.push(body);
    Ok(disj(parts))
}

fn ground_apps(fs: &[Formula]) -> Vec<String> {
    let mut atoms = det_set();
    for f in fs {
        formula_atoms(f, &mut atoms);
    }
    let mut out: Vec<String> = atoms
        .into_iter()
        .filter(|k| split_app(k).is_some())
        .collect();
    out.sort_unstable();
    out
}

struct AppArgs {
    cache: DetHashMap<String, Option<(String, Vec<LinExpr>)>>,
}

impl AppArgs {
    fn new() -> Self {
        Self { cache: det_map() }
    }

    fn of(&mut self, key: &str) -> Option<(&str, &[LinExpr])> {
        if !self.cache.contains_key(key) {
            let val = split_app(key).and_then(|(head, texts)| {
                let mut args = Vec::with_capacity(texts.len());
                for t in texts {
                    args.push(parse_lin_text(t).ok()?);
                }
                Some((head.to_string(), args))
            });
            self.cache.insert(key.to_string(), val);
        }
        self.cache
            .get(key)
            .and_then(|opt| opt.as_ref().map(|(h, a)| (h.as_str(), a.as_slice())))
    }
}

fn ident_byte(b: u8) -> bool {
    b >= 0x80
        || b.is_ascii_alphanumeric()
        || matches!(b, b'_' | b'\'' | b'$' | b'?' | b'!' | b'.' | b':' | b'%')
}

fn key_mentions(key: &str, x: &str) -> bool {
    let bytes = key.as_bytes();
    let mut i = 0;
    while let Some(pos) = key[i..].find(x) {
        let j = i + pos;
        let end = j + x.len();
        let left_ok = j == 0 || !ident_byte(bytes[j - 1]);
        let right_ok = end == bytes.len() || !ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        i = j + 1;
    }
    false
}

fn mentions_bound(key: &str) -> bool {
    let b = key.as_bytes();
    for i in 0..b.len().saturating_sub(1) {
        if b[i] == b'%' && b[i + 1].is_ascii_digit() {
            return true;
        }
    }
    false
}

fn lin_mentions_bound(l: &LinExpr) -> bool {
    l.coeff.iter().any(|(k, &c)| c != 0 && mentions_bound(k))
}

fn collect_apps(key: &str, out: &mut DetHashSet<String>) {
    let factors = monomial_factors(key);
    if factors.len() > 1 {
        for f in factors {
            collect_apps(f, out);
        }
        return;
    }
    let Some((_, args)) = split_app(key) else {
        return;
    };
    out.insert(key.to_string());
    for a in args {
        if let Ok(l) = parse_lin_text(a) {
            for k in l.coeff.keys() {
                collect_apps(k, out);
            }
        }
    }
}

fn trigger_terms(q: &Formula, pool: &[String], parsed: &mut AppArgs) -> Vec<LinExpr> {
    let mut keys = det_set();
    fn walk(f: &Formula, keys: &mut DetHashSet<String>) {
        for l in [f.left.as_ref(), f.right.as_ref()].into_iter().flatten() {
            for k in l.coeff.keys() {
                collect_apps(k, keys);
            }
        }
        for a in &f.args {
            walk(a, keys);
        }
    }
    walk(&q.args[0], &mut keys);
    let mut patterns: Vec<String> = keys
        .into_iter()
        .filter(|k| key_mentions(k, &q.var))
        .collect();
    patterns.sort_unstable();

    let mut seen = det_set();
    let mut out = Vec::new();
    for p in &patterns {
        let Some((ph, pargs)) = parsed.of(p).map(|(h, a)| (h.to_string(), a.to_vec())) else {
            continue;
        };
        for g in pool {
            let Some((gh, gargs)) = parsed.of(g).map(|(h, a)| (h.to_string(), a.to_vec())) else {
                continue;
            };
            if gh != ph || gargs.len() != pargs.len() {
                continue;
            }
            let Some(t) = match_args(&pargs, &gargs, &q.var) else {
                continue;
            };
            let s = t.to_string();
            if seen.insert(s) {
                out.push(t);
                if out.len() >= MAX_QUANTIFIER_INSTANCES as usize {
                    return out;
                }
            }
        }
    }
    out
}

fn match_args(pargs: &[LinExpr], gargs: &[LinExpr], x: &str) -> Option<LinExpr> {
    let mut t: Option<LinExpr> = None;
    for (p, g) in pargs.iter().zip(gargs) {
        let a = p.coeff.get(x).copied().unwrap_or(0);
        if a == 0 {
            if lin_mentions_bound(p) {
                continue;
            }
            if p.to_string() != g.to_string() {
                return None;
            }
            continue;
        }
        if a != 1 && a != -1 {
            return None;
        }
        let mut r = p.clone();
        r.coeff.remove(x);
        if lin_mentions_bound(&r) {
            return None;
        }
        let mut v = lin_sub(g, &r).ok()?;
        if a == -1 {
            negate_lin(&mut v).ok()?;
        }
        if let Some(ref cur) = t
            && cur.to_string() != v.to_string()
        {
            return None;
        }
        t = Some(v);
    }
    t
}

fn congruence_formula(a_text: &str, b_text: &str) -> Result<Formula, KernelError> {
    let parse_app = |text: &str| -> Result<(String, String, Vec<String>), KernelError> {
        let l = cert_term(text)?;
        let k = single_atom(&l)
            .ok_or_else(|| KernelError::msg(format!("congruence names {text:?}, not an app")))?;
        let (head, args) = split_app(k)
            .ok_or_else(|| KernelError::msg(format!("congruence names {text:?}, not an app")))?;
        Ok((
            k.to_string(),
            head.to_string(),
            args.into_iter().map(str::to_string).collect(),
        ))
    };
    let (a, ha, as_args) = parse_app(a_text)?;
    let (b, hb, bs_args) = parse_app(b_text)?;
    if ha != hb || as_args.len() != bs_args.len() || a == b {
        return Err(KernelError::msg(format!(
            "congruence needs two applications of one function, not {a} and {b}"
        )));
    }
    let mut parts = Vec::with_capacity(as_args.len() + 1);
    for (sa, sb) in as_args.iter().zip(&bs_args) {
        if sa == sb {
            continue;
        }
        let x = parse_lin_text(sa)?;
        let y = parse_lin_text(sb)?;
        parts.push(atom_f(x, CompOp::Ne, y));
    }
    parts.push(atom_f(lin_atom(&a), CompOp::Eq, lin_atom(&b)));
    Ok(disj(parts))
}

// ---------------------------------------------------------------------------
// Model-Based Theory Combination
// ---------------------------------------------------------------------------

struct CongModel {
    vals: DetHashMap<String, i64>,
    forced: DetHashMap<String, i64>,
    by_args: DetHashMap<String, String>,
    parsed: AppArgs,
    fresh: i64,
}

impl CongModel {
    fn next_val(&mut self) -> Option<i64> {
        let v = self.fresh.checked_add(FRESH_GAP)?;
        self.fresh = v;
        Some(v)
    }

    fn value(&mut self, key: &str) -> Option<i64> {
        if let Some(&v) = self.vals.get(key) {
            return Some(v);
        }
        let factors = monomial_factors(key);
        if factors.len() > 1 {
            let owned: Vec<String> = factors.into_iter().map(str::to_string).collect();
            let mut p = 1i64;
            for f in &owned {
                let x = self.value(f)?;
                p = p.checked_mul(x)?;
            }
            self.vals.insert(key.to_string(), p);
            return Some(p);
        }
        if let Some((head, args)) = self.parsed.of(key).map(|(h, a)| (h.to_string(), a.to_vec())) {
            let sig = self.signature(&head, &args)?;
            if let Some(other) = self.by_args.get(&sig).cloned() {
                let v = if let Some(&existing) = self.vals.get(&other) {
                    existing
                } else {
                    let fresh = self.next_val()?;
                    self.vals.insert(other, fresh);
                    fresh
                };
                self.vals.insert(key.to_string(), v);
                return Some(v);
            }
            let v = self.next_val()?;
            self.vals.insert(key.to_string(), v);
            self.by_args.insert(sig, key.to_string());
            return Some(v);
        }
        let v = self.next_val()?;
        self.vals.insert(key.to_string(), v);
        Some(v)
    }

    fn signature(&mut self, head: &str, args: &[LinExpr]) -> Option<String> {
        let mut s = String::from(head);
        for a in args {
            let mut v = a.const_val;
            for (k, &c) in &a.coeff {
                if c == 0 {
                    continue;
                }
                let x = self.value(k)?;
                let p = c.checked_mul(x)?;
                v = v.checked_add(p)?;
            }
            s.push(',');
            s.push_str(&v.to_string());
        }
        Some(s)
    }
}

fn congruence_violations(rows: &[LinExpr], exact: bool) -> Vec<[String; 2]> {
    let mut parsed = AppArgs::new();
    let mut apps = Vec::new();
    let mut heads: DetHashMap<String, usize> = det_map();
    let mut shared = false;

    for r in rows {
        for k in r.coeff.keys() {
            if parsed.cache.contains_key(k) {
                continue;
            }
            let Some((head, arity)) = parsed.of(k).map(|(h, a)| (h.to_string(), a.len())) else {
                continue;
            };
            apps.push(k.clone());
            let g = format!("{head}/{arity}");
            let count = heads.entry(g).or_insert(0);
            *count += 1;
            if *count > 1 {
                shared = true;
            }
        }
    }
    if !shared {
        return Vec::new();
    }

    let mut model = if exact { omega_model(rows) } else { None };
    let relaxed = model.is_none();
    if relaxed {
        model = omega_model(&moderate_rows(rows));
    }
    let Some(model) = model else {
        return Vec::new();
    };

    let mut fresh = 0i64;
    for &v in model.values() {
        if v == i64::MIN {
            return Vec::new();
        }
        fresh = fresh.max(v.abs());
    }
    let forced = model.clone();
    let mut m = CongModel {
        vals: model,
        forced,
        by_args: det_map(),
        parsed,
        fresh,
    };

    apps.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let mut out = Vec::new();
    for a in apps {
        let is_forced = m.forced.contains_key(&a);
        if !is_forced && !relaxed {
            continue;
        }
        let Some((head, args)) = m.parsed.of(&a).map(|(h, al)| (h.to_string(), al.to_vec())) else {
            continue;
        };
        let Some(sig) = m.signature(&head, &args) else {
            continue;
        };
        match m.by_args.get(&sig).cloned() {
            None => {
                m.by_args.insert(sig, a);
            }
            Some(other) if other == a => {}
            Some(other) if relaxed => {
                out.push([other, a]);
            }
            Some(other) => {
                if !m.forced.contains_key(&other) {
                    m.by_args.insert(sig, a);
                } else if m.vals.get(&other) != m.vals.get(&a) {
                    out.push([other, a]);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Search Orchestrator (DPLL + Cuts/Splits + Combination + Lemmas + CEGIS)
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct AttemptCfg {
    lemmas: bool,
    expand: bool,
    relational: bool,
    extra: DetHashMap<String, Vec<LinExpr>>,
}

struct ProductLemma {
    u: LinExpr,
    v: Option<LinExpr>,
    tu: Option<PTree>,
    tv: Option<PTree>,
    fact: Formula,
}

struct ProofArtifacts {
    steps: Vec<CborValue>,
    cong: Vec<CborValue>,
    lemmas: Vec<CborValue>,
    tree: CborValue,
}

struct Search<'a> {
    mode: DecisionMode,
    budget: Option<&'a mut i64>,
    nodes: usize,
    universal: bool,
    literal: bool,
    sat_rows: Option<Vec<IRow>>,
    ground: Vec<Formula>,
    universals: Vec<Formula>,
    combine: bool,
    cong: Vec<[String; 2]>,
    cong_seen: DetHashSet<String>,
    cong_active: DetHashSet<String>,
}

impl<'a> Search<'a> {
    fn new(mode: DecisionMode, budget: Option<&'a mut i64>) -> Self {
        Self {
            mode,
            budget,
            nodes: 0,
            universal: false,
            literal: false,
            sat_rows: None,
            ground: Vec::new(),
            universals: Vec::new(),
            combine: false,
            cong: Vec::new(),
            cong_seen: det_set(),
            cong_active: det_set(),
        }
    }

    fn step(&mut self) -> Result<(), SearchErr> {
        self.nodes += 1;
        if self.nodes > MAX_TREE_NODES {
            return Err(SearchErr::msg("the refutation search exceeds its bound"));
        }
        if let Some(ref mut b) = self.budget {
            if **b <= 0 {
                return Err(SearchErr::budget());
            }
            **b -= 1;
        }
        Ok(())
    }

    fn prove(&mut self, problem: &[Formula]) -> Result<ProofArtifacts, SearchErr> {
        let mut cfg = AttemptCfg::default();
        let mut res = self.attempt(problem, &cfg);
        if res.is_ok() || self.mode < DecisionMode::Full {
            return res;
        }

        for next in [
            AttemptCfg {
                lemmas: true,
                ..AttemptCfg::default()
            },
            AttemptCfg {
                lemmas: true,
                expand: true,
                ..AttemptCfg::default()
            },
        ] {
            if let Err(ref e) = res
                && e.is_budget()
            {
                return res;
            }
            if (next.expand && !self.literal) || (!next.expand && !ground_has_monomial(&self.ground))
            {
                continue;
            }
            cfg = next;
            res = self.attempt(problem, &cfg);
            if res.is_ok() {
                return res;
            }
        }

        if self.mode == DecisionMode::Cegis
            && let Err(e) = res
        {
            if e.is_budget() {
                return Err(e);
            }
            res = self.cegis(problem, cfg, e);
            if res.is_ok() {
                return res;
            }
        }

        if let Err(ref e) = res
            && (e.is_budget() || !ground_has_monomial(&self.ground))
        {
            return res;
        }
        let rel_cfg = AttemptCfg {
            lemmas: true,
            relational: true,
            ..AttemptCfg::default()
        };
        if let Ok(p) = self.attempt(problem, &rel_cfg) {
            return Ok(p);
        }
        res
    }

    fn attempt(
        &mut self,
        problem: &[Formula],
        cfg: &AttemptCfg,
    ) -> Result<ProofArtifacts, SearchErr> {
        self.nodes = 0;
        self.sat_rows = None;
        self.cong.clear();
        self.cong_seen.clear();
        self.cong_active.clear();

        let (ground, steps) = self.ground_problem(problem, cfg)?;
        let mut base = RState::from_formulas(&ground)?;
        let lemmas = if cfg.lemmas {
            let (ls, next_base) = self.product_lemmas(&ground, base, cfg.relational)?;
            base = next_base;
            ls
        } else {
            Vec::new()
        };

        self.combine = self.mode >= DecisionMode::Full;
        let tree_res = self.refute(&base);
        self.combine = false;
        let tree = tree_res?;

        let mut facts = ground;
        let mut cong_cbor = Vec::with_capacity(self.cong.len());
        for pr in &self.cong {
            facts.push(congruence_formula(&pr[0], &pr[1])?);
            cong_cbor.push(CborValue::Array(vec![
                CborValue::Text(pr[0].clone()),
                CborValue::Text(pr[1].clone()),
            ]));
        }
        let base_with_cong = RState::from_formulas(&facts)?;
        let (encoded_lemmas, final_state) = encode_lemmas(&lemmas, &base_with_cong)?;
        let encoded_tree = encode_tree(&tree, &final_state)?;

        Ok(ProofArtifacts {
            steps,
            cong: cong_cbor,
            lemmas: encoded_lemmas,
            tree: encoded_tree,
        })
    }

    fn ground_problem(
        &mut self,
        problem: &[Formula],
        cfg: &AttemptCfg,
    ) -> Result<(Vec<Formula>, Vec<CborValue>), SearchErr> {
        if !problem.iter().any(has_quantifier) {
            self.ground = problem.to_vec();
            self.universals.clear();
            return Ok((problem.to_vec(), Vec::new()));
        }
        let mut pool = ground_apps(problem);
        let mut parsed = AppArgs::new();
        let mut last_out = Vec::new();
        let mut last_steps = Vec::new();
        let mut last_universals = Vec::new();

        for _ in 0..GROUND_ROUNDS {
            let mut st = ProverGrounder {
                mode: self.mode,
                pool: &pool,
                parsed: &mut parsed,
                cfg,
                steps: Vec::new(),
                universals: Vec::new(),
                witnesses: 0,
                instances: 0,
                saw_universal: false,
                saw_literal: false,
            };
            let out = st.ground(problem)?;
            self.universal |= st.saw_universal;
            self.literal |= st.saw_literal;
            let next_pool = ground_apps(&out);
            let done = self.mode < DecisionMode::Full
                || st.universals.is_empty()
                || next_pool == pool;
            last_out = out;
            last_steps = st.steps;
            last_universals = st.universals;
            if done {
                break;
            }
            pool = next_pool;
        }

        self.ground = last_out.clone();
        self.universals = last_universals;
        Ok((last_out, last_steps))
    }

    fn refute(&mut self, s: &RState) -> Result<PTree, SearchErr> {
        self.step()?;
        if let Some(t) = farkas_tree(&s.rows) {
            return Ok(t);
        }
        if s.pend.is_empty() {
            return self.leaf(s);
        }
        let d = pick_disjunction(s);
        let e = s.pend[d].clone();
        let mut kids = Vec::with_capacity(e.alts.len());
        for j in 0..e.alts.len() {
            let c = s.case_of(d, j)?;
            let t = self.refute(&c)?;
            if !uses_case(&t, s, &c) {
                return Ok(t);
            }
            kids.push(t);
        }
        Ok(PTree::Case {
            pend_key: e.key,
            kids,
        })
    }

    fn leaf(&mut self, s: &RState) -> Result<PTree, SearchErr> {
        if self.mode == DecisionMode::Rational {
            return Err(SearchErr::msg(
                "no refutation over the rationals (linarith does not use integrality)",
            ));
        }
        let mut rows = s.rows.clone();
        let mut budget = MAX_TREE_NODES;
        let (small, exact) = clamped_rows(&s.rows);

        if exact {
            let (mut sat, mut decided) = (false, false);
            if !has_monomial(&small)
                && let Ok(v) = omega_satisfiable(&small)
            {
                sat = v;
                decided = true;
            }
            if (sat || !decided)
                && let Some(res) = self.combine_case(s, &small, true)
            {
                return res;
            }
            if sat {
                if self.sat_rows.is_none() {
                    self.sat_rows = Some(s.rows.clone());
                }
                if self.universal {
                    return Err(SearchErr::msg(
                        "the quantifier instances tried leave a case some integers satisfy",
                    ));
                }
                return Err(SearchErr::msg(
                    "the goal is false for some integers satisfying the hypotheses",
                ));
            }
            if !decided && !has_monomial(&small) {
                let keep = moderate_indices(&small);
                let sub: Vec<LinExpr> = keep.iter().map(|&k| small[k].clone()).collect();
                if let Ok(msat) = omega_satisfiable(&sub) {
                    if msat {
                        budget = MAX_RANGE_NODES;
                    } else {
                        rows = keep.iter().map(|&k| s.rows[k].clone()).collect();
                    }
                }
            }
        }

        let mut remaining = budget as isize;
        match self.isearch_node(&rows, MAX_SPLIT_DEPTH, &mut remaining) {
            Ok(Some(t)) => Ok(t),
            Err(e) => Err(e),
            Ok(None) => {
                if !exact
                    && let Some(res) = self.combine_case(s, &small, false)
                {
                    return res;
                }
                if self.sat_rows.is_none() {
                    self.sat_rows = Some(s.rows.clone());
                }
                Err(SearchErr::msg(
                    "no integer refutation within the search budget",
                ))
            }
        }
    }

    fn isearch_node(
        &mut self,
        base: &[IRow],
        depth: usize,
        budget: &mut isize,
    ) -> Result<Option<PTree>, SearchErr> {
        *budget -= 1;
        if *budget < 0 {
            return Ok(None);
        }
        self.step()?;
        if let Some(t) = fm_tightened_tree(base) {
            return Ok(Some(t));
        }
        if depth == 0 {
            return Ok(None);
        }
        let (split_choice, contra) = choose_split(base);
        if let Some(t) = contra {
            return Ok(Some(t));
        }
        let Some((x, mid)) = split_choice else {
            return Ok(None);
        };
        let Ok(mid_i64) = i64::try_from(&mid) else {
            return Ok(None);
        };
        if mid_i64 == i64::MIN {
            return Ok(None);
        }
        let mut c_le = BTreeMap::new();
        c_le.insert(x.clone(), IBig::ONE);
        let le = IRow::new(c_le, -&mid);

        let mut c_ge = BTreeMap::new();
        c_ge.insert(x.clone(), -IBig::ONE);
        let ge = IRow::new(c_ge, &mid + IBig::ONE);

        let mut left_base = base.to_vec();
        left_base.push(le.clone());
        let Some(left) = self.isearch_node(&left_base, depth - 1, budget)? else {
            return Ok(None);
        };

        let mut right_base = base.to_vec();
        right_base.push(ge.clone());
        let Some(right) = self.isearch_node(&right_base, depth - 1, budget)? else {
            return Ok(None);
        };

        let mut split_coeff = BTreeMap::new();
        split_coeff.insert(x, 1);
        let split = LinExpr {
            const_val: -mid_i64,
            coeff: split_coeff,
            terms: Vec::new(),
        };
        Ok(Some(PTree::Split {
            split,
            row: le,
            alt: ge,
            left: Box::new(left),
            right: Box::new(right),
        }))
    }

    fn combine_case(
        &mut self,
        s: &RState,
        rows: &[LinExpr],
        exact: bool,
    ) -> Option<Result<PTree, SearchErr>> {
        if !self.combine {
            return None;
        }
        let mut next = s.clone();
        let mut added = Vec::new();
        for pr in congruence_violations(rows, exact) {
            let key = format!("{}\0{}", pr[0], pr[1]);
            if self.cong_active.contains(&key) {
                continue;
            }
            if !self.cong_seen.contains(&key) {
                if self.cong.len() == MAX_CONGRUENCES {
                    continue;
                }
                self.cong_seen.insert(key.clone());
                self.cong.push(pr.clone());
            }
            let f = match congruence_formula(&pr[0], &pr[1]) {
                Ok(f) => f,
                Err(e) => return Some(Err(SearchErr::other(e))),
            };
            if let Err(e) = next.assume_in_place(&f) {
                return Some(Err(SearchErr::other(e)));
            }
            added.push(key);
        }
        if added.is_empty() {
            return None;
        }
        for k in &added {
            self.cong_active.insert(k.clone());
        }
        let res = self.refute(&next);
        for k in &added {
            self.cong_active.remove(k);
        }
        Some(res)
    }

    fn product_lemmas(
        &mut self,
        ground: &[Formula],
        mut base: RState,
        relational: bool,
    ) -> Result<(Vec<ProductLemma>, RState), SearchErr> {
        let monos = ground_monomials(ground);
        if monos.is_empty() {
            return Ok((Vec::new(), base));
        }
        let mut consts = det_set();
        consts.insert(0i64);
        consts.insert(1i64);
        consts.insert(-1i64);
        for f in ground {
            collect_constants(f, &mut consts);
        }
        let mut candidates: Vec<i64> = consts.into_iter().collect();
        candidates.sort_unstable();

        let mut probes = 0usize;
        let mut failure: Option<SearchErr> = None;

        let mut keys: Vec<String> = monos.keys().cloned().collect();
        keys.sort_unstable();
        let mut lemmas = Vec::new();

        let mut add_lemma = |u: LinExpr, tu: Option<PTree>, v: Option<LinExpr>, tv: Option<PTree>| {
            let prod = match &v {
                None => mul_lin(&u, &u),
                Some(vv) => mul_lin(&u, vv),
            };
            if let Ok(p) = prod {
                lemmas.push(ProductLemma {
                    u,
                    v,
                    tu,
                    tv,
                    fact: atom_f(p, CompOp::Ge, LinExpr::default()),
                });
            }
        };

        for k in keys {
            let [f0, f1] = &monos[&k];
            if f0 == f1 {
                add_lemma(lin_atom(f0), None, None, None);
            }
            let mut xs: Vec<(LinExpr, PTree)> = Vec::new();
            let mut ys: Vec<(LinExpr, PTree)> = Vec::new();

            for lower in [true, false] {
                if let Some((u, t)) = self.find_const_bound(
                    &base,
                    f0,
                    lower,
                    &candidates,
                    &mut probes,
                    &mut failure,
                ) {
                    xs.push((u, t));
                }
                if f1 != f0
                    && let Some((v, t)) = self.find_const_bound(
                        &base,
                        f1,
                        lower,
                        &candidates,
                        &mut probes,
                        &mut failure,
                    )
                {
                    ys.push((v, t));
                }
            }
            if f0 == f1 {
                ys = xs.clone();
            }
            for (xl, xt) in &xs {
                for (yl, yt) in &ys {
                    add_lemma(xl.clone(), Some(xt.clone()), Some(yl.clone()), Some(yt.clone()));
                }
            }
            if relational && f0 != f1 {
                let b0 = self.find_relational_bounds(&base, f0, &mut probes, &mut failure);
                for (xl, xt) in &b0 {
                    for (yl, yt) in &ys {
                        add_lemma(
                            xl.clone(),
                            Some(xt.clone()),
                            Some(yl.clone()),
                            Some(yt.clone()),
                        );
                    }
                }
                let b1 = self.find_relational_bounds(&base, f1, &mut probes, &mut failure);
                for (yl, yt) in &b1 {
                    for (xl, xt) in &xs {
                        add_lemma(
                            xl.clone(),
                            Some(xt.clone()),
                            Some(yl.clone()),
                            Some(yt.clone()),
                        );
                    }
                }
            }
        }

        if let Some(err) = failure {
            return Err(err);
        }
        for l in &lemmas {
            base.assume_in_place(&l.fact)?;
        }
        Ok((lemmas, base))
    }

    fn find_const_bound(
        &mut self,
        base: &RState,
        x: &str,
        lower: bool,
        candidates: &[i64],
        probes: &mut usize,
        failure: &mut Option<SearchErr>,
    ) -> Option<(LinExpr, PTree)> {
        let iter: Box<dyn Iterator<Item = i64>> = if lower {
            Box::new(candidates.iter().copied().rev())
        } else {
            Box::new(candidates.iter().copied())
        };
        for c in iter {
            *probes += 1;
            if *probes > MAX_LEMMA_PROBES || failure.is_some() {
                return None;
            }
            let mut u = lin_atom(x);
            if lower {
                if c == i64::MIN {
                    continue;
                }
                u.const_val = -c;
            } else {
                if negate_lin(&mut u).is_err() {
                    continue;
                }
                u.const_val = c;
            }
            let Ok(s) = base.assume(&atom_f(u.clone(), CompOp::Lt, LinExpr::default())) else {
                continue;
            };
            match self.refute(&s) {
                Ok(t) => return Some((u, t)),
                Err(e) if e.is_budget() => {
                    *failure = Some(e);
                    return None;
                }
                Err(_) => continue,
            }
        }
        None
    }

    fn find_relational_bounds(
        &mut self,
        base: &RState,
        x: &str,
        probes: &mut usize,
        failure: &mut Option<SearchErr>,
    ) -> Vec<(LinExpr, PTree)> {
        let mut out = Vec::new();
        for r in &base.rows {
            if out.len() == MAX_RELATIONAL_BOUNDS || failure.is_some() {
                break;
            }
            let Some(cx) = r.coef.get(x) else {
                continue;
            };
            if r.coef.len() < 2 || cx.unsigned_abs() != UBig::ONE {
                continue;
            }
            let Ok(rc) = i64::try_from(&r.c) else {
                continue;
            };
            if rc == i64::MIN {
                continue;
            }
            let mut coeff = BTreeMap::new();
            let mut fits = true;
            for (k, v) in &r.coef {
                let Ok(vi) = i64::try_from(v) else {
                    fits = false;
                    break;
                };
                if vi == i64::MIN || monomial_factors(k).len() != 1 {
                    fits = false;
                    break;
                }
                coeff.insert(k.clone(), -vi);
            }
            if !fits {
                continue;
            }
            let u = LinExpr {
                const_val: -rc,
                coeff,
                terms: Vec::new(),
            };
            *probes += 1;
            if *probes > MAX_LEMMA_PROBES {
                break;
            }
            let Ok(s) = base.assume(&atom_f(u.clone(), CompOp::Lt, LinExpr::default())) else {
                continue;
            };
            match self.refute(&s) {
                Ok(t) => out.push((u, t)),
                Err(e) if e.is_budget() => {
                    *failure = Some(e);
                    break;
                }
                Err(_) => {}
            }
        }
        out
    }

    fn cegis(
        &mut self,
        problem: &[Formula],
        mut cfg: AttemptCfg,
        mut last_err: SearchErr,
    ) -> Result<ProofArtifacts, SearchErr> {
        cfg.extra.clear();
        for _ in 0..MAX_CEGIS_ROUNDS {
            if last_err.is_budget() {
                return Err(last_err);
            }
            let Some(ref sat_rows) = self.sat_rows else {
                return Err(last_err);
            };
            let Some(small) = small_rows(sat_rows) else {
                return Err(last_err);
            };
            let Some(model) = omega_model(&small) else {
                return Err(last_err);
            };
            if !self.instantiate_at(&model, &mut cfg.extra) {
                return Err(SearchErr::msg(format!(
                    "counterexample: {}",
                    format_model(&model)
                )));
            }
            match self.attempt(problem, &cfg) {
                Ok(p) => return Ok(p),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn instantiate_at(
        &self,
        model: &DetHashMap<String, i64>,
        extra: &mut DetHashMap<String, Vec<LinExpr>>,
    ) -> bool {
        let mut cands = Vec::new();
        let mut seen = det_set();
        let mut add_cand = |t: LinExpr| {
            let s = t.to_string();
            if seen.insert(s) {
                cands.push(t);
            }
        };
        let mut parsed = AppArgs::new();
        for a in ground_apps(&self.ground) {
            if let Some((_, args)) = parsed.of(&a).map(|(h, al)| (h.to_string(), al.to_vec())) {
                for x in args {
                    add_cand(x);
                }
            }
        }
        let mut mkeys: Vec<&String> = model.keys().collect();
        mkeys.sort_unstable();
        for k in mkeys {
            if split_app(k).is_none() && monomial_factors(k).len() == 1 {
                add_cand(lin_atom(k));
            }
        }

        let mut added = false;
        for u in &self.universals {
            let key = formula_key(u);
            let entry = extra.entry(key).or_default();
            let mut have: DetHashSet<String> = entry.iter().map(ToString::to_string).collect();
            let mut terms = cands.clone();
            if let (Some(lo_l), Some(hi_l)) = (&u.left, &u.right)
                && let (Some(lo), Some(hi)) = (eval_lin(lo_l, model), eval_lin(hi_l, model))
                && hi >= lo
                && hi.checked_sub(lo).is_some_and(|d| d < MAX_QUANTIFIER_INSTANCES)
            {
                let mut v = lo;
                while v <= hi {
                    terms.push(lin_const(v));
                    if v == i64::MAX {
                        break;
                    }
                    v += 1;
                }
            }
            let mut n = 0usize;
            for t in terms {
                let ts = t.to_string();
                if have.contains(&ts) {
                    continue;
                }
                let Ok(inst) = instantiate_universal(u, &t) else {
                    continue;
                };
                if eval_formula(&inst, model) == Some(true) {
                    continue;
                }
                have.insert(ts);
                entry.push(t);
                added = true;
                n += 1;
                if n == MAX_CEGIS_TERMS {
                    break;
                }
            }
        }
        added
    }
}

fn pick_disjunction(s: &RState) -> usize {
    let mut best = 0usize;
    for (d, e) in s.pend.iter().enumerate() {
        if e.alts.len() < s.pend[best].alts.len() {
            best = d;
        }
    }
    best
}

struct ProverGrounder<'a> {
    mode: DecisionMode,
    pool: &'a [String],
    parsed: &'a mut AppArgs,
    cfg: &'a AttemptCfg,
    steps: Vec<CborValue>,
    universals: Vec<Formula>,
    witnesses: usize,
    instances: usize,
    saw_universal: bool,
    saw_literal: bool,
}

impl<'a> ProverGrounder<'a> {
    fn ground(&mut self, fs: &[Formula]) -> Result<Vec<Formula>, KernelError> {
        let mut out = Vec::with_capacity(fs.len());
        for f in fs {
            out.push(self.outer(f)?);
        }
        for f in &mut out {
            *f = self.full(f)?;
        }
        Ok(out)
    }

    fn outer(&mut self, f: &Formula) -> Result<Formula, KernelError> {
        match f.kind {
            LogicOp::And | LogicOp::Or => {
                let args = f
                    .args
                    .iter()
                    .map(|a| self.outer(a))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Formula {
                    kind: f.kind,
                    args,
                    ..Formula::default()
                })
            }
            LogicOp::Exists => {
                let opened = self.open(f)?;
                self.outer(&opened)
            }
            _ => Ok(f.clone()),
        }
    }

    fn full(&mut self, f: &Formula) -> Result<Formula, KernelError> {
        match f.kind {
            LogicOp::And | LogicOp::Or => {
                let args = f
                    .args
                    .iter()
                    .map(|a| self.full(a))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Formula {
                    kind: f.kind,
                    args,
                    ..Formula::default()
                })
            }
            LogicOp::Exists => {
                let opened = self.open(f)?;
                self.full(&opened)
            }
            LogicOp::Forall => {
                self.saw_universal = true;
                self.universals.push(f.clone());
                let mut ts = Vec::new();
                if self.mode >= DecisionMode::Full {
                    if let Some((lo, hi)) = literal_range(f) {
                        let mut v = lo;
                        while v <= hi {
                            ts.push(lin_const(v));
                            if v == i64::MAX {
                                break;
                            }
                            v += 1;
                        }
                    } else {
                        ts = trigger_terms(f, self.pool, self.parsed);
                    }
                    if let Some(extra) = self.cfg.extra.get(&formula_key(f)) {
                        let mut seen: DetHashSet<String> =
                            ts.iter().map(ToString::to_string).collect();
                        for t in extra {
                            let s = t.to_string();
                            if seen.insert(s) {
                                ts.push(t.clone());
                            }
                        }
                    }
                }
                let step_vals = ts
                    .iter()
                    .map(|t| CborValue::Text(t.to_string()))
                    .collect();
                self.steps.push(CborValue::Array(step_vals));
                self.instances += ts.len();
                if self.instances > MAX_GROUND_INSTANCES {
                    return Err(KernelError::msg("too many quantifier instances"));
                }
                let mut parts = Vec::with_capacity(ts.len());
                for t in &ts {
                    let inst = instantiate_universal(f, t)?;
                    parts.push(self.full(&inst)?);
                }
                Ok(conj(parts))
            }
            LogicOp::Not => Err(KernelError::msg("negation in a refuted formula")),
            _ => Ok(f.clone()),
        }
    }

    fn open(&mut self, q: &Formula) -> Result<Formula, KernelError> {
        let lit = literal_range(q);
        if lit.is_some() {
            self.saw_literal = true;
        }
        let expand = self.cfg.expand && lit.is_some();
        self.steps.push(CborValue::Uint(u64::from(expand)));
        if expand {
            let (lo, hi) = lit.unwrap();
            let count = if hi < lo { 0 } else { (hi - lo + 1) as usize };
            self.instances += count;
            if self.instances > MAX_GROUND_INSTANCES {
                return Err(KernelError::msg("too many quantifier instances"));
            }
            let mut parts = Vec::with_capacity(count);
            let mut v = lo;
            while v <= hi {
                let mut sub = det_map();
                sub.insert(q.var.clone(), lin_const(v));
                parts.push(subst_formula(&q.args[0], &sub)?);
                if v == i64::MAX {
                    break;
                }
                v += 1;
            }
            return Ok(disj(parts));
        }
        let w = lin_atom(&skolem_name(self.witnesses));
        self.witnesses += 1;
        let mut sub = det_map();
        sub.insert(q.var.clone(), w.clone());
        let body = subst_formula(&q.args[0], &sub)?;
        let mut parts = range_atoms(q, &w);
        parts.push(body);
        Ok(conj(parts))
    }
}

fn ground_monomials(fs: &[Formula]) -> DetHashMap<String, [String; 2]> {
    let mut monos = det_map();
    fn walk(f: &Formula, monos: &mut DetHashMap<String, [String; 2]>) {
        for l in [f.left.as_ref(), f.right.as_ref()].into_iter().flatten() {
            for (k, &c) in &l.coeff {
                if c != 0 {
                    let fs = monomial_factors(k);
                    if fs.len() == 2 {
                        monos.insert(k.clone(), [fs[0].to_string(), fs[1].to_string()]);
                    }
                }
            }
        }
        for a in &f.args {
            walk(a, monos);
        }
    }
    for f in fs {
        walk(f, &mut monos);
    }
    monos
}

fn ground_has_monomial(fs: &[Formula]) -> bool {
    !ground_monomials(fs).is_empty()
}

fn collect_constants(f: &Formula, out: &mut DetHashSet<i64>) {
    if f.kind == LogicOp::Atom {
        for l in [f.left.as_ref(), f.right.as_ref()].into_iter().flatten() {
            if l.coeff.len() <= 1 && out.len() < 16 {
                out.insert(l.const_val);
                if l.const_val != i64::MIN {
                    out.insert(-l.const_val);
                }
            }
        }
    }
    for a in &f.args {
        collect_constants(a, out);
    }
}

fn eval_lin(l: &LinExpr, model: &DetHashMap<String, i64>) -> Option<i64> {
    let mut v = l.const_val;
    for (k, &c) in &l.coeff {
        if c == 0 {
            continue;
        }
        let &x = model.get(k)?;
        let p = c.checked_mul(x)?;
        v = v.checked_add(p)?;
    }
    Some(v)
}

fn eval_formula(f: &Formula, model: &DetHashMap<String, i64>) -> Option<bool> {
    match f.kind {
        LogicOp::True => Some(true),
        LogicOp::False => Some(false),
        LogicOp::Atom => {
            let (d, comp) = atom_diff(f).ok()?;
            let v = eval_lin(&d, model)?;
            match comp {
                CompOp::Le => Some(v <= 0),
                CompOp::Eq => Some(v == 0),
                CompOp::Ne => Some(v != 0),
                _ => None,
            }
        }
        LogicOp::And | LogicOp::Or => {
            let is_and = f.kind == LogicOp::And;
            let mut all_known = true;
            for a in &f.args {
                match eval_formula(a, model) {
                    Some(v) if v != is_and => return Some(!is_and),
                    Some(_) => {}
                    None => all_known = false,
                }
            }
            if all_known { Some(is_and) } else { None }
        }
        _ => None,
    }
}

fn format_model(model: &DetHashMap<String, i64>) -> String {
    let mut keys: Vec<&String> = model.keys().collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| format!("{k} = {}", format_int(model[k])))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// CBOR Encoding of Proof Trees & Lemmas
// ---------------------------------------------------------------------------

fn encode_pairs(pairs: &[(String, i64)], rows: &[IRow]) -> Result<CborValue, KernelError> {
    let mut index: DetHashMap<&str, usize> = det_map();
    for (i, r) in rows.iter().enumerate().rev() {
        index.insert(r.key(), i);
    }
    let mut out = Vec::with_capacity(pairs.len());
    for (key, w) in pairs {
        let Some(&j) = index.get(key.as_str()) else {
            return Err(KernelError::msg(
                "internal error: a refutation row the case does not have",
            ));
        };
        if *w <= 0 {
            return Err(KernelError::msg("internal error: non-positive multiplier"));
        }
        out.push(CborValue::Array(vec![
            CborValue::Uint(j as u64),
            CborValue::Uint(*w as u64),
        ]));
    }
    Ok(CborValue::Array(out))
}

fn encode_tree(t: &PTree, s: &RState) -> Result<CborValue, KernelError> {
    match t {
        PTree::Farkas { pairs } => {
            let p = encode_pairs(pairs, &s.rows)?;
            Ok(CborValue::Array(vec![CborValue::Uint(0), p]))
        }
        PTree::Cut { pairs, row, child } => {
            let p = encode_pairs(pairs, &s.rows)?;
            let kid = encode_tree(child, &s.with_row(row.clone()))?;
            Ok(CborValue::Array(vec![CborValue::Uint(1), p, kid]))
        }
        PTree::Split {
            split,
            row,
            alt,
            left,
            right,
        } => {
            let a = encode_tree(left, &s.with_row(row.clone()))?;
            let b = encode_tree(right, &s.with_row(alt.clone()))?;
            Ok(CborValue::Array(vec![
                CborValue::Uint(2),
                CborValue::Text(split.to_string()),
                a,
                b,
            ]))
        }
        PTree::Case { pend_key, kids } => {
            let Some(d) = s.pend.iter().position(|e| e.key == *pend_key) else {
                return Err(KernelError::msg(
                    "internal error: a case split on a disjunction the case does not have",
                ));
            };
            let mut enc_kids = Vec::with_capacity(kids.len());
            for (j, k) in kids.iter().enumerate() {
                let c = s.case_of(d, j)?;
                enc_kids.push(encode_tree(k, &c)?);
            }
            Ok(CborValue::Array(vec![
                CborValue::Uint(3),
                CborValue::Uint(d as u64),
                CborValue::Array(enc_kids),
            ]))
        }
    }
}

fn encode_lemmas(
    lemmas: &[ProductLemma],
    base: &RState,
) -> Result<(Vec<CborValue>, RState), KernelError> {
    let mut out = Vec::with_capacity(lemmas.len());
    let mut state = base.clone();
    for l in lemmas {
        let (v_text, pu, pv) = if let Some(ref vv) = l.v {
            let su = base.assume(&atom_f(l.u.clone(), CompOp::Lt, LinExpr::default()))?;
            let sv = base.assume(&atom_f(vv.clone(), CompOp::Lt, LinExpr::default()))?;
            let eu = encode_tree(
                l.tu.as_ref().ok_or_else(|| KernelError::msg("missing lemma u tree"))?,
                &su,
            )?;
            let ev = encode_tree(
                l.tv.as_ref().ok_or_else(|| KernelError::msg("missing lemma v tree"))?,
                &sv,
            )?;
            (vv.to_string(), eu, ev)
        } else {
            (
                String::new(),
                CborValue::Array(Vec::new()),
                CborValue::Array(Vec::new()),
            )
        };
        out.push(CborValue::Array(vec![
            CborValue::Text(l.u.to_string()),
            CborValue::Text(v_text),
            pu,
            pv,
        ]));
        state.assume_in_place(&l.fact)?;
    }
    Ok((out, state))
}

fn refutation_problem(goal: &str, hyps: &[String]) -> Result<Vec<Formula>, KernelError> {
    let mut out = Vec::with_capacity(hyps.len() + 1);
    let ord_prefix = format!("{FLOAT_ORD}(");
    let mut has_floats = goal.contains(&ord_prefix);
    for h in hyps {
        out.push(parse_formula(h)?);
        has_floats |= h.contains(&ord_prefix);
    }
    let g = parse_formula(goal)?;
    out.push(negate_formula(&g));
    if has_floats {
        out.extend(float_facts(&out));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Produces a canonical-CBOR version-4 certificate payload proving `hyps ⊢ goal`.
pub fn prove_formula(
    goal: &str,
    hyps: &[String],
    opts: ProveOpts<'_>,
) -> Result<Vec<u8>, KernelError> {
    let problem = refutation_problem(goal, hyps)?;
    let mut search = Search::new(opts.mode, opts.budget);
    let p = search.prove(&problem).map_err(|e| e.err)?;
    let hyps_cbor = hyps.iter().map(|h| CborValue::Text(h.clone())).collect();
    let payload = CborValue::Map(vec![
        (CborValue::Text("version".into()), CborValue::Uint(CERT_VERSION)),
        (CborValue::Text("goal".into()), CborValue::Text(goal.to_string())),
        (CborValue::Text("hyps".into()), CborValue::Array(hyps_cbor)),
        (CborValue::Text("steps".into()), CborValue::Array(p.steps)),
        (CborValue::Text("cong".into()), CborValue::Array(p.cong)),
        (CborValue::Text("lemmas".into()), CborValue::Array(p.lemmas)),
        (CborValue::Text("tree".into()), p.tree),
    ]);
    Ok(payload.encode_canonical())
}

fn decided_cache() -> &'static DashMap<Hash, Option<Vec<u8>>> {
    static CACHE: OnceLock<DashMap<Hash, Option<Vec<u8>>>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

fn query_key(goal: &str, hyps: &[String]) -> Hash {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(goal.len() as u64).to_le_bytes());
    buf.extend_from_slice(goal.as_bytes());
    for h in hyps {
        buf.extend_from_slice(&(h.len() as u64).to_le_bytes());
        buf.extend_from_slice(h.as_bytes());
    }
    Hash::bytes(&buf)
}

/// Decides `hyps ⊢ goal` via the full prover and kernel replay, memoized process-wide.
pub fn proves(goal: &str, hyps: &[String]) -> bool {
    proved_payload(goal, hyps).is_some()
}

/// Like [`proves`], returning the kernel-replayed CBOR proof payload when valid.
pub fn proved_payload(goal: &str, hyps: &[String]) -> Option<Vec<u8>> {
    let key = query_key(goal, hyps);
    if let Some(entry) = decided_cache().get(&key) {
        return entry.clone();
    }
    let payload = prove_formula(goal, hyps, ProveOpts::full())
        .ok()
        .filter(|p| replay_certificate(p, goal, hyps).is_ok());
    decided_cache().insert(key, payload.clone());
    payload
}

/// Proves `hyps ⊢ goal` (falling back to adding 64-bit `Int` range facts for `ints`)
/// and returns a kernel-replayed `Certificate` together with the exact hypotheses used.
pub fn certify(
    goal: &str,
    hyps: &[String],
    ints: &[String],
    source: Hash,
) -> Result<(Certificate, Vec<String>), KernelError> {
    certify_with(goal, hyps, ints, source, ProveOpts::full())
}

/// Like [`certify`], with explicit [`ProveOpts`].
pub fn certify_with(
    goal: &str,
    hyps: &[String],
    ints: &[String],
    source: Hash,
    mut opts: ProveOpts<'_>,
) -> Result<(Certificate, Vec<String>), KernelError> {
    let first_res = prove_formula(
        goal,
        hyps,
        ProveOpts {
            mode: opts.mode,
            budget: opts.budget.as_deref_mut(),
        },
    );
    let (payload, used) = match first_res {
        Ok(p) => (p, hyps.to_vec()),
        Err(err) => {
            if !ints.is_empty() && !err.to_string().contains("budget exhausted") {
                let mut with_range = hyps.to_vec();
                with_range.extend(range_facts(ints));
                match prove_formula(
                    goal,
                    &with_range,
                    ProveOpts {
                        mode: opts.mode,
                        budget: opts.budget,
                    },
                ) {
                    Ok(p) => (p, with_range),
                    Err(_) => return Err(err),
                }
            } else {
                return Err(err);
            }
        }
    };
    replay_certificate(&payload, goal, &used)
        .map_err(|e| KernelError::msg(format!("certificate does not replay: {e}")))?;
    Ok((new_certificate(goal, &used, payload, source), used))
}

/// Like [`certify_with`], additionally consulting an external SMT solver according to `solver_mode`
/// (Axiom A7 cross-check + unsat-core focusing; the certificate is always kernel-replayed).
pub fn certify_with_solver(
    goal: &str,
    hyps: &[String],
    ints: &[String],
    source: Hash,
    mut opts: ProveOpts<'_>,
    solver_mode: SolverMode,
) -> Result<(Certificate, Vec<String>), KernelError> {
    if solver_mode == SolverMode::Kernel {
        return certify_with(goal, hyps, ints, source, opts);
    }

    let mut ext_hyps = hyps.to_vec();
    if !ints.is_empty() {
        ext_hyps.extend(range_facts(ints));
    }

    match decide_with_solver_mode(solver_mode, goal, &ext_hyps, true)? {
        ExternalVerdict::Sat { solver, model } => {
            // Cross-check against in-process prover: if in-process proves what the external
            // solver claims is satisfiable (counterexample), flag a hard Axiom A7 disagreement.
            if certify_with(goal, hyps, ints, source, opts).is_ok() {
                return Err(KernelError::msg(format!(
                    "Axiom A7 solver disagreement on {goal}: external solver {solver} returned sat ({model}), while in-process prover certified a proof"
                )));
            }
            Err(KernelError::msg(format!(
                "counterexample from {solver}: {model}"
            )))
        }
        ExternalVerdict::Unsat {
            solver,
            core_labels,
        } => {
            if let Some(focused) = select_core_hyps(&core_labels, hyps)
                && focused.len() < hyps.len()
                && let Ok(res) = certify_with(
                    goal,
                    &focused,
                    ints,
                    source,
                    ProveOpts {
                        mode: opts.mode,
                        budget: opts.budget.as_deref_mut(),
                    },
                )
            {
                return Ok(res);
            }
            certify_with(goal, hyps, ints, source, opts).map_err(|e| {
                KernelError::msg(format!(
                    "Axiom A7 solver disagreement on {goal}: external solver {solver} returned unsat, while in-process prover could not certify a replayable proof: {e}"
                ))
            })
        }
        ExternalVerdict::Unknown => certify_with(goal, hyps, ints, source, opts),
    }
}

/// Wraps a replayed v4 CBOR payload in a `Certificate` header.
pub fn new_certificate(
    goal: &str,
    hyps: &[String],
    payload: Vec<u8>,
    source: Hash,
) -> Certificate {
    Certificate {
        version: 1,
        source,
        goal: Hash::bytes(goal.as_bytes()),
        solver: CERT_SOLVER.to_string(),
        proof: payload,
        checker: CERT_CHECKER.to_string(),
        env_digest: cert_env_digest(goal, hyps),
    }
}

/// Renames declarations inside a certificate's payload (used when qualifying imported modules).
pub fn rename_certificate(
    c: &Certificate,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> Certificate {
    let Ok(CborValue::Map(entries)) = CborValue::decode_canonical(&c.proof) else {
        return c.clone();
    };
    let get = |k: &str| -> Option<&CborValue> {
        entries.iter().find_map(|(ek, ev)| match ek {
            CborValue::Text(s) if s == k => Some(ev),
            _ => None,
        })
    };
    let Some(CborValue::Text(old_goal)) = get("goal") else {
        return c.clone();
    };
    let Some(CborValue::Array(old_hyps_v)) = get("hyps") else {
        return c.clone();
    };
    let mut old_hyps = Vec::with_capacity(old_hyps_v.len());
    for h in old_hyps_v {
        let CborValue::Text(s) = h else {
            return c.clone();
        };
        old_hyps.push(s.clone());
    }

    let new_goal = rename_formula_text(old_goal, ren, bound);
    let mut same = new_goal == *old_goal;
    let mut new_hyps = Vec::with_capacity(old_hyps.len());
    for h in &old_hyps {
        let nh = rename_formula_text(h, ren, bound);
        same &= nh == *h;
        new_hyps.push(nh);
    }
    if same {
        return c.clone();
    }

    let ren_term = |v: &CborValue| -> CborValue {
        match v {
            CborValue::Text(s) if !s.is_empty() => {
                if let Ok(l) = parse_lin_text(s) {
                    CborValue::Text(rename_lin_bound(&l, ren, bound).to_string())
                } else {
                    v.clone()
                }
            }
            _ => v.clone(),
        }
    };
    let ren_terms = |v: &CborValue| -> CborValue {
        match v {
            CborValue::Array(items) => CborValue::Array(items.iter().map(ren_term).collect()),
            _ => v.clone(),
        }
    };
    fn ren_tree(
        v: &CborValue,
        ren: &DetHashMap<String, String>,
        bound: &DetHashSet<String>,
    ) -> CborValue {
        let CborValue::Array(node) = v else {
            return v.clone();
        };
        let Some(CborValue::Uint(kind)) = node.first() else {
            return v.clone();
        };
        let mut out = node.clone();
        match (*kind, node.len()) {
            (1, 3) => out[2] = ren_tree(&node[2], ren, bound),
            (2, 4) => {
                if let CborValue::Text(s) = &node[1]
                    && let Ok(l) = parse_lin_text(s)
                {
                    out[1] = CborValue::Text(rename_lin_bound(&l, ren, bound).to_string());
                }
                out[2] = ren_tree(&node[2], ren, bound);
                out[3] = ren_tree(&node[3], ren, bound);
            }
            (3, 3) => {
                if let CborValue::Array(kids) = &node[2] {
                    out[2] = CborValue::Array(
                        kids.iter().map(|k| ren_tree(k, ren, bound)).collect(),
                    );
                }
            }
            _ => {}
        }
        CborValue::Array(out)
    }

    let mut new_entries = Vec::with_capacity(entries.len());
    for (k, v) in &entries {
        let CborValue::Text(ks) = k else {
            new_entries.push((k.clone(), v.clone()));
            continue;
        };
        let nv = match ks.as_str() {
            "goal" => CborValue::Text(new_goal.clone()),
            "hyps" => CborValue::Array(new_hyps.iter().map(|h| CborValue::Text(h.clone())).collect()),
            "steps" => match v {
                CborValue::Array(steps) => {
                    CborValue::Array(steps.iter().map(ren_terms).collect())
                }
                _ => v.clone(),
            },
            "cong" => match v {
                CborValue::Array(cong) => CborValue::Array(cong.iter().map(ren_terms).collect()),
                _ => v.clone(),
            },
            "lemmas" => match v {
                CborValue::Array(lemmas) => CborValue::Array(
                    lemmas
                        .iter()
                        .map(|l| match l {
                            CborValue::Array(parts) if parts.len() == 4 => CborValue::Array(vec![
                                ren_term(&parts[0]),
                                ren_term(&parts[1]),
                                ren_tree(&parts[2], ren, bound),
                                ren_tree(&parts[3], ren, bound),
                            ]),
                            _ => l.clone(),
                        })
                        .collect(),
                ),
                _ => v.clone(),
            },
            "tree" => ren_tree(v, ren, bound),
            _ => v.clone(),
        };
        new_entries.push((k.clone(), nv));
    }

    let mut r = c.clone();
    r.proof = CborValue::Map(new_entries).encode_canonical();
    r.goal = Hash::bytes(new_goal.as_bytes());
    r.env_digest = cert_env_digest(&new_goal, &new_hyps);
    r
}

fn rename_formula_text(
    text: &str,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> String {
    let Ok(f) = parse_formula(text) else {
        return text.to_string();
    };
    let rf = rename_formula_bound(&f, ren, bound);
    rf.to_string()
}

pub fn rename_formula_bound(
    f: &Formula,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> Formula {
    let mut out = f.clone();
    if let Some(ref l) = f.left {
        out.left = Some(rename_lin_bound(l, ren, bound));
    }
    if let Some(ref r) = f.right {
        out.right = Some(rename_lin_bound(r, ren, bound));
    }
    out.args = f
        .args
        .iter()
        .map(|a| rename_formula_bound(a, ren, bound))
        .collect();
    out
}

pub fn rename_lin_bound(
    l: &LinExpr,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> LinExpr {
    let mut coeff = BTreeMap::new();
    for (k, &c) in &l.coeff {
        if c == 0 {
            continue;
        }
        let nk = rename_atom_key(k, ren, bound);
        let cur: i64 = coeff.get(&nk).copied().unwrap_or(0);
        let sum = cur.saturating_add(c);
        if sum == 0 {
            coeff.remove(&nk);
        } else {
            coeff.insert(nk, sum);
        }
    }
    LinExpr {
        const_val: l.const_val,
        coeff,
        terms: Vec::new(),
    }
}

fn rename_atom_key(
    key: &str,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> String {
    let factors = monomial_factors(key);
    if factors.len() > 1 {
        let mut renamed: Vec<String> = factors
            .into_iter()
            .map(|f| rename_atom_key(f, ren, bound))
            .collect();
        renamed.sort();
        return renamed.join("*");
    }
    if let Some((head, args)) = split_app(key) {
        let new_head = if !bound.contains(head) {
            ren.get(head).map(String::as_str).unwrap_or(head)
        } else {
            head
        };
        let new_args: Vec<String> = args
            .into_iter()
            .map(|a| {
                if let Ok(l) = parse_lin_text(a) {
                    rename_lin_bound(&l, ren, bound).to_string()
                } else {
                    a.to_string()
                }
            })
            .collect();
        return format!("{new_head}({})", new_args.join(","));
    }
    if !bound.contains(key)
        && let Some(new_name) = ren.get(key)
    {
        return new_name.clone();
    }
    key.to_string()
}
