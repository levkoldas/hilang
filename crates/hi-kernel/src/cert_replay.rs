//! Exact version-4 arithmetic certificate verifier and refutation tree replayer.
//!
//! Zero proof search: the kernel derives `H ∧ ¬φ` (+ Float ordinal ranges when `$ford(` appears),
//! replays quantifier grounding steps, congruence pairs, product lemmas, and exact arbitrary-precision
//! (`dashu_int::IBig`) Farkas / Chvátal-Gomory Cut / Integer Split / Case Split refutation trees.

use std::collections::BTreeMap;

use dashu_int::ops::{DivRemEuclid, Gcd, UnsignedAbs};
use dashu_int::{IBig, UBig};
use hi_base::det_map;
use hi_hash::{CborEncoder, CborValue, Hash};

use crate::ast::{Certificate, CompOp, Formula, KernelError, LinExpr, LogicOp};
use crate::formula::{
    FLOAT_ORD, atom_f, cert_term, conj, disj, float_facts, formula_value, is_const_lin, lin_atom,
    lin_const, mul_lin, negate_formula, parse_formula, parse_lin_text, single_atom, skolem_name,
    split_app, subst_formula,
};

pub const CERT_VERSION: u64 = 4;
pub const CERT_SOLVER: &str = "hilang-omega-v4";
pub const CERT_CHECKER: &str = "hilang-kernel-v4";
pub const MAX_TREE_NODES: usize = 1 << 14;
pub const REPLAY_BUDGET: i64 = (MAX_TREE_NODES * 4) as i64; // 65536
pub const MAX_CONGRUENCES: usize = 256;
pub const MAX_QUANTIFIER_INSTANCES: i64 = 64;
pub const MAX_GROUND_INSTANCES: usize = 4096;

// ---------------------------------------------------------------------------
// Exact Big-Integer Linear Rows (Σ c_i·a_i + c ≤ 0)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct IRow {
    coef: BTreeMap<String, IBig>,
    c: IBig,
}

impl IRow {
    fn from_lin(l: &LinExpr) -> Self {
        let mut coef = BTreeMap::new();
        for (k, &v) in &l.coeff {
            if v != 0 {
                coef.insert(k.clone(), IBig::from(v));
            }
        }
        Self {
            coef,
            c: IBig::from(l.const_val),
        }
    }

    fn contradiction(&self) -> bool {
        self.coef.is_empty() && self.c > IBig::ZERO
    }

    fn negated(&self) -> Self {
        let coef = self
            .coef
            .iter()
            .map(|(k, v)| (k.clone(), -v))
            .collect();
        Self {
            coef,
            c: -&self.c,
        }
    }

    /// Chvátal-Gomory tightening: divide atom coefficients by their gcd `g` and
    /// replace `c` with `⌈c / g⌉`.
    fn tighten(&mut self) {
        let mut g = UBig::ZERO;
        for v in self.coef.values() {
            g = g.gcd(v.unsigned_abs());
        }
        if g == UBig::ZERO || g == UBig::ONE {
            return;
        }
        let g_big = IBig::from(g);
        for v in self.coef.values_mut() {
            *v = &*v / &g_big;
        }
        let (q, rem) = (&self.c).div_rem_euclid(&g_big);
        self.c = if rem == UBig::ZERO { q } else { q + IBig::ONE };
    }
}

fn atom_rows(f: &Formula) -> Result<Vec<IRow>, KernelError> {
    let l = f
        .left
        .as_ref()
        .ok_or_else(|| KernelError::cert("malformed atom"))?;
    let r = f
        .right
        .as_ref()
        .ok_or_else(|| KernelError::cert("malformed atom"))?;
    let mut d = IRow::from_lin(l);
    let sub = IRow::from_lin(r);
    for (k, v) in sub.coef {
        let next = match d.coef.remove(&k) {
            Some(cur) => cur - v,
            None => -v,
        };
        if next != IBig::ZERO {
            d.coef.insert(k, next);
        }
    }
    d.c -= sub.c;
    match f.comp {
        CompOp::Le => Ok(vec![d]),
        CompOp::Lt => {
            d.c += IBig::ONE;
            Ok(vec![d])
        }
        CompOp::Ge => Ok(vec![d.negated()]),
        CompOp::Gt => {
            let mut neg = d.negated();
            neg.c += IBig::ONE;
            Ok(vec![neg])
        }
        CompOp::Eq => {
            let neg = d.negated();
            Ok(vec![d, neg])
        }
        CompOp::Ne => Err(KernelError::cert("unexpected disequality in atom_rows")),
    }
}

// ---------------------------------------------------------------------------
// Refutation Case State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct RState {
    rows: Vec<IRow>,
    pend: Vec<Vec<Formula>>,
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
                self.rows.push(IRow {
                    coef: BTreeMap::new(),
                    c: IBig::ONE,
                });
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
                        .ok_or_else(|| KernelError::cert("malformed atom"))?;
                    let r = f
                        .right
                        .as_ref()
                        .ok_or_else(|| KernelError::cert("malformed atom"))?;
                    self.pend.push(vec![
                        atom_f(l.clone(), CompOp::Lt, r.clone()),
                        atom_f(l.clone(), CompOp::Gt, r.clone()),
                    ]);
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
                    self.pend.push(f.args.clone());
                    Ok(())
                }
            },
            _ => Err(KernelError::cert(format!(
                "{f} is not a quantifier-free formula"
            ))),
        }
    }

    fn case_of(&self, d: usize, j: usize) -> Result<Self, KernelError> {
        let alts = &self.pend[d];
        let mut next_pend = Vec::with_capacity(self.pend.len() - 1);
        next_pend.extend_from_slice(&self.pend[..d]);
        next_pend.extend_from_slice(&self.pend[d + 1..]);
        let mut next = Self {
            rows: self.rows.clone(),
            pend: next_pend,
        };
        next.assume_in_place(&alts[j])?;
        Ok(next)
    }
}

// ---------------------------------------------------------------------------
// Quantifier Grounding Replay
// ---------------------------------------------------------------------------

struct Grounder<'a> {
    steps: &'a [CborValue],
    next: usize,
    witnesses: usize,
    instances: usize,
}

impl<'a> Grounder<'a> {
    fn new(steps: &'a [CborValue]) -> Self {
        Self {
            steps,
            next: 0,
            witnesses: 0,
            instances: 0,
        }
    }

    fn take_step(&mut self) -> Result<&'a CborValue, KernelError> {
        let step = self
            .steps
            .get(self.next)
            .ok_or_else(|| KernelError::cert("certificate has too few quantifier steps"))?;
        self.next += 1;
        Ok(step)
    }

    fn step_exists(&mut self) -> Result<bool, KernelError> {
        match self.take_step()? {
            CborValue::Uint(0) => Ok(false),
            CborValue::Uint(1) => Ok(true),
            _ => Err(KernelError::cert(
                "an existential step is 0 (witness) or 1 (expansion)",
            )),
        }
    }

    fn step_forall(&mut self) -> Result<Vec<LinExpr>, KernelError> {
        let texts = cbor_text_list(self.take_step()?).map_err(|_| {
            KernelError::cert("a universal step lists its instantiation terms")
        })?;
        texts.iter().map(|t| cert_term(t)).collect()
    }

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
                let ts = self.step_forall()?;
                self.instances += ts.len();
                if self.instances > MAX_GROUND_INSTANCES {
                    return Err(KernelError::cert("too many quantifier instances"));
                }
                let mut parts = Vec::with_capacity(ts.len());
                for t in &ts {
                    let inst = instantiate_universal(f, t)?;
                    parts.push(self.full(&inst)?);
                }
                Ok(conj(parts))
            }
            LogicOp::Not => Err(KernelError::cert("negation in a refuted formula")),
            _ => Ok(f.clone()),
        }
    }

    fn open(&mut self, q: &Formula) -> Result<Formula, KernelError> {
        let expand = self.step_exists()?;
        if expand {
            let (lo, hi) = literal_range(q).ok_or_else(|| {
                KernelError::cert(
                    "only an existential over a literal range of at most 64 values expands",
                )
            })?;
            let count = if hi < lo { 0 } else { (hi - lo + 1) as usize };
            self.instances += count;
            if self.instances > MAX_GROUND_INSTANCES {
                return Err(KernelError::cert("too many quantifier instances"));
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
    if let Some(lo) = &q.left {
        out.push(atom_f(lo.clone(), CompOp::Le, t.clone()));
    }
    if let Some(hi) = &q.right {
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

// ---------------------------------------------------------------------------
// Congruence & Product Lemma Replay
// ---------------------------------------------------------------------------

fn congruence_formula(a_text: &str, b_text: &str) -> Result<Formula, KernelError> {
    let parse_app = |text: &str| -> Result<(String, String, Vec<String>), KernelError> {
        let l = cert_term(text)?;
        let k = single_atom(&l).ok_or_else(|| {
            KernelError::cert(format!("congruence names {text:?}, which is not an application"))
        })?;
        let (head, args) = split_app(k).ok_or_else(|| {
            KernelError::cert(format!("congruence names {text:?}, which is not an application"))
        })?;
        Ok((
            k.to_string(),
            head.to_string(),
            args.into_iter().map(str::to_string).collect(),
        ))
    };
    let (a, ha, as_args) = parse_app(a_text)?;
    let (b, hb, bs_args) = parse_app(b_text)?;
    if ha != hb || as_args.len() != bs_args.len() || a == b {
        return Err(KernelError::cert(format!(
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

fn replay_lemma(
    v: &CborValue,
    base: &RState,
    budget: &mut i64,
) -> Result<Formula, KernelError> {
    let CborValue::Array(parts) = v else {
        return Err(KernelError::cert("malformed lemma"));
    };
    if parts.len() != 4 {
        return Err(KernelError::cert("malformed lemma"));
    }
    let (CborValue::Text(u_text), CborValue::Text(v_text)) = (&parts[0], &parts[1]) else {
        return Err(KernelError::cert("malformed lemma"));
    };
    let u = cert_term(u_text)?;
    let prod = if v_text.is_empty() {
        mul_lin(&u, &u)?
    } else {
        let v_lin = cert_term(v_text)?;
        for (i, x) in [&u, &v_lin].iter().enumerate() {
            let mut s = base.clone();
            s.assume_in_place(&atom_f((*x).clone(), CompOp::Lt, lin_const(0)))?;
            replay_tree(&parts[2 + i], &s, budget).map_err(|e| {
                KernelError::cert(format!("lemma premise {x} ≥ 0: {e}"))
            })?;
        }
        mul_lin(&u, &v_lin)?
    };
    Ok(atom_f(prod, CompOp::Ge, lin_const(0)))
}

// ---------------------------------------------------------------------------
// Refutation Tree Replay
// ---------------------------------------------------------------------------

fn replay_tree(v: &CborValue, s: &RState, budget: &mut i64) -> Result<(), KernelError> {
    *budget -= 1;
    if *budget < 0 {
        return Err(KernelError::cert("refutation tree too large"));
    }
    let CborValue::Array(node) = v else {
        return Err(KernelError::cert("malformed refutation node"));
    };
    let Some(CborValue::Uint(kind)) = node.first() else {
        return Err(KernelError::cert("malformed refutation node"));
    };
    match (*kind, node.len()) {
        // [0, [[i, λ]...]] : Farkas combination
        (0, 2) => {
            let sum = combination(&node[1], &s.rows)?;
            if !sum.contradiction() {
                return Err(KernelError::cert(
                    "refutation does not derive a contradiction",
                ));
            }
            Ok(())
        }
        // [1, [[i, λ]...], child] : Chvátal-Gomory Cut
        (1, 3) => {
            let mut sum = combination(&node[1], &s.rows)?;
            sum.tighten();
            replay_tree(&node[2], &s.with_row(sum), budget)
        }
        // [2, e, child_le, child_ge] : Integer Split
        (2, 4) => {
            let CborValue::Text(text) = &node[1] else {
                return Err(KernelError::cert("malformed split"));
            };
            let e = cert_term(text)?;
            let le = IRow::from_lin(&e);
            let mut ge = le.negated();
            ge.c += IBig::ONE;
            replay_tree(&node[2], &s.with_row(le), budget)?;
            replay_tree(&node[3], &s.with_row(ge), budget)
        }
        // [3, d, [child_0...]] : Case Split on open disjunction d
        (3, 3) => {
            let CborValue::Uint(d_u64) = node[1] else {
                return Err(KernelError::cert(
                    "case split on a disjunction the case does not have",
                ));
            };
            let d = usize::try_from(d_u64).unwrap_or(usize::MAX);
            if d >= s.pend.len() {
                return Err(KernelError::cert(
                    "case split on a disjunction the case does not have",
                ));
            }
            let CborValue::Array(kids) = &node[2] else {
                return Err(KernelError::cert("a case split refutes every disjunct"));
            };
            if kids.len() != s.pend[d].len() {
                return Err(KernelError::cert("a case split refutes every disjunct"));
            }
            for (j, k) in kids.iter().enumerate() {
                let c = s.case_of(d, j)?;
                replay_tree(k, &c, budget)?;
            }
            Ok(())
        }
        _ => Err(KernelError::cert("unknown refutation node")),
    }
}

fn combination(v: &CborValue, rows: &[IRow]) -> Result<IRow, KernelError> {
    let CborValue::Array(pairs) = v else {
        return Err(KernelError::cert("malformed multipliers"));
    };
    if pairs.is_empty() {
        return Err(KernelError::cert("malformed multipliers"));
    }
    let mut sum = IRow {
        coef: BTreeMap::new(),
        c: IBig::ZERO,
    };
    for p in pairs {
        let CborValue::Array(pair) = p else {
            return Err(KernelError::cert("malformed multiplier"));
        };
        if pair.len() != 2 {
            return Err(KernelError::cert("malformed multiplier"));
        }
        let CborValue::Uint(idx_u64) = pair[0] else {
            return Err(KernelError::cert("refutation multiplier out of range"));
        };
        let idx = usize::try_from(idx_u64).unwrap_or(usize::MAX);
        let Some(row) = rows.get(idx) else {
            return Err(KernelError::cert("refutation multiplier out of range"));
        };
        let w = match pair[1] {
            CborValue::Uint(u) if u > 0 => IBig::from(u),
            _ => return Err(KernelError::cert("refutation multiplier out of range")),
        };
        for (k, x) in &row.coef {
            let scaled = x * &w;
            let next = match sum.coef.remove(k) {
                Some(cur) => cur + scaled,
                None => scaled,
            };
            if next != IBig::ZERO {
                sum.coef.insert(k.clone(), next);
            }
        }
        sum.c += &row.c * &w;
    }
    Ok(sum)
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Computes the canonical environment digest of `(goal, hyps)`.
pub fn cert_env_digest(goal: &str, hyps: &[String]) -> Hash {
    Hash::from_cbor(|e: &mut CborEncoder| {
        // Canonical key order: "goal" (len 4) < "hyps" (len 4, 'g' < 'h').
        e.map(2);
        e.text("goal");
        e.text(goal);
        e.text("hyps");
        e.array(hyps.len());
        for h in hyps {
            e.text(h);
        }
    })
}

/// Extracts the hypothesis list embedded inside a v4 certificate payload.
pub fn certificate_hyps(payload: &[u8]) -> Result<Vec<String>, KernelError> {
    let v = CborValue::decode_canonical(payload)
        .map_err(|e| KernelError::cert(format!("certificate payload: {e}")))?;
    let m = cbor_as_map(&v)?;
    let hyps = map_get(m, "hyps")
        .ok_or_else(|| KernelError::cert("certificate list is malformed"))?;
    cbor_text_list(hyps)
}

/// Re-verifies a `Certificate` header, goal hash, env digest, and replays its v4 proof payload.
pub fn verify_certificate(
    c: &Certificate,
    goal: &str,
    hyps: &[String],
) -> Result<(), KernelError> {
    if c.version != 1 {
        return Err(KernelError::cert("unsupported certificate version"));
    }
    if c.solver.is_empty() || c.checker.is_empty() {
        return Err(KernelError::cert("certificate missing solver or checker"));
    }
    if c.goal != Hash::bytes(goal.as_bytes()) {
        return Err(KernelError::cert("certificate goal mismatch"));
    }
    if c.proof.is_empty() {
        return Err(KernelError::cert("empty proof payload"));
    }
    if c.env_digest != cert_env_digest(goal, hyps) {
        return Err(KernelError::cert(
            "certificate environment digest does not match its hypotheses",
        ));
    }
    replay_certificate(&c.proof, goal, hyps)
}

/// Replays a version-4 CBOR proof payload against the exact `goal` and `hyps`.
pub fn replay_certificate(
    payload: &[u8],
    goal: &str,
    hyps: &[String],
) -> Result<(), KernelError> {
    let v = CborValue::decode_canonical(payload)
        .map_err(|e| KernelError::cert(format!("certificate payload: {e}")))?;
    let m = cbor_as_map(&v)?;
    match map_get(m, "version") {
        Some(CborValue::Uint(ver)) if *ver == CERT_VERSION => {}
        _ => return Err(KernelError::cert("unsupported certificate proof version")),
    }
    match map_get(m, "goal") {
        Some(CborValue::Text(g)) if g == goal => {}
        Some(CborValue::Text(g)) => {
            return Err(KernelError::cert(format!(
                "certificate proves {g:?}, not {goal:?}"
            )));
        }
        _ => return Err(KernelError::cert("certificate goal is malformed")),
    }
    let embedded = cbor_text_list(
        map_get(m, "hyps").ok_or_else(|| KernelError::cert("certificate list is malformed"))?,
    )?;
    if embedded != hyps {
        return Err(KernelError::cert(
            "certificate hypotheses differ from the obligation's",
        ));
    }
    let problem = refutation(goal, hyps)?;
    let Some(CborValue::Array(steps)) = map_get(m, "steps") else {
        return Err(KernelError::cert("certificate quantifier steps are malformed"));
    };
    let mut grounder = Grounder::new(steps);
    let mut facts = grounder.ground(&problem)?;
    if grounder.next != steps.len() {
        return Err(KernelError::cert(
            "certificate has quantifier steps no quantifier takes",
        ));
    }
    let Some(CborValue::Array(cong)) = map_get(m, "cong") else {
        return Err(KernelError::cert("certificate congruences are malformed"));
    };
    if cong.len() > MAX_CONGRUENCES {
        return Err(KernelError::cert("certificate congruences are malformed"));
    }
    for c in cong {
        let pair = cbor_text_list(c)?;
        if pair.len() != 2 {
            return Err(KernelError::cert("a congruence names two applications"));
        }
        facts.push(congruence_formula(&pair[0], &pair[1])?);
    }
    let base = RState::from_formulas(&facts)?;
    let mut budget = REPLAY_BUDGET;
    let Some(CborValue::Array(lemmas)) = map_get(m, "lemmas") else {
        return Err(KernelError::cert("certificate lemmas are malformed"));
    };
    let mut state = base.clone();
    for l in lemmas {
        let fact = replay_lemma(l, &base, &mut budget)?;
        state.assume_in_place(&fact)?;
    }
    let tree = map_get(m, "tree").ok_or_else(|| KernelError::cert("malformed refutation node"))?;
    replay_tree(tree, &state, &mut budget)
}

fn refutation(goal: &str, hyps: &[String]) -> Result<Vec<Formula>, KernelError> {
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

fn cbor_as_map(v: &CborValue) -> Result<&[(CborValue, CborValue)], KernelError> {
    match v {
        CborValue::Map(entries) => Ok(entries),
        _ => Err(KernelError::cert("certificate payload is not a map")),
    }
}

fn map_get<'a>(entries: &'a [(CborValue, CborValue)], key: &str) -> Option<&'a CborValue> {
    entries.iter().find_map(|(k, v)| match k {
        CborValue::Text(s) if s == key => Some(v),
        _ => None,
    })
}

fn cbor_text_list(v: &CborValue) -> Result<Vec<String>, KernelError> {
    let CborValue::Array(items) = v else {
        return Err(KernelError::cert("certificate list is malformed"));
    };
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match it {
            CborValue::Text(s) => out.push(s.clone()),
            _ => return Err(KernelError::cert("certificate text is malformed")),
        }
    }
    Ok(out)
}
