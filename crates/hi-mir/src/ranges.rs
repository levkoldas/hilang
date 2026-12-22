//! Integer range analysis (Cousot & Cousot interval abstract interpretation
//! with widening/narrowing, ABCD dominating-branch refinement, and edge-specific
//! phi branch refinement) for overflow-check elimination, redundant
//! branch/comparison folding, unreachable-block pruning, and independent
//! post-fixpoint `ranges` certificate generation & checking.

use hi_base::{DetHashMap, det_map};
use hi_hash::Hash;

use crate::cfg::{CfgInfo, remove_unreachable_blocks};
use crate::ops::{is_checked_op, max_vreg, wrapping};
use crate::text::{format_function, parse_function};
use crate::types::{
    Cond, Function, Inst, Opcode, REL_RANGES, Report, RuleClaim, Term, TermKind, Value,
};

/// Signed 64-bit interval `[lo, hi]`; `lo > hi` represents empty (bottom).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: i64,
    pub hi: i64,
}

impl Interval {
    pub const FULL: Self = Self {
        lo: i64::MIN,
        hi: i64::MAX,
    };
    pub const EMPTY: Self = Self { lo: 1, hi: 0 };

    #[inline]
    pub const fn point(v: i64) -> Self {
        Self { lo: v, hi: v }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            lo: if self.lo < other.lo { self.lo } else { other.lo },
            hi: if self.hi > other.hi { self.hi } else { other.hi },
        }
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            lo: if self.lo > other.lo { self.lo } else { other.lo },
            hi: if self.hi < other.hi { self.hi } else { other.hi },
        }
    }

    /// Standard interval widening: if an endpoint grows, jump to infinity.
    #[inline]
    pub const fn widen(self, next: Self) -> Self {
        if self.is_empty() {
            return next;
        }
        if next.is_empty() {
            return self;
        }
        Self {
            lo: if next.lo < self.lo { i64::MIN } else { self.lo },
            hi: if next.hi > self.hi { i64::MAX } else { self.hi },
        }
    }

    /// Returns true if `self ⊆ other`.
    #[inline]
    pub const fn subset_of(self, other: Self) -> bool {
        if self.is_empty() {
            return true;
        }
        if other.is_empty() {
            return false;
        }
        self.lo >= other.lo && self.hi <= other.hi
    }
}

fn exact_arith_range(op: Opcode, a: Interval, b: Interval) -> Option<(i128, i128)> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let (alo, ahi) = (a.lo as i128, a.hi as i128);
    let (blo, bhi) = (b.lo as i128, b.hi as i128);
    Some(match wrapping(op) {
        Opcode::Add => (alo + blo, ahi + bhi),
        Opcode::Sub => (alo - bhi, ahi - blo),
        Opcode::Mul => {
            let p1 = alo * blo;
            let p2 = alo * bhi;
            let p3 = ahi * blo;
            let p4 = ahi * bhi;
            let lo = p1.min(p2).min(p3).min(p4);
            let hi = p1.max(p2).max(p3).max(p4);
            (lo, hi)
        }
        _ => return None,
    })
}

fn fits_i64(lo: i128, hi: i128) -> bool {
    lo >= i64::MIN as i128 && hi <= i64::MAX as i128
}

fn clamp_i64(lo: i128, hi: i128) -> Interval {
    if lo > i64::MAX as i128 || hi < i64::MIN as i128 {
        return Interval::EMPTY;
    }
    Interval {
        lo: lo.max(i64::MIN as i128) as i64,
        hi: hi.min(i64::MAX as i128) as i64,
    }
}

/// Refines interval `r` knowing `x cmp other` holds.
fn refine_cond(r: Interval, cmp: Cond, other: Interval) -> Interval {
    if r.is_empty() || other.is_empty() {
        return Interval::EMPTY;
    }
    match cmp {
        Cond::Eq => r.intersect(other),
        Cond::Lt => {
            if other.hi == i64::MIN {
                Interval::EMPTY
            } else {
                r.intersect(Interval {
                    lo: i64::MIN,
                    hi: other.hi - 1,
                })
            }
        }
        Cond::Le => r.intersect(Interval {
            lo: i64::MIN,
            hi: other.hi,
        }),
        Cond::Gt => {
            if other.lo == i64::MAX {
                Interval::EMPTY
            } else {
                r.intersect(Interval {
                    lo: other.lo + 1,
                    hi: i64::MAX,
                })
            }
        }
        Cond::Ge => r.intersect(Interval {
            lo: other.lo,
            hi: i64::MAX,
        }),
        Cond::Ne => {
            if other.lo == other.hi {
                let c = other.lo;
                if r.lo == c && r.hi == c {
                    return Interval::EMPTY;
                }
                if r.lo == c {
                    return Interval { lo: c + 1, hi: r.hi };
                }
                if r.hi == c {
                    return Interval { lo: r.lo, hi: c - 1 };
                }
            }
            r
        }
        Cond::NZ => refine_cond(r, Cond::Ne, Interval::point(0)),
        Cond::TestZ | Cond::TestNZ => r,
    }
}

/// Decides `a cmp b` statically if intervals are disjoint / completely ordered.
fn decide_cond(cmp: Cond, a: Interval, b: Interval) -> Option<bool> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    match cmp {
        Cond::Eq => {
            if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo {
                Some(true)
            } else if a.hi < b.lo || b.hi < a.lo {
                Some(false)
            } else {
                None
            }
        }
        Cond::Ne => decide_cond(Cond::Eq, a, b).map(|v| !v),
        Cond::Lt => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        Cond::Le => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        Cond::Gt => decide_cond(Cond::Lt, b, a),
        Cond::Ge => decide_cond(Cond::Le, b, a),
        Cond::NZ => decide_cond(Cond::Ne, a, Interval::point(0)),
        Cond::TestZ | Cond::TestNZ => None,
    }
}

/// A branch edge constraint `(lhs_vreg, cmp, rhs)` that holds along an edge or at a block.
#[derive(Debug, Clone, Copy)]
struct BranchFact {
    lhs: u32,
    cmp: Cond,
    rhs: Value,
}

fn edge_branch_facts(term: &Term, target_lbl: &str) -> Vec<BranchFact> {
    let mut out = Vec::new();
    if term.kind != TermKind::If {
        return out;
    }
    let cmp = if term.then_label == target_lbl && term.else_label != target_lbl {
        term.cmp
    } else if term.else_label == target_lbl && term.then_label != target_lbl {
        match term.cmp.inverse() {
            Some(inv) => inv,
            None if term.cmp == Cond::NZ => Cond::Eq,
            None => return out,
        }
    } else {
        return out;
    };
    if let Value::VReg(id) = term.a {
        let rhs = if cmp == Cond::NZ {
            Value::Imm(0)
        } else {
            term.b
        };
        out.push(BranchFact { lhs: id, cmp, rhs });
    }
    if cmp != Cond::NZ
        && let Value::VReg(id) = term.b
    {
        out.push(BranchFact {
            lhs: id,
            cmp: cmp.swapped(),
            rhs: term.a,
        });
    }
    out
}

/// Computes per-block dominating branch facts (edge `p -> s` where `p` is the sole
/// predecessor of `s`, so any block dominated by `s` inherits the branch predicate).
fn collect_dominating_facts(func: &Function, cfg: &CfgInfo) -> Vec<Vec<BranchFact>> {
    let n = func.blocks.len();
    let mut edge_facts: Vec<Vec<BranchFact>> = vec![Vec::new(); n];
    for &p in &cfg.rpo {
        let term = &func.blocks[p].term;
        if term.kind != TermKind::If {
            continue;
        }
        for target_lbl in [&term.then_label, &term.else_label] {
            let Some(&ti) = cfg.index.get(target_lbl) else {
                continue;
            };
            if cfg.pred[ti].len() != 1 {
                continue;
            }
            edge_facts[ti].extend(edge_branch_facts(term, target_lbl));
        }
    }

    let mut dom_facts: Vec<Vec<BranchFact>> = vec![Vec::new(); n];
    for &b in &cfg.rpo {
        let mut fs = if b != 0 && cfg.idom[b] != usize::MAX {
            dom_facts[cfg.idom[b]].clone()
        } else {
            Vec::new()
        };
        fs.extend_from_slice(&edge_facts[b]);
        dom_facts[b] = fs;
    }
    dom_facts
}

fn lookup_with_facts(
    ranges: &[Interval],
    facts: &[BranchFact],
    extra: &[BranchFact],
    v: Value,
) -> Interval {
    match v {
        Value::Imm(c) => Interval::point(c as i64),
        Value::VReg(id) => {
            let mut r = ranges.get(id as usize).copied().unwrap_or(Interval::FULL);
            if r.is_empty() {
                return r;
            }
            for f in facts.iter().chain(extra.iter()) {
                if f.lhs == id {
                    let rhs_r = match f.rhs {
                        Value::Imm(c) => Interval::point(c as i64),
                        Value::VReg(rid) => {
                            ranges.get(rid as usize).copied().unwrap_or(Interval::FULL)
                        }
                        _ => Interval::FULL,
                    };
                    if !rhs_r.is_empty() {
                        r = refine_cond(r, f.cmp, rhs_r);
                    }
                }
            }
            r
        }
        _ => Interval::FULL,
    }
}

fn eval_inst_interval(
    inst: &Inst,
    get: &dyn Fn(Value) -> Interval,
    phi_get: &dyn Fn(&str, Value) -> Interval,
) -> Interval {
    match inst.op {
        Opcode::Mov => get(inst.a),
        Opcode::Add | Opcode::Sub | Opcode::Mul => {
            if let Some((lo, hi)) = exact_arith_range(inst.op, get(inst.a), get(inst.b))
                && fits_i64(lo, hi)
            {
                return Interval {
                    lo: lo as i64,
                    hi: hi as i64,
                };
            }
            Interval::FULL
        }
        Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => {
            if let Some((lo, hi)) = exact_arith_range(inst.op, get(inst.a), get(inst.b)) {
                return clamp_i64(lo, hi);
            }
            Interval::FULL
        }
        Opcode::And => {
            let a = get(inst.a);
            let b = get(inst.b);
            if a.lo >= 0 && b.lo >= 0 {
                return Interval {
                    lo: 0,
                    hi: a.hi.min(b.hi),
                };
            }
            if let Value::Imm(mask) = inst.b
                && (mask as i64) >= 0
            {
                return Interval {
                    lo: 0,
                    hi: mask as i64,
                };
            }
            if let Value::Imm(mask) = inst.a
                && (mask as i64) >= 0
            {
                return Interval {
                    lo: 0,
                    hi: mask as i64,
                };
            }
            Interval::FULL
        }
        Opcode::Sar => {
            let a = get(inst.a);
            if let Value::Imm(sh) = inst.b {
                let s = (sh & 63) as u32;
                return Interval {
                    lo: a.lo >> s,
                    hi: a.hi >> s,
                };
            }
            Interval::FULL
        }
        Opcode::Shl => {
            let a = get(inst.a);
            if let Value::Imm(sh) = inst.b
                && sh < 63
            {
                let factor = 1i128 << sh;
                let lo = (a.lo as i128) * factor;
                let hi = (a.hi as i128) * factor;
                if fits_i64(lo, hi) {
                    return Interval {
                        lo: lo as i64,
                        hi: hi as i64,
                    };
                }
            }
            Interval::FULL
        }
        Opcode::Popcnt | Opcode::Clz | Opcode::Ctz => Interval { lo: 0, hi: 64 },
        Opcode::LoadByte => Interval { lo: 0, hi: 255 },
        Opcode::SetEq
        | Opcode::SetNe
        | Opcode::SetLt
        | Opcode::SetLe
        | Opcode::SetGt
        | Opcode::SetGe
        | Opcode::FEq
        | Opcode::FNe
        | Opcode::FLt
        | Opcode::FLe => Interval { lo: 0, hi: 1 },
        Opcode::Select => get(inst.c).union(get(inst.d)),
        Opcode::Phi => {
            let mut acc = Interval::EMPTY;
            for arg in inst.phi_args() {
                acc = acc.union(phi_get(&arg.pred, arg.value));
            }
            acc
        }
        _ => Interval::FULL,
    }
}

/// Computes SSA intervals with widening + narrowing + dominating & edge-specific phi branch facts.
pub fn compute_ranges(func: &Function, narrowing_cap: usize, rep: &mut Report) -> Vec<Interval> {
    let n_regs = max_vreg(func) as usize + 1;
    let mut ranges = vec![Interval::EMPTY; n_regs];
    if func.blocks.is_empty() {
        return ranges;
    }
    let cfg = CfgInfo::analyze(func);
    let dom_facts = collect_dominating_facts(func, &cfg);

    let phi_lookup = |ranges: &[Interval], bi: usize, pred: &str, v: Value| -> Interval {
        let Some(&pbi) = cfg.index.get(pred) else {
            return lookup_with_facts(ranges, &dom_facts[bi], &[], v);
        };
        let extra = edge_branch_facts(&func.blocks[pbi].term, &func.blocks[bi].label);
        lookup_with_facts(ranges, &dom_facts[pbi], &extra, v)
    };

    // Ascending phase with widening at phis after 2 iterations.
    let mut iter = 0usize;
    loop {
        iter += 1;
        let widen = iter > 2;
        let mut changed = false;
        for &bi in &cfg.rpo {
            let b = &func.blocks[bi];
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                let r = eval_inst_interval(
                    inst,
                    &|v| lookup_with_facts(&ranges, &dom_facts[bi], &[], v),
                    &|pred, v| phi_lookup(&ranges, bi, pred, v),
                );
                let next = if inst.op == Opcode::Phi && widen {
                    ranges[dst as usize].widen(r)
                } else {
                    ranges[dst as usize].union(r)
                };
                if next != ranges[dst as usize] {
                    ranges[dst as usize] = next;
                    changed = true;
                }
            }
        }
        if !changed || iter >= 16 {
            break;
        }
    }

    // Descending narrowing phase (capped by `narrowing_cap`).
    let mut narrow_rounds = 0usize;
    loop {
        if narrow_rounds >= narrowing_cap {
            rep.range_narrowing_capped += 1;
            break;
        }
        narrow_rounds += 1;
        let mut changed = false;
        for &bi in &cfg.rpo {
            let b = &func.blocks[bi];
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                let r = eval_inst_interval(
                    inst,
                    &|v| lookup_with_facts(&ranges, &dom_facts[bi], &[], v),
                    &|pred, v| phi_lookup(&ranges, bi, pred, v),
                );
                let narrowed = ranges[dst as usize].intersect(r);
                if !narrowed.is_empty() && narrowed != ranges[dst as usize] {
                    ranges[dst as usize] = narrowed;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Ensure post-fixpoint closure after narrowing cap: widen any instruction whose
    // re-evaluation exceeds the narrowed interval so the invariant is always a valid
    // post-fixpoint (soundness for independent certificate verification!).
    loop {
        let mut bumped = false;
        for &bi in &cfg.rpo {
            for inst in &func.blocks[bi].insts {
                let Value::VReg(dst) = inst.dst else { continue };
                let r = eval_inst_interval(
                    inst,
                    &|v| lookup_with_facts(&ranges, &dom_facts[bi], &[], v),
                    &|pred, v| phi_lookup(&ranges, bi, pred, v),
                );
                let joined = ranges[dst as usize].union(r);
                if joined != ranges[dst as usize] {
                    ranges[dst as usize] = joined;
                    bumped = true;
                }
            }
        }
        if !bumped {
            break;
        }
    }

    ranges
}

fn encode_invariant(ranges: &[Interval]) -> Vec<u8> {
    let mut out = Vec::new();
    for (id, &r) in ranges.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        hi_cert::encode_uvarint(&mut out, id as u64);
        out.extend_from_slice(&r.lo.to_le_bytes());
        out.extend_from_slice(&r.hi.to_le_bytes());
    }
    out
}

fn decode_uvarint(b: &[u8]) -> Result<(u64, usize), &'static str> {
    let mut x = 0u64;
    let mut shift = 0u32;
    for (i, &byte) in b.iter().enumerate() {
        if i == 10 {
            return Err("varint overflow");
        }
        if byte < 0x80 {
            if i == 9 && byte > 1 {
                return Err("varint overflow");
            }
            return Ok((x | ((byte as u64) << shift), i + 1));
        }
        x |= ((byte & 0x7f) as u64) << shift;
        shift += 7;
    }
    Err("truncated varint")
}

fn decode_invariant(mut raw: &[u8], n_regs: usize) -> Result<Vec<Interval>, hi_cert::CertError> {
    let mut ranges = vec![Interval::EMPTY; n_regs];
    let mut prev: isize = -1;
    while !raw.is_empty() {
        let (id_u, consumed) = decode_uvarint(raw)
            .map_err(|_| hi_cert::CertError::External("ranges claim: bad invariant id".into()))?;
        raw = &raw[consumed..];
        if raw.len() < 16 {
            return Err(hi_cert::CertError::External(
                "ranges claim: truncated invariant interval".into(),
            ));
        }
        let lo = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let hi = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        raw = &raw[16..];
        if lo > hi {
            return Err(hi_cert::CertError::External(
                "ranges claim: empty interval in invariant".into(),
            ));
        }
        let id = id_u as usize;
        if (id as isize) <= prev || id >= n_regs {
            return Err(hi_cert::CertError::External(
                "ranges claim: out-of-order or out-of-range vreg in invariant".into(),
            ));
        }
        prev = id as isize;
        ranges[id] = Interval { lo, hi };
    }
    Ok(ranges)
}

/// Runs range analysis on `func`:
/// - Converts `AddChecked`/`SubChecked`/`MulChecked` proved in `[-2^63, 2^63)` to wrapping ops.
/// - Folds comparisons and conditional branches decided by the proven ranges.
/// - Prunes blocks made unreachable by folded branches.
/// - Emits a self-contained post-fixpoint `ranges` [`RuleClaim`] when changes occur.
pub fn optimize_ranges(func: &mut Function, narrowing_cap: usize, rep: &mut Report) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let before_text = format_function(func);
    let cfg = CfgInfo::analyze(func);
    let dom_facts = collect_dominating_facts(func, &cfg);
    let ranges = compute_ranges(func, narrowing_cap, rep);

    let mut changed = false;
    let mut folded_branch = false;
    for &bi in &cfg.rpo {
        let b = &mut func.blocks[bi];
        for inst in &mut b.insts {
            if is_checked_op(inst.op) {
                let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], inst.a);
                let rb = lookup_with_facts(&ranges, &dom_facts[bi], &[], inst.b);
                if let Some((lo, hi)) = exact_arith_range(inst.op, ra, rb)
                    && fits_i64(lo, hi)
                {
                    inst.op = wrapping(inst.op);
                    rep.overflow_checks_removed += 1;
                    changed = true;
                }
            } else if let Some(cmp) = Cond::of_set_op(inst.op) {
                let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], inst.a);
                let rb = lookup_with_facts(&ranges, &dom_facts[bi], &[], inst.b);
                if let Some(res) = decide_cond(cmp, ra, rb) {
                    inst.op = Opcode::Mov;
                    inst.a = Value::Imm(u64::from(res));
                    inst.b = Value::None;
                    rep.constants_folded += 1;
                    changed = true;
                }
            }
        }
        if b.term.kind == TermKind::If {
            let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], b.term.a);
            let rb = if b.term.cmp == Cond::NZ {
                Interval::point(0)
            } else {
                lookup_with_facts(&ranges, &dom_facts[bi], &[], b.term.b)
            };
            if let Some(take_then) = decide_cond(b.term.cmp, ra, rb) {
                let target = if take_then {
                    b.term.then_label.clone()
                } else {
                    b.term.else_label.clone()
                };
                b.term = Term::branch(target);
                rep.branches_folded += 1;
                changed = true;
                folded_branch = true;
            }
        }
    }

    if folded_branch {
        remove_unreachable_blocks(func);
    }

    if changed {
        let after_text = format_function(func);
        let inv = encode_invariant(&ranges);
        let mut payload = Vec::with_capacity(before_text.len() + after_text.len() + inv.len() + 2);
        payload.extend_from_slice(before_text.as_bytes());
        payload.push(0);
        payload.extend_from_slice(after_text.as_bytes());
        payload.push(0);
        payload.extend_from_slice(&inv);
        rep.rule_claims.push(RuleClaim::new(REL_RANGES, payload));
    }
    changed
}

/// Independent post-fixpoint verifier for `"ranges"` claims (`claim_checkers()`).
///
/// Decodes the serialized interval invariant from the payload, checks in a single
/// pass that EVERY reachable instruction in `before` evaluates within its claimed
/// interval (post-fixpoint condition `F(I) ⊆ I`), and verifies every rewrite from
/// `before` to `after` (including unreachable block pruning) is justified by `I`.
/// Never calls `compute_ranges`.
pub fn check_ranges_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), hi_cert::CertError> {
    let sep1 = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| hi_cert::CertError::External("ranges claim: missing first NUL".into()))?;
    let rest = &payload[sep1 + 1..];
    let sep2 = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| {
            hi_cert::CertError::External(
                "ranges claim: missing serialized post-fixpoint invariant".into(),
            )
        })?;
    let before_s = std::str::from_utf8(&payload[..sep1])
        .map_err(|_| hi_cert::CertError::External("ranges claim: invalid utf8".into()))?;
    let after_s = std::str::from_utf8(&rest[..sep2])
        .map_err(|_| hi_cert::CertError::External("ranges claim: invalid utf8".into()))?;
    let inv_bytes = &rest[sep2 + 1..];

    let before =
        parse_function(before_s).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let after =
        parse_function(after_s).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(hi_cert::CertError::External(
            "ranges claim: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(hi_cert::CertError::External(
            "ranges claim: after hash mismatch".into(),
        ));
    }
    if crate::ssa::verify_ssa(&before).is_err() || crate::ssa::verify_ssa(&after).is_err() {
        return Err(hi_cert::CertError::External(
            "ranges claim: invalid SSA".into(),
        ));
    }

    let n_regs = max_vreg(&before) as usize + 1;
    let ranges = decode_invariant(inv_bytes, n_regs)?;

    let cfg = CfgInfo::analyze(&before);
    let dom_facts = collect_dominating_facts(&before, &cfg);

    // 1. Independently verify post-fixpoint: for every reachable instruction in `before`,
    //    `eval(inst, ranges) ⊆ ranges[inst.dst]`.
    for &bi in &cfg.rpo {
        let b = &before.blocks[bi];
        for inst in &b.insts {
            let Value::VReg(dst) = inst.dst else { continue };
            let r = eval_inst_interval(
                inst,
                &|v| lookup_with_facts(&ranges, &dom_facts[bi], &[], v),
                &|pred, v| {
                    let Some(&pbi) = cfg.index.get(pred) else {
                        return lookup_with_facts(&ranges, &dom_facts[bi], &[], v);
                    };
                    let extra = edge_branch_facts(&before.blocks[pbi].term, &b.label);
                    lookup_with_facts(&ranges, &dom_facts[pbi], &extra, v)
                },
            );
            let claimed = ranges[dst as usize];
            if !r.subset_of(claimed) {
                return Err(hi_cert::CertError::External(format!(
                    "ranges claim: {}/{}: v{dst} evaluates to [{}, {}] outside claimed [{}, {}]",
                    before.name, b.label, r.lo, r.hi, claimed.lo, claimed.hi
                )));
            }
        }
    }

    // 2. Independently verify every rewrite in `after` is justified by `ranges`.
    let after_cfg = CfgInfo::reachable(&after);
    let after_by_lbl: DetHashMap<&str, usize> = after
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label.as_str(), i))
        .collect();
    if after.blocks.is_empty() || before.blocks.is_empty() || after.blocks[0].label != before.blocks[0].label {
        return Err(hi_cert::CertError::External(
            "ranges claim: entry block changed".into(),
        ));
    }

    // Build expected predecessor label map in `after` for phi pruning checks.
    let mut after_preds: DetHashMap<&str, hi_base::DetHashSet<&str>> = det_map();
    for (abi, ab) in after.blocks.iter().enumerate() {
        let set = after_preds.entry(ab.label.as_str()).or_default();
        for &p in &after_cfg.pred[abi] {
            set.insert(after.blocks[p].label.as_str());
        }
    }

    for ab in &after.blocks {
        let Some(&bi) = cfg.index.get(&ab.label) else {
            return Err(hi_cert::CertError::External(format!(
                "ranges claim: unknown block {:?} in after",
                ab.label
            )));
        };
        let bb = &before.blocks[bi];
        if bb.cold != ab.cold || bb.hot != ab.hot || bb.insts.len() != ab.insts.len() {
            return Err(hi_cert::CertError::External(format!(
                "ranges claim: block {:?} shape changed",
                ab.label
            )));
        }
        for (binst, ainst) in bb.insts.iter().zip(&ab.insts) {
            if binst == ainst {
                continue;
            }
            if binst.op == Opcode::Phi && ainst.op == Opcode::Phi && binst.dst == ainst.dst {
                // Allow pruning phi args for predecessors dropped by unreachable pruning.
                let preds = after_preds.get(ab.label.as_str());
                let expected: Vec<_> = binst
                    .phi_args()
                    .iter()
                    .filter(|a| preds.is_some_and(|ps| ps.contains(a.pred.as_str())))
                    .cloned()
                    .collect();
                if expected == ainst.phi_args() {
                    continue;
                }
            }
            if is_checked_op(binst.op)
                && ainst.op == wrapping(binst.op)
                && binst.dst == ainst.dst
                && binst.a == ainst.a
                && binst.b == ainst.b
            {
                let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], binst.a);
                let rb = lookup_with_facts(&ranges, &dom_facts[bi], &[], binst.b);
                if let Some((lo, hi)) = exact_arith_range(binst.op, ra, rb)
                    && fits_i64(lo, hi)
                {
                    continue;
                }
                return Err(hi_cert::CertError::External(
                    "ranges claim: unchecked rewrite not proved in range".into(),
                ));
            }
            if let Some(cmp) = Cond::of_set_op(binst.op)
                && ainst.op == Opcode::Mov
                && ainst.dst == binst.dst
                && let Value::Imm(v) = ainst.a
            {
                let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], binst.a);
                let rb = lookup_with_facts(&ranges, &dom_facts[bi], &[], binst.b);
                if decide_cond(cmp, ra, rb) == Some(v != 0) && (v == 0 || v == 1) {
                    continue;
                }
            }
            return Err(hi_cert::CertError::External(format!(
                "ranges claim: unsupported instruction rewrite in {:?}",
                ab.label
            )));
        }
        if bb.term != ab.term {
            if bb.term.kind == TermKind::If && ab.term.kind == TermKind::Branch {
                let ra = lookup_with_facts(&ranges, &dom_facts[bi], &[], bb.term.a);
                let rb = if bb.term.cmp == Cond::NZ {
                    Interval::point(0)
                } else {
                    lookup_with_facts(&ranges, &dom_facts[bi], &[], bb.term.b)
                };
                if let Some(take_then) = decide_cond(bb.term.cmp, ra, rb) {
                    let want = if take_then {
                        &bb.term.then_label
                    } else {
                        &bb.term.else_label
                    };
                    if &ab.term.then_label == want {
                        continue;
                    }
                }
            }
            return Err(hi_cert::CertError::External(format!(
                "ranges claim: unproved terminator rewrite in {:?}",
                ab.label
            )));
        }
    }

    // Every block reachable in `after` must exist (already checked); any block omitted from `after`
    // must not be targeted by any surviving block's terminator!
    for ab in &after.blocks {
        for s in ab.term.successors() {
            if !after_by_lbl.contains_key(s) {
                return Err(hi_cert::CertError::External(format!(
                    "ranges claim: dangling successor {s:?} in after"
                )));
            }
        }
    }
    Ok(())
}

/// Helper map of known constant-valued registers (for diagnostics/tests).
pub fn constant_bounds(func: &Function) -> DetHashMap<u32, Interval> {
    let mut rep = Report::default();
    let rs = compute_ranges(func, 8, &mut rep);
    let mut out = det_map();
    for (i, r) in rs.into_iter().enumerate() {
        if !r.is_empty() && r != Interval::FULL {
            out.insert(i as u32, r);
        }
    }
    out
}
