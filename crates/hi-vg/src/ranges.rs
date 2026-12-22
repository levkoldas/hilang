//! Value-range equivalence and range-pinned choice splitting over sorted,
//! disjoint, non-adjacent 64-bit unsigned interval sets (≤8 intervals).

use hi_base::{DetHashMap, SmallVec, det_map};

use crate::choice::{CHOICE_SPLIT_ARMS, ChoicePair};
use crate::gamma::GammaWork;
use crate::graph::VgOp;
use crate::prover::{PNode, Prover};

/// Maximum intervals allowed in one [`ValueSet`].
pub(crate) const RANGE_INTERVALS: usize = 8;
/// Maximum distinct values a choice pair splits into.
pub(crate) const RANGE_SPLIT: usize = 4;
/// Maximum nodes added by one range substitution.
pub(crate) const RANGE_SUBSTITUTION: usize = 64;
/// Sign bit `2^63` used for signed/unsigned order conversion (`x ^ SIGN_BIT`).
pub(crate) const SIGN_BIT: u64 = 1u64 << 63;

/// Closed unsigned 64-bit interval `lo <= v <= hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Interval {
    pub lo: u64,
    pub hi: u64,
}

/// Set of 64-bit unsigned values: sorted, disjoint, non-adjacent intervals.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ValueSet(pub SmallVec<[Interval; 4]>);

impl ValueSet {
    #[inline]
    pub fn empty() -> Self {
        Self(SmallVec::new())
    }

    #[inline]
    pub fn full() -> Self {
        let mut v = SmallVec::new();
        v.push(Interval {
            lo: 0,
            hi: u64::MAX,
        });
        Self(v)
    }

    #[inline]
    pub fn single(lo: u64, hi: u64) -> Self {
        let mut v = SmallVec::new();
        v.push(Interval { lo, hi });
        Self(v)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Values not in `self`.
    pub fn complement(&self) -> Self {
        let mut out = SmallVec::new();
        let mut next = 0u64;
        for &iv in &self.0 {
            if iv.lo > next {
                out.push(Interval {
                    lo: next,
                    hi: iv.lo - 1,
                });
            }
            if iv.hi == u64::MAX {
                return Self(out);
            }
            next = iv.hi + 1;
        }
        out.push(Interval {
            lo: next,
            hi: u64::MAX,
        });
        Self(out)
    }

    /// Values in both `self` and `other`.
    pub fn intersect(&self, other: &Self) -> Self {
        let mut out = SmallVec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.0.len() && j < other.0.len() {
            let lo = self.0[i].lo.max(other.0[j].lo);
            let hi = self.0[i].hi.min(other.0[j].hi);
            if lo <= hi {
                out.push(Interval { lo, hi });
            }
            if self.0[i].hi < other.0[j].hi {
                i += 1;
            } else {
                j += 1;
            }
        }
        Self(out)
    }

    /// Values in `self` or `other`.
    pub fn union(&self, other: &Self) -> Self {
        self.complement().intersect(&other.complement()).complement()
    }

    /// `{ v + c mod 2^64 : v in self }`.
    pub fn shift(&self, c: u64) -> Self {
        if c == 0 {
            return self.clone();
        }
        let mut parts: SmallVec<[Interval; 8]> = SmallVec::new();
        for &iv in &self.0 {
            let lo = iv.lo.wrapping_add(c);
            let hi = iv.hi.wrapping_add(c);
            if lo <= hi {
                parts.push(Interval { lo, hi });
            } else {
                parts.push(Interval { lo: 0, hi });
                parts.push(Interval { lo, hi: u64::MAX });
            }
        }
        parts.sort_unstable_by_key(|iv| iv.lo);
        let mut out: SmallVec<[Interval; 4]> = SmallVec::new();
        for iv in parts {
            if let Some(last) = out.last_mut()
                && last.hi != u64::MAX
                && iv.lo <= last.hi + 1
            {
                last.hi = last.hi.max(iv.hi);
                continue;
            }
            out.push(iv);
        }
        Self(out)
    }

    /// Lists all values in `self` when there are at most `limit` of them.
    pub fn values(&self, limit: usize) -> Option<SmallVec<[u64; 4]>> {
        let mut out = SmallVec::new();
        for &iv in &self.0 {
            if iv.hi - iv.lo >= limit as u64 {
                return None;
            }
            let mut v = iv.lo;
            loop {
                if out.len() == limit {
                    return None;
                }
                out.push(v);
                if v == iv.hi {
                    break;
                }
                v += 1;
            }
        }
        Some(out)
    }

    /// Cyclic intervals: merges `[0, hi]` and `[lo, u64::MAX]` into one wrapping
    /// interval `{ lo, hi }` with `lo > hi`.
    pub fn cyclic(&self) -> SmallVec<[Interval; 4]> {
        let mut out = self.0.clone();
        let n = out.len();
        if n > 1 && out[0].lo == 0 && out[n - 1].hi == u64::MAX {
            out[0].lo = out[n - 1].lo;
            out.pop();
        }
        out
    }
}

/// Range fact `atom in set`.
#[derive(Clone, Debug, Default)]
pub(crate) struct RangeFact {
    pub atom: u32,
    pub set: ValueSet,
    pub ok: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OffsetAtom {
    pub atom: u32,
    pub off: u64,
}

/// Per-round memos for range analysis.
#[derive(Clone, Debug, Default)]
pub(crate) struct RangeWork {
    facts: DetHashMap<u32, RangeFact>,
    visiting: DetHashMap<u32, bool>,
    offsets: DetHashMap<u32, OffsetAtom>,
}

impl RangeWork {
    pub fn reset(&mut self) {
        self.facts.clear();
        self.visiting.clear();
        self.offsets.clear();
    }
}

/// `{ v : v <s k }`.
fn below(k: u64) -> ValueSet {
    if k == SIGN_BIT {
        return ValueSet::empty();
    }
    ValueSet::single(0, k.wrapping_add(SIGN_BIT).wrapping_sub(1)).shift(SIGN_BIT)
}

/// `{ v : k <s v }`.
fn above(k: u64) -> ValueSet {
    if k == SIGN_BIT - 1 {
        return ValueSet::empty();
    }
    ValueSet::single(k.wrapping_add(SIGN_BIT).wrapping_add(1), u64::MAX).shift(SIGN_BIT)
}

impl Prover {
    /// Expresses class `y` as `atom + off`, following constant addends to a
    /// canonical root (breaking cycles at their least class).
    fn offset_of(&self, y: u32, w: &mut RangeWork) -> OffsetAtom {
        let y = self.find(y);
        if let Some(&a) = w.offsets.get(&y) {
            return a;
        }
        let mut path: SmallVec<[(u32, u64); 8]> = SmallVec::new();
        let mut at = y;
        let mut off = 0u64;
        loop {
            if let Some(&a) = w.offsets.get(&at) {
                off = off.wrapping_add(a.off);
                at = a.atom;
                break;
            }
            if let Some(k) = path.iter().position(|&(c, _)| c == at) {
                let mut least = k;
                for j in k..path.len() {
                    if path[j].0 < path[least].0 {
                        least = j;
                    }
                }
                at = path[least].0;
                off = path[least].1;
                break;
            }
            path.push((at, off));
            let Some((next, c)) = self.const_addend(at) else {
                break;
            };
            at = self.find(next);
            off = off.wrapping_add(c);
        }
        for &(class, soff) in &path {
            w.offsets.insert(
                class,
                OffsetAtom {
                    atom: at,
                    off: off.wrapping_sub(soff),
                },
            );
        }
        w.offsets[&y]
    }

    fn const_addend(&self, root: u32) -> Option<(u32, u64)> {
        let mut link = self.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let nd = &self.nodes[m as usize];
            if nd.kids.len() == 2 {
                let (a, b) = (nd.kids[0], nd.kids[1]);
                match nd.op {
                    VgOp::Add => {
                        if let Some(v) = self.const_of(b) {
                            return Some((a, v));
                        }
                        if let Some(v) = self.const_of(a) {
                            return Some((b, v));
                        }
                    }
                    VgOp::Sub => {
                        if let Some(v) = self.const_of(b) {
                            return Some((a, v.wrapping_neg()));
                        }
                    }
                    VgOp::Xor => {
                        if self.const_of(b) == Some(SIGN_BIT) {
                            return Some((a, SIGN_BIT));
                        }
                        if self.const_of(a) == Some(SIGN_BIT) {
                            return Some((b, SIGN_BIT));
                        }
                    }
                    _ => {}
                }
            }
            link = self.classes.next[m as usize];
        }
        None
    }

    pub(crate) fn range_of(&self, c: u32, gw: &mut GammaWork, w: &mut RangeWork) -> RangeFact {
        let c = self.find(c);
        if let Some(f) = w.facts.get(&c) {
            return f.clone();
        }
        if w.visiting.get(&c).copied().unwrap_or(false) || !gw.is_bool(self, c) {
            return RangeFact::default();
        }
        w.visiting.insert(c, true);
        let mut f = RangeFact::default();
        let mut link = self.classes.first(c);
        while link != 0 && !f.ok {
            let m = link - 1;
            f = self.range_of_node(&self.nodes[m as usize], gw, w);
            link = self.classes.next[m as usize];
        }
        w.visiting.remove(&c);
        w.facts.insert(c, f.clone());
        f
    }

    fn range_of_node(&self, nd: &PNode, gw: &mut GammaWork, w: &mut RangeWork) -> RangeFact {
        if nd.op == VgOp::Gamma && nd.kids.len() == 3 && nd.text.is_none() {
            return self.range_of_gamma(nd, gw, w);
        }
        if nd.kids.len() != 2 {
            return RangeFact::default();
        }
        let (mut a, mut b) = (nd.kids[0], nd.kids[1]);
        let mut ka = self.const_of(a);
        let mut kb = self.const_of(b);

        let compare = |this: &Self, w: &mut RangeWork, y: u32, s: ValueSet| -> RangeFact {
            let at = this.offset_of(y, w);
            RangeFact {
                atom: at.atom,
                set: s.shift(at.off.wrapping_neg()),
                ok: true,
            }
        };
        let negate = |mut f: RangeFact| -> RangeFact {
            f.set = f.set.complement();
            f
        };

        match nd.op {
            VgOp::And | VgOp::Or => {
                if !gw.is_bool(self, a) || !gw.is_bool(self, b) {
                    return RangeFact::default();
                }
                let fa = self.range_of(a, gw, w);
                let fb = self.range_of(b, gw, w);
                if !fa.ok || !fb.ok || fa.atom != fb.atom {
                    return RangeFact::default();
                }
                let s = if nd.op == VgOp::Or {
                    fa.set.union(&fb.set)
                } else {
                    fa.set.intersect(&fb.set)
                };
                if s.len() > RANGE_INTERVALS {
                    return RangeFact::default();
                }
                RangeFact {
                    atom: fa.atom,
                    set: s,
                    ok: true,
                }
            }
            VgOp::Xor => {
                if kb == Some(1) && gw.is_bool(self, a) {
                    let f = self.range_of(a, gw, w);
                    if f.ok {
                        return negate(f);
                    }
                }
                RangeFact::default()
            }
            VgOp::SetEq | VgOp::SetNe => {
                if ka.is_some() && kb.is_some() {
                    return RangeFact::default();
                }
                let mut f = RangeFact::default();
                if let Some(vb) = kb
                    && vb <= 1
                    && gw.is_bool(self, a)
                {
                    f = self.range_of(a, gw, w);
                    if f.ok && vb == 0 {
                        f = negate(f);
                    }
                } else if let Some(va) = ka
                    && va <= 1
                    && gw.is_bool(self, b)
                {
                    f = self.range_of(b, gw, w);
                    if f.ok && va == 0 {
                        f = negate(f);
                    }
                }
                if !f.ok {
                    if let Some(vb) = kb {
                        f = compare(self, w, a, ValueSet::single(vb, vb));
                    } else if let Some(va) = ka {
                        f = compare(self, w, b, ValueSet::single(va, va));
                    } else {
                        return RangeFact::default();
                    }
                }
                if nd.op == VgOp::SetNe {
                    f = negate(f);
                }
                f
            }
            VgOp::SetLt | VgOp::SetGe | VgOp::SetGt | VgOp::SetLe => {
                let lt = matches!(nd.op, VgOp::SetLt | VgOp::SetGe);
                if !lt {
                    std::mem::swap(&mut a, &mut b);
                    std::mem::swap(&mut ka, &mut kb);
                }
                let mut f = match (ka, kb) {
                    (None, Some(vb)) => compare(self, w, a, below(vb)),
                    (Some(va), None) => compare(self, w, b, above(va)),
                    _ => return RangeFact::default(),
                };
                if matches!(nd.op, VgOp::SetGe | VgOp::SetLe) {
                    f = negate(f);
                }
                f
            }
            _ => RangeFact::default(),
        }
    }

    fn range_of_gamma(&self, nd: &PNode, gw: &mut GammaWork, w: &mut RangeWork) -> RangeFact {
        let (c, t, f) = (nd.kids[0], nd.kids[1], nd.kids[2]);
        if !gw.is_bool(self, c) || !gw.is_bool(self, t) || !gw.is_bool(self, f) {
            return RangeFact::default();
        }
        let fc = self.range_of(c, gw, w);
        if !fc.ok {
            return RangeFact::default();
        }
        let mut arm = |x: u32| -> Option<ValueSet> {
            if let Some(v) = self.const_of(x) {
                return Some(if v == 0 {
                    ValueSet::empty()
                } else {
                    ValueSet::full()
                });
            }
            let fx = self.range_of(x, gw, w);
            if fx.ok && fx.atom == fc.atom {
                Some(fx.set)
            } else {
                None
            }
        };
        let Some(ts) = arm(t) else {
            return RangeFact::default();
        };
        let Some(fs) = arm(f) else {
            return RangeFact::default();
        };
        let s = fc
            .set
            .intersect(&ts)
            .union(&fc.set.complement().intersect(&fs));
        if s.len() > RANGE_INTERVALS {
            return RangeFact::default();
        }
        RangeFact {
            atom: fc.atom,
            set: s,
            ok: true,
        }
    }

    /// Builds the canonical test node for `x in s`.
    pub(crate) fn range_test(&mut self, x: u32, s: &ValueSet) -> Option<u32> {
        if s.is_empty() {
            return self.add_const(0);
        }
        if s.len() == 1 && s.0[0] == (Interval { lo: 0, hi: u64::MAX }) {
            return self.add_const(1);
        }
        let ivs = s.cyclic();
        let comp = s.complement();
        let other = comp.cyclic();
        if other.len() < ivs.len() {
            let t = self.range_test(x, &comp)?;
            let one = self.add_const(1)?;
            return self.add_node(VgOp::Xor, 0, None, &[t, one]);
        }
        let mut acc: Option<u32> = None;
        for iv in ivs {
            let width = iv.hi.wrapping_sub(iv.lo).wrapping_add(1);
            let t = if width == 1 {
                let lo = self.add_const(iv.lo)?;
                self.add_node(VgOp::SetEq, 0, None, &[x, lo])?
            } else if iv.lo == 0 {
                let sb = self.add_const(SIGN_BIT)?;
                let u = self.add_node(VgOp::Xor, 0, None, &[x, sb])?;
                let bound = self.add_const(iv.hi.wrapping_add(1) ^ SIGN_BIT)?;
                self.add_node(VgOp::SetLt, 0, None, &[u, bound])?
            } else if iv.lo == SIGN_BIT {
                let bound = self.add_const(iv.hi.wrapping_add(1))?;
                self.add_node(VgOp::SetLt, 0, None, &[x, bound])?
            } else if iv.hi == u64::MAX {
                let sb = self.add_const(SIGN_BIT)?;
                let u = self.add_node(VgOp::Xor, 0, None, &[x, sb])?;
                let bound = self.add_const(iv.lo.wrapping_sub(1) ^ SIGN_BIT)?;
                self.add_node(VgOp::SetLt, 0, None, &[bound, u])?
            } else if iv.hi == SIGN_BIT - 1 {
                let bound = self.add_const(iv.lo.wrapping_sub(1))?;
                self.add_node(VgOp::SetLt, 0, None, &[bound, x])?
            } else {
                let neg_lo = self.add_const(iv.lo.wrapping_neg())?;
                let d = self.add_node(VgOp::Add, 0, None, &[x, neg_lo])?;
                let sb = self.add_const(SIGN_BIT)?;
                let u = self.add_node(VgOp::Xor, 0, None, &[d, sb])?;
                let bound = self.add_const(width ^ SIGN_BIT)?;
                self.add_node(VgOp::SetLt, 0, None, &[u, bound])?
            };
            acc = match acc {
                None => Some(t),
                Some(prev) => Some(self.add_node(VgOp::Or, 0, None, &[prev, t])?),
            };
        }
        acc
    }

    /// Unions classes among `0..n` whose `range_of` decides the same `(atom, set)`.
    pub(crate) fn ranges(&mut self, n: u32, gw: &mut GammaWork, w: &mut RangeWork) -> bool {
        let mut changed = false;
        let mut done = vec![false; n as usize];
        let mut first: DetHashMap<(u32, ValueSet), u32> = det_map();
        for i in 0..n {
            let nd = &self.nodes[i as usize];
            match nd.op {
                VgOp::SetEq
                | VgOp::SetNe
                | VgOp::SetLt
                | VgOp::SetLe
                | VgOp::SetGt
                | VgOp::SetGe
                | VgOp::And
                | VgOp::Or
                | VgOp::Xor => {}
                VgOp::Gamma if nd.text.is_none() => {}
                _ => continue,
            }
            let root = self.find(i);
            if root >= n || done[root as usize] {
                continue;
            }
            done[root as usize] = true;
            let f = self.range_of(root, gw, w);
            if !f.ok {
                continue;
            }
            let key = (f.atom, f.set);
            if let Some(&j) = first.get(&key) {
                changed = self.union(i, j) || changed;
            } else {
                first.insert(key, i);
            }
        }
        changed
    }

    /// Rebuilds class `v` with class `x` replaced by constant `k`, adding at
    /// most `*budget` nodes.
    pub(crate) fn substitute(
        &mut self,
        v: u32,
        x: u32,
        k: u64,
        memo: &mut DetHashMap<u32, u32>,
        budget: &mut usize,
    ) -> Option<u32> {
        let v = self.find(v);
        if let Some(&y) = memo.get(&v) {
            return Some(y);
        }
        if v == self.find(x) {
            let c = self.add_const(k)?;
            memo.insert(v, c);
            return Some(c);
        }
        memo.insert(v, v);
        if (v as usize) >= self.classes.heads.len() {
            return Some(v);
        }
        let mut link = self.classes.first(v);
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.next[m as usize];
            let (op, imm, text, orig_kids) = {
                let nd = &self.nodes[m as usize];
                if matches!(nd.op, VgOp::Mu | VgOp::Eta | VgOp::Choice | VgOp::Outcome) {
                    link = next_link;
                    continue;
                }
                if nd.kids.is_empty() {
                    break;
                }
                (nd.op, nd.imm, nd.text, nd.kids.clone())
            };
            let mut kids: SmallVec<[u32; 4]> = SmallVec::with_capacity(orig_kids.len());
            let mut same = true;
            for &kid in &orig_kids {
                let y = self.substitute(kid, x, k, memo, budget)?;
                kids.push(y);
                same = same && self.find(y) == self.find(kid);
            }
            if same {
                break;
            }
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let y = self.add_node(op, imm, text, &kids)?;
            memo.insert(v, y);
            return Some(y);
        }
        Some(v)
    }

    /// Splits each choice pair `c -> v` whose condition pins `x` to `2..=4`
    /// values into `x == k_i -> v[x := k_i]` when that changes `v`.
    pub(crate) fn split_ranges(
        &mut self,
        pairs: &[ChoicePair],
        gw: &mut GammaWork,
        w: &mut RangeWork,
    ) -> Option<Vec<ChoicePair>> {
        let mut out = Vec::with_capacity(pairs.len());
        let mut split = false;
        for &pr in pairs {
            let f = self.range_of(pr.c, gw, w);
            let ks = if f.ok { f.set.values(RANGE_SPLIT) } else { None };
            let Some(ks) = ks else {
                out.push(pr);
                continue;
            };
            if ks.len() < 2 || out.len() + ks.len() > CHOICE_SPLIT_ARMS {
                out.push(pr);
                continue;
            }
            let mut parts = Vec::with_capacity(ks.len());
            let mut changes = false;
            for &k in &ks {
                let mut budget = RANGE_SUBSTITUTION;
                let mut memo = det_map();
                let y = self.substitute(pr.x, f.atom, k, &mut memo, &mut budget)?;
                changes = changes || self.find(y) != self.find(pr.x);
                let c = self.range_test(f.atom, &ValueSet::single(k, k))?;
                parts.push(ChoicePair { c, x: y });
            }
            if !changes {
                out.push(pr);
                continue;
            }
            out.extend(parts);
            split = true;
        }
        if split { Some(out) } else { None }
    }
}
