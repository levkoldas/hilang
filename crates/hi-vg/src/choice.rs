//! Choice node normalization (`choice(c1, x1, c2, x2, ...)`): canonical pair
//! ordering, constant-condition pruning, equal-value merging, complementary and
//! disjoint exit joining, gamma splitting, and range-pinned splitting (≤32 arms).

use hi_base::{DetHashMap, SmallVec, Sym};

use crate::gamma::{GammaWork, Span};
use crate::graph::VgOp;
use crate::prover::{PNode, Prover};
use crate::ranges::RangeWork;
use crate::table::append_union_sorted;

/// Maximum arms produced by choice splitting.
pub(crate) const CHOICE_SPLIT_ARMS: usize = 32;

/// Canonical `(condition, value)` pair ordering for `choice` operands.
pub(crate) fn sort_choice_pairs(kids: &mut [u32]) {
    let n = kids.len() / 2;
    if n < 2 || !kids.len().is_multiple_of(2) {
        return;
    }
    let mut pairs: SmallVec<[(u32, u32); 16]> = SmallVec::with_capacity(n);
    for i in 0..n {
        pairs.push((kids[2 * i], kids[2 * i + 1]));
    }
    pairs.sort_by_key(|&(c, x)| (c, x));
    for (i, (c, x)) in pairs.into_iter().enumerate() {
        kids[2 * i] = c;
        kids[2 * i + 1] = x;
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ChoicePair {
    pub c: u32,
    pub x: u32,
}

#[derive(Clone, Copy, Debug)]
struct ConjunctRef {
    _r: u32,
    c: u32,
    j: usize,
    pos: usize,
}

#[derive(Default)]
struct ConjunctIndex {
    ends: DetHashMap<(u32, u32), (usize, usize)>, // key -> (head+1, tail+1)
    refs: Vec<ConjunctRef>,
    next: Vec<usize>,
}

impl ConjunctIndex {
    fn reset(&mut self) {
        self.ends.clear();
        self.refs.clear();
        self.next.clear();
    }

    fn file(&mut self, key: (u32, u32), e: ConjunctRef) {
        self.refs.push(e);
        self.next.push(0);
        let at = self.refs.len();
        if let Some(ends) = self.ends.get_mut(&key) {
            self.next[ends.1 - 1] = at;
            ends.1 = at;
        } else {
            self.ends.insert(key, (at, at));
        }
    }

    fn first(
        &self,
        gw: &mut GammaWork,
        p: &Prover,
        key: (u32, u32),
        i: usize,
        c: u32,
        before: usize,
    ) -> Option<ConjunctRef> {
        let &(head, _) = self.ends.get(&key)?;
        let mut at = head;
        while at != 0 {
            let e = self.refs[at - 1];
            if e.pos >= before {
                break;
            }
            if e.j != i && gw.negates(p, c, e.c) {
                return Some(e);
            }
            at = self.next[at - 1];
        }
        None
    }
}

fn subset(a: &[u32], b: &[u32]) -> bool {
    a.iter().all(|x| b.binary_search(x).is_ok())
}

impl GammaWork {
    /// Lists `(R, c)` for every `and(R, c)` in `cond`'s class (both orders) and
    /// `(1, cond)`, deduplicated in first-occurrence order.
    pub(crate) fn conjuncts(&mut self, p: &mut Prover, cond: u32) -> (usize, usize) {
        let root = p.find(cond);
        self.fit(root, p.nodes.len());
        let epoch = p.unions.wrapping_add(1);
        if self.conj_at[root as usize] == epoch {
            let s = self.conj_spans[root as usize];
            return (s.lo as usize, s.hi as usize);
        }
        let lo = self.conj_arena.len();
        let mut link = p.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::And && nd.kids.len() == 2 {
                let a = p.find(nd.kids[0]);
                let b = p.find(nd.kids[1]);
                self.conj_arena.push((a, b));
                self.conj_arena.push((b, a));
            }
            link = p.classes.next[m as usize];
        }
        if let Some(one) = p.add_const(1) {
            self.conj_arena.push((p.find(one), root));
        }
        let kept = self.first_occurrences(lo);
        let hi = lo + kept;
        self.conj_arena.truncate(hi);
        self.fit(root, p.nodes.len());
        self.conj_at[root as usize] = epoch;
        self.conj_spans[root as usize] = Span {
            lo: lo as u32,
            hi: hi as u32,
            done: true,
        };
        (lo, hi)
    }

    fn first_occurrences(&mut self, lo: usize) -> usize {
        let len = self.conj_arena.len() - lo;
        if len < 2 {
            return len;
        }
        self.conj_keys.clear();
        for &(a, b) in &self.conj_arena[lo..] {
            self.conj_keys.push(((a as u64) << 32) | (b as u64));
        }
        self.conj_keys.sort_unstable();
        self.conj_keys.dedup();
        self.conj_seen.clear();
        self.conj_seen.resize(self.conj_keys.len(), false);
        let mut n = 0usize;
        for idx in lo..self.conj_arena.len() {
            let (a, b) = self.conj_arena[idx];
            let k = self
                .conj_keys
                .binary_search(&(((a as u64) << 32) | (b as u64)))
                .unwrap();
            if !self.conj_seen[k] {
                self.conj_seen[k] = true;
                self.conj_arena[lo + n] = (a, b);
                n += 1;
            }
        }
        n
    }

    pub(crate) fn complementary(&mut self, p: &mut Prover, a: u32, b: u32) -> Option<u32> {
        let (a_lo, a_hi) = self.conjuncts(p, a);
        let cas: SmallVec<[(u32, u32); 8]> = SmallVec::from_slice(&self.conj_arena[a_lo..a_hi]);
        let (b_lo, b_hi) = self.conjuncts(p, b);
        let cbs: SmallVec<[(u32, u32); 8]> = SmallVec::from_slice(&self.conj_arena[b_lo..b_hi]);
        for &(ra, ca) in &cas {
            for &(rb, cb) in &cbs {
                if ra == rb && self.negates(p, ca, cb) {
                    return Some(ra);
                }
            }
        }
        None
    }

    pub(crate) fn negates(&mut self, p: &Prover, d: u32, c: u32) -> bool {
        let d = p.find(d);
        let c = p.find(c);
        (self.flips(p, d, c) || self.flips(p, c, d)) && self.is_bool(p, c) && self.is_bool(p, d)
    }

    pub(crate) fn flips(&mut self, p: &Prover, x: u32, of: u32) -> bool {
        let (lo, hi) = self.partners_span(p, x);
        self.flip_arena[lo..hi].binary_search(&of).is_ok()
    }

    pub(crate) fn partner(&mut self, p: &Prover, x: u32) -> i32 {
        let (lo, hi) = self.partners_span(p, x);
        match hi - lo {
            0 => 0,
            1 => (self.flip_arena[lo] as i32) + 1,
            _ => -1,
        }
    }

    pub(crate) fn partners_span(&mut self, p: &Prover, x: u32) -> (usize, usize) {
        self.fit(x, p.nodes.len());
        let epoch = p.unions.wrapping_add(1);
        if self.flip_at[x as usize] == epoch {
            let s = self.partner_spans[x as usize];
            return (s.lo as usize, s.hi as usize);
        }
        if self.flip_epoch != epoch {
            self.flip_arena.clear();
            self.flip_epoch = epoch;
        }
        let lo = self.flip_arena.len();
        let mut link = p.classes.first(x);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::Xor && nd.kids.len() == 2 && p.is_const(nd.kids[1], 1) {
                self.flip_arena.push(p.find(nd.kids[0]));
            }
            link = p.classes.next[m as usize];
        }
        self.flip_arena[lo..].sort_unstable();
        let mut unique = lo;
        for i in lo..self.flip_arena.len() {
            if unique == lo || self.flip_arena[i] != self.flip_arena[unique - 1] {
                self.flip_arena[unique] = self.flip_arena[i];
                unique += 1;
            }
        }
        self.flip_arena.truncate(unique);
        self.flip_at[x as usize] = epoch;
        self.partner_spans[x as usize] = Span {
            lo: lo as u32,
            hi: unique as u32,
            done: true,
        };
        (lo, unique)
    }

    pub(crate) fn normalize_choice(
        &mut self,
        p: &mut Prover,
        in_pairs: &[ChoicePair],
    ) -> Option<(Vec<ChoicePair>, Option<u32>)> {
        let mut holds: Option<u32> = None;
        let mut pairs: Vec<ChoicePair> = Vec::with_capacity(in_pairs.len());
        for &pr in in_pairs {
            let c = p.find(pr.c);
            let x = p.find(pr.x);
            if let Some(v) = p.konst.at(c) {
                if v != 0 {
                    holds = Some(x);
                }
                continue;
            }
            let mut merged = false;
            for existing in &mut pairs {
                if existing.x == x {
                    if let Some(joint) = self.complementary(p, existing.c, c) {
                        existing.c = joint;
                        merged = true;
                        break;
                    }
                    let or_node = p.add_node(VgOp::Or, 0, None, &[existing.c, c])?;
                    existing.c = p.find(or_node);
                    merged = true;
                    break;
                }
            }
            if !merged {
                pairs.push(ChoicePair { c, x });
            }
        }
        if holds.is_some() {
            pairs.clear();
        }
        Some((pairs, holds))
    }

    fn join_complements(
        &mut self,
        p: &mut Prover,
        pairs: &[ChoicePair],
        text: Option<Sym>,
    ) -> Option<Vec<ChoicePair>> {
        let mut out = pairs.to_vec();
        let mut conj: Vec<Vec<(u32, u32)>> = Vec::with_capacity(out.len());
        for pr in &out {
            let (lo, hi) = self.conjuncts(p, pr.c);
            conj.push(self.conj_arena[lo..hi].to_vec());
        }
        let mut by_flip = ConjunctIndex::default();
        let mut by_c = ConjunctIndex::default();
        let mut flipped = hi_base::det_set();
        let mut joined = false;

        let mut again = true;
        while again {
            again = false;
            by_flip.reset();
            by_c.reset();
            flipped.clear();
            let mut pos = 0usize;
            for (j, cs) in conj.iter().enumerate() {
                for &(r, c) in cs {
                    let e = ConjunctRef { _r: r, c, j, pos };
                    let (lo, hi) = self.partners_span(p, c);
                    let ps: SmallVec<[u32; 4]> = SmallVec::from_slice(&self.flip_arena[lo..hi]);
                    for x in ps {
                        by_flip.file((r, x), e);
                        flipped.insert(x);
                    }
                    pos += 1;
                }
            }
            if flipped.is_empty() {
                break;
            }
            pos = 0;
            for (j, cs) in conj.iter().enumerate() {
                for &(r, c) in cs {
                    if flipped.contains(&c) {
                        by_c.file((r, c), ConjunctRef { _r: r, c, j, pos });
                    }
                    pos += 1;
                }
            }
            'search: for i in 0..out.len() {
                for &(ri, ci) in &conj[i] {
                    let mut best = by_flip.first(self, p, (ri, ci), i, ci, pos);
                    let (lo, hi) = self.partners_span(p, ci);
                    let ps: SmallVec<[u32; 4]> = SmallVec::from_slice(&self.flip_arena[lo..hi]);
                    for x in ps {
                        let before = best.map_or(pos, |b| b.pos);
                        if let Some(e) = by_c.first(self, p, (ri, x), i, ci, before) {
                            best = Some(e);
                        }
                    }
                    let Some(best_ref) = best else {
                        continue;
                    };
                    let j = best_ref.j;
                    let g = self.gamma(p, ci, out[i].x, out[j].x, text)?;
                    out[i] = ChoicePair {
                        c: ri,
                        x: p.find(g),
                    };
                    let (clo, chi) = self.conjuncts(p, ri);
                    conj[i] = self.conj_arena[clo..chi].to_vec();
                    out.remove(j);
                    conj.remove(j);
                    joined = true;
                    again = true;
                    break 'search;
                }
            }
        }
        if joined { Some(out) } else { None }
    }

    fn join_disjoint(
        &mut self,
        p: &mut Prover,
        pairs: &[ChoicePair],
        target_p: u32,
        text: Option<Sym>,
        low: bool,
    ) -> Option<Vec<ChoicePair>> {
        if pairs.len() < 3 || pairs.len() > CHOICE_SPLIT_ARMS {
            return None;
        }
        let target_p = p.find(target_p);
        let (wlo, whi) = self.leaves_of(p, VgOp::Or, target_p)?;
        if whi - wlo < 2 {
            return None;
        }
        let want: Vec<u32> = self.chain_arena[wlo..whi].to_vec();
        let mut parts: Vec<usize> = Vec::new();
        let mut got: Vec<u32> = Vec::new();
        for (j, pr) in pairs.iter().enumerate() {
            let c = p.find(pr.c);
            if c == target_p {
                return None;
            }
            let Some((llo, lhi)) = self.leaves_of(p, VgOp::Or, c) else {
                continue;
            };
            let l = &self.chain_arena[llo..lhi];
            if !subset(l, &want) {
                continue;
            }
            for &x in l {
                if got.binary_search(&x).is_ok() {
                    return None;
                }
            }
            let mut next_got = Vec::with_capacity(got.len() + l.len());
            append_union_sorted(&mut next_got, &got, l);
            got = next_got;
            parts.push(j);
        }
        if parts.len() < 2 || parts.len() == pairs.len() || got != want {
            return None;
        }
        parts.sort_by_key(|&idx| p.find(pairs[idx].c));
        if !low {
            parts.reverse();
        }
        let mut g = pairs[*parts.last().unwrap()].x;
        for &idx in parts[..parts.len() - 1].iter().rev() {
            let pr = pairs[idx];
            g = self.gamma(p, pr.c, pr.x, g, text)?;
        }
        let first_part = parts[0];
        let mut out = Vec::with_capacity(pairs.len() - parts.len() + 1);
        for (j, &pr) in pairs.iter().enumerate() {
            if j == first_part {
                out.push(ChoicePair {
                    c: target_p,
                    x: p.find(g),
                });
            } else if !parts.contains(&j) {
                out.push(pr);
            }
        }
        Some(out)
    }

    fn split_gammas(
        &mut self,
        p: &mut Prover,
        pairs: &[ChoicePair],
        text: Option<Sym>,
    ) -> Option<Vec<ChoicePair>> {
        let mut out = pairs.to_vec();
        let mut split = false;
        let mut j = 0usize;
        while j < out.len() && out.len() < CHOICE_SPLIT_ARMS {
            let pr = out[j];
            if !self.is_bool(p, pr.c) {
                j += 1;
                continue;
            }
            let Some(g) = gamma_member(p, pr.x, text) else {
                j += 1;
                continue;
            };
            let (gc, gt, gf) = (g.kids[0], g.kids[1], g.kids[2]);
            if !self.is_bool(p, gc) {
                j += 1;
                continue;
            }
            let on = p.add_node(VgOp::And, 0, None, &[pr.c, gc])?;
            let neg = self.negation(p, gc)?;
            let off = p.add_node(VgOp::And, 0, None, &[pr.c, neg])?;
            out[j] = ChoicePair { c: on, x: gt };
            out.push(ChoicePair { c: off, x: gf });
            split = true;
            j += 1;
        }
        if split { Some(out) } else { None }
    }

    /// Returns the 0/1 negation of `c`: `d` when `c` holds `d ^ 1`, else `c ^ 1`.
    pub(crate) fn negation(&mut self, p: &mut Prover, c: u32) -> Option<u32> {
        let mut link = p.classes.first(p.find(c));
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::Xor && nd.kids.len() == 2 && p.is_const(nd.kids[1], 1) {
                return Some(nd.kids[0]);
            }
            link = p.classes.next[m as usize];
        }
        let one = p.add_const(1)?;
        p.add_node(VgOp::Xor, 0, None, &[c, one])
    }
}

fn gamma_member(p: &Prover, x: u32, w: Option<Sym>) -> Option<PNode> {
    let mut link = p.classes.first(p.find(x));
    while link != 0 {
        let m = link - 1;
        let nd = &p.nodes[m as usize];
        if nd.op == VgOp::Gamma && nd.kids.len() == 3 && nd.text == w {
            return Some(nd.clone());
        }
        link = p.classes.next[m as usize];
    }
    None
}

impl Prover {
    /// Applies the choice rules to `choice` nodes among `0..n`.
    pub(crate) fn choices(&mut self, n: u32, gw: &mut GammaWork, rw: &mut RangeWork) -> bool {
        let mut changed = false;
        let emit = |this: &mut Self,
                    changed: &mut bool,
                    i: u32,
                    text: Option<Sym>,
                    pairs: &[ChoicePair]|
         -> bool {
            match pairs.len() {
                0 => return true,
                1 => {
                    *changed = this.union(i, pairs[0].x) || *changed;
                    return true;
                }
                _ => {}
            }
            let mut kids: SmallVec<[u32; 16]> = SmallVec::with_capacity(2 * pairs.len());
            for pr in pairs {
                kids.push(pr.c);
                kids.push(pr.x);
            }
            if let Some(c) = this.add_node(VgOp::Choice, 0, text, &kids) {
                *changed = this.union(i, c) || *changed;
                true
            } else {
                false
            }
        };

        let mut done = vec![false; n as usize];
        let mut targets: Vec<u32> = Vec::new();
        for i in 0..n.min(self.graph) {
            let nd = &self.nodes[i as usize];
            if nd.op == VgOp::Choice && nd.kids.len().is_multiple_of(2) {
                for k in (0..nd.kids.len()).step_by(2) {
                    targets.push(self.find(nd.kids[k]));
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();

        for i in 0..n {
            let (text, raw) = {
                let nd = &self.nodes[i as usize];
                if nd.op != VgOp::Choice || nd.kids.len() < 2 || !nd.kids.len().is_multiple_of(2) {
                    continue;
                }
                let mut pairs = Vec::with_capacity(nd.kids.len() / 2);
                for k in (0..nd.kids.len()).step_by(2) {
                    pairs.push(ChoicePair {
                        c: nd.kids[k],
                        x: nd.kids[k + 1],
                    });
                }
                (nd.text, pairs)
            };
            let root = self.find(i);
            if root < n {
                if done[root as usize] && i >= self.graph {
                    continue;
                }
                done[root as usize] = true;
            }
            let Some((pairs, holds)) = gw.normalize_choice(self, &raw) else {
                return changed;
            };
            if let Some(h) = holds {
                changed = self.union(i, h) || changed;
            }
            if !emit(self, &mut changed, i, text, &pairs) {
                return changed;
            }
            if let Some(joined) = gw.join_complements(self, &pairs, text)
                && !emit(self, &mut changed, i, text, &joined)
            {
                return changed;
            }
            if raw.len() > 2
                && raw.len() <= CHOICE_SPLIT_ARMS
                && let Some(joined) = gw.join_complements(self, &raw, text)
                && !emit(self, &mut changed, i, text, &joined)
            {
                return changed;
            }
            for &t in &targets {
                for low in [true, false] {
                    if let Some(joined) = gw.join_disjoint(self, &pairs, t, text, low)
                        && !emit(self, &mut changed, i, text, &joined)
                    {
                        return changed;
                    }
                }
            }
            if let Some(split) = gw.split_gammas(self, &pairs, text) {
                let Some((split, holds)) = gw.normalize_choice(self, &split) else {
                    return changed;
                };
                if let Some(h) = holds {
                    changed = self.union(i, h) || changed;
                }
                if !emit(self, &mut changed, i, text, &split) {
                    return changed;
                }
            }
            if let Some(split) = self.split_ranges(&pairs, gw, rw) {
                let Some((split, holds)) = gw.normalize_choice(self, &split) else {
                    return changed;
                };
                if let Some(h) = holds {
                    changed = self.union(i, h) || changed;
                }
                if !emit(self, &mut changed, i, text, &split) {
                    return changed;
                }
            }
        }
        changed
    }
}
