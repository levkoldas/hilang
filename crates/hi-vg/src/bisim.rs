//! Coarsest bisimulation of cyclic value graphs with lexicographic loop-descent
//! soundness (Tarjan SCC undescending-cycle detection, incremental Hopcroft
//! refinement `bisim_union`, and Hopcroft-Karp + partition-refinement `bisimilar`).

use std::cmp::Ordering;

use hi_base::{DetHashMap, Sym, det_map};

use crate::choice::sort_choice_pairs;
use crate::graph::{VgOp, commuted_pair, resolve_text};
use crate::prover::{PNode, Prover};
use crate::table::{FNV_OFFSET, IdSlot, mix_word};

/// Sentinel loop depth meaning "no loop counter affected".
pub(crate) const NO_DEPTH: u64 = u64::MAX;

/// What an operand edge does to enclosing loop iteration counters:
/// - `down`: least loop depth whose counter it decreases (`mu`'s next operand).
/// - `loose`: least loop depth whose counter it resets/loosens (`mu` init, `eta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopMove {
    pub down: u64,
    pub loose: u64,
}

/// Edge that leaves all loop counters unchanged.
pub(crate) const STAY: LoopMove = LoopMove {
    down: NO_DEPTH,
    loose: NO_DEPTH,
};

impl LoopMove {
    #[inline]
    pub const fn of(nd: &PNode, k: usize) -> Self {
        match nd.op {
            VgOp::Mu if k == 1 => Self {
                down: nd.imm,
                loose: NO_DEPTH,
            },
            VgOp::Mu | VgOp::Eta => Self {
                down: NO_DEPTH,
                loose: nd.imm,
            },
            _ => STAY,
        }
    }

    #[inline]
    pub const fn then(self, e: Self) -> Self {
        Self {
            down: if self.down < e.down {
                self.down
            } else {
                e.down
            },
            loose: if self.loose < e.loose {
                self.loose
            } else {
                e.loose
            },
        }
    }

    #[inline]
    pub const fn descends(self) -> bool {
        self.down < self.loose
    }
}

/// Reusable Tarjan SCC scratch for `mark_undescending`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DescentScratch {
    index: Vec<u32>,
    low: Vec<u32>,
    comp: Vec<i32>,
    cursor: Vec<u32>,
    stack: Vec<u32>,
    call: Vec<u32>,
    levels: Vec<u64>,
    bad_comp: Vec<bool>,
}

impl DescentScratch {
    /// Marks `bad[s] = true` for every state `s` on a closed walk that does not
    /// lexicographically descend.
    pub fn mark_undescending(
        &mut self,
        kid_start: &[u32],
        kids: &[u32],
        moves: &[LoopMove],
        bad: &mut [bool],
    ) -> bool {
        self.levels.clear();
        for &m in moves {
            if m.loose != NO_DEPTH {
                self.levels.push(m.loose);
            }
        }
        self.levels.sort_unstable();
        self.levels.dedup();
        self.levels.push(NO_DEPTH);

        let n = kid_start.len() - 1;
        let mut marked = false;
        let n_levels = self.levels.len();
        for li in 0..n_levels {
            let level = self.levels[li];
            let comps = self.components(kid_start, kids, moves, level);
            self.bad_comp.clear();
            self.bad_comp.resize(comps, false);
            let mut found = false;
            for s in 0..n {
                let cs = self.comp[s];
                for e in kid_start[s]..kid_start[s + 1] {
                    let eu = e as usize;
                    let m = moves[eu];
                    if m.down >= level && m.loose <= level && cs == self.comp[kids[eu] as usize] {
                        self.bad_comp[cs as usize] = true;
                        found = true;
                    }
                }
            }
            if !found {
                continue;
            }
            for s in 0..n {
                if self.bad_comp[self.comp[s] as usize] {
                    bad[s] = true;
                    marked = true;
                }
            }
        }
        marked
    }

    fn components(
        &mut self,
        kid_start: &[u32],
        kids: &[u32],
        moves: &[LoopMove],
        level: u64,
    ) -> usize {
        let n = kid_start.len() - 1;
        self.index.clear();
        self.index.resize(n, 0);
        self.low.resize(n, 0);
        self.comp.resize(n, 0);
        self.cursor.resize(n, 0);
        self.stack.clear();
        self.call.clear();

        let mut visited = 0u32;
        let mut comps = 0i32;

        for root in 0..n as u32 {
            if self.index[root as usize] != 0 {
                continue;
            }
            visited += 1;
            self.index[root as usize] = visited;
            self.low[root as usize] = visited;
            self.cursor[root as usize] = kid_start[root as usize];
            self.comp[root as usize] = -1;
            self.stack.push(root);
            self.call.push(root);

            while let Some(&s) = self.call.last() {
                let su = s as usize;
                let e = self.cursor[su];
                if e < kid_start[su + 1] {
                    self.cursor[su] = e + 1;
                    let eu = e as usize;
                    if moves[eu].down < level {
                        continue;
                    }
                    let t = kids[eu];
                    let tu = t as usize;
                    if self.index[tu] == 0 {
                        visited += 1;
                        self.index[tu] = visited;
                        self.low[tu] = visited;
                        self.cursor[tu] = kid_start[tu];
                        self.comp[tu] = -1;
                        self.stack.push(t);
                        self.call.push(t);
                    } else if self.comp[tu] < 0 {
                        self.low[su] = self.low[su].min(self.index[tu]);
                    }
                    continue;
                }
                self.call.pop();
                if let Some(&up) = self.call.last() {
                    let upu = up as usize;
                    self.low[upu] = self.low[upu].min(self.low[su]);
                }
                if self.low[su] == self.index[su] {
                    loop {
                        let t = self.stack.pop().unwrap();
                        self.comp[t as usize] = comps;
                        if t == s {
                            break;
                        }
                    }
                    comps += 1;
                }
            }
        }
        comps as usize
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BisimGroup {
    first: i32,
    size: usize,
    lo: usize,
    fill: usize,
    is_ref: bool,
}

/// Reusable scratch for `Prover::bisim_union`.
#[derive(Clone, Debug, Default)]
pub(crate) struct BisimScratch {
    rep: Vec<i32>,
    state_of: Vec<u32>,
    roots: Vec<u32>,
    kid_start: Vec<u32>,
    kids: Vec<u32>,
    pred_start: Vec<u32>,
    preds: Vec<u32>,
    pair: Vec<i8>,
    elems: Vec<u32>,
    pos: Vec<u32>,
    block_of: Vec<u32>,
    start: Vec<u32>,
    end: Vec<u32>,
    touch_head: Vec<u32>,
    touch_next: Vec<u32>,
    touched: Vec<bool>,
    queued: Vec<bool>,
    queue: Vec<u32>,
    set: Vec<u32>,
    untouched: Vec<u32>,
    moving: Vec<u32>,
    first: Vec<i32>,
    groups: Vec<BisimGroup>,
    group_of: Vec<usize>,
    used: Vec<usize>,
    gtab: Vec<IdSlot>,
    sigs: Vec<u32>,
    ref_sig: Vec<u32>,
    order: Vec<usize>,
    moves: Vec<LoopMove>,
    bad: Vec<bool>,
    descent: DescentScratch,
}

fn group_table(gtab: &mut Vec<IdSlot>, n: usize) -> (&mut [IdSlot], u8) {
    let mut size = 16usize;
    while size < 2 * n {
        size <<= 1;
    }
    if gtab.len() < size {
        gtab.resize(size, IdSlot::default());
    }
    let shift = (64 - (size - 1).trailing_ones()) as u8;
    (&mut gtab[..size], shift)
}

/// Structural label `(op, imm, text, arity)` for bisimulation partitioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BisimLabel {
    op: VgOp,
    imm: u64,
    text: Option<Sym>,
    arity: u32,
}

impl BisimLabel {
    #[inline]
    fn of(nd: &PNode) -> Self {
        Self {
            op: nd.op,
            imm: nd.imm,
            text: nd.text,
            arity: nd.kids.len() as u32,
        }
    }
}

#[inline]
fn equal_bisim_labels(a: &PNode, b: &PNode) -> bool {
    a.op == b.op && a.imm == b.imm && a.text == b.text && a.kids.len() == b.kids.len()
}

#[inline]
fn compare_bisim_labels(a: &PNode, b: &PNode) -> Ordering {
    if equal_bisim_labels(a, b) {
        return Ordering::Equal;
    }
    a.op.as_str()
        .cmp(b.op.as_str())
        .then_with(|| a.imm.cmp(&b.imm))
        .then_with(|| resolve_text(a.text).cmp(resolve_text(b.text)))
        .then_with(|| a.kids.len().cmp(&b.kids.len()))
}

fn bisim_pair_find(parent: &mut [i32], mut x: u32) -> u32 {
    while parent[x as usize] > 0 {
        let y = (parent[x as usize] - 1) as u32;
        if parent[y as usize] > 0 {
            parent[x as usize] = parent[y as usize];
        }
        x = y;
    }
    x
}

impl Prover {
    /// Reports whether node `i` has an operand in its own class over a
    /// non-descending edge.
    pub(crate) fn self_bound(&self, i: u32) -> bool {
        let r = self.find(i);
        let nd = &self.nodes[i as usize];
        for (k, &kid) in nd.kids.iter().enumerate() {
            if self.find(kid) == r && !LoopMove::of(nd, k).descends() {
                return true;
            }
        }
        false
    }

    /// Unions every pair of bisimilar classes in the quotient graph using
    /// incremental Hopcroft-style refinement. Runs only when the graph has a `mu`.
    pub(crate) fn bisim_union(&mut self) -> bool {
        if !self.nodes.iter().any(|nd| nd.op == VgOp::Mu) {
            return false;
        }
        let n = self.nodes.len();
        let mut w = std::mem::take(&mut self.bisim_work);

        let rank = |p: &Prover, i: u32| -> u8 {
            let mut r = match p.nodes[i as usize].op {
                VgOp::Const => 0,
                VgOp::Param => 1,
                VgOp::Eta => 3,
                _ => 2,
            };
            if p.self_bound(i) {
                r += 4;
            }
            r
        };

        w.rep.clear();
        w.rep.resize(n, -1);
        w.state_of.resize(n, 0);
        w.roots.clear();
        for i in 0..n as u32 {
            let r = self.find(i);
            let cur = w.rep[r as usize];
            if cur < 0 {
                w.state_of[r as usize] = w.roots.len() as u32;
                w.roots.push(r);
            }
            if cur < 0 || rank(self, i) < rank(self, cur as u32) {
                w.rep[r as usize] = i as i32;
            }
        }
        let states = w.roots.len();

        w.kid_start.resize(states + 1, 0);
        w.kids.clear();
        w.moves.clear();
        w.pair.resize(states, -1);
        w.pred_start.clear();
        w.pred_start.resize(states + 1, 0);

        for (s, &r) in w.roots.iter().enumerate() {
            let nd = &self.nodes[w.rep[r as usize] as usize];
            w.kid_start[s] = w.kids.len() as u32;
            for (j, &k) in nd.kids.iter().enumerate() {
                let t = w.state_of[self.find(k) as usize];
                w.kids.push(t);
                w.moves.push(LoopMove::of(nd, j));
                w.pred_start[t as usize] += 1;
            }
            w.pair[s] = if nd.op == VgOp::Choice {
                -2
            } else {
                commuted_pair(nd.op, nd.kids.len()).map_or(-1, |c| c as i8)
            };
        }
        w.kid_start[states] = w.kids.len() as u32;

        let mut total = 0u32;
        for slot in w.pred_start.iter_mut().take(states) {
            total += *slot;
            *slot = total;
        }
        w.pred_start[states] = total;
        w.preds.resize(total as usize, 0);
        for s in (0..states).rev() {
            let lo = w.kid_start[s] as usize;
            let hi = w.kid_start[s + 1] as usize;
            for &t in &w.kids[lo..hi] {
                let tu = t as usize;
                w.pred_start[tu] -= 1;
                w.preds[w.pred_start[tu] as usize] = s as u32;
            }
        }

        // Detect undescending cycles; bad states get singleton blocks.
        w.bad.clear();
        w.bad.resize(states, false);
        w.descent
            .mark_undescending(&w.kid_start, &w.kids, &w.moves, &mut w.bad);

        w.block_of.resize(states, 0);
        let mut label_map: DetHashMap<BisimLabel, u32> = det_map();
        let mut blocks = 0u32;
        for (s, &r) in w.roots.iter().enumerate() {
            if w.bad[s] {
                w.block_of[s] = blocks;
                blocks += 1;
                continue;
            }
            let lbl = BisimLabel::of(&self.nodes[w.rep[r as usize] as usize]);
            let b = *label_map.entry(lbl).or_insert_with(|| {
                let b = blocks;
                blocks += 1;
                b
            });
            w.block_of[s] = b;
        }

        let nblocks = blocks as usize;
        w.start.resize(nblocks, 0);
        w.end.clear();
        w.end.resize(nblocks, 0);
        for &b in &w.block_of[..states] {
            w.end[b as usize] += 1;
        }
        let mut at = 0u32;
        for b in 0..nblocks {
            w.start[b] = at;
            at += w.end[b];
            w.end[b] = w.start[b];
        }
        w.elems.resize(states, 0);
        w.pos.resize(states, 0);
        w.touch_head.clear();
        w.touch_head.resize(nblocks, 0);
        w.touch_next.resize(states, 0);
        w.touched.resize(states, false);
        for s in 0..states {
            let b = w.block_of[s] as usize;
            let p = w.end[b];
            w.elems[p as usize] = s as u32;
            w.pos[s] = p;
            w.end[b] = p + 1;
            w.touched[s] = true;
            w.touch_next[s] = w.touch_head[b];
            w.touch_head[b] = (s as u32) + 1;
        }
        w.queued.clear();
        w.queued.resize(nblocks, true);
        w.queue.clear();
        for b in 0..nblocks as u32 {
            w.queue.push(b);
        }

        let mut head = 0usize;
        while head < w.queue.len() {
            let b = w.queue[head] as usize;
            head += 1;
            w.queued[b] = false;

            w.set.clear();
            let mut s_link = w.touch_head[b];
            while s_link != 0 {
                let s = s_link - 1;
                w.set.push(s);
                s_link = w.touch_next[s as usize];
            }
            w.touch_head[b] = 0;

            let size = (w.end[b] - w.start[b]) as usize;
            if size == 1 || w.set.is_empty() {
                for &s in &w.set {
                    w.touched[s as usize] = false;
                }
                continue;
            }

            let arity = (w.kid_start[w.set[0] as usize + 1] - w.kid_start[w.set[0] as usize]) as usize;
            w.sigs.clear();
            for &s in &w.set {
                let lo = w.sigs.len();
                let ks = w.kid_start[s as usize] as usize;
                let ke = w.kid_start[s as usize + 1] as usize;
                for &t in &w.kids[ks..ke] {
                    w.sigs.push(w.block_of[t as usize]);
                }
                let sig = &mut w.sigs[lo..];
                let c = w.pair[s as usize];
                if c >= 0 {
                    let cu = c as usize;
                    if sig[cu + 1] < sig[cu] {
                        sig.swap(cu, cu + 1);
                    }
                } else if c == -2 {
                    sort_choice_pairs(sig);
                }
            }

            w.ref_sig.clear();
            let has_ref = w.set.len() < size;
            if has_ref {
                for &s in &w.elems[w.start[b] as usize..w.end[b] as usize] {
                    if !w.touched[s as usize] {
                        let ks = w.kid_start[s as usize] as usize;
                        let ke = w.kid_start[s as usize + 1] as usize;
                        for &t in &w.kids[ks..ke] {
                            w.ref_sig.push(w.block_of[t as usize]);
                        }
                        let c = w.pair[s as usize];
                        if c >= 0 {
                            let cu = c as usize;
                            if w.ref_sig[cu + 1] < w.ref_sig[cu] {
                                w.ref_sig.swap(cu, cu + 1);
                            }
                        } else if c == -2 {
                            sort_choice_pairs(&mut w.ref_sig);
                        }
                        break;
                    }
                }
            }

            w.groups.clear();
            w.group_of.resize(w.set.len(), 0);
            w.used.clear();
            let set_len = w.set.len();
            let (tab, shift) = group_table(&mut w.gtab, set_len);
            let mask = tab.len() - 1;

            let probe = |tab: &mut [IdSlot],
                         groups: &mut Vec<BisimGroup>,
                         used: &mut Vec<usize>,
                         sigs: &[u32],
                         sig: &[u32],
                         insert: bool|
             -> Option<usize> {
                let mut h = FNV_OFFSET;
                for &v in sig {
                    h = mix_word(h, v as u64);
                }
                let mut j = (h.wrapping_mul(crate::table::FIB_MUL) >> shift) as usize;
                loop {
                    let s = tab[j];
                    if s.val == 0 {
                        if !insert {
                            return None;
                        }
                        let g = groups.len();
                        tab[j] = IdSlot {
                            key: h,
                            val: (g as i32) + 1,
                        };
                        used.push(j);
                        return Some(g);
                    }
                    let g = (s.val - 1) as usize;
                    let first = groups[g].first as usize;
                    if s.key == h && &sigs[first * arity..(first + 1) * arity] == sig {
                        return Some(g);
                    }
                    j = (j + 1) & mask;
                }
            };

            for i in 0..set_len {
                let sig = &w.sigs[i * arity..(i + 1) * arity];
                let g = probe(tab, &mut w.groups, &mut w.used, &w.sigs, sig, true).unwrap();
                if g == w.groups.len() {
                    w.groups.push(BisimGroup {
                        first: i as i32,
                        size: 0,
                        lo: 0,
                        fill: 0,
                        is_ref: false,
                    });
                }
                w.group_of[i] = g;
                w.groups[g].size += 1;
            }
            if has_ref {
                if let Some(rg) = probe(tab, &mut w.groups, &mut w.used, &w.sigs, &w.ref_sig, false)
                {
                    w.groups[rg].is_ref = true;
                    w.groups[rg].size += size - set_len;
                } else {
                    w.groups.push(BisimGroup {
                        first: -1,
                        size: size - set_len,
                        lo: 0,
                        fill: 0,
                        is_ref: true,
                    });
                }
            }
            for &j in &w.used {
                tab[j] = IdSlot::default();
            }

            if w.groups.len() == 1 {
                for &s in &w.set {
                    w.touched[s as usize] = false;
                }
                continue;
            }

            let mut keep = 0usize;
            for g in 1..w.groups.len() {
                if w.groups[g].size > w.groups[keep].size
                    || (w.groups[g].size == w.groups[keep].size
                        && w.groups[g].is_ref
                        && !w.groups[keep].is_ref)
                {
                    keep = g;
                }
            }

            w.untouched.clear();
            if has_ref && !w.groups[keep].is_ref {
                for &s in &w.elems[w.start[b] as usize..w.end[b] as usize] {
                    if !w.touched[s as usize] {
                        w.untouched.push(s);
                    }
                }
            }
            for &s in &w.set {
                w.touched[s as usize] = false;
            }

            let mut off = 0usize;
            for gr in &mut w.groups {
                gr.lo = off;
                gr.fill = off;
                off += gr.size;
                if gr.is_ref {
                    off -= size - set_len;
                }
            }
            w.order.resize(set_len, 0);
            for (i, &g) in w.group_of[..set_len].iter().enumerate() {
                let slot = w.groups[g].fill;
                w.order[slot] = i;
                w.groups[g].fill = slot + 1;
            }

            let first_moved = w.start.len();
            for g in 0..w.groups.len() {
                if g == keep {
                    continue;
                }
                let gr = w.groups[g];
                w.moving.clear();
                if gr.is_ref {
                    w.moving.extend_from_slice(&w.untouched);
                }
                for &i in &w.order[gr.lo..gr.fill] {
                    w.moving.push(w.set[i]);
                }
                let nb = w.start.len() as u32;
                for &m in &w.moving {
                    let last = w.end[b] - 1;
                    let other = w.elems[last as usize];
                    let pm = w.pos[m as usize];
                    w.elems[pm as usize] = other;
                    w.elems[last as usize] = m;
                    w.pos[other as usize] = pm;
                    w.pos[m as usize] = last;
                    w.end[b] = last;
                    w.block_of[m as usize] = nb;
                }
                w.start.push(w.end[b]);
                w.end.push(w.end[b] + w.moving.len() as u32);
                w.touch_head.push(0);
                w.queued.push(false);
            }

            for nb in first_moved..w.start.len() {
                let lo = w.start[nb] as usize;
                let hi = w.end[nb] as usize;
                for idx in lo..hi {
                    let m = w.elems[idx] as usize;
                    let ps = w.pred_start[m] as usize;
                    let pe = w.pred_start[m + 1] as usize;
                    for &q in &w.preds[ps..pe] {
                        let qu = q as usize;
                        if w.touched[qu] {
                            continue;
                        }
                        w.touched[qu] = true;
                        let qb = w.block_of[qu] as usize;
                        w.touch_next[qu] = w.touch_head[qb];
                        w.touch_head[qb] = q + 1;
                        if !w.queued[qb] {
                            w.queued[qb] = true;
                            w.queue.push(qb as u32);
                        }
                    }
                }
            }
        }

        w.first.clear();
        w.first.resize(w.start.len(), -1);
        let mut changed = false;
        for (s, &r) in w.roots.iter().enumerate() {
            let b = w.block_of[s] as usize;
            let f = w.first[b];
            if f < 0 {
                w.first[b] = r as i32;
            } else {
                changed = self.union(f as u32, r) || changed;
            }
        }

        self.bisim_work = w;
        changed
    }

    fn bisim_operands(&self, rep: &[i32], kids: &[u32], commute: bool) -> (u32, u32, bool) {
        let mut a = self.find(kids[0]);
        let mut b = self.find(kids[1]);
        let mut tied = false;
        if commute && a != b {
            let c = compare_bisim_labels(
                &self.nodes[rep[a as usize] as usize],
                &self.nodes[rep[b as usize] as usize],
            );
            tied = c == Ordering::Equal;
            if c == Ordering::Greater || (tied && a > b) {
                std::mem::swap(&mut a, &mut b);
            }
        }
        (a, b, tied)
    }

    fn ordered_bisimilar(&self, rep: &[i32], bad: &[bool], a: u32, b: u32) -> (bool, bool) {
        if bad[a as usize]
            || bad[b as usize]
            || !equal_bisim_labels(
                &self.nodes[rep[a as usize] as usize],
                &self.nodes[rep[b as usize] as usize],
            )
        {
            return (false, true);
        }
        let mut parent = vec![0i32; self.nodes.len()];
        let mut pending = Vec::with_capacity(16);
        pending.push((a, b));
        let mut ambiguous = false;

        while let Some((ca, cb)) = pending.pop() {
            if ca == cb {
                continue;
            }
            let mut x = bisim_pair_find(&mut parent, ca);
            let mut y = bisim_pair_find(&mut parent, cb);
            if x == y {
                continue;
            }
            let na = &self.nodes[rep[ca as usize] as usize];
            let nb = &self.nodes[rep[cb as usize] as usize];
            if bad[ca as usize] || bad[cb as usize] || !equal_bisim_labels(na, nb) {
                return (false, !ambiguous);
            }
            if parent[x as usize] > parent[y as usize] {
                std::mem::swap(&mut x, &mut y);
            }
            if parent[x as usize] == parent[y as usize] {
                parent[x as usize] -= 1;
            }
            parent[y as usize] = (x as i32) + 1;

            let comm = commuted_pair(na.op, na.kids.len());
            if let Some(c) = comm {
                let (a0, a1, at) = self.bisim_operands(rep, &na.kids[c..c + 2], true);
                let (b0, b1, bt) = self.bisim_operands(rep, &nb.kids[c..c + 2], true);
                ambiguous = ambiguous || at || bt;
                pending.push((a0, b0));
                pending.push((a1, b1));
            }
            for (k, &kid) in na.kids.iter().enumerate() {
                if let Some(c) = comm
                    && (k == c || k == c + 1)
                {
                    continue;
                }
                let kx = self.find(kid);
                let ky = self.find(nb.kids[k]);
                if kx != ky {
                    pending.push((kx, ky));
                }
            }
        }
        (true, true)
    }

    /// Decides whether the classes of `a` and `b` are bisimilar in the quotient
    /// graph (Hopcroft-Karp fast path, falling back to full Hopcroft refinement
    /// with commutative operand orientation).
    pub(crate) fn bisimilar(&self, a: u32, b: u32) -> bool {
        let a_root = self.find(a);
        let b_root = self.find(b);
        if a_root == b_root {
            return true;
        }
        let rank = |i: u32| -> u8 {
            let mut r = match self.nodes[i as usize].op {
                VgOp::Const => 0,
                VgOp::Param => 1,
                _ => 2,
            };
            if self.self_bound(i) {
                r += 3;
            }
            r
        };
        let mut rep = vec![-1i32; self.nodes.len()];
        for i in 0..self.nodes.len() as u32 {
            let r = self.find(i) as usize;
            let cur = rep[r];
            if cur < 0 || rank(i) < rank(cur as u32) {
                rep[r] = i as i32;
            }
        }
        if !equal_bisim_labels(
            &self.nodes[rep[a_root as usize] as usize],
            &self.nodes[rep[b_root as usize] as usize],
        ) {
            return false;
        }

        // Reachable classes from a_root and b_root.
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![a_root, b_root];
        seen[a_root as usize] = true;
        seen[b_root as usize] = true;
        let mut n_edges = 0usize;
        while let Some(c) = stack.pop() {
            let kids = &self.nodes[rep[c as usize] as usize].kids;
            n_edges += kids.len();
            for &k in kids {
                let kr = self.find(k);
                if !seen[kr as usize] {
                    seen[kr as usize] = true;
                    stack.push(kr);
                }
            }
        }

        let mut roots = Vec::new();
        let mut state = vec![0usize; self.nodes.len()];
        for (c, &is_seen) in seen.iter().enumerate() {
            if is_seen {
                state[c] = roots.len();
                roots.push(c as u32);
            }
        }
        let n = roots.len();

        let mut kid_start = vec![0u32; n + 1];
        let mut kids = Vec::with_capacity(n_edges);
        let mut moves = Vec::with_capacity(n_edges);
        for (s, &r) in roots.iter().enumerate() {
            let nd = &self.nodes[rep[r as usize] as usize];
            kid_start[s] = kids.len() as u32;
            for (k, &kid) in nd.kids.iter().enumerate() {
                kids.push(state[self.find(kid) as usize] as u32);
                moves.push(LoopMove::of(nd, k));
            }
        }
        kid_start[n] = kids.len() as u32;

        let mut bad_state = vec![false; n];
        let mut descent = DescentScratch::default();
        descent.mark_undescending(&kid_start, &kids, &moves, &mut bad_state);

        let mut bad = vec![false; self.nodes.len()];
        for (s, &r) in roots.iter().enumerate() {
            bad[r as usize] = bad_state[s];
        }
        let (equal, decided) = self.ordered_bisimilar(&rep, &bad, a_root, b_root);
        if decided {
            return equal;
        }

        // Full Hopcroft refinement with commutative operand re-orientation.
        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        struct StateLabel {
            op: &'static str,
            imm: u64,
            text: &'static str,
            arity: usize,
            bad_id: Option<usize>,
        }

        let mut labels = Vec::with_capacity(n);
        let mut delta: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut symbols = 0usize;
        for (s, &r) in roots.iter().enumerate() {
            let nd = &self.nodes[rep[r as usize] as usize];
            labels.push(StateLabel {
                op: nd.op.as_str(),
                imm: nd.imm,
                text: resolve_text(nd.text),
                arity: nd.kids.len(),
                bad_id: if bad_state[s] { Some(s) } else { None },
            });
            let ks = kid_start[s] as usize;
            let ke = kid_start[s + 1] as usize;
            let row: Vec<usize> = kids[ks..ke].iter().map(|&t| t as usize).collect();
            symbols = symbols.max(row.len());
            delta.push(row);
        }

        let sa = state[a_root as usize];
        let sb = state[b_root as usize];

        let mut commut: Vec<(usize, usize)> = Vec::new();
        for (s, &r) in roots.iter().enumerate() {
            if let Some(c) = commuted_pair(self.nodes[rep[r as usize] as usize].op, delta[s].len())
            {
                let d0 = delta[s][c];
                let d1 = delta[s][c + 1];
                if labels[d0] == labels[d1] && d0 != d1 {
                    commut.push((s, c));
                }
                if labels[d1] < labels[d0] || (labels[d1] == labels[d0] && d1 < d0) {
                    delta[s].swap(c, c + 1);
                }
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&x, &y| labels[x].cmp(&labels[y]).then_with(|| x.cmp(&y)));

        let mut elems = vec![0usize; n];
        let mut pos = vec![0usize; n];
        let mut block_of = vec![0usize; n];
        let mut count = vec![0usize; n];
        let mut targets = Vec::new();
        let mut start = Vec::new();
        let mut end = Vec::new();
        let mut marked = Vec::new();
        let mut in_start = vec![0usize; n + 1];
        let mut in_keys = vec![0usize; n_edges];
        let mut cursor = vec![0usize; n];
        let mut syms = Vec::new();
        let mut queue: Vec<(usize, usize)> = Vec::new();
        let words = symbols.div_ceil(64).max(1);
        let mut in_queue = vec![0u64; n * words];

        let mut refine = |delta: &[Vec<usize>], block_of: &mut [usize]| {
            in_start.fill(0);
            for d in delta {
                for &t in d {
                    in_start[t + 1] += 1;
                }
            }
            for t in 0..n {
                in_start[t + 1] += in_start[t];
            }
            cursor.copy_from_slice(&in_start[..n]);
            for (s, d) in delta.iter().enumerate() {
                for (k, &t) in d.iter().enumerate() {
                    in_keys[cursor[t]] = k * n + s;
                    cursor[t] += 1;
                }
            }
            for t in 0..n {
                let slice = &mut in_keys[in_start[t]..in_start[t + 1]];
                if slice.len() > 1 {
                    slice.sort_unstable();
                }
            }

            elems.copy_from_slice(&order);
            start.clear();
            end.clear();
            for (i, &s) in elems.iter().enumerate() {
                pos[s] = i;
                if i == 0 || labels[s] != labels[elems[i - 1]] {
                    start.push(i);
                    end.push(i);
                }
                let blk = start.len() - 1;
                block_of[s] = blk;
                end[blk] = i + 1;
            }

            in_queue.fill(0);
            queue.clear();
            let mut next = 0usize;

            let symbols_into = |states_slice: &[usize], syms: &mut Vec<usize>| {
                syms.clear();
                for &t in states_slice {
                    for &key in &in_keys[in_start[t]..in_start[t + 1]] {
                        syms.push(key / n);
                    }
                }
                syms.sort_unstable();
                syms.dedup();
            };

            let push = |blk: usize,
                        sym: usize,
                        in_queue: &mut [u64],
                        queue: &mut Vec<(usize, usize)>,
                        next: &mut usize| {
                let w = blk * words + sym / 64;
                let bit = 1u64 << (sym % 64);
                if (in_queue[w] & bit) == 0 {
                    in_queue[w] |= bit;
                    if queue.len() == queue.capacity() && *next >= queue.len() - *next {
                        let remain = queue.len() - *next;
                        queue.copy_within(*next.., 0);
                        queue.truncate(remain);
                        *next = 0;
                    }
                    queue.push((blk, sym));
                }
            };

            for blk in 0..start.len() {
                symbols_into(&elems[start[blk]..end[blk]], &mut syms);
                for &k in &syms {
                    push(blk, k, &mut in_queue, &mut queue, &mut next);
                }
            }

            count.fill(0);
            marked.clear();
            while next < queue.len() {
                let (sp_block, sp_symbol) = queue[next];
                next += 1;
                in_queue[sp_block * words + sp_symbol / 64] &= !(1u64 << (sp_symbol % 64));

                targets.clear();
                targets.extend_from_slice(&elems[start[sp_block]..end[sp_block]]);

                for &blk in &marked {
                    count[blk] = 0;
                }
                marked.clear();

                for &t in &targets {
                    let in_slice = &in_keys[in_start[t]..in_start[t + 1]];
                    let lo = in_slice.partition_point(|&v| v < sp_symbol * n);
                    let hi = lo + in_slice[lo..].partition_point(|&v| v < (sp_symbol + 1) * n);
                    for &key in &in_slice[lo..hi] {
                        let s = key - sp_symbol * n;
                        let blk = block_of[s];
                        if pos[s] < start[blk] + count[blk] {
                            continue;
                        }
                        if count[blk] == 0 {
                            marked.push(blk);
                        }
                        let dst = start[blk] + count[blk];
                        let other = elems[dst];
                        let ps = pos[s];
                        elems[dst] = s;
                        elems[ps] = other;
                        pos[other] = ps;
                        pos[s] = dst;
                        count[blk] += 1;
                    }
                }

                marked.sort_unstable();
                for &blk in &marked {
                    let c = count[blk];
                    if c == end[blk] - start[blk] {
                        continue;
                    }
                    let nb = start.len();
                    start.push(start[blk]);
                    end.push(start[blk] + c);
                    start[blk] += c;
                    for &s in &elems[start[nb]..end[nb]] {
                        block_of[s] = nb;
                    }
                    if end[nb] - start[nb] <= end[blk] - start[blk] {
                        symbols_into(&elems[start[nb]..end[nb]], &mut syms);
                        for &k in &syms {
                            push(nb, k, &mut in_queue, &mut queue, &mut next);
                        }
                        continue;
                    }
                    symbols_into(&elems[start[blk]..end[blk]], &mut syms);
                    for (w_idx, &word_val) in in_queue[blk * words..(blk + 1) * words]
                        .iter()
                        .enumerate()
                    {
                        let mut word = word_val;
                        while word != 0 {
                            syms.push(w_idx * 64 + word.trailing_zeros() as usize);
                            word &= word - 1;
                        }
                    }
                    syms.sort_unstable();
                    syms.dedup();
                    for &k in &syms {
                        let is_q = (in_queue[blk * words + k / 64] & (1u64 << (k % 64))) != 0;
                        if is_q {
                            push(nb, k, &mut in_queue, &mut queue, &mut next);
                        } else {
                            push(blk, k, &mut in_queue, &mut queue, &mut next);
                        }
                    }
                }
            }
        };

        refine(&delta, &mut block_of);

        let orient_hash = |delta: &[Vec<usize>]| -> u64 {
            let mut h = FNV_OFFSET;
            for &(s, c) in &commut {
                h = (h ^ (delta[s][c] as u64)).wrapping_mul(1099511628211);
                h = (h ^ (delta[s][c + 1] as u64)).wrapping_mul(1099511628211);
            }
            h
        };

        let mut seen_orient = hi_base::det_set();
        seen_orient.insert(orient_hash(&delta));

        for _ in 0..4usize.max(commut.len() + 1) {
            if block_of[sa] == block_of[sb] {
                return true;
            }
            let mut swapped = false;
            for &(s, c) in &commut {
                let d0 = delta[s][c];
                let d1 = delta[s][c + 1];
                if block_of[d1] < block_of[d0] || (block_of[d1] == block_of[d0] && d1 < d0) {
                    delta[s].swap(c, c + 1);
                    swapped = true;
                }
            }
            if !swapped {
                break;
            }
            let h = orient_hash(&delta);
            if !seen_orient.insert(h) {
                break;
            }
            refine(&delta, &mut block_of);
        }

        block_of[sa] == block_of[sb]
    }
}
