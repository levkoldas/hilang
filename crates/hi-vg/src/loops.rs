//! Loop rewrite rules: variance analysis, termination, counted exit, exit
//! assumptions, eta distribution (`eta_distribute`, `eta_boolean`, `eta_load`,
//! `load_over_eta`), fold splitting, bounded index (`hi_bv`), constant-trip
//! unfolding with affine simulation, and loop rotation.

use hi_base::{DetHashMap, DetHashSet, SmallVec, Sym, det_map, det_set};
use hi_bv::{BvExprId, ExprArena, eval_op, prove_equal_in_arena};

use crate::fingerprint::FP_LIMIT;
use crate::graph::{SYM_W, VgOp, commuted_pair, is_world_text};
use crate::prover::{PNode, Prover};
use crate::table::next_stamp;

/// Maximum iterations a constant-trip loop exit unfolds into.
const UNFOLD_LIMIT: usize = 16;

/// Step budget for `holds_next` per `eta` per round.
const ROTATE_STEPS: usize = 256;

/// Number of operation kinds indexed by [`OpIndex`].
const OP_KINDS: usize = 10;

#[inline]
pub(crate) const fn op_kind(op: VgOp) -> Option<usize> {
    match op {
        VgOp::Xor => Some(0),
        VgOp::And => Some(1),
        VgOp::Or => Some(2),
        VgOp::SetLt => Some(3),
        VgOp::SetEq => Some(4),
        VgOp::Mu => Some(5),
        VgOp::Add => Some(6),
        VgOp::Sub => Some(7),
        VgOp::CallV => Some(8),
        VgOp::CallR => Some(9),
        _ => None,
    }
}

#[inline]
fn fold_identity(op: VgOp) -> Option<u64> {
    match op {
        VgOp::Add | VgOp::Xor | VgOp::Or => Some(0),
        VgOp::Mul => Some(1),
        VgOp::And => Some(u64::MAX),
        _ => None,
    }
}

/// Lazy reverse-propagation variance analyzer for a single normalization round.
pub(crate) struct Variance {
    orig_len: usize,
    offsets: Vec<usize>,
    users: Vec<u32>,
    by_depth: DetHashMap<u64, Vec<bool>>,
    built_edges: bool,
}

impl Variance {
    pub fn new(orig_len: usize, offsets: Vec<usize>, users: Vec<u32>) -> Self {
        Self {
            orig_len,
            offsets,
            users,
            by_depth: det_map(),
            built_edges: false,
        }
    }

    pub fn into_buffers(self) -> (Vec<usize>, Vec<u32>) {
        (self.offsets, self.users)
    }

    /// Reports whether node `x` is variant in loop `d` (reaches a `mu` of
    /// depth `d` without passing through an `eta` of depth `d`).
    pub fn is_variant(&mut self, nodes: &[PNode], d: u64, x: u32) -> bool {
        if !self.by_depth.contains_key(&d) {
            if !self.built_edges {
                self.built_edges = true;
                let orig = &nodes[..self.orig_len];
                self.offsets.clear();
                self.offsets.resize(self.orig_len + 1, 0);
                for nd in orig {
                    for &k in &nd.kids {
                        self.offsets[k as usize] += 1;
                    }
                }
                let mut total = 0usize;
                for count in &mut self.offsets {
                    total += *count;
                    *count = total;
                }
                self.users.resize(total, 0);
                for i in (0..self.orig_len).rev() {
                    for &k in &orig[i].kids {
                        let ku = k as usize;
                        self.offsets[ku] -= 1;
                        self.users[self.offsets[ku]] = i as u32;
                    }
                }
            }
            let mut v = vec![false; nodes.len()];
            let mut stack: Vec<u32> = Vec::new();
            for (i, nd) in nodes.iter().enumerate() {
                if nd.op == VgOp::Mu && nd.imm == d {
                    v[i] = true;
                    stack.push(i as u32);
                }
            }
            while let Some(cur) = stack.pop() {
                let cu = cur as usize;
                if cu >= self.orig_len {
                    continue;
                }
                for &u in &self.users[self.offsets[cu]..self.offsets[cu + 1]] {
                    let uu = u as usize;
                    if v[uu] || (nodes[uu].op == VgOp::Eta && nodes[uu].imm == d) {
                        continue;
                    }
                    v[uu] = true;
                    stack.push(u);
                }
            }
            self.by_depth.insert(d, v);
        }
        let v = &self.by_depth[&d];
        let xu = x as usize;
        xu >= v.len() || v[xu]
    }
}

/// Members of each class indexed by `(class_root * OP_KINDS + op_kind)` in node order.
#[derive(Clone, Debug, Default)]
pub(crate) struct OpIndex {
    pub start: Vec<u32>,
    pub nodes: Vec<u32>,
}

/// Memoizes `y ^ 1` negation partners per class root for `exit_assumption`.
#[derive(Clone, Debug, Default)]
pub(crate) struct NegationIndex {
    at: Vec<u32>,
    spans: Vec<(u32, u32)>,
    arena: Vec<u32>,
    epoch: u32,
}

impl NegationIndex {
    fn reset(&mut self, n: usize) {
        self.at.clear();
        self.at.resize(n, 0);
        self.spans.resize(n, (0, 0));
        self.arena.clear();
        self.epoch = 0;
    }
}

#[derive(Clone, Copy, Debug)]
struct ExitValue {
    at: u32,
    value: i8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ExitShape {
    d: u64,
    op: VgOp,
    text: Option<Sym>,
}

/// Per-loop-depth memos for `sigma`, `tau`, `next`, and mu introduction.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnfoldMemo {
    pub first: DetHashMap<u32, i32>,
    pub shifted: DetHashMap<u32, i32>,
    pub next: DetHashMap<u32, i32>,
    pub introduced: DetHashMap<u32, u32>,
    pub pairs: Vec<(u32, u32)>,
    pub fresh: bool,
    pub matched_at: u32,
}

/// All loop/induction scratch & proof-lifetime caches owned by [`Prover`].
#[derive(Clone, Debug, Default)]
pub(crate) struct LoopWork {
    pub folded: DetHashSet<u32>,
    pub bounded: DetHashMap<(u32, u32), bool>,
    pub unfold_done: DetHashSet<u32>,
    pub rotated: DetHashSet<u32>,
    exit_tests_of: DetHashMap<ExitShape, Vec<u32>>,
    exit_tests_ok: bool,
    pub unfold_depth: DetHashMap<u32, usize>,
    pub unfold_memo: DetHashMap<u64, UnfoldMemo>,
    pub by_op: OpIndex,
    flip_of: Vec<u32>, // x + 1, 0 none
    steps: DetHashMap<(u64, u32), i8>,
    terminated: DetHashMap<(u64, u32), bool>,
    exit_values: DetHashMap<(u32, u32), ExitValue>,
    distributed: DetHashMap<(u64, u32), i32>,
    negations: NegationIndex,
}

impl LoopWork {
    pub fn clear_proof(&mut self) {
        self.folded.clear();
        self.bounded.clear();
        self.unfold_done.clear();
        self.rotated.clear();
        self.unfold_depth.clear();
        self.unfold_memo.clear();
    }
}

/// Affine form `c + sum(k * x)` with sorted distinct class roots `x` and `k != 0`.
#[derive(Clone, Debug, Default)]
struct Affine {
    c: u64,
    terms: SmallVec<[(u32, u64); 4]>,
}

impl Affine {
    fn scaled(&self, m: u64) -> Self {
        let mut terms = SmallVec::new();
        for &(x, k) in &self.terms {
            let km = k.wrapping_mul(m);
            if km != 0 {
                terms.push((x, km));
            }
        }
        Self {
            c: self.c.wrapping_mul(m),
            terms,
        }
    }

    fn plus(&self, b: &Self) -> Self {
        let mut terms = SmallVec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.terms.len() || j < b.terms.len() {
            if j == b.terms.len() || (i < self.terms.len() && self.terms[i].0 < b.terms[j].0) {
                terms.push(self.terms[i]);
                i += 1;
            } else if i == self.terms.len() || b.terms[j].0 < self.terms[i].0 {
                terms.push(b.terms[j]);
                j += 1;
            } else {
                let k = self.terms[i].1.wrapping_add(b.terms[j].1);
                if k != 0 {
                    terms.push((self.terms[i].0, k));
                }
                i += 1;
                j += 1;
            }
        }
        Self {
            c: self.c.wrapping_add(b.c),
            terms,
        }
    }

    fn op(&self, op: VgOp, b: &Self) -> Option<Self> {
        match op {
            VgOp::Add => Some(self.plus(b)),
            VgOp::Sub => Some(self.plus(&b.scaled(u64::MAX))),
            VgOp::Mul if b.terms.is_empty() => Some(self.scaled(b.c)),
            VgOp::Mul if self.terms.is_empty() => Some(b.scaled(self.c)),
            VgOp::Shl if b.terms.is_empty() => Some(self.scaled(1u64 << (b.c & 63))),
            VgOp::SetEq if self.terms == b.terms => Some(Self {
                c: u64::from(self.c == b.c),
                terms: SmallVec::new(),
            }),
            _ if self.terms.is_empty() && b.terms.is_empty() => {
                let v = eval_op(op.as_str(), self.c, b.c)?;
                Some(Self {
                    c: v,
                    terms: SmallVec::new(),
                })
            }
            _ => None,
        }
    }
}

impl Prover {
    /// Finds the lowest member of class `c` (indexed by `loops`) with `op` and
    /// optional exact `arity` satisfying `pred`.
    #[inline]
    pub(crate) fn op_member(
        &self,
        c: u32,
        op: VgOp,
        arity: Option<usize>,
        mut pred: impl FnMut(&PNode) -> bool,
    ) -> Option<u32> {
        let k = op_kind(op)?;
        let key = (self.find(c) as usize) * OP_KINDS + k;
        if key + 1 >= self.loop_work.by_op.start.len() {
            return None;
        }
        let lo = self.loop_work.by_op.start[key] as usize;
        let hi = self.loop_work.by_op.start[key + 1] as usize;
        for &m in &self.loop_work.by_op.nodes[lo..hi] {
            let nd = &self.nodes[m as usize];
            if arity.is_none_or(|a| nd.kids.len() == a) && pred(nd) {
                return Some(m);
            }
        }
        None
    }

    /// Applies all loop, known-bits, bitmask, and induction rules to `0..n`.
    pub(crate) fn loops(&mut self, n: u32, variance: &mut Variance) -> bool {
        let mut changed = false;
        let nu = n as usize;

        // Build per-round OpIndex and flip_of.
        self.loop_work.by_op.start.clear();
        self.loop_work.by_op.start.resize(nu * OP_KINDS + 1, 0);
        let mut total = 0u32;
        for i in 0..n {
            if let Some(k) = op_kind(self.nodes[i as usize].op) {
                let r = self.find(i) as usize;
                self.loop_work.by_op.start[r * OP_KINDS + k] += 1;
                total += 1;
            }
        }
        let mut sum = 0u32;
        for slot in &mut self.loop_work.by_op.start {
            sum += *slot;
            *slot = sum;
        }
        self.loop_work.by_op.nodes.resize(total as usize, 0);
        self.loop_work.flip_of.clear();
        self.loop_work.flip_of.resize(nu, 0);
        self.loop_work.steps.clear();
        self.loop_work.terminated.clear();
        self.loop_work.exit_values.clear();
        self.loop_work.distributed.clear();
        self.loop_work.exit_tests_ok = false;
        self.loop_work.negations.reset(nu);

        for i in (0..n).rev() {
            let op = self.nodes[i as usize].op;
            let Some(k) = op_kind(op) else {
                continue;
            };
            let root = self.find(i);
            let key = (root as usize) * OP_KINDS + k;
            self.loop_work.by_op.start[key] -= 1;
            let pos = self.loop_work.by_op.start[key] as usize;
            self.loop_work.by_op.nodes[pos] = i;
            if op == VgOp::Xor
                && self.nodes[i as usize].kids.len() == 2
                && self.is_const(self.nodes[i as usize].kids[1], 1u64 << 63)
            {
                self.loop_work.flip_of[root as usize] = self.nodes[i as usize].kids[0] + 1;
            }
        }

        for i in 0..n {
            let (op, imm, text, k0, k1) = {
                let nd = &self.nodes[i as usize];
                if nd.kids.len() != 2 {
                    continue;
                }
                (nd.op, nd.imm, nd.text, nd.kids[0], nd.kids[1])
            };
            if op == VgOp::Eta {
                changed = self.unfold(i, imm, text, k0, k1, variance) || changed;
                changed = self.rotate(i, n, imm, text, k0, k1, variance) || changed;
                if is_world_text(text)
                    && let Some(w) = self.invariant_member(imm, k1, variance)
                    && self.terminates(imm, k0, variance)
                {
                    changed = self.union(i, w) || changed;
                }
            }
            if is_world_text(text) {
                continue;
            }
            match op {
                VgOp::And | VgOp::Or => {
                    changed = self.bounded_index(i, op, k0, k1) || changed;
                }
                VgOp::Eta => {
                    changed = self.counted_exit(i, imm, k0, k1, variance) || changed;
                    changed = self.eta_assume(i, k0, k1) || changed;
                    changed = self.eta_distribute(i, imm, k0, k1, variance) || changed;
                    changed = self.eta_load(i, imm, k0, k1, variance) || changed;
                    changed = self.eta_call(i, imm, k0, k1) || changed;
                    changed = self.eta_boolean(i, imm, k0, k1) || changed;
                }
                VgOp::Mu => {
                    changed = self.fold_split(i, imm, k0, k1) || changed;
                }
                _ => {}
            }
        }

        changed = self.known_bits(n) || changed;
        changed = self.equal_arms(n) || changed;
        changed = self.xor_cancel(n) || changed;
        changed = self.shift_counts(n) || changed;
        changed = self.masks(n) || changed;
        self.introduce_mus(n, variance) || changed
    }

    pub(crate) fn invariant_member(&self, d: u64, x: u32, variance: &mut Variance) -> Option<u32> {
        self.member_with(x, |m| !variance.is_variant(&self.nodes, d, m), |m| m)
    }

    fn terminates(&mut self, d: u64, c: u32, variance: &mut Variance) -> bool {
        let key = (d, self.find(c));
        if let Some(&ok) = self.loop_work.terminated.get(&key) {
            return ok;
        }
        let mut failed = det_set();
        let mut visiting = det_set();
        let ok = self.terminates_from(d, c, variance, &mut failed, &mut visiting);
        self.loop_work.terminated.insert(key, ok);
        ok
    }

    fn terminates_from(
        &mut self,
        d: u64,
        c: u32,
        variance: &mut Variance,
        failed: &mut DetHashSet<u32>,
        visiting: &mut DetHashSet<u32>,
    ) -> bool {
        let root = self.find(c);
        if failed.contains(&root) || visiting.contains(&root) {
            return false;
        }
        visiting.insert(root);
        let ok = self.terminates_at(d, c, variance, failed, visiting);
        visiting.remove(&root);
        if ok {
            return true;
        }
        failed.insert(root);
        false
    }

    fn terminates_at(
        &mut self,
        d: u64,
        c: u32,
        variance: &mut Variance,
        failed: &mut DetHashSet<u32>,
        visiting: &mut DetHashSet<u32>,
    ) -> bool {
        // Disjuncts of `or`.
        let or_key = (self.find(c) as usize) * OP_KINDS + op_kind(VgOp::Or).unwrap();
        if or_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[or_key] as usize;
            let hi = self.loop_work.by_op.start[or_key + 1] as usize;
            let ors: SmallVec<[u32; 8]> = SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for m in ors {
                if self.nodes[m as usize].kids.len() == 2 {
                    let a = self.nodes[m as usize].kids[0];
                    let b = self.nodes[m as usize].kids[1];
                    if self.terminates_from(d, a, variance, failed, visiting)
                        || self.terminates_from(d, b, variance, failed, visiting)
                    {
                        return true;
                    }
                }
            }
        }

        const MIN_INT: u64 = 1u64 << 63;
        const MAX_INT: u64 = (1u64 << 63) - 1;

        let check_lt = |this: &mut Self, variance: &mut Variance, k: u32, b: u32, negated: bool| {
            if negated {
                (!variance.is_variant(&this.nodes, d, b) && this.counter_step(d, k) == 1)
                    || (!variance.is_variant(&this.nodes, d, k) && this.counter_step(d, b) == -1)
            } else {
                (this.const_of(b).is_some_and(|v| v != MIN_INT) && this.counter_step(d, k) == -1)
                    || (this.const_of(k).is_some_and(|v| v != MAX_INT)
                        && this.counter_step(d, b) == 1)
            }
        };

        // Negated `<` via `xor(_, 1)`.
        let xor_key = (self.find(c) as usize) * OP_KINDS + op_kind(VgOp::Xor).unwrap();
        if xor_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[xor_key] as usize;
            let hi = self.loop_work.by_op.start[xor_key + 1] as usize;
            let xors: SmallVec<[u32; 8]> =
                SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for xm in xors {
                if self.nodes[xm as usize].kids.len() == 2
                    && self.is_const(self.nodes[xm as usize].kids[1], 1)
                {
                    let inner = self.nodes[xm as usize].kids[0];
                    let lt_key =
                        (self.find(inner) as usize) * OP_KINDS + op_kind(VgOp::SetLt).unwrap();
                    if lt_key + 1 < self.loop_work.by_op.start.len() {
                        let llo = self.loop_work.by_op.start[lt_key] as usize;
                        let lhi = self.loop_work.by_op.start[lt_key + 1] as usize;
                        let lts: SmallVec<[u32; 8]> =
                            SmallVec::from_slice(&self.loop_work.by_op.nodes[llo..lhi]);
                        for lm in lts {
                            if self.nodes[lm as usize].kids.len() == 2 {
                                let lk0 = self.nodes[lm as usize].kids[0];
                                let lk1 = self.nodes[lm as usize].kids[1];
                                if check_lt(self, variance, lk0, lk1, true) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Strict `<`.
        let lt_key = (self.find(c) as usize) * OP_KINDS + op_kind(VgOp::SetLt).unwrap();
        if lt_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[lt_key] as usize;
            let hi = self.loop_work.by_op.start[lt_key + 1] as usize;
            let lts: SmallVec<[u32; 8]> = SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for lm in lts {
                if self.nodes[lm as usize].kids.len() == 2 {
                    let lk0 = self.nodes[lm as usize].kids[0];
                    let lk1 = self.nodes[lm as usize].kids[1];
                    if check_lt(self, variance, lk0, lk1, false) {
                        return true;
                    }
                }
            }
        }

        // Equality `k == B`.
        let eq_key = (self.find(c) as usize) * OP_KINDS + op_kind(VgOp::SetEq).unwrap();
        if eq_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[eq_key] as usize;
            let hi = self.loop_work.by_op.start[eq_key + 1] as usize;
            let eqs: SmallVec<[u32; 8]> = SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for em in eqs {
                if self.nodes[em as usize].kids.len() == 2 {
                    let k0 = self.nodes[em as usize].kids[0];
                    let k1 = self.nodes[em as usize].kids[1];
                    if (!variance.is_variant(&self.nodes, d, k1) && self.counter_step(d, k0) != 0)
                        || (!variance.is_variant(&self.nodes, d, k0)
                            && self.counter_step(d, k1) != 0)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn counter_step(&mut self, d: u64, k: u32) -> i8 {
        let key = (d, self.find(k));
        if let Some(&step) = self.loop_work.steps.get(&key) {
            return step;
        }
        let mut step = 0i8;
        let kr = self.find(k);
        let mu_key = (kr as usize) * OP_KINDS + op_kind(VgOp::Mu).unwrap();
        if mu_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[mu_key] as usize;
            let hi = self.loop_work.by_op.start[mu_key + 1] as usize;
            for idx in lo..hi {
                let m = self.loop_work.by_op.nodes[idx];
                let nd = &self.nodes[m as usize];
                if nd.kids.len() != 2 || nd.imm != d || nd.is_world() {
                    continue;
                }
                let next = nd.kids[1];
                if self
                    .op_member(next, VgOp::Add, Some(2), |a| {
                        for j in 0..2 {
                            if self.find(a.kids[j]) != kr {
                                continue;
                            }
                            if let Some(v) = self.const_of(a.kids[1 - j])
                                && (v == 1 || v == u64::MAX)
                            {
                                step = if v == 1 { 1 } else { -1 };
                                return true;
                            }
                        }
                        false
                    })
                    .is_some()
                {
                    break;
                }
                if self
                    .op_member(next, VgOp::Sub, Some(2), |a| {
                        if self.find(a.kids[0]) == kr && self.const_of(a.kids[1]) == Some(1) {
                            step = -1;
                            return true;
                        }
                        false
                    })
                    .is_some()
                {
                    break;
                }
            }
        }
        self.loop_work.steps.insert(key, step);
        step
    }

    fn flip(&mut self, c: u32) -> Option<u32> {
        let r = self.find(c);
        if (r as usize) < self.loop_work.flip_of.len() && self.loop_work.flip_of[r as usize] != 0 {
            return Some(self.loop_work.flip_of[r as usize] - 1);
        }
        if let Some(v) = self.konst.at(r) {
            return self.add_const(v ^ (1u64 << 63));
        }
        None
    }

    fn is_counter(&self, k: u32, d: u64) -> bool {
        let kr = self.find(k);
        self.op_member(k, VgOp::Mu, Some(2), |m| {
            if m.imm != d || m.is_world() || !self.is_const(m.kids[0], 0) {
                return false;
            }
            self.op_member(m.kids[1], VgOp::Add, Some(2), |a| {
                (self.find(a.kids[0]) == kr && self.is_const(a.kids[1], 1))
                    || (self.find(a.kids[1]) == kr && self.is_const(a.kids[0], 1))
            })
            .is_some()
        })
        .is_some()
    }

    fn counted_exit(&mut self, id: u32, d: u64, c: u32, k: u32, variance: &mut Variance) -> bool {
        const SIGN: u64 = 1u64 << 63;
        if !self.is_counter(k, d) {
            return false;
        }
        let kr = self.find(k);
        let mut bound: Option<u32> = None;
        let _ = self.op_member(c, VgOp::Xor, Some(2), |not| {
            if !self.is_const(not.kids[1], 1) {
                return false;
            }
            self.op_member(not.kids[0], VgOp::SetLt, Some(2), |lt| {
                if variance.is_variant(&self.nodes, d, lt.kids[1]) {
                    return false;
                }
                let ok = self
                    .op_member(lt.kids[0], VgOp::Xor, Some(2), |x| {
                        self.find(x.kids[0]) == kr && self.is_const(x.kids[1], SIGN)
                    })
                    .is_some();
                if ok {
                    bound = Some(lt.kids[1]);
                }
                ok
            })
            .is_some()
        });
        let Some(bound) = bound else {
            return false;
        };
        if let Some(flipped) =
            self.op_member(bound, VgOp::Xor, Some(2), |x| self.is_const(x.kids[1], SIGN))
        {
            let target = self.nodes[flipped as usize].kids[0];
            return self.union(id, target);
        }
        let Some(s) = self.add_const(SIGN) else {
            return false;
        };
        self.add_node(VgOp::Xor, 0, None, &[bound, s])
            .is_some_and(|e| self.union(id, e))
    }

    fn eta_assume(&mut self, id: u32, c: u32, v: u32) -> bool {
        let key = (self.find(c), self.find(v));
        let val = match self.loop_work.exit_values.get(&key).copied() {
            Some(m) if m.at == self.unions => m.value,
            _ => {
                let value = self.exit_assumption(key.0, key.1);
                self.loop_work.exit_values.insert(
                    key,
                    ExitValue {
                        at: self.unions,
                        value,
                    },
                );
                value
            }
        };
        if val < 0 {
            return false;
        }
        self.add_const(val as u64)
            .is_some_and(|k| self.union(id, k))
    }

    fn exit_assumption(&mut self, c: u32, v: u32) -> i8 {
        if c == v {
            return 1;
        }
        if self.loop_negates(v, c) || self.loop_negates(c, v) {
            return 0;
        }
        let and_key = (self.find(v) as usize) * OP_KINDS + op_kind(VgOp::And).unwrap();
        if and_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[and_key] as usize;
            let hi = self.loop_work.by_op.start[and_key + 1] as usize;
            let ands: SmallVec<[u32; 8]> =
                SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for m in ands {
                if self.nodes[m as usize].kids.len() == 2 {
                    let a = self.find(self.nodes[m as usize].kids[0]);
                    let b = self.find(self.nodes[m as usize].kids[1]);
                    if self.loop_negates(c, a)
                        || self.loop_negates(c, b)
                        || self.loop_negates(a, c)
                        || self.loop_negates(b, c)
                    {
                        return 0;
                    }
                }
            }
        }
        -1
    }

    fn loop_negates(&mut self, x: u32, y: u32) -> bool {
        let (lo, hi) = self.negation_partners(x);
        self.loop_work.negations.arena[lo..hi]
            .binary_search(&y)
            .is_ok()
    }

    fn negation_partners(&mut self, x: u32) -> (usize, usize) {
        if (x as usize) >= self.loop_work.negations.at.len() {
            return (0, 0);
        }
        let epoch = self.unions.wrapping_add(1);
        if self.loop_work.negations.at[x as usize] == epoch {
            let (lo, hi) = self.loop_work.negations.spans[x as usize];
            return (lo as usize, hi as usize);
        }
        if self.loop_work.negations.epoch != epoch {
            self.loop_work.negations.arena.clear();
            self.loop_work.negations.epoch = epoch;
        }
        let lo = self.loop_work.negations.arena.len();
        let xor_key = (self.find(x) as usize) * OP_KINDS + op_kind(VgOp::Xor).unwrap();
        if xor_key + 1 < self.loop_work.by_op.start.len() {
            let slo = self.loop_work.by_op.start[xor_key] as usize;
            let shi = self.loop_work.by_op.start[xor_key + 1] as usize;
            for idx in slo..shi {
                let m = self.loop_work.by_op.nodes[idx];
                let nd = &self.nodes[m as usize];
                if nd.kids.len() == 2 && self.konst.at(self.find(nd.kids[1])) == Some(1) {
                    self.loop_work.negations.arena.push(self.find(nd.kids[0]));
                }
            }
        }
        self.loop_work.negations.arena[lo..].sort_unstable();
        let mut unique = lo;
        for i in lo..self.loop_work.negations.arena.len() {
            if unique == lo
                || self.loop_work.negations.arena[i] != self.loop_work.negations.arena[unique - 1]
            {
                self.loop_work.negations.arena[unique] = self.loop_work.negations.arena[i];
                unique += 1;
            }
        }
        self.loop_work.negations.arena.truncate(unique);
        self.loop_work.negations.at[x as usize] = epoch;
        self.loop_work.negations.spans[x as usize] = (lo as u32, unique as u32);
        (lo, unique)
    }

    fn eta_boolean(&mut self, id: u32, d: u64, c: u32, v: u32) -> bool {
        for op in [VgOp::And, VgOp::Or, VgOp::Xor] {
            let Some(m) = self.op_member(v, op, Some(2), |nd| {
                op != VgOp::Xor || self.is_const(nd.kids[1], 1)
            }) else {
                continue;
            };
            let k0 = self.nodes[m as usize].kids[0];
            let k1 = self.nodes[m as usize].kids[1];
            let Some(x) = self.add_node(VgOp::Eta, d, None, &[c, k0]) else {
                return false;
            };
            let y = if op != VgOp::Xor {
                let Some(ey) = self.add_node(VgOp::Eta, d, None, &[c, k1]) else {
                    return false;
                };
                ey
            } else {
                k1
            };
            return self
                .add_node(op, 0, None, &[x, y])
                .is_some_and(|e| self.union(id, e));
        }
        false
    }

    fn eta_distribute(
        &mut self,
        id: u32,
        d: u64,
        c: u32,
        v: u32,
        variance: &mut Variance,
    ) -> bool {
        let Some(m) = self.distributable(d, v, variance) else {
            return false;
        };
        let (op, k0, k1) = {
            let nd = &self.nodes[m as usize];
            (nd.op, nd.kids[0], nd.kids[1])
        };
        let invariant_first = !variance.is_variant(&self.nodes, d, k0);
        let (inv, varying) = if invariant_first { (k0, k1) } else { (k1, k0) };
        let Some(e) = self.add_node(VgOp::Eta, d, None, &[c, varying]) else {
            return false;
        };
        let kids = if invariant_first { [inv, e] } else { [e, inv] };
        self.add_node(op, 0, None, &kids)
            .is_some_and(|r| self.union(id, r))
    }

    fn distributable(&mut self, d: u64, v: u32, variance: &mut Variance) -> Option<u32> {
        let key = (d, self.find(v));
        if let Some(&m) = self.loop_work.distributed.get(&key) {
            return if m >= 0 { Some(m as u32) } else { None };
        }
        let found = self.member_with(
            v,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.kids.len() == 2
                    && nd.op.is_pure_node(2)
                    && variance.is_variant(&self.nodes, d, nd.kids[0])
                        != variance.is_variant(&self.nodes, d, nd.kids[1])
            },
            |m| m,
        );
        self.loop_work
            .distributed
            .insert(key, found.map_or(-1, |m| m as i32));
        found
    }

    fn eta_load(&mut self, id: u32, d: u64, c: u32, v: u32, variance: &mut Variance) -> bool {
        let Some(l) = self.member_with(
            v,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Load
                    && nd.kids.len() == 3
                    && !variance.is_variant(&self.nodes, d, nd.kids[2])
            },
            |m| m,
        ) else {
            return false;
        };
        let (k0, k1, k2, imm, text) = {
            let nd = &self.nodes[l as usize];
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.imm, nd.text)
        };
        let Some(w) = self.add_node(VgOp::Eta, d, Some(*SYM_W), &[c, k0]) else {
            return false;
        };
        let Some(b) = self.add_node(VgOp::Eta, d, None, &[c, k1]) else {
            return false;
        };
        self.add_node(VgOp::Load, imm, text, &[w, b, k2])
            .is_some_and(|r| self.union(id, r))
    }

    pub(crate) fn load_over_eta(&mut self, load: u32, variance: &mut Variance) -> bool {
        let (l0, l1, l2, imm, text) = {
            let nd = &self.nodes[load as usize];
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.imm, nd.text)
        };
        let Some(e) = self.member_with(
            l0,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Eta && nd.is_world() && nd.kids.len() == 2
            },
            |m| m,
        ) else {
            return false;
        };
        let (d, ek0, ek1) = {
            let nd = &self.nodes[e as usize];
            (nd.imm, nd.kids[0], nd.kids[1])
        };
        if variance.is_variant(&self.nodes, d, l1) || variance.is_variant(&self.nodes, d, l2) {
            return false;
        }
        let Some(inner) = self.add_node(VgOp::Load, imm, text, &[ek1, l1, l2]) else {
            return false;
        };
        self.add_node(VgOp::Eta, d, None, &[ek0, inner])
            .is_some_and(|r| self.union(load, r))
    }

    fn fold_split(&mut self, id: u32, d: u64, x: u32, next: u32) -> bool {
        if self.loop_work.folded.contains(&id) {
            return false;
        }
        let a = self.find(id);
        let mut found: Option<(VgOp, u32)> = None;
        let mut link = self.classes.first(self.find(next));
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.next[m as usize];
            let candidate = {
                let nd = &self.nodes[m as usize];
                if let Some(identity) = fold_identity(nd.op)
                    && nd.kids.len() == 2
                    && !self.is_const(x, identity)
                {
                    if self.find(nd.kids[0]) == a {
                        Some((nd.op, nd.kids[1]))
                    } else if self.find(nd.kids[1]) == a {
                        Some((nd.op, nd.kids[0]))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((op, g)) = candidate
                && !self.reaches(g, id)
            {
                found = Some((op, g));
                break;
            }
            link = next_link;
        }
        let Some((op, g)) = found else {
            return false;
        };
        self.loop_work.folded.insert(id);
        let identity = fold_identity(op).unwrap();
        let Some(eps) = self.add_const(identity) else {
            return false;
        };
        let Some(fold) = self.add_cyclic(VgOp::Mu, d, None) else {
            return false;
        };
        let Some(step) = self.add_node(op, 0, None, &[fold, g]) else {
            return false;
        };
        self.nodes[fold as usize].kids.push(eps);
        self.nodes[fold as usize].kids.push(step);
        self.add_node(op, 0, None, &[x, fold])
            .is_some_and(|r| self.union(id, r))
    }

    /// Reports whether any node in `target`'s class is reachable from `from`.
    pub(crate) fn reaches(&mut self, from: u32, target: u32) -> bool {
        let t = self.find(target);
        if self.reach_mark.len() < self.nodes.len() {
            self.reach_mark.resize(self.nodes.len(), 0);
        }
        next_stamp(&mut self.reach_stamp, &mut self.reach_mark);
        let stamp = self.reach_stamp;
        self.reach_stack.clear();
        self.reach_stack.push(from);
        while let Some(x) = self.reach_stack.pop() {
            if self.find(x) == t {
                self.reach_stack.clear();
                return true;
            }
            let xu = x as usize;
            if self.reach_mark[xu] == stamp {
                continue;
            }
            self.reach_mark[xu] = stamp;
            self.reach_stack.extend_from_slice(&self.nodes[xu].kids);
        }
        false
    }

    fn bounded_index(&mut self, id: u32, op: VgOp, x: u32, y: u32) -> bool {
        for (a, b) in [(x, y), (y, x)] {
            if self.is_const(b, 0) {
                return if op == VgOp::Or {
                    self.union(id, a)
                } else {
                    self.union(id, b)
                };
            }
            if op != VgOp::And {
                continue;
            }
            if self.implies_bounded(a, b) {
                return self.union(id, a);
            }
            if let Some(not) =
                self.op_member(b, VgOp::Xor, Some(2), |n| self.is_const(n.kids[1], 1))
            {
                let inner = self.nodes[not as usize].kids[0];
                if self.implies_bounded(a, inner) {
                    return self.add_const(0).is_some_and(|z| self.union(id, z));
                }
            }
        }
        false
    }

    fn implies_bounded(&mut self, a: u32, b: u32) -> bool {
        // Find unsigned less `k <u E` in class `a`.
        let lt_key = (self.find(a) as usize) * OP_KINDS + op_kind(VgOp::SetLt).unwrap();
        let mut ke: Option<(u32, u32)> = None;
        if lt_key + 1 < self.loop_work.by_op.start.len() {
            let lo = self.loop_work.by_op.start[lt_key] as usize;
            let hi = self.loop_work.by_op.start[lt_key + 1] as usize;
            let lts: SmallVec<[u32; 8]> = SmallVec::from_slice(&self.loop_work.by_op.nodes[lo..hi]);
            for m in lts {
                if self.nodes[m as usize].kids.len() == 2 {
                    let k0 = self.nodes[m as usize].kids[0];
                    let k1 = self.nodes[m as usize].kids[1];
                    if let (Some(k), Some(e)) = (self.flip(k0), self.flip(k1)) {
                        ke = Some((k, e));
                        break;
                    }
                }
            }
        }
        let Some((k, e)) = ke else {
            return false;
        };
        let kr = self.find(k);
        let Some(lt_b) =
            self.op_member(b, VgOp::SetLt, Some(2), |lt| self.find(lt.kids[0]) == kr)
        else {
            return false;
        };
        let n = self.nodes[lt_b as usize].kids[1];

        let key = (self.find(e), self.find(n));
        if let Some(&v) = self.loop_work.bounded.get(&key) {
            return v;
        }
        let mut v = false;
        for opaque in [true, false] {
            let mut arena = ExprArena::with_capacity(32);
            let mut atoms: DetHashMap<u32, u32> = det_map();
            let mut memo: DetHashMap<u32, BvExprId> = det_map();
            let mut visiting: DetHashSet<u32> = det_set();
            if opaque {
                let nr = self.find(n);
                atoms.insert(nr, 0);
                let v0 = arena.var(0);
                memo.insert(nr, v0);
            }
            let ex = self.bv_expr(e, &mut arena, &mut atoms, &mut memo, &mut visiting);
            let nx = self.bv_expr(n, &mut arena, &mut atoms, &mut memo, &mut visiting);
            let zero = arena.const_val(0);
            let eq0 = arena.set_eq(ex, zero);
            let ge0 = arena.set_ge(ex, zero);
            let len = arena.set_le(ex, nx);
            let in_range = arena.and(ge0, len);
            let fact = arena.or(eq0, in_range);
            let one = arena.const_val(1);
            if prove_equal_in_arena(&arena, fact, one, FP_LIMIT) {
                v = true;
                break;
            }
        }
        self.loop_work.bounded.insert(key, v);
        v
    }

    fn bv_expr(
        &self,
        c: u32,
        arena: &mut ExprArena,
        atoms: &mut DetHashMap<u32, u32>,
        memo: &mut DetHashMap<u32, BvExprId>,
        visiting: &mut DetHashSet<u32>,
    ) -> BvExprId {
        if let Some(v) = self.const_of(c) {
            return arena.const_val(v);
        }
        let r = self.find(c);
        if let Some(&e) = memo.get(&r) {
            return e;
        }
        let mk_atom = |atoms: &mut DetHashMap<u32, u32>, arena: &mut ExprArena| {
            let next_id = atoms.len() as u32;
            let id = *atoms.entry(r).or_insert(next_id);
            arena.var(id)
        };
        if visiting.contains(&r) {
            return mk_atom(atoms, arena);
        }
        visiting.insert(r);
        let mut out: Option<BvExprId> = None;
        let mut link = self.classes.first(r);
        while link != 0 {
            let m = link - 1;
            let nd = &self.nodes[m as usize];
            match (nd.op, nd.kids.len()) {
                (VgOp::Add | VgOp::Sub | VgOp::Mul | VgOp::And | VgOp::Or | VgOp::Xor, 2) => {
                    let a = self.bv_expr(nd.kids[0], arena, atoms, memo, visiting);
                    let b = self.bv_expr(nd.kids[1], arena, atoms, memo, visiting);
                    out = Some(match nd.op {
                        VgOp::Add => arena.add(a, b),
                        VgOp::Sub => arena.sub(a, b),
                        VgOp::Mul => arena.mul(a, b),
                        VgOp::And => arena.and(a, b),
                        VgOp::Or => arena.or(a, b),
                        VgOp::Xor => arena.xor(a, b),
                        _ => unreachable!(),
                    });
                    break;
                }
                (VgOp::SetLt | VgOp::SetEq, 2) => {
                    let a = self.bv_expr(nd.kids[0], arena, atoms, memo, visiting);
                    let b = self.bv_expr(nd.kids[1], arena, atoms, memo, visiting);
                    out = Some(if nd.op == VgOp::SetLt {
                        arena.set_lt(a, b)
                    } else {
                        arena.set_eq(a, b)
                    });
                    break;
                }
                (VgOp::Shl | VgOp::Sar, 2) => {
                    if let Some(amt) = self.const_of(nd.kids[1]) {
                        let a = self.bv_expr(nd.kids[0], arena, atoms, memo, visiting);
                        out = Some(if nd.op == VgOp::Shl {
                            arena.shl(a, amt & 63)
                        } else {
                            arena.sar(a, amt & 63)
                        });
                        break;
                    }
                }
                (VgOp::Gamma, 3) if !nd.is_world() => {
                    let cond = self.bv_expr(nd.kids[0], arena, atoms, memo, visiting);
                    let t = self.bv_expr(nd.kids[1], arena, atoms, memo, visiting);
                    let f = self.bv_expr(nd.kids[2], arena, atoms, memo, visiting);
                    out = Some(arena.select(cond, t, f));
                    break;
                }
                _ => {}
            }
            link = self.classes.next[m as usize];
        }
        visiting.remove(&r);
        let res = out.unwrap_or_else(|| mk_atom(atoms, arena));
        memo.insert(r, res);
        res
    }

    fn unfold(
        &mut self,
        id: u32,
        d: u64,
        w: Option<Sym>,
        c: u32,
        v: u32,
        variance: &mut Variance,
    ) -> bool {
        if self.loop_work.unfold_done.contains(&id) {
            return false;
        }
        let depth = self.loop_work.unfold_depth.get(&id).copied().unwrap_or(0);
        if depth >= UNFOLD_LIMIT {
            return false;
        }
        let Some(trip) = self.trip_count(c, d, variance, UNFOLD_LIMIT - depth) else {
            return false;
        };
        self.loop_work.unfold_done.insert(id);
        let mut memo = self.loop_work.unfold_memo.remove(&d).unwrap_or_default();
        let res = if trip == 0 {
            self.unfold_sigma(d, v, &mut memo, variance)
                .is_some_and(|x| self.union(id, x))
        } else {
            let mut pending = Vec::new();
            match (
                self.unfold_tau(d, c, &mut memo, &mut pending, variance),
                self.unfold_tau(d, v, &mut memo, &mut pending, variance),
            ) {
                (Some(sc), Some(sv)) if self.unfold_patch(d, &mut memo, &mut pending, variance) => {
                    if let Some(e) = self.add_node(VgOp::Eta, d, w, &[sc, sv]) {
                        self.loop_work.unfold_depth.insert(e, depth + 1);
                        self.union(id, e)
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        self.loop_work.unfold_memo.insert(d, memo);
        res
    }

    fn ensure_exit_tests(&mut self) {
        if self.loop_work.exit_tests_ok {
            return;
        }
        self.loop_work.exit_tests_of.clear();
        let mut done: DetHashSet<(u64, u32)> = det_set();
        for i in 0..self.graph {
            let (op, imm, k0) = {
                let nd = &self.nodes[i as usize];
                if nd.op != VgOp::Eta || nd.kids.len() != 2 {
                    continue;
                }
                (nd.op, nd.imm, nd.kids[0])
            };
            let _ = op;
            let r = self.find(k0);
            if !done.insert((imm, r)) {
                continue;
            }
            let mut link = self.classes.first(r);
            while link != 0 {
                let m = link - 1;
                let nd = &self.nodes[m as usize];
                let k = ExitShape {
                    d: imm,
                    op: nd.op,
                    text: nd.text,
                };
                let list = self.loop_work.exit_tests_of.entry(k).or_default();
                if list.last().copied() != Some(r) {
                    list.push(r);
                }
                link = self.classes.next[m as usize];
            }
        }
        self.loop_work.exit_tests_ok = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        id: u32,
        n: u32,
        d: u64,
        w: Option<Sym>,
        c: u32,
        v: u32,
        variance: &mut Variance,
    ) -> bool {
        if id >= self.graph || self.loop_work.rotated.contains(&id) {
            return false;
        }
        self.ensure_exit_tests();
        let top_shape = ExitShape {
            d,
            op: self.nodes[c as usize].op,
            text: self.nodes[c as usize].text,
        };
        let candidates: SmallVec<[u32; 8]> = self
            .loop_work
            .exit_tests_of
            .get(&top_shape)
            .map(|v| SmallVec::from_slice(v))
            .unwrap_or_default();

        let cr = self.find(c);
        let mut matched: DetHashMap<(u32, u32), bool> = det_map();
        let mut steps = ROTATE_STEPS as isize;
        let has_partner = candidates.iter().any(|&y| {
            self.find(y) != cr && self.holds_next(d, c, y, variance, &mut matched, &mut steps)
        });
        if !has_partner {
            return false;
        }

        let mut memo = self.loop_work.unfold_memo.remove(&d).unwrap_or_default();
        let first = self.unfold_sigma(d, c, &mut memo, variance);
        if let Some(f) = first
            && self.find(f) >= n
        {
            self.loop_work.unfold_memo.insert(d, memo);
            return false;
        }
        self.loop_work.rotated.insert(id);
        let res = (|| -> Option<bool> {
            let first = first?;
            let leave = self.unfold_sigma(d, v, &mut memo, variance)?;
            let nc = self.unfold_next(d, c, &mut memo, variance)?;
            let nv = self.unfold_next(d, v, &mut memo, variance)?;
            let e = self.add_node(VgOp::Eta, d, w, &[nc, nv])?;
            let g = self.add_node(VgOp::Gamma, 0, w, &[first, leave, e])?;
            Some(self.union(id, g))
        })()
        .unwrap_or(false);
        self.loop_work.unfold_memo.insert(d, memo);
        res
    }

    fn holds_next(
        &self,
        d: u64,
        x: u32,
        y: u32,
        variance: &mut Variance,
        memo: &mut DetHashMap<(u32, u32), bool>,
        steps: &mut isize,
    ) -> bool {
        let y = self.find(y);
        let key = (x, y);
        if let Some(&r) = memo.get(&key) {
            return r;
        }
        memo.insert(key, false);
        if *steps <= 0 {
            return false;
        }
        *steps -= 1;
        let nd = &self.nodes[x as usize];
        let r = if !variance.is_variant(&self.nodes, d, x) || nd.kids.is_empty() {
            self.find(x) == y
        } else if nd.op == VgOp::Mu && nd.imm == d {
            nd.kids.len() == 2 && self.find(nd.kids[1]) == y
        } else if matches!(nd.op, VgOp::Mu | VgOp::Eta) {
            nd.imm <= d && self.find(x) == y
        } else {
            let comm = commuted_pair(nd.op, nd.kids.len());
            let mut found = false;
            let mut link = self.classes.first(y);
            while link != 0 && !found && *steps > 0 {
                *steps -= 1;
                let mid = link - 1;
                let m = &self.nodes[mid as usize];
                if m.op == nd.op
                    && m.imm == nd.imm
                    && m.text == nd.text
                    && m.kids.len() == nd.kids.len()
                {
                    found = self.kids_hold_next(d, &nd.kids, &m.kids, variance, memo, steps);
                    if !found
                        && let Some(c) = comm
                    {
                        let swapped = [m.kids[c + 1], m.kids[c]];
                        found = self.kids_hold_next(
                            d,
                            &nd.kids[c..c + 2],
                            &swapped,
                            variance,
                            memo,
                            steps,
                        ) && self.kids_hold_next(
                            d,
                            &nd.kids[..c],
                            &m.kids[..c],
                            variance,
                            memo,
                            steps,
                        ) && self.kids_hold_next(
                            d,
                            &nd.kids[c + 2..],
                            &m.kids[c + 2..],
                            variance,
                            memo,
                            steps,
                        );
                    }
                }
                link = self.classes.next[mid as usize];
            }
            found
        };
        memo.insert(key, r);
        r
    }

    fn kids_hold_next(
        &self,
        d: u64,
        xs: &[u32],
        ys: &[u32],
        variance: &mut Variance,
        memo: &mut DetHashMap<(u32, u32), bool>,
        steps: &mut isize,
    ) -> bool {
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            if !self.holds_next(d, x, y, variance, memo, steps) {
                return false;
            }
        }
        true
    }

    fn trip_count(&self, c: u32, d: u64, variance: &mut Variance, limit: usize) -> Option<usize> {
        let mut mus: Vec<u32> = Vec::new();
        let mut seen: DetHashSet<u32> = det_set();

        fn scan(
            p: &Prover,
            x: u32,
            d: u64,
            variance: &mut Variance,
            mus: &mut Vec<u32>,
            seen: &mut DetHashSet<u32>,
        ) -> bool {
            if p.const_of(x).is_some() || !seen.insert(x) {
                return true;
            }
            let nd = &p.nodes[x as usize];
            if nd.op == VgOp::Mu && nd.imm == d && nd.kids.len() == 2 {
                mus.push(x);
                return scan(p, nd.kids[0], d, variance, mus, seen)
                    && scan(p, nd.kids[1], d, variance, mus, seen);
            }
            if !variance.is_variant(&p.nodes, d, x) {
                return true;
            }
            if (nd.op == VgOp::Gamma && !nd.is_world() && nd.kids.len() == 3)
                || (nd.op.is_pure_node(nd.kids.len())
                    && (nd.kids.len() == 1 || nd.kids.len() == 2))
            {
                return nd
                    .kids
                    .iter()
                    .all(|&k| scan(p, k, d, variance, mus, seen));
            }
            false
        }

        if !scan(self, c, d, variance, &mut mus, &mut seen) || mus.is_empty() {
            return None;
        }

        fn eval(
            p: &Prover,
            x: u32,
            d: u64,
            env: &DetHashMap<u32, Affine>,
            variance: &mut Variance,
            memo: &mut DetHashMap<u32, Affine>,
        ) -> Option<Affine> {
            if let Some(v) = p.const_of(x) {
                return Some(Affine {
                    c: v,
                    terms: SmallVec::new(),
                });
            }
            if let Some(v) = memo.get(&x) {
                return Some(v.clone());
            }
            let nd = &p.nodes[x as usize];
            let v = if nd.op == VgOp::Mu && nd.imm == d {
                env.get(&x)?.clone()
            } else if !variance.is_variant(&p.nodes, d, x) {
                let mut base = Affine {
                    c: 0,
                    terms: SmallVec::from_slice(&[(p.find(x), 1)]),
                };
                if matches!(nd.op, VgOp::Add | VgOp::Sub | VgOp::Mul | VgOp::Shl)
                    && nd.kids.len() == 2
                    && let (Some(a), Some(b)) = (
                        eval(p, nd.kids[0], d, env, variance, memo),
                        eval(p, nd.kids[1], d, env, variance, memo),
                    )
                    && let Some(f) = a.op(nd.op, &b)
                {
                    base = f;
                }
                base
            } else if nd.op == VgOp::Gamma {
                let cond = eval(p, nd.kids[0], d, env, variance, memo)?;
                if !cond.terms.is_empty() {
                    return None;
                }
                let arm = if cond.c != 0 { nd.kids[1] } else { nd.kids[2] };
                eval(p, arm, d, env, variance, memo)?
            } else {
                let a = eval(p, nd.kids[0], d, env, variance, memo)?;
                let b = if nd.kids.len() == 2 {
                    eval(p, nd.kids[1], d, env, variance, memo)?
                } else {
                    Affine::default()
                };
                a.op(nd.op, &b)?
            };
            memo.insert(x, v.clone());
            Some(v)
        }

        let mut env: DetHashMap<u32, Affine> = det_map();
        for &m in &mus {
            let mut init_memo = det_map();
            let v = eval(self, self.nodes[m as usize].kids[0], d, &env, variance, &mut init_memo)?;
            env.insert(m, v);
        }
        for t in 0..limit {
            let mut memo = det_map();
            let exit = eval(self, c, d, &env, variance, &mut memo)?;
            if !exit.terms.is_empty() {
                return None;
            }
            if exit.c != 0 {
                return Some(t);
            }
            let mut next_env: DetHashMap<u32, Affine> = det_map();
            for &m in &mus {
                let v = eval(self, self.nodes[m as usize].kids[1], d, &env, variance, &mut memo)?;
                next_env.insert(m, v);
            }
            env = next_env;
        }
        None
    }

    pub(crate) fn unfold_sigma(
        &mut self,
        d: u64,
        x: u32,
        memo: &mut UnfoldMemo,
        variance: &mut Variance,
    ) -> Option<u32> {
        self.unfold_rebuild(d, x, &mut memo.first, variance, |this, m| {
            Some(this.nodes[m as usize].kids[0])
        })
    }

    pub(crate) fn unfold_next(
        &mut self,
        d: u64,
        x: u32,
        memo: &mut UnfoldMemo,
        variance: &mut Variance,
    ) -> Option<u32> {
        self.unfold_rebuild(d, x, &mut memo.next, variance, |this, m| {
            let nd = &this.nodes[m as usize];
            if nd.kids.len() == 2 {
                Some(nd.kids[1])
            } else {
                None
            }
        })
    }

    fn unfold_tau(
        &mut self,
        d: u64,
        x: u32,
        memo: &mut UnfoldMemo,
        pending: &mut Vec<u32>,
        variance: &mut Variance,
    ) -> Option<u32> {
        self.unfold_rebuild(d, x, &mut memo.shifted, variance, |this, m| {
            let (imm, text, arity) = {
                let nd = &this.nodes[m as usize];
                (nd.imm, nd.text, nd.kids.len())
            };
            if arity != 2 {
                return None;
            }
            let s = this.add_cyclic(VgOp::Mu, imm, text)?;
            pending.push(m);
            Some(s)
        })
    }

    fn unfold_patch(
        &mut self,
        d: u64,
        memo: &mut UnfoldMemo,
        pending: &mut Vec<u32>,
        variance: &mut Variance,
    ) -> bool {
        while let Some(m) = pending.pop() {
            let next = self.nodes[m as usize].kids[1];
            let Some(init) = self.unfold_sigma(d, next, memo, variance) else {
                return false;
            };
            let Some(step) = self.unfold_tau(d, next, memo, pending, variance) else {
                return false;
            };
            let shifted_m = memo.shifted[&m] as u32;
            self.nodes[shifted_m as usize].kids.push(init);
            self.nodes[shifted_m as usize].kids.push(step);
        }
        true
    }

    fn unfold_rebuild(
        &mut self,
        d: u64,
        x: u32,
        map: &mut DetHashMap<u32, i32>,
        variance: &mut Variance,
        mut mu_fn: impl FnMut(&mut Self, u32) -> Option<u32>,
    ) -> Option<u32> {
        fn rec(
            p: &mut Prover,
            d: u64,
            x: u32,
            map: &mut DetHashMap<u32, i32>,
            variance: &mut Variance,
            mu_fn: &mut impl FnMut(&mut Prover, u32) -> Option<u32>,
        ) -> Option<u32> {
            if let Some(&r) = map.get(&x) {
                return if r >= 0 { Some(r as u32) } else { None };
            }
            let (op, imm, text, kids_orig) = {
                let nd = &p.nodes[x as usize];
                (nd.op, nd.imm, nd.text, nd.kids.clone())
            };
            let r = if !variance.is_variant(&p.nodes, d, x) || kids_orig.is_empty() {
                x
            } else if op == VgOp::Mu && imm == d {
                mu_fn(p, x)?
            } else if matches!(op, VgOp::Mu | VgOp::Eta) {
                if imm > d {
                    return None;
                }
                x
            } else {
                map.insert(x, -1);
                let mut kids: SmallVec<[u32; 4]> = SmallVec::with_capacity(kids_orig.len());
                let mut same = true;
                for &kid in &kids_orig {
                    let nk = rec(p, d, kid, map, variance, mu_fn)?;
                    kids.push(nk);
                    same = same && nk == kid;
                }
                if same {
                    x
                } else {
                    p.add_node(op, imm, text, &kids)?
                }
            };
            map.insert(x, r as i32);
            Some(r)
        }
        rec(self, d, x, map, variance, &mut mu_fn)
    }
}
