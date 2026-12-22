//! Core value-graph equivalence prover: union-find e-graph, hash-consing,
//! staged normalization loop, memory forwarding, ring normalization, congruence
//! closure, and thread-local scratch pooling.

use std::cell::{Cell, RefCell};

use hi_base::{DetHashMap, SmallVec, Sym, VgNodeId, det_map};
use hi_bv::{BvExprId, ExprArena, eval_op, ring_key_in_arena};

use crate::address::{WordAddr, WordCmp};
use crate::bisim::BisimScratch;
use crate::fingerprint::FpScratch;
use crate::gamma::GammaWork;
use crate::graph::{
    Graph, Node, SYM_COPY, SYM_FILL, SYM_GET, VgOp, commuted_pair, hash_header, is_world_text,
    memory_neutral, resolve_text,
};
use crate::loops::{LoopWork, Variance};
use crate::ranges::RangeWork;
use crate::table::{ChainTable, ClassMembers, ClassMemo, Constants, mix_word};

/// Maximum rounds for `normalize_staged`'s gamma-free first stage.
const STAGED_ROUNDS: usize = 64;

/// Maximum node-visit budget multiplier per normalization run (`4 * budget`).
const STEP_ROUNDS: usize = 4;

/// Prover-internal node using raw 0-based `u32` operand indices for fast
/// unchecked-style array indexing and zero-conversion union-find lookups.
#[derive(Clone, Debug)]
pub(crate) struct PNode {
    pub op: VgOp,
    pub imm: u64,
    pub text: Option<Sym>,
    pub kids: SmallVec<[u32; 4]>,
}

impl PNode {
    #[inline]
    pub fn from_graph_node(n: &Node) -> Self {
        Self {
            op: n.op,
            imm: n.imm,
            text: n.text,
            kids: n.kids.iter().map(|k| k.as_u32()).collect(),
        }
    }

    #[inline]
    pub fn is_world(&self) -> bool {
        is_world_text(self.text)
    }

    #[inline]
    pub fn header_hash(&self) -> u64 {
        hash_header(self.op, self.imm, self.text, self.kids.len())
    }
}

#[inline]
pub(crate) fn hash_pnode_kids(header_hash: u64, kids: &[u32]) -> u64 {
    let mut h = header_hash;
    for &k in kids {
        h = mix_word(h, k as u64);
    }
    h
}

#[inline]
pub(crate) fn same_pnode(a: &PNode, ak: &[u32], b: &PNode, bk: &[u32]) -> bool {
    a.op == b.op && a.imm == b.imm && a.text == b.text && ak == bk
}

/// Convergence and resource usage telemetry of one value-graph proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub rounds: usize,
    pub nodes: usize,
    pub converged: bool,
    pub budget_exhausted: bool,
}

/// Reusable scratch for congruence closure across rounds.
#[derive(Clone, Debug, Default)]
pub(crate) struct CongruenceScratch {
    seen: ChainTable,
    next: Vec<u32>,
    offsets: Vec<usize>,
    pub(crate) kids: Vec<u32>,
}

/// Value-graph equivalence prover holding e-graph state and reusable scratch
/// buffers across normalization rounds.
#[derive(Default)]
pub struct Prover {
    pub(crate) nodes: Vec<PNode>,
    pub(crate) graph: u32,
    pub(crate) header_hashes: Vec<u64>,
    pub(crate) hash: ChainTable,
    pub(crate) chain: Vec<u32>,
    pub(crate) parent: Vec<Cell<u32>>,
    pub(crate) budget: usize,
    pub(crate) unions: u32,
    pub(crate) kid_scratch: SmallVec<[u32; 8]>,
    pub(crate) konst: Constants,
    pub(crate) classes: ClassMembers,
    pub(crate) congruence_work: CongruenceScratch,
    pub(crate) gamma_work: GammaWork,
    pub(crate) bisim_work: BisimScratch,
    pub(crate) fp_work: FpScratch,
    pub(crate) loop_work: LoopWork,
    pub(crate) range_work: RangeWork,
    pub(crate) var_offsets: Vec<usize>,
    pub(crate) var_users: Vec<u32>,
    pub(crate) reach_mark: Vec<u32>,
    pub(crate) reach_stamp: u32,
    pub(crate) reach_stack: Vec<u32>,
    pub(crate) derived: DetHashMap<(u32, u32), bool>,
    pub(crate) derived_at: u32,
    pub(crate) sealed: Vec<i32>,
    pub(crate) sealed_ok: bool,
    pub(crate) word_sums: DetHashMap<(u32, u32), u32>,
    pub(crate) word_sums_ok: bool,
    pub(crate) scaled_of: ClassMemo,
    pub(crate) scaled_bases: ClassMemo,
    pub(crate) displaced: ClassMemo,
    pub(crate) gamma_free: bool,
    pub(crate) ordered: bool,
}

thread_local! {
    static PROVER_POOL: RefCell<Option<Box<Prover>>> = const { RefCell::new(None) };
}

fn acquire_prover() -> Box<Prover> {
    PROVER_POOL.with(|cell| cell.borrow_mut().take().unwrap_or_else(|| Box::new(Prover::new())))
}

fn release_prover(mut p: Box<Prover>) {
    if p.nodes.len() > (8 << 10) || p.congruence_work.kids.capacity() > (64 << 10) {
        return;
    }
    p.nodes.clear();
    PROVER_POOL.with(|cell| {
        *cell.borrow_mut() = Some(p);
    });
}

/// Proves whether nodes `a` and `b` of `g` denote the same value within
/// `budget` e-graph nodes. Does not mutate `g`.
pub fn prove(g: &Graph, a: VgNodeId, b: VgNodeId, budget: usize) -> bool {
    prove_with_stats(g, a, b, budget).0
}

/// Runs [`prove`] and returns explicit convergence and resource statistics.
pub fn prove_with_stats(g: &Graph, a: VgNodeId, b: VgNodeId, budget: usize) -> (bool, Stats) {
    let n = g.nodes.len();
    if a.as_usize() >= n || b.as_usize() >= n || n > budget {
        return (
            false,
            Stats {
                nodes: n,
                budget_exhausted: n > budget,
                ..Stats::default()
            },
        );
    }
    if a == b {
        return (
            true,
            Stats {
                nodes: n,
                converged: true,
                ..Stats::default()
            },
        );
    }
    let mut p = acquire_prover();
    let res = p.prove_graph(g, a.as_u32(), b.as_u32(), budget);
    release_prover(p);
    res
}

impl Prover {
    /// Creates a new reusable prover instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs equivalence proving on `g` for roots `(a, b)` within `budget`.
    pub fn prove_with_stats(&mut self, g: &Graph, a: VgNodeId, b: VgNodeId, budget: usize) -> (bool, Stats) {
        let n = g.nodes.len();
        if a.as_usize() >= n || b.as_usize() >= n || n > budget {
            return (
                false,
                Stats {
                    nodes: n,
                    budget_exhausted: n > budget,
                    ..Stats::default()
                },
            );
        }
        if a == b {
            return (
                true,
                Stats {
                    nodes: n,
                    converged: true,
                    ..Stats::default()
                },
            );
        }
        self.prove_graph(g, a.as_u32(), b.as_u32(), budget)
    }

    fn prove_graph(&mut self, g: &Graph, a: u32, b: u32, budget: usize) -> (bool, Stats) {
        let n = g.nodes.len();
        self.load_graph(&g.nodes, budget);

        // Quick coarsest bisimulation on the input graph as loaded.
        if self.bisim_union() {
            if self.find(a) == self.find(b) {
                return (
                    true,
                    Stats {
                        nodes: n,
                        converged: true,
                        ..Stats::default()
                    },
                );
            }
            self.load_graph(&g.nodes, budget);
        }

        // Quick dead-allocation erasure + bisimulation before full normalization.
        if let Some(erased) = self.erase_dead_allocations(a, b) {
            let erased_len = erased.nodes.len();
            self.load_pnodes(erased.nodes, budget);
            for (u, v) in erased.unions {
                self.union(u, v);
            }
            self.bisim_union();
            self.congruence();
            if self.find(erased.a) == self.find(erased.b) {
                return (
                    true,
                    Stats {
                        nodes: erased_len,
                        converged: true,
                        ..Stats::default()
                    },
                );
            }
            self.load_graph(&g.nodes, budget);
        }

        let (mut st, mut proved) = self.normalize(a, b);
        let saturated = !st.budget_exhausted;
        if !proved && st.budget_exhausted {
            self.load_graph(&g.nodes, budget);
            let (mut rst, rproved) = self.normalize_staged(a, b);
            rst.rounds += st.rounds;
            st = rst;
            proved = rproved;
        }
        if proved || self.bisimilar(a, b) || self.member_bisimilar(a, b) {
            return (true, st);
        }

        // Second dead-allocation erasure retry after normalization.
        if let Some(erased) = self.erase_dead_allocations(a, b) {
            self.load_pnodes(erased.nodes, budget);
            for (u, v) in erased.unions {
                self.union(u, v);
            }
            let (mut est, eproved) = self.normalize(erased.a, erased.b);
            est.rounds += st.rounds;
            st = est;
            if eproved
                || self.bisimilar(erased.a, erased.b)
                || self.member_bisimilar(erased.a, erased.b)
            {
                return (true, st);
            }
        }

        if !saturated {
            return (false, st);
        }

        // Ordered retry: gamma atom ordering rules when the first normalization saturated.
        self.load_graph(&g.nodes, budget);
        self.ordered = true;
        let (mut ost, oproved) = self.normalize(a, b);
        ost.rounds += st.rounds;
        let ok = oproved || self.bisimilar(a, b) || self.member_bisimilar(a, b);
        (ok, ost)
    }

    pub(crate) fn load_graph(&mut self, src: &[Node], budget: usize) {
        let pnodes: Vec<PNode> = src.iter().map(PNode::from_graph_node).collect();
        self.load_pnodes(pnodes, budget);
    }

    pub(crate) fn load_pnodes(&mut self, nodes: Vec<PNode>, budget: usize) {
        let n = nodes.len();
        self.nodes = nodes;
        self.budget = budget;
        self.graph = n as u32;
        self.ordered = false;
        self.gamma_free = false;
        self.loop_work.clear_proof();
        self.unions = self.unions.wrapping_add(1);

        self.header_hashes.clear();
        self.header_hashes.reserve(n);
        self.parent.clear();
        self.parent.reserve(n);
        self.chain.clear();
        self.chain.resize(n, 0);
        self.hash.reset(n);

        for i in 0..n {
            let header = self.nodes[i].header_hash();
            self.header_hashes.push(header);
            let h = hash_pnode_kids(header, &self.nodes[i].kids);
            let slot = self.hash.slot(h);
            let head = self.hash.head_at(slot);
            if self.lookup_slice(
                self.nodes[i].op,
                self.nodes[i].imm,
                self.nodes[i].text,
                &self.nodes[i].kids,
                head,
            )
            .is_none()
            {
                self.chain[i] = head;
                self.hash.set_head(slot, h, (i as u32) + 1);
            }
            self.parent.push(Cell::new(i as u32));
        }
    }

    #[inline]
    fn lookup_slice(
        &self,
        op: VgOp,
        imm: u64,
        text: Option<Sym>,
        kids: &[u32],
        head: u32,
    ) -> Option<u32> {
        let mut link = head;
        while link != 0 {
            let id = link - 1;
            let nd = &self.nodes[id as usize];
            if nd.op == op && nd.imm == imm && nd.text == text && nd.kids.as_slice() == kids {
                return Some(id);
            }
            link = self.chain[id as usize];
        }
        None
    }

    fn normalize(&mut self, a: u32, b: u32) -> (Stats, bool) {
        let steps = STEP_ROUNDS.saturating_mul(self.budget);
        self.normalize_from(a, b, Stats::default(), steps as isize)
    }

    fn normalize_staged(&mut self, a: u32, b: u32) -> (Stats, bool) {
        let mut st = Stats::default();
        let mut steps = STEP_ROUNDS.saturating_mul(self.budget) as isize;
        self.gamma_free = true;
        while st.rounds < STAGED_ROUNDS {
            st.rounds += 1;
            steps -= self.nodes.len() as isize;
            let changed = self.pass(false);
            if self.find(a) == self.find(b) {
                self.gamma_free = false;
                st.nodes = self.nodes.len();
                st.converged = true;
                return (st, true);
            }
            if self.nodes.len() >= self.budget || steps < 2 * (self.nodes.len() as isize) {
                break;
            }
            if changed {
                continue;
            }
            steps -= self.nodes.len() as isize;
            let full_changed = self.pass(true);
            if self.find(a) == self.find(b) {
                self.gamma_free = false;
                st.nodes = self.nodes.len();
                st.converged = true;
                return (st, true);
            }
            if !full_changed {
                break;
            }
        }
        self.gamma_free = false;
        let next_steps = STEP_ROUNDS.saturating_mul(self.budget) as isize;
        self.normalize_from(a, b, st, next_steps)
    }

    fn normalize_from(&mut self, a: u32, b: u32, mut st: Stats, mut steps: isize) -> (Stats, bool) {
        let mut full_at = self.nodes.len();
        loop {
            st.rounds += 1;
            steps -= self.nodes.len() as isize;
            let changed = self.pass(false);
            if self.find(a) == self.find(b) {
                st.nodes = self.nodes.len();
                st.converged = true;
                return (st, true);
            }
            let last = self.nodes.len() >= self.budget || steps < 2 * (self.nodes.len() as isize);
            if changed && !last && self.nodes.len() < 2 * full_at {
                continue;
            }
            full_at = self.nodes.len();
            steps -= self.nodes.len() as isize;
            let full_changed = self.pass(true);
            if self.find(a) == self.find(b) {
                st.nodes = self.nodes.len();
                st.converged = true;
                return (st, true);
            }
            if !changed && !full_changed {
                st.converged = true;
                break;
            }
            if last {
                break;
            }
        }
        st.nodes = self.nodes.len();
        st.budget_exhausted = !st.converged;
        (st, false)
    }

    /// Returns the representative root of `x`'s equivalence class, performing
    /// path halving via interior mutability (`Cell<u32>`).
    #[inline]
    pub(crate) fn find(&self, mut x: u32) -> u32 {
        loop {
            let up = self.parent[x as usize].get();
            if up == x {
                return x;
            }
            let top = self.parent[up as usize].get();
            if top == up {
                return up;
            }
            self.parent[x as usize].set(top);
            x = top;
        }
    }

    /// Merges the classes of `a` and `b`, the smaller root naming the result.
    #[inline]
    pub(crate) fn union(&mut self, a: u32, b: u32) -> bool {
        let mut a = self.find(a);
        let mut b = self.find(b);
        if a == b {
            return false;
        }
        if b < a {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b as usize].set(a);
        self.unions = self.unions.wrapping_add(1);
        true
    }

    /// Returns the node `(op, imm, text, operands)` over its operands' classes,
    /// inserting it when new within `self.budget`.
    pub(crate) fn add_node(
        &mut self,
        op: VgOp,
        imm: u64,
        text: Option<Sym>,
        operands: &[u32],
    ) -> Option<u32> {
        self.kid_scratch.clear();
        for &k in operands {
            self.kid_scratch.push(self.find(k));
        }
        if let Some(c) = commuted_pair(op, self.kid_scratch.len())
            && self.kid_scratch[c + 1] < self.kid_scratch[c]
        {
            self.kid_scratch.swap(c, c + 1);
        }
        let header = hash_header(op, imm, text, self.kid_scratch.len());
        let h = hash_pnode_kids(header, &self.kid_scratch);
        let slot = self.hash.slot(h);
        let head = self.hash.head_at(slot);
        if let Some(id) = self.lookup_slice(op, imm, text, &self.kid_scratch, head) {
            return Some(id);
        }
        if self.nodes.len() >= self.budget {
            return None;
        }
        let kids: SmallVec<[u32; 4]> = SmallVec::from_slice(&self.kid_scratch);
        let id = self.nodes.len() as u32;
        self.nodes.push(PNode {
            op,
            imm,
            text,
            kids,
        });
        self.header_hashes.push(header);
        self.parent.push(Cell::new(id));
        self.chain.push(head);
        self.hash.set_head(slot, h, id + 1);
        Some(id)
    }

    /// Convenience helper to add a constant node.
    #[inline]
    pub(crate) fn add_const(&mut self, v: u64) -> Option<u32> {
        self.add_node(VgOp::Const, v, None, &[])
    }

    /// Adds a node outside the hash-consing table whose operands are patched
    /// once its cycle closes (e.g., `fold_split`, `tau`).
    pub(crate) fn add_cyclic(&mut self, op: VgOp, imm: u64, text: Option<Sym>) -> Option<u32> {
        if self.nodes.len() >= self.budget {
            return None;
        }
        let id = self.nodes.len() as u32;
        let nd = PNode {
            op,
            imm,
            text,
            kids: SmallVec::new(),
        };
        let header = nd.header_hash();
        self.nodes.push(nd);
        self.header_hashes.push(header);
        self.parent.push(Cell::new(id));
        self.chain.push(0);
        Some(id)
    }

    /// Constant value of class `x` in the current round's snapshot.
    #[inline]
    pub(crate) fn const_of(&self, x: u32) -> Option<u64> {
        self.konst.at(self.find(x))
    }

    /// Reports whether class `x` holds the constant `v` in this round's snapshot.
    #[inline]
    pub(crate) fn is_const(&self, x: u32, v: u64) -> bool {
        self.const_of(x) == Some(v)
    }

    /// Finds the lowest member `m` of class `c` (in the round's snapshot)
    /// satisfying `pred(m)` and returns `map(m)`.
    #[inline]
    pub(crate) fn member_with<R>(
        &self,
        c: u32,
        mut pred: impl FnMut(u32) -> bool,
        mut map: impl FnMut(u32) -> R,
    ) -> Option<R> {
        let mut link = self.classes.first(self.find(c));
        while link != 0 {
            let m = link - 1;
            if pred(m) {
                return Some(map(m));
            }
            link = self.classes.next[m as usize];
        }
        None
    }

    /// Finds the lowest member of world class `w` that is `proj 1` of an effect
    /// `e` satisfying `pred(e, &nodes[e])`, and returns `e`.
    #[inline]
    pub(crate) fn effect_before(
        &self,
        w: u32,
        mut pred: impl FnMut(u32, &PNode) -> bool,
    ) -> Option<u32> {
        let mut link = self.classes.first_after(self.find(w));
        while link != 0 {
            let m = link - 1;
            let e = self.nodes[m as usize].kids[0];
            if pred(e, &self.nodes[e as usize]) {
                return Some(e);
            }
            link = self.classes.after_next[m as usize];
        }
        None
    }

    /// One normalization pass over the nodes present at its start.
    /// When `fingerprint` is true, runs only global rules (`fingerprint`,
    /// `bisim_union`, `congruence`).
    fn pass(&mut self, fingerprint: bool) -> bool {
        let mut changed = false;
        let n = self.nodes.len() as u32;
        self.sealed_ok = false;
        self.word_sums_ok = false;
        self.scaled_of.reset(n as usize);
        self.scaled_bases.reset(n as usize);
        self.displaced.reset(n as usize);
        self.konst.reset(n as usize);
        self.classes.reset(n as usize);

        for i in (0..n).rev() {
            let r = self.find(i);
            let iu = i as usize;
            let ru = r as usize;
            self.classes.next[iu] = self.classes.heads[ru];
            self.classes.heads[ru] = i + 1;
            let nd = &self.nodes[iu];
            if nd.op == VgOp::Proj && nd.imm == 1 && nd.kids.len() == 1 {
                self.classes.after_next[iu] = self.classes.after_heads[ru];
                self.classes.after_heads[ru] = i + 1;
            }
            if nd.op == VgOp::Const && !self.konst.has[ru] {
                self.konst.val[ru] = nd.imm;
                self.konst.has[ru] = true;
            }
        }

        if fingerprint {
            changed = self.fingerprint(n);
            changed = self.bisim_union() || changed;
            return self.congruence() || changed;
        }

        let mut variance = Variance::new(
            n as usize,
            std::mem::take(&mut self.var_offsets),
            std::mem::take(&mut self.var_users),
        );

        for i in 0..n {
            let op = self.nodes[i as usize].op;
            let imm = self.nodes[i as usize].imm;
            let text = self.nodes[i as usize].text;
            let arity = self.nodes[i as usize].kids.len();

            if op.is_pure_node(arity) {
                changed = self.same_operands(i) || changed;
                let k0 = self.nodes[i as usize].kids[0];
                if let Some(va) = self.const_of(k0) {
                    let vb_opt = if arity > 1 {
                        self.const_of(self.nodes[i as usize].kids[1])
                    } else {
                        Some(0)
                    };
                    if let Some(vb) = vb_opt
                        && let Some(v) = eval_op(op.as_str(), va, vb)
                        && let Some(c) = self.add_const(v)
                    {
                        changed = self.union(i, c) || changed;
                    }
                }
            } else if op == VgOp::Gamma && arity == 3 {
                let k0 = self.nodes[i as usize].kids[0];
                let k1 = self.nodes[i as usize].kids[1];
                let k2 = self.nodes[i as usize].kids[2];
                if self.find(k1) == self.find(k2) {
                    changed = self.union(i, k1) || changed;
                } else if let Some(v) = self.const_of(k0) {
                    let arm = if v != 0 { k1 } else { k2 };
                    changed = self.union(i, arm) || changed;
                }
            } else if op == VgOp::Mu && arity == 2 {
                let k0 = self.nodes[i as usize].kids[0];
                let k1 = self.nodes[i as usize].kids[1];
                if self.find(k1) == self.find(i) {
                    changed = self.union(i, k0) || changed;
                }
            } else if op == VgOp::Eta && !is_world_text(text) && arity == 2 {
                let k1 = self.nodes[i as usize].kids[1];
                if let Some(m) = self.invariant_member(imm, k1, &mut variance) {
                    changed = self.union(i, m) || changed;
                }
            } else if op == VgOp::Proj && imm == 0 && arity == 1 {
                let e = self.nodes[i as usize].kids[0];
                changed = self.checked_value(i, e) || changed;
            } else if op == VgOp::Proj && imm == 1 && arity == 1 {
                let e = self.nodes[i as usize].kids[0];
                changed = self.untrapped(i, e) || changed;
            } else if op == VgOp::CallR {
                changed = self.forward_read(i, &mut variance) || changed;
            } else if op == VgOp::Load && arity == 3 {
                let fwd = self.forward_load(i)
                    || self.distribute_load(i)
                    || self.load_over_mu(i, &mut variance)
                    || self.load_over_eta(i, &mut variance);
                changed = fwd || changed;
                changed = self.canonical_word(i) || changed;
                changed = self.scaled_word(i) || changed;
                changed = self.indexed_word(i, n) || changed;
            } else if op == VgOp::Store && arity >= 4 {
                changed = self.collapse_store_word(i) || changed;
                changed = self.canonical_word(i) || changed;
                changed = self.scaled_word(i) || changed;
                changed = self.indexed_word(i, n) || changed;
            } else if (op == VgOp::LoadB && arity == 3) || (op == VgOp::StoreB && arity >= 4) {
                changed = self.canonical_byte(i) || changed;
            } else if op == VgOp::SlotLoad && arity == 2 {
                changed = self.forward_slot(i) || changed;
            } else if op == VgOp::SlotStore && arity == 3 {
                changed = self.collapse_store_slot(i) || changed;
            }
        }

        changed = self.loops(n, &mut variance) || changed;
        let (var_offsets, var_users) = variance.into_buffers();
        self.var_offsets = var_offsets;
        self.var_users = var_users;

        changed = self.ring(n) || changed;

        let mut gwork = std::mem::take(&mut self.gamma_work);
        gwork.reset(self.nodes.len());
        changed = self.booleans(n, &mut gwork) || changed;
        changed = self.propositions(n, &mut gwork) || changed;
        let mut rwork = std::mem::take(&mut self.range_work);
        rwork.reset();
        changed = self.ranges(n, &mut gwork, &mut rwork) || changed;
        if !self.gamma_free {
            changed = self.flatten(n, &mut gwork) || changed;
            changed = self.gammas(n, &mut gwork, &mut rwork) || changed;
        }
        self.range_work = rwork;
        self.gamma_work = gwork;

        self.congruence() || changed
    }

    /// Rewrites `load(w, b, i)` over effects before `w`.
    fn forward_load(&mut self, load: u32) -> bool {
        let (l0, l1, l2, imm, text) = {
            let nd = &self.nodes[load as usize];
            if nd.kids.len() < 3 {
                return false;
            }
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.imm, nd.text)
        };
        let reads_before = |this: &mut Self, w0: u32| -> bool {
            let mut kids = this.nodes[load as usize].kids.clone();
            kids[0] = w0;
            this.add_node(VgOp::Load, imm, text, &kids)
                .is_some_and(|earlier| this.union(load, earlier))
        };

        if let Some(e) = self.effect_before(l0, |_, e| is_memory_neutral_node(e)) {
            let w0 = self.nodes[e as usize].kids[0];
            return reads_before(self, w0);
        }

        let la = self.word_address(l1, l2);

        let mut link = self.classes.first_after(self.find(l0));
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.after_next[m as usize];
            let a = self.nodes[m as usize].kids[0];
            let (is_alloc, w0) = {
                let e = &self.nodes[a as usize];
                (
                    e.op == VgOp::Alloc && !e.kids.is_empty(),
                    e.kids.first().copied().unwrap_or(0),
                )
            };
            if is_alloc && self.outside_block(la.base, self.find(a)) {
                return reads_before(self, w0);
            }
            link = next_link;
        }

        let mut link = self.classes.first_after(self.find(l0));
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.after_next[m as usize];
            let e_id = self.nodes[m as usize].kids[0];
            let e_clone = self.nodes[e_id as usize].clone();
            if self.passes_atomic(la, &e_clone) || self.passes_call(la, &e_clone) {
                return reads_before(self, e_clone.kids[0]);
            }
            link = next_link;
        }

        // An effect that is not an access cannot reach a sealed block.
        let mut sealed_state = 0i8; // 1 sealed, -1 not, 0 undecided
        let mut found_sealed_pass: Option<u32> = None;
        let mut link = self.classes.first_after(self.find(l0));
        while link != 0 {
            let m = link - 1;
            let e_id = self.nodes[m as usize].kids[0];
            let e = &self.nodes[e_id as usize];
            let skip = e.kids.is_empty()
                || matches!(
                    e.op,
                    VgOp::Store
                        | VgOp::StoreB
                        | VgOp::Alloc
                        | VgOp::HeapReset
                        | VgOp::RegionExit
                        | VgOp::FreeTop
                );
            if !skip {
                if sealed_state == 0 {
                    sealed_state = if self.sealed_block(la.base) { 1 } else { -1 };
                }
                if sealed_state > 0 && !self.receives_sealed(e_id, la.base) {
                    found_sealed_pass = Some(e_id);
                    break;
                }
            }
            link = self.classes.after_next[m as usize];
        }
        if let Some(e) = found_sealed_pass {
            let w0 = self.nodes[e as usize].kids[0];
            return reads_before(self, w0);
        }

        if let Some(f) = self.effect_before(l0, |_, e| {
            e.op == VgOp::Vector && e.kids.len() >= 5 && {
                let s = resolve_text(e.text);
                !s.starts_with("reduce-") && !s.starts_with("fold-")
            }
        }) {
            return self.forward_vector(load, f, la);
        }

        if let Some(sb) =
            self.effect_before(l0, |_, e| e.op == VgOp::StoreB && e.kids.len() >= 4)
        {
            let s0 = self.nodes[sb as usize].kids[0];
            let s1 = self.nodes[sb as usize].kids[1];
            let s2 = self.nodes[sb as usize].kids[2];
            if let Some(f) = self.byte_block(s1, s2)
                && self.outside_block(la.base, f)
            {
                return reads_before(self, s0);
            }
            return false;
        }

        let Some(st) = self.effect_before(l0, |_, e| e.op == VgOp::Store) else {
            return false;
        };

        let mut link = self.classes.first(self.find(st));
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.next[m as usize];
            if self.nodes[m as usize].op == VgOp::Store && self.nodes[m as usize].kids.len() >= 4 {
                let s0 = self.nodes[m as usize].kids[0];
                let s1 = self.nodes[m as usize].kids[1];
                let s2 = self.nodes[m as usize].kids[2];
                let s3 = self.nodes[m as usize].kids[3];
                let sa = self.word_address(s1, s2);
                match self.same_word(la, sa) {
                    WordCmp::Equal => return self.union(load, s3),
                    WordCmp::Distinct => return reads_before(self, s0),
                    WordCmp::Unknown => {}
                }
                if self.distinct_blocks(la.base, sa.base) {
                    return reads_before(self, s0);
                }
            }
            link = next_link;
        }
        false
    }

    fn byte_block(&mut self, base: u32, index: u32) -> Option<u32> {
        let mut block = 0u32;
        let mut found = false;
        let mut ok = true;
        fn walk(
            p: &mut Prover,
            x: u32,
            depth: usize,
            block: &mut u32,
            found: &mut bool,
            ok: &mut bool,
        ) {
            if !*ok {
                return;
            }
            if p.const_of(x).is_some() {
                return;
            }
            let base_root = p.word_address(x, x).base;
            if let Some(f) = p.fresh_block(base_root) {
                if *found {
                    *ok = false;
                }
                *block = f;
                *found = true;
                return;
            }
            if p.nodes[x as usize].op == VgOp::Add
                && p.nodes[x as usize].kids.len() == 2
                && depth < 16
            {
                let k0 = p.nodes[x as usize].kids[0];
                let k1 = p.nodes[x as usize].kids[1];
                walk(p, k0, depth + 1, block, found, ok);
                walk(p, k1, depth + 1, block, found, ok);
            }
        }
        walk(self, base, 0, &mut block, &mut found, &mut ok);
        walk(self, index, 0, &mut block, &mut found, &mut ok);
        if ok && found { Some(block) } else { None }
    }

    fn passes_atomic(&mut self, la: WordAddr, e: &PNode) -> bool {
        if e.op != VgOp::Atomic || e.imm != 0 || e.kids.len() < 7 {
            return false;
        }
        if self
            .member_with(la.base, |m| self.nodes[m as usize].op == VgOp::DataAddr, |m| m)
            .is_some()
        {
            return false;
        }
        if e.text == Some(*SYM_GET) {
            return true;
        }
        let k5 = e.kids[5];
        let k6 = e.kids[6];
        let aa = self.word_address(k5, k6);
        self.same_word(la, aa) == WordCmp::Distinct || self.distinct_blocks(la.base, aa.base)
    }

    fn forward_vector(&mut self, load: u32, f: u32, la: WordAddr) -> bool {
        let (k0, k1, k2, k3, k4, klen, ftext) = {
            let nd = &self.nodes[f as usize];
            (
                nd.kids[0],
                nd.kids[1],
                nd.kids[2],
                nd.kids[3],
                nd.kids[4],
                nd.kids.len(),
                nd.text,
            )
        };
        let end = self.word_address(k1, k4);
        let reads_before = |this: &mut Self, w0: u32| -> bool {
            let (imm, text) = (this.nodes[load as usize].imm, this.nodes[load as usize].text);
            let mut kids = this.nodes[load as usize].kids.clone();
            kids[0] = w0;
            this.add_node(VgOp::Load, imm, text, &kids)
                .is_some_and(|earlier| this.union(load, earlier))
        };
        if self.distinct_blocks(la.base, end.base) {
            return reads_before(self, k0);
        }
        let Some(n) = self.const_of(k4) else {
            return false;
        };
        if n >= (1u64 << 60) || la.base != end.base || la.index.is_some() || end.index.is_some() {
            return false;
        }
        let w = la.off.wrapping_sub(end.off.wrapping_sub(n)) as i64;
        if w < 0 || w >= n as i64 {
            return reads_before(self, k0);
        }
        if ftext == Some(*SYM_FILL) && klen == 5 {
            return self.union(load, k3);
        }
        if ftext == Some(*SYM_COPY) && klen == 5 {
            let src_base = self.word_address(k2, k4).base;
            if self.distinct_blocks(src_base, end.base) {
                let Some(idx) = self.add_const(w as u64) else {
                    return false;
                };
                let (imm, text) = (self.nodes[load as usize].imm, self.nodes[load as usize].text);
                return self
                    .add_node(VgOp::Load, imm, text, &[k0, k2, idx])
                    .is_some_and(|src| self.union(load, src));
            }
        }
        false
    }

    pub(crate) fn fresh_block(&self, c: u32) -> Option<u32> {
        let mut e = 0u32;
        let mut found = false;
        let mut link = self.classes.first(self.find(c));
        while link != 0 {
            let m = link - 1;
            let nd = &self.nodes[m as usize];
            if nd.op == VgOp::Proj
                && nd.imm == 0
                && nd.kids.len() == 1
                && self.nodes[nd.kids[0] as usize].op == VgOp::Alloc
            {
                let k = self.find(nd.kids[0]);
                if found && k != e {
                    return None;
                }
                e = k;
                found = true;
            }
            link = self.classes.next[m as usize];
        }
        if found { Some(e) } else { None }
    }

    pub(crate) fn is_param(&self, c: u32) -> bool {
        self.member_with(c, |m| self.nodes[m as usize].op == VgOp::Param, |m| m)
            .is_some()
    }

    pub(crate) fn outside_block(&mut self, b: u32, e: u32) -> bool {
        if let Some(f) = self.fresh_block(b) {
            return f != e;
        }
        self.is_param(b) || !self.derived_from(b, e)
    }

    pub(crate) fn derived_from(&mut self, b: u32, e: u32) -> bool {
        let epoch = self.unions.wrapping_add(1);
        if self.derived_at != epoch {
            self.derived.clear();
            self.derived_at = epoch;
        }
        let key = (self.find(b), self.find(e));
        if let Some(&d) = self.derived.get(&key) {
            return d;
        }
        let d = self.reaches(key.0, key.1);
        self.derived.insert(key, d);
        d
    }

    pub(crate) fn sealed_block(&mut self, b: u32) -> bool {
        if !self.sealed_ok {
            let n = self.classes.heads.len() as u32;
            self.seal_once(n);
        }
        let r = self.find(b) as usize;
        r < self.sealed.len() && self.sealed[r] >= 0
    }

    fn receives_sealed(&self, e_id: u32, b: u32) -> bool {
        let r = self.sealed[self.find(b) as usize];
        for &k in &self.nodes[e_id as usize].kids {
            let c = self.find(k) as usize;
            if c < self.sealed.len() && self.sealed[c] == r {
                return true;
            }
        }
        false
    }

    fn retained(&self, nd: &PNode, j: usize) -> bool {
        if !crate::calls::summarized(nd) || j < 5 || j - 5 >= 62 {
            return true;
        }
        let Some(keeps) = self.const_of(nd.kids[1]) else {
            return true;
        };
        (keeps & (1u64 << (j - 5))) != 0
    }

    fn carries(&self, nd: &PNode, j: usize) -> bool {
        if nd.text.is_some() {
            return false;
        }
        match nd.op {
            VgOp::Gamma if nd.kids.len() == 3 => j > 0,
            VgOp::Mu if nd.kids.len() == 2 => true,
            VgOp::Eta if nd.kids.len() == 2 => j == 1,
            VgOp::Add if nd.kids.len() == 2 && j < 2 => {
                self.konst.at(self.find(nd.kids[1 - j])).is_some()
            }
            _ => false,
        }
    }

    fn seal_once(&mut self, n: u32) {
        self.sealed_ok = true;
        let nu = n as usize;
        self.sealed.clear();
        self.sealed.resize(nu, -1);

        let mut web = vec![-1i32; nu];
        fn wroot(web: &mut [i32], mut c: u32) -> u32 {
            while web[c as usize] as u32 != c {
                let p = web[c as usize] as u32;
                let gp = web[p as usize];
                web[c as usize] = gp;
                c = gp as u32;
            }
            c
        }

        for i in 0..nu {
            let nd = &self.nodes[i];
            if nd.op == VgOp::Proj
                && nd.imm == 0
                && nd.kids.len() == 1
                && self.nodes[nd.kids[0] as usize].op == VgOp::Alloc
            {
                let c = self.find(i as u32);
                if c < n {
                    web[c as usize] = c as i32;
                }
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..nu {
                let c = self.find(i as u32);
                if c >= n {
                    continue;
                }
                let nd = &self.nodes[i];
                for (j, &k) in nd.kids.iter().enumerate() {
                    let kc = self.find(k);
                    if kc >= n || web[kc as usize] < 0 || !self.carries(nd, j) {
                        continue;
                    }
                    if web[c as usize] < 0 {
                        web[c as usize] = c as i32;
                        changed = true;
                    }
                    let x = wroot(&mut web, c);
                    let y = wroot(&mut web, kc);
                    if x != y {
                        web[x.max(y) as usize] = x.min(y) as i32;
                        changed = true;
                    }
                }
            }
        }

        let mut escaped = vec![false; nu];
        for i in 0..nu {
            let nd = &self.nodes[i];
            for (j, &k) in nd.kids.iter().enumerate() {
                let kc = self.find(k);
                if kc >= n
                    || web[kc as usize] < 0
                    || self.carries(nd, j)
                    || accesses(nd, j)
                    || (nd.op == VgOp::Call && !self.retained(nd, j))
                {
                    continue;
                }
                let r = wroot(&mut web, kc);
                escaped[r as usize] = true;
            }
        }

        let closed = self.closed_addresses(n, &web);
        for c in 0..n {
            if web[c as usize] >= 0 && closed[c as usize] {
                let r = wroot(&mut web, c);
                if !escaped[r as usize] {
                    self.sealed[c as usize] = r as i32;
                }
            }
        }
    }

    fn closed_addresses(&self, n: u32, web: &[i32]) -> Vec<bool> {
        let nu = n as usize;
        let mut closed = vec![false; nu];
        let mut assumed = vec![false; nu];
        let is_val = |nd: &PNode, op: VgOp, kids: usize| {
            nd.text.is_none() && nd.op == op && nd.kids.len() == kids
        };
        for i in 0..nu {
            if is_val(&self.nodes[i], VgOp::Mu, 2) {
                let c = self.find(i as u32);
                if c < n && web[c as usize] >= 0 {
                    assumed[c as usize] = true;
                }
            }
        }
        loop {
            closed.fill(false);
            let mut changed = true;
            while changed {
                changed = false;
                for i in 0..nu {
                    let c = self.find(i as u32);
                    if c >= n || web[c as usize] < 0 || closed[c as usize] {
                        continue;
                    }
                    let nd = &self.nodes[i];
                    let is_closed = |k: u32| {
                        let kc = self.find(k);
                        kc < n && closed[kc as usize]
                    };
                    let ok = if nd.op == VgOp::Proj
                        && nd.imm == 0
                        && nd.kids.len() == 1
                        && self.nodes[nd.kids[0] as usize].op == VgOp::Alloc
                    {
                        true
                    } else if is_val(nd, VgOp::Gamma, 3) {
                        is_closed(nd.kids[1]) && is_closed(nd.kids[2])
                    } else if is_val(nd, VgOp::Eta, 2) {
                        is_closed(nd.kids[1])
                    } else if is_val(nd, VgOp::Add, 2) {
                        (self.carries(nd, 0) && is_closed(nd.kids[0]))
                            || (self.carries(nd, 1) && is_closed(nd.kids[1]))
                    } else if is_val(nd, VgOp::Mu, 2) {
                        assumed[c as usize] && is_closed(nd.kids[0])
                    } else {
                        false
                    };
                    if ok {
                        closed[c as usize] = true;
                        changed = true;
                    }
                }
            }

            let mut held = vec![false; nu];
            for i in 0..nu {
                let nd = &self.nodes[i];
                if is_val(nd, VgOp::Mu, 2) {
                    let k0 = self.find(nd.kids[0]);
                    let k1 = self.find(nd.kids[1]);
                    if k0 < n && closed[k0 as usize] && k1 < n && closed[k1 as usize] {
                        let c = self.find(i as u32);
                        if c < n {
                            held[c as usize] = true;
                        }
                    }
                }
            }
            let mut dropped = false;
            for c in 0..nu {
                if assumed[c] && !held[c] {
                    assumed[c] = false;
                    dropped = true;
                }
            }
            if !dropped {
                return closed;
            }
        }
    }

    pub(crate) fn distinct_blocks(&mut self, x: u32, y: u32) -> bool {
        if let Some(e) = self.fresh_block(y) {
            return self.outside_block(x, e);
        }
        if self.fresh_block(x).is_some() {
            return self.is_param(y);
        }
        false
    }

    fn distribute_load(&mut self, load: u32) -> bool {
        let (l0, l1, l2, imm, text) = {
            let nd = &self.nodes[load as usize];
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.imm, nd.text)
        };
        let world_gamma = |cond: Option<u32>| -> Option<u32> {
            self.member_with(
                l0,
                |m| {
                    let nd = &self.nodes[m as usize];
                    nd.op == VgOp::Gamma
                        && nd.is_world()
                        && nd.kids.len() == 3
                        && cond.is_none_or(|c| self.find(nd.kids[0]) == c)
                },
                |m| m,
            )
        };

        let (c, w1, w2, b1, b2) = if let Some(g) = self.member_with(
            l1,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Gamma && nd.text.is_none() && nd.kids.len() == 3
            },
            |m| m,
        ) {
            let gk0 = self.nodes[g as usize].kids[0];
            let gk1 = self.nodes[g as usize].kids[1];
            let gk2 = self.nodes[g as usize].kids[2];
            let (mut w1, mut w2) = (l0, l0);
            if let Some(wg) = world_gamma(Some(self.find(gk0))) {
                w1 = self.nodes[wg as usize].kids[1];
                w2 = self.nodes[wg as usize].kids[2];
            }
            (gk0, w1, w2, gk1, gk2)
        } else if let Some(wg) = world_gamma(None) {
            let wk0 = self.nodes[wg as usize].kids[0];
            let wk1 = self.nodes[wg as usize].kids[1];
            let wk2 = self.nodes[wg as usize].kids[2];
            (wk0, wk1, wk2, l1, l1)
        } else {
            return false;
        };

        let Some(x) = self.add_node(VgOp::Load, imm, text, &[w1, b1, l2]) else {
            return false;
        };
        let Some(y) = self.add_node(VgOp::Load, imm, text, &[w2, b2, l2]) else {
            return false;
        };
        self.add_node(VgOp::Gamma, 0, None, &[c, x, y])
            .is_some_and(|d| self.union(load, d))
    }

    fn load_over_mu(&mut self, load: u32, variance: &mut Variance) -> bool {
        let (l0, l1, l2, imm, text) = {
            let nd = &self.nodes[load as usize];
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.imm, nd.text)
        };
        let Some(w) = self.member_with(
            l0,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Mu && nd.is_world() && nd.kids.len() == 2
            },
            |m| m,
        ) else {
            return false;
        };
        let depth = self.nodes[w as usize].imm;
        if variance.is_variant(&self.nodes, depth, l2) {
            return false;
        }
        let wk0 = self.nodes[w as usize].kids[0];
        let wk1 = self.nodes[w as usize].kids[1];
        let (b0, b1) = if variance.is_variant(&self.nodes, depth, l1) {
            let Some(b) = self.member_with(
                l1,
                |m| {
                    let nd = &self.nodes[m as usize];
                    nd.op == VgOp::Mu && nd.text.is_none() && nd.imm == depth && nd.kids.len() == 2
                },
                |m| m,
            ) else {
                return false;
            };
            (self.nodes[b as usize].kids[0], self.nodes[b as usize].kids[1])
        } else {
            (l1, l1)
        };
        let Some(first) = self.add_node(VgOp::Load, imm, text, &[wk0, b0, l2]) else {
            return false;
        };
        let Some(next) = self.add_node(VgOp::Load, imm, text, &[wk1, b1, l2]) else {
            return false;
        };
        self.add_node(VgOp::Mu, depth, None, &[first, next])
            .is_some_and(|m| self.union(load, m))
    }

    fn untrapped(&mut self, proj: u32, e_id: u32) -> bool {
        let (op, k0, k1, k2) = {
            let e = &self.nodes[e_id as usize];
            if !matches!(
                e.op,
                VgOp::AddCk | VgOp::SubCk | VgOp::MulCk | VgOp::Div | VgOp::Mod
            ) || e.kids.len() != 5
            {
                return false;
            }
            (e.op, e.kids[0], e.kids[1], e.kids[2])
        };
        let (Some(x), Some(y)) = (self.const_of(k1), self.const_of(k2)) else {
            return false;
        };
        if eval_op(op.as_str(), x, y).is_none() {
            return false;
        }
        self.union(proj, k0)
    }

    fn checked_value(&mut self, proj: u32, e_id: u32) -> bool {
        let (op, k1, k2) = {
            let e = &self.nodes[e_id as usize];
            if e.kids.len() != 5 {
                return false;
            }
            let pure = match e.op {
                VgOp::AddCk => VgOp::Add,
                VgOp::SubCk => VgOp::Sub,
                VgOp::MulCk => VgOp::Mul,
                VgOp::Div => VgOp::Div,
                VgOp::Mod => VgOp::Mod,
                _ => return false,
            };
            (pure, e.kids[1], e.kids[2])
        };
        self.add_node(op, 0, None, &[k1, k2])
            .is_some_and(|v| self.union(proj, v))
    }

    fn forward_slot(&mut self, load: u32) -> bool {
        let (l0, l1) = {
            let nd = &self.nodes[load as usize];
            (nd.kids[0], nd.kids[1])
        };
        let Some(st) =
            self.member_with(l0, |m| self.nodes[m as usize].op == VgOp::SlotStore, |m| m)
        else {
            return false;
        };
        let (s0, s1, s2) = {
            let nd = &self.nodes[st as usize];
            if nd.kids.len() < 3 {
                return false;
            }
            (nd.kids[0], nd.kids[1], nd.kids[2])
        };
        if self.find(s1) == self.find(l1) {
            return self.union(load, s2);
        }
        let (Some(vi), Some(vs)) = (self.const_of(l1), self.const_of(s1)) else {
            return false;
        };
        if vi == vs {
            return false;
        }
        self.add_node(VgOp::SlotLoad, 0, None, &[s0, l1])
            .is_some_and(|earlier| self.union(load, earlier))
    }

    fn collapse_store_word(&mut self, id: u32) -> bool {
        let k0 = self.nodes[id as usize].kids[0];
        let Some(st) = self.member_with(
            k0,
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Proj
                    && nd.imm == 1
                    && nd.kids.len() == 1
                    && self.nodes[nd.kids[0] as usize].op == VgOp::Store
            },
            |m| self.nodes[m as usize].kids[0],
        ) else {
            return false;
        };
        self.collapse_store_common(id, st, 3)
    }

    fn collapse_store_slot(&mut self, id: u32) -> bool {
        let k0 = self.nodes[id as usize].kids[0];
        let Some(st) =
            self.member_with(k0, |m| self.nodes[m as usize].op == VgOp::SlotStore, |m| m)
        else {
            return false;
        };
        let last = self.nodes[id as usize].kids.len() - 1;
        self.collapse_store_common(id, st, last)
    }

    fn collapse_store_common(&mut self, id: u32, st: u32, last: usize) -> bool {
        let nd_k = self.nodes[id as usize].kids.clone();
        let s_k = &self.nodes[st as usize].kids;
        if s_k.len() < last || nd_k.len() < last {
            return false;
        }
        for j in 1..last {
            if self.find(s_k[j]) != self.find(nd_k[j]) {
                return false;
            }
        }
        let s0 = s_k[0];
        let (op, imm, text) = (
            self.nodes[id as usize].op,
            self.nodes[id as usize].imm,
            self.nodes[id as usize].text,
        );
        let mut kids = nd_k;
        kids[0] = s0;
        self.add_node(op, imm, text, &kids)
            .is_some_and(|merged| self.union(id, merged))
    }

    /// Ring normalization over Z/2^64 (`add`, `sub`, `mul`, `shl` by constant)
    /// using `hi_bv::ring_key_in_arena`.
    fn ring(&mut self, n: u32) -> bool {
        let is_ring = |p: &Prover, m: u32| -> bool {
            let nd = &p.nodes[m as usize];
            match nd.op {
                VgOp::Add | VgOp::Sub | VgOp::Mul => nd.kids.len() == 2,
                VgOp::Shl => nd.kids.len() == 2 && p.const_of(nd.kids[1]).is_some(),
                _ => false,
            }
        };

        let mut by_key: DetHashMap<String, u32> = det_map();
        let mut changed = false;

        for i in 0..n {
            if !is_ring(self, i) {
                continue;
            }
            let mut arena = ExprArena::with_capacity(16);
            let mut memo: DetHashMap<u32, BvExprId> = det_map();
            let mut on_stack: DetHashMap<u32, bool> = det_map();

            fn build_node(
                p: &Prover,
                m: u32,
                arena: &mut ExprArena,
                memo: &mut DetHashMap<u32, BvExprId>,
                on_stack: &mut DetHashMap<u32, bool>,
                is_ring: &impl Fn(&Prover, u32) -> bool,
            ) -> BvExprId {
                let nd = &p.nodes[m as usize];
                let a = build_class(p, nd.kids[0], arena, memo, on_stack, is_ring);
                match nd.op {
                    VgOp::Shl => {
                        let v = p.const_of(nd.kids[1]).unwrap_or(0);
                        arena.shl(a, v & 63)
                    }
                    VgOp::Add => {
                        let b = build_class(p, nd.kids[1], arena, memo, on_stack, is_ring);
                        arena.add(a, b)
                    }
                    VgOp::Sub => {
                        let b = build_class(p, nd.kids[1], arena, memo, on_stack, is_ring);
                        arena.sub(a, b)
                    }
                    VgOp::Mul => {
                        let b = build_class(p, nd.kids[1], arena, memo, on_stack, is_ring);
                        arena.mul(a, b)
                    }
                    _ => unreachable!(),
                }
            }

            fn build_class(
                p: &Prover,
                c: u32,
                arena: &mut ExprArena,
                memo: &mut DetHashMap<u32, BvExprId>,
                on_stack: &mut DetHashMap<u32, bool>,
                is_ring: &impl Fn(&Prover, u32) -> bool,
            ) -> BvExprId {
                let c = p.find(c);
                if let Some(v) = p.konst.at(c) {
                    return arena.const_val(v);
                }
                if let Some(&e) = memo.get(&c) {
                    return e;
                }
                if on_stack.get(&c).copied().unwrap_or(false) {
                    return arena.var(c);
                }
                let mut e = None;
                let mut link = p.classes.first(c);
                while link != 0 {
                    let m = link - 1;
                    if is_ring(p, m) {
                        on_stack.insert(c, true);
                        e = Some(build_node(p, m, arena, memo, on_stack, is_ring));
                        on_stack.insert(c, false);
                        break;
                    }
                    link = p.classes.next[m as usize];
                }
                let res = e.unwrap_or_else(|| arena.var(c));
                memo.insert(c, res);
                res
            }

            let root = build_node(self, i, &mut arena, &mut memo, &mut on_stack, &is_ring);
            let Some(k) = ring_key_in_arena(&arena, root, |id| {
                let vid = arena.node(id).var_id().expect("ring atom must be var");
                format!("c{vid}")
            }) else {
                continue;
            };

            if let Some(&j) = by_key.get(&k) {
                changed = self.union(i, j) || changed;
            } else {
                by_key.insert(k.clone(), i);
            }
            if let Some(v) = ring_const(&k)
                && let Some(c) = self.add_const(v)
            {
                changed = self.union(i, c) || changed;
            }
            if let Some(c) = ring_atom(&k) {
                changed = self.union(i, c) || changed;
            }
        }
        changed
    }

    /// Rehashes every node over its canonical operand classes and unions collisions.
    pub(crate) fn congruence(&mut self) -> bool {
        let mut w = std::mem::take(&mut self.congruence_work);
        let n = self.nodes.len();
        w.seen.reset(n);
        w.next.resize(n, 0);
        w.offsets.clear();
        w.offsets.reserve(n + 1);
        w.offsets.push(0);
        w.kids.clear();

        let mut changed = false;
        for i in 0..n {
            let start = w.kids.len();
            for &k in &self.nodes[i].kids {
                w.kids.push(self.find(k));
            }
            w.offsets.push(w.kids.len());
            let kids = &mut w.kids[start..];
            let op = self.nodes[i].op;
            if let Some(c) = commuted_pair(op, kids.len())
                && kids[c + 1] < kids[c]
            {
                kids.swap(c, c + 1);
            }
            if op == VgOp::Choice {
                crate::choice::sort_choice_pairs(kids);
            }
            let h = hash_pnode_kids(self.header_hashes[i], &w.kids[start..]);
            let slot = w.seen.slot(h);
            let head = w.seen.head_at(slot);
            let mut found = false;
            let mut link = head;
            while link != 0 {
                let j = (link - 1) as usize;
                let j_kids = &w.kids[w.offsets[j]..w.offsets[j + 1]];
                if same_pnode(&self.nodes[j], j_kids, &self.nodes[i], &w.kids[start..]) {
                    changed = self.union(i as u32, j as u32) || changed;
                    found = true;
                    break;
                }
                link = w.next[j];
            }
            if !found {
                w.next[i] = head;
                w.seen.set_head(slot, h, (i as u32) + 1);
            }
        }

        self.congruence_work = w;
        changed
    }
}

fn is_memory_neutral_node(e: &PNode) -> bool {
    let arity = if e.op == VgOp::Vector { 5 } else { 3 };
    memory_neutral(e.op, e.imm, e.text) && e.kids.len() >= arity
}

fn accesses(nd: &PNode, j: usize) -> bool {
    match nd.op {
        VgOp::Load | VgOp::Store | VgOp::LoadB | VgOp::StoreB => j == 1,
        VgOp::Vector => {
            if nd.kids.len() < 5 {
                return false;
            }
            let s = resolve_text(nd.text);
            let (kind, prog) = s.split_once(':').unwrap_or((s, ""));
            match j {
                1 => !kind.starts_with("fold-"),
                2 => true,
                3 if kind != "fill" => {
                    let mut y = false;
                    for f in prog.split([';', ' ']).filter(|t| !t.is_empty()) {
                        match f {
                            "c" => return false,
                            "y" => y = true,
                            _ => {}
                        }
                    }
                    y
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn ring_atom(k: &str) -> Option<u32> {
    let rest = k.strip_prefix('c')?;
    let digits = rest.strip_suffix(":1;")?;
    digits.parse::<u32>().ok()
}

fn ring_const(k: &str) -> Option<u64> {
    if k.is_empty() {
        return Some(0);
    }
    let mid = k.strip_prefix(':')?.strip_suffix(';')?;
    if mid.is_empty() || mid.contains(';') || mid.contains(':') {
        return None;
    }
    u64::from_str_radix(mid, 16).ok()
}
