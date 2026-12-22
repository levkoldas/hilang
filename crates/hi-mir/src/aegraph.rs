//! Proof-gated Acyclic E-Graph (ægraph) optimizer with:
//! - Flatt et al. FMCAD'22 proof forest (`reroot`, LCA, congruence/fold explanation)
//! - Explicit budget-checked node allocation (`Option<i32>`, never silently returning node `0`)
//! - Knuth-Dijkstra min-cost extraction with dominance-aware Click GCM placement
//!   (hoisting loop-invariant pure expressions & speculating pure ops safely)
//! - Process-local `DashMap` proof cache for `hi_bv::equivalent`
//! - User-defined kernel-proved laws (`m.laws` / `law-egraph`), expanded algebraic,
//!   reassociation, cancellation, distributivity, De Morgan, strength-reduction,
//!   cmp/branch/select fusion, pure-call CSE, and Granlund-Montgomery magic-division rewrites.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::LazyLock;

use dashmap::DashMap;
use foldhash::fast::RandomState;
use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use smallvec::SmallVec;

use crate::cfg::{CfgInfo, apply_vreg_subst};
use crate::effects::removable_calls;
use crate::ops::{
    eval_op, for_each_term_use, for_each_use, is_commutative, is_pure_op, is_set_op, max_vreg,
    op_cost, signed_magic, target_has_mul_hi,
};
use crate::types::{
    Cond, EgLaw, Function, Inst, Module, Opcode, REL_FOLD, REL_MAGIC_DIVISION, Report, RuleClaim,
    TermKind, Value,
};

const WHY_CONGRUENCE: i32 = -1;
const WHY_FOLD: i32 = -2;
const EG_MAX_ITERS: usize = 8;

/// Process-local proof cache for algebraic rewrite verification (`hi_bv::equivalent`).
static RULE_PROOF_CACHE: LazyLock<DashMap<(Hash, Hash), Option<RuleClaim>, RandomState>> =
    LazyLock::new(|| DashMap::with_hasher(RandomState::default()));

/// Clears the process-local e-graph rule proof cache.
pub fn clear_egraph_proof_cache() {
    RULE_PROOF_CACHE.clear();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EgNodeKind {
    Const(u64),
    Var(u32),
    Op {
        op: Opcode,
        kids: [i32; 2],
        arity: u8,
    },
}

#[derive(Debug, Clone)]
struct EgNode {
    kind: EgNodeKind,
    orig_kids: [i32; 2],
}

/// Proof-carrying acyclic e-graph.
pub struct EGraph {
    nodes: Vec<EgNode>,
    parent: Vec<i32>,
    /// Proof forest parent pointer (`-1` for tree root).
    proof_next: Vec<i32>,
    /// Proof edge justification: `>= 0` index into `justs`, `WHY_CONGRUENCE`, or `WHY_FOLD`.
    proof_why: Vec<i32>,
    justs: Vec<Vec<i32>>,
    claims: Vec<RuleClaim>,
    fold_claims: DetHashMap<i32, i32>,
    hashcons: DetHashMap<EgNodeKind, i32>,
    class_const: DetHashMap<i32, u64>,
    node_budget: usize,
    budget_hit: bool,
}

impl EGraph {
    pub fn new(node_budget: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(256.min(node_budget.max(1))),
            parent: Vec::with_capacity(256.min(node_budget.max(1))),
            proof_next: Vec::with_capacity(256.min(node_budget.max(1))),
            proof_why: Vec::with_capacity(256.min(node_budget.max(1))),
            justs: Vec::new(),
            claims: Vec::new(),
            fold_claims: det_map(),
            hashcons: det_map(),
            class_const: det_map(),
            node_budget,
            budget_hit: false,
        }
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn budget_hit(&self) -> bool {
        self.budget_hit
    }

    pub fn find(&mut self, mut x: i32) -> i32 {
        while self.parent[x as usize] != x {
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    pub fn find_const(&self, mut x: i32) -> i32 {
        while self.parent[x as usize] != x {
            x = self.parent[x as usize];
        }
        x
    }

    fn canonicalize_kind(&mut self, kind: EgNodeKind) -> EgNodeKind {
        match kind {
            EgNodeKind::Op {
                op,
                mut kids,
                arity,
            } => {
                for k in kids.iter_mut().take(arity as usize) {
                    *k = self.find(*k);
                }
                if arity == 2 && is_commutative(op) && kids[0] > kids[1] {
                    kids.swap(0, 1);
                }
                EgNodeKind::Op { op, kids, arity }
            }
            other => other,
        }
    }

    /// Interns a constant node, returning `None` if the node budget is exhausted.
    pub fn add_const(&mut self, imm: u64) -> Option<i32> {
        self.add_node(EgNodeKind::Const(imm), [-1, -1])
    }

    /// Interns a variable leaf node, returning `None` if the node budget is exhausted.
    pub fn add_var(&mut self, id: u32) -> Option<i32> {
        self.add_node(EgNodeKind::Var(id), [-1, -1])
    }

    /// Interns an operator node, returning `None` if the node budget is exhausted.
    pub fn add_op(&mut self, op: Opcode, a: i32, b: i32, arity: u8) -> Option<i32> {
        self.add_node(
            EgNodeKind::Op {
                op,
                kids: [a, b],
                arity,
            },
            [a, b],
        )
    }

    fn add_node(&mut self, raw_kind: EgNodeKind, orig_kids: [i32; 2]) -> Option<i32> {
        let canon = self.canonicalize_kind(raw_kind);
        if let Some(&existing) = self.hashcons.get(&canon) {
            return Some(existing);
        }
        if self.nodes.len() >= self.node_budget {
            self.budget_hit = true;
            return None;
        }
        let id = self.nodes.len() as i32;
        self.nodes.push(EgNode {
            kind: canon,
            orig_kids,
        });
        self.parent.push(id);
        self.proof_next.push(-1);
        self.proof_why.push(0);
        self.hashcons.insert(canon, id);
        if let EgNodeKind::Const(v) = canon {
            self.class_const.insert(id, v);
        }
        // Immediate constant folding with proof edge!
        if let EgNodeKind::Op { op, kids, arity } = canon {
            let ca = self.const_of(kids[0]);
            let cb = if arity == 2 {
                self.const_of(kids[1])
            } else {
                Some(0)
            };
            if let (Some(va), Some(vb)) = (ca, cb)
                && let Some(res) = eval_op(op, va, vb)
                && let Some(cid) = self.add_const(res)
            {
                self.union_raw(id, cid, WHY_FOLD);
            }
        }
        Some(id)
    }

    pub fn const_of(&mut self, id: i32) -> Option<u64> {
        let r = self.find(id);
        self.class_const.get(&r).copied()
    }

    fn record_just(&mut self, claims: Vec<i32>) -> i32 {
        let idx = self.justs.len() as i32;
        self.justs.push(claims);
        idx
    }

    pub fn add_claim(&mut self, claim: RuleClaim) -> i32 {
        let idx = self.claims.len() as i32;
        self.claims.push(claim);
        idx
    }

    /// Unions `a` and `b` in the union-find and inserts a proof-forest edge justified by `why`.
    fn union_raw(&mut self, a: i32, b: i32, why: i32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        // Reroot `a` in the proof forest and attach `a -> b`.
        self.reroot(a);
        self.proof_next[a as usize] = b;
        self.proof_why[a as usize] = why;

        // Union-find: keep smaller root for determinism.
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop as usize] = keep;
        if let Some(v) = self.class_const.get(&drop).copied() {
            self.class_const.entry(keep).or_insert(v);
        }
        true
    }

    pub fn union_with_claim(&mut self, a: i32, b: i32, claim: RuleClaim) -> bool {
        if self.find(a) == self.find(b) {
            return false;
        }
        let cid = self.add_claim(claim);
        let j = self.record_just(vec![cid]);
        self.union_raw(a, b, j)
    }

    pub fn union_proved(&mut self, a: i32, b: i32, claim_ids: Vec<i32>) -> bool {
        if self.find(a) == self.find(b) {
            return false;
        }
        let j = self.record_just(claim_ids);
        self.union_raw(a, b, j)
    }

    /// Reverses edges on the path from `a` to its proof tree root (FMCAD'22).
    fn reroot(&mut self, a: i32) {
        let mut prev = -1i32;
        let mut prev_why = 0i32;
        let mut x = a;
        while x >= 0 {
            let next = self.proof_next[x as usize];
            let why = self.proof_why[x as usize];
            self.proof_next[x as usize] = prev;
            self.proof_why[x as usize] = prev_why;
            prev = x;
            prev_why = why;
            x = next;
        }
    }

    /// Finds the lowest common ancestor of `a` and `b` in the proof forest.
    fn common_proof_ancestor(&self, a: i32, b: i32) -> i32 {
        let mut x = a;
        let mut y = b;
        while x >= 0 && y >= 0 {
            if x == y || x == b {
                return x;
            }
            if y == a {
                return y;
            }
            x = self.proof_next[x as usize];
            y = self.proof_next[y as usize];
        }
        while x != y {
            x = if x < 0 {
                b
            } else {
                self.proof_next[x as usize]
            };
            y = if y < 0 {
                a
            } else {
                self.proof_next[y as usize]
            };
        }
        x
    }

    /// Extracts the minimal sorted list of claim indices proving `a ≡ b`.
    pub fn explain(
        &mut self,
        a: i32,
        b: i32,
        memo: &mut DetHashMap<(i32, i32), Vec<i32>>,
    ) -> Vec<i32> {
        if a == b {
            return Vec::new();
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(cached) = memo.get(&key) {
            return cached.clone();
        }
        memo.insert(key, Vec::new());
        let lca = self.common_proof_ancestor(a, b);
        if lca < 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for start in [a, b] {
            let mut x = start;
            while x != lca && x >= 0 {
                let y = self.proof_next[x as usize];
                let why = self.proof_why[x as usize];
                out.extend(self.edge_claims(x, y, why, memo));
                x = y;
            }
        }
        out.sort_unstable();
        out.dedup();
        memo.insert(key, out.clone());
        out
    }

    fn edge_claims(
        &mut self,
        x: i32,
        y: i32,
        why: i32,
        memo: &mut DetHashMap<(i32, i32), Vec<i32>>,
    ) -> Vec<i32> {
        if why >= 0 {
            return self.justs[why as usize].clone();
        }
        if why == WHY_CONGRUENCE {
            let nx = self.nodes[x as usize].clone();
            let ny = self.nodes[y as usize].clone();
            if let EgNodeKind::Op { op, arity, .. } = nx.kind {
                let ox = nx.orig_kids;
                let mut oy = ny.orig_kids;
                if arity == 2 && is_commutative(op) && self.find(ox[0]) != self.find(oy[0]) {
                    oy.swap(0, 1);
                }
                let mut out = Vec::new();
                for k in 0..(arity as usize) {
                    out.extend(self.explain(ox[k], oy[k], memo));
                }
                return out;
            }
            return Vec::new();
        }
        // WHY_FOLD
        let op_node = if matches!(self.nodes[x as usize].kind, EgNodeKind::Op { .. }) {
            x
        } else {
            y
        };
        let mut out = Vec::new();
        if let Some(fc) = self.fold_claim(op_node) {
            out.push(fc);
        }
        let orig = self.nodes[op_node as usize].orig_kids;
        let arity = match self.nodes[op_node as usize].kind {
            EgNodeKind::Op { arity, .. } => arity as usize,
            _ => 0,
        };
        for &kid in orig.iter().take(arity) {
            if let Some(v) = self.const_of(kid)
                && let Some(&cn) = self.hashcons.get(&EgNodeKind::Const(v))
            {
                out.extend(self.explain(kid, cn, memo));
            }
        }
        out
    }

    fn fold_claim(&mut self, n: i32) -> Option<i32> {
        if let Some(&c) = self.fold_claims.get(&n) {
            return Some(c);
        }
        let EgNodeKind::Op { op, kids, arity } = self.nodes.get(n as usize)?.kind else {
            return None;
        };
        let va = self.const_of(kids[0])?;
        let vb = if arity == 2 {
            self.const_of(kids[1])?
        } else {
            0
        };
        let res = eval_op(op, va, vb)?;
        let text = format!("{} {} {} {}", op.as_str(), va, vb, res);
        let cid = self.add_claim(RuleClaim::new(REL_FOLD, text.into_bytes()));
        self.fold_claims.insert(n, cid);
        Some(cid)
    }

    /// Rebuilds congruence closure after unions.
    pub fn rebuild(&mut self) -> bool {
        let mut any = false;
        loop {
            let mut merged = false;
            self.hashcons.clear();
            let n = self.nodes.len();
            for id in 0..n {
                let canon = self.canonicalize_kind(self.nodes[id].kind);
                self.nodes[id].kind = canon;
                if let Some(&existing) = self.hashcons.get(&canon) {
                    if self.find(existing) != self.find(id as i32) {
                        self.union_raw(id as i32, existing, WHY_CONGRUENCE);
                        merged = true;
                        any = true;
                    }
                } else {
                    self.hashcons.insert(canon, id as i32);
                }
            }
            if !merged {
                break;
            }
        }
        any
    }

    /// Knuth-Dijkstra minimum-cost extraction: returns `(best_node_per_class, cost_per_class)`.
    pub fn extract_min_cost(&mut self) -> (DetHashMap<i32, i32>, DetHashMap<i32, u32>) {
        let n = self.nodes.len();
        let mut best_cost: DetHashMap<i32, u32> = det_map();
        let mut best_node: DetHashMap<i32, i32> = det_map();
        let mut parents_of: DetHashMap<i32, Vec<i32>> = det_map();
        let mut heap: BinaryHeap<Reverse<(u32, i32, i32)>> = BinaryHeap::new();

        for i in 0..n {
            let id = i as i32;
            let cls = self.find(id);
            match self.nodes[i].kind {
                EgNodeKind::Const(_) => {
                    heap.push(Reverse((0, id, cls)));
                }
                EgNodeKind::Var(_) => {
                    heap.push(Reverse((1, id, cls)));
                }
                EgNodeKind::Op { kids, arity, .. } => {
                    for &k in kids.iter().take(arity as usize) {
                        let kc = self.find(k);
                        parents_of.entry(kc).or_default().push(id);
                    }
                }
            }
        }

        while let Some(Reverse((cost, node_id, cls))) = heap.pop() {
            if best_cost.get(&cls).is_some_and(|&c| c <= cost) {
                continue;
            }
            best_cost.insert(cls, cost);
            best_node.insert(cls, node_id);
            if let Some(ps) = parents_of.get(&cls) {
                for &p in ps {
                    let pcls = self.find_const(p);
                    if let EgNodeKind::Op { op, kids, arity } = self.nodes[p as usize].kind {
                        let mut sum = op_cost(op);
                        let mut ready = true;
                        for &k in kids.iter().take(arity as usize) {
                            let kc = self.find_const(k);
                            if let Some(&kc_cost) = best_cost.get(&kc) {
                                sum = sum.saturating_add(kc_cost);
                            } else {
                                ready = false;
                                break;
                            }
                        }
                        if ready && best_cost.get(&pcls).is_none_or(|&c| sum < c) {
                            heap.push(Reverse((sum, p, pcls)));
                        }
                    }
                }
            }
        }

        (best_node, best_cost)
    }

    /// Returns a reference to the [`RuleClaim`] for `claim_id`.
    pub fn claim(&self, id: i32) -> Option<&RuleClaim> {
        self.claims.get(id as usize)
    }

    /// Collects all member node IDs currently in `class_root`'s e-class.
    fn class_members(&mut self) -> DetHashMap<i32, Vec<i32>> {
        let mut map: DetHashMap<i32, Vec<i32>> = det_map();
        for i in 0..self.nodes.len() {
            let r = self.find(i as i32);
            map.entry(r).or_default().push(i as i32);
        }
        map
    }
}

/// Proves a bit-vector identity `lhs ≡ rhs` using `hi_bv::equivalent` with
/// process-local `DashMap` caching.
pub fn prove_bv_rewrite(lhs: &hi_bv::Expr, rhs: &hi_bv::Expr) -> Option<RuleClaim> {
    let (cl, cr, _) = hi_bv::canonical(lhs, rhs);
    let lb = hi_bv::encode(&cl);
    let rb = hi_bv::encode(&cr);
    let key = (Hash::bytes(&lb), Hash::bytes(&rb));
    if let Some(entry) = RULE_PROOF_CACHE.get(&key) {
        return entry.value().clone();
    }
    let res = hi_bv::equivalent(&cl, &cr, hi_bv::CLAIM_LIMIT)
        .map(|rel| RuleClaim::pair(rel.as_str(), lb, rb));
    RULE_PROOF_CACHE.insert(key, res.clone());
    res
}

fn bv_expr_for_node(eg: &EGraph, id: i32, depth: usize) -> Option<hi_bv::Expr> {
    if depth > 6 {
        return Some(hi_bv::Expr::var(id as u32));
    }
    match eg.nodes[id as usize].kind {
        EgNodeKind::Const(v) => Some(hi_bv::Expr::const_val(v)),
        EgNodeKind::Var(v) => Some(hi_bv::Expr::var(v)),
        EgNodeKind::Op { op, kids, arity } => {
            let a = bv_expr_for_node(eg, kids[0], depth + 1)?;
            if arity == 1 {
                return match op {
                    Opcode::Popcnt => Some(hi_bv::Expr::popcnt(a)),
                    Opcode::Clz => Some(hi_bv::Expr::clz(a)),
                    Opcode::Ctz => Some(hi_bv::Expr::ctz(a)),
                    _ => None,
                };
            }
            let b = bv_expr_for_node(eg, kids[1], depth + 1)?;
            Some(match op {
                Opcode::Add => hi_bv::Expr::add(a, b),
                Opcode::Sub => hi_bv::Expr::sub(a, b),
                Opcode::Mul => hi_bv::Expr::mul(a, b),
                Opcode::And => hi_bv::Expr::and(a, b),
                Opcode::Or => hi_bv::Expr::or(a, b),
                Opcode::Xor => hi_bv::Expr::xor(a, b),
                Opcode::AndNot => hi_bv::Expr::and(a, hi_bv::Expr::xor(b, hi_bv::Expr::const_val(u64::MAX))),
                Opcode::SetEq => hi_bv::Expr::set_eq(a, b),
                Opcode::SetNe => hi_bv::Expr::set_ne(a, b),
                Opcode::SetLt => hi_bv::Expr::set_lt(a, b),
                Opcode::SetLe => hi_bv::Expr::set_le(a, b),
                Opcode::SetGt => hi_bv::Expr::set_gt(a, b),
                Opcode::SetGe => hi_bv::Expr::set_ge(a, b),
                Opcode::Shl => {
                    if let EgNodeKind::Const(s) = eg.nodes[kids[1] as usize].kind {
                        hi_bv::Expr::shl(a, s)
                    } else {
                        return None;
                    }
                }
                Opcode::Sar => {
                    if let EgNodeKind::Const(s) = eg.nodes[kids[1] as usize].kind {
                        hi_bv::Expr::sar(a, s)
                    } else {
                        return None;
                    }
                }
                _ => return None,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel-Proved Law E-Matching (`m.laws` -> `law-egraph`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum LawPat {
    Var(u32),
    Const(u64),
    Bin(Opcode, Box<LawPat>, Box<LawPat>),
}

struct CompiledLaw {
    lhs: LawPat,
    rhs: LawPat,
    claim: RuleClaim,
}

fn bv_arena_to_law_pat(arena: &hi_bv::ExprArena, id: hi_bv::BvExprId) -> Option<LawPat> {
    match arena.node(id) {
        hi_bv::ExprNode::Const(v) => Some(LawPat::Const(v)),
        hi_bv::ExprNode::Var(vid) => Some(LawPat::Var(vid)),
        hi_bv::ExprNode::Binary { op, a, b } => {
            let mop = match op {
                hi_bv::Op::Add => Opcode::Add,
                hi_bv::Op::Sub => Opcode::Sub,
                hi_bv::Op::Mul => Opcode::Mul,
                hi_bv::Op::And => Opcode::And,
                hi_bv::Op::Or => Opcode::Or,
                hi_bv::Op::Xor => Opcode::Xor,
                _ => return None,
            };
            Some(LawPat::Bin(
                mop,
                Box::new(bv_arena_to_law_pat(arena, a)?),
                Box::new(bv_arena_to_law_pat(arena, b)?),
            ))
        }
        hi_bv::ExprNode::Shift { op, a, imm } => {
            let mop = match op {
                hi_bv::Op::Shl => Opcode::Shl,
                hi_bv::Op::Sar => Opcode::Sar,
                _ => return None,
            };
            Some(LawPat::Bin(
                mop,
                Box::new(bv_arena_to_law_pat(arena, a)?),
                Box::new(LawPat::Const(imm)),
            ))
        }
        _ => None,
    }
}

fn bv_to_law_pat(e: &hi_bv::Expr) -> Option<LawPat> {
    let mut arena = hi_bv::ExprArena::new();
    let root = arena.import_expr(e);
    bv_arena_to_law_pat(&arena, root)
}

fn compile_laws(laws: &[EgLaw]) -> Vec<CompiledLaw> {
    let mut out = Vec::new();
    for l in laws {
        let Ok(lhs_e) = hi_bv::decode(&l.lhs) else {
            continue;
        };
        let Ok(rhs_e) = hi_bv::decode(&l.rhs) else {
            continue;
        };
        let (Some(lhs), Some(rhs)) = (bv_to_law_pat(&lhs_e), bv_to_law_pat(&rhs_e)) else {
            continue;
        };
        // Prove the law over Z/2^64 (ring/BDD) so every application carries a sound RuleClaim!
        let Some(claim) = prove_bv_rewrite(&lhs_e, &rhs_e) else {
            continue;
        };
        out.push(CompiledLaw { lhs, rhs, claim });
    }
    out
}

fn ematch_law(
    eg: &mut EGraph,
    members: &DetHashMap<i32, Vec<i32>>,
    pat: &LawPat,
    cls: i32,
    binds: &mut DetHashMap<u32, i32>,
) -> bool {
    let cls = eg.find(cls);
    match pat {
        LawPat::Var(v) => {
            if let Some(&prev) = binds.get(v) {
                eg.find(prev) == cls
            } else {
                binds.insert(*v, cls);
                true
            }
        }
        LawPat::Const(c) => eg.const_of(cls) == Some(*c),
        LawPat::Bin(op, pa, pb) => {
            let Some(mems) = members.get(&cls) else {
                return false;
            };
            for &m in mems {
                let EgNodeKind::Op {
                    op: mop,
                    kids,
                    arity: 2,
                } = eg.nodes[m as usize].kind
                else {
                    continue;
                };
                if mop != *op {
                    continue;
                }
                let orders: &[[i32; 2]] = if is_commutative(*op) {
                    &[[kids[0], kids[1]], [kids[1], kids[0]]]
                } else {
                    &[[kids[0], kids[1]]]
                };
                for &[k0, k1] in orders {
                    let mut trial = binds.clone();
                    if ematch_law(eg, members, pa, k0, &mut trial)
                        && ematch_law(eg, members, pb, k1, &mut trial)
                    {
                        *binds = trial;
                        return true;
                    }
                }
            }
            false
        }
    }
}

fn instantiate_law(
    eg: &mut EGraph,
    pat: &LawPat,
    binds: &DetHashMap<u32, i32>,
) -> Option<i32> {
    match pat {
        LawPat::Var(v) => binds.get(v).copied(),
        LawPat::Const(c) => eg.add_const(*c),
        LawPat::Bin(op, pa, pb) => {
            let a = instantiate_law(eg, pa, binds)?;
            let b = instantiate_law(eg, pb, binds)?;
            eg.add_op(*op, a, b, 2)
        }
    }
}

/// Checks whether node `n` is a bitwise NOT (`x ^ -1`), returning the inner node ID.
fn as_bit_not(eg: &mut EGraph, n: i32) -> Option<i32> {
    if let EgNodeKind::Op {
        op: Opcode::Xor,
        kids,
        arity: 2,
    } = eg.nodes[n as usize].kind
    {
        if eg.const_of(kids[1]) == Some(u64::MAX) {
            return Some(kids[0]);
        }
        if eg.const_of(kids[0]) == Some(u64::MAX) {
            return Some(kids[1]);
        }
    }
    None
}

/// Applies proof-gated algebraic, strength-reduction, reassociation, cancellation,
/// distributivity, De Morgan, law-egraph, and magic-division rules inside `eg`.
fn saturate(
    eg: &mut EGraph,
    laws: &[CompiledLaw],
    allow_magic_div: bool,
    allow_andn: bool,
    rep: &mut Report,
) -> bool {
    let mut saturated = false;
    for _iter in 0..EG_MAX_ITERS {
        rep.saturation_iterations += 1;
        let n = eg.node_count();
        let mut new_unions: Vec<(i32, i32, RuleClaim)> = Vec::new();

        for i in 0..n {
            if eg.budget_hit {
                break;
            }
            let id = i as i32;
            let EgNodeKind::Op { op, kids, arity } = eg.nodes[i].kind else {
                continue;
            };
            if arity != 2 {
                continue;
            }
            let a = eg.find(kids[0]);
            let b = eg.find(kids[1]);
            let ca = eg.const_of(a);
            let cb = eg.const_of(b);

            let mut propose =
                |eg: &mut EGraph, rhs_id: i32, lhs_e: hi_bv::Expr, rhs_e: hi_bv::Expr| {
                    if eg.find(id) == eg.find(rhs_id) {
                        return;
                    }
                    if let Some(claim) = prove_bv_rewrite(&lhs_e, &rhs_e) {
                        new_unions.push((id, rhs_id, claim));
                    } else {
                        rep.rewrites_refused += 1;
                    }
                };

            let vx = hi_bv::Expr::var(0);
            let vy = hi_bv::Expr::var(1);
            match op {
                Opcode::Add => {
                    if cb == Some(0) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::add(vx.clone(), hi_bv::Expr::const_val(0)),
                            vx,
                        );
                    } else if ca == Some(0) {
                        propose(
                            eg,
                            b,
                            hi_bv::Expr::add(hi_bv::Expr::const_val(0), vx.clone()),
                            vx,
                        );
                    } else if a == b {
                        if let Some(one) = eg.add_const(1)
                            && let Some(sh) = eg.add_op(Opcode::Shl, a, one, 2)
                        {
                            propose(
                                eg,
                                sh,
                                hi_bv::Expr::add(vx.clone(), vx.clone()),
                                hi_bv::Expr::shl(vx, 1),
                            );
                        }
                    } else {
                        // Cancellation: (x - y) + y -> x and y + (x - y) -> x
                        if let EgNodeKind::Op {
                            op: Opcode::Sub,
                            kids: sk,
                            arity: 2,
                        } = eg.nodes[kids[0] as usize].kind
                            && eg.find(sk[1]) == b
                        {
                            propose(
                                eg,
                                sk[0],
                                hi_bv::Expr::add(
                                    hi_bv::Expr::sub(vx.clone(), vy.clone()),
                                    vy.clone(),
                                ),
                                vx.clone(),
                            );
                        } else if let EgNodeKind::Op {
                            op: Opcode::Sub,
                            kids: sk,
                            arity: 2,
                        } = eg.nodes[kids[1] as usize].kind
                            && eg.find(sk[1]) == a
                        {
                            propose(
                                eg,
                                sk[0],
                                hi_bv::Expr::add(
                                    vy.clone(),
                                    hi_bv::Expr::sub(vx.clone(), vy.clone()),
                                ),
                                vx.clone(),
                            );
                        }
                        // Distributivity / factoring: (x * c) + (y * c) -> (x + y) * c
                        if let (
                            EgNodeKind::Op {
                                op: Opcode::Mul,
                                kids: mk1,
                                arity: 2,
                            },
                            EgNodeKind::Op {
                                op: Opcode::Mul,
                                kids: mk2,
                                arity: 2,
                            },
                        ) = (
                            eg.nodes[kids[0] as usize].kind,
                            eg.nodes[kids[1] as usize].kind,
                        ) {
                            let vz = hi_bv::Expr::var(2);
                            if eg.find(mk1[1]) == eg.find(mk2[1]) {
                                if let Some(sum) = eg.add_op(Opcode::Add, mk1[0], mk2[0], 2)
                                    && let Some(fac) = eg.add_op(Opcode::Mul, sum, mk1[1], 2)
                                {
                                    propose(
                                        eg,
                                        fac,
                                        hi_bv::Expr::add(
                                            hi_bv::Expr::mul(vx.clone(), vz.clone()),
                                            hi_bv::Expr::mul(vy.clone(), vz.clone()),
                                        ),
                                        hi_bv::Expr::mul(hi_bv::Expr::add(vx.clone(), vy.clone()), vz.clone()),
                                    );
                                }
                            } else if eg.find(mk1[0]) == eg.find(mk2[0])
                                && let Some(sum) = eg.add_op(Opcode::Add, mk1[1], mk2[1], 2)
                                && let Some(fac) = eg.add_op(Opcode::Mul, mk1[0], sum, 2)
                            {
                                propose(
                                    eg,
                                    fac,
                                    hi_bv::Expr::add(
                                        hi_bv::Expr::mul(vz.clone(), vx.clone()),
                                        hi_bv::Expr::mul(vz.clone(), vy.clone()),
                                    ),
                                    hi_bv::Expr::mul(vz.clone(), hi_bv::Expr::add(vx.clone(), vy.clone())),
                                );
                            }
                        }
                    }
                }
                Opcode::Sub => {
                    if cb == Some(0) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::sub(vx.clone(), hi_bv::Expr::const_val(0)),
                            vx,
                        );
                    } else if a == b {
                        if let Some(z) = eg.add_const(0) {
                            propose(
                                eg,
                                z,
                                hi_bv::Expr::sub(vx.clone(), vx),
                                hi_bv::Expr::const_val(0),
                            );
                        }
                    } else if let EgNodeKind::Op {
                        op: Opcode::Add,
                        kids: ak,
                        arity: 2,
                    } = eg.nodes[kids[0] as usize].kind
                    {
                        // (x + y) - y -> x, (y + x) - y -> x
                        if eg.find(ak[1]) == b {
                            propose(
                                eg,
                                ak[0],
                                hi_bv::Expr::sub(hi_bv::Expr::add(vx.clone(), vy.clone()), vy),
                                vx,
                            );
                        } else if eg.find(ak[0]) == b {
                            propose(
                                eg,
                                ak[1],
                                hi_bv::Expr::sub(hi_bv::Expr::add(vy.clone(), vx.clone()), vy),
                                vx,
                            );
                        }
                    } else if let Some(c2) = cb {
                        // (x + c1) - c2 -> x + (c1 - c2); (x - c1) - c2 -> x - (c1 + c2)
                        match eg.nodes[kids[0] as usize].kind {
                            EgNodeKind::Op {
                                op: Opcode::Add,
                                kids: ak,
                                arity: 2,
                            } => {
                                if let Some(c1) = eg.const_of(ak[1])
                                    && let Some(cn) = eg.add_const(c1.wrapping_sub(c2))
                                    && let Some(rn) = eg.add_op(Opcode::Add, ak[0], cn, 2)
                                {
                                    propose(
                                        eg,
                                        rn,
                                        hi_bv::Expr::sub(
                                            hi_bv::Expr::add(
                                                vx.clone(),
                                                hi_bv::Expr::const_val(c1),
                                            ),
                                            hi_bv::Expr::const_val(c2),
                                        ),
                                        hi_bv::Expr::add(
                                            vx,
                                            hi_bv::Expr::const_val(c1.wrapping_sub(c2)),
                                        ),
                                    );
                                }
                            }
                            EgNodeKind::Op {
                                op: Opcode::Sub,
                                kids: sk,
                                arity: 2,
                            } => {
                                if let Some(c1) = eg.const_of(sk[1])
                                    && let Some(cn) = eg.add_const(c1.wrapping_add(c2))
                                    && let Some(rn) = eg.add_op(Opcode::Sub, sk[0], cn, 2)
                                {
                                    propose(
                                        eg,
                                        rn,
                                        hi_bv::Expr::sub(
                                            hi_bv::Expr::sub(
                                                vx.clone(),
                                                hi_bv::Expr::const_val(c1),
                                            ),
                                            hi_bv::Expr::const_val(c2),
                                        ),
                                        hi_bv::Expr::sub(
                                            vx,
                                            hi_bv::Expr::const_val(c1.wrapping_add(c2)),
                                        ),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Opcode::Mul => {
                    if cb == Some(0) || ca == Some(0) {
                        if let Some(z) = eg.add_const(0) {
                            propose(
                                eg,
                                z,
                                hi_bv::Expr::mul(vx, hi_bv::Expr::const_val(0)),
                                hi_bv::Expr::const_val(0),
                            );
                        }
                    } else if cb == Some(1) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::mul(vx.clone(), hi_bv::Expr::const_val(1)),
                            vx,
                        );
                    } else if ca == Some(1) {
                        propose(
                            eg,
                            b,
                            hi_bv::Expr::mul(hi_bv::Expr::const_val(1), vx.clone()),
                            vx,
                        );
                    } else if let Some((var_node, c)) =
                        cb.map(|c| (a, c)).or_else(|| ca.map(|c| (b, c)))
                    {
                        if c == u64::MAX {
                            if let Some(z) = eg.add_const(0)
                                && let Some(neg) = eg.add_op(Opcode::Sub, z, var_node, 2)
                            {
                                propose(
                                    eg,
                                    neg,
                                    hi_bv::Expr::mul(vx.clone(), hi_bv::Expr::const_val(u64::MAX)),
                                    hi_bv::Expr::sub(hi_bv::Expr::const_val(0), vx),
                                );
                            }
                        } else if c.is_power_of_two() {
                            let s = c.trailing_zeros() as u64;
                            if let Some(sc) = eg.add_const(s)
                                && let Some(sh) = eg.add_op(Opcode::Shl, var_node, sc, 2)
                            {
                                propose(
                                    eg,
                                    sh,
                                    hi_bv::Expr::mul(vx.clone(), hi_bv::Expr::const_val(c)),
                                    hi_bv::Expr::shl(vx, s),
                                );
                            }
                        } else if matches!(c, 3 | 5 | 9) {
                            // Strength reduction: x * (2^s + 1) -> (x << s) + x (cost 2 vs mul 3)
                            let s = (c - 1).trailing_zeros() as u64;
                            if let Some(sc) = eg.add_const(s)
                                && let Some(sh) = eg.add_op(Opcode::Shl, var_node, sc, 2)
                                && let Some(ad) = eg.add_op(Opcode::Add, sh, var_node, 2)
                            {
                                propose(
                                    eg,
                                    ad,
                                    hi_bv::Expr::mul(vx.clone(), hi_bv::Expr::const_val(c)),
                                    hi_bv::Expr::add(hi_bv::Expr::shl(vx.clone(), s), vx),
                                );
                            }
                        }
                    }
                }
                Opcode::And => {
                    if cb == Some(0) || ca == Some(0) {
                        if let Some(z) = eg.add_const(0) {
                            propose(
                                eg,
                                z,
                                hi_bv::Expr::and(vx, hi_bv::Expr::const_val(0)),
                                hi_bv::Expr::const_val(0),
                            );
                        }
                    } else if cb == Some(u64::MAX) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::and(vx.clone(), hi_bv::Expr::const_val(u64::MAX)),
                            vx,
                        );
                    } else if ca == Some(u64::MAX) {
                        propose(
                            eg,
                            b,
                            hi_bv::Expr::and(hi_bv::Expr::const_val(u64::MAX), vx.clone()),
                            vx,
                        );
                    } else if a == b {
                        propose(eg, a, hi_bv::Expr::and(vx.clone(), vx.clone()), vx);
                    } else {
                        // De Morgan: (~x) & (~y) -> ~(x | y), x & ~x -> 0, x & ~y -> andn(x, y)
                        let na = as_bit_not(eg, kids[0]);
                        let nb = as_bit_not(eg, kids[1]);
                        if let (Some(x), Some(y)) = (na, nb) {
                            if let Some(or_xy) = eg.add_op(Opcode::Or, x, y, 2)
                                && let Some(m1) = eg.add_const(u64::MAX)
                                && let Some(not_or) = eg.add_op(Opcode::Xor, or_xy, m1, 2)
                            {
                                let all1 = hi_bv::Expr::const_val(u64::MAX);
                                propose(
                                    eg,
                                    not_or,
                                    hi_bv::Expr::and(
                                        hi_bv::Expr::xor(vx.clone(), all1.clone()),
                                        hi_bv::Expr::xor(vy.clone(), all1.clone()),
                                    ),
                                    hi_bv::Expr::xor(hi_bv::Expr::or(vx, vy), all1),
                                );
                            }
                        } else if let Some(y) = nb {
                            if eg.find(y) == a {
                                if let Some(z) = eg.add_const(0) {
                                    propose(
                                        eg,
                                        z,
                                        hi_bv::Expr::and(
                                            vx.clone(),
                                            hi_bv::Expr::xor(vx, hi_bv::Expr::const_val(u64::MAX)),
                                        ),
                                        hi_bv::Expr::const_val(0),
                                    );
                                }
                            } else if allow_andn
                                && let Some(an) = eg.add_op(Opcode::AndNot, a, y, 2)
                            {
                                let rhs_e = hi_bv::Expr::and(
                                    vx.clone(),
                                    hi_bv::Expr::xor(vy.clone(), hi_bv::Expr::const_val(u64::MAX)),
                                );
                                propose(eg, an, rhs_e.clone(), rhs_e);
                            }
                        } else if let Some(x) = na
                            && eg.find(x) == b
                            && let Some(z) = eg.add_const(0)
                        {
                            propose(
                                eg,
                                z,
                                hi_bv::Expr::and(
                                    hi_bv::Expr::xor(vx.clone(), hi_bv::Expr::const_val(u64::MAX)),
                                    vx,
                                ),
                                hi_bv::Expr::const_val(0),
                            );
                        }
                    }
                }
                Opcode::Or => {
                    if cb == Some(0) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::or(vx.clone(), hi_bv::Expr::const_val(0)),
                            vx,
                        );
                    } else if ca == Some(0) {
                        propose(
                            eg,
                            b,
                            hi_bv::Expr::or(hi_bv::Expr::const_val(0), vx.clone()),
                            vx,
                        );
                    } else if cb == Some(u64::MAX) || ca == Some(u64::MAX) {
                        if let Some(ones) = eg.add_const(u64::MAX) {
                            propose(
                                eg,
                                ones,
                                hi_bv::Expr::or(vx, hi_bv::Expr::const_val(u64::MAX)),
                                hi_bv::Expr::const_val(u64::MAX),
                            );
                        }
                    } else if a == b {
                        propose(eg, a, hi_bv::Expr::or(vx.clone(), vx.clone()), vx);
                    } else {
                        // De Morgan: (~x) | (~y) -> ~(x & y), x | ~x -> -1
                        let na = as_bit_not(eg, kids[0]);
                        let nb = as_bit_not(eg, kids[1]);
                        if let (Some(x), Some(y)) = (na, nb) {
                            if let Some(and_xy) = eg.add_op(Opcode::And, x, y, 2)
                                && let Some(m1) = eg.add_const(u64::MAX)
                                && let Some(not_and) = eg.add_op(Opcode::Xor, and_xy, m1, 2)
                            {
                                let all1 = hi_bv::Expr::const_val(u64::MAX);
                                propose(
                                    eg,
                                    not_and,
                                    hi_bv::Expr::or(
                                        hi_bv::Expr::xor(vx.clone(), all1.clone()),
                                        hi_bv::Expr::xor(vy.clone(), all1.clone()),
                                    ),
                                    hi_bv::Expr::xor(hi_bv::Expr::and(vx, vy), all1),
                                );
                            }
                        } else if (nb.is_some_and(|y| eg.find(y) == a)
                            || na.is_some_and(|x| eg.find(x) == b))
                            && let Some(ones) = eg.add_const(u64::MAX)
                        {
                            propose(
                                eg,
                                ones,
                                hi_bv::Expr::or(
                                    vx.clone(),
                                    hi_bv::Expr::xor(vx, hi_bv::Expr::const_val(u64::MAX)),
                                ),
                                hi_bv::Expr::const_val(u64::MAX),
                            );
                        }
                    }
                }
                Opcode::Xor => {
                    if cb == Some(0) {
                        propose(
                            eg,
                            a,
                            hi_bv::Expr::xor(vx.clone(), hi_bv::Expr::const_val(0)),
                            vx,
                        );
                    } else if ca == Some(0) {
                        propose(
                            eg,
                            b,
                            hi_bv::Expr::xor(hi_bv::Expr::const_val(0), vx.clone()),
                            vx,
                        );
                    } else if a == b {
                        if let Some(z) = eg.add_const(0) {
                            propose(
                                eg,
                                z,
                                hi_bv::Expr::xor(vx.clone(), vx),
                                hi_bv::Expr::const_val(0),
                            );
                        }
                    } else if let EgNodeKind::Op {
                        op: Opcode::Xor,
                        kids: xk,
                        arity: 2,
                    } = eg.nodes[kids[0] as usize].kind
                    {
                        // (x ^ y) ^ y -> x; (y ^ x) ^ y -> x
                        if eg.find(xk[1]) == b {
                            propose(
                                eg,
                                xk[0],
                                hi_bv::Expr::xor(hi_bv::Expr::xor(vx.clone(), vy.clone()), vy),
                                vx,
                            );
                        } else if eg.find(xk[0]) == b {
                            propose(
                                eg,
                                xk[1],
                                hi_bv::Expr::xor(hi_bv::Expr::xor(vy.clone(), vx.clone()), vy),
                                vx,
                            );
                        }
                    }
                }
                Opcode::Shl | Opcode::Sar => {
                    if cb == Some(0) {
                        let lhs = if op == Opcode::Shl {
                            hi_bv::Expr::shl(vx.clone(), 0)
                        } else {
                            hi_bv::Expr::sar(vx.clone(), 0)
                        };
                        propose(eg, a, lhs, vx);
                    } else if let Some(s2) = cb
                        && let EgNodeKind::Op {
                            op: op2,
                            kids: k2,
                            arity: 2,
                        } = eg.nodes[kids[0] as usize].kind
                        && op2 == op
                        && let Some(s1) = eg.const_of(k2[1])
                    {
                        let s1m = s1 & 63;
                        let s2m = s2 & 63;
                        if s1m + s2m < 64
                            && let Some(cs) = eg.add_const(s1m + s2m)
                            && let Some(rn) = eg.add_op(op, k2[0], cs, 2)
                        {
                            let (le, re) = if op == Opcode::Shl {
                                (
                                    hi_bv::Expr::shl(hi_bv::Expr::shl(vx.clone(), s1m), s2m),
                                    hi_bv::Expr::shl(vx, s1m + s2m),
                                )
                            } else {
                                (
                                    hi_bv::Expr::sar(hi_bv::Expr::sar(vx.clone(), s1m), s2m),
                                    hi_bv::Expr::sar(vx, s1m + s2m),
                                )
                            };
                            propose(eg, rn, le, re);
                        }
                    }
                }
                Opcode::SetEq | Opcode::SetLe | Opcode::SetGe if a == b => {
                    if let Some(one) = eg.add_const(1) {
                        let cmp_s = match op {
                            Opcode::SetEq => "eq",
                            Opcode::SetLe => "le",
                            _ => "ge",
                        };
                        propose(
                            eg,
                            one,
                            hi_bv::Expr::set(cmp_s, vx.clone(), vx).unwrap(),
                            hi_bv::Expr::const_val(1),
                        );
                    }
                }
                Opcode::SetNe | Opcode::SetLt | Opcode::SetGt if a == b => {
                    if let Some(z) = eg.add_const(0) {
                        let cmp_s = match op {
                            Opcode::SetNe => "ne",
                            Opcode::SetLt => "lt",
                            _ => "gt",
                        };
                        propose(
                            eg,
                            z,
                            hi_bv::Expr::set(cmp_s, vx.clone(), vx).unwrap(),
                            hi_bv::Expr::const_val(0),
                        );
                    }
                }
                Opcode::Div | Opcode::Mod if allow_magic_div => {
                    if let Some(dv) = cb {
                        let d = dv as i64;
                        if d == 1 {
                            if op == Opcode::Div {
                                let rhs_expr = hi_bv::signed_div_template(1, 0, 0);
                                let payload = hi_cert::encode_magic_division_payload(
                                    false, 1, 0, 0, &rhs_expr,
                                );
                                new_unions.push((id, a, RuleClaim::new(REL_MAGIC_DIVISION, payload)));
                            } else if let Some(z) = eg.add_const(0) {
                                let rhs_expr = hi_bv::signed_mod_template(1, 0, 0);
                                let payload = hi_cert::encode_magic_division_payload(
                                    true, 1, 0, 0, &rhs_expr,
                                );
                                new_unions.push((id, z, RuleClaim::new(REL_MAGIC_DIVISION, payload)));
                            }
                        } else if d != 0 && d != -1 && d != i64::MIN {
                            let is_mod = op == Opcode::Mod;
                            let abs = d.unsigned_abs();
                            let (m, s) = if abs.is_power_of_two() && abs <= (1u64 << 62) {
                                (0i64, abs.trailing_zeros() as u64)
                            } else {
                                signed_magic(d)
                            };
                            if hi_bv::magic_valid(d, m, s)
                                && let Some(rhs_id) = build_magic_div_nodes(eg, a, is_mod, d, m, s)
                                && eg.find(id) != eg.find(rhs_id)
                            {
                                let rhs_expr = if is_mod {
                                    hi_bv::signed_mod_template(d, m, s)
                                } else {
                                    hi_bv::signed_div_template(d, m, s)
                                };
                                let payload = hi_cert::encode_magic_division_payload(
                                    is_mod, d, m, s as i64, &rhs_expr,
                                );
                                new_unions.push((
                                    id,
                                    rhs_id,
                                    RuleClaim::new(REL_MAGIC_DIVISION, payload),
                                ));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Constant reassociation `(x op c1) op c2 -> x op (c1 op c2)` for Add/Mul/And/Or/Xor.
        for i in 0..n {
            if eg.budget_hit {
                break;
            }
            let id = i as i32;
            let EgNodeKind::Op {
                op,
                kids,
                arity: 2,
            } = eg.nodes[i].kind
            else {
                continue;
            };
            if !matches!(
                op,
                Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
            ) {
                continue;
            }
            let Some(c2) = eg.const_of(kids[1]) else {
                continue;
            };
            let lhs_node = eg.nodes[kids[0] as usize].kind;
            if let EgNodeKind::Op {
                op: op2,
                kids: k2,
                arity: 2,
            } = lhs_node
                && op2 == op
                && let Some(c1) = eg.const_of(k2[1])
                && let Some(c12) = eval_op(op, c1, c2)
                && let Some(c_node) = eg.add_const(c12)
                && let Some(rhs_id) = eg.add_op(op, k2[0], c_node, 2)
                && eg.find(id) != eg.find(rhs_id)
                && let (Some(le), Some(re)) =
                    (bv_expr_for_node(eg, id, 0), bv_expr_for_node(eg, rhs_id, 0))
                && let Some(claim) = prove_bv_rewrite(&le, &re)
            {
                new_unions.push((id, rhs_id, claim));
            }
        }

        // Apply user-proved kernel laws (`m.laws` / `law-egraph`).
        if !laws.is_empty() && !eg.budget_hit {
            let members = eg.class_members();
            let mut roots: Vec<i32> = members.keys().copied().collect();
            roots.sort_unstable();
            for cls in roots {
                if eg.budget_hit {
                    break;
                }
                for law in laws {
                    let mut binds = det_map();
                    if ematch_law(eg, &members, &law.lhs, cls, &mut binds)
                        && let Some(rhs_id) = instantiate_law(eg, &law.rhs, &binds)
                        && eg.find(cls) != eg.find(rhs_id)
                    {
                        new_unions.push((cls, rhs_id, law.claim.clone()));
                    }
                }
            }
        }

        let mut changed = false;
        for (a, b, claim) in new_unions {
            if eg.union_with_claim(a, b, claim) {
                changed = true;
            }
        }
        if eg.rebuild() {
            changed = true;
        }
        if !changed {
            saturated = true;
            break;
        }
        if eg.budget_hit {
            break;
        }
    }
    if saturated {
        rep.saturated_functions += 1;
    }
    saturated
}

fn build_magic_div_nodes(
    eg: &mut EGraph,
    x: i32,
    is_mod: bool,
    d: i64,
    m: i64,
    s: u64,
) -> Option<i32> {
    let abs = d.unsigned_abs();
    let q = if m == 0 {
        let c63 = eg.add_const(63)?;
        let sign = eg.add_op(Opcode::Sar, x, c63, 2)?;
        let mask = eg.add_const(abs.wrapping_sub(1))?;
        let bias = eg.add_op(Opcode::And, sign, mask, 2)?;
        let biased = eg.add_op(Opcode::Add, x, bias, 2)?;
        let cs = eg.add_const(s)?;
        let q0 = eg.add_op(Opcode::Sar, biased, cs, 2)?;
        if d < 0 {
            let z = eg.add_const(0)?;
            eg.add_op(Opcode::Sub, z, q0, 2)?
        } else {
            q0
        }
    } else {
        let mc = eg.add_const(m as u64)?;
        let mut q0 = eg.add_op(Opcode::MulHi, x, mc, 2)?;
        if d > 0 && m < 0 {
            q0 = eg.add_op(Opcode::Add, q0, x, 2)?;
        } else if d < 0 && m > 0 {
            q0 = eg.add_op(Opcode::Sub, q0, x, 2)?;
        }
        if s > 0 {
            let cs = eg.add_const(s)?;
            q0 = eg.add_op(Opcode::Sar, q0, cs, 2)?;
        }
        let c63 = eg.add_const(63)?;
        let qsign = eg.add_op(Opcode::Sar, q0, c63, 2)?;
        eg.add_op(Opcode::Sub, q0, qsign, 2)?
    };
    if is_mod {
        let dc = eg.add_const(d as u64)?;
        let prod = eg.add_op(Opcode::Mul, q, dc, 2)?;
        eg.add_op(Opcode::Sub, x, prod, 2)
    } else {
        Some(q)
    }
}

/// Computes the lowest common ancestor of `a` and `b` in the dominator tree.
fn dom_lca(cfg: &CfgInfo, mut a: usize, b: usize) -> usize {
    if a == usize::MAX {
        return b;
    }
    if b == usize::MAX {
        return a;
    }
    while a != b {
        if cfg.dominates(a, b) {
            return a;
        }
        if cfg.dominates(b, a) {
            return b;
        }
        let ia = cfg.idom[a];
        if ia == usize::MAX || ia == a {
            return 0;
        }
        a = ia;
    }
    a
}

/// Computes the earliest block where all leaves of `node_id` are dominated (available).
fn earliest_block_for_node(
    eg: &EGraph,
    best_node: &DetHashMap<i32, i32>,
    node_id: i32,
    vreg_def_block: &DetHashMap<u32, usize>,
    cfg: &CfgInfo,
    depth: usize,
) -> Option<usize> {
    if depth > 16 {
        return None;
    }
    match eg.nodes[node_id as usize].kind {
        EgNodeKind::Const(_) => Some(0),
        EgNodeKind::Var(id) => vreg_def_block.get(&id).copied(),
        EgNodeKind::Op { kids, arity, .. } => {
            let mut deepest = 0usize;
            for &k in kids.iter().take(arity as usize) {
                let kcls = eg.find_const(k);
                let kbest = best_node.get(&kcls).copied().unwrap_or(k);
                let kb = earliest_block_for_node(eg, best_node, kbest, vreg_def_block, cfg, depth + 1)?;
                if cfg.dominates(deepest, kb) {
                    deepest = kb;
                } else if !cfg.dominates(kb, deepest) {
                    return None;
                }
            }
            Some(deepest)
        }
    }
}

/// Click GCM block placement: picks the shallowest-loop-depth block on the
/// dominator path `[earliest, target_block]` so pure loop-invariant ops are
/// hoisted out of loops safely (`speculate-pure`, `licm`).
fn pick_gcm_block(cfg: &CfgInfo, earliest: usize, target: usize) -> Option<usize> {
    if !cfg.dominates(earliest, target) {
        return None;
    }
    let mut best = target;
    let mut cur = target;
    loop {
        if cfg.loop_depth[cur] < cfg.loop_depth[best] {
            best = cur;
        }
        if cur == earliest {
            break;
        }
        let parent = cfg.idom[cur];
        if parent == usize::MAX || parent == cur {
            break;
        }
        cur = parent;
    }
    Some(best)
}

/// Runs the proof-gated ægraph pass on `func`:
/// 1. Builds an acyclic e-graph of all pure non-trapping/constant-divisor instructions
///    in dominator-tree RPO order (performing dominator-scoped GVN & pure-call CSE).
/// 2. Saturates algebraic, cancellation, distributivity, De Morgan, strength-reduction,
///    user-proved `m.laws`, and Granlund-Montgomery magic-division rules.
/// 3. Extracts minimum-cost expressions via Knuth-Dijkstra with dominance-aware Click GCM
///    placement (hoisting loop-invariant pure ops and fusing cmp/branch/select),
///    collecting FMCAD'22 proof-forest explanations as `rep.rule_claims`.
pub fn optimize_aegraph(
    func: &mut Function,
    m: &Module,
    node_budget: usize,
    rep: &mut Report,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    let mut eg = EGraph::new(node_budget);
    let mut vreg_to_node: DetHashMap<u32, i32> = det_map();
    let mut inst_orig_node: DetHashMap<(usize, usize), i32> = det_map();
    let mut vreg_def_block: DetHashMap<u32, usize> = det_map();

    // Record defining block of every VReg for dominance-aware extraction & Click GCM.
    for &bi in &cfg.rpo {
        for inst in &func.blocks[bi].insts {
            if let Value::VReg(dst) = inst.dst {
                vreg_def_block.insert(dst, bi);
            }
        }
    }

    // Helper: get or create e-node for operand Value (fails cleanly on budget hit).
    let val_node = |eg: &mut EGraph, map: &mut DetHashMap<u32, i32>, v: Value| -> Option<i32> {
        match v {
            Value::Imm(c) => eg.add_const(c),
            Value::VReg(id) => {
                if let Some(&existing) = map.get(&id) {
                    Some(existing)
                } else {
                    let nid = eg.add_var(id)?;
                    map.insert(id, nid);
                    Some(nid)
                }
            }
            _ => None,
        }
    };

    // 1. Populate e-graph in dominator-respecting RPO order + pure-call CSE map.
    let pure_funcs = removable_calls(m);
    type PureCallKey = (String, SmallVec<[i32; 4]>);
    let mut pure_call_dom: DetHashMap<PureCallKey, (usize, usize, Value, i32)> = det_map();
    let mut pure_call_cse: DetHashMap<(usize, usize), Value> = det_map();

    for &bi in &cfg.rpo {
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            let Value::VReg(dst) = inst.dst else { continue };

            // Pure-call CSE via e-class argument congruence!
            if inst.op == Opcode::Call && pure_funcs.contains(&inst.target) {
                let mut arg_classes = SmallVec::<[i32; 4]>::with_capacity(inst.args.len());
                let mut all_ok = true;
                for &av in &inst.args {
                    if let Some(nid) = val_node(&mut eg, &mut vreg_to_node, av) {
                        arg_classes.push(eg.find(nid));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let key = (inst.target.clone(), arg_classes);
                    if let Some(&(dbi, dii, dval, dnid)) = pure_call_dom.get(&key)
                        && cfg.dominates(dbi, bi)
                        && (dbi != bi || dii < ii)
                    {
                        pure_call_cse.insert((bi, ii), dval);
                        vreg_to_node.insert(dst, dnid);
                        continue;
                    }
                    if let Some(vn) = eg.add_var(dst) {
                        vreg_to_node.insert(dst, vn);
                        pure_call_dom.insert(key, (bi, ii, inst.dst, vn));
                        continue;
                    }
                }
            }

            let eligible = is_pure_op(inst.op)
                && !matches!(
                    inst.op,
                    Opcode::Select
                        | Opcode::AddChecked
                        | Opcode::SubChecked
                        | Opcode::MulChecked
                )
                && (!matches!(inst.op, Opcode::Div | Opcode::Mod)
                    || crate::ops::safe_divisor(inst.b));
            if !eligible {
                if let Some(vn) = eg.add_var(dst) {
                    vreg_to_node.insert(dst, vn);
                }
                continue;
            }
            if inst.op == Opcode::Mov {
                if let Some(na) = val_node(&mut eg, &mut vreg_to_node, inst.a) {
                    vreg_to_node.insert(dst, na);
                    inst_orig_node.insert((bi, ii), na);
                }
                continue;
            }
            let unary = matches!(
                inst.op,
                Opcode::Popcnt
                    | Opcode::Clz
                    | Opcode::Ctz
                    | Opcode::FSqrt
                    | Opcode::IntToFloat
                    | Opcode::FloatToInt
            );
            if unary {
                if let Some(na) = val_node(&mut eg, &mut vreg_to_node, inst.a)
                    && let Some(nid) = eg.add_op(inst.op, na, -1, 1)
                {
                    vreg_to_node.insert(dst, nid);
                    inst_orig_node.insert((bi, ii), nid);
                }
            } else if let (Some(na), Some(nb)) = (
                val_node(&mut eg, &mut vreg_to_node, inst.a),
                val_node(&mut eg, &mut vreg_to_node, inst.b),
            ) && let Some(nid) = eg.add_op(inst.op, na, nb, 2)
            {
                vreg_to_node.insert(dst, nid);
                inst_orig_node.insert((bi, ii), nid);
            }
        }
    }

    // 2. Saturate rewrite rules + user laws.
    let allow_magic_div = target_has_mul_hi(m.target);
    let allow_andn = matches!(
        m.target,
        crate::types::Target::AArch64
    ) || (m.target == crate::types::Target::X86_64
        && m.cpu.contains(crate::types::Features::BMI1))
        || (m.target == crate::types::Target::RiscV64
            && m.cpu.contains(crate::types::Features::ZBB));
    let compiled_laws = compile_laws(&m.laws);
    if !inst_orig_node.is_empty() {
        saturate(&mut eg, &compiled_laws, allow_magic_div, allow_andn, rep);
    }

    // 3. Knuth-Dijkstra min-cost extraction.
    let (best_node, best_cost) = eg.extract_min_cost();

    // Compute per-VReg use LCA block for Click GCM hoisting out of loops.
    let mut use_lca: DetHashMap<u32, usize> = det_map();
    for &bi in &cfg.rpo {
        for inst in &func.blocks[bi].insts {
            if inst.op == Opcode::Phi {
                for arg in inst.phi_args() {
                    if let Value::VReg(id) = arg.value
                        && let Some(&pbi) = cfg.index.get(&arg.pred)
                    {
                        let cur = use_lca.get(&id).copied().unwrap_or(usize::MAX);
                        use_lca.insert(id, dom_lca(&cfg, cur, pbi));
                    }
                }
            } else {
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v {
                        let cur = use_lca.get(&id).copied().unwrap_or(usize::MAX);
                        use_lca.insert(id, dom_lca(&cfg, cur, bi));
                    }
                });
            }
        }
        for_each_term_use(&func.blocks[bi].term, |v| {
            if let Value::VReg(id) = v {
                let cur = use_lca.get(&id).copied().unwrap_or(usize::MAX);
                use_lca.insert(id, dom_lca(&cfg, cur, bi));
            }
        });
    }

    // Compute dominator-scoped GVN leader (class -> (block, Value)) while rewriting.
    let mut next_reg = max_vreg(func) + 1;
    let mut changed = false;
    let mut subst: DetHashMap<u32, Value> = det_map();
    let mut explain_memo: DetHashMap<(i32, i32), Vec<i32>> = det_map();
    let mut collected_claims: DetHashSet<i32> = det_set();

    let mut dom_leader: DetHashMap<i32, (usize, Value)> = det_map();
    for &bi in &cfg.rpo {
        for inst in &func.blocks[bi].insts {
            if let Value::VReg(id) = inst.dst
                && let Some(&nid) = vreg_to_node.get(&id)
            {
                let cls = eg.find(nid);
                dom_leader.entry(cls).or_insert((bi, inst.dst));
            }
        }
    }

    // Hoisted instructions scheduled into dominating blocks via Click GCM.
    let mut hoisted_by_block: Vec<Vec<Inst>> = vec![Vec::new(); func.blocks.len()];

    // Emit extracted trees where cost strictly improves (or folds to a constant / dominating GVN leader / GCM hoist).
    for &bi in &cfg.rpo {
        let mut new_insts = Vec::with_capacity(func.blocks[bi].insts.len());
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);

        for (ii, inst) in old_insts.into_iter().enumerate() {
            // Pure-call CSE replacement.
            if let Some(&dom_val) = pure_call_cse.get(&(bi, ii))
                && let Value::VReg(dst_id) = inst.dst
            {
                subst.insert(dst_id, dom_val);
                rep.calls_deduplicated += 1;
                changed = true;
                continue;
            }

            // Select fusion: `select cmp a b x x -> x`, constant condition select folding.
            if inst.op == Opcode::Select
                && let Value::VReg(dst_id) = inst.dst
            {
                if inst.c == inst.d {
                    subst.insert(dst_id, inst.c);
                    changed = true;
                    continue;
                }
                let decided = match (inst.cmp, inst.a, inst.b) {
                    (Cond::NZ, Value::Imm(av), _) => Some(av != 0),
                    (cmp, Value::Imm(av), Value::Imm(bv)) => Some(cmp.holds(av, bv)),
                    _ => None,
                };
                if let Some(take_c) = decided {
                    subst.insert(dst_id, if take_c { inst.c } else { inst.d });
                    rep.constants_folded += 1;
                    changed = true;
                    continue;
                }
            }

            let Some(&orig_id) = inst_orig_node.get(&(bi, ii)) else {
                new_insts.push(inst);
                continue;
            };
            let Value::VReg(dst_id) = inst.dst else {
                new_insts.push(inst);
                continue;
            };
            let cls = eg.find(orig_id);

            // Case A: Class folded to a constant!
            if let Some(cval) = eg.const_of(cls) {
                if let Some(&cn) = eg.hashcons.get(&EgNodeKind::Const(cval)) {
                    for cid in eg.explain(orig_id, cn, &mut explain_memo) {
                        collected_claims.insert(cid);
                    }
                }
                subst.insert(dst_id, Value::Imm(cval));
                rep.constants_folded += 1;
                changed = true;
                continue;
            }

            // Case B: Dominated by an earlier equivalent value (GVN)!
            if let Some(&(lbi, lval)) = dom_leader.get(&cls)
                && lval != inst.dst
                && cfg.dominates(lbi, bi)
                && (lbi != bi || new_insts.iter().any(|prev| prev.dst == lval))
            {
                if let Value::VReg(lid) = lval
                    && let Some(&lnid) = vreg_to_node.get(&lid)
                {
                    for cid in eg.explain(orig_id, lnid, &mut explain_memo) {
                        collected_claims.insert(cid);
                    }
                }
                subst.insert(dst_id, lval);
                rep.values_numbered += 1;
                changed = true;
                continue;
            }

            // Case C: Extracted node is cheaper than the original instruction (with dominance check!).
            let Some(&chosen) = best_node.get(&cls) else {
                new_insts.push(inst);
                continue;
            };
            let orig_cost = match eg.nodes[orig_id as usize].kind {
                EgNodeKind::Op { op, kids, arity } => {
                    let mut c = op_cost(op);
                    for &k in kids.iter().take(arity as usize) {
                        let kc = eg.find(k);
                        c = c.saturating_add(best_cost.get(&kc).copied().unwrap_or(1));
                    }
                    c
                }
                _ => u32::MAX,
            };
            let chosen_cost = best_cost.get(&cls).copied().unwrap_or(u32::MAX);

            // Check dominance of all leaves of `chosen` at `bi` (or a shallower Click GCM block).
            let earliest =
                earliest_block_for_node(&eg, &best_node, chosen, &vreg_def_block, &cfg, 0);
            let target_blk = earliest.and_then(|eb| {
                let latest = use_lca.get(&dst_id).copied().unwrap_or(bi);
                let ceiling = if cfg.dominates(eb, latest) && cfg.dominates(latest, bi) {
                    latest
                } else {
                    bi
                };
                pick_gcm_block(&cfg, eb, ceiling)
            });

            if chosen != orig_id
                && chosen_cost < orig_cost
                && let Some(place_bi) = target_blk
            {
                let mut materialized: DetHashMap<i32, Value> = det_map();
                let mut emitted = Vec::new();
                if let Some(val) = materialize_node(
                    &eg,
                    &best_node,
                    chosen,
                    Some(inst.dst),
                    &mut next_reg,
                    &mut materialized,
                    &mut emitted,
                    &vreg_def_block,
                    &cfg,
                    place_bi,
                    0,
                ) {
                    for cid in eg.explain(orig_id, chosen, &mut explain_memo) {
                        collected_claims.insert(cid);
                    }
                    if place_bi != bi && cfg.loop_depth[place_bi] < cfg.loop_depth[bi] {
                        hoisted_by_block[place_bi].extend(emitted);
                        vreg_def_block.insert(dst_id, place_bi);
                        rep.loop_invariants_hoisted += 1;
                    } else {
                        new_insts.extend(emitted);
                    }
                    if val != inst.dst {
                        subst.insert(dst_id, val);
                    }
                    changed = true;
                    continue;
                }
            }

            // Case D: Hoist pure loop-invariant instruction via Click GCM (when not already
            // inside a large multi-loop function where LICM handles loop motion separately).
            if cfg.loop_depth[bi] > 0
                && cfg.loops.len() <= 2
                && crate::ops::is_speculatable(&inst)
                && let Some(eb) =
                    earliest_block_for_node(&eg, &best_node, orig_id, &vreg_def_block, &cfg, 0)
                && let Some(place_bi) = pick_gcm_block(&cfg, eb, bi)
                && place_bi != bi
                && cfg.loop_depth[place_bi] < cfg.loop_depth[bi]
                && !matches!(inst.op, Opcode::Mov)
            {
                hoisted_by_block[place_bi].push(inst);
                vreg_def_block.insert(dst_id, place_bi);
                rep.loop_invariants_hoisted += 1;
                changed = true;
                continue;
            }

            new_insts.push(inst);
        }
        func.blocks[bi].insts = new_insts;
    }

    // Splice GCM-hoisted instructions at the end of their target dominating blocks.
    for (bi, hoisted) in hoisted_by_block.into_iter().enumerate() {
        if !hoisted.is_empty() {
            func.blocks[bi].insts.extend(hoisted);
        }
    }

    if !subst.is_empty() {
        apply_vreg_subst(func, &subst);
    }

    // Branch-comparison fusion: `c = setcmp a, b; if.nz c` -> `if.cmp a, b`
    // and `if.eq c, #0` -> `if.inv_cmp a, b`.
    let mut set_defs: DetHashMap<u32, (Cond, Value, Value, usize)> = det_map();
    for &bi in &cfg.rpo {
        for inst in &func.blocks[bi].insts {
            if is_set_op(inst.op)
                && let Value::VReg(id) = inst.dst
                && let Some(c) = Cond::of_set_op(inst.op)
            {
                set_defs.insert(id, (c, inst.a, inst.b, bi));
            }
        }
    }
    for &bi in &cfg.rpo {
        let term = &mut func.blocks[bi].term;
        if term.kind != TermKind::If {
            continue;
        }
        let fuse = match (term.cmp, term.a, term.b) {
            (Cond::NZ, Value::VReg(id), _) => set_defs.get(&id).copied().map(|d| (d, false)),
            (Cond::Ne, Value::VReg(id), Value::Imm(0))
            | (Cond::Ne, Value::Imm(0), Value::VReg(id)) => {
                set_defs.get(&id).copied().map(|d| (d, false))
            }
            (Cond::Eq, Value::VReg(id), Value::Imm(0))
            | (Cond::Eq, Value::Imm(0), Value::VReg(id)) => {
                set_defs.get(&id).copied().map(|d| (d, true))
            }
            _ => None,
        };
        if let Some(((c, mut a, mut b, def_bi), invert)) = fuse
            && cfg.dominates(def_bi, bi)
        {
            let mut cond = if invert {
                match c.inverse() {
                    Some(inv) => inv,
                    None => continue,
                }
            } else {
                c
            };
            if a.is_imm() && !b.is_imm() {
                std::mem::swap(&mut a, &mut b);
                cond = cond.swapped();
            }
            term.cmp = cond;
            term.a = a;
            term.b = b;
            changed = true;
        }
    }

    let mut claim_ids: Vec<i32> = collected_claims.into_iter().collect();
    claim_ids.sort_unstable();
    for cid in claim_ids {
        if let Some(c) = eg.claim(cid) {
            rep.rule_claims.push(c.clone());
        }
    }

    changed
}

#[allow(clippy::too_many_arguments)]
fn materialize_node(
    eg: &EGraph,
    best_node: &DetHashMap<i32, i32>,
    node_id: i32,
    force_dst: Option<Value>,
    next_reg: &mut u32,
    memo: &mut DetHashMap<i32, Value>,
    out: &mut Vec<Inst>,
    vreg_def_block: &DetHashMap<u32, usize>,
    cfg: &CfgInfo,
    place_bi: usize,
    depth: usize,
) -> Option<Value> {
    if depth > 16 {
        return None;
    }
    let cls = eg.find_const(node_id);
    if force_dst.is_none()
        && let Some(&v) = memo.get(&cls)
    {
        return Some(v);
    }
    match eg.nodes[node_id as usize].kind {
        EgNodeKind::Const(v) => Some(Value::Imm(v)),
        EgNodeKind::Var(id) => {
            let def_bi = vreg_def_block.get(&id).copied()?;
            if !cfg.dominates(def_bi, place_bi) {
                return None;
            }
            Some(Value::VReg(id))
        }
        EgNodeKind::Op { op, kids, arity } => {
            let k0_cls = eg.find_const(kids[0]);
            let k0_best = best_node.get(&k0_cls).copied().unwrap_or(kids[0]);
            let va = materialize_node(
                eg,
                best_node,
                k0_best,
                None,
                next_reg,
                memo,
                out,
                vreg_def_block,
                cfg,
                place_bi,
                depth + 1,
            )?;
            let vb = if arity == 2 {
                let k1_cls = eg.find_const(kids[1]);
                let k1_best = best_node.get(&k1_cls).copied().unwrap_or(kids[1]);
                materialize_node(
                    eg,
                    best_node,
                    k1_best,
                    None,
                    next_reg,
                    memo,
                    out,
                    vreg_def_block,
                    cfg,
                    place_bi,
                    depth + 1,
                )?
            } else {
                Value::None
            };
            let dst = force_dst.unwrap_or_else(|| {
                let r = Value::VReg(*next_reg);
                *next_reg += 1;
                r
            });
            out.push(Inst::new(op, dst, va, vb));
            memo.insert(cls, dst);
            Some(dst)
        }
    }
}
