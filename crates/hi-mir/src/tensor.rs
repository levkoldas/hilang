//! Whole-matrix tensor e-graph (`tensor.rs`) over `matrix_add`, `matrix_sub`,
//! `matrix_mul`, `matrix_transpose`, and `matrix_scale`.
//!
//! Saturates matrix-ring identities over `Z/2^64`:
//! - `T(T(a)) = a`
//! - `T(a ± b) = T(a) ± T(b)`
//! - `T(k * a) = k * T(a)`
//! - `T(a * b) = T(b) * T(a)`
//! - `(a * b) * c = a * (b * c)`
//! - `a*b + a*c = a*(b + c)`, `a*c + b*c = (a + b)*c`
//! - `k*(a * b) = (k*a)*b = a*(k*b)`
//! - `a + b = b + a`
//!
//! Extracts the minimum-cost equivalent expression by shape-aware operation count
//! and emits `"tensor-equal"` proof claims!

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use hi_base::{DetHashMap, det_map};

use crate::types::{REL_TENSOR_EQUAL, RuleClaim};

/// Supported whole-matrix tensor operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorOp {
    Leaf(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Transpose(usize),
    Scale(usize, usize), // (scalar_id, mat_class)
}

/// Known or symbolic matrix dimensions `(rows, cols)` for cost-guided extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MatShape {
    pub rows: Option<u64>,
    pub cols: Option<u64>,
}

/// Tensor e-graph saturating matrix-ring identities and emitting `tensor-equal` claims.
pub struct TensorGraph {
    nodes: Vec<TensorOp>,
    parent: Vec<usize>,
    hashcons: DetHashMap<TensorOp, usize>,
    shapes: DetHashMap<usize, MatShape>,
    budget: usize,
    pub rewrites: usize,
    pub fusions: usize,
    pub saturated: bool,
    pub budget_hit: bool,
}

impl TensorGraph {
    pub fn new(budget: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(64),
            parent: Vec::with_capacity(64),
            hashcons: det_map(),
            shapes: det_map(),
            budget: budget.max(64),
            rewrites: 0,
            fusions: 0,
            saturated: false,
            budget_hit: false,
        }
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    pub fn find_const(&self, mut x: usize) -> usize {
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

    fn canonicalize(&mut self, op: TensorOp) -> TensorOp {
        match op {
            TensorOp::Leaf(i) => TensorOp::Leaf(i),
            TensorOp::Add(a, b) => {
                let (ra, rb) = (self.find(a), self.find(b));
                if ra <= rb {
                    TensorOp::Add(ra, rb)
                } else {
                    TensorOp::Add(rb, ra)
                }
            }
            TensorOp::Sub(a, b) => TensorOp::Sub(self.find(a), self.find(b)),
            TensorOp::Mul(a, b) => TensorOp::Mul(self.find(a), self.find(b)),
            TensorOp::Transpose(a) => TensorOp::Transpose(self.find(a)),
            TensorOp::Scale(s, a) => TensorOp::Scale(s, self.find(a)),
        }
    }

    pub fn add(&mut self, op: TensorOp, shape: MatShape) -> Option<usize> {
        let canon = self.canonicalize(op);
        if let Some(&id) = self.hashcons.get(&canon) {
            return Some(id);
        }
        if self.nodes.len() >= self.budget {
            self.budget_hit = true;
            return None;
        }
        let id = self.nodes.len();
        self.nodes.push(canon);
        self.parent.push(id);
        self.hashcons.insert(canon, id);
        if shape.rows.is_some() || shape.cols.is_some() {
            self.shapes.insert(id, shape);
        }
        Some(id)
    }

    fn shape_of(&mut self, c: usize) -> MatShape {
        let r = self.find(c);
        self.shapes.get(&r).copied().unwrap_or_default()
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop] = keep;
        if let Some(&s) = self.shapes.get(&drop) {
            self.shapes.entry(keep).or_insert(s);
        }
        self.rewrites += 1;
        true
    }

    fn rebuild(&mut self) -> bool {
        let mut any = false;
        loop {
            let mut merged = false;
            self.hashcons.clear();
            for id in 0..self.nodes.len() {
                let c = self.canonicalize(self.nodes[id]);
                self.nodes[id] = c;
                if let Some(&ex) = self.hashcons.get(&c) {
                    if self.union(id, ex) {
                        merged = true;
                        any = true;
                    }
                } else {
                    self.hashcons.insert(c, id);
                }
            }
            if !merged {
                break;
            }
        }
        any
    }

    /// Saturates matrix-ring identities up to fixpoint or node budget.
    pub fn saturate(&mut self) {
        for _ in 0..16 {
            let n = self.nodes.len();
            let mut pending: Vec<(usize, usize)> = Vec::new();
            for i in 0..n {
                if self.budget_hit {
                    break;
                }
                match self.nodes[i] {
                    // T(T(a)) = a; T(a ± b) = Ta ± Tb; T(ka) = kTa; T(ab) = Tb*Ta
                    TensorOp::Transpose(a) => {
                        let a_cls = self.find(a);
                        let members: Vec<usize> = (0..n)
                            .filter(|&j| self.find(j) == a_cls)
                            .collect();
                        for m in members {
                            match self.nodes[m] {
                                TensorOp::Transpose(x) => {
                                    pending.push((i, x));
                                }
                                TensorOp::Add(x, y) => {
                                    let sx = self.shape_of(x);
                                    let sy = self.shape_of(y);
                                    let tx_s = MatShape { rows: sx.cols, cols: sx.rows };
                                    let ty_s = MatShape { rows: sy.cols, cols: sy.rows };
                                    if let (Some(tx), Some(ty)) = (
                                        self.add(TensorOp::Transpose(x), tx_s),
                                        self.add(TensorOp::Transpose(y), ty_s),
                                    ) && let Some(sum) = self.add(TensorOp::Add(tx, ty), tx_s)
                                    {
                                        pending.push((i, sum));
                                    }
                                }
                                TensorOp::Sub(x, y) => {
                                    let sx = self.shape_of(x);
                                    let tx_s = MatShape { rows: sx.cols, cols: sx.rows };
                                    if let (Some(tx), Some(ty)) = (
                                        self.add(TensorOp::Transpose(x), tx_s),
                                        self.add(TensorOp::Transpose(y), tx_s),
                                    ) && let Some(diff) = self.add(TensorOp::Sub(tx, ty), tx_s)
                                    {
                                        pending.push((i, diff));
                                    }
                                }
                                TensorOp::Scale(k, x) => {
                                    let sx = self.shape_of(x);
                                    let tx_s = MatShape { rows: sx.cols, cols: sx.rows };
                                    if let Some(tx) = self.add(TensorOp::Transpose(x), tx_s)
                                        && let Some(sc) = self.add(TensorOp::Scale(k, tx), tx_s)
                                    {
                                        pending.push((i, sc));
                                    }
                                }
                                TensorOp::Mul(x, y) => {
                                    let sx = self.shape_of(x);
                                    let sy = self.shape_of(y);
                                    let tx_s = MatShape { rows: sx.cols, cols: sx.rows };
                                    let ty_s = MatShape { rows: sy.cols, cols: sy.rows };
                                    let out_s = MatShape { rows: sy.cols, cols: sx.rows };
                                    if let (Some(ty), Some(tx)) = (
                                        self.add(TensorOp::Transpose(y), ty_s),
                                        self.add(TensorOp::Transpose(x), tx_s),
                                    ) && let Some(prod) = self.add(TensorOp::Mul(ty, tx), out_s)
                                    {
                                        pending.push((i, prod));
                                    }
                                }
                                TensorOp::Leaf(_) => {}
                            }
                        }
                    }
                    // Associativity `(ab)c = a(bc)` and scale pullout `(ka)b = k(ab)`
                    TensorOp::Mul(a, b) => {
                        let a_cls = self.find(a);
                        let b_cls = self.find(b);
                        let sa = self.shape_of(a_cls);
                        let sb = self.shape_of(b_cls);
                        let out_s = MatShape { rows: sa.rows, cols: sb.cols };
                        for j in 0..n {
                            if self.find(j) == a_cls {
                                match self.nodes[j] {
                                    TensorOp::Mul(x, y) => {
                                        let sy = self.shape_of(y);
                                        let yb_s = MatShape { rows: sy.rows, cols: sb.cols };
                                        if let Some(yb) = self.add(TensorOp::Mul(y, b), yb_s)
                                            && let Some(r) = self.add(TensorOp::Mul(x, yb), out_s)
                                        {
                                            pending.push((i, r));
                                        }
                                    }
                                    TensorOp::Scale(k, x) => {
                                        if let Some(xb) = self.add(TensorOp::Mul(x, b), out_s)
                                            && let Some(r) = self.add(TensorOp::Scale(k, xb), out_s)
                                        {
                                            pending.push((i, r));
                                        }
                                    }
                                    _ => {}
                                }
                            } else if self.find(j) == b_cls {
                                match self.nodes[j] {
                                    TensorOp::Mul(y, z) => {
                                        let sy = self.shape_of(y);
                                        let ay_s = MatShape { rows: sa.rows, cols: sy.cols };
                                        if let Some(ay) = self.add(TensorOp::Mul(a, y), ay_s)
                                            && let Some(r) = self.add(TensorOp::Mul(ay, z), out_s)
                                        {
                                            pending.push((i, r));
                                        }
                                    }
                                    TensorOp::Scale(k, y) => {
                                        if let Some(ay) = self.add(TensorOp::Mul(a, y), out_s)
                                            && let Some(r) = self.add(TensorOp::Scale(k, ay), out_s)
                                        {
                                            pending.push((i, r));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    // Left/right distributivity: `ab + ac = a(b + c)`, `ac + bc = (a + b)c`
                    TensorOp::Add(a, b) => {
                        let a_cls = self.find(a);
                        let b_cls = self.find(b);
                        let out_s = self.shape_of(i);
                        for j in 0..n {
                            if self.find(j) != a_cls {
                                continue;
                            }
                            let TensorOp::Mul(x1, y1) = self.nodes[j] else {
                                continue;
                            };
                            for k in 0..n {
                                if self.find(k) != b_cls {
                                    continue;
                                }
                                let TensorOp::Mul(x2, y2) = self.nodes[k] else {
                                    continue;
                                };
                                if self.find(x1) == self.find(x2) {
                                    let sy = self.shape_of(y1);
                                    if let Some(ysum) = self.add(TensorOp::Add(y1, y2), sy)
                                        && let Some(r) = self.add(TensorOp::Mul(x1, ysum), out_s)
                                    {
                                        pending.push((i, r));
                                    }
                                }
                                if self.find(y1) == self.find(y2) {
                                    let sx = self.shape_of(x1);
                                    if let Some(xsum) = self.add(TensorOp::Add(x1, x2), sx)
                                        && let Some(r) = self.add(TensorOp::Mul(xsum, y1), out_s)
                                    {
                                        pending.push((i, r));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let mut changed = false;
            for (a, b) in pending {
                if self.union(a, b) {
                    changed = true;
                }
            }
            if self.rebuild() {
                changed = true;
            }
            if !changed {
                self.saturated = true;
                break;
            }
            if self.budget_hit {
                break;
            }
        }
    }

    /// Extracts the minimum-cost equivalent expression node for each e-class using
    /// shape-aware FLOP/elementwise costs (materializing products, fusing elementwise ops).
    pub fn extract_best(&mut self) -> DetHashMap<usize, usize> {
        let n = self.nodes.len();
        let mut best_cost: DetHashMap<usize, u64> = det_map();
        let mut best_node: DetHashMap<usize, usize> = det_map();
        let mut parents: DetHashMap<usize, Vec<usize>> = det_map();
        let mut heap: BinaryHeap<Reverse<(u64, usize, usize)>> = BinaryHeap::new();

        for i in 0..n {
            let cls = self.find(i);
            match self.nodes[i] {
                TensorOp::Leaf(_) => heap.push(Reverse((0, i, cls))),
                TensorOp::Transpose(a) | TensorOp::Scale(_, a) => {
                    parents.entry(self.find(a)).or_default().push(i);
                }
                TensorOp::Add(a, b) | TensorOp::Sub(a, b) | TensorOp::Mul(a, b) => {
                    parents.entry(self.find(a)).or_default().push(i);
                    parents.entry(self.find(b)).or_default().push(i);
                }
            }
        }

        while let Some(Reverse((cost, nid, cls))) = heap.pop() {
            if best_cost.get(&cls).is_some_and(|&c| c <= cost) {
                continue;
            }
            best_cost.insert(cls, cost);
            best_node.insert(cls, nid);
            if let Some(ps) = parents.get(&cls) {
                for &p in ps {
                    let pcls = self.find_const(p);
                    let cand = match self.nodes[p] {
                        TensorOp::Transpose(a) => best_cost
                            .get(&self.find_const(a))
                            .map(|&ca| ca.saturating_add(1)),
                        TensorOp::Scale(_, a) => best_cost
                            .get(&self.find_const(a))
                            .map(|&ca| ca.saturating_add(2)),
                        TensorOp::Add(a, b) | TensorOp::Sub(a, b) => {
                            let ca = best_cost.get(&self.find_const(a));
                            let cb = best_cost.get(&self.find_const(b));
                            ca.zip(cb).map(|(&x, &y)| x.saturating_add(y).saturating_add(4))
                        }
                        TensorOp::Mul(a, b) => {
                            let ra = self.find_const(a);
                            let rb = self.find_const(b);
                            let sa = self.shapes.get(&ra).copied().unwrap_or_default();
                            let sb = self.shapes.get(&rb).copied().unwrap_or_default();
                            let mul_cost = sa
                                .rows
                                .unwrap_or(16)
                                .saturating_mul(sa.cols.or(sb.rows).unwrap_or(16))
                                .saturating_mul(sb.cols.unwrap_or(16));
                            best_cost
                                .get(&ra)
                                .zip(best_cost.get(&rb))
                                .map(|(&x, &y)| x.saturating_add(y).saturating_add(mul_cost))
                        }
                        TensorOp::Leaf(_) => Some(0),
                    };
                    if let Some(c) = cand
                        && best_cost.get(&pcls).is_none_or(|&cur| c < cur)
                    {
                        heap.push(Reverse((c, p, pcls)));
                    }
                }
            }
        }

        best_node
    }

    /// Formats node `nid` into a canonical S-expression string for `"tensor-equal"` claims.
    pub fn format_expr(&self, nid: usize, best: &DetHashMap<usize, usize>, depth: usize) -> String {
        if depth > 16 {
            return format!("n{nid}");
        }
        match self.nodes[nid] {
            TensorOp::Leaf(i) => format!("m{i}"),
            TensorOp::Transpose(a) => {
                let ca = best.get(&self.find_const(a)).copied().unwrap_or(a);
                format!("(T {})", self.format_expr(ca, best, depth + 1))
            }
            TensorOp::Scale(k, a) => {
                let ca = best.get(&self.find_const(a)).copied().unwrap_or(a);
                format!("(* s{k} {})", self.format_expr(ca, best, depth + 1))
            }
            TensorOp::Add(a, b) => {
                let ca = best.get(&self.find_const(a)).copied().unwrap_or(a);
                let cb = best.get(&self.find_const(b)).copied().unwrap_or(b);
                format!(
                    "(+ {} {})",
                    self.format_expr(ca, best, depth + 1),
                    self.format_expr(cb, best, depth + 1)
                )
            }
            TensorOp::Sub(a, b) => {
                let ca = best.get(&self.find_const(a)).copied().unwrap_or(a);
                let cb = best.get(&self.find_const(b)).copied().unwrap_or(b);
                format!(
                    "(- {} {})",
                    self.format_expr(ca, best, depth + 1),
                    self.format_expr(cb, best, depth + 1)
                )
            }
            TensorOp::Mul(a, b) => {
                let ca = best.get(&self.find_const(a)).copied().unwrap_or(a);
                let cb = best.get(&self.find_const(b)).copied().unwrap_or(b);
                format!(
                    "(@ {} {})",
                    self.format_expr(ca, best, depth + 1),
                    self.format_expr(cb, best, depth + 1)
                )
            }
        }
    }

    /// Produces a `"tensor-equal"` [`RuleClaim`] recording equivalence of `orig_root` and `chosen_root`.
    pub fn claim(&self, orig_root: usize, chosen_root: usize, best: &DetHashMap<usize, usize>) -> RuleClaim {
        let lhs = self.format_expr(orig_root, best, 0);
        let rhs = self.format_expr(chosen_root, best, 0);
        let payload = format!("{lhs} = {rhs}").into_bytes();
        RuleClaim::new(REL_TENSOR_EQUAL, payload)
    }

    /// Returns the extracted [`TensorOp`] of node `id`.
    pub fn node(&self, id: usize) -> TensorOp {
        self.nodes[id]
    }
}
