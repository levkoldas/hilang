//! Call summary rules (`call`, `callv`, `callr`): memory-aliasing checks,
//! total calls, forwarding `callr` across worlds/gammas/etas/mus, and `eta_call`.

use hi_base::SmallVec;

use crate::address::WordAddr;
use crate::graph::{SYM_W, VgOp, memory_neutral};
use crate::loops::Variance;
use crate::prover::{PNode, Prover};

/// Reports whether `e` is a summarized `call` effect (bit 63 of `imm` set).
#[inline]
pub(crate) fn summarized(e: &PNode) -> bool {
    e.op == VgOp::Call && (e.imm >> 63) != 0 && e.kids.len() >= 5
}

/// Bitmask of arguments whose blocks summarized call `e` may write.
#[inline]
pub(crate) fn call_writes(e: &PNode) -> u64 {
    e.imm & !((1u64 << 63) | (1u64 << 62))
}

/// Reports whether `e` is a summarized total call that writes no block it did
/// not allocate.
#[inline]
pub(crate) fn total_call(e: &PNode) -> bool {
    summarized(e) && (e.imm & (1u64 << 62)) != 0 && call_writes(e) == 0
}

/// Reports whether `e` leaves every word of memory unchanged when it returns.
#[inline]
pub(crate) fn keeps_memory(e: &PNode) -> bool {
    let arity = if e.op == VgOp::Vector { 5 } else { 3 };
    (memory_neutral(e.op, e.imm, e.text) && e.kids.len() >= arity)
        || (summarized(e) && call_writes(e) == 0)
}

impl Prover {
    /// Reports whether a load of word `la` reads the same after call `e` as before it.
    pub(crate) fn passes_call(&mut self, la: WordAddr, e: &PNode) -> bool {
        if !summarized(e) {
            return false;
        }
        let mut w = call_writes(e);
        let kids = e.kids.clone();
        while w != 0 {
            let j = 5 + w.trailing_zeros() as usize;
            w &= w - 1;
            if j >= kids.len() || !self.distinct_blocks(la.base, self.find(kids[j])) {
                return false;
            }
        }
        true
    }

    /// Rewrites `callr(w, args...)` over memory-preserving effects, sealed
    /// stores, world gammas, world etas, and world mus.
    pub(crate) fn forward_read(&mut self, id: u32, variance: &mut Variance) -> bool {
        let (k, text) = {
            let nd = &self.nodes[id as usize];
            if nd.kids.is_empty() {
                return false;
            }
            (nd.kids.clone(), nd.text)
        };
        let with_world = |this: &mut Self, w: u32| -> Option<u32> {
            let mut kids: SmallVec<[u32; 8]> = SmallVec::from_slice(&k);
            kids[0] = w;
            this.add_node(VgOp::CallR, 0, text, &kids)
        };

        // Pass memory-preserving effects or stores into sealed blocks.
        let mut found_w0: Option<u32> = None;
        let mut link = self.classes.first(self.find(k[0]));
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.next[m as usize];
            let mn = &self.nodes[m as usize];
            if mn.op == VgOp::Proj && mn.imm == 1 && mn.kids.len() == 1 {
                let e_id = mn.kids[0];
                let e = &self.nodes[e_id as usize];
                if keeps_memory(e) {
                    found_w0 = Some(e.kids[0]);
                    break;
                }
                if e.op == VgOp::Store && e.kids.len() >= 4 {
                    let base = e.kids[1];
                    let w0 = e.kids[0];
                    if self.sealed_block(base) {
                        found_w0 = Some(w0);
                        break;
                    }
                }
            }
            link = next_link;
        }
        if let Some(w0) = found_w0 {
            return with_world(self, w0).is_some_and(|r| self.union(id, r));
        }

        // Distribute over world gamma.
        if let Some(g) = self.member_with(
            k[0],
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Gamma && nd.is_world() && nd.kids.len() == 3
            },
            |m| m,
        ) {
            let (gk0, gk1, gk2) = {
                let gk = &self.nodes[g as usize].kids;
                (gk[0], gk[1], gk[2])
            };
            let (Some(x), Some(y)) = (with_world(self, gk1), with_world(self, gk2)) else {
                return false;
            };
            return self
                .add_node(VgOp::Gamma, 0, None, &[gk0, x, y])
                .is_some_and(|r| self.union(id, r));
        }

        // Distribute over world eta when args are loop-invariant.
        if let Some(e) = self.member_with(
            k[0],
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Eta && nd.is_world() && nd.kids.len() == 2
            },
            |m| m,
        ) {
            let (d, ek0, ek1) = {
                let nd = &self.nodes[e as usize];
                (nd.imm, nd.kids[0], nd.kids[1])
            };
            if k[1..].iter().any(|&a| variance.is_variant(&self.nodes, d, a)) {
                return false;
            }
            let Some(inner) = with_world(self, ek1) else {
                return false;
            };
            return self
                .add_node(VgOp::Eta, d, None, &[ek0, inner])
                .is_some_and(|r| self.union(id, r));
        }

        // Distribute over world mu when args are loop-invariant.
        let Some(mu) = self.member_with(
            k[0],
            |m| {
                let nd = &self.nodes[m as usize];
                nd.op == VgOp::Mu && nd.is_world() && nd.kids.len() == 2
            },
            |m| m,
        ) else {
            return false;
        };
        let (d, mk0, mk1) = {
            let nd = &self.nodes[mu as usize];
            (nd.imm, nd.kids[0], nd.kids[1])
        };
        if k[1..].iter().any(|&a| variance.is_variant(&self.nodes, d, a)) {
            return false;
        }
        let (Some(first), Some(next)) = (with_world(self, mk0), with_world(self, mk1)) else {
            return false;
        };
        self.add_node(VgOp::Mu, d, None, &[first, next])
            .is_some_and(|r| self.union(id, r))
    }

    /// Rewrites `eta(d; c, callv(args...))` into `callv(eta(d; c, a)...)` and
    /// `eta(d; c, callr(w, args...))` into `callr(eta_w(d; c, w), eta(d; c, a)...)`.
    pub(crate) fn eta_call(&mut self, id: u32, d: u64, c: u32, v: u32) -> bool {
        let mv = self.op_member(v, VgOp::CallV, None, |_| true);
        let mr = self.op_member(v, VgOp::CallR, None, |nd| !nd.kids.is_empty());
        let m = match (mv, mr) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return false,
        };
        let (op, text, mut kids) = {
            let nd = &self.nodes[m as usize];
            (nd.op, nd.text, nd.kids.clone())
        };
        for (j, slot) in kids.iter_mut().enumerate() {
            let w = if op == VgOp::CallR && j == 0 {
                Some(*SYM_W)
            } else {
                None
            };
            let Some(e) = self.add_node(VgOp::Eta, d, w, &[c, *slot]) else {
                return false;
            };
            *slot = e;
        }
        self.add_node(op, 0, text, &kids)
            .is_some_and(|r| self.union(id, r))
    }
}
