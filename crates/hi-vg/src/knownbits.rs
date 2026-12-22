//! Known leading zeros mask absorption, equal-arms gamma simplification,
//! XOR constant cancellation, shift count masking, and bitmask distribution.

use hi_base::{DetHashMap, det_map};
use hi_bv::eval_op;

use crate::graph::VgOp;
use crate::prover::Prover;

impl Prover {
    /// Known leading zeros of class `x`, memoized by class root for one round.
    fn leading_zeros(&self, x: u32, memo: &mut DetHashMap<u32, i8>) -> u32 {
        let r = self.find(x);
        if let Some(&z) = memo.get(&r) {
            return z.max(0) as u32;
        }
        if let Some(v) = self.konst.at(r) {
            return v.leading_zeros();
        }
        memo.insert(r, -1); // cycle guard
        let mut best = 0u32;
        let mut link = self.classes.first(r);
        while link != 0 && best < 64 {
            let m = link - 1;
            let nd = &self.nodes[m as usize];
            let k = &nd.kids;
            let z = match (nd.op, k.len()) {
                (VgOp::Const, _) => nd.imm.leading_zeros(),
                (VgOp::And, 2) => {
                    self.leading_zeros(k[0], memo).max(self.leading_zeros(k[1], memo))
                }
                (VgOp::Or | VgOp::Xor, 2) => {
                    self.leading_zeros(k[0], memo).min(self.leading_zeros(k[1], memo))
                }
                (VgOp::Add, 2) => self
                    .leading_zeros(k[0], memo)
                    .min(self.leading_zeros(k[1], memo))
                    .saturating_sub(1),
                (VgOp::Mul, 2) => (self.leading_zeros(k[0], memo) + self.leading_zeros(k[1], memo))
                    .saturating_sub(64),
                (VgOp::Sar | VgOp::Shl, 2) => {
                    if let Some(s) = self.konst.at(self.find(k[1])) {
                        let za = self.leading_zeros(k[0], memo);
                        let amt = (s & 63) as u32;
                        if nd.op == VgOp::Shl {
                            za.saturating_sub(amt)
                        } else if za > 0 {
                            (za + amt).min(64)
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                (
                    VgOp::SetEq
                    | VgOp::SetNe
                    | VgOp::SetLt
                    | VgOp::SetLe
                    | VgOp::SetGt
                    | VgOp::SetGe,
                    2,
                ) => 63,
                (VgOp::LoadB, _) => 56,
                (VgOp::Popcnt | VgOp::Clz | VgOp::Ctz, _) => 57,
                _ => 0,
            };
            best = best.max(z);
            link = self.classes.next[m as usize];
        }
        memo.insert(r, best as i8);
        best
    }

    /// Unions `and(y, 2^j - 1)` with `y` when `y`'s known leading zeros cover
    /// the bits cleared by the mask.
    pub(crate) fn known_bits(&mut self, n: u32) -> bool {
        let mut memo: DetHashMap<u32, i8> = det_map();
        let mut changed = false;
        for i in 0..n {
            let (k0, k1) = {
                let nd = &self.nodes[i as usize];
                if nd.op != VgOp::And || nd.kids.len() != 2 {
                    continue;
                }
                (nd.kids[0], nd.kids[1])
            };
            for (km, y) in [(k0, k1), (k1, k0)] {
                let Some(m) = self.konst.at(self.find(km)) else {
                    continue;
                };
                if m == 0 || (m & m.wrapping_add(1)) != 0 {
                    continue;
                }
                if self.leading_zeros(y, &mut memo) >= m.leading_zeros() {
                    changed = self.union(i, y) || changed;
                }
                break;
            }
        }
        changed
    }

    fn const_at(&self, f: u32, x: u32, k: u64, depth: usize) -> Option<u64> {
        let r = self.find(f);
        if r == self.find(x) {
            return Some(k);
        }
        if let Some(v) = self.konst.at(r) {
            return Some(v);
        }
        let nd = &self.nodes[f as usize];
        if depth == 0
            || !nd.op.is_pure_node(nd.kids.len())
            || nd.kids.is_empty()
            || nd.kids.len() > 2
        {
            return None;
        }
        let a = self.const_at(nd.kids[0], x, k, depth - 1)?;
        let b = if nd.kids.len() == 2 {
            self.const_at(nd.kids[1], x, k, depth - 1)?
        } else {
            0
        };
        eval_op(nd.op.as_str(), a, b)
    }

    /// Rewrites `gamma(x == k, t, f)` to `f` when `f` evaluates to constant `t` at `x = k`.
    pub(crate) fn equal_arms(&mut self, n: u32) -> bool {
        let mut changed = false;
        for i in 0..n {
            let (c_id, t_id, f_id) = {
                let nd = &self.nodes[i as usize];
                if nd.op != VgOp::Gamma || nd.text.is_some() || nd.kids.len() != 3 {
                    continue;
                }
                (nd.kids[0], nd.kids[1], nd.kids[2])
            };
            let (ck0, ck1) = {
                let c = &self.nodes[c_id as usize];
                if c.op != VgOp::SetEq || c.kids.len() != 2 {
                    continue;
                }
                (c.kids[0], c.kids[1])
            };
            let Some(t) = self.konst.at(self.find(t_id)) else {
                continue;
            };
            for (x_node, k_node) in [(ck0, ck1), (ck1, ck0)] {
                let Some(k) = self.konst.at(self.find(k_node)) else {
                    continue;
                };
                if self.const_at(f_id, x_node, k, 8) == Some(t) {
                    changed = self.union(i, f_id) || changed;
                }
                break;
            }
        }
        changed
    }

    /// Unions `(a ^ c) ^ c` with `a` for constant `c`.
    pub(crate) fn xor_cancel(&mut self, n: u32) -> bool {
        let mut changed = false;
        let const_side = |p: &Prover, id: u32| -> Option<(u32, u64)> {
            let nd = &p.nodes[id as usize];
            if nd.op != VgOp::Xor || nd.kids.len() != 2 {
                return None;
            }
            if let Some(v) = p.konst.at(p.find(nd.kids[0])) {
                return Some((nd.kids[1], v));
            }
            if let Some(v) = p.konst.at(p.find(nd.kids[1])) {
                return Some((nd.kids[0], v));
            }
            None
        };
        for i in 0..n {
            let Some((y, c)) = const_side(self, i) else {
                continue;
            };
            let mut found = None;
            let mut link = self.classes.first(self.find(y));
            while link != 0 {
                let m = link - 1;
                if let Some((a, c2)) = const_side(self, m)
                    && c2 == c
                {
                    found = Some(a);
                    break;
                }
                link = self.classes.next[m as usize];
            }
            if let Some(a) = found {
                changed = self.union(i, a) || changed;
            }
        }
        changed
    }

    /// Unions `shl/sar(x, c)` with `shl/sar(x, c & 63)` for non-constant `c`.
    pub(crate) fn shift_counts(&mut self, n: u32) -> bool {
        let mut changed = false;
        for i in 0..n {
            let (op, k0, c) = {
                let nd = &self.nodes[i as usize];
                if !matches!(nd.op, VgOp::Shl | VgOp::Sar) || nd.kids.len() != 2 {
                    continue;
                }
                (nd.op, nd.kids[0], nd.kids[1])
            };
            if self.konst.at(self.find(c)).is_some() {
                continue;
            }
            {
                let m = &self.nodes[c as usize];
                if m.op == VgOp::And
                    && m.kids.len() == 2
                    && self.konst.at(self.find(m.kids[1])) == Some(63)
                {
                    continue;
                }
            }
            let Some(k63) = self.add_const(63) else {
                return changed;
            };
            let Some(masked) = self.add_node(VgOp::And, 0, None, &[c, k63]) else {
                return changed;
            };
            let Some(s) = self.add_node(op, 0, None, &[k0, masked]) else {
                return changed;
            };
            changed = self.union(i, s) || changed;
        }
        changed
    }

    /// Pushes constant bitmasks `and(x, m)` into `or`/`xor`/`and`, and folds
    /// bitwise identity/absorbing laws (`x & 0 = 0`, `x & -1 = x`, `x | 0 = x`,
    /// `x ^ 0 = x`, `x | -1 = -1`).
    pub(crate) fn masks(&mut self, n: u32) -> bool {
        let mut changed = false;
        for i in 0..n {
            let (op, k0, k1) = {
                let nd = &self.nodes[i as usize];
                if !matches!(nd.op, VgOp::And | VgOp::Or | VgOp::Xor) || nd.kids.len() != 2 {
                    continue;
                }
                (nd.op, nd.kids[0], nd.kids[1])
            };
            let (x, m, mask) = if let Some(v) = self.konst.at(self.find(k0)) {
                (k1, v, k0)
            } else if let Some(v) = self.konst.at(self.find(k1)) {
                (k0, v, k1)
            } else {
                continue;
            };

            if (op != VgOp::And && m == 0) || (op == VgOp::And && m == u64::MAX) {
                changed = self.union(i, x) || changed;
                continue;
            }
            if (op == VgOp::And && m == 0) || (op == VgOp::Or && m == u64::MAX) {
                if let Some(c) = self.add_const(m) {
                    changed = self.union(i, c) || changed;
                }
                continue;
            }
            if op != VgOp::And {
                continue;
            }

            let mut link = self.classes.first(self.find(x));
            while link != 0 {
                let mid = link - 1;
                let next_link = self.classes.next[mid as usize];
                let (mop, mk0, mk1) = {
                    let mn = &self.nodes[mid as usize];
                    if mn.kids.len() != 2 {
                        link = next_link;
                        continue;
                    }
                    (mn.op, mn.kids[0], mn.kids[1])
                };
                match mop {
                    VgOp::Or | VgOp::Xor => {
                        let Some(a) = self.add_node(VgOp::And, 0, None, &[mk0, mask]) else {
                            return changed;
                        };
                        let Some(b) = self.add_node(VgOp::And, 0, None, &[mk1, mask]) else {
                            return changed;
                        };
                        let Some(r) = self.add_node(mop, 0, None, &[a, b]) else {
                            return changed;
                        };
                        changed = self.union(i, r) || changed;
                        break;
                    }
                    VgOp::And => {
                        let (a, c) = if let Some(cv) = self.konst.at(self.find(mk1)) {
                            (mk0, cv)
                        } else if let Some(cv) = self.konst.at(self.find(mk0)) {
                            (mk1, cv)
                        } else {
                            link = next_link;
                            continue;
                        };
                        let r = if (c & m) == c {
                            mid
                        } else {
                            let Some(cm) = self.add_const(c & m) else {
                                return changed;
                            };
                            let Some(res) = self.add_node(VgOp::And, 0, None, &[a, cm]) else {
                                return changed;
                            };
                            res
                        };
                        changed = self.union(i, r) || changed;
                        break;
                    }
                    _ => {}
                }
                link = next_link;
            }
        }
        changed
    }
}
