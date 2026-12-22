//! Word and byte memory-address normalization (`canonical_word`, `scaled_word`,
//! `indexed_word`, `canonical_byte`, `word_address`, `same_word`, `pointer_free`).

use hi_base::SmallVec;

use crate::graph::VgOp;
use crate::prover::Prover;
use crate::table::next_stamp;

/// Normalized word address `base + 8 * (index + off)`.
/// `index == None` represents a purely constant index `off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordAddr {
    pub base: u32,
    pub index: Option<u32>,
    pub off: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordCmp {
    Unknown,
    Equal,
    Distinct,
}

impl Prover {
    /// Normalizes `b + 8 * i`: constant multiples of 8 added to `b` move into
    /// the index offset.
    pub(crate) fn word_address(&mut self, b: u32, i: u32) -> WordAddr {
        let mut a = WordAddr {
            base: self.find(b),
            index: Some(self.find(i)),
            off: 0,
        };
        if let Some(v) = self.const_of(i) {
            a.index = None;
            a.off = v;
        }
        let mut seen: SmallVec<[u32; 8]> = SmallVec::new();
        seen.push(a.base);
        while let Some((next, c)) = self.displacement(a.base) {
            let root = self.find(next);
            if seen.contains(&root) {
                break;
            }
            seen.push(root);
            a.base = root;
            a.off = a.off.wrapping_add(((c as i64) >> 3) as u64);
        }
        a
    }

    fn displacement(&mut self, root: u32) -> Option<(u32, u64)> {
        if let Some((x, c)) = self.displaced.get(root, self.unions) {
            return if x > 0 { Some(((x - 1) as u32, c)) } else { None };
        }
        let mut found: Option<(u32, u64)> = None;
        let mut link = self.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let nd = &self.nodes[m as usize];
            if nd.op == VgOp::Add && nd.kids.len() == 2 {
                let k0 = nd.kids[0];
                let k1 = nd.kids[1];
                if let Some(v) = self.const_of(k0)
                    && v.is_multiple_of(8)
                {
                    found = Some((k1, v));
                    break;
                }
                if let Some(v) = self.const_of(k1)
                    && v.is_multiple_of(8)
                {
                    found = Some((k0, v));
                    break;
                }
            }
            link = self.classes.next[m as usize];
        }
        let (x, c) = match found {
            Some((next, c)) => ((next as i32) + 1, c),
            None => (-1, 0),
        };
        self.displaced.put(root, self.unions, x, c);
        found
    }

    /// Decides whether two word addresses over one base name the same word.
    #[inline]
    pub(crate) fn same_word(&self, x: WordAddr, y: WordAddr) -> WordCmp {
        if x.base != y.base || x.index != y.index {
            return WordCmp::Unknown;
        }
        if x.off.wrapping_sub(y.off).wrapping_shl(3) == 0 {
            WordCmp::Equal
        } else {
            WordCmp::Distinct
        }
    }

    /// Rewrites `load` or `store` `id` to its canonical `(base, index)` split.
    pub(crate) fn canonical_word(&mut self, id: u32) -> bool {
        let (k1, k2) = {
            let nd = &self.nodes[id as usize];
            (nd.kids[1], nd.kids[2])
        };
        let a = self.word_address(k1, k2);
        if a.base == self.find(k1) {
            return false;
        }
        let index = match (a.index, a.off) {
            (None, off) => {
                let Some(c) = self.add_const(off) else {
                    return false;
                };
                c
            }
            (Some(idx), 0) => idx,
            (Some(idx), off) => {
                let Some(c) = self.add_const(off) else {
                    return false;
                };
                let Some(sum) = self.add_node(VgOp::Add, 0, None, &[idx, c]) else {
                    return false;
                };
                sum
            }
        };
        self.rewrite_address(id, a.base, index)
    }

    /// Rewrites `loadb` or `storeb` `id` from `(b, i)` to `(b + i, 0)`.
    pub(crate) fn canonical_byte(&mut self, id: u32) -> bool {
        let (k1, k2) = {
            let nd = &self.nodes[id as usize];
            (nd.kids[1], nd.kids[2])
        };
        if self.const_of(k2) == Some(0) {
            return false;
        }
        let Some(sum) = self.add_node(VgOp::Add, 0, None, &[k1, k2]) else {
            return false;
        };
        let Some(zero) = self.add_const(0) else {
            return false;
        };
        self.rewrite_address(id, sum, zero)
    }

    pub(crate) fn rewrite_address(&mut self, id: u32, base: u32, index: u32) -> bool {
        let (op, imm, text, mut kids) = {
            let nd = &self.nodes[id as usize];
            (nd.op, nd.imm, nd.text, nd.kids.clone())
        };
        kids[1] = base;
        kids[2] = index;
        self.add_node(op, imm, text, &kids)
            .is_some_and(|n| self.union(id, n))
    }

    /// Rewrites `load`/`store` whose base is `x + 8*z` with pointer-free `z`
    /// into base `x` and index `z + i`.
    pub(crate) fn scaled_word(&mut self, id: u32) -> bool {
        let (k1, k2) = {
            let nd = &self.nodes[id as usize];
            (nd.kids[1], nd.kids[2])
        };
        let Some((x, z)) = self.scaled_base(k1) else {
            return false;
        };
        let index = if self.const_of(k2) == Some(0) {
            z
        } else {
            let Some(sum) = self.add_node(VgOp::Add, 0, None, &[z, k2]) else {
                return false;
            };
            sum
        };
        self.rewrite_address(id, x, index)
    }

    fn scaled_base(&mut self, b: u32) -> Option<(u32, u32)> {
        let root = self.find(b);
        if let Some((v, aux)) = self.scaled_bases.get(root, self.unions) {
            return if v > 0 {
                Some(((v - 1) as u32, aux as u32))
            } else {
                None
            };
        }
        let mut found: Option<(u32, u32)> = None;
        let mut link = self.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let next_link = self.classes.next[m as usize];
            if self.nodes[m as usize].op == VgOp::Add && self.nodes[m as usize].kids.len() == 2 {
                let k0 = self.nodes[m as usize].kids[0];
                let k1 = self.nodes[m as usize].kids[1];
                for (side_x, side_scaled) in [(k0, k1), (k1, k0)] {
                    if let Some(s) = self.scaled(side_scaled)
                        && self.pointer_free(s)
                    {
                        found = Some((side_x, s));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            link = next_link;
        }
        let (v, aux) = match found {
            Some((x, z)) => ((x as i32) + 1, z as u64),
            None => (-1, 0),
        };
        self.scaled_bases.put(root, self.unions, v, aux);
        found
    }

    fn scaled(&mut self, y: u32) -> Option<u32> {
        let root = self.find(y);
        if let Some((z, _)) = self.scaled_of.get(root, self.unions) {
            return if z > 0 { Some((z - 1) as u32) } else { None };
        }
        let found = self.member_with(
            root,
            |m| {
                let nd = &self.nodes[m as usize];
                if nd.kids.len() != 2 {
                    return false;
                }
                if let Some(c) = self.const_of(nd.kids[1]) {
                    (nd.op == VgOp::Mul && c == 8) || (nd.op == VgOp::Shl && c == 3)
                } else {
                    false
                }
            },
            |m| self.nodes[m as usize].kids[0],
        );
        let v = match found {
            Some(z) => (z as i32) + 1,
            None => -1,
        };
        self.scaled_of.put(root, self.unions, v, 0);
        found
    }

    /// Reports whether node `x` computes its value from constants alone
    /// through pure operations and non-world `gamma`/`mu`/`eta`.
    fn pointer_free(&mut self, x: u32) -> bool {
        if self.reach_mark.len() < self.nodes.len() {
            self.reach_mark.resize(self.nodes.len(), 0);
        }
        next_stamp(&mut self.reach_stamp, &mut self.reach_mark);
        let stamp = self.reach_stamp;
        self.reach_stack.clear();
        self.reach_stack.push(x);
        while let Some(cur) = self.reach_stack.pop() {
            let cu = cur as usize;
            if self.reach_mark[cu] == stamp {
                continue;
            }
            self.reach_mark[cu] = stamp;
            let nd = &self.nodes[cu];
            let ok = nd.op == VgOp::Const
                || nd.op.is_pure_node(nd.kids.len())
                || (matches!(nd.op, VgOp::Mu | VgOp::Eta | VgOp::Gamma) && !nd.is_world());
            if !ok {
                self.reach_stack.clear();
                return false;
            }
            self.reach_stack.extend_from_slice(&nd.kids);
        }
        true
    }

    /// Rewrites `load`/`store` at `(x, i)` (variable `i`) into `(x + 8*i, 0)`
    /// when the graph already holds that sum `x + 8*i`.
    pub(crate) fn indexed_word(&mut self, id: u32, n: u32) -> bool {
        let (k1, k2) = {
            let nd = &self.nodes[id as usize];
            (nd.kids[1], nd.kids[2])
        };
        if self.const_of(k2).is_some() {
            return false;
        }
        if !self.word_sums_ok {
            self.word_sums_ok = true;
            self.word_sums.clear();
            for m in 0..n {
                if self.nodes[m as usize].op != VgOp::Add || self.nodes[m as usize].kids.len() != 2
                {
                    continue;
                }
                let a = self.nodes[m as usize].kids[0];
                let b = self.nodes[m as usize].kids[1];
                for (side_x, side_scaled) in [(a, b), (b, a)] {
                    if let Some(z) = self.scaled(side_scaled) {
                        let key = (self.find(side_x), self.find(z));
                        self.word_sums.entry(key).or_insert(m);
                    }
                }
            }
        }
        let key = (self.find(k1), self.find(k2));
        let Some(&sum) = self.word_sums.get(&key) else {
            return false;
        };
        let Some(zero) = self.add_const(0) else {
            return false;
        };
        self.rewrite_address(id, sum, zero)
    }
}
