//! Ultra-fast flat-arena Complemented-Edge Reduced Ordered BDD (BCDD) engine
//! with interleaved bit ordering (`bit * stride + var_id`), 16-byte nodes,
//! intrusive bucket-chained unique table, 8-way SWAR tag-probed SwissTable
//! `GateMemo` computed caches, thread-local scratch pooling, and 3-stage
//! abstraction-refinement equivalence proving.

use std::cell::RefCell;

use crate::abstract_pass::{abstract_opaque, abstract_shared};
use crate::expr::{BvExprId, Expr, ExprArena, ExprNode, Op, det_map};

/// Default BDD node budget for recorded equivalence claims.
pub const CLAIM_LIMIT: usize = 1 << 21;

/// Number of concrete counterexample witnesses evaluated when an abstracted
/// proof fails before falling back to concrete product BDDs.
const WITNESS_COUNT: usize = 32;

/// Maximum retained node/table capacity in the thread-local scratch pool.
const POOL_RETAIN_CAP: usize = 1 << 18;

/// Maximum BDD node limit supported by 31-bit node indices (`(idx << 1) | neg`).
const MAX_BDD_LIMIT: usize = 1 << 30;

/// Maximum variable ID supported without overflowing `63 * stride + var_id` in `u32`.
const MAX_BDD_VAR_ID: u32 = 1 << 24;

/// Compact 4-byte complemented-edge BDD reference.
///
/// Bit 0 is the complement flag (`r.neg() == BddRef(r.0 ^ 1)`).
/// Bits 1..31 store the node index (`0` is the unique terminal `FALSE`, so
/// `0` = `FALSE`, `1` = `TRUE`, `>= 2` = internal node `idx = r >> 1`).
/// `u32::MAX` is the sentinel `NONE` indicating budget exhaustion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub(crate) struct BddRef(u32);

impl BddRef {
    pub(crate) const FALSE: Self = Self(0);
    pub(crate) const TRUE: Self = Self(1);
    pub(crate) const NONE: Self = Self(u32::MAX);

    #[inline(always)]
    pub(crate) const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline(always)]
    pub(crate) const fn is_terminal(self) -> bool {
        self.0 < 2
    }

    #[inline(always)]
    pub(crate) const fn is_neg(self) -> bool {
        (self.0 & 1) != 0
    }

    #[inline(always)]
    pub(crate) const fn neg(self) -> Self {
        Self(self.0 ^ 1)
    }

    #[inline(always)]
    pub(crate) const fn checked_neg(self) -> Self {
        if self.is_none() {
            Self::NONE
        } else {
            Self(self.0 ^ 1)
        }
    }

    #[inline(always)]
    pub(crate) const fn strip_neg(self) -> Self {
        Self(self.0 & !1)
    }

    #[inline(always)]
    pub(crate) const fn node_idx(self) -> usize {
        (self.0 >> 1) as usize
    }
}

/// 16-byte BCDD node (4 nodes per 64-byte cache line).
///
/// Canonical invariant (Brace, Rudell, Bryant 1990):
/// - `lo != hi`
/// - `hi` is NEVER complemented (`!hi.is_neg()`).
#[derive(Clone, Copy, Debug)]
struct BddNode {
    var: u32,
    lo: BddRef,
    hi: BddRef,
    next: u32,
}

const _: () = assert!(std::mem::size_of::<BddNode>() == 16);

#[derive(Clone, Copy, Debug, Default)]
struct LeafWord {
    value: u64,
    word: u32, // 1-based index into `Bdd::words`; 0 if empty
    kind: u8,
}

#[derive(Clone, Copy, Debug)]
struct GateEntry {
    key: u64,
    result: BddRef,
}

impl Default for GateEntry {
    #[inline]
    fn default() -> Self {
        Self {
            key: 0,
            result: BddRef::FALSE,
        }
    }
}

const GATE_GROUP_SIZE: usize = 8;
const GATE_BYTES: u64 = 0x0101_0101_0101_0101;
const GATE_HIGH: u64 = 0x8080_8080_8080_8080;

#[inline(always)]
fn gate_hash(key: u64) -> u64 {
    let prod = ((key ^ 0x9e37_79b9_7f4a_7c15) as u128) * 0xd6e8_feb8_6659_fd93_u128;
    ((prod >> 64) as u64) ^ (prod as u64)
}

#[inline(always)]
fn hash_triple(var: u32, lo: BddRef, hi: BddRef) -> usize {
    let h = (var as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (lo.0 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (hi.0 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 32)) as usize
}

enum FindResult {
    Hit(usize),
    EmptyGroup(usize),
}

/// 8-way SWAR tag-probed SwissTable computed cache with a 256-entry
/// direct-mapped L1 hot front cache. Retains exact entries including budget
/// failures (`BddRef::NONE`).
struct GateMemo {
    tags: Vec<u64>,
    slots: Vec<GateEntry>,
    used: usize,
    hot: Box<[GateEntry; 256]>,
}

impl GateMemo {
    fn new() -> Self {
        Self {
            tags: Vec::new(),
            slots: Vec::new(),
            used: 0,
            hot: Box::new([GateEntry::default(); 256]),
        }
    }

    fn clear_or_shrink(&mut self) {
        if self.slots.len() > POOL_RETAIN_CAP {
            self.tags = Vec::new();
            self.slots = Vec::new();
            self.hot.fill(GateEntry::default());
            self.used = 0;
        } else if self.used != 0 {
            self.tags.fill(0);
            self.hot.fill(GateEntry::default());
            self.used = 0;
        }
    }

    #[inline(always)]
    fn find(&self, key: u64, hash: u64) -> FindResult {
        let tag = GATE_BYTES.wrapping_mul((hash & 127) | 128);
        let mask = self.tags.len() - 1;
        let mut group = ((hash >> 7) as usize) & mask;
        let mut step = 1usize;
        loop {
            let word = self.tags[group];
            let x = word ^ tag;
            let mut matches = x.wrapping_sub(GATE_BYTES) & !x & GATE_HIGH;
            while matches != 0 {
                let slot = group * GATE_GROUP_SIZE + (matches.trailing_zeros() / 8) as usize;
                if self.slots[slot].key == key {
                    return FindResult::Hit(slot);
                }
                matches &= matches - 1;
            }
            if (word & GATE_HIGH) != GATE_HIGH {
                return FindResult::EmptyGroup(group);
            }
            group = (group + step) & mask;
            step += 1;
        }
    }

    #[inline(always)]
    fn vacant(&self, hash: u64) -> usize {
        let mask = self.tags.len() - 1;
        let mut group = ((hash >> 7) as usize) & mask;
        let mut step = 1usize;
        loop {
            let empty = GATE_HIGH & !self.tags[group];
            if empty != 0 {
                return group * GATE_GROUP_SIZE + (empty.trailing_zeros() / 8) as usize;
            }
            group = (group + step) & mask;
            step += 1;
        }
    }

    #[inline(always)]
    fn store(&mut self, e: GateEntry, hash: u64, slot: usize) {
        let tag_byte = (hash & 127) | 128;
        self.tags[slot / GATE_GROUP_SIZE] |= tag_byte << ((slot % GATE_GROUP_SIZE) * 8);
        self.slots[slot] = e;
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let old_tags = std::mem::take(&mut self.tags);
        let old_slots = std::mem::take(&mut self.slots);
        let new_groups = (old_tags.len() * 2).max(8);
        self.tags = vec![0u64; new_groups];
        self.slots = vec![GateEntry::default(); new_groups * GATE_GROUP_SIZE];
        for (group, &word) in old_tags.iter().enumerate() {
            let mut occupied = word & GATE_HIGH;
            while occupied != 0 {
                let lane = (occupied.trailing_zeros() / 8) as usize;
                let e = old_slots[group * GATE_GROUP_SIZE + lane];
                let h = gate_hash(e.key);
                let slot = self.vacant(h);
                self.store(e, h, slot);
                occupied &= occupied - 1;
            }
        }
    }

    #[inline(always)]
    fn insert(&mut self, key: u64, hash: u64, result: BddRef, group: usize, size: usize) {
        if self.tags.len() == size && self.used < size * (GATE_GROUP_SIZE - 1) {
            let empty = GATE_HIGH & !self.tags[group];
            if empty != 0 {
                let slot = group * GATE_GROUP_SIZE + (empty.trailing_zeros() / 8) as usize;
                self.store(GateEntry { key, result }, hash, slot);
                self.used += 1;
                return;
            }
        }
        self.insert_slow(key, hash, result);
    }

    #[cold]
    #[inline(never)]
    fn insert_slow(&mut self, key: u64, hash: u64, result: BddRef) {
        if self.used >= self.tags.len() * (GATE_GROUP_SIZE - 1) {
            self.grow();
        }
        let slot = self.vacant(hash);
        self.store(GateEntry { key, result }, hash, slot);
        self.used += 1;
    }
}

/// Flat-arena Complemented-Edge Reduced Ordered BDD manager.
pub(crate) struct Bdd {
    nodes: Vec<BddNode>,
    buckets: Vec<u32>,
    literals: Box<[u32; 256]>,
    and_memo: GateMemo,
    xor_memo: GateMemo,
    limit: usize,
    stride: usize,
    words: Vec<[BddRef; 64]>,
    memo: Vec<u32>,
    leaves: [LeafWord; 32],
}

impl Bdd {
    pub(crate) fn new() -> Self {
        let mut d = Self {
            nodes: Vec::with_capacity(256),
            buckets: vec![0u32; 256],
            literals: Box::new([0u32; 256]),
            and_memo: GateMemo::new(),
            xor_memo: GateMemo::new(),
            limit: 1,
            stride: 1,
            words: Vec::new(),
            memo: Vec::new(),
            leaves: [LeafWord::default(); 32],
        };
        d.nodes.push(BddNode {
            var: u32::MAX,
            lo: BddRef::FALSE,
            hi: BddRef::FALSE,
            next: 0,
        });
        d
    }

    pub(crate) fn reset(&mut self, stride: usize, limit: usize) {
        if self.nodes.len() > 1 {
            self.literals.fill(0);
            if self.buckets.len() > POOL_RETAIN_CAP {
                self.buckets = vec![0u32; 256];
            } else {
                self.buckets.fill(0);
            }
        } else if self.buckets.is_empty() {
            self.buckets = vec![0u32; 256];
        }
        self.and_memo.clear_or_shrink();
        self.xor_memo.clear_or_shrink();
        self.nodes.clear();
        self.nodes.push(BddNode {
            var: u32::MAX,
            lo: BddRef::FALSE,
            hi: BddRef::FALSE,
            next: 0,
        });
        self.words.clear();
        self.memo.clear();
        self.leaves.fill(LeafWord::default());
        self.limit = limit.clamp(1, MAX_BDD_LIMIT);
        self.stride = stride.max(1);
    }

    #[inline(always)]
    fn mk(&mut self, var: u32, lo: BddRef, hi: BddRef) -> BddRef {
        if lo == hi {
            return lo;
        }
        if lo.is_none() || hi.is_none() {
            return BddRef::NONE;
        }
        // Canonicalize: `hi` is never complemented.
        let (lo, hi, neg) = if hi.is_neg() {
            (lo.neg(), hi.neg(), 1u32)
        } else {
            (lo, hi, 0u32)
        };

        // Direct O(1) lookup for common variable literals (lo = TRUE, hi = FALSE).
        if lo == BddRef::TRUE && hi == BddRef::FALSE && (var as usize) < self.literals.len() {
            let existing = self.literals[var as usize];
            if existing != 0 {
                return BddRef((existing << 1) | neg);
            }
            let id = self.nodes.len();
            if id >= self.limit {
                return BddRef::NONE;
            }
            self.literals[var as usize] = id as u32;
            self.nodes.push(BddNode {
                var,
                lo,
                hi,
                next: 0,
            });
            return BddRef(((id as u32) << 1) | neg);
        }

        let h = hash_triple(var, lo, hi);
        let mask = self.buckets.len() - 1;
        let mut cur = self.buckets[h & mask];
        while cur != 0 {
            let n = &self.nodes[cur as usize];
            if n.var == var && n.lo == lo && n.hi == hi {
                return BddRef((cur << 1) | neg);
            }
            cur = n.next;
        }

        let id = self.nodes.len();
        if id >= self.limit {
            return BddRef::NONE;
        }
        if id >= self.buckets.len() {
            self.grow_buckets();
        }
        let slot = h & (self.buckets.len() - 1);
        let next = self.buckets[slot];
        self.nodes.push(BddNode { var, lo, hi, next });
        self.buckets[slot] = id as u32;
        BddRef(((id as u32) << 1) | neg)
    }

    #[cold]
    #[inline(never)]
    fn grow_buckets(&mut self) {
        let new_len = (self.buckets.len() * 2).max(256);
        self.buckets = vec![0u32; new_len];
        let mask = new_len - 1;
        let lit_len = self.literals.len();
        for id in 1..self.nodes.len() {
            let n = self.nodes[id];
            // Fast-path variable literals live exclusively in `self.literals`.
            if n.lo == BddRef::TRUE && n.hi == BddRef::FALSE && (n.var as usize) < lit_len {
                continue;
            }
            let slot = hash_triple(n.var, n.lo, n.hi) & mask;
            self.nodes[id].next = self.buckets[slot];
            self.buckets[slot] = id as u32;
        }
    }

    #[inline]
    fn apply_and(&mut self, mut a: BddRef, mut b: BddRef) -> BddRef {
        if a.0 > b.0 {
            std::mem::swap(&mut a, &mut b);
        }
        if b.is_none() {
            return BddRef::NONE;
        }
        if a == b {
            return a;
        }
        if (a.0 ^ b.0) == 1 {
            return BddRef::FALSE;
        }
        if a == BddRef::FALSE {
            return BddRef::FALSE;
        }
        if a == BddRef::TRUE {
            return b;
        }

        let key = ((a.0 as u64) << 32) | (b.0 as u64);
        let hash = gate_hash(key);
        let hot_idx = (hash as usize) & 255;
        let hot_entry = self.and_memo.hot[hot_idx];
        if hot_entry.key == key {
            return hot_entry.result;
        }
        let size = self.and_memo.tags.len();
        let group = if size != 0 {
            match self.and_memo.find(key, hash) {
                FindResult::Hit(slot) => {
                    let entry = self.and_memo.slots[slot];
                    self.and_memo.hot[hot_idx] = entry;
                    return entry.result;
                }
                FindResult::EmptyGroup(g) => g,
            }
        } else {
            0
        };

        let na = self.nodes[a.node_idx()];
        let nb = self.nodes[b.node_idx()];
        let (var, alo, ahi, blo, bhi) = if na.var < nb.var {
            let flip = a.0 & 1;
            (na.var, BddRef(na.lo.0 ^ flip), BddRef(na.hi.0 ^ flip), b, b)
        } else if na.var > nb.var {
            let flip = b.0 & 1;
            (nb.var, a, a, BddRef(nb.lo.0 ^ flip), BddRef(nb.hi.0 ^ flip))
        } else {
            let fa = a.0 & 1;
            let fb = b.0 & 1;
            (
                na.var,
                BddRef(na.lo.0 ^ fa),
                BddRef(na.hi.0 ^ fa),
                BddRef(nb.lo.0 ^ fb),
                BddRef(nb.hi.0 ^ fb),
            )
        };

        let lo = self.apply_and(alo, blo);
        let id = if lo.is_none() {
            BddRef::NONE
        } else {
            let hi = self.apply_and(ahi, bhi);
            self.mk(var, lo, hi)
        };

        self.and_memo.insert(key, hash, id, group, size);
        self.and_memo.hot[hot_idx] = GateEntry { key, result: id };
        id
    }

    #[inline(always)]
    fn apply_or(&mut self, a: BddRef, b: BddRef) -> BddRef {
        if a.is_none() || b.is_none() {
            return BddRef::NONE;
        }
        self.apply_and(a.neg(), b.neg()).checked_neg()
    }

    #[inline]
    fn apply_xor(&mut self, a: BddRef, b: BddRef) -> BddRef {
        if a.is_none() || b.is_none() {
            return BddRef::NONE;
        }
        // Canonicalize signs: (!a)^b == a^(!b) == !(a^b), (!a)^(!b) == a^b.
        let flip = (a.0 ^ b.0) & 1;
        let mut a = a.strip_neg();
        let mut b = b.strip_neg();
        if a.0 > b.0 {
            std::mem::swap(&mut a, &mut b);
        }
        if a == b {
            return BddRef(flip);
        }
        if a == BddRef::FALSE {
            return BddRef(b.0 ^ flip);
        }

        let key = ((a.0 as u64) << 32) | (b.0 as u64);
        let hash = gate_hash(key);
        let hot_idx = (hash as usize) & 255;
        let hot_entry = self.xor_memo.hot[hot_idx];
        if hot_entry.key == key {
            let r = hot_entry.result;
            return if r.is_none() {
                BddRef::NONE
            } else {
                BddRef(r.0 ^ flip)
            };
        }
        let size = self.xor_memo.tags.len();
        let group = if size != 0 {
            match self.xor_memo.find(key, hash) {
                FindResult::Hit(slot) => {
                    let entry = self.xor_memo.slots[slot];
                    self.xor_memo.hot[hot_idx] = entry;
                    return if entry.result.is_none() {
                        BddRef::NONE
                    } else {
                        BddRef(entry.result.0 ^ flip)
                    };
                }
                FindResult::EmptyGroup(g) => g,
            }
        } else {
            0
        };

        // Both `a` and `b` are uncomplemented, so cofactors need no sign XOR.
        let na = self.nodes[a.node_idx()];
        let nb = self.nodes[b.node_idx()];
        let (var, alo, ahi, blo, bhi) = if na.var < nb.var {
            (na.var, na.lo, na.hi, b, b)
        } else if na.var > nb.var {
            (nb.var, a, a, nb.lo, nb.hi)
        } else {
            (na.var, na.lo, na.hi, nb.lo, nb.hi)
        };

        let lo = self.apply_xor(alo, blo);
        let id = if lo.is_none() {
            BddRef::NONE
        } else {
            let hi = self.apply_xor(ahi, bhi);
            self.mk(var, lo, hi)
        };

        self.xor_memo.insert(key, hash, id, group, size);
        self.xor_memo.hot[hot_idx] = GateEntry { key, result: id };
        if id.is_none() {
            BddRef::NONE
        } else {
            BddRef(id.0 ^ flip)
        }
    }

    #[inline(always)]
    fn add_bit(&mut self, a: BddRef, b: BddRef, carry: BddRef) -> (BddRef, BddRef) {
        if a == BddRef::FALSE {
            return (self.apply_xor(b, carry), self.apply_and(b, carry));
        }
        if b == BddRef::FALSE {
            return (self.apply_xor(a, carry), self.apply_and(a, carry));
        }
        if a == b {
            return (carry, a);
        }
        if (a.0 ^ b.0) == 1 {
            return (carry.checked_neg(), carry);
        }
        let x = self.apply_xor(a, b);
        if carry == BddRef::FALSE && !x.is_none() {
            return (x, self.apply_and(a, b));
        }
        let sum = self.apply_xor(x, carry);
        let c1 = self.apply_and(a, b);
        let c2 = self.apply_and(x, carry);
        let cout = self.apply_or(c1, c2);
        (sum, cout)
    }

    /// Carry-out of full adder `(a, b, carry)` without computing the unused sum bit.
    #[inline(always)]
    fn add_bit_carry(&mut self, a: BddRef, b: BddRef, carry: BddRef) -> BddRef {
        if a == BddRef::FALSE {
            return self.apply_and(b, carry);
        }
        if b == BddRef::FALSE {
            return self.apply_and(a, carry);
        }
        if a == BddRef::TRUE {
            return self.apply_or(b, carry);
        }
        if b == BddRef::TRUE {
            return self.apply_or(a, carry);
        }
        if a == b {
            return a;
        }
        if (a.0 ^ b.0) == 1 {
            return carry;
        }
        if carry == BddRef::FALSE {
            return self.apply_and(a, b);
        }
        if carry == BddRef::TRUE {
            return self.apply_or(a, b);
        }
        let x = self.apply_xor(a, b);
        let c1 = self.apply_and(a, b);
        let c2 = self.apply_and(x, carry);
        self.apply_or(c1, c2)
    }

    fn add_bits(
        &mut self,
        out: &mut [BddRef; 64],
        a: &[BddRef; 64],
        b: &[BddRef; 64],
        mut carry: BddRef,
    ) -> bool {
        for i in 0..63 {
            let (s, c) = self.add_bit(a[i], b[i], carry);
            if s.is_none() || c.is_none() {
                return false;
            }
            out[i] = s;
            carry = c;
        }
        // Top bit (63): discard carry-out modulo 2^64.
        let ab = self.apply_xor(a[63], b[63]);
        let s = self.apply_xor(ab, carry);
        if s.is_none() {
            return false;
        }
        out[63] = s;
        true
    }

    fn equal_bits(&mut self, a: &[BddRef; 64], b: &[BddRef; 64]) -> BddRef {
        if a == b {
            return BddRef::TRUE;
        }
        let mut r = BddRef::TRUE;
        for i in 0..64 {
            let diff = self.apply_xor(a[i], b[i]);
            if diff.is_none() {
                return BddRef::NONE;
            }
            r = self.apply_and(r, diff.neg());
            if r.is_none() || r == BddRef::FALSE {
                return r;
            }
        }
        r
    }

    /// Signed `a < b`: sign of `a - b` corrected for signed overflow (`N xor V`).
    fn less_bits(&mut self, a: &[BddRef; 64], b: &[BddRef; 64]) -> BddRef {
        if a == b {
            return BddRef::FALSE;
        }
        let mut carry = BddRef::TRUE;
        for i in 0..63 {
            carry = self.add_bit_carry(a[i], b[i].neg(), carry);
            if carry.is_none() {
                return BddRef::NONE;
            }
        }
        let nb63 = b[63].neg();
        let anb = self.apply_xor(a[63], nb63);
        let diff = self.apply_xor(anb, carry);
        if diff.is_none() {
            return BddRef::NONE;
        }
        let ab = self.apply_xor(a[63], b[63]);
        let ad = self.apply_xor(a[63], diff);
        let v = self.apply_and(ab, ad);
        self.apply_xor(diff, v)
    }

    #[inline(always)]
    fn apply_ite(&mut self, c: BddRef, t: BddRef, f: BddRef) -> BddRef {
        if c == BddRef::TRUE {
            return t;
        }
        if c == BddRef::FALSE {
            return f;
        }
        if t == f {
            return t;
        }
        let a1 = self.apply_and(c, t);
        if a1.is_none() {
            return BddRef::NONE;
        }
        let a2 = self.apply_and(c.neg(), f);
        self.apply_or(a1, a2)
    }

    /// High 64 bits of the unsigned 128-bit product of `a` and `b`.
    fn umul_hi_bits(&mut self, out: &mut [BddRef; 64], a: &[BddRef; 64], b: &[BddRef; 64]) -> bool {
        // Put the constant operand (if any) in `b` so zero bits are skipped in O(1).
        let (a, b) = if word_as_const(b).is_none() && word_as_const(a).is_some() {
            (b, a)
        } else {
            (a, b)
        };
        let mut acc = [BddRef::FALSE; 128];
        for j in 0..64 {
            let bj = b[j];
            if bj == BddRef::FALSE {
                continue;
            }
            let mut carry = BddRef::FALSE;
            for i in 0..64 {
                let p = self.apply_and(a[i], bj);
                if p.is_none() {
                    return false;
                }
                let (s, c) = self.add_bit(acc[i + j], p, carry);
                if s.is_none() || c.is_none() {
                    return false;
                }
                acc[i + j] = s;
                carry = c;
            }
            let mut k = 64 + j;
            while carry != BddRef::FALSE && k < 128 {
                let (s, c) = self.add_bit(acc[k], BddRef::FALSE, carry);
                if s.is_none() || c.is_none() {
                    return false;
                }
                acc[k] = s;
                carry = c;
                k += 1;
            }
        }
        out.copy_from_slice(&acc[64..128]);
        true
    }

    /// Barrel-shifter muxing on the low 6 bits of `b` (`b & 63`) for `ShlVar`, `SarVar`, `LshrVar`.
    fn var_shift_bits(
        &mut self,
        op: Op,
        out: &mut [BddRef; 64],
        a: &[BddRef; 64],
        b: &[BddRef; 64],
    ) -> bool {
        let mut cur = *a;
        for (stage, &sel) in b.iter().take(6).enumerate() {
            if sel == BddRef::FALSE {
                continue;
            }
            let step = 1usize << stage;
            let mut next = [BddRef::FALSE; 64];
            for i in 0..64 {
                let shifted = match op {
                    Op::ShlVar => {
                        if i >= step {
                            cur[i - step]
                        } else {
                            BddRef::FALSE
                        }
                    }
                    Op::LshrVar => {
                        if i + step < 64 {
                            cur[i + step]
                        } else {
                            BddRef::FALSE
                        }
                    }
                    Op::SarVar => cur[(i + step).min(63)],
                    _ => unreachable!(),
                };
                let r = self.apply_ite(sel, shifted, cur[i]);
                if r.is_none() {
                    return false;
                }
                next[i] = r;
            }
            cur = next;
        }
        *out = cur;
        true
    }

    /// High 64 bits of the signed 128-bit product of `a` and `b`.
    fn mul_hi_bits(&mut self, out: &mut [BddRef; 64], a: &[BddRef; 64], b: &[BddRef; 64]) -> bool {
        let mut acc = [BddRef::FALSE; 128];
        for j in 0..128 {
            let bj = b[j.min(63)];
            if bj == BddRef::FALSE {
                continue;
            }
            let mut carry = BddRef::FALSE;
            for i in j..128 {
                let p = self.apply_and(a[(i - j).min(63)], bj);
                if p.is_none() {
                    return false;
                }
                if i == 127 {
                    let ap = self.apply_xor(acc[i], p);
                    let s = self.apply_xor(ap, carry);
                    if s.is_none() {
                        return false;
                    }
                    acc[i] = s;
                } else {
                    let (s, c) = self.add_bit(acc[i], p, carry);
                    if s.is_none() || c.is_none() {
                        return false;
                    }
                    acc[i] = s;
                    carry = c;
                }
            }
        }
        out.copy_from_slice(&acc[64..128]);
        true
    }

    fn mul_by_const(&mut self, out: &mut [BddRef; 64], a: &[BddRef; 64], mask: u64) -> bool {
        if mask == 0 {
            out.fill(BddRef::FALSE);
            return true;
        }
        let first = mask.trailing_zeros() as usize;
        out[..first].fill(BddRef::FALSE);
        out[first..64].copy_from_slice(&a[..64 - first]);
        let mut m = mask & (mask - 1);
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            let mut carry = BddRef::FALSE;
            for i in bit..63 {
                let (s, c) = self.add_bit(out[i], a[i - bit], carry);
                if s.is_none() || c.is_none() {
                    return false;
                }
                out[i] = s;
                carry = c;
            }
            let oa = self.apply_xor(out[63], a[63 - bit]);
            let s = self.apply_xor(oa, carry);
            if s.is_none() {
                return false;
            }
            out[63] = s;
            m &= m - 1;
        }
        true
    }

    /// Prepares the per-arena DAG memo for building expressions from `arena`.
    pub(crate) fn prepare_memo(&mut self, arena_len: usize) {
        self.memo.clear();
        self.memo.resize(arena_len, u32::MAX);
    }

    /// Builds the 64-bit BDD word for `id` in `arena`, returning its index in `self.words`.
    pub(crate) fn build(&mut self, arena: &ExprArena, id: BvExprId) -> Option<usize> {
        let idx = id.index();
        if idx < self.memo.len() {
            let cached = self.memo[idx];
            if cached != u32::MAX {
                return Some(cached as usize);
            }
        } else {
            self.memo.resize(arena.len(), u32::MAX);
        }

        let node = arena.node(id);
        let leaf_slot = match node {
            ExprNode::Const(v) => Some((Op::Const as u8, v)),
            ExprNode::Var(vid) => Some((Op::Var as u8, vid as u64)),
            _ => None,
        };
        if let Some((kind, value)) = leaf_slot {
            let h = gate_hash(value.wrapping_add((kind as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let slot = (h as usize) & (self.leaves.len() - 1);
            let leaf = self.leaves[slot];
            if leaf.word != 0 && leaf.kind == kind && leaf.value == value {
                let word_idx = (leaf.word - 1) as usize;
                self.memo[idx] = word_idx as u32;
                return Some(word_idx);
            }
        }

        let mut out = [BddRef::FALSE; 64];
        if !self.build_node(arena, node, &mut out) {
            return None;
        }
        let word_idx = self.words.len();
        self.words.push(out);
        self.memo[idx] = word_idx as u32;

        if let Some((kind, value)) = leaf_slot {
            let h = gate_hash(value.wrapping_add((kind as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let slot = (h as usize) & (self.leaves.len() - 1);
            self.leaves[slot] = LeafWord {
                value,
                word: (word_idx + 1) as u32,
                kind,
            };
        }
        Some(word_idx)
    }

    fn build_node(&mut self, arena: &ExprArena, node: ExprNode, out: &mut [BddRef; 64]) -> bool {
        match node {
            ExprNode::Const(imm) => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = BddRef(((imm >> i) & 1) as u32);
                }
                true
            }
            ExprNode::Var(var_id) => {
                let Some(max_level) = 63usize
                    .checked_mul(self.stride)
                    .and_then(|v| v.checked_add(var_id as usize))
                else {
                    return false;
                };
                if max_level >= (u32::MAX as usize) {
                    return false;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    let level = (i * self.stride + var_id as usize) as u32;
                    let r = self.mk(level, BddRef::FALSE, BddRef::TRUE);
                    if r.is_none() {
                        return false;
                    }
                    *slot = r;
                }
                true
            }
            ExprNode::Unary { op: Op::Not, a } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let wa = self.words[ia];
                for i in 0..64 {
                    out[i] = wa[i].neg();
                }
                true
            }
            ExprNode::Unary { op: Op::Ctz, a } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let wa = self.words[ia];
                let mut r = [BddRef::FALSE; 7];
                r[6] = BddRef::TRUE;
                for i in (0..64).rev() {
                    let ai = wa[i];
                    if ai == BddRef::FALSE {
                        continue;
                    }
                    let clear = ai.neg();
                    for (b, rb) in r.iter_mut().enumerate() {
                        *rb = if ((i >> b) & 1) == 1 {
                            self.apply_or(ai, *rb)
                        } else {
                            self.apply_and(clear, *rb)
                        };
                        if rb.is_none() {
                            return false;
                        }
                    }
                }
                out[..7].copy_from_slice(&r);
                out[7..].fill(BddRef::FALSE);
                true
            }
            ExprNode::Unary { op: Op::Clz, a } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let wa = self.words[ia];
                let mut r = [BddRef::FALSE; 7];
                r[6] = BddRef::TRUE;
                for (i, &ai) in wa.iter().enumerate() {
                    if ai == BddRef::FALSE {
                        continue;
                    }
                    let clz_val = 63 - i;
                    let clear = ai.neg();
                    for (b, rb) in r.iter_mut().enumerate() {
                        *rb = if ((clz_val >> b) & 1) == 1 {
                            self.apply_or(ai, *rb)
                        } else {
                            self.apply_and(clear, *rb)
                        };
                        if rb.is_none() {
                            return false;
                        }
                    }
                }
                out[..7].copy_from_slice(&r);
                out[7..].fill(BddRef::FALSE);
                true
            }
            ExprNode::Unary { op: Op::Popcnt, a } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let wa = self.words[ia];
                let mut cnt = [BddRef::FALSE; 7];
                for (i, &bit) in wa.iter().enumerate() {
                    let mut carry = bit;
                    if carry == BddRef::FALSE {
                        continue;
                    }
                    let width = (usize::BITS - (i + 1).leading_zeros()) as usize;
                    for slot in cnt.iter_mut().take(width) {
                        let next_carry = self.apply_and(*slot, carry);
                        let sum = self.apply_xor(*slot, carry);
                        if sum.is_none() || next_carry.is_none() {
                            return false;
                        }
                        *slot = sum;
                        carry = next_carry;
                        if carry == BddRef::FALSE {
                            break;
                        }
                    }
                }
                out[..7].copy_from_slice(&cnt);
                out[7..].fill(BddRef::FALSE);
                true
            }
            ExprNode::Shift { op, a, imm } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let wa = self.words[ia];
                let n = (imm & 63) as usize;
                match op {
                    Op::Shl => {
                        out[..n].fill(BddRef::FALSE);
                        out[n..64].copy_from_slice(&wa[..64 - n]);
                    }
                    Op::Sar => {
                        for (i, slot) in out.iter_mut().enumerate() {
                            *slot = wa[(i + n).min(63)];
                        }
                    }
                    Op::Lshr => {
                        out[..64 - n].copy_from_slice(&wa[n..64]);
                        out[64 - n..64].fill(BddRef::FALSE);
                    }
                    _ => return false,
                }
                true
            }
            ExprNode::Binary { op: Op::Andn, a, b } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                if ia == ib {
                    out.fill(BddRef::FALSE);
                    return true;
                }
                let wa = self.words[ia];
                let wb = self.words[ib];
                for i in 0..64 {
                    let r = self.apply_and(wa[i], wb[i].neg());
                    if r.is_none() {
                        return false;
                    }
                    out[i] = r;
                }
                true
            }
            ExprNode::Binary {
                op: op @ (Op::And | Op::Or | Op::Xor),
                a,
                b,
            } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                if ia == ib {
                    if op == Op::Xor {
                        out.fill(BddRef::FALSE);
                    } else {
                        *out = self.words[ia];
                    }
                    return true;
                }
                let wa = self.words[ia];
                let wb = self.words[ib];
                for i in 0..64 {
                    let r = match op {
                        Op::And => self.apply_and(wa[i], wb[i]),
                        Op::Or => self.apply_or(wa[i], wb[i]),
                        Op::Xor => self.apply_xor(wa[i], wb[i]),
                        _ => unreachable!(),
                    };
                    if r.is_none() {
                        return false;
                    }
                    out[i] = r;
                }
                true
            }
            ExprNode::Binary { op: Op::Add, a, b } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                self.add_bits(out, &wa, &wb, BddRef::FALSE)
            }
            ExprNode::Binary { op: Op::Sub, a, b } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                let mut nb = [BddRef::FALSE; 64];
                for i in 0..64 {
                    nb[i] = wb[i].neg();
                }
                self.add_bits(out, &wa, &nb, BddRef::TRUE)
            }
            ExprNode::Binary { op: Op::Mul, a, b } => {
                if let ExprNode::Const(mask) = arena.node(b) {
                    let Some(ia) = self.build(arena, a) else {
                        return false;
                    };
                    let wa = self.words[ia];
                    return self.mul_by_const(out, &wa, mask);
                }
                if let ExprNode::Const(mask) = arena.node(a) {
                    let Some(ib) = self.build(arena, b) else {
                        return false;
                    };
                    let wb = self.words[ib];
                    return self.mul_by_const(out, &wb, mask);
                }
                // Check if either operand folded to a constant BDD word.
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                if let Some(mask) = word_as_const(&wb) {
                    self.mul_by_const(out, &wa, mask)
                } else if let Some(mask) = word_as_const(&wa) {
                    self.mul_by_const(out, &wb, mask)
                } else {
                    false
                }
            }
            ExprNode::Binary {
                op: op @ (Op::SetEq | Op::SetNe | Op::SetLt | Op::SetLe | Op::SetGt | Op::SetGe),
                a,
                b,
            } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                let bit = match op {
                    Op::SetEq => self.equal_bits(&wa, &wb),
                    Op::SetNe => self.equal_bits(&wa, &wb).checked_neg(),
                    Op::SetLt => self.less_bits(&wa, &wb),
                    Op::SetGe => self.less_bits(&wa, &wb).checked_neg(),
                    Op::SetGt => self.less_bits(&wb, &wa),
                    Op::SetLe => self.less_bits(&wb, &wa).checked_neg(),
                    _ => unreachable!(),
                };
                if bit.is_none() {
                    return false;
                }
                out.fill(BddRef::FALSE);
                out[0] = bit;
                true
            }
            ExprNode::Binary {
                op: Op::MulHi,
                a,
                b,
            } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                self.mul_hi_bits(out, &wa, &wb)
            }
            ExprNode::Binary {
                op: Op::UMulHi,
                a,
                b,
            } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                self.umul_hi_bits(out, &wa, &wb)
            }
            ExprNode::Binary {
                op: op @ (Op::ShlVar | Op::SarVar | Op::LshrVar),
                a,
                b,
            } => {
                let Some(ia) = self.build(arena, a) else {
                    return false;
                };
                let Some(ib) = self.build(arena, b) else {
                    return false;
                };
                let wa = self.words[ia];
                let wb = self.words[ib];
                self.var_shift_bits(op, out, &wa, &wb)
            }
            ExprNode::SelectNZ { c, t, f } => {
                let Some(ic) = self.build(arena, c) else {
                    return false;
                };
                let Some(it) = self.build(arena, t) else {
                    return false;
                };
                let Some(if_) = self.build(arena, f) else {
                    return false;
                };
                let wc = self.words[ic];
                let wt = self.words[it];
                let wf = self.words[if_];
                let mut nz = BddRef::FALSE;
                for &bit in &wc {
                    nz = self.apply_or(nz, bit);
                    if nz.is_none() {
                        return false;
                    }
                    if nz == BddRef::TRUE {
                        break;
                    }
                }
                if nz == BddRef::TRUE {
                    *out = wt;
                    return true;
                }
                if nz == BddRef::FALSE {
                    *out = wf;
                    return true;
                }
                let z = nz.neg();
                for i in 0..64 {
                    if wt[i] == wf[i] {
                        out[i] = wt[i];
                        continue;
                    }
                    let a1 = self.apply_and(nz, wt[i]);
                    let a2 = self.apply_and(z, wf[i]);
                    let r = self.apply_or(a1, a2);
                    if r.is_none() {
                        return false;
                    }
                    out[i] = r;
                }
                true
            }
            _ => false,
        }
    }

    /// Proves `a == b` over `stride` variables capped at `limit` BDD nodes.
    ///
    /// Returns `(equal, diff)`: when both build and differ, `diff` is a non-FALSE
    /// BDD reference for one differing bit (or `BddRef::NONE` if the budget ran out
    /// computing `xor`).
    pub(crate) fn prove(
        &mut self,
        arena: &ExprArena,
        a: BvExprId,
        b: BvExprId,
        stride: usize,
        limit: usize,
    ) -> (bool, BddRef) {
        self.reset(stride, limit);
        self.prepare_memo(arena.len());
        let Some(ia) = self.build(arena, a) else {
            return (false, BddRef::NONE);
        };
        let Some(ib) = self.build(arena, b) else {
            return (false, BddRef::NONE);
        };
        let wa = self.words[ia];
        let wb = self.words[ib];
        if wa == wb {
            return (true, BddRef::FALSE);
        }
        for i in 0..64 {
            if wa[i] != wb[i] {
                return (false, self.apply_xor(wa[i], wb[i]));
            }
        }
        (false, BddRef::NONE)
    }

    /// Generates `WITNESS_COUNT` (32) concrete assignments of variables `0..n_vars`
    /// under which BCDD node `x` (`x != FALSE && !x.is_none()`) evaluates to TRUE.
    ///
    /// Witness 0 prefers low edges / zero fill bits, witness 1 prefers high edges /
    /// all-ones fill bits, and witnesses 2..32 use a fixed SplitMix64 stream.
    pub(crate) fn witnesses(&self, x: BddRef, n_vars: usize) -> Vec<Vec<u64>> {
        let mut out = Vec::with_capacity(WITNESS_COUNT);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut random = || -> u64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for k in 0..WITNESS_COUNT {
            let mut in_vals = vec![0u64; n_vars];
            for slot in &mut in_vals {
                *slot = match k {
                    0 => 0,
                    1 => u64::MAX,
                    _ => random(),
                };
            }
            let mut cur = x;
            let mut want: u32 = 1;
            while !cur.is_terminal() {
                want ^= cur.0 & 1;
                let nd = self.nodes[cur.node_idx()];
                let dead = BddRef(want ^ 1);
                let high = if nd.lo == dead {
                    true
                } else if nd.hi == dead {
                    false
                } else {
                    match k {
                        0 => false,
                        1 => true,
                        _ => (random() & 1) == 1,
                    }
                };
                let (next, val) = if high { (nd.hi, 1u64) } else { (nd.lo, 0u64) };
                let bit = (nd.var as usize) / self.stride;
                let v = (nd.var as usize) % self.stride;
                if v < in_vals.len() {
                    in_vals[v] = (in_vals[v] & !(1u64 << bit)) | (val << bit);
                }
                cur = next;
            }
            debug_assert_eq!(cur.0, want);
            out.push(in_vals);
        }
        out
    }

    /// Evaluates a built 64-bit BDD word on concrete inputs (used in unit tests).
    #[cfg(test)]
    pub(crate) fn eval_word(&self, word_idx: usize, inputs: &[u64]) -> u64 {
        let w = &self.words[word_idx];
        let mut out = 0u64;
        for (bit, &r) in w.iter().enumerate() {
            let mut flip = 0u32;
            let mut cur = r;
            while !cur.is_terminal() {
                flip ^= cur.0 & 1;
                let nd = self.nodes[cur.node_idx()];
                let v_idx = (nd.var as usize) % self.stride;
                let b_idx = (nd.var as usize) / self.stride;
                let v_bit = (inputs.get(v_idx).copied().unwrap_or(0) >> b_idx) & 1;
                cur = if v_bit != 0 { nd.hi } else { nd.lo };
            }
            let val = (cur.0 ^ flip) & 1;
            out |= (val as u64) << bit;
        }
        out
    }
}

#[inline]
fn word_as_const(w: &[BddRef; 64]) -> Option<u64> {
    let mut v = 0u64;
    for (i, &r) in w.iter().enumerate() {
        if !r.is_terminal() {
            return None;
        }
        v |= (r.0 as u64) << i;
    }
    Some(v)
}

thread_local! {
    static PROOF_SCRATCH: RefCell<Option<Bdd>> = const { RefCell::new(None) };
}

fn acquire_bdd() -> Bdd {
    PROOF_SCRATCH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(Bdd::new)
}

fn release_bdd(mut d: Bdd) {
    if d.nodes.capacity() > POOL_RETAIN_CAP {
        return;
    }
    d.and_memo.clear_or_shrink();
    d.xor_memo.clear_or_shrink();
    if d.words.capacity() > 1024 {
        d.words = Vec::new();
    } else {
        d.words.clear();
    }
    if d.memo.capacity() > 4096 {
        d.memo = Vec::new();
    } else {
        d.memo.clear();
    }
    PROOF_SCRATCH.with(|cell| {
        *cell.borrow_mut() = Some(d);
    });
}

/// Reusable canonical BDD prover for one target expression in an [`ExprArena`].
///
/// Automatically returns its scratch BDD arena to the thread-local pool on drop.
pub struct ArenaProver {
    d: Option<Bdd>,
    target: [BddRef; 64],
}

impl ArenaProver {
    /// Builds a canonical BCDD prover for `expr` in `arena`, capped at `limit` nodes.
    pub fn new(arena: &ExprArena, expr: BvExprId, limit: usize) -> Option<Self> {
        let max_id = arena.max_variable(&[expr]);
        let stride = match max_id {
            Some(m) => {
                if m >= MAX_BDD_VAR_ID {
                    return None;
                }
                (m as usize) + 1
            }
            None => 1,
        };
        let mut d = acquire_bdd();
        d.reset(stride, limit);
        d.prepare_memo(arena.len());
        let Some(word_idx) = d.build(arena, expr) else {
            release_bdd(d);
            return None;
        };
        let target = d.words[word_idx];
        Some(Self { d: Some(d), target })
    }

    /// Returns scratch storage to the thread-local pool immediately.
    /// After release, [`Self::equal`] always returns `false`.
    pub fn release(&mut self) {
        if let Some(d) = self.d.take() {
            release_bdd(d);
        }
    }

    /// Proves bit-vector equality of `other` (in `arena`) with the prover's target
    /// expression for all 64-bit inputs.
    pub fn equal(&mut self, arena: &ExprArena, other: BvExprId) -> bool {
        let Some(d) = self.d.as_mut() else {
            return false;
        };
        if let Some(m) = arena.max_variable(&[other])
            && (m as usize) >= d.stride
        {
            return false;
        }
        d.prepare_memo(arena.len());
        let Some(cand_idx) = d.build(arena, other) else {
            return false;
        };
        self.target == d.words[cand_idx]
    }
}

impl Drop for ArenaProver {
    fn drop(&mut self) {
        self.release();
    }
}

/// Reusable canonical BDD prover for one owned [`Expr`].
///
/// Automatically returns its scratch BDD arena to the thread-local pool on drop.
pub struct Prover {
    inner: ArenaProver,
}

impl Prover {
    /// Builds a canonical BCDD prover for `expr`, capped at `limit` nodes.
    pub fn new(expr: &Expr, limit: usize) -> Option<Self> {
        let mut arena = ExprArena::new();
        let id = arena.import_expr(expr);
        let inner = ArenaProver::new(&arena, id, limit)?;
        Some(Self { inner })
    }

    /// Returns scratch storage to the thread-local pool immediately.
    /// After release, [`Self::equal`] always returns `false`.
    pub fn release(&mut self) {
        self.inner.release();
    }

    /// Proves bit-vector equality of `other` with the prover's target expression
    /// for all 64-bit inputs.
    pub fn equal(&mut self, other: &Expr) -> bool {
        let mut arena = ExprArena::new();
        let id = arena.import_expr(other);
        self.inner.equal(&arena, id)
    }
}

/// Proves two expressions in `arena` equivalent for all 64-bit inputs using the
/// 3-stage pipeline:
/// 1. `abstract_shared`: abstract outermost structurally shared operations across both sides.
/// 2. `abstract_opaque`: abstract outermost `MulHi` & variable×variable `Mul`, refuting with
///    32 deterministic SplitMix64 concrete counterexample witnesses if abstract equality fails.
/// 3. Concrete BCDD equivalence check.
pub fn prove_equal_in_arena(arena: &ExprArena, a: BvExprId, b: BvExprId, limit: usize) -> bool {
    let max_id = arena.max_variable(&[a, b]);
    let (next_var, stride) = match max_id {
        Some(m) => {
            if m >= MAX_BDD_VAR_ID {
                return false;
            }
            (m + 1, (m as usize) + 1)
        }
        None => (0u32, 1usize),
    };

    let mut d = acquire_bdd();

    // Clone into a working arena only when abstraction passes append fresh variables.
    let mut work = arena.clone();

    // Stage 1: abstract outermost shared operations.
    let (sa, sb, n_shared) = abstract_shared(&mut work, a, b, next_var);
    if n_shared > 0 {
        let s_stride = (next_var as usize) + n_shared;
        let (equal, _) = d.prove(&work, sa, sb, s_stride, limit);
        if equal {
            release_bdd(d);
            return true;
        }
    }

    // Stage 2: abstract outermost opaque products (`MulHi` and non-const `Mul`).
    let (aa, ab, n_opaque) = abstract_opaque(&mut work, a, b, next_var);
    if n_opaque > 0 {
        let a_stride = (next_var as usize) + n_opaque;
        let (equal, diff) = d.prove(&work, aa, ab, a_stride, limit);
        if equal {
            release_bdd(d);
            return true;
        }
        if diff != BddRef::FALSE && !diff.is_none() {
            let witnesses = d.witnesses(diff, a_stride);
            let mut eval_memo = vec![None; arena.len()];
            for in_vals in &witnesses {
                eval_memo.fill(None);
                let va = arena.eval_memo(a, in_vals, &mut eval_memo);
                let vb = arena.eval_memo(b, in_vals, &mut eval_memo);
                if va != vb {
                    release_bdd(d);
                    return false;
                }
            }
        }
    }

    // Stage 3: concrete BCDD equivalence check.
    let (equal, _) = d.prove(arena, a, b, stride, limit);
    release_bdd(d);
    equal
}

/// Proves two [`Expr`]s equivalent for all 64-bit inputs using the 3-stage
/// abstraction-refinement BCDD pipeline.
pub fn prove_equal(a: &Expr, b: &Expr, limit: usize) -> bool {
    let mut arena = ExprArena::new();
    let mut seen = det_map();
    let ia = arena.import_expr_with_map(a, &mut seen);
    let ib = arena.import_expr_with_map(b, &mut seen);
    prove_equal_in_arena(&arena, ia, ib, limit)
}

impl ExprArena {
    /// Proves `a` and `b` equivalent for all 64-bit inputs via the 3-stage BCDD prover.
    #[inline]
    pub fn prove_equal(&self, a: BvExprId, b: BvExprId, limit: usize) -> bool {
        prove_equal_in_arena(self, a, b, limit)
    }
}

#[cfg(test)]
pub(crate) fn bdd_eval_expr(arena: &ExprArena, expr: BvExprId, stride: usize, limit: usize) -> Option<(Bdd, usize)> {
    let mut d = Bdd::new();
    d.reset(stride, limit);
    d.prepare_memo(arena.len());
    let w = d.build(arena, expr)?;
    Some((d, w))
}
