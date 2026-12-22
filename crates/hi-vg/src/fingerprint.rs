//! Fingerprint-then-prove equivalence discovery:
//! - Depth-6 acyclic integer cones over 8 SplitMix64 signature vectors
//! - 16×64 structured counterexample probes
//! - Exact exhaustive bitwise truth tables for ≤12 atoms (64-bit SWAR + bit symmetry)
//! - Z/2^64 polynomial ring + comparison-abstracted + concrete BCDD proving (`hi_bv`)
//! - Process-wide lock-free sharded `DashMap` proof memo capped at 64 MiB

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::DashMap;
use foldhash::fast::RandomState;
use hi_base::{DetHashMap, DetHashSet, SmallVec, det_map, det_set};
use hi_bv::{BvExprId, ExprArena, mul_hi_signed, prove_equal_in_arena, ring_equal_in_arena};

use crate::graph::{VgOp, append_uvarint};
use crate::prover::{PNode, Prover};
use crate::table::{FNV_OFFSET, IdTable, mix_word, next_stamp};

/// Cone cutoff depth for fingerprinting.
const FP_DEPTH: usize = 6;
/// Number of pseudo-random signature vectors per term.
const FP_VECTORS: usize = 8;
/// Maximum equality proof calls per fingerprint pass.
const FP_CALLS: usize = 256;
/// Maximum atoms enumerated by exhaustive bitwise truth tables.
const FP_ATOMS: usize = 12;
/// BDD node limit for one non-bitwise proof.
pub(crate) const FP_LIMIT: usize = 1 << 14;
/// Deterministic SplitMix64 seed.
const FP_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Maximum key bytes retained in the process-wide `DashMap` proof memo.
const FP_MEMO_BYTES: usize = 64 << 20;
/// Maximum expanded expression tree nodes for non-bitwise proofs.
const FP_MAX_TREE: usize = 1 << 15;
/// Structured probe assignments per round.
const FP_PROBES: usize = 64;
/// Structured probe rounds before invoking the BDD prover.
const FP_PROBE_ROUNDS: usize = 16;

/// DAG back-reference tag in canonical fingerprint proof keys.
const FP_REF: u8 = 0xFF;

/// Fingerprint cone term opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FpOp {
    Atom = 0,
    Const = 1,
    And = 2,
    Or = 3,
    Xor = 4,
    Andn = 5,
    Add = 6,
    Sub = 7,
    Mul = 8,
    MulHi = 9,
    Shl = 10,
    Sar = 11,
    Set = 12,
    Gamma = 13,
}

const FP_EQ: u64 = 0;
const FP_NE: u64 = 1;
const FP_LT: u64 = 2;
const FP_LE: u64 = 3;
const FP_GT: u64 = 4;
const FP_GE: u64 = 5;

#[inline]
fn fp_op_of(op: VgOp) -> Option<(FpOp, u64)> {
    match op {
        VgOp::And => Some((FpOp::And, 0)),
        VgOp::Or => Some((FpOp::Or, 0)),
        VgOp::Xor => Some((FpOp::Xor, 0)),
        VgOp::AndNot => Some((FpOp::Andn, 0)),
        VgOp::Add => Some((FpOp::Add, 0)),
        VgOp::Sub => Some((FpOp::Sub, 0)),
        VgOp::Mul => Some((FpOp::Mul, 0)),
        VgOp::MulHi => Some((FpOp::MulHi, 0)),
        VgOp::Shl => Some((FpOp::Shl, 0)),
        VgOp::Sar => Some((FpOp::Sar, 0)),
        VgOp::SetEq => Some((FpOp::Set, FP_EQ)),
        VgOp::SetNe => Some((FpOp::Set, FP_NE)),
        VgOp::SetLt => Some((FpOp::Set, FP_LT)),
        VgOp::SetLe => Some((FpOp::Set, FP_LE)),
        VgOp::SetGt => Some((FpOp::Set, FP_GT)),
        VgOp::SetGe => Some((FpOp::Set, FP_GE)),
        VgOp::Gamma => Some((FpOp::Gamma, 0)),
        _ => None,
    }
}

#[inline]
fn fp_expandable(p: &Prover, nd: &PNode) -> bool {
    let Some((op, _)) = fp_op_of(nd.op) else {
        return false;
    };
    match op {
        FpOp::Gamma => nd.kids.len() == 3 && !nd.is_world(),
        FpOp::Shl | FpOp::Sar => nd.kids.len() == 2 && p.const_of(nd.kids[1]).is_some(),
        _ => nd.kids.len() == 2,
    }
}

/// Steele, Lea, and Flood's SplitMix64 finalizer.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// One node of an acyclic fingerprint cone.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FpTerm {
    pub op: FpOp,
    pub a: i32,
    pub b: i32,
    pub c: i32,
    pub val: u64,
    pub sig: [u64; FP_VECTORS],
    pub bitwise: bool,
}

#[inline]
fn fp_eval(t: &FpTerm, x: u64, y: u64, z: u64) -> u64 {
    match t.op {
        FpOp::And => x & y,
        FpOp::Or => x | y,
        FpOp::Xor => x ^ y,
        FpOp::Andn => x & !y,
        FpOp::Add => x.wrapping_add(y),
        FpOp::Sub => x.wrapping_sub(y),
        FpOp::Mul => x.wrapping_mul(y),
        FpOp::Shl => x.wrapping_shl((t.val & 63) as u32),
        FpOp::Sar => ((x as i64).wrapping_shr((t.val & 63) as u32)) as u64,
        FpOp::Gamma => {
            if x != 0 {
                y
            } else {
                z
            }
        }
        FpOp::MulHi => mul_hi_signed(x, y),
        FpOp::Set => {
            let holds = match t.val {
                FP_EQ => x == y,
                FP_NE => x != y,
                FP_LT => (x as i64) < (y as i64),
                FP_LE => (x as i64) <= (y as i64),
                FP_GT => (x as i64) > (y as i64),
                _ => (x as i64) >= (y as i64),
            };
            u64::from(holds)
        }
        FpOp::Atom | FpOp::Const => unreachable!(),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FpNodeState {
    memo: u32, // 1-based term index
    atom: u32, // 1-based atom term index
    term: u32, // candidate term index
    next: u32, // 1-based bucket link
    on_stack: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct FpBucket {
    first: u32, // 1-based node ID
    last: u32,
}

/// Thread-safe sharded process-wide proof cache for non-bitwise fingerprint queries.
static FP_PROOFS: LazyLock<DashMap<Box<[u8]>, bool, RandomState>> =
    LazyLock::new(|| DashMap::with_hasher(RandomState::default()));
static FP_PROOFS_BYTES: AtomicUsize = AtomicUsize::new(0);

fn fp_recall(key: &[u8]) -> Option<bool> {
    FP_PROOFS.get(key).map(|r| *r)
}

fn fp_remember(key: &[u8], proved: bool) {
    if FP_PROOFS.contains_key(key) {
        return;
    }
    let prev = FP_PROOFS_BYTES.fetch_add(key.len(), Ordering::Relaxed);
    if prev + key.len() > FP_MEMO_BYTES {
        FP_PROOFS.clear();
        FP_PROOFS_BYTES.store(key.len(), Ordering::Relaxed);
    }
    FP_PROOFS.insert(key.to_vec().into_boxed_slice(), proved);
}

#[inline]
fn fp_probe(c: u64, p: usize) -> u64 {
    let h = splitmix64(
        FP_SEED ^ 0x5851_F42D_4C95_7F2D ^ (c.wrapping_mul(FP_PROBES as u64).wrapping_add(p as u64)),
    );
    let k = (h >> 58) as u32;
    match p & 3 {
        0 => [0u64, 1, u64::MAX, 2][(h & 3) as usize],
        1 => ((h & 31) as i64 - 16) as u64,
        2 => match h & 7 {
            0 | 1 => 1u64 << k,
            2 | 3 => (1u64 << k).wrapping_sub(1),
            4 => (1u64 << k).wrapping_neg(),
            5 => (1u64 << 63).wrapping_add((h >> 8) & 7),
            _ => ((1u64 << 63) - 1).wrapping_sub((h >> 8) & 7),
        },
        _ => splitmix64(h),
    }
}

static FP_ZEROS: [u64; FP_PROBES] = [0u64; FP_PROBES];

const FP_ATOM_PATTERNS: [u64; 6] = [
    0xaaaa_aaaa_aaaa_aaaa,
    0xcccc_cccc_cccc_cccc,
    0xf0f0_f0f0_f0f0_f0f0,
    0xff00_ff00_ff00_ff00,
    0xffff_0000_ffff_0000,
    0xffff_ffff_0000_0000,
];

fn fp_eval_probes(
    t: &FpTerm,
    out: &mut [u64; FP_PROBES],
    a: &[u64; FP_PROBES],
    b: &[u64; FP_PROBES],
    c: &[u64; FP_PROBES],
) {
    match t.op {
        FpOp::And => {
            for p in 0..FP_PROBES {
                out[p] = a[p] & b[p];
            }
        }
        FpOp::Or => {
            for p in 0..FP_PROBES {
                out[p] = a[p] | b[p];
            }
        }
        FpOp::Xor => {
            for p in 0..FP_PROBES {
                out[p] = a[p] ^ b[p];
            }
        }
        FpOp::Andn => {
            for p in 0..FP_PROBES {
                out[p] = a[p] & !b[p];
            }
        }
        FpOp::Add => {
            for p in 0..FP_PROBES {
                out[p] = a[p].wrapping_add(b[p]);
            }
        }
        FpOp::Sub => {
            for p in 0..FP_PROBES {
                out[p] = a[p].wrapping_sub(b[p]);
            }
        }
        FpOp::Mul => {
            for p in 0..FP_PROBES {
                out[p] = a[p].wrapping_mul(b[p]);
            }
        }
        FpOp::Shl => {
            let s = (t.val & 63) as u32;
            for p in 0..FP_PROBES {
                out[p] = a[p].wrapping_shl(s);
            }
        }
        FpOp::Sar => {
            let s = (t.val & 63) as u32;
            for p in 0..FP_PROBES {
                out[p] = ((a[p] as i64).wrapping_shr(s)) as u64;
            }
        }
        FpOp::Gamma => {
            for p in 0..FP_PROBES {
                out[p] = if a[p] != 0 { b[p] } else { c[p] };
            }
        }
        _ => {
            for p in 0..FP_PROBES {
                out[p] = fp_eval(t, a[p], b[p], c[p]);
            }
        }
    }
}

/// Reusable scratch state for fingerprint-then-prove.
#[derive(Clone, Debug, Default)]
pub(crate) struct FpScratch {
    terms: Vec<FpTerm>,
    nodes: Vec<FpNodeState>,
    buckets: IdTable,
    order: Vec<FpBucket>,
    key: Vec<u8>,
    cone: Vec<u32>,
    vals: Vec<[u64; FP_PROBES]>,

    term_stamp: u32,
    atom_stamp: u32,
    eval_stamp: u32,
    term_mark: Vec<u32>,
    atom_mark: Vec<u32>,
    eval_mark: Vec<u32>,
    first: Vec<u32>,
    size: Vec<usize>,
    probe: Vec<usize>,
    atom_var: Vec<u32>,
    eval_val: Vec<u64>,
    atoms: u32,
    first_visits: u32,
    count: usize,
}

impl FpScratch {
    fn begin_terms(&mut self, n: usize) {
        if self.term_mark.len() < n {
            self.term_mark.resize(n, 0);
            self.first.resize(n, 0);
            self.size.resize(n, 0);
            self.probe.resize(n, 0);
        }
        next_stamp(&mut self.term_stamp, &mut self.term_mark);
    }

    #[inline]
    fn visit(&mut self, t: usize) -> bool {
        if self.term_mark[t] == self.term_stamp {
            return false;
        }
        self.term_mark[t] = self.term_stamp;
        true
    }

    fn atom_variable(&mut self, c: u64) -> u32 {
        let cu = c as usize;
        if cu >= self.atom_mark.len() {
            let new_len = (cu + 1).max(self.atom_mark.len() * 2);
            self.atom_mark.resize(new_len, 0);
            self.atom_var.resize(new_len, 0);
        }
        if self.atom_mark[cu] != self.atom_stamp {
            self.atom_mark[cu] = self.atom_stamp;
            self.atom_var[cu] = self.atoms;
            self.atoms += 1;
        }
        self.atom_var[cu]
    }

    fn fp_refuted(&mut self, terms: &[FpTerm], x: u32, y: u32, from: usize, to: usize) -> bool {
        self.begin_terms(terms.len());
        self.cone.clear();
        fn collect(w: &mut FpScratch, terms: &[FpTerm], t: i32) {
            if t < 0 {
                return;
            }
            let tu = t as usize;
            if !w.visit(tu) {
                return;
            }
            w.cone.push(t as u32);
            let tt = &terms[tu];
            if !matches!(tt.op, FpOp::Atom | FpOp::Const) {
                collect(w, terms, tt.a);
                collect(w, terms, tt.b);
                collect(w, terms, tt.c);
            }
        }
        collect(self, terms, x as i32);
        collect(self, terms, y as i32);
        self.cone.sort_unstable();
        let cone_len = self.cone.len();
        self.vals.resize(cone_len, [0u64; FP_PROBES]);
        for (i, &t) in self.cone.iter().enumerate() {
            self.probe[t as usize] = i;
        }
        let px = self.probe[x as usize];
        let py = self.probe[y as usize];
        for round in from..to {
            for i in 0..cone_len {
                let t = self.cone[i] as usize;
                let tt = &terms[t];
                match tt.op {
                    FpOp::Atom => {
                        let out = &mut self.vals[i];
                        for (p, slot) in out.iter_mut().enumerate() {
                            *slot = fp_probe(tt.val, round * FP_PROBES + p);
                        }
                    }
                    FpOp::Const => {
                        self.vals[i].fill(tt.val);
                    }
                    _ => {
                        let a = self.vals[self.probe[tt.a as usize]];
                        let b = if tt.b >= 0 {
                            self.vals[self.probe[tt.b as usize]]
                        } else {
                            FP_ZEROS
                        };
                        let c = if tt.c >= 0 {
                            self.vals[self.probe[tt.c as usize]]
                        } else {
                            FP_ZEROS
                        };
                        fp_eval_probes(tt, &mut self.vals[i], &a, &b, &c);
                    }
                }
            }
            if self.vals[px] != self.vals[py] {
                return true;
            }
        }
        false
    }

    fn append_term(&mut self, terms: &[FpTerm], id: usize) {
        if !self.visit(id) {
            self.count = self
                .count
                .max(self.count.saturating_add(self.size[id]).min(2 * FP_MAX_TREE));
            self.key.push(FP_REF);
            append_uvarint(&mut self.key, self.first[id] as u64);
            return;
        }
        self.first[id] = self.first_visits;
        self.first_visits += 1;
        let start = self.count;
        self.append_node(terms, id);
        self.size[id] = self.count - start;
    }

    fn append_node(&mut self, terms: &[FpTerm], id: usize) {
        self.count += 1;
        let t = terms[id];
        self.key.push(t.op as u8);
        match t.op {
            FpOp::Atom => {
                let v = self.atom_variable(t.val);
                append_uvarint(&mut self.key, v as u64);
                return;
            }
            FpOp::Const => {
                append_uvarint(&mut self.key, t.val);
                return;
            }
            FpOp::Shl | FpOp::Sar => {
                append_uvarint(&mut self.key, t.val);
                self.append_term(terms, t.a as usize);
                return;
            }
            FpOp::Set => {
                self.key.push(t.val as u8);
            }
            FpOp::Andn => {
                self.count += 1;
            }
            _ => {}
        }
        self.append_term(terms, t.a as usize);
        self.append_term(terms, t.b as usize);
        if t.op == FpOp::Gamma {
            self.append_term(terms, t.c as usize);
        }
    }

    fn fp_bitwise_equal(&mut self, terms: &[FpTerm], x: u32, y: u32) -> Option<bool> {
        let mut groups = [0u64; 64];
        groups[0] = u64::MAX;
        let mut n_groups = 1usize;

        self.begin_terms(terms.len());
        fn collect(
            w: &mut FpScratch,
            terms: &[FpTerm],
            t: i32,
            groups: &mut [u64; 64],
            n_groups: &mut usize,
        ) {
            if t < 0 {
                return;
            }
            let tu = t as usize;
            if !w.visit(tu) {
                return;
            }
            let tt = &terms[tu];
            match tt.op {
                FpOp::Atom => {
                    w.atom_variable(tt.val);
                }
                FpOp::Const => {
                    if tt.val != 0 && tt.val != u64::MAX {
                        let cur = *n_groups;
                        for i in 0..cur {
                            let g = groups[i];
                            let lo = g & !tt.val;
                            let hi = g & tt.val;
                            if lo != 0 && hi != 0 {
                                groups[i] = lo;
                                groups[*n_groups] = hi;
                                *n_groups += 1;
                            }
                        }
                    }
                }
                _ => {
                    collect(w, terms, tt.a, groups, n_groups);
                    collect(w, terms, tt.b, groups, n_groups);
                    collect(w, terms, tt.c, groups, n_groups);
                }
            }
        }
        collect(self, terms, x as i32, &mut groups, &mut n_groups);
        collect(self, terms, y as i32, &mut groups, &mut n_groups);
        let atoms = self.atoms as usize;
        if atoms > FP_ATOMS {
            return None;
        }
        let mut values = [0u64; FP_ATOMS];
        if self.eval_mark.len() < terms.len() {
            self.eval_mark.resize(terms.len(), 0);
            self.eval_val.resize(terms.len(), 0);
        }

        fn eval_bw(
            w: &mut FpScratch,
            terms: &[FpTerm],
            t: usize,
            values: &[u64; FP_ATOMS],
            bit: u64,
        ) -> u64 {
            if w.eval_mark[t] == w.eval_stamp {
                return w.eval_val[t];
            }
            let tt = &terms[t];
            let v = match tt.op {
                FpOp::Atom => values[w.atom_var[tt.val as usize] as usize],
                FpOp::Const => {
                    if bit == 0 {
                        tt.val
                    } else if (tt.val & bit) != 0 {
                        u64::MAX
                    } else {
                        0
                    }
                }
                _ => {
                    let a = eval_bw(w, terms, tt.a as usize, values, bit);
                    let b = eval_bw(w, terms, tt.b as usize, values, bit);
                    fp_eval(tt, a, b, 0)
                }
            };
            w.eval_mark[t] = w.eval_stamp;
            w.eval_val[t] = v;
            v
        }

        let differ = |w: &mut FpScratch, values: &[u64; FP_ATOMS], bit: u64| -> bool {
            next_stamp(&mut w.eval_stamp, &mut w.eval_mark);
            eval_bw(w, terms, x as usize, values, bit) != eval_bw(w, terms, y as usize, values, bit)
        };

        if n_groups > (1usize << FP_ATOM_PATTERNS.len().min(atoms)) {
            for mask in 0u64..(1u64 << atoms) {
                for (i, slot) in values[..atoms].iter_mut().enumerate() {
                    *slot = ((mask >> i) & 1).wrapping_neg();
                }
                if differ(self, &values, 0) {
                    return Some(false);
                }
            }
            return Some(true);
        }

        let low = FP_ATOM_PATTERNS.len().min(atoms);
        values[..low].copy_from_slice(&FP_ATOM_PATTERNS[..low]);
        for &g in &groups[..n_groups] {
            let bit = g.isolate_lowest_one();
            for mask in 0u64..(1u64 << (atoms - low)) {
                for (i, slot) in values.iter_mut().enumerate().take(atoms).skip(low) {
                    *slot = ((mask >> (i - low)) & 1).wrapping_neg();
                }
                if differ(self, &values, bit) {
                    return Some(false);
                }
            }
        }
        Some(true)
    }

    fn build_bv_expr(
        &self,
        arena: &mut ExprArena,
        terms: &[FpTerm],
        t: usize,
        shared: &mut DetHashMap<usize, BvExprId>,
    ) -> BvExprId {
        if let Some(&out) = shared.get(&t) {
            return out;
        }
        let tt = terms[t];
        let out = match tt.op {
            FpOp::Atom => arena.var(self.atom_var[tt.val as usize]),
            FpOp::Const => arena.const_val(tt.val),
            FpOp::Shl => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                arena.shl(a, tt.val)
            }
            FpOp::Sar => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                arena.sar(a, tt.val)
            }
            FpOp::Gamma => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                let b = self.build_bv_expr(arena, terms, tt.b as usize, shared);
                let c = self.build_bv_expr(arena, terms, tt.c as usize, shared);
                arena.select(a, b, c)
            }
            FpOp::Set => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                let b = self.build_bv_expr(arena, terms, tt.b as usize, shared);
                match tt.val {
                    FP_EQ => arena.set_eq(a, b),
                    FP_NE => arena.set_ne(a, b),
                    FP_LT => arena.set_lt(a, b),
                    FP_LE => arena.set_le(a, b),
                    FP_GT => arena.set_gt(a, b),
                    _ => arena.set_ge(a, b),
                }
            }
            FpOp::MulHi => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                let b = self.build_bv_expr(arena, terms, tt.b as usize, shared);
                arena.mul_hi(a, b)
            }
            FpOp::Andn => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                let b = self.build_bv_expr(arena, terms, tt.b as usize, shared);
                let nb = arena.not(b);
                arena.and(a, nb)
            }
            FpOp::And | FpOp::Or | FpOp::Xor | FpOp::Add | FpOp::Sub | FpOp::Mul => {
                let a = self.build_bv_expr(arena, terms, tt.a as usize, shared);
                let b = self.build_bv_expr(arena, terms, tt.b as usize, shared);
                match tt.op {
                    FpOp::And => arena.and(a, b),
                    FpOp::Or => arena.or(a, b),
                    FpOp::Xor => arena.xor(a, b),
                    FpOp::Add => arena.add(a, b),
                    FpOp::Sub => arena.sub(a, b),
                    FpOp::Mul => arena.mul(a, b),
                    _ => unreachable!(),
                }
            }
        };
        shared.insert(t, out);
        out
    }

    fn sets_abstracted_equal(&self, terms: &[FpTerm], x: u32, y: u32) -> bool {
        let mut arena = ExprArena::with_capacity(64);
        let mut vars: DetHashMap<usize, BvExprId> = det_map();
        let mut built: DetHashMap<usize, BvExprId> = det_map();

        fn build(
            w: &FpScratch,
            arena: &mut ExprArena,
            terms: &[FpTerm],
            t: usize,
            vars: &mut DetHashMap<usize, BvExprId>,
            built: &mut DetHashMap<usize, BvExprId>,
        ) -> BvExprId {
            if let Some(&out) = built.get(&t) {
                return out;
            }
            let tt = terms[t];
            let out = match tt.op {
                FpOp::Atom => arena.var(w.atom_var[tt.val as usize]),
                FpOp::Const => arena.const_val(tt.val),
                FpOp::Set => {
                    if let Some(&v) = vars.get(&t) {
                        v
                    } else {
                        let vid = w.atoms + (vars.len() as u32);
                        let v = arena.var(vid);
                        let one = arena.const_val(1);
                        let masked = arena.and(v, one);
                        vars.insert(t, masked);
                        masked
                    }
                }
                FpOp::Shl => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    arena.shl(a, tt.val)
                }
                FpOp::Sar => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    arena.sar(a, tt.val)
                }
                FpOp::Gamma => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    let b = build(w, arena, terms, tt.b as usize, vars, built);
                    let c = build(w, arena, terms, tt.c as usize, vars, built);
                    arena.select(a, b, c)
                }
                FpOp::MulHi => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    let b = build(w, arena, terms, tt.b as usize, vars, built);
                    arena.mul_hi(a, b)
                }
                FpOp::Andn => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    let b = build(w, arena, terms, tt.b as usize, vars, built);
                    let nb = arena.not(b);
                    arena.and(a, nb)
                }
                FpOp::And | FpOp::Or | FpOp::Xor | FpOp::Add | FpOp::Sub | FpOp::Mul => {
                    let a = build(w, arena, terms, tt.a as usize, vars, built);
                    let b = build(w, arena, terms, tt.b as usize, vars, built);
                    match tt.op {
                        FpOp::And => arena.and(a, b),
                        FpOp::Or => arena.or(a, b),
                        FpOp::Xor => arena.xor(a, b),
                        FpOp::Add => arena.add(a, b),
                        FpOp::Sub => arena.sub(a, b),
                        FpOp::Mul => arena.mul(a, b),
                        _ => unreachable!(),
                    }
                }
            };
            built.insert(t, out);
            out
        }

        let a = build(self, &mut arena, terms, x as usize, &mut vars, &mut built);
        let b = build(self, &mut arena, terms, y as usize, &mut vars, &mut built);
        !vars.is_empty() && prove_equal_in_arena(&arena, a, b, FP_LIMIT)
    }

    /// Proves fingerprint cone terms `x` and `y` equal for all atom assignments.
    pub(crate) fn fp_equal(&mut self, terms: &[FpTerm], x: u32, y: u32) -> bool {
        next_stamp(&mut self.atom_stamp, &mut self.atom_mark);
        self.atoms = 0;
        if terms[x as usize].bitwise
            && terms[y as usize].bitwise
            && let Some(proved) = self.fp_bitwise_equal(terms, x, y)
        {
            return proved;
        }
        self.begin_terms(terms.len());
        self.count = 0;
        self.first_visits = 0;
        self.key.clear();
        self.append_term(terms, x as usize);
        self.append_term(terms, y as usize);
        let count = self.count;
        if let Some(proved) = fp_recall(&self.key) {
            return proved;
        }
        if count > FP_MAX_TREE || self.fp_refuted(terms, x, y, 0, 1) {
            fp_remember(&self.key, false);
            return false;
        }
        let mut arena = ExprArena::with_capacity(count.min(2048));
        let mut shared = det_map();
        let a = self.build_bv_expr(&mut arena, terms, x as usize, &mut shared);
        let b = self.build_bv_expr(&mut arena, terms, y as usize, &mut shared);
        let mut ok = ring_equal_in_arena(&arena, a, b);
        if !ok {
            if self.fp_refuted(terms, x, y, 1, FP_PROBE_ROUNDS) {
                fp_remember(&self.key, false);
                return false;
            }
            ok = self.sets_abstracted_equal(terms, x, y)
                || prove_equal_in_arena(&arena, a, b, FP_LIMIT);
        }
        fp_remember(&self.key, ok);
        ok
    }
}

impl Prover {
    /// Applies fingerprint-then-prove to nodes `0..n`.
    pub(crate) fn fingerprint(&mut self, n: u32) -> bool {
        let mut w = std::mem::take(&mut self.fp_work);
        let mut terms = std::mem::take(&mut w.terms);
        terms.clear();
        let mut order = std::mem::take(&mut w.order);
        order.clear();
        let mut states = std::mem::take(&mut w.nodes);
        states.clear();
        states.resize(self.nodes.len(), FpNodeState::default());

        fn add_term(terms: &mut Vec<FpTerm>, t: FpTerm) -> u32 {
            let id = terms.len() as u32;
            terms.push(t);
            id
        }

        fn atom_term(terms: &mut Vec<FpTerm>, states: &mut [FpNodeState], c: u32) -> u32 {
            let t = states[c as usize].atom;
            if t != 0 {
                return t - 1;
            }
            let mut sig = [0u64; FP_VECTORS];
            for (v, slot) in sig.iter_mut().enumerate() {
                *slot = splitmix64(FP_SEED ^ ((c as u64) * (FP_VECTORS as u64) + (v as u64)));
            }
            let id = add_term(
                terms,
                FpTerm {
                    op: FpOp::Atom,
                    a: -1,
                    b: -1,
                    c: -1,
                    val: c as u64,
                    sig,
                    bitwise: true,
                },
            );
            states[c as usize].atom = id + 1;
            id
        }

        fn node_term(
            p: &Prover,
            terms: &mut Vec<FpTerm>,
            states: &mut [FpNodeState],
            m: u32,
            depth: usize,
        ) -> u32 {
            let nd = &p.nodes[m as usize];
            let (op, set) = fp_op_of(nd.op).unwrap();
            let a = class_term(p, terms, states, nd.kids[0], depth - 1) as i32;
            let mut b = -1i32;
            let mut c = -1i32;
            let mut val = 0u64;
            match op {
                FpOp::Shl | FpOp::Sar => {
                    val = p.const_of(nd.kids[1]).unwrap_or(0) & 63;
                }
                FpOp::Set => {
                    val = set;
                    b = class_term(p, terms, states, nd.kids[1], depth - 1) as i32;
                }
                FpOp::Gamma => {
                    b = class_term(p, terms, states, nd.kids[1], depth - 1) as i32;
                    c = class_term(p, terms, states, nd.kids[2], depth - 1) as i32;
                }
                _ => {
                    b = class_term(p, terms, states, nd.kids[1], depth - 1) as i32;
                }
            }
            let bitwise = (op as u8) <= (FpOp::Andn as u8)
                && terms[a as usize].bitwise
                && terms[b as usize].bitwise;
            let mut term = FpTerm {
                op,
                a,
                b,
                c,
                val,
                sig: [0u64; FP_VECTORS],
                bitwise,
            };
            for v in 0..FP_VECTORS {
                let y = if b >= 0 { terms[b as usize].sig[v] } else { 0 };
                let z = if c >= 0 { terms[c as usize].sig[v] } else { 0 };
                term.sig[v] = fp_eval(&term, terms[a as usize].sig[v], y, z);
            }
            add_term(terms, term)
        }

        fn class_term(
            p: &Prover,
            terms: &mut Vec<FpTerm>,
            states: &mut [FpNodeState],
            c: u32,
            depth: usize,
        ) -> u32 {
            let c = p.find(c);
            if let Some(v) = p.konst.at(c) {
                let t = states[c as usize].memo;
                if t != 0 {
                    return t - 1;
                }
                let id = add_term(
                    terms,
                    FpTerm {
                        op: FpOp::Const,
                        a: -1,
                        b: -1,
                        c: -1,
                        val: v,
                        sig: [v; FP_VECTORS],
                        bitwise: true,
                    },
                );
                states[c as usize].memo = id + 1;
                return id;
            }
            if depth == 0 || states[c as usize].on_stack {
                return atom_term(terms, states, c);
            }
            let t = states[c as usize].memo;
            if t != 0 {
                return t - 1;
            }
            let mut built: Option<u32> = None;
            let mut link = p.classes.first(c);
            while link != 0 {
                let m = link - 1;
                if fp_expandable(p, &p.nodes[m as usize]) {
                    states[c as usize].on_stack = true;
                    built = Some(node_term(p, terms, states, m, depth));
                    states[c as usize].on_stack = false;
                    break;
                }
                link = p.classes.next[m as usize];
            }
            let id = built.unwrap_or_else(|| atom_term(terms, states, c));
            states[c as usize].memo = id + 1;
            id
        }

        w.buckets.reset(n as usize);
        for i in 0..n {
            if !fp_expandable(self, &self.nodes[i as usize]) {
                continue;
            }
            let t = node_term(self, &mut terms, &mut states, i, FP_DEPTH);
            states[i as usize].term = t;
            let s = terms[t as usize].sig;
            let mut h = FNV_OFFSET;
            for v in s {
                h = mix_word(h, v);
            }
            loop {
                let slot = w.buckets.slot(h);
                let j = w.buckets.val_at(slot) - 1;
                if j < 0 {
                    w.buckets.set_slot(slot, h, (order.len() as i32) + 1);
                    order.push(FpBucket {
                        first: i + 1,
                        last: i + 1,
                    });
                    break;
                }
                let b = &mut order[j as usize];
                if terms[states[(b.first - 1) as usize].term as usize].sig == s {
                    states[(b.last - 1) as usize].next = i + 1;
                    b.last = i + 1;
                    break;
                }
                h = h.wrapping_add(1);
            }
        }

        let mut changed = false;
        let mut calls = 0usize;
        let mut failed: DetHashSet<(u32, u32)> = det_set();
        let mut firsts: SmallVec<[u32; 8]> = SmallVec::new();

        'buckets: for b in &order {
            if b.first == b.last {
                continue;
            }
            firsts.clear();
            firsts.push(b.first - 1);
            let mut link = states[(b.first - 1) as usize].next;
            while link != 0 {
                let i = link - 1;
                let root = self.find(i);
                let mut partner: Option<u32> = None;
                for &j in &firsts {
                    if self.find(j) != root {
                        partner = Some(j);
                        break;
                    }
                }
                if let Some(partner) = partner {
                    let pair = (self.find(partner), self.find(i));
                    if calls == FP_CALLS {
                        break 'buckets;
                    }
                    if failed.contains(&pair) {
                        firsts.push(i);
                    } else {
                        calls += 1;
                        if w.fp_equal(
                            &terms,
                            states[partner as usize].term,
                            states[i as usize].term,
                        ) {
                            changed = self.union(i, partner) || changed;
                        } else {
                            failed.insert(pair);
                            firsts.push(i);
                        }
                    }
                }
                link = states[i as usize].next;
            }
        }

        terms.clear();
        states.clear();
        order.clear();
        w.terms = terms;
        w.nodes = states;
        w.order = order;
        self.fp_work = w;
        changed
    }
}
