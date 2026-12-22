//! Comprehensive translation-validation test suite ported from `internal/vg/*_test.go`,
//! covering core proving, `HILVG1` binary encoding/proof verification, call summaries,
//! dead allocation erasure, induction/rotation/undescending-cycle soundness, memory
//! address & atomic rules, gamma/choice/proposition/range/fingerprint rules, and
//! real production `HILVG1` binary fixtures.

use std::path::PathBuf;

use crate::fingerprint::{FP_LIMIT, FpOp, FpScratch, FpTerm};
use crate::graph::{
    Graph, MAGIC, Node, SYM_W, VerifyError, VgOp, append_uvarint, decode, encode_proof,
    intern_text, read_uvarint, verify_proof,
};
use crate::prover::{Prover, prove, prove_with_stats};
use crate::ranges::{Interval, SIGN_BIT, ValueSet};
use hi_base::{SmallVec, VgNodeId, smallvec};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn n(op: VgOp) -> Node {
    Node::new(op)
}

fn n_imm(op: VgOp, imm: u64) -> Node {
    Node::with_imm(op, imm)
}

fn n_kids(op: VgOp, kids: &[VgNodeId]) -> Node {
    Node::with_kids(op, SmallVec::from_slice(kids))
}

fn n_full(op: VgOp, imm: u64, text: &str, kids: &[VgNodeId]) -> Node {
    Node::full(op, imm, intern_text(text), SmallVec::from_slice(kids))
}

fn sum_loop(g: &mut Graph, swap: bool, bump: u64) -> VgNodeId {
    let c = |g: &mut Graph, v: u64| g.add(n_imm(VgOp::Const, v));
    let bin = |g: &mut Graph, op: VgOp, mut a: VgNodeId, mut b: VgNodeId| {
        if swap && op == VgOp::Add {
            std::mem::swap(&mut a, &mut b);
        }
        g.add(n_kids(op, &[a, b]))
    };
    let nv = g.add(n(VgOp::Param));
    let i = g.placeholder(VgOp::Mu, 1, None);
    let s = g.placeholder(VgOp::Mu, 1, None);
    let c0 = c(g, 0);
    let c1 = c(g, 1);
    let i_next = bin(g, VgOp::Add, i, c1);
    g.patch(i, smallvec![c0, i_next]);
    let term = if bump != 0 {
        let cb = c(g, bump);
        bin(g, VgOp::Add, i, cb)
    } else {
        i
    };
    let s_next = bin(g, VgOp::Add, s, term);
    g.patch(s, smallvec![c0, s_next]);
    let lt = g.add(n_kids(VgOp::SetLt, &[i, nv]));
    let exit = bin(g, VgOp::Xor, lt, c1);
    g.add(n_full(VgOp::Eta, 1, "", &[exit, s]))
}

// ---------------------------------------------------------------------------
// Core vg_test.go ports
// ---------------------------------------------------------------------------

#[test]
fn prove_equal_loops_and_codec_roundtrip() {
    let mut g = Graph::new();
    let a = sum_loop(&mut g, false, 0);
    let b = sum_loop(&mut g, true, 0);
    assert_ne!(a, b, "loops must be distinct cycles");
    assert!(prove(&g, a, b, 1 << 16), "equal loops not proved");
    let enc = g.encode();
    let (h, rest) = decode(&enc).expect("decode failed");
    assert!(rest.is_empty());
    assert!(prove(&h, a, b, 1 << 16), "decoded graph not proved");
}

#[test]
fn prove_rejects_different_loops() {
    let mut g = Graph::new();
    let a = sum_loop(&mut g, false, 0);
    let b = sum_loop(&mut g, false, 1);
    assert!(!prove(&g, a, b, 1 << 16));
}

#[test]
fn prove_cyclic_operands_respect_commutativity() {
    let mut g = Graph::new();
    let x = g.add(n(VgOp::Param));
    let y = g.add(n_imm(VgOp::Param, 1));
    let trace_op = VgOp::from_name("trace");
    let trace = |g: &mut Graph, value: VgNodeId| {
        let id = g.placeholder(VgOp::Mu, 1, None);
        let step = g.add(n_kids(trace_op, &[id]));
        g.patch(id, smallvec![value, step]);
        id
    };
    let p = trace(&mut g, x);
    let q = trace(&mut g, y);
    let r = trace(&mut g, y);
    let s = trace(&mut g, x);

    let a = g.add(n_kids(VgOp::And, &[p, q]));
    let b = g.add(n_kids(VgOp::And, &[r, s]));
    assert!(prove(&g, a, b, 1 << 16));

    // Also verify bisimilar directly without normalization.
    let mut pr = Prover::new();
    pr.load_graph(&g.nodes, 1 << 16);
    assert!(pr.bisimilar(a.as_u32(), b.as_u32()));

    let ca = g.add(n_kids(VgOp::Call, &[p, q]));
    let cb = g.add(n_kids(VgOp::Call, &[r, s]));
    assert!(!prove(&g, ca, cb, 1 << 16));
}

#[test]
fn prove_ring_and_fold() {
    let mut g = Graph::new();
    let x = g.add(n(VgOp::Param));
    let y = g.add(n_imm(VgOp::Param, 1));
    let sum = g.add(n_kids(VgOp::Add, &[x, y]));
    let diff = g.add(n_kids(VgOp::Sub, &[x, y]));
    let lhs = g.add(n_kids(VgOp::Mul, &[sum, diff]));
    let xx = g.add(n_kids(VgOp::Mul, &[x, x]));
    let yy = g.add(n_kids(VgOp::Mul, &[y, y]));
    let rhs = g.add(n_kids(VgOp::Sub, &[xx, yy]));
    let wrong = g.add(n_kids(VgOp::Add, &[xx, yy]));
    assert!(prove(&g, lhs, rhs, 1 << 16));
    assert!(!prove(&g, lhs, wrong, 1 << 16));
}

#[test]
fn decode_rejects_bad_operand() {
    let mut g = Graph::new();
    g.add(n(VgOp::Const));
    let b = g.encode();
    assert!(decode(&b).is_ok());

    let mut bad = MAGIC.to_vec();
    bad.extend_from_slice(&[1, 1, b'x', 0, 0, 1, 5]);
    assert!(decode(&bad).is_err());
}

#[test]
fn decode_interns_first_matching_node() {
    let mut g = Graph::new();
    let a = g.add(n(VgOp::Param));
    let b = g.add(n_imm(VgOp::Param, 1));
    let long_name = "module::function_".repeat(12);
    let call = n_full(VgOp::Call, 0, &long_name, &[a, b]);
    let first = g.add(call.clone());
    assert_eq!(g.add(call.clone()), first);
    let dup = g.placeholder(call.op, call.imm, call.text);
    g.patch(dup, call.kids.clone());

    let wire = g.encode();
    let (mut out, rest) = decode(&wire).expect("decode");
    assert!(rest.is_empty());
    assert_eq!(out.add(call.clone()), first);

    let rev = n_full(VgOp::Call, 0, &long_name, &[b, a]);
    let rev_id = out.add(rev);
    assert_ne!(rev_id, first);
    assert_ne!(rev_id, dup);
}

#[test]
fn decoded_graph_owns_text_and_operands() {
    let mut g = Graph::new();
    let a = g.add(n(VgOp::Param));
    let b = g.add(n_imm(VgOp::Param, 1));
    let first_node = n_full(VgOp::Call, 0, "worker\0wide", &[a, b, b]);
    let first = g.add(first_node.clone());
    let second = g.add(n_full(VgOp::Call, 0, "worker\0wide", &[b, a]));
    let want = g.encode();
    let mut wire = want.clone();
    wire.extend_from_slice(&[7, 9]);
    let (mut back, rest) = decode(&wire).expect("decode");
    assert_eq!(rest, &[7, 9]);
    wire.fill(0);
    assert_eq!(back.encode(), want);
    back.nodes[first.as_usize()].kids.push(a);
    assert_eq!(back.nodes[second.as_usize()].kids[0], b);
    // Original entry in hash index was mutated in-place, so adding `first_node` won't collide with modified `first`.
    let _ = first_node;
}

#[test]
fn verify_proof_checks_root_framing_and_equivalence() {
    let mut g = Graph::new();
    let a = sum_loop(&mut g, false, 0);
    let b = sum_loop(&mut g, true, 0);
    let different = sum_loop(&mut g, false, 1);
    let good = encode_proof(&g, a, b);
    assert_eq!(verify_proof(&good, 1 << 16), Ok(()));

    assert_eq!(
        verify_proof(&good[..good.len() - 1], 1 << 16),
        Err(VerifyError::TruncatedRoots)
    );
    let mut trailing = good.clone();
    trailing.push(0);
    assert_eq!(verify_proof(&trailing, 1 << 16), Err(VerifyError::BadRoots));

    let mut bad_root = g.encode();
    append_uvarint(&mut bad_root, a.as_u32() as u64);
    append_uvarint(&mut bad_root, g.len() as u64);
    assert_eq!(verify_proof(&bad_root, 1 << 16), Err(VerifyError::BadRoots));

    let diff_payload = encode_proof(&g, a, different);
    assert_eq!(
        verify_proof(&diff_payload, 1 << 16),
        Err(VerifyError::NotEqual)
    );
}

// ---------------------------------------------------------------------------
// calls_test.go ports
// ---------------------------------------------------------------------------

fn fresh_block_2(g: &mut Graph) -> VgNodeId {
    let w = g.add(n(VgOp::World0));
    let two = g.add(n_imm(VgOp::Const, 2));
    let a = g.add(n_kids(VgOp::Alloc, &[w, two]));
    g.add(n_kids(VgOp::Proj, &[a]))
}

fn call_loads(
    imm: u64,
    args: impl FnOnce(&mut Graph, VgNodeId) -> Vec<VgNodeId>,
    base: impl FnOnce(&mut Graph) -> VgNodeId,
) -> (Graph, VgNodeId, VgNodeId) {
    let mut g = Graph::new();
    let w = g.add(n(VgOp::World0));
    let none = g.add(n(VgOp::None));
    let b = base(&mut g);
    let mut kids = vec![w, none, none, none, none];
    kids.extend(args(&mut g, b));
    let e = g.add(n_full(VgOp::Call, imm, "f", &kids));
    let w1 = g.add(n_full(VgOp::Proj, 1, "", &[e]));
    let zero = g.add(n(VgOp::Const));
    let after = g.add(n_kids(VgOp::Load, &[w1, b, zero]));
    let before = g.add(n_kids(VgOp::Load, &[w, b, zero]));
    (g, after, before)
}

#[test]
fn summarized_call_passes_load_of_other_block() {
    let param = |i: u64| move |g: &mut Graph| g.add(n_imm(VgOp::Param, i));
    let other_fresh = |g: &mut Graph, _: VgNodeId| {
        let w = g.add(n(VgOp::World0));
        let one = g.add(n_imm(VgOp::Const, 1));
        let a = g.add(n_kids(VgOp::Alloc, &[w, one]));
        vec![g.add(n_kids(VgOp::Proj, &[a]))]
    };

    let (g, a, b) = call_loads(1 << 63, |_, base| vec![base], param(0));
    assert!(prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads((1 << 63) | 1, other_fresh, param(0));
    assert!(prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads(
        (1 << 63) | 1,
        |g, _| vec![g.add(n_imm(VgOp::Param, 1))],
        fresh_block_2,
    );
    assert!(prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads((1 << 63) | 1, |_, base| vec![base], param(0));
    assert!(!prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads(
        (1 << 63) | 1,
        |g, _| vec![g.add(n_imm(VgOp::Param, 1))],
        param(0),
    );
    assert!(!prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads(0, other_fresh, param(0));
    assert!(!prove(&g, a, b, 1 << 12));

    let (g, a, b) = call_loads((1 << 63) | 2, other_fresh, param(0));
    assert!(!prove(&g, a, b, 1 << 12));
}

#[test]
fn value_calls_and_reading_calls() {
    let mut g = Graph::new();
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let f1 = g.add(n_full(VgOp::CallV, 0, "f", &[x]));
    let zero = g.add(n(VgOp::Const));
    let add = g.add(n_kids(VgOp::Add, &[x, zero]));
    let f2 = g.add(n_full(VgOp::CallV, 0, "f", &[add]));
    let fy = g.add(n_full(VgOp::CallV, 0, "f", &[y]));
    assert!(prove(&g, f1, f2, 1 << 12));
    assert!(!prove(&g, f1, fy, 1 << 12));

    let w = g.add(n(VgOp::World0));
    let none = g.add(n(VgOp::None));
    let r0 = g.add(n_full(VgOp::CallR, 0, "f", &[w, x]));
    let keeps = g.add(n_full(VgOp::Call, 1 << 63, "h", &[w, none, none, none, none, x]));
    let w1 = g.add(n_full(VgOp::Proj, 1, "", &[keeps]));
    let r1 = g.add(n_full(VgOp::CallR, 0, "f", &[w1, x]));
    assert!(prove(&g, r0, r1, 1 << 12));

    let store = g.add(n_kids(VgOp::Store, &[w, y, zero, x]));
    let w2 = g.add(n_full(VgOp::Proj, 1, "", &[store]));
    let r2 = g.add(n_full(VgOp::CallR, 0, "f", &[w2, x]));
    assert!(!prove(&g, r0, r2, 1 << 12));

    let callv = g.add(n_full(VgOp::CallV, 0, "f", &[w, x]));
    assert!(!prove(&g, r0, callv, 1 << 12));
}

#[test]
fn reading_call_passes_sealed_store() {
    for leak in [false, true] {
        let mut g = Graph::new();
        let w = g.add(n(VgOp::World0));
        let x = g.add(n_imm(VgOp::Param, 0));
        let two = g.add(n_imm(VgOp::Const, 2));
        let zero = g.add(n(VgOp::Const));
        let a = g.add(n_kids(VgOp::Alloc, &[w, two]));
        let block = g.add(n_kids(VgOp::Proj, &[a]));
        let w1 = g.add(n_full(VgOp::Proj, 1, "", &[a]));
        let store = g.add(n_kids(VgOp::Store, &[w1, block, zero, x]));
        let w2 = g.add(n_full(VgOp::Proj, 1, "", &[store]));
        let arg = if leak { block } else { x };
        let after = g.add(n_full(VgOp::CallR, 0, "f", &[w2, arg]));
        let before = g.add(n_full(VgOp::CallR, 0, "f", &[w1, arg]));
        assert_eq!(prove(&g, after, before, 1 << 12), !leak);
    }
}

#[test]
fn erase_block_storing_call_result() {
    let mut g = Graph::new();
    let w0 = g.add(n(VgOp::World0));
    let none = g.add(n(VgOp::None));
    let one = g.add(n_imm(VgOp::Const, 1));
    let zero = g.add(n(VgOp::Const));
    let a1 = g.add(n_kids(VgOp::Alloc, &[w0, one]));
    let p1 = g.add(n_kids(VgOp::Proj, &[a1]));
    let w1 = g.add(n_full(VgOp::Proj, 1, "", &[a1]));
    let c = g.add(n_full(VgOp::Call, 0, "f", &[w1, none, none, none, none, p1]));
    let v = g.add(n_kids(VgOp::Proj, &[c]));
    let w2 = g.add(n_full(VgOp::Proj, 1, "", &[c]));
    let a2 = g.add(n_kids(VgOp::Alloc, &[w2, one]));
    let p2 = g.add(n_kids(VgOp::Proj, &[a2]));
    let w3 = g.add(n_full(VgOp::Proj, 1, "", &[a2]));
    let s = g.add(n_kids(VgOp::Store, &[w3, p2, zero, v]));
    let w4 = g.add(n_full(VgOp::Proj, 1, "", &[s]));
    let l = g.add(n_kids(VgOp::Load, &[w4, p2, zero]));
    let kept = g.add(n_kids(VgOp::Outcome, &[zero, l, w4]));
    let erased = g.add(n_kids(VgOp::Outcome, &[zero, v, w2]));
    assert!(prove(&g, kept, erased, 1 << 12));
    let returned = g.add(n_kids(VgOp::Outcome, &[zero, p2, w4]));
    assert!(!prove(&g, returned, erased, 1 << 12));
}

#[test]
fn load_over_loop_exit() {
    for stores in [false, true] {
        let mut g = Graph::new();
        let w0 = g.add(n(VgOp::World0));
        let none = g.add(n(VgOp::None));
        let b = g.add(n_imm(VgOp::Param, 0));
        let nv = g.add(n_imm(VgOp::Param, 1));
        let one = g.add(n_imm(VgOp::Const, 1));
        let minus = g.add(n_imm(VgOp::Const, u64::MAX));
        let i = g.placeholder(VgOp::Mu, 1, None);
        let w = g.placeholder(VgOp::Mu, 1, Some(*SYM_W));
        let e = if stores {
            g.add(n_kids(VgOp::Store, &[w, b, i, nv]))
        } else {
            g.add(n_kids(VgOp::AddCk, &[w, i, one, none, none]))
        };
        let next = g.add(n_full(VgOp::Proj, 1, "", &[e]));
        let inc = g.add(n_kids(VgOp::Add, &[i, one]));
        let c0 = g.add(n(VgOp::Const));
        g.patch(i, smallvec![c0, inc]);
        g.patch(w, smallvec![w0, next]);
        let exit = g.add(n_kids(VgOp::SetGe, &[i, nv]));
        let eta_w = g.add(n_full(VgOp::Eta, 1, "w", &[exit, w]));
        let after = g.add(n_kids(VgOp::Load, &[eta_w, b, minus]));
        let ld0 = g.add(n_kids(VgOp::Load, &[w0, b, minus]));
        let before = g.add(n_full(VgOp::Eta, 1, "", &[exit, ld0]));
        assert_eq!(prove(&g, after, before, 1 << 12), !stores);
    }
}

// ---------------------------------------------------------------------------
// erase_test.go ports
// ---------------------------------------------------------------------------

struct MemGraph {
    g: Graph,
    none: VgNodeId,
}

impl MemGraph {
    fn new() -> Self {
        let mut g = Graph::new();
        let none = g.add(n(VgOp::None));
        Self { g, none }
    }

    fn c(&mut self, v: u64) -> VgNodeId {
        self.g.add(n_imm(VgOp::Const, v))
    }

    fn param(&mut self, i: u64) -> VgNodeId {
        self.g.add(n_imm(VgOp::Param, i))
    }

    fn proj(&mut self, e: VgNodeId, i: u64) -> VgNodeId {
        self.g.add(n_full(VgOp::Proj, i, "", &[e]))
    }

    fn alloc(&mut self, w: VgNodeId, words: u64) -> (VgNodeId, VgNodeId) {
        let cw = self.c(words);
        let e = self.g.add(n_kids(VgOp::Alloc, &[w, cw, self.none, self.none, self.none]));
        (self.proj(e, 0), self.proj(e, 1))
    }

    fn store(&mut self, w: VgNodeId, base: VgNodeId, index: u64, v: VgNodeId) -> VgNodeId {
        let ci = self.c(index);
        let e = self.g.add(n_kids(VgOp::Store, &[w, base, ci, v, self.none]));
        self.proj(e, 1)
    }

    fn load(&mut self, w: VgNodeId, base: VgNodeId, index: u64) -> VgNodeId {
        let ci = self.c(index);
        self.g.add(n_kids(VgOp::Load, &[w, base, ci]))
    }

    fn call(&mut self, w: VgNodeId, target: &str, args: &[VgNodeId]) -> (VgNodeId, VgNodeId) {
        let mut kids = vec![w, self.none, self.none, self.none, self.none];
        kids.extend_from_slice(args);
        let e = self.g.add(n_full(VgOp::Call, 0, target, &kids));
        (self.proj(e, 0), self.proj(e, 1))
    }

    fn op(&mut self, op: VgOp, a: VgNodeId, b: VgNodeId) -> VgNodeId {
        self.g.add(n_kids(op, &[a, b]))
    }

    fn outcome(&mut self, v: VgNodeId, w: VgNodeId) -> VgNodeId {
        let z = self.c(0);
        self.g.add(n_kids(VgOp::Outcome, &[z, v, w]))
    }
}

#[test]
fn dead_pair_is_no_allocation() {
    let mut m = MemGraph::new();
    let w0 = m.g.add(n(VgOp::World0));
    let x = m.param(0);
    let y = m.param(1);
    let (p, w) = m.alloc(w0, 2);
    let w = m.store(w, p, 0, x);
    let w = m.store(w, p, 1, y);
    let l0 = m.load(w, p, 0);
    let l1 = m.load(w, p, 1);
    let sum1 = m.op(VgOp::Add, l0, l1);
    let before = m.outcome(sum1, w);
    let sum2 = m.op(VgOp::Add, x, y);
    let after = m.outcome(sum2, w0);
    assert!(prove(&m.g, before, after, 1 << 16));
}

#[test]
fn nested_dead_blocks_are_erased() {
    let mut m = MemGraph::new();
    let w0 = m.g.add(n(VgOp::World0));
    let x = m.param(0);
    let (p, w) = m.alloc(w0, 2);
    let c1 = m.c(1);
    let w = m.store(w, p, 0, c1);
    let w = m.store(w, p, 1, x);
    let (q, w) = m.alloc(w, 1);
    let w = m.store(w, q, 0, p);
    let inner = m.load(w, q, 0);
    let l1 = m.load(w, inner, 1);
    let l0 = m.load(w, inner, 0);
    let value = m.op(VgOp::Add, l1, l0);
    let before = m.outcome(value, w);
    let rhs = m.op(VgOp::Add, x, c1);
    let after = m.outcome(rhs, w0);
    assert!(prove(&m.g, before, after, 1 << 16));
}

#[test]
fn observed_allocations_are_kept() {
    // Escapes through call
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (x, y) = (m.param(0), m.param(1));
        let (p, wa) = m.alloc(w0, 2);
        let w = m.store(wa, p, 0, x);
        let w = m.store(w, p, 1, y);
        let (_, wb) = m.call(w, "f", &[p]);
        let (_, wc) = m.call(wa, "f", &[p]);
        let z = m.c(0);
        let a = m.outcome(z, wb);
        let b = m.outcome(z, wc);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
    // Escapes through gamma into result
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (x, c, q) = (m.param(0), m.param(1), m.param(2));
        let (p, wa) = m.alloc(w0, 1);
        let r = m.g.add(n_kids(VgOp::Gamma, &[c, p, q]));
        let ws = m.store(wa, p, 0, x);
        let a = m.outcome(r, ws);
        let b = m.outcome(r, wa);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
    // Escapes through store into another block
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (x, q) = (m.param(0), m.param(1));
        let (p, wa) = m.alloc(w0, 1);
        let w1 = m.store(wa, p, 0, x);
        let before = m.store(w1, q, 0, p);
        let after = m.store(wa, q, 0, p);
        let z = m.c(0);
        let a = m.outcome(z, before);
        let b = m.outcome(z, after);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
    // Load not forwarded
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let x = m.param(0);
        let (p, wa) = m.alloc(w0, 2);
        let ws = m.store(wa, p, 0, x);
        let (_, wb) = m.call(ws, "g", &[]);
        let (_, wc) = m.call(w0, "g", &[]);
        let l = m.load(wb, p, 1);
        let a = m.outcome(l, wb);
        let b = m.outcome(x, wc);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
    // Overwritten word
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (x, y) = (m.param(0), m.param(1));
        let (p, wa) = m.alloc(w0, 1);
        let w1 = m.store(wa, p, 0, x);
        let w = m.store(w1, p, 0, y);
        let l = m.load(w, p, 0);
        let a = m.outcome(l, w);
        let b = m.outcome(x, w0);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
    // Unknown-size allocation
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let sz = m.param(0);
        let e = m.g.add(n_kids(VgOp::Alloc, &[w0, sz, m.none, m.none, m.none]));
        let w1 = m.proj(e, 1);
        let z = m.c(0);
        let a = m.outcome(z, w1);
        let b = m.outcome(z, w0);
        assert!(!prove(&m.g, a, b, 1 << 16));
    }
}

#[test]
fn dead_block_beside_escaping_block() {
    let mut m = MemGraph::new();
    let w0 = m.g.add(n(VgOp::World0));
    let (x, y) = (m.param(0), m.param(1));
    let (escaping, wa) = m.alloc(w0, 1);
    let w1 = m.store(wa, escaping, 0, x);
    let (dead, wb) = m.alloc(w1, 1);
    let w2 = m.store(wb, dead, 0, y);
    let (_, w3) = m.call(w2, "f", &[escaping]);
    let ld = m.load(w2, dead, 0);
    let before = m.outcome(ld, w3);
    let (_, wc) = m.call(w1, "f", &[escaping]);
    let after = m.outcome(y, wc);
    assert!(prove(&m.g, before, after, 1 << 16));
}

#[test]
fn distinct_blocks_forwarding() {
    let mut m = MemGraph::new();
    let w0 = m.g.add(n(VgOp::World0));
    let (q, r, y) = (m.param(0), m.param(1), m.param(2));
    let (p, wa) = m.alloc(w0, 1);
    let st_p = m.store(wa, p, 0, y);
    let l1 = m.load(st_p, q, 0);
    let l2 = m.load(w0, q, 0);
    assert!(prove(&m.g, l1, l2, 1 << 16));

    let st_q = m.store(wa, q, 0, y);
    let l3 = m.load(st_q, p, 0);
    let l4 = m.load(wa, p, 0);
    assert!(prove(&m.g, l3, l4, 1 << 16));

    let st_r = m.store(w0, r, 0, y);
    let l5 = m.load(st_r, q, 0);
    assert!(!prove(&m.g, l5, l2, 1 << 16));

    let l6 = m.load(w0, p, 0);
    assert!(!prove(&m.g, l4, l6, 1 << 16));

    let (sealed, ws) = m.alloc(w0, 1);
    let ws = m.store(ws, sealed, 0, y);
    let (_, wc) = m.call(ws, "g", &[q]);
    let ls = m.load(wc, sealed, 0);
    assert!(prove(&m.g, ls, y, 1 << 16));

    let (open, wo) = m.alloc(w0, 1);
    let wo = m.store(wo, open, 0, y);
    let (_, wd) = m.call(wo, "g", &[open]);
    let lo = m.load(wd, open, 0);
    assert!(!prove(&m.g, lo, y, 1 << 16));

    let (stored, wt) = m.alloc(w0, 1);
    let wt = m.store(wt, stored, 0, y);
    let wt = m.store(wt, q, 0, stored);
    let (_, we) = m.call(wt, "g", &[]);
    let lt = m.load(we, stored, 0);
    assert!(!prove(&m.g, lt, y, 1 << 16));
}

#[test]
fn sealed_displaced_block() {
    let mut m = MemGraph::new();
    let w0 = m.g.add(n(VgOp::World0));
    let (q, y) = (m.param(0), m.param(1));
    let minus_one = u64::MAX;

    let array = |m: &mut MemGraph, prog: &str| {
        let (b, w) = m.alloc(w0, 2);
        let c8 = m.c(8);
        let arr = m.op(VgOp::Add, b, c8);
        let w = m.store(w, arr, minus_one, y);
        let c1 = m.c(1);
        let v = m.g.add(n_full(VgOp::Vector, 0, prog, &[w, m.none, arr, arr, c1]));
        (arr, m.proj(v, 0), m.proj(v, 1))
    };

    let (arr, r, w) = array(&mut m, "reduce-add:mul x y");
    let (_, wc) = m.call(w, "g", &[q, r]);
    let l = m.load(wc, arr, minus_one);
    assert!(prove(&m.g, l, y, 1 << 16));

    let (arr, r, w) = array(&mut m, "reduce-add:mul x y");
    let (_, wc) = m.call(w, "g", &[r, arr]);
    let l = m.load(wc, arr, minus_one);
    assert!(!prove(&m.g, l, y, 1 << 16));

    let (arr, r, w) = array(&mut m, "reduce-add:mul x y");
    let ws = m.store(w, q, 0, arr);
    let (_, wc) = m.call(ws, "g", &[r]);
    let l = m.load(wc, arr, minus_one);
    assert!(!prove(&m.g, l, y, 1 << 16));

    let (arr, r, w) = array(&mut m, "reduce-add:add x c");
    let (_, wc) = m.call(w, "g", &[r]);
    let l = m.load(wc, arr, minus_one);
    assert!(!prove(&m.g, l, y, 1 << 16));
}

#[test]
fn load_through_choice_of_blocks() {
    for escapes in [false, true] {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (x, y, c) = (m.param(0), m.param(1), m.param(2));
        let (p1, w1) = m.alloc(w0, 2);
        let w1 = m.store(w1, p1, 0, x);
        let w1 = m.store(w1, p1, 1, y);
        let (p2, mut w2) = m.alloc(w0, 2);
        w2 = m.store(w2, p2, 0, y);
        w2 = m.store(w2, p2, 1, x);
        let mut after2 = w0;
        if escapes {
            (_, w2) = m.call(w2, "f", &[p2]);
            (_, after2) = m.call(w0, "f", &[p2]);
        }
        let w = m.g.add(n_full(VgOp::Gamma, 0, "w", &[c, w1, w2]));
        let p = m.g.add(n_kids(VgOp::Gamma, &[c, p1, p2]));
        let ld = m.load(w, p, 0);
        let before = m.outcome(ld, w);
        let gv = m.g.add(n_kids(VgOp::Gamma, &[c, x, y]));
        let gw = m.g.add(n_full(VgOp::Gamma, 0, "w", &[c, w0, after2]));
        let after = m.outcome(gv, gw);
        assert_eq!(prove(&m.g, before, after, 1 << 16), !escapes);
    }
}

#[test]
fn loop_carried_block_erased_and_observed() {
    fn loop_block(
        m: &mut MemGraph,
        w0: VgNodeId,
        body: impl FnOnce(&mut MemGraph, VgNodeId, VgNodeId, VgNodeId) -> VgNodeId,
    ) -> (VgNodeId, VgNodeId) {
        let a = m.param(0);
        let (p0, wa) = m.alloc(w0, 1);
        let we = m.store(wa, p0, 0, a);
        let w = m.g.placeholder(VgOp::Mu, 1, Some(*SYM_W));
        let p = m.g.placeholder(VgOp::Mu, 1, None);
        let x = m.load(w, p, 0);
        let (p1, wb) = m.alloc(w, 1);
        let c1 = m.c(1);
        let xp1 = m.op(VgOp::Add, x, c1);
        let ws = m.store(wb, p1, 0, xp1);
        let wn = body(m, ws, p, x);
        m.g.patch(w, smallvec![we, wn]);
        m.g.patch(p, smallvec![p0, p1]);
        let c10 = m.c(10);
        let lt = m.op(VgOp::SetLt, x, c10);
        let exit = m.op(VgOp::Xor, lt, c1);
        let ev = m.g.add(n_full(VgOp::Eta, 1, "", &[exit, x]));
        let ew = m.g.add(n_full(VgOp::Eta, 1, "w", &[exit, w]));
        (ev, ew)
    }

    fn field_loop(
        m: &mut MemGraph,
        w0: VgNodeId,
        world: impl FnOnce(&mut MemGraph, VgNodeId, VgNodeId) -> VgNodeId,
    ) -> (VgNodeId, VgNodeId) {
        let a = m.param(0);
        let c1 = m.c(1);
        let x = m.g.placeholder(VgOp::Mu, 1, None);
        let xp1 = m.op(VgOp::Add, x, c1);
        m.g.patch(x, smallvec![a, xp1]);
        let w = m.g.placeholder(VgOp::Mu, 1, Some(*SYM_W));
        let wn = world(m, w, x);
        m.g.patch(w, smallvec![w0, wn]);
        let c10 = m.c(10);
        let lt = m.op(VgOp::SetLt, x, c10);
        let exit = m.op(VgOp::Xor, lt, c1);
        let ev = m.g.add(n_full(VgOp::Eta, 1, "", &[exit, x]));
        let ew = m.g.add(n_full(VgOp::Eta, 1, "w", &[exit, w]));
        (ev, ew)
    }

    // Erased
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (v, w) = loop_block(&mut m, w0, |_, w, _, _| w);
        let (av, aw) = field_loop(&mut m, w0, |_, w, _| w);
        let o1 = m.outcome(v, w);
        let o2 = m.outcome(av, aw);
        assert!(prove(&m.g, o1, o2, 1 << 16));
    }
    // Beside non-escaping call -> erased
    {
        let mut m = MemGraph::new();
        let w0 = m.g.add(n(VgOp::World0));
        let (v, w) = loop_block(&mut m, w0, |m, w, _, x| m.call(w, "f", &[x]).1);
        let (av, aw) = field_loop(&mut m, w0, |m, w, x| m.call(w, "f", &[x]).1);
        let o1 = m.outcome(v, w);
        let o2 = m.outcome(av, aw);
        assert!(prove(&m.g, o1, o2, 1 << 16));

        // Passed to call -> kept
        let (v2, w2) = loop_block(&mut m, w0, |m, w, p, _| m.call(w, "f", &[p]).1);
        let o3 = m.outcome(v2, w2);
        assert!(!prove(&m.g, o3, o2, 1 << 16));

        // Written through mu -> kept
        let (v3, w3) = loop_block(&mut m, w0, |m, w, p, _| {
            let c7 = m.c(7);
            m.store(w, p, 0, c7)
        });
        let o4 = m.outcome(v3, w3);
        assert!(!prove(&m.g, o4, o2, 1 << 16));
    }
}

// ---------------------------------------------------------------------------
// induction_test.go ports (including undescending-cycle soundness!)
// ---------------------------------------------------------------------------

#[test]
fn prove_strength_reduced_pointer() {
    fn build(stride: u64) -> (Graph, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let base = g.add(n_imm(VgOp::Param, 0));
        let nv = g.add(n_imm(VgOp::Param, 1));
        let zero = g.add(n_imm(VgOp::Const, 0));
        let one = g.add(n_imm(VgOp::Const, 1));
        let step = g.add(n_imm(VgOp::Const, stride));
        let i = g.placeholder(VgOp::Mu, 1, None);
        let inext = g.add(n_kids(VgOp::Add, &[i, one]));
        g.patch(i, smallvec![zero, inext]);
        let exit = g.add(n_kids(VgOp::SetEq, &[i, nv]));
        let base_i = g.add(n_kids(VgOp::Add, &[base, i]));
        let a = g.add(n_full(VgOp::Eta, 1, "", &[exit, base_i]));
        let ptr = g.placeholder(VgOp::Mu, 1, None);
        let pnext = g.add(n_kids(VgOp::Add, &[ptr, step]));
        g.patch(ptr, smallvec![base, pnext]);
        let b = g.add(n_full(VgOp::Eta, 1, "", &[exit, ptr]));
        (g, a, b)
    }

    let (g, a, b) = build(1);
    assert!(prove(&g, a, b, 1 << 12));
    let (g, a, b) = build(2);
    assert!(!prove(&g, a, b, 1 << 12));
}

#[test]
fn prove_refuses_undescending_cycles() {
    fn single_trip(
        addend: impl Fn(&mut Graph, u64) -> VgNodeId,
    ) -> (Graph, VgNodeId, VgNodeId, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let zero = g.add(n_imm(VgOp::Const, 0));
        let one = g.add(n_imm(VgOp::Const, 1));
        let i = g.placeholder(VgOp::Mu, 1, None);
        let inext = g.add(n_kids(VgOp::Add, &[i, one]));
        g.patch(i, smallvec![zero, inext]);
        let lt = g.add(n_kids(VgOp::SetLt, &[i, one]));
        let exit = g.add(n_kids(VgOp::Xor, &[lt, one]));
        let s = g.placeholder(VgOp::Mu, 1, None);
        let u = g.placeholder(VgOp::Mu, 1, None);
        let x = g.add(n_full(VgOp::Eta, 1, "", &[exit, s]));
        let y = g.add(n_full(VgOp::Eta, 1, "", &[exit, u]));
        let a = addend(&mut g, 0);
        let b = addend(&mut g, 1);
        let sa = g.add(n_kids(VgOp::Add, &[s, a]));
        let ub = g.add(n_kids(VgOp::Add, &[u, b]));
        g.patch(s, smallvec![zero, sa]);
        g.patch(u, smallvec![zero, ub]);
        (g, x, y, a, b)
    }

    // param
    {
        let (g, x, y, a, b) = single_trip(|g, k| g.add(n_imm(VgOp::Param, k)));
        assert!(prove(&g, x, a, 1 << 12));
        assert!(prove(&g, y, b, 1 << 12));
        assert!(!prove(&g, x, y, 1 << 12));
        assert!(!prove(&g, a, b, 1 << 12));
    }
    // product
    {
        let (g, x, y, a, b) = single_trip(|g, k| {
            let p0 = g.add(n_imm(VgOp::Param, k));
            let p2 = g.add(n_imm(VgOp::Param, 2));
            g.add(n_kids(VgOp::Mul, &[p0, p2]))
        });
        assert!(prove(&g, x, a, 1 << 12));
        assert!(prove(&g, y, b, 1 << 12));
        assert!(!prove(&g, x, y, 1 << 12));
        assert!(!prove(&g, a, b, 1 << 12));
    }
    // loop
    {
        let (g, x, y, a, b) = single_trip(|g, k| {
            let zero = g.add(n_imm(VgOp::Const, 0));
            let one = g.add(n_imm(VgOp::Const, 1));
            let j = g.placeholder(VgOp::Mu, 1, None);
            let jnext = g.add(n_kids(VgOp::Add, &[j, one]));
            g.patch(j, smallvec![zero, jnext]);
            let p3 = g.add(n_imm(VgOp::Param, 3));
            let lt = g.add(n_kids(VgOp::SetLt, &[j, p3]));
            let exit = g.add(n_kids(VgOp::Xor, &[lt, one]));
            let m = g.placeholder(VgOp::Mu, 1, None);
            let pk = g.add(n_imm(VgOp::Param, k));
            let p2 = g.add(n_imm(VgOp::Param, 2));
            let mnext = g.add(n_kids(VgOp::Mul, &[m, p2]));
            g.patch(m, smallvec![pk, mnext]);
            g.add(n_full(VgOp::Eta, 1, "", &[exit, m]))
        });
        assert!(prove(&g, x, a, 1 << 12));
        assert!(prove(&g, y, b, 1 << 12));
        assert!(!prove(&g, x, y, 1 << 12));
        assert!(!prove(&g, a, b, 1 << 12));
    }
}

#[test]
fn prove_rotated_loop() {
    fn rotated(guard: u64, skip: u64, shift_exit: bool, shift_value: bool) -> (Graph, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let m = g.add(n_imm(VgOp::Param, 0));
        let nv = g.add(n_imm(VgOp::Param, 1));
        let zero = g.add(n_imm(VgOp::Const, 0));
        let one = g.add(n_imm(VgOp::Const, 1));
        let k = g.placeholder(VgOp::Mu, 1, None);
        let knext = g.add(n_kids(VgOp::Add, &[k, one]));
        g.patch(k, smallvec![zero, knext]);
        let s = g.placeholder(VgOp::Mu, 1, None);
        let km = g.add(n_kids(VgOp::Add, &[k, m]));
        let snext = g.add(n_kids(VgOp::Add, &[s, km]));
        g.patch(s, smallvec![zero, snext]);
        let lt = g.add(n_kids(VgOp::SetLt, &[k, nv]));
        let not_lt = g.add(n_kids(VgOp::Xor, &[lt, one]));
        let a = g.add(n_full(VgOp::Eta, 1, "", &[not_lt, s]));

        let j = g.placeholder(VgOp::Mu, 1, None);
        let next = g.add(n_kids(VgOp::Add, &[j, one]));
        g.patch(j, smallvec![zero, next]);
        let t = g.placeholder(VgOp::Mu, 1, None);
        let jm = g.add(n_kids(VgOp::Add, &[j, m]));
        let body = g.add(n_kids(VgOp::Add, &[t, jm]));
        g.patch(t, smallvec![zero, body]);
        let exit_var = if shift_exit { next } else { j };
        let value = if shift_value { body } else { t };
        let lt2 = g.add(n_kids(VgOp::SetLt, &[exit_var, nv]));
        let not_lt2 = g.add(n_kids(VgOp::Xor, &[lt2, one]));
        let e = g.add(n_full(VgOp::Eta, 1, "", &[not_lt2, value]));
        let cguard = g.add(n_imm(VgOp::Const, guard));
        let test = g.add(n_kids(VgOp::SetLt, &[nv, cguard]));
        let cskip = g.add(n_imm(VgOp::Const, skip));
        let b = g.add(n_kids(VgOp::Gamma, &[test, cskip, e]));
        (g, a, b)
    }

    let (g, a, b) = rotated(1, 0, true, true);
    assert!(prove(&g, a, b, 1 << 12));

    for (guard, skip, se, sv) in [
        (2, 0, true, true),
        (1, 1, true, true),
        (1, 0, false, true),
        (1, 0, true, false),
    ] {
        let (g, a, b) = rotated(guard, skip, se, sv);
        assert!(!prove(&g, a, b, 1 << 12));
    }
}

#[test]
fn prove_pointer_loop_trip_count() {
    fn pointer_loop(start: u64, want: u64) -> (Graph, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let base = g.add(n_imm(VgOp::Param, 0));
        let at = |g: &mut Graph, k: u64| {
            let ck = g.add(n_imm(VgOp::Const, k));
            g.add(n_kids(VgOp::Add, &[base, ck]))
        };
        let p = g.placeholder(VgOp::Mu, 1, None);
        let init = at(&mut g, start);
        let c8 = g.add(n_imm(VgOp::Const, 8));
        let pnext = g.add(n_kids(VgOp::Add, &[p, c8]));
        g.patch(p, smallvec![init, pnext]);
        let end = at(&mut g, 32);
        let eq = g.add(n_kids(VgOp::SetEq, &[p, end]));
        let a = g.add(n_full(VgOp::Eta, 1, "", &[eq, p]));
        let b = at(&mut g, want);
        (g, a, b)
    }

    let (g, a, b) = pointer_loop(0, 32);
    assert!(prove(&g, a, b, 1 << 12));
    let (g, a, b) = pointer_loop(0, 40);
    assert!(!prove(&g, a, b, 1 << 12));
    let (g, a, b) = pointer_loop(4, 36);
    assert!(!prove(&g, a, b, 1 << 12));
}

// ---------------------------------------------------------------------------
// memory_rules_test.go ports
// ---------------------------------------------------------------------------

#[test]
fn atomic_passes_load_of_other_word() {
    fn build(
        op: &str,
        imm: u64,
        base_kind: u8,
        word: u64,
    ) -> (Graph, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let w = g.add(n(VgOp::World0));
        let none = g.add(n(VgOp::None));
        let shared = g.add(n_imm(VgOp::Param, 0));
        let i = g.add(n_imm(VgOp::Param, 1));
        let mut kids = vec![w, none, none, none, none, shared, i];
        if op != "get" {
            let c7 = g.add(n_imm(VgOp::Const, 7));
            kids.push(c7);
        }
        let e = g.add(n_full(VgOp::Atomic, imm, op, &kids));
        let w1 = g.add(n_full(VgOp::Proj, 1, "", &[e]));
        let b = match base_kind {
            0 => g.add(n_imm(VgOp::Param, 2)),
            1 => shared,
            _ => g.add(n_full(VgOp::DataAddr, 0, "hi%stdout", &[])),
        };
        let k = if word == u64::MAX {
            i
        } else {
            g.add(n_imm(VgOp::Const, word))
        };
        let after = g.add(n_kids(VgOp::Load, &[w1, b, k]));
        let before = g.add(n_kids(VgOp::Load, &[w, b, k]));
        (g, after, before)
    }

    for (op, imm, base_kind, word, want) in [
        ("get", 0, 0, 3, true),
        ("get", 0, 1, u64::MAX - 1, true),
        ("get", 1, 0, 3, false),
        ("get", 0, 2, 3, false),
        ("set", 0, 1, u64::MAX, false),
        ("add", 0, 0, 3, false),
    ] {
        let (g, after, before) = build(op, imm, base_kind, word);
        assert_eq!(prove(&g, after, before, 1 << 16), want);
    }
}

#[test]
fn untrapped_checked_operation_keeps_world() {
    for (x, want) in [(2u64, true), ((1u64 << 63) - 1, false)] {
        let mut g = Graph::new();
        let w = g.add(n(VgOp::World0));
        let none = g.add(n(VgOp::None));
        let cx = g.add(n_imm(VgOp::Const, x));
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let e = g.add(n_kids(VgOp::AddCk, &[w, cx, c1, none, none]));
        let after = g.add(n_full(VgOp::Proj, 1, "", &[e]));
        assert_eq!(prove(&g, after, w, 1 << 16), want);
    }
}

#[test]
fn propositional_equivalence() {
    let mut g = Graph::new();
    let p9 = g.add(n_imm(VgOp::Param, 9));
    let atom = |g: &mut Graph, i: u64| {
        let pi = g.add(n_imm(VgOp::Param, i));
        g.add(n_kids(VgOp::SetLt, &[pi, p9]))
    };
    let r = atom(&mut g, 0);
    let a = atom(&mut g, 1);
    let b = atom(&mut g, 2);
    let a_or_b = g.add(n_kids(VgOp::Or, &[a, b]));
    let lhs = g.add(n_kids(VgOp::And, &[r, a_or_b]));
    let ra = g.add(n_kids(VgOp::And, &[r, a]));
    let rb = g.add(n_kids(VgOp::And, &[r, b]));
    let rhs = g.add(n_kids(VgOp::Or, &[ra, rb]));
    assert!(prove(&g, lhs, rhs, 1 << 16));
    assert!(!prove(&g, lhs, ra, 1 << 16));
    let one = g.add(n_imm(VgOp::Const, 1));
    let na = g.add(n_kids(VgOp::Xor, &[a, one]));
    let taut = g.add(n_kids(VgOp::Or, &[a, na]));
    assert!(prove(&g, taut, one, 1 << 16));
}

#[test]
fn choice_of_bare_complements_is_gamma() {
    let mut g = Graph::new();
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let c = g.add(n_kids(VgOp::SetLt, &[x, y]));
    let one = g.add(n_imm(VgOp::Const, 1));
    let nc = g.add(n_kids(VgOp::Xor, &[c, one]));
    let ch = g.add(n_kids(VgOp::Choice, &[c, x, nc, y]));
    let g1 = g.add(n_kids(VgOp::Gamma, &[c, x, y]));
    let g2 = g.add(n_kids(VgOp::Gamma, &[c, y, x]));
    assert!(prove(&g, ch, g1, 1 << 16));
    assert!(!prove(&g, ch, g2, 1 << 16));
}

#[test]
fn load_passes_byte_store_to_other_block() {
    for (target_kind, want) in [(0, true), (1, false), (2, false)] {
        let mut g = Graph::new();
        let none = g.add(n(VgOp::None));
        let w = g.add(n(VgOp::World0));
        let c2 = g.add(n_imm(VgOp::Const, 2));
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let c8 = g.add(n_imm(VgOp::Const, 8));
        let c255 = g.add(n_imm(VgOp::Const, 255));
        let e1 = g.add(n_kids(VgOp::Alloc, &[w, c2, none, none, none]));
        let b1 = g.add(n_kids(VgOp::Proj, &[e1]));
        let w1 = g.add(n_full(VgOp::Proj, 1, "", &[e1]));
        let e2 = g.add(n_kids(VgOp::Alloc, &[w1, c2, none, none, none]));
        let b2 = g.add(n_kids(VgOp::Proj, &[e2]));
        let w2 = g.add(n_full(VgOp::Proj, 1, "", &[e2]));
        let v = g.add(n_imm(VgOp::Param, 0));
        let st = g.add(n_kids(VgOp::Store, &[w2, b1, c1, v, none]));
        let w3 = g.add(n_full(VgOp::Proj, 1, "", &[st]));
        let target = match target_kind {
            0 => b2,
            1 => b1,
            _ => g.add(n_imm(VgOp::Param, 1)),
        };
        let i = g.add(n_imm(VgOp::Param, 2));
        let p3 = g.add(n_imm(VgOp::Param, 3));
        let byte = g.add(n_kids(VgOp::And, &[p3, c255]));
        let addr = g.add(n_kids(VgOp::Add, &[target, i]));
        let sb = g.add(n_kids(VgOp::StoreB, &[w3, addr, c8, byte, none]));
        let w4 = g.add(n_full(VgOp::Proj, 1, "", &[sb]));
        let load = g.add(n_kids(VgOp::Load, &[w4, b1, c1]));
        assert_eq!(prove(&g, load, v, 1 << 16), want);
    }
}

#[test]
fn gamma_rules_on_mutual_negations_and_identities() {
    let mut g = Graph::new();
    let one = g.add(n_imm(VgOp::Const, 1));
    let zero = g.add(n_imm(VgOp::Const, 0));
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let a = g.add(n_imm(VgOp::Param, 2));
    let c = g.add(n_kids(VgOp::SetLt, &[x, y]));
    let nc = g.add(n_kids(VgOp::Xor, &[c, one]));
    let _ = g.add(n_kids(VgOp::Xor, &[nc, one]));
    let inner = g.add(n_kids(VgOp::Gamma, &[c, x, y]));
    let neg_inner = g.add(n_kids(VgOp::Sub, &[zero, inner]));
    let neg_x = g.add(n_kids(VgOp::Sub, &[zero, x]));
    let neg_y = g.add(n_kids(VgOp::Sub, &[zero, y]));
    let lhs = g.add(n_kids(VgOp::Gamma, &[c, neg_inner, neg_y]));
    let rhs = g.add(n_kids(VgOp::Gamma, &[c, neg_x, neg_y]));
    let wrong = g.add(n_kids(VgOp::Gamma, &[c, neg_y, neg_y]));
    assert!(prove(&g, lhs, rhs, 1 << 16));
    assert!(!prove(&g, lhs, wrong, 1 << 16));

    let x_plus_a = g.add(n_kids(VgOp::Add, &[x, a]));
    let arms = g.add(n_kids(VgOp::Gamma, &[c, x_plus_a, x]));
    let ga0 = g.add(n_kids(VgOp::Gamma, &[c, a, zero]));
    let g0a = g.add(n_kids(VgOp::Gamma, &[c, zero, a]));
    let ok_rhs = g.add(n_kids(VgOp::Add, &[x, ga0]));
    let bad_rhs = g.add(n_kids(VgOp::Add, &[x, g0a]));
    assert!(prove(&g, arms, ok_rhs, 1 << 16));
    assert!(!prove(&g, arms, bad_rhs, 1 << 16));
}

#[test]
fn load_passes_store_into_later_allocation() {
    for (escaped, want) in [(false, true), (true, false)] {
        let mut g = Graph::new();
        let none = g.add(n(VgOp::None));
        let w = g.add(n(VgOp::World0));
        let c0 = g.add(n_imm(VgOp::Const, 0));
        let c2 = g.add(n_imm(VgOp::Const, 2));
        let c7 = g.add(n_imm(VgOp::Const, 7));
        let cell = g.add(n_imm(VgOp::Param, 0));
        let call = g.add(n_full(VgOp::Call, 1 << 63, "f", &[w, none, none, none, none, cell]));
        let mut base = g.add(n_kids(VgOp::Proj, &[call]));
        let w1 = g.add(n_full(VgOp::Proj, 1, "", &[call]));
        let mut before = g.add(n_kids(VgOp::Load, &[w1, base, c0]));
        let e = g.add(n_kids(VgOp::Alloc, &[w1, c2, none, none, none]));
        let fresh = g.add(n_kids(VgOp::Proj, &[e]));
        let mut w2 = g.add(n_full(VgOp::Proj, 1, "", &[e]));
        if escaped {
            let st = g.add(n_kids(VgOp::Store, &[w2, cell, c0, fresh, none]));
            w2 = g.add(n_full(VgOp::Proj, 1, "", &[st]));
            let c = g.add(n_full(VgOp::Call, (1 << 63) | 1, "g", &[w2, none, none, none, none, cell]));
            w2 = g.add(n_full(VgOp::Proj, 1, "", &[c]));
            base = g.add(n_kids(VgOp::Load, &[w2, cell, c0]));
            before = g.add(n_kids(VgOp::Load, &[w2, base, c0]));
        }
        let st = g.add(n_kids(VgOp::Store, &[w2, fresh, c0, c7, none]));
        let w3 = g.add(n_full(VgOp::Proj, 1, "", &[st]));
        let after = g.add(n_kids(VgOp::Load, &[w3, base, c0]));
        assert_eq!(prove(&g, after, before, 1 << 16), want);
    }
}

#[test]
fn scaled_index_moves_counter_and_keeps_pointer_block() {
    fn scaled_access(from_block: bool) -> (Graph, VgNodeId, VgNodeId, VgNodeId, VgNodeId, VgNodeId) {
        let mut g = Graph::new();
        let w = g.add(n(VgOp::World0));
        let x = g.add(n_imm(VgOp::Param, 0));
        let zero = g.add(n(VgOp::Const));
        let one = g.add(n_imm(VgOp::Const, 1));
        let two = g.add(n_imm(VgOp::Const, 2));
        let c7 = g.add(n_imm(VgOp::Const, 7));
        let c8 = g.add(n_imm(VgOp::Const, 8));
        let a = g.add(n_kids(VgOp::Alloc, &[w, two]));
        let block = g.add(n_kids(VgOp::Proj, &[a]));
        let w1 = g.add(n_full(VgOp::Proj, 1, "", &[a]));
        let store = g.add(n_kids(VgOp::Store, &[w1, block, zero, c7]));
        let stored = g.add(n_full(VgOp::Proj, 1, "", &[store]));
        let z = if from_block {
            let diff = g.add(n_kids(VgOp::Sub, &[block, x]));
            let c3 = g.add(n_imm(VgOp::Const, 3));
            g.add(n_kids(VgOp::Shr, &[diff, c3]))
        } else {
            let z = g.placeholder(VgOp::Mu, 1, None);
            let znext = g.add(n_kids(VgOp::Add, &[z, one]));
            g.patch(z, smallvec![zero, znext]);
            z
        };
        let z8 = g.add(n_kids(VgOp::Mul, &[z, c8]));
        let base = g.add(n_kids(VgOp::Add, &[x, z8]));
        (g, stored, w1, x, z, base)
    }

    let (mut g, _, w1, x, z, base) = scaled_access(false);
    let two = g.add(n_imm(VgOp::Const, 2));
    let a = g.add(n_kids(VgOp::Load, &[w1, base, two]));
    let z2 = g.add(n_kids(VgOp::Add, &[z, two]));
    let b = g.add(n_kids(VgOp::Load, &[w1, x, z2]));
    assert!(prove(&g, a, b, 1 << 12));

    let (mut g, stored, w1, _, _, base) = scaled_access(true);
    let zero = g.add(n(VgOp::Const));
    let after = g.add(n_kids(VgOp::Load, &[stored, base, zero]));
    let before = g.add(n_kids(VgOp::Load, &[w1, base, zero]));
    assert!(!prove(&g, after, before, 1 << 12));
}

#[test]
fn nested_gammas_meet_in_either_order() {
    for w in ["", "w"] {
        // transposed
        {
            let mut g = Graph::new();
            let gamma = |g: &mut Graph, c, t, f| g.add(n_full(VgOp::Gamma, 0, w, &[c, t, f]));
            let p = |g: &mut Graph, i| g.add(n_imm(VgOp::Param, i));
            let lt = |g: &mut Graph, i| {
                let a = p(g, i);
                let b = p(g, i + 1);
                g.add(n_kids(VgOp::SetLt, &[a, b]))
            };
            let (c1, c2) = (lt(&mut g, 0), lt(&mut g, 2));
            let (a, b, c, d) = (p(&mut g, 8), p(&mut g, 9), p(&mut g, 10), p(&mut g, 11));
            let t1 = gamma(&mut g, c2, a, b);
            let f1 = gamma(&mut g, c2, c, d);
            let lhs = gamma(&mut g, c1, t1, f1);
            let t2 = gamma(&mut g, c1, a, c);
            let f2 = gamma(&mut g, c1, b, d);
            let rhs = gamma(&mut g, c2, t2, f2);
            assert!(prove(&g, lhs, rhs, 1 << 16));

            // arms not transposed -> false
            let t3 = gamma(&mut g, c1, a, b);
            let f3 = gamma(&mut g, c1, c, d);
            let bad = gamma(&mut g, c2, t3, f3);
            assert!(!prove(&g, lhs, bad, 1 << 16));

            // exclusive conditions -> true
            let x = lt(&mut g, 4);
            let y = lt(&mut g, 6);
            let one = g.add(n_imm(VgOp::Const, 1));
            let ny = g.add(n_kids(VgOp::Xor, &[y, one]));
            let p_cond = g.add(n_kids(VgOp::And, &[x, ny]));
            let q_cond = g.add(n_kids(VgOp::And, &[x, y]));
            let e1 = gamma(&mut g, q_cond, b, c);
            let ex_l = gamma(&mut g, p_cond, a, e1);
            let e2 = gamma(&mut g, p_cond, a, c);
            let ex_r = gamma(&mut g, q_cond, b, e2);
            assert!(prove(&g, ex_l, ex_r, 1 << 16));

            // overlapping conditions -> false
            let o1 = gamma(&mut g, c2, b, c);
            let ov_l = gamma(&mut g, c1, a, o1);
            let o2 = gamma(&mut g, c1, a, c);
            let ov_r = gamma(&mut g, c2, b, o2);
            assert!(!prove(&g, ov_l, ov_r, 1 << 16));
        }
    }
}

#[test]
fn condition_and_one_is_atom() {
    let mut g = Graph::new();
    let none = g.add(n(VgOp::None));
    let w0 = g.add(n(VgOp::World0));
    let p0 = g.add(n_imm(VgOp::Param, 0));
    let p1 = g.add(n_imm(VgOp::Param, 1));
    let c = g.add(n_kids(VgOp::SetLt, &[p0, p1]));
    let one = g.add(n_imm(VgOp::Const, 1));
    let _ = g.add(n_kids(VgOp::And, &[one, c]));
    let base = g.add(n_imm(VgOp::Param, 2));
    let v = g.add(n_imm(VgOp::Param, 3));
    let idx = g.add(n_imm(VgOp::Param, 7));
    let world = |g: &mut Graph, i: u64| {
        let pi = g.add(n_imm(VgOp::Param, i));
        let call = g.add(n_full(VgOp::Call, 0, "f", &[w0, none, none, none, none, pi]));
        g.add(n_full(VgOp::Proj, 1, "", &[call]))
    };
    let a = world(&mut g, 4);
    let b = world(&mut g, 5);
    let d = world(&mut g, 6);
    let gamma = |g: &mut Graph, cc, t, f| g.add(n_full(VgOp::Gamma, 0, "w", &[cc, t, f]));
    let store = |g: &mut Graph, w| {
        let s = g.add(n_kids(VgOp::Store, &[w, base, idx, v, none]));
        g.add(n_full(VgOp::Proj, 1, "", &[s]))
    };
    let gab = gamma(&mut g, c, a, b);
    let sgab = store(&mut g, gab);
    let sd = store(&mut g, d);
    let nested = gamma(&mut g, c, sgab, sd);
    let sa = store(&mut g, a);
    let sb = store(&mut g, b);
    let ok_rhs = gamma(&mut g, c, sa, sd);
    let bad_rhs = gamma(&mut g, c, sb, sd);
    assert!(prove(&g, nested, ok_rhs, 1 << 16));
    assert!(!prove(&g, nested, bad_rhs, 1 << 16));
}

#[test]
fn indexed_word_meets_computed_address() {
    let mut g = Graph::new();
    let w = g.add(n(VgOp::World0));
    let x = g.add(n_imm(VgOp::Param, 0));
    let p1 = g.add(n_imm(VgOp::Param, 1));
    let zero = g.add(n(VgOp::Const));
    let length = g.add(n_kids(VgOp::Load, &[w, p1, zero]));
    let eight = g.add(n_imm(VgOp::Const, 8));
    let three = g.add(n_imm(VgOp::Const, 3));
    let l8 = g.add(n_kids(VgOp::Add, &[length, eight]));
    let i = g.add(n_kids(VgOp::Sar, &[l8, three]));
    let v = g.add(n_imm(VgOp::Param, 2));
    let st = g.add(n_kids(VgOp::Store, &[w, x, i, v]));
    let stored = g.add(n_full(VgOp::Proj, 1, "", &[st]));

    let i8 = g.add(n_kids(VgOp::Mul, &[i, eight]));
    let sum0 = g.add(n_kids(VgOp::Add, &[x, i8]));
    let c1 = g.add(n_imm(VgOp::Const, 1));
    let i1 = g.add(n_kids(VgOp::Add, &[i, c1]));
    let i18 = g.add(n_kids(VgOp::Mul, &[i1, eight]));
    let sum1 = g.add(n_kids(VgOp::Add, &[x, i18]));

    let same = g.add(n_kids(VgOp::Load, &[stored, sum0, zero]));
    assert!(prove(&g, same, v, 1 << 12));
    let next = g.add(n_kids(VgOp::Load, &[stored, sum1, zero]));
    assert!(!prove(&g, next, v, 1 << 12));
}

// ---------------------------------------------------------------------------
// prove_rules_test.go ports
// ---------------------------------------------------------------------------

#[test]
fn prove_bit_identity_in_loop() {
    let mut g = Graph::new();
    let c3 = g.add(n_imm(VgOp::Const, 3));
    let p0 = g.add(n(VgOp::Param));
    let y = g.add(n_imm(VgOp::Param, 1));
    let nv = g.add(n_imm(VgOp::Param, 2));
    let x = g.placeholder(VgOp::Mu, 1, None);
    let x3 = g.add(n_kids(VgOp::Mul, &[x, c3]));
    g.patch(x, smallvec![p0, x3]);
    let exit = g.add(n_kids(VgOp::SetGe, &[x, nv]));
    let xy = g.add(n_kids(VgOp::And, &[x, y]));
    let lhs = g.add(n_kids(VgOp::Xor, &[x, xy]));
    let rhs = g.add(n_kids(VgOp::AndNot, &[x, y]));
    let a = g.add(n_full(VgOp::Eta, 1, "", &[exit, lhs]));
    let b = g.add(n_full(VgOp::Eta, 1, "", &[exit, rhs]));
    let wrong = g.add(n_full(VgOp::Eta, 1, "", &[exit, xy]));
    assert!(prove(&g, a, b, 1 << 16));
    assert!(!prove(&g, a, wrong, 1 << 16));
}

#[test]
fn or_chain_complement_keeps_constant() {
    let mut g = Graph::new();
    let p0 = g.add(n(VgOp::Param));
    let p1 = g.add(n_imm(VgOp::Param, 1));
    let c1 = g.add(n_imm(VgOp::Const, 1));
    let c2 = g.add(n_imm(VgOp::Const, 2));
    let c3 = g.add(n_imm(VgOp::Const, 3));
    let b = g.add(n_kids(VgOp::SetLt, &[p0, p1]));
    let nb = g.add(n_kids(VgOp::Xor, &[b, c1]));
    let b_or_nb = g.add(n_kids(VgOp::Or, &[b, nb]));
    let w = g.add(n_kids(VgOp::Or, &[b_or_nb, c2]));
    assert!(!prove(&g, w, c1, 1 << 12));
    assert!(prove(&g, w, c3, 1 << 12));
}

#[test]
fn parallel_fingerprint_proofs_keep_independent_graphs() {
    let handles: Vec<_> = [1u64, 3, 0xff, 1 << 63]
        .into_iter()
        .map(|mask| {
            std::thread::spawn(move || {
                let mut g = Graph::new();
                let x = g.add(n_imm(VgOp::Param, mask));
                let y = g.add(n(VgOp::Param));
                let k = g.add(n_imm(VgOp::Const, mask));
                let xy = g.add(n_kids(VgOp::And, &[x, y]));
                let x_xor_xy = g.add(n_kids(VgOp::Xor, &[x, xy]));
                let a = g.add(n_kids(VgOp::And, &[x_xor_xy, k]));
                let andn = g.add(n_kids(VgOp::AndNot, &[x, y]));
                let b = g.add(n_kids(VgOp::And, &[andn, k]));
                let wrong = g.add(n_kids(VgOp::And, &[xy, k]));
                for _ in 0..8 {
                    assert!(prove(&g, a, b, g.len()));
                    assert!(!prove(&g, a, wrong, g.len()));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn fingerprint_bitwise_assignments_and_constant_patterns() {
    let mut terms = Vec::new();
    let add = |terms: &mut Vec<FpTerm>, op: FpOp, a: i32, b: i32, val: u64| -> u32 {
        let id = terms.len() as u32;
        terms.push(FpTerm {
            op,
            a,
            b,
            c: -1,
            val,
            sig: [0; 8],
            bitwise: true,
        });
        id
    };
    let mut x = add(&mut terms, FpOp::Atom, -1, -1, 100);
    for i in 0..7u64 {
        let a = add(&mut terms, FpOp::Atom, -1, -1, 101 + i);
        x = add(&mut terms, FpOp::And, x as i32, a as i32, 0);
    }
    let hi = add(&mut terms, FpOp::Const, -1, -1, 1u64 << 63);
    let lo = add(&mut terms, FpOp::Const, -1, -1, 1);
    let masked = add(&mut terms, FpOp::And, x as i32, hi as i32, 0);
    let other = add(&mut terms, FpOp::And, x as i32, lo as i32, 0);
    let mut w = FpScratch::default();
    assert!(!w.fp_equal(&terms, masked, other));
    let not_hi = add(&mut terms, FpOp::Const, -1, -1, !(1u64 << 63));
    let and_not = add(&mut terms, FpOp::Andn, x as i32, not_hi as i32, 0);
    assert!(w.fp_equal(&terms, masked, and_not));
}

#[test]
fn fingerprint_proof_memo_preserves_atom_sharing_and_comparisons() {
    let mut terms = Vec::new();
    let mut add = |op: FpOp, a: i32, b: i32, val: u64| -> u32 {
        let id = terms.len() as u32;
        terms.push(FpTerm {
            op,
            a,
            b,
            c: -1,
            val,
            sig: [0; 8],
            bitwise: false,
        });
        id
    };
    let x = add(FpOp::Atom, -1, -1, 100);
    let y = add(FpOp::Atom, -1, -1, 200);
    let zero = add(FpOp::Const, -1, -1, 0);
    let x_is_zero = add(FpOp::Set, x as i32, zero as i32, 0);
    let y_is_zero = add(FpOp::Set, zero as i32, y as i32, 0);
    let x_is_zero_rev = add(FpOp::Set, zero as i32, x as i32, 0);
    let x_is_nz = add(FpOp::Set, zero as i32, x as i32, 1);
    let one = add(FpOp::Const, -1, -1, 1);
    let x_is_one = add(FpOp::Set, one as i32, x as i32, 0);
    let mut w = FpScratch::default();
    for base in [100u64, 1000] {
        terms[x as usize].val = base;
        terms[y as usize].val = base + 100;
        assert!(w.fp_equal(&terms, x_is_zero, x_is_zero_rev));
        assert!(!w.fp_equal(&terms, x_is_zero, y_is_zero));
        assert!(!w.fp_equal(&terms, x_is_zero, x_is_nz));
        assert!(!w.fp_equal(&terms, x_is_zero, x_is_one));
        assert!(w.fp_equal(&terms, x_is_zero, x_is_zero_rev));
    }
}

#[test]
fn fingerprint_proof_count_saturates_monotonically() {
    let mut terms = Vec::new();
    let mut add = |op: FpOp, a: i32, b: i32, val: u64| -> u32 {
        let id = terms.len() as u32;
        terms.push(FpTerm {
            op,
            a,
            b,
            c: -1,
            val,
            sig: [0; 8],
            bitwise: false,
        });
        id
    };
    let mut big = add(FpOp::Atom, -1, -1, 100);
    for _ in 0..20 {
        big = add(FpOp::Add, big as i32, big as i32, 0);
    }
    let mut build_sum = || {
        let z = add(FpOp::Const, -1, -1, 0);
        let mut s = add(FpOp::Add, big as i32, z as i32, 0);
        for _ in 0..64 {
            let one = add(FpOp::Const, -1, -1, 1);
            s = add(FpOp::Add, s as i32, one as i32, 0);
        }
        for _ in 0..24 {
            s = add(FpOp::Add, s as i32, s as i32, 0);
        }
        s
    };
    let x = build_sum();
    let y = build_sum();
    let mut w = FpScratch::default();
    assert!(!w.fp_equal(&terms, x, y));
    let _ = FP_LIMIT;
}

#[test]
fn prove_commutative_equal_labels_and_ordered_cycles() {
    let mut g = Graph::new();
    let counters = |g: &mut Graph, reversed: bool, swap: bool| {
        let mk = |g: &mut Graph, step: u64| {
            let m = g.placeholder(VgOp::Mu, 1, None);
            let c0 = g.add(n_imm(VgOp::Const, 0));
            let cs = g.add(n_imm(VgOp::Const, step));
            let nxt = g.add(n_kids(VgOp::Add, &[m, cs]));
            g.patch(m, smallvec![c0, nxt]);
            m
        };
        let (mut m1, mut m2) = if reversed {
            let m2 = mk(g, 2);
            let m1 = mk(g, 1);
            (m1, m2)
        } else {
            let m1 = mk(g, 1);
            let m2 = mk(g, 2);
            (m1, m2)
        };
        if swap {
            std::mem::swap(&mut m1, &mut m2);
        }
        g.add(n_kids(VgOp::Add, &[m1, m2]))
    };
    let a = counters(&mut g, false, false);
    let b = counters(&mut g, true, true);
    assert!(prove(&g, a, b, 1 << 16));

    // Ordered operands of cycles
    let mut g2 = Graph::new();
    let cycle = |g: &mut Graph, step: u64| {
        let m = g.placeholder(VgOp::Mu, 1, None);
        let c0 = g.add(n_imm(VgOp::Const, 0));
        let cs = g.add(n_imm(VgOp::Const, step));
        let nxt = g.add(n_kids(VgOp::Add, &[m, cs]));
        g.patch(m, smallvec![c0, nxt]);
        m
    };
    let x = cycle(&mut g2, 1);
    let y = cycle(&mut g2, 2);
    let x2 = cycle(&mut g2, 1);
    let y2 = cycle(&mut g2, 2);
    let oa = g2.add(n_kids(VgOp::Outcome, &[x, y, x]));
    let ob = g2.add(n_kids(VgOp::Outcome, &[x2, y2, x2]));
    let oc = g2.add(n_kids(VgOp::Outcome, &[y, x, y]));
    assert!(prove(&g2, oa, ob, 1 << 16));
    assert!(!prove(&g2, oa, oc, 1 << 16));
}

#[test]
fn flatten_keeps_self_ref_complements_and_merges_adjacent() {
    for op in [VgOp::And, VgOp::Or] {
        let mut g = Graph::new();
        let y = g.add(n_imm(VgOp::Param, 0));
        let w = g.add(n_imm(VgOp::Param, 1));
        let v = g.add(n_imm(VgOp::Param, 2));
        let _ = g.add(n_kids(op, &[y, y]));
        let yw = g.add(n_kids(op, &[y, w]));
        let ywv = g.add(n_kids(op, &[yw, v]));
        let wv = g.add(n_kids(op, &[w, v]));
        let vw = g.add(n_kids(op, &[v, w]));
        let y_vw = g.add(n_kids(op, &[y, vw]));
        assert!(!prove(&g, ywv, wv, 1 << 16));
        assert!(prove(&g, ywv, y_vw, 1 << 16));
    }

    // Complementary operands
    {
        let mut g = Graph::new();
        let one = g.add(n_imm(VgOp::Const, 1));
        let zero = g.add(n_imm(VgOp::Const, 0));
        let c64 = g.add(n_imm(VgOp::Const, 64));
        let x = g.add(n_imm(VgOp::Param, 0));
        let y = g.add(n_imm(VgOp::Param, 1));
        let c = g.add(n_kids(VgOp::SetLt, &[x, y]));
        let d = g.add(n_kids(VgOp::SetEq, &[x, c64]));
        let nc = g.add(n_kids(VgOp::Xor, &[c, one]));
        let c_or_nc = g.add(n_kids(VgOp::Or, &[c, nc]));
        let lhs = g.add(n_kids(VgOp::And, &[c_or_nc, d]));
        assert!(prove(&g, lhs, d, 1 << 16));
        let d_nc = g.add(n_kids(VgOp::And, &[d, nc]));
        let c_d_nc = g.add(n_kids(VgOp::And, &[c, d_nc]));
        assert!(prove(&g, c_d_nc, zero, 1 << 16));
        let nx = g.add(n_kids(VgOp::Xor, &[x, one]));
        let x_or_nx = g.add(n_kids(VgOp::Or, &[x, nx]));
        assert!(!prove(&g, x_or_nx, one, 1 << 16));
        let x_and_1 = g.add(n_kids(VgOp::And, &[x, one]));
        assert!(!prove(&g, x_and_1, x, 1 << 16));
    }

    // Adjacent conjunctions
    {
        let mut g = Graph::new();
        let one = g.add(n_imm(VgOp::Const, 1));
        let p0 = g.add(n_imm(VgOp::Param, 0));
        let p1 = g.add(n_imm(VgOp::Param, 1));
        let p2 = g.add(n_imm(VgOp::Param, 2));
        let a = g.add(n_kids(VgOp::SetLt, &[p0, p1]));
        let b = g.add(n_kids(VgOp::SetLt, &[p1, p2]));
        let c = g.add(n_kids(VgOp::SetEq, &[p0, p2]));
        let nc = g.add(n_kids(VgOp::Xor, &[c, one]));
        let ac = g.add(n_kids(VgOp::And, &[a, c]));
        let acb = g.add(n_kids(VgOp::And, &[ac, b]));
        let bnc = g.add(n_kids(VgOp::And, &[b, nc]));
        let abnc = g.add(n_kids(VgOp::And, &[a, bnc]));
        let lhs = g.add(n_kids(VgOp::Or, &[acb, abnc]));
        let ba = g.add(n_kids(VgOp::And, &[b, a]));
        assert!(prove(&g, lhs, ba, 1 << 16));
        let bad = g.add(n_kids(VgOp::Or, &[ac, bnc]));
        assert!(!prove(&g, bad, a, 1 << 16));
    }
}

#[test]
fn forwarding_normalizes_word_addresses() {
    let mut g = Graph::new();
    let none = g.add(n(VgOp::None));
    let w0 = g.add(n(VgOp::World0));
    let b = g.add(n_imm(VgOp::Param, 0));
    let v = g.add(n_imm(VgOp::Param, 1));
    let c0 = g.add(n_imm(VgOp::Const, 0));
    let c8 = g.add(n_imm(VgOp::Const, 8));
    let cm1 = g.add(n_imm(VgOp::Const, u64::MAX));
    let c2_61 = g.add(n_imm(VgOp::Const, 1u64 << 61));
    let st = g.add(n_kids(VgOp::Store, &[w0, b, c0, v, none]));
    let w1 = g.add(n_full(VgOp::Proj, 1, "", &[st]));
    let shifted = g.add(n_kids(VgOp::Add, &[b, c8]));
    let l1 = g.add(n_kids(VgOp::Load, &[w1, shifted, cm1]));
    assert!(prove(&g, l1, v, 1 << 16));
    let l2 = g.add(n_kids(VgOp::Load, &[w1, shifted, c0]));
    let e2 = g.add(n_kids(VgOp::Load, &[w0, shifted, c0]));
    assert!(prove(&g, l2, e2, 1 << 16));
    let l3 = g.add(n_kids(VgOp::Load, &[w1, b, c2_61]));
    let e3 = g.add(n_kids(VgOp::Load, &[w0, b, c2_61]));
    assert!(!prove(&g, l3, e3, 1 << 16));
}

#[test]
fn terminating_loop_world() {
    for (bound, strict, want) in [
        (0u64, false, true),
        (0u64, true, true),
        (1u64 << 63, true, false),
    ] {
        let mut g = Graph::new();
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let cb = g.add(n_imm(VgOp::Const, bound));
        let w0 = g.add(n(VgOp::World0));
        let p0 = g.add(n(VgOp::Param));
        let k = g.placeholder(VgOp::Mu, 1, None);
        let k_sub = g.add(n_kids(VgOp::Sub, &[k, c1]));
        g.patch(k, smallvec![p0, k_sub]);
        let w = g.placeholder(VgOp::Mu, 1, Some(*SYM_W));
        g.patch(w, smallvec![w0, w]);
        let exit = if strict {
            g.add(n_kids(VgOp::SetLt, &[k, cb]))
        } else {
            let lt = g.add(n_kids(VgOp::SetLt, &[cb, k]));
            g.add(n_kids(VgOp::Xor, &[lt, c1]))
        };
        let eta = g.add(n_full(VgOp::Eta, 1, "w", &[exit, w]));
        assert_eq!(prove(&g, eta, w0, 1 << 16), want);
    }
}

#[test]
fn choice_with_holding_condition_and_disjoint_joins() {
    // Holding condition
    {
        let mut g = Graph::new();
        let x = g.add(n_imm(VgOp::Param, 0));
        let y = g.add(n_imm(VgOp::Param, 1));
        let p2 = g.add(n_imm(VgOp::Param, 2));
        let c7 = g.add(n_imm(VgOp::Const, 7));
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let c = g.add(n_kids(VgOp::SetEq, &[p2, c7]));
        let ch = g.add(n_kids(VgOp::Choice, &[c1, x, c, y]));
        assert!(prove(&g, ch, x, 1 << 16));
        assert!(!prove(&g, ch, y, 1 << 16));
    }

    // Materialized comparison in loop
    {
        let mut g = Graph::new();
        let c0 = g.add(n_imm(VgOp::Const, 0));
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let p0 = g.add(n(VgOp::Param));
        let y = g.add(n_imm(VgOp::Param, 1));
        let nv = g.add(n_imm(VgOp::Param, 2));
        let x = g.placeholder(VgOp::Mu, 1, None);
        let sum = g.add(n_kids(VgOp::Add, &[x, y]));
        g.patch(x, smallvec![p0, sum]);
        let exit = g.add(n_kids(VgOp::SetGe, &[x, nv]));
        let x_neg = g.add(n_kids(VgOp::SetLt, &[x, c0]));
        let out = |g: &mut Graph, v: VgNodeId| {
            let ne = g.add(n_kids(VgOp::SetNe, &[x_neg, v]));
            g.add(n_full(VgOp::Eta, 1, "", &[exit, ne]))
        };
        let lt = g.add(n_kids(VgOp::SetLt, &[sum, x]));
        let a = out(&mut g, lt);
        let g10 = g.add(n_kids(VgOp::Gamma, &[lt, c1, c0]));
        let o_g10 = out(&mut g, g10);
        assert!(prove(&g, a, o_g10, 1 << 16));

        let nlt = g.add(n_kids(VgOp::Xor, &[lt, c1]));
        let o_nlt = out(&mut g, nlt);
        let g01 = g.add(n_kids(VgOp::Gamma, &[lt, c0, c1]));
        let o_g01 = out(&mut g, g01);
        assert!(prove(&g, o_nlt, o_g01, 1 << 16));
        assert!(!prove(&g, a, o_g01, 1 << 16));

        let o_sum = out(&mut g, sum);
        let gs10 = g.add(n_kids(VgOp::Gamma, &[sum, c1, c0]));
        let o_gs10 = out(&mut g, gs10);
        assert!(!prove(&g, o_sum, o_gs10, 1 << 16));
    }

    // Disjoint exits join
    {
        let mut g = Graph::new();
        let x = g.add(n_imm(VgOp::Param, 0));
        let base = g.add(n_imm(VgOp::Param, 1));
        let zero = g.add(n_imm(VgOp::Const, 0));
        let one = g.add(n_imm(VgOp::Const, 1));
        let three = g.add(n_imm(VgOp::Const, 3));
        let none = g.add(n(VgOp::None));
        let w = g.add(n(VgOp::World0));
        let v1 = g.add(n_kids(VgOp::Add, &[x, one]));
        let v2 = g.add(n_kids(VgOp::Mul, &[x, three]));
        let c1 = g.add(n_kids(VgOp::SetLt, &[x, zero]));
        let c2 = g.add(n_kids(VgOp::SetEq, &[x, zero]));
        let c3 = g.add(n_kids(VgOp::SetLt, &[zero, x]));
        let store = |g: &mut Graph, v: VgNodeId| {
            let s = g.add(n_kids(VgOp::Store, &[w, base, zero, v, none]));
            g.add(n_full(VgOp::Proj, 1, "", &[s]))
        };
        let s1 = store(&mut g, v1);
        let s2 = store(&mut g, v2);
        let split = g.add(n_full(VgOp::Choice, 0, "w", &[c1, s1, c2, s2, c3, w]));
        let c12 = g.add(n_kids(VgOp::Or, &[c1, c2]));
        let c21 = g.add(n_kids(VgOp::Or, &[c2, c1]));
        let c13 = g.add(n_kids(VgOp::Or, &[c1, c3]));
        let g1 = g.add(n_kids(VgOp::Gamma, &[c1, v1, v2]));
        let sg1 = store(&mut g, g1);
        let j1 = g.add(n_full(VgOp::Choice, 0, "w", &[c12, sg1, c3, w]));
        assert!(prove(&g, split, j1, 1 << 16));

        let g2 = g.add(n_kids(VgOp::Gamma, &[c2, v2, v1]));
        let sg2 = store(&mut g, g2);
        let j2 = g.add(n_full(VgOp::Choice, 0, "w", &[c3, w, c21, sg2]));
        assert!(prove(&g, split, j2, 1 << 16));

        let g_swap = g.add(n_kids(VgOp::Gamma, &[c1, v2, v1]));
        let sg_swap = store(&mut g, g_swap);
        let j3 = g.add(n_full(VgOp::Choice, 0, "w", &[c12, sg_swap, c3, w]));
        assert!(!prove(&g, split, j3, 1 << 16));

        let j4 = g.add(n_full(VgOp::Choice, 0, "w", &[c13, sg1, c2, w]));
        assert!(!prove(&g, split, j4, 1 << 16));
    }
}

// ---------------------------------------------------------------------------
// ranges_test.go ports
// ---------------------------------------------------------------------------

struct RangeGraph {
    g: Graph,
    x: VgNodeId,
}

impl RangeGraph {
    fn new() -> Self {
        let mut g = Graph::new();
        let nv = g.add(n_imm(VgOp::Param, 0));
        let p1 = g.add(n_imm(VgOp::Param, 1));
        let c0 = g.add(n_imm(VgOp::Const, 0));
        let c1 = g.add(n_imm(VgOp::Const, 1));
        let k = g.placeholder(VgOp::Mu, 1, None);
        let knext = g.add(n_kids(VgOp::Add, &[k, c1]));
        g.patch(k, smallvec![c0, knext]);
        let acc = g.placeholder(VgOp::Mu, 1, None);
        let anext = g.add(n_kids(VgOp::Mul, &[acc, nv]));
        g.patch(acc, smallvec![p1, anext]);
        let exit = g.add(n_kids(VgOp::SetLt, &[nv, k]));
        let x = g.add(n_full(VgOp::Eta, 1, "", &[exit, acc]));
        Self { g, x }
    }

    fn c(&mut self, v: u64) -> VgNodeId {
        self.g.add(n_imm(VgOp::Const, v))
    }

    fn op(&mut self, op: VgOp, a: VgNodeId, b: VgNodeId) -> VgNodeId {
        self.g.add(n_kids(op, &[a, b]))
    }

    fn not(&mut self, a: VgNodeId) -> VgNodeId {
        let one = self.c(1);
        self.op(VgOp::Xor, a, one)
    }

    fn ult(&mut self, a: VgNodeId, b: VgNodeId) -> VgNodeId {
        let sb = self.c(SIGN_BIT);
        let xa = self.op(VgOp::Xor, a, sb);
        let xb = self.op(VgOp::Xor, b, sb);
        self.op(VgOp::SetLt, xa, xb)
    }
}

#[test]
fn range_tests_of_one_value_meet() {
    let mut r = RangeGraph::new();
    let x = r.x;

    // bounds against difference
    let c5 = r.c(5);
    let c6 = r.c(6);
    let c9 = r.c(9);
    let lt5 = r.op(VgOp::SetLt, x, c5);
    let ge5 = r.not(lt5);
    let le9 = r.op(VgOp::SetLe, x, c9);
    let bounds = r.op(VgOp::And, ge5, le9);
    let xm5 = r.op(VgOp::Sub, x, c5);
    let diff5 = r.ult(xm5, c5);
    let diff6 = r.ult(xm5, c6);
    assert!(prove(&r.g, bounds, diff5, 1 << 16));
    assert!(!prove(&r.g, bounds, diff6, 1 << 16));

    // equalities against unsigned bound
    let c0 = r.c(0);
    let c1 = r.c(1);
    let c2 = r.c(2);
    let c3 = r.c(3);
    let eq0 = r.op(VgOp::SetEq, x, c0);
    let eq1 = r.op(VgOp::SetEq, x, c1);
    let eq01 = r.op(VgOp::Or, eq0, eq1);
    let ult2 = r.ult(x, c2);
    let ult3 = r.ult(x, c3);
    assert!(prove(&r.g, eq01, ult2, 1 << 16));
    assert!(!prove(&r.g, eq01, ult3, 1 << 16));

    // offset equality
    let xp3 = r.op(VgOp::Add, x, c3);
    let off_eq = r.op(VgOp::SetEq, xp3, c5);
    let eq2 = r.op(VgOp::SetEq, x, c2);
    let eq3 = r.op(VgOp::SetEq, x, c3);
    assert!(prove(&r.g, off_eq, eq2, 1 << 16));
    assert!(!prove(&r.g, off_eq, eq3, 1 << 16));

    // whitespace chain
    let c32 = r.c(32);
    let c10 = r.c(10);
    let c13 = r.c(13);
    let eq32 = r.op(VgOp::SetEq, x, c32);
    let eq9 = r.op(VgOp::SetEq, x, c9);
    let eq10 = r.op(VgOp::SetEq, x, c10);
    let eq13 = r.op(VgOp::SetEq, x, c13);
    let o1 = r.op(VgOp::Or, eq32, eq9);
    let o2 = r.op(VgOp::Or, eq10, eq13);
    let ws1 = r.op(VgOp::Or, o1, o2);
    let xm9 = r.op(VgOp::Sub, x, c9);
    let rng2 = r.ult(xm9, c2);
    let rng3 = r.ult(xm9, c3);
    let o3 = r.op(VgOp::Or, eq13, rng2);
    let ws2 = r.op(VgOp::Or, o3, eq32);
    let o4 = r.op(VgOp::Or, eq13, rng3);
    let ws_bad = r.op(VgOp::Or, o4, eq32);
    assert!(prove(&r.g, ws1, ws2, 1 << 16));
    assert!(!prove(&r.g, ws1, ws_bad, 1 << 16));

    // signed against unsigned
    let lt0 = r.op(VgOp::SetLt, x, c0);
    let csb_m1 = r.c(SIGN_BIT - 1);
    let csb = r.c(SIGN_BIT);
    let u_ok = r.ult(csb_m1, x);
    let u_bad = r.ult(csb, x);
    assert!(prove(&r.g, lt0, u_ok, 1 << 16));
    assert!(!prove(&r.g, lt0, u_bad, 1 << 16));
}

#[test]
fn choice_splits_pair_pinned_to_values_and_branch_chain() {
    let mut r = RangeGraph::new();
    let x = r.x;
    let c0 = r.c(0);
    let c1 = r.c(1);
    let c2 = r.c(2);
    let c3 = r.c(3);
    let c70 = r.c(70);
    let is0 = r.op(VgOp::SetEq, x, c0);
    let is1 = r.op(VgOp::SetEq, x, c1);
    let nis0 = r.not(is0);
    let nis1 = r.not(is1);
    let other = r.op(VgOp::And, nis0, nis1);
    let not0_is1 = r.op(VgOp::And, nis0, is1);
    let cases = r.g.add(n_kids(VgOp::Choice, &[is0, c0, not0_is1, c1, other, c70]));
    let small = r.ult(x, c2);
    let nsmall = r.not(small);
    let merged = r.g.add(n_kids(VgOp::Choice, &[small, x, nsmall, c70]));
    assert!(prove(&r.g, cases, merged, 1 << 16));

    let one_minus_x = r.op(VgOp::Sub, c1, x);
    let bad1 = r.g.add(n_kids(VgOp::Choice, &[small, one_minus_x, nsmall, c70]));
    assert!(!prove(&r.g, cases, bad1, 1 << 16));

    let wide = r.ult(x, c3);
    let nwide = r.not(wide);
    let bad2 = r.g.add(n_kids(VgOp::Choice, &[wide, x, nwide, c70]));
    assert!(!prove(&r.g, cases, bad2, 1 << 16));

    // Branch chain character class
    let c32 = r.c(32);
    let c9 = r.c(9);
    let c14 = r.c(14);
    let c5 = r.c(5);
    let c6 = r.c(6);
    let eq32 = r.op(VgOp::SetEq, x, c32);
    let lt9 = r.op(VgOp::SetLt, x, c9);
    let lt14 = r.op(VgOp::SetLt, x, c14);
    let g_inner = r.g.add(n_kids(VgOp::Gamma, &[lt9, c0, lt14]));
    let chain = r.g.add(n_kids(VgOp::Gamma, &[eq32, c1, g_inner]));
    let xm9 = r.op(VgOp::Sub, x, c9);
    let rng5 = r.ult(xm9, c5);
    let rng6 = r.ult(xm9, c6);
    let ranges = r.op(VgOp::Or, eq32, rng5);
    let wider = r.op(VgOp::Or, eq32, rng6);
    assert!(prove(&r.g, chain, ranges, 1 << 16));
    assert!(!prove(&r.g, chain, wider, 1 << 16));
}

#[test]
fn value_set_operations() {
    let top = u64::MAX;
    let s = ValueSet(smallvec![
        Interval { lo: 0, hi: 3 },
        Interval { lo: 10, hi: 10 },
        Interval { lo: top - 1, hi: top },
    ]);
    let comp = s.complement();
    assert_eq!(comp.0.as_slice(), &[
        Interval { lo: 4, hi: 9 },
        Interval { lo: 11, hi: top - 2 },
    ]);
    let shifted = s.shift(2);
    assert_eq!(shifted.0.as_slice(), &[
        Interval { lo: 0, hi: 5 },
        Interval { lo: 12, hi: 12 },
    ]);
    let cyc = s.cyclic();
    assert_eq!(cyc.len(), 2);
    assert_eq!(cyc[0], Interval { lo: top - 1, hi: 3 });
    let u = s.union(&ValueSet::single(4, 9));
    assert_eq!(u.len(), 2);
    assert_eq!(u.0[0], Interval { lo: 0, hi: 10 });
    let vs = ValueSet::single(7, 9).values(4).unwrap();
    assert_eq!(vs.as_slice(), &[7, 8, 9]);
    assert!(ValueSet::single(7, 11).values(4).is_none());
}

// ---------------------------------------------------------------------------
// rounds_test.go ports (including real HILVG1 fixtures!)
// ---------------------------------------------------------------------------

fn load_fixture(name: &str) -> (Graph, VgNodeId, VgNodeId) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (g, rest) = decode(&bytes).expect("decode fixture");
    let (ra, rest) = read_uvarint(rest).expect("root a");
    let (rb, rest) = read_uvarint(rest).expect("root b");
    assert!(rest.is_empty());
    (g, VgNodeId::from_u32(ra as u32), VgNodeId::from_u32(rb as u32))
}

fn outcome_plus_one(g: &Graph, b: VgNodeId) -> (Graph, VgNodeId) {
    let out = g.node(b);
    assert_eq!(out.op, VgOp::Outcome);
    assert_eq!(out.kids.len(), 3);
    let mut bad = g.clone();
    let one = bad.add(n_imm(VgOp::Const, 1));
    let v = bad.add(n_kids(VgOp::Add, &[out.kids[1], one]));
    let nb = bad.add(n_kids(VgOp::Outcome, &[out.kids[0], v, out.kids[2]]));
    (bad, nb)
}

#[test]
fn prove_runs_rules_to_fixpoint() {
    let mut g = Graph::new();
    let c0 = g.add(n_imm(VgOp::Const, 0));
    let c1 = g.add(n_imm(VgOp::Const, 1));
    let c3 = g.add(n_imm(VgOp::Const, 3));
    let c10 = g.add(n_imm(VgOp::Const, 10));
    let exit = |g: &mut Graph, k, bound| {
        let lt = g.add(n_kids(VgOp::SetLt, &[k, bound]));
        g.add(n_kids(VgOp::Xor, &[lt, c1]))
    };
    let counter = |g: &mut Graph| {
        let k = g.placeholder(VgOp::Mu, 1, None);
        let knext = g.add(n_kids(VgOp::Add, &[k, c1]));
        g.patch(k, smallvec![c0, knext]);
        k
    };
    let x = g.add(n(VgOp::Param));
    let j = counter(&mut g);
    let m = counter(&mut g);
    let ex1 = exit(&mut g, j, c10);
    let bound = g.add(n_full(VgOp::Eta, 1, "", &[ex1, m]));

    let k = counter(&mut g);
    let acc = g.placeholder(VgOp::Mu, 1, None);
    let a3 = g.add(n_kids(VgOp::Mul, &[acc, c3]));
    let anext = g.add(n_kids(VgOp::Xor, &[a3, k]));
    g.patch(acc, smallvec![x, anext]);
    let ex2 = exit(&mut g, k, bound);
    let a = g.add(n_full(VgOp::Eta, 1, "", &[ex2, acc]));

    let mut s = x;
    for i in 0..10u64 {
        let ci = g.add(n_imm(VgOp::Const, i));
        let s3 = g.add(n_kids(VgOp::Mul, &[s, c3]));
        s = g.add(n_kids(VgOp::Xor, &[s3, ci]));
    }
    let (ok, st) = prove_with_stats(&g, a, s, 1 << 16);
    assert!(ok, "chained loops not proved: {st:?}");
    assert!(st.rounds > 16, "expected >16 rounds, got {}", st.rounds);
    let sp1 = g.add(n_kids(VgOp::Add, &[s, c1]));
    assert!(!prove(&g, a, sp1, 1 << 16));
}

#[test]
fn fixture_loopnest_machine_positive_and_negative() {
    let (g, a, b) = load_fixture("loopnest_machine.vg");
    let (ok, st) = prove_with_stats(&g, a, b, 1 << 16);
    assert!(ok, "loop nest not proved: {st:?}");

    // Mutate one lifted use of bound 64 -> 65 and verify rejection.
    let mut bad = g.clone();
    let mut changed = false;
    for i in (a.as_usize() + 1)..=b.as_usize() {
        if changed {
            break;
        }
        let kids = bad.nodes[i].kids.clone();
        for (k, &kid) in kids.iter().enumerate() {
            if kid <= a
                && bad.nodes[kid.as_usize()].op == VgOp::Const
                && bad.nodes[kid.as_usize()].imm == 64
            {
                let new_c = VgNodeId::from_u32(bad.nodes.len() as u32);
                bad.nodes.push(n_imm(VgOp::Const, 65));
                bad.nodes[i].kids[k] = new_c;
                changed = true;
                break;
            }
        }
    }
    assert!(changed, "no lifted use of bound 64");
    assert!(!prove(&bad, a, b, 1 << 16));
}

#[test]
fn fixture_staged_memory_positive_and_negative() {
    let (g, a, b) = load_fixture("staged_memory.vg");
    let (ok, st) = prove_with_stats(&g, a, b, 1 << 16);
    assert!(ok, "staged memory not proved: {st:?}");

    let (bad, bb) = outcome_plus_one(&g, b);
    assert!(!prove(&bad, a, bb, 1 << 16));
}

#[test]
fn fixture_string_equals_aarch64_positive_and_negative() {
    let (g, a, b) = load_fixture("equals_aarch64.vg");
    let (ok, st) = prove_with_stats(&g, a, b, 1 << 16);
    assert!(ok, "std::string::equals not proved: {st:?}");

    let mut bad = g.clone();
    let mut changed = false;
    for i in (a.as_usize() + 1)..=b.as_usize() {
        if bad.nodes[i].op == VgOp::Or
            && bad.nodes[i].kids.len() == 2
            && bad.nodes[bad.nodes[i].kids[0].as_usize()].op == VgOp::Xor
            && bad.nodes[bad.nodes[i].kids[1].as_usize()].op == VgOp::Xor
        {
            bad.nodes[i].op = VgOp::And;
            changed = true;
        }
    }
    assert!(changed, "no lifted disjunction of two negations");
    assert!(!prove(&bad, a, b, 1 << 16));
}

#[test]
fn fixture_collections_machine_positive_and_negative() {
    let (g, a, b) = load_fixture("collections_machine.vg");
    let (ok, st) = prove_with_stats(&g, a, b, 1 << 16);
    assert!(ok, "collections main not proved: {st:?}");

    let (bad, bb) = outcome_plus_one(&g, b);
    assert!(!prove(&bad, a, bb, 1 << 16));
}

#[test]
fn fingerprint_proofs_keep_distinct_atoms_in_long_terms() {
    let mut w = FpScratch::default();
    for depth in [7usize, 9, 7] {
        let mut terms = Vec::new();
        let mut add = |op: FpOp, a: i32, b: i32, val: u64| -> u32 {
            let id = terms.len() as u32;
            terms.push(FpTerm {
                op,
                a,
                b,
                c: -1,
                val,
                sig: [0; 8],
                bitwise: false,
            });
            id
        };
        let x = add(FpOp::Atom, -1, -1, 100);
        let y = add(FpOp::Atom, -1, -1, 200);
        let zero = add(FpOp::Const, -1, -1, 0);
        let mut mask = add(FpOp::Andn, x as i32, zero as i32, 0);
        for _ in 0..depth {
            mask = add(FpOp::Or, mask as i32, mask as i32, 0);
        }
        let lhs = add(FpOp::Set, mask as i32, zero as i32, 0);
        let same = add(FpOp::Set, zero as i32, mask as i32, 0);
        let mask_or_y = add(FpOp::Or, mask as i32, y as i32, 0);
        let other = add(FpOp::Set, zero as i32, mask_or_y as i32, 0);
        assert!(w.fp_equal(&terms, lhs, same));
        assert!(!w.fp_equal(&terms, lhs, other));
    }
}

#[test]
fn known_bits_equal_arms_xor_cancel_shift_counts_and_masks() {
    let mut g = Graph::new();
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let w = g.add(n(VgOp::World0));
    let c0 = g.add(n_imm(VgOp::Const, 0));
    let c63 = g.add(n_imm(VgOp::Const, 63));
    let c255 = g.add(n_imm(VgOp::Const, 255));
    let c42 = g.add(n_imm(VgOp::Const, 42));

    // known_bits: loadb & 0xff == loadb
    let lb = g.add(n_kids(VgOp::LoadB, &[w, x, c0]));
    let lb_masked = g.add(n_kids(VgOp::And, &[lb, c255]));
    assert!(prove(&g, lb_masked, lb, 1 << 12));

    // equal_arms: gamma(x == 0, 64, clz(x)) == clz(x)
    let clz_x = g.add(n_kids(VgOp::Clz, &[x]));
    let eq0 = g.add(n_kids(VgOp::SetEq, &[x, c0]));
    let c64 = g.add(n_imm(VgOp::Const, 64));
    let g_clz = g.add(n_kids(VgOp::Gamma, &[eq0, c64, clz_x]));
    assert!(prove(&g, g_clz, clz_x, 1 << 12));

    // xor_cancel: (x ^ 42) ^ 42 == x
    let x1 = g.add(n_kids(VgOp::Xor, &[x, c42]));
    let x2 = g.add(n_kids(VgOp::Xor, &[x1, c42]));
    assert!(prove(&g, x2, x, 1 << 12));

    // shift_counts: shl(x, y) == shl(x, y & 63)
    let s1 = g.add(n_kids(VgOp::Shl, &[x, y]));
    let y63 = g.add(n_kids(VgOp::And, &[y, c63]));
    let s2 = g.add(n_kids(VgOp::Shl, &[x, y63]));
    assert!(prove(&g, s1, s2, 1 << 12));

    // masks: (x | y) & 0xff == (x & 0xff) | (y & 0xff)
    let x_or_y = g.add(n_kids(VgOp::Or, &[x, y]));
    let m1 = g.add(n_kids(VgOp::And, &[x_or_y, c255]));
    let xm = g.add(n_kids(VgOp::And, &[x, c255]));
    let ym = g.add(n_kids(VgOp::And, &[y, c255]));
    let m2 = g.add(n_kids(VgOp::Or, &[xm, ym]));
    assert!(prove(&g, m1, m2, 1 << 12));
}

#[test]
fn slot_forwarding_and_vector_fill_copy() {
    let mut g = Graph::new();
    let w0 = g.add(n(VgOp::World0));
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let c0 = g.add(n_imm(VgOp::Const, 0));
    let c1 = g.add(n_imm(VgOp::Const, 1));
    let c4 = g.add(n_imm(VgOp::Const, 4));
    let c8 = g.add(n_imm(VgOp::Const, 8));
    let none = g.add(n(VgOp::None));

    // SlotStore / SlotLoad forwarding & collapse
    let w1 = g.add(n_kids(VgOp::SlotStore, &[w0, c0, x]));
    let w2 = g.add(n_kids(VgOp::SlotStore, &[w1, c8, y]));
    let l0 = g.add(n_kids(VgOp::SlotLoad, &[w2, c0]));
    let l8 = g.add(n_kids(VgOp::SlotLoad, &[w2, c8]));
    assert!(prove(&g, l0, x, 1 << 12));
    assert!(prove(&g, l8, y, 1 << 12));
    assert!(!prove(&g, l0, y, 1 << 12));

    // Vector fill forwarding
    let alloc = g.add(n_kids(VgOp::Alloc, &[w0, c4, none, none, none]));
    let dst = g.add(n_kids(VgOp::Proj, &[alloc]));
    let wa = g.add(n_full(VgOp::Proj, 1, "", &[alloc]));
    let fill = g.add(n_full(VgOp::Vector, 0, "fill:", &[wa, dst, none, x, c4]));
    let wf = g.add(n_full(VgOp::Proj, 1, "", &[fill]));
    let l_in = g.add(n_kids(VgOp::Load, &[wf, dst, c1]));
    let l_out = g.add(n_kids(VgOp::Load, &[wf, dst, c4]));
    let l_before = g.add(n_kids(VgOp::Load, &[wa, dst, c4]));
    assert!(prove(&g, l_in, x, 1 << 12));
    assert!(prove(&g, l_out, l_before, 1 << 12));
    assert!(!prove(&g, l_out, x, 1 << 12));
}

#[test]
fn reachable_subgraph_prunes_dead_nodes() {
    let mut g = Graph::new();
    let x = g.add(n_imm(VgOp::Param, 0));
    let y = g.add(n_imm(VgOp::Param, 1));
    let dead = g.add(n_kids(VgOp::Mul, &[x, y]));
    let _ = dead;
    let c0 = g.add(n_imm(VgOp::Const, 0));
    let a = g.add(n_kids(VgOp::Add, &[x, c0]));
    let (sub, roots) = g.reachable(&[a, x]);
    assert_eq!(sub.len(), 3); // x, c0, a (not y or dead)
    assert!(prove(&sub, roots[0], roots[1], 1 << 10));
}

proptest::proptest! {
    #[test]
    fn prop_value_set_boolean_algebra(
        a_lo in 0u64..1000,
        a_w in 0u64..200,
        b_lo in 0u64..1000,
        b_w in 0u64..200,
        shift in proptest::prelude::any::<u64>(),
    ) {
        let a = ValueSet::single(a_lo, a_lo + a_w);
        let b = ValueSet::single(b_lo, b_lo + b_w);
        // Double complement is identity.
        proptest::prop_assert_eq!(a.complement().complement(), a.clone());
        // De Morgan: !(a | b) == !a & !b.
        proptest::prop_assert_eq!(a.union(&b).complement(), a.complement().intersect(&b.complement()));
        // Shift roundtrip modulo 2^64.
        proptest::prop_assert_eq!(a.shift(shift).shift(shift.wrapping_neg()), a);
    }

    #[test]
    fn prop_codec_roundtrip(
        imm1 in proptest::prelude::any::<u64>(),
        imm2 in proptest::prelude::any::<u64>(),
    ) {
        let mut g = Graph::new();
        let a = g.add(n_imm(VgOp::Const, imm1));
        let b = g.add(n_imm(VgOp::Const, imm2));
        let s1 = g.add(n_kids(VgOp::Add, &[a, b]));
        let s2 = g.add(n_kids(VgOp::Add, &[b, a]));
        let payload = encode_proof(&g, s1, s2);
        proptest::prop_assert_eq!(verify_proof(&payload, 1 << 10), Ok(()));
    }
}
