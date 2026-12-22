use std::time::Instant;

use crate::bdd::bdd_eval_expr;
use crate::*;

/// Deterministic SplitMix64 PRNG for ported unit tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn int_n(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn random_expr(r: &mut Rng, depth: usize) -> Expr {
    if depth == 0 || r.int_n(3) == 0 {
        if r.int_n(2) == 0 {
            return Expr::var(r.int_n(2) as u32);
        }
        return Expr::const_val(r.int_n(32));
    }
    let a = random_expr(r, depth - 1);
    let b = random_expr(r, depth - 1);
    match r.int_n(8) {
        0 => Expr::add(a, b),
        1 => Expr::sub(a, b),
        2 => Expr::and(a, b),
        3 => Expr::or(a, b),
        4 => Expr::xor(a, b),
        5 => Expr::mul(a, Expr::const_val(r.int_n(16))),
        6 => Expr::shl(a, r.int_n(64)),
        _ => Expr::sar(a, r.int_n(64)),
    }
}

// =========================================================================
// Ported from internal/bv/bv_test.go
// =========================================================================

#[test]
fn test_prover_never_claims_false_equality() {
    let mut r = Rng::new(42);
    let inputs: [[u64; 2]; 7] = [
        [0, 0],
        [1, 2],
        [3, 5],
        [8, 13],
        [0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA],
        [u64::MAX, 1],
        [0x8000_0000_0000_0000, 7],
    ];
    for _ in 0..200 {
        let left = random_expr(&mut r, 3);
        let right = random_expr(&mut r, 3);
        if !prove_equal(&left, &right, 100_000) {
            continue;
        }
        for args in inputs {
            assert_eq!(
                eval(&left, &args),
                eval(&right, &args),
                "BDD claimed equality but concrete evaluation differs: inputs={args:?}"
            );
        }
    }
}

#[test]
fn test_prover_reflexive() {
    let mut r = Rng::new(7);
    for _ in 0..100 {
        let expr = random_expr(&mut r, 2);
        assert!(
            prove_equal(&expr, &expr, 1_000_000),
            "prover rejected reflexive equality for {expr:?}"
        );
    }
}

#[test]
fn test_comparisons_select_and_codec() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    assert!(prove_equal(
        &Expr::set_lt(x.clone(), y.clone()),
        &Expr::set_gt(y.clone(), x.clone()),
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::set_ge(x.clone(), y.clone()),
        &Expr::xor(Expr::set_lt(x.clone(), y.clone()), Expr::const_val(1)),
        1 << 16
    ));
    assert!(!prove_equal(
        &Expr::set_lt(x.clone(), y.clone()),
        &Expr::set_le(x.clone(), y.clone()),
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::select(Expr::const_val(0), x.clone(), y.clone()),
        &y,
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::select(x.clone(), y.clone(), y.clone()),
        &y,
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::select(
            Expr::set_ne(x.clone(), Expr::const_val(0)),
            y.clone(),
            Expr::const_val(5)
        ),
        &Expr::select(x.clone(), y.clone(), Expr::const_val(5)),
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::mul_hi(x.clone(), Expr::const_val(1 << 62)),
        &Expr::sar(x.clone(), 2),
        1 << 18
    ));

    let e = Expr::select(
        Expr::set_le(x.clone(), Expr::add(y.clone(), Expr::const_val(!6u64))),
        Expr::mul_hi(x.clone(), Expr::const_val(7)),
        Expr::not(Expr::shl(y.clone(), 3)),
    );
    let encoded = e.encode();
    let back = decode(&encoded).expect("codec round trip decode");
    assert_eq!(back.encode(), encoded, "codec round trip changed encoding");
    assert!(
        prove_equal(&e, &back, 1 << 18),
        "codec round trip changed semantics"
    );
    assert!(
        decode(&[Op::Add as u8, Op::Var as u8]).is_err(),
        "truncated expression decoded"
    );
    assert!(
        !prove_equal(&x, &y, 1 << 10),
        "distinct variables proved equal"
    );
}

#[test]
fn test_arithmetic_proofs_keep_exact_node_budget() {
    let x = Expr::var(0);
    // Under BCDD (1 unique terminal FALSE + O(1) complemented edges + top-bit carry elision),
    // exact node budgets are strictly tighter than uncomplemented ROBDDs:
    // - 1 terminal + 64 var nodes = 65 nodes (Go: 66)
    // - multiply-two-bits: 65 + 1 XOR node at bit 63 = 66 nodes (Go: 69)
    // - sign: 65 nodes (Go: 130 — 2x smaller via free complemented edges)
    let cases = [
        (
            "doubling",
            Expr::add(x.clone(), x.clone()),
            Expr::shl(x.clone(), 1),
            65,
        ),
        (
            "multiply-zero",
            Expr::mul(x.clone(), Expr::const_val(0)),
            Expr::const_val(0),
            65,
        ),
        (
            "multiply-top-bit",
            Expr::mul(x.clone(), Expr::const_val(1 << 63)),
            Expr::shl(x.clone(), 63),
            65,
        ),
        (
            "multiply-two-bits",
            Expr::mul(x.clone(), Expr::const_val(1 | (1 << 63))),
            Expr::add(x.clone(), Expr::shl(x.clone(), 63)),
            66,
        ),
        (
            "multiply-high",
            Expr::mul_hi(x.clone(), Expr::const_val(1 << 62)),
            Expr::sar(x.clone(), 2),
            65,
        ),
        (
            "sign",
            Expr::set_lt(x.clone(), Expr::const_val(0)),
            Expr::and(Expr::sar(x.clone(), 63), Expr::const_val(1)),
            65,
        ),
    ];
    for (name, a, b, budget) in cases {
        assert!(
            prove_equal(&a, &b, budget),
            "{name}: identity did not fit at {budget} nodes"
        );
        assert!(
            !prove_equal(&a, &b, budget - 1),
            "{name}: identity proved below its {budget}-node budget"
        );
    }
}

#[test]
fn test_prover_remains_usable_at_node_limit() {
    let x = Expr::var(0);
    // 1 terminal + 64 input bits = 65 nodes fill this prover.
    let mut p = Prover::new(&x, 65).expect("one variable exceeded the node limit");
    // Distinct values must be rejected (both O(1) complement and node-allocating gates).
    assert!(!p.equal(&Expr::not(x.clone())));
    assert!(!p.equal(&Expr::and(x.clone(), Expr::shl(x.clone(), 1))));
    // Existing nodes remain reusable at the limit.
    assert!(p.equal(&Expr::xor(x.clone(), Expr::const_val(0))));
    assert!(p.equal(&Expr::not(Expr::not(x))));
}

#[test]
fn test_prover_keeps_gate_results_at_node_limit() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    let zero = |a: &Expr, b: &Expr| {
        Expr::xor(
            Expr::and(a.clone(), b.clone()),
            Expr::and(b.clone(), a.clone()),
        )
    };
    // 1 terminal + 128 input bits + 64 AND nodes = 193 nodes fill the prover.
    let mut p = Prover::new(&zero(&x, &y), 193).expect("commuted ANDs should share nodes");
    assert!(!p.equal(&Expr::or(x.clone(), y.clone())));
    assert!(!p.equal(&Expr::and(x.clone(), y.clone())));
    assert!(p.equal(&zero(&y, &x)));
}

#[test]
fn test_prover_reuses_nodes_after_arena_growth() {
    const PAIRS: usize = 8;
    let identity = |swapped: bool| {
        let mut e = Expr::const_val(0);
        for i in 0..PAIRS {
            let (a, b) = if swapped {
                (Expr::var((2 * i + 1) as u32), Expr::var((2 * i) as u32))
            } else {
                (Expr::var((2 * i) as u32), Expr::var((2 * i + 1) as u32))
            };
            e = Expr::or(
                e,
                Expr::xor(
                    Expr::and(a.clone(), b.clone()),
                    Expr::and(b, a),
                ),
            );
        }
        e
    };
    // 1 terminal + PAIRS * (128 input nodes + 64 AND nodes) = 1537 nodes.
    const BUDGET: usize = 1 + PAIRS * 192;
    let target = identity(false);
    assert!(
        Prover::new(&target, BUDGET - 1).is_none(),
        "proof fit below the required node budget"
    );
    let mut p = Prover::new(&target, BUDGET).expect("proof did not fit exact budget");
    assert!(
        p.equal(&identity(true)),
        "could not reuse nodes at exact budget after arena growth"
    );
}

#[test]
fn test_released_prover_does_not_leak_nodes_across_proofs() {
    let x = Expr::var(0);
    // x & (x << 1) allocates 63 AND nodes on top of 65 = 128 nodes.
    let expr_a = Expr::and(x.clone(), Expr::shl(x.clone(), 1));
    let mut p = Prover::new(&expr_a, 128).expect("and-shift did not fit its node budget");
    p.release();

    let mut q = Prover::new(&x, 65).expect("variable did not fit its node budget");
    assert!(!p.equal(&expr_a), "released prover still accepted a proof");
    // Must not reuse nodes from the prior released prover to fit under 65.
    assert!(
        !q.equal(&Expr::or(x.clone(), expr_a)),
        "new prover used prior nodes to exceed its budget"
    );
    assert!(
        q.equal(&Expr::or(x, Expr::const_val(0))),
        "rejected candidate made the new prover unusable"
    );
}

#[test]
fn test_one_shot_proofs_keep_independent_node_budgets() {
    std::thread::scope(|s| {
        for v in [0u32, 2, 7, 16] {
            s.spawn(move || {
                let x = Expr::var(v);
                let y = Expr::var(v + 1);
                let identity = Expr::xor(
                    Expr::and(x.clone(), y.clone()),
                    Expr::and(y.clone(), x.clone()),
                );
                for _ in 0..3 {
                    assert!(prove_equal(&identity, &Expr::const_val(0), 193));
                    assert!(!prove_equal(&identity, &Expr::const_val(0), 192));
                    let or = Expr::or(x.clone(), y.clone());
                    let and = Expr::and(x.clone(), y.clone());
                    assert!(!prove_equal(&or, &and, 1 << 10));
                    assert!(prove_equal(&and, &Expr::and(y.clone(), x.clone()), 1 << 10));
                }
            });
        }
    });
}

#[test]
fn test_prover_checks_variable_after_shared_dag() {
    let mut a = Expr::var(0);
    let mut b = Expr::var(0);
    for _ in 0..40 {
        let next_a = Expr::and(a.clone(), b.clone());
        let next_b = Expr::or(a, b);
        a = next_a;
        b = next_b;
    }
    let mut p = Prover::new(&Expr::shl(Expr::var(0), 1), 200)
        .expect("shift did not fit the proof budget");
    assert!(
        p.equal(&Expr::shl(a, 1)),
        "could not prove the shared DAG is the same input"
    );
    // Without the variable check, stride 1 could alias shift of v1 to high 63 bits of v0.
    assert!(
        !p.equal(&Expr::select(
            Expr::const_val(0),
            b,
            Expr::shl(Expr::var(1), 1)
        )),
        "accepted a variable outside the prover's interleaving"
    );
}

#[test]
fn test_shared_bdd_operands_keep_exact_budget() {
    let make_and = || Expr::and(Expr::var(0), Expr::var(1));
    let a = make_and();
    for expr in [
        Expr::xor(a.clone(), a),
        Expr::xor(make_and(), make_and()),
    ] {
        assert!(prove_equal(&expr, &Expr::const_val(0), 193));
        assert!(!prove_equal(&expr, &Expr::const_val(0), 192));
    }
}

#[test]
fn test_bdd_encoding_matches_eval() {
    let mut r = Rng::new(0x0309);
    let x = Expr::var(0);
    let y = Expr::var(1);
    let z = Expr::var(2);
    let mut consts = vec![
        0u64,
        1,
        2,
        3,
        7,
        10,
        1 << 62,
        1 << 63,
        u64::MAX,
        !2u64,
        0x5555_5555_5555_5555,
    ];
    for _ in 0..4 {
        consts.push(r.next_u64());
    }
    let mut exprs = vec![
        Expr::add(x.clone(), y.clone()),
        Expr::sub(x.clone(), y.clone()),
        Expr::and(x.clone(), y.clone()),
        Expr::or(x.clone(), y.clone()),
        Expr::xor(x.clone(), y.clone()),
        Expr::not(x.clone()),
        Expr::sub(x.clone(), x.clone()),
        Expr::sub(Expr::const_val(0), x.clone()),
        Expr::sub(x.clone(), Expr::const_val(0)),
        Expr::set_eq(x.clone(), y.clone()),
        Expr::set_ne(x.clone(), y.clone()),
        Expr::set_lt(x.clone(), y.clone()),
        Expr::set_le(x.clone(), y.clone()),
        Expr::set_gt(x.clone(), y.clone()),
        Expr::set_ge(x.clone(), y.clone()),
        Expr::select(x.clone(), y.clone(), z.clone()),
        Expr::select(
            Expr::set_lt(x.clone(), y.clone()),
            Expr::sub(x.clone(), y.clone()),
            Expr::sub(y.clone(), x.clone()),
        ),
        Expr::ctz(x.clone()),
    ];
    for n in 0..64u64 {
        exprs.push(Expr::shl(x.clone(), n));
        exprs.push(Expr::sar(x.clone(), n));
    }
    for (i, &c) in consts.iter().enumerate() {
        exprs.push(Expr::sub(x.clone(), Expr::const_val(c)));
        exprs.push(Expr::sub(Expr::const_val(c), x.clone()));
        exprs.push(Expr::set_lt(x.clone(), Expr::const_val(c)));
        exprs.push(Expr::set_eq(
            Expr::sub(x.clone(), Expr::const_val(c)),
            Expr::const_val(0),
        ));
        if i < 8 {
            exprs.push(Expr::mul(x.clone(), Expr::const_val(c)));
            exprs.push(Expr::mul(Expr::const_val(c), x.clone()));
        }
    }
    for c in [0u64, 1, 2, 3, 1 << 62] {
        exprs.push(Expr::mul_hi(x.clone(), Expr::const_val(c)));
        exprs.push(Expr::mul_hi(Expr::const_val(c), x.clone()));
        exprs.push(Expr::umul_hi(x.clone(), Expr::const_val(c)));
    }

    let small: Vec<u64> = (-16i64..16).map(|v| v as u64).collect();
    let mut words = vec![
        0u64,
        1,
        u64::MAX,
        1 << 63,
        (1 << 63) - 1,
        0x5555_5555_5555_5555,
    ];
    for _ in 0..64 {
        words.push(r.next_u64());
    }

    for e in &exprs {
        let mut arena = ExprArena::new();
        let id = arena.import_expr(e);
        let (d, w) =
            bdd_eval_expr(&arena, id, 3, 1 << 22).expect("op exceeded BDD budget in eval test");
        let is_select = e.op() == Op::SelectNZ;
        let dom = if is_select { &small[8..24] } else { &small[..] };
        let mut input = [0u64; 3];
        for &a in dom {
            for &b in dom {
                input[0] = a;
                input[1] = b;
                if !is_select {
                    assert_eq!(
                        d.eval_word(w, &input),
                        arena.eval(id, &input),
                        "op {:?} mismatch on {input:#x?}",
                        e.op()
                    );
                    continue;
                }
                for &c in dom {
                    input[2] = c;
                    assert_eq!(
                        d.eval_word(w, &input),
                        arena.eval(id, &input),
                        "SelectNZ mismatch on {input:#x?}"
                    );
                }
            }
        }
        for &a in &words {
            for k in 0..8 {
                input[0] = a;
                input[1] = words[(k * 7 + (a % 13) as usize) % words.len()];
                input[2] = words[k];
                assert_eq!(
                    d.eval_word(w, &input),
                    arena.eval(id, &input),
                    "op {:?} mismatch on {input:#x?}",
                    e.op()
                );
            }
        }
    }

    assert!(prove_equal(
        &Expr::sub(x.clone(), y.clone()),
        &Expr::add(
            x.clone(),
            Expr::add(Expr::not(y.clone()), Expr::const_val(1))
        ),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::sub(x.clone(), Expr::const_val(0)),
        &x,
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::set_eq(Expr::sub(x.clone(), y.clone()), Expr::const_val(0)),
        &Expr::set_eq(x, y),
        CLAIM_LIMIT
    ));
}

#[test]
fn test_equivalent_never_claims_false_equality() {
    let mut r = Rng::new(1705);
    let mut inputs: Vec<[u64; 2]> = (0..48)
        .map(|_| [r.next_u64(), r.next_u64() >> (r.int_n(64) as u32)])
        .collect();
    inputs[0] = [0, 0];
    inputs[1] = [u64::MAX, 1 << 63];

    let mut proved = 0usize;
    for _ in 0..3000 {
        let left = random_expr(&mut r, 3);
        let right = random_expr(&mut r, 3);
        let Some(rel) = equivalent(&left, &right, 1 << 16) else {
            continue;
        };
        proved += 1;
        for args in &inputs {
            assert_eq!(
                eval(&left, args),
                eval(&right, args),
                "{:?} proved {:?} = {:?}, differ on {args:#x?}",
                rel,
                left,
                right
            );
        }
    }
    assert!(proved > 0, "no random pair was proved equal");
}

#[test]
fn test_ctz_proofs() {
    let x = Expr::var(0);
    assert!(equivalent(&Expr::ctz(Expr::or(x.clone(), Expr::const_val(1))), &Expr::const_val(0), CLAIM_LIMIT).is_some());
    assert!(equivalent(&Expr::ctz(Expr::or(x.clone(), Expr::const_val(2))), &Expr::const_val(0), CLAIM_LIMIT).is_none());
    assert!(equivalent(&Expr::ctz(Expr::const_val(0)), &Expr::const_val(64), CLAIM_LIMIT).is_some());

    let shifted = Expr::shl(x.clone(), 3);
    let want = Expr::select(
        Expr::set_eq(shifted.clone(), Expr::const_val(0)),
        Expr::const_val(64),
        Expr::add(Expr::ctz(x.clone()), Expr::const_val(3)),
    );
    assert!(equivalent(&Expr::ctz(shifted), &want, CLAIM_LIMIT).is_some());

    for v in [0u64, 1, 2, 8, 1 << 63, 0xf0] {
        assert_eq!(eval(&Expr::ctz(x.clone()), &[v]), v.trailing_zeros() as u64);
    }

    let enc = Expr::ctz(Expr::or(x, Expr::const_val(1))).encode();
    let d = decode(&enc).expect("ctz decode");
    assert_eq!(d.encode(), enc);
}

// =========================================================================
// Ported from internal/bv/abstract_test.go
// =========================================================================

#[test]
fn test_products_abstracted() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    let z = Expr::var(2);
    let high = Expr::mul_hi(x.clone(), y.clone());
    let low = Expr::mul(x.clone(), y.clone());
    let merged = Expr::or(
        Expr::and(high.clone(), z.clone()),
        Expr::and(Expr::mul_hi(x.clone(), y.clone()), Expr::not(z.clone())),
    );
    assert!(prove_equal(&merged, &high, 1 << 12));
    assert!(prove_equal(
        &Expr::set_lt(Expr::xor(low.clone(), z.clone()), Expr::const_val(0)),
        &Expr::set_lt(
            Expr::xor(z, Expr::mul(x.clone(), y)),
            Expr::const_val(0)
        ),
        1 << 12
    ));
    assert!(!prove_equal(
        &Expr::and(high, Expr::const_val(1)),
        &Expr::and(low, Expr::const_val(1)),
        1 << 12
    ));
    assert!(prove_equal(
        &Expr::mul_hi(x, Expr::const_val(0)),
        &Expr::const_val(0),
        1 << 12
    ));
}

#[test]
fn test_shared_operands_abstracted() {
    let x = Expr::var(0);
    let q = Expr::sub(
        Expr::sar(
            Expr::mul_hi(x.clone(), Expr::const_val(4_153_837_486_827_862_103)),
            51,
        ),
        Expr::sar(
            Expr::sar(
                Expr::mul_hi(x.clone(), Expr::const_val(4_153_837_486_827_862_103)),
                51,
            ),
            63,
        ),
    );
    let p = Expr::mul(q.clone(), Expr::const_val(10_000_000_000_000_000));
    assert!(prove_equal(
        &Expr::set_eq(Expr::sub(x.clone(), p.clone()), Expr::const_val(0)),
        &Expr::set_eq(x.clone(), p.clone()),
        1 << 16
    ));
    assert!(prove_equal(
        &Expr::set_ne(Expr::sub(q.clone(), x.clone()), Expr::const_val(0)),
        &Expr::set_ne(x.clone(), q),
        1 << 16
    ));
    assert!(!prove_equal(
        &Expr::set_eq(Expr::sub(x.clone(), p.clone()), Expr::const_val(0)),
        &Expr::set_eq(x.clone(), Expr::add(p.clone(), Expr::const_val(1))),
        1 << 16
    ));
    assert!(!prove_equal(
        &Expr::set_lt(Expr::sub(x.clone(), p.clone()), Expr::const_val(0)),
        &Expr::set_lt(x, p),
        1 << 16
    ));
}

#[test]
fn test_abstracted_proofs_sound() {
    let mut r = Rng::new(1103);
    fn gen_expr(r: &mut Rng, depth: usize) -> Expr {
        if depth == 0 {
            if r.int_n(2) == 0 {
                return Expr::var(r.int_n(3) as u32);
            }
            return Expr::const_val(r.int_n(4));
        }
        let a = gen_expr(r, depth - 1);
        let b = gen_expr(r, depth - 1);
        match r.int_n(6) {
            0 => Expr::mul_hi(a, b),
            1 => Expr::mul(a, b),
            2 => Expr::and(a, b),
            3 => Expr::xor(a, b),
            4 => Expr::set_lt(a, b),
            _ => Expr::add(a, b),
        }
    }
    let inputs: [[u64; 3]; 5] = [
        [0, 0, 0],
        [1, 2, 3],
        [u64::MAX, 5, 1 << 63],
        [0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 7],
        [3, 1 << 32, (1 << 32) + 1],
    ];
    let mut proved = 0usize;
    for _ in 0..400 {
        let a = gen_expr(&mut r, 2);
        let b = gen_expr(&mut r, 2);
        if !prove_equal(&a, &b, 1 << 14) {
            continue;
        }
        proved += 1;
        for args in &inputs {
            assert_eq!(
                eval(&a, args),
                eval(&b, args),
                "claimed equal but differ on {args:?}"
            );
        }
    }
    assert!(proved > 0, "no random claim was proved");
}

// =========================================================================
// Ported from internal/bv/ring_test.go
// =========================================================================

#[test]
fn test_ring_equal() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    let lhs = Expr::mul(
        Expr::add(x.clone(), y.clone()),
        Expr::sub(x.clone(), y.clone()),
    );
    let rhs = Expr::sub(
        Expr::mul(x.clone(), x.clone()),
        Expr::mul(y.clone(), y.clone()),
    );
    assert!(ring_equal(&lhs, &rhs));
    assert!(!ring_equal(
        &Expr::mul(x.clone(), y),
        &Expr::mul(x.clone(), x.clone())
    ));
    assert!(ring_equal(
        &Expr::not(x.clone()),
        &Expr::sub(Expr::const_val(u64::MAX), x)
    ));
}

#[test]
fn test_ring_equal_sound() {
    let mut r = Rng::new(304);
    for _ in 0..3000 {
        let a = random_expr(&mut r, 4);
        let b = random_expr(&mut r, 4);
        if !ring_equal(&a, &b) {
            continue;
        }
        for _ in 0..32 {
            let args = [r.next_u64(), r.next_u64()];
            assert_eq!(
                eval(&a, &args),
                eval(&b, &args),
                "ring proved {a:?} = {b:?}, differ on {args:?}"
            );
        }
    }
}

#[test]
fn test_shared_dag() {
    let x = Expr::var(0);
    let mut e = x.clone();
    for _ in 0..40 {
        e = Expr::add(e.clone(), e);
    }
    let enc = e.encode();
    assert!(enc.len() < 1024, "DAG encoded in {} bytes", enc.len());
    let d = decode(&enc).expect("decode shared DAG");
    assert_eq!(d.encode(), enc, "re-encoding differs");

    let start = Instant::now();
    assert!(prove_equal(&d, &Expr::shl(x.clone(), 40), 1 << 16));
    assert!(
        start.elapsed().as_secs() < 1,
        "proof took {:?}",
        start.elapsed()
    );

    let (ca, _, _) = canonical(&d, &x);
    assert_eq!(ca.encode(), enc, "canonical lost DAG sharing");
}

#[test]
fn test_decode_rejects_bad_inputs() {
    // Bad references & cycles
    assert_eq!(decode(&[OP_REF, 0]).unwrap_err(), DecodeError::BadReference);
    assert_eq!(
        decode(&[Op::Add as u8, OP_REF, 0, Op::Const as u8, 1]).unwrap_err(),
        DecodeError::BadReference
    );
    // Forward reference
    assert_eq!(
        decode(&[Op::Add as u8, OP_REF, 2, Op::Const as u8, 1]).unwrap_err(),
        DecodeError::BadReference
    );
    // Empty & truncated
    assert_eq!(decode(&[]).unwrap_err(), DecodeError::Truncated);
    assert_eq!(
        decode(&[Op::Add as u8, Op::Const as u8, 1]).unwrap_err(),
        DecodeError::Truncated
    );
    // Trailing bytes
    assert_eq!(
        decode(&[Op::Const as u8, 1, 0]).unwrap_err(),
        DecodeError::TrailingBytes
    );
    // Unknown op
    assert_eq!(decode(&[OP_COUNT]).unwrap_err(), DecodeError::UnknownOp(OP_COUNT));
    // Var out of range (> 1 << 20)
    let mut bad_var = vec![Op::Var as u8];
    crate::expr::encode_uvarint(MAX_DECODE_VAR_ID + 1, &mut bad_var);
    assert_eq!(
        decode(&bad_var).unwrap_err(),
        DecodeError::VarOutOfRange(MAX_DECODE_VAR_ID + 1)
    );
    // Valid max var (== 1 << 20)
    let mut ok_var = vec![Op::Var as u8];
    crate::expr::encode_uvarint(MAX_DECODE_VAR_ID, &mut ok_var);
    assert_eq!(decode(&ok_var).unwrap().var_id(), Some(MAX_DECODE_VAR_ID as u32));
    // Overflowing varint (10th byte > 1)
    let bad_varint = [
        Op::Const as u8,
        0x80,
        0x80,
        0x80,
        0x80,
        0x80,
        0x80,
        0x80,
        0x80,
        0x80,
        0x02,
    ];
    assert_eq!(decode(&bad_varint).unwrap_err(), DecodeError::BadVarint);
    // Depth > 4096
    let mut deep = vec![Op::Not as u8; MAX_DECODE_DEPTH + 1];
    deep.push(Op::Const as u8);
    deep.push(0);
    assert_eq!(decode(&deep).unwrap_err(), DecodeError::TooDeep);
}

#[test]
fn test_division_templates() {
    // Magic constants from Hacker's Delight, table 10-2 (W = 64).
    let cases: [(i64, i64, u64); 7] = [
        (7, 0x4924_9249_2492_4925_i64, 1),
        (-7, -0x4924_9249_2492_4925_i64, 1),
        (8, 0, 3),
        (-8, 0, 3),
        (1, 0, 0),
        (3, 0x5555_5555_5555_5556_i64, 0),
        (5, 0x6666_6666_6666_6667_i64, 1),
    ];
    let mut r = Rng::new(506);
    for (d, m, s) in cases {
        assert!(magic_valid(d, m, s), "({d}, {m}, {s}) not a valid triple");
        let div = signed_div_template(d, m, s);
        let mod_e = signed_mod_template(d, m, s);
        assert!(division_matches(false, d, m, s, &div, CLAIM_LIMIT));
        assert!(division_matches(true, d, m, s, &mod_e, CLAIM_LIMIT));

        for i in 0..2000 {
            let x: i64 = match i {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => r.next_u64() as i64,
            };
            let q = eval(&div, &[x as u64]) as i64;
            assert_eq!(q, x / d, "({d}, {m}, {s}): {x} / {d} = {}, got {q}", x / d);
            let rem = eval(&mod_e, &[x as u64]) as i64;
            assert_eq!(
                rem,
                x % d,
                "({d}, {m}, {s}): {x} % {d} = {}, got {rem}",
                x % d
            );
        }
    }

    // Invalid magic triples
    assert!(!magic_valid(0, 0, 0));
    assert!(!magic_valid(-1, 0, 0));
    assert!(!magic_valid(1, 1, 0));
    assert!(!magic_valid(-1, 1, 0));
    assert!(!magic_valid(0, 1, 0));
    assert!(!magic_valid(7, 0x4924_9249_2492_4925, 64));
    assert!(!magic_valid(1 << 62, 0, 63));
    assert!(magic_valid(1 << 62, 0, 62));
    assert!(magic_valid(-(1i64 << 62), 0, 62));
}

#[test]
fn test_ring_key_canonical() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    let name = |e: &Expr| String::from_utf8_lossy(&e.encode()).into_owned();
    let k1 = ring_key(
        &Expr::mul(
            Expr::add(x.clone(), y.clone()),
            Expr::sub(x.clone(), y.clone()),
        ),
        name,
    )
    .expect("ring_key 1");
    let k2 = ring_key(
        &Expr::sub(
            Expr::mul(x.clone(), x.clone()),
            Expr::mul(y.clone(), y.clone()),
        ),
        name,
    )
    .expect("ring_key 2");
    let k3 = ring_key(
        &Expr::add(Expr::mul(x.clone(), x.clone()), Expr::mul(y.clone(), y)),
        name,
    )
    .expect("ring_key 3");
    assert_eq!(k1, k2);
    assert_ne!(k1, k3);

    // Format compatibility with internal/vg/prove.go (ringConst & ringAtom)
    assert_eq!(ring_key(&Expr::const_val(0), |_| "x".into()).unwrap(), "");
    assert_eq!(
        ring_key(&Expr::const_val(0x2a), |_| "x".into()).unwrap(),
        ":2a;"
    );
    assert_eq!(ring_key(&x, |_| "c12".into()).unwrap(), "c12:1;");
}

#[test]
fn test_eval_op_traps_and_ops() {
    // Traps
    assert_eq!(eval_op("div", 1 << 63, u64::MAX), None);
    assert_eq!(eval_op("mod", 1 << 63, u64::MAX), None);
    assert_eq!(eval_op("div", 5, 0), None);
    assert_eq!(eval_op("mod", 5, 0), None);
    assert_eq!(eval_op("addck", i64::MAX as u64, 1), None);
    assert_eq!(eval_op("subck", i64::MIN as u64, 1), None);
    assert_eq!(eval_op("mulck", i64::MAX as u64, 2), None);
    assert_eq!(eval_op("unknown", 1, 2), None);

    // Signed comparisons
    assert_eq!(eval_op("setlt", u64::MAX, 0), Some(1));
    assert_eq!(eval_op("setle", u64::MAX, u64::MAX), Some(1));
    assert_eq!(eval_op("setgt", 0, u64::MAX), Some(1));
    assert_eq!(eval_op("setge", 0, 0), Some(1));
    assert_eq!(eval_op("seteq", 7, 7), Some(1));
    assert_eq!(eval_op("setne", 7, 8), Some(1));

    // Bitwise & integer ops
    assert_eq!(eval_op("mov", 42, 99), Some(42));
    assert_eq!(eval_op("add", 3, 4), Some(7));
    assert_eq!(eval_op("sub", 3, 4), Some(u64::MAX));
    assert_eq!(eval_op("mul", 6, 7), Some(42));
    assert_eq!(eval_op("mulhi", (-1i64) as u64, 1), Some(u64::MAX));
    assert_eq!(eval_op("umulhi", u64::MAX, 2), Some(1));
    assert_eq!(eval_op("and", 0b1100, 0b1010), Some(0b1000));
    assert_eq!(eval_op("or", 0b1100, 0b1010), Some(0b1110));
    assert_eq!(eval_op("xor", 0b1100, 0b1010), Some(0b0110));
    assert_eq!(eval_op("andn", 0b1100, 0b1010), Some(0b0100));
    assert_eq!(eval_op("shl", 1, 67), Some(8));
    assert_eq!(eval_op("sar", (-8i64) as u64, 1), Some((-4i64) as u64));
    assert_eq!(eval_op("popcnt", 0xf0f, 0), Some(8));
    assert_eq!(eval_op("clz", 0, 0), Some(64));
    assert_eq!(eval_op("ctz", 0, 0), Some(64));
    assert_eq!(eval_op("addck", 10, 20), Some(30));
    assert_eq!(eval_op("subck", 10, 20), Some((-10i64) as u64));
    assert_eq!(eval_op("mulck", -3i64 as u64, 4), Some((-12i64) as u64));
    assert_eq!(eval_op("div", (-7i64) as u64, 2), Some((-3i64) as u64));
    assert_eq!(eval_op("mod", (-7i64) as u64, 2), Some((-1i64) as u64));

    // Float ops
    let a = 3.5_f64.to_bits();
    let b = 2.0_f64.to_bits();
    assert_eq!(eval_op("fadd", a, b), Some(5.5_f64.to_bits()));
    assert_eq!(eval_op("fsub", a, b), Some(1.5_f64.to_bits()));
    assert_eq!(eval_op("fmul", a, b), Some(7.0_f64.to_bits()));
    assert_eq!(eval_op("fdiv", a, b), Some(1.75_f64.to_bits()));
    assert_eq!(eval_op("fsqrt", 9.0_f64.to_bits(), 0), Some(3.0_f64.to_bits()));
    assert_eq!(eval_op("fsqrt", (-1.0_f64).to_bits(), 0), None); // NaN -> None
    assert_eq!(eval_op("fdiv", 0.0_f64.to_bits(), 0.0_f64.to_bits()), None); // NaN -> None
    assert_eq!(eval_op("feq", a, a), Some(1));
    assert_eq!(eval_op("fne", f64::NAN.to_bits(), f64::NAN.to_bits()), Some(1));
    assert_eq!(eval_op("flt", b, a), Some(1));
    assert_eq!(eval_op("fle", a, a), Some(1));
    assert_eq!(eval_op("itof", (-42i64) as u64, 0), Some((-42.0_f64).to_bits()));
    assert_eq!(eval_op("ftoi", (-42.9_f64).to_bits(), 0), Some((-42i64) as u64));

    // float_to_int saturation & NaN
    assert_eq!(float_to_int(f64::NAN), 0);
    assert_eq!(float_to_int(f64::INFINITY), i64::MAX as u64);
    assert_eq!(float_to_int(f64::NEG_INFINITY), i64::MIN as u64);
    assert_eq!(float_to_int(f64::from_bits(0x43e0_0000_0000_0000)), i64::MAX as u64);
    assert_eq!(float_to_int(-f64::from_bits(0x43e0_0000_0000_0000)), i64::MIN as u64);
    assert_eq!(float_to_int(-1e30), i64::MIN as u64);
    assert_eq!(float_to_int(1e30), i64::MAX as u64);
}

#[test]
fn test_arena_api_and_deep_drop() {
    let mut arena = ExprArena::new();
    let x = arena.var(0);
    let y = arena.var(1);
    let sum = arena.add(x, y);
    let diff = arena.sub(x, y);
    let lhs = arena.mul(sum, diff);
    let xx = arena.mul(x, x);
    let yy = arena.mul(y, y);
    let rhs = arena.sub(xx, yy);
    assert_eq!(arena.equivalent(lhs, rhs, CLAIM_LIMIT), Some(Relation::Ring));

    let mut prover = ArenaProver::new(&arena, sum, 1 << 16).expect("arena prover");
    let comm = arena.add(y, x);
    assert!(prover.equal(&arena, comm));

    // Verify iterative Drop handles a deep chain without stack overflow.
    let mut deep = Expr::var(0);
    for _ in 0..50_000 {
        deep = Expr::not(deep);
    }
    drop(deep);
}

#[test]
fn test_new_ops_bdd_bit_exact_against_eval_op_and_identities() {
    let x = Expr::var(0);
    let y = Expr::var(1);

    // 1. Symbolic algebraic / bit-vector identities proved via BCDD.
    assert!(prove_equal(
        &Expr::andn(x.clone(), y.clone()),
        &Expr::and(x.clone(), Expr::not(y.clone())),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::andn(x.clone(), x.clone()),
        &Expr::const_val(0),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::clz(Expr::const_val(0)),
        &Expr::const_val(64),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::clz(Expr::const_val(1u64 << 63)),
        &Expr::const_val(0),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::add(Expr::popcnt(x.clone()), Expr::popcnt(Expr::not(x.clone()))),
        &Expr::const_val(64),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::lshr(Expr::lshr(x.clone(), 5), 7),
        &Expr::lshr(x.clone(), 12),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::shl_var(x.clone(), y.clone()),
        &Expr::shl_var(x.clone(), Expr::and(y.clone(), Expr::const_val(63))),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::sar_var(x.clone(), y.clone()),
        &Expr::sar_var(x.clone(), Expr::and(y.clone(), Expr::const_val(63))),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::lshr_var(x.clone(), y.clone()),
        &Expr::lshr_var(x.clone(), Expr::and(y.clone(), Expr::const_val(63))),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::lshr_var(x.clone(), Expr::const_val(13)),
        &Expr::lshr(x.clone(), 13),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::shl_var(x.clone(), Expr::const_val(19)),
        &Expr::shl(x.clone(), 19),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::sar_var(x.clone(), Expr::const_val(7)),
        &Expr::sar(x.clone(), 7),
        CLAIM_LIMIT
    ));
    // Direct UMulHi op matches Hacker's Delight 8-3 decomposition across all 2^64 values of `x`,
    // and satisfies exact high-bit-set shift identities (`umulhi(x, 2^63) == x >> 1`).
    for raw_c in [0u64, 1, 3, 13, 1u64 << 62] {
        let c = Expr::const_val(raw_c);
        let hd_umul = Expr::add(
            Expr::mul_hi(x.clone(), c.clone()),
            Expr::add(
                Expr::select(
                    Expr::set_lt(x.clone(), Expr::const_val(0)),
                    c.clone(),
                    Expr::const_val(0),
                ),
                Expr::select(
                    Expr::set_lt(c.clone(), Expr::const_val(0)),
                    x.clone(),
                    Expr::const_val(0),
                ),
            ),
        );
        assert!(
            prove_equal(&Expr::umul_hi(x.clone(), c), &hd_umul, CLAIM_LIMIT),
            "UMulHi failed Hacker's Delight 8-3 equivalence for c={raw_c:#x}"
        );
    }
    assert!(prove_equal(
        &Expr::umul_hi(x.clone(), Expr::const_val(1u64 << 63)),
        &Expr::lshr(x.clone(), 1),
        CLAIM_LIMIT
    ));
    assert!(prove_equal(
        &Expr::umul_hi(Expr::const_val(1u64 << 63), x.clone()),
        &Expr::lshr(x.clone(), 1),
        CLAIM_LIMIT
    ));
    let umul_const = (1u64 << 63) | 7;
    let c = Expr::const_val(umul_const);

    // 2. Bit-exact equivalence of built BDD words against `eval_op` and `Expr::eval`
    //    across edge cases and pseudo-random 64-bit inputs + binary codec round-trip.
    let mut r = Rng::new(0xfeed_face);
    let mut samples: Vec<(u64, u64)> = vec![
        (0, 0),
        (0, 63),
        (1, 0),
        (1, 63),
        (u64::MAX, 0),
        (u64::MAX, 1),
        (u64::MAX, 63),
        (u64::MAX, 64),
        (1u64 << 63, 1),
        (1u64 << 63, 63),
        (0x8000_0000_0000_0001, 5),
        (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
    ];
    for _ in 0..64 {
        samples.push((r.next_u64(), r.next_u64()));
    }

    let checks: Vec<(&str, Expr, usize)> = vec![
        ("andn", Expr::andn(x.clone(), y.clone()), 2),
        ("clz", Expr::clz(x.clone()), 1),
        ("popcnt", Expr::popcnt(x.clone()), 1),
        ("shl", Expr::shl_var(x.clone(), y.clone()), 2),
        ("sar", Expr::sar_var(x.clone(), y.clone()), 2),
        ("lshr", Expr::lshr_var(x.clone(), y.clone()), 2),
        ("umulhi", Expr::umul_hi(x.clone(), c), 1),
    ];

    for (op_name, expr, n_vars) in checks {
        // Binary encode/decode round-trip.
        let wire = encode(&expr);
        let decoded = decode(&wire).expect("decode new op");
        assert!(same_up_to_commutation(&expr, &decoded));

        let mut arena = ExprArena::new();
        let id = arena.import_expr(&decoded);
        let (bdd, word) =
            crate::bdd::bdd_eval_expr(&arena, id, n_vars, CLAIM_LIMIT).expect("build bdd");

        for &(a, b) in &samples {
            let rhs_b = if op_name == "umulhi" { umul_const } else { b };
            let expected = eval_op(op_name, a, rhs_b).expect("eval_op");
            let inputs = if n_vars == 1 { vec![a] } else { vec![a, b] };
            assert_eq!(
                eval(&expr, &inputs),
                expected,
                "Expr::eval mismatch for {op_name}({a:#x}, {rhs_b:#x})"
            );
            assert_eq!(
                bdd.eval_word(word, &inputs),
                expected,
                "BCDD eval mismatch for {op_name}({a:#x}, {rhs_b:#x})"
            );
        }
    }

    // Also test constant `Lshr` across all shift amounts 0..=64.
    for amt in [0u64, 1, 7, 31, 32, 63, 64, 127] {
        let e = Expr::lshr(x.clone(), amt);
        let wire = encode(&e);
        let dec = decode(&wire).expect("decode lshr");
        let mut arena = ExprArena::new();
        let id = arena.import_expr(&dec);
        let (bdd, word) = crate::bdd::bdd_eval_expr(&arena, id, 1, CLAIM_LIMIT).expect("lshr bdd");
        for &(a, _) in &samples {
            let expected = eval_op("lshr", a, amt).unwrap();
            assert_eq!(eval(&e, &[a]), expected);
            assert_eq!(bdd.eval_word(word, &[a]), expected);
        }
    }
}
