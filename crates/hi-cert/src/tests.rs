use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use hi_base::{FastHashMap, smallvec};
use hi_bv::Expr;
use hi_hash::{CborEncoder, CborValue, Hash};
use hi_query::Store;
use hi_vg::{Graph, Node, VgOp, encode_proof};

use crate::{
    CHECKED_RELATIONS, CertError, Certificate, CheckerMap, Claim, ClaimChecker,
    MAX_TENSOR_DEPTH, MAX_TENSOR_TERMS, PIPELINE_RELATIONS, REL_CHECKED, ReflCert, check_claim,
    check_fold, check_tensor_equal, claim_checker, encode_bv_pair_payload,
    encode_magic_division_payload, encode_uvarint, encode_varint, is_checked_relation,
    is_pipeline_relation, no_payloads, read_uvarint, read_varint,
};

fn hash_byte(b: u8) -> Hash {
    let mut raw = [0u8; 32];
    raw[0] = b;
    Hash(raw)
}

// ============================================================================
// Ported from internal/cert/wire_test.go
// ============================================================================

#[test]
fn certificate_wire_matches_generic_encoding() {
    for n in [0usize, 23, 24, 255, 256, 1024, 1025, 1 << 16] {
        let c = Certificate {
            version: (n as u64) << 32,
            source: hash_byte(1),
            goal: hash_byte(2),
            env_digest: hash_byte(3),
            solver: "x".repeat(n),
            checker: "check".into(),
            proof: vec![0x81u8; n],
        };
        let want = c.to_cbor_value().encode_canonical();
        let wire = c.encode_cbor();
        assert_eq!(wire.len(), c.cbor_size(), "cbor_size mismatch for n={n}");
        assert_eq!(wire, want, "wire encoding differs for n={n}");
        assert_eq!(c.hash(), Hash::bytes(&want), "hash mismatch for n={n}");
        assert_eq!(
            c.hash(),
            Hash::from_cbor_value(&c.to_cbor_value()),
            "hash != Hash::from_cbor_value for n={n}"
        );

        // Strict canonical CBOR decoder must accept our wire bytes.
        let generic = CborValue::decode_canonical(&wire).expect("valid canonical CBOR");
        assert_eq!(generic, c.to_cbor_value());

        // Round-trip via Certificate::decode_cbor.
        let decoded = Certificate::decode_cbor(&wire).expect("decode Certificate");
        assert_eq!(decoded, c);
    }
}

#[test]
fn refl_cert_hash_matches_generic_encoding() {
    let mut r = ReflCert {
        version: 1,
        function: hash_byte(1),
        pass: "pipeline".into(),
        before_ir: hash_byte(2),
        after_ir: hash_byte(3),
        precondition: hash_byte(4),
        claims: Vec::new(),
        solver_certificates: Vec::new(),
    };
    for n in [0usize, 1, 24] {
        r.claims.clear();
        r.solver_certificates.clear();
        for i in 0..n {
            r.claims.push(Claim {
                relation: "r".repeat(i + 1),
                before: hash_byte(6),
                after: hash_byte(7),
                solver: hash_byte(8),
                proof: hash_byte(9),
            });
            r.solver_certificates.push(hash_byte(i as u8));
        }
        let wire = r.encode_cbor();
        let want_wire = r.to_cbor_value().encode_canonical();
        assert_eq!(wire.len(), r.cbor_size(), "ReflCert cbor_size for n={n}");
        assert_eq!(wire, want_wire, "ReflCert wire differs for n={n}");
        assert_eq!(
            r.hash(),
            Hash::from_cbor_value(&r.to_cbor_value()),
            "ReflCert hash differs for n={n}"
        );
        let generic = CborValue::decode_canonical(&wire).expect("canonical ReflCert CBOR");
        assert_eq!(generic, r.to_cbor_value());
        let decoded = ReflCert::decode_cbor(&wire).expect("decode ReflCert");
        assert_eq!(decoded, r);
    }
}

#[test]
fn refl_cert_seal_validates_claims() {
    let payload = b"add 2 3 5".as_slice();
    let payload_hash = Hash::bytes(payload);
    let load = |addr: Hash| (addr == payload_hash).then_some(payload);

    for n in [1usize, 2, 24] {
        let mut r = ReflCert {
            version: 1,
            pass: "pipeline".into(),
            ..ReflCert::default()
        };
        for _ in 0..n {
            r.claims.push(Claim {
                relation: "fold".into(),
                proof: payload_hash,
                ..Claim::default()
            });
        }
        let digest = r.seal(load, None).expect("seal valid ReflCert");
        assert_eq!(digest, r.hash());
        r.verify(load, None)
            .expect("sealed cert must independently verify");
        r.verify_uncached(load, None)
            .expect("sealed cert must verify uncached");

        let bad = b"add 2 3 6".as_slice();
        r.claims[0].proof = Hash::bytes(bad);
        let err = r
            .seal(|_| Some(bad), None)
            .expect_err("must reject false fold claim");
        assert!(
            err.to_string().contains("does not evaluate"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn refl_cert_rejects_claims_that_are_not_proofs() {
    for relation in ["lowered", "preserves", "made-up"] {
        let r = ReflCert {
            version: 1,
            pass: "p".into(),
            claims: vec![Claim {
                relation: relation.into(),
                before: hash_byte(1),
                after: hash_byte(2),
                ..Claim::default()
            }],
            ..ReflCert::default()
        };
        let err = r
            .verify(no_payloads, None)
            .expect_err("non-proof relation must be rejected");
        assert!(
            matches!(err, CertError::NotProof { index: 0, ref relation } if !relation.is_empty()),
            "expected NotProof for {relation}, got {err:?}"
        );
        let err_uncached = r
            .verify_uncached(no_payloads, None)
            .expect_err("non-proof relation must be rejected uncached");
        assert!(matches!(err_uncached, CertError::NotProof { index: 0, .. }));
    }

    let unchanged = ReflCert {
        version: 1,
        pass: "p".into(),
        claims: vec![Claim {
            relation: REL_CHECKED.into(),
            before: hash_byte(1),
            after: hash_byte(1),
            ..Claim::default()
        }],
        ..ReflCert::default()
    };
    unchanged
        .verify(no_payloads, None)
        .expect("unchanged checked claim must pass");
    unchanged
        .verify_uncached(no_payloads, None)
        .expect("unchanged checked claim must pass uncached");

    let changed = ReflCert {
        version: 1,
        pass: "p".into(),
        claims: vec![Claim {
            relation: REL_CHECKED.into(),
            before: hash_byte(1),
            after: hash_byte(2),
            ..Claim::default()
        }],
        ..ReflCert::default()
    };
    let err = changed
        .verify(no_payloads, None)
        .expect_err("changed checked claim must fail");
    assert!(matches!(err, CertError::CheckedChanged { index: 0, .. }));
}

#[test]
fn refl_cert_seal_stored_requires_cached_proof_in_this_store() {
    let store = Store::in_memory();
    let h = store.put(b"add 31 11 42").expect("put");
    let r = ReflCert {
        version: 1,
        pass: "pipeline".into(),
        claims: vec![Claim {
            relation: "fold".into(),
            proof: h,
            ..Claim::default()
        }],
        ..ReflCert::default()
    };

    let digest = r.seal_stored(&store, None).expect("seal_stored");
    assert_eq!(digest, r.hash());
    r.verify(|addr| store.get(addr), None)
        .expect("verify against store");

    // A different empty store must NOT accept a proof merely because it was
    // cached in-process from `store`.
    let other_store = Store::in_memory();
    let err = r
        .seal_stored(&other_store, None)
        .expect_err("must reject cached proof absent from target store");
    assert!(
        matches!(err, CertError::MissingPayload { index: 0, .. }),
        "expected MissingPayload, got {err:?}"
    );
    assert!(err.to_string().contains("missing"));

    // Even after a cache hit, a raw loader returning tampered bytes whose
    // digest doesn't match `claim.proof` must be rejected.
    let err = r
        .verify(|_| Some(b"add 31 11 41".as_slice()), None)
        .expect_err("cache hit must not bypass digest validation for a loader");
    assert!(
        matches!(err, CertError::MissingPayload { index: 0, .. }),
        "expected MissingPayload, got {err:?}"
    );
    assert!(err.to_string().contains("missing"));
}

// ============================================================================
// Ported from internal/cert/tensor_test.go
// ============================================================================

#[test]
fn tensor_equal_decides_the_claim() {
    let cases = [
        ("T(T(L0))\nL0", true),
        ("T(*(L0,L1))\n*(T(L1),T(L0))", true),
        ("*(*(L0,L1),L2)\n*(L0,*(L1,L2))", true),
        ("+(*(L0,L1),*(L0,L2))\n*(L0,+(L1,L2))", true),
        ("k(S0,*(L0,L1))\n*(L0,k(S0,L1))", true),
        ("-(+(L0,L1),L1)\nL0", true),
        ("T(*(L0,L1))\n*(T(L0),T(L1))", false), // order not reversed
        ("*(L0,L1)\n*(L1,L0)", false),          // products do not commute
        ("k(S0,L0)\nk(S1,L0)", false),
        ("+(L0,L0)\nL0", false),
        ("L0", false),
        ("L0\nL0)", false),
    ];
    for (claim, ok) in cases {
        let res = check_tensor_equal(claim.as_bytes());
        assert_eq!(res.is_ok(), ok, "claim {claim:?}: got {res:?}, want ok={ok}");
    }
}

#[test]
fn tensor_equal_extended_algebra_and_limits() {
    // Scalar commutation, duplicates, transpose linearity, and zero cancellation.
    assert!(check_tensor_equal(b"T(k(S0,*(L0,L1)))\nk(S0,*(T(L1),T(L0)))").is_ok());
    assert!(check_tensor_equal(b"k(S1,k(S0,L0))\nk(S0,k(S1,L0))").is_ok());
    assert!(check_tensor_equal(b"k(S0,k(S0,L0))\nk(S0,L0)").is_err());
    assert!(check_tensor_equal(b"T(+(L0,L1))\n+(T(L1),T(L0))").is_ok());
    assert!(check_tensor_equal(b"T(-(L0,L1))\n-(T(L0),T(L1))").is_ok());
    assert!(check_tensor_equal(b"-(L0,L0)\n-(L1,L1)").is_ok());
    assert!(check_tensor_equal(b"*(-(L0,L0),L1)\n-(L2,L2)").is_ok());
    assert!(check_tensor_equal(b"*(k(S0,L0),k(S1,L1))\nk(S1,k(S0,*(L0,L1)))").is_ok());

    // Invalid syntax / bounds / UTF-8.
    assert!(check_tensor_equal(&[0xff, b'\n', b'L', b'0']).is_err());
    assert!(check_tensor_equal(b"L\nL0").is_err());
    assert!(check_tensor_equal(b"L1048577\nL1048577").is_err()); // > MAX_TENSOR_INDEX
    assert!(check_tensor_equal(b"L1048576\nL1048576").is_ok()); // == MAX_TENSOR_INDEX
    assert!(check_tensor_equal(b"X0\nL0").is_err());
    assert!(check_tensor_equal(b"k(L0,L0)\nL0").is_err());
    assert!(check_tensor_equal(b"L0\nL0\nL0").is_err());

    // Exact depth limit succeeds without stack overflow (iterative heap stack).
    let exact_deep = format!(
        "{}L0{}",
        "T(".repeat(MAX_TENSOR_DEPTH),
        ")".repeat(MAX_TENSOR_DEPTH)
    );
    let exact_deep_claim = format!("{exact_deep}\nL0");
    assert!(check_tensor_equal(exact_deep_claim.as_bytes()).is_ok());

    // Exceeding depth limit cleanly returns an error.
    let deep = format!(
        "{}L0{}",
        "T(".repeat(MAX_TENSOR_DEPTH + 2),
        ")".repeat(MAX_TENSOR_DEPTH + 2)
    );
    let deep_claim = format!("{deep}\nL0");
    assert!(check_tensor_equal(deep_claim.as_bytes()).is_err());

    // Term count limit guard: (L0 + L1) * (L0 + L1) ... 15 times = 2^15 = 32768 > MAX_TENSOR_TERMS (16384).
    let mut big = "+(L0,L1)".to_owned();
    for _ in 0..14 {
        big = format!("*({big},+(L0,L1))");
    }
    let huge_claim = format!("{big}\n{big}");
    let err = check_tensor_equal(huge_claim.as_bytes()).expect_err("must exceed MAX_TENSOR_TERMS");
    assert!(
        err.to_string().contains("too large"),
        "expected term limit error, got {err}"
    );
    assert_eq!(MAX_TENSOR_TERMS, 1 << 14);
}

// ============================================================================
// Certificate::verify and CBOR error paths
// ============================================================================

#[test]
fn certificate_verify_checks_all_invariants() {
    let goal = Hash::bytes(b"goal");
    let valid = Certificate {
        version: 1,
        source: Hash::bytes(b"src"),
        goal,
        solver: "presburger".into(),
        proof: vec![1, 2, 3],
        checker: "kernel".into(),
        env_digest: Hash::bytes(b"env"),
    };
    valid.verify(goal).expect("valid certificate");

    let mut bad_ver = valid.clone();
    bad_ver.version = 2;
    assert!(matches!(
        bad_ver.verify(goal),
        Err(CertError::UnsupportedVersion(2))
    ));

    let mut no_solver = valid.clone();
    no_solver.solver.clear();
    assert!(matches!(
        no_solver.verify(goal),
        Err(CertError::MissingSolverOrChecker)
    ));

    let mut no_checker = valid.clone();
    no_checker.checker.clear();
    assert!(matches!(
        no_checker.verify(goal),
        Err(CertError::MissingSolverOrChecker)
    ));

    assert!(matches!(
        valid.verify(Hash::bytes(b"other-goal")),
        Err(CertError::GoalMismatch { .. })
    ));

    let mut empty_proof = valid.clone();
    empty_proof.proof.clear();
    assert!(matches!(
        empty_proof.verify(goal),
        Err(CertError::EmptyProof)
    ));
}

#[test]
fn cbor_decode_rejects_malformed_and_non_canonical_inputs() {
    let claim = Claim {
        relation: "fold".into(),
        before: hash_byte(1),
        after: hash_byte(2),
        solver: hash_byte(3),
        proof: hash_byte(4),
    };
    let wire = claim.encode_cbor();
    assert_eq!(wire.len(), claim.cbor_size());
    assert_eq!(Claim::decode_cbor(&wire).unwrap(), claim);

    // Trailing byte must be rejected.
    let mut with_trailing = wire.clone();
    with_trailing.push(0x00);
    assert!(Claim::decode_cbor(&with_trailing).is_err());

    // Wrong map length must be rejected.
    let mut wrong_map = CborEncoder::new();
    wrong_map.map(1);
    wrong_map.text("After");
    wrong_map.hash(&hash_byte(1));
    assert!(Claim::decode_cbor(wrong_map.as_slice()).is_err());
    assert!(Certificate::decode_cbor(wrong_map.as_slice()).is_err());
    assert!(ReflCert::decode_cbor(wrong_map.as_slice()).is_err());

    // Out-of-order map keys (lexical instead of RFC 8949 length-first) must be rejected.
    let mut bad_order = CborEncoder::new();
    bad_order.map(5);
    bad_order.text("After");
    bad_order.hash(&hash_byte(1));
    bad_order.text("Before"); // wrong: "Proof" (len 5) must precede "Before" (len 6)
    bad_order.hash(&hash_byte(2));
    bad_order.text("Proof");
    bad_order.hash(&hash_byte(3));
    bad_order.text("Relation");
    bad_order.text("fold");
    bad_order.text("Solver");
    bad_order.hash(&hash_byte(4));
    assert!(Claim::decode_cbor(bad_order.as_slice()).is_err());
}

// ============================================================================
// Varint and all built-in claim relations
// ============================================================================

#[test]
fn varint_roundtrips_and_overflow_checks() {
    for u in [
        0u64,
        1,
        127,
        128,
        16383,
        16384,
        u32::MAX as u64,
        u64::MAX - 1,
        u64::MAX,
    ] {
        let mut buf = Vec::new();
        encode_uvarint(&mut buf, u);
        let (got, rest) = read_uvarint(&buf).expect("decode uvarint");
        assert_eq!(got, u);
        assert!(rest.is_empty());
    }
    for s in [i64::MIN, i64::MIN + 1, -1000, -2, -1, 0, 1, 2, 1000, i64::MAX] {
        let mut buf = Vec::new();
        encode_varint(&mut buf, s);
        let (got, rest) = read_varint(&buf).expect("decode varint");
        assert_eq!(got, s);
        assert!(rest.is_empty());
    }
    // Truncated varint & overflow varint (> u64::MAX).
    assert!(read_uvarint(&[]).is_none());
    assert!(read_uvarint(&[0x80]).is_none());
    assert!(read_uvarint(&[0x80; 11]).is_none());
    assert!(read_uvarint(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]).is_none());
}

#[test]
fn check_fold_valid_and_invalid_cases() {
    assert!(check_fold("add 10 20 30").is_ok());
    assert!(check_fold("sub 0 1 18446744073709551615").is_ok());
    assert!(check_fold("mul 6 7 42").is_ok());
    assert!(check_fold("xor 255 15 240").is_ok());
    assert!(check_fold("div 21 3 7").is_ok());
    assert!(check_fold("popcnt 255 0 8").is_ok());

    // Wrong result, trapping division by zero, unknown op, bad syntax, "+5".
    assert!(check_fold("add 10 20 31").is_err());
    assert!(check_fold("div 10 0 0").is_err());
    assert!(check_fold("bogus 1 2 3").is_err());
    assert!(check_fold("add 1 2").is_err());
    assert!(check_fold("add 1 2 3 4").is_err());
    assert!(check_fold("add +1 2 3").is_err());
    assert!(check_fold("add -1 2 1").is_err());
    assert!(check_claim("fold", &[0xff, 0xfe]).is_err());
}

#[test]
fn check_bdd_and_ring_relations() {
    let x = Expr::var(0);
    let y = Expr::var(1);

    // BDD identity: (x & y) | (x & ~y) == x
    let lhs_bdd = Expr::or(
        Expr::and(x.clone(), y.clone()),
        Expr::and(x.clone(), Expr::not(y.clone())),
    );
    let good_bdd = encode_bv_pair_payload(&lhs_bdd, &x);
    check_claim("bdd", &good_bdd).expect("valid bdd claim");

    // Non-equivalent BDD claim
    let bad_bdd = encode_bv_pair_payload(&Expr::and(x.clone(), y.clone()), &x);
    assert!(matches!(
        check_claim("bdd", &bad_bdd),
        Err(CertError::BddNotEqual)
    ));

    // Ring identity: (x + y) * (x - y) == x*x - y*y (nonlinear; proves via ring)
    let lhs_ring = Expr::mul(
        Expr::add(x.clone(), y.clone()),
        Expr::sub(x.clone(), y.clone()),
    );
    let rhs_ring = Expr::sub(
        Expr::mul(x.clone(), x.clone()),
        Expr::mul(y.clone(), y.clone()),
    );
    let good_ring = encode_bv_pair_payload(&lhs_ring, &rhs_ring);
    check_claim("ring", &good_ring).expect("valid ring claim");

    // Non-equivalent ring claim
    let bad_ring = encode_bv_pair_payload(&lhs_ring, &Expr::add(x.clone(), y.clone()));
    assert!(matches!(
        check_claim("ring", &bad_ring),
        Err(CertError::RingNotEqual)
    ));

    // Truncated and trailing-byte payloads rejected
    assert!(check_claim("bdd", &good_bdd[..good_bdd.len() - 1]).is_err());
    let mut trailing = good_ring.clone();
    trailing.push(0);
    assert!(check_claim("ring", &trailing).is_err());
}

#[test]
fn check_magic_division_relation() {
    // Signed division by 3: m = ceil(2^64 / 3) = 0x5555_5555_5555_5556, s = 0
    let d: i64 = 3;
    let m: i64 = 0x5555_5555_5555_5556_u64 as i64;
    let s: i64 = 0;
    assert!(hi_bv::magic_valid(d, m, s as u64));

    let div_tmpl = hi_bv::signed_div_template(d, m, s as u64);
    let div_payload = encode_magic_division_payload(false, d, m, s, &div_tmpl);
    check_claim("magic-division", &div_payload).expect("valid magic-division div");

    let mod_tmpl = hi_bv::signed_mod_template(d, m, s as u64);
    let mod_payload = encode_magic_division_payload(true, d, m, s, &mod_tmpl);
    check_claim("magic-division", &mod_payload).expect("valid magic-division mod");

    // Power-of-two shift form: d = 8, m = 0, s = 3
    let pow2_div = hi_bv::signed_div_template(8, 0, 3);
    let pow2_payload = encode_magic_division_payload(false, 8, 0, 3, &pow2_div);
    check_claim("magic-division", &pow2_payload).expect("valid pow2 magic-division");

    // Negative divisor: d = -3, m = -0x5555_5555_5555_5556, s = 0
    let neg_m = (0x5555_5555_5555_5556_u64.wrapping_neg()) as i64;
    let neg_div = hi_bv::signed_div_template(-3, neg_m, 0);
    let neg_payload = encode_magic_division_payload(false, -3, neg_m, 0, &neg_div);
    check_claim("magic-division", &neg_payload).expect("valid negative magic-division");

    // Error cases: empty, bad kind, truncated triple, negative shift, bad magic, wrong template.
    assert!(check_claim("magic-division", &[]).is_err());
    assert!(check_claim("magic-division", &[2, 0, 0, 0]).is_err());
    assert!(check_claim("magic-division", &[0, 6]).is_err());
    let neg_shift = encode_magic_division_payload(false, 8, 0, -1, &pow2_div);
    assert!(check_claim("magic-division", &neg_shift).is_err());
    let bad_magic = encode_magic_division_payload(false, 3, 12345, 0, &div_tmpl);
    assert!(check_claim("magic-division", &bad_magic).is_err());
    let wrong_rhs = encode_magic_division_payload(false, d, m, s, &Expr::var(0));
    assert!(check_claim("magic-division", &wrong_rhs).is_err());
}

fn make_vg_payload(equal: bool) -> Vec<u8> {
    let mut g = Graph::new();
    let x = g.add(Node::with_imm(VgOp::Param, 0));
    let y = g.add(Node::with_imm(VgOp::Param, 1));
    let a = g.add(Node::with_kids(VgOp::Add, smallvec![x, y]));
    let b = if equal {
        g.add(Node::with_kids(VgOp::Add, smallvec![y, x]))
    } else {
        g.add(Node::with_kids(VgOp::Sub, smallvec![x, y]))
    };
    encode_proof(&g, a, b)
}

#[test]
fn check_value_graph_and_machine_value_graph_relations() {
    let good = make_vg_payload(true);
    let bad = make_vg_payload(false);

    for rel in ["value-graph", "machine-value-graph"] {
        check_claim(rel, &good).expect("valid value-graph claim");
        assert!(matches!(
            check_claim(rel, &bad),
            Err(CertError::ValueGraph(_))
        ));
        assert!(matches!(
            check_claim(rel, b"not-a-vg-proof"),
            Err(CertError::ValueGraph(_))
        ));
    }
}

#[test]
fn pipeline_relations_and_checked_relations_sets() {
    assert_eq!(
        PIPELINE_RELATIONS,
        &[
            "identity",
            "kernel-readmitted",
            "proof-erased",
            "backend",
            "validates",
        ]
    );
    for &rel in PIPELINE_RELATIONS {
        assert!(is_pipeline_relation(rel));
        assert!(!is_checked_relation(rel));
    }
    for &rel in CHECKED_RELATIONS {
        assert!(is_checked_relation(rel));
        assert!(!is_pipeline_relation(rel));
    }

    let r = ReflCert {
        version: 1,
        pass: "chain".into(),
        claims: PIPELINE_RELATIONS
            .iter()
            .map(|&rel| Claim {
                relation: rel.into(),
                before: hash_byte(1),
                after: hash_byte(2),
                ..Claim::default()
            })
            .collect(),
        ..ReflCert::default()
    };
    r.verify(no_payloads, None)
        .expect("pipeline relations accepted");
    r.verify_uncached(no_payloads, None)
        .expect("pipeline relations accepted uncached");
}

#[test]
fn external_checker_registry_and_trait() {
    let before = hash_byte(10);
    let after = hash_byte(20);
    let payload = b"eq-proof-payload".as_slice();
    let payload_hash = Hash::bytes(payload);

    let checker_impl = move |b: Hash, a: Hash, p: &[u8]| -> Result<(), CertError> {
        if b == before && a == after && p == payload {
            Ok(())
        } else {
            Err(CertError::External("mismatch".into()))
        }
    };
    // Verify ClaimChecker blanket impl works directly.
    checker_impl
        .check(before, after, payload)
        .expect("trait check");

    let mut external: CheckerMap = FastHashMap::default();
    external.insert("equations".into(), claim_checker(checker_impl));

    let cert = ReflCert {
        version: 1,
        pass: "backend".into(),
        claims: vec![Claim {
            relation: "equations".into(),
            before,
            after,
            proof: payload_hash,
            ..Claim::default()
        }],
        ..ReflCert::default()
    };
    let load = |h: Hash| (h == payload_hash).then_some(payload);
    cert.verify(load, Some(&external))
        .expect("external checker passes");
    cert.verify_uncached(load, Some(&external))
        .expect("external checker passes uncached");

    // Without external registry, "equations" is unknown -> NotProof.
    assert!(matches!(
        cert.verify(load, None),
        Err(CertError::NotProof { index: 0, .. })
    ));

    // Wrong before/after digest causes external checker to fail.
    let mut wrong_ir = cert.clone();
    wrong_ir.claims[0].after = hash_byte(99);
    let err = wrong_ir
        .verify_uncached(load, Some(&external))
        .expect_err("wrong after digest must fail");
    assert!(matches!(err, CertError::ClaimFailed { index: 0, .. }));
}

#[test]
fn header_and_unnamed_claim_validation() {
    let bad_ver = ReflCert {
        version: 0,
        pass: "p".into(),
        ..ReflCert::default()
    };
    assert!(matches!(
        bad_ver.verify(no_payloads, None),
        Err(CertError::InvalidHeader)
    ));
    assert!(matches!(
        bad_ver.verify_uncached(no_payloads, None),
        Err(CertError::InvalidHeader)
    ));

    let empty_pass = ReflCert {
        version: 1,
        pass: String::new(),
        ..ReflCert::default()
    };
    assert!(matches!(
        empty_pass.verify(no_payloads, None),
        Err(CertError::InvalidHeader)
    ));

    let unnamed = ReflCert {
        version: 1,
        pass: "p".into(),
        claims: vec![Claim {
            relation: String::new(),
            ..Claim::default()
        }],
        ..ReflCert::default()
    };
    assert!(matches!(
        unnamed.verify(no_payloads, None),
        Err(CertError::UnnamedClaim { index: 0 })
    ));
    assert!(matches!(
        unnamed.verify_uncached(no_payloads, None),
        Err(CertError::UnnamedClaim { index: 0 })
    ));
}

// ============================================================================
// Forged digests, cache bypass, and parallel verify_uncached determinism
// ============================================================================

#[test]
fn forged_digest_and_tampered_payload_rejected_cached_and_uncached() {
    let good = b"add 100 200 300".as_slice();
    let tampered = b"add 100 200 301".as_slice();
    let good_hash = Hash::bytes(good);

    let cert = ReflCert {
        version: 1,
        pass: "opt".into(),
        claims: vec![Claim {
            relation: "fold".into(),
            proof: good_hash,
            ..Claim::default()
        }],
        ..ReflCert::default()
    };

    // Warm the process-local cache with the legitimate payload.
    cert.verify(|h| (h == good_hash).then_some(good), None)
        .expect("legitimate payload verifies");

    // Loader returning tampered bytes for `good_hash` must fail in BOTH cached
    // and uncached verification.
    let err_cached = cert
        .verify(|_| Some(tampered), None)
        .expect_err("tampered payload must fail cached verify");
    assert!(matches!(
        err_cached,
        CertError::MissingPayload { index: 0, .. }
    ));

    let err_uncached = cert
        .verify_uncached(|_| Some(tampered), None)
        .expect_err("tampered payload must fail uncached verify");
    assert!(matches!(
        err_uncached,
        CertError::MissingPayload { index: 0, .. }
    ));

    // Claim referencing a forged digest with no matching bytes.
    let mut forged = cert.clone();
    forged.claims[0].proof = Hash::bytes(b"forged-other");
    assert!(matches!(
        forged.verify_uncached(|_| Some(good), None),
        Err(CertError::MissingPayload { index: 0, .. })
    ));
}

#[test]
fn verify_uncached_bypasses_and_does_not_populate_cache() {
    // Use unique before/after hashes so parallel unit tests never collide in
    // the shared process-local cache.
    let before = Hash::bytes(b"uncached-bypass-before-unique");
    let after = Hash::bytes(b"uncached-bypass-after-unique");
    let payload = b"uncached-bypass-payload".as_slice();
    let digest = Hash::bytes(payload);

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    let mut external: CheckerMap = FastHashMap::default();
    external.insert(
        "counted-ext".into(),
        claim_checker(move |_, _, _| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }),
    );

    let cert = ReflCert {
        version: 1,
        pass: "check".into(),
        claims: vec![Claim {
            relation: "counted-ext".into(),
            before,
            after,
            proof: digest,
            ..Claim::default()
        }],
        ..ReflCert::default()
    };
    let load = |h: Hash| (h == digest).then_some(payload);

    // Calling verify_uncached twice invokes the checker twice and does NOT
    // populate the cache.
    cert.verify_uncached(load, Some(&external)).unwrap();
    cert.verify_uncached(load, Some(&external)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Now calling cached verify must invoke the checker once (proving
    // verify_uncached did NOT populate the cache), then cache it.
    cert.verify(load, Some(&external)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    // Second cached verify hits the cache (no new invocation).
    cert.verify(load, Some(&external)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    // Calling verify_uncached again MUST bypass the warm cache and invoke the
    // checker from scratch.
    cert.verify_uncached(load, Some(&external)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

#[test]
fn parallel_verify_uncached_heterogeneous_batch_and_deterministic_first_error() {
    let mut payloads: FastHashMap<Hash, Vec<u8>> = FastHashMap::default();
    let add_payload = |map: &mut FastHashMap<Hash, Vec<u8>>, bytes: Vec<u8>| -> Hash {
        let h = Hash::bytes(&bytes);
        map.insert(h, bytes);
        h
    };

    let x = Expr::var(0);
    let y = Expr::var(1);
    let bdd_h = add_payload(
        &mut payloads,
        encode_bv_pair_payload(&Expr::xor(x.clone(), x.clone()), &Expr::const_val(0)),
    );
    let ring_h = add_payload(
        &mut payloads,
        encode_bv_pair_payload(
            &Expr::mul(
                Expr::add(x.clone(), y.clone()),
                Expr::sub(x.clone(), y.clone()),
            ),
            &Expr::sub(
                Expr::mul(x.clone(), x.clone()),
                Expr::mul(y.clone(), y.clone()),
            ),
        ),
    );
    let magic_h = add_payload(
        &mut payloads,
        encode_magic_division_payload(
            false,
            3,
            0x5555_5555_5555_5556_u64 as i64,
            0,
            &hi_bv::signed_div_template(3, 0x5555_5555_5555_5556_u64 as i64, 0),
        ),
    );
    let tensor_h = add_payload(&mut payloads, b"T(*(L0,L1))\n*(T(L1),T(L0))".to_vec());
    let vg_h = add_payload(&mut payloads, make_vg_payload(true));

    // Build 64 diverse valid claims to verify concurrently via rayon.
    let mut claims = Vec::with_capacity(64);
    for i in 0..64u64 {
        let claim = match i % 7 {
            0 => {
                let text = format!("add {i} {} {}", i + 1, 2 * i + 1);
                Claim {
                    relation: "fold".into(),
                    proof: add_payload(&mut payloads, text.into_bytes()),
                    ..Claim::default()
                }
            }
            1 => Claim {
                relation: "bdd".into(),
                proof: bdd_h,
                ..Claim::default()
            },
            2 => Claim {
                relation: "ring".into(),
                proof: ring_h,
                ..Claim::default()
            },
            3 => Claim {
                relation: "magic-division".into(),
                proof: magic_h,
                ..Claim::default()
            },
            4 => Claim {
                relation: "tensor-equal".into(),
                proof: tensor_h,
                ..Claim::default()
            },
            5 => Claim {
                relation: "value-graph".into(),
                proof: vg_h,
                ..Claim::default()
            },
            _ => Claim {
                relation: REL_CHECKED.into(),
                before: hash_byte(i as u8),
                after: hash_byte(i as u8),
                ..Claim::default()
            },
        };
        claims.push(claim);
    }

    let cert = ReflCert {
        version: 1,
        pass: "parallel-opt".into(),
        claims,
        ..ReflCert::default()
    };

    cert.verify_uncached(|h| payloads.get(&h).map(Vec::as_slice), None)
        .expect("64-claim heterogeneous batch must pass in parallel");

    // Inject multiple failures at indices 7 (deliberately slow external failure),
    // 19 (instant unknown relation), 31 (instant bad fold), and 50 (missing payload).
    // Deterministic earliest-claim error ordering MUST ALWAYS return index 7!
    let slow_hash = add_payload(&mut payloads, b"slow-fail".to_vec());
    let bad_fold_hash = add_payload(&mut payloads, b"add 1 2 999".to_vec());

    let mut failing = cert.clone();
    failing.claims[7] = Claim {
        relation: "slow-fail".into(),
        proof: slow_hash,
        ..Claim::default()
    };
    failing.claims[19] = Claim {
        relation: "bogus-relation".into(),
        ..Claim::default()
    };
    failing.claims[31] = Claim {
        relation: "fold".into(),
        proof: bad_fold_hash,
        ..Claim::default()
    };
    failing.claims[50] = Claim {
        relation: "fold".into(),
        proof: Hash::bytes(b"nonexistent-payload"),
        ..Claim::default()
    };

    let mut external: CheckerMap = FastHashMap::default();
    external.insert(
        "slow-fail".into(),
        claim_checker(|_, _, _| {
            std::thread::sleep(Duration::from_millis(15));
            Err(CertError::External("slow failure at 7".into()))
        }),
    );

    for run in 0..5 {
        let err = failing
            .verify_uncached(|h| payloads.get(&h).map(Vec::as_slice), Some(&external))
            .expect_err("must fail");
        match err {
            CertError::ClaimFailed {
                index,
                ref relation,
                ..
            } => {
                assert_eq!(index, 7, "run {run}: expected earliest failing index 7");
                assert_eq!(relation, "slow-fail");
            }
            other => panic!("run {run}: expected ClaimFailed at index 7, got {other:?}"),
        }
    }

    // Remove the failure at index 7; now index 19 (NotProof) MUST win over 31 and 50.
    failing.claims[7] = cert.claims[7].clone();
    let err = failing
        .verify_uncached(|h| payloads.get(&h).map(Vec::as_slice), Some(&external))
        .expect_err("must fail at 19");
    assert!(
        matches!(err, CertError::NotProof { index: 19, ref relation } if relation == "bogus-relation"),
        "expected NotProof at 19, got {err:?}"
    );
}

#[test]
fn value_graph_digest_binding_enforces_before_and_after_hashes() {
    let raw_vg = make_vg_payload(true);
    let before = Hash::bytes(b"mir-fn-before-v1");
    let after = Hash::bytes(b"mir-fn-after-v1");
    let bound = crate::encode_bound_value_graph(before, after, &raw_vg);
    let bound_hash = Hash::bytes(&bound);
    let raw_hash = Hash::bytes(&raw_vg);

    for rel in ["value-graph", "machine-value-graph"] {
        // 1. Valid HILVG2 bound claim passes verify & verify_uncached.
        let cert = ReflCert {
            version: 1,
            pass: "encode".into(),
            before_ir: before,
            after_ir: after,
            claims: vec![Claim {
                relation: rel.into(),
                before,
                after,
                solver: Hash::ZERO,
                proof: bound_hash,
            }],
            ..ReflCert::default()
        };
        cert.verify(|h| (h == bound_hash).then_some(bound.as_slice()), None)
            .expect("bound HILVG2 claim must pass verify");
        cert.verify_uncached(|h| (h == bound_hash).then_some(bound.as_slice()), None)
            .expect("bound HILVG2 claim must pass verify_uncached");

        // 2. Swapping claim.before or claim.after to a different IR hash MUST fail!
        let mut wrong_before = cert.clone();
        wrong_before.claims[0].before = Hash::bytes(b"different-before");
        let err = wrong_before
            .verify_uncached(|h| (h == bound_hash).then_some(bound.as_slice()), None)
            .expect_err("wrong before digest must fail");
        assert!(
            matches!(
                err,
                CertError::ClaimFailed {
                    index: 0,
                    ref source,
                    ..
                } if matches!(**source, CertError::DigestBindingMismatch { side: "before", .. })
            ),
            "expected before DigestBindingMismatch, got {err:?}"
        );

        let mut wrong_after = cert.clone();
        wrong_after.claims[0].after = Hash::bytes(b"different-after");
        let err = wrong_after
            .verify_uncached(|h| (h == bound_hash).then_some(bound.as_slice()), None)
            .expect_err("wrong after digest must fail");
        assert!(
            matches!(
                err,
                CertError::ClaimFailed {
                    index: 0,
                    ref source,
                    ..
                } if matches!(**source, CertError::DigestBindingMismatch { side: "after", .. })
            ),
            "expected after DigestBindingMismatch, got {err:?}"
        );

        // 3. Strict checker map rejects unbound HILVG1 payloads while accepting HILVG2.
        let mut strict_checkers = CheckerMap::default();
        crate::register_strict_vg_checkers(&mut strict_checkers);
        cert.verify_uncached(
            |h| (h == bound_hash).then_some(bound.as_slice()),
            Some(&strict_checkers),
        )
        .expect("strict vg checker accepts HILVG2");

        let unbound_cert = ReflCert {
            version: 1,
            pass: "encode".into(),
            before_ir: before,
            after_ir: after,
            claims: vec![Claim {
                relation: rel.into(),
                before,
                after,
                solver: Hash::ZERO,
                proof: raw_hash,
            }],
            ..ReflCert::default()
        };
        // Standalone HILVG1 still passes default verify for compatibility...
        unbound_cert
            .verify_uncached(|h| (h == raw_hash).then_some(raw_vg.as_slice()), None)
            .expect("standalone HILVG1 passes default verifier");
        // ...but fails when strict digest-binding checker is registered!
        assert!(
            unbound_cert
                .verify_uncached(
                    |h| (h == raw_hash).then_some(raw_vg.as_slice()),
                    Some(&strict_checkers)
                )
                .is_err(),
            "strict vg checker must reject unbound HILVG1"
        );
    }

    // 4. Truncated HILVG2 header and zero IR digest rejected.
    assert!(crate::verify_value_graph_bound(before, after, b"HILVG2short").is_err());
    let zero_bound = crate::encode_bound_value_graph(Hash::ZERO, after, &raw_vg);
    assert!(crate::verify_value_graph_bound(Hash::ZERO, after, &zero_bound).is_err());
}
