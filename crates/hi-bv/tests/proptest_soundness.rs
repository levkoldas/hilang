use hi_bv::{
    Expr, canonical, decode, encode, equivalent, eval, mul_hi_unsigned, prove_equal, ring_equal,
    ring_key,
};
use proptest::prelude::*;

fn arb_leaf() -> BoxedStrategy<Expr> {
    prop_oneof![
        (0u32..3).prop_map(Expr::var),
        prop_oneof![
            Just(0u64),
            Just(1u64),
            Just(2u64),
            Just(3u64),
            Just(7u64),
            Just(u64::MAX),
            Just(1u64 << 63),
            any::<u64>(),
        ]
        .prop_map(Expr::const_val),
    ]
    .boxed()
}

fn arb_expr() -> BoxedStrategy<Expr> {
    arb_leaf()
        .prop_recursive(3, 24, 3, |inner| {
            prop_oneof![
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::add(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::sub(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::and(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::or(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::xor(a, b)),
                (inner.clone(), 0u64..16).prop_map(|(a, c)| Expr::mul(a, Expr::const_val(c))),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::mul(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::mul_hi(a, b)),
                (inner.clone(), 0u64..64).prop_map(|(a, n)| Expr::shl(a, n)),
                (inner.clone(), 0u64..64).prop_map(|(a, n)| Expr::sar(a, n)),
                inner.clone().prop_map(Expr::not),
                inner.clone().prop_map(Expr::ctz),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_eq(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_ne(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_lt(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_le(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_gt(a, b)),
                (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::set_ge(a, b)),
                (inner.clone(), inner.clone(), inner).prop_map(|(c, t, f)| Expr::select(c, t, f)),
            ]
        })
        .boxed()
}

fn arb_ring_expr() -> BoxedStrategy<Expr> {
    prop_oneof![
        (0u32..3).prop_map(Expr::var),
        (0u64..16).prop_map(Expr::const_val),
    ]
    .prop_recursive(3, 20, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::add(a, b)),
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::sub(a, b)),
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Expr::mul(a, b)),
            (inner.clone(), 0u64..64).prop_map(|(a, n)| Expr::shl(a, n)),
            inner.prop_map(Expr::not),
        ]
    })
    .boxed()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn prove_equal_sound_against_concrete_eval(
        a in arb_expr(),
        b in arb_expr(),
        inputs in prop::collection::vec(prop::array::uniform3(any::<u64>()), 1..16),
    ) {
        if prove_equal(&a, &b, 1 << 14) {
            for inp in inputs {
                prop_assert_eq!(eval(&a, &inp), eval(&b, &inp));
            }
        }
    }

    #[test]
    fn ring_equal_sound_against_concrete_eval(
        a in arb_ring_expr(),
        b in arb_ring_expr(),
        inputs in prop::collection::vec(prop::array::uniform3(any::<u64>()), 1..16),
    ) {
        if ring_equal(&a, &b) {
            for inp in inputs {
                prop_assert_eq!(eval(&a, &inp), eval(&b, &inp));
            }
        }
    }

    #[test]
    fn ring_key_matches_ring_equal(a in arb_ring_expr(), b in arb_ring_expr()) {
        let name = |e: &Expr| {
            e.encode()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        if let (Some(ka), Some(kb)) = (ring_key(&a, name), ring_key(&b, name)) {
            prop_assert_eq!(ka == kb, ring_equal(&a, &b));
        }
    }

    #[test]
    fn equivalent_sound_and_reflexive(
        a in arb_expr(),
        b in arb_expr(),
        inp in prop::array::uniform3(any::<u64>()),
    ) {
        prop_assert!(equivalent(&a, &a, 1 << 16).is_some());
        if equivalent(&a, &b, 1 << 14).is_some() {
            prop_assert_eq!(eval(&a, &inp), eval(&b, &inp));
        }
    }

    #[test]
    fn codec_roundtrip_preserves_bytes_and_eval(
        e in arb_expr(),
        inp in prop::array::uniform3(any::<u64>()),
    ) {
        let bytes = encode(&e);
        let back = decode(&bytes).expect("valid encoding must decode");
        prop_assert_eq!(encode(&back), bytes);
        prop_assert_eq!(eval(&back, &inp), eval(&e, &inp));
    }

    #[test]
    fn canonical_preserves_equivalence(
        a in arb_expr(),
        b in arb_expr(),
    ) {
        let (ca, cb, n) = canonical(&a, &b);
        prop_assert!(n <= 3);
        if ring_equal(&a, &b) {
            prop_assert!(ring_equal(&ca, &cb));
        }
    }

    #[test]
    fn umul_hi_matches_u128(x in any::<u64>(), y in any::<u64>()) {
        let expr = Expr::umul_hi(Expr::var(0), Expr::var(1));
        prop_assert_eq!(eval(&expr, &[x, y]), mul_hi_unsigned(x, y));
    }
}
