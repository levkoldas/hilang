//! Unit and subsystem integration tests for `hi-core`:
//! - `unify`: Miller pattern unification, occurs/scope checks, β-reducing zonk
//! - `prover`: v4 CBOR certificates replayed by `hi_kernel::verify_certificate`
//!   (Farkas, Gomory/Presburger integer cuts, DPLL splitting, nonlinear product/square
//!   lemmas, congruence closure, E-matching, CEGIS MBQI)
//! - `smtlib`: SMT-LIB2 emission with HILANG helper definitions
//! - `lowering` & `midend`: all 10 `MIDEND_PASSES` + `recertify` + `hi_kernel::check_module`,
//!   `monomorphize`, `defunctionalize`, `specialize_known_closures`, `lower_effects`,
//!   `erase_proofs`, `seal`, `interface_seal`
//! - `stdlib`: embedded 89-file archive resolution & independent stdlib modules

use std::fs;
use std::path::PathBuf;

use hi_base::{Mult, Span, det_set};
use hi_core::{
    MIDEND_PASSES, MetaStore, certify, defunctionalize, elaborate, erase_proofs, interface_seal,
    lower_effects, midend, monomorphize, recertify, render_smtlib, run_midend_pass, seal,
    specialize_known_closures, stdlib,
};
use hi_hash::Hash;
use hi_kernel::ast::{Binding, Term, TermKind, int_type, var_term};
use hi_kernel::cert_replay::verify_certificate;
use hi_kernel::{check, check_module, decode_module_data};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn with_no_prelude(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 20);
    let mut inserted = false;
    for line in src.lines() {
        if !inserted && line.trim_start().starts_with("module ") {
            out.push_str("@[no_prelude] ");
            inserted = true;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[test]
fn unify_miller_pattern_and_zonk() {
    let mut ms = MetaStore::default();
    let m = ms.fresh(Span::ZERO);
    let x = var_term("x");
    let y = var_term("y");

    // ?m x y =?= pair y x  =>  ?m := λx y. pair y x
    let lhs = Term {
        kind: TermKind::App,
        args: vec![m.clone(), x.clone(), y.clone()],
        ..Term::default()
    };
    let rhs = Term {
        kind: TermKind::App,
        args: vec![var_term("pair"), y.clone(), x.clone()],
        ..Term::default()
    };
    let mut bound = det_set();
    bound.insert("x".to_string());
    bound.insert("y".to_string());
    ms.unify(&lhs, &rhs, &bound, None)
        .expect("Miller pattern unification should succeed");

    let app = Term {
        kind: TermKind::App,
        args: vec![m.clone(), var_term("a"), var_term("b")],
        ..Term::default()
    };
    let (zonked, pending) = ms.zonk(&app);
    assert!(!pending);
    assert_eq!(zonked.kind, TermKind::App);
    assert_eq!(zonked.args.len(), 3);
    assert_eq!(zonked.args[0].name, "pair");
    assert_eq!(zonked.args[1].name, "b");
    assert_eq!(zonked.args[2].name, "a");

    // Occurs check must reject ?m2 =?= f ?m2
    let m2 = ms.fresh(Span::ZERO);
    let self_app = Term {
        kind: TermKind::App,
        args: vec![var_term("f"), m2.clone()],
        ..Term::default()
    };
    assert!(
        ms.unify(&m2, &self_app, &det_set(), None).is_err(),
        "occurs check must reject cyclic solution"
    );

    // Scope check must reject ?m3 =?= bound_x when bound_x is bound
    let m3 = ms.fresh(Span::ZERO);
    let lam_lhs = Term {
        kind: TermKind::Lam,
        binds: vec![Binding::new("z".to_string(), Mult::Unrestricted, int_type())],
        args: vec![m3],
        ..Term::default()
    };
    let lam_rhs = Term {
        kind: TermKind::Lam,
        binds: vec![Binding::new("z".to_string(), Mult::Unrestricted, int_type())],
        args: vec![var_term("z")],
        ..Term::default()
    };
    assert!(
        ms.unify(&lam_lhs, &lam_rhs, &det_set(), None).is_err(),
        "scope check must reject escaping bound variable"
    );
}

#[test]
fn prover_v4_cbor_certificates_replay_in_kernel() {
    let cases: &[(&str, &[&str], &[&str])] = &[
        // Pure linear Farkas
        ("x + y ≥ 3", &["x ≥ 1", "y ≥ 2"], &[]),
        // Integer cut (parity / Gomory)
        ("2 * x ≠ 1", &[], &[]),
        // DPLL disjunction splitting
        ("x ≥ 0", &["(x ≥ 1 ∨ x ≥ 2)"], &[]),
        // Nonlinear square lemma
        ("x * x ≥ 0", &[], &[]),
        // Nonlinear product lemma
        ("a * b ≥ 0", &["a ≥ 0", "b ≥ 0"], &[]),
        // Theory combination congruence
        ("f(x) = f(y)", &["x = y"], &[]),
        // Bounded universal quantifier E-matching
        (
            "array_get(a, k) ≥ 0",
            &["0 ≤ k", "k < len(a)", "(∀ %0 ∈ [0, -1 + len(a)], array_get(a, %0) ≥ 0)"],
            &[],
        ),
    ];

    for &(goal, hyps, ints) in cases {
        let hvec: Vec<String> = hyps.iter().map(|s| (*s).to_string()).collect();
        let ivec: Vec<String> = ints.iter().map(|s| (*s).to_string()).collect();
        let (cert, _) = certify(goal, &hvec, &ivec, Hash::ZERO)
            .unwrap_or_else(|e| panic!("prover failed on {goal:?}: {e}"));
        verify_certificate(&cert, goal, &hvec)
            .unwrap_or_else(|e| panic!("kernel cert_replay rejected {goal:?}: {e}"));
    }

    // Counterexample must fail
    assert!(
        certify("x ≥ 1", &["x ≥ 0".to_string()], &[], Hash::ZERO).is_err(),
        "unsound goal must be rejected"
    );
}

#[test]
fn smtlib_emitter_renders_valid_script() {
    let script = render_smtlib(
        "array_get(a, i) ≥ 0",
        &[
            "0 ≤ i".to_string(),
            "i < len(a)".to_string(),
            "(∀ %0 ∈ [0, -1 + len(a)], array_get(a, %0) ≥ 0)".to_string(),
        ],
    )
    .expect("render_smtlib");
    assert!(script.contains("(set-logic ALL)"));
    assert!(script.contains("(check-sat)"));
    assert!(script.contains(":named h0"));
    assert!(script.contains(":named goal"));
}

#[test]
fn lowering_and_all_10_midend_passes_verify_in_kernel() {
    let src = r#"
@[no_prelude]
module test::pipeline where
  effect Ask { ask : Int -> Int }

  handler answer : Ask where
    op ask x => resume k (x + 10)

  total fn id {A : Type} (x : A) : A = x

  total fn apply_twice (f : Int -> Int) (x : Int) : Int = f (f x)

  total fn inc (x : Int) : Int = x + 1

  total fn use_ho (n : Int) : Int = apply_twice inc (id n)

  total fn ask_plus (n : Int) : Int ! {Ask} =
    let a = perform ask(n) in a + 1

  total fn run_ask (n : Int) : Int =
    handle answer with ask_plus n

  total fn guarded (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 1} =
    if x ≥ 1 then x else 0

  total fn caller (y : {v : Int | v ≥ 2}) : {r : Int | r ≥ 1} =
    guarded y

  theorem inc_ge (x : Int) : inc x ≥ x := by { simp }
"#;
    let m = elaborate(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("elaborate");
    check(&m).expect("initial kernel check");
    let md = decode_module_data(&m.data).expect("decode");

    // Seals
    let s1 = seal(&m).expect("seal");
    assert_eq!(s1, seal(&m).expect("seal"));
    assert_ne!(s1, Hash::ZERO);
    assert_ne!(interface_seal(&md), Hash::ZERO);

    // Every one of the 10 MIDEND_PASSES with recertify + hi_kernel::check_module
    assert_eq!(MIDEND_PASSES.len(), 10);
    for &pass in MIDEND_PASSES {
        let (out, rep) = run_midend_pass(pass, md.clone())
            .unwrap_or_else(|e| panic!("midend pass {pass} failed: {e}"));
        if pass == "smt-peephole" {
            assert!(
                rep.branches_decided >= 1,
                "smt-peephole should eliminate redundant `if x ≥ 1` in guarded"
            );
        }
        check_module(&out)
            .unwrap_or_else(|e| panic!("kernel check after {pass} failed: {e}"));
    }

    // Full midend + recertify + kernel check
    let (opt_md, rep) = midend(md.clone()).expect("full midend");
    assert!(
        rep.branches_decided >= 1,
        "expected branches_decided >= 1, got {rep:?}"
    );
    let recert = recertify(opt_md).expect("recertify");
    check_module(&recert).expect("kernel check after full midend");

    // Full lowering pipeline: monomorphize -> defunctionalize -> specialize -> lower_effects -> erase_proofs
    let mono = monomorphize(md).expect("monomorphize");
    let (defunc, closures) = defunctionalize(mono).expect("defunctionalize");
    assert!(closures >= 1, "expected defunctionalized closure(s)");
    let (spec, _) = specialize_known_closures(defunc);
    let (eff, stats) = lower_effects(spec, "").expect("lower_effects");
    assert!(stats.handlers >= 1, "expected lowered handler");
    let (erased, erased_count) = erase_proofs(eff);
    assert_eq!(erased_count, 1, "expected inc_ge theorem proof erased");
    assert!(
        erased
            .decls
            .iter()
            .all(|d| d.proof.is_none() && d.decrease_proof.is_none()),
        "erase_proofs should clear all declaration proofs"
    );
}

#[test]
fn embedded_stdlib_archive_has_all_89_modules() {
    let paths = stdlib::std_module_paths();
    assert_eq!(paths.len(), 89);
    for p in &paths {
        assert!(stdlib::std_source(p).is_some(), "missing source for {p}");
    }
    // Verify core prelude-free stdlib modules elaborate & pass hi_kernel::check
    for p in [
        "std::bool",
        "std::nat",
        "std::int",
        "std::option",
        "std::result",
        "std::char",
        "std::effects",
        "std::ad",
        "std::field",
        "std::genref",
    ] {
        let (m, _md, _h) = stdlib::std_module(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        check(&m).unwrap_or_else(|e| panic!("{p} kernel check: {e}"));
    }
}

#[test]
fn standalone_benchmarks_pass_kernel_check() {
    let dir = repo_root().join("benchmarks");
    for name in ["bitops_hash.hi", "collatz.hi", "fib_iter.hi"] {
        let src = with_no_prelude(&fs::read_to_string(dir.join(name)).unwrap());
        let m = elaborate(src.as_bytes(), Hash::bytes(src.as_bytes()))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        check(&m).unwrap_or_else(|e| panic!("{name} kernel check: {e}"));
    }
}
