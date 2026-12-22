use hi_base::{IrKind, Module, Mult, Span};
use hi_hash::{CborValue, Hash};

use crate::ast::{
    ARRAY_SET_IN_PLACE, ALL_RIGHTS, Binding, Case, Certificate, Clause, CompOp, Contract, Ctor,
    Decl, Field, Formula, Grade, ModuleData, Obligation, Op, Pattern, PatternKind, Proof,
    ProofKind, RIGHT_EXEC, RIGHT_READ, Row, Term, TermKind, array_of, bool_type, con, int_lit,
    int_type, nat_type, prop_type, type_sort, unit_type, var_term,
};
use crate::cert_replay::{CERT_CHECKER, CERT_SOLVER, CERT_VERSION, cert_env_digest, replay_certificate, verify_certificate};
use crate::formula::{atom_f, canon_text, lin_atom, lin_const, parse_formula};
use crate::nbe::def_eq_in;
use crate::proofcheck::{STEP_HYP, STEP_THEORY};
use crate::{
    CheckHooks, Ctx, KEnv, ReplayOnlyHooks, check, check_and_decode, check_module,
    check_module_with, decode_module_data, encode_module_data,
};

// ---------------------------------------------------------------------------
// Test Builders
// ---------------------------------------------------------------------------

fn make_cert_payload(
    goal: &str,
    hyps: &[&str],
    steps: Vec<CborValue>,
    cong: Vec<CborValue>,
    lemmas: Vec<CborValue>,
    tree: CborValue,
) -> Vec<u8> {
    let hyps_v: Vec<CborValue> = hyps.iter().map(|s| CborValue::Text((*s).to_string())).collect();
    CborValue::Map(vec![
        (CborValue::Text("version".into()), CborValue::Uint(CERT_VERSION)),
        (CborValue::Text("goal".into()), CborValue::Text(goal.into())),
        (CborValue::Text("hyps".into()), CborValue::Array(hyps_v)),
        (CborValue::Text("steps".into()), CborValue::Array(steps)),
        (CborValue::Text("cong".into()), CborValue::Array(cong)),
        (CborValue::Text("lemmas".into()), CborValue::Array(lemmas)),
        (CborValue::Text("tree".into()), tree),
    ])
    .encode_canonical()
}

fn make_cert(
    goal: &str,
    hyps: &[&str],
    steps: Vec<CborValue>,
    cong: Vec<CborValue>,
    lemmas: Vec<CborValue>,
    tree: CborValue,
) -> Certificate {
    let proof = make_cert_payload(goal, hyps, steps, cong, lemmas, tree);
    let hyps_s: Vec<String> = hyps.iter().map(|s| (*s).to_string()).collect();
    Certificate {
        version: 1,
        source: Hash::ZERO,
        goal: Hash::bytes(goal.as_bytes()),
        solver: CERT_SOLVER.to_string(),
        proof,
        checker: CERT_CHECKER.to_string(),
        env_digest: cert_env_digest(goal, &hyps_s),
    }
}

fn farkas(pairs: &[(u64, u64)]) -> CborValue {
    CborValue::Array(vec![
        CborValue::Uint(0),
        CborValue::Array(
            pairs
                .iter()
                .map(|&(i, w)| CborValue::Array(vec![CborValue::Uint(i), CborValue::Uint(w)]))
                .collect(),
        ),
    ])
}

fn cg_cut(pairs: &[(u64, u64)], child: CborValue) -> CborValue {
    CborValue::Array(vec![
        CborValue::Uint(1),
        CborValue::Array(
            pairs
                .iter()
                .map(|&(i, w)| CborValue::Array(vec![CborValue::Uint(i), CborValue::Uint(w)]))
                .collect(),
        ),
        child,
    ])
}

fn int_split(expr: &str, le_child: CborValue, ge_child: CborValue) -> CborValue {
    CborValue::Array(vec![
        CborValue::Uint(2),
        CborValue::Text(expr.into()),
        le_child,
        ge_child,
    ])
}

fn case_split(d: u64, kids: Vec<CborValue>) -> CborValue {
    CborValue::Array(vec![
        CborValue::Uint(3),
        CborValue::Uint(d),
        CborValue::Array(kids),
    ])
}

fn pi(name: &str, mult: Mult, dom: Term, cod: Term) -> Term {
    Term {
        kind: TermKind::Pi,
        binds: vec![Binding::new(name, mult, dom)],
        args: vec![cod],
        ty: Some(Box::new(type_sort(0))),
        ..Term::default()
    }
}

fn impl_pi(name: &str, dom: Term, cod: Term) -> Term {
    let mut b = Binding::new(name, Mult::Erased, dom);
    b.implicit = true;
    Term {
        kind: TermKind::Pi,
        binds: vec![b],
        args: vec![cod],
        ty: Some(Box::new(type_sort(0))),
        ..Term::default()
    }
}

fn app(args: Vec<Term>) -> Term {
    Term {
        kind: TermKind::App,
        args,
        ..Term::default()
    }
}

fn prim2(op: &str, a: Term, b: Term) -> Term {
    Term {
        kind: TermKind::Prim,
        name: op.into(),
        args: vec![a, b],
        ..Term::default()
    }
}

fn simple_fn(name: &str, params: Vec<Binding>, result: Term, body: Term) -> Decl {
    Decl {
        kind: "fn".into(),
        name: name.into(),
        params,
        result: Some(Box::new(result)),
        body: Some(Box::new(body)),
        ..Decl::default()
    }
}

fn base_module(decls: Vec<Decl>) -> ModuleData {
    ModuleData {
        version: 1,
        module: "test".into(),
        source: Hash::bytes(b"test-source"),
        decls,
        ..ModuleData::default()
    }
}

// ---------------------------------------------------------------------------
// 1. Canonical CBOR Wire Round-Trip & Strict Rejection
// ---------------------------------------------------------------------------

#[test]
fn wire_roundtrip_and_module_admission() {
    let f = simple_fn(
        "add1",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        int_type(),
        prim2("+", var_term("x"), int_lit(1)),
    );
    let md = base_module(vec![f]);
    let bytes = encode_module_data(&md);
    let decoded = decode_module_data(&bytes).expect("decode roundtrip");
    assert_eq!(decoded, md);

    let m = Module::new(IrKind::Core, bytes.clone());
    check(&m).expect("admit valid module");
    let decoded2 = check_and_decode(&m).expect("check_and_decode cached");
    assert_eq!(decoded2, md);

    // Tampered hash must be rejected
    let mut bad = m.clone();
    bad.hash = Hash::bytes(b"forged");
    assert!(check(&bad).is_err());

    // Trailing bytes must be rejected
    let mut trailing = bytes;
    trailing.push(0x00);
    assert!(decode_module_data(&trailing).is_err());
}

#[test]
fn wire_rejects_half_law_decl() {
    let mut d = simple_fn("f", vec![], int_type(), int_lit(0));
    d.law_lhs = Some(Box::new(int_lit(1)));
    // law_rhs is None — encoder writes it so decoder strictly rejects half-law
    let md = base_module(vec![d]);
    let bytes = encode_module_data(&md);
    assert!(decode_module_data(&bytes).is_err());
}

// ---------------------------------------------------------------------------
// 2. Certificate Replay (Farkas, CG Cut, Int Split, Case Split, Quantifiers,
//    Congruence, Product Lemmas, Tamper Rejection)
// ---------------------------------------------------------------------------

#[test]
fn cert_replay_farkas_and_tamper_rejection() {
    // Goal: x ≥ 0 under hyp: x ≥ 1
    // Refutation rows:
    //   row 0 (hyp x ≥ 1): -x + 1 ≤ 0
    //   row 1 (¬goal x < 0): x + 1 ≤ 0
    // Farkas: 1*row0 + 1*row1 => 2 ≤ 0 (contradiction!)
    let c = make_cert("x ≥ 0", &["x ≥ 1"], vec![], vec![], vec![], farkas(&[(0, 1), (1, 1)]));
    verify_certificate(&c, "x ≥ 0", &["x ≥ 1".into()]).expect("valid Farkas cert");

    // Wrong goal string rejected
    assert!(verify_certificate(&c, "x ≥ 1", &["x ≥ 1".into()]).is_err());
    // Wrong hypotheses rejected
    assert!(verify_certificate(&c, "x ≥ 0", &[]).is_err());
    // Tampered env digest rejected
    let mut bad = c.clone();
    bad.env_digest = Hash::ZERO;
    assert!(verify_certificate(&bad, "x ≥ 0", &["x ≥ 1".into()]).is_err());
    // Tampered goal hash rejected
    let mut bad2 = c.clone();
    bad2.goal = Hash::ZERO;
    assert!(verify_certificate(&bad2, "x ≥ 0", &["x ≥ 1".into()]).is_err());
    // Forged multiplier (0 weight) rejected
    let bad3 = make_cert("x ≥ 0", &["x ≥ 1"], vec![], vec![], vec![], farkas(&[(0, 0)]));
    assert!(verify_certificate(&bad3, "x ≥ 0", &["x ≥ 1".into()]).is_err());
    // Non-contradictory Farkas rejected
    let bad4 = make_cert("x ≥ 0", &["x ≥ 1"], vec![], vec![], vec![], farkas(&[(0, 1)]));
    assert!(verify_certificate(&bad4, "x ≥ 0", &["x ≥ 1".into()]).is_err());
}

#[test]
fn cert_replay_chvatal_gomory_cut() {
    // Goal: 2*x ≠ 1 (no hypotheses).
    // Refuted formula: 2*x = 1 => rows:
    //   row 0: 2*x - 1 ≤ 0
    //   row 1: -2*x + 1 ≤ 0
    // CG cut on row 0: gcd=2, ⌈-1/2⌉ = 0 => row 2: x ≤ 0
    // CG cut on row 1: gcd=2, ⌈1/2⌉ = 1 => row 3: -x + 1 ≤ 0
    // Farkas: row 2 + row 3 => 1 ≤ 0!
    let tree = cg_cut(&[(0, 1)], cg_cut(&[(1, 1)], farkas(&[(2, 1), (3, 1)])));
    let c = make_cert("2*x ≠ 1", &[], vec![], vec![], vec![], tree);
    verify_certificate(&c, "2*x ≠ 1", &[]).expect("CG cut refutes 2*x = 1 over Z");
}

#[test]
fn cert_replay_integer_split() {
    // Goal: x ≤ 0 ∨ x ≥ 1 (tautology over Z).
    // Negated goal: x > 0 ∧ x < 1 => row 0: -x + 1 ≤ 0, row 1: x ≤ 0
    // We test integer split explicitly on a valid problem: goal `false` from `x ≤ 0` and `x ≥ 1` via split on `x`.
    // Actually: goal `x ≤ 0 ∨ x ≥ 1` => negated: (x > 0 ∧ x < 1):
    //   row 0: -x + 1 ≤ 0  (from x > 0)
    //   row 1: x ≤ 0       (from x < 1)
    // Split on `x`:
    //   branch 1 (x ≤ 0 = row 2): row 0 + row 2 => 1 ≤ 0
    //   branch 2 (-x + 1 ≤ 0 = row 2): row 1 + row 2 => 1 ≤ 0
    let goal = "(x ≤ 0 ∨ x ≥ 1)";
    let tree = int_split("x", farkas(&[(0, 1), (2, 1)]), farkas(&[(1, 1), (2, 1)]));
    let c = make_cert(goal, &[], vec![], vec![], vec![], tree);
    verify_certificate(&c, goal, &[]).expect("integer split replays");
}

#[test]
fn cert_replay_case_split_and_congruence() {
    // Goal: f(a) = f(b) under hyp: a = b
    // Refutation:
    //   hyp a = b -> row 0: a - b ≤ 0, row 1: -a + b ≤ 0
    //   ¬goal f(a) ≠ f(b) -> pend 0: [f(a) < f(b), f(a) > f(b)]
    // Congruence pair [f(a), f(b)] adds:
    //   pend 1: [a ≠ b, f(a) = f(b)]
    // Case split on pend 1:
    //   j=0 (a ≠ b -> opens pend 1 = [a < b, a > b]):
    //     case split on pend 1:
    //       k=0 (a - b + 1 ≤ 0 = row 2): row 1 + row 2 => 1 ≤ 0
    //       k=1 (-a + b + 1 ≤ 0 = row 2): row 0 + row 2 => 1 ≤ 0
    //   j=1 (f(a) = f(b) -> row 2: f(a) - f(b) ≤ 0, row 3: -f(a) + f(b) ≤ 0):
    //     case split on pend 0 (f(a) < f(b), f(a) > f(b)):
    //       k=0 (f(a) - f(b) + 1 ≤ 0 = row 4): row 3 + row 4 => 1 ≤ 0
    //       k=1 (-f(a) + f(b) + 1 ≤ 0 = row 4): row 2 + row 4 => 1 ≤ 0
    let cong = vec![CborValue::Array(vec![
        CborValue::Text("f(a)".into()),
        CborValue::Text("f(b)".into()),
    ])];
    let tree = case_split(
        1,
        vec![
            case_split(1, vec![farkas(&[(1, 1), (2, 1)]), farkas(&[(0, 1), (2, 1)])]),
            case_split(0, vec![farkas(&[(3, 1), (4, 1)]), farkas(&[(2, 1), (4, 1)])]),
        ],
    );
    let c = make_cert("f(a) = f(b)", &["a = b"], vec![], cong, vec![], tree);
    verify_certificate(&c, "f(a) = f(b)", &["a = b".into()]).expect("congruence replay");
}

#[test]
fn cert_replay_product_lemmas() {
    // 1. Square lemma: x*x ≥ 0 (no premise trees needed, v == "")
    // Refutation: ¬(x*x ≥ 0) => x*x < 0 => row 0: x*x + 1 ≤ 0
    // Lemma ["x", "", null, null] => x*x ≥ 0 => row 1: -x*x ≤ 0
    // Farkas: row 0 + row 1 => 1 ≤ 0
    let sq_lemma = CborValue::Array(vec![
        CborValue::Text("x".into()),
        CborValue::Text("".into()),
        CborValue::Null,
        CborValue::Null,
    ]);
    let c1 = make_cert("x*x ≥ 0", &[], vec![], vec![], vec![sq_lemma], farkas(&[(0, 1), (1, 1)]));
    verify_certificate(&c1, "x*x ≥ 0", &[]).expect("square lemma replays");

    // 2. Product lemma: x*y ≥ 0 under hyps x ≥ 0, y ≥ 0
    // Base rows:
    //   row 0: -x ≤ 0
    //   row 1: -y ≤ 0
    //   row 2: x*y + 1 ≤ 0 (from ¬goal)
    // Premise tree U assumes x < 0 (row 3: x + 1 ≤ 0): row 0 + row 3 => 1 ≤ 0
    // Premise tree V assumes y < 0 (row 3: y + 1 ≤ 0): row 1 + row 3 => 1 ≤ 0
    // Lemma adds row 3: -x*y ≤ 0; final Farkas: row 2 + row 3 => 1 ≤ 0
    let prod_lemma = CborValue::Array(vec![
        CborValue::Text("x".into()),
        CborValue::Text("y".into()),
        farkas(&[(0, 1), (3, 1)]),
        farkas(&[(1, 1), (3, 1)]),
    ]);
    let c2 = make_cert(
        "x*y ≥ 0",
        &["x ≥ 0", "y ≥ 0"],
        vec![],
        vec![],
        vec![prod_lemma],
        farkas(&[(2, 1), (3, 1)]),
    );
    verify_certificate(&c2, "x*y ≥ 0", &["x ≥ 0".into(), "y ≥ 0".into()])
        .expect("product lemma replays");
}

#[test]
fn cert_replay_quantifier_skolem_and_universal() {
    // Goal: (∀ %0 ∈ [0, 5], %0 ≥ 0)
    // Negated goal: (∃ %0 ∈ [0, 5], %0 < 0)
    // Step 0: Skolemize (uint 0) -> witness %k0 with rows:
    //   row 0: -%k0 ≤ 0  (0 ≤ %k0)
    //   row 1: %k0 - 5 ≤ 0 (%k0 ≤ 5)
    //   row 2: %k0 + 1 ≤ 0 (%k0 < 0)
    // Farkas: row 0 + row 2 => 1 ≤ 0
    let goal = "(∀ %0 ∈ [0, 5], %0 ≥ 0)";
    let c = make_cert(
        goal,
        &[],
        vec![CborValue::Uint(0)],
        vec![],
        vec![],
        farkas(&[(0, 1), (2, 1)]),
    );
    verify_certificate(&c, goal, &[]).expect("Skolem quantifier replay");

    // Leftover quantifier step must be rejected!
    let extra = make_cert(
        goal,
        &[],
        vec![CborValue::Uint(0), CborValue::Uint(0)],
        vec![],
        vec![],
        farkas(&[(0, 1), (2, 1)]),
    );
    assert!(replay_certificate(&extra.proof, goal, &[]).is_err());

    // Universal instantiation:
    // Hyp: (∀ %0 ∈ [0, 10], f(%0) ≥ 1), Goal: f(3) ≥ 1
    // Instantiating universal at ["3"]: 0 ≤ 3 ≤ 10 fold to true -> row 0: -f(3) + 1 ≤ 0
    // Negated goal: f(3) < 1 -> row 1: f(3) ≤ 0
    // Farkas: row 0 + row 1 => 1 ≤ 0
    let hyp = "(∀ %0 ∈ [0, 10], f(%0) ≥ 1)";
    let c_univ = make_cert(
        "f(3) ≥ 1",
        &[hyp],
        vec![CborValue::Array(vec![CborValue::Text("3".into())])],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );
    verify_certificate(&c_univ, "f(3) ≥ 1", &[hyp.into()]).expect("universal instantiation replay");
}

// ---------------------------------------------------------------------------
// 3. NbE, SProp Proof Irrelevance & Large Elimination
// ---------------------------------------------------------------------------

#[test]
fn nbe_beta_delta_eta_and_sprop_irrelevance() {
    // Define a pure function `id_int (x : Int) : Int = x` and an SProp family `Sq : SProp`
    let id_fn = simple_fn(
        "id_int",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        int_type(),
        var_term("x"),
    );
    let sq_data = Decl {
        kind: "data".into(),
        name: "Sq".into(),
        result: Some(Box::new(Term {
            kind: TermKind::SProp,
            ..Term::default()
        })),
        ctors: vec![Ctor {
            name: "SqMk".into(),
            ty: Some(Box::new(con("Sq"))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    let md = base_module(vec![id_fn, sq_data]);
    let env = KEnv::build(&md, hi_base::det_map(), &ReplayOnlyHooks);
    let ctx = Ctx::new(&env)
        .bind("p1".into(), Some(con("Sq")), Mult::Unrestricted)
        .bind("p2".into(), Some(con("Sq")), Mult::Unrestricted);

    // δ + arithmetic folding: id_int (2 + 3) ≡ 5
    let lhs = app(vec![var_term("id_int"), prim2("+", int_lit(2), int_lit(3))]);
    assert!(def_eq_in(&ctx, &lhs, &int_lit(5)));

    // λ-η: (λ x. id_int x) ≡ id_int
    let eta_lam = Term {
        kind: TermKind::Lam,
        binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
        args: vec![app(vec![var_term("id_int"), var_term("x")])],
        ..Term::default()
    };
    assert!(def_eq_in(&ctx, &eta_lam, &var_term("id_int")));

    // SProp strict definitional proof irrelevance: p1 ≡ p2!
    assert!(def_eq_in(&ctx, &var_term("p1"), &var_term("p2")));
}

#[test]
fn prop_large_elimination_rejected_for_non_subsingleton() {
    // `data OrP : Prop where L : OrP | R : OrP` (2 constructors -> no large elim!)
    let or_prop = Decl {
        kind: "data".into(),
        name: "OrP".into(),
        result: Some(Box::new(prop_type())),
        ctors: vec![
            Ctor {
                name: "L".into(),
                ty: Some(Box::new(con("OrP"))),
                span: Span::ZERO,
            },
            Ctor {
                name: "R".into(),
                ty: Some(Box::new(con("OrP"))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let bad_elim = simple_fn(
        "bad",
        vec![Binding::new("p", Mult::Unrestricted, con("OrP"))],
        int_type(),
        Term {
            kind: TermKind::Match,
            args: vec![var_term("p")],
            cases: vec![
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "L".into(),
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(int_lit(0))),
                    span: Span::ZERO,
                },
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "R".into(),
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(int_lit(1))),
                    span: Span::ZERO,
                },
            ],
            ..Term::default()
        },
    );
    let md = base_module(vec![or_prop, bad_elim]);
    assert!(check_module(&md).is_err());
}

// ---------------------------------------------------------------------------
// 4. QTT Linearity, Erasure, Regions & Uniqueness
// ---------------------------------------------------------------------------

#[test]
fn qtt_rejects_erased_use_and_linear_duplication() {
    // Erased parameter used at runtime -> rejected
    let bad_erased = simple_fn(
        "use_erased",
        vec![Binding::new("x", Mult::Erased, int_type())],
        int_type(),
        var_term("x"),
    );
    assert!(check_module(&base_module(vec![bad_erased])).is_err());

    // Linear parameter used twice -> rejected
    let bad_dup = simple_fn(
        "dup_lin",
        vec![Binding::new("x", Mult::Linear, int_type())],
        int_type(),
        prim2("+", var_term("x"), var_term("x")),
    );
    assert!(check_module(&base_module(vec![bad_dup])).is_err());

    // Region without reset -> rejected; with reset -> accepted
    let bad_region = simple_fn(
        "leak_reg",
        vec![],
        int_type(),
        Term {
            kind: TermKind::NewRegion,
            binds: vec![Binding::new("r", Mult::Linear, con("Region"))],
            args: vec![int_lit(1)],
            ..Term::default()
        },
    );
    assert!(check_module(&base_module(vec![bad_region])).is_err());

    let ok_region = simple_fn(
        "ok_reg",
        vec![],
        unit_type(),
        Term {
            kind: TermKind::NewRegion,
            binds: vec![Binding::new("r", Mult::Linear, con("Region"))],
            args: vec![Term {
                kind: TermKind::Reset,
                name: "r".into(),
                ..Term::default()
            }],
            ..Term::default()
        },
    );
    check_module(&base_module(vec![ok_region])).expect("reset region accepted");
}

#[test]
fn uniqueness_rejects_inplace_on_shared_array_and_accepts_fresh() {
    // Shared (ω) array passed to array_set%inplace -> rejected
    let mut bad = simple_fn(
        "bad_inplace",
        vec![Binding::new("a", Mult::Unrestricted, array_of(int_type()))],
        array_of(int_type()),
        app(vec![
            var_term(ARRAY_SET_IN_PLACE),
            int_type(),
            var_term("a"),
            int_lit(0),
            int_lit(42),
        ]),
    );
    bad.effect = Row::single("alloc");
    assert!(check_module(&base_module(vec![bad])).is_err());

    // Fresh array_new passed to array_set%inplace -> accepted
    let mut good = simple_fn(
        "good_inplace",
        vec![],
        array_of(int_type()),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
            args: vec![
                app(vec![var_term("array_new"), int_type(), int_lit(4), int_lit(0)]),
                app(vec![
                    var_term(ARRAY_SET_IN_PLACE),
                    int_type(),
                    var_term("a"),
                    int_lit(0),
                    int_lit(42),
                ]),
            ],
            ..Term::default()
        },
    );
    good.effect = Row::single("alloc");
    check_module(&base_module(vec![good])).expect("fresh array inplace accepted");
}

// ---------------------------------------------------------------------------
// 5. Effect Rows, One-Shot Handlers & Resource Contracts
// ---------------------------------------------------------------------------

#[test]
fn effects_escape_and_handler_oneshot_checked() {
    let eff = Decl {
        kind: "effect".into(),
        name: "State".into(),
        ops: vec![Op {
            name: "get".into(),
            ty: Some(Box::new(int_type())),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    // Function performs State.get without declaring it in effect row -> rejected
    let escape_fn = simple_fn(
        "leaky",
        vec![],
        int_type(),
        Term {
            kind: TermKind::Perform,
            name: "State.get".into(),
            ..Term::default()
        },
    );
    assert!(check_module(&base_module(vec![eff.clone(), escape_fn])).is_err());

    // One-shot handler resuming twice -> rejected
    let bad_handler = Decl {
        kind: "handler".into(),
        name: "H".into(),
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "State.get".into(),
            patterns: vec![],
            body: Some(Box::new(prim2(
                "+",
                Term {
                    kind: TermKind::Resume,
                    args: vec![int_lit(1)],
                    ..Term::default()
                },
                Term {
                    kind: TermKind::Resume,
                    args: vec![int_lit(2)],
                    ..Term::default()
                },
            ))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    assert!(check_module(&base_module(vec![eff.clone(), bad_handler])).is_err());

    // `no_alloc` violated by `array_new` -> rejected
    let mut bad_no_alloc = simple_fn(
        "allocates",
        vec![],
        array_of(int_type()),
        app(vec![var_term("array_new"), int_type(), int_lit(2), int_lit(0)]),
    );
    bad_no_alloc.effect = Row::single("alloc");
    bad_no_alloc.contracts.push(Contract {
        kind: "no_alloc".into(),
        ..Contract::default()
    });
    assert!(check_module(&base_module(vec![bad_no_alloc])).is_err());
}

// ---------------------------------------------------------------------------
// 6. Positivity, Termination, Sessions, Capabilities, Flow & Coverage
// ---------------------------------------------------------------------------

#[test]
fn positivity_rejects_negative_and_accepts_nested_inductive() {
    // Negative occurrence: `data Bad where Mk : (Bad -> Int) -> Bad`
    let bad = Decl {
        kind: "data".into(),
        name: "Bad".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Mk".into(),
            ty: Some(Box::new(pi(
                "f",
                Mult::Unrestricted,
                pi("_", Mult::Unrestricted, con("Bad"), int_type()),
                con("Bad"),
            ))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    assert!(check_module(&base_module(vec![bad])).is_err());

    // Nested inductive: `data List (a : Type)` + `data Rose (a : Type) where Node : a -> List (Rose a) -> Rose a`
    let list_a = Term {
        kind: TermKind::Con,
        name: "List".into(),
        args: vec![var_term("a")],
        ..Term::default()
    };
    let list = Decl {
        kind: "data".into(),
        name: "List".into(),
        params: vec![Binding::new("a", Mult::Erased, type_sort(0))],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "Nil".into(),
                ty: Some(Box::new(impl_pi("a", type_sort(0), list_a.clone()))),
                span: Span::ZERO,
            },
            Ctor {
                name: "Cons".into(),
                ty: Some(Box::new(impl_pi(
                    "a",
                    type_sort(0),
                    pi(
                        "h",
                        Mult::Unrestricted,
                        var_term("a"),
                        pi("t", Mult::Unrestricted, list_a.clone(), list_a),
                    ),
                ))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let rose_a = Term {
        kind: TermKind::Con,
        name: "Rose".into(),
        args: vec![var_term("a")],
        ..Term::default()
    };
    let list_rose_a = Term {
        kind: TermKind::Con,
        name: "List".into(),
        args: vec![rose_a.clone()],
        ..Term::default()
    };
    let rose = Decl {
        kind: "data".into(),
        name: "Rose".into(),
        params: vec![Binding::new("a", Mult::Erased, type_sort(0))],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Node".into(),
            ty: Some(Box::new(impl_pi(
                "a",
                type_sort(0),
                pi(
                    "x",
                    Mult::Unrestricted,
                    var_term("a"),
                    pi("cs", Mult::Unrestricted, list_rose_a, rose_a),
                ),
            ))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    check_module(&base_module(vec![list, rose])).expect("nested inductive Rose accepted");
}

#[test]
fn termination_rejects_unmeasured_and_accepts_certified_metric() {
    let body = Term {
        kind: TermKind::If,
        args: vec![
            prim2("≤", var_term("n"), int_lit(0)),
            int_lit(0),
            app(vec![var_term("down"), prim2("-", var_term("n"), int_lit(1))]),
        ],
        ..Term::default()
    };
    // Without metric -> rejected
    let no_metric = simple_fn(
        "down",
        vec![Binding::new("n", Mult::Unrestricted, nat_type())],
        int_type(),
        body.clone(),
    );
    assert!(check_module(&base_module(vec![no_metric])).is_err());

    // With metric `n` and valid decrease certificates (n ≥ 0 is covered by hyp n ≥ 0,
    // and -1 + n < n is trivial `-1 < 0`!).
    let mut with_metric = simple_fn(
        "down",
        vec![Binding::new("n", Mult::Unrestricted, nat_type())],
        int_type(),
        body,
    );
    with_metric.metric = Some(Box::new(var_term("n")));
    // Goal `n ≥ 0` under hyp `n ≥ 0`:
    //   row 0 (hyp n ≥ 0): -n ≤ 0
    //   row 1 (¬goal n < 0): n + 1 ≤ 0
    //   Farkas: row 0 + row 1 => 1 ≤ 0
    let mut md = base_module(vec![with_metric]);
    // 1. Termination decrease cert: `n ≥ 0` under `n ≥ 0`
    let goal = canon_text(&atom_f(lin_atom("n"), CompOp::Ge, lin_const(0))).unwrap();
    let hyp = goal.clone();
    let c = make_cert(&goal, &[&hyp], vec![], vec![], vec![], farkas(&[(0, 1), (1, 1)]));
    md.obligations.push(Obligation {
        id: 1,
        kind: "termination".into(),
        goal: goal.clone(),
        assumptions: vec![hyp],
        cert_hash: c.content_hash(),
        discharged: true,
        solver: CERT_SOLVER.into(),
        ..Obligation::default()
    });
    md.certificates.push(c);

    // 2. Nat precondition VC for `down (n - 1)` in `else` branch (`n > 0`):
    //    Goal: `-1 + n ≥ 0`, Hyp: `n > 0`
    //    row 0 (hyp n > 0): -n + 1 ≤ 0
    //    row 1 (¬goal -1 + n < 0): n ≤ 0
    //    Farkas: row 0 + row 1 => 1 ≤ 0
    let pre_goal = "-1 + n ≥ 0";
    let pre_hyp = "n > 0";
    let c2 = make_cert(pre_goal, &[pre_hyp], vec![], vec![], vec![], farkas(&[(0, 1), (1, 1)]));
    md.obligations.push(Obligation {
        id: 2,
        kind: "precondition".into(),
        goal: pre_goal.into(),
        assumptions: vec![pre_hyp.into()],
        cert_hash: c2.content_hash(),
        discharged: true,
        solver: CERT_SOLVER.into(),
        ..Obligation::default()
    });
    md.certificates.push(c2);
    check_module(&md).expect("certified linear termination accepted");
}

#[test]
fn sessions_capabilities_flow_and_coverage() {
    // 1. Session protocol duality accepted vs mismatch rejected
    let end_t = Term {
        kind: TermKind::Sess,
        text: "end".into(),
        ..Term::default()
    };
    let send_int = Term {
        kind: TermKind::Sess,
        name: "B".into(),
        text: "send".into(),
        args: vec![int_type(), end_t.clone()],
        ..Term::default()
    };
    let recv_int = Term {
        kind: TermKind::Sess,
        name: "A".into(),
        text: "recv".into(),
        args: vec![int_type(), end_t.clone()],
        ..Term::default()
    };
    let recv_bool = Term {
        kind: TermKind::Sess,
        name: "A".into(),
        text: "recv".into(),
        args: vec![bool_type(), end_t],
        ..Term::default()
    };
    let ok_proto = Decl {
        kind: "protocol".into(),
        name: "Ping".into(),
        fields: vec![
            Field {
                name: "A".into(),
                ty: Some(Box::new(send_int.clone())),
                span: Span::ZERO,
            },
            Field {
                name: "B".into(),
                ty: Some(Box::new(recv_int)),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    check_module(&base_module(vec![ok_proto])).expect("dual protocol accepted");

    let bad_proto = Decl {
        kind: "protocol".into(),
        name: "BadPing".into(),
        fields: vec![
            Field {
                name: "A".into(),
                ty: Some(Box::new(send_int)),
                span: Span::ZERO,
            },
            Field {
                name: "B".into(),
                ty: Some(Box::new(recv_bool)),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    assert!(check_module(&base_module(vec![bad_proto])).is_err());

    // 2. Capabilities: SBI without cap<SBI, X> rejected; with cap<SBI, X> accepted
    let mut bad_sbi = simple_fn(
        "no_sbi_cap",
        vec![],
        int_type(),
        app(vec![
            var_term("sbi_call"),
            int_lit(1),
            int_lit(0),
            int_lit(0),
            int_lit(0),
            int_lit(0),
        ]),
    );
    bad_sbi.effect = Row::single("sbi");
    assert!(check_module(&base_module(vec![bad_sbi])).is_err());

    let sbi_cap = Term {
        kind: TermKind::Cap,
        name: "SBI".into(),
        value: RIGHT_EXEC,
        text: "ref".into(),
        ..Term::default()
    };
    let mut ok_sbi = simple_fn(
        "has_sbi_cap",
        vec![Binding::new("c", Mult::Unrestricted, sbi_cap)],
        int_type(),
        app(vec![
            var_term("sbi_call"),
            int_lit(1),
            int_lit(0),
            int_lit(0),
            int_lit(0),
            int_lit(0),
        ]),
    );
    ok_sbi.effect = Row::single("sbi");
    check_module(&base_module(vec![ok_sbi])).expect("SBI with live cap<SBI, X> accepted");

    // Unique cap bound with ω rejected
    let iso_cap = Term {
        kind: TermKind::Cap,
        name: "Net".into(),
        value: ALL_RIGHTS,
        text: "iso".into(),
        ..Term::default()
    };
    let bad_iso = simple_fn(
        "bad_iso",
        vec![Binding::new("c", Mult::Unrestricted, iso_cap)],
        unit_type(),
        Term {
            kind: TermKind::Unit,
            ..Term::default()
        },
    );
    assert!(check_module(&base_module(vec![bad_iso])).is_err());

    // Role attenuation ok: val cannot grant W
    let bad_val_cap = Term {
        kind: TermKind::Cap,
        name: "Mem".into(),
        value: ALL_RIGHTS,
        text: "val".into(),
        ..Term::default()
    };
    let bad_cap_fn = simple_fn(
        "bad_val",
        vec![Binding::new("c", Mult::Unrestricted, bad_val_cap)],
        unit_type(),
        Term {
            kind: TermKind::Unit,
            ..Term::default()
        },
    );
    assert!(check_module(&base_module(vec![bad_cap_fn])).is_err());

    // Valid val cap with R only
    let ok_val_cap = Term {
        kind: TermKind::Cap,
        name: "Mem".into(),
        value: RIGHT_READ,
        text: "val".into(),
        ..Term::default()
    };
    let ok_cap_fn = simple_fn(
        "ok_val",
        vec![Binding::new("c", Mult::Unrestricted, ok_val_cap)],
        unit_type(),
        Term {
            kind: TermKind::Unit,
            ..Term::default()
        },
    );
    check_module(&base_module(vec![ok_cap_fn])).expect("valid val cap accepted");

    // 3. Volpano-Smith-Irvine flow control: Secret -> Public implicit leak rejected
    let mut leak = simple_fn(
        "implicit_leak",
        vec![Binding::new("s", Mult::Unrestricted, bool_type())],
        int_type(),
        Term {
            kind: TermKind::If,
            args: vec![var_term("s"), int_lit(1), int_lit(0)],
            ..Term::default()
        },
    );
    leak.contracts.push(Contract {
        kind: "flow".into(),
        values: vec!["s".into(), "Secret".into(), "result".into(), "Public".into()],
        ..Contract::default()
    });
    assert!(check_module(&base_module(vec![leak])).is_err());

    // 4. Non-exhaustive match on Bool rejected
    let non_exh = simple_fn(
        "non_exh",
        vec![Binding::new("b", Mult::Unrestricted, bool_type())],
        int_type(),
        Term {
            kind: TermKind::Match,
            args: vec![var_term("b")],
            cases: vec![Case {
                pattern: Some(Pattern {
                    kind: PatternKind::Literal,
                    lit: "true".into(),
                    ..Pattern::default()
                }),
                body: Some(Box::new(int_lit(1))),
                span: Span::ZERO,
            }],
            ..Term::default()
        },
    );
    assert!(check_module(&base_module(vec![non_exh])).is_err());
}

// ---------------------------------------------------------------------------
// 7. Proof Term Checking (Refl, Sym, Trans, Congr, Simp + Theory, Intro)
// ---------------------------------------------------------------------------

#[test]
fn proofcheck_theorems_and_theories() {
    let mk_thm = |name: &str, params: Vec<Binding>, prop_str: &str, proof: Proof| -> Decl {
        let f = parse_formula(prop_str).expect("parse prop");
        Decl {
            kind: "theorem".into(),
            name: name.into(),
            params,
            result: Some(Box::new(Term {
                kind: TermKind::Refine,
                name: "_".into(),
                args: vec![prop_type()],
                formula: Some(f),
                ..Term::default()
            })),
            proof: Some(Box::new(proof)),
            ..Decl::default()
        }
    };

    // 1. PRefl: x + 0 = x
    let thm_refl = mk_thm(
        "add_zero",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        "x + 0 = x",
        Proof {
            kind: ProofKind::Refl,
            ..Proof::default()
        },
    );

    // 2. PIntro + PRefl: (∀ %0 ∈ [0, 10], %0 = %0)
    let thm_intro = mk_thm(
        "all_refl",
        vec![],
        "(∀ %0 ∈ [0, 10], %0 = %0)",
        Proof {
            kind: ProofKind::Intro,
            tactic: "k".into(),
            args: vec![Proof {
                kind: ProofKind::Refl,
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );

    // 3. PSimp with STEP_THEORY: string_len($s'abc) = 3
    let thm_theory = mk_thm(
        "str_len_lit",
        vec![],
        "string_len($s'abc) = 3",
        Proof {
            kind: ProofKind::Simp,
            args: vec![Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_THEORY.into(),
                goal: "string_len($s'abc)".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );

    // 4. PSimp with STEP_HYP: requires x = y => x + 1 = y + 1
    let mut thm_hyp = mk_thm(
        "hyp_rw",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        "x + 1 = y + 1",
        Proof {
            kind: ProofKind::Simp,
            args: vec![Proof {
                kind: ProofKind::Rewrite,
                tactic: STEP_HYP.into(),
                formula: "x = y".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );
    thm_hyp.contracts.push(Contract {
        kind: "requires".into(),
        formula: Some(parse_formula("x = y").unwrap()),
        ..Contract::default()
    });

    check_module(&base_module(vec![thm_refl, thm_intro, thm_theory, thm_hyp]))
        .expect("all theorem proofs replay");
}

// ---------------------------------------------------------------------------
// 8. Parallel Determinism & CheckHooks Integration
// ---------------------------------------------------------------------------

#[test]
fn parallel_decl_checking_reports_errors_deterministically() {
    let mut decls = Vec::new();
    for i in 0..32 {
        let body = if i == 7 || i == 19 || i == 25 {
            // Type error: Bool returned where Int expected
            Term {
                kind: TermKind::Lit,
                name: "bool".into(),
                text: "true".into(),
                ..Term::default()
            }
        } else {
            int_lit(i as i64)
        };
        decls.push(simple_fn(&format!("f{i}"), vec![], int_type(), body));
    }
    let md = base_module(decls);
    for _ in 0..10 {
        let err = check_module(&md).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("f7"),
            "expected deterministic earliest failing decl f7, got: {msg}"
        );
    }
}

#[test]
fn parallel_certificate_replay_and_custom_hooks() {
    // 64 obligations replayed in parallel
    let mut md = base_module(vec![]);
    for i in 0..64u64 {
        let goal = format!("x{i} ≥ 0");
        let hyp = format!("x{i} ≥ 1");
        let c = make_cert(
            &goal,
            &[&hyp],
            vec![],
            vec![],
            vec![],
            farkas(&[(0, 1), (1, 1)]),
        );
        md.obligations.push(Obligation {
            id: i,
            kind: "postcondition".into(),
            goal,
            assumptions: vec![hyp],
            cert_hash: c.content_hash(),
            discharged: true,
            solver: CERT_SOLVER.into(),
            ..Obligation::default()
        });
        md.certificates.push(c);
    }
    check_module(&md).expect("64 parallel certificates replayed");

    // Verify CheckHooks receives oracle queries when hi-core drives certification
    struct RecordingHooks(std::sync::Mutex<Vec<String>>);
    impl CheckHooks for RecordingHooks {
        fn query_oracle(
            &self,
            goal: &str,
            _hyps: &[String],
            _ints: &[String],
            _explain: bool,
        ) -> Result<(), crate::KernelError> {
            self.0.lock().unwrap().push(goal.to_string());
            Ok(())
        }
    }
    let hooks = RecordingHooks(std::sync::Mutex::new(Vec::new()));
    let mut f = simple_fn(
        "check_grade",
        vec![],
        int_type(),
        int_lit(1),
    );
    f.contracts.push(Contract {
        kind: "stack".into(),
        grade: Some(Grade::zero()), // 1 ≤ 0 triggers oracle query!
        ..Contract::default()
    });
    let md2 = base_module(vec![f]);
    assert!(check_module(&md2).is_err()); // ReplayOnlyHooks rejects!
    check_module_with(&md2, &hooks).expect("custom CheckHooks admits after recording");
    assert_eq!(hooks.0.lock().unwrap().as_slice(), &["1 ≤ 0"]);
}

#[test]
fn unused_formula_type_check() {
    let f = Formula::atom(lin_atom("a"), CompOp::Le, lin_const(5));
    assert_eq!(f.to_string(), "a ≤ 5");
}

#[test]
fn cert_replay_existential_literal_range_expansion() {
    // Goal: (∀ %0 ∈ [0, 1], %0 ≥ 0)
    // Negated: (∃ %0 ∈ [0, 1], %0 < 0)
    // Step 1 (literal range expansion): expands into (%0=0: 0 < 0) ∨ (%0=1: 1 < 0)
    // Case split on pend 0:
    //   j=0: 0 < 0 => row 0: 1 ≤ 0 -> Farkas [(0, 1)]
    //   j=1: 1 < 0 => row 0: 2 ≤ 0 -> Farkas [(0, 1)]
    let goal = "(∀ %0 ∈ [0, 1], %0 ≥ 0)";
    let tree = case_split(0, vec![farkas(&[(0, 1)]), farkas(&[(0, 1)])]);
    let c = make_cert(goal, &[], vec![CborValue::Uint(1)], vec![], vec![], tree);
    verify_certificate(&c, goal, &[]).expect("literal range expansion replay");
}

#[test]
fn proofcheck_sym_trans_congr_assumption_smt_induction_have() {
    let mk_thm = |name: &str,
                  params: Vec<Binding>,
                  reqs: Vec<&str>,
                  prop_str: &str,
                  proof: Proof|
     -> Decl {
        let f = parse_formula(prop_str).expect("parse prop");
        let contracts = reqs
            .into_iter()
            .map(|r| Contract {
                kind: "requires".into(),
                formula: Some(parse_formula(r).unwrap()),
                ..Contract::default()
            })
            .collect();
        Decl {
            kind: "theorem".into(),
            name: name.into(),
            params,
            result: Some(Box::new(Term {
                kind: TermKind::Refine,
                name: "_".into(),
                args: vec![prop_type()],
                formula: Some(f),
                ..Term::default()
            })),
            proof: Some(Box::new(proof)),
            contracts,
            ..Decl::default()
        }
    };

    // PSym + PAssumption: requires x = y => y = x
    let t_sym = mk_thm(
        "t_sym",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        vec!["x = y"],
        "y = x",
        Proof {
            kind: ProofKind::Sym,
            args: vec![Proof {
                kind: ProofKind::Assumption,
                formula: "x = y".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );

    // PTrans: requires a ≤ b, b < c => a < c
    let t_trans = mk_thm(
        "t_trans",
        vec![
            Binding::new("a", Mult::Unrestricted, int_type()),
            Binding::new("b", Mult::Unrestricted, int_type()),
            Binding::new("c", Mult::Unrestricted, int_type()),
        ],
        vec!["a ≤ b", "b < c"],
        "a < c",
        Proof {
            kind: ProofKind::Trans,
            args: vec![
                Proof {
                    kind: ProofKind::Assumption,
                    goal: "a ≤ b".into(),
                    formula: "a ≤ b".into(),
                    ..Proof::default()
                },
                Proof {
                    kind: ProofKind::Assumption,
                    goal: "b < c".into(),
                    formula: "b < c".into(),
                    ..Proof::default()
                },
            ],
            ..Proof::default()
        },
    );

    // PCongr: requires x = y => 2*x + 1 = 2*y + 1
    let t_congr = mk_thm(
        "t_congr",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        vec!["x = y"],
        "2*x + 1 = 2*y + 1",
        Proof {
            kind: ProofKind::Congr,
            args: vec![Proof {
                kind: ProofKind::Assumption,
                goal: "x = y".into(),
                formula: "x = y".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );

    // PSMT: requires x ≥ 1 => x ≥ 0
    let c_smt = make_cert("x ≥ 0", &["x ≥ 1"], vec![], vec![], vec![], farkas(&[(0, 1), (1, 1)]));
    let t_smt = mk_thm(
        "t_smt",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        vec!["x ≥ 1"],
        "x ≥ 0",
        Proof {
            kind: ProofKind::Smt,
            cert: Some(Box::new(c_smt)),
            ..Proof::default()
        },
    );

    // PInduction on Nat: n ≥ 0 (0 ≥ 0 is refl, n + 1 ≥ 0 from n ≥ 0 via SMT)
    let ind_step_cert = make_cert(
        "1 + n ≥ 0",
        &["n ≥ 0"],
        vec![],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );
    let t_ind = mk_thm(
        "t_ind",
        vec![Binding::new("n", Mult::Unrestricted, nat_type())],
        vec![],
        "n ≥ 0",
        Proof {
            kind: ProofKind::Induction,
            tactic: "n".into(),
            args: vec![
                Proof {
                    kind: ProofKind::Refl,
                    ..Proof::default()
                },
                Proof {
                    kind: ProofKind::Smt,
                    cert: Some(Box::new(ind_step_cert)),
                    ..Proof::default()
                },
            ],
            ..Proof::default()
        },
    );

    // PHave: instantiate t_smt at z (requires z ≥ 1 => z ≥ 0)
    let t_have = mk_thm(
        "t_have",
        vec![Binding::new("z", Mult::Unrestricted, int_type())],
        vec!["z ≥ 1"],
        "z ≥ 0",
        Proof {
            kind: ProofKind::Have,
            tactic: "t_smt".into(),
            formula: "t_smt(z)".into(),
            args: vec![Proof {
                kind: ProofKind::Assumption,
                formula: "z ≥ 0".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        },
    );

    check_module(&base_module(vec![t_sym, t_trans, t_congr, t_smt, t_ind, t_have]))
        .expect("all proof forms verified");
}

#[test]
fn qtt_two_phase_borrowed_read_and_repr_unboxed() {
    // Two-phase: `array_set a (array_len a) 0` reads `a`'s length before consuming linear `a`
    let mut f = simple_fn(
        "two_phase",
        vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
        array_of(int_type()),
        app(vec![
            var_term("array_set"),
            int_type(),
            var_term("a"),
            app(vec![var_term("array_len"), int_type(), var_term("a")]),
            int_lit(0),
        ]),
    );
    f.effect = Row::single("alloc");

    // @[repr(unboxed)] single-field data accepted; 2-field rejected
    let ok_unboxed = Decl {
        kind: "data".into(),
        name: "Wrap".into(),
        result: Some(Box::new(type_sort(0))),
        attributes: vec!["repr(unboxed)".into()],
        ctors: vec![Ctor {
            name: "MkWrap".into(),
            ty: Some(Box::new(pi("x", Mult::Unrestricted, int_type(), con("Wrap")))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    check_module(&base_module(vec![f, ok_unboxed])).expect("two-phase read & repr(unboxed) ok");

    let bad_unboxed = Decl {
        kind: "data".into(),
        name: "BadWrap".into(),
        result: Some(Box::new(type_sort(0))),
        attributes: vec!["repr(unboxed)".into()],
        ctors: vec![Ctor {
            name: "MkBad".into(),
            ty: Some(Box::new(pi(
                "x",
                Mult::Unrestricted,
                int_type(),
                pi("y", Mult::Unrestricted, int_type(), con("BadWrap")),
            ))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    assert!(check_module(&base_module(vec![bad_unboxed])).is_err());
}

#[test]
fn structural_termination_and_structure_eta() {
    // `data Peano where Z : Peano | S : Peano -> Peano`
    let peano = Decl {
        kind: "data".into(),
        name: "Peano".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "Z".into(),
                ty: Some(Box::new(con("Peano"))),
                span: Span::ZERO,
            },
            Ctor {
                name: "S".into(),
                ty: Some(Box::new(pi("p", Mult::Unrestricted, con("Peano"), con("Peano")))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let mut to_int = simple_fn(
        "to_int",
        vec![Binding::new("n", Mult::Unrestricted, con("Peano"))],
        int_type(),
        Term {
            kind: TermKind::Match,
            args: vec![var_term("n")],
            cases: vec![
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "Z".into(),
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(int_lit(0))),
                    span: Span::ZERO,
                },
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "S".into(),
                        args: vec![Pattern {
                            kind: PatternKind::Var,
                            name: "k".into(),
                            ..Pattern::default()
                        }],
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(prim2(
                        "+",
                        int_lit(1),
                        app(vec![var_term("to_int"), var_term("k")]),
                    ))),
                    span: Span::ZERO,
                },
            ],
            ..Term::default()
        },
    );
    to_int.metric = Some(Box::new(var_term("n")));
    check_module(&base_module(vec![peano, to_int])).expect("structural recursion accepted");

    // Structure-η: Pair.mk (Pair.fst x) (Pair.snd x) ≡ x
    let pair_struct = Decl {
        kind: "data".into(),
        name: "Pair".into(),
        modifiers: vec!["structure".into()],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Pair.mk".into(),
            ty: Some(Box::new(pi(
                "fst",
                Mult::Unrestricted,
                int_type(),
                pi("snd", Mult::Unrestricted, int_type(), con("Pair")),
            ))),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    let md = base_module(vec![pair_struct]);
    let env = KEnv::build(&md, hi_base::det_map(), &ReplayOnlyHooks);
    let ctx = Ctx::new(&env).bind("p".into(), Some(con("Pair")), Mult::Unrestricted);
    let reconstructed = app(vec![
        var_term("Pair.mk"),
        app(vec![var_term("Pair.fst"), var_term("p")]),
        app(vec![var_term("Pair.snd"), var_term("p")]),
    ]);
    assert!(def_eq_in(&ctx, &reconstructed, &var_term("p")));
}

// ---------------------------------------------------------------------------
// 9. Corpus Parity Fixes (Class Unfolding, Context Facts/Simplify, VcGen
//    Builtins & Match, Linear array_len/string_len Metrics, Recursive Sessions,
//    Termination Array Bounds & Shadowed Params)
// ---------------------------------------------------------------------------

fn con_app(name: &str, args: Vec<Term>) -> Term {
    Term {
        kind: TermKind::Con,
        name: name.into(),
        args,
        ..Term::default()
    }
}

#[test]
fn class_method_unfolding_curried_projection() {
    // Class Eq (a : Type) { eq : a -> a -> Bool }
    let eq_class = Decl {
        kind: "data".into(),
        name: "Eq".into(),
        modifiers: vec!["structure".into(), "class".into()],
        params: vec![Binding::new("a", Mult::Erased, type_sort(0))],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Eq.mk".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding {
                    name: "a".into(),
                    mult: Mult::Erased,
                    ty: Some(Box::new(type_sort(0))),
                    implicit: true,
                    ..Binding::default()
                }],
                args: vec![pi(
                    "eq",
                    Mult::Unrestricted,
                    pi("_", Mult::Unrestricted, var_term("a"), pi("_", Mult::Unrestricted, var_term("a"), bool_type())),
                    con_app("Eq", vec![var_term("a")]),
                )],
                ..Term::default()
            })),
            span: Span::ZERO,
        }],
        ..Decl::default()
    };
    let eq_proj = Decl {
        kind: "fn".into(),
        name: "Eq.eq".into(),
        params: vec![
            Binding::new("a", Mult::Erased, type_sort(0)),
            Binding::new("self", Mult::Unrestricted, con_app("Eq", vec![var_term("a")])),
        ],
        result: Some(Box::new(pi(
            "_",
            Mult::Unrestricted,
            var_term("a"),
            pi("_", Mult::Unrestricted, var_term("a"), bool_type()),
        ))),
        body: Some(Box::new(Term {
            kind: TermKind::Match,
            args: vec![var_term("self")],
            cases: vec![Case {
                pattern: Some(Pattern {
                    kind: PatternKind::Ctor,
                    name: "Eq.mk".into(),
                    implicit: 1,
                    args: vec![
                        Pattern {
                            kind: PatternKind::Var,
                            name: "_a".into(),
                            ..Pattern::default()
                        },
                        Pattern {
                            kind: PatternKind::Var,
                            name: "eq".into(),
                            ..Pattern::default()
                        },
                    ],
                    ..Pattern::default()
                }),
                body: Some(Box::new(var_term("eq"))),
                span: Span::ZERO,
            }],
            ..Term::default()
        })),
        ..Decl::default()
    };
    let eq_int_eq = simple_fn(
        "eqInt.eq",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        bool_type(),
        prim2("=", var_term("x"), var_term("y")),
    );
    let eq_int = Decl {
        kind: "fn".into(),
        name: "eqInt".into(),
        modifiers: vec!["instance".into()],
        result: Some(Box::new(con_app("Eq", vec![int_type()]))),
        body: Some(Box::new(app(vec![
            var_term("Eq.mk"),
            int_type(),
            var_term("eqInt.eq"),
        ]))),
        ..Decl::default()
    };
    // Theorem: Eq.eq(eqInt, x, x) = 1 proved by unfolding Eq.eq at Eq.eq(eqInt,x,x) + refl
    let goal = parse_formula("Eq.eq(eqInt,x,x) = 1").unwrap();
    let thm = Decl {
        kind: "theorem".into(),
        name: "eq_int_refl".into(),
        params: vec![Binding::new("x", Mult::Unrestricted, int_type())],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "_".into(),
            args: vec![prop_type()],
            formula: Some(goal),
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Simp,
            args: vec![
                Proof {
                    kind: ProofKind::Rewrite,
                    tactic: crate::proofcheck::STEP_UNFOLD.into(),
                    formula: "Eq.eq".into(),
                    goal: "Eq.eq(eqInt,x,x)".into(),
                    ..Proof::default()
                },
                Proof {
                    kind: ProofKind::Refl,
                    ..Proof::default()
                },
            ],
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let md = base_module(vec![eq_class, eq_proj, eq_int_eq, eq_int, thm]);
    check_module(&md).expect("curried class projection Eq.eq(eqInt,x,x) unfolds cleanly");
}

#[test]
fn proofcheck_context_facts_and_branch_simplify() {
    // Function pow2 (n : Nat) : {r : Int | r ≥ 1}
    let pow2 = Decl {
        kind: "fn".into(),
        name: "pow2".into(),
        params: vec![Binding::new("n", Mult::Unrestricted, nat_type())],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "r".into(),
            args: vec![int_type()],
            formula: Some(parse_formula("r ≥ 1").unwrap()),
            ..Term::default()
        })),
        ..Decl::default()
    };
    // 1. Theorem using pow2 return refinement fact via PSimp + SMT certificate
    let goal1 = parse_formula("pow2(n) ≥ 1").unwrap();
    let goal1_str = canon_text(&goal1).unwrap();
    // Certified using hyp `pow2(n) ≥ 1` emitted by context_facts!
    // row 0 (hyp pow2(n) ≥ 1): -pow2(n) + 1 ≤ 0
    // row 1 (¬goal pow2(n) < 1): pow2(n) ≤ 0
    // Farkas: row 0 + row 1 => 1 ≤ 0
    let c1 = make_cert(
        &goal1_str,
        &[&goal1_str],
        vec![],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );
    let thm1 = Decl {
        kind: "theorem".into(),
        name: "pow2_pos".into(),
        params: vec![Binding::new("n", Mult::Unrestricted, nat_type())],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "_".into(),
            args: vec![prop_type()],
            formula: Some(goal1),
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Simp,
            args: vec![Proof {
                kind: ProofKind::Smt,
                cert: Some(Box::new(c1.clone())),
                ..Proof::default()
            }],
            ..Proof::default()
        })),
        ..Decl::default()
    };

    // 2. Theorem exercising branch assumption propagation in Or + application congruence:
    //    (pow2(n) ≠ 0 ∨ (pow2(n) + y = y)) — in the second disjunct of Or, ¬(pow2(n) ≠ 0)
    //    gives pow2(n) = 0, which orient_equation substitutes into pow2(n) + y = y to yield y = y -> true!
    let goal2 = parse_formula("pow2(n) ≠ 0 ∨ pow2(n) + y = y").unwrap();
    let thm2 = Decl {
        kind: "theorem".into(),
        name: "or_branch_congruence".into(),
        params: vec![
            Binding::new("n", Mult::Unrestricted, nat_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "_".into(),
            args: vec![prop_type()],
            formula: Some(goal2),
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Simp,
            args: vec![Proof {
                kind: ProofKind::Rewrite,
                tactic: crate::proofcheck::STEP_DECIDE.into(),
                ..Proof::default()
            }],
            ..Proof::default()
        })),
        ..Decl::default()
    };

    let mut md = base_module(vec![pow2, thm1, thm2]);
    md.obligations.push(Obligation {
        id: 1,
        kind: "proof".into(),
        goal: goal1_str.clone(),
        assumptions: vec![goal1_str],
        cert_hash: c1.content_hash(),
        discharged: true,
        solver: CERT_SOLVER.into(),
        ..Obligation::default()
    });
    md.certificates.push(c1);
    check_module(&md).expect("return refinement context_facts and Or/And branch simplify succeed");
}

#[test]
fn vcgen_builtin_postconditions_and_match_refinements() {
    // 1. Builtin postconditions: array_new + array_set length preservation
    let arr_int = con_app("Array", vec![int_type()]);
    let set_fn = Decl {
        kind: "fn".into(),
        name: "set_preserves_len".into(),
        params: vec![
            Binding::new("a", Mult::Unrestricted, arr_int.clone()),
            Binding::new("i", Mult::Unrestricted, nat_type()),
        ],
        result: Some(Box::new(arr_int.clone())),
        contracts: vec![
            Contract {
                kind: "requires".into(),
                formula: Some(parse_formula("i < len(a)").unwrap()),
                ..Contract::default()
            },
            Contract {
                kind: "ensures".into(),
                formula: Some(parse_formula("len(result) = len(a)").unwrap()),
                ..Contract::default()
            },
        ],
        body: Some(Box::new(app(vec![
            var_term("array_set"),
            int_type(),
            var_term("a"),
            var_term("i"),
            int_lit(42),
        ]))),
        ..Decl::default()
    };
    let md1 = base_module(vec![set_fn.clone()]);
    let env1 = KEnv::build(&md1, hi_base::det_map(), &ReplayOnlyHooks);
    let vcs1 = crate::vcgen::VcGen::new(&env1).decl_vcs(&set_fn);
    // The ensures VC for len(result) = len(a) must have len(result) = len(a) (or len($r0) = len(a))
    // in its hypotheses from the array_set builtin postcondition!
    let ensures_vc = vcs1
        .iter()
        .find(|v| v.kind == "result")
        .expect("result VC emitted");
    assert!(
        ensures_vc
            .hyps
            .iter()
            .any(|h| h.contains("len(") && h.contains("= len(a)")),
        "expected array_set postcondition len(r) = len(a) in hyps: {:?}",
        ensures_vc.hyps
    );

    // 2. Match in VcGen::eval: pattern-bound refined field & match result ensures
    let opt_nat = Decl {
        kind: "data".into(),
        name: "OptIdx".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "NoneIdx".into(),
                ty: Some(Box::new(con("OptIdx"))),
                span: Span::ZERO,
            },
            Ctor {
                name: "SomeIdx".into(),
                ty: Some(Box::new(pi(
                    "k",
                    Mult::Unrestricted,
                    Term {
                        kind: TermKind::Refine,
                        name: "v".into(),
                        args: vec![int_type()],
                        formula: Some(parse_formula("v ≥ 1").unwrap()),
                        ..Term::default()
                    },
                    con("OptIdx"),
                ))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let use_match = Decl {
        kind: "fn".into(),
        name: "unwrap_pos".into(),
        params: vec![Binding::new("o", Mult::Unrestricted, con("OptIdx"))],
        result: Some(Box::new(int_type())),
        contracts: vec![Contract {
            kind: "ensures".into(),
            formula: Some(parse_formula("result ≥ 1").unwrap()),
            ..Contract::default()
        }],
        body: Some(Box::new(Term {
            kind: TermKind::Match,
            args: vec![var_term("o")],
            cases: vec![
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "NoneIdx".into(),
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(int_lit(1))),
                    span: Span::ZERO,
                },
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "SomeIdx".into(),
                        args: vec![Pattern {
                            kind: PatternKind::Var,
                            name: "k".into(),
                            ..Pattern::default()
                        }],
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(var_term("k"))),
                    span: Span::ZERO,
                },
            ],
            ..Term::default()
        })),
        ..Decl::default()
    };
    let md2 = base_module(vec![opt_nat, use_match.clone()]);
    let env2 = KEnv::build(&md2, hi_base::det_map(), &ReplayOnlyHooks);
    let vcs2 = crate::vcgen::VcGen::new(&env2).decl_vcs(&use_match);
    let m_vc = vcs2
        .iter()
        .find(|v| v.kind == "result")
        .expect("result VC for match");
    assert!(
        m_vc.hyps.iter().any(|h| h.contains("k ≥ 1") || h.contains("1 ≤ k")),
        "expected pattern field refinement k ≥ 1 preserved in match VC hyps: {:?}",
        m_vc.hyps
    );
}

#[test]
fn linear_termination_accepts_array_len_and_string_len_metrics() {
    let arr_int = con_app("Array", vec![int_type()]);
    let arr_len_a = app(vec![var_term("array_len"), int_type(), var_term("a")]);
    // fn scan (a : Array Int) (i : Nat) : Int decreases array_len a - i
    //   = if i < array_len a then scan a (i + 1) else 0
    let mut scan = simple_fn(
        "scan",
        vec![
            Binding::new("a", Mult::Unrestricted, arr_int),
            Binding::new("i", Mult::Unrestricted, nat_type()),
        ],
        int_type(),
        Term {
            kind: TermKind::If,
            args: vec![
                prim2("<", var_term("i"), arr_len_a.clone()),
                app(vec![
                    var_term("scan"),
                    var_term("a"),
                    prim2("+", var_term("i"), int_lit(1)),
                ]),
                int_lit(0),
            ],
            ..Term::default()
        },
    );
    scan.metric = Some(Box::new(prim2("-", arr_len_a, var_term("i"))));

    // Discharge the two linear obligations:
    // 1. `-i + len(a) ≥ 0` under `i < len(a)`:
    //    row 0 (hyp i < len(a)): i - len(a) + 1 ≤ 0
    //    row 1 (¬goal -i + len(a) < 0): -i + len(a) + 1 ≤ 0
    //    Farkas: row 0 + row 1 => 2 ≤ 0
    let hyp_lt = canon_text(&atom_f(lin_atom("i"), CompOp::Lt, lin_atom("len(a)"))).unwrap();
    let mut m_lin = lin_atom("len(a)");
    crate::formula::add_lin_checked(&mut m_lin, &lin_atom("i"), -1).unwrap();
    let goal_nonneg = canon_text(&atom_f(m_lin, CompOp::Ge, lin_const(0))).unwrap();
    let c_nonneg = make_cert(
        &goal_nonneg,
        &[&hyp_lt],
        vec![],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );
    // 2. `i + 1 ≥ 0` (Nat param VC for recursive call `scan a (i + 1)`) under `i ≥ 0`:
    let hyp_i_nat = canon_text(&atom_f(lin_atom("i"), CompOp::Ge, lin_const(0))).unwrap();
    let mut ip1 = lin_atom("i");
    crate::formula::add_lin_checked(&mut ip1, &lin_const(1), 1).unwrap();
    let goal_ip1 = canon_text(&atom_f(ip1, CompOp::Ge, lin_const(0))).unwrap();
    let c_ip1 = make_cert(
        &goal_ip1,
        &[&hyp_i_nat],
        vec![],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );

    let mut md = base_module(vec![scan]);
    for (id, goal, hyp, c) in [
        (1u64, goal_nonneg, hyp_lt, c_nonneg),
        (2u64, goal_ip1, hyp_i_nat, c_ip1),
    ] {
        md.obligations.push(Obligation {
            id,
            kind: "termination".into(),
            goal,
            assumptions: vec![hyp],
            cert_hash: c.content_hash(),
            discharged: true,
            solver: CERT_SOLVER.into(),
            ..Obligation::default()
        });
        md.certificates.push(c);
    }
    check_module(&md).expect("linear termination with array_len metric accepted");
}

#[test]
fn recursive_session_protocol_unfolds_without_unbound_var() {
    // protocol Stream where
    //   Sender   : μX. Receiver!Int. X
    //   Receiver : μX. Sender?Int. X
    let sender_ty = Term {
        kind: TermKind::Sess,
        text: "μ".into(),
        name: "X".into(),
        args: vec![Term {
            kind: TermKind::Sess,
            text: "!".into(),
            name: "Receiver".into(),
            args: vec![
                int_type(),
                Term {
                    kind: TermKind::Sess,
                    text: "var".into(),
                    name: "X".into(),
                    ..Term::default()
                },
            ],
            ..Term::default()
        }],
        ..Term::default()
    };
    let recv_ty = Term {
        kind: TermKind::Sess,
        text: "μ".into(),
        name: "X".into(),
        args: vec![Term {
            kind: TermKind::Sess,
            text: "?".into(),
            name: "Sender".into(),
            args: vec![
                int_type(),
                Term {
                    kind: TermKind::Sess,
                    text: "var".into(),
                    name: "X".into(),
                    ..Term::default()
                },
            ],
            ..Term::default()
        }],
        ..Term::default()
    };
    let proto = Decl {
        kind: "protocol".into(),
        name: "Stream".into(),
        fields: vec![
            Field {
                name: "Sender".into(),
                ty: Some(Box::new(sender_ty)),
                span: Span::ZERO,
            },
            Field {
                name: "Receiver".into(),
                ty: Some(Box::new(recv_ty)),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    check_module(&base_module(vec![proto]))
        .expect("recursive session protocol μX. B!Int.X / μX. A?Int.X accepted");
}

#[test]
fn termination_rejects_unbounded_array_get_and_shadowed_param() {
    // 1. termination_array_bounds: Tree = Leaf Int | Node (Array Tree)
    let tree = Decl {
        kind: "data".into(),
        name: "Tree".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "Leaf".into(),
                ty: Some(Box::new(pi("_", Mult::Unrestricted, int_type(), con("Tree")))),
                span: Span::ZERO,
            },
            Ctor {
                name: "Node".into(),
                ty: Some(Box::new(pi(
                    "_",
                    Mult::Unrestricted,
                    con_app("Array", vec![con("Tree")]),
                    con("Tree"),
                ))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let mut first = simple_fn(
        "first",
        vec![Binding::new("t", Mult::Unrestricted, con("Tree"))],
        int_type(),
        Term {
            kind: TermKind::Match,
            args: vec![var_term("t")],
            cases: vec![
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "Leaf".into(),
                        args: vec![Pattern {
                            kind: PatternKind::Var,
                            name: "n".into(),
                            ..Pattern::default()
                        }],
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(var_term("n"))),
                    span: Span::ZERO,
                },
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "Node".into(),
                        args: vec![Pattern {
                            kind: PatternKind::Var,
                            name: "xs".into(),
                            ..Pattern::default()
                        }],
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(app(vec![
                        var_term("first"),
                        app(vec![
                            var_term("array_get"),
                            con("Tree"),
                            var_term("xs"),
                            int_lit(0),
                        ]),
                    ]))),
                    span: Span::ZERO,
                },
            ],
            ..Term::default()
        },
    );
    first.metric = Some(Box::new(var_term("t")));
    let err = check_module(&base_module(vec![tree.clone(), first]))
        .expect_err("structural descent via unbounded array_get must be rejected");
    assert!(
        err.to_string().contains("0 < len(xs)"),
        "expected bounds obligation error, got: {err}"
    );

    // 2. termination_shadowed_param: let t = TNode t in match t with TLeaf => 0 | TNode c => f c
    let t_data = Decl {
        kind: "data".into(),
        name: "T".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "TLeaf".into(),
                ty: Some(Box::new(con("T"))),
                span: Span::ZERO,
            },
            Ctor {
                name: "TNode".into(),
                ty: Some(Box::new(pi("_", Mult::Unrestricted, con("T"), con("T")))),
                span: Span::ZERO,
            },
        ],
        ..Decl::default()
    };
    let mut shadowed_fn = simple_fn(
        "f",
        vec![Binding::new("t", Mult::Unrestricted, con("T"))],
        int_type(),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("t", Mult::Unrestricted, con("T"))],
            args: vec![
                app(vec![var_term("TNode"), var_term("t")]),
                Term {
                    kind: TermKind::Match,
                    args: vec![var_term("t")],
                    cases: vec![
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Ctor,
                                name: "TLeaf".into(),
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(int_lit(0))),
                            span: Span::ZERO,
                        },
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Ctor,
                                name: "TNode".into(),
                                args: vec![Pattern {
                                    kind: PatternKind::Var,
                                    name: "c".into(),
                                    ..Pattern::default()
                                }],
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(app(vec![var_term("f"), var_term("c")]))),
                            span: Span::ZERO,
                        },
                    ],
                    ..Term::default()
                },
            ],
            ..Term::default()
        },
    );
    shadowed_fn.metric = Some(Box::new(var_term("t")));
    let err2 = check_module(&base_module(vec![t_data, shadowed_fn]))
        .expect_err("shadowed parameter in let must not satisfy structural termination");
    assert!(
        err2.to_string().contains("does not shrink structurally"),
        "expected structural termination error, got: {err2}"
    );
}

#[test]
fn have_fact_prop_params_and_session_choose_branch_and_qtt_branch() {
    // 1. have_fact skips {p : Prop | F} params and returns implication ¬F ∨ stmt when unmet
    let helper = Decl {
        kind: "theorem".into(),
        name: "pos_helper".into(),
        params: vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new(
                "h",
                Mult::Unrestricted,
                Term {
                    kind: TermKind::Refine,
                    name: "p".into(),
                    args: vec![prop_type()],
                    formula: Some(parse_formula("x ≥ 1").unwrap()),
                    ..Term::default()
                },
            ),
        ],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "_".into(),
            args: vec![prop_type()],
            formula: Some(parse_formula("x ≥ 0").unwrap()),
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Simp,
            args: vec![Proof {
                kind: ProofKind::Rewrite,
                tactic: crate::proofcheck::STEP_DECIDE.into(),
                ..Proof::default()
            }],
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let use_helper = Decl {
        kind: "theorem".into(),
        name: "use_pos_helper".into(),
        params: vec![Binding::new("y", Mult::Unrestricted, int_type())],
        result: Some(Box::new(Term {
            kind: TermKind::Refine,
            name: "_".into(),
            args: vec![prop_type()],
            formula: Some(parse_formula("y < 1 ∨ y ≥ 0").unwrap()),
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Have,
            tactic: "pos_helper".into(),
            formula: "pos_helper(y)".into(),
            args: vec![Proof {
                kind: ProofKind::Assumption,
                formula: "(y < 1 ∨ y ≥ 0)".into(),
                ..Proof::default()
            }],
            ..Proof::default()
        })),
        ..Decl::default()
    };
    // Prove pos_helper via an SMT certificate for `x ≥ 0` under `x ≥ 1`:
    // row 0 (hyp x ≥ 1): -x + 1 ≤ 0
    // row 1 (¬goal x < 0): x + 1 ≤ 0
    // Farkas: row 0 + row 1 => 2 ≤ 0
    let c_pos = make_cert(
        "x ≥ 0",
        &["x ≥ 1"],
        vec![],
        vec![],
        vec![],
        farkas(&[(0, 1), (1, 1)]),
    );
    let mut helper_smt = helper;
    helper_smt.proof = Some(Box::new(Proof {
        kind: ProofKind::Smt,
        cert: Some(Box::new(c_pos.clone())),
        ..Proof::default()
    }));
    let mut md_have = base_module(vec![helper_smt, use_helper]);
    md_have.obligations.push(Obligation {
        id: 1,
        kind: "proof".into(),
        goal: "x ≥ 0".into(),
        assumptions: vec!["x ≥ 1".into()],
        cert_hash: c_pos.content_hash(),
        discharged: true,
        solver: CERT_SOLVER.into(),
        ..Obligation::default()
    });
    md_have.certificates.push(c_pos);
    check_module(&md_have).expect("have_fact skips Prop param and emits unmet implication");

    // 2. QTT inconsistent usage across branches reports exact message
    let cap_ty = Term {
        kind: TermKind::Cap,
        name: "Mem".into(),
        value: ALL_RIGHTS,
        text: "iso".into(),
        ..Term::default()
    };
    let bad_branch = simple_fn(
        "bad_cap_branch",
        vec![
            Binding::new("b", Mult::Unrestricted, bool_type()),
            Binding::new("loc", Mult::Linear, cap_ty),
        ],
        unit_type(),
        Term {
            kind: TermKind::If,
            args: vec![
                var_term("b"),
                Term {
                    kind: TermKind::Prim,
                    name: "revoke".into(),
                    args: vec![var_term("loc")],
                    ..Term::default()
                },
                Term {
                    kind: TermKind::Unit,
                    ..Term::default()
                },
            ],
            ..Term::default()
        },
    );
    let berr = check_module(&base_module(vec![bad_branch]))
        .expect_err("inconsistent linear cap usage across branches must fail");
    assert!(
        berr.to_string()
            .contains("linear resource loc has inconsistent usage across branches (1 vs 0)"),
        "unexpected qtt branch error: {berr}"
    );
}

// ===========================================================================
// Wave 0 (Component 0.1) Adversarial TCB Soundness & Completeness Tests
// ===========================================================================

mod wave0_tests {
    use hi_base::det_map;

    use super::{
        ALL_RIGHTS, ARRAY_SET_IN_PLACE, Binding, Case, Clause, CompOp, Contract, Ctor, Ctx, Decl,
        Formula, Grade, KEnv, Mult, Op, Pattern, PatternKind, Proof, ProofKind, RIGHT_READ,
        ReplayOnlyHooks, Row, Term, TermKind, array_of, base_module, bool_type, check_module, con,
        def_eq_in, encode_module_data, int_lit, int_type, lin_atom, lin_const, nat_type, prim2,
        prop_type, simple_fn, type_sort, unit_type, var_term,
    };
    use crate::VcGen;
    use crate::ast::{
        ARRAY_GET_UNCHECKED, CELL_REUSE, DIV_UNCHECKED, MMIO_RESOURCE, PRIM_ADD_WRAP, pair_type,
    };

    fn app(head: Term, mut args: Vec<Term>) -> Term {
        let mut all = Vec::with_capacity(args.len() + 1);
        all.push(head);
        all.append(&mut args);
        Term {
            kind: TermKind::App,
            args: all,
            ..Term::default()
        }
    }

#[test]
fn wave0_unsound_term_proof_theorems_rejected() {
    let empty_data = Decl {
        kind: "data".into(),
        name: "Empty".into(),
        result: Some(Box::new(type_sort(0))),
        ..Decl::default()
    };

    // 1. `theorem bogus : Empty := bogus` -> REJECTED by hi_kernel::check
    let bogus = Decl {
        kind: "theorem".into(),
        name: "bogus".into(),
        result: Some(Box::new(con("Empty"))),
        body: Some(Box::new(var_term("bogus"))),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let md_bogus = base_module(vec![empty_data.clone(), bogus]);
    let data = encode_module_data(&md_bogus);
    let m = hi_base::Module {
        ir: hi_base::IrKind::Core,
        hash: hi_hash::Hash::bytes(&data),
        data,
    };
    assert!(
        crate::check(&m).is_err(),
        "self-recursive term proof `theorem bogus : Empty := bogus` must be rejected"
    );

    // 2. Mutual recursion between theorems: `a := b; b := a` -> REJECTED
    let mut_a = Decl {
        kind: "theorem".into(),
        name: "mut_a".into(),
        result: Some(Box::new(con("Empty"))),
        body: Some(Box::new(var_term("mut_b"))),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let mut_b = Decl {
        kind: "theorem".into(),
        name: "mut_b".into(),
        result: Some(Box::new(con("Empty"))),
        body: Some(Box::new(var_term("mut_a"))),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    assert!(
        check_module(&base_module(vec![empty_data.clone(), mut_a, mut_b])).is_err(),
        "mutually recursive term proofs must be rejected"
    );

    // 3. Mutual recursion between theorem and fn: `thm := helper (); fn helper () := thm` -> REJECTED
    let thm_via_fn = Decl {
        kind: "theorem".into(),
        name: "thm_via_fn".into(),
        result: Some(Box::new(con("Empty"))),
        body: Some(Box::new(app(
            var_term("loop_helper"),
            vec![Term {
                kind: TermKind::Unit,
                ..Term::default()
            }],
        ))),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let loop_helper = simple_fn(
        "loop_helper",
        vec![Binding::new("_u", Mult::Unrestricted, unit_type())],
        con("Empty"),
        var_term("thm_via_fn"),
    );
    assert!(
        check_module(&base_module(vec![empty_data.clone(), thm_via_fn, loop_helper])).is_err(),
        "theorem mutually recursive via helper fn must be rejected"
    );

    // 4. `theorem boom : Empty := throw "x"` -> REJECTED by hi_kernel::check
    let boom = Decl {
        kind: "theorem".into(),
        name: "boom".into(),
        result: Some(Box::new(con("Empty"))),
        body: Some(Box::new(Term {
            kind: TermKind::Perform,
            name: "throw".into(),
            args: vec![Term {
                kind: TermKind::Lit,
                name: "string".into(),
                text: "x".into(),
                ..Term::default()
            }],
            ..Term::default()
        })),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    let md_boom = base_module(vec![empty_data, boom]);
    let data2 = encode_module_data(&md_boom);
    let m2 = hi_base::Module {
        ir: hi_base::IrKind::Core,
        hash: hi_hash::Hash::bytes(&data2),
        data: data2,
    };
    assert!(
        crate::check(&m2).is_err(),
        "effectful term proof `theorem boom : Empty := throw \"x\"` must be rejected"
    );

    // 5. Positive control: pure, non-recursive term proof is admitted
    let good_thm = Decl {
        kind: "theorem".into(),
        name: "id_int".into(),
        params: vec![Binding::new("x", Mult::Unrestricted, int_type())],
        result: Some(Box::new(int_type())),
        body: Some(Box::new(var_term("x"))),
        proof: Some(Box::new(Proof {
            kind: ProofKind::Exact,
            ..Proof::default()
        })),
        ..Decl::default()
    };
    check_module(&base_module(vec![good_thm])).expect("pure non-recursive term proof admitted");
}

#[test]
fn wave0_vcgen_nonlinear_mmio_div_overflow_and_wrapping() {
    // 1. Non-linear `x * y` passed to `array_get%unchecked` must still emit a bounds VC
    let f_mul_idx = simple_fn(
        "mul_idx",
        vec![
            Binding::new("a", Mult::Unrestricted, array_of(int_type())),
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        app(
            var_term(ARRAY_GET_UNCHECKED),
            vec![
                int_type(),
                var_term("a"),
                prim2("*", var_term("x"), var_term("y")),
            ],
        ),
    );
    let md1 = base_module(vec![f_mul_idx]);
    let env1 = KEnv::build(&md1, det_map(), &ReplayOnlyHooks);
    let vcs1 = VcGen::new(&env1).decl_vcs(&md1.decls[0]);
    assert!(
        vcs1.iter().any(|v| v.kind == "bounds"),
        "array_get%unchecked with non-linear index x*y must emit bounds VC, got {vcs1:?}"
    );
    assert!(check_module(&md1).is_err());

    // 2. Post-monomorphization MMIO (`arity + 1` form, 3 args) emits range & alignment VCs
    let mmio_cap = Term {
        kind: TermKind::Cap,
        name: MMIO_RESOURCE.into(),
        value: RIGHT_READ,
        args: vec![int_lit(0x1000), int_lit(64)],
        ..Term::default()
    };
    let f_mmio_mono = simple_fn(
        "mmio_mono",
        vec![
            Binding::new("c", Mult::Unrestricted, mmio_cap),
            Binding::new("addr", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        app(
            var_term("mmio_read32"),
            vec![var_term("c"), var_term("addr")],
        ),
    );
    let md2 = base_module(vec![f_mmio_mono]);
    let env2 = KEnv::build(&md2, det_map(), &ReplayOnlyHooks);
    let vcs2 = VcGen::new(&env2).decl_vcs(&md2.decls[0]);
    assert!(
        vcs2.len() >= 2,
        "post-mono mmio_read32 must emit both range and alignment VCs, got {vcs2:?}"
    );

    // 3. `div%unchecked a b` emits BOTH `b ≠ 0` AND overflow `¬(a = -2^63 ∧ b = -1)` VC
    let f_div = simple_fn(
        "div_u",
        vec![
            Binding::new("a", Mult::Unrestricted, int_type()),
            Binding::new("b", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        prim2(DIV_UNCHECKED, var_term("a"), var_term("b")),
    );
    let md3 = base_module(vec![f_div]);
    let env3 = KEnv::build(&md3, det_map(), &ReplayOnlyHooks);
    let vcs3 = VcGen::new(&env3).decl_vcs(&md3.decls[0]);
    assert!(
        vcs3.iter().any(|v| v.goal == "b ≠ 0"),
        "missing b ≠ 0 VC in {vcs3:?}"
    );
    assert!(
        vcs3.iter()
            .any(|v| v.goal.contains("-9223372036854775807 - 1") && v.goal.contains("b = -1")),
        "missing div overflow VC ¬(a = -2^63 ∧ b = -1) in {vcs3:?}"
    );

    // 4. Wrapping arithmetic `+%` encodes exact Z/2^64 modular facts ($P = 2^63, k ∈ {-1, 0, 1})
    let f_wrap = simple_fn(
        "wrap_add",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("y", Mult::Unrestricted, int_type()),
        ],
        nat_type(),
        prim2(PRIM_ADD_WRAP, var_term("x"), var_term("y")),
    );
    let md4 = base_module(vec![f_wrap]);
    let env4 = KEnv::build(&md4, det_map(), &ReplayOnlyHooks);
    let vcs4 = VcGen::new(&env4).decl_vcs(&md4.decls[0]);
    assert!(!vcs4.is_empty());
    let hyps = &vcs4[0].hyps;
    assert!(
        hyps.iter().any(|h| h.contains("$P")),
        "wrapping +% must record $P modulus fact in {hyps:?}"
    );
    assert!(
        hyps.iter().any(|h| h.contains("$wrapadd") && h.contains("2*$P")),
        "wrapping +% must record exact Z/2^64 disjunction in {hyps:?}"
    );
}

#[test]
fn wave0_resource_contracts_alloc_stack_nosyscall_norace() {
    // 1. `no_syscall` rejects `net` and `sbi` (not just `io`)
    for eff in ["io", "net", "sbi"] {
        let mut f = simple_fn("f_sys", vec![], unit_type(), Term { kind: TermKind::Unit, ..Term::default() });
        f.effect = Row::single(eff);
        f.contracts.push(Contract {
            kind: "no_syscall".into(),
            ..Contract::default()
        });
        assert!(
            check_module(&base_module(vec![f])).is_err(),
            "no_syscall must reject {eff}"
        );
    }

    // 2. `no_race` rejects `shared` and `atom` UNCONDITIONALLY (even without `par`)
    for eff in ["shared", "atom"] {
        let mut f = simple_fn("f_race", vec![], unit_type(), Term { kind: TermKind::Unit, ..Term::default() });
        f.effect = Row::single(eff);
        f.contracts.push(Contract {
            kind: "no_race".into(),
            ..Contract::default()
        });
        assert!(
            check_module(&base_module(vec![f])).is_err(),
            "no_race must reject {eff} unconditionally"
        );
    }

    // 3. Unique `array_set` = 0 alloc vs shared `array_set` copies `8*len(a)+8` (rejected by no_alloc)
    let mut shared_set = simple_fn(
        "shared_set",
        vec![Binding::new("a", Mult::Unrestricted, array_of(int_type()))],
        array_of(int_type()),
        app(
            var_term("array_set"),
            vec![int_type(), var_term("a"), int_lit(0), int_lit(1)],
        ),
    );
    shared_set.contracts.push(Contract {
        kind: "allocation".into(),
        grade: Some(Grade::zero()),
        ..Contract::default()
    });
    assert!(
        check_module(&base_module(vec![shared_set])).is_err(),
        "shared array_set must fail allocation ≤ 0"
    );

    // Fresh unique array (array_new 2 0 = 24 bytes) updated with array_set (0 extra bytes) fits in 24!
    let mut uniq_set = simple_fn(
        "uniq_set",
        vec![],
        array_of(int_type()),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
            args: vec![
                app(var_term("array_new"), vec![int_type(), int_lit(2), int_lit(0)]),
                app(
                    var_term("array_set"),
                    vec![int_type(), var_term("a"), int_lit(0), int_lit(42)],
                ),
            ],
            ..Term::default()
        },
    );
    uniq_set.effect = Row::single("alloc");
    uniq_set.contracts.push(Contract {
        kind: "allocation".into(),
        grade: Some(Grade::literal(24)),
        ..Contract::default()
    });
    check_module(&base_module(vec![uniq_set])).expect("unique array_set costs 0 extra bytes");

    // 4. Region evacuation costs 3*b + 16: pair (16 bytes) evacuated = 64 bytes
    let pair_ty = pair_type(int_type(), int_type());
    let mk_reg = |bound: u64| {
        let mut f = simple_fn(
            "reg_evac",
            vec![],
            pair_ty.clone(),
            Term {
                kind: TermKind::NewRegion,
                binds: vec![Binding::new("r", Mult::Linear, con("Region"))],
                args: vec![Term {
                    kind: TermKind::Let,
                    binds: vec![Binding::new("_u", Mult::Unrestricted, unit_type())],
                    args: vec![
                        Term {
                            kind: TermKind::Reset,
                            name: "r".into(),
                            ..Term::default()
                        },
                        Term {
                            kind: TermKind::Prod,
                            args: vec![int_lit(1), int_lit(2)],
                            ty: Some(Box::new(pair_ty.clone())),
                            ..Term::default()
                        },
                    ],
                    ty: Some(Box::new(pair_ty.clone())),
                    ..Term::default()
                }],
                ..Term::default()
            },
        );
        f.contracts.push(Contract {
            kind: "allocation".into(),
            grade: Some(Grade::literal(bound)),
            ..Contract::default()
        });
        f
    };
    assert!(
        check_module(&base_module(vec![mk_reg(63)])).is_err(),
        "region evacuation of 16-byte pair needs 3*16+16 = 64 bytes, 63 must fail"
    );
    check_module(&base_module(vec![mk_reg(64)])).expect("region evacuation fits in 64 bytes");

    // 5. Closure allocation is rejected under finite allocation bound
    let mut clo_fn = simple_fn(
        "alloc_clo",
        vec![],
        Term {
            kind: TermKind::Pi,
            binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
            args: vec![int_type()],
            ..Term::default()
        },
        Term {
            kind: TermKind::Lam,
            binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
            args: vec![var_term("x")],
            ..Term::default()
        },
    );
    clo_fn.contracts.push(Contract {
        kind: "allocation".into(),
        grade: Some(Grade::literal(1024)),
        ..Contract::default()
    });
    assert!(
        check_module(&base_module(vec![clo_fn])).is_err(),
        "closure allocation must be unbounded under finite allocation contract"
    );
}

#[test]
fn wave0_unsound_prim_resume_handle_assume_rejected() {
    let empty_data = Decl {
        kind: "data".into(),
        name: "Empty".into(),
        result: Some(Box::new(type_sort(0))),
        ..Decl::default()
    };

    // 1. Unknown Prim claiming arbitrary `t.ty = Empty` -> REJECTED
    let forged_prim = simple_fn(
        "forged",
        vec![],
        con("Empty"),
        Term {
            kind: TermKind::Prim,
            name: "evil_forge".into(),
            args: vec![int_lit(0)],
            ty: Some(Box::new(con("Empty"))),
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![empty_data, forged_prim])).is_err(),
        "unknown Prim must be rejected, never trusting t.ty"
    );

    // Valid unary prims `-x` and `!b` -> ACCEPTED
    let unary_ok = simple_fn(
        "unary_ok",
        vec![
            Binding::new("x", Mult::Unrestricted, int_type()),
            Binding::new("b", Mult::Unrestricted, bool_type()),
        ],
        int_type(),
        Term {
            kind: TermKind::If,
            args: vec![
                Term {
                    kind: TermKind::Prim,
                    name: "!".into(),
                    args: vec![var_term("b")],
                    ..Term::default()
                },
                Term {
                    kind: TermKind::Prim,
                    name: "-".into(),
                    args: vec![var_term("x")],
                    ..Term::default()
                },
                var_term("x"),
            ],
            ..Term::default()
        },
    );
    check_module(&base_module(vec![unary_ok])).expect("valid unary prims admitted");

    // 2. `TermKind::Resume` outside handler clause (k not bound) -> REJECTED
    let stray_resume = simple_fn(
        "stray_resume",
        vec![],
        unit_type(),
        Term {
            kind: TermKind::Resume,
            args: vec![int_lit(1)],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![stray_resume])).is_err(),
        "resume without bound k must be rejected"
    );

    // 3. `TermKind::Handle` mistyped handler parameter & mismatched answer type -> REJECTED
    let eff = Decl {
        kind: "effect".into(),
        name: "Ask".into(),
        ops: vec![Op {
            name: "ask".into(),
            ty: Some(Box::new(int_type())),
            ..Op::default()
        }],
        ..Decl::default()
    };
    let h = Decl {
        kind: "handler".into(),
        name: "h_ask".into(),
        params: vec![Binding::new("s", Mult::Unrestricted, int_type())],
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "Ask.ask".into(),
            body: Some(Box::new(Term {
                kind: TermKind::Resume,
                args: vec![var_term("s")],
                ..Term::default()
            })),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    let bad_h_param = simple_fn(
        "bad_h_param",
        vec![],
        int_type(),
        Term {
            kind: TermKind::Handle,
            args: vec![
                int_lit(1),
                app(
                    var_term("h_ask"),
                    vec![Term {
                        kind: TermKind::Lit,
                        name: "bool".into(),
                        text: "true".into(),
                        ..Term::default()
                    }],
                ),
            ],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![eff.clone(), h.clone(), bad_h_param])).is_err(),
        "mistyped handler parameter argument must be rejected"
    );
    let bad_h_ans = simple_fn(
        "bad_h_ans",
        vec![],
        int_type(),
        Term {
            kind: TermKind::Handle,
            args: vec![
                Term {
                    kind: TermKind::Lit,
                    name: "bool".into(),
                    text: "true".into(),
                    ..Term::default()
                },
                app(var_term("h_ask"), vec![int_lit(7)]),
            ],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![eff, h, bad_h_ans])).is_err(),
        "handle body incompatible with handler answer type must be rejected"
    );

    // 4. `TermKind::Assume` missing formula or with unbound var -> REJECTED
    let bad_assume_none = simple_fn(
        "bad_assume_none",
        vec![],
        prop_type(),
        Term {
            kind: TermKind::Assume,
            formula: None,
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![bad_assume_none])).is_err(),
        "assume with formula: None must be rejected"
    );
    let bad_assume_unbound = simple_fn(
        "bad_assume_unbound",
        vec![],
        prop_type(),
        Term {
            kind: TermKind::Assume,
            formula: Some(Formula::atom(lin_atom("ghost_var"), CompOp::Eq, lin_const(0))),
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![bad_assume_unbound])).is_err(),
        "assume with unbound variable must be rejected"
    );
}

#[test]
fn wave0_qtt_drop_handler_clauses_multishot_newregion_cell_reuse() {
    let drop_t = |name: &str| Term {
        kind: TermKind::Drop,
        args: vec![var_term(name)],
        ..Term::default()
    };

    // 1. Double-drop on droppable linear Array -> REJECTED
    let dbl_drop = simple_fn(
        "dbl_drop",
        vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
        unit_type(),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("_1", Mult::Unrestricted, unit_type())],
            args: vec![drop_t("a"), drop_t("a")],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![dbl_drop])).is_err(),
        "double-drop on linear array must be rejected"
    );

    // Drop while borrowed -> REJECTED
    let drop_borrowed = simple_fn(
        "drop_borrowed",
        vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
        unit_type(),
        Term {
            kind: TermKind::Borrow,
            binds: vec![Binding::new("a", Mult::Unrestricted, array_of(int_type()))],
            args: vec![drop_t("a")],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![drop_borrowed])).is_err(),
        "dropping a borrowed linear variable must be rejected"
    );

    // Drop erased var -> REJECTED
    let drop_erased = simple_fn(
        "drop_erased",
        vec![Binding::new("e", Mult::Erased, int_type())],
        unit_type(),
        drop_t("e"),
    );
    assert!(
        check_module(&base_module(vec![drop_erased])).is_err(),
        "dropping an erased variable at runtime must be rejected"
    );

    // 2. Handler clause linearity & uniqueness checks
    let eff = Decl {
        kind: "effect".into(),
        name: "LinEff".into(),
        ops: vec![Op {
            name: "use_arr".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new("a", Mult::Linear, array_of(int_type()))],
                args: vec![int_type()],
                ..Term::default()
            })),
            ..Op::default()
        }],
        ..Decl::default()
    };
    let bad_clause_lin = Decl {
        kind: "handler".into(),
        name: "h_dup".into(),
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "LinEff.use_arr".into(),
            patterns: vec![Some(Pattern {
                kind: PatternKind::Var,
                name: "a".into(),
                ..Pattern::default()
            })],
            body: Some(Box::new(Term {
                kind: TermKind::Let,
                binds: vec![Binding::new("_1", Mult::Unrestricted, unit_type())],
                args: vec![drop_t("a"), Term {
                    kind: TermKind::Let,
                    binds: vec![Binding::new("_2", Mult::Unrestricted, unit_type())],
                    args: vec![drop_t("a"), int_lit(0)],
                    ..Term::default()
                }],
                ..Term::default()
            })),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    assert!(
        check_module(&base_module(vec![eff.clone(), bad_clause_lin])).is_err(),
        "linear variable duplicated inside handler clause must be rejected"
    );

    let bad_clause_uniq = Decl {
        kind: "handler".into(),
        name: "h_inplace".into(),
        result: Some(Box::new(array_of(int_type()))),
        clauses: vec![Clause {
            name: "LinEff.use_arr".into(),
            patterns: vec![Some(Pattern {
                kind: PatternKind::Var,
                name: "a".into(),
                ..Pattern::default()
            })],
            body: Some(Box::new(app(
                var_term(ARRAY_SET_IN_PLACE),
                vec![int_type(), var_term("a"), int_lit(0), int_lit(1)],
            ))),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    assert!(
        check_module(&base_module(vec![eff, bad_clause_uniq])).is_err(),
        "array_set%inplace on non-unique array inside handler clause must be rejected"
    );

    // 3. Linear value captured across `multishot` `TermKind::Handle` -> REJECTED (C17)
    let flip_eff = Decl {
        kind: "effect".into(),
        name: "Flip".into(),
        ops: vec![Op {
            name: "flip".into(),
            ty: Some(Box::new(bool_type())),
            ..Op::default()
        }],
        ..Decl::default()
    };
    let mut amb_h = Decl {
        kind: "handler".into(),
        name: "amb".into(),
        modifiers: vec!["multishot".into()],
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "Flip.flip".into(),
            body: Some(Box::new(prim2(
                "+",
                Term {
                    kind: TermKind::Resume,
                    args: vec![Term {
                        kind: TermKind::Lit,
                        name: "bool".into(),
                        text: "true".into(),
                        ..Term::default()
                    }],
                    ..Term::default()
                },
                Term {
                    kind: TermKind::Resume,
                    args: vec![Term {
                        kind: TermKind::Lit,
                        name: "bool".into(),
                        text: "false".into(),
                        ..Term::default()
                    }],
                    ..Term::default()
                },
            ))),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    amb_h.effect = Row::empty();
    let cap_in_multishot = simple_fn(
        "cap_in_multishot",
        vec![Binding::new("x", Mult::Linear, int_type())],
        int_type(),
        Term {
            kind: TermKind::Handle,
            args: vec![
                Term {
                    kind: TermKind::If,
                    args: vec![
                        Term {
                            kind: TermKind::Perform,
                            name: "Flip.flip".into(),
                            ..Term::default()
                        },
                        var_term("x"),
                        var_term("x"),
                    ],
                    ..Term::default()
                },
                var_term("amb"),
            ],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![flip_eff, amb_h, cap_in_multishot])).is_err(),
        "capturing linear variable across multishot handle must be rejected"
    );

    // 4. `NewRegion` binds region token linearly -> duplicating token is REJECTED
    let take2 = simple_fn(
        "take2_reg",
        vec![
            Binding::new("r1", Mult::Linear, con("Region")),
            Binding::new("r2", Mult::Linear, con("Region")),
        ],
        unit_type(),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("_1", Mult::Unrestricted, unit_type())],
            args: vec![drop_t("r1"), drop_t("r2")],
            ..Term::default()
        },
    );
    let dup_reg = simple_fn(
        "dup_reg",
        vec![],
        unit_type(),
        Term {
            kind: TermKind::NewRegion,
            binds: vec![Binding::new("r", Mult::Linear, con("Region"))],
            args: vec![Term {
                kind: TermKind::Let,
                binds: vec![Binding::new("_u", Mult::Unrestricted, unit_type())],
                args: vec![
                    app(var_term("take2_reg"), vec![var_term("r"), var_term("r")]),
                    Term {
                        kind: TermKind::Reset,
                        name: "r".into(),
                        ..Term::default()
                    },
                ],
                ..Term::default()
            }],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![take2, dup_reg])).is_err(),
        "duplicating linear NewRegion token must be rejected"
    );

    // 5. `CELL_REUSE`: cross-family, oversized, double-reuse, scrutinee-ref, closure-reuse
    let box_a = Decl {
        kind: "data".into(),
        name: "BoxA".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "A1".into(),
                ty: Some(Box::new(Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
                    args: vec![con("BoxA")],
                    ..Term::default()
                })),
                ..Ctor::default()
            },
            Ctor {
                name: "A2".into(),
                ty: Some(Box::new(Term {
                    kind: TermKind::Pi,
                    binds: vec![
                        Binding::new("x", Mult::Unrestricted, int_type()),
                        Binding::new("y", Mult::Unrestricted, int_type()),
                    ],
                    args: vec![con("BoxA")],
                    ..Term::default()
                })),
                ..Ctor::default()
            },
        ],
        ..Decl::default()
    };
    let box_b = Decl {
        kind: "data".into(),
        name: "BoxB".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "B1".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
                args: vec![con("BoxB")],
                ..Term::default()
            })),
            ..Ctor::default()
        }],
        ..Decl::default()
    };
    let reuse_app = |ctor: &str, args: Vec<Term>| Term {
        kind: TermKind::App,
        text: CELL_REUSE.into(),
        args: std::iter::once(var_term(ctor)).chain(args).collect(),
        ..Term::default()
    };
    let mk_reuse_fn = |ret_ty: Term, body_arm_a1: Term| {
        simple_fn(
            "test_reuse",
            vec![],
            ret_ty,
            Term {
                kind: TermKind::Let,
                binds: vec![Binding::new("v", Mult::Linear, con("BoxA"))],
                args: vec![
                    app(var_term("A1"), vec![int_lit(1)]),
                    Term {
                        kind: TermKind::Match,
                        text: CELL_REUSE.into(),
                        args: vec![var_term("v")],
                        cases: vec![
                            Case {
                                pattern: Some(Pattern {
                                    kind: PatternKind::Ctor,
                                    name: "A1".into(),
                                    args: vec![Pattern {
                                        kind: PatternKind::Var,
                                        name: "x".into(),
                                        ..Pattern::default()
                                    }],
                                    ..Pattern::default()
                                }),
                                body: Some(Box::new(body_arm_a1)),
                                ..Case::default()
                            },
                            Case {
                                pattern: Some(Pattern {
                                    kind: PatternKind::Wildcard,
                                    ..Pattern::default()
                                }),
                                body: Some(Box::new(app(var_term("A1"), vec![int_lit(0)]))),
                                ..Case::default()
                            },
                        ],
                        ..Term::default()
                    },
                ],
                ..Term::default()
            },
        )
    };
    // Oversized reuse: A2 (2 fields) in A1 (1 field) cell -> REJECTED
    assert!(
        check_module(&base_module(vec![
            box_a.clone(),
            box_b.clone(),
            mk_reuse_fn(con("BoxA"), reuse_app("A2", vec![var_term("x"), int_lit(2)])),
        ]))
        .is_err(),
        "oversized cell reuse (2 fields into 1-field cell) must be rejected"
    );
    // Double reuse on same execution path -> REJECTED
    assert!(
        check_module(&base_module(vec![
            box_a.clone(),
            mk_reuse_fn(
                con("BoxA"),
                Term {
                    kind: TermKind::Let,
                    binds: vec![Binding::new("_t", Mult::Unrestricted, con("BoxA"))],
                    args: vec![
                        reuse_app("A1", vec![var_term("x")]),
                        reuse_app("A1", vec![var_term("x")]),
                    ],
                    ..Term::default()
                }
            ),
        ]))
        .is_err(),
        "double cell reuse on same path must be rejected"
    );
    // Reuse inside nested lambda -> REJECTED
    let bad_clo_reuse = simple_fn(
        "clo_reuse",
        vec![],
        Term {
            kind: TermKind::Pi,
            binds: vec![Binding::new("u", Mult::Unrestricted, int_type())],
            args: vec![con("BoxA")],
            ..Term::default()
        },
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("v", Mult::Linear, con("BoxA"))],
            args: vec![
                app(var_term("A1"), vec![int_lit(1)]),
                Term {
                    kind: TermKind::Match,
                    text: CELL_REUSE.into(),
                    args: vec![var_term("v")],
                    cases: vec![
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Ctor,
                                name: "A1".into(),
                                args: vec![Pattern {
                                    kind: PatternKind::Var,
                                    name: "x".into(),
                                    ..Pattern::default()
                                }],
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(Term {
                                kind: TermKind::Lam,
                                binds: vec![Binding::new("u", Mult::Unrestricted, int_type())],
                                args: vec![reuse_app("A1", vec![var_term("u")])],
                                ..Term::default()
                            })),
                            ..Case::default()
                        },
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Wildcard,
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(Term {
                                kind: TermKind::Lam,
                                binds: vec![Binding::new("u", Mult::Unrestricted, int_type())],
                                args: vec![app(var_term("A1"), vec![var_term("u")])],
                                ..Term::default()
                            })),
                            ..Case::default()
                        },
                    ],
                    ..Term::default()
                },
            ],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![box_a.clone(), bad_clo_reuse])).is_err(),
        "cell reuse inside closure must be rejected"
    );
    // Cross-family reuse (BoxB in BoxA match) -> REJECTED
    let bad_fam_reuse = simple_fn(
        "fam_reuse",
        vec![],
        con("BoxB"),
        Term {
            kind: TermKind::Let,
            binds: vec![Binding::new("v", Mult::Linear, con("BoxA"))],
            args: vec![
                app(var_term("A1"), vec![int_lit(1)]),
                Term {
                    kind: TermKind::Match,
                    text: CELL_REUSE.into(),
                    args: vec![var_term("v")],
                    cases: vec![
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Ctor,
                                name: "A1".into(),
                                args: vec![Pattern {
                                    kind: PatternKind::Var,
                                    name: "x".into(),
                                    ..Pattern::default()
                                }],
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(reuse_app("B1", vec![var_term("x")]))),
                            ..Case::default()
                        },
                        Case {
                            pattern: Some(Pattern {
                                kind: PatternKind::Wildcard,
                                ..Pattern::default()
                            }),
                            body: Some(Box::new(app(var_term("B1"), vec![int_lit(0)]))),
                            ..Case::default()
                        },
                    ],
                    ..Term::default()
                },
            ],
            ..Term::default()
        },
    );
    assert!(
        check_module(&base_module(vec![box_a.clone(), box_b, bad_fam_reuse])).is_err(),
        "cross-family cell reuse must be rejected"
    );
    // Valid reuse: A1 (1 field) into A1 (1 field) cell -> ACCEPTED
    check_module(&base_module(vec![
        box_a,
        mk_reuse_fn(con("BoxA"), reuse_app("A1", vec![prim2("+", var_term("x"), int_lit(1))])),
    ]))
    .expect("valid cell reuse admitted");
}

#[test]
fn wave0_handler_clause_effects_patterns_and_directional_subsumption() {
    let e1 = Decl {
        kind: "effect".into(),
        name: "E1".into(),
        ops: vec![Op {
            name: "op1".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new(
                    "p",
                    Mult::Unrestricted,
                    pair_type(int_type(), int_type()),
                )],
                args: vec![int_type()],
                ..Term::default()
            })),
            ..Op::default()
        }],
        ..Decl::default()
    };
    let e2 = Decl {
        kind: "effect".into(),
        name: "E2".into(),
        ops: vec![Op {
            name: "leak".into(),
            ty: Some(Box::new(int_type())),
            ..Op::default()
        }],
        ..Decl::default()
    };

    // 1. Clause performs undeclared E2.leak outside handler's empty effect row -> REJECTED
    let leaky_h = Decl {
        kind: "handler".into(),
        name: "h_leak".into(),
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "E1.op1".into(),
            patterns: vec![Some(Pattern {
                kind: PatternKind::Wildcard,
                ..Pattern::default()
            })],
            body: Some(Box::new(Term {
                kind: TermKind::Perform,
                name: "E2.leak".into(),
                ..Term::default()
            })),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    assert!(
        check_module(&base_module(vec![e1.clone(), e2, leaky_h])).is_err(),
        "handler clause performing undeclared effect must be rejected"
    );

    // 2. General tuple pattern in handler clause -> ACCEPTED
    let tuple_h = Decl {
        kind: "handler".into(),
        name: "h_tuple".into(),
        result: Some(Box::new(int_type())),
        clauses: vec![Clause {
            name: "E1.op1".into(),
            patterns: vec![Some(Pattern {
                kind: PatternKind::Tuple,
                args: vec![
                    Pattern {
                        kind: PatternKind::Var,
                        name: "a".into(),
                        ..Pattern::default()
                    },
                    Pattern {
                        kind: PatternKind::Var,
                        name: "b".into(),
                        ..Pattern::default()
                    },
                ],
                ..Pattern::default()
            })],
            body: Some(Box::new(prim2("+", var_term("a"), var_term("b")))),
            ..Clause::default()
        }],
        ..Decl::default()
    };
    check_module(&base_module(vec![e1.clone(), tuple_h]))
        .expect("handler clause with tuple pattern admitted");

    // 3. Directional subsumption: handler answers Type 0, clause answers Type 1 -> REJECTED!
    let bad_dir_h = Decl {
        kind: "handler".into(),
        name: "h_univ".into(),
        result: Some(Box::new(type_sort(0))),
        clauses: vec![Clause {
            name: "E1.op1".into(),
            patterns: vec![Some(Pattern {
                kind: PatternKind::Wildcard,
                ..Pattern::default()
            })],
            body: Some(Box::new(type_sort(0))), // type of `Type 0` is `Type 1`!
            ..Clause::default()
        }],
        ..Decl::default()
    };
    assert!(
        check_module(&base_module(vec![e1, bad_dir_h])).is_err(),
        "handler clause answering Type 1 for Type 0 handler must be rejected (directional subsumption)"
    );
}

#[test]
fn wave0_recursors_nbe_and_decreasing_by_empty_goals() {
    // 1. Nested inductive `Rose a` registers `Rose.rec` and auxiliary `Rose.rec_1`
    let list_decl = Decl {
        kind: "data".into(),
        name: "MyList".into(),
        params: vec![Binding::new("a", Mult::Erased, type_sort(0))],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "MNil".into(),
                ty: Some(Box::new(Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding {
                        name: "a".into(),
                        mult: Mult::Erased,
                        implicit: true,
                        ty: Some(Box::new(type_sort(0))),
                        ..Binding::default()
                    }],
                    args: vec![Term {
                        kind: TermKind::Con,
                        name: "MyList".into(),
                        args: vec![var_term("a")],
                        ..Term::default()
                    }],
                    ..Term::default()
                })),
                ..Ctor::default()
            },
            Ctor {
                name: "MCons".into(),
                ty: Some(Box::new(Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding {
                        name: "a".into(),
                        mult: Mult::Erased,
                        implicit: true,
                        ty: Some(Box::new(type_sort(0))),
                        ..Binding::default()
                    }],
                    args: vec![Term {
                        kind: TermKind::Pi,
                        binds: vec![
                            Binding::new("hd", Mult::Unrestricted, var_term("a")),
                            Binding::new(
                                "tl",
                                Mult::Unrestricted,
                                Term {
                                    kind: TermKind::Con,
                                    name: "MyList".into(),
                                    args: vec![var_term("a")],
                                    ..Term::default()
                                },
                            ),
                        ],
                        args: vec![Term {
                            kind: TermKind::Con,
                            name: "MyList".into(),
                            args: vec![var_term("a")],
                            ..Term::default()
                        }],
                        ..Term::default()
                    }],
                    ..Term::default()
                })),
                ..Ctor::default()
            },
        ],
        ..Decl::default()
    };
    let rose_decl = Decl {
        kind: "data".into(),
        name: "Rose".into(),
        params: vec![Binding::new("a", Mult::Erased, type_sort(0))],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Node".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding {
                    name: "a".into(),
                    mult: Mult::Erased,
                    implicit: true,
                    ty: Some(Box::new(type_sort(0))),
                    ..Binding::default()
                }],
                args: vec![Term {
                    kind: TermKind::Pi,
                    binds: vec![
                        Binding::new("v", Mult::Unrestricted, var_term("a")),
                        Binding::new(
                            "cs",
                            Mult::Unrestricted,
                            Term {
                                kind: TermKind::Con,
                                name: "MyList".into(),
                                args: vec![Term {
                                    kind: TermKind::Con,
                                    name: "Rose".into(),
                                    args: vec![var_term("a")],
                                    ..Term::default()
                                }],
                                ..Term::default()
                            },
                        ),
                    ],
                    args: vec![Term {
                        kind: TermKind::Con,
                        name: "Rose".into(),
                        args: vec![var_term("a")],
                        ..Term::default()
                    }],
                    ..Term::default()
                }],
                ..Term::default()
            })),
            ..Ctor::default()
        }],
        ..Decl::default()
    };
    let md_rose = base_module(vec![list_decl, rose_decl]);
    check_module(&md_rose).expect("nested inductive Rose admitted");
    let env_r = KEnv::build(&md_rose, det_map(), &ReplayOnlyHooks);
    assert!(env_r.globals.contains_key("Rose.rec"), "Rose.rec must be registered");
    assert!(
        env_r.globals.contains_key("Rose.rec_1"),
        "nested auxiliary recursor Rose.rec_1 must be registered"
    );

    // 2. NbE fixes: normalized literal comparison (`0x10` ≡ `16`, `"1"` ≢ `1`)
    let ctx_r = Ctx::new(&env_r);
    let hex16 = Term {
        kind: TermKind::Lit,
        name: "int".into(),
        text: "0x10".into(),
        ..Term::default()
    };
    let str1 = Term {
        kind: TermKind::Lit,
        name: "string".into(),
        text: "1".into(),
        ..Term::default()
    };
    assert!(def_eq_in(&ctx_r, &hex16, &int_lit(16)), "0x10 ≡ 16");
    assert!(!def_eq_in(&ctx_r, &str1, &int_lit(1)), "string \"1\" ≢ int 1");

    // 3. NbE shadowed local definition evaluates in prefix(i) without infinite recursion!
    let ctx_sh = ctx_r
        .define("x".into(), Some(int_type()), int_lit(1), Mult::Unrestricted)
        .define(
            "x".into(),
            Some(int_type()),
            prim2("+", var_term("x"), int_lit(1)),
            Mult::Unrestricted,
        );
    assert!(
        def_eq_in(&ctx_sh, &var_term("x"), &int_lit(2)),
        "shadowed local let x = 1; let x = x + 1 must normalize to 2 without stack overflow"
    );

    // 4. `whnf_type` normalizes `If` and `Let` types
    let if_ty = Term {
        kind: TermKind::If,
        args: vec![
            Term {
                kind: TermKind::Lit,
                name: "bool".into(),
                text: "true".into(),
                ..Term::default()
            },
            int_type(),
            bool_type(),
        ],
        ..Term::default()
    };
    assert_eq!(crate::nbe::whnf_type(&ctx_r, &if_ty).name, "Int");

    // 5. `decreasing_by` rejected when structural recursion has empty `goals`
    let nat_d = Decl {
        kind: "data".into(),
        name: "Peano".into(),
        result: Some(Box::new(type_sort(0))),
        ctors: vec![
            Ctor {
                name: "PZ".into(),
                ty: Some(Box::new(con("Peano"))),
                ..Ctor::default()
            },
            Ctor {
                name: "PS".into(),
                ty: Some(Box::new(Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding::new("n", Mult::Unrestricted, con("Peano"))],
                    args: vec![con("Peano")],
                    ..Term::default()
                })),
                ..Ctor::default()
            },
        ],
        ..Decl::default()
    };
    let mut struct_rec = simple_fn(
        "to_zero",
        vec![Binding::new("n", Mult::Unrestricted, con("Peano"))],
        int_type(),
        Term {
            kind: TermKind::Match,
            args: vec![var_term("n")],
            cases: vec![
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "PZ".into(),
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(int_lit(0))),
                    ..Case::default()
                },
                Case {
                    pattern: Some(Pattern {
                        kind: PatternKind::Ctor,
                        name: "PS".into(),
                        args: vec![Pattern {
                            kind: PatternKind::Var,
                            name: "m".into(),
                            ..Pattern::default()
                        }],
                        ..Pattern::default()
                    }),
                    body: Some(Box::new(app(var_term("to_zero"), vec![var_term("m")]))),
                    ..Case::default()
                },
            ],
            ..Term::default()
        },
    );
    struct_rec.metric = Some(Box::new(var_term("n")));
    struct_rec.decrease_proof = Some(Box::new(Proof {
        kind: ProofKind::Decrease,
        args: vec![],
        ..Proof::default()
    }));
    assert!(
        check_module(&base_module(vec![nat_d, struct_rec])).is_err(),
        "decreasing_by with empty goals must be rejected"
    );
}

#[test]
fn wave0_interrupt_constant_time_and_flow_fixes() {
    // 1. `@[interrupt(n)]` admission checks
    let sbi_cap = Term {
        kind: TermKind::Cap,
        name: "SBI".into(),
        value: ALL_RIGHTS,
        text: "ref".into(),
        ..Term::default()
    };
    let mut ok_intr = simple_fn(
        "tick",
        vec![Binding::new("s", Mult::Unrestricted, sbi_cap.clone())],
        unit_type(),
        Term {
            kind: TermKind::Unit,
            ..Term::default()
        },
    );
    ok_intr.attributes = vec!["interrupt(5)".into()];
    ok_intr.effect = Row::single("sbi");
    check_module(&base_module(vec![ok_intr.clone()])).expect("valid interrupt handler admitted");

    // Non-cap param -> REJECTED
    let mut bad_intr_param = ok_intr.clone();
    bad_intr_param.params = vec![Binding::new("x", Mult::Unrestricted, int_type())];
    assert!(check_module(&base_module(vec![bad_intr_param])).is_err());

    // Non-Unit return -> REJECTED
    let mut bad_intr_ret = ok_intr.clone();
    bad_intr_ret.result = Some(Box::new(int_type()));
    bad_intr_ret.body = Some(Box::new(int_lit(0)));
    assert!(check_module(&base_module(vec![bad_intr_ret])).is_err());

    // Forbidden effect `io` -> REJECTED
    let mut bad_intr_eff = ok_intr.clone();
    bad_intr_eff.effect = Row::single("io");
    assert!(check_module(&base_module(vec![bad_intr_eff])).is_err());

    // Invalid vector number -> REJECTED
    let mut bad_intr_vec = ok_intr;
    bad_intr_vec.attributes = vec!["interrupt(70000)".into()];
    assert!(check_module(&base_module(vec![bad_intr_vec])).is_err());

    // 2. `constant_time(term)` enforcement
    let ct_contract = Contract {
        kind: "constant_time".into(),
        term: Some(Box::new(var_term("sec"))),
        ..Contract::default()
    };
    // Secret branch -> REJECTED
    let mut ct_branch = simple_fn(
        "ct_branch",
        vec![Binding::new("sec", Mult::Unrestricted, int_type())],
        int_type(),
        Term {
            kind: TermKind::If,
            args: vec![
                prim2("=", var_term("sec"), int_lit(0)),
                int_lit(1),
                int_lit(2),
            ],
            ..Term::default()
        },
    );
    ct_branch.contracts.push(ct_contract.clone());
    assert!(
        check_module(&base_module(vec![ct_branch])).is_err(),
        "constant_time must reject secret-dependent branch"
    );

    // Secret array index -> REJECTED
    let mut ct_idx = simple_fn(
        "ct_idx",
        vec![
            Binding::new("a", Mult::Unrestricted, array_of(int_type())),
            Binding::new("sec", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        app(var_term("array_get"), vec![int_type(), var_term("a"), var_term("sec")]),
    );
    ct_idx.contracts.push(ct_contract.clone());
    assert!(
        check_module(&base_module(vec![ct_idx])).is_err(),
        "constant_time must reject secret-dependent array index"
    );

    // Secret division -> REJECTED
    let mut ct_div = simple_fn(
        "ct_div",
        vec![
            Binding::new("p", Mult::Unrestricted, int_type()),
            Binding::new("sec", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        prim2("/", var_term("p"), var_term("sec")),
    );
    ct_div.contracts.push(ct_contract.clone());
    assert!(
        check_module(&base_module(vec![ct_div])).is_err(),
        "constant_time must reject secret operand to division"
    );

    // Interprocedural secret branch in helper -> REJECTED
    let helper_branch = simple_fn(
        "ct_helper",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        int_type(),
        Term {
            kind: TermKind::If,
            args: vec![prim2("=", var_term("x"), int_lit(0)), int_lit(1), int_lit(2)],
            ..Term::default()
        },
    );
    let mut ct_call = simple_fn(
        "ct_call",
        vec![Binding::new("sec", Mult::Unrestricted, int_type())],
        int_type(),
        app(var_term("ct_helper"), vec![var_term("sec")]),
    );
    ct_call.contracts.push(ct_contract.clone());
    assert!(
        check_module(&base_module(vec![helper_branch, ct_call])).is_err(),
        "constant_time must reject secret branch hidden inside callee"
    );

    // Valid constant-time bitwise XOR -> ACCEPTED
    let mut ct_ok = simple_fn(
        "ct_ok",
        vec![
            Binding::new("sec", Mult::Unrestricted, int_type()),
            Binding::new("pubv", Mult::Unrestricted, int_type()),
        ],
        int_type(),
        prim2("^", var_term("sec"), var_term("pubv")),
    );
    ct_ok.contracts.push(ct_contract);
    check_module(&base_module(vec![ct_ok])).expect("constant-time bitwise XOR admitted");

    // 3. `FlowChecker` nested dotted path `result.inner.pub_f` + interprocedural sink check
    let inner_s = Decl {
        kind: "data".into(),
        name: "Inner".into(),
        modifiers: vec!["structure".into()],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Inner.mk".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![
                    Binding::new("pub_f", Mult::Unrestricted, int_type()),
                    Binding::new("sec_f", Mult::Unrestricted, int_type()),
                ],
                args: vec![con("Inner")],
                ..Term::default()
            })),
            ..Ctor::default()
        }],
        ..Decl::default()
    };
    let outer_s = Decl {
        kind: "data".into(),
        name: "Outer".into(),
        modifiers: vec!["structure".into()],
        result: Some(Box::new(type_sort(0))),
        ctors: vec![Ctor {
            name: "Outer.mk".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new("inner", Mult::Unrestricted, con("Inner"))],
                args: vec![con("Outer")],
                ..Term::default()
            })),
            ..Ctor::default()
        }],
        ..Decl::default()
    };
    let mut nested_ok = simple_fn(
        "nested_ok",
        vec![
            Binding::new("k", Mult::Unrestricted, int_type()),
            Binding::new("p", Mult::Unrestricted, int_type()),
        ],
        con("Outer"),
        app(
            var_term("Outer.mk"),
            vec![app(var_term("Inner.mk"), vec![var_term("p"), var_term("k")])],
        ),
    );
    nested_ok.contracts.push(Contract {
        kind: "flow".into(),
        values: vec![
            "k".into(),
            "Secret".into(),
            "result.inner.pub_f".into(),
            "Public".into(),
        ],
        ..Contract::default()
    });
    check_module(&base_module(vec![inner_s.clone(), outer_s.clone(), nested_ok]))
        .expect("nested dotted result.inner.pub_f threads projected struct type");

    let mut nested_bad = simple_fn(
        "nested_bad",
        vec![
            Binding::new("k", Mult::Unrestricted, int_type()),
            Binding::new("p", Mult::Unrestricted, int_type()),
        ],
        con("Outer"),
        app(
            var_term("Outer.mk"),
            vec![app(var_term("Inner.mk"), vec![var_term("k"), var_term("p")])],
        ),
    );
    nested_bad.contracts.push(Contract {
        kind: "flow".into(),
        values: vec![
            "k".into(),
            "Secret".into(),
            "result.inner.pub_f".into(),
            "Public".into(),
        ],
        ..Contract::default()
    });
    assert!(
        check_module(&base_module(vec![inner_s, outer_s, nested_bad])).is_err(),
        "nested dotted result.inner.pub_f leaking secret must be rejected"
    );

    // Interprocedural flow sink check: helper performs Log.emit on secret arg -> REJECTED
    let log_eff = Decl {
        kind: "effect".into(),
        name: "Log".into(),
        ops: vec![Op {
            name: "emit".into(),
            ty: Some(Box::new(Term {
                kind: TermKind::Pi,
                binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
                args: vec![unit_type()],
                ..Term::default()
            })),
            ..Op::default()
        }],
        ..Decl::default()
    };
    let mut leak_helper = simple_fn(
        "leak_helper",
        vec![Binding::new("x", Mult::Unrestricted, int_type())],
        unit_type(),
        Term {
            kind: TermKind::Perform,
            name: "Log.emit".into(),
            args: vec![var_term("x")],
            ..Term::default()
        },
    );
    leak_helper.effect = Row::single("Log.emit");
    let mut interproc_bad = simple_fn(
        "interproc_bad",
        vec![Binding::new("k", Mult::Unrestricted, int_type())],
        unit_type(),
        app(var_term("leak_helper"), vec![var_term("k")]),
    );
    interproc_bad.effect = Row::single("Log.emit");
    interproc_bad.contracts.push(Contract {
        kind: "flow".into(),
        values: vec![
            "k".into(),
            "Secret".into(),
            "Log.emit".into(),
            "Public".into(),
        ],
        ..Contract::default()
    });
    assert!(
        check_module(&base_module(vec![log_eff, leak_helper, interproc_bad])).is_err(),
        "interprocedural flow violation via callee sink must be rejected"
    );
}
}
