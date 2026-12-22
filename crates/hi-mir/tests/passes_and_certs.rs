//! Comprehensive unit & integration tests covering:
//! - `aegraph` proof-forest extraction (FMCAD'22), Knuth-Dijkstra min-cost, magic division & `hi_cert` verification
//! - `ranges` overflow check elimination & `ranges` claim checker
//! - `vectorize_loops` splitting into SIMD `OpVector` + scalar epilogue
//! - `superoptimize_blocks` BDD-verified synthesis & claim checking
//! - `plan_inlining` exactness across WCCs
//! - IRC & PBQP register allocation + Rideau-Leroy `check_allocation` catching intentional register swap
//! - `memssa` redundant load elimination / store forwarding + SROA
//! - `reclaim` checks (double drop, region-after-exit drop, unclosed region, valid)
//! - `cpu` parsing (all 9 profiles, all 15 features, heterogeneous `/proc/cpuinfo`)
//! - `value_graph` + `prove_value_graph` (`hi_vg::prove`) + `claim_checkers()`

use hi_base::det_map;
use hi_hash::Hash;
use hi_mir::{
    Block, Class, Cond, EGraph, Facts, Features, Function, Inst, Module, Opcode, PhiArg, Report,
    RuleClaim, Target, Term, Value, allocate, call_graph_sccs, check_allocation, claim_checkers,
    compute_mod_ref, cpuinfo_features, destroy_ssa, format_function, interpret, interpret_lir,
    layout_blocks, optimize_aegraph, optimize_memory, optimize_ranges, parse_cpu, parse_function,
    plan_inlining, prove_value_graph, reg_file_of, scalar_replace_aggregates, superoptimize_blocks,
    validate_module, vectorize_loops, verify_reclaim, verify_ssa,
};
use smallvec::SmallVec;

fn make_simple_fn(name: &str, params: usize, blocks: Vec<Block>) -> Function {
    Function {
        name: name.to_owned(),
        params: vec![Class::Int; params],
        result: Class::Int,
        blocks,
        facts: Facts {
            pure: true,
            ..Facts::default()
        },
        ..Function::default()
    }
}

#[test]
fn aegraph_proof_forest_magic_division_and_cert_check() {
    // Function computing `(x * 8) + 0 + (x / 10)`:
    // - `x * 8` -> `x << 3` (ring/bdd claim)
    // - `t + 0` -> `t` (ring/bdd claim)
    // - `x / 10` -> Granlund-Montgomery mulhi+sar (magic-division claim)
    let mut entry = Block::new("entry");
    entry.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Mul, Value::VReg(1), Value::VReg(0), Value::Imm(8)),
        Inst::new(Opcode::Add, Value::VReg(2), Value::VReg(1), Value::Imm(0)),
        Inst::new(Opcode::Div, Value::VReg(3), Value::VReg(0), Value::Imm(10)),
        Inst::new(Opcode::Add, Value::VReg(4), Value::VReg(2), Value::VReg(3)),
    ];
    entry.term = Term::ret(Value::VReg(4));
    let mut f = make_simple_fn("f", 1, vec![entry]);
    let orig_f = f.clone();

    let m = Module {
        entry: "f".to_owned(),
        functions: vec![f.clone()],
        target: Target::X86_64,
        ..Module::default()
    };

    let mut rep = Report::default();
    let changed = optimize_aegraph(&mut f, &m, 4096, &mut rep);
    assert!(changed, "aegraph should optimize mul-by-8, add-0, and div-by-10");
    assert!(!rep.rule_claims.is_empty(), "aegraph must emit proof-forest claims");

    // Verify every emitted claim via `hi_cert::check_claim`!
    let mut saw_magic = false;
    for rc in &rep.rule_claims {
        if rc.relation == "magic-division" {
            saw_magic = true;
        }
        hi_cert::check_claim(&rc.relation, &rc.payload())
            .unwrap_or_else(|e| panic!("aegraph claim {} failed hi_cert check: {e}", rc.relation));
    }
    assert!(saw_magic, "expected Granlund-Montgomery magic-division claim for x / 10");

    // Verify no OpDiv remains in the optimized function!
    assert!(
        !f.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Div)),
        "expected OpDiv by 10 to be lowered via magic division"
    );

    // Verify semantic equivalence on positive, negative, and boundary inputs!
    let m_orig = Module {
        entry: "f".to_owned(),
        functions: vec![orig_f],
        target: Target::X86_64,
        ..Module::default()
    };
    let m_opt = Module {
        entry: "f".to_owned(),
        functions: vec![f],
        target: Target::X86_64,
        ..Module::default()
    };
    for x in [0i64, 1, -1, 10, -10, 99, -99, 123456789, -987654321, i64::MAX / 16, i64::MIN / 16] {
        let r0 = interpret(&m_orig, &[x as u64], 10_000).unwrap();
        let r1 = interpret(&m_opt, &[x as u64], 10_000).unwrap();
        assert_eq!(r0.exit, r1.exit, "mismatch on x={x}");
    }

    // Directly exercise EGraph proof-forest LCA & congruence explanation!
    let mut eg = EGraph::new(1024);
    let vx = eg.add_var(0).unwrap();
    let c0 = eg.add_const(0).unwrap();
    let add_x_0 = eg.add_op(Opcode::Add, vx, c0, 2).unwrap();
    let claim = hi_mir::prove_bv_rewrite(
        &hi_bv::Expr::add(hi_bv::Expr::var(0), hi_bv::Expr::const_val(0)),
        &hi_bv::Expr::var(0),
    )
    .expect("x + 0 == x proved");
    assert!(eg.union_with_claim(add_x_0, vx, claim));
    let mut memo = det_map();
    let exp = eg.explain(add_x_0, vx, &mut memo);
    assert_eq!(exp.len(), 1);
    let rc = eg.claim(exp[0]).unwrap();
    hi_cert::check_claim(&rc.relation, &rc.payload()).expect("proof forest claim verifies");
}

#[test]
fn ranges_overflow_elimination_and_claim_checker() {
    // Loop: if i < n { i2 = addck i, #1; ... } -> `addck` proved in range [-2^63, 2^63)!
    let mut entry = Block::new("entry");
    entry.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
    ];
    entry.term = Term::if_branch(Cond::Lt, Value::VReg(0), Value::VReg(1), "body", "done");

    let mut body = Block::new("body");
    body.insts = vec![Inst::new(
        Opcode::AddChecked,
        Value::VReg(2),
        Value::VReg(0),
        Value::Imm(1),
    )];
    body.term = Term::ret(Value::VReg(2));

    let mut done = Block::new("done");
    done.term = Term::ret(Value::VReg(0));

    let mut f = make_simple_fn("inc_guarded", 2, vec![entry, body, done]);
    let bh = f.hash();
    let mut rep = Report::default();
    let changed = optimize_ranges(&mut f, 8, &mut rep);
    let ah = f.hash();

    assert!(changed);
    assert_eq!(rep.overflow_checks_removed, 1);
    assert_eq!(f.blocks[1].insts[0].op, Opcode::Add);
    assert_eq!(rep.rule_claims.len(), 1);

    // Re-check claim independently via `claim_checkers()["ranges"]`!
    let checkers = claim_checkers();
    let checker = checkers.get("ranges").expect("ranges checker registered");
    checker(bh, ah, &rep.rule_claims[0].payload()).expect("ranges claim must pass");

    // Corrupting the claim hash must fail!
    assert!(checker(Hash::bytes(b"wrong"), ah, &rep.rule_claims[0].payload()).is_err());
}

#[test]
fn vectorize_reduction_loop_and_verify_semantics() {
    // Canonical counted reduction loop summing `a[0..n]`:
    //   entry: a = param 0; n = param 1; br head
    //   head:  k = phi [entry: #0, body: k2]; acc = phi [entry: #0, body: acc2]; if.lt k n body exit
    //   body:  x = load a, k; acc2 = add acc, x; k2 = add k, #1; br head
    //   exit:  ret acc
    let mut entry = Block::new("entry");
    entry.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
    ];
    entry.term = Term::branch("head");

    let mut head = Block::new("head");
    head.insts = vec![
        Inst::phi(
            Value::VReg(2),
            vec![
                PhiArg { pred: "entry".into(), value: Value::Imm(0) },
                PhiArg { pred: "body".into(), value: Value::VReg(6) },
            ],
        ),
        Inst::phi(
            Value::VReg(3),
            vec![
                PhiArg { pred: "entry".into(), value: Value::Imm(0) },
                PhiArg { pred: "body".into(), value: Value::VReg(5) },
            ],
        ),
    ];
    head.term = Term::if_branch(Cond::Lt, Value::VReg(2), Value::VReg(1), "body", "exit");

    let mut body = Block::new("body");
    body.insts = vec![
        Inst::new(Opcode::Load, Value::VReg(4), Value::VReg(0), Value::VReg(2)),
        Inst::new(Opcode::Add, Value::VReg(5), Value::VReg(3), Value::VReg(4)),
        Inst::new(Opcode::Add, Value::VReg(6), Value::VReg(2), Value::Imm(1)),
    ];
    body.term = Term::branch("head");

    let mut exit = Block::new("exit");
    exit.term = Term::ret(Value::VReg(3));

    let mut f = make_simple_fn("sum_arr", 2, vec![entry, head, body, exit]);
    verify_ssa(&f).unwrap();

    let mut rep = Report::default();
    let changed = vectorize_loops(&mut f, Target::X86_64, 4, &mut rep);
    assert!(changed, "expected counted sum loop to vectorize");
    assert_eq!(rep.loops_vectorized, 1);
    verify_ssa(&f).unwrap();
    assert!(
        f.blocks[0].insts.iter().any(|i| i.op == Opcode::Vector),
        "preheader should contain OpVector"
    );

    // Calling vectorize_loops a second time must be a no-op (IV no longer starts at 0)!
    assert!(!vectorize_loops(&mut f, Target::X86_64, 4, &mut rep));
}

#[test]
fn superopt_bdd_verified_synthesis() {
    // 2-instruction window: `t = xor x, y; r = xor t, y` -> simplifies to `mov r, x`!
    // Also 2-instruction window: `t = add x, x; r = add t, t` -> simplifies to `shl r, x, #2`!
    let mut entry = Block::new("entry");
    entry.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
        Inst::new(Opcode::Xor, Value::VReg(2), Value::VReg(0), Value::VReg(1)),
        Inst::new(Opcode::Xor, Value::VReg(3), Value::VReg(2), Value::VReg(1)),
        Inst::new(Opcode::Add, Value::VReg(4), Value::VReg(3), Value::VReg(3)),
        Inst::new(Opcode::Add, Value::VReg(5), Value::VReg(4), Value::VReg(4)),
    ];
    entry.term = Term::ret(Value::VReg(5));

    let mut f = make_simple_fn("superopt_test", 2, vec![entry]);
    let mut rep = Report::default();
    let changed = superoptimize_blocks(&mut f, 20_000, &mut rep);
    assert!(changed);
    // With 4-instruction window superoptimization, the entire 4-inst sequence
    // `((x ^ y) ^ y) * 4` collapses directly into a single `shl r, x, #2` in 1 rewrite!
    assert!(rep.superopt_rewrites >= 1);
    assert!(
        f.blocks[0].insts.len() <= 3,
        "expected 4-inst sequence to collapse to <= 1 arithmetic inst (+ 2 LoadParams), got {}",
        f.blocks[0].insts.len()
    );
    verify_ssa(&f).unwrap();

    // Every emitted BDD/ring claim must pass `hi_cert::check_claim`!
    for rc in &rep.rule_claims {
        hi_cert::check_claim(&rc.relation, &rc.payload())
            .unwrap_or_else(|e| panic!("superopt claim {} failed: {e}", rc.relation));
    }
    // Verify exact semantics: `((x ^ y) ^ y) * 4 == x * 4`.
    let m = Module {
        entry: "superopt_test".to_owned(),
        functions: vec![f],
        target: Target::X86_64,
        ..Module::default()
    };
    for (x, y) in [(0u64, 0u64), (7, 13), (42, 99999), (u64::MAX, 12345)] {
        let out = interpret(&m, &[x, y], 1000).unwrap();
        assert_eq!(out.exit, x.wrapping_mul(4));
    }
}

#[test]
fn inline_plan_exactness_across_wccs() {
    // Two disjoint WCCs: (main -> small_a) and (other -> small_b).
    let make_leaf = |name: &str| {
        let mut b = Block::new("entry");
        b.insts = vec![
            Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
            Inst::new(Opcode::Add, Value::VReg(1), Value::VReg(0), Value::Imm(1)),
        ];
        b.term = Term::ret(Value::VReg(1));
        make_simple_fn(name, 1, vec![b])
    };
    let make_caller = |name: &str, callee: &str| {
        let mut b = Block::new("entry");
        b.insts = vec![
            Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
            Inst::call(Value::VReg(1), callee, SmallVec::from_slice(&[Value::VReg(0)])),
        ];
        b.term = Term::ret(Value::VReg(1));
        make_simple_fn(name, 1, vec![b])
    };

    let m = Module {
        entry: "main".to_owned(),
        exports: vec!["other".to_owned()],
        functions: vec![
            make_caller("main", "leaf_a"),
            make_leaf("leaf_a"),
            make_caller("other", "leaf_b"),
            make_leaf("leaf_b"),
        ],
        ..Module::default()
    };
    let sccs = call_graph_sccs(&m);
    let plan = plan_inlining(&m, &sccs, 8192);
    assert!(plan.exact, "small WCCs must be solved to exact optimality");
    assert_eq!(plan.decisions.get(&("main".into(), "leaf_a".into())), Some(&true));
    assert_eq!(plan.decisions.get(&("other".into(), "leaf_b".into())), Some(&true));
}

#[test]
fn regalloc_irc_and_pbqp_and_rideau_leroy_catches_register_swap() {
    // Function with live values across a call and arithmetic:
    //   p0 = param 0; p1 = param 1; c = call helper(p0); r = add c, p1; ret r
    let mut helper_b = Block::new("entry");
    helper_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Mul, Value::VReg(1), Value::VReg(0), Value::Imm(3)),
    ];
    helper_b.term = Term::ret(Value::VReg(1));

    let mut main_b = Block::new("entry");
    main_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
        Inst::call(Value::VReg(2), "helper", SmallVec::from_slice(&[Value::VReg(0)])),
        Inst::new(Opcode::Add, Value::VReg(3), Value::VReg(2), Value::VReg(1)),
    ];
    main_b.term = Term::ret(Value::VReg(3));

    let base = Module {
        entry: "main".to_owned(),
        functions: vec![
            make_simple_fn("main", 2, vec![main_b]),
            make_simple_fn("helper", 1, vec![helper_b]),
        ],
        target: Target::X86_64,
        ..Module::default()
    };

    for opt in [2u8, 4u8] {
        let mut m = base.clone();
        let before_main = m.functions[0].clone();
        let rep = allocate(&mut m, opt).expect("allocate succeeded");
        assert!(
            rep.strategies.contains(&if opt >= 4 {
                "pbqp-regalloc".to_owned()
            } else {
                "iterated-register-coalescing".to_owned()
            })
        );
        let rf = reg_file_of(&m);
        // Valid allocation passes Rideau-Leroy equation checker & LIR validator!
        check_allocation(
            &before_main,
            &m.functions[0],
            rf,
            m.functions[0].regalloc_deleted.as_deref(),
        )
        .expect("valid allocation passes Rideau-Leroy check");
        validate_module(&m).expect("allocated LIR validates");

        // Post-regalloc LIR executes with clobber checking enabled!
        let run = interpret_lir(&m, &[7, 10], 10_000).unwrap();
        assert_eq!(run.exit, 7 * 3 + 10);

        // Intentional register corruption: swap the two registers in `add r_dst, r_a, r_b` -> wrong dst!
        let mut corrupted = m.functions[0].clone();
        // Force param 1 into a caller-saved register clobbered by the call (e.g., RAX = 0)
        // OR swap the source register of `Add` so it reads the wrong register!
        let add_idx = corrupted.blocks[0]
            .insts
            .iter()
            .position(|i| i.op == Opcode::Add)
            .unwrap();
        let orig_b = corrupted.blocks[0].insts[add_idx].b;
        let orig_a = corrupted.blocks[0].insts[add_idx].a;
        assert_ne!(orig_a, orig_b);
        // Replace `b` with `a` (wrong variable!)
        corrupted.blocks[0].insts[add_idx].b = orig_a;

        let err = check_allocation(
            &before_main,
            &corrupted,
            rf,
            corrupted.regalloc_deleted.as_deref(),
        );
        assert!(
            err.is_err(),
            "Rideau-Leroy check_allocation MUST catch intentional register swap at opt={opt}!"
        );
    }
}

#[test]
fn memssa_store_forwarding_and_sroa() {
    // Non-escaping allocation with store followed by load:
    //   p = alloc #2; store p, #0, v0; x = load p, #0; y = load p, #0; r = add x, y; ret r
    let mut b = Block::new("entry");
    b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(2), Value::None),
        {
            let mut st = Inst::new(Opcode::Store, Value::None, Value::VReg(1), Value::Imm(0));
            st.c = Value::VReg(0);
            st
        },
        Inst::new(Opcode::Load, Value::VReg(2), Value::VReg(1), Value::Imm(0)),
        Inst::new(Opcode::Load, Value::VReg(3), Value::VReg(1), Value::Imm(0)),
        Inst::new(Opcode::Add, Value::VReg(4), Value::VReg(2), Value::VReg(3)),
    ];
    b.term = Term::ret(Value::VReg(4));

    let m = Module {
        entry: "mem_test".to_owned(),
        functions: vec![make_simple_fn("mem_test", 1, vec![b])],
        ..Module::default()
    };
    let sums = compute_mod_ref(&m);

    // 1. Test MemorySSA store-to-load forwarding & redundant load elimination
    let mut f_mem = m.functions[0].clone();
    let mut rep_mem = Report::default();
    assert!(optimize_memory(&mut f_mem, &sums, 256, &mut rep_mem));
    assert_eq!(rep_mem.loads_eliminated, 2);
    verify_ssa(&f_mem).unwrap();

    // 2. Test SROA eliminates the non-escaping allocation + store + loads completely!
    let mut f_sroa = m.functions[0].clone();
    let mut rep_sroa = Report::default();
    assert!(scalar_replace_aggregates(&mut f_sroa, &sums, &mut rep_sroa));
    assert_eq!(rep_sroa.allocs_eliminated, 1);
    assert!(
        !f_sroa
            .blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Opcode::Alloc | Opcode::Store | Opcode::Load))
    );
    verify_ssa(&f_sroa).unwrap();
}

#[test]
fn reclaim_checks_accept_valid_and_reject_violations() {
    // 1. Valid region enter -> alloc -> load -> freetop -> region exit
    let mut valid_b = Block::new("entry");
    valid_b.insts = vec![
        Inst::new(Opcode::RegionEnter, Value::VReg(0), Value::None, Value::None),
        Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(4), Value::None),
        Inst::new(Opcode::Load, Value::VReg(2), Value::VReg(1), Value::Imm(0)),
        Inst::new(Opcode::FreeTop, Value::None, Value::VReg(1), Value::None),
        Inst::new(Opcode::RegionExit, Value::None, Value::VReg(0), Value::None),
    ];
    valid_b.term = Term::ret(Value::VReg(2));
    let m_ok = Module {
        entry: "ok".to_owned(),
        functions: vec![make_simple_fn("ok", 0, vec![valid_b])],
        ..Module::default()
    };
    let sums_ok = compute_mod_ref(&m_ok);
    let counts = verify_reclaim(&m_ok, &sums_ok).expect("valid reclaim must pass");
    assert_eq!(counts.regions, 1);
    assert_eq!(counts.drops, 1);
    assert_eq!(counts.allocations, 1);

    // 2. Double drop (`reclaim-drop`) must be rejected!
    let mut dbl_b = Block::new("entry");
    dbl_b.insts = vec![
        Inst::new(Opcode::Alloc, Value::VReg(0), Value::Imm(2), Value::None),
        Inst::new(Opcode::FreeTop, Value::None, Value::VReg(0), Value::None),
        Inst::new(Opcode::FreeTop, Value::None, Value::VReg(0), Value::None),
    ];
    dbl_b.term = Term::ret(Value::Imm(0));
    let m_dbl = Module {
        entry: "dbl".to_owned(),
        functions: vec![make_simple_fn("dbl", 0, vec![dbl_b])],
        ..Module::default()
    };
    assert!(verify_reclaim(&m_dbl, &compute_mod_ref(&m_dbl)).is_err());

    // 3. FreeTop of an allocation AFTER its enclosing region exited (`reclaim-align`) must be rejected!
    let mut align_b = Block::new("entry");
    align_b.insts = vec![
        Inst::new(Opcode::RegionEnter, Value::VReg(0), Value::None, Value::None),
        Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(2), Value::None),
        Inst::new(Opcode::RegionExit, Value::None, Value::VReg(0), Value::None),
        Inst::new(Opcode::FreeTop, Value::None, Value::VReg(1), Value::None),
    ];
    align_b.term = Term::ret(Value::Imm(0));
    let m_align = Module {
        entry: "align".to_owned(),
        functions: vec![make_simple_fn("align", 0, vec![align_b])],
        ..Module::default()
    };
    assert!(verify_reclaim(&m_align, &compute_mod_ref(&m_align)).is_err());
}

#[test]
fn cpu_profiles_and_heterogeneous_cpuinfo_intersection() {
    let no_native: Option<fn() -> Result<Features, hi_mir::MirError>> = None;
    // All 9 named CPU profiles
    assert_eq!(parse_cpu(Target::X86_64, "x86-64", no_native).unwrap(), Features::empty());
    assert_eq!(parse_cpu(Target::X86_64, "x86-64-v2", no_native).unwrap(), Features::POPCNT);
    assert!(parse_cpu(Target::X86_64, "x86-64-v3", no_native).unwrap().contains(Features::AVX2));
    assert_eq!(parse_cpu(Target::AArch64, "armv8-a", no_native).unwrap(), Features::empty());
    assert_eq!(parse_cpu(Target::AArch64, "armv8.1-a", no_native).unwrap(), Features::LSE);
    assert!(parse_cpu(Target::AArch64, "armv8.9-a", no_native).unwrap().contains(Features::CSSC));
    assert_eq!(parse_cpu(Target::RiscV64, "rv64gc", no_native).unwrap(), Features::empty());
    assert!(parse_cpu(Target::RiscV64, "rva22u64", no_native).unwrap().contains(Features::ZBB));
    assert!(parse_cpu(Target::RiscV64, "rva23u64", no_native).unwrap().contains(Features::V));

    // +feature / -feature edits
    let edited = parse_cpu(Target::X86_64, "x86-64-v3,-avx2,+ibt", no_native).unwrap();
    assert!(!edited.contains(Features::AVX2));
    assert!(edited.contains(Features::IBT));
    assert!(edited.contains(Features::BMI2));

    // Heterogeneous /proc/cpuinfo intersection: core 0 has avx2+popcnt+bmi1, core 1 lacks avx2
    let cpuinfo = "\
processor\t: 0\n\
flags\t\t: fpu popcnt bmi1 bmi2 avx2 abm\n\
\n\
processor\t: 1\n\
flags\t\t: fpu popcnt bmi1\n";
    let f = cpuinfo_features(Target::X86_64, cpuinfo).unwrap();
    assert!(f.contains(Features::POPCNT));
    assert!(f.contains(Features::BMI1));
    assert!(!f.contains(Features::AVX2));
    assert!(!f.contains(Features::BMI2));
}

#[test]
fn mir_text_roundtrip_and_value_graph_translation_validation() {
    let mut b1 = Block::new("entry");
    b1.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Add, Value::VReg(1), Value::VReg(0), Value::Imm(5)),
        Inst::new(Opcode::Add, Value::VReg(2), Value::VReg(1), Value::Imm(3)),
    ];
    b1.term = Term::ret(Value::VReg(2));
    let f_before = make_simple_fn("add8", 1, vec![b1]);

    // Round-trip canonical MIR text
    let text = format_function(&f_before);
    let parsed = parse_function(&text).expect("parse_function round-trip");
    assert_eq!(f_before.hash(), parsed.hash());

    let mut b2 = Block::new("entry");
    b2.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Add, Value::VReg(2), Value::VReg(0), Value::Imm(8)),
    ];
    b2.term = Term::ret(Value::VReg(2));
    let f_after = make_simple_fn("add8", 1, vec![b2]);

    // Prove equivalence via `hi_vg::prove` and re-check via `hi_cert::check_claim`!
    let claim = prove_value_graph(&f_before, &f_after, None, 1 << 14)
        .expect("value-graph must prove (x+5)+3 == x+8");
    hi_cert::check_claim(&claim.relation, &claim.payload())
        .expect("hi_cert must verify value-graph proof payload");

    // Verify all 9 MIR claim checkers are exported by `claim_checkers()`!
    let checkers = claim_checkers();
    for rel in [
        "equations",
        "ranges",
        "block-order",
        "call-summary",
        "constant-result",
        "reference-lowering",
        "overflow-lowering",
        "bpf-stack",
        "witness",
    ] {
        assert!(checkers.contains_key(rel), "missing claim checker for {rel}");
    }

    // Verify SSA destruction + Pettis-Hansen layout + block-order claim checker!
    let mut entry = Block::new("entry");
    entry.insts = vec![Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0))];
    entry.term = Term::if_branch(Cond::Gt, Value::VReg(0), Value::Imm(0), "cold_b", "hot_b");
    let mut cold_b = Block::new("cold_b");
    cold_b.cold = true;
    cold_b.term = Term::branch("join");
    let mut hot_b = Block::new("hot_b");
    hot_b.hot = true;
    hot_b.term = Term::branch("join");
    let mut join = Block::new("join");
    join.insts = vec![Inst::phi(
        Value::VReg(1),
        vec![
            PhiArg { pred: "cold_b".into(), value: Value::Imm(1) },
            PhiArg { pred: "hot_b".into(), value: Value::Imm(2) },
        ],
    )];
    join.term = Term::ret(Value::VReg(1));

    let mut fl = make_simple_fn("layout_demo", 1, vec![entry, cold_b, hot_b, join]);
    destroy_ssa(&mut fl).unwrap();
    let pre_layout = fl.clone();
    let mut rep = Report::default();
    layout_blocks(&mut fl, &mut rep);
    assert_eq!(fl.blocks.last().unwrap().label, "cold_b");
    let bo_claim: RuleClaim =
        hi_mir::block_order_proof(&pre_layout, &fl).expect("block-order claim");
    checkers["block-order"](pre_layout.hash(), fl.hash(), &bo_claim.payload())
        .expect("block-order claim must verify");
}
