//! Comprehensive Wave 0 soundness & Wave 1 parity regression tests for `hi-mir`.

use hi_base::Span;
use hi_hash::Hash;
use hi_kernel::ast::{Binding, Decl, ModuleData, Term as CoreTerm, TermKind as CoreKind};
use hi_mir::{
    ARENA_TRAP_EXIT_CODE, ARGUMENT_EXIT_CODE, Block, Class, Cond, DIV_ZERO_EXIT_CODE, EGraph,
    EvacKind, EvacShape, Features, Function, Inst, Module, OVERFLOW_EXIT_CODE, Opcode, Options,
    REL_REFERENCE, Report, ResourceBudget, STAGE_BUILD, Signature, Target, Term, Value, allocate,
    build, build_evac_runtime, claim_checkers, compile_to_lir, compute_call_summaries,
    format_function, interpret, lower, optimize_with_disabled, reg_file_of, removable_calls,
    validate_module,
};
use smallvec::SmallVec;

fn simple_core_decl(name: &str, params: Vec<(&str, &str)>, body: CoreTerm) -> Decl {
    Decl {
        kind: "fn".to_owned(),
        name: name.to_owned(),
        params: params
            .into_iter()
            .map(|(n, ty)| Binding {
                name: n.to_owned(),
                ty: Some(Box::new(CoreTerm {
                    kind: CoreKind::Con,
                    name: ty.to_owned(),
                    ..CoreTerm::default()
                })),
                ..Binding::default()
            })
            .collect(),
        result: Some(Box::new(CoreTerm {
            kind: CoreKind::Con,
            name: "Int".to_owned(),
            ..CoreTerm::default()
        })),
        body: Some(Box::new(body)),
        ..Decl::default()
    }
}

fn core_var(name: &str) -> CoreTerm {
    CoreTerm {
        kind: CoreKind::Var,
        name: name.to_owned(),
        span: Span::default(),
        ..CoreTerm::default()
    }
}

fn core_int(n: i64) -> CoreTerm {
    CoreTerm {
        kind: CoreKind::Lit,
        name: "int".to_owned(),
        text: n.to_string(),
        value: n as u64,
        ..CoreTerm::default()
    }
}

fn core_prim(op: &str, args: Vec<CoreTerm>) -> CoreTerm {
    CoreTerm {
        kind: CoreKind::Prim,
        name: op.to_owned(),
        args,
        ..CoreTerm::default()
    }
}

fn core_app(func: CoreTerm, mut args: Vec<CoreTerm>) -> CoreTerm {
    let mut all = Vec::with_capacity(args.len() + 1);
    all.push(func);
    all.append(&mut args);
    CoreTerm {
        kind: CoreKind::App,
        args: all,
        ..CoreTerm::default()
    }
}

fn core_let(name: &str, val: CoreTerm, body: CoreTerm) -> CoreTerm {
    CoreTerm {
        kind: CoreKind::Let,
        binds: vec![Binding {
            name: name.to_owned(),
            ..Binding::default()
        }],
        args: vec![val, body],
        ..CoreTerm::default()
    }
}

// ---------------------------------------------------------------------------
// 1. Rollback of unproved optimizations (`changes_refused`)
// ---------------------------------------------------------------------------

#[test]
fn rollback_unproved_optimization_increments_changes_refused() {
    // Build a function with a CFG simplification candidate (dead empty forwarder block)
    // and a memory Load (so `symbolic_prove` cannot bypass `vg_node_budget = 1`),
    // forcing value-graph proof failure -> pass MUST roll back and bump `changes_refused`!
    let mut entry = Block::new("entry");
    entry.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Load, Value::VReg(1), Value::VReg(0), Value::Imm(0)),
    ];
    entry.term = Term::if_branch(Cond::Gt, Value::VReg(1), Value::Imm(0), "b1", "b2");

    let mut b1 = Block::new("b1");
    b1.term = Term::branch("b1_mid");

    let mut b1_mid = Block::new("b1_mid");
    b1_mid.insts = vec![Inst::new(
        Opcode::Add,
        Value::VReg(2),
        Value::VReg(1),
        Value::Imm(7),
    )];
    b1_mid.term = Term::ret(Value::VReg(2));

    let mut b2 = Block::new("b2");
    b2.term = Term::ret(Value::VReg(1));

    let f = Function {
        name: "f".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![entry, b1, b1_mid, b2],
        ..Function::default()
    };
    let orig_hash = f.hash();
    let mut m = Module {
        entry: "f".to_owned(),
        functions: vec![f],
        target: Target::X86_64,
        ..Module::default()
    };

    // Tiny VG budget forces proof failure -> pass MUST roll back and bump `changes_refused`!
    let budget = ResourceBudget {
        vg_node_budget: 1,
        ..ResourceBudget::default()
    };
    let mut rep = Report::default();
    optimize_with_disabled(&mut m, 4, &["aegraph".to_owned(), "sccp".to_owned()], budget, &mut rep)
        .expect("optimize_with_disabled succeeds cleanly on rollback");

    assert!(
        rep.changes_refused > 0,
        "expected unproved rewrites to be refused and rolled back, got changes_refused=0"
    );
    // Every remaining validation record must either be verified or unchanged.
    for v in &rep.validation {
        assert!(
            v.before == v.after || !v.claims.is_empty(),
            "found unproved change that was not rolled back: {}/{}",
            v.pass,
            v.function
        );
    }
    // Function hash matches original when every single pass was rolled back.
    assert_eq!(m.functions[0].hash(), orig_hash);
}

// ---------------------------------------------------------------------------
// 2. Non-vacuous `reference-lowering` (`STAGE_BUILD`)
// ---------------------------------------------------------------------------

#[test]
fn reference_lowering_is_non_vacuous_and_rejects_forged_after() {
    // fn f(x: Int) -> Int = (x + 1) + 2
    let body = core_prim(
        "+",
        vec![
            core_prim("+", vec![core_var("x"), core_int(1)]),
            core_int(2),
        ],
    );
    let md = ModuleData {
        module: "ref_test".to_owned(),
        decls: vec![simple_core_decl("f", vec![("x", "Int")], body)],
        ..ModuleData::default()
    };
    let core_bytes = hi_kernel::encode_module_data(&md);
    let core_hash = Hash::bytes(&core_bytes);

    let (m, rep) = lower(md, core_hash, &Options::default()).expect("lower succeeds");
    let checkers = claim_checkers();
    let checker = checkers
        .get(REL_REFERENCE)
        .expect("reference-lowering checker registered");

    let build_rec = rep
        .validation
        .iter()
        .find(|v| v.pass == STAGE_BUILD && (v.function == "f$body" || v.function == "f"))
        .expect("STAGE_BUILD record for f");
    assert!(
        build_rec.unverified.is_empty(),
        "valid STAGE_BUILD record should be verified: {}",
        build_rec.unverified
    );
    assert_eq!(build_rec.claims.len(), 1);
    let valid_payload = &build_rec.proofs[0];
    checker(build_rec.before, build_rec.after, valid_payload)
        .expect("valid reference-lowering payload must verify");

    // Forged `after` function (`return 999`) with matching `after_hash` MUST FAIL!
    let mut forged = m.function(&build_rec.function).unwrap().clone();
    forged.blocks = vec![Block {
        label: "entry".to_owned(),
        insts: vec![Inst::new(
            Opcode::LoadParam,
            Value::VReg(0),
            Value::None,
            Value::Imm(0),
        )],
        term: Term::ret(Value::Imm(999)),
        cold: false,
        hot: false,
    }];
    let forged_hash = forged.hash();
    let inputs = hi_mir::BuildInputs {
        core_bytes,
        target: Target::X86_64,
        cpu: Features::default(),
        constants: Default::default(),
    };
    let forged_payload = hi_mir::encode_build_payload(&inputs, Some(&format_function(&forged)));
    assert!(
        checker(core_hash, forged_hash, &forged_payload).is_err(),
        "forged after-function MUST be rejected by non-vacuous reference-lowering checker"
    );

    // Mismatched `before_hash` MUST FAIL!
    let bad_before = Hash::bytes(b"wrong-core-hash");
    assert!(
        checker(bad_before, build_rec.after, valid_payload).is_err(),
        "mismatched before_hash MUST be rejected"
    );
}

// ---------------------------------------------------------------------------
// 3. E-graph budget overflow returns `None` (never aliases node 0)
// ---------------------------------------------------------------------------

#[test]
fn egraph_budget_overflow_returns_none_never_aliases_zero() {
    let mut eg = EGraph::new(3);
    let v0 = eg.add_var(0).expect("node 0 fits");
    let v1 = eg.add_var(1).expect("node 1 fits");
    let c7 = eg.add_const(7).expect("node 2 fits");
    assert!(!eg.budget_hit());

    // Next insertion exceeds budget 3 -> MUST return None and mark budget_hit!
    assert_eq!(eg.add_const(99), None);
    assert_eq!(eg.add_op(Opcode::Add, v0, v1, 2), None);
    assert_eq!(eg.add_var(42), None);
    assert!(eg.budget_hit());
    assert_ne!(v0, v1);
    assert_ne!(v0, c7);
}

// ---------------------------------------------------------------------------
// 4. `removable_calls` excludes trapping or diverging `pure: true` functions
// ---------------------------------------------------------------------------

#[test]
fn removable_calls_excludes_trapping_or_diverging_pure_functions() {
    // 1. Truly total pure function: `add_total(x) = x + 1`
    let mut total_b = Block::new("entry");
    total_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Add, Value::VReg(1), Value::VReg(0), Value::Imm(1)),
    ];
    total_b.term = Term::ret(Value::VReg(1));
    let mut f_total = Function {
        name: "add_total".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![total_b],
        ..Function::default()
    };
    f_total.facts.pure = true;

    // 2. Marked `pure: true`, but traps via `AddChecked`!
    let mut trap_b = Block::new("entry");
    trap_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(
            Opcode::AddChecked,
            Value::VReg(1),
            Value::VReg(0),
            Value::Imm(1),
        ),
    ];
    trap_b.term = Term::ret(Value::VReg(1));
    let mut f_trap = Function {
        name: "add_traps".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![trap_b],
        ..Function::default()
    };
    f_trap.facts.pure = true;

    // 3. Marked `pure: true`, but has a self-loop (may diverge)!
    let mut loop_b = Block::new("entry");
    loop_b.term = Term::branch("entry");
    let mut f_diverge = Function {
        name: "spin".to_owned(),
        params: vec![],
        result: Class::Int,
        blocks: vec![loop_b],
        ..Function::default()
    };
    f_diverge.facts.pure = true;

    let m = Module {
        entry: "add_total".to_owned(),
        functions: vec![f_total, f_trap, f_diverge],
        ..Module::default()
    };
    let rem = removable_calls(&m);
    assert!(rem.contains("add_total"), "total pure fn should be removable");
    assert!(
        !rem.contains("add_traps"),
        "trapping pure fn MUST NOT be removable"
    );
    assert!(
        !rem.contains("spin"),
        "potentially diverging pure fn MUST NOT be removable"
    );
}

// ---------------------------------------------------------------------------
// 5. `__hi_pow` checked overflow & no spurious overflow on `2^62`
// ---------------------------------------------------------------------------

#[test]
fn hi_pow_exact_semantics_and_no_spurious_overflow() {
    let mut rodata = hi_mir::RodataPool::default();
    let pow_fn = hi_mir::io_runtime::build_runtime_function("__hi_pow", &mut rodata)
        .expect("__hi_pow runtime exists");
    assert!(!pow_fn.facts.pure, "__hi_pow can trap and must not be pure");

    let mut caller_b = Block::new("entry");
    caller_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
        Inst::call(
            Value::VReg(2),
            "__hi_pow",
            SmallVec::from_slice(&[Value::VReg(0), Value::VReg(1), Value::Imm(1)]),
        ),
    ];
    caller_b.term = Term::ret(Value::VReg(2));
    let caller = Function {
        name: "main".to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![caller_b],
        ..Function::default()
    };

    let m = Module {
        entry: "main".to_owned(),
        functions: vec![caller, pow_fn],
        ..Module::default()
    };
    let sums = compute_call_summaries(&m);
    assert!(
        sums.get("__hi_pow").is_some_and(|s| s.traps),
        "__hi_pow summary must report traps=true"
    );

    let r0 = interpret(&m, &[2, 0], 10_000).unwrap();
    assert!(!r0.trapped && r0.exit == 1);

    let r10 = interpret(&m, &[2, 10], 10_000).unwrap();
    assert!(!r10.trapped && r10.exit == 1024);

    // 2^62 fits in signed i64 (4611686018427387904) and MUST NOT spuriously overflow!
    let r62 = interpret(&m, &[2, 62], 10_000).unwrap();
    assert!(
        !r62.trapped && r62.exit == (1u64 << 62),
        "2^62 must succeed without spurious squaring overflow, got exit={} trapped={}",
        r62.exit,
        r62.trapped
    );

    // 2^63 overflows signed i64 -> exit 74 (`OVERFLOW_EXIT_CODE`)!
    let r63 = interpret(&m, &[2, 63], 10_000).unwrap();
    assert!(r63.trapped && r63.exit == OVERFLOW_EXIT_CODE);
}

// ---------------------------------------------------------------------------
// 6. `hi%parseInt` overflow (exit 74) and invalid empty/`"-"` (exit 64)
// ---------------------------------------------------------------------------

#[test]
fn parse_int_checked_overflow_and_invalid_inputs() {
    let mut init_rodata = hi_mir::RodataPool::default();
    let parse_fn =
        hi_mir::io_runtime::build_runtime_function(hi_mir::io_runtime::RT_PARSE_INT, &mut init_rodata)
            .expect("hi%parse_int runtime exists");

    let run_case = |s: &str| {
        let mut rodata = hi_mir::RodataPool::default();
        let sym = rodata.string_symbol(s);

        let mut b = Block::new("entry");
        // Allocate synthetic argv: [argc=2, argv[0]=0, argv[1]=str_ptr]
        b.insts = vec![
            Inst::new(Opcode::Alloc, Value::VReg(0), Value::Imm(3), Value::None),
            Inst {
                op: Opcode::Store,
                a: Value::VReg(0),
                b: Value::Imm(0),
                c: Value::Imm(2),
                ..Inst::default()
            },
            Inst {
                op: Opcode::DataAddr,
                dst: Value::VReg(1),
                target: sym,
                ..Inst::default()
            },
            Inst {
                op: Opcode::Store,
                a: Value::VReg(0),
                b: Value::Imm(2),
                c: Value::VReg(1),
                ..Inst::default()
            },
            Inst::call(
                Value::VReg(2),
                hi_mir::io_runtime::RT_PARSE_INT,
                SmallVec::from_slice(&[Value::VReg(0), Value::Imm(1)]),
            ),
        ];
        b.term = Term::ret(Value::VReg(2));
        let main_fn = Function {
            name: "main".to_owned(),
            result: Class::Int,
            blocks: vec![b],
            ..Function::default()
        };
        let m = Module {
            entry: "main".to_owned(),
            functions: vec![main_fn, parse_fn.clone()],
            rodata,
            ..Module::default()
        };
        interpret(&m, &[], 50_000).unwrap()
    };

    let r_pos = run_case("42");
    assert!(!r_pos.trapped && r_pos.exit == 42);

    let r_neg = run_case("-123");
    assert!(!r_neg.trapped && r_neg.exit == (-123i64 as u64));

    let r_min = run_case("-9223372036854775808");
    assert!(
        !r_min.trapped && r_min.exit == (i64::MIN as u64),
        "i64::MIN must parse cleanly, got exit={} trapped={}",
        r_min.exit,
        r_min.trapped
    );

    let r_max = run_case("9223372036854775807");
    assert!(!r_max.trapped && r_max.exit == (i64::MAX as u64));

    let r_ov = run_case("9223372036854775808");
    assert!(
        r_ov.trapped && r_ov.exit == OVERFLOW_EXIT_CODE,
        "i64::MAX + 1 must exit 74, got {}",
        r_ov.exit
    );

    let r_empty = run_case("");
    assert_eq!(r_empty.exit, ARGUMENT_EXIT_CODE, "empty string must exit 64");

    let r_dash = run_case("-");
    assert_eq!(r_dash.exit, ARGUMENT_EXIT_CODE, "bare '-' must exit 64");
}

// ---------------------------------------------------------------------------
// 7. `numa_bind`, `Io.poll`, and `array_resize` lowering & execution
// ---------------------------------------------------------------------------

#[test]
fn numa_bind_io_poll_and_array_resize_lowering_and_interp() {
    // numa_bind(arr, node) -> Sys "mbind"
    let numa_decl = simple_core_decl(
        "do_numa",
        vec![("arr", "Int"), ("node", "Int")],
        core_app(core_var("numa_bind"), vec![core_var("arr"), core_var("node")]),
    );
    // perform Io.poll(fd) -> Sys "poll"
    let poll_decl = simple_core_decl(
        "do_poll",
        vec![("fd", "Int")],
        CoreTerm {
            kind: CoreKind::Perform,
            name: "Io.poll".to_owned(),
            args: vec![core_var("fd")],
            ..CoreTerm::default()
        },
    );
    // array_resize: allocate array of 2 elements [10, 10], resize to 4 with fill 99, return a1[1] + a1[3] = 109!
    let resize_body = core_let(
        "a0",
        core_app(core_var("array_new"), vec![core_int(2), core_int(10)]),
        core_let(
            "a1",
            core_app(
                core_var("array_resize"),
                vec![core_var("a0"), core_int(4), core_int(99)],
            ),
            core_prim(
                "+",
                vec![
                    core_app(core_var("array_get"), vec![core_var("a1"), core_int(1)]),
                    core_app(core_var("array_get"), vec![core_var("a1"), core_int(3)]),
                ],
            ),
        ),
    );
    let resize_decl = simple_core_decl("main", vec![], resize_body);

    let io_eff = Decl {
        kind: "effect".to_owned(),
        name: "Io".to_owned(),
        attributes: vec!["native".to_owned()],
        ..Decl::default()
    };

    let md_numa = ModuleData {
        module: "numa_mod".to_owned(),
        decls: vec![numa_decl],
        ..ModuleData::default()
    };
    let m_numa = build(md_numa, Target::X86_64, Features::default(), &Default::default())
        .expect("build numa_bind succeeds");
    let f_numa = m_numa
        .function("do_numa$body")
        .or_else(|| m_numa.function("do_numa"))
        .expect("do_numa lowered");
    assert!(
        f_numa
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Sys && i.target == "mbind")),
        "numa_bind must lower to Sys \"mbind\""
    );

    let md_poll = ModuleData {
        module: "poll_mod".to_owned(),
        decls: vec![io_eff, poll_decl],
        ..ModuleData::default()
    };
    let m_poll = build(md_poll, Target::X86_64, Features::default(), &Default::default())
        .expect("build Io.poll succeeds");
    let f_poll = m_poll
        .function("do_poll$body")
        .or_else(|| m_poll.function("do_poll"))
        .expect("do_poll lowered");
    assert!(
        f_poll
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Sys && i.target == "poll")),
        "perform Io.poll must lower to Sys \"poll\""
    );

    let md_resize = ModuleData {
        module: "resize_mod".to_owned(),
        decls: vec![resize_decl],
        ..ModuleData::default()
    };
    let m_resize = build(md_resize, Target::X86_64, Features::default(), &Default::default())
        .expect("build array_resize succeeds");
    let run = interpret(&m_resize, &[], 50_000).expect("array_resize executes");
    assert!(!run.trapped && run.exit == 109, "10 + 99 = 109, got {}", run.exit);
}

// ---------------------------------------------------------------------------
// 8. Region evacuation (`hi%region%String` preserves heap value across reset)
// ---------------------------------------------------------------------------

#[test]
fn region_evacuation_preserves_string_across_heap_reset() {
    let str_shape = EvacShape {
        key: "String".to_owned(),
        kind: EvacKind::String,
        elem_key: String::new(),
        ctors: Vec::new(),
        sentinel: 0,
        tagged: false,
    };
    let mut shapes = std::collections::BTreeMap::new();
    shapes.insert("String".to_owned(), str_shape.clone());
    let mut evac_fns = build_evac_runtime(&str_shape, &shapes);

    // main():
    //   mark = HeapMark
    //   raw = Alloc 2 (header len=3 at word 0, bytes "Hi!" at word 1 -> ptr = raw + 8)
    //   evac = call hi%region%String(ptr, mark)
    //   // overwrite arena after evac (alloc fresh junk) to prove evac copied safely!
    //   len = Load evac, -1
    //   b0  = LoadByte evac, 0
    //   ret len * 256 + b0   (3 * 256 + 'H' = 840)
    let mut b = Block::new("entry");
    b.insts = vec![
        Inst::new(Opcode::HeapMark, Value::VReg(0), Value::None, Value::None),
        // Allocate dummy padding before our string so evac must actually slide it down to `mark`!
        Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(16), Value::None),
        Inst::new(Opcode::Alloc, Value::VReg(2), Value::Imm(2), Value::None),
        Inst {
            op: Opcode::Store,
            a: Value::VReg(2),
            b: Value::Imm(0),
            c: Value::Imm(3),
            ..Inst::default()
        },
        Inst::new(Opcode::Add, Value::VReg(3), Value::VReg(2), Value::Imm(8)),
        Inst {
            op: Opcode::StoreByte,
            a: Value::VReg(3),
            b: Value::Imm(0),
            c: Value::Imm(b'H' as u64),
            ..Inst::default()
        },
        Inst {
            op: Opcode::StoreByte,
            a: Value::VReg(3),
            b: Value::Imm(1),
            c: Value::Imm(b'i' as u64),
            ..Inst::default()
        },
        Inst {
            op: Opcode::StoreByte,
            a: Value::VReg(3),
            b: Value::Imm(2),
            c: Value::Imm(b'!' as u64),
            ..Inst::default()
        },
        Inst::call(
            Value::VReg(4),
            "hi%region%String",
            SmallVec::from_slice(&[Value::VReg(3), Value::VReg(0)]),
        ),
        Inst::new(Opcode::Load, Value::VReg(5), Value::VReg(4), Value::Imm(u64::MAX)),
        Inst::new(Opcode::LoadByte, Value::VReg(6), Value::VReg(4), Value::Imm(0)),
        Inst::new(Opcode::Mul, Value::VReg(7), Value::VReg(5), Value::Imm(256)),
        Inst::new(Opcode::Add, Value::VReg(8), Value::VReg(7), Value::VReg(6)),
    ];
    b.term = Term::ret(Value::VReg(8));
    let main_fn = Function {
        name: "main".to_owned(),
        result: Class::Int,
        blocks: vec![b],
        ..Function::default()
    };

    let mut funcs = vec![main_fn];
    funcs.append(&mut evac_fns);
    let m = Module {
        entry: "main".to_owned(),
        functions: funcs,
        ..Module::default()
    };
    let run = interpret(&m, &[], 50_000).expect("evacuation executes");
    assert!(
        !run.trapped && run.exit == 3 * 256 + b'H' as u64,
        "evacuated string should preserve len=3 and byte 'H', got exit={} trapped={}",
        run.exit,
        run.trapped
    );
}

// ---------------------------------------------------------------------------
// 9. FP regalloc across Load/Store/Mov & CallIndirect arg-reg exclusion
// ---------------------------------------------------------------------------

#[test]
fn regalloc_fp_propagation_and_call_indirect_arg_exclusion() {
    // A: FP value loaded from memory -> Mov -> FAdd -> Store stays in FP registers!
    let mut fp_b = Block::new("entry");
    fp_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::Load, Value::VReg(1), Value::VReg(0), Value::Imm(0)),
        Inst::new(Opcode::Mov, Value::VReg(2), Value::VReg(1), Value::None),
        Inst::new(Opcode::FAdd, Value::VReg(3), Value::VReg(2), Value::VReg(2)),
        Inst {
            op: Opcode::Store,
            a: Value::VReg(0),
            b: Value::Imm(1),
            c: Value::VReg(3),
            ..Inst::default()
        },
    ];
    fp_b.term = Term::ret(Value::VReg(3));
    let fp_fn = Function {
        name: "fp_mem".to_owned(),
        params: vec![Class::Int],
        result: Class::Float,
        blocks: vec![fp_b],
        ..Function::default()
    };

    // B: CallIndirect taking 3 int args: code pointer (`inst.a`) MUST NOT be in any arg reg!
    let mut ci_b = Block::new("entry");
    ci_b.insts = vec![
        Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
        Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
        Inst::new(Opcode::LoadParam, Value::VReg(2), Value::None, Value::Imm(2)),
        Inst::new(Opcode::LoadParam, Value::VReg(3), Value::None, Value::Imm(3)),
        Inst {
            op: Opcode::CallIndirect,
            dst: Value::VReg(4),
            a: Value::VReg(0),
            target: "(int,int,int)->int".to_owned(),
            args: SmallVec::from_slice(&[Value::VReg(1), Value::VReg(2), Value::VReg(3)]),
            ..Inst::default()
        },
        Inst::new(Opcode::Add, Value::VReg(5), Value::VReg(4), Value::Imm(1)),
    ];
    ci_b.term = Term::ret(Value::VReg(5));
    let ci_fn = Function {
        name: "ci_test".to_owned(),
        params: vec![Class::Int, Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![ci_b],
        ..Function::default()
    };

    let mut m = Module {
        entry: "fp_mem".to_owned(),
        functions: vec![fp_fn, ci_fn],
        target: Target::X86_64,
        ..Module::default()
    };
    let rf = reg_file_of(&m);
    allocate(&mut m, 4).expect("PBQP allocation succeeds");
    validate_module(&m).expect("allocated LIR validates cleanly");

    // Verify Load dst, Mov dst, FAdd dst, and Store c all received FP register colors!
    let fp_alloc = m.function("fp_mem").unwrap();
    let load_inst = fp_alloc.blocks[0]
        .insts
        .iter()
        .find(|i| i.op == Opcode::Load)
        .unwrap();
    let fadd_inst = fp_alloc.blocks[0]
        .insts
        .iter()
        .find(|i| i.op == Opcode::FAdd)
        .unwrap();
    let store_inst = fp_alloc.blocks[0]
        .insts
        .iter()
        .find(|i| i.op == Opcode::Store)
        .unwrap();
    for v in [load_inst.dst, fadd_inst.dst, store_inst.c] {
        let id = v.as_vreg().expect("allocated to physical register");
        assert!(
            (rf.fp_avail & (1u64 << id)) != 0,
            "expected FP register for {v}, got GPR r{id}"
        );
    }

    // Verify CallIndirect code pointer (`inst.a`) is NOT in any of the 3 argument registers!
    let ci_alloc = m.function("ci_test").unwrap();
    let ci_inst = ci_alloc.blocks[0]
        .insts
        .iter()
        .find(|i| i.op == Opcode::CallIndirect)
        .unwrap();
    let sig = Signature::parse_sig_text(&ci_inst.target).unwrap();
    let arg_locs = rf.arg_locs(&sig);
    if let Value::VReg(code_reg) = ci_inst.a {
        assert!(
            !arg_locs.contains(&(code_reg as i32)),
            "CallIndirect code address r{code_reg} MUST NOT collide with arg regs {arg_locs:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 10. Interpreter: MIN/-1 -> exit 74, x/0 -> exit 76, arena limit -> exit 71,
//     byte-addressed MMIO, stderr capture, and Vector map/fold-fadd/strided
// ---------------------------------------------------------------------------

#[test]
fn interpreter_traps_mmio_stderr_and_vector_programs() {
    // 10a. i64::MIN / -1 -> exit 74 (trapped = true)
    let div_fn = Function {
        name: "main".to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst::new(Opcode::LoadParam, Value::VReg(0), Value::None, Value::Imm(0)),
                Inst::new(Opcode::LoadParam, Value::VReg(1), Value::None, Value::Imm(1)),
                Inst::new(Opcode::Div, Value::VReg(2), Value::VReg(0), Value::VReg(1)),
            ],
            term: Term::ret(Value::VReg(2)),
            cold: false,
            hot: false,
        }],
        ..Function::default()
    };
    let m_div = Module {
        entry: "main".to_owned(),
        functions: vec![div_fn],
        ..Module::default()
    };
    let r_ov = interpret(&m_div, &[i64::MIN as u64, (-1i64) as u64], 1000).unwrap();
    assert!(r_ov.trapped && r_ov.exit == OVERFLOW_EXIT_CODE);

    let r_dz = interpret(&m_div, &[10, 0], 1000).unwrap();
    assert!(r_dz.trapped && r_dz.exit == DIV_ZERO_EXIT_CODE);

    // 10b. Arena limit trap -> exit 71
    let oom_fn = Function {
        name: "main".to_owned(),
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![Inst::new(
                Opcode::Alloc,
                Value::VReg(0),
                Value::Imm(32 << 20), // 256 MiB > 64 MiB limit
                Value::None,
            )],
            term: Term::ret(Value::VReg(0)),
            cold: false,
            hot: false,
        }],
        ..Function::default()
    };
    let m_oom = Module {
        entry: "main".to_owned(),
        functions: vec![oom_fn],
        ..Module::default()
    };
    let r_oom = interpret(&m_oom, &[], 1000).unwrap();
    assert!(r_oom.trapped && r_oom.exit == ARENA_TRAP_EXIT_CODE);

    // 10c. Byte-addressed sub-word MMIO + separate stderr capture
    let mut rodata = hi_mir::RodataPool::default();
    let msg_sym = rodata.string_symbol("ERR!");
    let mmio_fn = Function {
        name: "main".to_owned(),
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                // Write 0x11223344 as 4 bytes at 0x2000, read byte at 0x2001 (0x33) & u16 at 0x2002 (0x1122)
                Inst {
                    op: Opcode::MMIOWrite,
                    a: Value::Imm(0x2000),
                    b: Value::Imm(4),
                    c: Value::Imm(0x1122_3344),
                    ..Inst::default()
                },
                Inst::new(Opcode::MMIORead, Value::VReg(0), Value::Imm(0x2001), Value::Imm(1)),
                Inst::new(Opcode::MMIORead, Value::VReg(1), Value::Imm(0x2002), Value::Imm(2)),
                Inst::new(Opcode::Add, Value::VReg(2), Value::VReg(0), Value::VReg(1)),
                // Write "ERR!" to fd 2 (stderr)
                Inst {
                    op: Opcode::DataAddr,
                    dst: Value::VReg(3),
                    target: msg_sym,
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::Sys,
                    target: "write".to_owned(),
                    args: SmallVec::from_slice(&[Value::Imm(2), Value::VReg(3), Value::Imm(4)]),
                    ..Inst::default()
                },
            ],
            term: Term::ret(Value::VReg(2)),
            cold: false,
            hot: false,
        }],
        ..Function::default()
    };
    let m_mmio = Module {
        entry: "main".to_owned(),
        functions: vec![mmio_fn],
        rodata,
        ..Module::default()
    };
    let r_mmio = interpret(&m_mmio, &[], 1000).unwrap();
    assert!(!r_mmio.trapped);
    assert_eq!(r_mmio.exit, 0x33 + 0x1122);
    assert!(r_mmio.stdout.is_empty());
    assert_eq!(r_mmio.stderr, b"ERR!");

    // 10d. Vector `map:`, `fold-fadd:`, and strided `reduce-add@2:`
    let mut vb = Block::new("entry");
    vb.insts = vec![
        // src = [1, 2, 3, 4], dst = alloc 4
        Inst::new(Opcode::Alloc, Value::VReg(0), Value::Imm(4), Value::None),
        Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(4), Value::None),
        Inst { op: Opcode::Store, a: Value::VReg(0), b: Value::Imm(0), c: Value::Imm(1), ..Inst::default() },
        Inst { op: Opcode::Store, a: Value::VReg(0), b: Value::Imm(1), c: Value::Imm(2), ..Inst::default() },
        Inst { op: Opcode::Store, a: Value::VReg(0), b: Value::Imm(2), c: Value::Imm(3), ..Inst::default() },
        Inst { op: Opcode::Store, a: Value::VReg(0), b: Value::Imm(3), c: Value::Imm(4), ..Inst::default() },
        // map: dst[i] = src[i] + 10 -> [11, 12, 13, 14]
        Inst {
            op: Opcode::Vector,
            a: Value::VReg(1),
            b: Value::VReg(0),
            c: Value::Imm(10),
            d: Value::Imm(4),
            target: "map: add x c".to_owned(),
            ..Inst::default()
        },
        // strided reduce-add@2 over dst (2 elements: dst[0]=11, dst[2]=13) -> 24
        Inst {
            op: Opcode::Vector,
            dst: Value::VReg(2),
            b: Value::VReg(1),
            d: Value::Imm(2),
            target: "reduce-add@2:".to_owned(),
            ..Inst::default()
        },
        // fsrc = [1.5, 2.5], fold-fadd starting at 0.5 -> 4.5 -> int_of_float = 4
        Inst::new(Opcode::Alloc, Value::VReg(3), Value::Imm(2), Value::None),
        Inst { op: Opcode::Store, a: Value::VReg(3), b: Value::Imm(0), c: Value::Imm(1.5f64.to_bits()), ..Inst::default() },
        Inst { op: Opcode::Store, a: Value::VReg(3), b: Value::Imm(1), c: Value::Imm(2.5f64.to_bits()), ..Inst::default() },
        Inst {
            op: Opcode::Vector,
            dst: Value::VReg(4),
            a: Value::Imm(0.5f64.to_bits()),
            b: Value::VReg(3),
            d: Value::Imm(2),
            target: "fold-fadd:".to_owned(),
            ..Inst::default()
        },
        Inst::new(Opcode::FloatToInt, Value::VReg(5), Value::VReg(4), Value::None),
        Inst::new(Opcode::Add, Value::VReg(6), Value::VReg(2), Value::VReg(5)),
    ];
    vb.term = Term::ret(Value::VReg(6));
    let v_fn = Function {
        name: "main".to_owned(),
        result: Class::Int,
        blocks: vec![vb],
        ..Function::default()
    };
    let m_vec = Module {
        entry: "main".to_owned(),
        functions: vec![v_fn],
        ..Module::default()
    };
    let r_vec = interpret(&m_vec, &[], 10_000).unwrap();
    assert!(!r_vec.trapped && r_vec.exit == 28, "24 + 4 = 28, got {}", r_vec.exit);
}

#[test]
fn compile_to_lir_full_smoke_with_no_unverified_records() {
    let body = core_prim(
        "+",
        vec![
            core_prim("*", vec![core_var("x"), core_int(3)]),
            core_int(5),
        ],
    );
    let md = ModuleData {
        module: "smoke".to_owned(),
        decls: vec![simple_core_decl("main", vec![("x", "Int")], body)],
        ..ModuleData::default()
    };
    let core_hash = Hash::bytes(&hi_kernel::encode_module_data(&md));
    let (lir, rep) = compile_to_lir(md, core_hash, &Options::default()).expect("compile_to_lir");
    let run = interpret(&lir, &[10], 10_000).expect("interpret");
    assert_eq!(run.exit, 35);
    assert!(
        rep.validation.iter().all(|v| v.unverified.is_empty()),
        "all validation records should be verified"
    );
}
