//! Comprehensive End-to-End Verification Suite for `hi-encode`:
//! - Encodes & validates (L1 structural decode + L2 `machine-value-graph` +
//!   `validate_cf_protect` + `all_claim_checkers()` ReflCert verification) ALL 5
//!   `benchmarks/*.hi` (`collatz`, `fib_iter`, `bitops_hash`, `array_reduce`, `matmul`)
//!   across:
//!   - x86-64 (`x86-64`, `x86-64-v3`, `x86-64-v3,+ibt`)
//!   - AArch64 (`armv8-a`, `armv8.9-a`)
//!   - RISC-V 64 (`rv64gc`, `rva23u64`)
//!   - WebAssembly (`wasm32-wasi`, `wasm32-wasi-threads`, `wasm64-wasi` via `wasmparser::Validator`)
//! - Encodes & validates `testdata/operators.hi` on eBPF (`bpfel-unknown-none`)
//! - Verifies CET/IBT `endbr64` landing-pad discipline on address-taken x86-64 functions
//! - Verifies 100% byte-identical `obj.text` determinism between Rayon 1-thread vs 4-thread pools!

use std::path::PathBuf;
use std::time::Instant;

use hi_encode::{
    all_claim_checkers, emit, encode_object, validate_cf_protect, validate_machine,
    validate_wasm_binary,
};
use hi_hash::Hash;
use hi_mir::{
    Block, Class, Features, Function, Inst, Module, Opcode, Options, Report, Target, Term, Value,
    fixed_features, parse_cpu, parse_target,
};

const BENCHMARKS: &[&str] = &[
    "collatz",
    "fib_iter",
    "bitops_hash",
    "array_reduce",
    "matmul",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn elaborate_file(rel_path: &str) -> (hi_kernel::ModuleData, Hash) {
    let path = repo_root().join(rel_path);
    let src = std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    let file_hash = Hash::bytes(&src);
    let core_mod = hi_core::elaborate(&src, file_hash)
        .unwrap_or_else(|e| panic!("elaborate {rel_path} failed: {e}"));
    let md = hi_kernel::check_and_decode(&core_mod)
        .unwrap_or_else(|e| panic!("kernel check {rel_path} failed: {e}"));
    let (md_opt, _mid_rep) =
        hi_core::midend(md).unwrap_or_else(|e| panic!("midend {rel_path} failed: {e}"));
    let post_hash = Hash::bytes(&hi_kernel::encode_module_data(&md_opt));
    (md_opt, post_hash)
}

fn make_opts(triple: &str, cpu_spec: &str, opt: u8) -> Options {
    let target = parse_target(triple).unwrap_or_else(|e| panic!("parse_target {triple}: {e}"));
    let cpu = if cpu_spec.is_empty() {
        fixed_features(triple)
    } else {
        parse_cpu::<fn() -> Result<Features, hi_mir::MirError>>(target, cpu_spec, None)
            .unwrap_or_else(|e| panic!("parse_cpu {cpu_spec}: {e}"))
    };
    Options {
        target,
        cpu,
        opt,
        ..Options::default()
    }
}

fn verify_all_certs(label: &str, report: &Report) {
    let checkers = all_claim_checkers();
    assert!(
        !report.validation.is_empty(),
        "{label}: expected non-empty validation records"
    );
    for rec in &report.validation {
        let cert = rec.to_refl_cert(Hash::bytes(rec.function.as_bytes()));
        let mut by_digest = hi_base::det_map();
        for (c, p) in rec.claims.iter().zip(&rec.proofs) {
            if !c.proof.is_zero() {
                by_digest.insert(c.proof, p.as_slice());
            }
        }
        cert.verify(|h| by_digest.get(&h).copied(), Some(&checkers))
            .unwrap_or_else(|e| {
                panic!(
                    "{label}: ReflCert verify failed for pass={} fn={}: {e}",
                    rec.pass, rec.function
                )
            });
    }
}

fn run_matrix(triple: &str, cpu_spec: &str, opt: u8, require_l2: bool) {
    let engine = hi_query::Engine::new(std::sync::Arc::new(hi_query::Store::in_memory()));
    let opts = make_opts(triple, cpu_spec, opt);
    let t0 = Instant::now();
    let mut total_proved = 0usize;
    let mut total_decoded = 0usize;
    let mut total_bytes = 0usize;

    for &bench in BENCHMARKS {
        let (md, core_hash) = elaborate_file(&format!("benchmarks/{bench}.hi"));
        let (obj, report) = emit(md, core_hash, opts.clone(), &engine).unwrap_or_else(|e| {
            panic!("{bench} [{triple} / {cpu_spec} -O{opt}] emit failed: {e}")
        });
        assert!(
            !obj.text.is_empty(),
            "{bench} [{triple}/{cpu_spec}]: encoded text must be non-empty"
        );
        if matches!(opts.target, Target::Wasm32 | Target::Wasm64) {
            validate_wasm_binary(&obj.text).unwrap_or_else(|e| {
                panic!("{bench} [{triple}]: independent wasmparser validation failed: {e}")
            });
        }
        verify_all_certs(&format!("{bench}[{triple}/{cpu_spec}]"), &report);

        total_proved += report.machine_proved.len();
        total_decoded += report.machine_decoded.len();
        total_bytes += obj.text.len();

        let gaps: Vec<String> = report
            .machine_decoded
            .iter()
            .map(|g| format!("{}({})", g.function, g.reason))
            .collect();
        eprintln!(
            "  [{triple:>20} | {cpu_spec:>14} | -O{opt}] {bench:<14} text={:>6}B  proved={} {:?}  l1={} {:?}",
            obj.text.len(),
            report.machine_proved.len(),
            report.machine_proved,
            report.machine_decoded.len(),
            gaps,
        );
    }
    eprintln!(
        "SUMMARY [{triple} | {cpu_spec} | -O{opt}]: {total_bytes}B total, L2 proved={total_proved}, L1 decoded={total_decoded}, elapsed={:?}",
        t0.elapsed()
    );
    if require_l2 {
        assert!(
            total_proved > 0,
            "[{triple}/{cpu_spec} -O{opt}]: expected L2 machine-value-graph proofs across benchmarks"
        );
    }
}

#[test]
fn benchmarks_x86_64_baseline() {
    run_matrix("x86_64-unknown-linux-gnu", "x86-64", 4, true);
}

#[test]
fn benchmarks_x86_64_v3() {
    run_matrix("x86_64-unknown-linux-gnu", "x86-64-v3", 4, true);
}

#[test]
fn benchmarks_x86_64_v3_ibt() {
    run_matrix("x86_64-unknown-linux-gnu", "x86-64-v3,+ibt", 4, true);
}

#[test]
fn benchmarks_aarch64_v8() {
    run_matrix("aarch64-unknown-linux-gnu", "armv8-a", 4, true);
}

#[test]
fn benchmarks_aarch64_v8_9() {
    run_matrix("aarch64-unknown-linux-gnu", "armv8.9-a", 4, true);
}

#[test]
fn benchmarks_riscv64_gc() {
    run_matrix("riscv64-unknown-linux-gnu", "rv64gc", 4, true);
}

#[test]
fn benchmarks_riscv64_rva23() {
    run_matrix("riscv64-unknown-linux-gnu", "rva23u64", 4, true);
}

#[test]
fn benchmarks_wasm32_wasi() {
    run_matrix("wasm32-wasi", "", 0, true);
    run_matrix("wasm32-wasi", "", 4, false);
}

#[test]
fn benchmarks_wasm32_wasi_threads() {
    run_matrix("wasm32-wasi-threads", "", 0, true);
    run_matrix("wasm32-wasi-threads", "", 4, false);
}

#[test]
fn benchmarks_wasm64_wasi() {
    run_matrix("wasm64-wasi", "", 0, true);
    run_matrix("wasm64-wasi", "", 4, false);
}

#[test]
fn testdata_operators_bpf() {
    let engine = hi_query::Engine::new(std::sync::Arc::new(hi_query::Store::in_memory()));
    let (md, core_hash) = elaborate_file("testdata/operators.hi");
    let mut total_proved = 0usize;
    for opt in [0u8, 4] {
        let opts = make_opts("bpfel-unknown-none", "", opt);
        let t0 = Instant::now();
        let (obj, report) = emit(md.clone(), core_hash, opts, &engine)
            .unwrap_or_else(|e| panic!("operators.hi [bpf -O{opt}] emit failed: {e}"));
        assert!(!obj.text.is_empty(), "bpf text must be non-empty");
        assert_eq!(obj.text.len() % 8, 0, "bpf instructions are 8-byte aligned");
        verify_all_certs(&format!("operators[bpf -O{opt}]"), &report);
        total_proved += report.machine_proved.len();
        eprintln!(
            "  [bpfel-unknown-none | -O{opt}] operators.hi text={}B funcs={} proved={} {:?} l1={} {:?} ({:?})",
            obj.text.len(),
            obj.funcs.len(),
            report.machine_proved.len(),
            report.machine_proved,
            report.machine_decoded.len(),
            report
                .machine_decoded
                .iter()
                .map(|g| format!("{}({})", g.function, g.reason))
                .collect::<Vec<_>>(),
            t0.elapsed(),
        );
    }
    assert!(
        total_proved > 0,
        "expected eBPF L2 machine-value-graph proofs on operators.hi"
    );
}

#[test]
fn x86_64_ibt_landing_pads_and_cf_protect() {
    // Build a minimal allocated x86-64 LIR module with an address-taken callee
    // invoked via `Opcode::FuncAddr` + `Opcode::CallIndirect`.
    let callee = Function {
        name: "target_fn".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst {
                    op: Opcode::LoadParam,
                    dst: Value::VReg(7), // rdi
                    b: Value::Imm(0),
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::Add,
                    dst: Value::VReg(0), // rax
                    a: Value::VReg(7),
                    b: Value::Imm(42),
                    ..Inst::default()
                },
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };

    let caller = Function {
        name: "caller_fn".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst {
                    op: Opcode::LoadParam,
                    dst: Value::VReg(7), // rdi
                    b: Value::Imm(0),
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::FuncAddr,
                    dst: Value::VReg(10), // r10
                    target: "target_fn".to_owned(),
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::CallIndirect,
                    dst: Value::VReg(0), // rax
                    a: Value::VReg(10),
                    args: smallvec::smallvec![Value::VReg(7)],
                    target: "(int) -> int".to_owned(),
                    ..Inst::default()
                },
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };

    // With IBT enabled: `target_fn` MUST start with ENDBR64 (f3 0f 1e fa), `caller_fn` MUST NOT.
    let m_ibt = Module {
        target: Target::X86_64,
        cpu: Features::IBT,
        functions: vec![caller.clone(), callee.clone()],
        ..Module::default()
    };
    let obj_ibt = encode_object(&m_ibt).expect("encode with IBT");
    let target_fm = obj_ibt
        .funcs
        .iter()
        .find(|f| f.name == "target_fn")
        .unwrap();
    assert_eq!(
        &obj_ibt.text[target_fm.offset..target_fm.offset + 4],
        &[0xf3, 0x0f, 0x1e, 0xfa],
        "address-taken target_fn must start with endbr64 under +ibt"
    );
    let caller_fm = obj_ibt
        .funcs
        .iter()
        .find(|f| f.name == "caller_fn")
        .unwrap();
    assert_ne!(
        &obj_ibt.text[caller_fm.offset..caller_fm.offset + 4],
        &[0xf3, 0x0f, 0x1e, 0xfa],
        "non-address-taken caller_fn must not start with endbr64"
    );

    let mut rep_ibt = Report::default();
    validate_machine(&m_ibt, &obj_ibt, &mut rep_ibt).expect("validate_machine IBT");
    validate_cf_protect(&m_ibt, &obj_ibt, &mut rep_ibt).expect("validate_cf_protect IBT");
    verify_all_certs("ibt_test", &rep_ibt);

    // Negative check: stripping ENDBR64 from target_fn under +ibt must fail validate_cf_protect.
    let mut bad_obj = obj_ibt.clone();
    bad_obj.text[target_fm.offset..target_fm.offset + 4].copy_from_slice(&[0x90, 0x90, 0x90, 0x90]);
    let mut bad_rep = Report::default();
    assert!(
        validate_cf_protect(&m_ibt, &bad_obj, &mut bad_rep).is_err(),
        "validate_cf_protect must reject missing entry endbr64 under +ibt"
    );

    // Without IBT: neither function has ENDBR64.
    let m_no_ibt = Module {
        target: Target::X86_64,
        cpu: Features::empty(),
        functions: vec![caller, callee],
        ..Module::default()
    };
    let obj_no_ibt = encode_object(&m_no_ibt).expect("encode without IBT");
    let mut rep_no_ibt = Report::default();
    validate_machine(&m_no_ibt, &obj_no_ibt, &mut rep_no_ibt).expect("validate_machine no-IBT");
    validate_cf_protect(&m_no_ibt, &obj_no_ibt, &mut rep_no_ibt)
        .expect("validate_cf_protect no-IBT");
}

#[test]
fn strict_conformance_all_7_targets() {
    let engine = hi_query::Engine::new(std::sync::Arc::new(hi_query::Store::in_memory()));
    let strict_targets: &[(&str, &str, bool, &str)] = &[
        ("x86_64-unknown-linux-gnu", "x86-64", false, "testdata/fact.hi"),
        ("x86_64-unknown-none-elf", "x86-64", true, "testdata/fact.hi"),
        ("aarch64-unknown-linux-gnu", "armv8-a", false, "testdata/fact.hi"),
        ("riscv64-unknown-linux-gnu", "rv64gc", false, "testdata/fact.hi"),
        ("wasm32-wasi", "", false, "testdata/fact.hi"),
        ("wasm64-wasi", "", false, "testdata/fact.hi"),
        ("bpfel-unknown-none", "", false, "testdata/operators.hi"),
    ];
    for &(triple, cpu, freestanding, prog) in strict_targets {
        let (md, core_hash) = elaborate_file(prog);
        let mut opts = make_opts(triple, cpu, 4);
        opts.freestanding = freestanding;
        let (obj, report) = emit(md, core_hash, opts, &engine)
            .unwrap_or_else(|e| panic!("{prog} [{triple}] emit failed: {e}"));
        verify_all_certs(&format!("strict[{triple} {prog}]"), &report);
        eprintln!(
            "  [STRICT_TARGET {triple:>25}] {prog:<22} text={:>5}B proved={} {:?} gaps={:?}",
            obj.text.len(),
            report.machine_proved.len(),
            report.machine_proved,
            report.machine_decoded,
        );
        assert!(
            report.machine_decoded.is_empty(),
            "STRICT_TARGET {triple} ({prog}): expected 100% L2 proved (machine_decoded empty), got {:?}",
            report.machine_decoded
        );
        assert!(
            !report.machine_proved.is_empty(),
            "STRICT_TARGET {triple} ({prog}): expected non-empty machine_proved"
        );
    }
}

#[test]
fn x86_64_strict_l2_proved_array_matmul_floats() {
    let engine = hi_query::Engine::new(std::sync::Arc::new(hi_query::Store::in_memory()));
    let programs = [
        "benchmarks/array_reduce.hi",
        "benchmarks/matmul.hi",
        "testdata/floats.hi",
    ];
    let profiles = ["x86-64", "x86-64-v3", "x86-64-v3,+ibt"];
    for &prog in &programs {
        let (md, core_hash) = elaborate_file(prog);
        for &cpu in &profiles {
            for opt in [0u8, 4] {
                let opts = make_opts("x86_64-unknown-linux-gnu", cpu, opt);
                let (obj, report) = emit(md.clone(), core_hash, opts, &engine)
                    .unwrap_or_else(|e| panic!("{prog} [x86_64/{cpu} -O{opt}] emit failed: {e}"));
                verify_all_certs(&format!("{prog}[{cpu} -O{opt}]"), &report);
                eprintln!(
                    "  [strict x86_64 | {cpu:>14} | -O{opt}] {prog:<28} text={:>5}B proved={} {:?} gaps={:?}",
                    obj.text.len(),
                    report.machine_proved.len(),
                    report.machine_proved,
                    report.machine_decoded,
                );
                assert!(
                    report.machine_decoded.is_empty(),
                    "{prog} [{cpu} -O{opt}]: expected 100% L2 proved (machine_decoded empty), got {:?}",
                    report.machine_decoded
                );
                assert!(
                    !report.machine_proved.is_empty(),
                    "{prog} [{cpu} -O{opt}]: expected non-empty machine_proved"
                );
            }
        }
    }
}

#[test]
fn rayon_1_vs_4_threads_byte_identical_determinism() {
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let engine = hi_query::Engine::new(std::sync::Arc::new(hi_query::Store::in_memory()));

    let targets: &[(&str, &str)] = &[
        ("x86_64-unknown-linux-gnu", "x86-64-v3"),
        ("aarch64-unknown-linux-gnu", "armv8.9-a"),
        ("riscv64-unknown-linux-gnu", "rva23u64"),
        ("wasm32-wasi", ""),
        ("wasm64-wasi", ""),
    ];

    for &bench in BENCHMARKS {
        let (md, core_hash) = elaborate_file(&format!("benchmarks/{bench}.hi"));
        for &(triple, cpu) in targets {
            let opts = make_opts(triple, cpu, 4);
            let (obj1, rep1) = pool1.install(|| {
                emit(md.clone(), core_hash, opts.clone(), &engine).unwrap()
            });
            let (obj4, rep4) = pool4.install(|| {
                emit(md.clone(), core_hash, opts.clone(), &engine).unwrap()
            });
            assert_eq!(
                obj1.text, obj4.text,
                "{bench} [{triple}/{cpu}]: obj.text differs between 1 and 4 Rayon threads!"
            );
            assert_eq!(
                obj1.funcs, obj4.funcs,
                "{bench} [{triple}/{cpu}]: obj.funcs differs between 1 and 4 Rayon threads!"
            );
            assert_eq!(
                obj1.relocs, obj4.relocs,
                "{bench} [{triple}/{cpu}]: obj.relocs differs between 1 and 4 Rayon threads!"
            );
            assert_eq!(
                rep1.machine_proved, rep4.machine_proved,
                "{bench} [{triple}/{cpu}]: machine_proved differs between 1 and 4 Rayon threads!"
            );
            assert_eq!(
                rep1.machine_decoded, rep4.machine_decoded,
                "{bench} [{triple}/{cpu}]: machine_decoded differs between 1 and 4 Rayon threads!"
            );
        }
    }

    // Also verify determinism for eBPF on testdata/operators.hi.
    let (md_bpf, h_bpf) = elaborate_file("testdata/operators.hi");
    let opts_bpf = make_opts("bpfel-unknown-none", "", 4);
    let (bpf1, _) = pool1.install(|| emit(md_bpf.clone(), h_bpf, opts_bpf.clone(), &engine).unwrap());
    let (bpf4, _) = pool4.install(|| emit(md_bpf, h_bpf, opts_bpf, &engine).unwrap());
    assert_eq!(bpf1.text, bpf4.text, "operators.hi [bpf]: obj.text non-deterministic");
}
