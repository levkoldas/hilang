//! End-to-end verification tests across ALL 5 real HILANG benchmarks
//! (`collatz`, `fib_iter`, `bitops_hash`, `array_reduce`, `matmul`):
//! - Elaborate -> Kernel check -> CORE mid-end -> MIR lower -> Optimize (`--opt=0` vs `--opt=4`)
//!   -> SSA destruction -> Schedule -> Regalloc (IRC & PBQP) -> Rideau-Leroy check -> LIR validate
//! - Execute `--opt=0` MIR, `--opt=4` MIR, AND post-regalloc LIR (`interpret_lir` with clobber check)
//! - Assert identical exit codes AND significant dynamic step/instruction reductions at `--opt=4`
//! - Assert byte-identical determinism between 1-thread and multi-thread Rayon pools!

use std::path::PathBuf;
use std::time::Instant;

use hi_hash::Hash;
use hi_mir::{
    Features, Options, Target, claim_checkers, compile_to_lir, format_module, interpret,
    interpret_lir, lower, parse_cpu,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn benchmark_path(name: &str) -> PathBuf {
    repo_root().join("benchmarks").join(format!("{name}.hi"))
}

fn elaborate_benchmark(name: &str) -> (hi_kernel::ModuleData, Hash) {
    let path = benchmark_path(name);
    let src = std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    let file_hash = Hash::bytes(&src);
    let core_mod = hi_core::elaborate(&src, file_hash)
        .unwrap_or_else(|e| panic!("elaborate {name} failed: {e}"));
    let md = hi_kernel::check_and_decode(&core_mod)
        .unwrap_or_else(|e| panic!("kernel check {name} failed: {e}"));
    let (md_opt, _mid_rep) = hi_core::midend(md)
        .unwrap_or_else(|e| panic!("midend {name} failed: {e}"));
    let opt_hash = Hash::bytes(&hi_kernel::encode_module_data(&md_opt));
    (md_opt, opt_hash)
}

fn x86_v3_opts(opt: u8) -> Options {
    let cpu = parse_cpu::<fn() -> Result<Features, hi_mir::MirError>>(
        Target::X86_64,
        "x86-64-v3",
        None,
    )
    .expect("x86-64-v3 profile");
    Options {
        target: Target::X86_64,
        cpu,
        opt,
        ..Options::default()
    }
}

fn verify_benchmark_e2e(name: &str, arg: u64, fuel: usize) {
    let t0 = Instant::now();
    let (md, core_hash) = elaborate_benchmark(name);

    // 1. Lower SSA MIR at opt=0 and opt=4
    let (mir_o0, rep_o0) = lower(md.clone(), core_hash, &x86_v3_opts(0))
        .unwrap_or_else(|e| panic!("{name} lower -O0 failed: {e}"));
    let (mir_o4, rep_o4) = lower(md.clone(), core_hash, &x86_v3_opts(4))
        .unwrap_or_else(|e| panic!("{name} lower -O4 failed: {e}"));

    // 2. Full compile to validated LIR (IRC at O0, PBQP at O4) + Rideau-Leroy check + validate_module
    let (lir_o0, lrep_o0) = compile_to_lir(md.clone(), core_hash, &x86_v3_opts(0))
        .unwrap_or_else(|e| panic!("{name} compile_to_lir -O0 failed: {e}"));
    let (lir_o4, lrep_o4) = compile_to_lir(md.clone(), core_hash, &x86_v3_opts(4))
        .unwrap_or_else(|e| panic!("{name} compile_to_lir -O4 failed: {e}"));

    assert!(
        !lrep_o0.validation_hash.is_empty() && !lrep_o4.validation_hash.is_empty(),
        "{name}: validation hash should be populated"
    );

    // 3. Re-verify all emitted ReflCert claims using `claim_checkers()`!
    let checkers = claim_checkers();
    for rec in &lrep_o4.validation {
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
                    "{name}: ReflCert verify failed for pass={} fn={}: {e}",
                    rec.pass, rec.function
                )
            });
    }

    // 4. Execute MIR(-O0), MIR(-O4), LIR(-O0), and LIR(-O4) in the MIR/LIR interpreter!
    let run_mir0 = interpret(&mir_o0, &[arg], fuel)
        .unwrap_or_else(|e| panic!("{name} interpret MIR -O0 failed: {e}"));
    let run_mir4 = interpret(&mir_o4, &[arg], fuel)
        .unwrap_or_else(|e| panic!("{name} interpret MIR -O4 failed: {e}"));
    let run_lir0 = interpret_lir(&lir_o0, &[arg], fuel)
        .unwrap_or_else(|e| panic!("{name} interpret LIR -O0 failed: {e}"));
    let run_lir4 = interpret_lir(&lir_o4, &[arg], fuel)
        .unwrap_or_else(|e| panic!("{name} interpret LIR -O4 failed: {e}"));

    assert!(!run_mir0.trapped, "{name} MIR -O0 trapped");
    assert!(!run_mir4.trapped, "{name} MIR -O4 trapped");
    assert!(!run_lir0.trapped, "{name} LIR -O0 trapped");
    assert!(!run_lir4.trapped, "{name} LIR -O4 trapped");

    assert_eq!(
        run_mir0.exit, run_mir4.exit,
        "{name}: MIR -O0 ({}) != MIR -O4 ({})",
        run_mir0.exit, run_mir4.exit
    );
    assert_eq!(
        run_mir0.exit, run_lir0.exit,
        "{name}: MIR -O0 ({}) != LIR -O0 ({})",
        run_mir0.exit, run_lir0.exit
    );
    assert_eq!(
        run_mir4.exit, run_lir4.exit,
        "{name}: MIR -O4 ({}) != LIR -O4 ({})",
        run_mir4.exit, run_lir4.exit
    );

    // 5. Assert significant dynamic step/instruction reduction from -O0 to -O4!
    assert!(
        run_mir4.inst_steps < run_mir0.inst_steps,
        "{name}: expected -O4 inst_steps ({}) < -O0 inst_steps ({})",
        run_mir4.inst_steps,
        run_mir0.inst_steps
    );
    assert!(
        run_mir4.steps < run_mir0.steps,
        "{name}: expected -O4 block steps ({}) < -O0 block steps ({})",
        run_mir4.steps,
        run_mir0.steps
    );

    let speedup = run_mir0.inst_steps as f64 / run_mir4.inst_steps.max(1) as f64;
    eprintln!(
        "[{name}] exit={} | MIR -O0: {} blks / {} insts | MIR -O4: {} blks / {} insts ({:.2}x fewer insts) | O0_in={} O4_out={} | ovf_rm={} vec={} tre={} inl={} | {:?}",
        run_mir4.exit,
        run_mir0.steps,
        run_mir0.inst_steps,
        run_mir4.steps,
        run_mir4.inst_steps,
        speedup,
        rep_o0.instructions_in,
        rep_o4.instructions_out,
        rep_o4.overflow_checks_removed,
        rep_o4.loops_vectorized,
        rep_o4.tail_calls_eliminated,
        rep_o4.functions_inlined,
        t0.elapsed(),
    );
}

#[test]
fn benchmark_collatz_e2e() {
    // Full collatz benchmark (k=0 -> loop 1..60000)
    verify_benchmark_e2e("collatz", 0, 50_000_000);
}

#[test]
fn benchmark_fib_iter_e2e() {
    // Full fib_iter benchmark (k=0 -> 40000 * 90 iterations)
    verify_benchmark_e2e("fib_iter", 0, 50_000_000);
}

#[test]
fn benchmark_bitops_hash_e2e() {
    // Full bitops_hash benchmark (k=0 -> 1500 * 2000 iterations)
    verify_benchmark_e2e("bitops_hash", 0, 50_000_000);
}

#[test]
fn benchmark_array_reduce_e2e() {
    // Full array_reduce benchmark (k=0 -> 8193 elements * 1500 repeats)
    // Note: O0 executes ~25M scalar calls+blocks, O4 vectorizes sum & mix!
    verify_benchmark_e2e("array_reduce", 0, 200_000_000);
}

#[test]
fn benchmark_matmul_e2e() {
    // Full matmul benchmark (k=0 -> 64x64 matmul * 25 repeats)
    verify_benchmark_e2e("matmul", 0, 100_000_000);
}

#[test]
fn determinism_rayon_1_vs_4_threads() {
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    for name in ["collatz", "fib_iter", "bitops_hash", "array_reduce", "matmul"] {
        let (md, core_hash) = elaborate_benchmark(name);
        let opts = x86_v3_opts(4);

        let (text1, hash1) = pool1.install(|| {
            let (lir, rep) = compile_to_lir(md.clone(), core_hash, &opts).unwrap();
            (format_module(&lir), rep.validation_hash)
        });
        let (text4, hash4) = pool4.install(|| {
            let (lir, rep) = compile_to_lir(md.clone(), core_hash, &opts).unwrap();
            (format_module(&lir), rep.validation_hash)
        });

        assert_eq!(
            text1, text4,
            "{name}: LIR text differed between 1-thread and 4-thread Rayon pools!"
        );
        assert_eq!(
            hash1, hash4,
            "{name}: validation_hash differed between 1-thread and 4-thread Rayon pools!"
        );
    }
}

#[test]
fn mir_compile_time_and_payload_budgets() {
    for name in ["collatz", "fib_iter", "bitops_hash", "array_reduce", "matmul"] {
        let path = benchmark_path(name);
        let src = std::fs::read(&path).unwrap();
        let core_mod = hi_core::elaborate(&src, Hash::bytes(&src)).unwrap();
        let md0 = hi_kernel::check_and_decode(&core_mod).unwrap();
        let (md, _) = hi_core::midend(md0).unwrap();
        let md = hi_core::erase_capabilities(md);
        let md_hash = Hash::bytes(&hi_kernel::encode_module_data(&md));

        let t_lir = Instant::now();
        let (lir, rep) = compile_to_lir(md, md_hash, &x86_v3_opts(4)).unwrap();
        let lir_ms = t_lir.elapsed().as_secs_f64() * 1000.0;
        let total_proof_bytes: usize = rep
            .validation
            .iter()
            .map(|r| r.proofs.iter().map(Vec::len).sum::<usize>())
            .sum();

        eprintln!(
            "[MIR budget] {name:<13} lir={lir_ms:5.1}ms  proofs={total_proof_bytes:6}B  recs={:2}  funcs={}  insts={}  rodata={}B",
            rep.validation.len(),
            lir.functions.len(),
            rep.instructions_out,
            lir.rodata.bytes.len(),
        );
        assert!(
            lir_ms < 500.0,
            "{name}: MIR compile_to_lir exceeded 500ms budget ({lir_ms:.1}ms)"
        );
        assert!(
            total_proof_bytes < 512 * 1024,
            "{name}: MIR uncompressed proof payloads exceeded 512 KiB budget ({total_proof_bytes}B)"
        );
    }
}

#[test]
fn strict_zero_unverified_records_across_testdata_and_benchmarks() {
    let checkers = claim_checkers();
    let cases = [
        "testdata/fact.hi",
        "testdata/operators.hi",
        "testdata/floats.hi",
        "benchmarks/collatz.hi",
        "benchmarks/fib_iter.hi",
        "benchmarks/bitops_hash.hi",
        "benchmarks/array_reduce.hi",
        "benchmarks/matmul.hi",
    ];

    for rel in cases {
        let path = repo_root().join(rel);
        let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let core_mod = hi_core::elaborate(&src, Hash::bytes(&src))
            .unwrap_or_else(|e| panic!("elaborate {rel}: {e}"));
        let md0 = hi_kernel::check_and_decode(&core_mod).unwrap();
        let (md, _) = hi_core::midend(md0).unwrap();
        let md = hi_core::erase_capabilities(md);
        let md_hash = Hash::bytes(&hi_kernel::encode_module_data(&md));

        let (_lir, rep) = compile_to_lir(md, md_hash, &x86_v3_opts(4))
            .unwrap_or_else(|e| panic!("compile_to_lir {rel}: {e}"));

        let mut unverified = Vec::new();
        let mut vg_claims = 0usize;
        for v in &rep.validation {
            if !v.unverified.is_empty() {
                unverified.push(format!("{}/{}: {}", v.pass, v.function, v.unverified));
            } else if v.before != v.after && v.claims.is_empty() {
                unverified.push(format!("{}/{}: changed without claim", v.pass, v.function));
            }
            for (claim, payload) in v.claims.iter().zip(v.proofs.iter()) {
                if claim.relation == "value-graph" {
                    vg_claims += 1;
                }
                if claim.relation == "checked" {
                    continue;
                }
                if let Some(chk) = checkers.get(&claim.relation) {
                    chk(v.before, v.after, payload).unwrap_or_else(|e| {
                        panic!(
                            "{rel}: checker {} failed on {}/{}: {e}",
                            claim.relation, v.pass, v.function
                        )
                    });
                } else {
                    hi_cert::check_claim(&claim.relation, payload).unwrap_or_else(|e| {
                        panic!(
                            "{rel}: built-in claim {} failed on {}/{}: {e}",
                            claim.relation, v.pass, v.function
                        )
                    });
                }
            }
        }
        eprintln!(
            "[strict] {rel:<28} recs={:2} vg_claims={:2} unverified={} refused={}",
            rep.validation.len(),
            vg_claims,
            unverified.len(),
            rep.changes_refused
        );
        assert_eq!(
            rep.changes_refused, 0,
            "{rel}: strict mode forbids refused optimization changes"
        );
        assert!(
            unverified.is_empty(),
            "{rel}: found unverified PassValidation records: {unverified:?}"
        );
    }
}

#[test]
fn testdata_columns_defunctionalize_and_build() {
    let path = repo_root().join("testdata/columns.hi");
    let src = std::fs::read(&path).expect("read testdata/columns.hi");
    let core_mod = hi_core::elaborate(&src, Hash::bytes(&src)).expect("elaborate columns.hi");
    let md0 = hi_kernel::check_and_decode(&core_mod).expect("decode columns.hi");
    let (md_mid, _) = hi_core::midend(md0).expect("midend columns.hi");
    let (md_defunc, _) = hi_core::defunctionalize(md_mid).expect("defunctionalize columns.hi");
    let md_erased = hi_core::erase_capabilities(md_defunc);
    let md_hash = Hash::bytes(&hi_kernel::encode_module_data(&md_erased));
    let (lir, rep) = compile_to_lir(md_erased, md_hash, &x86_v3_opts(4))
        .expect("compile_to_lir must succeed on testdata/columns.hi");
    assert!(
        !lir.functions.is_empty(),
        "columns.hi must lower at least one MIR function"
    );
    let unverified: Vec<String> = rep
        .validation
        .iter()
        .filter(|v| !v.unverified.is_empty() || (v.before != v.after && v.claims.is_empty()))
        .map(|v| format!("{}/{}", v.pass, v.function))
        .collect();
    assert!(
        unverified.is_empty(),
        "columns.hi had unverified records: {unverified:?}"
    );
}
