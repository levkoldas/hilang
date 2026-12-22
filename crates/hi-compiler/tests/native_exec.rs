//! Live native Linux execution tests for all 5 benchmarks and core testdata
//! programs, plus strict manifest verification, Program reuse, separate
//! compilation, interpreter, explain, and LLM strategy tests.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use hi_compiler::{Options, Program, all_claim_checkers, compile, interpret};
use hi_hash::Hash;
use hi_manifest::{VerifyOptions, verify_artifact, verify_no_gc_rc};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn read_repo_file(rel: &str) -> (PathBuf, Vec<u8>) {
    let path = repo_root().join(rel);
    let data = fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    (path, data)
}

fn run_native_elf(dir: &Path, name: &str, exe: &[u8], args: &[&str]) -> (i32, String, u128) {
    let bin_path = dir.join(name);
    fs::write(&bin_path, exe).expect("write executable");
    fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    let started = Instant::now();
    let out = Command::new(&bin_path)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {name}: {e}"));
    let elapsed_ms = started.elapsed().as_millis();
    let code = out
        .status
        .code()
        .unwrap_or_else(|| panic!("{name} terminated by signal: {:?}", out.status));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (code, stdout, elapsed_ms)
}

#[test]
fn live_native_linux_benchmarks_and_testdata() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let checkers = all_claim_checkers();

    let cases: &[(&str, &str, &[&str], i32)] = &[
        ("collatz", "benchmarks/collatz.hi", &[], 55),
        ("fib_iter", "benchmarks/fib_iter.hi", &[], 192),
        ("bitops_hash", "benchmarks/bitops_hash.hi", &[], 181),
        ("array_reduce", "benchmarks/array_reduce.hi", &[], 36),
        ("matmul", "benchmarks/matmul.hi", &[], 0),
        ("fact_0", "testdata/fact.hi", &[], 0),
        ("fact_7", "testdata/fact.hi", &["7"], 7),
        ("operators_0", "testdata/operators.hi", &[], 0),
        ("operators_5", "testdata/operators.hi", &["5"], 7),
        ("operators_8", "testdata/operators.hi", &["8"], 2),
        ("floats", "testdata/floats.hi", &[], 0),
    ];

    for &(name, rel_path, args, expected_exit) in cases {
        let (path, src) = read_repo_file(rel_path);
        let opts = Options {
            emit: "elf".to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            source_path: Some(path),
            ..Options::default()
        };
        let (exe, rep) = compile(&src, &opts)
            .unwrap_or_else(|e| panic!("compile failed for {name} ({rel_path}): {e}"));

        assert!(
            exe.starts_with(b"\x7fELF"),
            "{name}: output must be an ELF64 executable"
        );
        assert!(rep.text_bytes > 0, "{name}: text_bytes must be > 0");
        assert_eq!(rep.output_bytes, exe.len());

        // Independent zero-trust manifest + CORE kernel replay + No-GC/RC verification.
        let verify_opts = VerifyOptions {
            source: Some(Hash::bytes(&src)),
            ..VerifyOptions::default()
        };
        let vrep = verify_artifact(&exe, &verify_opts, &checkers)
            .unwrap_or_else(|e| panic!("{name}: verify_artifact error: {e}"));
        assert!(
            vrep.valid,
            "{name}: manifest verification failed: {:?}",
            vrep.failures
        );
        assert!(
            vrep.checks.iter().any(|c| c == "core-kernel"),
            "{name}: CORE kernel replay check missing"
        );
        assert!(
            vrep.checks.iter().any(|c| c == "no-gc-rc"),
            "{name}: No-GC/RC check missing"
        );
        verify_no_gc_rc(&exe).unwrap_or_else(|e| panic!("{name}: verify_no_gc_rc failed: {e}"));

        let mv = rep
            .manifest
            .as_ref()
            .and_then(|m| m.machine_validation.as_deref())
            .unwrap_or("<none>");

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let (exit_code, _stdout, run_ms) = run_native_elf(tmp.path(), name, &exe, args);
            eprintln!(
                "[NATIVE] {name:<13} compile={}ms  text={}B  elf={}B  run={}ms  exit={}  mv={mv}",
                rep.compile_ms,
                rep.text_bytes,
                exe.len(),
                run_ms,
                exit_code
            );
            assert_eq!(
                exit_code, expected_exit,
                "{name} ({rel_path} args={args:?}): exit code mismatch"
            );
        }
    }
}

#[test]
fn program_frontend_reused_across_backends_with_explain_and_strategy() {
    let (path, src) = read_repo_file("testdata/fact.hi");
    let base_opts = Options {
        emit: "obj".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        source_path: Some(path.clone()),
        ..Options::default()
    };

    let (prog, front_rep) = Program::frontend(&src, &base_opts).expect("frontend");
    assert_eq!(front_rep.obligations, prog.core_data().obligations.len());

    // Emit ELF with explain + llm_strategy.
    let mut elf_opts = base_opts.clone();
    elf_opts.emit = "elf".to_owned();
    elf_opts.explain = true;
    elf_opts.llm_strategy = true;
    let (elf, elf_rep) = prog.backend(&elf_opts).expect("backend elf");
    assert!(elf.starts_with(b"\x7fELF"));
    assert!(
        elf_rep
            .explain_trace
            .as_deref()
            .is_some_and(|t| t.contains("certificate_chain=") && t.contains("manifest="))
    );
    assert!(
        elf_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "I.LLM_STRATEGY")
    );

    let vrep = verify_artifact(
        &elf,
        &VerifyOptions {
            source: Some(Hash::bytes(&src)),
            ..VerifyOptions::default()
        },
        &all_claim_checkers(),
    )
    .expect("verify elf with strategy");
    assert!(vrep.valid, "strategy manifest verify failed: {:?}", vrep.failures);

    // Reuse same Program for --emit=asm (real symbolic assembly) and --emit=check.
    let mut asm_opts = base_opts.clone();
    asm_opts.emit = "asm".to_owned();
    let (asm, _) = prog.backend(&asm_opts).expect("backend asm");
    let asm_text = String::from_utf8(asm).expect("utf8 asm");
    assert!(asm_text.contains(".text"), "expected .text directive: {asm_text}");
    assert!(asm_text.contains(".globl"), "expected .globl symbol: {asm_text}");
    assert!(
        !asm_text.contains("\t.byte\t0x"),
        "expected symbolic instructions instead of raw .byte dump: {asm_text}"
    );

    let mut check_opts = base_opts;
    check_opts.emit = "check".to_owned();
    let (check_cbor, _) = prog.backend(&check_opts).expect("backend check");
    let decoded = hi_manifest::decode_manifest(&check_cbor).expect("decode check manifest");
    assert_eq!(decoded.source, Hash::bytes(&src));
}

#[test]
fn mir_interpreter_matches_native_execution() {
    let (path, src) = read_repo_file("testdata/operators.hi");
    let opts = Options {
        solver: "kernel".to_owned(),
        source_path: Some(path),
        ..Options::default()
    };

    let (res5, _) = interpret(&src, &opts, &[5], 1_000_000).expect("interpret(5)");
    assert_eq!(res5.exit, 7);
    assert!(!res5.trapped);

    let (res8, _) = interpret(&src, &opts, &[8], 1_000_000).expect("interpret(8)");
    assert_eq!(res8.exit, 2);
}

#[test]
fn separate_compilation_and_in_memory_worker_files() {
    let helper_src = b"module helper::math where\n  total fn double (x : Int) : Int\n    = x + x\n";
    let main_src = b"module app::main where\n  import helper::math\n  total fn main (n : Int) : Int\n    = helper::math::double n + 1\n";

    let mut files = BTreeMap::new();
    files.insert("helper::math".to_owned(), helper_src.to_vec());

    let opts = Options {
        emit: "elf".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        separate: true,
        files,
        source_path: Some(PathBuf::from("app/main.hi")),
        ..Options::default()
    };

    let (exe, _rep) = compile(main_src, &opts).expect("separate compile");
    assert!(exe.starts_with(b"\x7fELF"));

    let vrep = verify_artifact(
        &exe,
        &VerifyOptions {
            source: Some(Hash::bytes(main_src)),
            ..VerifyOptions::default()
        },
        &all_claim_checkers(),
    )
    .expect("verify separate exe");
    assert!(vrep.valid, "separate manifest verify failed: {:?}", vrep.failures);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (code, _, _) = run_native_elf(tmp.path(), "sep_main", &exe, &["10"]);
        assert_eq!(code, 21);
    }
}

#[test]
fn strict_mode_rejects_missing_external_solver_when_obligations_exist() {
    // Only meaningful when z3 is absent on PATH.
    if hi_solver::available(&["z3"]).is_some() {
        return;
    }
    let src = r#"module test::strict_solver where
  total fn pos_add (x : {v : Int | v ≥ 0}) (y : {v : Int | v ≥ 0}) : {r : Int | r ≥ 0}
    = x + y
"#
    .as_bytes();
    let opts = Options {
        emit: "check".to_owned(),
        solver: "z3".to_owned(),
        strict: true,
        ..Options::default()
    };
    let err = compile(src, &opts).expect_err("strict mode must fail when z3 is missing");
    assert_eq!(err.code, "E.SOLVER");
    assert!(err.message.contains("z3"));
}
