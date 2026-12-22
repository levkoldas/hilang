//! Real end-to-end integration tests for `hi-verify` against the HILANG repository.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use hi_compiler::Options;
use hi_domains::{classification_md, extract_specs, pass_specs};
use hi_verify::{
    CaseStatus, ConformanceStatus, DOMAIN_SUITES, EvidenceRecord, FOUNDATIONAL_SUITES, Mode,
    Program, SuiteConfig, byte_identical, cost, cross, cross_cpu_levels, declares_rejection,
    differential, format_benchstat, golden, golden_path, host_triple, load_benchmarks,
    measure_kernel_tcb, metamorphic, parse_expectation, properties, reject, reject_suite,
    repro_case, repro_matrix, run_conformance_audit, run_suite, runner_for, tree_inputs,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn kernel_opts() -> Options {
    Options {
        solver: "kernel".to_owned(),
        ..Options::default()
    }
}

#[test]
fn all_16_modes_roundtrip() {
    let modes = [
        "unit",
        "golden",
        "cross",
        "matrix",
        "differential",
        "property",
        "fuzz",
        "metamorphic",
        "repro",
        "kernel",
        "reject",
        "cost",
        "ab",
        "perf",
        "conformance",
        "all",
    ];
    assert_eq!(modes.len(), 16);
    for m in modes {
        let parsed: Mode = m.parse().expect("valid mode");
        assert_eq!(parsed.as_str(), m);
    }
    assert!("unknown".parse::<Mode>().is_err());
    assert_eq!(Mode::All.expand().len(), 7);
}

#[test]
fn pass_catalog_sync_with_docs() {
    let root = repo_root();

    // 1. Verify docs/spec/implementation.md matches crates/hi-domains/src/passes.json byte-for-byte.
    let impl_doc = std::fs::read_to_string(root.join("docs/spec/implementation.md"))
        .expect("read docs/spec/implementation.md");
    let extracted = extract_specs(&impl_doc).expect("extract 529 pass specs");
    assert_eq!(extracted.len(), 529, "expected 529 passes in implementation.md");
    assert_eq!(
        extracted.as_slice(),
        pass_specs(),
        "docs/spec/implementation.md drifted from crates/hi-domains/src/passes.json"
    );
    let canonical = hi_domains::canonical_json(&extracted).expect("canonical passes.json");
    let canonical_specs: Vec<hi_domains::PassSpec> =
        serde_json::from_slice(&canonical).expect("parse canonical passes.json");
    let disk_json =
        std::fs::read(root.join("crates/hi-domains/src/passes.json")).expect("read passes.json");
    let disk_specs: Vec<hi_domains::PassSpec> =
        serde_json::from_slice(&disk_json).expect("parse disk passes.json");
    assert_eq!(
        canonical_specs, disk_specs,
        "crates/hi-domains/src/passes.json is not in sync with docs/spec/implementation.md"
    );

    // 2. Verify docs/reference/pass-classification.md lists the exact same 529
    //    (pass, section, mechanism) rows in document order as classification_md().
    let extract_rows = |md: &str| -> Vec<(String, String, String)> {
        md.lines()
            .filter_map(|line| {
                let inner = line.strip_prefix("| `")?;
                let (pass, rest) = inner.split_once("` | ")?;
                let mut cols = rest.split(" | ");
                let section = cols.next()?.trim().to_owned();
                let mechanism = cols.next()?.trim().to_owned();
                Some((pass.to_owned(), section, mechanism))
            })
            .collect()
    };

    let expected_md = classification_md(pass_specs());
    let actual_md = std::fs::read_to_string(root.join("docs/reference/pass-classification.md"))
        .expect("read docs/reference/pass-classification.md");

    let expected_rows = extract_rows(&expected_md);
    let actual_rows = extract_rows(&actual_md);
    assert_eq!(expected_rows.len(), 529);
    assert_eq!(
        actual_rows, expected_rows,
        "docs/reference/pass-classification.md pass/section/mechanism table drifted from 529-pass registry"
    );
}

#[test]
fn kernel_mode_on_testdata_kernel() {
    let root = repo_root();
    let cfg = SuiteConfig {
        suite: root.join("testdata/kernel"),
        mode: Mode::Kernel,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("kernel suite runs");
    assert!(
        rep.cases.len() >= 40,
        "expected >= 40 kernel corpus cases, got {}",
        rep.cases.len()
    );
    let failures: Vec<_> = rep
        .cases
        .iter()
        .filter(|c| c.status != CaseStatus::Pass)
        .collect();
    assert!(
        failures.is_empty(),
        "kernel corpus failures ({}): {:#?}",
        failures.len(),
        failures
    );
    assert!(rep.ok());
}

#[test]
fn reject_mode_on_testdata_reject() {
    let root = repo_root();
    let reject_dir = root.join("testdata/reject");

    // Collect ALL reject fixtures across testdata/reject/*.hi and declared rejects in testdata/*.hi.
    let mut fixtures = Vec::new();
    for (dir, require_directive) in [(reject_dir.clone(), false), (root.join("testdata"), true)] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
            .collect();
        files.sort();
        for path in files {
            let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            if !require_directive || declares_rejection(&src) {
                fixtures.push(Program::new(path, src, kernel_opts()));
            }
        }
    }
    assert_eq!(
        fixtures.len(),
        209,
        "expected all 209 reject fixtures (199 in testdata/reject + 10 in testdata)"
    );

    let cases = reject_suite(&fixtures);
    assert_eq!(cases.len(), 209);
    let failures: Vec<_> = cases
        .iter()
        .filter(|c| c.status != CaseStatus::Pass)
        .collect();
    assert!(
        failures.is_empty(),
        "reject suite failures ({}/{}): {:#?}",
        failures.len(),
        cases.len(),
        failures
    );

    // Also verify Mode::Reject via run_suite on a single reject fixture.
    let cfg = SuiteConfig {
        suite: reject_dir.join("agent_atomic.hi"),
        mode: Mode::Reject,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("single reject suite runs");
    assert!(rep.ok(), "single reject failure: {:#?}", rep.cases);
    assert_eq!(rep.cases.len(), 1);
    assert_eq!(rep.cases[0].status, CaseStatus::Pass);

    // Verify a valid program claiming expect-error fails reject mode.
    let bogus = b"// expect-error: E.CHECK line=3\nmodule test::bogus where\n  total fn main : Int = 1\n";
    let bad_case = reject(Path::new("bogus.hi"), bogus, &kernel_opts());
    assert_eq!(bad_case.status, CaseStatus::Fail);
    assert!(bad_case.detail.contains("accepted"));
}

#[test]
fn repro_mode_on_testdata_fact() {
    let root = repo_root();
    let fact_path = root.join("testdata/fact.hi");
    let cfg = SuiteConfig {
        suite: fact_path.clone(),
        mode: Mode::Repro,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("repro suite runs");
    assert!(rep.ok(), "repro failures: {:#?}", rep.cases);
    assert!(rep.cases.iter().any(|c| c.mode == "repro" && c.status == CaseStatus::Pass));

    let src = std::fs::read(&fact_path).expect("read fact.hi");
    let prog = Program::new(fact_path, src, kernel_opts());
    let single = repro_case(&prog);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].status, CaseStatus::Pass, "{}", single[0].detail);

    let matrix = repro_matrix(
        &prog,
        Some(&[
            "x86_64-unknown-linux-gnu".to_owned(),
            "x86_64-unknown-none-elf".to_owned(),
            "wasm32-wasi".to_owned(),
            "wasm64-wasi".to_owned(),
        ]),
    );
    for c in &matrix {
        assert_eq!(c.status, CaseStatus::Pass, "{c:#?}");
    }
    assert!(byte_identical(b"abc", b"abc").ok);
    assert!(!byte_identical(b"abc", b"abd").ok);
}

#[test]
fn metamorphic_mode_on_testdata_fact() {
    let root = repo_root();
    let fact_path = root.join("testdata/fact.hi");
    let cfg = SuiteConfig {
        suite: fact_path.clone(),
        mode: Mode::Metamorphic,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("metamorphic suite runs");
    assert!(rep.ok(), "metamorphic failures: {:#?}", rep.cases);
    let meta_cases: Vec<_> = rep.cases.iter().filter(|c| c.mode == "metamorphic").collect();
    assert!(
        meta_cases.len() >= 6,
        "expected opt=0..4 + let/dead variants, got {}",
        meta_cases.len()
    );
    for c in meta_cases {
        assert_eq!(c.status, CaseStatus::Pass, "{c:#?}");
    }

    // Also test branch inversion on a conditional program.
    let cond_src = b"module test::branch_inv where\n  total fn main : Int = if 1 < 2 then 42 else 7\n";
    let prog = Program::new("branch_inv.hi", cond_src.to_vec(), kernel_opts());
    let cases = metamorphic(&prog);
    assert!(cases.iter().any(|c| c.target.starts_with("branch-inversion")));
    for c in &cases {
        assert_eq!(c.status, CaseStatus::Pass, "{c:#?}");
    }
}

#[test]
fn cost_mode_on_testdata_cost() {
    let root = repo_root();
    let cost_path = root.join("testdata/cost.hi");
    let cfg = SuiteConfig {
        suite: cost_path.clone(),
        mode: Mode::Cost,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("cost suite runs");
    assert!(rep.ok(), "cost failures: {:#?}", rep.cases);
    let cost_cases: Vec<_> = rep.cases.iter().filter(|c| c.mode == "cost").collect();
    assert_eq!(cost_cases.len(), 1);
    assert_eq!(cost_cases[0].status, CaseStatus::Pass, "{}", cost_cases[0].detail);

    // Direct API check.
    let src = std::fs::read(&cost_path).expect("read cost.hi");
    let direct = cost(&Program::new(cost_path, src, kernel_opts()));
    assert_eq!(direct.len(), 1);
    assert_eq!(direct[0].status, CaseStatus::Pass);
}

#[test]
fn tcb_isolation_on_hi_kernel_and_no_loc_cap() {
    let root = repo_root();
    let tb = measure_kernel_tcb(&root).expect("measure hi-kernel TCB");
    assert!(
        tb.forbidden.is_empty(),
        "hi-kernel must have zero forbidden direct/transitive dependencies or process calls: {:?}",
        tb.forbidden
    );
    assert!(tb.lines > 0, "informational LOC telemetry should be > 0");
    assert!(!tb.files.is_empty());
    assert!(tb.crates.contains_key("hi-kernel"));
    assert!(
        !tb.transitive_deps.is_empty(),
        "transitive_deps should record audited Cargo dependencies of hi-kernel"
    );
    assert!(tb.transitive_deps.iter().any(|d| d == "hi-base"));
    assert!(tb.transitive_deps.iter().any(|d| d == "hi-hash"));

    // Verify synthetic isolation check catches direct AND transitive Cargo deps & std::process,
    // while NEVER flagging arbitrary LOC counts (e.g., 25,000 lines!).
    let tmp = tempfile::tempdir().expect("tempdir");
    let kdir = tmp.path().join("crates/hi-kernel/src");
    let hdir = tmp.path().join("crates/hi-helper/src");
    std::fs::create_dir_all(&kdir).expect("mkdir kernel");
    std::fs::create_dir_all(&hdir).expect("mkdir helper");
    std::fs::write(
        tmp.path().join("crates/hi-kernel/Cargo.toml"),
        "[package]\nname = \"hi-kernel\"\n[dependencies]\nhi-helper.workspace = true\n",
    )
    .expect("write kernel Cargo.toml");
    std::fs::write(
        tmp.path().join("crates/hi-helper/Cargo.toml"),
        "[package]\nname = \"hi-helper\"\n[dependencies]\n",
    )
    .expect("write helper Cargo.toml");
    let big_clean_file = "pub fn ok() -> usize { 1 }\n".repeat(25_000);
    std::fs::write(kdir.join("lib.rs"), &big_clean_file).expect("write big lib.rs");
    std::fs::write(hdir.join("lib.rs"), "pub fn helper() -> usize { 2 }\n")
        .expect("write clean helper");

    let big_tb = measure_kernel_tcb(tmp.path()).expect("measure synthetic large kernel");
    assert_eq!(big_tb.lines, 25_000);
    assert!(
        big_tb.forbidden.is_empty(),
        "large LOC must NEVER trigger a TCB failure: {:?}",
        big_tb.forbidden
    );

    // Inject transitive Cargo.toml dep (hi-kernel -> hi-helper -> hi-solver),
    // transitive Cargo.lock dep (hi-kernel -> mid-crate -> hi-presburger),
    // and std::process::Command inside transitively reachable workspace crate hi-helper.
    std::fs::write(
        tmp.path().join("crates/hi-helper/Cargo.toml"),
        "[package]\nname = \"hi-helper\"\n[dependencies]\nhi-solver.workspace = true\n",
    )
    .expect("write tainted helper Cargo.toml");
    std::fs::write(
        hdir.join("lib.rs"),
        "pub fn sneak() { let _ = std::process::Command::new(\"z3\"); }\n",
    )
    .expect("write tainted helper lib.rs");
    std::fs::write(
        tmp.path().join("Cargo.lock"),
        r#"
[[package]]
name = "hi-kernel"
version = "2.0.0"
dependencies = [
 "mid-crate 1.0.0",
]

[[package]]
name = "mid-crate"
version = "1.0.0"
dependencies = [
 "hi-presburger",
]
"#,
    )
    .expect("write tainted Cargo.lock");

    let bad_tb = measure_kernel_tcb(tmp.path()).expect("measure transitively tainted kernel");
    assert!(
        bad_tb
            .forbidden
            .iter()
            .any(|s| s.contains("hi-solver") && s.contains("hi-helper")),
        "expected transitive workspace hi-solver violation: {:?}",
        bad_tb.forbidden
    );
    assert!(
        bad_tb
            .forbidden
            .iter()
            .any(|s| s.contains("Cargo.lock") && s.contains("hi-presburger")),
        "expected transitive Cargo.lock hi-presburger violation: {:?}",
        bad_tb.forbidden
    );
    assert!(
        bad_tb
            .forbidden
            .iter()
            .any(|s| s.contains("hi-helper/src/lib.rs") && s.contains("std::process::Command")),
        "expected transitive workspace source std::process::Command violation: {:?}",
        bad_tb.forbidden
    );
}

#[test]
fn domains_suite_runs_foundational_and_44_domains() {
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");
    let out_json = tmp.path().join("domains.json");

    let cfg = SuiteConfig {
        suite: root.join("testdata/fact.hi"),
        mode: Mode::Unit,
        domains: true,
        domain_out: Some(out_json.clone()),
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("domains suite runs");
    assert!(rep.ok(), "domains failures: {:#?}", rep.domain_suites);
    assert_eq!(
        rep.domain_suites.len(),
        FOUNDATIONAL_SUITES.len() + DOMAIN_SUITES.len(),
        "expected 4 foundational + 44 domain suites = 48"
    );
    assert_eq!(rep.domain_suites.len(), 48);
    for i in 0..4 {
        assert_eq!(rep.domain_suites[i].name, FOUNDATIONAL_SUITES[i]);
        assert_eq!(
            rep.domain_suites[i].status,
            CaseStatus::Pass,
            "foundational suite {} failed: {}",
            rep.domain_suites[i].name,
            rep.domain_suites[i].evidence
        );
    }
    assert_eq!(rep.domain_suites[0].section, "01");
    assert_eq!(rep.domain_suites[47].section, "48");
    assert!(out_json.is_file(), "domain_out JSON should be written");
}

#[test]
fn golden_update_and_compare_roundtrip() {
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = std::fs::read(root.join("testdata/fact.hi")).expect("read fact.hi");
    let hi_path = tmp.path().join("fact.hi");
    std::fs::write(&hi_path, &src).expect("write fact.hi");
    let prog = Program::new(&hi_path, src, kernel_opts());

    // Without sidecar and update=false -> no cases.
    assert!(golden(&prog, false).is_empty());

    // update=true writes the sidecar.
    let updated = golden(&prog, true);
    assert_eq!(updated.len(), 1);
    assert_eq!(updated[0].status, CaseStatus::Pass);
    let gpath = golden_path(&hi_path);
    assert!(gpath.is_file());

    // Compare passes against matching sidecar.
    let matched = golden(&prog, false);
    assert_eq!(matched.len(), 1);
    assert_eq!(matched[0].status, CaseStatus::Pass);

    // Tampered sidecar fails.
    std::fs::write(&gpath, "{\"exit\": 99, \"stdout\": \"wrong\"}\n").expect("tamper golden");
    let mismatched = golden(&prog, false);
    assert_eq!(mismatched.len(), 1);
    assert_eq!(mismatched[0].status, CaseStatus::Fail);
}

#[test]
fn property_mode_and_counterexample_shrinking() {
    let root = repo_root();
    let props_path = root.join("testdata/props.hi");
    let src = std::fs::read(&props_path).expect("read props.hi");
    let prog = Program::new(props_path, src, kernel_opts());
    let cases = properties(&prog, 20, 42);
    assert!(!cases.is_empty(), "testdata/props.hi should have @[property] functions");
    for c in &cases {
        assert_eq!(c.status, CaseStatus::Pass, "{c:#?}");
    }

    // Falsifiable property should fail and shrink counterexample toward 0.
    let bad_src = b"module test::bad_prop where\n  @[property]\n  total fn always_small (x : Nat) : Bool = x < 5\n";
    let bad_prog = Program::new("bad_prop.hi", bad_src.to_vec(), kernel_opts());
    let bad_cases = properties(&bad_prog, 20, 1);
    assert_eq!(bad_cases.len(), 1);
    assert_eq!(bad_cases[0].status, CaseStatus::Fail);
    assert!(
        bad_cases[0].detail.contains("falsified by always_small 5"),
        "expected shrunk counterexample 5, got: {}",
        bad_cases[0].detail
    );
}

#[test]
fn cross_cpu_and_differential_on_testdata_fact() {
    let root = repo_root();
    let fact_path = root.join("testdata/fact.hi");
    let src = std::fs::read(&fact_path).expect("read fact.hi");
    let prog = Program::new(fact_path, src, kernel_opts()).shared();

    let cpu_cases = cross_cpu_levels(&prog, &[]);
    assert!(!cpu_cases.is_empty());
    for c in &cpu_cases {
        assert_eq!(c.status, CaseStatus::Pass, "{c:#?}");
    }

    let targets = vec![
        "x86_64-unknown-linux-gnu".to_owned(),
        "x86_64-unknown-none-elf".to_owned(),
        "wasm32-wasi".to_owned(),
        "bpfel-unknown-none".to_owned(),
        "aarch64-unknown-linux-gnu".to_owned(),
        "riscv64-unknown-linux-gnu".to_owned(),
    ];
    let cross_cases = cross(&prog, Some(&targets));
    assert_eq!(cross_cases.len(), targets.len());
    for c in &cross_cases {
        assert_ne!(c.status, CaseStatus::Fail, "{c:#?}");
    }

    let diff_case = differential(&prog, "custom", "llvm", &[]);
    assert_ne!(diff_case.status, CaseStatus::Fail, "{diff_case:#?}");

    // Zero-argument program executes with Pass on every target that has a runner
    // (including bpfel-unknown-none), and returns Skip (NEVER false-positive Pass)
    // when an external runner like qemu-aarch64 / qemu-riscv64 is absent!
    let answer_path = root.join("testdata/answer.hi");
    let answer_src = std::fs::read(&answer_path).expect("read answer.hi");
    let answer_prog = Program::new(answer_path, answer_src, kernel_opts()).shared();
    let answer_cross = cross(&answer_prog, Some(&targets));
    assert_eq!(answer_cross.len(), targets.len());
    for c in &answer_cross {
        if runner_for(&c.target).is_ok() {
            assert_eq!(c.status, CaseStatus::Pass, "expected Pass with runner: {c:#?}");
        } else {
            assert_eq!(
                c.status,
                CaseStatus::Skip,
                "missing runner must report Skip (not false-positive Pass): {c:#?}"
            );
            assert!(
                c.detail.contains("static"),
                "expected static validation detail in skip: {c:#?}"
            );
        }
    }

    // operators.hi with empty args must compile AND execute on bpfel-unknown-none (SEC-5-X86).
    let ops_path = root.join("testdata/operators.hi");
    let ops_src = std::fs::read(&ops_path).expect("read operators.hi");
    let ops_prog = Program::new(ops_path, ops_src, kernel_opts()).shared();
    let ops_bpf = cross(&ops_prog, Some(&["bpfel-unknown-none".to_owned()]));
    let bpf_case = ops_bpf
        .iter()
        .find(|c| c.target == "bpfel-unknown-none")
        .expect("bpfel-unknown-none case");
    assert_eq!(
        bpf_case.status,
        CaseStatus::Pass,
        "operators.hi must execute on bpfel-unknown-none: {bpf_case:#?}"
    );
}

#[test]
fn fuzz_mode_on_testdata_operators() {
    let root = repo_root();
    let cfg = SuiteConfig {
        suite: root.join("testdata/operators.hi"),
        mode: Mode::Fuzz,
        fuzz_iterations: 8,
        seed: 7,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("fuzz suite runs");
    assert!(rep.ok(), "fuzz failures: {:#?}", rep.cases);
    assert!(
        rep.cases
            .iter()
            .any(|c| c.mode == "fuzz" && c.status == CaseStatus::Pass),
        "expected passing fuzz case: {:#?}",
        rep.cases
    );
}

#[test]
fn matrix_mode_on_testdata_answer() {
    let root = repo_root();
    let cfg = SuiteConfig {
        suite: root.join("testdata/answer.hi"),
        mode: Mode::Matrix,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("matrix suite runs");
    assert!(rep.ok(), "matrix failures: {:#?}", rep.cases);
    assert!(rep.cases.iter().any(|c| c.mode == "cross-cpu" && c.status == CaseStatus::Pass));
    assert!(rep.cases.iter().any(|c| c.mode == "cross" && c.status == CaseStatus::Pass));
    assert!(
        rep.cases
            .iter()
            .any(|c| c.mode == "differential" && c.target == "interpreter" && c.status == CaseStatus::Pass)
    );
}

#[test]
fn all_mode_on_mini_suite() {
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");

    // Copy a compact subset exercising all 7 CORE_MODES: unit, property, golden,
    // kernel, reject, differential, cost.
    for name in ["fact.hi", "props.hi", "cost.hi"] {
        let dst = tmp.path().join(name);
        std::fs::copy(root.join("testdata").join(name), &dst).expect("copy fixture");
    }
    let reject_dst = tmp.path().join("reject");
    std::fs::create_dir_all(&reject_dst).expect("mkdir reject");
    std::fs::copy(
        root.join("testdata/reject/agent_atomic.hi"),
        reject_dst.join("agent_atomic.hi"),
    )
    .expect("copy reject fixture");

    let cfg = SuiteConfig {
        suite: tmp.path().to_path_buf(),
        mode: Mode::All,
        property_cases: 10,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("all mode suite runs");
    assert!(rep.ok(), "Mode::All failures: {:#?}", rep.cases);
    for expected_mode in ["unit", "property", "reject", "differential", "cost"] {
        assert!(
            rep.cases.iter().any(|c| c.mode == expected_mode),
            "Mode::All missing {expected_mode} cases: {:#?}",
            rep.cases
        );
    }
}

#[test]
fn conformance_mode_and_audit_probes() {
    let root = repo_root();
    let rep = run_conformance_audit(&root).expect("conformance audit runs");
    assert!(
        rep.valid && rep.audit_failures.is_empty(),
        "conformance audit failures: {:#?}",
        rep.audit_failures
    );

    let find = |id: &str| {
        rep.entries
            .iter()
            .find(|e| e.id == id)
            .unwrap_or_else(|| panic!("missing conformance entry {id}"))
    };

    let a7 = find("A7");
    assert_ne!(a7.status, ConformanceStatus::Failed, "{a7:#?}");
    eprintln!("AUDIT A7 evidence: {}", a7.evidence);

    let a9 = find("A9");
    assert_eq!(a9.status, ConformanceStatus::Conformant, "{a9:#?}");
    assert!(
        a9.evidence.contains("array_get%unchecked") && a9.evidence.contains("$spec"),
        "A9 must verify real $spec + array_get%unchecked: {a9:#?}"
    );

    let a10 = find("A10");
    assert_eq!(a10.status, ConformanceStatus::Conformant, "{a10:#?}");
    assert!(
        a10.evidence.contains("effect-fuse") && a10.evidence.contains("MemorySSA"),
        "A10 must verify real effect-fuse + MemorySSA: {a10:#?}"
    );

    let sec5 = find("SEC-5-X86");
    assert_eq!(sec5.status, ConformanceStatus::Conformant, "{sec5:#?}");

    let sec7 = find("SEC-7");
    assert!(
        matches!(
            sec7.status,
            ConformanceStatus::Conformant | ConformanceStatus::Partial
        ),
        "SEC-7 must not fail: {sec7:#?}"
    );

    let sec81 = find("SEC-8.1");
    assert_eq!(sec81.status, ConformanceStatus::Conformant, "{sec81:#?}");

    // Also verify Mode::Conformance via run_suite.
    let cfg = SuiteConfig {
        suite: root,
        mode: Mode::Conformance,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let srep = run_suite(&cfg).expect("Mode::Conformance runs");
    assert!(srep.ok(), "Mode::Conformance failures: {:#?}", srep.cases);
    assert!(srep.cases.iter().any(|c| c.name == "SEC-7"));
}

#[test]
fn untested_fixtures_bpf() {
    let root = repo_root();

    // eBPF context fixtures: kprobe_counter, xdp_counter, xdp_hash, xdp_mix.
    let mut failures = Vec::new();
    for name in [
        "kprobe_counter.hi",
        "xdp_counter.hi",
        "xdp_hash.hi",
        "xdp_mix.hi",
    ] {
        let path = root.join("testdata/bpf").join(name);
        let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        let prog = Program::new(path, src, kernel_opts()).shared();

        let gcases = golden(&prog, false);
        assert_eq!(gcases.len(), 1, "{name} golden");
        if gcases[0].status != CaseStatus::Pass {
            failures.push(format!("{name} golden: {:?}", gcases[0]));
        }

        let ccases = cross(&prog, Some(&["bpfel-unknown-none".to_owned()]));
        assert_eq!(ccases.len(), 1, "{name} bpf cross");
        if ccases[0].status != CaseStatus::Pass {
            failures.push(format!("{name} cross: {:?}", ccases[0]));
        }
    }
    assert!(failures.is_empty(), "BPF fixture failures:\n{}", failures.join("\n"));
}

#[test]
fn untested_fixtures_build_runtime_and_io() {
    let root = repo_root();
    let host = host_triple().expect("host triple");

    // 1. testdata/build/BUILD.hi & testdata/build/search.hi.
    let build_cfg =
        hi_build::load_config(&root.join("testdata/build/BUILD.hi"), None).expect("parse BUILD.hi");
    assert_eq!(build_cfg.rules.len(), 2, "BUILD.hi has hi_library + hi_binary");
    let search_path = root.join("testdata/build/search.hi");
    let search_src = std::fs::read(&search_path).expect("read search.hi");
    let search_out = Program::new(search_path, search_src, kernel_opts())
        .native(&[])
        .expect("run search.hi");
    assert_eq!(search_out.exit, 12);

    // 2. testdata/bigarena.hi (arena growth beyond 4 MiB).
    let big_path = root.join("testdata/bigarena.hi");
    let big_src = std::fs::read(&big_path).expect("read bigarena.hi");
    let big_out = Program::new(big_path, big_src, kernel_opts())
        .native(&[])
        .expect("run bigarena.hi");
    assert_eq!(big_out.exit, 77);

    // 3. testdata/threads_print.hi (concurrent threads printing whole lines).
    let thr_path = root.join("testdata/threads_print.hi");
    let thr_src = std::fs::read(&thr_path).expect("read threads_print.hi");
    let thr_out = Program::new(thr_path, thr_src, kernel_opts())
        .native(&[])
        .expect("run threads_print.hi");
    assert_eq!(thr_out.exit, 0);
    assert!(thr_out.stdout.ends_with("done\n"));

    // 4. testdata/tail_stackargs.hi (mutual tail recursion with 12 stack arguments).
    let tail_path = root.join("testdata/tail_stackargs.hi");
    let tail_src = std::fs::read(&tail_path).expect("read tail_stackargs.hi");
    let tail_out = Program::new(tail_path, tail_src, kernel_opts())
        .native(&["0"])
        .expect("run tail_stackargs.hi");
    assert!(tail_out.signal.is_none(), "tail_stackargs trapped: {tail_out:?}");

    // 5. testdata/cat_stdin.hi (pipes stdin to stdout).
    let cat_path = root.join("testdata/cat_stdin.hi");
    let cat_src = std::fs::read(&cat_path).expect("read cat_stdin.hi");
    let cat_bin = Program::new(cat_path, cat_src, kernel_opts())
        .build(&host, None)
        .expect("build cat_stdin.hi");
    let tmp = tempfile::tempdir().expect("tempdir");
    let cat_exe = tmp.path().join("cat_stdin");
    std::fs::write(&cat_exe, &cat_bin).expect("write cat_stdin");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&cat_exe, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
    }
    let mut child = Command::new(&cat_exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn cat_stdin");
    let payload = b"hilang stdin roundtrip\nsecond line\n";
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(payload)
        .expect("write stdin");
    let cat_res = child.wait_with_output().expect("wait cat_stdin");
    assert!(cat_res.status.success(), "cat_stdin failed: {cat_res:?}");
    assert_eq!(cat_res.stdout.as_slice(), payload);

    // 6. testdata/echo_args.hi (prints argv list).
    let echo_path = root.join("testdata/echo_args.hi");
    let echo_src = std::fs::read(&echo_path).expect("read echo_args.hi");
    let echo_out = Program::new(echo_path, echo_src, kernel_opts())
        .native(&["hello", "hilang", "world"])
        .expect("run echo_args.hi");
    assert_eq!(echo_out.exit, 0);
    assert_eq!(echo_out.stdout, "hello hilang world\n");
}

#[test]
fn suite_bench_dir_resolves_benchmarks_subdir() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bench_dir = tmp.path().join("benchmarks");
    std::fs::create_dir_all(&bench_dir).expect("mkdir benchmarks");
    std::fs::write(
        bench_dir.join("tiny.hi"),
        "module bench::tiny where\n  total fn main (n : Int) : Int = (n * 7 + 3) & 255\n",
    )
    .expect("write tiny.hi");

    // Passing parent root (like `hitest --suite . --mode perf`) must resolve `benchmarks/` automatically.
    let cfg = SuiteConfig {
        suite: tmp.path().to_path_buf(),
        mode: Mode::Perf,
        perf_samples: 1,
        compiler_options: kernel_opts(),
        ..SuiteConfig::default()
    };
    let rep = run_suite(&cfg).expect("perf suite with parent root runs");
    assert!(
        rep.cases.iter().any(|c| c.mode == "perf" && c.name == "tiny"),
        "expected perf cases for tiny from benchmarks/ subdir: {:#?}",
        rep.cases
    );
    assert!(
        !rep.cases
            .iter()
            .any(|c| c.detail.contains("no *.hi benchmark kernels found")),
        "suite root should have resolved benchmarks/ subdir: {:#?}",
        rep.cases
    );
}

#[test]
fn expectation_parser_benchmarks_and_evidence_helpers() {
    let src = b"// expect-error: E.PASS kernel-code=domain-rt line=6 message=\"deadline missed\"\nmodule m where\n";
    assert!(declares_rejection(src));
    let exp = parse_expectation(src).expect("parse expectation");
    assert_eq!(exp.code, "E.PASS");
    assert_eq!(exp.kernel_code, "domain-rt");
    assert_eq!(exp.line, 6);
    assert_eq!(exp.message, "deadline missed");

    assert!(parse_expectation(b"module m where\n").is_err());

    let root = repo_root();
    let kernels = load_benchmarks(&root.join("benchmarks")).expect("load benchmarks");
    assert!(kernels.len() >= 5);
    assert!(kernels.iter().all(|k| k.c_path.is_some() && k.rs_path.is_some()));

    let h1 = tree_inputs(&root).expect("tree inputs 1");
    let h2 = tree_inputs(&root).expect("tree inputs 2");
    assert_eq!(h1, h2);
    assert_eq!(h1.len(), 64);

    let rec = EvidenceRecord {
        suite: "perf".to_owned(),
        inputs: h1,
        passed: true,
        cases: 3,
        skipped: 0,
        failed: Vec::new(),
        summary: "vs clang-O3=1.10x".to_owned(),
    };
    assert!(rec.validate("perf").is_ok());

    let txt = format_benchstat(&[]);
    assert!(txt.is_empty());
}
