//! Comprehensive integration tests for the unified 54-tool HILANG CLI suite (`hilang`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use hi_build::{WorkerRequest, WorkerResponse, read_frame, write_frame};
use hi_cli::{CORE_TOOL_NAMES, DOMAIN_TOOL_NAMES, all_tool_names};
use serde_json::Value;
use tempfile::TempDir;

fn hilang_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_hilang"))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn registry_has_exact_54_tools_without_hiboot() {
    assert_eq!(CORE_TOOL_NAMES.len(), 10);
    assert_eq!(DOMAIN_TOOL_NAMES.len(), 44);
    let all = all_tool_names();
    assert_eq!(all.len(), 54);
    assert!(!all.contains(&"hiboot"), "hiboot must be excluded");
}

#[test]
fn all_54_tools_help_version_and_unknown_flag() {
    let bin = hilang_bin();
    let tools = all_tool_names();
    assert_eq!(tools.len(), 54);

    // Run in parallel via Rayon? Keep sequential or parallel — 54*3 = 162 tiny
    // invocations; spawning in parallel with std::thread keeps this test <1s!
    use rayon::prelude::*;

    tools.par_iter().for_each(|&tool| {
        // 1. --help
        let out = Command::new(&bin)
            .args([tool, "--help"])
            .output()
            .expect("spawn --help");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{tool} --help failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("Usage: {tool}")),
            "{tool} --help missing Usage header: {stdout}"
        );

        // 2. --version
        let out = Command::new(&bin)
            .args([tool, "--version"])
            .output()
            .expect("spawn --version");
        assert_eq!(out.status.code(), Some(0), "{tool} --version failed");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "hilang-2.0.0",
            "{tool} --version mismatch"
        );

        // 3. unknown flag -> exit code 1 + JSONL diagnostic on stderr
        let out = Command::new(&bin)
            .args([tool, "--definitely-unknown-flag"])
            .output()
            .expect("spawn unknown flag");
        assert_eq!(
            out.status.code(),
            Some(1),
            "{tool} unknown flag should exit 1, got {:?}",
            out.status.code()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        let first_line = stderr.lines().next().expect("stderr diagnostic line");
        let diag: Value = serde_json::from_str(first_line)
            .unwrap_or_else(|e| panic!("{tool} stderr not JSONL ({e}): {first_line}"));
        assert_eq!(diag["code"], "E.CLI.FLAGS", "{tool} wrong diag code: {diag}");
        assert_eq!(diag["severity"], "error");
    });
}

#[test]
fn multicall_install_links_and_argv0_dispatch() {
    let tmp = TempDir::new().unwrap();
    let link_dir = tmp.path().join("bin");

    let out = Command::new(hilang_bin())
        .args(["install-links", link_dir.to_str().unwrap()])
        .output()
        .expect("install-links");
    assert_eq!(
        out.status.code(),
        Some(0),
        "install-links failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Every one of the 54 symlinks exists.
    for tool in all_tool_names() {
        let p = link_dir.join(tool);
        assert!(
            p.symlink_metadata().is_ok(),
            "missing symlink for {tool} at {}",
            p.display()
        );
    }

    // Invoke via symlink argv[0] basename directly (both core & domain tool).
    for tool in ["hic", "himanifest", "hizk", "hihls"] {
        let out = Command::new(link_dir.join(tool))
            .arg("--version")
            .output()
            .expect("invoke via symlink");
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hilang-2.0.0");
    }
}

#[test]
fn hic_compile_fact_elf_execute_and_himanifest_verify_strict() {
    let tmp = TempDir::new().unwrap();
    let fact_hi = repo_root().join("testdata/fact.hi");
    let exe_path = tmp.path().join("fact_bin");

    // 1. Compile testdata/fact.hi -> standalone ELF executable with --opt=0 --strict.
    let out = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=elf",
            "--opt=0",
            "--strict",
            "--solver=kernel",
            "--json",
            "-o",
            exe_path.to_str().unwrap(),
            fact_hi.to_str().unwrap(),
        ])
        .output()
        .expect("hic compile");
    assert_eq!(
        out.status.code(),
        Some(0),
        "hic failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).expect("valid hic --json");
    assert_eq!(report["tool"], "hic");
    assert_eq!(report["status"], true);
    assert_eq!(report["exitCode"], 0);
    assert!(exe_path.exists(), "compiled ELF binary should exist");

    // 2. Execute the compiled ELF binary: fact(n) = n, so arg 7 -> exit code 7.
    let run = Command::new(&exe_path)
        .arg("7")
        .output()
        .expect("execute compiled fact ELF");
    assert_eq!(
        run.status.code(),
        Some(7),
        "fact_bin 7 should exit with 7, got {:?}",
        run.status.code()
    );

    // 3. Verify the ELF binary with himanifest verify --strict --source testdata/fact.hi.
    let verify = Command::new(hilang_bin())
        .args([
            "himanifest",
            "verify",
            "--strict",
            "--source",
            fact_hi.to_str().unwrap(),
            "--json",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("himanifest verify");
    assert_eq!(
        verify.status.code(),
        Some(0),
        "himanifest verify --strict failed: stdout={} stderr={}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    let vjson: Value = serde_json::from_slice(&verify.stdout).expect("himanifest --json");
    assert_eq!(vjson["tool"], "himanifest");
    assert_eq!(vjson["status"], true);
    assert_eq!(vjson["data"]["valid"], true);

    // 4. Also test himanifest show --json.
    let show = Command::new(hilang_bin())
        .args(["himanifest", "show", "--json", exe_path.to_str().unwrap()])
        .output()
        .expect("himanifest show");
    assert_eq!(show.status.code(), Some(0));
    let sjson: Value = serde_json::from_slice(&show.stdout).expect("himanifest show json");
    assert_eq!(sjson["data"]["verification"]["valid"], true);
    assert!(sjson["data"]["manifest"].is_object());

    // 5. Also test separate object emit + direct ELF link (`hic --emit=elf a.o -o out`).
    let obj_path = tmp.path().join("fact.o");
    let linked_path = tmp.path().join("fact_linked");
    let obj_out = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=obj",
            "--solver=kernel",
            "-o",
            obj_path.to_str().unwrap(),
            fact_hi.to_str().unwrap(),
        ])
        .output()
        .expect("hic obj");
    assert_eq!(obj_out.status.code(), Some(0));

    let link_out = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=elf",
            "-o",
            linked_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
        ])
        .output()
        .expect("hic link");
    assert_eq!(
        link_out.status.code(),
        Some(0),
        "hic link failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    let run_linked = Command::new(&linked_path)
        .arg("11")
        .output()
        .expect("execute linked ELF");
    assert_eq!(run_linked.status.code(), Some(11));
}

#[test]
fn hic_failure_leaves_no_output_and_quiet_keeps_errors_only() {
    let tmp = TempDir::new().unwrap();
    let bad = tmp.path().join("bad.hi");
    let good = tmp.path().join("good.hi");
    fs::write(&bad, "module m where\n  total fn f : Int\n    = true\n").unwrap();
    fs::write(&good, "module m where\n  fn main : Int = 3\n").unwrap();

    let out_bad = tmp.path().join("bad.o");
    let res = Command::new(hilang_bin())
        .args([
            "hic",
            "--solver=kernel",
            "--json",
            "-o",
            out_bad.to_str().unwrap(),
            bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_ne!(res.status.code(), Some(0));
    assert!(!out_bad.exists(), "failed compile must not leave output file");

    // --quiet on success suppresses info diagnostics on stderr.
    let out_good = tmp.path().join("good.json");
    let res = Command::new(hilang_bin())
        .args([
            "hic",
            "--quiet",
            "--emit=check",
            "--solver=kernel",
            "-o",
            out_good.to_str().unwrap(),
            good.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0));
    assert!(
        res.stderr.is_empty(),
        "--quiet success should emit empty stderr, got: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    // --quiet on failure still prints error diagnostics, not info.
    let res = Command::new(hilang_bin())
        .args([
            "hic",
            "--quiet",
            "--solver=kernel",
            "-o",
            out_bad.to_str().unwrap(),
            bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_ne!(res.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("\"severity\":\"error\""), "stderr={stderr}");
    assert!(!stderr.contains("\"severity\":\"info\""), "stderr={stderr}");
}

#[test]
fn hifmt_check_write_and_stdin() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("ugly.hi");
    let unformatted = "module m where\n  total fn add (a : Int) (b : Int) : Int = a+b\n";
    fs::write(&path, unformatted).unwrap();

    // --check fails on unformatted file.
    let check1 = Command::new(hilang_bin())
        .args(["hifmt", "--check", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(check1.status.code(), Some(1));

    // --write formats in place.
    let write = Command::new(hilang_bin())
        .args(["hifmt", "--write", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(write.status.code(), Some(0));

    // --check now passes.
    let check2 = Command::new(hilang_bin())
        .args(["hifmt", "--check", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(check2.status.code(), Some(0));

    // Stdin formatting works.
    let mut child = Command::new(hilang_bin())
        .arg("hifmt")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(unformatted.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let formatted_stdin = String::from_utf8(out.stdout).unwrap();
    assert_eq!(formatted_stdin, fs::read_to_string(&path).unwrap());
}

#[test]
fn hilint_and_fix() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("lintable.hi");
    // Missing `total` and unused binding `y`.
    fs::write(
        &path,
        "module m where\n  fn f (x : Int) (y : Int) : Int\n    = x\n",
    )
    .unwrap();

    // --level=error should report findings and exit 1.
    let out = Command::new(hilang_bin())
        .args(["hilint", "--level=error", "--json", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let findings = report["data"]["findings"].as_array().unwrap();
    assert!(
        !findings.is_empty(),
        "expected at least one lint finding, got: {report}"
    );

    // --fix applies fixes and exits 0.
    let fix = Command::new(hilang_bin())
        .args(["hilint", "--fix", "--json", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(
        fix.status.code(),
        Some(0),
        "hilint --fix failed: {}",
        String::from_utf8_lossy(&fix.stderr)
    );
    let patched = fs::read_to_string(&path).unwrap();
    assert!(
        patched.contains("total fn") || patched.contains("_y"),
        "expected hilint --fix to modify file, got:\n{patched}"
    );
}

#[test]
fn hidoc_generates_module_and_index_markdown() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("sample.hi");
    fs::write(
        &src,
        "module sample::math where\n  /// Doubles an integer.\n  total fn double (x : Int) : Int\n    = x + x\n",
    )
    .unwrap();
    let docs_dir = tmp.path().join("docs");

    let out = Command::new(hilang_bin())
        .args([
            "hidoc",
            "--out",
            docs_dir.to_str().unwrap(),
            "--json",
            src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hidoc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let index = fs::read_to_string(docs_dir.join("index.md")).unwrap();
    assert!(index.contains("sample::math"), "index.md:\n{index}");
    let mod_doc = fs::read_to_string(docs_dir.join("sample_math.md")).unwrap();
    assert!(mod_doc.contains("Doubles an integer."));
    assert!(mod_doc.contains("double"));
}

#[test]
fn hitest_kernel_corpus_passes() {
    let testdata = repo_root().join("testdata");
    let out = Command::new(hilang_bin())
        .args([
            "hitest",
            "--mode",
            "kernel",
            "--suite",
            testdata.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hitest --mode kernel failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["tool"], "hitest");
    assert_eq!(report["status"], true);
    assert_eq!(report["data"]["failed"], 0);
    assert!(
        !report["data"]["cases"].as_array().unwrap().is_empty(),
        "expected kernel corpus cases"
    );
}

#[test]
fn hic_worker_length_prefixed_framing_and_request_response() {
    let fact_src = fs::read(repo_root().join("testdata/fact.hi")).unwrap();

    // 1. Persistent worker over stdin/stdout 4-byte BE length-prefixed JSON framing.
    let mut child = Command::new(hilang_bin())
        .args(["hic", "--worker"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hic --worker");

    let req = WorkerRequest {
        source: fact_src.clone(),
        source_path: "testdata/fact.hi".to_owned(),
        emit: "obj".to_owned(),
        opt: 2,
        solver: "kernel".to_owned(),
        ..WorkerRequest::default()
    };

    {
        let mut stdin = child.stdin.take().unwrap();
        write_frame(&mut stdin, &req).expect("write worker request frame");
    }

    let mut stdout = child.stdout.take().unwrap();
    let resp: WorkerResponse = read_frame(&mut stdout)
        .expect("read worker response frame")
        .expect("expected one response frame");
    assert!(resp.error.is_empty(), "worker error: {}", resp.error);
    assert!(!resp.output.is_empty(), "expected non-empty compiled obj");

    let status = child.wait().unwrap();
    assert_eq!(status.code(), Some(0));

    // 2. One-shot --request / --response file mode.
    let tmp = TempDir::new().unwrap();
    let req_path = tmp.path().join("req.json");
    let resp_path = tmp.path().join("resp.json");
    hi_build::write_request_file(&req_path, &req).unwrap();

    let out = Command::new(hilang_bin())
        .args([
            "hic",
            "--request",
            req_path.to_str().unwrap(),
            "--response",
            resp_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hic --request failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_resp = hi_build::read_response_file(&resp_path).unwrap();
    assert!(file_resp.error.is_empty());
    assert_eq!(file_resp.output, resp.output);
}

#[test]
fn hirepl_evaluates_expressions_and_type_query() {
    let mut child = Command::new(hilang_bin())
        .args(["hirepl", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"1 + 2\n:type 1 + 2\n:quit\n")
        .unwrap();

    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hirepl failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["tool"], "hirepl");
    assert_eq!(report["status"], true);
    let lines: Vec<String> = report["data"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    assert!(lines.iter().any(|l| l.trim() == "3"), "lines={lines:?}");
    assert!(
        lines.iter().any(|l| l.contains("Int")),
        "expected :type output, lines={lines:?}"
    );
}

#[test]
fn domain_tools_hizk_hihls_and_hiparse() {
    let tmp = TempDir::new().unwrap();
    let zk_hi = repo_root().join("testdata/zkfn.hi");
    let hls_hi = repo_root().join("testdata/hls_clamp.hi");
    let fact_hi = repo_root().join("testdata/fact.hi");

    // 1. hizk
    let zk_out = Command::new(hilang_bin())
        .args(["hizk", "--json", "--solver=kernel", zk_hi.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(
        zk_out.status.code(),
        Some(0),
        "hizk failed: stdout={} stderr={}",
        String::from_utf8_lossy(&zk_out.stdout),
        String::from_utf8_lossy(&zk_out.stderr)
    );
    let zk_json: Value = serde_json::from_slice(&zk_out.stdout).unwrap();
    assert_eq!(zk_json["tool"], "hizk");
    assert_eq!(zk_json["status"], true);
    let zk_data = &zk_json["data"];
    assert_eq!(zk_data["tool"], "hizk");
    assert_eq!(zk_data["files"], 1);
    assert!(zk_data["decls"].as_u64().unwrap() >= 1);
    assert!(zk_data["findings"].is_array());
    assert!(zk_data["metrics"].is_object());
    assert!(zk_data["evidence"].is_array());
    assert!(zk_data["artifacts"].is_array());

    // 2. hihls
    let hls_out = Command::new(hilang_bin())
        .args(["hihls", "--json", "--solver=kernel", hls_hi.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(
        hls_out.status.code(),
        Some(0),
        "hihls failed: stdout={} stderr={}",
        String::from_utf8_lossy(&hls_out.stdout),
        String::from_utf8_lossy(&hls_out.stderr)
    );
    let hls_json: Value = serde_json::from_slice(&hls_out.stdout).unwrap();
    assert_eq!(hls_json["tool"], "hihls");
    assert_eq!(hls_json["status"], true);
    assert!(
        !hls_json["data"]["evidence"].as_array().unwrap().is_empty(),
        "expected hihls domain evidence, got: {hls_json}"
    );

    // 3. hiparse with --dump
    let dump_path = tmp.path().join("parse_dump.json");
    let parse_out = Command::new(hilang_bin())
        .args([
            "hiparse",
            "--json",
            "--solver=kernel",
            "--dump",
            dump_path.to_str().unwrap(),
            fact_hi.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(parse_out.status.code(), Some(0));
    let parse_json: Value = serde_json::from_slice(&parse_out.stdout).unwrap();
    assert_eq!(parse_json["data"]["metrics"]["roundtrips"], 1);
    assert!(dump_path.exists());
}

#[test]
fn hirepo_detects_cross_file_import_cycles() {
    let tmp = TempDir::new().unwrap();
    let a = tmp.path().join("a.hi");
    let b = tmp.path().join("b.hi");
    fs::write(&a, "module a where\n  import b\n  total fn fa : Int = 1\n").unwrap();
    fs::write(&b, "module b where\n  import a\n  total fn fb : Int = 2\n").unwrap();

    let out = Command::new(hilang_bin())
        .args([
            "hirepo",
            "--json",
            "--rules-only",
            a.to_str().unwrap(),
            b.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "hirepo cycle should exit 1: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["tool"], "hirepo");
    assert_eq!(report["data"]["metrics"]["cycles"], 1);
    assert_eq!(report["data"]["metrics"]["modules"], 2);
    let findings = report["data"]["findings"].as_array().unwrap();
    assert!(
        findings.iter().any(|f| f["code"] == "E.REPO.CYCLE"),
        "expected E.REPO.CYCLE finding, got: {findings:?}"
    );
}

#[test]
fn higrad_reports_grades_and_warns_on_unbounded() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("grad.hi");
    fs::write(
        &src,
        "module grad where\n  total fn bounded (n : Nat) : Nat [10]\n    = n\n  partial fn loop_inf (n : Int) : Int\n    = loop_inf n\n",
    )
    .unwrap();

    let out = Command::new(hilang_bin())
        .args(["higrad", "--json", "--solver=kernel", src.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "higrad failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["tool"], "higrad");
    assert!(
        report["data"]["metrics"]["graded"].as_i64().unwrap() >= 1,
        "expected graded >= 1: {report}"
    );
    assert!(
        report["data"]["metrics"]["unbounded"].as_i64().unwrap() >= 1,
        "expected unbounded >= 1: {report}"
    );
    let findings = report["data"]["findings"].as_array().unwrap();
    assert!(
        findings.iter().any(|f| f["code"] == "W.GRAD.UNBOUNDED"),
        "expected W.GRAD.UNBOUNDED finding, got: {findings:?}"
    );
}

#[test]
fn hic_proof_failure_exits_2_and_json_target_cpu_is_array() {
    let tmp = TempDir::new().unwrap();

    // 1. Refinement / obligation failure -> exit code 2.
    let bad_ref = tmp.path().join("bad_ref.hi");
    fs::write(
        &bad_ref,
        "module bad_ref where\n  total fn dec (x : Int) : Int\n    requires x > 0\n    ensures result > 0\n    = x - 1\n",
    )
    .unwrap();
    let out = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=check",
            "--solver=kernel",
            "--json",
            bad_ref.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(2),
        "refinement failure must exit 2: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["exitCode"], 2);
    let cpu_arr = report["data"]["targetCpu"]
        .as_array()
        .expect("targetCpu must be a JSON array");
    assert!(
        cpu_arr.iter().all(Value::is_string),
        "targetCpu elements must be strings: {cpu_arr:?}"
    );

    // 2. Failing theorem proof -> exit code 2.
    let bad_thm = tmp.path().join("bad_thm.hi");
    fs::write(
        &bad_thm,
        "module bad_thm where\n  theorem bogus (x : Nat) : x + 1 = x := by { induction x }\n",
    )
    .unwrap();
    let out_thm = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=check",
            "--solver=kernel",
            bad_thm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_thm.status.code(),
        Some(2),
        "theorem proof failure must exit 2: stderr={}",
        String::from_utf8_lossy(&out_thm.stderr)
    );

    // 3. Plain type error -> exit code 1.
    let bad_ty = tmp.path().join("bad_ty.hi");
    fs::write(&bad_ty, "module bad_ty where\n  total fn f : Int = true\n").unwrap();
    let out_ty = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=check",
            "--solver=kernel",
            bad_ty.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_ty.status.code(), Some(1));
}

#[test]
fn hic_freestanding_defaults_image_bin_and_repro_cpuprofile_verbose() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("bare.hi");
    fs::write(&src, "module bare where\n  total fn main : Int = 42\n").unwrap();

    // 1. --freestanding defaults --image=bin (raw loadable bytes, not ELF header).
    let bin_path = tmp.path().join("bare.bin");
    let fs_out = Command::new(hilang_bin())
        .args([
            "hic",
            "--freestanding",
            "--target-cpu=x86-64",
            "--opt=0",
            "--solver=kernel",
            "--json",
            "-o",
            bin_path.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        fs_out.status.code(),
        Some(0),
        "hic --freestanding failed: stdout={} stderr={}",
        String::from_utf8_lossy(&fs_out.stdout),
        String::from_utf8_lossy(&fs_out.stderr)
    );
    let fs_json: Value = serde_json::from_slice(&fs_out.stdout).unwrap();
    assert_eq!(fs_json["data"]["image"], "bin");
    let raw = fs::read(&bin_path).unwrap();
    assert!(!raw.is_empty());
    assert!(
        !raw.starts_with(b"\x7fELF"),
        "default --freestanding output should be raw --image=bin, not ELF"
    );

    // 2. --repro (with TZ/LANG subprocess verification) + --cpuprofile + --verbose.
    let obj_path = tmp.path().join("bare.o");
    let prof_path = tmp.path().join("cpu.json");
    let repro_out = Command::new(hilang_bin())
        .args([
            "hic",
            "--emit=obj",
            "--opt=0",
            "--solver=kernel",
            "--repro",
            "--verbose",
            "--cpuprofile",
            prof_path.to_str().unwrap(),
            "--json",
            "-o",
            obj_path.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        repro_out.status.code(),
        Some(0),
        "hic --repro failed: stdout={} stderr={}",
        String::from_utf8_lossy(&repro_out.stdout),
        String::from_utf8_lossy(&repro_out.stderr)
    );
    let repro_json: Value = serde_json::from_slice(&repro_out.stdout).unwrap();
    assert!(repro_json["data"]["targetCpu"].is_array());
    let stderr = String::from_utf8_lossy(&repro_out.stderr);
    assert!(stderr.contains("\"code\":\"I.REPRO\""), "stderr={stderr}");
    assert!(stderr.contains("\"code\":\"I.VERBOSE\""), "stderr={stderr}");
    let prof: Value = serde_json::from_slice(&fs::read(&prof_path).unwrap()).unwrap();
    assert!(prof["compile_ms"].is_number());
    assert!(prof["output_bytes"].as_u64().unwrap() > 0);
}

#[test]
fn hidoc_wires_module_path_for_imported_modules() {
    let tmp = TempDir::new().unwrap();
    let lib_dir = tmp.path().join("lib");
    let app_dir = tmp.path().join("app");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::create_dir_all(&app_dir).unwrap();

    fs::write(
        lib_dir.join("helper.hi"),
        "module helper where\n  total fn inc (x : Int) : Int = x + 1\n",
    )
    .unwrap();
    let app_src = app_dir.join("main.hi");
    fs::write(
        &app_src,
        "module app where\n  import helper\n  /// Uses helper::inc.\n  total fn main : Int = helper::inc 41\n",
    )
    .unwrap();

    let docs_dir = tmp.path().join("docs");
    let out = Command::new(hilang_bin())
        .args([
            "hidoc",
            "--module-path",
            lib_dir.to_str().unwrap(),
            "--out",
            docs_dir.to_str().unwrap(),
            "--json",
            app_src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hidoc --module-path failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let app_md = fs::read_to_string(docs_dir.join("app.md")).unwrap();
    assert!(app_md.contains("Uses helper::inc."));
}

#[test]
fn hifmt_default_prints_formatted_stdout_without_mutating_files() {
    let tmp = TempDir::new().unwrap();
    let clean = tmp.path().join("clean.hi");
    let dirty = tmp.path().join("dirty.hi");
    let clean_src = "module clean where\n  total fn f (x : Int) : Int\n    = x\n";
    let dirty_src = "module dirty where\n  total fn g (x : Int) : Int = x+1\n";
    fs::write(&clean, clean_src).unwrap();
    fs::write(&dirty, dirty_src).unwrap();

    // Default mode (no --check / --write) prints formatted output of ALL files to stdout.
    let out = Command::new(hilang_bin())
        .args(["hifmt", clean.to_str().unwrap(), dirty.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("module clean where"), "stdout={stdout}");
    assert!(stdout.contains("module dirty where"), "stdout={stdout}");
    assert!(stdout.contains("x + 1"), "stdout={stdout}");
    // Original dirty file must be untouched.
    assert_eq!(fs::read_to_string(&dirty).unwrap(), dirty_src);

    // -w writes in place.
    let w_out = Command::new(hilang_bin())
        .args(["hifmt", "-w", dirty.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(w_out.status.code(), Some(0));
    assert!(fs::read_to_string(&dirty).unwrap().contains("x + 1"));
}

#[test]
fn hirepl_counts_single_multiline_and_preload_evaluations() {
    let tmp = TempDir::new().unwrap();
    let preload = tmp.path().join("init.hi");
    fs::write(&preload, "total fn base : Int = 10\n").unwrap();

    let mut child = Command::new(hilang_bin())
        .args(["hirepl", "--json", preload.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            b":{\ntotal fn add_base (x : Int) : Int\n  = x + base\n:}\nadd_base 5\n:type add_base 5\n:quit\n",
        )
        .unwrap();

    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "hirepl failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    // 1 preload decl + 1 multiline decl + 1 expression = 3 evaluations (excluding :type and :quit).
    assert_eq!(
        report["data"]["evaluations"], 3,
        "unexpected evaluations count: {report}"
    );
    assert_eq!(report["data"]["failures"], 0);
    let lines = report["data"]["output"].as_array().unwrap();
    assert!(lines.iter().any(|v| v.as_str() == Some("15")));
}
