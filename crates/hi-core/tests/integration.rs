//! End-to-end integration tests for `hi-core` against the real repository corpus:
//! - All 5 benchmark kernels (`benchmarks/*.hi`)
//! - All 14 `testdata/kernel/accept/*.hi` fixtures
//! - All 42 `testdata/kernel/reject/*.hi` fixtures (checking stage, kernel-code, line, message)
//! - All 89 embedded `std/*.hi` modules (`std/prelude.hi` + full stdlib + `manifest_hash`)
//! - Lowering (`monomorphize`, `defunctionalize`, `specialize_known_closures`, `lower_effects`,
//!   `erase_proofs`, `seal`) and all 10 `MIDEND_PASSES` with `recertify` + `hi_kernel::check_module`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hi_base::{Module, Mult, Span, det_set};
use hi_core::{
    MIDEND_PASSES, MetaStore, Options, StageError, certify_admission, check_module_vacuity,
    contradicts, defunctionalize, elaborate, elaborate_staged, elaborate_with_notes, erase_proofs,
    interface_seal, is_vacuous, lower_effects, midend, monomorphize, proof_notes_for, recertify,
    run_midend_pass, seal, specialize_known_closures, stdlib,
};
use hi_hash::Hash;
use hi_kernel::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_SET_IN_PLACE_UNCHECKED, ATOMIC_EXCLUSIVE,
    Binding, CELL_REUSE, Case, Clause, CompOp, Decl, Pattern, PatternKind, Row, Term, TermKind,
    int_lit, int_type, type_sort, unit_type, var_term, visit_terms,
};
use hi_kernel::formula::{atom_f, lin_atom, lin_const};
use hi_kernel::{KernelError, ModuleData, check, check_module, decode_module_data};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn line_of_offset(src: &str, offset: u32) -> usize {
    let off = (offset as usize).min(src.len());
    src[..off].bytes().filter(|&b| b == b'\n').count() + 1
}

/// Extracts `(kernel_code, span, message)` from a `KernelError`, unwrapping `InDecl`.
fn error_info(err: &KernelError) -> (String, Span, String) {
    match err {
        KernelError::Diag(d) => (d.code.clone(), d.span, d.message.clone()),
        KernelError::InDecl { decl, source } => {
            let (code, span, msg) = error_info(source);
            let full_msg = if msg.contains(decl) {
                msg
            } else {
                format!("{decl}: {msg}")
            };
            (code, span, full_msg)
        }
        KernelError::Message(m) => (String::new(), Span::ZERO, format!("core: {m}")),
        KernelError::Wire(m) => ("core-wire".to_string(), Span::ZERO, m.clone()),
        KernelError::Certificate(m) => ("core-cert".to_string(), Span::ZERO, m.clone()),
    }
}

#[derive(Debug, Default)]
struct Expectation {
    code: String,
    kernel_code: String,
    line: usize,
    message: String,
}

fn parse_expectation(src: &str) -> Result<Expectation, String> {
    const PREFIX: &str = "// expect-error:";
    let mut found = None;
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix(PREFIX) else {
            continue;
        };
        if found.is_some() {
            return Err(format!("line {}: duplicate expect-error", idx + 1));
        }
        let mut s = rest.trim();
        let (code, tail) = match s.split_once(' ') {
            Some((c, t)) => (c, t.trim()),
            None => (s, ""),
        };
        let mut exp = Expectation {
            code: code.to_string(),
            ..Default::default()
        };
        s = tail;
        while !s.is_empty() {
            let (key, after_eq) = s
                .split_once('=')
                .ok_or_else(|| format!("malformed field: {s}"))?;
            let (val, next) = if let Some(q) = after_eq.strip_prefix('"') {
                let mut val = String::new();
                let mut chars = q.char_indices();
                let mut end = None;
                while let Some((i, ch)) = chars.next() {
                    if ch == '\\' {
                        if let Some((_, esc)) = chars.next() {
                            match esc {
                                'n' => val.push('\n'),
                                't' => val.push('\t'),
                                '"' => val.push('"'),
                                '\\' => val.push('\\'),
                                other => val.push(other),
                            }
                        }
                    } else if ch == '"' {
                        end = Some(i + 1);
                        break;
                    } else {
                        val.push(ch);
                    }
                }
                let end = end.ok_or_else(|| format!("unterminated quote in {key}"))?;
                (val, q[end..].trim())
            } else {
                match after_eq.split_once(' ') {
                    Some((v, n)) => (v.to_string(), n.trim()),
                    None => (after_eq.to_string(), ""),
                }
            };
            match key {
                "kernel-code" => exp.kernel_code = val,
                "line" => {
                    exp.line = val
                        .parse()
                        .map_err(|_| format!("invalid line number: {val}"))?;
                }
                "message" => exp.message = val,
                other => return Err(format!("unknown field: {other}")),
            }
            s = next;
        }
        found = Some(exp);
    }
    found.ok_or_else(|| "missing // expect-error: line".to_string())
}

fn check_source(src: &str) -> Result<(Module, ModuleData), (String, KernelError)> {
    let file_hash = Hash::bytes(src.as_bytes());
    let m = elaborate_staged(src.as_bytes(), file_hash, None, Options::default()).map_err(|e| {
        match e {
            StageError::Elaborate(err) => ("E.ELABORATE".to_string(), err),
            StageError::Admission(err) => ("E.CHECK".to_string(), err),
        }
    })?;
    check(&m).map_err(|e| ("E.CHECK".to_string(), e))?;
    let md = decode_module_data(&m.data).map_err(|e| ("E.CHECK".to_string(), e))?;
    Ok((m, md))
}

fn collect_hi_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
        .collect();
    files.sort();
    files
}

#[test]
fn benchmarks_elaborate_and_kernel_check() {
    let root = repo_root();
    let dir = root.join("benchmarks");
    let expected = [
        "array_reduce.hi",
        "bitops_hash.hi",
        "collatz.hi",
        "fib_iter.hi",
        "matmul.hi",
    ];
    let t0 = Instant::now();
    let mut failures = Vec::new();
    for name in expected {
        let path = dir.join(name);
        let src = fs::read_to_string(&path).unwrap();
        let t = Instant::now();
        match check_source(&src) {
            Ok((_m, md)) => {
                eprintln!(
                    "  [PASS] benchmark {name} ({} decls) in {:.1}ms",
                    md.decls.len(),
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
            Err((stage, e)) => {
                let (code, span, msg) = error_info(&e);
                let line = line_of_offset(&src, span.lo);
                failures.push(format!("{name}: {stage} [{code} line {line}]: {msg}"));
            }
        }
    }
    eprintln!(
        "Benchmarks total: {}/{} in {:.1}ms",
        expected.len() - failures.len(),
        expected.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    assert!(
        failures.is_empty(),
        "benchmark failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn kernel_corpus_accept_all_14() {
    let root = repo_root();
    let files = collect_hi_files(&root.join("testdata/kernel/accept"));
    assert_eq!(files.len(), 14, "expected 14 accept fixtures");
    let t0 = Instant::now();
    let mut failures = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy();
        let src = fs::read_to_string(path).unwrap();
        if let Err((stage, e)) = check_source(&src) {
            let (code, span, msg) = error_info(&e);
            let line = line_of_offset(&src, span.lo);
            failures.push(format!("{name}: {stage} [{code} line {line}]: {msg}"));
        }
    }
    eprintln!(
        "Kernel accept: {}/{} in {:.1}ms",
        files.len() - failures.len(),
        files.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    assert!(
        failures.is_empty(),
        "kernel accept failures ({}/{}):\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

#[test]
fn kernel_corpus_reject_all_42() {
    let root = repo_root();
    let files = collect_hi_files(&root.join("testdata/kernel/reject"));
    assert_eq!(files.len(), 44, "expected 44 reject fixtures");
    let t0 = Instant::now();
    let mut failures = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy();
        let src = fs::read_to_string(path).unwrap();
        let want = parse_expectation(&src)
            .unwrap_or_else(|e| panic!("{name}: bad expect-error: {e}"));
        match check_source(&src) {
            Ok(_) => {
                failures.push(format!(
                    "{name}: ACCEPTED unexpectedly; wanted {} kernel-code={} line={} msg={:?}",
                    want.code, want.kernel_code, want.line, want.message
                ));
            }
            Err((stage, err)) => {
                let (got_code, span, got_msg) = error_info(&err);
                let mut diffs = Vec::new();
                if stage != want.code {
                    diffs.push(format!("stage {stage}, want {}", want.code));
                }
                if !want.kernel_code.is_empty() && got_code != want.kernel_code {
                    diffs.push(format!(
                        "kernel-code {got_code:?}, want {:?}",
                        want.kernel_code
                    ));
                }
                let got_line = if span.lo == 0 && span.hi == 0 {
                    0
                } else {
                    line_of_offset(&src, span.lo)
                };
                if want.line != 0 && got_line != want.line {
                    diffs.push(format!("line {got_line}, want {}", want.line));
                }
                if !want.message.is_empty()
                    && !got_msg.contains(&want.message)
                    && !err.to_string().contains(&want.message)
                {
                    diffs.push(format!(
                        "message {got_msg:?} (full: {:?}) does not contain {:?}",
                        err.to_string(),
                        want.message
                    ));
                }
                if !diffs.is_empty() {
                    failures.push(format!("{name}: {}", diffs.join("; ")));
                }
            }
        }
    }
    eprintln!(
        "Kernel reject: {}/{} in {:.1}ms",
        files.len() - failures.len(),
        files.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    assert!(
        failures.is_empty(),
        "kernel reject mismatches ({}/{}):\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

#[test]
fn stdlib_all_89_modules_elaborate_and_kernel_check() {
    let paths = stdlib::std_module_paths();
    assert_eq!(paths.len(), 89, "expected 89 embedded std/*.hi modules");

    let t0 = Instant::now();
    // Verify all 89 modules (including std::prelude)
    let mut failures = Vec::new();
    match stdlib::std_modules() {
        Ok(mods) => {
            assert_eq!(mods.len(), 89);
            for info in mods {
                match stdlib::std_module(&info.path) {
                    Ok((m, _md, _h)) => {
                        if let Err(e) = check(&m) {
                            let (code, _span, msg) = error_info(&e);
                            failures.push(format!("{}: E.CHECK [{code}]: {msg}", info.path));
                        }
                    }
                    Err(e) => {
                        let (code, _span, msg) = error_info(&e);
                        failures.push(format!("{}: E.ELABORATE [{code}]: {msg}", info.path));
                    }
                }
            }
        }
        Err(_) => {
            // Collect per-module errors so we see every single failing std module!
            for p in &paths {
                match stdlib::std_module(p) {
                    Ok((m, _md, _h)) => {
                        if let Err(e) = check(&m) {
                            let (code, _span, msg) = error_info(&e);
                            failures.push(format!("{p}: E.CHECK [{code}]: {msg}"));
                        }
                    }
                    Err(e) => {
                        let (code, _span, msg) = error_info(&e);
                        failures.push(format!("{p}: E.ELABORATE [{code}]: {msg}"));
                    }
                }
            }
        }
    }
    let manifest_hex = stdlib::manifest_hash()
        .map(|h| h.to_hex())
        .unwrap_or_else(|e| format!("ERR({e})"));
    eprintln!(
        "Stdlib: {}/{} in {:.1}ms (manifest {manifest_hex})",
        paths.len() - failures.len(),
        paths.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    assert!(
        failures.is_empty(),
        "stdlib failures ({}/{}):\n{}",
        failures.len(),
        paths.len(),
        failures.join("\n")
    );
    let h = stdlib::manifest_hash().expect("manifest_hash must succeed");
    assert_ne!(h, Hash::ZERO);
}

#[test]
fn lowering_and_midend_pipeline_recertifies_and_checks() {
    let src = r#"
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
    let m = elaborate(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("elaborate pipeline test");
    check(&m).expect("initial kernel check");
    let md = decode_module_data(&m.data).expect("decode module data");

    // Verify seal & interface_seal are deterministic and non-zero
    let s1 = seal(&m).expect("seal");
    let s2 = seal(&m).expect("seal");
    assert_eq!(s1, s2);
    assert_ne!(s1, Hash::ZERO);
    let is1 = interface_seal(&md);
    assert_ne!(is1, Hash::ZERO);

    // Verify every single one of the 10 MIDEND_PASSES (including cap-strip!) with recertify + hi_kernel::check_module
    assert_eq!(MIDEND_PASSES.len(), 10);
    for &pass in MIDEND_PASSES {
        let (out, _rep) = run_midend_pass(pass, md.clone())
            .unwrap_or_else(|e| panic!("midend pass {pass} failed: {e}"));
        check_module(&out)
            .unwrap_or_else(|e| panic!("kernel check after midend pass {pass} failed: {e}"));
    }

    // Full midend + recertify + kernel check
    let (opt_md, rep) = midend(md.clone()).expect("midend");
    assert!(
        rep.branches_decided >= 1 || rep.specialized >= 1,
        "expected midend optimization on guarded/caller, got {rep:?}"
    );
    let recert = recertify(opt_md).expect("recertify after full midend");
    check_module(&recert).expect("kernel check after full midend");

    // Monomorphize + defunctionalize + specialize_known_closures + lower_effects + erase_proofs
    let mono = monomorphize(md.clone()).expect("monomorphize");
    let (defunc, _closures) = defunctionalize(mono).expect("defunctionalize");
    let (spec, _spec_count) = specialize_known_closures(defunc);
    let (eff, eff_stats) = lower_effects(spec, "run_ask").expect("lower_effects");
    assert!(eff_stats.handlers >= 1, "expected lowered handler");
    assert!(eff_stats.specialized >= 1, "expected ask_plus specialization");
    let (erased, erased_count) = erase_proofs(eff);
    assert!(erased_count >= 1, "expected at least 1 theorem proof erased");
    assert!(
        erased
            .decls
            .iter()
            .all(|d| d.proof.is_none() && d.decrease_proof.is_none()),
        "erase_proofs should clear all declaration proofs"
    );
    // A proof-erased module containing theorems MUST be rejected by kernel admission.
    assert!(
        certify_admission(erased).is_err(),
        "kernel admission must reject a module whose theorem proofs have been erased"
    );
}

#[test]
fn midend_all_10_passes_on_array_reduce_benchmark() {
    let path = repo_root().join("benchmarks/array_reduce.hi");
    let src = fs::read_to_string(&path).unwrap();
    let (_m, md) = check_source(&src).expect("array_reduce.hi should pass");
    for &pass in MIDEND_PASSES {
        let (out, rep) = run_midend_pass(pass, md.clone())
            .unwrap_or_else(|e| panic!("array_reduce midend pass {pass} failed: {e}"));
        check_module(&out)
            .unwrap_or_else(|e| panic!("array_reduce kernel check after {pass} failed: {e}"));
        if pass == "contract-specialize" {
            assert!(
                rep.specialized >= 1,
                "contract-specialize should create $spec clones on array_reduce.hi, got {rep:?}"
            );
        }
    }
}

#[test]
fn domain_reject_and_protocol_fixtures_elaborate() {
    let files = [
        "testdata/reject/consensus_byzantine.hi",
        "testdata/reject/numa_unbounded.hi",
        "testdata/reject/ppl_dependent.hi",
        "testdata/reject/ppl_handler.hi",
        "testdata/reject/ppl_measure.hi",
        "testdata/reject/ppl_posterior.hi",
        "testdata/protocol.hi",
    ];
    let mut failures = Vec::new();
    for rel in files {
        let path = repo_root().join(rel);
        let src = fs::read_to_string(&path).unwrap();
        match check_source(&src) {
            Ok(_) => {}
            Err((stage, e)) => failures.push(format!("{rel} [{stage}]: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "fixture failures ({}/{}):\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

#[test]
fn frontend_reject_fixtures_4_hi_core() {
    let files = [
        "testdata/reject/attr_malformed.hi",
        "testdata/reject/borrow_escape.hi",
        "testdata/reject/decreasing_unused.hi",
        "testdata/reject/grade_nonlinear.hi",
    ];
    let mut failures = Vec::new();
    for rel in files {
        let src = fs::read_to_string(repo_root().join(rel)).unwrap();
        let want = parse_expectation(&src)
            .unwrap_or_else(|e| panic!("{rel}: bad expect-error: {e}"));
        match check_source(&src) {
            Ok(_) => failures.push(format!("{rel}: ACCEPTED unexpectedly")),
            Err((stage, err)) => {
                let (got_code, span, got_msg) = error_info(&err);
                let mut diffs = Vec::new();
                if stage != want.code {
                    diffs.push(format!("stage {stage}, want {}", want.code));
                }
                if !want.kernel_code.is_empty() && got_code != want.kernel_code {
                    diffs.push(format!("kernel-code {got_code:?}, want {:?}", want.kernel_code));
                }
                let got_line = if span.lo == 0 && span.hi == 0 {
                    0
                } else {
                    line_of_offset(&src, span.lo)
                };
                if want.line != 0 && got_line != want.line {
                    diffs.push(format!("line {got_line}, want {}", want.line));
                }
                if !want.message.is_empty()
                    && !got_msg.contains(&want.message)
                    && !err.to_string().contains(&want.message)
                {
                    diffs.push(format!(
                        "message {got_msg:?} does not contain {:?}",
                        want.message
                    ));
                }
                if !diffs.is_empty() {
                    failures.push(format!("{rel}: {}", diffs.join("; ")));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "reject fixture mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn stdlib_prelude_disk_cache_roundtrip() {
    let t_first = Instant::now();
    let (m1, _md1, h1) = stdlib::std_module("std::prelude").expect("first std::prelude load");
    let first_ms = t_first.elapsed().as_secs_f64() * 1000.0;

    stdlib::clear_std_memory_cache();
    let t_warm = Instant::now();
    let (m2, _md2, h2) = stdlib::std_module("std::prelude").expect("warm disk std::prelude load");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(m1.hash, m2.hash, "disk cache hash mismatch");
    assert_eq!(h1, h2, "source hash mismatch");
    eprintln!("std::prelude: first={first_ms:.1}ms, warm_disk={warm_ms:.2}ms");
}

// ---------------------------------------------------------------------------
// Wave 1 (Component 1.1) Regression & Soundness Test Suite
// ---------------------------------------------------------------------------

#[test]
fn lower_effects_callee_specialization_param_cells_multishot_and_unhandled() {
    // 1. Transitive callee specialization + parameterised handler state cell (`resume k v with ...`)
    let src_state = r#"
@[no_prelude]
module test::eff_state where
  effect State {
    get : Unit -> Int
    put : Int -> Unit
  }

  handler run_state (s : Int) : State where
    op get _ => resume k s with s
    op put v => resume k () with v

  total fn bump (delta : Int) : Int ! {State} =
    let cur = perform get(()) in
    let u = perform put(cur + delta) in
    perform get(())

  total fn main (x : Int) : Int =
    handle run_state x with bump 5
"#;
    let (_m, md) = check_source(src_state).expect("elaborate state handler");
    let (lowered, stats) = lower_effects(md, "main").expect("lower_effects state handler");
    assert_eq!(stats.handlers, 1);
    assert!(
        stats.specialized >= 1,
        "expected callee `bump` to be specialized under `run_state`, got {stats:?}"
    );
    assert!(
        lowered.decls.iter().any(|d| d.name.starts_with("bump%e")),
        "expected specialized callee `bump%e*` in lowered decls"
    );
    // Verify parameterised handler allocates an arena state cell and writes updated state via `array_set%inplace%unchecked`
    let mut saw_cell_alloc = false;
    let mut saw_cell_store = false;
    for d in &lowered.decls {
        if let Some(body) = d.body.as_deref() {
            visit_terms(body, &mut |t| {
                assert_ne!(t.kind, TermKind::Handle, "residual handle in {}", d.name);
                assert_ne!(t.kind, TermKind::Resume, "residual resume in {}", d.name);
                assert_ne!(t.kind, TermKind::Perform, "residual perform in {}", d.name);
                if t.kind == TermKind::App && !t.args.is_empty() && t.args[0].kind == TermKind::Var
                {
                    if t.args[0].name == "array_new" {
                        saw_cell_alloc = true;
                    }
                    if t.args[0].name == ARRAY_SET_IN_PLACE_UNCHECKED {
                        saw_cell_store = true;
                    }
                }
                true
            });
        }
    }
    assert!(saw_cell_alloc, "parameterised handler must allocate arena state cell");
    assert!(saw_cell_store, "resume with new state must write into arena state cell");

    // 2. Multishot / non-tail handler emits Cont% / cont%apply / prompt%
    let src_ms = r#"
@[no_prelude]
module test::eff_multishot where
  effect Choose { flip : Int -> Int }

  handler multishot sum_all : Choose where
    op flip x => (resume k 1) + (resume k 2)

  total fn pick (x : Int) : Int ! {Choose} =
    let a = perform flip(x) in a + x

  total fn main (x : Int) : Int =
    handle sum_all with pick x
"#;
    let (_m2, md2) = check_source(src_ms).expect("elaborate multishot handler");
    let (lowered2, stats2) = lower_effects(md2, "main").expect("lower_effects multishot");
    assert_eq!(stats2.handlers, 1);
    assert!(
        stats2.continuations >= 1,
        "multishot handler must emit Cont% constructors, got {stats2:?}"
    );
    assert!(
        lowered2.decls.iter().any(|d| d.kind == "data" && d.name == "Cont%"),
        "expected Cont% data decl"
    );
    assert!(
        lowered2.decls.iter().any(|d| d.kind == "fn" && d.name == "cont%apply"),
        "expected cont%apply fn decl"
    );
    assert!(
        lowered2.decls.iter().any(|d| d.name.starts_with("prompt%sum_all")),
        "expected prompt%sum_all fn decl"
    );

    // 2b. Linear value captured across a multishot yield MUST be rejected
    let src_ms_lin = r#"
@[no_prelude]
module test::eff_ms_linear where
  effect Choose { flip : Int -> Int }

  handler multishot sum_all : Choose where
    op flip x => (resume k 1) + (resume k 2)

  total fn use_lin (1 v : Int) : Int ! {Choose} =
    let a = perform flip(0) in a + v

  total fn main (x : Int) : Int =
    handle sum_all with use_lin x
"#;
    let (_m2b, md2b) = check_source(src_ms_lin).expect("elaborate multishot linear");
    let ms_lin_err = lower_effects(md2b, "main")
        .expect_err("multishot yield capturing linear value must be rejected");
    assert!(
        ms_lin_err.to_string().contains("linear"),
        "expected linear capture error, got: {ms_lin_err}"
    );

    // 3. Unhandled non-native effect reached from `entry` MUST emit E.UNHANDLED (choices.md C17)
    let src_unhandled = r#"
@[no_prelude]
module test::eff_unhandled where
  effect Ask { ask : Int -> Int }

  total fn main (x : Int) : Int ! {Ask} =
    perform ask(x)
"#;
    let (_m3, md3) = check_source(src_unhandled).expect("elaborate unhandled module");
    let err = lower_effects(md3, "main")
        .expect_err("entry performing unhandled non-native op must fail with E.UNHANDLED");
    let (code, _, msg) = error_info(&err);
    assert_eq!(code, "E.UNHANDLED", "expected E.UNHANDLED, got {code}: {msg}");
    assert!(msg.contains("ask"), "expected op name in error: {msg}");
}

#[test]
fn midend_reuse_cells_lifetime_place_laws_atom_linearize_and_shadowing() {
    // 1. FP² cell reuse (`reuse%cell`) on unique dead constructor cell
    let src_reuse = r#"
@[no_prelude]
module test::cell_reuse where
  data BoxInt where
    MkBox : Int -> BoxInt

  total fn inc_box (1 b : BoxInt) : BoxInt =
    match b with
      | MkBox n => MkBox (n + 1)

  total fn main (x : Int) : BoxInt =
    let 1 b = MkBox x in inc_box b
"#;
    let (_m, md) = check_source(src_reuse).expect("elaborate cell_reuse");
    let (reused_md, rep) = run_midend_pass("inplace-update", md).expect("inplace-update");
    assert!(
        rep.cells_reused >= 1,
        "expected FP² cell reuse in inc_box, got {rep:?}"
    );
    check_module(&reused_md).expect("kernel check after FP² cell reuse");
    let mut saw_reuse_mark = false;
    for d in &reused_md.decls {
        if d.name == "inc_box"
            && let Some(body) = d.body.as_deref()
        {
            visit_terms(body, &mut |t| {
                if t.text == CELL_REUSE {
                    saw_reuse_mark = true;
                }
                true
            });
        }
    }
    assert!(saw_reuse_mark, "expected reuse%cell mark in inc_box");

    // 2. lifetime-place MUST NOT fire on non-last use of a unique array, and MUST fire on provably final use
    let src_lifetime = r#"
@[no_prelude]
module test::lifetime where
  total fn two_reads (n : {v : Int | v ≥ 2}) : Int ! {alloc} =
    let 1 a = array_new n 0 in
    let x = array_get a 0 in
    let y = array_get a 1 in
    x + y

  total fn one_read (n : {v : Int | v ≥ 1}) : Int ! {alloc} =
    let 1 a = array_new n 0 in
    array_get a 0
"#;
    let (_m2, md2) = check_source(src_lifetime).expect("elaborate lifetime");
    let (lt_md, lt_rep) = run_midend_pass("lifetime-place", md2).expect("lifetime-place");
    check_module(&lt_md).expect("kernel check after lifetime-place");
    assert_eq!(
        lt_rep.arrays_released, 1,
        "only one_read's single use should become array_get%last, not two_reads: {lt_rep:?}"
    );
    for d in &lt_md.decls {
        if d.name == "two_reads"
            && let Some(body) = d.body.as_deref()
        {
            visit_terms(body, &mut |t| {
                if t.kind == TermKind::Var {
                    assert_ne!(
                        t.name, ARRAY_GET_LAST,
                        "lifetime-place must NOT fire on non-last use in two_reads"
                    );
                    assert_ne!(
                        t.name, ARRAY_GET_LAST_UNCHECKED,
                        "lifetime-place must NOT fire on non-last use in two_reads"
                    );
                }
                true
            });
        }
    }

    // 3. @[law] parameterized pattern matching rewrite in proof-rewrite
    let src_law = r#"
@[no_prelude]
module test::law_rewrite where
  data Wrap where
    MkW : Int -> Wrap

  total fn get_w (w : Wrap) : Int =
    match w with
      | MkW n => n

  total fn id_w (w : Wrap) : Wrap = w

  @[law]
  theorem get_id_w (w : Wrap) : get_w (id_w w) = get_w w := by { simp }

  total fn use_it (y : Int) : Int = get_w (id_w (MkW (y + 1)))
"#;
    let (_m3, md3) = check_source(src_law).expect("elaborate law_rewrite");
    let (law_md, law_rep) = run_midend_pass("proof-rewrite", md3).expect("proof-rewrite");
    check_module(&law_md).expect("kernel check after @[law] proof-rewrite");
    assert!(
        law_rep.laws_applied >= 1,
        "expected parameterized @[law] get_id_w to fire on `get_w (id_w (MkW (y + 1)))`, got {law_rep:?}"
    );

    // 3b. proof-rewrite MUST NOT reuse cached array read across `let` shadowing of index or array
    let src_shadow = r#"
@[no_prelude]
module test::read_shadow where
  total fn shadow_idx (n : {v : Int | v ≥ 2}) : Int ! {alloc} =
    let a = array_new n 10 in
    let i = 0 in
    let x = array_get a i in
    let i = 1 in
    let y = array_get a i in
    x + y
"#;
    let (_m3b, md3b) = check_source(src_shadow).expect("elaborate read_shadow");
    let (sh_md, sh_rep) = run_midend_pass("proof-rewrite", md3b).expect("proof-rewrite shadow");
    check_module(&sh_md).expect("kernel check after proof-rewrite shadow");
    assert_eq!(
        sh_rep.values_reused, 0,
        "proof-rewrite must invalidate known_reads when let shadows index variable i: {sh_rep:?}"
    );

    // 4. atom-linearize marks ATOMIC_EXCLUSIVE instead of deleting TermKind::Atomic
    let src_atomic = r#"
@[no_prelude]
module test::atom_lin where
  total fn main (n : {v : Int | v ≥ 1}) : Int ! {alloc, atom} =
    let 1 a = array_new n 7 in
    atomic { array_get a 0 }
"#;
    let (_m4, md4) = check_source(src_atomic).expect("elaborate atom_lin");
    let (at_md, at_rep) = run_midend_pass("atom-linearize", md4).expect("atom-linearize");
    check_module(&at_md).expect("kernel check after atom-linearize");
    assert!(
        at_rep.fences_elided >= 1,
        "expected atom-linearize to mark exclusive atomic, got {at_rep:?}"
    );
    let mut saw_exclusive = false;
    for d in &at_md.decls {
        if d.name == "main"
            && let Some(body) = d.body.as_deref()
        {
            visit_terms(body, &mut |t| {
                if t.kind == TermKind::Atomic && t.text == ATOMIC_EXCLUSIVE {
                    saw_exclusive = true;
                }
                true
            });
        }
    }
    assert!(
        saw_exclusive,
        "atom-linearize must preserve TermKind::Atomic and set text = ATOMIC_EXCLUSIVE"
    );
}

#[test]
fn defunctionalize_partial_application_closureabi_and_erase_handler_proofs() {
    // Under-application of 2-arg function creates partial-application closure constructor
    let src = r#"
@[no_prelude]
module test::partial_app where
  total fn add2 (a : Int) (b : Int) : Int = a + b
  total fn apply1 (f : Int -> Int) (x : Int) : Int = f x
  total fn main (x : Int) : Int = apply1 (add2 10) x
"#;
    let (_m, md) = check_source(src).expect("elaborate partial_app");
    let (defunc, closures) = defunctionalize(md).expect("defunctionalize partial_app");
    assert!(
        closures >= 2,
        "expected global closure + partial-application closure constructor, got {closures}"
    );
    let fn_data = defunc
        .decls
        .iter()
        .find(|d| d.kind == "data" && d.name == "Fn%")
        .expect("Fn% data decl");
    assert!(
        fn_data.ctors.len() >= 2,
        "Fn% should include both Clo%0 (add2) and its partial-application ctor"
    );
    assert!(
        defunc.decls.iter().any(|d| d.kind == "fn" && d.name == "apply%1"),
        "expected apply%1 dispatch function"
    );

    // erase_proofs must also erase TermKind::Proof / TermKind::Assume inside handler clauses
    let md_handler_proof = ModuleData {
        version: 1,
        module: "test::handler_proof".to_string(),
        decls: vec![Decl {
            kind: "handler".to_string(),
            name: "h".to_string(),
            clauses: vec![Clause {
                name: "op1".to_string(),
                patterns: vec![Some(Pattern {
                    kind: PatternKind::Var,
                    name: "x".to_string(),
                    ..Pattern::default()
                })],
                body: Some(Box::new(Term {
                    kind: TermKind::Let,
                    binds: vec![Binding::new("_p", Mult::Erased, unit_type())],
                    args: vec![
                        Term {
                            kind: TermKind::Proof,
                            ..Term::default()
                        },
                        var_term("x"),
                    ],
                    ..Term::default()
                })),
                span: Span::ZERO,
            }],
            ..Decl::default()
        }],
        ..ModuleData::default()
    };
    let (erased, count) = erase_proofs(md_handler_proof);
    assert_eq!(count, 1, "erase_proofs must erase Proof inside handler clause");
    let clause_body = erased.decls[0].clauses[0].body.as_deref().unwrap();
    assert_eq!(
        clause_body.args[0].kind,
        TermKind::Unit,
        "Proof inside handler clause must be replaced with Unit"
    );
}

#[test]
fn unify_rejects_universe_mismatch_contradictory_refines_and_zonks_cases() {
    let mut ms = MetaStore::new();

    // Type 0 != Type 1
    assert!(
        ms.unify(&type_sort(0), &type_sort(1), &det_set(), None).is_err(),
        "unify must reject Type 0 =?= Type 1"
    );

    // Differing effect rows on Pi
    let pi_pure = Term {
        kind: TermKind::Pi,
        binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
        args: vec![int_type()],
        effect: Row::empty(),
        ..Term::default()
    };
    let pi_io = Term {
        effect: Row::single("io"),
        ..pi_pure.clone()
    };
    assert!(
        ms.unify(&pi_pure, &pi_io, &det_set(), None).is_err(),
        "unify must reject Pi with differing effect rows"
    );

    // Alpha-equivalent Refine unifies, contradictory Refine is rejected
    let ref_v_ge0 = Term {
        kind: TermKind::Refine,
        binds: vec![Binding::new("v", Mult::Unrestricted, int_type())],
        formula: Some(atom_f(lin_atom("v"), CompOp::Ge, lin_const(0))),
        ..Term::default()
    };
    let ref_x_ge0 = Term {
        kind: TermKind::Refine,
        binds: vec![Binding::new("x", Mult::Unrestricted, int_type())],
        formula: Some(atom_f(lin_atom("x"), CompOp::Ge, lin_const(0))),
        ..Term::default()
    };
    let ref_v_lt0 = Term {
        kind: TermKind::Refine,
        binds: vec![Binding::new("v", Mult::Unrestricted, int_type())],
        formula: Some(atom_f(lin_atom("v"), CompOp::Lt, lin_const(0))),
        ..Term::default()
    };
    assert!(
        ms.unify(&ref_v_ge0, &ref_x_ge0, &det_set(), None).is_ok(),
        "alpha-equivalent Refine types must unify"
    );
    assert!(
        ms.unify(&ref_v_ge0, &ref_v_lt0, &det_set(), None).is_err(),
        "contradictory Refine types must NOT unify"
    );

    // zonk & occurs_meta traverse Match cases
    let meta = ms.fresh(Span::ZERO);
    let m_term = Term {
        kind: TermKind::Match,
        args: vec![var_term("s")],
        cases: vec![Case {
            pattern: Some(Pattern {
                kind: PatternKind::Wildcard,
                ..Pattern::default()
            }),
            body: Some(Box::new(meta.clone())),
            span: Span::ZERO,
        }],
        ..Term::default()
    };
    assert!(hi_core::unify::occurs_meta(&m_term));
    assert!(hi_core::unify::occurs(&meta.name, &m_term));
    ms.unify(&meta, &int_lit(42), &det_set(), None).unwrap();
    let (zonked, pending) = ms.zonk(&m_term);
    assert!(!pending);
    assert_eq!(zonked.cases[0].body.as_deref().unwrap().text, "42");
}

#[test]
fn comptime_purity_vacuity_and_proof_notes() {
    // 1. comptime rejects local variable capture
    let bad_local = r#"
@[no_prelude]
module test::ct_local where
  total fn f (x : Int) : Int = comptime { x + 1 }
"#;
    assert!(
        elaborate(bad_local.as_bytes(), Hash::bytes(bad_local.as_bytes())).is_err(),
        "comptime must reject reference to enclosing local parameter x"
    );

    // 2. comptime rejects non-empty effect
    let bad_effect = r#"
@[no_prelude]
module test::ct_eff where
  effect Ping { ping : Unit -> Int }
  total fn do_ping (_ : Unit) : Int ! {Ping} = perform ping(())
  total fn f (_ : Unit) : Int ! {Ping} = comptime { do_ping () }
"#;
    assert!(
        elaborate(bad_effect.as_bytes(), Hash::bytes(bad_effect.as_bytes())).is_err(),
        "comptime must reject effectful expression"
    );

    // 3. Vacuity check detects contradictory hypotheses
    assert!(contradicts(&["x ≥ 1".to_string(), "x ≤ 0".to_string()], &[]).unwrap());
    assert!(!contradicts(&["x ≥ 1".to_string()], &[]).unwrap());

    let src_vac = r#"
//! Proof note: vacuous theorem test
@[no_prelude]
module test::vac where
  theorem vac_thm (x : {v : Int | v ≥ 1 ∧ v ≤ 0}) : x = 42 := by { omega }
  theorem ok_thm (x : Int) : x + 0 = x := by { omega }
"#;
    let elab = elaborate_with_notes(
        src_vac.as_bytes(),
        Hash::bytes(src_vac.as_bytes()),
        None,
        Options::default(),
    )
    .expect("elaborate_with_notes");
    assert_eq!(elab.proof_notes.len(), 1);
    assert!(elab.proof_notes[0].contains("vacuous theorem test"));
    assert_eq!(proof_notes_for(elab.module.hash), elab.proof_notes);

    let md = decode_module_data(&elab.module.data).unwrap();
    assert!(is_vacuous(&md, "vac_thm").unwrap());
    assert!(!is_vacuous(&md, "ok_thm").unwrap());
    let diags = check_module_vacuity(&md).unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].code, "W.VACUOUS");
}
