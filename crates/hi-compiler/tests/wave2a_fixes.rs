//! Wave 2A-1 comprehensive verification suite covering:
//! 1. Offline `hi.pkg`/`hi.lock` workspace discovery, strict package root resolution, and `E.PACKAGES`
//! 2. `--backend=llvm` object validation (`validate_llvm_object`) & `--strict` enforcement
//! 3. Real DWARF 5 (`DebugInfoExt`) & `.eh_frame` FDE presence (verified via `object` + `gimli`)
//! 4. Symbolic `--emit=asm` across x86-64, AArch64, RISC-V 64, Wasm32, and eBPF
//! 5. Strict C18 `E.ENTRY` ABI rejection (mixed, non-scalar, non-linear, overflowing refinements, eBPF context)
//! 6. `PassError::DomainDiag` preserving `DiagSpan` & `kernel-code` fact (including `MidEndRun` cache)
//! 7. `lint_analyzed`, `W.LINT.*` / `E.LINT.*` codes, and attributed `@[...] fn` `missing-total`
//! 8. `generate_docs_with_options` (imports, workspace packages, and error propagation)
//! 9. `ReplSession` user-relative error `line:col`, preserved `Display` error, solver respect, workspace packages

use std::fs;
use std::path::{Path, PathBuf};

use gimli::{BaseAddresses, EhFrame, EndianSlice, LittleEndian, UnwindSection};
use hi_base::Severity;
use hi_compiler::{
    LintOptions, Options, Program, ReplOutcome, ReplSession, apply_fixes, compile,
    discover_workspace_packages, generate_docs_with_options, lint, lint_analyzed,
    lint_with_severity,
};
use hi_hash::Hash;
use hi_mir::STAGE_ENCODE;
use object::{Object, ObjectSection};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn create_workspace_with_packages(root: &Path) -> (PathBuf, PathBuf) {
    // Package `beta` (transitive dependency of `alpha`, NOT required by workspace).
    let beta_dir = root.join("pkgs/beta");
    fs::create_dir_all(beta_dir.join("beta")).unwrap();
    fs::write(
        beta_dir.join("hi.pkg"),
        "package(name = \"beta\", version = \"1.0.0\")\n",
    )
    .unwrap();
    fs::write(
        beta_dir.join("beta/secret.hi"),
        "module beta::secret where\n  total fn hidden (x : Int) : Int = x + 100\n",
    )
    .unwrap();

    // Package `alpha` (directly required by workspace, depends on `beta`).
    let alpha_dir = root.join("pkgs/alpha");
    fs::create_dir_all(alpha_dir.join("alpha")).unwrap();
    fs::write(
        alpha_dir.join("hi.pkg"),
        "package(name = \"alpha\", version = \"1.0.0\")\nrequire(name = \"beta\", version = \"1.0.0\", path = \"../beta\")\n",
    )
    .unwrap();
    fs::write(
        alpha_dir.join("alpha/math.hi"),
        "module alpha::math where\n  import beta::secret\n  total fn bump (x : Int) : Int = beta::secret::hidden x + 1\n",
    )
    .unwrap();

    // Workspace manifest requiring only `alpha` (not `beta`).
    let ws_dir = root.join("ws");
    fs::create_dir_all(ws_dir.join("src")).unwrap();
    fs::write(
        ws_dir.join("hi.pkg"),
        "package(name = \"app\", version = \"0.1.0\")\nrequire(name = \"alpha\", version = \"1.0.0\", path = \"../pkgs/alpha\")\n",
    )
    .unwrap();

    // Decoy module directory to verify `alpha::...` resolves strictly from package `alpha`
    // and NEVER falls through to `module_paths`.
    let decoy_dir = root.join("decoy");
    fs::create_dir_all(decoy_dir.join("alpha")).unwrap();
    fs::write(
        decoy_dir.join("alpha/missing.hi"),
        "module alpha::missing where\n  total fn decoy : Int = 999\n",
    )
    .unwrap();

    (ws_dir, decoy_dir)
}

#[test]
fn workspace_package_discovery_resolution_and_visibility() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (ws_dir, decoy_dir) = create_workspace_with_packages(tmp.path());

    // 1. Valid direct package import (with transitive `beta` inside `alpha`).
    let main_path = ws_dir.join("src/main.hi");
    let good_src = b"module app::main where\n  import alpha::math\n  total fn main (n : Int) : Int = alpha::math::bump n\n";
    fs::write(&main_path, good_src).unwrap();

    let pkgs = discover_workspace_packages(&main_path)
        .expect("discover_workspace_packages")
        .expect("enclosing workspace found");
    assert!(pkgs.contains_key("alpha"));
    assert!(pkgs.contains_key("beta"));

    let opts = Options {
        emit: "check".to_owned(),
        solver: "kernel".to_owned(),
        source_path: Some(main_path.clone()),
        ..Options::default()
    };
    let (_, rep) = compile(good_src, &opts).expect("compile workspace program importing alpha::math");
    assert!(rep.manifest.is_some());

    // 2. Undeclared transitive package import (`beta::secret`) must emit E.PACKAGES with span.
    let bad_import_path = ws_dir.join("src/bad_import.hi");
    let bad_import_src = b"module app::bad where\n  import beta::secret\n  total fn main (n : Int) : Int = beta::secret::hidden n\n";
    fs::write(&bad_import_path, bad_import_src).unwrap();
    let bad_opts = Options {
        emit: "check".to_owned(),
        solver: "kernel".to_owned(),
        source_path: Some(bad_import_path),
        ..Options::default()
    };
    let err = compile(bad_import_src, &bad_opts)
        .expect_err("undeclared transitive package import must fail");
    assert_eq!(err.code, "E.PACKAGES", "got error: {err}");
    assert!(
        err.message.contains("does not require package beta"),
        "unexpected E.PACKAGES message: {}",
        err.message
    );
    assert!(
        err.diagnostics.iter().any(|d| d.code == "E.PACKAGES" && d.span.line == 2),
        "expected located E.PACKAGES diag at line 2, got {:?}",
        err.diagnostics
    );

    // 3. Declaring a module inside a required package's namespace must emit E.PACKAGES.
    let hijack_path = ws_dir.join("src/hijack.hi");
    let hijack_src = b"module alpha::hijack where\n  total fn main : Int = 0\n";
    fs::write(&hijack_path, hijack_src).unwrap();
    let hijack_opts = Options {
        emit: "check".to_owned(),
        solver: "kernel".to_owned(),
        source_path: Some(hijack_path),
        ..Options::default()
    };
    let err = compile(hijack_src, &hijack_opts)
        .expect_err("declaring module inside package namespace must fail");
    assert_eq!(err.code, "E.PACKAGES");

    // 4. `alpha::missing` must NOT fall through to `decoy_dir` in `module_paths`.
    let fallback_path = ws_dir.join("src/no_fallback.hi");
    let fallback_src = b"module app::nofb where\n  import alpha::missing\n  total fn main : Int = alpha::missing::decoy\n";
    fs::write(&fallback_path, fallback_src).unwrap();
    let fallback_opts = Options {
        emit: "check".to_owned(),
        solver: "kernel".to_owned(),
        module_paths: vec![decoy_dir],
        source_path: Some(fallback_path),
        ..Options::default()
    };
    let err = compile(fallback_src, &fallback_opts)
        .expect_err("alpha::missing must resolve strictly from package alpha, not module_paths");
    assert!(
        err.message.contains("alpha"),
        "expected strict package alpha error, got {err}"
    );
}

#[test]
fn llvm_backend_validates_object_and_records_stage_encode() {
    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_err()
    {
        return;
    }

    let src = b"module test::llvm_val where\n  total fn main (n : Int) : Int = n + 1\n";
    let opts = Options {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        backend: "llvm".to_owned(),
        emit: "obj".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        ..Options::default()
    };

    let (obj_bytes, rep) = compile(src, &opts).expect("compile --backend=llvm --emit=obj");
    assert!(obj_bytes.starts_with(b"\x7fELF"));
    assert!(rep.text_bytes > 0, "expected non-zero LLVM .text bytes");

    let br = rep.backend_report.as_ref().expect("backend_report");
    let encode_records: Vec<_> = br
        .validation
        .iter()
        .filter(|v| v.pass == STAGE_ENCODE)
        .collect();
    assert!(
        !encode_records.is_empty(),
        "expected validate_llvm_object to record STAGE_ENCODE validation entries"
    );
    assert!(
        encode_records.iter().all(|v| !v.claims.is_empty()),
        "expected non-empty STAGE_ENCODE claims"
    );

    let mv = rep
        .manifest
        .as_ref()
        .and_then(|m| m.machine_validation.as_deref())
        .unwrap_or("");
    assert!(
        !mv.starts_with("none:"),
        "--backend=llvm --emit=obj must not return none bypass, got {mv:?}"
    );

    // By contrast, `--emit=llvm` text IR returns `"none: ..."`.
    let ir_opts = Options {
        emit: "llvm".to_owned(),
        ..opts
    };
    let (_, ir_rep) = compile(src, &ir_opts).expect("compile --backend=llvm --emit=llvm");
    let ir_mv = ir_rep
        .manifest
        .as_ref()
        .and_then(|m| m.machine_validation.as_deref())
        .unwrap_or("");
    assert!(
        ir_mv.starts_with("none:"),
        "expected none for --emit=llvm text IR, got {ir_mv:?}"
    );
}

#[test]
fn dwarf5_and_eh_frame_fdes_present_in_compiled_elf() {
    let src = b"module test::debug_cfi where\n  total fn helper (a : Int) (b : Int) : Int = a * 3 + b\n  total fn main (n : Int) : Int = helper n (n + 1)\n";
    let opts = Options {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        target_cpu: "x86-64".to_owned(),
        emit: "elf".to_owned(),
        opt: 0,
        solver: "kernel".to_owned(),
        source_path: Some(PathBuf::from("debug_cfi.hi")),
        ..Options::default()
    };

    let (elf_bytes, rep) = compile(src, &opts).expect("compile debug_cfi elf");
    let manifest = rep.manifest.as_ref().expect("manifest");
    assert!(manifest.extra.contains_key("pass_diag_count"));
    assert!(manifest.extra.contains_key("certificate_count"));

    let obj = object::File::parse(elf_bytes.as_slice()).expect("parse ELF with object");

    // 1. Verify DWARF 5 sections exist and parse via `gimli::Dwarf`.
    for sec_name in [".debug_info", ".debug_abbrev", ".debug_line", ".debug_str"] {
        let sec = obj
            .section_by_name(sec_name)
            .unwrap_or_else(|| panic!("missing DWARF 5 section {sec_name}"));
        assert!(
            !sec.data().unwrap().is_empty(),
            "DWARF 5 section {sec_name} must be non-empty"
        );
    }

    let dwarf = gimli::Dwarf::load(|id| -> Result<EndianSlice<'_, LittleEndian>, gimli::Error> {
        let data = obj
            .section_by_name(id.name())
            .and_then(|s| s.data().ok())
            .unwrap_or(&[]);
        Ok(EndianSlice::new(data, LittleEndian))
    })
    .expect("gimli::Dwarf::load");

    let mut units = dwarf.units();
    let header = units
        .next()
        .expect("iterate DWARF units")
        .expect("at least one DWARF compile unit");
    assert_eq!(header.version(), 5, "expected DWARF version 5");

    // 2. Verify `.eh_frame` exists and contains parsed CIE + FDE entries via `gimli::EhFrame`.
    let eh_sec = obj
        .section_by_name(".eh_frame")
        .expect("missing .eh_frame section");
    let eh_data = eh_sec.data().expect("read .eh_frame");
    assert!(!eh_data.is_empty(), ".eh_frame must be non-empty");

    let eh_frame = EhFrame::new(eh_data, LittleEndian);
    let bases = BaseAddresses::default().set_eh_frame(eh_sec.address());
    let mut entries = eh_frame.entries(&bases);
    let mut cie_count = 0usize;
    let mut fde_count = 0usize;
    while let Some(entry) = entries.next().expect("parse .eh_frame entry") {
        match entry {
            gimli::CieOrFde::Cie(_) => cie_count += 1,
            gimli::CieOrFde::Fde(partial) => {
                let fde = partial
                    .parse(|_, b, off| eh_frame.cie_from_offset(b, off))
                    .expect("parse FDE");
                assert!(fde.len() > 0, "FDE must cover non-empty code range");
                fde_count += 1;
            }
        }
    }
    assert!(cie_count >= 1, "expected at least 1 CIE in .eh_frame");
    assert!(
        fde_count >= 2,
        "expected FDEs for compiled functions, got {fde_count}"
    );
}

#[test]
fn symbolic_emit_asm_across_all_targets() {
    let src = b"module test::asm_sym where\n  total fn main (n : Int) : Int = n + 7\n";

    let cases: &[(&str, &str, &str)] = &[
        ("x86_64-unknown-linux-gnu", "x86-64", ".globl"),
        ("aarch64-unknown-linux-gnu", "armv8.1-a", ".globl"),
        ("riscv64-unknown-linux-gnu", "rva22u64", ".globl"),
        ("wasm32-wasi", "", "(module"),
        ("bpfel-unknown-none", "", "exit"),
    ];

    for &(triple, cpu, expected_token) in cases {
        let opts = Options {
            target: triple.to_owned(),
            target_cpu: cpu.to_owned(),
            emit: "asm".to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            ..Options::default()
        };
        let (asm, _) = compile(src, &opts)
            .unwrap_or_else(|e| panic!("--emit=asm failed for {triple}: {e}"));
        let text = String::from_utf8(asm).expect("utf8 assembly listing");
        assert!(
            text.contains(expected_token),
            "{triple}: expected {expected_token:?} in symbolic assembly, got:\n{text}"
        );
        assert!(
            !text.contains("\t.byte\t0x"),
            "{triple}: assembly should be symbolic, not raw .byte hex:\n{text}"
        );
    }
}

#[test]
fn strict_c18_entry_abi_enforcement() {
    let invalid_cases: &[(&str, &str, &str)] = &[
        (
            "bool_param",
            "module c18::bad_bool where\n  total fn main (b : Bool) : Int = if b then 1 else 0\n",
            "unsupported type",
        ),
        (
            "string_param",
            "module c18::bad_str where\n  total fn main (s : String) : Int = 0\n",
            "unsupported type",
        ),
        (
            "mixed_array_and_int",
            "module c18::bad_mix where\n  total fn main (args : Array String) (n : Int) : Int = n\n",
            "unsupported type",
        ),
        (
            "nonlinear_refinement",
            "module c18::bad_nonlin where\n  total fn main (n : {n : Int | n * n ≥ 0}) : Int = n\n",
            "n*n",
        ),
        (
            "overflowing_refinement",
            "module c18::bad_ovf where\n  total fn main (a : Int) (b : Int) (c : {c : Int | 9000000000000000000 * a + 9000000000000000000 * b + 9000000000000000000 * c ≥ 0}) : Int = a + b + c\n",
            "128-bit",
        ),
    ];

    let native_opts = Options {
        emit: "obj".to_owned(),
        solver: "kernel".to_owned(),
        ..Options::default()
    };

    for &(name, src, want_substr) in invalid_cases {
        let err = compile(src.as_bytes(), &native_opts)
            .expect_err(&format!("C18 must reject {name} with E.ENTRY"));
        assert_eq!(err.code, "E.ENTRY", "{name}: expected E.ENTRY, got {err}");
        assert!(
            err.message.contains(want_substr),
            "{name}: expected {want_substr:?} in E.ENTRY message, got: {}",
            err.message
        );
    }

    // Valid 128-bit linear refinement on Int/Nat passes.
    let valid_ref = b"module c18::ok_ref where\n  total fn main (n : {n : Int | n \xe2\x89\xa5 0 \xe2\x88\xa7 n \xe2\x89\xa4 100}) : Int = n\n";
    compile(valid_ref, &native_opts).expect("valid linear refinement must pass C18");

    // Valid single `Array String` passes.
    let valid_argv = b"module c18::ok_argv where\n  total fn main (args : Array String) : Int = array_len args\n";
    compile(valid_argv, &native_opts).expect("valid Array String entry must pass C18");

    // eBPF context accepted on `bpfel-unknown-none`, rejected on `x86_64-unknown-linux-gnu`.
    let bpf_src = b"module c18::bpf_ctx where\n  data XdpMd where\n    MkXdp : Int -> XdpMd\n  @[section(\"xdp\")]\n  total fn main (_c : XdpMd) : Int = 2\n";
    let (bpf_prog, _) = Program::frontend(
        bpf_src,
        &Options {
            target: "bpfel-unknown-none".to_owned(),
            solver: "kernel".to_owned(),
            ..Options::default()
        },
    )
    .expect("frontend bpf_ctx");
    hi_compiler::lower::check_entry_for_target(bpf_prog.core_data(), hi_mir::Target::Bpf)
        .expect("XdpMd entry must pass C18 check on Target::Bpf");

    let x86_bpf_opts = Options {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        emit: "obj".to_owned(),
        solver: "kernel".to_owned(),
        ..Options::default()
    };
    let err = compile(bpf_src, &x86_bpf_opts)
        .expect_err("XdpMd entry must fail with E.ENTRY on x86_64-unknown-linux-gnu");
    assert_eq!(err.code, "E.ENTRY");
}

#[test]
fn domain_diag_preserves_span_and_kernel_code_fact_including_cache() {
    let path = repo_root().join("testdata/reject/secure_boundary.hi");
    let src = fs::read(&path).expect("read secure_boundary.hi");

    let opts = Options {
        emit: "check".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        source_path: Some(path.clone()),
        ..Options::default()
    };

    // Call twice through Program::backend to verify cached MidEndRun preserves full CompileError.
    let (prog, _) = Program::frontend(&src, &opts).expect("frontend succeeds");
    for attempt in 1..=2 {
        let err = prog
            .backend(&opts)
            .expect_err(&format!("attempt {attempt}: secure_boundary must fail E.PASS"));
        assert_eq!(err.code, "E.PASS");
        assert!(
            err.message.contains("across the trust boundary"),
            "attempt {attempt}: unexpected message: {}",
            err.message
        );
        let d = err
            .diagnostics
            .first()
            .expect("expected structured DomainDiag diagnostic");
        assert_eq!(d.code, "E.PASS");
        assert_eq!(d.span.line, 13, "expected line 13, got {:?}", d.span);
        assert!(
            d.span.file.ends_with("secure_boundary.hi"),
            "expected file path in span, got {:?}",
            d.span
        );
        assert!(
            d.facts
                .iter()
                .any(|f| f.kind == "kernel-code" && f.value == "domain-secure"),
            "expected kernel-code=domain-secure fact, got {:?}",
            d.facts
        );
    }
}

#[test]
fn lint_analyzed_error_severity_and_attributed_missing_total() {
    let src = "module lint::attr where\n  @[domain(\"app\")]\n  fn inc (x : Int) (unused : Int) : Int = x + 1\n";
    let bytes = src.as_bytes();
    let hash = Hash::bytes(bytes);

    let file = hi_syntax::parse(bytes, hash).expect("parse");
    let (prog, _) = Program::frontend(
        bytes,
        &Options {
            solver: "kernel".to_owned(),
            ..Options::default()
        },
    )
    .expect("frontend");

    let analyzed = lint_analyzed(bytes, &file, prog.core_data(), &LintOptions::default());
    assert!(
        analyzed.iter().any(|d| d.code == "W.LINT.UNUSED_BINDING"),
        "expected W.LINT.UNUSED_BINDING from lint_analyzed, got {analyzed:?}"
    );
    assert!(
        analyzed.iter().any(|d| d.code == "W.LINT.MISSING_TOTAL"),
        "expected W.LINT.MISSING_TOTAL on @[domain(\"app\")] fn, got {analyzed:?}"
    );

    let fixed = apply_fixes(src, &analyzed);
    assert!(
        fixed.contains("@[domain(\"app\")]\n  total fn inc"),
        "missing-total fix must insert `total ` before `fn` after @[domain(...)]: {fixed}"
    );
    assert!(
        fixed.contains("_unused"),
        "unused-binding fix must rename unused param: {fixed}"
    );
    let after = lint(fixed.as_bytes(), &LintOptions::default()).expect("lint after fixes");
    assert!(after.is_empty(), "expected zero lints after fixes, got {after:?}");

    // `--level=error` emits `E.LINT.*` codes with Severity::Error.
    let err_diags = lint_with_severity(bytes, &LintOptions::default(), Severity::Error)
        .expect("lint error severity");
    assert!(err_diags.iter().all(|d| d.severity == Severity::Error));
    assert!(
        err_diags.iter().any(|d| d.code == "E.LINT.MISSING_TOTAL"),
        "expected E.LINT.MISSING_TOTAL, got {err_diags:?}"
    );
    assert!(
        err_diags.iter().any(|d| d.code == "E.LINT.UNUSED_BINDING"),
        "expected E.LINT.UNUSED_BINDING, got {err_diags:?}"
    );
}

#[test]
fn generate_docs_with_options_resolves_imports_packages_and_propagates_errors() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (ws_dir, _) = create_workspace_with_packages(tmp.path());

    // 1. Resolves workspace package imports and renders checked CORE types.
    let app_path = ws_dir.join("src/app.hi");
    let app_src = "module app::doc where\n  import alpha::math\n  /// Uses package alpha.\n  total fn compute (n : Int) : Int = alpha::math::bump n\n";
    fs::write(&app_path, app_src).unwrap();

    let docs = generate_docs_with_options(&[(app_path, app_src.to_owned())], &[])
        .expect("generate_docs_with_options with workspace package");
    assert!(docs.iter().any(|d| d.filename == "app_doc.md" && d.markdown.contains("Uses package alpha.")));
    assert!(docs.iter().any(|d| d.filename == "index.md" && d.markdown.contains("app::doc")));

    // 2. Propagates elaboration error instead of silently falling back to surface syntax.
    let bad_path = tmp.path().join("bad.hi");
    let bad_src = "module doc::bad where\n  total fn broken (x : Int) : Int = x + \"nope\"\n";
    let err = generate_docs_with_options(&[(bad_path, bad_src.to_owned())], &[])
        .expect_err("ill-typed source must fail doc generation");
    assert!(
        err.code == "E.ELABORATE" || err.code == "E.CHECK",
        "expected E.ELABORATE or E.CHECK, got {err}"
    );
}

#[test]
fn repl_relative_error_positions_display_error_and_workspace_packages() {
    let mut repl = ReplSession::new(Options {
        solver: "kernel".to_owned(),
        ..Options::default()
    });

    // 1. Multi-line expression error reports user-relative line:col (line 2, not wrapper line 5+).
    let err = repl
        .eval_input("let x = 1 in\n  x + unknown_var")
        .expect_err("unbound variable must fail");
    let diag = err.diagnostics.first().expect("expected diagnostic");
    assert_eq!(
        diag.span.line, 2,
        "expected user-relative line 2 (not wrapper line), got {:?} (msg={})",
        diag.span, err.message
    );
    assert!(
        diag.span.col <= 10,
        "expected user-relative column without 8-space wrapper indent, got {:?} (msg={})",
        diag.span,
        err.message
    );
    assert!(
        err.message.starts_with("2:"),
        "expected message to begin with user-relative 2:<col>:, got {}",
        err.message
    );

    // 2. Unprintable custom data type preserves Display check error details.
    repl.eval_input("data Box where\n  MkBox : Int -> Box")
        .expect("declare Box");
    let print_err = repl
        .eval_input("MkBox 42")
        .expect_err("unprintable Box must fail");
    assert_eq!(print_err.code, "E.REPL");
    assert!(
        print_err.message.contains("Display") && print_err.message.contains(':'),
        "expected preserved Display check error message, got: {}",
        print_err.message
    );

    // 3. Workspace package resolution inside ReplSession.
    let tmp = tempfile::tempdir().expect("tempdir");
    let (ws_dir, _) = create_workspace_with_packages(tmp.path());
    let anchor = ws_dir.join("src/repl.hi");
    let mut ws_repl = ReplSession::new(Options {
        solver: "kernel".to_owned(),
        source_path: Some(anchor),
        ..Options::default()
    });
    ws_repl
        .eval_input("import alpha::math")
        .expect("import workspace package in REPL");
    let val = ws_repl
        .eval_input("alpha::math::bump 5")
        .expect("eval workspace package call in REPL");
    assert_eq!(val, ReplOutcome::Output("106".to_owned()));
}
