//! Tests for the 6-rule Linter + `--fix`, Documentation Generator (`hidoc`),
//! Interactive REPL (`hirepl`), and Domain Emits (`qasm`, `r1cs`, `verilog`, `spirv`).

use std::fs;
use std::path::PathBuf;

use hi_compiler::{
    LINT_RULES, LintOptions, Options, REPL_HELP, ReplOutcome, ReplSession, apply_fixes, compile,
    generate_docs, lint,
};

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

#[test]
fn lint_all_six_rules_and_apply_fixes() {
    assert_eq!(LINT_RULES.len(), 6);

    // 1. unused-binding
    let unused_src = "module lint::unused where\n  total fn f (x : Int) (y : Int) : Int\n    = x + 1\n";
    let diags = lint(unused_src.as_bytes(), &LintOptions::default()).expect("lint unused");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.UNUSED_BINDING"
            && d.facts.iter().any(|f| f.kind == "rule" && f.value == "unused-binding")),
        "expected W.LINT.UNUSED_BINDING, got {diags:?}"
    );
    let fixed = apply_fixes(unused_src, &diags);
    assert!(fixed.contains("_y"), "fix should rename y to _y: {fixed}");
    let after = lint(fixed.as_bytes(), &LintOptions::default()).expect("lint after fix");
    assert!(!after.iter().any(|d| d.code == "W.LINT.UNUSED_BINDING"));

    // 2. shadowing
    let shadow_src = "module lint::shadow where\n  total fn f (x : Int) : Int\n    = let x = x + 1 in x\n";
    let diags = lint(shadow_src.as_bytes(), &LintOptions::default()).expect("lint shadow");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.SHADOWING"),
        "expected W.LINT.SHADOWING, got {diags:?}"
    );
    let fixed = apply_fixes(shadow_src, &diags);
    assert!(fixed.contains("x1"), "fix should rename inner x to x1: {fixed}");
    let after = lint(fixed.as_bytes(), &LintOptions::default()).expect("lint after shadow fix");
    assert!(!after.iter().any(|d| d.code == "W.LINT.SHADOWING"));

    // 3. redundant-refinement
    let refine_src =
        "module lint::refine where\n  total fn f (n : {x : Nat | x ≥ 0}) : Nat\n    = n\n";
    let diags = lint(refine_src.as_bytes(), &LintOptions::default()).expect("lint refine");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.REDUNDANT_REFINEMENT"),
        "expected W.LINT.REDUNDANT_REFINEMENT, got {diags:?}"
    );
    let fixed = apply_fixes(refine_src, &diags);
    assert!(
        fixed.contains("(n : Nat)"),
        "fix should simplify redundant refinement: {fixed}"
    );

    // 4. unreachable-arm
    let unreach_src = "module lint::unreach where\n  total fn f (n : Int) : Int\n    = match n with\n      | _ => 1\n      | 0 => 2\n";
    let diags = lint(unreach_src.as_bytes(), &LintOptions::default()).expect("lint unreach");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.UNREACHABLE_ARM"),
        "expected W.LINT.UNREACHABLE_ARM, got {diags:?}"
    );
    let fixed = apply_fixes(unreach_src, &diags);
    assert!(!fixed.contains("| 0 => 2"), "fix should delete arm: {fixed}");

    // 5. wide-effect-row
    let wide_src = "module lint::wide where\n  effect Ping { ping : Unit -> Int }\n  total fn f (x : Int) : Int ! {Ping}\n    = x + 1\n";
    let diags = lint(wide_src.as_bytes(), &LintOptions::default()).expect("lint wide");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.WIDE_EFFECT_ROW"),
        "expected W.LINT.WIDE_EFFECT_ROW, got {diags:?}"
    );
    let fixed = apply_fixes(wide_src, &diags);
    assert!(
        fixed.contains("! {}"),
        "fix should narrow effect row to empty: {fixed}"
    );

    // 6. missing-total
    let missing_src = "module lint::missing where\n  fn f (x : Int) : Int\n    = x + 1\n";
    let diags = lint(missing_src.as_bytes(), &LintOptions::default()).expect("lint missing");
    assert!(
        diags.iter().any(|d| d.code == "W.LINT.MISSING_TOTAL"),
        "expected W.LINT.MISSING_TOTAL, got {diags:?}"
    );
    let fixed = apply_fixes(missing_src, &diags);
    assert!(
        fixed.contains("total fn f"),
        "fix should prepend total: {fixed}"
    );
    let after = lint(fixed.as_bytes(), &LintOptions::default()).expect("lint after missing-total");
    assert!(!after.iter().any(|d| d.code == "W.LINT.MISSING_TOTAL"));
}

#[test]
fn doc_generator_produces_module_markdown_and_index() {
    let src_a = r#"module demo::alpha where
  effect Log { write : Int -> Unit }

  /// Adds one to a natural number.
  total fn inc (n : Nat) : Nat
    requires n ≥ 0
    ensures result > n
    = n + 1
"#;
    let src_b = r#"module demo::beta where
  /// Identity on integers.
  total fn id (x : Int) : Int
    = x
"#;

    let docs = generate_docs(&[
        (PathBuf::from("beta.hi"), src_b.to_owned()),
        (PathBuf::from("alpha.hi"), src_a.to_owned()),
    ])
    .expect("generate_docs");

    assert!(docs.contains_key("index.md"));
    let index = &docs["index.md"];
    assert!(index.contains("# HILANG documentation index"));
    let pos_a = index.find("demo::alpha").expect("alpha in index");
    let pos_b = index.find("demo::beta").expect("beta in index");
    assert!(pos_a < pos_b, "index must be sorted alphabetically");

    let alpha_md = &docs["demo_alpha.md"];
    assert!(alpha_md.contains("# demo::alpha"));
    assert!(alpha_md.contains("## fn inc"));
    assert!(alpha_md.contains("Adds one to a natural number."));
    assert!(alpha_md.contains("Type:"));
    assert!(alpha_md.contains("- contract: requires"));
}

#[test]
fn repl_session_declarations_eval_commands_and_multiline() {
    let mut repl = ReplSession::new(Options {
        solver: "kernel".to_owned(),
        ..Options::default()
    });

    // :help
    assert_eq!(
        repl.eval_line(":help").expect(":help"),
        ReplOutcome::Output(REPL_HELP.to_owned())
    );

    // Multi-line declaration using :{ ... :}
    assert_eq!(repl.eval_line(":{").expect(":{"), ReplOutcome::Continue);
    assert!(repl.in_multiline_block());
    assert_eq!(
        repl.eval_line("total fn triple (x : Int) : Int").expect("line 1"),
        ReplOutcome::Continue
    );
    assert_eq!(
        repl.eval_line("  = x + x + x").expect("line 2"),
        ReplOutcome::Continue
    );
    let decl_out = repl.eval_line(":}").expect(":}");
    match decl_out {
        ReplOutcome::Output(s) => assert!(s.contains("triple :"), "got {s}"),
        other => panic!("expected Output, got {other:?}"),
    }

    // Second chained declaration referencing `triple`
    let decl2 = repl
        .eval_line("total fn add_one (x : Int) : Int = triple x + 1")
        .expect("declare add_one");
    match decl2 {
        ReplOutcome::Output(s) => assert!(s.contains("add_one :"), "got {s}"),
        other => panic!("expected Output, got {other:?}"),
    }

    // :type
    let ty_out = repl.eval_line(":type add_one 10").expect(":type");
    match ty_out {
        ReplOutcome::Output(s) => assert!(s.contains("Int"), "got {s}"),
        other => panic!("expected Output, got {other:?}"),
    }

    // Evaluate expression via MIR interpreter
    let val_out = repl.eval_line("add_one 10").expect("eval add_one 10");
    assert_eq!(val_out, ReplOutcome::Output("31".to_owned()));

    // :decls
    assert_eq!(repl.decls().len(), 2);
    let decls_out = repl.eval_line(":decls").expect(":decls");
    match decls_out {
        ReplOutcome::Output(s) => {
            assert!(s.contains("triple"));
            assert!(s.contains("add_one"));
        }
        other => panic!("expected Output, got {other:?}"),
    }

    // :reset forgets declarations
    assert_eq!(
        repl.eval_line(":reset").expect(":reset"),
        ReplOutcome::Output(String::new())
    );
    assert!(repl.decls().is_empty());
    assert!(repl.eval_line("add_one 10").is_err());

    // :quit
    assert_eq!(repl.eval_line(":quit").expect(":quit"), ReplOutcome::Quit);
}

#[test]
fn domain_emits_qasm_r1cs_verilog_spirv() {
    let cases: &[(&str, &str)] = &[
        ("qasm", "testdata/quantum.hi"),
        ("r1cs", "testdata/zkfn.hi"),
        ("verilog", "testdata/hls_clamp.hi"),
        ("spirv", "testdata/shader.hi"),
    ];

    for &(emit, rel_path) in cases {
        let (path, src) = read_repo_file(rel_path);
        let opts = Options {
            emit: emit.to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            source_path: Some(path),
            ..Options::default()
        };
        let (artifact, rep) = compile(&src, &opts)
            .unwrap_or_else(|e| panic!("domain emit {emit} failed on {rel_path}: {e}"));
        assert!(!artifact.is_empty(), "domain emit {emit} produced empty output");
        assert!(rep.manifest.is_some());

        match emit {
            "qasm" => {
                let s = String::from_utf8_lossy(&artifact);
                assert!(s.contains("OPENQASM"), "expected OpenQASM header, got: {s}");
            }
            "r1cs" => {
                assert!(artifact.len() >= 4, "expected non-trivial R1CS output");
            }
            "verilog" => {
                let s = String::from_utf8_lossy(&artifact);
                assert!(s.contains("module "), "expected Verilog module, got: {s}");
            }
            "spirv" => {
                assert!(
                    artifact.len() >= 4 && artifact[0..4] == 0x0723_0203u32.to_le_bytes(),
                    "expected SPIR-V magic word"
                );
            }
            _ => unreachable!(),
        }
        eprintln!(
            "[DOMAIN] {emit:<8} ({rel_path}) compile={}ms  output={}B",
            rep.compile_ms,
            artifact.len()
        );
    }
}
