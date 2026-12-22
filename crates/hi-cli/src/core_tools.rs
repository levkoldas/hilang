//! Implementations of all 10 core HILANG CLI tools:
//! `hic`, `hibuild`, `hitest`, `hils`, `hidap`, `hifmt`, `hilint`, `hidoc`,
//! `hirepl`, `himanifest`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, IsTerminal};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use hi_base::{DiagSpan, Severity};
use hi_build::{
    BuildError, ForeignInput, PassSummary as WorkerPassSummary, ReapiServer, WorkerRequest,
    WorkerResponse, read_frame, read_request_file, write_frame, write_response_file,
};
use hi_codegen::ForeignInput as CodegenForeignInput;
use hi_compiler::{
    ForeignObject, LINT_RULES, LintOptions, Options as CompilerOptions, PkgRoot, ReplOutcome,
    ReplSession, VERSION, all_claim_checkers, apply_fixes, compile, compile_with_packages,
    diagnostic_to_json, emit_modes, generate_docs_with_options, lint, parse_bytes, repro_check,
    resolve_target,
};
use hi_hash::Hash;
use hi_manifest::{VerifyOptions, VerifyReport, verify_artifact_with_manifest};
use hi_verify::{CaseStatus, Mode, SuiteConfig, elf_function_sizes, elf_text_size, run_suite};
use serde_json::{Value, json};

use crate::argv0_basename;
use crate::cli::{CommandSpec, Context, Flags, OptionSpec, ToolResult, text_report};
use crate::diag::{
    EXIT_ERROR, EXIT_INTERNAL, EXIT_OK, EXIT_PROOF, EXIT_TARGET, classify_diagnostics, error_diag,
    exit_class, info_diag, new_diag, syntax_diagnostics, with_fact,
};
use crate::sources::{
    Source, cbor_to_json, load_or_report, load_sources, program_roots, write_file_atomic,
};

static REPRO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Looks up one of the 10 core tools by name.
#[must_use]
pub fn lookup(name: &str) -> Option<CommandSpec> {
    match name {
        "hic" => Some(CommandSpec {
            name: "hic",
            summary: "Compile HILANG sources: parse, elaborate, check, optimize, and emit target code.",
            options: hic_options,
            run: run_hic,
        }),
        "hibuild" => Some(CommandSpec {
            name: "hibuild",
            summary: "Hermetic, cached builds from a Starlark BUILD.hi file (local CAS, REAPI remote cache, sandboxed actions).",
            options: hibuild_options,
            run: run_hibuild,
        }),
        "hitest" => Some(CommandSpec {
            name: "hitest",
            summary: "Run unit, cross-target, property, golden, fuzz, metamorphic, repro, kernel-corpus, differential and cost tests.",
            options: hitest_options,
            run: run_hitest,
        }),
        "hils" => Some(CommandSpec {
            name: "hils",
            summary: "LSP 3.18 language server: diagnostics and lint fixes, hover with proof state, definitions, references, rename, completion, signature help, inlay hints, semantic tokens, symbols and formatting.",
            options: hils_options,
            run: run_hils,
        }),
        "hidap" => Some(CommandSpec {
            name: "hidap",
            summary: "Debug Adapter Protocol adapter: debugs native executables under ptrace (DWARF line table, call frame unwinding, parameter locations) with proof, effect, grade and region scopes.",
            options: hidap_options,
            run: run_hidap,
        }),
        "hifmt" => Some(CommandSpec {
            name: "hifmt",
            summary: "Deterministic, hash-stable formatter for HILANG sources.",
            options: hifmt_options,
            run: run_hifmt,
        }),
        "hilint" => Some(CommandSpec {
            name: "hilint",
            summary: "Agent-facing lints for proofs, effect rows, grades, and contracts.",
            options: hilint_options,
            run: run_hilint,
        }),
        "hidoc" => Some(CommandSpec {
            name: "hidoc",
            summary: "Generate deterministic documentation from /// docs and declarations.",
            options: hidoc_options,
            run: run_hidoc,
        }),
        "hirepl" => Some(CommandSpec {
            name: "hirepl",
            summary: "REPL: declarations join an incrementally elaborated session; expressions of any type are evaluated under the backend's reference interpreter and printed with their Display instance.",
            options: hirepl_options,
            run: run_hirepl,
        }),
        "himanifest" => Some(CommandSpec {
            name: "himanifest",
            summary: "Show or verify an artifact's .note.hilang.manifest and proof chain.",
            options: himanifest_options,
            run: run_himanifest,
        }),
        _ => None,
    }
}

// ============================================================================
// 1. hic
// ============================================================================

fn hic_options() -> Vec<OptionSpec> {
    let domain_emits = hi_domains::DOMAIN_EMITS.join("|");
    vec![
        OptionSpec::value("target", "", "target triple (default: this machine)"),
        OptionSpec::value(
            "target-cpu",
            "",
            "exact CPU: native (default) or a level such as x86-64-v3, armv8.1-a, rva22u64, then ,+feature or ,-feature edits",
        ),
        OptionSpec::value(
            "emit",
            "obj",
            format!("elf|obj|asm|llvm|check, or a domain artifact: {domain_emits}"),
        ),
        OptionSpec::value("backend", "custom", "custom|llvm"),
        OptionSpec::value("opt", "4", "optimization level 0..4 (default 4: every optimization)"),
        OptionSpec::value("solver", "both", "z3|cvc5|both|kernel"),
        OptionSpec::flag(
            "strict",
            "enforce strict release validation (forbid unverified passes, refused changes, or missing requested solvers)",
        ),
        OptionSpec::list(
            "disable-pass",
            "disable a backend optimization stage for A/B measurements (repeatable)",
        ),
        OptionSpec::flag("freestanding", "freestanding target"),
        OptionSpec::value("image", "", "bin|hex"),
        OptionSpec::value(
            "arena",
            "",
            "freestanding arena size in bytes, with an optional K, M or G",
        ),
        OptionSpec::flag("explain", "emit structured JSON explanations"),
        OptionSpec::flag("llm-strategy", "use LLM-guided proof synthesis strategy"),
        OptionSpec::list(
            "module-path",
            "directory searched for imports (a::b is a/b.hi); repeatable",
        ),
        OptionSpec::flag(
            "library",
            "compile a module as a library object for separate compilation (with --emit=obj)",
        ),
        OptionSpec::flag(
            "separate",
            "compile each imported module to its own object and link them (default: whole-program optimization)",
        ),
        OptionSpec::list(
            "link",
            "a C object or static archive (.a) defining foreign functions, linked into the executable (--emit=elf); repeatable",
        ),
        OptionSpec::flag(
            "profile-generate",
            "instrument native code; the program writes hilang.profile at exit",
        ),
        OptionSpec::value("profile-use", "", "optimize with a profile an instrumented build wrote"),
        OptionSpec::value(
            "cache-dir",
            "",
            "content-addressed cache for backend queries (empty: in-memory)",
        ),
        OptionSpec::flag("profile", "include timing profile facts"),
        OptionSpec::flag("repro", "verify byte-identical output under different parallelism"),
        OptionSpec::flag("manifest", "write a JSON manifest sidecar"),
        OptionSpec::flag("worker", "run as a persistent length-prefixed worker"),
        OptionSpec::value(
            "request",
            "",
            "compile the worker request in this JSON file (with --response)",
        ),
        OptionSpec::value(
            "response",
            "",
            "write the worker response for --request to this file",
        ),
        OptionSpec::value_short("output", 'o', "-", "output path"),
        OptionSpec::value("cpuprofile", "", "write compilation timing profile report to a file"),
    ]
}

fn compiler_options_from_flags(f: &Flags) -> Result<CompilerOptions, (i32, &'static str, String)> {
    let opt_raw = f.parse_i64("opt").map_err(|e| (EXIT_TARGET, "E.TARGET.OPT", e))?;
    if !(0..=4).contains(&opt_raw) {
        return Err((EXIT_TARGET, "E.TARGET.OPT", "opt level must be 0..4".to_owned()));
    }

    let arena_bytes = if !f.string("arena").is_empty() {
        Some(
            parse_bytes(f.string("arena"))
                .map_err(|e| (EXIT_TARGET, "E.OPTIONS", e.message))?,
        )
    } else {
        None
    };

    let emit_raw = f.string("emit").to_ascii_lowercase();
    let emit = if emit_raw.is_empty() {
        "obj".to_owned()
    } else {
        emit_raw
    };
    let solver = if f.string("solver").is_empty() {
        "both".to_owned()
    } else {
        f.string("solver").to_owned()
    };
    let backend = if f.string("backend").is_empty() {
        "custom".to_owned()
    } else {
        f.string("backend").to_owned()
    };

    let mut link_inputs = Vec::new();
    for path in f.strings("link") {
        let data = fs::read(&path)
            .map_err(|e| (EXIT_ERROR, "E.IO", format!("reading foreign input {path}: {e}")))?;
        link_inputs.push(ForeignObject { name: path, data });
    }

    let cache_dir = if f.bool("repro") || f.string("cache-dir").is_empty() {
        None
    } else {
        Some(PathBuf::from(f.string("cache-dir")))
    };

    let profile_use = if f.string("profile-use").is_empty() {
        None
    } else {
        Some(PathBuf::from(f.string("profile-use")))
    };

    let freestanding = f.bool("freestanding");
    let image = if !f.used("image")
        && freestanding
        && backend == "custom"
        && matches!(emit.as_str(), "elf" | "obj")
    {
        "bin".to_owned()
    } else {
        f.string("image").to_owned()
    };

    Ok(CompilerOptions {
        target: f.string("target").to_owned(),
        target_cpu: f.string("target-cpu").to_owned(),
        emit,
        backend,
        opt: opt_raw as u8,
        solver,
        strict: f.bool("strict"),
        disable_passes: f.strings("disable-pass"),
        freestanding,
        image,
        arena_bytes,
        explain: f.bool("explain"),
        llm_strategy: f.bool("llm-strategy"),
        module_paths: f.strings("module-path").into_iter().map(PathBuf::from).collect(),
        library: f.bool("library"),
        separate: f.bool("separate"),
        link_inputs,
        profile_generate: f.bool("profile-generate"),
        profile_use,
        cache_dir,
        source_path: None,
        provenance: None,
        files: BTreeMap::new(),
    })
}

fn run_hic(ctx: &mut Context<'_>) -> ToolResult {
    if ctx.flags.bool("worker") {
        return run_hic_worker(ctx);
    }
    let req_path = ctx.flags.string("request").to_owned();
    if !req_path.is_empty() {
        let resp_path = ctx.flags.string("response").to_owned();
        return run_hic_request(ctx, &req_path, &resp_path);
    }

    let link_args: Vec<String> = ctx
        .flags
        .args()
        .iter()
        .filter(|a| a.ends_with(".o") || a.ends_with(".a"))
        .cloned()
        .collect();
    if !link_args.is_empty() {
        return run_hic_link(ctx, &link_args);
    }

    let Some(srcs) = load_or_report(ctx) else {
        return ToolResult::with_code(EXIT_ERROR);
    };

    let mut opt = match compiler_options_from_flags(&ctx.flags) {
        Ok(o) => o,
        Err((code, diag_code, msg)) => {
            ctx.error(diag_code, msg);
            return ToolResult::with_code(code);
        }
    };

    if !emit_modes().contains(&opt.emit.as_str()) {
        ctx.error("E.TARGET.EMIT", format!("unsupported emit format: {}", opt.emit));
        return ToolResult::with_code(EXIT_TARGET);
    }
    if !matches!(opt.solver.as_str(), "z3" | "cvc5" | "both" | "kernel") {
        ctx.error("E.TARGET.SOLVER", format!("unsupported solver: {}", opt.solver));
        return ToolResult::with_code(EXIT_TARGET);
    }

    let (triple, cpu) = match resolve_target(&opt.target, &opt.target_cpu, opt.freestanding) {
        Ok(pair) => pair,
        Err(err) => {
            ctx.error("E.TARGET.CPU", err.message);
            return ToolResult::with_code(EXIT_TARGET);
        }
    };
    opt.target = triple.clone();

    let roots = match program_roots(&srcs, &opt.module_paths) {
        Ok(r) => r,
        Err(err) => {
            ctx.error("E.IO", err);
            return ToolResult::with_code(EXIT_ERROR);
        }
    };
    if roots.len() > 1 {
        let paths: Vec<&str> = roots.iter().map(|r| r.display.as_str()).collect();
        ctx.error(
            "E.HIC.PROGRAMS",
            format!(
                "{} independent programs ({}) cannot be compiled into one output: an output holds one program, whose other sources it imports",
                roots.len(),
                paths.join(", ")
            ),
        );
        return ToolResult::with_code(EXIT_ERROR);
    }

    let cpu_names: Vec<String> = cpu.names().into_iter().map(str::to_owned).collect();
    if roots.is_empty() {
        return ToolResult {
            code: EXIT_OK,
            text: "hic: no sources\n".to_owned(),
            data: Some(json!({
                "target": opt.target,
                "targetCpu": cpu_names,
                "emit": opt.emit,
                "image": opt.image,
                "files": [],
            })),
            diagnostics: Vec::new(),
        };
    }

    let root = &roots[0];
    opt.source_path = Some(root.path.clone());
    if let Some(parent) = root.path.parent()
        && !parent.as_os_str().is_empty()
        && !opt.module_paths.contains(&parent.to_path_buf())
    {
        opt.module_paths.push(parent.to_path_buf());
    }

    let started = Instant::now();
    let (output, rep) = match compile(&root.data, &opt) {
        Ok(pair) => pair,
        Err(err) => {
            let mut diags = err.diagnostics;
            if diags.is_empty() {
                diags.push(error_diag(err.code, &err.message));
            }
            let mut code = classify_diagnostics(&diags);
            if code == EXIT_OK {
                code = exit_class(err.code);
            }
            for d in diags {
                ctx.diag(d);
            }
            return ToolResult {
                code,
                text: String::new(),
                data: Some(json!({
                    "target": opt.target,
                    "targetCpu": cpu_names,
                    "emit": opt.emit,
                    "image": opt.image,
                    "files": [],
                })),
                diagnostics: Vec::new(),
            };
        }
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    for d in &rep.diagnostics {
        ctx.diag(d.clone());
    }
    if opt.explain
        && let Some(trace) = &rep.explain_trace
    {
        for line in trace.lines() {
            if !line.is_empty() {
                ctx.diag(with_fact(
                    info_diag("I.EXPLAIN", line),
                    "kind",
                    "explanation",
                ));
            }
        }
    }

    let manifest_hash = Hash::bytes(&output).to_hex();
    let file_entry = json!({
        "path": root.display,
        "hash": root.hash.to_hex(),
        "bytes": output.len(),
        "obligations": rep.obligations,
        "proofsErased": rep.proofs_erased,
        "passes": rep.passes,
        "manifest": manifest_hash,
    });

    let mut data = json!({
        "target": opt.target,
        "targetCpu": cpu_names,
        "emit": opt.emit,
        "image": opt.image,
        "files": [file_entry],
        "obligations": rep.obligations,
        "proofsErased": rep.proofs_erased,
        "passes": rep.passes,
    });

    let diag_code = classify_diagnostics(&rep.diagnostics);
    if diag_code != EXIT_OK {
        return ToolResult {
            code: diag_code,
            text: String::new(),
            data: Some(data),
            diagnostics: Vec::new(),
        };
    }

    if ctx.flags.bool("repro") {
        let mut repro_opt = opt.clone();
        repro_opt.cache_dir = None;
        if let Err(err) = repro_check(&root.data, &repro_opt) {
            ctx.error(
                "E.REPRO",
                format!("{}: reproducibility check failed: {}", root.display, err.message),
            );
            return ToolResult {
                code: EXIT_ERROR,
                text: String::new(),
                data: Some(data),
                diagnostics: Vec::new(),
            };
        }
        if let Err(msg) = repro_env_subprocess_check(ctx, root, &opt, &output) {
            ctx.error("E.REPRO", format!("{}: {msg}", root.display));
            return ToolResult {
                code: EXIT_ERROR,
                text: String::new(),
                data: Some(data),
                diagnostics: Vec::new(),
            };
        }
        ctx.diag(with_fact(
            with_fact(
                info_diag(
                    "I.REPRO",
                    "byte-identical across parallelism, environment, and path",
                ),
                "file",
                &root.display,
            ),
            "hash",
            Hash::bytes(&output).to_hex(),
        ));
    }

    let out_path = ctx.flags.string("output").to_owned();
    let json_mode = ctx.flags.bool("json");

    if ctx.flags.bool("manifest") && out_path != "-" {
        let sidecar = json!({
            "schema": "hilang.manifest",
            "version": 1,
            "compiler": VERSION,
            "target": opt.target,
            "targetCpu": cpu_names,
            "emit": opt.emit,
            "opt": opt.opt,
            "solver": opt.solver,
            "files": data["files"],
            "obligations": rep.obligations,
            "proofsErased": rep.proofs_erased,
            "passes": rep.passes,
            "outputHash": Hash::bytes(&output).to_hex(),
        });
        match serde_json::to_vec_pretty(&sidecar) {
            Ok(mut bytes) => {
                bytes.push(b'\n');
                let sidecar_path = PathBuf::from(format!("{out_path}.manifest.json"));
                if let Err(e) = write_file_atomic(&sidecar_path, &bytes, 0o644) {
                    ctx.error("E.IO.MANIFEST", e);
                    return ToolResult {
                        code: EXIT_INTERNAL,
                        text: String::new(),
                        data: Some(data),
                        diagnostics: Vec::new(),
                    };
                }
            }
            Err(e) => {
                ctx.error("E.INTERNAL", e.to_string());
                return ToolResult {
                    code: EXIT_INTERNAL,
                    text: String::new(),
                    data: Some(data),
                    diagnostics: Vec::new(),
                };
            }
        }
    }

    let wrote_stdout = if out_path.is_empty() || out_path == "-" {
        if !json_mode {
            if let Err(e) = ctx.stdout.write_all(&output) {
                ctx.error("E.IO.OUTPUT", e.to_string());
                return ToolResult {
                    code: EXIT_INTERNAL,
                    text: String::new(),
                    data: Some(data),
                    diagnostics: Vec::new(),
                };
            }
            true
        } else {
            false
        }
    } else {
        if let Err(e) = write_file_atomic(Path::new(&out_path), &output, 0o755) {
            ctx.error("E.IO.OUTPUT", e);
            return ToolResult {
                code: EXIT_INTERNAL,
                text: String::new(),
                data: Some(data),
                diagnostics: Vec::new(),
            };
        }
        false
    };

    let cpuprofile_path = ctx.flags.string("cpuprofile").to_owned();
    let want_profile = ctx.flags.bool("profile") || !cpuprofile_path.is_empty();
    if want_profile {
        let text_bytes = elf_text_size(&output);
        let fn_sizes = elf_function_sizes(&output);
        let mut prof = json!({
            "compiler": VERSION,
            "target": opt.target,
            "targetCpu": cpu_names,
            "emit": opt.emit,
            "opt": opt.opt,
            "solver": opt.solver,
            "compile_ms": elapsed_ms,
            "output_bytes": output.len(),
            "text_bytes": text_bytes,
            "files": srcs.len(),
            "obligations": rep.obligations,
            "proofsErased": rep.proofs_erased,
            "passes": rep.passes,
        });
        if !fn_sizes.is_empty()
            && let Some(obj) = prof.as_object_mut()
        {
            obj.insert("functions".to_owned(), json!(fn_sizes));
        }
        if !cpuprofile_path.is_empty() {
            match serde_json::to_vec_pretty(&prof) {
                Ok(mut bytes) => {
                    bytes.push(b'\n');
                    if let Err(e) = write_file_atomic(Path::new(&cpuprofile_path), &bytes, 0o644) {
                        ctx.error("E.IO.PROFILE", e);
                        return ToolResult {
                            code: EXIT_INTERNAL,
                            text: String::new(),
                            data: Some(data),
                            diagnostics: Vec::new(),
                        };
                    }
                }
                Err(e) => {
                    ctx.error("E.INTERNAL", e.to_string());
                    return ToolResult {
                        code: EXIT_INTERNAL,
                        text: String::new(),
                        data: Some(data),
                        diagnostics: Vec::new(),
                    };
                }
            }
        }
        if ctx.flags.bool("profile") {
            if let Some(obj) = data.as_object_mut() {
                obj.insert("profile".to_owned(), prof);
            }
            let mut d = info_diag("I.PROFILE", "compilation profile");
            d = with_fact(d, "compileMs", format!("{elapsed_ms:.2}"));
            d = with_fact(d, "outputBytes", output.len().to_string());
            d = with_fact(d, "textBytes", text_bytes.to_string());
            d = with_fact(d, "functions", fn_sizes.len().to_string());
            d = with_fact(d, "files", srcs.len().to_string());
            d = with_fact(d, "obligations", rep.obligations.to_string());
            d = with_fact(d, "proofsErased", rep.proofs_erased.to_string());
            ctx.diag(d);
        }
    }

    if ctx.flags.bool("verbose") {
        let mut d = info_diag("I.VERBOSE", "compilation details");
        d = with_fact(d, "target", &opt.target);
        d = with_fact(d, "targetCpu", cpu_names.join(","));
        d = with_fact(d, "emit", &opt.emit);
        d = with_fact(d, "backend", &opt.backend);
        d = with_fact(d, "opt", opt.opt.to_string());
        d = with_fact(d, "solver", &opt.solver);
        d = with_fact(d, "compileMs", format!("{elapsed_ms:.2}"));
        d = with_fact(d, "obligations", rep.obligations.to_string());
        d = with_fact(d, "proofsErased", rep.proofs_erased.to_string());
        ctx.diag(d);
    }

    let text = if wrote_stdout {
        String::new()
    } else {
        let lines = vec![
            format!("{} -> {} ({} obligations)", root.display, opt.emit, rep.obligations),
            format!("passes: {}", rep.passes),
        ];
        text_report(&format!("hic: compiled {} file(s)", srcs.len()), &lines)
    };

    ToolResult {
        code: EXIT_OK,
        text,
        data: Some(data),
        diagnostics: Vec::new(),
    }
}

/// Verifies environment (`TZ`, `LANG`, `LC_ALL`, `RAYON_NUM_THREADS`) build
/// reproducibility by running two isolated compiler subprocesses with distinct
/// locale and timezone settings and asserting byte-identical output.
fn repro_env_subprocess_check(
    ctx: &Context<'_>,
    root: &Source,
    opt: &CompilerOptions,
    expected: &[u8],
) -> Result<(), String> {
    let Ok(exe) = std::env::current_exe() else {
        return Ok(());
    };
    let base = argv0_basename(&exe.to_string_lossy()).to_owned();
    let prefix: Vec<&str> = match base.as_str() {
        "hic" => Vec::new(),
        "hilang" => vec!["hic"],
        // When run in-process inside a Rust unit-test harness rather than the
        // `hilang` / `hic` binary, `repro_check` already verified multi-thread
        // and relocated-path determinism above.
        _ => return Ok(()),
    };

    let mut base_args: Vec<String> = prefix.into_iter().map(str::to_owned).collect();
    base_args.push(format!("--target={}", opt.target));
    if !opt.target_cpu.is_empty() {
        base_args.push(format!("--target-cpu={}", opt.target_cpu));
    }
    base_args.push(format!("--emit={}", opt.emit));
    base_args.push(format!("--backend={}", opt.backend));
    base_args.push(format!("--opt={}", opt.opt));
    base_args.push(format!("--solver={}", opt.solver));
    if opt.strict {
        base_args.push("--strict".to_owned());
    }
    for p in &opt.disable_passes {
        base_args.push(format!("--disable-pass={p}"));
    }
    if opt.freestanding {
        base_args.push("--freestanding".to_owned());
    }
    if ctx.flags.used("image") || !opt.image.is_empty() {
        base_args.push(format!("--image={}", opt.image));
    }
    if !ctx.flags.string("arena").is_empty() {
        base_args.push(format!("--arena={}", ctx.flags.string("arena")));
    }
    if opt.llm_strategy {
        base_args.push("--llm-strategy".to_owned());
    }
    for mp in &opt.module_paths {
        base_args.push(format!("--module-path={}", mp.display()));
    }
    if opt.library {
        base_args.push("--library".to_owned());
    }
    if opt.separate {
        base_args.push("--separate".to_owned());
    }
    for link in ctx.flags.strings("link") {
        base_args.push(format!("--link={link}"));
    }
    if opt.profile_generate {
        base_args.push("--profile-generate".to_owned());
    }
    if let Some(pu) = &opt.profile_use {
        base_args.push(format!("--profile-use={}", pu.display()));
    }

    let envs: [(&str, &str, &str); 2] = [
        ("UTC", "C", "1"),
        ("Pacific/Auckland", "en_US.UTF-8", "4"),
    ];
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let mut outputs: Vec<Vec<u8>> = Vec::with_capacity(2);

    for (idx, (tz, lang, threads)) in envs.iter().enumerate() {
        let seq = REPRO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let out_file = tmp_dir.join(format!("hilang-repro-{pid}-{seq}-{idx}.out"));
        let mut args = base_args.clone();
        args.push("--quiet".to_owned());
        args.push("-o".to_owned());
        args.push(out_file.to_string_lossy().into_owned());
        args.push(root.path.to_string_lossy().into_owned());

        let status = Command::new(&exe)
            .args(&args)
            .current_dir(&ctx.dir)
            .env("TZ", tz)
            .env("LANG", lang)
            .env("LC_ALL", lang)
            .env("RAYON_NUM_THREADS", threads)
            .output();

        let bytes = match status {
            Ok(res) if res.status.success() => fs::read(&out_file).map_err(|e| {
                format!("repro subprocess (TZ={tz}, LANG={lang}) missing output: {e}")
            }),
            Ok(res) => Err(format!(
                "repro subprocess (TZ={tz}, LANG={lang}) failed ({:?}): {}",
                res.status.code(),
                String::from_utf8_lossy(&res.stderr).trim()
            )),
            Err(e) => Err(format!("spawn repro subprocess: {e}")),
        };
        let _ = fs::remove_file(&out_file);
        outputs.push(bytes?);
    }

    if outputs[0] != outputs[1] {
        return Err(format!(
            "reproducibility check failed across TZ/LANG: UTC/C ({}) != Pacific/Auckland/en_US.UTF-8 ({})",
            Hash::bytes(&outputs[0]),
            Hash::bytes(&outputs[1]),
        ));
    }
    if outputs[0] != expected {
        return Err(format!(
            "reproducibility check failed: subprocess output ({}) != primary output ({})",
            Hash::bytes(&outputs[0]),
            Hash::bytes(expected),
        ));
    }
    Ok(())
}

fn run_hic_link(ctx: &mut Context<'_>, objects: &[String]) -> ToolResult {
    if objects.len() != ctx.flags.args().len() {
        ctx.error(
            "E.HIC.LINK",
            "compile the sources to objects first (--emit=obj), then link the objects alone",
        );
        return ToolResult::with_code(EXIT_ERROR);
    }
    let emit = ctx.flags.string("emit").to_ascii_lowercase();
    if emit != "elf" {
        ctx.error(
            "E.HIC.LINK",
            format!("objects link into an executable: use --emit=elf, not {emit}"),
        );
        return ToolResult::with_code(EXIT_ERROR);
    }
    let (triple, _) = match resolve_target(
        ctx.flags.string("target"),
        ctx.flags.string("target-cpu"),
        ctx.flags.bool("freestanding"),
    ) {
        Ok(pair) => pair,
        Err(err) => {
            ctx.error("E.TARGET.CPU", err.message);
            return ToolResult::with_code(EXIT_TARGET);
        }
    };

    let mut obj_bufs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut foreign_bufs: Vec<(String, Vec<u8>)> = Vec::new();
    for path in objects {
        match fs::read(path) {
            Ok(data) => {
                if path.ends_with(".a") {
                    foreign_bufs.push((path.clone(), data));
                } else {
                    obj_bufs.push((path.clone(), data));
                }
            }
            Err(e) => {
                ctx.error("E.IO", format!("{path}: {e}"));
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    }
    for path in ctx.flags.strings("link") {
        match fs::read(&path) {
            Ok(data) => foreign_bufs.push((path, data)),
            Err(e) => {
                ctx.error("E.IO", format!("{path}: {e}"));
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    }

    let obj_refs: Vec<(&str, &[u8])> = obj_bufs
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let foreign_refs: Vec<CodegenForeignInput<'_>> = foreign_bufs
        .iter()
        .map(|(name, data)| CodegenForeignInput {
            name: name.as_str(),
            data: data.as_slice(),
        })
        .collect();

    let mut exe = match hi_codegen::link_artifact(&triple, &obj_refs, &foreign_refs) {
        Ok(bytes) => bytes,
        Err(err) => {
            ctx.error("E.LINK", err.to_string());
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let image = if !ctx.flags.used("image") && ctx.flags.bool("freestanding") {
        "bin".to_owned()
    } else {
        ctx.flags.string("image").to_owned()
    };
    if !image.is_empty() {
        let converted = match image.as_str() {
            "bin" => hi_codegen::image_bin(&exe),
            "hex" => hi_codegen::image_hex(&exe),
            other => Err(hi_codegen::CodegenError::codegen(format!(
                "unsupported image format: {other}"
            ))),
        };
        match converted {
            Ok(img) => exe = img,
            Err(err) => {
                ctx.error("E.IMAGE", err.to_string());
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    }

    let out_path = ctx.flags.string("output").to_owned();
    let json_mode = ctx.flags.bool("json");
    let wrote_stdout = if out_path.is_empty() || out_path == "-" {
        if !json_mode {
            if let Err(e) = ctx.stdout.write_all(&exe) {
                ctx.error("E.IO.OUTPUT", e.to_string());
                return ToolResult::with_code(EXIT_INTERNAL);
            }
            true
        } else {
            false
        }
    } else {
        if let Err(e) = write_file_atomic(Path::new(&out_path), &exe, 0o755) {
            ctx.error("E.IO.OUTPUT", e);
            return ToolResult::with_code(EXIT_INTERNAL);
        }
        false
    };

    ToolResult {
        code: EXIT_OK,
        text: if wrote_stdout {
            String::new()
        } else {
            format!("hic: linked {} object(s)\n", objects.len())
        },
        data: Some(json!({
            "target": triple,
            "objects": objects,
            "bytes": exe.len(),
        })),
        diagnostics: Vec::new(),
    }
}

fn run_hic_request(ctx: &mut Context<'_>, req_path: &str, resp_path: &str) -> ToolResult {
    if resp_path.is_empty() {
        ctx.error("E.WORKER.REQUEST", "--request needs --response");
        return ToolResult::with_code(EXIT_ERROR);
    }
    let req = match read_request_file(Path::new(req_path)) {
        Ok(r) => r,
        Err(e) => {
            ctx.error("E.WORKER.REQUEST", e.to_string());
            return ToolResult::with_code(EXIT_ERROR);
        }
    };
    let resp = serve_worker_request(req);
    if let Err(e) = write_response_file(Path::new(resp_path), &resp) {
        ctx.error("E.WORKER.RESPONSE", e.to_string());
        return ToolResult::with_code(EXIT_INTERNAL);
    }
    ToolResult {
        code: EXIT_OK,
        text: format!("hic: wrote {resp_path}\n"),
        data: None,
        diagnostics: Vec::new(),
    }
}

fn run_hic_worker(ctx: &mut Context<'_>) -> ToolResult {
    let mut count = 0usize;
    loop {
        let req: Option<WorkerRequest> = match read_frame(&mut ctx.stdin) {
            Ok(r) => r,
            Err(e) => {
                ctx.error("E.WORKER.REQUEST", e.to_string());
                return ToolResult::with_code(EXIT_INTERNAL);
            }
        };
        let Some(req) = req else {
            break;
        };
        let resp = serve_worker_request(req);
        if let Err(e) = write_frame(&mut ctx.stdout, &resp) {
            ctx.error("E.WORKER.RESPONSE", e.to_string());
            return ToolResult::with_code(EXIT_INTERNAL);
        }
        count += 1;
    }
    // Worker stdout carries the length-prefixed binary stream; emit no trailing text.
    ToolResult {
        code: EXIT_OK,
        text: String::new(),
        data: Some(json!({ "requests": count })),
        diagnostics: Vec::new(),
    }
}

/// Normalizes in-memory package file maps for a hermetic worker request without
/// doubling the leading package prefix (`geom.hi` stays `geom.hi`,
/// `geom/vec.hi` stays `geom/vec.hi`, `geom::vec` becomes `geom/vec.hi`, and
/// unprefixed `vec.hi` becomes `geom/vec.hi`).
pub(crate) fn build_worker_packages(
    raw: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
) -> BTreeMap<String, PkgRoot> {
    let mut packages = BTreeMap::new();
    for (pkg, pkg_files) in raw {
        let mut files = BTreeMap::new();
        let root_file = format!("{pkg}.hi");
        let dir_prefix = format!("{pkg}/");
        let mod_prefix = format!("{pkg}::");
        for (rel, bytes) in pkg_files {
            let trimmed = rel.trim_start_matches("./").trim_start_matches('/');
            let canonical_rel = if trimmed == root_file || trimmed.starts_with(&dir_prefix) {
                trimmed.to_owned()
            } else if trimmed == pkg || trimmed.starts_with(&mod_prefix) {
                format!("{}.hi", trimmed.replace("::", "/"))
            } else {
                format!("{pkg}/{trimmed}")
            };
            files.insert(canonical_rel, bytes);
        }
        packages.insert(pkg, PkgRoot { dir: None, files });
    }
    packages
}

/// Compiles a single hermetic [`WorkerRequest`] strictly from its in-memory payloads,
/// with full per-request isolation (never consulting host workspace manifests or
/// cross-request caches).
#[must_use]
pub fn serve_worker_request(req: WorkerRequest) -> WorkerResponse {
    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (rel, bytes) in req.modules {
        let trimmed = rel.trim_start_matches("./").trim_start_matches('/');
        let mod_name = trimmed
            .strip_suffix(".hi")
            .unwrap_or(trimmed)
            .replace('/', "::");
        files.insert(trimmed.to_owned(), bytes.clone());
        files.insert(mod_name, bytes);
    }
    let packages = build_worker_packages(req.packages);

    let link_inputs: Vec<ForeignObject> = req
        .link
        .into_iter()
        .map(|ForeignInput { name, data }| ForeignObject { name, data })
        .collect();

    let emit = if req.emit.is_empty() {
        "obj".to_owned()
    } else {
        req.emit
    };
    let solver = if req.solver.is_empty() {
        "z3".to_owned()
    } else {
        req.solver
    };

    let opts = CompilerOptions {
        target: req.target,
        target_cpu: req.target_cpu,
        emit,
        opt: req.opt.clamp(0, 4) as u8,
        solver,
        cache_dir: None,
        source_path: if req.source_path.is_empty() {
            None
        } else {
            Some(PathBuf::from(req.source_path))
        },
        provenance: if req.provenance.is_empty() {
            None
        } else {
            Some(req.provenance)
        },
        link_inputs,
        files,
        ..CompilerOptions::default()
    };

    match compile_with_packages(&req.source, &opts, packages) {
        Ok((output, rep)) => WorkerResponse {
            output,
            obligations: rep.obligations,
            proofs_erased: rep.proofs_erased,
            passes: WorkerPassSummary {
                count: rep.passes.total(),
                transformed: rep.passes.transformed,
                checked: rep.passes.checked,
                declined: rep.passes.declined,
                unverified: rep.passes.unverified,
            },
            diagnostics: rep.diagnostics.iter().map(diagnostic_to_json).collect(),
            solvers: rep.solvers_used,
            error: String::new(),
        },
        Err(err) => WorkerResponse {
            output: Vec::new(),
            obligations: 0,
            proofs_erased: 0,
            passes: WorkerPassSummary::default(),
            diagnostics: err.diagnostics.iter().map(diagnostic_to_json).collect(),
            solvers: Vec::new(),
            error: err.message,
        },
    }
}

// ============================================================================
// 2. hibuild
// ============================================================================

fn hibuild_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value("config", "BUILD.hi", "build config path"),
        OptionSpec::value("remote", "", "REAPI v2 cache endpoint grpc://host:port[/instance]"),
        OptionSpec::list(
            "remote-exec",
            "REAPI v2 endpoint grpc://host:port that executes actions; repeat for interchangeable workers",
        ),
        OptionSpec::value(
            "sandbox",
            "linux",
            "linux (user/mount/net/pid namespaces + seccomp) | none",
        ),
        OptionSpec::value(
            "hic",
            "",
            "hic binary for the persistent worker (default: beside hibuild, then PATH)",
        ),
        OptionSpec::flag("dry-run", "use caches but execute nothing"),
        OptionSpec::value("listen", "127.0.0.1:8980", "serve: address to listen on"),
        OptionSpec::value("root", ".hiserve", "serve/release: workspace or repository root"),
        OptionSpec::value("out", "dist/release", "release/verify-release: output bundle directory"),
        OptionSpec::flag("lock", "write hi.lock"),
        OptionSpec::flag("verify-lock", "fail on lockfile drift"),
        OptionSpec::value("plan", "", "write the serialized plan to a file"),
        OptionSpec::value("max-actions", "0", "action budget (0 = unlimited)"),
    ]
}

fn run_hibuild(ctx: &mut Context<'_>) -> ToolResult {
    if let Some(sub) = ctx.flags.args().first().map(String::as_str) {
        match sub {
            "serve" => {
                if ctx.flags.args().len() != 1 {
                    ctx.error("E.CLI.ARGS", "usage: hibuild serve --listen ADDR --root DIR");
                    return ToolResult::with_code(EXIT_ERROR);
                }
                return run_hibuild_serve(ctx);
            }
            "release" => {
                let root_str = ctx.flags.string("root");
                let repo = if root_str.is_empty() || root_str == ".hiserve" {
                    "."
                } else {
                    root_str
                };
                let out_dir = ctx.flags.string("out").to_owned();
                let summary = match hi_build::build_release(Path::new(repo), Path::new(&out_dir)) {
                    Ok(s) => s,
                    Err(e) => {
                        ctx.error("E.RELEASE", e.to_string());
                        return ToolResult::with_code(EXIT_ERROR);
                    }
                };
                if let Err(e) = hi_build::verify_release(Path::new(&out_dir)) {
                    ctx.error("E.RELEASE.VERIFY", e.to_string());
                    return ToolResult::with_code(EXIT_ERROR);
                }
                let lines = vec![
                    format!("version: {} ({})", summary.version, summary.target),
                    format!(
                        "tools: {}, std files: {}, subjects: {}, reproducible: {}",
                        summary.tool_count,
                        summary.std_file_count,
                        summary.subjects.len(),
                        summary.reproducible
                    ),
                    format!("bundle: {out_dir}"),
                ];
                return ToolResult {
                    code: EXIT_OK,
                    text: text_report("hibuild release", &lines),
                    data: serde_json::to_value(&summary).ok(),
                    diagnostics: Vec::new(),
                };
            }
            "verify-release" => {
                let out_dir = ctx.flags.string("out").to_owned();
                if let Err(e) = hi_build::verify_release(Path::new(&out_dir)) {
                    ctx.error("E.RELEASE.VERIFY", e.to_string());
                    return ToolResult::with_code(EXIT_ERROR);
                }
                return ToolResult {
                    code: EXIT_OK,
                    text: format!("hibuild verify-release: {out_dir} verified\n"),
                    data: Some(json!({ "bundle": out_dir, "verified": true })),
                    diagnostics: Vec::new(),
                };
            }
            _ => {
                ctx.error(
                    "E.CLI.ARGS",
                    "usage: hibuild [flags] | hibuild serve | hibuild release --out DIR | hibuild verify-release --out DIR",
                );
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    }

    let max_actions_raw = match ctx.flags.parse_i64("max-actions") {
        Ok(v) if v >= 0 => v as usize,
        Ok(_) => {
            ctx.error("E.CLI.FLAGS", "--max-actions must be non-negative");
            return ToolResult::with_code(EXIT_ERROR);
        }
        Err(e) => {
            ctx.error("E.CLI.FLAGS", e);
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let opts = hi_build::Options {
        config_path: PathBuf::from(ctx.flags.string("config")),
        remote: non_empty_string(ctx.flags.string("remote")),
        remote_exec: ctx.flags.strings("remote-exec"),
        sandbox: ctx.flags.string("sandbox").to_owned(),
        dry_run: ctx.flags.bool("dry-run"),
        lock: ctx.flags.bool("lock"),
        verify_lock: ctx.flags.bool("verify-lock"),
        plan_path: non_empty_string(ctx.flags.string("plan")).map(PathBuf::from),
        max_actions: (max_actions_raw > 0).then_some(max_actions_raw),
        hic: non_empty_string(ctx.flags.string("hic")).map(PathBuf::from),
    };

    match hi_build::build(&opts) {
        Ok(rep) => {
            let mut lines = vec![
                format!("config: {}", rep.config),
                format!(
                    "actions: {} (executed {} of which remotely {}, cached {}, remote cache hits {})",
                    rep.actions.len(),
                    rep.executed,
                    rep.remote_executed,
                    rep.cached,
                    rep.remote_hits
                ),
            ];
            for a in &rep.actions {
                let short_key = if a.key.len() > 12 {
                    &a.key[..12]
                } else {
                    &a.key
                };
                let mut line = format!("{}: {} {}", a.name, a.status, short_key);
                if !a.worker.is_empty() {
                    line.push_str(" on ");
                    line.push_str(&a.worker);
                }
                lines.push(line);
            }
            ToolResult {
                code: EXIT_OK,
                text: text_report("hibuild", &lines),
                data: serde_json::to_value(&rep).ok(),
                diagnostics: Vec::new(),
            }
        }
        Err(BuildError::DryRun) => {
            ctx.info("I.BUILD.DRYRUN", BuildError::DryRun.to_string());
            ToolResult {
                code: EXIT_OK,
                text: "hibuild: dry run complete\n".to_owned(),
                data: Some(json!({ "dryRun": true })),
                diagnostics: Vec::new(),
            }
        }
        Err(e) => {
            let (code, diag_code) = classify_build_error(&e);
            ctx.error(diag_code, e.to_string());
            ToolResult::with_code(code)
        }
    }
}

/// Maps a [`BuildError`] to its documented `hibuild` exit code and diagnostic code:
/// - `DryRun` -> `0`
/// - `ActionFailed` -> `2` (`EXIT_PROOF`)
/// - `Cas` / `CasCorrupt` / `Remote` / `Http` -> `3` (`EXIT_TARGET`, cache/remote/transport error)
/// - planning / package / Starlark / lockfile / I/O errors -> `1` (`EXIT_ERROR`)
pub(crate) fn classify_build_error(err: &BuildError) -> (i32, &'static str) {
    match err {
        BuildError::DryRun => (EXIT_OK, "I.BUILD.DRYRUN"),
        BuildError::ActionFailed { .. } => (EXIT_PROOF, "E.BUILD.ACTION"),
        BuildError::Cas(_)
        | BuildError::CasCorrupt { .. }
        | BuildError::Remote(_)
        | BuildError::Http(_) => (EXIT_TARGET, "E.BUILD.CACHE"),
        _ => (EXIT_ERROR, "E.BUILD.PLAN"),
    }
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

/// Resolves the `hic` binary for `hibuild serve`:
/// 1. explicit `--hic` path if provided
/// 2. sibling `hic` next to `current_exe()`
/// 3. first executable `hic` found on `PATH`
pub(crate) fn find_hic_binary(explicit: &str) -> Option<PathBuf> {
    if !explicit.is_empty() {
        return Some(PathBuf::from(explicit));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let sibling = parent.join("hic");
        if is_executable_file(&sibling) {
            return Some(sibling);
        }
    }
    find_in_path("hic")
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn run_hibuild_serve(ctx: &mut Context<'_>) -> ToolResult {
    let listen = ctx.flags.string("listen").to_owned();
    let root = PathBuf::from(ctx.flags.string("root"));
    let sandbox = ctx.flags.string("sandbox").to_owned();
    let hic = find_hic_binary(ctx.flags.string("hic"));

    let srv = match ReapiServer::new(format!("hibuild serve {listen}"), &root, hic, sandbox) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            ctx.error("E.SERVE", e.to_string());
            return ToolResult::with_code(EXIT_INTERNAL);
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error("E.SERVE", format!("tokio runtime: {e}"));
            return ToolResult::with_code(EXIT_INTERNAL);
        }
    };

    let serve_res: Result<(), String> = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&listen)
            .await
            .map_err(|e| format!("bind {listen}: {e}"))?;
        let local = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| listen.clone());
        eprintln!(
            "hibuild serve: REAPI v2 on grpc://{local} (root {})",
            root.display()
        );
        srv.serve_incoming(listener).await.map_err(|e| e.to_string())
    });

    if let Err(e) = serve_res {
        ctx.error("E.SERVE", e);
        return ToolResult::with_code(EXIT_INTERNAL);
    }
    ToolResult::ok()
}

// ============================================================================
// 3. hitest
// ============================================================================

fn hitest_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value("suite", ".", "test suite file or directory"),
        OptionSpec::list(
            "module-path",
            "import directory searched before the suite root; repeatable",
        ),
        OptionSpec::flag(
            "domains",
            "run the foundational (parse, check, codegen, validation) and domain-tool semantic suites",
        ),
        OptionSpec::value("domain-out", "", "write the domain suite report to a JSON file"),
        OptionSpec::value(
            "mode",
            "all",
            "unit|cross|matrix|property|golden|fuzz|metamorphic|repro|kernel|reject|differential|cost|perf|ab|conformance|all",
        ),
        OptionSpec::value(
            "cross",
            "",
            "run each program on these targets (comma-separated triples, or all) and compare with this machine",
        ),
        OptionSpec::flag(
            "update",
            "golden: (re)write the .golden sidecars; conformance: (re)write docs/reference/conformance-audit.md",
        ),
        OptionSpec::value("cases", "100", "property: generated inputs per property"),
        OptionSpec::value("iterations", "200", "fuzz: mutated inputs per program"),
        OptionSpec::value(
            "kernel-corpus",
            "",
            "kernel: corpus directory with accept/ and reject/ (default: <suite>/kernel)",
        ),
        OptionSpec::value("opt", "4", "optimization level 0..4 (default 4: every optimization)"),
        OptionSpec::value("seed", "0", "deterministic property and fuzz seed"),
    ]
}

fn run_hitest(ctx: &mut Context<'_>) -> ToolResult {
    let suite_arg = if !ctx.flags.args().is_empty() && !ctx.flags.used("suite") {
        ctx.flags.args()[0].clone()
    } else {
        ctx.flags.string("suite").to_owned()
    };
    let suite = PathBuf::from(&suite_arg);
    if !suite.exists() {
        ctx.error("E.TEST.SUITE", format!("{suite_arg}: no such file or directory"));
        return ToolResult::with_code(EXIT_ERROR);
    }

    let mode: Mode = match ctx.flags.string("mode").parse() {
        Ok(m) => m,
        Err(e) => {
            ctx.error("E.TEST.MODE", e.to_string());
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let cross_raw = ctx.flags.string("cross");
    let cross_targets = if !cross_raw.is_empty() {
        if cross_raw == "all" {
            None
        } else {
            Some(
                cross_raw
                    .split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect(),
            )
        }
    } else if mode == Mode::Cross {
        ctx.error("E.TEST.CROSS", "--mode cross needs --cross=<triples>|all");
        return ToolResult::with_code(EXIT_ERROR);
    } else {
        None
    };

    let opt_level = match ctx.flags.parse_i64("opt") {
        Ok(v) if (0..=4).contains(&v) => v as u8,
        _ => {
            ctx.error("E.TARGET.OPT", "opt level must be 0..4");
            return ToolResult::with_code(EXIT_TARGET);
        }
    };
    let cases_n = ctx.flags.int("cases").max(1) as usize;
    let iterations_n = ctx.flags.int("iterations").max(1) as usize;
    let seed = ctx.flags.int("seed").max(0) as u64;

    let mut compiler_options = CompilerOptions {
        opt: opt_level,
        solver: "kernel".to_owned(),
        module_paths: ctx
            .flags
            .strings("module-path")
            .into_iter()
            .map(PathBuf::from)
            .collect(),
        ..CompilerOptions::default()
    };
    if let Some(root) = if suite.is_dir() {
        Some(suite.clone())
    } else {
        suite.parent().map(Path::to_path_buf)
    } && !compiler_options.module_paths.contains(&root)
    {
        compiler_options.module_paths.push(root);
    }

    let cfg = SuiteConfig {
        suite,
        mode: if !cross_raw.is_empty() && !ctx.flags.used("mode") {
            Mode::Cross
        } else {
            mode
        },
        cross_targets,
        kernel_corpus: non_empty_string(ctx.flags.string("kernel-corpus")).map(PathBuf::from),
        seed,
        property_cases: cases_n,
        fuzz_iterations: iterations_n,
        perf_samples: 5,
        update: ctx.flags.bool("update"),
        domains: ctx.flags.bool("domains"),
        domain_out: non_empty_string(ctx.flags.string("domain-out")).map(PathBuf::from),
        compiler_options,
    };

    let rep = match run_suite(&cfg) {
        Ok(r) => r,
        Err(e) => {
            ctx.error("E.TEST.SUITE", e.to_string());
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    for c in &rep.cases {
        if c.status == CaseStatus::Fail {
            let mut d = new_diag(
                Severity::Error,
                format!("E.TEST.{}", c.mode.to_ascii_uppercase()),
                DiagSpan {
                    file: c.name.clone(),
                    ..DiagSpan::default()
                },
                &c.detail,
            );
            d = with_fact(d, "target", &c.target);
            ctx.diag(d);
        }
    }
    for ds in &rep.domain_suites {
        if ds.status == CaseStatus::Fail {
            ctx.error("E.TEST.DOMAINS", format!("{}: {}", ds.name, ds.evidence));
        }
    }

    let mut lines = vec![
        format!("cases: {}", rep.cases.len()),
        format!("failed: {}", rep.failed),
        format!("skipped: {}", rep.skipped),
    ];
    for c in &rep.cases {
        let mut line = format!("{} {}", c.mode, c.name);
        if !c.target.is_empty() {
            line.push_str(&format!(" [{}]", c.target));
        }
        line.push_str(&format!(": {:?}", c.status).to_ascii_lowercase());
        if !c.detail.is_empty() {
            line.push_str(" — ");
            line.push_str(&c.detail);
        }
        lines.push(line);
    }
    for d in &rep.domain_suites {
        lines.push(format!(
            "domain {} {}: {}",
            d.section,
            d.name,
            format!("{:?}", d.status).to_ascii_lowercase()
        ));
    }

    let code = if rep.ok() { EXIT_OK } else { EXIT_ERROR };
    ToolResult {
        code,
        text: text_report("hitest", &lines),
        data: Some(json!({
            "cases": rep.cases,
            "failed": rep.failed,
            "skipped": rep.skipped,
            "seed": seed,
            "domains": rep.domain_suites,
        })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 4. hils
// ============================================================================

fn hils_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::flag("stdio", "use stdio framing"),
        OptionSpec::value("port", "", "TCP port for LSP JSON-RPC"),
    ]
}

fn run_hils(ctx: &mut Context<'_>) -> ToolResult {
    let port_str = ctx.flags.string("port");
    let port: u16 = if port_str.is_empty() {
        0
    } else {
        match port_str.parse::<u16>() {
            Ok(p) => p,
            Err(_) => {
                ctx.error("E.LSP", format!("invalid --port: {port_str}"));
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    };
    let stdio = ctx.flags.bool("stdio") || port == 0;
    let opts = hi_lsp::Options {
        stdio,
        port,
        root: Some(ctx.dir.clone()),
        ..hi_lsp::Options::default()
    };

    let res = if stdio {
        hi_lsp::serve_stdio(opts)
    } else {
        hi_lsp::serve_tcp(opts)
    };

    if let Err(e) = res {
        ctx.error("E.LSP.SERVE", e.to_string());
        return ToolResult::with_code(EXIT_INTERNAL);
    }
    ToolResult {
        code: EXIT_OK,
        text: if stdio {
            String::new()
        } else {
            "hils: server exited cleanly\n".to_owned()
        },
        data: Some(json!({ "port": port, "stdio": stdio })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 5. hidap
// ============================================================================

fn hidap_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::flag("stdio", "use stdio framing"),
        OptionSpec::value("port", "", "TCP port for DAP"),
    ]
}

fn run_hidap(ctx: &mut Context<'_>) -> ToolResult {
    let port_str = ctx.flags.string("port");
    let port: u16 = if port_str.is_empty() {
        0
    } else {
        match port_str.parse::<u16>() {
            Ok(p) => p,
            Err(_) => {
                ctx.error("E.DAP", format!("invalid --port: {port_str}"));
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    };
    let stdio = ctx.flags.bool("stdio") || port == 0;

    let res = if stdio {
        hi_dap::serve_stdio()
    } else {
        hi_dap::serve_tcp(("127.0.0.1", port))
    };

    if let Err(e) = res {
        ctx.error("E.DAP.SERVE", e.to_string());
        return ToolResult::with_code(EXIT_INTERNAL);
    }
    ToolResult {
        code: EXIT_OK,
        text: if stdio {
            String::new()
        } else {
            "hidap: adapter exited cleanly\n".to_owned()
        },
        data: Some(json!({ "port": port, "stdio": stdio })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 6. hifmt
// ============================================================================

fn hifmt_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::flag("check", "report differences without writing"),
        OptionSpec::flag_short("write", 'w', "rewrite files in place"),
    ]
}

fn run_hifmt(ctx: &mut Context<'_>) -> ToolResult {
    let check = ctx.flags.bool("check");
    let write = ctx.flags.bool("write");
    let json_mode = ctx.flags.bool("json");

    if check && write {
        ctx.error("E.CLI.FLAGS", "--check and --write are mutually exclusive");
        return ToolResult::with_code(EXIT_ERROR);
    }

    let args = ctx.flags.args().to_vec();
    if args.is_empty() || (args.len() == 1 && args[0] == "-") {
        let mut data = Vec::new();
        if let Err(e) = ctx.stdin.read_to_end(&mut data) {
            ctx.error("E.IO", format!("reading stdin: {e}"));
            return ToolResult::with_code(EXIT_ERROR);
        }
        let h = Hash::bytes(&data);
        let file = match hi_syntax::parse(&data, h) {
            Ok(f) => f,
            Err(errs) => {
                for d in syntax_diagnostics("<stdin>", &data, "E.SYNTAX", &errs) {
                    ctx.diag(d);
                }
                return ToolResult::with_code(EXIT_ERROR);
            }
        };
        let formatted = hi_syntax::format(&file);
        let out_bytes = formatted.as_bytes();
        let diff = out_bytes != data.as_slice();
        if check && diff {
            ctx.error("E.FMT.DIFF", "1 file(s) not formatted");
            return ToolResult {
                code: EXIT_ERROR,
                text: String::new(),
                data: Some(json!({
                    "files": [{ "path": "<stdin>", "hash": Hash::bytes(out_bytes).to_hex(), "changed": true }],
                    "changed": 1,
                })),
                diagnostics: Vec::new(),
            };
        }
        if !check && !json_mode {
            let _ = ctx.stdout.write_all(out_bytes);
        }
        return ToolResult {
            code: EXIT_OK,
            text: String::new(),
            data: Some(json!({
                "files": [{ "path": "<stdin>", "hash": Hash::bytes(out_bytes).to_hex(), "changed": diff }],
                "changed": usize::from(diff),
            })),
            diagnostics: Vec::new(),
        };
    }

    let srcs = match load_sources(&args) {
        Ok(s) => s,
        Err(e) => {
            ctx.error("E.IO", format!("cannot load sources: {e}"));
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let mut changed = 0usize;
    let mut failed = 0usize;
    let mut items = Vec::with_capacity(srcs.len());
    let mut wrote_raw = false;

    for s in &srcs {
        let file = match hi_syntax::parse(&s.data, s.hash) {
            Ok(f) => f,
            Err(errs) => {
                for d in syntax_diagnostics(&s.display, &s.data, "E.SYNTAX", &errs) {
                    ctx.diag(d);
                }
                failed += 1;
                continue;
            }
        };
        let formatted = hi_syntax::format(&file);
        let out_bytes = formatted.as_bytes();
        let diff = out_bytes != s.data.as_slice();
        if diff {
            changed += 1;
            if write
                && let Err(e) = write_file_atomic(&s.path, out_bytes, 0o644)
            {
                ctx.error("E.IO.WRITE", e);
                failed += 1;
            }
        }
        if !check && !write && !json_mode {
            if let Err(e) = ctx.stdout.write_all(out_bytes) {
                ctx.error("E.IO.OUTPUT", e.to_string());
                failed += 1;
            } else {
                wrote_raw = true;
            }
        }
        items.push(json!({
            "path": s.display,
            "hash": Hash::bytes(out_bytes).to_hex(),
            "changed": diff,
        }));
    }

    let mut code = if failed > 0 { EXIT_ERROR } else { EXIT_OK };
    if check && changed > 0 {
        code = EXIT_ERROR;
        ctx.error("E.FMT.DIFF", format!("{changed} file(s) not formatted"));
    }

    let mut lines = vec![
        format!("files: {}", items.len()),
        format!("changed: {changed}"),
    ];
    for item in &items {
        let path = item["path"].as_str().unwrap_or("");
        let status = if item["changed"].as_bool().unwrap_or(false) {
            "diff"
        } else {
            "clean"
        };
        lines.push(format!("{path}: {status}"));
    }

    ToolResult {
        code,
        text: if wrote_raw {
            String::new()
        } else {
            text_report("hifmt", &lines)
        },
        data: Some(json!({ "files": items, "changed": changed })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 7. hilint
// ============================================================================

fn hilint_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value("level", "warn", "warn|error"),
        OptionSpec::list(
            "rules",
            format!("only run named rules: {}", LINT_RULES.join(", ")),
        ),
        OptionSpec::flag("fix", "apply the fix-its to the sources"),
    ]
}

fn run_hilint(ctx: &mut Context<'_>) -> ToolResult {
    let Some(srcs) = load_or_report(ctx) else {
        return ToolResult::with_code(EXIT_ERROR);
    };

    let level = ctx.flags.string("level").to_owned();
    if level != "warn" && level != "error" {
        ctx.error("E.LINT.LEVEL", format!("invalid --level {level:?} (expected warn|error)"));
        return ToolResult::with_code(EXIT_ERROR);
    }

    let mut only = Vec::new();
    for raw in ctx.flags.strings("rules") {
        for r in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if !LINT_RULES.contains(&r) {
                ctx.error(
                    "E.LINT.RULE",
                    format!("unknown rule {r} (rules: {})", LINT_RULES.join(", ")),
                );
                return ToolResult::with_code(EXIT_ERROR);
            }
            only.push(r.to_owned());
        }
    }

    let severity = if level == "error" {
        Severity::Error
    } else {
        Severity::Warning
    };
    let do_fix = ctx.flags.bool("fix");

    let mut findings_json = Vec::new();
    let mut failed = 0usize;
    let mut fixed_edits = 0usize;

    for s in &srcs {
        let mut module_paths = Vec::new();
        if let Some(parent) = s.path.parent()
            && !parent.as_os_str().is_empty()
        {
            module_paths.push(parent.to_path_buf());
        }
        let opts = LintOptions {
            only: only.clone(),
            module_paths,
            files: BTreeMap::new(),
            source_path: Some(s.path.clone()),
        };

        let diags = match lint(&s.data, &opts) {
            Ok(d) => d,
            Err(err) => {
                if err.diagnostics.is_empty() {
                    ctx.error("E.LINT.INPUT", err.message);
                } else {
                    for d in err.diagnostics {
                        ctx.diag(d);
                    }
                }
                failed += 1;
                continue;
            }
        };

        for mut d in diags.clone() {
            d.severity = severity;
            let rule = d
                .facts
                .iter()
                .find(|f| f.kind == "rule")
                .map(|f| f.value.clone())
                .unwrap_or_default();
            let decl = d
                .facts
                .iter()
                .find(|f| f.kind == "decl")
                .map(|f| f.value.clone())
                .unwrap_or_default();
            let fix_title = d
                .fixes
                .first()
                .map(|f| f.title.clone())
                .unwrap_or_default();

            findings_json.push(json!({
                "rule": rule,
                "path": s.display,
                "decl": decl,
                "message": d.message,
                "span": d.span,
                "fix": fix_title,
            }));
            ctx.diag(d);
        }

        if do_fix {
            let edit_count: usize = diags
                .iter()
                .flat_map(|d| d.fixes.iter())
                .map(|f| f.edits.len())
                .sum();
            if edit_count > 0 {
                let src_str = String::from_utf8_lossy(&s.data);
                let patched = apply_fixes(&src_str, &diags);
                if patched.as_bytes() != s.data.as_slice() {
                    if let Err(e) = write_file_atomic(&s.path, patched.as_bytes(), 0o644) {
                        ctx.error("E.LINT.FIX", format!("{}: {e}", s.display));
                        failed += 1;
                        continue;
                    }
                    fixed_edits += edit_count;
                }
            }
        }
    }

    let code = if failed > 0 || (!findings_json.is_empty() && level == "error" && !do_fix) {
        EXIT_ERROR
    } else {
        EXIT_OK
    };

    let mut lines = vec![
        format!("findings: {}", findings_json.len()),
        format!("level: {level}"),
    ];
    if do_fix {
        lines.push(format!("edits applied: {fixed_edits}"));
    }
    for f in &findings_json {
        lines.push(format!(
            "{}:{}:{}: {} [{}] fix: {}",
            f["path"].as_str().unwrap_or(""),
            f["span"]["line"].as_u64().unwrap_or(0),
            f["span"]["col"].as_u64().unwrap_or(0),
            f["message"].as_str().unwrap_or(""),
            f["rule"].as_str().unwrap_or(""),
            f["fix"].as_str().unwrap_or(""),
        ));
    }

    ToolResult {
        code,
        text: text_report("hilint", &lines),
        data: Some(json!({ "findings": findings_json, "editsApplied": fixed_edits })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 8. hidoc
// ============================================================================

fn hidoc_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value("out", "docs", "output directory"),
        OptionSpec::list("module-path", "directory searched for imports; repeatable"),
    ]
}

fn run_hidoc(ctx: &mut Context<'_>) -> ToolResult {
    let Some(srcs) = load_or_report(ctx) else {
        return ToolResult::with_code(EXIT_ERROR);
    };

    let out_dir = PathBuf::from(ctx.flags.string("out"));
    if let Err(e) = fs::create_dir_all(&out_dir) {
        ctx.error("E.IO", format!("{}: {e}", out_dir.display()));
        return ToolResult::with_code(EXIT_INTERNAL);
    }

    let pairs: Vec<(PathBuf, String)> = srcs
        .iter()
        .map(|s| (s.path.clone(), String::from_utf8_lossy(&s.data).into_owned()))
        .collect();
    let module_paths: Vec<PathBuf> = ctx
        .flags
        .strings("module-path")
        .into_iter()
        .map(PathBuf::from)
        .collect();

    let generated = match generate_docs_with_options(&pairs, &module_paths) {
        Ok(docs) => docs,
        Err(err) => {
            if err.diagnostics.is_empty() {
                ctx.error(err.code, err.message);
            } else {
                for d in err.diagnostics {
                    ctx.diag(d);
                }
            }
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let mut docs_json = Vec::new();
    let mut code = EXIT_OK;
    for doc in &generated {
        let path = out_dir.join(&doc.filename);
        if let Err(e) = write_file_atomic(&path, doc.markdown.as_bytes(), 0o644) {
            ctx.error("E.IO.WRITE", e);
            code = EXIT_INTERNAL;
            continue;
        }
        if doc.filename != "index.md" {
            docs_json.push(json!({
                "module": doc.module,
                "path": path.to_string_lossy(),
                "hash": Hash::bytes(doc.markdown.as_bytes()).to_hex(),
            }));
        }
    }

    let lines = vec![
        format!("documents: {}", docs_json.len()),
        format!("out: {}", out_dir.display()),
    ];
    ToolResult {
        code,
        text: text_report("hidoc", &lines),
        data: Some(json!({ "documents": docs_json })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 9. hirepl
// ============================================================================

fn hirepl_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value("target", "", "target triple (default: this machine)"),
        OptionSpec::value("target-cpu", "", "the exact CPU (default: native)"),
        OptionSpec::list("module-path", "directory searched for imports; repeatable"),
    ]
}

fn is_evaluable_repl_input(input: &str) -> bool {
    let trimmed = input.trim();
    !trimmed.is_empty() && !trimmed.starts_with("//") && !trimmed.starts_with(':')
}

fn run_hirepl(ctx: &mut Context<'_>) -> ToolResult {
    let opts = CompilerOptions {
        target: ctx.flags.string("target").to_owned(),
        target_cpu: ctx.flags.string("target-cpu").to_owned(),
        module_paths: ctx
            .flags
            .strings("module-path")
            .into_iter()
            .map(PathBuf::from)
            .collect(),
        solver: "kernel".to_owned(),
        ..CompilerOptions::default()
    };

    let mut session = ReplSession::new(opts);
    let json_mode = ctx.flags.bool("json");
    let interactive = !json_mode && io::stdin().is_terminal();

    let mut output_lines: Vec<String> = Vec::new();
    let mut evaluations = 0usize;
    let mut failures = 0usize;

    // Optional preload files passed as positional args.
    for path in ctx.flags.args().to_vec() {
        match fs::read_to_string(&path) {
            Ok(content) => {
                let evaluable = is_evaluable_repl_input(&content);
                match session.eval_input(&content) {
                    Ok(ReplOutcome::Output(text)) => {
                        if evaluable {
                            evaluations += 1;
                        }
                        if !text.is_empty() {
                            for l in text.lines() {
                                output_lines.push(l.to_owned());
                            }
                            if !json_mode {
                                let _ = writeln!(ctx.stdout, "{text}");
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        failures += 1;
                        let msg = format!("error: {}", err.message);
                        output_lines.push(msg.clone());
                        if !json_mode {
                            let _ = writeln!(ctx.stdout, "{msg}");
                        }
                    }
                }
            }
            Err(e) => {
                failures += 1;
                ctx.error("E.IO", format!("{path}: {e}"));
            }
        }
    }

    let mut reader = BufReader::new(&mut *ctx.stdin);
    let mut line = String::new();
    let mut block_buf: Vec<String> = Vec::new();

    loop {
        if interactive {
            let prompt = if session.in_multiline_block() {
                "| "
            } else {
                "> "
            };
            let _ = write!(ctx.stdout, "{prompt}");
            let _ = ctx.stdout.flush();
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                ctx.error("E.IO", e.to_string());
                return ToolResult {
                    code: EXIT_INTERNAL,
                    text: String::new(),
                    data: Some(json!({
                        "evaluations": evaluations,
                        "failures": failures,
                        "output": output_lines,
                    })),
                    diagnostics: Vec::new(),
                };
            }
        }

        let trimmed_eol = line.trim_end_matches(['\r', '\n']);
        let was_in_block = session.in_multiline_block();
        let evaluated_payload_is_evaluable = if was_in_block {
            if trimmed_eol.trim() == ":}" {
                let combined = block_buf.join("\n");
                block_buf.clear();
                is_evaluable_repl_input(&combined)
            } else {
                block_buf.push(trimmed_eol.to_owned());
                false
            }
        } else {
            if trimmed_eol.trim() == ":{" {
                block_buf.clear();
            }
            is_evaluable_repl_input(trimmed_eol)
        };

        match session.eval_line(trimmed_eol) {
            Ok(ReplOutcome::Quit) => break,
            Ok(ReplOutcome::Continue) => {}
            Ok(ReplOutcome::Output(text)) => {
                if evaluated_payload_is_evaluable {
                    evaluations += 1;
                }
                if !text.is_empty() {
                    for l in text.lines() {
                        output_lines.push(l.to_owned());
                    }
                    if !json_mode {
                        let _ = writeln!(ctx.stdout, "{text}");
                    }
                }
            }
            Err(err) => {
                failures += 1;
                let msg = format!("error: {}", err.message);
                output_lines.push(msg.clone());
                if !json_mode {
                    let _ = writeln!(ctx.stdout, "{msg}");
                }
            }
        }
    }

    if session.in_multiline_block() {
        failures += 1;
        let msg = "error: the input ended inside a :{ block".to_owned();
        output_lines.push(msg.clone());
        if !json_mode {
            let _ = writeln!(ctx.stdout, "{msg}");
        }
    }

    ToolResult {
        code: if failures > 0 { EXIT_ERROR } else { EXIT_OK },
        text: String::new(),
        data: Some(json!({
            "evaluations": evaluations,
            "failures": failures,
            "output": output_lines,
        })),
        diagnostics: Vec::new(),
    }
}

// ============================================================================
// 10. himanifest
// ============================================================================

fn himanifest_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::value(
            "source",
            "",
            "also check that the artifact was compiled from this source file",
        ),
        OptionSpec::flag(
            "strict",
            "fail on any unverified pass, refused optimization change, or Axiom A13 violation",
        ),
        OptionSpec::flag(
            "require-provenance",
            "fail if SLSA v1.1 build provenance is missing",
        ),
        OptionSpec::flag(
            "require-machine-proof",
            "fail if any function fell back to structural decoded validation instead of machine-value-graph",
        ),
    ]
}

fn manifest_summary_lines(rep: &VerifyReport) -> Vec<String> {
    let mut lines = vec![
        format!("valid: {}", rep.valid),
        format!("target: {}", rep.target),
        format!("source: {}", rep.source),
        format!("manifest: {}", rep.manifest_hash),
        format!("passes: {}", rep.pass_count),
        format!("backend certificates: {}", rep.backend_cert_count),
        format!("checks: {}", rep.checks.join(", ")),
    ];
    for f in &rep.failures {
        lines.push(format!("failure: {f}"));
    }
    lines
}

fn run_himanifest(ctx: &mut Context<'_>) -> ToolResult {
    let args = ctx.flags.args().to_vec();
    if args.len() != 2 || (args[0] != "verify" && args[0] != "show") {
        ctx.error("E.MANIFEST.ARGS", "usage: himanifest verify|show <artifact>");
        return ToolResult::with_code(EXIT_ERROR);
    }
    let sub = &args[0];
    let artifact_path = &args[1];

    let data = match fs::read(artifact_path) {
        Ok(b) => b,
        Err(e) => {
            ctx.error("E.MANIFEST.IO", format!("{artifact_path}: {e}"));
            return ToolResult::with_code(EXIT_ERROR);
        }
    };

    let expected_source = if !ctx.flags.string("source").is_empty() {
        let src_path = ctx.flags.string("source");
        match fs::read(src_path) {
            Ok(src_bytes) => Some(Hash::bytes(&src_bytes)),
            Err(e) => {
                ctx.error("E.MANIFEST.IO", format!("{src_path}: {e}"));
                return ToolResult::with_code(EXIT_ERROR);
            }
        }
    } else {
        None
    };

    let opts = VerifyOptions {
        source: expected_source,
        strict: ctx.flags.bool("strict"),
        require_provenance: ctx.flags.bool("require-provenance"),
        require_machine_proof: ctx.flags.bool("require-machine-proof"),
    };

    let checkers = all_claim_checkers();
    let (manifest, rep) = match verify_artifact_with_manifest(&data, &opts, &checkers) {
        Ok(pair) => pair,
        Err(e) => {
            ctx.error("E.MANIFEST.VERIFY", e.to_string());
            return ToolResult {
                code: EXIT_ERROR,
                text: format!("himanifest: valid=false\n  failure: {e}\n"),
                data: Some(json!({
                    "valid": false,
                    "checks": [],
                    "failures": [e.to_string()],
                })),
                diagnostics: Vec::new(),
            };
        }
    };

    for f in &rep.failures {
        ctx.error("E.MANIFEST.VERIFY", f.clone());
    }
    let code = if rep.valid { EXIT_OK } else { EXIT_ERROR };
    let summary = manifest_summary_lines(&rep);

    if sub == "show" {
        let manifest_json: Value = cbor_to_json(&manifest.to_cbor_value());
        let pretty = serde_json::to_string_pretty(&manifest_json).unwrap_or_else(|_| "{}".to_owned());
        return ToolResult {
            code,
            text: format!("{pretty}\n{}", text_report("himanifest", &summary)),
            data: Some(json!({
                "manifest": manifest_json,
                "verification": rep,
            })),
            diagnostics: Vec::new(),
        };
    }

    ToolResult {
        code,
        text: text_report(&format!("himanifest: valid={}", rep.valid), &summary),
        data: serde_json::to_value(&rep).ok(),
        diagnostics: Vec::new(),
    }
}

fn non_empty_string(s: &str) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use hi_build::{BuildError, WorkerRequest};

    use super::{
        build_worker_packages, classify_build_error, compiler_options_from_flags, hic_options,
        serve_worker_request,
    };
    use crate::cli::{Flags, common_options};
    use crate::diag::{EXIT_ERROR, EXIT_OK, EXIT_PROOF, EXIT_TARGET};

    #[test]
    fn hibuild_error_classification_maps_cache_and_remote_to_exit_3() {
        assert_eq!(classify_build_error(&BuildError::DryRun).0, EXIT_OK);
        assert_eq!(
            classify_build_error(&BuildError::ActionFailed {
                name: "compile".to_owned(),
                message: "failed".to_owned(),
            })
            .0,
            EXIT_PROOF
        );
        assert_eq!(
            classify_build_error(&BuildError::Cas("miss".to_owned())).0,
            EXIT_TARGET
        );
        assert_eq!(
            classify_build_error(&BuildError::CasCorrupt {
                digest: "abc".to_owned(),
            })
            .0,
            EXIT_TARGET
        );
        assert_eq!(
            classify_build_error(&BuildError::Remote("unreachable".to_owned())).0,
            EXIT_TARGET
        );
        assert_eq!(
            classify_build_error(&BuildError::Http("503".to_owned())).0,
            EXIT_TARGET
        );
        assert_eq!(
            classify_build_error(&BuildError::Starlark("syntax".to_owned())).0,
            EXIT_ERROR
        );
    }

    #[test]
    fn hic_freestanding_defaults_image_to_bin_unless_explicit() {
        let mut spec = common_options();
        spec.extend(hic_options());

        let flags_default = Flags::parse(&spec, &["--freestanding".to_owned()]).unwrap();
        let opt_default = compiler_options_from_flags(&flags_default).unwrap();
        assert!(opt_default.freestanding);
        assert_eq!(opt_default.image, "bin");

        let flags_hex = Flags::parse(
            &spec,
            &["--freestanding".to_owned(), "--image=hex".to_owned()],
        )
        .unwrap();
        let opt_hex = compiler_options_from_flags(&flags_hex).unwrap();
        assert_eq!(opt_hex.image, "hex");

        let flags_empty = Flags::parse(
            &spec,
            &["--freestanding".to_owned(), "--image=".to_owned()],
        )
        .unwrap();
        let opt_empty = compiler_options_from_flags(&flags_empty).unwrap();
        assert_eq!(opt_empty.image, "");

        let flags_check = Flags::parse(
            &spec,
            &["--freestanding".to_owned(), "--emit=check".to_owned()],
        )
        .unwrap();
        let opt_check = compiler_options_from_flags(&flags_check).unwrap();
        assert_eq!(opt_check.image, "");
    }

    #[test]
    fn worker_packages_do_not_double_package_prefix_and_compile_cleanly() {
        let mut raw = BTreeMap::new();
        let mut geom_files = BTreeMap::new();
        geom_files.insert(
            "geom.hi".to_owned(),
            b"module geom where\n  total fn base : Int = 40\n".to_vec(),
        );
        geom_files.insert(
            "geom/vec.hi".to_owned(),
            b"module geom::vec where\n  total fn two : Int = 2\n".to_vec(),
        );
        geom_files.insert(
            "util.hi".to_owned(),
            b"module geom::util where\n  total fn one : Int = 1\n".to_vec(),
        );
        raw.insert("geom".to_owned(), geom_files);

        let pkgs = build_worker_packages(raw.clone());
        let geom = pkgs.get("geom").expect("geom package");
        assert!(geom.files.contains_key("geom.hi"));
        assert!(geom.files.contains_key("geom/vec.hi"));
        assert!(geom.files.contains_key("geom/util.hi"));
        assert!(!geom.files.contains_key("geom/geom.hi"));
        assert!(!geom.files.contains_key("geom/geom/vec.hi"));

        // End-to-end hermetic compilation using package-prefixed keys from hi-build.
        let main_src = b"module app where\n  import geom\n  import geom::vec\n  total fn main : Int = geom::base + geom::vec::two\n";
        let req = WorkerRequest {
            source: main_src.to_vec(),
            source_path: "app.hi".to_owned(),
            emit: "check".to_owned(),
            opt: 0,
            solver: "kernel".to_owned(),
            packages: raw,
            ..WorkerRequest::default()
        };
        let resp = serve_worker_request(req);
        assert!(
            resp.error.is_empty(),
            "worker request with packages failed: {} (diags={:?})",
            resp.error,
            resp.diagnostics
        );
        assert!(!resp.output.is_empty());
    }
}
