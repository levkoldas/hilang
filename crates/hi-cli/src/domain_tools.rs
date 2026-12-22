//! Implementations of all 44 specialized HILANG domain tools wired directly
//! to `hi-domains`, `hi-compiler`, `hi-core`, `hi-syntax`, `hi-manifest`, and
//! `hi-build`.
//!
//! Every domain tool shares the common base flags (`--verify`, `--module-path`,
//! `--target`, `--target-cpu`, `--opt`, `--solver`, `--cross`, `--rules-only`,
//! `--out`, `--name`, `--bundle`, `--dump`, `--root`) and produces the stable
//! JSON schema `{tool, files, decls, obligations, findings, metrics, evidence, artifacts}`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hi_base::{DiagSpan, GradeOp, Mult, Severity, Span};
use hi_compiler::{
    Options as CompilerOptions, VERSION, all_claim_checkers, compile, host_triple, resolve_target,
};
use hi_domains::{
    DomainClass, DomainError, DomainOutcome, DomainView, PassError, emit_domain, tables_for_keys,
};
use hi_hash::Hash;
use hi_manifest::{DIGEST_ALGORITHM, Statement, VerifyOptions, check_statement, verify_artifact_with_manifest};
use hi_syntax::TokenKind;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cli::{CommandSpec, Context, OptionSpec, ToolResult, text_report};
use crate::diag::{
    EXIT_ERROR, EXIT_INTERNAL, EXIT_OK, EXIT_TARGET, info_diag, new_diag, source_span, with_fact,
};
use crate::sources::{
    Source, SourceInfo, analyze_source_with_options, cbor_to_json, load_or_report,
    write_file_atomic,
};

/// One structured domain finding inside [`DomainReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainFinding {
    pub path: String,
    pub decl: String,
    pub code: String,
    pub severity: String,
    pub message: String,
    pub span: DiagSpan,
}

/// One artifact file emitted by a domain tool (`--out`, `--bundle`, `--dump`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainArtifact {
    pub path: String,
    pub hash: String,
}

/// Canonical structured report emitted by all 44 specialized domain tools.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DomainReport {
    pub tool: String,
    pub files: usize,
    pub decls: usize,
    pub obligations: usize,
    pub findings: Vec<DomainFinding>,
    pub metrics: BTreeMap<String, i64>,
    pub evidence: Vec<String>,
    pub artifacts: Vec<DomainArtifact>,
}

/// Static descriptor for one of the 44 domain tools.
#[derive(Debug, Clone, Copy)]
pub struct DomainToolSpec {
    pub name: &'static str,
    pub summary: &'static str,
    /// Canonical short table keys matching `hi_domains::table_short_key`.
    pub tables: &'static [&'static str],
    /// Registered `--emit` domain artifact names associated with this tool.
    pub emits: &'static [&'static str],
}

/// All 44 domain tools in canonical sorted order, covering 100% of the 53
/// registered domain tables in `hi_domains::domains::all_domain_tables()`.
pub const DOMAIN_SPECS: &[DomainToolSpec] = &[
    DomainToolSpec {
        name: "hiagent",
        summary: "Audit std::agent actions and capabilities, std::bdi agents and std::llm schemas.",
        tables: &["agent", "bdi", "agentloop"],
        emits: &["llm-grammar"],
    },
    DomainToolSpec {
        name: "hiagentsec",
        summary: "Check std::agent control and data flow for prompt injection and target admission.",
        tables: &["agent", "norms"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiams",
        summary: "Audit analog/mixed-signal ODE, event, and clock contracts.",
        tables: &["ams"],
        emits: &["analog"],
    },
    DomainToolSpec {
        name: "hicert",
        summary: "Assemble and verify certification bundles.",
        tables: &["tier", "boot"],
        emits: &["qualification", "pcc", "validation-suite", "dap-ghosts"],
    },
    DomainToolSpec {
        name: "hicgra",
        summary: "Map @[cgra] kernels onto their arrays: modulo schedule, placement and routing, verified.",
        tables: &["cgra"],
        emits: &["cgra"],
    },
    DomainToolSpec {
        name: "hicodec",
        summary: "Verify codec round-trip laws and declarations.",
        tables: &["codec", "table"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hicomponent",
        summary: "Generate and verify the WIT component interface and canonical ABI of @[export] functions.",
        tables: &["lang", "secure"],
        emits: &["wit"],
    },
    DomainToolSpec {
        name: "hideploy",
        summary: "Place std::edge services on device, fog and cloud with standbys.",
        tables: &["norms", "sched"],
        emits: &["edge-placement", "energy-placement", "failover-plan"],
    },
    DomainToolSpec {
        name: "hidistributed",
        summary: "Verify sources across multiple target triples.",
        tables: &["dist", "link", "netio"],
        emits: &["unikernel", "p4", "ebpf"],
    },
    DomainToolSpec {
        name: "hidqc",
        summary: "Audit distributed quantum protocols and fault models.",
        tables: &["quantum"],
        emits: &["qasm", "qnode"],
    },
    DomainToolSpec {
        name: "hifair",
        summary: "Certify std::fair parity and opportunity contracts, audits and pipelines.",
        tables: &["fair"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hifed",
        summary: "Check std::federated round protocols, aggregation laws and DP budgets.",
        tables: &["federated"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiftqc",
        summary: "Audit fault-tolerant distributed quantum declarations.",
        tables: &["quantum"],
        emits: &["surface", "magic"],
    },
    DomainToolSpec {
        name: "higrad",
        summary: "Report CORE grades and the cost bounds AARA infers for list-recursive functions.",
        tables: &["fusion", "sl", "linmem"],
        emits: &["litmus"],
    },
    DomainToolSpec {
        name: "hihls",
        summary: "Synthesize @[hls] and @[hw] designs: timing types, verified schedule and binding, RTL simulated against the function.",
        tables: &["hls"],
        emits: &["verilog"],
    },
    DomainToolSpec {
        name: "hilineage",
        summary: "Explore std::provenance lineage: provenance types, semiring laws, traced rows and the lineage index.",
        tables: &["online", "table"],
        emits: &[],
    },
    DomainToolSpec {
        name: "himath",
        summary: "Inspect the standard library index and the kernel-verified declaration atoms.",
        tables: &["proof", "format"],
        emits: &["proof-atoms"],
    },
    DomainToolSpec {
        name: "himodel",
        summary: "Model-check TLA-style specifications written in HILANG.",
        tables: &["tla", "dist"],
        emits: &[],
    },
    DomainToolSpec {
        name: "himon",
        summary: "Synthesize and check monitors and shields of std::temporal properties.",
        tables: &["ltl"],
        emits: &["mealy"],
    },
    DomainToolSpec {
        name: "hinet",
        summary: "Certify std::nn networks: local, global and generative robustness.",
        tables: &["p4", "netio", "robust"],
        emits: &["p4"],
    },
    DomainToolSpec {
        name: "hineuro",
        summary: "Report neuromorphic neuron/synapse mapping.",
        tables: &["snn"],
        emits: &["neuro", "snn-ir"],
    },
    DomainToolSpec {
        name: "hionline",
        summary: "Report online-algorithm competitive-ratio grades.",
        tables: &["online"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiparallel",
        summary: "Plan and validate pipeline-parallel std::parallel workloads.",
        tables: &["quant", "poly", "datalayout"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiparse",
        summary: "Dump deterministic tokens and concrete syntax trees as JSON.",
        tables: &["grammar", "format"],
        emits: &["parse-trace"],
    },
    DomainToolSpec {
        name: "hipersistent",
        summary: "Audit persistent and bitemporal version contracts.",
        tables: &["codec", "temporal"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hipim",
        summary: "Report the host/PIM split of std::pim programs.",
        tables: &["pim", "datalayout"],
        emits: &["pim"],
    },
    DomainToolSpec {
        name: "hiprob",
        summary: "Check std::dist models: measures, commutativity, independence, posteriors.",
        tables: &["ppl", "causal"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiproof",
        summary: "Re-check proof states, proposed scripts, certificates and replays with the kernel.",
        tables: &["proof"],
        emits: &["proof-state", "proof-atoms", "isabelle"],
    },
    DomainToolSpec {
        name: "hiproto",
        summary: "Check std::protocol models against an active Dolev-Yao attacker: secrecy, agreement, leaks, forward secrecy and implementations.",
        tables: &["protocol", "dist"],
        emits: &["protocol", "proverif"],
    },
    DomainToolSpec {
        name: "hiprov",
        summary: "Inspect SLSA provenance notes and verify material digests.",
        tables: &["lambda"],
        emits: &["provenance"],
    },
    DomainToolSpec {
        name: "hiquant",
        summary: "Allocate bit widths and prove quantization error and overflow bounds.",
        tables: &["quant"],
        emits: &["qnn-milp"],
    },
    DomainToolSpec {
        name: "hirate",
        summary: "Check std::rt stream rates, buffers, overflow strategies and clocks.",
        tables: &["rt", "pim"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hirepo",
        summary: "Build the proof-aware repository graph, lemma index and retrieval; detect import cycles.",
        tables: &["repo"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hirt",
        summary: "Prove std::rt mixed-criticality task sets schedulable with their schedule tables.",
        tables: &["rt"],
        emits: &["rt-schedule", "rt-evidence"],
    },
    DomainToolSpec {
        name: "hisecure",
        summary: "Check contextual equivalence, capability boundaries and full abstraction of components.",
        tables: &["secure", "cfi"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hisem",
        summary: "Normalize, bound and symbolically execute functions; test the executable semantics.",
        tables: &["sl", "embedded"],
        emits: &["symexec", "k-semantics"],
    },
    DomainToolSpec {
        name: "hishader",
        summary: "Audit shader targets and effect restrictions.",
        tables: &["shader"],
        emits: &["spirv"],
    },
    DomainToolSpec {
        name: "hishift",
        summary: "Certify std::nn distribution-shift risk bounds.",
        tables: &["robust"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hisync",
        summary: "Check task trees, cancellation and deterministic parallelism.",
        tables: &["structured"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hisynth",
        summary: "Check std::synth problems and synthesize their functions from examples and sketches.",
        tables: &["synth"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hitee",
        summary: "Audit TEE capability and attestation contracts.",
        tables: &["tee", "zk"],
        emits: &["fhe", "mpc"],
    },
    DomainToolSpec {
        name: "hitx",
        summary: "Check transaction histories against their isolation level.",
        tables: &["txn", "ledger"],
        emits: &[],
    },
    DomainToolSpec {
        name: "hiwasmfx",
        summary: "Report handler representations and the WasmFX lowering.",
        tables: &["fx", "lambda"],
        emits: &["wasmfx", "wasm"],
    },
    DomainToolSpec {
        name: "hizk",
        summary: "Compile @[zk] functions to R1CS proved determined and equal to the function; fold @[ivc] chains with committed witnesses.",
        tables: &["zk"],
        emits: &["r1cs", "plonk", "ivc"],
    },
];

/// Base CLI flags shared by all 44 specialized domain tools.
#[must_use]
pub fn domain_base_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::flag_default("verify", "true", "compile and verify each source"),
        OptionSpec::list("module-path", "directory searched for imports; repeatable"),
        OptionSpec::value("target", "", "target triple (default: this machine)"),
        OptionSpec::value("target-cpu", "", "the exact CPU (default: native)"),
        OptionSpec::value("opt", "0", "optimization level"),
        OptionSpec::value("solver", "kernel", "z3|cvc5|both|kernel"),
        OptionSpec::list(
            "cross",
            "additional target as triple:cpu, e.g. aarch64-unknown-linux-gnu:armv8.1-a (repeatable)",
        ),
        OptionSpec::flag("rules-only", "report findings without compile verification"),
        OptionSpec::value("out", "", "write the JSON report to a file"),
        OptionSpec::value("name", "", "filter by declaration name"),
        OptionSpec::value("bundle", "", "write certification bundle"),
        OptionSpec::value("dump", "", "write parse dump"),
        OptionSpec::value("root", ".", "artifact root"),
    ]
}

/// Looks up one of the 44 domain tools by exact name.
#[must_use]
pub fn lookup(name: &str) -> Option<CommandSpec> {
    let spec = DOMAIN_SPECS.iter().find(|s| s.name == name)?;
    Some(CommandSpec {
        name: spec.name,
        summary: spec.summary,
        options: domain_base_options,
        run: run_domain_dispatch,
    })
}

fn find_spec(name: &str) -> &'static DomainToolSpec {
    DOMAIN_SPECS
        .iter()
        .find(|s| s.name == name)
        .expect("registered domain tool must exist in DOMAIN_SPECS")
}

fn run_domain_dispatch(ctx: &mut Context<'_>) -> ToolResult {
    let spec = find_spec(ctx.tool);

    let Some(srcs) = load_or_report(ctx) else {
        return ToolResult::with_code(EXIT_ERROR);
    };

    let target_flag = ctx.flags.string("target");
    let target = if target_flag.is_empty() {
        match host_triple(false) {
            Ok(t) => t,
            Err(e) => {
                ctx.error("E.TARGET", e.message);
                return ToolResult::with_code(EXIT_TARGET);
            }
        }
    } else {
        target_flag.to_owned()
    };

    let opt_level = match ctx.flags.parse_i64("opt") {
        Ok(v) if (0..=4).contains(&v) => v as u8,
        _ => {
            ctx.error("E.TARGET.OPT", "opt level must be 0..4");
            return ToolResult::with_code(EXIT_TARGET);
        }
    };
    let solver = ctx.flags.string("solver").to_owned();
    if !matches!(solver.as_str(), "z3" | "cvc5" | "both" | "kernel") {
        ctx.error("E.TARGET.SOLVER", format!("unsupported solver: {solver}"));
        return ToolResult::with_code(EXIT_TARGET);
    }

    let (resolved_target, _) = match resolve_target(&target, ctx.flags.string("target-cpu"), false) {
        Ok(pair) => pair,
        Err(e) => {
            ctx.error("E.TARGET", e.message);
            return ToolResult::with_code(EXIT_TARGET);
        }
    };

    let module_paths: Vec<PathBuf> = ctx
        .flags
        .strings("module-path")
        .into_iter()
        .map(PathBuf::from)
        .collect();
    let rules_only = ctx.flags.bool("rules-only");
    let verify = ctx.flags.bool("verify");
    let name_filter = ctx.flags.string("name").to_owned();

    let mut base_compile_opt = CompilerOptions {
        target: resolved_target.clone(),
        target_cpu: ctx.flags.string("target-cpu").to_owned(),
        emit: "check".to_owned(),
        opt: opt_level,
        solver,
        explain: false,
        module_paths: module_paths.clone(),
        ..CompilerOptions::default()
    };

    let mut infos: Vec<SourceInfo> = Vec::with_capacity(srcs.len());
    let mut views: Vec<(Source, Arc<DomainView>)> = Vec::new();
    let mut failed = false;

    for s in &srcs {
        let mut per_src_opt = base_compile_opt.clone();
        per_src_opt.source_path = Some(s.path.clone());
        if let Some(parent) = s.path.parent()
            && !parent.as_os_str().is_empty()
            && !per_src_opt.module_paths.contains(&parent.to_path_buf())
        {
            per_src_opt.module_paths.push(parent.to_path_buf());
        }

        let (info, prog_opt, diags, ok) = analyze_source_with_options(s, &per_src_opt);
        for d in diags {
            ctx.diag(d);
        }
        infos.push(info);
        if !ok {
            failed = true;
            continue;
        }

        if let Some(prog) = prog_opt {
            let view = Arc::new(DomainView::load(Arc::new(prog.core_data().clone())));
            views.push((s.clone(), view));
            if !rules_only && verify {
                match prog.backend(&per_src_opt) {
                    Ok((_, rep)) => {
                        for d in rep.diagnostics {
                            ctx.diag(d);
                        }
                    }
                    Err(err) => {
                        failed = true;
                        for d in err.diagnostics {
                            ctx.diag(d);
                        }
                    }
                }
            }
        }
    }

    base_compile_opt.target = resolved_target;
    let mut rpt = match spec.name {
        "hiparse" => run_parse_tool(ctx, &srcs, &infos),
        "hicert" => run_cert_tool(ctx, spec, &srcs, &views, &base_compile_opt),
        "hiprov" => run_prov_tool(ctx, spec, &views),
        "himath" => run_math_tool(spec, &views),
        "hiftqc" => run_ftqc_tool(spec, &views),
        "hidistributed" => run_distributed_tool(ctx, spec, &srcs, &views, &base_compile_opt),
        "hirepo" => run_repo_tool(spec, &infos, &views),
        "higrad" => run_grad_tool(spec, &views),
        _ => run_standard_domain_tool(spec, &views),
    };

    if !name_filter.is_empty() {
        rpt.findings
            .retain(|f| f.decl == name_filter || f.decl.ends_with(&format!("::{name_filter}")));
        rpt.evidence.retain(|e| e.contains(&name_filter));
    }

    rpt.tool = spec.name.to_owned();
    rpt.files = srcs.len();
    rpt.decls = infos.iter().map(|i| i.decls.len()).sum();
    rpt.obligations = infos.iter().map(|i| i.obligations).sum();

    let mut code = domain_exit_code(&rpt);
    if failed && code == EXIT_OK {
        code = EXIT_ERROR;
    }

    for f in &rpt.findings {
        let sev = match f.severity.as_str() {
            "error" => Severity::Error,
            "info" => Severity::Info,
            _ => Severity::Warning,
        };
        let d = with_fact(
            with_fact(
                new_diag(sev, &f.code, f.span.clone(), &f.message),
                "path",
                &f.path,
            ),
            "decl",
            &f.decl,
        );
        ctx.diag(d);
    }

    let out_file = ctx.flags.string("out").to_owned();
    if !out_file.is_empty() {
        match serde_json::to_vec_pretty(&rpt) {
            Ok(mut bytes) => {
                bytes.push(b'\n');
                if let Err(e) = write_file_atomic(Path::new(&out_file), &bytes, 0o644) {
                    ctx.error("E.IO.WRITE", e);
                    code = EXIT_ERROR;
                } else {
                    rpt.artifacts.push(DomainArtifact {
                        path: out_file,
                        hash: Hash::bytes(&bytes).to_hex(),
                    });
                }
            }
            Err(e) => {
                ctx.error("E.INTERNAL", e.to_string());
                code = EXIT_INTERNAL;
            }
        }
    }

    if ctx.flags.bool("verbose") {
        let mut vdiag = info_diag("I.VERBOSE", format!("{} domain summary", spec.name));
        vdiag = with_fact(vdiag, "tables", spec.tables.join(","));
        vdiag = with_fact(vdiag, "files", rpt.files.to_string());
        vdiag = with_fact(vdiag, "decls", rpt.decls.to_string());
        vdiag = with_fact(vdiag, "findings", rpt.findings.len().to_string());
        ctx.diag(vdiag);
    }

    let mut lines = vec![
        format!("files: {}", rpt.files),
        format!("decls: {}", rpt.decls),
        format!("obligations: {}", rpt.obligations),
        format!("findings: {}", rpt.findings.len()),
    ];
    for (k, v) in &rpt.metrics {
        lines.push(format!("{k}: {v}"));
    }
    for f in &rpt.findings {
        lines.push(format!("{}:{}: {}", f.path, f.decl, f.message));
    }

    ToolResult {
        code,
        text: text_report(spec.name, &lines),
        data: serde_json::to_value(&rpt).ok(),
        diagnostics: Vec::new(),
    }
}

fn domain_exit_code(r: &DomainReport) -> i32 {
    if r.findings.iter().any(|f| f.severity == "error") {
        EXIT_ERROR
    } else {
        EXIT_OK
    }
}

fn error_finding(path: &str, decl: &str, code: &str, msg: impl Into<String>, span: DiagSpan) -> DomainFinding {
    DomainFinding {
        path: path.to_owned(),
        decl: decl.to_owned(),
        code: code.to_owned(),
        severity: "error".to_owned(),
        message: msg.into(),
        span,
    }
}

fn warn_finding(path: &str, decl: &str, code: &str, msg: impl Into<String>, span: DiagSpan) -> DomainFinding {
    DomainFinding {
        path: path.to_owned(),
        decl: decl.to_owned(),
        code: code.to_owned(),
        severity: "warning".to_owned(),
        message: msg.into(),
        span,
    }
}

/// Returns `true` when an `emit_domain` error indicates that the module simply
/// contains no declarations in this emitter's scope (or hits an explicit
/// target-capability limit for target-specific emitters), rather than a genuine
/// verification or artifact-generation failure.
fn is_emit_out_of_scope(emit_name: &str, err: &PassError) -> bool {
    let PassError::Emit { message, .. } = err else {
        return false;
    };
    let lower = message.to_ascii_lowercase();
    if lower.contains("needs exactly one") {
        return lower.ends_with("the module has 0");
    }
    if lower.contains(" needs ")
        || lower.contains("the module has 0")
        || lower.contains("has no ")
        || lower.contains("has nothing")
        || lower.contains("no exports")
        || lower.contains("unhandled")
    {
        return true;
    }
    if emit_name == "ebpf"
        && lower.contains("emit bpf:")
        && (lower.contains("recursion")
            || lower.contains("float")
            || lower.contains("heap")
            || lower.contains("alloc")
            || lower.contains("512-byte")
            || lower.contains("5 arguments")
            || lower.contains("io")
            || lower.contains("stdout"))
    {
        return true;
    }
    false
}

fn domain_error_span(src: &Source, err: &DomainError) -> DiagSpan {
    if let DomainError::Diagnostic(cd) = err
        && cd.span != Span::ZERO
        && (cd.span.file == src.hash || cd.span.file.is_zero())
    {
        return source_span(&src.display, &src.data, cd.span);
    }
    DiagSpan {
        file: src.display.clone(),
        ..DiagSpan::default()
    }
}

fn pass_error_span(src: &Source, err: &PassError) -> DiagSpan {
    if let Some(cd) = err.diagnostic()
        && cd.span != Span::ZERO
        && (cd.span.file == src.hash || cd.span.file.is_zero())
    {
        return source_span(&src.display, &src.data, cd.span);
    }
    DiagSpan {
        file: src.display.clone(),
        ..DiagSpan::default()
    }
}

fn run_domain_tables(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
    rpt: &mut DomainReport,
) {
    run_domain_tables_with_hook(spec, views, rpt, None);
}

type OutcomeHook<'a> = &'a mut dyn FnMut(&Source, &Arc<DomainView>, &str, &DomainOutcome);

fn run_domain_tables_with_hook(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
    rpt: &mut DomainReport,
    mut on_outcome: Option<OutcomeHook<'_>>,
) {
    let tables = tables_for_keys(spec.tables);

    let mut checks_hit = 0i64;
    let mut reports_hit = 0i64;
    let mut artifacts_hit = 0i64;
    let tool_code = spec.name.trim_start_matches("hi").to_ascii_uppercase();

    for (src, view) in views {
        for table in &tables {
            let scoped_view;
            let target_view = if let Some(effs) = table.effects {
                scoped_view = view.select(effs);
                &scoped_view
            } else {
                view.as_ref()
            };
            for pass in table.passes {
                if !matches!(pass.class, DomainClass::Check | DomainClass::Report) {
                    continue;
                }
                match (pass.run)(target_view) {
                    Ok(Some(outcome)) => {
                        match pass.class {
                            DomainClass::Check => checks_hit += 1,
                            DomainClass::Report => reports_hit += 1,
                            _ => {}
                        }
                        if let Some(hook) = on_outcome.as_deref_mut() {
                            hook(src, view, pass.name, &outcome);
                        }
                        let summary = if !outcome.fields.is_empty() {
                            let obj = serde_json::Value::Object(
                                outcome.fields.into_iter().collect(),
                            );
                            summarize_value(&obj)
                        } else {
                            summarize_value(&cbor_to_json(&outcome.artifact))
                        };
                        rpt.evidence
                            .push(format!("{}: {}: {}", src.display, pass.name, summary));
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let span = domain_error_span(src, &e);
                        rpt.findings.push(error_finding(
                            &src.display,
                            pass.name,
                            &format!("E.{tool_code}.PASS"),
                            e.to_string(),
                            span,
                        ));
                    }
                }
            }
        }
        for &emit_name in spec.emits {
            match emit_domain(emit_name, view) {
                Ok(bytes) if !bytes.is_empty() => {
                    artifacts_hit += 1;
                    let h = Hash::bytes(&bytes).to_hex();
                    rpt.evidence.push(format!(
                        "{}: emit {emit_name} ({} bytes, {})",
                        src.display,
                        bytes.len(),
                        &h[..12]
                    ));
                }
                Ok(_) => {}
                Err(e) if is_emit_out_of_scope(emit_name, &e) => {}
                Err(e) => {
                    let span = pass_error_span(src, &e);
                    rpt.findings.push(error_finding(
                        &src.display,
                        emit_name,
                        &format!("E.{tool_code}.EMIT"),
                        e.to_string(),
                        span,
                    ));
                }
            }
        }
    }

    *rpt.metrics.entry("checks".to_owned()).or_insert(0) += checks_hit;
    *rpt.metrics.entry("reports".to_owned()).or_insert(0) += reports_hit;
    *rpt.metrics.entry("emits".to_owned()).or_insert(0) += artifacts_hit;
}

fn summarize_value(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut parts = Vec::with_capacity(map.len().min(6));
            for (k, val) in map.iter().take(6) {
                let s = match val {
                    Value::Array(a) => format!("{}={}", k, a.len()),
                    Value::Object(o) => format!("{}={{..{}}}", k, o.len()),
                    other => format!("{k}={other}"),
                };
                parts.push(s);
            }
            parts.join(", ")
        }
        Value::Array(arr) => format!("{} item(s)", arr.len()),
        other => other.to_string(),
    }
}

fn run_standard_domain_tool(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_parse_tool(
    ctx: &Context<'_>,
    srcs: &[Source],
    infos: &[SourceInfo],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    rpt.metrics.insert("tokens".to_owned(), 0);
    rpt.metrics.insert("decls".to_owned(), 0);
    rpt.metrics.insert("invalidTokens".to_owned(), 0);
    rpt.metrics.insert("roundtrips".to_owned(), 0);

    let mut dumps = Vec::new();
    for (idx, s) in srcs.iter().enumerate() {
        let toks = hi_syntax::lex_recover(&s.data, s.hash)
            .map(|(t, _)| t)
            .unwrap_or_default();
        let mut token_list = Vec::new();
        for t in &toks {
            if t.kind == TokenKind::Eof {
                continue;
            }
            let (line, col) = hi_compiler::line_col(&s.data, t.span.lo as usize);
            token_list.push(json!({
                "kind": format!("{:?}", t.kind),
                "text": t.text,
                "line": line,
                "column": col,
            }));
            if t.kind == TokenKind::Invalid {
                *rpt.metrics.entry("invalidTokens".to_owned()).or_insert(0) += 1;
            }
        }

        let file = match hi_syntax::parse(&s.data, s.hash) {
            Ok(f) => f,
            Err(errs) => {
                for e in &errs.0 {
                    let mut msg = e.message.clone();
                    if !e.expected.is_empty() {
                        msg.push_str(&format!(" (expected {})", e.expected.join(", ")));
                    }
                    rpt.findings.push(error_finding(
                        &s.display,
                        "-",
                        "E.PARSE",
                        msg,
                        source_span(&s.display, &s.data, e.span),
                    ));
                }
                continue;
            }
        };

        let formatted = hi_syntax::format(&file);
        let second = match hi_syntax::parse(formatted.as_bytes(), s.hash) {
            Ok(f) => f,
            Err(e) => {
                rpt.findings.push(error_finding(
                    &s.display,
                    "-",
                    "E.PARSE.ROUNDTRIP",
                    e.to_string(),
                    DiagSpan::default(),
                ));
                continue;
            }
        };
        if let Some(diff) = hi_syntax::tree_diff(&file, &second) {
            rpt.findings.push(error_finding(
                &s.display,
                "-",
                "E.PARSE.ROUNDTRIP",
                format!("formatting changed the syntax tree: {diff}"),
                DiagSpan::default(),
            ));
            continue;
        }
        let again = hi_syntax::format(&second);
        if again != formatted {
            rpt.findings.push(error_finding(
                &s.display,
                "-",
                "E.PARSE.ROUNDTRIP",
                "formatting is not idempotent",
                DiagSpan::default(),
            ));
            continue;
        }

        *rpt.metrics.entry("roundtrips".to_owned()).or_insert(0) += 1;
        *rpt.metrics.entry("tokens".to_owned()).or_insert(0) += token_list.len() as i64;
        let decl_count = infos.get(idx).map_or(0, |i| i.decls.len());
        *rpt.metrics.entry("decls".to_owned()).or_insert(0) += decl_count as i64;
        dumps.push(json!({
            "path": s.display,
            "module": infos.get(idx).map(|i| i.module.as_str()).unwrap_or(""),
            "hash": s.hash.to_hex(),
            "tokens": token_list,
            "decls": infos.get(idx).map(|i| &i.decls),
        }));
    }

    let dump_path = ctx.flags.string("dump");
    if !dump_path.is_empty()
        && let Ok(mut bytes) = serde_json::to_vec_pretty(&dumps)
    {
        bytes.push(b'\n');
        if write_file_atomic(Path::new(dump_path), &bytes, 0o644).is_ok() {
            rpt.artifacts.push(DomainArtifact {
                path: dump_path.to_owned(),
                hash: Hash::bytes(&bytes).to_hex(),
            });
        }
    }

    rpt
}

fn run_cert_tool(
    ctx: &Context<'_>,
    spec: &DomainToolSpec,
    srcs: &[Source],
    views: &[(Source, Arc<DomainView>)],
    base_opt: &CompilerOptions,
) -> DomainReport {
    let mut rpt = DomainReport::default();
    rpt.metrics.insert("artifacts".to_owned(), 0);
    rpt.metrics.insert("certificates".to_owned(), 0);
    rpt.metrics.insert("verified".to_owned(), 0);
    rpt.metrics.insert("failed".to_owned(), 0);

    let checkers = all_claim_checkers();
    let mut bundle_sources = Vec::new();

    for s in srcs {
        let mut opt = base_opt.clone();
        opt.emit = "obj".to_owned();
        opt.source_path = Some(s.path.clone());
        match compile(&s.data, &opt) {
            Ok((bytes, _)) => {
                match verify_artifact_with_manifest(&bytes, &VerifyOptions::default(), &checkers) {
                    Ok((manifest, vrep)) => {
                        *rpt.metrics.entry("artifacts".to_owned()).or_insert(0) += 1;
                        *rpt.metrics.entry("certificates".to_owned()).or_insert(0) +=
                            vrep.pass_count as i64;
                        if vrep.valid {
                            *rpt.metrics.entry("verified".to_owned()).or_insert(0) += 1;
                            bundle_sources.push(json!({
                                "path": s.display,
                                "hash": s.hash.to_hex(),
                                "manifest": vrep.manifest_hash.to_hex(),
                                "translation_validation": manifest.translation_validation.to_hex(),
                            }));
                        } else {
                            *rpt.metrics.entry("failed".to_owned()).or_insert(0) +=
                                vrep.failures.len() as i64;
                            for f in vrep.failures {
                                rpt.findings.push(error_finding(
                                    &s.display,
                                    "-",
                                    "E.CERT.VERIFY",
                                    f,
                                    DiagSpan::default(),
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        *rpt.metrics.entry("failed".to_owned()).or_insert(0) += 1;
                        rpt.findings.push(error_finding(
                            &s.display,
                            "-",
                            "E.CERT.MANIFEST",
                            e.to_string(),
                            DiagSpan::default(),
                        ));
                    }
                }
            }
            Err(e) => {
                *rpt.metrics.entry("failed".to_owned()).or_insert(0) += 1;
                rpt.findings.push(error_finding(
                    &s.display,
                    "-",
                    "E.CERT.COMPILE",
                    e.message,
                    DiagSpan::default(),
                ));
            }
        }
    }

    run_domain_tables(spec, views, &mut rpt);

    let stdlib_hash = match hi_core::manifest_hash() {
        Ok(h) => h.to_hex(),
        Err(e) => {
            rpt.findings.push(error_finding(
                "-",
                "-",
                "E.STDLIB",
                e.to_string(),
                DiagSpan::default(),
            ));
            String::new()
        }
    };
    let bundle_path = ctx.flags.string("bundle");
    if !bundle_path.is_empty() && rpt.metrics.get("failed").copied().unwrap_or(0) == 0 {
        let mut bundle = json!({
            "schema": "hilang.certification-bundle",
            "version": 1,
            "toolchain": VERSION,
            "stdlib": stdlib_hash,
            "sources": bundle_sources,
            "target": base_opt.target,
        });
        let raw_for_digest = serde_json::to_vec(&bundle).unwrap_or_default();
        if let Some(obj) = bundle.as_object_mut() {
            obj.insert(
                "digest".to_owned(),
                Value::String(Hash::bytes(&raw_for_digest).to_hex()),
            );
        }
        if let Ok(mut bytes) = serde_json::to_vec_pretty(&bundle) {
            bytes.push(b'\n');
            if let Err(e) = write_file_atomic(Path::new(bundle_path), &bytes, 0o644) {
                rpt.findings.push(error_finding(
                    bundle_path,
                    "-",
                    "E.CERT.BUNDLE",
                    e,
                    DiagSpan::default(),
                ));
            } else {
                rpt.artifacts.push(DomainArtifact {
                    path: bundle_path.to_owned(),
                    hash: Hash::bytes(&bytes).to_hex(),
                });
            }
        }
    }

    rpt
}

fn run_prov_tool(
    ctx: &Context<'_>,
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    rpt.metrics.insert("notes".to_owned(), 0);
    rpt.metrics.insert("materials".to_owned(), 0);
    rpt.metrics.insert("verified".to_owned(), 0);
    rpt.metrics.insert("mismatched".to_owned(), 0);

    let root = if ctx.flags.string("root") == "." {
        ctx.dir.clone()
    } else {
        PathBuf::from(ctx.flags.string("root"))
    };
    let cache = match hi_build::cache_path(&root) {
        Ok(p) => p,
        Err(e) => {
            rpt.findings.push(error_finding(
                "hi.pkg",
                "-",
                "E.PROV.WORKSPACE",
                e.to_string(),
                DiagSpan::default(),
            ));
            return rpt;
        }
    };

    let prov_dir = cache.join("provenance");
    match fs::read_dir(&prov_dir) {
        Err(_) => {
            rpt.findings.push(warn_finding(
                &cache.to_string_lossy(),
                "-",
                "I.PROV.NONE",
                "no provenance notes in cache",
                DiagSpan::default(),
            ));
        }
        Ok(entries) => {
            let mut names: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
                .collect();
            names.sort();

            for path in names {
                let file_name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let Ok(data) = fs::read(&path) else {
                    continue;
                };
                let st: Statement = match serde_json::from_slice(&data) {
                    Ok(s) => s,
                    Err(e) => {
                        *rpt.metrics.entry("mismatched".to_owned()).or_insert(0) += 1;
                        rpt.findings.push(error_finding(
                            &file_name,
                            "-",
                            "E.PROV.DECODE",
                            e.to_string(),
                            DiagSpan::default(),
                        ));
                        continue;
                    }
                };
                *rpt.metrics.entry("notes".to_owned()).or_insert(0) += 1;
                *rpt.metrics.entry("materials".to_owned()).or_insert(0) +=
                    st.predicate.build_definition.resolved_dependencies.len() as i64;
                if let Err(e) = check_statement(&st) {
                    *rpt.metrics.entry("mismatched".to_owned()).or_insert(0) += 1;
                    rpt.findings.push(error_finding(
                        &file_name,
                        "-",
                        "E.PROV.INVALID",
                        e.to_string(),
                        DiagSpan::default(),
                    ));
                    continue;
                }
                for subj in &st.subject {
                    let candidate = root.join(&subj.name);
                    if !candidate.exists() {
                        continue;
                    }
                    match fs::read(&candidate) {
                        Ok(bytes) => {
                            let got = Hash::bytes(&bytes).to_hex();
                            if subj.digest.get(DIGEST_ALGORITHM).map(String::as_str) == Some(got.as_str()) {
                                *rpt.metrics.entry("verified".to_owned()).or_insert(0) += 1;
                            } else {
                                *rpt.metrics.entry("mismatched".to_owned()).or_insert(0) += 1;
                                rpt.findings.push(error_finding(
                                    &subj.name,
                                    "-",
                                    "E.PROV.MISMATCH",
                                    "workspace file differs from the attested output",
                                    DiagSpan::default(),
                                ));
                            }
                        }
                        Err(e) => {
                            *rpt.metrics.entry("mismatched".to_owned()).or_insert(0) += 1;
                            rpt.findings.push(error_finding(
                                &subj.name,
                                "-",
                                "E.PROV.IO",
                                e.to_string(),
                                DiagSpan::default(),
                            ));
                        }
                    }
                }
                rpt.evidence.push(file_name);
            }
        }
    }

    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_math_tool(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    let mods = match hi_core::std_modules() {
        Ok(m) => m,
        Err(e) => {
            rpt.findings.push(error_finding(
                "-",
                "-",
                "E.MATH.STDLIB",
                e.to_string(),
                DiagSpan::default(),
            ));
            return rpt;
        }
    };
    let manifest = match hi_core::manifest_hash() {
        Ok(h) => h,
        Err(e) => {
            rpt.findings.push(error_finding(
                "-",
                "-",
                "E.MATH.MANIFEST",
                e.to_string(),
                DiagSpan::default(),
            ));
            return rpt;
        }
    };
    let mut seen = BTreeSet::new();
    let mut total_decls = 0i64;
    let mut total_laws = 0i64;

    for m in &mods {
        for d in &m.decls {
            total_decls += 1;
            let is_law = d.kind == "theorem" || d.kind == "lemma";
            if is_law {
                total_laws += 1;
            }
            if d.name.is_empty() || d.kind.is_empty() || d.signature.is_empty() {
                rpt.findings.push(error_finding(
                    &m.path,
                    &d.name,
                    "E.MATH.FIELD",
                    "standard-library declaration has an empty field",
                    DiagSpan::default(),
                ));
            }
            let fq = format!("{}::{}", m.path, d.name);
            if !seen.insert(fq) {
                rpt.findings.push(error_finding(
                    &m.path,
                    &d.name,
                    "E.MATH.DUPLICATE",
                    "duplicate standard-library declaration",
                    DiagSpan::default(),
                ));
            }
        }
    }

    rpt.metrics.insert("stdlibModules".to_owned(), mods.len() as i64);
    rpt.metrics.insert("stdlibDecls".to_owned(), total_decls);
    rpt.metrics.insert("stdlibLaws".to_owned(), total_laws);
    rpt.evidence
        .push(format!("stdlib manifest {}", &manifest.to_hex()[..16]));

    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_ftqc_tool(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    let mut qubits = 0i64;

    for (src, view) in views {
        for d in &view.data.decls {
            for b in &d.params {
                let Some(ty) = &b.ty else {
                    continue;
                };
                if !ty.to_string().contains("Qubit") {
                    continue;
                }
                qubits += 1;
                if b.mult != Mult::Linear {
                    rpt.findings.push(error_finding(
                        &src.display,
                        &d.name,
                        "E.FTQC.QTT",
                        format!("qubit parameter {} is not linear", b.name),
                        source_span(&src.display, &src.data, d.span),
                    ));
                }
            }
        }
    }

    rpt.metrics.insert("qubits".to_owned(), qubits);
    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_distributed_tool(
    ctx: &mut Context<'_>,
    spec: &DomainToolSpec,
    srcs: &[Source],
    views: &[(Source, Arc<DomainView>)],
    base_opt: &CompilerOptions,
) -> DomainReport {
    let mut targets = ctx.flags.strings("cross");
    if targets.is_empty() {
        targets.push(base_opt.target.clone());
    }

    let mut rpt = DomainReport::default();
    rpt.metrics.insert("targets".to_owned(), targets.len() as i64);
    rpt.metrics.insert("verified".to_owned(), 0);
    rpt.metrics.insert("failed".to_owned(), 0);

    for s in srcs {
        for tr in &targets {
            let mut opt = base_opt.clone();
            opt.emit = "obj".to_owned();
            opt.source_path = Some(s.path.clone());
            if let Some((triple, cpu)) = tr.split_once(':') {
                opt.target = triple.to_owned();
                opt.target_cpu = cpu.to_owned();
            } else {
                opt.target = tr.clone();
            }
            match compile(&s.data, &opt) {
                Ok((bytes, rep)) => {
                    for d in rep.diagnostics {
                        ctx.diag(d);
                    }
                    *rpt.metrics.entry("verified".to_owned()).or_insert(0) += 1;
                    let h = Hash::bytes(&bytes).to_hex();
                    rpt.evidence.push(format!("{}@{tr}={}", s.display, &h[..12]));
                }
                Err(err) => {
                    for d in err.diagnostics {
                        ctx.diag(d);
                    }
                    *rpt.metrics.entry("failed".to_owned()).or_insert(0) += 1;
                    rpt.findings.push(error_finding(
                        &s.display,
                        tr,
                        "E.DISTRIBUTED.VERIFY",
                        err.message,
                        DiagSpan::default(),
                    ));
                }
            }
        }
    }

    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_repo_tool(
    spec: &DomainToolSpec,
    infos: &[SourceInfo],
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();

    let mut graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut mod_path: BTreeMap<String, String> = BTreeMap::new();
    let mut edge_span: BTreeMap<(String, String), DiagSpan> = BTreeMap::new();
    let mut total_imports = 0i64;
    let mut total_lemmas = 0i64;

    for info in infos {
        let m = if !info.module.is_empty() {
            info.module.clone()
        } else {
            Path::new(&info.path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| info.path.clone())
        };
        mod_path.entry(m.clone()).or_insert_with(|| info.path.clone());
        let edges = graph.entry(m.clone()).or_default();

        for d in &info.decls {
            if d.kind == "theorem" || d.kind == "lemma" {
                total_lemmas += 1;
            }
            if d.kind == "import" && !d.path.is_empty() {
                total_imports += 1;
                edges.push(d.path.clone());
                edge_span
                    .entry((m.clone(), d.path.clone()))
                    .or_insert_with(|| d.span.clone());
            }
        }
        edges.sort();
        edges.dedup();
    }

    // Deterministic DFS import-cycle detection across all loaded modules.
    let mut state: BTreeMap<String, u8> = BTreeMap::new(); // 0=unvisited, 1=visiting, 2=done
    let mut stack: Vec<String> = Vec::new();
    let mut seen_cycles: BTreeSet<Vec<String>> = BTreeSet::new();

    fn dfs_cycles(
        node: &str,
        graph: &BTreeMap<String, Vec<String>>,
        state: &mut BTreeMap<String, u8>,
        stack: &mut Vec<String>,
        seen_cycles: &mut BTreeSet<Vec<String>>,
    ) {
        state.insert(node.to_owned(), 1);
        stack.push(node.to_owned());
        if let Some(neighbors) = graph.get(node) {
            for next in neighbors {
                match state.get(next.as_str()).copied().unwrap_or(0) {
                    1 => {
                        if let Some(pos) = stack.iter().position(|n| n == next) {
                            let cycle_nodes = &stack[pos..];
                            // Canonicalize cycle rotation by lexicographically smallest module.
                            if let Some((min_idx, _)) =
                                cycle_nodes.iter().enumerate().min_by(|a, b| a.1.cmp(b.1))
                            {
                                let mut rotated = Vec::with_capacity(cycle_nodes.len());
                                rotated.extend_from_slice(&cycle_nodes[min_idx..]);
                                rotated.extend_from_slice(&cycle_nodes[..min_idx]);
                                seen_cycles.insert(rotated);
                            }
                        }
                    }
                    0 if graph.contains_key(next.as_str()) => {
                        dfs_cycles(next, graph, state, stack, seen_cycles);
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(node.to_owned(), 2);
    }

    let modules: Vec<String> = graph.keys().cloned().collect();
    for m in &modules {
        if state.get(m.as_str()).copied().unwrap_or(0) == 0 {
            dfs_cycles(m, &graph, &mut state, &mut stack, &mut seen_cycles);
        }
    }

    for cycle in &seen_cycles {
        let mut display_chain = cycle.clone();
        if let Some(first) = cycle.first() {
            display_chain.push(first.clone());
        }
        let start = &display_chain[0];
        let next = display_chain.get(1).map_or(start.as_str(), String::as_str);
        let path = mod_path
            .get(start.as_str())
            .cloned()
            .unwrap_or_else(|| "-".to_owned());
        let span = edge_span
            .get(&(start.clone(), next.to_owned()))
            .cloned()
            .unwrap_or_else(|| DiagSpan {
                file: path.clone(),
                ..DiagSpan::default()
            });
        rpt.findings.push(error_finding(
            &path,
            start,
            "E.REPO.CYCLE",
            format!("import cycle: {}", display_chain.join(" -> ")),
            span,
        ));
    }

    rpt.metrics.insert("modules".to_owned(), graph.len() as i64);
    rpt.metrics.insert("imports".to_owned(), total_imports);
    rpt.metrics
        .insert("cycles".to_owned(), seen_cycles.len() as i64);
    rpt.metrics.insert("lemmas".to_owned(), total_lemmas);

    run_domain_tables(spec, views, &mut rpt);
    rpt
}

fn run_grad_tool(
    spec: &DomainToolSpec,
    views: &[(Source, Arc<DomainView>)],
) -> DomainReport {
    let mut rpt = DomainReport::default();
    let mut graded = 0i64;
    let mut unbounded = 0i64;
    let mut aara_bounded = 0i64;

    for (src, view) in views {
        for d in &view.data.decls {
            if d.kind != "fn" || d.name.contains("::") {
                continue;
            }
            let span = source_span(&src.display, &src.data, d.span);
            let has_resource_contract = d
                .contracts
                .iter()
                .any(|c| matches!(c.kind.as_str(), "stack" | "allocation" | "grade"));

            if !d.grade.is_default() {
                if d.grade.op == GradeOp::Inf {
                    unbounded += 1;
                    rpt.findings.push(warn_finding(
                        &src.display,
                        &d.name,
                        "W.GRAD.UNBOUNDED",
                        format!("function {} has unbounded grade [{}]", d.name, d.grade),
                        span,
                    ));
                } else {
                    graded += 1;
                    rpt.evidence
                        .push(format!("{}: {} grade [{}]", src.display, d.name, d.grade));
                }
            } else if has_resource_contract {
                graded += 1;
                let summary: Vec<String> = d
                    .contracts
                    .iter()
                    .filter(|c| matches!(c.kind.as_str(), "stack" | "allocation" | "grade"))
                    .map(|c| {
                        if c.text.is_empty() {
                            c.kind.clone()
                        } else {
                            format!("{}: {}", c.kind, c.text)
                        }
                    })
                    .collect();
                rpt.evidence.push(format!(
                    "{}: {} resource contracts ({})",
                    src.display,
                    d.name,
                    summary.join("; ")
                ));
            } else if d.is_partial() {
                unbounded += 1;
                rpt.findings.push(warn_finding(
                    &src.display,
                    &d.name,
                    "W.GRAD.UNBOUNDED",
                    format!("partial function {} has no finite grade bound", d.name),
                    span,
                ));
            }
        }
    }

    let mut aara_findings: Vec<DomainFinding> = Vec::new();
    let mut aara_hook = |src: &Source, view: &Arc<DomainView>, pass_name: &str, outcome: &DomainOutcome| {
        if pass_name != "aara-infer" {
            return;
        }
        for (fn_name, val) in &outcome.fields {
            match val {
                Value::Array(_) => {
                    aara_bounded += 1;
                }
                Value::String(reason) if reason.starts_with("no bound:") => {
                    unbounded += 1;
                    let span = view
                        .decl(fn_name)
                        .map(|d| source_span(&src.display, &src.data, d.span))
                        .unwrap_or_else(|| DiagSpan {
                            file: src.display.clone(),
                            ..DiagSpan::default()
                        });
                    aara_findings.push(warn_finding(
                        &src.display,
                        fn_name,
                        "W.GRAD.UNBOUNDED",
                        format!("AARA inferred {reason} for {fn_name}"),
                        span,
                    ));
                }
                _ => {}
            }
        }
    };

    run_domain_tables_with_hook(spec, views, &mut rpt, Some(&mut aara_hook));
    rpt.findings.extend(aara_findings);
    rpt.metrics.insert("graded".to_owned(), graded);
    rpt.metrics.insert("unbounded".to_owned(), unbounded);
    rpt.metrics.insert("aaraBounded".to_owned(), aara_bounded);
    rpt
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::Arc;

    use hi_compiler::{Options as CompilerOptions, Program as CompilerProgram};
    use hi_domains::DomainView;
    use hi_domains::domains::all_domain_tables;
    use hi_domains::{is_domain_emit, table_short_key, tables_for_keys};
    use hi_hash::Hash;

    use super::{DOMAIN_SPECS, DomainReport, DomainToolSpec, run_domain_tables};
    use crate::sources::Source;

    #[test]
    fn domain_specs_cover_all_53_tables_with_no_stale_paths() {
        let all_tables = all_domain_tables();
        assert_eq!(all_tables.len(), 53, "expected 53 registered domain tables");
        let valid_keys: BTreeSet<&str> = all_tables.iter().map(|t| table_short_key(t)).collect();
        assert_eq!(valid_keys.len(), 53);

        let mut covered: BTreeSet<&str> = BTreeSet::new();
        let mut names: BTreeSet<&str> = BTreeSet::new();
        for spec in DOMAIN_SPECS {
            assert!(names.insert(spec.name), "duplicate tool {}", spec.name);
            assert!(!spec.tables.is_empty(), "{} has no tables", spec.name);
            for &key in spec.tables {
                assert!(
                    !key.contains("internal/") && !key.contains('/'),
                    "{} contains stale path key {key:?}",
                    spec.name
                );
                assert!(
                    valid_keys.contains(key),
                    "{} references unknown table key {key:?}",
                    spec.name
                );
                covered.insert(key);
            }
            let resolved = tables_for_keys(spec.tables);
            assert_eq!(
                resolved.len(),
                spec.tables.len(),
                "{} had duplicate or unresolved table keys {:?}",
                spec.name,
                spec.tables
            );
            for &emit in spec.emits {
                assert!(
                    is_domain_emit(emit),
                    "{} references unknown emit {emit:?}",
                    spec.name
                );
            }
        }
        assert_eq!(DOMAIN_SPECS.len(), 44);
        let missing: Vec<&str> = valid_keys.difference(&covered).copied().collect();
        assert!(
            missing.is_empty(),
            "DOMAIN_SPECS missing tables: {missing:?}"
        );
    }

    #[test]
    fn emit_domain_errors_are_recorded_not_swallowed() {
        let code = b"module m where\n  total fn main : Int = 0\n";
        let opts = CompilerOptions {
            solver: "kernel".to_owned(),
            ..CompilerOptions::default()
        };
        let (prog, _) = CompilerProgram::frontend(code, &opts).expect("frontend");
        let view = Arc::new(DomainView::load(Arc::new(prog.core_data().clone())));
        let src = Source {
            path: PathBuf::from("m.hi"),
            display: "m.hi".to_owned(),
            data: code.to_vec(),
            hash: Hash::bytes(code),
        };
        let bad_spec = DomainToolSpec {
            name: "hizk",
            summary: "test",
            tables: &["zk"],
            emits: &["nonexistent-domain-emit"],
        };
        let mut rpt = DomainReport::default();
        run_domain_tables(&bad_spec, &[(src, view)], &mut rpt);
        assert!(
            rpt.findings
                .iter()
                .any(|f| f.code == "E.ZK.EMIT" && f.severity == "error"),
            "expected E.ZK.EMIT error finding, got: {:?}",
            rpt.findings
        );
    }
}
