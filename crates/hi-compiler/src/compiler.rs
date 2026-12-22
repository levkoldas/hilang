//! Unified end-to-end deterministic HILANG compilation pipeline:
//!
//! `source -> hi-syntax -> hi-core -> hi-kernel -> hi-solver -> hi-domains -> hi-mir/hi-encode -> hi-cert -> hi-manifest -> hi-codegen`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use hi_base::{Diagnostic, IrKind, Module};
use hi_cert::CheckerMap;
use hi_codegen::{ForeignInput, Unit};
use hi_core::{Options as CoreOptions, StageError};
use hi_domains::DomainView;
use hi_encode::EncodedObject;
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::ModuleData;
use hi_manifest::{Entry, MANIFEST_VERSION, Manifest, Validation, encode_manifest, pack_validation};
use hi_mir::{
    Interpretation, Module as MirModule, Options as MirOptions, Profiling, Report as MirReport,
    ResourceBudget, Target,
};
use hi_query::{Engine, Store};
use parking_lot::Mutex;

use crate::diag::{CompileError, Locator, diagnostic_to_json, fact, info_diag};
use crate::lower::{
    arena_for, check_entry_for_target, collect_semantic_metadata, lower_constants,
    lower_effects_for,
};
use crate::options::{
    Config, Options, PkgRoot, VERSION, check_workspace_file, discover_workspace,
    effective_core_solver, has_module_resolver, resolve_module,
};
use crate::passes::{
    MidEndRun, PassSummary, aggregate_certificates, backend_certificates, build_explain,
    build_strategy, hash_string_list, machine_validation, run_midend,
};
use crate::separate::{link_separate, mark_separate};
use crate::solvers::cross_check;

/// Re-exports all backend & machine-code translation-validation claim checkers
/// for `hi_manifest::verify_artifact`.
#[must_use]
pub fn all_claim_checkers() -> CheckerMap {
    hi_encode::all_claim_checkers()
}

/// Structured summary of one compilation (front-end or end-to-end).
#[derive(Debug, Clone, Default)]
pub struct Report {
    pub obligations: usize,
    pub proofs_erased: usize,
    pub passes: PassSummary,
    pub diagnostics: Vec<Diagnostic>,
    pub queries_computed: usize,
    pub egraphs_reused: usize,
    pub backend_report: Option<MirReport>,
    pub manifest: Option<Manifest>,
    pub compile_ms: u64,
    pub text_bytes: usize,
    pub output_bytes: usize,
    pub solvers_used: Vec<String>,
    pub explain_trace: Option<String>,
}

/// A source compiled through the front end (parsed, elaborated, and admitted by
/// `hi-kernel`), reusable across multiple target/emit/opt back-end compilations.
pub struct Program {
    front: Config,
    source_path: Option<PathBuf>,
    source: Hash,
    loc: Locator,
    surface_hash: Hash,
    seal: Hash,
    core_module: Module,
    core_data: ModuleData,
    semantics: CborValue,
    core_diagnostics: Vec<Diagnostic>,
    obligations: usize,
    proofs_erased: usize,
    state: Mutex<ProgramState>,
}

type SolverCheckResult = Result<(Vec<Diagnostic>, Vec<String>), CompileError>;

#[derive(Default)]
struct ProgramState {
    effects: Option<Result<(), String>>,
    entry: BTreeMap<Target, Result<(), String>>,
    solver: Option<SolverCheckResult>,
    mids: BTreeMap<u8, Result<MidEndRun, CompileError>>,
}

impl Program {
    /// Runs the front end (`hi-syntax` -> `hi-core` -> `hi-kernel`) on `src`.
    pub fn frontend(src: &[u8], opts: &Options) -> Result<(Self, Report), CompileError> {
        let started = Instant::now();
        let cfg = Config::from_options(opts)?;
        let (prog, mut rep) = frontend_with_config(src, cfg, opts)?;
        rep.compile_ms = started.elapsed().as_millis() as u64;
        Ok((prog, rep))
    }

    /// Runs the front end on `src` using explicit workspace package roots
    /// (bypassing automatic `hi.pkg`/`hi.lock` workspace discovery).
    pub fn frontend_with_packages(
        src: &[u8],
        opts: &Options,
        packages: BTreeMap<String, PkgRoot>,
    ) -> Result<(Self, Report), CompileError> {
        let started = Instant::now();
        let cfg = Config::from_options_with_packages(opts, Some(packages))?;
        let (prog, mut rep) = frontend_with_config(src, cfg, opts)?;
        rep.compile_ms = started.elapsed().as_millis() as u64;
        Ok((prog, rep))
    }

    /// Runs the mid-end, solver cross-check, native/LLVM/domain backend,
    /// certificate sealing, manifest packing, and artifact emission for `self`.
    pub fn backend(&self, opts: &Options) -> Result<(Vec<u8>, Report), CompileError> {
        let started = Instant::now();
        let cfg = Config::from_options_with_packages(opts, Some(self.front.packages.clone()))?;
        if opts.source_path != self.source_path || !cfg.same_frontend(&self.front) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                "the options' front-end settings are not the program's",
            ));
        }
        let (out, mut rep) = self.backend_with_config(&cfg, opts)?;
        rep.compile_ms = started.elapsed().as_millis() as u64;
        Ok((out, rep))
    }

    /// Returns the kernel-admitted CORE [`ModuleData`].
    #[must_use]
    pub fn core_data(&self) -> &ModuleData {
        &self.core_data
    }

    /// Returns the content-addressed CORE [`Module`].
    #[must_use]
    pub fn core_module(&self) -> &Module {
        &self.core_module
    }

    fn backend_with_config(
        &self,
        cfg: &Config,
        opts: &Options,
    ) -> Result<(Vec<u8>, Report), CompileError> {
        let mut rep = Report {
            obligations: self.obligations,
            proofs_erased: self.proofs_erased,
            ..Report::default()
        };

        let native_artifact = cfg.is_native_artifact();

        // 1. Acquire per-program cache state for shared front-end / mid-end checks.
        let (solver_diags, solvers_used, run) = {
            let mut st = self.state.lock();

            if native_artifact {
                let eff_res = st.effects.get_or_insert_with(|| {
                    lower_effects_for(&self.core_data)
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                });
                if let Err(msg) = eff_res {
                    let code = if msg.to_ascii_lowercase().contains("unhandled") {
                        "E.UNHANDLED"
                    } else {
                        "E.EFFECTS"
                    };
                    return Err(CompileError::simple(code, msg.clone()));
                }

                if !cfg.library {
                    let entry_res = st
                        .entry
                        .entry(cfg.target_arch)
                        .or_insert_with(|| check_entry_for_target(&self.core_data, cfg.target_arch));
                    if let Err(msg) = entry_res {
                        return Err(CompileError::simple("E.ENTRY", msg.clone()));
                    }
                }
            }

            let solver_res = st
                .solver
                .get_or_insert_with(|| {
                    cross_check(&self.front.solver, self.front.strict, &self.core_data)
                })
                .clone();
            let (s_diags, s_used) = solver_res?;

            let mid_res = st
                .mids
                .entry(cfg.opt)
                .or_insert_with(|| run_midend(&self.core_module, cfg.opt, &self.loc))
                .clone();
            let mid_run = mid_res?;

            (s_diags, s_used, mid_run)
        };

        rep.diagnostics.extend(solver_diags);
        rep.diagnostics.extend(self.core_diagnostics.iter().cloned());
        rep.solvers_used = solvers_used;

        // 2. Content-addressed store & query engine.
        let store = Store::new(cfg.cache_dir.clone())
            .map_err(|e| CompileError::simple("E.CACHE", e.to_string()))?;
        let store_arc = Arc::new(store);
        let engine = Engine::new(Arc::clone(&store_arc));

        // 3. Certificate chain: mid-end entries + optional LLM strategy + backend entries.
        let mut entries = run.entries.clone();

        let strategy = if cfg.llm_strategy {
            let basis = hi_manifest::chain_digest(&entries)
                .map_err(|e| CompileError::simple("E.VALIDATION", e.to_string()))?;
            let bundle = build_strategy(cfg, self.source, basis)?;
            entries.push(Entry {
                pass: "llm-strategy".to_owned(),
                status: String::new(),
                reason: String::new(),
                relation: "validates".to_owned(),
                before: run.module.hash,
                after: run.module.hash,
                artifact: Hash::ZERO,
                hash: bundle.certificate.hash(),
                certificate: bundle.certificate.clone(),
            });
            Some(bundle)
        } else {
            None
        };

        // 4. Native / LLVM backend compilation and backend certificate sealing.
        let native = if native_artifact {
            let mut n = emit_native(cfg, &run.module, &engine)?;
            rep.queries_computed = engine.computed() as usize;
            rep.egraphs_reused = n.report.egraphs_reused;
            let bundle = backend_certificates(&run.plan, Some(&n.report), "", &store_arc)?;
            n.certificates = bundle.entries;
            n.validation = bundle.refls;
            n.payloads = bundle.payloads;
            Some(n)
        } else {
            None
        };

        let (backend_entries, backend_refls, backend_payloads) = if let Some(n) = &native {
            (
                n.certificates.clone(),
                n.validation.clone(),
                n.payloads.clone(),
            )
        } else {
            let reason = format!(
                "the native backend does not run for --backend={} --emit={}",
                cfg.backend, cfg.emit
            );
            let bundle = backend_certificates(&run.plan, None, &reason, &store_arc)?;
            (bundle.entries, bundle.refls, bundle.payloads)
        };

        entries.extend(backend_entries);
        rep.passes = PassSummary::from_entries(&entries);

        // 5. Enforce `--strict` policy.
        if cfg.strict {
            if rep.passes.unverified > 0 {
                let which: Vec<String> = entries
                    .iter()
                    .filter(|e| e.status == "unverified")
                    .map(|e| format!("{}: {}", e.pass, e.reason))
                    .collect();
                return Err(CompileError::simple(
                    "E.STRICT",
                    format!(
                        "strict mode forbids unverified passes ({} unverified: {})",
                        rep.passes.unverified,
                        which.join("; ")
                    ),
                ));
            }
            let refused = run.refused_changes
                + native
                    .as_ref()
                    .map_or(0, |n| n.report.changes_refused);
            if refused > 0 {
                return Err(CompileError::simple(
                    "E.STRICT",
                    format!(
                        "strict mode forbids refused optimization changes ({refused} refused, {} in domain passes)",
                        run.refused_changes
                    ),
                ));
            }
            if let Some(n) = &native {
                let (status, complete) = machine_validation(cfg, &n.report);
                if !complete {
                    return Err(CompileError::simple(
                        "E.STRICT",
                        format!(
                            "strict mode forbids machine code not proved equal to its MIR: {status}"
                        ),
                    ));
                }
            }
        }

        // 6. Aggregate & seal the pipeline certificate chain + pack validation evidence.
        let validation_chain = aggregate_certificates(
            self.source,
            run.start,
            run.module.hash,
            &cfg.target,
            &store_arc,
            &entries,
        )?;

        let packed_evidence = pack_validation(&Validation {
            start: run.start,
            entries,
            backend: backend_refls,
            payloads: backend_payloads,
            modules: run.modules.clone(),
            core: self.core_module.data.clone(),
        })
        .map_err(|e| CompileError::simple("E.VALIDATION", e.to_string()))?;

        // 7. Build canonical Manifest.
        let config_hash = cfg.digest();
        let pass_order = hash_string_list(&run.ran_names);

        let mut grades: BTreeMap<String, CborValue> = BTreeMap::new();
        grades.insert("cost_bound".into(), CborValue::Uint(0));
        grades.insert("stack_bound".into(), CborValue::Uint(0));
        grades.insert("footprint_bound".into(), CborValue::Uint(0));
        grades.insert("energy_bound".into(), CborValue::Uint(0));
        grades.insert("bandwidth_bound".into(), CborValue::Uint(0));
        grades.insert("latency_bound".into(), CborValue::Uint(0));
        grades.insert("reliability_bound".into(), CborValue::Uint(0));
        grades.insert("size_bound".into(), CborValue::Uint(0));
        grades.insert("zero_copy".into(), CborValue::Bool(true));
        grades.insert("safety_checks".into(), CborValue::Uint(0));
        grades.insert("no_gc_rc".into(), CborValue::Bool(true));

        let mut extra: BTreeMap<String, CborValue> = BTreeMap::new();
        extra.insert("semantics".into(), self.semantics.clone());

        let mut machine_val: Option<String> = None;
        let mut backend_report_map: Option<BTreeMap<String, CborValue>> = None;

        if let Some(n) = &native {
            let (mv, _) = machine_validation(cfg, &n.report);
            machine_val = Some(mv);

            let br = &n.report;
            let text_len = n.text_size();
            rep.text_bytes = text_len;

            grades.insert("cost_bound".into(), CborValue::Uint(br.instructions_out as u64));
            grades.insert("stack_bound".into(), CborValue::Uint(br.stack_bytes as u64));
            grades.insert(
                "footprint_bound".into(),
                CborValue::Uint((br.stack_bytes + br.spills * 8) as u64),
            );
            grades.insert("energy_bound".into(), CborValue::Uint(br.instructions_out as u64));
            grades.insert("bandwidth_bound".into(), CborValue::Uint((br.spills * 8) as u64));
            grades.insert("latency_bound".into(), CborValue::Uint(br.instructions_out as u64));
            grades.insert("size_bound".into(), CborValue::Uint(text_len as u64));
            grades.insert("zero_copy".into(), CborValue::Bool(br.spills == 0));

            extra.insert("closures".into(), CborValue::Uint(n.closures as u64));
            backend_report_map = Some(mir_report_to_cbor(br));

            let decoded_names: Vec<&str> = br
                .machine_decoded
                .iter()
                .map(|g| g.function.as_str())
                .collect();
            rep.diagnostics.push(info_diag(
                "I.BACKEND",
                "custom semantic backend",
                vec![
                    fact("target", n.target.as_str()),
                    fact("instructions", br.instructions_out.to_string()),
                    fact("constants_folded", br.constants_folded.to_string()),
                    fact("branches_folded", br.branches_folded.to_string()),
                    fact("registers", br.registers_used.to_string()),
                    fact("spills", br.spills.to_string()),
                    fact("stack_bytes", br.stack_bytes.to_string()),
                    fact("blocks_reordered", br.blocks_reordered.to_string()),
                    fact("evidence_slots", br.evidence_slots.to_string()),
                    fact("functions_inlined", br.functions_inlined.to_string()),
                    fact("tail_calls_eliminated", br.tail_calls_eliminated.to_string()),
                    fact(
                        "loop_invariants_hoisted",
                        br.loop_invariants_hoisted.to_string(),
                    ),
                    fact("loops_created", br.loops_created.to_string()),
                    fact("moves_coalesced", br.moves_coalesced.to_string()),
                    fact("superopt_rewrites", br.superopt_rewrites.to_string()),
                    fact("validation", &br.validation_hash),
                    fact("machine_proved", br.machine_proved.join(",")),
                    fact("machine_decoded", decoded_names.join(",")),
                ],
            ));
            if cfg.profile_generate || cfg.profile_counts.is_some() {
                rep.diagnostics.push(info_diag(
                    "I.PROFILE",
                    "profile-guided compilation",
                    vec![
                        fact("counters", br.profile_counters.to_string()),
                        fact("cold_blocks", br.profile_cold_blocks.to_string()),
                        fact("hot_blocks", br.profile_hot_blocks.to_string()),
                    ],
                ));
            }
        }

        let pass_diag_cbor: Vec<CborValue> = run
            .diagnostics
            .iter()
            .map(|d| CborValue::Text(diagnostic_to_json(d)))
            .collect();

        extra.insert(
            "pass_diag_count".into(),
            CborValue::Uint(pass_diag_cbor.len() as u64),
        );
        extra.insert(
            "certificate_count".into(),
            CborValue::Uint(validation_chain.refl.solver_certificates.len() as u64),
        );
        if !cfg.image.is_empty() {
            extra.insert("image_format".into(), CborValue::Text(cfg.image.clone()));
        }

        let (strategy_name, strategy_cert_hash) = match &strategy {
            Some(s) => (s.name.clone(), s.certificate.hash()),
            None => (cfg.backend.clone(), Hash::ZERO),
        };

        let manifest = Manifest {
            version: MANIFEST_VERSION,
            source: self.source,
            config: config_hash,
            surf: self.surface_hash,
            core: self.core_module.hash,
            interface: self.seal,
            final_hash: run.module.hash,
            target: cfg.target.clone(),
            target_cpu: cfg.cpu.to_string(),
            emit: cfg.emit.clone(),
            opt: u64::from(cfg.opt),
            solver: cfg.solver.clone(),
            freestanding: cfg.freestanding,
            image: !cfg.image.is_empty(),
            pass_count: rep.passes.total() as u64,
            pass_transformed: rep.passes.transformed as u64,
            pass_checked: rep.passes.checked as u64,
            pass_domain: rep.passes.domain as u64,
            pass_declined: rep.passes.declined as u64,
            pass_unverified: rep.passes.unverified as u64,
            pass_order,
            certificate_chain: validation_chain.chain,
            certificates: validation_chain.refl.solver_certificates.clone(),
            pass_diagnostics: pass_diag_cbor,
            domain_reports: run.domain_reports.clone(),
            translation_validation: validation_chain.digest,
            validation: packed_evidence,
            obligations: rep.obligations as u64,
            proofs_erased: rep.proofs_erased as u64,
            strategy: strategy_name,
            strategy_certificate: strategy_cert_hash,
            backend: cfg.backend.clone(),
            machine_validation: machine_val,
            grades,
            provenance: opts.provenance.clone(),
            backend_report: backend_report_map,
            extra,
        };

        let manifest_bytes = encode_manifest(&manifest);
        let manifest_hash = Hash::bytes(&manifest_bytes);

        // 8. Emit target artifact.
        let out = emit_artifact(cfg, &run.module, native.as_ref(), &manifest_bytes, &self.loc)?;
        rep.output_bytes = out.len();
        rep.backend_report = native.map(|n| n.report);
        rep.manifest = Some(manifest);

        if let Some(s) = &strategy {
            rep.diagnostics.push(info_diag(
                "I.LLM_STRATEGY",
                "kernel-validated strategy proposal admitted",
                vec![
                    fact("strategy", &s.name),
                    fact("proposal", s.proposal.hash.to_hex()),
                    fact("certificate", s.certificate.hash().to_hex()),
                ],
            ));
        }

        if cfg.explain {
            let (diag, trace) = build_explain(
                cfg,
                self.surface_hash,
                self.core_module.hash,
                &run,
                rep.passes,
                self.source,
                rep.obligations,
                rep.proofs_erased,
                config_hash,
                validation_chain.chain,
                validation_chain.digest,
                manifest_hash,
                out.len(),
            );
            rep.diagnostics.push(diag);
            rep.explain_trace = Some(trace);
        }

        Ok((out, rep))
    }
}

/// Compiles `src` end-to-end according to `opts` (`Program::frontend` followed
/// by `Program::backend`).
pub fn compile(src: &[u8], opts: &Options) -> Result<(Vec<u8>, Report), CompileError> {
    let started = Instant::now();
    let cfg = Config::from_options(opts)?;
    let (prog, _) = frontend_with_config(src, cfg.clone(), opts)?;
    let (out, mut rep) = prog.backend_with_config(&cfg, opts)?;
    rep.compile_ms = started.elapsed().as_millis() as u64;
    Ok((out, rep))
}

/// Compiles `src` end-to-end using explicit workspace package roots
/// (bypassing automatic `hi.pkg`/`hi.lock` workspace discovery).
pub fn compile_with_packages(
    src: &[u8],
    opts: &Options,
    packages: BTreeMap<String, PkgRoot>,
) -> Result<(Vec<u8>, Report), CompileError> {
    let started = Instant::now();
    let cfg = Config::from_options_with_packages(opts, Some(packages))?;
    let (prog, _) = frontend_with_config(src, cfg.clone(), opts)?;
    let (out, mut rep) = prog.backend_with_config(&cfg, opts)?;
    rep.compile_ms = started.elapsed().as_millis() as u64;
    Ok((out, rep))
}

/// Checks `src` through the front-end and mid-end passes, lowers to MIR, and
/// executes its entry function under `hi_mir::interpret` for up to `fuel` steps.
pub fn interpret(
    src: &[u8],
    opts: &Options,
    args: &[u64],
    fuel: usize,
) -> Result<(Interpretation, Report), CompileError> {
    let cfg = Config::from_options(opts)?;
    interpret_with_config(src, cfg, opts, args, fuel)
}

/// Like [`interpret`], using explicit workspace package roots.
pub fn interpret_with_packages(
    src: &[u8],
    opts: &Options,
    packages: BTreeMap<String, PkgRoot>,
    args: &[u64],
    fuel: usize,
) -> Result<(Interpretation, Report), CompileError> {
    let cfg = Config::from_options_with_packages(opts, Some(packages))?;
    interpret_with_config(src, cfg, opts, args, fuel)
}

fn interpret_with_config(
    src: &[u8],
    cfg: Config,
    opts: &Options,
    args: &[u64],
    fuel: usize,
) -> Result<(Interpretation, Report), CompileError> {
    let started = Instant::now();
    let (prog, mut rep) = frontend_with_config(src, cfg.clone(), opts)?;

    let run = run_midend(&prog.core_module, cfg.opt, &prog.loc)?;
    rep.diagnostics.extend(run.diagnostics.iter().cloned());

    let md = hi_kernel::decode_module_data(&run.module.data)
        .map_err(|e| CompileError::simple("E.CORE", e.to_string()))?;
    let md = hi_core::erase_capabilities(md);
    if let Err(e) = lower_effects_for(&md) {
        let msg = e.to_string();
        let code = if msg.to_ascii_lowercase().contains("unhandled") {
            "E.UNHANDLED"
        } else {
            "E.EFFECTS"
        };
        return Err(CompileError::simple(code, msg));
    }
    if let Err(msg) = check_entry_for_target(&md, cfg.target_arch) {
        return Err(CompileError::simple("E.ENTRY", msg));
    }

    let constants = BTreeMap::new(); // Interpret runs entry in full without constant replacement.
    let mir = hi_mir::build(md, cfg.target_arch, cfg.cpu, &constants)
        .map_err(|e| CompileError::simple("E.BACKEND", e.to_string()))?;
    let interp = hi_mir::interpret(&mir, args, fuel)
        .map_err(|e| CompileError::simple("E.INTERPRET", e.to_string()))?;

    rep.compile_ms = started.elapsed().as_millis() as u64;
    Ok((interp, rep))
}

/// Verifies bit-for-bit build reproducibility (Axiom A11): compiles `src` under
/// a 1-thread Rayon pool at one directory path and under a 4-thread Rayon pool
/// at a relocated directory path (same basename), asserting byte-identical output.
///
/// The compiler pipeline reads no wall-clock time, timezone (`TZ`), or locale
/// (`LANG`) state during artifact emission, avoiding process-global `set_var`
/// mutations that are unsound under multithreaded execution.
pub fn repro_check(src: &[u8], opts: &Options) -> Result<(), CompileError> {
    let basename = opts
        .source_path
        .as_deref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "program.hi".to_owned());

    let discovered_pkgs = discover_workspace(opts.source_path.as_deref())?
        .map(|ws| ws.graph.roots());

    let mut opts_a = opts.clone();
    opts_a.source_path = Some(PathBuf::from(format!("/repro-dir-a/{basename}")));
    opts_a.cache_dir = None;

    let mut opts_b = opts.clone();
    opts_b.source_path = Some(PathBuf::from(format!("/var/relocated/dir-b/{basename}")));
    opts_b.cache_dir = None;

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(32 * 1024 * 1024)
        .build()
        .map_err(|e| CompileError::simple("E.REPRO", format!("1-thread rayon pool: {e}")))?;
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(32 * 1024 * 1024)
        .build()
        .map_err(|e| CompileError::simple("E.REPRO", format!("4-thread rayon pool: {e}")))?;

    let (bytes_1, _) = match &discovered_pkgs {
        Some(pkgs) => pool1.install(|| compile_with_packages(src, &opts_a, pkgs.clone()))?,
        None => pool1.install(|| compile(src, &opts_a))?,
    };
    let (bytes_4, _) = match &discovered_pkgs {
        Some(pkgs) => pool4.install(|| compile_with_packages(src, &opts_b, pkgs.clone()))?,
        None => pool4.install(|| compile(src, &opts_b))?,
    };

    if bytes_1 != bytes_4 {
        let h1 = Hash::bytes(&bytes_1);
        let h4 = Hash::bytes(&bytes_4);
        return Err(CompileError::simple(
            "E.REPRO",
            format!(
                "non-reproducible build output: 1-thread ({} bytes, {h1}) != 4-thread relocated ({} bytes, {h4})",
                bytes_1.len(),
                bytes_4.len()
            ),
        ));
    }
    Ok(())
}

// ============================================================================
// Internal Pipeline Helpers
// ============================================================================

fn frontend_with_config(
    src: &[u8],
    cfg: Config,
    opts: &Options,
) -> Result<(Program, Report), CompileError> {
    let source = Hash::bytes(src);
    let loc_mutex = Mutex::new(Locator::new(opts.source_path.as_deref(), src, source));

    let file = hi_syntax::parse(src, source).map_err(|errs| {
        let diags = loc_mutex.lock().syntax_diagnostics("E.SYNTAX", &errs);
        CompileError::new("E.SYNTAX", errs.to_string(), diags)
    })?;
    if let Some(ws) = &cfg.workspace {
        check_workspace_file(ws, &file, opts.source_path.as_deref(), src, &loc_mutex.lock())?;
    }
    let surface_hash = hi_syntax::content_hash(&file)
        .map_err(|e| CompileError::simple("E.SYNTAX", e.to_string()))?;

    let core_opts = CoreOptions {
        solver: effective_core_solver(&cfg.solver),
    };

    let use_resolver = has_module_resolver(&cfg.files, &cfg.packages, &cfg.module_paths);
    let resolver_fn = |path: &str| {
        resolve_module(
            path,
            &cfg.files,
            &cfg.packages,
            &cfg.module_paths,
            Some(&loc_mutex),
        )
    };
    let resolver_opt: Option<hi_core::Resolver<'_>> = use_resolver.then_some(&resolver_fn);

    let mut core_module =
        hi_core::elaborate_staged(src, source, resolver_opt, core_opts).map_err(|stage_err| {
            let (code, kerr) = match stage_err {
                StageError::Elaborate(e) => ("E.ELABORATE", e),
                StageError::Admission(e) => ("E.CHECK", e),
            };
            let diag = loc_mutex.lock().kernel_diagnostic(code, &kerr);
            CompileError::new(code, kerr.to_string(), vec![diag])
        })?;

    let mut core_data = hi_kernel::check_and_decode(&core_module).map_err(|kerr| {
        let diag = loc_mutex.lock().kernel_diagnostic("E.CHECK", &kerr);
        CompileError::new("E.CHECK", kerr.to_string(), vec![diag])
    })?;

    if cfg.library {
        core_data = mark_separate(&core_data, true);
        let encoded = hi_kernel::encode_module_data(&core_data);
        core_module = Module::new(IrKind::Core, encoded);
    }

    let loc = loc_mutex.into_inner();
    let core_diagnostics: Vec<Diagnostic> = core_data
        .diagnostics
        .iter()
        .map(|d| loc.core_warning(d))
        .collect();
    let obligations = core_data.obligations.len();
    let proofs_erased = core_data.proofs_erased as usize;
    let seal = hi_core::interface_seal(&core_data);
    let semantics = collect_semantic_metadata(&core_data);

    let rep = Report {
        obligations,
        proofs_erased,
        diagnostics: core_diagnostics.clone(),
        ..Report::default()
    };

    let prog = Program {
        front: cfg,
        source_path: opts.source_path.clone(),
        source,
        loc,
        surface_hash,
        seal,
        core_module,
        core_data,
        semantics,
        core_diagnostics,
        obligations,
        proofs_erased,
        state: Mutex::new(ProgramState::default()),
    };
    Ok((prog, rep))
}

struct NativeCode {
    target: Target,
    encoded: Option<EncodedObject>,
    mir: Option<MirModule>,
    llvm_obj: Option<Vec<u8>>,
    report: MirReport,
    closures: usize,
    certificates: Vec<Entry>,
    validation: Vec<hi_cert::ReflCert>,
    payloads: BTreeMap<Hash, Vec<u8>>,
    arena: u64,
}

impl NativeCode {
    fn text_size(&self) -> usize {
        if let Some(enc) = &self.encoded {
            return enc.object.text.len();
        }
        if let Some(obj) = &self.llvm_obj {
            return hi_codegen::extract_llvm_text_symbols(obj)
                .map(|(text, _)| text.len())
                .unwrap_or(0);
        }
        0
    }
}

fn emit_native(
    cfg: &Config,
    core_module: &Module,
    engine: &Engine,
) -> Result<NativeCode, CompileError> {
    let md = hi_kernel::decode_module_data(&core_module.data)
        .map_err(|e| CompileError::simple("E.CORE", e.to_string()))?;
    let mut md = hi_core::erase_capabilities(md);
    if cfg.separate && !cfg.library {
        md = mark_separate(&md, false);
    }
    let lowered = lower_effects_for(&md).map_err(|e| {
        let msg = e.to_string();
        let code = if msg.to_ascii_lowercase().contains("unhandled") {
            "E.UNHANDLED"
        } else {
            "E.EFFECTS"
        };
        CompileError::simple(code, msg)
    })?;
    let constants = lower_constants(&lowered);
    let arena = if cfg.freestanding {
        arena_for(cfg, &md)
    } else {
        0
    };

    let mir_opts = MirOptions {
        target: cfg.target_arch,
        cpu: cfg.cpu,
        constants,
        opt: cfg.opt,
        profile: Profiling {
            instrument: cfg.profile_generate,
            counts: cfg.profile_counts.clone(),
        },
        freestanding: cfg.freestanding,
        c_runtime: !cfg.link_inputs.is_empty(),
        disable_stages: cfg.disable_passes.clone(),
        budget: ResourceBudget::default(),
    };

    let core_hash = Hash::bytes(&hi_kernel::encode_module_data(&md));

    if cfg.backend == "llvm" || cfg.emit == "llvm" {
        let (mir, mut report) = hi_mir::lower(md, core_hash, &mir_opts)
            .map_err(|e| CompileError::simple("E.BACKEND", e.to_string()))?;
        let llvm_obj = if cfg.backend == "llvm" && matches!(cfg.emit.as_str(), "elf" | "obj") {
            let ir = hi_codegen::emit_llvm_ir(&mir, &cfg.target, None)
                .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
            let obj = hi_codegen::compile_llvm_to_object(ir.as_bytes(), &cfg.target)
                .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
            hi_encode::lift_llvm::validate_llvm_object(&mir, &obj, &mut report)
                .map_err(|e| CompileError::simple("E.VALIDATION", e.to_string()))?;
            Some(obj)
        } else {
            None
        };
        let closures = report.closures;
        Ok(NativeCode {
            target: cfg.target_arch,
            encoded: None,
            mir: Some(mir),
            llvm_obj,
            report,
            closures,
            certificates: Vec::new(),
            validation: Vec::new(),
            payloads: BTreeMap::new(),
            arena,
        })
    } else {
        let (mut enc, report) = hi_encode::emit_ext(md, core_hash, mir_opts, engine)
            .map_err(|e| CompileError::simple("E.BACKEND", e.to_string()))?;
        if cfg.library {
            enc.object.entry.clear();
            let names: Vec<String> = enc
                .object
                .funcs
                .iter()
                .filter(|fm| !fm.name.contains('%'))
                .map(|fm| fm.name.clone())
                .collect();
            for name in names {
                if !enc.object.exports.contains(&name) {
                    enc.object.exports.push(name);
                }
            }
        }
        let closures = report.closures;
        Ok(NativeCode {
            target: cfg.target_arch,
            encoded: Some(enc),
            mir: None,
            llvm_obj: None,
            report,
            closures,
            certificates: Vec::new(),
            validation: Vec::new(),
            payloads: BTreeMap::new(),
            arena,
        })
    }
}

fn emit_artifact(
    cfg: &Config,
    core_module: &Module,
    native: Option<&NativeCode>,
    manifest_bytes: &[u8],
    loc: &Locator,
) -> Result<Vec<u8>, CompileError> {
    if hi_domains::is_domain_emit(&cfg.emit) {
        let md = hi_kernel::decode_module_data(&core_module.data)
            .map_err(|e| CompileError::simple("E.DOMAIN", e.to_string()))?;
        let view = DomainView::load(Arc::new(md));
        let out = hi_domains::emit_domain(&cfg.emit, &view)
            .map_err(|e| CompileError::simple("E.DOMAIN", e.to_string()))?;
        let refused = view.refused_changes();
        if cfg.strict && refused > 0 {
            return Err(CompileError::simple(
                "E.STRICT",
                format!(
                    "strict mode forbids refused optimization changes ({refused} refused) in {} artifact",
                    cfg.emit
                ),
            ));
        }
        return Ok(out);
    }

    if cfg.emit == "check" {
        return Ok(manifest_bytes.to_vec());
    }

    let native = native
        .ok_or_else(|| CompileError::simple("E.CODEGEN", "missing native backend output"))?;

    if let Some(mir) = &native.mir {
        return emit_llvm_artifact(cfg, mir, native.llvm_obj.as_deref(), manifest_bytes);
    }

    let enc = native
        .encoded
        .as_ref()
        .ok_or_else(|| CompileError::simple("E.CODEGEN", "missing custom backend object"))?;
    let obj = enc.object();

    if cfg.emit == "asm" && cfg.image.is_empty() {
        return Ok(hi_encode::listing::format_assembly(enc).into_bytes());
    }

    let cfi_vec: Vec<hi_codegen::FuncCfi> = match hi_codegen::lookup_target(&cfg.target) {
        Ok(target_spec) if target_spec.is_native() && !enc.cfi().is_empty() => {
            let by_name: BTreeMap<&str, &hi_mir::FuncCfi> =
                enc.cfi().iter().map(|c| (c.name.as_str(), c)).collect();
            obj.funcs
                .iter()
                .map(|f| {
                    let outermost = !obj.entry.is_empty() && f.name == obj.entry;
                    if let Some(&mc) = by_name.get(f.name.as_str()) {
                        hi_codegen::func_cfi_from_mir(target_spec.machine, mc, outermost)
                    } else {
                        hi_codegen::FuncCfi {
                            name: f.name.clone(),
                            outermost,
                            rows: Vec::new(),
                        }
                    }
                })
                .collect()
        }
        _ => Vec::new(),
    };

    let dbg = loc.debug_unit(obj, VERSION);
    let debug_ext = Some(enc.debug_ext());
    let unit = Unit {
        triple: &cfg.target,
        object: obj,
        manifest: manifest_bytes,
        cpu: cfg.cpu,
        debug: dbg.as_ref(),
        cfi: &cfi_vec,
        arena: native.arena,
    };

    let foreign: Vec<ForeignInput<'_>> = cfg
        .link_inputs
        .iter()
        .map(|f| ForeignInput {
            name: f.name.as_str(),
            data: f.data.as_slice(),
        })
        .collect();

    if !cfg.image.is_empty() {
        let elf = hi_codegen::emit_executable_ext(&unit, &foreign, debug_ext)
            .map_err(|e| CompileError::simple("E.IMAGE", e.to_string()))?;
        return match cfg.image.as_str() {
            "bin" => hi_codegen::image_bin(&elf)
                .map_err(|e| CompileError::simple("E.IMAGE", e.to_string())),
            "hex" => hi_codegen::image_hex(&elf)
                .map_err(|e| CompileError::simple("E.IMAGE", e.to_string())),
            other => Err(CompileError::simple(
                "E.IMAGE",
                format!("unsupported image format {other:?}"),
            )),
        };
    }

    match cfg.emit.as_str() {
        "elf" if cfg.separate => {
            let main_obj = hi_codegen::emit_object_ext(&unit, debug_ext)
                .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
            link_separate(cfg, loc, &main_obj)
        }
        "elf" => hi_codegen::emit_executable_ext(&unit, &foreign, debug_ext)
            .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string())),
        "obj" => hi_codegen::emit_object_ext(&unit, debug_ext)
            .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string())),
        other => Err(CompileError::simple(
            "E.CODEGEN",
            format!("unsupported emit mode {other:?}"),
        )),
    }
}

fn emit_llvm_artifact(
    cfg: &Config,
    mir: &MirModule,
    llvm_obj: Option<&[u8]>,
    manifest_bytes: &[u8],
) -> Result<Vec<u8>, CompileError> {
    if !cfg.image.is_empty() {
        return Err(CompileError::simple(
            "E.IMAGE",
            "firmware images come from the custom backend (--backend=custom)",
        ));
    }

    match cfg.emit.as_str() {
        "llvm" => {
            let ir = hi_codegen::emit_llvm_ir(mir, &cfg.target, Some(manifest_bytes))
                .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
            Ok(ir.into_bytes())
        }
        "obj" | "elf" => {
            let owned_obj;
            let obj = match llvm_obj {
                Some(b) => b,
                None => {
                    let ir = hi_codegen::emit_llvm_ir(mir, &cfg.target, None)
                        .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
                    owned_obj = hi_codegen::compile_llvm_to_object(ir.as_bytes(), &cfg.target)
                        .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))?;
                    owned_obj.as_slice()
                }
            };
            let foreign: Vec<ForeignInput<'_>> = cfg
                .link_inputs
                .iter()
                .map(|f| ForeignInput {
                    name: f.name.as_str(),
                    data: f.data.as_slice(),
                })
                .collect();
            hi_codegen::link_llvm_object(
                obj,
                &cfg.target,
                &cfg.emit,
                manifest_bytes,
                Hash::ZERO,
                &foreign,
            )
            .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))
        }
        other => Err(CompileError::simple(
            "E.CODEGEN",
            format!("--backend=llvm does not emit {other}"),
        )),
    }
}

fn mir_report_to_cbor(br: &MirReport) -> BTreeMap<String, CborValue> {
    let mut m = BTreeMap::new();
    m.insert("instructions_in".into(), CborValue::Uint(br.instructions_in as u64));
    m.insert("instructions_out".into(), CborValue::Uint(br.instructions_out as u64));
    m.insert("constants_folded".into(), CborValue::Uint(br.constants_folded as u64));
    m.insert("branches_folded".into(), CborValue::Uint(br.branches_folded as u64));
    m.insert(
        "overflow_checks_removed".into(),
        CborValue::Uint(br.overflow_checks_removed as u64),
    );
    m.insert("changes_refused".into(), CborValue::Uint(br.changes_refused as u64));
    m.insert("dead_code_removed".into(), CborValue::Uint(br.dead_code_removed as u64));
    m.insert("blocks_merged".into(), CborValue::Uint(br.blocks_merged as u64));
    m.insert("blocks_reordered".into(), CborValue::Uint(br.blocks_reordered as u64));
    m.insert("functions_inlined".into(), CborValue::Uint(br.functions_inlined as u64));
    m.insert(
        "tail_calls_eliminated".into(),
        CborValue::Uint(br.tail_calls_eliminated as u64),
    );
    m.insert(
        "loop_invariants_hoisted".into(),
        CborValue::Uint(br.loop_invariants_hoisted as u64),
    );
    m.insert("loops_created".into(), CborValue::Uint(br.loops_created as u64));
    m.insert("superopt_rewrites".into(), CborValue::Uint(br.superopt_rewrites as u64));
    m.insert("moves_coalesced".into(), CborValue::Uint(br.moves_coalesced as u64));
    m.insert("stack_bytes".into(), CborValue::Uint(br.stack_bytes as u64));
    m.insert("spills".into(), CborValue::Uint(br.spills as u64));
    m.insert("registers_used".into(), CborValue::Uint(br.registers_used as u64));
    m.insert("egraphs_reused".into(), CborValue::Uint(br.egraphs_reused as u64));
    m.insert("closures".into(), CborValue::Uint(br.closures as u64));
    m.insert(
        "validation_hash".into(),
        CborValue::Text(br.validation_hash.clone()),
    );
    m.insert(
        "machine_proved".into(),
        CborValue::Array(
            br.machine_proved
                .iter()
                .cloned()
                .map(CborValue::Text)
                .collect(),
        ),
    );
    m.insert(
        "machine_decoded".into(),
        CborValue::Array(
            br.machine_decoded
                .iter()
                .map(|g| CborValue::Text(format!("{}: {}", g.function, g.reason)))
                .collect(),
        ),
    );
    m
}
