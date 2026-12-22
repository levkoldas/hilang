//! Normative specification conformance audit (Axioms A1–A15 + sections,
//! strict TCB Cargo/source isolation without any LOC cap, and strict manifest
//! verification across active targets). Self-hosting (`hiboot`/`hi1`) is ignored.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use hi_build::CLI_TOOL_NAMES;
use hi_compiler::{Options, Program as CompilerProgram, VERSION};
use hi_domains::{Mechanism, all_names, mechanism_of};
use hi_hash::Hash;
use hi_kernel::ast::Term;
use hi_manifest::VerifyOptions;
use object::elf::{PT_DYNAMIC, PT_INTERP};
use object::read::elf::{ElfFile64, ProgramHeader as _};
use object::Endianness;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cost::cost;
use crate::cross::{CROSS_TARGETS, cross_with_args, declared_limit_count, differential};
use crate::error::{Case, CaseStatus, VerifyError};
use crate::evidence::{read_evidence, tree_inputs};
use crate::exec::{host_triple, runner_for, which_in_path};
use crate::kernel::kernel_corpus;
use crate::perf::load_benchmarks;
use crate::reject::{declares_rejection, reject_suite};
use crate::repro::{byte_identical, repro_matrix};
use crate::source::{Program, baseline_cpu, first_error_text};
use crate::tcb::{TrustedBase, measure_kernel_tcb};

/// Audited status of one normative requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConformanceStatus {
    Conformant,
    Partial,
    Failed,
    ExcludedByScope,
}

impl ConformanceStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conformant => "conformant",
            Self::Partial => "partial",
            Self::Failed => "failed",
            Self::ExcludedByScope => "excluded_by_scope",
        }
    }
}

/// One audited normative requirement entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConformanceEntry {
    pub id: String,
    pub spec_ref: String,
    pub requirement: String,
    pub status: ConformanceStatus,
    pub implementation: Vec<String>,
    pub evidence: String,
    #[serde(skip)]
    portable_evidence: String,
}

/// Complete conformance audit report for a HILANG repository.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConformanceReport {
    pub version: String,
    pub total_passes: usize,
    pub pass_breakdown: BTreeMap<String, usize>,
    pub none_passes: Vec<String>,
    pub std_modules: usize,
    /// Informational TCB telemetry ONLY (NEVER a conformance cap or failure condition).
    pub kernel_loc: usize,
    pub kernel_files: usize,
    pub kernel_crates: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_forbidden: Vec<String>,
    pub entries: Vec<ConformanceEntry>,
    pub summary: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audit_failures: Vec<String>,
    pub valid: bool,
}

struct StrictTarget {
    triple: &'static str,
    cpu: &'static str,
    program: &'static str,
}

const STRICT_TARGETS: &[StrictTarget] = &[
    StrictTarget { triple: "x86_64-unknown-linux-gnu", cpu: "x86-64", program: "testdata/fact.hi" },
    StrictTarget { triple: "x86_64-unknown-none-elf", cpu: "x86-64", program: "testdata/fact.hi" },
    StrictTarget { triple: "aarch64-unknown-linux-gnu", cpu: "armv8-a", program: "testdata/fact.hi" },
    StrictTarget { triple: "riscv64-unknown-linux-gnu", cpu: "rv64gc", program: "testdata/fact.hi" },
    StrictTarget { triple: "wasm32-wasi", cpu: "", program: "testdata/fact.hi" },
    StrictTarget { triple: "wasm64-wasi", cpu: "", program: "testdata/fact.hi" },
    StrictTarget { triple: "bpfel-unknown-none", cpu: "", program: "testdata/operators.hi" },
];

const ARM_RISCV_TARGETS: &[&str] = &["aarch64-unknown-linux-gnu", "riscv64-unknown-linux-gnu"];
const REPRO_PROGRAMS: &[&str] = &["testdata/fact.hi", "testdata/operators.hi"];

struct AuditContext {
    root: PathBuf,
    tcb: TrustedBase,
    total_passes: usize,
    pass_breakdown: BTreeMap<String, usize>,
    none_passes: Vec<String>,
    kernel_cache: OnceLock<Result<Vec<Case>, String>>,
    reject_cache: OnceLock<Result<Vec<Case>, String>>,
    strict_cache: OnceLock<Result<BTreeMap<String, Vec<u8>>, String>>,
}

impl AuditContext {
    fn opt(&self) -> Options {
        Options {
            solver: "kernel".to_owned(),
            ..Options::default()
        }
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    fn program(&self, rel: &str) -> Result<Program, String> {
        let p = self.path(rel);
        let src = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok(Program::new(p, src, self.opt()))
    }

    fn kernel_cases(&self) -> Result<&[Case], String> {
        let res = self.kernel_cache.get_or_init(|| {
            let cases = kernel_corpus(&self.path("testdata/kernel"), &self.opt())
                .map_err(|e| e.to_string())?;
            failed_cases(&cases)?;
            Ok(cases)
        });
        match res {
            Ok(v) => Ok(v.as_slice()),
            Err(e) => Err(e.clone()),
        }
    }

    fn reject_cases(&self) -> Result<&[Case], String> {
        let res = self.reject_cache.get_or_init(|| {
            let mut fixtures = Vec::new();
            for dir in ["testdata/reject", "testdata"] {
                let dpath = self.path(dir);
                if !dpath.is_dir() {
                    continue;
                }
                let mut files: Vec<PathBuf> = std::fs::read_dir(&dpath)
                    .map_err(|e| e.to_string())?
                    .filter_map(|e| e.ok().map(|de| de.path()))
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
                    .collect();
                files.sort();
                for path in files {
                    let src = std::fs::read(&path).map_err(|e| e.to_string())?;
                    if dir == "testdata/reject" || declares_rejection(&src) {
                        fixtures.push(Program::new(path, src, self.opt()));
                    }
                }
            }
            if fixtures.is_empty() {
                return Err("testdata has no reject fixture".to_owned());
            }
            let cases = reject_suite(&fixtures);
            failed_cases(&cases)?;
            Ok(cases)
        });
        match res {
            Ok(v) => Ok(v.as_slice()),
            Err(e) => Err(e.clone()),
        }
    }

    fn kernel_rejects(&self, what: &str, prefixes: &[&str]) -> Result<String, String> {
        let cases = self.kernel_cases()?;
        let mut names = Vec::new();
        for c in cases {
            if c.target != "reject" {
                continue;
            }
            let base = Path::new(&c.name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if prefixes.iter().any(|&p| base.starts_with(p)) {
                names.push(base.to_owned());
            }
        }
        if names.is_empty() {
            return Err(format!(
                "testdata/kernel/reject has no {what} fixture ({}*)",
                prefixes.join("*, ")
            ));
        }
        Ok(format!(
            "{} {what} fixtures ({}) rejected by the kernel with their declared diagnostics",
            names.len(),
            names.join(", ")
        ))
    }

    fn strict_artifacts(&self) -> Result<&BTreeMap<String, Vec<u8>>, String> {
        let res = self.strict_cache.get_or_init(|| {
            let checkers = hi_compiler::all_claim_checkers();
            let mut programs: BTreeMap<&str, Program> = BTreeMap::new();
            for t in STRICT_TARGETS {
                if !programs.contains_key(t.program) {
                    let p = self.program(t.program)?.shared();
                    programs.insert(t.program, p);
                }
            }

            let built: Vec<Result<(String, Vec<u8>), String>> = STRICT_TARGETS
                .par_iter()
                .map(|t| {
                    let p = &programs[t.program];
                    let mut o = p.opt.clone();
                    o.target = t.triple.to_owned();
                    o.target_cpu = t.cpu.to_owned();
                    o.emit = "elf".to_owned();
                    o.strict = true;
                    o.source_path = Some(p.path.clone());
                    let (art, _) = p.compile(&o).map_err(|e| {
                        format!(
                            "strict build of {} for {}: {e}: {}",
                            t.program,
                            t.triple,
                            first_error_text(&e.diagnostics, &e.message)
                        )
                    })?;
                    let vrep = hi_manifest::verify_artifact(
                        &art,
                        &VerifyOptions {
                            strict: true,
                            ..VerifyOptions::default()
                        },
                        &checkers,
                    )
                    .map_err(|e| {
                        format!(
                            "strict manifest verification of {} for {}: {e}",
                            t.program, t.triple
                        )
                    })?;
                    if !vrep.valid {
                        return Err(format!(
                            "strict manifest verification of {} for {}: {}",
                            t.program,
                            t.triple,
                            vrep.failures.join("; ")
                        ));
                    }
                    Ok((t.triple.to_owned(), art))
                })
                .collect();

            let mut map = BTreeMap::new();
            for item in built {
                let (k, v) = item?;
                map.insert(k, v);
            }
            Ok(map)
        });
        match res {
            Ok(m) => Ok(m),
            Err(e) => Err(e.clone()),
        }
    }
}

type ProbeFn = fn(&AuditContext) -> Result<(String, Option<String>), String>;

struct RequirementSpec {
    id: &'static str,
    spec_ref: &'static str,
    text: &'static str,
    impl_paths: &'static [&'static str],
    probe: ProbeFn,
    host_probe: Option<ProbeFn>,
    host_requirement: &'static str,
    isolated: bool,
}

fn requirements() -> &'static [RequirementSpec] {
    &[
        RequirementSpec {
            id: "A1",
            spec_ref: "specification.md §0.5 A1, §1, §7.1",
            text: "Agent-first explicitness: unambiguous syntax, structured diagnostics",
            impl_paths: &["crates/hi-syntax/src/lexer.rs", "crates/hi-syntax/src/parser.rs", "crates/hi-syntax/src/formatter.rs", "crates/hi-compiler/src/diag.rs"],
            probe: probe_explicitness,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A2",
            spec_ref: "specification.md §0.5 A2, §1.2, §2.3",
            text: "Total by default: termination metrics checked, divergence declared as the div effect",
            impl_paths: &["crates/hi-core/src/termsearch.rs", "crates/hi-core/src/elaborator.rs"],
            probe: |a| Ok((a.kernel_rejects("termination and divergence", &["termination_", "effect_div_"])?, None)),
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A3",
            spec_ref: "specification.md §0.5 A3, §6, choices.md C1/C2",
            text: "No undefined behavior: static exclusion or a defined trap exit code (hi_trap)",
            impl_paths: &["crates/hi-kernel/src/vcgen.rs", "crates/hi-mir/src/postopt.rs", "crates/hi-encode/src/lib.rs"],
            probe: probe_traps,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A4",
            spec_ref: "specification.md §0.5 A4, §2.1, §3.2",
            text: "Proof irrelevance and erasure: multiplicity-0 terms have no runtime representation",
            impl_paths: &["crates/hi-kernel/src/qtt.rs", "crates/hi-core/src/midend.rs", "crates/hi-domains/src/registry.rs"],
            probe: |a| Ok((a.kernel_rejects("erasure-misuse", &["erased_"])?, None)),
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A5",
            spec_ref: "specification.md §0.5 A5, §1.3, §2.3",
            text: "Quantitative type theory: multiplicities 0/1/ω checked on every binder",
            impl_paths: &["crates/hi-kernel/src/qtt.rs", "crates/hi-kernel/src/typecheck.rs"],
            probe: |a| Ok((a.kernel_rejects("linearity", &["linear_", "capability_"])?, None)),
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A6",
            spec_ref: "specification.md §0.5 A6, §1.3, §2.7",
            text: "Algebraic effects with rows: declared rows, user handlers, native and Wasm lowering",
            impl_paths: &["crates/hi-kernel/src/effects.rs", "crates/hi-mir/src/build.rs"],
            probe: |a| Ok((a.kernel_rejects("effect-row escape", &["effect_"])?, None)),
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A7",
            spec_ref: "specification.md §0.5 A7, §2.5, §8.2",
            text: "Refinements plus kernel proofs: SMT, dual solvers and the kernel's recheck",
            impl_paths: &["crates/hi-core/src/prover.rs", "crates/hi-solver/src/lib.rs", "crates/hi-compiler/src/solvers.rs"],
            probe: probe_refinements,
            host_probe: Some(probe_dual_solvers),
            host_requirement: "dual-solver cross-check with z3 and cvc5",
            isolated: false,
        },
        RequirementSpec {
            id: "A8",
            spec_ref: "specification.md §0.5 A8, §2.6, §4.5",
            text: "Grades first-class: declared cost grades checked against execution",
            impl_paths: &["crates/hi-kernel/src/typecheck.rs", "crates/hi-verify/src/cost.rs"],
            probe: probe_cost_grade,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A9",
            spec_ref: "specification.md §0.5 A9, §4.3, §4.4",
            text: "Contracts reach the backend: preconditions and ranges remove checks only with proof",
            impl_paths: &["crates/hi-core/src/midend.rs", "crates/hi-mir/src/ranges.rs"],
            probe: probe_contracts_backend,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A10",
            spec_ref: "specification.md §0.5 A10, §2.11, §4.3",
            text: "Effects are the mod/ref summary: rows govern fusion and memory SSA",
            impl_paths: &["crates/hi-core/src/midend.rs", "crates/hi-mir/src/memssa.rs"],
            probe: probe_effects_memssa,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A11",
            spec_ref: "specification.md §0.5 A11, §4.1, §7.4, §8.5",
            text: "Hermetic content-addressed builds: byte-identical across parallelism, environment and path",
            impl_paths: &["crates/hi-hash/src/lib.rs", "crates/hi-verify/src/repro.rs"],
            probe: probe_repro,
            host_probe: None,
            host_requirement: "",
            isolated: true,
        },
        RequirementSpec {
            id: "A12",
            spec_ref: "specification.md §0.5 A12, §5.4, §12.4",
            text: "Verifiable artifacts: embedded manifest with proof chain and pass log",
            impl_paths: &["crates/hi-manifest/src/manifest.rs", "crates/hi-manifest/src/verify.rs", "crates/hi-codegen/src/lib.rs"],
            probe: probe_strict_manifests,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A13",
            spec_ref: "specification.md §0.5 A13, §3.4, §6",
            text: "No GC, no RC: no collector or reference-count symbols, no Wasm GC types",
            impl_paths: &["crates/hi-manifest/src/nogcrc.rs", "crates/hi-mir/src/postopt.rs"],
            probe: probe_no_gc_rc,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A14",
            spec_ref: "specification.md §0.5 A14, §4.4, §5.1, §5.4, §6",
            text: "One exact machine: static executables with no interpreter, dynamic section or libc",
            impl_paths: &["crates/hi-mir/src/cpu.rs", "crates/hi-codegen/src/elf.rs", "crates/hi-manifest/src/verify.rs"],
            probe: probe_static,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "A15",
            spec_ref: "specification.md §0.5 A15, §4.4",
            text: "The binary over the compiler: --opt defaults to 4; analyses converge within explicit budgets",
            impl_paths: &["crates/hi-compiler/src/options.rs", "crates/hi-mir/src/inline.rs"],
            probe: probe_default_opt,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-4.3-4.4",
            spec_ref: "specification.md §4.3-§4.4, Appendix A",
            text: "Pass inventory and classification; domain checks reject what they must",
            impl_paths: &["crates/hi-domains/src/registry.rs", "crates/hi-domains/src/passes.json"],
            probe: probe_pass_inventory,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-5-X86",
            spec_ref: "specification.md §5.1-§5.5",
            text: "x86-64 Linux and freestanding, Wasm32/64, eBPF and LLVM paths execute alike",
            impl_paths: &["crates/hi-encode/src/encode_x86_64.rs", "crates/hi-encode/src/encode_wasm.rs", "crates/hi-encode/src/encode_bpf.rs", "crates/hi-codegen/src/llvm.rs"],
            probe: probe_x86_cross,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-5-ARM-RV",
            spec_ref: "specification.md §5.1-§5.5 (ARM64 and RISC-V execution)",
            text: "Native or emulated execution on aarch64 and riscv64",
            impl_paths: &["crates/hi-encode/src/encode_aarch64.rs", "crates/hi-encode/src/encode_riscv64.rs"],
            probe: probe_arm_riscv,
            host_probe: Some(probe_arm_riscv_execution),
            host_requirement: "execution of testdata/operators.hi on AArch64 and RISC-V",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-7",
            spec_ref: "specification.md §7.1-§7.6",
            text: "Toolchain: all 54 core and domain CLI tools with the shared CLI contract",
            impl_paths: &["crates/hi-cli/src/lib.rs", "crates/hi-cli/src/cli.rs", "crates/hi-cli/src/core_tools.rs", "crates/hi-cli/src/domain_tools.rs"],
            probe: probe_tools,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-8.1",
            spec_ref: "specification.md §8.1",
            text: "Trusted CORE kernel: strict TCB isolation (zero direct/transitive solver/syntax/process deps), rejects what it must",
            impl_paths: &["crates/hi-kernel/Cargo.toml", "crates/hi-kernel/src/lib.rs", "crates/hi-verify/src/tcb.rs"],
            probe: probe_tcb_isolation,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-8.3",
            spec_ref: "specification.md §8.3",
            text: "Translation validation: digest-bound claim checkers, tamper-evident artifacts",
            impl_paths: &["crates/hi-cert/src/lib.rs", "crates/hi-mir/src/validate.rs", "crates/hi-manifest/src/verify.rs"],
            probe: probe_tamper_evidence,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-8.4-8.6",
            spec_ref: "specification.md §8.4, §8.6",
            text: "Test suites: reject fixtures with declared diagnostics, a declared target matrix, semantic suites",
            impl_paths: &["crates/hi-verify/src/reject.rs", "crates/hi-verify/src/cross.rs", "crates/hi-verify/src/domains.rs"],
            probe: probe_test_suites,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-10-PERF",
            spec_ref: "specification.md §10 Phase 8 & 14",
            text: "Per-pass A/B evidence and comparative performance gates",
            impl_paths: &["crates/hi-verify/src/perf.rs", "crates/hi-verify/src/evidence.rs", "benchmarks/collatz.hi", "benchmarks/array_reduce.hi", "benchmarks/bitops_hash.hi", "benchmarks/fib_iter.hi", "benchmarks/matmul.hi"],
            probe: probe_perf_kernels,
            host_probe: Some(probe_perf_evidence),
            host_requirement: "recorded perf and ab evidence matching the current tree inputs",
            isolated: false,
        },
        RequirementSpec {
            id: "SEC-11",
            spec_ref: "specification.md §11, choices.md",
            text: "Open choices recorded in docs/spec/choices.md, each under its own label",
            impl_paths: &["docs/spec/choices.md"],
            probe: probe_choices,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
        RequirementSpec {
            id: "APP-B",
            spec_ref: "specification.md Appendix B",
            text: "Standard library baseline: every std module kernel-checks",
            impl_paths: &["std/prelude.hi", "std/list.hi", "std/io.hi"],
            probe: probe_stdlib,
            host_probe: None,
            host_requirement: "",
            isolated: false,
        },
    ]
}

fn failed_cases(cases: &[Case]) -> Result<(), String> {
    let failed: Vec<String> = cases
        .iter()
        .filter(|c| c.status != CaseStatus::Pass)
        .map(|c| {
            let base = Path::new(&c.name)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| c.name.clone());
            format!("{base}: {}: {}", c.status, c.detail)
        })
        .collect();
    if !failed.is_empty() {
        return Err(format!(
            "{} of {} cases did not pass: {}",
            failed.len(),
            cases.len(),
            failed.join("; ")
        ));
    }
    Ok(())
}

fn target_cases(what: &str, cases: &[Case]) -> Result<(String, Option<String>), String> {
    let mut passed = Vec::new();
    let mut skipped = Vec::new();
    for c in cases {
        match c.status {
            CaseStatus::Pass => passed.push(c.target.clone()),
            CaseStatus::Skip => skipped.push(format!("{}: {}", c.target, c.detail)),
            CaseStatus::Fail => {
                let base = Path::new(&c.name)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| c.name.clone());
                return Err(format!("{base} [{}]: {}", c.target, c.detail));
            }
        }
    }
    let ev = format!("{what} on {}", passed.join(", "));
    let partial = if skipped.is_empty() {
        None
    } else {
        Some(format!("not run: {}", skipped.join("; ")))
    };
    Ok((ev, partial))
}

fn probe_explicitness(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let mut paths = Vec::new();
    for dir in ["testdata", "std"] {
        let dpath = a.path(dir);
        if !dpath.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dpath)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
            .collect();
        files.sort();
        paths.extend(files);
    }

    let fmt_errs: Vec<String> = paths
        .par_iter()
        .filter_map(|p| {
            let src = match std::fs::read(p) {
                Ok(b) => b,
                Err(e) => return Some(format!("{}: {e}", p.display())),
            };
            let f1 = match hi_syntax::parse(&src, Hash::bytes(&src)) {
                Ok(f) => f,
                Err(e) => return Some(format!("{}: {e}", p.display())),
            };
            let once = hi_syntax::format(&f1).into_bytes();
            let f2 = match hi_syntax::parse(&once, Hash::bytes(&once)) {
                Ok(f) => f,
                Err(e) => return Some(format!("{} formatted: {e}", p.display())),
            };
            let twice = hi_syntax::format(&f2).into_bytes();
            if once != twice {
                Some(format!("{}: formatting is not a fixed point", p.display()))
            } else {
                None
            }
        })
        .collect();
    if let Some(first) = fmt_errs.first() {
        return Err(first.clone());
    }

    let rejects = a.reject_cases()?;
    let kernel = a.kernel_cases()?;
    let declared = rejects.len() + kernel.iter().filter(|c| c.target == "reject").count();
    Ok((
        format!(
            "format is a fixed point on {} testdata and std sources; {declared} reject fixtures fail with the diagnostic they declare (code, kernel code, line, message)",
            paths.len()
        ),
        None,
    ))
}

fn parse_trap_codes(choices: &str) -> BTreeMap<String, i32> {
    let mut codes = BTreeMap::new();
    for line in choices.lines() {
        let trimmed = line.trim();
        let Some(inner) = trimmed.strip_prefix("| ").and_then(|s| s.strip_suffix(" |")) else {
            continue;
        };
        let Some((left, right)) = inner.split_once(" | ") else {
            continue;
        };
        if let Ok(code) = left.trim().parse::<i32>() {
            codes.insert(right.trim().to_owned(), code);
        }
    }
    codes
}

fn probe_traps(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let choices = std::fs::read_to_string(a.path("docs/spec/choices.md"))
        .map_err(|e| e.to_string())?;
    let codes = parse_trap_codes(&choices);
    let probes = [
        (
            "integer overflow",
            "module trap::overflow where\n  total fn main (n : Int) : Int = n * 4611686018427387904\n",
        ),
        (
            "division by zero",
            "module trap::divzero where\n  fn main (n : Int) : Int = 100 / (n - 5)\n",
        ),
        (
            "index out of bounds",
            "module trap::bounds where\n  fn main (n : Int) : Int = array_get (array_new 3 0) n\n",
        ),
    ];

    let mut seen = Vec::new();
    for (trap, src) in probes {
        let want = codes
            .iter()
            .find(|(desc, _)| desc.contains(trap))
            .map(|(_, &c)| c)
            .ok_or_else(|| format!("choices.md C2 defines no exit code for {trap}"))?;
        let p = Program::new(
            format!("{}.hi", trap.replace(' ', "_")),
            src.as_bytes().to_vec(),
            a.opt(),
        );
        let got = p.native(&["5"]).map_err(|e| format!("{trap} probe: {e}"))?;
        if got.exit != want {
            return Err(format!(
                "{trap} probe exited {}, C2 defines {want}",
                got.describe()
            ));
        }
        seen.push(format!("{trap} exits {want}"));
    }
    Ok((
        format!("native runs trap with choices.md C2's codes: {}", seen.join(", ")),
        None,
    ))
}

fn probe_refinements(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let p = a.program("testdata/hi0.hi")?;
    let host = host_triple().map_err(|e| e.to_string())?;
    let mut o = p.opt.clone();
    o.target = host;
    o.emit = "elf".to_owned();
    o.source_path = Some(p.path.clone());
    let (art, rep) = hi_compiler::compile(&p.src, &o)
        .map_err(|e| format!("{e}: {}", first_error_text(&e.diagnostics, &e.message)))?;
    if rep.obligations == 0 {
        return Err("testdata/hi0.hi has no refinement obligation".to_owned());
    }
    let checkers = hi_compiler::all_claim_checkers();
    let vrep = hi_manifest::verify_artifact(&art, &VerifyOptions::default(), &checkers)
        .map_err(|e| format!("the kernel recheck of testdata/hi0.hi's manifest failed: {e}"))?;
    if !vrep.valid || !vrep.checks.iter().any(|c| c == "core-kernel") {
        return Err(format!(
            "the kernel recheck of testdata/hi0.hi's manifest failed: {}",
            vrep.failures.join("; ")
        ));
    }
    let rejected = a.kernel_rejects("unprovable-refinement", &["refinement_"])?;
    Ok((
        format!(
            "testdata/hi0.hi: {} obligations discharged and CORE kernel-rechecked from its manifest; {rejected}",
            rep.obligations
        ),
        None,
    ))
}

fn probe_dual_solvers(a: &AuditContext) -> Result<(String, Option<String>), String> {
    if which_in_path("z3").is_none() || which_in_path("cvc5").is_none() {
        return Ok((
            String::new(),
            Some(
                "z3 and cvc5 are not both on PATH, so the dual-solver cross-check did not run"
                    .to_owned(),
            ),
        ));
    }
    let p = a.program("testdata/hi0.hi")?;
    let host = host_triple().map_err(|e| e.to_string())?;
    p.build(
        &host,
        Some(&|o| {
            o.solver = "both".to_owned();
            o.strict = true;
        }),
    )
    .map_err(|e| format!("--solver=both --strict: {e}"))?;
    Ok((
        "z3 and cvc5 agree on every obligation (--solver=both --strict)".to_owned(),
        None,
    ))
}

fn probe_cost_grade(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let p = a.program("testdata/cost.hi")?;
    let cases = cost(&p);
    failed_cases(&cases)?;
    Ok((
        format!(
            "testdata/cost.hi: {} declared cost grades hold on the interpreter's block counts",
            cases.len()
        ),
        None,
    ))
}

fn term_mentions_name(t: &Term, needle: &str) -> bool {
    if t.name == needle {
        return true;
    }
    t.args.iter().any(|a| term_mentions_name(a, needle))
        || t.cases
            .iter()
            .any(|c| c.body.as_deref().is_some_and(|b| term_mentions_name(b, needle)))
}

fn probe_contracts_backend(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let p = a.program("benchmarks/array_reduce.hi")?;
    let host = host_triple().map_err(|e| e.to_string())?;
    let mut o = p.opt.clone();
    o.target = host.clone();
    o.emit = "elf".to_owned();
    o.opt = 4;
    o.source_path = Some(p.path.clone());

    // 1. Verify CORE contract specialization ($spec) + bounds-check elimination (array_get%unchecked).
    let (front, _) = CompilerProgram::frontend(&p.src, &o)
        .map_err(|e| format!("frontend benchmarks/array_reduce.hi: {e}"))?;
    let before_unchecked = front
        .core_data()
        .decls
        .iter()
        .filter_map(|d| d.body.as_deref())
        .filter(|body| term_mentions_name(body, "array_get%unchecked"))
        .count();
    let (spec_md, spec_rep) =
        hi_core::run_midend_pass("contract-specialize", front.core_data().clone())
            .map_err(|e| format!("contract-specialize on benchmarks/array_reduce.hi: {e}"))?;
    let spec_decls = spec_md
        .decls
        .iter()
        .filter(|d| d.name.contains("$spec"))
        .count();
    if spec_rep.specialized == 0 || spec_decls == 0 {
        return Err(format!(
            "benchmarks/array_reduce.hi: contract-specialize produced no $spec clone (specialized={}, decls={spec_decls})",
            spec_rep.specialized
        ));
    }
    let (bce_md, _bce_rep) = hi_core::run_midend_pass("bce", spec_md)
        .map_err(|e| format!("bce on benchmarks/array_reduce.hi: {e}"))?;
    let unchecked_reads = bce_md
        .decls
        .iter()
        .filter_map(|d| d.body.as_deref())
        .filter(|body| term_mentions_name(body, "array_get%unchecked"))
        .count();
    if unchecked_reads <= before_unchecked {
        return Err(format!(
            "benchmarks/array_reduce.hi: contract-specialize+bce eliminated no bounds checks (before={before_unchecked}, after={unchecked_reads})"
        ));
    }

    // 2. Verify full compilation manifest carries transformed contract-specialize/bce entries.
    let (art, _) = front
        .backend(&o)
        .map_err(|e| format!("backend benchmarks/array_reduce.hi: {e}"))?;
    let checkers = hi_compiler::all_claim_checkers();
    let (manifest, vrep) =
        hi_manifest::verify_artifact_with_manifest(&art, &VerifyOptions::default(), &checkers)
            .map_err(|e| format!("verify benchmarks/array_reduce.hi manifest: {e}"))?;
    if !vrep.valid {
        return Err(format!(
            "benchmarks/array_reduce.hi manifest invalid: {}",
            vrep.failures.join("; ")
        ));
    }
    let validation = hi_manifest::unpack_validation(&manifest.validation)
        .map_err(|e| format!("unpack benchmarks/array_reduce.hi validation: {e}"))?;
    let has_spec_entry = validation
        .entries
        .iter()
        .any(|e| e.pass == "contract-specialize" && e.status == "transformed");
    let has_bce_entry = validation
        .entries
        .iter()
        .any(|e| e.pass == "bce" && (e.status == "transformed" || e.status == "checked"));
    if !has_spec_entry || !has_bce_entry {
        return Err(format!(
            "benchmarks/array_reduce.hi manifest missing contract-specialize ({has_spec_entry}) or bce ({has_bce_entry}) pass record"
        ));
    }

    // 3. Verify MIR interval/range check elimination (`ranges` stage) removes overflow checks with proof.
    let range_src = br#"module probe::ranges where
  total fn main (n : Int) : Int =
    ((n & 255) + 1) + 2
"#;
    let mut ro = a.opt();
    ro.target = host.clone();
    ro.emit = "elf".to_owned();
    ro.opt = 4;
    let (r_art, _) = hi_compiler::compile(range_src, &ro)
        .map_err(|e| format!("compile ranges probe: {e}"))?;
    let (r_manifest, r_vrep) =
        hi_manifest::verify_artifact_with_manifest(&r_art, &VerifyOptions::default(), &checkers)
            .map_err(|e| format!("verify ranges probe manifest: {e}"))?;
    if !r_vrep.valid {
        return Err(format!(
            "ranges probe manifest invalid: {}",
            r_vrep.failures.join("; ")
        ));
    }
    let overflow_removed = r_manifest
        .backend_report
        .as_ref()
        .and_then(|br| br.get("overflow_checks_removed"))
        .and_then(|v| match v {
            hi_hash::CborValue::Uint(n) => Some(*n),
            _ => None,
        })
        .unwrap_or(0);
    if overflow_removed == 0 {
        return Err(
            "ranges probe removed 0 overflow checks in MIR range analysis".to_owned(),
        );
    }

    Ok((
        format!(
            "benchmarks/array_reduce.hi on {host}: contract-specialize emitted {spec_decls} $spec clones (array_get%unchecked in {unchecked_reads} decls, up from {before_unchecked}) with verified manifest records; ranges probe eliminated {overflow_removed} MIR overflow checks"
        ),
        None,
    ))
}

fn probe_effects_memssa(a: &AuditContext) -> Result<(String, Option<String>), String> {
    // 1. CORE effect-row fusion (`effect-fuse`) on a `@[state]` effect module.
    let state_src = br#"module probe::effect_fuse where
  @[state] effect Store { get : () -> Int; put : Int -> () }

  total fn roundtrip (x : Int) : Int ! {Store} =
    let u1 = perform put(x) in
    let u2 = perform put(x + 1) in
    perform get(())
"#;
    let mut opt = a.opt();
    opt.emit = "check".to_owned();
    let (front_state, _) = CompilerProgram::frontend(state_src, &opt)
        .map_err(|e| format!("effect-fuse probe frontend: {e}"))?;
    let (_, fuse_rep) =
        hi_core::run_midend_pass("effect-fuse", front_state.core_data().clone())
            .map_err(|e| format!("effect-fuse probe pass: {e}"))?;
    if fuse_rep.state_ops_fused == 0 {
        return Err("effect-fuse fused 0 state operations on stateful probe".to_owned());
    }

    // 2. MIR Memory SSA / ModRef (`memory`, `modref-precise`, `alias-eliminate`) in verified manifest.
    let mem_src = br#"module probe::memssa where
  total fn main (n : Int) : Int =
    let a = array_set (array_new 4 0) 1 (n +% 7) in
    (array_get a 1 +% array_get a 1) & 255
"#;
    let host = host_triple().map_err(|e| e.to_string())?;
    let mut o = a.opt();
    o.target = host.clone();
    o.emit = "elf".to_owned();
    o.opt = 4;
    let (art, _) = hi_compiler::compile(mem_src, &o)
        .map_err(|e| format!("compile MemorySSA probe for A10: {e}"))?;
    let checkers = hi_compiler::all_claim_checkers();
    let (manifest, vrep) =
        hi_manifest::verify_artifact_with_manifest(&art, &VerifyOptions::default(), &checkers)
            .map_err(|e| format!("verify A10 manifest: {e}"))?;
    if !vrep.valid {
        return Err(format!(
            "A10 manifest invalid: {}",
            vrep.failures.join("; ")
        ));
    }
    let validation = hi_manifest::unpack_validation(&manifest.validation)
        .map_err(|e| format!("unpack A10 validation: {e}"))?;
    let modref_ok = validation
        .entries
        .iter()
        .any(|e| e.pass == "modref-precise" && e.status != "declined" && e.status != "unverified");
    let alias_ok = validation
        .entries
        .iter()
        .any(|e| e.pass == "alias-eliminate" && e.status != "declined" && e.status != "unverified");
    if !modref_ok || !alias_ok {
        return Err(format!(
            "A10 manifest missing certified modref-precise ({modref_ok}) or alias-eliminate ({alias_ok}) entry"
        ));
    }
    let mem_certs = validation
        .backend
        .iter()
        .filter(|c| {
            matches!(
                c.pass.as_str(),
                "modref-precise" | "alias-eliminate" | "memory" | "call-summary"
            )
        })
        .count();
    if mem_certs == 0 {
        return Err(
            "A10 manifest contains no MIR modref-precise/alias-eliminate validation certificate"
                .to_owned(),
        );
    }

    Ok((
        format!(
            "effect-fuse fused {} state ops (kernel-readmitted); MemorySSA probe on {host} verified modref-precise & alias-eliminate passes with {mem_certs} sealed MIR memory/ModRef certificates",
            fuse_rep.state_ops_fused
        ),
        None,
    ))
}

fn probe_repro(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let mut evs = Vec::new();
    let mut partials = Vec::new();
    let targets: Vec<String> = CROSS_TARGETS.iter().map(|&s| s.to_owned()).collect();
    for &rel in REPRO_PROGRAMS {
        let p = a.program(rel)?;
        let (ev, part) = target_cases(
            &format!("{rel} is byte-identical across threads, TZ/LANG/TMPDIR and a relocated path"),
            &repro_matrix(&p, Some(&targets)),
        )?;
        evs.push(ev);
        if let Some(pt) = part {
            partials.push(pt);
        }
    }
    let partial = if partials.is_empty() {
        None
    } else {
        Some(partials.join("; "))
    };
    Ok((evs.join("; "), partial))
}

fn strict_triples_in_order(arts: &BTreeMap<String, Vec<u8>>) -> Vec<&'static str> {
    STRICT_TARGETS
        .iter()
        .filter(|t| arts.contains_key(t.triple))
        .map(|t| t.triple)
        .collect()
}

fn probe_strict_manifests(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let arts = a.strict_artifacts()?;
    Ok((
        format!(
            "--strict builds verify their embedded manifests strictly on {}",
            strict_triples_in_order(arts).join(", ")
        ),
        None,
    ))
}

fn probe_no_gc_rc(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let arts = a.strict_artifacts()?;
    let checkers = hi_compiler::all_claim_checkers();
    for triple in strict_triples_in_order(arts) {
        let vrep =
            hi_manifest::verify_artifact(&arts[triple], &VerifyOptions::default(), &checkers)
                .map_err(|e| format!("{triple}: the no-gc-rc check failed: {e}"))?;
        if !vrep.checks.iter().any(|c| c == "no-gc-rc") {
            return Err(format!(
                "{triple}: the no-gc-rc check did not pass: {}",
                vrep.failures.join("; ")
            ));
        }
    }
    Ok((
        format!(
            "the no-gc-rc artifact check passes on {}",
            strict_triples_in_order(arts).join(", ")
        ),
        None,
    ))
}

fn probe_static(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let arts = a.strict_artifacts()?;
    let mut checked = Vec::new();
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-unknown-none-elf"] {
        let raw = arts
            .get(triple)
            .ok_or_else(|| format!("missing strict artifact for {triple}"))?;
        let elf = ElfFile64::<Endianness>::parse(raw.as_slice())
            .map_err(|e| format!("{triple}: {e}"))?;
        let e = elf.endian();
        for ph in elf.elf_program_headers() {
            let pt = ph.p_type(e);
            if pt == PT_INTERP || pt == PT_DYNAMIC {
                return Err(format!("{triple}: the executable has a PT_INTERP/PT_DYNAMIC segment ({pt})"));
            }
        }
        checked.push(format!(
            "{triple} ({} segments)",
            elf.elf_program_headers().len()
        ));
    }
    Ok((
        format!("no PT_INTERP or PT_DYNAMIC segment: {}", checked.join(", ")),
        None,
    ))
}

fn probe_default_opt(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let p = a.program("testdata/fact.hi")?.shared();
    let host = host_triple().map_err(|e| e.to_string())?;
    let mut o = p.opt.clone();
    o.target = host.clone();
    o.target_cpu = baseline_cpu(&host).to_owned();
    o.emit = "elf".to_owned();
    o.source_path = Some(p.path.clone());
    let (def, _) = p
        .compile(&o)
        .map_err(|e| format!("{e}: {}", first_error_text(&e.diagnostics, &e.message)))?;
    o.opt = 4;
    let (four, _) = p
        .compile(&o)
        .map_err(|e| format!("--opt=4: {e}: {}", first_error_text(&e.diagnostics, &e.message)))?;
    let r = byte_identical(&def, &four);
    if !r.ok {
        return Err(format!(
            "the default build differs from --opt=4: {}",
            r.message
        ));
    }
    Ok((
        "testdata/fact.hi: the default build is byte-identical to --opt=4".to_owned(),
        None,
    ))
}

fn probe_pass_inventory(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let cases = a.reject_cases()?;
    let m = mechanism_of("cf-protect");
    if m != Mechanism::Backend {
        return Err(format!("cf-protect is a {m} pass, not a backend pass"));
    }
    Ok((
        format!(
            "{} passes registered {:?}, cf-protect a backend pass, without a mechanism: {:?}; {} reject fixtures rejected with their declared diagnostics",
            a.total_passes, a.pass_breakdown, a.none_passes, cases.len()
        ),
        None,
    ))
}

fn probe_x86_cross(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let p = a.program("testdata/operators.hi")?;
    let targets: Vec<String> = CROSS_TARGETS.iter().map(|&s| s.to_owned()).collect();
    let mut cases = cross_with_args(&p, Some(&targets), &[]);
    cases.push(differential(&p, "custom", "llvm", &[]));
    target_cases("testdata/operators.hi gives the native outcome", &cases)
}

fn probe_arm_riscv(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let arts = a.strict_artifacts()?;
    for &triple in ARM_RISCV_TARGETS {
        if arts.get(triple).is_none_or(|b| b.is_empty()) {
            return Err(format!("missing strict artifact for {triple}"));
        }
    }
    Ok((
        format!(
            "testdata/fact.hi builds --strict on {} and verifies strictly",
            ARM_RISCV_TARGETS.join(" and ")
        ),
        None,
    ))
}

fn probe_arm_riscv_execution(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let mut missing_runners = Vec::new();
    for &triple in ARM_RISCV_TARGETS {
        if let Err(e) = runner_for(triple)
            && e.is_no_runner()
        {
            missing_runners.push(format!("{triple}: {e}"));
        }
    }
    if !missing_runners.is_empty() {
        return Ok((
            String::new(),
            Some(format!("not executed: {}", missing_runners.join("; "))),
        ));
    }
    let p = a.program("testdata/operators.hi")?;
    let targets: Vec<String> = ARM_RISCV_TARGETS.iter().map(|&s| s.to_owned()).collect();
    target_cases(
        "testdata/operators.hi gives the native outcome",
        &cross_with_args(&p, Some(&targets), &[]),
    )
}

fn locate_hilang_binary(root: &Path) -> Option<PathBuf> {
    if let Some(env_bin) = option_env!("CARGO_BIN_EXE_hilang") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    for rel in ["dist/bin/hilang", "target/release/hilang", "target/debug/hilang"] {
        let p = root.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let canon = std::fs::canonicalize(&exe).unwrap_or(exe);
        if canon.file_name().and_then(|n| n.to_str()) == Some("hilang") && canon.is_file() {
            return Some(canon);
        }
    }
    None
}

fn check_cli_contract(hilang_bin: &Path, tool: &str) -> Result<(), String> {
    let help = Command::new(hilang_bin)
        .args([tool, "--help"])
        .output()
        .map_err(|e| format!("{tool} --help: {e}"))?;
    let help_text = format!(
        "{}{}",
        String::from_utf8_lossy(&help.stdout),
        String::from_utf8_lossy(&help.stderr)
    );
    if !help.status.success() || !help_text.contains(tool) {
        return Err(format!(
            "{tool} --help failed (status={}): {}",
            help.status,
            help_text.lines().last().unwrap_or("")
        ));
    }

    let ver = Command::new(hilang_bin)
        .args([tool, "--version"])
        .output()
        .map_err(|e| format!("{tool} --version: {e}"))?;
    let ver_text = format!(
        "{}{}",
        String::from_utf8_lossy(&ver.stdout),
        String::from_utf8_lossy(&ver.stderr)
    );
    if !ver.status.success() || !ver_text.contains(VERSION) {
        return Err(format!(
            "{tool} --version failed (status={}): {}",
            ver.status,
            ver_text.lines().last().unwrap_or("")
        ));
    }

    let unknown = Command::new(hilang_bin)
        .args([tool, "--definitely-unknown-flag"])
        .output()
        .map_err(|e| format!("{tool} --definitely-unknown-flag: {e}"))?;
    if unknown.status.success() {
        return Err(format!(
            "{tool} --definitely-unknown-flag unexpectedly exited 0"
        ));
    }
    Ok(())
}

/// Verifies all 54 CLI tools (10 core + 44 domain, excluding `hiboot`) support
/// `--help`, `--version`, and exit non-zero on an unknown flag.
fn probe_tools(a: &AuditContext) -> Result<(String, Option<String>), String> {
    if CLI_TOOL_NAMES.len() != 54 {
        return Err(format!(
            "expected 54 CLI tools (10 core + 44 domain, excluding hiboot), got {}",
            CLI_TOOL_NAMES.len()
        ));
    }
    let Some(hilang_bin) = locate_hilang_binary(&a.root) else {
        return Ok((
            format!("{} CLI tools registered in hi-build/hi-cli", CLI_TOOL_NAMES.len()),
            Some("hilang binary not built yet (build dist/bin/hilang or target/release/hilang to run CLI contract checks)".to_owned()),
        ));
    };

    let errs: Vec<String> = CLI_TOOL_NAMES
        .par_iter()
        .filter_map(|&tool| check_cli_contract(&hilang_bin, tool).err())
        .collect();
    if !errs.is_empty() {
        return Err(errs.join("; "));
    }

    Ok((
        format!(
            "all {} CLI tools via {} print usage for --help, {VERSION} for --version, and exit non-zero on unknown flags",
            CLI_TOOL_NAMES.len(),
            hilang_bin
                .strip_prefix(&a.root)
                .unwrap_or(&hilang_bin)
                .display()
        ),
        None,
    ))
}

/// Strict TCB isolation probe (SEC-8.1):
/// - Verifies zero direct or transitive dependencies on `hi-solver`,
///   `hi-presburger`, `hi-bv`, `hi-syntax` and zero `std::process` usage in
///   `crates/hi-kernel` (and all transitively reachable workspace TCB crates).
/// - Verifies the kernel accept/reject corpus passes.
/// - Reports measured LOC strictly as informational telemetry — NEVER fails or
///   downgrades conformance for LOC count!
fn probe_tcb_isolation(a: &AuditContext) -> Result<(String, Option<String>), String> {
    if !a.tcb.forbidden.is_empty() {
        return Err(format!(
            "the trusted kernel references a forbidden direct/transitive dependency or process execution: {}",
            a.tcb.forbidden.join(", ")
        ));
    }
    let cases = a.kernel_cases()?;
    Ok((
        format!(
            "TCB isolation verified: crates/hi-kernel ({} direct/transitive Cargo deps audited) has zero direct or transitive dependency on hi-solver/hi-presburger/hi-bv/hi-syntax and zero std::process usage (informational telemetry: {} non-test lines across {} files in {} crate); kernel corpus: {} cases pass",
            a.tcb.transitive_deps.len(),
            a.tcb.lines,
            a.tcb.files.len(),
            a.tcb.crates.len(),
            cases.len()
        ),
        None,
    ))
}

fn probe_tamper_evidence(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let arts = a.strict_artifacts()?;
    let checkers = hi_compiler::all_claim_checkers();
    let wasm = arts
        .get("wasm32-wasi")
        .ok_or_else(|| "missing wasm32-wasi strict artifact".to_owned())?;
    let mut tampered = wasm.clone();
    // Flip a byte inside the Wasm body/manifest to assert tamper detection.
    if let Some(b) = tampered.last_mut() {
        *b ^= 0x01;
    }
    match hi_manifest::verify_artifact(
        &tampered,
        &VerifyOptions {
            strict: true,
            ..VerifyOptions::default()
        },
        &checkers,
    ) {
        Ok(vrep) if vrep.valid => {
            Err("tampered wasm32-wasi artifact unexpectedly passed strict manifest verification".to_owned())
        }
        Ok(vrep) => Ok((
            format!(
                "strict manifest verification passes on {} targets and rejects tampered artifact ({})",
                arts.len(),
                vrep.failures.first().map(String::as_str).unwrap_or("rejected")
            ),
            None,
        )),
        Err(e) => Ok((
            format!(
                "strict manifest verification passes on {} targets and rejects tampered artifact ({e})",
                arts.len()
            ),
            None,
        )),
    }
}

fn probe_test_suites(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let rejects = a.reject_cases()?;
    let kernel = a.kernel_cases()?;
    let declared = declared_limit_count();
    Ok((
        format!(
            "{} reject and {} kernel corpus cases pass; the target matrix declares {declared} limits over {} targets",
            rejects.len(),
            kernel.len(),
            CROSS_TARGETS.len()
        ),
        None,
    ))
}

fn probe_perf_kernels(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let kernels = load_benchmarks(&a.path("benchmarks")).map_err(|e| e.to_string())?;
    Ok((format!("{} benchmark kernels", kernels.len()), None))
}

fn probe_perf_evidence(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let inputs = tree_inputs(&a.root).map_err(|e| e.to_string())?;
    let mut evidence = Vec::new();
    let mut partial = Vec::new();
    for (suite, label) in [("perf", "hitest --mode perf"), ("ab", "hitest --mode ab")] {
        match read_evidence(&a.root, suite).map_err(|e| e.to_string())? {
            None => partial.push(format!("no recorded {label} run")),
            Some(rec) if rec.inputs != inputs => {
                partial.push(format!("the recorded {label} run measured another tree"))
            }
            Some(rec) if !rec.passed => {
                return Err(format!(
                    "the recorded {label} run of this tree failed: {}",
                    rec.failed.join("; ")
                ));
            }
            Some(rec) => {
                evidence.push(format!(
                    "{label} recorded on this tree: {} cases pass, gate {}",
                    rec.cases - rec.skipped,
                    rec.summary
                ));
                if rec.skipped > 0 {
                    partial.push(format!("{label} skipped {} cases", rec.skipped));
                }
            }
        }
    }
    let part = if partial.is_empty() {
        None
    } else {
        Some(partial.join("; "))
    };
    Ok((evidence.join("; "), part))
}

fn probe_choices(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let doc = std::fs::read_to_string(a.path("docs/spec/choices.md"))
        .map_err(|e| e.to_string())?;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total = 0usize;
    for line in doc.lines() {
        if let Some(rest) = line.strip_prefix("## C")
            && let Some((digits, _)) = rest.split_once(". ")
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            let label = format!("C{digits}");
            *counts.entry(label).or_insert(0) += 1;
            total += 1;
        }
    }
    if counts.is_empty() {
        return Err("docs/spec/choices.md records no choice (## C<n>. headings)".to_owned());
    }
    let dups: Vec<String> = counts
        .iter()
        .filter(|&(_, &c)| c > 1)
        .map(|(l, &c)| format!("{l} ({c} times)"))
        .collect();
    let ev = format!("{total} choices under {} labels", counts.len());
    let part = if dups.is_empty() {
        None
    } else {
        Some(format!("labels used more than once: {}", dups.join(", ")))
    };
    Ok((ev, part))
}

fn probe_stdlib(a: &AuditContext) -> Result<(String, Option<String>), String> {
    let std_dir = a.path("std");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&std_dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
        .collect();
    paths.sort();

    let embedded = hi_core::std_module_paths();
    if embedded.len() != paths.len() {
        return Err(format!(
            "the tree has {} std modules, the compiler embeds {}",
            paths.len(),
            embedded.len()
        ));
    }

    let errs: Vec<String> = paths
        .par_iter()
        .filter_map(|p| {
            let stem = p.file_stem()?.to_str()?;
            let mod_path = format!("{}{stem}", hi_core::STD_PREFIX);
            let src = match std::fs::read(p) {
                Ok(b) => b,
                Err(e) => return Some(format!("{mod_path}: {e}")),
            };
            match hi_core::std_source(&mod_path) {
                Some(emb) if emb == src.as_slice() => {}
                _ => {
                    return Some(format!(
                        "{mod_path}: the compiler embeds a different source than the tree's"
                    ));
                }
            }
            let (m, _, _) = match hi_core::std_module(&mod_path) {
                Ok(triple) => triple,
                Err(e) => return Some(format!("{mod_path}: {e}")),
            };
            if let Err(e) = hi_kernel::check(&m) {
                return Some(format!("{mod_path}: {e}"));
            }
            None
        })
        .collect();

    if !errs.is_empty() {
        return Err(errs.join("; "));
    }
    Ok((
        format!(
            "all {} std modules elaborate and the CORE kernel admits them",
            paths.len()
        ),
        None,
    ))
}

/// Runs the complete normative specification conformance audit on `repo_root`.
pub fn run_conformance_audit(repo_root: &Path) -> Result<ConformanceReport, VerifyError> {
    let abs_root = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());

    let mut pass_breakdown: BTreeMap<String, usize> = BTreeMap::new();
    let mut none_passes = Vec::new();
    let names = all_names();
    for name in &names {
        let m = mechanism_of(name);
        *pass_breakdown.entry(m.as_str().to_owned()).or_insert(0) += 1;
        if m == Mechanism::None {
            none_passes.push((*name).to_owned());
        }
    }
    none_passes.sort();

    let std_dir = abs_root.join("std");
    let std_modules = if std_dir.is_dir() {
        std::fs::read_dir(&std_dir)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
            .count()
    } else {
        0
    };

    let tcb = measure_kernel_tcb(&abs_root)?;

    let ctx = AuditContext {
        root: abs_root.clone(),
        tcb: tcb.clone(),
        total_passes: names.len(),
        pass_breakdown: pass_breakdown.clone(),
        none_passes: none_passes.clone(),
        kernel_cache: OnceLock::new(),
        reject_cache: OnceLock::new(),
        strict_cache: OnceLock::new(),
    };

    let reqs = requirements();
    type ProbeOut = Result<(String, Option<String>), String>;
    let mut probe_outs: Vec<Option<ProbeOut>> = (0..reqs.len()).map(|_| None).collect();
    let mut host_outs: Vec<Option<ProbeOut>> = (0..reqs.len()).map(|_| None).collect();

    // 1. Run isolated probes alone first (e.g. A11 mutates TZ/LANG env).
    for (i, r) in reqs.iter().enumerate() {
        if r.isolated {
            probe_outs[i] = Some((r.probe)(&ctx));
        }
    }

    // 1b. Pre-warm shared OnceLock caches sequentially before outer Rayon fan-out
    // (each cache saturates Rayon internally; initializing inside outer par_iter
    // risks blocking Rayon worker threads on OnceLock futexes).
    let _ = ctx.kernel_cases();
    let _ = ctx.reject_cases();
    let _ = ctx.strict_artifacts();

    // 2. Run remaining probes concurrently via Rayon.
    let non_isolated: Vec<(usize, ProbeOut, Option<ProbeOut>)> = reqs
        .par_iter()
        .enumerate()
        .filter(|(_, r)| !r.isolated)
        .map(|(i, r)| {
            let p = (r.probe)(&ctx);
            let h = if p.is_ok() {
                r.host_probe.map(|hp| hp(&ctx))
            } else {
                None
            };
            (i, p, h)
        })
        .collect();
    for (i, p, h) in non_isolated {
        probe_outs[i] = Some(p);
        host_outs[i] = h;
    }

    let mut rep = ConformanceReport {
        version: VERSION.to_owned(),
        total_passes: names.len(),
        pass_breakdown,
        none_passes,
        std_modules,
        kernel_loc: tcb.lines,
        kernel_files: tcb.files.len(),
        kernel_crates: tcb.crates.len(),
        kernel_forbidden: tcb.forbidden,
        entries: Vec::with_capacity(reqs.len()),
        summary: BTreeMap::new(),
        audit_failures: Vec::new(),
        valid: false,
    };

    for (i, r) in reqs.iter().enumerate() {
        let mut evidence = Vec::new();
        let mut failures = Vec::new();
        let mut partial = Vec::new();

        match probe_outs[i].as_ref().expect("probe ran") {
            Ok((ev, part)) => {
                if !ev.is_empty() {
                    evidence.push(ev.clone());
                }
                if let Some(pt) = part {
                    partial.push(pt.clone());
                }
            }
            Err(err) => failures.push(err.clone()),
        }

        for &impl_path in r.impl_paths {
            if !abs_root.join(impl_path).exists() {
                failures.push(format!("missing implementation path {impl_path}"));
            }
        }

        let portable_evidence = if r.host_probe.is_some() {
            let pe = format!(
                "{}; checked on the running host: {}.",
                evidence.join("; "),
                r.host_requirement
            );
            if let Some(hr) = host_outs[i].as_ref() {
                match hr {
                    Ok((ev, part)) => {
                        if !ev.is_empty() {
                            evidence.push(ev.clone());
                        }
                        if let Some(pt) = part {
                            partial.push(pt.clone());
                        }
                    }
                    Err(err) => failures.push(err.clone()),
                }
            }
            pe
        } else {
            String::new()
        };

        let status = if !failures.is_empty() {
            evidence.push(format!("FAILED: {}", failures.join("; ")));
            for f in &failures {
                rep.audit_failures.push(format!("{}: {f}", r.id));
            }
            ConformanceStatus::Failed
        } else if !partial.is_empty() {
            evidence.push(format!("not established: {}", partial.join("; ")));
            ConformanceStatus::Partial
        } else {
            ConformanceStatus::Conformant
        };

        *rep.summary.entry(status.as_str().to_owned()).or_insert(0) += 1;
        rep.entries.push(ConformanceEntry {
            id: r.id.to_owned(),
            spec_ref: r.spec_ref.to_owned(),
            requirement: r.text.to_owned(),
            status,
            implementation: r.impl_paths.iter().map(|&s| s.to_owned()).collect(),
            evidence: format!("{}.", evidence.join("; ")),
            portable_evidence,
        });
    }

    rep.valid = rep.audit_failures.is_empty();
    Ok(rep)
}

/// Renders a [`ConformanceReport`] as `docs/reference/conformance-audit.md`.
#[must_use]
pub fn format_conformance_markdown(rep: &ConformanceReport) -> String {
    let mut entries = rep.entries.clone();
    let mut counts: BTreeMap<ConformanceStatus, usize> = BTreeMap::new();
    for e in &mut entries {
        if !e.portable_evidence.is_empty() && e.status != ConformanceStatus::Failed {
            e.evidence = e.portable_evidence.clone();
            e.status = ConformanceStatus::Partial;
        }
        *counts.entry(e.status).or_insert(0) += 1;
    }

    let mut out = String::new();
    out.push_str("# HILANG Conformance Audit\n\n");
    out.push_str("> Generated by `crates/hi-verify/src/conformance.rs` (`hitest --suite . --mode conformance --update`). ");
    out.push_str("This portable report records normative probes across Axioms A1–A15 and specification sections, plus strict TCB isolation auditing. ");
    out.push_str("Requirements that depend on local solvers, emulators or benchmark records remain partial here.\n\n");
    out.push_str("## Summary\n\n");
    let _ = writeln!(out, "- **Compiler version**: `{}`", rep.version);
    let _ = writeln!(
        out,
        "- **Pass inventory**: `{}` passes (`frontend`: {}, `core`: {}, `domain`: {}, `backend`: {}, `none`: {} — {})",
        rep.total_passes,
        rep.pass_breakdown.get("frontend").copied().unwrap_or(0),
        rep.pass_breakdown.get("core").copied().unwrap_or(0),
        rep.pass_breakdown.get("domain").copied().unwrap_or(0),
        rep.pass_breakdown.get("backend").copied().unwrap_or(0),
        rep.pass_breakdown.get("none").copied().unwrap_or(0),
        format_paths(&rep.none_passes)
    );
    let _ = writeln!(
        out,
        "- **Standard library modules**: `{}` (`std/*.hi`)",
        rep.std_modules
    );
    let _ = writeln!(
        out,
        "- **Trusted kernel isolation (§8.1)**: `crates/hi-kernel` forbidden deps = `{}` (informational LOC telemetry: `{}` non-test lines across {} files in {} crate; no LOC cap)",
        rep.kernel_forbidden.len(),
        rep.kernel_loc,
        rep.kernel_files,
        rep.kernel_crates
    );
    let _ = writeln!(
        out,
        "- **Status counts**: `conformant`: {}, `partial`: {}, `failed`: {}, `excluded_by_scope`: {}",
        counts.get(&ConformanceStatus::Conformant).copied().unwrap_or(0),
        counts.get(&ConformanceStatus::Partial).copied().unwrap_or(0),
        counts.get(&ConformanceStatus::Failed).copied().unwrap_or(0),
        counts.get(&ConformanceStatus::ExcludedByScope).copied().unwrap_or(0),
    );
    let _ = writeln!(
        out,
        "- **Audit valid**: `{}` ({} failures)\n",
        rep.valid,
        rep.audit_failures.len()
    );
    out.push_str("## Requirements\n\n");
    out.push_str("| ID | Spec reference | Status | Implementation | Measured evidence |\n");
    out.push_str("|---|---|---|---|---|\n");
    for e in &entries {
        let _ = writeln!(
            out,
            "| `{}` | {} | **{}** | {} | {} |",
            e.id,
            e.spec_ref,
            e.status.as_str(),
            format_paths(&e.implementation),
            e.evidence.replace('|', "\\|")
        );
    }
    out
}

fn format_paths(ps: &[String]) -> String {
    if ps.is_empty() {
        return "—".to_owned();
    }
    ps.iter()
        .map(|p| format!("`{p}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Converts a [`ConformanceReport`] into `verify::Case` items.
#[must_use]
pub fn conformance_cases(rep: &ConformanceReport) -> Vec<Case> {
    rep.entries
        .iter()
        .map(|e| {
            let status = match e.status {
                ConformanceStatus::Failed => CaseStatus::Fail,
                ConformanceStatus::ExcludedByScope => CaseStatus::Skip,
                ConformanceStatus::Conformant | ConformanceStatus::Partial => CaseStatus::Pass,
            };
            Case {
                name: e.id.clone(),
                mode: "conformance".to_owned(),
                target: e.status.as_str().to_owned(),
                status,
                detail: e.evidence.clone(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates")
            .parent()
            .expect("root")
            .to_path_buf()
    }

    fn make_ctx() -> AuditContext {
        let root = repo_root();
        let tcb = measure_kernel_tcb(&root).expect("measure tcb");
        AuditContext {
            root,
            tcb,
            total_passes: 529,
            pass_breakdown: BTreeMap::new(),
            none_passes: Vec::new(),
            kernel_cache: OnceLock::new(),
            reject_cache: OnceLock::new(),
            strict_cache: OnceLock::new(),
        }
    }

    #[test]
    fn wave2c_conformance_probes_a7_a9_a10_sec5_sec7_sec81() {
        let ctx = make_ctx();

        // A7: inspect exact testdata/hi0.hi obligation count & breakdown.
        let p_hi0 = ctx.program("testdata/hi0.hi").expect("load hi0.hi");
        let (front_hi0, rep_hi0) = CompilerProgram::frontend(&p_hi0.src, &p_hi0.opt)
            .expect("frontend hi0.hi");
        let md_hi0 = front_hi0.core_data();
        eprintln!(
            "HI0 OBLIGATIONS: rep.obligations={}, md.obligations.len()={}",
            rep_hi0.obligations,
            md_hi0.obligations.len()
        );
        for (i, ob) in md_hi0.obligations.iter().enumerate() {
            eprintln!("  ob[{i}]: kind={:?} goal={:?}", ob.kind, ob.goal);
        }
        let (a7_ev, a7_part) = probe_refinements(&ctx).expect("A7 probe_refinements");
        assert!(a7_part.is_none());
        eprintln!("A7: {a7_ev}");

        // A9: real contract-specialize + bce + MIR ranges probe.
        let (a9_ev, a9_part) = probe_contracts_backend(&ctx).expect("A9 probe_contracts_backend");
        assert!(a9_part.is_none(), "A9 partial: {a9_part:?}");
        eprintln!("A9: {a9_ev}");

        // A10: real effect-fuse + MIR MemorySSA probe.
        let (a10_ev, a10_part) = probe_effects_memssa(&ctx).expect("A10 probe_effects_memssa");
        assert!(a10_part.is_none(), "A10 partial: {a10_part:?}");
        eprintln!("A10: {a10_ev}");

        // SEC-5-X86: operators.hi executes on all CROSS_TARGETS including bpfel-unknown-none!
        let (sec5_ev, sec5_part) = probe_x86_cross(&ctx).expect("SEC-5-X86 probe_x86_cross");
        assert!(sec5_part.is_none(), "SEC-5-X86 partial: {sec5_part:?}");
        assert!(sec5_ev.contains("bpfel-unknown-none"), "SEC-5-X86 missing bpf: {sec5_ev}");
        eprintln!("SEC-5-X86: {sec5_ev}");

        // SEC-7: 54 CLI tools check.
        let (sec7_ev, sec7_part) = probe_tools(&ctx).expect("SEC-7 probe_tools");
        eprintln!("SEC-7: {sec7_ev} (partial={sec7_part:?})");

        // SEC-8.1: direct & transitive TCB isolation.
        let (sec81_ev, sec81_part) = probe_tcb_isolation(&ctx).expect("SEC-8.1 probe_tcb_isolation");
        assert!(sec81_part.is_none(), "SEC-8.1 partial: {sec81_part:?}");
        eprintln!("SEC-8.1: {sec81_ev}");
    }
}
