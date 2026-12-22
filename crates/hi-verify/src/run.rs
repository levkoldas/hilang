//! Unified verification suite runner (`SuiteConfig`, `SuiteReport`, `Mode`,
//! `run_suite`) orchestrating all 16 modes plus the `domains` suite with Rayon
//! parallelism across fixtures.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use hi_compiler::Options;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conformance::{
    conformance_cases, format_conformance_markdown, run_conformance_audit,
};
use crate::cost::cost;
use crate::cross::{cross, differential, differential_matrix};
use crate::domains::{DomainSuiteResult, run_domain_suites};
use crate::error::{Case, CaseStatus, VerifyError};
use crate::fuzz::fuzz;
use crate::golden::golden;
use crate::kernel::kernel_corpus;
use crate::metamorphic::metamorphic;
use crate::perf::{ab_cases, perf_cases};
use crate::property::properties;
use crate::reject::{declares_rejection, reject_suite};
use crate::repro::repro_case;
use crate::source::{
    Program, SourceFile, first_error_text, is_program, load_sources, program_roots,
};

/// All 16 verification modes supported by `hi-verify`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Unit,
    Golden,
    Cross,
    Matrix,
    Differential,
    Property,
    Fuzz,
    Metamorphic,
    Repro,
    Kernel,
    Reject,
    Cost,
    Ab,
    Perf,
    Conformance,
    /// Runs the 7 core modes: `unit`, `property`, `golden`, `kernel`, `reject`, `differential`, `cost`.
    All,
}

/// The 7 core verification modes run by [`Mode::All`].
pub const CORE_MODES: &[Mode] = &[
    Mode::Unit,
    Mode::Property,
    Mode::Golden,
    Mode::Kernel,
    Mode::Reject,
    Mode::Differential,
    Mode::Cost,
];

impl Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Golden => "golden",
            Self::Cross => "cross",
            Self::Matrix => "matrix",
            Self::Differential => "differential",
            Self::Property => "property",
            Self::Fuzz => "fuzz",
            Self::Metamorphic => "metamorphic",
            Self::Repro => "repro",
            Self::Kernel => "kernel",
            Self::Reject => "reject",
            Self::Cost => "cost",
            Self::Ab => "ab",
            Self::Perf => "perf",
            Self::Conformance => "conformance",
            Self::All => "all",
        }
    }

    /// Expands `self` into the set of concrete active modes.
    #[must_use]
    pub fn expand(self) -> BTreeSet<Mode> {
        let mut set = BTreeSet::new();
        if self == Self::All {
            for &m in CORE_MODES {
                set.insert(m);
            }
        } else {
            set.insert(self);
        }
        set
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Mode {
    type Err = VerifyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "unit" => Ok(Self::Unit),
            "golden" => Ok(Self::Golden),
            "cross" => Ok(Self::Cross),
            "matrix" => Ok(Self::Matrix),
            "differential" => Ok(Self::Differential),
            "property" => Ok(Self::Property),
            "fuzz" => Ok(Self::Fuzz),
            "metamorphic" => Ok(Self::Metamorphic),
            "repro" => Ok(Self::Repro),
            "kernel" => Ok(Self::Kernel),
            "reject" => Ok(Self::Reject),
            "cost" => Ok(Self::Cost),
            "ab" => Ok(Self::Ab),
            "perf" => Ok(Self::Perf),
            "conformance" => Ok(Self::Conformance),
            "all" => Ok(Self::All),
            other => Err(VerifyError::InvalidMode(other.to_owned())),
        }
    }
}

/// Complete configuration for executing a verification suite.
#[derive(Debug, Clone)]
pub struct SuiteConfig {
    /// Suite directory or single `.hi` file.
    pub suite: PathBuf,
    /// Verification mode to execute.
    pub mode: Mode,
    /// Explicit cross target triples (`None` uses default `CROSS_TARGETS`).
    pub cross_targets: Option<Vec<String>>,
    /// Optional explicit kernel corpus directory (`accept/` + `reject/`).
    pub kernel_corpus: Option<PathBuf>,
    /// Deterministic PRNG seed for `property` and `fuzz` modes.
    pub seed: u64,
    /// Number of admitted inputs per `@[property]` function (default 100).
    pub property_cases: usize,
    /// Number of mutation iterations in `fuzz` mode (default 64).
    pub fuzz_iterations: usize,
    /// Number of timing samples in `perf` mode (default 5).
    pub perf_samples: usize,
    /// Updates `.golden` sidecars (in `golden`) or `docs/reference/conformance-audit.md` (in `conformance`).
    pub update: bool,
    /// Runs the 4 foundational + 44 specialized domain suites over positive sources.
    pub domains: bool,
    /// Optional path to write the JSON domain suites manifest.
    pub domain_out: Option<PathBuf>,
    /// Base compiler options (solver, module paths, opt level, etc.).
    pub compiler_options: Options,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            suite: PathBuf::from("testdata"),
            mode: Mode::All,
            cross_targets: None,
            kernel_corpus: None,
            seed: 1,
            property_cases: 100,
            fuzz_iterations: 64,
            perf_samples: 5,
            update: false,
            domains: false,
            domain_out: None,
            compiler_options: Options {
                solver: "kernel".to_owned(),
                ..Options::default()
            },
        }
    }
}

/// Structured summary report returned by [`run_suite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteReport {
    pub mode: Mode,
    pub cases: Vec<Case>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domain_suites: Vec<DomainSuiteResult>,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
}

impl SuiteReport {
    /// Returns `true` when zero test cases and zero domain suites failed.
    #[must_use]
    pub fn ok(&self) -> bool {
        self.failed == 0
    }
}

/// Executes the verification suite specified by `config` with Rayon parallelism
/// across fixtures.
pub fn run_suite(config: &SuiteConfig) -> Result<SuiteReport, VerifyError> {
    let meta = std::fs::metadata(&config.suite)?;
    let root = if meta.is_dir() {
        config.suite.clone()
    } else {
        config
            .suite
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };

    let mut opt = config.compiler_options.clone();
    opt.explain = false;
    if !opt.module_paths.contains(&root) {
        opt.module_paths.push(root.clone());
    }

    let mut modes = config.mode.expand();
    if config.cross_targets.is_some() {
        modes.insert(Mode::Cross);
    }

    let corpus_dir = match &config.kernel_corpus {
        Some(c) => c.clone(),
        None => {
            if config.suite.join("accept").is_dir() {
                config.suite.clone()
            } else {
                config.suite.join("kernel")
            }
        }
    };
    let corpus_abs = std::fs::canonicalize(&corpus_dir).unwrap_or_else(|_| corpus_dir.clone());

    let reject_dir = if root.file_name().and_then(|n| n.to_str()) == Some("reject") {
        root.clone()
    } else {
        root.join("reject")
    };
    let reject_abs = std::fs::canonicalize(&reject_dir).unwrap_or_else(|_| reject_dir.clone());

    let run_programs = [
        Mode::Golden,
        Mode::Cross,
        Mode::Matrix,
        Mode::Fuzz,
        Mode::Metamorphic,
        Mode::Repro,
        Mode::Cost,
        Mode::Differential,
    ]
    .iter()
    .any(|m| modes.contains(m));
    let needs_positive = modes.contains(&Mode::Unit) || modes.contains(&Mode::Property) || run_programs;

    let mut positive_srcs: Vec<SourceFile> = Vec::new();
    let mut reject_srcs: Vec<SourceFile> = Vec::new();
    let mut declared_rejects: Vec<SourceFile> = Vec::new();

    if needs_positive || modes.contains(&Mode::Reject) || config.domains {
        let all_srcs = load_sources(std::slice::from_ref(&config.suite))?;
        for s in all_srcs {
            let abs = std::fs::canonicalize(&s.path).unwrap_or_else(|_| s.path.clone());
            if abs.starts_with(&corpus_abs) && corpus_dir.is_dir() {
                continue;
            }
            let in_reject_dir = abs.starts_with(&reject_abs) && reject_dir.is_dir();
            if in_reject_dir || declares_rejection(&s.data) {
                if !in_reject_dir {
                    declared_rejects.push(s.clone());
                }
                reject_srcs.push(s);
                continue;
            }
            positive_srcs.push(s);
        }
    }

    let root_paths: BTreeSet<PathBuf> = if run_programs {
        program_roots(&positive_srcs)?
            .into_iter()
            .map(|s| s.path)
            .collect()
    } else {
        BTreeSet::new()
    };

    let mut cases: Vec<Case> = Vec::new();

    // 1. Positive sources: Rayon-parallel frontend + per-fixture verification modes.
    if needs_positive {
        let has_repro = modes.contains(&Mode::Repro);
        let checked_items: Vec<(Vec<Case>, Option<Program>)> = positive_srcs
            .par_iter()
            .map(|s| {
                let mut local_cases = Vec::new();
                let is_root = root_paths.contains(&s.path);
                let base_prog = Program::new(s.path.clone(), s.data.clone(), opt.clone());
                let checked = base_prog.checked();
                let (prog, ob_count) = match checked {
                    Ok((p, rep)) => {
                        if modes.contains(&Mode::Unit) {
                            local_cases.push(Case::pass(
                                s.path.to_string_lossy().into_owned(),
                                "unit",
                                "",
                                format!("{} obligations", rep.obligations),
                            ));
                        }
                        (p, rep.obligations)
                    }
                    Err(err) => {
                        local_cases.push(Case::fail(
                            s.path.to_string_lossy().into_owned(),
                            "unit",
                            "",
                            first_error_text(&err.diagnostics, &err.message),
                        ));
                        return (local_cases, None);
                    }
                };
                let _ = ob_count;

                if modes.contains(&Mode::Property) {
                    local_cases.extend(properties(&prog, config.property_cases, config.seed));
                }

                if !is_root || !is_program(&s.data) {
                    return (local_cases, None);
                }

                if modes.contains(&Mode::Golden) {
                    local_cases.extend(golden(&prog, config.update));
                }
                if modes.contains(&Mode::Cross) {
                    local_cases.extend(cross(&prog, config.cross_targets.as_deref()));
                }
                if modes.contains(&Mode::Matrix) {
                    local_cases.extend(differential_matrix(&prog, &[]));
                }
                if modes.contains(&Mode::Fuzz) {
                    local_cases.extend(fuzz(&prog, config.fuzz_iterations, config.seed));
                }
                if modes.contains(&Mode::Metamorphic) {
                    local_cases.extend(metamorphic(&prog));
                }
                if modes.contains(&Mode::Cost) {
                    local_cases.extend(cost(&prog));
                }
                if modes.contains(&Mode::Differential) {
                    local_cases.push(differential(&prog, "custom", "llvm", &[]));
                }

                let repro_prog = has_repro.then_some(prog);
                (local_cases, repro_prog)
            })
            .collect();

        let mut repro_queue = Vec::new();
        for (lc, rp) in checked_items {
            cases.extend(lc);
            if let Some(p) = rp {
                repro_queue.push(p);
            }
        }
        // Run `repro` sequentially so TZ/LANG env checks don't contend.
        for p in repro_queue {
            cases.extend(repro_case(&p));
        }
    }

    // 2. Reject suite (Rayon-parallel).
    let reject_run: &[SourceFile] = if modes.contains(&Mode::Reject) {
        &reject_srcs
    } else if needs_positive {
        &declared_rejects
    } else {
        &[]
    };
    if !reject_run.is_empty() {
        let fixtures: Vec<Program> = reject_run
            .iter()
            .map(|s| Program::new(s.path.clone(), s.data.clone(), opt.clone()))
            .collect();
        cases.extend(reject_suite(&fixtures));
    }

    // 3. Kernel corpus (Rayon-parallel).
    if modes.contains(&Mode::Kernel) {
        if corpus_dir.is_dir() {
            cases.extend(kernel_corpus(&corpus_dir, &opt)?);
        } else if config.kernel_corpus.is_some() {
            return Err(VerifyError::msg(format!(
                "kernel corpus {} is not a directory",
                corpus_dir.display()
            )));
        }
    }

    // 4. Comparative perf & per-pass A/B ablation.
    let bench_dir = if config.suite.join("benchmarks").is_dir() {
        config.suite.join("benchmarks")
    } else {
        config.suite.clone()
    };
    if modes.contains(&Mode::Perf) {
        cases.extend(perf_cases(&bench_dir, config.perf_samples));
    }
    if modes.contains(&Mode::Ab) {
        cases.extend(ab_cases(&bench_dir));
    }

    // 5. Normative conformance audit.
    if modes.contains(&Mode::Conformance) {
        let repo = if config.suite.join("Cargo.toml").is_file() {
            config.suite.clone()
        } else {
            PathBuf::from(".")
        };
        let rep = run_conformance_audit(&repo)?;
        if config.update {
            let out_path = repo.join("docs/reference/conformance-audit.md");
            hi_build::write_atomic(&out_path, format_conformance_markdown(&rep).as_bytes(), 0o644)
                .map_err(|e| VerifyError::msg(e.to_string()))?;
        }
        cases.extend(conformance_cases(&rep));
    }

    // 6. Optional foundational + 44 domain suites.
    let domain_suites = if config.domains {
        let ds = run_domain_suites(&positive_srcs, &opt);
        if let Some(out_path) = &config.domain_out {
            let payload = serde_json::json!({ "suites": &ds });
            let mut bytes = serde_json::to_string_pretty(&payload)?;
            bytes.push('\n');
            hi_build::write_atomic(out_path, bytes.as_bytes(), 0o644)
                .map_err(|e| VerifyError::msg(e.to_string()))?;
        }
        ds
    } else {
        Vec::new()
    };

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut skipped = 0usize;
    for c in &cases {
        match c.status {
            CaseStatus::Pass => passed += 1,
            CaseStatus::Fail => failed += 1,
            CaseStatus::Skip => skipped += 1,
        }
    }
    for d in &domain_suites {
        match d.status {
            CaseStatus::Pass => passed += 1,
            CaseStatus::Fail => failed += 1,
            CaseStatus::Skip => skipped += 1,
        }
    }

    Ok(SuiteReport {
        mode: config.mode,
        cases,
        domain_suites,
        passed,
        failed,
        skipped,
    })
}
