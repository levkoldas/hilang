//! `hi-verify` — State-of-the-art, Rayon-parallelized Verification Harness for HILANG.
//!
//! Provides all 16 verification modes (`unit`, `golden`, `cross`, `matrix`,
//! `differential`, `property`, `fuzz`, `metamorphic`, `repro`, `kernel`,
//! `reject`, `cost`, `ab`, `perf`, `conformance`, `all`) plus the 4 foundational
//! + 44 specialized `domains` verification suite:
//! - [`run`]: `SuiteConfig`, `SuiteReport`, `Mode`, and `run_suite`.
//! - [`golden`]: Native/eBPF `.golden` sidecar comparison and update.
//! - [`cross`]: Rayon-parallel cross-target execution (`x86_64`, freestanding
//!   `hi-emu`, eBPF `hi-emu`, WASI `node`/`hi-encode`, AArch64/RISC-V
//!   `qemu-user`/`hi-manifest`), host CPU levels, LLVM differential, and MIR
//!   interpreter matrix.
//! - [`property`]: `@[property]` PCG + boundary generator, interpreter/native
//!   agreement, and 64-round counterexample shrinking.
//! - [`fuzz`]: `--profile-generate` coverage-guided fuzzing loop with 6 integer
//!   mutators and documented trap handling (70–76).
//! - [`metamorphic`]: `--opt=0..=4`, `let`-introduction, branch inversion, and
//!   dead `total fn` insertion.
//! - [`repro`]: Axiom A11 byte-identical build reproducibility across Rayon
//!   thread counts (1 vs 4), `TZ`/`LANG`, and relocated paths.
//! - [`kernel`] & [`reject`]: Rayon-parallel kernel accept/reject corpus and
//!   `// expect-error:` fixture validation.
//! - [`cost`]: Declared `[N]` cost grade checks against MIR interpreter steps.
//! - [`perf`] & [`evidence`]: 12-pass backend A/B ablation, comparative
//!   benchmarks against `clang`/`gcc`/`rustc`/`llvm`, and tree-bound evidence JSON.
//! - [`tcb`] & [`conformance`]: Strict TCB Cargo/source isolation audit for
//!   `crates/hi-kernel` (with informational LOC telemetry only — no LOC cap) and
//!   normative probes for Axioms A1–A15 and specification sections.
//! - [`domains`]: 4 foundational suites (`parse`, `check`, `codegen`,
//!   `validation`) + all 44 domain checks/reports via `hi-domains`.

pub mod conformance;
pub mod cost;
pub mod cross;
pub mod domains;
pub mod error;
pub mod evidence;
pub mod exec;
pub mod fuzz;
pub mod golden;
pub mod kernel;
pub mod metamorphic;
pub mod perf;
pub mod property;
pub mod reject;
pub mod repro;
pub mod run;
pub mod source;
pub mod tcb;

pub use conformance::{
    ConformanceEntry, ConformanceReport, ConformanceStatus, conformance_cases,
    format_conformance_markdown, run_conformance_audit,
};
pub use cost::{COST_FUEL, cost};
pub use cross::{
    CROSS_TARGETS, Capability, classify_limit_error, cross, cross_cpu_levels, cross_with_args,
    declared_limit_count, differential, differential_matrix, host_cpu_levels, is_bpf_only_error,
    is_llvm_skippable, target_lacks, target_limits,
};
pub use domains::{
    DOMAIN_SUITES, DomainSuiteResult, DomainSuiteSpec, FOUNDATIONAL_SUITES, run_domain_suites,
};
pub use error::{Case, CaseStatus, Outcome, VerifyError};
pub use evidence::{
    EVIDENCE_DIR, EvidenceRecord, EvidenceRun, read_evidence, start_evidence, tree_inputs,
};
pub use exec::{
    DEFAULT_RUN_TIMEOUT, Runner, TempDir, WASI_SHIM, WASI_THREADS_SHIM, host_triple, run_binary,
    run_binary_for, runner_for, which_in_path,
};
pub use fuzz::{FUZZ_TIMEOUT, PROFILE_MAGIC, fuzz, parse_coverage};
pub use golden::{golden, golden_path, read_golden};
pub use kernel::kernel_corpus;
pub use metamorphic::metamorphic;
pub use perf::{
    AB_PASSES, AB_SAMPLES, ABDelta, ABReport, BenchKernel, Measurement, PerfReport, ab_cases,
    elf_function_sizes, elf_text_size, format_benchstat, load_benchmarks, perf_cases,
    run_comparative_perf, run_pass_ab, same_benchmark_image,
};
pub use property::{BOUNDARY_INTS, PROPERTY_FUEL, properties};
pub use reject::{
    EXPECT_PREFIX, Expectation, check_rejection, declares_rejection, parse_expectation, reject,
    reject_suite,
};
pub use repro::{ReproResult, byte_identical, repro, repro_case, repro_matrix};
pub use run::{CORE_MODES, Mode, SuiteConfig, SuiteReport, run_suite};
pub use source::{
    BPF_TRIPLE, Edit, Program, SourceFile, apply_edits, baseline_cpu, decl_indent, entry_admits,
    entry_decl, first_error_diag, first_error_text, format_diag, has_attr, int_literal,
    is_entry_name, is_program, load_sources, param_kind, parse_int_literal, parse_source,
    program_roots, runtime_binders, with_entry,
};
pub use tcb::{
    FORBIDDEN_KERNEL_CRATES, FORBIDDEN_KERNEL_PATHS, TrustedBase, measure_kernel_tcb,
};
