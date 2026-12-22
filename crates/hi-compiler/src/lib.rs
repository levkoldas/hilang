//! `hi-compiler` — State-of-the-art End-to-End Compiler Driver, Linter,
//! Documentation Generator, and Interactive REPL for HILANG.
//!
//! Wires the entire deterministic compilation pipeline:
//! `hi-syntax` -> `hi-core` -> `hi-kernel` -> `hi-solver` -> `hi-domains` ->
//! `hi-mir` / `hi-encode` -> `hi-cert` -> `hi-manifest` -> `hi-codegen`.

pub mod compiler;
pub mod diag;
pub mod doc;
pub mod lint;
pub mod lower;
pub mod options;
pub mod passes;
pub mod repl;
pub mod separate;
pub mod solvers;

pub use compiler::{
    Program, Report, all_claim_checkers, compile, compile_with_packages, interpret,
    interpret_with_packages, repro_check,
};
pub use diag::{CompileError, Locator, diagnostic_to_json, line_col};
pub use doc::{ModuleDoc, generate_docs, generate_docs_with_options};
pub use lint::{
    LINT_RULES, LintDiagnostic, LintOptions, apply_fixes, lint, lint_analyzed,
    lint_analyzed_with_severity, lint_code, lint_with_severity,
};
pub use options::{
    DEFAULT_BACKEND, DEFAULT_EMIT, DEFAULT_OPT, DEFAULT_SOLVER, ForeignObject, Options, PkgRoot,
    VERSION, discover_workspace_packages, emit_modes, host_triple, parse_bytes, resolve_target,
};
pub use passes::PassSummary;
pub use repl::{REPL_FUEL, REPL_HELP, ReplOutcome, ReplSession};
