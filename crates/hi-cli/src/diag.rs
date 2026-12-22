//! Shared structured diagnostics and stable exit-code classification for all 54
//! HILANG CLI tools.
//!
//! Exit codes:
//! - `0` (`EXIT_OK`): success
//! - `1` (`EXIT_ERROR`): syntax, type, CLI, lint, format, or test failure
//! - `2` (`EXIT_PROOF`): proof, validation, strategy, or build-action failure
//! - `3` (`EXIT_TARGET`): target, CPU, opt, emit, image, or solver option error
//! - `4` (`EXIT_INTERNAL`): I/O, cache, backend, codegen, or internal error

use std::io::Write;

use hi_base::{DiagSpan, Diagnostic, Fact, Fix, Severity, Span};
use hi_compiler::{line_col};
use hi_hash::Hash;

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_PROOF: i32 = 2;
pub const EXIT_TARGET: i32 = 3;
pub const EXIT_INTERNAL: i32 = 4;

/// Creates a structured [`Diagnostic`] with empty facts and fixes.
#[must_use]
pub fn new_diag(
    severity: Severity,
    code: impl Into<String>,
    span: DiagSpan,
    message: impl Into<String>,
) -> Diagnostic {
    Diagnostic {
        severity,
        code: code.into(),
        span,
        message: message.into(),
        facts: Vec::new(),
        fixes: Vec::new(),
    }
}

/// Creates an error diagnostic with an empty span.
#[must_use]
pub fn error_diag(code: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    new_diag(Severity::Error, code, DiagSpan::default(), message)
}

/// Creates a warning diagnostic with an empty span.
#[must_use]
pub fn warn_diag(code: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    new_diag(Severity::Warning, code, DiagSpan::default(), message)
}

/// Creates an informational diagnostic with an empty span.
#[must_use]
pub fn info_diag(code: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    new_diag(Severity::Info, code, DiagSpan::default(), message)
}

/// Attaches a [`Fact`] to `diag` and returns it.
#[must_use]
pub fn with_fact(mut diag: Diagnostic, kind: impl Into<String>, value: impl Into<String>) -> Diagnostic {
    diag.facts.push(Fact {
        kind: kind.into(),
        value: value.into(),
    });
    diag
}

/// Attaches a [`Fix`] to `diag` and returns it.
#[must_use]
pub fn with_fix(mut diag: Diagnostic, fix: Fix) -> Diagnostic {
    diag.fixes.push(fix);
    diag
}

/// Converts a raw byte [`Span`] within `src` at `path` into a [`DiagSpan`].
#[must_use]
pub fn source_span(path: &str, src: &[u8], s: Span) -> DiagSpan {
    if s == Span::ZERO {
        return DiagSpan {
            file: path.to_owned(),
            line: 0,
            col: 0,
            lo: 0,
            hi: 0,
        };
    }
    let (line, col) = line_col(src, s.lo as usize);
    DiagSpan {
        file: path.to_owned(),
        line,
        col,
        lo: s.lo,
        hi: s.hi,
    }
}

/// Converts syntax errors from `hi_syntax::ErrorList` into located diagnostics.
#[must_use]
pub fn syntax_diagnostics(
    path: &str,
    src: &[u8],
    code: &str,
    errs: &hi_syntax::ErrorList,
) -> Vec<Diagnostic> {
    errs.0
        .iter()
        .map(|se| {
            let mut d = new_diag(
                Severity::Error,
                code,
                source_span(path, src, se.span),
                &se.message,
            );
            for exp in &se.expected {
                d.facts.push(Fact {
                    kind: "expected".to_owned(),
                    value: exp.clone(),
                });
            }
            d
        })
        .collect()
}

/// Converts a `hi_kernel::ast::KernelError` into a located diagnostic.
#[must_use]
pub fn kernel_diagnostic(
    path: &str,
    src: &[u8],
    file_hash: Hash,
    code: &str,
    err: &hi_kernel::ast::KernelError,
) -> Diagnostic {
    fn extract_diag(e: &hi_kernel::ast::KernelError) -> Option<&hi_kernel::ast::CoreDiagnostic> {
        match e {
            hi_kernel::ast::KernelError::Diag(cd) => Some(cd),
            hi_kernel::ast::KernelError::InDecl { source, .. } => extract_diag(source),
            _ => None,
        }
    }
    if let Some(cd) = extract_diag(err) {
        let span = if cd.span != Span::ZERO && (cd.span.file == file_hash || cd.span.file.is_zero())
        {
            source_span(path, src, cd.span)
        } else {
            DiagSpan {
                file: path.to_owned(),
                ..DiagSpan::default()
            }
        };
        let mut d = new_diag(Severity::Error, code, span, &cd.message);
        if !cd.code.is_empty() {
            d.facts.push(Fact {
                kind: "kernel-code".to_owned(),
                value: cd.code.clone(),
            });
        }
        return d;
    }
    new_diag(
        Severity::Error,
        code,
        DiagSpan {
            file: path.to_owned(),
            ..DiagSpan::default()
        },
        err.to_string(),
    )
}

/// Writes diagnostics as canonical JSON Lines (JSONL), one JSON object per line.
pub fn emit_diagnostics<W: Write + ?Sized>(w: &mut W, diags: &[Diagnostic]) {
    for orig in diags {
        let mut d = orig.clone();
        d.canonicalize();
        if let Ok(line) = serde_json::to_string(&d) {
            let _ = writeln!(w, "{line}");
        }
    }
}

/// Maps diagnostic codes and structured facts onto the toolchain's documented
/// exit codes (`0..=4`).
#[must_use]
pub fn classify_diagnostics(diags: &[Diagnostic]) -> i32 {
    let mut code = EXIT_OK;
    for d in diags {
        if d.severity != Severity::Error {
            continue;
        }
        code = code.max(classify_diagnostic(d));
    }
    code
}

/// Classifies one error [`Diagnostic`] (considering its top-level code,
/// `kernel-code` facts, and kernel proof-obligation messages) into an exit code (`1..=4`).
#[must_use]
pub fn classify_diagnostic(d: &Diagnostic) -> i32 {
    let base = exit_class(&d.code);
    if base != EXIT_ERROR {
        return base;
    }

    for fact in &d.facts {
        if fact.kind == "kernel-code" && is_proof_kernel_code(&fact.value) {
            return EXIT_PROOF;
        }
    }

    if matches!(d.code.as_str(), "E.ELABORATE" | "E.CHECK") && is_proof_failure_message(&d.message)
    {
        return EXIT_PROOF;
    }

    base
}

fn is_proof_kernel_code(code: &str) -> bool {
    if code == "core-refinement" || exit_class(code) == EXIT_PROOF {
        return true;
    }
    matches!(
        code_family(code),
        "E.OBLIGATION"
            | "E.PROOF"
            | "E.TERMINATION"
            | "E.DECREASING"
            | "E.REFINEMENT"
            | "E.PRECONDITION"
            | "E.POSTCONDITION"
            | "E.ASSERT"
            | "E.INVARIANT"
    )
}

fn is_proof_failure_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("cannot prove ")
        || lower.contains("not discharged")
        || (lower.contains("termination of ") && lower.contains("not proved"))
        || lower.contains("decrease proof")
        || lower.contains("a proposition needs a proof")
}

fn code_family(code: &str) -> &str {
    match code.find('.') {
        Some(i) => match code[i + 1..].find('.') {
            Some(j) => &code[..i + 1 + j],
            None => code,
        },
        None => code,
    }
}

/// Classifies one error code into an exit code (`1..=4`).
#[must_use]
pub fn exit_class(code: &str) -> i32 {
    if code == "E.TARGET.SOLVER" {
        return EXIT_TARGET;
    }
    match code_family(code) {
        "E.OPTIONS" | "E.TARGET" | "E.IMAGE" => EXIT_TARGET,
        "E.SOLVER"
        | "E.STRICT"
        | "E.VALIDATION"
        | "E.PROOF"
        | "E.STRATEGY"
        | "E.OBLIGATION"
        | "E.TERMINATION"
        | "E.DECREASING"
        | "E.REFINEMENT"
        | "E.PRECONDITION"
        | "E.POSTCONDITION"
        | "E.ASSERT"
        | "E.INVARIANT" => EXIT_PROOF,
        "E.INTERNAL" | "E.CACHE" | "E.CORE" | "E.BACKEND" | "E.CODEGEN" => EXIT_INTERNAL,
        _ => EXIT_ERROR,
    }
}

/// Parses a diagnostic JSON line if valid, otherwise wraps plain text with `default_code`.
#[must_use]
pub fn parse_diagnostic_line(line: &str, default_code: &str) -> Diagnostic {
    let trimmed = line.trim();
    if trimmed.starts_with('{')
        && let Ok(d) = serde_json::from_str::<Diagnostic>(trimmed)
        && !d.code.is_empty()
    {
        return d;
    }
    error_diag(default_code, trimmed)
}

#[cfg(test)]
mod tests {
    use super::{
        EXIT_ERROR, EXIT_INTERNAL, EXIT_OK, EXIT_PROOF, EXIT_TARGET, classify_diagnostics,
        error_diag, exit_class, with_fact,
    };

    #[test]
    fn exit_class_maps_proof_target_and_internal_codes() {
        for code in [
            "E.SOLVER",
            "E.SOLVER.TIMEOUT",
            "E.STRICT",
            "E.VALIDATION",
            "E.PROOF",
            "E.STRATEGY",
            "E.OBLIGATION",
            "E.TERMINATION",
            "E.DECREASING",
            "E.REFINEMENT",
            "E.PRECONDITION",
            "E.POSTCONDITION",
            "E.ASSERT",
            "E.INVARIANT",
        ] {
            assert_eq!(exit_class(code), EXIT_PROOF, "code={code}");
        }

        for code in ["E.TARGET.SOLVER", "E.TARGET", "E.TARGET.CPU", "E.OPTIONS", "E.IMAGE"] {
            assert_eq!(exit_class(code), EXIT_TARGET, "code={code}");
        }

        for code in ["E.INTERNAL", "E.CACHE", "E.CORE", "E.BACKEND", "E.CODEGEN"] {
            assert_eq!(exit_class(code), EXIT_INTERNAL, "code={code}");
        }

        for code in ["E.SYNTAX", "E.ELABORATE", "E.CHECK", "E.CLI.FLAGS"] {
            assert_eq!(exit_class(code), EXIT_ERROR, "code={code}");
        }
    }

    #[test]
    fn classify_diagnostics_detects_kernel_proof_codes() {
        assert_eq!(classify_diagnostics(&[]), EXIT_OK);

        for kc in [
            "core-refinement",
            "E.OBLIGATION",
            "E.PROOF",
            "E.TERMINATION",
            "E.DECREASING",
            "E.REFINEMENT",
            "E.PRECONDITION",
            "E.POSTCONDITION",
            "E.ASSERT",
            "E.INVARIANT",
        ] {
            let d = with_fact(error_diag("E.ELABORATE", "obligation failed"), "kernel-code", kc);
            assert_eq!(classify_diagnostics(&[d]), EXIT_PROOF, "kernel-code={kc}");
        }

        // Plain type error remains exit code 1.
        let type_err = with_fact(
            error_diag("E.ELABORATE", "expected Int, got Bool"),
            "kernel-code",
            "core-type",
        );
        assert_eq!(classify_diagnostics(&[type_err]), EXIT_ERROR);
    }
}
