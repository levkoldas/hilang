//! Structured diagnostics, source-span locator, and compiler error types.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use hi_base::{DiagSpan, Diagnostic, Fact, LineIndex, Severity, Span};
use hi_codegen::{DebugUnit, SourcePosition};
use hi_hash::Hash;
use hi_kernel::ast::{CoreDiagnostic, KernelError};
use hi_mir::Object as MirObject;
use hi_syntax::ErrorList;
use thiserror::Error;

/// Compiler pipeline error carrying a canonical diagnostic code (`E.*`), message,
/// and all structured diagnostics accumulated up to the point of failure.
#[derive(Debug, Clone, Error)]
#[error("{code}: {message}")]
pub struct CompileError {
    pub code: &'static str,
    pub message: String,
    pub diagnostics: Vec<Diagnostic>,
}

impl CompileError {
    pub fn new(
        code: &'static str,
        message: impl Into<String>,
        diagnostics: Vec<Diagnostic>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            diagnostics,
        }
    }

    pub fn simple(code: &'static str, message: impl Into<String>) -> Self {
        let message = message.into();
        let diag = Diagnostic::error(code, message.clone());
        Self {
            code,
            message,
            diagnostics: vec![diag],
        }
    }
}

/// Builds an informational diagnostic with structured facts.
#[must_use]
pub fn info_diag(code: impl Into<String>, message: impl Into<String>, facts: Vec<Fact>) -> Diagnostic {
    Diagnostic {
        severity: Severity::Info,
        code: code.into(),
        span: DiagSpan::default(),
        message: message.into(),
        facts,
        fixes: Vec::new(),
    }
}

/// Builds a warning diagnostic with structured facts.
#[must_use]
pub fn warn_diag(
    code: impl Into<String>,
    message: impl Into<String>,
    span: DiagSpan,
    facts: Vec<Fact>,
) -> Diagnostic {
    Diagnostic {
        severity: Severity::Warning,
        code: code.into(),
        span,
        message: message.into(),
        facts,
        fixes: Vec::new(),
    }
}

/// Builds an error diagnostic with structured facts.
#[must_use]
pub fn error_diag(
    code: impl Into<String>,
    message: impl Into<String>,
    span: DiagSpan,
    facts: Vec<Fact>,
) -> Diagnostic {
    Diagnostic {
        severity: Severity::Error,
        code: code.into(),
        span,
        message: message.into(),
        facts,
        fixes: Vec::new(),
    }
}

/// Constructs a structured diagnostic [`Fact`].
#[must_use]
pub fn fact(kind: impl Into<String>, value: impl Into<String>) -> Fact {
    Fact {
        kind: kind.into(),
        value: value.into(),
    }
}

/// Maps a byte offset in `src` to a 1-based `(line, col)` where lines end at
/// `\n`, `\r\n`, or `\r` and columns count Unicode scalar values.
#[must_use]
pub fn line_col(src: &[u8], offset: usize) -> (u32, u32) {
    let clamped = offset.min(src.len());
    let mut line = 1u32;
    let mut col = 1u32;
    let mut i = 0usize;
    while i < clamped {
        match src[i] {
            b'\n' => {
                line += 1;
                col = 1;
                i += 1;
            }
            b'\r' => {
                if i + 1 < src.len() && src[i + 1] == b'\n' {
                    i += 1;
                    if i == clamped {
                        return (line, col);
                    }
                }
                line += 1;
                col = 1;
                i += 1;
            }
            b if b < 0x80 => {
                col += 1;
                i += 1;
            }
            _ => {
                let s = std::str::from_utf8(&src[i..clamped]).ok();
                if let Some(ch) = s.and_then(|t| t.chars().next()) {
                    col += 1;
                    i += ch.len_utf8();
                } else {
                    col += 1;
                    i += 1;
                }
            }
        }
    }
    (line, col)
}

/// A source file tracked by [`Locator`]: `path` is displayed in diagnostics,
/// while `debug` is the location-independent DWARF debug filename (Axiom A11).
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: String,
    pub debug: String,
    pub src: Vec<u8>,
}

/// Resolves content-addressed [`Span`]s across the primary source, imported
/// modules, and embedded standard library modules.
#[derive(Debug, Clone)]
pub struct Locator {
    files: BTreeMap<Hash, SourceFile>,
    pub primary: String,
    pub primary_debug: String,
}

impl Locator {
    /// Creates a locator initialized with the primary compiled source.
    #[must_use]
    pub fn new(source_path: Option<&Path>, src: &[u8], source_hash: Hash) -> Self {
        let path_str = source_path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let primary = if path_str.is_empty() {
            source_hash.to_hex()
        } else {
            path_str.clone()
        };
        let primary_debug = Path::new(&primary)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| primary.clone());

        let mut files = BTreeMap::new();
        files.insert(
            source_hash,
            SourceFile {
                path: path_str,
                debug: primary_debug.clone(),
                src: src.to_vec(),
            },
        );
        Self {
            files,
            primary,
            primary_debug,
        }
    }

    /// Registers an imported module source under its BLAKE2b-256 hash.
    pub fn add(&mut self, path: String, rel_debug: String, src: Vec<u8>) {
        let h = Hash::bytes(&src);
        self.files.entry(h).or_insert(SourceFile {
            path,
            debug: rel_debug.replace('\\', "/"),
            src,
        });
    }

    /// Returns all non-primary imported sources sorted deterministically by path.
    #[must_use]
    pub fn imported_files(&self) -> Vec<(String, Vec<u8>)> {
        let mut by_path: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for f in self.files.values() {
            if f.path.is_empty() || f.path == self.primary {
                continue;
            }
            by_path.entry(f.path.clone()).or_insert_with(|| f.src.clone());
        }
        by_path.into_iter().collect()
    }

    fn lookup(&self, h: Hash) -> Option<&SourceFile> {
        self.files.get(&h).or_else(|| std_sources().get(&h))
    }

    /// Resolves a content-addressed IR [`Span`] to a structured [`DiagSpan`].
    #[must_use]
    pub fn span(&self, s: Span) -> DiagSpan {
        if let Some(f) = self.lookup(s.file) {
            let (line, col) = line_col(&f.src, s.lo as usize);
            DiagSpan {
                file: f.path.clone(),
                line,
                col,
                lo: s.lo,
                hi: s.hi,
            }
        } else {
            DiagSpan {
                file: if s.file.is_zero() {
                    String::new()
                } else {
                    s.file.to_hex()
                },
                line: 0,
                col: 0,
                lo: s.lo,
                hi: s.hi,
            }
        }
    }

    /// Resolves a [`Span`] to its location-independent DWARF debug filename and line/col.
    #[must_use]
    pub fn debug_position(&self, s: Span) -> Option<(&str, u32, u32)> {
        let f = self.lookup(s.file)?;
        let (line, col) = line_col(&f.src, s.lo as usize);
        Some((f.debug.as_str(), line, col))
    }

    /// Builds a location-independent DWARF 5 [`DebugUnit`] for `obj` (Axiom A11).
    #[must_use]
    pub fn debug_unit(&self, obj: &MirObject, version: &str) -> Option<DebugUnit> {
        if obj.debug.lines.is_empty() && obj.debug.spans.is_empty() {
            return None;
        }
        let mut unit = DebugUnit {
            producer: format!("hic {version}"),
            comp_dir: ".".to_owned(),
            files: Vec::new(),
            positions: Vec::with_capacity(obj.debug.spans.len()),
        };
        let mut file_indices: BTreeMap<String, usize> = BTreeMap::new();
        let mut file_of = |name: &str| -> usize {
            if let Some(&idx) = file_indices.get(name) {
                return idx;
            }
            let idx = unit.files.len();
            unit.files.push(name.to_owned());
            file_indices.insert(name.to_owned(), idx);
            idx
        };
        file_of(&self.primary_debug);
        for &s in &obj.debug.spans {
            if let Some((dbg_file, line, col)) = self.debug_position(s) {
                let file = file_of(dbg_file);
                unit.positions.push(SourcePosition { file, line, col });
            } else {
                unit.positions.push(SourcePosition::default());
            }
        }
        Some(unit)
    }

    /// Converts a syntax [`ErrorList`] into located structured diagnostics.
    #[must_use]
    pub fn syntax_diagnostics(&self, code: &str, errs: &ErrorList) -> Vec<Diagnostic> {
        errs.0
            .iter()
            .map(|se| {
                let facts = se
                    .expected
                    .iter()
                    .map(|e| fact("expected", e.as_str()))
                    .collect();
                error_diag(code, &se.message, self.span(se.span), facts)
            })
            .collect()
    }

    /// Converts a [`KernelError`] into a located structured diagnostic.
    #[must_use]
    pub fn kernel_diagnostic(&self, code: &str, err: &KernelError) -> Diagnostic {
        if let Some(cd) = extract_core_diag(err) {
            error_diag(
                code,
                &cd.message,
                self.span(cd.span),
                vec![fact("kernel-code", &cd.code)],
            )
        } else {
            error_diag(code, err.to_string(), DiagSpan::default(), Vec::new())
        }
    }

    /// Converts a [`CoreDiagnostic`] warning into a structured diagnostic.
    #[must_use]
    pub fn core_warning(&self, d: &CoreDiagnostic) -> Diagnostic {
        warn_diag(
            "W.CORE",
            &d.message,
            self.span(d.span),
            vec![fact("kernel-code", &d.code)],
        )
    }
}

fn extract_core_diag(err: &KernelError) -> Option<&CoreDiagnostic> {
    match err {
        KernelError::Diag(d) => Some(d),
        KernelError::InDecl { source, .. } => extract_core_diag(source),
        _ => None,
    }
}

fn std_sources() -> &'static BTreeMap<Hash, SourceFile> {
    static STD: OnceLock<BTreeMap<Hash, SourceFile>> = OnceLock::new();
    STD.get_or_init(|| {
        let mut out = BTreeMap::new();
        for path in hi_core::std_module_paths() {
            if let Some(src) = hi_core::std_source(&path) {
                let rel = format!(
                    "std/{}.hi",
                    path.strip_prefix(hi_core::STD_PREFIX).unwrap_or(&path)
                );
                out.insert(
                    Hash::bytes(src),
                    SourceFile {
                        path: rel.clone(),
                        debug: rel,
                        src: src.to_vec(),
                    },
                );
            }
        }
        out
    })
}

/// Resolves a byte span inside a UTF-8 source string using [`LineIndex`].
#[must_use]
pub fn span_in_str(file: &str, src: &str, idx: &LineIndex, lo: u32, hi: u32) -> DiagSpan {
    let (line, col) = idx.line_col(src, lo);
    DiagSpan {
        file: file.to_owned(),
        line,
        col,
        lo,
        hi,
    }
}

/// Formats a [`Diagnostic`] as a deterministic single-line JSON string.
#[must_use]
pub fn diagnostic_to_json(d: &Diagnostic) -> String {
    serde_json::to_string(d).unwrap_or_else(|_| {
        format!(
            "{{\"severity\":\"error\",\"code\":{:?},\"message\":{:?}}}",
            d.code, d.message
        )
    })
}

/// Helper to record a failure into `diagnostics` and construct a [`CompileError`].
pub fn fail(
    diagnostics: &mut Vec<Diagnostic>,
    code: &'static str,
    message: impl Into<String>,
    span: DiagSpan,
    facts: Vec<Fact>,
) -> CompileError {
    let message = message.into();
    diagnostics.push(error_diag(code, message.clone(), span, facts));
    CompileError::new(code, message, std::mem::take(diagnostics))
}

/// Convenience helper for path display in messages.
#[must_use]
pub fn display_path(p: Option<&PathBuf>) -> String {
    p.map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default()
}
