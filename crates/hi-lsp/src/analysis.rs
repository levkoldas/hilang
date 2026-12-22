//! Document representation and full semantic analysis pipeline merging
//! `hi_syntax`, `hi_build::pkgs`, `hi_compiler::Program::frontend`, and
//! `hi_compiler::lint`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use hashbrown::HashMap;
use hi_base::{Diagnostic as HiDiagnostic, Span};
use hi_build::pkgs::{Workspace, discover};
use hi_compiler::{LintOptions, Options as CompilerOptions, Program, lint_analyzed};
use hi_core::{STD_PREFIX, std_source};
use hi_hash::Hash;
use hi_kernel::ast::ModuleData;
use hi_syntax::{CommentKind, DeclKind, File as SyntaxFile, Token};
use lsp_types::{Diagnostic, DiagnosticSeverity, DiagnosticTag, NumberOrString, Position, Range};

use crate::position::{
    PkgFile, offset_to_position, parse_pkg_uri, path_to_uri, range_from_offsets, span_to_range,
};
use crate::semantic::SemanticIndex;

/// A source file referenced by an analysis: the open document itself, a local
/// imported module (`file://`), a fetched package file (`hipkg://`), or stdlib.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: String,
    pub uri: String,
    pub text: String,
}

/// One lint finding together with its LSP diagnostic representation so code
/// actions can attach the exact diagnostic published to the client.
#[derive(Debug, Clone)]
pub struct LintFinding {
    pub hi_diag: HiDiagnostic,
    pub lsp_diag: Diagnostic,
}

/// Complete semantic analysis snapshot of one document version.
#[derive(Debug, Clone)]
pub struct Analysis {
    pub diagnostics: Vec<Diagnostic>,
    pub module: Option<ModuleData>,
    pub index: Option<SemanticIndex>,
    pub files: HashMap<Hash, SourceFile>,
    pub open_obligations: bool,
    pub lint_findings: Vec<LintFinding>,
}

/// An open text document maintained by the LSP server.
///
/// The CST and lexical tokens update synchronously on every `didOpen` /
/// `didChange`; `analysis` holds the elaborated view of the current `gen` once
/// ready, while `last_good` retains the most recent analysis that produced a
/// [`SemanticIndex`] so completion and signature help keep working mid-edit.
#[derive(Debug, Clone)]
pub struct Document {
    pub uri: String,
    pub path: Option<PathBuf>,
    pub version: i32,
    pub text: String,
    pub hash: Hash,
    pub file: SyntaxFile,
    pub tokens: Vec<Token>,
    pub generation: u64,
    pub analysis: Option<Analysis>,
    pub last_good: Option<Analysis>,
}

impl Document {
    /// Creates a new [`Document`] snapshot by immediately lexing and parsing
    /// `text` with error recovery.
    #[must_use]
    pub fn new(
        uri: String,
        path: Option<PathBuf>,
        version: i32,
        text: String,
        generation: u64,
    ) -> Self {
        let bytes = text.as_bytes();
        let hash = Hash::bytes(bytes);
        let file = match hi_syntax::parse_recover(bytes, hash) {
            Ok(out) => out.file,
            Err(_) => SyntaxFile {
                source: bytes.to_vec(),
                file_hash: hash,
                ..SyntaxFile::default()
            },
        };
        let tokens = match hi_syntax::lex_recover(bytes, hash) {
            Ok((toks, _)) => toks,
            Err(_) => Vec::new(),
        };
        Self {
            uri,
            path,
            version,
            text,
            hash,
            file,
            tokens,
            generation,
            analysis: None,
            last_good: None,
        }
    }
}

/// Snapshot of a document together with its current and last-good analyses.
#[derive(Debug, Clone)]
pub struct DocView {
    pub doc: Document,
    pub analysis: Option<Analysis>,
    pub last_good: Option<Analysis>,
}

impl DocView {
    /// Returns the best available [`SemanticIndex`] together with a boolean
    /// indicating whether it corresponds to the current document text.
    #[must_use]
    pub fn index(&self) -> Option<(&SemanticIndex, bool)> {
        if let Some(idx) = self.analysis.as_ref().and_then(|a| a.index.as_ref()) {
            return Some((idx, true));
        }
        if let Some(idx) = self.last_good.as_ref().and_then(|a| a.index.as_ref()) {
            return Some((idx, false));
        }
        None
    }
}

/// An open in-memory document overlay passed into [`analyze_with_overlays`] so
/// importing a modified unsaved workspace buffer reflects live edits immediately.
#[derive(Debug, Clone)]
pub struct BufferOverlay {
    pub uri: String,
    pub path: Option<PathBuf>,
    pub module: String,
    pub text: String,
}

/// Runs the full analysis pipeline for one document version:
/// 1. Workspace package discovery (`hi_build::pkgs::discover` or `hipkg://`)
/// 2. Syntax parsing (`hi_syntax::parse`) + `//!` proof notes
/// 3. Elaboration & kernel admission (`hi_compiler::Program::frontend`)
/// 4. Coverage warnings, open obligations, and semantic linting (`hi_compiler::lint_analyzed`)
/// 5. [`SemanticIndex`] construction
#[must_use]
pub fn analyze(
    text: &str,
    hash: Hash,
    path: Option<&Path>,
    uri: &str,
    module_paths: &[PathBuf],
) -> Analysis {
    analyze_with_overlays(text, hash, path, uri, module_paths, &[])
}

/// Like [`analyze`], overlaying open unsaved workspace buffers (`overlays`) into
/// `CompilerOptions.files` so cross-file imports reflect live edits immediately.
#[must_use]
pub fn analyze_with_overlays(
    text: &str,
    hash: Hash,
    path: Option<&Path>,
    uri: &str,
    module_paths: &[PathBuf],
    overlays: &[BufferOverlay],
) -> Analysis {
    let path_str = path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut files: HashMap<Hash, SourceFile> = HashMap::new();
    files.insert(
        hash,
        SourceFile {
            path: path_str.clone(),
            uri: uri.to_owned(),
            text: text.to_owned(),
        },
    );

    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut pkg_in_memory: BTreeMap<String, Vec<u8>> = BTreeMap::new();

    // 1. Package discovery & workspace import policy check.
    if let Some(pkg_file) = parse_pkg_uri(uri) {
        match pkg_file.workspace() {
            Ok(ws) => {
                register_workspace_packages(&ws, Some(&pkg_file.pkg), &mut pkg_in_memory, &mut files);
            }
            Err(err) => {
                diagnostics.push(simple_diag(DiagnosticSeverity::ERROR, "E.PACKAGES", "hilang", err));
            }
        }
    } else if let Some(p) = path {
        match discover(p) {
            Ok(Some(ws)) => {
                let mut single = BTreeMap::new();
                single.insert(path_str.clone(), text.as_bytes().to_vec());
                if let Err(err) = ws.graph.workspace_imports(&single) {
                    diagnostics.push(simple_diag(
                        DiagnosticSeverity::ERROR,
                        "E.PACKAGES",
                        "hilang",
                        err.to_string(),
                    ));
                }
                register_workspace_packages(&ws, None, &mut pkg_in_memory, &mut files);
            }
            Ok(None) => {}
            Err(err) => {
                diagnostics.push(simple_diag(
                    DiagnosticSeverity::ERROR,
                    "E.PACKAGES",
                    "hilang",
                    err.to_string(),
                ));
            }
        }
    }

    let bytes = text.as_bytes();

    // Overlay all open unsaved workspace buffers on top of disk / package files so
    // imports of modified buffers reflect live edits immediately.
    apply_buffer_overlays(overlays, module_paths, &mut pkg_in_memory, &mut files);

    // 2. Parse CST.
    let cst = match hi_syntax::parse(bytes, hash) {
        Ok(f) => f,
        Err(errs) => {
            for e in errs.iter() {
                let mut msg = e.message.clone();
                if !e.expected.is_empty() {
                    msg.push_str(" (expected ");
                    msg.push_str(&e.expected.join(", "));
                    msg.push(')');
                }
                diagnostics.push(diag_at(
                    &files,
                    e.span,
                    DiagnosticSeverity::ERROR,
                    "E.SYNTAX",
                    "hilang",
                    msg,
                    hash,
                ));
            }
            return Analysis {
                diagnostics,
                module: None,
                index: None,
                files,
                open_obligations: false,
                lint_findings: Vec::new(),
            };
        }
    };

    let notes = proof_notes(&cst, text);

    // 3. Collect all transitively imported files so `files` maps every Span.file hash.
    collect_imported_files(&cst, module_paths, &pkg_in_memory, &mut files);

    // 4. Run `hi_compiler::Program::frontend` (elaboration + kernel admission).
    let comp_opts = CompilerOptions {
        solver: "kernel".to_owned(),
        emit: "check".to_owned(),
        module_paths: module_paths.to_vec(),
        source_path: path.map(Path::to_path_buf),
        files: pkg_in_memory.clone(),
        ..CompilerOptions::default()
    };

    let (program, _report) = match Program::frontend(bytes, &comp_opts) {
        Ok(res) => res,
        Err(err) => {
            let code = if err.code == "E.CHECK" {
                "E.KERNEL"
            } else {
                err.code
            };
            if err.diagnostics.is_empty() {
                diagnostics.push(simple_diag(
                    DiagnosticSeverity::ERROR,
                    code,
                    "hilang",
                    err.message,
                ));
            } else {
                for d in &err.diagnostics {
                    let is_primary = d.span.file.is_empty()
                        || d.span.file == "<input>"
                        || d.span.file == path_str
                        || d.span.file == hash.to_hex();
                    let (range, message) = if is_primary {
                        (
                            range_from_offsets(text, d.span.lo as usize, d.span.hi as usize),
                            d.message.clone(),
                        )
                    } else {
                        (
                            Range::new(Position::new(0, 0), Position::new(0, 0)),
                            format!(
                                "{}:{}:{}: {}",
                                d.span.file, d.span.line, d.span.col, d.message
                            ),
                        )
                    };
                    let data = d
                        .facts
                        .iter()
                        .find(|f| f.kind == "kernel-code")
                        .map(|f| serde_json::json!({ "kernelCode": f.value }));
                    diagnostics.push(Diagnostic {
                        range,
                        severity: Some(DiagnosticSeverity::ERROR),
                        code: Some(NumberOrString::String(code.to_owned())),
                        source: Some("hilang".to_owned()),
                        message,
                        data,
                        ..Diagnostic::default()
                    });
                }
            }
            diagnostics.extend(notes);
            return Analysis {
                diagnostics,
                module: None,
                index: None,
                files,
                open_obligations: false,
                lint_findings: Vec::new(),
            };
        }
    };

    let md = program.core_data().clone();

    // 5. CORE coverage & semantic warnings.
    for d in &md.diagnostics {
        diagnostics.push(diag_at(
            &files,
            d.span,
            DiagnosticSeverity::WARNING,
            &d.code,
            "hilang",
            d.message.clone(),
            hash,
        ));
    }

    // 6. Open proof obligations.
    let mut open_obligations = false;
    for o in &md.obligations {
        if !o.discharged {
            open_obligations = true;
            diagnostics.push(diag_at(
                &files,
                o.span,
                DiagnosticSeverity::ERROR,
                "E.OBLIGATION",
                "hilang",
                format!("{} obligation not discharged: {}", o.kind, o.goal),
                hash,
            ));
        }
    }

    // 7. Proof notes (`//!`).
    diagnostics.extend(notes);

    // 8. Run semantic linter on the already-parsed CST and kernel-admitted ModuleData
    //    (avoiding duplicate parse + elaboration on every debounce cycle).
    let lint_opts = LintOptions {
        only: Vec::new(),
        module_paths: module_paths.to_vec(),
        files: pkg_in_memory,
        source_path: path.map(Path::to_path_buf),
    };
    let mut lint_findings = Vec::new();
    for hi_diag in lint_analyzed(bytes, &cst, &md, &lint_opts) {
        let code = lint_code(&hi_diag.code);
        let rule = hi_diag
            .facts
            .iter()
            .find(|f| f.kind == "rule")
            .map(|f| f.value.as_str())
            .unwrap_or(hi_diag.code.as_str());
        let tags = if matches!(
            rule,
            "unused-binding" | "unreachable-arm" | "W.LINT.UNUSED_BINDING" | "W.LINT.UNREACHABLE_ARM"
        ) {
            Some(vec![DiagnosticTag::UNNECESSARY])
        } else {
            None
        };
        let lsp_diag = Diagnostic {
            range: range_from_offsets(text, hi_diag.span.lo as usize, hi_diag.span.hi as usize),
            severity: Some(DiagnosticSeverity::WARNING),
            code: Some(NumberOrString::String(code)),
            source: Some("hilint".to_owned()),
            message: hi_diag.message.clone(),
            tags,
            ..Diagnostic::default()
        };
        diagnostics.push(lsp_diag.clone());
        lint_findings.push(LintFinding { hi_diag, lsp_diag });
    }

    // 9. Build semantic index from the kernel-admitted ModuleData + CST.
    let index = SemanticIndex::build(&md, &files, hash, uri.to_owned(), Some(&cst));

    Analysis {
        diagnostics,
        module: Some(md),
        index: Some(index),
        files,
        open_obligations,
        lint_findings,
    }
}

/// Converts a lint rule name (e.g. `"unused-binding"`) into its canonical code
/// (`"W.LINT.UNUSED_BINDING"`), passing already-formatted `W.LINT.*` / `E.LINT.*`
/// codes through unchanged.
#[must_use]
pub fn lint_code(rule: &str) -> String {
    if rule.starts_with("W.LINT.") || rule.starts_with("E.LINT.") {
        return rule.to_owned();
    }
    format!("W.LINT.{}", rule.replace('-', "_").to_ascii_uppercase())
}

fn proof_notes(cst: &SyntaxFile, text: &str) -> Vec<Diagnostic> {
    cst.comments
        .iter()
        .filter(|c| c.kind == CommentKind::ProofNote)
        .map(|c| Diagnostic {
            range: span_to_range(text, c.span),
            severity: Some(DiagnosticSeverity::INFORMATION),
            code: Some(NumberOrString::String("I.PROOF".to_owned())),
            source: Some("hilang".to_owned()),
            message: c.text.trim().to_owned(),
            ..Diagnostic::default()
        })
        .collect()
}

fn simple_diag(
    severity: DiagnosticSeverity,
    code: &str,
    source: &str,
    message: String,
) -> Diagnostic {
    Diagnostic {
        range: Range::new(Position::new(0, 0), Position::new(0, 0)),
        severity: Some(severity),
        code: Some(NumberOrString::String(code.to_owned())),
        source: Some(source.to_owned()),
        message,
        ..Diagnostic::default()
    }
}

fn diag_at(
    files: &HashMap<Hash, SourceFile>,
    span: Span,
    severity: DiagnosticSeverity,
    code: &str,
    source: &str,
    message: String,
    doc_hash: Hash,
) -> Diagnostic {
    let (range, msg) = if span.file == doc_hash || span.file.is_zero() {
        let doc_text = files
            .get(&doc_hash)
            .map(|f| f.text.as_str())
            .unwrap_or("");
        (span_to_range(doc_text, span), message)
    } else if let Some(src) = files.get(&span.file) {
        let pos = offset_to_position(&src.text, span.lo as usize);
        (
            Range::new(Position::new(0, 0), Position::new(0, 0)),
            format!(
                "{}:{}:{}: {message}",
                src.path,
                pos.line + 1,
                pos.character + 1
            ),
        )
    } else {
        (Range::new(Position::new(0, 0), Position::new(0, 0)), message)
    };
    Diagnostic {
        range,
        severity: Some(severity),
        code: Some(NumberOrString::String(code.to_owned())),
        source: Some(source.to_owned()),
        message: msg,
        ..Diagnostic::default()
    }
}

/// Overlays open in-memory buffers onto `pkg_in_memory` and `files` so imports
/// resolve to live unsaved edits before reading disk or package archives.
fn apply_buffer_overlays(
    overlays: &[BufferOverlay],
    module_paths: &[PathBuf],
    pkg_in_memory: &mut BTreeMap<String, Vec<u8>>,
    files: &mut HashMap<Hash, SourceFile>,
) {
    for ov in overlays {
        let raw = ov.text.as_bytes();
        let h = Hash::bytes(raw);
        let path_str = ov
            .path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        files.insert(
            h,
            SourceFile {
                path: path_str,
                uri: ov.uri.clone(),
                text: ov.text.clone(),
            },
        );
        if !ov.module.is_empty() {
            pkg_in_memory.insert(ov.module.clone(), raw.to_vec());
            let rel_from_mod = format!("{}.hi", ov.module.replace("::", "/"));
            pkg_in_memory.insert(rel_from_mod, raw.to_vec());
        }
        if let Some(p) = ov.path.as_deref() {
            for dir in module_paths {
                if let Ok(rel) = p.strip_prefix(dir) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    pkg_in_memory.insert(rel_str, raw.to_vec());
                }
            }
        }
    }
}

/// Registers workspace packages into `pkg_in_memory` (for `Program::frontend`)
/// and `files` (for cross-file definitions, hover docs, and diagnostics).
fn register_workspace_packages(
    ws: &Workspace,
    only_pkg: Option<&str>,
    pkg_in_memory: &mut BTreeMap<String, Vec<u8>>,
    files: &mut HashMap<Hash, SourceFile>,
) {
    let ws_dir_str = ws.dir.to_string_lossy().into_owned();
    let root_names: Vec<String> = match only_pkg {
        Some(p) => vec![p.to_owned()],
        None => ws.graph.root.clone(),
    };
    let reachable = ws.graph.module_files(&root_names);
    let roots = ws.graph.roots();

    for (pkg_name, mod_map) in reachable {
        let pkg_root = roots.get(&pkg_name);
        for (rel, data) in mod_map {
            pkg_in_memory.insert(rel.clone(), data.clone());
            let h = Hash::bytes(&data);
            if let Ok(text) = String::from_utf8(data) {
                let (path_str, uri) = if let Some(dir) = pkg_root.and_then(|r| r.dir.as_ref()) {
                    let full = dir.join(&rel);
                    (full.to_string_lossy().into_owned(), path_to_uri(&full))
                } else {
                    let pf = PkgFile {
                        workspace: ws_dir_str.clone(),
                        pkg: pkg_name.clone(),
                        rel: rel.clone(),
                    };
                    (format!("@{pkg_name}//{rel}"), pf.uri())
                };
                files.entry(h).or_insert(SourceFile {
                    path: path_str,
                    uri,
                    text,
                });
            }
        }
    }
}

/// Recursively collects imported module files from `module_paths`,
/// `pkg_in_memory`, and embedded `std::*` modules into `files`.
fn collect_imported_files(
    cst: &SyntaxFile,
    module_paths: &[PathBuf],
    pkg_in_memory: &BTreeMap<String, Vec<u8>>,
    files: &mut HashMap<Hash, SourceFile>,
) {
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: Vec<String> = cst
        .decls
        .iter()
        .filter(|d| d.kind == DeclKind::Import && !d.path.is_empty())
        .map(|d| d.path.clone())
        .collect();

    while let Some(mod_path) = queue.pop() {
        if !visited.insert(mod_path.clone()) {
            continue;
        }
        if mod_path.starts_with(STD_PREFIX) {
            if let Some(raw) = std_source(&mod_path) {
                let h = Hash::bytes(raw);
                let stem = mod_path.strip_prefix(STD_PREFIX).unwrap_or(&mod_path);
                let rel = format!("std/{stem}.hi");
                if let Ok(text) = std::str::from_utf8(raw) {
                    files.entry(h).or_insert_with(|| SourceFile {
                        path: rel.clone(),
                        uri: format!("std:///{rel}"),
                        text: text.to_owned(),
                    });
                }
            }
            continue;
        }

        let rel = format!("{}.hi", mod_path.replace("::", "/"));

        // Already registered from workspace packages?
        if let Some(raw) = pkg_in_memory.get(&mod_path).or_else(|| pkg_in_memory.get(&rel)) {
            if let Ok(parsed) = hi_syntax::parse(raw, Hash::bytes(raw)) {
                for d in &parsed.decls {
                    if d.kind == DeclKind::Import && !d.path.is_empty() {
                        queue.push(d.path.clone());
                    }
                }
            }
            continue;
        }

        // Search module_paths on disk.
        for dir in module_paths {
            let full = dir.join(&rel);
            if let Ok(raw) = std::fs::read(&full) {
                let h = Hash::bytes(&raw);
                if let Ok(text) = String::from_utf8(raw.clone()) {
                    files.entry(h).or_insert_with(|| SourceFile {
                        path: full.to_string_lossy().into_owned(),
                        uri: path_to_uri(&full),
                        text,
                    });
                }
                if let Ok(parsed) = hi_syntax::parse(&raw, h) {
                    for d in &parsed.decls {
                        if d.kind == DeclKind::Import && !d.path.is_empty() {
                            queue.push(d.path.clone());
                        }
                    }
                }
                break;
            }
        }
    }
}
