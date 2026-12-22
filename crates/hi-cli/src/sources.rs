//! Deterministic source loading, program-root discovery, static source
//! analysis, atomic file writing, and CBOR-to-JSON conversion helpers.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hi_base::{DiagSpan, Diagnostic, Severity};
use hi_compiler::{Options as CompilerOptions, VERSION};
use hi_hash::{CborValue, Hash};
use hi_syntax::{DeclKind, GradeExpr, GradeKind, Row, TokenKind, TypeExpr};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use crate::cli::Context;
use crate::diag::{kernel_diagnostic, new_diag, source_span, syntax_diagnostics, with_fact};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// One loaded HILANG input source file with its BLAKE2b-256 content address.
#[derive(Debug, Clone)]
pub struct Source {
    pub path: PathBuf,
    pub display: String,
    pub data: Vec<u8>,
    pub hash: Hash,
}

/// Summary of one parsed declaration for documentation and domain tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclInfo {
    pub kind: String,
    pub name: String,
    pub path: String,
    pub span: DiagSpan,
    pub docs: Vec<String>,
    #[serde(rename = "type")]
    pub ty: String,
    pub effect: String,
    pub grade: String,
    pub contracts: Vec<String>,
}

/// Static analysis summary of one HILANG source file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInfo {
    pub path: String,
    pub hash: String,
    pub module: String,
    pub tokens: usize,
    pub spans: usize,
    pub decls: Vec<DeclInfo>,
    pub imports: Vec<String>,
    #[serde(rename = "proofNotes")]
    pub proof_notes: Vec<String>,
    pub obligations: usize,
    #[serde(rename = "proofsErased")]
    pub proofs_erased: usize,
    pub verified: bool,
}

/// Loads all `.hi` files referenced by `paths` (recursively walking directories,
/// excluding `.git`, hidden directories, and `BUILD.hi`) in deterministic sorted order.
pub fn load_sources(paths: &[String]) -> Result<Vec<Source>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    for p in paths {
        let path = PathBuf::from(p);
        let meta = fs::metadata(&path).map_err(|e| format!("{p}: {e}"))?;
        if meta.is_dir() {
            walk_hi_files(&path, &path, &mut files)?;
        } else {
            files.push(path);
        }
    }
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));

    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out = Vec::with_capacity(files.len());
    for path in files {
        let abs = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen.insert(abs) {
            continue;
        }
        let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let hash = Hash::bytes(&data);
        let display = path.to_string_lossy().into_owned();
        out.push(Source {
            path,
            display,
            data,
            hash,
        });
    }
    Ok(out)
}

fn walk_hi_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let ft = entry
            .file_type()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if ft.is_dir() {
            if name_str == ".git" || (name_str.starts_with('.') && path != root) {
                continue;
            }
            walk_hi_files(root, &path, out)?;
        } else if ft.is_file() && name_str.ends_with(".hi") && name_str != "BUILD.hi" {
            out.push(path);
        }
    }
    Ok(())
}

/// Returns positional source paths, defaulting to `["."]` when none are passed.
#[must_use]
pub fn source_args(args: &[String]) -> Vec<String> {
    if args.is_empty() {
        vec![".".to_owned()]
    } else {
        args.to_vec()
    }
}

/// Loads sources from positional args (default `.`), recording `E.IO` or `E.IO.EMPTY` on `ctx`.
pub fn load_or_report(ctx: &mut Context<'_>) -> Option<Vec<Source>> {
    let paths = source_args(ctx.flags.args());
    match load_sources(&paths) {
        Ok(srcs) => {
            if srcs.is_empty() {
                ctx.warn("E.IO.EMPTY", "no HILANG sources found");
            }
            Some(srcs)
        }
        Err(err) => {
            ctx.error("E.IO", format!("cannot load sources: {err}"));
            None
        }
    }
}

/// Returns the sources in `srcs` that are not imported by another source in `srcs`
/// via `module_paths` (so helper modules passed alongside a main file aren't treated as separate programs).
pub fn program_roots(srcs: &[Source], module_paths: &[PathBuf]) -> Result<Vec<Source>, String> {
    let mut imported: BTreeSet<PathBuf> = BTreeSet::new();
    for s in srcs {
        let Ok(file) = hi_syntax::parse(&s.data, s.hash) else {
            continue;
        };
        for d in &file.decls {
            if d.kind != DeclKind::Import {
                continue;
            }
            let rel = format!("{}.hi", d.path.replace("::", "/"));
            for dir in module_paths {
                let candidate = dir.join(&rel);
                if candidate.is_file() {
                    let abs = fs::canonicalize(&candidate).unwrap_or(candidate);
                    imported.insert(abs);
                    break;
                }
            }
        }
    }

    let mut roots = Vec::with_capacity(srcs.len());
    for s in srcs {
        let abs = fs::canonicalize(&s.path).unwrap_or_else(|_| s.path.clone());
        if !imported.contains(&abs) {
            roots.push(s.clone());
        }
    }
    Ok(roots)
}

/// Writes `data` atomically to `path` with POSIX permissions `mode` via a sibling
/// temporary file and rename, leaving no partial output file on failure.
pub fn write_file_atomic(path: &Path, data: &[u8], mode: u32) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;

    let base = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_owned());
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{base}.tmp-{}-{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all().ok();
        fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(())
}

/// Lexes, parses, elaborates, and kernel-checks `src`, returning static metadata and diagnostics.
pub fn analyze_source(
    src: &Source,
    module_paths: &[PathBuf],
) -> (SourceInfo, Vec<Diagnostic>, bool) {
    let opts = CompilerOptions {
        solver: "kernel".to_owned(),
        module_paths: module_paths.to_vec(),
        source_path: Some(src.path.clone()),
        ..CompilerOptions::default()
    };
    let (info, _prog, diags, ok) = analyze_source_with_options(src, &opts);
    (info, diags, ok)
}

/// Lexes, parses, elaborates, and kernel-checks `src` once with `base_opts`,
/// returning static metadata, the elaborated [`hi_compiler::Program`] (for
/// reuse without re-running `Program::frontend`), diagnostics, and success flag.
pub fn analyze_source_with_options(
    src: &Source,
    base_opts: &CompilerOptions,
) -> (SourceInfo, Option<hi_compiler::Program>, Vec<Diagnostic>, bool) {
    let mut info = SourceInfo {
        path: src.display.clone(),
        hash: src.hash.to_hex(),
        module: String::new(),
        tokens: 0,
        spans: 0,
        decls: Vec::new(),
        imports: Vec::new(),
        proof_notes: Vec::new(),
        obligations: 0,
        proofs_erased: 0,
        verified: false,
    };
    let mut diags = Vec::new();

    if let Ok((toks, _)) = hi_syntax::lex_recover(&src.data, src.hash) {
        info.tokens = toks.iter().filter(|t| t.kind != TokenKind::Eof).count();
    }

    let file = match hi_syntax::parse(&src.data, src.hash) {
        Ok(f) => f,
        Err(errs) => {
            diags.extend(syntax_diagnostics(&src.display, &src.data, "E.SYNTAX", &errs));
            return (info, None, diags, false);
        }
    };

    info.module = file.module.clone();
    info.spans = file.decls.len();
    info.proof_notes = file.proof_notes.clone();

    for d in &file.decls {
        let di = DeclInfo {
            kind: d.kind.as_str().to_owned(),
            name: d.name.clone(),
            path: d.path.clone(),
            span: source_span(&src.display, &src.data, d.span),
            docs: d.docs.clone(),
            ty: d.result.as_ref().map(type_string).unwrap_or_default(),
            effect: d.effect.as_ref().map(row_string).unwrap_or_default(),
            grade: d.grade.as_ref().map(grade_string).unwrap_or_default(),
            contracts: d
                .contracts
                .iter()
                .map(|c| {
                    let mut s = c.kind.as_str().to_owned();
                    if let Some(pred) = &c.pred {
                        s.push_str(": ");
                        s.push_str(&format!("{pred:?}"));
                    } else if !c.text.is_empty() {
                        s.push_str(": ");
                        s.push_str(&c.text);
                    }
                    s
                })
                .collect(),
        };
        if d.kind == DeclKind::Import {
            info.imports.push(d.path.clone());
        }
        info.decls.push(di);
        for sub in &d.where_decls {
            info.decls.push(DeclInfo {
                kind: sub.kind.as_str().to_owned(),
                name: sub.name.clone(),
                path: sub.path.clone(),
                span: source_span(&src.display, &src.data, sub.span),
                docs: sub.docs.clone(),
                ty: sub.result.as_ref().map(type_string).unwrap_or_default(),
                effect: sub.effect.as_ref().map(row_string).unwrap_or_default(),
                grade: sub.grade.as_ref().map(grade_string).unwrap_or_default(),
                contracts: Vec::new(),
            });
        }
    }
    info.imports.sort();

    let mut opts = base_opts.clone();
    opts.source_path = Some(src.path.clone());
    if let Some(parent) = src.path.parent()
        && !parent.as_os_str().is_empty()
        && !opts.module_paths.contains(&parent.to_path_buf())
    {
        opts.module_paths.push(parent.to_path_buf());
    }

    match hi_compiler::Program::frontend(&src.data, &opts) {
        Ok((prog, rep)) => {
            info.obligations = rep.obligations;
            info.proofs_erased = rep.proofs_erased;
            info.verified = true;
            for cd in &prog.core_data().diagnostics {
                diags.push(with_fact(
                    new_diag(
                        Severity::Warning,
                        "W.CORE",
                        source_span(&src.display, &src.data, cd.span),
                        &cd.message,
                    ),
                    "kernel-code",
                    &cd.code,
                ));
            }
            (info, Some(prog), diags, true)
        }
        Err(err) => {
            if err.diagnostics.is_empty() {
                diags.push(kernel_diagnostic(
                    &src.display,
                    &src.data,
                    src.hash,
                    err.code,
                    &hi_kernel::ast::KernelError::msg(err.message),
                ));
            } else {
                diags.extend(err.diagnostics);
            }
            (info, None, diags, false)
        }
    }
}

fn type_string(t: &TypeExpr) -> String {
    if t.args.is_empty() {
        return t.name.clone();
    }
    let args: Vec<String> = t.args.iter().map(type_string).collect();
    format!("{}<{}>", t.name, args.join(","))
}

fn row_string(r: &Row) -> String {
    let mut items: Vec<String> = r.items.iter().map(|it| it.name.clone()).collect();
    if !r.tail.is_empty() {
        items.push(format!("|{}", r.tail));
    }
    format!("{{{}}}", items.join(","))
}

fn grade_string(g: &GradeExpr) -> String {
    match g.kind {
        GradeKind::Int => g.value.to_string(),
        GradeKind::Var | GradeKind::Inf => g.name.clone(),
        _ => {
            let args: Vec<String> = g.args.iter().map(grade_string).collect();
            format!("{}({})", g.name, args.join(","))
        }
    }
}

/// Converts a [`CborValue`] into a deterministic [`serde_json::Value`] for JSON output.
#[must_use]
pub fn cbor_to_json(v: &CborValue) -> Value {
    match v {
        CborValue::Null => Value::Null,
        CborValue::Bool(b) => Value::Bool(*b),
        CborValue::Uint(u) => Value::Number(Number::from(*u)),
        CborValue::NegInt(n) => Value::Number(Number::from(*n)),
        CborValue::Float(f) => Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        CborValue::Bytes(bytes) => {
            if bytes.len() == 32 {
                Value::String(hex_encode(bytes))
            } else {
                Value::String(format!("0x{}", hex_encode(bytes)))
            }
        }
        CborValue::Text(s) => Value::String(s.clone()),
        CborValue::Array(items) => Value::Array(items.iter().map(cbor_to_json).collect()),
        CborValue::Map(entries) => {
            let mut map = Map::new();
            for (k, val) in entries {
                let key = match k {
                    CborValue::Text(s) => s.clone(),
                    other => cbor_to_json(other).to_string(),
                };
                map.insert(key, cbor_to_json(val));
            }
            Value::Object(map)
        }
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Returns the toolchain version constant (`"hilang-2.0.0"`).
#[must_use]
pub const fn toolchain_version() -> &'static str {
    VERSION
}
