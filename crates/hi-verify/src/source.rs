//! Source discovery, CST helpers, source editing utilities, and the shared
//! `Program` wrapper for verification suites.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hi_base::{Diagnostic, Mult, Severity};
use hi_compiler::{CompileError, Options, Program as CompilerProgram, Report};
use hi_hash::Hash;
use hi_syntax::{Binder, BinderKind, Decl, DeclKind, File, TypeExpr, TypeKind};
use parking_lot::Mutex;

use crate::error::{Outcome, VerifyError};
use crate::exec::{host_triple, run_binary};

/// The eBPF target triple.
pub const BPF_TRIPLE: &str = "bpfel-unknown-none";

/// A `.hi` source file loaded from disk.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: PathBuf,
    pub data: Vec<u8>,
}

/// Non-overlapping byte-range replacement `[lo, hi) -> text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edit {
    pub lo: usize,
    pub hi: usize,
    pub text: String,
}

/// Entry declaration names recognized by the backend.
#[must_use]
pub fn is_entry_name(name: &str) -> bool {
    matches!(name, "main" | "hi_main" | "@main")
}

/// Applies non-overlapping byte-offset edits to `src`.
#[must_use]
pub fn apply_edits(src: &[u8], mut edits: Vec<Edit>) -> Vec<u8> {
    edits.sort_by_key(|e| e.lo);
    let mut out = Vec::with_capacity(src.len() + 64);
    let mut at = 0usize;
    for e in edits {
        let lo = e.lo.min(src.len());
        let hi = e.hi.min(src.len());
        if lo >= at {
            out.extend_from_slice(&src[at..lo]);
            out.extend_from_slice(e.text.as_bytes());
            at = hi;
        }
    }
    if at < src.len() {
        out.extend_from_slice(&src[at..]);
    }
    out
}

/// Parses HILANG source bytes into a surface CST [`File`].
pub fn parse_source(src: &[u8]) -> Result<File, VerifyError> {
    hi_syntax::parse(src, Hash::bytes(src)).map_err(|errs| VerifyError::Parse(errs.to_string()))
}

/// Returns the leading indentation of top-level declarations in `f`.
#[must_use]
pub fn decl_indent(src: &[u8], f: &File) -> String {
    if let Some(d) = f.decls.first() {
        let lo = (d.span.lo as usize).min(src.len());
        let line_start = src[..lo]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |p| p + 1);
        return " ".repeat(lo.saturating_sub(line_start));
    }
    "  ".to_owned()
}

/// Returns `src` with existing entry declarations removed and `decl` appended.
#[must_use]
pub fn with_entry(src: &[u8], f: &File, decl: &str) -> Vec<u8> {
    let edits: Vec<Edit> = f
        .decls
        .iter()
        .filter(|d| is_entry_name(&d.name))
        .map(|d| Edit {
            lo: d.span.lo as usize,
            hi: d.span.hi as usize,
            text: String::new(),
        })
        .collect();
    let mut out = apply_edits(src, edits);
    if !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    out.extend_from_slice(decl_indent(src, f).as_bytes());
    out.extend_from_slice(decl.as_bytes());
    out.push(b'\n');
    out
}

/// Renders an `i64` as a HILANG integer literal valid in any expression position.
#[must_use]
pub fn int_literal(v: i64) -> String {
    if v >= 0 {
        v.to_string()
    } else if v == i64::MIN {
        "(0 - 9223372036854775807 - 1)".to_owned()
    } else {
        format!("(0 - {})", -v)
    }
}

/// Parses a literal produced by [`int_literal`].
#[must_use]
pub fn parse_int_literal(s: &str) -> Option<i64> {
    let s = s.trim();
    if s == "(0 - 9223372036854775807 - 1)" {
        return Some(i64::MIN);
    }
    if let Some(inner) = s.strip_prefix("(0 - ").and_then(|t| t.strip_suffix(')')) {
        let v: i64 = inner.trim().parse().ok()?;
        return v.checked_neg();
    }
    s.parse().ok()
}

/// Returns a declaration's explicit runtime binders (excluding erased `0` binders).
#[must_use]
pub fn runtime_binders(d: &Decl) -> Vec<&Binder> {
    d.binders
        .iter()
        .filter(|b| b.kind == BinderKind::Explicit && b.mult != Mult::Erased)
        .collect()
}

/// Reports whether a declaration carries an attribute named `name`.
#[must_use]
pub fn has_attr(d: &Decl, name: &str) -> bool {
    d.attributes.iter().any(|a| a.name == name)
}

/// Returns the parameter generator kind (`"int"`, `"nat"`, or `"bool"`) for `ty`.
#[must_use]
pub fn param_kind(ty: Option<&TypeExpr>) -> Option<&'static str> {
    let mut base = ty?;
    loop {
        match base.kind {
            TypeKind::Refine => base = base.left.as_deref()?,
            TypeKind::Paren => base = base.result.as_deref()?,
            _ => break,
        }
    }
    match base.name.as_str() {
        "Int" => Some("int"),
        "Nat" => Some("nat"),
        "Bool" => Some("bool"),
        _ => None,
    }
}

/// Reports whether the native entry ABI admits `d`'s runtime parameters.
#[must_use]
pub fn entry_admits(d: &Decl) -> bool {
    let binders = runtime_binders(d);
    for b in &binders {
        let Some(orig_ty) = b.ty.as_ref() else {
            continue;
        };
        let mut t = orig_ty;
        loop {
            match t.kind {
                TypeKind::Refine => {
                    if let Some(left) = t.left.as_deref() {
                        t = left;
                    } else {
                        break;
                    }
                }
                TypeKind::Paren => {
                    if let Some(res) = t.result.as_deref() {
                        t = res;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        let ok_scalar =
            t.kind == TypeKind::Name && t.args.is_empty() && matches!(t.name.as_str(), "Int" | "Nat");
        let ok_argv = binders.len() == 1
            && orig_ty.kind == TypeKind::Name
            && orig_ty.args.len() == 1
            && matches!(orig_ty.name.as_str(), "Array" | "List")
            && orig_ty.args[0].name == "String";
        if !ok_scalar && !ok_argv {
            return false;
        }
    }
    true
}

/// Selects the declaration that the backend runs as the program entry.
#[must_use]
pub fn entry_decl(f: &File) -> Option<&Decl> {
    let fns: Vec<&Decl> = f
        .decls
        .iter()
        .filter(|d| d.kind == DeclKind::Fn && d.body.is_some())
        .collect();
    if let Some(&d) = fns
        .iter()
        .find(|d| is_entry_name(&d.name) && runtime_binders(d).len() <= 1)
    {
        return Some(d);
    }
    if let Some(&d) = fns
        .iter()
        .find(|d| runtime_binders(d).len() == 1 && entry_admits(d))
    {
        return Some(d);
    }
    if let Some(&d) = fns.iter().find(|d| runtime_binders(d).is_empty()) {
        return Some(d);
    }
    fns.first().copied()
}

/// Reports whether `src` contains a function the backend can run as an entry.
#[must_use]
pub fn is_program(src: &[u8]) -> bool {
    parse_source(src).ok().is_some_and(|f| entry_decl(&f).is_some())
}

/// Returns the first error diagnostic in `diags`, if any.
#[must_use]
pub fn first_error_diag(diags: &[Diagnostic]) -> Option<&Diagnostic> {
    diags.iter().find(|d| d.severity == Severity::Error)
}

/// Formats a structured [`Diagnostic`] for human-readable case details.
#[must_use]
pub fn format_diag(d: &Diagnostic) -> String {
    let base = format!("{}: {}", d.code, d.message);
    if !d.span.file.is_empty() {
        format!("{}:{}:{}: {base}", d.span.file, d.span.line, d.span.col)
    } else {
        base
    }
}

/// Formats the first error diagnostic of `diags`, or `fallback` if none.
#[must_use]
pub fn first_error_text(diags: &[Diagnostic], fallback: &str) -> String {
    first_error_diag(diags)
        .map(format_diag)
        .unwrap_or_else(|| fallback.to_owned())
}

/// Recursively loads all `.hi` files under `paths` in deterministic lexical order.
pub fn load_sources(paths: &[PathBuf]) -> Result<Vec<SourceFile>, VerifyError> {
    let mut files = Vec::new();
    for root in paths {
        collect_hi_files(root, &mut files)?;
    }
    files.sort();
    files.dedup();
    let mut out = Vec::with_capacity(files.len());
    for path in files {
        let data = std::fs::read(&path)?;
        out.push(SourceFile { path, data });
    }
    Ok(out)
}

fn collect_hi_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), VerifyError> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if path.extension().and_then(|e| e.to_str()) == Some("hi") && fname != "BUILD.hi" {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if meta.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for entry in entries {
            let name = entry
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if name.starts_with('.') {
                continue;
            }
            collect_hi_files(&entry, out)?;
        }
    }
    Ok(())
}

/// Filters `srcs` to top-level program roots (excluding library modules imported
/// by another source in `srcs`).
pub fn program_roots(srcs: &[SourceFile]) -> Result<Vec<SourceFile>, VerifyError> {
    let mut imported: BTreeSet<String> = BTreeSet::new();
    let mut parsed_modules: Vec<Option<String>> = Vec::with_capacity(srcs.len());
    for s in srcs {
        match parse_source(&s.data) {
            Ok(f) => {
                for d in &f.decls {
                    if d.kind == DeclKind::Import && !d.path.is_empty() {
                        imported.insert(d.path.clone());
                    }
                }
                parsed_modules.push(Some(f.module));
            }
            Err(_) => parsed_modules.push(None),
        }
    }
    let mut roots = Vec::new();
    for (s, mod_name) in srcs.iter().zip(parsed_modules) {
        let is_imported = mod_name.as_deref().is_some_and(|m| imported.contains(m));
        if !is_imported {
            roots.push(s.clone());
        }
    }
    Ok(roots)
}

/// Baseline CPU level for cross targets where `"native"` is not defined.
#[must_use]
pub fn baseline_cpu(triple: &str) -> &'static str {
    match triple {
        "x86_64-unknown-linux-gnu" | "x86_64-unknown-none-elf" => "x86-64",
        "aarch64-unknown-linux-gnu" => "armv8-a",
        "riscv64-unknown-linux-gnu" => "rv64gc",
        _ => "",
    }
}

struct SharedFront {
    src: Vec<u8>,
    path: PathBuf,
    prog: Option<CompilerProgram>,
}

/// A HILANG source under test, optionally sharing a front-end compilation
/// across multiple target/optimization back-end builds.
#[derive(Clone)]
pub struct Program {
    pub path: PathBuf,
    pub src: Vec<u8>,
    pub opt: Options,
    front: Option<Arc<Mutex<SharedFront>>>,
}

impl Program {
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, src: Vec<u8>, opt: Options) -> Self {
        Self {
            path: path.into(),
            src,
            opt,
            front: None,
        }
    }

    /// Returns a clone whose copies share a single front-end compilation.
    #[must_use]
    pub fn shared(&self) -> Self {
        let mut p = self.clone();
        if p.front.is_none() {
            p.front = Some(Arc::new(Mutex::new(SharedFront {
                src: Vec::new(),
                path: PathBuf::new(),
                prog: None,
            })));
        }
        p
    }

    /// Returns a clone with no shared front-end cache (forces full compilation).
    #[must_use]
    pub fn unshared(&self) -> Self {
        let mut p = self.clone();
        p.front = None;
        p
    }

    /// Runs `hi_compiler::Program::frontend` and returns a shared `Program`
    /// caching the checked front end together with its [`Report`].
    pub fn checked(&self) -> Result<(Self, Report), CompileError> {
        let mut o = self.opt.clone();
        o.source_path = Some(self.path.clone());
        let (prog, rep) = CompilerProgram::frontend(&self.src, &o)?;
        let mut p = self.clone();
        p.front = Some(Arc::new(Mutex::new(SharedFront {
            src: self.src.clone(),
            path: self.path.clone(),
            prog: Some(prog),
        })));
        Ok((p, rep))
    }

    /// Compiles `self` under `opts`, reusing the cached front end when available.
    pub fn compile(&self, opts: &Options) -> Result<(Vec<u8>, Report), CompileError> {
        let Some(shared) = &self.front else {
            return hi_compiler::compile(&self.src, opts);
        };
        let mut guard = shared.lock();
        if guard.prog.is_none() || guard.path != self.path || guard.src != self.src {
            let (prog, _) = CompilerProgram::frontend(&self.src, opts)?;
            guard.src = self.src.clone();
            guard.path = self.path.clone();
            guard.prog = Some(prog);
        }
        if let Some(prog) = guard.prog.as_ref() {
            match prog.backend(opts) {
                Ok(res) => return Ok(res),
                Err(e) if e.code == "E.OPTIONS" => {
                    drop(guard);
                    return hi_compiler::compile(&self.src, opts);
                }
                Err(e) => return Err(e),
            }
        }
        drop(guard);
        hi_compiler::compile(&self.src, opts)
    }

    /// Compiles `self` for `triple` as an executable (`emit = "elf"`).
    pub fn build(
        &self,
        triple: &str,
        mutate: Option<&dyn Fn(&mut Options)>,
    ) -> Result<Vec<u8>, VerifyError> {
        let host = host_triple()?;
        let mut o = self.opt.clone();
        o.target = triple.to_owned();
        o.emit = "elf".to_owned();
        o.source_path = Some(self.path.clone());
        o.target_cpu = if triple == host {
            String::new()
        } else {
            baseline_cpu(triple).to_owned()
        };
        if let Some(m) = mutate {
            m(&mut o);
        }
        match self.compile(&o) {
            Ok((out, _)) => Ok(out),
            Err(err) => {
                if err.code == "E.UNHANDLED"
                    || first_error_diag(&err.diagnostics).is_some_and(|d| d.code == "E.UNHANDLED")
                {
                    return Err(VerifyError::NotRunnable(first_error_text(
                        &err.diagnostics,
                        &err.message,
                    )));
                }
                Err(VerifyError::Compiler {
                    code: err.code.to_owned(),
                    message: first_error_text(&err.diagnostics, &err.message),
                })
            }
        }
    }

    /// Compiles and runs `self` natively on the host machine.
    pub fn native(&self, args: &[&str]) -> Result<Outcome, VerifyError> {
        let host = host_triple()?;
        let bin = self.build(&host, None)?;
        run_binary(&host, &bin, args)
    }

    /// Compiles `self` for `bpfel-unknown-none` and executes it in `hi-emu`.
    pub fn bpf(&self, args: &[&str]) -> Result<Outcome, VerifyError> {
        let bin = self.build(BPF_TRIPLE, None)?;
        run_binary(BPF_TRIPLE, &bin, args)
    }
}
