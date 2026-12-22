//! Interactive REPL session (`hirepl`) maintaining a chained sequence of
//! content-addressed modules `repl::c1`, `repl::c2`, … and evaluating
//! expressions via [`crate::interpret_with_packages`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hi_base::DiagSpan;
use hi_build::pkgs::Workspace;
use hi_hash::Hash;
use hi_kernel::ast::{ModuleData, Term, TermKind, signature_of};
use parking_lot::Mutex;

use crate::compiler::interpret_with_packages;
use crate::diag::{CompileError, Locator, line_col};
use crate::options::{
    Options, PkgRoot, check_workspace_file, discover_workspace, effective_core_solver,
    resolve_module,
};

/// Default interpreter step limit for one REPL evaluation.
pub const REPL_FUEL: usize = 50_000_000;

/// Help text returned by `:help`.
pub const REPL_HELP: &str = "\
<declarations>   check them and add them to the session
<expression>     evaluate it and print its value (with its Display instance)
:type <expr>     show the expression's type
:{ ... :}        a multi-line input
:decls           the session's declarations
:reset           forget the session's declarations
:help            show this help
:quit            end the session";

/// Outcome of feeding one line or command to [`ReplSession::eval_line`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplOutcome {
    /// Normal output text (empty for silent commands like `:reset` or comments).
    Output(String),
    /// Continuing a multi-line `:{ ... :}` input block.
    Continue,
    /// User requested session termination (`:quit` or `:exit`).
    Quit,
}

/// Synthetic REPL wrapper module together with line/column/byte offset tables
/// mapping wrapper positions back into user-relative input coordinates (port of
/// Go `replText.describe`).
struct ReplWrapper {
    text: String,
    hash: Hash,
    /// 1-based starting line in `text` where user input begins.
    start_line: u32,
    /// ASCII indentation prepended to each line of user input.
    indent: usize,
    /// Byte offset of each line in the original user input.
    user_line_starts: Vec<usize>,
    /// Byte length of each line in the original user input.
    user_line_lens: Vec<usize>,
    /// Byte offset of each user line's content (after `indent`) inside `text`.
    wrapped_line_starts: Vec<usize>,
}

impl ReplWrapper {
    fn build(prefix: &str, user_input: &str, pad: &str, suffix: &str) -> Self {
        let start_line = (prefix.bytes().filter(|&b| b == b'\n').count() + 1) as u32;
        let mut text = String::with_capacity(prefix.len() + user_input.len() + suffix.len() + 64);
        text.push_str(prefix);

        let mut user_line_starts = Vec::new();
        let mut user_line_lens = Vec::new();
        let mut wrapped_line_starts = Vec::new();
        let mut user_off = 0usize;

        for line in user_input.split('\n') {
            user_line_starts.push(user_off);
            user_line_lens.push(line.len());
            text.push_str(pad);
            wrapped_line_starts.push(text.len());
            text.push_str(line);
            text.push('\n');
            user_off += line.len() + 1;
        }
        text.push_str(suffix);

        let hash = Hash::bytes(text.as_bytes());
        Self {
            text,
            hash,
            start_line,
            indent: pad.len(),
            user_line_starts,
            user_line_lens,
            wrapped_line_starts,
        }
    }

    fn remap_byte_offset(&self, raw_off: usize) -> Option<(u32, u32, u32)> {
        let (raw_line, raw_col) = line_col(self.text.as_bytes(), raw_off);
        if raw_line < self.start_line {
            return None;
        }
        let idx = (raw_line - self.start_line) as usize;
        if idx >= self.user_line_starts.len() {
            return None;
        }
        let user_line = (idx + 1) as u32;
        let user_col = raw_col.saturating_sub(self.indent as u32).max(1);
        let wrapped_start = self.wrapped_line_starts[idx];
        let rel_in_line = raw_off
            .saturating_sub(wrapped_start)
            .min(self.user_line_lens[idx]);
        let user_off = (self.user_line_starts[idx] + rel_in_line) as u32;
        Some((user_line, user_col, user_off))
    }

    fn matches_file(&self, file: &str, extra_name: Option<&str>) -> bool {
        file.is_empty()
            || file == "<repl>"
            || file == self.hash.to_hex()
            || extra_name.is_some_and(|n| file == n)
    }

    fn remap_span(&self, span: &DiagSpan, extra_name: Option<&str>) -> Option<DiagSpan> {
        if !self.matches_file(&span.file, extra_name) {
            return None;
        }
        let (line, col, lo) = self.remap_byte_offset(span.lo as usize)?;
        let hi = self
            .remap_byte_offset(span.hi as usize)
            .map(|(_, _, h)| h.max(lo))
            .unwrap_or(lo);
        Some(DiagSpan {
            file: "<repl>".to_owned(),
            line,
            col,
            lo,
            hi,
        })
    }

    fn describe(&self, mut err: CompileError, extra_name: Option<&str>) -> CompileError {
        let mut first_remapped: Option<(u32, u32, String)> = None;
        for d in &mut err.diagnostics {
            if let Some(mapped) = self.remap_span(&d.span, extra_name) {
                if first_remapped.is_none() {
                    first_remapped = Some((mapped.line, mapped.col, d.message.clone()));
                }
                d.span = mapped;
            }
        }
        if let Some((line, col, msg)) = first_remapped {
            err.message = format!("{line}:{col}: {msg}");
        }
        err
    }
}

/// Incremental REPL session holding chained `repl::c1`, `repl::c2`, … modules
/// in memory so each new input elaborates against the sealed chain without
/// temp-directory leaks.
pub struct ReplSession {
    opts: Options,
    packages: BTreeMap<String, PkgRoot>,
    workspace: Option<Arc<Workspace>>,
    counter: usize,
    head_import: String,
    decls: Vec<String>,
    names: BTreeSet<String>,
    modules: BTreeMap<String, Vec<u8>>,
    in_block: bool,
    block_lines: Vec<String>,
}

impl ReplSession {
    /// Creates a new REPL session inheriting module paths, solver settings, and
    /// discovered enclosing `hi.pkg`/`hi.lock` workspace packages from `opts`.
    #[must_use]
    pub fn new(mut opts: Options) -> Self {
        let discovery_anchor = opts
            .source_path
            .clone()
            .or_else(|| std::env::current_dir().ok().map(|d| d.join("repl.hi")));
        let workspace = discover_workspace(discovery_anchor.as_deref())
            .ok()
            .flatten();
        let packages = workspace
            .as_ref()
            .map(|ws| ws.graph.roots())
            .unwrap_or_default();

        opts.source_path = Some(PathBuf::from("<repl>"));
        if opts.emit.is_empty() {
            opts.emit = "obj".to_owned();
        }
        Self {
            opts,
            packages,
            workspace,
            counter: 0,
            head_import: String::new(),
            decls: Vec::new(),
            names: BTreeSet::new(),
            modules: BTreeMap::new(),
            in_block: false,
            block_lines: Vec::new(),
        }
    }

    /// Creates a new REPL session with explicit workspace package roots.
    #[must_use]
    pub fn with_packages(mut opts: Options, packages: BTreeMap<String, PkgRoot>) -> Self {
        opts.source_path = Some(PathBuf::from("<repl>"));
        if opts.emit.is_empty() {
            opts.emit = "obj".to_owned();
        }
        Self {
            opts,
            packages,
            workspace: None,
            counter: 0,
            head_import: String::new(),
            decls: Vec::new(),
            names: BTreeSet::new(),
            modules: BTreeMap::new(),
            in_block: false,
            block_lines: Vec::new(),
        }
    }

    /// Resets all accepted session declarations while preserving options and packages.
    pub fn reset(&mut self) {
        self.head_import.clear();
        self.decls.clear();
        self.names.clear();
        self.in_block = false;
        self.block_lines.clear();
    }

    /// Returns the accepted declaration texts in order.
    #[must_use]
    pub fn decls(&self) -> &[String] {
        &self.decls
    }

    /// Returns whether the session is currently collecting a `:{ ... :}` block.
    #[must_use]
    pub fn in_multiline_block(&self) -> bool {
        self.in_block
    }

    /// Processes a single line of input, handling multi-line `:{ ... :}` blocks,
    /// `:type`, `:decls`, `:reset`, `:help`, `:quit`, expressions, and declarations.
    pub fn eval_line(&mut self, raw_line: &str) -> Result<ReplOutcome, CompileError> {
        if self.in_block {
            if raw_line.trim() != ":}" {
                self.block_lines.push(raw_line.to_owned());
                return Ok(ReplOutcome::Continue);
            }
            self.in_block = false;
            let combined = self.block_lines.join("\n");
            self.block_lines.clear();
            return self.eval_input(&combined);
        }

        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            return Ok(ReplOutcome::Output(String::new()));
        }
        if trimmed == ":{" {
            self.in_block = true;
            self.block_lines.clear();
            return Ok(ReplOutcome::Continue);
        }
        self.eval_input(trimmed)
    }

    /// Evaluates one complete command, expression, or declaration block.
    pub fn eval_input(&mut self, input: &str) -> Result<ReplOutcome, CompileError> {
        let trimmed = input.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            return Ok(ReplOutcome::Output(String::new()));
        }
        if trimmed == ":quit" || trimmed == ":exit" {
            return Ok(ReplOutcome::Quit);
        }
        if trimmed == ":help" {
            return Ok(ReplOutcome::Output(REPL_HELP.to_owned()));
        }
        if trimmed == ":decls" {
            return Ok(ReplOutcome::Output(self.decls.join("\n")));
        }
        if trimmed == ":reset" {
            self.reset();
            return Ok(ReplOutcome::Output(String::new()));
        }
        if let Some(rest) = trimmed.strip_prefix(":type") {
            let expr = rest.trim();
            if expr.is_empty() {
                return Err(CompileError::simple("E.REPL", "usage: :type <expr>"));
            }
            let ty = self.type_of(expr)?;
            return Ok(ReplOutcome::Output(format!("{expr} : {ty}")));
        }
        if trimmed.starts_with(':') {
            let cmd = trimmed.split_whitespace().next().unwrap_or(trimmed);
            return Err(CompileError::simple(
                "E.REPL",
                format!("unknown command {cmd} (:help lists them)"),
            ));
        }

        if is_expression(trimmed) {
            let out = self.eval_expr(trimmed)?;
            Ok(ReplOutcome::Output(out))
        } else {
            let defined = self.declare(trimmed)?;
            Ok(ReplOutcome::Output(defined.join("\n")))
        }
    }

    /// Computes the checked CORE type of `expr` in the current session.
    pub fn type_of(&self, expr: &str) -> Result<Term, CompileError> {
        let wrapped = self.wrap_eval(expr, "0");
        let md = self
            .check_module(&wrapped.text)
            .map_err(|e| wrapped.describe(e, None))?;
        for d in &md.decls {
            if d.name == "main"
                && let Some(body) = d.body.as_deref()
                && body.kind == TermKind::Let
                && let Some(bind) = body.binds.first()
                && let Some(ty) = bind.ty.as_deref()
            {
                return Ok(ty.clone());
            }
        }
        Err(CompileError::simple(
            "E.REPL",
            "the elaborated entry does not bind the expression",
        ))
    }

    /// Evaluates `expr` in the current session using [`crate::interpret_with_packages`]
    /// and returns the formatted value / stdout output.
    pub fn eval_expr(&self, expr: &str) -> Result<String, CompileError> {
        let ty = self.type_of(expr)?;
        let ty_str = ty.to_string();

        // Unit values produce no printed result, only any stdout side effects.
        if ty_str == "()" || ty_str == "Unit" {
            let wrapped = self.wrap_eval(expr, "0");
            let interp = self
                .run_interpreter(&wrapped.text)
                .map_err(|e| wrapped.describe(e, None))?;
            let mut out = String::from_utf8_lossy(&interp.stdout).into_owned();
            if interp.trapped {
                out.push_str("trap\n");
            }
            return Ok(out.trim_end_matches('\n').to_owned());
        }

        // Direct numeric/boolean evaluation path via MIR interpreter exit word.
        if matches!(ty_str.as_str(), "Int" | "Nat" | "Bool") {
            let wrapped = self.wrap_eval(expr, "it");
            let interp = self
                .run_interpreter(&wrapped.text)
                .map_err(|e| wrapped.describe(e, None))?;
            if interp.trapped {
                return Ok("trap".to_owned());
            }
            let prefix = String::from_utf8_lossy(&interp.stdout);
            let val_str = match ty_str.as_str() {
                "Bool" => {
                    if interp.exit != 0 {
                        "true".to_owned()
                    } else {
                        "false".to_owned()
                    }
                }
                "Nat" => interp.exit.to_string(),
                _ => (interp.exit as i64).to_string(),
            };
            if prefix.is_empty() {
                return Ok(val_str);
            }
            return Ok(format!("{prefix}{val_str}"));
        }

        // General Display printing path via `std::io::println`.
        let println_wrap = self.wrap_eval(expr, "let _printed = std::io::println it in 0");
        match self.check_module(&println_wrap.text) {
            Ok(_) => {
                let interp = self
                    .run_interpreter(&println_wrap.text)
                    .map_err(|e| println_wrap.describe(e, None))?;
                let mut out = String::from_utf8_lossy(&interp.stdout).into_owned();
                if interp.trapped {
                    out.push_str("trap\n");
                }
                Ok(out.trim_end_matches('\n').to_owned())
            }
            Err(check_err) => {
                let remapped = println_wrap.describe(check_err, None);
                Err(CompileError::new(
                    "E.REPL",
                    format!(
                        "a value of type {ty_str} cannot be printed (an instance of Display {ty_str} prints it): {}",
                        remapped.message
                    ),
                    remapped.diagnostics,
                ))
            }
        }
    }

    /// Checks `input` as one or more declarations, chains a new `repl::cN`
    /// module, and returns the declared names with their checked types.
    pub fn declare(&mut self, input: &str) -> Result<Vec<String>, CompileError> {
        let next_n = self.counter + 1;
        let mod_name = format!("repl::c{next_n}");
        let rel = format!("repl/c{next_n}.hi");
        let prefix = self.header(&mod_name);
        let wrapper = ReplWrapper::build(&prefix, input, "  ", "");
        let mod_bytes = wrapper.text.as_bytes();
        let mod_hash = wrapper.hash;
        let loc = Locator::new(Some(Path::new("<repl>")), mod_bytes, mod_hash);

        let parsed = hi_syntax::parse(mod_bytes, mod_hash).map_err(|errs| {
            let diags = loc.syntax_diagnostics("E.SYNTAX", &errs);
            wrapper.describe(
                CompileError::new("E.SYNTAX", errs.to_string(), diags),
                Some(&rel),
            )
        })?;

        if let Some(ws) = &self.workspace {
            check_workspace_file(ws, &parsed, Some(Path::new("<repl>")), mod_bytes, &loc)
                .map_err(|e| wrapper.describe(e, Some(&rel)))?;
        }

        let mut fresh = Vec::new();
        for d in &parsed.decls {
            if !d.name.is_empty() {
                if self.names.contains(&d.name) {
                    return Err(CompileError::simple(
                        "E.REPL",
                        format!(
                            "{} is already defined in this session (:reset forgets the session)",
                            d.name
                        ),
                    ));
                }
                fresh.push(d.name.clone());
            }
            for c in &d.ctors {
                if !c.name.is_empty() {
                    if self.names.contains(&c.name) {
                        return Err(CompileError::simple(
                            "E.REPL",
                            format!(
                                "{} is already defined in this session (:reset forgets the session)",
                                c.name
                            ),
                        ));
                    }
                    fresh.push(c.name.clone());
                }
            }
        }

        // Insert provisionally, check via probe import so the module is sealed, roll back on error.
        self.modules.insert(mod_name.clone(), mod_bytes.to_vec());
        self.modules.insert(rel.clone(), mod_bytes.to_vec());

        let use_line = format!("  @[open] import {mod_name} hash \"{mod_hash}\"\n");
        let probe = format!("module repl::probe where\n{use_line}");
        let md = match self.check_module(&probe) {
            Ok(md) => md,
            Err(e) => {
                self.modules.remove(&mod_name);
                self.modules.remove(&rel);
                return Err(wrapper.describe(e, Some(&rel)));
            }
        };

        self.counter = next_n;
        self.head_import = use_line;
        self.decls.push(input.to_owned());
        for n in fresh {
            self.names.insert(n);
        }

        let prefix = format!("{mod_name}::");
        let mut out = Vec::new();
        for d in &md.decls {
            let Some(short) = d.name.strip_prefix(&prefix) else {
                continue;
            };
            match d.kind.as_str() {
                "fn" | "theorem" | "lemma" => {
                    out.push(format!("{short} : {}", signature_of(d)));
                }
                _ => out.push(format!("{} {short}", d.kind)),
            }
        }
        Ok(out)
    }

    fn header(&self, name: &str) -> String {
        format!("module {name} where\n{}", self.head_import)
    }

    fn wrap_eval(&self, expr: &str, rest: &str) -> ReplWrapper {
        let prefix = format!(
            "{}  fn main : Int\n    = let it =\n",
            self.header("repl::eval")
        );
        let suffix = format!("      in {rest}\n");
        ReplWrapper::build(&prefix, expr, "        ", &suffix)
    }

    fn merged_files(&self) -> BTreeMap<String, Vec<u8>> {
        let mut files = self.opts.files.clone();
        for (k, v) in &self.modules {
            files.insert(k.clone(), v.clone());
        }
        files
    }

    fn check_module(&self, src: &str) -> Result<ModuleData, CompileError> {
        let bytes = src.as_bytes();
        let h = Hash::bytes(bytes);
        let loc_mutex = Mutex::new(Locator::new(Some(Path::new("<repl>")), bytes, h));
        let parsed = hi_syntax::parse(bytes, h).map_err(|errs| {
            let diags = loc_mutex.lock().syntax_diagnostics("E.SYNTAX", &errs);
            CompileError::new("E.SYNTAX", errs.to_string(), diags)
        })?;

        let files = self.merged_files();
        let resolver_fn = |path: &str| {
            resolve_module(
                path,
                &files,
                &self.packages,
                &self.opts.module_paths,
                Some(&loc_mutex),
            )
        };
        let core_mod = hi_core::elaborate_parsed(
            parsed,
            Some(&resolver_fn),
            hi_core::Options {
                solver: effective_core_solver(&self.opts.solver),
            },
        )
        .map_err(|e| {
            let diag = loc_mutex.lock().kernel_diagnostic("E.ELABORATE", &e);
            CompileError::new("E.ELABORATE", e.to_string(), vec![diag])
        })?;

        hi_kernel::check_and_decode(&core_mod).map_err(|e| {
            let diag = loc_mutex.lock().kernel_diagnostic("E.CHECK", &e);
            CompileError::new("E.CHECK", e.to_string(), vec![diag])
        })
    }

    fn run_interpreter(&self, src: &str) -> Result<hi_mir::Interpretation, CompileError> {
        let mut opts = self.opts.clone();
        opts.files = self.merged_files();
        let (res, _) =
            interpret_with_packages(src.as_bytes(), &opts, self.packages.clone(), &[], REPL_FUEL)?;
        Ok(res)
    }
}

fn indent_lines(text: &str, pad: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    for line in text.split('\n') {
        out.push_str(pad);
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn is_expression(input: &str) -> bool {
    let probe = format!(
        "module repl::probe where\n  fn main : Int\n    = let it =\n{}      in 0\n",
        indent_lines(input, "        ")
    );
    let bytes = probe.as_bytes();
    hi_syntax::parse(bytes, Hash::bytes(bytes))
        .map(|f| f.decls.len() == 1)
        .unwrap_or(false)
}
