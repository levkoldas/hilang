//! CORE-level linter (`hilint`) with all 6 semantic rules and non-overlapping
//! byte-range auto-fixes (`--fix`).
//!
//! Rules:
//! 1. `unused-binding` (`W.LINT.UNUSED_BINDING`) — parameter, `let`, lambda, or pattern binder never used
//! 2. `shadowing` (`W.LINT.SHADOWING`) — inner binder shadowing an active outer binder
//! 3. `redundant-refinement` (`W.LINT.REDUNDANT_REFINEMENT`) — parameter refinement provable from the base type alone
//! 4. `unreachable-arm` (`W.LINT.UNREACHABLE_ARM`) — match arm covered by earlier arms (`core-coverage`)
//! 5. `wide-effect-row` (`W.LINT.WIDE_EFFECT_ROW`) — declared closed effect row containing unperformed effects
//! 6. `missing-total` (`W.LINT.MISSING_TOTAL`) — function without `total`/`partial` accepted by kernel as `total`

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use hi_base::{DiagSpan, Diagnostic, Fix, LineIndex, Severity, Span, TextEdit};
use hi_core::Options as CoreOptions;
use hi_hash::Hash;
use hi_kernel::ast::{
    CoreDiagnostic, Decl as CoreDecl, ModuleData, Pattern, PatternKind, Term, TermKind,
};
use hi_syntax::{Decl as SyntaxDecl, Expr, File, MatchCase, TypeKind};

use crate::diag::{CompileError, Locator, fact, span_in_str};
use crate::options::{
    PkgRoot, check_workspace_file, discover_workspace, has_module_resolver, resolve_module,
};

/// Canonical lint rules in documentation order.
pub const LINT_RULES: &[&str] = &[
    "unused-binding",
    "shadowing",
    "redundant-refinement",
    "unreachable-arm",
    "wide-effect-row",
    "missing-total",
];

/// Structured lint diagnostic returned by [`lint`] and [`lint_analyzed`].
pub type LintDiagnostic = Diagnostic;

/// Formats a canonical lint diagnostic code: `"W.LINT.<RULE_UPPER>"` for
/// warnings/info or `"E.LINT.<RULE_UPPER>"` for errors.
#[must_use]
pub fn lint_code(rule: &str, severity: Severity) -> String {
    let prefix = match severity {
        Severity::Error => "E.LINT",
        Severity::Warning | Severity::Info => "W.LINT",
    };
    format!("{prefix}.{}", rule.replace('-', "_").to_ascii_uppercase())
}

/// Options configuring a [`lint`] or [`lint_analyzed`] run.
#[derive(Debug, Clone, Default)]
pub struct LintOptions {
    /// If non-empty, only report findings whose rule is in this list.
    pub only: Vec<String>,
    /// Module search paths for imports.
    pub module_paths: Vec<PathBuf>,
    /// In-memory module map for hermetic builds.
    pub files: BTreeMap<String, Vec<u8>>,
    /// Logical path of the linted source file (for diagnostics).
    pub source_path: Option<PathBuf>,
}

/// Runs the linter on `src` at warning severity (`W.LINT.*`), returning
/// structured [`LintDiagnostic`]s with non-overlapping [`Fix`] byte-range edits
/// sorted by source position.
pub fn lint(src: &[u8], opts: &LintOptions) -> Result<Vec<LintDiagnostic>, CompileError> {
    lint_with_severity(src, opts, Severity::Warning)
}

/// Runs the linter on `src` at explicit `severity` (`W.LINT.*` for warnings,
/// `E.LINT.*` for `--level=error`).
pub fn lint_with_severity(
    src: &[u8],
    opts: &LintOptions,
    severity: Severity,
) -> Result<Vec<LintDiagnostic>, CompileError> {
    let source_hash = Hash::bytes(src);
    let loc = Locator::new(opts.source_path.as_deref(), src, source_hash);

    let file = hi_syntax::parse(src, source_hash).map_err(|errs| {
        let diags = loc.syntax_diagnostics("E.SYNTAX", &errs);
        CompileError::new("E.SYNTAX", errs.to_string(), diags)
    })?;

    let workspace = discover_workspace(opts.source_path.as_deref())?;
    let packages = workspace
        .as_ref()
        .map(|ws| ws.graph.roots())
        .unwrap_or_default();
    if let Some(ws) = &workspace {
        check_workspace_file(ws, &file, opts.source_path.as_deref(), src, &loc)?;
    }

    let core_opts = CoreOptions {
        solver: hi_core::SolverMode::Kernel,
    };
    let use_res = has_module_resolver(&opts.files, &packages, &opts.module_paths);
    let resolver_fn =
        |path: &str| resolve_module(path, &opts.files, &packages, &opts.module_paths, None);
    let resolver_opt: Option<hi_core::Resolver<'_>> = use_res.then_some(&resolver_fn);

    let core_mod = hi_core::elaborate_parsed(file.clone(), resolver_opt, core_opts).map_err(|e| {
        let diag = loc.kernel_diagnostic("E.ELABORATE", &e);
        CompileError::new("E.ELABORATE", e.to_string(), vec![diag])
    })?;
    let md = hi_kernel::check_and_decode(&core_mod).map_err(|e| {
        let diag = loc.kernel_diagnostic("E.CHECK", &e);
        CompileError::new("E.CHECK", e.to_string(), vec![diag])
    })?;

    Ok(lint_analyzed_inner(src, &file, &md, opts, &packages, severity))
}

/// Runs all semantic lint rules directly on an already-parsed CST [`File`] and
/// kernel-admitted [`ModuleData`] without re-parsing or re-elaborating `src`
/// (used by `hils` / LSP on debounce).
#[must_use]
pub fn lint_analyzed(
    src: &[u8],
    file: &File,
    md: &ModuleData,
    opts: &LintOptions,
) -> Vec<LintDiagnostic> {
    lint_analyzed_with_severity(src, file, md, opts, Severity::Warning)
}

/// Like [`lint_analyzed`], emitting diagnostics at explicit `severity`
/// (`W.LINT.*` or `E.LINT.*`).
#[must_use]
pub fn lint_analyzed_with_severity(
    src: &[u8],
    file: &File,
    md: &ModuleData,
    opts: &LintOptions,
    severity: Severity,
) -> Vec<LintDiagnostic> {
    let packages = discover_workspace(opts.source_path.as_deref())
        .ok()
        .flatten()
        .map(|ws| ws.graph.roots())
        .unwrap_or_default();
    lint_analyzed_inner(src, file, md, opts, &packages, severity)
}

fn lint_analyzed_inner(
    src: &[u8],
    file: &File,
    md: &ModuleData,
    opts: &LintOptions,
    packages: &BTreeMap<String, PkgRoot>,
    severity: Severity,
) -> Vec<LintDiagnostic> {
    let only: BTreeSet<String> = opts.only.iter().cloned().collect();
    let effective_src = if file.source.is_empty() {
        src
    } else {
        file.source.as_slice()
    };
    let src_str = std::str::from_utf8(effective_src)
        .or_else(|_| std::str::from_utf8(src))
        .unwrap_or("");
    let line_idx = LineIndex::new(src_str);
    let file_label = opts
        .source_path
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut linter = Linter {
        src: effective_src,
        src_str,
        file_label: &file_label,
        line_idx: &line_idx,
        file,
        file_hash: file.file_hash,
        only: &only,
        opts,
        packages,
        severity,
        decl: String::new(),
        out: Vec::new(),
    };

    linter.run(md);
    linter.out
}

/// Applies all non-overlapping [`TextEdit`]s from `diags` to `src` in ascending
/// byte-offset order, leaving overlapping later edits untouched.
#[must_use]
pub fn apply_fixes(src: &str, diags: &[Diagnostic]) -> String {
    let mut edits: Vec<&TextEdit> = Vec::new();
    for d in diags {
        for f in &d.fixes {
            for e in &f.edits {
                edits.push(e);
            }
        }
    }
    edits.sort_by_key(|e| e.span.lo);

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut at = 0usize;
    for e in edits {
        let lo = e.span.lo as usize;
        let hi = e.span.hi as usize;
        if lo < at || hi > bytes.len() || lo > hi {
            continue;
        }
        if !src.is_char_boundary(at) || !src.is_char_boundary(lo) || !src.is_char_boundary(hi) {
            continue;
        }
        out.push_str(&src[at..lo]);
        out.push_str(&e.text);
        at = hi;
    }
    if at <= bytes.len() && src.is_char_boundary(at) {
        out.push_str(&src[at..]);
    }
    out
}

#[derive(Clone)]
struct BinderInfo {
    renamed_to: String,
    span: Span,
    uses: Vec<Span>,
    diag_idx: Option<usize>,
}

struct Linter<'a> {
    src: &'a [u8],
    src_str: &'a str,
    file_label: &'a str,
    line_idx: &'a LineIndex,
    file: &'a File,
    file_hash: Hash,
    only: &'a BTreeSet<String>,
    opts: &'a LintOptions,
    packages: &'a BTreeMap<String, PkgRoot>,
    severity: Severity,
    decl: String,
    out: Vec<Diagnostic>,
}

impl<'a> Linter<'a> {
    fn run(&mut self, md: &ModuleData) {
        let mut by_name: BTreeMap<&str, &SyntaxDecl> = BTreeMap::new();
        for d in &self.file.decls {
            by_name.insert(d.name.as_str(), d);
        }

        for d in &md.decls {
            if d.span.file != self.file_hash {
                continue;
            }
            self.decl = d.name.clone();
            let mut scope: BTreeMap<String, Vec<BinderInfo>> = BTreeMap::new();

            for p in &d.params {
                if let Some(pt) = p.ty.as_deref() {
                    self.walk(pt, &mut scope);
                }
                self.bind(&mut scope, &p.name, p.span);
            }
            if let Some(res) = d.result.as_deref() {
                self.walk(res, &mut scope);
            }
            for c in &d.contracts {
                if let Some(ct) = c.term.as_deref() {
                    self.walk(ct, &mut scope);
                }
            }
            if let Some(m) = d.metric.as_deref() {
                self.walk(m, &mut scope);
            }
            if let Some(body) = d.body.as_deref() {
                self.walk(body, &mut scope);
            }
            for p in d.params.iter().rev() {
                self.release(&mut scope, &p.name, d.kind == "fn");
            }

            if let Some(&sd) = by_name.get(d.name.as_str()) {
                self.check_refinements(sd);
                if d.kind == "fn" && d.body.is_some() {
                    self.check_effect_row(sd, d);
                    self.check_missing_total(sd);
                }
            }
        }

        for diag in &md.diagnostics {
            if diag.span.file == self.file_hash
                && diag.code == "core-coverage"
                && diag.message.starts_with("inaccessible match arm")
            {
                self.decl.clear();
                self.check_unreachable_arm(diag);
            }
        }

        self.out.sort_by_key(|d| d.span.lo);
    }

    fn diag_span(&self, span: Span) -> DiagSpan {
        span_in_str(self.file_label, self.src_str, self.line_idx, span.lo, span.hi)
    }

    fn line_of(&self, off: u32) -> u32 {
        let clamped = (off as usize).min(self.src.len());
        (self.src[..clamped].iter().filter(|&&b| b == b'\n').count() + 1) as u32
    }

    fn add(
        &mut self,
        rule: &str,
        message: String,
        span: Span,
        fix_title: &str,
        edits: Vec<(Span, String)>,
    ) -> Option<usize> {
        if !self.only.is_empty() && !self.only.contains(rule) {
            return None;
        }
        let mut facts = vec![fact("rule", rule)];
        if !self.decl.is_empty() {
            facts.push(fact("decl", &self.decl));
        }
        let fixes = if !fix_title.is_empty() || !edits.is_empty() {
            vec![Fix {
                title: fix_title.to_owned(),
                edits: edits
                    .into_iter()
                    .map(|(s, text)| TextEdit {
                        span: self.diag_span(s),
                        text,
                    })
                    .collect(),
            }]
        } else {
            Vec::new()
        };
        let idx = self.out.len();
        self.out.push(Diagnostic {
            severity: self.severity,
            code: lint_code(rule, self.severity),
            span: self.diag_span(span),
            message,
            facts,
            fixes,
        });
        Some(idx)
    }

    fn name_span(&self, name: &str, span: Span) -> Option<Span> {
        if name.is_empty()
            || name.contains('$')
            || name.contains('#')
            || name.starts_with('_')
            || span.file != self.file_hash
            || span.hi <= span.lo
            || (span.hi as usize) > self.src.len()
        {
            return None;
        }
        let text = std::str::from_utf8(&self.src[span.lo as usize..span.hi as usize]).ok()?;
        let bytes = text.as_bytes();
        let mut at = 0usize;
        while let Some(rel) = text[at..].find(name) {
            let lo = at + rel;
            let hi = lo + name.len();
            let left_ok = lo == 0 || !is_ident_byte(bytes[lo - 1]);
            let right_ok = hi == bytes.len() || !is_ident_byte(bytes[hi]);
            if left_ok && right_ok {
                return Some(Span::new(
                    span.file,
                    span.lo + lo as u32,
                    span.lo + hi as u32,
                ));
            }
            at = hi;
        }
        None
    }

    fn fresh_name(&self, name: &str) -> String {
        for i in 1usize.. {
            let cand = format!("{name}{i}");
            if !self.src_str.contains(&cand) {
                return cand;
            }
        }
        unreachable!()
    }

    fn bind(&mut self, scope: &mut BTreeMap<String, Vec<BinderInfo>>, name: &str, span: Span) {
        let ns = self.name_span(name, span);
        let outer_span = scope.get(name).and_then(|stack| stack.last()).map(|b| b.span);

        let mut renamed_to = name.to_owned();
        let mut diag_idx = None;
        if let (Some(outer), Some(inner)) = (outer_span, ns)
            && outer.hi > 0
        {
            let fresh = self.fresh_name(name);
            let msg = format!(
                "{name} shadows the {name} bound at line {}",
                self.line_of(outer.lo)
            );
            diag_idx = self.add(
                "shadowing",
                msg,
                inner,
                &format!("rename to {fresh}"),
                vec![(inner, fresh.clone())],
            );
            renamed_to = fresh;
        }

        scope.entry(name.to_owned()).or_default().push(BinderInfo {
            renamed_to,
            span: ns.unwrap_or(Span::ZERO),
            uses: Vec::new(),
            diag_idx,
        });
    }

    fn release(
        &mut self,
        scope: &mut BTreeMap<String, Vec<BinderInfo>>,
        name: &str,
        report_unused: bool,
    ) {
        let Some(b) = scope.get_mut(name).and_then(Vec::pop) else {
            return;
        };
        if b.renamed_to != name
            && let Some(idx) = b.diag_idx
        {
            let extra_edits: Vec<TextEdit> = b
                .uses
                .iter()
                .filter(|u| u.file == self.file_hash && u.hi > u.lo)
                .map(|u| TextEdit {
                    span: self.diag_span(*u),
                    text: b.renamed_to.clone(),
                })
                .collect();
            if let Some(diag) = self.out.get_mut(idx)
                && let Some(fix) = diag.fixes.first_mut()
            {
                fix.edits.extend(extra_edits);
            }
        }
        if report_unused && b.uses.is_empty() && b.span.hi > 0 {
            self.add(
                "unused-binding",
                format!("{name} is never used"),
                b.span,
                &format!("rename to _{name}"),
                vec![(b.span, format!("_{name}"))],
            );
        }
    }

    fn walk(&mut self, t: &Term, scope: &mut BTreeMap<String, Vec<BinderInfo>>) {
        match t.kind {
            TermKind::Var => {
                if let Some(stack) = scope.get_mut(&t.name)
                    && let Some(top) = stack.last_mut()
                {
                    top.uses.push(t.span);
                }
            }
            TermKind::Let => {
                if let Some(val) = t.args.first() {
                    self.walk(val, scope);
                }
                for b in &t.binds {
                    self.bind(scope, &b.name, b.span);
                }
                for a in t.args.iter().skip(1) {
                    self.walk(a, scope);
                }
                for b in t.binds.iter().rev() {
                    self.release(scope, &b.name, true);
                }
            }
            TermKind::Lam | TermKind::Pi | TermKind::Sigma => {
                for b in &t.binds {
                    if let Some(bt) = b.ty.as_deref() {
                        self.walk(bt, scope);
                    }
                    self.bind(scope, &b.name, b.span);
                }
                for a in &t.args {
                    self.walk(a, scope);
                }
                for b in t.binds.iter().rev() {
                    self.release(scope, &b.name, t.kind == TermKind::Lam);
                }
            }
            TermKind::Match => {
                for a in &t.args {
                    self.walk(a, scope);
                }
                for c in &t.cases {
                    let mut names = Vec::new();
                    if let Some(pat) = &c.pattern {
                        self.bind_pattern(pat, scope, &mut names);
                    }
                    if let Some(body) = c.body.as_deref() {
                        self.walk(body, scope);
                    }
                    for n in names.iter().rev() {
                        self.release(scope, n, true);
                    }
                }
            }
            _ => {
                for a in &t.args {
                    self.walk(a, scope);
                }
                for c in &t.cases {
                    if let Some(body) = c.body.as_deref() {
                        self.walk(body, scope);
                    }
                }
            }
        }
    }

    fn bind_pattern(
        &mut self,
        p: &Pattern,
        scope: &mut BTreeMap<String, Vec<BinderInfo>>,
        names: &mut Vec<String>,
    ) {
        if p.kind == PatternKind::Var && !p.name.is_empty() {
            self.bind(scope, &p.name, p.span);
            names.push(p.name.clone());
        }
        for a in &p.args {
            self.bind_pattern(a, scope, names);
        }
    }

    fn accepted(&self, variant: &str) -> bool {
        let bytes = variant.as_bytes();
        let h = Hash::bytes(bytes);
        let Ok(file) = hi_syntax::parse(bytes, h) else {
            return false;
        };
        let core_opts = CoreOptions {
            solver: hi_core::SolverMode::Kernel,
        };
        let use_res = has_module_resolver(&self.opts.files, self.packages, &self.opts.module_paths);
        let resolver_fn = |path: &str| {
            resolve_module(path, &self.opts.files, self.packages, &self.opts.module_paths, None)
        };
        let resolver_opt: Option<hi_core::Resolver<'_>> = use_res.then_some(&resolver_fn);
        let Ok(m) = hi_core::elaborate_parsed(file, resolver_opt, core_opts) else {
            return false;
        };
        hi_kernel::check(&m).is_ok()
    }

    fn check_refinements(&mut self, sd: &SyntaxDecl) {
        for b in &sd.binders {
            let Some(t) = &b.ty else { continue };
            if t.kind != TypeKind::Refine {
                continue;
            }
            let (Some(left), Some(pred)) = (t.left.as_deref(), t.pred.as_ref()) else {
                continue;
            };
            let lo = left.span.lo as usize;
            let hi = left.span.hi as usize;
            if hi <= lo || hi > self.src.len() {
                continue;
            }
            let Ok(base) = std::str::from_utf8(&self.src[lo..hi]) else {
                continue;
            };
            let probe = format!(
                "module lint::probe where\n  theorem redundant ({} : {base}) : {pred} := by {{ omega }}\n",
                t.name
            );
            if self.accepted(&probe) {
                self.add(
                    "redundant-refinement",
                    format!("{pred} holds for every {base}"),
                    t.span,
                    &format!("use {base}"),
                    vec![(t.span, base.to_owned())],
                );
            }
        }
    }

    fn check_effect_row(&mut self, sd: &SyntaxDecl, d: &CoreDecl) {
        let row = sd
            .effect
            .as_ref()
            .or_else(|| sd.result.as_ref().and_then(|r| r.row.as_ref()));
        let Some(row) = row else { return };
        let Some(body) = d.body.as_deref() else { return };
        if !row.tail.is_empty() || !d.effect.tail.is_empty() || !body.effect.tail.is_empty() {
            return;
        }
        let inferred: BTreeSet<&str> = body.effect.labels.iter().map(String::as_str).collect();
        let mut extra = Vec::new();
        let mut keep = Vec::new();
        for lab in &d.effect.labels {
            if inferred.contains(lab.as_str()) {
                keep.push(lab.as_str());
            } else {
                extra.push(lab.as_str());
            }
        }
        if extra.is_empty() {
            return;
        }
        let replacement = format!("{{{}}}", keep.join(", "));
        self.add(
            "wide-effect-row",
            format!("effects {} are declared but never performed", extra.join(", ")),
            row.span,
            "narrow the row",
            vec![(row.span, replacement)],
        );
    }

    fn check_missing_total(&mut self, sd: &SyntaxDecl) {
        if sd.modifiers.iter().any(|m| m == "total" || m == "partial") {
            return;
        }
        let Some(at) = find_fn_keyword_offset(self.src, sd.span) else {
            return;
        };
        let (Ok(prefix), Ok(suffix)) = (
            std::str::from_utf8(&self.src[..at]),
            std::str::from_utf8(&self.src[at..]),
        ) else {
            return;
        };
        let variant = format!("{prefix}total {suffix}");
        if self.accepted(&variant) {
            let span = Span::new(sd.span.file, at as u32, (at + 2) as u32);
            let insert_at = Span::new(sd.span.file, at as u32, at as u32);
            self.add(
                "missing-total",
                format!("{} terminates but is not declared total", sd.name),
                span,
                "declare total",
                vec![(insert_at, "total ".to_owned())],
            );
        }
    }

    fn check_unreachable_arm(&mut self, d: &CoreDiagnostic) {
        let mut found: Option<&MatchCase> = None;
        for decl in &self.file.decls {
            if let Some(body) = &decl.body
                && let Some(mc) = find_match_case(body, d.span.lo)
            {
                found = Some(mc);
                break;
            }
        }
        let Some(mc) = found else {
            self.add("unreachable-arm", d.message.clone(), d.span, "", Vec::new());
            return;
        };
        let mut lo = (mc.span.lo as usize).min(self.src.len());
        let mut hi = (mc.span.hi as usize).min(self.src.len());
        while lo > 0 && self.src[lo - 1] != b'\n' {
            lo -= 1;
        }
        while hi < self.src.len() && self.src[hi] != b'\n' {
            hi += 1;
        }
        if hi < self.src.len() {
            hi += 1;
        }
        self.add(
            "unreachable-arm",
            d.message.clone(),
            mc.span,
            "delete the arm",
            vec![(Span::new(d.span.file, lo as u32, hi as u32), String::new())],
        );
    }
}

/// Locates the byte offset of the `fn` keyword inside `span`, skipping leading
/// `@[...]` attributes, comments, whitespace, and `pure` modifiers.
fn find_fn_keyword_offset(src: &[u8], span: Span) -> Option<usize> {
    let mut pos = span.lo as usize;
    let end = (span.hi as usize).min(src.len());
    if pos >= end {
        return None;
    }

    let skip_trivia = |p: &mut usize| {
        while *p < end {
            match src[*p] {
                b' ' | b'\t' | b'\r' | b'\n' => *p += 1,
                b'/' if *p + 1 < end && src[*p + 1] == b'/' => {
                    *p += 2;
                    while *p < end && src[*p] != b'\n' {
                        *p += 1;
                    }
                }
                _ => break,
            }
        }
    };

    loop {
        skip_trivia(&mut pos);
        if pos + 2 <= end && &src[pos..pos + 2] == b"@[" {
            pos += 2;
            let mut depth = 1usize;
            let mut in_str = false;
            while pos < end && depth > 0 {
                let b = src[pos];
                if in_str {
                    if b == b'\\' && pos + 1 < end {
                        pos += 2;
                        continue;
                    }
                    if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'[' => depth += 1,
                        b']' => depth -= 1,
                        _ => {}
                    }
                }
                pos += 1;
            }
            continue;
        }
        if pos + 5 <= end
            && &src[pos..pos + 4] == b"pure"
            && !is_ident_byte(src[pos + 4])
        {
            pos += 4;
            continue;
        }
        break;
    }

    if pos + 3 <= end
        && &src[pos..pos + 2] == b"fn"
        && matches!(src[pos + 2], b' ' | b'\t' | b'\r' | b'\n')
    {
        Some(pos)
    } else {
        None
    }
}

fn find_match_case(e: &Expr, body_lo: u32) -> Option<&MatchCase> {
    for c in &e.cases {
        if c.body.span.lo == body_lo {
            return Some(c);
        }
    }
    for sub in [
        e.fn_expr.as_deref(),
        e.value.as_deref(),
        e.body.as_deref(),
        e.then_branch.as_deref(),
        e.else_branch.as_deref(),
        e.scrut.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(found) = find_match_case(sub, body_lo) {
            return Some(found);
        }
    }
    for a in &e.args {
        if let Some(found) = find_match_case(a, body_lo) {
            return Some(found);
        }
    }
    for c in &e.cases {
        if let Some(found) = find_match_case(&c.body, body_lo) {
            return Some(found);
        }
    }
    None
}

#[inline]
fn is_ident_byte(c: u8) -> bool {
    c == b'_' || c == b'\'' || c.is_ascii_alphanumeric()
}
