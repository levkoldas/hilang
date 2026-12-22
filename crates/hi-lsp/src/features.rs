//! Language features: completion, signature help, prepareRename / rename,
//! formatting / rangeFormatting (LCS line diff via `hi_syntax::format`),
//! codeAction (`quickfix` and `source.fixAll` from `hi_compiler::lint`),
//! documentSymbol, and cached workspace/symbol.

use std::collections::HashMap as StdHashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use hashbrown::{HashMap, HashSet};
use hi_base::{Span, TextEdit as HiTextEdit};
use hi_core::{STD_PREFIX, std_module_paths};
use hi_hash::Hash;
use hi_kernel::ast::{Decl as CoreDecl, Field as CoreField, Obligation};
use hi_syntax::{
    ContractKind, Decl as SyntaxDecl, DeclKind as SyntaxDeclKind, Expr as SyntaxExpr,
    ExprKind as SyntaxExprKind, File as SyntaxFile, Pattern as SyntaxPattern,
    PatternKind as SyntaxPatternKind, ProofKind as SyntaxProofKind, TokenKind,
};
use lsp_server::ErrorCode;
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, CompletionItem, CompletionItemKind,
    CompletionList, CompletionTextEdit, Diagnostic, Documentation, DocumentSymbol, Location,
    MarkupContent, MarkupKind, NumberOrString, ParameterInformation, ParameterLabel, Position,
    PrepareRenameResponse, Range, SignatureHelp, SignatureInformation, SymbolInformation,
    SymbolKind, TextEdit, Uri, WorkspaceEdit,
};

use crate::analysis::{Analysis, BufferOverlay, DocView, Document, analyze_with_overlays};
use crate::position::{
    PKG_SCHEME, fuzzy_match, ident_start, is_ident_byte, last_segment, name_range,
    offset_to_position, parse_lsp_uri, path_to_uri, position_to_offset, range_from_offsets,
    span_to_range, uri_to_path,
};
use crate::semantic::{
    SemanticIndex, Symbol, SymbolKindTag, find_doc_comment, signature_label, span_has,
};

/// Error returned by LSP request handlers, mapped to a JSON-RPC error response.
#[derive(Debug, Clone)]
pub struct RequestError {
    pub code: i32,
    pub message: String,
}

impl RequestError {
    #[must_use]
    pub fn failed(message: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::RequestFailed as i32,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::InvalidParams as i32,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn canceled() -> Self {
        Self {
            code: ErrorCode::RequestCanceled as i32,
            message: "request canceled".to_owned(),
        }
    }
}

/// Snapshot of workspace state used by multi-file `references`, `prepareRename`,
/// and `rename`.
#[derive(Debug, Clone, Default)]
pub struct WorkspaceContext {
    pub open_docs: Vec<Document>,
    pub root: Option<PathBuf>,
    pub module_paths: Vec<PathBuf>,
    pub overlays: Vec<BufferOverlay>,
}

const BUILTIN_TYPES: &[(&str, &str)] = &[
    ("Int", "builtin 64-bit signed integer type"),
    ("Nat", "builtin natural number type"),
    ("Bool", "builtin boolean type"),
    ("String", "builtin UTF-8 string type"),
    ("Char", "builtin Unicode scalar character type"),
    ("Unit", "builtin unit type"),
    ("Float", "builtin 64-bit floating-point type"),
    ("Type", "universe of types"),
    ("Prop", "universe of propositions"),
    ("SProp", "universe of strict propositions"),
];

const BUILTIN_VALUES: &[(&str, &str)] = &[
    ("true", "Bool"),
    ("false", "Bool"),
    ("std", "HILANG standard library namespace"),
];

// ============================================================================
// CST Traversal Helpers
// ============================================================================

fn walk_exprs<F: FnMut(&SyntaxExpr)>(decls: &[SyntaxDecl], visit: &mut F) {
    fn walk<F: FnMut(&SyntaxExpr)>(e: &SyntaxExpr, visit: &mut F) {
        visit(e);
        for child in [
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
            walk(child, visit);
        }
        for a in &e.args {
            walk(a, visit);
        }
        for c in &e.cases {
            walk(&c.body, visit);
        }
        for init in &e.inits {
            walk(&init.value, visit);
        }
    }

    for d in decls {
        if let Some(body) = &d.body {
            walk(body, visit);
        }
        for c in &d.clauses {
            walk(&c.body, visit);
        }
        walk_exprs(&d.where_decls, visit);
    }
}

fn enclosing_decl(decls: &[SyntaxDecl], off: usize) -> Option<&SyntaxDecl> {
    for d in decls {
        if span_has(d.span, off) {
            if let Some(inner) = enclosing_decl(&d.where_decls, off) {
                return Some(inner);
            }
            return Some(d);
        }
    }
    None
}

fn local_names(file: &SyntaxFile, off: usize) -> Vec<String> {
    let Some(d) = enclosing_decl(&file.decls, off) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for b in &d.binders {
        if !b.name.is_empty() && b.name != "_" {
            names.push(b.name.clone());
        }
    }
    fn collect_patterns(ps: &[SyntaxPattern], out: &mut Vec<String>) {
        for p in ps {
            if p.kind == SyntaxPatternKind::Ident && !p.name.is_empty() && p.name != "_" {
                out.push(p.name.clone());
            }
            collect_patterns(&p.args, out);
        }
    }
    for c in &d.clauses {
        if span_has(c.body.span, off) {
            collect_patterns(&c.patterns, &mut names);
        }
    }
    let single = [d.clone()];
    walk_exprs(&single, &mut |e| {
        match e.kind {
            SyntaxExprKind::Let => {
                if let Some(body) = e.body.as_deref()
                    && span_has(body.span, off)
                    && !e.name.is_empty()
                    && e.name != "_"
                {
                    names.push(e.name.clone());
                }
            }
            SyntaxExprKind::Lambda => {
                if let Some(body) = e.body.as_deref()
                    && span_has(body.span, off)
                {
                    for b in &e.binders {
                        if !b.name.is_empty() && b.name != "_" {
                            names.push(b.name.clone());
                        }
                    }
                }
            }
            SyntaxExprKind::Block => {
                for st in &e.args {
                    if (st.span.hi as usize) >= off {
                        break;
                    }
                    if matches!(st.kind, SyntaxExprKind::Let | SyntaxExprKind::Bind)
                        && !st.name.is_empty()
                        && st.name != "_"
                    {
                        names.push(st.name.clone());
                    }
                }
            }
            _ => {}
        }
        for c in &e.cases {
            if span_has(c.body.span, off) {
                collect_patterns(&c.patterns, &mut names);
            }
        }
    });
    names
}

// ============================================================================
// Completion
// ============================================================================

fn decl_completion_kind(d: &CoreDecl) -> CompletionItemKind {
    match d.kind.as_str() {
        "data" => CompletionItemKind::ENUM,
        "type" | "structure" => CompletionItemKind::STRUCT,
        "class" => CompletionItemKind::CLASS,
        "effect" | "protocol" => CompletionItemKind::INTERFACE,
        _ => CompletionItemKind::FUNCTION,
    }
}

fn symbol_completion_kind(s: &Symbol) -> CompletionItemKind {
    if let Some(d) = &s.decl {
        return decl_completion_kind(d);
    }
    if s.kind == SymbolKindTag::Ctor {
        return CompletionItemKind::CONSTRUCTOR;
    }
    CompletionItemKind::VARIABLE
}

/// Answers `textDocument/completion` for `.` (struct fields), `::` (qualified
/// module/stdlib members), and general scope (locals, module declarations,
/// imports, builtins, stdlib modules, and keywords).
#[must_use]
pub fn completion(view: &DocView, pos: Position) -> CompletionList {
    let text = &view.doc.text;
    let off = position_to_offset(text, pos);
    let start = ident_start(text, off);
    let word = &text[start..off];

    let mut qs = start;
    while qs >= 2 && text.is_char_boundary(qs - 2) && &text[qs - 2..qs] == "::" {
        let ps = ident_start(text, qs - 2);
        if ps == qs - 2 {
            break;
        }
        qs = ps;
    }
    let qual = &text[qs..start];
    let replace = range_from_offsets(text, start, off);

    let index_info = view.index();
    let mut items: Vec<CompletionItem> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut add = |label: &str, kind: CompletionItemKind, detail: String, group: &str| {
        if label.is_empty() || seen.contains(label) || !fuzzy_match(last_segment(label), word) {
            return;
        }
        seen.insert(label.to_owned());
        items.push(CompletionItem {
            label: label.to_owned(),
            kind: Some(kind),
            detail: (!detail.is_empty()).then_some(detail),
            sort_text: Some(format!("{group}{label}")),
            filter_text: Some(last_segment(label).to_owned()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: replace,
                new_text: label.to_owned(),
            })),
            ..CompletionItem::default()
        });
    };

    if qual.is_empty() && start > 0 && text.as_bytes()[start - 1] == b'.' {
        if let Some((idx, current)) = index_info {
            for field in record_fields(idx, current, text, start - 1) {
                let detail = field
                    .ty
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                add(&field.name, CompletionItemKind::FIELD, detail, "0");
            }
        }
    } else if !qual.is_empty() {
        if let Some((idx, _)) = index_info {
            for sym_idx in idx.globals() {
                let sym = &idx.syms[sym_idx];
                let Some(rest) = sym.name.strip_prefix(qual) else {
                    continue;
                };
                if let Some((module_seg, _)) = rest.split_once("::") {
                    add(
                        module_seg,
                        CompletionItemKind::MODULE,
                        format!("module {qual}{module_seg}"),
                        "1",
                    );
                } else {
                    add(rest, symbol_completion_kind(sym), sym.type_text(), "0");
                }
            }
        }
        if qual == STD_PREFIX {
            for mod_path in std_module_paths() {
                if let Some(stem) = mod_path.strip_prefix(STD_PREFIX) {
                    add(
                        stem,
                        CompletionItemKind::MODULE,
                        format!("stdlib module {mod_path}"),
                        "1",
                    );
                }
            }
        }
    } else {
        // 0. Local binders in scope (innermost first).
        let locals = local_names(&view.doc.file, off);
        for name in locals.into_iter().rev() {
            let detail = match index_info {
                Some((idx, true)) => idx
                    .local_at(&name, off)
                    .and_then(|s| s.ty.as_ref())
                    .map(ToString::to_string)
                    .unwrap_or_default(),
                _ => String::new(),
            };
            add(&name, CompletionItemKind::VARIABLE, detail, "0");
        }

        // 1 & 2. Current-module and imported declarations/constructors.
        if let Some((idx, _)) = index_info {
            let globals = idx.globals();
            for &sym_idx in &globals {
                let sym = &idx.syms[sym_idx];
                if sym.def.file == idx.doc {
                    add(&sym.name, symbol_completion_kind(sym), sym.type_text(), "1");
                }
            }
            for &sym_idx in &globals {
                let sym = &idx.syms[sym_idx];
                if sym.def.file != idx.doc {
                    add(&sym.name, symbol_completion_kind(sym), sym.type_text(), "2");
                }
            }
        }

        // Fallback CST declarations (helpful when file doesn't elaborate yet).
        for d in &view.doc.file.decls {
            if d.kind != SyntaxDeclKind::Import && !d.name.is_empty() {
                add(&d.name, CompletionItemKind::FUNCTION, String::new(), "1");
            }
        }

        // 3. Builtins & stdlib modules.
        for &(name, detail) in BUILTIN_TYPES {
            add(name, CompletionItemKind::STRUCT, detail.to_owned(), "3");
        }
        for &(name, detail) in BUILTIN_VALUES {
            let kind = if name == "std" {
                CompletionItemKind::MODULE
            } else {
                CompletionItemKind::CONSTANT
            };
            add(name, kind, detail.to_owned(), "3");
        }
        if word.starts_with("std") || word.starts_with("STD") {
            for mod_path in std_module_paths() {
                add(
                    &mod_path,
                    CompletionItemKind::MODULE,
                    format!("stdlib module {mod_path}"),
                    "3",
                );
            }
        }

        // 4. Language keywords.
        for &kw in hi_syntax::KEYWORDS {
            add(kw, CompletionItemKind::KEYWORD, String::new(), "4");
        }
    }

    items.sort_by(|a, b| a.sort_text.cmp(&b.sort_text));
    CompletionList {
        is_incomplete: false,
        items,
    }
}

fn record_fields(
    idx: &SemanticIndex,
    current: bool,
    text: &str,
    dot_off: usize,
) -> Vec<CoreField> {
    let lo = ident_start(text, dot_off);
    let name = &text[lo..dot_off];
    if name.is_empty() {
        return Vec::new();
    }
    let ty = if current {
        idx.symbol_at(lo)
            .and_then(|(sym_idx, use_term)| {
                use_term
                    .and_then(|u| u.ty.as_deref())
                    .or(idx.syms[sym_idx].ty.as_ref())
            })
            .or_else(|| idx.local_at(name, dot_off).and_then(|s| s.ty.as_ref()))
    } else {
        idx.syms
            .iter()
            .filter(|s| s.name == name && s.def.file == idx.doc && (s.def.lo as usize) <= dot_off)
            .max_by_key(|s| s.def.lo)
            .and_then(|s| s.ty.as_ref())
    };
    let Some(ty) = ty else {
        return Vec::new();
    };
    let ty_str = ty.to_string();
    let trimmed = ty_str.trim_start_matches('(');
    let head = trimmed
        .split([' ', '<', ')'])
        .next()
        .unwrap_or(trimmed);
    idx.by_name
        .get(head)
        .and_then(|&sym_idx| idx.syms[sym_idx].decl.as_ref())
        .map(decl_fields)
        .unwrap_or_default()
}

/// Extracts named fields of a `structure`, `class`, or `protocol` declaration.
///
/// `hi-core` elaborates `structure` and `class` declarations into single-constructor
/// `data` declarations whose `.mk` constructor has a curried `Pi` type carrying the
/// field names and types as explicit binders.
fn decl_fields(d: &CoreDecl) -> Vec<CoreField> {
    if !d.fields.is_empty() {
        return d.fields.clone();
    }
    if (d.has_modifier("structure") || d.has_modifier("class"))
        && d.ctors.len() == 1
        && let Some(mut cur) = d.ctors[0].ty.as_deref()
    {
        let mut fields = Vec::new();
        loop {
            if cur.kind == hi_kernel::ast::TermKind::Computation {
                match cur.args.first() {
                    Some(inner) => {
                        cur = inner;
                        continue;
                    }
                    None => break,
                }
            }
            if cur.kind != hi_kernel::ast::TermKind::Pi {
                break;
            }
            for b in &cur.binds {
                if !b.implicit && !b.instance && !b.name.is_empty() && b.name != "_" {
                    fields.push(CoreField {
                        name: b.name.clone(),
                        ty: b.ty.clone(),
                        span: b.span,
                    });
                }
            }
            match cur.args.first() {
                Some(next) => cur = next,
                None => break,
            }
        }
        return fields;
    }
    Vec::new()
}

// ============================================================================
// Signature Help
// ============================================================================

/// Answers `textDocument/signatureHelp`.
#[must_use]
pub fn signature_help(view: &DocView, pos: Position) -> Option<SignatureHelp> {
    let (idx, current) = view.index()?;
    let text = &view.doc.text;
    let off = position_to_offset(text, pos);

    let reaches = |hi: usize| -> bool {
        hi <= off
            && off <= text.len()
            && text.is_char_boundary(hi)
            && text.is_char_boundary(off)
            && text[hi..off].chars().all(|c| matches!(c, ' ' | '\t' | ',' | '('))
    };

    let mut calls: Vec<Call<'_>> = Vec::new();
    // Walk declarations to collect call expressions containing or reaching `off`.
    collect_calls(&view.doc.file.decls, off, &reaches, &mut calls);
    // Innermost first.
    calls.sort_by_key(|a| std::cmp::Reverse(a.head.span.lo));

    for c in calls {
        if c.head.kind != SyntaxExprKind::Ident {
            continue;
        }
        let Some((sym, decl)) = decl_named(idx, c.head, current) else {
            continue;
        };
        let (label, param_offsets) = signature_label(decl);
        if param_offsets.is_empty() {
            continue;
        }
        let mut active = 0u32;
        for a in c.args {
            if a.kind == SyntaxExprKind::TypeArg {
                continue;
            }
            if span_has(a.span, off) {
                break;
            }
            if (a.span.hi as usize) < off {
                active += 1;
            }
        }
        let parameters: Vec<ParameterInformation> = param_offsets
            .into_iter()
            .map(|offsets| ParameterInformation {
                label: ParameterLabel::LabelOffsets(offsets),
                documentation: None,
            })
            .collect();
        let documentation = find_doc_comment(&view.doc, idx, sym).map(|docs| {
            Documentation::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value: docs,
            })
        });
        return Some(SignatureHelp {
            signatures: vec![SignatureInformation {
                label,
                documentation,
                parameters: Some(parameters),
                active_parameter: Some(active),
            }],
            active_signature: Some(0),
            active_parameter: Some(active),
        });
    }
    None
}

fn collect_calls<'a, F: Fn(usize) -> bool>(
    decls: &'a [SyntaxDecl],
    off: usize,
    reaches: &F,
    out: &mut Vec<Call<'a>>,
) {
    fn walk<'a, F: Fn(usize) -> bool>(
        e: &'a SyntaxExpr,
        off: usize,
        reaches: &F,
        out: &mut Vec<Call<'a>>,
    ) {
        let lo = e.span.lo as usize;
        let hi = e.span.hi as usize;
        if lo <= off {
            match e.kind {
                SyntaxExprKind::App if off <= hi || reaches(hi) => {
                    if let Some(mut head) = e.fn_expr.as_deref() {
                        let mut args: Vec<&SyntaxExpr> = e.args.iter().collect();
                        while head.kind == SyntaxExprKind::App {
                            let Some(next_head) = head.fn_expr.as_deref() else {
                                break;
                            };
                            let mut prefix: Vec<&SyntaxExpr> = head.args.iter().collect();
                            prefix.extend(args);
                            args = prefix;
                            head = next_head;
                        }
                        out.push(Call { head, args });
                    }
                }
                SyntaxExprKind::Ident if hi < off && reaches(hi) => {
                    out.push(Call {
                        head: e,
                        args: Vec::new(),
                    });
                }
                _ => {}
            }
        }
        for child in [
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
            walk(child, off, reaches, out);
        }
        for a in &e.args {
            walk(a, off, reaches, out);
        }
        for c in &e.cases {
            walk(&c.body, off, reaches, out);
        }
        for init in &e.inits {
            walk(&init.value, off, reaches, out);
        }
    }

    for d in decls {
        if let Some(body) = &d.body {
            walk(body, off, reaches, out);
        }
        for c in &d.clauses {
            walk(&c.body, off, reaches, out);
        }
        collect_calls(&d.where_decls, off, reaches, out);
    }
}

struct Call<'a> {
    head: &'a SyntaxExpr,
    args: Vec<&'a SyntaxExpr>,
}

fn decl_named<'a>(
    idx: &'a SemanticIndex,
    e: &SyntaxExpr,
    current: bool,
) -> Option<(&'a Symbol, &'a CoreDecl)> {
    if current
        && let Some((sym_idx, _)) = idx.symbol_at(e.span.lo as usize)
        && let Some(d) = idx.syms[sym_idx].decl.as_ref()
    {
        return Some((&idx.syms[sym_idx], d));
    }
    if let Some(&sym_idx) = idx.by_name.get(&e.name)
        && let Some(d) = idx.syms[sym_idx].decl.as_ref()
    {
        return Some((&idx.syms[sym_idx], d));
    }
    let suffix = format!("::{}", e.name);
    let mut found: Option<(&'a Symbol, &'a CoreDecl)> = None;
    for sym_idx in idx.globals() {
        let sym = &idx.syms[sym_idx];
        if let Some(d) = sym.decl.as_ref()
            && sym.name.ends_with(&suffix)
        {
            if found.is_some() {
                return None; // ambiguous
            }
            found = Some((sym, d));
        }
    }
    found
}

// ============================================================================
// Multi-File References, Prepare Rename & Rename
// ============================================================================

/// Answers `textDocument/references` across the current document, all open
/// workspace buffers, and unopened workspace `.hi` files.
#[must_use]
pub fn workspace_references(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
    include_declaration: bool,
    ws: &WorkspaceContext,
) -> Vec<Location> {
    let Some(idx) = an.and_then(|a| a.index.as_ref()) else {
        return Vec::new();
    };
    let off = position_to_offset(&doc.text, pos);
    let Some((sym_idx, _)) = idx.symbol_at(off) else {
        return Vec::new();
    };
    let sym = &idx.syms[sym_idx];
    if !sym.is_global() {
        return idx
            .occurrences(sym_idx, include_declaration)
            .into_iter()
            .filter_map(|s| idx.location_of(s))
            .collect();
    }

    let file_occs = collect_workspace_symbol_occurrences(doc, idx, sym_idx, include_declaration, ws);
    let mut locations = Vec::new();
    let mut seen: HashSet<(String, u32, u32, u32, u32)> = HashSet::new();

    for fo in file_occs {
        let Some(lsp_uri) = parse_lsp_uri(&fo.uri) else {
            continue;
        };
        for sp in fo.spans {
            let range = span_to_range(&fo.text, sp);
            let key = (
                fo.uri.clone(),
                range.start.line,
                range.start.character,
                range.end.line,
                range.end.character,
            );
            if seen.insert(key) {
                locations.push(Location {
                    uri: lsp_uri.clone(),
                    range,
                });
            }
        }
    }

    // Ensure the definition location is included when `include_declaration` is true
    // even if the symbol is defined in a non-workspace file (e.g. `std://` or `hipkg://`).
    if include_declaration && let Some(loc) = idx.location_of(sym.def) {
        let key = (
            loc.uri.as_str().to_owned(),
            loc.range.start.line,
            loc.range.start.character,
            loc.range.end.line,
            loc.range.end.character,
        );
        if seen.insert(key) {
            locations.push(loc);
        }
    }

    locations.sort_by(|a, b| {
        a.uri
            .as_str()
            .cmp(b.uri.as_str())
            .then_with(|| a.range.start.line.cmp(&b.range.start.line))
            .then_with(|| a.range.start.character.cmp(&b.range.start.character))
    });
    locations
}

/// Answers `textDocument/prepareRename` for single-file usage.
pub fn prepare_rename(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
) -> Result<Option<PrepareRenameResponse>, RequestError> {
    prepare_rename_in_workspace(doc, an, pos, &WorkspaceContext::default())
}

/// Answers `textDocument/prepareRename`, allowing workspace-defined symbols
/// across workspace files while rejecting read-only `std://` / `hipkg://` symbols.
pub fn prepare_rename_in_workspace(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
    ws: &WorkspaceContext,
) -> Result<Option<PrepareRenameResponse>, RequestError> {
    let idx = an
        .and_then(|a| a.index.as_ref())
        .ok_or_else(|| RequestError::failed("the document does not elaborate: fix its errors to rename"))?;
    let off = position_to_offset(&doc.text, pos);
    let Some((sym_idx, _)) = idx.symbol_at(off) else {
        return Ok(None);
    };
    let sym = &idx.syms[sym_idx];
    check_renamable_workspace(idx, sym, ws.root.as_deref())?;
    for sp in idx.occurrences(sym_idx, true) {
        if let Some(n) = name_span(idx, sp, sym)
            && span_has(n, off)
        {
            return Ok(Some(PrepareRenameResponse::RangeWithPlaceholder {
                range: span_to_range(&doc.text, n),
                placeholder: last_segment(&sym.name).to_owned(),
            }));
        }
    }
    Ok(None)
}

/// Answers `textDocument/rename` for single-file usage.
pub fn rename(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
    new_name: &str,
) -> Result<WorkspaceEdit, RequestError> {
    rename_in_workspace(doc, an, pos, new_name, &WorkspaceContext::default())
}

/// Answers `textDocument/rename` with multi-document edits across workspace
/// files and capture/shadowing conflict detection.
#[allow(clippy::mutable_key_type)] // Required by `lsp_types::WorkspaceEdit::changes` (`HashMap<Uri, _>`).
pub fn rename_in_workspace(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
    new_name: &str,
    ws: &WorkspaceContext,
) -> Result<WorkspaceEdit, RequestError> {
    let idx = an
        .and_then(|a| a.index.as_ref())
        .ok_or_else(|| RequestError::failed("the document does not elaborate: fix its errors to rename"))?;
    if !is_single_identifier(new_name) {
        return Err(RequestError::failed(format!(
            "{new_name:?} is not an identifier"
        )));
    }
    let off = position_to_offset(&doc.text, pos);
    let (sym_idx, _) = idx
        .symbol_at(off)
        .ok_or_else(|| RequestError::failed("no symbol at this position"))?;
    let sym = &idx.syms[sym_idx];
    check_renamable_workspace(idx, sym, ws.root.as_deref())?;
    check_rename_conflict(idx, sym_idx, new_name)?;

    if !sym.is_global() {
        let mut edits = Vec::new();
        for sp in idx.occurrences(sym_idx, true) {
            if let Some(n) = name_span(idx, sp, sym) {
                edits.push(TextEdit {
                    range: span_to_range(&doc.text, n),
                    new_text: new_name.to_owned(),
                });
            }
        }
        let uri = parse_lsp_uri(&doc.uri)
            .ok_or_else(|| RequestError::failed(format!("invalid document URI: {}", doc.uri)))?;
        return Ok(workspace_edit_for(uri, edits));
    }

    let short = last_segment(&sym.name);
    let file_occs = collect_workspace_symbol_occurrences(doc, idx, sym_idx, true, ws);
    let mut changes: StdHashMap<Uri, Vec<TextEdit>> = StdHashMap::new();

    for fo in file_occs {
        if let Some((ref other_idx, other_sym_idx)) = fo.resolved_sym {
            check_rename_conflict(other_idx, other_sym_idx, new_name)?;
        }
        let Some(lsp_uri) = parse_lsp_uri(&fo.uri) else {
            continue;
        };
        let mut edits = Vec::new();
        let mut seen_ranges: HashSet<(u32, u32, u32, u32)> = HashSet::new();
        for sp in fo.spans {
            if let Some(n) = name_span_in_text(&fo.text, sp, short) {
                let range = span_to_range(&fo.text, n);
                let key = (
                    range.start.line,
                    range.start.character,
                    range.end.line,
                    range.end.character,
                );
                if seen_ranges.insert(key) {
                    edits.push(TextEdit {
                        range,
                        new_text: new_name.to_owned(),
                    });
                }
            }
        }
        if !edits.is_empty() {
            edits.sort_by_key(|e| (e.range.start.line, e.range.start.character));
            changes.entry(lsp_uri).or_default().extend(edits);
        }
    }

    if changes.is_empty() {
        return Err(RequestError::failed("no renamable occurrences found"));
    }

    Ok(WorkspaceEdit {
        changes: Some(changes),
        document_changes: None,
        change_annotations: None,
    })
}

#[allow(clippy::mutable_key_type)] // Required by `lsp_types::WorkspaceEdit::changes` (`HashMap<Uri, _>`).
fn workspace_edit_for(uri: Uri, edits: Vec<TextEdit>) -> WorkspaceEdit {
    let mut changes: StdHashMap<Uri, Vec<TextEdit>> = StdHashMap::new();
    changes.insert(uri, edits);
    WorkspaceEdit {
        changes: Some(changes),
        document_changes: None,
        change_annotations: None,
    }
}

fn check_renamable_workspace(
    idx: &SemanticIndex,
    sym: &Symbol,
    root: Option<&Path>,
) -> Result<(), RequestError> {
    let pkg_prefix = format!("{PKG_SCHEME}://");
    if idx.uri.starts_with(&pkg_prefix) || idx.uri.starts_with("std://") {
        return Err(RequestError::failed(format!(
            "cannot rename read-only library symbol {}",
            sym.name
        )));
    }
    if sym.def.file == idx.doc {
        return Ok(());
    }
    let Some(def_src) = idx.files.get(&sym.def.file) else {
        return Err(RequestError::failed(format!(
            "{} is defined in an external read-only module and cannot be renamed",
            sym.name
        )));
    };
    if def_src.uri.starts_with("std://") || sym.name.starts_with(STD_PREFIX) {
        return Err(RequestError::failed(format!(
            "cannot rename read-only standard library symbol {}",
            sym.name
        )));
    }
    if def_src.uri.starts_with(&pkg_prefix) {
        return Err(RequestError::failed(format!(
            "cannot rename read-only package symbol {} ({})",
            sym.name, def_src.uri
        )));
    }
    let Some(def_path) = uri_to_path(&def_src.uri) else {
        return Err(RequestError::failed(format!(
            "cannot rename non-workspace symbol {} ({})",
            sym.name, def_src.uri
        )));
    };
    if let Some(root_dir) = root {
        let norm_root = fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
        let norm_def = fs::canonicalize(&def_path).unwrap_or(def_path);
        if !norm_def.starts_with(&norm_root) {
            return Err(RequestError::failed(format!(
                "{} is defined outside workspace ({}): rename it there",
                sym.name, def_src.path
            )));
        }
    }
    Ok(())
}

struct FileSymbolOccurrences {
    uri: String,
    text: String,
    spans: Vec<Span>,
    resolved_sym: Option<(SemanticIndex, usize)>,
}

fn collect_workspace_symbol_occurrences(
    doc: &Document,
    idx: &SemanticIndex,
    sym_idx: usize,
    include_declaration: bool,
    ws: &WorkspaceContext,
) -> Vec<FileSymbolOccurrences> {
    let sym = &idx.syms[sym_idx];
    let short = last_segment(&sym.name).to_owned();
    let def_src = idx.files.get(&sym.def.file);
    let def_uri = def_src
        .map(|f| f.uri.clone())
        .unwrap_or_else(|| doc.uri.clone());

    let def_module = if let Some((prefix, _)) = sym.name.rsplit_once("::") {
        prefix.to_owned()
    } else if sym.def.file == idx.doc {
        doc.file.module.clone()
    } else if let Some(src) = def_src
        && let Ok(parsed) = hi_syntax::parse_recover(src.text.as_bytes(), sym.def.file)
    {
        parsed.file.module
    } else {
        String::new()
    };

    let full_name = if !def_module.is_empty() && !sym.name.contains("::") {
        format!("{def_module}::{short}")
    } else {
        sym.name.clone()
    };

    struct Candidate {
        uri: String,
        path: Option<PathBuf>,
        text: String,
        cached_idx: Option<SemanticIndex>,
    }

    let mut candidates: Vec<Candidate> = Vec::new();
    let mut seen_uris: HashSet<String> = HashSet::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();

    // 1. Current document first.
    seen_uris.insert(doc.uri.clone());
    if let Some(p) = &doc.path {
        seen_paths.insert(fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
    }
    candidates.push(Candidate {
        uri: doc.uri.clone(),
        path: doc.path.clone(),
        text: doc.text.clone(),
        cached_idx: Some(idx.clone()),
    });

    // 2. All other open workspace documents (using live in-memory buffers).
    for open in &ws.open_docs {
        if !seen_uris.insert(open.uri.clone()) {
            continue;
        }
        if let Some(p) = &open.path {
            seen_paths.insert(fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
        }
        let cached_idx = open.analysis.as_ref().and_then(|a| a.index.clone());
        candidates.push(Candidate {
            uri: open.uri.clone(),
            path: open.path.clone(),
            text: open.text.clone(),
            cached_idx,
        });
    }

    // 3. Unopened `.hi` files on disk under `root` (or doc parent / module_paths).
    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Some(root) = &ws.root {
        search_roots.push(root.clone());
    } else {
        if let Some(parent) = doc.path.as_deref().and_then(Path::parent)
            && !parent.as_os_str().is_empty()
        {
            search_roots.push(parent.to_path_buf());
        }
        search_roots.extend(ws.module_paths.iter().cloned());
    }

    let mut disk_files: Vec<PathBuf> = Vec::new();
    for root_dir in &search_roots {
        collect_hi_files_under(root_dir, root_dir, &mut disk_files);
    }

    // Also include the defining file path if it's a local `file://` path not yet covered.
    if let Some(def_path) = uri_to_path(&def_uri)
        && def_path.is_file()
    {
        disk_files.push(def_path);
    }

    for path in disk_files {
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen_paths.insert(canon) {
            continue;
        }
        let uri = path_to_uri(&path);
        if !seen_uris.insert(uri.clone()) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        candidates.push(Candidate {
            uri,
            path: Some(path),
            text,
            cached_idx: None,
        });
    }

    let mut out = Vec::new();
    for cand in candidates {
        let is_current = cand.uri == doc.uri;
        let is_def_file = cand.uri == def_uri;

        if is_current {
            let spans: Vec<Span> = idx
                .occurrences(sym_idx, include_declaration && sym.def.file == idx.doc)
                .into_iter()
                .filter(|s| s.file == idx.doc)
                .collect();
            if !spans.is_empty() {
                out.push(FileSymbolOccurrences {
                    uri: cand.uri,
                    text: cand.text,
                    spans,
                    resolved_sym: None,
                });
            }
            continue;
        }

        // Lightweight reverse-dependency pre-filter: skip files that neither define the
        // symbol nor reference its module name.
        if !is_def_file {
            if def_module.is_empty() || !cand.text.contains(&def_module) {
                continue;
            }
            let Ok(parsed) = hi_syntax::parse_recover(cand.text.as_bytes(), Hash::ZERO) else {
                continue;
            };
            let imports_mod = parsed
                .file
                .decls
                .iter()
                .any(|d| d.kind == SyntaxDeclKind::Import && d.path == def_module);
            if !imports_mod {
                continue;
            }
        }

        // Obtain the SemanticIndex for this candidate (from cache for open docs, or by
        // analyzing the reverse-dependent file with current overlays).
        let cand_hash = Hash::bytes(cand.text.as_bytes());
        let cand_idx = match cand.cached_idx {
            Some(cidx) => Some(cidx),
            None => {
                let mut dirs = Vec::new();
                if let Some(parent) = cand.path.as_deref().and_then(Path::parent)
                    && !parent.as_os_str().is_empty()
                {
                    dirs.push(parent.to_path_buf());
                }
                if let Some(root) = &ws.root {
                    dirs.push(root.clone());
                }
                dirs.extend(ws.module_paths.iter().cloned());
                let overlays: Vec<BufferOverlay> = ws
                    .overlays
                    .iter()
                    .filter(|ov| ov.uri != cand.uri)
                    .cloned()
                    .collect();
                analyze_with_overlays(
                    &cand.text,
                    cand_hash,
                    cand.path.as_deref(),
                    &cand.uri,
                    &dirs,
                    &overlays,
                )
                .index
            }
        };

        if let Some(cidx) = cand_idx {
            let found_idx = find_matching_global(&cidx, &def_uri, &short, &full_name, is_def_file);
            if let Some(other_sym_idx) = found_idx {
                let inc_def_here = include_declaration && is_def_file;
                let spans: Vec<Span> = cidx
                    .occurrences(other_sym_idx, inc_def_here)
                    .into_iter()
                    .filter(|s| s.file == cidx.doc)
                    .collect();
                if !spans.is_empty() {
                    out.push(FileSymbolOccurrences {
                        uri: cand.uri,
                        text: cand.text,
                        spans,
                        resolved_sym: Some((cidx, other_sym_idx)),
                    });
                }
            }
            continue;
        }

        // Fallback when a reverse-dependent file fails elaboration mid-edit: scan tokens
        // for qualified references matching `<def_module>::<short>` or `<alias>::<short>`.
        let fallback_spans = fallback_token_occurrences(
            &cand.text,
            cand_hash,
            &def_module,
            &short,
            is_def_file && include_declaration,
        );
        if !fallback_spans.is_empty() {
            out.push(FileSymbolOccurrences {
                uri: cand.uri,
                text: cand.text,
                spans: fallback_spans,
                resolved_sym: None,
            });
        }
    }

    out
}

fn find_matching_global(
    cidx: &SemanticIndex,
    def_uri: &str,
    short: &str,
    full_name: &str,
    is_def_file: bool,
) -> Option<usize> {
    if is_def_file {
        for (i, s) in cidx.syms.iter().enumerate() {
            if s.is_global()
                && s.def.file == cidx.doc
                && (s.name == short || s.name == full_name || last_segment(&s.name) == short)
            {
                return Some(i);
            }
        }
    }
    if let Some(&i) = cidx.by_name.get(full_name) {
        return Some(i);
    }
    for (i, s) in cidx.syms.iter().enumerate() {
        if !s.is_global() {
            continue;
        }
        let s_def_uri = cidx.files.get(&s.def.file).map(|f| f.uri.as_str());
        if s_def_uri == Some(def_uri) && last_segment(&s.name) == short {
            return Some(i);
        }
    }
    None
}

fn fallback_token_occurrences(
    text: &str,
    hash: Hash,
    def_module: &str,
    short: &str,
    include_def_decl: bool,
) -> Vec<Span> {
    let Ok((toks, _)) = hi_syntax::lex_recover(text.as_bytes(), hash) else {
        return Vec::new();
    };
    let mut aliases: Vec<String> = Vec::new();
    if let Ok(parsed) = hi_syntax::parse_recover(text.as_bytes(), hash) {
        for d in &parsed.file.decls {
            if d.kind == SyntaxDeclKind::Import && d.path == def_module && !d.alias.is_empty() {
                aliases.push(d.alias.clone());
            }
        }
    }
    let qualified = format!("{def_module}::{short}");
    let mut spans = Vec::new();
    for t in &toks {
        let is_qmatch = t.kind == TokenKind::QIdent
            && (t.text == qualified
                || aliases
                    .iter()
                    .any(|a| t.text == format!("{a}::{short}")));
        let is_def_match = include_def_decl && t.kind == TokenKind::Ident && t.text == short;
        if is_qmatch || is_def_match {
            spans.push(t.span);
        }
    }
    spans
}

fn collect_hi_files_under(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            let is_hidden = path != root
                && entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with('.') || n == "target");
            if !is_hidden {
                collect_hi_files_under(root, &path, out);
            }
        } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("hi") {
            out.push(path);
        }
    }
}

fn name_span_in_text(text: &str, span: Span, seg: &str) -> Option<Span> {
    let lo = span.lo as usize;
    let hi = span.hi as usize;
    if hi > text.len()
        || lo > hi
        || !text.is_char_boundary(lo)
        || !text.is_char_boundary(hi)
    {
        return None;
    }
    let slice = &text[lo..hi];
    if !slice.ends_with(seg) {
        return None;
    }
    let prefix = &slice[..slice.len() - seg.len()];
    if !prefix.is_empty() && !prefix.ends_with("::") {
        return None;
    }
    Some(Span::new(span.file, span.hi - seg.len() as u32, span.hi))
}

fn name_span(idx: &SemanticIndex, span: Span, sym: &Symbol) -> Option<Span> {
    if span.file != idx.doc {
        return None;
    }
    name_span_in_text(&idx.text, span, last_segment(&sym.name))
}

fn is_single_identifier(name: &str) -> bool {
    let Ok(toks) = hi_syntax::lex(name.as_bytes(), Hash::ZERO) else {
        return false;
    };
    let words: Vec<_> = toks
        .into_iter()
        .filter(|t| {
            !matches!(
                t.kind,
                TokenKind::Eof | TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent
            )
        })
        .collect();
    words.len() == 1 && words[0].kind == TokenKind::Ident && words[0].text == name
}

fn check_rename_conflict(
    idx: &SemanticIndex,
    sym_idx: usize,
    new_name: &str,
) -> Result<(), RequestError> {
    let sym = &idx.syms[sym_idx];
    let in_scope = |s: &Symbol, sp: Span| -> bool {
        s.is_global() || (s.scope.file == sp.file && s.scope.lo <= sp.lo && sp.hi <= s.scope.hi)
    };
    let is_inner = |a: &Symbol, b: &Symbol| -> bool {
        !a.is_global() && in_scope(b, a.scope) && (b.is_global() || a.scope != b.scope)
    };
    let line_of = |sp: Span| -> u32 { offset_to_position(&idx.text, sp.lo as usize).line + 1 };

    for (other_idx, other) in idx.syms.iter().enumerate() {
        if other_idx == sym_idx || last_segment(&other.name) != new_name {
            continue;
        }
        if other.is_global() && sym.is_global() {
            if other.name == new_name {
                return Err(RequestError::failed(format!(
                    "{new_name} is already declared"
                )));
            }
            continue;
        }
        if !other.is_global() && !sym.is_global() && other.scope == sym.scope {
            return Err(RequestError::failed(format!(
                "{new_name} is already bound at line {}",
                line_of(other.def)
            )));
        }
        if is_inner(sym, other) {
            for &u in &other.uses {
                if in_scope(sym, u) {
                    return Err(RequestError::failed(format!(
                        "renaming {} to {new_name} would capture the {new_name} used at line {}",
                        sym.name,
                        line_of(u)
                    )));
                }
            }
        }
        if is_inner(other, sym) {
            for &u in &sym.uses {
                if in_scope(other, u) {
                    return Err(RequestError::failed(format!(
                        "the {new_name} bound at line {} would capture the use of {} at line {}",
                        line_of(other.def),
                        sym.name,
                        line_of(u)
                    )));
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Formatting & Range Formatting (Minimal LCS Line Diff)
// ============================================================================

/// Formats the entire document or only the lines intersecting `range` via
/// `hi_syntax::format`, returning minimal line-level [`TextEdit`]s.
pub fn format_document(doc: &Document, range: Option<Range>) -> Result<Vec<TextEdit>, RequestError> {
    let parsed = hi_syntax::parse(doc.text.as_bytes(), doc.hash)
        .map_err(|_| RequestError::failed("the document has syntax errors: fix them to format it"))?;
    let formatted = hi_syntax::format(&parsed);

    let text = &doc.text;
    let old = split_lines(text);
    let new = split_lines(&formatted);

    let mut starts = Vec::with_capacity(old.len() + 1);
    starts.push(0usize);
    for l in &old {
        starts.push(starts.last().copied().unwrap_or(0) + l.len());
    }

    let (first, last) = match range {
        Some(r) => {
            let f = r.start.line as usize;
            let mut l = r.end.line as usize;
            if r.end.character == 0 && l > f {
                l -= 1;
            }
            (f, l)
        }
        None => (0, old.len()),
    };

    let mut edits = Vec::new();
    for h in diff_lines(&old, &new) {
        let touched = h.a0 <= last && (h.a1 > first || (h.a0 == h.a1 && h.a0 >= first));
        if !touched {
            continue;
        }
        edits.push(TextEdit {
            range: range_from_offsets(text, starts[h.a0], starts[h.a1]),
            new_text: h.lines.concat(),
        });
    }
    Ok(edits)
}

/// Splits `s` immediately after each `\n`, preserving line endings.
#[must_use]
pub fn split_lines(mut s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    while !s.is_empty() {
        match s.find('\n') {
            Some(i) => {
                out.push(&s[..=i]);
                s = &s[i + 1..];
            }
            None => {
                out.push(s);
                break;
            }
        }
    }
    out
}

struct LineHunk<'a> {
    a0: usize,
    a1: usize,
    lines: Vec<&'a str>,
}

const MAX_DIFF_CELLS: usize = 1 << 22;

fn diff_lines<'a>(a: &[&'a str], b: &[&'a str]) -> Vec<LineHunk<'a>> {
    let mut p = 0usize;
    while p < a.len() && p < b.len() && a[p] == b[p] {
        p += 1;
    }
    let mut s = 0usize;
    while s < a.len() - p && s < b.len() - p && a[a.len() - 1 - s] == b[b.len() - 1 - s] {
        s += 1;
    }
    let am = &a[p..a.len() - s];
    let bm = &b[p..b.len() - s];

    if am.is_empty() && bm.is_empty() {
        return Vec::new();
    }
    if am.is_empty() || bm.is_empty() || (am.len() + 1).saturating_mul(bm.len() + 1) > MAX_DIFF_CELLS
    {
        return vec![LineHunk {
            a0: p,
            a1: p + am.len(),
            lines: bm.to_vec(),
        }];
    }

    let n = am.len();
    let m = bm.len();
    let w = m + 1;
    let mut lcs = vec![0i32; (n + 1) * w];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i * w + j] = if am[i] == bm[j] {
                lcs[(i + 1) * w + (j + 1)] + 1
            } else {
                lcs[(i + 1) * w + j].max(lcs[i * w + (j + 1)])
            };
        }
    }

    let mut out = Vec::new();
    let mut cur: Option<LineHunk<'a>> = None;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n || j < m {
        if i < n && j < m && am[i] == bm[j] {
            if let Some(mut h) = cur.take() {
                h.a1 = p + i;
                out.push(h);
            }
            i += 1;
            j += 1;
        } else if j == m || (i < n && lcs[(i + 1) * w + j] >= lcs[i * w + (j + 1)]) {
            if cur.is_none() {
                cur = Some(LineHunk {
                    a0: p + i,
                    a1: p + i,
                    lines: Vec::new(),
                });
            }
            i += 1;
        } else {
            let h = cur.get_or_insert_with(|| LineHunk {
                a0: p + i,
                a1: p + i,
                lines: Vec::new(),
            });
            h.lines.push(bm[j]);
            j += 1;
        }
    }
    if let Some(mut h) = cur.take() {
        h.a1 = p + n;
        out.push(h);
    }
    out
}

// ============================================================================
// Code Actions (`quickfix` & `source.fixAll` from `hi_compiler::lint`)
// ============================================================================

/// Answers `textDocument/codeAction`, exposing lint quick-fixes overlapping
/// `range` and a non-overlapping `source.fixAll` action.
#[must_use]
pub fn code_actions(
    doc: &Document,
    an: Option<&Analysis>,
    range: Range,
    only: Option<&[CodeActionKind]>,
) -> Vec<CodeActionOrCommand> {
    let Some(an) = an else {
        return Vec::new();
    };
    let Some(uri) = parse_lsp_uri(&doc.uri) else {
        return Vec::new();
    };

    let want = |kind: &CodeActionKind| -> bool {
        let Some(filter) = only else {
            return true;
        };
        if filter.is_empty() {
            return true;
        }
        let ks = kind.as_str();
        filter.iter().any(|o| {
            let os = o.as_str();
            ks == os || ks.strip_prefix(os).is_some_and(|r| r.starts_with('.'))
        })
    };

    let text = &doc.text;
    let lo = position_to_offset(text, range.start) as u32;
    let hi = position_to_offset(text, range.end) as u32;

    let to_lsp_edits = |es: &[HiTextEdit]| -> Vec<TextEdit> {
        es.iter()
            .map(|e| TextEdit {
                range: range_from_offsets(text, e.span.lo as usize, e.span.hi as usize),
                new_text: e.text.clone(),
            })
            .collect()
    };

    let mut out = Vec::new();
    let mut all_edits: Vec<TextEdit> = Vec::new();
    let mut at = 0u32;

    for finding in &an.lint_findings {
        let Some(fix) = finding.hi_diag.fixes.first() else {
            continue;
        };
        if fix.edits.is_empty() {
            continue;
        }

        let span_lo = finding.hi_diag.span.lo;
        let span_hi = finding.hi_diag.span.hi;
        let rule_label = finding
            .hi_diag
            .facts
            .iter()
            .find(|f| f.kind == "rule")
            .map(|f| f.value.as_str())
            .unwrap_or(finding.hi_diag.code.as_str());
        if want(&CodeActionKind::QUICKFIX) && span_lo <= hi && lo <= span_hi {
            out.push(CodeActionOrCommand::CodeAction(CodeAction {
                title: format!("{} ({rule_label})", fix.title),
                kind: Some(CodeActionKind::QUICKFIX),
                diagnostics: Some(vec![finding.lsp_diag.clone()]),
                edit: Some(workspace_edit_for(uri.clone(), to_lsp_edits(&fix.edits))),
                is_preferred: Some(true),
                ..CodeAction::default()
            }));
        }

        let mut sorted = fix.edits.clone();
        sorted.sort_by_key(|e| e.span.lo);
        if sorted[0].span.lo < at || !disjoint_hi_edits(&sorted) {
            continue;
        }
        all_edits.extend(to_lsp_edits(&sorted));
        at = sorted[sorted.len() - 1].span.hi;
    }

    if want(&CodeActionKind::QUICKFIX) {
        proof_and_precondition_actions(doc, an, &uri, range, &mut out);
    }

    if want(&CodeActionKind::SOURCE_FIX_ALL) && !all_edits.is_empty() {
        out.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: "Apply every lint fix".to_owned(),
            kind: Some(CodeActionKind::SOURCE_FIX_ALL),
            edit: Some(workspace_edit_for(uri, all_edits)),
            ..CodeAction::default()
        }));
    }

    out
}

fn ranges_overlap(a: Range, b: Range) -> bool {
    a.start <= b.end && b.start <= a.end
}

fn diag_code_str(d: &Diagnostic) -> Option<&str> {
    match d.code.as_ref()? {
        NumberOrString::String(s) => Some(s.as_str()),
        NumberOrString::Number(_) => None,
    }
}

fn diag_kernel_code(d: &Diagnostic) -> Option<&str> {
    d.data
        .as_ref()
        .and_then(|v| v.get("kernelCode"))
        .and_then(|v| v.as_str())
}

fn is_proof_or_refinement_diag(diag: &Diagnostic, doc: &Document) -> bool {
    let Some(code) = diag_code_str(diag) else {
        return false;
    };
    if code == "E.OBLIGATION" {
        return true;
    }
    if matches!(code, "E.CHECK" | "E.KERNEL" | "E.ELABORATE") {
        if matches!(
            diag_kernel_code(diag),
            Some("core-refinement" | "core-proof")
        ) {
            return true;
        }
        let msg = diag.message.to_ascii_lowercase();
        if msg.contains("obligation")
            || msg.contains("not discharged")
            || msg.contains("cannot prove")
            || msg.contains("empty proof block")
            || msg.contains("unsupported proof tactic")
            || msg.contains("refinement")
            || msg.contains("proof")
        {
            return true;
        }
        let off = position_to_offset(&doc.text, diag.range.start);
        if let Some(d) = enclosing_decl(&doc.file.decls, off)
            && matches!(d.kind, SyntaxDeclKind::Theorem | SyntaxDeclKind::Lemma)
        {
            return true;
        }
    }
    false
}

fn is_refinement_or_contract_diag(diag: &Diagnostic) -> bool {
    let Some(code) = diag_code_str(diag) else {
        return false;
    };
    if code == "E.OBLIGATION" {
        return true;
    }
    if !matches!(code, "E.CHECK" | "E.KERNEL" | "E.ELABORATE") {
        return false;
    }
    if diag_kernel_code(diag) == Some("core-refinement") {
        return true;
    }
    let msg = diag.message.to_ascii_lowercase();
    msg.contains("not discharged")
        || msg.contains("refinement")
        || msg.contains("postcondition")
        || msg.contains("precondition")
        || msg.contains("bounds")
}

/// §7.2 Proof-synthesis & precondition-strengthening code actions for open proof
/// obligations, unproved refinement/theorem diagnostics, and `?` proof holes.
fn proof_and_precondition_actions(
    doc: &Document,
    an: &Analysis,
    uri: &Uri,
    range: Range,
    out: &mut Vec<CodeActionOrCommand>,
) {
    let text = &doc.text;
    let mut emitted_synth_targets: HashSet<(u32, u32, u32, u32)> = HashSet::new();
    let mut emitted_preconds: HashSet<(u32, String)> = HashSet::new();

    // 1. Detect `?` holes in the requested range (excluding session-type `?` inside protocols).
    let hole_tokens: Vec<_> = doc
        .tokens
        .iter()
        .filter(|t| t.kind == TokenKind::Symbol && t.text == "?")
        .filter(|t| {
            let r = span_to_range(text, t.span);
            if !ranges_overlap(r, range) {
                return false;
            }
            !matches!(
                enclosing_decl(&doc.file.decls, t.span.lo as usize).map(|d| d.kind),
                Some(SyntaxDeclKind::Protocol)
            )
        })
        .collect();

    for hole in hole_tokens {
        let hole_off = hole.span.lo as usize;
        let hole_range = span_to_range(text, hole.span);
        let inside_tactic_block = is_offset_in_tactic_block(doc, hole_off);
        let key = (
            hole_range.start.line,
            hole_range.start.character,
            hole_range.end.line,
            hole_range.end.character,
        );
        if emitted_synth_targets.insert(key) {
            emit_tactic_synthesis_actions(
                uri,
                hole_range,
                inside_tactic_block,
                None,
                "",
                out,
            );
        }
    }

    // 2. Inspect open proof obligations and unproved refinement / theorem diagnostics.
    let open_obligations: Vec<&Obligation> = an
        .module
        .as_ref()
        .map(|m| m.obligations.iter().filter(|o| !o.discharged).collect())
        .unwrap_or_default();

    for diag in &an.diagnostics {
        if !ranges_overlap(diag.range, range) || !is_proof_or_refinement_diag(diag, doc) {
            continue;
        }
        let diag_off = position_to_offset(text, diag.range.start);
        let decl = enclosing_decl(&doc.file.decls, diag_off);

        // 2a. Precondition strengthening for unproved refinement/bounds/contract diagnostics in a `fn`.
        if is_refinement_or_contract_diag(diag)
            && let Some(fn_decl) = decl
            && fn_decl.kind == SyntaxDeclKind::Fn
        {
            let matching_obl = open_obligations.iter().copied().find(|o| {
                ranges_overlap(span_to_range(text, o.span), diag.range)
            });
            if let Some(guard) = extract_missing_guard(text, &diag.message, matching_obl, fn_decl)
                && emitted_preconds.insert((fn_decl.span.lo, guard.clone()))
                && let Some(edit) = build_requires_edit(doc, fn_decl, &guard)
            {
                out.push(CodeActionOrCommand::CodeAction(CodeAction {
                    title: format!("Strengthen precondition: requires {guard}"),
                    kind: Some(CodeActionKind::QUICKFIX),
                    diagnostics: Some(vec![diag.clone()]),
                    edit: Some(workspace_edit_for(uri.clone(), vec![edit])),
                    is_preferred: Some(true),
                    ..CodeAction::default()
                }));
            }
        }

        // 2b. Synthesize proof tactics for theorems, lemmas, `by { ... }`, `decreasing_by`, or open obligations.
        if let Some((target_range, tactic_only, prefix)) =
            proof_synthesis_target(doc, decl, diag.range)
        {
            let key = (
                target_range.start.line,
                target_range.start.character,
                target_range.end.line,
                target_range.end.character,
            );
            if emitted_synth_targets.insert(key) {
                emit_tactic_synthesis_actions(
                    uri,
                    target_range,
                    tactic_only,
                    Some(diag),
                    prefix,
                    out,
                );
            }
        }
    }
}

fn is_offset_in_tactic_block(doc: &Document, off: usize) -> bool {
    if let Some(d) = enclosing_decl(&doc.file.decls, off) {
        if let Some(p) = &d.proof
            && p.kind == SyntaxProofKind::Tactic
            && span_has(p.span, off)
        {
            return true;
        }
        for c in &d.contracts {
            if c.kind == ContractKind::DecreasingBy && span_has(c.span, off) {
                return true;
            }
        }
        if find_by_expr_at(d, off).is_some() {
            return true;
        }
    }
    // Also handle syntax-error recovery where `by { ? }` didn't finish building a Proof node:
    // look backward in tokens on the same/preceding lines for `by` followed by `{` before `}`.
    let mut saw_lbrace = false;
    for t in doc.tokens.iter().rev() {
        if (t.span.lo as usize) >= off {
            continue;
        }
        if t.kind == TokenKind::Symbol && t.text == "}" {
            return false;
        }
        if t.kind == TokenKind::Symbol && t.text == "{" {
            saw_lbrace = true;
            continue;
        }
        if saw_lbrace {
            return t.kind == TokenKind::Keyword
                && (t.text == "by" || t.text == "decreasing_by");
        }
    }
    false
}

fn find_by_expr_at(d: &SyntaxDecl, off: usize) -> Option<Span> {
    let mut best: Option<Span> = None;
    let single = [d.clone()];
    walk_exprs(&single, &mut |e| {
        if e.kind == SyntaxExprKind::By && span_has(e.span, off) {
            best = Some(e.span);
        }
    });
    best
}

fn proof_synthesis_target(
    doc: &Document,
    decl: Option<&SyntaxDecl>,
    diag_range: Range,
) -> Option<(Range, bool, &'static str)> {
    let text = &doc.text;
    let diag_off = position_to_offset(text, diag_range.start);

    if let Some(d) = decl {
        if matches!(d.kind, SyntaxDeclKind::Theorem | SyntaxDeclKind::Lemma) {
            if let Some(proof) = &d.proof
                && proof.span.hi > proof.span.lo
            {
                return Some((span_to_range(text, proof.span), false, ""));
            }
            let end_line = line_end_offset(text, d.span.lo as usize);
            let pos = offset_to_position(text, end_line);
            return Some((Range::new(pos, pos), false, " := "));
        }
        for c in &d.contracts {
            if c.kind == ContractKind::DecreasingBy
                && (span_has(c.span, diag_off)
                    || ranges_overlap(span_to_range(text, c.span), diag_range))
            {
                return Some((span_to_range(text, c.span), false, "decreasing_by "));
            }
        }
        if let Some(by_span) = find_by_expr_at(d, diag_off) {
            return Some((span_to_range(text, by_span), false, ""));
        }
    }
    // For a non-`fn` open obligation or explicit `core-proof` diagnostic outside a `theorem`,
    // allow replacing the diagnostic range directly with a tactic script.
    if decl.is_none_or(|d| d.kind != SyntaxDeclKind::Fn) {
        return Some((diag_range, false, ""));
    }
    None
}

fn emit_tactic_synthesis_actions(
    uri: &Uri,
    target_range: Range,
    tactic_only: bool,
    diag: Option<&Diagnostic>,
    prefix: &str,
    out: &mut Vec<CodeActionOrCommand>,
) {
    const TACTICS: &[&str] = &["omega", "simp", "induction", "smt"];
    let preferred = diag
        .map(|d| {
            let msg = d.message.to_ascii_lowercase();
            if msg.contains("induction") {
                "induction"
            } else if msg.contains('=') && !msg.contains('≥') && !msg.contains('≤') && !msg.contains('<') && !msg.contains('>') {
                "simp"
            } else {
                "omega"
            }
        })
        .unwrap_or("omega");

    for &tac in TACTICS {
        let script = if tactic_only {
            tac.to_owned()
        } else if prefix == "decreasing_by " {
            format!("decreasing_by {{ {tac} }}")
        } else {
            format!("{prefix}by {{ {tac} }}")
        };
        let title = if tactic_only {
            format!("Synthesize proof: {tac} (by {{ {tac} }})")
        } else {
            format!("Synthesize proof: by {{ {tac} }}")
        };
        out.push(CodeActionOrCommand::CodeAction(CodeAction {
            title,
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: diag.map(|d| vec![d.clone()]),
            edit: Some(workspace_edit_for(
                uri.clone(),
                vec![TextEdit {
                    range: target_range,
                    new_text: script,
                }],
            )),
            is_preferred: Some(tac == preferred),
            ..CodeAction::default()
        }));
    }
}

fn extract_missing_guard(
    text: &str,
    diag_msg: &str,
    obl: Option<&Obligation>,
    fn_decl: &SyntaxDecl,
) -> Option<String> {
    let raw_goal = if let Some(o) = obl
        && !o.goal.trim().is_empty()
    {
        o.goal.trim().to_owned()
    } else if let Some(rest) = diag_msg.split_once("not discharged after the rewrite: ").map(|(_, r)| r) {
        rest.split_once(": ").map_or(rest, |(g, _)| g).trim().to_owned()
    } else {
        let rest = diag_msg.split_once("not discharged: ").map(|(_, r)| r)?;
        let before_follow = rest
            .split_once(" does not follow from ")
            .map_or(rest, |(g, _)| g);
        before_follow
            .split_once(": ")
            .map_or(before_follow, |(g, _)| g)
            .trim()
            .to_owned()
    };

    if raw_goal.is_empty() {
        return None;
    }

    // If the obligation references `result` (from an `ensures` postcondition), substitute
    // `result` with the function's single-line body expression so the `requires` clause
    // refers only to in-scope parameters.
    let mut guard = raw_goal;
    if contains_whole_word(&guard, "result")
        && let Some(body) = &fn_decl.body
    {
        let lo = (body.span.lo as usize).min(text.len());
        let hi = (body.span.hi as usize).min(text.len());
        if lo < hi && text.is_char_boundary(lo) && text.is_char_boundary(hi) {
            let body_slice = text[lo..hi].trim();
            if !body_slice.is_empty() && !body_slice.contains('\n') {
                guard = replace_whole_word(&guard, "result", body_slice);
            }
        }
    }

    if guard.is_empty() || contains_whole_word(&guard, "result") {
        return None;
    }
    Some(guard)
}

fn contains_whole_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut from = 0usize;
    while from < haystack.len() {
        let Some(rel) = haystack[from..].find(word) else {
            return false;
        };
        let a = from + rel;
        let b = a + word.len();
        let left_ok = a == 0 || !is_ident_byte(bytes[a - 1]);
        let right_ok = b == bytes.len() || !is_ident_byte(bytes[b]);
        if left_ok && right_ok {
            return true;
        }
        from = b;
    }
    false
}

fn replace_whole_word(haystack: &str, word: &str, replacement: &str) -> String {
    let bytes = haystack.as_bytes();
    let mut out = String::with_capacity(haystack.len());
    let mut last = 0usize;
    let mut from = 0usize;
    while from < haystack.len() {
        let Some(rel) = haystack[from..].find(word) else {
            break;
        };
        let a = from + rel;
        let b = a + word.len();
        let left_ok = a == 0 || !is_ident_byte(bytes[a - 1]);
        let right_ok = b == bytes.len() || !is_ident_byte(bytes[b]);
        if left_ok && right_ok {
            out.push_str(&haystack[last..a]);
            out.push_str(replacement);
            last = b;
        }
        from = b;
    }
    out.push_str(&haystack[last..]);
    out
}

fn line_start_offset(text: &str, off: usize) -> usize {
    let clamped = off.min(text.len());
    text[..clamped].rfind('\n').map_or(0, |nl| nl + 1)
}

fn line_end_offset(text: &str, off: usize) -> usize {
    let clamped = off.min(text.len());
    text[clamped..]
        .find('\n')
        .map_or(text.len(), |rel| clamped + rel)
}

fn build_requires_edit(doc: &Document, fn_decl: &SyntaxDecl, guard: &str) -> Option<TextEdit> {
    let text = &doc.text;
    let decl_line_start = line_start_offset(text, fn_decl.span.lo as usize);
    let base_indent_len = text[decl_line_start..]
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let base_indent = &text[decl_line_start..decl_line_start + base_indent_len];
    let contract_indent = format!("{base_indent}  ");

    // Locate the `=` symbol immediately preceding `fn_decl.body`.
    if let Some(body) = &fn_decl.body {
        let eq_tok = doc
            .tokens
            .iter()
            .filter(|t| {
                t.kind == TokenKind::Symbol
                    && t.text == "="
                    && t.span.lo >= fn_decl.span.lo
                    && t.span.hi <= body.span.lo
            })
            .max_by_key(|t| t.span.lo);

        if let Some(eq) = eq_tok {
            let eq_lo = (eq.span.lo as usize).min(text.len());
            let eq_line_start = line_start_offset(text, eq_lo);
            let before_eq_on_line = &text[eq_line_start..eq_lo];
            if before_eq_on_line.bytes().all(|b| b == b' ' || b == b'\t') {
                // `=` is already on its own indented line: insert `requires` line right above it.
                let pos = offset_to_position(text, eq_line_start);
                return Some(TextEdit {
                    range: Range::new(pos, pos),
                    new_text: format!("{contract_indent}requires {guard}\n"),
                });
            }
            // `=` is on the same line as the function signature: split onto indented contract + `=`.
            let mut ws_lo = eq_lo;
            while ws_lo > eq_line_start
                && matches!(text.as_bytes()[ws_lo - 1], b' ' | b'\t')
            {
                ws_lo -= 1;
            }
            return Some(TextEdit {
                range: range_from_offsets(text, ws_lo, eq_lo),
                new_text: format!("\n{contract_indent}requires {guard}\n{contract_indent}"),
            });
        }
    }

    // Fallback: insert `requires` on a new line right after the declaration header line.
    let header_end = line_end_offset(text, fn_decl.span.lo as usize);
    let pos = offset_to_position(text, header_end);
    Some(TextEdit {
        range: Range::new(pos, pos),
        new_text: format!("\n{contract_indent}requires {guard}"),
    })
}

fn disjoint_hi_edits(edits: &[HiTextEdit]) -> bool {
    edits.windows(2).all(|w| w[1].span.lo >= w[0].span.hi)
}

// ============================================================================
// Document Symbols & Workspace Symbols
// ============================================================================

fn decl_symbol_kind(k: SyntaxDeclKind) -> SymbolKind {
    match k {
        SyntaxDeclKind::Type | SyntaxDeclKind::Data | SyntaxDeclKind::Structure => {
            SymbolKind::STRUCT
        }
        SyntaxDeclKind::Fn => SymbolKind::FUNCTION,
        SyntaxDeclKind::Theorem | SyntaxDeclKind::Lemma => SymbolKind::OPERATOR,
        SyntaxDeclKind::Effect | SyntaxDeclKind::Protocol | SyntaxDeclKind::Class => {
            SymbolKind::INTERFACE
        }
        SyntaxDeclKind::Mutual => SymbolKind::NAMESPACE,
        _ => SymbolKind::CLASS,
    }
}

/// Answers `textDocument/documentSymbol` with a hierarchical symbol tree.
#[must_use]
pub fn document_symbols(doc: &Document) -> Vec<DocumentSymbol> {
    fn walk(decls: &[SyntaxDecl], text: &str) -> Vec<DocumentSymbol> {
        let mut syms = Vec::new();
        for d in decls {
            if d.kind == SyntaxDeclKind::Import {
                continue;
            }
            let name = if d.name.is_empty() {
                d.kind.as_str().to_owned()
            } else {
                d.name.clone()
            };
            let mut children = walk(&d.where_decls, text);
            for c in &d.ctors {
                #[allow(deprecated)]
                children.push(DocumentSymbol {
                    name: c.name.clone(),
                    detail: None,
                    kind: SymbolKind::CONSTRUCTOR,
                    tags: None,
                    deprecated: None,
                    range: span_to_range(text, c.span),
                    selection_range: name_range(text, c.span, &c.name),
                    children: None,
                });
            }
            for f in &d.fields {
                #[allow(deprecated)]
                children.push(DocumentSymbol {
                    name: f.name.clone(),
                    detail: None,
                    kind: SymbolKind::FIELD,
                    tags: None,
                    deprecated: None,
                    range: span_to_range(text, f.span),
                    selection_range: name_range(text, f.span, &f.name),
                    children: None,
                });
            }
            #[allow(deprecated)]
            syms.push(DocumentSymbol {
                name,
                detail: None,
                kind: decl_symbol_kind(d.kind),
                tags: None,
                deprecated: None,
                range: span_to_range(text, d.span),
                selection_range: name_range(text, d.span, &d.name),
                children: (!children.is_empty()).then_some(children),
            });
        }
        syms
    }

    walk(&doc.file.decls, &doc.text)
}

fn file_symbols(file: &SyntaxFile, text: &str, uri_str: &str) -> Vec<SymbolInformation> {
    let Some(uri) = parse_lsp_uri(uri_str) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    fn walk(
        decls: &[SyntaxDecl],
        container: &str,
        text: &str,
        uri: &Uri,
        out: &mut Vec<SymbolInformation>,
    ) {
        for d in decls {
            if d.kind == SyntaxDeclKind::Import {
                continue;
            }
            if !d.name.is_empty() {
                #[allow(deprecated)]
                out.push(SymbolInformation {
                    name: d.name.clone(),
                    kind: decl_symbol_kind(d.kind),
                    tags: None,
                    deprecated: None,
                    location: Location {
                        uri: uri.clone(),
                        range: name_range(text, d.span, &d.name),
                    },
                    container_name: (!container.is_empty()).then(|| container.to_owned()),
                });
            }
            for c in &d.ctors {
                #[allow(deprecated)]
                out.push(SymbolInformation {
                    name: c.name.clone(),
                    kind: SymbolKind::CONSTRUCTOR,
                    tags: None,
                    deprecated: None,
                    location: Location {
                        uri: uri.clone(),
                        range: name_range(text, c.span, &c.name),
                    },
                    container_name: (!d.name.is_empty()).then(|| d.name.clone()),
                });
            }
            walk(&d.where_decls, container, text, uri, out);
        }
    }
    walk(&file.decls, &file.module, text, &uri, &mut out);
    out
}

#[derive(Debug, Clone)]
struct CachedFileSymbols {
    size: u64,
    modified: Option<SystemTime>,
    symbols: Vec<SymbolInformation>,
}

/// Incremental mtime/size cache for unopened `.hi` files in the workspace.
#[derive(Debug, Default)]
pub struct WorkspaceSymbolCache {
    files: HashMap<PathBuf, CachedFileSymbols>,
}

impl WorkspaceSymbolCache {
    /// Returns the number of cached unopened workspace files.
    #[must_use]
    pub fn cached_len(&self) -> usize {
        self.files.len()
    }

    fn symbols_of(&mut self, path: &Path, meta: &fs::Metadata) -> Result<Vec<SymbolInformation>, RequestError> {
        let size = meta.len();
        let modified = meta.modified().ok();
        if let Some(c) = self.files.get(path)
            && c.size == size
            && c.modified == modified
        {
            return Ok(c.symbols.clone());
        }
        let raw = fs::read(path)
            .map_err(|e| RequestError::failed(format!("workspace symbols: {e}")))?;
        let text = String::from_utf8_lossy(&raw);
        let syms = match hi_syntax::parse_recover(&raw, Hash::ZERO) {
            Ok(out) => file_symbols(&out.file, &text, &path_to_uri(path)),
            Err(_) => Vec::new(),
        };
        self.files.insert(
            path.to_path_buf(),
            CachedFileSymbols {
                size,
                modified,
                symbols: syms.clone(),
            },
        );
        Ok(syms)
    }

    /// Searches open documents and `.hi` files under `root` (skipping hidden
    /// directories) for declarations fuzzy-matching `query`, evicting any
    /// deleted `.hi` files from the cache.
    pub fn query(
        &mut self,
        open_docs: &[Document],
        root: Option<&Path>,
        query: &str,
    ) -> Result<Vec<SymbolInformation>, RequestError> {
        let mut out = Vec::new();
        let mut open_paths: HashSet<PathBuf> = HashSet::new();

        for doc in open_docs {
            if let Some(p) = &doc.path {
                open_paths.insert(p.clone());
            }
            for sym in file_symbols(&doc.file, &doc.text, &doc.uri) {
                if fuzzy_match(&sym.name, query) {
                    out.push(sym);
                }
            }
        }

        if let Some(root_dir) = root {
            let mut seen_disk: HashSet<PathBuf> = HashSet::new();
            self.walk_dir(
                root_dir,
                root_dir,
                &open_paths,
                &mut seen_disk,
                query,
                &mut out,
            )?;
            self.files.retain(|path, _| seen_disk.contains(path));
        } else {
            self.files.retain(|path, _| path.exists());
        }

        out.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| a.location.uri.as_str().cmp(b.location.uri.as_str()))
                .then_with(|| a.location.range.start.line.cmp(&b.location.range.start.line))
        });
        Ok(out)
    }

    fn walk_dir(
        &mut self,
        root: &Path,
        dir: &Path,
        open_paths: &HashSet<PathBuf>,
        seen_disk: &mut HashSet<PathBuf>,
        query: &str,
        out: &mut Vec<SymbolInformation>,
    ) -> Result<(), RequestError> {
        let entries = fs::read_dir(dir)
            .map_err(|e| RequestError::failed(format!("workspace symbols: {e}")))?;
        for entry in entries {
            let entry =
                entry.map_err(|e| RequestError::failed(format!("workspace symbols: {e}")))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|e| RequestError::failed(format!("workspace symbols: {e}")))?;
            if file_type.is_dir() {
                let is_hidden = path != root
                    && entry
                        .file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with('.'));
                if !is_hidden {
                    self.walk_dir(root, &path, open_paths, seen_disk, query, out)?;
                }
                continue;
            }
            if !file_type.is_file()
                || path.extension().and_then(|e| e.to_str()) != Some("hi")
                || open_paths.contains(&path)
            {
                continue;
            }
            seen_disk.insert(path.clone());
            let meta = entry
                .metadata()
                .map_err(|e| RequestError::failed(format!("workspace symbols: {e}")))?;
            for sym in self.symbols_of(&path, &meta)? {
                if fuzzy_match(&sym.name, query) {
                    out.push(sym);
                }
            }
        }
        Ok(())
    }
}
