//! Semantic index built from an elaborated & kernel-checked CORE [`ModuleData`],
//! powering hover (types, effects, grades, contracts, docs, proof obligations),
//! go-to-definition, find-references, inlay hints, and semantic tokens.

use std::fmt::Write as _;

use hashbrown::{HashMap, HashSet};
use hi_base::{GradeOp, Mult, Span};
use hi_hash::Hash;
use hi_kernel::ast::{
    Binding, Decl as CoreDecl, ModuleData, Obligation, Pattern as CorePattern,
    PatternKind as CorePatternKind, Row, Term, TermKind,
};
use hi_syntax::{
    ContractKind, DeclKind as SyntaxDeclKind, ExprKind as SyntaxExprKind, File as SyntaxFile,
    Token, TokenKind, TypeKind as SyntaxTypeKind,
};
use lsp_types::{
    Hover, HoverContents, InlayHint, InlayHintKind, InlayHintLabel, InlayHintTooltip, Location,
    MarkupContent, MarkupKind, Position, Range, SemanticToken, SemanticTokenModifier,
    SemanticTokenType, SemanticTokens, SemanticTokensLegend,
};

use crate::analysis::{Analysis, Document, SourceFile};
use crate::position::{
    TextCursor, is_ident_byte, last_segment, offset_to_position, parse_lsp_uri,
    position_to_offset, span_to_range, utf16_len,
};

// ============================================================================
// Semantic Token Legend
// ============================================================================

pub const TOK_NAMESPACE: u32 = 0;
pub const TOK_TYPE: u32 = 1;
pub const TOK_FUNCTION: u32 = 2;
pub const TOK_VARIABLE: u32 = 3;
pub const TOK_PARAMETER: u32 = 4;
pub const TOK_KEYWORD: u32 = 5;
pub const TOK_NUMBER: u32 = 6;
pub const TOK_STRING: u32 = 7;
pub const TOK_COMMENT: u32 = 8;
pub const TOK_PROOF: u32 = 9;
pub const TOK_GHOST: u32 = 10;
pub const TOK_EFFECT: u32 = 11;
pub const TOK_GRADE: u32 = 12;
pub const TOK_CONTRACT: u32 = 13;

pub const MOD_DECLARATION: u32 = 1 << 0;
pub const MOD_DEFINITION: u32 = 1 << 1;
pub const MOD_READONLY: u32 = 1 << 2;
pub const MOD_DEPRECATED: u32 = 1 << 3;

/// Returns the LSP semantic token legend advertised in `initialize`.
#[must_use]
pub fn semantic_tokens_legend() -> SemanticTokensLegend {
    SemanticTokensLegend {
        token_types: vec![
            SemanticTokenType::NAMESPACE,
            SemanticTokenType::TYPE,
            SemanticTokenType::FUNCTION,
            SemanticTokenType::VARIABLE,
            SemanticTokenType::PARAMETER,
            SemanticTokenType::KEYWORD,
            SemanticTokenType::NUMBER,
            SemanticTokenType::STRING,
            SemanticTokenType::COMMENT,
            SemanticTokenType::new("proof"),
            SemanticTokenType::new("ghost"),
            SemanticTokenType::new("effect"),
            SemanticTokenType::new("grade"),
            SemanticTokenType::new("contract"),
        ],
        token_modifiers: vec![
            SemanticTokenModifier::DECLARATION,
            SemanticTokenModifier::DEFINITION,
            SemanticTokenModifier::READONLY,
            SemanticTokenModifier::DEPRECATED,
        ],
    }
}

// ============================================================================
// Semantic Index Data Structures
// ============================================================================

/// Kind of symbol bound in an elaborated CORE module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKindTag {
    Decl,
    Ctor,
    Param,
    Let,
    Lambda,
    Pattern,
    Region,
    Borrow,
}

impl SymbolKindTag {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decl => "decl",
            Self::Ctor => "ctor",
            Self::Param => "param",
            Self::Let => "let",
            Self::Lambda => "lambda",
            Self::Pattern => "pattern",
            Self::Region => "region",
            Self::Borrow => "borrow",
        }
    }

    #[must_use]
    pub const fn is_global(self) -> bool {
        matches!(self, Self::Decl | Self::Ctor)
    }
}

/// A resolved global or local binder in an elaborated module.
#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKindTag,
    pub def: Span,
    pub ty: Option<Term>,
    pub mult: Mult,
    pub decl: Option<CoreDecl>,
    pub uses: Vec<Span>,
    /// Multiplicity `0`: erased at run time.
    pub ghost: bool,
    /// Scope span for local binders (`Span::ZERO` for globals).
    pub scope: Span,
}

impl Symbol {
    #[must_use]
    pub fn is_global(&self) -> bool {
        self.kind.is_global()
    }

    #[must_use]
    pub fn type_text(&self) -> String {
        if let Some(d) = &self.decl {
            return signature(d);
        }
        self.ty.as_ref().map_or_else(String::new, ToString::to_string)
    }
}

/// One resolved reference to a [`Symbol`] inside the current document.
#[derive(Debug, Clone)]
pub struct Occurrence {
    pub span: Span,
    pub sym_idx: usize,
    pub term: Term,
}

/// Semantic index for one analyzed document version.
#[derive(Debug, Clone)]
pub struct SemanticIndex {
    pub doc: Hash,
    pub uri: String,
    pub text: String,
    pub files: HashMap<Hash, SourceFile>,
    pub terms: Vec<Term>,
    pub occs: Vec<Occurrence>,
    pub syms: Vec<Symbol>,
    pub by_name: HashMap<String, usize>,
    pub obligations: Vec<Obligation>,
    pub proofs: Vec<Span>,
    pub contracts: Vec<Span>,
    pub hints: Vec<InlayHint>,
}

/// Persistent linked-list lexical scope chain during CORE AST traversal.
#[derive(Clone)]
struct ScopeChain {
    entries: Vec<usize>,
}

impl ScopeChain {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn lookup(&self, syms: &[Symbol], name: &str) -> Option<usize> {
        self.entries
            .iter()
            .rev()
            .copied()
            .find(|&idx| syms[idx].name == name)
    }

    fn pushed(&self, sym_idx: Option<usize>) -> Self {
        let mut next = self.clone();
        if let Some(idx) = sym_idx {
            next.entries.push(idx);
        }
        next
    }
}

impl SemanticIndex {
    /// Builds a [`SemanticIndex`] from an elaborated & kernel-checked [`ModuleData`].
    #[must_use]
    pub fn build(
        md: &ModuleData,
        files: &HashMap<Hash, SourceFile>,
        doc: Hash,
        uri: String,
        cst: Option<&SyntaxFile>,
    ) -> Self {
        let text = files
            .get(&doc)
            .map(|f| f.text.clone())
            .unwrap_or_default();
        let mut idx = Self {
            doc,
            uri,
            text,
            files: files.clone(),
            terms: Vec::new(),
            occs: Vec::new(),
            syms: Vec::new(),
            by_name: HashMap::new(),
            obligations: Vec::new(),
            proofs: Vec::new(),
            contracts: Vec::new(),
            hints: Vec::new(),
        };

        // 1. Register all global declarations and constructors.
        for d in &md.decls {
            if d.name.is_empty() || d.kind == "import" {
                continue;
            }
            let def = idx.name_site(d.span, &d.name);
            let sym_idx = idx.syms.len();
            idx.syms.push(Symbol {
                name: d.name.clone(),
                kind: SymbolKindTag::Decl,
                def,
                ty: None,
                mult: Mult::Unrestricted,
                decl: Some(d.clone()),
                uses: Vec::new(),
                ghost: false,
                scope: Span::ZERO,
            });
            idx.by_name.insert(d.name.clone(), sym_idx);

            for c in &d.ctors {
                let cdef = idx.name_site(c.span, &c.name);
                let cidx = idx.syms.len();
                idx.syms.push(Symbol {
                    name: c.name.clone(),
                    kind: SymbolKindTag::Ctor,
                    def: cdef,
                    ty: c.ty.as_deref().cloned(),
                    mult: Mult::Unrestricted,
                    decl: None,
                    uses: Vec::new(),
                    ghost: false,
                    scope: Span::ZERO,
                });
                idx.by_name.insert(c.name.clone(), cidx);
            }
        }

        // 2. Walk declarations belonging to the current document.
        for d in &md.decls {
            if d.span.file == doc {
                idx.index_decl(d);
            }
        }

        // 3. Collect proof obligations belonging to the current document and emit
        //    concise proof obligation inlay hints.
        for o in &md.obligations {
            if o.span.file == doc {
                idx.obligations.push(o.clone());
                if o.span.hi > o.span.lo && (o.span.hi as usize) <= idx.text.len() {
                    let status = if o.discharged { "✓" } else { "✗" };
                    let solver = if o.solver.is_empty() {
                        "kernel"
                    } else {
                        o.solver.as_str()
                    };
                    idx.hints.push(InlayHint {
                        position: offset_to_position(&idx.text, o.span.hi as usize),
                        label: InlayHintLabel::String(format!("{status} {} ({solver})", o.kind)),
                        kind: None,
                        text_edits: None,
                        tooltip: Some(InlayHintTooltip::MarkupContent(MarkupContent {
                            kind: MarkupKind::Markdown,
                            value: proof_state(o),
                        })),
                        padding_left: Some(true),
                        padding_right: Some(false),
                        data: None,
                    });
                }
            }
        }

        // 4. Merge CST-only facts: tactic proof spans, contract spans, inferred effect/grade hints.
        if let Some(cst_file) = cst {
            idx.add_cst_facts(cst_file);
        }

        // Sort terms and occurrences by span length ascending so innermost matches first,
        // preferring occurrences whose symbol name matches the source slice at that span
        // (e.g. local `p` over synthetic `Point.x` sharing `p`'s span in `p.x`).
        idx.terms.sort_by_key(|t| span_len(t.span));
        let doc_text = &idx.text;
        let syms = &idx.syms;
        idx.occs.sort_by_key(|o| {
            let seg = last_segment(&syms[o.sym_idx].name);
            let matches_source = doc_text
                .get(o.span.lo as usize..o.span.hi as usize)
                .is_some_and(|s| s == seg || s.ends_with(&format!("::{seg}")));
            (span_len(o.span), !matches_source)
        });
        idx
    }

    fn name_site(&self, span: Span, name: &str) -> Span {
        let seg = last_segment(name);
        let Some(src) = self.files.get(&span.file) else {
            return span;
        };
        let lo = span.lo as usize;
        let hi = span.hi as usize;
        if hi > src.text.len()
            || lo > hi
            || !src.text.is_char_boundary(lo)
            || !src.text.is_char_boundary(hi)
        {
            return span;
        }
        let slice = &src.text[lo..hi];
        let bytes = slice.as_bytes();
        let mut from = 0usize;
        while from < slice.len() {
            let Some(rel) = slice[from..].find(seg) else {
                break;
            };
            let a = from + rel;
            let b = a + seg.len();
            let left_ok = a == 0 || !is_ident_byte(bytes[a - 1]);
            let right_ok = b == bytes.len() || !is_ident_byte(bytes[b]);
            if left_ok && right_ok {
                return Span::new(span.file, span.lo + a as u32, span.lo + b as u32);
            }
            from = b;
        }
        span
    }

    fn add_local(&mut self, b: &Binding, kind: SymbolKindTag, scope: Span) -> Option<usize> {
        if b.name.is_empty() || b.name == "_" {
            return None;
        }
        let def = self.name_site(b.span, &b.name);
        let sym_idx = self.syms.len();
        self.syms.push(Symbol {
            name: b.name.clone(),
            kind,
            def,
            ty: b.ty.as_deref().cloned(),
            mult: b.mult,
            decl: None,
            uses: Vec::new(),
            ghost: b.mult == Mult::Erased,
            scope,
        });
        Some(sym_idx)
    }

    fn index_decl(&mut self, d: &CoreDecl) {
        let mut sc = ScopeChain::new();
        for b in &d.params {
            if let Some(ty) = b.ty.as_deref() {
                self.walk_term(ty, &sc);
            }
            let sym = self.add_local(b, SymbolKindTag::Param, d.span);
            sc = sc.pushed(sym);
        }
        if let Some(res) = d.result.as_deref() {
            self.walk_term(res, &sc);
        }
        for c in &d.contracts {
            if let Some(t) = c.term.as_deref() {
                self.walk_term(t, &sc);
            }
        }
        if let Some(m) = d.metric.as_deref() {
            self.walk_term(m, &sc);
        }
        if let Some(body) = d.body.as_deref() {
            self.walk_term(body, &sc);
        }
        for clause in &d.clauses {
            let mut inner = sc.clone();
            let body_span = clause.body.as_deref().map_or(Span::ZERO, |b| b.span);
            for pat in clause.patterns.iter().flatten() {
                inner = self.index_pattern(pat, inner, body_span);
            }
            if let Some(body) = clause.body.as_deref() {
                self.walk_term(body, &inner);
            }
        }
        if let Some(p) = d.proof.as_deref()
            && p.span.file == self.doc
            && p.span.hi > p.span.lo
        {
            self.proofs.push(p.span);
        }
    }

    fn index_pattern(&mut self, p: &CorePattern, mut sc: ScopeChain, body: Span) -> ScopeChain {
        if p.kind == CorePatternKind::Var && !p.name.is_empty() && p.name != "_" {
            let sym_idx = self.syms.len();
            self.syms.push(Symbol {
                name: p.name.clone(),
                kind: SymbolKindTag::Pattern,
                def: p.span,
                ty: None,
                mult: Mult::Unrestricted,
                decl: None,
                uses: Vec::new(),
                ghost: false,
                scope: cover_span(p.span, body),
            });
            sc = sc.pushed(Some(sym_idx));
        }
        for a in &p.args {
            sc = self.index_pattern(a, sc, body);
        }
        sc
    }

    fn walk_term(&mut self, t: &Term, sc: &ScopeChain) {
        let in_doc = t.span.file == self.doc && t.span.hi > t.span.lo;
        if in_doc {
            self.terms.push(t.clone());
        }
        match t.kind {
            TermKind::Var | TermKind::Con => {
                let sym_idx = sc
                    .lookup(&self.syms, &t.name)
                    .or_else(|| self.by_name.get(&t.name).copied());
                if let Some(idx) = sym_idx
                    && in_doc
                {
                    self.occs.push(Occurrence {
                        span: t.span,
                        sym_idx: idx,
                        term: t.clone(),
                    });
                    self.syms[idx].uses.push(t.span);
                    if self.syms[idx].ty.is_none()
                        && self.syms[idx].kind == SymbolKindTag::Pattern
                        && let Some(ty) = t.ty.as_deref()
                    {
                        self.syms[idx].ty = Some(ty.clone());
                    }
                }
                for a in &t.args {
                    self.walk_term(a, sc);
                }
                return;
            }
            TermKind::Let => {
                if let Some(val) = t.args.first() {
                    self.walk_term(val, sc);
                }
                let mut inner = sc.clone();
                if let Some(bind) = t.binds.first() {
                    let scope = t
                        .args
                        .get(1)
                        .filter(|b| b.span.file == t.span.file)
                        .map_or(t.span, |b| b.span);
                    let sym_idx = self.add_local(bind, SymbolKindTag::Let, scope);
                    if let Some(idx) = sym_idx
                        && self.syms[idx].def.file == self.doc
                        && let Some(ty) = bind.ty.as_deref()
                    {
                        let def_hi = self.syms[idx].def.hi as usize;
                        let mult = self.syms[idx].mult;
                        self.hints.push(InlayHint {
                            position: offset_to_position(&self.text, def_hi),
                            label: InlayHintLabel::String(format!(
                                ": {}{}",
                                mult_prefix(mult),
                                ty
                            )),
                            kind: Some(InlayHintKind::TYPE),
                            text_edits: None,
                            tooltip: None,
                            padding_left: Some(false),
                            padding_right: Some(false),
                            data: None,
                        });
                    }
                    inner = inner.pushed(sym_idx);
                }
                for a in t.args.iter().skip(1) {
                    self.walk_term(a, &inner);
                }
                return;
            }
            TermKind::Lam
            | TermKind::Pi
            | TermKind::Sigma
            | TermKind::Borrow
            | TermKind::NewRegion => {
                let kind = match t.kind {
                    TermKind::Lam => SymbolKindTag::Lambda,
                    TermKind::Borrow => SymbolKindTag::Borrow,
                    TermKind::NewRegion => SymbolKindTag::Region,
                    _ => SymbolKindTag::Param,
                };
                let mut inner = sc.clone();
                for b in &t.binds {
                    if let Some(bt) = b.ty.as_deref() {
                        self.walk_term(bt, &inner);
                    }
                    let sym = self.add_local(b, kind, t.span);
                    inner = inner.pushed(sym);
                }
                for a in &t.args {
                    self.walk_term(a, &inner);
                }
                return;
            }
            _ => {}
        }

        for a in &t.args {
            self.walk_term(a, sc);
        }
        for c in &t.cases {
            let body_span = c.body.as_deref().map_or(Span::ZERO, |b| b.span);
            let inner = match &c.pattern {
                Some(p) => self.index_pattern(p, sc.clone(), body_span),
                None => sc.clone(),
            };
            if let Some(body) = c.body.as_deref() {
                self.walk_term(body, &inner);
            }
        }
    }

    fn add_cst_facts(&mut self, cst: &SyntaxFile) {
        for d in &cst.decls {
            if let Some(proof) = &d.proof
                && proof.span.hi > proof.span.lo
            {
                self.proofs.push(proof.span);
            }
            for c in &d.contracts {
                if c.span.hi > c.span.lo {
                    self.contracts.push(c.span);
                }
                if c.kind == ContractKind::DecreasingBy && c.span.hi > c.span.lo {
                    self.proofs.push(c.span);
                }
            }
            if let Some(body) = &d.body {
                collect_by_proofs(body, &mut self.proofs);
            }
            if d.kind != SyntaxDeclKind::Fn {
                continue;
            }
            let Some(&sym_idx) = self.by_name.get(&d.name) else {
                continue;
            };
            let Some(core_decl) = &self.syms[sym_idx].decl else {
                continue;
            };
            let declared_row = d.effect.is_some()
                || d.result
                    .as_ref()
                    .is_some_and(|r| r.kind == SyntaxTypeKind::Computation);
            let mut labels = Vec::new();
            if !declared_row && !empty_row(&core_decl.effect) {
                labels.push(format!("! {}", core_decl.effect));
            }
            if d.grade.is_none() && core_decl.grade.op != GradeOp::Zero {
                labels.push(format!("[{}]", core_decl.grade));
            }
            if labels.is_empty() {
                continue;
            }
            let mut end = (d.span.lo as usize).min(self.text.len());
            while end < self.text.len() && self.text.as_bytes()[end] != b'\n' {
                end += 1;
            }
            self.hints.push(InlayHint {
                position: offset_to_position(&self.text, end),
                label: InlayHintLabel::String(labels.join(" ")),
                kind: Some(InlayHintKind::TYPE),
                text_edits: None,
                tooltip: None,
                padding_left: Some(true),
                padding_right: Some(false),
                data: None,
            });
        }
    }

    /// Returns indices of all global symbols (`Decl` and `Ctor`).
    #[must_use]
    pub fn globals(&self) -> Vec<usize> {
        self.syms
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_global())
            .map(|(i, _)| i)
            .collect()
    }

    /// Resolves the symbol (and optional use [`Term`]) at byte offset `off`.
    #[must_use]
    pub fn symbol_at(&self, off: usize) -> Option<(usize, Option<&Term>)> {
        for o in &self.occs {
            if span_contains(o.span, off) {
                return Some((o.sym_idx, Some(&o.term)));
            }
        }
        for (i, s) in self.syms.iter().enumerate() {
            if s.def.file == self.doc && span_contains(s.def, off) {
                return Some((i, None));
            }
        }
        None
    }

    /// Returns the innermost [`Term`] containing byte offset `off`.
    #[must_use]
    pub fn term_at(&self, off: usize) -> Option<&Term> {
        self.terms.iter().find(|t| span_contains(t.span, off))
    }

    /// Resolves a compiler [`Span`] to an LSP [`Location`].
    #[must_use]
    pub fn location_of(&self, span: Span) -> Option<Location> {
        let src = self.files.get(&span.file)?;
        let uri = parse_lsp_uri(&src.uri)?;
        Some(Location {
            uri,
            range: span_to_range(&src.text, span),
        })
    }

    /// Returns all distinct source spans of `sym_idx` in source order.
    #[must_use]
    pub fn occurrences(&self, sym_idx: usize, include_def: bool) -> Vec<Span> {
        let sym = &self.syms[sym_idx];
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |s: Span| {
            if self.files.contains_key(&s.file) && seen.insert(s) {
                out.push(s);
            }
        };
        if include_def {
            add(sym.def);
        }
        let mut uses = sym.uses.clone();
        uses.sort_by_key(|s| s.lo);
        for u in uses {
            add(u);
        }
        out
    }

    /// Innermost local binder named `name` whose scope contains `off`.
    #[must_use]
    pub fn local_at(&self, name: &str, off: usize) -> Option<&Symbol> {
        let mut best: Option<&Symbol> = None;
        for s in &self.syms {
            if s.is_global()
                || s.name != name
                || s.scope.file != self.doc
                || !span_has(s.scope, off)
            {
                continue;
            }
            if best.is_none_or(|b| span_len(s.scope) < span_len(b.scope)) {
                best = Some(s);
            }
        }
        best
    }
}

fn collect_by_proofs(e: &hi_syntax::Expr, out: &mut Vec<Span>) {
    if e.kind == SyntaxExprKind::By && e.span.hi > e.span.lo {
        out.push(e.span);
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
        collect_by_proofs(child, out);
    }
    for a in &e.args {
        collect_by_proofs(a, out);
    }
    for c in &e.cases {
        collect_by_proofs(&c.body, out);
    }
    for init in &e.inits {
        collect_by_proofs(&init.value, out);
    }
}

#[inline]
#[must_use]
pub fn span_len(s: Span) -> u32 {
    s.hi.saturating_sub(s.lo)
}

#[inline]
#[must_use]
pub fn span_contains(s: Span, off: usize) -> bool {
    (s.lo as usize <= off && off < s.hi as usize) || (s.lo == s.hi && s.lo as usize == off)
}

#[inline]
#[must_use]
pub fn span_has(s: Span, off: usize) -> bool {
    s.lo as usize <= off && off <= s.hi as usize
}

fn cover_span(a: Span, b: Span) -> Span {
    if a.file != b.file || b.hi == 0 {
        return a;
    }
    Span::new(a.file, a.lo.min(b.lo), a.hi.max(b.hi))
}

#[inline]
#[must_use]
pub fn empty_row(r: &Row) -> bool {
    r.labels.is_empty() && r.tail.is_empty()
}

#[must_use]
pub const fn mult_prefix(m: Mult) -> &'static str {
    match m {
        Mult::Erased => "0 ",
        Mult::Linear => "1 ",
        Mult::Unrestricted => "",
    }
}

#[must_use]
pub const fn mult_name(m: Mult) -> &'static str {
    match m {
        Mult::Erased => "0 (erased: no run-time representation)",
        Mult::Linear => "1 (linear: used exactly once)",
        Mult::Unrestricted => "ω (unrestricted)",
    }
}

/// Renders an elaborated declaration's head with inferred effect row and grade.
#[must_use]
pub fn signature(d: &CoreDecl) -> String {
    signature_label(d).0
}

/// Renders `signature(d)` together with `[start, end)` UTF-16 code-unit offsets
/// of each explicit parameter (for `textDocument/signatureHelp`).
#[must_use]
pub fn signature_label(d: &CoreDecl) -> (String, Vec<[u32; 2]>) {
    let mut buf = String::new();
    let mut params = Vec::new();
    let _ = write!(buf, "{} {}", d.kind, d.name);
    for p in &d.params {
        let (open, close) = if p.implicit {
            ("{", "}")
        } else if p.instance {
            ("[", "]")
        } else {
            ("(", ")")
        };
        buf.push(' ');
        let lo = utf16_len(&buf);
        let ty_str = p
            .ty
            .as_deref()
            .map_or_else(|| "_".to_owned(), ToString::to_string);
        let _ = write!(buf, "{open}{}{}: {ty_str}{close}", mult_prefix(p.mult), p.name_with_space());
        if !p.implicit && !p.instance {
            params.push([lo, utf16_len(&buf)]);
        }
    }
    if let Some(res) = d.result.as_deref() {
        let _ = write!(buf, " : {res}");
    }
    if !empty_row(&d.effect) {
        let _ = write!(buf, " ! {}", d.effect);
    }
    if d.grade.op != GradeOp::Zero {
        let _ = write!(buf, " [{}]", d.grade);
    }
    (buf, params)
}

trait BindingExt {
    fn name_with_space(&self) -> String;
}

impl BindingExt for Binding {
    fn name_with_space(&self) -> String {
        format!("{} ", self.name)
    }
}

// ============================================================================
// Hover, Definition, References, Inlay Hints, Semantic Tokens
// ============================================================================

/// Answers `textDocument/hover` with type signature, effect row, grade,
/// contracts, doc comments, and proof obligation discharge status.
#[must_use]
pub fn hover(doc: &Document, an: Option<&Analysis>, pos: Position) -> Option<Hover> {
    let off = position_to_offset(&doc.text, pos);
    let idx = an.and_then(|a| a.index.as_ref())?;
    let mut parts = Vec::new();

    // 1. Proof obligations covering the cursor (innermost first).
    let mut obls: Vec<&Obligation> = idx
        .obligations
        .iter()
        .filter(|o| span_contains(o.span, off))
        .collect();
    obls.sort_by_key(|o| span_len(o.span));
    for o in obls {
        parts.push(proof_state(o));
    }

    // 2. Symbol or innermost term at the cursor.
    if let Some((sym_idx, use_term)) = idx.symbol_at(off) {
        let sym = &idx.syms[sym_idx];
        parts.push(symbol_hover(sym, use_term));
        if let Some(decl) = &sym.decl {
            // Doc comment from current document CST (or imported source if available).
            if let Some(docs) = find_doc_comment(doc, idx, sym) {
                parts.push(docs);
            }
            // Contracts on declaration.
            if !decl.contracts.is_empty() {
                let mut contract_lines = Vec::new();
                for c in &decl.contracts {
                    let detail = if !c.text.is_empty() {
                        c.text.clone()
                    } else if let Some(f) = &c.formula {
                        f.to_string()
                    } else if let Some(t) = c.term.as_deref() {
                        t.to_string()
                    } else if let Some(g) = &c.grade {
                        g.to_string()
                    } else {
                        c.values.join(", ")
                    };
                    if detail.is_empty() {
                        contract_lines.push(format!("- `{}`", c.kind));
                    } else {
                        contract_lines.push(format!("- `{} {}`", c.kind, detail));
                    }
                }
                parts.push(format!("**contracts**\n\n{}", contract_lines.join("\n")));
            }
        }
    } else if let Some(t) = idx.term_at(off) {
        parts.push(term_hover(t));
    }

    if parts.is_empty() {
        return None;
    }
    Some(Hover {
        contents: HoverContents::Markup(MarkupContent {
            kind: MarkupKind::Markdown,
            value: parts.join("\n\n---\n\n"),
        }),
        range: None,
    })
}

pub(crate) fn find_doc_comment(doc: &Document, idx: &SemanticIndex, sym: &Symbol) -> Option<String> {
    if sym.def.file == idx.doc {
        for d in &doc.file.decls {
            if d.name == sym.name && !d.docs.is_empty() {
                let joined = d.docs.join("\n").trim().to_owned();
                if !joined.is_empty() {
                    return Some(joined);
                }
            }
        }
    } else if let Some(src) = idx.files.get(&sym.def.file)
        && let Ok(parsed) = hi_syntax::parse(src.text.as_bytes(), sym.def.file)
    {
        let short = last_segment(&sym.name);
        for d in &parsed.decls {
            if (d.name == short || d.name == sym.name) && !d.docs.is_empty() {
                let joined = d.docs.join("\n").trim().to_owned();
                if !joined.is_empty() {
                    return Some(joined);
                }
            }
        }
    }
    None
}

fn symbol_hover(sym: &Symbol, use_term: Option<&Term>) -> String {
    if let Some(d) = &sym.decl {
        return format!("```hilang\n{}\n```", signature(d));
    }
    let ty = use_term
        .and_then(|u| u.ty.as_deref())
        .or(sym.ty.as_ref());
    let mut s = format!("```hilang\n{}", sym.name);
    if let Some(t) = ty {
        let _ = write!(s, " : {t}");
    }
    let _ = write!(s, "\n```\n{}", sym.kind.as_str());
    if !sym.is_global() {
        let _ = write!(s, " · multiplicity {}", mult_name(sym.mult));
    }
    if let Some(u) = use_term {
        s.push_str(&effect_grade(u));
    }
    s
}

fn term_hover(t: &Term) -> String {
    let body = match t.ty.as_deref() {
        Some(ty) => format!(": {ty}"),
        None => t.to_string(),
    };
    format!("```hilang\n{body}\n```{}", effect_grade(t))
}

fn effect_grade(t: &Term) -> String {
    let mut s = String::new();
    if !empty_row(&t.effect) {
        let _ = write!(s, "\n\neffects: `{}`", t.effect);
    }
    if t.grade.op != GradeOp::Zero {
        let _ = write!(s, "\n\ngrade: `{}`", t.grade);
    }
    s
}

/// Renders one proof obligation as markdown: kind, hypotheses, goal, status, solver, cert.
#[must_use]
pub fn proof_state(o: &Obligation) -> String {
    let mut b = String::new();
    let _ = write!(b, "**proof obligation** ({})\n\n", o.kind);
    if o.assumptions.is_empty() {
        b.push_str("hypotheses: none\n\n");
    } else {
        b.push_str("hypotheses:\n");
        for a in &o.assumptions {
            let _ = writeln!(b, "- `{a}`");
        }
        b.push('\n');
    }
    let _ = write!(b, "goal: `{}`\n\n", o.goal);
    let status = if o.discharged { "discharged" } else { "open" };
    let solver = if o.solver.is_empty() {
        "kernel"
    } else {
        o.solver.as_str()
    };
    let _ = write!(b, "status: {status} · solver: {solver}");
    if !o.cert_hash.is_zero() {
        let hex = o.cert_hash.to_hex();
        let short = &hex[..16.min(hex.len())];
        let _ = write!(b, " · certificate: `{short}`");
    }
    b
}

/// Answers `textDocument/definition`.
#[must_use]
pub fn definition(doc: &Document, an: Option<&Analysis>, pos: Position) -> Option<Location> {
    let idx = an.and_then(|a| a.index.as_ref())?;
    let off = position_to_offset(&doc.text, pos);
    let (sym_idx, _) = idx.symbol_at(off)?;
    idx.location_of(idx.syms[sym_idx].def)
}

/// Answers `textDocument/references`.
#[must_use]
pub fn references(
    doc: &Document,
    an: Option<&Analysis>,
    pos: Position,
    include_declaration: bool,
) -> Vec<Location> {
    let Some(idx) = an.and_then(|a| a.index.as_ref()) else {
        return Vec::new();
    };
    let off = position_to_offset(&doc.text, pos);
    let Some((sym_idx, _)) = idx.symbol_at(off) else {
        return Vec::new();
    };
    idx.occurrences(sym_idx, include_declaration)
        .into_iter()
        .filter_map(|s| idx.location_of(s))
        .collect()
}

/// Answers `textDocument/inlayHint`, optionally filtered to `range`.
#[must_use]
pub fn inlay_hints(
    _doc: &Document,
    an: Option<&Analysis>,
    range: Option<Range>,
) -> Vec<InlayHint> {
    let Some(idx) = an.and_then(|a| a.index.as_ref()) else {
        return Vec::new();
    };
    let mut out: Vec<InlayHint> = idx
        .hints
        .iter()
        .filter(|h| {
            range.is_none_or(|r| {
                (h.position.line > r.start.line
                    || (h.position.line == r.start.line && h.position.character >= r.start.character))
                    && (h.position.line < r.end.line
                        || (h.position.line == r.end.line && h.position.character <= r.end.character))
            })
        })
        .cloned()
        .collect();
    out.sort_by_key(|h| (h.position.line, h.position.character));
    out
}

fn is_grade_keyword(word: &str) -> bool {
    matches!(word, "allocation" | "stack" | "no_alloc")
}

fn is_contract_keyword(word: &str) -> bool {
    ContractKind::from_keyword(word).is_some()
}

fn collect_type_grade_spans(ty: &hi_syntax::TypeExpr, out: &mut Vec<Span>) {
    if let Some(g) = &ty.grade
        && g.span.hi > g.span.lo
    {
        out.push(g.span);
    }
    for a in &ty.args {
        collect_type_grade_spans(a, out);
    }
    if let Some(b) = &ty.binder
        && let Some(bt) = &b.ty
    {
        collect_type_grade_spans(bt, out);
    }
    for b in &ty.binders {
        if let Some(bt) = &b.ty {
            collect_type_grade_spans(bt, out);
        }
    }
    for child in [
        ty.result.as_deref(),
        ty.left.as_deref(),
        ty.right.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        collect_type_grade_spans(child, out);
    }
}

fn collect_decl_grade_spans(decls: &[hi_syntax::Decl], out: &mut Vec<Span>) {
    for d in decls {
        if let Some(g) = &d.grade
            && g.span.hi > g.span.lo
        {
            out.push(g.span);
        }
        for c in &d.contracts {
            if let Some(g) = &c.grade
                && g.span.hi > g.span.lo
            {
                out.push(g.span);
            }
        }
        for b in &d.binders {
            if let Some(bt) = &b.ty {
                collect_type_grade_spans(bt, out);
            }
        }
        if let Some(res) = &d.result {
            collect_type_grade_spans(res, out);
        }
        for t in &d.type_args {
            collect_type_grade_spans(t, out);
        }
        for f in &d.fields {
            if let Some(ft) = &f.ty {
                collect_type_grade_spans(ft, out);
            }
        }
        for c in &d.ctors {
            collect_type_grade_spans(&c.ty, out);
        }
        collect_decl_grade_spans(&d.where_decls, out);
    }
}

/// Identifies token byte offsets that represent pure namespace/module identifiers
/// (`module <path>`, `import <path>`, `import <path> as <alias>`).
fn collect_namespace_token_offsets(toks: &[&Token]) -> HashSet<u32> {
    let mut ns_offs = HashSet::new();
    let significant: Vec<&Token> = toks
        .iter()
        .copied()
        .filter(|t| {
            !matches!(
                t.kind,
                TokenKind::Eof
                    | TokenKind::Newline
                    | TokenKind::Indent
                    | TokenKind::Dedent
                    | TokenKind::Comment
                    | TokenKind::DocComment
                    | TokenKind::ProofNote
            )
        })
        .collect();

    for (i, &t) in significant.iter().enumerate() {
        if t.kind == TokenKind::Keyword
            && (t.text == "module" || t.text == "import")
            && let Some(next) = significant.get(i + 1)
            && matches!(next.kind, TokenKind::Ident | TokenKind::QIdent)
        {
            ns_offs.insert(next.span.lo);
            if t.text == "import"
                && let Some(as_kw) = significant.get(i + 2)
                && as_kw.kind == TokenKind::Keyword
                && as_kw.text == "as"
                && let Some(alias) = significant.get(i + 3)
                && alias.kind == TokenKind::Ident
            {
                ns_offs.insert(alias.span.lo);
            }
        }
    }
    ns_offs
}

/// Emits delta-encoded, line-split LSP semantic tokens within byte window `[from, to)`.
struct TokenEmitter<'a> {
    text: &'a str,
    from: usize,
    to: usize,
    cursor: TextCursor<'a>,
    prev: Position,
    data: Vec<SemanticToken>,
}

impl<'a> TokenEmitter<'a> {
    fn new(text: &'a str, from: usize, to: usize) -> Self {
        Self {
            text,
            from,
            to,
            cursor: TextCursor::new(text),
            prev: Position::new(0, 0),
            data: Vec::new(),
        }
    }

    fn emit(&mut self, mut lo: usize, hi: usize, tok_type: u32, mods: u32) {
        lo = lo.min(self.text.len());
        let hi = hi.min(self.text.len());
        if lo >= self.to || hi <= self.from || lo >= hi {
            return;
        }
        while lo < hi {
            if !self.text.is_char_boundary(lo) {
                break;
            }
            let end = match self.text[lo..hi].find('\n') {
                Some(nl) => lo + nl,
                None => hi,
            };
            if self.text.is_char_boundary(end) {
                let length = utf16_len(&self.text[lo..end]);
                if length > 0 {
                    let start = self.cursor.advance(lo);
                    let delta_line = start.line - self.prev.line;
                    let delta_start = if start.line == self.prev.line {
                        start.character - self.prev.character
                    } else {
                        start.character
                    };
                    self.data.push(SemanticToken {
                        delta_line,
                        delta_start,
                        length,
                        token_type: tok_type,
                        token_modifiers_bitset: mods,
                    });
                    self.prev = start;
                }
            }
            lo = end.saturating_add(1);
        }
    }
}

fn is_builtin_type(word: &str) -> bool {
    matches!(
        word,
        "Int"
            | "Nat"
            | "Bool"
            | "String"
            | "Char"
            | "Unit"
            | "Float"
            | "Type"
            | "Prop"
            | "SProp"
            | "I8"
            | "I16"
            | "I32"
            | "I64"
            | "U8"
            | "U16"
            | "U32"
            | "U64"
            | "F32"
            | "F64"
    )
}

/// Computes delta-encoded LSP semantic tokens for the whole document or `range`.
#[must_use]
pub fn semantic_tokens(
    doc: &Document,
    an: Option<&Analysis>,
    range: Option<Range>,
) -> SemanticTokens {
    // Precompute maps by byte offset from semantic index.
    let mut ghost_offs: HashSet<u32> = HashSet::new();
    let mut decl_offs: HashSet<u32> = HashSet::new();
    let mut sym_types: HashMap<u32, u32> = HashMap::new();
    let mut proofs: Vec<Span> = Vec::new();
    let mut contracts: Vec<Span> = Vec::new();
    let mut grades: Vec<Span> = Vec::new();
    collect_decl_grade_spans(&doc.file.decls, &mut grades);

    if let Some(idx) = an.and_then(|a| a.index.as_ref()) {
        for sym in &idx.syms {
            let tok_type = if sym.ghost {
                TOK_GHOST
            } else {
                match sym.kind {
                    SymbolKindTag::Param => TOK_PARAMETER,
                    SymbolKindTag::Ctor => TOK_TYPE,
                    SymbolKindTag::Decl => match sym.decl.as_ref().map(|d| d.kind.as_str()) {
                        Some("type" | "data" | "structure" | "class" | "protocol") => TOK_TYPE,
                        Some("effect") => TOK_EFFECT,
                        _ => TOK_FUNCTION,
                    },
                    _ => TOK_VARIABLE,
                }
            };
            if sym.def.file == idx.doc {
                decl_offs.insert(sym.def.lo);
                sym_types.insert(sym.def.lo, tok_type);
                if sym.ghost {
                    ghost_offs.insert(sym.def.lo);
                }
            }
            for u in &sym.uses {
                if u.file == idx.doc {
                    sym_types.insert(u.lo, tok_type);
                    if sym.ghost {
                        ghost_offs.insert(u.lo);
                    }
                }
            }
        }
        proofs.clone_from(&idx.proofs);
        contracts.clone_from(&idx.contracts);
    }

    let in_spans = |spans: &[Span], off: u32| -> bool {
        spans.iter().any(|p| p.lo <= off && off < p.hi)
    };

    let (from, to) = match range {
        Some(r) => (
            position_to_offset(&doc.text, r.start),
            position_to_offset(&doc.text, r.end),
        ),
        None => (0, doc.text.len()),
    };

    let mut toks: Vec<&Token> = doc.tokens.iter().collect();
    toks.sort_by_key(|t| t.span.lo);
    let ns_offs = collect_namespace_token_offsets(&toks);

    let mut emitter = TokenEmitter::new(&doc.text, from, to);

    for t in toks {
        if matches!(
            t.kind,
            TokenKind::Eof | TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent
        ) {
            continue;
        }
        let lo = (t.span.lo as usize).min(doc.text.len());
        let hi = (t.span.hi as usize).min(doc.text.len());
        if lo >= to {
            break;
        }
        if hi <= from || lo >= hi {
            continue;
        }

        // Qualified identifiers (`a::b::c`): highlight module/import paths entirely as
        // `TOK_NAMESPACE`, and qualified references with `TOK_NAMESPACE` prefix segments
        // followed by the resolved symbol token type on the final segment.
        if t.kind == TokenKind::QIdent && doc.text.is_char_boundary(lo) && doc.text.is_char_boundary(hi)
        {
            let full_is_ns = ns_offs.contains(&t.span.lo);
            let final_class = if full_is_ns {
                (TOK_NAMESPACE, 0)
            } else {
                classify_token(
                    t,
                    &ghost_offs,
                    &decl_offs,
                    &sym_types,
                    &ns_offs,
                    &proofs,
                    &contracts,
                    &grades,
                    in_spans,
                )
                .unwrap_or((TOK_VARIABLE, 0))
            };
            let slice = &doc.text[lo..hi];
            let mut seg_start = 0usize;
            while seg_start < slice.len() {
                if let Some(rel) = slice[seg_start..].find("::") {
                    let seg_end = seg_start + rel;
                    emitter.emit(lo + seg_start, lo + seg_end, TOK_NAMESPACE, 0);
                    seg_start = seg_end + 2;
                } else {
                    emitter.emit(lo + seg_start, hi, final_class.0, final_class.1);
                    break;
                }
            }
            continue;
        }

        let Some((mut tok_type, mut mods)) = classify_token(
            t,
            &ghost_offs,
            &decl_offs,
            &sym_types,
            &ns_offs,
            &proofs,
            &contracts,
            &grades,
            in_spans,
        ) else {
            continue;
        };

        // Ensure declaration modifier only applies on actual identifier defs.
        if !matches!(t.kind, TokenKind::Ident | TokenKind::QIdent) {
            mods = 0;
        }
        if tok_type == TOK_PROOF && t.kind == TokenKind::Comment {
            tok_type = TOK_COMMENT;
        }

        emitter.emit(lo, hi, tok_type, mods);
    }

    SemanticTokens {
        result_id: None,
        data: emitter.data,
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_token<F>(
    t: &Token,
    ghost_offs: &HashSet<u32>,
    decl_offs: &HashSet<u32>,
    sym_types: &HashMap<u32, u32>,
    ns_offs: &HashSet<u32>,
    proofs: &[Span],
    contracts: &[Span],
    grades: &[Span],
    in_spans: F,
) -> Option<(u32, u32)>
where
    F: Fn(&[Span], u32) -> bool,
{
    let off = t.span.lo;
    let mods = if decl_offs.contains(&off) {
        MOD_DECLARATION
    } else {
        0
    };
    let base = match t.kind {
        TokenKind::Ident | TokenKind::QIdent => {
            if ns_offs.contains(&off) {
                return Some((TOK_NAMESPACE, 0));
            }
            if in_spans(grades, off) {
                return Some((TOK_GRADE, 0));
            }
            if ghost_offs.contains(&off) {
                return Some((TOK_GHOST, mods));
            }
            if let Some(&ty) = sym_types.get(&off) {
                ty
            } else if is_builtin_type(last_segment(&t.text)) {
                TOK_TYPE
            } else {
                TOK_VARIABLE
            }
        }
        TokenKind::Keyword => {
            if is_grade_keyword(&t.text) {
                return Some((TOK_GRADE, 0));
            }
            if is_contract_keyword(&t.text) {
                return Some((TOK_CONTRACT, 0));
            }
            TOK_KEYWORD
        }
        TokenKind::Int | TokenKind::Float => {
            if in_spans(grades, off) {
                return Some((TOK_GRADE, 0));
            }
            TOK_NUMBER
        }
        TokenKind::String | TokenKind::Char => TOK_STRING,
        TokenKind::Comment | TokenKind::DocComment => return Some((TOK_COMMENT, 0)),
        TokenKind::ProofNote => return Some((TOK_PROOF, 0)),
        TokenKind::Symbol | TokenKind::Invalid => {
            if in_spans(grades, off) {
                return Some((TOK_GRADE, 0));
            }
            if in_spans(proofs, off) {
                return Some((TOK_PROOF, 0));
            }
            return None;
        }
        TokenKind::Eof | TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent => {
            return None;
        }
    };

    if in_spans(proofs, off) {
        return Some((TOK_PROOF, mods));
    }
    if in_spans(contracts, off) && base == TOK_KEYWORD {
        return Some((TOK_CONTRACT, 0));
    }
    Some((base, mods))
}
