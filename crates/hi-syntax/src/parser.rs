//! Recursive-descent + Pratt parser with layout contexts and declaration-level error recovery.

use hi_base::Span;
use hi_hash::Hash;

use crate::cst::{
    AttrArg, Attribute, Clause, Comment, CommentKind, ContractKind, CtorDecl, DECL_KEYWORDS, Decl,
    DeclKind, Field, File, OpDecl, TokenKind,
};
use crate::errors::{ErrorList, SyntaxError};
use crate::formula::{FORM_COMPARE, formula_infix_prec};
use crate::lexer::{Lexeme, lex_compact};
use crate::nfc::normalize;
use crate::types::{is_binder_start, is_name_token, starts_type_arg, token_at};

/// Layout column of a line-limited context (contracts, theorem statements):
/// no following line continues it.
pub(crate) const LINE_LAYOUT: usize = usize::MAX;

/// Tokens that may start a top-level declaration.
const DECL_START: [&str; 19] = [
    "@",
    "partial",
    "pure",
    "total",
    DECL_KEYWORDS[0],
    DECL_KEYWORDS[1],
    DECL_KEYWORDS[2],
    DECL_KEYWORDS[3],
    DECL_KEYWORDS[4],
    DECL_KEYWORDS[5],
    DECL_KEYWORDS[6],
    DECL_KEYWORDS[7],
    DECL_KEYWORDS[8],
    DECL_KEYWORDS[9],
    DECL_KEYWORDS[10],
    DECL_KEYWORDS[11],
    DECL_KEYWORDS[12],
    DECL_KEYWORDS[13],
    DECL_KEYWORDS[14],
];

/// Result of [`parse_recover`], containing both the (possibly partial) CST and all diagnostics.
#[derive(Debug, Clone)]
pub struct ParseOutput {
    pub file: File,
    pub errors: ErrorList,
}

/// Lexes and parses `src` into a HILANG concrete syntax tree.
/// Returns `Err(ErrorList)` if any lexical or syntax error occurred.
pub fn parse(src: &[u8], file: Hash) -> Result<File, ErrorList> {
    let out = parse_recover(src, file).map_err(ErrorList::from)?;
    if out.errors.is_empty() {
        Ok(out.file)
    } else {
        Err(out.errors)
    }
}

/// Lexes and parses `src` with declaration-level error recovery.
/// Fails early only on invalid UTF-8; otherwise returns the parsed declarations
/// together with all lexical and syntax errors sorted by byte offset.
pub fn parse_recover(src: &[u8], file: Hash) -> Result<ParseOutput, SyntaxError> {
    let normalized = normalize(src).map_err(|mut e| {
        e.file = file;
        e.span.file = file;
        e
    })?;
    let (toks, lex_errs) = lex_compact(&normalized, file);
    let last_line = toks.last().map_or(1, |t| t.line);
    let end = normalized.len();
    let eof = Lexeme {
        kind: TokenKind::Eof,
        text: std::borrow::Cow::Borrowed(""),
        line: last_line + 1,
        column: 1,
        lo: end,
        hi: end,
    };

    let mut f = File {
        file_hash: file,
        ..File::default()
    };

    let (errs, comments, spans, notes) = {
        let mut p = Parser {
            toks: &toks,
            pos: 0,
            file,
            src: &normalized,
            eof,
            notes: Vec::new(),
            errs: lex_errs,
            layout: 0,
            prev_line: 0,
            in_arm: false,
            stop_at_gt: false,
        };
        p.parse_file(&mut f);
        p.attach_docs(&mut f.decls);
        let comments: Vec<Comment> = toks.iter().filter_map(|t| p.comment(t)).collect();
        let spans: Vec<Span> = toks.iter().map(|t| t.span(file)).collect();
        (p.errs.sorted(), comments, spans, p.notes)
    };

    f.proof_notes.extend(notes);
    f.comments = comments;
    f.spans = spans;
    f.source = normalized;

    Ok(ParseOutput {
        file: f,
        errors: errs,
    })
}

pub(crate) struct Parser<'a> {
    pub(crate) toks: &'a [Lexeme<'a>],
    pub(crate) pos: usize,
    pub(crate) file: Hash,
    pub(crate) src: &'a [u8],
    pub(crate) eof: Lexeme<'a>,
    pub(crate) notes: Vec<String>,
    pub(crate) errs: ErrorList,
    /// Innermost layout column (0 inside brackets, `LINE_LAYOUT` in line-limited contexts).
    pub(crate) layout: usize,
    /// Line of the last significant token consumed.
    pub(crate) prev_line: usize,
    /// True inside a match arm outside brackets, where `|` starts the next arm.
    pub(crate) in_arm: bool,
    /// True inside an angle-bracketed type argument (`<...>`), where `>` terminates a formula.
    pub(crate) stop_at_gt: bool,
}

impl<'a> Parser<'a> {
    fn comment(&self, t: &Lexeme<'a>) -> Option<Comment> {
        let kind = match t.kind {
            TokenKind::DocComment => CommentKind::Doc,
            TokenKind::ProofNote => CommentKind::ProofNote,
            TokenKind::Comment => {
                if t.hi.saturating_sub(t.lo) >= 4 && self.src[t.lo + 1] == b'*' {
                    CommentKind::Block
                } else {
                    CommentKind::Line
                }
            }
            _ => return None,
        };
        Some(Comment {
            kind,
            text: t.text.clone().into_owned(),
            span: t.span(self.file),
        })
    }

    #[inline]
    pub(crate) fn cur(&self) -> &Lexeme<'a> {
        self.toks.get(self.pos).unwrap_or(&self.eof)
    }

    #[inline]
    pub(crate) fn at(&self, kind: TokenKind, text: &str) -> bool {
        let t = self.cur();
        t.kind == kind && (text.is_empty() || t.text == text)
    }

    #[inline]
    pub(crate) fn at_text(&self, text: &str) -> bool {
        let t = self.cur();
        t.text == text
            && t.kind != TokenKind::Eof
            && t.kind != TokenKind::String
            && t.kind != TokenKind::Char
    }

    #[inline]
    pub(crate) fn at_keyword(&self, text: &str) -> bool {
        self.at(TokenKind::Keyword, text)
    }

    #[inline]
    pub(crate) fn at_sym(&self, text: &str) -> bool {
        self.at(TokenKind::Symbol, text)
    }

    #[inline]
    pub(crate) fn advance(&mut self) -> &Lexeme<'a> {
        if self.pos >= self.toks.len() {
            return &self.eof;
        }
        let idx = self.pos;
        self.pos += 1;
        let t = &self.toks[idx];
        match t.kind {
            TokenKind::ProofNote => self.notes.push(t.text.clone().into_owned()),
            TokenKind::Comment
            | TokenKind::DocComment
            | TokenKind::Newline
            | TokenKind::Indent
            | TokenKind::Dedent => {}
            _ => self.prev_line = t.line,
        }
        t
    }

    pub(crate) fn fail(&self, expected: &[&str]) -> SyntaxError {
        let t = self.cur();
        let msg = format!("unexpected {}", describe(t));
        SyntaxError::new_span(msg, t.line, t.column, t.lo, t.hi, self.file, expected)
    }

    pub(crate) fn expect_text(&mut self, text: &str) -> Result<(), SyntaxError> {
        if self.at_text(text) {
            self.advance();
            Ok(())
        } else {
            let quoted = format!("\"{text}\"");
            Err(self.fail(&[quoted.as_str()]))
        }
    }

    pub(crate) fn expect_keyword(&mut self, text: &str) -> Result<(), SyntaxError> {
        if self.at_keyword(text) {
            self.advance();
            Ok(())
        } else {
            let quoted = format!("\"{text}\"");
            Err(self.fail(&[quoted.as_str()]))
        }
    }

    pub(crate) fn skip_trivia(&mut self) {
        while is_trivia(self.cur().kind) {
            self.advance();
        }
    }

    /// Index of the next token that is neither a comment nor a line break.
    pub(crate) fn next_significant(&self) -> usize {
        let mut i = self.pos;
        while i < self.toks.len()
            && (is_trivia(self.toks[i].kind) || self.toks[i].kind == TokenKind::Newline)
        {
            i += 1;
        }
        i
    }

    pub(crate) fn skip_to(&mut self, target: usize) {
        while self.pos < target {
            self.advance();
        }
    }

    /// Reports whether the next significant token continues the current statement
    /// under the layout rule, and if so advances to it.
    pub(crate) fn more(&mut self) -> bool {
        let i = self.next_significant();
        let t = token_at(self.toks, i);
        if matches!(t.kind, TokenKind::Eof | TokenKind::Dedent | TokenKind::Indent) {
            return false;
        }
        if t.line > self.prev_line
            && self.layout > 0
            && (t.column < self.layout || (t.column == self.layout && !continues_at_column(t)))
        {
            return false;
        }
        self.skip_to(i);
        true
    }

    pub(crate) fn skip_to_expr(&mut self) {
        let i = self.next_significant();
        self.skip_to(i);
    }

    pub(crate) fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, SyntaxError>) -> Result<T, SyntaxError> {
        let saved_layout = self.layout;
        let saved_arm = self.in_arm;
        let saved_gt = self.stop_at_gt;
        self.layout = 0;
        self.in_arm = false;
        self.stop_at_gt = false;
        let res = f(self);
        self.layout = saved_layout;
        self.in_arm = saved_arm;
        self.stop_at_gt = saved_gt;
        res
    }

    pub(crate) fn with_layout<T>(
        &mut self,
        col: usize,
        f: impl FnOnce(&mut Self) -> Result<T, SyntaxError>,
    ) -> Result<T, SyntaxError> {
        let saved = self.layout;
        self.layout = col;
        let res = f(self);
        self.layout = saved;
        res
    }

    pub(crate) fn skip_separators(&mut self) {
        loop {
            match self.cur().kind {
                TokenKind::Newline
                | TokenKind::Indent
                | TokenKind::Dedent
                | TokenKind::Comment
                | TokenKind::DocComment
                | TokenKind::ProofNote => {
                    self.advance();
                }
                TokenKind::Symbol if self.cur().text == ";" => {
                    self.advance();
                }
                _ => return,
            }
        }
    }

    pub(crate) fn skip_newlines_only(&mut self) {
        loop {
            match self.cur().kind {
                TokenKind::Newline
                | TokenKind::Comment
                | TokenKind::DocComment
                | TokenKind::ProofNote => {
                    self.advance();
                }
                TokenKind::Symbol if self.cur().text == ";" => {
                    self.advance();
                }
                _ => return,
            }
        }
    }

    pub(crate) fn span_from(&self, mut start: usize) -> Span {
        while start + 1 < self.pos
            && start < self.toks.len()
            && !is_significant(self.toks[start].kind)
        {
            start += 1;
        }
        if start >= self.toks.len() {
            return Span::new(self.file, self.eof.lo as u32, self.eof.hi as u32);
        }
        let mut end = self.pos.saturating_sub(1);
        while end > start && end < self.toks.len() && !is_significant(self.toks[end].kind) {
            end -= 1;
        }
        if end < start || end >= self.toks.len() {
            end = start;
        }
        Span::new(
            self.file,
            self.toks[start].lo as u32,
            self.toks[end].hi as u32,
        )
    }

    pub(crate) fn parse_name(&mut self, expected: &[&str]) -> Result<String, SyntaxError> {
        self.skip_trivia();
        if is_name_token(self.cur()) {
            return Ok(self.advance().text.clone().into_owned());
        }
        if expected.is_empty() {
            Err(self.fail(&["IDENT"]))
        } else {
            Err(self.fail(expected))
        }
    }

    fn skip_to_decl(&mut self, stop_at_dedent: bool) {
        loop {
            match self.cur().kind {
                TokenKind::Newline | TokenKind::Indent | TokenKind::Comment => {
                    self.advance();
                }
                TokenKind::Dedent => {
                    if stop_at_dedent {
                        return;
                    }
                    self.advance();
                }
                TokenKind::Symbol if self.cur().text == ";" => {
                    self.advance();
                }
                _ => return,
            }
        }
    }

    fn parse_file(&mut self, f: &mut File) {
        self.skip_to_decl(false);
        while self.cur().kind != TokenKind::Eof {
            let start_pos = self.pos;
            let start_col = self.cur().column;
            let cur_kind = self.cur().kind;
            let cur_is_at = cur_kind == TokenKind::Symbol && self.cur().text == "@";
            let cur_is_module = cur_kind == TokenKind::Keyword && self.cur().text == "module";

            if f.module.is_empty() && matches!(cur_kind, TokenKind::DocComment | TokenKind::ProofNote)
            {
                self.advance();
            } else if cur_is_at && f.module.is_empty() {
                match self.parse_attribute() {
                    Ok(attr) => f.attributes.push(attr),
                    Err(err) => {
                        self.recover(start_pos, start_col, err);
                        continue;
                    }
                }
            } else if cur_is_module {
                let start_lo = self.cur().lo;
                self.advance();
                match self.parse_name(&["QIDENT"]) {
                    Ok(name) => {
                        f.module = name;
                        if self.at_keyword("where") {
                            self.advance();
                        }
                        let end_hi = self.toks[self.pos - 1].hi;
                        f.module_span = Span::new(self.file, start_lo as u32, end_hi as u32);
                    }
                    Err(err) => {
                        self.recover(start_pos, start_col, err);
                        continue;
                    }
                }
            } else {
                match self.parse_decl() {
                    Ok(d) => f.decls.push(d),
                    Err(err) => {
                        self.recover(start_pos, start_col, err);
                        continue;
                    }
                }
            }
            self.skip_to_decl(false);
        }
    }

    fn recover(&mut self, start_pos: usize, start_col: usize, err: SyntaxError) {
        self.errs.push(err);
        if self.pos < self.toks.len() && self.pos == start_pos {
            self.advance();
        }
        while self.pos < self.toks.len() {
            let t = &self.toks[self.pos];
            if is_significant(t.kind) && t.line > self.prev_line && t.column <= start_col {
                return;
            }
            self.advance();
        }
    }

    fn parse_decl(&mut self) -> Result<Decl, SyntaxError> {
        let start = self.pos;
        let mut d = Decl::empty(DeclKind::Fn);
        let mut attr_line: Option<usize> = None;
        let mut attr_col = 0usize;

        loop {
            match self.cur().kind {
                TokenKind::Newline
                | TokenKind::Indent
                | TokenKind::DocComment
                | TokenKind::ProofNote
                | TokenKind::Comment => {
                    self.advance();
                }
                TokenKind::Symbol if self.cur().text == "@" => {
                    let line = self.cur().line;
                    let col = self.cur().column;
                    if attr_line != Some(line) {
                        attr_line = Some(line);
                        attr_col = col;
                    }
                    let a = self.parse_attribute()?;
                    d.attributes.push(a);
                }
                _ => break,
            }
        }

        let decl_col = if attr_line == Some(self.cur().line) {
            attr_col
        } else {
            self.cur().column
        };

        self.with_layout(decl_col, |p| {
            while p.at_keyword("total") || p.at_keyword("partial") || p.at_keyword("pure") {
                d.modifiers.push(p.advance().text.clone().into_owned());
                p.skip_trivia();
            }
            if !d.modifiers.is_empty() && !p.at_keyword("fn") {
                return Err(p.fail(&["fn", "partial", "pure", "total"]));
            }
            let kind = p.cur().kind;
            if kind != TokenKind::Keyword && kind != TokenKind::Ident {
                return Err(p.fail(&DECL_START));
            }
            match p.cur().text.as_ref() {
                "import" => {
                    d.kind = DeclKind::Import;
                    p.parse_import(&mut d)?;
                }
                "effect" => {
                    d.kind = DeclKind::Effect;
                    p.parse_effect(&mut d)?;
                }
                "handler" => {
                    d.kind = DeclKind::Handler;
                    p.parse_handler(&mut d)?;
                }
                "data" => {
                    d.kind = DeclKind::Data;
                    p.parse_data(&mut d)?;
                }
                "type" => {
                    d.kind = DeclKind::Type;
                    p.parse_type_decl(&mut d)?;
                }
                "fn" => {
                    d.kind = DeclKind::Fn;
                    p.parse_fn(&mut d)?;
                }
                "theorem" => {
                    d.kind = DeclKind::Theorem;
                    p.parse_theorem(&mut d)?;
                }
                "lemma" => {
                    d.kind = DeclKind::Lemma;
                    p.parse_theorem(&mut d)?;
                }
                "protocol" => {
                    d.kind = DeclKind::Protocol;
                    p.parse_protocol(&mut d)?;
                }
                "measure" => {
                    d.kind = DeclKind::Measure;
                    p.parse_measure(&mut d)?;
                }
                "macro" => {
                    d.kind = DeclKind::Macro;
                    p.parse_macro(&mut d)?;
                }
                "instance" => {
                    d.kind = DeclKind::Instance;
                    p.parse_instance(&mut d)?;
                }
                "structure" => {
                    d.kind = DeclKind::Structure;
                    p.parse_field_decl(&mut d)?;
                }
                "class" => {
                    d.kind = DeclKind::Class;
                    p.parse_field_decl(&mut d)?;
                }
                "mutual" => {
                    d.kind = DeclKind::Mutual;
                    p.parse_mutual(&mut d)?;
                }
                _ => return Err(p.fail(&DECL_START)),
            }
            d.span = p.span_from(start);
            Ok(d)
        })
    }

    fn parse_import(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        let path = self.parse_name(&["QIDENT"])?;
        d.path = path.clone();
        d.name = path;
        if self.at_keyword("as") {
            self.advance();
            d.alias = self.parse_name(&[])?;
        }
        if self.at_keyword("hash") {
            self.advance();
            if self.cur().kind != TokenKind::String {
                return Err(self.fail(&["STRING"]));
            }
            d.hash = self.advance().text.clone().into_owned();
        }
        Ok(())
    }

    fn parse_effect(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        while self.at_sym("(") && is_binder_start(self.toks, self.pos) {
            let group = self.parse_binder_group("(")?;
            d.binders.extend(group);
        }
        self.skip_separators();
        if self.at_keyword("where") {
            self.advance();
        }
        self.skip_separators();
        self.expect_text("{")?;
        loop {
            self.skip_newlines_only();
            if self.at_sym("}") || self.at(TokenKind::Eof, "") {
                break;
            }
            let start = self.pos;
            let op_name = self.parse_name(&[])?;
            self.expect_text(":")?;
            let ty = self.parse_type()?;
            d.ops.push(OpDecl {
                name: op_name,
                ty,
                span: self.span_from(start),
            });
            if self.at_sym(";") {
                self.advance();
            }
        }
        self.expect_text("}")
    }

    fn parse_handler(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        while self.at_keyword("multishot") || self.at_keyword("oneshot") {
            d.modifiers.push(self.advance().text.clone().into_owned());
        }
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_binders()?;
        if self.at_sym(":") {
            self.advance();
            d.path = self.parse_name(&["QIDENT"])?;
            if self.at_sym("<") {
                d.type_args = self.parse_angle_args()?;
            }
            while starts_type_arg(self.cur()) {
                let arg = self.parse_type_arg()?;
                d.type_args.push(arg);
            }
        }
        self.skip_separators();
        self.expect_keyword("where")?;
        let brace = self.open_block()?;
        loop {
            self.skip_newlines_only();
            if self.at_sym("}") || self.at(TokenKind::Dedent, "") || self.at(TokenKind::Eof, "") {
                break;
            }
            let start = self.pos;
            if !self.at_keyword("op") {
                return Err(self.fail(&["op"]));
            }
            let col = self.cur().column;
            self.advance();
            let op_name = self.parse_name(&[])?;
            let (pats, body) = self.with_layout(col, |p| {
                let pats = if !p.at_sym("=>") {
                    p.parse_arg_patterns()?
                } else {
                    Vec::new()
                };
                if !p.more() || !p.at_sym("=>") {
                    return Err(p.fail(&["=>"]));
                }
                p.advance();
                let body = p.parse_body()?;
                Ok((pats, body))
            })?;
            d.clauses.push(Clause {
                name: op_name,
                patterns: pats,
                body,
                span: self.span_from(start),
            });
        }
        self.close_block(brace)
    }

    fn parse_data(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_telescope()?;
        if self.more() && self.at_sym(":") {
            self.advance();
            d.result = Some(self.parse_type()?);
        }
        self.skip_separators();
        self.expect_keyword("where")?;
        let brace = self.open_block()?;
        loop {
            self.skip_newlines_only();
            if self.at_sym("}") || self.at(TokenKind::Dedent, "") || self.at(TokenKind::Eof, "") {
                break;
            }
            let start = self.pos;
            let ctor_name = self.parse_name(&[])?;
            self.expect_text(":")?;
            let ty = self.parse_type()?;
            d.ctors.push(CtorDecl {
                name: ctor_name,
                ty,
                span: self.span_from(start),
            });
        }
        self.close_block(brace)
    }

    fn parse_type_decl(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_binders()?;
        self.expect_text("=")?;
        d.result = Some(self.parse_type()?);
        Ok(())
    }

    fn parse_fn(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance(); // fn
        while self.at_keyword("total")
            || self.at_keyword("partial")
            || self.at_keyword("pure")
            || self.at_keyword("linear")
            || self.at_keyword("erased")
            || self.at_keyword("unrestricted")
        {
            d.modifiers.push(self.advance().text.clone().into_owned());
        }
        d.name = self.parse_name(&[])?;
        self.parse_decl_tail(d)
    }

    fn parse_decl_tail(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        if self.at_sym("(") && token_at(self.toks, self.pos + 1).text == ")" {
            self.advance();
            self.advance();
        } else {
            d.binders = self.parse_binders()?;
        }
        if self.more() && (self.at_sym(":") || self.at_sym("->") || self.at_sym("→")) {
            self.advance();
            d.result = Some(self.parse_type()?);
        }
        if self.more() && self.at_sym("!") {
            self.advance();
            d.effect = Some(self.parse_row()?);
        }
        if self.more() && self.at_sym("[") && !is_binder_start(self.toks, self.pos) {
            self.advance();
            let g = self.parse_grade()?;
            self.expect_text("]")?;
            d.grade = Some(g);
        }
        while self.more() && ContractKind::from_keyword(&self.cur().text).is_some() {
            let c = self.parse_contract()?;
            d.contracts.push(c);
            if self.more() && self.at_sym(",") {
                self.advance();
                if !self.more() || ContractKind::from_keyword(&self.cur().text).is_none() {
                    return Err(self.fail(&["contract"]));
                }
            }
        }
        if self.more() && self.at_sym("=") {
            self.advance();
            d.body = Some(self.parse_body()?);
        }
        Ok(())
    }

    fn parse_theorem(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        self.parse_theorem_body(d)
    }

    fn parse_theorem_body(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.parse_theorem_statement(d)?;
        self.more();
        if self.at_sym(":=") || self.at_sym("=") {
            self.advance();
        } else {
            return Err(self.fail(&[":=", "="]));
        }
        d.proof = Some(self.parse_proof()?);
        Ok(())
    }

    fn parse_theorem_statement(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_binders()?;
        self.expect_text(":")?;
        let ty = self.with_layout(LINE_LAYOUT, |p| {
            if p.statement_is_formula() {
                let at = p.cur().span(p.file);
                let f = p.parse_formula()?;
                let f_span = f.span;
                let mut prop = crate::cst::TypeExpr::empty(crate::cst::TypeKind::Name, at);
                prop.name = "Prop".to_owned();
                let mut refine = crate::cst::TypeExpr::empty(crate::cst::TypeKind::Refine, f_span);
                refine.name = "_".to_owned();
                refine.left = Some(Box::new(prop));
                refine.pred = Some(f);
                Ok(refine)
            } else {
                p.parse_type()
            }
        })?;
        d.result = Some(ty);
        Ok(())
    }

    fn parse_class_law(&mut self) -> Result<Decl, SyntaxError> {
        let start = self.pos;
        let mut d = Decl::empty(DeclKind::Theorem);
        while self.at_sym("@") {
            let a = self.parse_attribute()?;
            d.attributes.push(a);
            self.skip_newlines_only();
        }
        if !self.at_keyword("theorem") {
            return Err(self.fail(&["theorem"]));
        }
        self.advance();
        self.parse_theorem_statement(&mut d)?;
        if self.more() && (self.at_sym(":=") || self.at_sym("=")) {
            let t = self.cur();
            return Err(SyntaxError::new_span(
                "a class law has no proof: each instance proves it",
                t.line,
                t.column,
                t.lo,
                t.hi,
                self.file,
                &[],
            ));
        }
        d.span = self.span_from(start);
        Ok(d)
    }

    fn parse_law_proof(&mut self) -> Result<Decl, SyntaxError> {
        let start = self.pos;
        self.advance(); // theorem
        let mut d = Decl::empty(DeclKind::Theorem);
        d.name = self.parse_name(&[])?;
        self.more();
        self.expect_text(":=")?;
        d.proof = Some(self.parse_proof()?);
        d.span = self.span_from(start);
        Ok(d)
    }

    fn statement_is_formula(&self) -> bool {
        let first = self.cur().text.as_ref();
        let mut is_formula = matches!(first, "∀" | "∃" | "¬");
        for t in &self.toks[self.pos..] {
            if matches!(t.kind, TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent)
                || t.text == ":="
            {
                break;
            }
            if matches!(t.text.as_ref(), "->" | "→" | "Π") {
                return false;
            }
            if t.kind == TokenKind::Symbol
                && let Some(prec) = formula_infix_prec(&t.text)
                && prec <= FORM_COMPARE
            {
                is_formula = true;
            }
        }
        is_formula
    }

    fn parse_macro(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_binders()?;
        self.expect_text("=")?;
        d.body = Some(self.parse_body()?);
        Ok(())
    }

    fn parse_measure(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        self.expect_text(":")?;
        d.result = Some(self.parse_type()?);
        Ok(())
    }

    fn parse_protocol(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance();
        d.name = self.parse_name(&[])?;
        self.expect_text("{")?;
        loop {
            self.skip_newlines_only();
            let start = self.pos;
            let role = self.parse_name(&[])?;
            self.expect_text(":")?;
            let sess = self.parse_session_type()?;
            d.fields.push(Field {
                name: role,
                ty: None,
                session: Some(sess),
                span: self.span_from(start),
            });
            if self.at_sym(";") {
                self.advance();
            }
            self.skip_newlines_only();
            if self.at_sym("}") {
                self.advance();
                return Ok(());
            }
        }
    }

    fn open_block(&mut self) -> Result<bool, SyntaxError> {
        self.skip_newlines_only();
        if self.at_sym("{") {
            self.advance();
            return Ok(true);
        }
        if self.at(TokenKind::Indent, "") {
            self.advance();
            return Ok(false);
        }
        Err(self.fail(&["{", "INDENT"]))
    }

    fn close_block(&mut self, brace: bool) -> Result<(), SyntaxError> {
        if brace {
            self.skip_newlines_only();
            return self.expect_text("}");
        }
        if self.at(TokenKind::Dedent, "") {
            self.advance();
        }
        Ok(())
    }

    fn parse_attribute(&mut self) -> Result<Attribute, SyntaxError> {
        let start = self.pos;
        self.expect_text("@")?;
        self.expect_text("[")?;
        let mut args = Vec::new();
        loop {
            self.skip_trivia();
            if self.at_sym("]") {
                break;
            }
            let arg_start = self.pos;
            let name = if self.cur().kind == TokenKind::Keyword {
                self.advance().text.clone().into_owned()
            } else {
                self.parse_name(&[])?
            };
            let mut values = Vec::new();
            let mut value_spans = Vec::new();
            if self.at_sym("(") {
                self.advance();
                loop {
                    self.skip_trivia();
                    if self.at_sym(")") {
                        break;
                    }
                    let t = self.cur();
                    if !is_name_token(t)
                        && t.kind != TokenKind::Int
                        && t.kind != TokenKind::String
                        && t.kind != TokenKind::Keyword
                    {
                        return Err(self.fail(&["attribute value"]));
                    }
                    let v_text = t.text.clone().into_owned();
                    let v_span = t.span(self.file);
                    self.advance();
                    values.push(v_text);
                    value_spans.push(v_span);
                    if self.at_sym(",") {
                        self.advance();
                    }
                }
                self.expect_text(")")?;
            }
            args.push(AttrArg {
                name,
                values,
                value_spans,
                span: self.span_from(arg_start),
            });
            if self.at_sym(",") {
                self.advance();
            }
        }
        self.expect_text("]")?;
        let name = args
            .first()
            .map_or_else(|| "attr".to_owned(), |a| a.name.clone());
        Ok(Attribute {
            name,
            args,
            span: self.span_from(start),
        })
    }

    fn parse_telescope(&mut self) -> Result<Vec<crate::cst::Binder>, SyntaxError> {
        let mut out = Vec::new();
        loop {
            let next_text = token_at(self.toks, self.next_significant()).text.as_ref();
            if (next_text != "(" && next_text != "{") || !self.more() {
                return Ok(out);
            }
            if !is_binder_start(self.toks, self.pos) {
                return Err(self.fail(&["(x : T)", "{x : T}"]));
            }
            let open = self.cur().text.clone();
            let group = self.parse_binder_group(&open)?;
            out.extend(group);
        }
    }

    fn parse_field_decl(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        let is_class = self.advance().text == "class";
        d.name = self.parse_name(&[])?;
        d.binders = self.parse_telescope()?;
        self.skip_separators();
        if is_class && self.at(TokenKind::Ident, "extends") {
            self.advance();
            loop {
                let sup = self.parse_type()?;
                d.extends.push(sup);
                if !self.at_sym(",") {
                    break;
                }
                self.advance();
            }
            self.skip_separators();
        }
        self.expect_keyword("where")?;
        let brace = self.open_block()?;
        loop {
            self.skip_newlines_only();
            if self.at_sym("}") || self.at(TokenKind::Dedent, "") || self.at(TokenKind::Eof, "") {
                break;
            }
            if is_class && (self.at_sym("@") || self.at_keyword("theorem")) {
                let law = self.parse_class_law()?;
                d.where_decls.push(law);
                continue;
            }
            let start = self.pos;
            let col = self.cur().column;
            let field = self.parse_name(&[])?;
            if is_class && !self.at_sym(":") {
                let c = self.parse_method_def(field, col, start)?;
                d.clauses.push(c);
                continue;
            }
            self.expect_text(":")?;
            let ty = self.parse_type()?;
            d.fields.push(Field {
                name: field,
                ty: Some(ty),
                session: None,
                span: self.span_from(start),
            });
        }
        self.close_block(brace)
    }

    fn parse_method_def(
        &mut self,
        method: String,
        col: usize,
        start: usize,
    ) -> Result<Clause, SyntaxError> {
        let (patterns, body) = self.with_layout(col, |p| {
            let mut pats = Vec::new();
            while p.more() && crate::expr::starts_pattern_atom(p.cur()) {
                pats.push(p.parse_pattern_arg()?);
            }
            if !p.more() || !p.at_sym("=") {
                return Err(p.fail(&["\"=\""]));
            }
            p.advance();
            let body = p.parse_body()?;
            Ok((pats, body))
        })?;
        Ok(Clause {
            name: method,
            patterns,
            body,
            span: self.span_from(start),
        })
    }

    fn parse_instance(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance(); // instance
        if is_name_token(self.cur()) {
            d.name = self.advance().text.clone().into_owned();
        }
        d.binders = self.parse_binders()?;
        self.more();
        self.expect_text(":")?;
        d.result = Some(self.parse_type()?);
        self.skip_separators();
        self.expect_keyword("where")?;
        let brace = self.open_block()?;
        loop {
            self.skip_newlines_only();
            if self.at_sym("}") || self.at(TokenKind::Dedent, "") || self.at(TokenKind::Eof, "") {
                break;
            }
            if self.at_keyword("theorem") {
                let proof = self.parse_law_proof()?;
                d.where_decls.push(proof);
                continue;
            }
            let start = self.pos;
            let col = self.cur().column;
            let method = self.parse_name(&[])?;
            let c = self.parse_method_def(method, col, start)?;
            d.clauses.push(c);
        }
        self.close_block(brace)
    }

    fn parse_mutual(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        self.advance(); // mutual
        loop {
            self.skip_to_decl(false);
            let t = self.cur();
            if t.kind == TokenKind::Ident && t.text == "end" {
                let line = t.line;
                let col = t.column;
                let lo = t.lo;
                let hi = t.hi;
                self.advance();
                if d.where_decls.is_empty() {
                    return Err(SyntaxError::new_span(
                        "mutual block declares nothing",
                        line,
                        col,
                        lo,
                        hi,
                        self.file,
                        &DECL_START,
                    ));
                }
                return Ok(());
            }
            if t.kind == TokenKind::Eof {
                return Err(self.fail(&["\"end\""]));
            }
            let inner = self.parse_decl()?;
            d.where_decls.push(inner);
        }
    }

    fn attach_docs(&self, decls: &mut [Decl]) {
        for d in decls.iter_mut() {
            let target_lo = d.span.lo as usize;
            let first = self.toks.partition_point(|t| t.lo < target_lo);
            let mut docs = Vec::new();
            let mut notes = Vec::new();
            for t in self.toks[..first].iter().rev() {
                match t.kind {
                    TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent => {}
                    TokenKind::DocComment => docs.push(t.text.clone().into_owned()),
                    TokenKind::ProofNote => notes.push(t.text.clone().into_owned()),
                    _ => break,
                }
            }
            docs.reverse();
            notes.reverse();
            d.docs = docs;
            d.notes = notes;
            self.attach_docs(&mut d.where_decls);
        }
    }
}

#[inline]
pub(crate) fn is_trivia(k: TokenKind) -> bool {
    matches!(
        k,
        TokenKind::Comment | TokenKind::DocComment | TokenKind::ProofNote
    )
}

#[inline]
pub(crate) fn is_significant(k: TokenKind) -> bool {
    !is_trivia(k) && !matches!(k, TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent)
}

#[inline]
fn continues_at_column(t: &Lexeme<'_>) -> bool {
    t.kind == TokenKind::Keyword && matches!(t.text.as_ref(), "then" | "else" | "in")
}

fn describe(t: &Lexeme<'_>) -> String {
    match t.kind {
        TokenKind::Eof => "end of file".to_owned(),
        TokenKind::Newline => "end of line".to_owned(),
        TokenKind::Indent => "indentation".to_owned(),
        TokenKind::Dedent => "end of block".to_owned(),
        TokenKind::String => format!("string {:?}", t.text),
        _ => format!("token {:?}", t.text),
    }
}
