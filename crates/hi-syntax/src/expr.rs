//! Expression, block, match, record, and pattern parsing (Pratt + layout).

use hi_base::Mult;

use crate::cst::{
    Expr, ExprKind, FieldInit, LitKind, MatchCase, Pattern, PatternKind, TokenKind,
};
use crate::errors::{SyntaxError, line_column};
use crate::lexer::Lexeme;
use crate::parser::{Parser, is_significant};
use crate::types::{is_mult_text, is_name_token, mult_from_text, starts_type_arg, token_at};

/// Binding power of each binary expression operator (§1.4).
#[inline]
pub(crate) fn infix_prec(op: &str) -> Option<u8> {
    match op {
        "=>" => Some(1),
        "->" => Some(2),
        "||" | "|" | "∨" => Some(3),
        "&&" | "^" | "∧" => Some(4),
        "=" | "≡" | "≠" | "≤" | "≥" | "<" | ">" | "∈" | "∉" | "&" => Some(5),
        "+" | "-" | "+%" | "-%" | "++" | "<<" | ">>" => Some(6),
        "*" | "*%" | "/" | "%" => Some(7),
        "**" => Some(8),
        _ => None,
    }
}

/// Binding power of the operand of a prefix operator (`-`, `¬`, `!`, `inl`, `inr`, `pure`).
const PREFIX_OPERAND_PREC: u8 = 8;

impl<'a> Parser<'a> {
    pub(crate) fn parse_expr(&mut self) -> Result<Expr, SyntaxError> {
        self.parse_expr_prec(0)
    }

    fn parse_expr_prec(&mut self, min: u8) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let mut lhs = self.parse_prefix()?;
        loop {
            if !self.more() {
                return Ok(lhs);
            }
            let t = self.cur();
            if t.kind != TokenKind::Symbol || (t.text == "|" && self.in_arm) {
                return Ok(lhs);
            }
            let Some(prec) = infix_prec(&t.text) else {
                return Ok(lhs);
            };
            if prec < min {
                return Ok(lhs);
            }
            let op = self.advance().text.clone().into_owned();
            let rhs = self.parse_expr_prec(prec + 1)?;
            let mut node = Expr::empty(ExprKind::Op, self.span_from(start));
            node.name = op;
            node.fn_expr = Some(Box::new(lhs));
            node.args = vec![rhs];
            lhs = node;
        }
    }

    fn parse_prefix(&mut self) -> Result<Expr, SyntaxError> {
        self.skip_to_expr();
        let start = self.pos;
        let mut e = self.parse_prefix_core()?;
        while self.more() {
            if self.at_keyword("as") {
                self.advance();
                let ty = self.parse_type()?;
                let mut node = Expr::empty(ExprKind::As, self.span_from(start));
                node.value = Some(Box::new(e));
                node.ty = Some(ty);
                e = node;
            } else if self.at_sym("▹") {
                self.advance();
                let ty = self.parse_type()?;
                let mut node = Expr::empty(ExprKind::Cast, self.span_from(start));
                node.value = Some(Box::new(e));
                node.ty = Some(ty);
                e = node;
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_prefix_core(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();
        // `throw` is a contextual keyword so effects may still name an operation `throw`.
        if kind != TokenKind::Keyword
            && kind != TokenKind::Symbol
            && !(kind == TokenKind::Ident && text == "throw")
        {
            return self.parse_app();
        }
        match text {
            "-" | "¬" | "!" => {
                let op = self.advance().text.clone().into_owned();
                let inner = self.parse_expr_prec(PREFIX_OPERAND_PREC)?;
                let mut e = Expr::empty(ExprKind::Unary, self.span_from(start));
                e.name = op;
                e.value = Some(Box::new(inner));
                Ok(e)
            }
            "let" | "let0" | "let1" => self.parse_let(false),
            "if" => {
                self.advance();
                let cond = self.parse_expr()?;
                if !self.more() || !self.at_keyword("then") {
                    return Err(self.fail(&["\"then\""]));
                }
                self.advance();
                let then_b = self.parse_body()?;
                if !self.more() || !self.at_keyword("else") {
                    return Err(self.fail(&["\"else\""]));
                }
                self.advance();
                let else_b = self.parse_body()?;
                let mut e = Expr::empty(ExprKind::If, self.span_from(start));
                e.value = Some(Box::new(cond));
                e.then_branch = Some(Box::new(then_b));
                e.else_branch = Some(Box::new(else_b));
                Ok(e)
            }
            "match" => self.parse_match(),
            "fn" | "λ" => {
                self.advance();
                let bs = if self.at_sym("(") && token_at(self.toks, self.pos + 1).text == ")" {
                    self.advance();
                    self.advance();
                    Vec::new()
                } else {
                    self.parse_binders()?
                };
                if !self.more() || !(self.at_sym("=>") || self.at_sym("->") || self.at_sym("→")) {
                    return Err(self.fail(&["\"=>\""]));
                }
                self.advance();
                let body = self.parse_body()?;
                let mut e = Expr::empty(ExprKind::Lambda, self.span_from(start));
                e.binders = bs;
                e.body = Some(Box::new(body));
                Ok(e)
            }
            "by" => {
                self.advance();
                let tactics = self.parse_proof_tactics()?;
                let mut e = Expr::empty(ExprKind::By, self.span_from(start));
                e.tactics = tactics;
                Ok(e)
            }
            "atomic" | "comptime" | "quote" => {
                let ekind = match text {
                    "comptime" => ExprKind::Comptime,
                    "quote" => ExprKind::Quote,
                    _ => ExprKind::Atomic,
                };
                self.advance();
                if !self.at_sym("{") {
                    return Err(self.fail(&["\"{\""]));
                }
                let inner = self.parse_brace_block()?;
                let mut e = Expr::empty(ekind, self.span_from(start));
                e.body = Some(Box::new(inner));
                Ok(e)
            }
            "unquote" => {
                self.advance();
                let inner = self.parse_atom()?;
                let mut e = Expr::empty(ExprKind::Unquote, self.span_from(start));
                e.body = Some(Box::new(inner));
                Ok(e)
            }
            "throw" | "drop" | "tick" | "synchronous" => {
                let ekind = match text {
                    "drop" => ExprKind::Drop,
                    "tick" => ExprKind::Tick,
                    "synchronous" => ExprKind::Synchronous,
                    _ => ExprKind::Throw,
                };
                self.advance();
                let inner = self.parse_expr()?;
                let mut e = Expr::empty(ekind, self.span_from(start));
                e.body = Some(Box::new(inner));
                Ok(e)
            }
            "handle" => {
                self.advance();
                let handler = self.parse_expr()?;
                if !self.more() || !self.at_keyword("with") {
                    return Err(self.fail(&["\"with\""]));
                }
                self.advance();
                let body = self.parse_body()?;
                let mut e = Expr::empty(ExprKind::Handle, self.span_from(start));
                e.value = Some(Box::new(handler));
                e.body = Some(Box::new(body));
                Ok(e)
            }
            "perform" => {
                self.advance();
                let mut name = self.parse_name(&[])?;
                if self.at_sym(".") {
                    self.advance();
                    let op = self.parse_name(&[])?;
                    name.push('.');
                    name.push_str(&op);
                }
                let args = if self.at_sym("(") {
                    self.parse_paren_args()?
                } else {
                    Vec::new()
                };
                let mut e = Expr::empty(ExprKind::Perform, self.span_from(start));
                e.name = name;
                e.args = args;
                Ok(e)
            }
            "resume" => {
                self.advance();
                let name = self.parse_name(&[])?;
                let value = self.parse_expr()?;
                let mut params = Vec::new();
                if self.more() && self.at_keyword("with") {
                    self.advance();
                    loop {
                        params.push(self.parse_expr()?);
                        if !self.more() || !self.at_sym(",") {
                            break;
                        }
                        self.advance();
                    }
                }
                let mut e = Expr::empty(ExprKind::Resume, self.span_from(start));
                e.name = name;
                e.value = Some(Box::new(value));
                e.args = params;
                Ok(e)
            }
            "revise" | "revoke" | "consume" => {
                let ekind = match text {
                    "revoke" => ExprKind::Revoke,
                    "revise" => ExprKind::Revise,
                    _ => ExprKind::Consume,
                };
                self.advance();
                self.expect_text("(")?;
                let vstart = self.pos;
                let name = self.parse_name(&["variable"])?;
                let mut var_expr = Expr::empty(ExprKind::Ident, self.span_from(vstart));
                var_expr.name = name;
                let ty = if ekind == ExprKind::Revise {
                    self.expect_text(",")?;
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect_text(")")?;
                let mut out = Expr::empty(ekind, self.span_from(start));
                out.args = vec![var_expr];
                out.ty = ty;
                Ok(out)
            }
            "borrow" => {
                self.advance();
                let name = self.parse_name(&[])?;
                self.expect_keyword("in")?;
                if !self.at_sym("{") {
                    return Err(self.fail(&["\"{\""]));
                }
                let body = self.parse_brace_block()?;
                let mut e = Expr::empty(ExprKind::Borrow, self.span_from(start));
                e.name = name;
                e.body = Some(Box::new(body));
                Ok(e)
            }
            "region" => {
                self.advance();
                let name = self.parse_name(&[])?;
                self.expect_keyword("where")?;
                let body = self.parse_region_body()?;
                let mut e = Expr::empty(ExprKind::Region, self.span_from(start));
                e.name = name;
                e.body = Some(Box::new(body));
                Ok(e)
            }
            "inl" | "inr" | "pure" => {
                let ekind = match text {
                    "inr" => ExprKind::Inr,
                    "pure" => ExprKind::Pure,
                    _ => ExprKind::Inl,
                };
                self.advance();
                let value = self.parse_expr_prec(PREFIX_OPERAND_PREC)?;
                let mut e = Expr::empty(ekind, self.span_from(start));
                e.value = Some(Box::new(value));
                Ok(e)
            }
            "assume" => {
                self.advance();
                let f = self.parse_formula()?;
                let mut e = Expr::empty(ExprKind::Assume, self.span_from(start));
                e.pred = Some(f);
                Ok(e)
            }
            _ => self.parse_app(),
        }
    }

    fn parse_region_body(&mut self) -> Result<Expr, SyntaxError> {
        let i = self.next_significant();
        if token_at(self.toks, i).kind != TokenKind::Indent {
            return self.parse_body();
        }
        self.skip_to(i + 1);
        let col = self.cur().column;
        let body = self.parse_block(col)?;
        let j = self.next_significant();
        if token_at(self.toks, j).kind == TokenKind::Dedent {
            self.skip_to(j + 1);
        }
        Ok(body)
    }

    fn parse_let(&mut self, stmt: bool) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let kw = self.advance().text.clone();
        let mut mult = match kw.as_ref() {
            "let0" => Mult::Erased,
            "let1" => Mult::Linear,
            _ => Mult::Unrestricted,
        };
        if is_mult_text(&self.cur().text) && is_name_token(token_at(self.toks, self.pos + 1)) {
            mult = mult_from_text(&self.advance().text);
        }
        let name = self.parse_name(&[])?;
        if self.at_sym("←") {
            if !stmt {
                return Err(self.fail(&["\"=\""]));
            }
            self.advance();
            let value = self.parse_body()?;
            let mut e = Expr::empty(ExprKind::Bind, self.span_from(start));
            e.name = name;
            e.mult = mult;
            e.value = Some(Box::new(value));
            return Ok(e);
        }
        if !self.at_sym("=") {
            if stmt {
                return Err(self.fail(&["\"=\"", "\"←\""]));
            }
            return Err(self.fail(&["\"=\""]));
        }
        self.advance();
        let value = self.parse_body()?;
        let i = self.next_significant();
        let body = if token_at(self.toks, i).kind == TokenKind::Keyword
            && token_at(self.toks, i).text == "in"
        {
            self.skip_to(i + 1);
            Some(Box::new(self.parse_body()?))
        } else if !stmt {
            return Err(self.fail(&["\"in\""]));
        } else {
            None
        };
        let mut e = Expr::empty(ExprKind::Let, self.span_from(start));
        e.name = name;
        e.mult = mult;
        e.value = Some(Box::new(value));
        e.body = body;
        Ok(e)
    }

    pub(crate) fn parse_body(&mut self) -> Result<Expr, SyntaxError> {
        let i = self.next_significant();
        let t = token_at(self.toks, i);
        let new_line = t.line > self.prev_line;
        let t_kind = t.kind;
        let t_col = t.column;
        let is_let = t_kind == TokenKind::Keyword && matches!(t.text.as_ref(), "let" | "let0" | "let1");
        self.skip_to(i);
        if matches!(t_kind, TokenKind::Eof | TokenKind::Dedent | TokenKind::Indent)
            || (new_line && t_col < self.layout)
        {
            return Err(self.fail(&["expression"]));
        }
        if new_line || is_let {
            return self.parse_block(t_col);
        }
        self.parse_expr()
    }

    fn parse_block(&mut self, col: usize) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let mut stmts = self.with_layout(col, |p| {
            let mut stmts = Vec::new();
            loop {
                stmts.push(p.parse_stmt()?);
                let i = p.next_significant();
                let t = token_at(p.toks, i);
                if t.kind == TokenKind::Symbol
                    && t.text == ";"
                    && (t.line == p.prev_line || t.column >= col)
                {
                    p.skip_to(i);
                    p.advance();
                    let j = p.next_significant();
                    let u = token_at(p.toks, j);
                    if !starts_statement(u) || (u.line > p.prev_line && u.column != col) {
                        return Ok(stmts);
                    }
                    p.skip_to(j);
                    continue;
                }
                if !is_significant(t.kind)
                    || t.kind == TokenKind::Eof
                    || t.line == p.prev_line
                    || t.column != col
                {
                    return Ok(stmts);
                }
                p.skip_to(i);
            }
        })?;
        if let Some(last) = stmts.last()
            && (last.kind == ExprKind::Bind
                || (last.kind == ExprKind::Let && last.body.is_none()))
        {
            let lo = last.span.lo as usize;
            let hi = last.span.hi as usize;
            let (line, column) = line_column(self.src, lo);
            return Err(SyntaxError::new_span(
                "a block must end with an expression",
                line,
                column,
                lo,
                hi,
                self.file,
                &["expression"],
            ));
        }
        if stmts.len() == 1 {
            return Ok(stmts.pop().unwrap());
        }
        let mut e = Expr::empty(ExprKind::Block, self.span_from(start));
        e.args = stmts;
        Ok(e)
    }

    fn parse_stmt(&mut self) -> Result<Expr, SyntaxError> {
        self.skip_to_expr();
        let t = self.cur();
        if t.kind == TokenKind::Keyword && matches!(t.text.as_ref(), "let" | "let0" | "let1") {
            return self.parse_let(true);
        }
        self.parse_expr()
    }

    fn parse_brace_block(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        self.advance(); // {
        let mut body = self.nested(|p| {
            p.skip_to_expr();
            let col = p.cur().column;
            let b = p.parse_block(col)?;
            p.skip_to_expr();
            p.expect_text("}")?;
            Ok(b)
        })?;
        if body.kind == ExprKind::Block {
            body.span = self.span_from(start);
        }
        Ok(body)
    }

    fn parse_match(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        self.advance(); // match
        let saved_arm = self.in_arm;
        self.in_arm = true;
        let scrut_res = self.parse_expr();
        self.in_arm = saved_arm;
        let scrut = scrut_res?;

        if !self.more() || !self.at_keyword("with") {
            return Err(self.fail(&["\"with\""]));
        }
        self.advance();

        let i = self.next_significant();
        let t = token_at(self.toks, i);
        if t.kind != TokenKind::Symbol
            || t.text != "|"
            || (t.line > self.prev_line && t.column < self.layout)
        {
            return Err(self.fail(&["\"|\""]));
        }
        let aligned = t.line > self.prev_line;
        let arm_layout = if aligned { t.column } else { self.layout };
        self.skip_to(i);

        let mut cases = Vec::new();
        loop {
            let arm_start = self.pos;
            self.advance(); // |
            self.in_arm = true;
            let arm_res = self.with_layout(arm_layout, |p| {
                let patterns = p.parse_pattern_list()?;
                if !p.more() || !p.at_sym("=>") {
                    return Err(p.fail(&["\"=>\""]));
                }
                p.advance();
                let body = p.parse_body()?;
                Ok((patterns, body))
            });
            self.in_arm = saved_arm;
            let (patterns, body) = arm_res?;
            cases.push(MatchCase {
                patterns,
                body,
                span: self.span_from(arm_start),
            });

            let i = self.next_significant();
            let t = token_at(self.toks, i);
            if t.kind != TokenKind::Symbol || t.text != "|" {
                break;
            }
            if t.line > self.prev_line {
                if aligned && t.column > arm_layout {
                    return Err(SyntaxError::new_span(
                        "match arm is not aligned with the first arm",
                        t.line,
                        t.column,
                        t.lo,
                        t.hi,
                        self.file,
                        &[],
                    ));
                }
                if (aligned && t.column < arm_layout)
                    || (!aligned && self.layout > 0 && t.column <= self.layout)
                {
                    break;
                }
            }
            self.skip_to(i);
        }

        let mut e = Expr::empty(ExprKind::Match, self.span_from(start));
        e.scrut = Some(Box::new(scrut));
        e.cases = cases;
        Ok(e)
    }

    fn parse_app(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let first = self.parse_atom()?;
        let mut args = Vec::new();
        while self.more() && (starts_expr_atom(self.cur()) || self.at_type_arg()) {
            if self.at_type_arg() {
                let at = self.pos;
                self.advance(); // @
                let ty = self.parse_type_atom()?;
                let mut targ = Expr::empty(ExprKind::TypeArg, self.span_from(at));
                targ.ty = Some(ty);
                args.push(targ);
                continue;
            }
            args.push(self.parse_atom()?);
        }
        if args.is_empty() {
            return Ok(first);
        }
        let mut e = Expr::empty(ExprKind::App, self.span_from(start));
        e.fn_expr = Some(Box::new(first));
        e.args = args;
        Ok(e)
    }

    fn at_type_arg(&self) -> bool {
        let t = self.cur();
        if t.kind != TokenKind::Symbol || t.text != "@" {
            return false;
        }
        let next = token_at(self.toks, self.pos + 1);
        next.line == t.line && next.column == t.column + 1 && starts_type_arg(next)
    }

    fn parse_paren_args(&mut self) -> Result<Vec<Expr>, SyntaxError> {
        self.advance(); // (
        self.nested(|p| {
            let mut args = Vec::new();
            loop {
                p.skip_to_expr();
                if p.at_sym(")") {
                    break;
                }
                args.push(p.parse_expr()?);
                p.skip_to_expr();
                if !p.at_sym(",") {
                    break;
                }
                p.advance();
            }
            p.expect_text(")")?;
            Ok(args)
        })
    }

    fn parse_atom(&mut self) -> Result<Expr, SyntaxError> {
        self.skip_to_expr();
        let start = self.pos;
        let mut e = self.parse_atom_core()?;
        while self.at_sym(".") && self.cur().line == self.prev_line {
            self.advance();
            let t = self.cur();
            let name = if t.kind == TokenKind::Int || is_name_token(t) {
                self.advance().text.clone().into_owned()
            } else {
                return Err(self.fail(&["field name", "INT"]));
            };
            let mut node = Expr::empty(ExprKind::Field, self.span_from(start));
            node.value = Some(Box::new(e));
            node.name = name;
            e = node;
        }
        Ok(e)
    }

    fn parse_atom_core(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();

        if is_name_token(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            let mut e = Expr::empty(ExprKind::Ident, self.span_from(start));
            e.name = name;
            return Ok(e);
        }
        match kind {
            TokenKind::Int => {
                let text = self.advance().text.clone().into_owned();
                let mut e = Expr::empty(ExprKind::Lit, self.span_from(start));
                e.lit = LitKind::Int;
                e.text = text;
                return Ok(e);
            }
            TokenKind::Float => {
                let text = self.advance().text.clone().into_owned();
                let mut e = Expr::empty(ExprKind::Lit, self.span_from(start));
                e.lit = LitKind::Float;
                e.text = text;
                return Ok(e);
            }
            TokenKind::String => {
                let text = self.advance().text.clone().into_owned();
                let mut e = Expr::empty(ExprKind::Lit, self.span_from(start));
                e.lit = LitKind::String;
                e.text = text;
                return Ok(e);
            }
            TokenKind::Char => {
                let text = self.advance().text.clone().into_owned();
                let mut e = Expr::empty(ExprKind::Lit, self.span_from(start));
                e.lit = LitKind::Char;
                e.text = text;
                return Ok(e);
            }
            TokenKind::Keyword if text == "true" || text == "false" => {
                let text = self.advance().text.clone().into_owned();
                let mut e = Expr::empty(ExprKind::Lit, self.span_from(start));
                e.lit = LitKind::Bool;
                e.text = text;
                return Ok(e);
            }
            TokenKind::Keyword if text == "refl" => {
                self.advance();
                return Ok(Expr::empty(ExprKind::Refl, self.span_from(start)));
            }
            TokenKind::Keyword if matches!(text, "Type" | "Prop" | "SProp") => {
                let sort = self.parse_type_atom()?;
                let mut e = Expr::empty(ExprKind::Type, self.span_from(start));
                e.ty = Some(sort);
                return Ok(e);
            }
            TokenKind::Symbol if text == "{" => {
                let i = self.pos + 1;
                if is_name_token(token_at(self.toks, i))
                    && token_at(self.toks, i + 1).text == ":="
                {
                    return self.parse_record();
                }
                return self.parse_brace_block();
            }
            TokenKind::Symbol if text == "(" => {
                self.advance();
                return self.nested(|p| {
                    p.skip_to_expr();
                    if p.at_sym(")") {
                        p.advance();
                        let mut e = Expr::empty(ExprKind::Lit, p.span_from(start));
                        e.lit = LitKind::Int;
                        e.name = "()".to_owned();
                        e.text = "()".to_owned();
                        return Ok(e);
                    }
                    let first = p.parse_body()?;
                    p.skip_to_expr();
                    if !p.at_sym(",") {
                        p.expect_text(")")?;
                        return Ok(first);
                    }
                    let mut args = vec![first];
                    while p.at_sym(",") {
                        p.advance();
                        args.push(p.parse_expr()?);
                        p.skip_to_expr();
                    }
                    p.expect_text(")")?;
                    let mut e = Expr::empty(ExprKind::Tuple, p.span_from(start));
                    e.args = args;
                    Ok(e)
                });
            }
            _ => {}
        }
        Err(self.fail(&["expression"]))
    }

    fn parse_pattern_list(&mut self) -> Result<Vec<Pattern>, SyntaxError> {
        let mut pats = Vec::new();
        self.skip_trivia();
        loop {
            pats.push(self.parse_pattern()?);
            if !self.more() || !starts_pattern_atom(self.cur()) {
                return Ok(pats);
            }
        }
    }

    pub(crate) fn parse_arg_patterns(&mut self) -> Result<Vec<Pattern>, SyntaxError> {
        let mut pats = Vec::new();
        self.skip_trivia();
        loop {
            pats.push(self.parse_pattern_arg()?);
            if !self.more() || !starts_pattern_atom(self.cur()) {
                return Ok(pats);
            }
        }
    }

    pub(crate) fn parse_pattern_arg(&mut self) -> Result<Pattern, SyntaxError> {
        if is_name_token(self.cur()) {
            let start = self.pos;
            let name = self.advance().text.clone().into_owned();
            return Ok(Pattern {
                kind: PatternKind::Ident,
                name,
                lit: LitKind::Int,
                args: Vec::new(),
                span: self.span_from(start),
            });
        }
        self.parse_pattern()
    }

    fn parse_pattern(&mut self) -> Result<Pattern, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();

        if kind == TokenKind::Symbol && text == "_" {
            self.advance();
            return Ok(Pattern {
                kind: PatternKind::Wildcard,
                name: "_".to_owned(),
                lit: LitKind::Int,
                args: Vec::new(),
                span: self.span_from(start),
            });
        }
        if kind == TokenKind::Symbol
            && text == "-"
            && token_at(self.toks, self.pos + 1).kind == TokenKind::Int
        {
            self.advance();
            let n = self.advance().text.clone();
            return Ok(Pattern {
                kind: PatternKind::Literal,
                name: format!("-{n}"),
                lit: LitKind::Int,
                args: Vec::new(),
                span: self.span_from(start),
            });
        }
        if kind == TokenKind::Symbol && text == "(" {
            self.advance();
            return self.nested(|p| {
                p.skip_to_expr();
                if p.at_sym(")") {
                    p.advance();
                    return Ok(Pattern {
                        kind: PatternKind::Literal,
                        name: "()".to_owned(),
                        lit: LitKind::Int,
                        args: Vec::new(),
                        span: p.span_from(start),
                    });
                }
                let first = p.parse_pattern()?;
                p.skip_to_expr();
                if !p.at_sym(",") {
                    p.expect_text(")")?;
                    return Ok(first);
                }
                let mut pats = vec![first];
                while p.at_sym(",") {
                    p.advance();
                    p.skip_to_expr();
                    pats.push(p.parse_pattern()?);
                    p.skip_to_expr();
                }
                p.expect_text(")")?;
                Ok(Pattern {
                    kind: PatternKind::Tuple,
                    name: String::new(),
                    lit: LitKind::Int,
                    args: pats,
                    span: p.span_from(start),
                })
            });
        }
        if kind == TokenKind::Keyword && (text == "inl" || text == "inr") {
            let pkind = if text == "inr" {
                PatternKind::Inr
            } else {
                PatternKind::Inl
            };
            let name = self.advance().text.clone().into_owned();
            if !self.more() {
                return Err(self.fail(&["pattern"]));
            }
            let inner = self.parse_pattern_arg()?;
            return Ok(Pattern {
                kind: pkind,
                name,
                lit: LitKind::Int,
                args: vec![inner],
                span: self.span_from(start),
            });
        }
        if let Some(lit) = literal_kind(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            return Ok(Pattern {
                kind: PatternKind::Literal,
                name,
                lit,
                args: Vec::new(),
                span: self.span_from(start),
            });
        }
        if !is_name_token(self.cur()) {
            return Err(self.fail(&["pattern"]));
        }
        let name = self.advance().text.clone().into_owned();
        let mut pat = Pattern {
            kind: PatternKind::Ident,
            name,
            lit: LitKind::Int,
            args: Vec::new(),
            span: self.span_from(start),
        };
        while self.more() && starts_pattern_atom(self.cur()) {
            pat.args.push(self.parse_pattern_arg()?);
        }
        if !pat.args.is_empty() {
            pat.kind = PatternKind::Ctor;
            pat.span = self.span_from(start);
        }
        Ok(pat)
    }

    fn parse_record(&mut self) -> Result<Expr, SyntaxError> {
        let start = self.pos;
        self.advance(); // {
        let inits = self.nested(|p| {
            let mut inits = Vec::new();
            loop {
                p.skip_to_expr();
                let field_start = p.pos;
                let name = p.parse_name(&["field name"])?;
                p.expect_text(":=")?;
                let value = p.parse_body()?;
                inits.push(FieldInit {
                    name,
                    value,
                    span: p.span_from(field_start),
                });
                p.skip_to_expr();
                if !p.at_sym(",") {
                    p.expect_text("}")?;
                    return Ok(inits);
                }
                p.advance();
            }
        })?;
        let mut e = Expr::empty(ExprKind::Record, self.span_from(start));
        e.inits = inits;
        Ok(e)
    }
}

fn starts_statement(t: &Lexeme<'_>) -> bool {
    match t.kind {
        TokenKind::Eof | TokenKind::Dedent | TokenKind::Indent => false,
        TokenKind::Symbol => !matches!(t.text.as_ref(), ")" | "]" | "}" | ";" | "," | "|"),
        _ => true,
    }
}

fn starts_expr_atom(t: &Lexeme<'_>) -> bool {
    match t.kind {
        TokenKind::Ident
        | TokenKind::QIdent
        | TokenKind::Int
        | TokenKind::Float
        | TokenKind::String
        | TokenKind::Char => true,
        TokenKind::Symbol => matches!(t.text.as_ref(), "(" | "{"),
        TokenKind::Keyword => matches!(
            t.text.as_ref(),
            "true" | "false" | "refl" | "Type" | "Prop" | "SProp"
        ),
        _ => false,
    }
}

pub(crate) fn starts_pattern_atom(t: &Lexeme<'_>) -> bool {
    match t.kind {
        TokenKind::Ident
        | TokenKind::QIdent
        | TokenKind::Int
        | TokenKind::Float
        | TokenKind::String
        | TokenKind::Char => true,
        TokenKind::Symbol => matches!(t.text.as_ref(), "(" | "_" | "-"),
        TokenKind::Keyword => matches!(t.text.as_ref(), "inl" | "inr" | "true" | "false"),
        _ => false,
    }
}

fn literal_kind(t: &Lexeme<'_>) -> Option<LitKind> {
    match t.kind {
        TokenKind::Int => Some(LitKind::Int),
        TokenKind::Float => Some(LitKind::Float),
        TokenKind::String => Some(LitKind::String),
        TokenKind::Char => Some(LitKind::Char),
        TokenKind::Keyword if t.text == "true" || t.text == "false" => Some(LitKind::Bool),
        _ => None,
    }
}
