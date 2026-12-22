//! Parsing of binders, types, effect rows, grades, contracts, proofs, and tactics.

use hi_base::Mult;

use crate::cst::{
    Binder, BinderKind, Contract, ContractKind, EFFECTFUL_ARROW, FlowClause, GradeExpr, GradeKind,
    Label, Proof, ProofKind, Row, RowKind, Tactic, TokenKind, TypeExpr, TypeKind,
};
use crate::errors::SyntaxError;
use crate::lexer::Lexeme;
use crate::parser::{LINE_LAYOUT, Parser, is_trivia};

#[inline]
pub(crate) fn is_mult_text(s: &str) -> bool {
    matches!(s, "0" | "1" | "ω")
}

#[inline]
pub(crate) fn mult_from_text(s: &str) -> Mult {
    match s {
        "0" => Mult::Erased,
        "1" => Mult::Linear,
        _ => Mult::Unrestricted,
    }
}

#[inline]
pub(crate) fn token_at<'a>(toks: &'a [Lexeme<'a>], i: usize) -> &'a Lexeme<'a> {
    toks.get(i).unwrap_or(&Lexeme::EOF)
}

#[inline]
pub(crate) fn is_name_token(t: &Lexeme<'_>) -> bool {
    matches!(t.kind, TokenKind::Ident | TokenKind::QIdent)
}

/// Recognizes `(x : T)`, `{x : T}`, and `[x : T]` binder prefixes;
/// a parenthesized or implicit binder may lead with a multiplicity.
pub(crate) fn is_binder_start(toks: &[Lexeme<'_>], i: usize) -> bool {
    let t = token_at(toks, i);
    match t.text.as_ref() {
        "(" | "{" => {
            if t.text == "{" && is_refinement_brace(toks, i) {
                return false;
            }
            let mut j = i + 1;
            if is_mult_text(&token_at(toks, j).text) {
                j += 1;
            }
            is_name_token(token_at(toks, j)) && token_at(toks, j + 1).text == ":"
        }
        "[" => is_name_token(token_at(toks, i + 1)) && token_at(toks, i + 2).text == ":",
        _ => false,
    }
}

/// Recognizes an anonymous instance binder `[C T…]`.
pub(crate) fn is_anon_instance_start(toks: &[Lexeme<'_>], i: usize) -> bool {
    if token_at(toks, i).text != "[" || !is_name_token(token_at(toks, i + 1)) {
        return false;
    }
    let next = token_at(toks, i + 2).text.as_ref();
    next != ":" && next != ","
}

fn starts_decl_binder(toks: &[Lexeme<'_>], i: usize) -> bool {
    is_binder_start(toks, i) || is_anon_instance_start(toks, i)
}

fn is_refinement_brace(toks: &[Lexeme<'_>], i: usize) -> bool {
    let mut depth = 0usize;
    for t in &toks[(i + 1).min(toks.len())..] {
        match t.text.as_ref() {
            "(" | "[" | "{" | "<" => depth += 1,
            ")" | "]" | "}" | ">" => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            "|" if depth == 0 => return true,
            _ => {}
        }
        if matches!(t.kind, TokenKind::Newline | TokenKind::Dedent) {
            return false;
        }
    }
    false
}

fn is_type_atom_keyword(s: &str) -> bool {
    matches!(
        s,
        "Type"
            | "Prop"
            | "SProp"
            | "cap"
            | "sess"
            | "lens"
            | "Stream"
            | "Array"
            | "effect"
            | "true"
            | "false"
            | "min"
            | "max"
    )
}

pub(crate) fn starts_type_atom(t: &Lexeme<'_>) -> bool {
    match t.kind {
        TokenKind::Ident
        | TokenKind::QIdent
        | TokenKind::Int
        | TokenKind::String
        | TokenKind::Char => true,
        TokenKind::Keyword => is_type_atom_keyword(&t.text),
        _ => false,
    }
}

pub(crate) fn starts_type_arg(t: &Lexeme<'_>) -> bool {
    starts_type_atom(t) || (t.kind == TokenKind::Symbol && t.text == "(")
}

fn arrow_name(token: &str) -> String {
    if token == EFFECTFUL_ARROW {
        EFFECTFUL_ARROW.to_owned()
    } else {
        String::new()
    }
}

impl<'a> Parser<'a> {
    fn at_binder(&mut self) -> bool {
        let next = self.next_significant();
        starts_decl_binder(self.toks, next) && self.more()
    }

    pub(crate) fn parse_binders(&mut self) -> Result<Vec<Binder>, SyntaxError> {
        let mut out = Vec::new();
        while self.at_binder() {
            if is_anon_instance_start(self.toks, self.pos) {
                out.push(self.parse_anon_instance()?);
                continue;
            }
            let open = self.cur().text.clone();
            let group = self.parse_binder_group(&open)?;
            out.extend(group);
        }
        Ok(out)
    }

    fn parse_anon_instance(&mut self) -> Result<Binder, SyntaxError> {
        let start = self.pos;
        self.advance(); // [
        let ty = self.nested(|p| p.parse_type())?;
        self.expect_text("]")?;
        Ok(Binder {
            kind: BinderKind::Instance,
            mult: Mult::Unrestricted,
            mult_given: false,
            name: String::new(),
            ty: Some(ty),
            span: self.span_from(start),
        })
    }

    pub(crate) fn parse_binder_group(&mut self, open: &str) -> Result<Vec<Binder>, SyntaxError> {
        let start = self.pos;
        self.advance();
        let (kind, closer) = match open {
            "{" => (BinderKind::Implicit, "}"),
            "[" => (BinderKind::Instance, "]"),
            _ => (BinderKind::Explicit, ")"),
        };
        let out = self.nested(|p| {
            let mut out = Vec::new();
            loop {
                p.skip_to_expr();
                let (mult, given) = if kind != BinderKind::Instance && is_mult_text(&p.cur().text) {
                    let m = mult_from_text(&p.advance().text);
                    (m, true)
                } else {
                    (Mult::Unrestricted, false)
                };
                let name = p.parse_name(&[])?;
                p.expect_text(":")?;
                let ty = p.parse_type()?;
                out.push(Binder {
                    kind,
                    mult,
                    mult_given: given,
                    name,
                    ty: Some(ty),
                    span: p.span_from(start),
                });
                p.skip_to_expr();
                if !p.at_sym(",") {
                    return Ok(out);
                }
                p.advance();
            }
        })?;
        self.expect_text(closer)?;
        Ok(out)
    }

    pub(crate) fn parse_type_arg(&mut self) -> Result<TypeExpr, SyntaxError> {
        self.parse_type_atom()
    }

    fn starts_mult_type(&self) -> bool {
        let t = self.cur();
        let is_mult = (t.kind == TokenKind::Int && (t.text == "0" || t.text == "1"))
            || (t.kind == TokenKind::Ident && t.text == "ω");
        if !is_mult {
            return false;
        }
        let next = token_at(self.toks, self.pos + 1);
        next.line == t.line
            && (starts_type_arg(next) || (next.kind == TokenKind::Symbol && next.text == "{"))
    }

    pub(crate) fn parse_type(&mut self) -> Result<TypeExpr, SyntaxError> {
        self.parse_type_prec(0)
    }

    fn parse_type_prec(&mut self, min: u8) -> Result<TypeExpr, SyntaxError> {
        self.skip_trivia();
        if self.starts_mult_type() {
            let start = self.pos;
            let mult = mult_from_text(&self.advance().text);
            let inner = self.parse_type_primary()?;
            let mut lhs = TypeExpr::empty(TypeKind::Mult, self.span_from(start));
            lhs.mult = mult;
            lhs.result = Some(Box::new(inner));
            return self.parse_type_infix(start, lhs, min);
        }
        if self.at_sym("∀") {
            return self.parse_forall();
        }
        if is_binder_start(self.toks, self.pos) {
            let start = self.pos;
            let bs = self.parse_binders()?;
            self.skip_trivia();
            if self.at_sym("->") || self.at_sym("→") || self.at_sym("=>") {
                let arrow = arrow_name(&self.advance().text);
                let res = self.parse_type_prec(2)?;
                let mut t = TypeExpr::empty(TypeKind::Arrow, self.span_from(start));
                t.name = arrow;
                t.binders = bs;
                t.result = Some(Box::new(res));
                return Ok(t);
            }
            if self.at_sym("**") {
                self.advance();
                let res = self.parse_type_prec(3)?;
                let mut t = TypeExpr::empty(TypeKind::Sigma, self.span_from(start));
                t.binders = bs;
                t.result = Some(Box::new(res));
                return Ok(t);
            }
            return Err(self.fail(&["->", "=>", "**"]));
        }
        let start = self.pos;
        let lhs = self.parse_type_primary()?;
        self.parse_type_infix(start, lhs, min)
    }

    fn parse_forall(&mut self) -> Result<TypeExpr, SyntaxError> {
        let start = self.pos;
        self.advance(); // ∀
        let mut bs = Vec::new();
        loop {
            self.skip_trivia();
            let at = self.pos;
            if self.at_sym("(") {
                self.advance();
                let name = self.parse_name(&[])?;
                self.expect_text(":")?;
                let ty = self.parse_type()?;
                self.expect_text(")")?;
                bs.push(Binder {
                    kind: BinderKind::Implicit,
                    mult: Mult::Erased,
                    mult_given: true,
                    name,
                    ty: Some(ty),
                    span: self.span_from(at),
                });
                continue;
            }
            if is_name_token(self.cur()) {
                let name = self.advance().text.clone().into_owned();
                let span = self.span_from(at);
                bs.push(Binder {
                    kind: BinderKind::Implicit,
                    mult: Mult::Erased,
                    mult_given: true,
                    name,
                    ty: Some(TypeExpr::empty(TypeKind::Universe, span)),
                    span,
                });
                continue;
            }
            break;
        }
        if bs.is_empty() {
            return Err(self.fail(&["type variable"]));
        }
        self.expect_text(".")?;
        let res = self.parse_type()?;
        let mut out = TypeExpr::empty(TypeKind::Forall, self.span_from(start));
        out.binders = bs;
        out.result = Some(Box::new(res));
        Ok(out)
    }

    fn parse_type_infix(
        &mut self,
        start: usize,
        mut lhs: TypeExpr,
        min: u8,
    ) -> Result<TypeExpr, SyntaxError> {
        loop {
            self.skip_trivia();
            if self.at_sym("+") && min <= 1 {
                self.advance();
                let rhs = self.parse_type_prec(2)?;
                let mut node = TypeExpr::empty(TypeKind::Sum, self.span_from(start));
                node.left = Some(Box::new(lhs));
                node.right = Some(Box::new(rhs));
                lhs = node;
            } else if self.at_sym("-") && min <= 1 {
                self.advance();
                let rhs = self.parse_type_prec(2)?;
                let mut node = TypeExpr::empty(TypeKind::Op, self.span_from(start));
                node.name = "-".to_owned();
                node.left = Some(Box::new(lhs));
                node.right = Some(Box::new(rhs));
                lhs = node;
            } else if (self.at_sym("*") || self.at_sym("/") || self.at_sym("%")) && min <= 6 {
                let op = self.advance().text.clone().into_owned();
                let rhs = self.parse_type_prec(7)?;
                let mut node = TypeExpr::empty(TypeKind::Op, self.span_from(start));
                node.name = op;
                node.left = Some(Box::new(lhs));
                node.right = Some(Box::new(rhs));
                lhs = node;
            } else if (self.at_sym("->") || self.at_sym("→") || self.at_sym("=>")) && min <= 2 {
                let arrow = arrow_name(&self.advance().text);
                let rhs = self.parse_type_prec(2)?;
                let mut node = TypeExpr::empty(TypeKind::Arrow, self.span_from(start));
                node.name = arrow;
                node.left = Some(Box::new(lhs));
                node.result = Some(Box::new(rhs));
                lhs = node;
            } else if self.at_sym("**") && min <= 3 {
                self.advance();
                let rhs = self.parse_type_prec(3)?;
                let mut node = TypeExpr::empty(TypeKind::Sigma, self.span_from(start));
                node.left = Some(Box::new(lhs));
                node.result = Some(Box::new(rhs));
                lhs = node;
            } else if self.at_sym("!") && min <= 4 {
                self.advance();
                let row = self.parse_row()?;
                let mut node = TypeExpr::empty(TypeKind::Computation, self.span_from(start));
                node.left = Some(Box::new(lhs));
                node.row = Some(row);
                lhs = node;
            } else if self.at_sym("[") && min <= 5 && !is_binder_start(self.toks, self.pos) {
                self.advance();
                let grade = self.parse_grade()?;
                self.expect_text("]")?;
                let mut node = TypeExpr::empty(TypeKind::Graded, self.span_from(start));
                node.left = Some(Box::new(lhs));
                node.grade = Some(grade);
                lhs = node;
            } else {
                return Ok(lhs);
            }
        }
    }

    fn parse_type_primary(&mut self) -> Result<TypeExpr, SyntaxError> {
        let start = self.pos;
        let mut base = self.parse_type_atom()?;
        if base.kind != TypeKind::Name {
            return Ok(base);
        }
        let head_col = self.toks[start].column;
        let mut args = Vec::new();
        loop {
            let mut j = self.pos;
            while j < self.toks.len() && is_trivia(self.toks[j].kind) {
                j += 1;
            }
            let next = token_at(self.toks, j);
            let last_line = if self.pos > 0 {
                token_at(self.toks, self.pos - 1).line
            } else {
                next.line
            };
            if !starts_type_arg(next)
                || (self.pos > 0 && next.line != last_line && next.column <= head_col)
            {
                break;
            }
            self.skip_to(j);
            args.push(self.parse_type_atom()?);
        }
        if !args.is_empty() {
            base.args.extend(args);
            base.span = self.span_from(start);
        }
        Ok(base)
    }

    pub(crate) fn parse_type_atom(&mut self) -> Result<TypeExpr, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();

        if kind == TokenKind::Symbol && text == "(" {
            self.advance();
            if self.at_sym(")") {
                self.advance();
                let mut t = TypeExpr::empty(TypeKind::Name, self.span_from(start));
                t.name = "()".to_owned();
                return Ok(t);
            }
            let first = self.parse_type()?;
            self.expect_text(")")?;
            let mut t = TypeExpr::empty(TypeKind::Paren, self.span_from(start));
            t.result = Some(Box::new(first));
            return Ok(t);
        }
        if kind == TokenKind::Symbol && text == "{" {
            self.advance();
            let name = self.parse_name(&[])?;
            self.expect_text(":")?;
            let ty = self.parse_type()?;
            self.expect_text("|")?;
            let pred = self.nested(|p| p.parse_formula())?;
            self.expect_text("}")?;
            let mut t = TypeExpr::empty(TypeKind::Refine, self.span_from(start));
            t.name = name;
            t.left = Some(Box::new(ty));
            t.pred = Some(pred);
            return Ok(t);
        }
        if kind == TokenKind::Int {
            let name = self.advance().text.clone().into_owned();
            let mut t = TypeExpr::empty(TypeKind::Lit, self.span_from(start));
            t.name = name;
            return Ok(t);
        }
        if text == "Type" {
            self.advance();
            let mut u = 0usize;
            if self.cur().kind == TokenKind::Int {
                let raw = self.advance().text.clone();
                u = raw.parse::<usize>().map_err(|_| self.fail(&["universe level"]))?;
            }
            let mut t = TypeExpr::empty(TypeKind::Universe, self.span_from(start));
            t.universe = u;
            return Ok(t);
        }
        if text == "Prop" {
            self.advance();
            return Ok(TypeExpr::empty(TypeKind::Prop, self.span_from(start)));
        }
        if text == "SProp" {
            self.advance();
            return Ok(TypeExpr::empty(TypeKind::SProp, self.span_from(start)));
        }
        if text == "cap" {
            return self.parse_cap_type();
        }
        if text == "sess" {
            self.advance();
            let name = self.parse_name(&["protocol role"])?;
            let mut t = TypeExpr::empty(TypeKind::Sess, self.span_from(start));
            t.name = name;
            return Ok(t);
        }
        if text == "lens" {
            self.advance();
            let left = self.parse_type_primary()?;
            let right = self.parse_type_primary()?;
            let mut t = TypeExpr::empty(TypeKind::Lens, self.span_from(start));
            t.left = Some(Box::new(left));
            t.right = Some(Box::new(right));
            return Ok(t);
        }
        if matches!(
            text,
            "Stream" | "Array" | "Bitemporal" | "Compressed" | "Quantized" | "Persistent"
        ) {
            if token_at(self.toks, self.pos + 1).text == "<" {
                return self.parse_builtin_app(start);
            }
            let name = self.advance().text.clone().into_owned();
            let mut t = TypeExpr::empty(TypeKind::Name, self.span_from(start));
            t.name = name;
            return Ok(t);
        }
        if is_name_token(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            let mut t = TypeExpr::empty(TypeKind::Name, self.span_from(start));
            t.name = name;
            return Ok(t);
        }
        Err(self.fail(&["type"]))
    }

    fn parse_builtin_app(&mut self, start: usize) -> Result<TypeExpr, SyntaxError> {
        let name = self.advance().text.clone().into_owned();
        if name == "Quantized" {
            let (args, pred) = self.parse_quantized_angle_args()?;
            let mut t = TypeExpr::empty(TypeKind::App, self.span_from(start));
            t.name = name;
            t.args = args;
            t.pred = pred;
            return Ok(t);
        }
        let args = self.parse_angle_args()?;
        let mut t = TypeExpr::empty(TypeKind::App, self.span_from(start));
        t.name = name;
        t.args = args;
        Ok(t)
    }

    /// Parses `Quantized<type, INT, IDENT, formula>` (§1.3), parsing the 4th
    /// argument as a refinement formula while keeping the preceding type/int/scheme
    /// arguments in `args`.
    fn parse_quantized_angle_args(
        &mut self,
    ) -> Result<(Vec<TypeExpr>, Option<crate::cst::Formula>), SyntaxError> {
        self.expect_text("<")?;
        let mut args = Vec::new();
        let mut pred = None;
        loop {
            self.skip_trivia();
            if self.at_sym(">") {
                break;
            }
            if args.len() == 3 {
                pred = Some(self.parse_formula_in_angle()?);
                self.skip_trivia();
                break;
            }
            if matches!(self.cur().kind, TokenKind::Int | TokenKind::String) {
                let span = self.cur().span(self.file);
                let name = self.advance().text.clone().into_owned();
                let mut t = TypeExpr::empty(TypeKind::Name, span);
                t.name = name;
                args.push(t);
            } else {
                args.push(self.parse_type()?);
            }
            self.skip_trivia();
            if self.at_sym(",") {
                self.advance();
                continue;
            }
            break;
        }
        self.expect_text(">")?;
        Ok((args, pred))
    }

    pub(crate) fn parse_angle_args(&mut self) -> Result<Vec<TypeExpr>, SyntaxError> {
        self.expect_text("<")?;
        let mut args = Vec::new();
        loop {
            self.skip_trivia();
            if self.at_sym(">") {
                break;
            }
            if matches!(self.cur().kind, TokenKind::Int | TokenKind::String) {
                let span = self.cur().span(self.file);
                let name = self.advance().text.clone().into_owned();
                let mut t = TypeExpr::empty(TypeKind::Name, span);
                t.name = name;
                args.push(t);
            } else {
                args.push(self.parse_type()?);
            }
            if self.at_sym(",") {
                self.advance();
                continue;
            }
            break;
        }
        self.expect_text(">")?;
        Ok(args)
    }

    pub(crate) fn parse_row(&mut self) -> Result<Row, SyntaxError> {
        let start = self.pos;
        if self.at_sym("∅") {
            self.advance();
            return Ok(Row {
                kind: RowKind::Empty,
                name: String::new(),
                tail: String::new(),
                items: Vec::new(),
                span: self.span_from(start),
            });
        }
        if self.at_sym("{") {
            self.advance();
            let mut tail = String::new();
            let mut items = Vec::new();
            loop {
                self.skip_trivia();
                if self.at_sym("}") {
                    break;
                }
                if self.at_sym("|") {
                    self.advance();
                    if let Ok(t) = self.parse_name(&["IDENT"]) {
                        tail = t;
                    }
                    break;
                }
                if !is_name_token(self.cur()) && self.cur().kind != TokenKind::Keyword {
                    return Err(self.fail(&["effect label"]));
                }
                let label_start = self.pos;
                let name = self.advance().text.clone().into_owned();
                let mut label = Label {
                    name,
                    args: Vec::new(),
                    span: self.span_from(label_start),
                };
                if self.at_sym("<") {
                    self.parse_label_args(&mut label)?;
                }
                items.push(label);
                if self.at_sym(",") {
                    self.advance();
                }
            }
            self.expect_text("}")?;
            return Ok(Row {
                kind: RowKind::Set,
                name: String::new(),
                tail,
                items,
                span: self.span_from(start),
            });
        }
        if is_name_token(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            return Ok(Row {
                kind: RowKind::Var,
                name,
                tail: String::new(),
                items: Vec::new(),
                span: self.span_from(start),
            });
        }
        Err(self.fail(&["{", "row variable", "∅"]))
    }

    fn parse_label_args(&mut self, label: &mut Label) -> Result<(), SyntaxError> {
        self.expect_text("<")?;
        loop {
            self.skip_trivia();
            if self.at_sym(">") {
                break;
            }
            label.args.push(self.parse_type()?);
            if self.at_sym(",") {
                self.advance();
                continue;
            }
            break;
        }
        self.expect_text(">")
    }

    pub(crate) fn parse_grade(&mut self) -> Result<GradeExpr, SyntaxError> {
        self.parse_grade_prec(0)
    }

    fn parse_grade_prec(&mut self, min: u8) -> Result<GradeExpr, SyntaxError> {
        let start = self.pos;
        let mut lhs = self.parse_grade_atom()?;
        loop {
            self.skip_trivia();
            let (kind, prec) = match self.cur().text.as_ref() {
                "+" => (GradeKind::Add, 1u8),
                "-" => (GradeKind::Sub, 1u8),
                "*" => (GradeKind::Mul, 2u8),
                _ => return Ok(lhs),
            };
            if prec < min {
                return Ok(lhs);
            }
            self.advance();
            let rhs = self.parse_grade_prec(prec + 1)?;
            let mut g = GradeExpr::empty(kind, self.span_from(start));
            g.args = vec![lhs, rhs];
            lhs = g;
        }
    }

    fn parse_grade_atom(&mut self) -> Result<GradeExpr, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();
        if kind == TokenKind::Int {
            let raw = self.advance().text.clone();
            let v = parse_u64_literal(&raw).ok_or_else(|| self.fail(&["grade literal"]))?;
            let mut g = GradeExpr::empty(GradeKind::Int, self.span_from(start));
            g.value = v;
            return Ok(g);
        }
        if text == "ω" {
            self.advance();
            return Ok(GradeExpr::empty(GradeKind::Inf, self.span_from(start)));
        }
        if text == "⌈" {
            self.advance();
            let e = self.parse_expr()?;
            self.expect_text("⌉")?;
            let mut g = GradeExpr::empty(GradeKind::Ceil, self.span_from(start));
            g.term = Some(Box::new(e));
            return Ok(g);
        }
        if text == "(" {
            self.advance();
            let g = self.parse_grade()?;
            self.expect_text(")")?;
            return Ok(g);
        }
        if (text == "min" || text == "max") && token_at(self.toks, self.pos + 1).text == "(" {
            let gkind = if text == "max" {
                GradeKind::Max
            } else {
                GradeKind::Min
            };
            self.advance();
            self.advance();
            let first = self.parse_grade()?;
            self.expect_text(",")?;
            let second = self.parse_grade()?;
            self.expect_text(")")?;
            let mut g = GradeExpr::empty(gkind, self.span_from(start));
            g.args = vec![first, second];
            return Ok(g);
        }
        if is_name_token(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            let mut g = GradeExpr::empty(GradeKind::Var, self.span_from(start));
            g.name = name;
            return Ok(g);
        }
        Err(self.fail(&["grade"]))
    }

    pub(crate) fn parse_contract(&mut self) -> Result<Contract, SyntaxError> {
        let start = self.pos;
        let kind_name = self.advance().text.clone();
        let kind = ContractKind::from_keyword(&kind_name).unwrap_or(ContractKind::Requires);
        let mut c = Contract::empty(kind, self.span_from(start));

        self.with_layout(LINE_LAYOUT, |p| {
            match kind {
                ContractKind::Requires | ContractKind::Ensures => {
                    c.pred = Some(p.parse_formula()?);
                }
                ContractKind::Decreases | ContractKind::TerminationBy => {
                    c.term = Some(p.parse_expr()?);
                }
                ContractKind::DecreasingBy => {
                    if p.at_keyword("by") {
                        p.advance();
                    }
                    c.tactics = if p.at_sym("{") {
                        p.parse_proof_tactics()?
                    } else {
                        p.parse_tactic_line()?
                    };
                }
                ContractKind::Allocation | ContractKind::Stack => {
                    p.expect_text("≤")?;
                    c.grade = Some(p.parse_grade()?);
                }
                ContractKind::Flow => {
                    p.expect_text("{")?;
                    let clause = p.parse_flow_clause()?;
                    p.skip_trivia();
                    p.expect_text("}")?;
                    c.text = clause.format_text();
                    c.values = vec![
                        clause.source.clone(),
                        clause.source_label.clone(),
                        clause.sink.clone(),
                        clause.sink_label.clone(),
                    ];
                    c.flow = Some(clause);
                }
                ContractKind::ConstantTime => {
                    p.expect_text("(")?;
                    let term = p.nested(|p| {
                        let e = p.parse_expr()?;
                        p.skip_to_expr();
                        Ok(e)
                    })?;
                    c.term = Some(term);
                    p.expect_text(")")?;
                }
                ContractKind::ProofBudget | ContractKind::Solver => {
                    if p.cur().kind == TokenKind::Int
                        || is_name_token(p.cur())
                        || p.cur().kind == TokenKind::Keyword
                    {
                        c.text = p.advance().text.clone().into_owned();
                    } else {
                        return Err(p.fail(&["argument"]));
                    }
                }
                ContractKind::NoRace | ContractKind::NoSyscall | ContractKind::NoAlloc => {}
            }
            c.span = p.span_from(start);
            Ok(c)
        })
    }

    /// Parses a structured §1.2 `flow_clause`:
    /// `IDENT (':' label)? ('⇒' | '=>' | '->' | '→') sink (':' label)?`
    /// where `sink ::= 'result' ('.' (INT | IDENT))* | IDENT ('.' IDENT)?`.
    pub(crate) fn parse_flow_clause(&mut self) -> Result<FlowClause, SyntaxError> {
        self.skip_trivia();
        let start = self.pos;

        let src_start = self.pos;
        let source = self.parse_name(&["flow source"])?;
        let source_span = self.span_from(src_start);

        self.skip_trivia();
        let (source_label, source_label_span) = if self.at_sym(":") {
            self.advance();
            self.skip_trivia();
            let lstart = self.pos;
            let lbl = self.parse_name(&["flow label"])?;
            (lbl, self.span_from(lstart))
        } else {
            (String::new(), hi_base::Span::ZERO)
        };

        self.skip_trivia();
        let arrow_start = self.pos;
        let arrow =
            if self.at_sym("⇒") || self.at_sym("=>") || self.at_sym("->") || self.at_sym("→") {
                let raw = self.advance().text.clone().into_owned();
                if raw == "=>" { "⇒".to_owned() } else { raw }
            } else {
                return Err(self.fail(&["⇒", "->"]));
            };
        let arrow_span = self.span_from(arrow_start);

        self.skip_trivia();
        let sink_start = self.pos;
        let mut sink = self.parse_name(&["flow sink"])?;
        if sink == "result" {
            while self.at_sym(".") {
                self.advance();
                if self.cur().kind == TokenKind::Int || is_name_token(self.cur()) {
                    sink.push('.');
                    sink.push_str(&self.advance().text);
                } else {
                    return Err(self.fail(&["field or tuple index"]));
                }
            }
        } else if self.at_sym(".") {
            self.advance();
            let seg = self.parse_name(&["operation"])?;
            sink.push('.');
            sink.push_str(&seg);
        }
        let sink_span = self.span_from(sink_start);

        self.skip_trivia();
        let (sink_label, sink_label_span) = if self.at_sym(":") {
            self.advance();
            self.skip_trivia();
            let lstart = self.pos;
            let lbl = self.parse_name(&["flow label"])?;
            (lbl, self.span_from(lstart))
        } else {
            (String::new(), hi_base::Span::ZERO)
        };

        Ok(FlowClause {
            source,
            source_span,
            source_label,
            source_label_span,
            arrow,
            arrow_span,
            sink,
            sink_span,
            sink_label,
            sink_label_span,
            span: self.span_from(start),
        })
    }

    pub(crate) fn parse_proof(&mut self) -> Result<Proof, SyntaxError> {
        let start = self.pos;
        if self.at_keyword("by") {
            self.advance();
            let tactics = self.parse_proof_tactics()?;
            return Ok(Proof {
                kind: ProofKind::Tactic,
                tactics,
                term: None,
                span: self.span_from(start),
            });
        }
        let e = self.parse_expr()?;
        Ok(Proof {
            kind: ProofKind::Term,
            tactics: Vec::new(),
            term: Some(e),
            span: self.span_from(start),
        })
    }

    pub(crate) fn parse_proof_tactics(&mut self) -> Result<Vec<Tactic>, SyntaxError> {
        self.expect_text("{")?;
        let mut tactics = Vec::new();
        loop {
            self.skip_separators();
            if self.at_sym("}") || self.at(TokenKind::Dedent, "") || self.at(TokenKind::Eof, "") {
                break;
            }
            tactics.push(self.parse_tactic(false)?);
        }
        self.expect_text("}")?;
        Ok(tactics)
    }

    fn parse_tactic_line(&mut self) -> Result<Vec<Tactic>, SyntaxError> {
        let mut tactics = Vec::new();
        loop {
            tactics.push(self.parse_tactic(true)?);
            if !self.more() || !self.at_sym(";") {
                return Ok(tactics);
            }
            self.advance();
        }
    }

    fn parse_tactic(&mut self, line: bool) -> Result<Tactic, SyntaxError> {
        let start = self.pos;
        let name = self.parse_name(&[])?;
        let mut args = Vec::new();
        let mut terms = Vec::new();
        loop {
            if line {
                if !self.more() {
                    break;
                }
            } else {
                self.skip_trivia();
            }
            if self.at_sym("(") {
                self.advance();
                let e = self.parse_expr()?;
                terms.push(e);
                self.expect_text(")")?;
                continue;
            }
            if !is_name_token(self.cur())
                && self.cur().kind != TokenKind::Int
                && self.cur().kind != TokenKind::String
            {
                break;
            }
            args.push(self.advance().text.clone().into_owned());
        }
        Ok(Tactic {
            name,
            args,
            terms,
            span: self.span_from(start),
        })
    }
}

fn parse_u64_literal(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b") {
        u64::from_str_radix(bin, 2).ok()
    } else {
        s.parse::<u64>().ok()
    }
}
