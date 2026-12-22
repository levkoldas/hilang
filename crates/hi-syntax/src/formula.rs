//! Refinement logic formula parser and canonical formatter.

use std::fmt;

use crate::cst::{Formula, FormulaKind, TokenKind};
use crate::errors::SyntaxError;
use crate::formatter::{format_type, quote_char, quote_string};
use crate::lexer::Lexeme;
use crate::parser::Parser;
use crate::types::{is_name_token, token_at};

pub(crate) const FORM_IMPLIES: u8 = 1;
pub(crate) const FORM_OR: u8 = 2;
pub(crate) const FORM_AND: u8 = 3;
pub(crate) const FORM_NOT: u8 = 4;
pub(crate) const FORM_COMPARE: u8 = 5;
pub(crate) const FORM_ADD: u8 = 6;
pub(crate) const FORM_MUL: u8 = 7;
pub(crate) const FORM_NEG: u8 = 8;
pub(crate) const FORM_APP: u8 = 9;
pub(crate) const FORM_ATOM: u8 = 10;

#[inline]
pub(crate) fn formula_infix_prec(op: &str) -> Option<u8> {
    match op {
        "⇒" | "=>" => Some(FORM_IMPLIES),
        "∨" | "||" => Some(FORM_OR),
        "∧" | "&&" => Some(FORM_AND),
        "=" | "≠" | "<" | "≤" | ">" | "≥" | "≡" | "∈" | "∉" => Some(FORM_COMPARE),
        "+" | "-" | "+%" | "-%" => Some(FORM_ADD),
        "*" | "/" | "%" | "*%" => Some(FORM_MUL),
        _ => None,
    }
}

#[inline]
fn canonical_op(op: &str) -> &str {
    match op {
        "=>" => "⇒",
        "||" => "∨",
        "&&" => "∧",
        "!" => "¬",
        _ => op,
    }
}

/// Reports whether `op` is a comparison operator of the refinement logic.
#[inline]
pub fn is_comparison(op: &str) -> bool {
    formula_infix_prec(op) == Some(FORM_COMPARE)
}

/// Reports whether `op` is a canonical propositional connective.
#[inline]
pub fn is_connective(op: &str) -> bool {
    matches!(op, "⇒" | "∨" | "∧" | "¬")
}

impl Formula {
    fn prec(&self) -> u8 {
        match self.kind {
            FormulaKind::Quant => 0,
            FormulaKind::Binary => formula_infix_prec(&self.op).unwrap_or(0),
            FormulaKind::Unary => {
                if self.op == "¬" {
                    FORM_NOT
                } else {
                    FORM_NEG
                }
            }
            FormulaKind::App => FORM_APP,
            _ => FORM_ATOM,
        }
    }

    fn write_to(&self, out: &mut String, min: u8) {
        let paren = self.prec() < min;
        if paren {
            out.push('(');
        }
        match self.kind {
            FormulaKind::Var | FormulaKind::Int | FormulaKind::Float | FormulaKind::Bool => {
                out.push_str(&self.name);
            }
            FormulaKind::String => out.push_str(&quote_string(&self.name)),
            FormulaKind::Char => out.push_str(&quote_char(&self.name)),
            FormulaKind::App => {
                out.push_str(&self.name);
                out.push('(');
                for (i, a) in self.args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    a.write_to(out, 0);
                }
                out.push(')');
            }
            FormulaKind::Unary => {
                out.push_str(&self.op);
                if self.op == "¬" {
                    out.push(' ');
                    if let Some(a) = self.args.first() {
                        a.write_to(out, FORM_NOT);
                    }
                } else if let Some(a) = self.args.first() {
                    a.write_to(out, FORM_NEG);
                }
            }
            FormulaKind::Binary => {
                let p = formula_infix_prec(&self.op).unwrap_or(0);
                let (left, right) = if p == FORM_IMPLIES {
                    (p + 1, p)
                } else if p == FORM_COMPARE {
                    (p + 1, p + 1)
                } else {
                    (p, p + 1)
                };
                if let Some(a) = self.args.first() {
                    a.write_to(out, left);
                }
                out.push(' ');
                out.push_str(&self.op);
                out.push(' ');
                if let Some(b) = self.args.get(1) {
                    b.write_to(out, right);
                }
            }
            FormulaKind::Quant => {
                out.push_str(&self.op);
                out.push(' ');
                out.push_str(&self.vars.join(" "));
                if let Some(dom) = &self.domain {
                    out.push_str(" : ");
                    out.push_str(&format_type(dom));
                } else if let Some(bound) = &self.bound {
                    out.push(' ');
                    out.push_str(&self.bound_op);
                    out.push(' ');
                    bound.write_to(out, FORM_ADD);
                }
                out.push_str(", ");
                if let Some(body) = self.args.first() {
                    body.write_to(out, 0);
                }
            }
        }
        if paren {
            out.push(')');
        }
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        self.write_to(&mut s, 0);
        f.write_str(&s)
    }
}

impl<'a> Parser<'a> {
    pub(crate) fn parse_formula(&mut self) -> Result<Formula, SyntaxError> {
        self.skip_to_expr();
        self.formula_prec(FORM_IMPLIES)
    }

    /// Parses a formula inside an angle-bracket type argument (such as
    /// `Quantized<T, bits, Scheme, formula>`), treating an unparenthesized `>`
    /// as the closing angle bracket rather than a comparison operator.
    pub(crate) fn parse_formula_in_angle(&mut self) -> Result<Formula, SyntaxError> {
        let saved = self.stop_at_gt;
        self.stop_at_gt = true;
        let res = self.parse_formula();
        self.stop_at_gt = saved;
        res
    }

    fn formula_prec(&mut self, min: u8) -> Result<Formula, SyntaxError> {
        let start = self.pos;
        let mut lhs = self.formula_prefix()?;
        loop {
            if !self.more() {
                return Ok(lhs);
            }
            let t = self.cur();
            if t.kind != TokenKind::Symbol {
                return Ok(lhs);
            }
            if self.stop_at_gt && t.text == ">" {
                return Ok(lhs);
            }
            let Some(prec) = formula_infix_prec(&t.text) else {
                return Ok(lhs);
            };
            if prec < min {
                return Ok(lhs);
            }
            let raw_op = self.advance().text.clone();
            let op = canonical_op(&raw_op).to_owned();
            let next = if prec == FORM_IMPLIES { prec } else { prec + 1 };
            let rhs = self.formula_prec(next)?;
            let mut node = Formula::empty(FormulaKind::Binary, self.span_from(start));
            node.op = op;
            node.args = vec![lhs, rhs];
            lhs = node;
            if prec == FORM_COMPARE
                && self.more()
                && self.cur().kind == TokenKind::Symbol
                && !(self.stop_at_gt && self.cur().text == ">")
                && formula_infix_prec(&self.cur().text) == Some(FORM_COMPARE)
            {
                return Err(self.fail(&["∧", "∨", "⇒"]));
            }
        }
    }

    fn formula_prefix(&mut self) -> Result<Formula, SyntaxError> {
        self.skip_to_expr();
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();
        if kind == TokenKind::Symbol && (text == "¬" || text == "!") {
            self.advance();
            let inner = self.formula_prec(FORM_NOT)?;
            let mut node = Formula::empty(FormulaKind::Unary, self.span_from(start));
            node.op = "¬".to_owned();
            node.args = vec![inner];
            return Ok(node);
        }
        if kind == TokenKind::Symbol && text == "-" {
            self.advance();
            let inner = self.formula_prec(FORM_NEG)?;
            let mut node = Formula::empty(FormulaKind::Unary, self.span_from(start));
            node.op = "-".to_owned();
            node.args = vec![inner];
            return Ok(node);
        }
        if kind == TokenKind::Symbol && (text == "∀" || text == "∃") {
            return self.formula_quant();
        }
        self.formula_app()
    }

    fn formula_quant(&mut self) -> Result<Formula, SyntaxError> {
        let start = self.pos;
        let op = self.advance().text.clone().into_owned();
        let mut vars = Vec::new();
        while self.more() && is_name_token(self.cur()) {
            vars.push(self.advance().text.clone().into_owned());
        }
        if vars.is_empty() {
            return Err(self.fail(&["IDENT"]));
        }
        if !self.more() {
            return Err(self.fail(&[":", ",", "<", "≤", ">", "≥", "∈"]));
        }
        let mut domain = None;
        let mut bound_op = String::new();
        let mut bound = None;
        match self.cur().text.as_ref() {
            ":" => {
                self.advance();
                domain = Some(Box::new(self.parse_type()?));
            }
            "<" | "≤" | ">" | "≥" | "∈" => {
                bound_op = self.advance().text.clone().into_owned();
                bound = Some(Box::new(self.formula_prec(FORM_ADD)?));
            }
            "," => {}
            _ => return Err(self.fail(&[":", ",", "<", "≤", ">", "≥", "∈"])),
        }
        if !self.more() || !self.at_sym(",") {
            return Err(self.fail(&[","]));
        }
        self.advance();
        let body = self.formula_prec(FORM_IMPLIES)?;
        let mut q = Formula::empty(FormulaKind::Quant, self.span_from(start));
        q.op = op;
        q.vars = vars;
        q.domain = domain;
        q.bound_op = bound_op;
        q.bound = bound;
        q.args = vec![body];
        Ok(q)
    }

    fn formula_app(&mut self) -> Result<Formula, SyntaxError> {
        let start = self.pos;
        let head = self.formula_atom()?;
        if head.kind != FormulaKind::Var {
            return Ok(head);
        }
        let mut args = Vec::new();
        let mut applied = false;
        while self.more() && starts_formula_atom(self.cur()) {
            applied = true;
            if self.at_sym("(")
                && self.pos > 0
                && self.cur().lo == token_at(self.toks, self.pos - 1).hi
            {
                args.extend(self.formula_arg_list()?);
                continue;
            }
            args.push(self.formula_atom()?);
        }
        if !applied {
            return Ok(head);
        }
        let mut app = Formula::empty(FormulaKind::App, self.span_from(start));
        app.name = head.name;
        app.args = args;
        Ok(app)
    }

    fn formula_arg_list(&mut self) -> Result<Vec<Formula>, SyntaxError> {
        self.advance(); // (
        self.nested(|p| {
            let mut args = Vec::new();
            loop {
                p.skip_to_expr();
                if p.at_sym(")") && args.is_empty() {
                    break;
                }
                args.push(p.formula_prec(FORM_IMPLIES)?);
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

    fn formula_atom(&mut self) -> Result<Formula, SyntaxError> {
        self.skip_to_expr();
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();

        if is_name_token(self.cur()) {
            let name = self.advance().text.clone().into_owned();
            let mut f = Formula::empty(FormulaKind::Var, self.span_from(start));
            f.name = name;
            return Ok(f);
        }
        match kind {
            TokenKind::Int => {
                let name = self.advance().text.clone().into_owned();
                let mut f = Formula::empty(FormulaKind::Int, self.span_from(start));
                f.name = name;
                return Ok(f);
            }
            TokenKind::Float => {
                let name = self.advance().text.clone().into_owned();
                let mut f = Formula::empty(FormulaKind::Float, self.span_from(start));
                f.name = name;
                return Ok(f);
            }
            TokenKind::Keyword if text == "true" || text == "false" => {
                let name = self.advance().text.clone().into_owned();
                let mut f = Formula::empty(FormulaKind::Bool, self.span_from(start));
                f.name = name;
                return Ok(f);
            }
            TokenKind::String => {
                let name = self.advance().text.clone().into_owned();
                let mut f = Formula::empty(FormulaKind::String, self.span_from(start));
                f.name = name;
                return Ok(f);
            }
            TokenKind::Char => {
                let name = self.advance().text.clone().into_owned();
                let mut f = Formula::empty(FormulaKind::Char, self.span_from(start));
                f.name = name;
                return Ok(f);
            }
            TokenKind::Symbol if text == "(" => {
                self.advance();
                return self.nested(|p| {
                    let inner = p.formula_prec(FORM_IMPLIES)?;
                    p.skip_to_expr();
                    p.expect_text(")")?;
                    Ok(inner)
                });
            }
            _ => {}
        }
        Err(self.fail(&["formula"]))
    }
}

fn starts_formula_atom(t: &Lexeme<'_>) -> bool {
    match t.kind {
        TokenKind::Ident
        | TokenKind::QIdent
        | TokenKind::Int
        | TokenKind::Float
        | TokenKind::String
        | TokenKind::Char => true,
        TokenKind::Keyword => t.text == "true" || t.text == "false",
        TokenKind::Symbol => t.text == "(",
        _ => false,
    }
}
