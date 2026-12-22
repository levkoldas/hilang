//! Capability type (`cap<...>`) and local session type parsing & formatting.

use crate::cst::{
    CAP_ROLES, CapType, Rights, SessionBranch, SessionKind, SessionType, TokenKind, TypeExpr,
    TypeKind,
};
use crate::errors::SyntaxError;
use crate::formatter::format_type;
use crate::lexer::Lexeme;
use crate::parser::Parser;
use crate::types::token_at;

fn right_of(name: &str) -> Rights {
    match name {
        "R" => Rights::READ,
        "W" => Rights::WRITE,
        "X" => Rights::EXEC,
        _ => Rights::NONE,
    }
}

fn starts_rights(toks: &[Lexeme<'_>], i: usize) -> bool {
    let t = token_at(toks, i);
    (t.kind == TokenKind::Int && t.text == "0")
        || (t.kind == TokenKind::Ident && !right_of(&t.text).is_empty())
}

fn is_cap_role(name: &str) -> bool {
    CAP_ROLES.contains(&name)
}

fn is_session_action(s: &str) -> bool {
    matches!(s, "!" | "?" | "⊕" | "&")
}

impl<'a> Parser<'a> {
    pub(crate) fn parse_cap_type(&mut self) -> Result<TypeExpr, SyntaxError> {
        let start = self.pos;
        self.advance(); // cap
        self.expect_text("<")?;
        let resource = self.parse_name(&["capability resource"])?;
        let mut cap = CapType {
            resource,
            index: Vec::new(),
            rights: Rights::ALL,
            has_rights: false,
            role: String::new(),
        };
        if self.at_sym("(") {
            self.advance();
            loop {
                cap.index.push(self.parse_type()?);
                if !self.at_sym(",") {
                    break;
                }
                self.advance();
            }
            self.expect_text(")")?;
        }
        if self.at_sym(",") && starts_rights(self.toks, self.pos + 1) {
            self.advance();
            cap.rights = self.parse_rights()?;
            cap.has_rights = true;
        }
        if self.at_sym(",") {
            self.advance();
            let role = self.cur();
            if role.kind != TokenKind::Ident || !is_cap_role(&role.text) {
                let roles_msg = format!("capability role ({})", CAP_ROLES.join(", "));
                return Err(self.fail(&["capability rights (R|W|X or 0)", &roles_msg]));
            }
            cap.role = self.advance().text.clone().into_owned();
        }
        self.expect_text(">")?;
        let mut t = TypeExpr::empty(TypeKind::Cap, self.span_from(start));
        t.cap = Some(cap);
        Ok(t)
    }

    fn parse_rights(&mut self) -> Result<Rights, SyntaxError> {
        if self.cur().kind == TokenKind::Int && self.cur().text == "0" {
            self.advance();
            return Ok(Rights::NONE);
        }
        let mut out = Rights::NONE;
        loop {
            let bit = if self.cur().kind == TokenKind::Ident {
                right_of(&self.cur().text)
            } else {
                Rights::NONE
            };
            if bit.is_empty() || out.contains(bit) {
                return Err(self.fail(&["a right R, W or X not already listed"]));
            }
            self.advance();
            out = out.union(bit);
            if !self.at_sym("|") {
                return Ok(out);
            }
            self.advance();
        }
    }

    pub(crate) fn parse_session_type(&mut self) -> Result<SessionType, SyntaxError> {
        let start = self.pos;
        let kind = self.cur().kind;
        let text = self.cur().text.as_ref();

        if kind == TokenKind::Symbol && text == "(" {
            self.advance();
            let s = self.parse_session_type()?;
            self.expect_text(")")?;
            return Ok(s);
        }
        if kind == TokenKind::Ident && text == "end" {
            self.advance();
            return Ok(SessionType::empty(SessionKind::End, self.span_from(start)));
        }
        if kind == TokenKind::Ident && text.starts_with('μ') {
            let raw = self.advance().text.clone();
            let rest = raw.strip_prefix('μ').unwrap_or("");
            let name = if rest.is_empty() {
                self.parse_name(&["recursion variable"])?
            } else {
                rest.to_owned()
            };
            self.expect_text(".")?;
            let body = self.parse_session_type()?;
            let mut s = SessionType::empty(SessionKind::Rec, self.span_from(start));
            s.name = name;
            s.next = Some(Box::new(body));
            return Ok(s);
        }
        if kind == TokenKind::Symbol && is_session_action(text) {
            return self.parse_session_action(start, String::new());
        }
        if kind == TokenKind::Ident {
            let next = token_at(self.toks, self.pos + 1);
            if next.kind == TokenKind::Symbol && is_session_action(&next.text) {
                let peer = self.advance().text.clone().into_owned();
                return self.parse_session_action(start, peer);
            }
            if let Some(idx) = text.find(['!', '?'])
                && idx > 0
            {
                let raw = self.advance().text.clone();
                let peer = raw[..idx].to_owned();
                let op = &raw[idx..idx + 1];
                let rest = &raw[idx + 1..];
                let payload = if !rest.is_empty() {
                    let mut ty = TypeExpr::empty(TypeKind::Name, self.span_from(start));
                    ty.name = rest.to_owned();
                    Some(ty)
                } else {
                    None
                };
                return self.parse_message(start, peer, op, payload);
            }
            let name = self.advance().text.clone().into_owned();
            let mut s = SessionType::empty(SessionKind::Var, self.span_from(start));
            s.name = name;
            return Ok(s);
        }
        Err(self.fail(&["session type (end, !A.S, ?A.S, ⊕{…}, &{…}, μX.S or X)"]))
    }

    fn parse_session_action(
        &mut self,
        start: usize,
        peer: String,
    ) -> Result<SessionType, SyntaxError> {
        let op = self.advance().text.clone();
        if op == "!" || op == "?" {
            return self.parse_message(start, peer, &op, None);
        }
        let kind = if op == "&" {
            SessionKind::Offer
        } else {
            SessionKind::Select
        };
        self.expect_text("{")?;
        let mut branches = Vec::new();
        loop {
            self.skip_newlines_only();
            let bstart = self.pos;
            let label = self.parse_name(&["branch label"])?;
            self.expect_text(":")?;
            let body = self.parse_session_type()?;
            branches.push(SessionBranch {
                label,
                body,
                span: self.span_from(bstart),
            });
            self.skip_newlines_only();
            if !self.at_sym(",") {
                break;
            }
            self.advance();
        }
        self.expect_text("}")?;
        let mut out = SessionType::empty(kind, self.span_from(start));
        out.peer = peer;
        out.branches = branches;
        Ok(out)
    }

    fn parse_message(
        &mut self,
        start: usize,
        peer: String,
        op: &str,
        payload: Option<TypeExpr>,
    ) -> Result<SessionType, SyntaxError> {
        let payload = match payload {
            Some(ty) => ty,
            None => self.parse_type_atom()?,
        };
        self.expect_text(".")?;
        let next = self.parse_session_type()?;
        let kind = if op == "?" {
            SessionKind::Recv
        } else {
            SessionKind::Send
        };
        let mut s = SessionType::empty(kind, self.span_from(start));
        s.peer = peer;
        s.payload = Some(Box::new(payload));
        s.next = Some(Box::new(next));
        Ok(s)
    }
}

/// Renders a capability type as canonical HILANG syntax.
pub fn format_cap(c: &CapType) -> String {
    let mut out = format!("cap<{}", c.resource);
    if !c.index.is_empty() {
        out.push('(');
        for (i, idx) in c.index.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format_type(idx));
        }
        out.push(')');
    }
    if c.has_rights {
        out.push_str(", ");
        out.push_str(&c.rights.to_string());
    }
    if !c.role.is_empty() {
        out.push_str(", ");
        out.push_str(&c.role);
    }
    out.push('>');
    out
}

/// Renders a local session type in the notation `parse_session_type` reads.
pub fn format_session(s: &SessionType) -> String {
    match s.kind {
        SessionKind::Send | SessionKind::Recv => {
            let op = if s.kind == SessionKind::Recv { "?" } else { "!" };
            let payload = s.payload.as_deref().map_or("_".to_owned(), format_type);
            let next = s
                .next
                .as_deref()
                .map_or("end".to_owned(), format_session);
            format!("{}{op}{payload}.{next}", s.peer)
        }
        SessionKind::Select | SessionKind::Offer => {
            let op = if s.kind == SessionKind::Offer { "&" } else { "⊕" };
            let mut out = format!("{}{op}{{", s.peer);
            for (i, b) in s.branches.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&b.label);
                out.push_str(": ");
                out.push_str(&format_session(&b.body));
            }
            out.push('}');
            out
        }
        SessionKind::Rec => {
            let next = s
                .next
                .as_deref()
                .map_or("end".to_owned(), format_session);
            format!("μ{}.{next}", s.name)
        }
        SessionKind::Var => s.name.clone(),
        SessionKind::End => "end".to_owned(),
    }
}
