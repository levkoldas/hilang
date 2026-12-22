//! Canonical, deterministic, idempotent HILANG source formatter.

use std::fmt::Write;

use hi_base::Mult;

use crate::capsess::{format_cap, format_session};
use crate::cst::{
    Attribute, Binder, BinderKind, Clause, Comment, CommentKind, Contract, ContractKind, Decl,
    DeclKind, EFFECTFUL_ARROW, Expr, ExprKind, File, Formula, FormulaKind, GradeExpr, GradeKind,
    LitKind, Pattern, PatternKind, Proof, ProofKind, Row, RowKind, Tactic, TypeExpr, TypeKind,
};
use crate::expr::infix_prec;

/// Renders a CST as canonical HILANG source.
/// Formatting is deterministic and idempotent, preserving blank lines and
/// leading/trailing comments, doc comments, and proof notes.
pub fn format(file: &File) -> String {
    let mut pr = Printer {
        buf: String::with_capacity(file.source.len() + 64),
        comments: &file.comments,
        next: 0,
        src: &file.source,
        tail: usize::MAX,
    };
    for attr in &file.attributes {
        pr.line(0, attr.span.lo, &format_attribute(attr));
    }
    let mut level = 0usize;
    if !file.module.is_empty() {
        pr.line(0, file.module_span.lo, &format!("module {} where", file.module));
        level = 1;
    }
    for d in &file.decls {
        pr.decl(d, level);
    }
    let rest = pr.flush(u32::MAX, 0);
    pr.buf.push_str(&rest);
    pr.buf
}

struct Printer<'a> {
    buf: String,
    comments: &'a [Comment],
    next: usize,
    src: &'a [u8],
    /// Length of `buf` when its last line ends with a trailing comment.
    tail: usize,
}

fn pad(level: usize) -> String {
    if level == 0 {
        String::new()
    } else {
        "    ".repeat(level)
    }
}

impl<'a> Printer<'a> {
    fn line(&mut self, level: usize, lo: u32, text: &str) {
        self.begin(level, lo);
        self.finish(text);
    }

    fn begin(&mut self, level: usize, lo: u32) {
        let flushed = self.flush(lo, level);
        self.buf.push_str(&flushed);
        if self.blank_before(lo) && !self.buf.is_empty() && !self.buf.ends_with("\n\n") {
            self.buf.push('\n');
        }
        for _ in 0..level {
            self.buf.push_str("    ");
        }
    }

    fn blank_before(&self, off: u32) -> bool {
        let mut i = (off as usize).min(self.src.len());
        while i > 0 && self.src[i - 1] != b'\n' {
            match self.src[i - 1] {
                b' ' | b'\t' | b'\r' | b'\x0C' | b'\x0B' => i -= 1,
                _ => return false,
            }
        }
        if i == 0 {
            return false;
        }
        i -= 1; // previous line's newline
        while i > 0 && self.src[i - 1] != b'\n' {
            match self.src[i - 1] {
                b' ' | b'\t' | b'\r' | b'\x0C' | b'\x0B' => i -= 1,
                _ => return false,
            }
        }
        i > 0
    }

    fn finish(&mut self, text: &str) {
        self.buf.push_str(text);
        self.buf.push('\n');
    }

    fn flush(&mut self, lo: u32, level: usize) -> String {
        let mut out = String::new();
        while self.next < self.comments.len() && self.comments[self.next].span.lo < lo {
            let c = &self.comments[self.next];
            self.next += 1;
            let text = comment_text(c);
            if self.trailing(c)
                && out.is_empty()
                && self.buf.ends_with('\n')
                && self.buf.len() != self.tail
            {
                self.buf.pop(); // remove trailing '\n'
                self.buf.push(' ');
                self.buf.push_str(&text);
                self.buf.push('\n');
                self.tail = self.buf.len();
                continue;
            }
            if self.blank_before(c.span.lo)
                && (!out.is_empty() || (!self.buf.is_empty() && !self.buf.ends_with("\n\n")))
            {
                out.push('\n');
            }
            out.push_str(&pad(level));
            out.push_str(&text);
            out.push('\n');
        }
        out
    }

    fn flush_inline(&mut self, lo: u32, level: usize) -> (String, String) {
        let mut trailing = String::new();
        let mut leading = String::new();
        while self.next < self.comments.len() && self.comments[self.next].span.lo < lo {
            let c = &self.comments[self.next];
            self.next += 1;
            if self.trailing(c) && trailing.is_empty() && leading.is_empty() {
                trailing.push(' ');
                trailing.push_str(&comment_text(c));
                continue;
            }
            if self.blank_before(c.span.lo) {
                leading.push('\n');
            }
            leading.push_str(&pad(level));
            leading.push_str(&comment_text(c));
            leading.push('\n');
        }
        (trailing, leading)
    }

    fn trailing(&self, c: &Comment) -> bool {
        let mut i = (c.span.lo as usize).min(self.src.len());
        while i > 0 {
            i -= 1;
            match self.src[i] {
                b'\n' => return false,
                b' ' | b'\t' | b'\r' | b'\x0C' | b'\x0B' => continue,
                _ => return true,
            }
        }
        false
    }

    fn newline(&mut self, lo: u32, level: usize) -> String {
        let (trailing, mut leading) = self.flush_inline(lo, level);
        if self.blank_before(lo) {
            leading.push('\n');
        }
        format!("{trailing}\n{leading}{}", pad(level))
    }

    fn begins_line(&self, off: u32) -> bool {
        let mut i = (off as usize).min(self.src.len());
        while i > 0 {
            i -= 1;
            match self.src[i] {
                b'\n' => return true,
                b' ' | b'\t' | b'\r' | b'\x0C' | b'\x0B' => continue,
                _ => return false,
            }
        }
        off > 0
    }

    fn colon_before(&self, off: u32) -> Option<u32> {
        let mut i = (off as usize).min(self.src.len());
        while i > 0 {
            i -= 1;
            match self.src[i] {
                b' ' | b'\t' | b'\r' | b'\n' | b'\x0C' | b'\x0B' => continue,
                b':' => return Some(i as u32),
                _ => return None,
            }
        }
        None
    }

    fn method_defs(&mut self, clauses: &[Clause], level: usize) {
        for c in clauses {
            self.begin(level, c.span.lo);
            let mut text = c.name.clone();
            for p in &c.patterns {
                text.push(' ');
                text.push_str(&format_pattern_arg(p));
            }
            text.push_str(" =");
            text.push_str(&self.body(&c.body, level));
            self.finish(&text);
        }
    }

    fn decl(&mut self, d: &Decl, level: usize) {
        let mut head = format_attributes(&d.attributes);
        let lo = d.span.lo;
        match d.kind {
            DeclKind::Import => {
                head.push_str("import ");
                head.push_str(&d.path);
                if !d.alias.is_empty() {
                    head.push_str(" as ");
                    head.push_str(&d.alias);
                }
                if !d.hash.is_empty() {
                    head.push_str(" hash ");
                    head.push_str(&quote_string(&d.hash));
                }
                self.line(level, lo, &head);
            }
            DeclKind::Effect => {
                head.push_str("effect ");
                head.push_str(&d.name);
                head.push_str(&format_binders(&d.binders));
                head.push_str(" {");
                self.line(level, lo, &head);
                for op in &d.ops {
                    self.line(
                        level + 1,
                        op.span.lo,
                        &format!("{} : {}", op.name, format_type(&op.ty)),
                    );
                }
                self.line(level, d.span.hi.saturating_sub(1), "}");
            }
            DeclKind::Handler => {
                head.push_str("handler ");
                for m in &d.modifiers {
                    head.push_str(m);
                    head.push(' ');
                }
                head.push_str(&d.name);
                head.push_str(&format_binders(&d.binders));
                if d.path == "interrupt" {
                    head.push_str(" : interrupt<");
                    for (i, a) in d.type_args.iter().enumerate() {
                        if i > 0 {
                            head.push_str(", ");
                        }
                        head.push_str(&format_type_arg(a));
                    }
                    head.push('>');
                } else if !d.path.is_empty() {
                    head.push_str(" : ");
                    head.push_str(&d.path);
                    for a in &d.type_args {
                        head.push(' ');
                        head.push_str(&format_type_arg(a));
                    }
                }
                head.push_str(" where");
                self.line(level, lo, &head);
                for c in &d.clauses {
                    self.begin(level + 1, c.span.lo);
                    let mut text = format!("op {}", c.name);
                    for p in &c.patterns {
                        text.push(' ');
                        text.push_str(&format_pattern_arg(p));
                    }
                    text.push_str(" =>");
                    text.push_str(&self.body(&c.body, level + 1));
                    self.finish(&text);
                }
            }
            DeclKind::Data => {
                head.push_str("data ");
                head.push_str(&d.name);
                head.push_str(&format_binders(&d.binders));
                if let Some(res) = &d.result {
                    head.push_str(" : ");
                    head.push_str(&format_type(res));
                }
                if d.ctors.is_empty() {
                    head.push_str(" where {}");
                    self.line(level, lo, &head);
                    return;
                }
                head.push_str(" where");
                self.line(level, lo, &head);
                for ctor in &d.ctors {
                    self.line(
                        level + 1,
                        ctor.span.lo,
                        &format!("{} : {}", ctor.name, format_type(&ctor.ty)),
                    );
                }
            }
            DeclKind::Type => {
                let res = d.result.as_ref().map_or("_".to_owned(), format_type);
                self.line(
                    level,
                    lo,
                    &format!("{head}type {}{} = {res}", d.name, format_binders(&d.binders)),
                );
            }
            DeclKind::Theorem | DeclKind::Lemma => {
                head.push_str(d.kind.as_str());
                head.push(' ');
                head.push_str(&d.name);
                head.push_str(&format_binders(&d.binders));
                self.begin(level, lo);
                let stmt = theorem_statement(d.result.as_ref());
                let prf = self.proof(d.proof.as_ref(), level + 1);
                self.finish(&format!("{head} : {stmt} := {prf}"));
            }
            DeclKind::Macro => {
                self.begin(level, lo);
                let body = match &d.body {
                    Some(b) => self.body(b, level),
                    None => " ()".to_owned(),
                };
                self.finish(&format!(
                    "{head}macro {}{} ={body}",
                    d.name,
                    format_binders(&d.binders)
                ));
            }
            DeclKind::Measure => {
                let res = d.result.as_ref().map_or("_".to_owned(), format_type);
                self.line(level, lo, &format!("{head}measure {} : {res}", d.name));
            }
            DeclKind::Structure | DeclKind::Class => {
                let mut text = format!(
                    "{head}{} {}{}",
                    d.kind.as_str(),
                    d.name,
                    format_binders(&d.binders)
                );
                for (i, ext) in d.extends.iter().enumerate() {
                    if i == 0 {
                        text.push_str(" extends ");
                    } else {
                        text.push_str(", ");
                    }
                    text.push_str(&format_type(ext));
                }
                if d.fields.is_empty() && d.clauses.is_empty() && d.where_decls.is_empty() {
                    text.push_str(" where {}");
                    self.line(level, lo, &text);
                    return;
                }
                text.push_str(" where");
                self.line(level, lo, &text);
                for f in &d.fields {
                    let ty = f.ty.as_ref().map_or("_".to_owned(), format_type);
                    self.line(level + 1, f.span.lo, &format!("{} : {ty}", f.name));
                }
                self.method_defs(&d.clauses, level + 1);
                for law in &d.where_decls {
                    self.line(
                        level + 1,
                        law.span.lo,
                        &format!(
                            "{}theorem {}{} : {}",
                            format_attributes(&law.attributes),
                            law.name,
                            format_binders(&law.binders),
                            theorem_statement(law.result.as_ref())
                        ),
                    );
                }
            }
            DeclKind::Instance => {
                head.push_str("instance");
                if !d.name.is_empty() {
                    head.push(' ');
                    head.push_str(&d.name);
                }
                let res = d.result.as_ref().map_or("_".to_owned(), format_type);
                head.push_str(&format_binders(&d.binders));
                head.push_str(" : ");
                head.push_str(&res);
                head.push_str(" where");
                if d.clauses.is_empty() && d.where_decls.is_empty() {
                    head.push_str(" {}");
                    self.line(level, lo, &head);
                    return;
                }
                self.line(level, lo, &head);
                self.method_defs(&d.clauses, level + 1);
                for law in &d.where_decls {
                    self.begin(level + 1, law.span.lo);
                    let prf = self.proof(law.proof.as_ref(), level + 2);
                    self.finish(&format!("theorem {} := {prf}", law.name));
                }
            }
            DeclKind::Mutual => {
                head.push_str("mutual");
                self.line(level, lo, &head);
                for w in &d.where_decls {
                    self.decl(w, level + 1);
                }
                self.line(level, d.span.hi.saturating_sub(1), "end");
            }
            DeclKind::Fn => {
                for m in &d.modifiers {
                    head.push_str(m);
                    head.push(' ');
                }
                head.push_str("fn ");
                head.push_str(&d.name);
                self.signature(level, lo, &head, d);
                self.decl_tail(d, level);
            }
            DeclKind::Protocol => {
                head.push_str("protocol ");
                head.push_str(&d.name);
                head.push_str(" {");
                self.line(level, lo, &head);
                for f in &d.fields {
                    let sess = f
                        .session
                        .as_ref()
                        .map_or("end".to_owned(), format_session);
                    self.line(level + 1, f.span.lo, &format!("{} : {sess}", f.name));
                }
                self.line(level, d.span.hi.saturating_sub(1), "}");
            }
        }
    }

    fn decl_tail(&mut self, d: &Decl, level: usize) {
        for c in &d.contracts {
            self.line(level + 1, c.span.lo, &format_contract(c));
        }
        if let Some(body) = &d.body {
            self.begin(level + 1, body.span.lo);
            let rendered = self.body(body, level + 1);
            self.finish(&format!("={rendered}"));
        }
    }

    fn signature(&mut self, level: usize, lo: u32, head: &str, d: &Decl) {
        self.begin(level, lo);
        let mut out = String::from(head);
        for bd in &d.binders {
            if self.begins_line(bd.span.lo) {
                out.push_str(&self.newline(bd.span.lo, level + 2));
            } else {
                out.push(' ');
            }
            out.push_str(&format_binder(bd));
        }
        let mut ann = format_decl_annotations(d);
        if let Some(res) = &d.result
            && let Some(colon) = self.colon_before(res.span.lo)
            && self.begins_line(colon)
        {
            out.push_str(&self.newline(colon, level + 2));
            if let Some(stripped) = ann.strip_prefix(' ') {
                ann = stripped.to_owned();
            }
        }
        out.push_str(&ann);
        self.finish(&out);
    }

    fn proof(&mut self, p: Option<&Proof>, level: usize) -> String {
        let Some(p) = p else {
            return "refl".to_owned();
        };
        if p.kind == ProofKind::Term {
            return match &p.term {
                Some(t) => self.expr(t, 0, level),
                None => "()".to_owned(),
            };
        }
        format!("by {}", format_tactics(&p.tactics))
    }

    fn expr(&mut self, e: &Expr, min: u8, level: usize) -> String {
        let s = self.expr_node(e, level);
        if expr_prec(e) < min {
            format!("({s})")
        } else {
            s
        }
    }

    fn atom(&mut self, e: &Expr, level: usize) -> String {
        let s = self.expr_node(e, level);
        if is_atom_expr(e) {
            s
        } else {
            format!("({s})")
        }
    }

    fn body(&mut self, e: &Expr, level: usize) -> String {
        if is_let_chain(e) {
            let mut out = String::new();
            let mut cur = e;
            while is_chain_link(cur) {
                out.push_str(&self.newline(cur.span.lo, level + 1));
                let val = cur
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 0, level + 1));
                let _ = write!(
                    out,
                    "let {}{} = {val} in",
                    mult_prefix(cur.mult),
                    cur.name
                );
                cur = cur.body.as_deref().expect("chain link has body");
            }
            out.push_str(&self.newline(cur.span.lo, level + 1));
            out.push_str(&self.expr(cur, 0, level + 1));
            return out;
        }
        if e.kind == ExprKind::Let {
            let s = self.expr(e, 0, level + 1);
            if s.contains('\n') {
                return format!("{}{s}", self.newline(e.span.lo, level + 1));
            }
            return format!(" {s}");
        }
        if e.kind != ExprKind::Block {
            return format!(" {}", self.expr(e, 0, level));
        }
        let mut out = String::new();
        for s in &e.args {
            out.push_str(&self.newline(s.span.lo, level + 1));
            out.push_str(&self.stmt(s, level + 1));
        }
        out
    }

    fn stmt(&mut self, s: &Expr, level: usize) -> String {
        if s.kind == ExprKind::Bind {
            let val = s
                .value
                .as_deref()
                .map_or(" ()".to_owned(), |v| self.body(v, level));
            return format!("let {}{} ←{val}", mult_prefix(s.mult), s.name);
        }
        if s.kind == ExprKind::Let && s.body.is_none() {
            let val = s
                .value
                .as_deref()
                .map_or(" ()".to_owned(), |v| self.body(v, level));
            return format!("let {}{} ={val}", mult_prefix(s.mult), s.name);
        }
        self.expr(s, 0, level)
    }

    fn expr_node(&mut self, e: &Expr, level: usize) -> String {
        let lo = expr_prec(e);
        match e.kind {
            ExprKind::Ident => e.name.clone(),
            ExprKind::Lit => match e.lit {
                LitKind::String => quote_string(&e.text),
                LitKind::Char => quote_char(&e.text),
                _ => e.text.clone(),
            },
            ExprKind::App => {
                let mut s = e
                    .fn_expr
                    .as_deref()
                    .map_or("()".to_owned(), |f| self.atom(f, level));
                for a in &e.args {
                    s.push(' ');
                    s.push_str(&self.atom(a, level));
                }
                s
            }
            ExprKind::Op => {
                let mut s = e
                    .fn_expr
                    .as_deref()
                    .map_or("()".to_owned(), |f| self.expr(f, lo, level));
                s.push(' ');
                s.push_str(&e.name);
                for a in &e.args {
                    s.push(' ');
                    s.push_str(&self.expr(a, lo + 1, level));
                }
                s
            }
            ExprKind::Let => {
                let val_is_block = e
                    .value
                    .as_deref()
                    .is_some_and(|v| v.kind == ExprKind::Block);
                let val = e
                    .value
                    .as_deref()
                    .map_or(" ()".to_owned(), |v| self.body(v, level));
                let mut s = format!("let {}{} ={val}", mult_prefix(e.mult), e.name);
                if val_is_block {
                    s.push('\n');
                    s.push_str(&pad(level));
                } else {
                    s.push(' ');
                }
                let body = e
                    .body
                    .as_deref()
                    .map_or(" ()".to_owned(), |b| self.body(b, level));
                s.push_str("in");
                s.push_str(&body);
                s
            }
            ExprKind::Bind => self.stmt(e, level),
            ExprKind::If => {
                let cond = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 2, level));
                let then_s = e
                    .then_branch
                    .as_deref()
                    .map_or(" ()".to_owned(), |t| self.body(t, level));
                let mut s = format!("if {cond} then{then_s}");
                if s.contains('\n') {
                    s.push('\n');
                    s.push_str(&pad(level));
                } else {
                    s.push(' ');
                }
                let else_s = e
                    .else_branch
                    .as_deref()
                    .map_or(" ()".to_owned(), |el| self.body(el, level));
                s.push_str("else");
                s.push_str(&else_s);
                s
            }
            ExprKind::Match => {
                let scrut = e
                    .scrut
                    .as_deref()
                    .map_or("()".to_owned(), |s| self.expr(s, 2, level));
                let mut out = format!("match {scrut} with");
                for c in &e.cases {
                    out.push_str(&self.newline(c.span.lo, level + 1));
                    out.push('|');
                    for p in &c.patterns {
                        out.push(' ');
                        out.push_str(&format_pattern(p));
                    }
                    out.push_str(" =>");
                    out.push_str(&self.body(&c.body, level + 1));
                }
                out
            }
            ExprKind::By => format!("by {}", format_tactics(&e.tactics)),
            ExprKind::Atomic | ExprKind::Comptime | ExprKind::Quote => {
                let kw = match e.kind {
                    ExprKind::Comptime => "comptime",
                    ExprKind::Quote => "quote",
                    _ => "atomic",
                };
                format!("{kw} {}", self.braces(e.body.as_deref(), level))
            }
            ExprKind::Unquote => {
                let inner = e
                    .body
                    .as_deref()
                    .map_or("()".to_owned(), |b| self.atom(b, level));
                format!("unquote {inner}")
            }
            ExprKind::Handle => {
                let handler = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 2, level));
                let body = e
                    .body
                    .as_deref()
                    .map_or(" ()".to_owned(), |b| self.body(b, level));
                format!("handle {handler} with{body}")
            }
            ExprKind::Perform => {
                let parts: Vec<String> = e.args.iter().map(|a| self.expr(a, 0, level)).collect();
                format!("perform {}({})", e.name, parts.join(", "))
            }
            ExprKind::Resume => {
                let min = if e.args.is_empty() { 0 } else { 2 };
                let val = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, min, level));
                let mut out = format!("resume {} {val}", e.name);
                if !e.args.is_empty() {
                    let parts: Vec<String> =
                        e.args.iter().map(|a| self.expr(a, 0, level)).collect();
                    out.push_str(" with ");
                    out.push_str(&parts.join(", "));
                }
                out
            }
            ExprKind::Throw | ExprKind::Drop | ExprKind::Tick | ExprKind::Synchronous => {
                let body = e
                    .body
                    .as_deref()
                    .map_or("()".to_owned(), |b| self.expr(b, 0, level));
                format!("{} {body}", e.kind.as_str())
            }
            ExprKind::Revoke | ExprKind::Consume => {
                let arg = e
                    .args
                    .first()
                    .map_or("()".to_owned(), |a| self.expr(a, 0, level));
                format!("{}({arg})", e.kind.as_str())
            }
            ExprKind::Revise => {
                let arg = e
                    .args
                    .first()
                    .map_or("()".to_owned(), |a| self.expr(a, 0, level));
                let ty = e.ty.as_ref().map_or("_".to_owned(), format_type);
                format!("revise({arg}, {ty})")
            }
            ExprKind::Borrow => {
                format!(
                    "borrow {} in {}",
                    e.name,
                    self.braces(e.body.as_deref(), level)
                )
            }
            ExprKind::Region => {
                let body = e
                    .body
                    .as_deref()
                    .map_or(" ()".to_owned(), |b| self.body(b, level));
                format!("region {} where{body}", e.name)
            }
            ExprKind::As => {
                let val = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 8, level));
                let ty = e.ty.as_ref().map_or("_".to_owned(), format_type);
                format!("({val} as {ty})")
            }
            ExprKind::Field => {
                let val = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.atom(v, level));
                format!("{val}.{}", e.name)
            }
            ExprKind::Record => {
                let parts: Vec<String> = e
                    .inits
                    .iter()
                    .map(|init| format!("{} :={}", init.name, self.body(&init.value, level)))
                    .collect();
                format!("{{ {} }}", parts.join(", "))
            }
            ExprKind::Cast => {
                let val = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 8, level));
                let ty = e.ty.as_ref().map_or("_".to_owned(), format_type);
                format!("{val} ▹ {ty}")
            }
            ExprKind::Tuple => {
                let parts: Vec<String> = e.args.iter().map(|a| self.expr(a, 0, level)).collect();
                format!("({})", parts.join(", "))
            }
            ExprKind::Inl | ExprKind::Inr | ExprKind::Pure => {
                let val = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 8, level));
                format!("{} {val}", e.kind.as_str())
            }
            ExprKind::Refl => "refl".to_owned(),
            ExprKind::Type => e.ty.as_ref().map_or("_".to_owned(), format_type),
            ExprKind::TypeArg => format!(
                "@{}",
                e.ty.as_ref().map_or("_".to_owned(), format_type_arg)
            ),
            ExprKind::Assume => {
                let pred = e.pred.as_ref().map_or(String::new(), ToString::to_string);
                format!("assume {pred}")
            }
            ExprKind::Unary => {
                let inner = e
                    .value
                    .as_deref()
                    .map_or("()".to_owned(), |v| self.expr(v, 8, level));
                if e.name != "-" || inner.starts_with('-') {
                    format!("{} {inner}", e.name)
                } else {
                    format!("{}{inner}", e.name)
                }
            }
            ExprKind::Block => self.body(e, level),
            ExprKind::Lambda => {
                let body = e
                    .body
                    .as_deref()
                    .map_or(" ()".to_owned(), |b| self.body(b, level));
                format!("fn{} =>{body}", format_binders(&e.binders))
            }
        }
    }

    fn braces(&mut self, e: Option<&Expr>, level: usize) -> String {
        match e {
            Some(e) if e.kind == ExprKind::Block => {
                format!("{{{}\n{}}}", self.body(e, level), pad(level))
            }
            Some(e) => format!("{{ {} }}", self.expr(e, 0, level)),
            None => "{ () }".to_owned(),
        }
    }
}

fn comment_text(c: &Comment) -> String {
    match c.kind {
        CommentKind::Block => format!("/*{}*/", c.text),
        CommentKind::Doc => format!("///{}", c.text),
        CommentKind::ProofNote => format!("//!{}", c.text),
        CommentKind::Line => format!("//{}", c.text),
    }
}

fn format_attribute(a: &Attribute) -> String {
    let mut out = String::from("@[");
    for (i, arg) in a.args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&arg.name);
        if !arg.values.is_empty() {
            out.push('(');
            for (j, v) in arg.values.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                out.push_str(&attr_value(v));
            }
            out.push(')');
        }
    }
    out.push(']');
    out
}

fn attr_value(v: &str) -> String {
    if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
        return v.to_owned();
    }
    for part in v.split("::") {
        if part.is_empty() {
            return quote_string(v);
        }
        for (i, ch) in part.chars().enumerate() {
            if !ch.is_alphabetic() && ch != '_' && (i == 0 || (!ch.is_numeric() && ch != '\'')) {
                return quote_string(v);
            }
        }
    }
    v.to_owned()
}

fn format_attributes(attrs: &[Attribute]) -> String {
    if attrs.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = attrs.iter().map(format_attribute).collect();
    format!("{} ", parts.join(" "))
}

fn theorem_statement(r: Option<&TypeExpr>) -> String {
    if let Some(r) = r
        && r.kind == TypeKind::Refine
        && r.name == "_"
        && r.left.as_deref().is_some_and(|l| l.name == "Prop")
        && let Some(pred) = &r.pred
    {
        return pred.to_string();
    }
    r.map_or("_".to_owned(), format_type)
}

fn format_decl_annotations(d: &Decl) -> String {
    let mut out = String::new();
    if let Some(res) = &d.result {
        out.push_str(" : ");
        out.push_str(&format_type(res));
    }
    if let Some(eff) = &d.effect {
        out.push_str(" ! ");
        out.push_str(&format_row(eff));
    }
    if let Some(grade) = &d.grade {
        out.push_str(" [");
        out.push_str(&format_grade(grade));
        out.push(']');
    }
    out
}

pub fn format_binders(bs: &[Binder]) -> String {
    let mut out = String::new();
    for bd in bs {
        out.push(' ');
        out.push_str(&format_binder(bd));
    }
    out
}

pub fn format_binder(bd: &Binder) -> String {
    let mult = if bd.mult_given {
        format!("{} ", mult_text(bd.mult))
    } else {
        String::new()
    };
    let ty = bd.ty.as_ref().map_or("_".to_owned(), format_type);
    match bd.kind {
        BinderKind::Implicit => format!("{{{mult}{} : {ty}}}", bd.name),
        BinderKind::Instance => {
            if bd.name.is_empty() {
                format!("[{ty}]")
            } else {
                format!("[{} : {ty}]", bd.name)
            }
        }
        BinderKind::Explicit => format!("({mult}{} : {ty})", bd.name),
    }
}

fn mult_text(m: Mult) -> &'static str {
    match m {
        Mult::Erased => "0",
        Mult::Linear => "1",
        Mult::Unrestricted => "ω",
    }
}

fn mult_prefix(m: Mult) -> &'static str {
    match m {
        Mult::Unrestricted => "",
        Mult::Erased => "0 ",
        Mult::Linear => "1 ",
    }
}

/// Renders a concrete-syntax type expression.
pub fn format_type(t: &TypeExpr) -> String {
    match t.kind {
        TypeKind::Name => {
            let mut s = t.name.clone();
            for a in &t.args {
                s.push(' ');
                s.push_str(&format_type_arg(a));
            }
            s
        }
        TypeKind::Lit => t.name.clone(),
        TypeKind::Op => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type);
            let r = t.right.as_deref().map_or("_".to_owned(), format_type);
            format!("{l} {} {r}", t.name)
        }
        TypeKind::Universe => {
            if t.universe == 0 {
                "Type".to_owned()
            } else {
                format!("Type {}", t.universe)
            }
        }
        TypeKind::Prop => "Prop".to_owned(),
        TypeKind::SProp => "SProp".to_owned(),
        TypeKind::Refine => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type);
            let p = t.pred.as_ref().map_or(String::new(), ToString::to_string);
            format!("{{{} : {l} | {p}}}", t.name)
        }
        TypeKind::Arrow | TypeKind::Sigma => {
            let op = if t.kind == TypeKind::Sigma {
                " ** "
            } else if t.name == EFFECTFUL_ARROW {
                " => "
            } else {
                " -> "
            };
            let res = t.result.as_deref().map_or("_".to_owned(), format_type);
            if !t.binders.is_empty() {
                format!("{}{op}{res}", format_binders(&t.binders).trim())
            } else {
                let l = t.left.as_deref().map_or("_".to_owned(), format_type);
                format!("{l}{op}{res}")
            }
        }
        TypeKind::Forall => {
            let parts: Vec<String> = t
                .binders
                .iter()
                .map(|b| {
                    if let Some(ty) = &b.ty
                        && ty.kind == TypeKind::Universe
                        && ty.universe == 0
                    {
                        b.name.clone()
                    } else {
                        let ty = b.ty.as_ref().map_or("_".to_owned(), format_type);
                        format!("({} : {ty})", b.name)
                    }
                })
                .collect();
            let res = t.result.as_deref().map_or("_".to_owned(), format_type);
            format!("∀ {}. {res}", parts.join(" "))
        }
        TypeKind::Mult => {
            let res = t.result.as_deref().map_or("_".to_owned(), format_type);
            format!("{} {res}", mult_text(t.mult))
        }
        TypeKind::Computation => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type);
            let r = t.row.as_ref().map_or("{}".to_owned(), format_row);
            format!("{l} ! {r}")
        }
        TypeKind::Graded => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type);
            let g = t.grade.as_ref().map_or("0".to_owned(), format_grade);
            format!("{l} [{g}]")
        }
        TypeKind::Paren => {
            let res = t.result.as_deref().map_or("_".to_owned(), format_type);
            format!("({res})")
        }
        TypeKind::Cap => t.cap.as_ref().map_or("cap<>".to_owned(), format_cap),
        TypeKind::Sess => format!("sess {}", t.name),
        TypeKind::Sum => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type);
            let r = t.right.as_deref().map_or("_".to_owned(), format_type);
            format!("{l} + {r}")
        }
        TypeKind::Lens => {
            let l = t.left.as_deref().map_or("_".to_owned(), format_type_arg);
            let r = t.right.as_deref().map_or("_".to_owned(), format_type_arg);
            format!("lens {l} {r}")
        }
        TypeKind::App => {
            let mut parts: Vec<String> = t.args.iter().map(format_type).collect();
            if let Some(pred) = &t.pred {
                let s = pred.to_string();
                if formula_has_top_level_gt(pred) {
                    parts.push(format!("({s})"));
                } else {
                    parts.push(s);
                }
            }
            format!("{}<{}>", t.name, parts.join(", "))
        }
    }
}

/// Reports whether `f` emits an unparenthesized `>` operator that would collide
/// with the closing `>` of an angle-bracket type application (`Quantized<..., f>`).
fn formula_has_top_level_gt(f: &Formula) -> bool {
    match f.kind {
        FormulaKind::Binary => {
            f.op == ">" || f.args.iter().any(formula_has_top_level_gt)
        }
        FormulaKind::Unary => f.args.iter().any(formula_has_top_level_gt),
        FormulaKind::Quant => {
            f.bound_op == ">"
                || f.bound.as_deref().is_some_and(formula_has_top_level_gt)
                || f.args.iter().any(formula_has_top_level_gt)
        }
        _ => false,
    }
}

fn format_type_arg(t: &TypeExpr) -> String {
    let s = format_type(t);
    match t.kind {
        TypeKind::Name if t.args.is_empty() => s,
        TypeKind::Lit
        | TypeKind::Paren
        | TypeKind::Prop
        | TypeKind::SProp
        | TypeKind::Refine
        | TypeKind::Cap
        | TypeKind::App => s,
        TypeKind::Universe if t.universe == 0 => s,
        _ => format!("({s})"),
    }
}

fn format_row(r: &Row) -> String {
    match r.kind {
        RowKind::Empty => return "∅".to_owned(),
        RowKind::Var => return r.name.clone(),
        RowKind::Set => {}
    }
    let parts: Vec<String> = r
        .items
        .iter()
        .map(|item| {
            if item.args.is_empty() {
                item.name.clone()
            } else {
                let args: Vec<String> = item.args.iter().map(format_type).collect();
                format!("{}<{}>", item.name, args.join(", "))
            }
        })
        .collect();
    let mut s = format!("{{{}", parts.join(", "));
    if !r.tail.is_empty() {
        if !parts.is_empty() {
            s.push(' ');
        }
        s.push_str("| ");
        s.push_str(&r.tail);
    }
    s.push('}');
    s
}

fn format_grade(g: &GradeExpr) -> String {
    format_grade_prec(g, 0)
}

fn format_grade_prec(g: &GradeExpr, min: u8) -> String {
    match g.kind {
        GradeKind::Int => g.value.to_string(),
        GradeKind::Var => g.name.clone(),
        GradeKind::Inf => "ω".to_owned(),
        GradeKind::Add | GradeKind::Mul | GradeKind::Sub => {
            let (op, prec) = match g.kind {
                GradeKind::Mul => ("*", 2u8),
                GradeKind::Sub => ("-", 1u8),
                _ => ("+", 1u8),
            };
            if g.args.len() == 2 {
                let s = format!(
                    "{} {op} {}",
                    format_grade_prec(&g.args[0], prec),
                    format_grade_prec(&g.args[1], prec + 1)
                );
                if prec < min {
                    return format!("({s})");
                }
                return s;
            }
            "0".to_owned()
        }
        GradeKind::Ceil => {
            let term = g.term.as_deref().map_or("()".to_owned(), format_inline);
            format!("⌈{term}⌉")
        }
        GradeKind::Min | GradeKind::Max => {
            let name = if g.kind == GradeKind::Max {
                "max"
            } else {
                "min"
            };
            if g.args.len() == 2 {
                return format!(
                    "{name}({}, {})",
                    format_grade(&g.args[0]),
                    format_grade(&g.args[1])
                );
            }
            "0".to_owned()
        }
    }
}

/// Renders an expression that carries no comments of its own.
pub fn format_inline(e: &Expr) -> String {
    let mut pr = Printer {
        buf: String::new(),
        comments: &[],
        next: 0,
        src: &[],
        tail: usize::MAX,
    };
    pr.expr(e, 0, 0)
}

fn format_contract(c: &Contract) -> String {
    let head = c.kind.as_str();
    match c.kind {
        ContractKind::Requires | ContractKind::Ensures => {
            let pred = c.pred.as_ref().map_or(String::new(), ToString::to_string);
            format!("{head} {pred}")
        }
        ContractKind::Decreases | ContractKind::TerminationBy => {
            let term = c.term.as_ref().map_or("()".to_owned(), format_inline);
            format!("{head} {term}")
        }
        ContractKind::DecreasingBy => format!("{head} {}", format_tactics(&c.tactics)),
        ContractKind::Allocation | ContractKind::Stack => {
            let g = c.grade.as_ref().map_or("0".to_owned(), format_grade);
            format!("{head} ≤ {g}")
        }
        ContractKind::Flow => {
            if let Some(flow) = &c.flow {
                format!("{head} {{ {} }}", flow.format_text())
            } else {
                format!("{head} {{ {} }}", c.text)
            }
        }
        ContractKind::ConstantTime => {
            let term = c.term.as_ref().map_or("()".to_owned(), format_inline);
            format!("{head}({term})")
        }
        ContractKind::ProofBudget | ContractKind::Solver => format!("{head} {}", c.text),
        ContractKind::NoRace | ContractKind::NoSyscall | ContractKind::NoAlloc => head.to_owned(),
    }
}

fn format_tactics(ts: &[Tactic]) -> String {
    if ts.is_empty() {
        return "{ }".to_owned();
    }
    let parts: Vec<String> = ts
        .iter()
        .map(|t| {
            let mut s = t.name.clone();
            for a in &t.args {
                s.push(' ');
                s.push_str(a);
            }
            for term in &t.terms {
                s.push_str(" (");
                s.push_str(&format_inline(term));
                s.push(')');
            }
            s
        })
        .collect();
    format!("{{ {} }}", parts.join("; "))
}

fn format_pattern(p: &Pattern) -> String {
    match p.kind {
        PatternKind::Tuple => {
            let parts: Vec<String> = p.args.iter().map(format_pattern).collect();
            format!("({})", parts.join(", "))
        }
        PatternKind::Literal => match p.lit {
            LitKind::String => quote_string(&p.name),
            LitKind::Char => quote_char(&p.name),
            _ => p.name.clone(),
        },
        PatternKind::Wildcard => "_".to_owned(),
        _ => {
            let mut s = p.name.clone();
            for a in &p.args {
                s.push(' ');
                s.push_str(&format_pattern_arg(a));
            }
            s
        }
    }
}

fn format_pattern_arg(p: &Pattern) -> String {
    let s = format_pattern(p);
    if (!p.args.is_empty() && p.kind != PatternKind::Tuple)
        || (p.kind == PatternKind::Literal && p.name.starts_with('-'))
    {
        format!("({s})")
    } else {
        s
    }
}

fn expr_prec(e: &Expr) -> u8 {
    match e.kind {
        ExprKind::Let
        | ExprKind::If
        | ExprKind::Match
        | ExprKind::Lambda
        | ExprKind::By
        | ExprKind::Region
        | ExprKind::Block
        | ExprKind::Handle
        | ExprKind::Throw
        | ExprKind::Drop
        | ExprKind::Tick
        | ExprKind::Synchronous
        | ExprKind::Resume
        | ExprKind::Bind
        | ExprKind::Assume => 1,
        ExprKind::Op => infix_prec(&e.name).unwrap_or(5),
        ExprKind::Unary | ExprKind::Inl | ExprKind::Inr | ExprKind::Pure => 7,
        ExprKind::App | ExprKind::As | ExprKind::Cast | ExprKind::Perform => 8,
        ExprKind::Type if !is_atom_expr(e) => 8,
        _ => 10,
    }
}

fn is_atom_expr(e: &Expr) -> bool {
    match e.kind {
        ExprKind::Ident
        | ExprKind::Lit
        | ExprKind::Tuple
        | ExprKind::Refl
        | ExprKind::Atomic
        | ExprKind::Comptime
        | ExprKind::Quote
        | ExprKind::Field
        | ExprKind::Record
        | ExprKind::TypeArg => true,
        ExprKind::Type => e
            .ty
            .as_ref()
            .is_some_and(|t| t.kind != TypeKind::Universe || t.universe == 0),
        _ => false,
    }
}

pub(crate) fn quote_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn quote_char(s: &str) -> String {
    let mut chars = s.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        if ch == '\'' {
            return "'\\''".to_owned();
        }
        let q = quote_string(&ch.to_string());
        let inner = &q[1..q.len() - 1];
        return format!("'{}'", inner.replace("\\\"", "\""));
    }
    format!("'{s}'")
}

fn is_chain_link(e: &Expr) -> bool {
    e.kind == ExprKind::Let
        && e.body.is_some()
        && e.value
            .as_deref()
            .is_some_and(|v| v.kind != ExprKind::Block)
}

fn is_let_chain(e: &Expr) -> bool {
    is_chain_link(e) && e.body.as_deref().is_some_and(is_chain_link)
}
