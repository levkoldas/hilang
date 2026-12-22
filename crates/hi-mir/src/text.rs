//! Canonical, lossless MIR/LIR text printer, parser, and BLAKE2b-256 content
//! hashing (`Function::hash`).

use std::fmt::Write as _;

use hi_hash::Hash;
use smallvec::SmallVec;

use crate::types::{
    Block, CConv, Class, Cond, Facts, Function, Inst, MirError, Module, Opcode, PhiArg, Term,
    TermKind, Value,
};

impl Function {
    /// Renders this function in its canonical, lossless MIR text representation.
    pub fn to_mir_text(&self) -> String {
        format_function(self)
    }

    /// Computes the BLAKE2b-256 content address of this function's canonical text.
    pub fn hash(&self) -> Hash {
        let text = format_function(self);
        Hash::bytes(text.as_bytes())
    }
}

/// Formats a whole module as canonical MIR text.
pub fn format_module(m: &Module) -> String {
    let mut out = String::new();
    for (i, f) in m.functions.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        append_function(&mut out, f);
    }
    out
}

/// Formats one function as canonical MIR text.
pub fn format_function(f: &Function) -> String {
    let mut out = String::with_capacity(256 + f.blocks.len() * 128);
    append_function(&mut out, f);
    out
}

pub fn format_header(f: &Function) -> String {
    let mut out = String::with_capacity(128);
    append_header(&mut out, f);
    out
}

pub fn format_block(b: &Block) -> String {
    let mut out = String::with_capacity(128);
    append_block(&mut out, b);
    out
}

fn append_quoted(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn append_val(out: &mut String, v: Value) {
    match v {
        Value::None => out.push('_'),
        Value::VReg(id) => {
            let _ = write!(out, "v{id}");
        }
        Value::Imm(imm) => {
            let _ = write!(out, "#{}", imm as i64);
        }
        Value::StackSlot(off) => {
            let _ = write!(out, "[sp+{off}]");
        }
    }
}

fn append_i32_list(out: &mut String, xs: &[i32]) {
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
}

fn append_header(out: &mut String, f: &Function) {
    out.push_str("func ");
    append_quoted(out, &f.name);
    out.push_str(" (");
    for (i, c) in f.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(c.as_str());
    }
    out.push_str(") -> ");
    out.push_str(f.result.as_str());
    if let Some(cc) = &f.c {
        out.push_str(" cabi locs=[");
        append_i32_list(out, &cc.locs);
        let _ = write!(out, " stack={}", cc.stack);
        out.push_str(" results=[");
        append_i32_list(out, &cc.results);
        let _ = write!(out, " retbuf={} vec={}", cc.ret_buf, cc.vector_args);
        if !cc.symbol.is_empty() {
            out.push_str(" sym=");
            append_quoted(out, &cc.symbol);
        }
    }
    let facts = &f.facts;
    let _ = write!(
        out,
        "\nfacts pure={} open={} effects=[",
        facts.pure, facts.open_row
    );
    for (i, e) in facts.effects.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_quoted(out, e);
    }
    out.push_str("] slots={");
    for (i, (k, v)) in facts.evidence_slots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_quoted(out, k);
        let _ = write!(out, ":{v}");
    }
    out.push_str("} const=");
    match facts.constant {
        None => out.push('_'),
        Some(c) => {
            let _ = write!(out, "{c}");
        }
    }
    out.push_str(" cold=[");
    append_i32_list(out, &facts.cold_paths);
    out.push_str(" secret=[");
    append_i32_list(out, &facts.secret);
    out.push_str(" flowsecret=[");
    append_i32_list(out, &facts.flow_secret);
    let _ = writeln!(
        out,
        " noalloc={} size={}",
        facts.no_alloc, facts.size_budget
    );
}

fn append_block(out: &mut String, b: &Block) {
    out.push_str("block ");
    append_quoted(out, &b.label);
    if b.cold {
        out.push_str(" cold");
    }
    if b.hot {
        out.push_str(" hot");
    }
    out.push_str(":\n");
    for inst in &b.insts {
        out.push_str("  ");
        out.push_str(inst.op.as_str());
        if inst.cmp != Cond::NZ {
            out.push('.');
            out.push_str(inst.cmp.as_str());
        }
        out.push(' ');
        append_val(out, inst.dst);
        out.push(' ');
        append_val(out, inst.a);
        out.push(' ');
        append_val(out, inst.b);
        out.push(' ');
        append_val(out, inst.c);
        out.push(' ');
        append_val(out, inst.d);
        if !inst.target.is_empty() {
            out.push_str(" @");
            append_quoted(out, &inst.target);
        }
        if !inst.args.is_empty() {
            out.push_str(" (");
            for (i, &v) in inst.args.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                append_val(out, v);
            }
            out.push(')');
        }
        if let Some(phi) = &inst.phi {
            out.push_str(" [");
            for (i, arg) in phi.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                append_quoted(out, &arg.pred);
                out.push_str(": ");
                append_val(out, arg.value);
            }
            out.push(']');
        }
        out.push('\n');
    }
    match b.term.kind {
        TermKind::Return => {
            out.push_str("  ret ");
            append_val(out, b.term.value);
        }
        TermKind::Exit => {
            out.push_str("  exit ");
            append_val(out, b.term.value);
        }
        TermKind::Branch => {
            out.push_str("  br ");
            append_quoted(out, &b.term.then_label);
        }
        TermKind::If => {
            out.push_str("  if.");
            out.push_str(b.term.cmp.as_str());
            out.push(' ');
            append_val(out, b.term.a);
            out.push(' ');
            append_val(out, b.term.b);
            out.push(' ');
            append_quoted(out, &b.term.then_label);
            out.push(' ');
            append_quoted(out, &b.term.else_label);
        }
    }
    out.push('\n');
}

fn append_function(out: &mut String, f: &Function) {
    append_header(out, f);
    for b in &f.blocks {
        append_block(out, b);
    }
}

// ---------------------------------------------------------------------------
// Parser (`parse_function`)
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    s: &'a str,
}

impl<'a> Cursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { s }
    }

    fn skip_spaces(&mut self) {
        self.s = self.s.trim_start_matches([' ', '\t']);
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if let Some(rest) = self.s.strip_prefix(prefix) {
            self.s = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, prefix: &str) -> Result<(), MirError> {
        if self.eat(prefix) {
            Ok(())
        } else {
            Err(MirError::msg(format!(
                "mir parse: expected {prefix:?} near {:?}",
                &self.s[..self.s.len().min(32)]
            )))
        }
    }

    fn parse_quoted(&mut self) -> Result<String, MirError> {
        self.expect("\"")?;
        let mut out = String::new();
        let mut chars = self.s.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => {
                    self.s = chars.as_str();
                    return Ok(out);
                }
                '\\' => {
                    let esc = chars
                        .next()
                        .ok_or_else(|| MirError::msg("mir parse: unterminated escape"))?;
                    match esc {
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            if chars.next() != Some('{') {
                                return Err(MirError::msg("mir parse: bad unicode escape"));
                            }
                            let mut hex = String::new();
                            for h in chars.by_ref() {
                                if h == '}' {
                                    break;
                                }
                                hex.push(h);
                            }
                            let code = u32::from_str_radix(&hex, 16)
                                .map_err(|_| MirError::msg("mir parse: bad unicode hex"))?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| MirError::msg("mir parse: invalid char"))?;
                            out.push(ch);
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        Err(MirError::msg("mir parse: unterminated quoted string"))
    }

    fn parse_token(&mut self) -> &'a str {
        self.skip_spaces();
        let end = self
            .s
            .find(|c: char| c.is_ascii_whitespace() || matches!(c, ')' | ']' | ',' | '}'))
            .unwrap_or(self.s.len());
        let tok = &self.s[..end];
        self.s = &self.s[end..];
        tok
    }

    fn parse_val(&mut self) -> Result<Value, MirError> {
        self.skip_spaces();
        if self.eat("_") {
            return Ok(Value::None);
        }
        if self.eat("v") {
            let tok = self.parse_token();
            let id: u32 = tok
                .parse()
                .map_err(|_| MirError::msg(format!("mir parse: bad vreg {tok:?}")))?;
            return Ok(Value::VReg(id));
        }
        if self.eat("#") {
            let tok = self.parse_token();
            let v: i64 = tok
                .parse()
                .map_err(|_| MirError::msg(format!("mir parse: bad imm {tok:?}")))?;
            return Ok(Value::Imm(v as u64));
        }
        if self.eat("[sp+") {
            let end = self
                .s
                .find(']')
                .ok_or_else(|| MirError::msg("mir parse: unterminated stack slot"))?;
            let off: u32 = self.s[..end]
                .parse()
                .map_err(|_| MirError::msg("mir parse: bad stack slot"))?;
            self.s = &self.s[end + 1..];
            return Ok(Value::StackSlot(off));
        }
        Err(MirError::msg(format!(
            "mir parse: expected value near {:?}",
            &self.s[..self.s.len().min(24)]
        )))
    }

    fn parse_i32_list(&mut self) -> Result<Vec<i32>, MirError> {
        self.expect("[")?;
        let mut out = Vec::new();
        if self.eat("]") {
            return Ok(out);
        }
        loop {
            let tok = self.parse_token();
            let v: i32 = tok
                .parse()
                .map_err(|_| MirError::msg(format!("mir parse: bad int {tok:?}")))?;
            out.push(v);
            if self.eat("]") {
                return Ok(out);
            }
            self.expect(",")?;
        }
    }

    fn parse_bool(&mut self) -> Result<bool, MirError> {
        match self.parse_token() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(MirError::msg(format!("mir parse: bad bool {other:?}"))),
        }
    }
}

/// Parses a function previously emitted by [`format_function`].
pub fn parse_function(text: &str) -> Result<Function, MirError> {
    let mut lines = text.lines().peekable();
    let header_line = lines
        .next()
        .ok_or_else(|| MirError::msg("mir parse: empty function text"))?;
    let mut c = Cursor::new(header_line);
    c.expect("func ")?;
    let name = c.parse_quoted()?;
    c.skip_spaces();
    c.expect("(")?;
    let mut params = Vec::new();
    c.skip_spaces();
    if !c.eat(")") {
        loop {
            let tok = c.parse_token();
            params.push(match tok {
                "int" => Class::Int,
                "float" => Class::Float,
                other => return Err(MirError::msg(format!("mir parse: bad class {other:?}"))),
            });
            c.skip_spaces();
            if c.eat(")") {
                break;
            }
            c.expect(",")?;
        }
    }
    c.skip_spaces();
    c.expect("->")?;
    let result = match c.parse_token() {
        "int" => Class::Int,
        "float" => Class::Float,
        other => return Err(MirError::msg(format!("mir parse: bad result class {other:?}"))),
    };
    c.skip_spaces();
    let cc = if c.eat("cabi locs=") {
        let locs = c.parse_i32_list()?;
        c.skip_spaces();
        c.expect("stack=")?;
        let stack: i32 = c
            .parse_token()
            .parse()
            .map_err(|_| MirError::msg("mir parse: bad cabi stack"))?;
        c.skip_spaces();
        c.expect("results=")?;
        let results = c.parse_i32_list()?;
        c.skip_spaces();
        c.expect("retbuf=")?;
        let ret_buf: i32 = c
            .parse_token()
            .parse()
            .map_err(|_| MirError::msg("mir parse: bad cabi retbuf"))?;
        c.skip_spaces();
        c.expect("vec=")?;
        let vector_args: i32 = c
            .parse_token()
            .parse()
            .map_err(|_| MirError::msg("mir parse: bad cabi vec"))?;
        c.skip_spaces();
        let symbol = if c.eat("sym=") {
            c.parse_quoted()?
        } else {
            String::new()
        };
        Some(CConv {
            locs,
            stack,
            results,
            ret_buf,
            vector_args,
            symbol,
        })
    } else {
        None
    };

    let facts_line = lines
        .next()
        .ok_or_else(|| MirError::msg("mir parse: missing facts line"))?;
    let facts = parse_facts_line(facts_line)?;

    let mut blocks = Vec::new();
    while let Some(line) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        let mut bc = Cursor::new(line);
        bc.expect("block ")?;
        let label = bc.parse_quoted()?;
        let mut cold = false;
        let mut hot = false;
        loop {
            bc.skip_spaces();
            if bc.eat("cold") {
                cold = true;
            } else if bc.eat("hot") {
                hot = true;
            } else {
                break;
            }
        }
        bc.expect(":")?;
        let mut blk = Block {
            label,
            insts: Vec::new(),
            term: Term::default(),
            cold,
            hot,
        };
        let mut got_term = false;
        for bline in lines.by_ref() {
            let trimmed = bline.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(term) = try_parse_term(trimmed)? {
                blk.term = term;
                got_term = true;
                break;
            }
            blk.insts.push(parse_inst_line(trimmed)?);
        }
        if !got_term {
            return Err(MirError::msg(format!(
                "mir parse: block {:?} missing terminator",
                blk.label
            )));
        }
        blocks.push(blk);
    }

    Ok(Function {
        name,
        params,
        result,
        c: cc,
        blocks,
        facts,
        ..Function::default()
    })
}

fn parse_facts_line(line: &str) -> Result<Facts, MirError> {
    let mut c = Cursor::new(line);
    c.expect("facts pure=")?;
    let pure = c.parse_bool()?;
    c.skip_spaces();
    c.expect("open=")?;
    let open_row = c.parse_bool()?;
    c.skip_spaces();
    c.expect("effects=[")?;
    let mut effects = Vec::new();
    if !c.eat("]") {
        loop {
            effects.push(c.parse_quoted()?);
            if c.eat("]") {
                break;
            }
            c.expect(",")?;
        }
    }
    c.skip_spaces();
    c.expect("slots={")?;
    let mut evidence_slots = std::collections::BTreeMap::new();
    if !c.eat("}") {
        loop {
            let k = c.parse_quoted()?;
            c.expect(":")?;
            let v: i32 = c
                .parse_token()
                .parse()
                .map_err(|_| MirError::msg("mir parse: bad slot index"))?;
            evidence_slots.insert(k, v);
            if c.eat("}") {
                break;
            }
            c.expect(",")?;
        }
    }
    c.skip_spaces();
    c.expect("const=")?;
    let constant = if c.eat("_") {
        None
    } else {
        let tok = c.parse_token();
        let v: u64 = tok
            .parse()
            .map_err(|_| MirError::msg(format!("mir parse: bad const {tok:?}")))?;
        Some(v)
    };
    c.skip_spaces();
    c.expect("cold=")?;
    let cold_paths = c.parse_i32_list()?;
    c.skip_spaces();
    c.expect("secret=")?;
    let secret = c.parse_i32_list()?;
    c.skip_spaces();
    c.expect("flowsecret=")?;
    let flow_secret = c.parse_i32_list()?;
    c.skip_spaces();
    c.expect("noalloc=")?;
    let no_alloc = c.parse_bool()?;
    c.skip_spaces();
    c.expect("size=")?;
    let size_budget: usize = c
        .parse_token()
        .parse()
        .map_err(|_| MirError::msg("mir parse: bad size budget"))?;

    Ok(Facts {
        pure,
        effects,
        evidence_slots,
        open_row,
        constant,
        cold_paths,
        secret,
        flow_secret,
        no_alloc,
        size_budget,
    })
}

fn try_parse_term(line: &str) -> Result<Option<Term>, MirError> {
    let mut c = Cursor::new(line);
    if c.eat("ret ") {
        return Ok(Some(Term::ret(c.parse_val()?)));
    }
    if c.eat("exit ") {
        return Ok(Some(Term::exit(c.parse_val()?)));
    }
    if c.eat("br ") {
        return Ok(Some(Term::branch(c.parse_quoted()?)));
    }
    if c.eat("if.") {
        let cond_tok = c.parse_token();
        let cmp = Cond::from_name(cond_tok)
            .ok_or_else(|| MirError::msg(format!("mir parse: bad cond {cond_tok:?}")))?;
        let a = c.parse_val()?;
        let b = c.parse_val()?;
        c.skip_spaces();
        let then_label = c.parse_quoted()?;
        c.skip_spaces();
        let else_label = c.parse_quoted()?;
        return Ok(Some(Term::if_branch(cmp, a, b, then_label, else_label)));
    }
    Ok(None)
}

fn parse_inst_line(line: &str) -> Result<Inst, MirError> {
    let mut c = Cursor::new(line);
    let head = c.parse_token();
    let (op, cmp) = if let Some(op) = Opcode::from_name(head) {
        (op, Cond::NZ)
    } else if let Some((op_s, cmp_s)) = head.rsplit_once('.') {
        let op = Opcode::from_name(op_s)
            .ok_or_else(|| MirError::msg(format!("mir parse: unknown op {op_s:?}")))?;
        let cmp = Cond::from_name(cmp_s)
            .ok_or_else(|| MirError::msg(format!("mir parse: unknown cond {cmp_s:?}")))?;
        (op, cmp)
    } else {
        return Err(MirError::msg(format!("mir parse: unknown op {head:?}")));
    };
    let dst = c.parse_val()?;
    let a = c.parse_val()?;
    let b = c.parse_val()?;
    let cv = c.parse_val()?;
    let d = c.parse_val()?;
    c.skip_spaces();
    let target = if c.eat("@") {
        c.parse_quoted()?
    } else {
        String::new()
    };
    c.skip_spaces();
    let mut args = SmallVec::new();
    if c.eat("(") {
        c.skip_spaces();
        if !c.eat(")") {
            loop {
                args.push(c.parse_val()?);
                c.skip_spaces();
                if c.eat(")") {
                    break;
                }
            }
        }
    }
    c.skip_spaces();
    let phi = if c.eat("[") {
        let mut p = Vec::new();
        c.skip_spaces();
        if !c.eat("]") {
            loop {
                c.skip_spaces();
                let pred = c.parse_quoted()?;
                c.expect(": ")?;
                let value = c.parse_val()?;
                p.push(PhiArg { pred, value });
                c.skip_spaces();
                if c.eat("]") {
                    break;
                }
                c.expect(",")?;
            }
        }
        Some(Box::new(p))
    } else {
        None
    };
    Ok(Inst {
        op,
        cmp,
        dst,
        a,
        b,
        c: cv,
        d,
        target,
        args,
        phi,
        pos: 0,
        scope: 0,
    })
}
