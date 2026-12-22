//! HILANG watch/REPL expression evaluator, breakpoint hit conditions, and logpoint templates.
//!
//! Evaluates HILANG expressions over a stopped frame's variable environment:
//! - Checked arithmetic (`+`, `-`, `*`, `/`, `%`, `**`) and wrapping (`+%`, `-%`, `*%`)
//! - Bitwise ops (`<<`, `>>`, `&`, `|`, `^`)
//! - Comparisons (`=`, `≡`, `≠`, `<`, `≤`, `>`, `≥` plus C spellings `==`, `!=`, `<=`, `>=`)
//! - Short-circuiting boolean logic (`&&`/`∧`, `||`/`∨`, `=>`, `!`/`¬`)
//! - String concatenation (`++`), `if ... then ... else ...`, parentheses, literals, and variable lookup

use std::fmt;

use hi_hash::Hash;
use hi_syntax::{Expr, ExprKind, LitKind};

/// Typed debugger runtime value.
#[derive(Debug, Clone, PartialEq)]
pub enum DVal {
    Int(i64),
    Bool(bool),
    Float(f64),
    Char(char),
    String(String),
    /// A value of another HILANG type represented by its raw 64-bit machine word.
    Word {
        raw: u64,
        ty: String,
    },
}

impl DVal {
    /// Returns the HILANG type name of this value.
    #[must_use]
    pub fn type_name(&self) -> &str {
        match self {
            Self::Int(_) => "Int",
            Self::Bool(_) => "Bool",
            Self::Float(_) => "Float",
            Self::Char(_) => "Char",
            Self::String(_) => "String",
            Self::Word { ty, .. } => ty.as_str(),
        }
    }

    /// Converts a raw 64-bit machine word of HILANG type `ty` into a [`DVal`].
    pub fn from_word(
        word: u64,
        ty: &str,
        read_str: Option<&dyn Fn(u64) -> Result<String, String>>,
    ) -> Result<Self, String> {
        match base_type(ty) {
            "" | "Int" | "Nat" => Ok(Self::Int(word as i64)),
            "Bool" => {
                if word > 1 {
                    return Err(format!("{word:#x} is not a Bool"));
                }
                Ok(Self::Bool(word == 1))
            }
            "Char" => {
                let c = u32::try_from(word)
                    .ok()
                    .and_then(char::from_u32)
                    .unwrap_or('\u{FFFD}');
                Ok(Self::Char(c))
            }
            "Float" => Ok(Self::Float(f64::from_bits(word))),
            "String" => match read_str {
                Some(f) => Ok(Self::String(f(word)?)),
                None => Ok(Self::Word {
                    raw: word,
                    ty: ty.to_owned(),
                }),
            },
            _ => Ok(Self::Word {
                raw: word,
                ty: ty.to_owned(),
            }),
        }
    }

    /// Encodes `self` as a 64-bit machine word compatible with variable type `ty`.
    pub fn to_word(&self, ty: &str) -> Result<u64, String> {
        let want = base_type(ty);
        match (self, want) {
            (Self::Int(n), "" | "Int") => Ok(*n as u64),
            (Self::Int(n), "Nat") => {
                if *n < 0 {
                    return Err(format!("{n} is not a Nat"));
                }
                Ok(*n as u64)
            }
            (Self::Bool(b), "Bool") => Ok(u64::from(*b)),
            (Self::Char(c), "Char") => Ok(*c as u64),
            (Self::Float(f), "Float") => Ok(f.to_bits()),
            _ => Err(format!(
                "cannot store a {} in a variable of type {ty}",
                self.type_name()
            )),
        }
    }
}

impl fmt::Display for DVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(n) => write!(f, "{n}"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Float(x) => write!(f, "{x}"),
            Self::Char(c) => write!(f, "{c:?}"),
            Self::String(s) => write!(f, "{s:?}"),
            Self::Word { raw, .. } => write!(f, "{raw:#x}"),
        }
    }
}

/// Extracts the base head type from a possibly refined HILANG type string.
/// For example, `"{v : Int | v ≥ 1}"` -> `"Int"`.
#[must_use]
pub fn base_type(mut ty: &str) -> &str {
    if ty.starts_with('{')
        && let Some((_, rest)) = ty.split_once(':')
    {
        ty = rest.split_once('|').map_or(rest, |(lhs, _)| lhs);
    }
    let trimmed = ty.trim();
    trimmed.split_once(' ').map_or(trimmed, |(head, _)| head)
}

/// Callback resolving a variable name inside the current stack frame.
/// Returns `Ok(Some(val))` if found, `Ok(None)` if absent, or `Err(msg)` if unavailable/erased.
pub type ScopeResolver<'a> = &'a dyn Fn(&str) -> Result<Option<DVal>, String>;

/// Respells C comparison operators (`==`, `!=`, `<=`, `>=`) to HILANG operators
/// outside string and character literals.
fn respell_c_operators(expr: &str) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
            out.push_str(&expr[start..i]);
            continue;
        }
        let next_quote = expr[i..]
            .find(['"', '\''])
            .map_or(bytes.len(), |off| i + off);
        let seg = &expr[i..next_quote];
        let replaced = seg
            .replace("==", "=")
            .replace("!=", "≠")
            .replace("<=", "≤")
            .replace(">=", "≥");
        out.push_str(&replaced);
        i = next_quote;
    }
    out
}

/// Parses `expr` as a HILANG expression using `hi-syntax`.
pub fn parse_expr(expr: &str) -> Result<Expr, String> {
    let respelled = respell_c_operators(expr);
    let src = format!("module dap::eval where\n  fn it : Int = {respelled}\n");
    let file = hi_syntax::parse(src.as_bytes(), Hash::bytes(src.as_bytes())).map_err(|errs| {
        if let Some(first) = errs.0.first() {
            format!("{expr:?}: {}", first.message)
        } else {
            format!("{expr:?}: syntax error")
        }
    })?;
    if file.decls.len() != 1 {
        return Err(format!("{expr:?} is not an expression"));
    }
    file.decls
        .into_iter()
        .next()
        .and_then(|d| d.body)
        .ok_or_else(|| format!("{expr:?} is not an expression"))
}

/// Parses and evaluates `expr` in `scope`.
pub fn eval_string(expr: &str, scope: ScopeResolver<'_>) -> Result<DVal, String> {
    let ast = parse_expr(expr)?;
    eval_expr(&ast, scope)
}

/// Evaluates a parsed HILANG expression `expr` in `scope`.
pub fn eval_expr(expr: &Expr, scope: ScopeResolver<'_>) -> Result<DVal, String> {
    match expr.kind {
        ExprKind::Lit => eval_literal(expr),
        ExprKind::Ident => match scope(&expr.name) {
            Ok(Some(v)) => Ok(v),
            Ok(None) => Err(format!("{} is not a variable of the frame", expr.name)),
            Err(e) => Err(format!("{}: {e}", expr.name)),
        },
        ExprKind::Tuple | ExprKind::Block if expr.args.len() == 1 => {
            eval_expr(&expr.args[0], scope)
        }
        ExprKind::If => {
            let cond = expr
                .value
                .as_deref()
                .ok_or_else(|| "malformed if expression".to_owned())?;
            let then_b = expr
                .then_branch
                .as_deref()
                .ok_or_else(|| "malformed if expression".to_owned())?;
            let else_b = expr
                .else_branch
                .as_deref()
                .ok_or_else(|| "malformed if expression".to_owned())?;
            if eval_bool(cond, scope)? {
                eval_expr(then_b, scope)
            } else {
                eval_expr(else_b, scope)
            }
        }
        ExprKind::Unary => {
            let inner = expr
                .value
                .as_deref()
                .ok_or_else(|| format!("malformed unary {}", expr.name))?;
            let v = eval_expr(inner, scope)?;
            match (expr.name.as_str(), v) {
                ("-", DVal::Int(n)) => n
                    .checked_neg()
                    .map(DVal::Int)
                    .ok_or_else(|| "integer overflow".to_owned()),
                ("-", DVal::Float(x)) => Ok(DVal::Float(-x)),
                ("¬" | "!", DVal::Bool(b)) => Ok(DVal::Bool(!b)),
                (op, other) => Err(format!(
                    "{op} does not apply to a {}",
                    other.type_name()
                )),
            }
        }
        ExprKind::Op => eval_binary_op(expr, scope),
        kind => Err(format!(
            "the debugger does not evaluate a {kind} expression: it evaluates arithmetic, comparisons and logic over the frame's variables"
        )),
    }
}

/// Evaluates `expr` and requires a `Bool` result.
pub fn eval_bool(expr: &Expr, scope: ScopeResolver<'_>) -> Result<bool, String> {
    let v = eval_expr(expr, scope)?;
    match v {
        DVal::Bool(b) => Ok(b),
        other => Err(format!("{other} is a {}, not a Bool", other.type_name())),
    }
}

fn eval_literal(expr: &Expr) -> Result<DVal, String> {
    match expr.lit {
        LitKind::Int => {
            let raw = if expr.text.is_empty() {
                &expr.name
            } else {
                &expr.text
            };
            let cleaned = raw.replace('_', "");
            let n = parse_int_literal(&cleaned)
                .ok_or_else(|| format!("integer literal {cleaned}: invalid integer"))?;
            Ok(DVal::Int(n))
        }
        LitKind::Float => {
            let cleaned = expr.text.replace('_', "");
            let x = cleaned
                .parse::<f64>()
                .map_err(|e| format!("float literal {cleaned}: {e}"))?;
            Ok(DVal::Float(x))
        }
        LitKind::Bool => Ok(DVal::Bool(expr.text == "true" || expr.name == "true")),
        LitKind::String => Ok(DVal::String(expr.text.clone())),
        LitKind::Char => {
            let mut chars = expr.text.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Ok(DVal::Char(c)),
                _ => Err(format!("character literal {:?}", expr.text)),
            }
        }
    }
}

fn parse_int_literal(s: &str) -> Option<i64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok().map(|v| v as i64)
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).ok().map(|v| v as i64)
    } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8).ok().map(|v| v as i64)
    } else {
        s.parse::<i64>().ok()
    }
}

fn eval_binary_op(expr: &Expr, scope: ScopeResolver<'_>) -> Result<DVal, String> {
    let op = expr.name.as_str();
    let lhs_expr = expr
        .fn_expr
        .as_deref()
        .ok_or_else(|| format!("malformed {op}"))?;
    if expr.args.len() != 1 {
        return Err(format!("malformed {op}"));
    }
    let rhs_expr = &expr.args[0];

    // Short-circuiting logical operators.
    match op {
        "&&" | "∧" => {
            let l = eval_bool(lhs_expr, scope)?;
            if !l {
                return Ok(DVal::Bool(false));
            }
            return Ok(DVal::Bool(eval_bool(rhs_expr, scope)?));
        }
        "||" | "∨" => {
            let l = eval_bool(lhs_expr, scope)?;
            if l {
                return Ok(DVal::Bool(true));
            }
            return Ok(DVal::Bool(eval_bool(rhs_expr, scope)?));
        }
        "=>" => {
            let l = eval_bool(lhs_expr, scope)?;
            if !l {
                return Ok(DVal::Bool(true));
            }
            return Ok(DVal::Bool(eval_bool(rhs_expr, scope)?));
        }
        _ => {}
    }

    let l = eval_expr(lhs_expr, scope)?;
    let r = eval_expr(rhs_expr, scope)?;
    let op = if op == "≡" { "=" } else { op };

    match op {
        "=" | "≠" => {
            let eq = eval_equal(&l, &r)?;
            return Ok(DVal::Bool(eq == (op == "=")));
        }
        "<" | "≤" | ">" | "≥" => {
            let ord = eval_compare(&l, &r)?;
            let res = match op {
                "<" => ord.is_lt(),
                "≤" => ord.is_le(),
                ">" => ord.is_gt(),
                "≥" => ord.is_ge(),
                _ => unreachable!(),
            };
            return Ok(DVal::Bool(res));
        }
        "++" => {
            if let (DVal::String(ls), DVal::String(rs)) = (&l, &r) {
                return Ok(DVal::String(format!("{ls}{rs}")));
            }
        }
        _ => {}
    }

    match (&l, &r) {
        (DVal::Int(a), DVal::Int(b)) => eval_int_op(op, *a, *b).map(DVal::Int),
        (DVal::Float(a), DVal::Float(b)) => match op {
            "+" => Ok(DVal::Float(a + b)),
            "-" => Ok(DVal::Float(a - b)),
            "*" => Ok(DVal::Float(a * b)),
            "/" => Ok(DVal::Float(a / b)),
            "**" => Ok(DVal::Float(a.powf(*b))),
            _ => Err(format!("{op} does not apply to a Float and a Float")),
        },
        _ => Err(format!(
            "{op} does not apply to a {} and a {}",
            l.type_name(),
            r.type_name()
        )),
    }
}

fn eval_int_op(op: &str, a: i64, b: i64) -> Result<i64, String> {
    match op {
        "+%" => Ok(a.wrapping_add(b)),
        "-%" => Ok(a.wrapping_sub(b)),
        "*%" => Ok(a.wrapping_mul(b)),
        "+" => a
            .checked_add(b)
            .ok_or_else(|| "integer overflow".to_owned()),
        "-" => a
            .checked_sub(b)
            .ok_or_else(|| "integer overflow".to_owned()),
        "*" => a
            .checked_mul(b)
            .ok_or_else(|| "integer overflow".to_owned()),
        "/" => {
            if b == 0 {
                return Err("division by zero".to_owned());
            }
            a.checked_div(b)
                .ok_or_else(|| "integer overflow".to_owned())
        }
        "%" => {
            if b == 0 {
                return Err("division by zero".to_owned());
            }
            Ok(if a == i64::MIN && b == -1 { 0 } else { a % b })
        }
        "**" => {
            if b < 0 {
                return Err("negative exponent".to_owned());
            }
            let mut res: i64 = 1;
            for _ in 0..b {
                res = res
                    .checked_mul(a)
                    .ok_or_else(|| "integer overflow".to_owned())?;
            }
            Ok(res)
        }
        "<<" => {
            if !(0..=63).contains(&b) {
                return Err(format!("shift by {b}"));
            }
            Ok(a << b)
        }
        ">>" => {
            if !(0..=63).contains(&b) {
                return Err(format!("shift by {b}"));
            }
            Ok(a >> b)
        }
        "&" => Ok(a & b),
        "|" => Ok(a | b),
        "^" => Ok(a ^ b),
        _ => Err(format!("{op} does not apply to Int")),
    }
}

fn eval_equal(l: &DVal, r: &DVal) -> Result<bool, String> {
    match (l, r) {
        (DVal::Int(a), DVal::Int(b)) => Ok(a == b),
        (DVal::Bool(a), DVal::Bool(b)) => Ok(a == b),
        (DVal::Float(a), DVal::Float(b)) => Ok(a == b),
        (DVal::Char(a), DVal::Char(b)) => Ok(a == b),
        (DVal::String(a), DVal::String(b)) => Ok(a == b),
        (DVal::Word { raw: a, ty: ta }, DVal::Word { raw: b, ty: tb }) => {
            if ta != tb {
                return Err(format!("cannot compare a {ta} with a {tb}"));
            }
            Ok(a == b)
        }
        _ => Err(format!(
            "cannot compare a {} with a {}",
            l.type_name(),
            r.type_name()
        )),
    }
}

fn eval_compare(l: &DVal, r: &DVal) -> Result<std::cmp::Ordering, String> {
    match (l, r) {
        (DVal::Int(a), DVal::Int(b)) => Ok(a.cmp(b)),
        (DVal::Char(a), DVal::Char(b)) => Ok(a.cmp(b)),
        (DVal::String(a), DVal::String(b)) => Ok(a.cmp(b)),
        (DVal::Float(a), DVal::Float(b)) => a
            .partial_cmp(b)
            .ok_or_else(|| "cannot order NaN".to_owned()),
        (a, b) if std::mem::discriminant(a) != std::mem::discriminant(b) => Err(format!(
            "cannot order a {} and a {}",
            a.type_name(),
            b.type_name()
        )),
        (a, _) => Err(format!("a {} is not ordered", a.type_name())),
    }
}

/// Breakpoint hit condition (`"n"`, `"= n"`, `"== n"`, `">= n"`, `"> n"`, `"% n"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HitCondition {
    op: HitOp,
    n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HitOp {
    Eq,
    Ge,
    Gt,
    Mod,
}

impl HitCondition {
    /// Parses a hit condition string; returns `Ok(None)` for empty/whitespace.
    pub fn parse(raw: &str) -> Result<Option<Self>, String> {
        let s = raw.trim();
        if s.is_empty() {
            return Ok(None);
        }
        let (op, rest) = if let Some(r) = s.strip_prefix(">=") {
            (HitOp::Ge, r)
        } else if let Some(r) = s.strip_prefix("==") {
            (HitOp::Eq, r)
        } else if let Some(r) = s.strip_prefix('>') {
            (HitOp::Gt, r)
        } else if let Some(r) = s.strip_prefix('=') {
            (HitOp::Eq, r)
        } else if let Some(r) = s.strip_prefix('%') {
            (HitOp::Mod, r)
        } else {
            (HitOp::Eq, s)
        };
        let n = rest.trim().parse::<usize>().ok().filter(|&v| v >= 1).ok_or_else(|| {
            format!(
                "hit condition {raw:?}: expected a positive count, optionally after =, >, >= or %"
            )
        })?;
        Ok(Some(Self { op, n }))
    }

    /// Evaluates whether the 1-based hit count `hits` satisfies this condition.
    #[must_use]
    pub fn holds(&self, hits: usize) -> bool {
        match self.op {
            HitOp::Eq => hits == self.n,
            HitOp::Ge => hits >= self.n,
            HitOp::Gt => hits > self.n,
            HitOp::Mod => hits.is_multiple_of(self.n),
        }
    }
}

/// Parsed logpoint template containing literal text chunks and `{expr}` interpolations.
#[derive(Debug, Clone)]
pub struct LogTemplate {
    text: Vec<String>,
    exprs: Vec<Expr>,
}

impl LogTemplate {
    /// Parses a DAP logpoint message (`{expr}` interpolated, `{{` / `}}` escaped).
    pub fn parse(msg: &str) -> Result<Self, String> {
        let mut text = Vec::new();
        let mut exprs = Vec::new();
        let mut buf = String::new();
        let bytes = msg.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            match bytes[i] {
                b'{' if i + 1 < bytes.len() && bytes[i + 1] == b'{' => {
                    buf.push('{');
                    i += 2;
                }
                b'}' if i + 1 < bytes.len() && bytes[i + 1] == b'}' => {
                    buf.push('}');
                    i += 2;
                }
                b'{' => {
                    let rel_end = msg[i + 1..]
                        .find('}')
                        .ok_or_else(|| format!("log message {msg:?}: unclosed {{"))?;
                    let inner = &msg[i + 1..i + 1 + rel_end];
                    let ast = parse_expr(inner)?;
                    text.push(std::mem::take(&mut buf));
                    exprs.push(ast);
                    i += rel_end + 2;
                }
                _ => {
                    let ch = msg[i..].chars().next().unwrap();
                    buf.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
        text.push(buf);
        Ok(Self { text, exprs })
    }

    /// Renders this logpoint message against `scope`, embedding evaluation errors inline.
    #[must_use]
    pub fn render(&self, scope: ScopeResolver<'_>) -> String {
        let mut out = String::new();
        for (i, expr) in self.exprs.iter().enumerate() {
            out.push_str(&self.text[i]);
            match eval_expr(expr, scope) {
                Ok(DVal::String(s)) => out.push_str(&s),
                Ok(v) => out.push_str(&v.to_string()),
                Err(e) => {
                    out.push('<');
                    out.push_str(&e);
                    out.push('>');
                }
            }
        }
        if let Some(tail) = self.text.last() {
            out.push_str(tail);
        }
        out
    }
}
