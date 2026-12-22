//! Deterministic sandboxed compile-time evaluator (`comptime { e }`).
//!
//! Evaluates pure, closed CORE expressions within `COMPTIME_FUEL` (1M steps) and
//! `COMPTIME_DEPTH` (10,000 frames), then quotes first-order data values back to
//! surface syntax expressions for re-elaboration at the original type.

use std::rc::Rc;

use hi_base::{DetHashMap, Span};
use hi_kernel::ast::{Decl, KernelError, Pattern, PatternKind, Term, TermKind};
use hi_kernel::data_term::CtorInfo;
use hi_syntax::{Expr, ExprKind, LitKind};

pub const COMPTIME_FUEL: usize = 1 << 20;
pub const COMPTIME_DEPTH: usize = 10_000;

#[derive(Clone)]
pub enum CtValue {
    Int(i64),
    Bool(bool),
    Char(u32),
    String(String),
    Unit,
    Ctor { name: String, args: Vec<CtValue> },
    Tuple(Vec<CtValue>),
    Inl(Box<CtValue>),
    Inr(Box<CtValue>),
    Closure { lam: Box<Term>, bind: usize, env: CtEnv },
    Fn { name: String, args: Vec<CtValue> },
    Type,
}

#[derive(Clone, Default)]
pub struct CtEnv {
    node: Option<Rc<CtEnvNode>>,
}

struct CtEnvNode {
    name: String,
    val: CtValue,
    parent: CtEnv,
}

impl CtEnv {
    fn extend(&self, name: String, val: CtValue) -> Self {
        Self {
            node: Some(Rc::new(CtEnvNode {
                name,
                val,
                parent: self.clone(),
            })),
        }
    }

    fn lookup(&self, name: &str) -> Option<&CtValue> {
        let mut cur = self.node.as_deref();
        while let Some(n) = cur {
            if n.name == name {
                return Some(&n.val);
            }
            cur = n.parent.node.as_deref();
        }
        None
    }
}

pub struct CtEval<'a> {
    pub decls: &'a DetHashMap<String, Decl>,
    pub ctors: &'a DetHashMap<String, Term>,
    pub ctor_info: &'a DetHashMap<String, CtorInfo>,
    pub fuel: usize,
}

impl<'a> CtEval<'a> {
    pub fn new(
        decls: &'a DetHashMap<String, Decl>,
        ctors: &'a DetHashMap<String, Term>,
        ctor_info: &'a DetHashMap<String, CtorInfo>,
    ) -> Self {
        Self {
            decls,
            ctors,
            ctor_info,
            fuel: COMPTIME_FUEL,
        }
    }

    pub fn eval(&mut self, t: &Term, env: &CtEnv, depth: usize) -> Result<CtValue, KernelError> {
        if self.fuel == 0 {
            return Err(KernelError::msg(format!(
                "comptime evaluation exceeded {COMPTIME_FUEL} steps"
            )));
        }
        self.fuel -= 1;
        if depth > COMPTIME_DEPTH {
            return Err(KernelError::msg(format!(
                "comptime recursion deeper than {COMPTIME_DEPTH}"
            )));
        }
        if t.is_type() {
            return Ok(CtValue::Type);
        }
        match t.kind {
            TermKind::Lit => match t.name.as_str() {
                "int" | "nat" => {
                    let n = parse_i64(&t.text).unwrap_or(t.value as i64);
                    Ok(CtValue::Int(n))
                }
                "bool" => Ok(CtValue::Bool(t.text == "true")),
                "char" => Ok(CtValue::Char(t.value as u32)),
                "string" => Ok(CtValue::String(t.text.clone())),
                other => Err(KernelError::msg(format!(
                    "comptime cannot evaluate {other} literals"
                ))),
            },
            TermKind::Unit => Ok(CtValue::Unit),
            TermKind::Var => {
                if let Some(v) = env.lookup(&t.name) {
                    return Ok(v.clone());
                }
                self.eval_global(&t.name, depth)
            }
            TermKind::Lam if !t.binds.is_empty() && t.args.len() == 1 => Ok(CtValue::Closure {
                lam: Box::new(t.clone()),
                bind: 0,
                env: env.clone(),
            }),
            TermKind::App if !t.args.is_empty() => {
                let mut f = self.eval(&t.args[0], env, depth + 1)?;
                for a in &t.args[1..] {
                    let v = self.eval(a, env, depth + 1)?;
                    f = self.apply(f, v, depth)?;
                }
                Ok(f)
            }
            TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
                let v = self.eval(&t.args[0], env, depth + 1)?;
                let next = env.extend(t.binds[0].name.clone(), v);
                self.eval(&t.args[1], &next, depth + 1)
            }
            TermKind::If if t.args.len() == 3 => {
                let c = self.eval(&t.args[0], env, depth + 1)?;
                let CtValue::Bool(b) = c else {
                    return Err(KernelError::msg("comptime condition is not a boolean"));
                };
                if b {
                    self.eval(&t.args[1], env, depth + 1)
                } else {
                    self.eval(&t.args[2], env, depth + 1)
                }
            }
            TermKind::Match if !t.args.is_empty() => {
                let s = self.eval(&t.args[0], env, depth + 1)?;
                for c in &t.cases {
                    if let Some(inner) = self.match_pat(c.pattern.as_ref(), &s, env)
                        && let Some(body) = c.body.as_deref()
                    {
                        return self.eval(body, &inner, depth + 1);
                    }
                }
                Err(KernelError::msg(
                    "comptime match has no case for the value",
                ))
            }
            TermKind::Prod => {
                let vals = t
                    .args
                    .iter()
                    .map(|a| self.eval(a, env, depth + 1))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(CtValue::Tuple(vals))
            }
            TermKind::Proj if t.args.len() == 1 => {
                let v = self.eval(&t.args[0], env, depth + 1)?;
                if let CtValue::Tuple(args) = v
                    && t.value >= 1
                    && (t.value as usize) <= args.len()
                {
                    return Ok(args[(t.value - 1) as usize].clone());
                }
                Err(KernelError::msg(format!(
                    "comptime projection .{} of a value that is not a tuple of that size",
                    t.value
                )))
            }
            TermKind::Inl | TermKind::Inr if t.args.len() == 1 => {
                let v = self.eval(&t.args[0], env, depth + 1)?;
                if t.kind == TermKind::Inl {
                    Ok(CtValue::Inl(Box::new(v)))
                } else {
                    Ok(CtValue::Inr(Box::new(v)))
                }
            }
            TermKind::Cast if !t.args.is_empty() => self.eval(&t.args[0], env, depth + 1),
            TermKind::Prim => {
                let args = t
                    .args
                    .iter()
                    .map(|a| self.eval(a, env, depth + 1))
                    .collect::<Result<Vec<_>, _>>()?;
                eval_prim(&t.name, &args)
            }
            TermKind::Perform => Err(KernelError::msg(format!(
                "comptime code is pure: it cannot perform {}",
                t.name
            ))),
            other => Err(KernelError::msg(format!(
                "comptime cannot evaluate a {} term",
                other.as_str()
            ))),
        }
    }

    fn eval_global(&mut self, name: &str, depth: usize) -> Result<CtValue, KernelError> {
        if self.ctors.contains_key(name) {
            return Ok(CtValue::Ctor {
                name: name.to_string(),
                args: Vec::new(),
            });
        }
        if let Some(d) = self.decls.get(name)
            && let Some(body) = d.body.as_deref()
        {
            if d.params.is_empty() {
                return self.eval(body, &CtEnv::default(), depth + 1);
            }
            return Ok(CtValue::Fn {
                name: name.to_string(),
                args: Vec::new(),
            });
        }
        if ct_builtin_arity(name).is_some() {
            return Ok(CtValue::Fn {
                name: name.to_string(),
                args: Vec::new(),
            });
        }
        Err(KernelError::msg(format!(
            "comptime code must be closed: {name} is not a compile-time value"
        )))
    }

    fn apply(&mut self, f: CtValue, a: CtValue, depth: usize) -> Result<CtValue, KernelError> {
        match f {
            CtValue::Ctor { name, mut args } => {
                args.push(a);
                Ok(CtValue::Ctor { name, args })
            }
            CtValue::Closure { lam, bind, env } => {
                let next_env = env.extend(lam.binds[bind].name.clone(), a);
                if bind + 1 < lam.binds.len() {
                    Ok(CtValue::Closure {
                        lam,
                        bind: bind + 1,
                        env: next_env,
                    })
                } else {
                    self.eval(&lam.args[0], &next_env, depth + 1)
                }
            }
            CtValue::Fn { name, mut args } => {
                args.push(a);
                if let Some(d) = self.decls.get(&name) {
                    if args.len() < d.params.len() {
                        return Ok(CtValue::Fn { name, args });
                    }
                    let mut env = CtEnv::default();
                    for (p, v) in d.params.iter().zip(args) {
                        env = env.extend(p.name.clone(), v);
                    }
                    return self.eval(d.body.as_deref().unwrap(), &env, depth + 1);
                }
                if let Some(arity) = ct_builtin_arity(&name) {
                    if args.len() < arity {
                        return Ok(CtValue::Fn { name, args });
                    }
                    return eval_builtin(&name, &args);
                }
                Err(KernelError::msg(format!("comptime cannot call {name}")))
            }
            CtValue::Type => Ok(CtValue::Type),
            _ => Err(KernelError::msg(
                "comptime cannot apply a value that is not a function",
            )),
        }
    }

    fn match_pat(&self, p: Option<&Pattern>, v: &CtValue, env: &CtEnv) -> Option<CtEnv> {
        let Some(p) = p else {
            return Some(env.clone());
        };
        match p.kind {
            PatternKind::Wildcard => Some(env.clone()),
            PatternKind::Var => Some(env.extend(p.name.clone(), v.clone())),
            PatternKind::Literal => match v {
                CtValue::Bool(b) => ((p.lit == "true") == *b).then(|| env.clone()),
                CtValue::Int(n) => (parse_i64(&p.lit) == Some(*n)).then(|| env.clone()),
                CtValue::String(s) => (p.lit == *s).then(|| env.clone()),
                CtValue::Char(c) => {
                    let ch = p.lit.chars().next().map(|r| r as u32);
                    (ch == Some(*c) || p.lit.parse::<u32>().ok() == Some(*c)).then(|| env.clone())
                }
                _ => None,
            },
            PatternKind::Ctor => {
                if matches!(v, CtValue::Unit) {
                    return p.args.is_empty().then(|| env.clone());
                }
                let CtValue::Ctor { name, args } = v else {
                    return None;
                };
                if name != &p.name {
                    return None;
                }
                let slice = if let Some(ci) = self.ctor_info.get(&p.name)
                    && ci.params.len() <= args.len()
                {
                    &args[ci.params.len()..]
                } else {
                    args.as_slice()
                };
                if slice.len() != p.args.len() {
                    return None;
                }
                let mut cur = env.clone();
                for (sub_p, sub_v) in p.args.iter().zip(slice) {
                    cur = self.match_pat(Some(sub_p), sub_v, &cur)?;
                }
                Some(cur)
            }
            PatternKind::Inl => {
                let CtValue::Inl(inner) = v else {
                    return None;
                };
                if p.args.is_empty() {
                    Some(env.clone())
                } else {
                    self.match_pat(Some(&p.args[0]), inner, env)
                }
            }
            PatternKind::Inr => {
                let CtValue::Inr(inner) = v else {
                    return None;
                };
                if p.args.is_empty() {
                    Some(env.clone())
                } else {
                    self.match_pat(Some(&p.args[0]), inner, env)
                }
            }
            PatternKind::Tuple => {
                let CtValue::Tuple(args) = v else {
                    return None;
                };
                if args.len() != p.args.len() {
                    return None;
                }
                let mut cur = env.clone();
                for (sub_p, sub_v) in p.args.iter().zip(args) {
                    cur = self.match_pat(Some(sub_p), sub_v, &cur)?;
                }
                Some(cur)
            }
        }
    }

    pub fn quote(&self, v: &CtValue, span: Span) -> Result<Expr, KernelError> {
        let mk_lit = |lit: LitKind, text: String| {
            let mut e = Expr::empty(ExprKind::Lit, span);
            e.lit = lit;
            e.text = text;
            e
        };
        match v {
            CtValue::Int(n) => Ok(mk_lit(LitKind::Int, n.to_string())),
            CtValue::Bool(b) => Ok(mk_lit(LitKind::Bool, b.to_string())),
            CtValue::Char(c) => {
                let ch = char::from_u32(*c).unwrap_or('\0');
                Ok(mk_lit(LitKind::Char, ch.to_string()))
            }
            CtValue::String(s) => Ok(mk_lit(LitKind::String, s.clone())),
            CtValue::Unit => Ok(mk_lit(LitKind::Int, "()".to_string())),
            CtValue::Inl(inner) => {
                let mut e = Expr::empty(ExprKind::Inl, span);
                e.value = Some(Box::new(self.quote(inner, span)?));
                Ok(e)
            }
            CtValue::Inr(inner) => {
                let mut e = Expr::empty(ExprKind::Inr, span);
                e.value = Some(Box::new(self.quote(inner, span)?));
                Ok(e)
            }
            CtValue::Tuple(args) => {
                let mut e = Expr::empty(ExprKind::Tuple, span);
                e.args = args
                    .iter()
                    .map(|a| self.quote(a, span))
                    .collect::<Result<_, _>>()?;
                Ok(e)
            }
            CtValue::Ctor { name, args } => {
                let mut head = Expr::empty(ExprKind::Ident, span);
                head.name = name.clone();
                let skip = self
                    .ctor_info
                    .get(name)
                    .map_or(0, |ci| ci.params.len() + ci.locals.len());
                let slice = if skip <= args.len() {
                    &args[skip..]
                } else {
                    args.as_slice()
                };
                if slice.is_empty() {
                    return Ok(head);
                }
                let mut app = Expr::empty(ExprKind::App, span);
                app.fn_expr = Some(Box::new(head));
                app.args = slice
                    .iter()
                    .map(|a| self.quote(a, span))
                    .collect::<Result<_, _>>()?;
                Ok(app)
            }
            CtValue::Closure { .. } | CtValue::Fn { .. } | CtValue::Type => Err(KernelError::msg(
                "a comptime result is data (literals, constructors, tuples), not a function or type",
            )),
        }
    }
}

fn ct_equal(a: &CtValue, b: &CtValue) -> bool {
    match (a, b) {
        (CtValue::Int(x), CtValue::Int(y)) => x == y,
        (CtValue::Bool(x), CtValue::Bool(y)) => x == y,
        (CtValue::Char(x), CtValue::Char(y)) => x == y,
        (CtValue::String(x), CtValue::String(y)) => x == y,
        (CtValue::Unit, CtValue::Unit) => true,
        (CtValue::Inl(x), CtValue::Inl(y)) | (CtValue::Inr(x), CtValue::Inr(y)) => ct_equal(x, y),
        (CtValue::Tuple(xs), CtValue::Tuple(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| ct_equal(x, y))
        }
        (
            CtValue::Ctor { name: n1, args: a1 },
            CtValue::Ctor { name: n2, args: a2 },
        ) => n1 == n2 && a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| ct_equal(x, y)),
        _ => false,
    }
}

fn eval_prim(op: &str, args: &[CtValue]) -> Result<CtValue, KernelError> {
    if args.len() != 2 {
        return Err(KernelError::msg(format!(
            "comptime cannot evaluate operator {op}"
        )));
    }
    let (a, b) = (&args[0], &args[1]);
    match op {
        "=" | "==" | "≡" => return Ok(CtValue::Bool(ct_equal(a, b))),
        "≠" | "!=" => return Ok(CtValue::Bool(!ct_equal(a, b))),
        "++" => {
            if let (CtValue::String(x), CtValue::String(y)) = (a, b) {
                return Ok(CtValue::String(format!("{x}{y}")));
            }
        }
        _ => {}
    }
    if let (CtValue::Bool(x), CtValue::Bool(y)) = (a, b) {
        match op {
            "∧" | "&&" => return Ok(CtValue::Bool(*x && *y)),
            "∨" | "||" => return Ok(CtValue::Bool(*x || *y)),
            _ => {}
        }
    }
    let (x, y, is_int) = match (a, b) {
        (CtValue::Int(x), CtValue::Int(y)) => (*x, *y, true),
        (CtValue::Char(x), CtValue::Char(y)) => (*x as i64, *y as i64, false),
        _ => {
            return Err(KernelError::msg(format!(
                "comptime cannot evaluate operator {op} on these operands"
            )));
        }
    };
    match op {
        "<" => return Ok(CtValue::Bool(x < y)),
        "≤" | "<=" => return Ok(CtValue::Bool(x <= y)),
        ">" => return Ok(CtValue::Bool(x > y)),
        "≥" | ">=" => return Ok(CtValue::Bool(x >= y)),
        _ => {}
    }
    if !is_int {
        return Err(KernelError::msg(format!(
            "comptime cannot evaluate operator {op} on characters"
        )));
    }
    match op {
        "+" => x
            .checked_add(y)
            .map(CtValue::Int)
            .ok_or_else(|| KernelError::msg(format!("comptime overflow in {x} + {y}"))),
        "-" => x
            .checked_sub(y)
            .map(CtValue::Int)
            .ok_or_else(|| KernelError::msg(format!("comptime overflow in {x} - {y}"))),
        "*" => x
            .checked_mul(y)
            .map(CtValue::Int)
            .ok_or_else(|| KernelError::msg(format!("comptime overflow in {x} * {y}"))),
        "/" => {
            if y == 0 {
                return Err(KernelError::msg("comptime division by zero"));
            }
            x.checked_div(y)
                .map(CtValue::Int)
                .ok_or_else(|| KernelError::msg(format!("comptime overflow in {x} / {y}")))
        }
        "%" => {
            if y == 0 {
                return Err(KernelError::msg("comptime division by zero"));
            }
            x.checked_rem(y)
                .map(CtValue::Int)
                .ok_or_else(|| KernelError::msg(format!("comptime overflow in {x} % {y}")))
        }
        "+%" => Ok(CtValue::Int(x.wrapping_add(y))),
        "-%" => Ok(CtValue::Int(x.wrapping_sub(y))),
        "*%" => Ok(CtValue::Int(x.wrapping_mul(y))),
        _ => Err(KernelError::msg(format!(
            "comptime cannot evaluate operator {op}"
        ))),
    }
}

fn ct_builtin_arity(name: &str) -> Option<usize> {
    match name {
        "string_len" | "char_code" | "char_of_code" => Some(1),
        "string_byte" | "string_concat" | "string_eq" => Some(2),
        "string_slice" => Some(3),
        _ => None,
    }
}

fn eval_builtin(name: &str, args: &[CtValue]) -> Result<CtValue, KernelError> {
    match (name, args) {
        ("string_len", [CtValue::String(s)]) => Ok(CtValue::Int(s.len() as i64)),
        ("string_byte", [CtValue::String(s), CtValue::Int(i)]) => {
            if *i < 0 || (*i as usize) >= s.len() {
                return Err(KernelError::msg(format!(
                    "comptime string_byte index {i} out of range [0, {})",
                    s.len()
                )));
            }
            Ok(CtValue::Int(s.as_bytes()[*i as usize] as i64))
        }
        ("string_concat", [CtValue::String(a), CtValue::String(b)]) => {
            Ok(CtValue::String(format!("{a}{b}")))
        }
        ("string_slice", [CtValue::String(s), CtValue::Int(lo), CtValue::Int(hi)]) => {
            if *lo < 0 || *hi < *lo || (*hi as usize) > s.len() {
                return Err(KernelError::msg(format!(
                    "comptime string_slice [{lo}, {hi}) out of range [0, {})",
                    s.len()
                )));
            }
            Ok(CtValue::String(s[*lo as usize..*hi as usize].to_string()))
        }
        ("string_eq", [CtValue::String(a), CtValue::String(b)]) => Ok(CtValue::Bool(a == b)),
        ("char_code", [CtValue::Char(c)]) => Ok(CtValue::Int(*c as i64)),
        ("char_of_code", [CtValue::Int(c)]) => {
            if *c < 0 || *c > 0x10_FFFF || char::from_u32(*c as u32).is_none() {
                return Err(KernelError::msg(format!(
                    "comptime char_of_code {c} is not a Unicode scalar value"
                )));
            }
            Ok(CtValue::Char(*c as u32))
        }
        _ => Err(KernelError::msg(format!("comptime cannot call {name}"))),
    }
}

fn parse_i64(s: &str) -> Option<i64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).ok()
    } else {
        s.parse::<i64>().ok()
    }
}
