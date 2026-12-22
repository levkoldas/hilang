//! Lowering of surface `hi_syntax::Formula` trees into canonical `hi_kernel::Formula`,
//! plus character/float literal helpers and class-method completion in formulas.

use std::collections::BTreeMap;

use hi_base::DetHashMap;
use hi_kernel::ast::{CompOp, Formula, KernelError, LinExpr, LogicOp, Term, logical_builtin};
use hi_kernel::formula::{
    FLOAT_NEG, add_lin_checked, app_atom, atom_f, bound_name, conj, disj, div_value, float_app,
    float_compare, lin_atom, lin_const, monomial_factors, mul_lin, negate_formula, negate_lin,
    parse_lin_text, parse_num, split_app, string_atom,
};
use hi_syntax::{Formula as SynFormula, FormulaKind, TypeExpr, TypeKind};

/// Maps surface float operator symbols to CORE float primitive names.
pub fn float_prim_name(op: &str) -> Option<&'static str> {
    match op {
        "+" => Some("fadd"),
        "-" => Some("fsub"),
        "*" => Some("fmul"),
        "/" => Some("fdiv"),
        "=" | "==" | "≡" => Some("feq"),
        "≠" | "!=" => Some("fne"),
        "<" => Some("flt"),
        "≤" | "<=" => Some("fle"),
        ">" => Some("fgt"),
        "≥" | ">=" => Some("fge"),
        _ => None,
    }
}

/// Parses a single Unicode scalar character literal.
pub fn char_literal(text: &str) -> Result<char, KernelError> {
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(KernelError::msg(format!(
            "a character literal holds exactly one Unicode scalar value, not {text:?}"
        ))),
    }
}

/// Parses an IEEE-754 binary64 float literal into its raw 64-bit signed integer bit pattern.
pub fn float_literal_bits(text: &str) -> Result<i64, KernelError> {
    let clean = text.replace('_', "");
    let f: f64 = clean.parse().map_err(|_| {
        KernelError::msg(format!("float literal {text:?} is not a binary64 value"))
    })?;
    Ok(f.to_bits() as i64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TermSort {
    Int,
    Float,
}

/// Scope callbacks for lowering surface formulas.
pub struct FormulaScope<'a> {
    pub canon: &'a dyn Fn(&str) -> String,
    pub is_float: &'a dyn Fn(&str) -> bool,
}

/// Lowers a surface syntax formula into a `hi_kernel::Formula`.
pub fn lower_formula(f: &SynFormula, sc: &FormulaScope<'_>) -> Result<Formula, KernelError> {
    lower_at(f, sc, 0)
}

fn comparison_of(op: &str) -> Option<CompOp> {
    match op {
        "≤" | "<=" => Some(CompOp::Le),
        "<" => Some(CompOp::Lt),
        "=" | "==" | "≡" => Some(CompOp::Eq),
        "≠" | "!=" => Some(CompOp::Ne),
        "≥" | ">=" => Some(CompOp::Ge),
        ">" => Some(CompOp::Gt),
        _ => None,
    }
}

fn lower_at(f: &SynFormula, sc: &FormulaScope<'_>, depth: usize) -> Result<Formula, KernelError> {
    match f.kind {
        FormulaKind::Bool => Ok(Formula {
            kind: if f.name == "true" {
                LogicOp::True
            } else {
                LogicOp::False
            },
            span: f.span,
            ..Formula::default()
        }),
        FormulaKind::Unary if f.op == "¬" && !f.args.is_empty() => {
            let inner = lower_at(&f.args[0], sc, depth)?;
            let mut out = negate_formula(&inner);
            out.span = f.span;
            Ok(out)
        }
        FormulaKind::Binary if f.args.len() >= 2 => {
            match f.op.as_str() {
                "∧" => {
                    let a = lower_at(&f.args[0], sc, depth)?;
                    let b = lower_at(&f.args[1], sc, depth)?;
                    return Ok(Formula {
                        kind: LogicOp::And,
                        args: vec![a, b],
                        span: f.span,
                        ..Formula::default()
                    });
                }
                "∨" => {
                    let a = lower_at(&f.args[0], sc, depth)?;
                    let b = lower_at(&f.args[1], sc, depth)?;
                    return Ok(Formula {
                        kind: LogicOp::Or,
                        args: vec![a, b],
                        span: f.span,
                        ..Formula::default()
                    });
                }
                "⇒" => {
                    let a = lower_at(&f.args[0], sc, depth)?;
                    let b = lower_at(&f.args[1], sc, depth)?;
                    return Ok(Formula {
                        kind: LogicOp::Or,
                        args: vec![negate_formula(&a), b],
                        span: f.span,
                        ..Formula::default()
                    });
                }
                "∈" | "∉" => {
                    return Err(KernelError::type_err(
                        f.span,
                        format!(
                            "membership {} is outside the refinement logic (linear integer arithmetic over atoms)",
                            f.op
                        ),
                    ));
                }
                _ => {}
            }
            if let Some(comp) = comparison_of(&f.op) {
                let (l, r, sort) = lower_operands(f, sc)?;
                if sort == TermSort::Float {
                    let mut out = float_compare(&l, comp, &r);
                    out.span = f.span;
                    return Ok(out);
                }
                return Ok(Formula {
                    kind: LogicOp::Atom,
                    comp,
                    left: Some(l),
                    right: Some(r),
                    text: format_syn_formula(f),
                    span: f.span,
                    ..Formula::default()
                });
            }
            Err(KernelError::type_err(
                f.span,
                format!("{} is a term, not a proposition", format_syn_formula(f)),
            ))
        }
        FormulaKind::Quant => lower_quantifier(f, sc, depth),
        _ => Err(KernelError::type_err(
            f.span,
            format!("{} is a term, not a proposition", format_syn_formula(f)),
        )),
    }
}

fn lower_operands(
    f: &SynFormula,
    sc: &FormulaScope<'_>,
) -> Result<(LinExpr, LinExpr, TermSort), KernelError> {
    let (a, sa) = lower_value(&f.args[0], sc)?;
    let (b, sb) = lower_value(&f.args[1], sc)?;
    if sa != sb {
        return Err(KernelError::type_err(
            f.span,
            format!(
                "{} mixes Float and Int; convert with float_of_int or int_of_float",
                f.op
            ),
        ));
    }
    Ok((a, b, sa))
}

fn lower_term(f: &SynFormula, sc: &FormulaScope<'_>) -> Result<LinExpr, KernelError> {
    let (l, s) = lower_value(f, sc)?;
    if s == TermSort::Float {
        return Err(KernelError::type_err(
            f.span,
            format!("{} is a Float, not an integer term", format_syn_formula(f)),
        ));
    }
    Ok(l)
}

fn lower_value(
    f: &SynFormula,
    sc: &FormulaScope<'_>,
) -> Result<(LinExpr, TermSort), KernelError> {
    let sort_of = |name: &str| {
        if (sc.is_float)(name) {
            TermSort::Float
        } else {
            TermSort::Int
        }
    };
    match f.kind {
        FormulaKind::Var => Ok((lin_atom(&(sc.canon)(&f.name)), sort_of(&f.name))),
        FormulaKind::Int => {
            let n = parse_num(&f.name).map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            Ok((lin_const(n), TermSort::Int))
        }
        FormulaKind::Float => {
            let bits = float_literal_bits(&f.name)
                .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            Ok((lin_const(bits), TermSort::Float))
        }
        FormulaKind::String => Ok((lin_atom(&string_atom(&f.name)), TermSort::Int)),
        FormulaKind::Char => {
            let ch =
                char_literal(&f.name).map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            Ok((lin_const(ch as i64), TermSort::Int))
        }
        FormulaKind::App => {
            let mut args = Vec::with_capacity(f.args.len());
            for a in &f.args {
                let (l, _) = lower_value(a, sc)?;
                args.push(l);
            }
            let head_canon = (sc.canon)(&f.name);
            let head = logical_builtin(&head_canon);
            Ok((app_atom(head, &args), sort_of(&f.name)))
        }
        FormulaKind::Unary if f.op == "-" && !f.args.is_empty() => {
            let (mut l, s) = lower_value(&f.args[0], sc)?;
            if s == TermSort::Float {
                return Ok((float_app(FLOAT_NEG, &[l]), TermSort::Float));
            }
            negate_lin(&mut l).map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            Ok((l, TermSort::Int))
        }
        FormulaKind::Binary if f.args.len() >= 2 => match f.op.as_str() {
            "+" | "-" | "*" | "/" | "%" => {
                let (mut a, b, s) = lower_operands(f, sc)?;
                if s == TermSort::Float {
                    let head = match f.op.as_str() {
                        "+" => "$fadd",
                        "-" => "$fsub",
                        "*" => "$fmul",
                        "/" => "$fdiv",
                        _ => {
                            return Err(KernelError::type_err(
                                f.span,
                                format!("operator {} is not defined on Float", f.op),
                            ));
                        }
                    };
                    return Ok((float_app(head, &[a, b]), TermSort::Float));
                }
                match f.op.as_str() {
                    "*" => {
                        let p = mul_lin(&a, &b)
                            .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
                        Ok((p, TermSort::Int))
                    }
                    "/" | "%" => {
                        let v = div_value(&a, &b, f.op == "%")
                            .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
                        Ok((v, TermSort::Int))
                    }
                    _ => {
                        let sign = if f.op == "-" { -1 } else { 1 };
                        add_lin_checked(&mut a, &b, sign)
                            .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
                        Ok((a, TermSort::Int))
                    }
                }
            }
            "+%" | "-%" | "*%" => Err(KernelError::type_err(
                f.span,
                format!(
                    "the operator {} is outside the refinement logic, which has + - * / % over the integers",
                    f.op
                ),
            )),
            _ => Err(KernelError::type_err(
                f.span,
                format!("{} is a proposition, not a term", format_syn_formula(f)),
            )),
        },
        FormulaKind::Bool => Ok((
            lin_const(if f.name == "true" { 1 } else { 0 }),
            TermSort::Int,
        )),
        _ => Err(KernelError::type_err(
            f.span,
            format!("{} is a proposition, not a term", format_syn_formula(f)),
        )),
    }
}

fn lower_quantifier(
    f: &SynFormula,
    sc: &FormulaScope<'_>,
    depth: usize,
) -> Result<Formula, KernelError> {
    let (lo, hi, guard_comp, guard_bound) = quantifier_range(f, sc)?;
    let mut names: DetHashMap<String, String> = hi_base::det_map();
    for (i, v) in f.vars.iter().enumerate() {
        names.insert(v.clone(), bound_name(depth + i));
    }
    let canon_inner = |n: &str| -> String {
        if let Some(b) = names.get(n) {
            b.clone()
        } else {
            (sc.canon)(n)
        }
    };
    let float_inner = |n: &str| -> bool {
        if names.contains_key(n) {
            false
        } else {
            (sc.is_float)(n)
        }
    };
    let inner_sc = FormulaScope {
        canon: &canon_inner,
        is_float: &float_inner,
    };
    let mut out = lower_at(&f.args[0], &inner_sc, depth + f.vars.len())?;
    let kind = if f.op == "∃" {
        LogicOp::Exists
    } else {
        LogicOp::Forall
    };
    for i in (0..f.vars.len()).rev() {
        let x = bound_name(depth + i);
        let mut body = out;
        if let (Some(comp), Some(gb)) = (guard_comp, &guard_bound) {
            let g = atom_f(lin_atom(&x), comp, gb.clone());
            body = if kind == LogicOp::Forall {
                disj(vec![negate_formula(&g), body])
            } else {
                conj(vec![g, body])
            };
        }
        out = Formula {
            kind,
            var: x,
            left: lo.clone(),
            right: hi.clone(),
            args: vec![body],
            span: f.span,
            ..Formula::default()
        };
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
fn quantifier_range(
    f: &SynFormula,
    sc: &FormulaScope<'_>,
) -> Result<(Option<LinExpr>, Option<LinExpr>, Option<CompOp>, Option<LinExpr>), KernelError> {
    let outside = |why: &str| {
        KernelError::type_err(
            f.span,
            format!(
                "{} is outside the refinement logic: {why}; a quantifier ranges over a bound (∀ i < n, …), Fin n, Nat or Int",
                format_syn_formula(f)
            ),
        )
    };
    if let Some(d) = f.domain.as_deref() {
        if d.kind == TypeKind::Name && d.name == "Fin" && d.args.len() == 1 {
            let mut n = index_term(&d.args[0], sc.canon)
                .map_err(|e| KernelError::type_err(f.span, format!("the size of Fin: {e}")))?;
            add_lin_checked(&mut n, &lin_const(1), -1)
                .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            return Ok((Some(lin_const(0)), Some(n), None, None));
        }
        if d.kind == TypeKind::Name && d.name == "Nat" && d.args.is_empty() {
            return Ok((Some(lin_const(0)), None, None, None));
        }
        if d.kind == TypeKind::Name && d.name == "Int" && d.args.is_empty() {
            return Ok((
                Some(lin_const(i64::MIN)),
                Some(lin_const(i64::MAX)),
                None,
                None,
            ));
        }
        return Err(outside("its domain is not Fin n, Nat or Int"));
    }
    let Some(bound) = f.bound.as_deref() else {
        return Ok((
            Some(lin_const(i64::MIN)),
            Some(lin_const(i64::MAX)),
            None,
            None,
        ));
    };
    if f.bound_op == "∈" {
        return Err(outside("membership is not in the logic"));
    }
    let mut b = lower_term(bound, sc)?;
    match f.bound_op.as_str() {
        "<" => {
            add_lin_checked(&mut b, &lin_const(1), -1)
                .map_err(|e| KernelError::type_err(f.span, e.to_string()))?;
            Ok((Some(lin_const(0)), Some(b), None, None))
        }
        "≤" | "<=" => Ok((Some(lin_const(0)), Some(b), None, None)),
        ">" => Ok((Some(lin_const(0)), None, Some(CompOp::Gt), Some(b))),
        "≥" | ">=" => Ok((Some(lin_const(0)), None, Some(CompOp::Ge), Some(b))),
        other => Err(outside(&format!(
            "its binder predicate {other} is not a comparison"
        ))),
    }
}

fn index_term(t: &TypeExpr, canon: &dyn Fn(&str) -> String) -> Result<LinExpr, KernelError> {
    match t.kind {
        TypeKind::Lit => Ok(lin_const(parse_num(&t.name)?)),
        TypeKind::Name if t.args.is_empty() => Ok(lin_atom(&canon(&t.name))),
        TypeKind::Paren => {
            let inner = t
                .result
                .as_deref()
                .ok_or_else(|| KernelError::msg("empty parenthesized type"))?;
            index_term(inner, canon)
        }
        TypeKind::Sum | TypeKind::Op => {
            let left = t
                .left
                .as_deref()
                .ok_or_else(|| KernelError::msg("missing left operand"))?;
            let right = t
                .right
                .as_deref()
                .ok_or_else(|| KernelError::msg("missing right operand"))?;
            let mut a = index_term(left, canon)?;
            let b = index_term(right, canon)?;
            if t.kind == TypeKind::Sum || t.name == "+" {
                add_lin_checked(&mut a, &b, 1)?;
                Ok(a)
            } else if t.name == "-" {
                add_lin_checked(&mut a, &b, -1)?;
                Ok(a)
            } else if t.name == "*" {
                mul_lin(&a, &b)
            } else {
                Err(KernelError::msg(format!(
                    "unsupported index operator {}",
                    t.name
                )))
            }
        }
        other => Err(KernelError::msg(format!(
            "a {other} type is not an integer term of the logic"
        ))),
    }
}

/// Formats a surface `hi_syntax::Formula` for diagnostics and law extraction.
pub fn format_syn_formula(f: &SynFormula) -> String {
    match f.kind {
        FormulaKind::Var | FormulaKind::Int | FormulaKind::Float | FormulaKind::Bool => {
            f.name.clone()
        }
        FormulaKind::String => format!("{:?}", f.name),
        FormulaKind::Char => format!("'{}'", f.name),
        FormulaKind::App => {
            let args: Vec<String> = f.args.iter().map(format_syn_formula).collect();
            format!("{} {}", f.name, args.join(" "))
        }
        FormulaKind::Unary if !f.args.is_empty() => {
            format!("({}{})", f.op, format_syn_formula(&f.args[0]))
        }
        FormulaKind::Binary if f.args.len() >= 2 => {
            format!(
                "{} {} {}",
                format_syn_formula(&f.args[0]),
                f.op,
                format_syn_formula(&f.args[1])
            )
        }
        FormulaKind::Quant if !f.args.is_empty() => {
            format!(
                "{} {}, {}",
                f.op,
                f.vars.join(" "),
                format_syn_formula(&f.args[0])
            )
        }
        _ => f.name.clone(),
    }
}

/// Bottom-up transformation over all applications in a formula (used by `complete_methods`).
pub type FormulaAppMapper<'a> = &'a dyn Fn(&str, &[LinExpr]) -> Result<Option<LinExpr>, KernelError>;

pub fn map_formula_apps(
    f: &Formula,
    func: FormulaAppMapper<'_>,
) -> Result<Formula, KernelError> {
    fn map_key(
        key: &str,
        func: FormulaAppMapper<'_>,
    ) -> Result<(LinExpr, bool), KernelError> {
        let factors = monomial_factors(key);
        if factors.len() > 1 {
            let mut out = lin_const(1);
            let mut changed = false;
            for x in factors {
                let (r, ch) = map_key(x, func)?;
                changed |= ch;
                out = mul_lin(&out, &r)?;
            }
            return if changed {
                Ok((out, true))
            } else {
                Ok((lin_atom(key), false))
            };
        }
        let (head, texts) = split_app(key).unwrap_or((key, Vec::new()));
        let mut args = Vec::with_capacity(texts.len());
        let mut changed = false;
        for t in texts {
            let l = parse_lin_text(t)?;
            let (r, ch) = map_lin(&l, func)?;
            changed |= ch;
            args.push(r);
        }
        if let Some(replaced) = func(head, &args)? {
            return Ok((replaced, true));
        }
        if changed {
            return Ok((app_atom(head, &args), true));
        }
        Ok((lin_atom(key), false))
    }

    fn map_lin(
        l: &LinExpr,
        func: FormulaAppMapper<'_>,
    ) -> Result<(LinExpr, bool), KernelError> {
        let mut out = LinExpr {
            const_val: l.const_val,
            coeff: BTreeMap::new(),
            terms: l.terms.clone(),
        };
        let mut changed = false;
        for (k, &c) in &l.coeff {
            let (r, ch) = map_key(k, func)?;
            changed |= ch;
            add_lin_checked(&mut out, &r, c)?;
        }
        if !changed {
            Ok((l.clone(), false))
        } else {
            Ok((out, true))
        }
    }

    let mut out = f.clone();
    let mut changed = false;
    if let Some(ref l) = f.left {
        let (nl, ch) = map_lin(l, func)?;
        out.left = Some(nl);
        changed |= ch;
    }
    if let Some(ref r) = f.right {
        let (nr, ch) = map_lin(r, func)?;
        out.right = Some(nr);
        changed |= ch;
    }
    if changed {
        out.text.clear();
    }
    out.args = f
        .args
        .iter()
        .map(|a| map_formula_apps(a, func))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Counts explicit parameters in a Pi telescope.
pub fn explicit_arity(ty: &Term) -> usize {
    if let Some((b, rest)) = hi_kernel::ast::pi_head(hi_kernel::ast::unwrap_computation(ty)) {
        let head = usize::from(!b.implicit);
        return head + explicit_arity_owned(rest);
    }
    0
}

fn explicit_arity_owned(mut ty: Term) -> usize {
    let mut n = 0;
    while let Some((b, rest)) = hi_kernel::ast::pi_head(hi_kernel::ast::unwrap_computation(&ty)) {
        if !b.implicit {
            n += 1;
        }
        ty = rest;
    }
    n
}
