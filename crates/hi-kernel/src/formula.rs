//! Linear/polynomial expressions, refinement logic formulas, canonical notation parser,
//! quantifier scoping, IEEE-754 Float sort embedding, string/div atoms, and substitution.

use std::collections::BTreeMap;

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};

use crate::ast::{CompOp, Formula, KernelError, LinExpr, LogicOp};

// ---------------------------------------------------------------------------
// Checked i64 Polynomial Arithmetic
// ---------------------------------------------------------------------------

pub fn lin_const(n: i64) -> LinExpr {
    LinExpr {
        const_val: n,
        coeff: BTreeMap::new(),
        terms: Vec::new(),
    }
}

pub fn lin_atom(name: &str) -> LinExpr {
    let mut coeff = BTreeMap::new();
    coeff.insert(name.to_string(), 1);
    LinExpr {
        const_val: 0,
        coeff,
        terms: Vec::new(),
    }
}

pub fn is_const_lin(l: &LinExpr) -> bool {
    l.coeff.values().all(|&c| c == 0)
}

pub fn is_zero_lin(l: &LinExpr) -> bool {
    l.const_val == 0 && is_const_lin(l)
}

pub fn single_atom(l: &LinExpr) -> Option<&str> {
    if l.const_val != 0 {
        return None;
    }
    let mut found: Option<&str> = None;
    for (k, &c) in &l.coeff {
        if c == 0 {
            continue;
        }
        if found.is_some() || c != 1 {
            return None;
        }
        found = Some(k.as_str());
    }
    found
}

fn overflow_err() -> KernelError {
    KernelError::msg("integer overflow in a refinement formula")
}

pub fn add_lin_checked(dst: &mut LinExpr, src: &LinExpr, scale: i64) -> Result<(), KernelError> {
    let k = src.const_val.checked_mul(scale).ok_or_else(overflow_err)?;
    dst.const_val = dst.const_val.checked_add(k).ok_or_else(overflow_err)?;
    for (name, &c) in &src.coeff {
        if c == 0 {
            continue;
        }
        let v = c.checked_mul(scale).ok_or_else(overflow_err)?;
        let cur = dst.coeff.get(name).copied().unwrap_or(0);
        let sum = cur.checked_add(v).ok_or_else(overflow_err)?;
        if sum == 0 {
            dst.coeff.remove(name);
        } else {
            dst.coeff.insert(name.clone(), sum);
        }
    }
    Ok(())
}

pub fn lin_sub(a: &LinExpr, b: &LinExpr) -> Result<LinExpr, KernelError> {
    let mut out = a.clone();
    add_lin_checked(&mut out, b, -1)?;
    Ok(out)
}

pub fn lin_plus(a: &LinExpr, b: &LinExpr, sign: i64) -> Option<LinExpr> {
    let mut out = a.clone();
    add_lin_checked(&mut out, b, sign).ok()?;
    Some(out)
}

pub fn negate_lin(l: &mut LinExpr) -> Result<(), KernelError> {
    l.const_val = l.const_val.checked_neg().ok_or_else(overflow_err)?;
    for c in l.coeff.values_mut() {
        *c = c.checked_neg().ok_or_else(overflow_err)?;
    }
    Ok(())
}

/// Splits a monomial atom key at top-level `*` (outside parentheses).
pub fn monomial_factors(key: &str) -> Vec<&str> {
    let bytes = key.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'*' if depth == 0 => {
                out.push(&key[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&key[start..]);
    out
}

pub fn mul_key(a: &str, b: &str) -> String {
    let mut f = monomial_factors(a);
    f.extend(monomial_factors(b));
    f.sort();
    f.join("*")
}

pub fn mul_lin(a: &LinExpr, b: &LinExpr) -> Result<LinExpr, KernelError> {
    let mut out = LinExpr {
        const_val: a
            .const_val
            .checked_mul(b.const_val)
            .ok_or_else(overflow_err)?,
        coeff: BTreeMap::new(),
        terms: Vec::new(),
    };
    let mut add = |key: String, x: i64, y: i64| -> Result<(), KernelError> {
        let p = x.checked_mul(y).ok_or_else(overflow_err)?;
        let cur = out.coeff.get(&key).copied().unwrap_or(0);
        let sum = cur.checked_add(p).ok_or_else(overflow_err)?;
        if sum == 0 {
            out.coeff.remove(&key);
        } else {
            out.coeff.insert(key, sum);
        }
        Ok(())
    };
    for (k, &c) in &a.coeff {
        if c != 0 && b.const_val != 0 {
            add(k.clone(), c, b.const_val)?;
        }
    }
    for (k, &c) in &b.coeff {
        if c != 0 && a.const_val != 0 {
            add(k.clone(), c, a.const_val)?;
        }
    }
    for (ka, &ca) in &a.coeff {
        if ca == 0 {
            continue;
        }
        for (kb, &cb) in &b.coeff {
            if cb == 0 {
                continue;
            }
            add(mul_key(ka, kb), ca, cb)?;
        }
    }
    Ok(out)
}

/// Splits an application atom `f(a,b)` into `(head, args)`. Returns `None` for vars/monomials.
pub fn split_app(key: &str) -> Option<(&str, Vec<&str>)> {
    let open = key.find('(')?;
    if open == 0 || !key.ends_with(')') || monomial_factors(key).len() != 1 {
        return None;
    }
    let head = &key[..open];
    let inner = &key[open + 1..key.len() - 1];
    if inner.is_empty() {
        return Some((head, Vec::new()));
    }
    let bytes = inner.as_bytes();
    let mut args = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                args.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    args.push(&inner[start..]);
    Some((head, args))
}

pub fn app_key(head: &str, args: &[LinExpr]) -> String {
    let parts: Vec<String> = args.iter().map(ToString::to_string).collect();
    format!("{head}({})", parts.join(","))
}

pub fn app_atom(head: &str, args: &[LinExpr]) -> LinExpr {
    lin_atom(&app_key(head, args))
}

pub fn lin_args(texts: &[&str]) -> Result<Vec<LinExpr>, KernelError> {
    texts.iter().map(|t| parse_lin_text(t)).collect()
}

// ---------------------------------------------------------------------------
// Quantifier Naming & Scoping
// ---------------------------------------------------------------------------

pub fn bound_name(depth: usize) -> String {
    format!("%{depth}")
}

pub fn is_bound_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() > 1 && bytes[0] == b'%' && bytes[1].is_ascii_digit()
}

pub fn skolem_name(n: usize) -> String {
    format!("%k{n}")
}

pub fn mentions_bound(key: &str) -> bool {
    let bytes = key.as_bytes();
    bytes
        .windows(2)
        .any(|w| w[0] == b'%' && w[1].is_ascii_digit())
}

pub fn ident_byte(b: u8) -> bool {
    b >= 0x80 || b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'$' | b'?' | b'!' | b'.' | b':' | b'%')
}

pub fn key_mentions(key: &str, x: &str) -> bool {
    if x.is_empty() {
        return false;
    }
    let bytes = key.as_bytes();
    let mut i = 0;
    while i < key.len() {
        let Some(rel) = key[i..].find(x) else {
            return false;
        };
        let j = i + rel;
        let end = j + x.len();
        let left_ok = j == 0 || !ident_byte(bytes[j - 1]);
        let right_ok = end == key.len() || !ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        i = j + 1;
    }
    false
}

pub fn lin_mentions(l: &LinExpr, x: &str) -> bool {
    l.coeff.iter().any(|(k, &c)| c != 0 && key_mentions(k, x))
}

pub fn has_quantifier(f: &Formula) -> bool {
    if matches!(f.kind, LogicOp::Forall | LogicOp::Exists) {
        return true;
    }
    f.args.iter().any(has_quantifier)
}

pub fn check_scopes(f: &Formula, depth: usize) -> Result<(), KernelError> {
    for side in [&f.left, &f.right].into_iter().flatten() {
        for k in side.coeff.keys() {
            check_key_scope(k, depth)?;
        }
    }
    let inner = if matches!(f.kind, LogicOp::Forall | LogicOp::Exists) {
        let want = bound_name(depth);
        if f.var != want {
            return Err(KernelError::msg(format!(
                "a quantifier at depth {depth} binds {}, not {want}",
                f.var
            )));
        }
        depth + 1
    } else {
        depth
    };
    for a in &f.args {
        check_scopes(a, inner)?;
    }
    Ok(())
}

fn check_key_scope(key: &str, depth: usize) -> Result<(), KernelError> {
    let bytes = key.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < bytes.len() && ident_byte(bytes[j]) {
            j += 1;
        }
        let name = &key[i..j];
        if !is_bound_name(name) {
            return Err(KernelError::msg(format!(
                "{name} is not a name of the formula notation"
            )));
        }
        let n: usize = name[1..]
            .parse()
            .map_err(|_| KernelError::msg(format!("{name} occurs outside its quantifier")))?;
        if n >= depth {
            return Err(KernelError::msg(format!(
                "{name} occurs outside its quantifier"
            )));
        }
        i = j;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// String Atoms, Div/Mod Atoms, and IEEE-754 Float Sort
// ---------------------------------------------------------------------------

pub const STRING_ATOM_PREFIX: &str = "$s'";

pub fn string_atom(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(STRING_ATOM_PREFIX.len() + s.len());
    out.push_str(STRING_ATOM_PREFIX);
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() {
            out.push(b as char);
        } else {
            out.push('_');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xf) as usize] as char);
        }
    }
    out
}

pub fn string_atom_value(key: &str) -> Option<String> {
    let rest = key.strip_prefix(STRING_ATOM_PREFIX)?;
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() {
            out.push(c);
            i += 1;
        } else if c == b'_' && i + 2 < bytes.len() {
            let hi = hex_digit(bytes[i + 1])?;
            let lo = hex_digit(bytes[i + 2])?;
            let v = (hi << 4) | lo;
            if v.is_ascii_alphanumeric() {
                return None;
            }
            out.push(v);
            i += 3;
        } else {
            return None;
        }
    }
    String::from_utf8(out).ok()
}

pub fn is_string_atom(key: &str) -> bool {
    key.starts_with(STRING_ATOM_PREFIX) && string_atom_value(key).is_some()
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

pub const FLOAT_ORD_INF: i64 = 0x7FF0_0000_0000_0000;
pub const FLOAT_ORD_NAN: i64 = FLOAT_ORD_INF + 1;
pub const FLOAT_ORD: &str = "$ford";
pub const FLOAT_NEG: &str = "$fneg";

pub fn is_float_head(head: &str) -> bool {
    matches!(
        head,
        "$fadd" | "$fsub" | "$fmul" | "$fdiv" | FLOAT_ORD | FLOAT_NEG
    )
}

pub fn float_ordinal(bits: u64) -> i64 {
    if f64::from_bits(bits).is_nan() {
        return FLOAT_ORD_NAN;
    }
    let mag = (bits & !(1u64 << 63)) as i64;
    if (bits >> 63) != 0 { -mag } else { mag }
}

pub fn float_eval(l: &LinExpr) -> Option<(u64, bool)> {
    if is_const_lin(l) {
        let bits = l.const_val as u64;
        return Some((bits, f64::from_bits(bits).is_nan()));
    }
    let key = single_atom(l)?;
    if !key.starts_with("$f") {
        return None;
    }
    let (head, texts) = split_app(key)?;
    let arity = if head == FLOAT_NEG { 1 } else { 2 };
    if !matches!(head, "$fadd" | "$fsub" | "$fmul" | "$fdiv" | FLOAT_NEG) || texts.len() != arity {
        return None;
    }
    let mut vals = [0u64; 2];
    let mut any_nan = false;
    for (i, t) in texts.iter().enumerate() {
        let parsed = parse_lin_text(t).ok()?;
        let (b, nan) = float_eval(&parsed)?;
        vals[i] = b;
        any_nan |= nan;
    }
    if any_nan {
        return Some((0, true));
    }
    if head == FLOAT_NEG {
        return Some((vals[0] ^ (1u64 << 63), false));
    }
    let a = f64::from_bits(vals[0]);
    let b = f64::from_bits(vals[1]);
    let r = match head {
        "$fadd" => a + b,
        "$fsub" => a - b,
        "$fmul" => a * b,
        "$fdiv" => a / b,
        _ => return None,
    };
    if r.is_nan() {
        Some((0, true))
    } else {
        Some((r.to_bits(), false))
    }
}

pub fn float_app(head: &str, args: &[LinExpr]) -> LinExpr {
    if head == FLOAT_ORD && args.len() == 1 {
        if let Some((bits, nan)) = float_eval(&args[0]) {
            return if nan {
                lin_const(FLOAT_ORD_NAN)
            } else {
                lin_const(float_ordinal(bits))
            };
        }
        return app_atom(head, args);
    }
    let app = app_atom(head, args);
    if let Some((bits, false)) = float_eval(&app) {
        return lin_const(bits as i64);
    }
    app
}

pub fn float_compare(a: &LinExpr, op: CompOp, b: &LinExpr) -> Formula {
    let (a, b, op) = match op {
        CompOp::Gt => (b, a, CompOp::Lt),
        CompOp::Ge => (b, a, CompOp::Le),
        _ => (a, b, op),
    };
    let oa = float_app(FLOAT_ORD, std::slice::from_ref(a));
    let ob = float_app(FLOAT_ORD, std::slice::from_ref(b));
    let inf = lin_const(FLOAT_ORD_INF);
    match op {
        CompOp::Lt | CompOp::Le => folded_conj(vec![
            atom_f(oa, op, ob.clone()),
            atom_f(ob, CompOp::Le, inf),
        ]),
        _ => {
            let out = folded_conj(vec![
                atom_f(oa.clone(), CompOp::Eq, ob),
                atom_f(oa, CompOp::Le, inf),
            ]);
            if op == CompOp::Ne {
                negate_formula(&out)
            } else {
                out
            }
        }
    }
}

fn folded_conj(fs: Vec<Formula>) -> Formula {
    let mut parts = Vec::with_capacity(fs.len());
    for f in fs {
        if let Some(v) = formula_value(&f) {
            if !v {
                return Formula::false_f();
            }
            continue;
        }
        parts.push(f);
    }
    conj(parts)
}

pub fn float_facts(fs: &[Formula]) -> Vec<Formula> {
    let mut atoms = det_set();
    for f in fs {
        formula_atoms(f, &mut atoms);
    }
    let mut keys: Vec<String> = atoms
        .into_iter()
        .filter(|k| k.starts_with("$ford(") && monomial_factors(k).len() == 1)
        .collect();
    keys.sort();
    let mut out = Vec::with_capacity(keys.len() * 2);
    for k in keys {
        let ord = lin_atom(&k);
        out.push(atom_f(lin_const(-FLOAT_ORD_INF), CompOp::Le, ord.clone()));
        out.push(atom_f(ord, CompOp::Le, lin_const(FLOAT_ORD_NAN)));
    }
    out
}

/// Truncating division or remainder atom (`$div` / `$mod`), folded on literal operands.
pub fn div_value(a: &LinExpr, b: &LinExpr, rem: bool) -> Result<LinExpr, KernelError> {
    if is_const_lin(a) && is_const_lin(b) && b.const_val != 0 {
        if a.const_val == i64::MIN && b.const_val == -1 {
            return Err(overflow_err());
        }
        let v = if rem {
            a.const_val % b.const_val
        } else {
            a.const_val / b.const_val
        };
        return Ok(lin_const(v));
    }
    let head = if rem { "$mod" } else { "$div" };
    Ok(app_atom(head, &[a.clone(), b.clone()]))
}

/// Quotient bounds for truncating division `q = a / b` via `r = a - b*q`.
pub fn div_facts(a: &LinExpr, b: &LinExpr, q: &LinExpr) -> Result<Vec<Formula>, KernelError> {
    let bq = mul_lin(b, q)?;
    let r = lin_sub(a, &bq)?;
    rem_facts(a, b, &r)
}

/// Wrapping arithmetic modulus atom `$P = 2^63` (so `2*$P = 2^64`).
pub const WRAP_MODULUS: &str = "$P";

/// Fact asserting `$P = 2^63` without overflowing `i64`: `$P - (2^63 - 1) = 1`.
pub fn wrap_modulus_fact() -> Formula {
    let mut coeff = BTreeMap::new();
    coeff.insert(WRAP_MODULUS.to_string(), 1);
    atom_f(
        LinExpr {
            const_val: -i64::MAX,
            coeff,
            terms: Vec::new(),
        },
        CompOp::Eq,
        lin_const(1),
    )
}

/// Monotonicity & halving axioms for `log2(...)` atoms occurring in resource bounds.
pub fn log2_facts(atoms: &DetHashSet<String>) -> Vec<String> {
    let mut logs: Vec<(&str, &str)> = Vec::new();
    for a in atoms {
        if let Some((head, args)) = split_app(a)
            && head == "log2"
            && args.len() == 1
        {
            logs.push((a.as_str(), args[0]));
        }
    }
    logs.sort_by(|x, y| x.0.cmp(y.0));
    let mut out = Vec::new();
    for &(xk, xa) in &logs {
        out.push(format!("{xk} ≥ 0"));
        out.push(format!("¬({xa} ≤ 1) ∨ {xk} = 0"));
        out.push(format!("{xa} ≤ 1 ∨ 1 ≤ {xk}"));
        for &(yk, ya) in &logs {
            if xk == yk {
                continue;
            }
            out.push(format!("¬({ya} ≤ {xa}) ∨ {yk} ≤ {xk}"));
            out.push(format!(
                "¬(1 ≤ {ya} ∧ 2*({ya}) ≤ {xa} + 1 ∧ {ya} < {xa}) ∨ {yk} + 1 ≤ {xk}"
            ));
        }
    }
    out
}

/// Remainder bounds for `r = a mod b` with positive constant `b > 0`:
/// `a = b*q + r` with `|r| < b` and `r` having the sign of `a` (for `a ≥ 0`: `0 ≤ r < b`).
pub fn rem_facts(a: &LinExpr, b: &LinExpr, r: &LinExpr) -> Result<Vec<Formula>, KernelError> {
    if !is_const_lin(b) || b.const_val <= 0 {
        return Ok(Vec::new());
    }
    let q = div_value(a, b, false)?;
    let bq = mul_lin(b, &q)?;
    let mut rhs = bq;
    add_lin_checked(&mut rhs, r, 1)?;
    let eq = atom_f(a.clone(), CompOp::Eq, rhs);
    let nonneg = disj(vec![
        atom_f(a.clone(), CompOp::Lt, lin_const(0)),
        conj(vec![
            atom_f(lin_const(0), CompOp::Le, r.clone()),
            atom_f(r.clone(), CompOp::Lt, b.clone()),
        ]),
    ]);
    let nonpos = disj(vec![
        atom_f(a.clone(), CompOp::Gt, lin_const(0)),
        conj(vec![
            atom_f(r.clone(), CompOp::Le, lin_const(0)),
            atom_f(lin_const(-b.const_val), CompOp::Lt, r.clone()),
        ]),
    ]);
    Ok(vec![eq, nonneg, nonpos])
}

// ---------------------------------------------------------------------------
// Formula Atoms, Vars, Substitution, Renaming, Canonicalization
// ---------------------------------------------------------------------------

pub fn atom_vars(key: &str, out: &mut DetHashSet<String>) {
    let fs = monomial_factors(key);
    if fs.len() > 1 {
        for x in fs {
            atom_vars(x, out);
        }
        return;
    }
    if let Some((_, args)) = split_app(key) {
        for a in args {
            if let Ok(l) = parse_lin_text(a) {
                for k in l.coeff.keys() {
                    atom_vars(k, out);
                }
            }
        }
        return;
    }
    if !is_bound_name(key) && !is_string_atom(key) {
        out.insert(key.to_string());
    }
}

pub fn formula_vars(f: &Formula, out: &mut DetHashSet<String>) {
    for side in [&f.left, &f.right].into_iter().flatten() {
        for (k, &c) in &side.coeff {
            if c != 0 {
                atom_vars(k, out);
            }
        }
    }
    for a in &f.args {
        formula_vars(a, out);
    }
}

pub fn formula_atoms(f: &Formula, out: &mut DetHashSet<String>) {
    fn visit(key: &str, out: &mut DetHashSet<String>) {
        if out.contains(key) {
            return;
        }
        if !mentions_bound(key) {
            out.insert(key.to_string());
        }
        let fs = monomial_factors(key);
        if fs.len() > 1 {
            for x in fs {
                visit(x, out);
            }
            return;
        }
        if let Some((_, args)) = split_app(key) {
            for a in args {
                if let Ok(l) = parse_lin_text(a) {
                    for k in l.coeff.keys() {
                        visit(k, out);
                    }
                }
            }
        }
    }
    for side in [&f.left, &f.right].into_iter().flatten() {
        for (k, &c) in &side.coeff {
            if c != 0 {
                visit(k, out);
            }
        }
    }
    for a in &f.args {
        formula_atoms(a, out);
    }
}

pub fn subst_key(key: &str, sub: &DetHashMap<String, LinExpr>) -> Result<LinExpr, KernelError> {
    if let Some(r) = sub.get(key) {
        return Ok(r.clone());
    }
    let fs = monomial_factors(key);
    if fs.len() > 1 {
        let mut out = lin_const(1);
        for x in fs {
            let r = subst_key(x, sub)?;
            out = mul_lin(&out, &r)?;
        }
        return Ok(out);
    }
    if let Some((head, args)) = split_app(key) {
        let mut changed = false;
        let mut ls = Vec::with_capacity(args.len());
        for a in args {
            let l = parse_lin_text(a)?;
            let r = subst_lin(&l, sub)?;
            if r.to_string() != a {
                changed = true;
            }
            ls.push(r);
        }
        if !changed {
            return Ok(lin_atom(key));
        }
        let nk = app_key(head, &ls);
        if let Some(r) = sub.get(&nk) {
            return Ok(r.clone());
        }
        if is_float_head(head) {
            return Ok(float_app(head, &ls));
        }
        return Ok(lin_atom(&nk));
    }
    Ok(lin_atom(key))
}

pub fn subst_lin(l: &LinExpr, sub: &DetHashMap<String, LinExpr>) -> Result<LinExpr, KernelError> {
    let mut out = lin_const(l.const_val);
    for (k, &c) in &l.coeff {
        if c == 0 {
            continue;
        }
        let r = subst_key(k, sub)?;
        add_lin_checked(&mut out, &r, c)?;
    }
    Ok(out)
}

fn shadow_sub(sub: &DetHashMap<String, LinExpr>, x: &str) -> DetHashMap<String, LinExpr> {
    let mut out = det_map();
    for (k, v) in sub {
        if !key_mentions(k, x) && !lin_mentions(v, x) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

pub fn subst_formula(
    f: &Formula,
    sub: &DetHashMap<String, LinExpr>,
) -> Result<Formula, KernelError> {
    let mut c = Formula {
        kind: f.kind,
        comp: f.comp,
        span: f.span,
        ..Formula::default()
    };
    match f.kind {
        LogicOp::Atom => {
            let l = f
                .left
                .as_ref()
                .ok_or_else(|| KernelError::msg("malformed atom"))?;
            let r = f
                .right
                .as_ref()
                .ok_or_else(|| KernelError::msg("malformed atom"))?;
            c.left = Some(subst_lin(l, sub)?);
            c.right = Some(subst_lin(r, sub)?);
        }
        LogicOp::And | LogicOp::Or | LogicOp::Not => {
            c.args = f
                .args
                .iter()
                .map(|a| subst_formula(a, sub))
                .collect::<Result<Vec<_>, _>>()?;
        }
        LogicOp::Forall | LogicOp::Exists => {
            if f.args.len() != 1 {
                return Err(KernelError::msg("malformed quantifier"));
            }
            c.var = f.var.clone();
            if let Some(l) = &f.left {
                c.left = Some(subst_lin(l, sub)?);
            }
            if let Some(r) = &f.right {
                c.right = Some(subst_lin(r, sub)?);
            }
            let inner = shadow_sub(sub, &f.var);
            c.args = vec![subst_formula(&f.args[0], &inner)?];
        }
        LogicOp::True | LogicOp::False => {}
    }
    Ok(c)
}

pub fn rename_formula(f: &Formula, ren: &DetHashMap<String, String>) -> Formula {
    let mut sub = det_map();
    for (k, v) in ren {
        sub.insert(k.clone(), lin_atom(v));
    }
    subst_formula(f, &sub).unwrap_or_else(|_| f.clone())
}

pub fn canon_formula(f: &Formula) -> Result<Formula, KernelError> {
    fn canon_at(
        f: &Formula,
        depth: usize,
        ren: &DetHashMap<String, LinExpr>,
    ) -> Result<Formula, KernelError> {
        match f.kind {
            LogicOp::Forall | LogicOp::Exists => {
                if f.args.len() != 1 {
                    return Err(KernelError::msg("malformed quantifier"));
                }
                let bv = bound_name(depth);
                let left = f.left.as_ref().map(|l| subst_lin(l, ren)).transpose()?;
                let right = f.right.as_ref().map(|r| subst_lin(r, ren)).transpose()?;
                let mut inner = ren.clone();
                inner.insert(f.var.clone(), lin_atom(&bv));
                let body = canon_at(&f.args[0], depth + 1, &inner)?;
                Ok(Formula {
                    kind: f.kind,
                    var: bv,
                    left,
                    right,
                    args: vec![body],
                    span: f.span,
                    ..Formula::default()
                })
            }
            LogicOp::And | LogicOp::Or | LogicOp::Not => {
                let args = f
                    .args
                    .iter()
                    .map(|a| canon_at(a, depth, ren))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Formula {
                    kind: f.kind,
                    args,
                    span: f.span,
                    ..Formula::default()
                })
            }
            _ => subst_formula(f, ren),
        }
    }
    canon_at(f, 0, &det_map())
}

pub fn canon_text(f: &Formula) -> Result<String, KernelError> {
    Ok(canon_formula(f)?.to_string())
}

pub fn negate_formula(f: &Formula) -> Formula {
    match f.kind {
        LogicOp::True => Formula::false_f(),
        LogicOp::False => Formula::true_f(),
        LogicOp::Not => f.args.first().cloned().unwrap_or_else(Formula::true_f),
        LogicOp::And => Formula {
            kind: LogicOp::Or,
            args: f.args.iter().map(negate_formula).collect(),
            span: f.span,
            ..Formula::default()
        },
        LogicOp::Or => Formula {
            kind: LogicOp::And,
            args: f.args.iter().map(negate_formula).collect(),
            span: f.span,
            ..Formula::default()
        },
        LogicOp::Forall | LogicOp::Exists => Formula {
            kind: if f.kind == LogicOp::Forall {
                LogicOp::Exists
            } else {
                LogicOp::Forall
            },
            var: f.var.clone(),
            left: f.left.clone(),
            right: f.right.clone(),
            args: vec![
                f.args
                    .first()
                    .map(negate_formula)
                    .unwrap_or_else(Formula::true_f),
            ],
            span: f.span,
            ..Formula::default()
        },
        LogicOp::Atom => Formula {
            kind: LogicOp::Atom,
            comp: f.comp.negate(),
            left: f.left.clone(),
            right: f.right.clone(),
            span: f.span,
            ..Formula::default()
        },
    }
}

pub fn atom_diff(f: &Formula) -> Result<(LinExpr, CompOp), KernelError> {
    let l = f
        .left
        .as_ref()
        .ok_or_else(|| KernelError::msg("malformed atom"))?;
    let r = f
        .right
        .as_ref()
        .ok_or_else(|| KernelError::msg("malformed atom"))?;
    match f.comp {
        CompOp::Le | CompOp::Lt | CompOp::Eq | CompOp::Ne => {
            let mut d = lin_sub(l, r)?;
            if f.comp == CompOp::Lt {
                d.const_val = d.const_val.checked_add(1).ok_or_else(overflow_err)?;
                Ok((d, CompOp::Le))
            } else {
                Ok((d, f.comp))
            }
        }
        CompOp::Ge | CompOp::Gt => {
            let mut d = lin_sub(r, l)?;
            if f.comp == CompOp::Gt {
                d.const_val = d.const_val.checked_add(1).ok_or_else(overflow_err)?;
            }
            Ok((d, CompOp::Le))
        }
    }
}

pub fn formula_key(f: &Formula) -> String {
    if has_quantifier(f) {
        match canon_formula(f) {
            Ok(c) => return key_of(&c),
            Err(_) => return format!("!{f}"),
        }
    }
    key_of(f)
}

fn leading_negative(d: &LinExpr) -> bool {
    for &c in d.coeff.values() {
        if c != 0 {
            return c < 0;
        }
    }
    d.const_val < 0
}

fn key_of(f: &Formula) -> String {
    match f.kind {
        LogicOp::True => "⊤".to_string(),
        LogicOp::False => "⊥".to_string(),
        LogicOp::Not if f.args.len() == 1 => format!("¬({})", key_of(&f.args[0])),
        LogicOp::And | LogicOp::Or => {
            let op = if f.kind == LogicOp::And { "∧(" } else { "∨(" };
            let parts: Vec<String> = f.args.iter().map(key_of).collect();
            format!("{op}{})", parts.join(";"))
        }
        LogicOp::Forall | LogicOp::Exists if f.args.len() == 1 => {
            let q = if f.kind == LogicOp::Forall { "∀" } else { "∃" };
            let lo = f
                .left
                .as_ref()
                .map_or_else(|| "-∞".to_string(), ToString::to_string);
            let hi = f
                .right
                .as_ref()
                .map_or_else(|| "∞".to_string(), ToString::to_string);
            format!("{q}{}[{lo},{hi}]({})", f.var, key_of(&f.args[0]))
        }
        LogicOp::Atom => match atom_diff(f) {
            Ok((mut d, comp)) => {
                if comp != CompOp::Le && leading_negative(&d) && negate_lin(&mut d).is_err() {
                    return format!("!{f}");
                }
                format!("{comp}0:{d}")
            }
            Err(_) => format!("!{f}"),
        },
        _ => format!("!{f}"),
    }
}

pub fn formula_value(f: &Formula) -> Option<bool> {
    match f.kind {
        LogicOp::True => Some(true),
        LogicOp::False => Some(false),
        LogicOp::Not => f.args.first().and_then(formula_value).map(|v| !v),
        LogicOp::Forall | LogicOp::Exists => {
            if f.args.len() != 1 {
                return None;
            }
            let forall = f.kind == LogicOp::Forall;
            if let Some(v) = formula_value(&f.args[0])
                && v == forall
            {
                return Some(v);
            }
            if let (Some(l), Some(r)) = (&f.left, &f.right)
                && is_const_lin(l)
                && is_const_lin(r)
                && l.const_val > r.const_val
            {
                return Some(forall);
            }
            None
        }
        LogicOp::And | LogicOp::Or => {
            let is_and = f.kind == LogicOp::And;
            let mut all_known = true;
            for a in &f.args {
                match formula_value(a) {
                    Some(v) if v != is_and => return Some(!is_and),
                    Some(_) => {}
                    None => all_known = false,
                }
            }
            if all_known { Some(is_and) } else { None }
        }
        LogicOp::Atom => {
            if let (Some(l), Some(r)) = (&f.left, &f.right)
                && is_const_lin(l)
                && is_const_lin(r)
            {
                let (lv, rv) = (i128::from(l.const_val), i128::from(r.const_val));
                return Some(match f.comp {
                    CompOp::Le => lv <= rv,
                    CompOp::Lt => lv < rv,
                    CompOp::Ge => lv >= rv,
                    CompOp::Gt => lv > rv,
                    CompOp::Eq => lv == rv,
                    CompOp::Ne => lv != rv,
                });
            }
            let (d, comp) = atom_diff(f).ok()?;
            if !is_const_lin(&d) {
                return None;
            }
            match comp {
                CompOp::Le => Some(d.const_val <= 0),
                CompOp::Eq => Some(d.const_val == 0),
                CompOp::Ne => Some(d.const_val != 0),
                _ => None,
            }
        }
    }
}

pub fn trivial(f: &Formula) -> bool {
    formula_value(f) == Some(true)
}

pub fn range_facts(names: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(names.len() * 2);
    for n in names {
        let mut lo_coeff = BTreeMap::new();
        lo_coeff.insert(n.clone(), -1);
        let lo = atom_f(
            LinExpr {
                const_val: i64::MIN,
                coeff: lo_coeff,
                terms: Vec::new(),
            },
            CompOp::Le,
            lin_const(0),
        );
        let mut hi_coeff = BTreeMap::new();
        hi_coeff.insert(n.clone(), 1);
        let hi = atom_f(
            LinExpr {
                const_val: -i64::MAX,
                coeff: hi_coeff,
                terms: Vec::new(),
            },
            CompOp::Le,
            lin_const(0),
        );
        out.push(lo.to_string());
        out.push(hi.to_string());
    }
    out
}

pub fn atom_f(l: LinExpr, c: CompOp, r: LinExpr) -> Formula {
    Formula::atom(l, c, r)
}

pub fn conj(fs: Vec<Formula>) -> Formula {
    let mut args = Vec::with_capacity(fs.len());
    for f in fs {
        if f.kind == LogicOp::True {
            continue;
        }
        args.push(f);
    }
    match args.len() {
        0 => Formula::true_f(),
        1 => args.pop().unwrap(),
        _ => Formula {
            kind: LogicOp::And,
            args,
            ..Formula::default()
        },
    }
}

pub fn disj(fs: Vec<Formula>) -> Formula {
    let mut args = Vec::with_capacity(fs.len());
    for f in fs {
        if f.kind == LogicOp::False {
            continue;
        }
        if f.kind == LogicOp::True {
            return Formula::true_f();
        }
        args.push(f);
    }
    match args.len() {
        0 => Formula::false_f(),
        1 => args.pop().unwrap(),
        _ => Formula {
            kind: LogicOp::Or,
            args,
            ..Formula::default()
        },
    }
}

// ---------------------------------------------------------------------------
// Canonical Formula & Polynomial Parser
// ---------------------------------------------------------------------------

pub fn parse_formula(text: &str) -> Result<Formula, KernelError> {
    let mut p = FormulaParser::new(text);
    p.next();
    let f = p.or()?;
    if p.tok.kind != TokKind::Eof {
        return Err(KernelError::msg(format!(
            "trailing formula input {:?}",
            p.tok.text
        )));
    }
    check_scopes(&f, 0)?;
    Ok(f)
}

pub fn parse_lin_text(text: &str) -> Result<LinExpr, KernelError> {
    let mut p = FormulaParser::new(text);
    p.next();
    let mut e = LinExpr::default();
    p.lin(&mut e, 1)?;
    if p.tok.kind != TokKind::Eof {
        return Err(KernelError::msg(format!(
            "trailing arithmetic input {:?}",
            p.tok.text
        )));
    }
    Ok(e)
}

/// Parses a ground polynomial referenced by an arithmetic certificate (rejecting bound vars).
pub fn cert_term(text: &str) -> Result<LinExpr, KernelError> {
    let l = parse_lin_text(text)?;
    for k in l.coeff.keys() {
        if mentions_bound(k) {
            return Err(KernelError::cert(format!(
                "certificate term {text:?} mentions a quantified variable"
            )));
        }
    }
    Ok(l)
}

pub fn parse_num(s: &str) -> Result<i64, KernelError> {
    let res = if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(h, 16)
    } else if let Some(b) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i64::from_str_radix(b, 2)
    } else {
        s.parse::<i64>()
    };
    res.map_err(|_| KernelError::msg(format!("integer literal {s:?} is not a 64-bit integer")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Eof,
    Ident,
    Num,
    Op,
    LParen,
    RParen,
}

#[derive(Debug, Clone)]
struct Tok<'a> {
    kind: TokKind,
    text: &'a str,
}

struct FormulaParser<'a> {
    src: &'a str,
    pos: usize,
    tok: Tok<'a>,
}

const FORMULA_OPS: &[&str] = &[
    "∨", "∧", "¬", "≤", "≥", "≠", "<", ">", "=", "+", "-", "*", ",",
];

impl<'a> FormulaParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            tok: Tok {
                kind: TokKind::Eof,
                text: "",
            },
        }
    }

    fn next(&mut self) {
        while let Some(ch) = self.src[self.pos..].chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos >= self.src.len() {
            self.tok = Tok {
                kind: TokKind::Eof,
                text: "",
            };
            return;
        }
        let rest = &self.src[self.pos..];
        let ch = rest.chars().next().unwrap();
        let size = ch.len_utf8();
        if ch == '(' {
            self.pos += 1;
            self.tok = Tok {
                kind: TokKind::LParen,
                text: "(",
            };
        } else if ch == ')' {
            self.pos += 1;
            self.tok = Tok {
                kind: TokKind::RParen,
                text: ")",
            };
        } else if ch.is_ascii_digit() {
            let start = self.pos;
            while let Some(c) = self.src[self.pos..].chars().next() {
                if !c.is_ascii_digit()
                    && c != 'x'
                    && c != 'b'
                    && !('a'..='f').contains(&c)
                    && c != 'X'
                    && c != 'B'
                    && !('A'..='F').contains(&c)
                {
                    break;
                }
                self.pos += c.len_utf8();
            }
            self.tok = Tok {
                kind: TokKind::Num,
                text: &self.src[start..self.pos],
            };
        } else if ch.is_alphabetic() || matches!(ch, '_' | '$' | '%') {
            let start = self.pos;
            self.pos += size;
            while let Some(c) = self.src[self.pos..].chars().next() {
                if c.is_alphanumeric() || matches!(c, '_' | '\'' | '$' | '?' | '!' | '.' | ':') {
                    self.pos += c.len_utf8();
                } else {
                    break;
                }
            }
            self.tok = Tok {
                kind: TokKind::Ident,
                text: &self.src[start..self.pos],
            };
        } else {
            for &op in FORMULA_OPS {
                if rest.starts_with(op) {
                    self.pos += op.len();
                    self.tok = Tok {
                        kind: TokKind::Op,
                        text: op,
                    };
                    return;
                }
            }
            let start = self.pos;
            self.pos += size;
            self.tok = Tok {
                kind: TokKind::Op,
                text: &self.src[start..self.pos],
            };
        }
    }

    fn eat(&mut self, text: &str) -> bool {
        if self.tok.text == text {
            self.next();
            true
        } else {
            false
        }
    }

    fn or(&mut self) -> Result<Formula, KernelError> {
        let left = self.and()?;
        if !(self.tok.kind == TokKind::Op && self.tok.text == "∨") {
            return Ok(left);
        }
        let mut args = vec![left];
        while self.tok.kind == TokKind::Op && self.tok.text == "∨" {
            self.next();
            args.push(self.and()?);
        }
        Ok(Formula {
            kind: LogicOp::Or,
            args,
            ..Formula::default()
        })
    }

    fn and(&mut self) -> Result<Formula, KernelError> {
        let left = self.unary()?;
        if !(self.tok.kind == TokKind::Op && self.tok.text == "∧") {
            return Ok(left);
        }
        let mut args = vec![left];
        while self.tok.kind == TokKind::Op && self.tok.text == "∧" {
            self.next();
            args.push(self.unary()?);
        }
        Ok(Formula {
            kind: LogicOp::And,
            args,
            ..Formula::default()
        })
    }

    fn unary(&mut self) -> Result<Formula, KernelError> {
        if self.tok.kind == TokKind::Op && self.tok.text == "¬" {
            self.next();
            let f = self.unary()?;
            return Ok(negate_formula(&f));
        }
        if self.tok.kind == TokKind::LParen {
            let saved_pos = self.pos;
            let saved_tok = self.tok.clone();
            self.next();
            if let Ok(f) = self.or()
                && self.eat(")")
                && !(self.tok.kind == TokKind::Op && is_arith_or_comparison(self.tok.text))
            {
                return Ok(f);
            }
            self.pos = saved_pos;
            self.tok = saved_tok;
            return self.atom();
        }
        if self.tok.kind == TokKind::Op && matches!(self.tok.text, "∀" | "∃") {
            return self.quantifier();
        }
        if self.tok.kind == TokKind::Ident {
            match self.tok.text {
                "true" => {
                    self.next();
                    return Ok(Formula::true_f());
                }
                "false" => {
                    self.next();
                    return Ok(Formula::false_f());
                }
                _ => {}
            }
        }
        self.atom()
    }

    fn quantifier(&mut self) -> Result<Formula, KernelError> {
        let kind = if self.tok.text == "∃" {
            LogicOp::Exists
        } else {
            LogicOp::Forall
        };
        self.next();
        if self.tok.kind != TokKind::Ident {
            return Err(KernelError::msg(format!(
                "expected the quantified variable, found {:?}",
                self.tok.text
            )));
        }
        let var = self.tok.text.to_string();
        self.next();
        if !self.eat("∈") || !self.eat("[") {
            return Err(KernelError::msg("a quantifier ranges over [lo, hi]"));
        }
        let left = self.quant_end(true)?;
        if !self.eat(",") {
            return Err(KernelError::msg("a quantifier ranges over [lo, hi]"));
        }
        let right = self.quant_end(false)?;
        if !self.eat("]") || !self.eat(",") {
            return Err(KernelError::msg("a quantifier ranges over [lo, hi]"));
        }
        let body = self.or()?;
        Ok(Formula {
            kind,
            var,
            left,
            right,
            args: vec![body],
            ..Formula::default()
        })
    }

    fn quant_end(&mut self, allow_neg_inf: bool) -> Result<Option<LinExpr>, KernelError> {
        if allow_neg_inf
            && self.tok.text == "-"
            && self.src[self.pos..].trim_start().starts_with('∞')
        {
            self.next();
        }
        if self.eat("∞") {
            return Ok(None);
        }
        let mut l = LinExpr::default();
        self.lin(&mut l, 1)?;
        Ok(Some(l))
    }

    fn atom(&mut self) -> Result<Formula, KernelError> {
        let mut left = LinExpr::default();
        self.lin(&mut left, 1)?;
        if self.tok.kind != TokKind::Op {
            return Err(KernelError::msg(format!(
                "expected comparison, found {:?}",
                self.tok.text
            )));
        }
        let comp = canonical_comparison(self.tok.text)
            .ok_or_else(|| KernelError::msg(format!("unsupported comparison {:?}", self.tok.text)))?;
        self.next();
        let mut right = LinExpr::default();
        self.lin(&mut right, 1)?;
        Ok(Formula::atom(left, comp, right))
    }

    fn lin(&mut self, dst: &mut LinExpr, scale: i64) -> Result<(), KernelError> {
        self.lin_term(dst, scale)?;
        while self.tok.kind == TokKind::Op && matches!(self.tok.text, "+" | "-") {
            let sign = if self.tok.text == "-" { -scale } else { scale };
            self.next();
            self.lin_term(dst, sign)?;
        }
        Ok(())
    }

    fn lin_term(&mut self, dst: &mut LinExpr, mut sign: i64) -> Result<(), KernelError> {
        while self.tok.kind == TokKind::Op && self.tok.text == "-" {
            sign = -sign;
            self.next();
        }
        let mut prod = self.factor()?;
        while self.tok.kind == TokKind::Op && self.tok.text == "*" {
            self.next();
            let f = self.factor()?;
            prod = mul_lin(&prod, &f)?;
        }
        add_lin_checked(dst, &prod, sign)
    }

    fn factor(&mut self) -> Result<LinExpr, KernelError> {
        if self.tok.kind == TokKind::LParen {
            self.next();
            let mut inner = LinExpr::default();
            self.lin(&mut inner, 1)?;
            if !self.eat(")") {
                return Err(KernelError::msg(
                    "missing closing parenthesis in arithmetic expression",
                ));
            }
            return Ok(inner);
        }
        if self.tok.kind == TokKind::Num {
            let n = parse_num(self.tok.text)?;
            self.next();
            return Ok(lin_const(n));
        }
        if self.tok.kind == TokKind::Op && self.tok.text == "-" {
            self.next();
            let mut f = self.factor()?;
            negate_lin(&mut f)?;
            return Ok(f);
        }
        self.atom_term()
    }

    fn atom_term(&mut self) -> Result<LinExpr, KernelError> {
        if self.tok.kind != TokKind::Ident {
            return Err(KernelError::msg(format!(
                "expected arithmetic atom, found {:?}",
                self.tok.text
            )));
        }
        let name = self.tok.text;
        self.next();
        if self.tok.kind != TokKind::LParen {
            return Ok(lin_atom(name));
        }
        self.next();
        let mut args = Vec::new();
        if self.tok.kind != TokKind::RParen {
            loop {
                let mut a = LinExpr::default();
                self.lin(&mut a, 1)?;
                args.push(a);
                if self.tok.kind == TokKind::Op && self.tok.text == "," {
                    self.next();
                    continue;
                }
                break;
            }
        }
        if !self.eat(")") {
            return Err(KernelError::msg("unclosed application in formula"));
        }
        if is_float_head(name) {
            return Ok(float_app(name, &args));
        }
        Ok(lin_atom(&app_key(name, &args)))
    }
}

fn canonical_comparison(op: &str) -> Option<CompOp> {
    match op {
        "≤" => Some(CompOp::Le),
        "<" => Some(CompOp::Lt),
        "=" => Some(CompOp::Eq),
        "≠" => Some(CompOp::Ne),
        "≥" => Some(CompOp::Ge),
        ">" => Some(CompOp::Gt),
        _ => None,
    }
}

fn is_arith_or_comparison(op: &str) -> bool {
    canonical_comparison(op).is_some() || matches!(op, "+" | "-" | "*")
}
