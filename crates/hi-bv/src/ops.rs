//! Concrete evaluation of pure MIR integer and IEEE-754 binary64 operations.

/// Exact IEEE-754 representation of `2^63`.
const TWO_POW_63: f64 = f64::from_bits(0x43e0_0000_0000_0000);

/// Returns the high 64 bits of the signed 128-bit product of `a` and `b`.
#[inline]
pub fn mul_hi_signed(a: u64, b: u64) -> u64 {
    let prod = (a as i64 as i128) * (b as i64 as i128);
    (prod >> 64) as u64
}

/// Returns the high 64 bits of the unsigned 128-bit product of `a` and `b`.
#[inline]
pub fn mul_hi_unsigned(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    (prod >> 64) as u64
}

/// Truncation toward zero from binary64 to signed 64-bit integer, saturating at
/// `i64::MIN` / `i64::MAX`, with `NaN -> 0`.
#[inline]
pub fn float_to_int(f: f64) -> u64 {
    if f.is_nan() {
        0
    } else if f >= TWO_POW_63 {
        i64::MAX as u64
    } else if f < -TWO_POW_63 {
        i64::MIN as u64
    } else {
        (f as i64) as u64
    }
}

/// Evaluates a pure MIR operation (`"mov"`, `"add"`, `"sub"`, `"mul"`,
/// `"addck"`, `"subck"`, `"mulck"`, `"mulhi"`, `"umulhi"`, `"div"`, `"mod"`,
/// `"and"`, `"or"`, `"xor"`, `"shl"`, `"sar"`, `"andn"`, `"seteq"`..`"setge"`,
/// `"popcnt"`, `"clz"`, `"ctz"`, and binary64 `"fadd"`..`"ftoi"`) on `(a, b)`.
///
/// Returns `None` when the operation traps (signed overflow of a checked op,
/// division/modulo by zero, or `i64::MIN / -1`), when a floating-point result
/// is `NaN` (NaN payloads differ across targets), or when `op_name` is unknown.
#[inline]
pub fn eval_op(op_name: &str, a: u64, b: u64) -> Option<u64> {
    match op_name {
        "mov" => Some(a),
        "add" => Some(a.wrapping_add(b)),
        "sub" => Some(a.wrapping_sub(b)),
        "mul" => Some(a.wrapping_mul(b)),
        "mulhi" => Some(mul_hi_signed(a, b)),
        "umulhi" => Some(mul_hi_unsigned(a, b)),
        "and" => Some(a & b),
        "or" => Some(a | b),
        "xor" => Some(a ^ b),
        "shl" => Some(a.wrapping_shl((b & 63) as u32)),
        "sar" => Some((a as i64).wrapping_shr((b & 63) as u32) as u64),
        "lshr" => Some(a.wrapping_shr((b & 63) as u32)),
        "popcnt" => Some(a.count_ones() as u64),
        "clz" => Some(a.leading_zeros() as u64),
        "ctz" => Some(a.trailing_zeros() as u64),
        "andn" => Some(a & !b),
        "addck" => (a as i64).checked_add(b as i64).map(|r| r as u64),
        "subck" => (a as i64).checked_sub(b as i64).map(|r| r as u64),
        "mulck" => (a as i64).checked_mul(b as i64).map(|r| r as u64),
        "div" => (a as i64).checked_div(b as i64).map(|r| r as u64),
        "mod" => (a as i64).checked_rem(b as i64).map(|r| r as u64),
        "seteq" => Some(u64::from(a == b)),
        "setne" => Some(u64::from(a != b)),
        "setlt" => Some(u64::from((a as i64) < (b as i64))),
        "setle" => Some(u64::from((a as i64) <= (b as i64))),
        "setgt" => Some(u64::from((a as i64) > (b as i64))),
        "setge" => Some(u64::from((a as i64) >= (b as i64))),
        _ => eval_float(op_name, a, b),
    }
}

#[inline]
fn eval_float(op_name: &str, a: u64, b: u64) -> Option<u64> {
    let x = f64::from_bits(a);
    let y = f64::from_bits(b);
    let r = match op_name {
        "fadd" => x + y,
        "fsub" => x - y,
        "fmul" => x * y,
        "fdiv" => x / y,
        "fsqrt" => x.sqrt(),
        "feq" => return Some(u64::from(x == y)),
        "fne" => return Some(u64::from(x != y)),
        "flt" => return Some(u64::from(x < y)),
        "fle" => return Some(u64::from(x <= y)),
        "itof" => (a as i64) as f64,
        "ftoi" => return Some(float_to_int(x)),
        _ => return None,
    };
    if r.is_nan() {
        None
    } else {
        Some(r.to_bits())
    }
}
