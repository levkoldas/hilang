//! Exact arbitrary-precision (`dashu_int::IBig`) and fixed-width integer
//! arithmetic helpers for linear integer programming and Chvátal–Gomory cuts.

use dashu_int::ops::{DivRem, Gcd, UnsignedAbs};
use dashu_int::{IBig, Sign, UBig};

/// Greatest common divisor of `a` and `b`, always non-negative (`gcd(0, 0) == 0`).
#[must_use]
pub fn gcd(a: &IBig, b: &IBig) -> IBig {
    if a.is_zero() {
        return IBig::from(b.unsigned_abs());
    }
    if b.is_zero() {
        return IBig::from(a.unsigned_abs());
    }
    let g: UBig = a.gcd(b);
    IBig::from(g)
}

/// Exact mathematical floor division `⌊a / b⌋` for any nonzero `b`.
///
/// # Panics
/// Panics if `b == 0`.
#[must_use]
pub fn floor_div(a: &IBig, b: &IBig) -> IBig {
    assert!(!b.is_zero(), "floor_div: division by zero");
    let (q, r) = a.div_rem(b);
    if !r.is_zero() && r.sign() != b.sign() {
        q - 1
    } else {
        q
    }
}

/// Exact mathematical ceiling division `⌈a / b⌉` for any nonzero `b`.
///
/// # Panics
/// Panics if `b == 0`.
#[must_use]
pub fn ceil_div(a: &IBig, b: &IBig) -> IBig {
    assert!(!b.is_zero(), "ceil_div: division by zero");
    let (q, r) = a.div_rem(b);
    if !r.is_zero() && r.sign() == b.sign() {
        q + 1
    } else {
        q
    }
}

/// Pugh's symmetric remainder `a − m · ⌊(2a + m) / (2m)⌋` for `m > 0`,
/// lying in `[−⌊m / 2⌋, ⌊(m − 1) / 2⌋]`.
///
/// # Panics
/// Panics if `m <= 0`.
#[must_use]
pub fn mod_hat(a: &IBig, m: &IBig) -> IBig {
    assert!(
        m.sign() == Sign::Positive && !m.is_zero(),
        "mod_hat: modulus must be positive"
    );
    let num = (a << 1) + m;
    let den = m << 1;
    let q = floor_div(&num, &den);
    a - m * q
}

/// Applies the Chvátal–Gomory cut in place to a `Σ coefs[i]·xᵢ + const_ <= 0`
/// inequality: divides all coefficients by their GCD `g` and replaces `const_`
/// with `⌈const_ / g⌉`.
///
/// Returns `true` if `g > 1` (the row was divided).
pub fn tighten_le_row(coefs: &mut [IBig], const_: &mut IBig) -> bool {
    let mut g = UBig::ZERO;
    for c in coefs.iter() {
        if !c.is_zero() {
            if g.is_zero() {
                g = c.unsigned_abs();
            } else {
                g = g.gcd(c);
            }
            if g == UBig::ONE {
                return false;
            }
        }
    }
    if g <= UBig::ONE {
        return false;
    }
    let g_ibig = IBig::from(g);
    for c in coefs.iter_mut() {
        if !c.is_zero() {
            *c = &*c / &g_ibig;
        }
    }
    *const_ = ceil_div(const_, &g_ibig);
    true
}

/// Stein's binary GCD on `u64` (returns `0` when both arguments are `0`).
#[inline]
pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// Exact floor division `⌊a / b⌋` for `b > 0`.
#[inline]
pub(crate) fn floor_div_i128(a: i128, b: i128) -> i128 {
    debug_assert!(b > 0);
    a.div_euclid(b)
}

/// Exact ceiling division `⌈a / b⌉` for `b > 0`.
#[inline]
pub(crate) fn ceil_div_i128(a: i128, b: i128) -> i128 {
    debug_assert!(b > 0);
    let q = a.div_euclid(b);
    let r = a.rem_euclid(b);
    if r != 0 { q + 1 } else { q }
}

/// Pugh's symmetric remainder `a − m · ⌊(2a + m) / (2m)⌋` for `m > 0`.
#[inline]
pub(crate) fn mod_hat_i64(a: i64, m: i64) -> i64 {
    debug_assert!(m > 0);
    let a128 = i128::from(a);
    let m128 = i128::from(m);
    let q = floor_div_i128(2 * a128 + m128, 2 * m128);
    (a128 - m128 * q) as i64
}
