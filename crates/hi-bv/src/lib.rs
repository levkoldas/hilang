//! Reduced ordered complemented-edge BDDs (BCDDs), Z/2^64 polynomial ring
//! normalization, Granlund–Montgomery magic-division verification, and concrete
//! MIR bit-vector / IEEE-754 binary64 evaluation for HILANG.

mod abstract_pass;
mod bdd;
mod expr;
mod ops;
mod ring;

pub use bdd::{ArenaProver, CLAIM_LIMIT, Prover, prove_equal, prove_equal_in_arena};
pub use expr::{
    BvExprId, DecodeError, Expr, ExprArena, ExprNode, MAX_DECODE_DEPTH, MAX_DECODE_VAR_ID,
    OP_COUNT, OP_REF, Op, canonical, decode, encode, eval, same_up_to_commutation,
};
pub use ops::{eval_op, float_to_int, mul_hi_signed, mul_hi_unsigned};
pub use ring::{
    RING_LIMIT, RING_PRODUCT_LIMIT, ring_equal, ring_equal_in_arena, ring_key, ring_key_in_arena,
};

/// Proof relation that established equivalence between two bit-vector expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Relation {
    /// Proved via Z/2^64 commutative-ring polynomial normal form.
    Ring,
    /// Proved via the 3-stage BCDD prover.
    Bdd,
}

impl Relation {
    /// Wire name of this proof relation (`"ring"` or `"bdd"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Bdd => "bdd",
        }
    }
}

/// Proves `a ≡ b`: checks the Z/2^64 ring normal form first (cheap and complete
/// for polynomial identities including variable×variable products), then falls
/// back to the 3-stage BCDD prover capped at `limit` nodes.
pub fn equivalent(a: &Expr, b: &Expr, limit: usize) -> Option<Relation> {
    if ring_equal(a, b) {
        return Some(Relation::Ring);
    }
    if prove_equal(a, b, limit) {
        return Some(Relation::Bdd);
    }
    None
}

/// Arena-native variant of [`equivalent`].
pub fn equivalent_in_arena(
    arena: &ExprArena,
    a: BvExprId,
    b: BvExprId,
    limit: usize,
) -> Option<Relation> {
    if ring_equal_in_arena(arena, a, b) {
        return Some(Relation::Ring);
    }
    if prove_equal_in_arena(arena, a, b, limit) {
        return Some(Relation::Bdd);
    }
    None
}

impl ExprArena {
    /// Proves `a ≡ b` via Z/2^64 ring normalization, else the 3-stage BCDD prover.
    #[inline]
    pub fn equivalent(&self, a: BvExprId, b: BvExprId, limit: usize) -> Option<Relation> {
        equivalent_in_arena(self, a, b, limit)
    }

    /// Division-free signed quotient template `x / d` over `x = Var(0)` in this arena.
    pub fn signed_div_template(&mut self, d: i64, m: i64, s: u64) -> BvExprId {
        let x = self.var(0);
        let abs = d.unsigned_abs();
        if m == 0 {
            if abs == 1 {
                return x;
            }
            let sign = self.sar(x, 63);
            let mask = self.const_val(abs.wrapping_sub(1));
            let bias = self.and(sign, mask);
            let biased = self.add(x, bias);
            let q = self.sar(biased, s);
            if d < 0 {
                let zero = self.const_val(0);
                return self.sub(zero, q);
            }
            return q;
        }
        let mc = self.const_val(m as u64);
        let mut q = self.mul_hi(x, mc);
        if d > 0 && m < 0 {
            q = self.add(q, x);
        }
        if d < 0 && m > 0 {
            q = self.sub(q, x);
        }
        if s > 0 {
            q = self.sar(q, s);
        }
        let qsign = self.sar(q, 63);
        self.sub(q, qsign)
    }

    /// Division-free signed remainder template `x % d` over `x = Var(0)` in this arena.
    pub fn signed_mod_template(&mut self, d: i64, m: i64, s: u64) -> BvExprId {
        let x = self.var(0);
        let abs = d.unsigned_abs();
        if abs == 1 {
            return self.const_val(0);
        }
        if m == 0 {
            let sign = self.sar(x, 63);
            let mask = self.const_val(abs.wrapping_sub(1));
            let bias = self.and(sign, mask);
            let biased = self.add(x, bias);
            let neg_abs = self.const_val(abs.wrapping_neg());
            let trunc = self.and(biased, neg_abs);
            return self.sub(x, trunc);
        }
        let q = self.signed_div_template(d, m, s);
        let dc = self.const_val(d as u64);
        let prod = self.mul(q, dc);
        self.sub(x, prod)
    }
}

/// Checks the Granlund–Montgomery hypothesis for signed 64-bit division by `d`
/// with magic multiplier `m` and shift `s` (Hacker's Delight, 2nd ed., §10-1,
/// Theorem DC2 with W = 64, p = 64 + s): letting `m'` be the unsigned multiplier
/// for `|d|` (`m mod 2^64` for `d > 0`, `(-m) mod 2^64` for `d < 0`), it must
/// satisfy `2^p < m' * |d| <= 2^p + 2^(s + 1)`.
///
/// A zero multiplier represents the shift form for power-of-two `|d| = 2^s`
/// (`s <= 62`, `d != -1`).
pub fn magic_valid(d: i64, m: i64, s: u64) -> bool {
    if m == 0 {
        return s <= 62 && d != -1 && (d == (1i64 << s) || d == -(1i64 << s));
    }
    if d == 0 || d == -1 || d == 1 || s > 63 {
        return false;
    }
    let ad = d.unsigned_abs() as u128;
    let mm = (if d < 0 {
        (m as u64).wrapping_neg()
    } else {
        m as u64
    }) as u128;
    // Max product: (2^64 - 1) * 2^63 = 2^127 - 2^63 < u128::MAX.
    // Max hi bound (s = 63): 2^127 + 2^64 < u128::MAX. No overflow possible.
    let lhs = mm * ad;
    let lo = 1u128 << (64 + s);
    let hi = lo + (1u128 << (s + 1));
    lhs > lo && lhs <= hi
}

/// Division-free quotient `x / d` over `x = Var(0)` as emitted by the backend:
/// the shift form when `|d|` is a power of two (`m == 0`), or the
/// Granlund–Montgomery multiply-high form with magic multiplier `m` and shift `s`.
pub fn signed_div_template(d: i64, m: i64, s: u64) -> Expr {
    let x = Expr::var(0);
    let abs = d.unsigned_abs();
    if m == 0 {
        if abs == 1 {
            return x;
        }
        let bias = Expr::and(Expr::sar(x.clone(), 63), Expr::const_val(abs.wrapping_sub(1)));
        let q = Expr::sar(Expr::add(x, bias), s);
        if d < 0 {
            return Expr::sub(Expr::const_val(0), q);
        }
        return q;
    }
    let mut q = Expr::mul_hi(x.clone(), Expr::const_val(m as u64));
    if d > 0 && m < 0 {
        q = Expr::add(q, x);
    } else if d < 0 && m > 0 {
        q = Expr::sub(q, x);
    }
    if s > 0 {
        q = Expr::sar(q, s);
    }
    Expr::sub(q.clone(), Expr::sar(q, 63))
}

/// Division-free remainder `x % d` over `x = Var(0)` as emitted by the backend.
pub fn signed_mod_template(d: i64, m: i64, s: u64) -> Expr {
    let x = Expr::var(0);
    let abs = d.unsigned_abs();
    if abs == 1 {
        return Expr::const_val(0);
    }
    if m == 0 {
        let bias = Expr::and(Expr::sar(x.clone(), 63), Expr::const_val(abs.wrapping_sub(1)));
        return Expr::sub(
            x.clone(),
            Expr::and(Expr::add(x, bias), Expr::const_val(abs.wrapping_neg())),
        );
    }
    Expr::sub(
        x,
        Expr::mul(signed_div_template(d, m, s), Expr::const_val(d as u64)),
    )
}

/// Checks a magic-division claim: `(d, m, s)` satisfies [`magic_valid`] and `rhs`
/// (over dividend `Var(0)`) matches the emitted quotient (or remainder when
/// `is_mod`) template — syntactically up to commutation, else by a BCDD proof
/// capped at `limit` nodes.
pub fn division_matches(is_mod: bool, d: i64, m: i64, s: u64, rhs: &Expr, limit: usize) -> bool {
    if !magic_valid(d, m, s) {
        return false;
    }
    let t = if is_mod {
        signed_mod_template(d, m, s)
    } else {
        signed_div_template(d, m, s)
    };
    let (ct, cr, _) = canonical(&t, rhs);
    same_up_to_commutation(&ct, &cr) || prove_equal(&ct, &cr, limit)
}

#[cfg(test)]
mod tests;
