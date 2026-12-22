//! Exact decision procedure and model generator for conjunctions of linear
//! integer constraints using Pugh's Omega test.
//!
//! Reference: W. Pugh, *"The Omega Test: a fast and practical integer
//! programming algorithm for dependence analysis"*, Supercomputing 1991;
//! CACM 35(8), 1992.
//!
//! # Algorithm Overview
//! 1. **Normalization**: Every constraint is divided by the GCD of its
//!    coefficients; inequality constants are tightened via exact floor division,
//!    and unsatisfiable / tautological rows are resolved immediately.
//! 2. **Canonicalization & implicit equality detection**: Parallel rows are
//!    merged to the tightest constant, contradictory opposite pairs are refuted
//!    in `O(1)`, and matching opposite inequalities `e + c ≥ 0 ∧ −e − c ≥ 0`
//!    are promoted to exact equalities `e + c = 0`.
//! 3. **Equality elimination**: Unit-coefficient equalities are substituted
//!    directly (preferring the sparsest unit equality); non-unit equalities are
//!    reduced using Pugh's symmetric modulo `mod_hat` and an auxiliary variable.
//! 4. **Fourier–Motzkin inequality elimination**: One-sided variables are
//!    eliminated immediately; exact eliminations (unit lower or unit upper
//!    coefficients) are preferred next; otherwise the dark shadow proves
//!    satisfiability, the real shadow refutes it, and grey-shadow splinters
//!    resolve the gap up to [`MAX_SPLINTERS`].
//! 5. **Exact model reconstruction**: [`Problem::solve_model`] unwinds every
//!    substitution, shadow projection, and splinter flip to construct a concrete
//!    integer assignment `Vec<i64>` satisfying every constraint.

use core::hash::BuildHasher;

use dashu_int::ops::{DivRem, Gcd, UnsignedAbs};
use dashu_int::{IBig, Sign, UBig};
use foldhash::fast::FixedState;
use hashbrown::HashTable;
use smallvec::{SmallVec, smallvec};

use crate::big::{
    ceil_div, ceil_div_i128, floor_div, floor_div_i128, gcd_u64, mod_hat, mod_hat_i64,
};

/// Maximum number of grey-shadow splinter cases explored in one decision
/// before returning [`PresburgerError::TooHard`].
pub const MAX_SPLINTERS: usize = 4096;

/// Errors returned when the Omega test cannot complete a decision.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PresburgerError {
    /// An intermediate coefficient, constant, or reconstructed model value
    /// fell outside `i64`.
    #[error("presburger: coefficient overflow")]
    Overflow,
    /// Splinter enumeration exceeded [`MAX_SPLINTERS`].
    #[error("presburger: too many splinters")]
    TooHard,
    /// A constraint had more coefficients than the problem's variable count.
    #[error("presburger: constraint over {got} variables in a problem of {vars}")]
    ArityMismatch {
        /// Number of coefficients in the offending constraint.
        got: usize,
        /// Number of variables declared in the problem.
        vars: usize,
    },
}

/// A linear integer constraint:
/// - `Σ coef[i]·xᵢ + const_ = 0` when `eq` is `true`, or
/// - `Σ coef[i]·xᵢ + const_ ≥ 0` when `eq` is `false`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constraint {
    /// Variable coefficients (missing trailing entries are implicitly `0`).
    pub coef: SmallVec<[i64; 8]>,
    /// Constant term.
    pub const_: i64,
    /// `true` for equality (`= 0`), `false` for inequality (`≥ 0`).
    pub eq: bool,
}

impl Constraint {
    /// Creates an equality constraint `Σ coef[i]·xᵢ + const_ = 0`.
    #[must_use]
    pub fn eq(coef: impl Into<SmallVec<[i64; 8]>>, const_: i64) -> Self {
        Self {
            coef: coef.into(),
            const_,
            eq: true,
        }
    }

    /// Creates an inequality constraint `Σ coef[i]·xᵢ + const_ ≥ 0`.
    #[must_use]
    pub fn ge(coef: impl Into<SmallVec<[i64; 8]>>, const_: i64) -> Self {
        Self {
            coef: coef.into(),
            const_,
            eq: false,
        }
    }
}

/// A conjunction of linear integer constraints over `vars` variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// Number of integer variables `x₀, …, x_{vars-1}`.
    pub vars: usize,
    /// Conjoined linear constraints.
    pub cons: Vec<Constraint>,
}

impl Problem {
    /// Creates an empty problem over `vars` integer variables.
    #[must_use]
    pub fn new(vars: usize) -> Self {
        Self {
            vars,
            cons: Vec::new(),
        }
    }

    /// Creates a problem with the given variable count and constraints.
    #[must_use]
    pub fn with_constraints(vars: usize, cons: Vec<Constraint>) -> Self {
        Self { vars, cons }
    }

    /// Appends a constraint to this problem.
    pub fn push(&mut self, constraint: Constraint) {
        self.cons.push(constraint);
    }

    /// Evaluates whether `model` (of length `self.vars`) satisfies every
    /// constraint in the problem using exact arithmetic (`i128` fast path with
    /// `IBig` fallback so large sums never overflow).
    #[must_use]
    pub fn satisfies(&self, model: &[i64]) -> bool {
        if model.len() != self.vars {
            return false;
        }
        for c in &self.cons {
            if c.coef.len() > self.vars {
                return false;
            }
            let mut sum = Some(i128::from(c.const_));
            for (&a, &x) in c.coef.iter().zip(model.iter()) {
                if let Some(acc) = sum {
                    let prod = i128::from(a) * i128::from(x);
                    sum = acc.checked_add(prod);
                } else {
                    break;
                }
            }
            let ok = match sum {
                Some(s) => {
                    if c.eq {
                        s == 0
                    } else {
                        s >= 0
                    }
                }
                None => {
                    let mut big_sum = IBig::from(c.const_);
                    for (&a, &x) in c.coef.iter().zip(model.iter()) {
                        big_sum += IBig::from(a) * IBig::from(x);
                    }
                    if c.eq {
                        big_sum.is_zero()
                    } else {
                        big_sum.sign() != Sign::Negative
                    }
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Decides whether an integer solution `x ∈ ℤ^vars` exists.
    ///
    /// Uses fast fixed-width `i64`/`i128` arithmetic and transparently falls
    /// back to an exact arbitrary-precision (`dashu_int::IBig`) Omega solver
    /// whenever intermediate coefficients exceed `i64`.
    ///
    /// Returns `Ok(true)` if satisfiable, `Ok(false)` if unsatisfiable, or
    /// `Err(PresburgerError)` if the decision cannot be completed within
    /// [`MAX_SPLINTERS`]. Never guesses on error.
    pub fn satisfiable(&self) -> Result<bool, PresburgerError> {
        let rows = self.to_rows()?;
        let mut solver = OmegaSolver::new();
        match solver.solve::<false>(rows, self.vars) {
            Err(PresburgerError::Overflow) => {
                let big_rows = self.to_big_rows()?;
                let mut big_solver = BigOmegaSolver::new();
                Ok(big_solver.solve::<false>(big_rows, self.vars)?.is_some())
            }
            res => Ok(res?.is_some()),
        }
    }

    /// Decides satisfiability and, when satisfiable, returns a concrete
    /// integer assignment `x ∈ ℤ^vars` (fitting in `i64`) satisfying every
    /// constraint.
    ///
    /// Transparently falls back to exact `dashu_int::IBig` arithmetic on
    /// intermediate `i64` overflow, returning [`PresburgerError::Overflow`]
    /// only if the final reconstructed solution itself does not fit in `i64`.
    pub fn solve_model(&self) -> Result<Option<Vec<i64>>, PresburgerError> {
        let rows = self.to_rows()?;
        let mut solver = OmegaSolver::new();
        let model = match solver.solve::<true>(rows, self.vars) {
            Err(PresburgerError::Overflow) => {
                let big_rows = self.to_big_rows()?;
                let mut big_solver = BigOmegaSolver::new();
                match big_solver.solve::<true>(big_rows, self.vars)? {
                    Some(big_model) => {
                        let mut out = Vec::with_capacity(big_model.len());
                        for val in big_model {
                            out.push(i64::try_from(&val).map_err(|_| PresburgerError::Overflow)?);
                        }
                        Some(out)
                    }
                    None => None,
                }
            }
            res => res?,
        };
        if let Some(ref m) = model {
            debug_assert!(
                self.satisfies(m),
                "internal error: reconstructed Omega model does not satisfy constraints"
            );
        }
        Ok(model)
    }

    fn to_big_rows(&self) -> Result<Vec<BigRow>, PresburgerError> {
        let mut rows = Vec::with_capacity(self.cons.len());
        for c in &self.cons {
            if c.coef.len() > self.vars {
                return Err(PresburgerError::ArityMismatch {
                    got: c.coef.len(),
                    vars: self.vars,
                });
            }
            let mut coef = SmallVec::with_capacity(self.vars);
            for &a in &c.coef {
                coef.push(IBig::from(a));
            }
            coef.resize(self.vars, IBig::ZERO);
            rows.push(BigRow {
                coef,
                c: IBig::from(c.const_),
                eq: c.eq,
            });
        }
        Ok(rows)
    }

    fn to_rows(&self) -> Result<Vec<Row>, PresburgerError> {
        let mut rows = Vec::with_capacity(self.cons.len());
        for c in &self.cons {
            if c.coef.len() > self.vars {
                return Err(PresburgerError::ArityMismatch {
                    got: c.coef.len(),
                    vars: self.vars,
                });
            }
            let mut coef = SmallVec::with_capacity(self.vars);
            coef.extend_from_slice(&c.coef);
            coef.resize(self.vars, 0);
            rows.push(Row {
                coef,
                c: c.const_,
                eq: c.eq,
            });
        }
        Ok(rows)
    }
}

#[derive(Clone)]
struct Row {
    coef: SmallVec<[i64; 8]>,
    c: i64,
    eq: bool,
}

enum NormResult {
    Keep,
    Tautology,
    Contradiction,
}

/// Normalizes a row by dividing coefficients by their GCD and tightening
/// inequality constants via floor division. Never overflows `i64`.
fn normalize(r: &mut Row) -> NormResult {
    let mut g: u64 = 0;
    for &a in &r.coef {
        if a != 0 {
            g = gcd_u64(g, a.unsigned_abs());
            if g == 1 {
                return NormResult::Keep;
            }
        }
    }
    if g == 0 {
        let sat = if r.eq { r.c == 0 } else { r.c >= 0 };
        return if sat {
            NormResult::Tautology
        } else {
            NormResult::Contradiction
        };
    }
    let g128 = i128::from(g);
    let c128 = i128::from(r.c);
    if r.eq {
        if c128.rem_euclid(g128) != 0 {
            return NormResult::Contradiction;
        }
        r.c = (c128 / g128) as i64;
    } else {
        r.c = floor_div_i128(c128, g128) as i64;
    }
    for a in &mut r.coef {
        if *a != 0 {
            *a = (i128::from(*a) / g128) as i64;
        }
    }
    NormResult::Keep
}

/// Computes `x * a + y * b` with exact checked `i128` intermediates.
fn combine_i128(x: i128, a: &Row, y: i128, b: &Row, eq: bool) -> Result<Row, PresburgerError> {
    let mut coef = SmallVec::with_capacity(a.coef.len());
    for (&ca, &cb) in a.coef.iter().zip(b.coef.iter()) {
        let t1 = x
            .checked_mul(i128::from(ca))
            .ok_or(PresburgerError::Overflow)?;
        let t2 = y
            .checked_mul(i128::from(cb))
            .ok_or(PresburgerError::Overflow)?;
        let s = t1.checked_add(t2).ok_or(PresburgerError::Overflow)?;
        coef.push(i64::try_from(s).map_err(|_| PresburgerError::Overflow)?);
    }
    let tc1 = x
        .checked_mul(i128::from(a.c))
        .ok_or(PresburgerError::Overflow)?;
    let tc2 = y
        .checked_mul(i128::from(b.c))
        .ok_or(PresburgerError::Overflow)?;
    let c = tc1.checked_add(tc2).ok_or(PresburgerError::Overflow)?;
    let c = i64::try_from(c).map_err(|_| PresburgerError::Overflow)?;
    Ok(Row { coef, c, eq })
}

struct DirEntry {
    dir: SmallVec<[i64; 8]>,
    hash: u64,
    eq: Option<i128>,
    pos: Option<i128>,
    neg: Option<i128>,
}

struct OmegaSolver {
    splinters: usize,
    hash_state: FixedState,
}

impl OmegaSolver {
    fn new() -> Self {
        Self {
            splinters: 0,
            hash_state: FixedState::with_seed(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    fn hash_dir(&self, dir: &[i64]) -> u64 {
        self.hash_state.hash_one(dir)
    }

    /// Merges duplicate / parallel constraints, refutes opposite contradictions,
    /// and promotes opposite tight pairs `e + c ≥ 0 ∧ −e − c ≥ 0` to `e + c = 0`.
    ///
    /// Returns `Ok(None)` if a contradiction is detected, or `Ok(Some(rows))`.
    fn simplify_rows(&self, rows: Vec<Row>) -> Result<Option<Vec<Row>>, PresburgerError> {
        if rows.len() <= 1 {
            return Ok(Some(rows));
        }

        let mut entries: Vec<DirEntry> = Vec::with_capacity(rows.len());
        let mut table: HashTable<u32> = HashTable::with_capacity(rows.len());
        let mut unmerged: Vec<Row> = Vec::new();

        for r in rows {
            let Some(&first) = r.coef.iter().find(|&&a| a != 0) else {
                continue;
            };
            // Skip canonicalization only if negating the row would overflow i64::MIN.
            if first < 0 && r.coef.contains(&i64::MIN) {
                unmerged.push(r);
                continue;
            }
            let (dir, positive): (SmallVec<[i64; 8]>, bool) = if first > 0 {
                (r.coef, true)
            } else {
                (r.coef.iter().map(|&a| -a).collect(), false)
            };
            let h = self.hash_dir(&dir);

            let idx = if let Some(&existing) = table.find(h, |&i| entries[i as usize].dir == dir) {
                existing as usize
            } else {
                let idx = entries.len();
                entries.push(DirEntry {
                    dir,
                    hash: h,
                    eq: None,
                    pos: None,
                    neg: None,
                });
                table.insert_unique(h, idx as u32, |&i| entries[i as usize].hash);
                idx
            };

            let e = &mut entries[idx];
            if r.eq {
                let c_eq = if positive {
                    i128::from(r.c)
                } else {
                    -i128::from(r.c)
                };
                if let Some(prev) = e.eq {
                    if prev != c_eq {
                        return Ok(None);
                    }
                } else {
                    e.eq = Some(c_eq);
                }
            } else if positive {
                let c = i128::from(r.c);
                e.pos = Some(e.pos.map_or(c, |p| p.min(c)));
            } else {
                let c = i128::from(r.c);
                e.neg = Some(e.neg.map_or(c, |n| n.min(c)));
            }
        }

        let mut out = Vec::with_capacity(entries.len() + unmerged.len());
        for e in entries {
            if let Some(c_eq) = e.eq {
                if let Some(p) = e.pos
                    && p < c_eq
                {
                    return Ok(None);
                }
                if let Some(n) = e.neg
                    && n + c_eq < 0
                {
                    return Ok(None);
                }
                if let Ok(c) = i64::try_from(c_eq) {
                    out.push(Row {
                        coef: e.dir,
                        c,
                        eq: true,
                    });
                } else {
                    // Only possible when c_eq == 2^63 (original was -dir·x + i64::MIN = 0).
                    let mut neg_dir = SmallVec::with_capacity(e.dir.len());
                    for &a in &e.dir {
                        neg_dir.push(a.checked_neg().ok_or(PresburgerError::Overflow)?);
                    }
                    let neg_c = i64::try_from(-c_eq).map_err(|_| PresburgerError::Overflow)?;
                    out.push(Row {
                        coef: neg_dir,
                        c: neg_c,
                        eq: true,
                    });
                }
            } else {
                match (e.pos, e.neg) {
                    (Some(p), Some(n)) => {
                        let sum = p + n;
                        if sum < 0 {
                            return Ok(None);
                        }
                        if sum == 0 {
                            // Implicit equality: dir·x + p = 0.
                            out.push(Row {
                                coef: e.dir,
                                c: p as i64,
                                eq: true,
                            });
                        } else {
                            let mut neg_dir = SmallVec::with_capacity(e.dir.len());
                            for &a in &e.dir {
                                neg_dir.push(a.checked_neg().ok_or(PresburgerError::Overflow)?);
                            }
                            out.push(Row {
                                coef: e.dir,
                                c: p as i64,
                                eq: false,
                            });
                            out.push(Row {
                                coef: neg_dir,
                                c: n as i64,
                                eq: false,
                            });
                        }
                    }
                    (Some(p), None) => {
                        out.push(Row {
                            coef: e.dir,
                            c: p as i64,
                            eq: false,
                        });
                    }
                    (None, Some(n)) => {
                        let mut neg_dir = SmallVec::with_capacity(e.dir.len());
                        for &a in &e.dir {
                            neg_dir.push(a.checked_neg().ok_or(PresburgerError::Overflow)?);
                        }
                        out.push(Row {
                            coef: neg_dir,
                            c: n as i64,
                            eq: false,
                        });
                    }
                    (None, None) => {}
                }
            }
        }
        out.extend(unmerged);
        Ok(Some(out))
    }

    fn solve<const BUILD_MODEL: bool>(
        &mut self,
        mut cons: Vec<Row>,
        n_vars: usize,
    ) -> Result<Option<Vec<i64>>, PresburgerError> {
        // 1. Normalize all rows, dropping tautologies and failing fast on contradictions.
        let mut write = 0;
        for read in 0..cons.len() {
            match normalize(&mut cons[read]) {
                NormResult::Contradiction => return Ok(None),
                NormResult::Tautology => {}
                NormResult::Keep => {
                    if write != read {
                        cons.swap(write, read);
                    }
                    write += 1;
                }
            }
        }
        cons.truncate(write);

        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![0; n_vars]
            } else {
                Vec::new()
            }));
        }

        // 2. Canonicalize parallel constraints & promote implicit equalities.
        let Some(mut cons) = self.simplify_rows(cons)? else {
            return Ok(None);
        };
        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![0; n_vars]
            } else {
                Vec::new()
            }));
        }

        // 3. Eliminate an equality if any exists.
        // Prefer a unit-coefficient equality (sparsest first); otherwise pick
        // the equality with the smallest minimum |a_k|.
        let mut best_eq: Option<(usize, usize, u64, usize)> = None;
        for (ei, r) in cons.iter().enumerate() {
            if !r.eq {
                continue;
            }
            let mut k = 0usize;
            let mut min_abs = u64::MAX;
            let mut nnz = 0usize;
            for (i, &a) in r.coef.iter().enumerate() {
                if a != 0 {
                    nnz += 1;
                    let abs = a.unsigned_abs();
                    if abs < min_abs {
                        min_abs = abs;
                        k = i;
                    }
                }
            }
            debug_assert!(min_abs < u64::MAX);
            let better = match best_eq {
                None => true,
                Some((_, _, prev_min, prev_nnz)) => {
                    (min_abs < prev_min) || (min_abs == prev_min && nnz < prev_nnz)
                }
            };
            if better {
                best_eq = Some((ei, k, min_abs, nnz));
                if min_abs == 1 && nnz <= 2 {
                    break;
                }
            }
        }

        if let Some((ei, k, min_abs, _)) = best_eq {
            if min_abs == 1 {
                let eq = cons.swap_remove(ei);
                let next = substitute_all(&cons, &eq, k)?;
                let Some(mut model) = self.solve::<BUILD_MODEL>(next, n_vars)? else {
                    return Ok(None);
                };
                if BUILD_MODEL {
                    reconstruct_unit_eq(&eq, k, &mut model)?;
                }
                return Ok(Some(model));
            }

            // Non-unit equality: Pugh's symmetric modulo substitution.
            // Introduce σ with m = min_abs + 1 and aux:
            //   Σ mod_hat(a_i, m)·x_i − m·σ + mod_hat(c, m) = 0,
            // where aux.coef[k] = ±1.
            let m_u64 = min_abs.checked_add(1).ok_or(PresburgerError::Overflow)?;
            let m = i64::try_from(m_u64).map_err(|_| PresburgerError::Overflow)?;
            let sigma = n_vars;
            for r in &mut cons {
                r.coef.push(0);
            }
            let mut aux_coef: SmallVec<[i64; 8]> = smallvec![0; n_vars + 1];
            for (i, &a) in cons[ei].coef[..sigma].iter().enumerate() {
                aux_coef[i] = mod_hat_i64(a, m);
            }
            aux_coef[sigma] = -m;
            let aux = Row {
                coef: aux_coef,
                c: mod_hat_i64(cons[ei].c, m),
                eq: true,
            };
            debug_assert!(aux.coef[k] == 1 || aux.coef[k] == -1);

            let next = substitute_all(&cons, &aux, k)?;
            let Some(mut model) = self.solve::<BUILD_MODEL>(next, n_vars + 1)? else {
                return Ok(None);
            };
            if BUILD_MODEL {
                reconstruct_unit_eq(&aux, k, &mut model)?;
                model.pop();
            }
            return Ok(Some(model));
        }

        // 4. All rows are inequalities: Fourier–Motzkin + dark/real/grey shadows.
        self.eliminate::<BUILD_MODEL>(cons, n_vars)
    }

    fn eliminate<const BUILD_MODEL: bool>(
        &mut self,
        cons: Vec<Row>,
        n_vars: usize,
    ) -> Result<Option<Vec<i64>>, PresburgerError> {
        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![0; n_vars]
            } else {
                Vec::new()
            }));
        }

        // Choose variable to eliminate:
        // 1. One-sided variables immediately (unconstrained on the other side).
        // 2. Exact variables (all lower coefs == 1 or all upper coefs == -1).
        // 3. Fewest lower * upper pairs.
        let mut best: Option<(usize, bool, usize)> = None;
        for v in 0..n_vars {
            let mut lower = 0usize;
            let mut upper = 0usize;
            let mut unit_lower = true;
            let mut unit_upper = true;
            for r in &cons {
                let a = r.coef[v];
                if a > 0 {
                    lower += 1;
                    unit_lower = unit_lower && a == 1;
                } else if a < 0 {
                    upper += 1;
                    unit_upper = unit_upper && a == -1;
                }
            }
            if lower + upper == 0 {
                continue;
            }
            if lower == 0 || upper == 0 {
                let mut rest = Vec::with_capacity(cons.len());
                let mut involved = if BUILD_MODEL {
                    Vec::with_capacity(lower + upper)
                } else {
                    Vec::new()
                };
                for r in cons {
                    if r.coef[v] == 0 {
                        rest.push(r);
                    } else if BUILD_MODEL {
                        involved.push(r);
                    }
                }
                let Some(mut model) = self.solve::<BUILD_MODEL>(rest, n_vars)? else {
                    return Ok(None);
                };
                if BUILD_MODEL {
                    reconstruct_one_sided(v, upper == 0, &involved, &mut model)?;
                }
                return Ok(Some(model));
            }
            let exact = unit_lower || unit_upper;
            let pairs = lower.saturating_mul(upper);
            let better = match best {
                None => true,
                Some((_, best_exact, best_pairs)) => {
                    (exact && !best_exact) || (exact == best_exact && pairs < best_pairs)
                }
            };
            if better {
                best = Some((v, exact, pairs));
            }
        }

        let Some((v, best_exact, _)) = best else {
            for r in &cons {
                if r.c < 0 {
                    return Ok(None);
                }
            }
            return Ok(Some(if BUILD_MODEL {
                vec![0; n_vars]
            } else {
                Vec::new()
            }));
        };

        let mut lowers = Vec::new();
        let mut uppers = Vec::new();
        let mut rest = Vec::new();
        for r in cons {
            let a = r.coef[v];
            if a > 0 {
                lowers.push(r);
            } else if a < 0 {
                uppers.push(r);
            } else {
                rest.push(r);
            }
        }

        if best_exact {
            let real = build_shadow(&lowers, &uppers, &rest, v, false)?;
            let Some(mut model) = self.solve::<BUILD_MODEL>(real, n_vars)? else {
                return Ok(None);
            };
            if BUILD_MODEL {
                let val = pick_bounded_var(v, &lowers, &uppers, &model)?
                    .expect("exact shadow guarantees an integer value for eliminated variable");
                model[v] = val;
            }
            return Ok(Some(model));
        }

        // Dark shadow: sufficient condition for an integer solution.
        let dark = build_shadow(&lowers, &uppers, &rest, v, true)?;
        if let Some(mut model) = self.solve::<BUILD_MODEL>(dark, n_vars)? {
            if BUILD_MODEL {
                let val = pick_bounded_var(v, &lowers, &uppers, &model)?
                    .expect("dark shadow guarantees an integer value for eliminated variable");
                model[v] = val;
            }
            return Ok(Some(model));
        }

        // Real shadow: necessary condition for an integer solution.
        let real = build_shadow(&lowers, &uppers, &rest, v, false)?;
        let Some(mut model) = self.solve::<BUILD_MODEL>(real, n_vars)? else {
            return Ok(None);
        };
        if BUILD_MODEL && let Some(val) = pick_bounded_var(v, &lowers, &uppers, &model)? {
            // The real-shadow model already admits an integer value for x_v;
            // no grey-shadow splintering required.
            model[v] = val;
            return Ok(Some(model));
        }

        // Grey shadow splinters: enumerate equality slices near whichever bound
        // side yields fewer splinters.
        let can_flip = uppers.iter().all(|u| u.coef[v] != i64::MIN);
        let flip = if can_flip {
            match (
                splinter_count(&uppers, &lowers, v),
                splinter_count(&lowers, &uppers, v),
            ) {
                (Some(cu), Some(cl)) => cu < cl,
                (Some(_), None) => true,
                _ => false,
            }
        } else {
            false
        };

        if flip {
            for r in &mut lowers {
                r.coef[v] = -r.coef[v];
            }
            for r in &mut uppers {
                r.coef[v] = -r.coef[v];
            }
            core::mem::swap(&mut lowers, &mut uppers);
        }

        let max_upper = uppers
            .iter()
            .map(|u| i128::from(u.coef[v].unsigned_abs()))
            .max()
            .unwrap_or(0);

        let mut base_cons = Vec::with_capacity(lowers.len() + uppers.len() + rest.len() + 1);
        base_cons.extend(lowers.iter().cloned());
        base_cons.extend(uppers.iter().cloned());
        base_cons.extend(rest.iter().cloned());

        for l in &lowers {
            let a = i128::from(l.coef[v]);
            let num = a
                .checked_mul(max_upper)
                .and_then(|p| p.checked_sub(a))
                .and_then(|p| p.checked_sub(max_upper))
                .ok_or(PresburgerError::Overflow)?;
            let limit = floor_div_i128(num, max_upper);
            for i in 0..=limit {
                self.splinters += 1;
                if self.splinters > MAX_SPLINTERS {
                    return Err(PresburgerError::TooHard);
                }
                let eq_c = i128::from(l.c)
                    .checked_sub(i)
                    .ok_or(PresburgerError::Overflow)?;
                let eq_c = i64::try_from(eq_c).map_err(|_| PresburgerError::Overflow)?;
                let mut branch = base_cons.clone();
                branch.push(Row {
                    coef: l.coef.clone(),
                    c: eq_c,
                    eq: true,
                });
                if let Some(mut model) = self.solve::<BUILD_MODEL>(branch, n_vars)? {
                    if BUILD_MODEL && flip {
                        model[v] = model[v].checked_neg().ok_or(PresburgerError::Overflow)?;
                    }
                    return Ok(Some(model));
                }
            }
        }

        Ok(None)
    }
}

/// Substitutes unit-coefficient equality `eq` (`eq.coef[k] == ±1`) out of every
/// row in `cons`.
fn substitute_all(cons: &[Row], eq: &Row, k: usize) -> Result<Vec<Row>, PresburgerError> {
    let sign = i128::from(eq.coef[k]);
    debug_assert!(sign == 1 || sign == -1);
    let mut out = Vec::with_capacity(cons.len());
    for r in cons {
        let b = r.coef[k];
        if b != 0 {
            let scale = -(i128::from(b) * sign);
            out.push(combine_i128(1, r, scale, eq, r.eq)?);
        } else {
            out.push(r.clone());
        }
    }
    Ok(out)
}

/// Builds the real (`dark == false`) or dark (`dark == true`) Fourier–Motzkin
/// shadow eliminating variable `v`, dividing each pair by `gcd(a, b)` before
/// multiplying to minimize coefficient growth.
fn build_shadow(
    lowers: &[Row],
    uppers: &[Row],
    rest: &[Row],
    v: usize,
    dark: bool,
) -> Result<Vec<Row>, PresburgerError> {
    let mut out = Vec::with_capacity(rest.len() + lowers.len() * uppers.len());
    out.extend(rest.iter().cloned());
    for l in lowers {
        let a = l.coef[v] as u64;
        for u in uppers {
            let b = u.coef[v].unsigned_abs();
            let g = gcd_u64(a, b);
            let wa = i128::from(b / g);
            let wb = i128::from(a / g);
            let mut r = combine_i128(wa, l, wb, u, false)?;
            if dark {
                let a128 = i128::from(a);
                let b128 = i128::from(b);
                let g128 = i128::from(g);
                // Exact ⌈(a − 1)(b − 1) / g⌉; never overflows i128 since a, b ≤ 2^63.
                let offset = ((a128 - 1) * (b128 - 1) + (g128 - 1)) / g128;
                let c_new = i128::from(r.c)
                    .checked_sub(offset)
                    .ok_or(PresburgerError::Overflow)?;
                r.c = i64::try_from(c_new).map_err(|_| PresburgerError::Overflow)?;
            }
            out.push(r);
        }
    }
    Ok(out)
}

/// Estimates total splinter count for enumerating near `near` against `far`.
fn splinter_count(near: &[Row], far: &[Row], v: usize) -> Option<i128> {
    let max_far = far
        .iter()
        .map(|u| i128::from(u.coef[v].unsigned_abs()))
        .max()
        .unwrap_or(0);
    if max_far == 0 {
        return Some(0);
    }
    let mut total = 0i128;
    for l in near {
        let a = i128::from(l.coef[v].unsigned_abs());
        let num = a
            .checked_mul(max_far)?
            .checked_sub(a)?
            .checked_sub(max_far)?;
        let limit = floor_div_i128(num, max_far);
        total = total.checked_add(limit + 1)?;
    }
    Some(total)
}

/// Evaluates `r.c + Σ_{j != skip} r.coef[j] * model[j]` in checked `i128`.
fn eval_rest(r: &Row, skip: usize, model: &[i64]) -> Result<i128, PresburgerError> {
    let mut sum = i128::from(r.c);
    for (j, &a) in r.coef.iter().enumerate() {
        if j != skip && a != 0 {
            let term = i128::from(a)
                .checked_mul(i128::from(model[j]))
                .ok_or(PresburgerError::Overflow)?;
            sum = sum.checked_add(term).ok_or(PresburgerError::Overflow)?;
        }
    }
    Ok(sum)
}

/// Reconstructs `model[k]` from a unit-coefficient equality `eq` (`eq.coef[k] == ±1`).
fn reconstruct_unit_eq(eq: &Row, k: usize, model: &mut [i64]) -> Result<(), PresburgerError> {
    let sum = eval_rest(eq, k, model)?;
    let val = if eq.coef[k] == 1 {
        sum.checked_neg().ok_or(PresburgerError::Overflow)?
    } else {
        sum
    };
    model[k] = i64::try_from(val).map_err(|_| PresburgerError::Overflow)?;
    Ok(())
}

/// Reconstructs `model[v]` for a variable bounded on only one side, choosing
/// the value closest to `0` to keep magnitudes small.
fn reconstruct_one_sided(
    v: usize,
    lower_only: bool,
    involved: &[Row],
    model: &mut [i64],
) -> Result<(), PresburgerError> {
    if lower_only {
        let mut lo: Option<i128> = None;
        for r in involved {
            let a = i128::from(r.coef[v]);
            let rem = eval_rest(r, v, model)?;
            let neg_rem = rem.checked_neg().ok_or(PresburgerError::Overflow)?;
            let bound = ceil_div_i128(neg_rem, a);
            lo = Some(lo.map_or(bound, |cur| cur.max(bound)));
        }
        let val = lo.unwrap_or(0).max(0);
        model[v] = i64::try_from(val).map_err(|_| PresburgerError::Overflow)?;
    } else {
        let mut hi: Option<i128> = None;
        for r in involved {
            let b = i128::from(r.coef[v].unsigned_abs());
            let rem = eval_rest(r, v, model)?;
            let bound = floor_div_i128(rem, b);
            hi = Some(hi.map_or(bound, |cur| cur.min(bound)));
        }
        let val = hi.unwrap_or(0).min(0);
        model[v] = i64::try_from(val).map_err(|_| PresburgerError::Overflow)?;
    }
    Ok(())
}

/// Computes an integer value for `x_v` satisfying all `lowers` and `uppers`
/// given the other variables in `model`, preferring the value closest to `0`.
/// Returns `Ok(None)` if the resulting interval contains no integer.
fn pick_bounded_var(
    v: usize,
    lowers: &[Row],
    uppers: &[Row],
    model: &[i64],
) -> Result<Option<i64>, PresburgerError> {
    let mut lo = i128::MIN;
    for l in lowers {
        let a = i128::from(l.coef[v]);
        let rem = eval_rest(l, v, model)?;
        let neg_rem = rem.checked_neg().ok_or(PresburgerError::Overflow)?;
        let bound = ceil_div_i128(neg_rem, a);
        if bound > lo {
            lo = bound;
        }
    }
    let mut hi = i128::MAX;
    for u in uppers {
        let b = i128::from(u.coef[v].unsigned_abs());
        let rem = eval_rest(u, v, model)?;
        let bound = floor_div_i128(rem, b);
        if bound < hi {
            hi = bound;
        }
    }
    if lo > hi {
        return Ok(None);
    }
    let val = 0i128.clamp(lo, hi);
    Ok(Some(
        i64::try_from(val).map_err(|_| PresburgerError::Overflow)?,
    ))
}

// ===========================================================================
// Arbitrary-Precision (`dashu_int::IBig`) Exact Omega Fallback Solver
// ===========================================================================

#[derive(Clone)]
struct BigRow {
    coef: SmallVec<[IBig; 8]>,
    c: IBig,
    eq: bool,
}

fn big_normalize(r: &mut BigRow) -> NormResult {
    let mut g = UBig::ZERO;
    for a in &r.coef {
        if !a.is_zero() {
            if g.is_zero() {
                g = a.unsigned_abs();
            } else {
                g = g.gcd(a);
            }
            if g == UBig::ONE {
                return NormResult::Keep;
            }
        }
    }
    if g.is_zero() {
        let sat = if r.eq {
            r.c.is_zero()
        } else {
            r.c.sign() != Sign::Negative
        };
        return if sat {
            NormResult::Tautology
        } else {
            NormResult::Contradiction
        };
    }
    let g_big = IBig::from(g);
    if r.eq {
        let (q, rem) = (&r.c).div_rem(&g_big);
        if !rem.is_zero() {
            return NormResult::Contradiction;
        }
        r.c = q;
    } else {
        r.c = floor_div(&r.c, &g_big);
    }
    for a in &mut r.coef {
        if !a.is_zero() {
            *a = &*a / &g_big;
        }
    }
    NormResult::Keep
}

fn big_combine(x: &IBig, a: &BigRow, y: &IBig, b: &BigRow, eq: bool) -> BigRow {
    let mut coef = SmallVec::with_capacity(a.coef.len());
    for (ca, cb) in a.coef.iter().zip(b.coef.iter()) {
        coef.push(x * ca + y * cb);
    }
    let c = x * &a.c + y * &b.c;
    BigRow { coef, c, eq }
}

struct BigDirEntry {
    dir: SmallVec<[IBig; 8]>,
    hash: u64,
    eq: Option<IBig>,
    pos: Option<IBig>,
    neg: Option<IBig>,
}

struct BigOmegaSolver {
    splinters: usize,
    hash_state: FixedState,
}

impl BigOmegaSolver {
    fn new() -> Self {
        Self {
            splinters: 0,
            hash_state: FixedState::with_seed(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    fn hash_dir(&self, dir: &[IBig]) -> u64 {
        self.hash_state.hash_one(dir)
    }

    fn simplify_rows(&self, rows: Vec<BigRow>) -> Option<Vec<BigRow>> {
        if rows.len() <= 1 {
            return Some(rows);
        }

        let mut entries: Vec<BigDirEntry> = Vec::with_capacity(rows.len());
        let mut table: HashTable<u32> = HashTable::with_capacity(rows.len());

        for r in rows {
            let Some(first) = r.coef.iter().find(|a| !a.is_zero()) else {
                continue;
            };
            let positive = first.sign() == Sign::Positive;
            let dir: SmallVec<[IBig; 8]> = if positive {
                r.coef
            } else {
                r.coef.iter().map(|a| -a).collect()
            };
            let h = self.hash_dir(&dir);

            let idx = if let Some(&existing) = table.find(h, |&i| entries[i as usize].dir == dir) {
                existing as usize
            } else {
                let idx = entries.len();
                entries.push(BigDirEntry {
                    dir,
                    hash: h,
                    eq: None,
                    pos: None,
                    neg: None,
                });
                table.insert_unique(h, idx as u32, |&i| entries[i as usize].hash);
                idx
            };

            let e = &mut entries[idx];
            if r.eq {
                let c_eq = if positive { r.c } else { -r.c };
                if let Some(ref prev) = e.eq {
                    if *prev != c_eq {
                        return None;
                    }
                } else {
                    e.eq = Some(c_eq);
                }
            } else if positive {
                e.pos = Some(match e.pos.take() {
                    Some(p) => p.min(r.c),
                    None => r.c,
                });
            } else {
                e.neg = Some(match e.neg.take() {
                    Some(n) => n.min(r.c),
                    None => r.c,
                });
            }
        }

        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            if let Some(c_eq) = e.eq {
                if let Some(ref p) = e.pos
                    && p < &c_eq
                {
                    return None;
                }
                if let Some(ref n) = e.neg
                    && (n + &c_eq).sign() == Sign::Negative
                {
                    return None;
                }
                out.push(BigRow {
                    coef: e.dir,
                    c: c_eq,
                    eq: true,
                });
            } else {
                match (e.pos, e.neg) {
                    (Some(p), Some(n)) => {
                        let sum = &p + &n;
                        if sum.sign() == Sign::Negative {
                            return None;
                        }
                        if sum.is_zero() {
                            out.push(BigRow {
                                coef: e.dir,
                                c: p,
                                eq: true,
                            });
                        } else {
                            let neg_dir: SmallVec<[IBig; 8]> = e.dir.iter().map(|a| -a).collect();
                            out.push(BigRow {
                                coef: e.dir,
                                c: p,
                                eq: false,
                            });
                            out.push(BigRow {
                                coef: neg_dir,
                                c: n,
                                eq: false,
                            });
                        }
                    }
                    (Some(p), None) => {
                        out.push(BigRow {
                            coef: e.dir,
                            c: p,
                            eq: false,
                        });
                    }
                    (None, Some(n)) => {
                        let neg_dir: SmallVec<[IBig; 8]> = e.dir.iter().map(|a| -a).collect();
                        out.push(BigRow {
                            coef: neg_dir,
                            c: n,
                            eq: false,
                        });
                    }
                    (None, None) => {}
                }
            }
        }
        Some(out)
    }

    fn solve<const BUILD_MODEL: bool>(
        &mut self,
        mut cons: Vec<BigRow>,
        n_vars: usize,
    ) -> Result<Option<Vec<IBig>>, PresburgerError> {
        let mut write = 0;
        for read in 0..cons.len() {
            match big_normalize(&mut cons[read]) {
                NormResult::Contradiction => return Ok(None),
                NormResult::Tautology => {}
                NormResult::Keep => {
                    if write != read {
                        cons.swap(write, read);
                    }
                    write += 1;
                }
            }
        }
        cons.truncate(write);

        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![IBig::ZERO; n_vars]
            } else {
                Vec::new()
            }));
        }

        let Some(mut cons) = self.simplify_rows(cons) else {
            return Ok(None);
        };
        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![IBig::ZERO; n_vars]
            } else {
                Vec::new()
            }));
        }

        // Eliminate an equality if any exists.
        let mut best_eq: Option<(usize, usize, UBig, usize)> = None;
        for (ei, r) in cons.iter().enumerate() {
            if !r.eq {
                continue;
            }
            let mut k = 0usize;
            let mut min_abs: Option<UBig> = None;
            let mut nnz = 0usize;
            for (i, a) in r.coef.iter().enumerate() {
                if !a.is_zero() {
                    nnz += 1;
                    let abs = a.unsigned_abs();
                    if min_abs.as_ref().is_none_or(|cur| &abs < cur) {
                        min_abs = Some(abs);
                        k = i;
                    }
                }
            }
            let min_abs = min_abs.expect("normalized equality has nonzero coefficient");
            let better = match best_eq {
                None => true,
                Some((_, _, ref prev_min, prev_nnz)) => {
                    (&min_abs < prev_min) || (&min_abs == prev_min && nnz < prev_nnz)
                }
            };
            if better {
                let done = min_abs == UBig::ONE && nnz <= 2;
                best_eq = Some((ei, k, min_abs, nnz));
                if done {
                    break;
                }
            }
        }

        if let Some((ei, k, min_abs, _)) = best_eq {
            if min_abs == UBig::ONE {
                let eq = cons.swap_remove(ei);
                let next = big_substitute_all(&cons, &eq, k);
                let Some(mut model) = self.solve::<BUILD_MODEL>(next, n_vars)? else {
                    return Ok(None);
                };
                if BUILD_MODEL {
                    big_reconstruct_unit_eq(&eq, k, &mut model);
                }
                return Ok(Some(model));
            }

            // Non-unit equality: Pugh's symmetric modulo substitution in `IBig`.
            let m = IBig::from(min_abs) + IBig::ONE;
            let sigma = n_vars;
            for r in &mut cons {
                r.coef.push(IBig::ZERO);
            }
            let mut aux_coef: SmallVec<[IBig; 8]> = smallvec![IBig::ZERO; n_vars + 1];
            for (i, a) in cons[ei].coef[..sigma].iter().enumerate() {
                aux_coef[i] = mod_hat(a, &m);
            }
            aux_coef[sigma] = -&m;
            let aux = BigRow {
                coef: aux_coef,
                c: mod_hat(&cons[ei].c, &m),
                eq: true,
            };
            debug_assert!(aux.coef[k] == IBig::ONE || aux.coef[k] == IBig::NEG_ONE);

            let next = big_substitute_all(&cons, &aux, k);
            let Some(mut model) = self.solve::<BUILD_MODEL>(next, n_vars + 1)? else {
                return Ok(None);
            };
            if BUILD_MODEL {
                big_reconstruct_unit_eq(&aux, k, &mut model);
                model.pop();
            }
            return Ok(Some(model));
        }

        self.eliminate::<BUILD_MODEL>(cons, n_vars)
    }

    fn eliminate<const BUILD_MODEL: bool>(
        &mut self,
        cons: Vec<BigRow>,
        n_vars: usize,
    ) -> Result<Option<Vec<IBig>>, PresburgerError> {
        if cons.is_empty() {
            return Ok(Some(if BUILD_MODEL {
                vec![IBig::ZERO; n_vars]
            } else {
                Vec::new()
            }));
        }

        let mut best: Option<(usize, bool, usize)> = None;
        for v in 0..n_vars {
            let mut lower = 0usize;
            let mut upper = 0usize;
            let mut unit_lower = true;
            let mut unit_upper = true;
            for r in &cons {
                let a = &r.coef[v];
                if !a.is_zero() {
                    if a.sign() == Sign::Positive {
                        lower += 1;
                        unit_lower = unit_lower && *a == IBig::ONE;
                    } else {
                        upper += 1;
                        unit_upper = unit_upper && *a == IBig::NEG_ONE;
                    }
                }
            }
            if lower + upper == 0 {
                continue;
            }
            if lower == 0 || upper == 0 {
                let mut rest = Vec::with_capacity(cons.len());
                let mut involved = if BUILD_MODEL {
                    Vec::with_capacity(lower + upper)
                } else {
                    Vec::new()
                };
                for r in cons {
                    if r.coef[v].is_zero() {
                        rest.push(r);
                    } else if BUILD_MODEL {
                        involved.push(r);
                    }
                }
                let Some(mut model) = self.solve::<BUILD_MODEL>(rest, n_vars)? else {
                    return Ok(None);
                };
                if BUILD_MODEL {
                    big_reconstruct_one_sided(v, upper == 0, &involved, &mut model);
                }
                return Ok(Some(model));
            }
            let exact = unit_lower || unit_upper;
            let pairs = lower.saturating_mul(upper);
            let better = match best {
                None => true,
                Some((_, best_exact, best_pairs)) => {
                    (exact && !best_exact) || (exact == best_exact && pairs < best_pairs)
                }
            };
            if better {
                best = Some((v, exact, pairs));
            }
        }

        let Some((v, best_exact, _)) = best else {
            for r in &cons {
                if r.c.sign() == Sign::Negative {
                    return Ok(None);
                }
            }
            return Ok(Some(if BUILD_MODEL {
                vec![IBig::ZERO; n_vars]
            } else {
                Vec::new()
            }));
        };

        let mut lowers = Vec::new();
        let mut uppers = Vec::new();
        let mut rest = Vec::new();
        for r in cons {
            if r.coef[v].is_zero() {
                rest.push(r);
            } else if r.coef[v].sign() == Sign::Positive {
                lowers.push(r);
            } else {
                uppers.push(r);
            }
        }

        if best_exact {
            let real = big_build_shadow(&lowers, &uppers, &rest, v, false);
            let Some(mut model) = self.solve::<BUILD_MODEL>(real, n_vars)? else {
                return Ok(None);
            };
            if BUILD_MODEL {
                let val = big_pick_bounded_var(v, &lowers, &uppers, &model)
                    .expect("exact shadow guarantees an integer value for eliminated variable");
                model[v] = val;
            }
            return Ok(Some(model));
        }

        // Dark shadow: sufficient condition.
        let dark = big_build_shadow(&lowers, &uppers, &rest, v, true);
        if let Some(mut model) = self.solve::<BUILD_MODEL>(dark, n_vars)? {
            if BUILD_MODEL {
                let val = big_pick_bounded_var(v, &lowers, &uppers, &model)
                    .expect("dark shadow guarantees an integer value for eliminated variable");
                model[v] = val;
            }
            return Ok(Some(model));
        }

        // Real shadow: necessary condition.
        let real = big_build_shadow(&lowers, &uppers, &rest, v, false);
        let Some(mut model) = self.solve::<BUILD_MODEL>(real, n_vars)? else {
            return Ok(None);
        };
        if BUILD_MODEL && let Some(val) = big_pick_bounded_var(v, &lowers, &uppers, &model) {
            model[v] = val;
            return Ok(Some(model));
        }

        // Grey shadow splinters.
        let flip = big_splinter_count(&uppers, &lowers, v) < big_splinter_count(&lowers, &uppers, v);
        if flip {
            for r in &mut lowers {
                r.coef[v] = -&r.coef[v];
            }
            for r in &mut uppers {
                r.coef[v] = -&r.coef[v];
            }
            core::mem::swap(&mut lowers, &mut uppers);
        }

        let max_upper = uppers
            .iter()
            .map(|u| IBig::from((&u.coef[v]).unsigned_abs()))
            .max()
            .unwrap_or(IBig::ZERO);

        let mut base_cons = Vec::with_capacity(lowers.len() + uppers.len() + rest.len() + 1);
        base_cons.extend(lowers.iter().cloned());
        base_cons.extend(uppers.iter().cloned());
        base_cons.extend(rest.iter().cloned());

        for l in &lowers {
            let a = &l.coef[v];
            let num = a * &max_upper - a - &max_upper;
            let limit = floor_div(&num, &max_upper);
            let mut i = IBig::ZERO;
            while i <= limit {
                self.splinters += 1;
                if self.splinters > MAX_SPLINTERS {
                    return Err(PresburgerError::TooHard);
                }
                let mut branch = base_cons.clone();
                branch.push(BigRow {
                    coef: l.coef.clone(),
                    c: &l.c - &i,
                    eq: true,
                });
                if let Some(mut model) = self.solve::<BUILD_MODEL>(branch, n_vars)? {
                    if BUILD_MODEL && flip {
                        model[v] = -&model[v];
                    }
                    return Ok(Some(model));
                }
                i += IBig::ONE;
            }
        }

        Ok(None)
    }
}

fn big_substitute_all(cons: &[BigRow], eq: &BigRow, k: usize) -> Vec<BigRow> {
    let sign = &eq.coef[k];
    debug_assert!(*sign == IBig::ONE || *sign == IBig::NEG_ONE);
    let mut out = Vec::with_capacity(cons.len());
    for r in cons {
        let b = &r.coef[k];
        if !b.is_zero() {
            let scale = -(b * sign);
            out.push(big_combine(&IBig::ONE, r, &scale, eq, r.eq));
        } else {
            out.push(r.clone());
        }
    }
    out
}

fn big_build_shadow(
    lowers: &[BigRow],
    uppers: &[BigRow],
    rest: &[BigRow],
    v: usize,
    dark: bool,
) -> Vec<BigRow> {
    let mut out = Vec::with_capacity(rest.len() + lowers.len() * uppers.len());
    out.extend(rest.iter().cloned());
    for l in lowers {
        let a = (&l.coef[v]).unsigned_abs();
        for u in uppers {
            let b = (&u.coef[v]).unsigned_abs();
            let g = (&a).gcd(&b);
            let wa = IBig::from(&b / &g);
            let wb = IBig::from(&a / &g);
            let mut r = big_combine(&wa, l, &wb, u, false);
            if dark {
                let a_big = IBig::from(a.clone());
                let b_big = IBig::from(b);
                let g_big = IBig::from(g);
                let offset = ceil_div(&((a_big - IBig::ONE) * (b_big - IBig::ONE)), &g_big);
                r.c -= offset;
            }
            out.push(r);
        }
    }
    out
}

fn big_splinter_count(near: &[BigRow], far: &[BigRow], v: usize) -> IBig {
    let max_far = far
        .iter()
        .map(|u| IBig::from((&u.coef[v]).unsigned_abs()))
        .max()
        .unwrap_or(IBig::ZERO);
    if max_far.is_zero() {
        return IBig::ZERO;
    }
    let mut total = IBig::ZERO;
    for l in near {
        let a = IBig::from((&l.coef[v]).unsigned_abs());
        let num = &a * &max_far - &a - &max_far;
        let limit = floor_div(&num, &max_far);
        total += limit + IBig::ONE;
    }
    total
}

fn big_eval_rest(r: &BigRow, skip: usize, model: &[IBig]) -> IBig {
    let mut sum = r.c.clone();
    for (j, a) in r.coef.iter().enumerate() {
        if j != skip && !a.is_zero() {
            sum += a * &model[j];
        }
    }
    sum
}

fn big_reconstruct_unit_eq(eq: &BigRow, k: usize, model: &mut [IBig]) {
    let sum = big_eval_rest(eq, k, model);
    model[k] = if eq.coef[k] == IBig::ONE { -sum } else { sum };
}

fn big_reconstruct_one_sided(v: usize, lower_only: bool, involved: &[BigRow], model: &mut [IBig]) {
    if lower_only {
        let mut lo: Option<IBig> = None;
        for r in involved {
            let rem = big_eval_rest(r, v, model);
            let bound = ceil_div(&(-rem), &r.coef[v]);
            lo = Some(match lo {
                Some(cur) => cur.max(bound),
                None => bound,
            });
        }
        model[v] = lo.unwrap_or(IBig::ZERO).max(IBig::ZERO);
    } else {
        let mut hi: Option<IBig> = None;
        for r in involved {
            let b = IBig::from((&r.coef[v]).unsigned_abs());
            let rem = big_eval_rest(r, v, model);
            let bound = floor_div(&rem, &b);
            hi = Some(match hi {
                Some(cur) => cur.min(bound),
                None => bound,
            });
        }
        model[v] = hi.unwrap_or(IBig::ZERO).min(IBig::ZERO);
    }
}

fn big_pick_bounded_var(
    v: usize,
    lowers: &[BigRow],
    uppers: &[BigRow],
    model: &[IBig],
) -> Option<IBig> {
    let mut lo: Option<IBig> = None;
    for l in lowers {
        let rem = big_eval_rest(l, v, model);
        let bound = ceil_div(&(-rem), &l.coef[v]);
        lo = Some(match lo {
            Some(cur) => cur.max(bound),
            None => bound,
        });
    }
    let mut hi: Option<IBig> = None;
    for u in uppers {
        let b = IBig::from((&u.coef[v]).unsigned_abs());
        let rem = big_eval_rest(u, v, model);
        let bound = floor_div(&rem, &b);
        hi = Some(match hi {
            Some(cur) => cur.min(bound),
            None => bound,
        });
    }
    match (lo, hi) {
        (Some(l), Some(h)) => {
            if l > h {
                None
            } else if l.sign() == Sign::Positive {
                Some(l)
            } else if h.sign() == Sign::Negative {
                Some(h)
            } else {
                Some(IBig::ZERO)
            }
        }
        (Some(l), None) => Some(l.max(IBig::ZERO)),
        (None, Some(h)) => Some(h.min(IBig::ZERO)),
        (None, None) => Some(IBig::ZERO),
    }
}
