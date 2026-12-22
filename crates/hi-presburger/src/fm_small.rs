//! Fast flat-matrix dense Fourier–Motzkin elimination with Chvátal–Gomory cuts.
//!
//! Each row represents a linear integer inequality in `≤ 0` form:
//!
//! `Σ coef[k]·xₖ + const_ ≤ 0`
//!
//! Coefficients are stored densely in a flat row-major `Vec<i64>` and constants
//! in a parallel `Vec<i128>` using native Rust 128-bit checked arithmetic.
//! Row deduplication uses `hashbrown::HashTable` with `foldhash::fast::FixedState`.
//! Every derived row records its exact parent indices and positive combination
//! weights so callers (`hi-core`, `hi-kernel`) can reconstruct Farkas /
//! Chvátal–Gomory refutation proofs without re-solving.

use core::hash::BuildHasher;

use dashu_int::IBig;
use foldhash::fast::FixedState;
use hashbrown::HashTable;

use crate::big::{ceil_div_i128, gcd_u64};

/// Maximum active rows permitted in a single elimination round before
/// [`FmOutcome::BudgetExceeded`] is returned.
pub const ROW_BUDGET: usize = 2048;

/// Identifier of a row stored inside [`FmSmall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowId(pub u32);

/// Provenance of a row inside [`FmSmall`] for proof reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOrigin {
    /// Loaded from input base row `base_idx`. `tightened` is `true` when the
    /// Chvátal–Gomory cut divided the coefficients by a GCD greater than 1.
    Base {
        /// Zero-based index in the input base row sequence.
        base_idx: usize,
        /// Whether a nontrivial Chvátal–Gomory cut (`gcd > 1`) was applied.
        tightened: bool,
    },
    /// Derived from `weights[0] * parents[0] + weights[1] * parents[1]` (with
    /// strictly positive weights) followed by a Chvátal–Gomory cut when
    /// `tightened` is `true`.
    Combined {
        /// Parent row IDs (positive-pivot row first, negative-pivot row second).
        parents: [RowId; 2],
        /// Strictly positive integer combination weights.
        weights: [i64; 2],
        /// Whether a nontrivial Chvátal–Gomory cut (`gcd > 1`) was applied.
        tightened: bool,
    },
}

/// Result of loading base rows into [`FmSmall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmLoadOutcome {
    /// Base rows were loaded and deduplicated; ready for elimination.
    Loaded,
    /// A base row was immediately contradictory (`0 + c ≤ 0` with `c > 0`).
    /// Inspect via [`FmSmall::row_origin`] and [`FmSmall::row_const`].
    Contradiction(RowId),
    /// A coefficient exceeded `i64` or a constant exceeded `i128`; callers
    /// should fall back to arbitrary-precision `IBig` elimination.
    Overflow,
    /// An input row referenced a variable index `>= num_vars`.
    ArityMismatch {
        /// Offending length or variable index + 1.
        got: usize,
        /// Declared variable count.
        num_vars: usize,
    },
}

/// Result of [`FmSmall::eliminate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmOutcome {
    /// A contradiction `0 + c ≤ 0` (`c > 0`) was derived at the returned row.
    /// The full derivation DAG is readable via [`FmSmall::row_origin`],
    /// [`FmSmall::row_coefs`], and [`FmSmall::row_const`] until the next
    /// `eliminate` or `load_*` call.
    Contradiction(RowId),
    /// Elimination finished without deriving a contradiction; inspect
    /// [`FmSmall::surviving_rows`].
    Done,
    /// Active row count exceeded [`ROW_BUDGET`].
    BudgetExceeded,
    /// Fixed-width `i64`/`i128` arithmetic overflowed; fall back to `IBig`.
    Overflow,
}

/// Result of [`FmSmall::project_bounds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmBoundsOutcome {
    /// Tightest integer bounds `[lo, hi]` derived for the kept variable
    /// (`None` denotes an unbounded side).
    Bounds {
        /// Lower bound `x ≥ lo`, if any.
        lo: Option<i128>,
        /// Upper bound `x ≤ hi`, if any.
        hi: Option<i128>,
    },
    /// A contradiction was derived while projecting.
    Contradiction(RowId),
    /// Active row count exceeded [`ROW_BUDGET`].
    BudgetExceeded,
    /// Fixed-width `i64`/`i128` arithmetic overflowed; fall back to `IBig`.
    Overflow,
}

#[derive(Clone, Copy)]
struct FmsRow {
    nnz: u32,
    hash: u64,
    indexed: bool,
    origin: RowOrigin,
}

/// Reusable fixed-width dense Fourier–Motzkin + Chvátal–Gomory engine.
///
/// Load a system once with [`FmSmall::load_dense`] or
/// [`FmSmall::load_sparse_big`], then call [`FmSmall::eliminate`] or
/// [`FmSmall::project_bounds`] repeatedly for different target variables; each
/// call automatically rolls back derived rows from the previous call while
/// retaining the loaded base system and internal buffer allocations.
pub struct FmSmall {
    num_vars: usize,
    coefs: Vec<i64>,
    consts: Vec<i128>,
    rows: Vec<FmsRow>,
    base: usize,
    cur: Vec<RowId>,
    seen: HashTable<u32>,
    hash_state: FixedState,
    // Reusable working buffers.
    buf_cur: Vec<RowId>,
    buf_next: Vec<RowId>,
    pos: Vec<RowId>,
    neg: Vec<RowId>,
    count: Vec<u32>,
    scratch_coefs: Vec<i64>,
    surviving: Vec<RowId>,
}

impl Default for FmSmall {
    fn default() -> Self {
        Self::new()
    }
}

impl FmSmall {
    /// Creates an empty, reusable [`FmSmall`] workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            num_vars: 0,
            coefs: Vec::new(),
            consts: Vec::new(),
            rows: Vec::new(),
            base: 0,
            cur: Vec::new(),
            seen: HashTable::new(),
            hash_state: FixedState::with_seed(0x517c_c1b7_2722_0a95),
            buf_cur: Vec::new(),
            buf_next: Vec::new(),
            pos: Vec::new(),
            neg: Vec::new(),
            count: Vec::new(),
            scratch_coefs: Vec::new(),
            surviving: Vec::new(),
        }
    }

    /// Number of variables in the currently loaded system.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Total rows currently stored (base rows plus rows derived in the last
    /// elimination call).
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Number of deduplicated base rows loaded.
    #[must_use]
    pub fn num_base_rows(&self) -> usize {
        self.base
    }

    /// Dense coefficient slice of row `id` (length [`Self::num_vars`]).
    #[must_use]
    pub fn row_coefs(&self, id: RowId) -> &[i64] {
        let i = id.0 as usize;
        let start = i * self.num_vars;
        &self.coefs[start..start + self.num_vars]
    }

    /// Native `i128` constant term of row `id`.
    #[must_use]
    pub fn row_const(&self, id: RowId) -> i128 {
        self.consts[id.0 as usize]
    }

    /// Number of nonzero coefficients in row `id`.
    #[must_use]
    pub fn row_nnz(&self, id: RowId) -> u32 {
        self.rows[id.0 as usize].nnz
    }

    /// Derivation provenance of row `id`.
    #[must_use]
    pub fn row_origin(&self, id: RowId) -> RowOrigin {
        self.rows[id.0 as usize].origin
    }

    /// Surviving rows from the most recent [`Self::eliminate`] call that
    /// returned [`FmOutcome::Done`].
    #[must_use]
    pub fn surviving_rows(&self) -> &[RowId] {
        &self.surviving
    }

    fn reset(&mut self, num_vars: usize) {
        self.num_vars = num_vars;
        self.coefs.clear();
        self.consts.clear();
        self.rows.clear();
        self.base = 0;
        self.cur.clear();
        self.seen.clear();
        self.surviving.clear();
        self.scratch_coefs.clear();
        self.scratch_coefs.resize(num_vars, 0);
    }

    /// Loads dense base rows `(coefs, const_)` representing
    /// `Σ coefs[k]·xₖ + const_ ≤ 0`.
    ///
    /// Shorter coefficient slices are zero-padded to `num_vars`; a slice longer
    /// than `num_vars` returns [`FmLoadOutcome::ArityMismatch`].
    pub fn load_dense(&mut self, num_vars: usize, rows: &[(&[i64], i128)]) -> FmLoadOutcome {
        self.reset(num_vars);
        for (base_idx, &(row_coefs, mut const_)) in rows.iter().enumerate() {
            if row_coefs.len() > num_vars {
                return FmLoadOutcome::ArityMismatch {
                    got: row_coefs.len(),
                    num_vars,
                };
            }
            self.scratch_coefs.fill(0);
            self.scratch_coefs[..row_coefs.len()].copy_from_slice(row_coefs);
            let (nnz, tightened) = tighten_slice(&mut self.scratch_coefs, &mut const_);
            if nnz == 0 {
                if const_ > 0 {
                    let id = self.push_unindexed_from_scratch(
                        0,
                        const_,
                        RowOrigin::Base {
                            base_idx,
                            tightened: false,
                        },
                    );
                    self.base = self.rows.len();
                    return FmLoadOutcome::Contradiction(id);
                }
                continue;
            }
            let (id, fresh) = self.add_from_scratch(
                nnz,
                const_,
                RowOrigin::Base {
                    base_idx,
                    tightened,
                },
            );
            if fresh {
                self.cur.push(id);
            }
        }
        self.base = self.rows.len();
        FmLoadOutcome::Loaded
    }

    /// Loads sparse arbitrary-precision base rows `(terms, const_)` where each
    /// term is `(var_idx, coef)` representing `Σ coef·x_{var_idx} + const_ ≤ 0`.
    ///
    /// Returns [`FmLoadOutcome::Overflow`] if any coefficient falls outside
    /// `i64` or any constant falls outside `i128`.
    pub fn load_sparse_big<'a, I, T>(&mut self, num_vars: usize, rows: I) -> FmLoadOutcome
    where
        I: IntoIterator<Item = (T, &'a IBig)>,
        T: IntoIterator<Item = (usize, &'a IBig)>,
    {
        self.reset(num_vars);
        for (base_idx, (terms, c_big)) in rows.into_iter().enumerate() {
            let Ok(mut const_) = i128::try_from(c_big) else {
                return FmLoadOutcome::Overflow;
            };
            self.scratch_coefs.fill(0);
            for (var_idx, coef_big) in terms {
                if var_idx >= num_vars {
                    return FmLoadOutcome::ArityMismatch {
                        got: var_idx + 1,
                        num_vars,
                    };
                }
                if coef_big.is_zero() {
                    continue;
                }
                let Ok(v) = i64::try_from(coef_big) else {
                    return FmLoadOutcome::Overflow;
                };
                let Some(sum) = self.scratch_coefs[var_idx].checked_add(v) else {
                    return FmLoadOutcome::Overflow;
                };
                self.scratch_coefs[var_idx] = sum;
            }
            let (nnz, tightened) = tighten_slice(&mut self.scratch_coefs, &mut const_);
            if nnz == 0 {
                if const_ > 0 {
                    let id = self.push_unindexed_from_scratch(
                        0,
                        const_,
                        RowOrigin::Base {
                            base_idx,
                            tightened: false,
                        },
                    );
                    self.base = self.rows.len();
                    return FmLoadOutcome::Contradiction(id);
                }
                continue;
            }
            let (id, fresh) = self.add_from_scratch(
                nnz,
                const_,
                RowOrigin::Base {
                    base_idx,
                    tightened,
                },
            );
            if fresh {
                self.cur.push(id);
            }
        }
        self.base = self.rows.len();
        FmLoadOutcome::Loaded
    }

    #[inline]
    fn hash_row(&self, coefs: &[i64], const_: i128) -> u64 {
        self.hash_state.hash_one((coefs, const_))
    }

    fn push_unindexed_from_scratch(&mut self, nnz: u32, const_: i128, origin: RowOrigin) -> RowId {
        let id = self.rows.len() as u32;
        self.coefs.extend_from_slice(&self.scratch_coefs);
        self.consts.push(const_);
        self.rows.push(FmsRow {
            nnz,
            hash: 0,
            indexed: false,
            origin,
        });
        RowId(id)
    }

    fn add_from_scratch(&mut self, nnz: u32, const_: i128, origin: RowOrigin) -> (RowId, bool) {
        let n = self.num_vars;
        let h = self.hash_row(&self.scratch_coefs, const_);
        if let Some(&existing) = self.seen.find(h, |&idx| {
            let i = idx as usize;
            self.consts[i] == const_
                && &self.coefs[i * n..(i + 1) * n] == self.scratch_coefs.as_slice()
        }) {
            return (RowId(existing), false);
        }
        let id = self.rows.len() as u32;
        self.coefs.extend_from_slice(&self.scratch_coefs);
        self.consts.push(const_);
        self.rows.push(FmsRow {
            nnz,
            hash: h,
            indexed: true,
            origin,
        });
        let rows = &self.rows;
        self.seen.insert_unique(h, id, |&idx| rows[idx as usize].hash);
        (RowId(id), true)
    }

    fn rollback_derived(&mut self) {
        for i in (self.base..self.rows.len()).rev() {
            if self.rows[i].indexed {
                let h = self.rows[i].hash;
                if let Ok(entry) = self.seen.find_entry(h, |&idx| idx == i as u32) {
                    entry.remove();
                }
            }
        }
        self.rows.truncate(self.base);
        self.coefs.truncate(self.base * self.num_vars);
        self.consts.truncate(self.base);
        self.surviving.clear();
    }

    /// Eliminates every variable except `keep` (when `Some(var)`) by
    /// Fourier–Motzkin elimination with Chvátal–Gomory cuts.
    pub fn eliminate(&mut self, keep: Option<usize>) -> FmOutcome {
        self.rollback_derived();

        let n = self.num_vars;
        if self.count.len() < 2 * n {
            self.count.resize(2 * n, 0);
        }

        self.buf_cur.clear();
        self.buf_cur.extend_from_slice(&self.cur);
        self.buf_next.clear();

        loop {
            self.count[..2 * n].fill(0);
            let mut has_eliminable = false;
            for &RowId(r) in &self.buf_cur {
                let row_coefs = &self.coefs[r as usize * n..(r as usize + 1) * n];
                for (k, &x) in row_coefs.iter().enumerate() {
                    if x == 0 || keep == Some(k) {
                        continue;
                    }
                    has_eliminable = true;
                    if x > 0 {
                        self.count[2 * k] += 1;
                    } else {
                        self.count[2 * k + 1] += 1;
                    }
                }
            }

            if !has_eliminable {
                self.surviving.clear();
                self.surviving.extend_from_slice(&self.buf_cur);
                return FmOutcome::Done;
            }

            // Pick the variable with the fewest positive × negative pairs
            // (one-sided variables have product 0 and are picked first).
            let mut best_var = 0usize;
            let mut best_prod = u64::MAX;
            for k in 0..n {
                let p = u64::from(self.count[2 * k]);
                let q = u64::from(self.count[2 * k + 1]);
                if p + q == 0 {
                    continue;
                }
                let prod = p * q;
                if prod < best_prod {
                    best_prod = prod;
                    best_var = k;
                    if prod == 0 {
                        break;
                    }
                }
            }

            self.pos.clear();
            self.neg.clear();
            self.buf_next.clear();
            for &id in &self.buf_cur {
                let v = self.coefs[id.0 as usize * n + best_var];
                if v == 0 {
                    self.buf_next.push(id);
                } else if v > 0 {
                    self.pos.push(id);
                } else {
                    self.neg.push(id);
                }
            }

            let pos_len = self.pos.len();
            let neg_len = self.neg.len();
            for pi in 0..pos_len {
                let p = self.pos[pi];
                for ni in 0..neg_len {
                    let q = self.neg[ni];
                    let p_off = p.0 as usize * n;
                    let q_off = q.0 as usize * n;

                    let a = self.coefs[p_off + best_var] as u64;
                    let b = self.coefs[q_off + best_var].unsigned_abs();
                    let g = gcd_u64(a, b);
                    let Ok(wa) = i64::try_from(b / g) else {
                        return FmOutcome::Overflow;
                    };
                    let Ok(wb) = i64::try_from(a / g) else {
                        return FmOutcome::Overflow;
                    };
                    let wa128 = i128::from(wa);
                    let wb128 = i128::from(wb);

                    // Both |vp[k]| <= 2^63 and 0 < wa <= 2^63 - 1, so each
                    // product has magnitude <= 2^126 - 2^63 and their sum can
                    // never overflow i128.
                    for k in 0..n {
                        let sum =
                            i128::from(self.coefs[p_off + k]) * wa128
                                + i128::from(self.coefs[q_off + k]) * wb128;
                        let Ok(val) = i64::try_from(sum) else {
                            return FmOutcome::Overflow;
                        };
                        self.scratch_coefs[k] = val;
                    }
                    debug_assert_eq!(self.scratch_coefs[best_var], 0);

                    let Some(cp) = self.consts[p.0 as usize].checked_mul(wa128) else {
                        return FmOutcome::Overflow;
                    };
                    let Some(cq) = self.consts[q.0 as usize].checked_mul(wb128) else {
                        return FmOutcome::Overflow;
                    };
                    let Some(mut c) = cp.checked_add(cq) else {
                        return FmOutcome::Overflow;
                    };

                    let (nnz, tightened) = tighten_slice(&mut self.scratch_coefs, &mut c);
                    let origin = RowOrigin::Combined {
                        parents: [p, q],
                        weights: [wa, wb],
                        tightened,
                    };

                    if nnz == 0 {
                        if c > 0 {
                            let id = self.push_unindexed_from_scratch(0, c, origin);
                            return FmOutcome::Contradiction(id);
                        }
                        continue;
                    }

                    let (id, fresh) = self.add_from_scratch(nnz, c, origin);
                    if fresh {
                        self.buf_next.push(id);
                    }
                    if self.buf_next.len() > ROW_BUDGET {
                        return FmOutcome::BudgetExceeded;
                    }
                }
            }

            core::mem::swap(&mut self.buf_cur, &mut self.buf_next);
        }
    }

    /// Projects the loaded system onto `var` alone, returning the tightest
    /// integer bounds `[lo, hi]` implied by surviving unary rows in `var`, or
    /// any contradiction derived along the way.
    pub fn project_bounds(&mut self, var: usize) -> FmBoundsOutcome {
        let keep = if var < self.num_vars { Some(var) } else { None };
        match self.eliminate(keep) {
            FmOutcome::Contradiction(id) => return FmBoundsOutcome::Contradiction(id),
            FmOutcome::BudgetExceeded => return FmBoundsOutcome::BudgetExceeded,
            FmOutcome::Overflow => return FmBoundsOutcome::Overflow,
            FmOutcome::Done => {}
        }
        if var >= self.num_vars {
            return FmBoundsOutcome::Bounds { lo: None, hi: None };
        }
        let mut lo: Option<i128> = None;
        let mut hi: Option<i128> = None;
        for &id in &self.surviving {
            let row = &self.rows[id.0 as usize];
            if row.nnz != 1 {
                continue;
            }
            let a = self.coefs[id.0 as usize * self.num_vars + var];
            if a == 0 {
                continue;
            }
            let c = self.consts[id.0 as usize];
            if a > 0 {
                // a·x + c ≤ 0  ⇒  x ≤ ⌊−c / a⌋ = −⌈c / a⌉.
                let ceil_ca = ceil_div_i128(c, i128::from(a));
                let Some(bound) = ceil_ca.checked_neg() else {
                    return FmBoundsOutcome::Overflow;
                };
                hi = Some(hi.map_or(bound, |cur| cur.min(bound)));
            } else {
                // −|a|·x + c ≤ 0  ⇒  x ≥ ⌈c / |a|⌉.
                let bound = ceil_div_i128(c, i128::from(a.unsigned_abs()));
                lo = Some(lo.map_or(bound, |cur| cur.max(bound)));
            }
        }
        FmBoundsOutcome::Bounds { lo, hi }
    }
}

/// Applies the Chvátal–Gomory cut in place to a `≤ 0` inequality row: divides
/// coefficients by their GCD and rounds the constant up (`⌈const_ / g⌉`).
/// Returns `(nnz, divided)`.
fn tighten_slice(coefs: &mut [i64], const_: &mut i128) -> (u32, bool) {
    let mut nnz = 0u32;
    let mut g = 0u64;
    for &x in coefs.iter() {
        if x != 0 {
            nnz += 1;
            g = gcd_u64(g, x.unsigned_abs());
        }
    }
    if g <= 1 {
        return (nnz, false);
    }
    let g128 = i128::from(g);
    for x in coefs.iter_mut() {
        if *x != 0 {
            *x = (i128::from(*x) / g128) as i64;
        }
    }
    *const_ = ceil_div_i128(*const_, g128);
    (nnz, true)
}
