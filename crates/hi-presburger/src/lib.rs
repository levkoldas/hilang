//! Exact Presburger arithmetic (Pugh's Omega test) and fast dense
//! Fourier–Motzkin + Chvátal–Gomory linear integer arithmetic for HILANG.
//!
//! This crate provides three complementary building blocks:
//!
//! 1. **Exact Pugh Omega test** ([`Problem`], [`Constraint`], [`PresburgerError`]):
//!    decides conjunctions of linear integer equalities and inequalities
//!    (`Σ coef[i]·xᵢ + const_ = 0` or `≥ 0`) with exact satisfiability
//!    ([`Problem::satisfiable`]) and concrete integer model reconstruction
//!    ([`Problem::solve_model`]).
//! 2. **Dense fixed-width Fourier–Motzkin + Chvátal–Gomory engine** ([`FmSmall`]):
//!    eliminates variables and projects integer bounds over `≤ 0` inequalities
//!    using flat `i64` coefficient storage, native `i128` constants,
//!    `hashbrown` + `foldhash` row deduplication, and full Farkas/CG proof
//!    provenance ([`RowOrigin`]).
//! 3. **Arbitrary-precision fallback arithmetic** ([`big`]):
//!    `dashu_int::IBig` implementations of `gcd`, `floor_div`, `ceil_div`,
//!    `mod_hat`, and in-place Chvátal–Gomory row tightening.

pub mod big;
pub mod fm_small;
pub mod omega;

pub use fm_small::{
    FmBoundsOutcome, FmLoadOutcome, FmOutcome, FmSmall, ROW_BUDGET, RowId, RowOrigin,
};
pub use omega::{Constraint, MAX_SPLINTERS, PresburgerError, Problem};
