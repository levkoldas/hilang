use std::collections::BTreeMap;

use dashu_int::IBig;
use hi_presburger::big::{ceil_div, floor_div, gcd, mod_hat, tighten_le_row};
use hi_presburger::{
    Constraint, FmBoundsOutcome, FmLoadOutcome, FmOutcome, FmSmall, PresburgerError, Problem,
    ROW_BUDGET, RowId, RowOrigin,
};
use proptest::prelude::*;
use smallvec::SmallVec;

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64) for Go-ported exhaustive test loops
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() % upper as u64) as usize
    }

    fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive as i128 - lo as i128 + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

/// Exhaustive brute-force search over the integer box `|xᵢ| ≤ bound`.
fn brute_force(p: &Problem, bound: i64) -> Option<Vec<i64>> {
    fn rec(p: &Problem, bound: i64, i: usize, x: &mut Vec<i64>) -> bool {
        if i == p.vars {
            return p.satisfies(x);
        }
        for v in -bound..=bound {
            x[i] = v;
            if rec(p, bound, i + 1, x) {
                return true;
            }
        }
        false
    }
    let mut x = vec![0i64; p.vars];
    if rec(p, bound, 0, &mut x) {
        Some(x)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Omega test suite (ported from internal/presburger/omega_test.go + extended)
// ---------------------------------------------------------------------------

#[test]
fn omega_matches_brute_force() {
    const BOUND: i64 = 5;
    let mut rng = SplitMix64::new(0x1234_5678_9abc_def0);
    let mut sat = 0usize;
    let mut unsat = 0usize;

    for iter in 0..4000 {
        let vars = 1 + rng.range_usize(3);
        let mut p = Problem::new(vars);
        for v in 0..vars {
            let mut pos = SmallVec::from_elem(0, vars);
            pos[v] = 1;
            p.push(Constraint::ge(pos, BOUND));
            let mut neg = SmallVec::from_elem(0, vars);
            neg[v] = -1;
            p.push(Constraint::ge(neg, BOUND));
        }
        let n_cons = 1 + rng.range_usize(4);
        for _ in 0..n_cons {
            let mut coef = SmallVec::with_capacity(vars);
            for _ in 0..vars {
                coef.push(rng.range_i64(-6, 6));
            }
            let const_ = rng.range_i64(-10, 10);
            let eq = rng.range_usize(4) == 0;
            p.push(Constraint { coef, const_, eq });
        }

        let got_sat = p
            .satisfiable()
            .unwrap_or_else(|e| panic!("iter {iter}: unexpected error {e}"));
        let got_model = p
            .solve_model()
            .unwrap_or_else(|e| panic!("iter {iter}: solve_model error {e}"));
        let want = brute_force(&p, BOUND).is_some();

        assert_eq!(got_sat, want, "iter {iter}: {p:?}");
        assert_eq!(got_model.is_some(), want, "iter {iter}: model mismatch");
        if let Some(ref model) = got_model {
            assert!(
                p.satisfies(model),
                "iter {iter}: model {model:?} fails {p:?}"
            );
        }

        if want {
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    assert!(
        sat >= 100 && unsat >= 100,
        "unbalanced sample: {sat} sat, {unsat} unsat"
    );
}

#[test]
fn omega_integrality_and_pugh_example() {
    let unsat_cases = [
        // 2x - 2y - 1 = 0 (rational solution, no integer solution)
        Problem::with_constraints(2, vec![Constraint::eq([2, -2].as_slice(), -1)]),
        // 3 <= 2x <= 3
        Problem::with_constraints(
            1,
            vec![
                Constraint::ge([2].as_slice(), -3),
                Constraint::ge([-2].as_slice(), 3),
            ],
        ),
        // Pugh's classic example: nonempty real shadow, empty dark shadow, no integer points.
        // 27 <= 11x + 13y <= 45, -10 <= 7x - 9y <= 4
        Problem::with_constraints(
            2,
            vec![
                Constraint::ge([11, 13].as_slice(), -27),
                Constraint::ge([-11, -13].as_slice(), 45),
                Constraint::ge([7, -9].as_slice(), 10),
                Constraint::ge([-7, 9].as_slice(), 4),
            ],
        ),
    ];

    for p in &unsat_cases {
        assert_eq!(p.satisfiable(), Ok(false), "expected unsat: {p:?}");
        assert_eq!(p.solve_model(), Ok(None), "expected no model: {p:?}");
    }

    // Perturb Pugh's example slightly so (2, 1) is inside the grey shadow:
    // 11(2) + 13(1) = 35 ∈ [27, 45]; 7(2) - 9(1) = 5 ∈ [-10, 5].
    let sat_grey = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([11, 13].as_slice(), -27),
            Constraint::ge([-11, -13].as_slice(), 45),
            Constraint::ge([7, -9].as_slice(), 10),
            Constraint::ge([-7, 9].as_slice(), 5),
        ],
    );
    assert_eq!(sat_grey.satisfiable(), Ok(true));
    let model = sat_grey
        .solve_model()
        .expect("no error")
        .expect("should find integer model in grey shadow");
    assert!(sat_grey.satisfies(&model));
}

#[test]
fn omega_ibig_fallback_decides_large_coefficients_without_overflow() {
    let big: i64 = 1 << 62;
    // Previously returned PresburgerError::Overflow in the i64 fast path;
    // the IBig fallback proves exact unsatisfiability.
    let unsat = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([big + 1, 3].as_slice(), -1),
            Constraint::ge([-(big - 1), 5].as_slice(), 7),
            Constraint::ge([3, -(big + 3)].as_slice(), 2),
            Constraint::ge([-7, big - 5].as_slice(), 1),
        ],
    );
    assert_eq!(unsat.satisfiable(), Ok(false));
    assert_eq!(unsat.solve_model(), Ok(None));

    // Large coprime coefficients that overflow i64 during Fourier–Motzkin shadow
    // elimination, but admit the exact integer solution (x, y) = (1, 1).
    let a: i64 = (1 << 50) + 3;
    let b: i64 = (1 << 50) + 5;
    let sat = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([a, 3].as_slice(), -(a + 3)),         // a*x + 3*y >= a + 3
            Constraint::ge([-b, 5].as_slice(), b - 5),           // -b*x + 5*y >= 5 - b
            Constraint::ge([1, 0].as_slice(), -1),               // x >= 1
            Constraint::ge([-1, 0].as_slice(), 1),               // x <= 1
            Constraint::ge([0, 1].as_slice(), -1),               // y >= 1
            Constraint::ge([0, -1].as_slice(), 1),               // y <= 1
        ],
    );
    assert_eq!(sat.satisfiable(), Ok(true));
    let model = sat
        .solve_model()
        .expect("IBig fallback must reconstruct i64 model")
        .expect("must be sat");
    assert_eq!(model, vec![1, 1]);
    assert!(sat.satisfies(&model));

    // Large-coefficient system without unit bounds (forces Fourier–Motzkin shadow
    // multiplication of two ~2^50 coefficients -> ~2^100 > i64::MAX).
    let sat_shadow = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([a, b].as_slice(), -(a + b)),         // a*x + b*y >= a + b
            Constraint::ge([-b, a].as_slice(), b - a),           // -b*x + a*y >= a - b
            Constraint::ge([0, -1].as_slice(), 2),               // y <= 2
            Constraint::ge([0, 1].as_slice(), -1),               // y >= 1
        ],
    );
    assert_eq!(sat_shadow.satisfiable(), Ok(true));
    let m2 = sat_shadow
        .solve_model()
        .expect("IBig shadow model")
        .expect("sat");
    assert!(sat_shadow.satisfies(&m2));

    // Satisfiable in ℤ^2, but every solution has x >= 2 * i64::MAX > i64::MAX:
    // `satisfiable()` succeeds with `Ok(true)`, while `solve_model()` reports
    // `Err(PresburgerError::Overflow)` instead of silently truncating.
    let out_of_i64 = Problem::with_constraints(
        2,
        vec![
            Constraint::eq([1, -2].as_slice(), 0),               // x = 2*y
            Constraint::ge([0, 1].as_slice(), -i64::MAX),        // y >= i64::MAX
        ],
    );
    assert_eq!(out_of_i64.satisfiable(), Ok(true));
    assert_eq!(out_of_i64.solve_model(), Err(PresburgerError::Overflow));
}

#[test]
fn omega_mod_hat_non_unit_equalities_and_models() {
    // 2x + 3y - 1 = 0
    let p1 = Problem::with_constraints(2, vec![Constraint::eq([2, 3].as_slice(), -1)]);
    let m1 = p1.solve_model().unwrap().unwrap();
    assert!(p1.satisfies(&m1));

    // 6x + 10y + 15z - 1 = 0, with x >= 5, y <= -2
    let p2 = Problem::with_constraints(
        3,
        vec![
            Constraint::eq([6, 10, 15].as_slice(), -1),
            Constraint::ge([1, 0, 0].as_slice(), -5),
            Constraint::ge([0, -1, 0].as_slice(), -2),
        ],
    );
    let m2 = p2.solve_model().unwrap().unwrap();
    assert!(p2.satisfies(&m2));

    // 4x + 6y - 3 = 0 -> gcd(4, 6) = 2 does not divide 3 -> UNSAT
    let p3 = Problem::with_constraints(2, vec![Constraint::eq([4, 6].as_slice(), -3)]);
    assert_eq!(p3.satisfiable(), Ok(false));
    assert_eq!(p3.solve_model(), Ok(None));

    // Two coupled non-unit equalities: 3x + 5y = 7, 2x - 7z = 3
    let p4 = Problem::with_constraints(
        3,
        vec![
            Constraint::eq([3, 5, 0].as_slice(), -7),
            Constraint::eq([2, 0, -7].as_slice(), -3),
        ],
    );
    let m4 = p4.solve_model().unwrap().unwrap();
    assert!(p4.satisfies(&m4));
}

#[test]
fn omega_splinter_flip_model_reconstruction() {
    // Asymmetric coefficients on x: lower coef 5, upper coef -2 (fewer splinters
    // when flipping x so upper becomes lower).
    // 5x + 3y >= 1, 5x - 3y >= 1, -2x + 3y >= -1, -2x - 3y >= -1
    // Also force x != 0 via extra constraints where dark shadow is empty.
    // Specifically: 7x + 4y >= 12, 7x - 4y >= 12, -3x + 2y >= -6, -3x - 2y >= -6
    // Wait: let's construct one with 1 upper of coef -2 and 2 lowers of coef 5:
    // 5x + 3y >= 1, 5x - 3y >= 1, -2x + 0y >= -1 -> x <= 0, wait x=0 gives 3y>=1 & -3y>=1 unsat!
    // Try: 5x + 3y >= 10, 5x - 3y >= 10, -2x >= -5 => x <= 2, x=2 => 10+3y>=10, 10-3y>=10 => y=0!
    // Actually make upper depend on y too so dark shadow is empty and real shadow isn't:
    // 5x + 7y >= 3, 5x - 7y >= 3, -3x + 4y >= -2, -3x - 4y >= -2
    // Check x=1, y=0: 5>=3, 5>=3, -3>=-2 (false).
    // Check x=2, y=0: 10>=3, -6>=-2 (false).
    // Try: 5x - 3y >= 4, 5x + 3y >= 4, -2x - 3y >= -3, -2x + 3y >= -3:
    // x = 1, y = 0 => 5>=4, 5>=4, -2>=-3, -2>=-3 (SAT! Unique integer solution (1, 0)).
    // Check dark shadow on x:
    // pair (5, 2): b*a - (a-1)(b-1) = 10 - 4 = 6.
    // (5x-3y-4) * 2 + (-2x-3y+3) * 5 - 4 = -21y + 7 - 4 = -21y + 3 >= 0 -> y <= 0
    // (5x+3y-4) * 2 + (-2x+3y+3) * 5 - 4 = 21y + 3 >= 0 -> y >= 0
    // (5x-3y-4) * 2 + (-2x+3y+3) * 5 - 4 = 9y + 3 >= 0
    // That has dark shadow y=0. Make constant tighter so dark shadow fails:
    // 5x - 3y >= 5, 5x + 3y >= 5, -2x - 3y >= -2, -2x + 3y >= -2
    // (1, 0): 5>=5, 5>=5, -2>=-2, -2>=-2 -> SAT at (1, 0)!
    // Dark shadow: 2*(5x-3y-5) + 5*(-2x-3y+2) - 4 = -21y - 4 >= 0 => y <= -1
    //              2*(5x+3y-5) + 5*(-2x+3y+2) - 4 = 21y - 4 >= 0 => y >= 1 -> EMPTY DARK SHADOW!
    // Real shadow: -21y >= 0 and 21y >= 0 => y = 0!
    // And for splinters: lowers have a=5 (2 lowers), uppers have b=2 (2 uppers) ->
    // count(uppers, lowers): 2 * (floor((2*5-7)/5)+1) = 2 * 1 = 2
    // count(lowers, uppers): 2 * (floor((5*2-7)/2)+1) = 2 * 2 = 4
    // So flip == true is guaranteed if splinters run!
    let p = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([5, -3].as_slice(), -5),
            Constraint::ge([5, 3].as_slice(), -5),
            Constraint::ge([-2, -3].as_slice(), 2),
            Constraint::ge([-2, 3].as_slice(), 2),
        ],
    );
    assert_eq!(p.satisfiable(), Ok(true));
    let m = p.solve_model().unwrap().unwrap();
    assert_eq!(m, vec![1, 0]);
    assert!(p.satisfies(&m));
}

#[test]
fn omega_edge_cases_zero_vars_arity_and_i64_min() {
    // 0 vars, empty constraints -> SAT with empty model
    let p0 = Problem::new(0);
    assert_eq!(p0.satisfiable(), Ok(true));
    assert_eq!(p0.solve_model(), Ok(Some(vec![])));

    // 0 vars, tautology
    let p0_ok = Problem::with_constraints(
        0,
        vec![
            Constraint::eq([].as_slice(), 0),
            Constraint::ge([].as_slice(), 5),
        ],
    );
    assert_eq!(p0_ok.satisfiable(), Ok(true));
    assert_eq!(p0_ok.solve_model(), Ok(Some(vec![])));

    // 0 vars, contradiction
    let p0_bad = Problem::with_constraints(0, vec![Constraint::ge([].as_slice(), -1)]);
    assert_eq!(p0_bad.satisfiable(), Ok(false));
    assert_eq!(p0_bad.solve_model(), Ok(None));

    // Arity mismatch
    let bad_arity = Problem::with_constraints(1, vec![Constraint::ge([1, 2].as_slice(), 0)]);
    assert_eq!(
        bad_arity.satisfiable(),
        Err(PresburgerError::ArityMismatch { got: 2, vars: 1 })
    );

    // Shorter coef slice is zero-padded
    let short_coef = Problem::with_constraints(3, vec![Constraint::eq([1].as_slice(), -7)]);
    let m = short_coef.solve_model().unwrap().unwrap();
    assert_eq!(m.len(), 3);
    assert_eq!(m[0], 7);
    assert!(short_coef.satisfies(&m));

    // Extreme i64::MIN normalization (must not panic)
    let min_eq = Problem::with_constraints(1, vec![Constraint::eq([i64::MIN].as_slice(), 0)]);
    assert_eq!(min_eq.satisfiable(), Ok(true));
    assert_eq!(min_eq.solve_model(), Ok(Some(vec![0])));

    let min_ge = Problem::with_constraints(
        2,
        vec![Constraint::ge([i64::MIN, 1].as_slice(), 0)],
    );
    assert_eq!(min_ge.satisfiable(), Ok(true));
    let m = min_ge.solve_model().unwrap().unwrap();
    assert!(min_ge.satisfies(&m));
}

#[test]
fn omega_too_hard_splinter_limit() {
    // Thin diagonal needle with no integer points, empty dark shadow,
    // integer-nonempty real shadow (e.g. y ∈ [-2, 2]), and > MAX_SPLINTERS (4096)
    // grey-shadow splinter slices:
    //   10001x - 10003y ∈ [-5002, -5001]  (requires |y| >= 2500 over ℤ)
    //   5003x  + 5001y  ∈ [-20000, 20000] (restricts |x + y| <= 4)
    let p = Problem::with_constraints(
        2,
        vec![
            Constraint::ge([10001, -10003].as_slice(), 5002),
            Constraint::ge([-10001, 10003].as_slice(), -5001),
            Constraint::ge([5003, 5001].as_slice(), 20000),
            Constraint::ge([-5003, -5001].as_slice(), 20000),
        ],
    );
    assert_eq!(p.satisfiable(), Err(PresburgerError::TooHard));
    assert_eq!(p.solve_model(), Err(PresburgerError::TooHard));
}

// ---------------------------------------------------------------------------
// Reference arbitrary-precision FM+CG engine (mirrors Go's fmProject)
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct BigRow {
    coef: Vec<IBig>,
    c: IBig,
}

impl BigRow {
    fn is_contradiction(&self) -> bool {
        self.coef.iter().all(|v| v.is_zero()) && self.c > IBig::ZERO
    }

    fn is_all_zero(&self) -> bool {
        self.coef.iter().all(|v| v.is_zero())
    }
}

fn fm_project_big(num_vars: usize, base: &[BigRow], keep: Option<usize>) -> (Vec<BigRow>, bool, bool) {
    let mut rows: Vec<BigRow> = Vec::new();
    let mut seen: BTreeMap<(Vec<IBig>, IBig), ()> = BTreeMap::new();

    for r in base {
        let mut cr = r.clone();
        tighten_le_row(&mut cr.coef, &mut cr.c);
        if cr.is_contradiction() {
            return (vec![cr], true, false);
        }
        if cr.is_all_zero() {
            continue;
        }
        let key = (cr.coef.clone(), cr.c.clone());
        if seen.insert(key, ()).is_none() {
            rows.push(cr);
        }
    }

    loop {
        let mut count = vec![[0usize; 2]; num_vars];
        let mut has_any = false;
        for r in &rows {
            for (k, v) in r.coef.iter().enumerate() {
                if v.is_zero() || keep == Some(k) {
                    continue;
                }
                has_any = true;
                if *v > IBig::ZERO {
                    count[k][0] += 1;
                } else {
                    count[k][1] += 1;
                }
            }
        }
        if !has_any {
            return (rows, false, false);
        }

        let mut best_var = 0usize;
        let mut best_prod = usize::MAX;
        for (k, &[p, q]) in count.iter().enumerate() {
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

        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut next = Vec::new();
        for r in rows {
            if r.coef[best_var].is_zero() {
                next.push(r);
            } else if r.coef[best_var] > IBig::ZERO {
                pos.push(r);
            } else {
                neg.push(r);
            }
        }

        for p in &pos {
            for q in &neg {
                let a = &p.coef[best_var];
                let b = -&q.coef[best_var];
                let g = gcd(a, &b);
                let wa = &b / &g;
                let wb = a / &g;
                let mut coef = Vec::with_capacity(num_vars);
                for k in 0..num_vars {
                    coef.push(&p.coef[k] * &wa + &q.coef[k] * &wb);
                }
                let mut c = &p.c * &wa + &q.c * &wb;
                tighten_le_row(&mut coef, &mut c);
                let r = BigRow { coef, c };
                if r.is_contradiction() {
                    return (vec![r], true, false);
                }
                if r.is_all_zero() {
                    continue;
                }
                let key = (r.coef.clone(), r.c.clone());
                if seen.insert(key, ()).is_none() {
                    next.push(r);
                }
                if next.len() > ROW_BUDGET {
                    return (Vec::new(), false, true);
                }
            }
        }
        rows = next;
    }
}

fn project_bounds_big(
    num_vars: usize,
    base: &[BigRow],
    var: usize,
) -> (Option<IBig>, Option<IBig>, bool, bool) {
    let (rows, is_contra, exceeded) = fm_project_big(num_vars, base, Some(var));
    if is_contra || exceeded {
        return (None, None, is_contra, exceeded);
    }
    let mut lo: Option<IBig> = None;
    let mut hi: Option<IBig> = None;
    for r in &rows {
        let nnz = r.coef.iter().filter(|v| !v.is_zero()).count();
        if nnz != 1 || r.coef[var].is_zero() {
            continue;
        }
        let a = &r.coef[var];
        if *a > IBig::ZERO {
            let b = floor_div(&(-&r.c), a);
            hi = Some(match hi {
                None => b,
                Some(cur) => cur.min(b),
            });
        } else {
            let b = ceil_div(&r.c, &(-a));
            lo = Some(match lo {
                None => b,
                Some(cur) => cur.max(b),
            });
        }
    }
    (lo, hi, false, false)
}

/// Independently verifies the entire Farkas / Chvátal–Gomory derivation DAG
/// recorded inside `fm` for row `id` against the original base rows in exact `IBig`.
fn verify_proof_dag(fm: &FmSmall, base: &[BigRow], id: RowId) {
    let n = fm.num_vars();
    let mut expected_coefs = vec![IBig::ZERO; n];
    let mut expected_c;

    match fm.row_origin(id) {
        RowOrigin::Base {
            base_idx,
            tightened,
        } => {
            expected_coefs.clone_from(&base[base_idx].coef);
            expected_c = base[base_idx].c.clone();
            let did_tighten = tighten_le_row(&mut expected_coefs, &mut expected_c);
            assert_eq!(did_tighten, tightened, "base tighten mismatch at {id:?}");
        }
        RowOrigin::Combined {
            parents: [p, q],
            weights: [wa, wb],
            tightened,
        } => {
            assert!(wa > 0 && wb > 0, "weights must be strictly positive");
            verify_proof_dag(fm, base, p);
            verify_proof_dag(fm, base, q);
            let wa_b = IBig::from(wa);
            let wb_b = IBig::from(wb);
            let pc = fm.row_coefs(p);
            let qc = fm.row_coefs(q);
            for k in 0..n {
                expected_coefs[k] = IBig::from(pc[k]) * &wa_b + IBig::from(qc[k]) * &wb_b;
            }
            expected_c = IBig::from(fm.row_const(p)) * &wa_b + IBig::from(fm.row_const(q)) * &wb_b;
            let did_tighten = tighten_le_row(&mut expected_coefs, &mut expected_c);
            assert_eq!(did_tighten, tightened, "combined tighten mismatch at {id:?}");
        }
    }

    let actual_coefs = fm.row_coefs(id);
    for k in 0..n {
        assert_eq!(
            IBig::from(actual_coefs[k]),
            expected_coefs[k],
            "coef[{k}] mismatch at {id:?}"
        );
    }
    assert_eq!(
        IBig::from(fm.row_const(id)),
        expected_c,
        "const mismatch at {id:?}"
    );
}

// ---------------------------------------------------------------------------
// FmSmall test suite (ported from internal/core/fm_small_test.go + extended)
// ---------------------------------------------------------------------------

#[test]
fn fm_small_matches_fm_big_including_wide_i128_constants() {
    let mut rng = SplitMix64::new(0xfeed_face_cafe_babe);
    let mut fm = FmSmall::new();
    let mut wide_decided = 0usize;
    let mut contradictions_verified = 0usize;

    for seed in 0..3000usize {
        let num_vars = 2 + rng.range_usize(5);
        let mag: i64 = if seed % 7 == 0 {
            1 << 36
        } else {
            1 + rng.range_i64(0, 5)
        };
        let n_rows = 2 + rng.range_usize(10);
        let mut base = Vec::with_capacity(n_rows + 2);
        for _ in 0..n_rows {
            let mut c = IBig::from(rng.range_i64(-2 * mag, 2 * mag));
            if seed % 3 == 0 {
                // Constants beyond i64 (some fitting in i128, some overflowing i128).
                let shift = 40 + rng.range_usize(92);
                c <<= shift;
            }
            let mut coef = vec![IBig::ZERO; num_vars];
            for item in &mut coef {
                if rng.range_usize(3) != 0 {
                    *item = IBig::from(rng.range_i64(-mag, mag));
                }
            }
            base.push(BigRow { coef, c });
            if rng.range_usize(6) == 0 {
                let dup = base[rng.range_usize(base.len())].clone();
                base.push(dup);
            }
        }

        let load_res = fm.load_sparse_big(
            num_vars,
            base.iter().map(|r| {
                (
                    r.coef
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_zero()),
                    &r.c,
                )
            }),
        );

        match load_res {
            FmLoadOutcome::Overflow => continue,
            FmLoadOutcome::ArityMismatch { .. } => panic!("unexpected arity mismatch"),
            FmLoadOutcome::Contradiction(id) => {
                verify_proof_dag(&fm, &base, id);
                assert!(fm.row_const(id) > 0 && fm.row_nnz(id) == 0);
                let (_, is_contra, _) = fm_project_big(num_vars, &base, None);
                assert!(is_contra, "seed {seed}: FmSmall found load contra, big did not");
                contradictions_verified += 1;
                continue;
            }
            FmLoadOutcome::Loaded => {}
        }

        // Full elimination (keep = None)
        let (_, big_contra, big_exceeded) = fm_project_big(num_vars, &base, None);
        match fm.eliminate(None) {
            FmOutcome::Overflow => continue,
            FmOutcome::BudgetExceeded => {
                assert!(big_exceeded, "seed {seed}: budget exceeded mismatch");
            }
            FmOutcome::Contradiction(id) => {
                assert!(big_contra, "seed {seed}: FmSmall found contra, big did not");
                assert_eq!(fm.row_nnz(id), 0);
                assert!(fm.row_const(id) > 0);
                verify_proof_dag(&fm, &base, id);
                contradictions_verified += 1;
            }
            FmOutcome::Done => {
                assert!(!big_contra && !big_exceeded, "seed {seed}: missed contra/budget");
            }
        }

        // Per-variable bounds projection (reuses the same loaded FmSmall!)
        for v in 0..num_vars {
            let (want_lo, want_hi, want_contra, want_exc) = project_bounds_big(num_vars, &base, v);
            match fm.project_bounds(v) {
                FmBoundsOutcome::Overflow => continue,
                FmBoundsOutcome::BudgetExceeded => {
                    assert!(want_exc, "seed {seed} var {v}: budget mismatch");
                }
                FmBoundsOutcome::Contradiction(id) => {
                    assert!(want_contra, "seed {seed} var {v}: contra mismatch");
                    verify_proof_dag(&fm, &base, id);
                    contradictions_verified += 1;
                }
                FmBoundsOutcome::Bounds { lo, hi } => {
                    assert!(!want_contra && !want_exc);
                    assert_eq!(lo.map(IBig::from), want_lo, "seed {seed} var {v}: lo mismatch");
                    assert_eq!(hi.map(IBig::from), want_hi, "seed {seed} var {v}: hi mismatch");
                    if seed % 3 == 0 {
                        wide_decided += 1;
                    }
                }
            }
        }
    }

    assert!(
        wide_decided > 100,
        "expected many wide (>i64) i128 cases to succeed, got {wide_decided}"
    );
    assert!(
        contradictions_verified > 100,
        "expected many contradictions verified, got {contradictions_verified}"
    );
}

#[test]
fn fm_small_budget_exceeded_and_rollback() {
    // 50 positive + 50 negative rows in var 0 producing 2500 distinct unit-coef
    // rows ([0, 1, 0], -20000 - i - 1000*j) > ROW_BUDGET (2048).
    let mut rows_owned: Vec<(Vec<i64>, i128)> = Vec::new();
    for i in 1..=50i64 {
        rows_owned.push((vec![1, 1, 1], -10000 - i128::from(i)));
        rows_owned.push((vec![-1, 0, -1], -10000 - 1000 * i128::from(i)));
    }
    let refs: Vec<(&[i64], i128)> = rows_owned
        .iter()
        .map(|(v, c)| (v.as_slice(), *c))
        .collect();

    let mut fm = FmSmall::new();
    assert_eq!(fm.load_dense(3, &refs), FmLoadOutcome::Loaded);
    assert_eq!(fm.eliminate(Some(1)), FmOutcome::BudgetExceeded);

    // Calling eliminate again rolls back cleanly and can succeed on another target.
    assert_eq!(
        fm.load_dense(2, &[(&[2, 0], -3), (&[-2, 0], 3)]),
        FmLoadOutcome::Loaded
    );
    // 2x - 3 <= 0 -> x <= 1 (x - 1 <= 0 after CG cut? Wait: ceil(-3/2) = -1 -> x - 1 <= 0)
    // -2x + 3 <= 0 -> ceil(3/2) = 2 -> -x + 2 <= 0
    // Combined: 1 <= 0 -> contradiction!
    match fm.eliminate(None) {
        FmOutcome::Contradiction(id) => {
            assert_eq!(fm.row_nnz(id), 0);
            assert!(fm.row_const(id) > 0);
        }
        other => panic!("expected contradiction, got {other:?}"),
    }
    // Projecting onto var 0 also keeps unary rows x <= 1 and x >= 2
    assert_eq!(
        fm.project_bounds(0),
        FmBoundsOutcome::Bounds {
            lo: Some(2),
            hi: Some(1)
        }
    );
}

#[test]
fn fm_small_load_edge_cases() {
    let mut fm = FmSmall::new();
    // Arity mismatch
    assert_eq!(
        fm.load_dense(2, &[(&[1, 2, 3], 0)]),
        FmLoadOutcome::ArityMismatch {
            got: 3,
            num_vars: 2
        }
    );
    // Immediate contradiction on load
    match fm.load_dense(2, &[(&[0, 0], 5)]) {
        FmLoadOutcome::Contradiction(id) => {
            assert_eq!(fm.row_const(id), 5);
            assert_eq!(
                fm.row_origin(id),
                RowOrigin::Base {
                    base_idx: 0,
                    tightened: false
                }
            );
        }
        other => panic!("expected contradiction, got {other:?}"),
    }
    // Overflow on load_sparse_big (> i128 constant)
    let huge = IBig::from(1u8) << 130;
    assert_eq!(
        fm.load_sparse_big(1, [([(0usize, &IBig::ONE)], &huge)]),
        FmLoadOutcome::Overflow
    );
}

// ---------------------------------------------------------------------------
// Big-integer arithmetic utility tests
// ---------------------------------------------------------------------------

#[test]
fn big_utilities_exactness() {
    let cases = [
        (7, 3, 2, 3),
        (-7, 3, -3, -2),
        (7, -3, -3, -2),
        (-7, -3, 2, 3),
        (6, 3, 2, 2),
        (-6, 3, -2, -2),
        (6, -3, -2, -2),
        (-6, -3, 2, 2),
        (0, 5, 0, 0),
        (0, -5, 0, 0),
    ];
    for (a, b, want_fl, want_ce) in cases {
        let a_b = IBig::from(a);
        let b_b = IBig::from(b);
        assert_eq!(floor_div(&a_b, &b_b), IBig::from(want_fl));
        assert_eq!(ceil_div(&a_b, &b_b), IBig::from(want_ce));
    }

    assert_eq!(gcd(&IBig::ZERO, &IBig::ZERO), IBig::ZERO);
    assert_eq!(gcd(&IBig::from(-48), &IBig::from(18)), IBig::from(6));

    // Huge >128-bit GCD & divisions
    let p = (IBig::from(1u8) << 150) * 6;
    let q = (IBig::from(1u8) << 150) * 9;
    assert_eq!(gcd(&p, &q), (IBig::from(1u8) << 150) * 3);

    // mod_hat properties
    for m in 1..=12i64 {
        let m_b = IBig::from(m);
        for a in -25..=25i64 {
            let a_b = IBig::from(a);
            let r = mod_hat(&a_b, &m_b);
            assert!((&a_b - &r) % &m_b == IBig::ZERO);
            assert!(r >= -(&m_b >> 1usize) && r <= (&m_b - 1) >> 1usize);
        }
    }
}

// ---------------------------------------------------------------------------
// Proptest soundness & completeness properties
// ---------------------------------------------------------------------------

fn arb_bounded_problem() -> impl Strategy<Value = (Problem, i64)> {
    (1usize..=3, 2i64..=4).prop_flat_map(|(vars, bound)| {
        let cons_strat = prop::collection::vec(
            (
                prop::collection::vec(-5i64..=5, vars),
                -8i64..=8,
                prop::bool::weighted(0.25),
            ),
            1..=4,
        );
        cons_strat.prop_map(move |raw| {
            let mut p = Problem::new(vars);
            for v in 0..vars {
                let mut pos = SmallVec::from_elem(0, vars);
                pos[v] = 1;
                p.push(Constraint::ge(pos, bound));
                let mut neg = SmallVec::from_elem(0, vars);
                neg[v] = -1;
                p.push(Constraint::ge(neg, bound));
            }
            for (coef, const_, eq) in raw {
                p.push(Constraint {
                    coef: SmallVec::from_vec(coef),
                    const_,
                    eq,
                });
            }
            (p, bound)
        })
    })
}

fn arb_unbounded_problem() -> impl Strategy<Value = Problem> {
    (1usize..=5).prop_flat_map(|vars| {
        prop::collection::vec(
            (
                prop::collection::vec(-7i64..=7, vars),
                -15i64..=15,
                prop::bool::weighted(0.25),
            ),
            0..=7,
        )
        .prop_map(move |raw| {
            let cons = raw
                .into_iter()
                .map(|(coef, const_, eq)| Constraint {
                    coef: SmallVec::from_vec(coef),
                    const_,
                    eq,
                })
                .collect();
            Problem::with_constraints(vars, cons)
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn proptest_omega_agrees_with_brute_force_and_verifies_model((p, bound) in arb_bounded_problem()) {
        let want = brute_force(&p, bound).is_some();
        let got_sat = p.satisfiable().unwrap();
        let got_model = p.solve_model().unwrap();

        prop_assert_eq!(got_sat, want);
        prop_assert_eq!(got_model.is_some(), want);
        if let Some(model) = got_model {
            prop_assert!(p.satisfies(&model), "model {:?} fails {:?}", model, p);
        }
    }

    #[test]
    fn proptest_omega_unbounded_model_soundness(p in arb_unbounded_problem()) {
        let sat = p.satisfiable();
        let model = p.solve_model();
        match (sat, model) {
            (Ok(is_sat), Ok(opt_model)) => {
                prop_assert_eq!(is_sat, opt_model.is_some());
                if let Some(m) = opt_model {
                    prop_assert!(p.satisfies(&m), "model {:?} fails {:?}", m, p);
                }
            }
            (Ok(false), Err(_)) => {
                // Unsatisfiable systems cannot overflow model reconstruction.
                prop_assert!(false, "unsat problem errored in solve_model");
            }
            (Err(_), _) | (_, Err(_)) => {
                // Overflow / TooHard is explicitly permitted without guessing.
            }
        }
    }

    #[test]
    fn proptest_fm_small_agrees_with_omega(
        vars in 1usize..=4,
        raw in prop::collection::vec((prop::collection::vec(-6i64..=6, 4), -12i64..=12), 1..=6),
    ) {
        let dense_rows: Vec<(Vec<i64>, i128)> = raw
            .into_iter()
            .map(|(mut c, k)| {
                c.truncate(vars);
                (c, i128::from(k))
            })
            .collect();
        let refs: Vec<(&[i64], i128)> = dense_rows
            .iter()
            .map(|(c, k)| (c.as_slice(), *k))
            .collect();
        let big_rows: Vec<BigRow> = dense_rows
            .iter()
            .map(|(c, k)| BigRow {
                coef: c.iter().map(|&v| IBig::from(v)).collect(),
                c: IBig::from(*k),
            })
            .collect();

        // Equivalent Omega problem: a·x + c <= 0  <=>  -a·x - c >= 0.
        let omega_prob = Problem::with_constraints(
            vars,
            dense_rows
                .iter()
                .map(|(c, k)| {
                    Constraint::ge(
                        c.iter().map(|&v| -v).collect::<SmallVec<[i64; 8]>>(),
                        -(*k as i64),
                    )
                })
                .collect(),
        );

        let mut fm = FmSmall::new();
        match fm.load_dense(vars, &refs) {
            FmLoadOutcome::Contradiction(id) => {
                verify_proof_dag(&fm, &big_rows, id);
                prop_assert_eq!(omega_prob.satisfiable(), Ok(false));
            }
            FmLoadOutcome::Loaded => {
                if let FmOutcome::Contradiction(id) = fm.eliminate(None) {
                    verify_proof_dag(&fm, &big_rows, id);
                    prop_assert_eq!(omega_prob.satisfiable(), Ok(false));
                } else if let Ok(Some(model)) = omega_prob.solve_model() {
                    for (v, &xv) in model.iter().enumerate() {
                        if let FmBoundsOutcome::Bounds { lo, hi } = fm.project_bounds(v) {
                            if let Some(l) = lo {
                                prop_assert!(i128::from(xv) >= l);
                            }
                            if let Some(h) = hi {
                                prop_assert!(i128::from(xv) <= h);
                            }
                        }
                    }
                }
            }
            FmLoadOutcome::Overflow | FmLoadOutcome::ArityMismatch { .. } => {
                prop_assert!(false, "small inputs should not overflow or mismatch arity");
            }
        }
    }

    #[test]
    fn proptest_big_arithmetic_laws(a in any::<i128>(), b in any::<i128>().prop_filter("nonzero", |&x| x != 0)) {
        let a_b = IBig::from(a);
        let b_b = IBig::from(b);
        let fl = floor_div(&a_b, &b_b);
        let ce = ceil_div(&a_b, &b_b);

        // ceil_div(a, b) == -floor_div(-a, b)
        prop_assert_eq!(&ce, &(-floor_div(&(-&a_b), &b_b)));
        // Exact remainder bracket:
        if b > 0 {
            prop_assert!(&fl * &b_b <= a_b);
            prop_assert!((&fl + 1) * &b_b > a_b);
            prop_assert!(&ce * &b_b >= a_b);
            prop_assert!((&ce - 1) * &b_b < a_b);
        } else {
            prop_assert!(&fl * &b_b >= a_b);
            prop_assert!((&fl + 1) * &b_b < a_b);
            prop_assert!(&ce * &b_b <= a_b);
            prop_assert!((&ce - 1) * &b_b > a_b);
        }
        let g = gcd(&a_b, &b_b);
        prop_assert!(g > IBig::ZERO);
        prop_assert!((&a_b % &g).is_zero());
        prop_assert!((&b_b % &g).is_zero());
    }
}
