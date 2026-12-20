// Package presburger decides conjunctions of linear constraints over the
// integers with the Omega test (W. Pugh, "The Omega Test: a fast and
// practical integer programming algorithm for dependence analysis",
// Supercomputing 1991; CACM 35(8), 1992), the decision procedure behind
// polyhedral dependence analysis (isl and the Omega library use it or its
// descendants).
//
// Equalities are eliminated exactly, with Pugh's symmetric-modulo
// substitution when no variable has a unit coefficient. Inequalities are
// eliminated by Fourier–Motzkin: when every combined pair has a unit
// coefficient the real shadow is exact; otherwise a satisfiable dark
// shadow proves an integer solution, an unsatisfiable real shadow refutes
// one, and in between the problem splinters into finitely many equality
// cases. The procedure is exact; its worst case is exponential, as integer
// programming must be, but dependence problems are small.
package presburger

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
)

// Constraint is Σ Coef[i]·xᵢ + Const = 0 (Eq) or ≥ 0.
type Constraint struct {
	Coef  []int64
	Const int64
	Eq    bool
}

// Problem is a conjunction of constraints over Vars integer variables.
type Problem struct {
	Vars int
	Cons []Constraint
}

// ErrOverflow reports a coefficient outside int64: the answer is unknown.
var ErrOverflow = errors.New("presburger: coefficient overflow")

// maxSplinters bounds the splinter cases one decision explores in all;
// past it the answer is unknown (ErrTooHard).
const maxSplinters = 4096

// ErrTooHard reports a problem whose splintering exceeds maxSplinters.
var ErrTooHard = errors.New("presburger: too many splinters")

// Satisfiable reports whether some integer point satisfies every
// constraint. The answer is exact; when the procedure cannot finish
// (ErrOverflow, ErrTooHard) it returns false with the error, never a
// guess: callers treat an error as unknown.
func (p Problem) Satisfiable() (bool, error) {
	s := &solver{}
	cons := make([]row, 0, len(p.Cons))
	for _, c := range p.Cons {
		if len(c.Coef) > p.Vars {
			return false, fmt.Errorf("presburger: constraint over %d variables in a problem of %d", len(c.Coef), p.Vars)
		}
		r := row{coef: make([]int64, p.Vars), c: c.Const, eq: c.Eq}
		copy(r.coef, c.Coef)
		cons = append(cons, r)
	}
	ok := s.solve(cons)
	if s.err != nil {
		return false, s.err
	}
	return ok, nil
}

type row struct {
	coef []int64
	c    int64
	eq   bool
}

type solver struct {
	err       error
	splinters int // splinter cases explored so far, against maxSplinters
}

func (s *solver) fail(err error) {
	if s.err == nil {
		s.err = err
	}
}

func (s *solver) mul(a, b int64) int64 {
	hi, lo := bits.Mul64(uint64(abs(a)), uint64(abs(b)))
	if hi != 0 || lo > math.MaxInt64 {
		s.fail(ErrOverflow)
		return 0
	}
	if (a < 0) != (b < 0) {
		return -int64(lo)
	}
	return int64(lo)
}

func (s *solver) add(a, b int64) int64 {
	r := a + b
	if (a > 0 && b > 0 && r < 0) || (a < 0 && b < 0 && r >= 0) {
		s.fail(ErrOverflow)
	}
	return r
}

func abs(a int64) int64 {
	if a < 0 {
		return -a
	}
	return a
}

func gcd(a, b int64) int64 {
	a, b = abs(a), abs(b)
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// floorDiv is ⌊a/b⌋ for b > 0.
func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b != 0 && a < 0 {
		q--
	}
	return q
}

// modHat is Pugh's symmetric remainder a − m·⌊a/m + 1/2⌋.
func modHat(a, m int64) int64 {
	return a - m*floorDiv(2*a+m, 2*m)
}

// combine returns x·a + y·b as a new row (both constraints scaled).
func (s *solver) combine(x int64, a row, y int64, b row) row {
	r := row{coef: make([]int64, len(a.coef))}
	for i := range r.coef {
		r.coef[i] = s.add(s.mul(x, a.coef[i]), s.mul(y, b.coef[i]))
	}
	r.c = s.add(s.mul(x, a.c), s.mul(y, b.c))
	return r
}

// normalize divides by the coefficients' gcd, tightening an inequality's
// constant; it reports false when the row is unsatisfiable and drop when
// it is trivially true.
func normalize(r *row) (ok, drop bool) {
	g := int64(0)
	for _, a := range r.coef {
		g = gcd(g, a)
	}
	if g == 0 {
		if r.eq {
			return r.c == 0, true
		}
		return r.c >= 0, true
	}
	if r.eq {
		if r.c%g != 0 {
			return false, true
		}
		r.c /= g
	} else {
		r.c = floorDiv(r.c, g)
	}
	for i := range r.coef {
		r.coef[i] /= g
	}
	return true, false
}

func clone(cons []row) []row {
	out := make([]row, len(cons))
	for i, r := range cons {
		out[i] = row{coef: append([]int64(nil), r.coef...), c: r.c, eq: r.eq}
	}
	return out
}

// widen adds a variable column to every row.
func widen(cons []row) []row {
	for i := range cons {
		cons[i].coef = append(cons[i].coef, 0)
	}
	return cons
}

func (s *solver) solve(cons []row) bool {
	if s.err != nil {
		return true // unknown: possibly satisfiable
	}
	// Normalize, dropping trivially true rows.
	kept := cons[:0]
	for i := range cons {
		ok, drop := normalize(&cons[i])
		if !ok {
			return false
		}
		if !drop {
			kept = append(kept, cons[i])
		}
	}
	cons = kept
	// Eliminate an equality.
	for ei := range cons {
		if !cons[ei].eq {
			continue
		}
		eq := cons[ei]
		k, best := -1, int64(0)
		for i, a := range eq.coef {
			if a != 0 && (k < 0 || abs(a) < best) {
				k, best = i, abs(a)
			}
		}
		if best != 1 {
			// σ with m·σ = Σ â_i x_i + ĉ, where x_k's coefficient is ±1:
			// solving it for x_k and substituting shrinks the equality.
			m := best + 1
			cons = widen(clone(cons))
			sigma := len(cons[0].coef) - 1
			aux := row{coef: make([]int64, len(cons[0].coef)), eq: true}
			for i, a := range cons[ei].coef[:sigma] {
				aux.coef[i] = modHat(a, m)
			}
			aux.coef[sigma] = -m
			aux.c = modHat(cons[ei].c, m)
			return s.solve(substitute(s, append(cons, aux), len(cons), k))
		}
		return s.solve(substitute(s, clone(cons), ei, k))
	}
	return s.eliminate(cons)
}

// substitute solves row ei for variable k (unit coefficient) and removes
// k from every other row; row ei itself is dropped.
func substitute(s *solver, cons []row, ei, k int) []row {
	eq := cons[ei]
	sign := eq.coef[k] // ±1
	out := make([]row, 0, len(cons)-1)
	for i, r := range cons {
		if i == ei {
			continue
		}
		if b := r.coef[k]; b != 0 {
			// r − (b/a_k)·eq, with 1/a_k = a_k for a_k = ±1.
			n := s.combine(1, r, -s.mul(b, sign), eq)
			n.eq = r.eq
			r = n
		}
		out = append(out, r)
	}
	return out
}

// eliminate decides a system of inequalities by Fourier–Motzkin with the
// Omega test's dark shadow and splinters.
func (s *solver) eliminate(cons []row) bool {
	if s.err != nil {
		return true
	}
	if len(cons) == 0 {
		return true
	}
	n := len(cons[0].coef)
	// Pick the variable to eliminate: exact eliminations first, then the
	// fewest pairs. A variable bounded on one side only is unconstrained.
	best, bestExact, bestPairs := -1, false, 0
	for v := range n {
		lower, upper := 0, 0
		unitLower, unitUpper := true, true
		for _, r := range cons {
			switch a := r.coef[v]; {
			case a > 0:
				lower++
				unitLower = unitLower && a == 1
			case a < 0:
				upper++
				unitUpper = unitUpper && a == -1
			}
		}
		if lower+upper == 0 {
			continue
		}
		if lower == 0 || upper == 0 {
			// Drop every row involving v: v can satisfy them all.
			var rest []row
			for _, r := range cons {
				if r.coef[v] == 0 {
					rest = append(rest, r)
				}
			}
			return s.solve(rest)
		}
		exact := unitLower || unitUpper
		pairs := lower * upper
		if best < 0 || (exact && !bestExact) || (exact == bestExact && pairs < bestPairs) {
			best, bestExact, bestPairs = v, exact, pairs
		}
	}
	if best < 0 {
		for _, r := range cons {
			if r.c < 0 {
				return false
			}
		}
		return true
	}
	v := best
	var lowers, uppers, rest []row
	for _, r := range cons {
		switch {
		case r.coef[v] > 0:
			lowers = append(lowers, r)
		case r.coef[v] < 0:
			uppers = append(uppers, r)
		default:
			rest = append(rest, r)
		}
	}
	shadow := func(dark bool) []row {
		out := clone(rest)
		for _, l := range lowers {
			for _, u := range uppers {
				a, b := l.coef[v], -u.coef[v]
				r := s.combine(b, l, a, u) // b·(a·x + α) + a·(−b·x + β)
				if dark {
					r.c = s.add(r.c, -s.mul(a-1, b-1))
				}
				out = append(out, r)
			}
		}
		return out
	}
	if bestExact {
		return s.solve(shadow(false))
	}
	if s.solve(shadow(true)) {
		return true
	}
	if !s.solve(shadow(false)) {
		return false
	}
	// Splinters (Pugh's grey shadow): an integer solution outside the dark
	// shadow lies close to a lower bound a·x ≥ −α: a·x + α = i for
	// 0 ≤ i ≤ ⌊(a·B − a − B)/B⌋, B the largest upper-bound coefficient —
	// or, symmetrically, close to an upper bound. The side with fewer
	// splinters is enumerated (the other by negating x).
	count := func(near, far []row) int64 {
		m := int64(0)
		for _, u := range far {
			m = max(m, abs(u.coef[v]))
		}
		n := int64(0)
		for _, l := range near {
			a := abs(l.coef[v])
			n = s.add(n, floorDiv(s.add(s.mul(a, m), -s.add(a, m)), m)+1)
		}
		return n
	}
	if count(uppers, lowers) < count(lowers, uppers) {
		cons = clone(cons)
		for i := range cons {
			cons[i].coef[v] = -cons[i].coef[v]
		}
		lowers, uppers = nil, nil
		for _, r := range cons {
			switch {
			case r.coef[v] > 0:
				lowers = append(lowers, r)
			case r.coef[v] < 0:
				uppers = append(uppers, r)
			}
		}
	}
	maxUpper := int64(0)
	for _, u := range uppers {
		maxUpper = max(maxUpper, -u.coef[v])
	}
	for _, l := range lowers {
		a := l.coef[v]
		limit := floorDiv(s.add(s.mul(a, maxUpper), -s.add(a, maxUpper)), maxUpper)
		for i := int64(0); i <= limit; i++ {
			if s.splinters++; s.splinters > maxSplinters {
				s.fail(ErrTooHard)
				return false
			}
			eq := row{coef: append([]int64(nil), l.coef...), c: s.add(l.c, -i), eq: true}
			if s.solve(append(clone(cons), eq)) {
				return true
			}
			if s.err != nil {
				return false
			}
		}
	}
	return false
}
