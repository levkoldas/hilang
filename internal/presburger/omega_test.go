package presburger

import (
	"math/rand/v2"
	"testing"
)

// bruteForce searches the box |xᵢ| ≤ bound.
func bruteForce(p Problem, bound int64) bool {
	x := make([]int64, p.Vars)
	var rec func(i int) bool
	rec = func(i int) bool {
		if i == p.Vars {
			for _, c := range p.Cons {
				v := c.Const
				for j, a := range c.Coef {
					v += a * x[j]
				}
				if (c.Eq && v != 0) || (!c.Eq && v < 0) {
					return false
				}
			}
			return true
		}
		for x[i] = -bound; x[i] <= bound; x[i]++ {
			if rec(i + 1) {
				return true
			}
		}
		return false
	}
	return rec(0)
}

// The Omega test agrees with exhaustive search on random small systems
// confined to a box (so the search is complete), including ones that are
// satisfiable over the rationals only.
func TestOmegaMatchesBruteForce(t *testing.T) {
	const bound = 5
	r := rand.New(rand.NewPCG(1, 2))
	sat, unsat := 0, 0
	for iter := range 4000 {
		vars := 1 + r.IntN(3)
		p := Problem{Vars: vars}
		for v := range vars {
			box := make([]int64, vars)
			box[v] = 1
			p.Cons = append(p.Cons, Constraint{Coef: box, Const: bound})
			neg := make([]int64, vars)
			neg[v] = -1
			p.Cons = append(p.Cons, Constraint{Coef: neg, Const: bound})
		}
		for range 1 + r.IntN(4) {
			c := Constraint{Coef: make([]int64, vars), Const: r.Int64N(21) - 10, Eq: r.IntN(4) == 0}
			for j := range c.Coef {
				c.Coef[j] = r.Int64N(13) - 6
			}
			p.Cons = append(p.Cons, c)
		}
		got, err := p.Satisfiable()
		if err != nil {
			t.Fatalf("%d: %v", iter, err)
		}
		want := bruteForce(p, bound)
		if got != want {
			t.Fatalf("%d: %+v: omega %v, brute force %v", iter, p, got, want)
		}
		if want {
			sat++
		} else {
			unsat++
		}
	}
	if sat < 100 || unsat < 100 {
		t.Fatalf("unbalanced sample: %d satisfiable, %d not", sat, unsat)
	}
}

// Integer-only infeasibility: 2x = 2y + 1 has rational but no integer
// solutions; 3 ≤ 2x ≤ 3 neither.
func TestOmegaIntegrality(t *testing.T) {
	for _, p := range []Problem{
		{Vars: 2, Cons: []Constraint{{Coef: []int64{2, -2}, Const: -1, Eq: true}}},
		{Vars: 1, Cons: []Constraint{{Coef: []int64{2}, Const: -3}, {Coef: []int64{-2}, Const: 3}}},
		// 27 ≤ 11x + 13y ≤ 45, −10 ≤ 7x − 9y ≤ 4 (Pugh's example of a
		// nonempty real shadow without integer points).
		{Vars: 2, Cons: []Constraint{
			{Coef: []int64{11, 13}, Const: -27}, {Coef: []int64{-11, -13}, Const: 45},
			{Coef: []int64{7, -9}, Const: 10}, {Coef: []int64{-7, 9}, Const: 4},
		}},
	} {
		if ok, err := p.Satisfiable(); ok || err != nil {
			t.Fatalf("%+v: satisfiable %v (%v)", p, ok, err)
		}
	}
}

// An answer the procedure cannot compute is unknown: an error with false,
// never a guessed "satisfiable".
func TestOmegaUnknownIsNotSatisfiable(t *testing.T) {
	const big = 1 << 62
	p := Problem{Vars: 2, Cons: []Constraint{
		{Coef: []int64{big + 1, 3}, Const: -1},
		{Coef: []int64{-(big - 1), 5}, Const: 7},
		{Coef: []int64{3, -(big + 3)}, Const: 2},
		{Coef: []int64{-7, big - 5}, Const: 1},
	}}
	ok, err := p.Satisfiable()
	if err == nil {
		t.Skip("decided without overflow")
	}
	if ok {
		t.Fatalf("answered satisfiable with %v", err)
	}
}
