package sat

import (
	"math/rand/v2"
	"slices"
	"testing"
)

func TestPigeonholeAndSatisfiable(t *testing.T) {
	// 3 pigeons, 2 holes: unsatisfiable.
	var f Formula
	x := [3][2]int{}
	for p := range 3 {
		for h := range 2 {
			x[p][h] = f.NewVar()
		}
		f.Add(x[p][0], x[p][1])
	}
	for h := range 2 {
		f.AtMostOne([]int{x[0][h], x[1][h], x[2][h]})
	}
	if _, ok := f.Solve(); ok {
		t.Fatal("pigeonhole solved")
	}
	var g Formula
	a, b, c := g.NewVar(), g.NewVar(), g.NewVar()
	g.Add(a, b)
	g.Add(-a, c)
	g.Add(-b, -c)
	g.Add(-c, -b)
	m, ok := g.Solve()
	if !ok || !g.Satisfies(m) {
		t.Fatalf("satisfiable formula: %v %v", m, ok)
	}
}

func TestSolveKeepsModelAfterConflictingPreferredBranch(t *testing.T) {
	f := Formula{Vars: 4}
	f.Add(-1, 2, 2)
	f.Add(-1, -2)
	f.Add(1, 3)
	// Variables 1 and 2 tie. Trying 1 first forces conflicting values
	// for 2, so the solver must undo that branch before forcing 3.
	want := []bool{false, false, true, true, true}
	if got, ok := f.Solve(); !ok || !slices.Equal(got, want) {
		t.Fatalf("Solve() = %v, %t; want %v, true", got, ok, want)
	}
}

func TestSolveAgreesWithExhaustiveAssignments(t *testing.T) {
	r := rand.New(rand.NewPCG(39, 53))
	for range 256 {
		f := Formula{Vars: 1 + r.IntN(6)}
		for range r.IntN(16) {
			clause := make([]int, 1+r.IntN(4))
			for i := range clause {
				clause[i] = 1 + r.IntN(f.Vars)
				if r.IntN(2) == 0 {
					clause[i] = -clause[i]
				}
			}
			f.Add(clause...)
		}
		if r.IntN(8) == 0 {
			f.Add()
		}
		assign := make([]bool, f.Vars+1)
		want := false
		for mask := range 1 << f.Vars {
			for v := 1; v <= f.Vars; v++ {
				assign[v] = mask&(1<<(v-1)) != 0
			}
			if f.Satisfies(assign) {
				want = true
				break
			}
		}
		model, ok := f.Solve()
		if ok != want || ok && !f.Satisfies(model) {
			t.Fatalf("clauses %v: model %v, satisfiable %t; want satisfiable %t", f.Clauses, model, ok, want)
		}
	}
}
