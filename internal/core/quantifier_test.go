package core

import (
	"errors"
	"strings"
	"testing"
)

const gatherSrc = `@[no_prelude]
module t::q where
  total fn get (a : Array Int) (i : Int) : Int
    requires 0 ≤ i ∧ i < len(a)
    ensures result = array_get a i
    = array_get a i

  total fn gather (xs : Array Int) (idx : Array Int) (k : Int) : Int
    requires 0 ≤ k ∧ k < len(idx) ∧ ∀ j < len(idx), 0 ≤ array_get idx j ∧ array_get idx j < len(xs)
    = get xs (get idx k)
`

// A precondition quantified over a symbolic bound proves the indexing of
// one array by the elements of another in bounds: the call's obligation
// instantiates the universal at k (E-matching on array_get idx).
func TestSymbolicQuantifierProvesIndexBounds(t *testing.T) {
	if _, err := elaborateText(t, gatherSrc); err != nil {
		t.Fatal(err)
	}
}

// Without the upper bound the claim is false (an element may index past
// xs), and the obligation is rejected.
func TestFalseQuantifiedClaimRejected(t *testing.T) {
	src := strings.Replace(gatherSrc, " ∧ array_get idx j < len(xs)", "", 1)
	_, err := elaborateText(t, src)
	if err == nil || !strings.Contains(err.Error(), "not discharged") {
		t.Fatalf("admitted an out-of-bounds read: %v", err)
	}
}

// The kernel replays the quantifier steps itself; quantified formulas are
// well scoped; omega does not instantiate; a false universal is refuted
// by no instance; cegis finds the instance no trigger suggests.
func TestQuantifierCertificateReplay(t *testing.T) {
	hyps := []string{"(∀ %0 ∈ [0, -1 + n], f(%0) ≥ 0)", "0 ≤ k", "k < n"}
	goal := "f(k) ≥ 0"
	p, err := proveFormula(goal, hyps, proveOpts{mode: decideFull})
	if err != nil {
		t.Fatal(err)
	}
	if err := replayCertificate(p, goal, hyps); err != nil {
		t.Fatal(err)
	}
	if _, err := proveFormula(goal, hyps, proveOpts{mode: decideInteger}); err == nil {
		t.Fatal("omega instantiated a universal hypothesis")
	}
	if _, err := decodeFormula("(∀ %1 ∈ [0, n], f(%1) ≥ 0)"); err == nil {
		t.Fatal("decoded a quantifier not named by its depth")
	}
	if _, err := decodeFormula("f(%0) ≥ 0"); err == nil {
		t.Fatal("decoded a free quantified variable")
	}
	if _, err := certTerm("1 + %0"); err == nil {
		t.Fatal("accepted an instantiation term with a quantified variable")
	}
	if _, err := proveFormula("(∀ %0 ∈ [0, n], f(%0) ≥ 0)", []string{"f(0) ≥ 0"}, proveOpts{mode: decideCEGIS}); err == nil {
		t.Fatal("proved a universal from one instance")
	}
	// No application mentions i, so no trigger: E-matching fails and the
	// counterexample-guided loop instantiates at k.
	noTrigger := []string{"(∀ %0 ∈ [0, -1 + n], %0 ≠ k)", "k ≥ 0"}
	if _, err := proveFormula("k ≥ n", noTrigger, proveOpts{mode: decideFull}); err == nil {
		t.Fatal("E-matching instantiated without a trigger")
	}
	p, err = proveFormula("k ≥ n", noTrigger, proveOpts{mode: decideCEGIS})
	if err != nil {
		t.Fatal(err)
	}
	if err := replayCertificate(p, "k ≥ n", noTrigger); err != nil {
		t.Fatal(err)
	}
	// A false goal: cegis reports the counterexample.
	if _, err := proveFormula("k ≥ n + 1", noTrigger, proveOpts{mode: decideCEGIS}); err == nil || !strings.Contains(err.Error(), "counterexample") {
		t.Fatalf("got %v, want a counterexample", err)
	}
}

// proof_budget counts search steps, not tactics.
func TestProofBudgetBoundsSearch(t *testing.T) {
	hyps := []string{"x ≤ -1 ∨ x ≥ 1", "y = 0 ∨ y = 1", "x * y ≥ 0"}
	one := 1
	if _, err := proveFormula("x ≠ 0", hyps, proveOpts{mode: decideFull, budget: &one}); !errors.Is(err, errBudget) {
		t.Fatalf("got %v, want the budget exhausted", err)
	}
	plenty := 10_000
	if _, err := proveFormula("x ≠ 0", hyps, proveOpts{mode: decideFull, budget: &plenty}); err != nil {
		t.Fatal(err)
	}
	if plenty == 10_000 {
		t.Fatal("the search took no step from the budget")
	}
}

// The deciders differ: omega is complete over ℤ where linarith reasons
// over ℚ, product lemmas are beyond omega, and smt needs an installed
// solver.
func TestTacticsAreDistinct(t *testing.T) {
	cases := []struct {
		src, want string // want "" when admitted
	}{
		{"theorem odd (x : Int) : 2 * x ≠ 1 := by { omega }", ""},
		{"theorem odd (x : Int) : 2 * x ≠ 1 := by { linarith }", "linarith cannot prove"},
		{"theorem lt (n : {v : Int | v > 0}) : n - 1 < n := by { linarith }", ""},
		{"theorem nl (x : {v : Int | v ≥ 2}) (y : {v : Int | v ≥ 3}) : x * y ≥ 6 := by { cegis }", ""},
		{"theorem nl (x : {v : Int | v ≥ 2}) (y : {v : Int | v ≥ 3}) : x * y ≥ 6 := by { omega }", "omega cannot prove"},
		{"theorem s (x : Int) : x + 1 > x := by { smt }", "z3 or cvc5"},
		{"theorem c (x : Int) : x = x := by { coinduction }", "unsupported proof tactic"},
	}
	t.Setenv("PATH", t.TempDir())
	for _, tc := range cases {
		_, err := elaborateText(t, "@[no_prelude]\nmodule t::d where\n  "+tc.src+"\n")
		switch {
		case tc.want == "" && err != nil:
			t.Errorf("%s: %v", tc.src, err)
		case tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)):
			t.Errorf("%s: got %v, want an error with %q", tc.src, err, tc.want)
		}
	}
}

// An admitted theorem is checked again whenever the kernel checks its
// module: nothing remembers the admission, so a proof replaced afterwards
// by a forged certificate is rejected.
func TestKernelRechecksAdmittedTheorems(t *testing.T) {
	md, err := elaborateText(t, "@[no_prelude]\nmodule t::r where\n  theorem t1 (x : Int) : x + 1 > x := by { omega }\n")
	if err != nil {
		t.Fatal(err)
	}
	if err := recheck(md); err != nil {
		t.Fatal(err)
	}
	for i := range md.Decls {
		if md.Decls[i].Name != "t1" {
			continue
		}
		goal := md.Decls[i].Proof.Goal
		cheat, err := proveFormula(goal, []string{"false"}, proveOpts{mode: decideFull})
		if err != nil {
			t.Fatal(err)
		}
		md.Decls[i].Proof = &Proof{Kind: PSMT, Goal: goal, Cert: newCertificate(goal, []string{"false"}, cheat, md.Source)}
	}
	if err := recheck(md); err == nil {
		t.Fatal("admitted a theorem whose proof was replaced after an earlier admission")
	}
}
