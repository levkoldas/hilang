package core

import (
	"fmt"
	"strings"
	"testing"

	"hilang/internal/cbor"
)

// proveAndReplay proves goal under hyps by the automatic procedure and
// replays the certificate, returning its congruence pairs.
func proveAndReplay(t *testing.T, goal string, hyps []string) []any {
	t.Helper()
	p, err := proveFormula(goal, hyps, proveOpts{mode: decideFull})
	if err != nil {
		t.Fatalf("%s under %v: %v", goal, hyps, err)
	}
	if err := replayCertificate(p, goal, hyps); err != nil {
		t.Fatalf("%s: the certificate does not replay: %v", goal, err)
	}
	v, err := cbor.Decode(p)
	if err != nil {
		t.Fatal(err)
	}
	return v.(map[string]any)["cong"].([]any)
}

// Arithmetic equalities feed congruence and congruence equalities feed
// arithmetic, through nested applications and across a case split the
// integers force (a non-convex disjunction of equalities).
func TestCongruenceCombinesWithArithmetic(t *testing.T) {
	for _, c := range []struct {
		goal string
		hyps []string
	}{
		{"f(k) = f(n)", []string{"k ≤ n", "n ≤ k"}},
		{"g(f(k),1) = g(f(n),1)", []string{"k + 1 = n + 1"}},
		{"g(f(k),1) = g(3,1)", []string{"k = n", "f(n) = 3"}},
		{"h(g(f(2*k),y)) + 1 = h(g(f(m),x)) + 1", []string{"m = k + k", "x = y"}},
		{"f(k) = 5", []string{"0 ≤ k", "k ≤ 1", "f(0) = 5", "f(1) = 5"}},
		{"f(k) + f(n) = 2*f(n)", []string{"k - n = 0"}},
	} {
		if cong := proveAndReplay(t, c.goal, c.hyps); len(cong) == 0 {
			t.Errorf("%s: proved without a congruence", c.goal)
		}
	}
}

// The congruences are chosen by the arithmetic, not enumerated: the pair a
// proof needs is found among many applications of the function.
func TestCongruenceAmongManyApplications(t *testing.T) {
	var hyps []string
	for i := range 16 {
		hyps = append(hyps, fmt.Sprintf("f(a%02d) ≥ %d", i, i))
	}
	hyps = append(hyps, "a14 = a15")
	cong := proveAndReplay(t, "f(a14) ≥ 15", hyps)
	if len(cong) != 1 {
		t.Fatalf("congruences %v, want only the pair a14 = a15 equates", cong)
	}
}

// Congruence proves nothing about applications whose arguments may
// differ, and the kernel builds a congruence fact only for two
// applications of one function, from at most maxCongruences pairs.
func TestCongruenceRejects(t *testing.T) {
	for _, c := range []struct {
		goal string
		hyps []string
	}{
		{"f(k) = f(n)", []string{"k ≤ n"}},
		{"f(k,1) = f(k,2)", nil},
		{"g(f(k)) = g(f(n))", []string{"0 ≤ k", "k ≤ 1", "n = 1 - k"}},
	} {
		if _, err := proveFormula(c.goal, c.hyps, proveOpts{mode: decideFull}); err == nil {
			t.Errorf("proved %s under %v", c.goal, c.hyps)
		}
	}
	goal, hyps := "f(k) = f(n)", []string{"k ≤ n", "n ≤ k"}
	p, err := proveFormula(goal, hyps, proveOpts{mode: decideFull})
	if err != nil {
		t.Fatal(err)
	}
	v, err := cbor.Decode(p)
	if err != nil {
		t.Fatal(err)
	}
	m := v.(map[string]any)
	replay := func(change func(m map[string]any), want string) {
		t.Helper()
		forged := map[string]any{}
		for k, x := range m {
			forged[k] = x
		}
		change(forged)
		h, _ := textList(forged["hyps"])
		err := replayCertificate(cbor.Encode(forged), goal, h)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("forged certificate: %v, want %q", err, want)
		}
	}
	// The same refutation where n may exceed k: the case k < n stays open.
	replay(func(m map[string]any) { m["hyps"] = []any{"k ≤ n", "n ≤ k + 1"} }, "contradiction")
	replay(func(m map[string]any) { m["cong"] = []any{[]any{"f(k)", "g(n)"}} }, "two applications of one function")
	replay(func(m map[string]any) { m["cong"] = []any{[]any{"f(k)", "k"}} }, "not an application")
	many := make([]any, maxCongruences+1)
	for i := range many {
		many[i] = []any{"f(k)", "f(n)"}
	}
	replay(func(m map[string]any) { m["cong"] = many }, "congruences are malformed")
}
