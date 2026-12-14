package core

import (
	"math"
	"strconv"
	"strings"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/hash"
)

func elaborateText(t *testing.T, src string) (ModuleData, error) {
	t.Helper()
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return ModuleData{}, err
	}
	if err := Check(m); err != nil {
		t.Fatalf("kernel rejects elaborated module: %v", err)
	}
	return Decode(m)
}

const shapes = `module t::shapes where
  data Shape where
    Circle : Int -> Shape
    Rect : Int -> Int -> Shape
    Dot : Shape

`

func TestCoverage(t *testing.T) {
	md, err := elaborateText(t, shapes+`  total fn area (s : Shape) : Int
    = match s with
      | Circle r => r
      | Rect w h => w + h
      | Dot => 0
`)
	if err != nil {
		t.Fatal(err)
	}
	if len(md.Diagnostics) != 0 {
		t.Fatalf("unexpected diagnostics %v", md.Diagnostics)
	}
	_, err = elaborateText(t, shapes+`  total fn area (s : Shape) : Int
    = match s with
      | Circle r => r
      | Dot => 0
`)
	if err == nil || !strings.Contains(err.Error(), "Rect _ _ is not covered") {
		t.Fatalf("expected missing Rect, got %v", err)
	}
	md, err = elaborateText(t, shapes+`  total fn area (s : Shape) : Int
    = match s with
      | Circle r => r
      | x => 1
      | Dot => 0
`)
	if err != nil {
		t.Fatal(err)
	}
	if len(md.Diagnostics) != 1 || md.Diagnostics[0].Code != "core-coverage" {
		t.Fatalf("expected one inaccessible arm, got %v", md.Diagnostics)
	}
	_, err = elaborateText(t, `module t::lit where
  total fn f (n : Int) : Int
    = match n with
      | 0 => 1
      | 1 => 2
`)
	if err == nil || !strings.Contains(err.Error(), "non-exhaustive") {
		t.Fatalf("integer literals cannot be exhaustive: %v", err)
	}
	_, err = elaborateText(t, `module t::lit where
  partial fn f (n : Int) : Int
    = match n with
      | 0 => 1
`)
	if err != nil {
		t.Fatalf("partial functions may be non-exhaustive: %v", err)
	}
}

func TestCoverageKeepsConstructorSubpatternsDistinct(t *testing.T) {
	src := shapes + `  total fn area (s : Shape) : Int
    = match s with
      | Rect 0 h => h
      | Rect 1 h => h
      | Rect 0 h => 10
      | _ => 0
      | Dot => 3
`
	md, err := elaborateText(t, src)
	if err != nil {
		t.Fatal(err)
	}
	if len(md.Diagnostics) != 2 {
		t.Fatalf("expected the duplicate Rect arm and the arm after the wildcard, got %v", md.Diagnostics)
	}
	// Coverage diagnostics point at the arm body, not its pattern.
	for i, want := range []string{"10", "3"} {
		d := md.Diagnostics[i]
		if d.Code != "core-coverage" || src[d.Span.Lo:d.Span.Hi] != want {
			t.Fatalf("diagnostic %d does not point at arm body %s: %v", i, want, d)
		}
	}
}

func TestProverRejectsFalseGoals(t *testing.T) {
	for _, g := range []string{"x + 1 = x", "x ≤ 0", "x + y ≤ x", "x = y"} {
		if _, err := proveFormula(g, nil); err == nil {
			t.Fatalf("proved the false goal %s", g)
		}
	}
	for _, g := range []string{"(x + y) - y = x", "x + x = 2 * x", "x ≤ x + 1"} {
		p, err := proveFormula(g, nil)
		if err != nil {
			t.Fatalf("%s: %v", g, err)
		}
		if err := replayCertificate(p, g, nil); err != nil {
			t.Fatalf("%s: certificate does not replay: %v", g, err)
		}
	}
	if _, err := proveFormula("y ≥ 0", []string{"y ≥ 5"}); err != nil {
		t.Fatalf("assumption-based goal: %v", err)
	}
}

func TestInternalProofReplaysEveryDisjunct(t *testing.T) {
	const goal = "x ≠ 0"
	for _, tc := range []struct {
		premise string
		want    bool
	}{
		{"x ≤ -1 ∨ x ≥ 1", true},
		{"x ≤ -1 ∨ x = 0", false},
	} {
		assumptions := []string{tc.premise}
		if got := proves(goal, assumptions); got != tc.want {
			t.Fatalf("%q implies %q: got %t, want %t", tc.premise, goal, got, tc.want)
		}
		p, err := proveFormula(goal, assumptions)
		replayed := err == nil && replayCertificate(p, goal, assumptions) == nil
		if replayed != tc.want {
			t.Fatalf("wire proof for %q under %q: got %t, want %t", goal, tc.premise, replayed, tc.want)
		}
	}
}

func TestRefutationRowsStayInCertificateOrder(t *testing.T) {
	assumptions := []string{"(x = 0 ∨ x = 1) ∧ (y = 0 ∨ y = 1)", "z ≠ 0", "a ≥ 0", "b ≥ 0"}
	cases, err := refutationCases("false", assumptions)
	if err != nil || len(cases) != 8 {
		t.Fatalf("got %d cases, err=%v; want eight cases", len(cases), err)
	}
	for i, rows := range cases {
		x, y, z := int64(i/4), int64(i/2%2), int64(1-2*(i%2))
		want := []struct {
			name         string
			coeff, konst int64
		}{
			{"x", 1, -x}, {"x", -1, x}, {"y", 1, -y}, {"y", -1, y},
			{"z", z, 1}, {"a", -1, 0}, {"b", -1, 0},
		}
		if len(rows) != len(want) {
			t.Fatalf("case %d has %d rows, want %d", i, len(rows), len(want))
		}
		for j, w := range want {
			r := rows[j]
			if len(r.coef) != 1 || r.coef[w.name] == nil || r.coef[w.name].Int64() != w.coeff || r.c.Int64() != w.konst {
				t.Fatalf("case %d row %d: got %s, want %d*%s + %d", i, j, r.key(), w.coeff, w.name, w.konst)
			}
		}
	}
}

func TestRefutationPreservesDistinctCaseLimits(t *testing.T) {
	const disj = "(x = 0 ∨ x = 1)"
	const ne = "x ≠ 0"
	for _, tc := range []struct {
		assumptions []string
		want        string
	}{
		{[]string{"false", strings.Repeat(disj+" ∧ ", 6) + disj}, "core: formula has too many disjunctive cases"},
		{[]string{strings.Repeat(ne+" ∧ ", 6) + ne}, "core: refinement branch limit exceeded"},
		{[]string{disj, strings.Repeat(ne+" ∧ ", 5) + ne}, "core: goal splits into too many cases"},
	} {
		if _, err := refutationCases("false", tc.assumptions); err == nil || err.Error() != tc.want {
			t.Fatalf("refuting %q: got %v, want %q", tc.assumptions, err, tc.want)
		}
	}
}

func TestFMEliminationRetainsLongWitness(t *testing.T) {
	rows := []*LinExpr{{Coeff: map[string]int64{"x100": 1}}}
	for i := 100; i < 164; i++ {
		rows = append(rows, &LinExpr{Coeff: map[string]int64{
			"x" + strconv.Itoa(i): -1, "x" + strconv.Itoa(i+1): 1,
		}})
	}
	rows = append(rows, &LinExpr{Const: 1, Coeff: map[string]int64{"x164": -1}})
	var work fmWorkspace
	witness, err := work.refute(rows, refinementRowBudget)
	if err != nil || len(witness) != len(rows) {
		t.Fatalf("got %d witness terms, want %d: %v", len(witness), len(rows), err)
	}
	pairs := make([]any, len(witness))
	for i, term := range witness {
		if term.index != i || term.weight != 1 {
			t.Fatalf("term %d: got %+v, want index %d with weight one", i, term, i)
		}
		pairs[i] = []any{uint64(term.index), term.weight}
	}
	base := make([]*irow, len(rows))
	for i, r := range rows {
		base[i] = bigRow(r)
	}
	budget := 8
	if err := replayTree([]any{uint64(0), pairs}, base, &budget); err != nil {
		t.Fatal(err)
	}
}

// The fixed-width elimination gives up on an overflowing combination;
// the exact integer search behind it still finds the refutation.
func TestOverflowingEliminationFallsBackToExactSearch(t *testing.T) {
	assumptions := []string{"9223372036854775807 * x ≤ -1", "2 * x ≥ 0"}
	cases, err := refutationCases("false", assumptions)
	if err != nil || len(cases) != 1 {
		t.Fatalf("cases: %v %v", cases, err)
	}
	small, ok := smallRows(cases[0])
	if !ok {
		t.Fatal("rows do not fit in int64")
	}
	var work fmWorkspace
	if _, err := work.refute(small, refinementRowBudget); err == nil || !strings.Contains(err.Error(), "coefficient overflow in elimination") {
		t.Fatalf("expected overflow before the pivot cancels, got %v", err)
	}
	p, err := proveFormula("false", assumptions)
	if err != nil {
		t.Fatal(err)
	}
	if err := replayCertificate(p, "false", assumptions); err != nil {
		t.Fatal(err)
	}
}

func TestFMProofReplayUsesExactWideSums(t *testing.T) {
	const goal = "false"
	assumptions := []string{
		"9223372036854775807 * x ≤ -9223372036854775807",
		"9223372036854775807 * x ≥ 0",
	}
	// Repeat each premise five times: partial sums exceed 128 bits,
	// but the final coefficient cancels and the constant is positive.
	pairs := make([]any, 0, 10)
	for i := range uint64(2) {
		for range 5 {
			pairs = append(pairs, []any{i, int64(math.MaxInt64)})
		}
	}
	replay := func() error {
		proof := cbor.Encode(map[string]any{
			"version": uint64(certVersion), "goal": goal, "hyps": assumptions,
			"lemmas": []any{}, "cases": []any{[]any{uint64(0), pairs}},
		})
		return replayCertificate(proof, goal, assumptions)
	}
	if err := replay(); err != nil {
		t.Fatalf("wide contradiction did not replay: %v", err)
	}
	pairs[len(pairs)-1] = []any{uint64(1), int64(math.MaxInt64 - 1)}
	if err := replay(); err == nil || !strings.Contains(err.Error(), "does not derive a contradiction") {
		t.Fatalf("accepted wrong multiplier or failed for the wrong reason: %v", err)
	}
	pairs[len(pairs)-1] = []any{uint64(1), int64(math.MaxInt64)}
	assumptions[0] = "9223372036854775807 * x ≤ 9223372036854775807"
	if err := replay(); err == nil || !strings.Contains(err.Error(), "does not derive a contradiction") {
		t.Fatalf("accepted a wide negative constant as a contradiction: %v", err)
	}
}
