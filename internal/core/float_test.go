package core

import (
	"math"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/solver"
	"hilang/internal/syntax"
)

// Float operators elaborate to their own primitives and never mix with Int.
func TestFloatOperators(t *testing.T) {
	md, err := elaborateText(t, `module t::fl where
  total fn f (x : Float) (y : Float) : Bool
    = x * y + 1.0 > - x
`)
	if err != nil {
		t.Fatal(err)
	}
	prims := map[string]bool{}
	var walk func(*Term)
	walk = func(t *Term) {
		if t == nil {
			return
		}
		if t.Kind == KPrim {
			prims[t.Name] = true
		}
		for _, a := range t.Args {
			walk(a)
		}
	}
	for _, d := range md.Decls {
		if d.Name == "f" {
			walk(d.Body)
		}
	}
	for _, want := range []string{"fgt", "fadd", "fmul", "fneg"} {
		if !prims[want] {
			t.Fatalf("primitives %v lack %s", prims, want)
		}
	}
	for src, want := range map[string]string{
		"total fn g (x : Float) : Float = x + 1":   "mixes Float and Int",
		"total fn g (x : Float) : Float = x % 2.0": "not defined on Float",
	} {
		_, err := elaborateText(t, "module t::bad where\n  "+src+"\n")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: error %v, want %q", src, err, want)
		}
	}
}

// Float refinements and requires are discharged by literals (evaluated
// by IEEE-754 binary64) and by values that carry them; a NaN escapes a
// check that only rules out the ordered cases.
func TestFloatRefinements(t *testing.T) {
	const unit = `module t::fr where
  total fn unit (x : {v : Float | 0.0 ≤ v ∧ v ≤ 1.0}) : Float = x
  total fn scaled (x : Float) : Float
    requires 0.0 ≤ x ∧ x ≤ 1.0
    = x * 2.0
`
	if _, err := elaborateText(t, unit+`  total fn half : Float = unit 0.5
  total fn edge : Float = unit (-0.0) + unit 1.0
  total fn quarter : Float = scaled (0.5 / 2.0)
  total fn pass (y : {v : Float | 0.25 ≤ v ∧ v ≤ 0.5}) : Float = unit y + scaled y
  total fn clamp (x : Float) : {v : Float | 0.0 ≤ v ∧ v ≤ 1.0}
    = if 0.0 ≤ x then (if x ≤ 1.0 then x else 1.0) else 0.0
  total fn guarded (x : Float) : Float = if 0.0 < x ∧ x < 1.0 then scaled x else 0.0
`); err != nil {
		t.Fatal(err)
	}
	for src, want := range map[string]string{
		"total fn big : Float = unit 1.5":                            "not discharged",
		"total fn tiny : Float = unit (0.0 - 0.1)":                   "not discharged",
		"total fn nan : Float = unit (0.0 / 0.0)":                    "not discharged",
		"total fn sum : Float = unit (0.5 + 0.5000001)":              "not discharged",
		"total fn any (x : Float) : Float = scaled x":                "not discharged",
		"total fn wide (y : {v : Float | v ≤ 1.0}) : Float = unit y": "not discharged",
		// For a NaN neither test holds and x itself is returned.
		"total fn clamp (x : Float) : {v : Float | 0.0 ≤ v ∧ v ≤ 1.0}\n    = if x < 0.0 then 0.0 else if x > 1.0 then 1.0 else x": "obligation result",
	} {
		_, err := elaborateText(t, unit+"  "+src+"\n")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: error %v, want %q", src, err, want)
		}
	}
}

// Float theorems: literal comparisons and arithmetic are decided exactly,
// comparisons are IEEE-754's (NaN unordered, -0 = +0) and a partial order
// on the non-NaN values; nothing else is known of Float variables, so
// algebraic laws that fail for some floats are rejected.
func TestFloatTheorems(t *testing.T) {
	for _, src := range []string{
		"theorem a : 0.1 + 0.2 ≠ 0.3 := by { omega }",
		"theorem b : 0.1 + 0.2 > 0.3 ∧ 0.1 + 0.2 = 0.30000000000000004 := by { omega }",
		"theorem c : (0.1 + 0.2) + 0.3 ≠ 0.1 + (0.2 + 0.3) := by { omega }",
		"theorem d : 0.0 = -0.0 ∧ ¬(-0.0 < 0.0) := by { omega }",
		"theorem e : 1.0 / -0.0 < 0.0 ∧ 1.0 / (-0.0 + 0.0) > 0.0 := by { omega }",
		"theorem f : 0.0 / 0.0 ≠ 0.0 / 0.0 ∧ ¬(0.0 / 0.0 ≤ 1.0) ∧ ¬(0.0 / 0.0 > 1.0) := by { omega }",
		"theorem g : 1.0e308 * 10.0 = 2.0 / 0.0 ∧ 9007199254740992.0 + 1.0 = 9007199254740992.0 := by { omega }",
		"theorem h (x : Float) (y : Float) (z : Float) (p : {q : Prop | x ≤ y}) (r : {q : Prop | y < z}) : x < z := by { omega }",
		"theorem i (x : Float) (p : {q : Prop | 0.0 ≤ x}) : x = x := by { omega }",
		"theorem j (x : Float) (y : Float) (p : {q : Prop | x = x ∧ y = y}) : x ≤ y ∨ y < x := by { omega }",
		"theorem k (x : Float) (y : Float) (p : {q : Prop | x ≠ x}) : ¬(x ≤ y) ∧ ¬(y ≤ x) ∧ x ≠ y := by { omega }",
		"theorem l (x : Float) (y : Float) (p : {q : Prop | x ≤ y ∧ y ≤ x}) : x = y := by { omega }",
		"theorem m (x : Float) (p : {q : Prop | x = x}) : x ≥ -1.0 / 0.0 := by { omega }",
	} {
		if _, err := elaborateText(t, "module t::ft where\n  "+src+"\n"); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
	for _, src := range []string{
		"theorem a : 0.1 + 0.2 = 0.3 := by { omega }",
		"theorem b (x : Float) : x + 0.0 = x := by { omega }",
		// x + 0.0 is +0 for x = -0: the reciprocals differ in sign.
		"theorem c (x : Float) (p : {q : Prop | x = x}) : 1.0 / (x + 0.0) = 1.0 / x := by { omega }",
		"theorem d (a : Float) (b : Float) (c : Float) : (a + b) + c = a + (b + c) := by { omega }",
		"theorem e (x : Float) : x = x := by { omega }",
		"theorem f (x : Float) (y : Float) : x ≤ y ∨ y < x := by { omega }",
		// -0 = +0, but their reciprocals are -∞ and +∞.
		"theorem g (x : Float) (y : Float) (p : {q : Prop | x = y}) : 1.0 / x = 1.0 / y := by { omega }",
		"theorem h : 0.0 / 0.0 = 0.0 / 0.0 := by { omega }",
	} {
		_, err := elaborateText(t, "module t::ft where\n  "+src+"\n")
		if err == nil || !strings.Contains(err.Error(), "cannot prove") {
			t.Fatalf("%s: error %v, want a failed proof", src, err)
		}
	}
	for src, want := range map[string]string{
		"theorem a (x : Float) : x ≤ 1 := by { omega }":               "mixes Float and Int",
		"theorem b (x : Float) (n : Int) : x + n = x := by { omega }": "mixes Float and Int",
		"theorem c (x : Float) : x % 2.0 = x := by { omega }":         "not defined on Float",
		"theorem d (x : Float) : ∀ i < x, i ≥ 0 := by { omega }":      "not an integer term",
		"theorem e : 1.0e400 > 0.0 := by { omega }":                   "not a binary64 value",
	} {
		_, err := elaborateText(t, "module t::ft where\n  "+src+"\n")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: error %v, want %q", src, err, want)
		}
	}
}

// The kernel evaluates Float operations on literals itself wherever it
// reads or builds them, leaving a NaN result an application known only to
// be a NaN; ordinals follow the IEEE-754 order with ±0 at 0.
func TestFloatLiteralEvaluation(t *testing.T) {
	lit := func(f float64) *LinExpr { return linConstant(int64(math.Float64bits(f))) }
	if got := floatApp("$fadd", lit(0.1), lit(0.2)); !isConstLin(got) || uint64(got.Const) != math.Float64bits(0.30000000000000004) {
		t.Fatalf("0.1 + 0.2 = %s", got)
	}
	if got := floatApp(floatNeg, lit(0)); uint64(got.Const) != 1<<63 {
		t.Fatalf("-0.0 = %s", got)
	}
	nan := floatApp("$fsub", lit(math.Inf(1)), lit(math.Inf(1)))
	if isConstLin(nan) {
		t.Fatalf("∞ - ∞ has bits %s; a NaN's bits are not determined", nan)
	}
	for _, c := range []struct {
		v   *LinExpr
		ord int64
	}{
		{lit(0), 0}, {lit(math.Copysign(0, -1)), 0}, {lit(math.Inf(1)), floatOrdInf}, {lit(math.Inf(-1)), -floatOrdInf},
		{lit(math.SmallestNonzeroFloat64), 1}, {lit(-math.SmallestNonzeroFloat64), -1}, {nan, floatOrdNaN},
		{floatApp("$fmul", nan, lit(0)), floatOrdNaN},
	} {
		if got := floatApp(floatOrd, c.v); !isConstLin(got) || got.Const != c.ord {
			t.Fatalf("ordinal of %s = %s, want %d", c.v, got, c.ord)
		}
	}
	// Read back from text and substituted, literals evaluate the same way.
	f, err := decodeFormula("$ford($fadd(4591870180066957722,4596373779694328218)) = $ford(x)")
	if err != nil {
		t.Fatal(err)
	}
	if want := floatOrdinal(math.Float64bits(0.30000000000000004)); f.Left.Const != want || len(f.Left.Coeff) != 0 {
		t.Fatalf("decoded %s, want the ordinal %d", f, want)
	}
	g, err := substFormula(f, map[string]*LinExpr{"x": floatApp("$fdiv", lit(1), lit(0))})
	if err != nil {
		t.Fatal(err)
	}
	if v, known := formulaValue(g); !known || v {
		t.Fatalf("substituted %s, want false", g)
	}
}

// Obligations over Floats render in SMT-LIB's FloatingPoint theory; an
// installed solver decides them as the logic does.
func TestFloatSMTLIB(t *testing.T) {
	scope := formulaScope{canon: func(s string) string { return s }, float: func(s string) bool { return s == "x" || s == "y" }}
	text := func(src string) string {
		t.Helper()
		module := "module m where\n  theorem t : " + src + " := by { omega }\n"
		file, err := syntax.Parse([]byte(module), hash.Bytes([]byte(module)))
		if err != nil {
			t.Fatal(err)
		}
		f, err := lowerFormula(file.Decls[0].Result.Pred, scope)
		if err != nil {
			t.Fatal(err)
		}
		out, err := canonText(f)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	name := solver.Available("z3", "cvc5")
	for _, c := range []struct {
		goal, hyp string
		valid     bool
	}{
		{"x + 0.2 > 0.3", "x = 0.1", true},
		{"x + 0.0 = x", "x = x", true},
		{"x + 0.0 = x", "", false},
		{"(x + y) - y = x", "x = x ∧ y = y", false},
		{"x ≤ y ∨ y < x", "x = x ∧ y = y", true},
		{"x ≤ y ∨ y < x", "", false},
		{"-x < 0.0", "0.0 < x", true},
		{"x * 0.0 = 0.0", "0.0 ≤ x ∧ x ≤ 1.0", true},
		{"x - x = 0.0", "x = x", false},
	} {
		var hyps []string
		if c.hyp != "" {
			hyps = []string{text(c.hyp)}
		}
		script, err := SMTLIB(text(c.goal), hyps)
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range []string{"(declare-fun " + smtSymbol("x") + " () (_ BitVec 64))", "((_ to_fp 11 53) " + smtSymbol("x") + ")", "fp.isNaN"} {
			if !strings.Contains(script, want) {
				t.Fatalf("%s ⊢ %s: script lacks %s:\n%s", c.hyp, c.goal, want, script)
			}
		}
		if strings.Contains(c.goal, "+") && !strings.Contains(script, "(fp.add RNE ") {
			t.Fatalf("%s: script lacks fp.add:\n%s", c.goal, script)
		}
		if name == "" {
			continue
		}
		a, err := solver.Decide(name, script, false)
		if err != nil {
			t.Fatalf("%s ⊢ %s: %v", c.hyp, c.goal, err)
		}
		if want := map[bool]string{true: "unsat", false: "sat"}[c.valid]; a.Status != want {
			t.Fatalf("%s: %s ⊢ %s is %s, want %s:\n%s", name, c.hyp, c.goal, a.Status, want, script)
		}
	}
}
