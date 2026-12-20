package core

import (
	"errors"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

const sigmaSource = `module t::sigma where
  data Vect (n : Nat) (a : Type) where
    Nil : Vect 0 a
    Cons : a -> Vect n a -> Vect (n+1) a

  total fn upto (k : Int) : (0 n : Nat) ** Vect n Int
    decreases k
    = if k ≤ 0 then (0, Nil)
      else match upto (k - 1) with
        | (m, v) => (m + 1, Cons k v)

  total fn counted (k : Int) : (n : Nat) ** Vect n Int
    decreases k
    = if k ≤ 0 then (0, Nil)
      else match counted (k - 1) with
        | (m, v) => (m + 1, Cons k v)
`

// A tuple checked against a Σ type is the dependent pair constructor: the
// second component is checked at the body with the first for the binder,
// and a pattern gives the second variable that type.
func TestDependentPairsCheck(t *testing.T) {
	md := checkedModule(t, sigmaSource)
	ty := declNamed(md, "upto").Result
	if ty == nil || ty.Kind != KSigma {
		t.Fatalf("upto's result is %v, not a Σ type", ty)
	}
	if _, err := elaborateAndCheck(strings.Replace(sigmaSource, "(m + 1, Cons k v)", "(m + 2, Cons k v)", 1)); err == nil {
		t.Fatal("a pair whose vector length differs from its witness was accepted")
	}
}

// An erased witness has no run-time value: it is used in types only, and
// monomorphization represents the pair as its second component.
func TestErasedWitness(t *testing.T) {
	for _, body := range []string{"p.1", "match p with\n    | (n, v) => n"} {
		src := sigmaSource + "\n  fn len (p : (0 n : Nat) ** Vect n Int) : Int = " + body + "\n"
		if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "erased") {
			t.Fatalf("%s: run-time use of an erased witness: %v", body, err)
		}
	}
	mono, err := Monomorphize(checkedModule(t, sigmaSource))
	if err != nil {
		t.Fatal(err)
	}
	upto, counted := declNamed(mono, "upto"), declNamed(mono, "counted")
	if upto.Result.Kind == KSigma || !hasKind(counted.Body, KProd) || hasKind(upto.Body, KProd) {
		t.Fatalf("erased witness kept: upto : %v = %v", upto.Result, upto.Body)
	}
	if counted.Result.Kind != KSigma {
		t.Fatalf("run-time witness dropped: counted : %v", counted.Result)
	}
}

// Tuples are right-nested pairs, so a triple matches `(a, (b, c))`, and
// the refinement of a dependent second component is known in the arm.
func TestTuplesArePairs(t *testing.T) {
	src := `module t::pairs where
  fn nested (t : Int ** Int ** Int) : Int = match t with
    | (a, (b, c)) => a + b + c
  fn flat : Int = nested (1, 2, 3)
  fn third (t : Int ** Int ** Int) : Int = t.2.2
  fn gap (p : (n : Int) ** {v : Int | v > n}) : {r : Int | r ≥ 1} = match p with
    | (n, b) => b - n
`
	if _, err := elaborateAndCheck(src); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		"  fn h : Int ** Bool = (1, 2)\n",
		"  fn h (p : Int ** Int) : Int = p.3\n",
		"  fn h (p : Int ** Int) : Int = match p with\n    | (a, b, c) => a\n",
	} {
		if _, err := elaborateAndCheck("module t::bad where\n" + bad); err == nil {
			t.Fatalf("accepted:\n%s", bad)
		}
	}
}

// A lexicographic metric is a tuple: nested pairs compared component by
// component.
func TestLexicographicMetricTriple(t *testing.T) {
	src := `module t::lex where
  total fn lex (a : Nat) (b : Nat) (c : Nat) : Int
    decreases (a, b, c)
    = if c > 0 then lex a b (c - 1)
      else if b > 0 then lex a (b - 1) 5
      else if a > 0 then lex (a - 1) 5 5
      else 0
`
	if _, err := elaborateAndCheck(src); err != nil {
		t.Fatal(err)
	}
}

// A constructor's index is an erased pattern variable, so passing it on
// where a relevant (ω) implicit binder expects a run-time value is a
// usage error the elaborator reports at the call that inserted it, while
// an implicit binder without a multiplicity, used in types only, is
// erased like an auto-bound index and the same recursion is admitted.
func TestErasedIndexToRelevantImplicit(t *testing.T) {
	const vect = "module t::v where\n  data Vect (n : Nat) (a : Type) where\n    Nil : Vect 0 a\n    Cons : a -> Vect n a -> Vect (n+1) a\n"
	body := "\n    = match v with\n      | Nil => 0\n      | Cons x rest => x + vsum rest\n"
	bad := vect + "  total fn vsum {ω n : Nat} (v : Vect n Int) : Int" + body
	_, err := Elaborate([]byte(bad), hash.Bytes([]byte(bad)))
	if err == nil || !strings.Contains(err.Error(), "erased variable") {
		t.Fatalf("erased index passed to a relevant implicit: %v", err)
	}
	if line := diagnosticLine(t, bad, err); line != 8 {
		t.Fatalf("reported at line %d, not at the recursive call on line 8: %v", line, err)
	}
	for _, head := range []string{"  total fn vsum {n : Nat} (v : Vect n Int) : Int", "  total fn vsum (v : Vect n Int) : Int"} {
		md := checkedModule(t, vect+head+body)
		if n := declNamed(md, "vsum").Params[0]; n.Mult != ir.Erased {
			t.Fatalf("%s: the index binder has multiplicity %v, not 0", head, n.Mult)
		}
	}
}

// An implicit binder written without a multiplicity is erased unless the
// body uses it at run time, then unrestricted; a written multiplicity
// stands. The inference sees later declarations: a caller elaborated
// before the callee is checked against the callee's final signature.
func TestImplicitBinderMultiplicity(t *testing.T) {
	src := `module t::m where
  fn idn {n : Nat} (x : Int) : Nat = n
  fn skip {n : Nat} (x : Int) : Int = x
  fn lin {1 n : Nat} (x : Int) : Nat = n
  fn keep {ω n : Nat} (x : Int) : Int = x
  fn loop {n : Nat} (x : Int) : Int = if x ≤ 0 then 0 else loop @n (x - 1)
`
	md := checkedModule(t, src)
	for name, want := range map[string]ir.Mult{"idn": ir.Unrestricted, "skip": ir.Erased, "lin": ir.Linear, "keep": ir.Unrestricted, "loop": ir.Erased} {
		if got := declNamed(md, name).Params[0].Mult; got != want {
			t.Errorf("%s: n has multiplicity %v, want %v", name, got, want)
		}
	}
	bad := "module t::m where\n  fn bad {0 n : Nat} (x : Int) : Nat = n\n"
	_, err := Elaborate([]byte(bad), hash.Bytes([]byte(bad)))
	if err == nil || !strings.Contains(err.Error(), "erased variable n used at runtime") {
		t.Fatalf("{0 n : Nat} used at run time: %v", err)
	}
	if line := diagnosticLine(t, bad, err); line != 2 {
		t.Fatalf("reported at line %d, not 2: %v", line, err)
	}
	forward := `module t::f where
  data Vect (n : Nat) (a : Type) where
    Nil : Vect 0 a
    Cons : a -> Vect n a -> Vect (n+1) a
  fn caller (v : Vect n Int) : Nat = size v
  fn size {m : Nat} (v : Vect m Int) : Nat = m
`
	_, err = Elaborate([]byte(forward), hash.Bytes([]byte(forward)))
	if err == nil || !strings.Contains(err.Error(), "erased variable n used at runtime") {
		t.Fatalf("erased index passed to a later function's relevant implicit: %v", err)
	}
	if line := diagnosticLine(t, forward, err); line != 5 {
		t.Fatalf("reported at line %d, not at the call on line 5: %v", line, err)
	}
}

// diagnosticLine is the 1-based source line of err's kernel diagnostic.
func diagnosticLine(t *testing.T, src string, err error) int {
	t.Helper()
	var d Diagnostic
	if !errors.As(err, &d) || d.Span == (ir.Span{}) {
		t.Fatalf("no located diagnostic in %v", err)
	}
	return 1 + strings.Count(src[:d.Span.Lo], "\n")
}
