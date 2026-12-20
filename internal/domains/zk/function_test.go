package zk

import (
	"errors"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
)

func view(t *testing.T, src string) *domains.View {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	return domains.Load(&md)
}

// An ordinary total function compiles to a circuit whose witness is the
// function's evaluation; a shared value gets one variable.
func TestFunctionCircuit(t *testing.T) {
	cs, err := Functions(view(t, `module example::zkfn where
  @[zk]
  total fn cube (x : Int) : Int
    = let s = x * x in s * x + s + 5

  total fn helper (x : Int) : Int = x
`))
	if err != nil {
		t.Fatal(err)
	}
	if len(cs) != 1 || cs[0].Name != "cube" || len(cs[0].Private) != 1 || cs[0].Private[0] != "x" {
		t.Fatalf("circuits %+v", cs)
	}
	c := cs[0]
	if len(c.Assigns) != 2 || c.Assigns[1].Target != Output {
		t.Fatalf("assignments %v (want the shared x*x and the output)", c.Assigns)
	}
	r, z, err := c.CompileChecked()
	if err != nil {
		t.Fatal(err)
	}
	// x = 3 (the witness sample): 27 + 9 + 5.
	if got := z[r.Index[Output]]; got != 41 {
		t.Fatalf("out = %d", got)
	}
	// A circuit that computes another polynomial (s·x + s + 6) is caught
	// at the random field points, not only at small samples.
	bad := *c
	bad.Assigns = append([]Assign(nil), c.Assigns...)
	bad.Assigns[1].Expr = bin('+', bin('+', bin('*', vr(c.Assigns[0].Target), vr("x")), vr(c.Assigns[0].Target)), num(6))
	if _, _, err := bad.CompileChecked(); err == nil || !strings.Contains(err.Error(), "the function's graph") {
		t.Fatalf("a miscompiled circuit: %v", err)
	}
}

func TestFunctionCircuitRejectsAtSpan(t *testing.T) {
	src := `module example::zkbad where
  @[zk]
  total fn half (x : Int) : Int = x / 2
`
	_, err := Functions(view(t, src))
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != DiagCode || src[d.Span.Lo:d.Span.Hi] != "x / 2" {
		t.Fatalf("%v", err)
	}
}

// A function over std::field compiles each field operation to one
// circuit operation, and the circuit agrees with the function's own
// evaluation of the library's modular arithmetic, past 2^61.
func TestFieldFunctionCircuit(t *testing.T) {
	cs, err := Functions(view(t, `module example::zkfield where
  import std::field

  @[zk]
  total fn horner (x : Int) : Int
    = std::field::add (std::field::mul (std::field::mul x x) 1152921504606846976) (std::field::sub x 7)
`))
	if err != nil {
		t.Fatal(err)
	}
	r, _, err := cs[0].CompileChecked()
	if err != nil {
		t.Fatal(err)
	}
	// x·x and (x·x)·2^60 (a constant scaling stays linear), then the output.
	if len(r.Cons) != 2 {
		t.Fatalf("constraints %d", len(r.Cons))
	}
}

// The step of a recurrence folds into one relaxed instance: Fibonacci
// from (0, 1), ten steps, ends in (55, 89).
func TestIVCOfRecurrence(t *testing.T) {
	cs, err := IVCs(view(t, `module example::fib where
  @[ivc(10, 0, 1)]
  total fn fib (a : Int) (b : Int) : Int = a + b
`))
	if err != nil {
		t.Fatal(err)
	}
	res, err := cs[0].IVC()
	if err != nil {
		t.Fatal(err)
	}
	if res.Final[0] != 55 || res.Final[1] != 89 {
		t.Fatalf("final %v", res.Final)
	}
	if err := res.R1CS.Satisfied(res.Folded.Z, res.Folded.U, res.Folded.E); err != nil {
		t.Fatal(err)
	}
}
