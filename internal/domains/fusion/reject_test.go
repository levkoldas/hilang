package fusion

import (
	"errors"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// rejects runs a transform on src and requires a fusion diagnostic at the
// source text want (a prefix when it ends in …).
func rejects[T any](t *testing.T, src string, run func(*domains.View) (*core.ModuleData, []T, error), want string) {
	t.Helper()
	_, _, err := run(view(t, src))
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != DiagCode {
		t.Fatalf("%v, want a %s diagnostic", err, DiagCode)
	}
	got := src[d.Span.Lo:d.Span.Hi]
	if prefix, ok := strings.CutSuffix(want, "…"); ok && strings.HasPrefix(got, prefix) {
		return
	}
	if got != want {
		t.Fatalf("rejected at %q, want %q (%v)", got, want, err)
	}
}

func TestADLowerRejections(t *testing.T) {
	// Truncation has no derivative: rejected at the conversion to Int.
	rejects(t, `module example::r where
  @[grad]
  total fn step (x : Float) : Float = x * float_of_int (int_of_float x)
`, Differentiate, "int_of_float x")
	// jvp names a function ad-lower does not differentiate.
	rejects(t, `module example::r where
  @[open] import std::ad

  @[grad]
  total fn sq (x : Float) : Float = x * x

  total fn cube (x : Float) : Float = x * x * x

  total fn main (n : Int) : Int = int_of_float (perform jvp(cube, 2.0, 1.0))
`, Differentiate, "perform jvp(cube, 2.0, 1.0)")
	// A recursive derivative would need its function's termination
	// measure. The functions are partial: a total pair over Float alone
	// has no measure, so the kernel rejects it before ad-lower runs.
	rejects(t, `module example::r where
  @[grad]
  partial fn even (x : Float) : Float = odd x * 2.0

  @[grad]
  partial fn odd (x : Float) : Float = even x
`, Differentiate, "@[grad]\n  partial fn even…")
}

func TestSFILowerRejections(t *testing.T) {
	// The sandbox would reach the unguarded read through peek.
	rejects(t, `module example::r where
  total fn peek (a : Array Int) (i : Int) : Int = array_get a i

  @[sfi]
  total fn plugin (a : Array Int) (k : Int) : Int = peek a (k + 1)
`, Sandbox, "peek")
}

func TestIncrNameRejections(t *testing.T) {
	// A Bool does not name a call.
	rejects(t, `module example::r where
  @[incr]
  total fn pick (b : Bool) (n : Int) : Int = if b then n else 0
`, Memoize, "@[incr]\n  total fn pick…")
	// Reusing a result would skip the output.
	rejects(t, `module example::r where
  @[incr]
  total fn noisy (n : Int) : Int = let u = println n in n
`, Memoize, "@[incr]\n  total fn noisy…")
}
