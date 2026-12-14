package compiler

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"
)

func randomArithmetic(rng *rand.Rand, depth int) string {
	if depth == 0 {
		if rng.Intn(4) == 0 {
			return "n"
		}
		return fmt.Sprintf("%d", rng.Intn(10))
	}
	left := randomArithmetic(rng, depth-1)
	right := randomArithmetic(rng, depth-1)
	switch rng.Intn(4) {
	case 0:
		return fmt.Sprintf("(%s + %s)", left, right)
	case 1:
		return fmt.Sprintf("(%s - %s)", left, right)
	case 2:
		return fmt.Sprintf("(%s * %s)", left, right)
	default:
		return fmt.Sprintf("(%s / %d)", left, 1+rng.Intn(9))
	}
}

// TestArithmeticDifferentialFuzz runs random arithmetic natively and under
// the reference interpreter, which must agree.
func TestArithmeticDifferentialFuzz(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	rng := rand.New(rand.NewSource(1))
	for i := range 8 {
		expr := randomArithmetic(rng, 3)
		src := []byte(fmt.Sprintf("module example::fuzz where\n\n  total fn run (n : Int) : Int\n    = %s\n", expr))
		native := runBackendExit(t, src, "custom", "5")
		res, rep, err := Interpret(src, Options{Target: "x86_64-unknown-linux-gnu", Solver: "z3"}, []uint64{5}, 1<<20, nil)
		if err != nil {
			t.Fatalf("case %d %s: interpreter: %v (%v)", i, expr, err, rep.Diagnostics)
		}
		if res.Trapped || uint64(native) != res.Exit&0xff {
			t.Fatalf("case %d expr=%s native=%d interpreter=%+v", i, expr, native, res)
		}
	}
}
