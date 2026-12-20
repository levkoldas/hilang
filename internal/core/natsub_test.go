package core

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"hilang/internal/hash"
)

// A negative literal is written 0 - k, a subtraction of Nat operands
// whose type elaboration decides. Deciding a constant one by certifying
// it under a long path condition searched the conditions for a
// contradiction, for hours on the compiler's high-product test; a
// constant difference is decided by its value.
func TestConstantNatSubtractionsUnderLongPathConditions(t *testing.T) {
	t.Parallel()
	var src strings.Builder
	src.WriteString("module example::negatives where\n  fn row (z : Int) : () ! {Io} =\n")
	for i := range 120 {
		fmt.Fprintf(&src, "    let u%d = println (mulhi ((0 - %d) +%% z) (%d +%% z)) in\n", i, i+1, 1<<32+i)
	}
	src.WriteString("    ()\n")
	data := []byte(src.String())
	done := make(chan error, 1)
	go func() {
		_, err := Elaborate(data, hash.Bytes(data))
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Minute):
		t.Fatal("elaboration did not finish within 2 minutes")
	}
}
