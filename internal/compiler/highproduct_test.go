package compiler

import (
	"fmt"
	"math/bits"
	"strings"
	"testing"
)

// mulhi and umulhi are the high words of the signed and unsigned 128-bit
// products: one instruction on x86-64, AArch64 and RISC-V, four 32-bit
// products on Wasm. Operands cover signs, the extremes and carries out of
// the middle column.
func TestHighProducts(t *testing.T) {
	t.Parallel()
	operands := []int64{0, 1, -1, 2, -2, 3, 1 << 32, -(1 << 32), 1<<32 - 1, 1<<62 + 12345, -(1 << 62),
		1<<63 - 1, -1 << 63, 6364136223846793005, -7046029254386353131, 0x7fffffff_ffff0001, -0x1234567_89abcdef}
	literal := func(v int64) string {
		if v == -1<<63 {
			return "(1 << 63)"
		}
		if v < 0 {
			return fmt.Sprintf("(0 - %d)", -v)
		}
		return fmt.Sprint(v)
	}
	var src, want strings.Builder
	// Every operand is offset by the argument (0), so nothing folds at
	// compile time. One function per left operand keeps the lets shallow.
	src.WriteString("module example::highproducts where\n")
	for i, a := range operands {
		fmt.Fprintf(&src, "  fn row%d (z : Int) : () ! {Io} =\n", i)
		for _, b := range operands {
			x, y := literal(a), literal(b)
			fmt.Fprintf(&src, "    let u = println (mulhi (%s +%% z) (%s +%% z)) in\n    let v = println (umulhi (%s +%% z) (%s +%% z)) in\n", x, y, x, y)
			hi, _ := bits.Mul64(uint64(a), uint64(b))
			signed := hi
			if a < 0 {
				signed -= uint64(b)
			}
			if b < 0 {
				signed -= uint64(a)
			}
			fmt.Fprintf(&want, "%d\n%d\n", int64(signed), int64(hi))
		}
		src.WriteString("    ()\n")
	}
	src.WriteString("  fn main (z : Int) : () ! {Io} =\n")
	for i := range operands {
		fmt.Fprintf(&src, "    let u%d = row%d z in\n", i, i)
	}
	src.WriteString("    ()\n")
	runEntry(t, "highproducts.hi", []byte(src.String()), []entryRun{{args: []string{"0"}, stdout: want.String()}})
}
