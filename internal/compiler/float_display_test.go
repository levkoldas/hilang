package compiler

import (
	"math"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// floatSpecials are the bit patterns TestDisplayFloat prints before the
// generated values: signed zeros, infinities, NaNs, the extremes of each
// binade class, the three smallest subnormals (the first two lie below
// Schubfach's C_tiny), and the edges of the positional range.
var floatSpecials = []float64{
	0, math.Copysign(0, -1), math.Inf(1), math.Inf(-1), math.NaN(),
	math.Float64frombits(1), math.Float64frombits(2), math.Float64frombits(3),
	math.Float64frombits(1<<52 - 1), 0x1p-1022, math.MaxFloat64, -math.MaxFloat64,
	1, -1, 0.1, 0.2, 0.3, 1.5, 2, 1e21, 1e22, 1e23, 123456, 1234567, 999999, 1e6,
	0.0001, 0.00001, 0.000123, 1.0 / 3, 2.0 / 3, math.Pi, math.E, 9007199254740991,
	9007199254740992, 9007199254740993, 5e-324, 1.7976931348623157e308, 4.35, 0.3e-300,
}

// floatProgram prints floatSpecials, then the values of n hashed indices
// (a multiply-xorshift mix; the index range is split in halves, so
// the recursion is log n deep on targets without tail calls; n ≤ 2¹⁸): raw bit patterns, subnormals of both signs, powers of two (whose
// rounding interval is asymmetric), integers below 2⁵³, and short
// fractions in the positional range.
func floatProgram() []byte {
	var b strings.Builder
	b.WriteString(`module example::floats where
  fn mix (i : Int) : Int =
    let a = (i +% 1) *% 6364136223846793005 in
    let b = (a ^ (a >> 29)) *% 1442695040888963407 in
    b ^ (b >> 32)

  fn pick (x : Int) (i : Int) : Float = match i % 5 with
    | 0 => float_from_bits x
    | 1 => float_from_bits ((x & 0xFFFFFFFFFFFFF) | (x & (1 << 63)))
    | 2 => float_from_bits (x & (0 - 4503599627370496))
    | 3 => float_of_int (x >> 11)
    | _ => float_of_int (x >> 44) / 1024.0

  // Indices lo ≤ i < min(lo + 2^k, n).
  fn block (lo : Int) (k : Nat) (n : Int) : () ! {Io}
    decreases k
    = if lo ≥ n then ()
      else if k = 0 then println (pick (mix lo) lo)
      else let u = block lo (k - 1) n in block (lo + (1 << (k - 1))) (k - 1) n

  fn main (n : Int) : () ! {Io} =
`)
	for _, x := range floatSpecials {
		bits := math.Float64bits(x)
		b.WriteString("    let u = println (float_from_bits ")
		if int64(bits) < 0 {
			b.WriteString("(" + strconv.FormatInt(int64(bits&^(1<<63)), 10) + " | (1 << 63))")
		} else {
			b.WriteString(strconv.FormatInt(int64(bits), 10))
		}
		b.WriteString(") in\n")
	}
	b.WriteString("    block 0 18 n\n")
	return []byte(b.String())
}

// floatExpected is what floatProgram prints for n generated values, by
// Go's shortest formatting.
func floatExpected(n int) string {
	var b strings.Builder
	line := func(x float64) {
		b.WriteString(strconv.FormatFloat(x, 'g', -1, 64))
		b.WriteByte('\n')
	}
	for _, x := range floatSpecials {
		line(x)
	}
	for i := range n {
		a := int64(i+1) * 6364136223846793005
		h := (a ^ a>>29) * 1442695040888963407
		s := h ^ h>>32
		x := uint64(s)
		switch i % 5 {
		case 0:
			line(math.Float64frombits(x))
		case 1:
			line(math.Float64frombits(x & (1<<52 - 1 | 1<<63)))
		case 2:
			line(math.Float64frombits(x &^ (1<<52 - 1)))
		case 3:
			line(float64(s >> 11))
		default:
			line(float64(s>>44) / 1024)
		}
	}
	return b.String()
}

// Display Float writes the shortest decimal that reads back as the same
// binary64 (std::float, Schubfach), formatted like Go's
// strconv.FormatFloat(x, 'g', -1, 64), on every target this machine runs.
// The high products are one instruction on the native targets and four
// 32-bit products on Wasm.
func TestDisplayFloat(t *testing.T) {
	t.Parallel()
	src := floatProgram()
	for _, target := range entryTargets {
		t.Run(target.triple, func(t *testing.T) {
			t.Parallel()
			runner := entryRunner(t, target.triple)
			if runner == nil {
				t.Skipf("%s programs do not run on this machine", target.triple)
			}
			n := 200000
			if len(runner) > 0 {
				n = 20000 // emulated
			}
			out, rep, err := Compile(src, Options{Target: target.triple, TargetCPU: target.cpu, Emit: "elf", Solver: "z3", SourcePath: "floats.hi"})
			if err != nil {
				t.Fatalf("%v (%v)", err, rep.Diagnostics)
			}
			path := filepath.Join(t.TempDir(), "prog")
			writeExecutable(t, path, out)
			cmd := exec.Command(path, strconv.Itoa(n))
			if len(runner) > 0 {
				cmd = exec.Command(runner[0], append(runner[1:], path, strconv.Itoa(n))...)
			}
			var stderr strings.Builder
			cmd.Stderr = &stderr
			got, err := cmd.Output()
			if err != nil {
				t.Fatalf("run: %v: %s", err, stderr.String())
			}
			want := strings.Split(floatExpected(n), "\n")
			lines := strings.Split(string(got), "\n")
			if len(lines) != len(want) {
				t.Fatalf("%d lines, want %d", len(lines), len(want))
			}
			for i := range want {
				if lines[i] != want[i] {
					t.Fatalf("line %d: %q, want %q", i+1, lines[i], want[i])
				}
			}
		})
	}
}
