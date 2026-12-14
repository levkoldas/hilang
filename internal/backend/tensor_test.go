package backend

import (
	"os"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func buildFile(t *testing.T, path string) (*Module, core.ModuleData) {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	return mod, md
}

// T(Tb·Ta) is extracted as a·b: no transpose is materialized, and the
// result is 5·n at (0, 0).
func TestTensorRewrites(t *testing.T) {
	m, md := buildFile(t, "../../testdata/matrix.hi")
	for _, n := range []uint64{0, 1, 7, 1 << 40} {
		got, err := newInterpreter(m, []uint64{n}).run()
		if err != nil || got != 5*n {
			t.Fatalf("main %d = %d, %v; want %d", n, got, err, 5*n)
		}
	}
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	if rep.TensorRewrites < 1 || rep.TensorFusions < 2 {
		t.Fatalf("tensor rewrites %d, fusions %d", rep.TensorRewrites, rep.TensorFusions)
	}
	verifyClaims(t, &rep)
}

func TestTensorShapeTrap(t *testing.T) {
	m, _ := buildFile(t, "../../testdata/matrix_shape.hi")
	in := newInterpreter(m, []uint64{0})
	o, err := in.callOutcome(&m.Functions[0], []uint64{0})
	if err != nil || o.kind != outExited || o.value != trapExitCode {
		t.Fatalf("outcome %+v, %v", o, err)
	}
}

// matrix_get of a product evaluates one dot product: the let-bound product
// is fused into its use, and no 64×64 result is materialized beyond the
// two matrices the program itself builds.
func TestTensorPointEvaluation(t *testing.T) {
	m, _ := buildFile(t, "../../testdata/matrix_point.hi")
	for _, n := range []uint64{0, 1, 7, 1 << 40} {
		got, err := newInterpreter(m, []uint64{n}).run()
		if err != nil || got != n {
			t.Fatalf("main %d = %d, %v; want %d", n, got, err, n)
		}
	}
	var rep Report
	if err := Optimize(m, 2, &rep, testEngine(t)); err != nil {
		t.Fatal(err)
	}
	blocks := 0
	for fi := range m.Functions {
		for _, b := range m.Functions[fi].Blocks {
			for _, in := range b.Insts {
				if in.Op == OpAlloc && in.A == immediate(64*64+2) {
					blocks++
				}
			}
		}
	}
	if blocks != 2 {
		t.Fatalf("%d 64×64 matrices allocated, want 2 (matrix_new, matrix_set)\n%s", blocks, dump(m))
	}
	if got, err := newInterpreter(m, []uint64{9}).run(); err != nil || got != 9 {
		t.Fatalf("optimized main 9 = %d, %v", got, err)
	}
}

// tensorKernelSource materializes a 64×64 sum and a 64×64 product in
// helpers, so neither is evaluated at a single point.
const tensorKernelSource = `module example::kernels where
  total fn sum2 (a : Matrix, b : Matrix) : Matrix
    = matrix_add a b

  total fn prod2 (a : Matrix, b : Matrix) : Matrix
    = matrix_mul a b

  total fn main (n : Int) : Int
    = let a = matrix_set (matrix_new 64 64) 1 2 n in
      let b = matrix_set (matrix_new 64 64) 2 1 3 in
      matrix_get (sum2 a b) 1 2 + matrix_get (prod2 a b) 1 1
`

func tensorKernels(t *testing.T) core.ModuleData {
	t.Helper()
	src := []byte(tensorKernelSource)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

// Elementwise sums become OpVector maps and products dot-product
// reductions over `mul x y` where the target has a 64-bit lane multiply.
func TestTensorKernelsVectorize(t *testing.T) {
	md := tensorKernels(t)
	ref, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	// a[1][2] + b[1][2] = n; (a·b)[1][1] = a[1][2]·b[2][1] = 3n.
	if got, err := newInterpreter(ref, []uint64{5}).run(); err != nil || got != 20 {
		t.Fatalf("main 5 = %d, %v; want 20", got, err)
	}
	for _, c := range []struct {
		target Target
		cpu    Features
	}{{X86_64, archFeatures(X86_64)}, {WASM32, 0}, {AArch64, archFeatures(AArch64)}} {
		m, err := Build(md, c.target, c.cpu, nil)
		if err != nil {
			t.Fatal(err)
		}
		var rep Report
		if err := Optimize(m, 2, &rep, testEngine(t)); err != nil {
			t.Fatal(err)
		}
		var maps, dots int
		for fi := range m.Functions {
			for _, b := range m.Functions[fi].Blocks {
				for _, in := range b.Insts {
					switch {
					case in.Op != OpVector:
					case in.Target == "reduce-add:mul x y":
						dots++
					case strings.HasPrefix(in.Target, "map:add"):
						maps++
					}
				}
			}
		}
		if rep.LoopsVectorized < 1 || maps < 1 || dots < 1 {
			t.Fatalf("%s: %d loops vectorized, %d elementwise maps, %d dot products\n%s", c.target, rep.LoopsVectorized, maps, dots, dump(m))
		}
		if got, err := newInterpreter(m, []uint64{5}).run(); err != nil || got != 20 {
			t.Fatalf("%s: optimized main 5 = %d, %v", c.target, got, err)
		}
	}
}
