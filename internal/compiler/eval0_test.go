package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/core"
)

func eval0Lit(v uint64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "nat", Value: v}
}

// eval0Expected is the Go constant folder's value of an eval0 query.
func eval0Expected(kind, packed uint64) (uint64, bool) {
	a, b := packed/100, packed%100
	switch kind {
	case 1:
		return packed, true
	case 2:
		return backend.EvalPrimitive("+", a, b)
	case 3:
		return backend.EvalPrimitive("-", a, b)
	case 4:
		return backend.EvalPrimitive("*", a, b)
	case 5:
		cond := &core.Term{Kind: core.KPrim, Name: "≡", Args: []*core.Term{eval0Lit(a), eval0Lit(0)}}
		term := &core.Term{Kind: core.KIf, Args: []*core.Term{cond, eval0Lit(b), eval0Lit(0)}}
		return evalCoreConst(term, &evalCtx{}, 0)
	default:
		return 0, true
	}
}

func compileEval0(t *testing.T, src []byte) []byte {
	t.Helper()
	out, report, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("compile failed: %v (%v)", err, report.Diagnostics)
	}
	return out
}

// testdata/bootstrap/eval0.hi is a constant evaluator written in HILANG
// (compiled by the Go toolchain: no part of the compiler is self-hosted);
// its executable agrees with the Go constant folder.
func TestEval0AgreesWithGoConstantFolder(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	src, err := os.ReadFile("../../testdata/bootstrap/eval0.hi")
	if err != nil {
		t.Fatal(err)
	}
	binary := compileEval0(t, src)
	path := filepath.Join(t.TempDir(), "eval0")
	writeExecutable(t, path, binary)
	cases := [][2]uint64{{1, 42}, {2, 705}, {3, 705}, {4, 705}, {5, 9}, {5, 709}, {9, 705}}
	for _, tc := range cases {
		t.Run(strconv.FormatUint(tc[0], 10)+"_"+strconv.FormatUint(tc[1], 10), func(t *testing.T) {
			want, ok := eval0Expected(tc[0], tc[1])
			if !ok {
				t.Fatal("Go oracle rejected case")
			}
			err := exec.Command(path, strconv.FormatUint(tc[0], 10), strconv.FormatUint(tc[1], 10)).Run()
			got := uint64(0)
			if err != nil {
				ee, ok := err.(*exec.ExitError)
				if !ok {
					t.Fatalf("expected exit error, got %v", err)
				}
				got = uint64(ee.ExitCode())
			}
			if got != want {
				t.Fatalf("HI0 evaluator exit = %d, want %d", got, want)
			}
		})
	}
}

func TestEval0ArtifactReproducible(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/bootstrap/eval0.hi")
	if err != nil {
		t.Fatal(err)
	}
	first := compileEval0(t, src)
	second := compileEval0(t, src)
	if !bytes.Equal(first, second) {
		t.Fatal("HI0 evaluator artifact changed across identical compiles")
	}
}
