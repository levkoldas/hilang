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

func selfhostLit(v uint64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "nat", Value: v}
}

func selfhostExpected(kind, packed uint64) (uint64, bool) {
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
		cond := &core.Term{Kind: core.KPrim, Name: "≡", Args: []*core.Term{selfhostLit(a), selfhostLit(0)}}
		term := &core.Term{Kind: core.KIf, Args: []*core.Term{cond, selfhostLit(b), selfhostLit(0)}}
		return evalCoreConst(term, &evalCtx{}, 0)
	default:
		return 0, true
	}
}

func compileSelfhostEval0(t *testing.T, src []byte) []byte {
	t.Helper()
	out, report, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("compile failed: %v (%v)", err, report.Diagnostics)
	}
	return out
}

func TestSelfHostedEval0MatchesGoConstantFolder(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	src, err := os.ReadFile("../../testdata/bootstrap/eval0.hi")
	if err != nil {
		t.Fatal(err)
	}
	binary := compileSelfhostEval0(t, src)
	path := filepath.Join(t.TempDir(), "eval0")
	writeExecutable(t, path, binary)
	cases := [][2]uint64{{1, 42}, {2, 705}, {3, 705}, {4, 705}, {5, 9}, {5, 709}, {9, 705}}
	for _, tc := range cases {
		t.Run(strconv.FormatUint(tc[0], 10)+"_"+strconv.FormatUint(tc[1], 10), func(t *testing.T) {
			want, ok := selfhostExpected(tc[0], tc[1])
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

func TestSelfHostedEval0ArtifactReproducible(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/bootstrap/eval0.hi")
	if err != nil {
		t.Fatal(err)
	}
	first := compileSelfhostEval0(t, src)
	second := compileSelfhostEval0(t, src)
	if !bytes.Equal(first, second) {
		t.Fatal("HI0 evaluator artifact changed across identical compiles")
	}
}
