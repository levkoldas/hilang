package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func TestCompileConstantExpressionRunsWithSourceSemantics(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	cases := []struct {
		file string
		want int
	}{
		{"answer.hi", 12},
		{"let.hi", 12},
		{"choose.hi", 10},
		{"counter.hi", 6},
		{"throwing.hi", 9},
		{"protocol.hi", 10},
		{"handler.hi", 7},
		{"resume.hi", 16},
		{"multishot.hi", 21},
		{"multisite.hi", 23},
		{"multishot_three_sites.hi", 60},
	}
	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile("../../testdata/" + tc.file)
			if err != nil {
				t.Fatal(err)
			}
			out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
			if err != nil {
				t.Fatalf("compile failed: %v (%v)", err, rep.Diagnostics)
			}
			path := filepath.Join(t.TempDir(), "prog")
			writeExecutable(t, path, out)
			err = exec.Command(path).Run()
			ee, ok := err.(*exec.ExitError)
			if !ok {
				t.Fatalf("expected exit error, got %v", err)
			}
			if ee.ExitCode() != tc.want {
				t.Fatalf("expected exit %d, got %d", tc.want, ee.ExitCode())
			}
		})
	}
}

func TestParameterizedProgramReadsArgv(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	cases := []struct {
		file string
		arg  string
		want int
	}{
		{"fact.hi", "23", 23},
		// Tensor e-graph: T(Tb·Ta) = a·b, element (0, 0) is 5·n.
		{"matrix.hi", "7", 35},
		{"matrix_point.hi", "7", 7},
		// Vectorized elementwise sum and dot-product kernels (lane multiply).
		{"matrix_kernels.hi", "7", 28},
		{"increment.hi", "7", 8},
		{"factorial.hi", "5", 120},
		{"runtime_handler.hi", "5", 16},
		{"multishot_capture.hi", "5", 21},
		{"twoarg.hi", "5", 12},
		{"threearg.hi", "5", 21},
		{"match.hi", "0", 10},
		{"match.hi", "1", 20},
		{"match.hi", "5", 35},
		{"tuple.hi", "5", 11},
		{"ownership.hi", "5", 6},
		{"multishot_dispatch.hi", "5", 11},
		{"multishot_dispatch.hi", "0", 3},
		{"lambda.hi", "5", 10},
		{"effects.hi", "5", 6},
		{"signed.hi", "5", 2},
		{"refine.hi", "5", 5},
		{"branch_clobber.hi", "5", 72},
		{"operators.hi", "5", 7},
		{"bitwise.hi", "5", 12},
		{"logical.hi", "5", 5},
		{"logical.hi", "4", 4},
		{"logical.hi", "6", 1},
		{"logical_sym.hi", "5", 5},
		{"logical_sym.hi", "4", 4},
		{"unary.hi", "5", 7},
		{"unary.hi", "2", 5},
		{"not_ascii.hi", "5", 7},
		{"not_ascii.hi", "2", 2},
		{"call_capture.hi", "5", 104},
		{"multiops.hi", "5", 11},
		{"multiops.hi", "4", 9},
		{"multi_multishot.hi", "5", 31},
		{"multi_multishot.hi", "4", 47},
		{"pow.hi", "5", 33},
		{"powvar.hi", "5", 32},
		{"powvar.hi", "0", 1},
	}
	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile("../../testdata/" + tc.file)
			if err != nil {
				t.Fatal(err)
			}
			out, _, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "prog")
			writeExecutable(t, path, out)
			err = exec.Command(path, strings.Fields(tc.arg)...).Run()
			ee, ok := err.(*exec.ExitError)
			if !ok {
				t.Fatalf("expected exit error, got %v", err)
			}
			if ee.ExitCode() != tc.want {
				t.Fatalf("expected argv exit %d, got %d", tc.want, ee.ExitCode())
			}
		})
	}
}

func TestCompileExecutionAtOptimizationLevels(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	cases := []struct {
		file string
		arg  string
		want int
	}{
		{"fact.hi", "23", 23},
		{"factorial.hi", "5", 120},
		{"counter.hi", "", 6},
	}
	for _, opt := range []int{0, 2, 4} {
		for _, tc := range cases {
			t.Run(filepath.Base(tc.file)+"/opt"+strconv.Itoa(opt), func(t *testing.T) {
				t.Parallel()
				src, err := os.ReadFile("../../testdata/" + tc.file)
				if err != nil {
					t.Fatal(err)
				}
				out, _, err := Compile(src, Options{
					Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3",
					Opt: opt, OptSet: true,
				})
				if err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(t.TempDir(), "prog")
				writeExecutable(t, path, out)
				args := []string{}
				if tc.arg != "" {
					args = append(args, tc.arg)
				}
				err = exec.Command(path, args...).Run()
				ee, ok := err.(*exec.ExitError)
				if !ok {
					t.Fatalf("expected exit error, got %v", err)
				}
				if ee.ExitCode() != tc.want {
					t.Fatalf("expected exit %d, got %d", tc.want, ee.ExitCode())
				}
			})
		}
	}
}

func runBackendExit(t *testing.T, src []byte, backend string, args ...string) int {
	t.Helper()
	out, rep, err := Compile(src, Options{
		Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", Backend: backend,
	})
	if err != nil {
		t.Fatalf("%s backend compile failed: %v (%v)", backend, err, rep.Diagnostics)
	}
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, out)
	err = exec.Command(path, args...).Run()
	if err == nil {
		return 0
	}
	ee, ok := err.(*exec.ExitError)
	if !ok {
		t.Fatalf("%s backend expected exit error, got %v", backend, err)
	}
	return ee.ExitCode()
}

func TestBackendSelectorChangesLoweringStrategy(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/answer.hi")
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"}
	opts.Backend = "custom"
	custom, _, err := Compile(src, opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.Backend = "llvm"
	llvm, _, err := Compile(src, opts)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(custom, llvm) {
		t.Fatal("backend selector did not change lowering strategy")
	}
}
