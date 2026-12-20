package compiler

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// executionCase is a program with the exit code and output it must produce
// on every target that executes it, run in a directory holding files.
type executionCase struct {
	file   string
	want   int
	stdout string
	files  map[string]string
}

var executionCases = []executionCase{
	{"arrays.hi", 30, "", nil}, // Σ i² for i < 5, through copying updates
	{"bounds.hi", 70, "", nil}, // out-of-bounds read traps
	// A product of a 2×(n+3) by a 2×3 matrix, n the missing argument (0),
	// fails its run-time shape check.
	{"matrix_shape.hi", 70, "", nil},
	// 50 arrays of 100000 words (40 MB) through a 4 MiB arena: region
	// resets and last-use releases make the memory reusable.
	{"regions.hi", 251, "", nil},
	{"release.hi", 251, "", nil},
	// Lists (boxed), enums (tags only), a newtype (unboxed), a
	// sentinel option and a packed pair.
	{"datatypes.hi", 115, "", nil},
	// The standard library: List map/filter/foldl/sort, Option, Vect and
	// a std::effects State handler (270238 mod 256).
	{"stdlib_demo.hi", 158, "", nil},
	// An uncaught throw leaves the program with its value.
	{"exceptions.hi", 42, "", nil},
	// Session endpoints over a channel buffer: 5 · 6.
	{"sessions.hi", 30, "", nil},
	// print_int: one write system call per number (fd_write on wasm32).
	{"output.hi", 0, "1234\n-56\n0\n", nil},
	// UTF-8 strings: concatenation, slicing, comparison, output.
	{"strings.hi", 0, "héllo, wörld\n", nil},
	// Allocation beyond the initial arena.
	{"bigarena.hi", 77, "", nil},
	// open/read/close relative to the working directory (WASI: the
	// preopened directory); a missing file fails to open.
	{"files.hi", 13, "hello, files\n", map[string]string{"input.txt": "hello, files\n"}},
	// An eight-parameter call: stack arguments on x86-64.
	{"sevenargs.hi", 140, "", nil},
	// A capturing lambda through a higher-order function (defunctionalized).
	{"closures.hi", 11, "", nil},
	// A lambda performing a handled operation: get(get(1)) = 3.
	{"closure_effects.hi", 3, "", nil},
	// IEEE-754 binary64: rounding, infinities, NaN, signed zero, saturating
	// conversion (0: every check holds).
	{"floats.hi", 0, "", nil},
	// Sum and xor reductions vectorized two lanes at a time, with a scalar
	// remainder.
	{"reduce.hi", 188, "", nil},
	// Two threads add to a shared counter atomically; compare-and-swap.
	{"threads.hi", 222, "", nil},
	// popcount, clz, ctz, and-not and variable shifts: instructions or
	// shift-and-mask expansions depending on the target CPU.
	{"bitcount.hi", 47, "", nil},
	// Pairs and sums as values across calls: a polymorphic swap, a triple,
	// nested pair patterns, a sum of pairs and a pair inside a sum.
	{"pairs.hi", 117, "", nil},
	// Dependent pairs; an erased length witness leaves just the vector.
	{"sigma.hi", 46, "", nil},
	// A sum's payload returned through state and exception effects.
	{"search.hi", 42, "", nil},
}

// runExecutable runs cmd in a fresh directory holding tc's files (qemu also
// leaves core files of crashing guests there) and checks its exit code and
// standard output.
func runExecutable(t *testing.T, cmd *exec.Cmd, tc executionCase, target string) {
	t.Helper()
	cmd.Dir = t.TempDir()
	for name, content := range tc.files {
		if err := os.WriteFile(filepath.Join(cmd.Dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var printed strings.Builder
	cmd.Stdout = &printed
	err := cmd.Run()
	code := 0
	if ee, ok := err.(*exec.ExitError); ok {
		code = ee.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	if code != tc.want {
		t.Fatalf("%s on %s exited %d, want %d", tc.file, target, code, tc.want)
	}
	if printed.String() != tc.stdout {
		t.Fatalf("%s on %s printed %q, want %q", tc.file, target, printed.String(), tc.stdout)
	}
}

// writeWasiShim writes a node script that runs a WASI command module with
// node's own WASI implementation: the working directory is the first
// preopened directory and the exit status is the program's.
func writeWasiShim(t *testing.T) string {
	t.Helper()
	shim := filepath.Join(t.TempDir(), "run.js")
	if err := os.WriteFile(shim, []byte(`const fs = require('fs');
const { WASI } = require('node:wasi');
const wasi = new WASI({ version: 'preview1', preopens: { '/': process.cwd() }, returnOnExit: true });
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), wasi.getImportObject())
  .then(({ instance }) => process.exit(wasi.start(instance)));
`), 0o644); err != nil {
		t.Fatal(err)
	}
	return shim
}

// compileCase compiles tc for target and its CPU (empty for Wasm, or for
// native) into an executable file.
func compileCase(t *testing.T, tc executionCase, target, cpu string) string {
	t.Helper()
	src, err := os.ReadFile("../../testdata/" + tc.file)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Compile(src, Options{Target: target, TargetCPU: cpu, Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("%s %s %s: %v (%v)", tc.file, target, cpu, err, rep.Diagnostics)
	}
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, out)
	return path
}

// Programs run with their source semantics on x86-64 natively — built for
// the x86-64 baseline and for this machine's CPU — and on wasm32/wasm64
// under node's WASI implementation.
func TestArraysRunOnHostAndWasm(t *testing.T) {
	t.Parallel()
	shim := writeWasiShim(t)
	node, nodeErr := exec.LookPath("node")
	type build struct{ target, cpu string }
	for _, tc := range executionCases {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			builds := []build{{"wasm32-wasi", ""}, {"wasm64-wasi", ""}}
			if runtime.GOARCH == "amd64" {
				builds = append(builds,
					build{"x86_64-unknown-linux-gnu", "x86-64"},
					build{"x86_64-unknown-linux-gnu", "x86-64-v2"},
					build{"x86_64-unknown-linux-gnu", "native"},
				)
			}
			for _, b := range builds {
				path := compileCase(t, tc, b.target, b.cpu)
				cmd := exec.Command(path)
				if b.cpu == "" {
					if nodeErr != nil {
						t.Logf("%s: node not installed; wasm not executed", b.target)
						continue
					}
					cmd = exec.Command(node, shim, path)
				}
				runExecutable(t, cmd, tc, b.target+" "+b.cpu)
			}
		})
	}
}

// A product whose shapes are known when compiling and differ is rejected
// by size-type-infer at the product, before any code is generated; the
// run-time shape check (matrix_shape.hi above) remains for shapes only
// the arguments decide.
func TestStaticShapeMismatchIsRejected(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/reject/matrix_shape.hi")
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", SourcePath: "reject/matrix_shape.hi"})
	if err == nil || !strings.HasPrefix(err.Error(), "E.PASS: ") || !strings.Contains(err.Error(), "matrix_mul inner: dimensions 3 ≠ 2") {
		t.Fatalf("static shape mismatch: %v", err)
	}
	product := "matrix_mul (matrix_new 2 3) (matrix_new 2 3)"
	lo := strings.Index(string(src), product)
	for _, raw := range rep.Diagnostics {
		var d struct {
			Severity, Code string
			Span           struct{ Lo, Hi int }
		}
		if err := json.Unmarshal([]byte(raw), &d); err != nil {
			t.Fatal(err)
		}
		if d.Severity == "error" {
			if d.Code != "E.PASS" || d.Span.Lo != lo || d.Span.Hi != lo+len(product) {
				t.Fatalf("rejected at %q (%s), want %q", src[d.Span.Lo:d.Span.Hi], raw, product)
			}
			return
		}
	}
	t.Fatalf("no error diagnostic: %v", rep.Diagnostics)
}
