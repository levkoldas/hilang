package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"testing"
	"time"

	"hilang/internal/cbor"
)

// effectCase is an effect-handler program run with argument n, natively
// and as wasm32 under node's WASI (wasm64 has no argv: WASI preview1 is
// 32-bit).
type effectCase struct {
	file string
	n    int
	want int
}

var effectCases = []effectCase{
	// perform in a callee of the handled computation; handler parameter.
	{"effects_call.hi", 5, 26},
	// a tail-resumptive state handler in a loop of n iterations (wasm keeps
	// a frame per self tail call, so n stays within its stack).
	{"effects_state.hi", 1000, 499500 % 256},
	// non-tail resume: the clause adds 1 after the continuation returns.
	{"effects_nontail.hi", 5, 15},
	// multishot over runtime data: 2n + 2.
	{"effects_multishot.hi", 5, 12},
	// an abortive handler three calls up, through another handler.
	{"effects_exception.hi", 5, 13},
	{"effects_exception.hi", 2, 102},
	// the innermost handler of an operation handles it.
	{"effects_nested.hi", 5, 166},
	// an effect-polymorphic map with an effectful closure.
	{"effects_map.hi", 5, 26},
	{"multi_multishot.hi", 5, 31},
	// two effects declare get; qualified performs name each.
	{"effects_samename.hi", 5, 106},
	// one parameterised effect at two instances with two handlers.
	{"effects_reader.hi", 5, 45},
}

func runExit(t *testing.T, cmd *exec.Cmd) int {
	t.Helper()
	err := cmd.Run()
	if err == nil {
		return 0
	}
	ee, ok := err.(*exec.ExitError)
	if !ok {
		t.Fatal(err)
	}
	return ee.ExitCode()
}

// writeWasiArgsShim writes a node script running a WASI command module
// with the arguments after the module's path.
func writeWasiArgsShim(t *testing.T) string {
	t.Helper()
	shim := filepath.Join(t.TempDir(), "run.js")
	if err := os.WriteFile(shim, []byte(`const fs = require('fs');
const { WASI } = require('node:wasi');
const wasi = new WASI({ version: 'preview1', args: process.argv.slice(2), returnOnExit: true });
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), wasi.getImportObject())
  .then(({ instance }) => process.exit(wasi.start(instance)));
`), 0o644); err != nil {
		t.Fatal(err)
	}
	return shim
}

func TestEffectHandlersRunOnHostAndWasm(t *testing.T) {
	t.Parallel()
	shim := writeWasiArgsShim(t)
	node, nodeErr := exec.LookPath("node")
	for _, tc := range effectCases {
		t.Run(tc.file+"/"+strconv.Itoa(tc.n), func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile("../../testdata/" + tc.file)
			if err != nil {
				t.Fatal(err)
			}
			arg := strconv.Itoa(tc.n)
			if runtime.GOARCH == "amd64" && runtime.GOOS == "linux" {
				out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
				if err != nil {
					t.Fatalf("%v (%v)", err, rep.Diagnostics)
				}
				path := filepath.Join(t.TempDir(), "prog")
				writeExecutable(t, path, out)
				if got := runExit(t, exec.Command(path, arg)); got != tc.want {
					t.Fatalf("x86-64 exited %d, want %d", got, tc.want)
				}
			}
			if nodeErr != nil {
				t.Skip("node not installed: wasm32-wasi and wasm64-wasi not executed")
			}
			for _, wt := range []string{"wasm32-wasi", "wasm64-wasi"} {
				out, rep, err := Compile(src, Options{Target: wt, Emit: "elf", Solver: "z3"})
				if err != nil {
					t.Fatalf("%s: %v (%v)", wt, err, rep.Diagnostics)
				}
				path := filepath.Join(t.TempDir(), wt+".wasm")
				if err := os.WriteFile(path, out, 0o644); err != nil {
					t.Fatal(err)
				}
				if got := runExit(t, exec.Command(node, "--no-warnings", shim, path, arg)); got != tc.want {
					t.Fatalf("%s exited %d, want %d", wt, got, tc.want)
				}
			}
		})
	}
}

// A lambda performing an operation whose clause does not resume leaves the
// handled computation from inside the higher-order function applying it.
func TestAbortiveClauseInLambda(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	src := []byte(`module example::abort where
  effect Counter { get : Int -> Int }

  handler h : Counter where
    op get x => x + 100

  total fn twice (f : Int -> Int) (x : Int) : Int
    = f (f x) * 1000

  total fn main (n : Int) : Int
    = handle h with twice (fn (y : Int) => perform get(y) + n) 1
`)
	out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, out)
	if got := runExit(t, exec.Command(path, "5")); got != 101 {
		t.Fatalf("exited %d, want 101", got)
	}
}

// A program inferring with std::dist's `importance` handler — a
// parameterised handler whose clauses resume with the next generator state
// — compiles natively within a bound and runs: its evidence loops have
// constant bounds below one vector, which the vectorizer once rewrote
// forever. Seed 3 draws 1 for both flips (3 mod 1000 < 200, and the next
// xorshift state mod 1000 is 283 < 300), and the score weights the run by
// 3/4: (1 + 1) · 0.75 · 100 = 150.
func TestImportanceHandlerCompilesPromptly(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	src := []byte(`module example::importance where
  @[open] import std::dist

  total fn two : Nat ! {Prob}
    = let a = sample (Bernoulli 200) in
      let b = sample (Bernoulli 300) in
      let u = score 3 4 in
      a + b

  fn main : Int
    = let s = handle importance 3 with real two in
      int_of_float (s * 100.0)
`)
	type result struct {
		out []byte
		rep Report
		err error
	}
	done := make(chan result, 1)
	go func() {
		out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
		done <- result{out, rep, err}
	}()
	const bound = 90 * time.Second
	var r result
	select {
	case r = <-done:
	case <-time.After(bound):
		t.Fatalf("compiling did not finish within %s", bound)
	}
	if r.err != nil {
		t.Fatalf("%v (%v)", r.err, r.rep.Diagnostics)
	}
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, r.out)
	if got := runExit(t, exec.Command(path)); got != 150 {
		t.Fatalf("exited %d, want 150", got)
	}
}

// The manifest's semantics record each protocol with its roles' session
// types, and the capabilities and session endpoints the signatures take:
// an effect operation's capability parameter and a function's unique
// device capability and endpoint.
func TestManifestRecordsProtocolsSessionsAndCapabilities(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/maximal_signature.hi")
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Compile(src, Options{Emit: "check", Solver: "kernel"})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	fields, err := cbor.Decode(out)
	if err != nil {
		t.Fatal(err)
	}
	sem, _ := fields.(map[string]any)["semantics"].(map[string]any)
	want := map[string]any{
		"protocols": []any{map[string]any{"name": "ClientServer", "roles": []any{
			map[string]any{"role": "client", "session": "!Int.end"},
			map[string]any{"role": "server", "session": "?Int.end"},
		}}},
		"sessions": []any{map[string]any{
			"decl": "signal", "position": "param", "name": "c", "role": "client", "protocols": []any{"ClientServer"},
		}},
		"capabilities": []any{
			map[string]any{"decl": "Device", "position": "op", "name": "give", "type": "cap<MMIO(0x1000), W, ref>",
				"resource": "MMIO", "rights": "W", "role": "ref"},
			map[string]any{"decl": "signal", "position": "param", "name": "dev", "type": "cap<MMIO(0x1000), R|W, iso>",
				"resource": "MMIO", "rights": "R|W", "role": "iso"},
		},
	}
	for key, w := range want {
		if !reflect.DeepEqual(sem[key], w) {
			t.Errorf("semantics %s = %#v, want %#v", key, sem[key], w)
		}
	}
}
