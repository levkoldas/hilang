package verify

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"hilang/internal/compiler"
)

func TestWasmThreadsWithoutSpawn(t *testing.T) {
	const triple = "wasm32-wasi-threads"
	if _, err := Runner(triple); errors.Is(err, ErrNoRunner) {
		t.Skip(err)
	}
	for _, tc := range []struct {
		file   string
		args   []string
		exit   int
		stdout string
		stderr string
	}{
		{file: "operators.hi"},
		{file: "echo_args.hi", args: []string{"--flag", "a b", "é"}, stdout: "--flag a b é\n"},
		{file: "flush_trap.hi", exit: 70, stdout: "before\n"},
		{file: "flush_throw.hi", exit: 1, stdout: "before\n", stderr: "boom\n"},
	} {
		t.Run(tc.file, func(t *testing.T) {
			file := "../../testdata/" + tc.file
			src, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: file, Src: src, Opt: compiler.Options{Solver: "kernel"}}
			bin, err := p.Build(triple, nil)
			if err != nil {
				t.Fatal(err)
			}
			out, err := Run(triple, bin, tc.args...)
			if err != nil {
				t.Fatal(err)
			}
			if out.Exit != tc.exit || out.Stdout != tc.stdout || out.Stderr != tc.stderr {
				t.Errorf("exit %d, stdout %q, stderr %q; want %d, %q, %q", out.Exit, out.Stdout, out.Stderr, tc.exit, tc.stdout, tc.stderr)
			}
		})
	}
}

// wasm32-wasi-threads runs spawned functions in parallel under the node
// worker shim and agrees with the native build: parallel_sum's workers
// wait at a barrier for one another (a spawn that ran its function to
// completion would never return), and each allocates more than one arena
// chunk, in regions too, while the others grow the shared memory.
// parallel_sum fills its arrays in place, which opt 0 does not.
func TestWasmThreadsMatchNative(t *testing.T) {
	const triple = "wasm32-wasi-threads"
	if _, err := Runner(triple); errors.Is(err, ErrNoRunner) {
		t.Skip(err)
	}
	for _, tc := range []struct {
		file string
		opt  int
	}{
		{"../../testdata/parallel_sum.hi", 4},
		{"../../testdata/threads.hi", 0},
		{"../../testdata/threads.hi", 4},
	} {
		t.Run(fmt.Sprintf("%s/opt%d", tc.file, tc.opt), func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: tc.file, Src: src, Opt: compiler.Options{Solver: "kernel", Opt: tc.opt, OptSet: true}}
			ran := false
			for _, c := range CrossWithArgs(p, []string{triple}) {
				if c.Status != "pass" {
					t.Errorf("%s: %s %s", c.Target, c.Status, c.Detail)
				}
				ran = ran || c.Target == triple
			}
			if !ran {
				t.Errorf("no %s run", triple)
			}
		})
	}
}
