package verify

import (
	"errors"
	"os"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

// Threads printing at once: four spawned threads and the main thread
// each write one line 20000 times, one write per line. Under the output
// lock every line arrives whole and none is lost, natively and on
// wasm32-wasi-threads (under the node worker shim, skipped without node),
// though the lines of different threads interleave in any order.
func TestThreadsPrintWholeLines(t *testing.T) {
	const file = "../../testdata/threads_print.hi"
	src, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int{
		"thread 0: the quick brown fox jumps over the lazy dog": 20000,
		"thread 1: pack my box with five dozen liquor jugs":     20000,
		"thread 2: sphinx of black quartz, judge my vow":        20000,
		"thread 3: how vexingly quick daft zebras jump":         20000,
		"main: the five boxing wizards jump quickly":            20000,
	}
	host, err := HostTriple()
	if err != nil {
		t.Fatal(err)
	}
	for _, triple := range []string{host, "wasm32-wasi-threads"} {
		t.Run(triple, func(t *testing.T) {
			t.Parallel()
			if _, err := Runner(triple); errors.Is(err, ErrNoRunner) {
				t.Skip(err)
			}
			p := Program{Path: file, Src: src, Opt: compiler.Options{Solver: "kernel", Opt: 4, OptSet: true}}
			bin, err := p.Build(triple, nil)
			if err != nil {
				t.Fatal(err)
			}
			out, err := Run(triple, bin)
			if err != nil {
				t.Fatal(err)
			}
			if out.Exit != 0 || out.Stderr != "" {
				t.Fatalf("exit %d, stderr %q", out.Exit, out.Stderr)
			}
			lines := strings.Split(strings.TrimSuffix(out.Stdout, "\n"), "\n")
			if lines[len(lines)-1] != "done" {
				t.Fatalf("last line %q, want done", lines[len(lines)-1])
			}
			got := map[string]int{}
			for _, l := range lines[:len(lines)-1] {
				if _, ok := want[l]; !ok {
					t.Fatalf("torn line %q", l)
				}
				got[l]++
			}
			for l, n := range want {
				if got[l] != n {
					t.Errorf("%q: %d lines, want %d", l, got[l], n)
				}
			}
		})
	}
}
