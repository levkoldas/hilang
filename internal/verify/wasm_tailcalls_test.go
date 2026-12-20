package verify

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"hilang/internal/compiler"
)

// Proper tail calls hold at opt 0, where nothing turns tail recursion
// into loops: even/odd recurses 10^7 deep and parallel_sum's fill and
// sum recurse a million deep per worker, and effects_tail 10^7 deep
// through a tail-resumptive handler operation, all through tail calls, on the
// native target (against the goldens) and on Wasm, whose return_call
// replaces the caller's activation as the native jump does.
func TestWasmTailCallsMatchNativeAtOpt0(t *testing.T) {
	for _, tc := range []struct {
		file    string
		targets []string
	}{
		{"../../testdata/even_odd.hi", []string{"wasm32-wasi", "wasm64-wasi"}},
		{"../../testdata/effects_tail.hi", []string{"wasm32-wasi", "wasm64-wasi"}},
		{"../../testdata/parallel_sum.hi", []string{"wasm32-wasi-threads"}},
	} {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: tc.file, Src: src, Opt: compiler.Options{Solver: "kernel", Opt: 0, OptSet: true}}
			golden := Golden(p, false)
			if len(golden) != 1 || golden[0].Status != "pass" {
				t.Fatalf("native run against the golden: %+v", golden)
			}
			for _, triple := range tc.targets {
				if _, err := Runner(triple); errors.Is(err, ErrNoRunner) {
					t.Skip(err)
				}
			}
			ran := 0
			for _, c := range CrossWithArgs(p, tc.targets) {
				if c.Status != "pass" {
					t.Errorf("%s: %s %s", c.Target, c.Status, c.Detail)
				}
				ran++
			}
			if want := len(tc.targets) + 1; ran != want {
				t.Error(fmt.Sprintf("%d runs, want %d", ran, want))
			}
		})
	}
}
