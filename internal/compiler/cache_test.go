package compiler

import (
	"bytes"
	"strings"
	"testing"
)

const cacheSource = `module example::cache where

  total fn g (a : Int, b : Int) : Int
    = (a * 3 + b) * (a - 7)

  total fn h (a : Int) : Int
    = if a ≤ 9 then a * 5 else a / 3

  total fn main (n : Int) : Int
    = g (h n) (n + 2)
`

// A persistent cache makes a recompilation compute no backend query and
// produce the same bytes; after an edit only the edited function and its
// callers are recomputed.
func TestBackendQueryCache(t *testing.T) {
	t.Parallel()
	var reused int
	compile := func(src, dir string) ([]byte, int) {
		t.Helper()
		out, rep, err := Compile([]byte(src), Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", CacheDir: dir})
		if err != nil {
			t.Fatalf("%v\n%s", err, strings.Join(rep.Diagnostics, "\n"))
		}
		reused = rep.EGraphsReused
		return out, rep.QueriesComputed
	}
	dir := t.TempDir()
	first, cold := compile(cacheSource, dir)
	second, warm := compile(cacheSource, dir)
	if cold == 0 || warm != 0 {
		t.Fatalf("queries computed: cold %d, warm %d", cold, warm)
	}
	if !bytes.Equal(first, second) {
		t.Fatal("cached compilation changed the output")
	}
	edited := strings.Replace(cacheSource, "(a * 3 + b)", "(a * 5 + b)", 1)
	_, fresh := compile(edited, t.TempDir())
	_, incremental := compile(edited, dir)
	if incremental == 0 || incremental >= fresh {
		t.Fatalf("after an edit: %d queries computed with the cache, %d without", incremental, fresh)
	}
	// The edited g saturates on top of its cached earlier e-graph.
	if reused == 0 {
		t.Fatal("no e-graph reused after the edit")
	}
	// The base e-graph is global: another module whose function has g's
	// body under another name saturates on top of it, and its certificates
	// (verified by Compile) still cover the reused unions.
	other := strings.NewReplacer("example::cache", "example::other", "fn g (", "fn k (", "= g (h n)", "= k (h n)").Replace(cacheSource)
	compile(other, dir)
	if reused == 0 {
		t.Fatal("no e-graph reused across modules")
	}
}
