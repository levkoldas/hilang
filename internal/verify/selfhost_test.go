package verify

import (
	"path/filepath"
	"testing"
)

// Stage hi1, the front end written in HILANG (testdata/bootstrap/hi1),
// built by this toolchain, writes exactly what internal/syntax writes —
// the encoded concrete syntax tree, or the JSON of the syntax errors with
// exit status 1 — for every HILANG source of the tree, for inputs that
// fail each way the front end can fail, and for truncations of sources.
func TestSelfHostFrontEndMatchesGoFrontEnd(t *testing.T) {
	if testing.Short() {
		t.Skip("builds stage hi1 and runs it on every source of the tree")
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "hi1")
	if err := BuildFrontEnd("../..", bin); err != nil {
		t.Fatal(err)
	}
	suites, err := FrontEndSuites("../..", dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range suites {
		t.Run(s.Name, func(t *testing.T) {
			rep, err := FrontEndDifferential(bin, s.Root, s.Files)
			t.Logf("%s", rep)
			if err != nil {
				t.Fatal(err)
			}
			switch s.Name {
			case "corpus":
				if rep.Files < 500 {
					t.Fatalf("the corpus has %d sources: the walk misses testdata or std", rep.Files)
				}
			case "errors":
				if rep.Rejected != rep.Files {
					t.Fatalf("%d of %d error inputs rejected", rep.Rejected, rep.Files)
				}
			case "prefixes":
				if rep.Rejected == 0 {
					t.Fatal("no truncation is a syntax error")
				}
			}
		})
	}
}
