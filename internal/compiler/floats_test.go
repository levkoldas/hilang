package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The float checks with z a literal 0.0 are decided by constant folding;
// folded and executed results must agree at every optimization level.
func TestFloatFoldingMatchesHardware(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" {
		t.Skip("x86-64 host required")
	}
	src, err := os.ReadFile("../../testdata/floats.hi")
	if err != nil {
		t.Fatal(err)
	}
	folded := strings.Replace(string(src), "total fn main (n : Int) : Int\n    = check (float_of_int n)", "total fn main : Int\n    = check 0.0", 1)
	if folded == string(src) {
		t.Fatal("floats.hi no longer has the expected main")
	}
	for _, opt := range []int{0, 2, 4} {
		out, rep, err := Compile([]byte(folded), Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", Opt: opt, OptSet: true})
		if err != nil {
			t.Fatalf("opt %d: %v (%v)", opt, err, rep.Diagnostics)
		}
		path := filepath.Join(t.TempDir(), "prog")
		writeExecutable(t, path, out)
		if err := exec.Command(path).Run(); err != nil {
			t.Fatalf("opt %d: %v", opt, err)
		}
	}
}
