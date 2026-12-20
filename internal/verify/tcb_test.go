package verify

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The trusted base reaches no SMT solver and no process execution (§8.1).
func TestKernelTrustedBaseReachesNoSolver(t *testing.T) {
	tb, err := MeasureKernelTrustedBase("../..")
	if err != nil {
		t.Fatal(err)
	}
	if len(tb.Forbidden) > 0 {
		t.Fatalf("core.Check reaches a solver or process execution:\n%s", strings.Join(tb.Forbidden, "\n"))
	}
	if tb.Files["internal/core/validate.go"] == 0 || tb.Files["internal/core/proofcheck.go"] == 0 {
		t.Fatalf("the trusted base misses the kernel's entry or proof checker: %v", tb.Files)
	}
}

// The call graph follows what a direct-call graph misses: a call through
// an interface to an unexported method, a function stored in a package
// variable by code admission never runs, and a foreign package used
// directly; a function nothing reachable references is left out.
func TestKernelTrustedBaseFollowsIndirectCalls(t *testing.T) {
	root := t.TempDir()
	files := map[string]string{
		"go.mod": "module m\n\ngo 1.27\n",
		"a/a.go": `package a

import (
	"m/b"
	"m/solver"
)

type runner interface{ run() }

type impl struct{}

func (impl) run() { solver.ViaInterface() }

var hook func()

func Check() {
	var r runner = impl{}
	r.run()
	b.Direct()
	if hook != nil {
		hook()
	}
}

func install() { hook = solver.ViaGlobal }

func Elsewhere() { solver.Unreached() }
`,
		"b/b.go": `package b

import "os/exec"

func Direct() { _ = exec.Command("z3") }
`,
		"solver/solver.go": `package solver

func ViaInterface() {}

func ViaGlobal() {}

func Unreached() {}
`,
	}
	for name, src := range files {
		p := filepath.Join(root, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tb, err := measureTrustedBase(root, "a", []string{"Check"}, []string{"m/solver", "os/exec"})
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(tb.Forbidden, "\n")
	for _, want := range []string{"m/solver.ViaInterface", "m/solver.ViaGlobal", "os/exec.Command"} {
		if !strings.Contains(got, want) {
			t.Errorf("the trusted base misses %s; forbidden uses:\n%s", want, got)
		}
	}
	if strings.Contains(got, "Unreached") {
		t.Errorf("an unreachable function counts as trusted:\n%s", got)
	}
}
