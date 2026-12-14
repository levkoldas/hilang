package passes_test

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

// runNative compiles src for this x86-64 Linux machine and runs it with
// args, returning its exit status and output.
func runNative(t *testing.T, src string, args ...string) (int, string) {
	t.Helper()
	out, rep, err := compiler.Compile([]byte(src), compiler.Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	bin := filepath.Join(t.TempDir(), "prog")
	if err := os.WriteFile(bin, out, 0o755); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(bin, args...)
	cmd.Stdin = strings.NewReader("ls\n")
	stdout, err := cmd.Output()
	var exit *exec.ExitError
	switch {
	case errors.As(err, &exit):
		return exit.ExitCode(), string(stdout)
	case err != nil:
		t.Fatal(err)
	}
	return 0, string(stdout)
}

// A read through a reference whose slot was freed traps with exit 79; a
// read of a slot that was not freed does not.
func TestGenerationalRefTrapsNative(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	src, err := os.ReadFile("../../testdata/genref.hi")
	if err != nil {
		t.Fatal(err)
	}
	// afterFree frees slot n and reads slot 1.
	stale := strings.Replace(string(src), "afterFree gens vals 1 2", "afterFree gens vals 1 n", 1)
	if stale == string(src) {
		t.Fatal("genref.hi has no afterFree call")
	}
	if code, _ := runNative(t, stale, "2"); code != 6 {
		t.Fatalf("live reference: exit %d, want 6", code)
	}
	if code, _ := runNative(t, stale, "1"); code != 79 {
		t.Fatalf("stale reference: exit %d, want 79", code)
	}
}

// The prefetches, the NUMA placement and the polled read change how
// locality.hi runs, never what it computes: without its attributes it
// exits alike.
func TestLocalityRewritesPreserveRuns(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	src, err := os.ReadFile("../../testdata/locality.hi")
	if err != nil {
		t.Fatal(err)
	}
	plain := string(src)
	for _, a := range []string{"  @[prefetch]\n", "  @[numa(0)]\n", "  @[poll]\n"} {
		if !strings.Contains(plain, a) {
			t.Fatalf("locality.hi has no %q", a)
		}
		plain = strings.ReplaceAll(plain, a, "")
	}
	got, _ := runNative(t, string(src), "5")
	want, _ := runNative(t, plain, "5")
	if got != want {
		t.Fatalf("rewritten exit %d, original %d", got, want)
	}
}
