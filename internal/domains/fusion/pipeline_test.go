package fusion_test

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"hilang/internal/compiler"
)

// compileRun compiles a source file with the compiler's whole pipeline at
// --opt=0 (the domain transforms, proof erasure, the native backend),
// runs the executable with args and returns its standard output and exit
// status.
func compileRun(t *testing.T, path string, args ...string) (string, int) {
	t.Helper()
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	exe, rep, err := compiler.Compile(src, compiler.Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Opt: 0, OptSet: true, Solver: "z3", SourcePath: path})
	if err != nil {
		t.Fatalf("compile: %v (%v)", err, rep.Diagnostics)
	}
	bin := filepath.Join(t.TempDir(), "prog")
	if err := os.WriteFile(bin, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	cmd := exec.Command(bin, args...)
	cmd.Stdout = &out
	code := 0
	if err := cmd.Run(); err != nil {
		var ee *exec.ExitError
		if !errors.As(err, &ee) {
			t.Fatal(err)
		}
		code = ee.ExitCode()
	}
	return out.String(), code
}

// kernels2.hi through the whole compiler (the passes test checks that
// every §15.9 transform rewrites it): the derivative only exists after
// ad-lower, and the program prints what its comment computes.
func TestKernels2ThroughThePipeline(t *testing.T) {
	stdout, code := compileRun(t, "../../../testdata/kernels2.hi", "5")
	if stdout != "20\n1615\n75025\n30\n55\n31.625\n" || code != 2 {
		t.Fatalf("printed %q, exited %d", stdout, code)
	}
}
