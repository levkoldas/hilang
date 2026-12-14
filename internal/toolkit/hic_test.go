package toolkit

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHycFailureLeavesNoOutput(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.hi")
	if err := os.WriteFile(bad, []byte("module m where\n  total fn f : Int\n    = true\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "out.o")
	if code := RunTool("hic", []string{"--json", "-o", out, bad}); code == ExitOK {
		t.Fatal("a type error compiled successfully")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("failed compilation left files behind: %v", entries)
	}
}

func TestHycRejectsSeveralProgramsInOneOutput(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"a.hi", "b.hi"} {
		src := "module " + name[:1] + " where\n  total fn main : Int\n    = 1\n"
		if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out := filepath.Join(dir, "out.o")
	if code := RunTool("hic", []string{"--json", "-o", out, filepath.Join(dir, "a.hi"), filepath.Join(dir, "b.hi")}); code != ExitError {
		t.Fatalf("two independent programs into one output exited %d", code)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("output written for a rejected link: %v", err)
	}
}

// runCapturingStderr runs hic with args and returns what it wrote to
// standard error.
func runCapturingStderr(t *testing.T, args ...string) (int, string) {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	saved := os.Stderr
	os.Stderr = w
	code := RunTool("hic", args)
	os.Stderr = saved
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	return code, string(data)
}

// --quiet leaves only error diagnostics on standard error.
func TestHycQuietPrintsErrorsOnly(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "good.hi")
	bad := filepath.Join(dir, "bad.hi")
	if err := os.WriteFile(good, []byte("module m where\n  fn main : Int = 3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bad, []byte("module m where\n  total fn f : Int\n    = true\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stderr := runCapturingStderr(t, "--emit=check", "-o", filepath.Join(dir, "g.json"), good)
	if code != ExitOK || !strings.Contains(stderr, `"severity":"info"`) {
		t.Fatalf("without --quiet: code %d, stderr %q", code, stderr)
	}
	code, stderr = runCapturingStderr(t, "--quiet", "--emit=check", "-o", filepath.Join(dir, "g.json"), good)
	if code != ExitOK || stderr != "" {
		t.Fatalf("--quiet success: code %d, stderr %q", code, stderr)
	}
	code, stderr = runCapturingStderr(t, "--quiet", "-o", filepath.Join(dir, "b.o"), bad)
	if code == ExitOK || !strings.Contains(stderr, `"severity":"error"`) || strings.Contains(stderr, `"severity":"info"`) {
		t.Fatalf("--quiet failure: code %d, stderr %q", code, stderr)
	}
}
