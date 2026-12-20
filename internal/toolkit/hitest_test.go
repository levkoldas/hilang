package toolkit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHitestChecksProgramDependencies(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	run := func(args ...string) Result {
		t.Helper()
		cmd, ok := Lookup("hitest")
		if !ok {
			t.Fatal("hitest not registered")
		}
		flags, err := ParseFlags(cmd.Options, append([]string{"--suite", dir}, args...))
		if err != nil {
			t.Fatal(err)
		}
		return cmd.Run(&Context{Flags: flags})
	}
	write("lib.hi", "@[no_prelude]\nmodule lib where\n  total fn id (a : Int) : Int = a\n")
	write("main.hi", "@[no_prelude]\nmodule app where\n  import lib\n  @[property]\n  total fn holds (x : Int) : Bool = lib::id x = x\n  fn main : Int = lib::id 42\n")
	if r := run("--mode=unit"); r.Code != ExitOK || !strings.Contains(r.Text, "cases: 2") {
		t.Fatal(r.Text)
	}
	if r := run("--mode=property", "--cases=3"); r.Code != ExitOK || !strings.Contains(r.Text, "3 inputs held") {
		t.Fatal(r.Text)
	}
	if r := run("--mode=cross", "--cross=x86_64-unknown-linux-gnu"); r.Code != ExitOK || !strings.Contains(r.Text, "main.hi") || strings.Contains(r.Text, "lib.hi") || !strings.Contains(r.Text, "42") {
		t.Fatal(r.Text)
	}
	write("lib.hi", "module lib where\n  total fn id (a : Int) : Int = )\n")
	if r := run("--mode=cross", "--cross=all"); r.Code != ExitError || !strings.Contains(r.Text, "lib.hi: fail") {
		t.Fatalf("broken dependency did not fail cross: %s", r.Text)
	}
}

func TestToolsReturnAnalysisAndOutputFailures(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.hi")
	if err := os.WriteFile(path, []byte("module bad where\n  fn f : Int = )\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if code := RunTool("hidoc", []string{"--out", dir, path}); code != ExitError {
		t.Fatalf("hidoc ignored parse failure: %d", code)
	}
	if code := RunTool("hirt", []string{"--rules-only", path}); code != ExitError {
		t.Fatalf("hirt ignored parse failure: %d", code)
	}
	if err := os.WriteFile(path, []byte("@[no_prelude]\nmodule app where\n  fn main : Int = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	if err := os.Mkdir(filepath.Join(out, "index.md"), 0o755); err != nil {
		t.Fatal(err)
	}
	if code := RunTool("hidoc", []string{"--out", out, path}); code != ExitInternal {
		t.Fatalf("hidoc ignored failed index write: %d", code)
	}
}
