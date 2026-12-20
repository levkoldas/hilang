package verify

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvidenceRequiresMeasurementsAndGate(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module example\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	run, err := StartEvidence(filepath.Join(root, "benchmarks"), "perf")
	if err != nil || run == nil {
		t.Fatalf("start: %v, %v", run, err)
	}
	measurement := Case{Mode: "perf", Target: "baseline", Status: "pass"}
	gate := Case{Mode: "perf", Target: "gate", Status: "pass", Detail: "vs baseline=0.8x"}
	skip := Case{Mode: "perf", Target: "peer", Status: "skip"}
	for _, cases := range [][]Case{nil, {gate}, {measurement}, {skip, gate}, {measurement, gate, gate}, {measurement, gate, {Mode: "ab", Status: "pass"}}} {
		if err := run.Finish(cases); err == nil {
			t.Fatalf("recorded incomplete evidence: %+v", cases)
		}
	}
	if err := run.Finish([]Case{measurement, skip, gate}); err != nil {
		t.Fatal(err)
	}
	a := &audit{root: root}
	ev, missing, err := probePerf(a)
	if err != nil || !strings.Contains(ev, "2 cases pass") || !strings.Contains(missing, "skipped 1") || !strings.Contains(missing, "no recorded make test-ab") {
		t.Fatalf("skipped peer: %q %q %v", ev, missing, err)
	}
	if err := os.Rename(filepath.Join(root, evidenceDir, "perf.json"), filepath.Join(root, evidenceDir, "ab.json")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := probePerf(a); err == nil {
		t.Fatal("accepted another suite's evidence")
	}
}

// A tree without version control (a release tarball, a copy) hashes:
// its sources count, while build outputs, tool caches and documentation
// beside them do not.
func TestEvidenceTreeInputsWithoutGit(t *testing.T) {
	root := t.TempDir()
	write := func(rel, content string) {
		t.Helper()
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example\n")
	write("cmd/hitool/main.go", "package main\n")
	write("std/core.hi", "fn f() {}\n")
	write("benchmarks/k.hi", "fn main() {}\n")
	base, err := TreeInputs(root)
	if err != nil {
		t.Fatalf("TreeInputs outside git: %v", err)
	}
	for _, rel := range []string{
		"dist/evidence/perf.json",
		"testdata/.hicache/x.hilib",
		"benchmarks/k.hi.log",
		"benchmarks/k.elf",
		"cmd/hitool/hitool",
		"docs/spec/choices.md",
		"internal/README.md",
		"scratch.txt",
	} {
		write(rel, "generated")
		if got, err := TreeInputs(root); err != nil || got != base {
			t.Fatalf("%s changed the inputs: %v", rel, err)
		}
	}
	for _, rel := range []string{"std/core.hi", "testdata/new.hi", "internal/passes/passes.json", "go.sum"} {
		write(rel, "changed")
		got, err := TreeInputs(root)
		if err != nil {
			t.Fatal(err)
		}
		if got == base {
			t.Fatalf("%s did not change the inputs", rel)
		}
		base = got
	}
}
