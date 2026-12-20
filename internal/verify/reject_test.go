package verify

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

func TestParseExpectation(t *testing.T) {
	e, err := ParseExpectation([]byte("// expect-error: E.PASS kernel-code=domain-rt line=7 message=\"flight: budget 3\"\nmodule a where\n"))
	if err != nil || e != (Expectation{Code: "E.PASS", KernelCode: "domain-rt", Line: 7, Message: "flight: budget 3"}) {
		t.Fatalf("%+v, %v", e, err)
	}
	for _, bad := range []string{
		"module a where\n",
		"// expect-error: pass\n",
		"// expect-error: E.PASS line=0\n",
		"// expect-error: E.PASS colour=red\n",
		"// expect-error: E.PASS line=3 line=4\n",
		"// expect-error: E.PASS\n// expect-error: E.CHECK\n",
	} {
		if _, err := ParseExpectation([]byte(bad)); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

// Every reject fixture — under testdata/reject, or a testdata source
// declaring its rejection — fails with exactly the diagnostic it declares.
func TestRejectCorpusDeclaredDiagnostics(t *testing.T) {
	paths, err := filepath.Glob("../../testdata/reject/*.hi")
	if err != nil || len(paths) == 0 {
		t.Fatalf("reject fixtures: %v", err)
	}
	sources, err := filepath.Glob("../../testdata/*.hi")
	if err != nil {
		t.Fatal(err)
	}
	var fixtures []Program
	declared := 0
	for _, p := range append(paths, sources...) {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if filepath.Base(filepath.Dir(p)) != "reject" {
			if !DeclaresRejection(src) {
				continue
			}
			declared++
		}
		fixtures = append(fixtures, Program{Path: p, Src: src, Opt: compiler.Options{Solver: "kernel"}})
	}
	if declared == 0 {
		t.Fatal("no testdata source declares its rejection")
	}
	for _, c := range RejectSuite(fixtures) {
		if c.Status != "pass" {
			t.Errorf("%s: %s", c.Name, c.Detail)
		}
	}
	kernel, err := Kernel("../../testdata/kernel", compiler.Options{Solver: "kernel"})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range kernel {
		if c.Status != "pass" {
			t.Errorf("%s [%s]: %s", c.Name, c.Target, c.Detail)
		}
	}
}

// A fixture broken for another reason — a syntax error, a missing
// expectation, a diagnostic on another line — fails the reject suite.
func TestRejectFailsForAnotherReason(t *testing.T) {
	src, err := os.ReadFile("../../testdata/kernel/reject/linear_twice.hi")
	if err != nil {
		t.Fatal(err)
	}
	opt := compiler.Options{Solver: "kernel"}
	if c := Reject("linear_twice.hi", src, opt); c.Status != "pass" {
		t.Fatalf("the fixture itself: %s", c.Detail)
	}
	header, body, _ := bytes.Cut(src, []byte("\n"))
	for name, broken := range map[string][]byte{
		"syntax error":   bytes.Replace(src, []byte("= x + x"), []byte("= x + + )"), 1),
		"no expectation": body,
		"another line":   append(append([]byte(nil), header...), append([]byte("\n\n"), body...)...),
		"accepted":       bytes.Replace(src, []byte("= x + x"), []byte("= x"), 1),
	} {
		c := Reject("linear_twice.hi", broken, opt)
		if c.Status != "fail" {
			t.Errorf("%s: %s %s", name, c.Status, c.Detail)
		}
		if name == "syntax error" && !strings.Contains(c.Detail, "code E.SYNTAX, want E.ELABORATE") {
			t.Errorf("syntax error detail: %s", c.Detail)
		}
	}
}

// The declared matrix is the only source of skips: a limit the target
// declares skips, any other build error fails.
func TestBuildFailureNeedsDeclaredLimit(t *testing.T) {
	src, err := os.ReadFile("../../testdata/floats.hi")
	if err != nil {
		t.Fatal(err)
	}
	p := Program{Path: "floats.hi", Src: src, Opt: compiler.Options{Solver: "kernel"}}
	_, err = p.Build("bpfel-unknown-none", nil)
	if err == nil {
		t.Fatal("testdata/floats.hi builds for eBPF, which has no floating point")
	}
	if c := buildFailure(Case{}, "bpfel-unknown-none", err); c.Status != "skip" {
		t.Fatalf("eBPF limit: %s %s", c.Status, c.Detail)
	}
	if c := buildFailure(Case{}, "wasm32-wasi", err); c.Status != "fail" {
		t.Fatalf("a limit wasm32 does not declare: %s %s", c.Status, c.Detail)
	}
}
