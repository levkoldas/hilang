package verify

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

func program(t *testing.T, name, src string) Program {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	return Program{Path: path, Src: []byte(src), Opt: compiler.Options{Solver: "z3", Opt: 1, OptSet: true}}
}

func TestPropertyFalsifiedAndShrunk(t *testing.T) {
	p := program(t, "p.hi", `module t::p where
  @[property]
  total fn holds (a : Int) (b : Int) : Bool
    = a +% b = b +% a
  @[property]
  total fn small (x : Int) : Bool
    = x < 50
`)
	cases := Properties(p, 20, 1)
	if len(cases) != 2 {
		t.Fatalf("cases %+v", cases)
	}
	if cases[0].Status != "pass" {
		t.Fatalf("true property: %+v", cases[0])
	}
	// 100 is the first boundary input ≥ 50; shrinking finds 50.
	if cases[1].Status != "fail" || !strings.Contains(cases[1].Detail, "falsified by small 50 ") {
		t.Fatalf("false property: %+v", cases[1])
	}
}

func TestPropertyRefinementsFilterInputs(t *testing.T) {
	p := program(t, "r.hi", `module t::r where
  @[property]
  total fn pos (x : {v : Int | v ≥ 1}) : Bool
    = x > 0
`)
	cases := Properties(p, 10, 1)
	if len(cases) != 1 || cases[0].Status != "pass" || !strings.Contains(cases[0].Detail, "discarded") {
		t.Fatalf("%+v", cases)
	}
}

func TestGoldenUpdateThenCompare(t *testing.T) {
	p := program(t, "g.hi", "module t::g where\n  total fn main : Int\n    = 40 + 2\n")
	if c := Golden(p, false); c != nil {
		t.Fatalf("a program without a sidecar is a golden test: %+v", c)
	}
	if c := Golden(p, true); len(c) != 1 || c[0].Status != "pass" {
		t.Fatalf("update: %+v", c)
	}
	if c := Golden(p, false); len(c) != 1 || c[0].Status != "pass" {
		t.Fatalf("compare: %+v", c)
	}
	if err := os.WriteFile(GoldenPath(p.Path), []byte("{\"exit\": 7, \"stdout\": \"\"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if c := Golden(p, false); len(c) != 1 || c[0].Status != "fail" {
		t.Fatalf("mismatch not reported: %+v", c)
	}
}

func TestCoverageReadsTheBackendProfile(t *testing.T) {
	words := []uint64{profileMagic, 0xfeed, 4, 3, 0, 1, 0}
	data := make([]byte, 8*len(words))
	for i, w := range words {
		binary.LittleEndian.PutUint64(data[8*i:], w)
	}
	hit, n, err := coverage(data)
	if err != nil || n != 4 || len(hit) != 2 || !hit[0] || !hit[2] {
		t.Fatalf("hit %v n %d err %v", hit, n, err)
	}
	if _, _, err := coverage(data[:16]); err == nil {
		t.Fatal("truncated profile accepted")
	}
}

func TestMetamorphicVariantsAgree(t *testing.T) {
	p := program(t, "m.hi", "module t::m where\n  total fn main : Int\n    = if 3 > 2 then 5 else 9\n")
	cases := Metamorphic(p)
	names := map[string]bool{}
	for _, c := range cases {
		names[c.Target] = true
		if c.Status != "pass" {
			t.Fatalf("%+v", c)
		}
	}
	for _, want := range []string{"opt=0", "opt=4", "let-introduction", "branch-inversion(1)", "dead-code"} {
		if !names[want] {
			t.Fatalf("variant %s missing from %v", want, names)
		}
	}
}

func TestCostAgainstDeclaredGrade(t *testing.T) {
	under := program(t, "c.hi", "module t::c where\n  total fn main : Int [1000]\n    = 7 + 5\n")
	if c := Cost(under); len(c) != 1 || c[0].Status != "pass" {
		t.Fatalf("%+v", c)
	}
	over := program(t, "d.hi", "module t::d where\n  total fn main : Int [0]\n    = 7 + 5\n")
	if c := Cost(over); len(c) != 1 || c[0].Status != "fail" {
		t.Fatalf("%+v", c)
	}
}

func TestReproAcrossProcsEnvironmentAndPath(t *testing.T) {
	p := program(t, "r.hi", "module t::r where\n  total fn main : Int\n    = 6 * 7\n")
	if c := ReproCase(p); len(c) != 1 || c[0].Status != "pass" {
		t.Fatalf("%+v", c)
	}
}
