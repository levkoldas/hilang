package core

import (
	"strings"
	"testing"
)

// Float operators elaborate to their own primitives and never mix with Int.
func TestFloatOperators(t *testing.T) {
	md, err := elaborateText(t, `module t::fl where
  total fn f (x : Float) (y : Float) : Bool
    = x * y + 1.0 > - x
`)
	if err != nil {
		t.Fatal(err)
	}
	prims := map[string]bool{}
	var walk func(*Term)
	walk = func(t *Term) {
		if t == nil {
			return
		}
		if t.Kind == KPrim {
			prims[t.Name] = true
		}
		for _, a := range t.Args {
			walk(a)
		}
	}
	for _, d := range md.Decls {
		if d.Name == "f" {
			walk(d.Body)
		}
	}
	for _, want := range []string{"fgt", "fadd", "fmul", "fneg"} {
		if !prims[want] {
			t.Fatalf("primitives %v lack %s", prims, want)
		}
	}
	for src, want := range map[string]string{
		"total fn g (x : Float) : Float = x + 1":   "mixes Float and Int",
		"total fn g (x : Float) : Float = x % 2.0": "not defined on Float",
	} {
		_, err := elaborateText(t, "module t::bad where\n  "+src+"\n")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: error %v, want %q", src, err, want)
		}
	}
}
