package syntax

import (
	"testing"

	"hilang/internal/hash"
)

// `**` is the one product notation and associates to the right: A ** B ** C
// is A ** (B ** C). Parenthesized comma lists are tuple values and
// patterns, not types.
func TestProductTypeNotation(t *testing.T) {
	f := mustParse(t, "module t::p where\n  fn f (p : Int ** Bool ** Int) : (n : Nat) ** Int = p\n")
	d := declNamed(t, f, "f")
	ty := d.Binders[0].Type
	if ty.Kind != TypeSigma || ty.Left.Name != "Int" || ty.Result.Kind != TypeSigma || ty.Result.Left.Name != "Bool" {
		t.Fatalf("Int ** Bool ** Int parsed as %s", formatType(ty))
	}
	if r := d.Result; r.Kind != TypeSigma || len(r.Binders) != 1 || r.Binders[0].Name != "n" {
		t.Fatalf("(n : Nat) ** Int parsed as %s", formatType(r))
	}
	src := "module t::p where\n  fn f (p : (Int, Int)) : Int = 0\n"
	if _, err := Parse([]byte(src), hash.Bytes([]byte(src))); err == nil {
		t.Fatal("(Int, Int) parsed as a type")
	}
}

// An implicit binder may lead with a multiplicity, like a parenthesized
// one; the formatter keeps a written multiplicity and adds none.
func TestImplicitBinderMultiplicity(t *testing.T) {
	const src = "module t::m where\n    fn f {0 n : Nat} {1 x : T} {ω y : T} {z : Nat} (ω a : Int) (b : Int) : Int\n        = a\n    fn g (h : {0 n : Nat} -> Int) : Int\n        = 0\n"
	f := mustParse(t, src)
	want := []struct {
		mult  Mult
		given bool
	}{{Erased, true}, {Linear, true}, {Unrestricted, true}, {Unrestricted, false}, {Unrestricted, true}, {Unrestricted, false}}
	bs := declNamed(t, f, "f").Binders
	if len(bs) != len(want) {
		t.Fatalf("%d binders, want %d", len(bs), len(want))
	}
	for i, w := range want {
		if bs[i].Mult != w.mult || bs[i].MultGiven != w.given {
			t.Errorf("binder %s: multiplicity %v given %v, want %v given %v", bs[i].Name, bs[i].Mult, bs[i].MultGiven, w.mult, w.given)
		}
	}
	if b := declNamed(t, f, "g").Binders[0].Type.Binders[0]; b.Kind != BinderImplicit || b.Mult != Erased || !b.MultGiven {
		t.Errorf("{0 n : Nat} in a Π type parsed as %+v", b)
	}
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != src {
		t.Fatalf("formatted as\n%s", out)
	}
	if d := TreeDiff(f, mustParse(t, string(out))); d != "" {
		t.Fatalf("tree changed at %s", d)
	}
}
