package core

import (
	"errors"
	"strings"
	"testing"

	"hilang/internal/hash"
)

// An attribute that only asks for an analysis or a transformation leaves
// a function's callers the module's own, so a linear array parameter every
// call passes fresh is updated in place; an attribute that exposes the
// function to an outside caller (a C export) makes the update a copy.
func TestAttrExposureDecidesUniqueness(t *testing.T) {
	const main = "  fn main : Int ! {alloc} = array_get (setFirst (array_new 4 7)) 1\n"
	for _, tc := range []struct {
		attr    string
		inPlace bool
	}{
		{"", true},
		{"  @[poly]\n", true},
		{"  @[prefetch]\n", true},
		{"  @[export]\n", false},
		{"  @[property]\n", false},
	} {
		src := "module t::u where\n" + tc.attr +
			"  total fn setFirst (1 x : Array Int) : Array Int ! {alloc} = array_set x 0 99\n" + main
		md := checkedModule(t, src)
		out, _, err := Midend(md)
		if err != nil {
			t.Fatal(err)
		}
		body := declNamed(out, "setFirst").Body
		if got := callsBuiltin(body, ArraySetInPlace); got != tc.inPlace {
			t.Errorf("%q: setFirst in place = %t, want %t: %s", tc.attr, got, tc.inPlace, body)
		}
		if err := checkUniquenessOf(out); err != nil {
			t.Errorf("%q: the kernel rejects the mid-end's in-place forms: %v", tc.attr, err)
		}
	}
}

// The elaborator rejects an attribute the registry does not know, one
// where it does not apply, one written twice, and malformed arguments, at
// the attribute argument or value at fault.
func TestAttrRejected(t *testing.T) {
	const fn = "  total fn f (n : Int) : Int = n\n"
	for _, tc := range []struct {
		src, at, want string
	}{
		{"  @[bogus_attr]\n" + fn, "bogus_attr", "unknown attribute @[bogus_attr]"},
		{"  @[poly, bogus(1)]\n" + fn, "bogus(1)", "unknown attribute @[bogus]"},
		{"  @[numa(x)]\n" + fn, "x", `node is a natural number, not "x"`},
		{"  @[numa(1, 2)]\n" + fn, "numa(1, 2)", "@[numa] takes 1 arguments, not 2"},
		{"  @[poly(spiral)]\n" + fn, "spiral", `schedule is one of identity, interchange, skew, tile, not "spiral"`},
		{"  @[hls(1, 2, u, v)]\n" + fn, "hls(1, 2, u, v)", "takes at most 3 arguments, not 4"},
		{"  @[material(std::int)]\n" + fn, "material(std::int)", "takes 2 arguments, not 1"},
		{"  @[forbid]\n" + fn, "forbid", "takes at least 1 arguments, not 0"},
		{"  @[export(c, \"a(b)\")]\n" + fn, `"a(b)"`, "without commas, parentheses or control characters"},
		{"  @[poly]\n  data D where\n    K : D\n", "poly", "@[poly] does not apply to a data declaration"},
		{"  @[numa(0)]\n  @[numa(1)]\n" + fn, "numa(1)", "@[numa] is written twice"},
		{"  @[interrupt(3)]\n" + fn, "interrupt(3)", "@[interrupt] is not written"},
		{"  @[]\n" + fn, "@[]", "@[] names no attribute"},
	} {
		src := "module t::a where\n" + tc.src
		_, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
		var d Diagnostic
		if !errors.As(err, &d) || !strings.Contains(d.Message, tc.want) {
			t.Errorf("%q: error %v, want one containing %q", tc.src, err, tc.want)
			continue
		}
		if got := src[d.Span.Lo:d.Span.Hi]; got != tc.at {
			t.Errorf("%q: error at %q, want at %q", tc.src, got, tc.at)
		}
	}
}

// Repeatable attributes accumulate in source order.
func TestAttrRepeatable(t *testing.T) {
	src := "module t::a where\n  @[secret(a), secret(b, c)]\n  total fn f (a : Int) (b : Int) (c : Int) : Int = a\n"
	md := checkedModule(t, src)
	got := declNamed(md, "f").AttrEach("secret")
	if len(got) != 2 || strings.Join(got[0], ",") != "a" || strings.Join(got[1], ",") != "b,c" {
		t.Fatalf("secret attributes %q", got)
	}
}
