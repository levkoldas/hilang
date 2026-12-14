package core

import (
	"strings"
	"testing"
)

const rankSource = `module t::rank where
  total fn apply (f : ∀ a. a -> a) : Int = f 1 + (if f true then 1 else 0)
  total fn ident (x : b) : b = x
  total fn twice (f : ∀ a. a -> a) : Int = apply f + f @Int 2
  fn main : Int = apply ident + twice (fn {c : Type} (x : c) => x) + ident @Int 4
`

// A rank-2 parameter is instantiated at two types in the body, receives a
// polymorphic global and a polymorphic lambda, and is passed on; explicit
// type arguments fill implicit binders. The ∀'s variable is bound by the
// ∀ alone: apply has exactly one parameter.
func TestRankNElaboration(t *testing.T) {
	md := checkedModule(t, rankSource)
	apply := declNamed(md, "apply")
	if len(apply.Params) != 1 || !polyParam(apply.Params[0]) {
		t.Fatalf("apply's parameters %v", apply.Params)
	}
	mono, err := Monomorphize(md)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, d := range mono.Decls {
		names = append(names, d.Name)
		for _, p := range d.Params {
			if polyParam(p) {
				t.Fatalf("%s keeps the rank-n parameter %s after monomorphization", d.Name, p.Name)
			}
		}
	}
	got := strings.Join(names, " ")
	for _, want := range []string{"apply%ident", "ident%Int", "ident%Bool", "twice%"} {
		if !strings.Contains(got, want) {
			t.Fatalf("instances %s, want %s", got, want)
		}
	}
}

func TestRankNRejections(t *testing.T) {
	const head = "module t::rankbad where\n  total fn apply (f : ∀ a. a -> a) : Int = f 1\n  total fn ident (x : b) : b = x\n"
	for _, tc := range []struct{ body, want string }{
		// A monomorphic function is not polymorphic enough.
		{"  fn main : Int = apply (fn (x : Int) => x)\n", "expected a"},
		// The specialized callee cannot capture a run-time value.
		{"  fn main (n : Int) : Int = apply (fn {a : Type} (x : a) => if n = 0 then x else x)\n", "captures the local n"},
		// An explicit type argument is checked against the argument.
		{"  fn main : Int = ident @Bool 1\n", ""},
		{"  fn main : Int = apply @Int ident\n", "no implicit argument"},
	} {
		err := checkSource(head + tc.body)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: %v, want an error containing %q", tc.body, err, tc.want)
		}
	}
}
