package core

import (
	"strings"
	"testing"
)

const lawfulClassSource = `@[no_prelude]
module t::lawful where
  class Pre (a : Type) where
    le : a -> a -> Bool
    @[law] theorem le_total (x : a) (y : a) : le x y = true ∨ le y x = true
    @[law] theorem le_trans (x : a) (y : a) (z : a) (h1 : {p : Prop | le x y = true}) (h2 : {p : Prop | le y z = true}) : le x z = true

  instance preInt : Pre Int where
    le x y = x ≤ y
`

// A generic proof over a lawful class instantiates its laws, and the
// theorem then holds at every instance.
func TestLawfulClassGenericProof(t *testing.T) {
	md := checkedModule(t, lawfulClassSource+`
  theorem le_refl [o : Pre a] (x : a) : le x x = true := by { have (Pre.le_total o x x) }
  theorem le_refl_int (x : Int) : le preInt x x = true := by { have (le_refl preInt x) }
`)
	for _, name := range []string{"Pre.le_total", "preInt.le_total", "preInt.le_trans", "le_refl_int"} {
		if declNamed(md, name) == nil {
			t.Fatalf("no declaration %s", name)
		}
	}
}

func TestLawfulClassRejections(t *testing.T) {
	for _, tc := range []struct{ name, src, want string }{
		{"false law", `
  instance preBad : Pre Bool where
    le x y = false
`, "instance preBad does not satisfy the law le_total"},
		{"false law with its proof", `
  instance preBad : Pre Bool where
    le x y = x
    theorem le_total := by { omega }
`, "instance preBad does not satisfy the law le_total"},
		{"proof of no law", `
  instance preNat : Pre Nat where
    le x y = x ≤ y
    theorem le_refl := by { omega }
`, "le_refl is not a law of Pre"},
		{"law not declared", `
  theorem refl_bad [o : Pre a] (x : a) : le x x = true := by { have (Pre.le_refl o x) }
`, "Pre.le_refl is not a law"},
		{"law at a dictionary built outside an instance", `
  total fn forged : Pre Int = Pre.mk (fn (x : Int) (y : Int) => false)
`, "builds a value only as an instance's body"},
		{"class law with a proof", `
  class Q (a : Type) where
    q : a -> Bool
    @[law] theorem q_true (x : a) : q x = true := by { omega }
`, "a class law has no proof"},
	} {
		_, err := elaborateAndCheck(lawfulClassSource + tc.src)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: got %v, want an error containing %q", tc.name, err, tc.want)
		}
	}
}
