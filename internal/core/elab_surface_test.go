package core

import (
	"strings"
	"testing"
)

func TestSurfaceFormsElaborate(t *testing.T) {
	for name, tc := range map[string]struct {
		src  string
		fail string // expected error text, "" when the module checks
	}{
		"block with let, bind and sequencing": {src: `module t::block where
  effect Counter { get : Int -> Int; inc : Int -> Int }
  total fn f (n : Int) : Int
    =
      let a = n + 1
      let b ← perform get(a)
      perform inc(b)
      pure (a + b)
`},
		"data parameter telescope in constructor types": {src: `module t::tele where
  data Box (a : Type) where
    MkBox : a -> Box a
  total fn unbox (b : Box Int) : Int = 0
`},
		"index terms in type arguments": {src: `module t::idx where
  data Vect (n : Nat) (a : Type) where
    Nil : Vect 0 a
    Cons : a -> Vect n a -> Vect (n + 1) a
`},
		"a type cannot be added to a term": {src: `module t::bad where
  data V (n : Nat) where
    Mk : V (n + Int)
`, fail: "adds a term to a type"},
	} {
		err := checkSource(tc.src)
		switch {
		case tc.fail == "" && err != nil:
			t.Fatalf("%s: %v", name, err)
		case tc.fail != "" && (err == nil || !strings.Contains(err.Error(), tc.fail)):
			t.Fatalf("%s: got %v, want an error containing %q", name, err, tc.fail)
		}
	}
}
