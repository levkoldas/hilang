package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

// A view passed to a call whose result cannot hold it stays inside the
// borrow; a result that can hold it (a closure in a data field, even when
// the data type never mentions View) or a call with effects lets it
// escape.
func TestBorrowEscapeFollowsResultTypes(t *testing.T) {
	const prelude = `module t::borrow where
  data Box where
    MkBox : (Int -> Int) -> Box
  total fn peek (v : View (Array Int)) : Int = 1
  total fn wrap (v : View (Array Int)) : Box = MkBox (fn (x : Int) => x + peek v)
  fn main : Int =
    let a = array_new 4 0 in
`
	cases := []struct {
		name, body string
		escapes    bool
	}{
		{"scalar result", "    let x = borrow a in { peek a } in\n    x\n", false},
		{"data holding a closure", "    let b = borrow a in { wrap a } in\n    0\n", true},
		{"closure in a constructor", "    let b = borrow a in { MkBox (fn (x : Int) => x + peek a) } in\n    0\n", true},
	}
	for _, c := range cases {
		src := []byte(prelude + c.body)
		_, err := Elaborate(src, hash.Bytes(src))
		switch {
		case c.escapes && (err == nil || !strings.Contains(err.Error(), "escapes its borrow")):
			t.Errorf("%s: want an escape error, got %v", c.name, err)
		case !c.escapes && err != nil:
			t.Errorf("%s: %v", c.name, err)
		}
	}
}
