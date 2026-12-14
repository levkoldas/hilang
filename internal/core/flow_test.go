package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

func checkSource(src string) error {
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return err
	}
	return Check(m)
}

func TestFlowNoninterference(t *testing.T) {
	const head = "module t::f where\n  effect Log { emit : Int -> Int }\n"
	cases := []struct {
		body, want string
	}{
		// Explicit flow of the secret into the public result.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : secret ⇒ result : public }\n    = x + y\n", "the result is secret"},
		// Implicit flow: the branch on x decides the result.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : secret ⇒ result : public }\n    = if x ≤ 0 then 1 else y\n", "the result is secret"},
		// Implicit flow into an effect performed under a secret branch.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : secret ⇒ Log.emit : public }\n    = if x ≤ 0 then perform emit(1) else 0\n", "emit receives secret"},
		// Only the public input reaches the result: accepted.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : secret ⇒ result : public }\n    = let z = x + 1 in y\n", ""},
		// Secret to a secret sink is allowed.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : secret ⇒ result : secret }\n    = x + y\n", ""},
	}
	for _, c := range cases {
		err := checkSource(head + c.body)
		if c.want == "" && err != nil {
			t.Fatalf("%s: rejected: %v", c.body, err)
		}
		if c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Fatalf("%s: expected %q, got %v", c.body, c.want, err)
		}
	}
}
