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
	const head = "module t::f where\n  effect Log { emit : Int -> Int }\n  data Pt where\n    MkPt : (lo : Int) -> (hi : Int) -> Pt\n"
	cases := []struct {
		body, want string
	}{
		// Explicit flow of the secret into the public result.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Public }\n    = x + y\n", "result is Secret"},
		// Implicit flow: the branch on x decides the result.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Public }\n    = if x ≤ 0 then 1 else y\n", "result is Secret"},
		// Implicit flow into an effect performed under a secret branch.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ Log.emit : Public }\n    = if x ≤ 0 then perform emit(1) else 0\n", "emit receives Secret"},
		// Only the public input reaches the result: accepted.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Public }\n    = let z = x + 1 in y\n", ""},
		// Secret to a secret sink is allowed.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Secret }\n    = x + y\n", ""},
		// Components of a tuple result are separate sinks.
		{"  total fn f (x : Int) (y : Int) : Int ** Int\n    flow { x : Secret ⇒ result.1 : Public }\n    = (y, x)\n", ""},
		{"  total fn f (x : Int) (y : Int) : Int ** Int\n    flow { x : Secret ⇒ result.2 : Public }\n    = (y, x)\n", "result.2 is Secret"},
		// A projection of a tuple keeps the component's label.
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Public }\n    = let p = (y, x) in p.1\n", ""},
		// Constructor fields are sinks by name; matching keeps the labels.
		{"  total fn f (x : Int) (y : Int) : Pt\n    flow { x : Secret ⇒ result.lo : Public }\n    = MkPt y x\n", ""},
		{"  total fn f (x : Int) (y : Int) : Pt\n    flow { x : Secret ⇒ result.hi : Public }\n    = MkPt y x\n", "result.hi is Secret"},
		{"  total fn f (x : Int) (y : Int) : Int\n    flow { x : Secret ⇒ result : Public }\n    = match MkPt y x with\n      | MkPt a b => a\n", ""},
		// Labels are the lattice's; unknown labels and sinks are errors.
		{"  total fn f (x : Int) : Int\n    flow { x : secret ⇒ result : Public }\n    = x\n", "unknown label"},
		{"  total fn f (x : Int) : Int\n    flow { x : Secret ⇒ log : Public }\n    = x\n", "neither the result"},
		{"  total fn f (x : Int) : Int\n    flow { x : Secret ⇒ result.lo : Public }\n    = x\n", "not a component"},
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

// The lattice's joins are least upper bounds, its bottom flows anywhere,
// and a declaration that is not a lattice is refused.
func TestSecLattice(t *testing.T) {
	l := newSecLattice([]string{"L", "A", "B", "H"}, [][2]string{{"L", "A"}, {"L", "B"}, {"A", "H"}, {"B", "H"}})
	a, b, h := l.index["A"], l.index["B"], l.index["H"]
	if got := l.join(a, b); got != h {
		t.Fatalf("A ⊔ B = %s, want H", l.names[got])
	}
	if l.flowsTo(a, b) || l.flowsTo(h, a) || !l.flowsTo(l.bot, h) {
		t.Fatalf("order of the diamond is wrong: %s", l)
	}
	defer func() {
		if recover() == nil {
			t.Fatal("two maximal labels without a join were accepted")
		}
	}()
	newSecLattice([]string{"L", "A", "B"}, [][2]string{{"L", "A"}, {"L", "B"}})
}
