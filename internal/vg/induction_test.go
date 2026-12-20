package vg

import "testing"

// strengthReduced builds base + i at the exit of a counted loop (root
// a) and, in the same loop, a pointer from base advanced by stride each
// iteration (root b): equal exactly when the stride is the counter's.
func strengthReduced(stride uint64) (*Graph, int32, int32) {
	g := &Graph{}
	base := g.Add(Node{Op: "param", Imm: 0})
	n := g.Add(Node{Op: "param", Imm: 1})
	zero := g.Add(Node{Op: "const", Imm: 0})
	one := g.Add(Node{Op: "const", Imm: 1})
	step := g.Add(Node{Op: "const", Imm: stride})
	i := g.Placeholder("mu", 1, "")
	g.Patch(i, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{i, one}})})
	exit := g.Add(Node{Op: "seteq", Kids: []int32{i, n}})
	a := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, g.Add(Node{Op: "add", Kids: []int32{base, i}})}})
	ptr := g.Placeholder("mu", 1, "")
	g.Patch(ptr, []int32{base, g.Add(Node{Op: "add", Kids: []int32{ptr, step}})})
	b := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, ptr}})
	return g, a, b
}

// A pointer induction variable meets the base plus the counter it
// replaced, and one advancing by another stride does not.
func TestProveStrengthReducedPointer(t *testing.T) {
	g, a, b := strengthReduced(1)
	if !Prove(g, a, b, 1<<12) {
		t.Fatal("pointer advanced by the counter's stride not proved equal to base + counter")
	}
	g, a, b = strengthReduced(2)
	if Prove(g, a, b, 1<<12) {
		t.Fatal("pointer advanced by 2 proved equal to base + counter")
	}
}

// singleTrip builds the exits x and y of two loops that run once, adding
// a = addend(g, 0) and b = addend(g, 1) to 0: x is a and y is b. The
// exits come first in node order, so with no constant or parameter in
// its class an exit is the first member of a's class, and its loop's
// next value reads that class again.
func singleTrip(addend func(g *Graph, k uint64) int32) (g *Graph, x, y, a, b int32) {
	g = &Graph{}
	zero := g.Add(Node{Op: "const", Imm: 0})
	one := g.Add(Node{Op: "const", Imm: 1})
	i := g.Placeholder("mu", 1, "")
	g.Patch(i, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{i, one}})})
	exit := g.Add(Node{Op: "xor", Kids: []int32{g.Add(Node{Op: "setlt", Kids: []int32{i, one}}), one}})
	s, u := g.Placeholder("mu", 1, ""), g.Placeholder("mu", 1, "")
	x = g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, s}})
	y = g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, u}})
	a, b = addend(g, 0), addend(g, 1)
	g.Patch(s, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{s, a}})})
	g.Patch(u, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{u, b}})})
	return g, x, y, a, b
}

// A cycle from a value outside a loop through the loop's exit and next
// value back to it does not descend: the exit of a single-trip sum of a
// is a, and of b is b, and that cycle does not make a and b equal —
// whether the search compares all members (a parameter), the
// representatives (a product, whose class's first member is the exit),
// or bisimulation unions the classes during normalization (another
// loop's exit).
func TestProveRefusesUndescendingCycles(t *testing.T) {
	param := func(g *Graph, k uint64) int32 { return g.Add(Node{Op: "param", Imm: k}) }
	for _, tc := range []struct {
		name   string
		addend func(g *Graph, k uint64) int32
	}{
		{"param", param},
		{"product", func(g *Graph, k uint64) int32 {
			return g.Add(Node{Op: "mul", Kids: []int32{param(g, k), param(g, 2)}})
		}},
		{"loop", func(g *Graph, k uint64) int32 {
			one := g.Add(Node{Op: "const", Imm: 1})
			j := g.Placeholder("mu", 1, "")
			g.Patch(j, []int32{g.Add(Node{Op: "const", Imm: 0}), g.Add(Node{Op: "add", Kids: []int32{j, one}})})
			exit := g.Add(Node{Op: "xor", Kids: []int32{g.Add(Node{Op: "setlt", Kids: []int32{j, param(g, 3)}}), one}})
			m := g.Placeholder("mu", 1, "")
			g.Patch(m, []int32{param(g, k), g.Add(Node{Op: "mul", Kids: []int32{m, param(g, 2)}})})
			return g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, m}})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, x, y, a, b := singleTrip(tc.addend)
			if !Prove(g, x, a, 1<<12) || !Prove(g, y, b, 1<<12) {
				t.Fatal("single-trip sum not unfolded to its addend")
			}
			if Prove(g, x, y, 1<<12) {
				t.Fatal("single-trip sums of different addends proved equal")
			}
			if Prove(g, a, b, 1<<12) {
				t.Fatal("different addends proved equal")
			}
		})
	}
}

// rotated builds the exit of a loop summing k + m over k <s n (root a) and
// the loop as llc rotates it (root b): a guard n <s guard that leaves
// with skip, else a loop testing its exit after the body. shiftExit
// tests k + 1 <s n there, else k <s n; shiftValue leaves with the sum
// the body computed, else the sum it started from.
func rotated(guard, skip uint64, shiftExit, shiftValue bool) (*Graph, int32, int32) {
	g := &Graph{}
	m := g.Add(Node{Op: "param", Imm: 0})
	n := g.Add(Node{Op: "param", Imm: 1})
	zero := g.Add(Node{Op: "const", Imm: 0})
	one := g.Add(Node{Op: "const", Imm: 1})
	not := func(x int32) int32 { return g.Add(Node{Op: "xor", Kids: []int32{x, one}}) }
	k := g.Placeholder("mu", 1, "")
	g.Patch(k, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{k, one}})})
	s := g.Placeholder("mu", 1, "")
	g.Patch(s, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{s, g.Add(Node{Op: "add", Kids: []int32{k, m}})}})})
	a := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{not(g.Add(Node{Op: "setlt", Kids: []int32{k, n}})), s}})
	j := g.Placeholder("mu", 1, "")
	next := g.Add(Node{Op: "add", Kids: []int32{j, one}})
	g.Patch(j, []int32{zero, next})
	t := g.Placeholder("mu", 1, "")
	body := g.Add(Node{Op: "add", Kids: []int32{t, g.Add(Node{Op: "add", Kids: []int32{j, m}})}})
	g.Patch(t, []int32{zero, body})
	exit, value := j, t
	if shiftExit {
		exit = next
	}
	if shiftValue {
		value = body
	}
	e := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{not(g.Add(Node{Op: "setlt", Kids: []int32{exit, n}})), value}})
	test := g.Add(Node{Op: "setlt", Kids: []int32{n, g.Add(Node{Op: "const", Imm: guard})}})
	b := g.Add(Node{Op: "gamma", Kids: []int32{test, g.Add(Node{Op: "const", Imm: skip}), e}})
	return g, a, b
}

// A rotated loop — guarded by the first exit test, testing the next
// iteration's after the body and leaving with the body's value — meets
// the loop it came from; a wrong guard bound or guard value, or an exit
// test or value one iteration off, does not.
func TestProveRotatedLoop(t *testing.T) {
	if g, a, b := rotated(1, 0, true, true); !Prove(g, a, b, 1<<12) {
		t.Fatal("rotated loop not proved equal to the loop")
	}
	for _, tc := range []struct {
		name              string
		guard, skip       uint64
		shiftExit, shiftV bool
	}{
		{"guard bound", 2, 0, true, true},
		{"guard value", 1, 1, true, true},
		{"exit test not shifted", 1, 0, false, true},
		{"value not shifted", 1, 0, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if g, a, b := rotated(tc.guard, tc.skip, tc.shiftExit, tc.shiftV); Prove(g, a, b, 1<<12) {
				t.Fatal("proved equal to the loop")
			}
		})
	}
}

// pointerLoop builds the exit of a loop advancing p = mu(base + start;
// p + 8) until p = base + 32 (root a), base an unknown address, and
// base + want (root b).
func pointerLoop(start, want uint64) (*Graph, int32, int32) {
	g := &Graph{}
	base := g.Add(Node{Op: "param", Imm: 0})
	at := func(k uint64) int32 {
		return g.Add(Node{Op: "add", Kids: []int32{base, g.Add(Node{Op: "const", Imm: k})}})
	}
	p := g.Placeholder("mu", 1, "")
	g.Patch(p, []int32{at(start), g.Add(Node{Op: "add", Kids: []int32{p, g.Add(Node{Op: "const", Imm: 8})}})})
	a := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{g.Add(Node{Op: "seteq", Kids: []int32{p, at(32)}}), p}})
	return g, a, at(want)
}

// A loop advancing a pointer from an unknown address to that address
// plus a constant (llc's counted loop after strength reduction) has a
// trip count: it unfolds to its exit's address. Its exit is no other
// address, and a loop whose pointer steps over the end never leaves.
func TestProvePointerLoopTripCount(t *testing.T) {
	if g, a, b := pointerLoop(0, 32); !Prove(g, a, b, 1<<12) {
		t.Fatal("pointer loop not unfolded to base + 32")
	}
	if g, a, b := pointerLoop(0, 40); Prove(g, a, b, 1<<12) {
		t.Fatal("pointer loop proved to leave at base + 40")
	}
	if g, a, b := pointerLoop(4, 36); Prove(g, a, b, 1<<12) {
		t.Fatal("pointer loop stepping over its end proved to leave")
	}
}
