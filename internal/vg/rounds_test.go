package vg

import (
	"encoding/binary"
	"os"
	"slices"
	"testing"
)

// fixture reads testdata/name: an encoded graph and its two roots, as
// unsigned varints.
func fixture(t *testing.T, name string) (*Graph, int32, int32) {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	g, rest, err := Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	ra, n := binary.Uvarint(rest)
	rb, _ := binary.Uvarint(rest[n:])
	return g, int32(ra), int32(rb)
}

// loopNest is testdata/loopnest_machine.vg: the allocated MIR (root a)
// and the lifted x86-64 machine code (root b, every lifted node after a)
// of polyhedral.hi's main, a depth-3 loop nest whose innermost loop keeps
// its state in spill slots.
func loopNest(t *testing.T) (*Graph, int32, int32) {
	t.Helper()
	return fixture(t, "loopnest_machine.vg")
}

func TestProveLoopNest(t *testing.T) {
	g, a, b := loopNest(t)
	if ok, st := ProveWithStats(g, a, b, 1<<16); !ok {
		t.Fatalf("loop nest not proved: %+v", st)
	}
}

// Normalization runs to its fixpoint, not a fixed number of rounds: a
// loop whose trip count is the result of another loop unfolds one
// iteration per round, the first loop's 10, then the second's 10, and
// only then meets its straight-line iterations.
func TestProveRunsRulesToFixpoint(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	exit := func(k, bound int32) int32 { return bin("xor", bin("setlt", k, bound), c(1)) }
	counter := func() int32 {
		k := g.Placeholder("mu", 1, "")
		g.Patch(k, []int32{c(0), bin("add", k, c(1))})
		return k
	}
	x := g.Add(Node{Op: "param"})
	// The first loop leaves at j = 10 and yields its other counter m.
	j, m := counter(), counter()
	bound := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit(j, c(10)), m}})
	// The second runs acc ← acc·3 ⊕ k for k below that bound.
	k := counter()
	acc := g.Placeholder("mu", 1, "")
	g.Patch(acc, []int32{x, bin("xor", bin("mul", acc, c(3)), k)})
	a := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit(k, bound), acc}})
	s := x
	for i := range uint64(10) {
		s = bin("xor", bin("mul", s, c(3)), c(i))
	}
	ok, st := ProveWithStats(g, a, s, 1<<16)
	if !ok {
		t.Fatalf("chained loops not proved equal to their iterations: %+v", st)
	}
	if st.Rounds <= 16 {
		t.Fatalf("proved in %d rounds; the case needs more than 16", st.Rounds)
	}
	if ok, _ := ProveWithStats(g, a, bin("add", s, c(1)), 1<<16); ok {
		t.Fatal("chained loops proved equal to their iterations plus one")
	}
}

// The same lifted code with one loop bound changed (a constant only the
// lifted side reads replaced by its successor) is not equal.
func TestProveLoopNestRejectsChangedBound(t *testing.T) {
	g, a, b := loopNest(t)
	bad := &Graph{Nodes: slices.Clone(g.Nodes)}
	changed := false
	for i := a + 1; i <= b && !changed; i++ {
		for k, kid := range bad.Nodes[i].Kids {
			if kid <= a && bad.Nodes[kid].Op == "const" && bad.Nodes[kid].Imm == 64 {
				kids := slices.Clone(bad.Nodes[i].Kids)
				kids[k] = int32(len(bad.Nodes))
				bad.Nodes = append(bad.Nodes, Node{Op: "const", Imm: 65})
				bad.Nodes[i].Kids = kids
				changed = true
				break
			}
		}
	}
	if !changed {
		t.Fatal("no lifted use of the bound 64")
	}
	if ok, _ := ProveWithStats(bad, a, b, 1<<16); ok {
		t.Fatal("loop nest with a changed bound proved")
	}
}

// stagedMemory is testdata/staged_memory.vg: systems_format.hi's main
// before and after the memory pass replaced a load from a fresh pair by
// the value stored into it (roots a and b). The gamma rules exhaust the
// budget on its trap choices before the forwarding meets; the retry runs
// the other rules alone first.
func stagedMemory(t *testing.T) (*Graph, int32, int32) {
	t.Helper()
	return fixture(t, "staged_memory.vg")
}

func TestProveRetriesWithoutGammaRules(t *testing.T) {
	g, a, b := stagedMemory(t)
	if ok, st := ProveWithStats(g, a, b, 1<<16); !ok {
		t.Fatalf("staged memory change not proved: %+v", st)
	}
	// The after side returning its value plus one is not equal: main
	// takes no parameters, so the rules may evaluate it to its outcome.
	bad, bb := outcomePlusOne(t, g, b)
	if ok, _ := ProveWithStats(bad, a, bb, 1<<16); ok {
		t.Fatal("staged memory change proved equal to its value plus one")
	}
}

// testdata/equals_aarch64.vg is std::string::equals: the MIR (root a)
// indexes both strings by a counter, the AArch64 code llc made of it
// (root b) advances two byte pointers beside the counter and tests
// ¬(¬a ∨ ¬b) where the MIR tests a ∧ b (De Morgan's law, booleans). The
// lifted test changed to ¬(¬a ∧ ¬b), a ∨ b, is refused.
func TestProveStringEqualsAArch64(t *testing.T) {
	g, a, b := fixture(t, "equals_aarch64.vg")
	if ok, st := ProveWithStats(g, a, b, 1<<16); !ok {
		t.Fatalf("std::string::equals not proved: %+v", st)
	}
	bad := &Graph{Nodes: slices.Clone(g.Nodes)}
	changed := false
	for i := a + 1; i <= b; i++ {
		if nd := &bad.Nodes[i]; nd.Op == "or" && len(nd.Kids) == 2 && bad.Nodes[nd.Kids[0]].Op == "xor" && bad.Nodes[nd.Kids[1]].Op == "xor" {
			nd.Op = "and"
			changed = true
		}
	}
	if !changed {
		t.Fatal("no lifted disjunction of two negations")
	}
	if ok, _ := ProveWithStats(bad, a, b, 1<<16); ok {
		t.Fatal("std::string::equals proved with its test changed to a disjunction")
	}
}

// outcomePlusOne returns g with a new outcome of outcome b's kind and
// world and its value plus one, and the new root.
func outcomePlusOne(t *testing.T, g *Graph, b int32) (*Graph, int32) {
	t.Helper()
	out := g.Nodes[b]
	if out.Op != "outcome" || len(out.Kids) != 3 {
		t.Fatalf("root %d is %s, not an outcome", b, out.Op)
	}
	bad := &Graph{Nodes: slices.Clone(g.Nodes)}
	one := bad.Add(Node{Op: "const", Imm: 1})
	v := bad.Add(Node{Op: "add", Kids: []int32{out.Kids[1], one}})
	return bad, bad.Add(Node{Op: "outcome", Kids: []int32{out.Kids[0], v, out.Kids[2]}})
}

// testdata/collections_machine.vg is stdlib_collections.hi's main: the
// allocated MIR (root a) and its lifted x86-64 code (root b), 8918 nodes
// wired alike. They are bisimilar as loaded; the rules' first round
// parted them, and the graph outgrew the budget before they met again.
func TestProveCollectionsMachine(t *testing.T) {
	g, a, b := fixture(t, "collections_machine.vg")
	if ok, st := ProveWithStats(g, a, b, 1<<16); !ok {
		t.Fatalf("collections main not proved: %+v", st)
	}
	bad, bb := outcomePlusOne(t, g, b)
	if ok, _ := ProveWithStats(bad, a, bb, 1<<16); ok {
		t.Fatal("collections main proved equal to its value plus one")
	}
}
