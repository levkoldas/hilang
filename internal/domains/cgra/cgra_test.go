package cgra

import "testing"

func chain(n int, class string) DFG {
	g := DFG{Decl: "k", Preds: make([][]int, n)}
	for i := range n {
		g.Nodes = append(g.Nodes, Node{Op: "op", Class: class})
		if i > 0 {
			g.Preds[i] = []int{i - 1}
		}
	}
	return g
}

func TestMapChainAtMinimumInterval(t *testing.T) {
	g := chain(6, "alu")
	m, mii, err := Map(DefaultArray, g)
	if err != nil {
		t.Fatal(err)
	}
	if mii != 1 || m.II != 1 {
		t.Fatalf("mii %d ii %d, want 1", mii, m.II)
	}
	if err := Verify(DefaultArray, g, m); err != nil {
		t.Fatal(err)
	}
}

func TestResourceBoundRaisesInterval(t *testing.T) {
	// 20 independent memory operations on 4 memory PEs need II >= 5.
	g := DFG{Decl: "k", Preds: make([][]int, 20)}
	for range 20 {
		g.Nodes = append(g.Nodes, Node{Op: "ld", Class: "mem"})
	}
	m, mii, err := Map(DefaultArray, g)
	if err != nil {
		t.Fatal(err)
	}
	if mii != 5 || m.II != 5 {
		t.Fatalf("mii %d ii %d, want 5", mii, m.II)
	}
	if err := Verify(DefaultArray, g, m); err != nil {
		t.Fatal(err)
	}
}

func TestExclusiveOperationsShareUnits(t *testing.T) {
	g := DFG{Decl: "k", Preds: make([][]int, 8)}
	for i := range 8 {
		g.Nodes = append(g.Nodes, Node{Op: "ld", Class: "mem", Arms: map[int]int{-1: 1 + i%2}})
	}
	if got := MII(DefaultArray, g); got != 1 {
		t.Fatalf("MII = %d, want 1 (4 then-loads and 4 else-loads share 4 units)", got)
	}
	m, _, err := Map(DefaultArray, g)
	if err != nil {
		t.Fatal(err)
	}
	if err := Verify(DefaultArray, g, m); err != nil {
		t.Fatal(err)
	}
	if len(SharedPairs(g, m)) != 4 {
		t.Fatalf("shared pairs %v, want 4", SharedPairs(g, m))
	}
}

func TestVerifyRejectsBrokenRoute(t *testing.T) {
	g := chain(2, "alu")
	m, _, err := Map(DefaultArray, g)
	if err != nil {
		t.Fatal(err)
	}
	m.Routes = nil
	if Verify(DefaultArray, g, m) == nil {
		t.Fatal("unrouted dependence accepted")
	}
}
