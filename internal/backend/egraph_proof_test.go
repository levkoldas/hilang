package backend

import (
	"slices"
	"testing"
)

// TestExplainRewrittenNode explains (a*2)+0 against its extracted form:
// the proof must name the rules that justify it, and every claim must
// re-check.
func TestExplainRewrittenNode(t *testing.T) {
	g := newEgraph(X86_64, nil)
	a := g.leaf(0)
	mul := g.opNode(OpMul, a, g.konst(2))
	add := g.opNode(OpAdd, g.find(mul), g.konst(0))
	if _, ok := g.saturate(egMaxIters); !ok {
		t.Fatal("not saturated")
	}
	live := make([]bool, len(g.nodes))
	for i := range live {
		live[i] = true
	}
	best := g.extract(live, []int32{add})
	chosen := best[g.find(add)].node
	if chosen == add {
		t.Fatalf("extraction kept the original node %d", add)
	}
	idx := g.explain(add, chosen, map[[2]int32][]int32{})
	if len(idx) == 0 {
		t.Fatal("empty explanation of a rewritten node")
	}
	var rep Report
	v := PassValidation{Pass: "explain"}
	for _, c := range idx {
		v.claim(g.claims[c].relation, g.claims[c].payload())
	}
	rep.Validation = append(rep.Validation, v)
	verifyClaims(t, &rep)
}

// TestExplainFold explains a constant-folded node by a fold claim.
func TestExplainFold(t *testing.T) {
	g := newEgraph(X86_64, nil)
	add := g.opNode(OpAdd, g.konst(2), g.konst(3))
	five := g.konstNode(5)
	idx := g.explain(add, five, map[[2]int32][]int32{})
	if len(idx) != 1 || g.claims[idx[0]].relation != relFold || string(g.claims[idx[0]].lhs) != "add 2 3 5" {
		t.Fatalf("explanation %v", idx)
	}
}

func TestExplainExcludesSharedAncestorTail(t *testing.T) {
	// The paths from 0 and 3 meet at 4 at different depths. The
	// justification of 4 -> 5 is not needed to prove 0 == 3.
	g := &egraph{
		proofNext: []int32{1, 2, 4, 4, 5, -1},
		proofWhy:  []int32{0, 1, 2, 3, 4, 0},
		justs:     [][]int32{{1, 2}, {2}, {3}, {4}, {9}},
	}
	for _, ab := range [][2]int32{{0, 3}, {3, 0}} {
		got := g.explain(ab[0], ab[1], make(map[[2]int32][]int32))
		if want := []int32{1, 2, 3, 4}; !slices.Equal(got, want) {
			t.Errorf("proof %v: selected claims %v, want %v", ab, got, want)
		}
	}
}

// TestCompactKeepsClassesSound compacts a saturated graph to a small
// budget: every kept class's members still evaluate equal, the function's
// classes survive, and the compacted proofs still explain each member.
func TestCompactKeepsClassesSound(t *testing.T) {
	g := newEgraph(X86_64, nil)
	x, y := g.leaf(0), g.leaf(1)
	e := &elaborator{g: g, classOf: map[int]int32{}, termClass: map[int]int32{},
		origNode: map[int]int32{}, termNode: map[int]int32{}, origName: map[int32][]int{}}
	for i := range 40 {
		n := g.opNode(OpMul, g.op(OpAdd, x, g.konst(uint64(i))), g.konst(uint64(2+i%5)))
		m := g.opNode(OpSub, g.find(n), g.op(OpShl, y, g.konst(uint64(i%3))))
		if i%10 == 0 {
			e.classOf[100+i] = g.find(m)
			e.origNode[100+i] = m
		}
	}
	g.saturate(egMaxIters)
	ng := e.compact(len(g.nodes) / 2)
	if len(ng.nodes) >= len(g.nodes) {
		t.Fatalf("compacted %d nodes to %d", len(g.nodes), len(ng.nodes))
	}
	for _, vec := range [][2]uint64{{0, 0}, {1, 2}, {^uint64(0), 7}, {1 << 63, 3}, {12345, 678}, {5, 1 << 40}, {0x5555, 0xaaaa}, {9, 9}} {
		val := make([]uint64, len(ng.nodes))
		for i, n := range ng.nodes {
			switch n.kind {
			case egConst:
				val[i] = n.imm
			case egLeaf:
				val[i] = vec[n.imm]
			}
		}
		// Operands precede users, so one pass in id order evaluates
		// every node over its operand classes' roots.
		for i, n := range ng.nodes {
			if n.kind != egOp {
				continue
			}
			o := ng.orig[i]
			if n.op == OpSelect {
				if val[o[0]] != 0 {
					val[i] = val[o[1]]
				} else {
					val[i] = val[o[2]]
				}
				continue
			}
			v, ok := evalOp(n.op, val[o[0]], val[o[1]])
			if !ok {
				t.Fatalf("node %d traps", i)
			}
			val[i] = v
		}
		for i := range ng.nodes {
			if r := ng.find(int32(i)); val[i] != val[r] {
				t.Fatalf("on %v node %d = %d but its class root %d = %d", vec, i, val[i], r, val[r])
			}
		}
	}
	for reg, n := range e.origNode {
		if ng.find(n) != e.classOf[reg] {
			t.Fatalf("register %d: node %d left its class", reg, n)
		}
	}
	memo := map[[2]int32][]int32{}
	for i := range ng.nodes {
		ng.explain(int32(i), ng.find(int32(i)), memo)
	}
}
