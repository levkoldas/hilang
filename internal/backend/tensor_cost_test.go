package backend

import (
	"maps"
	"testing"
)

// At a point, (A·B)·C with inner dimensions 64 costs 64 multiply-adds of
// the outer product, each evaluating one element of A·B: 64·(1+64).
func TestPointCostNestedProduct(t *testing.T) {
	g := &tgraph{hash: map[tnode]int32{}}
	leaf := func(i int) int32 {
		id := g.add(tnode{op: tLeaf, leaf: i})
		g.rows[id], g.cols[id] = g.newDim(64, true), g.newDim(64, true)
		return id
	}
	a, b, c := leaf(0), leaf(1), leaf(2)
	root := g.add(tnode{op: tMul, kids: [2]int32{g.add(tnode{op: tMul, kids: [2]int32{a, b}}), c}})
	g.saturate()
	choice := g.extract(root, true)
	g.point = true
	best := map[int32]tchoice{}
	var cost func(cl int32) tcost
	cost = func(cl int32) tcost {
		cl = g.find(cl)
		if ch, ok := best[cl]; ok {
			return ch.cost
		}
		n := choice[cl]
		nd := g.nodes[n]
		if nd.op >= tAdd {
			cost(nd.kids[0])
			if nd.op != tT {
				cost(nd.kids[1])
			}
		}
		tc, ok := g.treeCost(int(n), best)
		if !ok {
			t.Fatalf("class %d: operand without a choice", cl)
		}
		best[cl] = tchoice{tc, n}
		return tc
	}
	if op := g.nodes[choice[g.find(root)]].op; op != tMul {
		t.Fatalf("root extracted as op %d, want a product", op)
	}
	if got, want := cost(root), (tcost{"": 4160}); !maps.Equal(got, want) {
		t.Fatalf("point cost %v, want %v", got, want)
	}
}
