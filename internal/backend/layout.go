package backend

import "sort"

// layoutBlocks orders blocks for the encoder with Pettis–Hansen bottom-up
// chain formation ("Profile Guided Code Positioning", PLDI 1990) driven by
// static edge weights: block frequency from loop depth and coldness, times a
// branch probability from the Ball–Larus heuristics (a back edge is taken 7/8
// of the time, an edge into a cold block 1/64). Edges are visited by
// decreasing weight; an edge joins two chains when it links the tail of one to
// the head of another, so the hottest successor becomes the fall-through.
// A loop whose header tests the exit therefore ends up rotated: the body is
// laid out first and the test sits at the bottom with a single backward
// conditional branch per iteration. Chains are emitted entry first, then by
// first appearance in reverse postorder, with cold chains last.
// O(E log E).
func layoutBlocks(fn *Function, rep *Report) {
	n := len(fn.Blocks)
	if n < 2 {
		return
	}
	c := analyzeCFG(fn)
	type edge struct {
		from, to int
		weight   float64
	}
	var edges []edge
	for b := range n {
		if !c.reachable(b) {
			continue
		}
		freq := c.frequency(fn, b)
		succ := c.succ[b]
		probs := make([]float64, len(succ))
		total := 0.0
		for i, s := range succ {
			p := 1.0
			switch {
			case fn.Blocks[s].Cold && !fn.Blocks[b].Cold:
				p = 1.0 / 64
			case c.dominates(s, b):
				p = 7
			case c.loopOf[b] >= 0 && !c.inLoop(c.loopOf[b], s):
				p = 1.0 / 7
			}
			probs[i] = p
			total += p
		}
		for i, s := range succ {
			edges = append(edges, edge{b, s, freq * probs[i] / total})
		}
	}
	sort.SliceStable(edges, func(i, j int) bool { return edges[i].weight > edges[j].weight })
	chainOf := make([]int, n)
	chains := make([][]int, n)
	for b := range n {
		chainOf[b] = b
		chains[b] = []int{b}
	}
	for _, e := range edges {
		cf, ct := chainOf[e.from], chainOf[e.to]
		if cf == ct || e.to == 0 {
			continue
		}
		from, to := chains[cf], chains[ct]
		if from[len(from)-1] != e.from || to[0] != e.to {
			continue
		}
		chains[cf] = append(from, to...)
		for _, b := range to {
			chainOf[b] = cf
		}
		chains[ct] = nil
	}
	rank := func(chain []int) (bool, int) {
		cold := true
		first := n
		for _, b := range chain {
			if !fn.Blocks[b].Cold {
				cold = false
			}
			if o := c.order[b]; o >= 0 && o < first {
				first = o
			}
		}
		return cold, first
	}
	var order [][]int
	for i := range chains {
		if chains[i] != nil && chainOf[chains[i][0]] == i {
			order = append(order, chains[i])
		}
	}
	sort.SliceStable(order, func(i, j int) bool {
		if order[i][0] == 0 || order[j][0] == 0 {
			return order[i][0] == 0 && order[j][0] != 0
		}
		ci, fi := rank(order[i])
		cj, fj := rank(order[j])
		if ci != cj {
			return !ci
		}
		return fi < fj
	})
	out := make([]Block, 0, n)
	moved := 0
	for _, chain := range order {
		for _, b := range chain {
			if b != len(out) {
				moved++
			}
			out = append(out, fn.Blocks[b])
		}
	}
	fn.Blocks = out
	if moved > 0 {
		rep.BlocksReordered++
	}
}
