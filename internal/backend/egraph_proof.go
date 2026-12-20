package backend

import (
	"fmt"
	"maps"
	"slices"
)

// Proof production for the e-graph, after Flatt, Coward, Willsey, Tatlock
// and Panchekha, "Small Proofs from Congruence Closure" (FMCAD 2022). Every
// union adds one edge to a proof forest beside the union-find, labelled by
// its justification: a set of rule claims, congruence (equal operator over
// pairwise equal operands) or constant folding. Any two nodes of one class
// are connected by the forest path through their nearest common ancestor;
// explain collects the claims along it, recursing into the operand pairs of
// congruence edges and the operand constants of fold edges. The certificate
// of an extraction is the union of the explanations of each original node
// against the node extraction chose for its class.

// just records a justification set of claim indices and returns its index.
func (g *egraph) just(claims ...int32) int32 {
	g.justs = append(g.justs, claims)
	return int32(len(g.justs) - 1)
}

// reroot makes a the root of its proof tree by reversing the edges on the
// path from a to the old root.
func (g *egraph) reroot(a int32) {
	prev, prevWhy := int32(-1), int32(0)
	for x := a; x >= 0; {
		next, why := g.proofNext[x], g.proofWhy[x]
		g.proofNext[x], g.proofWhy[x] = prev, prevWhy
		prev, prevWhy, x = x, why, next
	}
}

// explain returns the sorted claim indices proving node a ≡ node b (same
// class), memoized per pair: the proof-forest path through their nearest
// common ancestor; congruence edges recurse into operand pairs, fold edges
// add a fold claim (foldClaim). A pair already being explained contributes
// nothing on re-entry, which only drops claims, never adds wrong ones.
func (g *egraph) explain(a, b int32, memo map[[2]int32][]int32) []int32 {
	if a == b {
		return nil
	}
	key := [2]int32{min(a, b), max(a, b)}
	if out, ok := memo[key]; ok {
		return out
	}
	memo[key] = nil
	lca := commonProofAncestor(g.proofNext, a, b)
	if lca < 0 {
		panic(fmt.Sprintf("backend: explain: nodes %d and %d are not in one proof tree", a, b))
	}
	var out []int32
	for _, start := range [2]int32{a, b} {
		for x := start; x != lca; x = g.proofNext[x] {
			out = append(out, g.edgeClaims(x, g.proofNext[x], g.proofWhy[x], memo)...)
		}
	}
	slices.Sort(out)
	out = slices.Compact(out)
	memo[key] = out
	return out
}

// commonProofAncestor finds the intersection of two paths in the proof
// forest. Restarting each walk on the opposite path aligns their suffixes
// without a map or depth table. Disjoint paths meet at -1.
func commonProofAncestor(next []int32, a, b int32) int32 {
	x, y := a, b
	for x >= 0 && y >= 0 {
		// A nearby ancestor can be found without walking a long shared tail.
		if x == y || x == b {
			return x
		}
		if y == a {
			return y
		}
		x, y = next[x], next[y]
	}
	for x != y {
		if x < 0 {
			x = b
		} else {
			x = next[x]
		}
		if y < 0 {
			y = a
		} else {
			y = next[y]
		}
	}
	return x
}

// edgeClaims explains one proof-forest edge x—y.
func (g *egraph) edgeClaims(x, y, why int32, memo map[[2]int32][]int32) []int32 {
	switch {
	case why >= 0:
		return g.justs[why]
	case why == whyCongruence:
		nx := &g.nodes[x]
		ox, oy := g.orig[x], g.orig[y]
		if isCommutative(nx.op) && g.find(ox[0]) != g.find(oy[0]) {
			oy[0], oy[1] = oy[1], oy[0]
		}
		var out []int32
		for k := range nx.arity() {
			out = append(out, g.explain(ox[k], oy[k], memo)...)
		}
		return out
	}
	n := x
	if g.nodes[n].kind != egOp {
		n = y
	}
	o := g.orig[n]
	out := []int32{g.foldClaim(n)}
	for k := range 2 {
		v, _ := g.constOf(o[k])
		out = append(out, g.explain(o[k], g.hash[nodeKey(&egNode{kind: egConst, imm: v})], memo)...)
	}
	return out
}

// foldClaim appends (once per node) the claim that the constant-operand
// node n equals its folded constant: relation relFold, payload
// "<op> <a> <b> <result>" in decimal, re-checked by bv.EvalOp.
func (g *egraph) foldClaim(n int32) int32 {
	if c, ok := g.foldClaims[n]; ok {
		return c
	}
	nd := &g.nodes[n]
	va, _ := g.constOf(nd.kids[0])
	vb, _ := g.constOf(nd.kids[1])
	v, _ := evalOp(nd.op, va, vb)
	text := fmt.Sprintf("%s %d %d %d", nd.op, va, vb, v)
	g.claims = append(g.claims, ruleClaim{relation: relFold, lhs: []byte(text)})
	if g.foldClaims == nil {
		g.foldClaims = map[int32]int32{}
	}
	c := int32(len(g.claims) - 1)
	g.foldClaims[n] = c
	return c
}

// proofClasses is the needed classes plus the conditions the code reads
// only through a fused comparison (a branch on a comparison, a select whose
// condition is one): the elaborated code compares the chosen comparison's
// operands, so the original condition's explanation against that choice
// must certify the extraction too.
func (e *elaborator) proofClasses() map[int32]bool {
	classes := maps.Clone(e.needed)
	for b, c := range e.termClass {
		if e.fused[b] {
			classes[e.g.find(c)] = true
		}
	}
	for c := range e.needed {
		if nd := e.chosen(c); nd.kind == egOp && nd.op == OpSelect {
			if _, ok := e.fusedSet(nd.kids[0]); ok {
				classes[e.g.find(nd.kids[0])] = true
			}
		}
	}
	return classes
}

// extractionClaims returns the claims certifying the extraction e.best:
// for every original node whose class is in classes (all classes when nil),
// the explanation of that node against the extracted member, deduplicated.
func (e *elaborator) extractionClaims(classes map[int32]bool) []ruleClaim {
	g := e.g
	memo := map[[2]int32][]int32{}
	var idx []int32
	visit := func(n int32) {
		c := g.find(n)
		if classes != nil && !classes[c] {
			return
		}
		if int(c) < len(e.best) && e.best[c].node >= 0 {
			idx = append(idx, g.explain(n, e.best[c].node, memo)...)
		}
	}
	var inline [32]int
	keys := inline[:0]
	for _, m := range [2]map[int]int32{e.origNode, e.termNode} {
		keys = appendSortedKeys(keys, m)
		for _, k := range keys {
			visit(m[k])
		}
	}
	slices.Sort(idx)
	idx = slices.Compact(idx)
	out := make([]ruleClaim, len(idx))
	for i, c := range idx {
		out[i] = g.claims[c]
	}
	return out
}
