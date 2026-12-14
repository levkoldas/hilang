package vg

import (
	"encoding/binary"
	"slices"
)

// bisimUnion unions every pair of classes that are bisimilar in the
// quotient graph (Moore's partition refinement over all classes, labelled
// and linked as in bisimilar), so equal loops built separately for the two
// programs meet before the rules that need equal operands run. It only
// runs on graphs with a mu: without cycles, congruence already merges
// every bisimilar pair.
func (p *prover) bisimUnion() bool {
	n := len(p.nodes)
	hasMu := false
	for i := range p.nodes {
		if p.nodes[i].Op == "mu" {
			hasMu = true
			break
		}
	}
	if !hasMu {
		return false
	}
	rank := func(op string) int {
		switch op {
		case "const":
			return 0
		case "param":
			return 1
		}
		return 2
	}
	rep := make([]int32, n)
	for i := range rep {
		rep[i] = -1
	}
	var roots []int32
	for i := range p.nodes {
		r := p.find(int32(i))
		cur := rep[r]
		if cur < 0 {
			roots = append(roots, r)
		}
		if cur < 0 || rank(p.nodes[i].Op) < rank(p.nodes[cur].Op) {
			rep[r] = int32(i)
		}
	}
	// Initial blocks by label.
	block := make([]int32, n)
	ids := map[string]int32{}
	var label []byte
	for _, r := range roots {
		label = appendBisimLabel(label[:0], &p.nodes[rep[r]])
		id, ok := ids[string(label)]
		if !ok {
			id = int32(len(ids))
			ids[string(label)] = id
		}
		block[r] = id
	}
	blocks := len(ids)
	next := make([]int32, n)
	var key []byte
	for {
		clear(ids)
		for _, r := range roots {
			nd := &p.nodes[rep[r]]
			key = binary.AppendUvarint(key[:0], uint64(block[r]))
			kids := make([]int32, len(nd.Kids))
			for k, kid := range nd.Kids {
				kids[k] = block[p.find(kid)]
			}
			if c := commutedPair(nd.Op, len(kids)); c >= 0 && kids[c+1] < kids[c] {
				kids[c], kids[c+1] = kids[c+1], kids[c]
			}
			if nd.Op == "choice" {
				sortChoicePairs(kids)
			}
			for _, k := range kids {
				key = binary.AppendUvarint(key, uint64(k))
			}
			id, ok := ids[string(key)]
			if !ok {
				id = int32(len(ids))
				ids[string(key)] = id
			}
			next[r] = id
		}
		stable := len(ids) == blocks
		blocks = len(ids)
		for _, r := range roots {
			block[r] = next[r]
		}
		if stable {
			break
		}
	}
	first := make([]int32, blocks)
	for i := range first {
		first[i] = -1
	}
	changed := false
	slices.Sort(roots)
	for _, r := range roots {
		if f := first[block[r]]; f < 0 {
			first[block[r]] = r
		} else {
			changed = p.union(f, r) || changed
		}
	}
	return changed
}
