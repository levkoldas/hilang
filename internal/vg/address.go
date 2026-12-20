package vg

import "slices"

// Address rules: a memory access names its address as a base and an
// index, and two programs may split one address differently (a compiler
// folds a constant displacement into a base register, or swaps the two
// registers of a byte address). Each rule adds the access over a
// canonical split of the same address and unions it with the original,
// so accesses of one address over one world meet by congruence.
//
//   - Word access (load, store: the word at base + 8·index): the base is
//     normalized as wordAddress does, constant multiples of 8 added to it
//     moving into the index, so load(w, b + 8c, i) is load(w, b, i + c).
//   - Byte access (loadb, storeb: the byte at base + index): the address
//     is the sum, loadb(w, b, i) is loadb(w, b + i, 0), and ring
//     normalization meets sums written in any order.
//   - Scaled index: a word access whose base is x + 8·z (a pointer a loop
//     advances, met with a base plus a scaled counter by mu introduction)
//     is the access at base x and index z + i. The rules that place an
//     access in a block read the block off its base (outsideBlock), so z
//     must carry no pointer (pointerFree): x + 8·z then derives from
//     exactly the blocks x does.

// canonicalWord applies the word-access rule to load or store id.
func (p *prover) canonicalWord(id int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	nd := &p.nodes[id]
	k := nd.Kids
	a := p.wordAddress(k[1], k[2], members, constOf)
	if a.base == p.find(k[1]) {
		return false // the base is already canonical
	}
	var index int32
	switch {
	case a.index < 0:
		c, ok := p.addNode("const", a.off, "", nil)
		if !ok {
			return false
		}
		index = c
	case a.off == 0:
		index = a.index
	default:
		c, ok := p.addNode("const", a.off, "", nil)
		if !ok {
			return false
		}
		if index, ok = p.addNode("add", 0, "", []int32{a.index, c}); !ok {
			return false
		}
	}
	return p.rewriteAddress(id, a.base, index)
}

// canonicalByte applies the byte-access rule to loadb or storeb id.
func (p *prover) canonicalByte(id int32, constOf func(int32) (uint64, bool)) bool {
	k := p.nodes[id].Kids
	if v, ok := constOf(k[2]); ok && v == 0 {
		return false
	}
	sum, ok := p.addNode("add", 0, "", []int32{k[1], k[2]})
	if !ok {
		return false
	}
	zero, ok := p.addNode("const", 0, "", nil)
	return ok && p.rewriteAddress(id, sum, zero)
}

// rewriteAddress adds access id over base and index and unions the two.
func (p *prover) rewriteAddress(id, base, index int32) bool {
	nd := &p.nodes[id]
	kids := make([]int32, len(nd.Kids))
	copy(kids, nd.Kids)
	kids[1], kids[2] = base, index
	n, ok := p.addNode(nd.Op, nd.Imm, nd.Text, kids)
	return ok && p.union(id, n)
}

// scaledWord applies the scaled-index rule to load or store id: when a
// member of the base's class is x + 8·z (mul by 8 or shl by 3, either
// operand order) with z pointer-free, the access is the one at base x
// and index z + i.
func (p *prover) scaledWord(id int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	k := p.nodes[id].Kids
	x, z, ok := p.scaledBase(members, k[1], constOf)
	if !ok {
		return false
	}
	index := z
	if v, ok := constOf(k[2]); !ok || v != 0 {
		var ok bool
		if index, ok = p.addNode("add", 0, "", []int32{z, k[2]}); !ok {
			return false
		}
	}
	return p.rewriteAddress(id, x, index)
}

// scaledBase returns x and z when the first member of class b that is
// a sum with a pointer-free scaled operand is x + 8·z (either operand
// order). Like scaled, it is reused per class root until the next union.
func (p *prover) scaledBase(members *classMembers, b int32, constOf func(int32) (uint64, bool)) (x, z int32, found bool) {
	root := p.find(b)
	memo := members == &p.classes
	if memo {
		if v, aux, known := p.scaledBases.get(root, p.unions); known {
			return v - 1, int32(aux), v > 0
		}
	}
	_, found = p.memberWith(members, root, func(m int32) bool {
		nd := &p.nodes[m]
		if nd.Op != "add" || len(nd.Kids) != 2 {
			return false
		}
		for side := range 2 {
			if s, ok := p.scaled(members, nd.Kids[1-side], constOf); ok && p.pointerFree(s) {
				x, z = nd.Kids[side], s
				return true
			}
		}
		return false
	}, func(m int32) int32 { return m })
	if memo {
		v := int32(-1)
		if found {
			v = x + 1
		}
		p.scaledBases.put(root, p.unions, v, uint64(z))
	}
	return x, z, found
}

// scaled returns z when class y holds 8·z (mul by 8 or shl by 3). The
// answer depends on the round's members and the classes only, so it is
// reused per class root of the round's snapshot until the next union.
func (p *prover) scaled(members *classMembers, y int32, constOf func(int32) (uint64, bool)) (int32, bool) {
	root := p.find(y)
	memo := members == &p.classes
	if memo {
		if z, _, known := p.scaledOf.get(root, p.unions); known {
			return z - 1, z > 0
		}
	}
	z, ok := p.memberWith(members, root, func(m int32) bool {
		nd := &p.nodes[m]
		if len(nd.Kids) != 2 {
			return false
		}
		c, ok := constOf(nd.Kids[1])
		return ok && (nd.Op == "mul" && c == 8 || nd.Op == "shl" && c == 3)
	}, func(m int32) int32 { return p.nodes[m].Kids[0] })
	if memo {
		v := int32(-1)
		if ok {
			v = z + 1
		}
		p.scaledOf.put(root, p.unions, v, 0)
	}
	return z, ok
}

// pointerFree reports whether node x computes its value from constants
// alone, through pure operations and value (not world) choices, loop
// streams and loop exits: no parameter, allocation, memory read or call
// result reaches it, so it carries no pointer into any block.
func (p *prover) pointerFree(x int32) bool {
	if len(p.reachMark) < len(p.nodes) {
		p.reachMark = slices.Grow(p.reachMark, len(p.nodes)-len(p.reachMark))[:len(p.nodes)]
	}
	p.reachStamp++
	if p.reachStamp == 0 {
		clear(p.reachMark)
		p.reachStamp = 1
	}
	stack := append(p.reachStack[:0], x)
	defer func() { p.reachStack = stack[:0] }()
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if p.reachMark[x] == p.reachStamp {
			continue
		}
		p.reachMark[x] = p.reachStamp
		nd := &p.nodes[x]
		switch {
		case nd.Op == "const", pureNode(nd.Op, len(nd.Kids)):
		case (nd.Op == "mu" || nd.Op == "eta" || nd.Op == "gamma") && nd.Text != "w":
		default:
			return false
		}
		stack = append(stack, nd.Kids...)
	}
	return true
}

// indexedWord applies the indexed-word rule to load or store id over the
// first n nodes: an access at base x and a variable index i is the
// access at base x + 8·i and index 0 when the graph holds that sum (a
// member mul by 8 or shl by 3 of i's class added to x). The two name one
// word, and the sum derives from every block x does, so the rules that
// read a block off a base (outsideBlock) see at least x's: unlike the
// scaled-index rule, which drops the scaled term, it needs no
// pointer-free index. It meets the MIR's access at a computed index (an
// array's trailing word after a string's bytes, at (len + 8) >> 3) with
// llc's at the address it computes, base + ((len + 8) ∧ −8), whose index
// is not pointer-free. Only sums the graph holds are used (the LLVM
// builder adds the address of each access at a variable index): a new
// sum would pass the base to an add, which unseals its block
// (sealedBlock).
func (p *prover) indexedWord(id, n int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	k := p.nodes[id].Kids
	if _, ok := constOf(k[2]); ok {
		return false
	}
	if !p.wordSumsOK {
		p.wordSumsOK = true
		if p.wordSums == nil {
			p.wordSums = map[[2]int32]int32{}
		}
		clear(p.wordSums)
		for m := range n {
			nd := &p.nodes[m]
			if nd.Op != "add" || len(nd.Kids) != 2 {
				continue
			}
			for side := range 2 {
				if z, ok := p.scaled(members, nd.Kids[1-side], constOf); ok {
					key := [2]int32{p.find(nd.Kids[side]), p.find(z)}
					if _, dup := p.wordSums[key]; !dup {
						p.wordSums[key] = m
					}
				}
			}
		}
	}
	sum, ok := p.wordSums[[2]int32{p.find(k[1]), p.find(k[2])}]
	if !ok {
		return false
	}
	zero, ok := p.addNode("const", 0, "", nil)
	return ok && p.rewriteAddress(id, sum, zero)
}
