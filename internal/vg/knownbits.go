package vg

import (
	"math/bits"

	"hilang/internal/bv"
)

// Known leading zeros: a class whose values all have their top z bits
// zero absorbs a mask of its low 64 − z bits or more, and(y, 2ʲ − 1) = y
// when z ≥ 64 − j. Lifted code clears the high bits of every logical
// right shift and of every 32-bit operation's result with such masks
// (shr as sar then and); the MIR's operations, whose values already fit,
// have none. z is a lower bound over any member of the class, derived
// from the operations alone: a constant's own leading zeros; a and b at
// least the larger of the operands' bounds, a or b and a ⊕ b the
// smaller; a + b one fewer than the smaller (one carry); a · b, below
// 2⁶⁴⁻ᶻᵃ · 2⁶⁴⁻ᶻᵇ, za + zb − 64; a >> k (arithmetic) of a nonnegative
// a, za + k; a << k, za − k; a comparison 63; a byte load 56; a bit
// count 57.

// leadingZeros returns the known leading zeros of class x, memoized in
// memo (by class root) for one round; a class on the current path
// counts as none, so cycles through mus add nothing.
func (p *prover) leadingZeros(x int32, members *classMembers, memo map[int32]int8) int {
	r := p.find(x)
	if z, ok := memo[r]; ok {
		return int(max(z, 0))
	}
	if v, ok := p.konst.at(r); ok {
		return bits.LeadingZeros64(v)
	}
	memo[r] = -1 // on the path
	best := 0
	kz := func(k int32) int { return p.leadingZeros(k, members, memo) }
	for link := members.first(r); link != 0 && best < 64; link = members.next[link-1] {
		nd := &p.nodes[link-1]
		k := nd.Kids
		z := 0
		switch {
		case nd.Op == "const":
			z = bits.LeadingZeros64(nd.Imm)
		case len(k) == 2 && nd.Op == "and":
			z = max(kz(k[0]), kz(k[1]))
		case len(k) == 2 && (nd.Op == "or" || nd.Op == "xor"):
			z = min(kz(k[0]), kz(k[1]))
		case len(k) == 2 && nd.Op == "add":
			z = max(min(kz(k[0]), kz(k[1]))-1, 0)
		case len(k) == 2 && nd.Op == "mul":
			z = max(kz(k[0])+kz(k[1])-64, 0)
		case len(k) == 2 && (nd.Op == "sar" || nd.Op == "shl"):
			s, ok := p.konst.at(p.find(k[1]))
			if !ok {
				break
			}
			za := kz(k[0])
			if nd.Op == "shl" {
				z = max(za-int(s&63), 0)
			} else if za > 0 {
				z = min(za+int(s&63), 64)
			}
		case len(k) == 2 && (nd.Op == "seteq" || nd.Op == "setne" || nd.Op == "setlt" ||
			nd.Op == "setle" || nd.Op == "setgt" || nd.Op == "setge"):
			z = 63
		case nd.Op == "loadb":
			z = 56
		case nd.Op == "popcnt" || nd.Op == "clz" || nd.Op == "ctz":
			z = 57
		}
		best = max(best, z)
	}
	memo[r] = int8(best)
	return best
}

// knownBits unions each mask and(y, 2ʲ − 1) among the first n nodes
// with y when y's known leading zeros cover the bits the mask clears.
func (p *prover) knownBits(n int32, members *classMembers) bool {
	memo := map[int32]int8{}
	changed := false
	for i := range n {
		nd := &p.nodes[i]
		if nd.Op != "and" || len(nd.Kids) != 2 {
			continue
		}
		for j, k := range nd.Kids {
			m, ok := p.konst.at(p.find(k))
			if !ok || m == 0 || m&(m+1) != 0 {
				continue // not a low mask 2ʲ − 1
			}
			y := nd.Kids[1-j]
			if p.leadingZeros(y, members, memo) >= bits.LeadingZeros64(m) {
				changed = p.union(i, y) || changed
			}
			break
		}
	}
	return changed
}

// Equal arms: gamma(x = k, t, f) with k a constant is f when f, a pure
// expression over x and constants, evaluates to t's constant at x = k:
// the gamma picks t exactly where f has t's value. (llc computes ctlz
// with zero defined as bsr's 63 − clz, 127 for zero, then ⊕ 63.)

// constAt evaluates node f with class x at the constant k, through pure
// operations on constants, to depth.
func (p *prover) constAt(f, x int32, k uint64, depth int) (uint64, bool) {
	r := p.find(f)
	if r == p.find(x) {
		return k, true
	}
	if v, ok := p.konst.at(r); ok {
		return v, true
	}
	nd := &p.nodes[f]
	if depth == 0 || !pureNode(nd.Op, len(nd.Kids)) || len(nd.Kids) == 0 || len(nd.Kids) > 2 {
		return 0, false
	}
	a, ok := p.constAt(nd.Kids[0], x, k, depth-1)
	if !ok {
		return 0, false
	}
	b := uint64(0)
	if len(nd.Kids) == 2 {
		if b, ok = p.constAt(nd.Kids[1], x, k, depth-1); !ok {
			return 0, false
		}
	}
	return bv.EvalOp(nd.Op, a, b)
}

// equalArms applies the equal-arms rule to the value gammas among the
// first n nodes.
func (p *prover) equalArms(n int32) bool {
	changed := false
	for i := range n {
		nd := &p.nodes[i]
		if nd.Op != "gamma" || nd.Text != "" || len(nd.Kids) != 3 {
			continue
		}
		c := &p.nodes[nd.Kids[0]]
		if c.Op != "seteq" || len(c.Kids) != 2 {
			continue
		}
		t, ok := p.konst.at(p.find(nd.Kids[1]))
		if !ok {
			continue
		}
		for j := range 2 {
			k, ok := p.konst.at(p.find(c.Kids[1-j]))
			if !ok {
				continue
			}
			if v, ok := p.constAt(nd.Kids[2], c.Kids[j], k, 8); ok && v == t {
				changed = p.union(i, nd.Kids[2]) || changed
			}
			break
		}
	}
	return changed
}

// xorCancel unions (a ⊕ c) ⊕ c with a, c a constant, among the first n
// nodes.
func (p *prover) xorCancel(n int32, members *classMembers) bool {
	changed := false
	constSide := func(nd *Node) (int32, uint64, bool) {
		if len(nd.Kids) != 2 || nd.Op != "xor" {
			return 0, 0, false
		}
		for j, k := range nd.Kids {
			if v, ok := p.konst.at(p.find(k)); ok {
				return nd.Kids[1-j], v, true
			}
		}
		return 0, 0, false
	}
	for i := range n {
		y, c, ok := constSide(&p.nodes[i])
		if !ok {
			continue
		}
		for link := members.first(p.find(y)); link != 0; link = members.next[link-1] {
			if a, c2, ok := constSide(&p.nodes[link-1]); ok && c2 == c {
				changed = p.union(i, a) || changed
				break
			}
		}
	}
	return changed
}

// shiftCounts unions each shift by a variable count c among the first n
// nodes with the shift by c ∧ 63: shifts read only the count's low six
// bits, so counts that differ above them (a count in cl over whatever
// the rest of rcx holds) meet.
func (p *prover) shiftCounts(n int32) bool {
	changed := false
	for i := range n {
		nd := &p.nodes[i]
		if (nd.Op != "shl" && nd.Op != "sar") || len(nd.Kids) != 2 {
			continue
		}
		c := nd.Kids[1]
		if _, ok := p.konst.at(p.find(c)); ok {
			continue
		}
		if m := &p.nodes[c]; m.Op == "and" && len(m.Kids) == 2 {
			if v, ok := p.konst.at(p.find(m.Kids[1])); ok && v == 63 {
				continue // already the six bits
			}
		}
		masked, ok := p.addNode("and", 0, "", []int32{c, p.konstNode(63)})
		if !ok {
			return changed
		}
		s, ok := p.addNode(nd.Op, 0, "", []int32{nd.Kids[0], masked})
		if !ok {
			return changed
		}
		changed = p.union(i, s) || changed
	}
	return changed
}

// masks pushes each mask and(x, m) among the first n nodes, m a
// constant, into x: through a member or or xor of x's class (the mask
// distributes over both) and into a member and(a, c) (as and(a, c ∧ m));
// and it folds the identities x ∧ 0 = 0, x ∧ −1 = x, x ∨ 0 = x ⊕ 0 = x
// and x ∨ −1 = −1. Lifted code writes byte and 32-bit registers as such
// masks of the whole register merged by or.
func (p *prover) masks(n int32, members *classMembers) bool {
	changed := false
	add := func(op string, a, b int32) (int32, bool) { return p.addNode(op, 0, "", []int32{a, b}) }
	for i := range n {
		nd := &p.nodes[i]
		if len(nd.Kids) != 2 || nd.Op != "and" && nd.Op != "or" && nd.Op != "xor" {
			continue
		}
		x, m, ok := int32(0), uint64(0), false
		for j, k := range nd.Kids {
			if m, ok = p.konst.at(p.find(k)); ok {
				x = nd.Kids[1-j]
				break
			}
		}
		if !ok {
			continue
		}
		switch {
		case nd.Op != "and" && m == 0, nd.Op == "and" && m == ^uint64(0):
			changed = p.union(i, x) || changed
			continue
		case nd.Op == "and" && m == 0, nd.Op == "or" && m == ^uint64(0):
			changed = p.union(i, p.konstNode(m)) || changed
			continue
		case nd.Op != "and":
			continue
		}
		mask := nd.Kids[0]
		if mask == x {
			mask = nd.Kids[1]
		}
		for link := members.first(p.find(x)); link != 0; link = members.next[link-1] {
			mn := &p.nodes[link-1]
			if len(mn.Kids) != 2 {
				continue
			}
			var r int32
			switch mn.Op {
			case "or", "xor":
				a, ok1 := add("and", mn.Kids[0], mask)
				b, ok2 := add("and", mn.Kids[1], mask)
				if !ok1 || !ok2 {
					return changed
				}
				if r, ok = add(mn.Op, a, b); !ok {
					return changed
				}
			case "and":
				c, ok := p.konst.at(p.find(mn.Kids[1]))
				a := mn.Kids[0]
				if !ok {
					if c, ok = p.konst.at(p.find(mn.Kids[0])); !ok {
						continue
					}
					a = mn.Kids[1]
				}
				if c&m == c {
					r = link - 1 // the inner mask is the narrower
				} else if r, ok = add("and", a, p.konstNode(c&m)); !ok {
					return changed
				}
			default:
				continue
			}
			changed = p.union(i, r) || changed
			break
		}
	}
	return changed
}
