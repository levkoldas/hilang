package backend

import (
	"math"
	"slices"

	"hilang/internal/vg"
)

// Range decisions. A path's facts may decide a condition only through
// arithmetic: an if-converted check (a choice of 0/1 values) leaves after
// a fact such as "x ≤ 0x10FFFF and x is no surrogate" where before
// branches on "x >> 11 = 27". decideRange evaluates the condition and
// the facts as sets of one term x (the leaf of the condition's
// comparison): unions of signed intervals, exact in Z/2⁶⁴, so a
// condition that holds nowhere (everywhere) the facts allow is false
// (true) on the path.

// simInterval is the signed interval [lo, hi].
type simInterval struct{ lo, hi int64 }

// simSet is a union of disjoint signed intervals in increasing order.
type simSet []simInterval

var simAll = simSet{{math.MinInt64, math.MaxInt64}}

func (s simSet) complement() simSet {
	var out simSet
	next := int64(math.MinInt64)
	open := true
	for _, iv := range s {
		if open && iv.lo > next {
			out = append(out, simInterval{next, iv.lo - 1})
		}
		if iv.hi == math.MaxInt64 {
			open = false
			break
		}
		next = iv.hi + 1
	}
	if open {
		out = append(out, simInterval{next, math.MaxInt64})
	}
	return out
}

func (s simSet) intersect(t simSet) simSet {
	var out simSet
	for i, j := 0, 0; i < len(s) && j < len(t); {
		lo, hi := max(s[i].lo, t[j].lo), min(s[i].hi, t[j].hi)
		if lo <= hi {
			out = append(out, simInterval{lo, hi})
		}
		if s[i].hi < t[j].hi {
			i++
		} else {
			j++
		}
	}
	return out
}

func (s simSet) union(t simSet) simSet {
	return s.complement().intersect(t.complement()).complement()
}

// shift is {v + k : v ∈ s} in Z/2⁶⁴: each interval is an arc, its image
// the arc from lo + k of the same width, split where it passes the
// greatest value.
func (s simSet) shift(k int64) simSet {
	var out simSet
	for _, iv := range s {
		if iv.lo == math.MinInt64 && iv.hi == math.MaxInt64 {
			return simAll
		}
		lo := iv.lo + k
		hi := lo + (iv.hi - iv.lo)
		if lo <= hi {
			out = append(out, simInterval{lo, hi})
		} else {
			out = append(out, simInterval{lo, math.MaxInt64}, simInterval{math.MinInt64, hi})
		}
	}
	return out.normalized()
}

// normalized sorts and merges the intervals of s.
func (s simSet) normalized() simSet {
	s = slices.Clone(s)
	slices.SortFunc(s, func(a, b simInterval) int {
		switch {
		case a.lo < b.lo:
			return -1
		case a.lo > b.lo:
			return 1
		}
		return 0
	})
	var out simSet
	for _, iv := range s {
		if iv.lo > iv.hi {
			continue
		}
		if n := len(out); n > 0 && (out[n-1].hi == math.MaxInt64 || iv.lo <= out[n-1].hi+1) {
			out[n-1].hi = max(out[n-1].hi, iv.hi)
			continue
		}
		out = append(out, iv)
	}
	return out
}

// preimage is the set of x at which term t, a chain of additions of
// constants and arithmetic right shifts by constants ending at x, lies
// in s; ok is false when t does not end at x so.
func (k *simCheck) preimage(t, x int32, s simSet) (simSet, bool) {
	for depth := 0; t != x; depth++ {
		n := &k.g.Nodes[t]
		if depth > 16 || len(n.Kids) != 2 || n.Imm != 0 || n.Text != "" {
			return nil, false
		}
		c := &k.g.Nodes[n.Kids[1]]
		if c.Op != "const" {
			return nil, false
		}
		switch n.Op {
		case "add":
			s = s.shift(-int64(c.Imm))
		case "sar":
			sh := c.Imm & 63
			// sar(v, sh) ∈ [lo, hi] ⟺ v ∈ [lo·2^sh, hi·2^sh + 2^sh − 1].
			// Its values lie in [MinInt64 >> sh, MaxInt64 >> sh].
			var out simSet
			for _, iv := range s.intersect(simSet{{math.MinInt64 >> sh, math.MaxInt64 >> sh}}) {
				out = append(out, simInterval{iv.lo << sh, iv.hi<<sh | (1<<sh - 1)})
			}
			s = out
		default:
			return nil, false
		}
		t = n.Kids[0]
	}
	return s, true
}

// leaf is the term a comparison's chain operand ends at.
func (k *simCheck) leaf(t int32) int32 {
	for range 17 {
		n := &k.g.Nodes[t]
		if len(n.Kids) != 2 || n.Imm != 0 || n.Text != "" || (n.Op != "add" && n.Op != "sar") || k.g.Nodes[n.Kids[1]].Op != "const" {
			return t
		}
		t = n.Kids[0]
	}
	return t
}

// rangeVar is the term whose values decideRange ranges over for a
// comparison of t: the leaf of t's chain or, for a choice, of the term
// its condition compares.
func (k *simCheck) rangeVar(t int32) int32 {
	for range 16 {
		g := &k.g.Nodes[t]
		if g.Op != "gamma" || len(g.Kids) != 3 {
			break
		}
		a, _ := k.atom(g.Kids[0])
		u, ok := k.atomTerm(a)
		if !ok {
			break
		}
		t = u
	}
	return k.leaf(t)
}

// atomTerm is the non-constant operand of comparison c, a seteq or
// setlt with one constant operand.
func (k *simCheck) atomTerm(c int32) (int32, bool) {
	n := &k.g.Nodes[c]
	if (n.Op != "seteq" && n.Op != "setlt") || len(n.Kids) != 2 || n.Imm != 0 || n.Text != "" {
		return 0, false
	}
	a, b := &k.g.Nodes[n.Kids[0]], &k.g.Nodes[n.Kids[1]]
	switch {
	case a.Op == "const" && b.Op != "const":
		return n.Kids[1], true
	case b.Op == "const" && a.Op != "const":
		return n.Kids[0], true
	}
	return 0, false
}

// boolSet is the set of x at which 0/1 expression b is 1: comparisons
// of chains over x with constants, negations, conjunctions,
// disjunctions and choices among such expressions and 0/1 constants.
func (k *simCheck) boolSet(b, x int32, depth int) (simSet, bool) {
	if depth > 32 {
		return nil, false
	}
	n := &k.g.Nodes[b]
	switch {
	case n.Op == "const" && n.Imm <= 1:
		if n.Imm == 1 {
			return simAll, true
		}
		return simSet{}, true
	case n.Imm != 0 || n.Text != "":
		return nil, false
	case n.Op == "xor" && len(n.Kids) == 2 && k.g.Nodes[n.Kids[1]].Op == "const" && k.g.Nodes[n.Kids[1]].Imm == 1:
		s, ok := k.boolSet(n.Kids[0], x, depth+1)
		return s.complement(), ok
	case (n.Op == "and" || n.Op == "or") && len(n.Kids) == 2:
		s, ok1 := k.boolSet(n.Kids[0], x, depth+1)
		t, ok2 := k.boolSet(n.Kids[1], x, depth+1)
		if !ok1 || !ok2 {
			return nil, false
		}
		if n.Op == "and" {
			return s.intersect(t), true
		}
		return s.union(t), true
	case n.Op == "gamma" && len(n.Kids) == 3:
		c, ok1 := k.boolSet(n.Kids[0], x, depth+1)
		t, ok2 := k.boolSet(n.Kids[1], x, depth+1)
		f, ok3 := k.boolSet(n.Kids[2], x, depth+1)
		if !ok1 || !ok2 || !ok3 {
			return nil, false
		}
		return c.intersect(t).union(c.complement().intersect(f)), true
	case n.Op == "seteq" && len(n.Kids) == 2:
		// A 0/1 expression compared with 0 or 1.
		if z := &k.g.Nodes[n.Kids[1]]; z.Op == "const" && z.Imm <= 1 {
			if s, ok := k.boolSet(n.Kids[0], x, depth+1); ok {
				if z.Imm == 0 {
					return s.complement(), true
				}
				return s, true
			}
		}
	}
	t, ok := k.atomTerm(b)
	if !ok {
		return nil, false
	}
	if g := k.g.Nodes[t]; g.Op == "gamma" && len(g.Kids) == 3 && g.Imm == 0 && g.Text == "" {
		// A comparison of a choice is the choice of the comparisons of
		// its arms (an if-conversion's select).
		op, cmp := n.Op, slices.Clone(n.Kids)
		arm := func(v int32) int32 {
			kids := slices.Clone(cmp)
			for i := range kids {
				if kids[i] == t {
					kids[i] = v
				}
			}
			r := k.g.Add(vg.Node{Op: op, Kids: kids})
			if c, ok := k.fold(r); ok {
				return k.konst(c)
			}
			return r
		}
		c, ok1 := k.boolSet(g.Kids[0], x, depth+1)
		th, ok2 := k.boolSet(arm(g.Kids[1]), x, depth+1)
		el, ok3 := k.boolSet(arm(g.Kids[2]), x, depth+1)
		if !ok1 || !ok2 || !ok3 {
			return nil, false
		}
		return c.intersect(th).union(c.complement().intersect(el)), true
	}
	if k.leaf(t) != x {
		return nil, false
	}
	l, r := &k.g.Nodes[n.Kids[0]], &k.g.Nodes[n.Kids[1]]
	var image simSet
	switch {
	case n.Op == "seteq" && r.Op == "const":
		image = simSet{{int64(r.Imm), int64(r.Imm)}}
	case n.Op == "seteq":
		image = simSet{{int64(l.Imm), int64(l.Imm)}}
	case r.Op == "const": // t < r
		if int64(r.Imm) == math.MinInt64 {
			return simSet{}, true
		}
		image = simSet{{math.MinInt64, int64(r.Imm) - 1}}
	default: // l < t
		if int64(l.Imm) == math.MaxInt64 {
			return simSet{}, true
		}
		image = simSet{{int64(l.Imm) + 1, math.MaxInt64}}
	}
	return k.preimage(t, x, image)
}

// decideRange decides 0/1 condition c on st's path when the path's
// facts, as sets of the term c compares, allow only values at which c
// is false, or only values at which it is true.
func (k *simCheck) decideRange(st *simState, c int32) (uint64, bool) {
	memo := map[int32]int32{}
	cs := k.subst(c, st.repl, memo)
	a, _ := k.atom(cs)
	t, ok := k.atomTerm(a)
	if !ok {
		return 0, false
	}
	x := k.rangeVar(t)
	if k.g.Nodes[x].Op == "const" {
		return 0, false
	}
	holds, ok := k.boolSet(cs, x, 0)
	if !ok {
		return 0, false
	}
	allowed, used := simAll, false
	for _, f := range st.facts {
		a, neg := k.atom(f.cond)
		s, ok := k.boolSet(k.substBelow(a, st.repl, memo), x, 0)
		if neg {
			s = s.complement()
		}
		if !ok {
			continue
		}
		if f.v == 0 {
			s = s.complement()
		}
		allowed, used = allowed.intersect(s), true
	}
	if !used {
		return 0, false
	}
	switch {
	case len(allowed.intersect(holds)) == 0:
		return 0, true
	case len(allowed.intersect(holds.complement())) == 0:
		return 1, true
	}
	return 0, false
}
