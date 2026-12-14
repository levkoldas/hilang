package vg

import "slices"

// A "choice" (c₁, x₁, c₂, x₂, …) is the xᵢ whose condition cᵢ holds, of
// conditions exactly one of which holds (the exit events of a function:
// a run ends in one of them). Its pairs form a set: congruence and
// bisimulation compare them in a canonical order, so the order in which
// a program lists its exits carries no meaning. The rules keep the set
// canonical: a condition that never holds drops its pair, one that
// holds is the choice, pairs with one value merge (their conditions
// joined by or, or R ∧ c and R ∧ ¬c into R), a pair whose value is a gamma on c splits into the
// pairs under c and under ¬c, and a single pair is its value.

// choiceSplitArms bounds the pairs a split may produce.
const choiceSplitArms = 32

// sortChoicePairs orders the (condition, value) pairs of kids by their
// class numbers, as given in kids.
func sortChoicePairs(kids []int32) {
	n := len(kids) / 2
	if n < 2 || len(kids)%2 != 0 {
		return
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		if c := int(kids[2*a]) - int(kids[2*b]); c != 0 {
			return c
		}
		return int(kids[2*a+1]) - int(kids[2*b+1])
	})
	sorted := make([]int32, len(kids))
	for i, j := range idx {
		sorted[2*i], sorted[2*i+1] = kids[2*j], kids[2*j+1]
	}
	copy(kids, sorted)
}

type choicePair struct{ c, x int32 }

// choices applies the choice rules to the first n nodes. The first choice
// member of each class (in node order) stands for the class: it is
// unioned with its normalized pairs (conditions never holding dropped,
// one holding taking the choice, equal values merged) and with two
// variants of them: complementary pairs (R ∧ c ↦ a, R ∧ ¬c ↦ b) joined
// into R ↦ gamma(c, a, b), and pairs whose value is a gamma split apart
// and normalized again. Each variant meets the form the other
// control-flow shape gives. The variants are not choices the rules
// rewrite again: re-deriving variants of variants would build new
// conditions every round and never reach a fixpoint.
func (p *prover) choices(n int32, r *gammaRules) bool {
	changed := false
	emit := func(i int32, text string, pairs []choicePair) bool {
		switch len(pairs) {
		case 0:
			return true
		case 1:
			changed = p.union(i, pairs[0].x) || changed
			return true
		}
		kids := make([]int32, 0, 2*len(pairs))
		for _, pr := range pairs {
			kids = append(kids, pr.c, pr.x)
		}
		c, ok := p.add(Node{Op: "choice", Text: text, Kids: kids})
		if ok {
			changed = p.union(i, c) || changed
		}
		return ok
	}
	done := make([]bool, n)
	for i := range n {
		nd := p.nodes[i]
		if nd.Op != "choice" || len(nd.Kids) < 2 || len(nd.Kids)%2 != 0 {
			continue
		}
		if root := p.find(i); root < n {
			if done[root] && i >= p.graph {
				continue
			}
			done[root] = true
		}
		pairs := make([]choicePair, 0, len(nd.Kids)/2)
		for k := 0; k < len(nd.Kids); k += 2 {
			pairs = append(pairs, choicePair{nd.Kids[k], nd.Kids[k+1]})
		}
		pairs, holds, ok := r.normalizeChoice(pairs)
		if !ok {
			return changed
		}
		if holds >= 0 {
			changed = p.union(i, holds) || changed
		}
		if !emit(i, nd.Text, pairs) {
			return changed
		}
		if joined, ok := r.joinComplements(pairs, nd.Text); ok {
			if !emit(i, nd.Text, joined) {
				return changed
			}
		}
		if split, ok := r.splitGammas(pairs, nd.Text); ok {
			split, holds, ok = r.normalizeChoice(split)
			if !ok {
				return changed
			}
			if holds >= 0 {
				changed = p.union(i, holds) || changed
			}
			if !emit(i, nd.Text, split) {
				return changed
			}
		}
	}
	return changed
}

// normalizeChoice drops the pairs whose condition never holds and merges
// the pairs with one value: R ∧ c and R ∧ ¬c into R, other conditions by
// or. holds is the value of a pair whose condition holds, or -1.
func (r *gammaRules) normalizeChoice(in []choicePair) (pairs []choicePair, holds int32, ok bool) {
	p := r.p
	holds = -1
	pairs = make([]choicePair, 0, len(in))
	for _, pr := range in {
		c, x := p.find(pr.c), p.find(pr.x)
		if v, ok := r.konst[c]; ok {
			if v != 0 {
				holds = x
			}
			continue
		}
		merged := false
		for j := range pairs {
			if pairs[j].x == x {
				if joint, ok := r.complementary(pairs[j].c, c); ok {
					pairs[j].c, merged = joint, true
					break
				}
				or, ok := p.add(Node{Op: "or", Kids: []int32{pairs[j].c, c}})
				if !ok {
					return nil, -1, false
				}
				pairs[j].c, merged = p.find(or), true
				break
			}
		}
		if !merged {
			pairs = append(pairs, choicePair{c, x})
		}
	}
	return pairs, holds, true
}

// conjuncts lists the (R, c) of every and(R, c) in cond's class, in
// both operand orders.
func (r *gammaRules) conjuncts(cond int32) [][2]int32 {
	var out [][2]int32
	for link := r.members.first(r.p.find(cond)); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "and" && len(nd.Kids) == 2 {
			a, b := r.p.find(nd.Kids[0]), r.p.find(nd.Kids[1])
			out = append(out, [2]int32{a, b}, [2]int32{b, a})
		}
	}
	return out
}

// complementary returns R when classes a and b are R ∧ c and R ∧ ¬c, so
// that a ∨ b is R.
func (r *gammaRules) complementary(a, b int32) (int32, bool) {
	for _, ca := range r.conjuncts(a) {
		for _, cb := range r.conjuncts(b) {
			if ca[0] == cb[0] && r.negates(ca[1], cb[1]) {
				return ca[0], true
			}
		}
	}
	return 0, false
}

// negates reports whether 0/1 classes d and c are each other's negation
// (one holds x ⊕ 1 of the other).
func (r *gammaRules) negates(d, c int32) bool {
	is := func(x, of int32) bool {
		for link := r.members.first(x); link != 0; link = r.members.next[link-1] {
			if nd := &r.p.nodes[link-1]; nd.Op == "xor" && len(nd.Kids) == 2 && r.isConst(nd.Kids[1], 1) && r.p.find(nd.Kids[0]) == of {
				return true
			}
		}
		return false
	}
	d, c = r.p.find(d), r.p.find(c)
	return (is(d, c) || is(c, d)) && r.isBool(c) && r.isBool(d)
}

// joinComplements joins pairs R ∧ c ↦ a and R ∧ ¬c ↦ b into
// R ↦ gamma(c, a, b), repeatedly.
func (r *gammaRules) joinComplements(pairs []choicePair, text string) ([]choicePair, bool) {
	out := slices.Clone(pairs)
	joined := false
	for again := true; again; {
		again = false
	search:
		for i := range out {
			for _, ci := range r.conjuncts(out[i].c) {
				for j := range out {
					if j == i {
						continue
					}
					for _, cj := range r.conjuncts(out[j].c) {
						if ci[0] != cj[0] || !r.negates(ci[1], cj[1]) {
							continue
						}
						g, ok := r.gamma(ci[1], out[i].x, out[j].x, text)
						if !ok {
							return nil, false
						}
						out[i] = choicePair{ci[0], r.p.find(g)}
						out = slices.Delete(out, j, j+1)
						joined, again = true, true
						break search
					}
				}
			}
		}
	}
	return out, joined
}

// splitGammas splits each pair P ↦ gamma(c, a, b) on 0/1 conditions
// into P ∧ c ↦ a and P ∧ ¬c ↦ b.
func (r *gammaRules) splitGammas(pairs []choicePair, text string) ([]choicePair, bool) {
	out := slices.Clone(pairs)
	split := false
	for j := 0; j < len(out) && len(out) < choiceSplitArms; j++ {
		pr := out[j]
		if !r.isBool(pr.c) {
			continue
		}
		g, ok := r.gammaMember(pr.x, text)
		if !ok || !r.isBool(g.Kids[0]) {
			continue
		}
		c := g.Kids[0]
		on, ok1 := r.p.add(Node{Op: "and", Kids: []int32{pr.c, c}})
		neg, ok2 := r.negation(c)
		if !ok1 || !ok2 {
			return nil, false
		}
		off, ok3 := r.p.add(Node{Op: "and", Kids: []int32{pr.c, neg}})
		if !ok3 {
			return nil, false
		}
		out[j] = choicePair{on, g.Kids[1]}
		out = append(out, choicePair{off, g.Kids[2]})
		split = true
	}
	return out, split
}

// gammaMember returns a gamma member of x's class with text w.
func (r *gammaRules) gammaMember(x int32, w string) (Node, bool) {
	for link := r.members.first(r.p.find(x)); link != 0; link = r.members.next[link-1] {
		if nd := r.p.nodes[link-1]; nd.Op == "gamma" && len(nd.Kids) == 3 && nd.Text == w {
			return nd, true
		}
	}
	return Node{}, false
}

// negation is the 0/1 negation of c as the backend builds it: d when c
// is d ⊕ 1, else c ⊕ 1.
func (r *gammaRules) negation(c int32) (int32, bool) {
	for link := r.members.first(r.p.find(c)); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "xor" && len(nd.Kids) == 2 && r.isConst(nd.Kids[1], 1) {
			return nd.Kids[0], true
		}
	}
	one, ok := r.p.add(Node{Op: "const", Imm: 1})
	if !ok {
		return 0, false
	}
	return r.p.add(Node{Op: "xor", Kids: []int32{c, one}})
}
