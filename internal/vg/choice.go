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
		c, ok := p.addNode("choice", 0, text, kids)
		if ok {
			changed = p.union(i, c) || changed
		}
		return ok
	}
	done := make([]bool, n)
	var targets []int32
	for i := range min(n, p.graph) {
		if nd := &p.nodes[i]; nd.Op == "choice" && len(nd.Kids)%2 == 0 {
			for k := 0; k < len(nd.Kids); k += 2 {
				targets = append(targets, p.find(nd.Kids[k]))
			}
		}
	}
	slices.Sort(targets)
	targets = slices.Compact(targets)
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
		raw := slices.Clone(pairs)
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
		// Joined before pairs with one value merge: R ∧ c ∧ d ↦ x,
		// R ∧ c ∧ ¬d ↦ y and R ∧ ¬c ↦ y nest as gamma(c, gamma(d, x,
		// y), y), the shape of nested selects, which merging the two
		// y pairs by or first hides. Bounded like a split: the join
		// searches all pairs of pairs.
		if len(raw) > 2 && len(raw) <= choiceSplitArms {
			if joined, ok := r.joinComplements(raw, nd.Text); ok && !emit(i, nd.Text, joined) {
				return changed
			}
		}
		for _, t := range targets {
			for _, low := range [2]bool{true, false} {
				if joined, ok := r.joinDisjoint(pairs, t, nd.Text, low); ok && !emit(i, nd.Text, joined) {
					return changed
				}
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
		if split, ok := r.splitRanges(pairs, &p.rangeMemo); ok {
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
// or. holds is the value of a pair whose condition holds, or -1; then
// no other condition holds (exactly one does) and no pair remains.
func (r *gammaRules) normalizeChoice(in []choicePair) (pairs []choicePair, holds int32, ok bool) {
	p := r.p
	holds = -1
	pairs = make([]choicePair, 0, len(in))
	for _, pr := range in {
		c, x := p.find(pr.c), p.find(pr.x)
		if v, ok := r.konst.at(c); ok {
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
				or, ok := p.addNode("or", 0, "", []int32{pairs[j].c, c})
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
	if holds >= 0 {
		pairs = pairs[:0]
	}
	return pairs, holds, true
}

// conjuncts lists the (R, c) of every and(R, c) in cond's class, in
// both operand orders, and (1, cond): a condition is its own conjunct
// under the condition that always holds. Each is listed once, where it
// first occurs: the members of a class repeat their operands' classes
// (congruent copies, either operand order), and a repeat matches only
// what its first occurrence does. The list depends on the classes only,
// so it is reused until the next union; it stays valid for the round.
func (r *gammaRules) conjuncts(cond int32) [][2]int32 {
	root := r.p.find(cond)
	r.fit(root)
	epoch := r.p.unions + 1
	if r.conjAt[root] == epoch {
		s := r.conjSpans[root]
		return r.conjArena[s.lo:s.hi:s.hi]
	}
	lo := len(r.conjArena)
	for link := r.members.first(root); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "and" && len(nd.Kids) == 2 {
			a, b := r.p.find(nd.Kids[0]), r.p.find(nd.Kids[1])
			r.conjArena = append(r.conjArena, [2]int32{a, b}, [2]int32{b, a})
		}
	}
	if one, ok := r.p.addNode("const", 1, "", nil); ok {
		r.conjArena = append(r.conjArena, [2]int32{r.p.find(one), root})
	}
	hi := lo + r.firstOccurrences(r.conjArena[lo:])
	r.conjArena = r.conjArena[:hi]
	r.conjAt[root], r.conjSpans[root] = epoch, span{int32(lo), int32(hi), true}
	return r.conjArena[lo:hi:hi]
}

// firstOccurrences drops the repeats from xs in place, keeping each
// pair's first occurrence in order, and returns how many remain.
func (r *gammaRules) firstOccurrences(xs [][2]int32) int {
	if len(xs) < 2 {
		return len(xs)
	}
	keys := r.conjKeys[:0]
	for _, x := range xs {
		keys = append(keys, uint64(uint32(x[0]))<<32|uint64(uint32(x[1])))
	}
	slices.Sort(keys)
	keys = slices.Compact(keys)
	seen := slices.Grow(r.conjSeen[:0], len(keys))[:len(keys)]
	clear(seen)
	n := 0
	for _, x := range xs {
		k, _ := slices.BinarySearch(keys, uint64(uint32(x[0]))<<32|uint64(uint32(x[1])))
		if !seen[k] {
			seen[k] = true
			xs[n] = x
			n++
		}
	}
	r.conjKeys, r.conjSeen = keys, seen
	return n
}

// complementary returns R when classes a and b are R ∧ c and R ∧ ¬c, so
// that a ∨ b is R.
func (r *gammaRules) complementary(a, b int32) (int32, bool) {
	cas, cbs := r.conjuncts(a), r.conjuncts(b)
	for _, ca := range cas {
		for _, cb := range cbs {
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
	d, c = r.p.find(d), r.p.find(c)
	return (r.flips(d, c) || r.flips(c, d)) && r.isBool(c) && r.isBool(d)
}

// flips reports whether root x has a member of ∈ x ⊕ 1 for root of.
func (r *gammaRules) flips(x, of int32) bool {
	_, ok := slices.BinarySearch(r.partners(x), of)
	return ok
}

// partner is root+1 of the one class whose x ⊕ 1 root x holds, 0 when it
// holds none, -1 when several.
func (r *gammaRules) partner(x int32) int32 {
	switch ps := r.partners(x); len(ps) {
	case 0:
		return 0
	case 1:
		return ps[0] + 1
	}
	return -1
}

// partners lists the roots of the classes whose x ⊕ 1 root x holds,
// sorted. They depend on the classes only, so they are reused until the
// next union; the slice is valid until then.
func (r *gammaRules) partners(x int32) []int32 {
	r.fit(x)
	epoch := r.p.unions + 1
	if r.flipAt[x] == epoch {
		s := r.partnerSpans[x]
		return r.flipArena[s.lo:s.hi:s.hi]
	}
	if r.flipEpoch != epoch {
		// Every span of an earlier epoch is stale.
		r.flipArena, r.flipEpoch = r.flipArena[:0], epoch
	}
	lo := len(r.flipArena)
	for link := r.members.first(x); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "xor" && len(nd.Kids) == 2 && r.isConst(nd.Kids[1], 1) {
			r.flipArena = append(r.flipArena, r.p.find(nd.Kids[0]))
		}
	}
	ps := r.flipArena[lo:]
	slices.Sort(ps)
	ps = slices.Compact(ps)
	hi := lo + len(ps)
	r.flipArena = r.flipArena[:hi]
	r.flipAt[x], r.partnerSpans[x] = epoch, span{int32(lo), int32(hi), true}
	return r.flipArena[lo:hi:hi]
}

// conjunctRef is the conjunct (r, c) of pair j at position pos of the
// search order: pairs, then their conjuncts, in order.
type conjunctRef struct{ r, c, j, pos int32 }

// conjunctIndex files conjuncts under keys (R, x), each key's in
// position order: a list through next from head to tail.
type conjunctIndex struct {
	ends map[[2]int32][2]int32 // key → index+1 of its first and last conjunct
	refs []conjunctRef
	next []int32 // index+1 of the conjunct after under the same key, 0 none
}

func (ix *conjunctIndex) reset() {
	if ix.ends == nil {
		ix.ends = make(map[[2]int32][2]int32)
	}
	clear(ix.ends)
	ix.refs, ix.next = ix.refs[:0], ix.next[:0]
}

// file files e, which follows every conjunct filed so far, under key.
func (ix *conjunctIndex) file(key [2]int32, e conjunctRef) {
	ix.refs = append(ix.refs, e)
	ix.next = append(ix.next, 0)
	at := int32(len(ix.refs))
	if ends, ok := ix.ends[key]; ok {
		ix.next[ends[1]-1] = at
		ix.ends[key] = [2]int32{ends[0], at}
		return
	}
	ix.ends[key] = [2]int32{at, at}
}

// first returns the earliest conjunct filed under key before position
// before, of a pair other than i, whose condition negates c.
func (ix *conjunctIndex) first(r *gammaRules, key [2]int32, i int, c, before int32) (conjunctRef, bool) {
	for at := ix.ends[key][0]; at != 0; at = ix.next[at-1] {
		e := ix.refs[at-1]
		if e.pos >= before {
			break
		}
		if int(e.j) != i && r.negates(c, e.c) {
			return e, true
		}
	}
	return conjunctRef{}, false
}

// joinComplements joins pairs R ∧ c ↦ a and R ∧ ¬c ↦ b into
// R ↦ gamma(c, a, b), repeatedly: the first pair (in order) and its
// first conjunct that some other pair complements joins with the first
// such pair and conjunct. A pair's conjuncts are listed once (the search
// adds nodes but unions no classes, so they stay the same). A conjunct
// negating c either holds the negation of c or c holds its negation, so
// the conjuncts (R, c) are indexed under (R, x) by the classes x they
// negate (byFlip) and by the class c (byC): only conjuncts that may
// negate one are tested.
func (r *gammaRules) joinComplements(pairs []choicePair, text string) ([]choicePair, bool) {
	out := slices.Clone(pairs)
	conj := make([][][2]int32, len(out))
	for k, pr := range out {
		conj[k] = r.conjuncts(pr.c)
	}
	var byFlip, byC conjunctIndex
	flipped := map[int32]bool{} // the classes some conjunct negates
	joined := false
	for again := true; again; {
		again = false
		byFlip.reset()
		byC.reset()
		clear(flipped)
		pos := int32(0)
		for j, cs := range conj {
			for _, cj := range cs {
				e := conjunctRef{cj[0], cj[1], int32(j), pos}
				for _, x := range r.partners(cj[1]) {
					byFlip.file([2]int32{cj[0], x}, e)
					flipped[x] = true
				}
				pos++
			}
		}
		if len(flipped) == 0 {
			// No conjunct holds a negation.
			break
		}
		// Only a class some conjunct negates is looked up in byC.
		pos = 0
		for j, cs := range conj {
			for _, cj := range cs {
				if flipped[cj[1]] {
					byC.file(cj, conjunctRef{cj[0], cj[1], int32(j), pos})
				}
				pos++
			}
		}
	search:
		for i := range out {
			for _, ci := range conj[i] {
				best, found := byFlip.first(r, ci, i, ci[1], pos)
				for _, x := range r.partners(ci[1]) {
					before := pos
					if found {
						before = best.pos
					}
					if e, ok := byC.first(r, [2]int32{ci[0], x}, i, ci[1], before); ok {
						best, found = e, true
					}
				}
				if !found {
					continue
				}
				j := int(best.j)
				g, ok := r.gamma(ci[1], out[i].x, out[j].x, text)
				if !ok {
					return nil, false
				}
				out[i] = choicePair{ci[0], r.p.find(g)}
				conj[i] = r.conjuncts(ci[0])
				out = slices.Delete(out, j, j+1)
				conj = slices.Delete(conj, j, j+1)
				joined, again = true, true
				break search
			}
		}
	}
	return out, joined
}

// joinDisjoint joins the pairs c₁ ↦ x₁, …, cₖ ↦ xₖ (k ≥ 2) of a choice
// whose conditions together are the disjunction P, a condition of a
// choice of the input graph, into P ↦ gamma(c₁, x₁, gamma(c₂, x₂, … xₖ)):
// the or chains (leavesOf) of c₁, …, cₖ partition P's. The conditions of
// a choice exclude each other, so where P holds exactly one cᵢ does and
// the nested gamma takes its xᵢ. The other program reaches one exit for
// all of them and selects among their paths after it; low nests the
// conditions in ascending class order, else descending, its branch
// testing either. Only the input's pair conditions are targets, so the
// rule adds just the joins that meet the other program's exits.
func (r *gammaRules) joinDisjoint(pairs []choicePair, P int32, text string, low bool) ([]choicePair, bool) {
	p := r.p
	if len(pairs) < 3 || len(pairs) > choiceSplitArms {
		return nil, false
	}
	P = p.find(P)
	want, ok := r.leavesOf("or", P)
	if !ok || len(want) < 2 {
		return nil, false
	}
	want = slices.Clone(want)
	var parts []int
	var got []int32
	for j, pr := range pairs {
		c := p.find(pr.c)
		if c == P {
			return nil, false
		}
		l, ok := r.leavesOf("or", c)
		if !ok || !subset(l, want) {
			continue
		}
		for _, x := range l {
			if _, dup := slices.BinarySearch(got, x); dup {
				// Overlapping or chains: not a partition.
				return nil, false
			}
		}
		got = appendUnion(nil, got, l)
		parts = append(parts, j)
	}
	if len(parts) < 2 || len(parts) == len(pairs) || !slices.Equal(got, want) {
		return nil, false
	}
	slices.SortFunc(parts, func(a, b int) int { return int(p.find(pairs[a].c)) - int(p.find(pairs[b].c)) })
	if !low {
		slices.Reverse(parts)
	}
	g := pairs[parts[len(parts)-1]].x
	for k := len(parts) - 2; k >= 0; k-- {
		pr := pairs[parts[k]]
		var ok bool
		if g, ok = r.gamma(pr.c, pr.x, g, text); !ok {
			return nil, false
		}
	}
	out := make([]choicePair, 0, len(pairs)-len(parts)+1)
	for j, pr := range pairs {
		if j == parts[0] {
			out = append(out, choicePair{P, p.find(g)})
		} else if !slices.Contains(parts, j) {
			out = append(out, pr)
		}
	}
	return out, true
}

// subset reports whether the sorted set a is contained in the sorted set b.
func subset(a, b []int32) bool {
	for _, x := range a {
		if _, ok := slices.BinarySearch(b, x); !ok {
			return false
		}
	}
	return true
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
		on, ok1 := r.p.addNode("and", 0, "", []int32{pr.c, c})
		neg, ok2 := r.negation(c)
		if !ok1 || !ok2 {
			return nil, false
		}
		off, ok3 := r.p.addNode("and", 0, "", []int32{pr.c, neg})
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
	one, ok := r.p.addNode("const", 1, "", nil)
	if !ok {
		return 0, false
	}
	return r.p.addNode("xor", 0, "", []int32{c, one})
}
