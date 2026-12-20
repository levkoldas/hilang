package vg

import (
	"cmp"
	"slices"
)

// Induction-variable rules: they relate a loop to the same loop with its
// induction variables rewritten as streams of their own (llc's loop
// strength reduction: a pointer the loop advances instead of a base
// plus a scaled counter, a value of the header carried around a
// rotated loop). They read a loop d through two substitutions of its
// mus: σ(x) is x at the first iteration (each mu by its initial value),
// ν(x) is x at the next iteration (each mu by its next value), so ν(x)ₜ
// = xₜ₊₁. Neither crosses a nested loop.
//
//   - Mu introduction: a value x of loop d (variant in it, through no
//     nested loop) is the stream mu(d; σx, νx): its first value is σx,
//     and the value after xₜ is νxₜ = xₜ₊₁. An add, sub, multiply or
//     shift takes the next value x + (νx − x) instead, which the ring
//     rule folds to νx and whose difference it folds to the stride when
//     x is affine in the loop's counters: a pointer the loop advances
//     meets the base plus the scaled counter.
//   - Mu matching: the introduced mu and a mu of the other program with
//     the same initial value are unioned when their classes are
//     bisimilar over all members (eclassBisim), with every cycle of the
//     bisimulation guarded by a mu's next value.
//
// Mu introduction fires only where σx is the initial value of a mu of
// loop d (the rewritten induction variable), so the graph does not grow
// with every value of every loop.

// loopMemo returns the substitutions' memo of the loops at depth d.
func (p *prover) loopMemo(d uint64) *unfoldMemo {
	memo := p.unfoldMemo[d]
	if memo == nil {
		memo = &unfoldMemo{first: map[int32]int32{}, shifted: map[int32]int32{}, next: map[int32]int32{}}
		if p.unfoldMemo == nil {
			p.unfoldMemo = map[uint64]*unfoldMemo{}
		}
		p.unfoldMemo[d] = memo
	}
	return memo
}

// next is x at the next iteration of loop d.
func (u *unfolding) next(x int32) (int32, bool) {
	return u.rebuild(x, u.memo.next, func(m int32) (int32, bool) {
		nd := u.p.nodes[m]
		if len(nd.Kids) != 2 {
			return 0, false
		}
		return nd.Kids[1], true
	})
}

// introduceMus applies mu introduction to the values among the first n
// nodes that are of the input graph, and unions each with the mu of the
// other program it starts with when the two are bisimilar.
func (p *prover) introduceMus(n int32, members *classMembers, variant func(uint64, int32) bool) bool {
	// The mus of each depth by the class of their initial value, and
	// the operations those classes' members apply: σx applies x's.
	inits := map[uint64]map[int32][]int32{}
	initOps := map[uint64]map[string]bool{}
	var depths []uint64
	for i := range n {
		nd := &p.nodes[i]
		if nd.Op != "mu" || len(nd.Kids) != 2 || nd.Text == "w" {
			continue
		}
		set := inits[nd.Imm]
		if set == nil {
			set = map[int32][]int32{}
			inits[nd.Imm] = set
			initOps[nd.Imm] = map[string]bool{}
			depths = append(depths, nd.Imm)
		}
		r := p.find(nd.Kids[0])
		if len(set[r]) == 0 {
			for link := members.first(r); link != 0; link = members.next[link-1] {
				initOps[nd.Imm][p.nodes[link-1].Op] = true
			}
		}
		set[r] = append(set[r], i)
	}
	if len(depths) == 0 {
		return false
	}
	changed := false
	for i := range min(n, p.graph) {
		nd := &p.nodes[i]
		if len(nd.Kids) == 0 || !(pureNode(nd.Op, len(nd.Kids)) || nd.Op == "load" || nd.Op == "loadb") {
			continue
		}
		// The innermost loop x is a value of.
		d, found := uint64(0), false
		for _, dd := range depths {
			if (!found || dd > d) && variant(dd, i) {
				d, found = dd, true
			}
		}
		if !found {
			continue
		}
		if !initOps[d][nd.Op] {
			continue
		}
		memo := p.loopMemo(d)
		if _, done := memo.introduced[i]; done {
			continue
		}
		u := unfolding{p: p, d: d, variant: variant, first: memo.first, shifted: memo.shifted, memo: memo}
		s, ok := u.sigma(i)
		if !ok {
			continue
		}
		others := inits[d][p.find(s)]
		if len(others) == 0 {
			continue
		}
		nx, ok := u.next(i)
		if !ok {
			continue
		}
		switch nd.Op {
		case "add", "sub", "mul", "shl":
			delta, ok := p.addNode("sub", 0, "", []int32{nx, i})
			if !ok {
				return changed
			}
			if nx, ok = p.addNode("add", 0, "", []int32{i, delta}); !ok {
				return changed
			}
		}
		m, ok := p.addNode("mu", d, "", []int32{s, nx})
		if !ok {
			return changed
		}
		if memo.introduced == nil {
			memo.introduced = map[int32]int32{}
		}
		memo.introduced[i] = m
		for k, o := range others {
			if k == maxMuPartners {
				break
			}
			memo.pairs = append(memo.pairs, [2]int32{i, o})
		}
		memo.fresh = true
		changed = p.union(i, m) || changed
	}
	return p.matchMus(depths, members) || changed
}

// maxMuPartners bounds the mus one value is matched against, and
// matchSteps the member pairs matchMus compares in one round.
const (
	maxMuPartners = 4
	matchSteps    = 1 << 15
)

// matchMus unions each value given a mu with the other program's mu it
// starts with when their classes are bisimilar (eclassBisim): the two
// are then the same stream. Pairs are retried only when classes changed
// since they last failed.
func (p *prover) matchMus(depths []uint64, members *classMembers) bool {
	b := eclassBisim{p: p, members: members, steps: matchSteps}
	changed := false
	for _, d := range depths {
		memo := p.unfoldMemo[d]
		if memo == nil || len(memo.pairs) == 0 || !memo.fresh && memo.matchedAt == p.unions {
			continue
		}
		live := memo.pairs[:0]
		for _, pr := range memo.pairs {
			x, y := p.find(pr[0]), p.find(pr[1])
			if x == y {
				continue
			}
			if b.steps > 0 && b.equal(x, y) {
				for _, q := range b.related {
					changed = p.union(q[0], q[1]) || changed
				}
				continue
			}
			live = append(live, pr)
		}
		memo.pairs, memo.fresh, memo.matchedAt = live, false, p.unions
	}
	return changed
}

// eclassBisim decides bisimilarity of classes over all their members: a
// pair of classes is related when some member of each has the same
// label and operands in related classes (a commutative pair in either
// order). A pair on the path of the search is assumed related only
// through a cycle back to it that descends (loopMove). The pairs a
// successful search relates are then a relation in which every pair is
// justified by member pairs whose operands are related and every closed
// walk descends: a walk from the search's tree into a pair's subtree
// takes the tree edges down to every pair it visits and leaves the
// subtree only by a cycle checked at an ancestor, so each of its edges
// is on a checked cycle within the walk, and the least loosened depth's
// cycle decreases a lower one. The relation is then contained in
// equality.
type eclassBisim struct {
	p       *prover
	members *classMembers
	path    [][2]int32       // the pairs being decided, outermost first
	into    []loopMove       // the edge from the pair before, along path
	onPath  []int32          // by class root: the pairs of path it is in
	pathAt  map[[2]int32]int // the index on path of each pair on it
	related [][2]int32       // the pairs decided related by the current search
	failed  map[[2]int32]bool
	steps   int // member pairs left to compare this round
	// headed memoizes byHeader per class root: a span of headArena and
	// the mask of its header hashes.
	headed    map[int32]headedSpan
	headArena []int32
}

// headedSpan is a class's byHeader list, headArena[lo:hi], and the set
// of its header hashes modulo 64 as a bit mask.
type headedSpan struct {
	lo, hi int32
	mask   uint64
}

// byHeader lists the members with operands of class y (in the snapshot)
// sorted by header hash, then in node order: the members match pairs
// with a member of x are the run of x's header hash, in member order.
// mask has bit h mod 64 set for every hash h of the list, so most members
// of x with no partner are passed over without a search. The snapshot is
// fixed for the search, so the list is built once per class.
func (b *eclassBisim) byHeader(y int32) ([]int32, uint64) {
	if s, ok := b.headed[y]; ok {
		return b.headArena[s.lo:s.hi:s.hi], s.mask
	}
	if b.headed == nil {
		b.headed = map[int32]headedSpan{}
	}
	p := b.p
	lo := len(b.headArena)
	mask := uint64(0)
	for ly := b.members.first(y); ly != 0; ly = b.members.next[ly-1] {
		if len(p.nodes[ly-1].Kids) > 0 {
			b.headArena = append(b.headArena, ly-1)
			mask |= 1 << (p.headerHashes[ly-1] & 63)
		}
	}
	hi := len(b.headArena)
	slices.SortFunc(b.headArena[lo:hi], func(m, n int32) int {
		return cmp.Or(cmp.Compare(p.headerHashes[m], p.headerHashes[n]), cmp.Compare(m, n))
	})
	b.headed[y] = headedSpan{int32(lo), int32(hi), mask}
	return b.headArena[lo:hi:hi], mask
}

// equal reports whether classes x and y are related, leaving in related
// the pairs that relate them.
func (b *eclassBisim) equal(x, y int32) bool {
	if b.failed == nil {
		b.failed = map[[2]int32]bool{}
	}
	b.path, b.into, b.related = b.path[:0], b.into[:0], b.related[:0]
	if len(b.onPath) < len(b.p.nodes) {
		b.onPath = make([]int32, len(b.p.nodes))
		b.pathAt = map[[2]int32]int{}
	}
	return b.match(x, y, stay)
}

// match decides x and y, reached by edge e.
func (b *eclassBisim) match(x, y int32, e loopMove) bool {
	p := b.p
	x, y = p.find(x), p.find(y)
	if x == y {
		return true
	}
	if y < x {
		x, y = y, x
	}
	key := [2]int32{x, y}
	// A pair on the path is assumed related when the cycle back to it,
	// the edges into the pairs after it and e, descends.
	if b.onPath[x] > 0 && b.onPath[y] > 0 {
		if at, ok := b.pathAt[key]; ok {
			cycle := e
			for _, into := range b.into[at+1:] {
				cycle = cycle.then(into)
			}
			return cycle.descends()
		}
	}
	if b.failed[key] {
		return false
	}
	at, mark := len(b.path), len(b.related)
	b.path, b.into = append(b.path, key), append(b.into, e)
	b.onPath[x]++
	b.onPath[y]++
	b.pathAt[key] = at
	defer func() {
		b.path, b.into = b.path[:at], b.into[:at]
		b.onPath[x]--
		b.onPath[y]--
		delete(b.pathAt, key)
	}()
	ys, mask := b.byHeader(y)
	for lx := b.members.first(x); lx != 0 && len(ys) > 0; lx = b.members.next[lx-1] {
		hx := p.headerHashes[lx-1]
		if mask>>(hx&63)&1 == 0 {
			continue
		}
		nx := &p.nodes[lx-1]
		if len(nx.Kids) == 0 {
			continue
		}
		k, _ := slices.BinarySearchFunc(ys, hx, func(m int32, h uint64) int { return cmp.Compare(p.headerHashes[m], h) })
		for ; k < len(ys) && p.headerHashes[ys[k]] == hx; k++ {
			ny := &p.nodes[ys[k]]
			if nx.Op != ny.Op || nx.Imm != ny.Imm || nx.Text != ny.Text || len(nx.Kids) != len(ny.Kids) {
				continue
			}
			if b.steps--; b.steps < 0 {
				return false
			}
			if b.operands(nx, ny) {
				b.related = append(b.related, key)
				return true
			}
			b.related = b.related[:mark]
		}
	}
	b.failed[key] = true
	return false
}

// operands matches the operands of nx and ny pairwise, trying both
// orders of a commutative pair.
func (b *eclassBisim) operands(nx, ny *Node) bool {
	c := CommutedPair(nx.Op, len(nx.Kids))
	mark := len(b.related)
	try := func(swap bool) bool {
		for k := range nx.Kids {
			j := k
			if swap && k == c {
				j = c + 1
			} else if swap && k == c+1 {
				j = c
			}
			if !b.match(nx.Kids[k], ny.Kids[j], moveOf(nx, k)) {
				b.related = b.related[:mark]
				return false
			}
		}
		return true
	}
	return try(false) || c >= 0 && try(true)
}

// memberBisimilar decides whether classes a and b are related by
// eclassBisim over the final classes, within matchSteps member pairs:
// the representatives bisimilar compares are one member per class, and
// a loop one program indexes by a counter (base + 8·i) and the other
// advances as a pointer (a mu) has each form in its own program's class
// only, the other added by mu introduction, whose matching waits on the
// loop's initial values: those of an inner loop meet only when the
// enclosing loops do, which bisimulation decides last.
func (p *prover) memberBisimilar(a, b int32) bool {
	n := int32(len(p.nodes))
	members := &classMembers{heads: make([]int32, n), next: make([]int32, n)}
	for i := n - 1; i >= 0; i-- {
		r := p.find(i)
		members.next[i], members.heads[r] = members.heads[r], i+1
	}
	bs := eclassBisim{p: p, members: members, steps: matchSteps}
	return bs.equal(a, b)
}

// konstNode is the constant v (within the budget, else node 0's class
// is never used: callers check addNode's ok on the nodes over it).
func (p *prover) konstNode(v uint64) int32 {
	c, _ := p.addNode("const", v, "", nil)
	return c
}
