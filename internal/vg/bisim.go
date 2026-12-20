package vg

import (
	"bytes"
	"math/bits"
	"slices"
)

// bisimScratch is bisimUnion's reusable state: classes are states,
// numbered in the order of their first member.
type bisimScratch struct {
	rep, stateOf          []int32 // by node: class representative, state of a root
	roots                 []int32 // root of each state
	kidStart, kids        []int32 // successor states of each state
	predStart, preds      []int32 // predecessor states of each state
	pair                  []int8  // commutative pair of a state, or -1; -2 for choices
	elems, pos, blockOf   []int32 // states grouped by block, and their positions
	start, end            []int32 // block ranges in elems
	touchHead, touchNext  []int32 // one-based lists of touched states per block
	touched, queued       []bool
	queue, set, untouched []int32
	moving, first         []int32
	groups                []bisimGroup
	groupOf, used         []int32
	gtab                  []idSlot // signature table, all empty between uses
	sigs, ref             []int32
	order                 []int
	labelAt               []int32 // initial blocks: offsets of their labels
	labels                []byte
	labelIDs              idTable
	moves                 []loopMove // the move of each successor edge
	bad                   []bool     // states on an undescending cycle
	descent               descentScratch
}

// A bisimulation of a cyclic graph relates two values only when every
// cycle of its pairs descends. A value of the loops at depths 1…d is a
// function of their iteration counters t₁…t_d, and an operand edge moves
// them (loopMove): a mu's next value decreases its loop's counter, the
// operands of a loop exit and a mu's initial value read their loop at an
// unrelated iteration, and every other edge keeps them. A cycle descends
// when it decreases a counter of a lower depth than every counter it
// loosens, which makes the counters lexicographically smaller. A related
// pair unequal at some counters has an operand pair unequal at the
// counters its edge moves to, and around a descending cycle at
// lexicographically smaller ones, which cannot go on forever. A cycle
// that does not descend proves nothing: x = x + 0 after a union, or a
// value outside a loop unioned with the loop's exit and read by the
// loop's next value (a single-trip loop's addend), has many solutions.

// loopMove is what an operand edge does to the iteration counters: down
// is the least loop depth whose counter it decreases (a mu's next value:
// muₜ₊₁ is nextₜ), loose the least depth whose counter it sets to an
// unrelated iteration (a loop exit's operands, read at the exit
// iteration or at every iteration, and a mu's initial value); noDepth
// for none. A walk moves the counters by the least of each of its
// edges'.
type loopMove struct{ down, loose uint64 }

const noDepth = ^uint64(0)

// stay is an edge that leaves the counters unchanged.
var stay = loopMove{noDepth, noDepth}

// moveOf is the edge from n to its k-th operand.
func moveOf(n *Node, k int) loopMove {
	switch {
	case n.Op == "mu" && k == 1:
		return loopMove{n.Imm, noDepth}
	case n.Op == "mu" || n.Op == "eta":
		return loopMove{noDepth, n.Imm}
	}
	return stay
}

// then is the move of m followed by e.
func (m loopMove) then(e loopMove) loopMove {
	return loopMove{min(m.down, e.down), min(m.loose, e.loose)}
}

// descends reports whether the move decreases the counters
// lexicographically.
func (m loopMove) descends() bool { return m.down < m.loose }

// selfBound reports whether node i has an operand in its own class over
// an edge that does not descend (x + 0 or choice(c, x, ¬c, x) in x's
// class): as its class's representative it would put the class on a
// cycle that does not descend, which relates the class to no other.
func (p *prover) selfBound(i int32) bool {
	r, nd := p.find(i), &p.nodes[i]
	for k, kid := range nd.Kids {
		if p.find(kid) == r && !moveOf(nd, k).descends() {
			return true
		}
	}
	return false
}

// descentScratch is markUndescending's reusable state.
type descentScratch struct {
	index, low, comp, cursor, stack, call []int32
	levels                                []uint64
	badComp                               []bool
}

// markUndescending sets bad[s] for every state s on a closed walk that
// does not descend, of the graph whose state s has the edges kidStart[s]
// to kidStart[s+1], edge e to state kids[e] moving the counters by
// moves[e], and reports whether it set any. A closed walk does not
// descend exactly when, for some depth L, it decreases no counter below
// L and loosens one at most L (the least it loosens): it lies in a
// strongly connected component of the edges that decrease no counter
// below L, and holds an edge of the component that loosens one at most
// L. Every state of such a component is on such a walk, through that
// edge. The depths that matter are those some edge loosens, and noDepth
// for the walks that decrease nothing.
func (w *descentScratch) markUndescending(kidStart, kids []int32, moves []loopMove, bad []bool) bool {
	levels := w.levels[:0]
	for _, m := range moves {
		if m.loose != noDepth {
			levels = append(levels, m.loose)
		}
	}
	slices.Sort(levels)
	levels = append(slices.Compact(levels), noDepth)
	w.levels = levels
	n := len(kidStart) - 1
	marked := false
	for _, level := range levels {
		comp, comps := w.components(kidStart, kids, moves, level)
		badComp := slices.Grow(w.badComp[:0], comps)[:comps]
		clear(badComp)
		w.badComp = badComp
		found := false
		for s := range n {
			for e := kidStart[s]; e < kidStart[s+1]; e++ {
				if m := moves[e]; m.down >= level && m.loose <= level && comp[s] == comp[kids[e]] {
					badComp[comp[s]], found = true, true
				}
			}
		}
		if !found {
			continue
		}
		for s := range n {
			if badComp[comp[s]] {
				bad[s], marked = true, true
			}
		}
	}
	return marked
}

// components numbers the strongly connected components (Tarjan) of the
// edges that decrease no counter below level, and returns each state's
// component and their count.
func (w *descentScratch) components(kidStart, kids []int32, moves []loopMove, level uint64) ([]int32, int) {
	n := len(kidStart) - 1
	index := slices.Grow(w.index[:0], n)[:n] // 1-based visit order, 0 unvisited
	clear(index)
	low := slices.Grow(w.low[:0], n)[:n]
	comp := slices.Grow(w.comp[:0], n)[:n] // -1 while on the stack
	cursor := slices.Grow(w.cursor[:0], n)[:n]
	stack, call := w.stack[:0], w.call[:0]
	visited, comps := int32(0), int32(0)
	visit := func(s int32) {
		visited++
		index[s], low[s], cursor[s], comp[s] = visited, visited, kidStart[s], -1
		stack = append(stack, s)
		call = append(call, s)
	}
	for root := range int32(n) {
		if index[root] != 0 {
			continue
		}
		visit(root)
		for len(call) > 0 {
			s := call[len(call)-1]
			if e := cursor[s]; e < kidStart[s+1] {
				cursor[s]++
				if moves[e].down < level {
					continue
				}
				if t := kids[e]; index[t] == 0 {
					visit(t)
				} else if comp[t] < 0 {
					low[s] = min(low[s], index[t])
				}
				continue
			}
			call = call[:len(call)-1]
			if len(call) > 0 {
				up := call[len(call)-1]
				low[up] = min(low[up], low[s])
			}
			if low[s] == index[s] {
				for {
					t := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					comp[t] = comps
					if t == s {
						break
					}
				}
				comps++
			}
		}
	}
	w.index, w.low, w.comp, w.cursor, w.stack, w.call = index, low, comp, cursor, stack, call
	return comp, int(comps)
}

// bisimUnion unions every pair of classes that are bisimilar in the
// quotient graph (the coarsest stable refinement of the classes,
// labelled and linked as in bisimilar, a state on a cycle that does not
// descend related to no other), so equal loops built separately for the
// two programs meet before the rules that need equal operands run. It
// only runs on graphs with a mu: without cycles, congruence already
// merges every bisimilar pair.
//
// Refinement is incremental: a block keeps its members' signature (the
// blocks of their successors, commutative operands and choice pairs in
// canonical order) uniform except for the states touched since — the
// predecessors of states that moved to a new block. Splitting a block
// re-signs only its touched states, the untouched ones sharing one
// signature, and moves every part but the largest, so each state moves
// O(log n) times. The fixpoint is the coarsest stable partition, the
// one any refinement order reaches.
func (p *prover) bisimUnion() bool {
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
	n := len(p.nodes)
	w := &p.bisimWork
	// A state is labelled by one member of its class (any member denotes
	// the class): a constant, a parameter, else the first that is no loop
	// exit. An exit a rule has rewritten (an unfolded loop, an exit
	// selecting an invariant) is labelled by the rewrite, so a loop
	// unfolded on one side meets its peeled form on the other. A member
	// bound to its own class (selfBound) comes after all others.
	rank := func(i int32) int {
		r := 2
		switch p.nodes[i].Op {
		case "const":
			r = 0
		case "param":
			r = 1
		case "eta":
			r = 3
		}
		if p.selfBound(i) {
			r += 4
		}
		return r
	}
	rep := slices.Grow(w.rep[:0], n)[:n]
	for i := range rep {
		rep[i] = -1
	}
	stateOf := slices.Grow(w.stateOf[:0], n)[:n]
	roots := w.roots[:0]
	for i := range p.nodes {
		r := p.find(int32(i))
		cur := rep[r]
		if cur < 0 {
			stateOf[r] = int32(len(roots))
			roots = append(roots, r)
		}
		if cur < 0 || rank(int32(i)) < rank(cur) {
			rep[r] = int32(i)
		}
	}
	states := len(roots)

	// Successors, predecessors and operand symmetry per state.
	kidStart := slices.Grow(w.kidStart[:0], states+1)[:states+1]
	kids, moves := w.kids[:0], w.moves[:0]
	pair := slices.Grow(w.pair[:0], states)[:states]
	predStart := slices.Grow(w.predStart[:0], states+1)[:states+1]
	clear(predStart)
	for s, r := range roots {
		nd := &p.nodes[rep[r]]
		kidStart[s] = int32(len(kids))
		for j, k := range nd.Kids {
			t := stateOf[p.find(k)]
			kids, moves = append(kids, t), append(moves, moveOf(nd, j))
			predStart[t]++
		}
		pair[s] = int8(CommutedPair(nd.Op, len(nd.Kids)))
		if nd.Op == "choice" {
			pair[s] = -2
		}
	}
	kidStart[states] = int32(len(kids))
	total := int32(0)
	for t := range states {
		total += predStart[t]
		predStart[t] = total
	}
	predStart[states] = total
	preds := slices.Grow(w.preds[:0], int(total))[:total]
	for s := states - 1; s >= 0; s-- {
		for _, t := range kids[kidStart[s]:kidStart[s+1]] {
			predStart[t]--
			preds[predStart[t]] = int32(s)
		}
	}

	// Initial blocks by label, numbered in state order. A state on a
	// cycle that does not descend is related to no other: its block
	// holds it alone (with an empty label, never looked up).
	bad := slices.Grow(w.bad[:0], states)[:states]
	clear(bad)
	w.descent.markUndescending(kidStart, kids, moves, bad)
	w.moves, w.bad = moves, bad
	blockOf := slices.Grow(w.blockOf[:0], states)[:states]
	labelAt, labels := w.labelAt[:0], w.labels[:0]
	ids := &w.labelIDs
	ids.reset(states)
	for s, r := range roots {
		if bad[s] {
			blockOf[s] = int32(len(labelAt))
			labelAt = append(labelAt, int32(len(labels)))
			continue
		}
		lo := len(labels)
		labels = appendBisimLabel(labels, &p.nodes[rep[r]])
		label := labels[lo:]
		h := fnvString(fnvOffset, string(label))
		for {
			slot := ids.slot(h)
			b := ids.valAt(slot) - 1
			if b < 0 {
				b = int32(len(labelAt))
				labelAt = append(labelAt, int32(lo))
				ids.setSlot(slot, h, b+1)
				blockOf[s] = b
				break
			}
			end := int32(lo) // the last block's label ends where this one starts
			if b+1 < int32(len(labelAt)) {
				end = labelAt[b+1]
			}
			if bytes.Equal(labels[labelAt[b]:end], label) {
				labels = labels[:lo]
				blockOf[s] = b
				break
			}
			h++
		}
	}
	blocks := len(labelAt)
	w.labelAt, w.labels = labelAt, labels

	// Lay the blocks out in elems; every state starts touched, as no
	// block is known to be uniform yet.
	start := slices.Grow(w.start[:0], blocks)[:blocks]
	end := slices.Grow(w.end[:0], blocks)[:blocks]
	clear(end)
	for _, b := range blockOf {
		end[b]++
	}
	at := int32(0)
	for b := range blocks {
		start[b] = at
		at += end[b]
		end[b] = start[b]
	}
	elems := slices.Grow(w.elems[:0], states)[:states]
	pos := slices.Grow(w.pos[:0], states)[:states]
	touchHead := slices.Grow(w.touchHead[:0], blocks)[:blocks]
	clear(touchHead)
	touchNext := slices.Grow(w.touchNext[:0], states)[:states]
	touched := slices.Grow(w.touched[:0], states)[:states]
	for s, b := range blockOf {
		elems[end[b]], pos[s] = int32(s), end[b]
		end[b]++
		touched[s] = true
		touchNext[s], touchHead[b] = touchHead[b], int32(s)+1
	}
	queued := slices.Grow(w.queued[:0], blocks)[:blocks]
	queue := w.queue[:0]
	for b := range blocks {
		queued[b] = true
		queue = append(queue, int32(b))
	}

	set, untouched, sigs, ref, order := w.set[:0], w.untouched[:0], w.sigs[:0], w.ref[:0], w.order[:0]
	moving := w.moving[:0]
	groups, groupOf, used := w.groups[:0], w.groupOf[:0], w.used[:0]
	// signature appends the canonical successor blocks of state s.
	signature := func(out []int32, s int32) []int32 {
		lo := len(out)
		for _, t := range kids[kidStart[s]:kidStart[s+1]] {
			out = append(out, blockOf[t])
		}
		sig := out[lo:]
		switch c := pair[s]; {
		case c >= 0:
			if sig[c+1] < sig[c] {
				sig[c], sig[c+1] = sig[c+1], sig[c]
			}
		case c == -2:
			sortChoicePairs(sig)
		}
		return out
	}
	// move carves states (members of block b) off the end of b's range
	// into a new block.
	move := func(b int32, ms []int32) {
		nb := int32(len(start))
		for _, m := range ms {
			last := end[b] - 1
			other, pm := elems[last], pos[m]
			elems[pm], elems[last] = other, m
			pos[other], pos[m] = pm, last
			end[b]--
			blockOf[m] = nb
		}
		start = append(start, end[b])
		end = append(end, end[b]+int32(len(ms)))
		touchHead = append(touchHead, 0)
		queued = append(queued, false)
	}
	for head := 0; head < len(queue); head++ {
		b := queue[head]
		queued[b] = false
		set = set[:0]
		for s := touchHead[b]; s != 0; s = touchNext[s-1] {
			set = append(set, s-1)
		}
		touchHead[b] = 0
		size := int(end[b] - start[b])
		if size == 1 || len(set) == 0 {
			for _, s := range set {
				touched[s] = false
			}
			continue
		}
		arity := int(kidStart[set[0]+1] - kidStart[set[0]])
		sigs = sigs[:0]
		for _, s := range set {
			sigs = signature(sigs, s)
		}
		// The untouched members share one signature: any one's.
		ref = ref[:0]
		hasRef := len(set) < size
		if hasRef {
			for _, s := range elems[start[b]:end[b]] {
				if !touched[s] {
					ref = signature(ref, s)
					break
				}
			}
		}
		// Group the touched states by signature in first-seen order (a
		// hash table over the signatures, compared exactly on a hit); the
		// untouched states join the group of their signature, or form one
		// of their own.
		sigOf := func(i int) []int32 { return sigs[i*arity : (i+1)*arity] }
		groups = groups[:0]
		groupOf = slices.Grow(groupOf[:0], len(set))[:len(set)]
		tab, shift := w.groupTable(len(set))
		used = used[:0]
		probe := func(sig []int32, insert bool) int32 {
			h := uint64(fnvOffset)
			for _, v := range sig {
				h = fnvWord(h, uint64(uint32(v)))
			}
			for j := int((h * 0x9E3779B97F4A7C15) >> shift); ; j = (j + 1) & (len(tab) - 1) {
				s := &tab[j]
				if s.val == 0 {
					if !insert {
						return -1
					}
					s.key, s.val = h, int32(len(groups))+1
					used = append(used, int32(j))
					return s.val - 1
				}
				if s.key == h && slices.Equal(sigOf(groups[s.val-1].first), sig) {
					return s.val - 1
				}
			}
		}
		for i := range set {
			g := probe(sigOf(i), true)
			if int(g) == len(groups) {
				groups = append(groups, bisimGroup{first: i})
			}
			groupOf[i] = g
			groups[g].size++
		}
		refGroup := int32(-1)
		if hasRef {
			if refGroup = probe(ref, false); refGroup >= 0 {
				groups[refGroup].ref = true
				groups[refGroup].size += size - len(set)
			} else {
				groups = append(groups, bisimGroup{first: -1, size: size - len(set), ref: true})
			}
		}
		for _, j := range used {
			tab[j] = idSlot{}
		}
		if len(groups) == 1 {
			for _, s := range set {
				touched[s] = false
			}
			continue
		}
		keep := 0
		for g := range groups {
			if groups[g].size > groups[keep].size || groups[g].size == groups[keep].size && groups[g].ref && !groups[keep].ref {
				keep = g
			}
		}
		untouched = untouched[:0]
		if hasRef && !groups[keep].ref {
			for _, s := range elems[start[b]:end[b]] {
				if !touched[s] {
					untouched = append(untouched, s)
				}
			}
		}
		for _, s := range set {
			touched[s] = false
		}
		// Touched members by group: order[groups[g].lo:] in set order.
		at := 0
		for g := range groups {
			groups[g].lo, groups[g].fill = at, at
			at += groups[g].size
			if groups[g].ref {
				at -= size - len(set)
			}
		}
		order = slices.Grow(order[:0], len(set))[:len(set)]
		for i, g := range groupOf {
			order[groups[g].fill] = i
			groups[g].fill++
		}
		firstMoved := int32(len(start))
		for g, gr := range groups {
			if g == keep {
				continue
			}
			moving = moving[:0]
			if gr.ref {
				moving = append(moving, untouched...)
			}
			for _, i := range order[gr.lo:gr.fill] {
				moving = append(moving, set[i])
			}
			move(b, moving)
		}
		// The predecessors of every moved state are touched.
		for nb := firstMoved; nb < int32(len(start)); nb++ {
			for _, m := range elems[start[nb]:end[nb]] {
				for _, q := range preds[predStart[m]:predStart[m+1]] {
					if touched[q] {
						continue
					}
					touched[q] = true
					qb := blockOf[q]
					touchNext[q], touchHead[qb] = touchHead[qb], q+1
					if !queued[qb] {
						queued[qb] = true
						queue = append(queue, qb)
					}
				}
			}
		}
	}
	// Union each block into its lowest class: roots are the lowest
	// members of their classes, so states are in ascending root order.
	first := slices.Grow(w.first[:0], len(start))[:len(start)]
	for i := range first {
		first[i] = -1
	}
	changed := false
	for s, r := range roots {
		b := blockOf[s]
		if f := first[b]; f < 0 {
			first[b] = r
		} else {
			changed = p.union(f, r) || changed
		}
	}
	w.rep, w.stateOf, w.roots, w.kidStart, w.kids, w.pair = rep, stateOf, roots, kidStart, kids, pair
	w.predStart, w.preds, w.elems, w.pos, w.blockOf, w.first = predStart, preds, elems, pos, blockOf, first
	w.start, w.end, w.touchHead, w.touchNext, w.touched, w.queued = start, end, touchHead, touchNext, touched, queued
	w.queue, w.set, w.untouched, w.moving, w.sigs, w.ref, w.order = queue, set, untouched, moving, sigs, ref, order
	w.groups, w.groupOf, w.used = groups, groupOf, used
	return changed
}

// bisimGroup is one signature group of a block being split: its first
// touched member (an index into the touched states, -1 for the untouched
// states alone), its size including the untouched states it holds (ref),
// and its touched members' range [lo, fill) in order.
type bisimGroup struct {
	first, size, lo, fill int
	ref                   bool
}

// groupTable returns an empty power-of-two signature table for n
// entries at most half full, and its hash shift. Callers empty the slots
// they use.
func (w *bisimScratch) groupTable(n int) ([]idSlot, uint8) {
	size := 16
	for size < 2*n {
		size <<= 1
	}
	if len(w.gtab) < size {
		w.gtab = make([]idSlot, size)
	}
	return w.gtab[:size], uint8(64 - bits.Len(uint(size-1)))
}
