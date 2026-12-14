package backend

import (
	"math/bits"
	"slices"
)

// cfgInfo is a snapshot of one function's control-flow structure. Blocks are
// numbered by their index in fn.Blocks; the snapshot is invalidated by any
// edit to blocks or terminators.
//
// Dominators use the Cooper–Harvey–Kennedy iterative algorithm over reverse
// postorder ("A Simple, Fast Dominance Algorithm", 2001): O(N·d) where d is
// the loop-nesting depth of the CFG, which beats Lengauer–Tarjan on the small,
// reducible graphs a structured frontend produces. Dominance queries are O(1)
// through preorder/postorder intervals of the dominator tree. Natural loops
// come from back edges whose head dominates their tail (reducible CFGs).
type cfgInfo struct {
	index    map[string]int
	succ     [][]int
	pred     [][]int
	rpo      []int // reachable blocks in reverse postorder
	order    []int // position in rpo, -1 when unreachable
	idom     []int // immediate dominator; the entry is its own; -1 unreachable
	children [][]int
	pre      []int // dominator-tree preorder number
	post     []int // dominator-tree postorder number
	loops    []loopInfo
	loopOf   []int // innermost loop containing the block, -1 for none
}

// loopInfo is one natural loop. Loops are ordered so that a parent precedes
// every loop it encloses.
type loopInfo struct {
	header  int
	parent  int
	depth   int
	size    int // number of blocks in body
	body    bitset
	latches []int
}

// buildCFG records the edges of a function without analyzing reachability.
func buildCFG(fn *Function) *cfgInfo {
	c := &cfgInfo{index: blockIndex(fn)}
	c.linkEdges(fn.Blocks)
	return c
}

// linkEdges uses the existing label index to record successors in terminator
// order and predecessors in block order, including parallel edges.
func (c *cfgInfo) linkEdges(blocks []Block) {
	n := len(blocks)
	rows := make([][]int, 2*n)
	c.succ, c.pred = rows[:n:n], rows[n:]
	var small [32]int
	counts := small[:min(n, len(small))]
	if n > len(small) {
		counts = make([]int, n)
	}
	edges := make([]int, 0, 2*n)
	for i := range blocks {
		t := &blocks[i].Term
		start := len(edges)
		switch t.Kind {
		case TermBranch:
			edges = append(edges, c.index[t.Then])
		case TermIf:
			edges = append(edges, c.index[t.Then], c.index[t.Else])
		default:
			continue
		}
		c.succ[i] = edges[start:len(edges):len(edges)]
		for _, s := range c.succ[i] {
			counts[s]++
		}
	}
	c.linkPredecessors(counts, len(edges))
}

func (c *cfgInfo) linkPredecessors(counts []int, edges int) {
	reserveRows(c.pred, counts, make([]int, edges))
	for b, succ := range c.succ {
		for _, s := range succ {
			c.pred[s] = append(c.pred[s], b)
		}
	}
}

// reserveRows partitions storage so that filling a row cannot affect its
// neighbors. Empty rows retain their nil slices.
func reserveRows[T any](rows [][]T, counts []int, storage []T) {
	off := 0
	for i, n := range counts {
		if n != 0 {
			rows[i] = storage[off : off : off+n]
			off += n
		}
	}
}

func reachableCFG(fn *Function) *cfgInfo {
	c := buildCFG(fn)
	if len(fn.Blocks) != 0 {
		c.computeRPO()
	}
	return c
}

func dominatorCFG(fn *Function) *cfgInfo {
	c := reachableCFG(fn)
	if len(c.rpo) != 0 {
		c.computeDominators()
	}
	return c
}

func analyzeCFG(fn *Function) *cfgInfo {
	c := dominatorCFG(fn)
	if len(c.rpo) != 0 {
		c.computeLoops()
	}
	return c
}

func (c *cfgInfo) computeRPO() {
	n := len(c.succ)
	order := make([]int, 2*n)
	c.order = order[:n:n]
	rpo := order[n:]
	for i := range c.order {
		c.order[i] = -1
	}
	type frame struct{ block, next int }
	var frames [32]frame
	stack := append(frames[:0], frame{block: 0})
	c.order[0] = 0
	start := n
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(c.succ[top.block]) {
			s := c.succ[top.block][top.next]
			top.next++
			if c.order[s] < 0 {
				c.order[s] = 0
				stack = append(stack, frame{block: s})
			}
			continue
		}
		start--
		rpo[start] = top.block
		stack = stack[:len(stack)-1]
	}
	c.rpo = rpo[start:]
	for i, b := range c.rpo {
		c.order[b] = i
	}
}

func (c *cfgInfo) computeDominators() {
	n := len(c.succ)
	dom := make([]int, 4*n)
	c.idom, c.pre, c.post, c.loopOf = dom[:n:n], dom[n:2*n:2*n], dom[2*n:3*n:3*n], dom[3*n:]
	for i := range c.idom {
		c.idom[i] = -1
	}
	c.idom[0] = 0
	intersect := func(a, b int) int {
		for a != b {
			for c.order[a] > c.order[b] {
				a = c.idom[a]
			}
			for c.order[b] > c.order[a] {
				b = c.idom[b]
			}
		}
		return a
	}
	for changed := true; changed; {
		changed = false
		for _, b := range c.rpo[1:] {
			newIdom := -1
			for _, p := range c.pred[b] {
				if c.idom[p] < 0 {
					continue
				}
				if newIdom < 0 {
					newIdom = p
				} else {
					newIdom = intersect(p, newIdom)
				}
				if newIdom == 0 {
					// No remaining predecessor can move the common
					// dominator above the entry.
					break
				}
			}
			if c.idom[b] != newIdom {
				c.idom[b] = newIdom
				changed = true
			}
		}
	}
	c.children = make([][]int, n)
	// Use preorder storage as child counts until the tree is ready.
	for _, b := range c.rpo[1:] {
		c.pre[c.idom[b]]++
	}
	reserveRows(c.children, c.pre, make([]int, len(c.rpo)-1))
	for _, b := range c.rpo[1:] {
		c.children[c.idom[b]] = append(c.children[c.idom[b]], b)
	}
	counter := 0
	type frame struct{ block, next int }
	var frames [32]frame
	stack := append(frames[:0], frame{block: 0})
	c.pre[0] = counter
	counter++
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(c.children[top.block]) {
			child := c.children[top.block][top.next]
			top.next++
			c.pre[child] = counter
			counter++
			stack = append(stack, frame{child, 0})
			continue
		}
		c.post[top.block] = counter
		counter++
		stack = stack[:len(stack)-1]
	}
}

func (c *cfgInfo) reachable(b int) bool { return c.order[b] >= 0 }

// dominates reports whether every path from the entry to b passes through a.
func (c *cfgInfo) dominates(a, b int) bool {
	if !c.reachable(a) || !c.reachable(b) {
		return false
	}
	return c.pre[a] <= c.pre[b] && c.post[b] <= c.post[a]
}

func (c *cfgInfo) computeLoops() {
	n := len(c.succ)
	for i := range c.loopOf {
		c.loopOf[i] = -1
	}
	byHeader := make(map[int]int)
	var loops []loopInfo
	var inline [32]int
	work := inline[:0]
	for order, tail := range c.rpo {
		for _, head := range c.succ[tail] {
			// Edges from a reachable tail have reachable targets, and
			// no forward edge in RPO can be a dominance back edge.
			if c.order[head] > order || c.pre[head] > c.pre[tail] || c.post[tail] > c.post[head] {
				continue
			}
			li, ok := byHeader[head]
			if !ok {
				li = len(loops)
				byHeader[head] = li
				loops = append(loops, loopInfo{header: head, body: newBitset(n), size: 1})
				loops[li].body.set(head)
			}
			l := &loops[li]
			l.latches = append(l.latches, tail)
			if l.body.has(tail) {
				continue
			}
			// Mark nodes as they are queued so converging predecessor
			// paths never add duplicate work.
			l.body.set(tail)
			l.size++
			work = append(work, tail)
			for len(work) > 0 {
				b := work[len(work)-1]
				work = work[:len(work)-1]
				for _, p := range c.pred[b] {
					if c.reachable(p) && !l.body.has(p) {
						l.body.set(p)
						l.size++
						work = append(work, p)
					}
				}
			}
		}
	}
	// Keep RPO discovery order for equal-sized loops.
	slices.SortStableFunc(loops, func(a, b loopInfo) int { return b.size - a.size })
	for i := range loops {
		l := &loops[i]
		// At this point loopOf holds the last earlier loop containing
		// each block, including the parent (if any) of this header.
		l.parent = c.loopOf[l.header]
		l.depth = 1
		if l.parent >= 0 {
			l.depth += loops[l.parent].depth
		}
		l.body.forEach(func(b int) { c.loopOf[b] = i })
	}
	c.loops = loops
}

// loopDepth is the number of loops enclosing b.
func (c *cfgInfo) loopDepth(b int) int {
	if l := c.loopOf[b]; l >= 0 {
		return c.loops[l].depth
	}
	return 0
}

// inLoop reports whether block b lies in loop l (or a loop nested in it).
func (c *cfgInfo) inLoop(l, b int) bool { return c.loops[l].body.has(b) }

// frequency estimates how often b executes relative to the entry: each loop
// level multiplies by 8 (capped at depth 6) and cold blocks are scaled down.
func (c *cfgInfo) frequency(fn *Function, b int) float64 {
	f := 1.0
	for d := min(c.loopDepth(b), 6); d > 0; d-- {
		f *= 8
	}
	switch {
	case fn.Blocks[b].Cold:
		f /= 64
	case fn.Blocks[b].Hot:
		f *= 8
	}
	return f
}

// bitset is a dense fixed-size set of small nonnegative integers.
type bitset []uint64

func newBitset(n int) bitset { return make(bitset, (n+63)>>6) }

func (s bitset) set(i int)         { s[i>>6] |= 1 << uint(i&63) }
func (s bitset) clear(i int)       { s[i>>6] &^= 1 << uint(i&63) }
func (s bitset) has(i int) bool    { return s[i>>6]&(1<<uint(i&63)) != 0 }
func (s bitset) copyFrom(o bitset) { copy(s, o) }

func (s bitset) count() int {
	n := 0
	for _, w := range s {
		n += bits.OnesCount64(w)
	}
	return n
}

// unionWith sets s |= o and reports whether s changed.
func (s bitset) unionWith(o bitset) bool {
	changed := false
	for i, w := range o {
		if merged := s[i] | w; merged != s[i] {
			s[i] = merged
			changed = true
		}
	}
	return changed
}

// forEach calls fn for every member in increasing order.
func (s bitset) forEach(fn func(int)) {
	for i, w := range s {
		for w != 0 {
			t := bits.TrailingZeros64(w)
			fn(i<<6 | t)
			w &= w - 1
		}
	}
}
