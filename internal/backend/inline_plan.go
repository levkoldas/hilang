package backend

import (
	"math"
	"math/bits"
	"slices"
)

// planInlining chooses, for every legal caller→callee edge, inline-all or
// keep-call, minimizing over the whole call graph
//
//	Σ_alive f size'(f) + Σ_kept edges 6·W(e)
//
// where size'(f) = functionSize(f) + Σ_inlined edges e of f
// n(e)·(size'(callee) − (len(args)+2)), alive(f) = entry or some kept edge
// from an alive caller, W(e) = Σ over its sites of 8^min(loopDepth,4) times
// 16 hot / 4 normal / 1 cold. A kept edge costs once per copy of its
// caller's code (the caller itself when alive, plus every copy inlined
// elsewhere). Hard constraints: caller ≤ inlineCallerCap instructions and
// 16·size' ≤ SizeBudget when set. Edges out of the callers in done are
// pinned to keep-call: those callers were already processed, so the calls
// left in their bodies stay. The search is depth-first branch-and-bound
// over the edges, callers first, from the better of the best-improvement
// local searches started at all-inlined and at none, pruned by an
// admissible bound (lowerBound): it prunes only subtrees whose bound
// exceeds the incumbent, so a finished search is exact. With E ≤
// inlineExactEdges it always runs to the end (when only the entry calls
// distinct leaves, a Gray-code enumeration with O(1) updates decides it
// instead); above that it stops after inlineSearchLimit evaluations.
// Ties: fewer inlined edges, then lexicographic edge order. exact reports
// that the plan is proved optimal.
func planInlining(m *Module, sccs [][]int, done map[string]bool) (plan map[[2]string]bool, exact bool) {
	plan, exact, _, _ = planInliningWithStats(m, sccs, done)
	return plan, exact
}

// planInliningWithStats solves the whole-module inlining plan by decomposing
// free edges into weakly-connected call-graph components and solving each
// component under the unified monotone evaluation budget inlineSearchBudget.
func planInliningWithStats(m *Module, sccs [][]int, done map[string]bool) (plan map[[2]string]bool, exact bool, totalEvals int, budgetHits int) {
	p := newInlinePlanner(m, sccs)
	e := len(p.edges)
	plan = make(map[[2]string]bool, e)
	if e == 0 {
		return plan, true, 0, 0
	}
	free := make([]int, 0, e)
	for k := range p.edges {
		ed := &p.edges[k]
		if !done[m.Functions[ed.caller].Name] {
			free = append(free, k)
		}
	}
	best := make([]bool, e)
	exact = true
	if len(free) > 0 {
		flat := len(free) == e && len(free) <= inlineExactEdges && len(p.fixed) == 0 && p.entry >= 0 && p.byFrom[p.entry].hi-p.byFrom[p.entry].lo == e
		var mask uint32
		if flat {
			mask, flat = p.exactFlat()
		}
		if flat {
			totalEvals = 1 << len(free)
			for i, k := range free {
				best[k] = mask&(1<<(len(free)-1-i)) != 0
			}
		} else {
			p.prepareScoring()
			comps := p.freeComponents(free)
			for _, comp := range comps {
				if len(comp) == 0 {
					continue
				}
				cBest, cExact, evals := p.branchAndBound(comp, inlineSearchBudget)
				totalEvals += evals
				if !cExact {
					exact = false
					budgetHits++
				}
				for _, k := range comp {
					best[k] = cBest[k]
				}
			}
		}
	}
	for k := range p.edges {
		ed := &p.edges[k]
		plan[[2]string{m.Functions[ed.caller].Name, m.Functions[ed.callee].Name}] = best[k]
	}
	return plan, exact, totalEvals, budgetHits
}

// freeComponents partitions free edges into weakly-connected components over
// their endpoint functions.
func (p *inlinePlanner) freeComponents(free []int) [][]int {
	if len(free) <= 1 {
		return [][]int{free}
	}
	n := len(p.size)
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	find := func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	unite := func(a, b int) {
		ra, rb := find(a), find(b)
		if ra != rb {
			if ra < rb {
				parent[rb] = ra
			} else {
				parent[ra] = rb
			}
		}
	}
	for _, k := range free {
		ed := &p.edges[k]
		unite(ed.caller, ed.callee)
	}
	for _, f := range p.fixed {
		unite(f.caller, f.callee)
	}
	byRoot := map[int][]int{}
	var roots []int
	for _, k := range free {
		r := find(p.edges[k].caller)
		if _, ok := byRoot[r]; !ok {
			roots = append(roots, r)
		}
		byRoot[r] = append(byRoot[r], k)
	}
	slices.Sort(roots)
	comps := make([][]int, 0, len(roots))
	for _, r := range roots {
		comps = append(comps, byRoot[r])
	}
	return comps
}

// inlineExactEdges caps the Gray-code flat leaf fast path (fits in uint32).
// inlineSearchBudget is the unified monotone evaluation budget per connected
// component (eliminating the abrupt 20→21 budget cliff).
const (
	inlineExactEdges   = 20
	inlineSearchBudget = 1 << 20
)

// exactFlat scores the case where only the entry has calls and each
// callee is a distinct leaf. Keeping an edge costs the leaf body and
// the call overhead; inlining it replaces both with growth at the entry.
func (p *inlinePlanner) exactFlat() (uint32, bool) {
	// Bound intermediate size arithmetic to int and cost arithmetic to
	// the exact integer range of the original float64 scorer.
	const limit = min(math.MaxInt/((inlineExactEdges+1)*16), 1<<45)
	entrySize := p.size[p.entry]
	if entrySize < 0 || entrySize > limit {
		return 0, false
	}
	var growth [inlineExactEdges]int
	var delta [inlineExactEdges]int64
	cost := int64(entrySize)
	for i := range p.edges {
		e := &p.edges[i]
		leaf := p.size[e.callee]
		if leaf < 0 || leaf > limit || e.sites <= 0 || e.sites > limit/max(1, leaf) ||
			e.argCost < 0 || e.argCost > limit || e.weight > float64(limit/6) {
			return 0, false
		}
		bit := len(p.edges) - 1 - i
		growth[bit] = e.sites*leaf - e.argCost
		kept := int64(leaf) + int64(6*e.weight)
		delta[bit] = int64(growth[bit]) - kept
		cost += kept
	}
	size, bestCost := entrySize, cost
	budget := p.m.Functions[p.entry].Facts.SizeBudget
	var mask, best uint32
	// In binary-reflected Gray order, only one edge changes per step.
	for step := uint32(1); step < 1<<len(p.edges); step++ {
		bit := bits.TrailingZeros32(step)
		flag := uint32(1) << bit
		if mask&flag == 0 {
			size += growth[bit]
			cost += delta[bit]
		} else {
			size -= growth[bit]
			cost -= delta[bit]
		}
		mask ^= flag
		if size <= inlineCallerCap && (budget <= 0 || 16*size <= budget) &&
			(cost < bestCost || cost == bestCost && betterInlineMask(mask, best)) {
			best, bestCost = mask, cost
		}
	}
	return best, true
}

func betterInlineMask(a, b uint32) bool {
	x, y := bits.OnesCount32(a), bits.OnesCount32(b)
	// The first free edge is the most significant bit.
	return x < y || x == y && a > b
}

// branchAndBound minimizes cost over the free edges (the others keep
// their calls), callers first, stopping after limit evaluations when limit
// is positive. It reports whether the search finished.
func (p *inlinePlanner) branchAndBound(free []int, limit int) ([]bool, bool, int) {
	e := len(p.edges)
	n := len(p.size)
	work := make([]float64, 2*n)
	p.grow, p.cheaper = work[:n:n], work[n:]
	none := make([]bool, e)
	all := make([]bool, e)
	for _, k := range free {
		all[k] = true
	}
	best, bestCost := p.descendOver(none, free)
	if b, cb := p.descendOver(all, free); better(cb, b, bestCost, best) {
		best, bestCost = b, cb
	}
	rank := make([]int, len(p.m.Functions))
	for i, f := range p.order {
		rank[f] = i
	}
	order := slices.Clone(free)
	slices.SortStableFunc(order, func(a, b int) int { return rank[p.edges[b].caller] - rank[p.edges[a].caller] })
	assign := make([]int8, e) // 0 keep, 1 inline, -1 undecided
	for _, k := range free {
		assign[k] = -1
	}
	cur := make([]bool, e)
	evals := 0
	var search func(d int) bool
	search = func(d int) bool {
		if evals++; limit > 0 && evals > limit {
			return false
		}
		if d == len(order) {
			if c := p.cost(cur); better(c, cur, bestCost, best) {
				bestCost = c
				copy(best, cur)
			}
			return true
		}
		if p.lowerBound(assign) > bestCost {
			return true
		}
		k := order[d]
		first := int8(0)
		if best[k] {
			first = 1
		}
		for _, v := range [2]int8{first, 1 - first} {
			assign[k] = v
			cur[k] = v == 1
			if !search(d + 1) {
				return false
			}
		}
		assign[k] = -1
		return true
	}
	finished := search(0)
	return best, finished, evals
}

// lowerBound bounds cost from below over every completion of assign
// (-1 undecided): sizes count an undecided edge only when inlining it can
// shrink its caller, copies and liveness count only decided edges (both
// only grow as edges are decided), an undecided edge of an alive caller
// adds the cheaper of its call term and its caller's growth, and a
// function not yet alive contributes at most its negative size. A
// decided-inlined caller already over its cap is infeasible.
func (p *inlinePlanner) lowerBound(assign []int8) float64 {
	n := len(p.size)
	size := p.workSize
	for _, f := range p.sizeOrder {
		size[f] = p.size[f]
		grew := false
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			ed := &p.edges[k]
			switch d := ed.sites*size[ed.callee] - ed.argCost; assign[k] {
			case 1:
				size[f] += d
				grew = true
			case -1:
				size[f] += min(0, d)
			}
		}
		if grew {
			if size[f] > inlineCallerCap {
				return math.Inf(1)
			}
			if b := p.m.Functions[f].Facts.SizeBudget; b > 0 && 16*size[f] > b {
				return math.Inf(1)
			}
		}
	}
	copies, alive := p.copies, p.alive
	clear(copies)
	clear(alive)
	if p.entry >= 0 {
		alive[p.entry] = true
	}
	for _, f := range p.exports {
		alive[f] = true
	}
	for i := len(p.flowOrder) - 1; i >= 0; i-- {
		f := p.flowOrder[i]
		if alive[f] {
			copies[f]++
		}
		if copies[f] == 0 {
			continue
		}
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			ed := &p.edges[k]
			switch assign[k] {
			case 1:
				copies[ed.callee] += copies[f] * float64(ed.sites)
			case 0:
				alive[ed.callee] = true
			}
		}
		for k, end := p.fixedF[f].lo, p.fixedF[f].hi; k < end; k++ {
			alive[p.fixed[k].callee] = true
		}
	}
	total := 0.0
	// Undecided edges of alive callers into a callee not yet alive: either
	// all are inlined (each grows its caller), or one is kept and the
	// callee becomes alive.
	grow, cheaper := p.grow, p.cheaper
	clear(grow)
	clear(cheaper)
	for f := range n {
		if alive[f] {
			total += float64(size[f])
		} else {
			total += float64(min(0, size[f]))
		}
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			ed := &p.edges[k]
			switch assign[k] {
			case 0:
				total += copies[f] * 6 * ed.weight
			case -1:
				// Keeping costs the call term, inlining grows the alive
				// caller beyond the min(0, d) already counted.
				if !alive[f] {
					continue
				}
				g := float64(max(0, ed.sites*size[ed.callee]-ed.argCost))
				c := min(copies[f]*6*ed.weight, g)
				if alive[ed.callee] {
					total += c
				} else {
					grow[ed.callee] += g
					cheaper[ed.callee] += c
				}
			}
		}
		for k, end := p.fixedF[f].lo, p.fixedF[f].hi; k < end; k++ {
			total += copies[f] * 6 * p.fixed[k].weight
		}
	}
	for c := range n {
		if grow[c] > 0 || cheaper[c] > 0 {
			total += min(grow[c], float64(max(0, size[c]))+cheaper[c])
		}
	}
	return total
}

// better orders assignments by cost, then fewer inlined edges, then
// lexicographically (an inlined earlier edge first).
func better(c float64, a []bool, d float64, b []bool) bool {
	if c != d {
		return c < d
	}
	na, nb := countTrue(a), countTrue(b)
	if na != nb {
		return na < nb
	}
	for k := range a {
		if a[k] != b[k] {
			return a[k]
		}
	}
	return false
}

func countTrue(xs []bool) int {
	n := 0
	for _, x := range xs {
		if x {
			n++
		}
	}
	return n
}

type inlineEdge struct {
	caller, callee int
	sites          int     // n(e)
	argCost        int     // Σ over sites of len(args)+2
	weight         float64 // W(e)
	legal          bool
}

type inlineRange struct{ lo, hi int }

type inlinePlanner struct {
	m *Module
	// exports are the exported functions (separate.go): live like the
	// entry, whatever calls them.
	exports []int
	order   []int // callees before callers
	size    []int
	edges   []inlineEdge  // legal edges, the decision variables
	fixed   []inlineEdge  // illegal edges, always kept
	byFrom  []inlineRange // per-function ranges in edges
	fixedF  []inlineRange // per-function ranges in fixed
	entry   int

	sizeOrder, flowOrder  []int // callees before callers, skipping functions without relevant outgoing edges
	workSize              []int
	alive                 []bool
	copies, grow, cheaper []float64
}

func (p *inlinePlanner) prepareScoring() {
	// Leaf sizes stay constant; every other callee's size is overwritten
	// before its callers read it because legal edges cross SCCs.
	p.workSize = slices.Clone(p.size)
	p.copies = make([]float64, len(p.size))
	p.alive = make([]bool, len(p.size))
	for _, f := range p.order {
		if p.byFrom[f].lo != p.byFrom[f].hi {
			p.sizeOrder = append(p.sizeOrder, f)
		}
		if p.byFrom[f].lo != p.byFrom[f].hi || p.fixedF[f].lo != p.fixedF[f].hi {
			p.flowOrder = append(p.flowOrder, f)
		}
	}
}

func newInlinePlanner(m *Module, sccs [][]int) *inlinePlanner {
	n := len(m.Functions)
	p := &inlinePlanner{m: m, size: make([]int, n), byFrom: make([]inlineRange, n), fixedF: make([]inlineRange, n), entry: -1}
	index := make(map[string]int, n)
	sccOf := make([]int, n)
	cyclic := make([]bool, n)
	for s, scc := range sccs {
		for _, f := range scc {
			sccOf[f] = s
			cyclic[f] = len(scc) > 1
			p.order = append(p.order, f)
		}
	}
	for i := range m.Functions {
		index[m.Functions[i].Name] = i
		p.size[i] = functionSize(&m.Functions[i])
		if m.Functions[i].Name == m.Entry {
			p.entry = i
		}
		if slices.Contains(m.Exports, m.Functions[i].Name) {
			p.exports = append(p.exports, i)
		}
	}
	var agg []inlineEdge // indexed by callee; only touched entries are reset
	var targets []int
	for f := range m.Functions {
		fn := &m.Functions[f]
		var cfg *cfgInfo
		targets = targets[:0]
		for b := range fn.Blocks {
			blk := &fn.Blocks[b]
			var weight float64
			heat := 4.0
			switch {
			case blk.Hot:
				heat = 16
			case blk.Cold:
				heat = 1
			}
			for i := range blk.Insts {
				inst := &blk.Insts[i]
				if inst.Op != OpCall {
					continue
				}
				c, ok := index[inst.Target]
				if !ok {
					continue
				}
				if weight == 0 {
					depth := 0
					// A lone block without a branch cannot be in a loop.
					if len(fn.Blocks) > 1 || blk.Term.Kind == TermBranch || blk.Term.Kind == TermIf {
						if cfg == nil {
							cfg = analyzeCFG(fn)
						}
						if cfg.reachable(b) {
							depth = min(cfg.loopDepth(b), 4)
						}
					}
					weight = float64(uint64(1)<<(3*depth)) * heat
				}
				if agg == nil {
					agg = make([]inlineEdge, n)
				}
				ed := &agg[c]
				if ed.sites == 0 {
					*ed = inlineEdge{caller: f, callee: c,
						legal: sccOf[f] != sccOf[c] && !cyclic[c] && legalInline(m, fn, &m.Functions[c])}
					targets = append(targets, c)
				}
				ed.sites++
				ed.argCost += len(inst.Args) + 2
				ed.weight += weight
			}
		}
		slices.SortFunc(targets, func(a, b int) int {
			if m.Functions[a].Name < m.Functions[b].Name {
				return -1
			}
			return 1
		})
		p.byFrom[f].lo, p.fixedF[f].lo = len(p.edges), len(p.fixed)
		for _, c := range targets {
			ed := agg[c]
			agg[c] = inlineEdge{}
			if ed.legal {
				p.edges = append(p.edges, ed)
			} else {
				p.fixed = append(p.fixed, ed)
			}
		}
		p.byFrom[f].hi, p.fixedF[f].hi = len(p.edges), len(p.fixed)
	}
	return p
}

// cost evaluates one assignment; infeasible assignments cost +Inf.
func (p *inlinePlanner) cost(inline []bool) float64 {
	n := len(p.size)
	size := p.workSize
	for _, f := range p.sizeOrder {
		size[f] = p.size[f]
		grew := false
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			if inline[k] {
				ed := &p.edges[k]
				size[f] += ed.sites*size[ed.callee] - ed.argCost
				grew = true
			}
		}
		if grew {
			if size[f] > inlineCallerCap {
				return math.Inf(1)
			}
			if b := p.m.Functions[f].Facts.SizeBudget; b > 0 && 16*size[f] > b {
				return math.Inf(1)
			}
		}
	}
	// Callers first: copies of each function's code and liveness.
	copies, alive := p.copies, p.alive
	clear(copies)
	clear(alive)
	if p.entry >= 0 {
		alive[p.entry] = true
	}
	for _, f := range p.exports {
		alive[f] = true
	}
	for i := len(p.flowOrder) - 1; i >= 0; i-- {
		f := p.flowOrder[i]
		if alive[f] {
			copies[f]++
		}
		if copies[f] == 0 {
			continue
		}
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			ed := &p.edges[k]
			if inline[k] {
				copies[ed.callee] += copies[f] * float64(ed.sites)
			} else {
				alive[ed.callee] = true
			}
		}
		for k, end := p.fixedF[f].lo, p.fixedF[f].hi; k < end; k++ {
			alive[p.fixed[k].callee] = true
		}
	}
	total := 0.0
	for f := range n {
		if alive[f] {
			total += float64(size[f])
		}
		for k, end := p.byFrom[f].lo, p.byFrom[f].hi; k < end; k++ {
			if !inline[k] {
				total += copies[f] * 6 * p.edges[k].weight
			}
		}
		for k, end := p.fixedF[f].lo, p.fixedF[f].hi; k < end; k++ {
			total += copies[f] * 6 * p.fixed[k].weight
		}
	}
	return total
}

// descendOver runs best-improvement single flips of the free edges,
// updating the starting assignment in place.
func (p *inlinePlanner) descendOver(cur []bool, free []int) ([]bool, float64) {
	c := p.cost(cur)
	for {
		bestK, bestC := -1, c
		for _, k := range free {
			cur[k] = !cur[k]
			if nc := p.cost(cur); nc < bestC {
				bestK, bestC = k, nc
			}
			cur[k] = !cur[k]
		}
		if bestK < 0 {
			return cur, c
		}
		cur[bestK] = !cur[bestK]
		c = bestC
	}
}

// legalInline reports whether callee may be inlined into caller at all:
// not the entry, not caller itself, and not under a contract that
// ct-restrict, flow-check-ir or no-alloc-verify check on the function's own
// body. Mutual recursion (one call-graph SCC) is excluded by the callers;
// self recursion is checked at splice time (callsItself), since tail
// recursion has usually become a loop by then.
func legalInline(m *Module, caller, callee *Function) bool {
	if callee.Name == m.Entry || callee.Name == caller.Name {
		return false
	}
	return len(callee.Facts.Secret) == 0 && len(callee.Facts.FlowSecret) == 0 && !callee.Facts.NoAlloc
}
