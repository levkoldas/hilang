package backend

import (
	"cmp"
	"encoding/binary"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"

	"hilang/internal/hash"
)

// planMemo holds the plans proved optimal in this process, by inputKey.
var planMemo sync.Map // hash.Hash → plannedInlining

type plannedInlining struct {
	plan  map[[2]string]bool
	nodes int
}

// inputKey is the content address of everything the plan depends on: the
// functions (name, size, size budget, entry, root, done) in order, the
// search order, and every edge with its sites, argument cost and weight.
func (p *inlinePlanner) inputKey(done map[string]bool) hash.Hash {
	var b []byte
	for i := range p.m.Functions {
		fn := &p.m.Functions[i]
		b = binary.AppendUvarint(b, uint64(len(fn.Name)))
		b = append(b, fn.Name...)
		b = binary.AppendVarint(b, int64(p.size[i]))
		b = binary.AppendVarint(b, int64(fn.Facts.SizeBudget))
		var flags byte
		if i == p.entry {
			flags |= 1
		}
		if slices.Contains(p.roots, i) {
			flags |= 2
		}
		if done[fn.Name] {
			flags |= 4
		}
		b = append(b, flags)
		for _, es := range [][]inlineEdge{p.edges[p.byFrom[i].lo:p.byFrom[i].hi], p.fixed[p.fixedF[i].lo:p.fixedF[i].hi]} {
			b = binary.AppendUvarint(b, uint64(len(es)))
			for _, ed := range es {
				b = binary.AppendUvarint(b, uint64(ed.callee))
				b = binary.AppendVarint(b, int64(ed.sites))
				b = binary.AppendVarint(b, int64(ed.argCost))
				b = binary.BigEndian.AppendUint64(b, math.Float64bits(ed.weight))
			}
		}
	}
	for _, f := range p.order {
		b = binary.AppendUvarint(b, uint64(f))
	}
	return hash.Bytes(b)
}

// planInlining chooses, for every legal caller→callee edge, inline-all or
// keep-call, minimizing over the whole call graph
//
//	Σ_alive f size'(f) + Σ_kept edges 6·W(e)
//
// where size'(f) = functionSize(f) + Σ_inlined edges e of f
// n(e)·(size'(callee) − (len(args)+2)), alive(f) = entry, root (export,
// spawned or address taken) or the callee of some kept edge from a
// reachable caller, W(e) = Σ over its sites of 8^min(loopDepth,4) times
// 16 hot / 4 normal / 1 cold. A kept edge costs once per copy of its
// caller's code (the caller itself when alive, plus every copy inlined
// elsewhere). Hard constraints: caller ≤
// inlineCallerCap instructions and 16·size' ≤ SizeBudget when set, for
// every caller that inlines something. Edges out of the callers in done are
// pinned to keep-call: those callers were already processed, so the calls
// left in their bodies stay. warm (the previous plan, may be nil) seeds
// the search's incumbent. Ties: fewer inlined edges, then lexicographic
// edge order (an inlined earlier edge first). exact reports that the plan
// is proved optimal (planSearch).
func planInlining(m *Module, sccs [][]int, done map[string]bool, warm map[[2]string]bool) (plan map[[2]string]bool, exact bool) {
	plan, exact, _ = planInliningWithStats(m, sccs, done, warm)
	return plan, exact
}

// planInliningWithStats is planInlining with the number of search nodes
// it took. A plan proved optimal is a deterministic function of the
// planner's inputs, whatever the warm start, so a problem solved before in
// this process (the pipeline plans the same call graph again when it
// lowers a module twice) is answered from planMemo.
func planInliningWithStats(m *Module, sccs [][]int, done map[string]bool, warm map[[2]string]bool) (plan map[[2]string]bool, exact bool, nodes int) {
	p := newInlinePlanner(m, sccs)
	if len(p.edges) == 0 {
		return map[[2]string]bool{}, true, 0
	}
	key := p.inputKey(done)
	if v, ok := planMemo.Load(key); ok {
		r := v.(plannedInlining)
		return maps.Clone(r.plan), true, r.nodes
	}
	s := newPlanSearch(p, done)
	for k := range p.edges {
		ed := &p.edges[k]
		s.best[k] = s.free[k] && warm[[2]string{m.Functions[ed.caller].Name, m.Functions[ed.callee].Name}]
	}
	exact = true
	for _, comp := range s.components() {
		if !s.solve(comp) {
			exact = false
		}
		nodes += s.nodes
	}
	plan = make(map[[2]string]bool, len(p.edges))
	for k := range p.edges {
		ed := &p.edges[k]
		plan[[2]string{m.Functions[ed.caller].Name, m.Functions[ed.callee].Name}] = s.best[k]
	}
	if exact {
		planMemo.Store(key, plannedInlining{maps.Clone(plan), nodes})
	}
	return plan, exact, nodes
}

// inlineSearchBudget bounds the nodes of the search of one component. The
// call graphs of real programs are solved far below it; past it the plan
// keeps the best assignment found and is reported as not exact.
const inlineSearchBudget = 1 << 20

// planSearch solves the plan exactly by branch-and-bound over the
// liveness of functions instead of over edges.
//
// Every function reachable from the entry or a root has code somewhere
// (a kept call makes the callee alive, an inlined one copies it), so only
// liveness is open: alive(g) holds for roots and for callees of pinned or
// illegal edges from reachable callers (forced), and otherwise exactly
// when some reachable caller keeps a call to g. Edges of unreachable
// callers change nothing but their callers' sizes and stay kept. With
// q(f) = size'(f) + the kept call costs inside one copy of f, the cost is
// Σ_alive q(f), and the weakly connected components of the reachable call
// graph are independent problems, solved one after the other.
//
// Once the liveness of every function is fixed, the cost is separable: a
// dead callee's edges are all inlined, and each edge into a live callee
// independently takes the cheaper of 6·W (keep) and n·q(callee) − args
// (inline), keep on ties, with q computed callees first. That assignment
// is the unique optimum of the leaf when no size cap breaks and every live
// choice keeps some edge; otherwise the leaf branches on one edge (keep or
// inline, branchEdge) until it holds.
//
// The bound (relax) is that computation with undecided callees taking the
// cheaper option for free, which relaxes the fixed charge of keeping a
// function alive and drops the caps, plus three penalties, each loss an
// edge's extra over its cheaper option, counted once per lower bound on
// the copies of its caller's code: for an undecided g, the smaller of its
// own copy and the losses of inlining its kept edges; for a live choice
// whose edges all prefer inlining, the least loss of keeping one; and for
// a function whose relaxed size breaks its cap, the fractional-knapsack
// least loss that makes room (capPenalty). No edge's loss is counted
// twice, so the bound is admissible.
//
// Every node also evaluates its relaxed assignment exactly; a better one
// becomes the incumbent and is polished by local search over liveness, so
// the incumbent (seeded with the previous plan) is near optimal from the
// first dive. Branching takes the undecided function whose two options
// differ most in the bound (most decisive first), first as in the
// incumbent. Nodes are pruned only when their bound is worse than the
// incumbent (cost, then inlined-edge count), so a finished search is exact.
type planSearch struct {
	p *inlinePlanner
	// free marks the decision variables: legal edges of reachable callers
	// not yet processed.
	free   []bool
	reach  []bool
	forced []bool
	limit  []float64 // largest size' of a function that inlines anything
	live   []int8    // per function: -1 undecided, 0 dead, 1 alive
	fix    []int8    // per edge: -1 open, 0 kept, 1 inlined
	// The component being solved: its functions callees first, and those
	// not forced alive.
	order, choice []int

	// The node relax evaluated last: its relaxed assignment, q, size lower
	// bounds and relaxed sizes, the copies of each function's code at
	// least, which callees it keeps a call to, per callee the losses of
	// inlining its kept edges (dead) and the least loss of keeping one of
	// its inlined edges (alive), and the functions over their cap.
	inl                  []bool
	q, low, size, copies []float64
	inlinedIn, calledIn  []float64
	kept                 []bool
	deadLoss, aliveLoss  []float64
	over                 []int

	best                []bool
	bestCost            float64
	bestCount           int
	outside             int // inlined edges outside the component
	bestAlive           []bool
	nodes               int
	items               []capItem
	visit               []bool
	stack               []int
	savedLive, savedFix []int8
}

type capItem struct{ loss, room float64 }

func newPlanSearch(p *inlinePlanner, done map[string]bool) *planSearch {
	n, e := len(p.size), len(p.edges)
	s := &planSearch{p: p, free: make([]bool, e), reach: p.reachable(), forced: make([]bool, n),
		limit: make([]float64, n), live: make([]int8, n), fix: make([]int8, e), inl: make([]bool, e),
		q: make([]float64, n), low: make([]float64, n), size: make([]float64, n), copies: make([]float64, n),
		inlinedIn: make([]float64, n), calledIn: make([]float64, n), kept: make([]bool, n),
		deadLoss: make([]float64, n), aliveLoss: make([]float64, n), best: make([]bool, e),
		bestAlive: make([]bool, n), visit: make([]bool, n)}
	if p.entry >= 0 {
		s.forced[p.entry] = true
	}
	for _, f := range p.roots {
		s.forced[f] = true
	}
	for f := range n {
		s.limit[f] = inlineCallerCap
		if b := p.m.Functions[f].Facts.SizeBudget; b > 0 {
			s.limit[f] = min(s.limit[f], float64(b/16))
		}
		if !s.reach[f] {
			continue
		}
		for k := p.fixedF[f].lo; k < p.fixedF[f].hi; k++ {
			s.forced[p.fixed[k].callee] = true
		}
		pinned := done[p.m.Functions[f].Name]
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			if pinned {
				s.forced[p.edges[k].callee] = true
			} else {
				s.free[k] = true
			}
		}
	}
	for f := range n {
		s.live[f] = 1
		if s.reach[f] && !s.forced[f] {
			s.live[f] = -1
		}
	}
	for k := range s.fix {
		s.fix[k] = -1
		if !s.free[k] {
			s.fix[k] = 0
		}
	}
	return s
}

// reachable marks the functions reachable from the entry and the roots
// over every call edge.
func (p *inlinePlanner) reachable() []bool {
	reach := make([]bool, len(p.size))
	var stack []int
	push := func(f int) {
		if !reach[f] {
			reach[f] = true
			stack = append(stack, f)
		}
	}
	if p.entry >= 0 {
		push(p.entry)
	}
	for _, f := range p.roots {
		push(f)
	}
	for len(stack) > 0 {
		f := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			push(p.edges[k].callee)
		}
		for k := p.fixedF[f].lo; k < p.fixedF[f].hi; k++ {
			push(p.fixed[k].callee)
		}
	}
	return reach
}

// components partitions the reachable functions into the weakly connected
// components of the call graph, each callees first, in the order of their
// first function.
func (s *planSearch) components() [][]int {
	p := s.p
	parent := make([]int, len(p.size))
	for f := range parent {
		parent[f] = f
	}
	find := func(f int) int {
		for parent[f] != f {
			parent[f] = parent[parent[f]]
			f = parent[f]
		}
		return f
	}
	unite := func(a, b int) {
		if a, b = find(a), find(b); a != b {
			parent[max(a, b)] = min(a, b)
		}
	}
	for f := range p.size {
		if !s.reach[f] {
			continue
		}
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			unite(f, p.edges[k].callee)
		}
		for k := p.fixedF[f].lo; k < p.fixedF[f].hi; k++ {
			unite(f, p.fixed[k].callee)
		}
	}
	slot := map[int]int{}
	var comps [][]int
	for _, f := range p.order {
		if !s.reach[f] {
			continue
		}
		r := find(f)
		i, ok := slot[r]
		if !ok {
			i = len(comps)
			slot[r] = i
			comps = append(comps, nil)
		}
		comps[i] = append(comps[i], f)
	}
	return comps
}

// solve searches the component comp (callees first) from the incumbent in
// s.best, which it improves, and reports whether it proved it optimal
// within inlineSearchBudget nodes. Edges outside the component keep their
// values in s.best and in every relaxed assignment, so comparing whole
// assignments compares the component's.
func (s *planSearch) solve(comp []int) bool {
	s.order, s.choice, s.nodes = comp, s.choice[:0], 0
	for _, f := range comp {
		if s.live[f] < 0 {
			s.choice = append(s.choice, f)
		}
	}
	copy(s.inl, s.best)
	s.bestCost = s.evaluate()
	if math.IsInf(s.bestCost, 1) {
		for _, f := range comp {
			clear(s.best[s.p.byFrom[f].lo:s.p.byFrom[f].hi])
		}
		copy(s.inl, s.best)
		s.bestCost = s.evaluate()
	}
	s.bestCount = countTrue(s.best)
	s.outside = s.bestCount
	for _, f := range comp {
		s.outside -= countTrue(s.best[s.p.byFrom[f].lo:s.p.byFrom[f].hi])
	}
	s.noteAlive()
	return s.search(0)
}

// evaluate returns the cost of the component's part of s.inl (+Inf when it
// breaks a size cap).
func (s *planSearch) evaluate() float64 {
	p := s.p
	for _, f := range s.order {
		s.kept[f] = s.forced[f]
	}
	for _, f := range s.order {
		q, size := float64(p.size[f]), float64(p.size[f])
		grew := false
		for k := p.fixedF[f].lo; k < p.fixedF[f].hi; k++ {
			q += 6 * p.fixed[k].weight
		}
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			ed := &p.edges[k]
			if s.inl[k] {
				n, a := float64(ed.sites), float64(ed.argCost)
				q += n*s.q[ed.callee] - a
				size += n*s.size[ed.callee] - a
				grew = true
			} else {
				q += 6 * ed.weight
				s.kept[ed.callee] = true
			}
		}
		if grew && size > s.limit[f] {
			return math.Inf(1)
		}
		s.q[f], s.size[f] = q, size
	}
	cost := 0.0
	for _, f := range s.order {
		if s.kept[f] {
			cost += s.q[f]
		}
	}
	return cost
}

// search explores the node of the decisions taken so far (the liveness of
// depth choices, and the fixed edges). It reports false when the budget
// ran out.
func (s *planSearch) search(depth int) bool {
	if s.nodes++; s.nodes > inlineSearchBudget {
		return false
	}
	lb, lbCount, cost := s.relax()
	if s.pruned(lb, lbCount) {
		return true
	}
	if cost <= s.bestCost && better(cost, s.inl, s.bestCost, s.best) {
		copy(s.best, s.inl)
		s.bestCost, s.bestCount = cost, countTrue(s.inl)
		s.polish()
		if lb, lbCount, _ = s.relax(); s.pruned(lb, lbCount) {
			return true
		}
	}
	if depth < len(s.choice) {
		g := s.decisive()
		first := int8(0)
		if s.bestAlive[g] {
			first = 1
		}
		for _, v := range [2]int8{first, 1 - first} {
			s.live[g] = v
			if !s.search(depth + 1) {
				return false
			}
		}
		s.live[g] = -1
		return true
	}
	k, first := s.branchEdge()
	if k < 0 {
		return true
	}
	for _, v := range [2]int8{first, 1 - first} {
		s.fix[k] = v
		if !s.search(depth) {
			return false
		}
	}
	s.fix[k] = -1
	return true
}

// pruned reports whether a node bounded by lb (with lbCount edges every
// assignment of it inlines) cannot beat the incumbent.
func (s *planSearch) pruned(lb float64, lbCount int) bool {
	return lb > s.bestCost || lb == s.bestCost && s.outside+lbCount > s.bestCount
}

// decisive picks the undecided function whose two options differ most in
// the bound of the node relax evaluated last.
func (s *planSearch) decisive() int {
	g, most := -1, -1.0
	for _, h := range s.choice {
		if s.live[h] >= 0 {
			continue
		}
		charge := min(s.q[h], s.deadLoss[h])
		alive := s.q[h] - charge
		if !s.kept[h] {
			alive += s.aliveLoss[h]
		}
		if d := max(alive, s.deadLoss[h]-charge); d > most {
			g, most = h, d
		}
	}
	return g
}

// polish improves the incumbent by local search over liveness: from the
// liveness of the incumbent, it flips one choice at a time while the
// repaired relaxed assignment of the flipped liveness is better.
func (s *planSearch) polish() {
	s.savedLive = append(s.savedLive[:0], s.live...)
	s.savedFix = append(s.savedFix[:0], s.fix...)
	s.noteAlive()
	for _, g := range s.choice {
		s.live[g] = 0
		if s.bestAlive[g] {
			s.live[g] = 1
		}
	}
	for improved := true; improved; {
		improved = false
		for _, g := range s.choice {
			s.live[g] = 1 - s.live[g]
			if cost := s.repair(); cost <= s.bestCost && better(cost, s.inl, s.bestCost, s.best) {
				copy(s.best, s.inl)
				s.bestCost, s.bestCount = cost, countTrue(s.inl)
				improved = true
				continue
			}
			s.live[g] = 1 - s.live[g]
		}
	}
	s.noteAlive()
	copy(s.live, s.savedLive)
	copy(s.fix, s.savedFix)
}

// repair evaluates the relaxed assignment of a fully decided liveness,
// keeping or inlining edges as branchEdge would first while it breaks a
// size cap, and returns its cost.
func (s *planSearch) repair() float64 {
	for k := range s.fix {
		if s.free[k] {
			s.fix[k] = -1
		}
	}
	for {
		_, _, cost := s.relax()
		if len(s.over) == 0 {
			return cost
		}
		k, v := s.branchEdge()
		if k < 0 {
			return cost
		}
		s.fix[k] = v
	}
}

// noteAlive records which functions the incumbent keeps alive.
func (s *planSearch) noteAlive() {
	p := s.p
	for _, f := range s.order {
		s.bestAlive[f] = s.forced[f]
	}
	for _, f := range s.order {
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			if !s.best[k] {
				s.bestAlive[p.edges[k].callee] = true
			}
		}
	}
}

// relax evaluates the node: lb (with lbCount, the edges every assignment
// of the node inlines) bounds the cost of its assignments from below, and
// cost is that of the relaxed assignment s.inl (+Inf when it breaks a size
// cap, s.over listing the functions that do).
func (s *planSearch) relax() (lb float64, lbCount int, cost float64) {
	p := s.p
	inf := math.Inf(1)
	s.over = s.over[:0]
	for _, f := range s.order {
		s.kept[f], s.deadLoss[f], s.aliveLoss[f] = false, 0, inf
		s.inlinedIn[f], s.calledIn[f] = 0, 0
	}
	// Callers first: the copies of each function's code at least. A dead
	// function has one per site of its callers' copies; a live one, its
	// own plus those of the edges certainly inlined; an undecided one, the
	// fewer of both.
	for i := len(s.order) - 1; i >= 0; i-- {
		f := s.order[i]
		switch s.live[f] {
		case 0:
			s.copies[f] = s.calledIn[f]
		case 1:
			s.copies[f] = 1 + s.inlinedIn[f]
		default:
			s.copies[f] = min(1+s.inlinedIn[f], s.calledIn[f])
		}
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			ed := &p.edges[k]
			g := ed.callee
			c := float64(ed.sites) * s.copies[f]
			s.calledIn[g] += c
			if s.fix[k] == 1 || s.fix[k] < 0 && s.live[g] == 0 {
				s.inlinedIn[g] += c
			}
		}
	}
	// Callees first: q, sizes and the relaxed assignment.
	for _, f := range s.order {
		q := float64(p.size[f])
		low, size := q, q
		forcedGrow, grows := false, false
		for k := p.fixedF[f].lo; k < p.fixedF[f].hi; k++ {
			q += 6 * p.fixed[k].weight
		}
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			ed := &p.edges[k]
			g := ed.callee
			n, a, keep := float64(ed.sites), float64(ed.argCost), 6*ed.weight
			in := n*s.q[g] - a
			d := s.fix[k]
			if d < 0 && s.live[g] == 0 {
				d = 1
			}
			switch {
			case d == 0:
				q += keep
				s.inl[k], s.kept[g] = false, true
			case d == 1:
				q += in
				low += n*s.low[g] - a
				size += n*s.size[g] - a
				forcedGrow, grows = true, true
				s.inl[k] = true
				lbCount++
			case in < keep:
				q += in
				low += min(0, n*s.low[g]-a)
				size += n*s.size[g] - a
				grows = true
				s.inl[k] = true
				s.aliveLoss[g] = min(s.aliveLoss[g], s.copies[f]*(keep-in))
			default:
				q += keep
				low += min(0, n*s.low[g]-a)
				s.inl[k], s.kept[g] = false, true
				s.deadLoss[g] += s.copies[f] * (in - keep)
			}
		}
		s.q[f], s.low[f], s.size[f] = q, low, size
		if forcedGrow && low > s.limit[f] {
			return inf, 0, inf
		}
		if grows && size > s.limit[f] {
			s.over = append(s.over, f)
		}
	}
	for _, f := range s.over {
		lb += s.capPenalty(f)
	}
	for _, g := range s.order {
		q := s.q[g]
		if s.forced[g] || s.kept[g] {
			cost += q
		}
		switch s.live[g] {
		case 1:
			lb += q
			if !s.forced[g] && !s.kept[g] {
				// Infinite when every edge into g is fixed inlined.
				lb += s.aliveLoss[g]
			}
		case -1:
			lb += min(q, s.deadLoss[g])
		}
	}
	if len(s.over) > 0 {
		cost = inf
	}
	return lb, lbCount, cost
}

// capPenalty bounds from below what f's code pays to fit its cap when the
// relaxed assignment breaks it, as a fractional knapsack: every assignment
// inlines edges of f whose growth, at least n·low(callee) − args each, adds
// up to at most the room under max(cap, functionSize(f)), so the relaxed
// assignment must give up inlined edges that grow f or take on kept ones
// that shrink it, each paying its loss per copy of f. The edges priced here
// are withdrawn from their callees' liveness penalties so that no loss is
// counted twice. It is +Inf when even all of them cannot make room.
func (s *planSearch) capPenalty(f int) float64 {
	p := s.p
	room := max(s.limit[f], float64(p.size[f])) - float64(p.size[f])
	for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
		if s.inl[k] {
			ed := &p.edges[k]
			room -= float64(ed.sites)*s.low[ed.callee] - float64(ed.argCost)
		}
	}
	if room >= 0 {
		return 0
	}
	c := s.copies[f]
	s.items = s.items[:0]
	for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
		ed := &p.edges[k]
		g := ed.callee
		if s.fix[k] >= 0 || s.live[g] == 0 {
			continue
		}
		n, a := float64(ed.sites), float64(ed.argCost)
		w := n*s.low[g] - a
		loss := c * (n*s.q[g] - a - 6*ed.weight)
		switch {
		case s.inl[k] && w > 0:
			s.items = append(s.items, capItem{-loss, w})
			s.aliveLoss[g] = 0
		case !s.inl[k] && w < 0:
			s.items = append(s.items, capItem{loss, -w})
			s.deadLoss[g] -= loss
		}
	}
	slices.SortStableFunc(s.items, func(x, y capItem) int {
		return cmp.Compare(x.loss*y.room, y.loss*x.room)
	})
	pen := 0.0
	for _, it := range s.items {
		if it.room >= -room {
			return pen + it.loss*-room/it.room
		}
		pen += it.loss
		room += it.room
	}
	return math.Inf(1)
}

// branchEdge picks the edge a fully decided leaf branches on, with the
// value to try first, when its relaxed assignment is not feasible: when
// the first function of s.over breaks its size cap, an open edge in its
// inlined code is kept (the one adding most) or, failing that, one that
// would shrink it is inlined; otherwise a live choice keeps no edge, so
// its cheapest edge to keep is kept. k < 0 means the leaf is feasible (or
// has no assignment).
func (s *planSearch) branchEdge() (k int, first int8) {
	p := s.p
	if len(s.over) > 0 {
		clear(s.visit)
		s.stack = append(s.stack[:0], s.over[0])
		s.visit[s.over[0]] = true
		grow, shrink := -1, -1
		var most, least float64
		for len(s.stack) > 0 {
			f := s.stack[len(s.stack)-1]
			s.stack = s.stack[:len(s.stack)-1]
			for e := p.byFrom[f].lo; e < p.byFrom[f].hi; e++ {
				ed := &p.edges[e]
				g := ed.callee
				if s.inl[e] && !s.visit[g] {
					s.visit[g] = true
					s.stack = append(s.stack, g)
				}
				if s.fix[e] >= 0 || s.live[g] == 0 {
					continue
				}
				if s.inl[e] {
					if d := float64(ed.sites)*s.size[g] - float64(ed.argCost); grow < 0 || d > most {
						grow, most = e, d
					}
				} else if d := float64(ed.sites)*s.low[g] - float64(ed.argCost); d < 0 && (shrink < 0 || d < least) {
					shrink, least = e, d
				}
			}
		}
		if grow >= 0 {
			return grow, 0
		}
		return shrink, 1
	}
	for _, g := range s.choice {
		if s.live[g] != 1 || s.kept[g] {
			continue
		}
		k = -1
		var least float64
		for _, f := range s.order {
			for e := p.byFrom[f].lo; e < p.byFrom[f].hi; e++ {
				ed := &p.edges[e]
				if ed.callee != g || s.fix[e] >= 0 {
					continue
				}
				if d := 6*ed.weight - (float64(ed.sites)*s.q[g] - float64(ed.argCost)); k < 0 || d < least {
					k, least = e, d
				}
			}
		}
		return k, 0
	}
	return -1, 0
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
	// roots are, besides the entry, the functions live whatever calls
	// them: the exports (separate.go) and the functions spawned or whose
	// address is taken. Ascending.
	roots  []int
	order  []int // callees before callers
	size   []int
	edges  []inlineEdge  // legal edges, the decision variables
	fixed  []inlineEdge  // illegal edges, always kept
	byFrom []inlineRange // per-function ranges in edges
	fixedF []inlineRange // per-function ranges in fixed
	entry  int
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
	}
	root := make([]bool, n)
	for _, name := range m.Exports {
		if i, ok := index[name]; ok {
			root[i] = true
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
				c, ok := index[inst.Target]
				if !ok {
					continue
				}
				if inst.Op == OpSpawn || inst.Op == OpFuncAddr {
					root[c] = true
					continue
				}
				if inst.Op != OpCall {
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
	for f, r := range root {
		if r {
			p.roots = append(p.roots, f)
		}
	}
	return p
}

// legalInline reports whether callee may be inlined into caller at all:
// not the entry, not caller itself, not a region's evacuation (the call
// is the region's exit, evacuate.go), and not under a contract that
// ct-restrict, flow-check-ir or no-alloc-verify check on the function's own
// body. Mutual recursion (one call-graph SCC) is excluded by the callers;
// self recursion is checked at splice time (callsItself), since tail
// recursion has usually become a loop by then.
func legalInline(m *Module, caller, callee *Function) bool {
	if callee.Name == m.Entry || callee.Name == caller.Name || strings.HasPrefix(callee.Name, rtRegionPrefix) {
		return false
	}
	return len(callee.Facts.Secret) == 0 && len(callee.Facts.FlowSecret) == 0 && !callee.Facts.NoAlloc
}
