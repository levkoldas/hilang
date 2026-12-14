package backend

import (
	"math"
	"sort"
)

// PBQP register allocation (Scholz & Eckstein, "Register allocation for
// irregular architectures", LCTES 2002; Hames & Scholz, "Nearly optimal
// register allocation with PBQP", JMLC 2006), selected at optimization
// level 4.
//
// Every node of the interference graph chooses one option: a color or
// "spill". A node's cost vector holds its spill cost (frequency-weighted
// uses and definitions), +Inf for colors the target forbids, a small bonus
// for constraint hints and a small charge for callee-saved registers. Edge
// matrices forbid equal colors for interfering nodes (+Inf on the diagonal)
// and reward equal colors for copy-related nodes (−frequency on the
// diagonal), so coalescing is part of the optimization instead of a
// separate heuristic.
//
// The solver applies the optimality-preserving reductions R0 (degree 0), RI
// (degree 1) and RII (degree 2) whenever possible and falls back to the RN
// heuristic, which fixes the node whose spilling is cheapest relative to its
// degree to its locally best option. Decisions are back-propagated in reverse
// elimination order. Interference and copy edges start as implicit
// diagonals; only RII needs to materialize dense matrices.

type pbqpEdge struct {
	dense []float64 // m×m row-major for (owner, neighbor)
	bias  float64   // equal-color cost when dense is nil
}

// A present all-zero edge still contributes to degree and reduction order.
// Its shared record is immutable; edgePair replaces it before an update.
var pbqpZeroEdge = &pbqpEdge{}

type pbqpSolver struct {
	a                 *allocator
	opts              []int // option index -> color; index len(opts) is spill
	m                 int
	cost              [][]float64
	adj               []map[int]*pbqpEdge // missing: no edge; nil: pure interference
	alive             []bool
	degree            []int
	stack             []pbqpStep
	choice            []int
	delta             []float64 // scratch matrix for RII
	row               []float64 // scratch row for dense RII
	ready             []int     // RN neighbors whose reduced degree permits R0/RI/RII
	implicitCostsOnly bool      // no edge has had a cost other than zero or interference
}

type pbqpStep struct {
	node      int
	degree    int // 0..2 for an exact reduction; -1 for a fixed RN decision
	fixed     int
	neighbors [2]int
	edges     [2]*pbqpEdge // the neighbor owns each matrix's rows
}

func (s *pbqpSolver) spill() int { return s.m - 1 }

// entry returns M[i][j] of an edge oriented with the owner's option as row.
func (s *pbqpSolver) entry(e *pbqpEdge, i, j int) float64 {
	if e != nil && e.dense != nil {
		return e.dense[i*s.m+j]
	}
	if i == j && i != s.spill() {
		if e != nil {
			return e.bias
		}
		return math.Inf(1)
	}
	return 0
}

// edgePair returns writable edges in both orientations. A nil existing
// edge is the implicit interference diagonal.
func (s *pbqpSolver) edgePair(u, v int) (*pbqpEdge, *pbqpEdge) {
	old, exists := s.adj[u][v]
	if old != nil && old != pbqpZeroEdge {
		return old, s.adj[v][u]
	}
	s.implicitCostsOnly = false
	pair := new([2]pbqpEdge)
	uv, vu := &pair[0], &pair[1]
	switch {
	case exists && old == nil:
		uv.bias, vu.bias = math.Inf(1), math.Inf(1)
	case !exists:
		s.degree[u]++
		s.degree[v]++
	}
	if s.adj[u] == nil {
		s.adj[u] = make(map[int]*pbqpEdge)
	}
	if s.adj[v] == nil {
		s.adj[v] = make(map[int]*pbqpEdge)
	}
	s.adj[u][v], s.adj[v][u] = uv, vu
	return uv, vu
}

// addToEdge adds delta (oriented with u's option as row) to edge (u, v).
func (s *pbqpSolver) addToEdge(u, v int, delta []float64) {
	uv, vu := s.edgePair(u, v)
	if uv.dense == nil {
		n := s.m * s.m
		storage := make([]float64, 2*n)
		uv.dense, vu.dense = storage[:n:n], storage[n:]
		for i := range s.spill() {
			at := i*s.m + i
			uv.dense[at], vu.dense[at] = uv.bias, vu.bias
		}
	}
	for i := range s.m {
		row := uv.dense[i*s.m : (i+1)*s.m]
		k := i
		for j, d := range delta[i*s.m : (i+1)*s.m] {
			row[j] += d
			vu.dense[k] += d
			k += s.m
		}
	}
}

func (a *allocator) assignPBQP() {
	s := &pbqpSolver{a: a, implicitCostsOnly: true}
	for _, c := range a.rf.order {
		if a.rf.avail&(1<<uint(c)) != 0 {
			s.opts = append(s.opts, c)
		}
	}
	s.m = len(s.opts) + 1
	s.cost = make([][]float64, a.n)
	s.adj = make([]map[int]*pbqpEdge, a.n)
	s.alive = make([]bool, a.n)
	s.degree = make([]int, a.n)
	s.choice = make([]int, a.n)
	s.stack = make([]pbqpStep, 0, a.n)
	costs := make([]float64, a.n*s.m)
	callee := a.rf.avail &^ a.rf.callerSaved
	for n := range a.n {
		s.alive[n] = true
		if degree := len(a.adjList[n]); degree != 0 {
			s.adj[n] = make(map[int]*pbqpEdge, degree)
		}
		c := costs[n*s.m : (n+1)*s.m]
		hints := maskOf(a.hints[n]...)
		forbidden := a.forbidden[n]
		for i, color := range s.opts {
			bit := uint64(1) << uint(color)
			switch {
			case forbidden&bit != 0:
				c[i] = math.Inf(1)
			case callee&bit != 0:
				c[i] = 0.01
			}
			if hints&bit != 0 && forbidden&bit == 0 {
				c[i] -= 0.25
			}
		}
		spill := a.cost[n] + 1
		if a.rematOK[n] {
			spill /= 8
		}
		c[s.spill()] = spill
		s.cost[n] = c
	}
	for u := range a.n {
		for _, v := range a.adjList[u] {
			if u < v {
				s.adj[u][v], s.adj[v][u] = nil, nil
				s.degree[u]++
				s.degree[v]++
			}
		}
	}
	for _, mv := range a.moves {
		u, v := mv.dst, mv.src
		if u == v || a.adjacent(u, v) {
			continue
		}
		uv, vu := s.edgePair(u, v)
		uv.bias -= mv.freq
		vu.bias = uv.bias
	}
	s.reduce()
	s.backPropagate()
	for n := range a.n {
		if o := s.choice[n]; o < len(s.opts) {
			a.state[n] = raColored
			a.color[n] = s.opts[o]
		} else {
			a.state[n] = raSpilled
		}
	}
	s.repair()
}

func (s *pbqpSolver) retire(n int) {
	s.adj[n] = nil
	s.alive[n] = false
}

// remove records the one or two neighbors of an exact reduction, in
// ascending node order for both requeueing and floating-point addition.
func (s *pbqpSolver) remove(n int) pbqpStep {
	step := pbqpStep{node: n, degree: len(s.adj[n])}
	i := 0
	for v := range s.adj[n] {
		step.neighbors[i] = v
		i++
	}
	if step.degree == 2 && step.neighbors[1] < step.neighbors[0] {
		step.neighbors[0], step.neighbors[1] = step.neighbors[1], step.neighbors[0]
	}
	for i, v := range step.neighbors[:step.degree] {
		step.edges[i] = s.adj[v][n]
		delete(s.adj[v], n)
		s.degree[v]--
	}
	s.retire(n)
	return step
}

func (s *pbqpSolver) reduce() {
	var buckets [3][]int
	enqueue := func(n int) {
		if d := s.degree[n]; s.alive[n] && d <= 2 {
			buckets[d] = append(buckets[d], n)
		}
	}
	for n := range s.a.n {
		enqueue(n)
	}
	remaining := s.a.n
	for remaining > 0 {
		n, kind := -1, -1
		for d := 0; d <= 2 && n < 0; d++ {
			for len(buckets[d]) > 0 {
				cand := buckets[d][len(buckets[d])-1]
				buckets[d] = buckets[d][:len(buckets[d])-1]
				if s.alive[cand] && s.degree[cand] == d {
					n, kind = cand, d
					break
				}
			}
		}
		if n < 0 {
			n = s.pickRN()
			kind = 3
		}
		remaining--
		switch kind {
		case 0:
			s.retire(n)
			s.stack = append(s.stack, pbqpStep{node: n})
		case 1:
			s.reduceRI(n)
		case 2:
			s.reduceRII(n)
		default:
			s.reduceRN(n)
			for _, v := range s.ready {
				enqueue(v)
			}
			continue
		}
		// Neighbors' degrees dropped; requeue those now small.
		step := &s.stack[len(s.stack)-1]
		for _, v := range step.neighbors[:step.degree] {
			enqueue(v)
		}
	}
}

// pbqpMinima keeps the best two distinct options. An interference edge
// can rule out at most one option; ties still leave the backup usable.
type pbqpMinima struct {
	option       int
	best, second float64
}

func (b *pbqpMinima) add(i int, cost float64) {
	if cost < b.best {
		b.option, b.best, b.second = i, cost, b.best
	} else if cost < b.second {
		b.second = cost
	}
}

func (s *pbqpSolver) excluding(b pbqpMinima, i int) float64 {
	if i == b.option && i != s.spill() {
		return b.second
	}
	return b.best
}

func (s *pbqpSolver) reduceRI(n int) {
	step := s.remove(n)
	u, e := step.neighbors[0], step.edges[0]
	cu, cn := s.cost[u], s.cost[n]
	if e == nil || e.dense == nil {
		best := pbqpMinima{-1, math.Inf(1), math.Inf(1)}
		for i, cost := range cn {
			best.add(i, cost)
		}
		for j := range cu {
			delta := s.excluding(best, j)
			if e != nil && j != s.spill() {
				if x := cn[j] + e.bias; x < delta {
					delta = x
				}
			}
			cu[j] += delta
		}
	} else {
		for j := range cu {
			best := math.Inf(1)
			row := e.dense[j*s.m : (j+1)*s.m]
			for i, cost := range cn {
				if x := cost + row[i]; x < best {
					best = x
				}
			}
			cu[j] += best
		}
	}
	s.stack = append(s.stack, step)
}

// zeroRII reports when every option pair has an unchanged zero-cost
// choice for the eliminated node. Each implicit interference edge can
// exclude at most one zero-cost choice; an all-zero edge excludes none.
func zeroRII(costs []float64, a, b *pbqpEdge) bool {
	need := 1
	for _, e := range [2]*pbqpEdge{a, b} {
		switch {
		case e == nil:
			need++
		case e.dense != nil || e.bias != 0:
			return false
		}
	}
	zeros := 0
	for _, cost := range costs {
		if cost < 0 {
			return false
		}
		if cost == 0 {
			zeros++
		}
	}
	return zeros >= need
}

func (s *pbqpSolver) ensureZeroEdge(u, v int) {
	if _, exists := s.adj[u][v]; !exists {
		// Both rows exist: u and v were neighbors of the removed node.
		s.adj[u][v], s.adj[v][u] = pbqpZeroEdge, pbqpZeroEdge
		s.degree[u]++
		s.degree[v]++
	}
}

func (s *pbqpSolver) reduceRII(n int) {
	step := s.remove(n)
	u, v := step.neighbors[0], step.neighbors[1]
	eu, ev := step.edges[0], step.edges[1]
	cn := s.cost[n]
	if zeroRII(cn, eu, ev) {
		s.ensureZeroEdge(u, v)
		s.stack = append(s.stack, step)
		return
	}
	if s.delta == nil {
		s.delta = make([]float64, s.m*s.m)
	}
	delta := s.delta
	nonzero := false
	if eu == nil || eu.dense == nil || ev == nil || ev.dense == nil {
		// For a fixed option on the other edge, the diagonal affects
		// at most one candidate. Keep the best two unadjusted costs.
		diagonal, other, swap := eu, ev, false
		if eu != nil && eu.dense != nil {
			diagonal, other, swap = ev, eu, true
		}
		for k := range s.m {
			best := pbqpMinima{-1, math.Inf(1), math.Inf(1)}
			for i, cost := range cn {
				best.add(i, cost+s.entry(other, k, i))
			}
			for j := range s.m {
				val := s.excluding(best, j)
				if diagonal != nil && j != s.spill() {
					// Keep the same addition order as the dense kernel.
					d := s.entry(other, k, j)
					x := cn[j] + diagonal.bias + d
					if swap {
						x = cn[j] + d + diagonal.bias
					}
					if x < val {
						val = x
					}
				}
				nonzero = nonzero || val != 0
				if swap {
					delta[k*s.m+j] = val
				} else {
					delta[j*s.m+k] = val
				}
			}
		}
	} else {
		if s.row == nil {
			s.row = make([]float64, s.m)
		}
		for j := range s.m {
			urow := eu.dense[j*s.m : (j+1)*s.m]
			for i, cost := range cn {
				s.row[i] = cost + urow[i]
			}
			dst := delta[j*s.m : (j+1)*s.m]
			for k := range s.m {
				vrow := ev.dense[k*s.m : (k+1)*s.m]
				best := math.Inf(1)
				for i, cost := range s.row {
					if x := cost + vrow[i]; x < best {
						best = x
					}
				}
				dst[k] = best
				nonzero = nonzero || best != 0
			}
		}
	}
	if nonzero {
		s.addToEdge(u, v, delta)
	} else {
		s.ensureZeroEdge(u, v)
	}
	s.stack = append(s.stack, step)
}

// pickRN selects the live node with the lowest spill cost per degree.
func (s *pbqpSolver) pickRN() int {
	best, bestScore := -1, math.Inf(1)
	for n := range s.a.n {
		if !s.alive[n] {
			continue
		}
		score := s.cost[n][s.spill()] / float64(s.degree[n]+1)
		if score < bestScore || best < 0 {
			best, bestScore = n, score
		}
	}
	return best
}

func (s *pbqpSolver) rowMin(e *pbqpEdge, i int) float64 {
	if e.dense == nil {
		if i != s.spill() && e.bias < 0 {
			return e.bias
		}
		return 0
	}
	best := math.Inf(1)
	for _, x := range e.dense[i*s.m : (i+1)*s.m] {
		if x < best {
			best = x
		}
	}
	return best
}

func (s *pbqpSolver) reduceRN(n int) {
	bestOpt, bestVal := s.spill(), math.Inf(1)
	// Every row of a pure interference matrix has minimum zero:
	// the neighbor can always spill.
	var only *pbqpEdge
	many := false
	if !s.implicitCostsOnly {
		for _, e := range s.adj[n] {
			if e != nil {
				if only != nil {
					many = true
					break
				}
				only = e
			}
		}
	}
	for i, val := range s.cost[n] {
		switch {
		case many:
			for _, e := range s.adj[n] {
				if e != nil {
					val += s.rowMin(e, i)
				}
			}
		case only != nil:
			val += s.rowMin(only, i)
		}
		if val < bestVal {
			bestOpt, bestVal = i, val
		}
	}
	s.ready = s.ready[:0]
	for v, e := range s.adj[n] {
		delete(s.adj[v], n)
		s.degree[v]--
		if s.degree[v] <= 2 {
			s.ready = append(s.ready, v)
		}
		if e == nil {
			if bestOpt != s.spill() {
				s.cost[v][bestOpt] += math.Inf(1)
			}
			continue
		}
		if e.dense == nil {
			if bestOpt != s.spill() {
				s.cost[v][bestOpt] += e.bias
			}
			continue
		}
		for j, x := range e.dense[bestOpt*s.m : (bestOpt+1)*s.m] {
			s.cost[v][j] += x
		}
	}
	// Preserve the original enqueue order, sorting only the neighbors
	// eligible for the next reduction rather than the whole adjacency.
	sort.Ints(s.ready)
	s.retire(n)
	s.stack = append(s.stack, pbqpStep{node: n, degree: -1, fixed: bestOpt})
}

func (s *pbqpSolver) backPropagate() {
	for k := len(s.stack) - 1; k >= 0; k-- {
		step := &s.stack[k]
		if step.degree < 0 {
			s.choice[step.node] = step.fixed
			continue
		}
		best, bestVal := s.spill(), math.Inf(1)
		for i := range s.m {
			val := s.cost[step.node][i]
			for t, v := range step.neighbors[:step.degree] {
				val += s.entry(step.edges[t], s.choice[v], i)
			}
			if val < bestVal {
				best, bestVal = i, val
			}
		}
		s.choice[step.node] = best
	}
}

// repair spills any node left in conflict, which can only happen when every
// option of a node had infinite cost (an over-constrained instance).
func (s *pbqpSolver) repair() {
	a := s.a
	for n := range a.n {
		if a.state[n] != raColored {
			continue
		}
		bit := uint64(1) << uint(a.color[n])
		if a.forbidden[n]&bit != 0 {
			a.state[n] = raSpilled
			continue
		}
		for _, w := range a.adjList[n] {
			if a.state[w] == raColored && a.color[w] == a.color[n] && w < n {
				a.state[n] = raSpilled
				break
			}
		}
	}
}
