package backend

import (
	"math"
	"slices"
	"testing"
)

func TestPBQPDegreeTwoMatchesExhaustiveMinimum(t *testing.T) {
	// Each triangle uses two colors and spill. The solver must eliminate
	// node 2 first, then add its two incident costs to the existing edge.
	const m = 3
	unary := [3][]float64{{0, 0, 4}, {0.25, 0, 2}, {0, 0, 3}}
	const copyBias = -0.75
	for kinds := range 27 {
		var matrices [3][3][]float64
		var copyEdge [3][3]bool
		kind := kinds
		for _, pair := range [][2]int{{2, 0}, {2, 1}, {0, 1}} {
			u, v := pair[0], pair[1]
			switch kind % 3 {
			case 1:
				// An asymmetric matrix makes orientation observable.
				matrices[u][v] = []float64{-1, 0.5, 0, 0, -0.25, 0, 0.75, 0, 0}
			case 2:
				copyEdge[u][v], copyEdge[v][u] = true, true
				matrices[u][v] = []float64{copyBias, 0, 0, 0, copyBias, 0, 0, 0, 0}
			}
			kind /= 3
			if mat := matrices[u][v]; mat != nil {
				matrices[v][u] = make([]float64, m*m)
				for i := range m {
					for j := range m {
						matrices[v][u][j*m+i] = mat[i*m+j]
					}
				}
			}
		}
		objective := func(choices []int) float64 {
			cost := 0.0
			for u, i := range choices {
				cost += unary[u][i]
				for v := range u {
					j := choices[v]
					if mat := matrices[u][v]; mat != nil {
						cost += mat[i*m+j]
					} else if i == j && i != m-1 {
						return math.Inf(1)
					}
				}
			}
			return cost
		}
		best := math.Inf(1)
		for i := range m {
			for j := range m {
				for k := range m {
					best = min(best, objective([]int{i, j, k}))
				}
			}
		}
		s := pbqpSolver{
			a: &allocator{n: 3}, opts: []int{0, 1}, m: m,
			cost: make([][]float64, 3), adj: make([]map[int]*pbqpEdge, 3),
			alive: []bool{true, true, true}, degree: []int{2, 2, 2}, choice: make([]int, 3),
		}
		for u := range 3 {
			s.cost[u] = slices.Clone(unary[u])
			s.adj[u] = make(map[int]*pbqpEdge, 2)
			for v := range 3 {
				if v == u {
					continue
				}
				switch {
				case copyEdge[u][v]:
					s.adj[u][v] = &pbqpEdge{bias: copyBias}
				case matrices[u][v] != nil:
					s.adj[u][v] = &pbqpEdge{dense: slices.Clone(matrices[u][v])}
				default:
					s.adj[u][v] = nil
				}
			}
		}
		s.reduce()
		s.backPropagate()
		if got := objective(s.choice); got != best {
			t.Errorf("edge combination %d: choices %v cost %g, want %g", kinds, s.choice, got, best)
		}
	}
}

func TestPBQPZeroReductionPreservesInterference(t *testing.T) {
	for _, adjacent := range []bool{false, true} {
		// A cycle lets 0 and 2 share their only permitted color. The
		// reduction of node 3 must not add a conflict between them, nor
		// erase one if they already interfere.
		const n = 4
		a := allocator{
			n: n, rf: &regFile{avail: 0b111, callerSaved: 0b111, order: []int{0, 1, 2}},
			adj: newBitset(n * (n - 1) / 2), adjList: make([][]int, n), degree: make([]int, n),
			forbidden: []uint64{0b110, 0, 0b110, 0}, hints: make([][]int, n),
			cost: []float64{10, 10, 10, 10}, rematOK: make([]bool, n),
			state: make([]raNodeState, n), color: make([]int, n),
		}
		for i := range n {
			a.addEdge(i, (i+1)%n)
		}
		if adjacent {
			a.addEdge(0, 2)
		}
		a.assignPBQP()
		colored := 0
		for _, i := range []int{0, 2} {
			if a.state[i] == raColored && a.color[i] == 0 {
				colored++
			}
		}
		want := 2
		if adjacent {
			want = 1
		}
		if colored != want {
			t.Errorf("adjacent=%t: colored %d endpoints, want %d", adjacent, colored, want)
		}
	}
}
