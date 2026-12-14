package quantum

import (
	"fmt"
	"sort"
)

// Reschedule is c with its operations in the order of the lifetime-minimal
// schedule (MinimizeLifetimes; ties keep program order), the times, and
// the total lifetime. SameOrder proves it computes what c does.
func Reschedule(c Circuit) (Circuit, []int, int, error) {
	times, total, err := MinimizeLifetimes(c)
	if err != nil {
		return c, nil, 0, err
	}
	order := make([]int, len(c.Gates))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return times[order[i]] < times[order[j]] })
	out := c
	out.Gates = make([]Gate, len(c.Gates))
	for i, g := range order {
		out.Gates[i] = c.Gates[g]
	}
	if err := SameOrder(c, out); err != nil {
		return c, nil, 0, err
	}
	return out, times, total, nil
}

// MinimizeLifetimes schedules gates to minimize the total time qubits are
// alive ("qubit-lifetime-milp"): Σ_q (t(last gate of q) − t(first gate of
// q) + 1), subject to gates on a shared qubit keeping their order and the
// whole circuit finishing within its ASAP depth.
//
// The integer program has only difference constraints t_j − t_i ≥ d, so its
// constraint matrix is totally unimodular and the LP relaxation has an
// integral optimum. The LP is solved exactly through its dual, a
// minimum-cost flow, by successive shortest augmenting paths with
// Bellman–Ford; the gate times are the negated shortest-path potentials of
// the final residual graph (complementary slackness).
func MinimizeLifetimes(c Circuit) ([]int, int, error) {
	n := len(c.Gates)
	if n == 0 {
		return nil, 0, nil
	}
	layers := c.Layers()
	depth := 0
	for _, l := range layers {
		depth = max(depth, l+1)
	}
	src, sink := n, n+1
	nodes := n + 2
	type arc struct {
		to, rev int
		cost    int
		cap     int // capInf for constraint arcs
	}
	const capInf = 1 << 30
	adj := make([][]arc, nodes)
	addArc := func(u, v, cost int) {
		adj[u] = append(adj[u], arc{to: v, rev: len(adj[v]), cost: cost, cap: capInf})
		adj[v] = append(adj[v], arc{to: u, rev: len(adj[u]) - 1, cost: -cost, cap: 0})
	}
	// Constraint x_j − x_i ≥ d becomes an arc i→j of cost −d.
	last := make([]int, c.N)
	first := make([]int, c.N)
	for q := range c.N {
		last[q], first[q] = -1, -1
	}
	measuredAt := make([]int, c.Bits)
	for g, gate := range c.Gates {
		if gate.Cond != nil {
			addArc(measuredAt[gate.Cond.Bit], g, -1) // after the measurement it tests
		}
		if gate.Name == "measure" {
			measuredAt[gate.Bit] = g
		}
		for _, q := range gate.Qubits {
			if last[q] >= 0 {
				addArc(last[q], g, -1)
			}
			if first[q] < 0 {
				first[q] = g
			}
			last[q] = g
		}
		addArc(src, g, 0)   // x_g ≥ 0
		addArc(g, sink, -1) // x_sink ≥ x_g + 1
	}
	addArc(sink, src, depth) // x_sink − x_src ≤ depth
	// Objective coefficients become node demands (inflow − outflow).
	demand := make([]int, nodes)
	for q := range c.N {
		if first[q] >= 0 {
			demand[last[q]]++
			demand[first[q]]--
		}
	}
	potential := func() ([]int, error) {
		const inf = 1 << 40
		d := make([]int, nodes)
		for i := range d {
			d[i] = inf
		}
		d[src] = 0
		for range nodes {
			changed := false
			for u := range nodes {
				if d[u] == inf {
					continue
				}
				for _, a := range adj[u] {
					if a.cap > 0 && d[u]+a.cost < d[a.to] {
						d[a.to] = d[u] + a.cost
						changed = true
					}
				}
			}
			if !changed {
				return d, nil
			}
		}
		return nil, fmt.Errorf("quantum: lifetime program has a negative cycle")
	}
	// Successive shortest paths from supply nodes to demand nodes.
	for {
		s, t := -1, -1
		for v := range nodes {
			if demand[v] < 0 && s < 0 {
				s = v
			}
			if demand[v] > 0 && t < 0 {
				t = v
			}
		}
		if s < 0 || t < 0 {
			break
		}
		const inf = 1 << 40
		dist := make([]int, nodes)
		prevNode := make([]int, nodes)
		prevArc := make([]int, nodes)
		for i := range dist {
			dist[i], prevNode[i] = inf, -1
		}
		dist[s] = 0
		for range nodes {
			changed := false
			for u := range nodes {
				if dist[u] == inf {
					continue
				}
				for k, a := range adj[u] {
					if a.cap > 0 && dist[u]+a.cost < dist[a.to] {
						dist[a.to] = dist[u] + a.cost
						prevNode[a.to], prevArc[a.to] = u, k
						changed = true
					}
				}
			}
			if !changed {
				break
			}
		}
		if dist[t] == inf {
			return nil, 0, fmt.Errorf("quantum: lifetime program is infeasible")
		}
		amount := min(-demand[s], demand[t])
		for v := t; v != s; v = prevNode[v] {
			a := &adj[prevNode[v]][prevArc[v]]
			amount = min(amount, a.cap)
		}
		for v := t; v != s; v = prevNode[v] {
			a := &adj[prevNode[v]][prevArc[v]]
			a.cap -= amount
			adj[v][a.rev].cap += amount
		}
		demand[s] += amount
		demand[t] -= amount
	}
	pi, err := potential()
	if err != nil {
		return nil, 0, err
	}
	times := make([]int, n)
	for g := range n {
		times[g] = -pi[g]
	}
	total := 0
	for q := range c.N {
		if first[q] >= 0 {
			total += times[last[q]] - times[first[q]] + 1
		}
	}
	return times, total, nil
}
