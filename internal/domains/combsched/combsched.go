// Package combsched implements the combinatorial code-generation passes
// of §23.5 on the backend's real blocks: every region the list scheduler
// reorders (a barrier-free run of a block of the out-of-SSA MIR, before
// register allocation, with its dependence graph and the target's
// latencies; backend.SchedulingRegions) is solved exactly — minimum
// completion time subject to the register budget — by branch and bound
// over topological orders (the integrated problem of Unison, Castañeda
// Lozano et al., TOPLAS 2019, restricted to one region), and the list
// scheduler's order is verified legal and measured against the optimum.
// A learned scheduling policy (a std::codegen SchedPolicy) is validated
// the same way: its suggested orders are checked for legality and
// register pressure before their cost counts.
package combsched

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/native"
	"hilang/internal/domains/typed"
)

// DiagCode is the diagnostic code of the scheduling passes.
const DiagCode = "domain-combsched"

// MaxExact is the largest region solved exactly; larger regions are
// counted and left to the list scheduler.
const MaxExact = 12

// Program is the scheduling regions of a module with a @[schedule]
// function: every region of the compiled program, after inlining, so a
// marked function is scheduled wherever its code ends up.
type Program struct {
	Decls   []*core.Decl
	Regions []backend.SchedRegion
}

// Extract compiles a module with a @[schedule] function and reads its
// scheduling regions; ok is false when it has none.
func Extract(v *domains.View) (*Program, bool, error) {
	var decls []*core.Decl
	for _, d := range v.Attributed("schedule") {
		if !strings.Contains(d.Name, "::") {
			decls = append(decls, d)
		}
	}
	if len(decls) == 0 {
		return nil, false, nil
	}
	rs, err := native.Regions(v.Data, 4)
	if err != nil {
		return nil, true, domains.Diagnostic(DiagCode, decls[0].Span, "the scheduling passes compile the module: %v", err)
	}
	return &Program{Decls: decls, Regions: rs}, true, nil
}

// Evaluate runs an issue order on the cost model the list scheduler uses:
// one instruction issues per cycle, in order, stalling until its operands
// are ready; the order's cost is the cycle its last result is ready. It
// also returns the register pressure: the most values live at once, a
// value live from its definition to its last use in the region (to the
// region's end when it is used later or never), and a value the region
// reads but does not define live until its last use. It rejects an order
// that is not a topological order of the dependences.
func Evaluate(r backend.SchedRegion, order []int) (cycles, pressure int, err error) {
	n := len(r.Insts)
	if len(order) != n {
		return 0, 0, fmt.Errorf("the order has %d of the region's %d instructions", len(order), n)
	}
	pos := make([]int, n)
	for i := range pos {
		pos[i] = -1
	}
	for k, i := range order {
		if i < 0 || i >= n || pos[i] >= 0 {
			return 0, 0, fmt.Errorf("the order repeats or misses instruction %d", i)
		}
		pos[i] = k
	}
	for i, ss := range r.Succ {
		for _, s := range ss {
			if pos[s] < pos[i] {
				return 0, 0, fmt.Errorf("instruction %d (%s) issues before %d (%s) it depends on", s, r.Insts[s].Op, i, r.Insts[i].Op)
			}
		}
	}
	ready := make([]int, n)
	cycle, finish := 0, 0
	for _, i := range order {
		t := cycle
		for p, ss := range r.Succ {
			if slices.Contains(ss, i) {
				t = max(t, ready[p])
			}
		}
		ready[i] = t + r.Latency[i]
		finish = max(finish, ready[i])
		cycle = t + 1
	}
	return finish, pressureOf(r, order), nil
}

func pressureOf(r backend.SchedRegion, order []int) int {
	n := len(order)
	type span struct{ from, to int }
	var spans []span
	cur := map[int]int{} // register → its current span
	for k, i := range order {
		for _, u := range r.Uses[i] {
			if c, ok := cur[u]; ok {
				spans[c].to = k
			} else {
				cur[u] = len(spans) // read before any definition here
				spans = append(spans, span{from: -1, to: k})
			}
		}
		if d := r.Defs[i]; d >= 0 {
			// A definition starts a value that lives to its last read here,
			// or to the region's end when nothing here reads it.
			cur[d] = len(spans)
			spans = append(spans, span{from: k, to: -1})
		}
	}
	best := 0
	for k := range n {
		c := 0
		for _, sp := range spans {
			to := sp.to
			if to < 0 {
				to = n
			}
			if sp.from <= k && k < to {
				c++
			}
		}
		best = max(best, c)
	}
	return best
}

// Optimal is the exact schedule of a region: the order of least cost
// whose pressure stays within the register budget, by branch and bound
// over the topological orders (ready-list enumeration pruned with the
// critical-path lower bound).
func Optimal(r backend.SchedRegion) ([]int, int, error) {
	n := len(r.Insts)
	if n > MaxExact {
		return nil, 0, fmt.Errorf("region of %d instructions exceeds the exact limit %d", n, MaxExact)
	}
	preds := make([]int, n)
	for _, ss := range r.Succ {
		for _, s := range ss {
			preds[s]++
		}
	}
	tail := make([]int, n)
	for i := n - 1; i >= 0; i-- {
		h := 0
		for _, s := range r.Succ[i] {
			h = max(h, tail[s])
		}
		tail[i] = h + r.Latency[i]
	}
	limit := max(r.Limit, 1)
	predsOf := make([][]int, n)
	for i, ss := range r.Succ {
		for _, s := range ss {
			predsOf[s] = append(predsOf[s], i)
		}
	}
	var best []int
	bestCost := -1
	order := make([]int, 0, n)
	done := make([]bool, n)
	ready := make([]int, n)
	var rec func(cycle, finish int)
	rec = func(cycle, finish int) {
		if len(order) == n {
			if bestCost >= 0 && finish >= bestCost {
				return
			}
			if _, p, err := Evaluate(r, order); err == nil && p <= limit {
				best, bestCost = slices.Clone(order), finish
			}
			return
		}
		if bestCost >= 0 {
			// Every remaining instruction issues at or after the current
			// cycle, after its operands, and its critical path follows.
			lb := max(finish, cycle+n-len(order))
			for i := range n {
				if done[i] {
					continue
				}
				t := cycle
				for _, p := range predsOf[i] {
					if done[p] {
						t = max(t, ready[p])
					}
				}
				lb = max(lb, t+tail[i])
			}
			if lb >= bestCost {
				return
			}
		}
		for i := range n {
			if done[i] || preds[i] != 0 {
				continue
			}
			t := cycle
			for _, p := range predsOf[i] {
				t = max(t, ready[p])
			}
			done[i], ready[i] = true, t+r.Latency[i]
			for _, s := range r.Succ[i] {
				preds[s]--
			}
			order = append(order, i)
			rec(t+1, max(finish, ready[i]))
			order = order[:len(order)-1]
			for _, s := range r.Succ[i] {
				preds[s]++
			}
			done[i] = false
		}
	}
	rec(0, 0)
	if best == nil {
		return nil, 0, fmt.Errorf("no order keeps the region within %d live values", limit)
	}
	return best, bestCost, nil
}

// regionName names a region in reports.
func regionName(r backend.SchedRegion, i int) string {
	return fmt.Sprintf("%s/%s#%d", strings.TrimSuffix(r.Function, "$body"), r.Block, i)
}

// Schedule solves every region exactly ("scheduler-combinatorial") and
// verifies the backend's list schedule against it: the list order must be
// a legal order of the dependences, and its cost is reported with the
// optimum's.
func (g *Program) Schedule() (map[string]any, error) {
	out := map[string]any{}
	larger := 0
	for i, r := range g.Regions {
		if len(r.Insts) > MaxExact {
			larger++
			continue
		}
		listCost, listPressure, err := Evaluate(r, r.List)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, g.Decls[0].Span, "the backend's list schedule of %s is illegal: %v", regionName(r, i), err)
		}
		opt, cost, err := Optimal(r)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, g.Decls[0].Span, "%s: %v", regionName(r, i), err)
		}
		if cost > listCost {
			return nil, domains.Diagnostic(DiagCode, g.Decls[0].Span, "%s: the exact schedule costs %d cycles, more than the list scheduler's %d", regionName(r, i), cost, listCost)
		}
		out[regionName(r, i)] = map[string]any{"instructions": uint64(len(r.Insts)), "list_cycles": uint64(listCost),
			"list_pressure": uint64(listPressure), "optimal_cycles": uint64(cost), "optimal_order": ints(opt)}
	}
	out["regions_beyond_exact"] = uint64(larger)
	return out, nil
}

func ints(xs []int) []any {
	out := make([]any, len(xs))
	for i, x := range xs {
		out[i] = uint64(x)
	}
	return out
}

// Policy is a learned list-scheduling policy.
type Policy struct {
	Decl                      *core.Decl
	Critical, Latency, Fanout int64
}

// ExtractPolicies reads the module's SchedPolicy constants.
func ExtractPolicies(v *domains.View) ([]Policy, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Policy
	for _, gl := range typed.Globals(v, "std::codegen::SchedPolicy") {
		p := Policy{Decl: gl.Decl}
		for _, f := range []struct {
			name string
			dst  *int64
		}{{"critical", &p.Critical}, {"latency", &p.Latency}, {"fanout", &p.Fanout}} {
			x, err := r.IntField(gl.Value, f.name, gl.Decl.Span)
			if err != nil {
				return nil, err
			}
			*f.dst = x
		}
		out = append(out, p)
	}
	return out, nil
}

// Suggest is the policy's order of a region: the ready instruction of
// highest priority issues first (ties to the earlier instruction).
func (p Policy) Suggest(r backend.SchedRegion) []int {
	n := len(r.Insts)
	height := make([]int64, n)
	for i := n - 1; i >= 0; i-- {
		var h int64
		for _, s := range r.Succ[i] {
			h = max(h, height[s])
		}
		height[i] = h + int64(r.Latency[i])
	}
	prio := make([]int64, n)
	preds := make([]int, n)
	for i := range n {
		prio[i] = p.Critical*height[i] + p.Latency*int64(r.Latency[i]) + p.Fanout*int64(len(r.Succ[i]))
		for _, s := range r.Succ[i] {
			preds[s]++
		}
	}
	var order []int
	done := make([]bool, n)
	for len(order) < n {
		best := -1
		for i := range n {
			if !done[i] && preds[i] == 0 && (best < 0 || prio[i] > prio[best]) {
				best = i
			}
		}
		done[best] = true
		order = append(order, best)
		for _, s := range r.Succ[best] {
			preds[s]--
		}
	}
	return order
}

// Validate checks the policy's suggestions against the cost model ("rl-
// suggest-validate"): a suggested order is accepted only when it is legal
// and keeps the register pressure within the budget; otherwise the list
// scheduler's order stands. It reports, per region, the cycles of the
// accepted order against the list scheduler's and the exact optimum.
func (p Policy) Validate(g *Program) (map[string]any, error) {
	out := map[string]any{}
	accepted, rejected := 0, 0
	var gap int64
	for i, r := range g.Regions {
		if len(r.Insts) > MaxExact {
			continue
		}
		s := p.Suggest(r)
		sc, sp, err := Evaluate(r, s)
		listCost, _, lerr := Evaluate(r, r.List)
		if lerr != nil {
			return nil, domains.Diagnostic(DiagCode, p.Decl.Span, "the backend's list schedule of %s is illegal: %v", regionName(r, i), lerr)
		}
		_, opt, oerr := Optimal(r)
		if oerr != nil {
			return nil, domains.Diagnostic(DiagCode, p.Decl.Span, "%s: %v", regionName(r, i), oerr)
		}
		source := "policy"
		cost := sc
		switch {
		case err != nil:
			source, cost = "list scheduler (suggestion illegal: "+err.Error()+")", listCost
			rejected++
		case sp > max(r.Limit, 1):
			source, cost = fmt.Sprintf("list scheduler (suggestion needs %d registers)", sp), listCost
			rejected++
		default:
			accepted++
		}
		gap += int64(cost - opt)
		out[regionName(r, i)] = map[string]any{"source": source, "cycles": uint64(cost), "list_cycles": uint64(listCost), "optimal_cycles": uint64(opt)}
	}
	out["accepted"], out["rejected"], out["cycles_above_optimal"] = uint64(accepted), uint64(rejected), uint64(gap)
	return out, nil
}
