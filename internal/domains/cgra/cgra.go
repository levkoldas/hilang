// Package cgra maps loop kernels onto a coarse-grained reconfigurable array
// (§40.2): data-flow graph extraction, the modulo routing resource graph
// (MRRG), initiation-interval selection, iterative modulo scheduling,
// placement, routing, embedding verification and branch-dimension sharing.
//
// A kernel is the body of one loop iteration written as a HILANG function:
// an `@[cgra]` total function, or `@[cgra(target)]` with target a global
// std::hw.CgraTarget value (DefaultArray otherwise). Its data-flow graph's
// operations are the kernel's nodes: multiplications run on multipliers,
// array accesses on memory PEs, every other operation on ALUs; parameters
// and constants are live-ins and immediates. Operations feeding only one
// arm of a conditional are predicated on it, so operations of different
// arms are mutually exclusive and may share a function unit (the branch
// dimension).
package cgra

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the CGRA passes.
const DiagCode = "domain-cgra"

// Array describes the target fabric: a Rows×Cols mesh in which every PE
// executes one operation per cycle, forwards a value to a mesh neighbor per
// cycle and holds Regs values in its register file. Memory operations run
// only on the PEs of the first MemCols columns (attached to the load/store
// bus).
type Array struct {
	Rows    int `json:"rows"`
	Cols    int `json:"cols"`
	Regs    int `json:"regs"`
	MemCols int `json:"memCols"`
}

// DefaultArray is the 4×4 fabric with memory on its first column.
var DefaultArray = Array{Rows: 4, Cols: 4, Regs: 2, MemCols: 1}

func (a Array) pes() int { return a.Rows * a.Cols }

func (a Array) supports(pe int, class string) bool {
	return class != "mem" || pe%a.Cols < a.MemCols
}

func (a Array) distance(p, q int) int {
	dr := p/a.Cols - q/a.Cols
	dc := p%a.Cols - q%a.Cols
	return abs(dr) + abs(dc)
}

func (a Array) neighbors(p int) []int {
	r, c := p/a.Cols, p%a.Cols
	var out []int
	if r > 0 {
		out = append(out, p-a.Cols)
	}
	if r+1 < a.Rows {
		out = append(out, p+a.Cols)
	}
	if c > 0 {
		out = append(out, p-1)
	}
	if c+1 < a.Cols {
		out = append(out, p+1)
	}
	return out
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

var latency = map[string]int{"alu": 1, "mul": 2, "mem": 2}

// Node is one DFG operation. Arms maps a conditional (by node) to the arm
// (1 then, 2 else) every use of the operation lies under.
type Node struct {
	Op    string
	Class string
	Arms  map[int]int
	Span  ir.Span
}

// exclusive reports whether two operations lie in different arms of one
// conditional.
func exclusive(a, b Node) bool {
	for s, arm := range a.Arms {
		if other, ok := b.Arms[s]; ok && other != arm {
			return true
		}
	}
	return false
}

// DFG is a kernel's typed data-flow graph.
type DFG struct {
	Decl   string
	Span   ir.Span
	Target Array
	Nodes  []Node
	Preds  [][]int
}

// Kernels extracts the DFG of every `@[cgra]` function ("dfg-extract").
func Kernels(v *domains.View) ([]DFG, error) {
	var out []DFG
	for _, d := range v.Attributed("cgra") {
		g, err := kernel(v, d)
		if err != nil {
			return nil, err
		}
		out = append(out, g)
	}
	return out, nil
}

func kernel(v *domains.View, d *core.Decl) (DFG, error) {
	out := DFG{Decl: d.Name, Span: d.Span, Target: DefaultArray}
	for _, a := range d.Attributes {
		if domains.AttributeName(a) != "cgra" {
			continue
		}
		switch args := domains.AttributeArgs(a); len(args) {
		case 0:
		case 1:
			t, err := target(v, d, args[0])
			if err != nil {
				return DFG{}, err
			}
			out.Target = t
		default:
			return DFG{}, domains.Diagnostic(DiagCode, d.Span, "%s: @[cgra(target)] names one std::hw.CgraTarget", d.Name)
		}
	}
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return DFG{}, err
	}
	// Arms: per graph node, the conditional arms all its uses lie under.
	uses := g.Uses()
	arms := make([]map[int]int, len(g.Nodes))
	arms[g.Result] = map[int]int{}
	for id := len(g.Nodes) - 1; id >= 0; id-- {
		if id == g.Result {
			continue
		}
		var common map[int]int
		for _, u := range uses[id] {
			if arms[u] == nil {
				continue // the user is unused itself
			}
			mine := arms[u]
			// An operand of exactly one arm of a conditional is used
			// under that arm only.
			if args := g.Nodes[u].Args; g.Nodes[u].Kind == dfg.Select {
				if k := slices.Index(args, id); k > 0 && !slices.Contains(args[k+1:], id) {
					mine = maps1(arms[u], u, k)
				}
			}
			if common == nil {
				common = mine
				continue
			}
			common = intersect(common, mine)
		}
		arms[id] = common
	}
	op := map[int]int{} // graph node → DFG node
	for id := range g.Nodes {
		n := &g.Nodes[id]
		var class string
		switch {
		case n.Kind == dfg.Param || n.Kind == dfg.Const:
			continue // a live-in or an immediate
		case n.Kind == dfg.Prim && (n.Op == "*" || n.Op == core.PrimMulWrap):
			class = "mul"
		case n.Kind == dfg.Prim || n.Kind == dfg.Select:
			class = "alu"
		case n.Kind == dfg.Builtin && strings.HasPrefix(n.Op, "array_"):
			class = "mem"
		default:
			return DFG{}, domains.Diagnostic(DiagCode, n.Span, "%s: %s %s does not run on a processing element", d.Name, n.Kind, n.Op)
		}
		name := n.Op
		if n.Kind == dfg.Select {
			name = "select"
		}
		node := Node{Op: name, Class: class, Arms: arms[id], Span: n.Span}
		var preds []int
		for _, a := range n.Args {
			if p, ok := op[a]; ok && !slices.Contains(preds, p) {
				preds = append(preds, p)
			}
		}
		slices.Sort(preds)
		op[id] = len(out.Nodes)
		out.Nodes = append(out.Nodes, node)
		out.Preds = append(out.Preds, preds)
	}
	// Arms name graph nodes; renumber them to the selects' DFG nodes.
	for i := range out.Nodes {
		renamed := make(map[int]int, len(out.Nodes[i].Arms))
		for s, arm := range out.Nodes[i].Arms {
			renamed[op[s]] = arm
		}
		out.Nodes[i].Arms = renamed
	}
	if len(out.Nodes) == 0 {
		return DFG{}, domains.Diagnostic(DiagCode, d.Span, "%s performs no operation", d.Name)
	}
	return out, nil
}

// maps1 is m with conditional s's arm k added.
func maps1(m map[int]int, s, k int) map[int]int {
	out := make(map[int]int, len(m)+1)
	for x, y := range m {
		out[x] = y
	}
	out[s] = k
	return out
}

func intersect(a, b map[int]int) map[int]int {
	out := map[int]int{}
	for s, arm := range a {
		if other, ok := b[s]; ok && other == arm {
			out[s] = arm
		}
	}
	return out
}

// target evaluates the global name to a std::hw.CgraTarget value.
func target(v *domains.View, d *core.Decl, name string) (Array, error) {
	bad := func(format string, args ...any) error {
		return domains.Diagnostic(DiagCode, d.Span, "%s: target %s: "+format, append([]any{d.Name, name}, args...)...)
	}
	g := v.Decl(name)
	if g == nil || g.Body == nil || len(g.Params) != 0 {
		return Array{}, bad("not a global value")
	}
	val, ok := v.Eval(g.Body)
	if !ok {
		return Array{}, bad("not a constant")
	}
	var f [4]int
	for i, field := range []string{"rows", "cols", "regs", "memCols"} {
		x, ok := v.Field(val, field)
		if !ok {
			return Array{}, bad("not a std::hw.CgraTarget value")
		}
		f[i] = int(x.Int)
	}
	a := Array{Rows: f[0], Cols: f[1], Regs: f[2], MemCols: f[3]}
	if a.Rows < 1 || a.Cols < 1 || a.MemCols > a.Cols {
		return Array{}, bad("a fabric has at least one row and column and at most cols memory columns")
	}
	return a, nil
}

// Unsupported is the first operation of a class no PE of the array
// executes, if any.
func (a Array) Unsupported(g DFG) (int, bool) {
	for i, n := range g.Nodes {
		supported := false
		for p := range a.pes() {
			supported = supported || a.supports(p, n.Class)
		}
		if !supported {
			return i, true
		}
	}
	return 0, false
}

// MRRG counts the modulo routing resource graph of an array at interval ii
// ("mrrg-build"): per modulo slot, a function unit, a register file and an
// output port per PE; edges are FU→out, out→neighbor FU/register,
// register→register (hold) and register→FU.
type MRRG struct {
	II    int
	Nodes int
	Edges int
}

func BuildMRRG(a Array, ii int) MRRG {
	links := 0
	for p := range a.pes() {
		links += len(a.neighbors(p))
	}
	perSlotNodes := 3 * a.pes()
	perSlotEdges := a.pes()*4 + links*2 // FU→out, out→self reg, reg hold, reg→FU, out→neighbor FU/reg
	return MRRG{II: ii, Nodes: perSlotNodes * ii, Edges: perSlotEdges * ii}
}

// MII is the lower bound on the initiation interval: the resource bound
// (operations per class over units of that class), counting mutually
// exclusive operations once per branch dimension.
func MII(a Array, g DFG) int {
	units := map[string]int{}
	for p := range a.pes() {
		for c := range latency {
			if a.supports(p, c) {
				units[c]++
			}
		}
	}
	mii := 1
	for class, groups := range exclusiveGroups(g) {
		if need := (groups + units[class] - 1) / units[class]; need > mii {
			mii = need
		}
	}
	return mii
}

// exclusiveGroups counts, per class, the operations left after merging
// mutually exclusive ones greedily (branch-dimension sharing).
func exclusiveGroups(g DFG) map[string]int {
	out := map[string]int{}
	byClass := map[string][][]int{}
	for i, n := range g.Nodes {
		groups := byClass[n.Class]
		placed := false
		for k := range groups {
			if allExclusive(g, groups[k], i) {
				groups[k] = append(groups[k], i)
				placed = true
				break
			}
		}
		if !placed {
			groups = append(groups, []int{i})
		}
		byClass[n.Class] = groups
	}
	for c, groups := range byClass {
		out[c] = len(groups)
	}
	return out
}

func allExclusive(g DFG, members []int, i int) bool {
	for _, m := range members {
		if !exclusive(g.Nodes[m], g.Nodes[i]) {
			return false
		}
	}
	return true
}

// Mapping is a modulo schedule with placement and routes.
type Mapping struct {
	II     int
	Time   []int
	PE     []int
	Routes []Route
}

// Route carries the value of From to To: PE positions at consecutive
// cycles starting when the value is ready. The first position is the
// producer or a mesh neighbor reading its output register.
type Route struct {
	From, To int
	Start    int
	Path     []int
}

// Map selects the smallest feasible initiation interval ("ii-select"),
// trying MII, MII+1, … until scheduling, placement and routing succeed.
func Map(a Array, g DFG) (Mapping, int, error) {
	if i, bad := a.Unsupported(g); bad {
		return Mapping{}, 0, domains.Diagnostic(DiagCode, g.Nodes[i].Span, "%s: no PE of the %d×%d array executes %s (%s)", g.Decl, a.Rows, a.Cols, g.Nodes[i].Op, g.Nodes[i].Class)
	}
	mii := MII(a, g)
	for ii := mii; ii <= mii+32; ii++ {
		if _, ok := Schedule(a, g, ii); !ok {
			continue
		}
		if m, ok := placeAndRoute(a, g, ii); ok {
			return m, mii, nil
		}
	}
	return Mapping{}, mii, domains.Diagnostic(DiagCode, g.Span, "%s does not map onto the %d×%d array within II %d", g.Decl, a.Rows, a.Cols, mii+32)
}

// Schedule is iterative modulo scheduling (Rau, "Iterative Modulo
// Scheduling", MICRO 1994) in topological order with a modulo
// reservation table per class; exclusive operations share a unit slot.
func Schedule(a Array, g DFG, ii int) ([]int, bool) {
	n := len(g.Nodes)
	// Trace order is a topological order of the DFG, so operands are
	// always scheduled before their users.
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	units := map[string]int{}
	for p := range a.pes() {
		for c := range latency {
			if a.supports(p, c) {
				units[c]++
			}
		}
	}
	mrt := map[string][][][]int{} // class -> slot -> unit groups
	time := make([]int, n)
	for _, v := range order {
		class := g.Nodes[v].Class
		if mrt[class] == nil {
			mrt[class] = make([][][]int, ii)
		}
		est := 0
		for _, u := range g.Preds[v] {
			est = max(est, time[u]+latency[g.Nodes[u].Class])
		}
		placed := false
		for t := est; t < est+ii && !placed; t++ {
			slot := mrt[class][t%ii]
			for k := range slot {
				if allExclusive(g, slot[k], v) {
					slot[k] = append(slot[k], v)
					placed = true
					break
				}
			}
			if !placed && len(slot) < units[class] {
				mrt[class][t%ii] = append(slot, []int{v})
				placed = true
			}
			if placed {
				time[v] = t
			}
		}
		if !placed {
			return nil, false
		}
	}
	return time, true
}

type slotKey struct{ pe, slot int }

// placeAndRoute schedules, places and routes jointly in topological order
// (edge-centric modulo scheduling, Park et al., PACT 2008): each operation
// takes the earliest cycle at or after its operands are ready for which
// some PE with a free function unit in that modulo slot can receive every
// operand ("modulo-schedule", "pe-place"); ties go to the PE with the
// shortest routes. Every dependence is routed through the time-expanded
// mesh ("route-lower"): a value may wait in a PE register or move to a
// neighbor each cycle, with link and register capacity reserved modulo II.
// An operation is delayed by at most II cycles before the interval is
// declared infeasible.
func placeAndRoute(a Array, g DFG, ii int) (Mapping, bool) {
	n := len(g.Nodes)
	time := make([]int, n)
	fu := map[slotKey][]int{} // FU occupants (mutually exclusive ops may share)
	regs := map[slotKey]int{}
	links := map[[3]int]int{} // from, to, slot -> value
	pe := make([]int, n)
	for i := range pe {
		pe[i] = -1
	}
	var routes []Route
	for v := range n {
		est := 0
		for _, u := range g.Preds[v] {
			est = max(est, time[u]+latency[g.Nodes[u].Class])
		}
		best, bestCost := -1, 0
		var bestRoutes []Route
		for t := est; t <= est+ii && best < 0; t++ {
			time[v] = t
			for p := range a.pes() {
				if !a.supports(p, g.Nodes[v].Class) {
					continue
				}
				key := slotKey{p, time[v] % ii}
				if occ := fu[key]; len(occ) > 0 && !allExclusive(g, occ, v) {
					continue
				}
				cost := 0
				var trial []Route
				ok := true
				usedRegs := map[slotKey]int{}
				usedLinks := map[[3]int]int{}
				for _, u := range g.Preds[v] {
					start := time[u] + latency[g.Nodes[u].Class]
					path, found := route(a, ii, pe[u], p, start, time[v], u, regs, links, usedRegs, usedLinks)
					if !found {
						ok = false
						break
					}
					cost += len(path)
					r := Route{From: u, To: v, Start: start, Path: path}
					reserve(a, ii, r, usedRegs, usedLinks)
					trial = append(trial, r)
				}
				if !ok {
					continue
				}
				if best < 0 || cost < bestCost {
					best, bestCost, bestRoutes = p, cost, trial
				}
			}
		}
		if best < 0 {
			return Mapping{}, false
		}
		pe[v] = best
		key := slotKey{best, time[v] % ii}
		fu[key] = append(fu[key], v)
		for _, r := range bestRoutes {
			reserve(a, ii, r, regs, links)
		}
		routes = append(routes, bestRoutes...)
	}
	return Mapping{II: ii, Time: time, PE: pe, Routes: routes}, true
}

// route finds the shortest-in-hops path for value u from PE src (ready at
// cycle start) to dst by cycle end with breadth-first search over (PE,
// cycle) states.
func route(a Array, ii, src, dst, start, end, u int, regs map[slotKey]int, links map[[3]int]int,
	usedRegs map[slotKey]int, usedLinks map[[3]int]int) ([]int, bool) {
	if start > end {
		return nil, false
	}
	type state struct{ pe, t int }
	prev := map[state]state{}
	// The producer's output register is readable by its mesh neighbors in
	// the cycle the value becomes ready.
	queue := []state{{src, start}}
	for _, q := range a.neighbors(src) {
		queue = append(queue, state{q, start})
	}
	seen := map[state]bool{}
	starts := map[state]bool{}
	for _, s := range queue {
		seen[s], starts[s] = true, true
	}
	for len(queue) > 0 {
		s := queue[0]
		queue = queue[1:]
		if s.pe == dst && s.t == end {
			var path []int
			for x := s; ; x = prev[x] {
				path = append([]int{x.pe}, path...)
				if starts[x] {
					return path, true
				}
			}
		}
		if s.t == end {
			continue
		}
		// Hold in the register file.
		next := []state{{s.pe, s.t + 1}}
		for _, q := range a.neighbors(s.pe) {
			next = append(next, state{q, s.t + 1})
		}
		for _, x := range next {
			if seen[x] || a.distance(x.pe, dst) > end-x.t {
				continue
			}
			if x.pe == s.pe {
				k := slotKey{x.pe, x.t % ii}
				if regs[k]+usedRegs[k] >= a.Regs {
					continue
				}
			} else {
				k := [3]int{s.pe, x.pe, s.t % ii}
				if owner, busy := links[k]; busy && owner != u {
					continue
				}
				if owner, busy := usedLinks[k]; busy && owner != u {
					continue
				}
			}
			seen[x] = true
			prev[x] = s
			queue = append(queue, x)
		}
	}
	return nil, false
}

func reserve(a Array, ii int, r Route, regs map[slotKey]int, links map[[3]int]int) {
	for i := 1; i < len(r.Path); i++ {
		t := r.Start + i - 1
		if r.Path[i] == r.Path[i-1] {
			regs[slotKey{r.Path[i], (t + 1) % ii}]++
		} else {
			links[[3]int{r.Path[i-1], r.Path[i], t % ii}] = r.From
		}
	}
}

// Verify proves that a mapping embeds the DFG in the MRRG
// ("graph-minor-verify"): every operation occupies a function unit of its
// class alone (up to mutually exclusive sharing) in its modulo slot, every
// dependence has a connected route that starts at its producer when the
// value is ready and ends at its consumer in the consuming cycle, and no
// link or register slot is oversubscribed.
func Verify(a Array, g DFG, m Mapping) error {
	if len(m.Time) != len(g.Nodes) || len(m.PE) != len(g.Nodes) || m.II < 1 {
		return fmt.Errorf("cgra: %s: incomplete mapping", g.Decl)
	}
	fu := map[slotKey][]int{}
	for v := range g.Nodes {
		if !a.supports(m.PE[v], g.Nodes[v].Class) {
			return fmt.Errorf("cgra: %s: node %d on a PE without %s", g.Decl, v, g.Nodes[v].Class)
		}
		key := slotKey{m.PE[v], m.Time[v] % m.II}
		if !allExclusive(g, fu[key], v) {
			return fmt.Errorf("cgra: %s: function unit conflict at PE%d slot %d", g.Decl, key.pe, key.slot)
		}
		fu[key] = append(fu[key], v)
	}
	routed := map[[2]int]bool{}
	regs := map[slotKey]int{}
	links := map[[3]int]int{}
	for _, r := range m.Routes {
		if len(r.Path) == 0 || a.distance(r.Path[0], m.PE[r.From]) > 1 || r.Path[len(r.Path)-1] != m.PE[r.To] {
			return fmt.Errorf("cgra: %s: route %d→%d does not connect its endpoints", g.Decl, r.From, r.To)
		}
		if r.Start != m.Time[r.From]+latency[g.Nodes[r.From].Class] || r.Start+len(r.Path)-1 != m.Time[r.To] {
			return fmt.Errorf("cgra: %s: route %d→%d has wrong timing", g.Decl, r.From, r.To)
		}
		for i := 1; i < len(r.Path); i++ {
			t := r.Start + i - 1
			if r.Path[i] == r.Path[i-1] {
				k := slotKey{r.Path[i], (t + 1) % m.II}
				regs[k]++
				if regs[k] > a.Regs {
					return fmt.Errorf("cgra: %s: register file of PE%d full in slot %d", g.Decl, k.pe, k.slot)
				}
				continue
			}
			if a.distance(r.Path[i], r.Path[i-1]) != 1 {
				return fmt.Errorf("cgra: %s: route %d→%d jumps between non-adjacent PEs", g.Decl, r.From, r.To)
			}
			k := [3]int{r.Path[i-1], r.Path[i], t % m.II}
			if owner, busy := links[k]; busy && owner != r.From {
				return fmt.Errorf("cgra: %s: link conflict", g.Decl)
			}
			links[k] = r.From
		}
		routed[[2]int{r.From, r.To}] = true
	}
	for v, ps := range g.Preds {
		for _, u := range ps {
			if !routed[[2]int{u, v}] {
				return fmt.Errorf("cgra: %s: dependence %d→%d is not routed", g.Decl, u, v)
			}
		}
	}
	return nil
}

// SharedPairs lists mutually exclusive operations of the same class that
// the mapping folds onto one function unit ("branch-dim-lower").
func SharedPairs(g DFG, m Mapping) [][2]int {
	var out [][2]int
	for i := range g.Nodes {
		for j := i + 1; j < len(g.Nodes); j++ {
			if m.PE[i] == m.PE[j] && m.Time[i]%m.II == m.Time[j]%m.II {
				out = append(out, [2]int{i, j})
			}
		}
	}
	return out
}
