// Package hls implements the high-level-synthesis passes of §52.2 and the
// hardware lowering of §17.9.
//
// A design is a HILANG function (Extract): an `@[hls]` total function over
// Int, or `@[hw]` for the hardware lowering without budgets. Its data-flow
// graph's +, −, ×, &, | and ^ become operations of the unit classes add,
// sub, mul, and, or and xor; its parameters are the primary inputs and its
// result the output. `@[hls(T, A, units)]` gives the latency budget T in
// cycles, the area budget A in functional-unit instances and the units, a
// global std::hw.Units value (one unit of each class, a two-cycle
// multiplier, by default); `@[secret(x, …)]` labels inputs high (and
// `result` the output) for the ReWire-style flow check; an `@[fsm]` total
// function over enumerations is a controller (ExtractFSM).
package hls

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/domains"
	"hilang/internal/domains/sat"
	"hilang/internal/ir"
)

type Unit struct {
	Count, Latency int
}

// Node is one operation: its result's name, the operation (ops.go) and
// its operands (inputs, constants or earlier nodes).
type Node struct {
	Name, Op string
	Args     []string
}

type Design struct {
	Decl    string
	Span    ir.Span
	Units   map[string]Unit
	Nodes   []Node
	Inputs  []string
	Outputs []string
	// Consts are the operands that are constants, by their Verilog
	// spelling (64'dN), with their values.
	Consts map[string]uint64
	// Spans are the source spans of the nodes, by name.
	Spans map[string]ir.Span
	// Latency and Area are the budgets: cycles and functional-unit
	// instances (0: none).
	Latency, Area int
	// High are the inputs labelled secret; HighResult labels the output.
	High       map[string]bool
	HighResult bool
	index      map[string]int
	eval       func([]int64) (int64, error)
}

// preds lists node indices each node depends on.
func (d Design) preds() [][]int {
	out := make([][]int, len(d.Nodes))
	for i, n := range d.Nodes {
		for _, a := range n.Args {
			if j, ok := d.index[a]; ok {
				out[i] = append(out[i], j)
			}
		}
	}
	return out
}

// Typecheck checks predictable timing and resources ("time-affine-
// typecheck"): every class has a unit with a fixed latency, operands are
// defined before use (the dataflow is acyclic), and outputs exist.
func (d Design) Typecheck() error {
	for i, n := range d.Nodes {
		if _, ok := d.Units[n.unit()]; !ok {
			return fmt.Errorf("hls: %s: node %s uses undeclared unit %s", d.Decl, n.Name, n.unit())
		}
		for _, a := range n.Args {
			if j, ok := d.index[a]; ok && j >= i {
				return fmt.Errorf("hls: %s: node %s reads %s before it is computed", d.Decl, n.Name, a)
			}
		}
	}
	for _, o := range d.Outputs {
		if _, ok := d.index[o]; !ok {
			return fmt.Errorf("hls: %s: output %s is not a node", d.Decl, o)
		}
	}
	return nil
}

// Schedule is a start cycle per node.
type Schedule struct {
	Start   []int
	Latency int
}

// ListSchedule applies the ALAP-priority resource-constrained heuristic to
// a typechecked design, breaking equal priorities by source order.
func (d Design) ListSchedule() Schedule {
	type node struct{ class, pending, first, alap int }
	type edge struct{ to, next int }
	type resource struct {
		Unit
		ready   scheduleQueue
		running int
		queued  bool
	}
	n := len(d.Nodes)
	nodes := make([]node, n)
	start := make([]int, n) // ASAP finish times until final starts are known
	edges := make([]edge, 1, 1+2*n)
	byClass := make(map[string]int, min(n, len(d.Units)))
	resources := make([]resource, 0, min(n, len(d.Units)))
	length := 0
	for i, nd := range d.Nodes {
		c, ok := byClass[nd.unit()]
		if !ok {
			c = len(resources)
			byClass[nd.unit()] = c
			resources = append(resources, resource{Unit: d.Units[nd.unit()]})
		}
		nodes[i].class = c
		for _, name := range nd.Args {
			if p, ok := d.index[name]; ok {
				start[i] = max(start[i], start[p])
				edges = append(edges, edge{i, nodes[p].first})
				nodes[p].first = len(edges) - 1
				nodes[i].pending++
			}
		}
		start[i] += resources[c].Latency
		length = max(length, start[i])
	}

	var eligible []int
	offer := func(id int) {
		r := &resources[id]
		if !r.queued {
			eligible = append(eligible, id)
			r.queued = true
		}
	}
	ready := func(i int) {
		nd := &nodes[i]
		resources[nd.class].ready.push(scheduleItem{nd.alap, i})
		offer(nd.class)
	}
	// The successor lists let the ALAP pass visit each dependency once.
	for i := n - 1; i >= 0; i-- {
		nd := &nodes[i]
		latency := resources[nd.class].Latency
		nd.alap = length - latency
		for e := nd.first; e != 0; e = edges[e].next {
			nd.alap = min(nd.alap, nodes[edges[e].to].alap-latency)
		}
		if nd.pending == 0 {
			ready(i)
		}
	}

	var events scheduleQueue
	cycle, total, remaining := 0, 0, n
	for remaining > 0 {
		// Classes don't share units, so their relative dispatch order
		// cannot change which ready nodes get a unit at this cycle.
		for _, id := range eligible {
			r := &resources[id]
			r.queued = false
			for len(r.ready) > 0 && (r.Latency <= 0 || r.running < r.Count) {
				i := r.ready.pop().id
				start[i] = cycle
				total = max(total, cycle+r.Latency)
				remaining--
				r.running++
				events.push(scheduleItem{cycle + max(1, r.Latency), i})
			}
		}
		if remaining == 0 {
			break
		}
		// Only completions can free a unit or make another node ready.
		// Apply all simultaneous completions before dispatching again.
		eligible = eligible[:0]
		cycle = events[0].key
		for len(events) > 0 && events[0].key == cycle {
			i := events.pop().id
			nd := &nodes[i]
			r := &resources[nd.class]
			r.running--
			if len(r.ready) > 0 {
				offer(nd.class)
			}
			for e := nd.first; e != 0; e = edges[e].next {
				j := edges[e].to
				nodes[j].pending--
				if nodes[j].pending == 0 {
					ready(j)
				}
			}
		}
	}
	return Schedule{Start: start, Latency: total}
}

type scheduleItem struct{ key, id int }

func (a scheduleItem) before(b scheduleItem) bool {
	return a.key < b.key || a.key == b.key && a.id < b.id
}

// scheduleQueue is a typed min-heap for ALAP priorities and finish cycles.
type scheduleQueue []scheduleItem

func (q *scheduleQueue) push(x scheduleItem) {
	a := *q
	i := len(a)
	a = append(a, x)
	for i > 0 {
		parent := (i - 1) / 2
		if !x.before(a[parent]) {
			break
		}
		a[i] = a[parent]
		i = parent
	}
	a[i] = x
	*q = a
}

func (q *scheduleQueue) pop() scheduleItem {
	a := *q
	first, last := a[0], a[len(a)-1]
	a = a[:len(a)-1]
	if len(a) != 0 {
		i := 0
		for i < len(a)/2 {
			child := 2*i + 1
			if child+1 < len(a) && a[child+1].before(a[child]) {
				child++
			}
			if !a[child].before(last) {
				break
			}
			a[i] = a[child]
			i = child
		}
		a[i] = last
	}
	*q = a
	return first
}

// VerifySchedule proves the schedule preserves the dataflow semantics
// ("hls-schedule-verify"): every operation starts after its operands are
// produced, no class exceeds its unit count in any cycle (units are not
// pipelined), so executing operations in schedule order computes exactly
// the values of the source order.
func (d Design) VerifySchedule(s Schedule) error {
	preds := d.preds()
	use := map[string]map[int]int{}
	for i, n := range d.Nodes {
		u := d.Units[n.unit()]
		for _, p := range preds[i] {
			if s.Start[i] < s.Start[p]+d.Units[d.Nodes[p].unit()].Latency {
				return fmt.Errorf("hls: %s: %s starts before operand %s is ready", d.Decl, n.Name, d.Nodes[p].Name)
			}
		}
		if use[n.unit()] == nil {
			use[n.unit()] = map[int]int{}
		}
		for k := range u.Latency {
			use[n.unit()][s.Start[i]+k]++
			if use[n.unit()][s.Start[i]+k] > u.Count {
				return fmt.Errorf("hls: %s: more than %d %s units busy in cycle %d", d.Decl, u.Count, n.unit(), s.Start[i]+k)
			}
		}
	}
	return nil
}

// encode builds the scheduling constraints within a latency bound L as
// CNF: x[i][c] means node i starts in cycle c; each node starts exactly
// once, early enough to finish by L, after its operands; per class and
// cycle at most Count nodes are busy (pairwise for Count = 1, by sequential
// counter otherwise).
func (d Design) encode(bound int) (*sat.Formula, [][]int) {
	f := &sat.Formula{}
	preds := d.preds()
	lat := func(i int) int { return d.Units[d.Nodes[i].unit()].Latency }
	x := make([][]int, len(d.Nodes))
	for i := range d.Nodes {
		x[i] = make([]int, bound)
		var some []int
		for c := range bound {
			x[i][c] = f.NewVar()
			if c+lat(i) > bound {
				f.Add(-x[i][c])
			}
			some = append(some, x[i][c])
		}
		f.Add(some...)
		f.AtMostOne(some)
	}
	for i := range d.Nodes {
		for _, p := range preds[i] {
			for c := range bound {
				for cp := range bound {
					if c < cp+lat(p) {
						f.Add(-x[i][c], -x[p][cp])
					}
				}
			}
		}
	}
	byClass := map[string][]int{}
	for i, n := range d.Nodes {
		byClass[n.unit()] = append(byClass[n.unit()], i)
	}
	for class, members := range byClass {
		u := d.Units[class]
		for cycle := range bound {
			var busy []int
			for _, i := range members {
				for c := max(0, cycle-u.Latency+1); c <= cycle; c++ {
					busy = append(busy, x[i][c])
				}
			}
			atMost(f, busy, u.Count)
		}
	}
	return f, x
}

// atMost adds Σ lits ≤ k with Sinz's sequential counter (CP 2005).
func atMost(f *sat.Formula, lits []int, k int) {
	if len(lits) <= k {
		return
	}
	if k == 0 {
		for _, l := range lits {
			f.Add(-l)
		}
		return
	}
	s := make([][]int, len(lits))
	for i := range lits {
		s[i] = make([]int, k)
		for j := range k {
			s[i][j] = f.NewVar()
		}
	}
	f.Add(-lits[0], s[0][0])
	for j := 1; j < k; j++ {
		f.Add(-s[0][j])
	}
	for i := 1; i < len(lits); i++ {
		f.Add(-lits[i], s[i][0])
		f.Add(-s[i-1][0], s[i][0])
		for j := 1; j < k; j++ {
			f.Add(-lits[i], -s[i-1][j-1], s[i][j])
			f.Add(-s[i-1][j], s[i][j])
		}
		f.Add(-lits[i], -s[i-1][k-1])
	}
}

// SATCertificate validates a schedule with SAT ("sat-validate-hls"): the
// schedule, read as an assignment, satisfies the CNF encoding of the
// scheduling constraints at its latency, and the formula for one cycle
// less is unsatisfiable, which certifies the latency optimal.
type SATCertificate struct {
	Variables, Clauses int
	Optimal            bool
}

func (d Design) ValidateWithSAT(s Schedule) (SATCertificate, error) {
	f, x := d.encode(s.Latency)
	assign := make([]bool, f.Vars+1)
	for i := range d.Nodes {
		assign[x[i][s.Start[i]]] = true
	}
	// Auxiliary counter variables: let the solver complete them under the
	// fixed schedule by adding the schedule as unit clauses.
	fixed := *f
	fixed.Clauses = append([][]int(nil), f.Clauses...)
	for i := range d.Nodes {
		for c := range s.Latency {
			if c == s.Start[i] {
				fixed.Add(x[i][c])
			} else {
				fixed.Add(-x[i][c])
			}
		}
	}
	model, ok := fixed.Solve()
	if !ok || !f.Satisfies(model) {
		return SATCertificate{}, fmt.Errorf("hls: %s: schedule violates its SAT encoding", d.Decl)
	}
	cert := SATCertificate{Variables: f.Vars, Clauses: len(f.Clauses)}
	if s.Latency > 1 && f.Vars < 4000 {
		shorter, _ := d.encode(s.Latency - 1)
		_, feasible := shorter.Solve()
		cert.Optimal = !feasible
	}
	return cert, nil
}

// Binding assigns operations to unit instances and values to registers.
type Binding struct {
	Instance  []int // per node
	Registers []int // per node (its result register)
	RegCount  int
}

// Bind shares resources ("resource-share-verify"): per class, operations
// sorted by start take the first instance free during their whole busy
// interval (the left-edge algorithm; Hashimoto & Stevens, 1971, optimal for
// interval graphs); results take registers by the same algorithm over value
// lifetimes. Sharing preserves behaviour because no two operations or
// live values ever occupy one instance or register at the same time,
// which VerifyBinding re-checks.
func (d Design) Bind(s Schedule) Binding {
	n := len(d.Nodes)
	b := Binding{Instance: make([]int, n), Registers: make([]int, n)}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, c int) bool { return s.Start[order[a]] < s.Start[order[c]] })
	freeAt := map[string][]int{}
	for _, i := range order {
		class := d.Nodes[i].unit()
		inst := -1
		for k, t := range freeAt[class] {
			if t <= s.Start[i] {
				inst = k
				break
			}
		}
		end := s.Start[i] + d.Units[class].Latency
		if inst < 0 {
			inst = len(freeAt[class])
			freeAt[class] = append(freeAt[class], end)
		} else {
			freeAt[class][inst] = end
		}
		b.Instance[i] = inst
	}
	born, lastUse := d.lifetimes(s)
	// Registers by left-edge interval colouring: values in order of the
	// cycle they appear in; a value written at the end of cycle born−1
	// may take a register whose last read was before that cycle ended.
	byBirth := append([]int(nil), order...)
	sort.SliceStable(byBirth, func(a, c int) bool { return born[byBirth[a]] < born[byBirth[c]] })
	var regFree []int
	for _, i := range byBirth {
		r := -1
		for k, t := range regFree {
			if t < born[i] {
				r = k
				break
			}
		}
		if r < 0 {
			r = len(regFree)
			regFree = append(regFree, lastUse[i])
		} else {
			regFree[r] = lastUse[i]
		}
		b.Registers[i] = r
	}
	b.RegCount = len(regFree)
	return b
}

// lifetimes returns, per value, the cycle it is available from (its
// producer writes it at the end of the cycle before) and the last cycle it
// is read in: its consumers read operands in their completion cycle, and
// outputs are read after the last cycle.
func (d Design) lifetimes(s Schedule) (born, lastUse []int) {
	n := len(d.Nodes)
	born, lastUse = make([]int, n), make([]int, n)
	for i, nd := range d.Nodes {
		born[i] = s.Start[i] + d.Units[nd.unit()].Latency
		lastUse[i] = born[i]
		for _, o := range d.Outputs {
			if o == nd.Name {
				lastUse[i] = s.Latency
			}
		}
	}
	for i, ps := range d.preds() {
		for _, p := range ps {
			lastUse[p] = max(lastUse[p], s.Start[i]+d.Units[d.Nodes[i].unit()].Latency-1)
		}
	}
	return born, lastUse
}

// VerifyBinding checks that shared instances and registers never overlap.
func (d Design) VerifyBinding(s Schedule, b Binding) error {
	for i := range d.Nodes {
		for j := i + 1; j < len(d.Nodes); j++ {
			if d.Nodes[i].unit() != d.Nodes[j].unit() || b.Instance[i] != b.Instance[j] {
				continue
			}
			li, lj := d.Units[d.Nodes[i].unit()].Latency, d.Units[d.Nodes[j].unit()].Latency
			if s.Start[i] < s.Start[j]+lj && s.Start[j] < s.Start[i]+li {
				return fmt.Errorf("hls: %s: %s and %s share an instance while both busy", d.Decl, d.Nodes[i].Name, d.Nodes[j].Name)
			}
		}
	}
	if b.RegCount > len(d.Nodes) {
		return fmt.Errorf("hls: %s: more registers than values", d.Decl)
	}
	// j's write lands at the end of cycle born[j] − 1, so it clobbers i
	// when i is still read from cycle born[j] on.
	born, lastUse := d.lifetimes(s)
	for i := range d.Nodes {
		for j := range d.Nodes {
			if i != j && b.Registers[i] == b.Registers[j] && born[i] <= born[j] && born[j] <= lastUse[i] {
				return fmt.Errorf("hls: %s: %s overwrites %s's register while it is live", d.Decl, d.Nodes[j].Name, d.Nodes[i].Name)
			}
		}
	}
	return nil
}

var verilogModuleName = strings.NewReplacer("$", "_", ":", "_")

// Verilog emits the scheduled, bound datapath with its controller
// ("rtl-emit"): one case per cycle firing that cycle's register updates.
func (d Design) Verilog(s Schedule, b Binding) string {
	var w strings.Builder
	// Reserve the scaffold plus typical case and assignment lines.
	w.Grow(220 + 28*min(max(s.Latency, 0), 4096) + 40*min(len(d.Nodes), 4096))
	var digits [20]byte
	writeInt := func(i int) {
		w.Write(strconv.AppendInt(digits[:0], int64(i), 10))
	}
	writeReg := func(i int) {
		w.WriteString("r[")
		writeInt(i)
		w.WriteByte(']')
	}
	operand := func(a string) string {
		if j, ok := d.index[a]; ok {
			return "r[" + strconv.Itoa(b.Registers[j]) + "]"
		}
		return a
	}
	w.WriteString("module ")
	w.WriteString(verilogModuleName.Replace(d.Decl))
	w.WriteString("(input clk, input rst")
	inputs := map[string]bool{}
	for _, n := range d.Nodes {
		for _, a := range n.Args {
			if _, isConst := d.Consts[a]; isConst {
				continue
			}
			if _, ok := d.index[a]; !ok && !inputs[a] {
				inputs[a] = true
				w.WriteString(", input [63:0] ")
				w.WriteString(a)
			}
		}
	}
	for _, o := range d.Outputs {
		w.WriteString(", output [63:0] out_")
		w.WriteString(o)
	}
	w.WriteString(");\n  reg [31:0] state;\n  reg [63:0] r [0:")
	writeInt(max(b.RegCount-1, 0))
	w.WriteString("];\n")
	w.WriteString("  always @(posedge clk) begin\n    if (rst) state <= 0; else state <= state + 1;\n    case (state)\n")
	if s.Latency > 0 {
		// Link nodes by completion cycle. Reverse insertion preserves
		// source order, including when several nodes finish together.
		first := make(map[int]int, min(len(d.Nodes), s.Latency))
		next := make([]int, len(d.Nodes))
		for i := len(d.Nodes) - 1; i >= 0; i-- {
			end := s.Start[i] + d.Units[d.Nodes[i].unit()].Latency - 1
			if end >= 0 && end < s.Latency {
				next[i], first[end] = first[end], i+1
			}
		}
		for c := range s.Latency {
			w.WriteString("      ")
			writeInt(c)
			w.WriteString(": begin\n")
			for link := first[c]; link != 0; link = next[link-1] {
				i := link - 1
				n := &d.Nodes[i]
				w.WriteString("        ")
				writeReg(b.Registers[i])
				w.WriteString(" <= ")
				args := make([]string, len(n.Args))
				for j, a := range n.Args {
					args[j] = operand(a)
				}
				w.WriteString(verilogExpr(n.Op, args))
				w.WriteString(";\n")
			}
			w.WriteString("      end\n")
		}
	}
	w.WriteString("    endcase\n  end\n")
	for _, o := range d.Outputs {
		w.WriteString("  assign out_")
		w.WriteString(o)
		w.WriteString(" = ")
		w.WriteString(operand(o))
		w.WriteString(";\n")
	}
	w.WriteString("endmodule\n")
	return w.String()
}

// Scheduled is the design's verified schedule and binding: the list
// schedule, or, when it misses the latency budget, a schedule within the
// budget found by SAT. ok is false when no schedule meets the budget; the
// list schedule is returned then. The result is computed once per design.
func (d Design) Scheduled() (Schedule, Binding, bool, error) {
	e := d.synthesis()
	e.once.Do(func() { e.s, e.b, e.ok, e.err = d.schedule() })
	return e.s, e.b, e.ok, e.err
}

func (d Design) schedule() (s Schedule, b Binding, ok bool, err error) {
	s = d.ListSchedule()
	if d.Latency > 0 && s.Latency > d.Latency {
		within, found := d.ScheduleWithin(d.Latency)
		if !found {
			return s, d.Bind(s), false, nil
		}
		s = within
	}
	if err := d.VerifySchedule(s); err != nil {
		return s, Binding{}, false, err
	}
	b = d.Bind(s)
	return s, b, true, d.VerifyBinding(s, b)
}

// ScheduleWithin solves the scheduling constraints within bound cycles
// (encode); found is false when they are unsatisfiable.
func (d Design) ScheduleWithin(bound int) (Schedule, bool) {
	f, x := d.encode(bound)
	model, ok := f.Solve()
	if !ok {
		return Schedule{}, false
	}
	s := Schedule{Start: make([]int, len(d.Nodes))}
	for i := range d.Nodes {
		for c, lit := range x[i] {
			if model[lit] {
				s.Start[i] = c
				s.Latency = max(s.Latency, c+d.Units[d.Nodes[i].unit()].Latency)
				break
			}
		}
	}
	return s, true
}

// Instances counts the functional-unit instances a binding uses.
func (d Design) Instances(b Binding) int {
	seen := map[string]map[int]bool{}
	n := 0
	for i, nd := range d.Nodes {
		if seen[nd.unit()] == nil {
			seen[nd.unit()] = map[int]bool{}
		}
		if !seen[nd.unit()][b.Instance[i]] {
			seen[nd.unit()][b.Instance[i]] = true
			n++
		}
	}
	return n
}

// Timing types the design's operations in time ("time-affine-typecheck",
// after Dahlia's time-sensitive affine types): with every unit fixed-
// latency, each value has a static earliest cycle (ASAP over the dataflow,
// resources aside) and, under a latency budget, a latest one (ALAP); a
// value whose window is empty cannot be computed in time, whatever the
// resources, and is rejected at its operation. It returns the critical
// path and the summed slack of the windows.
func (d Design) Timing() (critical, slack int, err error) {
	preds := d.preds()
	done := make([]int, len(d.Nodes))
	for i, n := range d.Nodes {
		start := 0
		for _, p := range preds[i] {
			start = max(start, done[p])
		}
		done[i] = start + d.Units[n.unit()].Latency
		critical = max(critical, done[i])
	}
	if d.Latency == 0 {
		return critical, 0, nil
	}
	latest := make([]int, len(d.Nodes)) // latest completion cycle
	for i := range latest {
		latest[i] = d.Latency
	}
	for i := len(d.Nodes) - 1; i >= 0; i-- {
		begin := latest[i] - d.Units[d.Nodes[i].unit()].Latency
		if latest[i] < done[i] {
			return critical, 0, domains.Diagnostic(DiagCode, d.Spans[d.Nodes[i].Name], "%s: this operation completes at cycle %d at the earliest, after the latency budget of %d cycles", d.Decl, done[i], d.Latency)
		}
		slack += latest[i] - done[i]
		for _, p := range preds[i] {
			latest[p] = min(latest[p], begin)
		}
	}
	return critical, slack, nil
}

// fingerprint identifies a design by everything synthesis reads.
func (d Design) fingerprint() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s|%d|%d|", d.Decl, d.Latency, d.Area)
	for _, c := range slices.Sorted(maps.Keys(d.Units)) {
		fmt.Fprintf(&b, "%s=%d/%d,", c, d.Units[c].Count, d.Units[c].Latency)
	}
	for _, n := range d.Nodes {
		b.WriteString(n.Name + "=" + n.Op + "(" + strings.Join(n.Args, ",") + ");")
	}
	for _, c := range slices.Sorted(maps.Keys(d.Consts)) {
		fmt.Fprintf(&b, "%s=%d;", c, d.Consts[c])
	}
	b.WriteString(strings.Join(d.Outputs, ","))
	return b.String()
}

// synthesis is the verified result of synthesizing one design, computed
// once however many passes and emitters ask for it.
type synthesis struct {
	once    sync.Once
	s       Schedule
	b       Binding
	ok      bool
	err     error
	rtlOnce sync.Once
	rtl     string
	rtlErr  error
	satOnce sync.Once
	sat     SATCertificate
	satErr  error
}

var (
	synthMu    sync.Mutex
	synthCache = map[string]*synthesis{}
)

// maxCached bounds the synthesis cache; it is cleared when full.
const maxCached = 1024

func (d Design) synthesis() *synthesis {
	key := d.fingerprint()
	synthMu.Lock()
	defer synthMu.Unlock()
	e := synthCache[key]
	if e == nil {
		if len(synthCache) >= maxCached {
			clear(synthCache)
		}
		e = &synthesis{}
		synthCache[key] = e
	}
	return e
}

// VerifiedVerilog is the design's RTL ("rtl-emit"), emitted from its
// verified schedule and binding and simulated against the dataflow and the
// function; ok is false when no schedule meets the latency budget.
func (d Design) VerifiedVerilog() (src string, ok bool, err error) {
	s, b, ok, err := d.Scheduled()
	if err != nil || !ok {
		return "", ok, err
	}
	e := d.synthesis()
	e.rtlOnce.Do(func() {
		e.rtl = d.Verilog(s, b)
		e.rtlErr = d.CheckVerilog(e.rtl)
	})
	return e.rtl, true, e.rtlErr
}

// SATValidated is ValidateWithSAT of the design's schedule, computed once
// per design; ok is false when no schedule meets the latency budget.
func (d Design) SATValidated() (cert SATCertificate, latency int, ok bool, err error) {
	s, _, ok, err := d.Scheduled()
	if err != nil || !ok {
		return SATCertificate{}, s.Latency, ok, err
	}
	e := d.synthesis()
	e.satOnce.Do(func() { e.sat, e.satErr = d.ValidateWithSAT(s) })
	return e.sat, s.Latency, true, e.satErr
}
