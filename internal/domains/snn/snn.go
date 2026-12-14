// Package snn implements the spiking-neural-network passes of §41.2.
//
// A network is the std::snn SNN value a program declares with
// `Neural.spiking`: neurons with a threshold and their dynamics — a total
// HILANG function on the potential, read as its data-flow graph (dfg) —,
// synapses and timed input currents. Each step a neuron's potential v
// becomes dynamics(v) plus its input; at the threshold it fires and resets
// to zero. The potential is a 16-bit accumulator: the checks prove
// excitation never overflows it, and inhibition saturates at its minimum.
package snn

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected network.
const DiagCode = "domain-snn"

type Neuron struct {
	Threshold int64
	Dynamics  *dfg.Graph // one Int parameter, the potential
	Span      ir.Span
}

type Synapse struct {
	Pre, Post int
	Weight    int64
	Delay     int
	Span      ir.Span
}

type Stimulus struct {
	Neuron int
	Weight int64
	Time   int
	Span   ir.Span
}

// Network is a spiking network: neurons, synapses in compressed sparse row
// order by presynaptic neuron, inputs.
type Network struct {
	Decl     string
	Span     ir.Span
	Neurons  []Neuron
	Synapses []Synapse
	Inputs   []Stimulus
}

// Extract reads the network of every `Neural.spiking(net)`.
func Extract(v *domains.View) ([]Network, error) {
	var out []Network
	graphs := map[string]*dfg.Graph{}
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Neural" || ev.Op != "spiking" {
				continue
			}
			if len(ev.Values) != 1 || ev.Values[0].Kind != domains.VCtor {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: spiking takes a constant SNN value", t.Decl)
			}
			g, err := network(v, t.Decl, ev.Values[0], graphs)
			if err != nil {
				return nil, err
			}
			out = append(out, g)
		}
	}
	return out, nil
}

func network(v *domains.View, decl string, val domains.Value, graphs map[string]*dfg.Graph) (Network, error) {
	g := Network{Decl: decl, Span: val.Span}
	field := func(s domains.Value, name string) (domains.Value, error) {
		f, ok := v.Field(s, name)
		if !ok {
			return f, domains.Diagnostic(DiagCode, s.Span, "%s: %s has no field %s", decl, s.Name, name)
		}
		return f, nil
	}
	integer := func(s domains.Value, name string, lo, hi int64) (int64, ir.Span, error) {
		f, err := field(s, name)
		if err != nil {
			return 0, s.Span, err
		}
		if f.Kind != domains.VInt && f.Kind != domains.VNat {
			return 0, f.Span, domains.Diagnostic(DiagCode, f.Span, "%s: %s is not a constant integer", decl, name)
		}
		if f.Int < lo || f.Int > hi {
			return 0, f.Span, domains.Diagnostic(DiagCode, f.Span, "%s: %s %d outside [%d, %d]", decl, name, f.Int, lo, hi)
		}
		return f.Int, f.Span, nil
	}
	list := func(name string) ([]domains.Value, error) {
		f, err := field(val, name)
		if err != nil {
			return nil, err
		}
		return listElems(f), nil
	}
	neurons, err := list("neurons")
	if err != nil {
		return g, err
	}
	for _, n := range neurons {
		th, _, err := integer(n, "threshold", math.MinInt64, math.MaxInt64)
		if err != nil {
			return g, err
		}
		f, err := field(n, "dynamics")
		if err != nil {
			return g, err
		}
		if f.Kind != domains.VGlobal {
			return g, domains.Diagnostic(DiagCode, f.Span, "%s: a neuron's dynamics is a named total function", decl)
		}
		gr := graphs[f.Name]
		if gr == nil {
			if gr, err = dfg.Build(v.Data, v.Decl(f.Name)); err != nil {
				return g, err
			}
			if len(gr.Params) != 1 {
				return g, domains.Diagnostic(DiagCode, f.Span, "%s: dynamics %s takes the potential alone", decl, f.Name)
			}
			graphs[f.Name] = gr
		}
		g.Neurons = append(g.Neurons, Neuron{Threshold: th, Dynamics: gr, Span: n.Span})
	}
	n := int64(len(g.Neurons))
	synapses, err := list("synapses")
	if err != nil {
		return g, err
	}
	for _, s := range synapses {
		pre, _, err := integer(s, "pre", 0, n-1)
		if err != nil {
			return g, err
		}
		post, _, err := integer(s, "post", 0, n-1)
		if err != nil {
			return g, err
		}
		w, _, err := integer(s, "weight", math.MinInt64, math.MaxInt64)
		if err != nil {
			return g, err
		}
		d, _, err := integer(s, "delay", 0, 1<<20)
		if err != nil {
			return g, err
		}
		g.Synapses = append(g.Synapses, Synapse{Pre: int(pre), Post: int(post), Weight: w, Delay: int(d), Span: s.Span})
	}
	inputs, err := list("inputs")
	if err != nil {
		return g, err
	}
	for _, s := range inputs {
		id, _, err := integer(s, "neuron", 0, n-1)
		if err != nil {
			return g, err
		}
		w, _, err := integer(s, "current", math.MinInt64, math.MaxInt64)
		if err != nil {
			return g, err
		}
		at, _, err := integer(s, "step", 0, 1<<20)
		if err != nil {
			return g, err
		}
		g.Inputs = append(g.Inputs, Stimulus{Neuron: int(id), Weight: w, Time: int(at), Span: s.Span})
	}
	sort.SliceStable(g.Synapses, func(i, j int) bool { return g.Synapses[i].Pre < g.Synapses[j].Pre })
	return g, nil
}

// listElems reads a std::list List value built from Cons and Nil.
func listElems(v domains.Value) []domains.Value {
	var out []domains.Value
	for v.Kind == domains.VCtor && strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2 {
		out = append(out, v.Fields[0])
		v = v.Fields[1]
	}
	return out
}

// CheckTopology validates connectivity and weight refinements
// ("snn-topology-typecheck"): weights fit the 8-bit signed synapse format,
// delays are at least one step (no instantaneous cycles), and every neuron
// with outgoing synapses is reachable from an input or another neuron.
func (g Network) CheckTopology() error {
	indeg := make([]int, len(g.Neurons))
	for _, s := range g.Synapses {
		if s.Weight < -128 || s.Weight > 127 {
			return domains.Diagnostic(DiagCode, s.Span, "%s: weight %d of %d→%d exceeds the 8-bit range", g.Decl, s.Weight, s.Pre, s.Post)
		}
		if s.Delay < 1 || s.Delay > 64 {
			return domains.Diagnostic(DiagCode, s.Span, "%s: delay %d of %d→%d outside 1..64", g.Decl, s.Delay, s.Pre, s.Post)
		}
		indeg[s.Post]++
	}
	driven := make([]bool, len(g.Neurons))
	for _, in := range g.Inputs {
		driven[in.Neuron] = true
	}
	for _, s := range g.Synapses {
		if !driven[s.Pre] && indeg[s.Pre] == 0 {
			return domains.Diagnostic(DiagCode, s.Span, "%s: neuron %d has synapses but no input can reach it", g.Decl, s.Pre)
		}
	}
	return nil
}

// The 16-bit potential accumulator.
const (
	potMin = math.MinInt16
	potMax = math.MaxInt16
)

// CheckDynamics validates the neuron equations ("neuron-dynamics-
// typecheck") on every 16-bit potential, exhaustively: the dynamics never
// traps, decays toward rest (0 ≤ f(v) ≤ v for v ≥ 0, v ≤ f(v) ≤ 0 below),
// the threshold is positive, and the threshold plus the largest excitation
// a step can bring fits the accumulator — so a potential below the
// threshold stays in range after any step.
func (g Network) CheckDynamics() error {
	maxIn := make([]int64, len(g.Neurons))
	for _, s := range g.Synapses {
		if s.Weight > 0 {
			maxIn[s.Post] += s.Weight
		}
	}
	for _, in := range g.Inputs {
		if in.Weight > 0 {
			maxIn[in.Neuron] += in.Weight
		}
	}
	checked := map[*dfg.Graph]error{}
	for i, n := range g.Neurons {
		if n.Threshold <= 0 {
			return domains.Diagnostic(DiagCode, n.Span, "%s: neuron %d threshold %d is not positive", g.Decl, i, n.Threshold)
		}
		if n.Threshold+maxIn[i] > potMax {
			return domains.Diagnostic(DiagCode, n.Span, "%s: neuron %d potential may overflow the 16-bit accumulator", g.Decl, i)
		}
		err, done := checked[n.Dynamics]
		if !done {
			err = decays(n.Dynamics)
			checked[n.Dynamics] = err
		}
		if err != nil {
			return domains.Diagnostic(DiagCode, n.Span, "%s: neuron %d: %v", g.Decl, i, err)
		}
	}
	return nil
}

// decays proves f decays toward rest on every 16-bit potential.
func decays(f *dfg.Graph) error {
	for v := int64(potMin); v <= potMax; v++ {
		r, err := f.Eval([]int64{v})
		if err != nil {
			return fmt.Errorf("dynamics %s traps at potential %d: %v", f.Decl, v, err)
		}
		if v >= 0 && (r < 0 || r > v) || v < 0 && (r > 0 || r < v) {
			return fmt.Errorf("dynamics %s(%d) = %d does not decay toward rest", f.Decl, v, r)
		}
	}
	return nil
}

// Core is the target neurosynaptic core: neuron and synapse capacity and a
// crossbar of axons × neurons.
type Core struct {
	Neurons, Synapses, Axons int
}

// DefaultCore is a small Loihi-like core (scaled for compile-time proofs).
var DefaultCore = Core{Neurons: 16, Synapses: 64, Axons: 16}

// MapCores partitions neurons onto cores ("core-map"): neurons are visited
// in BFS order of the synapse graph (keeping connected neurons together) and
// packed first-fit into cores while both neuron and synapse capacities hold.
// It returns the core of each neuron and the per-core loads as proof.
func (g Network) MapCores(c Core) ([]int, [][2]int, error) {
	n := len(g.Neurons)
	adj := make([][]int, n)
	fanIn := make([]int, n)
	for _, s := range g.Synapses {
		adj[s.Pre] = append(adj[s.Pre], s.Post)
		adj[s.Post] = append(adj[s.Post], s.Pre)
		fanIn[s.Post]++
	}
	order := make([]int, 0, n)
	seen := make([]bool, n)
	for start := range n {
		if seen[start] {
			continue
		}
		queue := []int{start}
		seen[start] = true
		for len(queue) > 0 {
			v := queue[0]
			queue = queue[1:]
			order = append(order, v)
			for _, w := range adj[v] {
				if !seen[w] {
					seen[w] = true
					queue = append(queue, w)
				}
			}
		}
	}
	core := make([]int, n)
	var loads [][2]int
	for _, v := range order {
		if fanIn[v] > c.Synapses {
			return nil, nil, domains.Diagnostic(DiagCode, g.Neurons[v].Span, "%s: neuron %d has %d input synapses, a core holds %d", g.Decl, v, fanIn[v], c.Synapses)
		}
		placed := false
		for k := range loads {
			if loads[k][0]+1 <= c.Neurons && loads[k][1]+fanIn[v] <= c.Synapses {
				loads[k][0]++
				loads[k][1] += fanIn[v]
				core[v], placed = k, true
				break
			}
		}
		if !placed {
			core[v] = len(loads)
			loads = append(loads, [2]int{1, fanIn[v]})
		}
	}
	return core, loads, nil
}

// FitCrossbars proves the resource fit after pruning and quantization
// ("crossbar-fit"): synapses with |w| < 1 after rounding are pruned, the
// rest are 8-bit; each core needs one crossbar row per distinct presynaptic
// source (axon) and must fit its axon budget.
func (g Network) FitCrossbars(c Core, core []int) ([]int, int, error) {
	axons := map[[2]int]bool{}
	pruned := 0
	for _, s := range g.Synapses {
		if s.Weight == 0 {
			pruned++
			continue
		}
		axons[[2]int{core[s.Post], s.Pre}] = true
	}
	per := map[int]int{}
	for k := range axons {
		per[k[0]]++
	}
	cores := 0
	for _, k := range core {
		cores = max(cores, k+1)
	}
	out := make([]int, cores)
	for k, a := range per {
		if a > c.Axons {
			return nil, pruned, domains.Diagnostic(DiagCode, g.Span, "%s: core %d needs %d axons, the crossbar has %d", g.Decl, k, a, c.Axons)
		}
		out[k] = a
	}
	return out, pruned, nil
}

// RouteSpikes routes inter-core synapses on a square mesh of cores with
// dimension-order (XY) routing ("spike-route"); the bandwidth grade is the
// worst link load in spike messages per time step (each synapse may carry
// one spike per step).
func (g Network) RouteSpikes(core []int) (hops, worst int) {
	cores := 0
	for _, k := range core {
		cores = max(cores, k+1)
	}
	side := int(math.Ceil(math.Sqrt(float64(max(cores, 1)))))
	load := map[[3]int]int{}
	seen := map[[2]int]bool{}
	for _, s := range g.Synapses {
		a, b := core[s.Pre], core[s.Post]
		if a == b || seen[[2]int{s.Pre, b}] {
			continue
		}
		seen[[2]int{s.Pre, b}] = true // one message per source and destination core
		x, y := a%side, a/side
		tx, ty := b%side, b/side
		for x != tx {
			step := 1
			if tx < x {
				step = -1
			}
			load[[3]int{x, y, step}]++
			x += step
			hops++
		}
		for y != ty {
			step := 2
			if ty < y {
				step = -2
			}
			load[[3]int{x, y, step}]++
			y += step / 2
			hops++
		}
	}
	for _, l := range load {
		worst = max(worst, l)
	}
	return hops, worst
}

// Timing computes max-plus latency and throughput bounds ("maxplus-timing"):
// the latency is the longest delay path from an input neuron (Bellman–Ford
// on the max-plus semiring over acyclic parts, cycles excluded), and the
// throughput bound is the maximum cycle mean of the delay graph by Karp's
// algorithm (Karp, Discrete Math. 1978); a positive-weight recurrent cycle
// with mean μ sustains at most one spike per μ steps around it.
func (g Network) Timing() (latency int, cycleMean float64) {
	n := len(g.Neurons)
	const negInf = math.MinInt / 4
	dist := make([]int, n)
	for i := range dist {
		dist[i] = negInf
	}
	for _, in := range g.Inputs {
		dist[in.Neuron] = max(dist[in.Neuron], in.Time)
	}
	for range n {
		changed := false
		for _, s := range g.Synapses {
			if dist[s.Pre] != negInf && dist[s.Pre]+s.Delay > dist[s.Post] && dist[s.Pre]+s.Delay <= 64*n {
				dist[s.Post] = dist[s.Pre] + s.Delay
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	for _, d := range dist {
		latency = max(latency, d)
	}
	// Karp: D_k(v) = max weight of a k-edge walk ending at v.
	d := make([][]int, n+1)
	for k := range d {
		d[k] = make([]int, n)
		for v := range d[k] {
			d[k][v] = negInf
		}
	}
	for v := range n {
		d[0][v] = 0
	}
	for k := 1; k <= n; k++ {
		for _, s := range g.Synapses {
			if d[k-1][s.Pre] != negInf {
				d[k][s.Post] = max(d[k][s.Post], d[k-1][s.Pre]+s.Delay)
			}
		}
	}
	cycleMean = 0
	for v := range n {
		if d[n][v] == negInf {
			continue
		}
		worst := math.Inf(1)
		for k := range n {
			if d[k][v] == negInf {
				continue
			}
			worst = math.Min(worst, float64(d[n][v]-d[k][v])/float64(n-k))
		}
		if !math.IsInf(worst, 1) {
			cycleMean = math.Max(cycleMean, worst)
		}
	}
	return latency, cycleMean
}

// Simulate runs the network for steps time steps with its dynamics; it is
// the reference semantics the lowered configurations are checked against
// and returns each neuron's spike times. CheckDynamics proves the
// dynamics evaluates on every potential the accumulator holds.
func (g Network) Simulate(steps int) ([][]int, error) {
	n := len(g.Neurons)
	potential := make([]int64, n)
	pending := map[int][]int64{} // time*n + neuron -> currents
	for _, in := range g.Inputs {
		k := in.Time*n + in.Neuron
		pending[k] = append(pending[k], in.Weight)
	}
	out := make([][]int, n)
	for t := range steps {
		for i := range n {
			v, err := g.Neurons[i].Dynamics.Eval([]int64{potential[i]})
			if err != nil {
				return nil, err
			}
			for _, w := range pending[t*n+i] {
				v += w
			}
			potential[i] = max(v, potMin)
			delete(pending, t*n+i)
		}
		for i := range n {
			if potential[i] < g.Neurons[i].Threshold {
				continue
			}
			potential[i] = 0
			out[i] = append(out[i], t)
			for _, s := range g.Synapses {
				if s.Pre == i {
					k := (t+s.Delay)*n + s.Post
					pending[k] = append(pending[k], s.Weight)
				}
			}
		}
	}
	return out, nil
}
