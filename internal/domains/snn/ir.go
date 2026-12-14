package snn

import (
	"encoding/json"
	"fmt"
	"slices"

	"hilang/internal/domains/dfg"
)

// IR is the hardware-independent SNN IR ("snn-ir-build", in the spirit of
// DarwinMDL): the neuron dynamics as data-flow graphs, neurons by number,
// synapses in compressed sparse row form by presynaptic neuron, and the
// timed inputs. Every backend reads this form; ReadIR checks it and
// rebuilds the network it describes.
type IR struct {
	Decl      string                `json:"decl"`
	Functions map[string]IRFunction `json:"functions"`
	Neurons   []IRNeuron            `json:"neurons"`
	Offsets   []int                 `json:"offsets"` // synapses of neuron i: [Offsets[i], Offsets[i+1])
	Post      []int                 `json:"post"`
	Weight    []int64               `json:"weight"`
	Delay     []int                 `json:"delay"`
	Inputs    []IRInput             `json:"inputs"`
}

// IRFunction is a dynamics function: nodes in topological order, node 0
// the potential.
type IRFunction struct {
	Nodes  []IRNode `json:"nodes"`
	Result int      `json:"result"`
}

// IRNode is one operation: "param", "const" (Value), "prim" (Op over
// Args) or "select" (Args: condition, then, else).
type IRNode struct {
	Kind  string `json:"kind"`
	Op    string `json:"op,omitempty"`
	Args  []int  `json:"args,omitempty"`
	Value int64  `json:"value,omitempty"`
}

type IRNeuron struct {
	Threshold int64  `json:"threshold"`
	Dynamics  string `json:"dynamics"`
}

type IRInput struct {
	Neuron  int   `json:"neuron"`
	Current int64 `json:"current"`
	Step    int   `json:"step"`
}

// BuildIR lowers the network to the IR.
func (g Network) BuildIR() (IR, error) {
	r := IR{Decl: g.Decl, Functions: map[string]IRFunction{}, Offsets: make([]int, len(g.Neurons)+1)}
	for _, n := range g.Neurons {
		f := n.Dynamics
		if _, done := r.Functions[f.Decl]; !done {
			fn := IRFunction{Result: f.Result}
			for _, node := range f.Nodes {
				switch node.Kind {
				case dfg.Param, dfg.Const, dfg.Prim, dfg.Select:
				default:
					return r, fmt.Errorf("snn: %s: dynamics %s uses a %s node, which the IR does not have", g.Decl, f.Decl, node.Kind)
				}
				fn.Nodes = append(fn.Nodes, IRNode{Kind: node.Kind.String(), Op: node.Op, Args: slices.Clone(node.Args), Value: node.Value})
			}
			r.Functions[f.Decl] = fn
		}
		r.Neurons = append(r.Neurons, IRNeuron{Threshold: n.Threshold, Dynamics: f.Decl})
	}
	for _, s := range g.Synapses {
		r.Offsets[s.Pre+1]++
		r.Post = append(r.Post, s.Post)
		r.Weight = append(r.Weight, s.Weight)
		r.Delay = append(r.Delay, s.Delay)
	}
	for i := range g.Neurons {
		r.Offsets[i+1] += r.Offsets[i]
	}
	for _, in := range g.Inputs {
		r.Inputs = append(r.Inputs, IRInput{Neuron: in.Neuron, Current: in.Weight, Step: in.Time})
	}
	return r, nil
}

// ReadIR decodes and checks an IR document — sorted offsets covering the
// synapse arrays, indices in range, graphs whose operands precede their
// users and whose operators are evaluated — and rebuilds its network.
func ReadIR(data []byte) (Network, error) {
	var r IR
	if err := json.Unmarshal(data, &r); err != nil {
		return Network{}, fmt.Errorf("snn-ir: %w", err)
	}
	n := len(r.Neurons)
	g := Network{Decl: r.Decl}
	if len(r.Offsets) != n+1 || r.Offsets[0] != 0 || r.Offsets[n] != len(r.Post) || len(r.Weight) != len(r.Post) || len(r.Delay) != len(r.Post) {
		return g, fmt.Errorf("snn-ir: the synapse arrays do not match the offsets")
	}
	graphs := map[string]*dfg.Graph{}
	for name, f := range r.Functions {
		gr := &dfg.Graph{Decl: name, Result: f.Result}
		for i, node := range f.Nodes {
			for _, a := range node.Args {
				if a < 0 || a >= i {
					return g, fmt.Errorf("snn-ir: %s: node %d reads node %d", name, i, a)
				}
			}
			var k dfg.Kind
			switch node.Kind {
			case "param":
				if i != 0 {
					return g, fmt.Errorf("snn-ir: %s: the potential is node 0", name)
				}
				k = dfg.Param
				gr.Params = []int{0}
			case "const":
				k = dfg.Const
			case "prim":
				k = dfg.Prim
				if len(node.Args) != 2 {
					return g, fmt.Errorf("snn-ir: %s: node %d: %s takes two operands", name, i, node.Op)
				}
			case "select":
				k = dfg.Select
				if len(node.Args) != 3 {
					return g, fmt.Errorf("snn-ir: %s: node %d: select takes three operands", name, i)
				}
			default:
				return g, fmt.Errorf("snn-ir: %s: unknown node kind %q", name, node.Kind)
			}
			gr.Nodes = append(gr.Nodes, dfg.Node{Kind: k, Op: node.Op, Args: node.Args, Value: node.Value})
		}
		if len(gr.Params) != 1 || f.Result < 0 || f.Result >= len(gr.Nodes) {
			return g, fmt.Errorf("snn-ir: %s: malformed dynamics", name)
		}
		graphs[name] = gr
	}
	for i, nr := range r.Neurons {
		gr := graphs[nr.Dynamics]
		if gr == nil {
			return g, fmt.Errorf("snn-ir: neuron %d: no dynamics %q", i, nr.Dynamics)
		}
		g.Neurons = append(g.Neurons, Neuron{Threshold: nr.Threshold, Dynamics: gr})
	}
	for pre := range n {
		if r.Offsets[pre] > r.Offsets[pre+1] {
			return g, fmt.Errorf("snn-ir: offsets decrease at neuron %d", pre)
		}
		for k := r.Offsets[pre]; k < r.Offsets[pre+1]; k++ {
			if r.Post[k] < 0 || r.Post[k] >= n || r.Delay[k] < 1 {
				return g, fmt.Errorf("snn-ir: synapse %d is malformed", k)
			}
			g.Synapses = append(g.Synapses, Synapse{Pre: pre, Post: r.Post[k], Weight: r.Weight[k], Delay: r.Delay[k]})
		}
	}
	for _, in := range r.Inputs {
		if in.Neuron < 0 || in.Neuron >= n || in.Step < 0 {
			return g, fmt.Errorf("snn-ir: input into neuron %d at step %d is malformed", in.Neuron, in.Step)
		}
		g.Inputs = append(g.Inputs, Stimulus{Neuron: in.Neuron, Weight: in.Current, Time: in.Step})
	}
	return g, nil
}

// Horizon is the number of steps a run covers: past the last input by the
// network's latency bound.
func (g Network) Horizon() int {
	latency, _ := g.Timing()
	h := latency + 2
	for _, in := range g.Inputs {
		h = max(h, in.Time+latency+2)
	}
	return min(h, 1024)
}

// SameSpikes requires two networks to fire identically over g's horizon.
func (g Network) SameSpikes(h Network) error {
	a, err := g.Simulate(g.Horizon())
	if err != nil {
		return err
	}
	b, err := h.Simulate(g.Horizon())
	if err != nil {
		return err
	}
	if len(a) != len(b) {
		return fmt.Errorf("snn: %s: %d neurons against %d", g.Decl, len(a), len(b))
	}
	for i := range a {
		if !slices.Equal(a[i], b[i]) {
			return fmt.Errorf("snn: %s: neuron %d fires at %v, the lowering at %v", g.Decl, i, a[i], b[i])
		}
	}
	return nil
}

// CoreConfig is the neuromorphic-lower artifact: per core its neurons and
// the crossbar of its axons (presynaptic neurons) against its neurons,
// with each entry's weight and delay; inter-core routes; and the inputs.
type CoreConfig struct {
	Decl      string                `json:"decl"`
	Functions map[string]IRFunction `json:"functions"`
	Cores     []CoreProgram         `json:"cores"`
	Inputs    []IRInput             `json:"inputs"`
}

type CoreProgram struct {
	Neurons []int      `json:"neurons"` // global numbers of the core's neurons
	Thresh  []int64    `json:"threshold"`
	Dyn     []string   `json:"dynamics"`
	Axons   []int      `json:"axons"` // presynaptic neurons, one crossbar row each
	Entries []Crossbar `json:"crossbar"`
}

type Crossbar struct {
	Axon   int   `json:"axon"`   // row
	Neuron int   `json:"neuron"` // column: index into Neurons
	Weight int64 `json:"weight"`
	Delay  int   `json:"delay"`
}

// Lower maps the network onto cores ("neuromorphic-lower"): each core
// holds its neurons and a crossbar row per presynaptic axon feeding them;
// pruned (zero-weight) synapses are dropped.
func (g Network) Lower(core []int) (CoreConfig, error) {
	ir, err := g.BuildIR()
	if err != nil {
		return CoreConfig{}, err
	}
	cfg := CoreConfig{Decl: g.Decl, Functions: ir.Functions, Inputs: ir.Inputs}
	cores := 0
	for _, k := range core {
		cores = max(cores, k+1)
	}
	cfg.Cores = make([]CoreProgram, cores)
	local := make([]int, len(g.Neurons))
	for i, n := range g.Neurons {
		c := &cfg.Cores[core[i]]
		local[i] = len(c.Neurons)
		c.Neurons = append(c.Neurons, i)
		c.Thresh = append(c.Thresh, n.Threshold)
		c.Dyn = append(c.Dyn, n.Dynamics.Decl)
	}
	for _, s := range g.Synapses {
		if s.Weight == 0 {
			continue
		}
		c := &cfg.Cores[core[s.Post]]
		row := slices.Index(c.Axons, s.Pre)
		if row < 0 {
			row = len(c.Axons)
			c.Axons = append(c.Axons, s.Pre)
		}
		c.Entries = append(c.Entries, Crossbar{Axon: row, Neuron: local[s.Post], Weight: s.Weight, Delay: s.Delay})
	}
	return cfg, nil
}

// ReadConfig decodes a core configuration and rebuilds the network it
// runs, checking every neuron sits on exactly one core and every crossbar
// entry is in range.
func ReadConfig(data []byte) (Network, error) {
	var cfg CoreConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Network{}, fmt.Errorf("neuromorphic config: %w", err)
	}
	n := 0
	for _, c := range cfg.Cores {
		n += len(c.Neurons)
	}
	ir := IR{Decl: cfg.Decl, Functions: cfg.Functions, Neurons: make([]IRNeuron, n), Offsets: make([]int, n+1), Inputs: cfg.Inputs}
	placed := make([]bool, n)
	type syn struct {
		pre, post, delay int
		w                int64
	}
	var syns []syn
	for k, c := range cfg.Cores {
		if len(c.Thresh) != len(c.Neurons) || len(c.Dyn) != len(c.Neurons) {
			return Network{}, fmt.Errorf("neuromorphic config: core %d is malformed", k)
		}
		for j, id := range c.Neurons {
			if id < 0 || id >= n || placed[id] {
				return Network{}, fmt.Errorf("neuromorphic config: neuron %d is placed twice or out of range", id)
			}
			placed[id] = true
			ir.Neurons[id] = IRNeuron{Threshold: c.Thresh[j], Dynamics: c.Dyn[j]}
		}
		for _, e := range c.Entries {
			if e.Axon < 0 || e.Axon >= len(c.Axons) || e.Neuron < 0 || e.Neuron >= len(c.Neurons) || c.Axons[e.Axon] < 0 || c.Axons[e.Axon] >= n {
				return Network{}, fmt.Errorf("neuromorphic config: core %d has a crossbar entry out of range", k)
			}
			syns = append(syns, syn{pre: c.Axons[e.Axon], post: c.Neurons[e.Neuron], delay: e.Delay, w: e.Weight})
		}
	}
	slices.SortStableFunc(syns, func(a, b syn) int { return a.pre - b.pre })
	for _, s := range syns {
		ir.Offsets[s.pre+1]++
		ir.Post = append(ir.Post, s.post)
		ir.Weight = append(ir.Weight, s.w)
		ir.Delay = append(ir.Delay, s.delay)
	}
	for i := range n {
		ir.Offsets[i+1] += ir.Offsets[i]
	}
	data, err := json.Marshal(ir)
	if err != nil {
		return Network{}, err
	}
	return ReadIR(data)
}
