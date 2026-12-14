package snn

import (
	"encoding/json"
	"testing"

	"hilang/internal/domains/dfg"
)

// identity is the dynamics without leak.
var identity = &dfg.Graph{Decl: "keep", Params: []int{0}, Nodes: []dfg.Node{{Kind: dfg.Param, Name: "v"}}}

func ring() Network {
	g := Network{Decl: "ring", Neurons: make([]Neuron, 3), Inputs: []Stimulus{{Neuron: 0, Weight: 5}}, Synapses: []Synapse{
		{Pre: 0, Post: 1, Weight: 3, Delay: 2}, {Pre: 1, Post: 2, Weight: 3, Delay: 3}, {Pre: 2, Post: 0, Weight: 3, Delay: 1}, // cycle of total delay 6 over 3 edges
	}}
	for i := range g.Neurons {
		g.Neurons[i] = Neuron{Threshold: 2, Dynamics: identity}
	}
	return g
}

func TestTimingAndMapping(t *testing.T) {
	g := ring()
	_, mean := g.Timing()
	if mean != 2 {
		t.Fatalf("cycle mean %v, want 2", mean)
	}
	core, loads, err := g.MapCores(Core{Neurons: 2, Synapses: 2, Axons: 2})
	if err != nil || len(loads) != 2 || core[0] != core[1] {
		t.Fatalf("core %v loads %v err %v", core, loads, err)
	}
	spikes, err := g.Simulate(8)
	if err != nil || len(spikes[0]) < 2 || spikes[1][0] != 2 {
		t.Fatalf("spikes %v %v", spikes, err)
	}
}

// The IR and the core configuration describe the network they were
// built from: read back, they fire identically; a corrupted IR is
// rejected.
func TestIRAndCoreConfigRoundTrip(t *testing.T) {
	g := ring()
	ir, err := g.BuildIR()
	if err != nil {
		t.Fatal(err)
	}
	data, _ := json.Marshal(ir)
	back, err := ReadIR(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.SameSpikes(back); err != nil {
		t.Fatal(err)
	}
	core, _, err := g.MapCores(Core{Neurons: 2, Synapses: 2, Axons: 2})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := g.Lower(core)
	if err != nil {
		t.Fatal(err)
	}
	data, _ = json.Marshal(cfg)
	mapped, err := ReadConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.SameSpikes(mapped); err != nil {
		t.Fatal(err)
	}
	ir.Offsets[1] = 3
	data, _ = json.Marshal(ir)
	if _, err := ReadIR(data); err == nil {
		t.Fatal("inconsistent offsets accepted")
	}
}

// A dynamics that grows the potential is rejected on the potential where
// it fails to decay.
func TestDynamicsMustDecay(t *testing.T) {
	grow := &dfg.Graph{Decl: "grow", Params: []int{0}, Result: 2, Nodes: []dfg.Node{
		{Kind: dfg.Param, Name: "v"}, {Kind: dfg.Const, Value: 1}, {Kind: dfg.Prim, Op: "+", Args: []int{0, 1}},
	}}
	g := ring()
	g.Neurons[1].Dynamics = grow
	if err := g.CheckDynamics(); err == nil {
		t.Fatal("growing dynamics accepted")
	}
	if err := ring().CheckDynamics(); err != nil {
		t.Fatal(err)
	}
}
