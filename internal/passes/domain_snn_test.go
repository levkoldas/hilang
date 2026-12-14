package passes

import (
	"testing"

	"hilang/internal/domains/snn"
)

func TestSNNPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/snn.hi")
	arts := runDomainPasses(t, m, "snn-topology-typecheck", "neuron-dynamics-typecheck", "snn-ir-build",
		"core-map", "crossbar-fit", "spike-route", "maxplus-timing", "neuromorphic-lower")
	// The IR keeps the synapse 0→1 in compressed sparse rows.
	ir := arts.get("snn-ir-build").items[0]
	if off := ir.get("offsets"); len(off.items) != 3 || off.items[1].u != 1 || off.items[2].u != 1 {
		t.Fatalf("offsets %+v", off)
	}
	if lat, _ := arts.get("maxplus-timing").items[0].get("result").get("latency").uintValue(); lat != 1 {
		t.Fatalf("latency %d", lat)
	}
}

func TestSNNChecksRejectAtSource(t *testing.T) {
	domainCheckRejects(t, "reject/snn_weight.hi", "snn-topology-typecheck", snn.DiagCode, "{ pre := 0, post := 1, weight := 200, delay := 1 }")
	domainCheckRejects(t, "reject/snn_dynamics.hi", "neuron-dynamics-typecheck", snn.DiagCode, "{ threshold := 4, dynamics := charge }")
	domainCheckRejects(t, "reject/snn_crossbar.hi", "crossbar-fit", snn.DiagCode, "{ neurons := Cons n (Cons n…")
}
