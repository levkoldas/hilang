package passes

import (
	"testing"

	"hilang/internal/domains/dist"
)

func TestDistributedPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/paxos.hi")
	runDomainPasses(t, m, "fault-model-typecheck", "invariant-synth", "state-machine-safety", "linearizability-proof",
		"vst-transfer", "refinement-map-check", "liveness-proof", "boundary-assumption-check", "distributed-extract")
}

func TestDistributedRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/dist_fault.hi", "fault-model-typecheck", dist.DiagCode, "Cluster 4 2")
	rejectedAt(t, "../../testdata/reject/dist_fault.hi", "state-machine-safety", dist.DiagCode, "Cluster 4 2")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "linearizability-proof", dist.DiagCode, "perform respond(2, 0)")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "refinement-map-check", dist.DiagCode, "perform commit(1, 6)")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "boundary-assumption-check", dist.DiagCode, "perform assumes(AuthLinks)")
}
