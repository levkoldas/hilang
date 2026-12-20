package passes

import (
	"strings"
	"testing"

	"hilang/internal/domains/dist"
	"hilang/internal/pass"
)

func TestDistributedPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/paxos.hi")
	arts := runDomainPasses(t, m, "fault-model-typecheck", "invariant-synth", "state-machine-safety", "linearizability-proof",
		"vst-transfer", "refinement-map-check", "liveness-proof", "boundary-assumption-check", "distributed-extract")
	safety := arts.get("state-machine-safety").items[0].get("result")
	states, _ := safety.get("states").uintValue()
	// 3 votes in {0,1,2} and 3 decisions, with up to one crashed replica:
	// the explored system is the module's own protocol, not a template.
	if states < 50 {
		t.Fatalf("state-machine-safety explored %d states", states)
	}
	vst := arts.get("vst-transfer").items[0].get("result")
	ideal, _ := vst.get("ideal_states").uintValue()
	realistic, _ := vst.get("realistic_states").uintValue()
	if ideal != states || realistic < ideal {
		t.Fatalf("vst-transfer: %d ideal, %d realistic states; safety explored %d", ideal, realistic, states)
	}
	inv := arts.get("invariant-synth").items[0].get("result")
	if got := inv.get("invariants"); got == nil || len(got.items) != 1 || got.items[0].text != "decidedChosen" {
		t.Fatalf("invariant-synth survivors %+v", got)
	}
	if d := inv.get("dropped").get("allVoted"); d == nil || !strings.HasPrefix(d.text, "(V 0 0 0 0 0 0)") {
		t.Fatalf("allVoted dropped with %+v, want the initial state", d)
	}
	if d, _ := arts.get("liveness-proof").items[0].get("result").get("decided_states").uintValue(); d == 0 {
		t.Fatal("liveness-proof found no decided state")
	}
	x := arts.get("distributed-extract").items[0].get("result")
	var decls []string
	for _, d := range x.get("decls").items {
		decls = append(decls, d.text)
	}
	// The replica code is the step, actor and decision functions and what
	// they use, not the lossy network or the candidates.
	if got := strings.Join(decls, ","); got != "Votes,one,count,chosen,vote,decide,step,actor,decision" {
		t.Fatalf("extracted %s", got)
	}
	if len(x.get("system").text) != 64 {
		t.Fatalf("extraction is not bound to a transition system digest: %+v", x.get("system"))
	}
}

func TestDistributedRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/dist_fault.hi", "fault-model-typecheck", dist.DiagCode, "Cluster 4 2")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "linearizability-proof", dist.DiagCode, "perform respond(2, 0)")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "refinement-map-check", dist.DiagCode, "perform commit(1, 6)")
	rejectedAt(t, "../../testdata/reject/dist_history.hi", "boundary-assumption-check", dist.DiagCode, "perform assumes(AuthLinks)")
	for _, c := range []struct{ path, pass, want string }{
		// Replicas decide their own votes: 0 votes 1 and decides, 1 votes 2 and decides.
		{"../../testdata/reject/consensus_unsafe.hi", "state-machine-safety", "decide 1 and 2"},
		// Split votes with the third replica crashed never reach a quorum.
		{"../../testdata/reject/consensus_stuck.hi", "liveness-proof", "can never all decide"},
		// The corrupted replica's equivocation lets two quorums form.
		{"../../testdata/reject/consensus_byzantine.hi", "state-machine-safety", "corrupt replica"},
		// A network that loses votes of a quorum: safe on the idealized
		// network, the guarantee does not lift.
		{"../../testdata/reject/consensus_lossy.hi", "vst-transfer", "network fault"},
	} {
		rejectedAt(t, c.path, c.pass, dist.DiagCode, "perform machine(…")
		if err := passError(t, c.path, c.pass); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%s on %s: %v, want %q", c.pass, c.path, err, c.want)
		}
	}
}

// passError runs the pass name on the module at path and returns its error.
func passError(t *testing.T, path, name string) error {
	t.Helper()
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, ok := r.Get(name)
	if !ok {
		t.Fatalf("%s is not registered", name)
	}
	_, err = pass.Execute(&pass.Context{}, p, coreModuleFrom(t, path))
	return err
}
