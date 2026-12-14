package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/agent"
	"hilang/internal/pass"
)

func TestAgentPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/agent.hi")
	arts := runDomainPasses(t, m, "tool-cap-check", "action-hole-typecheck", "flow-separation-check", "target-admission-verify",
		"tool-boundary-mediate", "delegation-scope-check", "atomic-action-verify", "injection-benchmark-run", "capability-governance")
	// Only the tip is paid without the user's confirmation.
	if n, _ := arts.get("tool-boundary-mediate").get("guarded").uintValue(); n != 1 {
		t.Fatalf("guarded calls %d", n)
	}
}

// tool-boundary-mediate wraps the unconfirmed payment in a confirmation:
// after the rewrite every call of a Confirm tool is under one.
func TestToolBoundaryMediationGuardsCalls(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/agent.hi")
	res := runPass(t, &pass.Context{}, "tool-boundary-mediate", m)
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	a, err := agent.Extract(domains.Load(&after).Select("Agent"))
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range a.Mediate() {
		if d.Verdict == "guard" {
			t.Fatalf("%s still calls %s unconfirmed", d.Session, d.Tool)
		}
	}
}

func TestAgentRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"agent_cap", "tool-cap-check", `perform call("pay", q)`},
		{"agent_injection", "flow-separation-check", `perform call("pay", "attacker")`},
		{"agent_target", "target-admission-verify", `perform call("pay", page)`},
		{"agent_hole", "action-hole-typecheck", `perform execute(Send to msg)`},
		{"agent_delegate", "delegation-scope-check", `helper q`},
		{"agent_atomic", "atomic-action-verify", `perform abort("transfer")`},
		{"agent_skill", "capability-governance", `@[skill]…`},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, agent.DiagCode, c.at)
	}
}
