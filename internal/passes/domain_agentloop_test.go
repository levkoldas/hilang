package passes

import (
	"testing"

	"hilang/internal/domains/agentloop"
)

func TestAgentLoopPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/systems13_agent.hi")
	arts := runDomainPasses(t, m, "hirepair", "cegis-loop", "joint-proof-plan", "rule-evolve", "verina-suite")
	repairs := arts.get("hirepair").get("addTask").items
	if len(repairs) != 3 || repairs[0].get("repaired").text != "(x0 + x1)" || !repairs[2].get("verified").b {
		t.Fatalf("repairs %+v", repairs)
	}
	if got := arts.get("cegis-loop").get("absTask").get("program").text; got != "(if 0 < x0 then x0 else (0 - x0))" {
		t.Fatalf("CEGIS synthesized %q", got)
	}
	if n, _ := arts.get("joint-proof-plan").get("sumPlan").get("invariant_states").uintValue(); n == 0 {
		t.Fatal("the plan's invariant holds on no state")
	}
	if got := arts.get("rule-evolve").get("add_monotone").text; got != "a + c ≤ b + c" {
		t.Fatalf("admitted rule %q", got)
	}
	// The Verina task counts as verified on the kernel's certificates of
	// its ensures obligation, not on examples or synthesis.
	suite := arts.get("verina-suite")
	task := suite.get("problems").get("clampLow")
	if n, _ := suite.get("tasks").uintValue(); n != 1 || !task.get("verified").b || len(task.get("obligations").items) == 0 {
		t.Fatalf("verina-suite %+v", suite)
	}
}

func TestAgentLoopRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/agent_plan.hi", "joint-proof-plan", agentloop.DiagCode, "total fn sumPlan : Plan…")
	rejectedAt(t, "../../testdata/reject/agent_rule.hi", "rule-evolve", agentloop.DiagCode, "@[learned(1000)]…")
}
