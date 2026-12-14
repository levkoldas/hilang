package passes

import (
	"testing"

	"hilang/internal/domains/debuginfo"
	"hilang/internal/domains/qual"
	"hilang/internal/domains/tier"
)

func TestTierQualificationDebugPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/qualified.hi")
	arts := runDomainPasses(t, m, "tier-place", "tier-migrate", "tier-grade", "tier-budget-check", "tool-error-analysis",
		"validation-suite-gen", "qualification-evidence", "cert-check", "debug-refine", "debug-verify", "ghost-state-emit",
		"optimized-debug-check")
	if s, _ := arts.get("optimized-debug-check").items[0].get("result").get("score_permille").uintValue(); s != 666 {
		t.Fatalf("stepping score %d‰, want 666 (line 3 erased)", s)
	}
	gh := arts.get("ghost-state-emit").items[0].get("result").items
	if len(gh) != 1 || gh[0].get("evaluateName").text != "triangular(i, sum)" {
		t.Fatalf("ghosts %+v", gh)
	}
	if tcl, _ := arts.get("tool-error-analysis").items[0].get("result").get("folder").uintValue(); tcl != 2 {
		t.Fatalf("folder TCL %d", tcl)
	}
}

func TestTierQualificationDebugRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/tier_budget.hi", "tier-budget-check", tier.DiagCode, `perform tier("dram", 100, 64, 10)`)
	rejectedAt(t, "../../testdata/reject/cert_failed.hi", "cert-check", qual.DiagCode, `perform component("folder", 2, 2)`)
	rejectedAt(t, "../../testdata/reject/debug_lost.hi", "debug-verify", debuginfo.DiagCode, `perform final("i1")`)
}
