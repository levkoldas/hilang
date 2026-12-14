package passes

import (
	"testing"

	"hilang/internal/domains/fair"
)

func TestFairnessPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/fair.hi")
	arts := runDomainPasses(t, m, "fairness-contract-check", "relational-prob-post", "distribution-fair-verify", "graphical-fair-check",
		"fairness-monitor-gen", "sufficient-condition-synth", "unfairness-explain-gen", "fair-pipeline-check", "fairness-grade-report")
	// P(ŷ = 1 | g = 0) = 0.4·0.8 + 0.4 = 0.72, P(ŷ = 1 | g = 1) = 0.3·0.8 + 0.4 = 0.64.
	if g := arts.get("distribution-fair-verify").get("applicants").get("parity_gap").text; g != "2/25" {
		t.Fatalf("parity gap %s", g)
	}
	if n := arts.get("fairness-monitor-gen").items[0].get("monitor").text; n != "applicants_alarm" {
		t.Fatalf("monitor %s", n)
	}
}

func TestFairnessChecksReject(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"fair_contract", "fairness-contract-check", "@[parity(100)]…"},
		{"fair_gap", "distribution-fair-verify", "@[parity(50)]…"},
		{"fair_proxy", "graphical-fair-check", "sample (if g = 1 then Categorical (w3 3 3 4) else Categorical (w3 2 4 4))"},
		{"fair_audit", "relational-prob-post", "total fn audit …"},
		{"fair_pipeline", "fair-pipeline-check", "total fn pipeline …"},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, fair.DiagCode, c.at)
	}
}
