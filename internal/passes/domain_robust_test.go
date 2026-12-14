package passes

import (
	"testing"

	"hilang/internal/domains/robust"
)

func TestRobustnessPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/robust.hi")
	arts := runDomainPasses(t, m, "nn-abstract-verify", "nn-cegar", "robustness-grade", "nn-cert-emit",
		"shift-metric-typecheck", "shift-risk-cert", "lipschitz-compose", "wasserstein-verify", "hellinger-cert",
		"generative-perturb-verify", "global-robust-verify", "certifier-soundness-check", "shift-grade-report")
	// The ball of radius 100 around (1000, 0) keeps the first input ahead.
	if r, _ := arts.get("robustness-grade").get("certified").get("certified_radius").uintValue(); r != 100 {
		t.Fatalf("certified radius %d", r)
	}
	// Each dense layer has a largest row sum of 2000: 10 → 21 → 43.
	if b, _ := arts.get("global-robust-verify").get("bounded").get("bound").uintValue(); b != 43 {
		t.Fatalf("global bound %d", b)
	}
	if w := arts.get("wasserstein-verify").get("resampled").get("w1").text; w != "50" {
		t.Fatalf("W1 = %s", w)
	}
}

func TestRobustnessChecksReject(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"robust_fragile", "nn-abstract-verify", "total fn fragile …"},
		{"robust_fragile", "nn-cegar", "total fn fragile …"},
		{"robust_metric", "shift-metric-typecheck", "total fn far …"},
		{"robust_risk", "shift-risk-cert", "total fn optimistic …"},
		{"robust_wasserstein", "wasserstein-verify", "total fn moved …"},
		{"robust_hellinger", "hellinger-cert", "total fn reweighted …"},
		{"robust_global", "global-robust-verify", "total fn tight …"},
		{"robust_perturb", "generative-perturb-verify", "total fn swept …"},
		{"robust_overflow", "certifier-soundness-check", "total fn certified …"},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, robust.DiagCode, c.at)
	}
}
