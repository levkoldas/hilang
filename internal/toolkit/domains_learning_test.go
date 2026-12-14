package toolkit

import "testing"

// The probabilistic and learning tools certify the typed testdata
// programs the passes read and report a rejected claim at its span.
func TestLearningDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string
	}{
		{checkProb, "sprinkler.hi", "sites", 5, "reject/ppl_posterior.hi"},
		{checkProb, "causal.hi", "scms", 2, "reject/causal_counterfactual.hi"},
		{checkFair, "fair.hi", "populations", 1, "reject/fair_gap.hi"},
		{checkShift, "robust.hi", "certified", 2, "reject/robust_wasserstein.hi"},
		{checkNet, "robust.hi", "certified", 3, "reject/robust_fragile.hi"},
		{checkFed, "federated.hi", "rounds", 2, "reject/fed_krum.hi"},
		{checkQuant, "quantized.hi", "controllers", 1, "reject/quant_overflow.hi"},
		{checkParallel, "quantized.hi", "stages", 3, "reject/parallel_bubble.hi"},
	} {
		r, code := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.file)}})
		if code != 0 || r.Metrics[tc.metric] != tc.want {
			t.Fatalf("%s: exit %d, %s = %d (want %d), findings %v", tc.file, code, tc.metric, r.Metrics[tc.metric], tc.want, r.Findings)
		}
		bad, _ := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.reject)}})
		if len(bad.Findings) == 0 || bad.Findings[0].Span.Line == 0 {
			t.Fatalf("%s: findings %v", tc.reject, bad.Findings)
		}
	}
}
