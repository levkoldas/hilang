package toolkit

import (
	"testing"
)

// The synthesis, component, circuit and lineage tools run the domain
// packages: accepted programs give the models' metrics, rejected ones a
// finding at the source span.
func TestHardwareDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string // a rejected program, with a finding expected
	}{
		{checkHLS, "hls_clamp.hi", "cycles", 3, "reject/hls_div.hi"},
		{checkHLS, "fir.hi", "cycles", 7, "reject/hls_budget.hi"},
		{checkCGRA, "cgra.hi", "kernels", 1, "reject/cgra_nomem.hi"},
		{checkLineage, "datacenter.hi", "programs", 1, "reject/prov_forged.hi"},
		{checkComponent, "language.hi", "components", 1, ""},
		{checkZK, "zkfn.hi", "circuits", 1, ""},
	} {
		r, code := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.file)}})
		if code != 0 || r.Metrics[tc.metric] != tc.want {
			t.Fatalf("%s: exit %d, %s = %d (want %d), metrics %v, findings %v", tc.file, code, tc.metric, r.Metrics[tc.metric], tc.want, r.Metrics, r.Findings)
		}
		if tc.reject == "" {
			continue
		}
		bad, _ := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.reject)}})
		if len(bad.Findings) == 0 || bad.Findings[0].Span.Line == 0 {
			t.Fatalf("%s: findings %v", tc.reject, bad.Findings)
		}
	}
}
