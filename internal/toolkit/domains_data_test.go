package toolkit

import "testing"

// hicodec, hipersistent and hionline read the typed testdata the §30.4,
// §33.4 and §34.3 passes read.
func TestDataDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string
	}{
		{checkCodec, "columns.hi", "codecs", 4, "reject/codec_lossy.hi"},
		{checkPersistent, "columns.hi", "histories", 1, "reject/persist_durable.hi"},
		{checkPersistent, "lifetimes_temporal.hi", "bitemporal", 1, "reject/temporal_overlap.hi"},
		{checkOnline, "datacenter.hi", "ratios", 1, "reject/online_ratio.hi"},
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
