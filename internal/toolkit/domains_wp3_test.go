package toolkit

import "testing"

// hipim reports the split pim-place computes for kernels.hi's program,
// and hicert carries qualified.hi's qualification evidence and tier
// placement in its bundle.
func TestPIMAndCertReadTypedPrograms(t *testing.T) {
	r, code := checkPIM(domainInput{Sources: []Source{testdataSource(t, "kernels.hi")}})
	if code != ExitOK || r.Metrics["programs"] != 1 || r.Metrics["kernels"] == 0 || len(r.Evidence) != 1 {
		t.Fatalf("hipim: %d %+v", code, r)
	}
	in := domainInput{Sources: []Source{testdataSource(t, "qualified.hi")}}
	report := domainReport{Metrics: map[string]int{"failed": 0}}
	q := certQualification(in, &report)
	if report.Metrics["failed"] != 0 || len(q) != 2 {
		t.Fatalf("hicert qualification %+v, findings %+v", q, report.Findings)
	}
	if q[0]["head"] == "" || q[1]["placement"] == nil {
		t.Fatalf("hicert qualification %+v", q)
	}
}
