package toolkit

import (
	"os"
	"testing"

	"hilang/internal/hash"
)

func testdataSource(t *testing.T, name string) Source {
	t.Helper()
	path := "../../testdata/" + name
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return Source{Path: path, Data: data, Hash: hash.Bytes(data)}
}

// The domain tools read the typed testdata programs the passes read:
// accepted programs give their models' metrics, rejected ones a finding
// at the source span.
func TestTypedDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string // a rejected program, with a finding expected
	}{
		{checkFTQC, "qec.hi", "codes", 1, "quantum_dropped.hi"},
		{checkDQC, "dqc.hi", "bellPairs", 3, "dqc_unlinked.hi"},
		{checkNeuro, "snn.hi", "neurons", 2, "reject/snn_weight.hi"},
		{checkAMS, "hybrid.hi", "verified", 1, "reject/hybrid_reject.hi"},
		{checkTEE, "enclave.hi", "attested", 1, "enclave_reject.hi"},
		{checkShader, "shader.hi", "lowered", 1, "shader_reject.hi"},
		{checkProto, "dh.hi", "verified", 1, "protocol_reject.hi"},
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
