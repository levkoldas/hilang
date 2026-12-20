package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Admission searches nothing: what its checks ask must be settled by a
// certificate the module records, and a recursive function must record
// its measure. Without them the module is rejected; certification records
// them and the same module is admitted.
func TestAdmissionRequiresRecordedCertificates(t *testing.T) {
	src := `module t::cert where
  total fn clamp (x : Int) : Int = if x ≥ 0 then x else 0
  theorem clamped (x : Int) (h : {p : Prop | x ≥ 5}) : clamp x = x := by { simp clamp }
  total fn count (n : Int) : Int = if n ≤ 0 then 0 else 1 + count (n - 1)
`
	m, err := elaborateAndCheck(src)
	if err != nil {
		t.Fatalf("%v\n%s", err, src)
	}
	md, err := DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	admit := func(md ModuleData) error {
		data := Encode(md)
		return Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)})
	}

	undecided := md
	undecided.Obligations = nil
	for _, o := range md.Obligations {
		if o.Kind != "decision" {
			undecided.Obligations = append(undecided.Obligations, o)
		}
	}
	if len(undecided.Obligations) == len(md.Obligations) {
		t.Fatal("certification recorded no decision")
	}
	if err := admit(undecided); err == nil || !strings.Contains(err.Error(), "clamped") {
		t.Fatalf("a theorem whose decisions the module does not record was admitted: %v", err)
	}

	unmeasured := md
	unmeasured.Decls = append([]Decl(nil), md.Decls...)
	count := declNamed(unmeasured, "count")
	if count.Metric == nil {
		t.Fatal("elaboration recorded no measure for count")
	}
	count.Metric = nil
	if err := admit(unmeasured); err == nil || !strings.Contains(err.Error(), "records no measure") {
		t.Fatalf("a recursive function without a recorded measure was admitted: %v", err)
	}

	for _, md := range []ModuleData{undecided, unmeasured} {
		certified, err := CertifyAdmission(md)
		if err != nil {
			t.Fatal(err)
		}
		if err := admit(certified); err != nil {
			t.Fatalf("the certified module is rejected: %v", err)
		}
	}
}
