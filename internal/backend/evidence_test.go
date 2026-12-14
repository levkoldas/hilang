package backend

import (
	"os"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func TestFactsCarryCanonicalEvidenceSlots(t *testing.T) {
	src, err := os.ReadFile("../../testdata/counter.hi")
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	data, err := core.Decode(md)
	if err != nil {
		t.Fatal(err)
	}
	for i := range data.Decls {
		d := &data.Decls[i]
		if d.Name != "count" {
			continue
		}
		f := factsFor(d, nil)
		if f.OpenRow {
			t.Fatal("counter effect row should be closed")
		}
		if len(f.EvidenceSlots) != 2 || f.EvidenceSlots["counter.get"] != 0 || f.EvidenceSlots["counter.inc"] != 1 {
			t.Fatalf("unexpected canonical evidence slots: %+v", f.EvidenceSlots)
		}
		return
	}
	t.Fatal("count function not found")
}

func TestCanonicalEffectLabelStripsPolymorphicSuffix(t *testing.T) {
	if got := canonicalEffectLabel("Exn<E>"); got != "exn" {
		t.Fatalf("canonical label = %q, want exn", got)
	}
	if got := canonicalEffectLabel("IO(write)"); got != "io" {
		t.Fatalf("canonical label = %q, want io", got)
	}
}
