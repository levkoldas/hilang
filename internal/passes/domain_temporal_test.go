package passes

import "testing"

func TestTemporalPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/lifetimes_temporal.hi"), "temporal-key-check", "bitemporal-nonoverlap",
		"temporal-query-type", "snapshot-equiv")
	qs := arts.get("temporal-query-type").items
	types := map[string]string{}
	for _, q := range qs {
		types[q.get("query").text] = q.get("type").text
	}
	if types["asOf"] != "std::bitemporal::Valid" || types["validAt"] != "std::bitemporal::Tx" || types["bitemporalAt"] != "std::option::Option" {
		t.Fatalf("query types %v", types)
	}
	if n, _ := arts.get("snapshot-equiv").items[0].get("result").get("probes").uintValue(); n == 0 {
		t.Fatal("no erasure probes")
	}
}

func TestTemporalRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/temporal_overlap.hi", "bitemporal-nonoverlap", "domain-temporal",
		"{ key := 1, value := 120, validFrom := 5, validTo := 20, recordedAt := 2 }")
	rejectedAt(t, "../../testdata/reject/temporal_rewrite.hi", "temporal-key-check", "domain-temporal",
		"{ key := 1, value := 120, validFrom := 1, validTo := 10, recordedAt := 7 }")
	rejectedAt(t, "../../testdata/reject/temporal_forged.hi", "temporal-query-type", "domain-temporal", "ValidHistory (asPeriods rs)")
}
