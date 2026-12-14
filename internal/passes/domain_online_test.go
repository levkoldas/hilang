package passes

import "testing"

func TestOnlineStorageProvenancePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/datacenter.hi")
	arts := runDomainPasses(t, m, "competitive-type-check", "lookahead-grade", "env-assumption-check", "potential-dual-synth",
		"prob-competitive-check", "lower-bound-check", "code-param-check", "stripe-typestate-check", "repair-plan-verify",
		"durability-effect-check", "code-select", "fault-inject-verify", "provenance-type-check", "forgery-prevent",
		"semiring-law-check", "query-rewrite-verify", "trace-provenance-lower", "lineage-query-plan", "provenance-store-opt")
	if n, _ := arts.get("repair-plan-verify").items[0].get("result").get("0").get("helpers").uintValue(); n != 3 {
		t.Fatalf("local repair of shard 0 uses %d helpers", n)
	}
	if arts.get("code-select").get("archive").get("code").text == "" {
		t.Fatalf("code-select %+v", arts.get("code-select"))
	}
	if arts.get("semiring-law-check").get("std::provenance::countDerivations").get("distributivity") == nil {
		t.Fatalf("semiring laws %+v", arts.get("semiring-law-check").fields)
	}
	if fns := arts.get("trace-provenance-lower").get("audit").items; len(fns) != 4 {
		t.Fatalf("lineage functions %+v", fns)
	}
}

func TestOnlineStorageProvenanceRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/storage_repair.hi", "repair-plan-verify", "domain-storage", "perform repair({ lostShard := 0, helpers := Cons 1 (Cons 2 Nil) })")
	rejectedAt(t, "../../testdata/reject/storage_stripe.hi", "stripe-typestate-check", "domain-storage", `perform stripe("s0", CommitStripe)`)
	rejectedAt(t, "../../testdata/reject/prov_forged.hi", "forgery-prevent", "domain-prov", "Issued 7")
	rejectedAt(t, "../../testdata/reject/prov_unlawful.hi", "semiring-law-check", "domain-prov", "instance maxDerivations…")
	rejectedAt(t, "../../testdata/reject/online_ratio.hi", "competitive-type-check", "domain-online", "perform pager({…")
}
