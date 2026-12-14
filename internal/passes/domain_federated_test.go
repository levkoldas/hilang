package passes

import (
	"testing"

	"hilang/internal/domains/federated"
)

func TestFederatedPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/federated.hi")
	arts := runDomainPasses(t, m, "federated-round-check", "shared-state-factor-check", "aggregation-mergeability", "secagg-lower",
		"ddp-account", "byzantine-filter-verify", "verifiable-agg-check", "dropout-robust-check")
	if n, _ := arts.get("federated-round-check").get("training").get("rounds").uintValue(); n != 2 {
		t.Fatalf("rounds %d", n)
	}
	// The sum state's monoid laws are kernel-proved in std::federated.
	if arts.get("aggregation-mergeability").get(federated.Lib+"sumMergeable").get("commutativity") == nil {
		t.Fatalf("mergeability %+v", arts.get("aggregation-mergeability").fields)
	}
	// Two Gaussian rounds at σ = 1.1 spend about ε = 7 at δ = 10⁻⁵.
	if e, _ := arts.get("ddp-account").get("training").get("epsilon_milli").uintValue(); e < 6000 || e > 8000 {
		t.Fatalf("ε = %d‰", e)
	}
	if f := arts.get("secagg-lower").items[0].get("function").text; f != "training_mask" {
		t.Fatalf("secagg-lower generated %q", f)
	}
}

func TestFederatedChecksReject(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"fed_order", "federated-round-check", "perform train(r)"},
		{"fed_factor", "shared-state-factor-check", "perform broadcast(r)"},
		{"fed_median", "aggregation-mergeability", "perform aggregate(r)"},
		{"fed_budget", "ddp-account", "perform account(Budget.mk 1000 10)"},
		{"fed_krum", "byzantine-filter-verify", "perform aggregate(r)"},
		{"fed_masked", "verifiable-agg-check", "perform aggregate(r)"},
		{"fed_dropout", "dropout-robust-check", "perform aggregate(r)"},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, federated.DiagCode, c.at)
	}
}
