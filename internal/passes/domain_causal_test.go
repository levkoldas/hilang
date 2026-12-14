package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/causal"
	"hilang/internal/pass"
)

func TestCausalPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/causal.hi")
	arts := runDomainPasses(t, m, "scm-typecheck", "causal-do-transform", "counterfactual-check")
	// The gene confounds: adjust for its noise, not the private us.
	if z := arts.get("scm-typecheck").get("smoking").get("adjust_for").items; len(z) != 1 || z[0].text != "ug" {
		t.Fatalf("adjustment set %+v", z)
	}
	// P(cancer | do(smoke = 1)) = 1 − 0.7·0.8.
	do := arts.get("causal-do-transform").items
	if len(do) != 2 || do[0].get("value").text != "11/25" {
		t.Fatalf("interventions %+v", do)
	}
	// Smoker with cancer: had they not smoked, cancer iff uc.
	// P(uc | evidence) = (0.3·0.7·0.2 + 0.7·0.2·0.2) / (0.3·0.7 + 0.7·0.2·0.2).
	if p := arts.get("counterfactual-check").get("smokingSeen").get("smoke=0→1").text; p != "5/17" {
		t.Fatalf("counterfactual %s", p)
	}
	res := runPass(t, &pass.Context{}, "causal-do-transform", m)
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Name == "main" {
			walkTerm(d.Body, func(u *core.Term) {
				if u.Kind == core.KHandle {
					t.Fatal("an interventional query is left in main")
				}
			})
		}
	}
}

func TestCausalChecksReject(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/causal_noise.hi", "scm-typecheck", causal.DiagCode, "sample (if ug = 1 then Bernoulli 900 else Bernoulli 100)")
	rejectedAt(t, "../../testdata/reject/causal_counterfactual.hi", "counterfactual-check", causal.DiagCode, "@[counterfactual(0, 1, 0, 100)]…")
}
