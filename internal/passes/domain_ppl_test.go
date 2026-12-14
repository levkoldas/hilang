package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/ppl"
	"hilang/internal/pass"
)

func TestProbabilisticPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/sprinkler.hi")
	arts := runDomainPasses(t, m, "measure-kernel-typecheck", "commutative-verify", "bayesian-sep-verify", "adev-lower",
		"variable-elim-compile", "incremental-density", "lazy-kc-lower", "gradinf-transform", "inference-refinement-check", "coredppl-soundness")
	// P(rain | wet) = 0.2·(0.01·0.99 + 0.99·0.9) / (that + 0.8·0.4·0.8) = 0.18018/0.43618.
	if p := arts.get("inference-refinement-check").get("wetgrass").get("1").text; p != "9009/21809" {
		t.Fatalf("P(rain|wet) = %s", p)
	}
	// Two flips of a θ-coin, at least one head: Z = 1 − (1 − p)², so
	// E[a | Z] has the circuit p (unnormalised: P(a = 1) = p).
	kc := arts.get("lazy-kc-lower").items[0]
	if kc.get("model").text != "coins" || kc.get("leaf").text != "always" {
		t.Fatalf("lazy-kc-lower compiled %+v", kc.fields)
	}
	if c := kc.get("coefficients").items; len(c) != 3 || c[0].text != "0" || c[1].text != "2" || c[2].text != "-1" {
		t.Fatalf("evidence polynomial %+v", c)
	}
	// d/dθ E[a] = d/dθ (θ/1000) = 1/1000.
	if s := arts.get("adev-lower").items[0].get("slope").items; len(s) != 1 || s[0].text != "1/1000" {
		t.Fatalf("derivative %+v", s)
	}
	if v := arts.get("variable-elim-compile").items[0]; v.get("method").text != "variable elimination" {
		t.Fatalf("variable-elim-compile %+v", v.fields)
	}
}

// The lowerings replace their inference sites by calls of generated code
// the kernel re-admits.
func TestProbabilisticLoweringsRewriteSites(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/sprinkler.hi")
	for _, name := range []string{"variable-elim-compile", "lazy-kc-lower", "adev-lower"} {
		res := runPass(t, &pass.Context{}, name, m)
		if res.Status != pass.Transformed {
			t.Fatalf("%s: %s (%s)", name, res.Status, res.Reason)
		}
		m = res.Module
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	handlers := map[string]int{}
	for _, d := range md.Decls {
		if d.Name == "main" {
			walkTerm(d.Body, func(t *core.Term) {
				if t.Kind == core.KHandle {
					h := t.Args[1]
					if h.Kind == core.KApp {
						h = h.Args[0]
					}
					handlers[h.Name]++
				}
			})
		}
	}
	if handlers[ppl.Lib+"enumerate"] != 0 || handlers[ppl.Lib+"derivative"] != 0 || handlers[ppl.Lib+"importance"] != 1 {
		t.Fatalf("handlers left in main: %v", handlers)
	}
}

func TestProbabilisticChecksReject(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/ppl_measure.hi", "measure-kernel-typecheck", ppl.DiagCode, "sample (if x = 2 then Bernoulli 1200 else Bernoulli 500)")
	rejectedAt(t, "../../testdata/reject/ppl_commute.hi", "commutative-verify", ppl.DiagCode, "fn noisy …")
	rejectedAt(t, "../../testdata/reject/ppl_dependent.hi", "bayesian-sep-verify", ppl.DiagCode, "@[independent(rain, wet)]…")
	rejectedAt(t, "../../testdata/reject/ppl_posterior.hi", "inference-refinement-check", ppl.DiagCode, "@[posterior(1, 900, 1000)]…")
	rejectedAt(t, "../../testdata/reject/ppl_handler.hi", "coredppl-soundness", ppl.DiagCode, "handler multishot uniformly …")
	rejectedAt(t, "../../testdata/reject/ppl_posterior_numeric.hi", "inference-refinement-check", ppl.DiagCode, "@[posterior(1, 200, 400)]…")
}

// A model returning a structure (std::fair's Decision) is a model like
// any other: its outcomes are compared structurally, enumeration and
// variable elimination agree on them, and the fairness passes read the
// same model.
func TestProbabilisticPassesOnStructuredResults(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/fair.hi")
	arts := runDomainPasses(t, m, "measure-kernel-typecheck", "commutative-verify", "bayesian-sep-verify",
		"incremental-density", "inference-refinement-check", "coredppl-soundness", "distribution-fair-verify")
	// g = 0 (3/5), skill ≥ 1 (4/10 + 4/10) and outcome = 1 (4/5): score ≥ 2
	// approves, so P(Decision.mk 0 1 1) = 3/5 · 4/5 · 4/5 = 48/125.
	if p := arts.get("inference-refinement-check").get("applicants").get("(std::fair::Decision.mk 0 1 1)").text; p != "48/125" {
		t.Fatalf("P(Decision.mk 0 1 1) = %q", p)
	}
	if n := arts.get("commutative-verify").get("applicants").get("variables").u; n != 4 {
		t.Fatalf("factor graph of applicants: %d variables, want its 3 draws and the result", n)
	}
}
