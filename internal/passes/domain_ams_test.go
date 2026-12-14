package passes

import (
	"strconv"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ams"
	"hilang/internal/pass"
)

func TestAMSPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/hybrid.hi")
	arts := runDomainPasses(t, m, "hybrid-type-check", "zero-crossing-verify", "ode-refine-check", "clock-domain-verify",
		"ams-semantic-check", "hybrid-codegen", "analog-approx-lower", "reachability-verify")
	// x = e^{t/2}: crosses 5 at t = 2 ln 5 ≈ 3.219.
	c := arts.get("zero-crossing-verify").items[0].get("result").get("crossing_milli").items[0]
	if c.u != 3219 {
		t.Fatalf("crossing %+v", c)
	}
	runDomainPasses(t, coreModuleFrom(t, "../../testdata/ode.hi"), "ams-semantic-check", "hybrid-codegen")
}

// hybrid-codegen adds an RK4 step function the kernel re-admits; run from
// the initial state over the horizon it tracks x(t) = e^{t/2}.
func TestHybridCodegenTransformsCore(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/hybrid.hi")
	res := runPass(t, &pass.Context{}, "hybrid-codegen", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("hybrid-codegen: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	if err := pass.Check("hybrid-codegen", res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
		t.Fatal(err)
	}
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&after)
	step := v.Decl("heater_step")
	if step == nil {
		t.Fatal("no heater_step")
	}
	h, _ := decodeArtifact(t, res.Artifact).items[0].get("result").get("step_milli").uintValue()
	x := int64(ams.Q)
	for range 4000 / h {
		r, ok := evalCall(v, "heater_step", x, int64(h))
		if !ok {
			t.Fatalf("heater_step(%d, %d) does not evaluate", x, h)
		}
		x = r
	}
	// e² ≈ 7.389 within the model's 0.5 % tolerance.
	if got := float64(x) / ams.Q; got < 7.35 || got > 7.43 {
		t.Fatalf("x(4) = %g", got)
	}
}

func evalCall(v *domains.View, fn string, a, b int64) (int64, bool) {
	lit := func(n int64) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10), Type: &core.Term{Kind: core.KCon, Name: "Int"}}
	}
	r, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: fn}, lit(a), lit(b)}})
	return r.Int, ok
}

func TestAMSChecksRejectAtSource(t *testing.T) {
	const f = "reject/hybrid_reject.hi"
	domainCheckRejects(t, f, "hybrid-type-check", ams.DiagCode, "{ src := 0, dst := 2, threshold := 5 }")
	domainCheckRejects(t, f, "zero-crossing-verify", ams.DiagCode, "{ src := 0, dst := 1, threshold := 50 }")
	domainCheckRejects(t, f, "ode-refine-check", ams.DiagCode, "{ lo := 0, hi := 6 }")
	domainCheckRejects(t, f, "clock-domain-verify", ams.DiagCode, "{ src := 0, dst := 1, synchronized := false }")
	domainCheckRejects(t, f, "ams-semantic-check", ams.DiagCode, "0")
	domainCheckRejects(t, f, "reachability-verify", ams.DiagCode, "{ lo := 7, hi := 9 }")
}
