package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/pass"
)

func TestNormsAndEdgePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/institution.hi")
	arts := runDomainPasses(t, m, "deontic-consistency", "role-mission-check", "obligation-liveness", "norm-conflict-check", "sanction-lower",
		"topology-typecheck", "qos-solve", "edge-place", "failover-plan", "shadow-replica-check", "energy-place", "placement-verify")
	// bob never signs the chart: his obligation ends in the sanction.
	if v := arts.get("obligation-liveness").items[0].get("result").get("bob:sign-chart").text; v != "sanctioned: suspend" {
		t.Fatalf("bob's obligation %q", v)
	}
	if n := arts.get("failover-plan").items[0].get("result").get("standby").get("detect").text; n != "dc" {
		t.Fatalf("standby of detect %q", n)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	for emit, want := range map[string]string{
		"edge-placement":   "detect gw Fog",
		"energy-placement": "archive dc",
		"failover-plan":    "detect gw standby dc within 5000 us",
	} {
		out, err := EmitDomain(emit, v)
		if err != nil {
			t.Fatalf("--emit %s: %v", emit, err)
		}
		if !strings.Contains(string(out), want) {
			t.Fatalf("--emit %s: no %q in\n%s", emit, want, out)
		}
	}
}

// sanction-lower's generated functions decide penalties and deadlines.
func TestSanctionCode(t *testing.T) {
	res := runPass(t, &pass.Context{}, "sanction-lower", coreModuleFrom(t, "../../testdata/institution.hi"))
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&after)
	str := func(s string) *core.Term { return &core.Term{Kind: core.KLit, Name: "string", Text: s} }
	got, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: "hospital_penalty"}, str("doctor"), str("sign-chart")}})
	if !ok || got.Str != "suspend" {
		t.Fatalf("hospital_penalty doctor sign-chart = %v (%v)", got, ok)
	}
	late, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: "hospital_onTime"}, str("sign-chart"),
		{Kind: core.KLit, Name: "int", Text: "11"}}})
	if !ok || late.Bool {
		t.Fatalf("hospital_onTime sign-chart 11 = %v (%v)", late, ok)
	}
}

func TestNormsAndEdgeRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"norms_inconsistent", "deontic-consistency", "domain-norms", `{ role := "doctor", action := "read-record", modality := MustNot }`},
		{"norms_unstaffed", "role-mission-check", "domain-norms", `{ name := "audit", role := "auditor" }`},
		{"norms_unfulfilled", "obligation-liveness", "domain-norms", `{ role := "doctor", action := "sign-chart", modality := Must 10 }`},
		{"norms_conflict", "norm-conflict-check", "domain-norms", `{ role := "auditor", action := "read-record", modality := MustNot }`},
		{"edge_disconnected", "topology-typecheck", "domain-edge", `{ name := "dc"…`},
		{"edge_replica", "shadow-replica-check", "domain-edge", `Commit "detect" 2`},
		{"edge_deadline", "placement-verify", "domain-edge", `total fn camera…`},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, c.code, c.at)
	}
}
