package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/tee"
	"hilang/internal/pass"
)

func TestTEEPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/enclave.hi")
	arts := runDomainPasses(t, m, "enclave-partition-check", "ifc-boundary-check", "attestation-proof-check", "declassification-verify",
		"tee-attest-lower", "side-channel-tee-check", "tee-unify-lower", "nested-enclave-check")
	if n, _ := arts.get("tee-unify-lower").items[0].get("result").get("lowered").uintValue(); n != 2 {
		t.Fatalf("lowered %d", n)
	}
}

// tee-unify-lower replaces the unified seal and report by SGX's
// operations everywhere, rows included, and the kernel re-admits it.
func TestTEEUnifyLowerRewritesOperations(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/enclave.hi")
	res := runPass(t, &pass.Context{}, "tee-unify-lower", m)
	if err := pass.Check("tee-unify-lower", res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	var ops []string
	for _, tr := range v.Traces {
		for _, ev := range tr.Events {
			ops = append(ops, ev.Label)
		}
	}
	sign := v.Decl("sign")
	for _, want := range []string{"Sgx.egetkey", "Sgx.ereport"} {
		found := false
		for _, o := range ops {
			found = found || o == want
		}
		if !found {
			t.Fatalf("%s not performed: %v", want, ops)
		}
	}
	for _, l := range sign.Effect.Labels {
		if l == "Enclave.seal" || l == "Enclave.report" {
			t.Fatalf("row still names %s: %v", l, sign.Effect)
		}
	}
}

func TestTEEChecksRejectAtSource(t *testing.T) {
	const f = "enclave_reject.hi"
	domainCheckRejects(t, f, "attestation-proof-check", tee.DiagCode, `{ component := "code", digest := 9 }`)
	domainCheckRejects(t, f, "nested-enclave-check", tee.DiagCode, `{ parent := "hw", child := "vm" }`)
	domainCheckRejects(t, f, "enclave-partition-check", tee.DiagCode, "perform file(x)")
	domainCheckRejects(t, f, "ifc-boundary-check", tee.DiagCode, "perform export(k + 1)")
	domainCheckRejects(t, f, "declassification-verify", tee.DiagCode, "perform declassify(k + r)")
	domainCheckRejects(t, f, "side-channel-tee-check", tee.DiagCode, "k > 0")
}
