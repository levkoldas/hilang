package passes

import (
	"bytes"
	"encoding/json"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/attest"
	"hilang/internal/pass"
)

// anf-convert re-admits the A-normal form through the kernel, so it must
// keep what the kernel's checks read: the decreasing argument of a
// recursive call stays in place (regression: effects_state.hi and
// effects_nontail.hi failed "termination not proved" on `sum anf%3 n`).
func TestANFKeepsKernelChecksIntact(t *testing.T) {
	for _, f := range []string{"effects_state.hi", "effects_nontail.hi"} {
		res := runPass(t, &pass.Context{}, "anf-convert", coreModuleFrom(t, "../../testdata/"+f))
		if res.Status != pass.Domain && res.Status != pass.Declined {
			t.Fatalf("%s: anf-convert %s (%s)", f, res.Status, res.Reason)
		}
	}
}

// The typed-lowering passes certify the compiler's own lowering:
// pipeline.hi's three closures (compose's and adder's lambdas, and twice
// passed as a value) become constructors of one apply function, the
// entry runs through the lowered chain like its CORE, and mix gets two
// variants with kernel-proved equivalence theorems. effects_nontail.hi's
// non-tail-resumptive clause needs continuations, and no operation is
// left to run time.
func TestTypedLoweringPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/pipeline.hi"), "closure-convert", "defunctionalize", "variant-gen")
	cc := arts.get("closure-convert")
	if n, _ := cc.get("lambdas").uintValue(); n != 2 || len(cc.get("closures").fields) != 3 {
		t.Fatalf("closure-convert %+v", cc)
	}
	df := arts.get("defunctionalize")
	if df.get("validated_entry").text != "main" || len(df.get("validated_runs").items) != 0 {
		t.Fatalf("defunctionalize %+v", df)
	}
	if n, _ := df.get("validated_runs").uintValue(); n != 3 {
		t.Fatalf("validated runs %d", n)
	}
	for _, arms := range df.get("apply_arms").fields {
		if len(arms.items) != 3 {
			t.Fatalf("apply arms %+v", df.get("apply_arms"))
		}
	}
	var added []string
	for _, x := range arts.get("variant-gen").get("mix").items {
		added = append(added, x.text)
	}
	if len(added) != 4 || added[0] != "mix_v1" || added[3] != "mix_v2_equiv" {
		t.Fatalf("variants %v", added)
	}
	cps := runDomainPasses(t, coreModuleFrom(t, "../../testdata/effects_nontail.hi"), "cps-convert").get("cps-convert")
	if n, _ := cps.get("continuations").uintValue(); n == 0 || len(cps.get("native_operations").items) != 0 || cps.get("entry").text != "main" {
		t.Fatalf("cps-convert %+v", cps)
	}
}

// vm_targets.hi's @[wasm] and @[ebpf] entry compiles to a validated Wasm
// module and eBPF program, reachable through --emit.
func TestVirtualTargetPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/vm_targets.hi")
	arts := runDomainPasses(t, m, "wasm-lower", "ebpf-lower")
	w := arts.get("wasm-lower")
	if n, _ := w.get("functions").uintValue(); n == 0 || len(w.get("exports").items) == 0 {
		t.Fatalf("wasm %+v", w)
	}
	if n, _ := arts.get("ebpf-lower").get("instructions").uintValue(); n == 0 {
		t.Fatalf("ebpf %+v", arts.get("ebpf-lower"))
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	if out, err := EmitDomain("wasm", v); err != nil || !bytes.HasPrefix(out, []byte("\x00asm\x01\x00\x00\x00")) {
		t.Fatalf("--emit wasm: %v %x", err, out[:min(8, len(out))])
	}
	if out, err := EmitDomain("ebpf", v); err != nil || len(out) == 0 || len(out)%8 != 0 {
		t.Fatalf("--emit ebpf: %v, %d bytes", err, len(out))
	}
}

// attest.hi: its provenance names its dependencies and the pin matches
// the resolved std::int; the recorded run is minimized to {40, 90}; pad
// is constant time in k and proved equal to padRef; the two releases
// spend 0.9 of a budget of 1.
func TestAttestationPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/attest.hi")
	arts := runDomainPasses(t, m, "provenance-emit", "provenance-verify", "record-replay-instrument", "crypto-verify", "dp-sensitivity-check")
	if _, ok := arts.get("provenance-emit").get("dependencies").fields["std::privacy"]; !ok {
		t.Fatalf("dependencies %+v", arts.get("provenance-emit").get("dependencies"))
	}
	if arts.get("provenance-verify").get("pinned").get("std::int").text == "" {
		t.Fatalf("pins %+v", arts.get("provenance-verify"))
	}
	repro := arts.get("record-replay-instrument").get("crash").get("reproducer").items
	if len(repro) != 2 || repro[0].i+int64(repro[0].u) != 40 || repro[1].i+int64(repro[1].u) != 90 {
		t.Fatalf("reproducer %+v", repro)
	}
	if got := arts.get("crypto-verify").get("pad").get("correctness").text; got != "pad_correct" {
		t.Fatalf("crypto %+v", arts.get("crypto-verify"))
	}
	if n, _ := arts.get("dp-sensitivity-check").get("survey").get("epsilon_milli").uintValue(); n != 900 {
		t.Fatalf("dp %+v", arts.get("dp-sensitivity-check"))
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("provenance", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	var env attest.Envelope
	if err := json.Unmarshal(out, &env); err != nil || env.PayloadType != "application/vnd.in-toto+json" {
		t.Fatalf("--emit provenance: %v %s", err, out)
	}
	if n, err := attest.Verify(&md, out); err != nil || n < 2 {
		t.Fatalf("the emitted provenance does not verify: %d %v", n, err)
	}
}

func TestAttestationRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"provenance_pin.hi", "provenance-verify", "@[material(\"std::int\", \"0000…"},
		{"crypto_branch.hi", "crypto-verify", "k > 0"},
		{"crypto_spec.hi", "crypto-verify", "@[crypto(padRef)]\n  @[secret(k)]\n  total fn pad…"},
		{"dp_sensitivity.hi", "dp-sensitivity-check", "total fn survey…"},
		{"dp_budget.hi", "dp-sensitivity-check", "total fn survey…"},
	} {
		t.Run(c.file, func(t *testing.T) { domainCheckRejects(t, "reject/"+c.file, c.pass, attest.DiagCode, c.at) })
	}
}
