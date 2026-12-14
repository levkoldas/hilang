package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/proof"
	"hilang/internal/hash"
	"hilang/internal/pass"
)

func TestProofEngineeringPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/lemmas.hi")
	arts := runDomainPasses(t, m, "proof-state-serialize", "mcts-proof-search", "tactic-policy-verify", "proof-replay-verify",
		"failed-attempt-reuse", "declaration-artifact-export", "proof-atom-index", "axiom-taint-track",
		"external-kernel-check", "zk-cert-check", "proof-compress-verify", "provenance-safe-reuse")
	taint := arts.get("axiom-taint-track")
	if taint.get("double_twice").text != proof.Proved || taint.get("double_mono").text != proof.Conditional {
		t.Fatalf("taint %+v", taint.fields)
	}
	// The search proves every theorem through the kernel, never with the
	// recorded failed attempt.
	for _, name := range []string{"double_twice", "double_mono", "add_comm", "len_nonneg"} {
		r := arts.get("mcts-proof-search").get(name)
		if r.get("script").text == "" || r.get("script").text == "refl" {
			t.Fatalf("%s: search found %q", name, r.get("script").text)
		}
	}
	if a := arts.get("failed-attempt-reuse").get("double_mono").items[0]; a.get("proved").b || a.get("diagnostic").text == "" {
		t.Fatalf("failed attempt %+v", a.fields)
	}
	if got := arts.get("tactic-policy-verify").get("double_mono").items[0].text; got != "unfold double; unfold double" {
		t.Fatalf("admitted %q", got)
	}
}

func TestProofRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/proof_vacuous.hi", "axiom-taint-track", proof.DiagCode, "theorem bogus…")
	rejectedAt(t, "../../testdata/reject/proof_proposal.hi", "tactic-policy-verify", proof.DiagCode, "@[propose(\"refl\")]…")
}

// A certificate recorded for another statement, or a proof that no longer
// replays, is rejected: the kernel never accepts these from source, so the
// module is tampered with after admission.
func TestProofTamperRejected(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/lemmas.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	if len(md.Obligations) == 0 {
		t.Fatal("lemmas.hi has no obligation")
	}
	forged := md
	forged.Obligations = append([]core.Obligation(nil), md.Obligations...)
	forged.Obligations[0].Goal = "0 ≥ 1"
	l, _, err := proof.Extract(domains.Load(&forged))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := l.CheckCerts(); err == nil || !strings.Contains(err.Error(), "not this goal") {
		t.Fatalf("zk-cert-check accepted a forged goal: %v", err)
	}
	if _, err := l.ExternalCheck(); err == nil {
		t.Fatal("external-kernel-check accepted a forged goal")
	}
	broken := md
	broken.Decls = append([]core.Decl(nil), md.Decls...)
	for i := range broken.Decls {
		if broken.Decls[i].Name == "double_twice" {
			p := *broken.Decls[i].Proof
			p.Kind = core.PRefl
			broken.Decls[i].Proof = &p
		}
	}
	l, _, err = proof.Extract(domains.Load(&broken))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := l.Replay(); err == nil {
		t.Fatal("proof-replay-verify replayed a broken proof")
	}
	_ = hash.Hash{}
	_ = pass.Checked
}

func TestProofEmits(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/lemmas.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, emit := range []string{"proof-state", "proof-atoms", "isabelle"} {
		out, err := EmitDomain(emit, domains.Load(&md))
		if err != nil {
			t.Fatalf("%s: %v", emit, err)
		}
		if len(out) == 0 {
			t.Fatalf("%s: empty", emit)
		}
	}
}
