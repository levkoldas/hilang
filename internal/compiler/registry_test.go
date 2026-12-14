package compiler

import (
	"encoding/binary"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/bv"
	"hilang/internal/cert"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/pass"
	"hilang/internal/passes"
	"hilang/internal/query"
	"hilang/pkg/manifest"
)

// The pass plan runs the real CORE implementations and records every pass
// with a checked certificate or a reason; native code is generated from its
// output, and backend passes are certified from the stages that ran. The
// program computes on its argument, so the backend's e-graph has work the
// CORE mid-end's constant evaluation leaves to it.
func TestRegistryDrivesNativeCode(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/operators.hi")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := normalizeOptions(Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatal(err)
	}
	source := hash.Bytes(src)
	m, err := core.ElaborateModule(src, source, cfg.resolver(nil))
	if err != nil {
		t.Fatal(err)
	}
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	ctx := &pass.Context{Query: engine}
	run, err := runPasses(ctx, m, cfg, newLocator("operators.hi", src, source))
	if err != nil {
		t.Fatal(err)
	}
	status := map[string]string{}
	for _, e := range run.Entries {
		status[e.Pass] = e.Status
		if e.Certified() {
			if err := e.CheckCertificate(); err != nil {
				t.Fatalf("certificate of %s: %v", e.Pass, err)
			}
		} else if e.Status != string(pass.Declined) || e.Reason == "" {
			t.Fatalf("uncertified %s pass %s without a reason", e.Status, e.Pass)
		}
	}
	if status["coverage"] != string(pass.Checked) || status["rdma-lower"] != string(pass.Declined) {
		t.Fatalf("pass statuses: coverage %s, rdma-lower %s", status["coverage"], status["rdma-lower"])
	}
	native, code, err := emitNative(ctx, cfg, run.Module, engine)
	if err != nil {
		t.Fatalf("%s: %v", code, err)
	}
	entries, _, _, err := backendCertificates(run.Plan, &native.report, "", store)
	if err != nil {
		t.Fatal(err)
	}
	backendStatus := map[string]string{}
	for _, e := range entries {
		backendStatus[e.Pass] = e.Status
		if e.Certified() {
			if e.Relation != "backend" || e.CheckCertificate() != nil {
				t.Fatalf("invalid backend certificate for %s", e.Pass)
			}
		} else if e.Reason == "" {
			t.Fatalf("backend pass %s is %s without a reason", e.Pass, e.Status)
		}
	}
	if len(entries) != len(passes.BackendPassNames()) || backendStatus["superopt-block"] != string(pass.Declined) || backendStatus["cf-protect"] != string(pass.Checked) {
		t.Fatalf("backend records %v", backendStatus)
	}
	// Every bdd, ring and magic-division claim of the e-graph re-checks
	// from the stored payloads; a claim whose payload states an unsound
	// equation does not.
	refl := cert.ReflCert{Version: 1, Pass: "law-egraph"}
	proved := 0
	for _, v := range native.report.Validation {
		if v.Pass != "aegraph" {
			continue
		}
		for _, c := range v.Claims {
			switch c.Relation {
			case "bdd", "ring", "magic-division":
				proved++
			}
			refl.Claims = append(refl.Claims, c)
		}
	}
	if proved == 0 {
		t.Fatal("no proved claims recorded for the e-graph")
	}
	if err := refl.Verify(store.Get, backend.ClaimCheckers()); err != nil {
		t.Fatal(err)
	}
	x := bv.Var(0)
	lhs, rhs := bv.Bin("add", x, bv.Const(1)).Encode(), x.Encode()
	bad := binary.AppendUvarint(nil, uint64(len(lhs)))
	bad = append(append(bad, lhs...), byte(len(rhs)))
	bad = append(bad, rhs...)
	h, err := store.Put(bad)
	if err != nil {
		t.Fatal(err)
	}
	refl.Claims = append(refl.Claims, cert.Claim{Relation: "bdd", Proof: h})
	if err := refl.Verify(store.Get, backend.ClaimCheckers()); err == nil || !strings.Contains(err.Error(), "not proved") {
		t.Fatalf("unsound bdd claim: %v", err)
	}
	// A magic-division claim with a valid triple whose quotient is not the
	// emitted template (here the dividend itself) is rejected.
	magic := []byte{0}
	for _, v := range []int64{7, 0x4924924924924925, 1} {
		magic = binary.AppendVarint(magic, v)
	}
	quotient := x.Encode()
	magic = append(binary.AppendUvarint(magic, uint64(len(quotient))), quotient...)
	if h, err = store.Put(magic); err != nil {
		t.Fatal(err)
	}
	refl.Claims = append(refl.Claims[:len(refl.Claims)-1], cert.Claim{Relation: "magic-division", Proof: h})
	if err := refl.Verify(store.Get, backend.ClaimCheckers()); err == nil || !strings.Contains(err.Error(), "quotient is not the magic-division template") {
		t.Fatalf("wrong magic quotient: %v", err)
	}
}

func TestCertificateChainWireAndDigestValidation(t *testing.T) {
	t.Parallel()
	before, after, artifact := hash.Bytes([]byte("before")), hash.Bytes([]byte("after")), hash.Bytes(nil)
	one := pass.CertifyAddresses("one", pass.KernelReadmitted, before, after, artifact)
	two := pass.CertifyAddresses("two", pass.BackendValidated, after, after, artifact)
	entries := []manifest.Entry{
		{Pass: "one", Status: string(pass.Transformed), Relation: string(pass.KernelReadmitted), Before: before, After: after,
			Artifact: artifact, Hash: one.Hash(), Certificate: one},
		declinedEntry("rdma-lower", "no supported target", after, after),
		{Pass: "two", Status: string(pass.Checked), Relation: string(pass.BackendValidated), Before: after, After: after,
			Artifact: artifact, Hash: two.Hash(), Certificate: two},
	}
	want := hash.From(entries)
	if got, err := manifest.ChainDigest(entries); err != nil || got != want {
		t.Fatalf("chain hash = %s, %v; want %s", got, err, want)
	}
	got, err := aggregateCertificates(before, before, after, "x86_64-unknown-linux-gnu", nil, entries)
	if err != nil || got.chain != want {
		t.Fatalf("pipeline chain hash = %s, %v; want %s", got.chain, err, want)
	}
	if got.digest != hash.From(got.refl) {
		t.Fatalf("pipeline validation digest differs from the sealed wire certificate")
	}
	if c := got.refl.Claims; len(c) != 2 || c[1].Before != after || c[1].Relation != "backend" {
		t.Fatalf("the declined pass must not be claimed: %+v", c)
	}
	// A certificate whose goal is not the entry's fails.
	entries[2].After = before
	if _, err := aggregateCertificates(before, before, after, "x86_64-unknown-linux-gnu", nil, entries); err == nil {
		t.Fatal("accepted a certificate for other addresses")
	}
	entries[2].After = after
	entries[2].Certificate.Proof = []byte("changed")
	if _, err := aggregateCertificates(before, before, after, "x86_64-unknown-linux-gnu", nil, entries); err == nil {
		t.Fatal("accepted a tampered proof")
	}
}

func TestBackendCertificatesChecksEachPayloadWithTheSameClaimedDigest(t *testing.T) {
	t.Parallel()
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	good := []byte("add 7 2 9")
	claims := []cert.Claim{{Relation: "fold", Proof: hash.Bytes(good)}}
	r := backend.Report{Validation: []backend.PassValidation{
		{Pass: "build", Claims: claims, Proofs: [][]byte{good}},
		{Pass: "build", Claims: claims, Proofs: [][]byte{[]byte("add 7 2 8")}},
	}}
	plan, err := passes.Plan(0)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, err = backendCertificates(plan, &r, "", store)
	if err == nil || !strings.Contains(err.Error(), "proof payload does not match its claim") {
		t.Fatalf("accepted a bad payload under an already stored digest: %v", err)
	}
}

// An unvalidated lowering is not a proof: a backend pass resting on an
// Unverified record is recorded as unverified, never certified, and a
// change without a claim or with a claim that is not a proof fails the
// compilation.
func TestBackendCertificatesNeverCertifyUnprovenChanges(t *testing.T) {
	t.Parallel()
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	plan, err := passes.Plan(1)
	if err != nil {
		t.Fatal(err)
	}
	const stage = "build"
	r := backend.Report{Validation: []backend.PassValidation{{
		Pass: stage, Before: hash.Hash{1}, After: hash.Hash{2}, Unverified: "lowers CORE without translation validation",
	}}}
	entries, refls, _, err := backendCertificates(plan, &r, "", store)
	if err != nil {
		t.Fatal(err)
	}
	if len(refls) != 0 {
		t.Fatalf("an unverified lowering certified %d passes", len(refls))
	}
	unverified := 0
	for _, e := range entries {
		want := string(pass.Declined)
		if slices.Contains(passes.BackendStages(e.Pass), stage) {
			want = string(pass.Unverified)
			unverified++
		}
		if e.Status != want || e.Certified() || e.Reason == "" {
			t.Fatalf("unverified lowering: %s is %s %q", e.Pass, e.Status, e.Reason)
		}
	}
	if unverified == 0 {
		t.Fatalf("no pass of stage %s recorded", stage)
	}
	for _, claims := range [][]cert.Claim{nil, {{Relation: "made-up", Before: hash.Hash{1}, After: hash.Hash{2}}}} {
		bad := backend.Report{Validation: []backend.PassValidation{{
			Pass: "dce", Before: hash.Hash{1}, After: hash.Hash{2}, Claims: claims,
		}}}
		if _, _, _, err := backendCertificates(plan, &bad, "", store); !errors.Is(err, cert.ErrNotProof) {
			t.Fatalf("claims %v certified a change: %v", claims, err)
		}
	}
}
