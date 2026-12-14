package manifest_test

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"hilang/internal/compiler"
	"hilang/pkg/manifest"
)

func buildELF(t *testing.T) []byte {
	t.Helper()
	src, err := os.ReadFile("../../testdata/answer.hi")
	if err != nil {
		t.Fatal(err)
	}
	elf, rep, err := compiler.Compile(src, compiler.Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64-v3", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatalf("%v: %v", err, rep.Diagnostics)
	}
	return elf
}

func TestVerifyArtifactAcceptsAFreshBuild(t *testing.T) {
	m, rep := manifest.VerifyArtifact(buildELF(t))
	if !rep.Valid {
		t.Fatalf("fresh artifact rejected: %v", rep.Failures)
	}
	if len(m.Validation.Entries) == 0 || len(m.Validation.Backend) == 0 || len(m.Validation.Core) == 0 {
		t.Fatalf("manifest carries no proof material: %d entries, %d backend certificates", len(m.Validation.Entries), len(m.Validation.Backend))
	}
}

// Flipping one byte of a certificate's proof payload inside the ELF must
// be caught by re-checking that certificate, not only by the build-id.
func TestVerifyArtifactRejectsATamperedCertificate(t *testing.T) {
	elf := buildELF(t)
	m, rep := manifest.VerifyArtifact(elf)
	if !rep.Valid {
		t.Fatalf("fresh artifact rejected: %v", rep.Failures)
	}
	proof := m.Validation.Entries[0].Certificate.Proof
	at := bytes.Index(elf, proof)
	if at < 0 {
		t.Fatal("certificate proof not found in the ELF")
	}
	tampered := bytes.Clone(elf)
	tampered[at+len(proof)/2] ^= 0x01
	_, rep = manifest.VerifyArtifact(tampered)
	if rep.Valid {
		t.Fatal("tampered artifact verified")
	}
	certificateFailed := false
	for _, f := range rep.Failures {
		certificateFailed = certificateFailed || strings.HasPrefix(f, "certificate 0 ") || strings.HasPrefix(f, "certificate-chain")
	}
	if !certificateFailed {
		t.Fatalf("tampering not attributed to the certificate: %v", rep.Failures)
	}
}

func TestExtractRejectsNonArtifacts(t *testing.T) {
	if _, _, err := manifest.Extract([]byte("not an artifact")); err == nil {
		t.Fatal("extracted a manifest from plain bytes")
	}
}
