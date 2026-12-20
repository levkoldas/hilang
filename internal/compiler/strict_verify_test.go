package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/hash"
	"hilang/pkg/manifest"
)

func TestStrictReleaseValidationX86AndWasmAndBPF(t *testing.T) {
	t.Parallel()
	cases := []struct {
		file   string
		target string
		cpu    string
		strict bool
	}{
		{"../../testdata/fact.hi", "x86_64-unknown-linux-gnu", "x86-64", true},
		{"../../testdata/fact.hi", "wasm32-wasi", "", true},
		{"../../testdata/fact.hi", "wasm64-wasi", "", true},
		{"../../testdata/operators.hi", "bpfel-unknown-none", "", true},
		{"../../testdata/floats.hi", "x86_64-unknown-linux-gnu", "x86-64", true},
	}
	for _, tc := range cases {
		t.Run(tc.target+"_"+tc.file, func(t *testing.T) {
			src, err := os.ReadFile(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			art, rep, err := Compile(src, Options{
				Target:    tc.target,
				TargetCPU: tc.cpu,
				Emit:      "elf",
				Opt:       4,
				Solver:    "kernel",
				Strict:    tc.strict,
			})
			if err != nil {
				t.Fatalf("strict compile failed: %v (diags=%v)", err, rep.Diagnostics)
			}
			if rep.Passes.Unverified != 0 {
				t.Fatalf("strict compile left %d unverified passes", rep.Passes.Unverified)
			}
			_, mrep := manifest.VerifyArtifactWithOptions(art, manifest.VerifyOptions{Strict: true})
			if !mrep.Valid {
				t.Fatalf("strict manifest verification failed: %v", mrep.Failures)
			}
		})
	}
}

func TestStrictManifestRejectsTamperedWasmCode(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/fact.hi")
	if err != nil {
		t.Fatal(err)
	}
	art, _, err := Compile(src, Options{
		Target: "wasm32-wasi",
		Emit:   "elf",
		Opt:    4,
		Solver: "kernel",
		Strict: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Flip a byte inside the Wasm binary before the hilang.manifest custom section.
	idx := bytes.Index(art, []byte(manifest.WasmSection))
	if idx < 20 {
		t.Fatalf("unexpected hilang.manifest location %d", idx)
	}
	tampered := bytes.Clone(art)
	tampered[idx-10] ^= 0x01
	_, rep := manifest.VerifyArtifactWithOptions(tampered, manifest.VerifyOptions{Strict: true})
	if rep.Valid {
		t.Fatal("strict manifest verification accepted tampered Wasm code")
	}
}

// llc's machine code is lifted and proved equal to the MIR: the LLVM
// backend's artifact verifies (its build id binds the manifest), its
// manifest says the machine code is proved, release (strict)
// verification accepts it, and a strict compilation succeeds.
func TestLLVMBackendMachineCodeProved(t *testing.T) {
	if _, err := exec.LookPath("llc"); err != nil {
		t.Skip("llc not installed")
	}
	if _, err := exec.LookPath("ld.lld"); err != nil {
		t.Skip("ld.lld not installed")
	}
	src, err := os.ReadFile("../../testdata/fact.hi")
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{
		Target:    "x86_64-unknown-linux-gnu",
		TargetCPU: "x86-64",
		Backend:   "llvm",
		Emit:      "elf",
		Opt:       4,
		Solver:    "kernel",
		Strict:    true,
	}
	art, rep, err := Compile(src, opts)
	if err != nil {
		t.Fatalf("strict LLVM compile failed: %v (diags=%v)", err, rep.Diagnostics)
	}
	m, mrep := manifest.VerifyArtifactWithOptions(art, manifest.VerifyOptions{Strict: true, RequireMachineProof: true})
	if !mrep.Valid {
		t.Fatalf("LLVM artifact failed strict manifest verify: %v", mrep.Failures)
	}
	if status, _ := m.Fields["machine_validation"].(string); status != "proved" {
		t.Fatalf("machine_validation %q, want proved", status)
	}
}

func TestStrictModeRejectsMissingExternalSolver(t *testing.T) {
	t.Setenv("PATH", t.TempDir()) // no z3 or cvc5
	src, err := os.ReadFile("../../testdata/refine.hi")
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = Compile(src, Options{
		Target:    "x86_64-unknown-linux-gnu",
		TargetCPU: "x86-64",
		Emit:      "check",
		Solver:    "both",
		Strict:    true,
	})
	if err == nil || !strings.Contains(err.Error(), "strict mode requires requested solver") {
		t.Fatalf("expected strict mode error on missing solver, got %v", err)
	}
}

func TestDigestBoundClaimCheckersRejectForgedDigests(t *testing.T) {
	t.Parallel()
	checkers := backend.ClaimCheckers()
	bogus := hash.Bytes([]byte("wrong-digest"))
	// Decoded claim with wrong afterHash must be rejected.
	dec := []byte("x86_64\x0090c3\x00")
	if err := checkers["decoded"](hash.Hash{}, bogus, dec); err == nil {
		t.Fatal("decoded checker accepted mismatched afterHash")
	}
	// Wasm claim with wrong afterHash must be rejected.
	wasmMin := []byte("\x00asm\x01\x00\x00\x00")
	if err := checkers["wasm-validated"](hash.Hash{}, bogus, wasmMin); err == nil {
		t.Fatal("wasm-validated checker accepted mismatched afterHash")
	}
	if err := checkers["wasm-validated"](hash.Hash{}, hash.Bytes(wasmMin), wasmMin); err != nil {
		t.Fatalf("wasm-validated checker rejected valid empty wasm: %v", err)
	}
}
