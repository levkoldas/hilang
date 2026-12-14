package verify

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

func TestBuildAndVerifyReleaseBundleAndAll55ToolCLIs(t *testing.T) {
	outDir := filepath.Join(t.TempDir(), "release")
	summary, err := BuildReleaseBundle("../..", outDir)
	if err != nil {
		t.Fatalf("BuildReleaseBundle: %v", err)
	}
	if summary.ToolCount != 55 {
		t.Fatalf("expected 55 tools, got %d", summary.ToolCount)
	}
	if !summary.Reproducible {
		t.Fatalf("release bundle not reproducible: %+v", summary.ReproChecks)
	}
	if summary.StdFileCount < 20 {
		t.Fatalf("expected >= 20 stdlib files, got %d", summary.StdFileCount)
	}
	if err := VerifyReleaseBundle(outDir); err != nil {
		t.Fatalf("VerifyReleaseBundle: %v", err)
	}

	// Verify CLI contract (--help, --version, --json, unknown flag exit code 1)
	// across EVERY SINGLE ONE of the 55 built host binaries!
	tools, err := DiscoverTools("../..")
	if err != nil {
		t.Fatal(err)
	}
	binDir := filepath.Join(outDir, "bin")
	for _, tool := range tools {
		binPath := filepath.Join(binDir, tool)
		if out, err := exec.Command(binPath, "--help").CombinedOutput(); err != nil || !strings.Contains(string(out), tool) {
			t.Fatalf("%s --help failed: err=%v out=%s", tool, err, string(out))
		}
		if out, err := exec.Command(binPath, "--version").CombinedOutput(); err != nil || !strings.Contains(string(out), compiler.Version) {
			t.Fatalf("%s --version failed: err=%v out=%s", tool, err, string(out))
		}
		// Unknown flag must exit cleanly with code 1 (never 0 or crash).
		cmd := exec.Command(binPath, "--definitely-unknown-flag-hilang")
		err := cmd.Run()
		var ee *exec.ExitError
		if !errors.As(err, &ee) || ee.ExitCode() != 1 {
			t.Fatalf("%s unknown flag: got err=%v, want exit code 1", tool, err)
		}
	}
	// Verify JSON envelope output on hic --json --profile.
	tmpOut := filepath.Join(t.TempDir(), "ans.elf")
	out, err := exec.Command(filepath.Join(binDir, "hic"), "--json", "--profile", "--emit=elf", "-o", tmpOut, "../../testdata/answer.hi").Output()
	if err != nil {
		t.Fatalf("hic --json --profile failed: %v", err)
	}
	var env map[string]any
	if err := json.Unmarshal(out, &env); err != nil {
		t.Fatalf("hic --json produced invalid JSON: %v\n%s", err, string(out))
	}
	data, _ := env["data"].(map[string]any)
	prof, _ := data["profile"].(map[string]any)
	if prof == nil || prof["text_bytes"] == nil || prof["compile_ms"] == nil {
		t.Fatalf("hic --profile missing timing/size telemetry: %+v", data)
	}

	// Tamper detection: corrupting one byte of a bundled file MUST fail VerifyReleaseBundle.
	stdFile := filepath.Join(outDir, "std", "float.hi")
	raw, err := os.ReadFile(stdFile)
	if err != nil {
		t.Fatal(err)
	}
	raw[0] ^= 0xff
	if err := os.WriteFile(stdFile, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := VerifyReleaseBundle(outDir); err == nil {
		t.Fatal("VerifyReleaseBundle accepted a tampered release bundle")
	}
}

func TestReproMatrixAllActiveTargets(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/fact.hi")
	if err != nil {
		t.Fatal(err)
	}
	p := Program{Path: "../../testdata/fact.hi", Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
	cases := ReproMatrix(p, nil)
	if len(cases) != len(CrossTargets) {
		t.Fatalf("expected %d targets, got %d", len(CrossTargets), len(cases))
	}
	for _, c := range cases {
		if c.Status != "pass" {
			t.Errorf("repro failed for %s: %s (%s)", c.Target, c.Status, c.Detail)
		}
	}
}
