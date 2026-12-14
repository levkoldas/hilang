package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// An instrumented build writes the same profile on every target (counts
// belong to the module as built, before target-specific code generation);
// a build using it marks blocks cold and hot and computes the same result;
// a profile of another program is rejected.
func TestProfileGuidedCompilation(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/reduce.hi")
	if err != nil {
		t.Fatal(err)
	}
	const want = 188
	shim := writeWasiShim(t)
	runners := map[string]func(path string) *exec.Cmd{}
	if runtime.GOARCH == "amd64" {
		runners["x86_64-unknown-linux-gnu"] = func(path string) *exec.Cmd { return exec.Command(path) }
	}
	if node, err := exec.LookPath("node"); err == nil {
		runners["wasm32-wasi"] = func(path string) *exec.Cmd { return exec.Command(node, "--no-warnings", shim, path) }
		runners["wasm64-wasi"] = func(path string) *exec.Cmd { return exec.Command(node, "--no-warnings", shim, path) }
	}
	cpus := map[string]string{}
	for _, m := range qemuMachines {
		if qemu, err := exec.LookPath(m.emulator); err == nil && m.model == "max" {
			runners[m.triple] = func(path string) *exec.Cmd { return exec.Command(qemu, "-cpu", m.model, path) }
			cpus[m.triple] = m.cpu
		}
	}
	if len(runners) == 0 {
		t.Skip("no target can execute here")
	}
	run := func(target string, opts Options) (int, string) {
		t.Helper()
		opts.Target, opts.TargetCPU, opts.Emit, opts.Solver = target, cpus[target], "elf", "z3"
		out, rep, err := Compile(src, opts)
		if err != nil {
			t.Fatalf("%s: %v (%v)", target, err, rep.Diagnostics)
		}
		dir := t.TempDir()
		path := filepath.Join(dir, "prog")
		writeExecutable(t, path, out)
		cmd := runners[target](path)
		cmd.Dir = dir
		code := 0
		if err := cmd.Run(); err != nil {
			ee, ok := err.(*exec.ExitError)
			if !ok {
				t.Fatal(err)
			}
			code = ee.ExitCode()
		}
		return code, dir
	}
	var profile []byte
	var first string
	for target := range runners {
		code, dir := run(target, Options{ProfileGenerate: true})
		if code != want {
			t.Fatalf("instrumented %s exited %d, want %d", target, code, want)
		}
		data, err := os.ReadFile(filepath.Join(dir, "hilang.profile"))
		if err != nil {
			t.Fatalf("%s wrote no profile: %v", target, err)
		}
		if profile == nil {
			profile, first = data, target
		} else if !bytes.Equal(data, profile) {
			t.Fatalf("profiles differ between %s and %s", first, target)
		}
	}
	file := filepath.Join(t.TempDir(), "hilang.profile")
	if err := os.WriteFile(file, profile, 0o644); err != nil {
		t.Fatal(err)
	}
	for target := range runners {
		if code, _ := run(target, Options{ProfileUse: file}); code != want {
			t.Fatalf("profile-guided %s exited %d, want %d", target, code, want)
		}
	}
	_, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", ProfileUse: file})
	if err != nil {
		t.Fatal(err)
	}
	guided := ""
	for _, d := range rep.Diagnostics {
		if strings.Contains(d, "I.PROFILE") {
			guided = d
		}
	}
	if !strings.Contains(guided, `"hot_blocks","value":"`) || strings.Contains(guided, `"hot_blocks","value":"0"`) {
		t.Fatalf("no hot blocks from the profile: %s", guided)
	}
	other, err := os.ReadFile("../../testdata/datatypes.hi")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := Compile(other, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", ProfileUse: file}); err == nil || !strings.Contains(err.Error(), "profile") {
		t.Fatalf("a profile of another program was accepted: %v", err)
	}
}
