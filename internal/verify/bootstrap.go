package verify

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// BootStep is one verified link of the bootstrap chain.
type BootStep struct {
	Name   string `json:"name"`
	Detail string `json:"detail"`
}

// BootChain is the verified chain. Artifacts maps the source of each
// BootBuild (path relative to the tree) to the SHA-256 of the output
// both rebuilt hic binaries emitted; FrontEnd is the differential run of
// the stage hi1 they built.
type BootChain struct {
	Steps     []BootStep        `json:"steps"`
	Artifacts map[string]string `json:"artifacts"`
	FrontEnd  *FrontEndReport   `json:"frontEnd,omitempty"`
}

// BootBuild is one compilation of the bootstrap chain: hic compiles
// Source (relative to the tree) to Emit, with the solver Solver (empty:
// hic's default) and importing from ModulePath (relative to the tree;
// empty: none).
type BootBuild struct {
	Source, Emit, Solver, ModulePath string
}

// Args are the hic arguments of b in the tree at root, without the
// output.
func (b BootBuild) Args(root string) []string {
	args := []string{"--emit", b.Emit}
	if b.Solver != "" {
		args = append(args, "--solver", b.Solver)
	}
	if b.ModulePath != "" {
		args = append(args, "--module-path", filepath.Join(root, b.ModulePath))
	}
	return append(args, filepath.Join(root, b.Source))
}

// FrontEndBuild is the build of stage hi1: an executable for this
// machine.
var FrontEndBuild = BootBuild{Source: FrontEndSource, Emit: "elf", Solver: "kernel", ModulePath: FrontEndModulePath}

// BootBuilds are the compilations the bootstrap chain runs with both
// rebuilt hic binaries: the HILANG constant evaluator, a program, and
// stage hi1, the front end written in HILANG.
var BootBuilds = []BootBuild{
	{Source: "testdata/bootstrap/eval0.hi", Emit: "obj"},
	{Source: "testdata/answer.hi", Emit: "obj"},
	FrontEndBuild,
}

// Bootstrap verifies the chain that builds HILANG from the tree at root:
//  1. the toolchain inputs are pinned — every module in go.sum matches its
//     hash (`go mod verify`), and the Go toolchain version is recorded;
//  2. hic rebuilt twice — the second time with a fresh build cache,
//     another output path and -p 1 — is byte-identical;
//  3. the two hic binaries compile each of BootBuilds to byte-identical
//     outputs, whose digests chain.Artifacts records;
//  4. stage hi1, the executable they built from FrontEndSource, writes
//     what the Go front end writes for every source of the tree
//     (FrontEndDifferential), measured in chain.FrontEnd.
func Bootstrap(root string) (BootChain, error) {
	chain := BootChain{Artifacts: map[string]string{}}
	step := func(name, detail string) { chain.Steps = append(chain.Steps, BootStep{name, detail}) }
	gomod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		return chain, fmt.Errorf("source tree: %w", err)
	}
	if !strings.HasPrefix(string(gomod), "module hilang\n") {
		return chain, fmt.Errorf("%s is not the hilang module", root)
	}
	goTool, err := exec.LookPath("go")
	if err != nil {
		return chain, err
	}
	run := func(env []string, args ...string) ([]byte, error) {
		cmd := exec.Command(goTool, args...)
		cmd.Dir = root
		cmd.Env = append(os.Environ(), env...)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			return nil, fmt.Errorf("go %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
		}
		return out, nil
	}
	version, err := run(nil, "env", "GOVERSION")
	if err != nil {
		return chain, err
	}
	sum, err := os.ReadFile(filepath.Join(root, "go.sum"))
	if err != nil {
		return chain, err
	}
	if _, err := run(nil, "mod", "verify"); err != nil {
		return chain, err
	}
	step("inputs", fmt.Sprintf("go.sum sha256 %x verified against the module cache; toolchain %s", sha256.Sum256(sum), strings.TrimSpace(string(version))))

	tmp, err := os.MkdirTemp("", "hilang-boot-")
	if err != nil {
		return chain, err
	}
	defer os.RemoveAll(tmp)
	build := func(out string, env []string, extra ...string) ([]byte, error) {
		args := append([]string{"build", "-trimpath", "-buildvcs=false"}, extra...)
		args = append(args, "-o", out, "./cmd/hic")
		if _, err := run(env, args...); err != nil {
			return nil, err
		}
		return os.ReadFile(out)
	}
	stage1 := filepath.Join(tmp, "a", "hic")
	a, err := build(stage1, nil)
	if err != nil {
		return chain, err
	}
	stage2 := filepath.Join(tmp, "b", "other", "hic")
	b, err := build(stage2, []string{"GOCACHE=" + filepath.Join(tmp, "gocache")}, "-p", "1")
	if err != nil {
		return chain, err
	}
	if r := ByteIdentical(a, b); !r.OK {
		return chain, fmt.Errorf("hic rebuilds differ: %s vs %s", r.Expected, r.Actual)
	}
	step("hic", fmt.Sprintf("rebuilt twice (fresh cache, -p 1, another path) byte-identical: %d bytes", len(a)))

	for n, b := range BootBuilds {
		// The two hic binaries compile at once.
		var outs [2][]byte
		var errs [2]error
		paths := [2]string{}
		var wg sync.WaitGroup
		for i, hic := range []string{stage1, stage2} {
			paths[i] = filepath.Join(tmp, fmt.Sprintf("out%d-%d", n, i))
			wg.Go(func() {
				cmd := exec.Command(hic, append(b.Args(root), "-o", paths[i])...)
				var stderr bytes.Buffer
				cmd.Stderr = &stderr
				if err := cmd.Run(); err != nil {
					errs[i] = fmt.Errorf("%s compiling %s: %w: %s", hic, b.Source, err, strings.TrimSpace(stderr.String()))
					return
				}
				outs[i], errs[i] = os.ReadFile(paths[i])
			})
		}
		wg.Wait()
		if err := errors.Join(errs[:]...); err != nil {
			return chain, err
		}
		if r := ByteIdentical(outs[0], outs[1]); !r.OK {
			return chain, fmt.Errorf("the two hic builds compile %s differently", b.Source)
		}
		digest := fmt.Sprintf("%x", sha256.Sum256(outs[0]))
		chain.Artifacts[b.Source] = digest
		step(b.Source, "both hic builds emit sha256 "+digest)
		if b != FrontEndBuild {
			continue
		}
		files, err := FrontEndCorpus(root)
		if err != nil {
			return chain, err
		}
		rep, err := FrontEndDifferential(paths[0], root, files)
		if err != nil {
			return chain, fmt.Errorf("stage hi1 departs from the Go front end: %w", err)
		}
		chain.FrontEnd = &rep
		step("hi1", fmt.Sprintf("the front end written in HILANG writes internal/syntax's output byte for byte on all %d sources of the tree (%d rejected, %d bytes in, %d bytes out)",
			rep.Files, rep.Rejected, rep.SourceBytes, rep.OutputBytes))
	}
	return chain, nil
}
