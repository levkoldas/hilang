package verify

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// BootStep is one verified link of the bootstrap chain.
type BootStep struct {
	Name   string `json:"name"`
	Detail string `json:"detail"`
}

// BootChain is the verified chain.
type BootChain struct {
	Steps []BootStep `json:"steps"`
}

// Bootstrap verifies the chain that builds HILANG from the tree at root:
//  1. the toolchain inputs are pinned — every module in go.sum matches its
//     hash (`go mod verify`), and the Go toolchain version is recorded;
//  2. hic rebuilt twice — the second time with a fresh build cache,
//     another output path and -p 1 — is byte-identical;
//  3. the two hic binaries compile the bootstrap evaluator
//     (testdata/bootstrap) and a program to byte-identical artifacts.
func Bootstrap(root string) (BootChain, error) {
	var chain BootChain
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

	for _, prog := range []string{"testdata/bootstrap/eval0.hi", "testdata/answer.hi"} {
		var outs [][]byte
		for i, hic := range []string{stage1, stage2} {
			out := filepath.Join(tmp, fmt.Sprintf("out%d", i))
			cmd := exec.Command(hic, "--emit", "obj", "-o", out, prog)
			cmd.Dir = root
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			if err := cmd.Run(); err != nil {
				return chain, fmt.Errorf("%s compiling %s: %w: %s", hic, prog, err, strings.TrimSpace(stderr.String()))
			}
			data, err := os.ReadFile(out)
			if err != nil {
				return chain, err
			}
			outs = append(outs, data)
		}
		if r := ByteIdentical(outs[0], outs[1]); !r.OK {
			return chain, fmt.Errorf("the two hic builds compile %s differently", prog)
		}
		step(prog, "both hic builds emit "+ByteIdentical(outs[0], outs[0]).Expected.String()[:16])
	}
	return chain, nil
}
