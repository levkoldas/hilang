package verify

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"hilang/internal/compiler"
)

// Outcome is how a program run ended: its exit status (128+signal for a
// signal) and what it wrote to stdout and stderr.
type Outcome struct {
	Exit   int    `json:"exit"`
	Stdout string `json:"stdout"`
	Stderr string `json:"stderr,omitempty"`
	// Signal is the terminating signal's name, empty for a normal exit.
	Signal string `json:"signal,omitempty"`
	// Profile is the hilang.profile an instrumented program wrote.
	Profile []byte `json:"-"`
}

// ErrNoRunner reports a target this machine cannot run.
var ErrNoRunner = errors.New("no runner for this target")

// runTimeout bounds one program run.
const runTimeout = 30 * time.Second

// ErrTimeout reports a run that did not exit in time.
var ErrTimeout = errors.New("no exit in time")

// wasiShim runs a WASI command module under node's WASI implementation:
// the working directory is preopened and the exit status is the program's.
const wasiShim = `const fs = require('fs');
const { WASI } = require('node:wasi');
const wasi = new WASI({ version: 'preview1', args: process.argv.slice(1), preopens: { '/': process.cwd() }, returnOnExit: true });
WebAssembly.instantiate(fs.readFileSync(process.argv[1]), wasi.getImportObject())
  .then(({ instance }) => process.exit(wasi.start(instance)));
`

// Runner reports the command that runs a target's executables here:
// native for this machine's architecture, qemu-user for other Linux
// architectures, node for Wasm.
func Runner(triple string) ([]string, error) {
	host, err := compiler.HostTriple(false)
	if err != nil {
		return nil, err
	}
	if triple == host {
		return nil, nil
	}
	emulators := map[string]string{
		"x86_64-unknown-linux-gnu":  "qemu-x86_64",
		"aarch64-unknown-linux-gnu": "qemu-aarch64",
		"riscv64-unknown-linux-gnu": "qemu-riscv64",
	}
	if emu, ok := emulators[triple]; ok {
		path, err := exec.LookPath(emu)
		if err != nil {
			return nil, fmt.Errorf("%w: %s needs %s", ErrNoRunner, triple, emu)
		}
		return []string{path}, nil
	}
	if triple == "wasm32-wasi" || triple == "wasm64-wasi" {
		node, err := exec.LookPath("node")
		if err != nil {
			return nil, fmt.Errorf("%w: %s needs node", ErrNoRunner, triple)
		}
		return []string{node, "--no-warnings", "-e", wasiShim, "--"}, nil
	}
	if triple == "x86_64-unknown-none-elf" || triple == "bpfel-unknown-none" {
		return []string{"emulator:" + triple}, nil
	}
	return nil, fmt.Errorf("%w: %s has no runner or emulator", ErrNoRunner, triple)
}

// Run executes binary (built for triple) with args in a fresh directory
// and returns its outcome. A run that exceeds the timeout is an error.
func Run(triple string, binary []byte, args ...string) (Outcome, error) {
	return RunFor(runTimeout, triple, binary, args...)
}

// RunFor is Run with a timeout; exceeding it is ErrTimeout.
func RunFor(timeout time.Duration, triple string, binary []byte, args ...string) (Outcome, error) {
	switch triple {
	case "x86_64-unknown-none-elf":
		return RunFreestandingX86(binary)
	case "bpfel-unknown-none":
		var uargs []uint64
		for _, a := range args {
			v, err := strconv.ParseInt(a, 10, 64)
			if err != nil {
				return Outcome{}, fmt.Errorf("bpfel-unknown-none arg %q: %w", a, err)
			}
			uargs = append(uargs, uint64(v))
		}
		return RunBPF(binary, uargs...)
	}
	var out Outcome
	runner, err := Runner(triple)
	if err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp("", "hilang-run-")
	if err != nil {
		return out, err
	}
	defer os.RemoveAll(dir)
	prog := filepath.Join(dir, "prog")
	if err := os.WriteFile(prog, binary, 0o755); err != nil {
		return out, err
	}
	argv := append(append(append([]string{}, runner...), prog), args...)
	var stdout, stderr bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	for attempt := range 5 {
		stdout.Reset()
		stderr.Reset()
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		cmd.Dir, cmd.Env = dir, []string{}
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err = cmd.Run()
		if !errors.Is(err, syscall.ETXTBSY) || attempt == 4 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if ctx.Err() != nil {
		return out, fmt.Errorf("%s: %w (%s)", triple, ErrTimeout, timeout)
	}
	out.Stdout = stdout.String()
	out.Stderr = stderr.String()
	var exit *exec.ExitError
	switch {
	case err == nil:
	case errors.As(err, &exit):
		out.Exit = exit.ExitCode()
		if ws, ok := exit.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			out.Exit, out.Signal = 128+int(ws.Signal()), ws.Signal().String()
		}
	default:
		return out, err
	}
	if data, err := os.ReadFile(filepath.Join(dir, "hilang.profile")); err == nil {
		out.Profile = data
	} else if !errors.Is(err, os.ErrNotExist) {
		return out, err
	}
	return out, nil
}

// HostTriple is the Linux triple of this machine.
func HostTriple() (string, error) { return compiler.HostTriple(false) }
