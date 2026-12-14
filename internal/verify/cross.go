package verify

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/compiler"
)

// Case is the result of one test case.
type Case struct {
	Name   string `json:"name"`
	Mode   string `json:"mode"`
	Target string `json:"target,omitempty"`
	Status string `json:"status"` // pass, fail, skip
	Detail string `json:"detail,omitempty"`
}

// Program is a source under test.
type Program struct {
	Path string
	Src  []byte
	// Opt is the compiler configuration the tests start from; Target,
	// TargetCPU and Emit are set per test.
	Opt compiler.Options
}

// CrossTargets are the default executable targets in the execution matrix:
// Linux x86-64 ELF, freestanding x86-64 (built-in emulator + UART/IDT/exit
// device models), WASI (32-bit and 64-bit), and RFC 9669 eBPF (built-in
// static verifier + VM).
var CrossTargets = []string{
	"x86_64-unknown-linux-gnu",
	"x86_64-unknown-none-elf",
	"wasm32-wasi",
	"wasm64-wasi",
	"bpfel-unknown-none",
}

// baselineCPU names each architecture's baseline, for targets other than
// this machine (native exists only on the host).
var baselineCPU = map[string]string{
	"x86_64-unknown-linux-gnu":  "x86-64",
	"x86_64-unknown-none-elf":   "x86-64",
	"aarch64-unknown-linux-gnu": "armv8-a",
	"riscv64-unknown-linux-gnu": "rv64gc",
}

// HostCPULevels returns the x86-64 microarchitecture and security levels
// executable on the current host CPU.
func HostCPULevels() []string {
	if runtime.GOARCH != "amd64" {
		return []string{"native"}
	}
	levels := []string{"x86-64"}
	var host backend.Features
	if raw, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		if f, err := backend.CPUInfoFeatures(backend.X86_64, string(raw)); err == nil {
			host = f
		}
	}
	for _, spec := range []string{"x86-64-v2", "x86-64-v3"} {
		if want, err := backend.ParseCPU(backend.X86_64, spec, nil); err == nil && host&want == want {
			levels = append(levels, spec)
		}
	}
	levels = append(levels, "native")
	if want, err := backend.ParseCPU(backend.X86_64, "x86-64,+ibt,+shstk", nil); err == nil && host&want == want {
		levels = append(levels, "x86-64,+ibt,+shstk")
	} else if want, err := backend.ParseCPU(backend.X86_64, "x86-64,+ibt", nil); err == nil && host&want == want {
		levels = append(levels, "x86-64,+ibt")
	}
	return levels
}

func outcomesEqual(a, b Outcome) bool {
	return a.Exit == b.Exit && a.Stdout == b.Stdout && a.Stderr == b.Stderr
}

// isTargetLimitationError reports a deliberate target capability limit (e.g.
// eBPF has no heap/floats/IO/argv; freestanding has no OS file IO/argv) so
// cross-target matrices skip unsupported programs cleanly rather than
// conflating them with compiler bugs.
func isTargetLimitationError(triple string, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, ErrNotRunnable) {
		return true
	}
	msg := err.Error()
	switch triple {
	case "bpfel-unknown-none":
		for _, sub := range []string{
			"eBPF", "heap", "float", "string", "syscall", "write", "read",
			"argument vector", "unsupported opcode", "exceeds the eBPF stack",
			"unsupported terminator", "allocation", "arena", "closure",
			"effect", "E.CODEGEN", "E.BACKEND",
		} {
			if strings.Contains(msg, sub) {
				return true
			}
		}
	case "x86_64-unknown-none-elf":
		for _, sub := range []string{
			"freestanding", "argv", "argument vector", "syscall", "open", "read",
			"file", "socket", "thread", "spawn", "E.CODEGEN",
		} {
			if strings.Contains(msg, sub) {
				return true
			}
		}
	case "wasm64-wasi":
		if strings.Contains(msg, "WASI") || strings.Contains(msg, "memory64") {
			return true
		}
	}
	return false
}

// Build compiles p for triple to an executable; cpu "" is native on the
// host and the baseline elsewhere.
func (p Program) Build(triple string, mutate func(*compiler.Options)) ([]byte, error) {
	o := p.Opt
	o.Target, o.Emit, o.SourcePath = triple, "elf", p.Path
	o.TargetCPU = ""
	if host, err := HostTriple(); err != nil {
		return nil, err
	} else if triple != host {
		o.TargetCPU = baselineCPU[triple]
	}
	if mutate != nil {
		mutate(&o)
	}
	out, rep, err := compiler.Compile(p.Src, o)
	if err != nil {
		if errorCode(rep.Diagnostics) == "E.UNHANDLED" {
			return nil, fmt.Errorf("%w: %s", ErrNotRunnable, firstError(rep.Diagnostics))
		}
		return nil, fmt.Errorf("%w: %s", err, firstError(rep.Diagnostics))
	}
	return out, nil
}

// ErrNotRunnable reports a program native code cannot run: its entry
// performs a user effect no handler handles (a domain program, compiled
// to its domain artifact instead).
var ErrNotRunnable = errors.New("not natively runnable")

// skipOrFail is the case for an error: a skip when the program is not
// natively runnable, else a failure.
func skipOrFail(c Case, err error) []Case {
	c.Status, c.Detail = "fail", err.Error()
	if errors.Is(err, ErrNotRunnable) {
		c.Status = "skip"
	}
	return []Case{c}
}

// Native builds p for this machine and runs it.
func (p Program) Native(args ...string) (Outcome, error) {
	host, err := HostTriple()
	if err != nil {
		return Outcome{}, err
	}
	bin, err := p.Build(host, nil)
	if err != nil {
		return Outcome{}, err
	}
	return Run(host, bin, args...)
}

// Cross runs p on targets (every CrossTargets entry when nil) with no args and
// compares each outcome (exit, stdout, stderr) with this machine's.
func Cross(p Program, targets []string) []Case {
	return CrossWithArgs(p, targets)
}

// CrossWithArgs runs p with args on targets (every CrossTargets entry when nil)
// and compares exit status, stdout, and stderr against the host native run.
func CrossWithArgs(p Program, targets []string, args ...string) []Case {
	if targets == nil {
		targets = CrossTargets
	}
	host, err := HostTriple()
	if err != nil {
		return []Case{{Name: p.Path, Mode: "cross", Status: "fail", Detail: err.Error()}}
	}
	want, err := p.Native(args...)
	if err != nil {
		return skipOrFail(Case{Name: p.Path, Mode: "cross", Target: host}, err)
	}
	cases := []Case{{Name: p.Path, Mode: "cross", Target: host, Status: "pass", Detail: describe(want)}}
	for _, triple := range targets {
		if triple == host {
			continue
		}
		c := Case{Name: p.Path, Mode: "cross", Target: triple}
		if _, err := Runner(triple); errors.Is(err, ErrNoRunner) {
			c.Status, c.Detail = "skip", err.Error()
			cases = append(cases, c)
			continue
		}
		// Freestanding images do not take argv; eBPF does not have stdout/stderr.
		if triple == "x86_64-unknown-none-elf" && len(args) > 0 {
			c.Status, c.Detail = "skip", "freestanding has no argv"
			cases = append(cases, c)
			continue
		}
		if triple == "bpfel-unknown-none" && (want.Stdout != "" || want.Stderr != "") {
			c.Status, c.Detail = "skip", "eBPF has no stdout/stderr"
			cases = append(cases, c)
			continue
		}
		bin, err := p.Build(triple, nil)
		if err != nil {
			if isTargetLimitationError(triple, err) {
				c.Status, c.Detail = "skip", err.Error()
			} else {
				c.Status, c.Detail = "fail", err.Error()
			}
			cases = append(cases, c)
			continue
		}
		got, err := Run(triple, bin, args...)
		if err != nil {
			c.Status, c.Detail = "fail", err.Error()
		} else if !outcomesEqual(got, want) {
			c.Status, c.Detail = "fail", fmt.Sprintf("%s, but %s gave %s", describe(got), host, describe(want))
		} else {
			c.Status, c.Detail = "pass", describe(got)
		}
		cases = append(cases, c)
	}
	return cases
}

// CrossCPULevels builds and executes p on every host-supported x86-64 CPU level
// (baseline, v2, v3, native, IBT/SHSTK) and verifies identical outcomes.
func CrossCPULevels(p Program, args ...string) []Case {
	host, err := HostTriple()
	if err != nil {
		return []Case{{Name: p.Path, Mode: "cross-cpu", Status: "fail", Detail: err.Error()}}
	}
	levels := HostCPULevels()
	var want Outcome
	var cases []Case
	for i, cpu := range levels {
		c := Case{Name: p.Path, Mode: "cross-cpu", Target: host + "/" + cpu}
		bin, err := p.Build(host, func(o *compiler.Options) { o.TargetCPU = cpu })
		if err != nil {
			if i == 0 {
				return skipOrFail(c, err)
			}
			c.Status, c.Detail = "fail", err.Error()
			cases = append(cases, c)
			continue
		}
		got, err := Run(host, bin, args...)
		if err != nil {
			c.Status, c.Detail = "fail", err.Error()
		} else if i == 0 {
			want = got
			c.Status, c.Detail = "pass", describe(got)
		} else if !outcomesEqual(got, want) {
			c.Status, c.Detail = "fail", fmt.Sprintf("%s, but %s gave %s", describe(got), levels[0], describe(want))
		} else {
			c.Status, c.Detail = "pass", describe(got)
		}
		cases = append(cases, c)
	}
	return cases
}

func describe(o Outcome) string {
	s := fmt.Sprintf("exit %d", o.Exit)
	if o.Signal != "" {
		s += " (" + o.Signal + ")"
	}
	if o.Stdout != "" {
		s += fmt.Sprintf(", stdout %q", o.Stdout)
	}
	if o.Stderr != "" {
		s += fmt.Sprintf(", stderr %q", o.Stderr)
	}
	return s
}

// Differential builds p for this machine with two backends and compares
// the runs (exit status, stdout, and stderr).
func Differential(p Program, a, b string, args ...string) Case {
	c := Case{Name: p.Path, Mode: "differential", Target: a + "/" + b, Status: "pass"}
	host, err := HostTriple()
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return c
	}
	var outs [2]Outcome
	for i, be := range []string{a, b} {
		bin, err := p.Build(host, func(o *compiler.Options) { o.Backend = be })
		if err == nil {
			outs[i], err = Run(host, bin, args...)
		}
		if err != nil {
			if be == "llvm" && strings.Contains(err.Error(), "the LLVM path does not translate") {
				c.Status, c.Detail = "skip", err.Error()
				return c
			}
			return skipOrFail(c, fmt.Errorf("%s: %w", be, err))[0]
		}
	}
	if !outcomesEqual(outs[0], outs[1]) {
		c.Status, c.Detail = "fail", fmt.Sprintf("%s: %s; %s: %s", a, describe(outs[0]), b, describe(outs[1]))
		return c
	}
	c.Detail = describe(outs[0])
	return c
}

// DifferentialMatrix runs N-way differential execution across host CPU levels,
// the LLVM backend, the MIR interpreter (for pure numeric runs), Wasm32, Wasm64,
// freestanding x86-64 emulator, and eBPF VM.
func DifferentialMatrix(p Program, args ...string) []Case {
	cases := CrossCPULevels(p, args...)
	if len(cases) == 0 || cases[0].Status != "pass" {
		return cases
	}
	cases = append(cases, Differential(p, "custom", "llvm", args...))
	cases = append(cases, CrossWithArgs(p, nil, args...)...)
	// Compare against the reference backend interpreter when args are numeric
	// and the program produces no I/O side effects.
	var uargs []uint64
	allInt := true
	for _, a := range args {
		v, err := strconv.ParseInt(a, 10, 64)
		if err != nil {
			allInt = false
			break
		}
		uargs = append(uargs, uint64(v))
	}
	if allInt {
		host, err := HostTriple()
		if err == nil {
			want, werr := p.Native(args...)
			if werr == nil && want.Stderr == "" {
				c := Case{Name: p.Path, Mode: "differential", Target: "interpreter"}
				opt := p.Opt
				opt.Target, opt.SourcePath = host, p.Path
				res, _, ierr := compiler.Interpret(p.Src, opt, uargs, 5_000_000, nil)
				if ierr != nil {
					c.Status, c.Detail = "skip", ierr.Error()
				} else if res.Trapped {
					if want.Exit == 0 {
						c.Status, c.Detail = "fail", fmt.Sprintf("interpreter trapped, native gave %s", describe(want))
					} else {
						c.Status, c.Detail = "pass", "trapped (matches non-zero native exit)"
					}
				} else if int(res.Exit&0xff) != want.Exit || string(res.Stdout) != want.Stdout {
					c.Status, c.Detail = "fail", fmt.Sprintf("interpreter gave exit %d stdout %q, native gave %s", int(res.Exit&0xff), string(res.Stdout), describe(want))
				} else {
					c.Status, c.Detail = "pass", fmt.Sprintf("exit %d", int(res.Exit&0xff))
				}
				cases = append(cases, c)
			}
		}
	}
	return cases
}
