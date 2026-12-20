package verify

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"
	"sync"

	"hilang/internal/backend"
	"hilang/internal/codegen"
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
	// front, when set, is the front end the builds of p and its copies
	// share (Shared).
	front *sharedFront
}

// sharedFront is the front end of the source last built.
type sharedFront struct {
	mu   sync.Mutex
	src  []byte
	path string
	prog *compiler.Program
}

// Shared is p with one front end shared by the builds of its copies: a
// build of the same source and path under the same front-end options
// compiles only its backend (compiler.Program), with the same output.
func (p Program) Shared() Program {
	if p.front == nil {
		p.front = &sharedFront{}
	}
	return p
}

func (p Program) Checked() (Program, compiler.Report, error) {
	p.Opt.SourcePath = p.Path
	prog, rep, err := compiler.Frontend(p.Src, p.Opt)
	if err != nil {
		return Program{}, rep, err
	}
	p.front = &sharedFront{src: p.Src, path: p.Path, prog: prog}
	return p, rep, nil
}

// compile compiles p.Src under o, through the shared front end if any.
func (p Program) compile(o compiler.Options) ([]byte, compiler.Report, error) {
	f := p.front
	if f == nil {
		return compiler.Compile(p.Src, o)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.prog == nil || f.path != p.Path || !bytes.Equal(f.src, p.Src) {
		prog, rep, err := compiler.Frontend(p.Src, o)
		if err != nil {
			return nil, rep, err
		}
		f.src, f.path, f.prog = p.Src, p.Path, prog
	}
	out, rep, err := f.prog.Backend(o)
	if errors.Is(err, compiler.ErrOtherFrontEnd) {
		return compiler.Compile(p.Src, o)
	}
	return out, rep, err
}

// CrossTargets are the default executable targets in the execution matrix:
// Linux x86-64 ELF, freestanding x86-64 (built-in emulator + UART/IDT/exit
// device models), WASI (32-bit and 64-bit, and wasi-threads under a node
// worker shim), and RFC 9669 eBPF (built-in static verifier + VM).
var CrossTargets = []string{
	"x86_64-unknown-linux-gnu",
	"x86_64-unknown-none-elf",
	"wasm32-wasi",
	"wasm32-wasi-threads",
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

// TargetLimits is the declared feature matrix of the execution targets:
// the capabilities each one does not provide. A program that needs a
// capability its target lacks — the backend reports it as a
// backend.LimitError, or a run needs argv, output or a separate stderr —
// is skipped there, the capability its reason; every other failure to
// build or run it is a failure.
var TargetLimits = map[string][]backend.Capability{
	// Only the eBPF target passes its entry an eBPF program context.
	"x86_64-unknown-linux-gnu": {backend.CapBPFContext},
	// The freestanding image has one console (COM1: stdout and stderr
	// interleave on it) and no operating system: no file system, no
	// threads, no command line.
	"x86_64-unknown-none-elf": {backend.CapArgv, backend.CapStderr, backend.CapFileSystem, backend.CapThreads, backend.CapBPFContext},
	"wasm32-wasi":             {backend.CapBPFContext},
	"wasm32-wasi-threads":     {backend.CapBPFContext},
	"wasm64-wasi":             {backend.CapBPFContext},
	// RFC 9669 eBPF under the Linux verifier's rules: a context pointer
	// instead of argv, no heap, constant pool, floating point, threads,
	// output or operating-system I/O, at most five call arguments, 512
	// bytes of stack along any chain of calls, at most 8 frames and no
	// recursion.
	"bpfel-unknown-none": {
		backend.CapArgv, backend.CapHeap, backend.CapConstantPool, backend.CapFloat, backend.CapThreads,
		backend.CapOutput, backend.CapFileSystem, backend.CapWideCalls, backend.CapLargeFrames, backend.CapRecursion, backend.CapDeepCalls,
	},
}

// lacks reports whether triple's declared feature matrix lacks c.
func lacks(triple string, c backend.Capability) bool {
	return slices.Contains(TargetLimits[triple], c)
}

// runLimit is the declared limit of triple that a run with args whose
// native outcome is want needs, if any.
func runLimit(triple string, want Outcome, args []string) (backend.Capability, bool) {
	switch {
	case len(args) > 0 && lacks(triple, backend.CapArgv):
		return backend.CapArgv, true
	case (want.Stdout != "" || want.Stderr != "") && lacks(triple, backend.CapOutput):
		return backend.CapOutput, true
	case want.Stderr != "" && lacks(triple, backend.CapStderr):
		return backend.CapStderr, true
	}
	return "", false
}

// buildFailure is the case for a failure to build p for triple: a skip
// when the program is not natively runnable or err is a limit triple
// declares, else a failure.
func buildFailure(c Case, triple string, err error) Case {
	if missing, ok := backend.Limit(err); ok && lacks(triple, missing) {
		c.Status, c.Detail = "skip", fmt.Sprintf("%s declares no %s: %v", triple, missing, err)
		return c
	}
	return skipOrFail(c, err)[0]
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
	out, rep, err := p.compile(o)
	if err != nil {
		if d, ok := firstErrorDiagnostic(rep.Diagnostics); ok && d.Code == "E.UNHANDLED" {
			return nil, fmt.Errorf("%w: %s", ErrNotRunnable, d)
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

// bpfTriple is the eBPF target.
const bpfTriple = "bpfel-unknown-none"

// bpfOnly reports that building p failed because its entry takes an eBPF
// program context: such a program runs only on the eBPF target, so its
// reference outcome is its eBPF VM run (with a zeroed context and an
// empty packet), checked against its .golden sidecar.
func bpfOnly(err error) bool {
	missing, ok := backend.Limit(err)
	return ok && missing == backend.CapBPFContext
}

// BPF builds p for the eBPF target and runs it in the eBPF VM.
func (p Program) BPF(args ...string) (Outcome, error) {
	bin, err := p.Build(bpfTriple, nil)
	if err != nil {
		return Outcome{}, err
	}
	return Run(bpfTriple, bin, args...)
}

// Cross runs p on targets (every CrossTargets entry when nil) with no args and
// compares each outcome (exit, stdout, stderr) with this machine's.
func Cross(p Program, targets []string) []Case {
	return CrossWithArgs(p, targets)
}

// CrossWithArgs runs p with args on targets (every CrossTargets entry when nil)
// and compares exit status, stdout, and stderr against the host native run.
// An eBPF-only program runs on the eBPF target alone, against its .golden.
func CrossWithArgs(p Program, targets []string, args ...string) []Case {
	p = p.Shared()
	if targets == nil {
		targets = CrossTargets
	}
	host, err := HostTriple()
	if err != nil {
		return []Case{{Name: p.Path, Mode: "cross", Status: "fail", Detail: err.Error()}}
	}
	want, err := p.Native(args...)
	if bpfOnly(err) {
		return []Case{p.crossBPFOnly(targets, args)}
	}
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
		if missing, ok := runLimit(triple, want, args); ok {
			c.Status, c.Detail = "skip", fmt.Sprintf("%s declares no %s, which this run needs", triple, missing)
			cases = append(cases, c)
			continue
		}
		bin, err := p.Build(triple, nil)
		if err != nil {
			cases = append(cases, buildFailure(c, triple, err))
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

// crossBPFOnly runs the eBPF-only program p in the eBPF VM and compares
// its outcome with its .golden sidecar.
func (p Program) crossBPFOnly(targets, args []string) Case {
	c := Case{Name: p.Path, Mode: "cross", Target: bpfTriple}
	switch {
	case !slices.Contains(targets, bpfTriple):
		c.Status, c.Detail = "skip", "its entry takes an eBPF program context, and "+bpfTriple+" is not among the targets"
		return c
	case len(args) > 0:
		c.Status, c.Detail = "skip", fmt.Sprintf("%s declares no %s, which this run needs", bpfTriple, backend.CapArgv)
		return c
	}
	want, err := readGolden(p.Path)
	if err != nil {
		c.Status, c.Detail = "fail", fmt.Sprintf("an eBPF-only program is checked against its golden outcome: %v", err)
		return c
	}
	got, err := p.BPF()
	switch {
	case err != nil:
		c.Status, c.Detail = "fail", err.Error()
	case got.Exit != want.Exit || got.Stdout != want.Stdout:
		c.Status, c.Detail = "fail", fmt.Sprintf("%s, golden %s", describe(got), describe(want))
	default:
		c.Status, c.Detail = "pass", describe(got)
	}
	return c
}

// CrossCPULevels builds and executes p on every host-supported x86-64 CPU level
// (baseline, v2, v3, native, IBT/SHSTK) and verifies identical outcomes.
func CrossCPULevels(p Program, args ...string) []Case {
	p = p.Shared()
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
	p = p.Shared()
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
			var untranslated *codegen.UntranslatedError
			if be == "llvm" && errors.As(err, &untranslated) {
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
	p = p.Shared()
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
