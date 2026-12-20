package verify

import (
	"bytes"
	"cmp"
	"debug/elf"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"hilang/internal/codegen"
	"hilang/internal/compiler"
)

const abSamples = 11

var abPasses = []string{
	"aegraph", "cfg", "sccp", "ranges", "memory", "indvars",
	"unroll", "vectorize", "inline", "superopt", "schedule", "dce",
}

// BenchKernel is a matched benchmark available in HILANG and optionally C and Rust.
type BenchKernel struct {
	Name   string
	HIPath string
	CPath  string
	RSPath string
	Args   []string
}

// LoadBenchmarks loads all *.hi benchmark kernels from dir, pairing each with
// matching *.c and *.rs implementations when present.
func LoadBenchmarks(dir string) ([]BenchKernel, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []BenchKernel
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".hi") {
			continue
		}
		name := strings.TrimSuffix(e.Name(), ".hi")
		k := BenchKernel{
			Name:   name,
			HIPath: filepath.Join(dir, e.Name()),
			Args:   []string{"3"},
		}
		cPath := filepath.Join(dir, name+".c")
		if _, err := os.Stat(cPath); err == nil {
			k.CPath = cPath
		}
		rsPath := filepath.Join(dir, name+".rs")
		if _, err := os.Stat(rsPath); err == nil {
			k.RSPath = rsPath
		}
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	if len(out) == 0 {
		return nil, fmt.Errorf("no *.hi benchmark kernels found in %s", dir)
	}
	return out, nil
}

// Measurement records compile-time, code-size, and execution-time statistics
// for one (kernel, variant) build.
type Measurement struct {
	Kernel     string  `json:"kernel"`
	Variant    string  `json:"variant"`
	Exit       int     `json:"exit"`
	CompileMs  float64 `json:"compile_ms"`
	TextBytes  int     `json:"text_bytes"`
	MedianNs   int64   `json:"median_ns"`
	MinNs      int64   `json:"min_ns"`
	MaxNs      int64   `json:"max_ns"`
	Samples    int     `json:"samples"`
	Skipped    bool    `json:"skipped,omitempty"`
	SkipReason string  `json:"skip_reason,omitempty"`
}

// ABDelta compares a variant with one pass disabled (or --opt=0) against the
// full --opt=4 baseline. Positive RuntimeDeltaPct / SizeDeltaPct means the
// full --opt=4 baseline was faster / smaller (the pass helped).
type ABDelta struct {
	Kernel          string  `json:"kernel"`
	Disabled        string  `json:"disabled"`
	BaselineNs      int64   `json:"baseline_ns"`
	AblatedNs       int64   `json:"ablated_ns"`
	RuntimeDeltaPct float64 `json:"runtime_delta_pct"`
	BaselineBytes   int     `json:"baseline_bytes"`
	AblatedBytes    int     `json:"ablated_bytes"`
	SizeDeltaPct    float64 `json:"size_delta_pct"`
	ExitMatch       bool    `json:"exit_match"`
}

// ABReport summarizes a per-pass A/B ablation run and its gate verdicts.
type ABReport struct {
	Baselines       []Measurement `json:"baselines"`
	Deltas          []ABDelta     `json:"deltas"`
	Opt4OverOpt0Geo float64       `json:"opt4_over_opt0_geomean_speedup"`
	HelpfulPasses   []string      `json:"helpful_passes"`
	GatePassed      bool          `json:"gate_passed"`
	GateFailures    []string      `json:"gate_failures,omitempty"`
}

// PerfReport summarizes comparative benchmarks against clang, gcc, rustc, and
// HILANG's LLVM backend, plus gate verdicts.
type PerfReport struct {
	Measurements []Measurement      `json:"measurements"`
	GeoRatios    map[string]float64 `json:"hilang_o4_vs_compiler_geomean_ratio"` // <1.0 means HILANG is faster
	GatePassed   bool               `json:"gate_passed"`
	GateFailures []string           `json:"gate_failures,omitempty"`
}

// ELFTextSize returns the byte size of an ELF binary's .text section.
func ELFTextSize(elfBytes []byte) int {
	f, err := elf.NewFile(bytes.NewReader(elfBytes))
	if err != nil {
		return 0
	}
	if s := f.Section(".text"); s != nil {
		return int(s.Size)
	}
	return 0
}

// ELFFunctionSizes returns a map of global function symbol names to byte sizes.
func ELFFunctionSizes(elfBytes []byte) map[string]uint64 {
	f, err := elf.NewFile(bytes.NewReader(elfBytes))
	if err != nil {
		return nil
	}
	syms, err := f.Symbols()
	if err != nil {
		return nil
	}
	out := make(map[string]uint64)
	for _, s := range syms {
		if elf.ST_TYPE(s.Info) == elf.STT_FUNC && s.Size > 0 {
			out[s.Name] = s.Size
		}
	}
	return out
}

func runOnceCPU(binPath string, args []string) (int, int64, error) {
	start := time.Now()
	cmd := exec.Command(binPath, args...)
	err := cmd.Run()
	wall := time.Since(start).Nanoseconds()
	elapsed := wall
	if cmd.ProcessState != nil {
		if cpu := (cmd.ProcessState.UserTime() + cmd.ProcessState.SystemTime()).Nanoseconds(); cpu > 0 {
			elapsed = cpu
		}
	}
	if err == nil {
		return 0, elapsed, nil
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) && ee.Exited() {
		return ee.ExitCode(), elapsed, nil
	}
	return 0, elapsed, err
}

func measureBinary(binPath string, args []string, samples int) (exit int, med, minV, maxV int64, err error) {
	if samples < 1 {
		samples = 5
	}
	wantExit, _, err := runOnceCPU(binPath, args)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	times := make([]int64, 0, samples)
	for range samples {
		code, ns, err := runOnceCPU(binPath, args)
		if err != nil {
			return 0, 0, 0, 0, err
		}
		if code != wantExit {
			return 0, 0, 0, 0, fmt.Errorf("nondeterministic exit code: got %d, first run gave %d", code, wantExit)
		}
		times = append(times, ns)
	}
	slices.Sort(times)
	return wantExit, times[len(times)/2], times[0], times[len(times)-1], nil
}

type runtimePair struct {
	base, ablated int64
}

func medianRuntimePair(pairs []runtimePair) runtimePair {
	slices.SortFunc(pairs, func(a, b runtimePair) int {
		return cmp.Compare(float64(a.ablated)/float64(a.base), float64(b.ablated)/float64(b.base))
	})
	return pairs[len(pairs)/2]
}

func measurePaired(basePath, abPath string, args []string) (int, int, runtimePair, error) {
	paths := [2]string{basePath, abPath}
	var exits [2]int
	for i, path := range paths {
		code, _, err := runOnceCPU(path, args)
		if err != nil {
			return 0, 0, runtimePair{}, err
		}
		exits[i] = code
	}
	var pairs [abSamples]runtimePair
	for i := range pairs {
		var times [2]int64
		for j := range paths {
			index := (i + j) % 2
			code, ns, err := runOnceCPU(paths[index], args)
			if err != nil {
				return 0, 0, runtimePair{}, err
			}
			if code != exits[index] {
				return 0, 0, runtimePair{}, fmt.Errorf("%s: nondeterministic exit code: got %d, first run gave %d", paths[index], code, exits[index])
			}
			times[index] = ns
		}
		pairs[i] = runtimePair{base: times[0], ablated: times[1]}
	}
	return exits[0], exits[1], medianRuntimePair(pairs[:]), nil
}

func buildAndMeasureHilang(b benchProgram, variant string, opt compiler.Options, samples int, tmpDir string) (Measurement, []byte, error) {
	k := b.k
	m := Measurement{Kernel: k.Name, Variant: variant, Samples: samples}
	bin, ms, err := b.build(variant, opt)
	m.CompileMs = ms
	if err != nil {
		if untranslated := (*codegen.UntranslatedError)(nil); opt.Backend == "llvm" && errors.As(err, &untranslated) {
			m.Skipped = true
			m.SkipReason = err.Error()
			return m, nil, nil
		}
		return m, nil, err
	}
	m.TextBytes = ELFTextSize(bin)
	binPath := filepath.Join(tmpDir, fmt.Sprintf("%s-%s", k.Name, sanitizeName(variant)))
	if err := os.WriteFile(binPath, bin, 0o755); err != nil {
		return m, nil, err
	}
	exit, med, minV, maxV, err := measureBinary(binPath, k.Args, samples)
	if err != nil {
		return m, nil, err
	}
	m.Exit, m.MedianNs, m.MinNs, m.MaxNs = exit, med, minV, maxV
	return m, bin, nil
}

// benchProgram is a kernel through the compiler's front end, which every
// variant built from it shares; frontMs is the front end's time.
type benchProgram struct {
	k       BenchKernel
	prog    *compiler.Program
	frontMs float64
}

// hostOptions are opt for a native build of k: this machine, its CPU, an
// executable, and both solvers unless opt names one.
func hostOptions(k BenchKernel, opt compiler.Options) (compiler.Options, error) {
	host, err := HostTriple()
	if err != nil {
		return opt, err
	}
	opt.Target, opt.TargetCPU, opt.Emit, opt.SourcePath = host, "native", "elf", k.HIPath
	if opt.Solver == "" {
		opt.Solver = "both"
	}
	return opt, nil
}

// frontendOf runs the front end on k's source.
func frontendOf(k BenchKernel) (benchProgram, error) {
	b := benchProgram{k: k}
	src, err := os.ReadFile(k.HIPath)
	if err != nil {
		return b, err
	}
	opt, err := hostOptions(k, compiler.Options{})
	if err != nil {
		return b, err
	}
	start := time.Now()
	prog, rep, err := compiler.Frontend(src, opt)
	b.frontMs = float64(time.Since(start).Nanoseconds()) / 1e6
	if err != nil {
		return b, fmt.Errorf("%s: %w: %s", k.Name, err, firstError(rep.Diagnostics))
	}
	b.prog = prog
	return b, nil
}

// build compiles the variant opt of b's kernel to an executable. Its
// compile time is the shared front end's and its backend's.
func (b benchProgram) build(variant string, opt compiler.Options) ([]byte, float64, error) {
	opt, err := hostOptions(b.k, opt)
	if err != nil {
		return nil, 0, err
	}
	start := time.Now()
	bin, rep, err := b.prog.Backend(opt)
	ms := b.frontMs + float64(time.Since(start).Nanoseconds())/1e6
	if err != nil {
		return nil, ms, fmt.Errorf("%s (%s): %w: %s", b.k.Name, variant, err, firstError(rep.Diagnostics))
	}
	return bin, ms, nil
}

func buildAndMeasureExternal(k BenchKernel, variant, compilerBin string, buildArgs []string, samples int, tmpDir string) (Measurement, error) {
	m := Measurement{Kernel: k.Name, Variant: variant, Samples: samples}
	path, err := exec.LookPath(compilerBin)
	if err != nil {
		m.Skipped = true
		m.SkipReason = compilerBin + " not installed"
		return m, nil
	}
	outPath := filepath.Join(tmpDir, fmt.Sprintf("%s-%s", k.Name, sanitizeName(variant)))
	args := make([]string, 0, len(buildArgs)+2)
	for _, a := range buildArgs {
		args = append(args, strings.ReplaceAll(a, "$OUT", outPath))
	}
	start := time.Now()
	cmd := exec.Command(path, args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return m, fmt.Errorf("%s (%s): %w: %s", k.Name, variant, err, strings.TrimSpace(string(out)))
	}
	m.CompileMs = float64(time.Since(start).Nanoseconds()) / 1e6
	raw, err := os.ReadFile(outPath)
	if err != nil {
		return m, err
	}
	m.TextBytes = ELFTextSize(raw)
	exit, med, minV, maxV, err := measureBinary(outPath, k.Args, samples)
	if err != nil {
		return m, err
	}
	m.Exit, m.MedianNs, m.MinNs, m.MaxNs = exit, med, minV, maxV
	return m, nil
}

func sanitizeName(s string) string {
	r := strings.NewReplacer("/", "_", " ", "_", "=", "_", ":", "_")
	return r.Replace(s)
}

func sameBenchmarkImage(a, b []byte) (bool, error) {
	if bytes.Equal(a, b) {
		return true, nil
	}
	x, err := elf.NewFile(bytes.NewReader(a))
	if err != nil {
		return false, err
	}
	y, err := elf.NewFile(bytes.NewReader(b))
	if err != nil {
		return false, err
	}
	if x.FileHeader != y.FileHeader || len(x.Sections) != len(y.Sections) || !slices.EqualFunc(x.Progs, y.Progs, func(p, q *elf.Prog) bool {
		return p.ProgHeader == q.ProgHeader
	}) {
		return false, nil
	}
	for i, s := range x.Sections {
		t := y.Sections[i]
		if (s.Flags|t.Flags)&elf.SHF_ALLOC == 0 {
			continue
		}
		if s.SectionHeader != t.SectionHeader {
			return false, nil
		}
		if s.Type == elf.SHT_NOBITS {
			continue
		}
		size := uint64(min(len(a), len(b)))
		if s.Offset > size || s.FileSize > size-s.Offset {
			return false, fmt.Errorf("benchmark section %s exceeds file bounds", s.Name)
		}
		end := s.Offset + s.FileSize
		if !bytes.Equal(a[s.Offset:end], b[s.Offset:end]) {
			return false, nil
		}
	}
	return true, nil
}

func RunPassAB(kernels []BenchKernel) (ABReport, error) {
	tmpDir, err := os.MkdirTemp("", "hilang-ab-")
	if err != nil {
		return ABReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	var rep ABReport
	helpful := map[string]bool{}
	var opt0Ratios []float64

	for _, k := range kernels {
		front, err := frontendOf(k)
		if err != nil {
			return rep, err
		}
		base, baseBin, err := buildAndMeasureHilang(front, "opt=4", compiler.Options{Opt: 4, OptSet: true}, abSamples, tmpDir)
		if err != nil {
			return rep, err
		}
		basePath := filepath.Join(tmpDir, fmt.Sprintf("%s-%s", k.Name, sanitizeName("opt=4")))
		rep.Baselines = append(rep.Baselines, base)

		ablate := func(variant string, opt compiler.Options) (Measurement, Measurement, error) {
			m := Measurement{Kernel: k.Name, Variant: variant, Samples: abSamples}
			abBin, ms, err := front.build(variant, opt)
			m.CompileMs = ms
			if err != nil {
				return base, m, err
			}
			same, err := sameBenchmarkImage(baseBin, abBin)
			if err != nil {
				return base, m, fmt.Errorf("%s (%s): %w", k.Name, variant, err)
			}
			if same {
				return base, base, nil
			}
			m.TextBytes = ELFTextSize(abBin)
			abPath := filepath.Join(tmpDir, fmt.Sprintf("%s-%s", k.Name, sanitizeName(variant)))
			if err := os.WriteFile(abPath, abBin, 0o755); err != nil {
				return base, m, err
			}
			exitA, exitB, pair, err := measurePaired(basePath, abPath, k.Args)
			if err != nil {
				return base, m, err
			}
			if exitA != base.Exit {
				return base, m, fmt.Errorf("%s: baseline exit changed from %d to %d", k.Name, base.Exit, exitA)
			}
			pairBase := base
			pairBase.MedianNs = pair.base
			m.Exit, m.MedianNs = exitB, pair.ablated
			return pairBase, m, nil
		}

		// Compare --opt=0 against --opt=4 (paired interleaved).
		pairBase0, o0, err := ablate("opt=0", compiler.Options{Opt: 0, OptSet: true})
		if err != nil {
			return rep, err
		}
		d0 := makeABDelta(k.Name, "opt=0", pairBase0, o0)
		rep.Deltas = append(rep.Deltas, d0)
		if !d0.ExitMatch {
			rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("%s: opt=0 exit %d != opt=4 exit %d", k.Name, o0.Exit, pairBase0.Exit))
		}
		if pairBase0.MedianNs > 0 && o0.MedianNs > 0 {
			opt0Ratios = append(opt0Ratios, float64(o0.MedianNs)/float64(pairBase0.MedianNs))
		}

		// Individually ablate each backend optimization pass (paired interleaved).
		for _, stage := range abPasses {
			pairBase, ab, err := ablate("no-"+stage, compiler.Options{
				Opt:           4,
				OptSet:        true,
				DisableStages: []string{stage},
			})
			if err != nil {
				return rep, err
			}
			d := makeABDelta(k.Name, stage, pairBase, ab)
			rep.Deltas = append(rep.Deltas, d)
			if !d.ExitMatch {
				rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("%s: disabling %s changed exit code (%d vs %d)", k.Name, stage, ab.Exit, pairBase.Exit))
			}
			if d.RuntimeDeltaPct >= 3.0 || d.SizeDeltaPct >= 1.0 {
				helpful[stage] = true
			}
			// Guard against any single pass causing >2.0x slowdown vs disabled.
			if pairBase.MedianNs > 0 && ab.MedianNs > 0 && float64(pairBase.MedianNs)/float64(ab.MedianNs) > 2.0 {
				rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("%s: pass %s regressed runtime by %.2fx (enabled %dns vs disabled %dns)",
					k.Name, stage, float64(pairBase.MedianNs)/float64(ab.MedianNs), pairBase.MedianNs, ab.MedianNs))
			}
		}
	}

	rep.Opt4OverOpt0Geo = geoMean(opt0Ratios)
	for p := range helpful {
		rep.HelpfulPasses = append(rep.HelpfulPasses, p)
	}
	sort.Strings(rep.HelpfulPasses)

	// Performance gates on A/B suite:
	if rep.Opt4OverOpt0Geo < 1.10 {
		rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("opt=4 geomean speedup over opt=0 is %.2fx (gate >= 1.10x)", rep.Opt4OverOpt0Geo))
	}
	if len(rep.HelpfulPasses) == 0 {
		rep.GateFailures = append(rep.GateFailures, "no individual backend pass produced measurable runtime (>=3%) or code-size (>=1%) improvement")
	}
	rep.GatePassed = len(rep.GateFailures) == 0
	return rep, nil
}

func makeABDelta(kernel, disabled string, base, ab Measurement) ABDelta {
	var rtPct, szPct float64
	if base.MedianNs > 0 {
		rtPct = 100.0 * float64(ab.MedianNs-base.MedianNs) / float64(base.MedianNs)
	}
	if base.TextBytes > 0 {
		szPct = 100.0 * float64(ab.TextBytes-base.TextBytes) / float64(base.TextBytes)
	}
	return ABDelta{
		Kernel:          kernel,
		Disabled:        disabled,
		BaselineNs:      base.MedianNs,
		AblatedNs:       ab.MedianNs,
		RuntimeDeltaPct: rtPct,
		BaselineBytes:   base.TextBytes,
		AblatedBytes:    ab.TextBytes,
		SizeDeltaPct:    szPct,
		ExitMatch:       base.Exit == ab.Exit,
	}
}

// RunComparativePerf benchmarks HILANG (--opt=4, --opt=0, --backend=llvm) against
// clang -O3, gcc -O3, and rustc -O3, verifying identical exit codes and
// enforcing geometric-mean performance gates.
func RunComparativePerf(kernels []BenchKernel, samples int) (PerfReport, error) {
	if samples < 1 {
		samples = 5
	}
	tmpDir, err := os.MkdirTemp("", "hilang-perf-")
	if err != nil {
		return PerfReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	rep := PerfReport{GeoRatios: make(map[string]float64)}
	ratiosByComp := map[string][]float64{}

	for _, k := range kernels {
		front, err := frontendOf(k)
		if err != nil {
			return rep, err
		}
		o4, _, err := buildAndMeasureHilang(front, "hilang-custom-O4", compiler.Options{Opt: 4, OptSet: true}, samples, tmpDir)
		if err != nil {
			return rep, err
		}
		rep.Measurements = append(rep.Measurements, o4)

		o0, _, err := buildAndMeasureHilang(front, "hilang-custom-O0", compiler.Options{Opt: 0, OptSet: true}, samples, tmpDir)
		if err != nil {
			return rep, err
		}
		rep.Measurements = append(rep.Measurements, o0)

		llvmM, _, err := buildAndMeasureHilang(front, "hilang-llvm-O4", compiler.Options{Opt: 4, OptSet: true, Backend: "llvm"}, samples, tmpDir)
		if err != nil {
			return rep, err
		}
		rep.Measurements = append(rep.Measurements, llvmM)

		peers := []Measurement{o0, llvmM}
		if k.CPath != "" {
			cm, err := buildAndMeasureExternal(k, "clang-O3", "clang", []string{"-O3", "-march=native", k.CPath, "-o", "$OUT"}, samples, tmpDir)
			if err != nil {
				return rep, err
			}
			rep.Measurements = append(rep.Measurements, cm)
			peers = append(peers, cm)

			gm, err := buildAndMeasureExternal(k, "gcc-O3", "gcc", []string{"-O3", "-march=native", k.CPath, "-o", "$OUT"}, samples, tmpDir)
			if err != nil {
				return rep, err
			}
			rep.Measurements = append(rep.Measurements, gm)
			peers = append(peers, gm)
		}
		if k.RSPath != "" {
			rm, err := buildAndMeasureExternal(k, "rustc-O3", "rustc", []string{"-C", "opt-level=3", "-C", "target-cpu=native", k.RSPath, "-o", "$OUT"}, samples, tmpDir)
			if err != nil {
				return rep, err
			}
			rep.Measurements = append(rep.Measurements, rm)
			peers = append(peers, rm)
		}

		for _, peer := range peers {
			if peer.Skipped {
				continue
			}
			if peer.Exit != o4.Exit {
				rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("%s: semantic mismatch: hilang-custom-O4 exit %d != %s exit %d",
					k.Name, o4.Exit, peer.Variant, peer.Exit))
			}
			if peer.MedianNs > 0 && o4.MedianNs > 0 {
				ratiosByComp[peer.Variant] = append(ratiosByComp[peer.Variant], float64(o4.MedianNs)/float64(peer.MedianNs))
			}
		}
	}

	for comp, rs := range ratiosByComp {
		rep.GeoRatios[comp] = geoMean(rs)
	}

	// Gate 1: HILANG --opt=4 must beat HILANG --opt=0 (ratio < 0.90 => speedup > 1.11x).
	if r, ok := rep.GeoRatios["hilang-custom-O0"]; ok && r > 0.90 {
		rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("hilang-custom-O4/hilang-custom-O0 geomean ratio %.2fx exceeds 0.90x gate", r))
	}
	// Gate 2: HILANG --opt=4 must stay within 4.0x geomean of mature optimizing compilers
	// (clang -O3, gcc -O3, rustc -O3, hilang-llvm-O4).
	for _, peer := range []string{"clang-O3", "gcc-O3", "rustc-O3", "hilang-llvm-O4"} {
		if r, ok := rep.GeoRatios[peer]; ok && r > 4.0 {
			rep.GateFailures = append(rep.GateFailures, fmt.Sprintf("hilang-custom-O4/%s geomean ratio %.2fx exceeds 4.0x regression gate", peer, r))
		}
	}

	rep.GatePassed = len(rep.GateFailures) == 0
	return rep, nil
}

// FormatBenchstat formats measurements in standard Go testing.B / benchstat syntax.
func FormatBenchstat(ms []Measurement) string {
	var b strings.Builder
	for _, m := range ms {
		if m.Skipped {
			continue
		}
		fmt.Fprintf(&b, "Benchmark%s/%s\t%d\t%d ns/op\t%d text-bytes/op\t%.2f compile-ms/op\n",
			m.Kernel, m.Variant, m.Samples, m.MedianNs, m.TextBytes, m.CompileMs)
	}
	return b.String()
}

func geoMean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var sum float64
	for _, x := range xs {
		if x <= 0 {
			continue
		}
		sum += math.Log(x)
	}
	return math.Exp(sum / float64(len(xs)))
}

// PerfCases runs the comparative performance gate suite and returns verify.Cases.
func PerfCases(benchDir string, samples int) []Case {
	kernels, err := LoadBenchmarks(benchDir)
	if err != nil {
		return []Case{{Name: benchDir, Mode: "perf", Status: "fail", Detail: err.Error()}}
	}
	rep, err := RunComparativePerf(kernels, samples)
	if err != nil {
		return []Case{{Name: benchDir, Mode: "perf", Status: "fail", Detail: err.Error()}}
	}
	var cases []Case
	for _, m := range rep.Measurements {
		c := Case{Name: m.Kernel, Mode: "perf", Target: m.Variant}
		if m.Skipped {
			c.Status, c.Detail = "skip", m.SkipReason
		} else {
			c.Status = "pass"
			c.Detail = fmt.Sprintf("median=%.2fms text=%dB compile=%.1fms exit=%d", float64(m.MedianNs)/1e6, m.TextBytes, m.CompileMs, m.Exit)
		}
		cases = append(cases, c)
	}
	if !rep.GatePassed {
		for _, f := range rep.GateFailures {
			cases = append(cases, Case{Name: benchDir, Mode: "perf", Target: "gate", Status: "fail", Detail: f})
		}
	} else {
		var parts []string
		for _, k := range slices.Sorted(func(yield func(string) bool) {
			for k := range rep.GeoRatios {
				if !yield(k) {
					return
				}
			}
		}) {
			parts = append(parts, fmt.Sprintf("vs %s=%.2fx", k, rep.GeoRatios[k]))
		}
		cases = append(cases, Case{Name: benchDir, Mode: "perf", Target: "gate", Status: "pass", Detail: strings.Join(parts, ", ")})
	}
	return cases
}

// ABCases runs per-pass A/B ablation across benchDir and returns verify.Cases.
func ABCases(benchDir string) []Case {
	kernels, err := LoadBenchmarks(benchDir)
	if err != nil {
		return []Case{{Name: benchDir, Mode: "ab", Status: "fail", Detail: err.Error()}}
	}
	rep, err := RunPassAB(kernels)
	if err != nil {
		return []Case{{Name: benchDir, Mode: "ab", Status: "fail", Detail: err.Error()}}
	}
	var cases []Case
	for _, d := range rep.Deltas {
		c := Case{Name: d.Kernel, Mode: "ab", Target: "disable:" + d.Disabled, Status: "pass"}
		if !d.ExitMatch {
			c.Status = "fail"
		}
		c.Detail = fmt.Sprintf("rt_delta=%+.1f%% size_delta=%+.1f%% (base=%.2fms/%dB vs ablated=%.2fms/%dB)",
			d.RuntimeDeltaPct, d.SizeDeltaPct, float64(d.BaselineNs)/1e6, d.BaselineBytes, float64(d.AblatedNs)/1e6, d.AblatedBytes)
		cases = append(cases, c)
	}
	if !rep.GatePassed {
		for _, f := range rep.GateFailures {
			cases = append(cases, Case{Name: benchDir, Mode: "ab", Target: "gate", Status: "fail", Detail: f})
		}
	} else {
		cases = append(cases, Case{
			Name:   benchDir,
			Mode:   "ab",
			Target: "gate",
			Status: "pass",
			Detail: fmt.Sprintf("opt4/opt0=%.2fx helpful_passes=%v", rep.Opt4OverOpt0Geo, rep.HelpfulPasses),
		})
	}
	return cases
}
