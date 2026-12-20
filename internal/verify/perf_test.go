package verify

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"hilang/internal/compiler"
	"hilang/internal/link"
)

func TestComparativePerformanceGates(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	kernels, err := LoadBenchmarks("../../benchmarks")
	if err != nil {
		t.Fatal(err)
	}
	rep, err := RunComparativePerf(kernels, 5)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", FormatBenchstat(rep.Measurements))
	t.Logf("Geometric mean ratios (hilang-custom-O4 / peer; <1.0 means HILANG faster): %+v", rep.GeoRatios)
	if !rep.GatePassed {
		t.Fatalf("comparative performance gate failed: %v", rep.GateFailures)
	}
}

func TestBenchmarkImageIncludesDataButNotBuildID(t *testing.T) {
	image := func(data, id byte) []byte {
		t.Helper()
		o := &link.Object{Name: "main.o", Machine: link.EMX86_64}
		text := o.AddSection(&link.Section{Name: ".text", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec, Data: []byte{0xc3}, Align: 16})
		o.AddSection(&link.Section{Name: ".rodata", Type: link.SHTProgBits, Flags: link.SHFAlloc, Data: []byte{data}, Align: 8})
		o.AddSymbol(link.Symbol{Name: "_start", Section: text, Size: 1, Global: true, Type: link.STTFunc})
		bin, err := link.Link([]*link.Object{o}, link.Options{Entry: "_start", BuildID: []byte{id}})
		if err != nil {
			t.Fatal(err)
		}
		return bin
	}
	base := image(1, 1)
	if same, err := sameBenchmarkImage(base, image(1, 2)); err != nil || !same {
		t.Fatalf("build metadata changed measured code: %v", err)
	}
	if same, err := sameBenchmarkImage(base, image(2, 1)); err != nil || same {
		t.Fatalf("would reuse measurements with different read-only data: %v", err)
	}
}

func TestMedianRuntimePairPreservesMatchedRuns(t *testing.T) {
	pairs := []runtimePair{{100, 160}, {200, 300}, {800, 40}}
	if got := medianRuntimePair(pairs); got != (runtimePair{200, 300}) {
		t.Fatalf("median paired ratio must be 1.5, got %v", got)
	}
	pairs = []runtimePair{{900, 300}, {200, 80}, {100, 900}}
	if got := medianRuntimePair(pairs); got != (runtimePair{200, 80}) {
		t.Fatalf("missed a 2.5x regression: %v", got)
	}
}

func TestBenchmarkRejectsSignalTermination(t *testing.T) {
	if _, _, err := runOnceCPU("/bin/sh", []string{"-c", "kill -TERM $$"}); err == nil {
		t.Fatal("signal termination counted as a benchmark exit code")
	}
}

func TestPassABAblationAndGates(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	kernels, err := LoadBenchmarks("../../benchmarks")
	if err != nil {
		t.Fatal(err)
	}
	rep, err := RunPassAB(kernels)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("opt=4 / opt=0 geomean speedup: %.2fx; helpful passes: %v", rep.Opt4OverOpt0Geo, rep.HelpfulPasses)
	for _, d := range rep.Deltas {
		if d.Disabled == "opt=0" || d.RuntimeDeltaPct >= 3.0 || d.SizeDeltaPct >= 1.0 || d.RuntimeDeltaPct <= -10.0 {
			t.Logf("  %s without %-10s: rt %+5.1f%% (%5.2fms vs %5.2fms) size %+5.1f%% (%dB vs %dB)",
				d.Kernel, d.Disabled, d.RuntimeDeltaPct, float64(d.AblatedNs)/1e6, float64(d.BaselineNs)/1e6,
				d.SizeDeltaPct, d.AblatedBytes, d.BaselineBytes)
		}
	}
	if !rep.GatePassed {
		t.Fatalf("pass A/B ablation gate failed: %v", rep.GateFailures)
	}
}

func BenchmarkKernels(b *testing.B) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		b.Skip("x86-64 Linux host required")
	}
	kernels, err := LoadBenchmarks("../../benchmarks")
	if err != nil {
		b.Fatal(err)
	}
	host, err := HostTriple()
	if err != nil {
		b.Fatal(err)
	}
	tmpDir := b.TempDir()
	for _, k := range kernels {
		src, err := os.ReadFile(k.HIPath)
		if err != nil {
			b.Fatal(err)
		}
		bin, rep, err := compiler.Compile(src, compiler.Options{
			Target: host, TargetCPU: "native", Emit: "elf", Opt: 4, OptSet: true, Solver: "both", SourcePath: k.HIPath,
		})
		if err != nil {
			b.Fatalf("%s: %v (%v)", k.Name, err, rep.Diagnostics)
		}
		binPath := filepath.Join(tmpDir, k.Name)
		if err := os.WriteFile(binPath, bin, 0o755); err != nil {
			b.Fatal(err)
		}
		b.Run(k.Name+"/compile", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := compiler.Compile(src, compiler.Options{
					Target: host, TargetCPU: "native", Emit: "elf", Opt: 4, OptSet: true, Solver: "both", SourcePath: k.HIPath,
				}); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(k.Name+"/run", func(b *testing.B) {
			for b.Loop() {
				if _, _, _, _, err := measureBinary(binPath, k.Args, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
