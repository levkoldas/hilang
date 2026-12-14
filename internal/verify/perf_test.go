package verify

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"hilang/internal/compiler"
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

func TestPassABAblationAndGates(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	kernels, err := LoadBenchmarks("../../benchmarks")
	if err != nil {
		t.Fatal(err)
	}
	rep, err := RunPassAB(kernels, DefaultABPasses, 3)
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
