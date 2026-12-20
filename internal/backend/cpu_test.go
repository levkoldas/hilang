package backend

import (
	"errors"
	"strings"
	"testing"
)

func TestParseCPU(t *testing.T) {
	noNative := func() (Features, error) { return 0, errors.New("no native CPU") }
	host := func() (Features, error) { return featureSet(FeaturePOPCNT, FeatureAVX2, FeatureLSE), nil }
	cases := []struct {
		target Target
		spec   string
		native func() (Features, error)
		want   string
		err    string
	}{
		{X86_64, "x86-64", noNative, "", ""},
		{X86_64, "x86-64-v2", noNative, "popcnt", ""},
		{X86_64, "x86-64-v3", noNative, "popcnt,lzcnt,bmi1,bmi2,avx2", ""},
		{X86_64, "x86-64-v3,-avx2,-bmi2", noNative, "popcnt,lzcnt,bmi1", ""},
		{X86_64, "x86-64,+bmi2", noNative, "bmi2", ""},
		// native keeps only the target architecture's features.
		{X86_64, "native", host, "popcnt,avx2", ""},
		{X86_64, "native,-avx2", host, "popcnt", ""},
		{AArch64, "armv8.1-a", noNative, "lse", ""},
		{AArch64, "armv8-a,+cssc", noNative, "cssc", ""},
		// RVA22U64 and RVA23U64 mandate Zicbop (RISC-V Profiles,
		// "RVA22U64 Mandatory Extensions"; RVA23 Profiles §3.1.1.2), and
		// RVA23U64 the vector extension.
		{RISCV64, "rva22u64", noNative, "zba,zbb,zicbop", ""},
		{RISCV64, "rva23u64,-zba", noNative, "zbb,zicond,zicbop,v", ""},
		{RISCV64, "rv64gc,+v", noNative, "v", ""},
		{X86_64, "native", noNative, "", "no native CPU"},
		{X86_64, "armv8-a", noNative, "", "unknown x86_64 CPU"},
		{AArch64, "armv8-a,+avx2", noNative, "", "unknown aarch64 CPU feature"},
		{X86_64, "x86-64,avx2", noNative, "", "+feature or -feature"},
		{X86_64, "x86-64,+bmi2,", noNative, "", `edit "" must be +feature or -feature`},
		{WASM32, "x86-64", noNative, "", "fixed by the triple"},
	}
	for _, tc := range cases {
		got, err := ParseCPU(tc.target, tc.spec, tc.native)
		switch {
		case tc.err != "" && (err == nil || !strings.Contains(err.Error(), tc.err)):
			t.Errorf("%s %q: error %v, want one containing %q", tc.target, tc.spec, err, tc.err)
		case tc.err == "" && err != nil:
			t.Errorf("%s %q: %v", tc.target, tc.spec, err)
		case tc.err == "" && got.String() != tc.want:
			t.Errorf("%s %q = %q, want %q", tc.target, tc.spec, got, tc.want)
		}
	}
}

func TestCPUInfoFeatures(t *testing.T) {
	cases := []struct {
		target  Target
		cpuinfo string
		want    string
	}{
		// lzcnt is announced as abm; avx alone is not avx2.
		{X86_64, "processor\t: 0\nflags\t\t: fpu sse2 popcnt abm bmi1 avx\nprocessor\t: 1\nflags\t\t: fpu sse2 popcnt abm bmi1 avx\n", "popcnt,lzcnt,bmi1"},
		{X86_64, "model name : flags\nnotflags: avx2\nflags-extra: abm\n\u2003flags\t: popcnt\u00a0avx2\nflags: popcnt", "popcnt"},
		// A big.LITTLE machine: only the features every core has count.
		{AArch64, "processor\t: 0\nFeatures\t: fp asimd atomics cssc\n\nprocessor\t: 1\nFeatures\t: fp asimd atomics\n", "lse"},
		{RISCV64, "processor\t: 0\nhart\t\t: 0\nisa\t\t: rv64imafdcv_zicsr_zba_zbb_zicond\n", "zba,zbb,zicond,v"},
		{RISCV64, "processor\t: 0\nisa\t\t: rv64imafdc_zicsr_zifencei\n", ""},
		{RISCV64, "isa : RV64GC__ZBA_ZBB_ZICOND\nisa : rv64gc_zba_ZICOND", "zba,zicond"},
		// V is a single letter of the base; every hart must have it.
		{RISCV64, "isa : rv64gcv_zba\nisa : rv64imafdcv_zba_zbb", "zba,v"},
		{RISCV64, "isa : rv64gcv_zba\nisa : rv64gc_zba", "zba"},
	}
	for _, tc := range cases {
		got, err := CPUInfoFeatures(tc.target, tc.cpuinfo)
		if err != nil {
			t.Errorf("%s: %v", tc.target, err)
		} else if got.String() != tc.want {
			t.Errorf("%s = %q, want %q", tc.target, got, tc.want)
		}
	}
	if _, err := CPUInfoFeatures(AArch64, "processor\t: 0\nflags\t: popcnt\n"); err == nil {
		t.Error("an x86 cpuinfo resolved AArch64 features")
	}
}

func TestX86ISALevel(t *testing.T) {
	for spec, want := range map[string]int{"x86-64": 1, "x86-64-v2": 2, "x86-64-v3": 3, "x86-64,+bmi2": 3} {
		f, err := ParseCPU(X86_64, spec, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := X86ISALevel(f); got != want {
			t.Errorf("%s: level %d, want %d", spec, got, want)
		}
	}
}
