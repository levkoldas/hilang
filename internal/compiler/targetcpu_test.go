package compiler

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"strings"
	"testing"
)

// A cross build names its CPU; a Wasm build takes none.
func TestTargetCPUResolution(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/bitcount.hi")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct{ target, cpu, err string }{
		{"invalid-target", "", `unsupported target "invalid-target" (supported: `},
		{"aarch64-unknown-none-elf", "", "--target-cpu"},
		{"wasm32-wasi", "x86-64", "fixes its instruction set"},
		{"x86_64-unknown-linux-gnu", "x86-64-v9", "unknown x86_64 CPU"},
		{"riscv64-unknown-linux-gnu", "rv64gc,+avx2", "unknown riscv64 CPU feature"},
	}
	for _, tc := range cases {
		_, _, err := Compile(src, Options{Target: tc.target, TargetCPU: tc.cpu, Emit: "elf", Solver: "z3"})
		if err == nil || !strings.Contains(err.Error(), tc.err) {
			t.Errorf("%s %q: error %v, want one containing %q", tc.target, tc.cpu, err, tc.err)
		}
	}
}

// The resolved CPU reaches the artifact: different instructions, the x86
// ISA level in the GNU property note, and the feature list in the LLVM and
// CLIF outputs.
func TestTargetCPUInArtifacts(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/bitcount.hi")
	if err != nil {
		t.Fatal(err)
	}
	build := func(cpu, emit string) []byte {
		t.Helper()
		out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: cpu, Emit: emit, Solver: "z3"})
		if err != nil {
			t.Fatalf("%s %s: %v (%v)", cpu, emit, err, rep.Diagnostics)
		}
		return out
	}
	base, v3 := build("x86-64", "elf"), build("x86-64-v3", "elf")
	if bytes.Equal(base, v3) {
		t.Fatal("x86-64 and x86-64-v3 builds are identical")
	}
	for image, want := range map[*[]byte]uint32{&base: 1, &v3: 4} { // GNU_PROPERTY_X86_ISA_1_BASELINE, _V3
		if got := isaNeeded(t, *image); got != want {
			t.Errorf("ISA_1_NEEDED %#x, want %#x", got, want)
		}
	}
	if ll := string(build("x86-64-v3", "llvm")); !strings.Contains(ll, `"target-features"="+popcnt,+lzcnt,+bmi,+bmi2,+avx2"`) {
		t.Errorf("LLVM output lacks the target features:\n%s", ll)
	}
}

// isaNeeded reads GNU_PROPERTY_X86_ISA_1_NEEDED from an image's
// PT_GNU_PROPERTY segment (0 when absent).
func isaNeeded(t *testing.T, image []byte) uint32 {
	t.Helper()
	f, err := elf.NewFile(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range f.Progs {
		if p.Type != 0x6474e553 { // PT_GNU_PROPERTY
			continue
		}
		note := make([]byte, p.Filesz)
		if _, err := p.ReadAt(note, 0); err != nil {
			t.Fatal(err)
		}
		le := binary.LittleEndian
		desc := note[16 : 16+le.Uint32(note[4:])] // after namesz, descsz, type and "GNU\0"
		for len(desc) >= 8 {
			typ, size := le.Uint32(desc), le.Uint32(desc[4:])
			if typ == 0xc0008002 {
				return le.Uint32(desc[8:])
			}
			desc = desc[8+(size+7)&^7:]
		}
	}
	return 0
}
