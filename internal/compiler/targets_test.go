package compiler

import (
	"os"
	"strings"
	"testing"
)

func TestCustomBackendCompilesAllTargets(t *testing.T) {
	t.Parallel()
	sources := []string{"multishot_dispatch.hi", "match.hi", "signed.hi", "logical.hi", "powvar.hi"}
	// Each target with a named CPU (no build here is for this machine):
	// baselines for the Linux triples, every extension for the
	// freestanding ones.
	targets := map[string]string{
		"x86_64-unknown-linux-gnu": "x86-64", "x86_64-unknown-none-elf": "x86-64-v3",
		"aarch64-unknown-linux-gnu": "armv8-a", "aarch64-unknown-none-elf": "armv8.9-a",
		"riscv64-unknown-linux-gnu": "rv64gc", "riscv64-unknown-none-elf": "rva23u64",
		"bpfel-unknown-none": "", "wasm32-wasi": "", "wasm64-wasi": "",
	}
	for _, source := range sources {
		src, err := os.ReadFile("../../testdata/" + source)
		if err != nil {
			t.Fatal(err)
		}
		for target, cpu := range targets {
			t.Run(source+"/"+target, func(t *testing.T) {
				t.Parallel()
				out, rep, err := Compile(src, Options{Target: target, TargetCPU: cpu, Emit: "elf", Solver: "z3", Backend: "custom"})
				if err != nil {
					t.Fatalf("compile failed: %v (%v)", err, rep.Diagnostics)
				}
				if len(out) == 0 {
					t.Fatal("empty artifact")
				}
			})
		}
	}
}

// eBPF has no allocator and only bounded stack memory: a program that
// allocates is rejected, naming the allocating function.
func TestBPFRejectsAllocation(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::bpfarray where
  total fn main (n : Int) : Int
    = let a = array_new n 0 in array_get a 0
`)
	_, rep, err := Compile(src, Options{Target: "bpfel-unknown-none", Emit: "elf", Solver: "z3"})
	if err == nil || !strings.Contains(err.Error(), "eBPF programs have no heap: main$body allocates") {
		t.Fatalf("error %v (%v)", err, rep.Diagnostics)
	}
}
