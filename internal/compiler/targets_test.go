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
		"bpfel-unknown-none": "", "wasm32-wasi": "", "wasm32-wasi-threads": "", "wasm64-wasi": "",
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
//
// An array of a constant number of words that only its activation
// observes lives in the eBPF frame (choices.md C19), so the same program
// compiles when its array has a constant length and is rejected when the
// length is known only at run time: its memory has no place on the
// 512-byte stack. n is a byte of the packet (an eBPF entry's Int
// parameters read as 0, so the context supplies the run-time value); each
// word is computed from the one before it and read back at a run-time
// index, so no optimization dissolves the array.
func TestBPFRejectsAllocation(t *testing.T) {
	t.Parallel()
	program := func(length string) []byte {
		return []byte(`module example::bpfarray where
  @[open] import std::bpf

  total fn fill (1 a : Array Int) (len : Int) (i : Int) : Array Int ! {alloc}
    decreases len - i
    = if len ≤ i then a else fill (array_set a i ((array_get a (i - 1) *% 31) ^ i)) len (i + 1)

  total fn main (c : XdpMd) : Int ! {Bpf, alloc}
    = let n = xdpU8 c 0 & 255 in
      let len = ` + length + ` in
      let a = fill (array_new len n) len 1 in
      if array_get a (n & 7) & 1 = 0 then xdpDrop else xdpPass
`)
	}
	opt := Options{Target: "bpfel-unknown-none", Emit: "elf", Solver: "z3"}
	out, rep, err := Compile(program("8"), opt)
	if err != nil || len(out) == 0 {
		t.Fatalf("a constant-length array: %v (%v)", err, rep.Diagnostics)
	}
	_, rep, err = Compile(program("(n & 7) + 1"), opt)
	if err == nil || !strings.Contains(err.Error(), "eBPF programs have no heap: main") ||
		!strings.Contains(err.Error(), "allocates an array whose length is known only at run time") {
		t.Fatalf("a run-time-length array: error %v (%v)", err, rep.Diagnostics)
	}
}
