package compiler

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"testing"
)

// The LLVM path builds programs with threads for AArch64 and RISC-V:
// each thread's arena is the record at its thread pointer, which
// hi.start points at the main thread's record (msr tpidr_el0; mv tp,
// compressed or not),
// and the spawn helpers and join are in the image.
func TestLLVMThreadsCrossTargets(t *testing.T) {
	for _, tool := range []string{"llc", "ld.lld"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip(tool + " not installed")
		}
	}
	src, err := os.ReadFile("../../testdata/threads_print.hi")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		target, cpu string
		// symbols are the runtime's hand-written spawn helper, which
		// calls the spawn target itself, and join.
		symbols []string
		// setsTP reports whether a code word sets the thread pointer.
		setsTP func(w uint32) bool
	}{
		{"aarch64-unknown-linux-gnu", "armv8-a", []string{"hi.spawn.0", "hi.join"},
			func(w uint32) bool { return w&^31 == 0xd51bd040 }}, // msr tpidr_el0, xN
		{"riscv64-unknown-linux-gnu", "rva22u64", []string{"hi.spawn.0", "hi.join"}, func(w uint32) bool {
			h := uint16(w)
			return w&0xfff07fff == 0x00000213 || h&0xff83 == 0x8202 && h&0x7c != 0 // addi tp, xN, 0; c.mv tp, xN
		}},
	} {
		t.Run(tc.target, func(t *testing.T) {
			art, rep, err := Compile(src, Options{Target: tc.target, TargetCPU: tc.cpu, Backend: "llvm", Emit: "elf", Solver: "kernel"})
			if err != nil {
				t.Fatalf("%v (%v)", err, rep.Diagnostics)
			}
			f, err := elf.NewFile(bytes.NewReader(art))
			if err != nil {
				t.Fatal(err)
			}
			syms, err := f.Symbols()
			if err != nil {
				t.Fatal(err)
			}
			have := map[string]bool{}
			for _, s := range syms {
				have[s.Name] = true
			}
			for _, name := range tc.symbols {
				if !have[name] {
					t.Errorf("no %s in the image", name)
				}
			}
			text := f.Section(".text")
			if text == nil {
				t.Fatal("no .text")
			}
			code, err := text.Data()
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for at := 0; at+4 <= len(code) && !found; at += 2 {
				found = tc.setsTP(binary.LittleEndian.Uint32(code[at:]))
			}
			if !found {
				t.Error("no instruction sets the thread pointer")
			}
		})
	}
}
