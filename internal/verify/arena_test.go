package verify

import (
	"bytes"
	"debug/elf"
	"testing"

	"hilang/internal/compiler"
)

// A freestanding program's arena is the size --arena gives, else its
// entry's proved allocation bound rounded up to a page, else 64 MiB
// (choices.md C6); an allocation beyond it traps with 71.
func TestFreestandingArenaSize(t *testing.T) {
	t.Parallel()
	bounded := []byte(`module example::bounded where
  total fn main : Int
    allocation ≤ 8008
    = array_len (array_new 1000 0)
`)
	// The argument (0: no command line) keeps the allocation from being
	// folded away.
	unbounded := []byte(`module example::unbounded where
  total fn main (n : Int) : Int = array_get (array_new (1000 + n) 232) (999 + n)
`)
	for _, c := range []struct {
		name  string
		src   []byte
		arena string
		size  uint64
		exit  int
	}{
		{"proved bound", bounded, "", 8192, 232},
		{"given size", unbounded, "16K", 16 << 10, 232},
		{"given size too small", unbounded, "4K", 4 << 10, 71},
		{"default", unbounded, "", 64 << 20, 232},
	} {
		img, rep, err := compiler.Compile(c.src, compiler.Options{
			Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Solver: "both", SourcePath: "arena.hi", Arena: c.arena,
		})
		if err != nil {
			t.Fatalf("%s: %v (%v)", c.name, err, rep.Diagnostics)
		}
		f, err := elf.NewFile(bytes.NewReader(img))
		if err != nil {
			t.Fatal(err)
		}
		syms, err := f.Symbols()
		if err != nil {
			t.Fatal(err)
		}
		bound := map[string]uint64{}
		for _, s := range syms {
			bound[s.Name] = s.Value
		}
		if got := bound["__hi_arena_end"] - bound["__hi_arena_start"]; got != c.size {
			t.Errorf("%s: arena of %d bytes, want %d", c.name, got, c.size)
		}
		out, err := RunFreestandingX86(img)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if out.Exit != c.exit {
			t.Errorf("%s: exit %d, want %d", c.name, out.Exit, c.exit)
		}
	}
	if _, _, err := compiler.Compile(unbounded, compiler.Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64", Emit: "elf", Solver: "both", Arena: "1M"}); err == nil {
		t.Error("an arena size was accepted for a hosted target")
	}
}
