package backend

import (
	"testing"

	"hilang/internal/domains/weakmem"
)

// x86AtomicMapping is the x86-TSO meaning of the encoder's atomic
// sequences: a load is a plain mov, a store xchg — a store followed by a
// full fence.
var x86AtomicMapping = map[string][]string{
	atomicGet: {"ld"},
	atomicSet: {"st", "fence"},
}

// The x86-64 mapping of sequentially consistent atomics is sound under
// x86-TSO: for every two-thread litmus program of loads and stores, each
// outcome the mapped program can produce on TSO is an outcome of the
// original under sequential consistency.
func TestX86AtomicMappingIsSequentiallyConsistent(t *testing.T) {
	names := []string{"T0", "T1"}
	sc := weakmem.Program{Model: "sc", Names: names}
	tso := weakmem.Program{Model: "tso", Names: names}
	for _, threads := range weakmem.GenerateLitmus() {
		mapped := make([][]weakmem.Instr, len(threads))
		for i, thread := range threads {
			for _, in := range thread {
				kind := atomicGet
				if in.Op == "st" {
					kind = atomicSet
				}
				for _, op := range x86AtomicMapping[kind] {
					m := in
					if op == "fence" {
						m = weakmem.Instr{Op: "fence"}
					}
					mapped[i] = append(mapped[i], m)
				}
			}
		}
		want, _ := sc.Outcomes(threads)
		got, _ := tso.Outcomes(mapped)
		for outcome := range got {
			if !want[outcome] {
				t.Fatalf("%v: TSO allows %s, which sequential consistency forbids", threads, outcome)
			}
		}
	}
}

// Without the fence after stores (a plain mov), store buffering shows the
// mapping check has teeth.
func TestPlainStoresAreNotSequentiallyConsistent(t *testing.T) {
	sb := [][]weakmem.Instr{
		{{Op: "st", Loc: "x", Val: 1}, {Op: "ld", Loc: "y", Reg: "r0"}},
		{{Op: "st", Loc: "y", Val: 1}, {Op: "ld", Loc: "x", Reg: "r1"}},
	}
	names := []string{"T0", "T1"}
	want, _ := weakmem.Program{Model: "sc", Names: names}.Outcomes(sb)
	got, _ := weakmem.Program{Model: "tso", Names: names}.Outcomes(sb)
	extra := false
	for outcome := range got {
		extra = extra || !want[outcome]
	}
	if !extra {
		t.Fatal("TSO adds no outcome to store buffering")
	}
}
