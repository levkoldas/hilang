package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Tail calls are jumps on every native target at every optimization
// level, including ones that pass more stack words than their caller
// received, and return_call on Wasm: each function of the mutual
// recursions is machine-proved, and the lifters prove a call in tail
// position only from a jump (checkTailJumps). At opt 0 nothing turns the
// recursions into loops.
func TestMachineProvesTailJumps(t *testing.T) {
	for _, tc := range []struct {
		file    string
		targets []Target
		opts    []int
		want    []string
		all     bool // every function proves, not just want
	}{
		{"tail_stackargs.hi", []Target{X86_64, AArch64, RISCV64, WASM32}, []int{0, 2}, []string{"f$body", "g$body", "h$body"}, true},
		{"even_odd.hi", []Target{X86_64, AArch64, RISCV64, WASM32}, []int{0}, []string{"even$body", "odd$body"}, true},
		// Recursion through a tail-resumptive handler operation: the clause
		// runs in place, so the recursive calls stay tail calls.
		{"effects_tail.hi", []Target{X86_64, AArch64, RISCV64, WASM32}, []int{0}, []string{"walk%e1$body", "ping%e2$body", "pong%e3$body"}, true},
		{"parallel_sum.hi", []Target{X86_64, AArch64, RISCV64}, []int{0}, []string{"fill$body", "sum$body", "scratches$body", "arrive$body", "worker$body", "block$body"}, true},
	} {
		md := loadTestdata(t, tc.file)
		for _, target := range tc.targets {
			for _, opt := range tc.opts {
				t.Run(fmt.Sprintf("%s/%s/opt%d", tc.file, target, opt), func(t *testing.T) {
					t.Parallel()
					_, rep, err := Emit(md, hash.Hash{}, Options{Target: target, Opt: opt}, testEngine(t))
					if err != nil {
						t.Fatal(err)
					}
					for _, gap := range rep.MachineDecoded {
						if tc.all || slices.Contains(tc.want, gap.Function) {
							t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
						}
					}
					for _, want := range tc.want {
						if !slices.Contains(rep.MachineProved, want) {
							t.Errorf("%s not machine-proved (proved %v)", want, rep.MachineProved)
						}
					}
				})
			}
		}
	}
}

// A RISC-V tail jump whose teardown frees 16 bytes too many (the addi sp
// before auipc t1) leaves its callee the wrong room for the stack words
// it pops, and one whose last stack-word copy lands one word too high
// passes the callee a wrong argument: neither proves.
func TestMachineTailJumpLiftCatchesShuffle(t *testing.T) {
	m, code, maps := emitLowered(t, loadTestdata(t, "tail_stackargs.hi"), RISCV64, 0)
	prove := liftProver(t, m, maps, RISCV64)
	for _, fm := range maps {
		if fm.Name != "h$body" {
			continue
		}
		if err := prove(fm, code); err != nil {
			t.Fatalf("h$body: %v", err)
		}
		var d machineDecoder
		insts, err := d.decode(RISCV64, code, fm.Start, fm.End)
		if err != nil {
			t.Fatal(err)
		}
		free, copy := -1, -1
		for k, mi := range insts {
			if mi.jump && mi.rv.Enc&0x7f == riscvOpAUIPC && k > 0 && insts[k-1].rv.Enc&0xfffff == riscvIType(0, riscvSP, riscvF3ADD, riscvSP, riscvOpOpImm) {
				free = insts[k-1].at
			}
			if mi.rv.Enc == riscvSType(0, riscvT2, riscvT0, riscvF3SD, riscvOpStore) {
				copy = mi.at
			}
		}
		if free < 0 || copy < 0 {
			t.Fatalf("h$body: no tail jump with stack words (free %d, copy %d)", free, copy)
		}
		word := func(at int) uint32 { return binary.LittleEndian.Uint32(code[at:]) }
		for _, c := range []struct {
			name string
			at   int
			w    uint32
		}{
			{"over-freeing", free, word(free) + 16<<20},
			{"misplaced copy", copy, riscvSType(8, riscvT2, riscvT0, riscvF3SD, riscvOpStore)},
		} {
			bad := append([]byte(nil), code...)
			binary.LittleEndian.PutUint32(bad[c.at:], c.w)
			if prove(fm, bad) == nil {
				t.Errorf("h$body: %s tail jump proved", c.name)
			}
		}
		return
	}
	t.Fatal("no h$body")
}

// Tail-recursion elimination keeps a parameter every recursive call
// passes on unchanged as the parameter (no loop phi), and the value-graph
// reading of the recursive calls as a loop does the same, so the two
// loops meet whatever order their back edges' conditions sort in. A call
// passing another value for that parameter is no such loop.
func TestTailRecursionWithInvariantParameterProves(t *testing.T) {
	const text = `func "walk" (int, int, int) -> int
facts pure=true open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  if.eq v1 #0 "done" "more"
block "done":
  load v3 v0 v2 _ _
  ret v3
block "more":
  add v4 v1 #-1 _ _
  load v7 v0 v4 _ _
  if.lt v7 #5 "a" "b"
block "a":
  call v5 _ _ _ _ @"walk" (v0 v4 v2)
  ret v5
block "b":
  load v8 v0 #0 _ _
  if.eq v8 v2 "c" "d"
block "c":
  ret #-1
block "d":
  call v6 _ _ _ _ @"walk" (v0 v4 SECOND)
  ret v6
`
	parse := func(second string) *Function {
		fn, err := ParseFunction(strings.ReplaceAll(text, "SECOND", second))
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	prove := func(a, b *Function) bool {
		g := &vg.Graph{}
		ra, ok1 := valueGraph(g, a, nil)
		rb, ok2 := valueGraph(g, b, nil)
		return ok1 && ok2 && vg.Prove(g, ra, rb, vgBudget)
	}
	before := parse("v2")
	after := cloneFunction(before)
	if !eliminateTailRecursion(after, &Report{}) {
		t.Fatal("no tail recursion eliminated")
	}
	if !prove(before, after) {
		t.Fatal("tail-recursion elimination with an invariant parameter not proved")
	}
	varied := parse("v4")
	if prove(varied, after) {
		t.Fatal("a call passing another value proved equal to the invariant loop")
	}
}
