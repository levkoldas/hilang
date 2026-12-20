package backend

import "testing"

// A long-latency multiply starts before independent single-cycle work, a
// register redefined after a use keeps that order (WAR), and the value
// graph proves the reordered block equal to the original.
func TestScheduleHoistsLongLatency(t *testing.T) {
	r := regValue
	fn := &Function{Name: "f", Params: make([]Class, 2), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: r(0), B: immediate(0)},
			{Op: OpLoadParam, Dst: r(1), B: immediate(1)},
			{Op: OpAdd, Dst: r(2), A: r(0), B: immediate(1)},
			{Op: OpXor, Dst: r(3), A: r(2), B: r(1)},
			{Op: OpMul, Dst: r(4), A: r(0), B: r(1)},
			{Op: OpMul, Dst: r(5), A: r(4), B: r(4)},
			{Op: OpAdd, Dst: r(2), A: r(3), B: immediate(7)}, // redefines r2 after its use
			{Op: OpAdd, Dst: r(6), A: r(5), B: r(2)},
		},
		Term: Term{Kind: TermReturn, Value: r(6)},
	}}}
	before := cloneFunction(fn)
	if !scheduleFunction(fn, AArch64, &armRegFile) {
		t.Fatal("nothing scheduled")
	}
	got := fn.Blocks[0].Insts
	if got[2].Op != OpMul || got[2].Dst != r(4) {
		t.Fatalf("the first multiply is not hoisted: %v", got)
	}
	use, redef := -1, -1
	for i, in := range got {
		if in.Op == OpXor {
			use = i
		}
		if in.Op == OpAdd && in.Dst == r(2) && in.A == r(3) {
			redef = i
		}
	}
	if use < 0 || redef < use {
		t.Fatalf("r2 redefined before its use: %v", got)
	}
	if _, ok := valueGraphProof(before, fn, nil); !ok {
		t.Fatal("the value graph does not prove the schedule")
	}
}

// Effects keep their order and calls are barriers.
func TestScheduleKeepsEffectsAndCalls(t *testing.T) {
	r := regValue
	fn := &Function{Name: "f", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpMov, Dst: r(0), A: immediate(5)},
			{Op: OpStore, A: r(0), B: immediate(0), C: immediate(1)},
			{Op: OpMul, Dst: r(1), A: r(0), B: r(0)},
			{Op: OpStore, A: r(0), B: immediate(1), C: r(1)},
			{Op: OpCall, Dst: r(2), Target: "g", Args: []Value{r(1)}},
			{Op: OpMul, Dst: r(3), A: r(2), B: r(2)},
			{Op: OpAdd, Dst: r(4), A: r(0), B: immediate(1)},
		},
		Term: Term{Kind: TermReturn, Value: r(3)},
	}}}
	scheduleFunction(fn, X86_64, &x86RegFile)
	got := fn.Blocks[0].Insts
	stores := 0
	for i, in := range got {
		if in.Op == OpStore {
			stores++
			if stores == 2 && got[i].C != r(1) {
				t.Fatalf("stores reordered: %v", got)
			}
		}
		if in.Op == OpCall && i != 4 {
			t.Fatalf("an instruction crossed the call: %v", got)
		}
	}
}
