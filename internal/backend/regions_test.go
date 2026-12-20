package backend

import (
	"strings"
	"testing"
)

func TestVerifyRegionsUseAfterExit(t *testing.T) {
	r := regValue
	build := func(loadAfterExit bool) *Function {
		insts := []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
			{Op: OpAlloc, Dst: r(1), A: immediate(4)},
			{Op: OpLoad, Dst: r(2), A: r(1), B: immediate(0)},
			{Op: OpRegionExit, A: r(0)},
		}
		if loadAfterExit {
			insts[2], insts[3] = insts[3], insts[2]
		}
		return &Function{Name: "f", Blocks: []Block{{Label: "entry", Insts: insts, Term: Term{Kind: TermReturn, Value: r(2)}}}}
	}
	if n, err := verifyRegions(build(false), nil); err != nil || n != 1 {
		t.Fatalf("well-formed region: %d regions, %v", n, err)
	}
	if _, err := verifyRegions(build(true), nil); err == nil || !strings.Contains(err.Error(), "used after its exit") {
		t.Fatalf("use after exit: got %v", err)
	}
	escape := &Function{Name: "g", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: r(5), B: immediate(0)},
		{Op: OpRegionEnter, Dst: r(0)},
		{Op: OpAlloc, Dst: r(1), A: immediate(4)},
		{Op: OpStore, A: r(5), B: immediate(0), C: r(1)},
		{Op: OpRegionExit, A: r(0)},
	}, Term: Term{Kind: TermReturn, Value: immediate(0)}}}}
	if _, err := verifyRegions(escape, nil); err == nil || !strings.Contains(err.Error(), "escapes through a store") {
		t.Fatalf("escaping store: got %v", err)
	}
	freed := &Function{Name: "h", Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpAlloc, Dst: r(1), A: immediate(4)},
		{Op: OpFreeTop, A: r(1)},
		{Op: OpLoad, Dst: r(2), A: r(1), B: immediate(0)},
	}, Term: Term{Kind: TermReturn, Value: r(2)}}}}
	if _, err := verifyRegions(freed, nil); err == nil || !strings.Contains(err.Error(), "used after its last-use release") {
		t.Fatalf("use after release: got %v", err)
	}
}

// TestExpandFreeTopMatchesDiamond compares the branch-free expansion of
// OpFreeTop with the branching code the builder used to emit, on an array
// that is the most recent allocation and on one that is not.
func TestExpandFreeTopMatchesDiamond(t *testing.T) {
	r := regValue
	head := func(top bool) []Inst {
		insts := []Inst{
			{Op: OpAlloc, Dst: r(0), A: immediate(4)},
			{Op: OpStore, A: r(0), B: immediate(0), C: immediate(3)},
			{Op: OpAdd, Dst: r(1), A: r(0), B: immediate(8)},
		}
		if !top {
			insts = append(insts, Inst{Op: OpAlloc, Dst: r(2), A: immediate(1)})
		}
		return insts
	}
	tail := []Inst{{Op: OpHeapMark, Dst: r(20)}}
	for _, top := range []bool{true, false} {
		expanded := &Function{Name: "main", Blocks: []Block{{Label: "entry",
			Insts: append(append(head(top), Inst{Op: OpFreeTop, A: r(1)}), tail...),
			Term:  Term{Kind: TermReturn, Value: r(20)}}}}
		expandRegions(expanded)
		for _, inst := range expanded.Blocks[0].Insts {
			if inst.Op == OpFreeTop {
				t.Fatal("OpFreeTop survives expansion")
			}
		}
		diamond := &Function{Name: "main", Blocks: []Block{
			{Label: "entry", Insts: append(head(top),
				Inst{Op: OpLoad, Dst: r(10), A: r(1), B: immediate(^uint64(0))},
				Inst{Op: OpShl, Dst: r(11), A: r(10), B: immediate(3)},
				Inst{Op: OpAdd, Dst: r(12), A: r(1), B: r(11)},
				Inst{Op: OpHeapMark, Dst: r(13)},
			), Term: Term{Kind: TermIf, Cmp: CondEq, A: r(12), B: r(13), Then: "pop", Else: "done"}},
			{Label: "pop", Insts: []Inst{
				{Op: OpSub, Dst: r(14), A: r(1), B: immediate(8)},
				{Op: OpHeapReset, A: r(14)},
			}, Term: Term{Kind: TermBranch, Then: "done"}},
			{Label: "done", Insts: tail, Term: Term{Kind: TermReturn, Value: r(20)}},
		}}
		run := func(fn *Function) outcome {
			m := &Module{Entry: "main", Functions: []Function{*fn}}
			o, err := newInterpreter(m, nil).callOutcome(&m.Functions[0], nil)
			if err != nil {
				t.Fatal(err)
			}
			return o
		}
		got, want := run(expanded), run(diamond)
		if !got.equal(want) {
			t.Fatalf("top=%v: expanded %+v, diamond %+v", top, got, want)
		}
		if wantHeap := uint64(interpreterHeapBase); top && got.value != wantHeap {
			t.Fatalf("top array not released: heap %#x", got.value)
		}
	}
}

// TestRegionsStageProved checks that the regions stage's lowering of a
// release is proved: strict mode refuses an unproved stage.
func TestRegionsStageProved(t *testing.T) {
	r := regValue
	before := &Function{Name: "main", Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpRegionEnter, Dst: r(5)},
		{Op: OpAlloc, Dst: r(0), A: immediate(4)},
		{Op: OpStore, A: r(0), B: immediate(0), C: immediate(3)},
		{Op: OpAdd, Dst: r(1), A: r(0), B: immediate(8)},
		{Op: OpFreeTop, A: r(1)},
		{Op: OpHeapMark, Dst: r(2)},
		{Op: OpRegionExit, A: r(5)},
	}, Term: Term{Kind: TermReturn, Value: r(2)}}}}
	after := cloneFunction(before)
	expandRegions(after)
	if _, ok := valueGraphProof(before, after, nil); !ok {
		t.Fatal("regions stage not proved")
	}
}

func TestVerifyTypesPointerAsFloat(t *testing.T) {
	r := regValue
	fn := &Function{Name: "f", Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpAlloc, Dst: r(0), A: immediate(2)},
		{Op: OpAdd, Dst: r(1), A: r(0), B: immediate(8)},
		{Op: OpFAdd, Dst: r(2), A: r(1), B: immediate(1)},
	}, Term: Term{Kind: TermReturn, Value: r(2)}}}}
	if err := verifyTypes(fn); err == nil || !strings.Contains(err.Error(), "pointer v1 used as a float") {
		t.Fatalf("got %v", err)
	}
	fn.Blocks[0].Insts[2].Op = OpAdd
	if err := verifyTypes(fn); err != nil {
		t.Fatalf("integer use rejected: %v", err)
	}
}

func TestVerifyTypesCyclicPhiPreservesEvaluationOrder(t *testing.T) {
	r := regValue
	alloc := Inst{Op: OpAlloc, Dst: r(0), A: immediate(2)}
	offset := Inst{Op: OpMov, Dst: r(1), A: immediate(8)}
	fn := &Function{Name: "f", Blocks: []Block{
		{Label: "entry", Insts: []Inst{alloc, offset}, Term: Term{Kind: TermBranch, Then: "head"}},
		{Label: "head", Insts: []Inst{
			{Op: OpPhi, Dst: r(2), Phi: []PhiArg{{Pred: "entry", Value: r(0)}, {Pred: "tail", Value: r(3)}}},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(1), Then: "tail", Else: "exit"}},
		{Label: "tail", Insts: []Inst{
			{Op: OpAdd, Dst: r(3), A: r(2), B: r(1)},
		}, Term: Term{Kind: TermBranch, Then: "head"}},
		{Label: "exit", Insts: []Inst{
			{Op: OpFAdd, Dst: r(4), A: r(2), B: immediate(1)},
		}, Term: Term{Kind: TermReturn, Value: r(4)}},
	}}
	// The allocation schedules the phi and its users before the offset
	// has a type, so the add widens to word and the float use is allowed.
	if err := verifyTypes(fn); err != nil {
		t.Fatalf("word used as a float: %v", err)
	}
	fn.Blocks[2].Insts[0].B = immediate(8)
	const want = "backend: types: f/exit: pointer v2 used as a float"
	if err := verifyTypes(fn); err == nil || err.Error() != want {
		t.Fatalf("got %v, want %q", err, want)
	}
}
