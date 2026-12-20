package backend

import (
	"slices"
	"testing"
)

// Two identical tails jumping to one join are cross-jumped into one.
func TestSaturateCFGCrossJumps(t *testing.T) {
	param := func(d, i int) Inst { return Inst{Op: OpLoadParam, Dst: regValue(d), B: immediate(uint64(i))} }
	fn := &Function{Name: "f", Params: make([]Class, 2), Blocks: []Block{
		{Label: "entry", Insts: []Inst{param(0, 0), param(1, 1)},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: regValue(0), B: regValue(1), Then: "t1", Else: "t2"}},
		{Label: "t1", Insts: []Inst{{Op: OpStore, A: regValue(0), B: immediate(0), C: regValue(1)}}, Term: Term{Kind: TermBranch, Then: "j"}},
		{Label: "t2", Insts: []Inst{{Op: OpStore, A: regValue(0), B: immediate(0), C: regValue(1)}}, Term: Term{Kind: TermBranch, Then: "j"}},
		{Label: "j", Insts: []Inst{{Op: OpAdd, Dst: regValue(2), A: regValue(0), B: immediate(1)}}, Term: Term{Kind: TermReturn, Value: regValue(2)}},
	}}
	before := cloneFunction(fn)
	var rep Report
	if !saturateCFG(fn, &rep) || rep.BlocksCrossJumped != 1 {
		t.Fatalf("cross-jumped %d\n%s", rep.BlocksCrossJumped, fn)
	}
	if len(fn.Blocks) != 2 {
		t.Fatalf("want entry and one tail:\n%s", fn)
	}
	if _, ok := valueGraphProof(before, fn, nil); !ok {
		t.Fatalf("cross-jumping not proved:\n%s", fn)
	}
}

func TestCFGParallelEdgesAndUnreachablePredecessor(t *testing.T) {
	fn := &Function{Blocks: []Block{
		{Label: "entry", Term: Term{Kind: TermIf, Then: "header", Else: "header"}},
		{Label: "header", Term: Term{Kind: TermBranch, Then: "latch"}},
		{Label: "latch", Term: Term{Kind: TermIf, Then: "header", Else: "exit"}},
		{Label: "exit", Term: Term{Kind: TermReturn}},
		{Label: "dead", Term: Term{Kind: TermBranch, Then: "exit"}},
	}}
	c := analyzeCFG(fn)
	if got := c.pred[1]; !slices.Equal(got, []int{0, 0, 2}) {
		t.Fatalf("header predecessors = %v, want duplicate entry edges followed by latch", got)
	}
	if got := c.pred[3]; !slices.Equal(got, []int{2, 4}) {
		t.Fatalf("exit predecessors = %v, want latch and unreachable predecessor", got)
	}
	if !c.dominates(2, 3) || c.dominates(4, 3) || c.reachable(4) {
		t.Fatal("unreachable predecessor affected exit dominance")
	}
	if len(c.loops) != 1 || c.loops[0].header != 1 || c.loopDepth(2) != 1 || c.loopDepth(3) != 0 {
		t.Fatalf("unexpected natural loops: %v", c.loops)
	}
}

func TestMergeBlocksReversedChainPreservesPhiEdges(t *testing.T) {
	branch := func(label string) Term { return Term{Kind: TermBranch, Then: label} }
	add := func(dst, src int, imm uint64) Inst {
		return Inst{Op: OpAdd, Dst: regValue(dst), A: regValue(src), B: immediate(imm)}
	}
	phi := func(dst int, args ...PhiArg) Inst {
		return Inst{Op: OpPhi, Dst: regValue(dst), Phi: args}
	}
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}},
			Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(0), Then: "p", Else: "q"}},
		{Label: "join", Insts: []Inst{phi(6, PhiArg{Pred: "tail", Value: regValue(5)}, PhiArg{Pred: "q", Value: regValue(0)})},
			Term: Term{Kind: TermReturn, Value: regValue(6)}},
		{Label: "tail", Insts: []Inst{phi(4, PhiArg{Pred: "mid", Value: regValue(3)}), add(5, 4, 2)}, Term: branch("join")},
		{Label: "mid", Cold: true, Insts: []Inst{phi(2, PhiArg{Pred: "p", Value: regValue(1)}), add(3, 2, 1)}, Term: branch("tail")},
		{Label: "q", Term: branch("join")},
		{Label: "p", Cold: true, Hot: true, Insts: []Inst{add(1, 0, 10)}, Term: branch("mid")},
	}}
	var rep Report
	if !mergeBlocks(fn, &rep) || rep.BlocksMerged != 2 || len(fn.Blocks) != 4 {
		t.Fatalf("merged %d blocks:\n%s", rep.BlocksMerged, fn)
	}
	if err := verifySSA(fn); err != nil {
		t.Fatal(err)
	}
	for i, label := range []string{"entry", "join", "q", "p"} {
		if got := fn.Blocks[i].Label; got != label {
			t.Fatalf("block %d = %q, want %q", i, got, label)
		}
	}
	p := &fn.Blocks[3]
	if p.Cold || !p.Hot || p.Term != branch("join") || len(p.Insts) != 3 {
		t.Fatalf("unexpected merged predecessor:\n%s", fn)
	}
	for i, want := range []Inst{add(1, 0, 10), add(3, 1, 1), add(5, 3, 2)} {
		got := &p.Insts[i]
		if got.Op != want.Op || got.Dst != want.Dst || got.A != want.A || got.B != want.B {
			t.Fatalf("merged block has wrong instruction order or operands:\n%s", fn)
		}
	}
	want := []PhiArg{{Pred: "p", Value: regValue(5)}, {Pred: "q", Value: regValue(0)}}
	if got := fn.Blocks[1].Insts[0].Phi; !slices.Equal(got, want) {
		t.Fatalf("join phi = %v, want %v", got, want)
	}
}

func TestCFGNestedLoopLatches(t *testing.T) {
	fn := &Function{Blocks: []Block{
		{Label: "entry", Term: Term{Kind: TermBranch, Then: "outer"}},
		{Label: "outer", Term: Term{Kind: TermIf, Then: "inner", Else: "exit"}},
		{Label: "inner", Term: Term{Kind: TermIf, Then: "a", Else: "b"}},
		{Label: "a", Term: Term{Kind: TermIf, Then: "inner", Else: "latch"}},
		{Label: "b", Term: Term{Kind: TermIf, Then: "inner", Else: "latch"}},
		{Label: "latch", Term: Term{Kind: TermBranch, Then: "outer"}},
		{Label: "exit", Term: Term{Kind: TermReturn}},
	}}
	c := analyzeCFG(fn)
	if len(c.loops) != 2 || c.loops[0].header != 1 || c.loops[1].header != 2 || c.loops[1].parent != 0 {
		t.Fatalf("unexpected loop nesting: %+v", c.loops)
	}
	if got := c.loops[1].latches; !slices.Equal(got, []int{4, 3}) {
		t.Fatalf("inner loop latches = %v, want RPO [4 3]", got)
	}
	for b, want := range []int{0, 1, 2, 2, 2, 1, 0} {
		if got := c.loopDepth(b); got != want {
			t.Fatalf("block %q depth = %d, want %d", fn.Blocks[b].Label, got, want)
		}
	}
}

func TestJumpThreadingRespectsPhiUses(t *testing.T) {
	for _, tc := range []struct {
		name       string
		escapes    bool
		returnInst Inst
	}{
		{"successor phi", false, Inst{Op: OpPhi, Dst: regValue(2), Phi: []PhiArg{{Pred: "join", Value: regValue(1)}}}},
		{"successor instruction", true, Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
				{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}},
					Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(0), Then: "p", Else: "q"}},
				{Label: "p", Term: Term{Kind: TermBranch, Then: "join"}},
				{Label: "q", Term: Term{Kind: TermBranch, Then: "join"}},
				{Label: "join", Insts: []Inst{{Op: OpPhi, Dst: regValue(1), Phi: []PhiArg{
					{Pred: "p", Value: immediate(0)}, {Pred: "q", Value: immediate(1)},
				}}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(1), Then: "yes", Else: "no"}},
				{Label: "yes", Term: Term{Kind: TermReturn, Value: immediate(7)}},
				{Label: "no", Insts: []Inst{tc.returnInst}, Term: Term{Kind: TermReturn, Value: regValue(2)}},
			}}
			if changed := threadJumps(fn, &Report{}); changed == tc.escapes {
				t.Fatalf("threaded=%t with escaping phi=%t", changed, tc.escapes)
			}
			if err := verifySSA(fn); err != nil {
				t.Fatal(err)
			}
			for input, want := range []uint64{7, 0} {
				got, err := newInterpreter(&Module{}, nil).call(fn, []uint64{uint64(input)}, 0)
				if err != nil || got != want {
					t.Fatalf("f(%d) = %d, %v; want %d", input, got, err, want)
				}
			}
		})
	}
}
