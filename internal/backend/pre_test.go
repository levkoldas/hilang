package backend

import "testing"

// prFunction builds
//
//	entry: if c then p1 else p2
//	p1:    t = a*b; g(t); br join
//	p2:    if d then q else r
//	q:     br join
//	r:     ret 0
//	join:  u = a*b; ret u
//
// The product is needed on p1's path and on q's path but not on r's, so it
// must not be hoisted into entry (not down-safe) and must not be
// recomputed at join after p1.
func prFunction() *Function {
	v := regValue
	return &Function{Name: "f", Params: make([]Class, 4), Facts: Facts{}, Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
			{Op: OpLoadParam, Dst: v(1), B: immediate(1)},
			{Op: OpLoadParam, Dst: v(2), B: immediate(2)},
			{Op: OpLoadParam, Dst: v(6), B: immediate(3)},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(2), Then: "p1", Else: "p2"}},
		{Label: "p1", Insts: []Inst{
			{Op: OpMul, Dst: v(3), A: v(0), B: v(1)},
			{Op: OpCall, Dst: v(4), Target: "g", Args: []Value{v(3)}},
		}, Term: Term{Kind: TermBranch, Then: "join"}},
		{Label: "p2", Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(6), Then: "q", Else: "r"}},
		{Label: "q", Term: Term{Kind: TermBranch, Then: "join"}},
		{Label: "r", Term: Term{Kind: TermReturn, Value: immediate(0)}},
		{Label: "join", Insts: []Inst{
			{Op: OpMul, Dst: v(5), A: v(0), B: v(1)},
		}, Term: Term{Kind: TermReturn, Value: v(5)}},
	}}
}

func TestPartialRedundancyEliminationMergesWithoutSpeculation(t *testing.T) {
	fn := prFunction()
	var rep Report
	if _, err := optimizeAegraph(fn, &Module{Target: X86_64}, map[string]bool{}, &rep, testEngine(t)); err != nil {
		t.Fatal(err)
	}
	muls := map[string]int{}
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpMul {
				muls[b.Label]++
			}
		}
	}
	if muls["entry"] != 0 || muls["r"] != 0 || muls["join"] != 0 {
		t.Fatalf("multiplication speculated or recomputed: %v\n%s", muls, fn)
	}
	if muls["p1"] != 1 || muls["q"] != 1 {
		t.Fatalf("expected one product on each needing path: %v\n%s", muls, fn)
	}
	// Semantics: g(x) = x + 1; check every path.
	m := &Module{Entry: "f", Functions: []Function{*fn, {Name: "g", Params: make([]Class, 1), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}, {Op: OpAdd, Dst: regValue(1), A: regValue(0), B: immediate(1)}},
		Term:  Term{Kind: TermReturn, Value: regValue(1)},
	}}}}}
	in := newInterpreter(m, nil)
	for _, c := range [][2]uint64{{1, 0}, {0, 1}, {0, 0}} {
		got, err := in.call(&m.Functions[0], []uint64{6, 7, c[0], c[1]}, 0)
		want := uint64(42)
		if c[0] == 0 && c[1] == 0 {
			want = 0
		}
		if err != nil || got != want {
			t.Fatalf("c=%d: got %d (%v), want %d\n%s", c, got, err, want, fn)
		}
	}
}
