package backend

import "testing"

func TestEliminateRedundantDeterministicCalls(t *testing.T) {
	r := regValue
	for _, tc := range []struct {
		effect string
		want   int
	}{{"exn", 1}, {"io", 0}} {
		callee := Function{Name: "g", Params: make([]Class, 1), Facts: Facts{Effects: []string{tc.effect}}, Blocks: []Block{{Label: "entry",
			Insts: []Inst{{Op: OpLoadParam, Dst: r(0), B: immediate(0)}, {Op: OpAdd, Dst: r(1), A: r(0), B: immediate(1)}},
			Term:  Term{Kind: TermReturn, Value: r(1)}}}}
		caller := Function{Name: "main", Params: make([]Class, 1), Blocks: []Block{
			{Label: "entry", Insts: []Inst{
				{Op: OpLoadParam, Dst: r(0), B: immediate(0)},
				{Op: OpCall, Dst: r(1), Target: "g", Args: []Value{r(0)}},
			}, Term: Term{Kind: TermIf, A: r(1), Then: "a", Else: "b"}},
			{Label: "a", Insts: []Inst{{Op: OpCall, Dst: r(2), Target: "g", Args: []Value{r(0)}}}, Term: Term{Kind: TermReturn, Value: r(2)}},
			{Label: "b", Term: Term{Kind: TermReturn, Value: r(1)}},
		}}
		m := &Module{Entry: "main", Functions: []Function{caller, callee}}
		classes := classifyCalls(m, computeModRef(m))
		var rep Report
		eliminateRedundantCalls(&m.Functions[0], classes, &rep)
		if rep.CallsDeduplicated != tc.want {
			t.Fatalf("%s: %d calls deduplicated, want %d", tc.effect, rep.CallsDeduplicated, tc.want)
		}
		second := m.Functions[0].Blocks[1].Insts[0]
		if tc.want == 1 && (second.Op != OpMov || second.A != r(1)) {
			t.Fatalf("dominated call became %s", m.Functions[0].String())
		}
		if err := verifyModuleSSA(m); err != nil {
			t.Fatal(err)
		}
	}
}
