package backend

import (
	"strings"
	"testing"
)

func TestRunStageCatchesWrongPass(t *testing.T) {
	m := &Module{Entry: "main", Functions: []Function{*prFunction(), {Name: "g", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermReturn, Value: regValue(0)}},
	}}}}
	fn := &m.Functions[0]
	fn.Blocks[5].Insts[0].Op = OpAdd // v5 = v0 + v1
	var rep Report
	_, err := runStage("broken", fn, m, &rep, func() bool {
		fn.Blocks[5].Insts[0].Op = OpSub
		return true
	})
	if err == nil || !strings.Contains(err.Error(), "changed behaviour") {
		t.Fatalf("got %v", err)
	}
	ok := &m.Functions[0]
	ok.Blocks[5].Insts[0].Op = OpAdd
	_, err = runStage("commute", ok, m, &rep, func() bool {
		in := &ok.Blocks[5].Insts[0]
		in.A, in.B = in.B, in.A
		return true
	})
	if err != nil {
		t.Fatal(err)
	}
	// The loop is proved by value-graph translation validation now.
	if len(rep.Validation) != 1 || rep.Validation[0].Claims[0].Relation != relValueGraph {
		t.Fatalf("records %+v", rep.Validation)
	}
	verifyClaims(t, &rep)
}

func TestCloneFunctionKeepsOperandListsIndependent(t *testing.T) {
	args := []Value{immediate(5)}
	phi := []PhiArg{{Pred: "entry", Value: immediate(7)}}
	fn := &Function{Blocks: []Block{
		{Insts: []Inst{{Args: args, Phi: phi}}},
		{Insts: []Inst{{Args: args, Phi: phi}}},
	}}
	cloned := cloneFunction(fn)
	args[0], phi[0].Value = immediate(9), immediate(11)
	first := &cloned.Blocks[0].Insts[0]
	if first.Args[0] != immediate(5) || first.Phi[0].Value != immediate(7) {
		t.Fatal("copy aliases the original operand lists")
	}
	first.Args = append(first.Args, immediate(13))
	first.Phi = append(first.Phi, PhiArg{Value: immediate(15)})
	cloned.Blocks[0].Insts = append(cloned.Blocks[0].Insts, Inst{Op: OpCall})
	second := &cloned.Blocks[1].Insts[0]
	if len(second.Args) != 1 || second.Args[0] != immediate(5) ||
		len(second.Phi) != 1 || second.Phi[0].Value != immediate(7) {
		t.Fatal("growing one copied list overwrote another block")
	}
}

func TestStageRecorderHashesOriginalFactsAndBody(t *testing.T) {
	fn := &Function{
		Name:  "f",
		Facts: Facts{Effects: []string{"before"}},
		Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{{Op: OpMov, Dst: regValue(0), A: immediate(7), Phi: []PhiArg{}}},
			Term:  Term{Kind: TermReturn, Value: regValue(0)},
		}},
	}
	before := fn.Hash()
	stages := borrowStageRecorder()
	defer stages.release()
	var rep Report
	stages.record(stageDCE, fn, &rep, func() bool {
		fn.Facts.Effects[0] = "after"
		fn.Blocks[0].Insts[0].Phi = nil
		return true
	})
	if len(rep.Validation) != 1 || rep.Validation[0].Before != before || rep.Validation[0].After != fn.Hash() {
		t.Fatalf("validation did not retain the exact pre-pass MIR digest: %+v", rep.Validation)
	}
	verifyClaims(t, &rep)
}
