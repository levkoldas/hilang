package backend

import (
	"fmt"
	"math/bits"
	"strings"
	"testing"
)

func TestValidateDefiniteAssignment(t *testing.T) {
	probe := &Module{Target: X86_64}
	rf := regFileOf(probe)
	c1 := bits.TrailingZeros64(rf.avail & rf.callerSaved)
	c2 := bits.TrailingZeros64(rf.avail &^ (1 << uint(c1)))
	r := regValue
	g := Function{Name: "g", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(0)}}}}
	module := func(blocks ...Block) *Module {
		return &Module{Entry: "main", Target: X86_64, Functions: []Function{{Name: "main", Blocks: blocks}, g}}
	}
	diamond := func(defineOnElse bool) *Module {
		var elseInsts []Inst
		if defineOnElse {
			elseInsts = []Inst{{Op: OpMov, Dst: r(c1), A: immediate(6)}}
		}
		return module(
			Block{Label: "entry", Insts: []Inst{{Op: OpMov, Dst: r(c2), A: immediate(1)}},
				Term: Term{Kind: TermIf, A: r(c2), Then: "a", Else: "b"}},
			Block{Label: "a", Insts: []Inst{{Op: OpMov, Dst: r(c1), A: immediate(5)}}, Term: Term{Kind: TermBranch, Then: "j"}},
			Block{Label: "b", Insts: elseInsts, Term: Term{Kind: TermBranch, Then: "j"}},
			Block{Label: "j", Term: Term{Kind: TermReturn, Value: r(c1)}},
		)
	}
	if _, err := ValidateModule(diamond(true)); err != nil {
		t.Fatalf("valid module rejected: %v", err)
	}
	if _, err := ValidateModule(diamond(false)); err == nil || !strings.Contains(err.Error(), "read before it is written") {
		t.Fatalf("one-path definition: got %v", err)
	}
	clobbered := module(Block{Label: "entry", Insts: []Inst{
		{Op: OpMov, Dst: r(c1), A: immediate(5)},
		{Op: OpCall, Target: "g"},
	}, Term: Term{Kind: TermReturn, Value: r(c1)}})
	if _, err := ValidateModule(clobbered); err == nil || !strings.Contains(err.Error(), "read before it is written") {
		t.Fatalf("read after clobbering call: got %v", err)
	}
	withEffects := diamond(true)
	withEffects.Functions[0].Facts.Effects = []string{"io"}
	if _, err := ValidateModule(withEffects); err == nil || !strings.Contains(err.Error(), "effect row") {
		t.Fatalf("effect row in LIR: got %v", err)
	}
	pointerAsFloat := module(Block{Label: "entry", Insts: []Inst{
		{Op: OpAlloc, Dst: r(c2), A: immediate(1)},
		{Op: OpFAdd, Dst: r(c2), A: r(c2), B: immediate(1)},
	}, Term: Term{Kind: TermReturn, Value: r(c2)}})
	if _, err := ValidateModule(pointerAsFloat); err == nil || !strings.Contains(err.Error(), "used as a float") {
		t.Fatalf("pointer register used as a float: got %v", err)
	}
}

func TestValidateLIRLoopPreconditions(t *testing.T) {
	m := &Module{Target: X86_64, Entry: "main"}
	rf := regFileOf(m)
	color := bits.TrailingZeros64(rf.avail & rf.callerSaved)
	r := regValue(color)
	m.Functions = []Function{
		{Name: "main", Blocks: []Block{
			{Label: "entry", Insts: []Inst{{Op: OpAlloc, Dst: r, A: immediate(1)}}, Term: Term{Kind: TermBranch, Then: "header"}},
			{Label: "header", Term: Term{Kind: TermIf, Cmp: CondNZ, A: r, Then: "body", Else: "exit"}},
			{Label: "body", Insts: []Inst{{Op: OpCall, Target: "g"}, {Op: OpMov, Dst: r, A: immediate(0)}},
				Term: Term{Kind: TermBranch, Then: "header"}},
			{Label: "exit", Term: Term{Kind: TermReturn, Value: r}},
		}},
		{Name: "g", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(0)}}}},
	}
	rep, err := ValidateModule(m)
	if err != nil {
		t.Fatal(err)
	}
	want := fmt.Sprintf("entry:\nheader: r%d:word\nexit: r%d:word\nbody: r%d:word\n", color, color, color)
	if got := string(rep.Records[0].Proofs[0]); got != want {
		t.Fatalf("LIR type evidence:\n%s\nwant:\n%s", got, want)
	}
	body := &m.Functions[0].Blocks[2]
	body.Insts = body.Insts[:1] // a caller-saved value is now killed on the back edge
	if _, err := ValidateModule(m); err == nil || !strings.Contains(err.Error(), "main/header:") {
		t.Fatalf("expected an assignment error at the loop header, got %v", err)
	}
}
