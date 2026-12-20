package backend

import (
	"strings"
	"testing"
)

// The reclamation checks accept well-formed drops and regions and reject
// each kind of misplaced reclamation in final MIR with its stage.
func TestVerifyReclaim(t *testing.T) {
	r := regValue
	fn := func(name string, blocks ...Block) *Module {
		return &Module{Functions: []Function{{Name: name, Blocks: blocks}}}
	}
	ret := Term{Kind: TermReturn, Value: immediate(0)}
	ok := map[string]*Module{
		"region and drop": fn("f", Block{Label: "entry", Insts: []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
			{Op: OpAlloc, Dst: r(1), A: immediate(4)},
			{Op: OpFreeTop, A: r(1)},
			{Op: OpRegionExit, A: r(0)},
		}, Term: ret}),
		"reset on both arms": fn("g",
			Block{Label: "entry", Insts: []Inst{{Op: OpRegionEnter, Dst: r(0)}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(0), Then: "a", Else: "b"}},
			Block{Label: "a", Insts: []Inst{{Op: OpRegionExit, A: r(0)}}, Term: Term{Kind: TermBranch, Then: "c"}},
			Block{Label: "b", Insts: []Inst{{Op: OpRegionExit, A: r(0)}}, Term: Term{Kind: TermBranch, Then: "c"}},
			Block{Label: "c", Term: ret}),
		"a drop per iteration": fn("h",
			Block{Label: "entry", Term: Term{Kind: TermBranch, Then: "loop"}},
			Block{Label: "loop", Insts: []Inst{
				{Op: OpAlloc, Dst: r(1), A: immediate(2)},
				{Op: OpFreeTop, A: r(1)},
			}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(1), Then: "loop", Else: "out"}},
			Block{Label: "out", Term: ret}),
		// The shared overflow exit of targets without overflow flags is
		// reached from inside and outside a region: it ends the process.
		"shared trap exit": fn("t",
			Block{Label: "entry", Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(5), Then: "trap", Else: "body"}},
			Block{Label: "body", Insts: []Inst{{Op: OpRegionEnter, Dst: r(0)}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(5), Then: "trap", Else: "done"}},
			Block{Label: "done", Insts: []Inst{{Op: OpRegionExit, A: r(0)}}, Term: ret},
			Block{Label: "trap", Insts: []Inst{{Op: OpCall, Dst: r(6), Target: "t"}}, Term: Term{Kind: TermExit, Value: immediate(74)}}),
	}
	for name, m := range ok {
		if _, err := verifyReclaim(m, nil); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	bad := []struct {
		name, stage string
		m           *Module
	}{
		{"double drop", stageReclaimDrop, fn("d", Block{Label: "entry", Insts: []Inst{
			{Op: OpAlloc, Dst: r(1), A: immediate(4)},
			{Op: OpFreeTop, A: r(1)},
			{Op: OpFreeTop, A: r(1)},
		}, Term: ret})},
		{"reset on one arm only", stageReclaimRegion, fn("e",
			Block{Label: "entry", Insts: []Inst{{Op: OpRegionEnter, Dst: r(0)}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(0), Then: "a", Else: "c"}},
			Block{Label: "a", Insts: []Inst{{Op: OpRegionExit, A: r(0)}}, Term: Term{Kind: TermBranch, Then: "c"}},
			Block{Label: "c", Term: ret})},
		{"allocation after a join of different regions", stageReclaimRegion, fn("m",
			Block{Label: "entry", Term: Term{Kind: TermIf, Cmp: CondNZ, A: r(5), Then: "join", Else: "body"}},
			Block{Label: "body", Insts: []Inst{{Op: OpRegionEnter, Dst: r(0)}}, Term: Term{Kind: TermBranch, Then: "join"}},
			Block{Label: "join", Insts: []Inst{{Op: OpAlloc, Dst: r(1), A: immediate(4)}}, Term: Term{Kind: TermExit, Value: immediate(74)}})},
		{"return inside a region", stageReclaimRegion, fn("i", Block{Label: "entry", Insts: []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
		}, Term: ret})},
		{"double reset", stageReclaimRegion, fn("j", Block{Label: "entry", Insts: []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
			{Op: OpRegionExit, A: r(0)},
			{Op: OpRegionExit, A: r(0)},
		}, Term: ret})},
		{"drop after its region's reset", stageReclaimAlign, fn("k", Block{Label: "entry", Insts: []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
			{Op: OpAlloc, Dst: r(1), A: immediate(4)},
			{Op: OpRegionExit, A: r(0)},
			{Op: OpFreeTop, A: r(1)},
		}, Term: ret})},
		{"call outside the module", stageReclaimImplicit, fn("l", Block{Label: "entry", Insts: []Inst{
			{Op: OpCall, Dst: r(1), Target: "gc_collect"},
		}, Term: ret})},
	}
	for _, c := range bad {
		_, err := verifyReclaim(c.m, nil)
		if err == nil || !strings.Contains(err.Error(), "backend: "+c.stage+":") {
			t.Errorf("%s: got %v, want a %s failure", c.name, err, c.stage)
		}
	}
}
