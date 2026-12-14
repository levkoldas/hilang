package backend

import (
	"testing"

	"hilang/internal/bv"
)

func TestBDDBitVectorEquivalence(t *testing.T) {
	x := bv.Var(0)
	mul := bv.Bin("mul", x, bv.Const(8))
	shift := bv.Shift("shl", x, 3)
	if !bv.ProveEqual(mul, shift, bv.ClaimLimit) {
		t.Fatal("BDD did not prove x*8 == x<<3")
	}
	wrong := bv.Shift("shl", x, 2)
	if bv.ProveEqual(mul, wrong, bv.ClaimLimit) {
		t.Fatal("BDD incorrectly proved x*8 == x<<2")
	}
}

func TestSuperoptReplacesTwoInstructionsWithOne(t *testing.T) {
	v := func(id int) Value { return regValue(id) }
	// The legal window is in the loop body.
	fn := &Function{
		Name: "f",
		Blocks: []Block{
			{Label: "entry", Term: Term{Kind: TermBranch, Then: "loop"}},
			{
				Label: "loop",
				Insts: []Inst{
					{Op: OpMul, Dst: v(1), A: v(0), B: immediate(8)},
					{Op: OpAdd, Dst: v(2), A: v(1), B: v(0)},
				},
				Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(2), Then: "loop", Else: "exit"},
			},
			{Label: "exit", Term: Term{Kind: TermReturn, Value: v(2)}},
		},
	}
	var rep Report
	if !superoptimizeBlocks(fn, &rep) {
		t.Fatal("superoptimizer did not rewrite the window")
	}
	insts := fn.Blocks[1].Insts
	if len(insts) != 1 {
		t.Fatalf("got %d instructions, want 1: %+v", len(insts), insts)
	}
	if insts[0].Op != OpMul || insts[0].B.Kind != Immediate || insts[0].B.Imm != 9 {
		t.Fatalf("unexpected replacement: %+v", insts[0])
	}
	if insts[0].Dst != v(2) {
		t.Fatal("replacement did not preserve the original result value")
	}
	if rep.SuperoptRewrites == 0 {
		t.Fatal("superoptimizer report did not count the rewrite")
	}
}

func TestSuperoptDoesNotConstrainUnsampledInputs(t *testing.T) {
	v := regValue
	// ((a & b) ^ c) | d depends on four inputs. In the sample filter c
	// and d are both zero, so a & b looks like a candidate replacement.
	fn := &Function{Name: "f", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpAnd, Dst: v(4), A: v(0), B: v(1)},
			{Op: OpXor, Dst: v(5), A: v(4), B: v(2)},
			{Op: OpOr, Dst: v(6), A: v(5), B: v(3)},
		},
		Term: Term{Kind: TermReturn, Value: v(6)},
	}}}
	var rep Report
	if superoptimizeBlocks(fn, &rep) {
		t.Fatalf("rewrote a window that depends on all four inputs: %+v", fn.Blocks[0].Insts)
	}
}
