package backend

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// sroaFunction runs scalar replacement on a copy of fn and reports the
// result, whether it changed, and whether the value-graph prover proved
// the change.
func sroaFunction(t *testing.T, fn *Function) (*Function, bool, bool) {
	t.Helper()
	after := cloneFunction(fn)
	var rep Report
	if !scalarReplaceAggregates(after, &rep) {
		return after, false, false
	}
	if err := verifySSA(after); err != nil {
		t.Fatalf("%v\n%s", err, after)
	}
	r := proveChange(fn, after, fn.Hash(), after.Hash(), &rep)
	return after, true, r.claims != nil
}

func countOps(fn *Function, ops ...Opcode) int {
	n := 0
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			for _, op := range ops {
				if inst.Op == op {
					n++
				}
			}
		}
	}
	return n
}

// pairFunction is f(a, b): p = (a, b); then body, returning ret.
func pairFunction(body []Inst, ret Value) *Function {
	insts := []Inst{
		{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
		{Op: OpLoadParam, Dst: memReg(1), B: immediate(1)},
		{Op: OpAlloc, Dst: memReg(2), A: immediate(2)},
		{Op: OpStore, A: memReg(2), B: immediate(0), C: memReg(0)},
		{Op: OpStore, A: memReg(2), B: immediate(1), C: memReg(1)},
	}
	return &Function{Name: "f", Params: make([]Class, 2), Blocks: []Block{
		{Label: "entry", Insts: append(insts, body...), Term: Term{Kind: TermReturn, Value: ret}},
	}}
}

// let p = (a, b) in p.1 + p.2 is a + b: the fields become the values
// stored, the pair is never allocated, and the prover proves it.
func TestSROAPairIsScalarReplaced(t *testing.T) {
	fn := pairFunction([]Inst{
		{Op: OpLoad, Dst: memReg(3), A: memReg(2), B: immediate(0)},
		{Op: OpMov, Dst: memReg(6), A: memReg(2)},
		{Op: OpLoad, Dst: memReg(4), A: memReg(6), B: immediate(1)},
		{Op: OpAdd, Dst: memReg(5), A: memReg(3), B: memReg(4)},
	}, memReg(5))
	after, changed, proved := sroaFunction(t, fn)
	if !changed || countOps(after, OpAlloc, OpStore, OpLoad) != 0 {
		t.Fatalf("pair not scalar-replaced:\n%s", after)
	}
	if !proved {
		t.Fatalf("scalar replacement not proved:\n%s", after)
	}
}

// let p = if c then (a, b) else (b, a) in p.1: a load through a phi of
// two blocks is a phi of their fields.
func TestSROAPhiOfBlocks(t *testing.T) {
	block := func(label string, dst int, x, y Value) Block {
		return Block{Label: label, Insts: []Inst{
			{Op: OpAlloc, Dst: memReg(dst), A: immediate(2)},
			{Op: OpStore, A: memReg(dst), B: immediate(0), C: x},
			{Op: OpStore, A: memReg(dst), B: immediate(1), C: y},
		}, Term: Term{Kind: TermBranch, Then: "join"}}
	}
	fn := &Function{Name: "f", Params: make([]Class, 3), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
			{Op: OpLoadParam, Dst: memReg(1), B: immediate(1)},
			{Op: OpLoadParam, Dst: memReg(2), B: immediate(2)},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: memReg(2), Then: "then", Else: "else"}},
		block("then", 3, memReg(0), memReg(1)),
		block("else", 4, memReg(1), memReg(0)),
		{Label: "join", Insts: []Inst{
			{Op: OpPhi, Dst: memReg(5), Phi: []PhiArg{{"then", memReg(3)}, {"else", memReg(4)}}},
			{Op: OpLoad, Dst: memReg(6), A: memReg(5), B: immediate(0)},
		}, Term: Term{Kind: TermReturn, Value: memReg(6)}},
	}}
	after, changed, proved := sroaFunction(t, fn)
	if !changed || countOps(after, OpAlloc, OpStore, OpLoad) != 0 {
		t.Fatalf("phi of blocks not scalar-replaced:\n%s", after)
	}
	if !proved {
		t.Fatalf("scalar replacement through a phi not proved:\n%s", after)
	}
}

// A block whose fields are written in several basic blocks but never read
// is dead: its stores and its allocation go.
func TestSROADeadBlockIsDeleted(t *testing.T) {
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
			{Op: OpAlloc, Dst: memReg(1), A: immediate(1)},
			{Op: OpStore, A: memReg(1), B: immediate(0), C: memReg(0)},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: memReg(0), Then: "then", Else: "join"}},
		{Label: "then", Insts: []Inst{
			{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(7)},
		}, Term: Term{Kind: TermBranch, Then: "join"}},
		{Label: "join", Term: Term{Kind: TermReturn, Value: memReg(0)}},
	}}
	after, changed, proved := sroaFunction(t, fn)
	if !changed || countOps(after, OpAlloc, OpStore) != 0 {
		t.Fatalf("dead block not deleted:\n%s", after)
	}
	if !proved {
		t.Fatalf("dead allocation deletion not proved:\n%s", after)
	}
}

// A block escapes when its address can be observed: nothing is replaced
// or deleted.
func TestEscapeAnalysisKeepsEscapingBlocks(t *testing.T) {
	load := func(dst int, base Value, index uint64) Inst {
		return Inst{Op: OpLoad, Dst: memReg(dst), A: base, B: immediate(index)}
	}
	for _, tc := range []struct {
		name string
		fn   *Function
	}{
		{"returned", pairFunction(nil, memReg(2))},
		{"passed to a call", pairFunction([]Inst{
			{Op: OpCall, Dst: memReg(3), Target: "g", Args: []Value{memReg(2)}},
			load(4, memReg(2), 0),
		}, memReg(4))},
		{"stored into a parameter's block", pairFunction([]Inst{
			{Op: OpStore, A: memReg(0), B: immediate(0), C: memReg(2)},
			load(4, memReg(2), 0),
		}, memReg(4))},
		{"offset", pairFunction([]Inst{
			{Op: OpAdd, Dst: memReg(3), A: memReg(2), B: immediate(8)},
			load(4, memReg(3), 0),
		}, memReg(4))},
		{"read past its end", pairFunction([]Inst{load(4, memReg(2), 2)}, memReg(4))},
		{"compared", pairFunction([]Inst{
			{Op: OpSetEq, Dst: memReg(3), A: memReg(2), B: memReg(0)},
			load(4, memReg(2), 0),
		}, memReg(3))},
		{"chosen with a parameter's block by a phi", &Function{Name: "f", Params: make([]Class, 2), Blocks: []Block{
			{Label: "entry", Insts: []Inst{
				{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
				{Op: OpLoadParam, Dst: memReg(1), B: immediate(1)},
			}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: memReg(1), Then: "then", Else: "join"}},
			{Label: "then", Insts: []Inst{
				{Op: OpAlloc, Dst: memReg(2), A: immediate(1)},
				{Op: OpStore, A: memReg(2), B: immediate(0), C: memReg(1)},
			}, Term: Term{Kind: TermBranch, Then: "join"}},
			{Label: "join", Insts: []Inst{
				{Op: OpPhi, Dst: memReg(3), Phi: []PhiArg{{"entry", memReg(0)}, {"then", memReg(2)}}},
				load(4, memReg(3), 0),
			}, Term: Term{Kind: TermReturn, Value: memReg(4)}},
		}}},
		{"written after construction and read", &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
			{Label: "entry", Insts: []Inst{
				{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
				{Op: OpAlloc, Dst: memReg(1), A: immediate(1)},
				{Op: OpStore, A: memReg(1), B: immediate(0), C: memReg(0)},
			}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: memReg(0), Then: "then", Else: "join"}},
			{Label: "then", Insts: []Inst{
				{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(7)},
			}, Term: Term{Kind: TermBranch, Then: "join"}},
			{Label: "join", Insts: []Inst{load(2, memReg(1), 0)}, Term: Term{Kind: TermReturn, Value: memReg(2)}},
		}}},
		{"read before it is written", pairFunction(nil, immediate(0))},
	} {
		fn := tc.fn
		if tc.name == "read before it is written" {
			// p[1] read between the two stores.
			entry := &fn.Blocks[0]
			entry.Insts = append(entry.Insts[:4:4], load(4, memReg(2), 1), entry.Insts[4])
			entry.Term.Value = memReg(4)
		}
		if after, changed, _ := sroaFunction(t, fn); changed {
			t.Errorf("%s: block replaced:\n%s", tc.name, after)
		}
	}
}

// loopCarried builds a loop whose counter lives in a block rebuilt every
// iteration: p = (x); while p.1 < 10: p = (p.1 + 1); return p.1, with
// extra in the body after the new block is built.
func loopCarried(extra ...Inst) *Function {
	body := append([]Inst{
		{Op: OpAlloc, Dst: memReg(4), A: immediate(1)},
		{Op: OpAdd, Dst: memReg(5), A: memReg(3), B: immediate(1)},
		{Op: OpStore, A: memReg(4), B: immediate(0), C: memReg(5)},
	}, extra...)
	return &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
			{Op: OpAlloc, Dst: memReg(1), A: immediate(1)},
			{Op: OpStore, A: memReg(1), B: immediate(0), C: memReg(0)},
		}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Insts: []Inst{
			{Op: OpPhi, Dst: memReg(2), Phi: []PhiArg{{"entry", memReg(1)}, {"body", memReg(4)}}},
			{Op: OpLoad, Dst: memReg(3), A: memReg(2), B: immediate(0)},
		}, Term: Term{Kind: TermIf, Cmp: CondLt, A: memReg(3), B: immediate(10), Then: "body", Else: "exit"}},
		{Label: "body", Insts: body, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "exit", Term: Term{Kind: TermReturn, Value: memReg(3)}},
	}}
}

// A block carried around a loop by its header's phi becomes its field
// carried by a phi: no allocation is left in the loop, and the prover
// proves it.
func TestSROALoopCarriedBlock(t *testing.T) {
	after, changed, proved := sroaFunction(t, loopCarried())
	if !changed || countOps(after, OpAlloc, OpStore, OpLoad) != 0 {
		t.Fatalf("loop-carried block not scalar-replaced:\n%s", after)
	}
	if !proved {
		t.Fatalf("loop-carried scalar replacement not proved:\n%s", after)
	}
}

// A loop-carried block that is passed to a call, or written through the
// header's phi after it was built, is kept.
func TestEscapeAnalysisKeepsLoopCarriedBlocks(t *testing.T) {
	for name, extra := range map[string][]Inst{
		"passed to a call":            {{Op: OpCall, Dst: memReg(6), Target: "g", Args: []Value{memReg(4)}}},
		"written through the phi":     {{Op: OpStore, A: memReg(2), B: immediate(0), C: immediate(7)}},
		"read past its end in a loop": {{Op: OpLoad, Dst: memReg(6), A: memReg(2), B: immediate(1)}},
	} {
		if after, changed, _ := sroaFunction(t, loopCarried(extra...)); changed {
			t.Errorf("%s: block replaced:\n%s", name, after)
		}
	}
}

func lowerSource(t *testing.T, src string) *Module {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	mod, rep, err := Lower(md, hash.Hash{}, Options{Target: X86_64, Opt: MaxOpt}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	if rep.AllocsEliminated == 0 {
		t.Errorf("no allocation eliminated")
	}
	return mod
}

// A local pair and a local constructor matched on its known tag compile
// to no allocation.
func TestSROALocalAggregatesAllocateNothing(t *testing.T) {
	for _, src := range []string{
		"module t::p where\n  total fn main (a : Int) (b : Int) : Int\n    = let p = (a, b) in p.1 + p.2\n",
		"module t::s where\n  total fn main (x : Int) : Int\n    = match (Some x) with\n      | Some y => y + 1\n      | None => 0\n",
		"module t::c where\n  total fn main (x : Int) (c : Int) : Int\n    = let p = if c > 0 then (x, c) else (c, x) in p.1 - p.2\n",
	} {
		m := lowerSource(t, src)
		for i := range m.Functions {
			if fn := &m.Functions[i]; countOps(fn, OpAlloc) != 0 {
				t.Errorf("%s allocates:\n%s", src, fn)
			}
		}
	}
}
