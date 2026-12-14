package backend

import (
	"os"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func reduceModule(t *testing.T) core.ModuleData {
	t.Helper()
	src, err := os.ReadFile("../../testdata/reduce.hi")
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

// Every register allocation of reduce.hi is validated by its equations,
// and the claims re-check.
func TestRegallocEquations(t *testing.T) {
	md := reduceModule(t)
	for _, opt := range []int{2, 4} {
		_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: opt}, testEngine(t))
		if err != nil {
			t.Fatal(err)
		}
		records := 0
		for _, v := range rep.Validation {
			if v.Pass != stageRegalloc {
				continue
			}
			records++
			if v.Claims[0].Relation != relEquations {
				t.Errorf("opt %d: %s allocation validated by %s", opt, v.Function, v.Claims[0].Relation)
			}
		}
		if records == 0 {
			t.Fatalf("opt %d: no regalloc records", opt)
		}
		verifyClaims(t, &rep)
	}
}

// Swapping the colors of two operands of one allocated instruction is
// caught.
func TestRegallocCheckCatchesSwap(t *testing.T) {
	m, err := Build(reduceModule(t), X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	var rep Report
	if err := Optimize(m, 2, &rep, testEngine(t)); err != nil {
		t.Fatal(err)
	}
	formAndNot(m)
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	before := make([]*Function, len(m.Functions))
	for i := range m.Functions {
		before[i] = cloneFunction(&m.Functions[i])
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	rf := regFileOf(m)
	for i := range m.Functions {
		after := &m.Functions[i]
		if err := checkAllocation(before[i], after, rf, after.regallocDeleted); err != nil {
			t.Fatal(err)
		}
		for bi := range after.Blocks {
			for ii := range after.Blocks[bi].Insts {
				in := &after.Blocks[bi].Insts[ii]
				if in.A.Kind != VReg || in.B.Kind != VReg || in.A == in.B {
					continue
				}
				in.A, in.B = in.B, in.A
				if checkAllocation(before[i], after, rf, after.regallocDeleted) == nil {
					t.Fatalf("%s: swapped operands of %s accepted", after.Name, in.Op)
				}
				return
			}
		}
	}
	t.Fatal("no instruction to corrupt")
}

// The allocator's deletion witness aligns consecutive coalesced moves
// exactly, and a witness deleting a non-move is rejected.
func TestRegallocWitness(t *testing.T) {
	v := regValue
	fn := &Function{Name: "f", Params: make([]Class, 1), Facts: Facts{}, Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
		{Op: OpMov, Dst: v(1), A: v(0)},
		{Op: OpMov, Dst: v(2), A: v(1)},
	}, Term: Term{Kind: TermReturn, Value: v(2)}}}}
	before := cloneFunction(fn)
	m := &Module{Target: X86_64}
	rf := regFileOf(m)
	var rep Report
	if err := allocateFunction(fn, rf, nil, false, &rep); err != nil {
		t.Fatal(err)
	}
	if got := fn.regallocDeleted; len(got) != 1 || len(got[0]) != 2 {
		t.Fatalf("witness %v, want both moves deleted", got)
	}
	if err := checkAllocation(before, fn, rf, fn.regallocDeleted); err != nil {
		t.Fatal(err)
	}
	payload := []byte(regFileKey(m) + "\x00" + before.String() + "\x00" + fn.String() + "\x00" + encodeWitness(fn.regallocDeleted))
	if err := checkEquationsPayload(before.Hash(), fn.Hash(), payload); err != nil {
		t.Fatalf("claim payload: %v", err)
	}
	if err := checkEquationsPayload(fn.Hash(), before.Hash(), payload); err == nil {
		t.Fatal("checkEquationsPayload accepted swapped before/after digests")
	}
	err := checkAllocation(before, fn, rf, [][]int{{0, 1, 2}})
	if err == nil || !strings.Contains(err.Error(), "witness deletes a non-move") {
		t.Fatalf("witness deleting the parameter load: %v", err)
	}
}

func TestRegallocWitnessMergesDuplicateMoveEquations(t *testing.T) {
	v := regValue
	before := &Function{Name: "moves", Params: make([]Class, 1), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
			{Op: OpMov, Dst: v(1), A: v(0)},
			{Op: OpMov, Dst: v(2), A: v(0)},
			{Op: OpAdd, Dst: v(3), A: v(1), B: v(2)},
		},
		Term: Term{Kind: TermReturn, Value: v(3)},
	}}}
	after := &Function{Name: before.Name, Params: make([]Class, 1), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
			{Op: OpAdd, Dst: v(0), A: v(0), B: v(0)},
		},
		Term: Term{Kind: TermReturn, Value: v(0)},
	}}}
	// Witness order and repeated indices do not affect the set of deletions.
	witness := [][]int{{2, 1, 2}}
	rf := &x86RegFile
	if err := checkAllocation(before, after, rf, witness); err != nil {
		t.Fatal(err)
	}
	after.Blocks[0].Insts[1].B = v(1)
	if err := checkAllocation(before, after, rf, witness); err == nil || !strings.Contains(err.Error(), "needed in") {
		t.Fatalf("different locations for the coalesced operand: %v", err)
	}
}

func TestSpillSlotsAccountForCoalescedInterference(t *testing.T) {
	want := [...]int{0, 8, 8, 8, 8, 0, 0}
	fn := &Function{Name: "spills", Blocks: []Block{{Label: "entry"}}, regallocDeleted: make([][]int, 1)}
	b := &fn.Blocks[0]
	for n := range want {
		b.Insts = append(b.Insts, Inst{Op: OpLoadParam, Dst: regValue(n), B: immediate(uint64(n))})
	}
	a := allocator{fn: fn}
	a.collectNodes()
	for n := range a.n {
		a.state[n] = raSpilled
	}
	for _, pair := range [][2]int{{1, 3}, {3, 4}, {5, 0}} {
		a.state[pair[0]], a.alias[pair[0]] = raCoalesced, pair[1]
	}
	// 0 interferes with an alias of 4, and 2 interferes with an alias of
	// 0. These must both block reuse, although neither joins two roots.
	a.addEdge(0, 1)
	a.addEdge(2, 5)
	a.addEdge(2, 6)

	var rep Report
	if err := a.rewrite(&rep); err != nil {
		t.Fatal(err)
	}
	for n, offset := range want {
		if got := b.Insts[n].Dst; got != (Value{Kind: StackSlot, ID: offset}) {
			t.Errorf("node %d: got %v, want stack offset %d", n, got, offset)
		}
	}
	if rep.Spills != 4 {
		t.Errorf("got %d spills, want 4", rep.Spills)
	}
}

func TestRegallocLivenessCrossesBackEdge(t *testing.T) {
	const carried, scratch = 4101, 1 << 30
	fn := &Function{Name: "loop", Blocks: []Block{
		{Label: "entry", Term: Term{Kind: TermBranch, Then: "head"}},
		{Label: "head", Term: Term{Kind: TermIf, A: regValue(0), Then: "body", Else: "exit"}},
		{Label: "body", Insts: []Inst{{Op: OpAdd, Dst: regValue(scratch), A: regValue(0), B: immediate(1)}}, Term: Term{Kind: TermBranch, Then: "latch"}},
		{Label: "latch", Term: Term{Kind: TermBranch, Then: "head"}},
		{Label: "exit", Term: Term{Kind: TermReturn, Value: regValue(carried)}},
	}}
	for n := range carried + 1 {
		fn.Blocks[0].Insts = append(fn.Blocks[0].Insts, Inst{Op: OpLoadParam, Dst: regValue(n), B: immediate(uint64(n))})
	}
	fn.Params = make([]Class, carried+1)
	a := allocator{fn: fn, rf: &x86RegFile}
	a.collectNodes()
	a.build(analyzeCFG(fn))
	// The exit value is beyond the live index's first word and has to
	// reach the body through the latch, even though the body never reads it.
	// The definition uses a sparse register ID, but must still interfere.
	if !a.adjacent(a.nodeOf(regValue(carried)), a.nodeOf(regValue(scratch))) {
		t.Fatal("the loop body can clobber the value returned on exit")
	}
}

func TestRegallocSpillsAcrossCall(t *testing.T) {
	const width = 48
	before := &Function{Name: "pressure", Params: make([]Class, 1), Blocks: []Block{{Label: "entry"}}}
	b := &before.Blocks[0]
	b.Insts = append(b.Insts, Inst{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)})
	for i := 1; i <= width; i++ {
		b.Insts = append(b.Insts, Inst{Op: OpAdd, Dst: regValue(i), A: regValue(0), B: immediate(uint64(i))})
	}
	sum := regValue(width + 1)
	b.Insts = append(b.Insts, Inst{Op: OpCall, Target: "callee", Dst: sum, Args: []Value{regValue(0)}})
	for i := 1; i <= width; i++ {
		dst := regValue(width + 1 + i)
		b.Insts = append(b.Insts, Inst{Op: OpAdd, Dst: dst, A: sum, B: regValue(i)})
		sum = dst
	}
	b.Term = Term{Kind: TermReturn, Value: sum}

	for _, target := range []Target{X86_64, AArch64} {
		after := cloneFunction(before)
		rf := regFileOf(&Module{Target: target})
		var rep Report
		if err := allocateFunction(after, rf, nil, false, &rep); err != nil {
			t.Fatalf("%v: %v", target, err)
		}
		if rep.Spills == 0 {
			t.Fatalf("%v: expected stack spills for values live across the call", target)
		}
		if err := checkAllocation(before, after, rf, after.regallocDeleted); err != nil {
			t.Fatalf("%v: %v", target, err)
		}
	}
}
