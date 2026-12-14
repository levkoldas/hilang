package backend

import (
	"math/rand/v2"
	"testing"

	"hilang/internal/vg"
)

// sumLoopFunction returns Σ_{i<n} (i + bump) as a non-SSA counted loop;
// swap orders its blocks and registers differently.
func sumLoopFunction(bump uint64, swap bool) *Function {
	v := regValue
	i, s, n, t := 1, 2, 0, 3
	if swap {
		i, s, t = 7, 4, 9
	}
	body := Block{Label: "body", Insts: []Inst{
		{Op: OpAdd, Dst: v(t), A: v(i), B: immediate(bump)},
		{Op: OpAdd, Dst: v(s), A: v(s), B: v(t)},
		{Op: OpAdd, Dst: v(i), A: v(i), B: immediate(1)},
	}, Term: Term{Kind: TermBranch, Then: "loop"}}
	done := Block{Label: "done", Term: Term{Kind: TermReturn, Value: v(s)}}
	blocks := []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: v(n), B: immediate(0)},
			{Op: OpMov, Dst: v(i), A: immediate(0)},
			{Op: OpMov, Dst: v(s), A: immediate(0)},
		}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Term: Term{Kind: TermIf, Cmp: CondLt, A: v(i), B: v(n), Then: "body", Else: "done"}},
		body, done,
	}
	if swap {
		// Blocks reordered; i is incremented first, so the term is
		// i - 1 + bump.
		body.Insts = []Inst{
			{Op: OpAdd, Dst: v(i), A: v(i), B: immediate(1)},
			{Op: OpAdd, Dst: v(t), A: v(i), B: immediate(bump - 1)},
			{Op: OpAdd, Dst: v(s), A: v(t), B: v(s)},
		}
		blocks[2], blocks[3] = done, body
	}
	return &Function{Name: "f", Params: make([]Class, 1), Blocks: blocks}
}

func TestValueGraphProvesLoops(t *testing.T) {
	a, b := sumLoopFunction(0, false), sumLoopFunction(0, true)
	if c, ok := valueGraphProof(a, b); !ok {
		t.Fatalf("equal loops not proved\n%s\n%s", a, b)
	} else {
		var rep Report
		v := PassValidation{Pass: "vg"}
		v.claim(c.relation, c.payload())
		rep.Validation = append(rep.Validation, v)
		verifyClaims(t, &rep)
	}
	if _, ok := valueGraphProof(a, sumLoopFunction(1, false)); ok {
		t.Fatal("Σi proved equal to Σ(i+1)")
	}
}

// TestValueGraphDropsNoTermination: deleting a loop that may not
// terminate is not proved.
func TestValueGraphKeepsTermination(t *testing.T) {
	v := regValue
	spin := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: v(0), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "loop", Else: "done"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: immediate(5)}},
	}}
	ret := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(5)}}}}
	if _, ok := valueGraphProof(spin, ret); ok {
		t.Fatal("a possibly infinite loop was proved removable")
	}
}

func TestValueGraphLiveInDoesNotHideLocalWrite(t *testing.T) {
	v := regValue
	load := Inst{Op: OpLoadParam, Dst: v(0), B: immediate(0)}
	body := []Inst{
		{Op: OpAdd, Dst: v(1), A: v(0), B: immediate(1)},
		{Op: OpAdd, Dst: v(0), A: v(0), B: immediate(2)},
		{Op: OpXor, Dst: v(0), A: v(0), B: v(1)},
	}
	ret := Term{Kind: TermReturn, Value: v(0)}
	a := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{load}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "work", Else: "work"}},
		{Label: "dead", Insts: []Inst{{Op: OpMov, Dst: v(0), A: immediate(42)}}, Term: Term{Kind: TermBranch, Then: "work"}},
		{Label: "work", Insts: body, Term: ret},
	}}
	b := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: append([]Inst{load}, body...), Term: ret},
	}}
	if _, ok := valueGraphProof(a, b); !ok {
		t.Fatal("duplicate and unreachable edges changed the proved result")
	}
	b.Blocks[0].Insts[2].B = immediate(1)
	if _, ok := valueGraphProof(a, b); ok {
		t.Fatal("proof ignored a write after the register's live-in was read")
	}
}

// TestPipelineValueGraphClaims counts the optimizer pipelines proved by
// value graphs over random programs and re-checks every claim.
func TestPipelineValueGraphClaims(t *testing.T) {
	proved := 0
	for seed := range 40 {
		g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
		m, err := Build(g.module(), X86_64, archFeatures(X86_64), nil)
		if err != nil {
			continue
		}
		var rep Report
		if err := Optimize(m, 3, &rep, testEngine(t)); err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		for _, v := range rep.Validation {
			for _, c := range v.Claims {
				if v.Pass == stagePipeline && c.Relation == relValueGraph {
					proved++
				}
			}
		}
		verifyClaims(t, &rep)
	}
	t.Logf("%d pipelines proved by value graphs", proved)
	if proved < 10 {
		t.Fatalf("%d pipelines proved by value graphs, want ≥ 10", proved)
	}
}

func TestValueGraphRejectsIrreducible(t *testing.T) {
	v := regValue
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: v(0), B: immediate(0)}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "a", Else: "b"}},
		{Label: "a", Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "b", Else: "done"}},
		{Label: "b", Term: Term{Kind: TermBranch, Then: "a"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: v(0)}},
	}}
	if _, ok := valueGraph(&vg.Graph{}, fn); ok {
		t.Fatal("irreducible CFG accepted")
	}
}

// A load reads memory without changing it: a second load of the same
// address with no write between is the first one's value, and a load of
// another address is not.
func TestValueGraphForwardsRepeatedLoads(t *testing.T) {
	fn := func(second Inst) *Function {
		return &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
			{Op: OpLoad, Dst: regValue(1), A: regValue(0), B: immediate(0)},
			second,
			{Op: OpAdd, Dst: regValue(3), A: regValue(1), B: regValue(2)},
		}, Term: Term{Kind: TermReturn, Value: regValue(3)}}}}
	}
	reload := fn(Inst{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(0)})
	if _, ok := valueGraphProof(reload, fn(Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)})); !ok {
		t.Fatal("repeated load not forwarded")
	}
	if _, ok := valueGraphProof(fn(Inst{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(1)}), fn(Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)})); ok {
		t.Fatal("load of another address forwarded")
	}
	stored := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
		{Op: OpLoad, Dst: regValue(1), A: regValue(0), B: immediate(0)},
		{Op: OpStore, A: regValue(0), B: immediate(0), C: immediate(9)},
		{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(0)},
		{Op: OpAdd, Dst: regValue(3), A: regValue(1), B: regValue(2)},
	}, Term: Term{Kind: TermReturn, Value: regValue(3)}}}}
	forwarded := cloneFunction(stored)
	forwarded.Blocks[0].Insts[3] = Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)}
	if _, ok := valueGraphProof(stored, forwarded); ok {
		t.Fatal("load forwarded across a store")
	}
}
