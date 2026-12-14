package backend

import (
	"fmt"
	"math/rand/v2"
	"testing"
	"time"
)

// planModule: main calls g inside a loop and h once; h calls g too. g has
// size instructions.
func planModule(size int) *Module {
	call := func(dst int, target string) Inst {
		return Inst{Op: OpCall, Dst: regValue(dst), Target: target, Args: []Value{regValue(0)}}
	}
	g := Function{Name: "g", Params: make([]Class, 1), Blocks: []Block{{Label: "entry",
		Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermReturn, Value: regValue(0)}}}}
	for i := 1; len(g.Blocks[0].Insts)+1 < size; i++ {
		g.Blocks[0].Insts = append(g.Blocks[0].Insts, Inst{Op: OpAdd, Dst: regValue(i), A: regValue(i - 1), B: immediate(1)})
		g.Blocks[0].Term.Value = regValue(i)
	}
	h := Function{Name: "h", Params: make([]Class, 1), Blocks: []Block{{Label: "entry",
		Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}, call(1, "g")}, Term: Term{Kind: TermReturn, Value: regValue(1)}}}}
	main := Function{Name: "main", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Insts: []Inst{call(1, "g")}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(1), Then: "loop", Else: "done"}},
		{Label: "done", Insts: []Inst{call(2, "h")}, Term: Term{Kind: TermReturn, Value: regValue(2)}},
	}}
	return &Module{Entry: "main", Functions: []Function{main, g, h}}
}

func TestPlanInliningWeighsLoopsAgainstSize(t *testing.T) {
	for _, c := range []struct {
		size   int
		inline bool
	}{{30, true}, {3000, false}} {
		m := planModule(c.size)
		if got := functionSize(&m.Functions[1]); got != c.size {
			t.Fatalf("g has %d instructions", got)
		}
		start := time.Now()
		plan, exact := planInlining(m, callGraphSCCs(m), nil)
		if d := time.Since(start); d > 50*time.Millisecond {
			t.Fatalf("planning took %v", d)
		}
		if !exact || plan[[2]string{"main", "g"}] != c.inline {
			t.Fatalf("g of %d instructions: plan %v", c.size, plan)
		}
	}
}

// wideModule: main calls 24 distinct leaf functions of growing size, one
// call site each, some inside a loop.
func wideModule() *Module {
	main := Function{Name: "main", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(0), Then: "loop", Else: "done"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: regValue(0)}},
	}}
	m := &Module{Entry: "main"}
	for i := range 24 {
		name := "f" + string(rune('a'+i))
		leaf := Function{Name: name, Params: make([]Class, 1), Blocks: []Block{{Label: "entry",
			Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermReturn, Value: regValue(0)}}}}
		for k := 1; k < 4+i*40; k++ {
			leaf.Blocks[0].Insts = append(leaf.Blocks[0].Insts, Inst{Op: OpAdd, Dst: regValue(k), A: regValue(k - 1), B: immediate(1)})
			leaf.Blocks[0].Term.Value = regValue(k)
		}
		call := Inst{Op: OpCall, Dst: regValue(1 + i), Target: name, Args: []Value{regValue(0)}}
		blk := 2
		if i%3 == 0 {
			blk = 1
		}
		main.Blocks[blk].Insts = append(main.Blocks[blk].Insts, call)
		m.Functions = append(m.Functions, leaf)
	}
	m.Functions = append([]Function{main}, m.Functions...)
	return m
}

func TestPlanInliningBudgetBreaksTiesByCalleeName(t *testing.T) {
	m := planModule(5)
	// Two equal-sized leaves, both called once with the same weight.
	m.Functions[2].Blocks[0] = m.Functions[1].Blocks[0]
	main := &m.Functions[0]
	main.Blocks = main.Blocks[:1]
	b := &main.Blocks[0]
	b.Insts = append(b.Insts,
		Inst{Op: OpCall, Dst: regValue(1), Target: "h", Args: []Value{regValue(0)}},
		Inst{Op: OpCall, Dst: regValue(2), Target: "g", Args: []Value{regValue(1)}},
	)
	b.Term = Term{Kind: TermReturn, Value: regValue(2)}
	// Replacing either call costs two extra instructions; only one fits.
	main.Facts.SizeBudget = 16 * (functionSize(main) + 2)
	sccs := callGraphSCCs(m)
	got, exact := planInlining(m, sccs, nil)
	g, h := [2]string{"main", "g"}, [2]string{"main", "h"}
	if !exact || len(got) != 2 || !got[g] || got[h] {
		t.Fatalf("exact %t, plan %v; want only main→g inlined", exact, got)
	}
	got, exact = planInlining(m, sccs, map[string]bool{"main": true})
	if !exact || len(got) != 2 || got[g] || got[h] {
		t.Fatalf("exact %t, plan %v; want both calls pinned", exact, got)
	}
}

// More than inlineExactEdges edges are planned exactly by branch-and-bound.
func TestPlanInliningExactBeyondEnumeration(t *testing.T) {
	m := wideModule()
	start := time.Now()
	plan, exact := planInlining(m, callGraphSCCs(m), nil)
	if d := time.Since(start); d > time.Second {
		t.Fatalf("planning took %v", d)
	}
	if !exact || len(plan) != 24 {
		t.Fatalf("exact %v, %d edges", exact, len(plan))
	}
	// Leaves called in the loop are inlined; large ones called once are not.
	if !plan[[2]string{"main", "fa"}] || plan[[2]string{"main", "fx"}] {
		t.Fatalf("plan %v", plan)
	}
}

// Branch-and-bound returns exactly the plan exhaustive enumeration picks
// (least cost, then fewest inlined edges, then the earliest inlined), on
// random acyclic call graphs that are not of the flat entry-and-leaves
// shape.
func TestPlanInliningMatchesEnumeration(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 8))
	for trial := range 60 {
		const n = 7
		m := &Module{Entry: "f0"}
		for i := range n {
			fn := Function{Name: fmt.Sprintf("f%d", i), Params: make([]Class, 1)}
			body := Block{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Hot: r.IntN(3) == 0}
			reg := 0
			for range 1 + r.IntN(60) {
				reg++
				body.Insts = append(body.Insts, Inst{Op: OpAdd, Dst: regValue(reg), A: regValue(reg - 1), B: immediate(1)})
			}
			for range r.IntN(4) {
				if i == n-1 {
					break
				}
				target := i + 1 + r.IntN(n-1-i)
				for range 1 + r.IntN(2) {
					reg++
					body.Insts = append(body.Insts, Inst{Op: OpCall, Dst: regValue(reg), Target: fmt.Sprintf("f%d", target), Args: []Value{regValue(reg - 1)}})
				}
			}
			body.Term = Term{Kind: TermReturn, Value: regValue(reg)}
			fn.Blocks = []Block{body}
			m.Functions = append(m.Functions, fn)
		}
		sccs := callGraphSCCs(m)
		p := newInlinePlanner(m, sccs)
		if len(p.edges) == 0 || len(p.edges) > 16 {
			continue
		}
		p.prepareScoring()
		cur := make([]bool, len(p.edges))
		best := make([]bool, len(p.edges))
		bestCost := p.cost(cur)
		for mask := 1; mask < 1<<len(p.edges); mask++ {
			for k := range cur {
				cur[k] = mask&(1<<k) != 0
			}
			if c := p.cost(cur); better(c, cur, bestCost, best) {
				bestCost = c
				copy(best, cur)
			}
		}
		got, exact := planInlining(m, sccs, nil)
		if !exact {
			t.Fatalf("trial %d: plan of %d edges not exact", trial, len(p.edges))
		}
		for k, ed := range p.edges {
			e := [2]string{m.Functions[ed.caller].Name, m.Functions[ed.callee].Name}
			if got[e] != best[k] {
				t.Fatalf("trial %d: edge %v planned %t, enumeration %t", trial, e, got[e], best[k])
			}
		}
	}
}
