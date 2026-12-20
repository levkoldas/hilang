package backend

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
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
		plan, exact := planInlining(m, callGraphSCCs(m), nil, nil)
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
	got, exact := planInlining(m, sccs, nil, nil)
	g, h := [2]string{"main", "g"}, [2]string{"main", "h"}
	if !exact || len(got) != 2 || !got[g] || got[h] {
		t.Fatalf("exact %t, plan %v; want only main→g inlined", exact, got)
	}
	got, exact = planInlining(m, sccs, map[string]bool{"main": true}, nil)
	if !exact || len(got) != 2 || got[g] || got[h] {
		t.Fatalf("exact %t, plan %v; want both calls pinned", exact, got)
	}
}

// A flat entry calling 24 leaves is planned exactly.
func TestPlanInliningExactBeyondEnumeration(t *testing.T) {
	m := wideModule()
	start := time.Now()
	plan, exact := planInlining(m, callGraphSCCs(m), nil, nil)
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

// referenceCost scores an assignment of an acyclic call graph literally by
// the model of planInlining: Σ_alive size' + Σ_kept edges copies(caller)·6·W,
// with copies(f) = alive(f) + Σ_inlined edges into f n·copies(caller) and
// alive(f) = entry, export or the callee of a kept edge from code that
// exists. +Inf when a caller that inlines something breaks its cap.
func referenceCost(p *inlinePlanner, inline []bool) float64 {
	n := len(p.size)
	size := slices.Clone(p.size)
	for _, f := range p.order {
		grew := false
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			if ed := &p.edges[k]; inline[k] {
				size[f] += ed.sites*size[ed.callee] - ed.argCost
				grew = true
			}
		}
		budget := p.m.Functions[f].Facts.SizeBudget
		if grew && (size[f] > inlineCallerCap || budget > 0 && 16*size[f] > budget) {
			return math.Inf(1)
		}
	}
	alive := make([]bool, n)
	copies := make([]float64, n)
	if p.entry >= 0 {
		alive[p.entry] = true
	}
	for _, f := range p.roots {
		alive[f] = true
	}
	total := 0.0
	for i := n - 1; i >= 0; i-- {
		f := p.order[i]
		if alive[f] {
			copies[f]++
			total += float64(size[f])
		}
		if copies[f] == 0 {
			continue
		}
		for k := p.byFrom[f].lo; k < p.byFrom[f].hi; k++ {
			ed := &p.edges[k]
			if inline[k] {
				copies[ed.callee] += copies[f] * float64(ed.sites)
			} else {
				alive[ed.callee] = true
				total += copies[f] * 6 * ed.weight
			}
		}
	}
	return total
}

// The search returns exactly the plan exhaustive enumeration picks (least
// cost, then fewest inlined edges, then the earliest inlined), whatever the
// warm start, on random acyclic call graphs that are not of the flat
// entry-and-leaves shape, with exports, size budgets that bind and
// processed callers whose edges are pinned.
func TestPlanInliningMatchesEnumeration(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 8))
	for trial := range 400 {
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
			if trial%2 == 1 && r.IntN(3) == 0 {
				fn.Facts.SizeBudget = 16 * (functionSize(&fn) + r.IntN(120))
			}
			if trial%5 == 4 && i > 0 && r.IntN(3) == 0 {
				m.Exports = append(m.Exports, fn.Name)
			}
			m.Functions = append(m.Functions, fn)
		}
		done := map[string]bool{}
		if trial%3 == 2 {
			for i := range n {
				if r.IntN(4) == 0 {
					done[m.Functions[i].Name] = true
				}
			}
		}
		sccs := callGraphSCCs(m)
		p := newInlinePlanner(m, sccs)
		if len(p.edges) == 0 || len(p.edges) > 16 {
			continue
		}
		cur := make([]bool, len(p.edges))
		best := make([]bool, len(p.edges))
		bestCost := referenceCost(p, cur)
		for mask := 1; mask < 1<<len(p.edges); mask++ {
			pinned := false
			for k, ed := range p.edges {
				cur[k] = mask&(1<<k) != 0
				pinned = pinned || cur[k] && done[m.Functions[ed.caller].Name]
			}
			if c := referenceCost(p, cur); !pinned && better(c, cur, bestCost, best) {
				bestCost = c
				copy(best, cur)
			}
		}
		warm := map[[2]string]bool{}
		for _, ed := range p.edges {
			warm[[2]string{m.Functions[ed.caller].Name, m.Functions[ed.callee].Name}] = r.IntN(2) == 0
		}
		got, exact := planInlining(m, sccs, done, warm)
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
