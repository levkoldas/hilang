package backend

import (
	"fmt"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
	"hilang/internal/vg"
)

// Deep linear let chains (> old maxLowerDepth=128) must lower iteratively without error.
func TestDeepLetChainLowersIteratively(t *testing.T) {
	var b strings.Builder
	b.WriteString("module example::deeplet where\n  total fn main : Int =\n")
	const n = 200
	b.WriteString("    let x0 = 1 in\n")
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "    let x%d = x%d + 1 in\n", i, i-1)
	}
	fmt.Fprintf(&b, "    x%d\n", n)
	src := []byte(b.String())
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	eng := query.NewEngine(store)
	RegisterQueries(eng)
	mod, rep, err := Lower(md, m.Hash, Options{Target: X86_64, Opt: 4}, eng)
	if err != nil {
		t.Fatalf("Lower failed on %d-deep let chain: %v", n, err)
	}
	res, err := Interpret(mod, nil, 100_000, nil)
	if err != nil {
		t.Fatalf("Interpret failed: %v", err)
	}
	if res.Exit != n+1 {
		t.Fatalf("got %d, want %d", res.Exit, n+1)
	}
	if rep.PipelineCycles != 0 || rep.PipelineBudgetHits != 0 {
		t.Fatalf("unexpected pipeline convergence anomalies: cycles=%d budgetHits=%d", rep.PipelineCycles, rep.PipelineBudgetHits)
	}
}

// Constant-time return-branch conversion must ignore the normal ifConvertBudget=4.
func TestConstantTimeConvertsLargeReturnBranches(t *testing.T) {
	// Two return arms whose combined pure instruction cost exceeds ifConvertBudget (4).
	fn := &Function{
		Name:   "ct_ret",
		Params: []Class{ClassInt, ClassInt},
		Result: ClassInt,
		Facts:  Facts{Secret: []int{0}},
		Blocks: []Block{
			{
				Label: "entry",
				Insts: []Inst{
					{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
					{Op: OpLoadParam, Dst: regValue(1), B: immediate(1)},
				},
				Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(0), Then: "t", Else: "f"},
			},
			{
				Label: "t",
				Insts: []Inst{
					{Op: OpAdd, Dst: regValue(2), A: regValue(1), B: immediate(1)},
					{Op: OpAdd, Dst: regValue(3), A: regValue(2), B: immediate(2)},
					{Op: OpAdd, Dst: regValue(4), A: regValue(3), B: immediate(3)},
					{Op: OpAdd, Dst: regValue(5), A: regValue(4), B: immediate(4)},
				},
				Term: Term{Kind: TermReturn, Value: regValue(5)},
			},
			{
				Label: "f",
				Insts: []Inst{
					{Op: OpAdd, Dst: regValue(6), A: regValue(1), B: immediate(10)},
					{Op: OpAdd, Dst: regValue(7), A: regValue(6), B: immediate(20)},
					{Op: OpAdd, Dst: regValue(8), A: regValue(7), B: immediate(30)},
					{Op: OpAdd, Dst: regValue(9), A: regValue(8), B: immediate(40)},
				},
				Term: Term{Kind: TermReturn, Value: regValue(9)},
			},
		},
	}
	var rep Report
	if !ifConvert(fn, &rep) {
		t.Fatal("expected constant_time function to convert large return branches")
	}
	if len(fn.Blocks) != 1 || rep.CTBranchesConverted != 1 {
		t.Fatalf("blocks=%d CTBranchesConverted=%d, want 1 and 1", len(fn.Blocks), rep.CTBranchesConverted)
	}
}

// Disconnected call-graph components of >20 total free edges must decompose cleanly
// and finish exact without hitting the old 20->21 budget cliff.
func TestInlinePlannerDecomposesComponentsBeyond20Edges(t *testing.T) {
	m := &Module{Target: X86_64, Entry: "c0"}
	// Create 12 independent pairs (caller_i -> callee_i) + 12 more pairs = 24 free edges.
	for i := range 24 {
		caller := fmt.Sprintf("c%d", i)
		callee := fmt.Sprintf("f%d", i)
		m.Functions = append(m.Functions,
			Function{
				Name:   caller,
				Params: []Class{ClassInt},
				Result: ClassInt,
				Blocks: []Block{{
					Label: "entry",
					Insts: []Inst{
						{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
						{Op: OpCall, Dst: regValue(1), Target: callee, Args: []Value{regValue(0)}},
					},
					Term: Term{Kind: TermReturn, Value: regValue(1)},
				}},
			},
			Function{
				Name:   callee,
				Params: []Class{ClassInt},
				Result: ClassInt,
				Blocks: []Block{{
					Label: "entry",
					Insts: []Inst{
						{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
						{Op: OpAdd, Dst: regValue(1), A: regValue(0), B: immediate(1)},
					},
					Term: Term{Kind: TermReturn, Value: regValue(1)},
				}},
			},
		)
	}
	plan, exact, evals, budgetHits := planInliningWithStats(m, callGraphSCCs(m), nil)
	if !exact || budgetHits != 0 {
		t.Fatalf("expected exact plan across 24 independent edges, exact=%v budgetHits=%d evals=%d", exact, budgetHits, evals)
	}
	if len(plan) != 24 {
		t.Fatalf("expected 24 planned edges, got %d", len(plan))
	}
	if evals > 1000 {
		t.Fatalf("component decomposition failed: expected tiny evals, got %d", evals)
	}
}

// Deep offset chain (> 16 adds) in memssa origins must resolve completely.
func TestMemSSAOffsetsBeyondDepth16(t *testing.T) {
	insts := []Inst{{Op: OpAlloc, Dst: regValue(0), A: immediate(64)}}
	for i := 1; i <= 24; i++ {
		insts = append(insts, Inst{Op: OpAdd, Dst: regValue(i), A: regValue(i - 1), B: immediate(8)})
	}
	fn := &Function{
		Name:   "deep_off",
		Result: ClassInt,
		Blocks: []Block{{Label: "entry", Insts: insts, Term: Term{Kind: TermReturn, Value: regValue(24)}}},
	}
	o := originsOf(fn, nil)
	o.computeOffsets(fn)
	off, ok := o.offset[24]
	if !ok || off.bytes != 24*8 {
		t.Fatalf("offset[24] = (%+v, %v), want bytes=%d", off, ok, 24*8)
	}
}

// Value-graph prover must resolve >8 chained wordAddress offsets and report Converged stats.
func TestVGProveWithStatsDeepWordAddressAndGamma(t *testing.T) {
	g := &vg.Graph{}
	base := g.Add(vg.Node{Op: "param", Imm: 0})
	eight := g.Add(vg.Node{Op: "const", Imm: 8})
	w0 := g.Add(vg.Node{Op: "world0"})
	val := g.Add(vg.Node{Op: "const", Imm: 42})
	cur := base
	for range 12 {
		cur = g.Add(vg.Node{Op: "add", Kids: []int32{cur, eight}})
	}
	none := g.Add(vg.Node{Op: "none"})
	idx0 := g.Add(vg.Node{Op: "const", Imm: 0})
	idx12 := g.Add(vg.Node{Op: "const", Imm: 12})
	st := g.Add(vg.Node{Op: "store", Kids: []int32{w0, cur, idx0, val, none}})
	w1 := g.Add(vg.Node{Op: "proj", Imm: 1, Kids: []int32{st}})
	ld := g.Add(vg.Node{Op: "load", Kids: []int32{w1, base, idx12}})
	ok, stats := vg.ProveWithStats(g, ld, val, 1<<14)
	if !ok {
		t.Fatalf("expected VG to forward load across 12-deep wordAddress chain, stats=%+v", stats)
	}
	if !stats.Converged || stats.BudgetExhausted {
		t.Fatalf("expected converged stats, got %+v", stats)
	}
}
