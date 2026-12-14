package backend

import (
	"slices"
	"testing"

	"hilang/internal/hash"
)

func TestSaturationMergesStrengthReducedForms(t *testing.T) {
	g := newEgraph(X86_64, nil)
	x := g.leaf(0)
	lhs := g.op(OpAdd, g.op(OpMul, x, g.konst(3)), g.konst(0))
	rhs := g.op(OpAdd, g.op(OpShl, x, g.konst(1)), x)
	iters, saturated := g.saturate(egMaxIters)
	if !saturated {
		t.Fatalf("not saturated after %d iterations", iters)
	}
	if g.find(lhs) != g.find(rhs) {
		t.Fatal("x*3+0 and (x<<1)+x are in different classes")
	}
}

func TestExtractionPreservesEqualCostChoice(t *testing.T) {
	for _, constantFirst := range []bool{false, true} {
		g := newEgraph(X86_64, nil)
		var x, one int32
		if constantFirst {
			one, x = g.konst(1), g.leaf(0)
		} else {
			x, one = g.leaf(0), g.konst(1)
		}
		shift := g.opNode(OpShl, x, one)
		add := g.opNode(OpAdd, x, x)
		g.ruleUnion(ruleMulPow2, shift, add)
		if g.find(shift) != g.find(add) {
			t.Fatal("x<<1 and x+x did not merge")
		}
		live := make([]bool, len(g.nodes))
		live[x] = true
		// If x finishes first, x+x is ready before x<<1. If the
		// constant finishes first, both are ready on x and node ID wins.
		want := add
		if constantFirst {
			want = shift
		}
		best := g.extract(live, []int32{shift})
		if got := best[g.find(shift)].node; got != want {
			t.Fatalf("constant first %t: chose node %d, want %d", constantFirst, got, want)
		}
	}
}

func TestEgraphBlobRoundTrip(t *testing.T) {
	fn := prFunction()
	e := &elaborator{fn: fn, cfg: analyzeCFG(fn), g: newEgraph(X86_64, nil), classOf: map[int]int32{},
		termClass: map[int]int32{}, defBlock: map[int]int{}, pure: map[string]bool{"g": true}}
	e.build()
	for _, stage := range []string{"built", "saturated"} {
		blob := e.encode(0)
		back, err := decodeElaborator(blob)
		if err != nil {
			t.Fatalf("%s: %v", stage, err)
		}
		if string(back.encode(0)) != string(blob) {
			t.Fatalf("%s: blob changes across a round trip", stage)
		}
		e.g.saturate(egMaxIters)
	}
	if _, err := decodeElaborator([]byte("HILEG1\x05ab")); err == nil {
		t.Fatal("truncated blob decoded")
	}
}

func TestExtractionMaterializesIndependentInstructionRows(t *testing.T) {
	fn := prFunction()
	e := &elaborator{fn: fn, cfg: analyzeCFG(fn), g: newEgraph(X86_64, nil), classOf: map[int]int32{},
		termClass: map[int]int32{}, defBlock: map[int]int{}}
	e.build()
	out, err := decodeEgraphBlob(e.encode(0), true)
	if err != nil {
		t.Fatal(err)
	}
	out.cfg = analyzeCFG(out.fn)
	out.best = out.g.extract(liveLeaves(out), out.rootClasses())
	if !out.elaborate() {
		t.Fatal("failed to extract the partial redundancy fixture")
	}
	if err := verifySSA(out.fn); err != nil {
		t.Fatal(err)
	}
	prior := cloneFunction(out.fn)
	first := &out.fn.Blocks[0]
	first.Insts = append(first.Insts, Inst{Op: OpStore, A: immediate(8), C: immediate(13)})
	if !blocksEquivalent(prior.Blocks[1:], out.fn.Blocks[1:]) {
		t.Fatal("adding an instruction to the entry overwrote a later block")
	}
}

func TestExtractionRejectsInvalidPendingNode(t *testing.T) {
	g := newEgraph(X86_64, nil)
	g.konst(0)
	g.pending = []int32{-1}
	e := &elaborator{fn: prFunction(), g: g}
	const want = "backend: egraph blob: pending node out of range"
	if _, err := decodeEgraphBlob(e.encode(0), true); err == nil || err.Error() != want {
		t.Fatalf("decoded with error %v, want %q", err, want)
	}
}

func TestEgraphBlobValidatesBothForests(t *testing.T) {
	validParents := [3]int32{0, 2, 0}
	validProof := [3]int32{1, 2, -1}
	for _, tc := range []struct {
		name           string
		parents, proof [3]int32
		err            string
	}{
		{"forward but acyclic", validParents, validProof, ""},
		{"proof self link", validParents, [3]int32{0, 2, -1}, "cyclic proof forest"},
		{"parent cycle", [3]int32{0, 2, 1}, validProof, "cyclic union-find"},
		{"both cycles", [3]int32{0, 2, 1}, [3]int32{1, 0, -1}, "cyclic proof forest"},
		{"root above member", [3]int32{1, 1, 1}, validProof, "class root above member"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := newEgraph(X86_64, nil)
			for i := range tc.parents {
				g.konstNode(uint64(i))
			}
			for i := range g.nodes {
				g.nodes[i].imm = 7
				g.proofWhy[i] = whyCongruence
			}
			g.parent, g.proofNext = tc.parents[:], tc.proof[:]
			e := &elaborator{fn: prFunction(), g: g}
			decoded, err := decodeElaborator(e.encode(0))
			if tc.err != "" {
				if err == nil || err.Error() != "backend: egraph blob: "+tc.err {
					t.Fatalf("decoded with error %v, want %q", err, tc.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			for i, p := range tc.proof {
				if decoded.g.proofNext[i] != p || decoded.g.find(int32(i)) != 0 {
					t.Fatalf("decoder changed the proof or equivalence class of node %d", i)
				}
			}
		})
	}
}

func TestUnsoundRuleRefused(t *testing.T) {
	g := newEgraph(X86_64, nil)
	x := g.leaf(0)
	inc := g.op(OpAdd, x, g.konst(1))
	g.ruleUnion(ruleAddZero, inc, x) // claims x+1 ≡ x
	if g.find(inc) == g.find(x) {
		t.Fatal("unsound union applied")
	}
	if g.refused != 1 || len(g.claims) != 0 {
		t.Fatalf("refused %d, claims %d", g.refused, len(g.claims))
	}
	g.ruleUnion(ruleSubConst, g.op(OpSub, x, g.konst(^uint64(0))), inc) // x - (-1) ≡ x + 1
	if g.refused != 1 || len(g.claims) != 1 || g.claims[0].relation != relRing {
		t.Fatalf("sound union: refused %d, claims %+v", g.refused, g.claims)
	}
}

func TestBaseCacheClone(t *testing.T) {
	elab := func(fn *Function) *elaborator {
		e := &elaborator{fn: fn, cfg: analyzeCFG(fn), g: newEgraph(X86_64, nil), classOf: map[int]int32{},
			termClass: map[int]int32{}, defBlock: map[int]int{}, pure: map[string]bool{"g": true}}
		e.build()
		e.g.saturate(egMaxIters)
		return e
	}
	base := elab(prFunction())
	var h hash.Hash
	h[0] = 0xbc
	cached, err := cachedBase(h, base.encode(0))
	if err != nil {
		t.Fatal(err)
	}
	nodes := len(cached.nodes)
	v := regValue
	other := &Function{Name: "k", Params: make([]Class, 2), Facts: Facts{}, Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
		{Op: OpLoadParam, Dst: v(1), B: immediate(1)},
		{Op: OpAdd, Dst: v(2), A: v(0), B: v(1)},
		{Op: OpMul, Dst: v(3), A: v(2), B: immediate(3)},
		{Op: OpSub, Dst: v(4), A: v(3), B: v(0)},
	}, Term: Term{Kind: TermReturn, Value: v(4)}}}}
	for _, fn := range []*Function{prFunction(), other} {
		e := elab(fn)
		again, err := cachedBase(h, nil)
		if err != nil || again != cached {
			t.Fatalf("cache miss: %v", err)
		}
		e.mergeInto(again.clone())
		e.g.saturate(egMaxIters)
		if len(e.g.nodes) < nodes {
			t.Fatalf("merged graph has %d nodes, base %d", len(e.g.nodes), nodes)
		}
		if len(cached.nodes) != nodes {
			t.Fatalf("cached base grew from %d to %d nodes", nodes, len(cached.nodes))
		}
	}
}

func TestEgraphCloneKeepsUseRowsIndependent(t *testing.T) {
	g := newEgraph(X86_64, nil)
	x, y, k := g.leaf(0), g.leaf(1), g.konst(4)
	left, right := g.opNode(OpAdd, x, k), g.opNode(OpSub, y, k)

	cloned := g.clone()
	newUser := cloned.opNode(OpXor, x, y)
	if got := cloned.uses[y]; !slices.Equal(got, []int32{right, newUser}) {
		t.Fatalf("adding a user of x overwrote y's original dependency: %v", got)
	}
	if !slices.Equal(g.uses[x], []int32{left}) || !slices.Equal(g.uses[y], []int32{right}) {
		t.Fatal("adding a user to the clone changed the base graph")
	}
}

func TestEgraphLiveLeavesFollowCurrentFunction(t *testing.T) {
	const param = 6001
	r := regValue
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: r(param), B: immediate(0)},
			{Op: OpAdd, Dst: r(1), A: r(param), B: immediate(2)},
			{Op: OpMov, Dst: r(2), A: r(1)},
		}, Term: Term{Kind: TermReturn, Value: r(2)}},
		{Label: "dead", Insts: []Inst{{Op: OpCall, Dst: r(3), Target: "g"}},
			Term: Term{Kind: TermReturn, Value: r(3)}},
	}}
	g := newEgraph(X86_64, nil)
	// The base has leaves for registers whose new definitions are now
	// floating, copied, or unreachable. They must not replace those values.
	keep, floating, copy, dead := g.leaf(param), g.leaf(1), g.leaf(2), g.leaf(3)
	e := &elaborator{fn: fn, cfg: analyzeCFG(fn), g: g, classOf: map[int]int32{}, termClass: map[int]int32{}}
	e.build()
	live := liveLeaves(e)
	if !live[keep] || live[floating] || live[copy] || live[dead] {
		t.Fatalf("extraction kept the wrong leaves: %v", live)
	}
}
