package vg

import "testing"

// callLoads builds load(proj1(call(w, none×4, args…)), base, 0) and
// load(w, base, 0) for a call with the given Imm, its arguments made by
// args from the graph and the base of the load.
func callLoads(imm uint64, args func(g *Graph, base int32) []int32, base func(g *Graph) int32) (g *Graph, after, before int32) {
	g = &Graph{}
	w := g.Add(Node{Op: "world0"})
	none := g.Add(Node{Op: "none"})
	b := base(g)
	kids := append([]int32{w, none, none, none, none}, args(g, b)...)
	e := g.Add(Node{Op: "call", Imm: imm, Text: "f", Kids: kids})
	w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
	zero := g.Add(Node{Op: "const"})
	after = g.Add(Node{Op: "load", Kids: []int32{w1, b, zero}})
	before = g.Add(Node{Op: "load", Kids: []int32{w, b, zero}})
	return g, after, before
}

// fresh allocates a block of 2 words in the initial world and returns its
// address.
func fresh(g *Graph) int32 {
	w := g.Add(Node{Op: "world0"})
	two := g.Add(Node{Op: "const", Imm: 2})
	a := g.Add(Node{Op: "alloc", Kids: []int32{w, two}})
	return g.Add(Node{Op: "proj", Kids: []int32{a}})
}

// A summarized call writes only its written arguments' blocks: a load of
// another block reads the world before it. A call that may write anything,
// or writes the loaded block (or a block that may be it), does not pass.
func TestSummarizedCallPassesLoadOfOtherBlock(t *testing.T) {
	param := func(i uint64) func(g *Graph) int32 {
		return func(g *Graph) int32 { return g.Add(Node{Op: "param", Imm: i}) }
	}
	passed := func(g *Graph, b int32) []int32 { return []int32{b} }
	otherParam := func(g *Graph, _ int32) []int32 { return []int32{g.Add(Node{Op: "param", Imm: 1})} }
	otherFresh := func(g *Graph, _ int32) []int32 {
		w := g.Add(Node{Op: "world0"})
		one := g.Add(Node{Op: "const", Imm: 1})
		a := g.Add(Node{Op: "alloc", Kids: []int32{w, one}})
		return []int32{g.Add(Node{Op: "proj", Kids: []int32{a}})}
	}
	for _, tc := range []struct {
		name string
		imm  uint64
		args func(g *Graph, base int32) []int32
		base func(g *Graph) int32
		want bool
	}{
		{"writes nothing, reads the passed block", 1 << 63, passed, param(0), true},
		{"writes a fresh block, loads a parameter's", 1<<63 | 1, otherFresh, param(0), true},
		{"writes a parameter's block, loads a fresh one", 1<<63 | 1, otherParam, fresh, true},
		{"writes the loaded block", 1<<63 | 1, passed, param(0), false},
		{"writes another parameter's block, which may be the loaded one", 1<<63 | 1, otherParam, param(0), false},
		{"may write anything", 0, otherFresh, param(0), false},
		{"writes a parameter it is not passed", 1<<63 | 2, otherFresh, param(0), false},
	} {
		g, after, before := callLoads(tc.imm, tc.args, tc.base)
		if got := Prove(g, after, before, 1<<12); got != tc.want {
			t.Errorf("%s: proved %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A value call is a value of its arguments: two calls of the same
// arguments are one, and of other arguments are not; a reading call reads
// the world as a load does — past an effect that keeps memory, not past a
// store that may reach its arguments.
func TestValueCalls(t *testing.T) {
	g := &Graph{}
	x := g.Add(Node{Op: "param", Imm: 0})
	y := g.Add(Node{Op: "param", Imm: 1})
	f1 := g.Add(Node{Op: "callv", Text: "f", Kids: []int32{x}})
	add := g.Add(Node{Op: "add", Kids: []int32{x, g.Add(Node{Op: "const"})}})
	f2 := g.Add(Node{Op: "callv", Text: "f", Kids: []int32{add}})
	fy := g.Add(Node{Op: "callv", Text: "f", Kids: []int32{y}})
	if !Prove(g, f1, f2, 1<<12) {
		t.Error("callv f(x) and f(x + 0) not proved equal")
	}
	if Prove(g, f1, fy, 1<<12) {
		t.Error("callv f(x) and f(y) proved equal")
	}

	w := g.Add(Node{Op: "world0"})
	none := g.Add(Node{Op: "none"})
	r0 := g.Add(Node{Op: "callr", Text: "f", Kids: []int32{w, x}})
	keeps := g.Add(Node{Op: "call", Imm: 1 << 63, Text: "h", Kids: []int32{w, none, none, none, none, x}})
	r1 := g.Add(Node{Op: "callr", Text: "f", Kids: []int32{g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{keeps}}), x}})
	if !Prove(g, r0, r1, 1<<12) {
		t.Error("callr past a call that writes nothing not proved equal")
	}
	store := g.Add(Node{Op: "store", Kids: []int32{w, y, g.Add(Node{Op: "const"}), x}})
	r2 := g.Add(Node{Op: "callr", Text: "f", Kids: []int32{g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{store}}), x}})
	if Prove(g, r0, r2, 1<<12) {
		t.Error("callr past a store of a block it may reach proved equal")
	}
	callv := g.Add(Node{Op: "callv", Text: "f", Kids: []int32{w, x}})
	if Prove(g, r0, callv, 1<<12) {
		t.Error("callr and callv of the same operands proved equal")
	}
}

// A store into a sealed block (a fresh block whose address is only ever a
// load or store base) cannot reach what a reading call reads; once the
// call is passed the block, the block is not sealed and the store may.
func TestReadingCallPassesSealedStore(t *testing.T) {
	for _, leak := range []bool{false, true} {
		g := &Graph{}
		w := g.Add(Node{Op: "world0"})
		x := g.Add(Node{Op: "param", Imm: 0})
		two := g.Add(Node{Op: "const", Imm: 2})
		zero := g.Add(Node{Op: "const"})
		a := g.Add(Node{Op: "alloc", Kids: []int32{w, two}})
		block := g.Add(Node{Op: "proj", Kids: []int32{a}})
		w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{a}})
		store := g.Add(Node{Op: "store", Kids: []int32{w1, block, zero, x}})
		w2 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{store}})
		arg := x
		if leak {
			arg = block
		}
		after := g.Add(Node{Op: "callr", Text: "f", Kids: []int32{w2, arg}})
		before := g.Add(Node{Op: "callr", Text: "f", Kids: []int32{w1, arg}})
		if got := Prove(g, after, before, 1<<12); got == leak {
			t.Errorf("leak %v: callr past the store proved %v", leak, got)
		}
	}
}

// A dead block holding a call's result is erased even when the call needs
// another allocation: the block's stored word, forwarded to the call's
// result, needs the call and not the block.
func TestEraseBlockStoringCallResult(t *testing.T) {
	g := &Graph{}
	w0 := g.Add(Node{Op: "world0"})
	none := g.Add(Node{Op: "none"})
	one := g.Add(Node{Op: "const", Imm: 1})
	zero := g.Add(Node{Op: "const"})
	a1 := g.Add(Node{Op: "alloc", Kids: []int32{w0, one}})
	p1 := g.Add(Node{Op: "proj", Kids: []int32{a1}})
	w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{a1}})
	c := g.Add(Node{Op: "call", Text: "f", Kids: []int32{w1, none, none, none, none, p1}})
	v := g.Add(Node{Op: "proj", Kids: []int32{c}})
	w2 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{c}})
	a2 := g.Add(Node{Op: "alloc", Kids: []int32{w2, one}})
	p2 := g.Add(Node{Op: "proj", Kids: []int32{a2}})
	w3 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{a2}})
	s := g.Add(Node{Op: "store", Kids: []int32{w3, p2, zero, v}})
	w4 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{s}})
	l := g.Add(Node{Op: "load", Kids: []int32{w4, p2, zero}})
	kept := g.Add(Node{Op: "outcome", Kids: []int32{zero, l, w4}})
	erased := g.Add(Node{Op: "outcome", Kids: []int32{zero, v, w2}})
	if !Prove(g, kept, erased, 1<<12) {
		t.Error("dead block of a call's result not erased")
	}
	// Returning the block keeps it.
	returned := g.Add(Node{Op: "outcome", Kids: []int32{zero, p2, w4}})
	if Prove(g, returned, erased, 1<<12) {
		t.Error("returned block erased")
	}
}

// A load of the world a loop leaves is the load of the exiting
// iteration's world: past the checked operation of each iteration, the
// load before the loop. A loop that stores to the loaded block keeps it.
func TestLoadOverLoopExit(t *testing.T) {
	for _, stores := range []bool{false, true} {
		g := &Graph{}
		w0 := g.Add(Node{Op: "world0"})
		none := g.Add(Node{Op: "none"})
		b := g.Add(Node{Op: "param", Imm: 0})
		n := g.Add(Node{Op: "param", Imm: 1})
		one := g.Add(Node{Op: "const", Imm: 1})
		minus := g.Add(Node{Op: "const", Imm: ^uint64(0)})
		i := g.Placeholder("mu", 1, "")
		w := g.Placeholder("mu", 1, "w")
		var e int32
		if stores {
			e = g.Add(Node{Op: "store", Kids: []int32{w, b, i, n}})
		} else {
			e = g.Add(Node{Op: "addck", Kids: []int32{w, i, one, none, none}})
		}
		next := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
		inc := g.Add(Node{Op: "add", Kids: []int32{i, one}})
		g.Patch(i, []int32{g.Add(Node{Op: "const"}), inc})
		g.Patch(w, []int32{w0, next})
		exit := g.Add(Node{Op: "setge", Kids: []int32{i, n}})
		after := g.Add(Node{Op: "load", Kids: []int32{g.Add(Node{Op: "eta", Imm: 1, Text: "w", Kids: []int32{exit, w}}), b, minus}})
		before := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, g.Add(Node{Op: "load", Kids: []int32{w0, b, minus}})}})
		if got := Prove(g, after, before, 1<<12); got == stores {
			t.Errorf("stores %v: load after the loop proved %v", stores, got)
		}
	}
}
