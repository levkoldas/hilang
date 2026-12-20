package vg

import "testing"

// memGraph builds graphs of arena programs as the backend encodes them:
// effects take the world first and yield proj 0, their result, and
// proj 1, the next world.
type memGraph struct {
	g    *Graph
	none int32
}

func newMemGraph() *memGraph {
	g := &Graph{}
	return &memGraph{g: g, none: g.Add(Node{Op: "none"})}
}

func (m *memGraph) c(v uint64) int32 { return m.g.Add(Node{Op: "const", Imm: v}) }

func (m *memGraph) param(i uint64) int32 { return m.g.Add(Node{Op: "param", Imm: i}) }

func (m *memGraph) proj(e int32, i uint64) int32 {
	return m.g.Add(Node{Op: "proj", Imm: i, Kids: []int32{e}})
}

// alloc returns the block of words words allocated in w and the world after.
func (m *memGraph) alloc(w int32, words uint64) (block, after int32) {
	e := m.g.Add(Node{Op: "alloc", Kids: []int32{w, m.c(words), m.none, m.none, m.none}})
	return m.proj(e, 0), m.proj(e, 1)
}

func (m *memGraph) store(w, base int32, index uint64, v int32) int32 {
	return m.proj(m.g.Add(Node{Op: "store", Kids: []int32{w, base, m.c(index), v, m.none}}), 1)
}

func (m *memGraph) load(w, base int32, index uint64) int32 {
	return m.g.Add(Node{Op: "load", Kids: []int32{w, base, m.c(index)}})
}

func (m *memGraph) call(w int32, target string, args ...int32) (result, after int32) {
	e := m.g.Add(Node{Op: "call", Text: target, Kids: append([]int32{w, m.none, m.none, m.none, m.none}, args...)})
	return m.proj(e, 0), m.proj(e, 1)
}

func (m *memGraph) op(op string, a, b int32) int32 { return m.g.Add(Node{Op: op, Kids: []int32{a, b}}) }

func (m *memGraph) outcome(v, w int32) int32 {
	return m.g.Add(Node{Op: "outcome", Kids: []int32{m.c(0), v, w}})
}

// A pair built, read through forwarded loads and dropped is no
// allocation: let p = (x, y) in p.1 + p.2 is x + y in the world before.
func TestDeadPairIsNoAllocation(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	x, y := m.param(0), m.param(1)
	p, w := m.alloc(w0, 2)
	w = m.store(w, p, 0, x)
	w = m.store(w, p, 1, y)
	before := m.outcome(m.op("add", m.load(w, p, 0), m.load(w, p, 1)), w)
	after := m.outcome(m.op("add", x, y), w0)
	if !Prove(m.g, before, after, 1<<16) {
		t.Fatal("a dead pair's allocation and stores not erased")
	}
}

// A tagged block matched on its known tag, and a block whose only
// reference is stored in another dead block, are erased together.
func TestNestedDeadBlocksAreErased(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	x := m.param(0)
	p, w := m.alloc(w0, 2)
	w = m.store(w, p, 0, m.c(1)) // tag
	w = m.store(w, p, 1, x)
	q, w := m.alloc(w, 1)
	w = m.store(w, q, 0, p)
	inner := m.load(w, q, 0)
	value := m.op("add", m.load(w, inner, 1), m.load(w, inner, 0))
	before := m.outcome(value, w)
	after := m.outcome(m.op("add", x, m.c(1)), w0)
	if !Prove(m.g, before, after, 1<<16) {
		t.Fatal("nested dead blocks not erased")
	}
}

// Elimination is refused whenever the block can be observed: each case
// is a before program whose stores an erasure would wrongly drop, and an
// after program equal to it exactly when they are dropped.
func TestObservedAllocationsAreKept(t *testing.T) {
	type programs struct{ before, after int32 }
	for _, tc := range []struct {
		name  string
		build func(m *memGraph, w0 int32) programs
	}{
		{"escapes through a call", func(m *memGraph, w0 int32) programs {
			// The callee reads the pair: without the stores it reads
			// other words.
			x, y := m.param(0), m.param(1)
			p, wa := m.alloc(w0, 2)
			w := m.store(m.store(wa, p, 0, x), p, 1, y)
			_, wb := m.call(w, "f", p)
			_, wc := m.call(wa, "f", p)
			return programs{m.outcome(m.c(0), wb), m.outcome(m.c(0), wc)}
		}},
		{"escapes through a gamma into the result", func(m *memGraph, w0 int32) programs {
			x, c := m.param(0), m.param(1)
			p, wa := m.alloc(w0, 1)
			q := m.param(2)
			r := m.g.Add(Node{Op: "gamma", Kids: []int32{c, p, q}})
			return programs{m.outcome(r, m.store(wa, p, 0, x)), m.outcome(r, wa)}
		}},
		{"escapes through a store into another block", func(m *memGraph, w0 int32) programs {
			x, q := m.param(0), m.param(1)
			p, wa := m.alloc(w0, 1)
			before := m.store(m.store(wa, p, 0, x), q, 0, p)
			after := m.store(wa, q, 0, p)
			return programs{m.outcome(m.c(0), before), m.outcome(m.c(0), after)}
		}},
		{"a load not forwarded", func(m *memGraph, w0 int32) programs {
			// Word 1 was never written: the load reads the block.
			x := m.param(0)
			p, wa := m.alloc(w0, 2)
			_, wb := m.call(m.store(wa, p, 0, x), "g")
			_, wc := m.call(w0, "g")
			return programs{m.outcome(m.load(wb, p, 1), wb), m.outcome(x, wc)}
		}},
		{"an overwritten word", func(m *memGraph, w0 int32) programs {
			// The worlds before and after the second store are one
			// modulo the block; a load of the word must not see them so.
			x, y := m.param(0), m.param(1)
			p, wa := m.alloc(w0, 1)
			w := m.store(m.store(wa, p, 0, x), p, 0, y)
			return programs{m.outcome(m.load(w, p, 0), w), m.outcome(x, w0)}
		}},
		{"an allocation of an unknown size", func(m *memGraph, w0 int32) programs {
			e := m.g.Add(Node{Op: "alloc", Kids: []int32{w0, m.param(0), m.none, m.none, m.none}})
			return programs{m.outcome(m.c(0), m.proj(e, 1)), m.outcome(m.c(0), w0)}
		}},
	} {
		m := newMemGraph()
		w0 := m.g.Add(Node{Op: "world0"})
		pr := tc.build(m, w0)
		if Prove(m.g, pr.before, pr.after, 1<<16) {
			t.Errorf("%s: an observed allocation was erased", tc.name)
		}
	}
}

// Only the observed allocation is kept: a dead block beside one that
// escapes is still erased.
func TestDeadBlockBesideEscapingBlock(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	x, y := m.param(0), m.param(1)
	escaping, wa := m.alloc(w0, 1)
	w1 := m.store(wa, escaping, 0, x)
	dead, wb := m.alloc(w1, 1)
	w2 := m.store(wb, dead, 0, y)
	_, w3 := m.call(w2, "f", escaping)
	before := m.outcome(m.load(w2, dead, 0), w3)
	_, wc := m.call(w1, "f", escaping)
	if !Prove(m.g, before, m.outcome(y, wc), 1<<16) {
		t.Fatal("a dead block beside an escaping one not erased")
	}
}

// A load passes a store into another block, and an allocation of another
// block, only when the blocks are known distinct: two allocations, or an
// allocation and a parameter's block. Two parameters may be one block,
// and a fresh block's words are not the words before its allocation. A
// call passes a fresh block's load only when the block's address reaches
// no effect.
func TestDistinctBlocksForwarding(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	q, r, y := m.param(0), m.param(1), m.param(2)
	p, wa := m.alloc(w0, 1)
	if !Prove(m.g, m.load(m.store(wa, p, 0, y), q, 0), m.load(w0, q, 0), 1<<16) {
		t.Error("a parameter's word read past an allocation and a store into it not proved")
	}
	if !Prove(m.g, m.load(m.store(wa, q, 0, y), p, 0), m.load(wa, p, 0), 1<<16) {
		t.Error("a fresh block's word read past a store into a parameter's block not proved")
	}
	if Prove(m.g, m.load(m.store(w0, r, 0, y), q, 0), m.load(w0, q, 0), 1<<16) {
		t.Error("a parameter's word read past a store into another parameter's block")
	}
	if Prove(m.g, m.load(wa, p, 0), m.load(w0, p, 0), 1<<16) {
		t.Error("a fresh block's word read past its own allocation")
	}
	sealed, ws := m.alloc(w0, 1)
	ws = m.store(ws, sealed, 0, y)
	_, wc := m.call(ws, "g", q)
	if !Prove(m.g, m.load(wc, sealed, 0), y, 1<<16) {
		t.Error("a sealed block's word not read past a call")
	}
	open, wo := m.alloc(w0, 1)
	wo = m.store(wo, open, 0, y)
	_, wd := m.call(wo, "g", open)
	if Prove(m.g, m.load(wd, open, 0), y, 1<<16) {
		t.Error("a block passed to a call read past the call")
	}
	stored, wt := m.alloc(w0, 1)
	wt = m.store(m.store(wt, stored, 0, y), q, 0, stored)
	_, we := m.call(wt, "g")
	if Prove(m.g, m.load(we, stored, 0), y, 1<<16) {
		t.Error("a block stored in memory read past a call")
	}
}

// An array's words are addressed past its header, at block + 8: the
// displaced address and a vector program reading it as its arrays keep
// the block sealed, so its header is read past a call. Passing the
// displaced address to the call, storing it, or a vector program
// reading it as its scalar (which reaches its result) unseals it.
func TestSealedDisplacedBlock(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	q, y := m.param(0), m.param(1)
	minusOne := ^uint64(0)
	// array returns a block holding y at its header, its address past
	// the header, and the world after the header's store and a vector
	// reduction over the array by program prog.
	array := func(prog string) (arr, r, w int32) {
		b, w := m.alloc(w0, 2)
		arr = m.op("add", b, m.c(8))
		w = m.store(w, arr, minusOne, y)
		v := m.g.Add(Node{Op: "vector", Text: prog, Kids: []int32{w, m.none, arr, arr, m.c(1)}})
		return arr, m.proj(v, 0), m.proj(v, 1)
	}
	arr, r, w := array("reduce-add:mul x y")
	_, wc := m.call(w, "g", q, r)
	if !Prove(m.g, m.load(wc, arr, minusOne), y, 1<<16) {
		t.Error("a sealed array's header not read past a call")
	}
	arr, r, w = array("reduce-add:mul x y")
	_, wc = m.call(w, "g", r, arr)
	if Prove(m.g, m.load(wc, arr, minusOne), y, 1<<16) {
		t.Error("an array passed to a call read past the call")
	}
	arr, r, w = array("reduce-add:mul x y")
	_, wc = m.call(m.store(w, q, 0, arr), "g", r)
	if Prove(m.g, m.load(wc, arr, minusOne), y, 1<<16) {
		t.Error("an array stored in memory read past a call")
	}
	arr, r, w = array("reduce-add:add x c")
	_, wc = m.call(w, "g", r)
	if Prove(m.g, m.load(wc, arr, minusOne), y, 1<<16) {
		t.Error("an array a vector program adds to its result read past a call")
	}
}

// let p = if c then (x, y) else (y, x) in p.1: the load through the
// choice of blocks is the choice of the loads, each forwarded on its
// path, and both blocks are erased. When one block escapes on its path,
// the choice keeps it.
func TestLoadThroughChoiceOfBlocks(t *testing.T) {
	for _, escapes := range []bool{false, true} {
		m := newMemGraph()
		w0 := m.g.Add(Node{Op: "world0"})
		x, y, c := m.param(0), m.param(1), m.param(2)
		p1, w1 := m.alloc(w0, 2)
		w1 = m.store(m.store(w1, p1, 0, x), p1, 1, y)
		p2, w2 := m.alloc(w0, 2)
		w2 = m.store(m.store(w2, p2, 0, y), p2, 1, x)
		after2 := w0
		if escapes {
			_, w2 = m.call(w2, "f", p2)
			_, after2 = m.call(w0, "f", p2)
		}
		w := m.g.Add(Node{Op: "gamma", Text: "w", Kids: []int32{c, w1, w2}})
		p := m.g.Add(Node{Op: "gamma", Kids: []int32{c, p1, p2}})
		before := m.outcome(m.load(w, p, 0), w)
		after := m.outcome(m.g.Add(Node{Op: "gamma", Kids: []int32{c, x, y}}),
			m.g.Add(Node{Op: "gamma", Text: "w", Kids: []int32{c, w0, after2}}))
		if got := Prove(m.g, before, after, 1<<16); got == escapes {
			t.Errorf("escaping block %v: proved %v", escapes, got)
		}
	}
}

// loopBlock is p = (a); while p.1 < 10: p = (p.1 + 1) with body applied
// to the world after the new block is built (it returns the next world),
// and the loop's exit value and world.
func loopBlock(m *memGraph, w0 int32, body func(w, p, x int32) int32) (value, world int32) {
	a := m.param(0)
	p0, wa := m.alloc(w0, 1)
	we := m.store(wa, p0, 0, a)
	w := m.g.Placeholder("mu", 1, "w")
	p := m.g.Placeholder("mu", 1, "")
	x := m.load(w, p, 0)
	p1, wb := m.alloc(w, 1)
	wn := body(m.store(wb, p1, 0, m.op("add", x, m.c(1))), p, x)
	m.g.Patch(w, []int32{we, wn})
	m.g.Patch(p, []int32{p0, p1})
	exit := m.op("xor", m.op("setlt", x, m.c(10)), m.c(1))
	return m.g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, x}}), m.g.Add(Node{Op: "eta", Imm: 1, Text: "w", Kids: []int32{exit, w}})
}

// fieldLoop is x = a; while x < 10: x = x + 1 with its world threaded
// through world, which gives the world after an iteration.
func fieldLoop(m *memGraph, w0 int32, world func(w, x int32) int32) (value, out int32) {
	x := m.g.Placeholder("mu", 1, "")
	m.g.Patch(x, []int32{m.param(0), m.op("add", x, m.c(1))})
	w := m.g.Placeholder("mu", 1, "w")
	m.g.Patch(w, []int32{w0, world(w, x)})
	exit := m.op("xor", m.op("setlt", x, m.c(10)), m.c(1))
	return m.g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, x}}), m.g.Add(Node{Op: "eta", Imm: 1, Text: "w", Kids: []int32{exit, w}})
}

// A block carried around a loop by a mu, rebuilt every iteration, is
// its field carried by a mu: the loads through the mu of blocks are the
// mu of the loads, forwarded on each edge, and every block is erased.
func TestLoopCarriedBlockIsErased(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	v, w := loopBlock(m, w0, func(w, _, _ int32) int32 { return w })
	av, aw := fieldLoop(m, w0, func(w, _ int32) int32 { return w })
	if !Prove(m.g, m.outcome(v, w), m.outcome(av, aw), 1<<16) {
		t.Fatal("a loop-carried block not erased")
	}
}

// A loop-carried block is kept when it escapes in the loop, and its
// field is not the stored value once the block is written through the
// mu of blocks.
func TestLoopCarriedBlockObserved(t *testing.T) {
	m := newMemGraph()
	w0 := m.g.Add(Node{Op: "world0"})
	v, w := loopBlock(m, w0, func(w, _, x int32) int32 {
		_, after := m.call(w, "f", x)
		return after
	})
	av, aw := fieldLoop(m, w0, func(w, x int32) int32 {
		_, after := m.call(w, "f", x)
		return after
	})
	if !Prove(m.g, m.outcome(v, w), m.outcome(av, aw), 1<<16) {
		t.Fatal("a loop-carried block beside a call not erased")
	}
	for name, body := range map[string]func(w, p, x int32) int32{
		"passed to a call": func(w, p, _ int32) int32 {
			_, after := m.call(w, "f", p)
			return after
		},
		"written through the mu": func(w, p, _ int32) int32 { return m.store(w, p, 0, m.c(7)) },
	} {
		v, w := loopBlock(m, w0, body)
		if Prove(m.g, m.outcome(v, w), m.outcome(av, aw), 1<<16) {
			t.Errorf("%s: an observed loop-carried block was erased", name)
		}
	}
}
