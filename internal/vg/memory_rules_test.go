package vg

import "testing"

// atomicLoads builds load(proj1(atomic(w, …, block, word, operands)), base,
// index) and load(w, base, index) in one graph.
func atomicLoads(op string, imm uint64, base func(g *Graph) int32, word uint64) (g *Graph, after, before int32) {
	g = &Graph{}
	w := g.Add(Node{Op: "world0"})
	none := g.Add(Node{Op: "none"})
	shared := g.Add(Node{Op: "param", Imm: 0})
	i := g.Add(Node{Op: "param", Imm: 1})
	kids := []int32{w, none, none, none, none, shared, i}
	if op != "get" {
		kids = append(kids, g.Add(Node{Op: "const", Imm: 7}))
	}
	e := g.Add(Node{Op: "atomic", Imm: imm, Text: op, Kids: kids})
	w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
	b := base(g)
	k := g.Add(Node{Op: "const", Imm: word})
	if word == ^uint64(0) {
		k = i
	}
	after = g.Add(Node{Op: "load", Kids: []int32{w1, b, k}})
	before = g.Add(Node{Op: "load", Kids: []int32{w, b, k}})
	return g, after, before
}

func TestAtomicPassesLoadOfOtherWord(t *testing.T) {
	param := func(g *Graph) int32 { return g.Add(Node{Op: "param", Imm: 2}) }
	shared := func(g *Graph) int32 { return g.Add(Node{Op: "param", Imm: 0}) }
	data := func(g *Graph) int32 { return g.Add(Node{Op: "dataaddr", Text: "hi%stdout"}) }
	for _, tc := range []struct {
		name   string
		op     string
		imm    uint64
		base   func(*Graph) int32
		word   uint64
		proved bool
	}{
		{"get of a parameter's word", "get", 0, param, 3, true},
		{"get of the shared block's header", "get", 0, shared, ^uint64(0) - 1, true},
		{"runtime lock", "get", 1, param, 3, false},
		{"output buffer", "get", 0, data, 3, false},
		{"set of the loaded word", "set", 0, shared, ^uint64(0), false},
		{"add of an unknown word", "add", 0, param, 3, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, after, before := atomicLoads(tc.op, tc.imm, tc.base, tc.word)
			if got := Prove(g, after, before, 1<<16); got != tc.proved {
				t.Fatalf("proved %v, want %v", got, tc.proved)
			}
		})
	}
}

// A checked operation on constants that cannot overflow leaves the world
// as it was; one that overflows traps and does not.
func TestUntrappedCheckedOperationKeepsWorld(t *testing.T) {
	for _, tc := range []struct {
		x      uint64
		proved bool
	}{{2, true}, {1<<63 - 1, false}} {
		g := &Graph{}
		w := g.Add(Node{Op: "world0"})
		none := g.Add(Node{Op: "none"})
		e := g.Add(Node{Op: "addck", Kids: []int32{w, g.Add(Node{Op: "const", Imm: tc.x}), g.Add(Node{Op: "const", Imm: 1}), none, none}})
		after := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
		if got := Prove(g, after, w, 1<<16); got != tc.proved {
			t.Fatalf("addck %d + 1: proved %v, want %v", tc.x, got, tc.proved)
		}
	}
}

// R ∧ (a ∨ b) and (R ∧ a) ∨ (R ∧ b) have one truth table; R ∧ a does not.
func TestPropositionalEquivalence(t *testing.T) {
	g := &Graph{}
	atom := func(i uint64) int32 {
		return g.Add(Node{Op: "setlt", Kids: []int32{g.Add(Node{Op: "param", Imm: i}), g.Add(Node{Op: "param", Imm: 9})}})
	}
	bin := func(op string, x, y int32) int32 { return g.Add(Node{Op: op, Kids: []int32{x, y}}) }
	r, a, b := atom(0), atom(1), atom(2)
	lhs := bin("and", r, bin("or", a, b))
	rhs := bin("or", bin("and", r, a), bin("and", r, b))
	if !Prove(g, lhs, rhs, 1<<16) {
		t.Fatal("R ∧ (a ∨ b) not proved equal to (R ∧ a) ∨ (R ∧ b)")
	}
	if Prove(g, lhs, bin("and", r, a), 1<<16) {
		t.Fatal("R ∧ (a ∨ b) proved equal to R ∧ a")
	}
	one := g.Add(Node{Op: "const", Imm: 1})
	if !Prove(g, bin("or", a, bin("xor", a, one)), one, 1<<16) {
		t.Fatal("a ∨ ¬a not proved 1")
	}
}

// choice(c, x, ¬c, y) is gamma(c, x, y): a bare condition and its negation
// are complementary under the condition that always holds.
func TestChoiceOfBareComplementsIsGamma(t *testing.T) {
	g := &Graph{}
	x, y := g.Add(Node{Op: "param", Imm: 0}), g.Add(Node{Op: "param", Imm: 1})
	c := g.Add(Node{Op: "setlt", Kids: []int32{x, y}})
	nc := g.Add(Node{Op: "xor", Kids: []int32{c, g.Add(Node{Op: "const", Imm: 1})}})
	ch := g.Add(Node{Op: "choice", Kids: []int32{c, x, nc, y}})
	if !Prove(g, ch, g.Add(Node{Op: "gamma", Kids: []int32{c, x, y}}), 1<<16) {
		t.Fatal("choice(c, x, ¬c, y) not proved equal to gamma(c, x, y)")
	}
	if Prove(g, ch, g.Add(Node{Op: "gamma", Kids: []int32{c, y, x}}), 1<<16) {
		t.Fatal("choice(c, x, ¬c, y) proved equal to gamma(c, y, x)")
	}
}

// A word load reads past a byte store into another fresh block, but not
// past one into its own block or into a block of unknown origin.
func TestLoadPassesByteStoreToOtherBlock(t *testing.T) {
	for _, tc := range []struct {
		name   string
		target int // 0: the other fresh block, 1: the loaded block, 2: a parameter
		proved bool
	}{
		{"other fresh block", 0, true},
		{"loaded block", 1, false},
		{"parameter block", 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := &Graph{}
			k := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
			none := g.Add(Node{Op: "none"})
			w := g.Add(Node{Op: "world0"})
			alloc := func(w int32) (int32, int32) {
				e := g.Add(Node{Op: "alloc", Kids: []int32{w, k(2), none, none, none}})
				return g.Add(Node{Op: "proj", Kids: []int32{e}}), g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
			}
			b1, w1 := alloc(w)
			b2, w2 := alloc(w1)
			v := g.Add(Node{Op: "param", Imm: 0})
			st := g.Add(Node{Op: "store", Kids: []int32{w2, b1, k(1), v, none}})
			w3 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{st}})
			target := []int32{b2, b1, g.Add(Node{Op: "param", Imm: 1})}[tc.target]
			i := g.Add(Node{Op: "param", Imm: 2})
			byte := g.Add(Node{Op: "and", Kids: []int32{g.Add(Node{Op: "param", Imm: 3}), k(255)}})
			sb := g.Add(Node{Op: "storeb", Kids: []int32{w3, g.Add(Node{Op: "add", Kids: []int32{target, i}}), k(8), byte, none}})
			w4 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{sb}})
			load := g.Add(Node{Op: "load", Kids: []int32{w4, b1, k(1)}})
			if got := Prove(g, load, v, 1<<16); got != tc.proved {
				t.Fatalf("proved %v, want %v", got, tc.proved)
			}
		})
	}
}

// A comparison c and its negation, each a negation of the other, still
// decide the gammas inside an arm: gamma(c, f(gamma(c, x, y)), f(y)) is
// f(y) under ¬c and f(x) under c. And gamma(c, x + a, x) is x + gamma(c,
// a, 0), not x + gamma(c, 0, a).
func TestGammaRulesOnMutualNegationsAndIdentities(t *testing.T) {
	g := &Graph{}
	one := g.Add(Node{Op: "const", Imm: 1})
	zero := g.Add(Node{Op: "const", Imm: 0})
	x, y, a := g.Add(Node{Op: "param", Imm: 0}), g.Add(Node{Op: "param", Imm: 1}), g.Add(Node{Op: "param", Imm: 2})
	c := g.Add(Node{Op: "setlt", Kids: []int32{x, y}})
	nc := g.Add(Node{Op: "xor", Kids: []int32{c, one}})
	g.Add(Node{Op: "xor", Kids: []int32{nc, one}}) // (c ⊕ 1) ⊕ 1, met with c
	neg := func(v int32) int32 { return g.Add(Node{Op: "sub", Kids: []int32{zero, v}}) }
	inner := g.Add(Node{Op: "gamma", Kids: []int32{c, x, y}})
	lhs := g.Add(Node{Op: "gamma", Kids: []int32{c, neg(inner), neg(y)}})
	rhs := g.Add(Node{Op: "gamma", Kids: []int32{c, neg(x), neg(y)}})
	if !Prove(g, lhs, rhs, 1<<16) {
		t.Fatal("gamma(c, -gamma(c, x, y), -y) not proved gamma(c, -x, -y)")
	}
	if Prove(g, lhs, g.Add(Node{Op: "gamma", Kids: []int32{c, neg(y), neg(y)}}), 1<<16) {
		t.Fatal("gamma(c, -gamma(c, x, y), -y) proved -y")
	}
	add := func(p, q int32) int32 { return g.Add(Node{Op: "add", Kids: []int32{p, q}}) }
	arms := g.Add(Node{Op: "gamma", Kids: []int32{c, add(x, a), x}})
	if !Prove(g, arms, add(x, g.Add(Node{Op: "gamma", Kids: []int32{c, a, zero}})), 1<<16) {
		t.Fatal("gamma(c, x + a, x) not proved x + gamma(c, a, 0)")
	}
	if Prove(g, arms, add(x, g.Add(Node{Op: "gamma", Kids: []int32{c, zero, a}})), 1<<16) {
		t.Fatal("gamma(c, x + a, x) proved x + gamma(c, 0, a)")
	}
}

// A load of a block whose address is computed without an allocation (a
// call's result before it) reads past a store into the allocated block;
// one through an address loaded after the allocation, which may be the
// allocation's, does not.
func TestLoadPassesStoreIntoLaterAllocation(t *testing.T) {
	for _, tc := range []struct {
		name    string
		escaped bool
		proved  bool
	}{
		{"address before the allocation", false, true},
		{"address loaded after the allocation", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := &Graph{}
			k := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
			none := g.Add(Node{Op: "none"})
			w := g.Add(Node{Op: "world0"})
			cell := g.Add(Node{Op: "param", Imm: 0})
			call := g.Add(Node{Op: "call", Imm: 1 << 63, Text: "f", Kids: []int32{w, none, none, none, none, cell}})
			base := g.Add(Node{Op: "proj", Kids: []int32{call}})
			w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{call}})
			before := g.Add(Node{Op: "load", Kids: []int32{w1, base, k(0)}})
			e := g.Add(Node{Op: "alloc", Kids: []int32{w1, k(2), none, none, none}})
			fresh := g.Add(Node{Op: "proj", Kids: []int32{e}})
			w2 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{e}})
			if tc.escaped {
				// The fresh address is stored into the cell, a call may
				// rewrite the cell, and the address is loaded back.
				st := g.Add(Node{Op: "store", Kids: []int32{w2, cell, k(0), fresh, none}})
				w2 = g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{st}})
				c := g.Add(Node{Op: "call", Imm: 1<<63 | 1, Text: "g", Kids: []int32{w2, none, none, none, none, cell}})
				w2 = g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{c}})
				base = g.Add(Node{Op: "load", Kids: []int32{w2, cell, k(0)}})
				before = g.Add(Node{Op: "load", Kids: []int32{w2, base, k(0)}})
			}
			st := g.Add(Node{Op: "store", Kids: []int32{w2, fresh, k(0), k(7), none}})
			w3 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{st}})
			after := g.Add(Node{Op: "load", Kids: []int32{w3, base, k(0)}})
			if got := Prove(g, after, before, 1<<16); got != tc.proved {
				t.Fatalf("proved %v, want %v", got, tc.proved)
			}
		})
	}
}

// scaledAccess builds base x + 8·z for a parameter x, with z a loop
// counter (pointer-free) or, with fromBlock, the word distance from x to
// a fresh block: (block − x) >> 3. It returns the graph, the world after
// a store of 7 into the block, the world before it, x, z and the base.
func scaledAccess(fromBlock bool) (g *Graph, stored, w1, x, z, base int32) {
	g = &Graph{}
	w := g.Add(Node{Op: "world0"})
	x = g.Add(Node{Op: "param", Imm: 0})
	zero := g.Add(Node{Op: "const"})
	one := g.Add(Node{Op: "const", Imm: 1})
	a := g.Add(Node{Op: "alloc", Kids: []int32{w, g.Add(Node{Op: "const", Imm: 2})}})
	block := g.Add(Node{Op: "proj", Kids: []int32{a}})
	w1 = g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{a}})
	store := g.Add(Node{Op: "store", Kids: []int32{w1, block, zero, g.Add(Node{Op: "const", Imm: 7})}})
	stored = g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{store}})
	if fromBlock {
		z = g.Add(Node{Op: "shr", Kids: []int32{g.Add(Node{Op: "sub", Kids: []int32{block, x}}), g.Add(Node{Op: "const", Imm: 3})}})
	} else {
		z = g.Placeholder("mu", 1, "")
		g.Patch(z, []int32{zero, g.Add(Node{Op: "add", Kids: []int32{z, one}})})
	}
	base = g.Add(Node{Op: "add", Kids: []int32{x, g.Add(Node{Op: "mul", Kids: []int32{z, g.Add(Node{Op: "const", Imm: 8})}})}})
	return g, stored, w1, x, z, base
}

// A word access at x + 8·z with z a counter is the access at base x and
// index z + i.
func TestScaledIndexMovesCounterIntoIndex(t *testing.T) {
	g, _, w1, x, z, base := scaledAccess(false)
	two := g.Add(Node{Op: "const", Imm: 2})
	a := g.Add(Node{Op: "load", Kids: []int32{w1, base, two}})
	b := g.Add(Node{Op: "load", Kids: []int32{w1, x, g.Add(Node{Op: "add", Kids: []int32{z, two}})}})
	if !Prove(g, a, b, 1<<12) {
		t.Fatal("load at x + 8·k, 2 not proved equal to load at x, k + 2")
	}
}

// An index computed from a fresh block's address may carry the access
// into that block: x + 8·((block − x) >> 3) is the block's first word,
// so a load there must not read past the store into the block, though
// base x alone is a parameter's.
func TestScaledIndexKeepsBlockOfPointerIndex(t *testing.T) {
	g, stored, w1, _, _, base := scaledAccess(true)
	zero := g.Add(Node{Op: "const"})
	after := g.Add(Node{Op: "load", Kids: []int32{stored, base, zero}})
	before := g.Add(Node{Op: "load", Kids: []int32{w1, base, zero}})
	if Prove(g, after, before, 1<<12) {
		t.Fatal("load through a block-derived index proved to read past the block's store")
	}
}

// Nested gammas on two atoms meet in either nesting order: gamma(c1,
// gamma(c2, a, b), gamma(c2, c, d)) is gamma(c2, gamma(c1, a, c),
// gamma(c1, b, d)), for value and world choices alike, and two choices
// each nested inside the other's else arm meet when their conditions
// exclude each other. Transposing the arms the wrong way, or nesting
// overlapping conditions in the other order, is not proved.
func TestNestedGammasMeetInEitherOrder(t *testing.T) {
	for _, w := range []string{"", "w"} {
		for _, tc := range []struct {
			name  string
			build func(g *Graph, gamma func(c, t, f int32) int32, c1, c2, x, y, a, b, c, d int32) (int32, int32)
			want  bool
		}{
			{"transposed", func(g *Graph, gamma func(c, t, f int32) int32, c1, c2, _, _, a, b, c, d int32) (int32, int32) {
				return gamma(c1, gamma(c2, a, b), gamma(c2, c, d)), gamma(c2, gamma(c1, a, c), gamma(c1, b, d))
			}, true},
			{"arms not transposed", func(g *Graph, gamma func(c, t, f int32) int32, c1, c2, _, _, a, b, c, d int32) (int32, int32) {
				return gamma(c1, gamma(c2, a, b), gamma(c2, c, d)), gamma(c2, gamma(c1, a, b), gamma(c1, c, d))
			}, false},
			{"exclusive conditions", func(g *Graph, gamma func(c, t, f int32) int32, _, _, x, y, a, b, c, _ int32) (int32, int32) {
				ny := g.Add(Node{Op: "xor", Kids: []int32{y, g.Add(Node{Op: "const", Imm: 1})}})
				p := g.Add(Node{Op: "and", Kids: []int32{x, ny}})
				q := g.Add(Node{Op: "and", Kids: []int32{x, y}})
				return gamma(p, a, gamma(q, b, c)), gamma(q, b, gamma(p, a, c))
			}, true},
			{"overlapping conditions", func(g *Graph, gamma func(c, t, f int32) int32, c1, c2, _, _, a, b, c, _ int32) (int32, int32) {
				return gamma(c1, a, gamma(c2, b, c)), gamma(c2, b, gamma(c1, a, c))
			}, false},
		} {
			g := &Graph{}
			param := func(i uint64) int32 { return g.Add(Node{Op: "param", Imm: i}) }
			gamma := func(c, t, f int32) int32 { return g.Add(Node{Op: "gamma", Text: w, Kids: []int32{c, t, f}}) }
			lt := func(i uint64) int32 { return g.Add(Node{Op: "setlt", Kids: []int32{param(i), param(i + 1)}}) }
			c1, c2, x, y := lt(0), lt(2), lt(4), lt(6)
			l, r := tc.build(g, gamma, c1, c2, x, y, param(8), param(9), param(10), param(11))
			if got := Prove(g, l, r, 1<<16); got != tc.want {
				t.Errorf("%q %s: proved %v, want %v", w, tc.name, got, tc.want)
			}
		}
	}
}

// A condition c whose class also holds 1 ∧ c (a choice's condition split
// under one that always holds) is still an atom: the world choices on c
// inside an arm of a choice on c are decided by the arm, also once
// factoring has nested them there after the union: gamma(c, s(gamma(c,
// a, b)), s(d)) for a store s is gamma(c, s(a), s(d)), not gamma(c,
// s(b), s(d)).
func TestConditionAndOneIsAtom(t *testing.T) {
	g := &Graph{}
	param := func(i uint64) int32 { return g.Add(Node{Op: "param", Imm: i}) }
	none := g.Add(Node{Op: "none"})
	c := g.Add(Node{Op: "setlt", Kids: []int32{param(0), param(1)}})
	g.Add(Node{Op: "and", Kids: []int32{g.Add(Node{Op: "const", Imm: 1}), c}})
	base, v := param(2), param(3)
	world := func(i uint64) int32 {
		return g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{g.Add(Node{Op: "call", Text: "f", Kids: []int32{g.Add(Node{Op: "world0"}), none, none, none, none, param(i)}})}})
	}
	a, b, d := world(4), world(5), world(6)
	gamma := func(c, t, f int32) int32 { return g.Add(Node{Op: "gamma", Text: "w", Kids: []int32{c, t, f}}) }
	store := func(w int32) int32 {
		return g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{g.Add(Node{Op: "store", Kids: []int32{w, base, param(7), v, none}})}})
	}
	nested := gamma(c, store(gamma(c, a, b)), store(d))
	if !Prove(g, nested, gamma(c, store(a), store(d)), 1<<16) {
		t.Fatal("gamma(c, s(gamma(c, a, b)), s(d)) not proved gamma(c, s(a), s(d))")
	}
	if Prove(g, nested, gamma(c, store(b), store(d)), 1<<16) {
		t.Fatal("gamma(c, s(gamma(c, a, b)), s(d)) proved gamma(c, s(b), s(d))")
	}
}

// indexedStore builds a store of v at base x and index i, with i
// computed from a loaded word (len + 8) >> 3 (not pointer-free: the
// scaled-index rule does not apply), the graph holding the address
// x + 8·(i + d) of each delta d, as the LLVM builder adds the address of
// an access at a variable index. It returns the graph, the world after
// the store, the stored value and the address of each delta.
func indexedStore(deltas ...uint64) (g *Graph, stored, v int32, sums []int32) {
	g = &Graph{}
	w := g.Add(Node{Op: "world0"})
	x := g.Add(Node{Op: "param", Imm: 0})
	length := g.Add(Node{Op: "load", Kids: []int32{w, g.Add(Node{Op: "param", Imm: 1}), g.Add(Node{Op: "const"})}})
	eight := g.Add(Node{Op: "const", Imm: 8})
	i := g.Add(Node{Op: "sar", Kids: []int32{g.Add(Node{Op: "add", Kids: []int32{length, eight}}), g.Add(Node{Op: "const", Imm: 3})}})
	v = g.Add(Node{Op: "param", Imm: 2})
	st := g.Add(Node{Op: "store", Kids: []int32{w, x, i, v}})
	stored = g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{st}})
	for _, d := range deltas {
		j := i
		if d != 0 {
			j = g.Add(Node{Op: "add", Kids: []int32{i, g.Add(Node{Op: "const", Imm: d})}})
		}
		sums = append(sums, g.Add(Node{Op: "add", Kids: []int32{x, g.Add(Node{Op: "mul", Kids: []int32{j, eight}})}}))
	}
	return g, stored, v, sums
}

// A store at base x and an index i that carries a loaded value (a
// string's trailing word, at (len + 8) >> 3) is read by a load at the
// address x + 8·i, index 0 (llc's form of the same word): the store is
// also the access at that address. The word after it, x + 8·(i + 1), is
// another and is not read as the stored value.
func TestIndexedWordMeetsComputedAddress(t *testing.T) {
	g, stored, v, sums := indexedStore(0, 1)
	zero := g.Add(Node{Op: "const"})
	same := g.Add(Node{Op: "load", Kids: []int32{stored, sums[0], zero}})
	if !Prove(g, same, v, 1<<12) {
		t.Fatal("load at x + 8·i, 0 not proved to read the store at x, i")
	}
	next := g.Add(Node{Op: "load", Kids: []int32{stored, sums[1], zero}})
	if Prove(g, next, v, 1<<12) {
		t.Fatal("load at x + 8·(i + 1) proved to read the store at x, i")
	}
}
