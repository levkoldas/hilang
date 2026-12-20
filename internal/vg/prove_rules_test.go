package vg

import "testing"

// A bit-level identity on a loop-carried value: x ^ (x & y) ≡ x &^ y for
// the stream x of a mu, proved by the fingerprint rule.
func TestProveBitIdentityInLoop(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	y := g.Add(Node{Op: "param", Imm: 1})
	n := g.Add(Node{Op: "param", Imm: 2})
	x := g.Placeholder("mu", 1, "")
	g.Patch(x, []int32{g.Add(Node{Op: "param"}), g.Add(Node{Op: "mul", Kids: []int32{x, c(3)}})})
	exit := g.Add(Node{Op: "setge", Kids: []int32{x, n}})
	lhs := g.Add(Node{Op: "xor", Kids: []int32{x, g.Add(Node{Op: "and", Kids: []int32{x, y}})}})
	rhs := g.Add(Node{Op: "andn", Kids: []int32{x, y}})
	a := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, lhs}})
	b := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, rhs}})
	if !Prove(g, a, b, 1<<16) {
		t.Fatal("x ^ (x & y) and x &^ y not proved equal inside a loop")
	}
	wrong := g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, g.Add(Node{Op: "and", Kids: []int32{x, y}})}})
	if Prove(g, a, wrong, 1<<16) {
		t.Fatal("x ^ (x & y) proved equal to x & y")
	}
}

// t ∨ ¬t ∨ 2 for a 0/1 value t is 3: the or chain of a value and its
// negation keeps the bits of its constant.
func TestProveOrChainComplementKeepsConstant(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	b := bin("setlt", g.Add(Node{Op: "param"}), g.Add(Node{Op: "param", Imm: 1}))
	w := bin("or", bin("or", b, bin("xor", b, c(1))), c(2))
	if Prove(g, w, c(1), 1<<12) {
		t.Fatal("t | ¬t | 2 proved equal to 1")
	}
	if !Prove(g, w, c(3), 1<<12) {
		t.Fatal("t | ¬t | 2 not proved equal to 3")
	}
}

func TestParallelFingerprintProofsKeepIndependentGraphs(t *testing.T) {
	for _, mask := range []uint64{1, 3, 0xff, 1 << 63} {
		t.Run("", func(t *testing.T) {
			t.Parallel()
			g := new(Graph)
			x := g.Add(Node{Op: "param", Imm: mask})
			y := g.Add(Node{Op: "param"})
			k := g.Add(Node{Op: "const", Imm: mask})
			bin := func(op string, a, b int32) int32 {
				return g.Add(Node{Op: op, Kids: []int32{a, b}})
			}
			a := bin("and", bin("xor", x, bin("and", x, y)), k)
			b := bin("and", bin("andn", x, y), k)
			wrong := bin("and", bin("and", x, y), k)
			for range 8 {
				if !Prove(g, a, b, len(g.Nodes)) || Prove(g, a, wrong, len(g.Nodes)) {
					t.Fatalf("incorrect bitwise proof with constant mask %#x", mask)
				}
			}
		})
	}
}

func TestFingerprintBitwiseAssignmentsAndConstantPatterns(t *testing.T) {
	var terms []fpTerm
	add := func(op uint8, a, b int32, val uint64) int32 {
		terms = append(terms, fpTerm{op: op, a: a, b: b, c: -1, val: val, bitwise: true})
		return int32(len(terms) - 1)
	}
	x := add(fpAtom, -1, -1, 100)
	for i := range uint64(7) {
		x = add(fpAnd, x, add(fpAtom, -1, -1, 101+i), 0)
	}
	// All eight inputs must be true to observe the high bit. Also prove
	// equivalence with a formulation that partitions the constants differently.
	hi := add(fpConst, -1, -1, 1<<63)
	lo := add(fpConst, -1, -1, 1)
	masked := add(fpAnd, x, hi, 0)
	other := add(fpAnd, x, lo, 0)
	var w fpScratch
	if w.fpEqual(terms, masked, other) {
		t.Fatal("distinct masked outputs proved equal")
	}
	notHi := add(fpConst, -1, -1, ^(uint64(1) << 63))
	andNot := add(fpAndn, x, notHi, 0)
	if !w.fpEqual(terms, masked, andNot) {
		t.Fatal("equivalent constant masks were not proved")
	}
}

func TestFingerprintProofMemoPreservesAtomSharingAndComparisons(t *testing.T) {
	var terms []fpTerm
	add := func(op uint8, a, b int32, val uint64) int32 {
		terms = append(terms, fpTerm{op: op, a: a, b: b, c: -1, val: val})
		return int32(len(terms) - 1)
	}
	x := add(fpAtom, -1, -1, 100)
	y := add(fpAtom, -1, -1, 200)
	zero := add(fpConst, -1, -1, 0)
	xIsZero := add(fpSet, x, zero, 0) // eq
	yIsZero := add(fpSet, zero, y, 0)
	xIsZeroReversed := add(fpSet, zero, x, 0)
	xIsNonzero := add(fpSet, zero, x, 1) // ne
	one := add(fpConst, -1, -1, 1)
	xIsOne := add(fpSet, one, x, 0)
	var w fpScratch
	for _, base := range []uint64{100, 1000} {
		// Reuse the workspace for a different numbering of graph classes.
		terms[x].val, terms[y].val = base, base+100
		for _, tc := range []struct {
			right int32
			equal bool
		}{
			{xIsZeroReversed, true},
			{yIsZero, false},
			{xIsNonzero, false},
			{xIsOne, false},
			{xIsZeroReversed, true},
		} {
			if got := w.fpEqual(terms, xIsZero, tc.right); got != tc.equal {
				t.Errorf("proof against term %d with atom base %d: got %v, want %v", tc.right, base, got, tc.equal)
			}
		}
	}
}

func TestFingerprintProofsKeepDistinctAtomsInLongTerms(t *testing.T) {
	var w fpScratch
	for _, depth := range []int{7, 9, 7} {
		var terms []fpTerm
		add := func(op uint8, a, b int32, val uint64) int32 {
			terms = append(terms, fpTerm{op: op, a: a, b: b, c: -1, val: val})
			return int32(len(terms) - 1)
		}
		x, y := add(fpAtom, -1, -1, 100), add(fpAtom, -1, -1, 200)
		zero := add(fpConst, -1, -1, 0)
		mask := add(fpAndn, x, zero, 0)
		for range depth {
			mask = add(fpOr, mask, mask, 0)
		}
		lhs := add(fpSet, mask, zero, 0)
		same := add(fpSet, zero, mask, 0)
		other := add(fpSet, zero, add(fpOr, mask, y, 0), 0)
		if !w.fpEqual(terms, lhs, same) {
			t.Fatalf("depth %d: reversed comparison was not proved equal", depth)
		}
		if w.fpEqual(terms, lhs, other) {
			t.Fatalf("depth %d: different comparison was proved equal", depth)
		}
	}
}

// counters adds two counting mus stepping by 1 and 2, created in the
// given order, and returns their sum.
func counters(g *Graph, reversed, swap bool) int32 {
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	mk := func(step uint64) int32 {
		m := g.Placeholder("mu", 1, "")
		g.Patch(m, []int32{c(0), g.Add(Node{Op: "add", Kids: []int32{m, c(step)}})})
		return m
	}
	var m1, m2 int32
	if reversed {
		m2 = mk(2)
		m1 = mk(1)
	} else {
		m1 = mk(1)
		m2 = mk(2)
	}
	if swap {
		m1, m2 = m2, m1
	}
	return g.Add(Node{Op: "add", Kids: []int32{m1, m2}})
}

// Commutative operands with equal labels (two mus) are matched by their
// blocks, not by their ids.
func TestProveCommutativeEqualLabels(t *testing.T) {
	g := &Graph{}
	a := counters(g, false, false)
	b := counters(g, true, true)
	if !Prove(g, a, b, 1<<16) {
		t.Fatal("m1+m2 and m2+m1 over equally labelled mus not proved")
	}
}

func TestProveDistinguishesOrderedOperandsOfCycles(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	cycle := func(step uint64) int32 {
		m := g.Placeholder("mu", 1, "")
		g.Patch(m, []int32{c(0), g.Add(Node{Op: "add", Kids: []int32{m, c(step)}})})
		return m
	}
	outcome := func(a, b int32) int32 {
		return g.Add(Node{Op: "outcome", Kids: []int32{a, b, a}})
	}
	x, y := cycle(1), cycle(2)
	a := outcome(x, y)
	if b := outcome(cycle(1), cycle(2)); !Prove(g, a, b, 1<<16) {
		t.Fatal("equal cyclic operands in the same positions were not proved")
	}
	if b := outcome(y, x); Prove(g, a, b, 1<<16) {
		t.Fatal("swapping operands of a noncommutative node was proved equal")
	}
}

// An and/or chain's operand whose class holds the operation over itself
// (y = y ∧ y, or 0 = x ∧ 0) is a leaf of the flattened chain, not
// dropped: and(and(y, w), v) is not and(w, v).
func TestFlattenKeepsSelfReferentialOperands(t *testing.T) {
	for _, op := range []string{"and", "or"} {
		g := &Graph{}
		bin := func(a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
		y := g.Add(Node{Op: "param", Imm: 0})
		w := g.Add(Node{Op: "param", Imm: 1})
		v := g.Add(Node{Op: "param", Imm: 2})
		bin(y, y)
		if Prove(g, bin(bin(y, w), v), bin(w, v), 1<<16) {
			t.Fatalf("%s(%s(y, w), v) proved equal to %s(w, v)", op, op, op)
		}
		if !Prove(g, bin(bin(y, w), v), bin(y, bin(v, w)), 1<<16) {
			t.Fatalf("%s chains in two orders not proved equal", op)
		}
	}
}

// Over 0/1 values a chain holding an operand and its negation is
// constant (x ∧ ¬x = 0, x ∨ ¬x = 1), and 1 is the identity of and; over
// other values it is not: x ∨ (x ⊕ 1) is x | 1.
func TestFlattenDecidesComplementaryOperands(t *testing.T) {
	g := &Graph{}
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	one := g.Add(Node{Op: "const", Imm: 1})
	x := g.Add(Node{Op: "param", Imm: 0})
	y := g.Add(Node{Op: "param", Imm: 1})
	c := bin("setlt", x, y)
	d := bin("seteq", x, g.Add(Node{Op: "const", Imm: 64}))
	notC := bin("xor", c, one)
	if !Prove(g, bin("and", bin("or", c, notC), d), d, 1<<16) {
		t.Fatal("(c ∨ ¬c) ∧ d not proved equal to d")
	}
	if !Prove(g, bin("and", c, bin("and", d, notC)), g.Add(Node{Op: "const", Imm: 0}), 1<<16) {
		t.Fatal("c ∧ d ∧ ¬c not proved 0")
	}
	if Prove(g, bin("or", x, bin("xor", x, one)), one, 1<<16) {
		t.Fatal("x ∨ (x ⊕ 1) proved 1 for a value that is not 0/1")
	}
	if Prove(g, bin("and", x, one), x, 1<<16) {
		t.Fatal("x ∧ 1 proved x for a value that is not 0/1")
	}
}

// Over 0/1 values (X ∧ c) ∨ (X ∧ ¬c) is X, whatever the association of
// the conjunctions.
func TestFlattenMergesAdjacentConjunctions(t *testing.T) {
	g := &Graph{}
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	one := g.Add(Node{Op: "const", Imm: 1})
	p := func(i uint64) int32 { return g.Add(Node{Op: "param", Imm: i}) }
	a := bin("setlt", p(0), p(1))
	b := bin("setlt", p(1), p(2))
	c := bin("seteq", p(0), p(2))
	lhs := bin("or", bin("and", bin("and", a, c), b), bin("and", a, bin("and", b, bin("xor", c, one))))
	if !Prove(g, lhs, bin("and", b, a), 1<<16) {
		t.Fatal("(a ∧ c ∧ b) ∨ (a ∧ b ∧ ¬c) not proved equal to a ∧ b")
	}
	if Prove(g, bin("or", bin("and", a, c), bin("and", b, bin("xor", c, one))), a, 1<<16) {
		t.Fatal("(a ∧ c) ∨ (b ∧ ¬c) proved equal to a")
	}
}

// A load reads the word a store wrote when their addresses are one word,
// base + 8·index after constant multiples of 8 move from the base into
// the index, and reads past the store only when the words differ: the
// indices 0 and 2⁶¹ name one word.
func TestForwardingNormalizesWordAddresses(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	none := g.Add(Node{Op: "none"})
	w0 := g.Add(Node{Op: "world0"})
	b := g.Add(Node{Op: "param", Imm: 0})
	v := g.Add(Node{Op: "param", Imm: 1})
	st := g.Add(Node{Op: "store", Kids: []int32{w0, b, c(0), v, none}})
	w1 := g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{st}})
	load := func(base, index int32) int32 { return g.Add(Node{Op: "load", Kids: []int32{w1, base, index}}) }
	earlier := func(base, index int32) int32 { return g.Add(Node{Op: "load", Kids: []int32{w0, base, index}}) }
	shifted := g.Add(Node{Op: "add", Kids: []int32{b, c(8)}})
	if !Prove(g, load(shifted, c(^uint64(0))), v, 1<<16) {
		t.Fatal("(b + 8)[-1] after b[0] := v not proved to read v")
	}
	if !Prove(g, load(shifted, c(0)), earlier(shifted, c(0)), 1<<16) {
		t.Fatal("(b + 8)[0] not proved to read past b[0] := v")
	}
	if Prove(g, load(b, c(1<<61)), earlier(b, c(1<<61)), 1<<16) {
		t.Fatal("b[2⁶¹], the word b[0], proved to read past b[0] := v")
	}
}

// A loop counting k down by 1 to a bound terminates, so its world eta is
// the invariant world; counting up to a bound it cannot reach (k < MIN
// counting down wraps) it is not.
func TestTerminatingLoopWorld(t *testing.T) {
	for _, tc := range []struct {
		name   string
		bound  uint64
		strict bool
		want   bool
	}{{"k ≤ 0", 0, false, true}, {"k < 0", 0, true, true}, {"k < MIN", 1 << 63, true, false}} {
		g := &Graph{}
		c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
		w0 := g.Add(Node{Op: "world0"})
		k := g.Placeholder("mu", 1, "")
		g.Patch(k, []int32{g.Add(Node{Op: "param"}), g.Add(Node{Op: "sub", Kids: []int32{k, c(1)}})})
		w := g.Placeholder("mu", 1, "w")
		g.Patch(w, []int32{w0, w})
		var exit int32
		if tc.strict {
			exit = g.Add(Node{Op: "setlt", Kids: []int32{k, c(tc.bound)}})
		} else {
			exit = g.Add(Node{Op: "xor", Kids: []int32{g.Add(Node{Op: "setlt", Kids: []int32{c(tc.bound), k}}), c(1)}})
		}
		eta := g.Add(Node{Op: "eta", Imm: 1, Text: "w", Kids: []int32{exit, w}})
		if got := Prove(g, eta, w0, 1<<16); got != tc.want {
			t.Errorf("%s: world after the loop proved equal to the world before: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A choice whose first condition holds is that pair's value: the other
// pairs' conditions do not hold, so a remaining pair's value is not the
// choice's. choice(1, x, c, y) with c unknown is x, never y.
func TestChoiceWithHoldingConditionIsItsValue(t *testing.T) {
	g := &Graph{}
	x := g.Add(Node{Op: "param", Imm: 0})
	y := g.Add(Node{Op: "param", Imm: 1})
	c := g.Add(Node{Op: "seteq", Kids: []int32{g.Add(Node{Op: "param", Imm: 2}), g.Add(Node{Op: "const", Imm: 7})}})
	ch := g.Add(Node{Op: "choice", Kids: []int32{g.Add(Node{Op: "const", Imm: 1}), x, c, y}})
	if !Prove(g, ch, x, 1<<16) {
		t.Fatal("a choice whose first condition holds not proved equal to its value")
	}
	if Prove(g, ch, y, 1<<16) {
		t.Fatal("a choice whose first condition holds proved equal to another pair's value")
	}
}

// A comparison a branch materializes as 1 or 0 is the comparison, and as
// 0 or 1 its negation, inside a loop (where fingerprints do not reach);
// a choice on a condition that is not 0/1, or with the arms swapped, is
// not.
func TestProveMaterializedComparisonInLoop(t *testing.T) {
	g := &Graph{}
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	y := g.Add(Node{Op: "param", Imm: 1})
	n := g.Add(Node{Op: "param", Imm: 2})
	x := g.Placeholder("mu", 1, "")
	g.Patch(x, []int32{g.Add(Node{Op: "param"}), bin("add", x, y)})
	exit := bin("setge", x, n)
	gamma := func(cond, t, f int32) int32 { return g.Add(Node{Op: "gamma", Kids: []int32{cond, t, f}}) }
	out := func(v int32) int32 {
		return g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, bin("setne", bin("setlt", x, c(0)), v)}})
	}
	lt := bin("setlt", bin("add", x, y), x)
	a := out(lt)
	if !Prove(g, a, out(gamma(lt, c(1), c(0))), 1<<16) {
		t.Fatal("gamma(c, 1, 0) not proved equal to the comparison c")
	}
	if !Prove(g, out(bin("xor", lt, c(1))), out(gamma(lt, c(0), c(1))), 1<<16) {
		t.Fatal("gamma(c, 0, 1) not proved equal to c ⊕ 1")
	}
	if Prove(g, a, out(gamma(lt, c(0), c(1))), 1<<16) {
		t.Fatal("gamma(c, 0, 1) proved equal to c")
	}
	sum := bin("add", x, y)
	if Prove(g, out(sum), out(gamma(sum, c(1), c(0))), 1<<16) {
		t.Fatal("gamma(s, 1, 0) proved equal to s, which is not 0/1")
	}
}

// One program writes each of two exits on its own path; the other joins
// the two paths and writes a word chosen by a branch on the first exit's
// condition: choice(c₁ ↦ store(w, b, v₁), c₂ ↦ store(w, b, v₂), c₃ ↦ w)
// is choice(c₁ ∨ c₂ ↦ store(w, b, gamma(c₁, v₁, v₂)), c₃ ↦ w), in either
// condition order. Swapping the stored values, or joining exits whose
// disjunction is another condition, is refused.
func TestChoiceJoinsDisjointExits(t *testing.T) {
	g := &Graph{}
	bin := func(op string, a, b int32) int32 { return g.Add(Node{Op: op, Kids: []int32{a, b}}) }
	x := g.Add(Node{Op: "param", Imm: 0})
	base := g.Add(Node{Op: "param", Imm: 1})
	zero := g.Add(Node{Op: "const", Imm: 0})
	none := g.Add(Node{Op: "none"})
	w := g.Add(Node{Op: "world0"})
	v1, v2 := bin("add", x, g.Add(Node{Op: "const", Imm: 1})), bin("mul", x, g.Add(Node{Op: "const", Imm: 3}))
	c1, c2, c3 := bin("setlt", x, zero), bin("seteq", x, zero), bin("setlt", zero, x)
	store := func(v int32) int32 {
		return g.Add(Node{Op: "proj", Imm: 1, Kids: []int32{g.Add(Node{Op: "store", Kids: []int32{w, base, zero, v, none}})}})
	}
	choice := func(kids ...int32) int32 { return g.Add(Node{Op: "choice", Text: "w", Kids: kids}) }
	gamma := func(c, t, f int32) int32 { return g.Add(Node{Op: "gamma", Kids: []int32{c, t, f}}) }
	split := choice(c1, store(v1), c2, store(v2), c3, w)
	for _, tc := range []struct {
		name   string
		joined int32
		want   bool
	}{
		{"first condition", choice(bin("or", c1, c2), store(gamma(c1, v1, v2)), c3, w), true},
		{"second condition", choice(c3, w, bin("or", c2, c1), store(gamma(c2, v2, v1))), true},
		{"swapped values", choice(bin("or", c1, c2), store(gamma(c1, v2, v1)), c3, w), false},
		{"other disjunction", choice(bin("or", c1, c3), store(gamma(c1, v1, v2)), c2, w), false},
	} {
		if got := Prove(g, split, tc.joined, 1<<16); got != tc.want {
			t.Errorf("%s: proved %v, want %v", tc.name, got, tc.want)
		}
	}
}

// Past the size cap the term count saturates, but it must never drop:
// terms first met after the cap whose operands reach a large shared term
// were sized negative, and references to them drove the count below the
// cap, into an expression arena too small for the terms (or of negative
// size). Two equal terms too large to expand are not proved.
func TestFingerprintProofCountSaturatesMonotonically(t *testing.T) {
	var terms []fpTerm
	add := func(op uint8, a, b int32, val uint64) int32 {
		terms = append(terms, fpTerm{op: op, a: a, b: b, c: -1, val: val})
		return int32(len(terms) - 1)
	}
	big := add(fpAtom, -1, -1, 100)
	for range 20 {
		big = add(fpAdd, big, big, 0) // a tree of 2²¹ − 1 nodes
	}
	// sum is big + 64, built over the shared big term, then doubled.
	sum := func() int32 {
		s := add(fpAdd, big, add(fpConst, -1, -1, 0), 0)
		for range 64 {
			s = add(fpAdd, s, add(fpConst, -1, -1, 1), 0)
		}
		for range 24 {
			s = add(fpAdd, s, s, 0)
		}
		return s
	}
	x, y := sum(), sum()
	var w fpScratch
	if w.fpEqual(terms, x, y) {
		t.Fatal("terms past the size cap expanded and proved")
	}
}
