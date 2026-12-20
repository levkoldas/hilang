package vg

import "testing"

// rangeGraph builds tests of x, the exit value of a loop (where
// fingerprints do not reach), so only the range rules meet them.
type rangeGraph struct {
	g *Graph
	x int32
}

func newRangeGraph() *rangeGraph {
	g := &Graph{}
	r := &rangeGraph{g: g}
	n := g.Add(Node{Op: "param", Imm: 0})
	k := g.Placeholder("mu", 1, "")
	g.Patch(k, []int32{r.c(0), r.op("add", k, r.c(1))})
	acc := g.Placeholder("mu", 1, "")
	g.Patch(acc, []int32{g.Add(Node{Op: "param", Imm: 1}), r.op("mul", acc, n)})
	r.x = g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{r.op("setlt", n, k), acc}})
	return r
}

func (r *rangeGraph) c(v uint64) int32 { return r.g.Add(Node{Op: "const", Imm: v}) }

func (r *rangeGraph) op(op string, a, b int32) int32 {
	return r.g.Add(Node{Op: op, Kids: []int32{a, b}})
}

func (r *rangeGraph) not(a int32) int32 { return r.op("xor", a, r.c(1)) }

// ult is a <u b as the builders write it, a ⊕ 2⁶³ <s b ⊕ 2⁶³.
func (r *rangeGraph) ult(a, b int32) int32 {
	return r.op("setlt", r.op("xor", a, r.c(signBit)), r.op("xor", b, r.c(signBit)))
}

// Range checks written as two signed bounds, as conditional compares
// test them, as the unsigned bound of the difference, and as equality
// tests of each value meet; a test of another range does not.
func TestRangeTestsOfOneValueMeet(t *testing.T) {
	r := newRangeGraph()
	x := r.x
	for _, tc := range []struct {
		name string
		a, b int32
		want bool
	}{
		{"bounds against difference", r.op("and", r.not(r.op("setlt", x, r.c(5))), r.op("setle", x, r.c(9))),
			r.ult(r.op("sub", x, r.c(5)), r.c(5)), true},
		{"bounds against wider difference", r.op("and", r.not(r.op("setlt", x, r.c(5))), r.op("setle", x, r.c(9))),
			r.ult(r.op("sub", x, r.c(5)), r.c(6)), false},
		{"equalities against unsigned bound", r.op("or", r.op("seteq", x, r.c(0)), r.op("seteq", x, r.c(1))),
			r.ult(x, r.c(2)), true},
		{"equalities against wider bound", r.op("or", r.op("seteq", x, r.c(0)), r.op("seteq", x, r.c(1))),
			r.ult(x, r.c(3)), false},
		{"offset equality", r.op("seteq", r.op("add", x, r.c(3)), r.c(5)), r.op("seteq", x, r.c(2)), true},
		{"offset equality off by one", r.op("seteq", r.op("add", x, r.c(3)), r.c(5)), r.op("seteq", x, r.c(3)), false},
		{"whitespace chain", r.op("or", r.op("or", r.op("seteq", x, r.c(32)), r.op("seteq", x, r.c(9))), r.op("or", r.op("seteq", x, r.c(10)), r.op("seteq", x, r.c(13)))),
			r.op("or", r.op("or", r.op("seteq", x, r.c(13)), r.ult(r.op("sub", x, r.c(9)), r.c(2))), r.op("seteq", x, r.c(32))), true},
		{"whitespace chain with 11", r.op("or", r.op("or", r.op("seteq", x, r.c(32)), r.op("seteq", x, r.c(9))), r.op("or", r.op("seteq", x, r.c(10)), r.op("seteq", x, r.c(13)))),
			r.op("or", r.op("or", r.op("seteq", x, r.c(13)), r.ult(r.op("sub", x, r.c(9)), r.c(3))), r.op("seteq", x, r.c(32))), false},
		{"signed against unsigned", r.op("setlt", x, r.c(0)), r.ult(r.c(signBit-1), x), true},
		{"signed against unsigned off by one", r.op("setlt", x, r.c(0)), r.ult(r.c(signBit), x), false},
	} {
		if got := Prove(r.g, tc.a, tc.b, 1<<16); got != tc.want {
			t.Errorf("%s: proved %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A choice whose pairs test x = 0 and x = 1 one by one meets the choice
// that tests x <u 2 once and returns x itself there (a switch whose
// two cases return their own value): the merged pair splits into x = 0 ↦
// 0 and x = 1 ↦ 1. Returning 1 − x there, or testing x <u 3, is refused.
func TestChoiceSplitsPairPinnedToValues(t *testing.T) {
	r := newRangeGraph()
	x := r.x
	choice := func(kids ...int32) int32 { return r.g.Add(Node{Op: "choice", Kids: kids}) }
	is0, is1 := r.op("seteq", x, r.c(0)), r.op("seteq", x, r.c(1))
	other := r.op("and", r.not(is0), r.not(is1))
	cases := choice(is0, r.c(0), r.op("and", r.not(is0), is1), r.c(1), other, r.c(70))
	small := r.ult(x, r.c(2))
	if !Prove(r.g, cases, choice(small, x, r.not(small), r.c(70)), 1<<16) {
		t.Fatal("choice of the cases 0 and 1 not proved equal to x where x <u 2")
	}
	if Prove(r.g, cases, choice(small, r.op("sub", r.c(1), x), r.not(small), r.c(70)), 1<<16) {
		t.Fatal("choice of the cases 0 and 1 proved equal to 1 − x where x <u 2")
	}
	wide := r.ult(x, r.c(3))
	if Prove(r.g, cases, choice(wide, x, r.not(wide), r.c(70)), 1<<16) {
		t.Fatal("choice of the cases 0 and 1 proved equal to x where x <u 3")
	}
}

func TestValueSetOperations(t *testing.T) {
	const top = ^uint64(0)
	s := valueSet{{0, 3}, {10, 10}, {top - 1, top}}
	if got := s.complement(); len(got) != 2 || got[0] != (interval{4, 9}) || got[1] != (interval{11, top - 2}) {
		t.Fatalf("complement = %v", got)
	}
	if got := s.shift(2); len(got) != 2 || got[0] != (interval{0, 5}) || got[1] != (interval{12, 12}) {
		t.Fatalf("shift by 2 = %v", got)
	}
	if got := s.cyclic(); len(got) != 2 || got[0] != (interval{top - 1, 3}) {
		t.Fatalf("cyclic = %v", got)
	}
	if got := s.union(valueSet{{4, 9}}); len(got) != 2 || got[0] != (interval{0, 10}) {
		t.Fatalf("union = %v", got)
	}
	if vs, ok := (valueSet{{7, 9}}).values(4); !ok || len(vs) != 3 || vs[2] != 9 {
		t.Fatalf("values = %v %v", vs, ok)
	}
	if _, ok := (valueSet{{7, 11}}).values(4); ok {
		t.Fatal("five values listed within a limit of four")
	}
}

// A character class tested by a chain of branches (gamma(x = 32, 1,
// gamma(x <s 9, 0, x <s 14))) is the set it accepts: it meets the
// disjunction of the range checks, and not a class that also accepts 14.
func TestRangeOfBranchChain(t *testing.T) {
	r := newRangeGraph()
	x := r.x
	gamma := func(c, a, b int32) int32 { return r.g.Add(Node{Op: "gamma", Kids: []int32{c, a, b}}) }
	chain := gamma(r.op("seteq", x, r.c(32)), r.c(1), gamma(r.op("setlt", x, r.c(9)), r.c(0), r.op("setlt", x, r.c(14))))
	ranges := r.op("or", r.op("seteq", x, r.c(32)), r.ult(r.op("sub", x, r.c(9)), r.c(5)))
	if !Prove(r.g, chain, ranges, 1<<16) {
		t.Fatal("branch chain not proved equal to its ranges")
	}
	wider := r.op("or", r.op("seteq", x, r.c(32)), r.ult(r.op("sub", x, r.c(9)), r.c(6)))
	if Prove(r.g, chain, wider, 1<<16) {
		t.Fatal("branch chain proved equal to a wider class")
	}
}
