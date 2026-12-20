package vg

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"
)

// sumLoop adds Σ_{i<n} (i+bump) as a loop over two mu placeholders; swap
// writes the commutative operands the other way round.
func sumLoop(g *Graph, swap bool, bump uint64) int32 {
	c := func(v uint64) int32 { return g.Add(Node{Op: "const", Imm: v}) }
	bin := func(op string, a, b int32) int32 {
		if swap && op == "add" {
			a, b = b, a
		}
		return g.Add(Node{Op: op, Kids: []int32{a, b}})
	}
	n := g.Add(Node{Op: "param"})
	i := g.Placeholder("mu", 1, "")
	s := g.Placeholder("mu", 1, "")
	g.Patch(i, []int32{c(0), bin("add", i, c(1))})
	term := i
	if bump != 0 {
		term = bin("add", i, c(bump))
	}
	g.Patch(s, []int32{c(0), bin("add", s, term)})
	exit := bin("xor", g.Add(Node{Op: "setlt", Kids: []int32{i, n}}), c(1))
	return g.Add(Node{Op: "eta", Imm: 1, Kids: []int32{exit, s}})
}

func TestProveEqualLoops(t *testing.T) {
	g := &Graph{}
	a := sumLoop(g, false, 0)
	b := sumLoop(g, true, 0)
	if a == b {
		t.Fatal("loops were hash-consed; the test needs distinct cycles")
	}
	if !Prove(g, a, b, 1<<16) {
		t.Fatal("equal loops not proved")
	}
	enc := g.Encode()
	h, rest, err := Decode(enc)
	if err != nil || len(rest) != 0 {
		t.Fatal(err)
	}
	if !Prove(h, a, b, 1<<16) {
		t.Fatal("decoded graph not proved")
	}
}

func TestProveRejectsDifferentLoops(t *testing.T) {
	g := &Graph{}
	a := sumLoop(g, false, 0)
	b := sumLoop(g, false, 1)
	if Prove(g, a, b, 1<<16) {
		t.Fatal("Σi proved equal to Σ(i+1)")
	}
}

func TestProveCyclicOperandsRespectCommutativity(t *testing.T) {
	var g Graph
	x, y := g.Add(Node{Op: "param"}), g.Add(Node{Op: "param", Imm: 1})
	// A stream from value through an uninterpreted step: its cycle passes
	// the mu's next value, so it descends.
	trace := func(value int32) int32 {
		id := g.Placeholder("mu", 1, "")
		g.Patch(id, []int32{value, g.Add(Node{Op: "trace", Kids: []int32{id}})})
		return id
	}
	// The immediate labels are identical, so their IDs initially put
	// the cycles in opposite orders. Their parameters distinguish them.
	p, q, r, s := trace(x), trace(y), trace(y), trace(x)
	op := func(name string, a, b int32) int32 {
		return g.Add(Node{Op: name, Kids: []int32{a, b}})
	}
	if a, b := op("and", p, q), op("and", r, s); !Prove(&g, a, b, 1<<16) {
		t.Fatal("equivalent cycles with swapped AND operands were not proved")
	} else {
		// Without normalization, which unions the equal streams first.
		var pr prover
		n := len(g.Nodes)
		pr.load(g.Nodes[:n:n], 1<<16)
		if !pr.bisimilar(a, b) {
			t.Fatal("equivalent cycles with swapped AND operands not bisimilar")
		}
	}
	if a, b := op("call", p, q), op("call", r, s); Prove(&g, a, b, 1<<16) {
		t.Fatal("different call argument orders were proved equal")
	}
}

func TestProveRingAndFold(t *testing.T) {
	g := &Graph{}
	x := g.Add(Node{Op: "param"})
	y := g.Add(Node{Op: "param", Imm: 1})
	add := func(a, b int32) int32 { return g.Add(Node{Op: "add", Kids: []int32{a, b}}) }
	sub := func(a, b int32) int32 { return g.Add(Node{Op: "sub", Kids: []int32{a, b}}) }
	mul := func(a, b int32) int32 { return g.Add(Node{Op: "mul", Kids: []int32{a, b}}) }
	lhs := mul(add(x, y), sub(x, y))
	rhs := sub(mul(x, x), mul(y, y))
	if !Prove(g, lhs, rhs, 1<<16) {
		t.Fatal("(x+y)(x-y) = x²-y² not proved")
	}
	if Prove(g, lhs, add(mul(x, x), mul(y, y)), 1<<16) {
		t.Fatal("x²-y² proved equal to x²+y²")
	}
}

func TestDecodeRejectsBadOperand(t *testing.T) {
	g := &Graph{}
	g.Add(Node{Op: "const"})
	b := g.Encode()
	b[len(b)-1] = 0 // kid count of the last node stays 0: valid
	if _, _, err := Decode(b); err != nil {
		t.Fatal(err)
	}
	bad := append(append([]byte{}, magic...), 1, 1, 'x', 0, 0, 1, 5)
	if _, _, err := Decode(bad); err == nil {
		t.Fatal("operand out of range accepted")
	}
}

func TestDecodeInternsTheFirstMatchingNode(t *testing.T) {
	var g Graph
	a := g.Add(Node{Op: "param"})
	b := g.Add(Node{Op: "param", Imm: 1})
	n := Node{Op: "call", Text: strings.Repeat("module::function_", 12), Kids: []int32{a, b}}
	first := g.Add(n)
	if got := g.Add(n); got != first {
		t.Fatalf("repeated call got node %d, want %d", got, first)
	}
	dup := g.Placeholder(n.Op, n.Imm, n.Text)
	g.Patch(dup, n.Kids)
	out, rest, err := Decode(g.Encode())
	if err != nil || len(rest) != 0 {
		t.Fatalf("decode returned %d trailing bytes, %v", len(rest), err)
	}
	if got := out.Add(n); got != first {
		t.Fatalf("decoded call got node %d, want first node %d", got, first)
	}
	n.Kids = []int32{b, a}
	if got := out.Add(n); got == first || got == dup {
		t.Fatal("calls with reversed argument order were interned together")
	}
}

func TestDecodedGraphOwnsTextAndOperandRows(t *testing.T) {
	var g Graph
	a := g.Add(Node{Op: "param"})
	b := g.Add(Node{Op: "param", Imm: 1})
	n := Node{Op: "call", Text: "worker\x00wide", Kids: []int32{a, b, b}}
	first := g.Add(n)
	second := g.Add(Node{Op: n.Op, Text: n.Text, Kids: []int32{b, a}})
	want := g.Encode()
	wire := append(bytes.Clone(want), 7, 9)
	back, rest, err := Decode(wire)
	if err != nil || !bytes.Equal(rest, []byte{7, 9}) {
		t.Fatalf("decode returned suffix %x, error %v", rest, err)
	}
	clear(wire)
	if !bytes.Equal(back.Encode(), want) {
		t.Fatal("changing the wire buffer changed the decoded graph")
	}
	back.Nodes[first].Kids = append(back.Nodes[first].Kids, a)
	if got := back.Nodes[second].Kids[0]; got != b {
		t.Fatalf("appending to the first call changed the second call's argument to %d", got)
	}
	if got := back.Add(n); got != first {
		t.Fatalf("the first call's original key was not retained: got %d, want %d", got, first)
	}
}

func TestProveLeavesInputCapacityUntouched(t *testing.T) {
	g := Graph{Nodes: make([]Node, 0, 8)}
	a := g.Add(Node{Op: "const", Imm: 2})
	b := g.Add(Node{Op: "const", Imm: 3})
	sum := g.Add(Node{Op: "add", Kids: []int32{a, b}})
	other := g.Add(Node{Op: "param"})
	spare := &g.Nodes[:cap(g.Nodes)][len(g.Nodes)]
	*spare = Node{Op: "canary"}
	if Prove(&g, sum, other, 16) {
		t.Fatal("a constant sum was proved equal to a parameter")
	}
	if spare.Op != "canary" {
		t.Fatal("proof rewrites wrote into the input graph's spare capacity")
	}
}

func TestVerifyProofChecksRootFramingAndEquivalence(t *testing.T) {
	var g Graph
	a, b := sumLoop(&g, false, 0), sumLoop(&g, true, 0)
	different := sumLoop(&g, false, 1)
	wire := g.Encode()
	payload := func(x, y int32) []byte {
		return binary.AppendUvarint(binary.AppendUvarint(bytes.Clone(wire), uint64(x)), uint64(y))
	}
	good := payload(a, b)
	if err := VerifyProof(good, 1<<16); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		data []byte
		want string
	}{
		{good[:len(good)-1], "truncated value-graph roots"},
		{append(bytes.Clone(good), 0), "bad value-graph roots"},
		{payload(a, int32(len(g.Nodes))), "bad value-graph roots"},
		{payload(a, different), "value graphs not proved equal"},
	} {
		if err := VerifyProof(tc.data, 1<<16); err == nil || err.Error() != tc.want {
			t.Fatalf("got %v, want %q", err, tc.want)
		}
	}
}
