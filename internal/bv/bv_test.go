package bv

import (
	"math/rand/v2"
	"testing"
)

func randomExpr(r *rand.Rand, depth int) *Expr {
	if depth == 0 || r.IntN(3) == 0 {
		if r.IntN(2) == 0 {
			return Var(r.IntN(2))
		}
		return Const(uint64(r.IntN(32)))
	}
	a := randomExpr(r, depth-1)
	b := randomExpr(r, depth-1)
	switch r.IntN(8) {
	case 0:
		return Bin("add", a, b)
	case 1:
		return Bin("sub", a, b)
	case 2:
		return Bin("and", a, b)
	case 3:
		return Bin("or", a, b)
	case 4:
		return Bin("xor", a, b)
	case 5:
		return Bin("mul", a, Const(uint64(r.IntN(16))))
	case 6:
		return Shift("shl", a, uint64(r.IntN(64)))
	default:
		return Shift("sar", a, uint64(r.IntN(64)))
	}
}

func TestProverNeverClaimsFalseEquality(t *testing.T) {
	r := rand.New(rand.NewPCG(42, 1))
	inputs := [][2]uint64{
		{0, 0}, {1, 2}, {3, 5}, {8, 13},
		{0x5555555555555555, 0xAAAAAAAAAAAAAAAA},
		{^uint64(0), 1}, {0x8000000000000000, 7},
	}
	for i := 0; i < 200; i++ {
		left := randomExpr(r, 3)
		right := randomExpr(r, 3)
		if !ProveEqual(left, right, 100_000) {
			continue
		}
		for _, in := range inputs {
			args := []uint64{in[0], in[1]}
			if Eval(left, args) != Eval(right, args) {
				t.Fatalf("BDD claimed equality but concrete evaluation differs: inputs=%v", args)
			}
		}
	}
}

func exprString(e *Expr) string {
	if e == nil {
		return "nil"
	}
	switch e.op {
	case opConst:
		return "const"
	case opVar:
		return "var"
	case opMul:
		return "mul(" + exprString(e.a) + ")"
	case opShl, opSar:
		return "shift(" + exprString(e.a) + ")"
	default:
		return string([]byte{byte('a' + e.op - opAdd)}) + "(" + exprString(e.a) + "," + exprString(e.b) + ")"
	}
}
func TestProverReflexive(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 1))
	for i := 0; i < 100; i++ {
		expr := randomExpr(r, 2)
		if !ProveEqual(expr, expr, 1_000_000) {
			t.Fatalf("prover rejected reflexive equality for %s", exprString(expr))
		}
	}
}

func TestComparisonsSelectAndCodec(t *testing.T) {
	x, y := Var(0), Var(1)
	if !ProveEqual(Set("lt", x, y), Set("gt", y, x), 1<<16) {
		t.Fatal("x < y is not y > x")
	}
	if !ProveEqual(Set("ge", x, y), Bin("xor", Set("lt", x, y), Const(1)), 1<<16) {
		t.Fatal("x >= y is not !(x < y)")
	}
	if ProveEqual(Set("lt", x, y), Set("le", x, y), 1<<16) {
		t.Fatal("x < y proved equal to x <= y")
	}
	if !ProveEqual(Select(Const(0), x, y), y, 1<<16) || !ProveEqual(Select(x, y, y), y, 1<<16) {
		t.Fatal("select identities")
	}
	if !ProveEqual(Select(Set("ne", x, Const(0)), y, Const(5)), Select(x, y, Const(5)), 1<<16) {
		t.Fatal("select on x != 0 is select on x")
	}
	if !ProveEqual(MulHi(x, Const(1<<62)), Shift("sar", x, 2), 1<<18) {
		t.Fatal("mulhi by 2^62 is an arithmetic shift by 2")
	}
	e := Select(Set("le", x, Bin("add", y, Const(^uint64(6)))), MulHi(x, Const(7)), Not(Shift("shl", y, 3)))
	back, err := Decode(e.Encode())
	if err != nil {
		t.Fatal(err)
	}
	if string(back.Encode()) != string(e.Encode()) || !ProveEqual(e, back, 1<<18) {
		t.Fatal("codec round trip changed the expression")
	}
	if _, err := Decode([]byte{byte(opAdd), byte(opVar)}); err == nil {
		t.Fatal("truncated expression decoded")
	}
	if ProveEqual(x, y, 1<<10) {
		t.Fatal("distinct variables proved equal")
	}
}

func TestArithmeticProofsKeepExactNodeBudget(t *testing.T) {
	x := Var(0)
	for _, tc := range []struct {
		name   string
		a, b   *Expr
		budget int
	}{
		{"doubling", Bin("add", x, x), Shift("shl", x, 1), 66},
		{"multiply-zero", Bin("mul", x, Const(0)), Const(0), 66},
		{"multiply-top-bit", Bin("mul", x, Const(1<<63)), Shift("shl", x, 63), 66},
		{"multiply-two-bits", Bin("mul", x, Const(1|1<<63)), Bin("add", x, Shift("shl", x, 63)), 69},
		{"multiply-high", MulHi(x, Const(1<<62)), Shift("sar", x, 2), 66},
		{"sign", Set("lt", x, Const(0)), Bin("and", Shift("sar", x, 63), Const(1)), 130},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if !ProveEqual(tc.a, tc.b, tc.budget) {
				t.Fatalf("identity did not fit at %d nodes", tc.budget)
			}
			if ProveEqual(tc.a, tc.b, tc.budget-1) {
				t.Fatalf("identity proved below its %d-node budget", tc.budget)
			}
		})
	}
}

func TestProverRemainsUsableAtNodeLimit(t *testing.T) {
	x := Var(0)
	// The two terminals and the 64 input bits fill this prover.
	p, ok := NewProver(x, 66)
	if !ok {
		t.Fatal("one variable exceeded the node limit")
	}
	defer p.Release()
	if p.Equal(Not(x)) {
		t.Fatal("proved equality with a distinct value")
	}
	if !p.Equal(Bin("xor", x, Const(0))) {
		t.Fatal("could not reuse the existing nodes at the limit")
	}
}

func TestProverKeepsGateResultsAtNodeLimit(t *testing.T) {
	x, y := Var(0), Var(1)
	zero := func(a, b *Expr) *Expr {
		return Bin("xor", Bin("and", a, b), Bin("and", b, a))
	}
	// Two terminals, 128 input bits and 64 AND nodes fill the prover.
	p, ok := NewProver(zero(x, y), 194)
	if !ok {
		t.Fatal("commuted ANDs should share the same nodes")
	}
	defer p.Release()
	if p.Equal(Bin("or", x, y)) || p.Equal(Bin("and", x, y)) {
		t.Fatal("proved a distinct value equal to zero")
	}
	if !p.Equal(zero(y, x)) {
		t.Fatal("could not reuse successful gates after exhausting the node budget")
	}
}

func TestProverReusesNodesAfterArenaGrowth(t *testing.T) {
	const pairs = 8
	identity := func(swapped bool) *Expr {
		e := Const(0)
		for i := range pairs {
			a, b := Var(2*i), Var(2*i+1)
			if swapped {
				a, b = b, a
			}
			e = Bin("or", e, Bin("xor", Bin("and", a, b), Bin("and", b, a)))
		}
		return e
	}
	// Each pair needs 128 input nodes and 64 AND nodes. The XOR and OR
	// reduce to zero without allocating nodes.
	const budget = 2 + pairs*192
	target := identity(false)
	if _, ok := NewProver(target, budget-1); ok {
		t.Fatal("proof fit below the required node budget")
	}
	p, ok := NewProver(target, budget)
	defer p.Release()
	if !ok || !p.Equal(identity(true)) {
		t.Fatal("could not reuse nodes at the exact budget after arena growth")
	}
}

func TestReleasedProverDoesNotLeakNodesAcrossProofs(t *testing.T) {
	x := Var(0)
	p, ok := NewProver(Not(x), 130)
	if !ok {
		t.Fatal("complement did not fit its node budget")
	}
	p.Release()

	q, ok := NewProver(x, 66)
	if !ok {
		t.Fatal("variable did not fit its node budget")
	}
	defer q.Release()
	if p.Equal(Not(x)) {
		t.Fatal("released prover still accepted a proof")
	}
	if q.Equal(Not(Not(x))) {
		t.Fatal("new prover used prior nodes to exceed its budget")
	}
	if !q.Equal(Bin("or", x, Const(0))) {
		t.Fatal("rejected candidate made the new prover unusable")
	}
}

func TestOneShotProofsKeepIndependentNodeBudgets(t *testing.T) {
	for _, v := range []int{0, 2, 7, 16} {
		t.Run(exprString(Var(v)), func(t *testing.T) {
			t.Parallel()
			x := Var(v)
			identity := Not(Not(x))
			for range 3 {
				if !ProveEqual(x, identity, 130) {
					t.Fatal("double complement did not fit at 130 nodes")
				}
				if ProveEqual(x, identity, 129) {
					t.Fatal("proof reused nodes from a prior, larger budget")
				}
				or := Bin("or", x, Var(v+1))
				and := Bin("and", x, Var(v+1))
				if ProveEqual(or, and, 1<<10) {
					t.Fatal("distinct Boolean gates proved equal")
				}
				if !ProveEqual(and, Bin("and", Var(v+1), x), 1<<10) {
					t.Fatal("interleaved inputs failed commutativity")
				}
			}
		})
	}
}

func TestProverChecksVariableAfterSharedDAG(t *testing.T) {
	a, b := Var(0), Var(0)
	for range 40 {
		a, b = Bin("and", a, b), Bin("or", a, b)
	}
	p, ok := NewProver(Shift("shl", Var(0), 1), 200)
	if !ok {
		t.Fatal("shift did not fit the proof budget")
	}
	defer p.Release()
	if !p.Equal(Shift("shl", a, 1)) {
		t.Fatal("could not prove the shared DAG is the same input")
	}
	// Without the variable check, stride one can alias this shift of v1
	// to the high 63 bits of v0. The discarded arm forces a DAG scan first.
	if p.Equal(Select(Const(0), b, Shift("shl", Var(1), 1))) {
		t.Fatal("accepted a variable outside the prover's interleaving")
	}
}

func TestSharedBDDOperandsKeepExactBudget(t *testing.T) {
	and := func() *Expr { return Bin("and", Var(0), Var(1)) }
	a := and()
	for _, expr := range []*Expr{Bin("xor", a, a), Bin("xor", and(), and())} {
		if !ProveEqual(expr, Const(0), 194) || ProveEqual(expr, Const(0), 193) {
			t.Fatal("repeated AND changed the proof's 194-node budget")
		}
	}
}
