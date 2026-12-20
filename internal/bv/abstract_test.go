package bv

import (
	"math/rand/v2"
	"testing"
)

// Claims over products a BDD cannot represent are proved with the products
// abstracted, refuted when the abstract counterexample is real, and decided
// on the products themselves when it is spurious.
func TestProductsAbstracted(t *testing.T) {
	x, y, z := Var(0), Var(1), Var(2)
	high := MulHi(x, y)
	low := Bin("mul", x, y)
	merged := Bin("or", Bin("and", high, z), Bin("and", MulHi(x, y), Not(z)))
	if !ProveEqual(merged, high, 1<<12) {
		t.Fatal("(h & z) | (h & ^z) = h not proved for h = mulhi x y")
	}
	if !ProveEqual(Set("lt", Bin("xor", low, z), Const(0)), Set("lt", Bin("xor", z, Bin("mul", x, y)), Const(0)), 1<<12) {
		t.Fatal("sign of x*y ^ z not proved commutative")
	}
	if ProveEqual(Bin("and", high, Const(1)), Bin("and", low, Const(1)), 1<<12) {
		t.Fatal("the low bits of the high and low products proved equal")
	}
	if !ProveEqual(MulHi(x, Const(0)), Const(0), 1<<12) {
		t.Fatal("mulhi x 0 = 0 not proved through the products")
	}
}

// Claims that relate their sides through shared operands are proved with
// those operands abstracted, even when the operands' own BDDs (here a
// magic-division quotient and a product by a dense constant) exceed the
// budget; a claim false for some operand values is not.
func TestSharedOperandsAbstracted(t *testing.T) {
	x := Var(0)
	q := Bin("sub", Shift("sar", MulHi(x, Const(4153837486827862103)), 51), Shift("sar", Shift("sar", MulHi(x, Const(4153837486827862103)), 51), 63))
	p := Bin("mul", q, Const(10000000000000000))
	if !ProveEqual(Set("eq", Bin("sub", x, p), Const(0)), Set("eq", x, p), 1<<16) {
		t.Fatal("x − p = 0 not proved equal to x = p")
	}
	if !ProveEqual(Set("ne", Bin("sub", q, x), Const(0)), Set("ne", x, q), 1<<16) {
		t.Fatal("q − x ≠ 0 not proved equal to x ≠ q")
	}
	if ProveEqual(Set("eq", Bin("sub", x, p), Const(0)), Set("eq", x, Bin("add", p, Const(1))), 1<<16) {
		t.Fatal("x − p = 0 proved equal to x = p + 1")
	}
	if ProveEqual(Set("lt", Bin("sub", x, p), Const(0)), Set("lt", x, p), 1<<16) {
		t.Fatal("x − p < 0 proved equal to x < p, which overflow breaks")
	}
}

// A proof with abstracted products never claims a false equality.
func TestAbstractedProofsSound(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 3))
	leaf := func() *Expr {
		if r.IntN(2) == 0 {
			return Var(r.IntN(3))
		}
		return Const(uint64(r.IntN(4)))
	}
	var gen func(depth int) *Expr
	gen = func(depth int) *Expr {
		if depth == 0 {
			return leaf()
		}
		a, b := gen(depth-1), gen(depth-1)
		switch r.IntN(6) {
		case 0:
			return MulHi(a, b)
		case 1:
			return Bin("mul", a, b)
		case 2:
			return Bin("and", a, b)
		case 3:
			return Bin("xor", a, b)
		case 4:
			return Set("lt", a, b)
		default:
			return Bin("add", a, b)
		}
	}
	inputs := [][]uint64{{0, 0, 0}, {1, 2, 3}, {^uint64(0), 5, 1 << 63}, {0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 7}, {3, 1 << 32, 1<<32 + 1}}
	proved := 0
	for range 400 {
		a, b := gen(2), gen(2)
		if !ProveEqual(a, b, 1<<14) {
			continue
		}
		proved++
		for _, in := range inputs {
			if Eval(a, in) != Eval(b, in) {
				t.Fatalf("claimed equal but differ on %v", in)
			}
		}
	}
	if proved == 0 {
		t.Fatal("no random claim was proved")
	}
}
