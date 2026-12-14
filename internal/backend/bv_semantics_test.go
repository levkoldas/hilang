package backend

import (
	"math/rand/v2"
	"testing"

	"hilang/internal/bv"
)

// TestBVEvalMatchesBackend checks that the prover's semantics of every
// operation it shares with the backend agree with evalOp.
func TestBVEvalMatchesBackend(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	x, y := bv.Var(0), bv.Var(1)
	cases := map[Opcode]*bv.Expr{
		OpAdd: bv.Bin("add", x, y), OpSub: bv.Bin("sub", x, y), OpMul: bv.Bin("mul", x, y),
		OpAnd: bv.Bin("and", x, y), OpOr: bv.Bin("or", x, y), OpXor: bv.Bin("xor", x, y),
		OpMulHi: bv.MulHi(x, y),
		OpSetEq: bv.Set("eq", x, y), OpSetNe: bv.Set("ne", x, y), OpSetLt: bv.Set("lt", x, y),
		OpSetLe: bv.Set("le", x, y), OpSetGt: bv.Set("gt", x, y), OpSetGe: bv.Set("ge", x, y),
	}
	sample := func() uint64 {
		switch r.IntN(4) {
		case 0:
			return uint64(r.IntN(5)) - 2
		case 1:
			return 1<<63 + uint64(r.IntN(3)) - 1
		}
		return r.Uint64()
	}
	for op, e := range cases {
		for range 10000 {
			a, b := sample(), sample()
			want, _ := evalOp(op, a, b)
			if got := bv.Eval(e, []uint64{a, b}); got != want {
				t.Fatalf("%s(%#x, %#x): bv %#x, backend %#x", op, a, b, got, want)
			}
		}
	}
	for range 10000 {
		c, a, b := sample(), sample(), sample()
		want := b
		if c != 0 {
			want = a
		}
		if got := bv.Eval(bv.Select(bv.Var(0), x, y), []uint64{c}); c != 0 && got != c {
			t.Fatalf("select(%#x): %#x", c, got)
		}
		if got := bv.Eval(bv.Select(bv.Var(2), x, y), []uint64{a, b, c}); got != want {
			t.Fatalf("select(%#x, %#x, %#x): %#x, want %#x", c, a, b, got, want)
		}
		for _, n := range []uint64{0, 1, 13, 63} {
			s, _ := evalOp(OpShl, a, n)
			v, _ := evalOp(OpSar, a, n)
			if bv.Eval(bv.Shift("shl", x, n), []uint64{a}) != s || bv.Eval(bv.Shift("sar", x, n), []uint64{a}) != v {
				t.Fatalf("shift of %#x by %d", a, n)
			}
		}
	}
}

func TestMagicValid(t *testing.T) {
	for _, d := range []int64{3, 5, 7, 10, 641, -3, -7, 1 << 40} {
		if isPowerOfTwo(uint64(d)) {
			continue
		}
		m, s := signedMagic(d)
		if !bv.MagicValid(d, m, s) {
			t.Fatalf("magic for %d rejected: m=%d s=%d", d, m, s)
		}
	}
	m, s := signedMagic(7)
	if bv.MagicValid(7, m+1, s) || bv.MagicValid(7, m-1, s) {
		t.Fatal("magic number off by one accepted")
	}
}
