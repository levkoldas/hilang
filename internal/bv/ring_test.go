package bv

import (
	"bytes"
	"math/rand/v2"
	"testing"
	"time"
)

func TestRingEqual(t *testing.T) {
	x, y := Var(0), Var(1)
	lhs := Bin("mul", Bin("add", x, y), Bin("sub", x, y))
	rhs := Bin("sub", Bin("mul", x, x), Bin("mul", y, y))
	if !RingEqual(lhs, rhs) {
		t.Fatal("(x+y)(x-y) = x²-y² not proved")
	}
	if RingEqual(Bin("mul", x, y), Bin("mul", x, x)) {
		t.Fatal("x·y = x·x proved")
	}
	if !RingEqual(Not(x), Bin("sub", Const(^uint64(0)), x)) {
		t.Fatal("not x = -1-x not proved")
	}
}

// TestRingEqualSound checks every ring proof on random inputs.
func TestRingEqualSound(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for range 3000 {
		a, b := randomExpr(r, 4), randomExpr(r, 4)
		if !RingEqual(a, b) {
			continue
		}
		for range 32 {
			in := []uint64{r.Uint64(), r.Uint64()}
			if Eval(a, in) != Eval(b, in) {
				t.Fatalf("ring proved %s = %s, differ on %v", exprString(a), exprString(b), in)
			}
		}
	}
}

func TestSharedDAG(t *testing.T) {
	x := Var(0)
	e := x
	for range 40 {
		e = Bin("add", e, e)
	}
	enc := e.Encode()
	if len(enc) >= 1024 {
		t.Fatalf("DAG encodes in %d bytes", len(enc))
	}
	d, err := Decode(enc)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(d.Encode(), enc) {
		t.Fatal("re-encoding differs")
	}
	start := time.Now()
	if !ProveEqual(d, Shift("shl", x, 40), 1<<16) {
		t.Fatal("2^40·x not proved")
	}
	if time.Since(start) > time.Second {
		t.Fatalf("proof took %v", time.Since(start))
	}
	ca, _, _ := Canonical(d, x)
	if !bytes.Equal(ca.Encode(), enc) {
		t.Fatal("Canonical lost sharing")
	}
}

func TestDecodeRejectsBadReferences(t *testing.T) {
	for _, b := range [][]byte{
		{byte(opRef), 0}, // nothing to refer to
		{byte(opAdd), byte(opRef), 0, byte(opConst), 1}, // ancestor cycle
	} {
		if _, err := Decode(b); err == nil {
			t.Fatalf("Decode(%v) accepted", b)
		}
	}
}

func TestDivisionTemplates(t *testing.T) {
	cases := [][3]int64{{7, 0, 0}, {-7, 0, 0}, {8, 0, 3}, {-8, 0, 3}, {1, 0, 0}}
	// Magic constants from Hacker's Delight, table 10-2 (W = 64).
	cases[0] = [3]int64{7, 0x4924924924924925, 1}
	cases[1] = [3]int64{-7, -0x4924924924924925, 1}
	cases = append(cases, [3]int64{3, 0x5555555555555556, 0}, [3]int64{5, 0x6666666666666667, 1})
	r := rand.New(rand.NewPCG(5, 6))
	for _, c := range cases {
		if !MagicValid(c[0], c[1], uint64(c[2])) {
			t.Fatalf("%v not a valid triple", c)
		}
		div := SignedDivTemplate(c[0], c[1], uint64(c[2]))
		mod := SignedModTemplate(c[0], c[1], uint64(c[2]))
		for i := range 2000 {
			x := int64(r.Uint64())
			switch i {
			case 0:
				x = -1 << 63
			case 1:
				x = 1<<63 - 1
			}
			if q := int64(Eval(div, []uint64{uint64(x)})); q != x/c[0] {
				t.Fatalf("%v: %d / %d = %d, template %d", c, x, c[0], x/c[0], q)
			}
			if m := int64(Eval(mod, []uint64{uint64(x)})); m != x%c[0] {
				t.Fatalf("%v: %d %% %d = %d, template %d", c, x, c[0], x%c[0], m)
			}
		}
	}
}

func TestRingKeyCanonical(t *testing.T) {
	x, y := Var(0), Var(1)
	name := func(e *Expr) string { return string(e.Encode()) }
	k1, ok1 := RingKey(Bin("mul", Bin("add", x, y), Bin("sub", x, y)), name)
	k2, ok2 := RingKey(Bin("sub", Bin("mul", x, x), Bin("mul", y, y)), name)
	k3, ok3 := RingKey(Bin("add", Bin("mul", x, x), Bin("mul", y, y)), name)
	if !ok1 || !ok2 || !ok3 {
		t.Fatal("RingKey failed")
	}
	if k1 != k2 {
		t.Errorf("(x+y)(x-y) key %q != x²-y² key %q", k1, k2)
	}
	if k1 == k3 {
		t.Error("x²-y² and x²+y² share a key")
	}
}

func TestEvalOpTraps(t *testing.T) {
	if _, ok := EvalOp("div", 1<<63, ^uint64(0)); ok {
		t.Error("MinInt / -1 must trap")
	}
	if _, ok := EvalOp("mod", 5, 0); ok {
		t.Error("mod by zero must trap")
	}
	if v, ok := EvalOp("setlt", ^uint64(0), 0); !ok || v != 1 {
		t.Error("setlt is signed")
	}
}
