package zk

import "testing"

func vr(name string) *expr          { return &expr{op: 'v', v: name} }
func num(n int64) *expr             { return &expr{op: 'n', n: n} }
func bin(op byte, l, r *expr) *expr { return &expr{op: op, l: l, r: r} }

// cube is y = x*x*x + x + 5.
func cube() []Assign {
	x := vr("x")
	return []Assign{{"y", bin('+', bin('+', bin('*', bin('*', x, x), x), x), num(5))}}
}

func TestFoldingDetectsBadWitness(t *testing.T) {
	c := &Circuit{Name: "cube", Assigns: cube(), Public: []string{"y"}, Private: []string{"x"}, Witness: map[string]int64{"x": 3}}
	r, err := c.Compile()
	if err != nil {
		t.Fatal(err)
	}
	z, _ := c.WitnessVector(r, map[string]int64{"x": 3})
	if z[r.Index["y"]] != 35 {
		t.Fatalf("y = %d", z[r.Index["y"]])
	}
	good := Relaxed{Z: z, U: 1, E: make([]uint64, len(r.Cons))}
	bad := Relaxed{Z: append([]uint64(nil), z...), U: 1, E: make([]uint64, len(r.Cons))}
	bad.Z[r.Index["y"]] = 36
	if err := r.Satisfied(r.Fold(good, good, 12345).Z, r.Fold(good, good, 12345).U, r.Fold(good, good, 12345).E); err != nil {
		t.Fatal(err)
	}
	f := r.Fold(good, bad, 987654321)
	if r.Satisfied(f.Z, f.U, f.E) == nil {
		t.Fatal("folding hid an unsatisfied instance")
	}
}

func TestCompileCheckedPreservesPublicPerturbation(t *testing.T) {
	c := Circuit{
		Name:    "square",
		Assigns: []Assign{{"y", bin('*', vr("x"), vr("x"))}},
		Public:  []string{"x", "y", "x"},
		Witness: map[string]int64{"x": 3},
	}
	r, z, err := c.CompileChecked()
	if err != nil {
		t.Fatal(err)
	}
	if got := z[r.Index["y"]]; got != 9 {
		t.Fatalf("checked witness y = %d, want 9", got)
	}
	// At x = -1/2, changing x to x+1 does not change x². Testing the
	// exact increment must detect this, not just a nonzero coefficient.
	c.Witness["x"] = int64((P - 1) / 2)
	if _, _, err := c.CompileChecked(); err == nil || err.Error() != "zk: square: public x is unconstrained" {
		t.Fatalf("increment did not change x²; got %v", err)
	}
	// Original witness failures take precedence over unconstrained publics.
	c.Public = []string{"free", "x"}
	c.Witness["x"] = 3
	c.Assigns = []Assign{{"y", vr("x")}, {"x", bin('+', vr("x"), num(1))}}
	if _, _, err := c.CompileChecked(); err == nil || err.Error() != "zk: constraint 0 unsatisfied" {
		t.Fatalf("invalid witness with an unconstrained public: got %v", err)
	}
}
