package zk

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// R1CS and its PLONK arithmetization accept the circuit's witness and both
// reject it once a public output is off by one, on random circuits mixing
// sums, constant scalings and products.
func TestPlonkAgreesWithR1CS(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	term := func(vars []string) *expr {
		switch r.IntN(3) {
		case 0:
			return num(int64(r.IntN(9) + 1))
		case 1:
			return vr(vars[r.IntN(len(vars))])
		}
		return bin('*', num(int64(r.IntN(5)+1)), vr(vars[r.IntN(len(vars))]))
	}
	for iter := range 300 {
		c := &Circuit{Name: "c", Private: []string{"x", "y"}, Witness: map[string]int64{"x": r.Int64N(50), "y": r.Int64N(50) - 25}}
		vars := []string{"x", "y"}
		for k := range 1 + r.IntN(4) {
			e := term(vars)
			for range r.IntN(3) {
				e = bin("+-*"[r.IntN(3)], e, term(vars))
			}
			name := fmt.Sprint("v", k)
			c.Assigns = append(c.Assigns, Assign{name, e})
			vars = append(vars, name)
		}
		out := vars[len(vars)-1]
		c.Public = []string{out}
		rc, err := c.Compile()
		if err != nil {
			t.Fatal(err)
		}
		z, err := c.WitnessVector(rc, c.Witness)
		if err != nil {
			t.Fatal(err)
		}
		if err := rc.Satisfied(z, 1, nil); err != nil {
			t.Fatalf("%d: r1cs: %v", iter, err)
		}
		p := rc.Plonk()
		if err := p.Satisfied(p.Assignment(z)); err != nil {
			t.Fatalf("%d: %v: plonk: %v", iter, c.Assigns, err)
		}
		bad := append([]uint64(nil), z...)
		bad[rc.Index[out]] = add(bad[rc.Index[out]], 1)
		if rc.Satisfied(bad, 1, nil) == nil {
			continue // the output does not depend on the constraints (e.g. a constant)
		}
		if p.Satisfied(p.Assignment(bad)) == nil {
			t.Fatalf("%d: %v: plonk accepts a wrong output", iter, c.Assigns)
		}
	}
}

func TestExportsAreJSON(t *testing.T) {
	c := &Circuit{Name: "cube", Assigns: cube(), Public: []string{"y"}, Private: []string{"x"}}
	r, err := c.Compile()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.R1CSJSON(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Plonk().JSON(); err != nil {
		t.Fatal(err)
	}
}
