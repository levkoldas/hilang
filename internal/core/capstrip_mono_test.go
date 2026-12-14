package core

import (
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// cap-strip leaves a function's type parameters to monomorphization: a
// class method call (println's Display.display) is still specialized to
// its instance after the mid-end, so no specialized projection reads an
// instance parameter it no longer has.
func TestCapStripKeepsTypeParametersForMonomorphization(t *testing.T) {
	src := []byte("module t::show where\n  total fn main (n : Int) : Int = let u = println n in 0\n")
	m, err := Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := CheckAndDecode(ir.Module{IR: ir.CORE, Data: m.Data, Hash: hash.Bytes(m.Data)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	mid, _, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	mono, err := Monomorphize(mid)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range mono.Decls {
		free := map[string]bool{}
		freeNames(d.Body, free)
		for _, p := range d.Params {
			delete(free, p.Name)
		}
		if free["self"] {
			t.Fatalf("%s reads the instance parameter self it no longer has: %s", d.Name, d.Body)
		}
	}
}
