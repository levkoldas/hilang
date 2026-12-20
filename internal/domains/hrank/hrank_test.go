package hrank

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/std"
)

func tv(n string) *Type           { return &Type{K: "var", Name: n} }
func arr(a, b *Type) *Type        { return &Type{K: "arrow", A: a, B: b} }
func all(n string, a *Type) *Type { return &Type{K: "forall", Name: n, A: a} }
func v(n string) *Term            { return &Term{K: "var", Name: n} }
func lam(x string, b *Term) *Term { return &Term{K: "lam", Name: x, A: b} }
func app(f, a *Term) *Term        { return &Term{K: "app", A: f, B: a} }
func lit(n int64) *Term           { return &Term{K: "lit", N: n} }
func ann(e *Term, t *Type) *Term  { return &Term{K: "ann", A: e, Ty: t} }

// The algorithm checks a rank-2 function against its type, instantiates
// its polymorphic argument at two types, and rejects a monomorphic
// argument for the rank-2 parameter.
func TestDunfieldKrishnaswami(t *testing.T) {
	id := all("a", arr(tv("a"), tv("a")))
	rank2 := arr(id, intType)
	if r := Rank(rank2); r != 2 {
		t.Fatalf("rank %d, want 2", r)
	}
	// λf. (λp. λq. q) (f 1) (f 2) : (∀a. a → a) → Int
	body := lam("f", app(app(ann(lam("p", lam("q", v("q"))), arr(intType, arr(intType, intType))), app(v("f"), lit(1))), app(v("f"), lit(2))))
	if err := elaborate(nil, body, rank2); err != nil {
		t.Fatal(err)
	}
	globals := ctx{{k: "ann", name: "use", ty: rank2}}
	if err := elaborate(globals, app(v("use"), lam("y", v("y"))), intType); err != nil {
		t.Fatalf("a polymorphic argument: %v", err)
	}
	mono := ann(lam("y", lit(3)), arr(intType, intType))
	if err := elaborate(globals, app(v("use"), mono), intType); err == nil {
		t.Fatal("accepted a monomorphic argument for a rank-2 parameter")
	}
	// Type constructors are invariant: List (∀a. a → a) is not List (Int → Int).
	list := func(x *Type) *Type { return &Type{K: "con", Name: "List", Args: []*Type{x}} }
	if err := elaborate(ctx{{k: "ann", name: "xs", ty: list(arr(intType, intType))}}, v("xs"), list(id)); err == nil {
		t.Fatal("List is covariant")
	}
}

// Every polymorphic function of the standard library, which the kernel
// admits, is elaborated by the algorithm at its declared type.
func TestStandardLibraryElaborates(t *testing.T) {
	for _, path := range std.Modules() {
		_, md, _, err := core.StdModule(path)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		g, ok := Extract(&domains.View{Module: path, Data: &md})
		if !ok {
			continue
		}
		if _, err := g.Check(); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
}

// An existential solved to a constructor application whose arguments are
// existentials introduced after it is articulated, as for arrows: the
// fold's ^b becomes List ^a for the polymorphic nil it is given.
func TestArticulatesConstructorSolutions(t *testing.T) {
	list := func(x *Type) *Type { return &Type{K: "con", Name: "List", Args: []*Type{x}} }
	globals := ctx{
		{k: "ann", name: "fold", ty: all("b", arr(tv("b"), arr(intType, tv("b"))))},
		{k: "ann", name: "nil", ty: all("a", list(tv("a")))},
	}
	if err := elaborate(globals, app(app(v("fold"), v("nil")), lit(1)), list(intType)); err != nil {
		t.Fatal(err)
	}
	if err := elaborate(globals, app(app(v("fold"), v("nil")), lit(1)), intType); err == nil {
		t.Fatal("fold nil 1 checked at Int")
	}
}
