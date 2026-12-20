package core

import (
	"strings"
	"testing"
)

const nestedRose = `module t::n where
  data List (a : Type) where
    Nil : List a
    Cons : a -> List a -> List a

  data Rose (a : Type) where
    Node : a -> List (Rose a) -> Rose a

  mutual
    total fn size (t : Rose a) : Nat
      = match t with
        | Node x cs => 1 + sizes cs
    total fn sizes (cs : List (Rose a)) : Nat
      = match cs with
        | Nil => 0
        | Cons c rest => size c + sizes rest
  end
`

// A rose tree nests itself in a List: the occurrence is strictly
// positive, `List (Rose a)` is an auxiliary member of Rose's block with
// its own motive and recursor Rose.rec_1, both recursors are well-typed,
// and the recursor ι-reduces through the children list.
func TestNestedInductiveRecursor(t *testing.T) {
	md := checkedModule(t, nestedRose)
	k := moduleEnv(md)
	for _, name := range []string{"Rose.rec", "Rose.rec_1"} {
		ty := k.globals.At(name)
		if ty == nil {
			t.Fatalf("no %s", name)
		}
		if err := checkType(k, ty); err != nil {
			t.Fatalf("%s : %s is ill-typed: %v", name, ty, err)
		}
	}
	var binders []string
	for ty := k.globals.At("Rose.rec"); ty != nil && ty.Kind == KPi; ty = ty.Args[0] {
		binders = append(binders, ty.Binds[0].Name)
	}
	if want := "a $motive0 $motive1 $minor0 $minor1 $minor2 $x"; strings.Join(binders, " ") != want {
		t.Fatalf("Rose.rec binders %v, want %s", binders, want)
	}
	v := func(n string) *Term { return &Term{Kind: KVar, Name: n} }
	app := func(f *Term, args ...*Term) *Term { return &Term{Kind: KApp, Args: append([]*Term{f}, args...)} }
	lam := func(body *Term, names ...string) *Term {
		for i := len(names) - 1; i >= 0; i-- {
			body = &Term{Kind: KLam, Binds: []*Binding{{Name: names[i]}}, Args: []*Term{body}}
		}
		return body
	}
	lit := func(n string) *Term { return &Term{Kind: KLit, Text: n} }
	add := func(a, b *Term) *Term { return &Term{Kind: KPrim, Name: "+", Args: []*Term{a, b}} }
	intT := con("Int")
	roseInt := &Term{Kind: KCon, Name: "Rose", Args: []*Term{intT}}
	nilR := app(v("Nil"), roseInt)
	leaf := app(v("Node"), intT, lit("6"), nilR)
	tree := app(v("Node"), intT, lit("5"), app(v("Cons"), roseInt, leaf, app(v("Cons"), roseInt, leaf, nilR)))
	// The number of nodes: each node counts 1 plus its children's.
	count := app(v("Rose.rec"), intT, lam(con("Nat"), "x"), lam(con("Nat"), "xs"),
		lam(add(v("ih"), lit("1")), "x", "cs", "ih"), lit("0"),
		lam(add(v("ih0"), v("ih1")), "h", "t", "ih0", "ih1"), tree)
	if got := newEvaluator(k).eval(count, nil); got.kind != vLitV || got.name != "int:3" {
		t.Fatalf("Rose.rec counted %s, want 3", newEvaluator(k).readTerm(got))
	}
}

// Nested occurrences through an Array, an indexed container (at its
// parameter) and a nested family, and a non-uniform direct occurrence:
// each recursor is well-typed, and a field of a member applied to other
// parameters gets no hypothesis.
func TestNestedInductiveFamilies(t *testing.T) {
	md := checkedModule(t, `module t::f where
  data List (a : Type) where
    Nil : List a
    Cons : a -> List a -> List a
  data Vect (n : Nat) (a : Type) where
    VNil : Vect 0 a
    VCons : a -> Vect n a -> Vect (n + 1) a
  data Rose (a : Type) where
    Node : a -> List (Rose a) -> Rose a
  data Tree where
    Leaf : Int -> Tree
    Branch : Array Tree -> Tree
  data Wide where
    Wide3 : Vect 3 Wide -> Wide
  data Forest (a : Type) where
    Grove : Rose (Forest a) -> Forest a
  data Odd (a : Type) where
    Stop : Odd a
    Swap : Odd Int -> Odd a
`)
	k := moduleEnv(md)
	for _, name := range []string{"Tree.rec", "Wide.rec", "Wide.rec_1", "Forest.rec", "Forest.rec_1", "Forest.rec_2", "Odd.rec"} {
		ty := k.globals.At(name)
		if ty == nil {
			t.Fatalf("no %s", name)
		}
		if err := checkType(k, ty); err != nil {
			t.Fatalf("%s : %s is ill-typed: %v", name, ty, err)
		}
	}
	if k.globals.At("Tree.rec_1") != nil {
		t.Fatal("an Array field made an auxiliary member")
	}
	if ty := k.globals.At("Odd.rec"); strings.Contains(ty.String(), "$ih") {
		t.Fatalf("a non-uniform field got a hypothesis: %s", ty)
	}
}

func TestNestedPositivityRejections(t *testing.T) {
	for _, c := range []struct{ src, want string }{
		{"module t::p where\n  data Neg (a : Type) where\n    MkNeg : (a -> Int) -> Neg a\n  data Bad where\n    B : Neg Bad -> Bad\n",
			"Bad occurs negatively (to the left of an arrow) in (ω _:Bad) -> Int: the type is not strictly positive (in Neg's constructor MkNeg at Neg<Bad>)"},
		{"module t::p where\n  data Tag (t : Type) where\n    T : Tag Int\n  data Bad where\n    B : Tag Bad -> Bad\n",
			"Bad occurs in the index"},
		{"module t::p where\n  data Nest (a : Type) where\n    Done : Nest a\n    More : Nest (Array a) -> Nest a\n  data Bad where\n    B : Nest Bad -> Bad\n",
			"expands more than 16 levels deep"},
		{"module t::p where\n  data Box (a : Type) where\n    MkBox : a -> Box a\n  data Bad where\n    B : (n : Int) -> Box ({v : Int | v = n} -> Bad) -> Bad\n",
			"depends on the constructor's own arguments"},
		{"module t::p where\n  data Bad where\n    B : Array (Array Bad -> Int) -> Bad\n",
			"Bad occurs negatively"},
	} {
		_, err := elaborateAndCheck(c.src)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: want %q, got %v", c.src, c.want, err)
		}
	}
}

// Structural recursion reaches through nested occurrences: a rose
// tree's children list, and the elements of an array of children taken
// at an index proved in bounds (the loop over the array breaks the tie
// with the linear metric array_len xs − i).
func TestNestedStructuralTermination(t *testing.T) {
	checkedModule(t, nestedRose)
	checkedModule(t, `module t::a where
  data Tree where
    Leaf : Int -> Tree
    Node : Array Tree -> Tree

  mutual
    total fn size (t : Tree) : Nat
      = match t with
        | Leaf n => 1
        | Node xs => 1 + sizeFrom xs 0
    total fn sizeFrom (xs : Array Tree) (i : Nat) : Nat
      = if i < array_len xs then size (array_get xs i) + sizeFrom xs (i + 1) else 0
  end

  total fn depthFrom (xs : Array Tree) (i : Nat) : Nat
    decreases (xs, array_len xs - i)
    = if i < array_len xs then
        (match array_get xs i with
         | Leaf n => 1
         | Node ys => 1 + depthFrom ys 0) + depthFrom xs (i + 1)
      else 0
`)
	for _, c := range []struct{ src, want string }{
		// The element is taken without its index in bounds.
		{`module t::b where
  data Tree where
    Leaf : Int -> Tree
    Node : Array Tree -> Tree
  total fn first (t : Tree) : Int
    = match t with
      | Leaf n => n
      | Node xs => first (array_get xs 0)
`, "termination of first not proved"},
		// A let rebinding the parameter does not make the match on it a
		// descent from the parameter.
		{`module t::s where
  data T where
    Leaf : T
    Node : T -> T
  total fn f (t : T) : Nat
    = let t = Node t in
      match t with
      | Leaf => 0
      | Node c => f c
`, "termination of f not proved"},
	} {
		_, err := elaborateAndCheck(c.src)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: want %q, got %v", c.src, c.want, err)
		}
	}
}
