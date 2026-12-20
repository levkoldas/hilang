package core

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

func checkedModule(t *testing.T, src string) ModuleData {
	t.Helper()
	m, err := elaborateAndCheck(src)
	if err != nil {
		t.Fatalf("%v\n%s", err, src)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

func declNamed(md ModuleData, name string) *Decl {
	for i := range md.Decls {
		if md.Decls[i].Name == name {
			return &md.Decls[i]
		}
	}
	return nil
}

const pointSource = `module t::p where
  structure Point (a : Type) where
    x : a
    y : a

  structure Sized where
    n : Nat
    bound : {v : Int | v ≥ n}

  fn swap (p : Point Int) : Point Int = { y := p.x, x := p.y }
  fn second (p : Point Int) : Int = p.2
  fn mk : Point Int = Point.mk 1 2
  fn slack (s : Sized) : Nat = s.bound - s.n
`

func TestStructuresElaborate(t *testing.T) {
	md := checkedModule(t, pointSource)
	for _, name := range []string{"Point", "Point.x", "Point.y", "Sized.n", "Sized.bound"} {
		if declNamed(md, name) == nil {
			t.Fatalf("no declaration %s", name)
		}
	}
	// The out-of-order record evaluates its fields as written, then
	// builds Point.mk with them in declaration order.
	body := declNamed(md, "swap").Body
	if body.Kind != KLet || body.Binds[0].Name != "$y" {
		t.Fatalf("swap = %s", body)
	}
	if got := declNamed(md, "second").Body; got.Kind != KApp || got.Args[0].Name != "Point.y" {
		t.Fatalf("p.2 = %s", got)
	}
	mono, err := Monomorphize(md)
	if err != nil {
		t.Fatal(err)
	}
	if d := declNamed(mono, "Point%Int"); d == nil || len(d.Ctors) != 1 || d.Ctors[0].Name != "Point.mk%Int" {
		t.Fatalf("Point at Int: %+v", d)
	}
}

// Structures are compared up to η: a value equals the constructor applied
// to its projections, and to nothing else.
func TestStructureEta(t *testing.T) {
	md := checkedModule(t, pointSource)
	k := moduleEnv(md)
	pt := &Term{Kind: KCon, Name: "Point", Args: []*Term{con("Int")}}
	k = k.bind("p", pt, ir.Unrestricted).bind("q", pt, ir.Unrestricted)
	proj := func(f, of string) *Term {
		return &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "Point." + f}, con("Int"), {Kind: KVar, Name: of}}}
	}
	mk := func(x, y *Term) *Term {
		return &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "Point.mk"}, con("Int"), x, y}}
	}
	p := &Term{Kind: KVar, Name: "p"}
	if !defEqIn(k, mk(proj("x", "p"), proj("y", "p")), p) {
		t.Fatal("Point.mk p.x p.y ≢ p")
	}
	if defEqIn(k, mk(proj("y", "p"), proj("x", "p")), p) {
		t.Fatal("Point.mk p.y p.x ≡ p")
	}
	if defEqIn(k, mk(proj("x", "p"), proj("y", "q")), p) {
		t.Fatal("Point.mk p.x q.y ≡ p")
	}
	lit := &Term{Kind: KLit, Name: "int", Text: "3", Value: 3}
	if !defEqIn(k, &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "Point.x"}, con("Int"), mk(lit, p)}}, lit) {
		t.Fatal("(Point.mk 3 p).x ≢ 3")
	}
}

// The kernel admits a structure only with its projections in the
// generated form, which η relies on.
func TestForgedProjectionRejected(t *testing.T) {
	md := checkedModule(t, pointSource)
	d := declNamed(md, "Point.x")
	arm := d.Body.Cases[0]
	arm.Body = &Term{Kind: KVar, Name: arm.Pattern.Args[1].Name}
	data := Encode(md)
	err := Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)})
	if err == nil || !strings.Contains(err.Error(), "projection Point.x") {
		t.Fatalf("forged projection: %v", err)
	}
}

const classSource = `module t::c where
  data List (a : Type) where
    Nil : List a
    Cons : a -> List a -> List a

  class Eq (a : Type) where
    eq : a -> a -> Bool
    ne : a -> a -> Bool
    ne x y = if eq x y then false else true

  class Ord (a : Type) extends Eq a where
    le : a -> a -> Bool

  instance : Eq Int where
    eq x y = x = y
  instance : Ord Int where
    le x y = x ≤ y
  instance eqList [e : Eq a] : Eq (List a) where
    eq xs ys = match xs with
      | Nil => (match ys with
        | Nil => true
        | Cons z zs => false)
      | Cons x rest => (match ys with
        | Nil => false
        | Cons y more => if eq x y then eq rest more else false)

  fn larger [o : Ord a] (x : a) (y : a) : a = if le x y then y else x
  fn differ [o : Ord a] (x : a) (y : a) : Bool = ne x y
  fn main (n : Int) : Int =
    let m = larger n 3 in
    if differ m 0 then (if eq (Cons m Nil) (Cons 3 Nil) then 1 else 2) else 0
`

func TestClassesResolveAndSpecialize(t *testing.T) {
	md := checkedModule(t, classSource)
	if d := declNamed(md, "eqList.eq"); d == nil {
		t.Fatal("no method eqList.eq")
	}
	mono, err := Monomorphize(md)
	if err != nil {
		t.Fatal(err)
	}
	// No dictionary survives: no instance, no class projection.
	dictionary := map[string]bool{}
	for _, d := range md.Decls {
		if slices.Contains(d.Modifiers, "instance") || strings.HasPrefix(d.Name, "Eq.") || strings.HasPrefix(d.Name, "Ord.") {
			dictionary[d.Name] = true
		}
	}
	var names []string
	for _, d := range mono.Decls {
		names = append(names, d.Name)
		if dictionary[d.Name] {
			t.Fatalf("%s survives specialization", d.Name)
		}
		var walk func(x *Term)
		walk = func(x *Term) {
			if x == nil {
				return
			}
			if x.Kind == KVar && dictionary[x.Name] {
				t.Fatalf("%s refers to the dictionary %s", d.Name, x.Name)
			}
			for _, a := range x.Args {
				walk(a)
			}
			for _, c := range x.Cases {
				walk(c.Body)
			}
		}
		walk(d.Body)
	}
	for _, want := range []string{"larger%Int%instOrdInt", "differ%Int%instOrdInt", "eqList.eq%Int%instEqInt", "instEqInt.ne"} {
		if !slices.Contains(names, want) {
			t.Fatalf("no specialization %s in %v", want, names)
		}
	}
	// The method call is a direct call of the instance's method.
	if body := declNamed(mono, "larger%Int%instOrdInt").Body; body.Kind != KIf || body.Args[0].Kind != KApp || body.Args[0].Args[0].Name != "instOrdInt.le" {
		t.Fatalf("larger at Int: %s", body)
	}
}

func TestInstanceErrors(t *testing.T) {
	const class = "module t::e where\n  class Show (a : Type) where\n    show : a -> Int\n"
	for _, c := range []struct{ src, want string }{
		{class + "  instance s1 : Show Int where\n    show x = x\n  instance s2 : Show Int where\n    show x = 0\n",
			"instance s2 overlaps instance s1"},
		{"module t::e where\n  data List (a : Type) where\n    Nil : List a\n  class Show (a : Type) where\n    show : a -> Int\n" +
			"  instance [s : Show a] : Show (List a) where\n    show xs = 0\n  instance : Show (List Int) where\n    show xs = 1\n",
			"overlaps instance instShowList"},
		{class + "  instance : Show Int where\n    show x = x\n  fn f (b : Bool) : Int = show b\n", "no instance of Show"},
		{class + "  instance : Show Int where\n    shw x = x\n", "shw is not a method of Show"},
		{"module t::e where\n  class Show (a : Type) where\n    show : a -> Int\n    width : a -> Int\n  instance : Show Int where\n    show x = x\n",
			"does not define the method width"},
		{class + "  instance : Int where\n    show x = x\n", "is not a class"},
	} {
		_, err := elaborateAndCheck(c.src)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: want %q, got %v", c.src, c.want, err)
		}
	}
}

const mutualSource = `module t::m where
  mutual
    total fn even (n : Nat) : Bool
      = if n = 0 then true else odd (n - 1)
    total fn odd (n : Nat) : Bool
      = if n = 0 then false else even (n - 1)
  end

  mutual
    data Tree where
      Node : Int -> Forest -> Tree
    data Forest where
      Nil : Forest
      Cons : Tree -> Forest -> Forest
  end

  mutual
    total fn size (t : Tree) : Int
      = match t with
        | Node v f => 1 + sizeF f
    total fn sizeF (f : Forest) : Int
      = match f with
        | Nil => 0
        | Cons t rest => size t + sizeF rest
  end
`

func TestMutualRecursionAndInduction(t *testing.T) {
	md := checkedModule(t, mutualSource)
	k := moduleEnv(md)
	// The joint recursor: Π (two motives) (three minor premises) (x : Tree) → motive₀ x.
	ty := k.globals.At("Tree.rec")
	var binders []string
	for ty != nil && ty.Kind == KPi {
		binders = append(binders, ty.Binds[0].Name)
		ty = ty.Args[0]
	}
	if want := []string{"$motive0", "$motive1", "$minor0", "$minor1", "$minor2", "$x"}; !slices.Equal(binders, want) {
		t.Fatalf("Tree.rec binders %v, want %v", binders, want)
	}
	if ty.Kind != KApp || ty.Args[0].Name != "$motive0" {
		t.Fatalf("Tree.rec result %s", ty)
	}
	if ty := k.globals.At("Forest.rec"); ty == nil {
		t.Fatal("no Forest.rec")
	}
}

func TestMutualRejections(t *testing.T) {
	for _, c := range []struct{ src, want string }{
		{"module t::m where\n  mutual\n    total fn ping (n : Nat) : Bool\n      = if n = 0 then true else pong (n + 1)\n" +
			"    total fn pong (n : Nat) : Bool\n      = if n = 0 then false else ping n\n  end\n",
			"termination of the mutually recursive functions ping, pong not proved"},
		{"module t::m where\n  mutual\n    data A where\n      MkA : (B -> Int) -> A\n    data B where\n      MkB : A -> B\n  end\n",
			"B occurs negatively"},
		{"module t::m where\n  mutual\n    data A (x : Int) where\n      MkA : B -> A x\n    data B where\n      MkB : A 1 -> B\n  end\n",
			"must have the same parameters"},
	} {
		_, err := elaborateAndCheck(c.src)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: want %q, got %v", c.src, c.want, err)
		}
	}
}

func TestQuantifiersAndFormulaSpans(t *testing.T) {
	// A quantifier's range may be symbolic (choices.md C8).
	ok := "module t::q where\n  fn f (x : {v : Int | ∀ i < 3, v ≥ i}) : {r : Int | r ≥ 2} = x\n" +
		"  fn g (x : {v : Int | ∃ i : Fin 2, v = i}) : {r : Int | r ≤ 1} = x\n" +
		"  fn h (n : Int) (x : {v : Int | ∀ i < n, v ≥ i}) : Int = x\n"
	if _, err := elaborateAndCheck(ok); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ src, want, at string }{
		{"module t::q where\n  fn f (s : Int) (x : {v : Int | ∀ i ∈ s, v ≥ i}) : Int = x\n", "membership is not in the logic", "∀ i ∈ s, v ≥ i"},
		{"module t::q where\n  fn f (x : {v : Int | ∃ i : Bool, v ≥ 0}) : Int = x\n", "its domain is not Fin n, Nat or Int", "∃ i : Bool, v ≥ 0"},
		{"module t::q where\n  fn f (x : {v : Int | v +% 2 ≥ 0}) : Int = x\n", "outside the refinement logic", "v +% 2"},
		{"module t::q where\n  fn f (x : Int) : Int\n    requires x ≥ 0 ∧ x ∈ 3\n    = x\n", "membership", "x ∈ 3"},
	} {
		_, err := elaborateAndCheck(c.src)
		var d Diagnostic
		if !errors.As(err, &d) || !strings.Contains(d.Message, c.want) {
			t.Errorf("%s: want %q, got %v", c.src, c.want, err)
			continue
		}
		if got := c.src[d.Span.Lo:d.Span.Hi]; got != c.at {
			t.Errorf("%s: diagnostic at %q, want %q", c.src, got, c.at)
		}
	}
}

// An imported module's classes and instances take part in resolution:
// methods are called qualified, instances are found in the table.
func TestImportedClassesResolve(t *testing.T) {
	lib := "module lib::show where\n  class Show (a : Type) where\n    show : a -> Int\n  instance : Show Int where\n    show x = x + 1\n"
	app := "module app::main where\n  import lib::show as S\n  fn main (n : Int) : Int = S::show n\n"
	resolve := func(path string) ([]byte, error) {
		if path != "lib::show" {
			return nil, errors.New("no module " + path)
		}
		return []byte(lib), nil
	}
	m, err := ElaborateModule([]byte(app), hash.Bytes([]byte(app)), resolve)
	if err != nil {
		t.Fatal(err)
	}
	md, err := CheckAndDecode(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	mono, err := Monomorphize(md)
	if err != nil {
		t.Fatal(err)
	}
	if body := declNamed(mono, "main").Body; body.Kind != KApp || body.Args[0].Name != "lib::show::instShowInt.show" {
		t.Fatalf("main = %s", body)
	}
}

// A negated branch condition is a path condition too: the inverted form
// of a counting loop terminates for the same reason.
func TestTerminationUnderNegatedCondition(t *testing.T) {
	for _, src := range []string{
		"module t::n where\n  total fn sum (i : Int) (n : Int) : Int\n    = if ¬ (i < n) then 0 else i + sum (i + 1) n\n",
		"module t::n where\n  total fn fact (n : Int) : Int\n    = if ¬ (n ≤ 1) then n * fact (n - 1) else 1\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
}

// cases splits on a constructor without an induction hypothesis; exact
// closes a goal by a named law and fails when the law leaves a residue.
func TestCasesAndExactTactics(t *testing.T) {
	checkedModule(t, `module t::c where
  total fn isNil (xs : List Int) : Bool
    = match xs with
      | Nil => true
      | Cons y ys => false
  theorem nil_or_cons (xs : List Int) : isNil xs = true ∨ isNil xs = false := by { cases xs }
  theorem nil_right (xs : List Int) : append xs Nil = xs := by { exact append_nil }
`)
	_, err := elaborateAndCheck(`module t::c where
  theorem wrong (xs : List Int) (ys : List Int) : append xs ys = append ys xs := by { exact append_nil }
`)
	if err == nil || !strings.Contains(err.Error(), "exact") {
		t.Fatalf("exact proved a goal its law does not: %v", err)
	}
}

// An induction hypothesis about a call the goal unfolds is simplified with
// it (reverted into the goal), and a variable of a data type is split
// automatically: sortedness of insertion needs both.
func TestInductionRevertsHypothesisAndSplits(t *testing.T) {
	checkedModule(t, `module t::s where
  total fn ordered (xs : List Int) : Bool
    = match xs with
      | Nil => true
      | Cons y ys => (match ys with
        | Nil => true
        | Cons z zs => if y ≤ z then ordered ys else false)
  theorem ordered_insert (x : Int) (xs : List Int) : ordered (insertSorted ordInt x xs) = ordered xs := by { induction xs }
`)
}
