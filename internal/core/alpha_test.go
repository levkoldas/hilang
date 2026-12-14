package core

import (
	"slices"
	"strings"
	"testing"
)

// A function whose row is latent at its last argument is accepted where
// an arrow type with the same row is expected: `fn w (fd : Int) (s :
// String) : () ! {Out}` passed for `g : Int -> String -> () ! {Out}`.
func TestEffectfulFunctionArgumentMatchesArrowType(t *testing.T) {
	src := `module t::ho where
  effect Out { write : Int -> String -> () }
  fn apply2 (g : Int -> String -> () ! {Out}) : () ! {Out} = g 1 "x"
  fn w (fd : Int) (s : String) : () ! {Out} = perform Out.write(fd, s)
  fn main : () ! {Out} = apply2 w
`
	if _, err := elaborateAndCheck(src); err != nil {
		t.Fatal(err)
	}
}

// A partial application performs nothing: only the application that
// saturates a function has its row.
func TestPartialApplicationIsPure(t *testing.T) {
	md := checkedModule(t, `module t::pa where
  effect Out { write : Int -> String -> () }
  fn w (fd : Int) (s : String) : () ! {Out} = perform Out.write(fd, s)
  fn part : String -> () ! {Out} = w 1
`)
	if d := declNamed(md, "part"); d == nil || len(d.Effect.Labels) != 0 {
		t.Fatalf("partial application has row %v", d.Effect)
	}
}

// Effectful class methods: the class names an effect the module declares
// after it, whose operation mentions a type declared after both; the
// instance's method (binders fd, s) matches the class's (binders _).
func TestEffectfulClassMethodsInAnyDeclarationOrder(t *testing.T) {
	src := `module t::cls where
  class Display (a : Type) where
    display : Int -> a -> () ! {Out}

  instance displayString : Display String where
    display fd s = perform Out.write(fd, s)

  instance displayInt : Display Int where
    display fd n = perform Out.put(Cell.mk n)

  fn show [d : Display a] (x : a) : () ! {Out} = display 1 x

  fn main : () ! {Out} = let u = show "s" in show 42

  effect Out { write : Int -> String -> (); put : Cell -> () }

  structure Cell where
    value : Int
`
	md, err := elaborateAndCheck(src)
	if err != nil {
		t.Fatal(err)
	}
	data, err := Decode(md)
	if err != nil {
		t.Fatal(err)
	}
	m := declNamed(data, "displayString.display")
	if m == nil || !slices.Contains(m.Effect.Labels, "Out.write") || slices.Contains(m.Effect.Labels, "Out") {
		t.Fatalf("method row is not the expanded effect: %v", m)
	}
}

// α-equivalence: bound names do not matter, free names and binding
// structure do.
func TestAlphaEqual(t *testing.T) {
	v := func(n string) *Term { return &Term{Kind: KVar, Name: n} }
	pi := func(x string, ty, body *Term) *Term {
		return &Term{Kind: KPi, Binds: []*Binding{{Name: x, Type: ty}}, Args: []*Term{body}}
	}
	typ := &Term{Kind: KType}
	if !alphaEqual(pi("x", typ, pi("y", v("x"), v("x"))), pi("a", typ, pi("b", v("a"), v("a")))) {
		t.Fatal("renamed binders are not equal")
	}
	if alphaEqual(pi("x", typ, pi("y", v("x"), v("x"))), pi("a", typ, pi("b", v("a"), v("b")))) {
		t.Fatal("different binding structure is equal")
	}
	if alphaEqual(pi("x", typ, v("z")), pi("x", typ, v("w"))) {
		t.Fatal("different free variables are equal")
	}
	// A binder capturing a name free on the other side.
	if alphaEqual(pi("x", typ, v("y")), pi("y", typ, v("y"))) {
		t.Fatal("capture is equal")
	}
	// Rows are part of an arrow's identity.
	a, b := pi("x", con("Int"), con("Int")), pi("x", con("Int"), con("Int"))
	b.Effect = Row{Labels: []string{"Out.write"}}
	if alphaEqual(a, b) {
		t.Fatal("arrows with different rows are equal")
	}
}

// Pattern variables bind by position: (x, _) => x and (_, y) => y are
// different functions, for syntactic and definitional equality.
func TestMatchArmsComparedByBindingPosition(t *testing.T) {
	arm := func(first bool, name string) *Term {
		vp := &Pattern{Kind: PatVar, Name: name}
		wp := &Pattern{Kind: PatWildcard}
		p := &Pattern{Kind: PatTuple, Args: []*Pattern{vp, wp}}
		if !first {
			p.Args = []*Pattern{wp, vp}
		}
		return &Term{Kind: KMatch, Args: []*Term{{Kind: KVar, Name: "p"}},
			Cases: []*Case{{Pattern: p, Body: &Term{Kind: KVar, Name: name}}}}
	}
	if alphaEqual(arm(true, "x"), arm(false, "y")) {
		t.Fatal("arms binding different components are α-equal")
	}
	if !alphaEqual(arm(true, "x"), arm(true, "y")) {
		t.Fatal("renamed arm variables are not α-equal")
	}
	k := (&kenv{}).bind("p", &Term{Kind: KCon, Name: "Prod", Args: []*Term{con("Int"), con("Int")}}, 2)
	if defEqIn(k, arm(true, "x"), arm(false, "y")) {
		t.Fatal("arms binding different components are definitionally equal")
	}
}

// Unification treats Π binders up to renaming, also when later binder
// types depend on earlier ones.
func TestUnifyDependentPiUpToRenaming(t *testing.T) {
	v := func(n string) *Term { return &Term{Kind: KVar, Name: n} }
	vect := func(n, a *Term) *Term { return &Term{Kind: KCon, Name: "Vect", Args: []*Term{n, a}} }
	mk := func(n, x string, meta *Term) *Term {
		return &Term{Kind: KPi, Binds: []*Binding{{Name: n, Type: con("Nat")}, {Name: x, Type: vect(v(n), con("Int"))}},
			Args: []*Term{vect(v(n), meta)}}
	}
	ms := newMetaStore()
	m := ms.fresh(mk("n", "xs", con("Int")).Span)
	if err := ms.unify(mk("n", "xs", con("Int")), mk("k", "ys", m), nil); err != nil {
		t.Fatal(err)
	}
	if sol, _ := ms.zonk(m); !alphaEqual(sol, con("Int")) {
		t.Fatalf("meta solved to %v", sol)
	}
	if err := newMetaStore().unify(mk("n", "xs", con("Int")), mk("k", "ys", con("Bool")), nil); err == nil {
		t.Fatal("different codomains unify")
	}
}

// A mismatch between arrows that differ in where their rows are latent
// prints the difference.
func TestArrowPrintsLatentRows(t *testing.T) {
	inner := &Term{Kind: KPi, Binds: []*Binding{{Name: "s", Type: con("String")}}, Args: []*Term{unitType()},
		Effect: Row{Labels: []string{"Out.write"}}}
	outer := &Term{Kind: KPi, Binds: []*Binding{{Name: "fd", Type: con("Int")}}, Args: []*Term{inner},
		Effect: Row{Labels: []string{"Out.write"}}}
	if s := outer.String(); strings.Count(s, "Out.write") != 2 {
		t.Fatalf("outer row not shown: %s", s)
	}
}

// A parameterless function used by name is kept and called by the
// evidence translation like any other callee.
func TestLowerEffectsKeepsParameterlessFunctions(t *testing.T) {
	out, err := lowerSource(t, `module t::nullary where
  effect Out { write : String -> () }
  fn greeting : String = "hello"
  fn main : () ! {Out} = perform Out.write(greeting)
  handler quiet : Out where
    op write s => resume k ()
  fn run : () = handle quiet with main
`, "run")
	if err != nil {
		t.Fatal(err)
	}
	if declNamed(out, "greeting") == nil {
		t.Fatal("greeting was dropped")
	}
}
