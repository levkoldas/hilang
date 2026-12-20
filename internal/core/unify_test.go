package core

import (
	"strings"
	"testing"
)

func TestImplicitArgumentsAreInferred(t *testing.T) {
	md, err := elaborateText(t, `module t::u where
  total fn first {A : Type} {B : Type} (a : A) (b : B) : A
    = a

  total fn main : Int
    = first 5 true
`)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Name == "main" && d.Body.String() != "(first Int Bool 5 true)" {
			t.Fatalf("implicit arguments not inserted: %s", d.Body)
		}
	}
	if _, err := elaborateText(t, "module t::u where\n  total fn pick {A : Type} (n : Int) : Int\n    = n\n  total fn main : Int\n    = pick 3\n"); err == nil || !strings.Contains(err.Error(), "cannot infer the implicit argument") {
		t.Fatalf("unconstrained implicit accepted: %v", err)
	}
}

func TestPatternUnification(t *testing.T) {
	x := &Term{Kind: KVar, Name: "x"}
	one := &Term{Kind: KLit, Name: "int", Text: "1", Value: 1}
	plus := func(a, b *Term) *Term { return &Term{Kind: KPrim, Name: "+", Args: []*Term{a, b}} }
	m := newMetaStore()
	meta := m.fresh(x.Span)
	// ?1 x =?= x + 1 under the binder x: ?1 := λx. x + 1.
	if err := m.unify(&Term{Kind: KApp, Args: []*Term{meta, x}}, plus(x, one), map[string]bool{"x": true}); err != nil {
		t.Fatal(err)
	}
	three := &Term{Kind: KLit, Name: "int", Text: "3", Value: 3}
	got, pending := m.zonk(&Term{Kind: KApp, Args: []*Term{meta, three}})
	if pending || got.String() != plus(three, one).String() {
		t.Fatalf("?1 3 = %s (unresolved=%t)", got, pending)
	}
	// Occurs check.
	m2 := newMetaStore()
	a := m2.fresh(x.Span)
	if err := m2.unify(a, &Term{Kind: KCon, Name: "List", Args: []*Term{a}}, nil); err == nil {
		t.Fatal("solved ?a = List ?a")
	}
	// A bound variable outside the spine may not escape.
	m3 := newMetaStore()
	b := m3.fresh(x.Span)
	if err := m3.unify(b, x, map[string]bool{"x": true}); err == nil {
		t.Fatal("bound variable escaped into a solution")
	}
	// Proof irrelevance.
	if err := newMetaStore().unify(&Term{Kind: KProof, Name: "p"}, &Term{Kind: KProof, Name: "q"}, nil); err != nil {
		t.Fatalf("distinct proofs did not unify: %v", err)
	}
}

func TestZonkReportsMetavariablesInTheResult(t *testing.T) {
	base := con("Int")
	m := newMetaStore()
	arg := m.fresh(base.Span)
	binder := &Binding{Name: "x", Type: arg}
	lam := &Term{Kind: KLam, Binds: []*Binding{binder}, Args: []*Term{base}}
	app := &Term{Kind: KApp, Args: []*Term{lam, arg}}
	if got, pending := m.zonk(app); pending || got.Kind != KCon || got.Name != "Int" {
		t.Fatalf("discarding the argument gave %s (unresolved=%t)", got, pending)
	}
	// An unresolved binder type does matter when the lambda survives.
	if _, pending := m.zonk(lam); !pending {
		t.Fatal("missed an unresolved binder type")
	}
	if err := m.unify(arg, base, nil); err != nil {
		t.Fatal(err)
	}
	got, pending := m.zonk(lam)
	if pending || got.Binds[0].Type.Name != "Int" || binder.Type.Name != arg.Name {
		t.Fatalf("solving the binder type gave %s (unresolved=%t), original type %s", got, pending, binder.Type)
	}
}

func TestDefEqRetainsLexicalCapture(t *testing.T) {
	let := func(name string, value, body *Term) *Term {
		return &Term{Kind: KLet, Binds: []*Binding{{Name: name}}, Args: []*Term{value, body}}
	}
	closure := &Term{Kind: KLam, Binds: []*Binding{{Name: "arg"}}, Args: []*Term{{Kind: KVar, Name: "x"}}}
	call := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "f"}, con("Unit")}}
	term := let("x", con("Int"), let("f", closure, let("x", con("Nat"), call)))
	if !defEqIn(nil, term, con("Int")) || defEqIn(nil, term, con("Nat")) {
		t.Fatal("normalization used the caller's binding instead of the captured binding")
	}
}

func TestDefEqComparesDependentBinderPositions(t *testing.T) {
	pair := func(outer, inner string, swap bool) *Term {
		x := &Term{Kind: KVar, Name: outer}
		y := &Term{Kind: KVar, Name: inner}
		if swap {
			x, y = y, x
		}
		body := &Term{Kind: KProd, Args: []*Term{x, y}}
		result := &Term{Kind: KPi, Binds: []*Binding{{Name: inner, Type: con("Int")}}, Args: []*Term{body}}
		return &Term{Kind: KPi, Binds: []*Binding{{Name: outer, Type: con("Int")}}, Args: []*Term{result}}
	}
	a := pair("x", "y", false)
	if !defEqIn(nil, a, pair("a", "b", false)) || defEqIn(nil, a, pair("a", "b", true)) {
		t.Fatal("normalization confused binder names with binder positions")
	}
}

func TestFreeNamesRespectNestedPatternAndLetScopes(t *testing.T) {
	variable := func(name string) *Term { return &Term{Kind: KVar, Name: name} }
	x := variable("x")
	y := variable("y")
	inner := &Term{Kind: KMatch, Args: []*Term{variable("scrutinee")}, Cases: []*Case{{
		Pattern: &Pattern{Kind: PatVar, Name: "x"},
		Body:    &Term{Kind: KRefine, Formula: &Formula{Left: &LinExpr{Coeff: map[string]int64{"x": 1, "y": 1}}}},
	}}}
	// Popping the match's x must leave the enclosing x bound.
	outer := &Term{Kind: KLam, Binds: []*Binding{{Name: "x", Type: variable("domain")}}, Args: []*Term{inner, x}}
	let := &Term{Kind: KLet, Binds: []*Binding{{Name: "y"}}, Args: []*Term{y, outer}}
	got := map[string]bool{}
	freeNames(let, got)
	if got["x"] || !got["y"] || !got["scrutinee"] || !got["domain"] || len(got) != 3 {
		t.Fatalf("free names: %v; want y, scrutinee, and domain", got)
	}
}

func TestSubstitutionInstantiatesRefinementsOutsidePatternScope(t *testing.T) {
	x := &Term{Kind: KVar, Name: "x"}
	refine := &Term{Kind: KRefine, Formula: &Formula{
		Left:  &LinExpr{Const: 10, Coeff: map[string]int64{"x": 2}, Terms: []*Term{x}},
		Right: &LinExpr{Const: 1, Coeff: map[string]int64{"x": -3}},
	}}
	match := &Term{Kind: KMatch, Args: []*Term{x}, Cases: []*Case{
		{Pattern: &Pattern{Kind: PatVar, Name: "x"}, Body: refine},
		{Pattern: &Pattern{Kind: PatVar, Name: "other"}, Body: refine},
	}}
	out := substTerm(match, "x", &Term{Kind: KLit, Text: "-4"})
	bound, free := out.Cases[0].Body.Formula, out.Cases[1].Body.Formula
	if bound.Left.Const != 10 || bound.Left.Coeff["x"] != 2 || bound.Right.Coeff["x"] != -3 {
		t.Fatal("substituted a refinement underneath a pattern binding x")
	}
	if free.Left.Const != 2 || len(free.Left.Coeff) != 0 || free.Left.Terms[0].Text != "-4" ||
		free.Right.Const != 13 || len(free.Right.Coeff) != 0 {
		t.Fatalf("incorrect refinement substitution: left=%+v, right=%+v", free.Left, free.Right)
	}
}

// A literal substituted into a refinement takes the value a definition
// evaluates it to: true is 1, not the 0 an integer scan of its text gave
// (which made b = 1 false at b := true).
func TestSubstitutionGivesLiteralsTheirLogicalValue(t *testing.T) {
	refine := &Term{Kind: KRefine, Formula: atomF(linAtom("b"), CompEq, linConstant(1))}
	for _, tc := range []struct {
		lit  *Term
		want int64
	}{
		{&Term{Kind: KLit, Name: "bool", Text: "true"}, 1},
		{&Term{Kind: KLit, Name: "bool", Text: "false"}, 0},
		{&Term{Kind: KLit, Name: "char", Text: "'a'", Value: 'a'}, 'a'},
		{&Term{Kind: KLit, Name: "float", Text: "1.5"}, 0x3FF8000000000000}, // its bits
	} {
		f := substTerm(refine, "b", tc.lit).Formula
		if !sameValue(f.Left, linConstant(tc.want)) {
			t.Fatalf("%s substituted as %s, want %d", tc.lit.Text, f.Left, tc.want)
		}
	}
}
