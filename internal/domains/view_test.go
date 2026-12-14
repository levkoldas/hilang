package domains

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func load(t *testing.T, src string) *View {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	return Load(&md)
}

const shapes = `module example::shapes where
  data Shape where
    Dot : Shape
    Box : Int -> Int -> Shape

  structure Pt where
    x : Int
    y : Int

  effect Draw { at : Pt -> Shape -> Int; label : String -> Int }

  total fn width : Int = 2 * 3

  total fn origin : Pt = { x := 1, y := 0 - 2 }

  total fn scale (k : Int) (p : Pt) : Pt = Pt.mk (k * p.x) (k * p.y)

  total fn picture : Int
    = let a = perform at({ x := 3, y := width }, Box (width - 1) 4) in let b = perform at(scale 3 origin, Dot) in let n = 7 in perform label("done")
`

// A structure literal, a constructor application, a named global and a
// call of a total function are read as constructor trees with their
// types and the spans of the terms that build them.
func TestViewReadsConstructorAndStructureArguments(t *testing.T) {
	src := shapes
	v := load(t, src)
	tr := v.Events("Draw")
	if len(tr) != 1 || tr[0].Decl != "picture" || len(tr[0].Events) != 3 {
		t.Fatalf("traces %+v", tr)
	}
	at := tr[0].Events[0]
	if at.Effect != "Draw" || at.Op != "at" || at.Label != "Draw.at" || at.Operation == nil || at.Operation.Name != "at" {
		t.Fatalf("event %+v", at)
	}
	if got := src[at.Span.Lo:at.Span.Hi]; !strings.HasPrefix(got, "perform at(") {
		t.Fatalf("event span covers %q", got)
	}
	pt, shape := at.Values[0], at.Values[1]
	if pt.Kind != VCtor || pt.Name != "Pt.mk" || pt.Type == nil || pt.Type.String() != "Pt" {
		t.Fatalf("structure argument %+v", pt)
	}
	if x, ok := v.Field(pt, "x"); !ok || x.Kind != VInt || x.Int != 3 {
		t.Fatalf("Pt.x = %+v", x)
	}
	if y, ok := v.Field(pt, "y"); !ok || y.Int != 6 || y.Via != "width" {
		t.Fatalf("Pt.y = %+v (via %q)", y, y.Via)
	}
	if got := src[pt.Span.Lo:pt.Span.Hi]; got != "{ x := 3, y := width }" {
		t.Fatalf("structure literal span covers %q", got)
	}
	if shape.String() != "(Box 5 4)" || shape.Type.String() != "Shape" || src[shape.Span.Lo:shape.Span.Hi] != "Box (width - 1) 4" {
		t.Fatalf("constructor argument %s : %s at %q", shape, shape.Type, src[shape.Span.Lo:shape.Span.Hi])
	}
	if c, ok := v.Ctor(shape.Name); !ok || c.Data.Name != "Shape" || c.Index != 1 {
		t.Fatalf("constructor %+v", c)
	}
	scaled := tr[0].Events[1].Values[0]
	if scaled.String() != "(Pt.mk 3 -6)" {
		t.Fatalf("scale 3 origin = %s", scaled)
	}
	if dot := tr[0].Events[1].Values[1]; dot.Kind != VCtor || dot.Name != "Dot" || len(dot.Fields) != 0 {
		t.Fatalf("nullary constructor %+v", dot)
	}
	if l := tr[0].Events[2]; l.Values[0].Kind != VStr || l.Values[0].Str != "done" {
		t.Fatalf("string argument %+v", l)
	}
	if p := v.EffectPath("Draw"); p != "example::shapes::Draw" {
		t.Fatalf("effect path %s", p)
	}
	if len(v.Events("example::shapes::Draw")) != 1 || len(v.Events("State")) != 0 {
		t.Fatal("events are selected by the effect's name or qualified path")
	}
}

// Event results flow through lets, a selection drops references to
// unselected events, and parameterised effects keep their instance.
func TestViewReferencesAndInstances(t *testing.T) {
	v := load(t, `module example::flow where
  effect Src { get : Int -> Int }
  effect Sink { put : Int -> Int -> Int; call : (Int -> Int) -> Int }
  effect Reader (R : Type) { ask : R; tell : R -> Int }

  total fn inc (x : Int) : Int = x + 1

  total fn run : Int
    = let a = perform get(1) in let b = perform put(a, 2) in let c = perform tell(true) in let d = perform call(inc) in perform put(b, 3)
`)
	all := v.Traces[len(v.Traces)-1].Events
	if len(all) != 5 || all[1].Values[0].Kind != VRef || all[1].Values[0].Ref != 0 {
		t.Fatalf("events %+v", all)
	}
	if tell := all[2]; tell.Effect != "Reader" || tell.Label != "Reader<Bool>.tell" || len(tell.Instance) != 1 || tell.Instance[0].Type.String() != "Bool" {
		t.Fatalf("instance %+v", tell)
	}
	if g := all[3].Values[0]; g.Kind != VGlobal || g.Name != "inc" {
		t.Fatalf("global function argument %+v", g)
	}
	sink := v.Select("Sink").Traces[0].Events
	if len(sink) != 3 || sink[0].Values[0].Kind != VTerm || sink[1].Op != "call" ||
		sink[2].Values[0].Kind != VRef || sink[2].Values[0].Ref != 0 {
		t.Fatalf("selected events %+v", sink)
	}
}

// A let-bound constant is an argument's value until a binder shadows it.
func TestViewLetConstantsAndShadowing(t *testing.T) {
	v := load(t, `module example::scopes where
  effect E { put : Int -> Int }

  total fn run (k : Int) : Int
    = let n = 2 + 3 in let a = perform put(n) in check k

  total fn check (k : Int) : Int
    = let n = 7 in match k with
      | 0 => perform put(n)
      | n => perform put(n)
`)
	run, check := v.Traces[0].Events, v.Traces[1].Events
	if len(run) != 1 || run[0].Values[0].Kind != VInt || run[0].Values[0].Int != 5 {
		t.Fatalf("run %+v", run)
	}
	if len(check) != 2 || check[0].Values[0].Int != 7 || check[1].Values[0].Kind != VTerm || !Exclusive(check[0], check[1]) {
		t.Fatalf("check %+v", check)
	}
}

// A constant whose evaluation would trap is not a constant.
func TestViewLeavesTrappingTermsUnevaluated(t *testing.T) {
	v := load(t, `module example::traps where
  effect E { put : Int -> Int }

  total fn huge : Int = 4611686018427387904 * 2

  total fn run : Int
    = let a = perform put(1 / 0) in perform put(huge)
`)
	for _, ev := range v.Traces[0].Events {
		if ev.Values[0].Kind != VTerm {
			t.Fatalf("%s evaluated to %s", ev.Values[0].Term, ev.Values[0])
		}
	}
}
