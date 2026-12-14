package dfg

import (
	"errors"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func module(t *testing.T, src string) *core.ModuleData {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	return &md
}

func build(t *testing.T, md *core.ModuleData, name string) (*Graph, error) {
	t.Helper()
	for i := range md.Decls {
		if md.Decls[i].Name == name {
			return Build(md, &md.Decls[i])
		}
	}
	t.Fatalf("no declaration %s", name)
	return nil, nil
}

const kernels = `module example::kernels where
  effect Log { log : Int -> Int }

  total fn sq (x : Int) : Int = x * x

  total fn poly (x : Int) (y : Int) : Int
    = let p = x * y in if p > 10 then p * p + sq x else p - (x * y) / 2

  total fn dot (a : Array Int) (b : Array Int) : Int
    = array_get a 0 * array_get b 0 + array_get a 1 * array_get b 1

  total fn chatty (x : Int) : Int = perform log(x)

  total fn ctor (x : Int) : Int = match x with
    | 0 => 1
    | _ => x
`

// The graph of a function shares equal pure nodes, keeps calls and
// builtins as nodes, and evaluates with HILANG's checked semantics.
func TestBuildAndEvaluate(t *testing.T) {
	md := module(t, kernels)
	g, err := build(t, md, "poly")
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Params) != 2 || g.Nodes[g.Params[0]].Name != "x" || g.Nodes[g.Params[1]].Name != "y" {
		t.Fatalf("params %+v", g.Params)
	}
	products, calls := 0, 0
	for _, n := range g.Nodes {
		switch {
		case n.Kind == Prim && n.Op == "*" && len(n.Args) == 2 && n.Args[0] == g.Params[0] && n.Args[1] == g.Params[1]:
			products++
		case n.Kind == Call && n.Op == "sq":
			calls++
		}
	}
	if products != 1 || calls != 1 {
		t.Fatalf("x*y nodes %d (want 1: let p and the else arm share it), sq calls %d", products, calls)
	}
	if r := g.Nodes[g.Result]; r.Kind != Select || r.Type == nil || r.Type.String() != "Int" {
		t.Fatalf("result %+v", r)
	}
	if uses := g.Uses()[g.Params[0]]; len(uses) == 0 {
		t.Fatal("x has no users")
	}
	if _, err := g.Eval([]int64{3, 4}); err == nil {
		t.Fatal("a graph with a call evaluated")
	}

	d, err := build(t, md, "dot")
	if err != nil {
		t.Fatal(err)
	}
	gets := 0
	for _, n := range d.Nodes {
		if n.Kind == Builtin && n.Op == "array_get" {
			gets++
		}
	}
	if gets != 4 {
		t.Fatalf("array_get nodes %d", gets)
	}
}

func TestEvalSemantics(t *testing.T) {
	md := module(t, `module example::arith where
  total fn f (x : Int) (y : Int) : Int
    = if x > 0 then (x * y + 7) / y else 0 - x
`)
	g, err := build(t, md, "f")
	if err != nil {
		t.Fatal(err)
	}
	if r, err := g.Eval([]int64{3, 2}); err != nil || r != 6 {
		t.Fatalf("f 3 2 = %d, %v", r, err)
	}
	if r, err := g.Eval([]int64{-4, 0}); err != nil || r != 4 {
		t.Fatalf("f -4 0 = %d, %v (the untaken arm divides by zero)", r, err)
	}
	if _, err := g.Eval([]int64{3, 0}); !errors.Is(err, ErrDivZero) {
		t.Fatalf("f 3 0: %v", err)
	}
	if _, err := g.Eval([]int64{1 << 62, 4}); !errors.Is(err, ErrOverflow) {
		t.Fatalf("f 2^62 4: %v", err)
	}
}

// Effects, matches and partial functions have no graph; the error is a
// diagnostic at the offending source.
func TestBuildRejectsAtSpan(t *testing.T) {
	md := module(t, kernels)
	for _, name := range []string{"chatty", "ctor"} {
		_, err := build(t, md, name)
		var d core.Diagnostic
		if !errors.As(err, &d) || d.Code != Code || d.Span.Hi == 0 {
			t.Fatalf("%s: %v", name, err)
		}
		if name == "ctor" && kernels[d.Span.Lo:d.Span.Lo+5] != "match" {
			t.Fatalf("ctor: span at %q", kernels[d.Span.Lo:d.Span.Hi])
		}
	}
}
