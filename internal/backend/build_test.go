package backend

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

func TestBuilderPreservesBlockLabelsAcrossOverlappingBases(t *testing.T) {
	b := newBuilder("test", nil, Facts{})
	for _, tc := range []struct{ base, want string }{
		{"is_T1", "is_T1"},
		{"is_T", "is_T"},
		{"is_T", "is_T2"},
		{"is_T3", "is_T3"},
		{"is_T", "is_T4"},
		{"is_T1", "is_T11"},
	} {
		if got := b.addBlock(tc.base); got != tc.want {
			t.Fatalf("block for %q = %q, want %q", tc.base, got, tc.want)
		}
	}
}

func TestBuilderRestoresBindingsAfterNestedMatches(t *testing.T) {
	add := func(a, b *core.Term) *core.Term { return hPrim("+", a, b) }
	arg := hVar("arg")
	inner := &core.Term{Kind: core.KMatch, Args: []*core.Term{add(arg, hLit(10))}, Cases: []*core.Case{
		{Pattern: &core.Pattern{Kind: core.PatVar, Name: "arg"}, Body: arg},
	}}
	local := &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: "arg", Mult: ir.Unrestricted}}, Args: []*core.Term{hLit(5), arg}}
	branch := &core.Term{Kind: core.KIf, Args: []*core.Term{hPrim("≡", arg, hLit(2)), add(inner, arg), add(local, arg)}}
	outer := &core.Term{Kind: core.KMatch, Args: []*core.Term{add(arg, hLit(1))}, Cases: []*core.Case{
		{Pattern: &core.Pattern{Kind: core.PatLiteral, Lit: "1"}, Body: arg},
		{Pattern: &core.Pattern{Kind: core.PatVar, Name: "arg"}, Body: branch},
	}}
	m, err := Build(hModule(add(outer, arg)), X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	for arg, want := range []uint64{0, 15, 10} {
		if got, err := interpret(t, m, uint64(arg)); err != nil || got != want {
			t.Fatalf("arg=%d: got %d, %v; want %d", arg, got, err, want)
		}
	}
}

func TestBuilderConstantFoldingRestoresShadowedValues(t *testing.T) {
	let := func(v, body *core.Term) *core.Term {
		return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: "x", Mult: ir.Unrestricted}}, Args: []*core.Term{v, body}}
	}
	x := hVar("x")
	m, err := Build(hModule(let(hLit(10), hPrim("+", let(hLit(5), x), x))), X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := interpret(t, m, 0); err != nil || got != 15 {
		t.Fatalf("constant let result: got %d, %v; want 15", got, err)
	}
}

// A parameterless function used as a value is called: its CORE is an
// application to no arguments, `(g)`, whatever the fields of the
// structure it returns.
func TestBuilderCallsParameterlessFunctions(t *testing.T) {
	for _, tc := range []struct {
		src  string
		want uint64
	}{
		{"module m where\n  structure R where\n    a : String\n    b : Int\n  total fn g : R = { a := \"x\", b := 4 }\n  total fn main : Int = g.b\n", 4},
		{"module m where\n  data L where\n    Nil : L\n    Cons : Int -> L -> L\n  total fn len (xs : L) : Int\n    = match xs with\n      | Nil => 0\n      | Cons h t => 1 + len t\n" +
			"  structure R where\n    a : String\n    b : L\n  total fn g : R = { a := \"x\", b := Cons 1 (Cons 2 (Cons 3 Nil)) }\n  total fn main : Int = len g.b\n", 3},
		{"module m where\n  fn three : Nat = 3\n  fn main : Int = three + 1\n", 4},
	} {
		m, err := core.Elaborate([]byte(tc.src), hash.Bytes([]byte(tc.src)))
		if err != nil {
			t.Fatal(err)
		}
		md, err := core.Decode(m)
		if err != nil {
			t.Fatal(err)
		}
		if md, _, err = core.Midend(md); err != nil {
			t.Fatal(err)
		}
		mod, err := Build(md, X86_64, 0, nil)
		if err != nil {
			t.Fatalf("%s: %v", tc.src, err)
		}
		got, err := runResult(newInterpreter(mod, nil))
		if err != nil || got.value != tc.want {
			t.Fatalf("%s: %+v (%v), want %d", tc.src, got, err, tc.want)
		}
	}
}
