package core

import (
	"strings"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/hash"
)

func sealOf(t *testing.T, src string) hash.Hash {
	t.Helper()
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	h, err := Seal(m)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func TestSealIgnoresBodiesButNotSignatures(t *testing.T) {
	base := sealOf(t, "module t::s where\n  total fn f (n : Int) : Int\n    = n + 1\n")
	if sealOf(t, "module t::s where\n  total fn f (n : Int) : Int\n    = n + 2\n") != base {
		t.Fatal("a body change altered the interface seal")
	}
	if sealOf(t, "module t::s where\n  total fn f (n : Int) (m : Int) : Int\n    = n + 1\n") == base {
		t.Fatal("a signature change kept the interface seal")
	}
}

func TestInterfaceSealPreservesProofOrderOnWire(t *testing.T) {
	c := &Certificate{Version: 1, Solver: "test", Proof: []byte{42}}
	d := Decl{
		Kind: "theorem", Name: "identity", Attributes: []string{"proof"},
		Proof: &Proof{Kind: PSMT, Goal: "outer", Args: []*Proof{nil, {Kind: PSMT, Goal: "inner", Cert: c}}},
	}
	want := hash.Bytes(cbor.Encode([]any{map[string]any{
		"kind": "theorem", "name": "identity", "grade": d.Grade.String(), "effect": d.Effect.String(),
		"params": []any{}, "result": "", "members": []any{}, "contracts": []any{},
		"modifiers": []string{}, "attributes": []string{"proof"},
		"proof": []any{
			[]any{PSMT.String(), "outer", hash.Hash{}},
			[]any{PSMT.String(), "inner", c.Hash()},
		},
	}}))
	if got := (ModuleData{Decls: []Decl{d}}).InterfaceSeal(); got != want {
		t.Fatalf("interface seal = %s, want %s", got, want)
	}
}

func TestLawsMustBeUsableRewrites(t *testing.T) {
	for src, want := range map[string]string{
		"module t::l where\n  @[law] theorem bad (x : Int) : x = x + 0 := by { omega }\n":                "not a usable rewrite",
		"module t::l where\n  @[law] theorem ok (x : Int) (y : Int) : (x + y) - y = x := by { omega }\n": "",
	} {
		err := checkSource(src)
		if want == "" {
			continue
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%q: expected %q, got %v", src, want, err)
		}
	}
	if err := checkSource("module t::l where\n  @[law] theorem ok (x : Int) (y : Int) : (x + y) - y = x := by { omega }\n"); err != nil {
		t.Fatal(err)
	}
}
