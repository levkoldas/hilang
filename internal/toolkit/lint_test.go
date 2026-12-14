package toolkit

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

func lintSource(t *testing.T, text string) map[string]lintFinding {
	t.Helper()
	src := Source{Path: "l.hi", Data: []byte(text), Hash: hash.Bytes([]byte(text))}
	found, err := Lint(src, nil)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]lintFinding{}
	for _, f := range found {
		out[f.Rule] = f
	}
	return out
}

func TestLintsCarryFixes(t *testing.T) {
	got := lintSource(t, `module t::l where
  fn inc (x : Int) (y : Int) : Int
    = let z = x + 1 in let x = z in x
  total fn nat (n : {v : Nat | v ≥ 0}) : Nat
    = n
  total fn pure_add (x : Int) : Int ! {io}
    = x + 1
`)
	for _, rule := range []string{"unused-binding", "shadowing", "redundant-refinement", "missing-total", "wide-effect-row"} {
		f, ok := got[rule]
		if !ok {
			t.Fatalf("no %s finding in %v", rule, got)
		}
		if len(f.Edits) == 0 {
			t.Fatalf("%s has no fix-it", rule)
		}
	}
	if f := got["unused-binding"]; !strings.Contains(f.Message, "y") || f.Edits[0].Text != "_y" {
		t.Fatalf("unused-binding: %+v", f)
	}
	if f := got["shadowing"]; len(f.Edits) < 2 {
		t.Fatalf("shadowing rename misses the uses: %+v", f)
	}
	if f := got["wide-effect-row"]; f.Edits[0].Text != "{}" {
		t.Fatalf("wide-effect-row: %+v", f)
	}
	if f := got["missing-total"]; f.Edits[0].Text != "total " {
		t.Fatalf("missing-total: %+v", f)
	}
}

func TestApplyEditsSkipsOverlaps(t *testing.T) {
	out, n := applyEdits([]byte("abcdef"), []Edit{
		{Span: Span{Lo: 1, Hi: 3}, Text: "X"},
		{Span: Span{Lo: 2, Hi: 4}, Text: "Y"},
		{Span: Span{Lo: 5, Hi: 6}, Text: "Z"},
	})
	if string(out) != "aXdeZ" || n != 2 {
		t.Fatalf("%q %d", out, n)
	}
}
