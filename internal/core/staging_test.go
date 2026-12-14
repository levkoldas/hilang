package core

import (
	"strings"
	"testing"
)

func TestMacrosExpandHygienically(t *testing.T) {
	md, err := elaborateText(t, `module t::m where
  macro twice (e : Expr) = let tmp = e in tmp + tmp

  total fn f (tmp : Int) : Int
    = twice (tmp + 1)
`)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Kind == "macro" {
			t.Fatal("macro declaration survived expansion")
		}
		if d.Name == "f" && !strings.Contains(d.Body.String(), "tmp%") {
			t.Fatalf("template binder was not renamed: %s", d.Body)
		}
	}
	_, err = elaborateText(t, `module t::m where
  macro addk (e : Expr) = e + k

  total fn f (k : Int) : Int
    = addk 1
`)
	if err == nil || !strings.Contains(err.Error(), "would be captured") {
		t.Fatalf("expected capture rejection, got %v", err)
	}
	if _, err = elaborateText(t, "module t::m where\n  macro loop (e : Expr) = loop e\n  total fn f (n : Int) : Int\n    = loop n\n"); err == nil || !strings.Contains(err.Error(), "recursive macro") {
		t.Fatalf("expected recursion rejection, got %v", err)
	}
	if _, err = elaborateText(t, "module t::m where\n  macro sq (e : Expr) = quote { unquote e * unquote e }\n  total fn f (n : Int) : Int\n    = sq n\n"); err != nil {
		t.Fatalf("quote/unquote template: %v", err)
	}
}

func TestComptimeFoldsToLiterals(t *testing.T) {
	md, err := elaborateText(t, `module t::c where
  total fn fact (n : Int) : Int
    = if n ≤ 1 then 1 else n * fact (n - 1)

  total fn table : Int
    = comptime { fact 10 }
`)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Name == "table" && (d.Body.Kind != KLit || d.Body.Text != "3628800") {
			t.Fatalf("comptime did not fold: %s", d.Body)
		}
	}
	if _, err := elaborateText(t, "module t::c where\n  effect E { tick2 : Int -> Int }\n  total fn f : Int\n    = comptime { perform tick2(1) }\n"); err == nil || !strings.Contains(err.Error(), "pure") {
		t.Fatalf("comptime effect accepted: %v", err)
	}
}
