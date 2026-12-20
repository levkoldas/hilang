package core

import (
	"fmt"
	"strings"
	"testing"

	"hilang/internal/hash"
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

// A macro parameter of a type other than Expr is a value: the argument is
// checked against the type and bound once, so a template that uses it
// twice evaluates it once.
func TestTypedMacroParametersAreValues(t *testing.T) {
	md, err := elaborateText(t, `module t::m where
  macro twice (x : Int) = x + x

  total fn f (n : Int) : Int
    = twice (n * 3)
`)
	if err != nil {
		t.Fatal(err)
	}
	body := declNamed(md, "f").Body
	if body.Kind != KLet || !strings.HasPrefix(body.Binds[0].Name, "x%") || body.Args[0].Kind != KCast || body.Args[0].Args[0].Kind != KPrim ||
		strings.Count(body.Args[1].String(), body.Binds[0].Name) != 2 {
		t.Fatalf("twice (n * 3) = %s, want the argument bound once", body)
	}
	if _, err := elaborateText(t, "module t::m where\n  macro twice (x : Int) = x + x\n  total fn f : Int\n    = twice true\n"); err == nil {
		t.Fatal("a Bool argument of an Int macro parameter was accepted")
	}
	if _, err := elaborateText(t, "module t::m where\n  macro twice (x : Int) = quote { unquote x + 1 }\n  total fn f : Int\n    = twice 1\n"); err == nil || !strings.Contains(err.Error(), "of type Expr") {
		t.Fatalf("unquote of a value parameter: %v", err)
	}
}

// An imported macro expands in the importer; its template's references to
// its own module mean that module's declarations even where the importer
// declares the same names.
func TestImportedMacrosExpandHygienically(t *testing.T) {
	lib := map[string]string{"util::mac": `module util::mac where
  total fn helper (x : Int) : Int
    = x + 1

  macro incr (e : Expr) = helper e
`}
	resolve := func(path string) ([]byte, error) {
		if src, ok := lib[path]; ok {
			return []byte(src), nil
		}
		return nil, fmt.Errorf("module %s not found", path)
	}
	for _, src := range []string{
		"module app::m where\n  import util::mac as U\n  total fn helper (x : Int) : Int\n    = x * 100\n  total fn f (n : Int) : Int\n    = U::incr n\n",
		"module app::m where\n  @[open] import util::mac\n  total fn f (n : Int) : Int\n    = incr n\n",
	} {
		m, err := ElaborateModule([]byte(src), hash.Bytes([]byte(src)), resolve)
		if err != nil {
			t.Fatalf("%v\n%s", err, src)
		}
		md, err := CheckAndDecode(m, nil)
		if err != nil {
			t.Fatal(err)
		}
		if body := declNamed(md, "f").Body; !strings.Contains(body.String(), "util::mac::helper") {
			t.Fatalf("incr n = %s, want a call of util::mac::helper", body)
		}
	}
}

// comptime evaluates data and strings: the value is quoted back as the
// constructors and literals it is made of.
func TestComptimeFoldsDataAndStrings(t *testing.T) {
	md, err := elaborateText(t, `module t::c where
  data List (a : Type) where
    Nil : List a
    Cons : a -> List a -> List a

  total fn upto (n : Int) : List Int
    decreases n
    = if n ≤ 0 then Nil else Cons n (upto (n - 1))

  total fn mapL (f : Int -> Int) (xs : List Int) : List Int
    = match xs with
      | Nil => Nil
      | Cons y ys => Cons (f y) (mapL f ys)

  total fn squares : List Int
    = comptime { mapL (fn (x : Int) => x * x) (upto 3) }

  total fn greeting : String
    = comptime { string_concat "hi, " (string_slice "world!" 0 5) }

  total fn headOr (p : List Int ** Bool) : Int
    = match p with
      | (Cons h t, b) => if b then h else 0
      | (Nil, b) => 0

  total fn pair : Int
    = comptime { headOr (Cons 4 Nil, true) }
`)
	if err != nil {
		t.Fatal(err)
	}
	if got := declNamed(md, "squares").Body.String(); strings.Contains(got, "mapL") || strings.Count(got, "Cons") != 3 || !strings.Contains(got, "9") {
		t.Fatalf("squares = %s", got)
	}
	if b := declNamed(md, "greeting").Body; b.Kind != KLit || b.Text != "hi, world" {
		t.Fatalf("greeting = %s", b)
	}
	if b := declNamed(md, "pair").Body; b.Kind != KLit || b.Text != "4" {
		t.Fatalf("pair = %s", b)
	}
	if _, err := elaborateText(t, "module t::c where\n  total fn f : Int -> Int\n    = comptime { fn (x : Int) => x }\n"); err == nil || !strings.Contains(err.Error(), "not a function") {
		t.Fatalf("a comptime function result: %v", err)
	}
	if _, err := elaborateText(t, "module t::c where\n  total fn f : Int\n    = comptime { string_byte \"ab\" 2 }\n"); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("comptime string_byte out of range: %v", err)
	}
}
