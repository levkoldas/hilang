package core

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
	"hilang/std"
)

// Every library module elaborates and passes the kernel.
func TestStandardLibraryChecks(t *testing.T) {
	for _, path := range std.Modules() {
		if _, _, err := loadStd(path, nil); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
}

// A module that uses nothing from the library elaborates to the same CORE
// bytes with the implicit prelude as without it: the prelude costs nothing
// where it is not used.
func TestUnusedPreludeLeavesModuleUnchanged(t *testing.T) {
	for _, file := range []string{"datatypes.hi", "match.hi", "search.hi", "closures.hi", "sessions.hi", "hi0.hi"} {
		src, err := os.ReadFile(filepath.Join("..", "..", "testdata", file))
		if err != nil {
			t.Fatal(err)
		}
		elab := func(optOut bool) ir.Module {
			f, err := syntax.Parse(src, hash.Bytes(src))
			if err != nil {
				t.Fatal(err)
			}
			if optOut {
				f.Attributes = append(f.Attributes, syntax.Attribute{Name: noPrelude, Args: []syntax.AttrArg{{Name: noPrelude}}})
			}
			m, err := ElaborateParsed(f, nil)
			if err != nil {
				t.Fatalf("%s: %v", file, err)
			}
			return m
		}
		with, without := elab(false), elab(true)
		if with.Hash != without.Hash || !bytes.Equal(with.Data, without.Data) {
			t.Fatalf("%s: the unused prelude changed the module", file)
		}
	}
}

// The prelude's names are usable unqualified; a module keeps only the
// prelude declarations it reaches, and its own names shadow the prelude's.
func TestPreludeOpenAndPruned(t *testing.T) {
	md := checkedModule(t, `module t::p where
  fn total3 : Int = sum (map (fn (x : Int) => x + 1) (Cons 1 (Cons 2 Nil)))
  fn first : Int = withDefault 0 (head (sort (Cons 3 (Cons 1 Nil))))
`)
	names := map[string]bool{}
	for _, d := range md.Decls {
		names[d.Name] = true
	}
	for _, want := range []string{"std::list::sum", "std::list::map", "std::list::List", "std::list::sort", "std::ord::ordInt", "std::option::withDefault"} {
		if !names[want] {
			t.Fatalf("%s not kept: %v", want, names)
		}
	}
	for _, unused := range []string{"std::list::filter", "std::vect::Vect", "std::int::abs", "std::bool::notb"} {
		if names[unused] {
			t.Fatalf("unused %s kept", unused)
		}
	}
	own := checkedModule(t, "module t::q where\n  fn map (x : Int) : Int = x + 1\n  fn main : Int = map 2\n")
	for _, d := range own.Decls {
		if strings.HasPrefix(d.Name, "std::") {
			t.Fatalf("a local map shadowed by %s", d.Name)
		}
	}
}

// An opened, parameterised library structure is named by its short type
// name: `Lens Point Int` is std::lens's Lens (regression: the name was
// reserved as an opaque builtin, so the short name stayed unresolved and
// "expected Lens<Point, Int> but found std::lens::Lens<Point, Int>").
func TestOpenedStructureByShortTypeName(t *testing.T) {
	md := checkedModule(t, `module t::lens where
  @[open] import std::lens

  structure Point where
    x : Int
    y : Int

  total fn getX (p : Point) : Int = p.x

  total fn setX (p : Point) (v : Int) : Point = Point.mk v p.y

  total fn xLens : Lens Point Int = Lens.mk getX setX
`)
	for _, d := range md.Decls {
		if d.Name == "xLens" {
			if head := d.Result.String(); !strings.HasPrefix(head, "std::lens::Lens") {
				t.Fatalf("xLens : %s, want std::lens::Lens Point Int", head)
			}
			return
		}
	}
	t.Fatal("xLens not elaborated")
}

// A user proof cites a law of std::math through simp: the law is resolved
// to its library declaration, kept in the module and replayed by the
// kernel.
func TestSimpUsesLibraryLaw(t *testing.T) {
	md := checkedModule(t, `module t::s where
  @[open] import std::math
  theorem t (y : Int) : power y 0 + power y 1 = 1 + y := by { simp power_zero power_one }
`)
	if declNamed(md, "std::math::power_zero") == nil || declNamed(md, "std::math::power_one") == nil {
		t.Fatal("the cited laws are not kept")
	}
	cited := map[string]bool{}
	var walk func(p *Proof)
	walk = func(p *Proof) {
		if p == nil {
			return
		}
		if p.Kind == PRewrite && p.Tactic == stepLaw {
			cited[p.Formula] = true
		}
		for _, a := range p.Args {
			walk(a)
		}
	}
	walk(declNamed(md, "t").Proof)
	if !cited["std::math::power_zero"] {
		t.Fatalf("simp did not use std::math::power_zero: %v", cited)
	}
}

// std::list::map_fusion is an @[law] over lists: the mid-end rewrites a
// chain of maps into one map of the composed functions, innermost first.
func TestMapFusionLawRewritesCalls(t *testing.T) {
	md := checkedModule(t, `module t::f where
  fn inc (x : Int) : Int = x + 1
  fn dbl (x : Int) : Int = x * 2
  fn go (xs : List Int) : List Int = map inc (map dbl (map inc xs))
`)
	law := declNamed(md, "std::list::map_fusion")
	if law == nil || law.LawLHS == nil {
		t.Fatal("map_fusion is not kept as a law over data")
	}
	var rep MidendReport
	out := midendPass("proof-rewrite", md, &rep)
	if rep.LawsApplied != 2 {
		t.Fatalf("laws applied = %d, want 2", rep.LawsApplied)
	}
	body := declNamed(out, "go").Body.String()
	if strings.Count(body, "std::list::map ") != 1 || strings.Count(body, "std::list::compose") != 2 {
		t.Fatalf("maps not fused: %s", body)
	}
	// The rewritten module still passes the kernel.
	if err := checkModule(out); err != nil {
		t.Fatal(err)
	}
}
