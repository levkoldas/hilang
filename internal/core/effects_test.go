package core

import (
	"strings"
	"testing"
)

func TestEffectRowsAreEnforced(t *testing.T) {
	const head = "module t::e where\n  effect Console { say : Int -> Int }\n  effect Other { ping : Int -> Int }\n  handler mute : Console where\n    op say x => 0\n\n"
	loud := "  total fn loud (n : Int) : Int ! {Console}\n    = perform say(n)\n\n"
	for body, want := range map[string]string{
		// Calling an effectful function from a pure one.
		loud + "  total fn quiet (n : Int) : Int ! {}\n    = loud n\n": "not included",
		// The wrong effect.
		loud + "  total fn other (n : Int) : Int ! {Other}\n    = loud n\n": "not included",
		// A let-bound perform still counts.
		"  total fn f (n : Int) : Int ! {}\n    = let a = perform say(n) in a\n": "not included",
		// A handler discharges the effect.
		loud + "  total fn handled (n : Int) : Int ! {}\n    = handle mute with loud n\n": "",
		// Effect polymorphism: twice's row is its argument's row, so
		// passing loud makes the call perform Console.
		"  total fn twice (f : Int -> Int ! {| r}) (n : Int) : Int ! {| r}\n    = f (f n)\n" + loud + "  total fn useit (n : Int) : Int ! {}\n    = twice loud n\n": "not included",
		// Effect polymorphism: twice's row is its argument's row.
		"  total fn twice (f : Int -> Int ! {| r}) (n : Int) : Int ! {| r}\n    = f (f n)\n" + loud + "  total fn useit (n : Int) : Int ! {Console}\n    = twice loud n\n": "",
	} {
		err := checkSource(head + body)
		if want == "" && err != nil {
			t.Fatalf("%s\nrejected: %v", body, err)
		}
		if want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Fatalf("%s\nexpected %q, got %v", body, want, err)
		}
	}
}

func TestParseAffineTermsComposeNestedSigns(t *testing.T) {
	e, err := parseLinText("1 - (2*x - (3 + x)) + (y*2) - y")
	if err != nil {
		t.Fatal(err)
	}
	if e.Const != 4 || len(e.Coeff) != 2 || e.Coeff["x"] != -1 || e.Coeff["y"] != 1 {
		t.Fatalf("got %v, want 4 - x + y", e)
	}
}

func TestTerminationNeedsAWellFoundedMeasure(t *testing.T) {
	const list = "  data L where\n    Nil : L\n    Cons : Int -> L -> L\n"
	for body, ok := range map[string]bool{
		"  total fn f (n : Int) : Int\n    = f (n - 1)\n":                                                               false, // descends forever below zero
		"  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else f (n + 1)\n":                                          false,
		"  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else f (n - 1)\n":                                          true,
		list + "  total fn len (xs : L) : Int\n    = match xs with\n      | Nil => 0\n      | Cons h t => 1 + len t\n":  true,
		list + "  total fn len (xs : L) : Int\n    = match xs with\n      | Nil => 0\n      | Cons h t => 1 + len xs\n": false,
		"  partial fn f (n : Int) : Int\n    = f n\n":                                                                   true,
	} {
		err := checkSource("module t::term where\n" + body)
		if ok != (err == nil) {
			t.Fatalf("%s\naccepted=%v, error %v", body, err == nil, err)
		}
	}
}
