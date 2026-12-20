package core

import (
	"slices"
	"strings"
	"testing"

	"hilang/internal/ir"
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

// A function that declares no row has the row its body infers whatever
// the order of declarations: a caller defined before its callee, mutually
// recursive functions defined in any order, and a row reached only
// through the other member of a cycle.
func TestInferredEffectRowsIgnoreDeclarationOrder(t *testing.T) {
	const head = "module t::order where\n  effect Console { say : Int -> Int }\n"
	for _, c := range []struct {
		name, body string
		rows       map[string][]string
	}{
		{"caller first",
			"  fn f (n : Int) : Array Int = g n\n  fn g (n : Int) : Array Int = array_new n 0\n",
			map[string][]string{"f": {"alloc"}, "g": {"alloc"}}},
		{"chain backwards",
			"  fn a (n : Int) : Int = b n\n  fn b (n : Int) : Int = c n\n  fn c (n : Int) : Int = perform say(n)\n",
			map[string][]string{"a": {"Console.say"}, "b": {"Console.say"}, "c": {"Console.say"}}},
		{"mutual recursion",
			"  partial fn even (n : Int) : Int = if n ≤ 0 then 1 else odd (n - 1)\n" +
				"  partial fn odd (n : Int) : Int = if n ≤ 0 then perform say(0) else even (n - 1)\n" +
				"  fn inc (n : Int) : Int = n + 1\n",
			map[string][]string{"even": {"Console.say"}, "odd": {"Console.say"}, "inc": nil}},
		{"cycle of three",
			"  partial fn p (n : Int) : Int = if n ≤ 0 then 0 else q (n - 1)\n" +
				"  partial fn q (n : Int) : Int = if n ≤ 0 then array_len (array_new 1 0) else r (n - 1)\n" +
				"  partial fn r (n : Int) : Int = if n ≤ 0 then perform say(n) else p (n - 1)\n" +
				"  fn top (n : Int) : Int = p n\n",
			map[string][]string{"p": {"Console.say", "alloc"}, "q": {"Console.say", "alloc"}, "r": {"Console.say", "alloc"}, "top": {"Console.say", "alloc"}}},
		{"declared row checked against a later callee",
			"  fn f (n : Int) : Int ! {} = g n\n  fn g (n : Int) : Int = perform say(n)\n", nil},
	} {
		md, err := elaborateAndCheck(head + c.body)
		if c.rows == nil {
			if err == nil || !strings.Contains(err.Error(), "not included") {
				t.Fatalf("%s: expected the declared row to be enforced, got %v", c.name, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		data, err := Decode(md)
		if err != nil {
			t.Fatal(err)
		}
		for name, want := range c.rows {
			d := declNamed(data, name)
			if d == nil {
				t.Fatalf("%s: no declaration %s", c.name, name)
			}
			got := slices.Clone(d.Effect.Labels)
			slices.Sort(got)
			if !slices.Equal(got, want) || d.Effect.Tail != "" {
				t.Fatalf("%s: %s has row %v, want %v", c.name, name, d.Effect, want)
			}
		}
	}
}

// Subeffecting on arrows (SUBSUME): a function with a smaller latent row
// stands where one with a larger row is expected, never the other way,
// with domains contravariant and codomains covariant at every nesting.
func TestSubsumeArrowRows(t *testing.T) {
	const head = "module t::sub where\n  effect Console { say : Int -> Int }\n" +
		"  fn loud (n : Int) : Int ! {Console} = perform say(n)\n" +
		"  fn inc (n : Int) : Int = n + 1\n"
	for _, c := range []struct{ name, body, want string }{
		{"pure where effectful expected",
			"  fn run (f : Int -> Int ! {Console}) (n : Int) : Int ! {Console} = f n\n  fn use (n : Int) : Int ! {Console} = run inc n\n", ""},
		{"effectful where pure expected",
			"  fn runp (f : Int -> Int) (n : Int) : Int = f n\n  fn use (n : Int) : Int ! {Console} = runp loud n\n", "expected"},
		{"calling the larger row performs it",
			"  fn run (f : Int -> Int ! {Console}) (n : Int) : Int ! {Console} = f n\n  fn use (n : Int) : Int ! {} = run inc n\n", "not included"},
		{"contravariant domain: a taker of effectful functions where a taker of pure ones is expected",
			"  fn feed (h : (Int -> Int) -> Int) : Int = h inc\n  fn taker (f : Int -> Int ! {Console}) : Int = 0\n  fn use : Int = feed taker\n", ""},
		{"contravariant domain: a taker of pure functions where a taker of effectful ones is expected",
			"  fn feed (h : (Int -> Int ! {Console}) -> Int) : Int = h loud\n  fn taker (f : Int -> Int) : Int = 0\n  fn use : Int = feed taker\n", "expected"},
		{"covariant codomain: a pure function returned where an effectful one is expected",
			"  fn mk (u : Int) : Int -> Int = inc\n  fn call (m : Int -> (Int -> Int ! {Console})) : Int ! {Console} = m 0 1\n  fn use : Int ! {Console} = call mk\n", ""},
		{"covariant codomain: an effectful function returned where a pure one is expected",
			"  fn mk (u : Int) : Int -> Int ! {Console} = loud\n  fn call (m : Int -> (Int -> Int)) : Int = m 0 1\n  fn use : Int = call mk\n", "expected"},
		{"row polymorphism still solves from the argument",
			"  fn twice (f : Int -> Int ! {Console | r}) (n : Int) : Int ! {Console | r} = f (f n)\n  fn use (n : Int) : Int ! {Console} = twice inc n\n", ""},
	} {
		err := checkSource(head + c.body)
		if c.want == "" && err != nil {
			t.Errorf("%s: rejected: %v", c.name, err)
		}
		if c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: expected %q, got %v", c.name, c.want, err)
		}
	}
}

// spawn's function row is a bounded row variable: what the thread runs
// is spawn's effect too, and only alloc, ffi, io, par, shared and native Io run on a
// spawned thread.
func TestSpawnRowIsBounded(t *testing.T) {
	const head = "module t::sp where\n  effect Console { say : Int -> Int }\n" +
		"  @[extern(\"c\", \"c_bump\")]\n  fn bump (x : Int) : Int ! {ffi}\n" +
		"  fn work (x : Int) : Int ! {ffi} = bump x\n" +
		"  fn loud (n : Int) : Int ! {Console} = perform say(n)\n" +
		"  fn inc (n : Int) : Int = n + 1\n"
	for _, c := range []struct{ name, body, want string }{
		{"pure", "  fn use : Int ! {par} = join (spawn inc 1)\n", ""},
		{"ffi", "  fn use : Int ! {ffi, par} = join (spawn work 1)\n", ""},
		{"the thread's ffi is spawn's", "  fn use : Int ! {par} = join (spawn work 1)\n", "not included"},
		{"a handled effect", "  fn use : Int ! {Console, par} = join (spawn loud 1)\n", "spawned thread"},
		{"a caller's row variable", "  fn sp (f : Int -> Int ! {| r}) : Task ! {par | r} = spawn f 1\n", "row variable"},
		{"a closed bound through subsumption", "  fn sp (f : Int -> Int ! {ffi}) : Task ! {ffi, par} = spawn f 1\n  fn use : Task ! {ffi, par} = sp inc\n", ""},
		{"standard output", "  fn out (n : Int) : Int ! {io} = let u = print_int n in n\n  fn use : Int ! {io, par} = join (spawn out 1)\n", ""},
		{"an effect named Io that is not native", "  effect Io { put : Int -> Int }\n  fn p (n : Int) : Int ! {Io} = perform put(n)\n  fn use : Int ! {Io, par} = join (spawn p 1)\n", "spawned thread"},
	} {
		err := checkSource(head + c.body)
		if c.want == "" && err != nil {
			t.Errorf("%s: rejected: %v", c.name, err)
		}
		if c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: expected %q, got %v", c.name, c.want, err)
		}
	}
}

// The kernel enforces spawn's bound on CORE it is handed, whatever the
// elaborator did.
func TestSpawnRowBoundInKernel(t *testing.T) {
	i := con("Int")
	var k *kenv
	k = k.bind("loud", builtinPi([]*Term{i}, i, Row{Labels: []string{"Console.say"}}), ir.Unrestricted)
	k = k.bind("work", builtinPi([]*Term{i}, i, Row{Labels: []string{"ffi"}}), ir.Unrestricted)
	app := func(f string) *Term {
		return &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "spawn"}, {Kind: KVar, Name: f}, {Kind: KLit, Name: "int", Text: "1"}}}
	}
	if _, err := infer(k, app("loud")); err == nil || !strings.Contains(err.Error(), "spawned thread") {
		t.Fatalf("spawn of a Console function: %v", err)
	}
	ty, err := infer(k, app("work"))
	if err != nil {
		t.Fatal(err)
	}
	if !ty.Effect.Contains("ffi") || !ty.Effect.Contains("par") || ty.Effect.Tail != "" {
		t.Fatalf("spawn of an ffi function performs %s, want {ffi, par}", ty.Effect)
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
