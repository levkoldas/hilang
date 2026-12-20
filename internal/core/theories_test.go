package core

import (
	"strings"
	"testing"
)

// A string literal's atom spells its bytes; only the canonical spelling
// is a literal, so distinct literal atoms are distinct strings.
func TestStringAtomRoundTrip(t *testing.T) {
	for _, s := range []string{"", "abc", "a b", "_", "$s'", "héllo", "\x00\xff", "a,b)(c"} {
		key := stringAtom(s)
		got, ok := stringAtomValue(key)
		if !ok || got != s {
			t.Fatalf("%q: atom %s reads back as %q, %v", s, key, got, ok)
		}
		f, err := decodeFormula(key + " = " + key)
		if err != nil || !trivial(f) {
			t.Fatalf("%q: atom %s does not parse as one atom: %v", s, key, err)
		}
	}
	for _, key := range []string{"$s'_61", "$s'_4", "$s'_zz", "$s'a b", "s'a"} {
		if _, ok := stringAtomValue(key); ok {
			t.Fatalf("%s is read as a literal", key)
		}
	}
}

func TestBuiltinTheoryLawsProved(t *testing.T) {
	for _, src := range []string{
		// String literals in statements; literals evaluate.
		"module t::a where\n  theorem l : string_len \"héllo\" = 6 := by { simp }\n",
		"module t::a where\n  theorem l : string_concat \"ab\" \"cd\" = \"abcd\" := by { simp }\n",
		"module t::a where\n  theorem l : string_byte \"abc\" 2 = 99 := by { simp }\n",
		"module t::a where\n  theorem l : string_slice \"hello\" 1 4 = \"ell\" := by { simp }\n",
		"module t::a where\n  theorem l : string_eq \"ab\" \"ab\" = true ∧ string_eq \"ab\" \"b\" = false := by { simp }\n",
		"module t::a where\n  theorem l : char_code 'é' = 233 := by { simp }\n",
		"module t::a where\n  total fn greet (s : String) : String ! {alloc} = string_concat \"hi \" s\n  theorem l (s : String) : string_len (greet s) = string_len s + 3 := by { simp }\n",
		// The string axioms.
		"module t::a where\n  theorem l (s : String) (t : String) (u : String) : string_concat (string_concat s t) u = string_concat s (string_concat t u) := by { simp }\n",
		"module t::a where\n  theorem l (s : String) : string_concat \"\" (string_concat s \"\") = s := by { simp }\n",
		"module t::a where\n  theorem l (s : String) (t : String) (k : Int) : 0 ≤ k ∧ k < string_len t ⇒ string_byte (string_concat s t) (string_len s + k) = string_byte t k := by { simp }\n",
		"module t::a where\n  theorem l (s : String) (i : Int) (j : Int) (k : Int) : 0 ≤ i ∧ i ≤ j ∧ j ≤ string_len s ∧ 0 ≤ k ∧ k < j - i ⇒ string_byte (string_slice s i j) k = string_byte s (i + k) := by { simp }\n",
		"module t::a where\n  theorem l (s : String) : string_eq s s = true := by { simp }\n",
		"module t::a where\n  theorem l (s : String) (i : Int) : string_byte s i ≤ 255 := by { simp }\n",
		// Read over write, allocation and growth.
		"module t::a where\n  theorem l (a : Array Int) (i : Int) (x : Int) : 0 ≤ i ∧ i < array_len a ⇒ array_get (array_set a i x) i = x := by { simp }\n",
		"module t::a where\n  theorem l (a : Array Int) (i : Int) (j : Int) (x : Int) : 0 ≤ i ∧ i < array_len a ∧ 0 ≤ j ∧ j < array_len a ∧ i ≠ j ⇒ array_get (array_set a i x) j = array_get a j := by { simp }\n",
		"module t::a where\n  theorem l (n : Nat) (x : Int) : array_len (array_set (array_new (n + 1) x) n 7) = n + 1 := by { simp }\n",
		"module t::a where\n  theorem l (a : Array Int) (n : Int) (x : Int) : array_len a ≤ n ⇒ array_get (array_resize a n x) (array_len a) = x ∨ n = array_len a := by { simp }\n",
		"module t::a where\n  theorem l (a : Array Int) (n : Int) (j : Int) (x : Int) : 0 ≤ j ∧ j < array_len a ∧ j < n ⇒ array_get (array_resize a n x) j = array_get a j := by { simp }\n",
		"module t::a where\n  theorem l (a : Array Int) : array_len a ≥ 0 := by { simp }\n",
		// A literal in a refinement is the literal of the code.
		"module t::a where\n  fn g (s : {v : String | v = \"hi\"}) (c : {v : Char | v = 'h'}) : Int = 0\n  fn h : Int = g \"hi\" 'h'\n",
		// The string spelled like the unit literal is a string.
		"module t::a where\n  fn n : Int = string_len \"()\"\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
}

// Each axiom holds only where its builtin does not trap: without the
// bounds, the guards stay open and nothing is proved.
func TestBuiltinTheoryUnsoundRejected(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  theorem bad (a : Array Int) (i : Int) (x : Int) : array_get (array_set a i x) i = x := by { simp }\n",
		"module t::a where\n  theorem bad (a : Array Int) (i : Int) (j : Int) (x : Int) : 0 ≤ i ∧ i < array_len a ∧ i ≠ j ⇒ array_get (array_set a i x) j = array_get a j := by { simp }\n",
		"module t::a where\n  theorem bad (a : Array Int) (i : Int) (j : Int) (x : Int) : 0 ≤ i ∧ i < array_len a ∧ 0 ≤ j ∧ j < array_len a ⇒ array_get (array_set a i x) j = x := by { simp }\n",
		"module t::a where\n  theorem bad (n : Int) (x : Int) : array_len (array_new n x) = n := by { simp }\n",
		"module t::a where\n  theorem bad (a : Array Int) (n : Int) (x : Int) : array_get (array_resize a n x) 0 = array_get a 0 := by { simp }\n",
		"module t::a where\n  theorem bad (s : String) (t : String) (i : Int) : string_byte (string_concat s t) i = string_byte s i := by { simp }\n",
		"module t::a where\n  theorem bad (s : String) (i : Int) (j : Int) : string_len (string_slice s i j) = j - i := by { simp }\n",
		"module t::a where\n  theorem bad (s : String) (t : String) : string_concat s t = string_concat t s := by { simp }\n",
		"module t::a where\n  theorem bad : \"a\" = \"b\" := by { simp }\n",
		"module t::a where\n  theorem bad : string_len \"ab\" = 3 := by { simp }\n",
		"module t::a where\n  theorem bad : string_byte \"ab\" 2 = 0 := by { simp }\n",
		"module t::a where\n  theorem bad (n : Int) : char_of_code n = n := by { simp }\n",
		"module t::a where\n  theorem bad (s : String) (t : String) : string_eq s t = true := by { simp }\n",
		"module t::a where\n  fn g (s : {v : String | v = \"hi\"}) : Int = 0\n  fn h : Int = g \"ho\"\n",
	} {
		if _, err := elaborateAndCheck(src); err == nil {
			t.Fatalf("accepted an unsound theorem: %s", src)
		}
	}
}

// The kernel recomputes a theory step from the application it names:
// the step proves nothing its guards do not decide, and names only an
// application of the goal.
func TestKernelReplaysTheorySteps(t *testing.T) {
	// The decisions of the step's simplification are proved by search
	// here, as when certifying (certify_admission.go).
	env := newProofEnv(&kenv{oracle: searchingOracle()}, nil)
	goal, err := decodeFormula("array_get(array_set(a,i,x),i) = x")
	if err != nil {
		t.Fatal(err)
	}
	step := func(at string) *Proof {
		return &Proof{Kind: PSimp, Args: []*Proof{{Kind: PRewrite, Tactic: stepTheory, Goal: at}}}
	}
	bare := &pctx{vars: map[string]*Term{}}
	if err := env.check(step("array_get(array_set(a,i,x),i)"), goal, bare, 0); err == nil {
		t.Fatal("read over write proved without the bounds of the write")
	}
	bounded := bare.add(atomF(linAtom("i"), CompGe, linConstant(0)), atomF(linAtom("i"), CompLt, linAtom("len(a)")))
	if err := env.check(step("array_get(array_set(a,i,x),i)"), goal, bounded, 0); err != nil {
		t.Fatalf("read over write within the bounds: %v", err)
	}
	if err := env.check(step("array_get(array_set(a,i,y),i)"), goal, bounded, 0); err == nil {
		t.Fatal("a step naming an application absent from the goal was accepted")
	}
	// A spelling of "a" other than the canonical one is no literal: its
	// length is not 1.
	forged, err := decodeFormula("string_len($s'_61) = 1")
	if err != nil {
		t.Fatal(err)
	}
	if err := env.check(step("string_len($s'_61)"), forged, bare, 0); err == nil {
		t.Fatal("a non-canonical literal atom was evaluated")
	}
}

// A law polymorphic in its element types rewrites calls at any type: the
// mid-end matches the type parameters and instantiates the right side.
func TestPolymorphicLawRewritesAtAnyType(t *testing.T) {
	md := checkedModule(t, `module t::f where
  fn neg (x : Bool) : Bool = if x then false else true
  fn go (xs : List Bool) : List Bool = map neg (map neg xs)
`)
	var rep MidendReport
	out := midendPass("proof-rewrite", md, &rep)
	if rep.LawsApplied != 1 {
		t.Fatalf("laws applied = %d, want 1", rep.LawsApplied)
	}
	if body := declNamed(out, "go").Body.String(); strings.Count(body, "std::list::map ") != 1 || !strings.Contains(body, "std::list::compose") {
		t.Fatalf("maps not fused: %s", body)
	}
	if err := checkModule(out); err != nil {
		t.Fatal(err)
	}
	// A type argument built from a type parameter is no parameter the
	// mid-end can match.
	_, err := elaborateAndCheck(`module t::g where
  total fn ident (x : t) : t = x
  @[law] theorem ident_list (xs : List a) : ident xs = xs := by { simp }
`)
	if err == nil || !strings.Contains(err.Error(), "is not one") {
		t.Fatalf("a law over a compound type argument was admitted: %v", err)
	}
}

func TestDivisionAndCallMatchesProved(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  theorem l (x : Int) : x ≥ 0 ⇒ x / 2 ≤ x := by { simp }\n",
		"module t::a where\n  theorem l (x : Int) : 0 ≤ x % 10 ∨ x < 0 := by { simp }\n",
		"module t::a where\n  theorem l : 17 / 5 = 3 ∧ 17 % 5 = 2 ∧ (0 - 17) / 5 = 0 - 3 ∧ (0 - 17) % 5 = 0 - 2 := by { simp }\n",
		"module t::a where\n  total fn half (n : Int) : Int = n / 2\n  theorem l (n : Int) : n ≥ 0 ⇒ 2 * half n ≤ n := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem l : parseInt \"42\" = Some 42 := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem l : parseInt \"-7\" = Some (0 - 7) := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem l : parseInt \"4x\" = None := by { simp }\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
	for _, src := range []string{
		"module t::a where\n  theorem bad (x : Int) : x / 2 ≤ x := by { simp }\n",
		"module t::a where\n  theorem bad (x : Int) (y : Int) : x % y ≥ 0 := by { simp }\n",
		"module t::a where\n  theorem bad : 7 / 0 = 0 := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem bad : parseInt \"42\" = Some 24 := by { simp }\n",
	} {
		if _, err := elaborateAndCheck(src); err == nil {
			t.Fatalf("accepted an unsound theorem: %s", src)
		}
	}
}

func TestShowIntEvaluates(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  @[open] import std::string\n  theorem l : showInt 42 = \"42\" := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem l : showInt (0 - 305) = \"-305\" := by { simp }\n",
		"module t::a where\n  @[open] import std::string\n  theorem l : parseInt (showInt 1234) = Some 1234 := by { simp }\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
	if _, err := elaborateAndCheck("module t::a where\n  @[open] import std::string\n  theorem bad : showInt 42 = \"24\" := by { simp }\n"); err == nil {
		t.Fatal("showInt 42 = \"24\" was proved")
	}
}

// Instances whose arguments leave a program's range are refused: the
// logic's length of a concatenation of long strings exceeds every Int, so
// a law about Int (or String) parameters is instantiated there only under
// the range premise; and a constructor applied at a refined type argument
// must establish the refinement.
func TestRangeOfInstancesAndTypeArguments(t *testing.T) {
	for _, src := range []string{
		`module t::r where
  theorem rng (x : Int) : x ≤ 9223372036854775807 := by { omega }
  theorem bad (n : Int) (h : {p : Prop | n ≥ 4611686018427387904}) : 1 = 0 := by { have (rng (string_len (string_concat (string_of_bytes (array_new n 0) 0 n) (string_of_bytes (array_new n 0) 0 n)))); unfold (string_len (string_concat (string_of_bytes (array_new n 0) 0 n) (string_of_bytes (array_new n 0) 0 n))) }
`,
		`module t::r where
  @[open] import std::option
  total fn bad : Option ({j : Nat | j < 0}) = Some @({j : Nat | j < 0}) 5
`,
	} {
		if _, err := elaborateAndCheck(src); err == nil {
			t.Fatalf("admitted:\n%s", src)
		}
	}
}

// have instantiates a law at a quotient and remainder by a constant (an
// integer of the logic, under its range premise), and a refined result
// mentioning a parameter inside an application is instantiated at the
// call's arguments.
func TestHaveDivisionAndDependentRefinement(t *testing.T) {
	checkedModule(t, `module t::h where
  @[open] import std::option
  theorem le_self (x : Int) : x ≤ x := by { omega }
  theorem halves (q : Int) (h : {p : Prop | q ≤ 0}) : q / 10 ≤ q / 10 ∧ q % 10 ≤ q % 10 := by { have (le_self (q / 10)); have (le_self (q % 10)) }
  total fn find (s : String) (i : Nat) : Option ({j : Nat | i ≤ j ∧ j ≤ string_len s})
    = if i ≤ string_len s then Some @({j : Nat | i ≤ j ∧ j ≤ string_len s}) i else None
  total fn findIn (t : String) : Option ({j : Nat | 0 ≤ j ∧ j ≤ string_len t}) = find t 0
`)
}

// cases splits a value a program has, whose Int field is in the 64-bit
// range and whose array field is no longer than an Int counts; have
// establishes it of the value it instantiates a law at, so IB(n + 1) and
// B(array_new(n + 1, 0)) where n = 2⁶³ − 1 do not instantiate small.
func TestTacticCasesFieldRange(t *testing.T) {
	for _, src := range []string{
		`module t::h where
  data IBox where
    IB : Int -> IBox
  total fn val (b : IBox) : Int = match b with
    | IB v => v
  theorem small (b : IBox) : val b ≤ 9223372036854775807 := by { cases b; unfold (val (IB b.1)) }
  theorem bad (n : Nat) (h : {p : Prop | n = 9223372036854775807}) : 1 = 0 := by { have (small (IB (n + 1))); unfold (val (IB (n + 1))) }
`,
		`module t::h where
  data Box where
    B : Array Int -> Box
  total fn boxLen (b : Box) : Int = match b with
    | B a => array_len a
  theorem small (b : Box) : boxLen b ≤ 9223372036854775807 := by { cases b; unfold (boxLen (B b.1)) }
  theorem bad (n : Nat) (h : {p : Prop | n = 9223372036854775807}) : 1 = 0 := by { have (small (B (array_new (n + 1) 0))); unfold (boxLen (B (array_new (n + 1) 0))) }
`,
	} {
		if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
			t.Fatalf("admitted, or rejected elsewhere (%v):\n%s", err, src)
		}
	}
}

// A function's result type holds where its arguments are values of its
// parameters' types, which its body was checked assuming; the logic's
// terms range further (g(−5) at a Nat parameter, Some(−5) or Some(y) at
// an Option Nat one), where unfolding the definition contradicts the
// result type. The result facts take the arguments' types as premises.
func TestResultFactsNeedValidArguments(t *testing.T) {
	for _, src := range []string{
		`module t::h where
  total fn g (x : Nat) : Nat = x
  theorem bad (y : Int) : g y ≥ 0 := by { omega }
  theorem neg : g (0 - 5) < 0 := by { unfold (g (0 - 5)) }
  theorem boom : 1 = 0 := by { have (bad (0 - 5)); have (neg) }
`,
		`module t::h where
  total fn f (x : {v : Int | v > 0}) : {r : Int | r > 0} = x
  theorem bad (y : Int) : f y > 0 := by { omega }
  theorem neg : f (0 - 5) < 0 := by { unfold (f (0 - 5)) }
  theorem boom : 1 = 0 := by { have (bad (0 - 5)); have (neg) }
`,
		`module t::h where
  @[open] import std::option
  total fn h (o : Option Nat) : Nat = match o with
    | None => 0
    | Some x => x
  theorem bad (y : Int) : h (Some y) ≥ 0 := by { omega }
  theorem neg : h (Some (0 - 5)) < 0 := by { unfold (h (Some (0 - 5))) }
  theorem boom : 1 = 0 := by { have (bad (0 - 5)); have (neg) }
`,
	} {
		if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
			t.Fatalf("admitted, or rejected elsewhere (%v):\n%s", err, src)
		}
	}
	checkedModule(t, `module t::h where
  @[open] import std::option
  total fn g (x : Nat) : Nat = x
  total fn h (o : Option Nat) : Nat = match o with
    | None => 0
    | Some x => x
  theorem fine (y : Nat) (o : Option Nat) : g y ≥ 0 ∧ h o ≥ 0 ∧ h (Some y) ≥ 0 := by { omega }
`)
}

// A law's parameter whose type nests a refinement naming an earlier
// parameter (Option {j : Nat | j < n}) takes an argument of that type at
// the earlier argument's value, not at the parameter's name: x is an
// Option {j : Nat | j < n}, not an Option {j : Nat | j < 1}.
func TestHaveNestedRefinementAtArguments(t *testing.T) {
	src := `module t::h where
  @[open] import std::option
  theorem L (n : Nat) (o : Option ({j : Nat | j < n})) : withDefault 0 o < n ∨ n = 0 := by { cases o }
  theorem bad (n : Nat) (x : Option ({j : Nat | j < n})) : withDefault 0 x < 1 ∨ 1 = 0 := by { have (L 1 x) }
`
	if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
		t.Fatalf("admitted, or rejected elsewhere: %v", err)
	}
	checkedModule(t, `module t::h where
  @[open] import std::option
  theorem L (n : Nat) (o : Option ({j : Nat | j < n})) : withDefault 0 o < n ∨ n = 0 := by { cases o }
  theorem good (m : Nat) (x : Option ({j : Nat | j < m})) : withDefault 0 x < m ∨ m = 0 := by { have (L m x) }
`)
}

// A law's proof assumes its parameters are a program's values (a
// string's length an Int); a rewrite with it holds only at arguments the
// context proves such. string_concat(t, t) of a longest t is longer.
func TestLawRewriteNeedsValidArguments(t *testing.T) {
	const law = `module t::h where
  total fn clampLen (s : String) : Int = if string_len s ≤ 9223372036854775807 then string_len s else 0
  theorem eq (s : String) : clampLen s = string_len s := by { unfold (clampLen s) }
`
	src := law + `  theorem bad (t : String) (h : {p : Prop | string_len t = 9223372036854775807}) : clampLen (string_concat t t) = string_len (string_concat t t) := by { rewrite eq }
`
	if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
		t.Fatalf("admitted, or rejected elsewhere: %v", err)
	}
	checkedModule(t, law+`  theorem good (t : String) : clampLen t + 1 = string_len t + 1 := by { rewrite eq }
`)
}

// Unfolding leaves out a branch it cannot evaluate (a match on a call it
// does not decide) only where the context refutes the branch's condition.
func TestUnfoldDropsOnlyRefutedBranches(t *testing.T) {
	const defs = `module t::r where
  @[open] import std::option
  total fn scan (s : String) (i : Nat) : Option Nat
    decreases string_len s - i
    = if i ≥ string_len s then Some i else if string_byte s i = 32 then None else scan s (i + 1)
  total fn f (s : String) (x : Int) : Int
    = if x = 1 then 5 else (match scan s 0 with
                            | None => 0
                            | Some v => v)
`
	checkedModule(t, defs+`  theorem good (s : String) (x : Int) (h : {p : Prop | x = 1}) : f s x = 5 := by { unfold (f s x) }
`)
	src := defs + `  theorem bad (s : String) (x : Int) (h : {p : Prop | x ≥ 1}) : f s x = 5 := by { unfold (f s x) }
`
	if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
		t.Fatalf("admitted, or rejected elsewhere: %v", err)
	}
}

// Theory combination equates applications whose arguments are equal also
// in cases whose numbers exceed int64 (string_len(g n) > 2⁶³ − 1).
func TestCongruenceBeyondInt64(t *testing.T) {
	const defs = `module t::c where
  total fn g (n : Int) : String = if n > 0 then "a" else "b"
  total fn k (s : String) : Int = string_len s
`
	checkedModule(t, defs+`  theorem good (n : Int) (x : String) (h : {p : Prop | g n = x ∧ string_len x ≤ 9223372036854775807 ∧ (string_len (g n) > 9223372036854775807 ∨ k (g n) = 5)}) : k (g n) = 5 := by { cegis }
`)
	src := defs + `  theorem bad (n : Int) (x : String) (h : {p : Prop | string_len x ≤ 9223372036854775807 ∧ (string_len (g n) > 9223372036854775807 ∨ k (g n) = 5)}) : k (g n) = 5 := by { cegis }
`
	if _, err := elaborateAndCheck(src); err == nil || !strings.Contains(err.Error(), "declaration bad") {
		t.Fatalf("admitted, or rejected elsewhere: %v", err)
	}
}
