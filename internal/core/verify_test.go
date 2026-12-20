package core

import (
	"os"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/solver"
)

func elaborateAndCheck(src string) (ir.Module, error) {
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return m, err
	}
	return m, Check(m)
}

func TestSMTFunctionAndValueNames(t *testing.T) {
	for _, tc := range []struct {
		goal string
		hyps []string
		want string
	}{
		{"Cons(f(g(x)),map(f,ys)) = Cons(f(g(x)),map(f,zs))", []string{"ys = zs"}, "unsat"},
		{"f(f) = f(f,f)", nil, "sat"},
		{"f = f()", nil, "sat"},
		{"goal = h0", []string{"goal = λ", "h0 = λ"}, "unsat"},
		{"and = hi.and", nil, "sat"},
	} {
		script, err := SMTLIB(tc.goal, tc.hyps)
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"z3", "cvc5"} {
			if solver.Available(name) == "" {
				continue
			}
			a, err := solver.Decide(name, script, true)
			if err != nil || a.Status != tc.want {
				t.Fatalf("%s on %s: got %+v, %v; want %s\n%s", name, tc.goal, a, err, tc.want, script)
			}
		}
	}
}

func TestVerifiedRefinements(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  fn inc (x : {v:Int | v ≥ 1}) : {r : Int | r ≥ 2} = x + 1\n",
		"module t::a where\n  fn g (x:Int) : {r:Int | r ≥ 0} = if x ≥ 0 then x else 0 - x\n",
		"module t::a where\n  fn h (x : Nat) : {r : Int | r ≥ 1} = let y = x + 1 in y\n",
		"module t::a where\n  fn m (x : Int) : {r : Int | r ≥ 0} = match x with\n    | 0 => 0\n    | n => if n > 0 then n else 0 - n\n",
		"module t::a where\n  fn pos (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 1} = x\n  fn twice (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 2} = pos x + pos x\n",
		"module t::a where\n  fn run (n : Int) : Int\n    requires n ≥ 2\n    ensures result ≥ 1\n    = n\n",
		"module t::a where\n  fn w (x : {v : Int | 0 ≤ v ∧ v ≤ 100}) : {r : Int | r = x + 1} = x +% 1\n",
		"module t::a where\n  fn sub (a : Nat) (b : {v : Nat | v ≤ a}) : Nat = a - b\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
}

func TestRejectedRefinementNamesObligation(t *testing.T) {
	_, err := elaborateAndCheck("module t::a where\n  fn bad (x:Int) : {r:Int | r ≥ 0} = x\n")
	if err == nil || !strings.Contains(err.Error(), "obligation result of bad") || !strings.Contains(err.Error(), "x ≥ 0") {
		t.Fatalf("expected the failing result obligation, got %v", err)
	}
}

func TestBogusProofsRejected(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  theorem bogus : 1 = 2 := by { simp }\n",
		"module t::a where\n  theorem bogus (x : Int) : x + 1 = x := by { assumption }\n",
		"module t::a where\n  theorem bogus (x : Int) : x + 1 = x := by { induction x }\n",
		"module t::a where\n  theorem bogus (n : Nat) : n = 0 := by { induction n }\n",
		"module t::a where\n  theorem bogus (x : Int) : x ≤ 0 := by { omega }\n",
	} {
		if _, err := elaborateAndCheck(src); err == nil {
			t.Fatalf("accepted a bogus proof: %s", src)
		}
	}
}

func TestTrueTheoremsProved(t *testing.T) {
	for _, src := range []string{
		"module t::a where\n  theorem two (x : Int) : 2 * x ≠ 1 := by { omega }\n",
		"module t::a where\n  theorem odd (x : Int) (y : Int) : 2 * x - 2 * y ≠ 1 := by { omega }\n",
		"module t::a where\n  theorem prod (x : {v : Int | v ≥ 1}) (y : {v : Int | v ≥ 2}) : x * y ≥ 2 := by { cegis }\n",
		"module t::a where\n  theorem sq (x : Int) : x * x ≥ 0 := by { cegis }\n",
		"module t::a where\n  @[law] theorem cancel (x : Int) (y : Int) : (x + y) - y = x := by { simp }\n",
		"module t::a where\n  theorem r (x : Int) : x + 0 = x := refl\n",
		"module t::a where\n  theorem h (x : {v : Int | v ≥ 3}) : x ≥ 3 := by { assumption }\n",
		"module t::a where\n  total fn sum (n : Nat) : Nat = if n = 0 then 0 else n + sum (n - 1)\n  theorem sum_ge (n : Nat) : sum(n) ≥ n := by { induction n; simp; omega }\n",
		"module t::a where\n  total fn dbl (n : Int) : Int = n + n\n  theorem dbl2 (n : Int) : dbl(n) = 2 * n := by { simp }\n",
		"module t::a where\n  data Lst where\n    Nil : Lst\n    Cons : Int -> Lst -> Lst\n  total fn size (xs : Lst) : Int = match xs with\n    | Nil => 0\n    | Cons h t => 1 + size t\n  theorem size_nonneg (xs : Lst) : size(xs) ≥ 0 := by { induction xs; simp; omega }\n",
	} {
		if _, err := elaborateAndCheck(src); err != nil {
			t.Fatalf("%s: %v", src, err)
		}
	}
}

func TestHI0FactAdmitted(t *testing.T) {
	src, err := os.ReadFile("../../testdata/hi0.hi")
	if err != nil {
		t.Fatal(err)
	}
	m, err := elaborateAndCheck(string(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	kinds := map[string]bool{}
	for _, o := range md.Obligations {
		kinds[o.Kind] = true
	}
	// n - 1 is a Nat (proved under n ≠ 0), the product meets the result
	// refinement by a product lemma, and the row is {exn<String>}.
	for _, k := range []string{"nat-sub", "result", "precondition"} {
		if !kinds[k] {
			t.Fatalf("no %s obligation in %v", k, md.Obligations)
		}
	}
	for _, d := range md.Decls {
		if d.Name == "fact" && d.Effect.String() != "{exn<String>}" {
			t.Fatalf("fact's row is %s", d.Effect)
		}
	}
}

func recheck(md ModuleData) error {
	data := Encode(md)
	return Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)})
}

// A CORE payload is admitted on its own: forged proofs and certificates
// are rejected even though no elaborator produced them.
func TestKernelRejectsForgedPayloads(t *testing.T) {
	src := "module t::a where\n  theorem t1 (n : Nat) : n + 0 = n := refl\n  fn pos (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 1} = x\n"
	m, err := elaborateAndCheck(src)
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	var thm *Decl
	for i := range md.Decls {
		if md.Decls[i].Name == "t1" {
			thm = &md.Decls[i]
		}
	}
	false0, err := decodeFormula("n = 0")
	if err != nil {
		t.Fatal(err)
	}
	thm.Result = &Term{Kind: KRefine, Name: "_", Args: []*Term{con("Prop")}, Formula: false0}
	cheat, err := proveFormula("n = 0", []string{"false"}, proveOpts{mode: decideFull})
	if err != nil {
		t.Fatal(err)
	}
	refl := func() *Proof { return &Proof{Kind: PRefl, Goal: "true"} }
	for name, p := range map[string]*Proof{
		"induction[refl]":       {Kind: PInduction, Tactic: "n", Args: []*Proof{refl()}},
		"induction[refl, refl]": {Kind: PInduction, Tactic: "n", Args: []*Proof{refl(), refl()}},
		"refl":                  {Kind: PRefl, Goal: "n = 0"},
		"assumption":            {Kind: PAssumption, Goal: "n = 0", Formula: "n = 0"},
		"simp":                  {Kind: PSimp, Goal: "n = 0"},
		"decrease":              {Kind: PDecrease, Args: []*Proof{{Kind: PRefl, Goal: "n = 0"}}},
		"sym":                   {Kind: PSym, Args: []*Proof{{Kind: PAssumption, Formula: "0 = n"}}},
		"trans":                 {Kind: PTrans, Args: []*Proof{{Kind: PRefl, Goal: "n = n"}, {Kind: PRefl, Goal: "n = 0"}}},
		"smt under false":       {Kind: PSMT, Cert: newCertificate("n = 0", []string{"false"}, cheat, md.Source)},
	} {
		thm.Proof = p
		if err := recheck(md); err == nil {
			t.Fatalf("admitted the forged proof %s of n = 0", name)
		}
	}
	md2, _ := Decode(m)
	md2.Obligations = nil
	if err := recheck(md2); err == nil || !strings.Contains(err.Error(), "no certificate") {
		t.Fatalf("admitted a refinement without its obligation: %v", err)
	}
	md3, _ := Decode(m)
	for i := range md3.Obligations {
		o := &md3.Obligations[i]
		p, err := proveFormula(o.Goal, []string{"false"}, proveOpts{mode: decideFull})
		if err != nil {
			t.Fatal(err)
		}
		c := newCertificate(o.Goal, []string{"false"}, p, md3.Source)
		md3.Certificates = append(md3.Certificates, *c)
		o.Assumptions, o.CertHash = []string{"false"}, c.Hash()
	}
	if err := recheck(md3); err == nil {
		t.Fatal("admitted obligations proved under a hypothesis that does not hold")
	}
}

func TestUnsoundRefinementsRejected(t *testing.T) {
	for _, src := range []string{
		// x +% 1 wraps at the maximum Int.
		"module t::a where\n  fn w (x : Int) : {r : Int | r = x + 1} = x +% 1\n",
		// a − b is a Nat only when a ≥ b.
		"module t::a where\n  fn sub (a : Nat) (b : Nat) : Nat = a - b\n",
		// callers must establish preconditions.
		"module t::a where\n  fn pos (x : {v : Int | v ≥ 1}) : Int = x\n  fn bad (y : Int) : Int = pos y\n",
		"module t::a where\n  fn f (x : Int) : Int\n    requires x > 0\n    = x\n  fn g (y : Int) : Int = if y ≥ 0 then f y else 0\n",
		// ensures must follow from the body.
		"module t::a where\n  fn e (x : Int) : Int\n    ensures result > x\n    = x\n",
		// the path condition of one branch does not hold in the other.
		"module t::a where\n  fn h (x : Int) : {r : Int | r > 0} = if x > 0 then 1 else x\n",
		// assume is an assertion, not an axiom.
		"module t::a where\n  fn a (x : Int) : Int = let p = assume x > 0 in x\n",
	} {
		if _, err := elaborateAndCheck(src); err == nil {
			t.Fatalf("accepted %s", src)
		}
	}
}
