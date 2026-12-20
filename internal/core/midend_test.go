package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

func TestMidendRewrites(t *testing.T) {
	md, err := elaborateText(t, `module t::mid where
  total fn fill (1 a : Array Int) (i : Int) (n : Int) : Array Int
    = if n ≤ i then a else fill (array_set a i (i * i)) (i + 1) n

  total fn at (a : Array Int) (i : Int) : Int
    requires 0 ≤ i ∧ i < len(a)
    = array_get a i

  total fn safe (a : Array Int) (i : Int) : Int
    = if array_len a ≤ i then 0 else if i + 1 ≤ 0 then 0 else at a i

  total fn guess (a : Array Int) (i : Int) : Int
    requires 0 ≤ i ∧ i < len(a)
    = at a i

  total fn index (n : Int) : {v : Int | 0 ≤ v ∧ v < 2}
    = if n < 0 then 0 else 1

  total fn guarded (n : Int) : Int
    = let a = array_new 2 n in let i = index n in at a i

  total fn twice (a : Array Int) : Int
    = if array_len a ≤ 3 then 0 else let x = array_get a 3 in x + array_get a 3

  total fn decided (n : Int) : Int
    = if n ≤ 5 then (if n ≤ 9 then 1 else 2) else 3
`)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	bodies := map[string]string{}
	for _, d := range out.Decls {
		if d.Body != nil {
			bodies[d.Name] = d.Body.String()
		}
	}
	check := func(name, want string) {
		t.Helper()
		if !strings.Contains(bodies[name], want) {
			t.Fatalf("%s: want %q in %s", name, want, bodies[name])
		}
	}
	check("fill", ArraySetInPlace)      // linear array updated in place
	check("at$spec", ArrayGetUnchecked) // clone trusts its precondition
	check("at", "(array_get a i)")      // the original keeps its check
	check("safe", "at$spec")            // caller proves the precondition
	check("guess$spec", "(at$spec a i)")
	if bodies["guess"] != "(at a i)" {
		t.Fatalf("redundant dispatch in unspecialized caller: %s", bodies["guess"])
	}
	check("guarded", "if ((0 ≤ i) ∧ (i < (array_len a))) then (at$spec a i) else (at a i)")
	if rep.ValuesReused != 1 || rep.BranchesDecided < 1 || rep.Specialized < 2 || rep.Versioned != 1 {
		t.Fatalf("report %+v", rep)
	}
	var again MidendReport
	midendPass("pre-minversion", out, &again)
	if again.Versioned != 0 {
		t.Fatalf("inserted %d redundant guards on slow paths", again.Versioned)
	}
	if strings.Contains(bodies["decided"], "9") {
		t.Fatalf("n ≤ 9 under n ≤ 5 was not decided: %s", bodies["decided"])
	}
}

func TestMidendUsesEstablishedPostconditions(t *testing.T) {
	md, err := elaborateText(t, `@[no_prelude]
module test where
  total fn preserve (a : Array Int) : Array Int
    ensures len(result) = len(a)
    = a

  total fn read (n : Int) : Int
    = let a = preserve (array_new (n + 1) 7) in if n < 0 then 0 else array_get a n
`)
	if err != nil {
		t.Fatal(err)
	}
	var rep MidendReport
	out := midendPass("bce", md, &rep)
	if body := functionDecls(out)["read"].Body.String(); !strings.Contains(body, ArrayGetUnchecked) {
		t.Fatalf("lost length of returned array: %s", body)
	}
	d := functionDecls(md)["preserve"]
	pre, err := decodeFormula("0 < len(a)")
	if err != nil {
		t.Fatal(err)
	}
	d.Contracts = append(d.Contracts, &Contract{Kind: "requires", Formula: pre})
	o := optimizer{fns: functionDecls(md)}
	call := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: d.Name}, {Kind: KVar, Name: "x"}}}
	o.assumeCallResult("v", call)
	if len(o.facts) != 0 {
		t.Fatalf("assumed a conditional postcondition without its premise: %v", o.facts)
	}
	o.facts = []string{"0 < len(x)"}
	o.assumeCallResult("v", call)
	if !o.proves("len(v) = len(x)") {
		t.Fatalf("did not propagate established postcondition: %v", o.facts)
	}
}

func TestMidendPreservesShadowedAndTrappingConditions(t *testing.T) {
	x := &Term{Kind: KVar, Name: "x", Type: con("Int")}
	less := func(lhs, rhs *Term) *Term { return &Term{Kind: KPrim, Name: "<", Args: []*Term{lhs, rhs}} }
	cond := less(x, intLit(0))
	let := &Term{Kind: KLet, Binds: []*Binding{{Name: "x", Type: x.Type}}, Args: []*Term{{Kind: KVar, Name: "y", Type: x.Type}, cond}}
	match := &Term{Kind: KMatch, Args: []*Term{{Kind: KVar, Name: "y"}}, Cases: []*Case{{Pattern: &Pattern{Kind: PatVar, Name: "x"}, Body: cond}}}
	inc := &Term{Kind: KPrim, Name: "+", Type: x.Type, Args: []*Term{x, intLit(1)}}
	trap := less(x, inc)
	for _, inner := range []*Term{let, match, trap} {
		body := &Term{Kind: KIf, Args: []*Term{cond, cond, inner}}
		decl := Decl{Kind: "fn", Name: "test", Params: []*Binding{{Name: "x", Type: x.Type}, {Name: "y", Type: x.Type}}, Body: body}
		var rep MidendReport
		out := midendPass("smt-peephole", ModuleData{Decls: []Decl{decl}}, &rep).Decls[0].Body
		if out.Args[1].Text != "true" || out.Args[2] != inner {
			t.Fatalf("unsound branch rewrite: %s became %s", body, out)
		}
	}
}

func TestSpecializationGuardChecksIntermediateArithmetic(t *testing.T) {
	for _, tc := range []struct {
		guard string
		facts []string
		want  bool
	}{
		{"2*x < y", nil, false},
		{"x + 1 < y", nil, false},
		{"x + y + z < 0", []string{"x + y + z = 0"}, false},
		{"2*x + y < 10", []string{"0 ≤ x", "x ≤ 9", "0 ≤ y", "y ≤ 9"}, true},
	} {
		o := optimizer{facts: tc.facts, ints: map[string]bool{"x": true, "y": true, "z": true}}
		_, ok := formulaTerm(tc.guard, nil, func(l *LinExpr) bool { return o.provesWithRanges(inRange(l).String()) })
		if ok != tc.want {
			t.Errorf("guard %s under %v: generated=%t, want %t", tc.guard, tc.facts, ok, tc.want)
		}
	}
}

func TestMidendFactsStayWithinBranchesAndClosures(t *testing.T) {
	cond := &Term{Kind: KPrim, Name: "≤", Args: []*Term{{Kind: KVar, Name: "x"}, intLit(0)}}
	choose := func(yes, no *Term) *Term {
		return &Term{Kind: KIf, Args: []*Term{cond, yes, no}}
	}
	lambda := &Term{Kind: KLam, Args: []*Term{choose(intLit(1), intLit(2))}}
	body := choose(choose(lambda, lambda), choose(lambda, lambda))
	md := ModuleData{Decls: []Decl{{Kind: "fn", Name: "sample", Body: body}}}
	var rep MidendReport
	out := midendPass("smt-peephole", md, &rep).Decls[0].Body
	if out.Kind != KIf || out.Args[1].Kind != KIf || out.Args[2].Kind != KIf {
		t.Fatalf("unexpected branch tree: %s", out)
	}
	if a, b := out.Args[1].Args[0], out.Args[2].Args[0]; a.Text != "true" || b.Text != "false" {
		t.Fatalf("opposite branches used the wrong assumptions: %s, %s", a, b)
	}
	for _, branch := range out.Args[1:] {
		for _, closure := range branch.Args[1:] {
			if closure.Kind != KLam || closure.Args[0].Kind != KIf || closure.Args[0].Args[0].Kind != KPrim {
				t.Fatalf("an outer fact was used inside a closure: %s", closure)
			}
		}
	}
}

func TestAffineLiteralConversionPreservesScannedPrefixes(t *testing.T) {
	for _, tc := range []struct {
		text string
		want int64
	}{
		{"-4", -4}, {"0x2a", 42}, {"012", 10}, {"0b1_000", 8},
		{" 13 trailing", 13}, {"-4.5", -4}, {"false", 0}, {"9223372036854775808", 0},
	} {
		if got := termToLin(&Term{Kind: KLit, Text: tc.text}); got.Const != tc.want {
			t.Fatalf("literal %q gave %d, want %d", tc.text, got.Const, tc.want)
		}
	}
}

func TestMidendTracksUncountedCalleeRewrite(t *testing.T) {
	callee := &Term{Kind: KVar, Name: ArraySetUnchecked, ID: 5}
	call := &Term{Kind: KApp, Args: []*Term{callee, {Kind: KVar, Name: "a"}, intLit(0), intLit(1)}}
	md := ModuleData{Decls: []Decl{{Kind: "fn", Name: "main", Body: call}}}
	input := NewPassInput(&md)
	out, artifact, changed, err := input.Run("proof-rewrite")
	if err != nil {
		t.Fatal(err)
	}
	if !changed || artifact.(map[string]any)["rewrites"] != uint64(0) {
		t.Fatalf("uncounted rewrite was lost: changed=%t, artifact=%v", changed, artifact)
	}
	if got := out.Decls[0].Body.Args[0]; got.Name != ArraySetUnchecked || got.ID != 0 || got.Type == nil {
		t.Fatalf("callee was not normalized: %+v", got)
	}
	if call.Args[0] != callee || callee.ID != 5 || callee.Type != nil {
		t.Fatalf("rewrite mutated the original call: %+v", call)
	}
}

func TestCapStrip(t *testing.T) {
	md, err := elaborateText(t, `module t::cap where
  total fn f (loc : cap<L>) (n : Int) : Int
    = n + 1

  total fn g (loc : cap<L>) (n : Int) : Int
    = f loc n
`)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	if rep.CapsStripped != 2 {
		t.Fatalf("stripped %d", rep.CapsStripped)
	}
	for _, d := range out.Decls {
		if len(d.Params) != 1 {
			t.Fatalf("%s keeps %d parameters", d.Name, len(d.Params))
		}
		if d.Name == "g" && d.Body.String() != "(f n)" {
			t.Fatalf("call keeps the capability: %s", d.Body)
		}
	}
}

func TestCapStripErasesImplicitBuiltinArguments(t *testing.T) {
	body := &Term{Kind: KApp, Args: []*Term{
		{Kind: KVar, Name: "channel_peer"}, con("Send"), con("Recv"), {Kind: KVar, Name: "ch"},
	}}
	md := ModuleData{Decls: []Decl{{Kind: "fn", Name: "peer", Body: body}}}
	input := NewPassInput(&md)
	out, artifact, changed, err := input.Run("cap-strip")
	if err != nil {
		t.Fatal(err)
	}
	got := out.Decls[0].Body
	if !changed || got.String() != "(channel_peer ch)" || artifact.(map[string]any)["rewrites"] != uint64(0) {
		t.Fatalf("builtin erasure = %s, artifact=%v, changed=%t", got, artifact, changed)
	}
	if len(body.Args) != 4 {
		t.Fatal("erasure modified the input call")
	}
}

func TestEffectFuse(t *testing.T) {
	md, err := elaborateText(t, `module t::st where
  @[state]
  effect State { get : Int -> Int; put : Int -> Int }

  total fn f (n : Int) : Int
    = let a = perform put(1) in let b = perform put(n) in let c = perform get(0) in c + 1
`)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	if rep.StateOpsFused != 2 {
		t.Fatalf("fused %d", rep.StateOpsFused)
	}
	for _, d := range out.Decls {
		if d.Name == "f" && (strings.Contains(d.Body.String(), "get") || strings.Count(d.Body.String(), "put") != 1) {
			t.Fatalf("state chain not fused: %s", d.Body)
		}
	}
}

// Defunctionalization leaves no lambda behind: the captured variable becomes
// a constructor field and the indirect call a call of apply%1.
func TestDefunctionalizeClosures(t *testing.T) {
	md, err := elaborateText(t, `module t::clo where
  total fn twice (f : Int -> Int) (x : Int) : Int
    = f (f x)

  total fn main : Int
    = let k = 5 in twice (fn (y : Int) => y + k) 1
`)
	if err != nil {
		t.Fatal(err)
	}
	out, closures, err := Defunctionalize(md)
	if err != nil {
		t.Fatal(err)
	}
	if closures != 1 {
		t.Fatalf("closures = %d, want 1", closures)
	}
	var hasLam func(*Term) bool
	hasLam = func(t *Term) bool {
		if t == nil {
			return false
		}
		if t.Kind == KLam {
			return true
		}
		for _, a := range t.Args {
			if hasLam(a) {
				return true
			}
		}
		for _, c := range t.Cases {
			if hasLam(c.Body) {
				return true
			}
		}
		return false
	}
	bodies := map[string]string{}
	var apply *Decl
	for i, d := range out.Decls {
		if hasLam(d.Body) {
			t.Fatalf("%s still contains a lambda: %s", d.Name, d.Body)
		}
		if d.Body != nil {
			bodies[d.Name] = d.Body.String()
		}
		if d.Name == "apply%1" {
			apply = &out.Decls[i]
		}
	}
	if apply == nil {
		t.Fatalf("no apply%%1 among %v", bodies)
	}
	if !strings.Contains(bodies["twice"], "apply%1") || !strings.Contains(bodies["main"], "Clo%0 k") {
		t.Fatalf("twice = %s, main = %s", bodies["twice"], bodies["main"])
	}
	if c := apply.Body.Cases; len(c) != 1 || c[0].Pattern.Name != "Clo%0" || len(c[0].Pattern.Args) != 1 || c[0].Pattern.Args[0].Name != "k" {
		t.Fatalf("apply%%1 does not bind k from Clo%%0: %+v", c)
	}
}

func TestDefunctionalizeRestoresShadowedNames(t *testing.T) {
	call := &Term{Kind: KApp, Args: []*Term{varTerm("f"), intLit(1)}}
	shadow := &Term{Kind: KLet, Binds: []*Binding{{Name: "f"}}, Args: []*Term{varTerm("f"), call}}
	body := &Term{Kind: KMatch, Args: []*Term{varTerm("f")}, Cases: []*Case{
		{Pattern: &Pattern{Kind: PatVar, Name: "f"}, Body: &Term{Kind: KPrim, Name: "+", Args: []*Term{shadow, call}}},
		{Pattern: &Pattern{Kind: PatCtor, Name: "Other"}, Body: call},
	}}
	md := ModuleData{Decls: []Decl{
		{Kind: "fn", Name: "f", Params: []*Binding{{Name: "x"}}, Body: varTerm("x")},
		{Kind: "fn", Name: "main", Body: body},
	}}
	out, _, err := Defunctionalize(md)
	if err != nil {
		t.Fatal(err)
	}
	cases := out.Decls[1].Body.Cases
	local := cases[0].Body
	if inside, after := local.Args[0].Args[1].Args[0].Name, local.Args[1].Args[0].Name; inside != "apply%1" || after != "apply%1" {
		t.Fatalf("local f calls were not lowered through the closure: %s", local)
	}
	if direct := cases[1].Body.Args[0].Name; direct != "f" {
		t.Fatalf("match binder escaped into sibling case: %s", cases[1].Body)
	}
}

func TestMidendUnchecksProvedArithmetic(t *testing.T) {
	md, err := elaborateText(t, `module t::arith where
  total fn dec (x : Nat) : Int = x - 1
  total fn inc (x : Int) : Int = x + 1
  total fn half (x : Int) : Int = x / 2
  total fn quot (x : Int) (y : Int) : Int = x / y
  total fn sq (i : {v : Int | 0 ≤ v ∧ v < 100}) : Int = i * i
`)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	bodies := map[string]*Term{}
	for _, d := range out.Decls {
		if d.Body != nil {
			bodies[d.Name] = d.Body
		}
	}
	for name, want := range map[string]string{
		"dec": PrimSubWrap, "inc": "+", "half": DivUnchecked,
		"quot": "/", "sq": PrimMulWrap,
	} {
		if b := bodies[name]; b == nil || b.Kind != KPrim || b.Name != want {
			t.Fatalf("%s: got %s, want primitive %s", name, b, want)
		}
	}
	if rep.ArithChecksEliminated != 3 {
		t.Fatalf("report %+v", rep)
	}
}

// A fused loop's precondition holds at its entry call and at its
// recursive call although the calls pass closures and an updated array:
// only the arguments it names count, an array through its length. The
// loop body then runs under the precondition, without bounds checks.
func TestPreconditionThroughClosureAndArrayArguments(t *testing.T) {
	md, err := elaborateText(t, `module t::fused where
  total fn scaled (s : Int -> Int) (xs : Array Int) : Array Int
    = let n = array_len xs in scaledLoop s xs n (array_new n 0) 0

  total fn scaledLoop (s : Int -> Int) (xs : Array Int) (n : Int) (1 d : Array Int) (i : Int) : Array Int
    requires 0 ≤ i ∧ n ≤ len(xs) ∧ n ≤ len(d)
    decreases n - i
    = if n ≤ i then d else scaledLoop s xs n (array_set d i (s (array_get xs i))) (i + 1)
`)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	bodies := map[string]string{}
	for _, d := range out.Decls {
		if d.Body != nil {
			bodies[d.Name] = d.Body.String()
		}
	}
	if !strings.Contains(bodies["scaled"], "scaledLoop$spec s xs n") {
		t.Fatalf("entry does not call the specialized loop: %s", bodies["scaled"])
	}
	loop := bodies["scaledLoop$spec"]
	for _, want := range []string{"(scaledLoop$spec s xs n", ArrayGetUnchecked + " xs i", ArraySetInPlaceUnchecked + " d i"} {
		if !strings.Contains(loop, want) {
			t.Fatalf("want %q in %s", want, loop)
		}
	}
}

// A call of a closure known where it is made runs the closure's body; a
// function whose closure parameter only reaches applications is cloned
// for the constructor it is passed, taking the constructor's fields; a
// closure that escapes keeps its constructor.
func TestKnownClosuresAreSpecialized(t *testing.T) {
	md, err := elaborateText(t, `module t::known where
  total fn twice (f : Int -> Int) (x : Int) : Int
    = f (f x)

  total fn keep (f : Int -> Int) : Int -> Int
    = f

  total fn main (n : Int) : Int
    = let k = 5 in twice (fn (y : Int) => y + k) n + (keep (fn (y : Int) => y * 2)) n
`)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := Defunctionalize(md)
	if err != nil {
		t.Fatal(err)
	}
	out, clones := SpecializeKnownClosures(out)
	if clones != 1 {
		t.Fatalf("%d clones, want 1 (twice for its closure)", clones)
	}
	bodies := map[string]*Decl{}
	for i := range out.Decls {
		bodies[out.Decls[i].Name] = &out.Decls[i]
	}
	clone := bodies["twice%k1"]
	if clone == nil || len(clone.Params) != 2 || strings.Contains(clone.Body.String(), "apply%") {
		t.Fatalf("twice is not specialized to its closure: %+v", clone)
	}
	main := bodies["main"].Body.String()
	if !strings.Contains(main, "twice%k1 k n") || !strings.Contains(main, "keep Clo%1") {
		t.Fatalf("main = %s", main)
	}
}

// A law proved by unfolding a function whose array update the mid-end
// makes in place still replays on the rewritten module: the in-place and
// unchecked variants mean their pure builtin in the logic (regression:
// the re-admission failed with "no application of sz to unfold", refusing
// in-place updates module-wide).
func TestInPlaceRewriteKeepsProofs(t *testing.T) {
	md, err := elaborateText(t, `module t::ip where
  data B where
    Bx : (1 a : Array Int) -> Nat -> B

  total fn sz (b : B) : Nat
    = match b with
      | Bx a n => n

  total fn put (1 b : B) (x : Int) : B ! {alloc}
    = match b with
      | Bx a n => Bx (array_set a 0 x) (n + 1)

  theorem sz_put (b : B) (x : Int) : sz (put b x) = sz b + 1 := by { cases b }

  fn main : Int = sz (put (Bx (array_new 1 0) 0) 5)
`)
	if err != nil {
		t.Fatal(err)
	}
	input := NewPassInput(&md)
	out, artifact, changed, err := input.Run("inplace-update")
	if err != nil {
		t.Fatal(err)
	}
	if !changed || artifact.(map[string]any)["rewrites"] == uint64(0) {
		t.Fatalf("no in-place update: changed=%t, artifact=%v", changed, artifact)
	}
	if body := declNamed(out, "put").Body; !mentions(body, ArraySetInPlace) && !mentions(body, ArraySetInPlaceUnchecked) {
		t.Fatal("put does not update its array in place")
	}
	data := Encode(out)
	if err := Check(ir.Module{IR: ir.CORE, Hash: hash.Bytes(data), Data: data}); err != nil {
		t.Fatalf("the kernel refuses the in-place module: %v", err)
	}
}
