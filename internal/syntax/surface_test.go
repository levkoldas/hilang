package syntax

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

func mustParse(t *testing.T, src string) *File {
	t.Helper()
	f, err := Parse([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatalf("parse failed: %v\n%s", err, src)
	}
	return f
}

func declNamed(t *testing.T, f *File, name string) *Decl {
	t.Helper()
	for i := range f.Decls {
		if f.Decls[i].Name == name {
			return &f.Decls[i]
		}
	}
	t.Fatalf("no declaration %s", name)
	return nil
}

// The example module of specification.md §12.1, verbatim.
const specExample = `module example::search where

effect Counter { get : Nat; inc : () -> () }
effect NotFound { miss : () -> a }

data Vect (n : Nat) (a : Type) where
  Nil : Vect 0 a
  Cons : a -> 1 Vect n a -> Vect (n+1) a

total fn find (xs : 1 Vect n Int) (key : ω Int)
    : (Nat + Nat) ! {state<Counter>, exn<Nat>}
  decreases n
  = match xs with
    | Nil => throw 0
    | Cons y ys =>
        let c ← get
        inc ()
        if y ≡ key then pure (inl 0)
        else match find ys key with
          | inl i => pure (inl (i + 1))
          | inr e => throw (e + 1)
`

func TestSpecExampleParses(t *testing.T) {
	f := mustParse(t, specExample)
	vect := declNamed(t, f, "Vect")
	if len(vect.Binders) != 2 || vect.Binders[0].Name != "n" || vect.Binders[1].Name != "a" || len(vect.Ctors) != 2 {
		t.Fatalf("data telescope: %+v", vect)
	}
	nilType := vect.Ctors[0].Type
	if nilType.Kind != TypeName || len(nilType.Args) != 2 || nilType.Args[0].Kind != TypeLit || nilType.Args[0].Name != "0" {
		t.Fatalf("Vect 0 a: the 0 must be an index term, got %+v", nilType)
	}
	cons := vect.Ctors[1].Type // a -> (1 Vect n a -> Vect (n+1) a)
	tail := cons.Result
	if tail.Kind != TypeArrow || tail.Left.Kind != TypeMult || tail.Left.Mult != Linear {
		t.Fatalf("Cons: expected a linear domain, got %s", formatType(cons))
	}
	if idx := tail.Result.Args[0]; idx.Kind != TypeParen || idx.Result.Kind != TypeSum || idx.Result.Right.Kind != TypeLit {
		t.Fatalf("Vect (n+1) a: got %s", formatType(tail.Result))
	}

	find := declNamed(t, f, "find")
	if find.Binders[0].Type.Kind != TypeMult || find.Binders[0].Type.Mult != Linear ||
		find.Binders[1].Type.Kind != TypeMult || find.Binders[1].Type.Mult != Unrestricted {
		t.Fatalf("binder multiplicities: %s", formatBinders(find.Binders))
	}
	if find.Result == nil || find.Result.Kind != TypeComputation || len(find.Contracts) != 1 {
		t.Fatalf("result type on its own line: %+v", find)
	}
	m := find.Body
	if m.Kind != ExprMatch || len(m.Cases) != 2 {
		t.Fatalf("outer match: %+v", m)
	}
	block := m.Cases[1].Body
	if block.Kind != ExprBlock || len(block.Args) != 3 {
		t.Fatalf("arm body block: %s", formatInline(block))
	}
	if bind := block.Args[0]; bind.Kind != ExprBind || bind.Name != "c" {
		t.Fatalf("let ← statement: %+v", bind)
	}
	ifExpr := block.Args[2]
	if ifExpr.Kind != ExprIf || ifExpr.Then.Kind != ExprPure || ifExpr.Else.Kind != ExprMatch || len(ifExpr.Else.Cases) != 2 {
		t.Fatalf("if/else with nested match: %s", formatInline(ifExpr))
	}
}

func TestMatchArms(t *testing.T) {
	for _, tc := range []struct {
		src  string
		arms []int // arm counts of the matches, outermost first
	}{
		{"(match n with | 0 => 1 | x => x)", []int{2}},
		{"match n with | 0 => 1 | x => x", []int{2}},
		// `|` is still bitwise or inside brackets.
		{"match n with | 0 => (a | b) | x => x", []int{2}},
		// A nested match on its own lines keeps to its own arms.
		{"match a with\n        | 0 => match b with\n            | 1 => 2\n            | _ => 3\n        | _ => 4", []int{2, 2}},
		// One-line inner arms stop at the outer arms' column.
		{"match a with\n        | 0 => match b with | 1 => 2 | _ => 3\n        | _ => 4", []int{2, 2}},
	} {
		f := mustParse(t, "module t where\n  fn f (n : Int) (a : Int) (b : Int) : Int\n    = "+tc.src+"\n  fn g : Int = 0\n")
		e := declNamed(t, f, "f").Body
		for depth, want := range tc.arms {
			if e.Kind != ExprMatch || len(e.Cases) != want {
				t.Fatalf("%q: match %d has %+v, want %d arms", tc.src, depth, e, want)
			}
			e = e.Cases[0].Body
		}
		if len(f.Decls) != 2 {
			t.Fatalf("%q: the following declaration was swallowed", tc.src)
		}
	}
}

func TestMisalignedArmIsAnError(t *testing.T) {
	src := "module t where\n  fn f (n : Int) : Int\n    = match n with\n      | 0 => 1\n        | _ => 2\n"
	_, err := Parse([]byte(src), hash.Bytes([]byte(src)))
	errs := Errors(err)
	if len(errs) != 1 || errs[0].Message != "match arm is not aligned with the first arm" || errs[0].Line != 5 {
		t.Fatalf("got %v", err)
	}
}

func TestWildcardAndEmptyRow(t *testing.T) {
	f := mustParse(t, "module t where\n  fn f (n : Int) : Int ! ∅\n    = match n with\n      | _ => _x\n")
	d := declNamed(t, f, "f")
	if d.Result.Kind != TypeComputation || d.Result.Row.Kind != RowEmpty {
		t.Fatalf("∅ row: %s", formatType(d.Result))
	}
	arm := d.Body.Cases[0]
	if arm.Patterns[0].Kind != PatternWildcard || arm.Body.Kind != ExprIdent || arm.Body.Name != "_x" {
		t.Fatalf("wildcard arm: %+v", arm)
	}
}

func TestBlocks(t *testing.T) {
	f := mustParse(t, `module t where
  fn f (n : Int) : Int
    =
      let a = n + 1
      let b ← pure a; tick 1
      a + b
  fn g (n : Int) : Int = { let x = n; x }
  fn h (n : Int) : Int = let x = n in x
`)
	body := declNamed(t, f, "f").Body
	if body.Kind != ExprBlock || len(body.Args) != 4 {
		t.Fatalf("block: %s", formatInline(body))
	}
	if s := body.Args[0]; s.Kind != ExprLet || s.Body != nil {
		t.Fatalf("let statement: %+v", s)
	}
	if s := body.Args[1]; s.Kind != ExprBind || s.Value.Kind != ExprPure {
		t.Fatalf("bind statement: %+v", s)
	}
	if g := declNamed(t, f, "g").Body; g.Kind != ExprBlock || len(g.Args) != 2 {
		t.Fatalf("brace block: %+v", g)
	}
	if h := declNamed(t, f, "h").Body; h.Kind != ExprLet || h.Body == nil {
		t.Fatalf("let-in: %+v", h)
	}
	src := "module t where\n  fn f : Int\n    =\n      let a = 1\n"
	_, err := Parse([]byte(src), hash.Bytes([]byte(src)))
	if errs := Errors(err); len(errs) != 1 || errs[0].Message != "a block must end with an expression" {
		t.Fatalf("block ending in a let: %v", err)
	}
}

func TestWrappingOperators(t *testing.T) {
	f := mustParse(t, "module t where\n  fn f (a : Int) (b : Int) : Int = a +% b *% a -% b * 2\n")
	e := declNamed(t, f, "f").Body
	// ((a +% (b *% a)) -% (b * 2))
	if e.Kind != ExprOp || e.Name != "-%" || e.Fn.Name != "+%" || e.Fn.Args[0].Name != "*%" || e.Args[0].Name != "*" {
		t.Fatalf("got %s", formatInline(e))
	}
}

func TestParseRecoversAndReportsEveryError(t *testing.T) {
	src := `module m where
  fn a : Int = 1 + * 2
  fn b : Int = 2
  fn c : Int = match 1 with 0 => 1
  fn d : Int = 4
`
	f, err := Parse([]byte(src), hash.Bytes([]byte(src)))
	errs := Errors(err)
	if len(errs) != 2 {
		t.Fatalf("want 2 errors, got %v", err)
	}
	if errs[0].Line != 2 || errs[0].Column != 20 || errs[0].Expected[0] != "expression" ||
		errs[1].Line != 4 || errs[1].Column != 29 || errs[1].Expected[0] != `"|"` {
		t.Fatalf("errors: %v", err)
	}
	if s := errs[1].Span; string(f.Source[s.Lo:s.Hi]) != "0" {
		t.Fatalf("error span covers %q", f.Source[s.Lo:s.Hi])
	}
	if len(f.Decls) != 2 || f.Decls[0].Name != "b" || f.Decls[1].Name != "d" {
		t.Fatalf("recovered declarations: %+v", f.Decls)
	}
}

func TestFormulaTree(t *testing.T) {
	f := mustParse(t, `module t where
  fn f (xs : Arr) (n : {v : Int | 0 ≤ v ∧ len(xs) > v + 1 ⇒ ¬ p v}) : Int
    requires ∀ i < n, at xs i ≥ 0 && n ≠ 3
    = n
`)
	d := declNamed(t, f, "f")
	ref := d.Binders[1].Type.Pred
	// (0 ≤ v ∧ len(xs) > v + 1) ⇒ ¬(p v)
	if ref.Kind != FormulaBinary || ref.Op != "⇒" || ref.Args[0].Op != "∧" || ref.Args[1].Op != "¬" {
		t.Fatalf("refinement: %s", ref)
	}
	if gt := ref.Args[0].Args[1]; gt.Op != ">" || gt.Args[0].Kind != FormulaApp || gt.Args[0].Name != "len" || gt.Args[1].Op != "+" {
		t.Fatalf("comparison: %s", gt)
	}
	if app := ref.Args[1].Args[0]; app.Kind != FormulaApp || app.Name != "p" || len(app.Args) != 1 {
		t.Fatalf("predicate application: %s", app)
	}
	q := d.Contracts[0].Pred
	if q.Kind != FormulaQuant || q.Op != "∀" || q.BoundOp != "<" || q.Bound.Name != "n" || q.Args[0].Op != "∧" {
		t.Fatalf("quantifier: %s", q)
	}
	if got := q.String(); got != "∀ i < n, at(xs, i) ≥ 0 ∧ n ≠ 3" {
		t.Fatalf("canonical text %q", got)
	}
	if lo, hi := ref.Args[1].Span.Lo, ref.Args[1].Span.Hi; string(f.Source[lo:hi]) != "¬ p v" {
		t.Fatalf("span covers %q", f.Source[lo:hi])
	}
	src := "module t where\n  fn f (n : Int) : Int\n    requires 0 < n < 3\n    = n\n"
	if _, err := Parse([]byte(src), hash.Bytes([]byte(src))); len(Errors(err)) != 1 {
		t.Fatalf("chained comparison: %v", err)
	}
}

// A Float literal is a formula term of its own kind, kept as written.
func TestFormulaFloatLiteral(t *testing.T) {
	f := mustParse(t, `module t where
  fn f (x : {v : Float | 0.0 ≤ v ∧ v ≤ 1.5e3}) : Float
    requires -0.5 < x
    = x
`)
	d := declNamed(t, f, "f")
	ref := d.Binders[0].Type.Pred
	if lo := ref.Args[0].Args[0]; lo.Kind != FormulaFloat || lo.Name != "0.0" {
		t.Fatalf("lower bound: %s (%s)", lo, lo.Kind)
	}
	if hi := ref.Args[1].Args[1]; hi.Kind != FormulaFloat || hi.Name != "1.5e3" {
		t.Fatalf("upper bound: %s (%s)", hi, hi.Kind)
	}
	req := d.Contracts[0].Pred
	if neg := req.Args[0]; neg.Kind != FormulaUnary || neg.Op != "-" || neg.Args[0].Kind != FormulaFloat {
		t.Fatalf("negated literal: %s", neg)
	}
	if got := ref.String() + "; " + req.String(); got != "0.0 ≤ v ∧ v ≤ 1.5e3; -0.5 < x" {
		t.Fatalf("canonical text %q", got)
	}
}

func TestFormatterPreservesCommentsAndPrecedence(t *testing.T) {
	src := `/* header */
module t where

  /// Negates a sum.
  //! uses ring laws
  total fn neg (a : Int) (b : Int) : Int // trailing
    = -(a + b) - -a

  // before match
  total fn pick (n : Int) : Int
    = match n with
      // first arm
      | 0 => 1 /* inline */
      | _ => n
`
	want := `/* header */
module t where

    /// Negates a sum.
    //! uses ring laws
    total fn neg (a : Int) (b : Int) : Int // trailing
        = -(a + b) - -a

    // before match
    total fn pick (n : Int) : Int
        = match n with
            // first arm
            | 0 => 1 /* inline */
            | _ => n
`
	f := mustParse(t, src)
	got, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != want {
		t.Fatalf("formatted:\n%s\nwant:\n%s", got, want)
	}
	neg := declNamed(t, f, "neg").Body
	if neg.Fn.Kind != ExprUnary || neg.Fn.Value.Kind != ExprOp {
		t.Fatalf("-(a + b): %+v", neg.Fn)
	}
	if !strings.Contains(string(got), "-(a + b)") {
		t.Fatal("unary minus lost its parentheses")
	}
}

// A binder or result type on its own source line keeps its line, and each
// trailing comment stays a separate comment after its own code — also
// when several would otherwise land on one output line.
func TestFormatterKeepsTrailingCommentsApart(t *testing.T) {
	src := `module t where
  total fn f
      [Ord a]      // constraint
      (x : a)      // value
      : a          // result
    requires 0 ≤ 1 // pre
    = x
  total fn g (x : Int) : Int
    = let y = x // one
      y + 1 // two
`
	want := `module t where
    total fn f
            [Ord a] // constraint
            (x : a) // value
            : a // result
        requires 0 ≤ 1 // pre
        = x
`
	f := mustParse(t, src)
	got, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(got), want) {
		t.Fatalf("formatted:\n%s\nwant prefix:\n%s", got, want)
	}
	again := mustParse(t, string(got))
	if len(again.Comments) != len(f.Comments) {
		t.Fatalf("%d comments became %d:\n%s", len(f.Comments), len(again.Comments), got)
	}
	for i := range f.Comments {
		if again.Comments[i].Text != f.Comments[i].Text {
			t.Fatalf("comment %d: %q became %q", i, f.Comments[i].Text, again.Comments[i].Text)
		}
	}
	// Two trailing comments inside a type the formatter prints on one
	// line stay two comments.
	split := mustParse(t, "module t where\n  total fn h (p : Pair Int // a\n                        Bool) // b\n    : Int = 0\n")
	out, err := Format(split)
	if err != nil {
		t.Fatal(err)
	}
	if back := mustParse(t, string(out)); len(back.Comments) != 2 || back.Comments[0].Text != " a" || back.Comments[1].Text != " b" {
		t.Fatalf("the comments merged:\n%s", out)
	}
}

func TestMacroErrorsCarrySpans(t *testing.T) {
	src := "module t where\n  macro twice (x : Expr) = quote { unquote x + unquote x }\n  fn f : Int\n    = twice 1 2\n"
	f := mustParse(t, src)
	err := Expand(f, nil)
	errs := Errors(err)
	if len(errs) != 1 || errs[0].Line != 4 || errs[0].Column != 7 {
		t.Fatalf("got %v", err)
	}
	if s := errs[0].Span; string(f.Source[s.Lo:s.Hi]) != "twice 1 2" {
		t.Fatalf("span covers %q", f.Source[s.Lo:s.Hi])
	}
}

// An imported macro's free references to its own module are qualified by
// that module's path, so the use site's own names neither capture them
// nor are rejected; the use site's local macro shadows an imported one.
func TestImportedMacroReferencesItsModule(t *testing.T) {
	lib := mustParse(t, "module util::m where\n  fn helper (x : Int) : Int = x\n  macro twice (e : Expr) = helper e + helper e\n")
	imported := map[string]Macro{}
	for _, m := range ModuleMacros(lib) {
		imported["U::"+m.Decl.Name] = m
	}
	f := mustParse(t, "module app where\n  fn g (helper : Int) : Int = U::twice helper\n")
	if err := Expand(f, imported); err != nil {
		t.Fatal(err)
	}
	body := f.Decls[0].Body
	if body.Kind != ExprOp || body.Fn.Fn.Name != "util::m::helper" || body.Fn.Args[0].Name != "helper" {
		t.Fatalf("U::twice helper = %+v", body)
	}
	f = mustParse(t, "module app where\n  macro twice (e : Expr) = e\n  fn g : Int = twice 3\n")
	imported["twice"] = imported["U::twice"]
	if err := Expand(f, imported); err != nil || f.Decls[0].Body.Kind != ExprLit {
		t.Fatalf("local macro did not shadow the imported one: %v %+v", err, f.Decls[0].Body)
	}
}

// Layout forms in every position format to source that reparses to the
// same tree, and formatting is a fixed point.
func TestFormatRoundTripsLayoutForms(t *testing.T) {
	const src = `module t where
  effect E { ask : Int -> Int }
  handler h : E where
    op ask x =>
      let y = x + 1
      resume k y
  handler st (s : Int) (t : Int) : E where
    op ask x => (resume k s with s + x, t) + 1
  fn f (n : Int) : Int
    = if n ≤ 0 then
        let a = 1 // one
        a + 2
      else
        -(n + 1) - - n
  fn g (n : Int) : Int
    = let v =
        let q = n
        q * 2
      in v + (match n with | -1 => 0 | Some (Pair a b) => a | "s" => 2 | _ => 3)
  fn k (n : Int) : Int
    = twice (fn (y : Int) =>
        /* blk */
        let z = y
        z) 1
  fn r (n : Int) : Int
    = region q where
        let u = drop q
        n
  fn s (n : Int) : Int
    = atomic { let x = n; x + 1 } + borrow v in { n }
  fn w (a : Int) : Int = a.1 + (f a).x - f a.y
  theorem t1 (x : Int) : x + 0 = x := by { omega }
  fn m (n : Int) : Int
    requires n ≥ 0 ∧ (n < 10 ∨ n = 20)
    = handle h with perform ask(n)
  fn p (n : Int) : Int
    = handle st n 0 with perform ask(n) + perform ask(1)
  effect Reader (R : Type) { look : R }
  handler flag : Reader Bool where
    op look => resume k true
  fn q (n : Int) : Int
    = handle flag with if perform look then perform E.ask(n) else 0
  data Void where {}
  fn sel (b : Bool) (n : Int) : Int
    = match (if b then n else 0) with
      | 0 => 1
      | _ => match (let m = n in m) with
        | _ => 2
  fn arm (r : Int) : Int
    = match r with
      | 0 => 0
      | n => let s = n + 1 in (match s with
                                 | 1 => s
                                 | _ => if (let c = s in c > 2) then 3 else 4)
`
	f := mustParse(t, src)
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	g := mustParse(t, string(out))
	if d := TreeDiff(f, g); d != "" {
		t.Fatalf("tree changed at %s:\n%s", d, out)
	}
	again, err := Format(g)
	if err != nil {
		t.Fatal(err)
	}
	if string(again) != string(out) {
		t.Fatalf("not idempotent:\n%s\n---\n%s", out, again)
	}
}

const phase2Source = `module t where
  structure Point (a : Type) where
    x : a
    y : a

  class Eq (a : Type) where
    eq : a -> a -> Bool

  /// Equality on Int.
  instance eqInt : Eq Int where
    eq x y = x ≡ y

  instance {a : Type} [e : Eq a] : Eq (Point a) where
    eq p q =
      let same = eq p.x q.x
      same

  mutual
    total fn even (n : Nat) : Bool
      = if n = 0 then true else odd (n - 1)
    // odd is defined with even
    total fn odd (n : Nat) : Bool
      = if n = 0 then false else even (n - 1)
  end

  fn origin : Point Int = { x := 0, y := (f 1).2 }
  fn mk : Point Int = Point.mk 1 2
  fn sum (p : Point Int) : Int = p.x + p.1 + g p.y
`

func TestPhaseTwoDeclarations(t *testing.T) {
	f := mustParse(t, phase2Source)
	point := declNamed(t, f, "Point")
	if point.Kind != DeclStructure || len(point.Binders) != 1 || len(point.Fields) != 2 || point.Fields[1].Name != "y" {
		t.Fatalf("structure: %+v", point)
	}
	if eq := declNamed(t, f, "Eq"); eq.Kind != DeclClass || len(eq.Fields) != 1 || eq.Fields[0].Type.Kind != TypeArrow {
		t.Fatalf("class: %+v", eq)
	}
	named := declNamed(t, f, "eqInt")
	if named.Kind != DeclInstance || formatType(named.Result) != "Eq Int" || len(named.Clauses) != 1 ||
		named.Clauses[0].Name != "eq" || len(named.Clauses[0].Patterns) != 2 || len(named.Docs) != 1 {
		t.Fatalf("named instance: %+v", named)
	}
	anon := f.Decls[3]
	if anon.Kind != DeclInstance || anon.Name != "" || len(anon.Binders) != 2 || anon.Binders[1].Kind != BinderInstance ||
		anon.Clauses[0].Body.Kind != ExprBlock {
		t.Fatalf("anonymous instance: %+v", anon)
	}
	mutual := f.Decls[4]
	if mutual.Kind != DeclMutual || len(mutual.Where) != 2 || mutual.Where[0].Name != "even" || mutual.Where[1].Name != "odd" {
		t.Fatalf("mutual block: %+v", mutual)
	}
	rec := declNamed(t, f, "origin").Body
	if rec.Kind != ExprRecord || len(rec.Inits) != 2 || rec.Inits[1].Name != "y" ||
		rec.Inits[1].Value.Kind != ExprField || rec.Inits[1].Value.Name != "2" || rec.Inits[1].Value.Value.Kind != ExprApp {
		t.Fatalf("record: %+v", rec)
	}
	// Field access binds tighter than application.
	if mk := declNamed(t, f, "mk").Body; mk.Kind != ExprApp || mk.Fn.Kind != ExprField || mk.Fn.Name != "mk" || len(mk.Args) != 2 {
		t.Fatalf("Point.mk 1 2: %s", formatInline(mk))
	}
	sum := declNamed(t, f, "sum").Body // (p.x + p.1) + g p.y
	if app := sum.Args[0]; app.Kind != ExprApp || app.Args[0].Kind != ExprField || app.Args[0].Name != "y" {
		t.Fatalf("g p.y: %s", formatInline(sum))
	}
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	g := mustParse(t, string(out))
	if d := TreeDiff(f, g); d != "" {
		t.Fatalf("tree changed at %s:\n%s", d, out)
	}
	if again, _ := Format(g); string(again) != string(out) {
		t.Fatalf("not idempotent:\n%s", again)
	}
	src := "module t where\n  mutual\n    fn a : Int = 1\n"
	if _, err := Parse([]byte(src), hash.Bytes([]byte(src))); len(Errors(err)) != 1 || !strings.Contains(err.Error(), `"end"`) {
		t.Fatalf("unterminated mutual: %v", err)
	}
}

// A class may extend superclasses and define default methods, written
// like an instance's method definitions.
func TestClassSuperclassesAndDefaults(t *testing.T) {
	const src = "module t where\n  class Ord (a : Type) extends Eq a, Show a where\n    le : a -> a -> Bool\n    lt : a -> a -> Bool\n    lt x y = le x y\n"
	f := mustParse(t, src)
	ord := declNamed(t, f, "Ord")
	if len(ord.Extends) != 2 || formatType(&ord.Extends[0]) != "Eq a" || formatType(&ord.Extends[1]) != "Show a" {
		t.Fatalf("superclasses: %+v", ord.Extends)
	}
	if len(ord.Fields) != 2 || len(ord.Clauses) != 1 || ord.Clauses[0].Name != "lt" || len(ord.Clauses[0].Patterns) != 2 {
		t.Fatalf("methods and defaults: %+v %+v", ord.Fields, ord.Clauses)
	}
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if d := TreeDiff(f, mustParse(t, string(out))); d != "" {
		t.Fatalf("tree changed at %s:\n%s", d, out)
	}
}

// An attribute written on the declaration's line starts the declaration:
// a following line right of it continues the declaration.
func TestAttributeOnDeclarationLine(t *testing.T) {
	f := mustParse(t, "module m where\n    @[property] total fn f (a : Int) : Bool\n        = a = a\n")
	if d := declNamed(t, f, "f"); len(d.Attributes) != 1 || d.Body == nil {
		t.Fatalf("declaration: %+v", d)
	}
}

// Sorts are expressions: `Type`, `Type 1`, `Prop` and `SProp` parse as
// ExprType in expression position and format back as written.
func TestSortsInExpressionPosition(t *testing.T) {
	const src = "module t where\n  fn bad : Type = Type\n  fn up : Type 2 = Type 1\n  fn p : Type = Prop\n  fn s : Type = id (Type 1) SProp\n"
	f := mustParse(t, src)
	for name, want := range map[string]TypeKind{"bad": TypeUniverse, "up": TypeUniverse, "p": TypeProp} {
		b := declNamed(t, f, name).Body
		if b.Kind != ExprType || b.Type == nil || b.Type.Kind != want {
			t.Fatalf("%s body: %+v", name, b)
		}
	}
	if u := declNamed(t, f, "up").Body.Type.Universe; u != 1 {
		t.Fatalf("universe level %d, want 1", u)
	}
	args := declNamed(t, f, "s").Body.Args
	if len(args) != 2 || args[0].Kind != ExprType || args[1].Kind != ExprType || args[1].Type.Kind != TypeSProp {
		t.Fatalf("sort arguments: %+v", args)
	}
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "id (Type 1) SProp") || !strings.Contains(string(out), "= Type 1") {
		t.Fatalf("formatted:\n%s", out)
	}
	again, err := Format(mustParse(t, string(out)))
	if err != nil || string(again) != string(out) {
		t.Fatalf("formatting is not idempotent: %v\n%s", err, again)
	}
}

// `∀ a (b : K). T` is a type and `@T` an explicit type argument; an
// attribute `@[…]` is neither. Both format back as written.
func TestForallAndTypeArguments(t *testing.T) {
	const src = "module t where\n  fn apply (f : ∀ a (n : Nat). a -> a) : Int = f @Int @1 (g @(List Int) 2)\n  @[inline]\n  fn h : Int = 0\n"
	f := mustParse(t, src)
	d := declNamed(t, f, "apply")
	ft := d.Binders[0].Type
	if ft.Kind != TypeForall || len(ft.Binders) != 2 || ft.Binders[0].Kind != BinderImplicit || ft.Binders[0].Mult != Erased || ft.Binders[1].Type.Name != "Nat" {
		t.Fatalf("∀ type: %+v", ft)
	}
	args := d.Body.Args
	if len(args) != 3 || args[0].Kind != ExprTypeArg || args[0].Type.Name != "Int" || args[1].Kind != ExprTypeArg || args[2].Args[0].Kind != ExprTypeArg {
		t.Fatalf("arguments: %+v", args)
	}
	if h := declNamed(t, f, "h"); len(h.Attributes) != 1 {
		t.Fatalf("the attribute was read as a type argument: %+v", h)
	}
	out, err := Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "(f : ∀ a (n : Nat). a -> a)") || !strings.Contains(string(out), "f @Int @1 (g @(List Int) 2)") {
		t.Fatalf("formatted:\n%s", out)
	}
	again, err := Format(mustParse(t, string(out)))
	if err != nil || string(again) != string(out) {
		t.Fatalf("formatting is not idempotent: %v\n%s", err, again)
	}
}
