package syntax

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"hilang/internal/hash"
)

// Every testdata and standard library module formats to source that
// parses to the same tree (comments included) and is a fixed point of the
// formatter.
func TestFormatRoundTripsTestdataAndStd(t *testing.T) {
	var paths []string
	for _, glob := range []string{"../../testdata/*.hi", "../../testdata/bootstrap/*.hi", "../../std/*.hi"} {
		more, err := filepath.Glob(glob)
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, more...)
	}
	if len(paths) < 150 {
		t.Fatalf("found only %d testdata and std modules", len(paths))
	}
	for _, path := range paths {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		f, err := Parse(src, hash.Bytes(src))
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		formatted, err := Format(f)
		if err != nil {
			t.Fatalf("%s: format: %v", path, err)
		}
		second, err := Parse(formatted, hash.Bytes(formatted))
		if err != nil {
			t.Fatalf("%s: formatted source does not parse: %v\n%s", path, err, formatted)
		}
		if d := TreeDiff(f, second); d != "" {
			t.Fatalf("%s: formatting changed the tree at %s\n%s", path, d, formatted)
		}
		again, err := Format(second)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(formatted, again) {
			t.Fatalf("%s: formatting is not idempotent:\n%s\n---\n%s", path, formatted, again)
		}
	}
}

// String literals spelling keywords or operators are literals, not syntax.
func TestKeywordTextInStringLiteral(t *testing.T) {
	for _, w := range []string{"drop", "match", "let", "-", "with"} {
		src := []byte("module t where\n  total fn r : String = \"" + w + "\"\n")
		f, err := Parse(src, hash.Bytes(src))
		if err != nil {
			t.Fatalf("%q: %v", w, err)
		}
		var body *Expr
		for _, d := range f.Decls {
			if d.Name == "r" {
				body = d.Body
			}
		}
		if body == nil || body.Kind != ExprLit {
			t.Fatalf("%q did not parse as a literal: %+v", w, body)
		}
	}
}

func TestLexerSymbolPrecedenceAndPositions(t *testing.T) {
	src := []byte(":::= => -> || | ** * && & << < ≠ ≤")
	tokens, err := Lex(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	var symbols []string
	for _, tok := range tokens {
		if tok.Kind == TokSymbol {
			symbols = append(symbols, tok.Text)
			if tok.Line != 1 || tok.Column != int(tok.Span.Lo)+1 || string(src[tok.Span.Lo:tok.Span.Hi]) != tok.Text {
				t.Fatalf("unexpected position for symbol %+v", tok)
			}
		}
	}
	want := []string{"::", ":=", "=>", "->", "||", "|", "**", "*", "&&", "&", "<<", "<", "≠", "≤"}
	if !slices.Equal(symbols, want) {
		t.Fatalf("symbols = %q, want %q", symbols, want)
	}
}

func TestLexerKeepsQuotedTextAcrossEscapeBoundary(t *testing.T) {
	src := []byte(`café "café" "prefix \uD83D\uDE00 suffix" 'é'`)
	toks, err := Lex(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	clear(src)
	var text []string
	for _, tok := range toks {
		if tok.Kind != TokNewline {
			text = append(text, tok.Text)
		}
	}
	if want := []string{"café", "café", "prefix 😀 suffix", "é"}; !slices.Equal(text, want) {
		t.Fatalf("token text = %q, want %q", text, want)
	}
}

func TestQualifiedIdentifierKeepsRuneColumnsAndByteSpans(t *testing.T) {
	src := []byte("a::δ٢::cafe\u0301!? x::9")
	const normalized = "a::δ٢::café!? x::9"
	file := hash.Bytes(src)
	tokens, err := Lex(src, file)
	if err != nil {
		t.Fatal(err)
	}
	want := []struct {
		kind TokenKind
		text string
		col  int
	}{
		{TokQIdent, "a::δ٢::café!?", 1},
		{TokIdent, "x", 15},
		{TokSymbol, "::", 16},
		{TokInt, "9", 18},
	}
	if len(tokens) != len(want)+1 || tokens[len(want)].Kind != TokNewline {
		t.Fatalf("unexpected token stream: %+v", tokens)
	}
	for i, w := range want {
		tok := tokens[i]
		if tok.Kind != w.kind || tok.Text != w.text || tok.Line != 1 || tok.Column != w.col ||
			tok.Span.File != file || normalized[tok.Span.Lo:tok.Span.Hi] != w.text {
			t.Fatalf("token %d: %+v, want %v", i, tok, w)
		}
	}
}

func TestParsedNamesAreIndependentOfMutableSource(t *testing.T) {
	src := []byte("module frontend where\n  total fn example : String = \"text\"\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	clear(f.Source)
	if f.Module != "frontend" || len(f.Decls) != 1 || f.Decls[0].Name != "example" {
		t.Fatalf("mutating File.Source changed the parsed names: %q, %+v", f.Module, f.Decls)
	}
}

// The lexer resumes after an error, so one run reports every lexical and
// delimiter error in source order.
func TestLexerReportsEveryError(t *testing.T) {
	type want struct {
		message string
		offset  int
	}
	for _, tc := range []struct {
		src  string
		want []want
	}{
		{")", []want{{"unmatched closing delimiter )", 0}}},
		{") $", []want{{"unmatched closing delimiter )", 0}, {`unexpected character "$"`, 2}}},
		{"(]", []want{{"closing delimiter ] does not match ( at 1:1", 1}}},
		{"f (x", []want{{"unclosed delimiter (", 2}}},
		{"data D where\nX : D", []want{{"expected an indented block after 'where'", 13}}},
		{"module m where\nfn $ \"open\nx", []want{{`unexpected character "$"`, 18}, {"unterminated literal", 20}}},
	} {
		src := []byte(tc.src)
		_, err := Lex(src, hash.Bytes(src))
		got := Errors(err)
		if len(got) != len(tc.want) {
			t.Fatalf("Lex(%q) = %v, want %d errors", src, err, len(tc.want))
		}
		for i, w := range tc.want {
			if got[i].Message != w.message || got[i].Offset != w.offset {
				t.Fatalf("Lex(%q) error %d = %q at %d, want %q at %d", src, i, got[i].Message, got[i].Offset, w.message, w.offset)
			}
		}
	}
}

func TestNormalizationPreservesOwnershipAndUnicode(t *testing.T) {
	for _, tc := range []struct{ src, want string }{
		{"module example", "module example"},
		{"cafe\u0301", "café"},
		{"// ASCII \u1100\u1161\u11a8 e\u0301\n", "// ASCII 각 é\n"},
	} {
		src := []byte(tc.src)
		got, err := Normalize(src)
		clear(src)
		if err != nil || string(got) != tc.want {
			t.Fatalf("Normalize(%q) got %q, %v; want %q", tc.src, got, err, tc.want)
		}
	}
}

// Instance binders are named or anonymous; a bracket after the result type
// is still the declaration's grade.
func TestInstanceBinders(t *testing.T) {
	src := []byte("module t where\n  fn f [Ord a] [e : Eq a] (x : a) : Int = 1\n  fn g (x : Int) : Int [n] = x\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	bs := f.Decls[0].Binders
	if len(bs) != 3 || bs[0].Kind != BinderInstance || bs[0].Name != "" || bs[0].Type.Name != "Ord" || len(bs[0].Type.Args) != 1 ||
		bs[1].Kind != BinderInstance || bs[1].Name != "e" || bs[2].Kind != BinderExplicit {
		t.Fatalf("binders of f: %+v", bs)
	}
	if g := f.Decls[1]; len(g.Binders) != 1 || g.Grade == nil && g.Result.Kind != TypeGraded {
		t.Fatalf("g: binders %+v, result %+v", g.Binders, g.Result)
	}
}

// A telescope's binders may each start a continuation line; a line at the
// declaration's column starts the next declaration.
func TestTelescopeContinuationLines(t *testing.T) {
	src := []byte("module t where\n  fn f\n      {a : Type}\n      [Ord a]\n      (x : a)\n      : a\n    = x\n  fn g (y : Int) : Int = y\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	if len(f.Decls) != 2 || len(f.Decls[0].Binders) != 3 || f.Decls[0].Result == nil || f.Decls[0].Body == nil || f.Decls[1].Name != "g" {
		t.Fatalf("decls: %+v", f.Decls)
	}
	// Inside brackets an application continues only right of its head.
	src = []byte("module t where\n  effect E {\n    get : Nat\n    put : Nat -> ()\n  }\n  fn h (p : Pair Int\n             Bool) : Int = 0\n")
	if f, err = Parse(src, hash.Bytes(src)); err != nil {
		t.Fatal(err)
	}
	if ops := f.Decls[0].Ops; len(ops) != 2 || len(ops[0].Type.Args) != 0 {
		t.Fatalf("ops: %+v", ops)
	}
	if p := f.Decls[1].Binders[0].Type; p.Name != "Pair" || len(p.Args) != 2 {
		t.Fatalf("p : %+v", p)
	}
}

// A law is a theorem with the law attribute; there is no law keyword.
func TestLawIsAnAttribute(t *testing.T) {
	src := []byte("module t where\n  @[law] theorem z (x : Int) : x + 0 = x := by { omega }\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil || f.Decls[0].Kind != DeclTheorem || f.Decls[0].Attributes[0].Name != "law" {
		t.Fatalf("%v: %+v", err, f)
	}
	src = []byte("module t where\n  law z (x : Int) : x + 0 = x := by { omega }\n")
	if _, err := Parse(src, hash.Bytes(src)); err == nil {
		t.Fatal("a law declaration keyword parsed")
	}
}

// A declaration begins with an attribute, a modifier of fn or a
// declaration keyword. Any other token is one syntax error listing those,
// and parsing resumes at the next declaration.
func TestUnknownDeclarationStartIsASyntaxError(t *testing.T) {
	for _, text := range []string{
		"let u = 1 in u", "region r", "target t", "feature f { a : Int }",
		"synthesize f (x : Int) : Int = x", "u = 1", `"fn"`, "end",
	} {
		src := []byte("module t where\n  " + text + "\n  fn g : Int = 1\n")
		f, err := Parse(src, hash.Bytes(src))
		errs := Errors(err)
		if len(errs) != 1 || errs[0].Line != 2 || errs[0].Column != 3 ||
			!slices.Contains(errs[0].Expected, "fn") || !slices.Contains(errs[0].Expected, "structure") {
			t.Fatalf("%s: %v", text, err)
		}
		if len(f.Decls) != 1 || f.Decls[0].Name != "g" {
			t.Fatalf("%s: declarations %+v", text, f.Decls)
		}
	}
}

// A protocol declares only its roles, each with a session type, separated
// by `;` or line breaks.
func TestProtocolDeclaresRoles(t *testing.T) {
	src := []byte("module t where\n  protocol P {\n    a : !Int.end;\n    b : ?Int.end\n  }\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	if fs := f.Decls[0].Fields; len(fs) != 2 || fs[0].Name != "a" || fs[1].Session == nil || fs[1].Type != nil {
		t.Fatalf("roles %+v", fs)
	}
	for _, text := range []string{"protocol P", "protocol P {}", "protocol P (x : Int) { a : end }", "protocol P { a : end } = 1"} {
		src := []byte("module t where\n  " + text + "\n")
		if _, err := Parse(src, hash.Bytes(src)); err == nil {
			t.Fatalf("%s parsed", text)
		}
	}
}

// Subscript digits continue a name, so `⌈log₂ n⌉` and `x₁` lex as names.
func TestSubscriptDigitsInNames(t *testing.T) {
	src := []byte("module t where\n  fn f (x₁ : Int) : Int\n    stack ≤ 1 + ⌈log₂(x₁)⌉\n    = x₁\n")
	f, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	if b := f.Decls[0].Binders; len(b) != 1 || b[0].Name != "x₁" {
		t.Fatalf("binders %+v", b)
	}
}
