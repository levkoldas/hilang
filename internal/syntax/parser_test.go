package syntax

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"hilang/internal/hash"
)

// Every testdata module formats to source that parses to the same tree
// (comments included) and is a fixed point of the formatter.
func TestFormatRoundTripsTestdata(t *testing.T) {
	paths, err := filepath.Glob("../../testdata/*.hi")
	if err != nil {
		t.Fatal(err)
	}
	more, err := filepath.Glob("../../testdata/bootstrap/*.hi")
	if err != nil {
		t.Fatal(err)
	}
	paths = append(paths, more...)
	if len(paths) < 100 {
		t.Fatalf("found only %d testdata modules", len(paths))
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
