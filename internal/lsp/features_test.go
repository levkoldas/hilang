package lsp

import (
	"errors"
	"net"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"hilang/internal/hash"
	"hilang/internal/syntax"
)

const editModule = `module app::edit where
  total fn add (a : Int) (b : Int) : Int = a + b

  total fn calc (count : Int) (delta : Int) : Int
    = let doubled = add count count in doubled + delta
`

// opened starts a session with the document at uri open and analyzed.
func opened(t *testing.T, opt Options, init map[string]any, uri, text string) *session {
	t.Helper()
	opt.Debounce = 5 * time.Millisecond
	s := startSession(t, opt)
	s.request("initialize", init)
	s.open(uri, text)
	s.await("textDocument/publishDiagnostics")
	return s
}

func change(s *session, uri string, version int, changes ...map[string]any) {
	s.notifyServer("textDocument/didChange", map[string]any{
		"textDocument":   map[string]any{"uri": uri, "version": version},
		"contentChanges": changes,
	})
}

func rng(l0, c0, l1, c1 int) map[string]any {
	return map[string]any{"start": map[string]any{"line": l0, "character": c0}, "end": map[string]any{"line": l1, "character": c1}}
}

type item struct {
	Label, SortText, Detail string
	Start                   float64
}

func completionItems(t *testing.T, result any) map[string]item {
	t.Helper()
	out := map[string]item{}
	for _, raw := range result.(map[string]any)["items"].([]any) {
		m := raw.(map[string]any)
		it := item{Label: m["label"].(string), SortText: m["sortText"].(string)}
		if d, ok := m["detail"].(string); ok {
			it.Detail = d
		}
		it.Start = m["textEdit"].(map[string]any)["range"].(map[string]any)["start"].(map[string]any)["character"].(float64)
		out[it.Label] = it
	}
	return out
}

// Completion follows the position: the binders in scope there, filtered
// by the identifier typed so far, also while the text does not elaborate.
func TestCompletionFollowsPositionAndPrefix(t *testing.T) {
	const uri = "file:///tmp/edit.hi"
	s := opened(t, Options{}, map[string]any{}, uri, editModule)

	// At the start of add's body: add's parameters, not calc's.
	line, col := find(t, editModule, "a + b", 0, 0)
	items := completionItems(t, s.request("textDocument/completion", at(uri, line, col)))
	for _, want := range []string{"a", "b", "add", "calc", "let"} {
		if _, ok := items[want]; !ok {
			t.Fatalf("no %q in %v", want, items)
		}
	}
	for _, unwanted := range []string{"count", "delta", "doubled"} {
		if _, ok := items[unwanted]; ok {
			t.Fatalf("%q offered outside its scope", unwanted)
		}
	}
	if items["a"].Detail != "Int" || items["a"].SortText >= items["add"].SortText || items["add"].SortText >= items["let"].SortText {
		t.Fatalf("locals, declarations and keywords out of order: %+v %+v %+v", items["a"], items["add"], items["let"])
	}

	// Typing `de` at the end of calc: the text no longer elaborates.
	text := strings.Replace(editModule, "doubled + delta", "doubled + de", 1)
	change(s, uri, 2, map[string]any{"text": text})
	if diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any); len(diags) == 0 {
		t.Fatal("the unknown name de is not reported")
	}
	line, col = find(t, text, "+ de", 0, 4)
	items = completionItems(t, s.request("textDocument/completion", at(uri, line, col)))
	if it, ok := items["delta"]; !ok || it.Start != float64(col-2) {
		t.Fatalf("delta not offered over the typed prefix: %v", items)
	}
	for label := range items {
		if !fuzzyMatch(label, "de") {
			t.Fatalf("%q does not match the prefix de", label)
		}
	}
	if _, ok := items["decreases"]; !ok {
		t.Fatalf("keywords matching de are missing: %v", items)
	}
	s.close()
}

// After `module::`, the names the module declares.
func TestCompletionOfQualifiedNames(t *testing.T) {
	root, uri := workspace(t)
	s := opened(t, Options{Root: root}, map[string]any{}, uri, mainModule)
	line, col := find(t, mainModule, "util::math::double", 0, len("util::math::d"))
	items := completionItems(t, s.request("textDocument/completion", at(uri, line, col)))
	it, ok := items["double"]
	if !ok || !strings.Contains(it.Detail, "fn util::math::double (n : Int) : Int") || it.Start != float64(col-1) {
		t.Fatalf("util::math::d completes to %v", items)
	}
	s.close()
}

func TestSignatureHelpTracksTheArgument(t *testing.T) {
	const uri = "file:///tmp/edit.hi"
	s := opened(t, Options{}, map[string]any{}, uri, editModule)
	for _, tc := range []struct {
		plus   int
		active float64
	}{{1, 0}, {len("count "), 1}} {
		line, col := find(t, editModule, "count count", 0, tc.plus)
		res := s.request("textDocument/signatureHelp", at(uri, line, col)).(map[string]any)
		sig := res["signatures"].([]any)[0].(map[string]any)
		if sig["label"] != "fn add (a : Int) (b : Int) : Int" || res["activeParameter"] != tc.active {
			t.Fatalf("signature help at +%d: %v", tc.plus, res)
		}
		params := sig["parameters"].([]any)
		if len(params) != 2 || params[1].(map[string]any)["label"].([]any)[0] != 17.0 {
			t.Fatalf("parameter labels: %v", params)
		}
	}
	// Outside any application: none.
	if res := s.request("textDocument/signatureHelp", at(uri, 0, 3)); res != nil {
		t.Fatalf("signature help in the module header: %v", res)
	}
	s.close()
}

func applyEdits(t *testing.T, text string, raw []any) string {
	t.Helper()
	type edit struct {
		lo, hi int
		text   string
	}
	var edits []edit
	for _, e := range raw {
		m := e.(map[string]any)
		r := m["range"].(map[string]any)
		pos := func(p any) int {
			pm := p.(map[string]any)
			return positionOffset(text, position{Line: int(pm["line"].(float64)), Character: int(pm["character"].(float64))})
		}
		edits = append(edits, edit{pos(r["start"]), pos(r["end"]), m["newText"].(string)})
	}
	sort.Slice(edits, func(i, j int) bool { return edits[i].lo > edits[j].lo })
	for i, e := range edits {
		if i > 0 && e.hi > edits[i-1].lo {
			t.Fatalf("overlapping edits: %v", raw)
		}
		text = text[:e.lo] + e.text + text[e.hi:]
	}
	return text
}

func TestRenameFollowsReferencesAndRefusesCapture(t *testing.T) {
	const uri = "file:///tmp/edit.hi"
	s := opened(t, Options{}, map[string]any{}, uri, editModule)
	renamed := func(needle string, plus int, name string) (string, map[string]any) {
		line, col := find(t, editModule, needle, 0, plus)
		p := at(uri, line, col)
		p["newName"] = name
		res, e := s.call("textDocument/rename", p)
		if e != nil {
			return "", e
		}
		return applyEdits(t, editModule, res.(map[string]any)["changes"].(map[string]any)[uri].([]any)), nil
	}
	if got, e := renamed("doubled +", 0, "twice"); e != nil || got != strings.ReplaceAll(editModule, "doubled", "twice") {
		t.Fatalf("rename doubled: %v\n%s", e, got)
	}
	if got, e := renamed("add count", 0, "plus"); e != nil || got != strings.ReplaceAll(editModule, "add", "plus") {
		t.Fatalf("rename add: %v\n%s", e, got)
	}
	// The value of the let is outside its scope: renaming count to
	// doubled changes nothing a name refers to.
	if got, e := renamed("count :", 0, "doubled"); e != nil || !strings.Contains(got, "let doubled = add doubled doubled in") {
		t.Fatalf("rename count to doubled: %v\n%s", e, got)
	}
	for _, tc := range []struct{ needle, name, why string }{
		{"count :", "delta", "already bound"},
		{"doubled +", "delta", "would capture the delta"},
		{"delta :", "doubled", "would capture the use of delta"},
		{"add (", "calc", "already declared"},
		{"add (", "let", "not an identifier"},
	} {
		if _, e := renamed(tc.needle, 0, tc.name); e == nil || !strings.Contains(e["message"].(string), tc.why) {
			t.Fatalf("rename %q to %s: %v, want %q", tc.needle, tc.name, e, tc.why)
		}
	}
	line, col := find(t, editModule, "add count", 0, 1)
	prep := s.request("textDocument/prepareRename", at(uri, line, col)).(map[string]any)
	if prep["placeholder"] != "add" || prep["range"].(map[string]any)["start"].(map[string]any)["character"] != float64(col-1) {
		t.Fatalf("prepareRename: %v", prep)
	}
	s.close()
}

func TestRenameRefusesImportedSymbols(t *testing.T) {
	root, uri := workspace(t)
	s := opened(t, Options{Root: root}, map[string]any{}, uri, mainModule)
	line, col := find(t, mainModule, "double", 0, 1)
	if _, e := s.call("textDocument/prepareRename", at(uri, line, col)); e == nil || !strings.Contains(e["message"].(string), "math.hi") {
		t.Fatalf("prepareRename of an imported function: %v", e)
	}
	s.close()
}

func TestFormattingEditsOnlyTheChangedLines(t *testing.T) {
	const uri = "file:///tmp/fmt.hi"
	const text = "module app::fmt where\n" +
		"  total fn f (x : Int) : Int =    x+1\n" +
		"\n" +
		"  total fn g (y : Int) : Int =   y*2\n"
	f, err := syntax.Parse([]byte(text), hash.Bytes([]byte(text)))
	if err != nil {
		t.Fatal(err)
	}
	want, err := syntax.Format(f)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) == text {
		t.Fatal("the test text is already formatted")
	}
	s := opened(t, Options{}, map[string]any{}, uri, text)
	edits := s.request("textDocument/formatting", doc(uri)).([]any)
	if got := applyEdits(t, text, edits); got != string(want) {
		t.Fatalf("formatted:\n%s\nwant:\n%s", got, want)
	}
	// Formatting line 1 formats f as hifmt does and leaves g as it is.
	p := doc(uri)
	p["range"] = rng(1, 0, 1, 5)
	got := applyEdits(t, text, s.request("textDocument/rangeFormatting", p).([]any))
	lines, formatted := splitLines(text), splitLines(string(want))
	fEnd := slices.IndexFunc(formatted, func(l string) bool { return strings.Contains(l, "fn g") }) - 1 // the blank line
	if got != strings.Join(formatted[:fEnd], "")+lines[2]+lines[3] {
		t.Fatalf("range formatting of line 1:\n%s", got)
	}
	// A text that does not parse is not formatted.
	change(s, uri, 2, map[string]any{"text": "module app::fmt where\n  total fn f : Int = 1 +\n"})
	s.await("textDocument/publishDiagnostics")
	if _, e := s.call("textDocument/formatting", doc(uri)); e == nil || !strings.Contains(e["message"].(string), "syntax errors") {
		t.Fatalf("formatting a text with syntax errors: %v", e)
	}
	s.close()
}

func TestWorkspaceSymbolsCoverUnopenedFiles(t *testing.T) {
	root, uri := workspace(t)
	s := opened(t, Options{}, map[string]any{"rootUri": pathURI(root)}, uri, mainModule)
	syms := s.request("workspace/symbol", map[string]any{"query": "doub"}).([]any)
	if len(syms) != 1 {
		t.Fatalf("symbols matching doub: %v", syms)
	}
	sym := syms[0].(map[string]any)
	loc := sym["location"].(map[string]any)
	if sym["name"] != "double" || sym["containerName"] != "util::math" || !strings.HasSuffix(loc["uri"].(string), "/my%20work/util/math.hi") ||
		loc["range"].(map[string]any)["start"].(map[string]any)["line"] != 2.0 {
		t.Fatalf("double: %v", sym)
	}
	syms = s.request("workspace/symbol", map[string]any{"query": "qd"}).([]any)
	if len(syms) != 1 || syms[0].(map[string]any)["name"] != "quad" || syms[0].(map[string]any)["location"].(map[string]any)["uri"] != uri {
		t.Fatalf("symbols matching qd: %v", syms)
	}
	s.close()
}

// decodeTokens turns relative semantic token data into absolute
// (line, column, type) triples.
func decodeTokens(data []any) [][3]int {
	var out [][3]int
	line, col := 0, 0
	for i := 0; i+4 < len(data); i += 5 {
		if dl := int(data[i].(float64)); dl > 0 {
			line, col = line+dl, int(data[i+1].(float64))
		} else {
			col += int(data[i+1].(float64))
		}
		out = append(out, [3]int{line, col, int(data[i+3].(float64))})
	}
	return out
}

func TestSemanticTokensOfARange(t *testing.T) {
	root, uri := workspace(t)
	s := opened(t, Options{Root: root}, map[string]any{}, uri, mainModule)
	full := decodeTokens(s.request("textDocument/semanticTokens/full", doc(uri)).(map[string]any)["data"].([]any))
	kLine, kCol := find(t, mainModule, "0 k", 0, 2)
	p := doc(uri)
	p["range"] = rng(kLine, 0, kLine+1, 0)
	part := decodeTokens(s.request("textDocument/semanticTokens/range", p).(map[string]any)["data"].([]any))
	var onLine [][3]int
	for _, tok := range full {
		if tok[0] == kLine {
			onLine = append(onLine, tok)
		}
	}
	if len(part) == 0 || !slices.Equal(part, onLine) {
		t.Fatalf("range tokens %v, want the line's %v", part, onLine)
	}
	if !slices.Contains(part, [3]int{kLine, kCol, tokGhost}) {
		t.Fatalf("k is not a ghost token in the range: %v", part)
	}
	s.close()
}

func TestCodeActionsCarryLintFixes(t *testing.T) {
	root, uri := workspace(t)
	s := opened(t, Options{Root: root}, map[string]any{}, uri, mainModule)
	kLine, kCol := find(t, mainModule, "0 k", 0, 2)
	p := doc(uri)
	p["range"] = rng(kLine, kCol, kLine, kCol)
	p["context"] = map[string]any{"diagnostics": []any{}}
	actions := s.request("textDocument/codeAction", p).([]any)
	var titles []string
	for _, a := range actions {
		titles = append(titles, a.(map[string]any)["title"].(string))
	}
	if len(actions) != 2 || titles[0] != "rename to _k (unused-binding)" || titles[1] != "Apply every lint fix" {
		t.Fatalf("code actions: %v", titles)
	}
	fix := actions[0].(map[string]any)
	got := applyEdits(t, mainModule, fix["edit"].(map[string]any)["changes"].(map[string]any)[uri].([]any))
	if !strings.Contains(got, "(0 _k : Int)") || fix["diagnostics"].([]any)[0].(map[string]any)["code"] != "W.LINT.UNUSED_BINDING" {
		t.Fatalf("the fix: %v\n%s", fix, got)
	}
	p["context"] = map[string]any{"diagnostics": []any{}, "only": []string{"source.fixAll"}}
	if actions := s.request("textDocument/codeAction", p).([]any); len(actions) != 1 || actions[0].(map[string]any)["kind"] != "source.fixAll" {
		t.Fatalf("source.fixAll actions: %v", actions)
	}
	s.close()
}

// Ranged changes apply in order, in UTF-16 columns.
func TestIncrementalChangesApplyInOrder(t *testing.T) {
	const uri = "file:///tmp/inc.hi"
	const text = "module m where\n  /// 🙂 one\n  total fn f : Int = 1\n"
	s := opened(t, Options{}, map[string]any{}, uri, text)
	change(s, uri, 2,
		map[string]any{"range": rng(1, 9, 1, 12), "text": "two"},
		map[string]any{"range": rng(2, 11, 2, 12), "text": "g"},
		map[string]any{"range": rng(2, 21, 2, 22), "text": "40 + 2"})
	if p := s.await("textDocument/publishDiagnostics"); p["version"] != 2.0 || len(p["diagnostics"].([]any)) != 0 {
		t.Fatalf("after the changes: %v", p)
	}
	h := hoverText(t, s.request("textDocument/hover", at(uri, 2, 11)))
	if !strings.Contains(h, "fn g : Int") || !strings.Contains(h, "🙂 two") {
		t.Fatalf("hover after the changes: %s", h)
	}
	s.close()
}

// Every TCP connection is its own client, served concurrently.
func TestTCPServesClientsConcurrently(t *testing.T) {
	srv, err := New(Options{Port: 1, Debounce: 5 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	served := make(chan error, 1)
	go func() { served <- srv.ServeListener(ln) }()
	const uri = "file:///tmp/shared.hi"
	clients := make([]*session, 2)
	for i := range clients {
		c, err := net.Dial("tcp", ln.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		clients[i] = connect(t, c, c)
		clients[i].request("initialize", map[string]any{})
	}
	// Both are open at once, each with its own text for the same URI.
	for i, name := range []string{"first", "second"} {
		clients[i].open(uri, "module m where\n  total fn "+name+" : Int = 1\n")
	}
	for i, name := range []string{"first", "second"} {
		clients[i].await("textDocument/publishDiagnostics")
		if h := hoverText(t, clients[i].request("textDocument/hover", at(uri, 1, 12))); !strings.Contains(h, "fn "+name+" : Int") {
			t.Fatalf("client %d hovers %s", i, h)
		}
	}
	for _, c := range clients {
		c.close()
	}
	ln.Close()
	if err := <-served; !errors.Is(err, net.ErrClosed) {
		t.Fatalf("ServeListener: %v", err)
	}
}
