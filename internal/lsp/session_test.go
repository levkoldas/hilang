package lsp

import (
	"bufio"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// readFrame reads one Content-Length framed message body.
func readFrame(r *bufio.Reader) ([]byte, error) {
	length := -1
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return nil, err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			break
		}
		if v, ok := strings.CutPrefix(line, "Content-Length: "); ok {
			if length, err = strconv.Atoi(v); err != nil {
				return nil, err
			}
		}
	}
	body := make([]byte, length)
	_, err := io.ReadFull(r, body)
	return body, err
}

// session drives a server over a JSON-RPC connection.
type session struct {
	t       *testing.T
	in      io.WriteCloser
	msgs    chan map[string]any
	served  chan error // the result of Serve, for a stdio session
	backlog []map[string]any
	nextID  int
}

func startSession(t *testing.T, opt Options) *session {
	t.Helper()
	opt.Stdio = true
	srv, err := New(opt)
	if err != nil {
		t.Fatal(err)
	}
	cr, cw := io.Pipe() // client → server
	sr, sw := io.Pipe() // server → client
	served := make(chan error, 1)
	go func() {
		served <- srv.Serve(cr, sw)
		sw.Close()
	}()
	s := connect(t, cw, sr)
	s.served = served
	return s
}

// connect starts a session writing to in and reading the server's
// messages from out.
func connect(t *testing.T, in io.WriteCloser, out io.Reader) *session {
	s := &session{t: t, in: in, msgs: make(chan map[string]any, 64)}
	go func() {
		defer close(s.msgs)
		r := bufio.NewReader(out)
		for {
			body, err := readFrame(r)
			if err != nil {
				return
			}
			var m map[string]any
			if err := json.Unmarshal(body, &m); err != nil {
				return
			}
			s.msgs <- m
		}
	}()
	return s
}

func (s *session) send(v map[string]any) {
	s.t.Helper()
	v["jsonrpc"] = "2.0"
	b, err := json.Marshal(v)
	if err != nil {
		s.t.Fatal(err)
	}
	if _, err := io.WriteString(s.in, frame(string(b))); err != nil {
		s.t.Fatal(err)
	}
}

func (s *session) notifyServer(method string, params any) {
	s.send(map[string]any{"method": method, "params": params})
}

// next returns the next message from the server; ok is false when none
// arrives before expired receives.
func (s *session) next(expired <-chan time.Time) (map[string]any, bool) {
	select {
	case m, ok := <-s.msgs:
		if !ok {
			s.t.Fatal("server closed the connection")
		}
		return m, true
	case <-expired:
		return nil, false
	}
}

// stall receives shortly before the deadline of the test binary (go test
// -timeout), when a test stops waiting for the server: a server that stops
// answering fails its test rather than the binary panicking. The wait has
// no shorter bound, since the first analysis in a test binary elaborates
// the standard library, which takes long on a loaded machine. Without a
// deadline the channel is nil: the wait is unbounded, as the run asked.
// stop releases the timer.
func stall(t *testing.T) (c <-chan time.Time, stop func() bool) {
	deadline, ok := t.Deadline()
	if !ok {
		return nil, func() bool { return false }
	}
	timer := time.NewTimer(time.Until(deadline) - min(10*time.Second, time.Until(deadline)/10))
	return timer.C, timer.Stop
}

// request sends a request and returns its result; notifications that
// arrive meanwhile are kept for await.
func (s *session) request(method string, params any) any {
	s.t.Helper()
	result, e := s.call(method, params)
	if e != nil {
		s.t.Fatalf("%s failed: %v", method, e)
	}
	return result
}

// call sends a request and returns its result or its error.
func (s *session) call(method string, params any) (any, map[string]any) {
	s.t.Helper()
	s.nextID++
	id := s.nextID
	s.send(map[string]any{"id": id, "method": method, "params": params})
	expired, stop := stall(s.t)
	defer stop()
	for {
		m, ok := s.next(expired)
		if !ok {
			s.t.Fatalf("no response to %s", method)
		}
		if got, isNum := m["id"].(float64); isNum && int(got) == id {
			if e, failed := m["error"]; failed {
				return nil, e.(map[string]any)
			}
			return m["result"], nil
		}
		s.backlog = append(s.backlog, m)
	}
}

// await returns the next notification of method.
func (s *session) await(method string) map[string]any {
	s.t.Helper()
	for i, m := range s.backlog {
		if m["method"] == method {
			s.backlog = append(s.backlog[:i], s.backlog[i+1:]...)
			return m["params"].(map[string]any)
		}
	}
	expired, stop := stall(s.t)
	defer stop()
	for {
		m, ok := s.next(expired)
		if !ok {
			s.t.Fatalf("no %s notification", method)
		}
		if m["method"] == method {
			return m["params"].(map[string]any)
		}
		s.backlog = append(s.backlog, m)
	}
}

func (s *session) close() {
	s.t.Helper()
	s.request("shutdown", nil)
	s.notifyServer("exit", nil)
	if s.served != nil {
		if err := <-s.served; err != nil {
			s.t.Fatal(err)
		}
	}
	s.in.Close()
}

func (s *session) open(uri, text string) {
	s.notifyServer("textDocument/didOpen", map[string]any{
		"textDocument": map[string]any{"uri": uri, "languageId": "hilang", "version": 1, "text": text},
	})
}

func at(uri string, line, character int) map[string]any {
	return map[string]any{"textDocument": map[string]any{"uri": uri},
		"position": map[string]any{"line": line, "character": character}}
}

func doc(uri string) map[string]any {
	return map[string]any{"textDocument": map[string]any{"uri": uri}}
}

// position of the n-th (0-based) occurrence of needle in text, as a
// line/character pair, plus offset within needle.
func find(t *testing.T, text, needle string, n, plus int) (int, int) {
	t.Helper()
	off := -1
	for i := 0; i <= n; i++ {
		j := strings.Index(text[off+1:], needle)
		if j < 0 {
			t.Fatalf("%q occurrence %d not found", needle, n)
		}
		off += j + 1
	}
	p := offsetPosition(text, off+plus)
	return p.Line, p.Character
}

// errorDiags are the published diagnostics of severity error.
func errorDiags(p map[string]any) []any {
	var out []any
	for _, d := range p["diagnostics"].([]any) {
		if d.(map[string]any)["severity"] == 1.0 {
			out = append(out, d)
		}
	}
	return out
}

func hoverText(t *testing.T, result any) string {
	t.Helper()
	m, ok := result.(map[string]any)
	if !ok {
		t.Fatalf("hover result %v", result)
	}
	return m["contents"].(map[string]any)["value"].(string)
}

const mathModule = `module util::math where
  /// Twice n.
  total fn double (n : Int) : Int = n + n
`

const mainModule = `module app::main where
  import util::math
  effect Log { emit : Int -> Int }

  /// Doubles twice.
  total fn quad (0 k : Int) (n : Int) : Int
    = let d = util::math::double n in d + d

  total fn pos (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 2} = x + 1

  total fn noisy (n : Int) : Int = perform emit(n) + 1
`

// workspace writes util/math.hi and main.hi under a root whose name needs
// percent-encoding in a URI.
func workspace(t *testing.T) (root, uri string) {
	t.Helper()
	root = filepath.Join(t.TempDir(), "my work")
	if err := os.MkdirAll(filepath.Join(root, "util"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "util", "math.hi"), []byte(mathModule), 0o644); err != nil {
		t.Fatal(err)
	}
	main := filepath.Join(root, "main.hi")
	if err := os.WriteFile(main, []byte(mainModule), 0o644); err != nil {
		t.Fatal(err)
	}
	return root, pathURI(main)
}

func TestSessionAnswersFromElaboratedCore(t *testing.T) {
	root, uri := workspace(t)
	s := startSession(t, Options{Debounce: 5 * time.Millisecond})
	s.request("initialize", map[string]any{"rootUri": pathURI(root)})
	s.open(uri, mainModule)
	// The one diagnostic is the lint of the unused erased parameter k.
	diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any)
	if len(diags) != 1 || diags[0].(map[string]any)["code"] != "W.LINT.UNUSED_BINDING" ||
		!strings.Contains(diags[0].(map[string]any)["message"].(string), "k is never used") {
		t.Fatalf("unexpected diagnostics: %v", diags)
	}

	// The inferred type of a let binder and its multiplicity.
	line, col := find(t, mainModule, "d + d", 0, 0)
	if h := hoverText(t, s.request("textDocument/hover", at(uri, line, col))); !strings.Contains(h, "d : Int") ||
		!strings.Contains(h, "let · multiplicity ω") {
		t.Fatalf("hover on d: %s", h)
	}
	// An erased parameter.
	line, col = find(t, mainModule, "0 k", 0, 2)
	if h := hoverText(t, s.request("textDocument/hover", at(uri, line, col))); !strings.Contains(h, "k : Int") ||
		!strings.Contains(h, "multiplicity 0") {
		t.Fatalf("hover on k: %s", h)
	}
	// An imported function: its elaborated signature.
	line, col = find(t, mainModule, "double", 0, 1)
	if h := hoverText(t, s.request("textDocument/hover", at(uri, line, col))); !strings.Contains(h, "fn util::math::double (n : Int) : Int") {
		t.Fatalf("hover on double: %s", h)
	}
	// The inferred effect row and grade of a declaration.
	line, col = find(t, mainModule, "noisy", 0, 0)
	if h := hoverText(t, s.request("textDocument/hover", at(uri, line, col))); !strings.Contains(h, "! {Log.emit} [1]") {
		t.Fatalf("hover on noisy: %s", h)
	}
	// The proof state of the refinement obligation of pos's body.
	line, col = find(t, mainModule, "x + 1", 0, 2)
	h := hoverText(t, s.request("textDocument/hover", at(uri, line, col)))
	for _, want := range []string{"proof obligation", "hypotheses:", "`x ≥ 1`", "goal: `1 + x ≥ 2`", "status: discharged", "solver: "} {
		if !strings.Contains(h, want) {
			t.Fatalf("obligation hover lacks %q:\n%s", want, h)
		}
	}

	// Definition across the import, into util/math.hi, found through the
	// percent-decoded document path and named by a percent-encoded URI.
	line, col = find(t, mainModule, "double", 0, 2)
	loc, _ := s.request("textDocument/definition", at(uri, line, col)).(map[string]any)
	start := loc["range"].(map[string]any)["start"].(map[string]any)
	if !strings.HasSuffix(loc["uri"].(string), "/my%20work/util/math.hi") || start["line"] != 2.0 || start["character"] != 11.0 {
		t.Fatalf("definition of double: %v", loc)
	}
	// References of a local: its binder and both uses, or the uses alone.
	line, col = find(t, mainModule, "d + d", 0, 4)
	refs := func(withDef bool) []any {
		p := at(uri, line, col)
		p["context"] = map[string]any{"includeDeclaration": withDef}
		return s.request("textDocument/references", p).([]any)
	}
	if all, uses := refs(true), refs(false); len(all) != 3 || len(uses) != 2 {
		t.Fatalf("references of d: %v; without the declaration: %v", all, uses)
	}

	// Inlay hints: the let binder's type, and noisy's inferred row and grade.
	var labels []string
	for _, h := range s.request("textDocument/inlayHint", doc(uri)).([]any) {
		labels = append(labels, h.(map[string]any)["label"].(string))
	}
	if strings.Join(labels, "|") != ": Int|! {Log.emit} [1]" {
		t.Fatalf("inlay hints: %q", labels)
	}

	// Semantic tokens: the erased parameter k is a ghost token.
	data := s.request("textDocument/semanticTokens/full", doc(uri)).(map[string]any)["data"].([]any)
	kLine, kCol := find(t, mainModule, "0 k", 0, 2)
	line, col = 0, 0
	ghost := false
	for i := 0; i+4 < len(data); i += 5 {
		if dl := int(data[i].(float64)); dl > 0 {
			line, col = line+dl, int(data[i+1].(float64))
		} else {
			col += int(data[i+1].(float64))
		}
		if line == kLine && col == kCol {
			ghost = int(data[i+3].(float64)) == tokGhost
		}
	}
	if !ghost {
		t.Fatalf("k is not a ghost token: %v", data)
	}
	s.close()
}

func TestSessionPublishesEverySyntaxError(t *testing.T) {
	s := startSession(t, Options{Debounce: 5 * time.Millisecond})
	s.request("initialize", map[string]any{})
	const text = "module m where\n  fn a : Int = 1 + * 2\n  fn b : Int = 2\n  fn c : Int = match 1 with 0 => 1\n"
	s.open("file:///tmp/two.hi", text)
	diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any)
	if len(diags) != 2 {
		t.Fatalf("want 2 diagnostics, got %v", diags)
	}
	for i, want := range []float64{1, 3} {
		d := diags[i].(map[string]any)
		if d["range"].(map[string]any)["start"].(map[string]any)["line"] != want || d["severity"] != 1.0 ||
			!strings.Contains(d["message"].(string), "expected") {
			t.Fatalf("diagnostic %d: %v", i, d)
		}
	}
	s.close()
}

// Edits within the quiet period are elaborated once, as their last
// version.
func TestSessionDebouncesEdits(t *testing.T) {
	s := startSession(t, Options{Debounce: 150 * time.Millisecond})
	s.request("initialize", map[string]any{})
	const uri = "file:///tmp/edit.hi"
	s.open(uri, "module m where\n  fn f : Int = 1 +\n")
	for v := 2; v <= 4; v++ {
		s.notifyServer("textDocument/didChange", map[string]any{
			"textDocument":   map[string]any{"uri": uri, "version": v},
			"contentChanges": []any{map[string]any{"text": "module m where\n  fn f : Int = " + strings.Repeat("1 + ", v) + "1\n"}},
		})
	}
	p := s.await("textDocument/publishDiagnostics")
	if p["version"] != 4.0 || len(errorDiags(p)) != 0 {
		t.Fatalf("first publication: %v", p)
	}
	if m, ok := s.next(time.After(400 * time.Millisecond)); ok {
		t.Fatalf("a superseded version was elaborated too: %v", m)
	}
	if h := hoverText(t, s.request("textDocument/hover", at(uri, 1, 5))); !strings.Contains(h, "fn f : Int") {
		t.Fatalf("hover after the edits: %s", h)
	}
	s.close()
}
