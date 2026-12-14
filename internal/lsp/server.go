// Package lsp implements the LSP 3.18 server surface used by hils (§7.2).
// Framing, document sync, diagnostics, hover, definitions, references,
// inlay hints, semantic tokens, code actions, symbols and completion are
// implemented without external protocol dependencies so output stays
// deterministic.
//
// Semantic answers come from the elaborated CORE module (analysis.go):
// types, multiplicities, effect rows and grades are the ones the
// elaborator inferred, definitions follow imports through the module
// loader, and proof state is the module's obligations. Each change is
// parsed at once; elaboration runs after a quiet period, and the results
// of a run that a later change made stale are discarded.
package lsp

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"

	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// DefaultDebounce is the quiet period after an edit before the document is
// re-elaborated.
const DefaultDebounce = 200 * time.Millisecond

// Options configures the server transport and analysis.
type Options struct {
	Stdio bool
	Port  int
	Root  string
	// ModulePath lists directories searched for imports, after the
	// document's own directory and Root.
	ModulePath []string
	// Debounce is the quiet period before re-elaboration (DefaultDebounce
	// when zero).
	Debounce time.Duration
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type rpcMessage struct {
	JSONRPC string           `json:"jsonrpc"`
	ID      *json.RawMessage `json:"id,omitempty"`
	Method  string           `json:"method,omitempty"`
	Params  json.RawMessage  `json:"params,omitempty"`
}

// position is an LSP position: a 0-based line and a 0-based column in
// UTF-16 code units.
type position struct {
	Line      int `json:"line"`
	Character int `json:"character"`
}

type rangeObj struct {
	Start position `json:"start"`
	End   position `json:"end"`
}

type location struct {
	URI   string   `json:"uri"`
	Range rangeObj `json:"range"`
}

type textEdit struct {
	Range   rangeObj `json:"range"`
	NewText string   `json:"newText"`
}

type lspDiagnostic struct {
	Range    rangeObj `json:"range"`
	Severity int      `json:"severity"`
	Code     string   `json:"code"`
	Source   string   `json:"source"`
	Message  string   `json:"message"`
}

// document is an open text document. The CST and tokens follow every
// change at once; an is the analysis of generation gen, nil while it is
// pending.
type document struct {
	URI     string
	Path    string
	Version int
	Text    string
	Hash    hash.Hash
	File    *syntax.File
	Tokens  []syntax.Token
	gen     uint64
	an      *analysis
	ready   chan struct{} // closed when an is set or the generation is superseded
	closed  bool          // ready is closed
	timer   *time.Timer
	runMu   sync.Mutex // serializes analysis runs of this document
}

// Server is a stateful language server instance.
type Server struct {
	opt  Options
	mu   sync.Mutex
	docs map[string]*document
	out  *conn
}

// conn writes framed messages; analysis goroutines publish diagnostics
// through it concurrently with responses.
type conn struct {
	mu     sync.Mutex
	w      *bufio.Writer
	closed bool
}

func (c *conn) send(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	if _, err := fmt.Fprintf(c.w, "Content-Length: %d\r\n\r\n", len(b)); err != nil {
		return err
	}
	if _, err := c.w.Write(b); err != nil {
		return err
	}
	return c.w.Flush()
}

func (c *conn) close() {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()
}

// New creates a server with the given transport options.
func New(opt Options) (*Server, error) {
	if !opt.Stdio && opt.Port <= 0 {
		return nil, fmt.Errorf("hils requires --stdio or --port")
	}
	if opt.Port < 0 || opt.Port > 65535 {
		return nil, fmt.Errorf("invalid port %d", opt.Port)
	}
	if opt.Debounce <= 0 {
		opt.Debounce = DefaultDebounce
	}
	return &Server{opt: opt, docs: map[string]*document{}}, nil
}

// Serve reads LSP messages until shutdown or EOF.
func (s *Server) Serve(in io.Reader, out io.Writer) error {
	if !s.opt.Stdio {
		ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", s.opt.Port))
		if err != nil {
			return err
		}
		defer ln.Close()
		for {
			c, err := ln.Accept()
			if err != nil {
				return err
			}
			if err := s.serveConn(c, c); err != nil && err != io.EOF {
				c.Close()
				return err
			}
			c.Close()
		}
	}
	return s.serveConn(in, out)
}

func (s *Server) serveConn(in io.Reader, out io.Writer) error {
	r := bufio.NewReader(in)
	c := &conn{w: bufio.NewWriter(out)}
	s.mu.Lock()
	s.out = c
	s.mu.Unlock()
	defer s.stop(c)
	for {
		msg, err := readMessage(r)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		stop, err := s.handle(msg)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
	}
}

// stop cancels pending analyses and silences the connection.
func (s *Server) stop(c *conn) {
	s.mu.Lock()
	for _, d := range s.docs {
		if d.timer != nil {
			d.timer.Stop()
		}
		d.gen++
		s.release(d)
	}
	s.mu.Unlock()
	c.close()
}

func readMessage(r *bufio.Reader) (rpcMessage, error) {
	var msg rpcMessage
	length := -1
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return msg, err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			break
		}
		if strings.HasPrefix(strings.ToLower(line), "content-length:") {
			n, err := strconv.Atoi(strings.TrimSpace(line[len("content-length:"):]))
			if err != nil {
				return msg, fmt.Errorf("invalid Content-Length: %q", line)
			}
			length = n
		}
	}
	if length < 0 {
		return msg, fmt.Errorf("missing Content-Length header")
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return msg, err
	}
	if err := json.Unmarshal(buf, &msg); err != nil {
		return msg, err
	}
	return msg, nil
}

// rpcResult is a successful response: JSON-RPC requires its result
// member even when it is null.
type rpcResult struct {
	JSONRPC string           `json:"jsonrpc"`
	ID      *json.RawMessage `json:"id"`
	Result  any              `json:"result"`
}

// rpcFailure is an error response; its id is null when the request's id
// could not be read.
type rpcFailure struct {
	JSONRPC string           `json:"jsonrpc"`
	ID      *json.RawMessage `json:"id"`
	Error   rpcError         `json:"error"`
}

func (s *Server) conn() *conn {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.out
}

func (s *Server) reply(id *json.RawMessage, result any) error {
	return s.conn().send(rpcResult{JSONRPC: "2.0", ID: id, Result: result})
}

func (s *Server) fail(id *json.RawMessage, code int, msg string) error {
	return s.conn().send(rpcFailure{JSONRPC: "2.0", ID: id, Error: rpcError{Code: code, Message: msg}})
}

func (s *Server) notify(method string, params any) error {
	b, err := json.Marshal(params)
	if err != nil {
		return err
	}
	return s.conn().send(rpcMessage{JSONRPC: "2.0", Method: method, Params: b})
}

type textDocumentParams struct {
	TextDocument struct {
		URI string `json:"uri"`
	} `json:"textDocument"`
}

func (s *Server) handle(msg rpcMessage) (bool, error) {
	if msg.Method == "" {
		return false, s.fail(msg.ID, -32600, "missing method")
	}
	switch msg.Method {
	case "initialize":
		var p struct {
			RootURI string `json:"rootUri"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil && len(msg.Params) > 0 && string(msg.Params) != "null" {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		if p.RootURI != "" {
			s.opt.Root = uriPath(p.RootURI)
		}
		result := map[string]any{
			"capabilities": map[string]any{
				"textDocumentSync": map[string]any{"openClose": true, "change": 2, "save": true},
				"hoverProvider":    true, "definitionProvider": true, "referencesProvider": true,
				"documentSymbolProvider": true, "completionProvider": map[string]any{
					"triggerCharacters": []string{".", ":"},
				},
				"codeActionProvider": map[string]any{"codeActionKinds": []string{"quickfix", "source"}},
				"inlayHintProvider":  map[string]any{},
				"semanticTokensProvider": map[string]any{
					"legend": semanticLegend(),
					"range":  false, "full": true,
				},
			},
			"serverInfo": map[string]any{"name": "hils", "version": compiler.Version},
		}
		return false, s.reply(msg.ID, result)
	case "initialized", "$/cancelRequest", "textDocument/didSave":
		return false, nil
	case "shutdown":
		return false, s.reply(msg.ID, nil)
	case "exit":
		return true, nil
	case "textDocument/didOpen":
		var p struct {
			TextDocument struct {
				URI     string `json:"uri"`
				Version int    `json:"version"`
				Text    string `json:"text"`
			} `json:"textDocument"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		s.update(p.TextDocument.URI, p.TextDocument.Version, p.TextDocument.Text)
		return false, nil
	case "textDocument/didChange":
		var p struct {
			TextDocument struct {
				URI     string `json:"uri"`
				Version int    `json:"version"`
			} `json:"textDocument"`
			ContentChanges []struct {
				Range *rangeObj `json:"range"`
				Text  string    `json:"text"`
			} `json:"contentChanges"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		s.mu.Lock()
		text := ""
		if doc := s.docs[p.TextDocument.URI]; doc != nil {
			text = doc.Text
		}
		s.mu.Unlock()
		for _, ch := range p.ContentChanges {
			if ch.Range == nil {
				text = ch.Text
				continue
			}
			text = applyEdit(text, *ch.Range, ch.Text)
		}
		s.update(p.TextDocument.URI, p.TextDocument.Version, text)
		return false, nil
	case "textDocument/didClose":
		var p textDocumentParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		s.mu.Lock()
		if d := s.docs[p.TextDocument.URI]; d != nil {
			if d.timer != nil {
				d.timer.Stop()
			}
			d.gen++
			s.release(d)
			delete(s.docs, p.TextDocument.URI)
		}
		s.mu.Unlock()
		return false, s.notify("textDocument/publishDiagnostics", map[string]any{
			"uri": p.TextDocument.URI, "diagnostics": []lspDiagnostic{},
		})
	case "textDocument/hover", "textDocument/definition", "textDocument/references",
		"textDocument/completion":
		pos, uri, err := decodePosition(msg.Params)
		if err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		doc, an := s.analyzed(uri)
		var result any
		switch msg.Method {
		case "textDocument/hover":
			result = hover(doc, an, pos)
		case "textDocument/definition":
			result = definition(doc, an, pos)
		case "textDocument/references":
			result = references(doc, an, pos)
		default:
			result = completion(doc, an)
		}
		return false, s.reply(msg.ID, result)
	case "textDocument/inlayHint", "textDocument/semanticTokens/full", "textDocument/documentSymbol":
		var p textDocumentParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		doc, an := s.analyzed(p.TextDocument.URI)
		var result any
		switch msg.Method {
		case "textDocument/inlayHint":
			result = inlayHints(doc, an)
		case "textDocument/semanticTokens/full":
			result = semanticTokens(doc, an)
		default:
			result = documentSymbols(doc)
		}
		return false, s.reply(msg.ID, result)
	case "textDocument/codeAction":
		var p struct {
			TextDocument struct {
				URI string `json:"uri"`
			} `json:"textDocument"`
			Range rangeObj `json:"range"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return false, s.fail(msg.ID, -32602, err.Error())
		}
		_, an := s.analyzed(p.TextDocument.URI)
		return false, s.reply(msg.ID, codeActions(an, p.TextDocument.URI, p.Range))
	default:
		if msg.ID == nil {
			return false, nil // unknown notifications are ignored
		}
		return false, s.fail(msg.ID, -32601, "method not found: "+msg.Method)
	}
}

func decodePosition(raw json.RawMessage) (position, string, error) {
	var p struct {
		TextDocument struct {
			URI string `json:"uri"`
		} `json:"textDocument"`
		Position position `json:"position"`
	}
	err := json.Unmarshal(raw, &p)
	return p.Position, p.TextDocument.URI, err
}

func uriPath(uri string) string { return strings.TrimPrefix(uri, "file://") }

func pathURI(path string) string { return "file://" + path }

// update records a new text for uri: the CST follows at once, and an
// analysis is scheduled after the quiet period.
func (s *Server) update(uri string, version int, text string) {
	h := hash.Bytes([]byte(text))
	f, _ := syntax.Parse([]byte(text), h) // the partial tree; errors come with the analysis
	if f == nil {
		f = &syntax.File{Source: []byte(text), FileHash: h}
	}
	toks, _ := syntax.Lex([]byte(text), h)
	s.mu.Lock()
	defer s.mu.Unlock()
	d := s.docs[uri]
	if d == nil {
		d = &document{URI: uri, Path: uriPath(uri)}
		s.docs[uri] = d
	} else {
		if d.timer != nil {
			d.timer.Stop()
		}
		s.release(d)
	}
	d.gen++
	d.Version, d.Text, d.Hash, d.File, d.Tokens, d.an = version, text, h, f, toks, nil
	d.ready, d.closed = make(chan struct{}), false
	gen := d.gen
	d.timer = time.AfterFunc(s.opt.Debounce, func() { s.run(d, gen) })
}

// release wakes the requests waiting on d's current generation; the caller
// holds s.mu.
func (s *Server) release(d *document) {
	if d.ready != nil && !d.closed {
		close(d.ready)
		d.closed = true
	}
}

// run analyses generation gen of d unless a later change superseded it,
// and publishes the diagnostics of a result that is still current.
func (s *Server) run(d *document, gen uint64) {
	d.runMu.Lock()
	defer d.runMu.Unlock()
	s.mu.Lock()
	if d.gen != gen {
		s.mu.Unlock()
		return // stale: the later change has its own run scheduled
	}
	text, h, path, version := d.Text, d.Hash, d.Path, d.Version
	s.mu.Unlock()
	an := analyze(text, h, path, s.modulePath(path))
	s.mu.Lock()
	if d.gen != gen || s.docs[d.URI] != d {
		s.mu.Unlock()
		return // superseded while running: discard
	}
	d.an = an
	s.release(d)
	s.mu.Unlock()
	_ = s.notify("textDocument/publishDiagnostics", map[string]any{
		"uri": d.URI, "version": version, "diagnostics": an.diags,
	})
}

// analyzed returns the document at uri with the analysis of its current
// text, waiting for a pending analysis to finish.
func (s *Server) analyzed(uri string) (*document, *analysis) {
	for {
		s.mu.Lock()
		d := s.docs[uri]
		if d == nil {
			s.mu.Unlock()
			return nil, nil
		}
		if d.an != nil {
			an := d.an
			s.mu.Unlock()
			return d, an
		}
		ready := d.ready
		s.mu.Unlock()
		<-ready
	}
}

func rangeFromOffsets(text string, lo, hi int) rangeObj {
	return rangeObj{Start: offsetPosition(text, lo), End: offsetPosition(text, hi)}
}

func irSpanRange(text string, s ir.Span) rangeObj {
	return rangeFromOffsets(text, int(s.Lo), int(s.Hi))
}

// utf16Len is the number of UTF-16 code units encoding s.
func utf16Len(s string) int {
	n := 0
	for _, r := range s {
		n += utf16.RuneLen(r)
	}
	return n
}

// offsetPosition maps a byte offset to its LSP position. An offset inside
// a multi-byte character maps to that character's start.
func offsetPosition(text string, off int) position {
	off = min(max(off, 0), len(text))
	for off > 0 && off < len(text) && !utf8.RuneStart(text[off]) {
		off--
	}
	lineStart := strings.LastIndexByte(text[:off], '\n') + 1
	return position{Line: strings.Count(text[:off], "\n"), Character: utf16Len(text[lineStart:off])}
}

func applyEdit(text string, r rangeObj, replacement string) string {
	start := positionOffset(text, r.Start)
	end := positionOffset(text, r.End)
	if end < start {
		return text
	}
	return text[:start] + replacement + text[end:]
}

// positionOffset maps an LSP position to a byte offset, clamping a column
// past the end of its line to the line's end.
func positionOffset(text string, p position) int {
	off := 0
	for range p.Line {
		i := strings.IndexByte(text[off:], '\n')
		if i < 0 {
			return len(text)
		}
		off += i + 1
	}
	for units := 0; off < len(text) && text[off] != '\n'; {
		r, size := utf8.DecodeRuneInString(text[off:])
		units += utf16.RuneLen(r)
		if units > p.Character {
			break
		}
		off += size
	}
	return off
}

func wordAt(text string, p position) string {
	if p.Line < 0 || p.Character < 0 {
		return ""
	}
	off := positionOffset(text, p)
	i := off
	for i > 0 && isIdentByte(text[i-1]) {
		i--
	}
	j := off
	for j < len(text) && isIdentByte(text[j]) {
		j++
	}
	return text[i:j]
}

func isIdentByte(b byte) bool {
	return b == '_' || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

type workspaceEdit struct {
	Changes map[string][]textEdit `json:"changes"`
}

type codeAction struct {
	Title string        `json:"title"`
	Kind  string        `json:"kind"`
	Edit  workspaceEdit `json:"edit"`
}

// codeActions offers proof repairs where an obligation is open.
func codeActions(an *analysis, uri string, r rangeObj) []codeAction {
	out := []codeAction{}
	if an == nil || !an.openObligations {
		return out
	}
	out = append(out, codeAction{Title: "Synthesize proof", Kind: "quickfix",
		Edit: workspaceEdit{Changes: map[string][]textEdit{uri: {{Range: r, NewText: "by refine"}}}}})
	out = append(out, codeAction{Title: "Strengthen precondition", Kind: "quickfix",
		Edit: workspaceEdit{Changes: map[string][]textEdit{uri: {{Range: r, NewText: "requires true"}}}}})
	return out
}

type documentSymbol struct {
	Name      string           `json:"name"`
	Kind      int              `json:"kind"`
	Range     rangeObj         `json:"range"`
	Selection rangeObj         `json:"selectionRange"`
	Children  []documentSymbol `json:"children,omitempty"`
}

func documentSymbols(doc *document) []documentSymbol {
	out := []documentSymbol{}
	if doc == nil {
		return out
	}
	var walk func(ds []syntax.Decl) []documentSymbol
	walk = func(ds []syntax.Decl) []documentSymbol {
		var syms []documentSymbol
		for _, d := range ds {
			kind := 5 // class
			switch d.Kind {
			case syntax.DeclType, syntax.DeclData, syntax.DeclStructure:
				kind = 23 // struct
			case syntax.DeclFn, syntax.DeclResearch:
				kind = 12 // function
			case syntax.DeclTheorem, syntax.DeclLemma, syntax.DeclLaw:
				kind = 25 // operator
			case syntax.DeclEffect, syntax.DeclProtocol, syntax.DeclClass:
				kind = 11 // interface
			case syntax.DeclMutual:
				kind = 3 // namespace
			}
			name := d.Name
			if name == "" {
				name = d.Kind.String()
			}
			r := irSpanRange(doc.Text, d.Span)
			syms = append(syms, documentSymbol{Name: name, Kind: kind, Range: r, Selection: r, Children: walk(d.Where)})
		}
		return syms
	}
	if syms := walk(doc.File.Decls); syms != nil {
		out = syms
	}
	return out
}

type completionItem struct {
	Label  string `json:"label"`
	Kind   int    `json:"kind"`
	Detail string `json:"detail,omitempty"`
}

// completion offers keywords and every name in scope at module level,
// with its elaborated type.
func completion(doc *document, an *analysis) []completionItem {
	items := []completionItem{}
	seen := map[string]bool{}
	add := func(label string, kind int, detail string) {
		if label == "" || seen[label] {
			return
		}
		seen[label] = true
		items = append(items, completionItem{Label: label, Kind: kind, Detail: detail})
	}
	for _, kw := range []string{"fn", "theorem", "lemma", "data", "type", "effect", "protocol",
		"structure", "class", "instance", "mutual", "match", "with", "requires", "ensures",
		"by", "handle", "perform", "region", "law", "pure", "let"} {
		add(kw, 14, "")
	}
	if an != nil && an.idx != nil {
		for _, sym := range an.idx.globals() {
			add(sym.name, 3, sym.typeText())
		}
	}
	if doc != nil {
		for _, d := range doc.File.Decls {
			add(d.Name, 3, "")
		}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Label < items[j].Label })
	return items
}

// Buffer is a convenience for clients embedding the server.
func Buffer(b []byte) *bytes.Buffer { return bytes.NewBuffer(b) }
