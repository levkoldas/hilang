// Package lsp implements the LSP 3.18 server surface used by hils (§7.2):
// document sync with incremental changes, diagnostics (syntax, elaboration,
// kernel, coverage, open obligations, proof notes and lints), hover,
// definitions, references, rename, completion, signature help, inlay
// hints, semantic tokens (full and range), document and workspace symbols,
// formatting (document and range) and code actions carrying the lints'
// fix-its. The protocol is implemented without external dependencies so
// output stays deterministic.
//
// Semantic answers come from the elaborated CORE module (analysis.go):
// types, multiplicities, effect rows and grades are the ones the
// elaborator inferred, definitions follow imports through the module
// loader, and proof state is the module's obligations. Each change is
// parsed at once; elaboration runs after a quiet period, and the results
// of a run that a later change made stale are discarded. Over TCP every
// connection is an independent client with its own documents.
package lsp

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"

	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pkgs"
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
	// Log receives the failure of a TCP connection, which ends that
	// connection but not the server (os.Stderr when nil).
	Log io.Writer
}

// JSON-RPC and LSP error codes.
const (
	codeInvalidRequest = -32600
	codeMethodNotFound = -32601
	codeInvalidParams  = -32602
	codeRequestFailed  = -32803
)

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string { return e.Message }

// failed is a request that could not be answered for the reason msg.
func failed(format string, args ...any) error {
	return &rpcError{Code: codeRequestFailed, Message: fmt.Sprintf(format, args...)}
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

// Diagnostic tags.
const tagUnnecessary = 1

type lspDiagnostic struct {
	Range    rangeObj `json:"range"`
	Severity int      `json:"severity"`
	Code     string   `json:"code"`
	Source   string   `json:"source"`
	Message  string   `json:"message"`
	Tags     []int    `json:"tags,omitempty"`
}

// document is an open text document. The CST and tokens follow every
// change at once; an is the analysis of generation gen, nil while it is
// pending, and good the latest analysis with a semantic index.
type document struct {
	URI      string
	Path     string
	Version  int
	Text     string
	Hash     hash.Hash
	File     *syntax.File
	ParseErr error
	Tokens   []syntax.Token
	gen      uint64
	an       *analysis
	good     *analysis
	ready    chan struct{} // closed when an is set or the generation is superseded
	closed   bool          // ready is closed
	timer    *time.Timer
	runMu    sync.Mutex // serializes analysis runs of this document
}

// Server is a language server: its configuration, shared by the clients
// it serves.
type Server struct {
	opt Options
}

// client is the state of one connection: its documents, its workspace
// root, and the writer of its messages.
type client struct {
	opt  Options
	mu   sync.Mutex
	docs map[string]*document
	out  *conn
	ws   workspaceSymbols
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
	if opt.Log == nil {
		opt.Log = os.Stderr
	}
	return &Server{opt: opt}, nil
}

// Serve serves one client on in and out with stdio framing, or else every
// client connecting to the TCP port.
func (s *Server) Serve(in io.Reader, out io.Writer) error {
	if s.opt.Stdio {
		return s.newClient(out).serve(in)
	}
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", s.opt.Port))
	if err != nil {
		return err
	}
	return s.ServeListener(ln)
}

// ServeListener accepts connections on ln until it fails (or is closed),
// serving each concurrently as its own client. The failure of one
// connection is logged and ends only that connection; when ln fails, the
// open connections are closed and their analyses end before it returns.
func (s *Server) ServeListener(ln net.Listener) error {
	var (
		mu    sync.Mutex
		open  = map[net.Conn]bool{}
		conns sync.WaitGroup
	)
	defer func() {
		mu.Lock()
		for c := range open {
			c.Close()
		}
		mu.Unlock()
		conns.Wait()
	}()
	defer ln.Close()
	for {
		c, err := ln.Accept()
		if err != nil {
			return err
		}
		mu.Lock()
		open[c] = true
		mu.Unlock()
		conns.Add(1)
		go func() {
			defer conns.Done()
			err := s.newClient(c).serve(c)
			mu.Lock()
			delete(open, c)
			mu.Unlock()
			if cerr := c.Close(); err == nil && !errors.Is(cerr, net.ErrClosed) {
				err = cerr
			}
			if err != nil && !errors.Is(err, net.ErrClosed) {
				fmt.Fprintf(s.opt.Log, "hils: client %s: %v\n", c.RemoteAddr(), err)
			}
		}()
	}
}

func (s *Server) newClient(out io.Writer) *client {
	return &client{opt: s.opt, docs: map[string]*document{}, out: &conn{w: bufio.NewWriter(out)}}
}

// serve reads the client's messages until exit or the end of its input.
func (s *client) serve(in io.Reader) error {
	r := bufio.NewReader(in)
	defer s.stop()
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
func (s *client) stop() {
	s.mu.Lock()
	for _, d := range s.docs {
		if d.timer != nil {
			d.timer.Stop()
		}
		d.gen++
		s.release(d)
	}
	s.mu.Unlock()
	s.out.close()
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

func (s *client) reply(id *json.RawMessage, result any) error {
	return s.out.send(rpcResult{JSONRPC: "2.0", ID: id, Result: result})
}

func (s *client) fail(id *json.RawMessage, code int, msg string) error {
	return s.out.send(rpcFailure{JSONRPC: "2.0", ID: id, Error: rpcError{Code: code, Message: msg}})
}

func (s *client) notify(method string, params any) error {
	b, err := json.Marshal(params)
	if err != nil {
		return err
	}
	return s.out.send(rpcMessage{JSONRPC: "2.0", Method: method, Params: b})
}

type docID struct {
	URI string `json:"uri"`
}

type textDocumentParams struct {
	TextDocument docID `json:"textDocument"`
}

type positionParams struct {
	TextDocument docID    `json:"textDocument"`
	Position     position `json:"position"`
}

// request answers one request kind from its decoded parameters.
type request func(s *client, params json.RawMessage) (any, error)

// decoded wraps a request handler taking parameters of type P.
func decoded[P any](f func(s *client, p P) (any, error)) request {
	return func(s *client, raw json.RawMessage) (any, error) {
		var p P
		if err := json.Unmarshal(raw, &p); err != nil {
			return nil, &rpcError{Code: codeInvalidParams, Message: err.Error()}
		}
		return f(s, p)
	}
}

var requests = map[string]request{
	"textDocument/hover": decoded(func(s *client, p positionParams) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return hover(v.doc, v.an, p.Position), nil
	}),
	"textDocument/definition": decoded(func(s *client, p positionParams) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return definition(v.doc, v.an, p.Position), nil
	}),
	"textDocument/references": decoded(func(s *client, p struct {
		positionParams
		Context struct {
			IncludeDeclaration bool `json:"includeDeclaration"`
		} `json:"context"`
	}) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return references(v.doc, v.an, p.Position, p.Context.IncludeDeclaration), nil
	}),
	"textDocument/completion": decoded(func(s *client, p positionParams) (any, error) {
		return completion(s.analyzed(p.TextDocument.URI), p.Position), nil
	}),
	"textDocument/signatureHelp": decoded(func(s *client, p positionParams) (any, error) {
		return signatureHelp(s.analyzed(p.TextDocument.URI), p.Position), nil
	}),
	"textDocument/prepareRename": decoded(func(s *client, p positionParams) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return prepareRename(v.doc, v.an, p.Position)
	}),
	"textDocument/rename": decoded(func(s *client, p struct {
		positionParams
		NewName string `json:"newName"`
	}) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return rename(v.doc, v.an, p.Position, p.NewName)
	}),
	"textDocument/documentSymbol": decoded(func(s *client, p textDocumentParams) (any, error) {
		return documentSymbols(s.current(p.TextDocument.URI)), nil
	}),
	"textDocument/inlayHint": decoded(func(s *client, p textDocumentParams) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return inlayHints(v.doc, v.an), nil
	}),
	"textDocument/semanticTokens/full": decoded(func(s *client, p textDocumentParams) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return semanticTokens(v.doc, v.an, nil), nil
	}),
	"textDocument/semanticTokens/range": decoded(func(s *client, p struct {
		TextDocument docID    `json:"textDocument"`
		Range        rangeObj `json:"range"`
	}) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return semanticTokens(v.doc, v.an, &p.Range), nil
	}),
	"textDocument/formatting": decoded(func(s *client, p textDocumentParams) (any, error) {
		return format(s.current(p.TextDocument.URI), nil)
	}),
	"textDocument/rangeFormatting": decoded(func(s *client, p struct {
		TextDocument docID    `json:"textDocument"`
		Range        rangeObj `json:"range"`
	}) (any, error) {
		return format(s.current(p.TextDocument.URI), &p.Range)
	}),
	"textDocument/codeAction": decoded(func(s *client, p struct {
		TextDocument docID    `json:"textDocument"`
		Range        rangeObj `json:"range"`
		Context      struct {
			Only []string `json:"only"`
		} `json:"context"`
	}) (any, error) {
		v := s.analyzed(p.TextDocument.URI)
		return codeActions(v.doc, v.an, p.Range, p.Context.Only), nil
	}),
	"workspace/symbol": decoded(func(s *client, p struct {
		Query string `json:"query"`
	}) (any, error) {
		return s.workspaceSymbols(p.Query)
	}),
	// The text of a fetched package's file, which exists only in the
	// workspace's package store (LSP 3.18).
	"workspace/textDocumentContent": decoded(func(s *client, p struct {
		URI string `json:"uri"`
	}) (any, error) {
		f, ok := parsePkgURI(p.URI)
		if !ok {
			return nil, &rpcError{Code: codeInvalidParams, Message: p.URI + " is not a " + pkgScheme + " URI"}
		}
		text, err := f.text()
		if err != nil {
			return nil, failed("%s: %v", p.URI, err)
		}
		return map[string]any{"text": text}, nil
	}),
}

func (s *client) handle(msg rpcMessage) (bool, error) {
	if msg.Method == "" {
		return false, s.fail(msg.ID, codeInvalidRequest, "missing method")
	}
	switch msg.Method {
	case "initialize":
		var p struct {
			RootURI  string `json:"rootUri"`
			RootPath string `json:"rootPath"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil && len(msg.Params) > 0 && string(msg.Params) != "null" {
			return false, s.fail(msg.ID, codeInvalidParams, err.Error())
		}
		s.mu.Lock() // analyses read the root
		switch {
		case p.RootURI != "":
			s.opt.Root = uriPath(p.RootURI)
		case p.RootPath != "":
			s.opt.Root = p.RootPath
		}
		s.mu.Unlock()
		return false, s.reply(msg.ID, map[string]any{
			"capabilities": capabilities(),
			"serverInfo":   map[string]any{"name": "hils", "version": compiler.Version},
		})
	case "initialized", "$/cancelRequest", "$/setTrace", "textDocument/didSave":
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
			return false, s.fail(msg.ID, codeInvalidParams, err.Error())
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
			return false, s.fail(msg.ID, codeInvalidParams, err.Error())
		}
		text := ""
		if doc := s.current(p.TextDocument.URI); doc != nil {
			text = doc.Text
		}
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
			return false, s.fail(msg.ID, codeInvalidParams, err.Error())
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
	}
	h, ok := requests[msg.Method]
	if !ok {
		if msg.ID == nil {
			return false, nil // unknown notifications are ignored
		}
		return false, s.fail(msg.ID, codeMethodNotFound, "method not found: "+msg.Method)
	}
	result, err := h(s, msg.Params)
	if err != nil {
		var re *rpcError
		if !errors.As(err, &re) {
			return false, err
		}
		return false, s.fail(msg.ID, re.Code, re.Message)
	}
	return false, s.reply(msg.ID, result)
}

func capabilities() map[string]any {
	return map[string]any{
		"positionEncoding": "utf-16",
		"textDocumentSync": map[string]any{"openClose": true, "change": 2, "save": true},
		"hoverProvider":    true, "definitionProvider": true, "referencesProvider": true,
		"documentSymbolProvider": true, "workspaceSymbolProvider": true,
		"workspace": map[string]any{
			"textDocumentContent": map[string]any{"schemes": []string{pkgScheme}},
		},
		"completionProvider": map[string]any{
			"triggerCharacters": []string{".", ":"},
		},
		"signatureHelpProvider": map[string]any{
			"triggerCharacters": []string{" ", "("}, "retriggerCharacters": []string{","},
		},
		"renameProvider":                  map[string]any{"prepareProvider": true},
		"documentFormattingProvider":      true,
		"documentRangeFormattingProvider": true,
		"codeActionProvider":              map[string]any{"codeActionKinds": []string{"quickfix", "source.fixAll"}},
		"inlayHintProvider":               map[string]any{},
		"semanticTokensProvider": map[string]any{
			"legend": semanticLegend(),
			"range":  true, "full": true,
		},
	}
}

// uriPath is the file path a file URI names, percent-decoded; other
// schemes (an unsaved buffer) have no path.
func uriPath(uri string) string {
	u, err := url.Parse(uri)
	if err != nil || u.Scheme != "file" {
		return ""
	}
	p := u.Path
	if runtime.GOOS == "windows" && len(p) >= 3 && p[0] == '/' && p[2] == ':' {
		p = p[1:] // file:///C:/x names C:/x
	}
	return filepath.FromSlash(p)
}

// pathURI is the file URI of an absolute path, percent-encoded.
func pathURI(path string) string {
	p := filepath.ToSlash(path)
	if !strings.HasPrefix(p, "/") {
		p = "/" + p // a Windows drive path
	}
	return (&url.URL{Scheme: "file", Path: p}).String()
}

// pkgScheme is the URI scheme of the files of fetched packages: they exist
// only in the workspace's package store, and the client reads them with
// workspace/textDocumentContent.
const pkgScheme = "hipkg"

// pkgFile is the file a hipkg URI names: the file at slash-separated path
// rel of the fetched package pkg, as the workspace directory workspace
// resolves it.
type pkgFile struct{ workspace, pkg, rel string }

// uri is hipkg:///pkg/rel?workspace=dir.
func (f pkgFile) uri() string {
	q := url.Values{"workspace": {f.workspace}}
	return (&url.URL{Scheme: pkgScheme, Path: "/" + f.pkg + "/" + f.rel, RawQuery: q.Encode()}).String()
}

// parsePkgURI is the package file a hipkg URI names.
func parsePkgURI(uri string) (pkgFile, bool) {
	u, err := url.Parse(uri)
	if err != nil || u.Scheme != pkgScheme {
		return pkgFile{}, false
	}
	pkg, rel, ok := strings.Cut(strings.TrimPrefix(u.Path, "/"), "/")
	f := pkgFile{workspace: u.Query().Get("workspace"), pkg: pkg, rel: rel}
	return f, ok && f.workspace != "" && pkg != "" && rel != ""
}

// imports are the import search of f's module: the selected packages of
// f's workspace. A package module imports only its own modules and those
// of the packages it requires, which resolution checked.
func (f pkgFile) imports() (compiler.Imports, error) {
	w, err := pkgs.Discover(filepath.Join(f.workspace, pkgs.ManifestFile))
	if err != nil {
		return compiler.Imports{}, err
	}
	if w == nil || w.Dir != f.workspace {
		return compiler.Imports{}, fmt.Errorf("%s is not a workspace", f.workspace)
	}
	return compiler.Imports{Packages: w.Graph.Roots(), Workspace: w.Dir}, nil
}

// text is f's text, read from the workspace's package store.
func (f pkgFile) text() (string, error) {
	im, err := f.imports()
	if err != nil {
		return "", err
	}
	root, ok := im.Packages[f.pkg]
	if !ok || root.Dir != "" {
		return "", fmt.Errorf("workspace %s has no fetched package %s", f.workspace, f.pkg)
	}
	data, _, err := root.ReadFile(f.pkg, f.rel)
	return string(data), err
}

// update records a new text for uri: the CST follows at once, and an
// analysis is scheduled after the quiet period.
func (s *client) update(uri string, version int, text string) {
	h := hash.Bytes([]byte(text))
	f, perr := syntax.Parse([]byte(text), h) // the partial tree; errors come with the analysis
	if f == nil {
		f = &syntax.File{Source: []byte(text), FileHash: h}
	}
	toks, _ := syntax.Lex([]byte(text), h) // lexical errors come with the analysis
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
	d.Version, d.Text, d.Hash, d.File, d.ParseErr, d.Tokens, d.an = version, text, h, f, perr, toks, nil
	d.ready, d.closed = make(chan struct{}), false
	gen := d.gen
	d.timer = time.AfterFunc(s.opt.Debounce, func() { s.run(d, gen) })
}

// release wakes the requests waiting on d's current generation; the caller
// holds s.mu.
func (s *client) release(d *document) {
	if d.ready != nil && !d.closed {
		close(d.ready)
		d.closed = true
	}
}

// run analyses generation gen of d unless a later change superseded it,
// and publishes the diagnostics of a result that is still current.
func (s *client) run(d *document, gen uint64) {
	d.runMu.Lock()
	defer d.runMu.Unlock()
	s.mu.Lock()
	if d.gen != gen {
		s.mu.Unlock()
		return // stale: the later change has its own run scheduled
	}
	text, h, path, uri, version := d.Text, d.Hash, d.Path, d.URI, d.Version
	dirs := s.modulePath(path)
	s.mu.Unlock()
	imports, importErr := compiler.Imports{Dirs: dirs}, error(nil)
	if f, ok := parsePkgURI(uri); ok {
		imports, importErr = f.imports()
	} else if path != "" {
		imports, importErr = compiler.DiscoverImports(path, dirs)
	}
	an := analyze(text, h, path, uri, imports, importErr)
	s.mu.Lock()
	if d.gen != gen || s.docs[d.URI] != d {
		s.mu.Unlock()
		return // superseded while running: discard
	}
	d.an = an
	if an.idx != nil {
		d.good = an
	}
	s.release(d)
	s.mu.Unlock()
	_ = s.notify("textDocument/publishDiagnostics", map[string]any{
		"uri": d.URI, "version": version, "diagnostics": an.diags,
	})
}

// view is an open document with the analysis of its current text (nil
// for a document that is not open) and the latest analysis that indexed
// its semantics: an itself, or that of an earlier text when the current
// one does not elaborate.
type view struct {
	doc  *document
	an   *analysis
	good *analysis
}

// analyzed returns the document at uri with the analysis of its current
// text, waiting for a pending analysis to finish.
func (s *client) analyzed(uri string) view {
	for {
		s.mu.Lock()
		d := s.docs[uri]
		if d == nil {
			s.mu.Unlock()
			return view{}
		}
		if d.an != nil {
			v := view{doc: d, an: d.an, good: d.good}
			s.mu.Unlock()
			return v
		}
		ready := d.ready
		s.mu.Unlock()
		<-ready
	}
}

// current is the document at uri without waiting for its analysis: the
// requests answered from its text and syntax tree.
func (s *client) current(uri string) *document {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.docs[uri]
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
	return text[identStart(text, off):identEnd(text, off)]
}

// identStart is the start of the identifier text ends with before off.
func identStart(text string, off int) int {
	for off > 0 {
		r, size := utf8.DecodeLastRuneInString(text[:off])
		if !isIdentRune(r) {
			break
		}
		off -= size
	}
	return off
}

// identEnd is the end of the identifier text continues with at off.
func identEnd(text string, off int) int {
	for off < len(text) {
		r, size := utf8.DecodeRuneInString(text[off:])
		if !isIdentRune(r) {
			break
		}
		off += size
	}
	return off
}

func isIdentByte(b byte) bool {
	return b == '_' || b == '\'' || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}
