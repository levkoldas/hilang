package compiler

import (
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
	"hilang/std"
)

// diagSpan is the wire form of a diagnostic location: the file's path (its
// content hash only when no path is known), the 1-based line and column of
// Lo, and the byte range [Lo, Hi).
type diagSpan struct {
	File      string
	Line, Col int
	Lo, Hi    uint32
}

// LineCol maps a byte offset of src to its 1-based line and column. Lines
// end at "\n", "\r\n" or "\r"; columns count Unicode code points. An offset
// past the end maps to the position after the last byte.
func LineCol(src []byte, offset int) (line, col int) {
	offset = min(max(offset, 0), len(src))
	line, col = 1, 1
	for i := 0; i < offset; {
		switch c := src[i]; {
		case c == '\n':
			line, col = line+1, 1
			i++
		case c == '\r':
			if i+1 < len(src) && src[i+1] == '\n' {
				i++
				if i == offset {
					return line, col
				}
			}
			line, col = line+1, 1
			i++
		case c < utf8.RuneSelf:
			col++
			i++
		default:
			_, n := utf8.DecodeRune(src[i:])
			col++
			i += n
		}
	}
	return line, col
}

// sourceFile is a source the locator knows: path is where it was read
// (diagnostics name it), debug the location-independent name the
// artifact's debug information records.
type sourceFile struct {
	path, debug string
	src         []byte
}

// locator resolves the content-addressed spans of the compiled source and
// of every module it imports to file paths and line/column positions.
type locator struct {
	files map[hash.Hash]sourceFile
	// primary names the compiled file: its path, or its content hash when
	// it has none.
	primary string
	// primaryDebug is the compiled file's debug name.
	primaryDebug string
}

// newLocator locates the compiled source src read from path. Its debug
// name is the file's base name: the artifact records no directory, so
// it is the same wherever the source is built (A11).
func newLocator(path string, src []byte, source hash.Hash) *locator {
	primary := path
	if primary == "" {
		primary = source.String()
	}
	debug := filepath.Base(primary)
	return &locator{files: map[hash.Hash]sourceFile{source: {path: path, debug: debug, src: src}}, primary: primary, primaryDebug: debug}
}

// add records an imported module's source under its content hash: path
// is the file read, rel its path under the module-path directory that
// holds it (a/b.hi for module a::b), the name its debug information
// records.
func (l *locator) add(path, rel string, src []byte) {
	l.files[hash.Bytes(src)] = sourceFile{path: path, debug: filepath.ToSlash(rel), src: src}
}

// debugPosition is the debug name, line and column of s; ok is false for
// a span outside every known source.
func (l *locator) debugPosition(s ir.Span) (file string, line, col int, ok bool) {
	f, ok := l.files[s.File]
	if !ok {
		return "", 0, 0, false
	}
	line, col = LineCol(f.src, int(s.Lo))
	return f.debug, line, col, true
}

func (l *locator) span(s ir.Span) diagSpan {
	out := diagSpan{Lo: s.Lo, Hi: s.Hi}
	f, ok := l.file(s.File)
	if !ok {
		if s.File != (hash.Hash{}) {
			out.File = s.File.String()
		}
		return out
	}
	out.File = f.path
	out.Line, out.Col = LineCol(f.src, int(s.Lo))
	return out
}

// file is the source a diagnostic's span with content hash h lies in:
// the compiled file, an imported one, or a standard library module, which
// the compiler reads from its embedded sources (std/list.hi for
// std::list) rather than from disk.
func (l *locator) file(h hash.Hash) (sourceFile, bool) {
	if f, ok := l.files[h]; ok {
		return f, true
	}
	f, ok := stdSources()[h]
	return f, ok
}

// stdSources indexes the standard library's embedded sources by content.
var stdSources = sync.OnceValue(func() map[hash.Hash]sourceFile {
	out := map[hash.Hash]sourceFile{}
	for _, path := range std.Modules() {
		src, ok := std.Source(path)
		if !ok {
			continue
		}
		name := "std/" + strings.TrimPrefix(path, std.Prefix) + ".hi"
		out[hash.Bytes(src)] = sourceFile{path: name, debug: name, src: src}
	}
	return out
})

// syntaxErrors are the located diagnostics of every syntax error in err.
func (l *locator) syntaxErrors(code string, err error) []string {
	list := syntax.Errors(err)
	out := make([]string, 0, len(list))
	for _, se := range list {
		facts := make([]jsonFact, 0, len(se.Expected))
		for _, e := range se.Expected {
			facts = append(facts, fact("expected", e))
		}
		out = append(out, diagnosticLine("error", code, se.Message, l.span(se.Span), facts...))
	}
	return out
}

// errorSpan locates a syntax or kernel error; other errors have no source
// location. The message is the error's own text without location prefixes.
func (l *locator) errorSpan(err error) (diagSpan, string, []jsonFact, bool) {
	var se *syntax.Error
	if errors.As(err, &se) {
		facts := make([]jsonFact, 0, len(se.Expected))
		for _, e := range se.Expected {
			facts = append(facts, fact("expected", e))
		}
		return l.span(se.Span), se.Message, facts, true
	}
	var cd core.Diagnostic
	if errors.As(err, &cd) {
		return l.span(cd.Span), cd.Message, []jsonFact{fact("kernel-code", cd.Code)}, true
	}
	return diagSpan{}, "", nil, false
}
