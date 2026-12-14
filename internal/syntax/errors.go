package syntax

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Error is a structured lexical or parse diagnostic. Span covers the
// offending text; Expected lists the token spellings the parser would have
// accepted at the failure point.
type Error struct {
	Message  string
	File     hash.Hash
	Offset   int
	Line     int
	Column   int
	Span     ir.Span
	Expected []string
}

func (e *Error) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s:%d:%d: %s", shortHash(e.File), e.Line, e.Column, e.Message)
	if len(e.Expected) > 0 {
		fmt.Fprintf(&b, " (expected %s)", strings.Join(e.Expected, ", "))
	}
	return b.String()
}

// ErrorList is every diagnostic of one lexing or parsing run, in source
// order. errors.As finds its first *Error; ranging over the list reports
// all of them.
type ErrorList []*Error

func (l ErrorList) Error() string {
	var b strings.Builder
	for i, e := range l {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(e.Error())
	}
	return b.String()
}

// Unwrap exposes the individual errors to errors.Is and errors.As.
func (l ErrorList) Unwrap() []error {
	out := make([]error, len(l))
	for i, e := range l {
		out[i] = e
	}
	return out
}

// Errors returns the syntax errors carried by err: every element of an
// ErrorList, or a single *Error. It returns nil for other errors.
func Errors(err error) []*Error {
	var list ErrorList
	if errors.As(err, &list) {
		return list
	}
	var one *Error
	if errors.As(err, &one) {
		return []*Error{one}
	}
	return nil
}

// sorted orders the list by source offset; errors at one offset keep their
// discovery order.
func (l ErrorList) sorted() ErrorList {
	slices.SortStableFunc(l, func(a, b *Error) int { return a.Offset - b.Offset })
	return l
}

func shortHash(h hash.Hash) string {
	s := h.String()
	if len(s) > 12 {
		return s[:12]
	}
	return s
}

func newError(msg string, line, column, offset int, file hash.Hash, expected []string) *Error {
	return newSpanError(msg, line, column, offset, offset+1, file, expected)
}

func newSpanError(msg string, line, column, lo, hi int, file hash.Hash, expected []string) *Error {
	sorted := slices.Clone(expected)
	slices.Sort(sorted)
	sorted = slices.Compact(sorted)
	if hi <= lo {
		hi = lo + 1
	}
	return &Error{
		Message: msg, Offset: lo, Line: line, Column: column,
		Span:     ir.Span{File: file, Lo: uint32(lo), Hi: uint32(hi)},
		Expected: sorted, File: file,
	}
}

// errorAt locates a diagnostic for a CST node by its span in the file's
// normalized source.
func errorAt(f *File, span ir.Span, msg string) *Error {
	line, col := lineColumn(f.Source, int(span.Lo))
	return newSpanError(msg, line, col, int(span.Lo), int(span.Hi), f.FileHash, nil)
}

// lineColumn converts a byte offset to a 1-based line and rune column, with
// tab stops every 8 columns as in the lexer.
func lineColumn(src []byte, off int) (line, col int) {
	off = min(off, len(src))
	line, col = 1, 1
	for i := 0; i < off; {
		c := src[i]
		switch {
		case c == '\n':
			line, col = line+1, 1
			i++
		case c == '\r':
			line, col = line+1, 1
			i++
			if i < off && src[i] == '\n' {
				i++
			}
		case c == '\t':
			col = ((col-1)/8+1)*8 + 1
			i++
		case c < 0x80:
			col++
			i++
		default:
			i++
			for i < off && src[i]&0xC0 == 0x80 {
				i++
			}
			col++
		}
	}
	return line, col
}
