// Package spec reads domain specifications written as typed HILANG values:
// structure literals, lists, strings used as names and integers, as the
// domain view evaluates them. Every error is a diagnostic at the value's
// source span.
package spec

import (
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Reader reads the fields of specification values; the first error
// sticks.
type Reader struct {
	View *domains.View
	Code string // diagnostic code
	Decl string // the declaration the specification belongs to
	err  error
}

// Err is the first error the reader met.
func (r *Reader) Err() error { return r.err }

// Fail records an error at span.
func (r *Reader) Fail(span ir.Span, format string, args ...any) {
	if r.err == nil {
		r.err = domains.Diagnostic(r.Code, span, r.Decl+": "+format, args...)
	}
}

// Field is a field of a structure value.
func (r *Reader) Field(v domains.Value, name string) domains.Value {
	f, ok := r.View.Field(v, name)
	if !ok {
		r.Fail(v.Span, "%s has no field %s (or is not a constant structure)", v, name)
	}
	if f.Span == (ir.Span{}) {
		f.Span = v.Span
	}
	return f
}

// Str is a String value.
func (r *Reader) Str(v domains.Value) string {
	if v.Kind != domains.VStr {
		r.Fail(v.Span, "expected a String constant, found %s", v)
	}
	return v.Str
}

// Int is an Int or Nat value.
func (r *Reader) Int(v domains.Value) int64 {
	if v.Kind != domains.VInt && v.Kind != domains.VNat {
		r.Fail(v.Span, "expected an integer constant, found %s", v)
	}
	return v.Int
}

// Bool is a Bool value.
func (r *Reader) Bool(v domains.Value) bool {
	if v.Kind != domains.VBool {
		r.Fail(v.Span, "expected a Bool constant, found %s", v)
	}
	return v.Bool
}

// List is the elements of a std::list value.
func (r *Reader) List(v domains.Value) []domains.Value {
	var out []domains.Value
	at := v
	for at.Kind == domains.VCtor {
		switch {
		case strings.HasSuffix(at.Name, "Nil") && len(at.Fields) == 0:
			return out
		case strings.HasSuffix(at.Name, "Cons") && len(at.Fields) == 2:
			out = append(out, at.Fields[0])
			at = at.Fields[1]
		default:
			r.Fail(v.Span, "expected a constant List, found %s", v)
			return nil
		}
	}
	r.Fail(v.Span, "expected a constant List, found %s", v)
	return nil
}

// Strings is a List String.
func (r *Reader) Strings(v domains.Value) []string {
	var out []string
	for _, e := range r.List(v) {
		out = append(out, r.Str(e))
	}
	return out
}

// Ctor is the unqualified constructor name of a data value.
func (r *Reader) Ctor(v domains.Value) string {
	if v.Kind != domains.VCtor {
		r.Fail(v.Span, "expected a constant constructor, found %s", v)
		return ""
	}
	n := v.Name
	if i := strings.LastIndex(n, "::"); i >= 0 {
		n = n[i+2:]
	}
	return n
}

// Global is the function a value names (a VGlobal or a reference to a
// declared function).
func (r *Reader) Global(v domains.Value) *core.Decl {
	if v.Kind == domains.VGlobal {
		if d := r.View.Decl(v.Name); d != nil {
			return d
		}
	}
	r.Fail(v.Span, "expected a function name, found %s", v)
	return nil
}
