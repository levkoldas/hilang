package verify

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// firstError is the first error diagnostic of a compiler report, located.
func firstError(diags []string) string {
	for _, line := range diags {
		var d struct {
			Severity, Code, Message string
			Span                    struct {
				File      string
				Line, Col int
			}
		}
		if json.Unmarshal([]byte(line), &d) == nil && d.Severity == "error" {
			if d.Span.File != "" {
				return fmt.Sprintf("%s:%d:%d: %s: %s", d.Span.File, d.Span.Line, d.Span.Col, d.Code, d.Message)
			}
			return d.Code + ": " + d.Message
		}
	}
	return ""
}

// entryNames are the declarations the backend runs as the program entry.
var entryNames = map[string]bool{"main": true, "hi_main": true, "@main": true}

// edit replaces src[Lo:Hi] by Text.
type edit struct {
	Lo, Hi int
	Text   string
}

// apply makes non-overlapping edits to src.
func apply(src []byte, edits []edit) []byte {
	sort.Slice(edits, func(i, j int) bool { return edits[i].Lo < edits[j].Lo })
	var b strings.Builder
	at := 0
	for _, e := range edits {
		b.Write(src[at:e.Lo])
		b.WriteString(e.Text)
		at = e.Hi
	}
	b.Write(src[at:])
	return []byte(b.String())
}

// parse parses a program under test.
func parse(src []byte) (*syntax.File, error) {
	return syntax.Parse(src, hash.Bytes(src))
}

// declIndent is the indentation of the module's declarations.
func declIndent(src []byte, f *syntax.File) string {
	for _, d := range f.Decls {
		lo := int(d.Span.Lo)
		start := strings.LastIndexByte(string(src[:lo]), '\n') + 1
		return strings.Repeat(" ", lo-start)
	}
	return "  "
}

// withEntry is src with its entry declarations removed and decl (one
// line) added as the new entry `hi_main`.
func withEntry(src []byte, f *syntax.File, decl string) []byte {
	var edits []edit
	for _, d := range f.Decls {
		if entryNames[d.Name] {
			edits = append(edits, edit{int(d.Span.Lo), int(d.Span.Hi), ""})
		}
	}
	out := apply(src, edits)
	if len(out) > 0 && out[len(out)-1] != '\n' {
		out = append(out, '\n')
	}
	return append(out, []byte(declIndent(src, f)+decl+"\n")...)
}

// literal is an Int literal valid in any expression position.
func literal(v int64) string {
	switch {
	case v >= 0:
		return fmt.Sprint(v)
	case v == -1<<63:
		return "(0 - 9223372036854775807 - 1)"
	default:
		return fmt.Sprintf("(0 - %d)", -v)
	}
}

// entryDecl is the declaration the backend runs as the program entry
// (backend.pickEntry): a function named main, hi_main or @main of at most
// one parameter, else the first function of one parameter, else the
// first of none; nil when the module has no function.
func entryDecl(f *syntax.File) *syntax.Decl {
	var fns []*syntax.Decl
	for i := range f.Decls {
		if d := &f.Decls[i]; d.Kind == syntax.DeclFn && d.Body != nil {
			fns = append(fns, d)
		}
	}
	for _, want := range []func(*syntax.Decl) bool{
		func(d *syntax.Decl) bool { return entryNames[d.Name] && len(runtimeBinders(d)) <= 1 },
		func(d *syntax.Decl) bool { return len(runtimeBinders(d)) == 1 },
		func(d *syntax.Decl) bool { return len(runtimeBinders(d)) == 0 },
	} {
		for _, d := range fns {
			if want(d) {
				return d
			}
		}
	}
	if len(fns) > 0 {
		return fns[0]
	}
	return nil
}

// IsProgram reports whether src has a function the backend can run.
func IsProgram(src []byte) bool {
	f, err := parse(src)
	return err == nil && entryDecl(f) != nil
}

// runtimeBinders are a declaration's explicit, runtime parameters.
func runtimeBinders(d *syntax.Decl) []syntax.Binder {
	var out []syntax.Binder
	for _, b := range d.Binders {
		if b.Kind == syntax.BinderExplicit && b.Mult != 0 {
			out = append(out, b)
		}
	}
	return out
}

// hasAttribute reports whether d carries attribute name.
func hasAttribute(d *syntax.Decl, name string) bool {
	for _, a := range d.Attributes {
		if a.Name == name {
			return true
		}
	}
	return false
}
