package toolkit

import (
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/ir"
)

// Span is the JSON form of a source span: the file's path, the 1-based
// line and column (Unicode code points) of Lo, and the byte range [Lo, Hi).
// A span without a source location has an empty file and zero fields.
type Span struct {
	File string `json:"file"`
	Line int    `json:"line"`
	Col  int    `json:"col"`
	Lo   uint32 `json:"lo"`
	Hi   uint32 `json:"hi"`
}

// Fact is a structured diagnostic fact (proof state, grade, type, ...).
type Fact struct {
	Kind  string `json:"kind"`
	Value string `json:"value"`
}

// Edit is one deterministic source edit.
type Edit struct {
	Span Span   `json:"span"`
	Text string `json:"text"`
}

// Fix is a suggested remediation.
type Fix struct {
	Title string `json:"title"`
	Edits []Edit `json:"edits"`
}

// Diagnostic is the stable structured diagnostic schema from §7.1.
type Diagnostic struct {
	Severity string `json:"severity"`
	Code     string `json:"code"`
	Span     Span   `json:"span"`
	Message  string `json:"message"`
	Facts    []Fact `json:"facts"`
	Fixes    []Fix  `json:"fixes"`
}

// NewDiagnostic creates a diagnostic with non-nil fact and fix arrays.
func NewDiagnostic(severity, code string, span Span, message string) Diagnostic {
	return Diagnostic{
		Severity: severity, Code: code, Span: span, Message: message,
		Facts: []Fact{}, Fixes: []Fix{},
	}
}

// WithFact attaches a fact and returns the diagnostic.
func (d Diagnostic) WithFact(kind, value string) Diagnostic {
	d.Facts = append(d.Facts, Fact{Kind: kind, Value: value})
	return d
}

// WithFix attaches a fix and returns the diagnostic.
func (d Diagnostic) WithFix(title string, edits ...Edit) Diagnostic {
	d.Fixes = append(d.Fixes, Fix{Title: title, Edits: append([]Edit{}, edits...)})
	return d
}

// SourceSpan converts an IR span within src, the file at path, to its JSON
// form.
func SourceSpan(path string, src []byte, s ir.Span) Span {
	line, col := compiler.LineCol(src, int(s.Lo))
	return Span{File: path, Line: line, Col: col, Lo: s.Lo, Hi: s.Hi}
}

func emitDiagnostics(w io.Writer, diags []Diagnostic) {
	if w == nil || len(diags) == 0 {
		return
	}
	for _, d := range diags {
		if d.Facts == nil {
			d.Facts = []Fact{}
		}
		if d.Fixes == nil {
			d.Fixes = []Fix{}
		}
		sort.SliceStable(d.Facts, func(i, j int) bool {
			if d.Facts[i].Kind != d.Facts[j].Kind {
				return d.Facts[i].Kind < d.Facts[j].Kind
			}
			return d.Facts[i].Value < d.Facts[j].Value
		})
		sort.SliceStable(d.Fixes, func(i, j int) bool { return d.Fixes[i].Title < d.Fixes[j].Title })
		b, err := json.Marshal(d)
		if err != nil {
			continue
		}
		fmt.Fprintln(w, string(b))
	}
}

// ParseDiagnosticLine interprets a compiler diagnostic string. Structured
// JSON lines are decoded into the stable schema; other lines become plain
// messages with the supplied default code.
func ParseDiagnosticLine(line, defaultCode string) Diagnostic {
	trimmed := strings.TrimSpace(line)
	if strings.HasPrefix(trimmed, "{") {
		var d Diagnostic
		if err := json.Unmarshal([]byte(trimmed), &d); err == nil && d.Code != "" {
			if d.Severity == "" {
				d.Severity = "error"
			}
			if d.Facts == nil {
				d.Facts = []Fact{}
			}
			if d.Fixes == nil {
				d.Fixes = []Fix{}
			}
			return d
		}
	}
	return NewDiagnostic("error", defaultCode, Span{}, trimmed)
}
