package compiler

import (
	"encoding/json"
	"testing"
)

type locatedDiagnostic struct {
	Severity string `json:"severity"`
	Code     string `json:"code"`
	Message  string `json:"message"`
	Span     struct {
		File string `json:"file"`
		Line int    `json:"line"`
		Col  int    `json:"col"`
		Lo   uint32 `json:"lo"`
		Hi   uint32 `json:"hi"`
	} `json:"span"`
}

func compileError(t *testing.T, src string) locatedDiagnostic {
	t.Helper()
	_, rep, err := Compile([]byte(src), Options{Emit: "check", Solver: "z3", SourcePath: "dir/prog.hi"})
	if err == nil {
		t.Fatal("compiled an erroneous program")
	}
	for _, line := range rep.Diagnostics {
		var d locatedDiagnostic
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		if d.Severity == "error" {
			return d
		}
	}
	t.Fatalf("no error diagnostic in %v", rep.Diagnostics)
	return locatedDiagnostic{}
}

func TestErrorsCarryTheirSourceLocation(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, src, code string
		line, col       int
	}{
		{"syntax", "module m where\n  total fn f : Int =\n    1 + )\n", "E.SYNTAX", 3, 9},
		{"type", "module m where\n  total fn f : Int\n    = true\n", "E.ELABORATE", 3, 7},
	} {
		d := compileError(t, tc.src)
		if d.Code != tc.code || d.Span.File != "dir/prog.hi" || d.Span.Line != tc.line || d.Span.Col != tc.col {
			t.Errorf("%s error: %+v, want %s at dir/prog.hi:%d:%d", tc.name, d, tc.code, tc.line, tc.col)
		}
	}
}

func TestLineColCountsCodePointsAndLineEndings(t *testing.T) {
	t.Parallel()
	src := []byte("a\r\nλb\rc\nd")
	for _, tc := range []struct{ off, line, col int }{
		{0, 1, 1}, {3, 2, 1}, {5, 2, 2}, {7, 3, 1}, {9, 4, 1}, {100, 4, 2},
	} {
		if line, col := LineCol(src, tc.off); line != tc.line || col != tc.col {
			t.Errorf("LineCol(%d) = %d:%d, want %d:%d", tc.off, line, col, tc.line, tc.col)
		}
	}
}
