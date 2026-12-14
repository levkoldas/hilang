package compiler

import (
	"encoding/json"
	"testing"
)

func TestDiagnosticLineMatchesJSON(t *testing.T) {
	t.Parallel()
	type diagnosticWire struct {
		Severity string          `json:"severity"`
		Code     string          `json:"code"`
		Span     json.RawMessage `json:"span"`
		Message  string          `json:"message"`
		Facts    []jsonFact      `json:"facts"`
		Fixes    []struct{}      `json:"fixes"`
	}
	var batch diagnosticBatch
	span := diagSpan{File: "dir/λ.hi", Line: 3, Col: 7, Lo: 41, Hi: 4294967295}
	var lines, expected []string
	check := func(text string, facts []jsonFact) {
		t.Helper()
		want, err := json.Marshal(diagnosticWire{
			Severity: text, Code: text, Span: json.RawMessage(`{"file":"dir/λ.hi","line":3,"col":7,"lo":41,"hi":4294967295}`),
			Message: text, Facts: facts, Fixes: []struct{}{},
		})
		if err != nil {
			t.Fatal(err)
		}
		if got := diagnosticLine(text, text, text, span, facts...); got != string(want) {
			t.Fatalf("diagnostic for %q:\ngot  %s\nwant %s", text, got, want)
		}
		lines = append(lines, batch.line(text, text, text, span, facts))
		expected = append(expected, string(want))
	}
	check("a diagnostic without facts", []jsonFact{})
	for _, text := range []string{"", "normal ASCII", "<tag> & \"quote\"", "λ🙂\u2028\u2029\uFFFD", "\xf0\x9f\x92\xff"} {
		check(text, []jsonFact{fact(text, "first"), fact("second", text)})
	}
	for b := range 256 {
		text := string([]byte{byte(b)})
		check(text, []jsonFact{fact(text, text)})
	}
	for i, want := range expected {
		if lines[i] != want {
			t.Fatalf("batched diagnostic %d: got %s, want %s", i, lines[i], want)
		}
	}
}
