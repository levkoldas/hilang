package compiler

import (
	"encoding/json"
	"strconv"
	"strings"
	"unicode/utf8"
)

type jsonFact struct {
	Kind  string `json:"kind"`
	Value string `json:"value"`
}

// Field order and the empty fix field are part of the wire format.
const (
	diagnosticPrefix    = `{"severity":`
	diagnosticCode      = `,"code":`
	diagnosticSpanFile  = `,"span":{"file":`
	diagnosticSpanLine  = `,"line":`
	diagnosticSpanCol   = `,"col":`
	diagnosticSpanLo    = `,"lo":`
	diagnosticSpanHi    = `,"hi":`
	diagnosticMessage   = `},"message":`
	diagnosticFacts     = `,"facts":[`
	diagnosticSuffix    = `],"fixes":[]}`
	diagnosticFactKind  = `{"kind":`
	diagnosticFactValue = `,"value":`
)

func diagnosticLineSize(severity, code, message string, span diagSpan, facts []jsonFact) int {
	size := len(diagnosticPrefix+diagnosticCode+diagnosticSpanFile+diagnosticSpanLine+diagnosticSpanCol+
		diagnosticSpanLo+diagnosticSpanHi+diagnosticMessage+diagnosticFacts+diagnosticSuffix) +
		8 + len(severity) + len(code) + len(message) + len(span.File) + 4*10
	for _, f := range facts {
		size += len(diagnosticFactKind+diagnosticFactValue) + 5 + len(f.Kind) + len(f.Value)
	}
	return size + max(0, len(facts)-1)
}

func diagnosticLine(severity, code, message string, span diagSpan, facts ...jsonFact) string {
	var out strings.Builder
	out.Grow(diagnosticLineSize(severity, code, message, span, facts))
	writeDiagnosticLine(&out, severity, code, message, span, facts)
	return out.String()
}

// diagnosticBatch publishes each line as a substring of an append-only
// chunk. Finished chunks stay live through those strings, not the builder.
type diagnosticBatch struct {
	text strings.Builder
}

func (b *diagnosticBatch) line(severity, code, message string, span diagSpan, facts []jsonFact) string {
	const chunkSize = 8 << 10
	out := &b.text
	size := diagnosticLineSize(severity, code, message, span, facts)
	if out.Cap()-out.Len() < size {
		out.Reset()
		out.Grow(max(size, chunkSize))
	}
	start := out.Len()
	writeDiagnosticLine(out, severity, code, message, span, facts)
	return out.String()[start:]
}

func writeDiagnosticLine(out *strings.Builder, severity, code, message string, span diagSpan, facts []jsonFact) {
	var digits [20]byte
	out.WriteString(diagnosticPrefix)
	writeDiagnosticString(out, severity)
	out.WriteString(diagnosticCode)
	writeDiagnosticString(out, code)
	out.WriteString(diagnosticSpanFile)
	writeDiagnosticString(out, span.File)
	out.WriteString(diagnosticSpanLine)
	out.Write(strconv.AppendInt(digits[:0], int64(span.Line), 10))
	out.WriteString(diagnosticSpanCol)
	out.Write(strconv.AppendInt(digits[:0], int64(span.Col), 10))
	out.WriteString(diagnosticSpanLo)
	out.Write(strconv.AppendUint(digits[:0], uint64(span.Lo), 10))
	out.WriteString(diagnosticSpanHi)
	out.Write(strconv.AppendUint(digits[:0], uint64(span.Hi), 10))
	out.WriteString(diagnosticMessage)
	writeDiagnosticString(out, message)
	out.WriteString(diagnosticFacts)
	for i, f := range facts {
		if i != 0 {
			out.WriteByte(',')
		}
		out.WriteString(diagnosticFactKind)
		writeDiagnosticString(out, f.Kind)
		out.WriteString(diagnosticFactValue)
		writeDiagnosticString(out, f.Value)
		out.WriteByte('}')
	}
	out.WriteString(diagnosticSuffix)
}

func writeDiagnosticString(out *strings.Builder, s string) {
	for i := 0; i < len(s); {
		c := s[i]
		if c < utf8.RuneSelf {
			if c >= 0x20 && c != '"' && c != '\\' && c != '<' && c != '>' && c != '&' {
				i++
				continue
			}
		} else if r, n := utf8.DecodeRuneInString(s[i:]); (r != utf8.RuneError || n != 1) && r != '\u2028' && r != '\u2029' {
			i += n
			continue
		}
		// Leave escaping and invalid UTF-8 replacement to encoding/json
		// so the result follows the same rules as the old struct encoder.
		b, err := json.Marshal(s)
		if err != nil {
			panic(err) // marshaling a string cannot fail
		}
		out.Write(b)
		return
	}
	out.WriteByte('"')
	out.WriteString(s)
	out.WriteByte('"')
}

func infoLine(code, message string, facts ...jsonFact) string {
	return diagnosticLine("info", code, message, diagSpan{}, facts...)
}

func warningLine(code, message string, facts ...jsonFact) string {
	return diagnosticLine("warning", code, message, diagSpan{}, facts...)
}

func fact(kind, value string) jsonFact {
	return jsonFact{Kind: kind, Value: value}
}
