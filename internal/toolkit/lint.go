package toolkit

import (
	"hilang/internal/core"
	"hilang/internal/lint"
	"hilang/internal/syntax"
)

// lintFinding is one lint finding located in its source.
type lintFinding struct {
	Rule    string
	Decl    string
	Message string
	Span    Span
	Fix     string
	Edits   []Edit
}

// Lint runs the rules (all when only is empty) over one source.
func Lint(src Source, only map[string]bool) ([]lintFinding, error) {
	f, err := syntax.Parse(src.Data, src.Hash)
	if err != nil {
		return nil, err
	}
	m, err := core.ElaborateParsed(f, nil)
	if err != nil {
		return nil, err
	}
	md, err := core.Decode(m)
	if err != nil {
		return nil, err
	}
	found := lint.Run(lint.Input{Source: src.Data, File: f, Module: &md}, only)
	out := make([]lintFinding, len(found))
	for i, f := range found {
		edits := make([]Edit, len(f.Edits))
		for j, e := range f.Edits {
			edits[j] = Edit{Span: SourceSpan(src.Path, src.Data, e.Span), Text: e.Text}
		}
		out[i] = lintFinding{Rule: f.Rule, Decl: f.Decl, Message: f.Message,
			Span: SourceSpan(src.Path, src.Data, f.Span), Fix: f.Fix, Edits: edits}
	}
	return out, nil
}
