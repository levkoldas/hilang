package lsp

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/lint"
	"hilang/internal/pkgs"
	"hilang/internal/syntax"
)

// sourceFile is a module source the analysis read: the document itself or
// an import loaded through the module path, with the URI the client opens
// it by: a file URI, or the hipkg URI of a fetched package's file.
type sourceFile struct {
	path string
	uri  string
	text string
}

// analysis is the elaborated view of one document version.
type analysis struct {
	diags           []lspDiagnostic
	md              *core.ModuleData // nil when the module did not elaborate
	idx             *index
	files           map[hash.Hash]sourceFile
	openObligations bool
	// lints are the lint findings with their fixes, and lintDiags the
	// diagnostics reporting them.
	lints     []lint.Finding
	lintDiags []lspDiagnostic
}

// modulePath is the import search path for the document at path: its own
// directory, the workspace root, then the configured directories.
func (s *client) modulePath(path string) []string {
	var dirs []string
	if path != "" {
		dirs = append(dirs, filepath.Dir(path))
	}
	if s.opt.Root != "" {
		dirs = append(dirs, s.opt.Root)
	}
	return append(dirs, s.opt.ModulePath...)
}

// analyze parses, elaborates and kernel-checks a document, loading its
// imports with the compiler's module loader over imports: the packages of
// the document's workspace (compiler.DiscoverImports; importErr is why
// they could not be resolved) and the module path. Every syntax error is
// a diagnostic, as are a failed package resolution and an import of a
// package the workspace manifest does not require; an elaborated module
// also yields its coverage diagnostics, open obligations, proof notes and
// lints, and the semantic index.
func analyze(text string, h hash.Hash, path, uri string, imports compiler.Imports, importErr error) *analysis {
	an := &analysis{diags: []lspDiagnostic{}, files: map[hash.Hash]sourceFile{h: {path: path, uri: uri, text: text}}}
	if importErr == nil {
		importErr = imports.CheckSource(path, []byte(text))
	}
	if importErr != nil {
		an.diags = append(an.diags, lspDiagnostic{Severity: 1, Code: "E.PACKAGES", Source: "hilang", Message: importErr.Error()})
	}
	f, err := syntax.Parse([]byte(text), h)
	if err != nil {
		an.errorDiags("E.SYNTAX", err, h)
		return an
	}
	notes := proofNotes(f, text)
	resolve := compiler.ModuleResolver(imports, func(file string, src []byte) {
		var u string
		if pkg, rel, ok := pkgs.SplitFetchedFile(file); ok {
			u = pkgFile{workspace: imports.Workspace, pkg: pkg, rel: rel}.uri()
		} else {
			u = pathURI(file)
		}
		an.files[hash.Bytes(src)] = sourceFile{path: file, uri: u, text: string(src)}
	})
	m, err := core.ElaborateParsed(f, resolve)
	if err != nil {
		code := "E.ELABORATE"
		if errors.As(err, new(*core.AdmissionError)) {
			code = "E.KERNEL"
		}
		an.errorDiags(code, err, h)
		an.diags = append(an.diags, notes...)
		return an
	}
	md, err := core.CheckAndDecode(m, nil)
	if err != nil {
		an.errorDiags("E.KERNEL", err, h)
		an.diags = append(an.diags, notes...)
		return an
	}
	an.md = &md
	for _, d := range md.Diagnostics {
		an.diags = append(an.diags, an.diagAt(d.Span, 2, d.Code, d.Message, h))
	}
	for _, o := range md.Obligations {
		if !o.Discharged {
			an.openObligations = true
			an.diags = append(an.diags, an.diagAt(o.Span, 1, "E.OBLIGATION",
				fmt.Sprintf("%s obligation not discharged: %s", o.Kind, o.Goal), h))
		}
	}
	an.diags = append(an.diags, notes...)
	an.lints = lint.Run(lint.Input{Source: []byte(text), File: f, Module: &md, Resolve: resolve}, nil)
	for _, l := range an.lints {
		d := lspDiagnostic{Range: irSpanRange(text, l.Span), Severity: 2, Code: lintCode(l.Rule), Source: "hilint", Message: l.Message}
		if l.Rule == "unused-binding" || l.Rule == "unreachable-arm" {
			d.Tags = []int{tagUnnecessary}
		}
		an.lintDiags = append(an.lintDiags, d)
	}
	an.diags = append(an.diags, an.lintDiags...)
	// The CST again: elaboration expanded the macros of the first one.
	cst, _ := syntax.Parse([]byte(text), h)
	an.idx = buildIndex(&md, an.files, h, uri, cst)
	return an
}

// lintCode is the diagnostic code of a lint rule, as hilint reports it.
func lintCode(rule string) string {
	return "W.LINT." + strings.ToUpper(strings.ReplaceAll(rule, "-", "_"))
}

// proofNotes reports each `//!` proof note as information at its place.
func proofNotes(f *syntax.File, text string) []lspDiagnostic {
	var out []lspDiagnostic
	for _, c := range f.Comments {
		if c.Kind == syntax.CommentProofNote {
			out = append(out, lspDiagnostic{Range: irSpanRange(text, c.Span), Severity: 3,
				Code: "I.PROOF", Source: "hilang", Message: strings.TrimSpace(c.Text)})
		}
	}
	return out
}

// errorDiags turns a failed phase's error into diagnostics: one per syntax
// error, or the located CORE diagnostic.
func (an *analysis) errorDiags(code string, err error, h hash.Hash) {
	if errs := syntax.Errors(err); len(errs) > 0 {
		for _, e := range errs {
			msg := e.Message
			if len(e.Expected) > 0 {
				msg += " (expected " + strings.Join(e.Expected, ", ") + ")"
			}
			an.diags = append(an.diags, an.diagAt(e.Span, 1, code, msg, h))
		}
		return
	}
	var cd core.Diagnostic
	if errors.As(err, &cd) {
		an.diags = append(an.diags, an.diagAt(cd.Span, 1, code, cd.Message, h))
		return
	}
	an.diags = append(an.diags, lspDiagnostic{Severity: 1, Code: code, Source: "hilang", Message: err.Error()})
}

// diagAt locates a diagnostic. One in an imported module names its file
// and position in the message and sits at the document's start.
func (an *analysis) diagAt(span ir.Span, severity int, code, msg string, h hash.Hash) lspDiagnostic {
	d := lspDiagnostic{Severity: severity, Code: code, Source: "hilang", Message: msg}
	switch src, ok := an.files[span.File]; {
	case span.File == h:
		d.Range = irSpanRange(an.files[h].text, span)
	case ok:
		p := offsetPosition(src.text, int(span.Lo))
		d.Message = fmt.Sprintf("%s:%d:%d: %s", src.path, p.Line+1, p.Character+1, msg)
	}
	return d
}
