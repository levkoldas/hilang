// Package lint implements the CORE lints of hilint and the language
// server: each rule inspects an elaborated module and its syntax tree and
// reports findings with a fix-it, a set of byte-range edits of the source.
package lint

import (
	"bytes"
	"fmt"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Rules are the lint rules, in reporting order of the documentation.
var Rules = []string{"unused-binding", "shadowing", "redundant-refinement", "unreachable-arm", "wide-effect-row", "missing-total"}

// Edit replaces the source bytes of Span with Text.
type Edit struct {
	Span ir.Span
	Text string
}

// Finding is one finding of a rule, in declaration Decl (empty for a
// module-level finding), with its fix: Fix describes Edits.
type Finding struct {
	Rule    string
	Decl    string
	Message string
	Span    ir.Span
	Fix     string
	Edits   []Edit
}

// Input is a module to lint: its source, the syntax tree the elaborator
// expanded, the elaborated module, and the loader of its imports, which
// the rules that re-check a variant of the module use (nil: the module
// has no imports beyond the standard library).
type Input struct {
	Source  []byte
	File    *syntax.File
	Module  *core.ModuleData
	Resolve core.Resolver
}

// Run applies the rules (every rule when only is empty) to the
// declarations of in's own source; the declarations it imports are not
// linted. Findings are ordered by position.
func Run(in Input, only map[string]bool) []Finding {
	l := &linter{in: in, file: in.File.FileHash, only: only}
	byName := map[string]*syntax.Decl{}
	for i := range in.File.Decls {
		byName[in.File.Decls[i].Name] = &in.File.Decls[i]
	}
	for i := range in.Module.Decls {
		d := &in.Module.Decls[i]
		if d.Span.File != l.file {
			continue
		}
		l.decl = d.Name
		// A parameter is used where its scope reaches: the later
		// parameters' types, the result type, the contracts and the body.
		scope := map[string]*binder{}
		for _, p := range d.Params {
			l.walk(p.Type, scope)
			l.bind(scope, p.Name, p.Span, true)
		}
		l.walk(d.Result, scope)
		for _, c := range d.Contracts {
			l.walk(c.Term, scope)
		}
		l.walk(d.Metric, scope)
		l.walk(d.Body, scope)
		for i := len(d.Params) - 1; i >= 0; i-- {
			l.release(scope, d.Params[i].Name, d.Kind == "fn")
		}
		if sd := byName[d.Name]; sd != nil {
			l.refinements(sd)
			if d.Kind == "fn" && d.Body != nil {
				l.effectRow(sd, d)
				l.missingTotal(sd)
			}
		}
	}
	for _, diag := range in.Module.Diagnostics {
		if diag.Span.File == l.file && diag.Code == "core-coverage" && strings.HasPrefix(diag.Message, "inaccessible match arm") {
			l.decl = ""
			l.unreachableArm(diag)
		}
	}
	sort.SliceStable(l.out, func(i, j int) bool { return l.out[i].Span.Lo < l.out[j].Span.Lo })
	return l.out
}

type binder struct {
	name  string
	span  ir.Span
	param bool
	uses  []ir.Span
	outer *binder
}

type linter struct {
	in   Input
	file hash.Hash
	only map[string]bool
	decl string
	out  []Finding
}

func (l *linter) add(rule, msg string, span ir.Span, fix string, edits ...Edit) {
	if len(l.only) > 0 && !l.only[rule] {
		return
	}
	l.out = append(l.out, Finding{Rule: rule, Decl: l.decl, Message: msg, Span: span, Fix: fix, Edits: edits})
}

// line is the 1-based line of byte offset off of the source.
func (l *linter) line(off uint32) int {
	return bytes.Count(l.in.Source[:min(int(off), len(l.in.Source))], []byte{'\n'}) + 1
}

// nameSpan is the span of name's first occurrence as a whole word inside
// span (binder spans cover `(x : T)` or the whole `let`); false when the
// binder was not written in the source (the elaborator's temporaries carry
// '$' or another file's span).
func (l *linter) nameSpan(name string, span ir.Span) (ir.Span, bool) {
	src := l.in.Source
	if name == "" || strings.ContainsAny(name, "$#") || strings.HasPrefix(name, "_") ||
		span.File != l.file || span.Hi <= span.Lo || int(span.Hi) > len(src) {
		return ir.Span{}, false
	}
	text := string(src[span.Lo:span.Hi])
	for at := 0; ; {
		i := strings.Index(text[at:], name)
		if i < 0 {
			return ir.Span{}, false
		}
		lo, hi := at+i, at+i+len(name)
		if (lo == 0 || !isIdentByte(text[lo-1])) && (hi == len(text) || !isIdentByte(text[hi])) {
			return ir.Span{File: span.File, Lo: span.Lo + uint32(lo), Hi: span.Lo + uint32(hi)}, true
		}
		at = hi
	}
}

func isIdentByte(c byte) bool {
	return c == '_' || c == '\'' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}

func (l *linter) bind(scope map[string]*binder, name string, span ir.Span, param bool) {
	b := &binder{name: name, param: param, outer: scope[name]}
	ns, ok := l.nameSpan(name, span)
	if ok {
		b.span = ns
	}
	if b.outer != nil && ok && b.outer.span.Hi > 0 {
		// The uses join the rename's edits when the scope closes.
		fresh := l.freshName(name)
		l.add("shadowing", fmt.Sprintf("%s shadows the %s bound at line %d", name, name, l.line(b.outer.span.Lo)),
			ns, "rename to "+fresh, Edit{Span: ns, Text: fresh})
		b.name = fresh
	}
	scope[name] = b
}

// release closes a binder's scope: an unused one is reported, and a
// shadowing rename gains the edits of its uses.
func (l *linter) release(scope map[string]*binder, name string, reportUnused bool) {
	b := scope[name]
	if b == nil {
		return
	}
	scope[name] = b.outer
	if b.name != name {
		for i := len(l.out) - 1; i >= 0; i-- {
			if f := &l.out[i]; f.Rule == "shadowing" && f.Span.Lo == b.span.Lo {
				for _, u := range b.uses {
					f.Edits = append(f.Edits, Edit{Span: u, Text: b.name})
				}
				break
			}
		}
	}
	if reportUnused && len(b.uses) == 0 && b.span.Hi > 0 {
		l.add("unused-binding", name+" is never used", b.span, "rename to _"+name, Edit{Span: b.span, Text: "_" + name})
	}
}

func (l *linter) freshName(name string) string {
	for i := 1; ; i++ {
		cand := fmt.Sprintf("%s%d", name, i)
		if !bytes.Contains(l.in.Source, []byte(cand)) {
			return cand
		}
	}
}

func (l *linter) walk(t *core.Term, scope map[string]*binder) {
	if t == nil {
		return
	}
	switch t.Kind {
	case core.KVar:
		if b := scope[t.Name]; b != nil {
			b.uses = append(b.uses, t.Span)
		}
		return
	case core.KLet:
		if len(t.Args) > 0 {
			l.walk(t.Args[0], scope)
		}
		for _, b := range t.Binds {
			l.bind(scope, b.Name, b.Span, false)
		}
		for _, a := range t.Args[min(1, len(t.Args)):] {
			l.walk(a, scope)
		}
		for i := len(t.Binds) - 1; i >= 0; i-- {
			l.release(scope, t.Binds[i].Name, true)
		}
		return
	case core.KLam, core.KPi, core.KSigma:
		// The binder of a λ is reported unused; that of a dependent
		// type often names a position the type does not depend on.
		for _, b := range t.Binds {
			l.walk(b.Type, scope)
			l.bind(scope, b.Name, b.Span, true)
		}
		for _, a := range t.Args {
			l.walk(a, scope)
		}
		for i := len(t.Binds) - 1; i >= 0; i-- {
			l.release(scope, t.Binds[i].Name, t.Kind == core.KLam)
		}
		return
	case core.KMatch:
		for _, a := range t.Args {
			l.walk(a, scope)
		}
		for _, c := range t.Cases {
			var names []string
			var collect func(p *core.Pattern)
			collect = func(p *core.Pattern) {
				if p == nil {
					return
				}
				if p.Kind == core.PatVar && p.Name != "" {
					l.bind(scope, p.Name, p.Span, false)
					names = append(names, p.Name)
				}
				for _, a := range p.Args {
					collect(a)
				}
			}
			collect(c.Pattern)
			l.walk(c.Body, scope)
			for i := len(names) - 1; i >= 0; i-- {
				l.release(scope, names[i], true)
			}
		}
		return
	}
	for _, a := range t.Args {
		l.walk(a, scope)
	}
	for _, c := range t.Cases {
		l.walk(c.Body, scope)
	}
}

// accepted reports whether a variant of the module elaborates and checks.
func (l *linter) accepted(src string) bool {
	f, err := syntax.Parse([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return false
	}
	m, err := core.ElaborateParsed(f, l.in.Resolve)
	return err == nil && core.Check(m) == nil
}

// refinements reports parameter refinements the kernel proves from the
// base type alone: they constrain nothing.
func (l *linter) refinements(d *syntax.Decl) {
	for _, b := range d.Binders {
		t := b.Type
		if t == nil || t.Kind != syntax.TypeRefine || t.Left == nil || t.Pred == nil {
			continue
		}
		base := string(l.in.Source[t.Left.Span.Lo:t.Left.Span.Hi])
		probe := fmt.Sprintf("module lint::probe where\n  theorem redundant (%s : %s) : %s := by { omega }\n", t.Name, base, t.Pred)
		if l.accepted(probe) {
			l.add("redundant-refinement", fmt.Sprintf("%s holds for every %s", t.Pred, base), t.Span,
				"use "+base, Edit{Span: t.Span, Text: base})
		}
	}
}

// effectRow reports a declared row with labels the body never performs.
func (l *linter) effectRow(sd *syntax.Decl, d *core.Decl) {
	// `: T ! row` attaches the row to the result type.
	row := sd.Effect
	if row == nil && sd.Result != nil {
		row = sd.Result.Row
	}
	if row == nil || row.Tail != "" || d.Effect.Tail != "" || d.Body.Effect.Tail != "" {
		return
	}
	inferred := map[string]bool{}
	for _, lab := range d.Body.Effect.Labels {
		inferred[lab] = true
	}
	var extra, keep []string
	for _, lab := range d.Effect.Labels {
		if inferred[lab] {
			keep = append(keep, lab)
		} else {
			extra = append(extra, lab)
		}
	}
	if len(extra) == 0 {
		return
	}
	l.add("wide-effect-row", fmt.Sprintf("effects %s are declared but never performed", strings.Join(extra, ", ")),
		row.Span, "narrow the row", Edit{Span: row.Span, Text: "{" + strings.Join(keep, ", ") + "}"})
}

// missingTotal reports a function with neither `total` nor `partial` that
// the kernel accepts as total.
func (l *linter) missingTotal(sd *syntax.Decl) {
	for _, m := range sd.Modifiers {
		if m == "total" || m == "partial" {
			return
		}
	}
	src := l.in.Source
	at := int(sd.Span.Lo)
	if !bytes.HasPrefix(src[at:], []byte("fn ")) {
		return
	}
	variant := string(src[:at]) + "total " + string(src[at:])
	if l.accepted(variant) {
		span := ir.Span{File: sd.Span.File, Lo: sd.Span.Lo, Hi: sd.Span.Lo + 2}
		l.add("missing-total", sd.Name+" terminates but is not declared total", span, "declare total",
			Edit{Span: ir.Span{File: sd.Span.File, Lo: sd.Span.Lo, Hi: sd.Span.Lo}, Text: "total "})
	}
}

// unreachableArm reports an arm the earlier arms cover, deleting its line.
func (l *linter) unreachableArm(d core.Diagnostic) {
	var found *syntax.MatchCase
	var walk func(e *syntax.Expr)
	walk = func(e *syntax.Expr) {
		if e == nil || found != nil {
			return
		}
		for i := range e.Cases {
			if c := &e.Cases[i]; c.Body != nil && c.Body.Span.Lo == d.Span.Lo {
				found = c
				return
			}
		}
		for _, c := range []*syntax.Expr{e.Fn, e.Value, e.Body, e.Then, e.Else, e.Scrut} {
			walk(c)
		}
		for _, a := range e.Args {
			walk(a)
		}
		for i := range e.Cases {
			walk(e.Cases[i].Body)
		}
	}
	for i := range l.in.File.Decls {
		walk(l.in.File.Decls[i].Body)
	}
	if found == nil {
		l.add("unreachable-arm", d.Message, d.Span, "")
		return
	}
	src := l.in.Source
	lo, hi := int(found.Span.Lo), int(found.Span.Hi)
	for lo > 0 && src[lo-1] != '\n' {
		lo--
	}
	for hi < len(src) && src[hi] != '\n' {
		hi++
	}
	if hi < len(src) {
		hi++
	}
	l.add("unreachable-arm", d.Message, found.Span, "delete the arm",
		Edit{Span: ir.Span{File: d.Span.File, Lo: uint32(lo), Hi: uint32(hi)}, Text: ""})
}
