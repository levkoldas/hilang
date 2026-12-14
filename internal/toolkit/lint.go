package toolkit

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// LintRules are the hilint rules, each over the elaborated CORE module of
// a source, each with a fix-it.
var LintRules = []string{"unused-binding", "shadowing", "redundant-refinement", "unreachable-arm", "wide-effect-row", "missing-total"}

// lintFinding is one finding with its fix.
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
	l := &linter{src: src, file: f, only: only}
	byName := map[string]*syntax.Decl{}
	for i := range f.Decls {
		byName[f.Decls[i].Name] = &f.Decls[i]
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		l.decl = d.Name
		scope := map[string]*binder{}
		for _, p := range d.Params {
			l.bind(scope, p.Name, p.Span, true)
		}
		l.walk(d.Body, scope)
		for _, p := range d.Params {
			l.release(scope, p.Name, d.Kind == "fn")
		}
		if sd := byName[d.Name]; sd != nil {
			l.refinements(sd)
			if d.Kind == "fn" && d.Body != nil {
				l.effectRow(sd, d)
				l.missingTotal(sd)
			}
		}
	}
	for _, diag := range md.Diagnostics {
		if diag.Code == "core-coverage" && strings.HasPrefix(diag.Message, "inaccessible match arm") {
			l.decl = ""
			l.unreachableArm(diag)
		}
	}
	sort.SliceStable(l.out, func(i, j int) bool { return l.out[i].Span.Lo < l.out[j].Span.Lo })
	return l.out, nil
}

type binder struct {
	name  string
	span  ir.Span
	param bool
	uses  []ir.Span
	outer *binder
}

type linter struct {
	src  Source
	file *syntax.File
	only map[string]bool
	decl string
	out  []lintFinding
}

func (l *linter) add(rule, msg string, span ir.Span, fix string, edits ...Edit) {
	if len(l.only) > 0 && !l.only[rule] {
		return
	}
	l.out = append(l.out, lintFinding{Rule: rule, Decl: l.decl, Message: msg,
		Span: SourceSpan(l.src.Path, l.src.Data, span), Fix: fix, Edits: edits})
}

func (l *linter) edit(span ir.Span, text string) Edit {
	return Edit{Span: SourceSpan(l.src.Path, l.src.Data, span), Text: text}
}

// nameSpan is the span of name's first occurrence as a whole word inside
// span (binder spans cover `(x : T)` or the whole `let`); false when the
// binder was not written in the source (the elaborator's temporaries carry
// '$' or another file's span).
func (l *linter) nameSpan(name string, span ir.Span) (ir.Span, bool) {
	if name == "" || strings.ContainsAny(name, "$#") || strings.HasPrefix(name, "_") ||
		span.File != l.src.Hash || span.Hi <= span.Lo || int(span.Hi) > len(l.src.Data) {
		return ir.Span{}, false
	}
	text := string(l.src.Data[span.Lo:span.Hi])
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
		span = ns
		// The uses join the rename's edits when the scope closes.
		fresh := l.freshName(name)
		l.add("shadowing", fmt.Sprintf("%s shadows the %s bound at line %d", name, name,
			SourceSpan(l.src.Path, l.src.Data, b.outer.span).Line), span, "rename to "+fresh, l.edit(span, fresh))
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
					f.Edits = append(f.Edits, l.edit(u, b.name))
				}
				break
			}
		}
	}
	if reportUnused && len(b.uses) == 0 && b.span.Hi > 0 {
		l.add("unused-binding", name+" is never used", b.span, "rename to _"+name, l.edit(b.span, "_"+name))
	}
}

func (l *linter) freshName(name string) string {
	for i := 1; ; i++ {
		cand := fmt.Sprintf("%s%d", name, i)
		if !strings.Contains(string(l.src.Data), cand) {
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
	case core.KLam:
		for _, b := range t.Binds {
			l.bind(scope, b.Name, b.Span, true)
		}
		for _, a := range t.Args {
			l.walk(a, scope)
		}
		for i := len(t.Binds) - 1; i >= 0; i-- {
			l.release(scope, t.Binds[i].Name, true)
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

// accepted reports whether a variant module elaborates and checks.
func accepted(src string) bool {
	f, err := syntax.Parse([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return false
	}
	m, err := core.ElaborateParsed(f, nil)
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
		base := string(l.src.Data[t.Left.Span.Lo:t.Left.Span.Hi])
		probe := fmt.Sprintf("module lint::probe where\n  theorem redundant (%s : %s) : %s := by { omega }\n", t.Name, base, t.Pred)
		if accepted(probe) {
			l.add("redundant-refinement", fmt.Sprintf("%s holds for every %s", t.Pred, base), t.Span,
				"use "+base, l.edit(t.Span, base))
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
		row.Span, "narrow the row", l.edit(row.Span, "{"+strings.Join(keep, ", ")+"}"))
}

// missingTotal reports a function with neither `total` nor `partial` that
// the kernel accepts as total.
func (l *linter) missingTotal(sd *syntax.Decl) {
	for _, m := range sd.Modifiers {
		if m == "total" || m == "partial" {
			return
		}
	}
	at := int(sd.Span.Lo)
	if !strings.HasPrefix(string(l.src.Data[at:]), "fn ") {
		return
	}
	variant := string(l.src.Data[:at]) + "total " + string(l.src.Data[at:])
	if accepted(variant) {
		span := ir.Span{File: sd.Span.File, Lo: sd.Span.Lo, Hi: sd.Span.Lo + 2}
		l.add("missing-total", sd.Name+" terminates but is not declared total", span, "declare total",
			l.edit(ir.Span{File: sd.Span.File, Lo: sd.Span.Lo, Hi: sd.Span.Lo}, "total "))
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
	for i := range l.file.Decls {
		walk(l.file.Decls[i].Body)
	}
	if found == nil {
		l.add("unreachable-arm", d.Message, d.Span, "")
		return
	}
	lo, hi := int(found.Span.Lo), int(found.Span.Hi)
	for lo > 0 && l.src.Data[lo-1] != '\n' {
		lo--
	}
	for hi < len(l.src.Data) && l.src.Data[hi] != '\n' {
		hi++
	}
	if hi < len(l.src.Data) {
		hi++
	}
	l.add("unreachable-arm", d.Message, found.Span, "delete the arm",
		l.edit(ir.Span{File: d.Span.File, Lo: uint32(lo), Hi: uint32(hi)}, ""))
}
