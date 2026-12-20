package lsp

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"

	"hilang/internal/core"
	"hilang/internal/ir"
	"hilang/internal/lint"
	"hilang/internal/syntax"
)

func isIdentRune(r rune) bool {
	return r == '_' || r == '\'' || unicode.IsLetter(r) || unicode.IsDigit(r) || r >= '₀' && r <= '₉'
}

// lastSegment is the last segment of a qualified name.
func lastSegment(name string) string {
	if i := strings.LastIndex(name, "::"); i >= 0 {
		return name[i+2:]
	}
	return name
}

// fuzzyMatch reports whether word is a case-insensitive subsequence of
// candidate starting at its first character (the empty word matches).
func fuzzyMatch(candidate, word string) bool {
	if word == "" {
		return true
	}
	c, w := []rune(strings.ToLower(candidate)), []rune(strings.ToLower(word))
	if len(c) == 0 || c[0] != w[0] {
		return false
	}
	i := 0
	for _, r := range c {
		if i < len(w) && r == w[i] {
			i++
		}
	}
	return i == len(w)
}

// walkExprs calls visit on every expression of the declarations, outer
// before inner.
func walkExprs(decls []syntax.Decl, visit func(e *syntax.Expr)) {
	var expr func(e *syntax.Expr)
	expr = func(e *syntax.Expr) {
		if e == nil {
			return
		}
		visit(e)
		for _, c := range [...]*syntax.Expr{e.Fn, e.Value, e.Body, e.Then, e.Else, e.Scrut} {
			expr(c)
		}
		for _, a := range e.Args {
			expr(a)
		}
		for i := range e.Cases {
			expr(e.Cases[i].Body)
		}
		for i := range e.Inits {
			expr(e.Inits[i].Value)
		}
	}
	for i := range decls {
		d := &decls[i]
		expr(d.Body)
		for j := range d.Clauses {
			expr(d.Clauses[j].Body)
		}
		walkExprs(d.Where, visit)
	}
}

// enclosingDecl is the innermost declaration of decls containing off.
func enclosingDecl(decls []syntax.Decl, off int) *syntax.Decl {
	for i := range decls {
		d := &decls[i]
		if int(d.Span.Lo) <= off && off <= int(d.Span.Hi) {
			if inner := enclosingDecl(d.Where, off); inner != nil {
				return inner
			}
			return d
		}
	}
	return nil
}

func spanHas(s ir.Span, off int) bool { return int(s.Lo) <= off && off <= int(s.Hi) }

// localNames are the names the source binds at off within its enclosing
// declaration: parameters, let and statement binders, λ binders and
// pattern variables. The syntax tree answers it even while the text does
// not elaborate.
func localNames(f *syntax.File, off int) []string {
	d := enclosingDecl(f.Decls, off)
	if d == nil {
		return nil
	}
	var names []string
	for _, b := range d.Binders {
		names = append(names, b.Name)
	}
	var patterns func(ps []syntax.Pattern)
	patterns = func(ps []syntax.Pattern) {
		for _, p := range ps {
			if p.Kind == syntax.PatternIdent {
				names = append(names, p.Name)
			}
			patterns(p.Args)
		}
	}
	for _, c := range d.Clauses {
		if c.Body != nil && spanHas(c.Body.Span, off) {
			patterns(c.Patterns)
		}
	}
	walkExprs([]syntax.Decl{{Body: d.Body, Clauses: d.Clauses}}, func(e *syntax.Expr) {
		switch e.Kind {
		case syntax.ExprLet:
			if e.Body != nil && spanHas(e.Body.Span, off) {
				names = append(names, e.Name)
			}
		case syntax.ExprLambda:
			if e.Body != nil && spanHas(e.Body.Span, off) {
				for _, b := range e.Binders {
					names = append(names, b.Name)
				}
			}
		case syntax.ExprBlock:
			// A statement binds the statements after it.
			for _, st := range e.Args {
				if int(st.Span.Hi) >= off {
					break
				}
				if st.Kind == syntax.ExprLet || st.Kind == syntax.ExprBind {
					names = append(names, st.Name)
				}
			}
		}
		for _, c := range e.Cases {
			if c.Body != nil && spanHas(c.Body.Span, off) {
				patterns(c.Patterns)
			}
		}
	})
	return names
}

type markup struct {
	Kind  string `json:"kind"`
	Value string `json:"value"`
}

type completionItem struct {
	Label         string    `json:"label"`
	Kind          int       `json:"kind"`
	Detail        string    `json:"detail,omitempty"`
	Documentation *markup   `json:"documentation,omitempty"`
	SortText      string    `json:"sortText"`
	FilterText    string    `json:"filterText,omitempty"`
	TextEdit      *textEdit `json:"textEdit,omitempty"`
}

type completionList struct {
	IsIncomplete bool             `json:"isIncomplete"`
	Items        []completionItem `json:"items"`
}

// Completion item kinds.
const (
	ciFunction    = 3
	ciConstructor = 4
	ciField       = 5
	ciVariable    = 6
	ciClass       = 7
	ciInterface   = 8
	ciModule      = 9
	ciKeyword     = 14
	ciStruct      = 22
	ciEnum        = 13
)

func declCompletionKind(d *core.Decl) int {
	switch d.Kind {
	case "data":
		return ciEnum
	case "type", "structure":
		return ciStruct
	case "class":
		return ciClass
	case "effect", "protocol":
		return ciInterface
	}
	return ciFunction
}

// index is the semantic index completion and signature help use: the
// current text's when it elaborates, else the latest one's (whose spans
// belong to an earlier text: only its names and types are used).
func (v view) index() (x *index, current bool) {
	if v.an != nil && v.an.idx != nil {
		return v.an.idx, true
	}
	if v.good != nil {
		return v.good.idx, false
	}
	return nil, false
}

// completion offers what can be written at p, filtered by the
// identifier typed before it: after `.`, the fields of the record before
// the dot; after `path::`, the names the module path declares; else the
// local binders in scope, the declarations in scope (this module's, then
// the imported ones by qualified name) and the keywords. Each item
// replaces the identifier typed so far.
func completion(v view, p position) completionList {
	out := completionList{Items: []completionItem{}}
	doc := v.doc
	if doc == nil {
		return out
	}
	text := doc.Text
	off := positionOffset(text, p)
	start := identStart(text, off)
	word := text[start:off]
	qs := start
	for qs >= 2 && text[qs-2:qs] == "::" {
		ps := identStart(text, qs-2)
		if ps == qs-2 {
			break
		}
		qs = ps
	}
	qual := text[qs:start] // "util::math::" while typing util::math::d
	replace := rangeFromOffsets(text, start, off)
	x, current := v.index()
	seen := map[string]bool{}
	add := func(label string, kind int, detail, group string) {
		if label == "" || seen[label] || !fuzzyMatch(lastSegment(label), word) {
			return
		}
		seen[label] = true
		out.Items = append(out.Items, completionItem{Label: label, Kind: kind, Detail: detail, SortText: group + label,
			FilterText: lastSegment(label), TextEdit: &textEdit{Range: replace, NewText: label}})
	}
	switch {
	case qual == "" && start > 0 && text[start-1] == '.':
		if x != nil {
			for _, f := range recordFields(x, current, text, start-1) {
				add(f.Name, ciField, f.Type.String(), "0")
			}
		}
	case qual != "":
		if x != nil {
			for _, s := range x.globals() {
				rest, ok := strings.CutPrefix(s.name, qual)
				if !ok {
					continue
				}
				if mod, _, nested := strings.Cut(rest, "::"); nested {
					add(mod, ciModule, "module "+qual+mod, "1")
					continue
				}
				add(rest, symbolCompletionKind(s), s.typeText(), "0")
			}
		}
	default:
		// Locals, innermost first: the CST knows the binders of the
		// text being typed, the current index their types.
		names := localNames(doc.File, off)
		for i := len(names) - 1; i >= 0; i-- {
			detail := ""
			if current {
				if s := x.localAt(names[i], off); s != nil && s.typ != nil {
					detail = s.typ.String()
				}
			}
			add(names[i], ciVariable, detail, "0")
		}
		if x != nil {
			globals := x.globals()
			for _, s := range globals {
				if s.def.File == x.doc {
					add(s.name, symbolCompletionKind(s), s.typeText(), "1")
				}
			}
			for _, s := range globals {
				if s.def.File != x.doc {
					add(s.name, symbolCompletionKind(s), s.typeText(), "2")
				}
			}
		}
		for i := range doc.File.Decls {
			if d := &doc.File.Decls[i]; d.Kind != syntax.DeclImport {
				add(d.Name, ciFunction, "", "1")
			}
		}
		for _, kw := range syntax.Keywords() {
			add(kw, ciKeyword, "", "3")
		}
	}
	slices.SortFunc(out.Items, func(a, b completionItem) int { return strings.Compare(a.SortText, b.SortText) })
	return out
}

func symbolCompletionKind(s *symbol) int {
	switch {
	case s.decl != nil:
		return declCompletionKind(s.decl)
	case s.kind == "ctor":
		return ciConstructor
	}
	return ciVariable
}

// localAt is the local binder named name whose scope holds off,
// the innermost when several do.
func (x *index) localAt(name string, off int) *symbol {
	var best *symbol
	for _, s := range x.syms {
		if s.global() || s.name != name || s.scope.File != x.doc || !spanHas(s.scope, off) {
			continue
		}
		if best == nil || spanLen(s.scope) < spanLen(best.scope) {
			best = s
		}
	}
	return best
}

// recordFields are the fields of the type of the identifier ending at
// dot, a structure's.
func recordFields(x *index, current bool, text string, dot int) []*core.Field {
	lo := identStart(text, dot)
	name := text[lo:dot]
	if name == "" {
		return nil
	}
	var ty *core.Term
	if current {
		if sym, use := x.symbolAt(lo); sym != nil {
			ty = sym.typ
			if use != nil && use.Type != nil {
				ty = use.Type
			}
		}
	} else {
		// The spans are an earlier text's: the binder of that name
		// defined last before the dot.
		var best *symbol
		for _, s := range x.syms {
			if s.name == name && s.def.File == x.doc && int(s.def.Lo) <= dot && (best == nil || s.def.Lo > best.def.Lo) {
				best = s
			}
		}
		if best != nil {
			ty = best.typ
		}
	}
	if ty == nil {
		return nil
	}
	head, _, _ := strings.Cut(strings.TrimPrefix(ty.String(), "("), " ")
	if d := x.byName[head]; d != nil && d.decl != nil {
		return d.decl.Fields
	}
	return nil
}

type parameterInformation struct {
	Label [2]int `json:"label"`
}

type signatureInformation struct {
	Label         string                 `json:"label"`
	Documentation *markup                `json:"documentation,omitempty"`
	Parameters    []parameterInformation `json:"parameters"`
}

type signatureHelpResult struct {
	Signatures      []signatureInformation `json:"signatures"`
	ActiveSignature int                    `json:"activeSignature"`
	ActiveParameter int                    `json:"activeParameter"`
}

// signatureHelp shows the signature of the function applied at p, with
// the explicit parameter the argument at p is for: the innermost
// application that holds p, or ends before p with only blanks between.
func signatureHelp(v view, p position) any {
	doc := v.doc
	x, current := v.index()
	if doc == nil || x == nil {
		return nil
	}
	text := doc.Text
	off := positionOffset(text, p)
	// reaches reports whether an expression ending at hi extends to off.
	reaches := func(hi int) bool {
		return hi <= off && strings.Trim(text[hi:off], " \t") == ""
	}
	type call struct {
		head *syntax.Expr
		args []*syntax.Expr
	}
	var calls []call
	walkExprs(doc.File.Decls, func(e *syntax.Expr) {
		lo, hi := int(e.Span.Lo), int(e.Span.Hi)
		if lo > off || off > len(text) {
			return
		}
		switch {
		case e.Kind == syntax.ExprApp && (off <= hi || reaches(hi)):
			head, args := e.Fn, e.Args
			for head.Kind == syntax.ExprApp {
				head, args = head.Fn, append(slices.Clone(head.Args), args...)
			}
			calls = append(calls, call{head, args})
		case e.Kind == syntax.ExprIdent && hi < off && reaches(hi):
			calls = append(calls, call{head: e})
		}
	})
	// Innermost first.
	slices.SortStableFunc(calls, func(a, b call) int { return int(b.head.Span.Lo) - int(a.head.Span.Lo) })
	for _, c := range calls {
		if c.head.Kind != syntax.ExprIdent {
			continue
		}
		d := x.declNamed(c.head, current)
		if d == nil {
			continue
		}
		label, params := signatureLabel(d)
		if len(params) == 0 {
			continue
		}
		active := 0
		for _, a := range c.args {
			if a.Kind == syntax.ExprTypeArg {
				continue // an implicit argument
			}
			if int(a.Span.Lo) <= off && off <= int(a.Span.Hi) {
				break
			}
			if int(a.Span.Hi) < off {
				active++
			}
		}
		sig := signatureInformation{Label: label, Parameters: make([]parameterInformation, len(params))}
		for i, pr := range params {
			sig.Parameters[i] = parameterInformation{Label: pr}
		}
		if docs := declDocs(doc.File, d.Name); docs != "" {
			sig.Documentation = &markup{Kind: "markdown", Value: docs}
		}
		return signatureHelpResult{Signatures: []signatureInformation{sig}, ActiveParameter: active}
	}
	return nil
}

// declNamed is the declaration the identifier e names: resolved by the
// elaborator when x indexes the current text, else by name.
func (x *index) declNamed(e *syntax.Expr, current bool) *core.Decl {
	if current {
		if sym, _ := x.symbolAt(int(e.Span.Lo)); sym != nil {
			return sym.decl
		}
	}
	if s := x.byName[e.Name]; s != nil {
		return s.decl
	}
	var found *core.Decl
	for _, s := range x.globals() {
		if s.decl != nil && strings.HasSuffix(s.name, "::"+e.Name) {
			if found != nil {
				return nil // ambiguous
			}
			found = s.decl
		}
	}
	return found
}

func declDocs(f *syntax.File, name string) string {
	for _, d := range f.Decls {
		if d.Name == name && len(d.Docs) > 0 {
			return strings.TrimSpace(strings.Join(d.Docs, "\n"))
		}
	}
	return ""
}

// prepareRename is the range of the name at p and its text, when it names
// a symbol this document defines.
func prepareRename(doc *document, an *analysis, p position) (any, error) {
	if doc == nil {
		return nil, nil
	}
	if an == nil || an.idx == nil {
		return nil, failed("the document does not elaborate: fix its errors to rename")
	}
	x := an.idx
	off := positionOffset(doc.Text, p)
	sym, _ := x.symbolAt(off)
	if sym == nil {
		return nil, nil
	}
	if err := x.renamable(sym); err != nil {
		return nil, err
	}
	for _, s := range x.occurrences(sym, true) {
		if n, ok := x.nameSpan(s, sym); ok && spanHas(n, off) {
			return map[string]any{"range": irSpanRange(doc.Text, n), "placeholder": lastSegment(sym.name)}, nil
		}
	}
	return nil, nil
}

func (x *index) renamable(sym *symbol) error {
	if sym.def.File != x.doc {
		where := "another module"
		if src, ok := x.files[sym.def.File]; ok && src.path != "" {
			where = src.path
		}
		return failed("%s is defined in %s: rename it there", sym.name, where)
	}
	return nil
}

// nameSpan narrows an occurrence of sym to its name: the last segment of a
// qualified use. An occurrence whose text is not sym's name (a term the
// elaborator wrote for syntax that does not spell it) has none.
func (x *index) nameSpan(s ir.Span, sym *symbol) (ir.Span, bool) {
	if s.File != x.doc || int(s.Hi) > len(x.text) || s.Lo > s.Hi {
		return s, false
	}
	seg := lastSegment(sym.name)
	text := x.text[s.Lo:s.Hi]
	if !strings.HasSuffix(text, seg) {
		return s, false
	}
	if q := text[:len(text)-len(seg)]; q != "" && !strings.HasSuffix(q, "::") {
		return s, false
	}
	return ir.Span{File: s.File, Lo: s.Hi - uint32(len(seg)), Hi: s.Hi}, true
}

// rename renames the symbol at p, which the document defines, at its
// definition and every use: references-based, so binders of the same name
// elsewhere are untouched. A name that would capture or be captured by
// another binder is refused.
func rename(doc *document, an *analysis, p position, newName string) (any, error) {
	if doc == nil {
		return nil, failed("the document is not open")
	}
	if an == nil || an.idx == nil {
		return nil, failed("the document does not elaborate: fix its errors to rename")
	}
	if !isIdentifier(newName) {
		return nil, failed("%q is not an identifier", newName)
	}
	x := an.idx
	sym, _ := x.symbolAt(positionOffset(doc.Text, p))
	if sym == nil {
		return nil, failed("no symbol at this position")
	}
	if err := x.renamable(sym); err != nil {
		return nil, err
	}
	if err := x.renameConflict(sym, newName); err != nil {
		return nil, err
	}
	edits := []textEdit{}
	for _, s := range x.occurrences(sym, true) {
		if n, ok := x.nameSpan(s, sym); ok {
			edits = append(edits, textEdit{Range: irSpanRange(doc.Text, n), NewText: newName})
		}
	}
	return workspaceEdit{Changes: map[string][]textEdit{doc.URI: edits}}, nil
}

// isIdentifier reports whether name lexes as one identifier.
func isIdentifier(name string) bool {
	toks, err := syntax.Lex([]byte(name), [32]byte{})
	if err != nil {
		return false
	}
	var words []syntax.Token
	for _, t := range toks {
		switch t.Kind {
		case syntax.TokEOF, syntax.TokNewline, syntax.TokIndent, syntax.TokDedent:
			continue
		}
		words = append(words, t)
	}
	return len(words) == 1 && words[0].Kind == syntax.TokIdent && words[0].Text == name
}

// renameConflict refuses a rename of sym to name that changes what a name
// refers to: another declaration of the name; a use of another symbol of
// the name inside sym's scope where sym is the inner binder (sym would
// capture it); or a use of sym inside the scope of a binder of the name
// nested in sym's scope (that binder would capture it).
func (x *index) renameConflict(sym *symbol, name string) error {
	// in reports whether sp lies in the scope of s (everywhere for a
	// global).
	in := func(s *symbol, sp ir.Span) bool {
		return s.global() || s.scope.File == sp.File && s.scope.Lo <= sp.Lo && sp.Hi <= s.scope.Hi
	}
	// inner reports whether a's scope is nested in b's.
	inner := func(a, b *symbol) bool { return !a.global() && in(b, a.scope) && (b.global() || a.scope != b.scope) }
	line := func(s ir.Span) int { return offsetPosition(x.text, int(s.Lo)).Line + 1 }
	for _, o := range x.syms {
		if o == sym || lastSegment(o.name) != name {
			continue
		}
		if o.global() && sym.global() {
			if o.name == name {
				return failed("%s is already declared", name)
			}
			continue
		}
		if !o.global() && !sym.global() && o.scope == sym.scope {
			return failed("%s is already bound at line %d", name, line(o.def))
		}
		if inner(sym, o) {
			for _, u := range o.uses {
				if in(sym, u) {
					return failed("renaming %s to %s would capture the %s used at line %d", sym.name, name, name, line(u))
				}
			}
		}
		if inner(o, sym) {
			for _, u := range sym.uses {
				if in(o, u) {
					return failed("the %s bound at line %d would capture the use of %s at line %d", name, line(o.def), sym.name, line(u))
				}
			}
		}
	}
	return nil
}

// format formats the document (only the lines that r covers, when r is
// not nil) as hifmt does: the edits are the changed runs of lines.
func format(doc *document, r *rangeObj) ([]textEdit, error) {
	if doc == nil {
		return nil, failed("the document is not open")
	}
	f, err := syntax.Parse([]byte(doc.Text), doc.Hash)
	if err != nil {
		return nil, failed("the document has syntax errors: fix them to format it")
	}
	formatted, err := syntax.Format(f)
	if err != nil {
		return nil, failed("format: %v", err)
	}
	text := doc.Text
	old := splitLines(text)
	starts := make([]int, len(old)+1)
	for i, l := range old {
		starts[i+1] = starts[i] + len(l)
	}
	first, last := 0, len(old)
	if r != nil {
		first, last = r.Start.Line, r.End.Line
		if r.End.Character == 0 && last > first {
			last-- // a selection ending at a line's start ends on the line before
		}
	}
	edits := []textEdit{}
	for _, h := range diffLines(old, splitLines(string(formatted))) {
		touched := h.a0 <= last && (h.a1 > first || h.a0 == h.a1 && h.a0 >= first)
		if !touched {
			continue
		}
		edits = append(edits, textEdit{Range: rangeFromOffsets(text, starts[h.a0], starts[h.a1]), NewText: strings.Join(h.lines, "")})
	}
	return edits, nil
}

// splitLines splits s after each newline.
func splitLines(s string) []string {
	var out []string
	for s != "" {
		i := strings.IndexByte(s, '\n')
		if i < 0 {
			out = append(out, s)
			break
		}
		out = append(out, s[:i+1])
		s = s[i+1:]
	}
	return out
}

// hunk replaces lines [a0, a1) of the old text with lines.
type hunk struct {
	a0, a1 int
	lines  []string
}

// maxDiffCells bounds the table of a line diff; a larger changed region
// becomes one hunk.
const maxDiffCells = 1 << 22

// diffLines is a minimal line diff of a and b: the hunks of a longest
// common subsequence, after the common prefix and suffix.
func diffLines(a, b []string) []hunk {
	p := 0
	for p < len(a) && p < len(b) && a[p] == b[p] {
		p++
	}
	s := 0
	for s < len(a)-p && s < len(b)-p && a[len(a)-1-s] == b[len(b)-1-s] {
		s++
	}
	am, bm := a[p:len(a)-s], b[p:len(b)-s]
	switch {
	case len(am) == 0 && len(bm) == 0:
		return nil
	case len(am) == 0 || len(bm) == 0 || (len(am)+1)*(len(bm)+1) > maxDiffCells:
		return []hunk{{a0: p, a1: p + len(am), lines: bm}}
	}
	n, m := len(am), len(bm)
	w := m + 1
	lcs := make([]int32, (n+1)*w) // lcs[i*w+j]: of am[i:] and bm[j:]
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			if am[i] == bm[j] {
				lcs[i*w+j] = lcs[(i+1)*w+j+1] + 1
			} else {
				lcs[i*w+j] = max(lcs[(i+1)*w+j], lcs[i*w+j+1])
			}
		}
	}
	var out []hunk
	var cur *hunk
	flush := func(i int) {
		if cur != nil {
			cur.a1 = p + i
			out = append(out, *cur)
			cur = nil
		}
	}
	open := func(i int) {
		if cur == nil {
			cur = &hunk{a0: p + i}
		}
	}
	i, j := 0, 0
	for i < n || j < m {
		switch {
		case i < n && j < m && am[i] == bm[j]:
			flush(i)
			i++
			j++
		case j == m || i < n && lcs[(i+1)*w+j] >= lcs[i*w+j+1]:
			open(i)
			i++
		default:
			open(i)
			cur.lines = append(cur.lines, bm[j])
			j++
		}
	}
	flush(n)
	return out
}

type workspaceEdit struct {
	Changes map[string][]textEdit `json:"changes"`
}

type codeAction struct {
	Title       string          `json:"title"`
	Kind        string          `json:"kind"`
	Diagnostics []lspDiagnostic `json:"diagnostics,omitempty"`
	IsPreferred bool            `json:"isPreferred,omitempty"`
	Edit        workspaceEdit   `json:"edit"`
}

// codeActions offers the fix-its of the lint findings overlapping r, and
// one source action applying every fix that does not overlap another.
// only restricts the kinds, as the client asks.
func codeActions(doc *document, an *analysis, r rangeObj, only []string) []codeAction {
	out := []codeAction{}
	if doc == nil || an == nil {
		return out
	}
	want := func(kind string) bool {
		if len(only) == 0 {
			return true
		}
		for _, o := range only {
			if kind == o || strings.HasPrefix(kind, o+".") {
				return true
			}
		}
		return false
	}
	text := doc.Text
	lo, hi := positionOffset(text, r.Start), positionOffset(text, r.End)
	edits := func(es []lint.Edit) []textEdit {
		out := make([]textEdit, len(es))
		for i, e := range es {
			out[i] = textEdit{Range: irSpanRange(text, e.Span), NewText: e.Text}
		}
		return out
	}
	var all []textEdit
	at := uint32(0)
	for i, l := range an.lints {
		if len(l.Edits) == 0 {
			continue
		}
		if want("quickfix") && int(l.Span.Lo) <= hi && lo <= int(l.Span.Hi) {
			out = append(out, codeAction{Title: l.Fix + " (" + l.Rule + ")", Kind: "quickfix",
				Diagnostics: []lspDiagnostic{an.lintDiags[i]}, IsPreferred: true,
				Edit: workspaceEdit{Changes: map[string][]textEdit{doc.URI: edits(l.Edits)}}})
		}
		// A finding's edits join the fix-all edit when none of them
		// overlaps an earlier finding's.
		sorted := slices.Clone(l.Edits)
		slices.SortFunc(sorted, func(a, b lint.Edit) int { return int(a.Span.Lo) - int(b.Span.Lo) })
		if sorted[0].Span.Lo < at || !disjoint(sorted) {
			continue
		}
		all = append(all, edits(sorted)...)
		at = sorted[len(sorted)-1].Span.Hi
	}
	if want("source.fixAll") && len(all) > 0 {
		out = append(out, codeAction{Title: "Apply every lint fix", Kind: "source.fixAll",
			Edit: workspaceEdit{Changes: map[string][]textEdit{doc.URI: all}}})
	}
	return out
}

// disjoint reports whether edits sorted by start do not overlap.
func disjoint(edits []lint.Edit) bool {
	for i := 1; i < len(edits); i++ {
		if edits[i].Span.Lo < edits[i-1].Span.Hi {
			return false
		}
	}
	return true
}

// Symbol kinds.
const (
	skNamespace   = 3
	skClass       = 5
	skField       = 8
	skConstructor = 9
	skInterface   = 11
	skFunction    = 12
	skStruct      = 23
	skOperator    = 25
)

func declSymbolKind(k syntax.DeclKind) int {
	switch k {
	case syntax.DeclType, syntax.DeclData, syntax.DeclStructure:
		return skStruct
	case syntax.DeclFn:
		return skFunction
	case syntax.DeclTheorem, syntax.DeclLemma:
		return skOperator
	case syntax.DeclEffect, syntax.DeclProtocol, syntax.DeclClass:
		return skInterface
	case syntax.DeclMutual:
		return skNamespace
	}
	return skClass
}

// nameRange is the range of the first whole-word occurrence of name in the
// text of span, or the span's range.
func nameRange(text string, span ir.Span, name string) rangeObj {
	lo, hi := int(span.Lo), min(int(span.Hi), len(text))
	if lo > hi || name == "" {
		return rangeFromOffsets(text, lo, hi)
	}
	for from := lo; from < hi; {
		i := strings.Index(text[from:hi], name)
		if i < 0 {
			break
		}
		a, b := from+i, from+i+len(name)
		if (a == 0 || !isIdentByte(text[a-1])) && (b == len(text) || !isIdentByte(text[b])) {
			return rangeFromOffsets(text, a, b)
		}
		from = b
	}
	return rangeFromOffsets(text, lo, hi)
}

type documentSymbol struct {
	Name      string           `json:"name"`
	Kind      int              `json:"kind"`
	Range     rangeObj         `json:"range"`
	Selection rangeObj         `json:"selectionRange"`
	Children  []documentSymbol `json:"children,omitempty"`
}

func documentSymbols(doc *document) []documentSymbol {
	out := []documentSymbol{}
	if doc == nil {
		return out
	}
	text := doc.Text
	var walk func(ds []syntax.Decl) []documentSymbol
	walk = func(ds []syntax.Decl) []documentSymbol {
		var syms []documentSymbol
		for _, d := range ds {
			if d.Kind == syntax.DeclImport {
				continue
			}
			name := d.Name
			if name == "" {
				name = d.Kind.String()
			}
			children := walk(d.Where)
			for _, c := range d.Ctors {
				children = append(children, documentSymbol{Name: c.Name, Kind: skConstructor,
					Range: irSpanRange(text, c.Span), Selection: nameRange(text, c.Span, c.Name)})
			}
			for _, f := range d.Fields {
				children = append(children, documentSymbol{Name: f.Name, Kind: skField,
					Range: irSpanRange(text, f.Span), Selection: nameRange(text, f.Span, f.Name)})
			}
			syms = append(syms, documentSymbol{Name: name, Kind: declSymbolKind(d.Kind), Range: irSpanRange(text, d.Span),
				Selection: nameRange(text, d.Span, d.Name), Children: children})
		}
		return syms
	}
	if syms := walk(doc.File.Decls); syms != nil {
		out = syms
	}
	return out
}

type symbolInformation struct {
	Name          string   `json:"name"`
	Kind          int      `json:"kind"`
	Location      location `json:"location"`
	ContainerName string   `json:"containerName,omitempty"`
}

// fileSymbols are the declarations of a parsed file, nested ones named in
// their container.
func fileSymbols(f *syntax.File, text, uri string) []symbolInformation {
	var out []symbolInformation
	var walk func(ds []syntax.Decl, container string)
	walk = func(ds []syntax.Decl, container string) {
		for _, d := range ds {
			if d.Kind == syntax.DeclImport {
				continue
			}
			if d.Name != "" {
				out = append(out, symbolInformation{Name: d.Name, Kind: declSymbolKind(d.Kind), ContainerName: container,
					Location: location{URI: uri, Range: nameRange(text, d.Span, d.Name)}})
			}
			for _, c := range d.Ctors {
				out = append(out, symbolInformation{Name: c.Name, Kind: skConstructor, ContainerName: d.Name,
					Location: location{URI: uri, Range: nameRange(text, c.Span, c.Name)}})
			}
			walk(d.Where, container)
		}
	}
	walk(f.Decls, f.Module)
	return out
}

// workspaceSymbols caches the declarations of the workspace files that
// are not open, by path, while their size and modification time stay.
type workspaceSymbols struct {
	mu    sync.Mutex
	files map[string]wsFile
}

type wsFile struct {
	size int64
	mod  time.Time
	syms []symbolInformation
}

func (w *workspaceSymbols) of(path string, info fs.FileInfo) ([]symbolInformation, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if c, ok := w.files[path]; ok && c.size == info.Size() && c.mod.Equal(info.ModTime()) {
		return c.syms, nil
	}
	src, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	f, _ := syntax.Parse(src, [32]byte{}) // the declarations that parse
	var syms []symbolInformation
	if f != nil {
		syms = fileSymbols(f, string(src), pathURI(path))
	}
	if w.files == nil {
		w.files = map[string]wsFile{}
	}
	w.files[path] = wsFile{size: info.Size(), mod: info.ModTime(), syms: syms}
	return syms, nil
}

// workspaceSymbols finds the declarations matching query (a fuzzy,
// case-insensitive subsequence) in the open documents and the HILANG
// files under the workspace root (outside hidden directories).
func (s *client) workspaceSymbols(query string) ([]symbolInformation, error) {
	out := []symbolInformation{}
	keep := func(syms []symbolInformation) {
		for _, sym := range syms {
			if fuzzyMatch(sym.Name, query) {
				out = append(out, sym)
			}
		}
	}
	s.mu.Lock()
	open := map[string]bool{}
	docs := make([]*document, 0, len(s.docs))
	for _, d := range s.docs {
		docs = append(docs, d)
		if d.Path != "" {
			open[filepath.Clean(d.Path)] = true
		}
	}
	root := s.opt.Root
	s.mu.Unlock()
	for _, d := range docs {
		keep(fileSymbols(d.File, d.Text, d.URI))
	}
	if root != "" {
		err := filepath.WalkDir(root, func(path string, e fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if e.IsDir() {
				if path != root && strings.HasPrefix(e.Name(), ".") {
					return fs.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".hi") || open[filepath.Clean(path)] {
				return nil
			}
			info, err := e.Info()
			if err != nil {
				return err
			}
			syms, err := s.ws.of(path, info)
			if err != nil {
				return err
			}
			keep(syms)
			return nil
		})
		if err != nil {
			return nil, failed("workspace symbols: %v", err)
		}
	}
	slices.SortStableFunc(out, func(a, b symbolInformation) int {
		if c := strings.Compare(a.Name, b.Name); c != 0 {
			return c
		}
		if c := strings.Compare(a.Location.URI, b.Location.URI); c != 0 {
			return c
		}
		return a.Location.Range.Start.Line - b.Location.Range.Start.Line
	})
	return out, nil
}
