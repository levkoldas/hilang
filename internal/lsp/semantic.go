package lsp

import (
	"fmt"
	"slices"
	"sort"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// symbol is a name the elaborated module binds: a declaration or
// constructor (global), or a parameter, let, λ or pattern variable.
type symbol struct {
	name  string // canonical name: imported globals are path-qualified
	kind  string // decl, ctor, param, let, lambda, pattern, region, borrow
	def   ir.Span
	typ   *core.Term
	mult  ir.Mult
	decl  *core.Decl
	uses  []ir.Span // in the document
	ghost bool      // multiplicity 0: erased, never at run time
	// scope is the source a local binder is visible in (the empty span
	// for a global, visible everywhere).
	scope ir.Span
}

func (s *symbol) global() bool { return s.kind == "decl" || s.kind == "ctor" }

func (s *symbol) typeText() string {
	if s.decl != nil {
		return signature(s.decl)
	}
	if s.typ == nil {
		return ""
	}
	return s.typ.String()
}

type occurrence struct {
	span ir.Span
	sym  *symbol
	term *core.Term
}

// index answers position queries for one document from its elaborated
// module.
type index struct {
	doc         hash.Hash
	uri         string // the document's URI, as the client names it
	text        string
	files       map[hash.Hash]sourceFile
	terms       []*core.Term
	occs        []occurrence
	syms        []*symbol
	byName      map[string]*symbol
	obligations []core.Obligation
	proofs      []ir.Span
	hints       []inlayHint
	cst         *syntax.File
}

// scope is the chain of local binders visible at a term.
type scope struct {
	sym  *symbol
	next *scope
}

func (sc *scope) lookup(name string) *symbol {
	for ; sc != nil; sc = sc.next {
		if sc.sym.name == name {
			return sc.sym
		}
	}
	return nil
}

func (sc *scope) push(sym *symbol) *scope {
	if sym == nil {
		return sc
	}
	return &scope{sym: sym, next: sc}
}

func buildIndex(md *core.ModuleData, files map[hash.Hash]sourceFile, doc hash.Hash, uri string, cst *syntax.File) *index {
	x := &index{doc: doc, uri: uri, text: files[doc].text, files: files, byName: map[string]*symbol{}, cst: cst}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Name == "" || d.Kind == "import" {
			continue
		}
		sym := &symbol{name: d.Name, kind: "decl", def: x.nameSite(d.Span, d.Name), decl: d, mult: ir.Unrestricted}
		x.syms = append(x.syms, sym)
		x.byName[d.Name] = sym
		for _, c := range d.Ctors {
			cs := &symbol{name: c.Name, kind: "ctor", def: x.nameSite(c.Span, c.Name), typ: c.Type, mult: ir.Unrestricted}
			x.syms = append(x.syms, cs)
			x.byName[c.Name] = cs
		}
	}
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Span.File == doc {
			x.decl(d)
		}
	}
	for _, o := range md.Obligations {
		if o.Span.File == doc {
			x.obligations = append(x.obligations, o)
		}
	}
	x.cstFacts(md)
	sort.SliceStable(x.terms, func(i, j int) bool { return spanLen(x.terms[i].Span) < spanLen(x.terms[j].Span) })
	return x
}

func spanLen(s ir.Span) uint32 { return s.Hi - s.Lo }

func contains(s ir.Span, off int) bool {
	return int(s.Lo) <= off && off < int(s.Hi) || s.Lo == s.Hi && int(s.Lo) == off
}

// nameSite narrows a declaration or binder span to the first occurrence of
// the (last segment of the) name inside it.
func (x *index) nameSite(span ir.Span, name string) ir.Span {
	if i := strings.LastIndex(name, "::"); i >= 0 {
		name = name[i+2:]
	}
	src, ok := x.files[span.File]
	if !ok || int(span.Hi) > len(src.text) || span.Lo > span.Hi {
		return span
	}
	text := src.text[span.Lo:span.Hi]
	for from := 0; from < len(text); {
		i := strings.Index(text[from:], name)
		if i < 0 {
			break
		}
		lo, hi := from+i, from+i+len(name)
		if (lo == 0 || !isIdentByte(text[lo-1])) && (hi == len(text) || !isIdentByte(text[hi])) {
			return ir.Span{File: span.File, Lo: span.Lo + uint32(lo), Hi: span.Lo + uint32(hi)}
		}
		from = hi
	}
	return span
}

func (x *index) local(b *core.Binding, kind string, scope ir.Span) *symbol {
	if b == nil || b.Name == "" || b.Name == "_" {
		return nil
	}
	sym := &symbol{name: b.Name, kind: kind, def: x.nameSite(b.Span, b.Name), typ: b.Type, mult: b.Mult,
		ghost: b.Mult == ir.Erased, scope: scope}
	x.syms = append(x.syms, sym)
	return sym
}

// cover is the smallest span of a's file holding a and b.
func cover(a, b ir.Span) ir.Span {
	if a.File != b.File || b.Hi == 0 {
		return a
	}
	return ir.Span{File: a.File, Lo: min(a.Lo, b.Lo), Hi: max(a.Hi, b.Hi)}
}

func (x *index) decl(d *core.Decl) {
	var sc *scope
	for _, b := range d.Params {
		x.walk(b.Type, sc)
		sc = sc.push(x.local(b, "param", d.Span))
	}
	x.walk(d.Result, sc)
	for _, c := range d.Contracts {
		x.walk(c.Term, sc)
	}
	x.walk(d.Metric, sc)
	x.walk(d.Body, sc)
	for _, c := range d.Clauses {
		inner := sc
		var body ir.Span
		if c.Body != nil {
			body = c.Body.Span
		}
		for _, p := range c.Patterns {
			inner = x.patterns(p, inner, body)
		}
		x.walk(c.Body, inner)
	}
	if d.Proof != nil && d.Proof.Span.File == x.doc && d.Proof.Span.Hi > d.Proof.Span.Lo {
		x.proofs = append(x.proofs, d.Proof.Span)
	}
}

// patterns binds the variables of p, visible in p and body.
func (x *index) patterns(p *core.Pattern, sc *scope, body ir.Span) *scope {
	if p == nil {
		return sc
	}
	if p.Kind == core.PatVar && p.Name != "" && p.Name != "_" {
		sym := &symbol{name: p.Name, kind: "pattern", def: p.Span, mult: ir.Unrestricted, scope: cover(p.Span, body)}
		x.syms = append(x.syms, sym)
		sc = sc.push(sym)
	}
	for _, a := range p.Args {
		sc = x.patterns(a, sc, body)
	}
	return sc
}

// walk records t's nodes in the document, resolving every variable to the
// binder in scope or the global it names.
func (x *index) walk(t *core.Term, sc *scope) {
	if t == nil {
		return
	}
	inDoc := t.Span.File == x.doc && t.Span.Hi > t.Span.Lo
	if inDoc {
		x.terms = append(x.terms, t)
	}
	switch t.Kind {
	case core.KVar:
		sym := sc.lookup(t.Name)
		if sym == nil {
			sym = x.byName[t.Name]
		}
		if sym != nil && inDoc {
			x.occs = append(x.occs, occurrence{span: t.Span, sym: sym, term: t})
			sym.uses = append(sym.uses, t.Span)
			if sym.typ == nil && sym.kind == "pattern" {
				sym.typ = t.Type // a pattern variable's type is that of its uses
			}
		}
	case core.KLet:
		if len(t.Args) > 0 {
			x.walk(t.Args[0], sc)
		}
		inner := sc
		if len(t.Binds) > 0 {
			// The binder is visible in the body, after the bound value.
			scope := t.Span
			if len(t.Args) > 1 && t.Args[1] != nil && t.Args[1].Span.File == t.Span.File {
				scope = t.Args[1].Span
			}
			sym := x.local(t.Binds[0], "let", scope)
			if sym != nil && sym.def.File == x.doc && t.Binds[0].Type != nil {
				x.hints = append(x.hints, inlayHint{Position: offsetPosition(x.text, int(sym.def.Hi)),
					Label: ": " + multPrefix(sym.mult) + t.Binds[0].Type.String(), Kind: 1, PaddingLeft: false})
			}
			inner = sc.push(sym)
		}
		for _, a := range t.Args[min(1, len(t.Args)):] {
			x.walk(a, inner)
		}
		return
	case core.KLam, core.KPi, core.KSigma, core.KBorrow, core.KNewRegion:
		inner := sc
		kind := map[core.TermKind]string{core.KLam: "lambda", core.KPi: "param", core.KSigma: "param",
			core.KBorrow: "borrow", core.KNewRegion: "region"}[t.Kind]
		for _, b := range t.Binds {
			x.walk(b.Type, inner)
			inner = inner.push(x.local(b, kind, t.Span))
		}
		for _, a := range t.Args {
			x.walk(a, inner)
		}
		return
	}
	for _, a := range t.Args {
		x.walk(a, sc)
	}
	for _, c := range t.Cases {
		var body ir.Span
		if c.Body != nil {
			body = c.Body.Span
		}
		x.walk(c.Body, x.patterns(c.Pattern, sc, body))
	}
}

// cstFacts adds what only the source shows: tactic proofs, and inlay hints
// for the effect rows and grades the elaborator inferred where the source
// declares none.
func (x *index) cstFacts(md *core.ModuleData) {
	if x.cst == nil {
		return
	}
	for _, d := range x.cst.Decls {
		if d.Proof != nil {
			x.proofs = append(x.proofs, d.Proof.Span)
		}
		for _, c := range d.Contracts {
			if c.Kind == syntax.ContractDecreasingBy {
				x.proofs = append(x.proofs, c.Span)
			}
		}
		if d.Kind != syntax.DeclFn {
			continue
		}
		g := x.byName[d.Name]
		if g == nil || g.decl == nil {
			continue
		}
		declaredRow := d.Effect != nil || d.Result != nil && d.Result.Kind == syntax.TypeComputation
		var labels []string
		if !declaredRow && !emptyRow(g.decl.Effect) {
			labels = append(labels, "! "+g.decl.Effect.String())
		}
		if d.Grade == nil && g.decl.Grade.Op != ir.GZero {
			labels = append(labels, "["+g.decl.Grade.String()+"]")
		}
		if len(labels) == 0 {
			continue
		}
		end := int(d.Span.Lo)
		for end < len(x.text) && x.text[end] != '\n' {
			end++
		}
		x.hints = append(x.hints, inlayHint{Position: offsetPosition(x.text, end),
			Label: strings.Join(labels, " "), Kind: 1, PaddingLeft: true})
	}
}

func emptyRow(r core.Row) bool { return len(r.Labels) == 0 && r.Tail == "" }

func multPrefix(m ir.Mult) string {
	switch m {
	case ir.Erased:
		return "0 "
	case ir.Linear:
		return "1 "
	}
	return ""
}

func multName(m ir.Mult) string {
	switch m {
	case ir.Erased:
		return "0 (erased: no run-time representation)"
	case ir.Linear:
		return "1 (linear: used exactly once)"
	}
	return "ω (unrestricted)"
}

// signature renders an elaborated declaration's head with its inferred
// effect row and grade.
func signature(d *core.Decl) string {
	s, _ := signatureLabel(d)
	return s
}

// signatureLabel is signature(d) with the [start, end) UTF-16 offsets of
// its explicit parameters.
func signatureLabel(d *core.Decl) (string, [][2]int) {
	var b strings.Builder
	var params [][2]int
	b.WriteString(d.Kind + " " + d.Name)
	for _, p := range d.Params {
		open, close := "(", ")"
		if p.Implicit {
			open, close = "{", "}"
		} else if p.Instance {
			open, close = "[", "]"
		}
		b.WriteByte(' ')
		lo := utf16Len(b.String())
		fmt.Fprintf(&b, "%s%s%s : %s%s", open, multPrefix(p.Mult), p.Name, p.Type, close)
		if !p.Implicit && !p.Instance {
			params = append(params, [2]int{lo, utf16Len(b.String())})
		}
	}
	if d.Result != nil {
		b.WriteString(" : " + d.Result.String())
	}
	if !emptyRow(d.Effect) {
		b.WriteString(" ! " + d.Effect.String())
	}
	if d.Grade.Op != ir.GZero {
		b.WriteString(" [" + d.Grade.String() + "]")
	}
	return b.String(), params
}

func (x *index) globals() []*symbol {
	var out []*symbol
	for _, s := range x.syms {
		if s.global() {
			out = append(out, s)
		}
	}
	return out
}

// symbolAt is the symbol used or defined at offset off of the document.
func (x *index) symbolAt(off int) (*symbol, *core.Term) {
	for _, o := range x.occs {
		if contains(o.span, off) {
			return o.sym, o.term
		}
	}
	for _, s := range x.syms {
		if s.def.File == x.doc && contains(s.def, off) {
			return s, nil
		}
	}
	return nil, nil
}

func (x *index) locationOf(s ir.Span) (location, bool) {
	src, ok := x.files[s.File]
	if !ok {
		return location{}, false
	}
	return location{URI: src.uri, Range: irSpanRange(src.text, s)}, true
}

// occurrences are the distinct source spans of sym: its definition (when
// withDef) and its uses in the document, in source order.
func (x *index) occurrences(sym *symbol, withDef bool) []ir.Span {
	var out []ir.Span
	seen := map[ir.Span]bool{}
	add := func(s ir.Span) {
		if _, ok := x.files[s.File]; ok && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	if withDef {
		add(sym.def)
	}
	uses := slices.Clone(sym.uses)
	slices.SortFunc(uses, func(a, b ir.Span) int { return int(a.Lo) - int(b.Lo) })
	for _, u := range uses {
		add(u)
	}
	return out
}

func hover(doc *document, an *analysis, p position) any {
	if doc == nil {
		return nil
	}
	off := positionOffset(doc.Text, p)
	var parts []string
	if an != nil && an.idx != nil {
		x := an.idx
		obls := []core.Obligation{}
		for _, o := range x.obligations {
			if contains(o.Span, off) {
				obls = append(obls, o)
			}
		}
		sort.SliceStable(obls, func(i, j int) bool { return spanLen(obls[i].Span) < spanLen(obls[j].Span) })
		for _, o := range obls {
			parts = append(parts, proofState(o))
		}
		if sym, use := x.symbolAt(off); sym != nil {
			parts = append(parts, symbolHover(sym, use))
			if sym.decl != nil {
				for _, d := range doc.File.Decls {
					if d.Name == sym.name && len(d.Docs) > 0 {
						parts = append(parts, strings.TrimSpace(strings.Join(d.Docs, "\n")))
					}
				}
			}
		} else if t := x.termAt(off); t != nil {
			parts = append(parts, termHover(t))
		}
	}
	if len(parts) == 0 {
		return nil
	}
	return map[string]any{"contents": map[string]any{"kind": "markdown", "value": strings.Join(parts, "\n\n---\n\n")}}
}

func (x *index) termAt(off int) *core.Term {
	for _, t := range x.terms { // smallest span first
		if contains(t.Span, off) {
			return t
		}
	}
	return nil
}

func symbolHover(sym *symbol, use *core.Term) string {
	if sym.decl != nil {
		return "```hilang\n" + signature(sym.decl) + "\n```"
	}
	ty := sym.typ
	if use != nil && use.Type != nil {
		ty = use.Type
	}
	s := "```hilang\n" + sym.name
	if ty != nil {
		s += " : " + ty.String()
	}
	s += "\n```\n" + sym.kind
	if !sym.global() {
		s += " · multiplicity " + multName(sym.mult)
	}
	if use != nil {
		s += effectGrade(use)
	}
	return s
}

func termHover(t *core.Term) string {
	s := "```hilang\n"
	if t.Type != nil {
		s += ": " + t.Type.String()
	} else {
		s += t.String()
	}
	return s + "\n```" + effectGrade(t)
}

func effectGrade(t *core.Term) string {
	s := ""
	if !emptyRow(t.Effect) {
		s += "\n\neffects: `" + t.Effect.String() + "`"
	}
	if t.Grade.Op != ir.GZero {
		s += "\n\ngrade: `" + t.Grade.String() + "`"
	}
	return s
}

// proofState renders one obligation: goal, hypotheses, status and solver.
func proofState(o core.Obligation) string {
	var b strings.Builder
	fmt.Fprintf(&b, "**proof obligation** (%s)\n\n", o.Kind)
	if len(o.Assumptions) == 0 {
		b.WriteString("hypotheses: none\n\n")
	} else {
		b.WriteString("hypotheses:\n")
		for _, a := range o.Assumptions {
			fmt.Fprintf(&b, "- `%s`\n", a)
		}
		b.WriteByte('\n')
	}
	fmt.Fprintf(&b, "goal: `%s`\n\n", o.Goal)
	status := "open"
	if o.Discharged {
		status = "discharged"
	}
	solver := o.Solver
	if solver == "" {
		solver = "kernel"
	}
	fmt.Fprintf(&b, "status: %s · solver: %s", status, solver)
	if o.CertHash != (hash.Hash{}) {
		fmt.Fprintf(&b, " · certificate: `%s`", o.CertHash.String()[:16])
	}
	return b.String()
}

func definition(doc *document, an *analysis, p position) any {
	if doc == nil || an == nil || an.idx == nil {
		return nil
	}
	sym, _ := an.idx.symbolAt(positionOffset(doc.Text, p))
	if sym == nil {
		return nil
	}
	loc, ok := an.idx.locationOf(sym.def)
	if !ok {
		return nil
	}
	return loc
}

func references(doc *document, an *analysis, p position, withDef bool) []location {
	out := []location{}
	if doc == nil || an == nil || an.idx == nil {
		return out
	}
	x := an.idx
	sym, _ := x.symbolAt(positionOffset(doc.Text, p))
	if sym == nil {
		return out
	}
	for _, s := range x.occurrences(sym, withDef) {
		if loc, ok := x.locationOf(s); ok {
			out = append(out, loc)
		}
	}
	return out
}

type inlayHint struct {
	Position    position `json:"position"`
	Label       string   `json:"label"`
	Kind        int      `json:"kind"`
	PaddingLeft bool     `json:"paddingLeft,omitempty"`
}

func inlayHints(doc *document, an *analysis) []inlayHint {
	out := []inlayHint{}
	if doc == nil || an == nil || an.idx == nil {
		return out
	}
	out = append(out, an.idx.hints...)
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i].Position, out[j].Position
		return a.Line < b.Line || a.Line == b.Line && a.Character < b.Character
	})
	return out
}

// Semantic token types; proof and ghost are distinct from ordinary code.
const (
	tokVariable = 3
	tokKeyword  = 4
	tokNumber   = 5
	tokString   = 6
	tokComment  = 7
	tokProof    = 8
	tokGhost    = 9
)

func semanticLegend() map[string]any {
	types := []string{"namespace", "type", "function", "variable", "keyword", "number",
		"string", "comment", "proof", "ghost", "effect", "grade"}
	return map[string]any{
		"tokenTypes":     types,
		"tokenModifiers": []string{"declaration", "definition", "readonly", "deprecated"},
	}
}

func lexicalType(k syntax.TokenKind) int {
	switch k {
	case syntax.TokIdent, syntax.TokQIdent:
		return tokVariable
	case syntax.TokKeyword:
		return tokKeyword
	case syntax.TokInt, syntax.TokFloat:
		return tokNumber
	case syntax.TokString, syntax.TokChar:
		return tokString
	case syntax.TokComment, syntax.TokDocComment:
		return tokComment
	case syntax.TokProofNote:
		return tokProof
	default:
		return 0
	}
}

// semanticTokens classifies the lexical tokens, marking the binders of
// multiplicity 0 and their uses as ghost and the text of proofs as proof.
func semanticTokens(doc *document, an *analysis, r *rangeObj) map[string]any {
	data := []uint32{}
	if doc == nil {
		return map[string]any{"data": data}
	}
	ghosts := map[uint32]bool{}
	var proofs []ir.Span
	if an != nil && an.idx != nil {
		for _, s := range an.idx.syms {
			if !s.ghost {
				continue
			}
			if s.def.File == an.idx.doc {
				ghosts[s.def.Lo] = true
			}
			for _, u := range s.uses {
				ghosts[u.Lo] = true
			}
		}
		proofs = an.idx.proofs
	}
	inProof := func(off uint32) bool {
		for _, p := range proofs {
			if p.Lo <= off && off < p.Hi {
				return true
			}
		}
		return false
	}
	// The requested range, as byte offsets: tokens overlapping it.
	from, to := 0, len(doc.Text)
	if r != nil {
		from, to = positionOffset(doc.Text, r.Start), positionOffset(doc.Text, r.End)
	}
	toks := doc.Tokens
	byStart := func(a, b syntax.Token) int { return int(a.Span.Lo) - int(b.Span.Lo) }
	if !slices.IsSortedFunc(toks, byStart) {
		toks = slices.Clone(toks)
		slices.SortStableFunc(toks, byStart)
	}
	// Each token becomes one entry per line it covers; lengths and
	// columns are UTF-16 code units, as the protocol requires. Positions
	// advance with the tokens, so the encoding is linear in the text.
	cur := textCursor{text: doc.Text}
	prev := position{}
	for _, t := range toks {
		kind := lexicalType(t.Kind)
		switch {
		case t.Kind == syntax.TokEOF || t.Kind == syntax.TokNewline || t.Kind == syntax.TokIndent || t.Kind == syntax.TokDedent:
			continue
		case ghosts[t.Span.Lo] && (t.Kind == syntax.TokIdent || t.Kind == syntax.TokQIdent):
			kind = tokGhost
		case kind != tokComment && inProof(t.Span.Lo):
			kind = tokProof
		}
		lo, hi := min(int(t.Span.Lo), len(doc.Text)), min(int(t.Span.Hi), len(doc.Text))
		if lo >= to {
			break // the tokens are in source order
		}
		if hi <= from {
			continue
		}
		for lo < hi {
			end := hi
			if nl := strings.IndexByte(doc.Text[lo:hi], '\n'); nl >= 0 {
				end = lo + nl
			}
			if length := utf16Len(doc.Text[lo:end]); length > 0 {
				start := cur.advance(lo)
				dc := start.Character
				if start.Line == prev.Line {
					dc -= prev.Character
				}
				data = append(data, uint32(start.Line-prev.Line), uint32(dc), uint32(length), uint32(kind), 0)
				prev = start
			}
			lo = end + 1
		}
	}
	return map[string]any{"data": data}
}

// textCursor maps increasing byte offsets of text to positions,
// scanning each byte once.
type textCursor struct {
	text string
	off  int
	pos  position
}

func (c *textCursor) advance(off int) position {
	for c.off < off {
		r, size := utf8.DecodeRuneInString(c.text[c.off:])
		if r == '\n' {
			c.pos.Line++
			c.pos.Character = 0
		} else {
			c.pos.Character += utf16.RuneLen(r)
		}
		c.off += size
	}
	return c.pos
}
