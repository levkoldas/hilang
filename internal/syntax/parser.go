package syntax

import (
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Parse lexes src and parses the concrete syntax tree of a HILANG module.
//
// Errors do not stop parsing: a declaration that fails to parse is skipped
// up to the next declaration boundary (the next line starting at or left
// of its column) and parsing resumes there. The returned error is an
// ErrorList holding every lexical and syntax error in source order; the
// returned file then holds the declarations that parsed.
func Parse(src []byte, file hash.Hash) (*File, error) {
	normalized, err := Normalize(src)
	if err != nil {
		if e, ok := err.(*Error); ok {
			e.File, e.Span.File = file, file
		}
		return nil, err
	}
	l := tokenLayout{src: normalized, file: file, compact: make([]lexeme, 0, tokenCapacity(normalized))}
	l.scan()
	toks := l.compact
	line := 1
	if len(toks) > 0 {
		line = toks[len(toks)-1].Line
	}
	end := len(normalized)
	p := &parser{toks: toks, file: file, src: normalized, errs: l.errs, eof: lexeme{
		Kind: TokEOF, Line: line + 1, Column: 1, lo: end, hi: end,
	}}
	f := &File{FileHash: file, Source: normalized}
	p.parseFile(f)
	p.attachDocs(f.Decls)
	f.ProofNotes = append(f.ProofNotes, p.notes...)
	for i := range toks {
		if c, ok := p.comment(&toks[i]); ok {
			f.Comments = append(f.Comments, c)
		}
	}
	if len(toks) > 0 {
		f.Spans = make([]ir.Span, len(toks))
		for i := range toks {
			f.Spans[i] = toks[i].span(file)
		}
	}
	if len(p.errs) > 0 {
		return f, p.errs.sorted()
	}
	return f, nil
}

// lineLayout is the layout column of a line-limited context (contracts,
// theorem statements): no following line continues it.
const lineLayout = math.MaxInt

type parser struct {
	toks  []lexeme
	pos   int
	file  hash.Hash
	src   []byte
	eof   lexeme
	notes []string
	errs  ErrorList
	// layout is the column of the innermost layout context: a line whose
	// first token is right of it continues the current statement, one at
	// it starts the next statement, one left of it closes the context.
	// It is 0 inside brackets, where line breaks are insignificant.
	layout int
	// prevLine is the line of the last significant token consumed.
	prevLine int
	// inArm is set while parsing a match arm outside brackets, where `|`
	// begins the next arm instead of being an operator.
	inArm bool
	// inAngle is set in a formula argument of `<…>`, where `>` closes the
	// list.
	inAngle bool
}

func (p *parser) comment(t *lexeme) (Comment, bool) {
	kind := CommentLine
	switch t.Kind {
	case TokDocComment:
		kind = CommentDoc
	case TokProofNote:
		kind = CommentProofNote
	case TokComment:
		if t.hi-t.lo >= 4 && p.src[t.lo+1] == '*' {
			kind = CommentBlock
		}
	default:
		return Comment{}, false
	}
	return Comment{Kind: kind, Text: t.Text, Span: t.span(p.file)}, true
}

func (p *parser) cur() *lexeme {
	if p.pos < len(p.toks) {
		return &p.toks[p.pos]
	}
	return &p.eof
}

func (p *parser) at(kind TokenKind, text string) bool {
	t := p.cur()
	return t.Kind == kind && (text == "" || t.Text == text)
}

func (p *parser) atText(text string) bool {
	t := p.cur()
	return t.Text == text && t.Kind != TokEOF && t.Kind != TokString && t.Kind != TokChar
}

func (p *parser) atKeyword(text string) bool { return p.at(TokKeyword, text) }
func (p *parser) atSym(text string) bool     { return p.at(TokSymbol, text) }

func isTrivia(k TokenKind) bool {
	return k == TokComment || k == TokDocComment || k == TokProofNote
}

func (p *parser) advance() *lexeme {
	if p.pos >= len(p.toks) {
		return &p.eof
	}
	t := &p.toks[p.pos]
	p.pos++
	switch t.Kind {
	case TokProofNote:
		p.notes = append(p.notes, t.Text)
	case TokComment, TokDocComment, TokNewline, TokIndent, TokDedent:
	default:
		p.prevLine = t.Line
	}
	return t
}

func (p *parser) fail(expected ...string) *Error {
	t := p.cur()
	msg := "unexpected " + describe(t)
	return newSpanError(msg, t.Line, t.Column, t.lo, t.hi, p.file, expected)
}

func describe(t *lexeme) string {
	switch t.Kind {
	case TokEOF:
		return "end of file"
	case TokNewline:
		return "end of line"
	case TokIndent:
		return "indentation"
	case TokDedent:
		return "end of block"
	case TokString:
		return "string " + strconv.Quote(t.Text)
	}
	return "token " + strconv.Quote(t.Text)
}

func (p *parser) expectText(text string) error {
	if p.atText(text) {
		p.advance()
		return nil
	}
	return p.fail(strconv.Quote(text))
}

func (p *parser) skipTrivia() {
	for isTrivia(p.cur().Kind) {
		p.advance()
	}
}

// nextSignificant returns the index of the next token that is neither a
// comment nor a line break.
func (p *parser) nextSignificant() int {
	i := p.pos
	for i < len(p.toks) && (isTrivia(p.toks[i].Kind) || p.toks[i].Kind == TokNewline) {
		i++
	}
	return i
}

func (p *parser) skipTo(i int) {
	for p.pos < i {
		p.advance()
	}
}

// more reports whether the next token continues the current statement
// under the layout rule, and if so moves to it past comments and line
// breaks. A token on a later line continues the statement when it is right
// of the layout column; `then`, `else` and `in` also continue it at the
// column, so an if or let may put them under its first line.
func (p *parser) more() bool {
	i := p.nextSignificant()
	t := tokenAt(p.toks, i)
	if t.Kind == TokEOF || t.Kind == TokDedent || t.Kind == TokIndent {
		return false
	}
	if t.Line > p.prevLine && p.layout > 0 {
		if t.Column < p.layout || t.Column == p.layout && !continuesAtColumn(t) {
			return false
		}
	}
	p.skipTo(i)
	return true
}

func continuesAtColumn(t *lexeme) bool {
	return t.Kind == TokKeyword && (t.Text == "then" || t.Text == "else" || t.Text == "in")
}

// skipToExpr moves to the next significant token where an expression is
// required (after an operator or a keyword such as `then`).
func (p *parser) skipToExpr() { p.skipTo(p.nextSignificant()) }

// nested runs parse with the layout rule suspended, as inside brackets.
func (p *parser) nested(parse func() error) error {
	saved, savedArm, savedAngle := p.layout, p.inArm, p.inAngle
	p.layout, p.inArm, p.inAngle = 0, false, false
	err := parse()
	p.layout, p.inArm, p.inAngle = saved, savedArm, savedAngle
	return err
}

// withLayout runs parse in a layout context at column col.
func (p *parser) withLayout(col int, parse func() error) error {
	saved := p.layout
	p.layout = col
	err := parse()
	p.layout = saved
	return err
}

func (p *parser) skipSeparators() {
	for {
		switch p.cur().Kind {
		case TokNewline, TokIndent, TokDedent, TokComment, TokDocComment, TokProofNote:
			p.advance()
		case TokSymbol:
			if p.cur().Text == ";" {
				p.advance()
			} else {
				return
			}
		default:
			return
		}
	}
}

// skipNewlinesOnly skips line separators and comments but preserves layout
// indentation tokens so a block can consume its own INDENT/DEDENT pair.
func (p *parser) skipNewlinesOnly() {
	for {
		switch p.cur().Kind {
		case TokNewline, TokComment, TokDocComment, TokProofNote:
			p.advance()
		case TokSymbol:
			if p.cur().Text == ";" {
				p.advance()
			} else {
				return
			}
		default:
			return
		}
	}
}

func (p *parser) spanFrom(start int) ir.Span {
	for start < p.pos-1 && start < len(p.toks) && !isSignificant(p.toks[start].Kind) {
		start++
	}
	end := p.pos - 1
	for end > start && end < len(p.toks) && !isSignificant(p.toks[end].Kind) {
		end--
	}
	if start >= len(p.toks) {
		return ir.Span{File: p.file, Lo: uint32(p.eof.lo), Hi: uint32(p.eof.hi)}
	}
	if end < start || end >= len(p.toks) {
		end = start
	}
	return ir.Span{File: p.file, Lo: uint32(p.toks[start].lo), Hi: uint32(p.toks[end].hi)}
}

func isSignificant(k TokenKind) bool {
	return !isTrivia(k) && k != TokNewline && k != TokIndent && k != TokDedent
}

func isNameToken(t *lexeme) bool {
	return t.Kind == TokIdent || t.Kind == TokQIdent
}

func (p *parser) parseName(expected ...string) (string, error) {
	p.skipTrivia()
	if isNameToken(p.cur()) {
		return p.advance().Text, nil
	}
	if len(expected) == 0 {
		expected = []string{"IDENT"}
	}
	return "", p.fail(expected...)
}

// skipToDecl skips the separators between declarations. Documentation
// comments and proof notes stay for the declaration they precede; a DEDENT
// stays when it closes the enclosing block.
func (p *parser) skipToDecl(dedent bool) {
	for {
		switch t := p.cur(); t.Kind {
		case TokNewline, TokIndent, TokComment:
			p.advance()
		case TokDedent:
			if dedent {
				return
			}
			p.advance()
		case TokSymbol:
			if t.Text != ";" {
				return
			}
			p.advance()
		default:
			return
		}
	}
}

func (p *parser) parseFile(f *File) {
	p.skipToDecl(false)
	for p.cur().Kind != TokEOF {
		t := p.cur()
		switch {
		case f.Module == "" && (t.Kind == TokDocComment || t.Kind == TokProofNote):
			p.advance() // file documentation before the header
		case t.Kind == TokDirective:
			parts := strings.Fields(p.advance().Text)
			if len(parts) > 0 {
				f.Directives = append(f.Directives, Directive{
					Name: parts[0], Args: parts[1:], Span: t.span(p.file),
				})
			}
		case t.Kind == TokSymbol && t.Text == "@" && f.Module == "":
			attr, err := p.parseAttribute()
			if err != nil {
				p.recover(t, err)
				continue
			}
			f.Attributes = append(f.Attributes, attr)
		case t.Kind == TokKeyword && t.Text == "module":
			p.advance()
			name, err := p.parseName("QIDENT")
			if err != nil {
				p.recover(t, err)
				continue
			}
			f.Module = name
			if p.atKeyword("where") {
				p.advance()
			}
			f.ModuleSpan = ir.Span{File: p.file, Lo: uint32(t.lo), Hi: uint32(p.toks[p.pos-1].hi)}
		default:
			d, err := p.parseDecl()
			if err != nil {
				p.recover(t, err)
				continue
			}
			f.Decls = append(f.Decls, d)
		}
		p.skipToDecl(false)
	}
}

// recover records err and skips to the next declaration boundary: the
// first token beginning a line at or left of the failed declaration's
// column.
func (p *parser) recover(start *lexeme, err error) {
	if e, ok := err.(*Error); ok {
		p.errs = append(p.errs, e)
	} else {
		p.errs = append(p.errs, newSpanError(err.Error(), start.Line, start.Column, start.lo, start.hi, p.file, nil))
	}
	if p.pos < len(p.toks) && &p.toks[p.pos] == start {
		p.advance()
	}
	for p.pos < len(p.toks) {
		t := &p.toks[p.pos]
		if isSignificant(t.Kind) && t.Line > p.prevLine && t.Column <= start.Column {
			return
		}
		p.advance()
	}
}

var contractLeads = map[string]bool{
	"requires": true, "ensures": true, "decreases": true, "termination_by": true,
	"decreasing_by": true, "allocation": true, "stack": true, "flow": true,
	"constant_time": true, "proof_budget": true, "solver": true, "hint": true,
	"no_race": true, "no_syscall": true, "no_alloc": true, "target": true,
	"abi": true, "align": true,
}

var researchKeywords = map[string]bool{
	"synthesize": true, "hls": true, "transaction": true, "agent_action": true,
	"crypto_protocol": true, "temporal": true, "bitemporal": true, "qos": true,
	"approx": true, "reliability": true, "fairness": true, "shift": true,
	"lineage": true, "storage": true, "stream": true, "analog": true,
	"mixed": true, "dqc": true, "qec": true,
}

var fieldDeclKeywords = map[string]bool{
	"protocol": true, "region": true, "feature": true, "target": true,
	"attribute": true,
}

func (p *parser) parseDecl() (Decl, error) {
	start := p.pos
	d := Decl{}
	// The first attribute on the line the declaration starts on.
	attrLine, attrCol := -1, 0
loop:
	for {
		switch t := p.cur(); t.Kind {
		case TokNewline, TokIndent, TokDocComment, TokProofNote, TokComment:
			p.advance()
		case TokSymbol:
			if t.Text != "@" {
				break loop
			}
			if t.Line != attrLine {
				attrLine, attrCol = t.Line, t.Column
			}
			a, err := p.parseAttribute()
			if err != nil {
				return d, err
			}
			d.Attributes = append(d.Attributes, a)
		default:
			break loop
		}
	}
	// The declaration's column is its layout context: a following line
	// right of it continues the declaration. Attributes written on the
	// declaration's own line start it.
	saved := p.layout
	p.layout = p.cur().Column
	if p.cur().Line == attrLine {
		p.layout = attrCol
	}
	defer func() { p.layout = saved }()
	// Totality and purity modifiers may precede the declaration keyword
	// (`total fn f`, `partial fn g`).
	for p.atKeyword("total") || p.atKeyword("partial") || p.atKeyword("pure") {
		d.Modifiers = append(d.Modifiers, p.advance().Text)
		p.skipTrivia()
	}
	t := p.cur()
	if t.Kind != TokKeyword && t.Kind != TokIdent {
		return d, p.fail("declaration")
	}
	if len(d.Modifiers) > 0 && t.Text != "fn" && !researchKeywords[t.Text] {
		return d, p.fail("fn")
	}
	var err error
	switch t.Text {
	case "import":
		d.Kind, err = DeclImport, p.parseImport(&d)
	case "effect":
		d.Kind, err = DeclEffect, p.parseEffect(&d)
	case "handler":
		d.Kind, err = DeclHandler, p.parseHandler(&d)
	case "data":
		d.Kind, err = DeclData, p.parseData(&d)
	case "type":
		d.Kind, err = DeclType, p.parseTypeDecl(&d)
	case "fn":
		d.Kind, err = DeclFn, p.parseFn(&d)
	case "theorem":
		d.Kind, err = DeclTheorem, p.parseTheorem(&d)
	case "lemma":
		d.Kind, err = DeclLemma, p.parseTheorem(&d)
	case "law":
		d.Kind, err = DeclLaw, p.parseLaw(&d)
	case "measure":
		d.Kind, err = DeclMeasure, p.parseMeasure(&d)
	case "macro":
		d.Kind, d.Keyword, err = DeclMacro, "macro", p.parseMacro(&d)
	case "instance":
		d.Kind, err = DeclInstance, p.parseInstance(&d)
	case "structure":
		d.Kind, err = DeclStructure, p.parseFieldDecl(&d)
	case "class":
		d.Kind, err = DeclClass, p.parseFieldDecl(&d)
	case "mutual":
		d.Kind, err = DeclMutual, p.parseMutual(&d)
	default:
		if researchKeywords[t.Text] {
			d.Kind, d.Keyword, err = DeclResearch, t.Text, p.parseFn(&d)
		} else if t.Kind == TokKeyword {
			d.Kind = declKindForKeyword(t.Text)
			d.Keyword = t.Text
			err = p.parseGeneric(&d)
		} else {
			err = p.fail("declaration")
		}
	}
	if err != nil {
		return d, err
	}
	d.Span = p.spanFrom(start)
	return d, nil
}

func declKindForKeyword(k string) DeclKind {
	switch k {
	case "protocol":
		return DeclProtocol
	case "region":
		return DeclRegion
	case "target":
		return DeclTarget
	default:
		return DeclFeature
	}
}

func (p *parser) parseImport(d *Decl) error {
	p.advance()
	path, err := p.parseName("QIDENT")
	if err != nil {
		return err
	}
	d.Path = path
	d.Name = path
	if p.atKeyword("as") {
		p.advance()
		alias, err := p.parseName()
		if err != nil {
			return err
		}
		d.Alias = alias
	}
	if p.atKeyword("hash") {
		p.advance()
		if p.cur().Kind != TokString {
			return p.fail("STRING")
		}
		d.Hash = p.advance().Text
	}
	return nil
}

func (p *parser) parseEffect(d *Decl) error {
	p.advance()
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	// Parameters are explicit binders: `{` opens the operations.
	for p.atSym("(") && isBinderStart(p.toks, p.pos) {
		group, err := p.parseBinderGroup("(")
		if err != nil {
			return err
		}
		d.Binders = append(d.Binders, group...)
	}
	p.skipSeparators()
	if p.atKeyword("where") {
		p.advance()
	}
	p.skipSeparators()
	if err := p.expectText("{"); err != nil {
		return err
	}
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		opName, err := p.parseName()
		if err != nil {
			return err
		}
		if err := p.expectText(":"); err != nil {
			return err
		}
		ty, err := p.parseType()
		if err != nil {
			return err
		}
		d.Ops = append(d.Ops, OpDecl{Name: opName, Type: ty, Span: p.spanFrom(start)})
		if p.atSym(";") {
			p.advance()
		}
	}
	return p.expectText("}")
}

func (p *parser) parseHandler(d *Decl) error {
	p.advance()
	for p.atKeyword("multishot") || p.atKeyword("oneshot") {
		d.Modifiers = append(d.Modifiers, p.advance().Text)
	}
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if isBinderStart(p.toks, p.pos) {
		if d.Binders, err = p.parseBinders(); err != nil {
			return err
		}
	}
	if p.atSym(":") {
		p.advance()
		path, err := p.parseName("QIDENT")
		if err != nil {
			return err
		}
		d.Path = path
		if p.atSym("<") {
			// The angle form of the arguments, as in a row label:
			// `handler tick : interrupt<5> where …`.
			if d.TypeArgs, err = p.parseAngleArgs(); err != nil {
				return err
			}
		}
		for startsTypeArg(p.cur()) {
			arg, err := p.parseTypeArg()
			if err != nil {
				return err
			}
			d.TypeArgs = append(d.TypeArgs, *arg)
		}
	}
	p.skipSeparators()
	if err := p.expectKeyword("where"); err != nil {
		return err
	}
	brace, err := p.openBlock()
	if err != nil {
		return err
	}
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		if !p.atKeyword("op") {
			return p.fail("op")
		}
		col := p.cur().Column
		p.advance()
		opName, err := p.parseName()
		if err != nil {
			return err
		}
		var pats []Pattern
		var body *Expr
		err = p.withLayout(col, func() error {
			var err error
			// An operation without arguments has a clause without
			// patterns: `op ask => …`.
			if !p.atSym("=>") {
				if pats, err = p.parseArgPatterns(); err != nil {
					return err
				}
			}
			if !p.more() || !p.atSym("=>") {
				return p.fail("=>")
			}
			p.advance()
			body, err = p.parseBody()
			return err
		})
		if err != nil {
			return err
		}
		d.Clauses = append(d.Clauses, Clause{Name: opName, Patterns: pats, Body: body, Span: p.spanFrom(start)})
	}
	return p.closeBlock(brace)
}

// parseData reads `data D (x : T)… (: Ty)? where ctors`: the binders are
// the parameter telescope and the optional result type gives the indices.
func (p *parser) parseData(d *Decl) error {
	p.advance()
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if d.Binders, err = p.parseTelescope(); err != nil {
		return err
	}
	if p.more() && p.atSym(":") {
		p.advance()
		if d.Result, err = p.parseType(); err != nil {
			return err
		}
	}
	p.skipSeparators()
	if err := p.expectKeyword("where"); err != nil {
		return err
	}
	brace, err := p.openBlock()
	if err != nil {
		return err
	}
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		ctorName, err := p.parseName()
		if err != nil {
			return err
		}
		if err := p.expectText(":"); err != nil {
			return err
		}
		ty, err := p.parseType()
		if err != nil {
			return err
		}
		d.Ctors = append(d.Ctors, CtorDecl{Name: ctorName, Type: ty, Span: p.spanFrom(start)})
	}
	return p.closeBlock(brace)
}

func (p *parser) parseTypeDecl(d *Decl) error {
	p.advance()
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if isBinderStart(p.toks, p.pos) {
		if d.Binders, err = p.parseBinders(); err != nil {
			return err
		}
	}
	if err := p.expectText("="); err != nil {
		return err
	}
	ty, err := p.parseType()
	if err != nil {
		return err
	}
	d.Result = ty
	return nil
}

func (p *parser) parseFn(d *Decl) error {
	p.advance() // fn or research keyword
	for p.atKeyword("total") || p.atKeyword("partial") || p.atKeyword("pure") ||
		p.atKeyword("linear") || p.atKeyword("erased") || p.atKeyword("unrestricted") {
		d.Modifiers = append(d.Modifiers, p.advance().Text)
	}
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	return p.parseDeclTail(d)
}

func (p *parser) parseDeclTail(d *Decl) error {
	if p.atSym("(") && tokenAt(p.toks, p.pos+1).Text == ")" {
		p.advance()
		p.advance()
	} else if isBinderStart(p.toks, p.pos) {
		bs, err := p.parseBinders()
		if err != nil {
			return err
		}
		d.Binders = bs
	}
	// The result type, effect row and grade may each begin a continuation
	// line.
	if p.more() && (p.atSym(":") || p.atSym("->") || p.atSym("→") || p.atSym("=>")) {
		p.advance()
		ty, err := p.parseType()
		if err != nil {
			return err
		}
		d.Result = ty
	}
	if p.more() && p.atSym("!") {
		p.advance()
		row, err := p.parseRow()
		if err != nil {
			return err
		}
		d.Effect = row
	}
	if p.more() && p.atSym("[") && !isBinderStart(p.toks, p.pos) {
		p.advance()
		g, err := p.parseGrade()
		if err != nil {
			return err
		}
		if err := p.expectText("]"); err != nil {
			return err
		}
		d.Grade = g
	}
	for p.more() && contractLeads[p.cur().Text] {
		c, err := p.parseContract()
		if err != nil {
			return err
		}
		d.Contracts = append(d.Contracts, c)
	}
	if p.more() && p.atSym("=") {
		p.advance()
		body, err := p.parseBody()
		if err != nil {
			return err
		}
		d.Body = body
		return nil
	}
	if p.more() && p.atKeyword("where") {
		return p.parseWhereDecls(d)
	}
	return nil
}

func (p *parser) parseTheorem(d *Decl) error {
	p.advance()
	return p.parseTheoremBody(d)
}

func (p *parser) parseTheoremBody(d *Decl) error {
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if isBinderStart(p.toks, p.pos) {
		// Universally quantified variables: `law cancel (x : Int) (y : Int) : …`.
		bs, err := p.parseBinders()
		if err != nil {
			return err
		}
		d.Binders = bs
	}
	if err := p.expectText(":"); err != nil {
		return err
	}
	saved := p.layout
	p.layout = lineLayout
	var ty *TypeExpr
	if p.statementIsFormula() {
		// A proposition over terms (`(x + y) - y = x`): the statement is
		// the formula itself, a refinement of Prop.
		at := p.cur().span(p.file)
		f, ferr := p.parseFormula()
		err = ferr
		ty = &TypeExpr{Kind: TypeRefine, Name: "_", Left: &TypeExpr{Kind: TypeName, Name: "Prop", Span: at}, Pred: f, Span: at}
		if f != nil {
			ty.Span = f.Span
		}
	} else {
		ty, err = p.parseType()
	}
	p.layout = saved
	if err != nil {
		return err
	}
	d.Result = ty
	p.more()
	if p.atSym(":=") || p.atSym("=") {
		p.advance()
	} else {
		return p.fail(":=", "=")
	}
	pr, err := p.parseProof()
	if err != nil {
		return err
	}
	d.Proof = pr
	return nil
}

// statementIsFormula reports whether the theorem statement ahead (up to
// `:=` on the same line) is a proposition over terms (`x + 0 = x`,
// `∀ n : Nat, n + 0 = n`): it contains a comparison or starts with a
// quantifier or negation, and has no type-level arrow.
func (p *parser) statementIsFormula() bool {
	first := p.cur().Text
	formula := first == "∀" || first == "∃" || first == "¬"
	for i := p.pos; i < len(p.toks); i++ {
		t := p.toks[i]
		if t.Kind == TokNewline || t.Kind == TokIndent || t.Kind == TokDedent || t.Text == ":=" {
			break
		}
		switch t.Text {
		case "->", "→", "Π":
			return false
		}
		if t.Kind == TokSymbol && formulaInfix[t.Text] <= formCompare && formulaInfix[t.Text] > 0 {
			formula = true
		}
	}
	return formula
}

func (p *parser) parseLaw(d *Decl) error {
	p.advance() // law
	if p.atKeyword("theorem") {
		p.advance()
	}
	return p.parseTheoremBody(d)
}

// parseMacro reads `macro name (p : Expr)* = template`; the template may
// be written `quote { … }` with `unquote p` splices.
func (p *parser) parseMacro(d *Decl) error {
	p.advance()
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if isBinderStart(p.toks, p.pos) {
		bs, err := p.parseBinders()
		if err != nil {
			return err
		}
		d.Binders = bs
	}
	if err := p.expectText("="); err != nil {
		return err
	}
	body, err := p.parseBody()
	if err != nil {
		return err
	}
	d.Body = body
	return nil
}

func (p *parser) parseMeasure(d *Decl) error {
	p.advance()
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if err := p.expectText(":"); err != nil {
		return err
	}
	ty, err := p.parseType()
	if err != nil {
		return err
	}
	d.Result = ty
	return nil
}

func (p *parser) parseGeneric(d *Decl) error {
	p.advance()
	if isNameToken(p.cur()) {
		d.Name = p.advance().Text
	}
	if fieldDeclKeywords[d.Keyword] && p.atSym("{") {
		fields, err := p.parseFieldsOf(d.Keyword == "protocol")
		if err != nil {
			return err
		}
		d.Fields = fields
	}
	return p.parseDeclTail(d)
}

// parseFieldsOf reads `{ name : type; … }`; protocol fields hold session
// types (`!Int.?Bool.end`), kept as their source text.
func (p *parser) parseFieldsOf(sessions bool) ([]Field, error) {
	if err := p.expectText("{"); err != nil {
		return nil, err
	}
	var fields []Field
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expectText(":"); err != nil {
			return nil, err
		}
		var ty *TypeExpr
		if sessions {
			at := p.cur().span(p.file)
			ty = &TypeExpr{Kind: TypeName, Name: p.rawText(";", "}"), Span: at}
		} else if ty, err = p.parseType(); err != nil {
			return nil, err
		}
		fields = append(fields, Field{Name: name, Type: ty, Span: p.spanFrom(start)})
		if p.atSym(";") {
			p.advance()
		}
	}
	return fields, p.expectText("}")
}

// rawText consumes tokens up to the end of the line or an unbracketed stop
// token and returns their spelling. It reads the notations that are not
// formulas: session types and flow clauses.
func (p *parser) rawText(stops ...string) string {
	var tokens []string
	depth := 0
	for {
		t := p.cur()
		if t.Kind == TokEOF || t.Kind == TokNewline || t.Kind == TokIndent || t.Kind == TokDedent ||
			len(tokens) > 0 && t.Line > p.prevLine {
			break
		}
		if depth == 0 && (t.Kind == TokSymbol && containsString(stops, t.Text)) {
			break
		}
		switch t.Text {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			if depth == 0 {
				return joinTokens(tokens)
			}
			depth--
		}
		if !isTrivia(t.Kind) {
			tokens = append(tokens, t.Text)
		}
		p.advance()
	}
	return joinTokens(tokens)
}

func containsString(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

var noSpaceAfter = map[string]bool{"(": true, "[": true, "{": true, ".": true, ":": true, "@": true, "!": true, "?": true}
var noSpaceBefore = map[string]bool{")": true, "]": true, "}": true, ",": true, ".": true, ";": true}

func joinTokens(tokens []string) string {
	var b strings.Builder
	for i, s := range tokens {
		if i > 0 && !noSpaceAfter[tokens[i-1]] && !noSpaceBefore[s] {
			b.WriteByte(' ')
		}
		b.WriteString(s)
	}
	return b.String()
}

func (p *parser) openBlock() (bool, error) {
	p.skipNewlinesOnly()
	if p.atSym("{") {
		p.advance()
		return true, nil
	}
	if p.at(TokIndent, "") {
		p.advance()
		return false, nil
	}
	return false, p.fail("{", "INDENT")
}

func (p *parser) closeBlock(brace bool) error {
	if brace {
		p.skipNewlinesOnly()
		return p.expectText("}")
	}
	if p.at(TokDedent, "") {
		p.advance()
	}
	return nil
}

func (p *parser) parseWhereDecls(d *Decl) error {
	p.advance() // where
	brace, err := p.openBlock()
	if err != nil {
		return err
	}
	for {
		p.skipToDecl(true)
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		inner, err := p.parseDecl()
		if err != nil {
			return err
		}
		d.Where = append(d.Where, inner)
	}
	return p.closeBlock(brace)
}

func (p *parser) parseAttribute() (Attribute, error) {
	var a Attribute
	start := p.pos
	if err := p.expectText("@"); err != nil {
		return a, err
	}
	if err := p.expectText("["); err != nil {
		return a, err
	}
	for {
		p.skipTrivia()
		if p.atSym("]") {
			break
		}
		var name string
		if t := p.cur(); t.Kind == TokKeyword {
			name = p.advance().Text // keywords are valid attribute names (@[law])
		} else {
			var err error
			if name, err = p.parseName(); err != nil {
				return a, err
			}
		}
		arg := AttrArg{Name: name, Span: p.toks[p.pos-1].span(p.file)}
		if p.atSym("(") {
			p.advance()
			for {
				p.skipTrivia()
				if p.atSym(")") {
					break
				}
				if p.atSym("@") {
					na, err := p.parseAttribute()
					if err != nil {
						return a, err
					}
					arg.Nested = append(arg.Nested, na)
				} else if isNameToken(p.cur()) || p.cur().Kind == TokInt || p.cur().Kind == TokString || p.cur().Kind == TokKeyword {
					arg.Values = append(arg.Values, p.advance().Text)
				} else {
					return a, p.fail("attribute value")
				}
				if p.atSym(",") {
					p.advance()
				}
			}
			if err := p.expectText(")"); err != nil {
				return a, err
			}
		}
		a.Args = append(a.Args, arg)
		if p.atSym(",") {
			p.advance()
		}
	}
	if err := p.expectText("]"); err != nil {
		return a, err
	}
	a.Name = "attr"
	if len(a.Args) > 0 {
		a.Name = a.Args[0].Name
	}
	a.Span = p.spanFrom(start)
	return a, nil
}

// parseTelescope reads the parameters of a data, structure or class
// declaration: explicit and implicit binders.
func (p *parser) parseTelescope() ([]Binder, error) {
	var out []Binder
	for p.atSym("(") || p.atSym("{") {
		if !isBinderStart(p.toks, p.pos) {
			return nil, p.fail("(x : T)", "{x : T}")
		}
		group, err := p.parseBinderGroup(p.cur().Text)
		if err != nil {
			return nil, err
		}
		out = append(out, group...)
	}
	return out, nil
}

// parseFieldDecl reads `structure S (params) where field : T …` and
// `class C (params) (extends D T, …)? where method : T …`. A class body
// may also define default methods: `method args = e`, written like an
// instance's method definitions.
func (p *parser) parseFieldDecl(d *Decl) error {
	class := p.advance().Text == "class"
	name, err := p.parseName()
	if err != nil {
		return err
	}
	d.Name = name
	if d.Binders, err = p.parseTelescope(); err != nil {
		return err
	}
	p.skipSeparators()
	if class && p.at(TokIdent, "extends") {
		p.advance()
		for {
			super, err := p.parseType()
			if err != nil {
				return err
			}
			d.Extends = append(d.Extends, *super)
			if !p.atSym(",") {
				break
			}
			p.advance()
		}
		p.skipSeparators()
	}
	if err := p.expectKeyword("where"); err != nil {
		return err
	}
	brace, err := p.openBlock()
	if err != nil {
		return err
	}
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		col := p.cur().Column
		field, err := p.parseName()
		if err != nil {
			return err
		}
		if class && !p.atSym(":") {
			c, err := p.parseMethodDef(field, col, start)
			if err != nil {
				return err
			}
			d.Clauses = append(d.Clauses, c)
			continue
		}
		if err := p.expectText(":"); err != nil {
			return err
		}
		ty, err := p.parseType()
		if err != nil {
			return err
		}
		d.Fields = append(d.Fields, Field{Name: field, Type: ty, Span: p.spanFrom(start)})
	}
	return p.closeBlock(brace)
}

// parseMethodDef reads the rest of a method definition `method args = e`
// (an instance method, or a class's default method) whose name, at column
// col, has been read. Its arguments are atomic patterns.
func (p *parser) parseMethodDef(method string, col, start int) (Clause, error) {
	c := Clause{Name: method}
	err := p.withLayout(col, func() error {
		for p.more() && startsPatternAtom(p.cur()) {
			pat, err := p.parsePatternArg()
			if err != nil {
				return err
			}
			c.Patterns = append(c.Patterns, pat)
		}
		if !p.more() || !p.atSym("=") {
			return p.fail(`"="`)
		}
		p.advance()
		var err error
		c.Body, err = p.parseBody()
		return err
	})
	c.Span = p.spanFrom(start)
	return c, err
}

// parseInstance reads `instance name? binders? : C T where method args = e …`.
func (p *parser) parseInstance(d *Decl) error {
	p.advance() // instance
	if isNameToken(p.cur()) {
		d.Name = p.advance().Text
	}
	var err error
	if isBinderStart(p.toks, p.pos) {
		if d.Binders, err = p.parseBinders(); err != nil {
			return err
		}
	}
	if err := p.expectText(":"); err != nil {
		return err
	}
	if d.Result, err = p.parseType(); err != nil {
		return err
	}
	p.skipSeparators()
	if err := p.expectKeyword("where"); err != nil {
		return err
	}
	brace, err := p.openBlock()
	if err != nil {
		return err
	}
	for {
		p.skipNewlinesOnly()
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		start := p.pos
		col := p.cur().Column
		method, err := p.parseName()
		if err != nil {
			return err
		}
		c, err := p.parseMethodDef(method, col, start)
		if err != nil {
			return err
		}
		d.Clauses = append(d.Clauses, c)
	}
	return p.closeBlock(brace)
}

// parseMutual reads `mutual decl… end`: declarations that refer to each
// other, closed by `end` at the column of `mutual`.
func (p *parser) parseMutual(d *Decl) error {
	p.advance() // mutual
	for {
		p.skipToDecl(false)
		t := p.cur()
		if t.Kind == TokIdent && t.Text == "end" {
			p.advance()
			if len(d.Where) == 0 {
				return newSpanError("mutual block declares nothing", t.Line, t.Column, t.lo, t.hi, p.file, []string{"declaration"})
			}
			return nil
		}
		if t.Kind == TokEOF {
			return p.fail(`"end"`)
		}
		inner, err := p.parseDecl()
		if err != nil {
			return err
		}
		d.Where = append(d.Where, inner)
	}
}

// attachDocs gives each declaration the `///` documentation and `//!` proof
// notes written directly above it, wherever the parser skipped them.
func (p *parser) attachDocs(decls []Decl) {
	for i := range decls {
		d := &decls[i]
		first := sort.Search(len(p.toks), func(j int) bool { return p.toks[j].lo >= int(d.Span.Lo) })
		var docs, notes []string
	back:
		for j := first - 1; j >= 0; j-- {
			switch t := &p.toks[j]; t.Kind {
			case TokNewline, TokIndent, TokDedent:
			case TokDocComment:
				docs = append(docs, t.Text)
			case TokProofNote:
				notes = append(notes, t.Text)
			default:
				break back
			}
		}
		slices.Reverse(docs)
		slices.Reverse(notes)
		d.Docs, d.Notes = docs, notes
		p.attachDocs(d.Where)
	}
}
