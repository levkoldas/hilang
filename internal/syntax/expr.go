package syntax

import (
	"strconv"
)

// infixPrec gives the binding power of each binary operator (§1.4).
// Unary minus, `¬`, `inl`, `inr` and `pure` take an operand of power 8, so
// they bind tighter than `*` and looser than `**` and application.
var infixPrec = map[string]int{
	"=>": 1, "->": 2, "||": 3, "|": 3, "∨": 3,
	"&&": 4, "^": 4, "∧": 4,
	"=": 5, "≡": 5, "≠": 5, "≤": 5, "≥": 5, "<": 5, ">": 5, "∈": 5, "∉": 5, "&": 5,
	"+": 6, "-": 6, "+%": 6, "-%": 6, "++": 6, "<<": 6, ">>": 6,
	"*": 7, "*%": 7, "/": 7, "%": 7, "**": 8,
}

// prefixOperandPrec is the binding power of the operand of a prefix
// operator.
const prefixOperandPrec = 8

func (p *parser) expectKeyword(text string) error {
	if p.atKeyword(text) {
		p.advance()
		return nil
	}
	return p.fail(strconv.Quote(text))
}

func (p *parser) parseExpr() (*Expr, error) { return p.parseExprPrec(0) }

func (p *parser) parseExprPrec(min int) (*Expr, error) {
	start := p.pos
	lhs, err := p.parsePrefix()
	if err != nil {
		return nil, err
	}
	for {
		if !p.more() {
			return lhs, nil
		}
		t := p.cur()
		if t.Kind != TokSymbol || t.Text == "|" && p.inArm {
			return lhs, nil
		}
		prec, ok := infixPrec[t.Text]
		if !ok || prec < min {
			return lhs, nil
		}
		p.advance()
		rhs, err := p.parseExprPrec(prec + 1)
		if err != nil {
			return nil, err
		}
		lhs = &Expr{Kind: ExprOp, Name: t.Text, Fn: lhs, Args: []*Expr{rhs}, Span: p.spanFrom(start)}
	}
}

func (p *parser) parsePrefix() (*Expr, error) {
	p.skipToExpr()
	start := p.pos
	e, err := p.parsePrefixCore()
	if err != nil {
		return nil, err
	}
	for p.more() {
		switch {
		case p.atKeyword("as"):
			p.advance()
			ty, err := p.parseType()
			if err != nil {
				return nil, err
			}
			e = &Expr{Kind: ExprAs, Value: e, Type: ty, Span: p.spanFrom(start)}
		case p.atSym("▹"):
			p.advance()
			ty, err := p.parseType()
			if err != nil {
				return nil, err
			}
			e = &Expr{Kind: ExprCast, Value: e, Type: ty, Span: p.spanFrom(start)}
		default:
			return e, nil
		}
	}
	return e, nil
}

func (p *parser) parsePrefixCore() (*Expr, error) {
	start := p.pos
	t := p.cur()
	// `throw` is a contextual keyword: an effect may name an operation throw.
	if t.Kind != TokKeyword && t.Kind != TokSymbol && !(t.Kind == TokIdent && t.Text == "throw") {
		return p.parseApp()
	}
	switch t.Text {
	case "-", "¬", "!":
		p.advance()
		inner, err := p.parseExprPrec(prefixOperandPrec)
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprUnary, Name: t.Text, Value: inner, Span: p.spanFrom(start)}, nil
	case "let", "let0", "let1":
		return p.parseLet(false)
	case "if":
		p.advance()
		cond, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if !p.more() || !p.atKeyword("then") {
			return nil, p.fail(`"then"`)
		}
		p.advance()
		then, err := p.parseBody()
		if err != nil {
			return nil, err
		}
		if !p.more() || !p.atKeyword("else") {
			return nil, p.fail(`"else"`)
		}
		p.advance()
		els, err := p.parseBody()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprIf, Value: cond, Then: then, Else: els, Span: p.spanFrom(start)}, nil
	case "match":
		return p.parseMatch()
	case "fn", "λ":
		p.advance()
		var bs []Binder
		if p.atSym("(") && tokenAt(p.toks, p.pos+1).Text == ")" {
			p.advance()
			p.advance()
		} else {
			var err error
			if bs, err = p.parseBinders(); err != nil {
				return nil, err
			}
		}
		if !p.more() || !(p.atSym("=>") || p.atSym("->") || p.atSym("→")) {
			return nil, p.fail(`"=>"`)
		}
		p.advance()
		body, err := p.parseBody()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprLambda, Binders: bs, Body: body, Span: p.spanFrom(start)}, nil
	case "by":
		p.advance()
		tactics, err := p.parseProofTactics()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprBy, Tactics: tactics, Span: p.spanFrom(start)}, nil
	case "atomic", "comptime", "quote":
		kind := ExprAtomic
		if t.Text == "comptime" {
			kind = ExprComptime
		} else if t.Text == "quote" {
			kind = ExprQuote
		}
		p.advance()
		if !p.atSym("{") {
			return nil, p.fail(`"{"`)
		}
		inner, err := p.parseBraceBlock()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: kind, Body: inner, Span: p.spanFrom(start)}, nil
	case "unquote":
		// A splice binds tighter than any operator: `unquote a * unquote b`.
		p.advance()
		inner, err := p.parseAtom()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprUnquote, Body: inner, Span: p.spanFrom(start)}, nil
	case "throw", "drop", "tick", "synchronous":
		p.advance()
		inner, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		kind := ExprThrow
		switch t.Text {
		case "drop":
			kind = ExprDrop
		case "tick":
			kind = ExprTick
		case "synchronous":
			kind = ExprSynchronous
		}
		return &Expr{Kind: kind, Body: inner, Span: p.spanFrom(start)}, nil
	case "handle":
		p.advance()
		handler, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if !p.more() || !p.atKeyword("with") {
			return nil, p.fail(`"with"`)
		}
		p.advance()
		body, err := p.parseBody()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprHandle, Value: handler, Body: body, Span: p.spanFrom(start)}, nil
	case "perform":
		p.advance()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		// `perform E.op(…)` names the operation of effect E.
		if p.atSym(".") {
			p.advance()
			op, err := p.parseName()
			if err != nil {
				return nil, err
			}
			name += "." + op
		}
		e := &Expr{Kind: ExprPerform, Name: name}
		if p.atSym("(") {
			if e.Args, err = p.parseParenArgs(); err != nil {
				return nil, err
			}
		}
		e.Span = p.spanFrom(start)
		return e, nil
	case "resume":
		p.advance()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		value, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		// `resume k e with e1, …, en` re-installs a parameterised handler
		// with new parameter values.
		var params []*Expr
		if p.more() && p.atKeyword("with") {
			p.advance()
			for {
				param, err := p.parseExpr()
				if err != nil {
					return nil, err
				}
				params = append(params, param)
				if !p.more() || !p.atSym(",") {
					break
				}
				p.advance()
			}
		}
		return &Expr{Kind: ExprResume, Name: name, Value: value, Args: params, Span: p.spanFrom(start)}, nil
	case "revise", "revoke", "consume":
		// revoke(x), consume(x), revise(x, T): x is a variable; revise
		// attenuates the capability x to the capability type T.
		p.advance()
		if err := p.expectText("("); err != nil {
			return nil, err
		}
		vstart := p.pos
		name, err := p.parseName("variable")
		if err != nil {
			return nil, err
		}
		out := &Expr{Kind: ExprConsume, Args: []*Expr{{Kind: ExprIdent, Name: name, Span: p.spanFrom(vstart)}}}
		switch t.Text {
		case "revoke":
			out.Kind = ExprRevoke
		case "revise":
			out.Kind = ExprRevise
			if err := p.expectText(","); err != nil {
				return nil, err
			}
			if out.Type, err = p.parseType(); err != nil {
				return nil, err
			}
		}
		if err := p.expectText(")"); err != nil {
			return nil, err
		}
		out.Span = p.spanFrom(start)
		return out, nil
	case "borrow":
		p.advance()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expectKeyword("in"); err != nil {
			return nil, err
		}
		if !p.atSym("{") {
			return nil, p.fail(`"{"`)
		}
		body, err := p.parseBraceBlock()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprBorrow, Name: name, Body: body, Span: p.spanFrom(start)}, nil
	case "region":
		p.advance()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expectKeyword("where"); err != nil {
			return nil, err
		}
		body, err := p.parseRegionBody()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprRegion, Name: name, Body: body, Span: p.spanFrom(start)}, nil
	case "inl", "inr", "pure":
		p.advance()
		value, err := p.parseExprPrec(prefixOperandPrec)
		if err != nil {
			return nil, err
		}
		kind := ExprInl
		switch t.Text {
		case "inr":
			kind = ExprInr
		case "pure":
			kind = ExprPure
		}
		return &Expr{Kind: kind, Value: value, Span: p.spanFrom(start)}, nil
	case "assume":
		p.advance()
		f, err := p.parseFormula()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprAssume, Pred: f, Span: p.spanFrom(start)}, nil
	}
	return p.parseApp()
}

// parseRegionBody reads the scope of `region r where`: an expression on the
// same line, or an indented block (the lexer opens a layout block after
// `where`).
func (p *parser) parseRegionBody() (*Expr, error) {
	i := p.nextSignificant()
	if tokenAt(p.toks, i).Kind != TokIndent {
		return p.parseBody()
	}
	p.skipTo(i + 1)
	body, err := p.parseBlock(p.cur().Column)
	if err != nil {
		return nil, err
	}
	if j := p.nextSignificant(); tokenAt(p.toks, j).Kind == TokDedent {
		p.skipTo(j + 1)
	}
	return body, nil
}

// parseLet reads `let mult? x = e in e`. As a block statement (stmt) the
// `in` part may be absent, and `let x ← e` binds the result of an
// effectful computation.
func (p *parser) parseLet(stmt bool) (*Expr, error) {
	start := p.pos
	kw := p.advance().Text
	mult := Unrestricted
	switch kw {
	case "let0":
		mult = Erased
	case "let1":
		mult = Linear
	}
	if isMultText(p.cur().Text) && isNameToken(tokenAt(p.toks, p.pos+1)) {
		mult = multFromText(p.advance().Text)
	}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	if p.atSym("←") {
		if !stmt {
			return nil, p.fail(`"="`)
		}
		p.advance()
		value, err := p.parseBody()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprBind, Name: name, Mult: mult, Value: value, Span: p.spanFrom(start)}, nil
	}
	if !p.atSym("=") {
		if stmt {
			return nil, p.fail(`"="`, `"←"`)
		}
		return nil, p.fail(`"="`)
	}
	p.advance()
	value, err := p.parseBody()
	if err != nil {
		return nil, err
	}
	e := &Expr{Kind: ExprLet, Name: name, Mult: mult, Value: value}
	// `in` closes the let at any column: a block value may leave it under
	// the line that began the let.
	if i := p.nextSignificant(); tokenAt(p.toks, i).Kind == TokKeyword && tokenAt(p.toks, i).Text == "in" {
		p.skipTo(i + 1)
		if e.Body, err = p.parseBody(); err != nil {
			return nil, err
		}
	} else if !stmt {
		return nil, p.fail(`"in"`)
	}
	e.Span = p.spanFrom(start)
	return e, nil
}

// parseBody reads the expression after `=`, `=>`, `then`, `else`, `in`,
// `with` and `←`. When it starts on a new line, or with `let`, it is a
// layout block whose statements are aligned on its first token.
func (p *parser) parseBody() (*Expr, error) {
	i := p.nextSignificant()
	t := tokenAt(p.toks, i)
	newLine := t.Line > p.prevLine
	p.skipTo(i)
	if t.Kind == TokEOF || t.Kind == TokDedent || t.Kind == TokIndent ||
		newLine && t.Column < p.layout {
		return nil, p.fail("expression")
	}
	if newLine || t.Kind == TokKeyword && (t.Text == "let" || t.Text == "let0" || t.Text == "let1") {
		return p.parseBlock(t.Column)
	}
	return p.parseExpr()
}

// parseBlock reads statements aligned at column col, separated by line
// breaks or `;`.
func (p *parser) parseBlock(col int) (*Expr, error) {
	start := p.pos
	var stmts []*Expr
	err := p.withLayout(col, func() error {
		for {
			s, err := p.parseStmt()
			if err != nil {
				return err
			}
			stmts = append(stmts, s)
			i := p.nextSignificant()
			t := tokenAt(p.toks, i)
			if t.Kind == TokSymbol && t.Text == ";" && (t.Line == p.prevLine || t.Column >= col) {
				p.skipTo(i)
				p.advance()
				j := p.nextSignificant()
				u := tokenAt(p.toks, j)
				if !startsStatement(u) || u.Line > p.prevLine && u.Column != col {
					return nil
				}
				p.skipTo(j)
				continue
			}
			if !isSignificant(t.Kind) || t.Kind == TokEOF || t.Line == p.prevLine || t.Column != col {
				return nil
			}
			p.skipTo(i)
		}
	})
	if err != nil {
		return nil, err
	}
	if last := stmts[len(stmts)-1]; last.Kind == ExprBind || last.Kind == ExprLet && last.Body == nil {
		line, column := lineColumn(p.src, int(last.Span.Lo))
		return nil, newSpanError("a block must end with an expression", line, column,
			int(last.Span.Lo), int(last.Span.Hi), p.file, []string{"expression"})
	}
	if len(stmts) == 1 {
		return stmts[0], nil
	}
	return &Expr{Kind: ExprBlock, Args: stmts, Span: p.spanFrom(start)}, nil
}

func startsStatement(t *lexeme) bool {
	switch t.Kind {
	case TokEOF, TokDedent, TokIndent:
		return false
	case TokSymbol:
		switch t.Text {
		case ")", "]", "}", ";", ",", "|":
			return false
		}
	}
	return true
}

func (p *parser) parseStmt() (*Expr, error) {
	p.skipToExpr()
	if t := p.cur(); t.Kind == TokKeyword && (t.Text == "let" || t.Text == "let0" || t.Text == "let1") {
		return p.parseLet(true)
	}
	return p.parseExpr()
}

// parseBraceBlock reads `{ statements }`; inside the braces statements
// align on the first one, as in a layout block.
func (p *parser) parseBraceBlock() (*Expr, error) {
	start := p.pos
	p.advance() // {
	var body *Expr
	err := p.nested(func() error {
		p.skipToExpr()
		var err error
		if body, err = p.parseBlock(p.cur().Column); err != nil {
			return err
		}
		p.skipToExpr()
		return p.expectText("}")
	})
	if err != nil {
		return nil, err
	}
	if body.Kind == ExprBlock {
		body.Span = p.spanFrom(start)
	}
	return body, nil
}

// parseMatch reads `match e with` and its arms `| p => e`. Arms on their own
// lines align on the first arm's `|`; arms after `with` on the same line
// continue on any line right of the enclosing layout column. Inside an arm
// `|` is not an operator, so it always starts the next arm.
func (p *parser) parseMatch() (*Expr, error) {
	start := p.pos
	p.advance() // match
	// `|` cannot be an operator here: an arm after a missing `with` is
	// reported at the arm.
	savedArm := p.inArm
	p.inArm = true
	scrut, err := p.parseExpr()
	p.inArm = savedArm
	if err != nil {
		return nil, err
	}
	if !p.more() || !p.atKeyword("with") {
		return nil, p.fail(`"with"`)
	}
	p.advance()
	e := &Expr{Kind: ExprMatch, Scrut: scrut}
	i := p.nextSignificant()
	t := tokenAt(p.toks, i)
	if t.Kind != TokSymbol || t.Text != "|" || t.Line > p.prevLine && t.Column < p.layout {
		return nil, p.fail(`"|"`)
	}
	aligned := t.Line > p.prevLine
	armLayout := p.layout
	if aligned {
		armLayout = t.Column
	}
	p.skipTo(i)
	for {
		armStart := p.pos
		p.advance() // |
		var c MatchCase
		p.inArm = true
		err := p.withLayout(armLayout, func() error {
			var err error
			if c.Patterns, err = p.parsePatternList(); err != nil {
				return err
			}
			if !p.more() || !p.atSym("=>") {
				return p.fail(`"=>"`)
			}
			p.advance()
			c.Body, err = p.parseBody()
			return err
		})
		p.inArm = savedArm
		if err != nil {
			return nil, err
		}
		c.Span = p.spanFrom(armStart)
		e.Cases = append(e.Cases, c)
		i := p.nextSignificant()
		t := tokenAt(p.toks, i)
		if t.Kind != TokSymbol || t.Text != "|" {
			break
		}
		if t.Line > p.prevLine {
			if aligned && t.Column > armLayout {
				line, column := t.Line, t.Column
				return nil, newSpanError("match arm is not aligned with the first arm", line, column, t.lo, t.hi, p.file, nil)
			}
			if aligned && t.Column < armLayout || !aligned && p.layout > 0 && t.Column <= p.layout {
				break
			}
		}
		p.skipTo(i)
	}
	e.Span = p.spanFrom(start)
	return e, nil
}

func startsExprAtom(t *lexeme) bool {
	switch t.Kind {
	case TokIdent, TokQIdent, TokInt, TokFloat, TokString, TokChar:
		return true
	case TokSymbol:
		return t.Text == "(" || t.Text == "{"
	case TokKeyword:
		switch t.Text {
		case "true", "false", "refl", "Type", "Prop", "SProp":
			return true
		}
	}
	return false
}

func (p *parser) parseApp() (*Expr, error) {
	start := p.pos
	first, err := p.parseAtom()
	if err != nil {
		return nil, err
	}
	var args []*Expr
	for p.more() && (startsExprAtom(p.cur()) || p.atTypeArg()) {
		if p.atTypeArg() {
			at := p.pos
			p.advance() // @
			ty, err := p.parseTypeAtom()
			if err != nil {
				return nil, err
			}
			args = append(args, &Expr{Kind: ExprTypeArg, Type: ty, Span: p.spanFrom(at)})
			continue
		}
		arg, err := p.parseAtom()
		if err != nil {
			return nil, err
		}
		args = append(args, arg)
	}
	if len(args) == 0 {
		return first, nil
	}
	return &Expr{Kind: ExprApp, Fn: first, Args: args, Span: p.spanFrom(start)}, nil
}

// atTypeArg reports whether an explicit type argument `@T` starts here:
// `@` directly followed by a type atom (an attribute is `@[`).
func (p *parser) atTypeArg() bool {
	t := p.cur()
	if t.Kind != TokSymbol || t.Text != "@" {
		return false
	}
	next := tokenAt(p.toks, p.pos+1)
	return next.Line == t.Line && next.Column == t.Column+1 && startsTypeArg(next)
}

// parseParenArgs reads `( e, … )`.
func (p *parser) parseParenArgs() ([]*Expr, error) {
	p.advance() // (
	var args []*Expr
	err := p.nested(func() error {
		for {
			p.skipToExpr()
			if p.atSym(")") {
				break
			}
			e, err := p.parseExpr()
			if err != nil {
				return err
			}
			args = append(args, e)
			p.skipToExpr()
			if !p.atSym(",") {
				break
			}
			p.advance()
		}
		return p.expectText(")")
	})
	return args, err
}

// parseAtom reads an atom and the field accesses that follow it on its
// line: `p.x`, `p.1`, `S.mk`, `(f x).y`.
func (p *parser) parseAtom() (*Expr, error) {
	p.skipToExpr()
	start := p.pos
	e, err := p.parseAtomCore()
	if err != nil {
		return nil, err
	}
	for p.atSym(".") && p.cur().Line == p.prevLine {
		p.advance()
		var name string
		switch t := p.cur(); {
		case t.Kind == TokInt:
			name = p.advance().Text // positional field: p.1
		case isNameToken(t):
			name = p.advance().Text
		default:
			return nil, p.fail("field name", "INT")
		}
		e = &Expr{Kind: ExprField, Value: e, Name: name, Span: p.spanFrom(start)}
	}
	return e, nil
}

func (p *parser) parseAtomCore() (*Expr, error) {
	start := p.pos
	t := p.cur()
	switch {
	case isNameToken(t):
		p.advance()
		return &Expr{Kind: ExprIdent, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokInt:
		p.advance()
		return &Expr{Kind: ExprLit, Lit: LitInt, Text: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokFloat:
		p.advance()
		return &Expr{Kind: ExprLit, Lit: LitFloat, Text: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokString:
		p.advance()
		return &Expr{Kind: ExprLit, Lit: LitString, Text: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokChar:
		p.advance()
		return &Expr{Kind: ExprLit, Lit: LitChar, Text: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokKeyword && (t.Text == "true" || t.Text == "false"):
		p.advance()
		return &Expr{Kind: ExprLit, Lit: LitBool, Text: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokKeyword && t.Text == "refl":
		p.advance()
		return &Expr{Kind: ExprRefl, Span: p.spanFrom(start)}, nil
	case t.Kind == TokKeyword && (t.Text == "Type" || t.Text == "Prop" || t.Text == "SProp"):
		sort, err := p.parseTypeAtom()
		if err != nil {
			return nil, err
		}
		return &Expr{Kind: ExprType, Type: sort, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && t.Text == "{":
		if i := p.pos + 1; isNameToken(tokenAt(p.toks, i)) && tokenAt(p.toks, i+1).Text == ":=" {
			return p.parseRecord()
		}
		return p.parseBraceBlock()
	case t.Kind == TokSymbol && t.Text == "(":
		p.advance()
		var e *Expr
		err := p.nested(func() error {
			p.skipToExpr()
			if p.atSym(")") {
				p.advance()
				e = &Expr{Kind: ExprLit, Lit: LitInt, Name: "()", Text: "()", Span: p.spanFrom(start)}
				return nil
			}
			first, err := p.parseBody()
			if err != nil {
				return err
			}
			p.skipToExpr()
			if !p.atSym(",") {
				e = first
				return p.expectText(")")
			}
			args := []*Expr{first}
			for p.atSym(",") {
				p.advance()
				next, err := p.parseExpr()
				if err != nil {
					return err
				}
				args = append(args, next)
				p.skipToExpr()
			}
			if err := p.expectText(")"); err != nil {
				return err
			}
			e = &Expr{Kind: ExprTuple, Args: args, Span: p.spanFrom(start)}
			return nil
		})
		return e, err
	}
	return nil, p.fail("expression")
}

func startsPatternAtom(t *lexeme) bool {
	switch t.Kind {
	case TokIdent, TokQIdent, TokInt, TokFloat, TokString, TokChar:
		return true
	case TokSymbol:
		return t.Text == "(" || t.Text == "_" || t.Text == "-"
	case TokKeyword:
		return t.Text == "inl" || t.Text == "inr" || t.Text == "true" || t.Text == "false"
	}
	return false
}

// parsePatternList reads the patterns before `=>`.
func (p *parser) parsePatternList() ([]Pattern, error) {
	var pats []Pattern
	p.skipTrivia()
	for {
		pat, err := p.parsePattern()
		if err != nil {
			return nil, err
		}
		pats = append(pats, pat)
		if !p.more() || !startsPatternAtom(p.cur()) {
			return pats, nil
		}
	}
}

// parseArgPatterns reads the argument patterns of a handler clause before
// `=>`: one atomic pattern per argument, so `op write h s` binds h and s
// (a constructor pattern needs parentheses there).
func (p *parser) parseArgPatterns() ([]Pattern, error) {
	var pats []Pattern
	p.skipTrivia()
	for {
		pat, err := p.parsePatternArg()
		if err != nil {
			return nil, err
		}
		pats = append(pats, pat)
		if !p.more() || !startsPatternAtom(p.cur()) {
			return pats, nil
		}
	}
}

// parsePatternArg parses a constructor argument: an atomic pattern, so
// `Rect w h` is Rect applied to w and h (not to `w h`); nested
// constructor applications need parentheses.
func (p *parser) parsePatternArg() (Pattern, error) {
	if t := p.cur(); isNameToken(t) {
		start := p.pos
		p.advance()
		return Pattern{Kind: PatternIdent, Name: t.Text, Span: p.spanFrom(start)}, nil
	}
	return p.parsePattern()
}

func (p *parser) parsePattern() (Pattern, error) {
	start := p.pos
	t := p.cur()
	if t.Kind == TokSymbol && t.Text == "_" {
		p.advance()
		return Pattern{Kind: PatternWildcard, Name: "_", Span: p.spanFrom(start)}, nil
	}
	if t.Kind == TokSymbol && t.Text == "-" && tokenAt(p.toks, p.pos+1).Kind == TokInt {
		p.advance()
		n := p.advance()
		return Pattern{Kind: PatternLiteral, Lit: LitInt, Name: "-" + n.Text, Span: p.spanFrom(start)}, nil
	}
	if t.Kind == TokSymbol && t.Text == "(" {
		p.advance()
		var pat Pattern
		err := p.nested(func() error {
			p.skipToExpr()
			if p.atSym(")") {
				p.advance()
				pat = Pattern{Kind: PatternLiteral, Lit: LitInt, Name: "()", Span: p.spanFrom(start)}
				return nil
			}
			first, err := p.parsePattern()
			if err != nil {
				return err
			}
			p.skipToExpr()
			if !p.atSym(",") {
				pat = first
				return p.expectText(")")
			}
			pats := []Pattern{first}
			for p.atSym(",") {
				p.advance()
				p.skipToExpr()
				next, err := p.parsePattern()
				if err != nil {
					return err
				}
				pats = append(pats, next)
				p.skipToExpr()
			}
			if err := p.expectText(")"); err != nil {
				return err
			}
			pat = Pattern{Kind: PatternTuple, Args: pats, Span: p.spanFrom(start)}
			return nil
		})
		return pat, err
	}
	if t.Kind == TokKeyword && (t.Text == "inl" || t.Text == "inr") {
		kind := PatternInl
		if t.Text == "inr" {
			kind = PatternInr
		}
		p.advance()
		if !p.more() {
			return Pattern{}, p.fail("pattern")
		}
		inner, err := p.parsePatternArg()
		if err != nil {
			return Pattern{}, err
		}
		return Pattern{Kind: kind, Name: t.Text, Args: []Pattern{inner}, Span: p.spanFrom(start)}, nil
	}
	if lit, ok := literalKind(t); ok {
		p.advance()
		return Pattern{Kind: PatternLiteral, Lit: lit, Name: t.Text, Span: p.spanFrom(start)}, nil
	}
	if !isNameToken(t) {
		return Pattern{}, p.fail("pattern")
	}
	p.advance()
	pat := Pattern{Kind: PatternIdent, Name: t.Text, Span: p.spanFrom(start)}
	for p.more() && startsPatternAtom(p.cur()) {
		arg, err := p.parsePatternArg()
		if err != nil {
			return Pattern{}, err
		}
		pat.Args = append(pat.Args, arg)
	}
	if len(pat.Args) > 0 {
		pat.Kind = PatternCtor
		pat.Span = p.spanFrom(start)
	}
	return pat, nil
}

func literalKind(t *lexeme) (LitKind, bool) {
	switch t.Kind {
	case TokInt:
		return LitInt, true
	case TokFloat:
		return LitFloat, true
	case TokString:
		return LitString, true
	case TokChar:
		return LitChar, true
	case TokKeyword:
		if t.Text == "true" || t.Text == "false" {
			return LitBool, true
		}
	}
	return 0, false
}

// parseRecord reads a record construction `{ x := e, y := e }`.
func (p *parser) parseRecord() (*Expr, error) {
	start := p.pos
	p.advance() // {
	e := &Expr{Kind: ExprRecord}
	err := p.nested(func() error {
		for {
			p.skipToExpr()
			fieldStart := p.pos
			name, err := p.parseName("field name")
			if err != nil {
				return err
			}
			if err := p.expectText(":="); err != nil {
				return err
			}
			value, err := p.parseBody()
			if err != nil {
				return err
			}
			e.Inits = append(e.Inits, FieldInit{Name: name, Value: value, Span: p.spanFrom(fieldStart)})
			p.skipToExpr()
			if !p.atSym(",") {
				return p.expectText("}")
			}
			p.advance()
		}
	})
	if err != nil {
		return nil, err
	}
	e.Span = p.spanFrom(start)
	return e, nil
}
