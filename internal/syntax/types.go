package syntax

import (
	"strconv"
)

func isMultText(s string) bool { return s == "0" || s == "1" || s == "ω" }

func multFromText(s string) Mult {
	switch s {
	case "0":
		return Erased
	case "1":
		return Linear
	default:
		return Unrestricted
	}
}

var lookaheadEOF = lexeme{Kind: TokEOF}

func tokenAt(toks []lexeme, i int) *lexeme {
	if i >= 0 && i < len(toks) {
		return &toks[i]
	}
	return &lookaheadEOF
}

// isBinderStart recognizes (x : T), {x : T} and [x : T] binder prefixes;
// a parenthesized or implicit binder may lead with a multiplicity.
func isBinderStart(toks []lexeme, i int) bool {
	t := tokenAt(toks, i)
	switch t.Text {
	case "(", "{":
		if t.Text == "{" && isRefinementBrace(toks, i) {
			return false
		}
		j := i + 1
		if isMultText(tokenAt(toks, j).Text) {
			j++
		}
		return isNameToken(tokenAt(toks, j)) && tokenAt(toks, j+1).Text == ":"
	case "[":
		return isNameToken(tokenAt(toks, i+1)) && tokenAt(toks, i+2).Text == ":"
	}
	return false
}

// isAnonInstanceStart recognizes an anonymous instance binder `[C T…]`: a
// class constraint whose instance the body uses only through resolution.
func isAnonInstanceStart(toks []lexeme, i int) bool {
	if tokenAt(toks, i).Text != "[" || !isNameToken(tokenAt(toks, i+1)) {
		return false
	}
	next := tokenAt(toks, i+2).Text
	return next != ":" && next != ","
}

// startsDeclBinder reports whether a declaration's binder starts at i:
// a named binder or an anonymous instance binder.
func startsDeclBinder(toks []lexeme, i int) bool {
	return isBinderStart(toks, i) || isAnonInstanceStart(toks, i)
}

// atBinder reports whether a binder of a telescope follows — on the
// current line or on a continuation line right of the layout column
// (§1.1), so a signature may put each binder on its own line — and if so
// moves to it.
func (p *parser) atBinder() bool {
	return startsDeclBinder(p.toks, p.nextSignificant()) && p.more()
}

// isRefinementBrace reports whether a brace opens {x : T | formula}.
func isRefinementBrace(toks []lexeme, i int) bool {
	depth := 0
	for j := i + 1; j < len(toks); j++ {
		text := toks[j].Text
		switch text {
		case "(", "[", "{", "<":
			depth++
		case ")", "]", "}", ">":
			if depth == 0 {
				return false
			}
			depth--
		case "|":
			if depth == 0 {
				return true
			}
		}
		if toks[j].Kind == TokNewline || toks[j].Kind == TokDedent {
			return false
		}
	}
	return false
}

// parseBinders reads a telescope: named binders and anonymous instance
// binders, each on the current line or a continuation line.
func (p *parser) parseBinders() ([]Binder, error) {
	var out []Binder
	for p.atBinder() {
		if isAnonInstanceStart(p.toks, p.pos) {
			b, err := p.parseAnonInstance()
			if err != nil {
				return out, err
			}
			out = append(out, b)
			continue
		}
		group, err := p.parseBinderGroup(p.cur().Text)
		if err != nil {
			return out, err
		}
		out = append(out, group...)
	}
	return out, nil
}

// parseAnonInstance reads `[C T…]`, an instance binder without a name.
func (p *parser) parseAnonInstance() (Binder, error) {
	start := p.pos
	p.advance() // [
	var ty *TypeExpr
	err := p.nested(func() error {
		var err error
		ty, err = p.parseType()
		return err
	})
	if err != nil {
		return Binder{}, err
	}
	if err := p.expectText("]"); err != nil {
		return Binder{}, err
	}
	return Binder{Kind: BinderInstance, Mult: Unrestricted, Type: ty, Span: p.spanFrom(start)}, nil
}

// parseBinderGroup parses one parenthesized, implicit, or instance binder
// group, which may contain several comma-separated names. Line breaks
// inside the brackets are insignificant (§1.1).
func (p *parser) parseBinderGroup(open string) ([]Binder, error) {
	start := p.pos
	p.advance()
	kind := BinderExplicit
	closer := ")"
	switch open {
	case "{":
		kind, closer = BinderImplicit, "}"
	case "[":
		kind, closer = BinderInstance, "]"
	}
	var out []Binder
	err := p.nested(func() error {
		for {
			p.skipToExpr()
			mult, given := Unrestricted, false
			if kind != BinderInstance && isMultText(p.cur().Text) {
				mult, given = multFromText(p.advance().Text), true
			}
			name, err := p.parseName()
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
			out = append(out, Binder{Kind: kind, Mult: mult, MultGiven: given, Name: name, Type: ty, Span: p.spanFrom(start)})
			p.skipToExpr()
			if !p.atSym(",") {
				return nil
			}
			p.advance()
		}
	})
	if err != nil {
		return nil, err
	}
	return out, p.expectText(closer)
}

var typeAtomKeywords = map[string]bool{
	"Type": true, "Prop": true, "SProp": true, "cap": true, "sess": true,
	"lens": true, "Stream": true, "Array": true, "effect": true,
	"true": true, "false": true, "min": true, "max": true,
}

func startsTypeAtom(t *lexeme) bool {
	switch t.Kind {
	case TokIdent, TokQIdent, TokInt, TokString, TokChar:
		return true
	case TokKeyword:
		return typeAtomKeywords[t.Text]
	}
	return false
}

// startsTypeArg reports whether t begins a type argument: an atom or a
// parenthesized type or term.
func startsTypeArg(t *lexeme) bool {
	return startsTypeAtom(t) || t.Kind == TokSymbol && t.Text == "("
}

func (p *parser) parseTypeArg() (*TypeExpr, error) { return p.parseTypeAtom() }

// startsMultType reports whether a multiplicity prefixes the type at the
// current position (`1 Vect n a`, `ω Int`). Only a whole binder or arrow
// domain type takes one; in argument position `0` and `1` are terms.
func (p *parser) startsMultType() bool {
	t := p.cur()
	if !(t.Kind == TokInt && (t.Text == "0" || t.Text == "1") || t.Kind == TokIdent && t.Text == "ω") {
		return false
	}
	next := tokenAt(p.toks, p.pos+1)
	return next.Line == t.Line && (startsTypeArg(next) || next.Kind == TokSymbol && next.Text == "{")
}

func (p *parser) parseType() (*TypeExpr, error) { return p.parseTypePrec(0) }

func (p *parser) parseTypePrec(min int) (*TypeExpr, error) {
	p.skipTrivia()
	if p.startsMultType() {
		start := p.pos
		mult := multFromText(p.advance().Text)
		inner, err := p.parseTypePrimary()
		if err != nil {
			return nil, err
		}
		lhs := &TypeExpr{Kind: TypeMult, Mult: mult, Result: inner, Span: p.spanFrom(start)}
		return p.parseTypeInfix(start, lhs, min)
	}
	if p.atSym("∀") {
		return p.parseForall()
	}
	if isBinderStart(p.toks, p.pos) {
		start := p.pos
		bs, err := p.parseBinders()
		if err != nil {
			return nil, err
		}
		p.skipTrivia()
		if p.atSym("->") || p.atSym("→") || p.atSym("=>") {
			arrow := arrowName(p.advance().Text)
			res, err := p.parseTypePrec(2)
			if err != nil {
				return nil, err
			}
			return &TypeExpr{Kind: TypeArrow, Name: arrow, Binders: bs, Result: res, Span: p.spanFrom(start)}, nil
		}
		if p.atSym("**") {
			p.advance()
			res, err := p.parseTypePrec(3)
			if err != nil {
				return nil, err
			}
			return &TypeExpr{Kind: TypeSigma, Binders: bs, Result: res, Span: p.spanFrom(start)}, nil
		}
		return nil, p.fail("->", "=>", "**")
	}
	start := p.pos
	lhs, err := p.parseTypePrimary()
	if err != nil {
		return nil, err
	}
	return p.parseTypeInfix(start, lhs, min)
}

// parseForall reads `∀ a (b : K) …. T`: the names are implicit, erased
// binders (of type Type unless annotated) whose scope extends as far
// right as possible.
func (p *parser) parseForall() (*TypeExpr, error) {
	start := p.pos
	p.advance() // ∀
	var bs []Binder
	for {
		p.skipTrivia()
		at := p.pos
		switch {
		case p.atSym("("):
			p.advance()
			name, err := p.parseName()
			if err != nil {
				return nil, err
			}
			if err := p.expectText(":"); err != nil {
				return nil, err
			}
			ty, err := p.parseType()
			if err != nil {
				return nil, err
			}
			if err := p.expectText(")"); err != nil {
				return nil, err
			}
			bs = append(bs, Binder{Kind: BinderImplicit, Mult: Erased, MultGiven: true, Name: name, Type: ty, Span: p.spanFrom(at)})
			continue
		case isNameToken(p.cur()):
			name := p.advance().Text
			span := p.spanFrom(at)
			bs = append(bs, Binder{Kind: BinderImplicit, Mult: Erased, MultGiven: true, Name: name, Type: &TypeExpr{Kind: TypeUniverse, Span: span}, Span: span})
			continue
		}
		break
	}
	if len(bs) == 0 {
		return nil, p.fail("type variable")
	}
	if err := p.expectText("."); err != nil {
		return nil, err
	}
	res, err := p.parseType()
	if err != nil {
		return nil, err
	}
	return &TypeExpr{Kind: TypeForall, Binders: bs, Result: res, Span: p.spanFrom(start)}, nil
}

// parseTypeInfix continues the type lhs (begun at token start) with the
// binary forms of binding power at least min. `+` is a sum of types or an
// addition of index terms; `-`, `*`, `/` and `%` combine index terms.
func (p *parser) parseTypeInfix(start int, lhs *TypeExpr, min int) (*TypeExpr, error) {
	for {
		p.skipTrivia()
		switch {
		case p.atSym("+") && min <= 1:
			p.advance()
			rhs, err := p.parseTypePrec(2)
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeSum, Left: lhs, Right: rhs, Span: p.spanFrom(start)}
		case p.atSym("-") && min <= 1:
			p.advance()
			rhs, err := p.parseTypePrec(2)
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeOp, Name: "-", Left: lhs, Right: rhs, Span: p.spanFrom(start)}
		case (p.atSym("*") || p.atSym("/") || p.atSym("%")) && min <= 6:
			op := p.advance().Text
			rhs, err := p.parseTypePrec(7)
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeOp, Name: op, Left: lhs, Right: rhs, Span: p.spanFrom(start)}
		case (p.atSym("->") || p.atSym("→") || p.atSym("=>")) && min <= 2:
			arrow := arrowName(p.advance().Text)
			rhs, err := p.parseTypePrec(2)
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeArrow, Name: arrow, Left: lhs, Result: rhs, Span: p.spanFrom(start)}
		case p.atSym("**") && min <= 3:
			p.advance()
			rhs, err := p.parseTypePrec(3)
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeSigma, Left: lhs, Result: rhs, Span: p.spanFrom(start)}
		case p.atSym("!") && min <= 4:
			p.advance()
			row, err := p.parseRow()
			if err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeComputation, Left: lhs, Row: row, Span: p.spanFrom(start)}
		case p.atSym("[") && min <= 5 && !isBinderStart(p.toks, p.pos):
			p.advance()
			grade, err := p.parseGrade()
			if err != nil {
				return nil, err
			}
			if err := p.expectText("]"); err != nil {
				return nil, err
			}
			lhs = &TypeExpr{Kind: TypeGraded, Left: lhs, Grade: grade, Span: p.spanFrom(start)}
		default:
			return lhs, nil
		}
	}
}

func (p *parser) parseTypePrimary() (*TypeExpr, error) {
	start := p.pos
	base, err := p.parseTypeAtom()
	if err != nil {
		return nil, err
	}
	if base.Kind != TypeName {
		return base, nil
	}
	// Inside brackets (where the lexer emits no line breaks) an argument
	// on a later line continues the application when it is right of the
	// head's column — the offside rule — so `{ get : Nat⏎ put : … }`
	// still separates its fields. Comments may sit between arguments.
	var args []TypeExpr
	head := p.toks[start]
	for {
		j := p.pos
		for j < len(p.toks) && isTrivia(p.toks[j].Kind) {
			j++
		}
		next := tokenAt(p.toks, j)
		last := tokenAt(p.toks, p.pos-1)
		if !startsTypeArg(next) || p.pos > 0 && next.Line != last.Line && next.Column <= head.Column {
			break
		}
		p.skipTo(j)
		arg, err := p.parseTypeAtom()
		if err != nil {
			return nil, err
		}
		args = append(args, *arg)
	}
	if len(args) == 0 {
		return base, nil
	}
	base.Args = append(base.Args, args...)
	base.Span = p.spanFrom(start)
	return base, nil
}

func (p *parser) parseTypeAtom() (*TypeExpr, error) {
	start := p.pos
	t := p.cur()
	switch {
	case t.Kind == TokSymbol && t.Text == "(":
		p.advance()
		if p.atSym(")") {
			p.advance()
			return &TypeExpr{Kind: TypeName, Name: "()", Span: p.spanFrom(start)}, nil
		}
		first, err := p.parseType()
		if err != nil {
			return nil, err
		}
		if err := p.expectText(")"); err != nil {
			return nil, err
		}
		return &TypeExpr{Kind: TypeParen, Result: first, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && t.Text == "{":
		p.advance()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expectText(":"); err != nil {
			return nil, err
		}
		ty, err := p.parseType()
		if err != nil {
			return nil, err
		}
		if err := p.expectText("|"); err != nil {
			return nil, err
		}
		var pred *Formula
		err = p.nested(func() error {
			var err error
			pred, err = p.parseFormula()
			return err
		})
		if err != nil {
			return nil, err
		}
		if err := p.expectText("}"); err != nil {
			return nil, err
		}
		return &TypeExpr{Kind: TypeRefine, Name: name, Left: ty, Pred: pred, Span: p.spanFrom(start)}, nil
	case t.Kind == TokInt:
		p.advance()
		return &TypeExpr{Kind: TypeLit, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Text == "Type":
		p.advance()
		u := 0
		if p.cur().Kind == TokInt {
			v, err := strconv.Atoi(p.advance().Text)
			if err != nil {
				return nil, p.fail("universe level")
			}
			u = v
		}
		return &TypeExpr{Kind: TypeUniverse, Universe: u, Span: p.spanFrom(start)}, nil
	case t.Text == "Prop":
		p.advance()
		return &TypeExpr{Kind: TypeProp, Span: p.spanFrom(start)}, nil
	case t.Text == "SProp":
		p.advance()
		return &TypeExpr{Kind: TypeSProp, Span: p.spanFrom(start)}, nil
	case t.Text == "cap":
		return p.parseCapType()
	case t.Text == "sess":
		p.advance()
		name, err := p.parseName("protocol role")
		if err != nil {
			return nil, err
		}
		return &TypeExpr{Kind: TypeSess, Name: name, Span: p.spanFrom(start)}, nil
	case t.Text == "lens":
		p.advance()
		left, err := p.parseTypePrimary()
		if err != nil {
			return nil, err
		}
		right, err := p.parseTypePrimary()
		if err != nil {
			return nil, err
		}
		return &TypeExpr{Kind: TypeLens, Left: left, Right: right, Span: p.spanFrom(start)}, nil
	case t.Text == "Stream" || t.Text == "Array":
		if tokenAt(p.toks, p.pos+1).Text == "<" {
			return p.parseBuiltinApp(start)
		}
		p.advance()
		return &TypeExpr{Kind: TypeName, Name: t.Text, Span: p.spanFrom(start)}, nil
	case isNameToken(p.cur()):
		name := p.advance().Text
		return &TypeExpr{Kind: TypeName, Name: name, Span: p.spanFrom(start)}, nil
	}
	return nil, p.fail("type")
}

func (p *parser) parseBuiltinApp(start int) (*TypeExpr, error) {
	name := p.advance().Text
	args, err := p.parseAngleArgs()
	if err != nil {
		return nil, err
	}
	return &TypeExpr{Kind: TypeApp, Name: name, Args: args, Span: p.spanFrom(start)}, nil
}

// parseAngleArgs parses `<a, b, …>`: types, or integer and string
// literals (as names).
func (p *parser) parseAngleArgs() ([]TypeExpr, error) {
	if err := p.expectText("<"); err != nil {
		return nil, err
	}
	var args []TypeExpr
	for {
		p.skipTrivia()
		if p.atSym(">") {
			break
		}
		if p.cur().Kind == TokInt || p.cur().Kind == TokString {
			tok := p.advance()
			args = append(args, TypeExpr{Kind: TypeName, Name: tok.Text, Span: tok.span(p.file)})
		} else {
			arg, err := p.parseType()
			if err != nil {
				return nil, err
			}
			args = append(args, *arg)
		}
		if p.atSym(",") {
			p.advance()
			continue
		}
		break
	}
	return args, p.expectText(">")
}

func (p *parser) parseRow() (*Row, error) {
	start := p.pos
	if p.atSym("∅") {
		p.advance()
		return &Row{Kind: RowEmpty, Span: p.spanFrom(start)}, nil
	}
	if p.atSym("{") {
		p.advance()
		row := &Row{Kind: RowSet, Span: p.spanFrom(start)}
		for {
			p.skipTrivia()
			if p.atSym("}") {
				break
			}
			if p.atSym("|") {
				p.advance()
				row.Tail, _ = p.parseName("IDENT")
				break
			}
			if !isNameToken(p.cur()) && p.cur().Kind != TokKeyword {
				return nil, p.fail("effect label")
			}
			labelStart := p.pos
			label := Label{Name: p.advance().Text, Span: p.spanFrom(labelStart)}
			if p.atSym("<") {
				if err := p.parseLabelArgs(&label); err != nil {
					return nil, err
				}
			}
			row.Items = append(row.Items, label)
			if p.atSym(",") {
				p.advance()
			}
		}
		row.Span = p.spanFrom(start)
		return row, p.expectText("}")
	}
	if isNameToken(p.cur()) {
		name := p.advance().Text
		return &Row{Kind: RowVar, Name: name, Span: p.spanFrom(start)}, nil
	}
	return nil, p.fail("{", "row variable", "∅")
}

func (p *parser) parseLabelArgs(label *Label) error {
	if err := p.expectText("<"); err != nil {
		return err
	}
	for {
		p.skipTrivia()
		if p.atSym(">") {
			break
		}
		arg, err := p.parseType()
		if err != nil {
			return err
		}
		label.Args = append(label.Args, *arg)
		if p.atSym(",") {
			p.advance()
			continue
		}
		break
	}
	return p.expectText(">")
}

func (p *parser) parseGrade() (*GradeExpr, error) { return p.parseGradePrec(0) }

func (p *parser) parseGradePrec(min int) (*GradeExpr, error) {
	start := p.pos
	lhs, err := p.parseGradeAtom()
	if err != nil {
		return nil, err
	}
	for {
		p.skipTrivia()
		op, prec := "", 0
		switch p.cur().Text {
		case "+":
			op, prec = "+", 1
		case "-":
			op, prec = "-", 1
		case "*":
			op, prec = "*", 2
		}
		if op == "" || prec < min {
			return lhs, nil
		}
		p.advance()
		rhs, err := p.parseGradePrec(prec + 1)
		if err != nil {
			return nil, err
		}
		kind := GradeAdd
		switch op {
		case "*":
			kind = GradeMul
		case "-":
			kind = GradeSub
		}
		lhs = &GradeExpr{Kind: kind, Args: []GradeExpr{*lhs, *rhs}, Span: p.spanFrom(start)}
	}
}

func (p *parser) parseGradeAtom() (*GradeExpr, error) {
	start := p.pos
	t := p.cur()
	switch {
	case t.Kind == TokInt:
		v, err := strconv.ParseUint(t.Text, 0, 64)
		if err != nil {
			return nil, p.fail("grade literal")
		}
		p.advance()
		return &GradeExpr{Kind: GradeInt, Value: v, Span: p.spanFrom(start)}, nil
	case t.Text == "ω":
		p.advance()
		return &GradeExpr{Kind: GradeInf, Span: p.spanFrom(start)}, nil
	case t.Text == "⌈":
		p.advance()
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if err := p.expectText("⌉"); err != nil {
			return nil, err
		}
		return &GradeExpr{Kind: GradeCeil, Term: e, Span: p.spanFrom(start)}, nil
	case t.Text == "(":
		p.advance()
		g, err := p.parseGrade()
		if err != nil {
			return nil, err
		}
		return g, p.expectText(")")
	case (t.Text == "min" || t.Text == "max") && tokenAt(p.toks, p.pos+1).Text == "(":
		kind := GradeMin
		if t.Text == "max" {
			kind = GradeMax
		}
		p.advance()
		p.advance()
		first, err := p.parseGrade()
		if err != nil {
			return nil, err
		}
		if err := p.expectText(","); err != nil {
			return nil, err
		}
		second, err := p.parseGrade()
		if err != nil {
			return nil, err
		}
		if err := p.expectText(")"); err != nil {
			return nil, err
		}
		return &GradeExpr{Kind: kind, Args: []GradeExpr{*first, *second}, Span: p.spanFrom(start)}, nil
	case isNameToken(p.cur()):
		p.advance()
		return &GradeExpr{Kind: GradeVar, Name: t.Text, Span: p.spanFrom(start)}, nil
	}
	return nil, p.fail("grade")
}

func (p *parser) parseContract() (Contract, error) {
	start := p.pos
	kindName := p.advance().Text
	c := Contract{Kind: contractKind(kindName), Span: p.spanFrom(start)}
	// A contract ends with its line.
	saved := p.layout
	p.layout = lineLayout
	defer func() { p.layout = saved }()
	switch c.Kind {
	case ContractRequires, ContractEnsures:
		pred, err := p.parseFormula()
		if err != nil {
			return c, err
		}
		c.Pred = pred
	case ContractDecreases, ContractTerminationBy:
		e, err := p.parseExpr()
		if err != nil {
			return c, err
		}
		c.Term = e
	case ContractDecreasingBy:
		// `decreasing_by omega`, `decreasing_by { simp; omega }` or
		// `decreasing_by by { … }`.
		if p.atKeyword("by") {
			p.advance()
		}
		var tactics []Tactic
		var err error
		if p.atSym("{") {
			tactics, err = p.parseProofTactics()
		} else {
			tactics, err = p.parseTacticLine()
		}
		if err != nil {
			return c, err
		}
		c.Tactics = tactics
	case ContractAllocation, ContractStack:
		if err := p.expectText("≤"); err != nil {
			return c, err
		}
		g, err := p.parseGrade()
		if err != nil {
			return c, err
		}
		c.Grade = g
	case ContractFlow:
		if err := p.expectText("{"); err != nil {
			return c, err
		}
		c.Text = p.rawText("}")
		if err := p.expectText("}"); err != nil {
			return c, err
		}
	case ContractConstantTime:
		if err := p.expectText("("); err != nil {
			return c, err
		}
		err := p.nested(func() error {
			e, err := p.parseExpr()
			c.Term = e
			p.skipToExpr()
			return err
		})
		if err != nil {
			return c, err
		}
		if err := p.expectText(")"); err != nil {
			return c, err
		}
	case ContractProofBudget, ContractSolver:
		if p.cur().Kind == TokInt || isNameToken(p.cur()) || p.cur().Kind == TokKeyword {
			c.Text = p.advance().Text
		} else {
			return c, p.fail("argument")
		}
	case ContractNoRace, ContractNoSyscall, ContractNoAlloc:
		// flag contracts carry no operands
	}
	c.Span = p.spanFrom(start)
	return c, nil
}

func contractKind(name string) ContractKind {
	for k := ContractKind(0); k < contractKinds; k++ {
		if k.String() == name {
			return k
		}
	}
	return ContractRequires
}

func (p *parser) parseProof() (*Proof, error) {
	start := p.pos
	if p.atKeyword("by") {
		p.advance()
		tactics, err := p.parseProofTactics()
		if err != nil {
			return nil, err
		}
		return &Proof{Kind: ProofTactic, Tactics: tactics, Span: p.spanFrom(start)}, nil
	}
	e, err := p.parseExpr()
	if err != nil {
		return nil, err
	}
	return &Proof{Kind: ProofTerm, Term: e, Span: p.spanFrom(start)}, nil
}

func (p *parser) parseProofTactics() ([]Tactic, error) {
	if err := p.expectText("{"); err != nil {
		return nil, err
	}
	var tactics []Tactic
	for {
		p.skipSeparators()
		if p.atSym("}") || p.at(TokDedent, "") || p.at(TokEOF, "") {
			break
		}
		t, err := p.parseTactic(false)
		if err != nil {
			return nil, err
		}
		tactics = append(tactics, t)
	}
	return tactics, p.expectText("}")
}

// parseTacticLine reads tactics without braces, separated by `;`, up to
// the end of a line-limited context (a contract).
func (p *parser) parseTacticLine() ([]Tactic, error) {
	var tactics []Tactic
	for {
		t, err := p.parseTactic(true)
		if err != nil {
			return nil, err
		}
		tactics = append(tactics, t)
		if !p.more() || !p.atSym(";") {
			return tactics, nil
		}
		p.advance()
	}
}

// parseTactic reads one tactic and its arguments; on a line, the
// arguments end with it.
func (p *parser) parseTactic(line bool) (Tactic, error) {
	start := p.pos
	name, err := p.parseName()
	if err != nil {
		return Tactic{}, err
	}
	t := Tactic{Name: name}
	for {
		if line {
			if !p.more() {
				break
			}
		} else {
			p.skipTrivia()
		}
		if p.atSym("(") {
			p.advance()
			e, err := p.parseExpr()
			if err != nil {
				return Tactic{}, err
			}
			t.Terms = append(t.Terms, *e)
			if err := p.expectText(")"); err != nil {
				return Tactic{}, err
			}
			continue
		}
		if !isNameToken(p.cur()) && p.cur().Kind != TokInt && p.cur().Kind != TokString {
			break
		}
		t.Args = append(t.Args, p.advance().Text)
	}
	t.Span = p.spanFrom(start)
	return t, nil
}
