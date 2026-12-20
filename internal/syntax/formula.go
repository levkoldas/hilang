package syntax

import (
	"strings"

	"hilang/internal/ir"
)

// FormulaKind enumerates the forms of the refinement logic (§1.3 formula):
// integer and Float arithmetic over terms, comparisons, the propositional
// connectives, measure/function application, and quantifiers over finite
// or bounded domains.
type FormulaKind uint8

const (
	FormulaVar    FormulaKind = iota // Name
	FormulaInt                       // Name is the literal text (decimal, 0x, 0b)
	FormulaBool                      // Name is "true" or "false"
	FormulaApp                       // Name applied to Args: a measure or function
	FormulaUnary                     // Op is "-" or "¬"; Args[0]
	FormulaBinary                    // Op is an arithmetic, comparison or connective operator; Args[0], Args[1]
	FormulaQuant                     // Op is "∀" or "∃"; Vars range over Domain or BoundOp Bound; Args[0] is the body
	FormulaString                    // Name is the literal's text (escapes decoded)
	FormulaChar                      // Name is the character (escapes decoded)
	FormulaFloat                     // Name is the literal text of a Float
)

func (k FormulaKind) String() string {
	return [...]string{"var", "int", "bool", "app", "unary", "binary", "quant", "string", "char", "float"}[k]
}

// Formula is a parsed refinement predicate or a term inside one. Connective
// spellings are canonical: `&&` is "∧", `||` is "∨", `!` is "¬", `=>` is
// "⇒". A quantifier ranges either over a type (`∀ x : Fin n, p`), or over
// the values satisfying a binder predicate (`∀ i < n, p` is ∀ i, i < n ⇒ p;
// BoundOp is one of < ≤ > ≥ ∈).
type Formula struct {
	Kind    FormulaKind
	Op      string
	Name    string
	Vars    []string
	Domain  *TypeExpr
	BoundOp string
	Bound   *Formula
	Args    []*Formula
	Span    ir.Span
}

// Formula operator precedences, loosest first. Comparisons do not chain.
const (
	formImplies = 1 + iota
	formOr
	formAnd
	formNot
	formCompare
	formAdd
	formMul
	formNeg
	formApp
	formAtom
)

var formulaInfix = map[string]int{
	"⇒": formImplies, "=>": formImplies,
	"∨": formOr, "||": formOr,
	"∧": formAnd, "&&": formAnd,
	"=": formCompare, "≠": formCompare, "<": formCompare, "≤": formCompare,
	">": formCompare, "≥": formCompare, "≡": formCompare, "∈": formCompare, "∉": formCompare,
	"+": formAdd, "-": formAdd, "+%": formAdd, "-%": formAdd,
	"*": formMul, "/": formMul, "%": formMul, "*%": formMul,
}

var canonicalConnective = map[string]string{"=>": "⇒", "||": "∨", "&&": "∧", "!": "¬"}

func canonicalOp(op string) string {
	if c, ok := canonicalConnective[op]; ok {
		return c
	}
	return op
}

// IsComparison reports whether op is a comparison operator of the logic.
func IsComparison(op string) bool { return formulaInfix[op] == formCompare }

// IsConnective reports whether op is a propositional connective.
func IsConnective(op string) bool { return op == "⇒" || op == "∨" || op == "∧" || op == "¬" }

func (f *Formula) prec() int {
	switch f.Kind {
	case FormulaQuant:
		return 0
	case FormulaBinary:
		return formulaInfix[f.Op]
	case FormulaUnary:
		if f.Op == "¬" {
			return formNot
		}
		return formNeg
	case FormulaApp:
		return formApp
	}
	return formAtom
}

// String renders f canonically with the fewest parentheses that reparse to
// the same tree.
func (f *Formula) String() string {
	var b strings.Builder
	f.write(&b, 0)
	return b.String()
}

func (f *Formula) write(b *strings.Builder, min int) {
	if f == nil {
		return
	}
	paren := f.prec() < min
	if paren {
		b.WriteByte('(')
	}
	switch f.Kind {
	case FormulaVar, FormulaInt, FormulaFloat, FormulaBool:
		b.WriteString(f.Name)
	case FormulaString:
		b.WriteString(quoteString(f.Name))
	case FormulaChar:
		b.WriteString(quoteChar(f.Name))
	case FormulaApp:
		b.WriteString(f.Name)
		b.WriteByte('(')
		for i, a := range f.Args {
			if i > 0 {
				b.WriteString(", ")
			}
			a.write(b, 0)
		}
		b.WriteByte(')')
	case FormulaUnary:
		b.WriteString(f.Op)
		if f.Op == "¬" {
			b.WriteByte(' ')
			f.Args[0].write(b, formNot)
		} else {
			f.Args[0].write(b, formNeg)
		}
	case FormulaBinary:
		p := formulaInfix[f.Op]
		left, right := p, p+1
		switch {
		case p == formImplies: // right-associative
			left, right = p+1, p
		case p == formCompare: // non-associative
			left = p + 1
		}
		f.Args[0].write(b, left)
		b.WriteString(" " + f.Op + " ")
		f.Args[1].write(b, right)
	case FormulaQuant:
		b.WriteString(f.Op + " " + strings.Join(f.Vars, " "))
		switch {
		case f.Domain != nil:
			b.WriteString(" : " + formatType(f.Domain))
		case f.Bound != nil:
			b.WriteString(" " + f.BoundOp + " ")
			f.Bound.write(b, formAdd)
		}
		b.WriteString(", ")
		f.Args[0].write(b, 0)
	}
	if paren {
		b.WriteByte(')')
	}
}

// parseFormula parses a formula at the current position. It stops before
// the first token that cannot continue the formula; in a line-limited
// context (p.layout == lineLayout) it also stops at the end of the line.
func (p *parser) parseFormula() (*Formula, error) {
	p.skipToExpr()
	return p.formulaPrec(formImplies)
}

func (p *parser) formulaPrec(min int) (*Formula, error) {
	start := p.pos
	lhs, err := p.formulaPrefix()
	if err != nil {
		return nil, err
	}
	for {
		if !p.more() {
			return lhs, nil
		}
		t := p.cur()
		prec, ok := formulaInfix[t.Text]
		if !ok || t.Kind != TokSymbol || prec < min {
			return lhs, nil
		}
		p.advance()
		next := prec + 1
		if prec == formImplies {
			next = prec
		}
		rhs, err := p.formulaPrec(next)
		if err != nil {
			return nil, err
		}
		lhs = &Formula{Kind: FormulaBinary, Op: canonicalOp(t.Text), Args: []*Formula{lhs, rhs}, Span: p.spanFrom(start)}
		if prec == formCompare && p.more() && formulaInfix[p.cur().Text] == formCompare && p.cur().Kind == TokSymbol {
			return nil, p.fail("∧", "∨", "⇒")
		}
	}
}

func (p *parser) formulaPrefix() (*Formula, error) {
	p.skipToExpr()
	start := p.pos
	t := p.cur()
	switch {
	case t.Kind == TokSymbol && (t.Text == "¬" || t.Text == "!"):
		p.advance()
		inner, err := p.formulaPrec(formNot)
		if err != nil {
			return nil, err
		}
		return &Formula{Kind: FormulaUnary, Op: "¬", Args: []*Formula{inner}, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && t.Text == "-":
		p.advance()
		inner, err := p.formulaPrec(formNeg)
		if err != nil {
			return nil, err
		}
		return &Formula{Kind: FormulaUnary, Op: "-", Args: []*Formula{inner}, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && (t.Text == "∀" || t.Text == "∃"):
		return p.formulaQuant()
	}
	return p.formulaApp()
}

func (p *parser) formulaQuant() (*Formula, error) {
	start := p.pos
	q := &Formula{Kind: FormulaQuant, Op: p.advance().Text}
	for p.more() && isNameToken(p.cur()) {
		q.Vars = append(q.Vars, p.advance().Text)
	}
	if len(q.Vars) == 0 {
		return nil, p.fail("IDENT")
	}
	if !p.more() {
		return nil, p.fail(":", ",", "<", "≤", ">", "≥", "∈")
	}
	switch t := p.cur(); t.Text {
	case ":":
		p.advance()
		ty, err := p.parseType()
		if err != nil {
			return nil, err
		}
		q.Domain = ty
	case "<", "≤", ">", "≥", "∈":
		p.advance()
		bound, err := p.formulaPrec(formAdd)
		if err != nil {
			return nil, err
		}
		q.BoundOp, q.Bound = t.Text, bound
	case ",":
	default:
		return nil, p.fail(":", ",", "<", "≤", ">", "≥", "∈")
	}
	if !p.more() || !p.atSym(",") {
		return nil, p.fail(",")
	}
	p.advance()
	body, err := p.formulaPrec(formImplies)
	if err != nil {
		return nil, err
	}
	q.Args = []*Formula{body}
	q.Span = p.spanFrom(start)
	return q, nil
}

func startsFormulaAtom(t *lexeme) bool {
	switch t.Kind {
	case TokIdent, TokQIdent, TokInt, TokString, TokChar:
		return true
	case TokKeyword:
		return t.Text == "true" || t.Text == "false"
	case TokSymbol:
		return t.Text == "("
	}
	return false
}

// formulaApp parses an atom applied to atoms: `len(xs)`, `size t 1`.
func (p *parser) formulaApp() (*Formula, error) {
	start := p.pos
	head, err := p.formulaAtom()
	if err != nil {
		return nil, err
	}
	if head.Kind != FormulaVar {
		return head, nil
	}
	var args []*Formula
	applied := false
	for p.more() && startsFormulaAtom(p.cur()) {
		applied = true
		if p.atSym("(") && p.cur().lo == p.toks[p.pos-1].hi {
			// `f(a, b)`: an argument list directly after the name.
			list, err := p.formulaArgList()
			if err != nil {
				return nil, err
			}
			args = append(args, list...)
			continue
		}
		a, err := p.formulaAtom()
		if err != nil {
			return nil, err
		}
		args = append(args, a)
	}
	if !applied {
		return head, nil
	}
	return &Formula{Kind: FormulaApp, Name: head.Name, Args: args, Span: p.spanFrom(start)}, nil
}

func (p *parser) formulaArgList() ([]*Formula, error) {
	p.advance() // (
	var args []*Formula
	err := p.nested(func() error {
		for {
			p.skipToExpr()
			if p.atSym(")") && len(args) == 0 {
				break
			}
			a, err := p.formulaPrec(formImplies)
			if err != nil {
				return err
			}
			args = append(args, a)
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

func (p *parser) formulaAtom() (*Formula, error) {
	p.skipToExpr()
	start := p.pos
	t := p.cur()
	switch {
	case isNameToken(t):
		p.advance()
		return &Formula{Kind: FormulaVar, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokInt:
		p.advance()
		return &Formula{Kind: FormulaInt, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokFloat:
		p.advance()
		return &Formula{Kind: FormulaFloat, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokKeyword && (t.Text == "true" || t.Text == "false"):
		p.advance()
		return &Formula{Kind: FormulaBool, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokString:
		p.advance()
		return &Formula{Kind: FormulaString, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokChar:
		p.advance()
		return &Formula{Kind: FormulaChar, Name: t.Text, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && t.Text == "(":
		p.advance()
		var inner *Formula
		err := p.nested(func() error {
			var err error
			if inner, err = p.formulaPrec(formImplies); err != nil {
				return err
			}
			p.skipToExpr()
			return p.expectText(")")
		})
		return inner, err
	}
	return nil, p.fail("formula")
}
