package core

import (
	"fmt"
	"math"

	"hilang/internal/syntax"
)

// Source formulas (refinements, requires/ensures, theorem statements,
// assume) arrive as the parser's syntax.Formula trees and are lowered here
// to the refinement logic of the kernel: propositional combinations of
// comparisons between polynomials over integer atoms (variables and
// applications of measures and functions), and quantifiers. Every node
// keeps the span of the source it comes from, so diagnostics point at the
// offending part.
//
// Terms have one of two sorts, Int and Float (floats.go). A Float term is
// a Float literal, a variable of type Float, an application of a function
// whose result is a Float, or + - * / and negation of Float terms; a
// comparison of Floats is IEEE-754's (floatCompare). An operator or a
// comparison never mixes the sorts, as in programs, and % is not defined
// on Float.
//
// A quantifier binds integers over a range whose ends are any terms
// (choices.md C8): `∀ i < n, p` and `∀ i ≤ n, p` range over the naturals
// below or up to n, `∀ i > n, p` and `∀ i ≥ n, p` over the naturals above
// n (the binder predicate guards the body), `∀ x : Fin n, p` over
// [0, n − 1], `∀ x : Nat, p` over the naturals, and `∀ x : Int, p` and an
// unannotated `∀ x, p` over the 64-bit integers; ∃ alike. Membership and
// any other domain are rejected at the quantifier.

// formulaScope resolves the names of a source formula. canon maps a name
// to the variable or declaration it denotes (an alias-qualified or opened
// name to its declaration); float reports whether a variable is a Float,
// or a function applied to all its arguments returns one.
type formulaScope struct {
	canon func(string) string
	float func(string) bool
}

// termSort is the sort of a term of the logic.
type termSort uint8

const (
	sortInt termSort = iota
	sortFloat
)

// lowerFormula lowers a source formula to the kernel's logic.
func lowerFormula(f *syntax.Formula, sc formulaScope) (*Formula, error) {
	return lowerAt(f, sc, 0)
}

// lowerAt lowers f below depth quantifiers.
func lowerAt(f *syntax.Formula, sc formulaScope, depth int) (*Formula, error) {
	if f == nil {
		return nil, fmt.Errorf("core: missing formula")
	}
	switch f.Kind {
	case syntax.FormulaBool:
		if f.Name == "true" {
			return &Formula{Kind: FormTrue, Span: f.Span}, nil
		}
		return &Formula{Kind: FormFalse, Span: f.Span}, nil
	case syntax.FormulaUnary:
		if f.Op != "¬" {
			break
		}
		inner, err := lowerAt(f.Args[0], sc, depth)
		if err != nil {
			return nil, err
		}
		out := negateFormula(inner)
		out.Span = f.Span
		return out, nil
	case syntax.FormulaBinary:
		switch f.Op {
		case "∧", "∨", "⇒":
			a, err := lowerAt(f.Args[0], sc, depth)
			if err != nil {
				return nil, err
			}
			b, err := lowerAt(f.Args[1], sc, depth)
			if err != nil {
				return nil, err
			}
			switch f.Op {
			case "∧":
				return &Formula{Kind: FormAnd, Args: []*Formula{a, b}, Span: f.Span}, nil
			case "∨":
				return &Formula{Kind: FormOr, Args: []*Formula{a, b}, Span: f.Span}, nil
			}
			return &Formula{Kind: FormOr, Args: []*Formula{negateFormula(a), b}, Span: f.Span}, nil
		case "∈", "∉":
			return nil, formulaError(f, "membership %s is outside the refinement logic (linear integer arithmetic over atoms)", f.Op)
		}
		if comp, ok := comparisonOf(f.Op); ok {
			l, r, s, err := lowerOperands(f, sc)
			if err != nil {
				return nil, err
			}
			if s == sortFloat {
				out := floatCompare(l, comp, r)
				out.Span = f.Span
				return out, nil
			}
			// Text keeps the source spelling of the comparison: diagnostics
			// show it, and a law's rewrite rule is read from it (laws.go).
			return &Formula{Kind: FormAtom, Comp: comp, Left: l, Right: r, Text: f.String(), Span: f.Span}, nil
		}
	case syntax.FormulaQuant:
		return lowerQuantifier(f, sc, depth)
	}
	return nil, formulaError(f, "%s is a term, not a proposition", f)
}

// lowerOperands lowers the operands of a binary operator, which must have
// one sort.
func lowerOperands(f *syntax.Formula, sc formulaScope) (a, b *LinExpr, s termSort, err error) {
	a, sa, err := lowerValue(f.Args[0], sc)
	if err != nil {
		return nil, nil, 0, err
	}
	b, sb, err := lowerValue(f.Args[1], sc)
	if err != nil {
		return nil, nil, 0, err
	}
	if sa != sb {
		return nil, nil, 0, formulaError(f, "%s mixes Float and Int; convert with float_of_int or int_of_float", f.Op)
	}
	return a, b, sa, nil
}

// lowerTerm lowers an integer term to a polynomial.
func lowerTerm(f *syntax.Formula, sc formulaScope) (*LinExpr, error) {
	l, s, err := lowerValue(f, sc)
	if err != nil {
		return nil, err
	}
	if s == sortFloat {
		return nil, formulaError(f, "%s is a Float, not an integer term", f)
	}
	return l, nil
}

// lowerValue lowers a term to its value in the logic and its sort.
func lowerValue(f *syntax.Formula, sc formulaScope) (*LinExpr, termSort, error) {
	switch f.Kind {
	case syntax.FormulaVar:
		return linAtom(sc.canon(f.Name)), sortOfName(sc, f.Name), nil
	case syntax.FormulaInt:
		n, err := parseNum(f.Name)
		if err != nil {
			return nil, 0, formulaError(f, "%v", err)
		}
		return linConstant(n), sortInt, nil
	case syntax.FormulaFloat:
		bits, err := floatLiteral(f.Name)
		if err != nil {
			return nil, 0, formulaError(f, "%v", err)
		}
		return linConstant(bits), sortFloat, nil
	case syntax.FormulaString:
		return linAtom(stringAtom(f.Name)), sortInt, nil
	case syntax.FormulaChar:
		r, err := charLiteral(f.Name)
		if err != nil {
			return nil, 0, formulaError(f, "%v", err)
		}
		return linConstant(int64(r)), sortInt, nil // a Char is its code point
	case syntax.FormulaApp:
		args := make([]*LinExpr, len(f.Args))
		for i, a := range f.Args {
			l, _, err := lowerValue(a, sc)
			if err != nil {
				return nil, 0, err
			}
			args[i] = l
		}
		// array_len's atom is len (vcgen, evalDefinition: logicalBuiltin).
		return linAtom(appKey(logicalBuiltin(sc.canon(f.Name)), args)), sortOfName(sc, f.Name), nil
	case syntax.FormulaUnary:
		if f.Op != "-" {
			break
		}
		l, s, err := lowerValue(f.Args[0], sc)
		if err != nil {
			return nil, 0, err
		}
		if s == sortFloat {
			return floatApp(floatNeg, l), sortFloat, nil
		}
		if err := negateLin(l); err != nil {
			return nil, 0, formulaError(f, "%v", err)
		}
		return l, sortInt, nil
	case syntax.FormulaBinary:
		switch f.Op {
		case "+", "-", "*", "/", "%":
			a, b, s, err := lowerOperands(f, sc)
			if err != nil {
				return nil, 0, err
			}
			if s == sortFloat {
				head, ok := map[string]string{"+": "$fadd", "-": "$fsub", "*": "$fmul", "/": "$fdiv"}[f.Op]
				if !ok {
					return nil, 0, formulaError(f, "operator %s is not defined on Float", f.Op)
				}
				return floatApp(head, a, b), sortFloat, nil
			}
			switch f.Op {
			case "*":
				p, err := mulLin(a, b)
				if err != nil {
					return nil, 0, formulaError(f, "%v", err)
				}
				return p, sortInt, nil
			case "/", "%":
				// Truncating division: its quotient and remainder are atoms
				// the logic bounds (theories.go divValue, divFacts).
				v, err := divValue(a, b, f.Op == "%")
				if err != nil {
					return nil, 0, formulaError(f, "%v", err)
				}
				return v, sortInt, nil
			}
			sign := int64(1)
			if f.Op == "-" {
				sign = -1
			}
			if err := addLinChecked(a, b, sign); err != nil {
				return nil, 0, formulaError(f, "%v", err)
			}
			return a, sortInt, nil
		case "+%", "-%", "*%":
			return nil, 0, formulaError(f, "the operator %s is outside the refinement logic, which has + - * / %% over the integers", f.Op)
		}
	case syntax.FormulaBool:
		// A Bool value in a term is 1 (true) or 0 (false), as Bool results
		// are in the verification conditions.
		if f.Name == "true" {
			return linConstant(1), sortInt, nil
		}
		return linConstant(0), sortInt, nil
	}
	return nil, 0, formulaError(f, "%s is a proposition, not a term", f)
}

func sortOfName(sc formulaScope, name string) termSort {
	if sc.float != nil && sc.float(name) {
		return sortFloat
	}
	return sortInt
}

// lowerQuantifier lowers a quantifier over one or more variables to
// nested quantifiers, the first variable outermost.
func lowerQuantifier(f *syntax.Formula, sc formulaScope, depth int) (*Formula, error) {
	lo, hi, guard, err := quantifierRange(f, sc)
	if err != nil {
		return nil, err
	}
	names := make(map[string]string, len(f.Vars))
	for i, v := range f.Vars {
		names[v] = boundName(depth + i)
	}
	inner := formulaScope{
		canon: func(n string) string {
			if b, ok := names[n]; ok {
				return b
			}
			return sc.canon(n)
		},
		float: func(n string) bool {
			if _, ok := names[n]; ok {
				return false // a quantified variable is an integer
			}
			return sc.float != nil && sc.float(n)
		},
	}
	out, err := lowerAt(f.Args[0], inner, depth+len(f.Vars))
	if err != nil {
		return nil, err
	}
	kind := FormForall
	if f.Op == "∃" {
		kind = FormExists
	}
	for i := len(f.Vars) - 1; i >= 0; i-- {
		x := boundName(depth + i)
		body := out
		if guard != nil {
			g := guard(linAtom(x))
			if kind == FormForall {
				body = disj(negateFormula(g), body)
			} else {
				body = conj(g, body)
			}
		}
		out = &Formula{Kind: kind, Var: x, Left: cloneLin(lo), Right: cloneLin(hi), Args: []*Formula{body}, Span: f.Span}
	}
	return out, nil
}

// quantifierRange is the range [lo, hi] (nil: unbounded) a quantifier's
// variables take, and the binder predicate that guards its body, if any.
func quantifierRange(f *syntax.Formula, sc formulaScope) (lo, hi *LinExpr, guard func(*LinExpr) *Formula, err error) {
	canon := sc.canon
	outside := func(why string) error {
		return formulaError(f, "%s is outside the refinement logic: %s; a quantifier ranges over a bound (∀ i < n, …), Fin n, Nat or Int", f, why)
	}
	if d := f.Domain; d != nil {
		switch {
		case d.Kind == syntax.TypeName && d.Name == "Fin" && len(d.Args) == 1:
			n, err := indexTerm(&d.Args[0], canon)
			if err != nil {
				return nil, nil, nil, formulaError(f, "the size of Fin: %v", err)
			}
			if err := addLinChecked(n, linConstant(1), -1); err != nil {
				return nil, nil, nil, formulaError(f, "%v", err)
			}
			return linConstant(0), n, nil, nil
		case d.Kind == syntax.TypeName && d.Name == "Nat" && len(d.Args) == 0:
			return linConstant(0), nil, nil, nil
		case d.Kind == syntax.TypeName && d.Name == "Int" && len(d.Args) == 0:
			return linConstant(math.MinInt64), linConstant(math.MaxInt64), nil, nil
		}
		return nil, nil, nil, outside("its domain is not Fin n, Nat or Int")
	}
	if f.Bound == nil {
		return linConstant(math.MinInt64), linConstant(math.MaxInt64), nil, nil
	}
	if f.BoundOp == "∈" {
		return nil, nil, nil, outside("membership is not in the logic")
	}
	b, err := lowerTerm(f.Bound, sc)
	if err != nil {
		return nil, nil, nil, err
	}
	switch f.BoundOp {
	case "<":
		if err := addLinChecked(b, linConstant(1), -1); err != nil {
			return nil, nil, nil, formulaError(f, "%v", err)
		}
		return linConstant(0), b, nil, nil
	case "≤":
		return linConstant(0), b, nil, nil
	case ">", "≥":
		comp := CompGt
		if f.BoundOp == "≥" {
			comp = CompGe
		}
		return linConstant(0), nil, func(x *LinExpr) *Formula { return atomF(x, comp, cloneLin(b)) }, nil
	}
	return nil, nil, nil, outside("its binder predicate " + f.BoundOp + " is not a comparison")
}

// indexTerm lowers an index term of a type (the n of Fin n).
func indexTerm(t *syntax.TypeExpr, canon func(string) string) (*LinExpr, error) {
	switch t.Kind {
	case syntax.TypeLit:
		n, err := parseNum(t.Name)
		if err != nil {
			return nil, err
		}
		return linConstant(n), nil
	case syntax.TypeName:
		if len(t.Args) == 0 {
			return linAtom(canon(t.Name)), nil
		}
	case syntax.TypeParen:
		if t.Result != nil {
			return indexTerm(t.Result, canon)
		}
	case syntax.TypeSum, syntax.TypeOp:
		if t.Left == nil || t.Right == nil {
			break
		}
		a, err := indexTerm(t.Left, canon)
		if err != nil {
			return nil, err
		}
		b, err := indexTerm(t.Right, canon)
		if err != nil {
			return nil, err
		}
		switch {
		case t.Kind == syntax.TypeSum || t.Name == "+":
			return a, addLinChecked(a, b, 1)
		case t.Name == "-":
			return a, addLinChecked(a, b, -1)
		case t.Name == "*":
			return mulLin(a, b)
		}
	}
	return nil, fmt.Errorf("a %s type is not an integer term of the logic", t.Kind)
}

func formulaError(f *syntax.Formula, format string, args ...any) error {
	return typeError(f.Span, format, args...)
}
