package core

import (
	"fmt"

	"hilang/internal/syntax"
)

// Source formulas (refinements, requires/ensures, theorem statements,
// assume) arrive as the parser's syntax.Formula trees and are lowered here
// to the refinement logic of the kernel: propositional combinations of
// comparisons between polynomials over integer atoms (variables and
// applications of measures and functions). Every node keeps the span of
// the source it comes from, so diagnostics point at the offending part.
//
// Quantifiers range over a finite set of naturals given by a literal
// bound — `∀ i < 4, p`, `∃ i ≤ 3, p`, `∀ i : Fin 4, p` — and are decided by
// instantiating them over that set (a conjunction for ∀, a disjunction for
// ∃). Any other quantifier (an unbounded or symbolic bound, membership, a
// domain that is not Fin of a literal) is outside the decidable fragment
// and is rejected with a diagnostic at the quantifier.

// maxQuantifierInstances bounds the instances of one quantified formula.
const maxQuantifierInstances = 64

// lowerFormula lowers a source formula to the kernel's logic.
// canon resolves the name a function or measure application applies (an
// alias-qualified or opened name to its declaration).
func lowerFormula(f *syntax.Formula, canon func(string) string) (*Formula, error) {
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
		inner, err := lowerFormula(f.Args[0], canon)
		if err != nil {
			return nil, err
		}
		out := negateFormula(inner)
		out.Span = f.Span
		return out, nil
	case syntax.FormulaBinary:
		switch f.Op {
		case "∧", "∨", "⇒":
			a, err := lowerFormula(f.Args[0], canon)
			if err != nil {
				return nil, err
			}
			b, err := lowerFormula(f.Args[1], canon)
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
			l, err := lowerTerm(f.Args[0], canon)
			if err != nil {
				return nil, err
			}
			r, err := lowerTerm(f.Args[1], canon)
			if err != nil {
				return nil, err
			}
			// Text keeps the source spelling of the comparison: diagnostics
			// show it, and a law's rewrite rule is read from it (laws.go).
			return &Formula{Kind: FormAtom, Comp: comp, Left: l, Right: r, Text: f.String(), Span: f.Span}, nil
		}
	case syntax.FormulaQuant:
		return lowerQuantifier(f, canon)
	}
	return nil, formulaError(f, "%s is a term, not a proposition", f)
}

// lowerTerm lowers an arithmetic term to a polynomial.
func lowerTerm(f *syntax.Formula, canon func(string) string) (*LinExpr, error) {
	switch f.Kind {
	case syntax.FormulaVar:
		return linAtom(canon(f.Name)), nil
	case syntax.FormulaInt:
		n, err := parseNum(f.Name)
		if err != nil {
			return nil, formulaError(f, "%v", err)
		}
		return linConstant(n), nil
	case syntax.FormulaApp:
		args := make([]*LinExpr, len(f.Args))
		for i, a := range f.Args {
			l, err := lowerTerm(a, canon)
			if err != nil {
				return nil, err
			}
			args[i] = l
		}
		return linAtom(appKey(canon(f.Name), args)), nil
	case syntax.FormulaUnary:
		if f.Op != "-" {
			break
		}
		l, err := lowerTerm(f.Args[0], canon)
		if err != nil {
			return nil, err
		}
		if err := negateLin(l); err != nil {
			return nil, formulaError(f, "%v", err)
		}
		return l, nil
	case syntax.FormulaBinary:
		switch f.Op {
		case "+", "-", "*":
			a, err := lowerTerm(f.Args[0], canon)
			if err != nil {
				return nil, err
			}
			b, err := lowerTerm(f.Args[1], canon)
			if err != nil {
				return nil, err
			}
			if f.Op == "*" {
				p, err := mulLin(a, b)
				if err != nil {
					return nil, formulaError(f, "%v", err)
				}
				return p, nil
			}
			sign := int64(1)
			if f.Op == "-" {
				sign = -1
			}
			if err := addLinChecked(a, b, sign); err != nil {
				return nil, formulaError(f, "%v", err)
			}
			return a, nil
		case "/", "%", "+%", "-%", "*%":
			return nil, formulaError(f, "the operator %s is outside the refinement logic, which has + - * over the integers", f.Op)
		}
	case syntax.FormulaBool:
		// A Bool value in a term is 1 (true) or 0 (false), as Bool results
		// are in the verification conditions.
		if f.Name == "true" {
			return linConstant(1), nil
		}
		return linConstant(0), nil
	}
	return nil, formulaError(f, "%s is a proposition, not an integer term", f)
}

// lowerQuantifier instantiates a quantifier over its finite domain.
func lowerQuantifier(f *syntax.Formula, canon func(string) string) (*Formula, error) {
	lo, hi, err := quantifierRange(f, canon)
	if err != nil {
		return nil, err
	}
	n := int64(1)
	for range f.Vars {
		if hi < lo {
			n = 0
			break
		}
		if n *= hi - lo + 1; n > maxQuantifierInstances {
			return nil, formulaError(f, "%s ranges over more than %d values: quantified formulas are decided by instantiating them over a finite domain of at most %d values",
				f, maxQuantifierInstances, maxQuantifierInstances)
		}
	}
	body, err := lowerFormula(f.Args[0], canon)
	if err != nil {
		return nil, err
	}
	instances := []*Formula{body}
	for _, v := range f.Vars {
		var next []*Formula
		for _, inst := range instances {
			for c := lo; c <= hi; c++ {
				g, err := substFormula(inst, map[string]*LinExpr{v: linConstant(c)})
				if err != nil {
					return nil, formulaError(f, "%v", err)
				}
				next = append(next, g)
			}
		}
		instances = next
	}
	var out *Formula
	if f.Op == "∀" {
		out = conj(instances...)
	} else {
		out = disj(instances...)
	}
	out.Span = f.Span
	return out, nil
}

// quantifierRange is the range [lo, hi] of naturals a quantifier's
// variables take: below or up to a literal bound, or Fin of a literal.
func quantifierRange(f *syntax.Formula, canon func(string) string) (lo, hi int64, err error) {
	outside := func(why string) error {
		return formulaError(f, "%s is outside the decidable fragment: %s; a quantifier must range over the naturals below a literal bound (∀ i < 8, …), up to one (∀ i ≤ 7, …) or over Fin of a literal", f, why)
	}
	if f.Domain != nil {
		d := f.Domain
		if d.Kind == syntax.TypeName && d.Name == "Fin" && len(d.Args) == 1 && d.Args[0].Kind == syntax.TypeLit {
			n, err := parseNum(d.Args[0].Name)
			if err != nil {
				return 0, 0, formulaError(f, "%v", err)
			}
			return 0, n - 1, nil
		}
		return 0, 0, outside("its domain is not Fin of a literal")
	}
	if f.Bound == nil {
		return 0, 0, outside("it has no bound")
	}
	b, err := lowerTerm(f.Bound, canon)
	if err != nil {
		return 0, 0, err
	}
	if !isConstLin(b) {
		return 0, 0, outside("its bound " + f.Bound.String() + " is not a literal")
	}
	switch f.BoundOp {
	case "<":
		return 0, b.Const - 1, nil
	case "≤":
		return 0, b.Const, nil
	}
	return 0, 0, outside("the bound " + f.BoundOp + " " + f.Bound.String() + " does not bound it from above")
}

func formulaError(f *syntax.Formula, format string, args ...any) error {
	return typeError(f.Span, format, args...)
}
