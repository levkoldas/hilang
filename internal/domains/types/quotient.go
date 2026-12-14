package types

import (
	"fmt"
	"slices"

	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/presburger"
)

// linear is an affine form over the variables of a problem.
type linear struct {
	coef []int64
	c    int64
}

func (a linear) add(b linear, k int64) linear {
	out := linear{coef: slices.Clone(a.coef), c: a.c + k*b.c}
	for i := range b.coef {
		out.coef[i] += k * b.coef[i]
	}
	return out
}

// affine reads node i of g as an affine form over vars (the graph's
// parameters mapped to problem variables).
func affine(g *dfg.Graph, i int, vars []int, n int) (linear, bool) {
	node := g.Nodes[i]
	switch node.Kind {
	case dfg.Const:
		return linear{coef: make([]int64, n), c: node.Value}, true
	case dfg.Param:
		k := slices.Index(g.Params, i)
		if k < 0 {
			return linear{}, false
		}
		l := linear{coef: make([]int64, n)}
		l.coef[vars[k]] = 1
		return l, true
	case dfg.Prim:
		if len(node.Args) != 2 {
			return linear{}, false
		}
		a, oka := affine(g, node.Args[0], vars, n)
		b, okb := affine(g, node.Args[1], vars, n)
		if !oka || !okb {
			return linear{}, false
		}
		switch node.Op {
		case "+":
			return a.add(b, 1), true
		case "-":
			return a.add(b, -1), true
		case "*":
			if slices.Max(a.coef) == 0 && slices.Min(a.coef) == 0 {
				return linear{coef: make([]int64, n)}.add(b, a.c), true
			}
			if slices.Max(b.coef) == 0 && slices.Min(b.coef) == 0 {
				return linear{coef: make([]int64, n)}.add(a, b.c), true
			}
		}
	}
	return linear{}, false
}

// conditions reads a Boolean node as a conjunction of linear constraints
// (comparisons joined by &&).
func conditions(g *dfg.Graph, i int, vars []int, n int) ([]presburger.Constraint, bool) {
	node := g.Nodes[i]
	if node.Kind != dfg.Prim || len(node.Args) != 2 {
		return nil, false
	}
	switch node.Op {
	case "&&", "∧":
		a, oka := conditions(g, node.Args[0], vars, n)
		b, okb := conditions(g, node.Args[1], vars, n)
		return append(a, b...), oka && okb
	}
	l, okl := affine(g, node.Args[0], vars, n)
	r, okr := affine(g, node.Args[1], vars, n)
	if !okl || !okr {
		return nil, false
	}
	d := l.add(r, -1) // l − r
	c := presburger.Constraint{Coef: d.coef, Const: d.c}
	neg := presburger.Constraint{Coef: make([]int64, n), Const: -d.c}
	for k := range d.coef {
		neg.Coef[k] = -d.coef[k]
	}
	switch node.Op {
	case "=", "==":
		c.Eq = true
		return []presburger.Constraint{c}, true
	case "≥", ">=":
		return []presburger.Constraint{c}, true
	case ">":
		c.Const--
		return []presburger.Constraint{c}, true
	case "≤", "<=":
		return []presburger.Constraint{neg}, true
	case "<":
		neg.Const--
		return []presburger.Constraint{neg}, true
	}
	return nil, false
}

// valid decides hyps ⇒ l = r over ℤ with the Omega test: both hyps ∧
// l − r ≥ 1 and hyps ∧ r − l ≥ 1 must be unsatisfiable.
func validEq(hyps []presburger.Constraint, d linear, n int) (bool, error) {
	for _, sign := range []int64{1, -1} {
		c := presburger.Constraint{Coef: make([]int64, n), Const: sign*d.c - 1}
		for k := range d.coef {
			c.Coef[k] = sign * d.coef[k]
		}
		p := presburger.Problem{Vars: n, Cons: append(slices.Clone(hyps), c)}
		sat, err := p.Satisfiable()
		if err != nil {
			return false, err
		}
		if sat {
			return false, nil
		}
	}
	return true, nil
}

// CheckQuotients validates every quotient (cubical-check): a function f
// marked `@[quotient(rel)]` is a function on the quotient of its Int
// parameters by the relation rel, which takes two tuples of them. The
// check decides with the Omega test, over all integers, that rel is
// reflexive and symmetric on the linear fragment and that f respects it —
// rel(x̄, ȳ) implies f(x̄) = f(ȳ), the path f maps between equal points of
// the quotient. Every proof is a refutation the decision procedure
// produces; none survives into the program. A relation or function
// outside linear arithmetic, or a violated property, is rejected at f.
func CheckQuotients(v *domains.View) (map[string]any, error) {
	out := map[string]any{}
	for _, d := range v.Attributed("quotient") {
		relName := attrArg(d, "quotient")
		rd := v.Decl(relName)
		fail := func(format string, args ...any) error {
			return domains.Diagnostic(DiagCode, d.Span, "%s: %s", d.Name, fmt.Sprintf(format, args...))
		}
		if rd == nil {
			return nil, fail("@[quotient(%s)] names no relation", relName)
		}
		fg, err := dfg.Build(v.Data, d)
		if err != nil {
			return nil, fail("%v", err)
		}
		rg, err := dfg.Build(v.Data, rd)
		if err != nil {
			return nil, fail("%v", err)
		}
		k := len(fg.Params)
		if len(rg.Params) != 2*k {
			return nil, fail("the relation %s takes %d values, two tuples of %d", relName, len(rg.Params), k)
		}
		n := 2 * k
		xs, ys := make([]int, k), make([]int, k)
		for i := range k {
			xs[i], ys[i] = i, k+i
		}
		rel, ok := conditions(rg, rg.Result, append(slices.Clone(xs), ys...), n)
		if !ok {
			return nil, fail("the relation %s is not a conjunction of linear comparisons", relName)
		}
		fx, okx := affine(fg, fg.Result, xs, n)
		fy, oky := affine(fg, fg.Result, ys, n)
		if !okx || !oky {
			return nil, fail("its result is not linear in its parameters")
		}
		if ok, err := validEq(rel, fx.add(fy, -1), n); err != nil {
			return nil, fail("%v", err)
		} else if !ok {
			return nil, fail("it does not respect %s: two related arguments give different results", relName)
		}
		// Reflexivity: rel(x̄, x̄) holds for every x̄, i.e. each constraint
		// with ȳ := x̄ is valid.
		refl, _ := conditions(rg, rg.Result, append(slices.Clone(xs), xs...), n)
		for _, c := range refl {
			if !alwaysTrue(c, n) {
				return nil, fail("%s is not reflexive", relName)
			}
		}
		// Symmetry: rel(x̄, ȳ) implies each constraint of rel(ȳ, x̄).
		swapped, _ := conditions(rg, rg.Result, append(slices.Clone(ys), xs...), n)
		for _, c := range swapped {
			if !implied(rel, c, n) {
				return nil, fail("%s is not symmetric", relName)
			}
		}
		out[d.Name] = map[string]any{"relation": relName, "paths": uint64(3), "erasable": true}
	}
	return out, nil
}

// alwaysTrue decides that a constraint holds for every point.
func alwaysTrue(c presburger.Constraint, n int) bool { return implied(nil, c, n) }

// implied decides hyps ⇒ c by refuting hyps ∧ ¬c.
func implied(hyps []presburger.Constraint, c presburger.Constraint, n int) bool {
	negs := []presburger.Constraint{}
	neg := func(sign int64, k int64) presburger.Constraint {
		out := presburger.Constraint{Coef: make([]int64, n), Const: sign*c.Const + k}
		for i := range c.Coef {
			out.Coef[i] = sign * c.Coef[i]
		}
		return out
	}
	if c.Eq {
		negs = append(negs, neg(1, -1), neg(-1, -1)) // c ≥ 1 or −c ≥ 1
	} else {
		negs = append(negs, neg(-1, -1)) // −c − 1 ≥ 0
	}
	for _, x := range negs {
		p := presburger.Problem{Vars: n, Cons: append(slices.Clone(hyps), x)}
		if sat, err := p.Satisfiable(); err != nil || sat {
			return false
		}
	}
	return true
}
