package core

import (
	"errors"
	"fmt"
	"hilang/internal/ir"
	"math"
	"sort"
)

// rowUnion composes effects sequentially: both rows must be admitted.
func rowUnion(a, b Row) Row {
	out := Row{Labels: append(append([]string(nil), a.Labels...), b.Labels...)}
	switch {
	case a.Closed && b.Closed:
		out.Closed = true
	case a.Tail == "":
		out.Tail = b.Tail
	case b.Tail == "":
		out.Tail = a.Tail
	case a.Tail == b.Tail:
		out.Tail = a.Tail
	default:
		out.Tail = a.Tail + "+" + b.Tail
	}
	return out.Normalize()
}

func rowSubtract(r Row, labels map[string]bool) Row {
	out := Row{Tail: r.Tail, Closed: r.Closed}
	for _, l := range r.Labels {
		if !labels[l] {
			out.Labels = append(out.Labels, l)
		}
	}
	return out.Normalize()
}

// rowIncludes reports whether every label demanded by need is present in have.
// An open tail in have admits unknown labels only when need does not fix the
// tail to a different row variable.
func rowIncludes(have, need Row) bool {
	for _, l := range need.Labels {
		if !have.Contains(l) {
			if have.Closed || have.Tail == "" {
				return false
			}
			if need.Closed && have.Tail != need.Tail {
				return false
			}
		}
	}
	if need.Tail != "" && need.Tail != have.Tail && !have.Closed {
		return false
	}
	return true
}

// subeffect implements Γ ⊢ ρ₁ ≤ ρ₂ with ACUI row matching and grade bounds.
func subeffect(actual, allowed Row, actualGrade, allowedGrade Grade) error {
	if !rowIncludes(allowed, actual) {
		return fmt.Errorf("core: subeffecting failed: %s is not included in %s", actual, allowed)
	}
	if err := gradeAtMost(actualGrade, allowedGrade); err != nil {
		return fmt.Errorf("core: grade bound violated: %w", err)
	}
	return nil
}

// unifyRows solves equality of two rows modulo label commutativity,
// idempotence and associativity. The returned map is a row-variable
// substitution.
func unifyRows(a, b Row) (map[string]Row, error) {
	subst := map[string]Row{}
	onlyA := []string{}
	for _, l := range a.Labels {
		if !b.Contains(l) {
			onlyA = append(onlyA, l)
		}
	}
	onlyB := []string{}
	for _, l := range b.Labels {
		if !a.Contains(l) {
			onlyB = append(onlyB, l)
		}
	}
	if len(onlyA) > 0 || len(onlyB) > 0 {
		switch {
		case a.Tail != "" && b.Tail != "":
			if a.Tail == b.Tail {
				return nil, fmt.Errorf("core: row variable %s cannot absorb %v and %v", a.Tail, onlyA, onlyB)
			}
			subst[a.Tail] = Row{Labels: onlyB, Tail: b.Tail, Closed: b.Closed}
			subst[b.Tail] = Row{Labels: onlyA, Tail: a.Tail, Closed: a.Closed}
		case a.Tail != "":
			subst[a.Tail] = Row{Labels: onlyB, Tail: b.Tail, Closed: b.Closed}
		case b.Tail != "":
			subst[b.Tail] = Row{Labels: onlyA, Tail: a.Tail, Closed: a.Closed}
		default:
			return nil, fmt.Errorf("core: effect row mismatch: %v vs %v", onlyA, onlyB)
		}
	}
	if a.Tail != "" && b.Tail != "" && a.Tail != b.Tail && len(onlyA) == 0 && len(onlyB) == 0 {
		subst[a.Tail] = Row{Tail: b.Tail, Closed: b.Closed}
	}
	return subst, nil
}

// Grade constructors and ordered semiring operations.
func gradeZero() Grade { return Grade{Op: ir.GZero} }
func gradeOne() Grade  { return Grade{Op: ir.GOne} }
func gradeInf() Grade  { return Grade{Op: ir.GInf} }

func gradeAdd(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero {
		return a
	}
	return Grade{Op: ir.GAdd, Args: []*Grade{&a, &b}}
}

func gradeSeq(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero || b.Op == ir.GOne {
		return a
	}
	if a.Op == ir.GOne {
		return b
	}
	if a.Op == ir.GInf || b.Op == ir.GInf {
		return gradeInf()
	}
	return Grade{Op: ir.GMul, Args: []*Grade{&a, &b}}
}

func gradeJoin(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero {
		return a
	}
	return Grade{Op: ir.GMax, Args: []*Grade{&a, &b}}
}

func gradeAtMost(a, b Grade) error {
	av, aInf := gradeValue(a, nil)
	bv, bInf := gradeValue(b, nil)
	if aInf && !bInf {
		return errors.New("core: infinite grade exceeds finite bound")
	}
	if !aInf && !bInf && av > bv {
		return fmt.Errorf("core: grade %d exceeds bound %d", av, bv)
	}
	return nil
}

// gradeValue evaluates a ground grade expression; variables resolve through env.
func gradeValue(g Grade, env map[string]int64) (int64, bool) {
	switch g.Op {
	case ir.GZero:
		return 0, false
	case ir.GOne:
		return 1, false
	case ir.GInf:
		return math.MaxInt64, true
	case ir.GVar:
		if v, ok := env[g.Name]; ok {
			return v, false
		}
		if v, ok := env[g.Text]; ok {
			return v, false
		}
		return 0, false
	case ir.GAdd:
		total := int64(0)
		for _, a := range g.Args {
			v, inf := gradeValue(*a, env)
			if inf {
				return 0, true
			}
			total += v
		}
		return total, false
	case ir.GMul:
		total := int64(1)
		for _, a := range g.Args {
			v, inf := gradeValue(*a, env)
			if inf {
				return 0, true
			}
			total *= v
		}
		return total, false
	case ir.GMin, ir.GMax:
		if len(g.Args) == 0 {
			return 0, false
		}
		best, _ := gradeValue(*g.Args[0], env)
		for _, a := range g.Args[1:] {
			v, _ := gradeValue(*a, env)
			if g.Op == ir.GMin && v < best {
				best = v
			}
			if g.Op == ir.GMax && v > best {
				best = v
			}
		}
		return best, false
	case ir.GCeil:
		term, err := parseLinText(g.Text)
		if err != nil || term == nil {
			return 0, false
		}
		v := evalLin(term, env)
		if v <= 0 {
			return 0, false
		}
		return v, false
	default:
		return int64(g.Value), false
	}
}

func evalLin(e *LinExpr, env map[string]int64) int64 {
	if e == nil {
		return 0
	}
	total := e.Const
	for name, coeff := range e.Coeff {
		if v, ok := env[name]; ok {
			total += coeff * v
		}
	}
	return total
}

// gradeConstraint is a linear inequality on grade variables.
type gradeConstraint struct {
	Expr *LinExpr
	Kind string
	Span ir.Span
}

func gradeAffine(g Grade) (*LinExpr, bool) {
	switch g.Op {
	case ir.GZero:
		return &LinExpr{}, false
	case ir.GOne:
		return &LinExpr{Const: 1}, false
	case ir.GInf:
		return nil, true
	case ir.GVar:
		return &LinExpr{Coeff: map[string]int64{"grade:" + g.Name: 1}}, false
	case ir.GAdd, ir.GMin, ir.GMax:
		out := &LinExpr{}
		for _, a := range g.Args {
			e, inf := gradeAffine(*a)
			if inf {
				return nil, true
			}
			if addLinChecked(out, e, 1) != nil {
				return nil, true // beyond any finite bound
			}
		}
		return out, false
	case ir.GMul:
		if len(g.Args) == 0 {
			return &LinExpr{Const: 1}, false
		}
		out, inf := gradeAffine(*g.Args[0])
		if inf {
			return nil, true
		}
		for _, a := range g.Args[1:] {
			e, inf := gradeAffine(*a)
			if inf {
				return nil, true
			}
			if len(e.Coeff) == 0 && len(out.Coeff) == 0 {
				out.Const *= e.Const
				continue
			}
			if len(e.Coeff) == 0 && e.Const == 1 {
				continue
			}
			if len(out.Coeff) == 0 && out.Const == 1 {
				out = e
				continue
			}
			return nil, true
		}
		return out, false
	case ir.GCeil:
		term, err := parseLinText(g.Text)
		if err != nil {
			return &LinExpr{Coeff: map[string]int64{"grade:ceil:" + g.Text: 1}}, false
		}
		out := cloneLin(term)
		if out.Coeff == nil {
			out.Coeff = map[string]int64{}
		}
		return out, false
	default:
		return &LinExpr{Const: int64(g.Value)}, false
	}
}

func floorDiv(a, b int64) int64 {
	if b == 0 {
		return 0
	}
	q, r := a/b, a%b
	if r != 0 && ((r < 0) != (b < 0)) {
		q--
	}
	return q
}

func ceilDiv(a, b int64) int64 {
	return -floorDiv(-a, b)
}

func parseLinText(text string) (*LinExpr, error) {
	p := &formulaParser{src: text}
	p.next()
	var e LinExpr
	if err := p.lin(&e, 1); err != nil {
		return nil, err
	}
	if p.tok.kind != tokEOF {
		return nil, fmt.Errorf("core: trailing arithmetic input %q", p.tok.text)
	}
	return &e, nil
}

// solveGrades solves linear grade inequalities by interval propagation. An
// unbounded grade is instantiated at zero; a contradictory interval is fatal.
func solveGrades(constraints []gradeConstraint, known map[string]int64) (map[string]int64, error) {
	values := map[string]int64{}
	for k, v := range known {
		values[k] = v
	}
	type interval struct {
		lo, hi       int64
		hasLo, hasHi bool
	}
	bounds := map[string]*interval{}
	get := func(name string) *interval {
		if bounds[name] == nil {
			bounds[name] = &interval{}
		}
		return bounds[name]
	}
	for _, c := range constraints {
		expr := cloneLin(c.Expr)
		if expr == nil {
			return nil, fmt.Errorf("core: infinite grade in %s constraint", c.Kind)
		}
		if expr.Coeff == nil {
			expr.Coeff = map[string]int64{}
		}
		for name, v := range values {
			if coeff, ok := expr.Coeff[name]; ok {
				expr.Const += coeff * v
				delete(expr.Coeff, name)
			}
		}
		if len(expr.Coeff) > 1 {
			return nil, fmt.Errorf("core: grade constraint %s is not linear", c.Kind)
		}
		if len(expr.Coeff) == 0 {
			if expr.Const > 0 {
				return nil, fmt.Errorf("core: unsatisfiable grade constraint %s at %d:%d", c.Kind, c.Span.Lo, c.Span.Hi)
			}
			continue
		}
		var name string
		var coeff int64
		for name, coeff = range expr.Coeff {
		}
		b := get(name)
		if coeff > 0 {
			bound := floorDiv(-expr.Const, coeff)
			if !b.hasHi || bound < b.hi {
				b.hi, b.hasHi = bound, true
			}
		} else {
			bound := ceilDiv(expr.Const, -coeff)
			if !b.hasLo || bound > b.lo {
				b.lo, b.hasLo = bound, true
			}
		}
	}
	names := make([]string, 0, len(bounds))
	for name := range bounds {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		b := bounds[name]
		if b.hasHi && b.lo > b.hi {
			return nil, fmt.Errorf("core: grade %s has contradictory bounds %d..%d", name, b.lo, b.hi)
		}
		v := int64(0)
		if b.hasLo {
			v = b.lo
		}
		if b.hasHi && v > b.hi {
			v = b.hi
		}
		values[name] = v
	}
	return values, nil
}

// rowSubst instantiates row variables: a tail ρ with ρ := (labels | ρ')
// contributes the labels and continues with ρ'.
func rowSubst(r Row, s map[string]Row) Row {
	for i := 0; i < 64 && r.Tail != ""; i++ {
		sol, ok := s[r.Tail]
		if !ok {
			break
		}
		r = Row{Labels: append(append([]string(nil), r.Labels...), sol.Labels...), Tail: sol.Tail, Closed: sol.Closed}
	}
	return r.Normalize()
}

// latentRow is the effect a function type performs when applied to its
// first argument: its own row and that of a computation-typed result
// (`A -> B ! row`). A Π binding several variables is the curried
// function whose row is latent at its last argument: applying it to fewer
// arguments only builds a closure, so it performs nothing until the
// application that saturates it (the Π piHead leaves for the last
// binder carries the row).
func latentRow(pi *Term) Row {
	if len(pi.Binds) > 1 {
		return Row{}
	}
	r := pi.Effect
	if len(pi.Args) > 0 && pi.Args[0] != nil && pi.Args[0].Kind == KComputation {
		r = rowUnion(r, pi.Args[0].Effect)
	}
	return r
}

// latentGrade is the grade an application of a function type to its
// first argument costs, latent at the last argument as latentRow.
func latentGrade(pi *Term) Grade {
	if len(pi.Binds) > 1 {
		return Grade{}
	}
	return pi.Grade
}

// rowInstantiation unifies the rows of function-typed parameters with
// the rows of the function arguments passed for them, arrow by arrow,
// solving the callee's row variables (effect polymorphism: map's row is
// its argument's row).
func rowInstantiation(param, arg *Term, s map[string]Row) error {
	param, arg = unwrapComputation(param), unwrapComputation(arg)
	for param != nil && arg != nil && param.Kind == KPi && arg.Kind == KPi {
		if want := rowSubst(latentRow(param), s); want.Tail != "" {
			sol, err := unifyRows(want, latentRow(arg))
			if err != nil {
				return err
			}
			for v, r := range sol {
				s[v] = r
			}
		}
		_, pr, ok := piHead(param)
		_, ar, ok2 := piHead(arg)
		if !ok || !ok2 {
			return nil
		}
		param, arg = unwrapComputation(pr), unwrapComputation(ar)
	}
	return nil
}

// effectOf recomputes the effect row of a CORE term independently of the
// rows the elaborator stored on it: performed operations, the latent rows
// of applied functions (one per consumed Π, with row variables
// instantiated from function arguments), atomic sections, and handled
// computations minus the operations their handler discharges plus the
// handler clauses' own effects. Check compares it with each declaration's
// row, so an elaborator bug cannot hide an effect.
func effectOf(k *kenv, t *Term, handlers map[string]*Decl) (Row, error) {
	if t == nil {
		return Row{}, nil
	}
	sub := func(args []*Term, k *kenv) (Row, error) {
		r := Row{}
		for _, a := range args {
			x, err := effectOf(k, a, handlers)
			if err != nil {
				return r, err
			}
			r = rowUnion(r, x)
		}
		return r, nil
	}
	cases := func(r Row) (Row, error) {
		var scrutTy *Term
		if t.Kind == KMatch && len(t.Args) > 0 {
			scrutTy, _ = infer(k, t.Args[0])
		}
		for _, c := range t.Cases {
			inner := k
			if scrutTy != nil {
				ctx, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), t.Args[0])
				if err != nil {
					return r, err
				}
				if absurd {
					continue
				}
				inner = ctx
			}
			x, err := effectOf(inner, c.Body, handlers)
			if err != nil {
				return r, err
			}
			r = rowUnion(r, x)
		}
		return r, nil
	}
	switch t.Kind {
	case KLam, KPi, KType, KCon, KSigma, KRefine, KProof, KAssume, KLit, KUnit:
		return Row{}, nil
	case KVar:
		if _, local := k.lookup(t.Name); local {
			return Row{}, nil
		}
		if g, ok := k.globalType(t.Name); ok && g != nil && unwrapComputation(g).Kind != KPi {
			return g.Effect, nil
		}
		return Row{}, nil
	case KPerform:
		label := t.Name
		if label == "throw" && len(t.Args) == 1 {
			// The built-in throw (a declared operation has a label
			// `E.op`): its label names the payload's type.
			payload, err := infer(k, t.Args[0])
			if err != nil {
				return Row{}, err
			}
			label = exnLabel(payload)
		}
		r, err := sub(t.Args, k)
		return rowUnion(Row{Labels: []string{label}}, r), err
	case KAtomic:
		r, err := sub(t.Args, k)
		return rowUnion(r, Row{Labels: []string{"atom<L>"}}), err
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		v, err := effectOf(k, t.Args[0], handlers)
		if err != nil {
			return v, err
		}
		b, err := effectOf(k.bind(t.Binds[0].Name, t.Binds[0].Type, t.Binds[0].Mult), t.Args[1], handlers)
		return rowUnion(v, b), err
	case KApp:
		r, err := sub(t.Args, k)
		if err != nil || len(t.Args) == 0 {
			return r, err
		}
		var fnTy *Term
		if t.Args[0].Kind == KVar {
			if b, ok := k.lookup(t.Args[0].Name); ok {
				fnTy = b.Type
			} else if g, ok := k.globalType(t.Args[0].Name); ok {
				fnTy = g
			}
		}
		latent := Row{}
		inst := map[string]Row{}
		for i := 1; i < len(t.Args) && fnTy != nil; i++ {
			fnTy = unwrapComputation(fnTy)
			if fnTy.Kind != KPi || len(fnTy.Args) == 0 || len(fnTy.Binds) == 0 {
				break
			}
			latent = rowUnion(latent, latentRow(fnTy))
			b, rest, _ := piHead(fnTy)
			if argTy, err := infer(k, t.Args[i]); err == nil {
				if err := rowInstantiation(b.Type, argTy, inst); err != nil {
					return r, typeError(t.Span, "%v", err)
				}
			}
			fnTy = rest
		}
		return rowUnion(r, rowSubst(latent, inst)), nil
	case KHandle:
		if len(t.Args) == 0 {
			break
		}
		body, err := effectOf(k, t.Args[0], handlers)
		if err != nil {
			return body, err
		}
		if len(t.Args) > 1 {
			// The handler is `h` or `h p…` (a parameterised handler and
			// its parameter values).
			ref, params := t.Args[1], Row{}
			if ref.Kind == KApp && len(ref.Args) > 0 {
				if params, err = sub(ref.Args[1:], k); err != nil {
					return params, err
				}
				ref = ref.Args[0]
			}
			if h, ok := handlers[ref.Name]; ok && ref.Kind == KVar {
				ops := map[string]bool{}
				for _, c := range h.Clauses {
					ops[c.Name] = true
				}
				return rowUnion(rowUnion(rowSubtract(body, ops), h.Effect), params), nil
			}
		}
		return body, nil
	}
	r, err := sub(t.Args, k)
	if err != nil {
		return r, err
	}
	return cases(r)
}

// hasOpenRow reports whether a type mentions a row variable.
func hasOpenRow(t *Term) bool {
	if t == nil {
		return false
	}
	if (t.Kind == KPi || t.Kind == KComputation) && t.Effect.Tail != "" {
		return true
	}
	for _, a := range t.Args {
		if hasOpenRow(a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if hasOpenRow(b.Type) {
			return true
		}
	}
	return false
}

// substRows instantiates the row variables of a type.
func substRows(t *Term, s map[string]Row) *Term {
	if t == nil || len(s) == 0 || !hasOpenRow(t) {
		return t
	}
	c := *t
	if c.Kind == KPi || c.Kind == KComputation {
		c.Effect = rowSubst(c.Effect, s)
	}
	c.Args = make([]*Term, len(t.Args))
	for i, a := range t.Args {
		c.Args[i] = substRows(a, s)
	}
	c.Binds = make([]*Binding, len(t.Binds))
	for i, b := range t.Binds {
		nb := *b
		nb.Type = substRows(b.Type, s)
		c.Binds[i] = &nb
	}
	return &c
}
