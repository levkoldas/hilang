package core

import (
	"slices"
	"strconv"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Products are Σ types. `(x : A) ** B` is the type of pairs whose second
// component's type B may mention the first component x; `A ** B` is the
// non-dependent product. `**` associates to the right, and a pair value
// is binary: the tuple `(a, b, c)` is `(a, (b, c))` and has type
// `A ** B ** C`, the pattern `(p, q, r)` is `(p, (q, r))`, `e.1` is the
// first component and `e.2` the second. A telescope `(x : A) (y : B) ** C`
// is the Σ of its first binder over the Σ of the rest. A binder of
// multiplicity 0 is an erased witness: it has no run-time value, and a
// pair of it and a value is represented as the value (Monomorphize).

// sigmaParts splits a Σ type into its binder and the type of its second
// component: the body, or the Σ of the remaining binders of a telescope.
func sigmaParts(t *Term) (*Binding, *Term, bool) {
	if t == nil || t.Kind != KSigma || len(t.Binds) == 0 || t.Binds[0] == nil || len(t.Args) == 0 {
		return nil, nil, false
	}
	second := t.Args[0]
	if len(t.Binds) > 1 {
		rest := *t
		rest.Binds = t.Binds[1:]
		second = &rest
	}
	return t.Binds[0], second, true
}

// pairTypes are the types of the components of a value of Σ type t: the
// first component's, and the second's with fst, the first component (nil
// when unknown), for the binder.
func pairTypes(t *Term, fst *Term) (first, second *Term, ok bool) {
	b, second, ok := sigmaParts(t)
	if !ok {
		return nil, nil, false
	}
	if fst != nil && namedBinder(b.Name) {
		second = substTerm(second, b.Name, fst)
	}
	return b.Type, second, true
}

// erasedWitness reports whether a Σ type's first component is erased.
func erasedWitness(t *Term) bool {
	b, _, ok := sigmaParts(t)
	return ok && b.Mult == ir.Erased
}

// typeOf is the head-normal type of t as far as usage checking knows it:
// a local's declared type, or the type elaboration recorded.
func (c *qctx) typeOf(t *Term) *Term {
	ty := t.Type
	if t.Kind == KVar && c.types[t.Name] != nil {
		ty = c.types[t.Name]
	}
	return whnfType(c.k, unwrapComputation(ty))
}

// sigmaOf is the head-normal type of t in k: the type elaboration
// recorded on it (ty), or else the kernel's.
func (m *mono) sigmaOf(k *kenv, t, ty *Term) (*Term, error) {
	if ty == nil {
		inferred, err := infer(k, t)
		if err != nil {
			return nil, err
		}
		ty = inferred
	}
	return whnfType(k, unwrapComputation(ty)), nil
}

// projection describes a component of a pair: the same component of the
// same pair is the same value, and it has its component type's
// refinements and Nat-ness, which were checked where the pair was built.
// A second component whose type mentions the first is not described by
// its type (the refinement would name the binder, not the projection).
func (g *vcgen) projection(ctx *lctx, t *Term) sym {
	p := g.eval(ctx, t.Args[0])
	if p.never {
		return sym{never: true}
	}
	key := appKey("pair."+strconv.FormatUint(t.Value, 10), []*LinExpr{p.lin})
	s := sym{lin: linAtom(key), facts: p.facts, ints: p.ints}
	var ty *Term
	if st := whnfType(ctx.k, unwrapComputation(t.Args[0].Type)); st != nil {
		if b, second, ok := sigmaParts(st); ok {
			ty = b.Type
			if t.Value == 2 {
				ty = nil
				if !namedBinder(b.Name) {
					ty = second
				}
			}
		}
	}
	if ty == nil {
		return s
	}
	if isIntType(ty) {
		s.ints = append(slices.Clone(s.ints), key)
	}
	if fs, err := instPreds(predsOf(ty), s.lin, nil); err == nil {
		s.facts = append(slices.Clone(s.facts), fs...)
	}
	return s
}

func namedBinder(name string) bool { return name != "" && name != "_" }

// pairType is the non-dependent product A ** B.
func pairType(first, second *Term) *Term {
	return &Term{Kind: KSigma, Binds: []*Binding{{Name: "_", Mult: ir.Unrestricted, Type: first}}, Args: []*Term{second}}
}

// tupleComponents lists the components of a right-nested pair:
// `(a, (b, c))` has components a, b and c. Any other term is the single
// component of itself.
func tupleComponents(t *Term) []*Term {
	var out []*Term
	for t != nil && t.Kind == KProd && len(t.Args) == 2 {
		out = append(out, t.Args[0])
		t = t.Args[1]
	}
	return append(out, t)
}

// elabPair elaborates the tuple x, the pair of its first component and
// the rest. Against an expected Σ type the first component is checked at
// the binder's type and the second at the body's with the first
// component for the binder: the constructor of a dependent pair.
// Otherwise the pair has the non-dependent product of its components'
// types.
func (e *elaborator) elabPair(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	first, second := x.Args[0], x.Args[1]
	if len(x.Args) > 2 {
		second = &syntax.Expr{Kind: syntax.ExprTuple, Args: x.Args[1:], Span: spanFrom(x.Args[1].Span, x.Span)}
	}
	out := e.node(KProd, x.Span)
	var sigma *Term
	if want != nil {
		if w := whnfType(k, unwrapComputation(want)); w != nil && w.Kind == KSigma {
			sigma = w
		}
	}
	var a, b *Term
	var err error
	if sigma != nil {
		at, _, _ := pairTypes(sigma, nil)
		if a, err = e.checkExpr(k, first, at); err != nil {
			return nil, err
		}
		_, bt, _ := pairTypes(sigma, a)
		if b, err = e.checkExpr(k, second, bt); err != nil {
			return nil, err
		}
		out.Type = sigma
	} else {
		if a, err = e.inferExpr(k, first); err != nil {
			return nil, err
		}
		if b, err = e.inferExpr(k, second); err != nil {
			return nil, err
		}
		out.Type = pairType(unwrapComputation(a.Type), unwrapComputation(b.Type))
	}
	out.Args = []*Term{a, b}
	out.Effect = rowUnion(a.Effect, b.Effect)
	out.Grade = gradeSeq(a.Grade, b.Grade)
	return out, nil
}

// spanFrom is the source range from the start of first to the end of
// whole: the rest `b, c)` of a tuple `(a, b, c)`.
func spanFrom(first, whole ir.Span) ir.Span {
	return ir.Span{File: whole.File, Lo: first.Lo, Hi: whole.Hi}
}
