package core

import (
	"errors"
	"strings"

	"hilang/internal/ir"
)

// The kernel's bidirectional type checker (specification.md §2.3).
// check(Γ, e, A) pushes a known type into λ, let, if, match, injections
// and pairs; everywhere else it synthesizes and compares by subsumption:
// definitional equality (NbE, nbe.go), subeffecting on function types
// (subArrow), universe cumulativity (Type u ≤ Type v for u ≤ v), Never
// below every type, and the bases of refinement types (the refinements
// themselves are verification conditions, vcgen.go).
//
// Universes: Type u : Type (u+1); Prop and SProp : Type 0. A Π whose
// codomain is a proposition is a proposition (Prop is impredicative);
// otherwise it lives in the largest universe of its parts.

// checkType verifies that t denotes a type.
func checkType(k *kenv, t *Term) error {
	_, err := inferSort(k, t)
	return err
}

// inferSort returns the universe a type lives in.
func inferSort(k *kenv, t *Term) (sortInfo, error) {
	if t == nil {
		return sortInfo{}, errors.New("core: missing type")
	}
	ty, err := infer(k, t)
	if err != nil {
		return sortInfo{}, err
	}
	s, err := sortOfSort(whnfType(k, unwrapComputation(ty)))
	if err != nil {
		return sortInfo{}, typeError(t.Span, "%s is not a type (its type is %s)", t, ty)
	}
	return s, nil
}

// subsumes reports whether a value of type got may be used at type want.
func subsumes(k *kenv, got, want *Term) bool {
	if baseCompatible(k, got, want) {
		return true
	}
	g, w := whnfType(k, unwrapComputation(got)), whnfType(k, unwrapComputation(want))
	if g != nil && w != nil && g.Kind == KType && w.Kind == KType {
		return g.Universe <= w.Universe
	}
	return false
}

// subArrow decides subeffecting between function types (SUBSUME): got
// may stand where want is expected when, binder by binder, the
// multiplicities and implicitness agree, want's domain may stand for
// got's (contravariance), got's latent row is included in want's
// (Γ ⊢ ρ₁ ≤ ρ₂, rowIncludes) and got's codomain may stand for want's.
// Every position other than an arrow compares by definitional equality,
// so refinements and the arguments of type constructors stay invariant.
// The relation is structural, so the check stays syntax-directed and
// decidable. A function's representation does not depend on its row:
// the evidence translation follows the closures that reach each call
// (evidence.go), not their declared rows, so a use at a larger row needs
// no coercion in CORE; the larger row only over-approximates what the
// call performs.
func subArrow(k *kenv, got, want *Term) bool {
	g, w := whnfType(k, unwrapComputation(got)), whnfType(k, unwrapComputation(want))
	gb, gr, ok := piHead(g)
	wb, wr, ok2 := piHead(w)
	if !ok || !ok2 || g.Kind != KPi || w.Kind != KPi {
		return false
	}
	if gb.Mult != wb.Mult || gb.Implicit != wb.Implicit || gb.Instance != wb.Instance {
		return false
	}
	if !rowIncludes(latentRow(w), latentRow(g)) || !withinType(k, wb.Type, gb.Type) {
		return false
	}
	// The codomains, under one binder of want's domain whose name is
	// free in neither arrow.
	name := wb.Name
	if gb.Name != wb.Name {
		base := wb.Name
		if !named(base) {
			base = gb.Name
		}
		if named(base) {
			name = alphaFresh(base, g, w, nil)
			if named(gb.Name) {
				gr = substTerm(gr, gb.Name, &Term{Kind: KVar, Name: name})
			}
			if named(wb.Name) {
				wr = substTerm(wr, wb.Name, &Term{Kind: KVar, Name: name})
			}
		}
	}
	inner := k
	if named(name) {
		inner = k.bind(name, wb.Type, wb.Mult)
	}
	return withinType(inner, gr, wr)
}

// named reports whether a binder name binds anything.
func named(name string) bool { return name != "" && name != "_" }

// withinType is the subtyping of a position inside a function type:
// definitional equality, or subeffecting when both are arrows.
func withinType(k *kenv, got, want *Term) bool {
	return defEqIn(k, got, want) || subArrow(k, got, want)
}

func mismatch(k *kenv, t, got, want *Term) error {
	g, w := whnfType(k, unwrapComputation(got)), whnfType(k, unwrapComputation(want))
	if g != nil && w != nil && g.Kind == KType && w.Kind == KType {
		return typeError(t.Span, "universe inconsistency: %s has type %s, which is not contained in %s", t, g, w)
	}
	if g != nil && w != nil && g.Kind == KCap && w.Kind == KCap {
		return typeError(t.Span, "%s: %s", t, capMismatch(k, g, w))
	}
	return typeError(t.Span, "expected %s but found %s", unwrapComputation(want), unwrapComputation(got))
}

// check verifies t against want (nil: synthesis) and returns its type.
func check(k *kenv, t *Term, want *Term) (*Term, error) {
	if t == nil {
		return nil, errors.New("core: nil term")
	}
	if want == nil {
		return infer(k, t)
	}
	w := unwrapComputation(want)
	switch t.Kind {
	case KLam:
		if pi := whnfType(k, w); pi != nil && pi.Kind == KPi {
			return checkLam(k, t, pi)
		}
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			inner, err := bindLet(k, t)
			if err != nil {
				return nil, err
			}
			if _, err := check(inner, t.Args[1], w); err != nil {
				return nil, err
			}
			return w, nil
		}
	case KIf:
		if len(t.Args) == 3 {
			if _, err := check(k, t.Args[0], boolType()); err != nil {
				return nil, err
			}
			for _, b := range t.Args[1:] {
				if _, err := check(k, b, w); err != nil {
					return nil, err
				}
			}
			return w, nil
		}
	case KMatch:
		if len(t.Args) > 0 {
			return checkMatch(k, t, w)
		}
	case KInl, KInr:
		if sum := whnfType(k, w); sum != nil && sum.Kind == KSum && len(sum.Args) == 2 && len(t.Args) > 0 {
			i := 0
			if t.Kind == KInr {
				i = 1
			}
			if _, err := check(k, t.Args[0], sum.Args[i]); err != nil {
				return nil, err
			}
			return w, nil
		}
	case KProd:
		// The constructor of a dependent pair: the second component's
		// type has the first component for the binder.
		if sigma := whnfType(k, w); len(t.Args) == 2 && sigma != nil && sigma.Kind == KSigma {
			first, _, ok := pairTypes(sigma, nil)
			if !ok {
				return nil, typeError(t.Span, "malformed Σ type %s", sigma)
			}
			if _, err := check(k, t.Args[0], first); err != nil {
				return nil, err
			}
			_, second, _ := pairTypes(sigma, t.Args[0])
			if _, err := check(k, t.Args[1], second); err != nil {
				return nil, err
			}
			return w, nil
		}
	case KPerform:
		if t.Name == "throw" && findOperation(k.effects, "throw") == nil {
			if _, err := infer(k, t); err != nil {
				return nil, err
			}
			return w, nil
		}
	}
	got, err := infer(k, t)
	if err != nil {
		return nil, err
	}
	if !subsumes(k, got, want) {
		return nil, mismatch(k, t, got, want)
	}
	return unwrapComputation(got), nil
}

// checkLam checks λ x₁ … xₙ. e against a Π: binder types (when given)
// and multiplicities must agree exactly, the body is checked against the
// codomain.
func checkLam(k *kenv, t *Term, pi *Term) (*Term, error) {
	inner := k
	cur := pi
	for _, b := range t.Binds {
		cur = whnfType(inner, cur)
		if cur == nil || cur.Kind != KPi || len(cur.Binds) == 0 {
			return nil, typeError(t.Span, "λ has more binders than %s has arguments", pi)
		}
		pb := cur.Binds[0]
		if b.Type != nil && !defEqIn(inner, b.Type, pb.Type) {
			return nil, typeError(t.Span, "λ binder %s has type %s, expected %s", b.Name, b.Type, pb.Type)
		}
		if b.Mult != pb.Mult {
			return nil, typeError(t.Span, "λ binder %s has multiplicity %s, expected %s", b.Name, multString(b.Mult), multString(pb.Mult))
		}
		inner = inner.bind(b.Name, pb.Type, pb.Mult)
		next := cur.Args[0]
		if len(cur.Binds) > 1 {
			rest := *cur
			rest.Binds = cur.Binds[1:]
			next = &rest
		}
		if pb.Name != "" && pb.Name != "_" && pb.Name != b.Name {
			next = substTerm(next, pb.Name, &Term{Kind: KVar, Name: b.Name})
		}
		cur = next
	}
	if _, err := check(inner, t.Args[0], cur); err != nil {
		return nil, err
	}
	return pi, nil
}

// bindLet checks a let's value and binds it as a definition.
func bindLet(k *kenv, t *Term) (*kenv, error) {
	b := t.Binds[0]
	ty, err := check(k, t.Args[0], b.Type)
	if err != nil {
		return nil, err
	}
	if b.Type != nil {
		ty = b.Type
	}
	return k.define(b.Name, ty, t.Args[0]).withMult(b.Mult), nil
}

// checkMatch checks each arm against want under what its pattern binds;
// arms whose constructor cannot build the scrutinee's indices are
// unreachable and not checked.
func checkMatch(k *kenv, t *Term, want *Term) (*Term, error) {
	scrutTy, err := infer(k, t.Args[0])
	if err != nil {
		return nil, err
	}
	if err := checkElimination(k, t, scrutTy, want); err != nil {
		return nil, err
	}
	for _, c := range t.Cases {
		inner, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), t.Args[0])
		if err != nil {
			return nil, err
		}
		if absurd {
			continue
		}
		if _, err := check(inner, c.Body, want); err != nil {
			return nil, err
		}
	}
	return want, nil
}

// patternContext types a pattern against the scrutinee's type and returns
// the arm's context; absurd marks an impossible constructor.
func patternContext(k *kenv, p *Pattern, scrutTy *Term, scrut *Term) (*kenv, bool, error) {
	if p == nil {
		return k, false, nil
	}
	switch p.Kind {
	case PatVar:
		inner := k.bind(p.Name, scrutTy, ir.Unrestricted)
		return inner, false, nil
	case PatWildcard, PatLiteral:
		return k, false, nil
	case PatCtor:
		if k.ctorInfo.At(p.Name) == nil {
			if len(p.Args) == 0 && (p.Name == "()" || p.Name == "Unit" || p.Name == "true" || p.Name == "false") {
				return k, false, nil
			}
			return nil, false, typeError(p.Span, "unknown constructor %s in pattern", p.Name)
		}
		ci, err := ctorCase(k, scrutTy, p)
		if err != nil {
			return nil, false, err
		}
		inner := caseContext(k, ci)
		for i, a := range p.Args[p.Implicit:] {
			if a.Kind == PatVar || a.Kind == PatWildcard {
				continue
			}
			var absurd bool
			inner, absurd, err = patternContext(inner, a, ci.binds[p.Implicit+i].typ, nil)
			if err != nil || absurd {
				return inner, absurd, err
			}
		}
		if value := scrutineeValue(k, p, scrutTy, scrut, ci); value != nil {
			// The arm knows the scrutinee is the constructor applied to
			// the pattern's variables: later fields' types mention the
			// earlier ones through it.
			inner = inner.define(scrut.Name, scrutTy, value)
		}
		return inner, ci.absurd, nil
	case PatInl, PatInr, PatTuple:
		st := whnfType(k, scrutTy)
		var parts, subs []*Term
		switch {
		case st != nil && st.Kind == KSum && len(st.Args) == 2 && p.Kind != PatTuple && len(p.Args) == 1:
			if p.Kind == PatInl {
				parts = st.Args[:1]
			} else {
				parts = st.Args[1:]
			}
			subs = []*Term{nil}
		case st != nil && st.Kind == KSigma && p.Kind == PatTuple && len(p.Args) == 2:
			// The second component's type has the first component for
			// the binder: the variable the pattern binds it to, or the
			// scrutinee's projection.
			var fst *Term
			if scrut != nil {
				subs = []*Term{{Kind: KProj, Value: 1, Args: []*Term{scrut}}, {Kind: KProj, Value: 2, Args: []*Term{scrut}}}
				fst = subs[0]
			} else {
				subs = []*Term{nil, nil}
			}
			if a := p.Args[0]; a.Kind == PatVar && a.Name != "" {
				fst = &Term{Kind: KVar, Name: a.Name, Span: a.Span}
			}
			first, second, ok := pairTypes(st, fst)
			if !ok {
				return nil, false, typeError(p.Span, "malformed Σ type %s", st)
			}
			parts = []*Term{first, second}
		default:
			return nil, false, typeError(p.Span, "pattern %s does not match a value of type %s", patternShape(p), scrutTy)
		}
		inner := k
		for i, a := range p.Args {
			var absurd bool
			var err error
			inner, absurd, err = patternContext(inner, a, parts[i], subs[i])
			if err != nil || absurd {
				return inner, absurd, err
			}
		}
		return inner, false, nil
	}
	return k, false, nil
}

// scrutineeValue is the constructor application a variable scrutinee
// equals in the arm of pattern p, for constructors with dependent fields
// (a field whose type mentions an earlier field) whose fields the pattern
// all names; nil otherwise.
func scrutineeValue(k *kenv, p *Pattern, scrutTy, scrut *Term, ci *caseInfo) *Term {
	if scrut == nil || scrut.Kind != KVar || !isLocalVar(k, scrut.Name) || ci.absurd {
		return nil
	}
	fields := ci.ctor.fields
	dependent := false
	for j, f := range fields {
		for _, g := range fields[:j] {
			if g.Name != "" && g.Name != "_" && mentions(f.Type, g.Name) {
				dependent = true
			}
		}
	}
	if !dependent {
		return nil
	}
	for _, a := range p.Args {
		if a.Kind != PatVar || a.Name == scrut.Name {
			return nil
		}
	}
	st := whnfType(k, scrutTy)
	if st == nil || st.Kind != KCon {
		return nil
	}
	out := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: p.Name}}}
	for _, i := range ci.ctor.data.params {
		out.Args = append(out.Args, st.Args[i])
	}
	for _, a := range p.Args {
		out.Args = append(out.Args, &Term{Kind: KVar, Name: a.Name})
	}
	return out
}

// infer synthesizes the type of t.
func infer(k *kenv, t *Term) (*Term, error) {
	if t == nil {
		return nil, errors.New("core: nil term")
	}
	switch t.Kind {
	case KVar:
		if b, ok := k.lookup(t.Name); ok {
			if b.Type == nil {
				return nil, typeError(t.Span, "variable %s has no type", t.Name)
			}
			return b.Type, nil
		}
		if g, ok := k.globalType(t.Name); ok {
			return g, nil
		}
		if isBuiltinTypeName(t.Name) {
			return &Term{Kind: KType}, nil
		}
		return nil, typeError(t.Span, "unbound variable %s", t.Name)
	case KLit:
		switch t.Name {
		case "string":
			return con("String"), nil
		case "char":
			return con("Char"), nil
		case "bool":
			return boolType(), nil
		case "float":
			return con("Float"), nil
		}
		return con("Int"), nil
	case KUnit:
		return unitType(), nil
	case KType:
		return &Term{Kind: KType, Universe: t.Universe + 1}, nil
	case KProp, KSProp:
		return &Term{Kind: KType}, nil
	case KPi, KSigma:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "missing body in %s", t.Kind)
		}
		inner := k
		level := 0
		for _, b := range t.Binds {
			s, err := inferSort(inner, b.Type)
			if err != nil {
				return nil, err
			}
			level = max(level, s.level)
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
		s, err := inferSort(inner, t.Args[0])
		if err != nil {
			return nil, err
		}
		if t.Kind == KPi && (s.prop || s.sprop) {
			return s.term(), nil // impredicative
		}
		return &Term{Kind: KType, Universe: uint32(max(level, s.level))}, nil
	case KRefine:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "refinement missing base type")
		}
		s, err := inferSort(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		if t.Formula == nil {
			return nil, typeError(t.Span, "refinement missing predicate")
		}
		predEnv := k
		if t.Name != "" {
			predEnv = k.bind(t.Name, t.Args[0], ir.Unrestricted)
		}
		if err := checkFormula(predEnv, t.Formula); err != nil {
			return nil, err
		}
		return s.term(), nil
	case KCon:
		return inferTypeCon(k, t)
	case KSum:
		level := 0
		for _, a := range t.Args {
			s, err := inferSort(k, a)
			if err != nil {
				return nil, err
			}
			level = max(level, s.level)
		}
		return &Term{Kind: KType, Universe: uint32(level)}, nil
	case KComputation, KGradeAnn, KMult:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "missing type operand")
		}
		s, err := inferSort(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		return s.term(), nil
	case KCap:
		if err := checkCapType(k, t); err != nil {
			return nil, err
		}
		return &Term{Kind: KType}, nil
	case KGrade, KRow, KSess:
		return &Term{Kind: KType}, nil
	case KLam:
		if len(t.Binds) == 0 || len(t.Args) == 0 {
			return nil, typeError(t.Span, "lambda missing binder or body")
		}
		inner := k
		for _, b := range t.Binds {
			if b.Type == nil {
				return nil, typeError(t.Span, "λ binder %s needs a type", b.Name)
			}
			if err := checkType(inner, b.Type); err != nil {
				return nil, err
			}
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
		body, err := infer(inner, t.Args[0])
		if err != nil {
			return nil, err
		}
		pi := &Term{Kind: KPi}
		for _, b := range t.Binds {
			pi.Binds = append(pi.Binds, &Binding{Name: b.Name, Mult: b.Mult, Type: b.Type, Span: b.Span, Implicit: b.Implicit})
		}
		pi.Args = []*Term{unwrapComputation(body)}
		pi.Effect, pi.Grade = t.Effect, t.Grade
		pi.Type = &Term{Kind: KType}
		return pi, nil
	case KApp:
		return inferApp(k, t)
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			return nil, typeError(t.Span, "malformed let")
		}
		inner, err := bindLet(k, t)
		if err != nil {
			return nil, err
		}
		return infer(inner, t.Args[1])
	case KIf:
		if len(t.Args) != 3 {
			return nil, typeError(t.Span, "malformed if")
		}
		if _, err := check(k, t.Args[0], boolType()); err != nil {
			return nil, err
		}
		a, err := infer(k, t.Args[1])
		if err != nil {
			return nil, err
		}
		b, err := infer(k, t.Args[2])
		if err != nil {
			return nil, err
		}
		joined, err := branchJoin(k, a, b)
		if err != nil {
			return nil, typeError(t.Span, "%v", err)
		}
		out := cloneTerm(joined)
		out.Effect = rowUnion(t.Args[1].Effect, t.Args[2].Effect)
		out.Grade = gradeJoin(t.Args[1].Grade, t.Args[2].Grade)
		return out, nil
	case KMatch:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "match missing scrutinee")
		}
		scrutTy, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		var first *Term
		row, grade := Row{}, Grade{}
		for _, c := range t.Cases {
			inner, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), t.Args[0])
			if err != nil {
				return nil, err
			}
			if absurd {
				continue
			}
			ty, err := infer(inner, c.Body)
			if err != nil {
				return nil, err
			}
			if first == nil {
				first = ty
			} else if first, err = branchJoin(inner, first, ty); err != nil {
				return nil, typeError(c.Span, "%v (annotate the match's type)", err)
			}
			row = rowUnion(row, c.Body.Effect)
			grade = gradeJoin(grade, c.Body.Grade)
		}
		if first == nil {
			first = con("Never")
		}
		if err := checkElimination(k, t, scrutTy, first); err != nil {
			return nil, err
		}
		out := cloneTerm(first)
		out.Effect, out.Grade = row, grade
		return out, nil
	case KProd:
		if len(t.Args) != 2 {
			return nil, typeError(t.Span, "a pair has two components, not %d", len(t.Args))
		}
		first, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		second, err := infer(k, t.Args[1])
		if err != nil {
			return nil, err
		}
		return pairType(unwrapComputation(first), unwrapComputation(second)), nil
	case KProj:
		if len(t.Args) != 1 || (t.Value != 1 && t.Value != 2) {
			return nil, typeError(t.Span, "a projection takes component 1 or 2 of a pair")
		}
		ty, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		ty = whnfType(k, unwrapComputation(ty))
		first, second, ok := pairTypes(ty, &Term{Kind: KProj, Value: 1, Args: t.Args})
		if !ok {
			return nil, typeError(t.Span, "cannot project %s, which is not a Σ type", ty)
		}
		if t.Value == 1 {
			return first, nil
		}
		return second, nil
	case KPerform:
		return inferPerform(k, t)
	case KHandle:
		if len(t.Args) < 1 {
			return nil, typeError(t.Span, "handler missing body")
		}
		body, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		if len(t.Args) > 1 && t.Args[1].Kind == KVar {
			if _, ok := k.globals.Get(t.Args[1].Name); !ok {
				return nil, typeError(t.Span, "unknown handler %s", t.Args[1].Name)
			}
		}
		return cloneTerm(body), nil
	case KResume:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "resume missing argument")
		}
		if _, err := infer(k, t.Args[0]); err != nil {
			return nil, err
		}
		if b, ok := k.lookup("k"); ok {
			// k : Π(_ : B, _ : P₁, …, _ : Pₙ) → A resumes with a B and,
			// with `with`, the handler's new parameters, and answers an A.
			ty := unwrapComputation(b.Type)
			if ty == nil || ty.Kind != KPi || len(ty.Args) == 0 || len(ty.Binds) == 0 {
				return b.Type, nil
			}
			if len(t.Args) > len(ty.Binds) {
				return nil, typeError(t.Span, "resume passes %d values; the continuation takes %d", len(t.Args), len(ty.Binds))
			}
			for i, a := range t.Args {
				if _, err := check(k, a, ty.Binds[i].Type); err != nil {
					return nil, err
				}
			}
			return ty.Args[0], nil
		}
		return unitType(), nil
	case KNewRegion:
		if len(t.Args) != 1 || len(t.Binds) == 0 {
			return nil, typeError(t.Span, "malformed region")
		}
		return infer(k.bind(t.Binds[0].Name, con("Region"), ir.Linear), t.Args[0])
	case KReset, KDrop:
		if t.Kind == KDrop {
			if len(t.Args) != 1 {
				return nil, typeError(t.Span, "drop missing argument")
			}
			if _, err := infer(k, t.Args[0]); err != nil {
				return nil, err
			}
		}
		return unitType(), nil
	case KBorrow:
		if len(t.Args) != 1 || len(t.Binds) == 0 {
			return nil, typeError(t.Span, "malformed borrow")
		}
		// The view's type is the kernel's own: a View of the borrowed
		// variable's type, which checkBorrowEscape keeps inside the borrow.
		orig, ok := k.lookup(t.Binds[0].Name)
		if !ok {
			return nil, typeError(t.Span, "borrow of %s, which is not a variable in scope", t.Binds[0].Name)
		}
		view := con("View")
		if orig.Type != nil {
			view.Args = []*Term{orig.Type}
		}
		inner := k.bind(t.Binds[0].Name, view, ir.Unrestricted)
		ty, err := infer(inner, t.Args[0])
		if err != nil {
			return nil, err
		}
		if err := checkBorrowEscape(k, t, ty); err != nil {
			return nil, err
		}
		return ty, nil
	case KProof:
		// A proof inside a program proves the statement it records, with
		// no hypotheses.
		if t.Proof != nil {
			goal := &Formula{Kind: FormTrue}
			if strings.TrimSpace(t.Proof.Goal) != "" {
				f, err := decodeFormula(t.Proof.Goal)
				if err != nil {
					return nil, typeError(t.Span, "%v", err)
				}
				if goal, err = canonFormula(f); err != nil {
					return nil, err
				}
			}
			env := newProofEnv(k, nil)
			if err := env.check(t.Proof, goal, &pctx{vars: map[string]*Term{}}, 0); err != nil {
				return nil, typeError(t.Span, "%v", err)
			}
		}
		return propType(), nil
	case KAssume:
		// `assume φ` is a verification condition (vcgen.go).
		return propType(), nil
	case KCast:
		if len(t.Args) != 2 {
			return nil, typeError(t.Span, "cast needs a term and a type")
		}
		if err := checkType(k, t.Args[1]); err != nil {
			return nil, err
		}
		if _, err := check(k, t.Args[0], t.Args[1]); err != nil {
			return nil, err
		}
		return t.Args[1], nil
	case KInl, KInr:
		if len(t.Args) == 0 {
			return nil, typeError(t.Span, "sum injection missing value")
		}
		ty, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		other := con("Never")
		if len(t.Args) > 1 {
			if err := checkType(k, t.Args[1]); err != nil {
				return nil, err
			}
			other = t.Args[1]
		}
		sum := &Term{Kind: KSum}
		if t.Kind == KInl {
			sum.Args = []*Term{unwrapComputation(ty), other}
		} else {
			sum.Args = []*Term{other, unwrapComputation(ty)}
		}
		return sum, nil
	case KPrim:
		if isAuthorityPrim(t.Name) {
			return inferAuthorityPrim(k, t)
		}
		if ty, ok, err := inferPrim(k, t); ok || err != nil {
			return ty, err
		}
		for _, a := range t.Args {
			if _, err := infer(k, a); err != nil {
				return nil, err
			}
		}
		if t.Type != nil {
			return t.Type, nil
		}
		return unitType(), nil
	case KAtomic:
		if len(t.Args) == 1 {
			ty, err := infer(k, t.Args[0])
			if err != nil {
				return nil, err
			}
			out := cloneTerm(unwrapComputation(ty))
			out.Effect = rowUnion(ty.Effect, atomicRow)
			return out, nil
		}
		return unitType(), nil
	case KTick:
		// `tick e` is e, charged one unit of cost (the elaborator's grade).
		if len(t.Args) != 1 {
			return nil, typeError(t.Span, "tick takes one computation")
		}
		return infer(k, t.Args[0])
	}
	return nil, typeError(t.Span, "kernel does not recognize term kind %s", t.Kind)
}

// inferTypeCon types a type constructor applied to its arguments: a
// builtin (Type 0) or a data family, whose telescope types the arguments
// dependently.
func inferTypeCon(k *kenv, t *Term) (*Term, error) {
	if info := k.data.At(t.Name); info != nil {
		if len(t.Args) != len(info.tele) {
			return nil, typeError(t.Span, "%s takes %d arguments, given %d", t.Name, len(info.tele), len(t.Args))
		}
		inner := k
		for i, b := range info.tele {
			ty := b.Type
			for j := 0; j < i; j++ {
				ty = substTerm(ty, info.tele[j].Name, t.Args[j])
			}
			if _, err := check(inner, t.Args[i], ty); err != nil {
				return nil, err
			}
		}
		return info.sort, nil
	}
	if !isBuiltinTypeName(t.Name) {
		if g, ok := k.globals.Get(t.Name); !ok || g == nil {
			return nil, typeError(t.Span, "unknown type constructor %s", t.Name)
		}
	}
	level := 0
	for _, a := range t.Args {
		ty, err := infer(k, a)
		if err != nil {
			return nil, err
		}
		if s, err := sortOfSort(whnfType(k, unwrapComputation(ty))); err == nil {
			level = max(level, s.level)
		}
	}
	return &Term{Kind: KType, Universe: uint32(level)}, nil
}

// inferApp types an application: each argument is checked against its
// binder's type and substituted into the rest (dependent application).
func inferApp(k *kenv, t *Term) (*Term, error) {
	if len(t.Args) == 0 {
		return nil, typeError(t.Span, "application missing function")
	}
	fnTy, err := infer(k, t.Args[0])
	if err != nil {
		return nil, err
	}
	current := whnfType(k, unwrapComputation(fnTy))
	if current == nil || current.Kind != KPi {
		return nil, typeError(t.Span, "cannot apply non-function %s", fnTy)
	}
	row, grade := fnTy.Effect, fnTy.Grade
	rows := map[string]Row{}
	for i := 1; i < len(t.Args); {
		current = whnfType(k, unwrapComputation(current))
		if current == nil || current.Kind != KPi || len(current.Binds) == 0 {
			return nil, typeError(t.Span, "%s is applied to too many arguments", t.Args[0])
		}
		row = rowUnion(row, latentRow(current))
		grade = gradeSeq(grade, latentGrade(current))
		result := current.Args[0]
		if len(current.Binds) > 1 {
			rest := *current
			rest.Binds = current.Binds[1:]
			result = &rest
		}
		b := current.Binds[0]
		paramTy := b.Type
		if hasOpenRow(paramTy) {
			// Row variables are instantiated from the argument's rows.
			if at, err := infer(k, t.Args[i]); err == nil {
				rowInstantiation(paramTy, at, rows)
				paramTy = substRows(paramTy, rows)
			}
		}
		argTy, err := check(k, t.Args[i], paramTy)
		if err != nil {
			return nil, err
		}
		result = substTerm(result, b.Name, t.Args[i])
		row = rowUnion(row, argTy.Effect)
		grade = gradeSeq(grade, argTy.Grade)
		current = result
		i++
	}
	if err := checkRowBounds(rows, k.native.At); err != nil {
		return nil, typeError(t.Span, "%v", err)
	}
	out := substRows(cloneTerm(current), rows)
	out.Effect, out.Grade = rowSubst(row, rows), grade
	return out, nil
}

func inferPerform(k *kenv, t *Term) (*Term, error) {
	op := findOperation(k.effects, effectLabelName(t.Name))
	if t.Name == "throw" && len(t.Args) == 1 {
		// The built-in throw: it does not return; its row names the
		// payload's type.
		payload, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		out := con("Never")
		out.Effect = Row{Labels: []string{exnLabel(payload)}}
		out.Grade = Grade{Op: ir.GOne}
		return out, nil
	}
	if op == nil {
		return nil, typeError(t.Span, "effect operation %s is not declared", t.Name)
	}
	if op.Type == nil {
		return nil, typeError(t.Span, "effect operation %s has no type", t.Name)
	}
	// The effect instance (Binds) fixes the effect's parameters.
	ty := instantiateEffect(op.Type, t.Binds)
	// Implicit type arguments of a polymorphic operation are inferred
	// from the expected type and are erased; its value arguments are
	// checked against the operation's parameters.
	for {
		b, rest, ok := piHead(ty)
		if !ok || !b.Implicit {
			break
		}
		ty = rest
	}
	args := t.Args
	session := false
	if len(args) > 0 && args[0].Kind == KVar && sessionEndpoint(k, args[0].Name) {
		if b, _, ok := piHead(ty); !ok || !isSessionType(b.Type) {
			// The endpoint a session operation acts on (sessions.go
			// checks the exchange against the protocol); the payload
			// follows, and a receive has none.
			args, session = args[1:], true
		}
	}
	for len(args) > 0 {
		b, rest, ok := piHead(ty)
		if !ok {
			return nil, typeError(t.Span, "operation %s takes %d arguments, given %d", t.Name, len(t.Args)-len(args), len(t.Args))
		}
		if _, err := check(k, args[0], b.Type); err != nil {
			return nil, err
		}
		ty = substTerm(rest, b.Name, args[0])
		args = args[1:]
	}
	if session {
		ty = resultTypeOf(ty)
	}
	row := rowUnion(t.Effect, Row{Labels: []string{t.Name}})
	out := cloneTerm(ty)
	out.Effect = row
	out.Grade = Grade{Op: ir.GOne}
	return out, nil
}

// piHead splits the first binder off a Π type (whose node may bind
// several).
func piHead(t *Term) (*Binding, *Term, bool) {
	if t == nil || t.Kind != KPi || len(t.Binds) == 0 || len(t.Args) == 0 {
		return nil, nil, false
	}
	if len(t.Binds) == 1 {
		return t.Binds[0], t.Args[0], true
	}
	rest := *t
	rest.Binds = t.Binds[1:]
	return t.Binds[0], &rest, true
}

func isSessionType(t *Term) bool {
	t = unwrapComputation(t)
	return t != nil && t.Kind == KSess
}

// sessionEndpoint reports whether a local variable is a session endpoint.
func sessionEndpoint(k *kenv, name string) bool {
	b, ok := k.lookup(name)
	return ok && isSessionType(b.Type)
}
