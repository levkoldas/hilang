package core

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/ir"
)

// Metavariables and unification for implicit arguments.
//
// An implicit binder ({A : Type}) at an application site becomes a fresh
// metavariable ?n; checking the explicit arguments unifies the binder
// types against the argument types. Unification is first-order on CORE
// terms, extended with Miller's pattern fragment (Miller, "A Logic
// Programming Language with Lambda-Abstraction, Function Variables, and
// Simple Unification", JLC 1991): a flex term ?m x₁ … xₙ applied to
// distinct bound variables unifies with t by ?m := λx₁…xₙ. t when t's
// free bound variables are among the xᵢ and ?m does not occur in t —
// the most general unifier, decidable in linear time. It is
// proof-irrelevant: any two proof terms (or two terms of a proposition)
// are equal, so proofs never block inference.

type metaStore struct {
	next  int
	sol   map[string]*Term
	goals []instanceGoal // instance arguments to resolve (structures.go)
	// env, when set, is the context of the application: closed subterms
	// that differ syntactically still unify when they are definitionally
	// equal there (an index a dependent match has defined, say).
	env *kenv
}

func newMetaStore() *metaStore { return &metaStore{sol: map[string]*Term{}} }

func isMeta(t *Term) bool { return t != nil && t.Kind == KVar && strings.HasPrefix(t.Name, "?") }

func (m *metaStore) fresh(span ir.Span) *Term {
	m.next++
	return &Term{Kind: KVar, Name: "?" + strconv.Itoa(m.next), Span: span}
}

// zonk replaces solved metavariables and reports whether the result still
// contains any unsolved ones. Terms are immutable here, so only paths
// changed by a solution or beta reduction need to be copied. A solution
// takes its metavariable's span: an implicit argument the elaborator
// inserted is located at the call that inserted it.
func (m *metaStore) zonk(t *Term) (*Term, bool) {
	if t == nil {
		return nil, false
	}
	if isMeta(t) {
		if s, ok := m.sol[t.Name]; ok {
			z, pending := m.zonk(s)
			if z != nil && t.Span != (ir.Span{}) && z.Span != t.Span {
				c := *z
				c.Span = t.Span
				z = &c
			}
			return z, pending
		}
		return t, true
	}
	typ, pending := m.zonk(t.Type)
	args, binds := t.Args, t.Binds
	argsChanged, bindsChanged := false, false
	for i, arg := range t.Args {
		a, unresolved := m.zonk(arg)
		pending = pending || unresolved
		if a != arg {
			if !argsChanged {
				args = slices.Clone(args)
				argsChanged = true
			}
			args[i] = a
		}
	}
	for i, b := range t.Binds {
		bt, unresolved := m.zonk(b.Type)
		pending = pending || unresolved
		if bt != b.Type {
			if !bindsChanged {
				binds = slices.Clone(binds)
				bindsChanged = true
			}
			nb := *b
			nb.Type = bt
			binds[i] = &nb
		}
	}
	if t.Kind == KApp && len(args) > 1 && args[0].Kind == KLam {
		// The redex may discard parts that contained metavariables.
		return m.zonk(betaReduce(args[0], args[1:]))
	}
	if typ == t.Type && !argsChanged && !bindsChanged {
		return t, pending
	}
	c := *t
	c.Type, c.Args, c.Binds = typ, args, binds
	return &c, pending
}

// betaReduce applies a λ-term from a pattern solution to arguments.
func betaReduce(fn *Term, args []*Term) *Term {
	for len(args) > 0 && fn.Kind == KLam && len(fn.Binds) > 0 && len(fn.Args) > 0 {
		fn = substTerm(fn.Args[0], fn.Binds[0].Name, args[0])
		args = args[1:]
	}
	if len(args) == 0 {
		return fn
	}
	return &Term{Kind: KApp, Args: append([]*Term{fn}, args...)}
}

// offsetSolution reduces x + c ≡ d (c, d natural literals, d ≥ c) to
// x ≡ d − c: an index `n + 1` against a literal length.
func offsetSolution(a, b *Term) ([2]*Term, bool) {
	if a.Kind != KPrim || a.Name != "+" || len(a.Args) != 2 || b.Kind != KLit || b.Name != "int" {
		return [2]*Term{}, false
	}
	c := a.Args[1]
	if c.Kind != KLit || c.Name != "int" {
		return [2]*Term{}, false
	}
	cv, err1 := strconv.ParseInt(c.Text, 0, 64)
	dv, err2 := strconv.ParseInt(b.Text, 0, 64)
	if err1 != nil || err2 != nil || cv < 0 || dv < cv {
		return [2]*Term{}, false
	}
	n := dv - cv
	lit := &Term{Kind: KLit, Name: "int", Text: strconv.FormatInt(n, 10), Value: uint64(n), Type: b.Type}
	return [2]*Term{a.Args[0], lit}, true
}

// occursMeta reports whether t contains a metavariable.
func occursMeta(t *Term) bool {
	if t == nil {
		return false
	}
	if isMeta(t) {
		return true
	}
	if occursMeta(t.Type) {
		return true
	}
	for _, a := range t.Args {
		if occursMeta(a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if occursMeta(b.Type) {
			return true
		}
	}
	return false
}

func occurs(name string, t *Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == KVar && t.Name == name {
		return true
	}
	if occurs(name, t.Type) {
		return true
	}
	for _, a := range t.Args {
		if occurs(name, a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if occurs(name, b.Type) {
			return true
		}
	}
	return false
}

func isProofLike(t *Term) bool {
	return t != nil && (t.Kind == KProof || t.Kind == KAssume)
}

// unify makes a and b equal; bound lists variables bound by binders
// entered during unification (they may not escape into solutions).
func (m *metaStore) unify(a, b *Term, bound map[string]bool) error {
	a, _ = m.zonk(a)
	b, _ = m.zonk(b)
	a, b = unwrapComputation(a), unwrapComputation(b)
	if a == nil || b == nil {
		if a == b {
			return nil
		}
		return fmt.Errorf("cannot unify %s with %s", a, b)
	}
	if isProofLike(a) && isProofLike(b) {
		return nil // proof irrelevance
	}
	if isMeta(a) && isMeta(b) && a.Name == b.Name {
		return nil
	}
	if isMeta(a) {
		return m.solve(a.Name, nil, b, bound)
	}
	if isMeta(b) {
		return m.solve(b.Name, nil, a, bound)
	}
	if vars, ok := patternSpine(a, bound); ok {
		return m.solve(a.Args[0].Name, vars, b, bound)
	}
	if vars, ok := patternSpine(b, bound); ok {
		return m.solve(b.Args[0].Name, vars, a, bound)
	}
	if sol, ok := offsetSolution(a, b); ok {
		return m.unify(sol[0], sol[1], bound)
	}
	if sol, ok := offsetSolution(b, a); ok {
		return m.unify(sol[0], sol[1], bound)
	}
	if a.Kind != b.Kind || a.Name != b.Name || a.Text != b.Text || a.Value != b.Value ||
		len(a.Args) != len(b.Args) || len(a.Binds) != len(b.Binds) {
		if m.env != nil && len(bound) == 0 && !occursMeta(a) && !occursMeta(b) && defEqIn(m.env, a, b) {
			return nil
		}
		return fmt.Errorf("cannot unify %s with %s", a, b)
	}
	if a.Kind == KLet && len(a.Binds) > 0 && len(a.Args) > 0 {
		// The bound value is outside the binder's scope.
		if err := m.unify(a.Args[0], b.Args[0], bound); err != nil {
			return err
		}
		a, b = &Term{Kind: KLam, Binds: a.Binds, Args: a.Args[1:]}, &Term{Kind: KLam, Binds: b.Binds, Args: b.Args[1:]}
	}
	// Binders are compared up to their names (α-equivalence): two
	// differently named binders are renamed to one name fresh for both
	// terms, in the rest of each telescope and in the node's arguments.
	inner := bound
	aBinds, bBinds := a.Binds, b.Binds
	aArgs, bArgs := a.Args, b.Args
	if len(a.Binds) > 0 {
		inner = make(map[string]bool, len(bound)+len(a.Binds))
		for k := range bound {
			inner[k] = true
		}
		aBinds, bBinds = cloneBindings(a.Binds), cloneBindings(b.Binds)
		for i := range aBinds {
			if err := m.unify(aBinds[i].Type, bBinds[i].Type, inner); err != nil {
				return err
			}
			name := aBinds[i].Name
			if bn := bBinds[i].Name; bn != name {
				name = alphaFresh(name, a, b, inner)
				aBinds, aArgs = renameIn(aBinds, aArgs, i, aBinds[i].Name, name)
				bBinds, bArgs = renameIn(bBinds, bArgs, i, bn, name)
			}
			inner[name] = true
		}
	}
	for i := range aArgs {
		if err := m.unify(aArgs[i], bArgs[i], inner); err != nil {
			return err
		}
	}
	if len(a.Cases) != len(b.Cases) {
		return fmt.Errorf("cannot unify %s with %s", a, b)
	}
	for i, ca := range a.Cases {
		cb := b.Cases[i]
		if patternShape(ca.Pattern) != patternShape(cb.Pattern) {
			return fmt.Errorf("cannot unify %s with %s", a, b)
		}
		va, vb := patternOrder(ca.Pattern), patternOrder(cb.Pattern)
		armBound := make(map[string]bool, len(inner)+len(va))
		for k := range inner {
			armBound[k] = true
		}
		ba, bb := ca.Body, cb.Body
		for j := range va {
			name := va[j]
			if vb[j] != name {
				name = alphaFresh(name, ca.Body, cb.Body, armBound)
				ba = substTerm(ba, va[j], &Term{Kind: KVar, Name: name})
				bb = substTerm(bb, vb[j], &Term{Kind: KVar, Name: name})
			}
			armBound[name] = true
		}
		if err := m.unify(ba, bb, armBound); err != nil {
			return err
		}
	}
	return nil
}

func cloneBindings(bs []*Binding) []*Binding {
	out := make([]*Binding, len(bs))
	for i, b := range bs {
		nb := *b
		out[i] = &nb
	}
	return out
}

// renameIn renames the variable binds[i] binds to name in the binder types
// after it and in args (capture-avoiding).
func renameIn(binds []*Binding, args []*Term, i int, old, name string) ([]*Binding, []*Term) {
	to := &Term{Kind: KVar, Name: name}
	binds[i].Name = name
	for _, b := range binds[i+1:] {
		b.Type = substTerm(b.Type, old, to)
	}
	out := make([]*Term, len(args))
	for j, x := range args {
		out[j] = substTerm(x, old, to)
	}
	return binds, out
}

// alphaFresh is a variable name free in a and b and not bound around them.
func alphaFresh(base string, a, b *Term, bound map[string]bool) string {
	avoid := map[string]bool{}
	freeNames(a, avoid)
	freeNames(b, avoid)
	for k := range bound {
		avoid[k] = true
	}
	if !avoid[base] {
		return base
	}
	return freshName(base, avoid, nil)
}

// patternSpine recognizes ?m x₁ … xₙ with distinct bound variables.
func patternSpine(t *Term, bound map[string]bool) ([]string, bool) {
	if t.Kind != KApp || len(t.Args) < 2 || !isMeta(t.Args[0]) {
		return nil, false
	}
	seen := map[string]bool{}
	var vars []string
	for _, a := range t.Args[1:] {
		if a.Kind != KVar || !bound[a.Name] || seen[a.Name] {
			return nil, false
		}
		seen[a.Name] = true
		vars = append(vars, a.Name)
	}
	return vars, true
}

// solve sets ?name := λvars. t after the occurs and scope checks.
func (m *metaStore) solve(name string, vars []string, t *Term, bound map[string]bool) error {
	if occurs(name, t) {
		return fmt.Errorf("cannot solve %s with %s: it occurs in its own solution", name, t)
	}
	allowed := map[string]bool{}
	for _, v := range vars {
		allowed[v] = true
	}
	free := map[string]bool{}
	freeNames(t, free)
	for v := range free {
		if bound[v] && !allowed[v] {
			return fmt.Errorf("cannot solve %s: %s would escape its scope", name, v)
		}
	}
	sol := t
	for i := len(vars) - 1; i >= 0; i-- {
		sol = &Term{Kind: KLam, Binds: []*Binding{{Name: vars[i], Mult: ir.Unrestricted}}, Args: []*Term{sol}}
	}
	m.sol[name] = sol
	return nil
}
