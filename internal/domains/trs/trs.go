// Package trs implements the rewriting passes of §22.6: termination by
// the lexicographic path order with a searched precedence (Kamin & Lévy
// 1980; Dershowitz), and confluence of terminating systems by computing
// all critical pairs (Knuth–Bendix) and joining them by normalization
// (Newman's lemma: a terminating, locally confluent system is confluent).
//
// The system is the program's own: the equations of its @[rewrite]
// functions and its @[law] equations over them.
package trs

import (
	"fmt"
	"maps"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

type Term struct {
	Fn   string
	Args []*Term
	Var  bool
}

func (t *Term) String() string {
	if t.Var || len(t.Args) == 0 {
		return t.Fn
	}
	parts := make([]string, len(t.Args))
	for i, a := range t.Args {
		parts[i] = a.String()
	}
	return t.Fn + "(" + strings.Join(parts, ", ") + ")"
}

// Rule is a rewrite rule and the declaration it comes from.
type Rule struct {
	L, R *Term
	Span ir.Span
	From string
}

// System is the rewrite system of a module.
type System struct {
	Decl  string
	Span  ir.Span
	Rules []Rule
}

// DiagCode is the diagnostic code of a rejected rewrite system.
const DiagCode = "domain-trs"

// Extract reads the module's rewrite system: the equations of its
// @[rewrite] functions — a function defined by matching its parameters
// against constructors gives one rule per arm, f(patterns) → body — and
// the module's @[law] equations over the functions of the system (the
// rewrites the mid-end applies). A @[rewrite] function whose body is not a
// first-order term over functions and constructors is rejected at it.
func Extract(v *domains.View) ([]System, error) {
	var s System
	fns := map[string]bool{}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind == "fn" && hasAttr(d, "rewrite") {
			fns[d.Name] = true
		}
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if !fns[d.Name] {
			continue
		}
		if s.Decl == "" {
			s.Decl, s.Span = d.Name, d.Span
		}
		lhs := &Term{Fn: typed.Base(d.Name)}
		vars := map[string]bool{}
		for _, p := range d.Params {
			if p.Mult == ir.Erased {
				continue
			}
			lhs.Args = append(lhs.Args, &Term{Fn: p.Name, Var: true})
			vars[p.Name] = true
		}
		if err := rules(&s, d, lhs, d.Body, vars); err != nil {
			return nil, err
		}
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "theorem" || d.LawLHS == nil || strings.Contains(d.Name, "::") {
			continue
		}
		vars := map[string]bool{}
		for _, p := range d.Params {
			vars[p.Name] = true
		}
		l, err := first(d.LawLHS, vars)
		if err != nil || !fns[l.Fn] {
			continue // a law over other functions
		}
		r, err := first(d.LawRHS, vars)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: %v", d.Name, err)
		}
		s.Rules = append(s.Rules, Rule{L: l, R: r, Span: d.Span, From: d.Name})
	}
	if len(s.Rules) == 0 {
		return nil, nil
	}
	return []System{s}, nil
}

func hasAttr(d *core.Decl, name string) bool {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return true
		}
	}
	return false
}

// rules adds the rules of body under the left side lhs: a match of a
// variable of lhs splits it into one left side per constructor arm.
func rules(s *System, d *core.Decl, lhs *Term, body *core.Term, vars map[string]bool) error {
	if body.Kind == core.KMatch && len(body.Args) == 1 && body.Args[0].Kind == core.KVar && vars[body.Args[0].Name] {
		x := body.Args[0].Name
		for _, c := range body.Cases {
			pat, inner, err := pattern(c.Pattern, vars)
			if err != nil {
				return domains.Diagnostic(DiagCode, c.Span, "%s: %v", d.Name, err)
			}
			if err := rules(s, d, substitute(lhs, x, pat), c.Body, inner); err != nil {
				return err
			}
		}
		return nil
	}
	rhs, err := first(body, vars)
	if err != nil {
		return domains.Diagnostic(DiagCode, body.Span, "%s: %v", d.Name, err)
	}
	s.Rules = append(s.Rules, Rule{L: lhs, R: rhs, Span: body.Span, From: d.Name})
	return nil
}

func substitute(t *Term, x string, by *Term) *Term {
	if t.Var {
		if t.Fn == x {
			return by
		}
		return t
	}
	c := &Term{Fn: t.Fn}
	for _, a := range t.Args {
		c.Args = append(c.Args, substitute(a, x, by))
	}
	return c
}

// pattern reads a constructor pattern as a term, binding its variables.
func pattern(p *core.Pattern, vars map[string]bool) (*Term, map[string]bool, error) {
	inner := maps.Clone(vars)
	var conv func(p *core.Pattern) (*Term, error)
	conv = func(p *core.Pattern) (*Term, error) {
		switch p.Kind {
		case core.PatVar:
			inner[p.Name] = true
			return &Term{Fn: p.Name, Var: true}, nil
		case core.PatCtor:
			t := &Term{Fn: typed.Base(p.Name)}
			for _, a := range p.Args[min(p.Implicit, len(p.Args)):] {
				x, err := conv(a)
				if err != nil {
					return nil, err
				}
				t.Args = append(t.Args, x)
			}
			return t, nil
		case core.PatLiteral:
			return &Term{Fn: p.Lit}, nil
		}
		return nil, fmt.Errorf("a wildcard pattern is not a rewrite rule's left side (name the variable)")
	}
	t, err := conv(p)
	return t, inner, err
}

// first reads a CORE term as a first-order term: variables, constants,
// and applications of functions and constructors (type arguments are
// dropped).
func first(t *core.Term, vars map[string]bool) (*Term, error) {
	switch t.Kind {
	case core.KVar:
		if vars[t.Name] {
			return &Term{Fn: t.Name, Var: true}, nil
		}
		return &Term{Fn: typed.Base(t.Name)}, nil
	case core.KLit:
		return &Term{Fn: t.Text}, nil
	case core.KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != core.KVar || vars[t.Args[0].Name] {
			break
		}
		out := &Term{Fn: typed.Base(t.Args[0].Name)}
		for _, a := range (typed.Call{Term: t}).Args() {
			x, err := first(a, vars)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, x)
		}
		return out, nil
	}
	return nil, fmt.Errorf("the right side %s is not a first-order term", t.Kind)
}

func collectVars(t *Term, out map[string]bool) {
	if t.Var {
		out[t.Fn] = true
		return
	}
	for _, a := range t.Args {
		collectVars(a, out)
	}
}

func occurs(v string, t *Term) bool {
	if t.Var {
		return t.Fn == v
	}
	for _, a := range t.Args {
		if occurs(v, a) {
			return true
		}
	}
	return false
}

func equal(a, b *Term) bool { return a.String() == b.String() && a.Var == b.Var }

// lpo decides s >_lpo t under precedence prec (higher rank = bigger).
func lpo(s, t *Term, prec map[string]int) bool {
	if s.Var {
		return false
	}
	if t.Var {
		return occurs(t.Fn, s) && !equal(s, t)
	}
	for _, si := range s.Args {
		if equal(si, t) || lpo(si, t, prec) {
			return true
		}
	}
	allBelow := func() bool {
		for _, ti := range t.Args {
			if !lpo(s, ti, prec) {
				return false
			}
		}
		return true
	}
	if s.Fn != t.Fn {
		return prec[s.Fn] > prec[t.Fn] && allBelow()
	}
	if len(s.Args) != len(t.Args) {
		return false
	}
	for i := range s.Args {
		if equal(s.Args[i], t.Args[i]) {
			continue
		}
		return lpo(s.Args[i], t.Args[i], prec) && allBelow()
	}
	return false
}

func symbols(t *Term, out map[string]bool) {
	if t.Var {
		return
	}
	out[t.Fn] = true
	for _, a := range t.Args {
		symbols(a, out)
	}
}

// Termination searches for a precedence making every rule decrease in
// LPO ("rewrite-termination-check"): all permutations of up to 7 symbols.
// The precedence is the termination certificate.
func (s System) Termination() ([]string, error) {
	set := map[string]bool{}
	for _, r := range s.Rules {
		symbols(r.L, set)
		symbols(r.R, set)
	}
	var syms []string
	for f := range set {
		syms = append(syms, f)
	}
	sort.Strings(syms)
	if len(syms) > 7 {
		return nil, domains.Diagnostic(DiagCode, s.Span, "%s: the precedence search is limited to 7 symbols, the system has %d", s.Decl, len(syms))
	}
	perm := append([]string(nil), syms...)
	var found []string
	var rec func(k int) bool
	rec = func(k int) bool {
		if k == len(perm) {
			prec := map[string]int{}
			for i, f := range perm {
				prec[f] = i
			}
			for _, r := range s.Rules {
				if !lpo(r.L, r.R, prec) {
					return false
				}
			}
			found = append([]string(nil), perm...)
			return true
		}
		for i := k; i < len(perm); i++ {
			perm[k], perm[i] = perm[i], perm[k]
			if rec(k + 1) {
				return true
			}
			perm[k], perm[i] = perm[i], perm[k]
		}
		return false
	}
	if !rec(0) {
		if s.Decl == "" {
			return nil, fmt.Errorf("no precedence orients the rule")
		}
		return nil, domains.Diagnostic(DiagCode, s.blame(), "%s: no lexicographic path order orients every rule, so termination is not proved", s.Decl)
	}
	// Highest precedence first.
	for i, j := 0, len(found)-1; i < j; i, j = i+1, j-1 {
		found[i], found[j] = found[j], found[i]
	}
	return found, nil
}

// blame is the span of a rule no precedence orients on its own (the
// last rule when every rule alone can be oriented).
func (s System) blame() ir.Span {
	for _, r := range s.Rules {
		set := map[string]bool{}
		symbols(r.L, set)
		symbols(r.R, set)
		if len(set) <= 7 {
			if _, err := (System{Rules: []Rule{r}}).Termination(); err != nil {
				return r.Span
			}
		}
	}
	return s.Rules[len(s.Rules)-1].Span
}

type subst map[string]*Term

func apply(t *Term, s subst) *Term {
	if t.Var {
		if r, ok := s[t.Fn]; ok {
			return apply(r, s)
		}
		return t
	}
	c := &Term{Fn: t.Fn}
	for _, a := range t.Args {
		c.Args = append(c.Args, apply(a, s))
	}
	return c
}

// unify computes a most general unifier (Robinson) or false.
func unify(a, b *Term, s subst) bool {
	a, b = apply(a, s), apply(b, s)
	if a.Var {
		if b.Var && a.Fn == b.Fn {
			return true
		}
		if occurs(a.Fn, b) {
			return false
		}
		s[a.Fn] = b
		return true
	}
	if b.Var {
		return unify(b, a, s)
	}
	if a.Fn != b.Fn || len(a.Args) != len(b.Args) {
		return false
	}
	for i := range a.Args {
		if !unify(a.Args[i], b.Args[i], s) {
			return false
		}
	}
	return true
}

func match(pat, t *Term, s subst) bool {
	if pat.Var {
		if b, ok := s[pat.Fn]; ok {
			return equal(b, t)
		}
		s[pat.Fn] = t
		return true
	}
	if t.Var || pat.Fn != t.Fn || len(pat.Args) != len(t.Args) {
		return false
	}
	for i := range pat.Args {
		if !match(pat.Args[i], t.Args[i], s) {
			return false
		}
	}
	return true
}

// rename gives a rule fresh variable names (suffix ').
func rename(t *Term, suffix string) *Term {
	if t.Var {
		return &Term{Fn: t.Fn + suffix, Var: true}
	}
	c := &Term{Fn: t.Fn}
	for _, a := range t.Args {
		c.Args = append(c.Args, rename(a, suffix))
	}
	return c
}

// Normalize rewrites innermost-first to normal form (terminates for
// LPO-terminating systems); bounded by 10 000 steps as a guard.
func (s System) Normalize(t *Term) (*Term, error) {
	steps := 0
	var norm func(t *Term) (*Term, error)
	norm = func(t *Term) (*Term, error) {
		if t.Var {
			return t, nil
		}
		c := &Term{Fn: t.Fn}
		for _, a := range t.Args {
			n, err := norm(a)
			if err != nil {
				return nil, err
			}
			c.Args = append(c.Args, n)
		}
		for _, r := range s.Rules {
			sb := subst{}
			if match(r.L, c, sb) {
				if steps++; steps > 10000 {
					return nil, fmt.Errorf("trs: %s: normalization exceeded 10000 steps", s.Decl)
				}
				return norm(apply(r.R, sb))
			}
		}
		return c, nil
	}
	return norm(t)
}

// positions enumerates non-variable subterm positions with a rebuild
// function that replaces the subterm.
func positions(t *Term, rebuild func(*Term) *Term, fn func(sub *Term, rebuild func(*Term) *Term)) {
	if t.Var {
		return
	}
	fn(t, rebuild)
	for i := range t.Args {
		i := i
		positions(t.Args[i], func(r *Term) *Term {
			c := &Term{Fn: t.Fn, Args: append([]*Term(nil), t.Args...)}
			c.Args[i] = r
			return rebuild(c)
		}, fn)
	}
}

// Confluence computes all critical pairs (overlaps of a rule's left side
// with a non-variable subterm of another's, excluding the trivial root
// self-overlap) and joins each by normalization ("rewrite-confluence-
// check"). Requires termination first (Newman's lemma).
func (s System) Confluence() (int, error) {
	if _, err := s.Termination(); err != nil {
		return 0, err
	}
	pairs := 0
	for i, r1 := range s.Rules {
		for j, r2 := range s.Rules {
			l2, rr2 := rename(r2.L, "'"), rename(r2.R, "'")
			var err error
			positions(r1.L, func(t *Term) *Term { return t }, func(sub *Term, rebuild func(*Term) *Term) {
				if err != nil {
					return
				}
				if i == j && sub == r1.L {
					return
				}
				sb := subst{}
				if !unify(sub, l2, sb) {
					return
				}
				pairs++
				left := apply(r1.R, sb)
				right := apply(rebuild(rr2), sb)
				nl, e1 := s.Normalize(left)
				nr, e2 := s.Normalize(right)
				if e1 != nil || e2 != nil {
					err = domains.Diagnostic(DiagCode, r1.Span, "%s: normalizing a critical pair failed", s.Decl)
					return
				}
				if !equal(nl, nr) {
					err = domains.Diagnostic(DiagCode, r2.Span, "%s: the critical pair ⟨%s, %s⟩ of %s and %s does not join (%s vs %s)", s.Decl, left, right, r1.From, r2.From, nl, nr)
				}
			})
			if err != nil {
				return 0, err
			}
		}
	}
	return pairs, nil
}
