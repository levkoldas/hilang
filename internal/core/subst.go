package core

import (
	"encoding/hex"
	"fmt"
	"strings"

	"hilang/internal/hash"
)

// freeNames collects the free variable names of a term.
func freeNames(t *Term, out map[string]bool) {
	s := freeNameScan{out: out, bound: make(map[string]int)}
	s.walk(t)
}

type freeNameScan struct {
	out   map[string]bool
	bound map[string]int // depth counts preserve shadowing and repeated pattern names
	// term, when set, sees every term with the names bound around it.
	term func(t *Term, bound map[string]int)
}

func (s *freeNameScan) add(name string) {
	if s.bound[name] == 0 {
		s.out[name] = true
	}
}

func (s *freeNameScan) shift(name string, delta int) {
	if n := s.bound[name] + delta; n != 0 {
		s.bound[name] = n
	} else {
		delete(s.bound, name)
	}
}

func (s *freeNameScan) pattern(p *Pattern, delta int) {
	if p == nil {
		return
	}
	if p.Kind == PatVar {
		s.shift(p.Name, delta)
	}
	for _, a := range p.Args {
		s.pattern(a, delta)
	}
}

func (s *freeNameScan) walk(t *Term) {
	if t == nil {
		return
	}
	if s.term != nil {
		s.term(t, s.bound)
	}
	switch t.Kind {
	case KVar:
		s.add(t.Name)
	case KLet, KPi, KSigma, KLam, KNewRegion, KBorrow:
		for _, b := range t.Binds {
			s.walk(b.Type)
		}
		args := t.Args
		if t.Kind == KLet && len(args) > 0 {
			// The value is outside the let binder's scope.
			s.walk(args[0])
			args = args[1:]
		}
		for _, b := range t.Binds {
			s.shift(b.Name, 1)
		}
		for _, a := range args {
			s.walk(a)
		}
		for _, b := range t.Binds {
			s.shift(b.Name, -1)
		}
	case KMatch:
		s.walk(t.Args[0])
		for _, c := range t.Cases {
			s.pattern(c.Pattern, 1)
			s.walk(c.Body)
			s.pattern(c.Pattern, -1)
		}
	default:
		for _, a := range t.Args {
			s.walk(a)
		}
		s.walk(t.Type)
	}
	s.formula(t.Formula)
}

func (s *freeNameScan) formula(f *Formula) {
	if f == nil {
		return
	}
	for _, e := range [2]*LinExpr{f.Left, f.Right} {
		if e != nil {
			for name := range e.Coeff {
				s.add(name)
			}
		}
	}
	for _, a := range f.Args {
		s.formula(a)
	}
}

func patternNames(p *Pattern) map[string]bool {
	out := map[string]bool{}
	var walk func(*Pattern)
	walk = func(q *Pattern) {
		if q == nil {
			return
		}
		if q.Kind == PatVar {
			out[q.Name] = true
		}
		for _, a := range q.Args {
			walk(a)
		}
	}
	walk(p)
	return out
}

func patternBinds(p *Pattern, name string) bool {
	if p == nil {
		return false
	}
	if p.Kind == PatVar && p.Name == name {
		return true
	}
	for _, a := range p.Args {
		if patternBinds(a, name) {
			return true
		}
	}
	return false
}

// substTerm replaces free occurrences of name by arg, avoiding capture.
func substTerm(t *Term, name string, arg *Term) *Term {
	s := termSubstitution{arg: arg}
	if t != nil && t.Kind != KVar {
		s.free = make(map[string]bool)
	}
	return s.term(t, name)
}

// substTermLin is substTerm where the refinement formulas see arg as the
// arithmetic term lin (an application atom, say).
func substTermLin(t *Term, name string, arg *Term, lin *LinExpr) *Term {
	s := termSubstitution{arg: arg, value: lin}
	if t != nil && t.Kind != KVar {
		s.free = make(map[string]bool)
	}
	return s.term(t, name)
}

// Renaming and refinement substitution use facts about the same argument
// even when the name being replaced changes under a binder.
type termSubstitution struct {
	arg       *Term
	free      map[string]bool
	freeReady bool
	value     *LinExpr
}

func (s *termSubstitution) term(t *Term, name string) *Term {
	if t == nil {
		return nil
	}
	if t.Kind == KVar {
		if t.Name == name {
			return cloneTerm(s.arg)
		}
		return cloneTerm(t)
	}
	cloned := *t
	cloned.Args = nil
	cloned.Binds = nil
	cloned.Cases = nil
	cloned.Type = s.term(t.Type, name)

	var renames map[string]string
	substName := name
	if len(t.Binds) != 0 {
		if !s.freeReady {
			freeNames(s.arg, s.free)
			s.freeReady = true
		}
		for _, b := range t.Binds {
			if b.Name == name {
				substName = "\x00shadowed"
			}
			if s.free[b.Name] {
				if renames == nil {
					renames = make(map[string]string)
				}
				renames[b.Name] = freshName(b.Name, s.free, renames)
			}
		}
		cloned.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			nb := *b
			nb.Type = s.term(b.Type, name)
			if r, ok := renames[b.Name]; ok {
				nb.Name = r
			}
			cloned.Binds[i] = &nb
		}
	}
	if len(t.Args) != 0 {
		cloned.Args = make([]*Term, len(t.Args))
		for i, a := range t.Args {
			if t.Kind == KLet && i == 0 {
				// A let's value is outside its binder's scope.
				cloned.Args[i] = s.term(a, name)
				continue
			}
			v := s.term(a, substName)
			for old, nw := range renames {
				v = substFreeName(v, old, nw)
			}
			cloned.Args[i] = v
		}
	}
	if len(t.Cases) != 0 {
		cloned.Cases = make([]*Case, len(t.Cases))
		for i, c := range t.Cases {
			pat, body := c.Pattern, c.Body
			if patternBinds(pat, name) {
				body = cloneTerm(body)
			} else {
				// A pattern variable the argument mentions is renamed
				// apart, or it would capture the argument's.
				if !s.freeReady {
					freeNames(s.arg, s.free)
					s.freeReady = true
				}
				for v := range patternNames(pat) {
					if s.free[v] {
						nw := freshName(v, s.free, nil)
						pat, body = renamePatVar(pat, v, nw), substFreeName(body, v, nw)
					}
				}
				body = s.term(body, name)
			}
			for old, nw := range renames {
				body = substFreeName(body, old, nw)
			}
			cloned.Cases[i] = &Case{Pattern: clonePattern(pat), Body: body, Span: c.Span}
		}
	}
	if t.Pattern != nil {
		cloned.Pattern = clonePattern(t.Pattern)
	}
	if t.Formula != nil {
		f, fname := t.Formula, name
		if t.Kind == KRefine && t.Name != "" {
			// A refinement binds its value's name in its formula: it
			// shadows name, and is renamed apart from the argument's.
			if !s.freeReady {
				freeNames(s.arg, s.free)
				s.freeReady = true
			}
			switch {
			case t.Name == name:
				fname = "\x00shadowed"
			case s.free[t.Name]:
				nw := freshName(t.Name, s.free, nil)
				f = renameFormula(f, map[string]string{t.Name: nw}, nil)
				cloned.Name = nw
			}
		}
		cloned.Formula = s.formula(f, fname)
	}
	return &cloned
}

// substFreeName renames the free variable old of t to nw, which t does
// not mention. A binder that rebinds old ends its scope; a let's value is
// outside its binder's.
func substFreeName(t *Term, old, nw string) *Term {
	if t == nil {
		return nil
	}
	c := *t
	if t.Kind == KVar {
		if t.Name == old {
			c.Name = nw
		}
		return &c
	}
	ren := map[string]string{old: nw}
	c.Type = substFreeName(t.Type, old, nw)
	if t.Formula != nil && !(t.Kind == KRefine && t.Name == old) {
		c.Formula = renameFormula(t.Formula, ren, nil)
	}
	c.Proof = renameProof(t.Proof, ren, nil)
	shadowed := false
	if len(t.Binds) > 0 {
		c.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			nb := *b
			if !shadowed {
				nb.Type = substFreeName(b.Type, old, nw)
			}
			c.Binds[i] = &nb
			shadowed = shadowed || b.Name == old
		}
	}
	if len(t.Args) > 0 {
		c.Args = make([]*Term, len(t.Args))
		for i, a := range t.Args {
			if shadowed && !(t.Kind == KLet && i == 0) {
				c.Args[i] = a
				continue
			}
			c.Args[i] = substFreeName(a, old, nw)
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = make([]*Case, len(t.Cases))
		for i, cs := range t.Cases {
			nc := *cs
			if !shadowed && !patternBinds(cs.Pattern, old) {
				nc.Body = substFreeName(cs.Body, old, nw)
			}
			c.Cases[i] = &nc
		}
	}
	return &c
}

// renamePatVar renames the pattern variable old of p to nw.
func renamePatVar(p *Pattern, old, nw string) *Pattern {
	if p == nil {
		return nil
	}
	c := *p
	if p.Kind == PatVar && p.Name == old {
		c.Name = nw
	}
	if len(p.Args) > 0 {
		c.Args = make([]*Pattern, len(p.Args))
		for i, a := range p.Args {
			c.Args[i] = renamePatVar(a, old, nw)
		}
	}
	return &c
}

func freshName(base string, avoid map[string]bool, extra map[string]string) string {
	for i := 1; ; i++ {
		candidate := fmt.Sprintf("%s_%d", base, i)
		if !avoid[candidate] {
			used := false
			for _, v := range extra {
				if v == candidate {
					used = true
				}
			}
			if !used {
				return candidate
			}
		}
	}
}

func (s *termSubstitution) formula(f *Formula, name string) *Formula {
	if f == nil {
		return nil
	}
	c := *f
	c.Args = nil
	c.Left = s.linear(f.Left, name)
	c.Right = s.linear(f.Right, name)
	if len(f.Args) != 0 {
		c.Args = make([]*Formula, len(f.Args))
		for i, a := range f.Args {
			c.Args[i] = s.formula(a, name)
		}
	}
	return &c
}

// linear substitutes the argument for name in l: as an atom and inside the
// application atoms that mention it (string_len(t) at t := u is
// string_len(u)).
func (s *termSubstitution) linear(l *LinExpr, name string) *LinExpr {
	if l == nil {
		return nil
	}
	c := &LinExpr{Const: l.Const, Coeff: make(map[string]int64, len(l.Coeff))}
	for k, v := range l.Coeff {
		if k != name && !atomMentions(k, name) {
			c.Coeff[k] += v
			continue
		}
		if s.value == nil {
			// An argument outside the arithmetic fragment is an
			// uninterpreted atom named after its content.
			if s.value = termToLin(s.arg); s.value == nil {
				h := hash.Bytes([]byte(s.arg.String()))
				s.value = linAtom("$arg" + hex.EncodeToString(h[:6]))
			}
		}
		r, err := substKey(k, map[string]*LinExpr{name: s.value})
		if err == nil {
			err = addLinChecked(c, r, v)
		}
		if err != nil {
			// Out of range: keep an uninterpreted stand-in instead.
			h := hash.Bytes([]byte(s.arg.String() + "\x00" + k))
			c.Coeff["$big"+hex.EncodeToString(h[:6])] += v
		}
	}
	if len(l.Terms) != 0 {
		c.Terms = make([]*Term, len(l.Terms))
		for i, t := range l.Terms {
			c.Terms[i] = s.term(t, name)
		}
	}
	return c
}

// atomMentions reports whether the variable name occurs in the atom key
// (in a monomial factor or an application's arguments).
func atomMentions(key, name string) bool {
	if !strings.Contains(key, name) {
		return false
	}
	vars := map[string]bool{}
	atomVars(key, vars)
	return vars[name]
}

func cloneTerm(t *Term) *Term {
	if t == nil {
		return nil
	}
	c := cloneTermNode(t)
	for i, a := range t.Args {
		c.Args[i] = cloneTerm(a)
	}
	for i, cs := range t.Cases {
		c.Cases[i].Body = cloneTerm(cs.Body)
	}
	return c
}

// cloneTermNode copies a node and its metadata, leaving the expression
// child slots for the caller to fill just once.
func cloneTermNode(t *Term) *Term {
	c := *t
	c.Args = make([]*Term, len(t.Args))
	c.Binds = make([]*Binding, 0, len(t.Binds))
	for _, b := range t.Binds {
		nb := *b
		nb.Type = cloneTerm(b.Type)
		c.Binds = append(c.Binds, &nb)
	}
	c.Cases = make([]*Case, len(t.Cases))
	for i, cs := range t.Cases {
		c.Cases[i] = &Case{Pattern: clonePattern(cs.Pattern), Span: cs.Span}
	}
	c.Type = cloneTerm(t.Type)
	c.Pattern = clonePattern(t.Pattern)
	c.Formula = cloneFormula(t.Formula)
	return &c
}

// CloneTerm returns a deep copy of a CORE term for compiler-generated workers.
func CloneTerm(t *Term) *Term { return cloneTerm(t) }

func clonePattern(p *Pattern) *Pattern {
	if p == nil {
		return nil
	}
	c := *p
	c.Args = make([]*Pattern, 0, len(p.Args))
	for _, a := range p.Args {
		c.Args = append(c.Args, clonePattern(a))
	}
	return &c
}

func cloneFormula(f *Formula) *Formula {
	if f == nil {
		return nil
	}
	c := *f
	c.Args = nil
	c.Left = cloneLin(f.Left)
	c.Right = cloneLin(f.Right)
	for _, a := range f.Args {
		c.Args = append(c.Args, cloneFormula(a))
	}
	return &c
}

func cloneLin(l *LinExpr) *LinExpr {
	if l == nil {
		return nil
	}
	c := &LinExpr{Const: l.Const, Coeff: make(map[string]int64, len(l.Coeff))}
	for k, v := range l.Coeff {
		c.Coeff[k] = v
	}
	return c
}
