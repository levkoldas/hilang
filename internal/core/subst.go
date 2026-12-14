package core

import (
	"encoding/hex"
	"fmt"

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
			nc := &Case{Pattern: clonePattern(c.Pattern), Span: c.Span}
			if patternBinds(c.Pattern, name) {
				nc.Body = cloneTerm(c.Body)
			} else {
				nc.Body = s.term(c.Body, name)
			}
			for old, nw := range renames {
				nc.Body = substFreeName(nc.Body, old, nw)
			}
			cloned.Cases[i] = nc
		}
	}
	if t.Pattern != nil {
		cloned.Pattern = clonePattern(t.Pattern)
	}
	if t.Formula != nil {
		cloned.Formula = s.formula(t.Formula, name)
	}
	return &cloned
}

func substFreeName(t *Term, old, nw string) *Term {
	if t == nil {
		return nil
	}
	if t.Kind == KVar {
		if t.Name == old {
			c := *t
			c.Name = nw
			return &c
		}
		return cloneTerm(t)
	}
	c := *t
	c.Args = nil
	c.Binds = nil
	c.Type = substFreeName(t.Type, old, nw)
	name := old
	if len(t.Binds) != 0 {
		c.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			if b.Name == old {
				name = "\x00shadowed"
			}
			nb := *b
			nb.Type = substFreeName(b.Type, old, nw)
			c.Binds[i] = &nb
		}
	}
	if len(t.Args) != 0 {
		c.Args = make([]*Term, len(t.Args))
		for i, a := range t.Args {
			c.Args[i] = substFreeName(a, name, nw)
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

func (s *termSubstitution) linear(l *LinExpr, name string) *LinExpr {
	if l == nil {
		return nil
	}
	c := &LinExpr{Const: l.Const, Coeff: make(map[string]int64, len(l.Coeff))}
	for k, v := range l.Coeff {
		c.Coeff[k] = v
	}
	if coeff, ok := c.Coeff[name]; ok {
		delete(c.Coeff, name)
		if s.value == nil {
			// An argument outside the arithmetic fragment is an
			// uninterpreted atom named after its content.
			if s.value = termToLin(s.arg); s.value == nil {
				h := hash.Bytes([]byte(s.arg.String()))
				s.value = linAtom("$arg" + hex.EncodeToString(h[:6]))
			}
		}
		if addLinChecked(c, s.value, coeff) != nil {
			// Out of range: keep an uninterpreted stand-in instead.
			h := hash.Bytes([]byte(s.arg.String()))
			c.Coeff["$big"+hex.EncodeToString(h[:6])] = 1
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
