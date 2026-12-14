// Package cfi implements the control-flow-integrity passes of §21.5 on
// the module's real indirect calls. Defunctionalization (core.
// Defunctionalize) turns every first-class function into a constructor of
// the closure type Fn% and every call of an unknown function into a call
// of a dispatcher apply%k, which matches the closure's constructor and
// calls its body directly. The exact target set of each dispatch site is
// the set of closure constructors that can reach its closure argument:
// an Andersen-style inclusion analysis over the defunctionalized program
// (locals, parameters, results and constructor fields).
//
//   - cfi-derive computes the target set of every dispatch site;
//   - cfi-instrument reads the machine code the backend emits for x86-64
//     with indirect-branch tracking (CET IBT) and checks it against the
//     derivation: dispatch compiles to compare-and-branch on the closure
//     tag and direct calls, so no indirect call or jump remains, and every
//     function foreign code enters starts with endbr64.
package cfi

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Site is one dispatch through a closure.
type Site struct {
	Decl    string // the source function making the call
	Arity   int
	Span    ir.Span
	Targets []string // the closure constructors reaching it, sorted
}

// Program is the dispatch sites of a module.
type Program struct {
	Closures []string // every closure constructor
	Sites    []Site
	Lowered  core.ModuleData
}

const (
	applyPrefix = "apply%"
	closureType = "Fn%"
)

// Derive defunctionalizes the module and computes the target set of every
// dispatch site ("cfi-derive"); a module without closures has none.
func Derive(md core.ModuleData) (Program, error) {
	out, _, err := core.Defunctionalize(md)
	if err != nil {
		return Program{}, err
	}
	p := Program{Lowered: out}
	ctors := map[string]bool{}
	for _, d := range out.Decls {
		if d.Name == closureType {
			for _, c := range d.Ctors {
				ctors[c.Name] = true
				p.Closures = append(p.Closures, c.Name)
			}
		}
	}
	if len(ctors) == 0 {
		return p, nil
	}
	a := &andersen{pts: map[string]map[string]bool{}, ctors: ctors, fns: map[string]*core.Decl{}}
	for i := range out.Decls {
		a.fns[out.Decls[i].Name] = &out.Decls[i]
	}
	for a.changed = true; a.changed; {
		a.changed = false
		for i := range out.Decls {
			d := &out.Decls[i]
			if d.Body != nil {
				a.add("ret:"+d.Name, a.flow(d.Name, d.Body))
			}
		}
	}
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Body == nil || strings.HasPrefix(d.Name, applyPrefix) {
			continue
		}
		walk(d.Body, func(t *core.Term) {
			if t.Kind != core.KApp || len(t.Args) < 2 || t.Args[0].Kind != core.KVar || !strings.HasPrefix(t.Args[0].Name, applyPrefix) {
				return
			}
			targets := slices.Sorted(maps.Keys(a.flow(d.Name, t.Args[1])))
			p.Sites = append(p.Sites, Site{Decl: d.Name, Arity: len(t.Args) - 2, Span: t.Span, Targets: targets})
		})
	}
	return p, nil
}

func walk(t *core.Term, f func(*core.Term)) {
	if t == nil || t.IsType() {
		return
	}
	f(t)
	for _, a := range t.Args {
		walk(a, f)
	}
	for _, c := range t.Cases {
		walk(c.Body, f)
	}
}

// andersen is a flow-insensitive inclusion analysis: pts maps a node
// (fn.var, param:fn:i, ret:fn, field:ctor:i) to the closures it may hold.
type andersen struct {
	pts     map[string]map[string]bool
	ctors   map[string]bool
	fns     map[string]*core.Decl
	changed bool
}

func (a *andersen) add(node string, s map[string]bool) {
	if len(s) == 0 {
		return
	}
	m := a.pts[node]
	if m == nil {
		m = map[string]bool{}
		a.pts[node] = m
	}
	for c := range s {
		if !m[c] {
			m[c], a.changed = true, true
		}
	}
}

func union(sets ...map[string]bool) map[string]bool {
	out := map[string]bool{}
	for _, s := range sets {
		maps.Copy(out, s)
	}
	return out
}

// flow is the set of closures term t of function fn may evaluate to,
// adding the inclusions t's subterms induce.
func (a *andersen) flow(fn string, t *core.Term) map[string]bool {
	if t == nil || t.IsType() {
		return nil
	}
	switch t.Kind {
	case core.KVar:
		if a.ctors[t.Name] {
			return map[string]bool{t.Name: true}
		}
		if d := a.fns[t.Name]; d != nil && len(d.Params) == 0 {
			return a.pts["ret:"+t.Name]
		}
		return a.pts[fn+"."+t.Name]
	case core.KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			a.add(fn+"."+t.Binds[0].Name, a.flow(fn, t.Args[0]))
			return a.flow(fn, t.Args[1])
		}
	case core.KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			head := t.Args[0].Name
			args := t.Args[1:]
			if a.ctors[head] {
				for i, x := range args {
					a.add(fmt.Sprintf("field:%s:%d", head, i), a.flow(fn, x))
				}
				return map[string]bool{head: true}
			}
			if d := a.fns[head]; d != nil {
				for i, x := range args {
					if i < len(d.Params) {
						a.add(head+"."+d.Params[i].Name, a.flow(fn, x))
					} else {
						a.flow(fn, x)
					}
				}
				return a.pts["ret:"+head]
			}
			for _, x := range args {
				a.flow(fn, x)
			}
			return nil
		}
	case core.KMatch:
		if len(t.Args) == 0 {
			break
		}
		a.flow(fn, t.Args[0])
		var out []map[string]bool
		for _, c := range t.Cases {
			if c.Pattern != nil && c.Pattern.Kind == core.PatCtor {
				for i, sub := range c.Pattern.Args {
					if sub != nil && sub.Kind == core.PatVar {
						a.add(fn+"."+sub.Name, a.pts[fmt.Sprintf("field:%s:%d", c.Pattern.Name, i)])
					}
				}
			}
			out = append(out, a.flow(fn, c.Body))
		}
		return union(out...)
	case core.KIf:
		if len(t.Args) == 3 {
			a.flow(fn, t.Args[0])
			return union(a.flow(fn, t.Args[1]), a.flow(fn, t.Args[2]))
		}
	}
	var out []map[string]bool
	for _, x := range t.Args {
		out = append(out, a.flow(fn, x))
	}
	for _, c := range t.Cases {
		out = append(out, a.flow(fn, c.Body))
	}
	if t.Kind == core.KLam {
		return nil
	}
	return union(out...)
}

// Check is the guard a dispatch site needs.
type Check struct {
	Decl    string
	Targets []string
	Guard   string
}

// Guards chooses each site's guard: a single target is a direct call, two
// targets one tag compare, more a compare chain on the tag (the
// dispatcher's match); an empty set is unreachable dispatch.
func (p Program) Guards() []Check {
	out := make([]Check, 0, len(p.Sites))
	for _, s := range p.Sites {
		c := Check{Decl: s.Decl, Targets: s.Targets}
		switch len(s.Targets) {
		case 0:
			c.Guard = "unreachable"
		case 1:
			c.Guard = "direct"
		case 2:
			c.Guard = "compare"
		default:
			c.Guard = "tag-dispatch"
		}
		out = append(out, c)
	}
	return out
}
