// Package feature implements the software-product-line passes of §24.5:
// a feature model compiled to propositional logic, variability-aware
// type checking of every valid variant at once (presence-condition
// implication decided by SAT, as in TypeChef) over the module's real call
// graph, validation of a selected variant, and specialization.
//
// The typed trace of `Feature` operations (features are constructors of
// the module's data):
//
//	root(f)                              the root feature
//	feat(f, parent, kind)                kind: Mandatory, Optional, Alternative or Or
//	needs(a, b), excludes(a, b)          cross-tree constraints
//	code(fn, condition)                  fn's presence condition, a constructor tree
//	                                     Always | Has f | Not c | All c d | Any c d
//	select(features)                     the chosen variant (a std::list)
//
// A function without a presence condition is always present; the calls
// between functions are read from CORE.
package feature

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/sat"
	"hilang/internal/ir"
)

type Feature struct {
	Name, Parent, Kind string
}

// Cond is a presence condition.
type Cond struct {
	Op   string // always, has, not, all, any
	Feat string
	L, R *Cond
}

// Call is one call between functions.
type Call struct {
	From, To string
	Span     ir.Span
}

type Program struct {
	Decl     string
	Features []Feature
	Requires [][2]string
	Excludes [][2]string
	Presence map[string]*Cond
	Calls    []Call
	Selected []string
	HasSel   bool
	SelSpan  ir.Span
}

// DiagCode is the diagnostic code of the product-line checks.
const DiagCode = "domain-feature"

func ctorName(v domains.Value) (string, bool) {
	name := v.Name
	if i := strings.LastIndex(name, "::"); i >= 0 {
		name = name[i+2:]
	}
	return name, v.Kind == domains.VCtor
}

func cond(v domains.Value) (*Cond, bool) {
	name, ok := ctorName(v)
	if !ok {
		return nil, false
	}
	switch {
	case name == "Always" && len(v.Fields) == 0:
		return &Cond{Op: "always"}, true
	case name == "Has" && len(v.Fields) == 1:
		f, ok := ctorName(v.Fields[0])
		return &Cond{Op: "has", Feat: f}, ok && len(v.Fields[0].Fields) == 0
	case name == "Not" && len(v.Fields) == 1:
		c, ok := cond(v.Fields[0])
		return &Cond{Op: "not", L: c}, ok
	case (name == "All" || name == "Any") && len(v.Fields) == 2:
		l, ok1 := cond(v.Fields[0])
		r, ok2 := cond(v.Fields[1])
		return &Cond{Op: strings.ToLower(name), L: l, R: r}, ok1 && ok2
	}
	return nil, false
}

// Extract reads the product lines of the view; calls come from CORE.
func Extract(p *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range p.Traces {
		g := Program{Decl: t.Decl, Presence: map[string]*Cond{}}
		active := false
		for _, ev := range t.Events {
			vs := ev.Values
			names := func(n int) ([]string, error) {
				if len(vs) != n {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %d feature constructors", t.Decl, ev.Op, n)
				}
				var out []string
				for _, x := range vs {
					name, ok := ctorName(x)
					if !ok || len(x.Fields) != 0 {
						return nil, domains.Diagnostic(DiagCode, x.Span, "%s: %s takes constant constructors", t.Decl, ev.Op)
					}
					out = append(out, name)
				}
				return out, nil
			}
			switch ev.Op {
			case "root":
				n, err := names(1)
				if err != nil {
					return nil, err
				}
				g.Features = append(g.Features, Feature{Name: n[0]})
			case "feat":
				n, err := names(3)
				if err != nil {
					return nil, err
				}
				g.Features = append(g.Features, Feature{n[0], n[1], strings.ToLower(n[2])})
			case "needs", "excludes":
				n, err := names(2)
				if err != nil {
					return nil, err
				}
				if ev.Op == "needs" {
					g.Requires = append(g.Requires, [2]string{n[0], n[1]})
				} else {
					g.Excludes = append(g.Excludes, [2]string{n[0], n[1]})
				}
			case "code":
				if len(vs) != 2 || vs[0].Kind != domains.VGlobal {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: code takes a function and its presence condition", t.Decl)
				}
				c, ok := cond(vs[1])
				if !ok {
					return nil, domains.Diagnostic(DiagCode, vs[1].Span, "%s: a presence condition is Always, Has f, Not, All or Any", t.Decl)
				}
				g.Presence[vs[0].Name] = c
			case "select":
				if len(vs) != 1 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: select takes a list of features", t.Decl)
				}
				for x := vs[0]; ; x = x.Fields[1] {
					name, ok := ctorName(x)
					if !ok {
						return nil, domains.Diagnostic(DiagCode, vs[0].Span, "%s: select takes a constant list of features", t.Decl)
					}
					if name == "Nil" {
						break
					}
					f, ok := ctorName(x.Fields[0])
					if name != "Cons" || !ok {
						return nil, domains.Diagnostic(DiagCode, vs[0].Span, "%s: select takes a constant list of features", t.Decl)
					}
					g.Selected = append(g.Selected, f)
				}
				g.HasSel, g.SelSpan = true, ev.Span
			default:
				continue
			}
			active = true
		}
		if !active {
			continue
		}
		for fn := range g.Presence {
			d := p.Decl(fn)
			walk(d.Body, func(x *core.Term) {
				if x.Kind == core.KVar && x.Name != fn && p.Decl(x.Name) != nil && p.Decl(x.Name).Kind == "fn" {
					g.Calls = append(g.Calls, Call{From: fn, To: x.Name, Span: x.Span})
				}
			})
		}
		sort.Slice(g.Calls, func(i, j int) bool { return g.Calls[i].From+" "+g.Calls[i].To < g.Calls[j].From+" "+g.Calls[j].To })
		out = append(out, g)
	}
	return out, nil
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

// cnf builds clauses for the feature model plus Tseitin encodings of
// presence conditions.
type cnf struct {
	f    *sat.Formula
	vars map[string]int
}

func (c *cnf) v(name string) int {
	if x, ok := c.vars[name]; ok {
		return x
	}
	x := c.f.NewVar()
	c.vars[name] = x
	return x
}

// expr encodes a presence condition with Tseitin variables and returns
// the literal standing for it.
func (c *cnf) expr(x *Cond) int {
	switch x.Op {
	case "always":
		t := c.v("$true")
		c.f.Add(t)
		return t
	case "has":
		return c.v(x.Feat)
	case "not":
		return -c.expr(x.L)
	}
	a, b := c.expr(x.L), c.expr(x.R)
	z := c.f.NewVar()
	if x.Op == "all" { // z ↔ a ∧ b
		c.f.Add(-z, a)
		c.f.Add(-z, b)
		c.f.Add(z, -a, -b)
	} else { // z ↔ a ∨ b
		c.f.Add(z, -a)
		c.f.Add(z, -b)
		c.f.Add(-z, a, b)
	}
	return z
}

// model encodes the feature model (Batory 2005): root selected; child →
// parent; mandatory child ↔ parent; alternative group: parent → exactly
// one child; or group: parent → at least one child; cross-tree
// constraints.
func (g Program) model() (*cnf, error) {
	c := &cnf{f: &sat.Formula{}, vars: map[string]int{}}
	groups := map[string]map[string][]int{}
	for _, f := range g.Features {
		x := c.v(f.Name)
		if f.Parent == "" && f.Kind == "" {
			c.f.Add(x)
			continue
		}
		p := c.v(f.Parent)
		c.f.Add(-x, p)
		switch f.Kind {
		case "mandatory":
			c.f.Add(-p, x)
		case "optional":
		case "alternative", "or":
			if groups[f.Parent] == nil {
				groups[f.Parent] = map[string][]int{}
			}
			groups[f.Parent][f.Kind] = append(groups[f.Parent][f.Kind], x)
		default:
			return nil, fmt.Errorf("feature: %s: unknown kind %q for %s", g.Decl, f.Kind, f.Name)
		}
	}
	var parents []string
	for p := range groups {
		parents = append(parents, p)
	}
	sort.Strings(parents)
	for _, p := range parents {
		for kind, xs := range groups[p] {
			c.f.Add(append([]int{-c.v(p)}, xs...)...)
			if kind == "alternative" {
				c.f.AtMostOne(xs)
			}
		}
	}
	for _, r := range g.Requires {
		c.f.Add(-c.v(r[0]), c.v(r[1]))
	}
	for _, e := range g.Excludes {
		c.f.Add(-c.v(e[0]), -c.v(e[1]))
	}
	return c, nil
}

func (g Program) presence(fn string) *Cond {
	if pc, ok := g.Presence[fn]; ok {
		return pc
	}
	return &Cond{Op: "always"}
}

// TypeCheck checks all valid variants at once ("feature-typecheck"):
// for each call caller → callee, FM ∧ pc(caller) ∧ ¬pc(callee) must be
// unsatisfiable — no valid variant includes the call without the callee.
// The model itself must be satisfiable.
func (g Program) TypeCheck() (int, error) {
	c, err := g.model()
	if err != nil {
		return 0, err
	}
	if _, ok := c.f.Solve(); !ok {
		return 0, fmt.Errorf("feature: %s: the feature model has no valid variant", g.Decl)
	}
	for _, call := range g.Calls {
		q, err := g.model()
		if err != nil {
			return 0, err
		}
		a := q.expr(g.presence(call.From))
		b := q.expr(g.presence(call.To))
		q.f.Add(a)
		q.f.Add(-b)
		if model, ok := q.f.Solve(); ok {
			var on []string
			for _, f := range g.Features {
				if model[q.vars[f.Name]] {
					on = append(on, f.Name)
				}
			}
			return 0, domains.Diagnostic(DiagCode, call.Span, "%s: variant {%s} has %s calling %s, which it does not contain", g.Decl, strings.Join(on, " "), call.From, call.To)
		}
	}
	return len(g.Calls), nil
}

// CheckVariant proves the selected configuration is a member of the
// product line ("feature-variant-check").
func (g Program) CheckVariant() error {
	c, err := g.model()
	if err != nil {
		return err
	}
	on := map[string]bool{}
	for _, f := range g.Selected {
		on[f] = true
	}
	for _, f := range g.Features {
		if on[f.Name] {
			c.f.Add(c.v(f.Name))
		} else {
			c.f.Add(-c.v(f.Name))
		}
	}
	for f := range on {
		if _, ok := c.vars[f]; !ok {
			return domains.Diagnostic(DiagCode, g.SelSpan, "%s: selected unknown feature %s", g.Decl, f)
		}
	}
	if _, ok := c.f.Solve(); !ok {
		return domains.Diagnostic(DiagCode, g.SelSpan, "%s: selection %v violates the feature model", g.Decl, g.Selected)
	}
	return nil
}

// Specialize keeps exactly the functions whose presence condition holds
// under the selection ("feature-specialize").
func (g Program) Specialize() ([]string, []string, error) {
	if err := g.CheckVariant(); err != nil {
		return nil, nil, err
	}
	var kept, removed []string
	var fns []string
	for fn := range g.Presence {
		fns = append(fns, fn)
	}
	sort.Strings(fns)
	for _, fn := range fns {
		c := &cnf{f: &sat.Formula{}, vars: map[string]int{}}
		x := c.expr(g.presence(fn))
		on := map[string]bool{}
		for _, f := range g.Selected {
			on[f] = true
		}
		for _, f := range g.Features {
			if on[f.Name] {
				c.f.Add(c.v(f.Name))
			} else {
				c.f.Add(-c.v(f.Name))
			}
		}
		c.f.Add(x)
		if _, ok := c.f.Solve(); ok {
			kept = append(kept, fn)
		} else {
			removed = append(removed, fn)
		}
	}
	return kept, removed, nil
}
