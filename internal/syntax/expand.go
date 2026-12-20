package syntax

import (
	"fmt"
	"strconv"
)

// Expand performs hygienic macro expansion over f and removes the macro
// declarations. A use `m a₁ … aₙ` of `macro m (p₁ : T₁) … (pₙ : Tₙ) =
// template` is replaced by the template instantiated at the arguments:
//
//   - a parameter of type `Expr` is syntax: each of its occurrences (or
//     `unquote p`) is spliced with the argument expression;
//   - a parameter of any other type T is a value: the expansion is
//     `let p' = (aᵢ as T) in …`, so the argument is checked against T and
//     evaluated once, before the template, in argument order.
//
// A template written `quote { e }` is e. Macros are used in every
// expression of a declaration: its body, contract terms and method
// clauses.
//
// imported holds the macros of the modules f imports, under the names f
// may use them by (ModuleMacros); f's own macros shadow them.
//
// Hygiene (Kohlbecker et al., "Hygienic Macro Expansion", LFP 1986):
// every binder the template introduces (let, λ, match-pattern, borrow and
// region names, and value parameters) is renamed to a fresh name
// containing '%', which no source identifier can spell, so template
// binders never capture variables in the arguments. In the other
// direction, a free identifier of the template means the definition-site
// (top-level) name: an imported macro's references to its own module's
// declarations are qualified by that module's path, and if the expansion
// site binds an unqualified free name locally, the use is rejected rather
// than silently captured.
//
// Source spans are preserved: spliced arguments keep their own spans and
// template nodes keep the spans of the macro definition. Expansion
// repeats until no macro use remains, failing on recursive macros after
// a fixed depth.
func Expand(f *File, imported map[string]Macro) error {
	macros := make(map[string]Macro, len(imported))
	for name, m := range imported {
		macros[name] = m
	}
	own := map[string]bool{}
	var rest []Decl
	for i := range f.Decls {
		d := &f.Decls[i]
		if d.Kind != DeclMacro {
			rest = append(rest, *d)
			continue
		}
		if own[d.Name] {
			return errorAt(f, d.Span, "macro "+d.Name+" is declared twice")
		}
		for _, b := range d.Binders {
			if b.Kind != BinderExplicit || b.Type == nil {
				return errorAt(f, b.Span, "macro "+d.Name+": a parameter is explicit, (p : Expr) or (p : T)")
			}
		}
		own[d.Name] = true
		macros[d.Name] = Macro{Decl: d}
	}
	if len(macros) == 0 {
		return nil
	}
	x := &expander{macros: macros, ctors: constructorNames(f.Decls), file: f}
	for i := range rest {
		if err := x.decl(&rest[i]); err != nil {
			return err
		}
	}
	f.Decls = rest
	return nil
}

// Macro is a macro as an expansion site sees it. Module and Own are set
// for an imported macro: the module that declares it and that module's
// top-level names, which the template's free references mean.
type Macro struct {
	Decl   *Decl
	Module string
	Own    map[string]bool
}

// ModuleMacros returns the macros f declares, as its importers see them.
func ModuleMacros(f *File) []Macro {
	var own map[string]bool
	var out []Macro
	for i := range f.Decls {
		d := &f.Decls[i]
		if d.Kind != DeclMacro {
			continue
		}
		if own == nil {
			own = topLevelNames(f.Decls)
		}
		out = append(out, Macro{Decl: d, Module: f.Module, Own: own})
	}
	return out
}

// topLevelNames are the names a module's declarations introduce at top
// level: declarations, constructors, class methods and macros — the names
// an importer reaches as `path::name`.
func topLevelNames(decls []Decl) map[string]bool {
	out := map[string]bool{}
	for _, d := range decls {
		if d.Kind == DeclImport || d.Name == "" {
			continue
		}
		out[d.Name] = true
		for _, c := range d.Ctors {
			out[c.Name] = true
		}
		if d.Kind == DeclClass {
			for _, fl := range d.Fields {
				out[fl.Name] = true
			}
		}
	}
	return out
}

func constructorNames(decls []Decl) map[string]bool {
	out := map[string]bool{}
	for _, d := range decls {
		for _, c := range d.Ctors {
			out[c.Name] = true
		}
	}
	return out
}

// isSyntaxParam reports whether a macro parameter is spliced as syntax
// (`(p : Expr)`) rather than bound as a value.
func isSyntaxParam(b Binder) bool {
	return b.Type != nil && b.Type.Kind == TypeName && b.Type.Name == "Expr" && len(b.Type.Args) == 0
}

type expander struct {
	macros map[string]Macro
	ctors  map[string]bool
	file   *File
	fresh  int
}

const maxExpansionDepth = 64

func (x *expander) fail(e *Expr, format string, args ...any) error {
	return errorAt(x.file, e.Span, fmt.Sprintf(format, args...))
}

// decl expands the macro uses of a declaration: its binders scope over
// its expressions, and a method clause's patterns over its body.
func (x *expander) decl(d *Decl) error {
	bound := make(map[string]bool, len(d.Binders))
	for _, b := range d.Binders {
		bound[b.Name] = true
	}
	var err error
	if d.Body, err = x.expr(d.Body, bound, 0); err != nil {
		return err
	}
	for c := range d.Contracts {
		if d.Contracts[c].Term, err = x.expr(d.Contracts[c].Term, bound, 0); err != nil {
			return err
		}
	}
	for c := range d.Clauses {
		scope := bound
		if pats := d.Clauses[c].Patterns; len(pats) > 0 {
			scope = make(map[string]bool, len(bound))
			for k := range bound {
				scope[k] = true
			}
			for _, p := range pats {
				for _, n := range x.patternVars(p) {
					scope[n] = true
				}
			}
		}
		if d.Clauses[c].Body, err = x.expr(d.Clauses[c].Body, scope, 0); err != nil {
			return err
		}
	}
	return nil
}

// expr expands macro uses in e; bound holds the locally bound names at e.
func (x *expander) expr(e *Expr, bound map[string]bool, depth int) (*Expr, error) {
	if e == nil {
		return nil, nil
	}
	if depth > maxExpansionDepth {
		return nil, x.fail(e, "macro expansion exceeds depth %d (recursive macro?)", maxExpansionDepth)
	}
	// A macro use: `m a…` or a parameterless `m`.
	if name, args, ok := x.use(e, bound); ok {
		m := x.macros[name]
		inst, err := x.instantiate(e, &m, args, bound)
		if err != nil {
			return nil, err
		}
		return x.expr(inst, bound, depth+1)
	}
	c := *e
	var err error
	sub := func(p **Expr, scope map[string]bool) {
		if err == nil && *p != nil {
			*p, err = x.expr(*p, scope, depth)
		}
	}
	with := func(names ...string) map[string]bool {
		inner := make(map[string]bool, len(bound)+len(names))
		for k := range bound {
			inner[k] = true
		}
		for _, n := range names {
			inner[n] = true
		}
		return inner
	}
	switch e.Kind {
	case ExprLet:
		sub(&c.Value, bound)
		sub(&c.Body, with(e.Name))
		return &c, err
	case ExprLambda:
		var names []string
		for _, b := range e.Binders {
			names = append(names, b.Name)
		}
		sub(&c.Body, with(names...))
		return &c, err
	case ExprBorrow, ExprRegion:
		sub(&c.Value, bound)
		sub(&c.Body, with(e.Name))
		return &c, err
	case ExprBlock:
		// A let or bind statement scopes over the statements after it.
		scope := bound
		c.Args = make([]*Expr, len(e.Args))
		for i, s := range e.Args {
			if isBindingStmt(s) {
				st := *s
				if err == nil {
					st.Value, err = x.expr(s.Value, scope, depth)
				}
				c.Args[i] = &st
				bound = scope
				scope = with(s.Name)
				continue
			}
			if err == nil {
				c.Args[i], err = x.expr(s, scope, depth)
			}
		}
		return &c, err
	}
	sub(&c.Fn, bound)
	sub(&c.Value, bound)
	sub(&c.Body, bound)
	sub(&c.Then, bound)
	sub(&c.Else, bound)
	sub(&c.Scrut, bound)
	if len(e.Args) > 0 {
		c.Args = make([]*Expr, len(e.Args))
		for i, a := range e.Args {
			if err == nil {
				c.Args[i], err = x.expr(a, bound, depth)
			}
		}
	}
	if len(e.Cases) > 0 {
		c.Cases = make([]MatchCase, len(e.Cases))
		for i, cs := range e.Cases {
			c.Cases[i] = cs
			var names []string
			for _, p := range cs.Patterns {
				names = append(names, x.patternVars(p)...)
			}
			if err == nil {
				c.Cases[i].Body, err = x.expr(cs.Body, with(names...), depth)
			}
		}
	}
	return &c, err
}

// use recognizes a macro use not shadowed by a local binding.
func (x *expander) use(e *Expr, bound map[string]bool) (string, []*Expr, bool) {
	switch e.Kind {
	case ExprIdent:
		if m, ok := x.macros[e.Name]; ok && !bound[e.Name] && len(m.Decl.Binders) == 0 {
			return e.Name, nil, true
		}
	case ExprApp:
		if e.Fn != nil && e.Fn.Kind == ExprIdent {
			if _, ok := x.macros[e.Fn.Name]; ok && !bound[e.Fn.Name] {
				return e.Fn.Name, e.Args, true
			}
		}
	}
	return "", nil, false
}

func (x *expander) patternVars(p Pattern) []string {
	var out []string
	switch p.Kind {
	case PatternIdent:
		if !x.ctors[p.Name] {
			out = append(out, p.Name)
		}
	}
	for _, a := range p.Args {
		out = append(out, x.patternVars(a)...)
	}
	return out
}

// instantiate builds one expansion of m at use: the template with the
// syntax parameters spliced, under a let per value parameter.
func (x *expander) instantiate(use *Expr, m *Macro, args []*Expr, site map[string]bool) (*Expr, error) {
	d := m.Decl
	if len(args) != len(d.Binders) {
		return nil, x.fail(use, "macro %s takes %d arguments, given %d", d.Name, len(d.Binders), len(args))
	}
	x.fresh++
	suffix := "%" + strconv.Itoa(x.fresh)
	params := map[string]*Expr{}
	values := map[string]string{}
	for i, b := range d.Binders {
		if isSyntaxParam(b) {
			params[b.Name] = args[i]
		} else {
			values[b.Name] = b.Name + suffix
		}
	}
	template := d.Body
	if template.Kind == ExprQuote {
		template = template.Body
	}
	out, err := x.copyTemplate(template, params, values, site, m, suffix)
	if err != nil {
		return nil, err
	}
	for i := len(d.Binders) - 1; i >= 0; i-- {
		b := d.Binders[i]
		if isSyntaxParam(b) {
			continue
		}
		arg := &Expr{Kind: ExprAs, Value: args[i], Type: b.Type, Span: args[i].Span}
		out = &Expr{Kind: ExprLet, Name: values[b.Name], Mult: b.Mult, Value: arg, Body: out, Span: use.Span}
	}
	return out, nil
}

// copyTemplate copies a template, splicing parameters, renaming template
// binders with suffix, qualifying an imported macro's references to its
// own module, and rejecting free template names the site binds.
func (x *expander) copyTemplate(t *Expr, params map[string]*Expr, renamed map[string]string, site map[string]bool, m *Macro, suffix string) (*Expr, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case ExprUnquote:
		if t.Body == nil || t.Body.Kind != ExprIdent || params[t.Body.Name] == nil {
			return nil, x.fail(t, "macro %s: unquote must name a parameter of type Expr", m.Decl.Name)
		}
		return params[t.Body.Name], nil
	case ExprIdent:
		if n, ok := renamed[t.Name]; ok {
			c := *t
			c.Name = n
			return &c, nil
		}
		if a, ok := params[t.Name]; ok {
			return a, nil
		}
		c := *t
		if m.Own[t.Name] {
			c.Name = m.Module + "::" + t.Name
			return &c, nil
		}
		if site[t.Name] {
			return nil, x.fail(t, "macro %s refers to %s, which the expansion site binds locally (it would be captured)", m.Decl.Name, t.Name)
		}
		return &c, nil
	case ExprQuote:
		return nil, x.fail(t, "macro %s: nested quote", m.Decl.Name)
	}
	c := *t
	// scope is the renaming inside the binding construct being copied;
	// cloneScope starts it from the enclosing renaming before rename adds
	// the construct's own binders.
	scope := renamed
	rename := func(name string) string {
		scope[name] = name + suffix
		return name + suffix
	}
	cloneScope := func() {
		next := make(map[string]string, len(renamed)+2)
		for k, v := range renamed {
			next[k] = v
		}
		scope = next
	}
	var err error
	cp := func(e *Expr, sc map[string]string) *Expr {
		if err != nil || e == nil {
			return e
		}
		var out *Expr
		out, err = x.copyTemplate(e, params, sc, site, m, suffix)
		return out
	}
	switch t.Kind {
	case ExprLet, ExprBorrow, ExprRegion:
		c.Value = cp(t.Value, renamed)
		cloneScope()
		c.Name = rename(t.Name)
		c.Body = cp(t.Body, scope)
		return &c, err
	case ExprLambda:
		cloneScope()
		c.Binders = make([]Binder, len(t.Binders))
		for i, b := range t.Binders {
			b.Name = rename(b.Name)
			c.Binders[i] = b
		}
		c.Body = cp(t.Body, scope)
		return &c, err
	case ExprBlock:
		// Each let or bind statement renames its binder for the
		// statements after it.
		c.Args = make([]*Expr, len(t.Args))
		for i, s := range t.Args {
			if isBindingStmt(s) {
				st := *s
				st.Value = cp(s.Value, scope)
				cloneScope()
				st.Name = rename(s.Name)
				renamed = scope
				c.Args[i] = &st
				continue
			}
			c.Args[i] = cp(s, scope)
		}
		return &c, err
	}
	c.Fn = cp(t.Fn, renamed)
	c.Value = cp(t.Value, renamed)
	c.Body = cp(t.Body, renamed)
	c.Then = cp(t.Then, renamed)
	c.Else = cp(t.Else, renamed)
	c.Scrut = cp(t.Scrut, renamed)
	if len(t.Args) > 0 {
		c.Args = make([]*Expr, len(t.Args))
		for i, a := range t.Args {
			c.Args[i] = cp(a, renamed)
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = make([]MatchCase, len(t.Cases))
		for i, cs := range t.Cases {
			cloneScope()
			pats := make([]Pattern, len(cs.Patterns))
			for j, p := range cs.Patterns {
				pats[j] = x.renamePattern(p, rename)
			}
			c.Cases[i] = MatchCase{Patterns: pats, Body: cp(cs.Body, scope), Span: cs.Span}
		}
	}
	return &c, err
}

func (x *expander) renamePattern(p Pattern, rename func(string) string) Pattern {
	if p.Kind == PatternIdent && !x.ctors[p.Name] {
		p.Name = rename(p.Name)
	}
	if len(p.Args) > 0 {
		args := make([]Pattern, len(p.Args))
		for i, a := range p.Args {
			args[i] = x.renamePattern(a, rename)
		}
		p.Args = args
	}
	return p
}

// isBindingStmt reports whether a block statement binds a name for the
// statements after it.
func isBindingStmt(s *Expr) bool {
	return s.Kind == ExprBind || s.Kind == ExprLet && s.Body == nil
}
