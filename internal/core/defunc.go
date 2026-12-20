package core

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// Defunctionalize removes first-class functions from the module (Reynolds,
// "Definitional Interpreters for Higher-Order Programming Languages", 1972;
// whole-program, as in MLton). Every lambda and every top-level function
// used as a value becomes a constructor of one generated data type Fn%
// whose fields are the free local variables it captures; every application
// whose head is not a known top-level function becomes a call of
// apply%k f a1 … ak, a generated function that matches on the closure's
// constructor and runs the corresponding body. Applying a closure to fewer
// arguments than it takes builds a partial-application constructor that
// captures them; applying it to more applies the result to the rest.
//
// The result contains only first-order direct calls, so every target keeps
// its plain call instruction and closures reuse the boxed data
// representation. The count is the number of closure constructors created.
// Generated names contain % and cannot collide with source names.
func Defunctionalize(md ModuleData) (ModuleData, int, error) {
	d := &defunc{
		fns:     map[string]*Decl{},
		globals: map[string]*closure{},
		arities: map[int]bool{},
		partial: map[partialKey]*closure{},
		entries: map[int]bool{},
	}
	out := md
	out.Decls = append([]Decl(nil), md.Decls...)
	// The closure ABI (closureabi.go): exported functions with closure
	// parameters get their wrappers; another object's are declarations
	// only, their code being that object's.
	d.splitClosureExports(&out)
	for i := range out.Decls {
		if decl := &out.Decls[i]; decl.Kind == "fn" && slices.Contains(decl.Modifiers, ModifierExtern) && passesClosures(decl) {
			decl.Body, decl.Clauses = nil, nil
		}
	}
	for i := range out.Decls {
		if out.Decls[i].Kind == "fn" {
			d.fns[out.Decls[i].Name] = &out.Decls[i]
		}
	}
	scope := defuncScope{names: make(map[string]bool)}
	for i := range out.Decls {
		decl := &out.Decls[i]
		for _, p := range decl.Params {
			scope.bind(p.Name)
		}
		if decl.Body != nil {
			body, err := d.term(decl.Body, &scope)
			if err != nil {
				return md, 0, fmt.Errorf("core: defunctionalize %s: %w", decl.Name, err)
			}
			decl.Body = body
		}
		if len(decl.Clauses) > 0 {
			clauses := make([]*Clause, len(decl.Clauses))
			for ci, c := range decl.Clauses {
				nc := *c
				mark := len(scope.added)
				for _, p := range c.Patterns {
					for n := range patternNames(p) {
						scope.bind(n)
					}
				}
				body, err := d.term(c.Body, &scope)
				scope.restore(mark)
				if err != nil {
					return md, 0, fmt.Errorf("core: defunctionalize %s/%s: %w", decl.Name, c.Name, err)
				}
				nc.Body = body
				clauses[ci] = &nc
			}
			decl.Clauses = clauses
		}
		scope.restore(0)
	}
	created := len(d.closures)
	if created == 0 {
		return out, 0, nil
	}
	entries := d.closureEntries()
	applies, err := d.applyFunctions()
	if err != nil {
		return md, 0, err
	}
	out.Decls = append(out.Decls, d.dataDecl())
	out.Decls = append(out.Decls, applies...)
	out.Decls = append(out.Decls, entries...)
	return out, created, nil
}

// FnDataName is the data type of defunctionalized closures, and
// FnOpaque the type of a closure field whose value's type is not known (a
// word that may hold an address of any kind).
const (
	FnDataName = fnDataName
	FnOpaque   = "Fn%opaque"
)

const (
	fnDataName  = "Fn%"
	closureArg  = "f%"
	applyPrefix = "apply%"
)

// closure is one constructor of Fn%: a lambda with its captured variables,
// a top-level function used as a value, a partial application of another
// closure, or a closure another object passed in by the closure ABI
// (imported: fields code% and env%; closureabi.go).
type closure struct {
	name     string
	fields   []string // bound by the constructor's pattern
	types    []*Term  // each field's type; nil where it is not known
	arity    int      // arguments still expected
	lambda   *Term    // lambda closures: the rewritten lambda
	global   string   // top-level function closures
	base     *closure // partial applications: the applied closure
	caps     []string // partial applications: captured argument fields
	imported bool
	row      Row // imported closures: the declared row of their type
}

type partialKey struct {
	base string
	k    int
}

type defunc struct {
	fns      map[string]*Decl
	closures []*closure
	globals  map[string]*closure
	partial  map[partialKey]*closure
	arities  map[int]bool // argument counts of apply% functions to emit
	entries  map[int]bool // argument counts of closure ABI entries to emit
}

// Only membership matters to defunctionalization. A shadowing binder
// leaves an existing name in scope and therefore needs no undo entry.
type defuncScope struct {
	names map[string]bool
	added []string
}

func (s *defuncScope) bind(name string) {
	if !s.names[name] {
		s.names[name] = true
		s.added = append(s.added, name)
	}
}

func (s *defuncScope) restore(mark int) {
	for _, name := range s.added[mark:] {
		delete(s.names, name)
	}
	s.added = s.added[:mark]
}

func (d *defunc) boundTerm(t *Term, scope *defuncScope, binds []*Binding) (*Term, error) {
	mark := len(scope.added)
	for _, b := range binds {
		scope.bind(b.Name)
	}
	body, err := d.term(t, scope)
	scope.restore(mark)
	return body, err
}

// defuncEdit keeps unchanged child slices and case nodes shared.
type defuncEdit struct {
	t     *Term
	args  []*Term
	cases []*Case
}

func (e *defuncEdit) arg(i int, a *Term) {
	if a == e.t.Args[i] {
		return
	}
	if e.args == nil {
		e.args = slices.Clone(e.t.Args)
	}
	e.args[i] = a
}

func (e *defuncEdit) caseBody(i int, body *Term) {
	original := e.t.Cases[i]
	if body == original.Body {
		return
	}
	if e.cases == nil {
		e.cases = slices.Clone(e.t.Cases)
	}
	c := *original
	c.Body = body
	e.cases[i] = &c
}

func (e *defuncEdit) term() *Term {
	if e.args == nil && e.cases == nil {
		return e.t
	}
	out := *e.t
	if e.args != nil {
		out.Args = e.args
	}
	if e.cases != nil {
		out.Cases = e.cases
	}
	return &out
}

func (d *defunc) newClosure(c *closure) *closure {
	c.name = fmt.Sprintf("Clo%%%d", len(d.closures))
	d.closures = append(d.closures, c)
	return c
}

// isGlobalFn reports whether name denotes a top-level function in scope.
func (d *defunc) isGlobalFn(name string, scope *defuncScope) bool {
	return d.fns[name] != nil && !scope.names[name]
}

// globalClosure is the field-less constructor standing for top-level
// function name used as a value.
func (d *defunc) globalClosure(name string) *closure {
	if c := d.globals[name]; c != nil {
		return c
	}
	c := d.newClosure(&closure{global: name, arity: len(d.fns[name].Params)})
	d.globals[name] = c
	return c
}

func varTerm(name string) *Term { return &Term{Kind: KVar, Name: name} }

// construct builds constructor c applied to the variables named by args.
func construct(c *closure, args []string) *Term {
	if len(args) == 0 {
		return varTerm(c.name)
	}
	t := &Term{Kind: KApp, Args: []*Term{varTerm(c.name)}}
	for _, a := range args {
		t.Args = append(t.Args, varTerm(a))
	}
	return t
}

// applyCall is apply%k head args.
func (d *defunc) applyCall(head *Term, args []*Term) *Term {
	d.arities[len(args)] = true
	return &Term{Kind: KApp, Args: append([]*Term{varTerm(fmt.Sprintf("%s%d", applyPrefix, len(args))), head}, args...)}
}

// term rewrites t; scope holds the local variables bound around it.
func (d *defunc) term(t *Term, scope *defuncScope) (*Term, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case KVar:
		// A parameterless function is a constant, not a function value.
		if d.isGlobalFn(t.Name, scope) && len(d.fns[t.Name].Params) > 0 {
			return varTerm(d.globalClosure(t.Name).name), nil
		}
		return t, nil
	case KLam:
		if len(t.Args) != 1 || len(t.Binds) == 0 {
			return nil, fmt.Errorf("malformed lambda")
		}
		body, err := d.boundTerm(t.Args[0], scope, t.Binds)
		if err != nil {
			return nil, err
		}
		lam := *t
		lam.Args = []*Term{body}
		free := map[string]bool{}
		freeNames(&lam, free)
		var fields []string
		for n := range free {
			if scope.names[n] {
				fields = append(fields, n)
			}
		}
		sort.Strings(fields)
		c := d.newClosure(&closure{fields: fields, types: occurrenceTypes(&lam, fields), arity: len(t.Binds), lambda: &lam})
		return construct(c, fields), nil
	case KApp:
		if len(t.Args) == 0 {
			return t, nil
		}
		if _, ok := CFunctionTarget(t); ok {
			// c_function f names a top-level function, not a value: its
			// C-callable wrapper is the backend's (ffi.go).
			return t, nil
		}
		edit := defuncEdit{t: t}
		for i := 1; i < len(t.Args); i++ {
			arg, err := d.term(t.Args[i], scope)
			if err != nil {
				return nil, err
			}
			edit.arg(i, arg)
		}
		args := t.Args[1:]
		if edit.args != nil {
			args = edit.args[1:]
		}
		head := t.Args[0]
		if head.Kind == KVar && d.isGlobalFn(head.Name, scope) {
			if fn := d.fns[head.Name]; len(args) == len(fn.Params) || hasImplicit(fn) {
				if passesClosures(fn) {
					// Each closure argument crosses as the address of
					// its closure ABI entry and itself (closureabi.go).
					for _, k := range ClosureParams(fn) {
						if k > 0 {
							d.entries[k], d.arities[k] = true, true
						}
					}
				}
				return edit.term(), nil
			}
			return d.applyCall(varTerm(d.globalClosure(head.Name).name), args), nil
		}
		if head.Kind == KVar && head.Name == "spawn" && !scope.names[head.Name] && d.fns[head.Name] == nil {
			// spawn f x applies its closure to one argument on the new
			// thread: apply%1 must exist.
			d.arities[1] = true
		}
		if head.Kind == KVar && !scope.names[head.Name] {
			// A constructor, builtin or declared operation.
			return edit.term(), nil
		}
		h, err := d.term(head, scope)
		if err != nil {
			return nil, err
		}
		return d.applyCall(h, args), nil
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			return d.generic(t, scope)
		}
		value, err := d.term(t.Args[0], scope)
		if err != nil {
			return nil, err
		}
		body, err := d.boundTerm(t.Args[1], scope, t.Binds)
		if err != nil {
			return nil, err
		}
		return replaceArgs(t, value, body), nil
	case KMatch:
		return d.children(t, scope, true)
	}
	if t.IsType() {
		return t, nil
	}
	return d.generic(t, scope)
}

// generic rewrites the children of t, with t's binders in scope.
func (d *defunc) generic(t *Term, scope *defuncScope) (*Term, error) {
	if len(t.Args) == 0 && len(t.Cases) == 0 {
		return t, nil
	}
	mark := len(scope.added)
	for _, b := range t.Binds {
		scope.bind(b.Name)
	}
	out, err := d.children(t, scope, false)
	scope.restore(mark)
	return out, err
}

func (d *defunc) children(t *Term, scope *defuncScope, match bool) (*Term, error) {
	edit := defuncEdit{t: t}
	for i, a := range t.Args {
		arg, err := d.term(a, scope)
		if err != nil {
			return nil, err
		}
		edit.arg(i, arg)
	}
	for i, cs := range t.Cases {
		mark := len(scope.added)
		if match {
			for name := range patternNames(cs.Pattern) {
				scope.bind(name)
			}
		}
		body, err := d.term(cs.Body, scope)
		scope.restore(mark)
		if err != nil {
			return nil, err
		}
		edit.caseBody(i, body)
	}
	return edit.term(), nil
}

func hasImplicit(d *Decl) bool {
	for _, p := range d.Params {
		if p.Implicit {
			return true
		}
	}
	return false
}

// partialOf is the constructor for c applied to k < c.arity arguments.
func (d *defunc) partialOf(c *closure, k int) *closure {
	key := partialKey{c.name, k}
	if p := d.partial[key]; p != nil {
		return p
	}
	p := &closure{base: c, arity: c.arity - k}
	p = d.newClosure(p)
	for i := range k {
		p.caps = append(p.caps, fmt.Sprintf("%s%%c%d", p.name, i))
	}
	p.fields = append(append([]string(nil), c.fields...), p.caps...)
	base := make([]*Term, len(c.fields))
	copy(base, c.types)
	p.types = append(base, d.paramTypes(c)[:k]...)
	d.partial[key] = p
	return p
}

// paramTypes is the type of each argument closure c still expects; nil
// where it is not known (another object's closure).
func (d *defunc) paramTypes(c *closure) []*Term {
	out := make([]*Term, c.arity)
	switch {
	case c.lambda != nil:
		for i, b := range c.lambda.Binds {
			if i < len(out) && b != nil {
				out[i] = b.Type
			}
		}
	case c.global != "":
		for i, p := range d.fns[c.global].Params {
			if i < len(out) && p != nil {
				out[i] = p.Type
			}
		}
	case c.base != nil:
		base := d.paramTypes(c.base)
		copy(out, base[len(base)-c.arity:])
	}
	return out
}

// occurrenceTypes is the type of each variable of names in t, read off
// its occurrences; nil for a variable no occurrence gives a type.
func occurrenceTypes(t *Term, names []string) []*Term {
	at := make(map[string]int, len(names))
	for i, n := range names {
		at[n] = i
	}
	out := make([]*Term, len(names))
	var walk func(*Term)
	walk = func(t *Term) {
		if t == nil {
			return
		}
		if i, ok := at[t.Name]; ok && t.Kind == KVar && out[i] == nil && t.Type != nil {
			out[i] = t.Type
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, c := range t.Cases {
			walk(c.Body)
		}
	}
	walk(t)
	return out
}

// saturated is the body of closure c applied to exactly c.arity
// arguments, with c's fields bound by name.
func saturated(c *closure, args []*Term) *Term {
	switch {
	case c.lambda != nil:
		body := c.lambda.Args[0]
		for i := len(c.lambda.Binds) - 1; i >= 0; i-- {
			b := *c.lambda.Binds[i]
			body = &Term{Kind: KLet, Binds: []*Binding{&b}, Args: []*Term{args[i], body}}
		}
		return body
	case c.base != nil:
		caps := make([]*Term, 0, len(c.caps)+len(args))
		for _, n := range c.caps {
			caps = append(caps, varTerm(n))
		}
		return saturated(c.base, append(caps, args...))
	case c.imported:
		return indirectCall(c, args)
	default:
		return &Term{Kind: KApp, Args: append([]*Term{varTerm(c.global)}, args...)}
	}
}

// applyCase is the match case of apply%k for closure c.
func (d *defunc) applyCase(c *closure, k int) *Case {
	args := make([]*Term, k)
	for i := range k {
		args[i] = varTerm(fmt.Sprintf("a%%%d", i+1))
	}
	var body *Term
	switch {
	case k == c.arity:
		body = saturated(c, args)
	case k < c.arity:
		p := d.partialOf(c, k)
		body = &Term{Kind: KApp, Args: []*Term{varTerm(p.name)}}
		for _, f := range c.fields {
			body.Args = append(body.Args, varTerm(f))
		}
		body.Args = append(body.Args, args...)
		if len(body.Args) == 1 {
			body = body.Args[0]
		}
	default:
		body = d.applyCall(saturated(c, args[:c.arity]), args[c.arity:])
	}
	pat := &Pattern{Kind: PatCtor, Name: c.name}
	for _, f := range c.fields {
		pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: f})
	}
	return &Case{Pattern: pat, Body: body}
}

// applyFunctions emits apply%k for every argument count k in use. Cases
// can create partial-application constructors and further argument counts,
// so it iterates to a fixpoint; both only shrink arities, so it terminates.
func (d *defunc) applyFunctions() ([]Decl, error) {
	cases := map[int][]*Case{}
	done := map[partialKey]bool{}
	for changed := true; changed; {
		changed = false
		ks := make([]int, 0, len(d.arities))
		for k := range d.arities {
			ks = append(ks, k)
		}
		sort.Ints(ks)
		for _, k := range ks {
			for i := 0; i < len(d.closures); i++ {
				c := d.closures[i]
				key := partialKey{c.name, k}
				if done[key] {
					continue
				}
				done[key] = true
				changed = true
				cases[k] = append(cases[k], d.applyCase(c, k))
			}
		}
	}
	ks := make([]int, 0, len(cases))
	for k := range cases {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	decls := make([]Decl, 0, len(ks))
	for _, k := range ks {
		if k == 0 {
			return nil, fmt.Errorf("core: defunctionalize: application without arguments")
		}
		params := []*Binding{{Name: closureArg, Mult: ir.Unrestricted, Type: &Term{Kind: KCon, Name: fnDataName}}}
		for i := range k {
			params = append(params, &Binding{Name: fmt.Sprintf("a%%%d", i+1), Mult: ir.Unrestricted, Type: &Term{Kind: KCon, Name: "Int"}})
		}
		decls = append(decls, Decl{
			Kind:   "fn",
			Name:   fmt.Sprintf("%s%d", applyPrefix, k),
			Params: params,
			Result: &Term{Kind: KCon, Name: "Int"},
			Body:   &Term{Kind: KMatch, Args: []*Term{varTerm(closureArg)}, Cases: cases[k]},
		})
	}
	return decls, nil
}

// dataDecl declares Fn% with one constructor per closure. Each field is a
// machine word typed by the captured value's type (what the backend's
// evacuation copies a closure by), or by FnOpaque where that is not known.
func (d *defunc) dataDecl() Decl {
	decl := Decl{Kind: "data", Name: fnDataName}
	for _, c := range d.closures {
		ty := &Term{Kind: KCon, Name: fnDataName}
		for i := len(c.fields) - 1; i >= 0; i-- {
			field := &Term{Kind: KCon, Name: FnOpaque}
			if i < len(c.types) && c.types[i] != nil {
				field = c.types[i]
			}
			ty = &Term{Kind: KPi, Binds: []*Binding{{Name: c.fields[i], Mult: ir.Unrestricted, Type: field}}, Args: []*Term{ty}}
		}
		decl.Ctors = append(decl.Ctors, &Ctor{Name: c.name, Type: ty})
	}
	return decl
}

// SpecializeKnownClosures removes the closure dispatch of every call whose
// closure is known where it is made (control-flow analysis by syntax, as
// MLton specializes on known constructors after defunctionalization):
//
//   - apply%k applied to a closure constructor becomes the body of that
//     constructor's case, its fields and arguments bound by let;
//   - a function called with a closure constructor for a parameter that
//     only ever reaches the head of an apply%k (or such a parameter of a
//     function it calls, itself included) is cloned for that constructor:
//     the clone takes the constructor's fields instead of the closure, so
//     its applications are known in turn, and the call passes the fields;
//   - a let binding a closure constructor whose variable only ever reaches
//     such positions is substituted into its body.
//
// No closure is built for such a call and no tag is tested: the lambda's
// body is a direct, inlinable computation (a loop over a known lambda
// becomes a loop over its body). Constructors that escape (stored,
// returned, captured by another closure, passed to a parameter that does
// either) are left as they are. md must be defunctionalized; the count is
// the number of clones created.
func SpecializeKnownClosures(md ModuleData) (ModuleData, int) {
	s := &closureSpec{
		fns:     map[string]*Decl{},
		applies: map[string]map[string]*Case{},
		fields:  map[string]int{},
		elig:    map[string][]bool{},
		clones:  map[string]string{},
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch {
		case d.Kind == "data" && d.Name == fnDataName:
			for _, c := range d.Ctors {
				n := 0
				for ty := c.Type; ty != nil && ty.Kind == KPi && len(ty.Args) == 1; ty = ty.Args[0] {
					n++
				}
				s.fields[c.Name] = n
			}
		case d.Kind == "fn" && d.Body != nil && isApplyName(d.Name) && d.Body.Kind == KMatch:
			cases := map[string]*Case{}
			for _, c := range d.Body.Cases {
				if c.Pattern != nil && c.Pattern.Kind == PatCtor {
					cases[c.Pattern.Name] = c
				}
			}
			s.applies[d.Name] = cases
			s.applyDecls = append(s.applyDecls, d)
		case d.Kind == "fn" && d.Body != nil && !hasImplicit(d):
			s.fns[d.Name] = d
		}
	}
	if len(s.fields) == 0 {
		return md, 0
	}
	s.eligibility()
	out := md
	out.Decls = slices.Clone(md.Decls)
	for i := range out.Decls {
		if d := &out.Decls[i]; d.Kind == "fn" && d.Body != nil {
			d.Body = s.rewrite(d.Body)
		}
	}
	for len(s.pending) > 0 {
		c := s.pending[0]
		s.pending = s.pending[1:]
		c.Body = s.rewrite(c.Body)
		s.made = append(s.made, c)
	}
	for _, c := range s.made {
		out.Decls = append(out.Decls, *c)
	}
	return out, len(s.made)
}

// isApplyName reports whether name is apply%k.
func isApplyName(name string) bool {
	k, ok := strings.CutPrefix(name, applyPrefix)
	if !ok || k == "" {
		return false
	}
	for _, r := range k {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// closureSpec is the state of SpecializeKnownClosures.
type closureSpec struct {
	fns        map[string]*Decl            // first-order functions that may be cloned
	applies    map[string]map[string]*Case // apply%k → constructor → its case
	applyDecls []*Decl
	fields     map[string]int    // closure constructor → field count
	elig       map[string][]bool // function → parameters that only reach apply heads
	clones     map[string]string // specialization key → clone name
	count      int               // clones named so far
	temps      int               // let temporaries named so far
	pending    []*Decl           // clones whose bodies are still to rewrite
	made       []*Decl
}

// eligibility computes the greatest fixpoint of the parameters every
// occurrence of which is consumed (s.consumed).
func (s *closureSpec) eligibility() {
	names := slices.Sorted(maps.Keys(s.fns))
	for _, name := range names {
		d := s.fns[name]
		e := make([]bool, len(d.Params))
		for i, p := range d.Params {
			e[i] = p != nil && !p.Implicit && !bindsName(d.Body, p.Name)
		}
		s.elig[name] = e
	}
	for changed := true; changed; {
		changed = false
		for _, name := range names {
			d, e := s.fns[name], s.elig[name]
			for i, p := range d.Params {
				if e[i] && !s.consumed(d.Body, p.Name) {
					e[i] = false
					changed = true
				}
			}
		}
	}
}

// bindsName reports whether t binds name anywhere.
func bindsName(t *Term, name string) bool {
	if t == nil {
		return false
	}
	for _, b := range t.Binds {
		if b != nil && b.Name == name {
			return true
		}
	}
	for _, a := range t.Args {
		if bindsName(a, name) {
			return true
		}
	}
	for _, c := range t.Cases {
		if patternBinds(c.Pattern, name) || bindsName(c.Body, name) {
			return true
		}
	}
	return false
}

func isVarNamed(t *Term, name string) bool { return t != nil && t.Kind == KVar && t.Name == name }

// direct reports whether a call of head with n arguments is a saturated
// call of a function that may be cloned.
func (s *closureSpec) direct(head string, n int) bool {
	d := s.fns[head]
	return d != nil && len(d.Params) == n
}

// consumed reports whether every occurrence of the variable name in t is
// the closure of an apply%k, an argument for an eligible parameter of a
// direct call, or the value of a let whose variable is consumed in turn.
func (s *closureSpec) consumed(t *Term, name string) bool {
	if t == nil {
		return true
	}
	switch t.Kind {
	case KVar:
		return t.Name != name
	case KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == KVar {
			head, args := t.Args[0].Name, t.Args[1:]
			switch {
			case head == name:
				return false
			case s.applies[head] != nil && len(args) > 0 && isVarNamed(args[0], name):
				args = args[1:]
			case s.direct(head, len(args)):
				for i, a := range args {
					if isVarNamed(a, name) {
						if !s.elig[head][i] {
							return false
						}
					} else if !s.consumed(a, name) {
						return false
					}
				}
				return true
			}
			for _, a := range args {
				if !s.consumed(a, name) {
					return false
				}
			}
			return true
		}
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 && t.Binds[0] != nil && isVarNamed(t.Args[0], name) {
			v := t.Binds[0].Name
			return v != name && !bindsName(t.Args[1], v) && s.consumed(t.Args[1], v) && s.consumed(t.Args[1], name)
		}
	}
	for _, a := range t.Args {
		if !s.consumed(a, name) {
			return false
		}
	}
	for _, c := range t.Cases {
		if !s.consumed(c.Body, name) {
			return false
		}
	}
	return true
}

// known returns the constructor and fields of a closure constructor term.
func (s *closureSpec) known(t *Term) (string, []*Term, bool) {
	switch {
	case t == nil:
	case t.Kind == KVar:
		if n, ok := s.fields[t.Name]; ok && n == 0 {
			return t.Name, nil, true
		}
	case t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar:
		if n, ok := s.fields[t.Args[0].Name]; ok && n == len(t.Args)-1 {
			return t.Args[0].Name, t.Args[1:], true
		}
	}
	return "", nil, false
}

func (s *closureSpec) rewrite(t *Term) *Term {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar {
			break
		}
		c := s.children(t)
		head, args := c.Args[0].Name, c.Args[1:]
		if cases := s.applies[head]; cases != nil && len(args) > 0 {
			if ctor, fields, ok := s.known(args[0]); ok && cases[ctor] != nil {
				return s.rewrite(s.inline(head, cases[ctor], fields, args[1:], t.Type))
			}
			return c
		}
		if s.direct(head, len(args)) {
			return s.specialize(c)
		}
		return c
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			break
		}
		value := s.rewrite(t.Args[0])
		v := t.Binds[0].Name
		if _, _, ok := s.known(value); ok && !bindsName(t.Args[1], v) && s.consumed(t.Args[1], v) {
			return s.rewrite(substTerm(t.Args[1], v, value))
		}
		return replaceArgs(t, value, s.rewrite(t.Args[1]))
	}
	return s.children(t)
}

// children rewrites t's arguments and case bodies, sharing what does not
// change.
func (s *closureSpec) children(t *Term) *Term {
	var args []*Term
	for i, a := range t.Args {
		r := s.rewrite(a)
		if r != a && args == nil {
			args = slices.Clone(t.Args)
		}
		if args != nil {
			args[i] = r
		}
	}
	var cases []*Case
	for i, cs := range t.Cases {
		body := s.rewrite(cs.Body)
		if body != cs.Body && cases == nil {
			cases = slices.Clone(t.Cases)
		}
		if cases != nil && body != cs.Body {
			c := *cs
			c.Body = body
			cases[i] = &c
		}
	}
	if args == nil && cases == nil {
		return t
	}
	c := *t
	if args != nil {
		c.Args = args
	}
	if cases != nil {
		c.Cases = cases
	}
	return &c
}

// inline is the case cs of apply (for a known constructor with fields)
// applied to args: the arguments, then the fields and the apply
// parameters are bound by let around a copy of the case body. A value
// that names a variable the chain binds goes through a fresh temporary
// first, so no binding captures another's value.
func (s *closureSpec) inline(apply string, cs *Case, fields, args []*Term, ty *Term) *Term {
	var decl *Decl
	for _, d := range s.applyDecls {
		if d.Name == apply {
			decl = d
		}
	}
	bound := map[string]bool{}
	for _, p := range cs.Pattern.Args {
		bound[p.Name] = true
	}
	for _, p := range decl.Params[1:] {
		bound[p.Name] = true
	}
	type binding struct {
		b *Binding
		v *Term
	}
	var temps, binds []binding
	safe := func(v *Term, ty *Term) *Term {
		if v.Kind == KLit || v.Kind == KVar && !bound[v.Name] {
			return v
		}
		s.temps++
		name := fmt.Sprintf("clo%%%d", s.temps)
		temps = append(temps, binding{&Binding{Name: name, Mult: ir.Unrestricted, Type: ty}, v})
		return &Term{Kind: KVar, Name: name, Type: v.Type}
	}
	word := &Term{Kind: KCon, Name: "Int"}
	argVals := make([]*Term, len(args))
	for i, a := range args {
		argVals[i] = safe(a, decl.Params[i+1].Type)
	}
	for i, p := range cs.Pattern.Args {
		binds = append(binds, binding{&Binding{Name: p.Name, Mult: ir.Unrestricted, Type: word}, safe(fields[i], word)})
	}
	for i, p := range decl.Params[1:] {
		binds = append(binds, binding{&Binding{Name: p.Name, Mult: ir.Unrestricted, Type: p.Type}, argVals[i]})
	}
	body := cloneTerm(cs.Body)
	all := append(temps, binds...)
	for i := len(all) - 1; i >= 0; i-- {
		body = &Term{Kind: KLet, Binds: []*Binding{all[i].b}, Args: []*Term{all[i].v, body}, Type: ty}
	}
	return body
}

// specialize rewrites the direct call c (arguments rewritten) to the clone
// of its function for the closure constructors it passes to eligible
// parameters, creating the clone on first use.
func (s *closureSpec) specialize(c *Term) *Term {
	head, args := c.Args[0].Name, c.Args[1:]
	e := s.elig[head]
	var key strings.Builder
	ctors := make([]string, len(args))
	fields := make([][]*Term, len(args))
	for i, a := range args {
		if !e[i] {
			continue
		}
		if ctor, fs, ok := s.known(a); ok {
			ctors[i], fields[i] = ctor, fs
			fmt.Fprintf(&key, "%d=%s;", i, ctor)
		}
	}
	if key.Len() == 0 {
		return c
	}
	d := s.fns[head]
	k := head + "(" + key.String() + ")"
	name, ok := s.clones[k]
	if !ok {
		s.count++
		name = fmt.Sprintf("%s%%k%d", head, s.count)
		s.clones[k] = name
		clone := *d
		clone.Name = name
		clone.Params = nil
		body := d.Body
		for i, p := range d.Params {
			if ctors[i] == "" {
				clone.Params = append(clone.Params, p)
				continue
			}
			ctor := &Term{Kind: KApp, Args: []*Term{varTerm(ctors[i])}}
			for f := range len(fields[i]) {
				fp := fmt.Sprintf("%s%%f%d", p.Name, f)
				clone.Params = append(clone.Params, &Binding{Name: fp, Mult: ir.Unrestricted, Type: &Term{Kind: KCon, Name: "Int"}})
				ctor.Args = append(ctor.Args, varTerm(fp))
			}
			if len(ctor.Args) == 1 {
				ctor = ctor.Args[0]
			}
			body = substTerm(body, p.Name, ctor)
		}
		clone.Body = body
		s.pending = append(s.pending, &clone)
	}
	call := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: name, Type: c.Args[0].Type, Span: c.Args[0].Span}}, Type: c.Type, Effect: c.Effect, Grade: c.Grade, Span: c.Span}
	for i, a := range args {
		if ctors[i] == "" {
			call.Args = append(call.Args, a)
			continue
		}
		call.Args = append(call.Args, fields[i]...)
	}
	return call
}
