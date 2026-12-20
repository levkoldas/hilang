package core

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Erasure and monomorphization.
//
// Monomorphize turns a checked module into first-order concrete code for
// the backend:
//
//   - Erasure: arguments at multiplicity 0 (type arguments, indices,
//     proofs) and the binders, parameters, let bindings and pattern index
//     variables that receive them have no runtime representation and are
//     removed. Type arguments of families are dropped from types.
//   - Specialization: a function or inductive family with type parameters
//     is copied once per tuple of concrete type arguments it is used at
//     (reachable from the module's monomorphic declarations), named
//     `f%T₁%…` / `D%T₁%…`, with its constructors renamed likewise. So
//     `length {Int} xs` calls `length%Int`, and `Cons {Int} {n} y ys`
//     builds a `Cons%Int` of `List%Int`/`Vect%Int` with two fields.
//   - Dictionary elimination: a function is specialized on its instance
//     arguments too (`max {Int} instOrdInt x y` calls
//     `max%Int%instOrdInt`), and a method projection of a known instance
//     is replaced by the instance's method (`Ord.le {Int} instOrdInt x y`
//     becomes `instOrdInt.le x y`). Instances and class projections are
//     generated only where a value of a class type is still needed at run
//     time, so a program whose instances are all resolved has no
//     dictionaries.
//   - Rank-n arguments: a parameter of polymorphic function type
//     (`f : ∀ a. a -> a`) is a specialization parameter too, like an
//     instance: the function is copied per closed polymorphic argument
//     (`apply ident` calls `apply%ident`), whose type applications inside
//     the copy (`f {Int} 1`) β-reduce to direct calls of the argument's
//     own instances (`ident%Int 1`). No polymorphic closure exists at run
//     time; an argument that captures a local variable is rejected.
//
// Polymorphic declarations themselves disappear; a law or theorem about
// one is dropped with it (it has no concrete instance to state).
func Monomorphize(md ModuleData) (ModuleData, error) {
	m := &mono{
		k:     moduleEnv(md),
		decls: map[string]*Decl{},
		done:  map[string]bool{},
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Name != "" {
			if _, dup := m.decls[d.Name]; !dup {
				m.decls[d.Name] = d
			}
		}
	}
	out := md
	out.Decls = nil
	for i := range md.Decls {
		d := &md.Decls[i]
		switch {
		case d.Kind == "data":
			if len(m.typeParams(d)) > 0 {
				continue // instantiated on demand
			}
			if _, err := m.family(d.Name, nil); err != nil {
				return ModuleData{}, err
			}
		case d.Body != nil && (len(m.typeParams(d)) > 0 || m.onDemand(d)):
			continue // instantiated on demand
		case (d.Kind == "theorem" || d.Kind == "lemma") && m.mentionsPolymorphic(d):
			continue
		default:
			nd, err := m.decl(d, nil, d.Name)
			if err != nil {
				return ModuleData{}, err
			}
			m.out = append(m.out, *nd)
		}
	}
	for len(m.queue) > 0 {
		req := m.queue[0]
		m.queue = m.queue[1:]
		d := m.decls[req.name]
		nd, err := m.decl(d, req.sigma, req.mangled)
		if err != nil {
			return ModuleData{}, err
		}
		m.out = append(m.out, *nd)
	}
	out.Decls = append(m.data, m.out...)
	return out, nil
}

type mono struct {
	k     *kenv
	decls map[string]*Decl
	done  map[string]bool // instances generated or queued, by mangled name
	queue []monoRequest
	data  []Decl // family instances
	out   []Decl
}

type monoRequest struct {
	name, mangled string
	sigma         map[string]*Term
}

// onDemand reports a declaration generated only when used: an instance,
// or a class's projection.
func (m *mono) onDemand(d *Decl) bool {
	if slices.Contains(d.Modifiers, "instance") {
		return true
	}
	info, _, _, ok := projectionOf(m.k, d.Name)
	return ok && info.class
}

// typeParams lists the positions of a declaration's specialization
// parameters: its erased parameters whose type is a sort, and its
// instance parameters (for a family, the sort parameters of its
// telescope).
func (m *mono) typeParams(d *Decl) []int {
	if d.Kind == "data" {
		info := m.k.data.At(d.Name)
		if info == nil {
			return nil
		}
		var out []int
		for i, b := range info.tele {
			if info.isParam(i) && isSortType(b.Type) {
				out = append(out, i)
			}
		}
		return out
	}
	var out []int
	for i, b := range d.Params {
		if b.Mult == ir.Erased && isSortType(b.Type) || b.Instance || polyParam(b) {
			out = append(out, i)
		}
	}
	return out
}

// polyParam reports a runtime parameter of polymorphic function type
// (a Π whose first binder is an erased sort): a rank-n parameter.
func polyParam(b *Binding) bool {
	if b == nil || b.Mult == ir.Erased || b.Instance || b.Type == nil {
		return false
	}
	h, _, ok := piHead(unwrapComputation(b.Type))
	return ok && h.Mult == ir.Erased && isSortType(h.Type)
}

// betaErased β-reduces the applications of type abstractions in t's
// head: (Λa. e) T … is e[a := T] …, and a type abstraction's body is
// reduced likewise.
func betaErased(t *Term) *Term {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KLam:
		if len(t.Args) == 1 {
			c := *t
			c.Args = []*Term{betaErased(t.Args[0])}
			return &c
		}
	case KApp:
		if len(t.Args) < 2 {
			return t
		}
		fn := betaErased(t.Args[0])
		args := t.Args[1:]
		if fn.Kind == KApp && len(fn.Args) > 0 {
			args = append(slices.Clone(fn.Args[1:]), args...)
			fn = fn.Args[0]
		}
		for len(args) > 0 && fn.Kind == KLam && len(fn.Binds) > 0 && fn.Binds[0].Mult == ir.Erased && len(fn.Args) == 1 {
			rest := fn.Args[0]
			if len(fn.Binds) > 1 {
				r := *fn
				r.Binds = fn.Binds[1:]
				rest = &r
			}
			fn = substTerm(rest, fn.Binds[0].Name, args[0])
			args = args[1:]
			if fn.Kind == KApp && len(fn.Args) > 0 {
				args = append(slices.Clone(fn.Args[1:]), args...)
				fn = fn.Args[0]
			}
		}
		if len(args) == 0 {
			return fn
		}
		c := *t
		c.Args = append([]*Term{fn}, args...)
		return &c
	}
	return t
}

// polyArgName names a closed polymorphic argument in an instance's name:
// the function it abstracts over its type arguments (`Λa. ident {a}` is
// `ident`), or a digest of the term.
func polyArgName(t *Term) string {
	body := t
	var vars []string
	for body.Kind == KLam && len(body.Binds) > 0 && body.Binds[0].Mult == ir.Erased && len(body.Args) == 1 {
		for _, b := range body.Binds {
			if b.Mult != ir.Erased {
				return "fn" + hash.Bytes([]byte(t.String())).String()[:8]
			}
			vars = append(vars, b.Name)
		}
		body = body.Args[0]
	}
	head, args := body, []*Term(nil)
	if body.Kind == KApp && len(body.Args) > 0 {
		head, args = body.Args[0], body.Args[1:]
	}
	if head.Kind == KVar && len(args) == len(vars) {
		same := true
		for i, a := range args {
			same = same && a.Kind == KVar && a.Name == vars[i]
		}
		if same {
			return head.Name
		}
	}
	return "fn" + hash.Bytes([]byte(t.String())).String()[:8]
}

func isSortType(t *Term) bool {
	_, err := sortOfSort(t)
	return err == nil
}

// mentionsPolymorphic reports whether a declaration refers to a
// polymorphic function or family.
func (m *mono) mentionsPolymorphic(d *Decl) bool {
	free := map[string]bool{}
	freeNames(d.Body, free)
	freeNames(d.Result, free)
	for _, b := range d.Params {
		freeNames(b.Type, free)
	}
	for name := range free {
		if g := m.decls[name]; g != nil && g != d && len(m.typeParams(g)) > 0 {
			return true
		}
		if ci := m.k.ctorInfo.At(name); ci != nil && len(m.typeParams(m.decls[ci.data.name])) > 0 {
			return true
		}
	}
	return false
}

// mangle names the instance of name at the given concrete type arguments.
func mangle(name string, args []*Term) string {
	if len(args) == 0 {
		return name
	}
	parts := []string{name}
	for _, a := range args {
		if a.Kind == KLam {
			parts = append(parts, polyArgName(a))
			continue
		}
		s := strings.ReplaceAll(a.String(), " ", "")
		if strings.ContainsAny(s, "%(") {
			s = "(" + s + ")"
		}
		parts = append(parts, s)
	}
	return strings.Join(parts, "%")
}

// request returns the instance name of a function at concrete type
// arguments, queueing its generation.
func (m *mono) request(name string, args []*Term) string {
	d := m.decls[name]
	if d == nil {
		return name
	}
	mangled := mangle(name, args)
	if m.done[mangled] {
		return mangled
	}
	m.done[mangled] = true
	sigma := map[string]*Term{}
	for i, p := range m.typeParams(d) {
		sigma[d.Params[p].Name] = args[i]
	}
	m.queue = append(m.queue, monoRequest{name: name, mangled: mangled, sigma: sigma})
	return mangled
}

// family returns the instance name of a family at concrete type
// arguments, generating it.
func (m *mono) family(name string, args []*Term) (string, error) {
	mangled := mangle(name, args)
	if !m.done[mangled] {
		if err := m.instance(name, args); err != nil {
			return "", err
		}
	}
	return mangled, nil
}

// instance generates a family's instance: its constructors keep only
// their runtime fields, at the concrete types.
func (m *mono) instance(name string, args []*Term) error {
	d := m.decls[name]
	info := m.k.data.At(name)
	if d == nil || info == nil {
		return fmt.Errorf("core: monomorphize: %s is not a declared family", name)
	}
	mangled := mangle(name, args)
	m.done[mangled] = true
	sigma := map[string]*Term{}
	for i, p := range m.typeParams(d) {
		sigma[info.tele[p].Name] = args[i]
	}
	nd := *d
	nd.Name = mangled
	nd.Params = nil
	nd.Ctors = make([]*Ctor, len(d.Ctors))
	for i, c := range d.Ctors {
		ci := m.k.ctorInfo.At(c.Name)
		var fields []*Binding
		for _, f := range ci.fields {
			if f.Mult == ir.Erased {
				continue
			}
			nf := *f
			ft, err := m.typ(subst(f.Type, ciSigma(ci, sigma)))
			if err != nil {
				return err
			}
			nf.Type = ft
			fields = append(fields, &nf)
		}
		ty := &Term{Kind: KCon, Name: mangled, Span: c.Span}
		for j := len(fields) - 1; j >= 0; j-- {
			ty = &Term{Kind: KPi, Binds: []*Binding{fields[j]}, Args: []*Term{ty}, Type: &Term{Kind: KType}, Span: c.Span}
		}
		nd.Ctors[i] = &Ctor{Name: mangle(c.Name, args), Type: ty, Span: c.Span}
	}
	m.data = append(m.data, nd)
	return nil
}

// ciSigma maps a constructor's own parameter names to the instance's
// type arguments (its binders may be named apart from the telescope).
func ciSigma(ci *ctorInfo, sigma map[string]*Term) map[string]*Term {
	out := map[string]*Term{}
	for j, i := range ci.data.params {
		if a, ok := sigma[ci.data.tele[i].Name]; ok {
			out[ci.params[j].Name] = a
		}
	}
	return out
}

func subst(t *Term, sigma map[string]*Term) *Term {
	if len(sigma) == 0 {
		return t
	}
	names := make([]string, 0, len(sigma))
	for n := range sigma {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		t = substTerm(t, n, sigma[n])
	}
	return t
}

// typ erases and specializes a closed type: families applied to type
// arguments become their instances (indices dropped), erased Π binders
// disappear.
func (m *mono) typ(t *Term) (*Term, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case KCon:
		if info := m.k.data.At(t.Name); info != nil {
			var args []*Term
			for _, p := range m.typeParams(m.decls[t.Name]) {
				if p >= len(t.Args) {
					return nil, fmt.Errorf("core: monomorphize: %s is not applied to its type arguments", t)
				}
				a, err := m.typ(t.Args[p])
				if err != nil {
					return nil, err
				}
				args = append(args, a)
			}
			name, err := m.family(t.Name, args)
			if err != nil {
				return nil, err
			}
			return &Term{Kind: KCon, Name: name, Span: t.Span}, nil
		}
	case KPi:
		var binds []*Binding
		for _, b := range t.Binds {
			if b.Mult == ir.Erased {
				continue
			}
			nb := *b
			bt, err := m.typ(b.Type)
			if err != nil {
				return nil, err
			}
			nb.Type = bt
			binds = append(binds, &nb)
		}
		body, err := m.typ(t.Args[0])
		if err != nil {
			return nil, err
		}
		if len(binds) == 0 {
			return body, nil
		}
		c := *t
		c.Binds, c.Args = binds, []*Term{body}
		return &c, nil
	case KSigma:
		// A pair with an erased witness is its second component.
		b, second, ok := sigmaParts(t)
		if !ok {
			return nil, fmt.Errorf("core: monomorphize: malformed Σ type %s", t)
		}
		body, err := m.typ(second)
		if err != nil || b.Mult == ir.Erased {
			return body, err
		}
		first, err := m.typ(b.Type)
		if err != nil {
			return nil, err
		}
		nb := *b
		nb.Type = first
		return &Term{Kind: KSigma, Binds: []*Binding{&nb}, Args: []*Term{body}, Span: t.Span}, nil
	}
	c := *t
	if len(t.Args) > 0 {
		c.Args = make([]*Term, len(t.Args))
		for i, a := range t.Args {
			na, err := m.typ(a)
			if err != nil {
				return nil, err
			}
			c.Args[i] = na
		}
	}
	if len(t.Binds) > 0 {
		c.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			nb := *b
			bt, err := m.typ(b.Type)
			if err != nil {
				return nil, err
			}
			nb.Type = bt
			c.Binds[i] = &nb
		}
	}
	c.Type = nil
	return &c, nil
}

// decl produces a declaration's instance under sigma (its type
// parameters' concrete types) named mangled.
func (m *mono) decl(d *Decl, sigma map[string]*Term, mangled string) (*Decl, error) {
	nd := *d
	nd.Name = mangled
	k := m.k
	erased := map[string]bool{}
	nd.Params = nil
	for _, b := range d.Params {
		k = k.bind(b.Name, b.Type, b.Mult)
		if b.Mult == ir.Erased || b.Instance || polyParam(b) {
			erased[b.Name] = true
			continue
		}
		nb := *b
		bt, err := m.typ(subst(b.Type, sigma))
		if err != nil {
			return nil, err
		}
		nb.Type = bt
		nd.Params = append(nd.Params, &nb)
	}
	var err error
	if nd.Result, err = m.typ(subst(d.Result, sigma)); err != nil {
		return nil, err
	}
	if d.Body != nil {
		if nd.Body, err = m.term(k, d.Body, sigma); err != nil {
			return nil, fmt.Errorf("core: monomorphize %s: %w", d.Name, err)
		}
	}
	// Contracts and metrics about erased (ghost) parameters stay with
	// the checked module; the instance keeps those over runtime values.
	nd.Contracts = nil
	for _, c := range d.Contracts {
		if !formulaMentions(c.Formula, erased) {
			nd.Contracts = append(nd.Contracts, c)
		}
	}
	if d.Metric != nil && termMentionsAny(d.Metric, erased) {
		nd.Metric, nd.DecreaseProof = nil, nil
	}
	if len(d.Clauses) > 0 {
		nd.Clauses = make([]*Clause, len(d.Clauses))
		for i, c := range d.Clauses {
			nc := *c
			if c.Body != nil {
				if nc.Body, err = m.term(clauseBindings(k, c), c.Body, sigma); err != nil {
					return nil, fmt.Errorf("core: monomorphize %s: %w", d.Name, err)
				}
			}
			nd.Clauses[i] = &nc
		}
	}
	if len(d.Ops) > 0 {
		nd.Ops = make([]*Op, len(d.Ops))
		for i, op := range d.Ops {
			no := *op
			if no.Type, err = m.typ(op.Type); err != nil {
				return nil, err
			}
			nd.Ops[i] = &no
		}
	}
	return &nd, nil
}

// clauseBindings binds a handler clause's pattern variables (untyped: their
// uses are never the head of a polymorphic application).
func clauseBindings(k *kenv, c *Clause) *kenv {
	for _, p := range c.Patterns {
		for name := range patternNames(p) {
			k = k.bind(name, nil, ir.Unrestricted)
		}
	}
	return k
}

func formulaMentions(f *Formula, names map[string]bool) bool {
	if f == nil || len(names) == 0 {
		return false
	}
	vars := map[string]bool{}
	formulaVars(f, vars)
	for v := range vars {
		if names[v] {
			return true
		}
	}
	return false
}

func termMentionsAny(t *Term, names map[string]bool) bool {
	free := map[string]bool{}
	freeNames(t, free)
	for v := range free {
		if names[v] {
			return true
		}
	}
	return false
}

// headType is the type of an application's head in k: a local's or a
// global's.
func (m *mono) headType(k *kenv, fn *Term) *Term {
	if fn.Kind != KVar {
		return nil
	}
	if b, ok := k.lookup(fn.Name); ok {
		return b.Type
	}
	if g, ok := k.globalType(fn.Name); ok {
		return g
	}
	return nil
}

// term erases and specializes t, checked in k (the original, polymorphic
// context), under sigma. The node keeps its synthesized type, erased and
// specialized likewise (the backend reads it: session endpoints, say).
func (m *mono) term(k *kenv, t *Term, sigma map[string]*Term) (*Term, error) {
	r, err := m.node(k, t, sigma)
	if err != nil || r == nil || r == t || r.ID != t.ID || r.Kind != t.Kind || t.Type == nil {
		return r, err
	}
	if r.Type, err = m.typ(subst(t.Type, sigma)); err != nil {
		return nil, err
	}
	return r, nil
}

func (m *mono) node(k *kenv, t *Term, sigma map[string]*Term) (*Term, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case KApp:
		return m.app(k, t, sigma)
	case KVar:
		if ci := m.k.ctorInfo.At(t.Name); ci != nil && !hasLocal(k, t.Name) {
			// A constructor without arguments (its family has no
			// parameters, or they were all inferred as arguments).
			return m.app(k, &Term{Kind: KApp, Args: []*Term{t}, Span: t.Span, Type: t.Type}, sigma)
		}
		if v, ok := sigma[t.Name]; ok && v.Kind == KLam && hasLocal(k, t.Name) {
			// A rank-n parameter: its closed polymorphic argument.
			return m.term(k, v, nil)
		}
		c := *t
		c.Type = nil
		return &c, nil
	case KProd:
		// A pair with an erased witness is its second component.
		if len(t.Args) == 2 {
			st, err := m.sigmaOf(k, t, t.Type)
			if err != nil {
				return nil, err
			}
			if erasedWitness(st) {
				return m.term(k, t.Args[1], sigma)
			}
		}
	case KProj:
		if len(t.Args) == 1 {
			st, err := m.sigmaOf(k, t.Args[0], t.Args[0].Type)
			if err != nil {
				return nil, err
			}
			if erasedWitness(st) {
				if t.Value != 2 {
					return nil, fmt.Errorf("core: monomorphize: %s projects an erased witness at run time", t)
				}
				return m.term(k, t.Args[0], sigma)
			}
		}
	case KLet:
		if len(t.Binds) == 0 || len(t.Args) < 2 {
			break
		}
		b := t.Binds[0]
		inner := k.bind(b.Name, b.Type, b.Mult)
		if b.Type == nil {
			if ty, err := infer(k, t.Args[0]); err == nil {
				inner = k.bind(b.Name, ty, b.Mult)
			}
		}
		if b.Mult == ir.Erased {
			return m.term(inner, t.Args[1], sigma)
		}
		value, err := m.term(k, t.Args[0], sigma)
		if err != nil {
			return nil, err
		}
		body, err := m.term(inner, t.Args[1], sigma)
		if err != nil {
			return nil, err
		}
		c := *t
		nb := *b
		if nb.Type, err = m.typ(subst(b.Type, sigma)); err != nil {
			return nil, err
		}
		c.Binds, c.Args, c.Type = []*Binding{&nb}, []*Term{value, body}, nil
		return &c, nil
	case KLam:
		inner := k
		var binds []*Binding
		for _, b := range t.Binds {
			inner = inner.bind(b.Name, b.Type, b.Mult)
			if b.Mult == ir.Erased {
				continue
			}
			nb := *b
			bt, err := m.typ(subst(b.Type, sigma))
			if err != nil {
				return nil, err
			}
			nb.Type = bt
			binds = append(binds, &nb)
		}
		body, err := m.term(inner, t.Args[0], sigma)
		if err != nil {
			return nil, err
		}
		if len(binds) == 0 {
			return body, nil
		}
		c := *t
		c.Binds, c.Args, c.Type = binds, []*Term{body}, nil
		return &c, nil
	case KMatch:
		return m.match(k, t, sigma)
	case KCast:
		if len(t.Args) == 2 {
			value, err := m.term(k, t.Args[0], sigma)
			if err != nil {
				return nil, err
			}
			target, err := m.typ(subst(t.Args[1], sigma))
			if err != nil {
				return nil, err
			}
			c := *t
			c.Args, c.Type = []*Term{value, target}, nil
			return &c, nil
		}
	case KType, KProp, KSProp, KPi, KSigma, KRefine, KCon, KSum, KComputation, KGradeAnn, KMult, KRow, KGrade:
		return m.typ(subst(t, sigma))
	}
	c := *t
	c.Type = nil
	inner := k
	if len(t.Binds) > 0 {
		c.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			inner = inner.bind(b.Name, b.Type, b.Mult)
			nb := *b
			bt, err := m.typ(subst(b.Type, sigma))
			if err != nil {
				return nil, err
			}
			nb.Type = bt
			c.Binds[i] = &nb
		}
	}
	if len(t.Args) > 0 {
		c.Args = make([]*Term, len(t.Args))
		for i, a := range t.Args {
			na, err := m.term(inner, a, sigma)
			if err != nil {
				return nil, err
			}
			c.Args[i] = na
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = make([]*Case, len(t.Cases))
		for i, cs := range t.Cases {
			ck := inner
			if cs.Pattern != nil {
				for _, p := range cs.Pattern.Args {
					for name := range patternNames(p) {
						ck = ck.bind(name, nil, ir.Unrestricted)
					}
				}
			}
			body, err := m.term(ck, cs.Body, sigma)
			if err != nil {
				return nil, err
			}
			nc := *cs
			nc.Body = body
			c.Cases[i] = &nc
		}
	}
	return &c, nil
}

func hasLocal(k *kenv, name string) bool {
	_, ok := k.lookup(name)
	return ok
}

// app erases an application's 0-multiplicity arguments and directs a
// polymorphic head (function or constructor) to its instance.
func (m *mono) app(k *kenv, t *Term, sigma map[string]*Term) (*Term, error) {
	if r, ok := m.projectInstance(k, t, sigma); ok {
		return m.term(k, r, sigma)
	}
	if h := t.Args[0]; h.Kind == KVar && hasLocal(k, h.Name) && sigma[h.Name] != nil && sigma[h.Name].Kind == KLam {
		// A rank-n parameter applied: its argument's type abstraction
		// is applied to the (specialized) type arguments and reduced.
		args := make([]*Term, len(t.Args))
		args[0] = sigma[h.Name]
		for i, a := range t.Args[1:] {
			args[i+1] = subst(a, sigma)
		}
		c := *t
		c.Args = args
		return m.term(k, betaErased(&c), nil)
	}
	if h := t.Args[0]; h.Kind == KLam && len(h.Binds) > 0 && h.Binds[0].Mult == ir.Erased {
		return m.term(k, betaErased(t), sigma)
	}
	fn := t.Args[0]
	ty := unwrapComputation(m.headType(k, fn))
	args := t.Args[1:]
	if fn.Kind == KVar && !hasLocal(k, fn.Name) && m.decls[fn.Name] == nil && builtinStripped(fn.Name, len(args)) {
		// cap-strip already erased the builtin's type arguments.
		for {
			b, rest, ok := piHead(ty)
			if !ok || !b.Implicit {
				break
			}
			ty = unwrapComputation(rest)
		}
	}
	var keep []*Term
	var typeArgs []*Term
	var binders []*Binding
	cur := ty
	for i := 0; i < len(args); i++ {
		b, rest, ok := piHead(cur)
		if !ok {
			// Beyond the head's known binders (a function result applied
			// further): arguments are runtime values.
			for _, a := range args[i:] {
				na, err := m.term(k, a, sigma)
				if err != nil {
					return nil, err
				}
				keep = append(keep, na)
			}
			break
		}
		binders = append(binders, b)
		cur = unwrapComputation(substTerm(rest, b.Name, args[i]))
		if b.Instance {
			inst, err := m.instanceArg(k, args[i], sigma)
			if err != nil {
				return nil, err
			}
			typeArgs = append(typeArgs, inst)
			continue
		}
		if polyParam(b) {
			a := betaErased(subst(args[i], sigma))
			free := map[string]bool{}
			freeNames(a, free)
			for name := range free {
				if hasLocal(k, name) {
					return nil, fmt.Errorf("the polymorphic argument %s for %s captures the local %s: a rank-n argument is specialized into the callee, so it must be closed", a, b.Name, name)
				}
			}
			typeArgs = append(typeArgs, a)
			continue
		}
		if b.Mult == ir.Erased {
			if isSortType(b.Type) {
				ct, err := m.typ(subst(args[i], sigma))
				if err != nil {
					return nil, err
				}
				typeArgs = append(typeArgs, ct)
			}
			continue
		}
		na, err := m.term(k, args[i], sigma)
		if err != nil {
			return nil, err
		}
		keep = append(keep, na)
	}
	var head *Term
	if fn.Kind == KVar {
		h := *fn
		h.Type = nil
		head = &h
	} else {
		h, err := m.term(k, fn, sigma)
		if err != nil {
			return nil, err
		}
		head = h
	}
	if fn.Kind == KVar && !hasLocal(k, fn.Name) {
		switch {
		case m.k.ctorInfo.At(fn.Name) != nil:
			ci := m.k.ctorInfo.At(fn.Name)
			// The family's type arguments are the constructor's
			// leading (parameter) arguments of sort type.
			var famArgs []*Term
			fam := m.decls[ci.data.name]
			tps := m.typeParams(fam)
			for j, i := range ci.data.params {
				for _, p := range tps {
					if p == i {
						if j >= len(args) {
							return nil, fmt.Errorf("constructor %s is not applied to its type arguments", fn.Name)
						}
						a, err := m.typ(subst(args[j], sigma))
						if err != nil {
							return nil, err
						}
						famArgs = append(famArgs, a)
					}
				}
			}
			if _, err := m.family(ci.data.name, famArgs); err != nil {
				return nil, err
			}
			head = &Term{Kind: KVar, Name: mangle(fn.Name, famArgs), Span: fn.Span}
		case m.decls[fn.Name] != nil && (len(m.typeParams(m.decls[fn.Name])) > 0 || m.onDemand(m.decls[fn.Name])):
			d := m.decls[fn.Name]
			if len(typeArgs) != len(m.typeParams(d)) {
				return nil, fmt.Errorf("%s is applied to %d of its %d type and instance arguments", fn.Name, len(typeArgs), len(m.typeParams(d)))
			}
			head = &Term{Kind: KVar, Name: m.request(fn.Name, typeArgs), Span: fn.Span}
		}
	}
	if len(keep) == 0 {
		return head, nil
	}
	c := *t
	c.Args = append([]*Term{head}, keep...)
	c.Type = nil
	return &c, nil
}

// instanceArg is the closed instance term an instance argument denotes
// under sigma: superclass projections of known instances are reduced, the
// type arguments specialized. It names the specialization.
func (m *mono) instanceArg(k *kenv, t *Term, sigma map[string]*Term) (*Term, error) {
	t = subst(t, sigma)
	for {
		r, ok := projectInstance(m.k, track.Wrap(m.decls), t)
		if !ok {
			break
		}
		t = r
	}
	head, args := t, []*Term(nil)
	if t.Kind == KApp && len(t.Args) > 0 {
		head, args = t.Args[0], t.Args[1:]
	}
	d := m.decls[head.Name]
	if head.Kind != KVar || d == nil || !slices.Contains(d.Modifiers, "instance") || len(args) != len(d.Params) {
		return nil, fmt.Errorf("the instance argument %s is not a known instance: dictionaries are not passed at run time", t)
	}
	out := &Term{Kind: KVar, Name: head.Name, Span: t.Span}
	if len(args) == 0 {
		return out, nil
	}
	app := &Term{Kind: KApp, Args: []*Term{out}, Span: t.Span}
	for i, b := range d.Params {
		var a *Term
		var err error
		switch {
		case b.Instance:
			a, err = m.instanceArg(k, args[i], nil)
		case b.Mult == ir.Erased && isSortType(b.Type):
			a, err = m.typ(args[i])
		default:
			a = args[i]
		}
		if err != nil {
			return nil, err
		}
		app.Args = append(app.Args, a)
	}
	return app, nil
}

// projectInstance replaces a method projection of an instance known under
// sigma by the instance's method (projectInstance in structures.go).
func (m *mono) projectInstance(k *kenv, t *Term, sigma map[string]*Term) (*Term, bool) {
	if len(t.Args) == 0 || t.Args[0].Kind != KVar || hasLocal(k, t.Args[0].Name) {
		return nil, false
	}
	info, _, _, ok := projectionOf(m.k, t.Args[0].Name)
	if !ok || !info.class || len(t.Args) < len(info.tele)+2 {
		return nil, false
	}
	at := 1 + len(info.tele)
	inst, err := m.instanceArg(k, t.Args[at], sigma)
	if err != nil {
		return nil, false
	}
	c := *t
	c.Args = slices.Clone(t.Args)
	c.Args[at] = inst
	return projectInstance(m.k, track.Wrap(m.decls), &c)
}

// match specializes constructor patterns to the scrutinee's instance and
// drops their erased index variables.
func (m *mono) match(k *kenv, t *Term, sigma map[string]*Term) (*Term, error) {
	scrut, err := m.term(k, t.Args[0], sigma)
	if err != nil {
		return nil, err
	}
	var scrutTy *Term
	needType := false
	for _, cs := range t.Cases {
		if patternNeedsType(cs.Pattern) {
			needType = true
		}
	}
	if needType {
		ty, err := infer(k, t.Args[0])
		if err != nil {
			return nil, err
		}
		scrutTy = unwrapComputation(ty)
	}
	c := *t
	c.Type = nil
	c.Args = append([]*Term{scrut}, t.Args[1:]...)
	c.Cases = nil
	for _, cs := range t.Cases {
		inner := k
		if scrutTy != nil {
			ctx, absurd, err := patternContext(k, cs.Pattern, scrutTy, t.Args[0])
			if err != nil {
				return nil, err
			}
			if absurd {
				continue // unreachable: no runtime code
			}
			inner = ctx
		} else {
			for name := range patternNames(cs.Pattern) {
				inner = inner.bind(name, nil, ir.Unrestricted)
			}
		}
		pat, err := m.pattern(k, cs.Pattern, scrutTy, sigma)
		if err != nil {
			return nil, err
		}
		body, err := m.term(inner, cs.Body, sigma)
		if err != nil {
			return nil, err
		}
		nc := *cs
		nc.Pattern, nc.Body = pat, body
		c.Cases = append(c.Cases, &nc)
	}
	return &c, nil
}

// patternNeedsType reports whether specializing p needs the scrutinee's
// type: it has a constructor (renamed to the instance), a pair (whose
// erased witness is dropped) or an injection pattern in it.
func patternNeedsType(p *Pattern) bool {
	if p == nil {
		return false
	}
	switch p.Kind {
	case PatCtor, PatTuple, PatInl, PatInr:
		return true
	}
	for _, a := range p.Args {
		if patternNeedsType(a) {
			return true
		}
	}
	return false
}

// pattern renames constructor patterns to the instance of the scrutinee
// type ty and drops their erased arguments.
func (m *mono) pattern(k *kenv, p *Pattern, ty *Term, sigma map[string]*Term) (*Pattern, error) {
	if p == nil {
		return nil, nil
	}
	np := *p
	switch p.Kind {
	case PatCtor:
		ci := m.k.ctorInfo.At(p.Name)
		if ci == nil {
			return nil, fmt.Errorf("unknown constructor %s in pattern", p.Name)
		}
		info, err := ctorCase(k, ty, p)
		if err != nil {
			return nil, err
		}
		inst, err := m.typ(subst(whnfType(k, ty), sigma))
		if err != nil {
			return nil, err
		}
		np.Name = p.Name
		if inst != nil && inst.Kind == KCon && inst.Name != ci.data.name {
			np.Name = p.Name + strings.TrimPrefix(inst.Name, ci.data.name)
		}
		np.Args = nil
		np.Implicit = 0
		for i, a := range p.Args {
			if i < p.Implicit || info.binds[i].mult == ir.Erased {
				continue
			}
			na, err := m.pattern(caseContext(k, info), a, info.binds[i].typ, sigma)
			if err != nil {
				return nil, err
			}
			np.Args = append(np.Args, na)
		}
	case PatTuple:
		st := whnfType(k, ty)
		var fst *Term
		inner := k
		if a := p.Args[0]; a.Kind == PatVar && a.Name != "" {
			fst = &Term{Kind: KVar, Name: a.Name, Span: a.Span}
		}
		first, second, ok := pairTypes(st, fst)
		if !ok || len(p.Args) != 2 {
			return nil, fmt.Errorf("core: monomorphize: pair pattern against %s", ty)
		}
		if fst != nil {
			inner = k.bind(fst.Name, first, st.Binds[0].Mult)
		}
		snd, err := m.pattern(inner, p.Args[1], second, sigma)
		if err != nil || erasedWitness(st) {
			// A pair with an erased witness is its second component.
			return snd, err
		}
		fp, err := m.pattern(k, p.Args[0], first, sigma)
		if err != nil {
			return nil, err
		}
		np.Args = []*Pattern{fp, snd}
	case PatInl, PatInr:
		st := whnfType(k, ty)
		if st == nil || st.Kind != KSum || len(st.Args) != 2 || len(p.Args) != 1 {
			return nil, fmt.Errorf("core: monomorphize: injection pattern against %s", ty)
		}
		at := st.Args[0]
		if p.Kind == PatInr {
			at = st.Args[1]
		}
		na, err := m.pattern(k, p.Args[0], at, sigma)
		if err != nil {
			return nil, err
		}
		np.Args = []*Pattern{na}
	}
	return &np, nil
}
