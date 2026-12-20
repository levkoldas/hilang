package core

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"hilang/internal/core/track"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Structures, classes and instances (specification.md §1.2,
// choices.md C3).
//
// `structure S (params) where f₁ : T₁ … fₙ : Tₙ` is the single-constructor
// family
//
//	data S (params) where S.mk : (f₁ : T₁) → … → (fₙ : Tₙ) → S params
//
// marked `structure`, so later field types may mention earlier fields. Each
// field gets a projection, an ordinary total function
//
//	S.fᵢ : {params} → (self : S params) → Tᵢ[fⱼ := S.fⱼ self]
//	S.fᵢ self = match self with | S.mk f₁ … fₙ => fᵢ
//
// which the kernel requires in exactly this form, so that the normalizer
// may compare structure values up to η (nbe.go). `{ f₁ := e₁, … }` builds
// S.mk e₁ …; `e.f` and `e.i` apply the projection.
//
// `class C (a : Type) extends D a where m : T …` is a structure marked
// `class` whose fields are the superclass instances (`toD : D a`, an
// instance field) followed by the methods; its projections take the
// instance as an instance argument ([self : C a]), and a method is called
// by its bare name. A class may give default methods.
//
// `instance name? binders : C T where m args = e …` declares, for each
// method, the function `name.m` (binders, then the arguments), and the
// instance itself, `name : binders → C T = C.mk superinstances name.m…`.
// Instances form a deterministic table; two instances of a class whose
// heads unify overlap, which is an error where the second is declared. An
// instance argument is resolved at elaboration time by a depth-bounded
// search: the instances in scope (instance binders and other locals of a
// class type, and their superclass projections), then the global table,
// whose matching instance's own instance arguments are resolved
// recursively. Monomorphize specializes every function on its instance
// arguments and reduces a method projection of a known instance to a
// direct call of the instance's method (mono.go), so no dictionary exists
// at run time.

// maxInstanceDepth bounds instance search.
const maxInstanceDepth = 16

// instanceInfo is one entry of the instance table.
type instanceInfo struct {
	name   string
	class  string
	params []*Binding // the instance's binders
	head   *Term      // C T
	decl   *syntax.Decl
}

// instanceGoal is an instance argument awaiting resolution.
type instanceGoal struct {
	meta string
	typ  *Term
	k    *kenv
	span ir.Span
}

// structureData is the data declaration a structure or class stands for.
func (e *elaborator) structureData(sd *syntax.Decl) (*syntax.Decl, error) {
	class := sd.Kind == syntax.DeclClass
	mods := append(slices.Clone(sd.Modifiers), "structure")
	if class {
		mods[len(mods)-1] = "class"
	}
	result := &syntax.TypeExpr{Kind: syntax.TypeName, Name: sd.Name, Span: sd.Span}
	params := map[string]bool{}
	for _, b := range sd.Binders {
		result.Args = append(result.Args, syntax.TypeExpr{Kind: syntax.TypeName, Name: b.Name, Span: b.Span})
		params[b.Name] = true
	}
	var fields []syntax.Binder
	seen := map[string]bool{}
	for i := range sd.Extends {
		super := &sd.Extends[i]
		if super.Kind != syntax.TypeName {
			return nil, typeError(super.Span, "class %s extends %s: a superclass is a class applied to arguments", sd.Name, typeText(super))
		}
		name := super.Name
		if j := strings.LastIndexAny(name, ".:"); j >= 0 {
			name = name[j+1:]
		}
		fields = append(fields, syntax.Binder{Kind: syntax.BinderInstance, Mult: ir.Unrestricted, Name: "to" + name, Type: super, Span: super.Span})
	}
	for i := range sd.Fields {
		f := &sd.Fields[i]
		fields = append(fields, syntax.Binder{Kind: syntax.BinderExplicit, Mult: ir.Unrestricted, Name: f.Name, Type: f.Type, Span: f.Span})
	}
	for _, f := range fields {
		switch {
		case params[f.Name]:
			return nil, typeError(f.Span, "field %s of %s has the name of a parameter", f.Name, sd.Name)
		case seen[f.Name]:
			return nil, typeError(f.Span, "%s declares the field %s twice", sd.Name, f.Name)
		}
		seen[f.Name] = true
	}
	ty := result
	for i := len(fields) - 1; i >= 0; i-- {
		ty = &syntax.TypeExpr{Kind: syntax.TypeArrow, Binders: []syntax.Binder{fields[i]}, Result: ty, Span: fields[i].Span}
	}
	return &syntax.Decl{
		Kind: syntax.DeclData, Name: sd.Name, Modifiers: mods, Binders: slices.Clone(sd.Binders),
		Ctors:      []syntax.CtorDecl{{Name: sd.Name + ".mk", Type: ty, Span: sd.Span}},
		Attributes: sd.Attributes, Docs: sd.Docs, Span: sd.Span,
	}, nil
}

// structureOf is the structure a type is (after normalization), if any.
func structureOf(k *kenv, ty *Term) (*dataInfo, *ctorInfo, *Term) {
	st := whnfType(k, unwrapComputation(ty))
	if st == nil || st.Kind != KCon {
		return nil, nil, nil
	}
	info := k.data.At(st.Name)
	if info == nil || !info.structure || len(info.ctors) != 1 {
		return nil, nil, nil
	}
	return info, k.ctorInfo.At(info.ctors[0]), st
}

// projectionOf identifies a projection S.f: the structure, its
// constructor and the field's position.
func projectionOf(k *kenv, name string) (*dataInfo, *ctorInfo, int, bool) {
	i := strings.LastIndexByte(name, '.')
	if i <= 0 || k == nil {
		return nil, nil, 0, false
	}
	info := k.data.At(name[:i])
	if info == nil || !info.structure || len(info.ctors) != 1 {
		return nil, nil, 0, false
	}
	ci := k.ctorInfo.At(info.ctors[0])
	if ci == nil {
		return nil, nil, 0, false
	}
	for j, f := range ci.fields {
		if f.Name == name[i+1:] {
			return info, ci, j, true
		}
	}
	return nil, nil, 0, false
}

// selfName is a name for a projection's argument distinct from the
// structure's parameters and fields.
func selfName(info *dataInfo, ci *ctorInfo) string {
	taken := map[string]bool{}
	for _, b := range info.tele {
		taken[b.Name] = true
	}
	for _, f := range ci.fields {
		taken[f.Name] = true
	}
	name := "self"
	for n := 1; taken[name]; n++ {
		name = "self" + strconv.Itoa(n)
	}
	return name
}

// projectionApp is S.f params self, typed.
func projectionApp(k *kenv, info *dataInfo, ci *ctorInfo, i int, params []*Term, self *Term) *Term {
	name := info.name + "." + ci.fields[i].Name
	head := &Term{Kind: KVar, Name: name, Span: self.Span}
	head.Type, _ = k.globalType(name)
	out := &Term{Kind: KApp, Span: self.Span, Args: append(append([]*Term{head}, params...), self)}
	out.Type = fieldType(info, ci, i, params, self)
	out.Effect, out.Grade = self.Effect, self.Grade
	return out
}

// fieldType is the type of field i of a value self of S params: the
// declared type with the parameters and the earlier fields (as their
// projections of self) substituted.
func fieldType(info *dataInfo, ci *ctorInfo, i int, params []*Term, self *Term) *Term {
	ty := ci.fields[i].Type
	for j, b := range ci.params {
		ty = substTerm(ty, b.Name, params[j])
	}
	selfLin := termToLin(self)
	for j := i - 1; j >= 0; j-- {
		f := ci.fields[j]
		head := &Term{Kind: KVar, Name: info.name + "." + f.Name}
		app := &Term{Kind: KApp, Args: append(append([]*Term{head}, params...), self)}
		if selfLin == nil {
			ty = substTerm(ty, f.Name, app)
			continue
		}
		// In refinements the field is the atom the verification
		// conditions give the projection's call (its parameters erased).
		ty = substTermLin(ty, f.Name, app, linAtom(appKey(head.Name, []*LinExpr{selfLin})))
	}
	return ty
}

// projections generates the projection functions of a structure.
func (e *elaborator) projections(name string) ([]Decl, error) {
	info := e.data[name]
	ci := e.ctorInfo[info.ctors[0]]
	self := selfName(info, ci)
	var params, args []*Term
	var binds []*Binding
	for _, b := range info.tele {
		nb := *b
		nb.Implicit, nb.Mult = true, ir.Erased
		binds = append(binds, &nb)
		v := &Term{Kind: KVar, Name: b.Name, Type: b.Type}
		params = append(params, v)
		args = append(args, v)
	}
	selfTy := &Term{Kind: KCon, Name: name, Args: args}
	span := e.dataDecls[name].Span
	selfBind := &Binding{Name: self, Mult: ir.Unrestricted, Type: selfTy, Instance: info.class, Span: span}
	pattern := &Pattern{Kind: PatCtor, Name: ci.name}
	for _, f := range ci.fields {
		pattern.Args = append(pattern.Args, &Pattern{Kind: PatVar, Name: f.Name, Lit: f.Name})
	}
	var out []Decl
	for i, f := range ci.fields {
		pname := name + "." + f.Name
		if _, clash := e.globals[pname]; clash {
			return nil, typeError(span, "the projection %s of %s clashes with another declaration", pname, name)
		}
		selfVar := &Term{Kind: KVar, Name: self, Type: selfTy}
		res := fieldType(info, ci, i, params, selfVar)
		field := &Term{Kind: KVar, Name: f.Name, Type: f.Type}
		body := &Term{Kind: KMatch, Args: []*Term{selfVar}, Type: res,
			Cases: []*Case{{Pattern: pattern, Body: field}}}
		d := Decl{Kind: "fn", Name: pname, Modifiers: []string{"total"},
			Params: append(slices.Clone(binds), selfBind), Result: res,
			Effect: Row{Closed: true}, Grade: gradeZero(), Body: body, Span: span}
		e.globals[pname] = signatureOf(&d)
		out = append(out, d)
	}
	return out, nil
}

// isCanonicalProjection reports whether d is field i's projection in the
// generated form the normalizer's η rule relies on.
func isCanonicalProjection(info *dataInfo, ci *ctorInfo, i int, d *Decl) bool {
	if d.Kind != "fn" || len(d.Params) != len(info.tele)+1 || d.Body == nil || d.isPartial() {
		return false
	}
	for j, b := range d.Params[:len(info.tele)] {
		if !b.Implicit || b.Mult != ir.Erased || b.Name != info.tele[j].Name {
			return false
		}
	}
	self := d.Params[len(info.tele)]
	st := self.Type
	if st == nil || st.Kind != KCon || st.Name != info.name || len(st.Args) != len(info.tele) {
		return false
	}
	for j, a := range st.Args {
		if a.Kind != KVar || a.Name != info.tele[j].Name {
			return false
		}
	}
	b := d.Body
	if b.Kind != KMatch || len(b.Args) != 1 || b.Args[0].Kind != KVar || b.Args[0].Name != self.Name || len(b.Cases) != 1 {
		return false
	}
	p := b.Cases[0].Pattern
	if p == nil || p.Kind != PatCtor || p.Name != ci.name || p.Implicit != 0 || len(p.Args) != len(ci.fields) {
		return false
	}
	seen := map[string]bool{}
	for _, a := range p.Args {
		if a.Kind != PatVar || seen[a.Name] || a.Name == self.Name {
			return false
		}
		seen[a.Name] = true
	}
	body := b.Cases[0].Body
	return body != nil && body.Kind == KVar && body.Name == p.Args[i].Name
}

// checkProjections requires every structure's projections, in their
// generated form.
func checkProjections(k *kenv, decls *track.Table[*Decl]) error {
	for _, info := range k.data.All() {
		if !info.structure || len(info.ctors) != 1 {
			continue
		}
		ci := k.ctorInfo.At(info.ctors[0])
		for i, f := range ci.fields {
			name := info.name + "." + f.Name
			d := decls.At(name)
			if d == nil || !isCanonicalProjection(info, ci, i, d) {
				return fmt.Errorf("core: structure %s needs its projection %s in the generated form", info.name, name)
			}
		}
	}
	return nil
}

// --- Elaboration of records and field access. ---

// qualified resolves a dotted name written as field access on a name
// (`Point.mk`, `Ord.le`) to the global it names.
func (e *elaborator) qualified(k *kenv, x *syntax.Expr) (string, bool) {
	if x == nil || x.Kind != syntax.ExprField {
		return "", false
	}
	var prefix string
	switch v := x.Value; {
	case v.Kind == syntax.ExprIdent && !hasBinding(k, v.Name):
		prefix = v.Name
	case v.Kind == syntax.ExprField:
		p, ok := e.qualified(k, v)
		if !ok {
			p = e.qualifiedPrefix(v)
			if p == "" {
				return "", false
			}
		}
		prefix = p
	default:
		return "", false
	}
	name := prefix + "." + x.Name
	if _, ok := k.globalType(e.canon(name)); ok {
		return name, true
	}
	if findOperation(e.kernel.effects, name) != nil {
		return name, true
	}
	return "", false
}

// qualifiedPrefix renders a chain of field accesses on a name that is not
// bound locally as a dotted name.
func (e *elaborator) qualifiedPrefix(x *syntax.Expr) string {
	switch x.Kind {
	case syntax.ExprIdent:
		return x.Name
	case syntax.ExprField:
		if p := e.qualifiedPrefix(x.Value); p != "" {
			return p + "." + x.Name
		}
	}
	return ""
}

// resolveGlobal is the canonical global a name denotes: a declaration, or
// the projection of a class method called by its bare name.
func (e *elaborator) resolveGlobal(k *kenv, name string) (string, *Term, bool) {
	c := e.canon(name)
	if g, ok := k.globalType(c); ok {
		return c, g, true
	}
	if p, ok := e.methods[c]; ok {
		g, ok := k.globalType(p)
		return p, g, ok
	}
	return "", nil, false
}

// elabField elaborates `e.f` and `e.i`: a projection of a structure, a
// component of a pair, or a qualified name.
func (e *elaborator) elabField(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	if name, ok := e.qualified(k, x); ok {
		id := &syntax.Expr{Kind: syntax.ExprIdent, Name: name, Span: x.Span}
		if want != nil {
			return e.checkExpr(k, id, want)
		}
		return e.inferExpr(k, id)
	}
	inner, err := e.inferExpr(k, x.Value)
	if err != nil {
		return nil, err
	}
	if info, ci, st := structureOf(k, inner.Type); info != nil {
		i := -1
		if n, err := strconv.Atoi(x.Name); err == nil {
			if n < 1 || n > len(ci.fields) {
				return nil, typeError(x.Span, "%s has %d fields, not %d", info.name, len(ci.fields), n)
			}
			i = n - 1
		} else {
			for j, f := range ci.fields {
				if f.Name == x.Name {
					i = j
				}
			}
		}
		if i < 0 {
			return nil, typeError(x.Span, "%s has no field %s", st, x.Name)
		}
		var params []*Term
		for _, p := range info.params {
			params = append(params, st.Args[p])
		}
		out := projectionApp(k, info, ci, i, params, inner)
		out.ID, out.Span = e.nextNodeID(), x.Span
		return out, nil
	}
	out := e.node(KProj, x.Span)
	out.Args = []*Term{inner}
	sigma := whnfType(k, unwrapComputation(inner.Type))
	first, second, ok := pairTypes(sigma, &Term{Kind: KProj, Value: 1, Args: []*Term{inner}, Span: x.Span})
	switch {
	case ok && x.Name == "1":
		out.Value, out.Type = 1, first
	case ok && x.Name == "2":
		out.Value, out.Type = 2, second
	case ok:
		return nil, typeError(x.Span, "%s.%s projects a pair of type %s, whose components are .1 and .2", exprText(x.Value), x.Name, inner.Type)
	default:
		return nil, typeError(x.Span, "%s has no field %s: its type %s is neither a structure nor a pair", exprText(x.Value), x.Name, inner.Type)
	}
	out.Effect, out.Grade = inner.Effect, inner.Grade
	return out, nil
}

func (e *elaborator) nextNodeID() ir.NodeID {
	e.nextID++
	return e.nextID
}

// elabRecord elaborates `{ f := e, … }` as the structure's constructor
// applied to the fields in declaration order; the initializers are
// evaluated in the order written.
func (e *elaborator) elabRecord(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	var info *dataInfo
	if want != nil {
		info, _, _ = structureOf(k, want)
	}
	if info == nil {
		var candidates []*dataInfo
		for _, d := range e.data {
			if d.structure && !d.class && sameFieldNames(e.ctorInfo[d.ctors[0]], x.Inits) {
				candidates = append(candidates, d)
			}
		}
		slices.SortFunc(candidates, func(a, b *dataInfo) int { return a.order - b.order })
		switch len(candidates) {
		case 0:
			return nil, typeError(x.Span, "no structure has exactly the fields of this record")
		case 1:
			info = candidates[0]
		default:
			return nil, typeError(x.Span, "the record's fields fit both %s and %s; give its type", candidates[0].name, candidates[1].name)
		}
	}
	ci := e.ctorInfo[info.ctors[0]]
	inits := map[string]*syntax.FieldInit{}
	for i := range x.Inits {
		in := &x.Inits[i]
		if inits[in.Name] != nil {
			return nil, typeError(in.Span, "the record sets %s twice", in.Name)
		}
		if !slices.ContainsFunc(ci.fields, func(f *Binding) bool { return f.Name == in.Name }) {
			return nil, typeError(in.Span, "%s has no field %s", info.name, in.Name)
		}
		inits[in.Name] = in
	}
	app := &syntax.Expr{Kind: syntax.ExprApp, Fn: &syntax.Expr{Kind: syntax.ExprIdent, Name: ci.name, Span: x.Span}, Span: x.Span}
	inOrder := true
	for i, f := range ci.fields {
		in := inits[f.Name]
		if in == nil {
			return nil, typeError(x.Span, "the record does not set the field %s of %s", f.Name, info.name)
		}
		if x.Inits[i].Name != f.Name {
			inOrder = false
		}
		app.Args = append(app.Args, in.Value)
	}
	var built *syntax.Expr = app
	if len(app.Args) == 0 {
		built = app.Fn
	}
	if !inOrder {
		// Bind the initializers in the order written, then build.
		names := map[string]string{}
		for _, in := range x.Inits {
			names[in.Name] = "$" + in.Name
		}
		for i, f := range ci.fields {
			app.Args[i] = &syntax.Expr{Kind: syntax.ExprIdent, Name: names[f.Name], Span: inits[f.Name].Span}
		}
		for i := len(x.Inits) - 1; i >= 0; i-- {
			in := x.Inits[i]
			built = &syntax.Expr{Kind: syntax.ExprLet, Name: names[in.Name], Mult: ir.Unrestricted, Value: in.Value, Body: built, Span: x.Span}
		}
	}
	if want != nil {
		return e.checkExpr(k, built, want)
	}
	return e.inferExpr(k, built)
}

func sameFieldNames(ci *ctorInfo, inits []syntax.FieldInit) bool {
	if ci == nil || len(ci.fields) != len(inits) {
		return false
	}
	for _, in := range inits {
		if !slices.ContainsFunc(ci.fields, func(f *Binding) bool { return f.Name == in.Name }) {
			return false
		}
	}
	return true
}

// --- Classes. ---

// registerClass records a class's methods (callable by their bare names)
// and default methods.
func (e *elaborator) registerClass(sd *syntax.Decl) error {
	ci := e.ctorInfo[sd.Name+".mk"]
	for _, f := range ci.fields {
		if f.Instance {
			continue
		}
		if prev, clash := e.methods[f.Name]; clash {
			return typeError(sd.Span, "method %s of %s is also a method of %s", f.Name, sd.Name, strings.TrimSuffix(prev, "."+f.Name))
		}
		e.methods[f.Name] = sd.Name + "." + f.Name
	}
	defaults := map[string]*syntax.Clause{}
	for i := range sd.Clauses {
		c := &sd.Clauses[i]
		j := slices.IndexFunc(ci.fields, func(f *Binding) bool { return f.Name == c.Name && !f.Instance })
		if j < 0 {
			return typeError(c.Span, "%s defines a default for %s, which is not one of its methods", sd.Name, c.Name)
		}
		if defaults[c.Name] != nil {
			return typeError(c.Span, "%s defines the default of %s twice", sd.Name, c.Name)
		}
		defaults[c.Name] = c
		name := defaultName(sd.Name, c.Name)
		if _, clash := e.globals[name]; clash {
			return typeError(c.Span, "the default %s clashes with another declaration", name)
		}
		params, ty := e.defaultSignature(sd.Name, j)
		for k := len(params) - 1; k >= 0; k-- {
			ty = &Term{Kind: KPi, Binds: []*Binding{params[k]}, Args: []*Term{ty}, Type: &Term{Kind: KType}}
		}
		e.globals[name] = ty
	}
	e.classDefaults[sd.Name] = defaults
	return nil
}

// defaultName names the function holding a class's default for a method.
func defaultName(class, method string) string { return class + "." + method + ".default" }

// defaultSignature is the parameters of a default method's function —
// the class parameters (erased) and the instance it is the default for —
// and the method's type at them.
func (e *elaborator) defaultSignature(class string, i int) ([]*Binding, *Term) {
	info := e.data[class]
	ci := e.ctorInfo[info.ctors[0]]
	var params []*Binding
	var args []*Term
	for _, b := range info.tele {
		nb := *b
		nb.Implicit, nb.Mult = true, ir.Erased
		params = append(params, &nb)
		args = append(args, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
	}
	self := selfName(info, ci)
	selfTy := &Term{Kind: KCon, Name: class, Args: args}
	params = append(params, &Binding{Name: self, Mult: ir.Unrestricted, Type: selfTy, Instance: true})
	return params, fieldType(info, ci, i, args, &Term{Kind: KVar, Name: self, Type: selfTy})
}

// elabDefaults elaborates a class's default methods, each a function of
// the instance it completes.
func (e *elaborator) elabDefaults(sd *syntax.Decl) ([]Decl, error) {
	info := e.data[sd.Name]
	ci := e.ctorInfo[info.ctors[0]]
	var out []Decl
	for i, f := range ci.fields {
		c := e.classDefaults[sd.Name][f.Name]
		if c == nil {
			continue
		}
		params, ty := e.defaultSignature(sd.Name, i)
		k := e.bindAll(e.env(), params)
		d, err := e.elabMethod(defaultName(sd.Name, f.Name), params, sd.Name, f.Name, ty, c, k)
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, nil
}

// --- Instances. ---

// registerInstance elaborates an instance's header, adds it to the
// instance table and declares its methods' and its own signatures.
func (e *elaborator) registerInstance(sd *syntax.Decl) error {
	binds, k, err := e.declBinders(sd, e.env())
	if err != nil {
		return err
	}
	head, err := e.elabType(sd.Result, k, map[string]bool{})
	if err != nil {
		return err
	}
	info, _, st := structureOf(k, head)
	if info == nil || !info.class {
		return typeError(sd.Result.Span, "instance of %s: %s is not a class", head, head)
	}
	name := sd.Name
	if name == "" {
		name = e.instanceName(info.name, st)
	} else if _, clash := e.globals[name]; clash {
		return typeError(sd.Span, "instance %s clashes with another declaration", name)
	}
	inst := &instanceInfo{name: name, class: info.name, params: binds, head: st, decl: sd}
	for _, other := range e.instances {
		if other.class != inst.class {
			continue
		}
		if common, ok := overlap(other, inst); ok {
			return typeError(sd.Span, "instance %s overlaps instance %s: both provide %s", name, other.name, common)
		}
	}
	e.instances = append(e.instances, inst)
	e.instanceOf[sd] = inst
	sig := st
	for i := len(binds) - 1; i >= 0; i-- {
		sig = &Term{Kind: KPi, Binds: []*Binding{binds[i]}, Args: []*Term{sig}, Type: &Term{Kind: KType}}
	}
	e.globals[name] = sig
	ci := e.ctorInfo[info.ctors[0]]
	for i, f := range ci.fields {
		if f.Instance {
			continue
		}
		m := name + "." + f.Name
		if _, clash := e.globals[m]; clash {
			return typeError(sd.Span, "the method %s of instance %s clashes with another declaration", m, name)
		}
		ty := e.methodType(inst, i)
		for j := len(binds) - 1; j >= 0; j-- {
			ty = &Term{Kind: KPi, Binds: []*Binding{binds[j]}, Args: []*Term{ty}, Type: &Term{Kind: KType}}
		}
		e.globals[m] = ty
	}
	return nil
}

// instanceName names an anonymous instance after its class and the heads
// of its type arguments (instOrdInt, instShowList), made unique.
func (e *elaborator) instanceName(class string, head *Term) string {
	var b strings.Builder
	b.WriteString("inst")
	b.WriteString(class[strings.LastIndexAny(class, ".:")+1:])
	for _, a := range head.Args {
		var part string
		switch {
		case a.Kind == KCon:
			part = a.Name[strings.LastIndexAny(a.Name, ".:")+1:]
		case a.Kind == KVar && a.Name != "":
			r := []rune(a.Name)
			r[0] = unicode.ToUpper(r[0])
			part = string(r)
		default:
			part = a.Kind.String()
		}
		b.WriteString(part)
	}
	name := b.String()
	for n := 1; ; n++ {
		if _, clash := e.globals[name]; !clash {
			return name
		}
		name = b.String() + strconv.Itoa(n)
	}
}

// instantiate replaces an instance's implicit parameters by fresh
// metavariables of ms in its head; args holds them (nil at the instance
// parameters, which are resolved once the head matches).
func (inst *instanceInfo) instantiate(ms *metaStore) (head *Term, args []*Term) {
	sub := map[string]*Term{}
	for _, b := range inst.params {
		var a *Term
		if !b.Instance {
			a = ms.fresh(ir.Span{})
			a.Type = subst(b.Type, sub)
			sub[b.Name] = a
		}
		args = append(args, a)
	}
	return subst(inst.head, sub), args
}

// overlap reports whether two instances of a class apply to a common
// type, and that type.
func overlap(a, b *instanceInfo) (*Term, bool) {
	ms := newMetaStore()
	ha, _ := a.instantiate(ms)
	hb, _ := b.instantiate(ms)
	if err := ms.unify(ha, hb, nil); err != nil {
		return nil, false
	}
	common, _ := ms.zonk(ha)
	return common, true
}

// methodType is the type of method i of an instance's class at the
// instance's type arguments; earlier fields are the instance's own.
func (e *elaborator) methodType(inst *instanceInfo, i int) *Term {
	info := e.data[inst.class]
	ci := e.ctorInfo[info.ctors[0]]
	var params []*Term
	for _, p := range info.params {
		params = append(params, inst.head.Args[p])
	}
	return fieldType(info, ci, i, params, e.instanceSelf(inst))
}

// instanceSelf is the instance applied to its own binders.
func (e *elaborator) instanceSelf(inst *instanceInfo) *Term {
	self := &Term{Kind: KVar, Name: inst.name, Type: e.globals[inst.name]}
	if len(inst.params) == 0 {
		self.Type = inst.head
		return self
	}
	out := &Term{Kind: KApp, Args: []*Term{self}, Type: inst.head}
	for _, b := range inst.params {
		out.Args = append(out.Args, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
	}
	return out
}

// solveInstances resolves the instance arguments of an application.
func (e *elaborator) solveInstances(ms *metaStore) error {
	for _, g := range ms.goals {
		if _, done := ms.sol[g.meta]; done {
			continue
		}
		ty, pending := ms.zonk(g.typ)
		if pending {
			return typeError(g.span, "cannot determine which instance of %s is needed here", ty)
		}
		inst, err := e.resolveInstance(g.k, ty, g.span, 0)
		if err != nil {
			return err
		}
		ms.sol[g.meta] = inst
	}
	ms.goals = nil
	return nil
}

// resolveInstance finds the instance of a class type: one in scope, else
// the global instance that matches, its own instance arguments resolved
// recursively.
func (e *elaborator) resolveInstance(k *kenv, goal *Term, span ir.Span, depth int) (*Term, error) {
	if depth > maxInstanceDepth {
		return nil, typeError(span, "instance search for %s exceeds depth %d", goal, maxInstanceDepth)
	}
	info, _, st := structureOf(k, goal)
	if info == nil || !info.class {
		return nil, typeError(span, "%s is not a class: no instance can be searched for it", goal)
	}
	for i := len(k.bindings) - 1; i >= 0; i-- {
		b := &k.bindings[i]
		v := &Term{Kind: KVar, Name: b.Name, Type: b.Type, Span: span}
		if t := localInstance(k, v, b.Type, st, maxInstanceDepth-depth); t != nil {
			return t, nil
		}
	}
	for _, inst := range e.instances {
		if inst.class != info.name {
			continue
		}
		ms := newMetaStore()
		head, args := inst.instantiate(ms)
		if ms.unify(head, st, nil) != nil {
			continue
		}
		sub := map[string]*Term{}
		for i, b := range inst.params {
			if !b.Instance {
				a, open := ms.zonk(args[i])
				if open {
					return nil, typeError(span, "instance %s for %s leaves its parameter %s undetermined", inst.name, st, b.Name)
				}
				args[i] = a
			} else {
				need := subst(b.Type, sub)
				a, err := e.resolveInstance(k, need, span, depth+1)
				if err != nil {
					return nil, typeError(span, "instance %s for %s needs an instance of %s: %v", inst.name, st, need, err)
				}
				args[i] = a
			}
			sub[b.Name] = args[i]
		}
		out := &Term{Kind: KVar, Name: inst.name, Span: span}
		out.Type, _ = k.globalType(inst.name)
		if len(args) > 0 {
			out = &Term{Kind: KApp, Args: append([]*Term{out}, args...), Span: span, Type: st}
		} else {
			out.Type = st
		}
		return out, nil
	}
	return nil, typeError(span, "no instance of %s", st)
}

// localInstance finds an instance of goal in v (a local of type ty) or,
// within the depth budget, in its superclass projections.
func localInstance(k *kenv, v, ty, goal *Term, budget int) *Term {
	if ty == nil || budget <= 0 {
		return nil
	}
	info, ci, st := structureOf(k, ty)
	if info == nil || !info.class {
		return nil
	}
	if defEqIn(k, st, goal) {
		return v
	}
	var params []*Term
	for _, p := range info.params {
		params = append(params, st.Args[p])
	}
	for i, f := range ci.fields {
		if !f.Instance {
			continue
		}
		super := projectionApp(k, info, ci, i, params, v)
		if t := localInstance(k, super, super.Type, goal, budget-1); t != nil {
			return t
		}
	}
	return nil
}

// elabInstance elaborates an instance's methods and the instance itself.
func (e *elaborator) elabInstance(sd *syntax.Decl) ([]Decl, error) {
	inst := e.instanceOf[sd]
	info := e.data[inst.class]
	ci := e.ctorInfo[info.ctors[0]]
	k := e.bindAll(e.env(), inst.params)
	clauses := map[string]*syntax.Clause{}
	for i := range sd.Clauses {
		c := &sd.Clauses[i]
		if !slices.ContainsFunc(ci.fields, func(f *Binding) bool { return f.Name == c.Name && !f.Instance }) {
			return nil, typeError(c.Span, "%s is not a method of %s", c.Name, inst.class)
		}
		if clauses[c.Name] != nil {
			return nil, typeError(c.Span, "instance %s defines %s twice", inst.name, c.Name)
		}
		clauses[c.Name] = c
	}
	var params []*Term
	for _, p := range info.params {
		params = append(params, inst.head.Args[p])
	}
	ctor := &Term{Kind: KVar, Name: ci.name, Span: sd.Span}
	ctor.Type, _ = k.globalType(ci.name)
	value := &Term{Kind: KApp, Args: append([]*Term{ctor}, params...), Type: inst.head, Span: sd.Span}
	var out []Decl
	for i, f := range ci.fields {
		ty := e.methodType(inst, i)
		if f.Instance {
			super, err := e.resolveInstance(k, ty, sd.Span, 0)
			if err != nil {
				return nil, err
			}
			value.Args = append(value.Args, super)
			continue
		}
		var d Decl
		if c := clauses[f.Name]; c != nil {
			var err error
			if d, err = e.elabMethod(inst.name+"."+f.Name, inst.params, inst.class, f.Name, ty, c, k); err != nil {
				return nil, err
			}
		} else {
			def := defaultName(inst.class, f.Name)
			defTy, ok := k.globalType(def)
			if !ok {
				return nil, typeError(sd.Span, "instance %s does not define the method %s of %s", inst.name, f.Name, inst.class)
			}
			d = e.defaultMethod(inst, f.Name, def, defTy, params, ty, sd.Span)
		}
		out = append(out, d)
		e.globals[d.Name] = signatureOf(&d)
		ref := &Term{Kind: KVar, Name: d.Name, Span: d.Span}
		ref.Type, _ = k.globalType(d.Name)
		if len(inst.params) > 0 {
			ref = &Term{Kind: KApp, Args: []*Term{ref}, Type: ty, Span: d.Span}
			for _, b := range inst.params {
				ref.Args = append(ref.Args, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
			}
		}
		value.Args = append(value.Args, ref)
	}
	var proofs []*Field
	for _, law := range info.laws {
		proofs = append(proofs, &Field{Name: inst.name + "." + lawShortName(info.name, law), Span: sd.Span})
	}
	out = append(out, Decl{Kind: "fn", Name: inst.name, Modifiers: []string{"instance"},
		Params: inst.params, Result: inst.head, Effect: Row{Closed: true}, Grade: gradeZero(),
		Body: value, Fields: proofs, Span: sd.Span})
	return out, nil
}

// defaultMethod is the method m of an instance that takes the class's
// default: inst.m binders args = C.m.default params inst args. (The
// instance itself holds inst.m, so it never applies itself.)
func (e *elaborator) defaultMethod(inst *instanceInfo, m, def string, defTy *Term, params []*Term, ty *Term, span ir.Span) Decl {
	d := Decl{Kind: "fn", Name: inst.name + "." + m, Span: span, Effect: Row{Closed: true}, Grade: gradeZero()}
	for _, b := range inst.params {
		nb := *b
		d.Params = append(d.Params, &nb)
	}
	call := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: def, Type: defTy}}, Span: span}
	call.Args = append(call.Args, params...)
	call.Args = append(call.Args, e.instanceSelf(inst))
	for i := 0; ; i++ {
		ty = unwrapComputation(ty)
		b, rest, ok := piHead(ty)
		if !ok {
			break
		}
		d.Effect = rowUnion(d.Effect, latentRow(ty))
		name := "$arg" + strconv.Itoa(i)
		v := &Term{Kind: KVar, Name: name, Type: b.Type}
		d.Params = append(d.Params, &Binding{Name: name, Mult: b.Mult, Type: b.Type, Implicit: b.Implicit, Instance: b.Instance, Span: span})
		call.Args = append(call.Args, v)
		ty = substTerm(rest, b.Name, v)
	}
	call.Type, call.Effect = ty, d.Effect
	d.Result, d.Body = ty, call
	return d
}

// elabMethod elaborates one method definition `m args = body` — an
// instance's, or a class's default — as the function name: the given
// parameters (the instance's binders, or the default's class parameters
// and instance), then one parameter per argument, at the method's type
// ty. An argument that is not a variable is matched against.
func (e *elaborator) elabMethod(name string, params []*Binding, class, method string, ty *Term, c *syntax.Clause, k *kenv) (Decl, error) {
	d := Decl{Kind: "fn", Name: name, Span: c.Span, Effect: Row{Closed: true}}
	for _, b := range params {
		nb := *b
		d.Params = append(d.Params, &nb)
	}
	body := c.Body
	var cases []*syntax.Expr
	for i := 0; i < len(c.Patterns) || isImplicitPi(ty); {
		ty = unwrapComputation(ty)
		b, rest, ok := piHead(ty)
		if !ok {
			return d, typeError(c.Span, "method %s of %s takes %d arguments, not %d", method, class, i, len(c.Patterns))
		}
		d.Effect = latentRow(ty)
		name := b.Name
		if !b.Implicit {
			p := &c.Patterns[i]
			i++
			switch {
			case p.Kind == syntax.PatternIdent && e.ctors[e.canon(p.Name)] == nil:
				name = p.Name
			default:
				name = "$arg" + strconv.Itoa(i)
				cases = append(cases, &syntax.Expr{Kind: syntax.ExprMatch, Span: p.Span,
					Scrut: &syntax.Expr{Kind: syntax.ExprIdent, Name: name, Span: p.Span},
					Cases: []syntax.MatchCase{{Patterns: []syntax.Pattern{*p}, Span: p.Span}}})
			}
		}
		param := &Binding{Name: name, Mult: b.Mult, Type: b.Type, Implicit: b.Implicit, Instance: b.Instance, Span: c.Span}
		d.Params = append(d.Params, param)
		ty = substTerm(rest, b.Name, &Term{Kind: KVar, Name: name, Type: b.Type})
	}
	for i := len(cases) - 1; i >= 0; i-- {
		cases[i].Cases[0].Body = body
		body = cases[i]
	}
	d.Result = ty
	if ty != nil && ty.Kind == KComputation {
		d.Effect = rowUnion(d.Effect, ty.Effect)
	}
	inner := e.bindAll(k, d.Params[len(params):])
	e.rowExpect = d.Effect
	t, err := e.checkExpr(inner, body, d.Result)
	if err != nil {
		return d, err
	}
	if err := subeffect(t.Effect, d.Effect, t.Grade, t.Grade); err != nil {
		return d, typeError(c.Span, "method %s of %s: %v", method, name, err)
	}
	d.Body, d.Grade = t, t.Grade
	return d, nil
}

func isImplicitPi(t *Term) bool {
	b, _, ok := piHead(unwrapComputation(t))
	return ok && b.Implicit
}

// --- Instance values. ---

// instanceFields reads the fields of a known instance: an application of
// an instance declaration (whose body is the class constructor applied to
// the fields), or a superclass projection of one.
func instanceFields(k *kenv, defs *track.Table[*Decl], self *Term, depth int) ([]*Term, bool) {
	if self == nil || depth > maxInstanceDepth {
		return nil, false
	}
	head, args := self, []*Term(nil)
	if self.Kind == KApp && len(self.Args) > 0 {
		head, args = self.Args[0], self.Args[1:]
	}
	if head.Kind != KVar {
		return nil, false
	}
	if info, _, i, ok := projectionOf(k, head.Name); ok && info.class && len(args) == len(info.tele)+1 {
		fields, ok := instanceFields(k, defs, args[len(info.tele)], depth+1)
		if !ok || i >= len(fields) {
			return nil, false
		}
		return instanceFields(k, defs, fields[i], depth+1)
	}
	d := defs.At(head.Name)
	if d == nil || !slices.Contains(d.Modifiers, "instance") || len(args) != len(d.Params) || d.Body == nil {
		return nil, false
	}
	body := d.Body
	if body.Kind != KApp || len(body.Args) == 0 || body.Args[0].Kind != KVar {
		return nil, false
	}
	ci := k.ctorInfo.At(body.Args[0].Name)
	if ci == nil || !ci.data.class || len(body.Args) != 1+len(ci.params)+len(ci.fields) {
		return nil, false
	}
	sub := map[string]*Term{}
	for i, b := range d.Params {
		sub[b.Name] = args[i]
	}
	fields := make([]*Term, len(ci.fields))
	for i, f := range body.Args[1+len(ci.params):] {
		fields[i] = subst(f, sub)
	}
	return fields, true
}

// projectInstance reduces a method (or superclass) projection of a known
// instance, C.f params inst rest…, to the instance's field applied to
// rest…: the call the method stands for.
func projectInstance(k *kenv, defs *track.Table[*Decl], t *Term) (*Term, bool) {
	if t == nil || t.Kind != KApp || len(t.Args) == 0 || t.Args[0].Kind != KVar {
		return nil, false
	}
	info, _, i, ok := projectionOf(k, t.Args[0].Name)
	if !ok || !info.class || len(t.Args) < len(info.tele)+2 {
		return nil, false
	}
	fields, ok := instanceFields(k, defs, t.Args[1+len(info.tele)], 0)
	if !ok {
		return nil, false
	}
	f, rest := fields[i], t.Args[2+len(info.tele):]
	if len(rest) == 0 {
		return f, true
	}
	out := &Term{Kind: KApp, Span: t.Span, Type: t.Type, Effect: t.Effect, Grade: t.Grade}
	if f.Kind == KApp {
		out.Args = append(slices.Clone(f.Args), rest...)
	} else {
		out.Args = append([]*Term{f}, rest...)
	}
	return out, true
}

// registerLinked adds the structures, classes and instances of an
// imported module (its declarations renamed by ren) to the elaborator's
// tables.
func (e *elaborator) registerLinked(md ModuleData, ren map[string]string) error {
	for i := range md.Decls {
		d := &md.Decls[i]
		name := d.Name
		if n, ok := ren[name]; ok {
			name = n
		}
		switch {
		case d.Kind == "data" && slices.Contains(d.Modifiers, "class"):
			ci := e.ctorInfo[name+".mk"]
			if ci == nil {
				continue
			}
			prefix := ""
			if j := strings.LastIndex(name, "::"); j >= 0 {
				prefix = name[:j+2]
			}
			for _, f := range ci.fields {
				if !f.Instance {
					e.methods[prefix+f.Name] = name + "." + f.Name
				}
			}
		case d.Kind == "fn" && slices.Contains(d.Modifiers, "instance"):
			inst := &instanceInfo{name: name, params: e.decls[name].Params, head: e.decls[name].Result}
			info, _, st := structureOf(e.env(), inst.head)
			if info == nil || !info.class {
				return fmt.Errorf("core: imported instance %s does not build a class", name)
			}
			inst.class, inst.head = info.name, st
			for _, other := range e.instances {
				if other.class != inst.class || other.name == inst.name {
					continue
				}
				if common, ok := overlap(other, inst); ok {
					return fmt.Errorf("core: imported instance %s overlaps instance %s: both provide %s", name, other.name, common)
				}
			}
			if !slices.ContainsFunc(e.instances, func(o *instanceInfo) bool { return o.name == inst.name }) {
				e.instances = append(e.instances, inst)
			}
		}
	}
	return nil
}

// --- Laws. ---

// registerLaws elaborates a class's laws, `@[law] theorem name binders :
// φ` in its body: each the theorem C.name, without a proof, over the
// class's parameters (erased), the instance [self : C params] and the
// law's binders, whose statement applies the methods to self (lawful.go).
func (e *elaborator) registerLaws(sd *syntax.Decl) error {
	info := e.data[sd.Name]
	ci := e.ctorInfo[info.ctors[0]]
	self := selfName(info, ci)
	var params []*Binding
	var args []*Term
	for _, b := range info.tele {
		nb := *b
		nb.Implicit, nb.Mult = true, ir.Erased
		params = append(params, &nb)
		args = append(args, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
	}
	params = append(params, &Binding{Name: self, Mult: ir.Unrestricted, Type: &Term{Kind: KCon, Name: sd.Name, Args: args}, Instance: true, Span: sd.Span})
	k := e.bindAll(e.env(), params)
	var names []string
	for i := range sd.Where {
		w := &sd.Where[i]
		if w.Kind != syntax.DeclTheorem || w.Proof != nil || len(w.Attributes) != 1 || len(w.Attributes[0].Args) != 1 ||
			!HasSyntaxAttr(w.Attributes, "law") {
			return typeError(w.Span, "a law of class %s is written `@[law] theorem name binders : statement`, without a proof", sd.Name)
		}
		name := sd.Name + "." + w.Name
		if _, clash := e.globals[name]; clash || slices.Contains(names, name) {
			return typeError(w.Span, "the law %s clashes with another declaration", name)
		}
		if slices.ContainsFunc(w.Binders, func(b syntax.Binder) bool { return b.Name == self }) {
			return typeError(w.Span, "law %s binds %s, the name of its class's instance", name, self)
		}
		binds, lk, err := e.declBinders(w, k)
		if err != nil {
			return err
		}
		result, err := e.elabType(w.Result, lk, map[string]bool{})
		if err != nil {
			return err
		}
		d := &Decl{Kind: "theorem", Name: name, Modifiers: []string{modClassLaw}, Params: append(slices.Clip(params), binds...), Result: result, Span: w.Span}
		if _, ok := theoremGoal(d); !ok {
			return typeError(w.Span, "law %s does not state a proposition of the refinement logic", name)
		}
		e.globals[name] = signatureOf(d)
		e.decls[name] = d
		names = append(names, name)
	}
	info.laws = names
	return nil
}

// classLawDecls are a class's data declaration listing its laws, and the
// laws.
func (e *elaborator) classLawDecls(d *Decl) []Decl {
	info := e.data[d.Name]
	var out []Decl
	for _, name := range info.laws {
		d.Fields = append(d.Fields, &Field{Name: name, Span: e.decls[name].Span})
		out = append(out, *e.decls[name])
	}
	return out
}

// elabInstanceLaws proves each law of an instance's class at the
// instance, after the instance: by the instance's `theorem name := proof`
// for it, else automatically. A law not proved is an error at the
// instance (or at its proof).
func (e *elaborator) elabInstanceLaws(sd *syntax.Decl) error {
	inst := e.instanceOf[sd]
	info := e.data[inst.class]
	idecl := e.decls[inst.name]
	given := map[string]*syntax.Decl{}
	for i := range sd.Where {
		w := &sd.Where[i]
		if !slices.Contains(info.laws, inst.class+"."+w.Name) {
			return typeError(w.Span, "%s is not a law of %s", w.Name, inst.class)
		}
		if given[w.Name] != nil {
			return typeError(w.Span, "instance %s proves %s twice", inst.name, w.Name)
		}
		given[w.Name] = w
	}
	for _, lawName := range info.laws {
		law := e.decls[lawName]
		_, n, err := classOfLaw(e.env(), law)
		if err != nil {
			return typeError(sd.Span, "%v", err)
		}
		params, result, err := instanceLaw(info, n, law, idecl)
		if err != nil {
			return typeError(sd.Span, "%v", err)
		}
		short := lawShortName(info.name, lawName)
		d := Decl{Kind: "theorem", Name: inst.name + "." + short, Modifiers: []string{modInstanceLaw}, Params: params, Result: result, Span: sd.Span}
		w := given[short]
		if w != nil {
			d.Span = w.Span
		}
		goal, ok := theoremGoal(&d)
		if !ok {
			return typeError(d.Span, "law %s does not state a proposition at %s", lawName, inst.name)
		}
		e.budget, e.solvers = 0, nil
		env := e.proofEnv()
		c := declContext(&d)
		var proof *Proof
		switch {
		case w == nil:
			proof, err = e.tacticProver(env).prove(goal, c, nil)
		case w.Proof.Kind == syntax.ProofTerm && w.Proof.Term != nil:
			proof, err = e.proofTerm(goal, c, w.Proof.Term)
		default:
			proof, err = e.tacticProver(env).prove(goal, c, e.canonTactics(w.Proof.Tactics))
		}
		if err == nil {
			proof.Goal = goal.String()
			d.Proof = proof
			err = env.checkTheorem(&d)
		}
		if err != nil {
			return typeError(d.Span, "instance %s does not satisfy the law %s (%s): %v", inst.name, short, goal, err)
		}
		if err := e.admit(d); err != nil {
			return err
		}
	}
	return nil
}

// completeMethods gives each method a formula applies without its
// instance (le x y, mempty) the instance of its class in scope k.
func (e *elaborator) completeMethods(f *Formula, k *kenv) (*Formula, error) {
	if k == nil {
		return f, nil
	}
	complete := func(head string, args []*LinExpr) (*LinExpr, error) {
		info, ci, i, ok := projectionOf(k, head)
		if !ok || !info.class || ci.fields[i].Instance || len(args) != explicitArity(ci.fields[i].Type) {
			return nil, nil
		}
		inst, err := scopeInstance(k, info.name)
		if err != nil {
			return nil, fmt.Errorf("method %s: %v", head, err)
		}
		return linAtom(appKey(head, append([]*LinExpr{inst}, args...))), nil
	}
	return mapFormulaApps(f, complete)
}

// explicitArity counts a type's explicit arguments.
func explicitArity(ty *Term) int {
	n := 0
	for {
		b, rest, ok := piHead(unwrapComputation(ty))
		if !ok {
			return n
		}
		if !b.Implicit {
			n++
		}
		ty = rest
	}
}

// scopeInstance is the instance of class in scope k: a binding of the
// class, or a superclass projection of a binding of another class; more
// than one is ambiguous.
func scopeInstance(k *kenv, class string) (*LinExpr, error) {
	var found []string
	var search func(atom string, ty *Term, budget int)
	search = func(atom string, ty *Term, budget int) {
		info, ci, st := structureOf(k, ty)
		if info == nil || !info.class || budget <= 0 {
			return
		}
		if info.name == class {
			if !slices.Contains(found, atom) {
				found = append(found, atom)
			}
			return
		}
		var params []*Term
		for _, p := range info.params {
			params = append(params, st.Args[p])
		}
		self := &Term{Kind: KVar, Name: atom, Type: st}
		for i, f := range ci.fields {
			if f.Instance {
				super := projectionApp(k, info, ci, i, params, self)
				search(appKey(ci.data.name+"."+f.Name, []*LinExpr{linAtom(atom)}), super.Type, budget-1)
			}
		}
	}
	for i := len(k.bindings) - 1; i >= 0; i-- {
		search(k.bindings[i].Name, k.bindings[i].Type, maxInstanceDepth)
	}
	switch len(found) {
	case 0:
		return nil, fmt.Errorf("no instance of %s is in scope; apply the method to one", class)
	case 1:
		return linAtom(found[0]), nil
	}
	return nil, fmt.Errorf("instances %s of %s are in scope; apply the method to one", strings.Join(found, ", "), class)
}

// mapFormulaApps rebuilds a formula's atoms bottom-up, replacing each
// application (or name) for which fn returns a value.
func mapFormulaApps(f *Formula, fn func(head string, args []*LinExpr) (*LinExpr, error)) (*Formula, error) {
	if f == nil {
		return nil, nil
	}
	var mapKey func(key string) (*LinExpr, bool, error)
	mapLin := func(l *LinExpr) (*LinExpr, bool, error) {
		if l == nil {
			return nil, false, nil
		}
		out := &LinExpr{Const: l.Const, Terms: l.Terms}
		changed := false
		for k, c := range l.Coeff {
			r, ch, err := mapKey(k)
			if err != nil {
				return nil, false, err
			}
			changed = changed || ch
			if err := addLinChecked(out, r, c); err != nil {
				return nil, false, err
			}
		}
		if !changed {
			return l, false, nil
		}
		return out, true, nil
	}
	mapKey = func(key string) (*LinExpr, bool, error) {
		if fs := monomialFactors(key); len(fs) > 1 {
			out, changed := linConstant(1), false
			for _, x := range fs {
				r, ch, err := mapKey(x)
				if err != nil {
					return nil, false, err
				}
				changed = changed || ch
				if out, err = mulLin(out, r); err != nil {
					return nil, false, err
				}
			}
			if !changed {
				return linAtom(key), false, nil
			}
			return out, true, nil
		}
		head, texts, isApp := splitApp(key)
		if !isApp {
			head = key
		}
		args := make([]*LinExpr, len(texts))
		changed := false
		for i, t := range texts {
			l, err := parseLinText(t)
			if err != nil {
				return nil, false, err
			}
			r, ch, err := mapLin(l)
			if err != nil {
				return nil, false, err
			}
			args[i], changed = r, changed || ch
		}
		r, err := fn(head, args)
		if err != nil {
			return nil, false, err
		}
		switch {
		case r != nil:
			return r, true, nil
		case changed:
			return linAtom(appKey(head, args)), true, nil
		}
		return linAtom(key), false, nil
	}
	c := *f
	var changed bool
	var err error
	var ch bool
	if c.Left, ch, err = mapLin(f.Left); err != nil {
		return nil, err
	}
	changed = changed || ch
	if c.Right, ch, err = mapLin(f.Right); err != nil {
		return nil, err
	}
	changed = changed || ch
	if changed {
		c.Text = "" // the source spelling no longer matches
	}
	if len(f.Args) > 0 {
		c.Args = make([]*Formula, len(f.Args))
		for i, a := range f.Args {
			if c.Args[i], err = mapFormulaApps(a, fn); err != nil {
				return nil, err
			}
		}
	}
	return &c, nil
}
