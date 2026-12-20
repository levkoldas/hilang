package core

import (
	"slices"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/ir"
)

// Uniqueness (Marshall, Vollmer & Orchard, "Linearity and Uniqueness: An
// Entente Cordiale", ESOP 2022). Linearity restricts the future: QTT's
// multiplicity 1 lets a binder be consumed at most once. It says nothing
// about the past: QTT passes an unrestricted (ω) value to a linear
// parameter (1 ≤ ω), so a linear binder may hold a value other bindings
// still reach. Uniqueness is the guarantee about the past that in-place
// reuse needs — no other reference to the value exists. A value is unique
// when it is
//
//   - fresh: built by an allocating array or matrix builtin (array_new, a
//     copying array_set, array_resize, matrix_new, matrix_set, …), a
//     closure, or a constructor, pair or injection whose owned components
//     (the fields declared at multiplicity 1, every component of a pair or
//     injection) are unique;
//   - received through a unique binding: a linear binder bound to a unique
//     value — a linear parameter every call passes a unique value, a
//     `let 1`, a linear pattern variable of an owned field of a unique
//     scrutinee. Linearity keeps it unique: it is consumed once, after the
//     borrowed reads QTT allows;
//   - the result of an in-place update of a unique array, or of a call of
//     a function every return of which is unique (judged under the
//     uniqueness of its parameters).
//
// Anything else is shared: an ω binder (sharing is irreversible: a fresh
// value bound at ω stays ω), an element read from an array, the result of
// calling a function value, a borrow.
//
// Which linear parameters are unique is a whole-program fact: the greatest
// fixed point of "every call passes a unique value", computed together with
// which functions return unique values (moduleUniqueness). A function a
// caller outside the module's direct calls may reach — the entry, an
// exported or externally linked function, one with an attribute, one used
// as a value, partially applied, or referenced outside a function body (an
// instance, a handler clause) — has no unique parameter. A function nothing
// calls has its facts vacuously: no run passes it a value.
//
// The in-place forms of the mid-end (array_set%inplace, the releasing read
// array_get%last, an exclusive atomic section, a match whose arm builds in
// the matched cell: checkCellReuse) are sound only on unique values: the
// mid-end places them only there, and the kernel re-checks each one
// (checkUniqueness), so a module whose in-place update could be observed
// through another reference is rejected. The allocation grade counts an
// update of a unique array as free and any other as a copy (resources.go).

// uniqueFn is what the analysis established about one function.
type uniqueFn struct {
	params []bool // parameter i receives a unique value at every call
	ret    bool   // every value the function returns is unique
}

// uniqueEnv answers the module-level questions of the judgment: the kernel
// reads them from tracked tables, the mid-end from the module.
type uniqueEnv interface {
	// function returns the facts of a function of the module with a
	// body, or nil.
	function(name string) *uniqueFn
	// ctor returns the type of a constructor, or nil.
	ctor(name string) *Term
}

// uniqueBinding is what the judgment knows of a local: whether QTT binds it
// linearly, and whether it is a unique binding (unique implies linear).
type uniqueBinding struct{ linear, unique bool }

// uniqueLocals is the judgment's view of the locals in scope; ok is false
// for a name that is not bound locally (a global or a builtin).
type uniqueLocals interface {
	local(name string) (b uniqueBinding, ok bool)
}

// uniqueScope binds locals with stack discipline: a walk binds names as it
// enters binders and unbinds them, back to a mark, as it leaves.
type uniqueScope struct {
	names map[string]uniqueBinding
	undo  []uniqueUndo
}

type uniqueUndo struct {
	name string
	prev uniqueBinding
	had  bool
}

func (s *uniqueScope) local(name string) (uniqueBinding, bool) {
	b, ok := s.names[name]
	return b, ok
}

func (s *uniqueScope) mark() int { return len(s.undo) }

func (s *uniqueScope) bind(name string, b uniqueBinding) {
	if s.names == nil {
		s.names = map[string]uniqueBinding{}
	}
	prev, had := s.names[name]
	s.undo = append(s.undo, uniqueUndo{name: name, prev: prev, had: had})
	s.names[name] = b
}

func (s *uniqueScope) unbind(mark int) {
	for i := len(s.undo) - 1; i >= mark; i-- {
		u := s.undo[i]
		if u.had {
			s.names[u.name] = u.prev
		} else {
			delete(s.names, u.name)
		}
	}
	s.undo = s.undo[:mark]
}

// uniqueJudge decides the judgment for terms in a scope: base holds the
// locals in scope, inner the binders inside the term being judged.
type uniqueJudge struct {
	env   uniqueEnv
	base  uniqueLocals
	inner uniqueScope
}

func (j *uniqueJudge) local(name string) (uniqueBinding, bool) {
	if b, ok := j.inner.names[name]; ok {
		return b, true
	}
	return j.base.local(name)
}

// freshBuiltins return a newly allocated array or matrix.
var freshBuiltins = map[string]bool{
	"array_new": true, "array_set": true, ArraySetUnchecked: true, "array_resize": true,
	"matrix_new": true, "matrix_set": true, "matrix_add": true, "matrix_sub": true, "matrix_mul": true,
	"matrix_transpose": true, "matrix_scale": true,
}

// releasesUnique are the in-place forms: each updates or releases its
// array argument, which must be unique.
func releasesUnique(name string) bool {
	switch name {
	case ArraySetInPlace, ArraySetInPlaceUnchecked, ArrayGetLast, ArrayGetLastUnchecked:
		return true
	}
	return false
}

// value reports whether t evaluates to a unique value.
func (j *uniqueJudge) value(t *Term) bool {
	for t != nil {
		if memoryFree(t.Type) {
			return true
		}
		switch t.Kind {
		case KLit, KUnit, KLam, KDrop, KReset:
			return true
		case KVar:
			if b, ok := j.local(t.Name); ok {
				return b.unique
			}
			return j.global(t.Name, nil)
		case KApp:
			if len(t.Args) == 0 || t.Args[0].Kind != KVar {
				return false
			}
			if _, ok := j.local(t.Args[0].Name); ok {
				return false // the result of calling a function value
			}
			if name, rt, ok := ArrayCall(t); ok && (name == ArraySetInPlace || name == ArraySetInPlaceUnchecked) {
				return len(rt) > 0 && j.value(rt[0])
			}
			return j.global(t.Args[0].Name, t.Args[1:])
		case KProd, KInl, KInr:
			for _, a := range t.Args {
				if !j.value(a) {
					return false
				}
			}
			return true
		case KCast, KTick, KGradeAnn, KAtomic:
			if len(t.Args) == 0 {
				return false
			}
			t = t.Args[0]
		case KPrim:
			if t.Name != "consume" || len(t.Args) != 1 {
				return false
			}
			t = t.Args[0]
		case KPerform:
			return t.Name == "throw" // returns no value
		case KLet:
			if len(t.Args) != 2 || len(t.Binds) == 0 {
				return false
			}
			lin := t.Binds[0].Mult == ir.Linear
			b := uniqueBinding{linear: lin, unique: lin && j.value(t.Args[0])}
			m := j.inner.mark()
			j.inner.bind(t.Binds[0].Name, b)
			r := j.value(t.Args[1])
			j.inner.unbind(m)
			return r
		case KNewRegion:
			if len(t.Args) == 0 {
				return false
			}
			m := j.inner.mark()
			for _, b := range t.Binds {
				j.inner.bind(b.Name, uniqueBinding{})
			}
			r := j.value(t.Args[0])
			j.inner.unbind(m)
			return r
		case KIf:
			return len(t.Args) == 3 && j.value(t.Args[1]) && j.value(t.Args[2])
		case KMatch:
			if len(t.Args) == 0 {
				return false
			}
			cell := j.cell(t.Args[0])
			for _, cs := range t.Cases {
				m := j.inner.mark()
				j.bindPattern(cs.Pattern, cell, j.inner.bind)
				r := j.value(cs.Body)
				j.inner.unbind(m)
				if !r {
					return false
				}
			}
			return true
		default:
			return false
		}
	}
	return false
}

// global judges a global applied to args (none for a bare reference).
func (j *uniqueJudge) global(name string, args []*Term) bool {
	if freshBuiltins[name] {
		return true
	}
	if ty := j.env.ctor(name); ty != nil {
		binders := piBinders(ty)
		if len(args) == 0 {
			// A bare constructor: a value when it has no runtime field
			// (nothing to share), otherwise a function value.
			for _, b := range binders {
				if b.Mult != ir.Erased {
					return false
				}
			}
			return true
		}
		if len(args) < len(binders) {
			return true // a partial application builds a closure
		}
		for i, b := range binders {
			if b.Mult == ir.Linear && !j.value(args[i]) {
				return false
			}
		}
		return true
	}
	if f := j.env.function(name); f != nil {
		switch {
		case len(args) == len(f.params):
			return f.ret
		case len(args) > 0 && len(args) < len(f.params):
			return true // a partial application builds a closure
		}
	}
	return false
}

// cell is the binding a match gives the value it consumes: linear when
// the scrutinee is a linear local, unique when it is also unique.
func (j *uniqueJudge) cell(scrut *Term) uniqueBinding {
	if scrut == nil || scrut.Kind != KVar {
		return uniqueBinding{}
	}
	b, ok := j.local(scrut.Name)
	if !ok || !b.linear {
		return uniqueBinding{}
	}
	return uniqueBinding{linear: true, unique: b.unique}
}

// bindPattern binds p's variables with bind: a variable of an owned
// component of the matched value (a field declared at multiplicity 1, any
// component of a pair or injection) has the value's binding, any other
// none.
func (j *uniqueJudge) bindPattern(p *Pattern, cell uniqueBinding, bind func(string, uniqueBinding)) {
	if p == nil {
		return
	}
	switch p.Kind {
	case PatVar:
		bind(p.Name, cell)
		return
	case PatCtor:
		owned := ownedFields(j.env.ctor(p.Name))
		for i, a := range p.Args {
			field := uniqueBinding{}
			if k := i - p.Implicit; k >= 0 && k < len(owned) && owned[k] {
				field = cell
			}
			j.bindPattern(a, field, bind)
		}
		return
	case PatTuple, PatInl, PatInr:
		for _, a := range p.Args {
			j.bindPattern(a, cell, bind)
		}
		return
	}
	for _, a := range p.Args {
		j.bindPattern(a, uniqueBinding{}, bind)
	}
}

// piBinders flattens the binders of a Π telescope.
func piBinders(t *Term) []*Binding {
	var out []*Binding
	for t != nil && t.Kind == KPi && len(t.Args) > 0 {
		out = append(out, t.Binds...)
		t = t.Args[0]
	}
	return out
}

// ownedFields lists, for the explicit fields of a constructor of type ty in
// order, whether the constructed cell owns the field (it is declared at
// multiplicity 1).
func ownedFields(ty *Term) []bool {
	var out []bool
	for _, b := range piBinders(ty) {
		if b != nil && !b.Implicit {
			out = append(out, b.Mult == ir.Linear)
		}
	}
	return out
}

// memoryFree reports whether values of type t hold no arena memory: the
// numeric, Boolean, character and unit types and their refinements.
func memoryFree(t *Term) bool {
	t = typeBase(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t == nil {
		return false
	}
	switch t.Kind {
	case KUnit:
		return true
	case KCon:
		switch t.Name {
		case "Int", "Nat", "Bool", "Float", "Char", "Unit":
			return len(t.Args) == 0
		}
	}
	return false
}

// exclusive reports whether every array an atomic section's body accesses
// is unique, with no call or effect that could reach shared memory.
func (j *uniqueJudge) exclusive(t *Term) bool {
	if t == nil {
		return true
	}
	switch t.Kind {
	case KPerform, KHandle, KResume:
		return false
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar || !IsBuiltin(t.Args[0].Name) {
			return false
		}
		if _, local := j.local(t.Args[0].Name); local {
			return false
		}
	}
	if name, args, ok := ArrayCall(t); ok && name != "array_new" && len(args) > 0 && !j.value(args[0]) {
		return false
	}
	for _, a := range t.Args {
		if !j.exclusive(a) {
			return false
		}
	}
	for _, c := range t.Cases {
		if !j.exclusive(c.Body) {
			return false
		}
	}
	return true
}

// uniqueWalk visits every runtime subterm of a body with its locals in
// scope, telling call of each saturated call of a module function, ref of
// every other reference to a global, and form of each term after its
// subterms (with the scope the term itself sees).
type uniqueWalk struct {
	j     uniqueJudge
	scope uniqueScope
	call  func(name string, f *uniqueFn, args []*Term)
	ref   func(name string)
	form  func(t *Term) error
}

func newUniqueWalk(env uniqueEnv) *uniqueWalk {
	w := &uniqueWalk{}
	w.j.env, w.j.base = env, &w.scope
	return w
}

// params binds a function's parameters; unique holds the facts of its
// parameters (nil: none is unique).
func (w *uniqueWalk) params(ps []*Binding, unique []bool) {
	for i, p := range ps {
		lin := p.Mult == ir.Linear
		w.scope.bind(p.Name, uniqueBinding{linear: lin, unique: lin && i < len(unique) && unique[i]})
	}
}

func (w *uniqueWalk) walk(t *Term) error {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KVar:
		if _, ok := w.scope.local(t.Name); !ok && w.ref != nil {
			w.ref(t.Name)
		}
		return nil
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		if err := w.walk(t.Args[0]); err != nil {
			return err
		}
		lin := t.Binds[0].Mult == ir.Linear
		b := uniqueBinding{linear: lin, unique: lin && w.j.value(t.Args[0])}
		m := w.scope.mark()
		w.scope.bind(t.Binds[0].Name, b)
		err := w.walk(t.Args[1])
		w.scope.unbind(m)
		return err
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		if err := w.walk(t.Args[0]); err != nil {
			return err
		}
		cell := w.j.cell(t.Args[0])
		for _, cs := range t.Cases {
			m := w.scope.mark()
			w.j.bindPattern(cs.Pattern, cell, w.scope.bind)
			err := w.walk(cs.Body)
			w.scope.unbind(m)
			if err != nil {
				return err
			}
		}
		return w.check(t)
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar {
			break
		}
		name := t.Args[0].Name
		if _, local := w.scope.local(name); local {
			break
		}
		for _, a := range t.Args[1:] {
			if err := w.walk(a); err != nil {
				return err
			}
		}
		if f := w.j.env.function(name); f != nil && len(t.Args)-1 == len(f.params) {
			if w.call != nil {
				w.call(name, f, t.Args[1:])
			}
		} else if w.ref != nil {
			w.ref(name)
		}
		return w.check(t)
	}
	m := w.scope.mark()
	for _, b := range t.Binds {
		if b != nil {
			w.scope.bind(b.Name, uniqueBinding{linear: b.Mult == ir.Linear})
		}
	}
	for _, a := range t.Args {
		if err := w.walk(a); err != nil {
			w.scope.unbind(m)
			return err
		}
	}
	for _, cs := range t.Cases {
		mc := w.scope.mark()
		w.j.bindPattern(cs.Pattern, uniqueBinding{}, w.scope.bind)
		err := w.walk(cs.Body)
		w.scope.unbind(mc)
		if err != nil {
			w.scope.unbind(m)
			return err
		}
	}
	w.scope.unbind(m)
	return w.check(t)
}

func (w *uniqueWalk) check(t *Term) error {
	if w.form == nil {
		return nil
	}
	return w.form(t)
}

// isMain reports whether d is a declared entry point (backend pickEntry).
func isMain(d *Decl) bool { return d.Name == "main" || d.Name == "hi_main" || d.Name == "@main" }

// externallyCalled reports whether a caller the module's direct calls do
// not show may call d: the entry (backend pickEntry: the declared entry
// point, or without one a function of the program's own module whose one
// parameter the entry ABI may pass — EntryShapeOf admits no memory but an
// Array String or a List String), an exported or externally linked
// function, or one an attribute exposes (AttrSpec.Exposes: a C export,
// an interrupt, a program section, a property, …). An attribute that only
// asks for an analysis or a transformation, such as @[poly], leaves the
// function's callers the module's own.
func externallyCalled(d *Decl, hasMain bool) bool {
	switch {
	case isMain(d):
		return true
	case !hasMain && !strings.Contains(d.Name, "::") && len(d.Params) == 1 && entryArgument(d.Params[0].Type):
		return true
	case d.Exposed():
		return true
	}
	return slices.Contains(d.Modifiers, ModifierExport) || slices.Contains(d.Modifiers, "extern")
}

// entryArgument reports whether the entry ABI may pass a memory value of
// type t: an Array String or a List String.
func entryArgument(t *Term) bool {
	t = typeBase(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t == nil || t.Kind != KCon || len(t.Args) != 1 {
		return false
	}
	switch t.Name {
	case "Array":
		e := typeBase(t.Args[0])
		return e != nil && e.Kind == KCon && e.Name == "String"
	case "std::list::List":
		return true
	}
	return false
}

// moduleUniqueEnv is the uniqueEnv of a module under analysis.
type moduleUniqueEnv struct {
	fns   map[string]*uniqueFn
	ctors map[string]*Term
}

func (e moduleUniqueEnv) function(name string) *uniqueFn { return e.fns[name] }
func (e moduleUniqueEnv) ctor(name string) *Term         { return e.ctors[name] }

// moduleUniqueness computes the uniqueness facts of md's functions: the
// greatest fixed point, from every linear parameter of a function only
// the module calls being unique and every function returning unique
// values, of the conditions each body imposes under the current facts —
// a call passing a value not unique makes that parameter not unique, a
// body returning one makes its function not return unique values. Each
// round only lowers facts, so the iteration ends; at the fixed point every
// fact holds of every run (by induction on the run: the facts assumed of
// a call's arguments and of each result hold by the body's check). It
// returns the facts with the module's constructors, as the judgment's
// environment.
func moduleUniqueness(md ModuleData) moduleUniqueEnv {
	decls := map[string]*Decl{}
	env := moduleUniqueEnv{fns: map[string]*uniqueFn{}, ctors: map[string]*Term{}}
	hasMain := false
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "fn" && d.Body != nil {
			decls[d.Name] = d
			env.fns[d.Name] = &uniqueFn{params: make([]bool, len(d.Params)), ret: true}
			hasMain = hasMain || isMain(d)
		}
		for _, c := range d.Ctors {
			if c != nil {
				env.ctors[c.Name] = c.Type
			}
		}
	}
	open := openFunctions(md, decls, env)
	names := make([]string, 0, len(decls))
	for name, d := range decls {
		names = append(names, name)
		if open[name] || externallyCalled(d, hasMain) {
			continue
		}
		for i, p := range d.Params {
			env.fns[name].params[i] = p.Mult == ir.Linear
		}
	}
	slices.Sort(names)
	w := newUniqueWalk(env)
	next := make(map[string][]bool, len(decls))
	rets := make(map[string]bool, len(decls))
	for {
		for name, f := range env.fns {
			next[name] = append(next[name][:0], f.params...)
		}
		w.call = func(name string, f *uniqueFn, args []*Term) {
			ps := next[name]
			for i, a := range args {
				if ps[i] && !w.j.value(a) {
					ps[i] = false
				}
			}
		}
		for _, name := range names {
			d, f := decls[name], env.fns[name]
			m := w.scope.mark()
			w.params(d.Params, f.params)
			_ = w.walk(d.Body)
			rets[name] = f.ret && w.j.value(d.Body)
			w.scope.unbind(m)
		}
		changed := false
		for _, name := range names {
			f := env.fns[name]
			if rets[name] != f.ret || !slices.Equal(next[name], f.params) {
				changed = true
				f.ret = rets[name]
				copy(f.params, next[name])
			}
		}
		if !changed {
			return env
		}
	}
}

// openFunctions are the functions of md (decls, its functions with
// bodies) a caller the module's direct calls do not show may reach: one
// used as a value, partially applied, or called outside a function body.
func openFunctions(md ModuleData, decls map[string]*Decl, env moduleUniqueEnv) map[string]bool {
	open := map[string]bool{}
	w := newUniqueWalk(env)
	w.ref = func(name string) {
		if decls[name] != nil {
			open[name] = true
		}
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "theorem" || d.Kind == "lemma" {
			continue
		}
		inFn := d.Kind == "fn" && d.Body != nil
		w.call = func(name string, _ *uniqueFn, _ []*Term) {
			if !inFn {
				open[name] = true
			}
		}
		m := w.scope.mark()
		w.params(d.Params, nil)
		_ = w.walk(d.Body)
		for _, c := range d.Clauses {
			mc := w.scope.mark()
			for _, p := range c.Patterns {
				w.j.bindPattern(p, uniqueBinding{}, w.scope.bind)
			}
			_ = w.walk(c.Body)
			w.scope.unbind(mc)
		}
		w.scope.unbind(m)
	}
	return open
}

// Uniqueness is a module's uniqueness facts, for analyses outside the
// kernel that must agree with the mid-end: an update of an array is in
// place exactly when the array is unique.
type Uniqueness struct{ env moduleUniqueEnv }

// ModuleUniqueness computes md's uniqueness facts.
func ModuleUniqueness(md ModuleData) *Uniqueness { return &Uniqueness{env: moduleUniqueness(md)} }

// Param reports whether every call of function fn passes its parameter i
// a unique value.
func (u *Uniqueness) Param(fn string, i int) bool {
	f := u.env.fns[fn]
	return f != nil && i < len(f.params) && f.params[i]
}

// Value reports whether t evaluates to a unique value. local reports, for
// a name bound locally, whether it is a unique binding; ok is false for a
// name that is not local.
func (u *Uniqueness) Value(t *Term, local func(name string) (unique, ok bool)) bool {
	j := uniqueJudge{env: u.env, base: funcLocals(local)}
	return j.value(t)
}

type funcLocals func(name string) (unique, ok bool)

func (f funcLocals) local(name string) (uniqueBinding, bool) {
	u, ok := f(name)
	return uniqueBinding{linear: u, unique: u}, ok
}

// uniqueTable is moduleUniqueness of md as a tracked table, which the
// kernel's checks read (an admission depends on the facts it read).
func uniqueTable(md ModuleData, sp *track.Space) *track.Table[*uniqueFn] {
	out := newTable(sp, tableUnique, uniquePrint)
	for name, f := range moduleUniqueness(md).fns {
		out.Set(name, f)
	}
	return out
}

func uniquePrint(_ string, f *uniqueFn) track.Fingerprint {
	flags := make([]byte, 0, len(f.params)+1)
	for _, p := range f.params {
		flags = append(flags, '0'+boolByte(p))
	}
	flags = append(flags, 'r'+boolByte(f.ret))
	return encodedPrint("unique", func(e *wireEncoder) { e.texts([]string{string(flags)}) })
}

func boolByte(b bool) byte {
	if b {
		return 1
	}
	return 0
}

// kernelUniqueEnv is the kernel's uniqueEnv: tracked reads of the facts
// table and of the constructor types.
type kernelUniqueEnv struct {
	k   *kenv
	fns *track.Table[*uniqueFn]
}

func (e kernelUniqueEnv) function(name string) *uniqueFn { return e.fns.At(name) }
func (e kernelUniqueEnv) ctor(name string) *Term         { return e.k.ctors.At(name) }

// checkUniqueness checks that every in-place form in d updates or releases
// a unique array and every atomic section marked exclusive touches only
// unique arrays.
func checkUniqueness(k *kenv, d *Decl, fns *track.Table[*uniqueFn]) error {
	if d.Body == nil && len(d.Clauses) == 0 {
		return nil
	}
	w := newUniqueWalk(kernelUniqueEnv{k: k, fns: fns})
	w.form = func(t *Term) error {
		if t.Kind == KAtomic && t.Text == AtomicExclusive && len(t.Args) == 1 && !w.j.exclusive(t.Args[0]) {
			return typeError(t.Span, "an atomic section marked exclusive touches an array that is not unique")
		}
		if name, rt, ok := ArrayCall(t); ok && releasesUnique(name) && (len(rt) == 0 || !w.j.value(rt[0])) {
			return typeError(t.Span, "%s acts in place on an array that is not unique: another binding may still refer to it", name)
		}
		if t.Kind == KMatch && t.Text == CellReuse && len(t.Args) == 1 {
			return w.checkCellReuse(t)
		}
		return nil
	}
	var unique []bool
	if d.Kind == "fn" {
		if f := fns.At(d.Name); f != nil {
			unique = f.params
		}
	}
	w.params(d.Params, unique)
	if err := w.walk(d.Body); err != nil {
		return err
	}
	for _, c := range d.Clauses {
		m := w.scope.mark()
		for _, p := range c.Patterns {
			w.j.bindPattern(p, uniqueBinding{}, w.scope.bind)
		}
		err := w.walk(c.Body)
		w.scope.unbind(m)
		if err != nil {
			return err
		}
	}
	return nil
}

// Cell reuse (Ullrich & de Moura, "Counting Immutable Beans", IFL 2019;
// Lorenzen & Leijen, "Reference Counting with Frame Limited Reuse", ICFP
// 2022 — here without counts: uniqueness says the cell is the only
// reference). A match marked CellReuse whose scrutinee is a unique local
// may build, in an arm, the value of a constructor application marked
// CellReuse in the scrutinee's cell instead of a fresh block: the arm's
// pattern read the old fields first, and nothing else refers to the cell.
// The marks change no value, only where it is stored. checkCellReuse holds
// a marked match to:
//
//   - its scrutinee is a local variable bound uniquely;
//   - an arm that builds in the cell matches a constructor pattern whose
//     constructor has at least as many fields as each marked application
//     of the arm, of one data type with it (the backend lays such values
//     out as blocks of the tag and the fields: the new one fits);
//   - one run of the arm evaluates at most one marked application (none
//     under a closure or a handler, which may run it again), and the
//     scrutinee occurs nowhere else in the arm.
//
// A marked application belongs to the innermost marked match around it.
func (w *uniqueWalk) checkCellReuse(t *Term) error {
	scrut := t.Args[0]
	if scrut == nil || scrut.Kind != KVar {
		return typeError(t.Span, "a match that reuses its scrutinee's cell matches a variable")
	}
	if b, ok := w.j.local(scrut.Name); !ok || !b.unique {
		return typeError(t.Span, "a match reuses the cell of %s, which is not unique: another binding may still refer to it", scrut.Name)
	}
	for _, cs := range t.Cases {
		var sites []*Term
		n, other := reusePaths(cs.Body, scrut.Name, true, &sites)
		switch {
		case len(sites) == 0:
			continue
		case other:
			return typeError(cs.Span, "an arm that reuses the cell of %s refers to %s", scrut.Name, scrut.Name)
		case n > 1:
			return typeError(cs.Span, "an arm may reuse the cell of %s more than once", scrut.Name)
		case cs.Pattern == nil || cs.Pattern.Kind != PatCtor:
			return typeError(cs.Span, "an arm that reuses the cell of %s matches a constructor", scrut.Name)
		}
		data, fields := ctorShape(w.j.env.ctor(cs.Pattern.Name))
		for _, s := range sites {
			name := ""
			if len(s.Args) > 0 && s.Args[0].Kind == KVar {
				name = s.Args[0].Name
			}
			d, f := ctorShape(w.j.env.ctor(name))
			if data == "" || d != data || f > fields || len(s.Args)-1 != f {
				return typeError(s.Span, "%s does not fit the cell of %s, built by %s", name, scrut.Name, cs.Pattern.Name)
			}
		}
	}
	return nil
}

// ctorShape is the data type a constructor of type ty builds and its
// number of fields; "" when ty is not a constructor's type.
func ctorShape(ty *Term) (string, int) {
	fields := 0
	for ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 && len(ty.Args) > 0 {
		fields++
		ty = unwrapComputation(ty.Args[0])
	}
	if ty == nil || ty.Kind != KCon {
		return "", 0
	}
	return ty.Name, fields
}

// reusePaths reports, for t in an arm of a match marked CellReuse whose
// scrutinee is name, the most constructor applications marked CellReuse
// one evaluation of t evaluates (2 standing for more than one) — those of
// a nested marked match's arms belong to it — appending them to sites
// when own, and whether name occurs in t otherwise.
func reusePaths(t *Term, name string, own bool, sites *[]*Term) (int, bool) {
	if t == nil {
		return 0, false
	}
	add := func(a, b int) int { return min(a+b, 2) }
	switch t.Kind {
	case KVar:
		return 0, t.Name == name
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) == 1 {
			n, o := reusePaths(t.Args[0], name, own, sites)
			if t.Binds[0].Name == name {
				return n, o
			}
			m, p := reusePaths(t.Args[1], name, own, sites)
			return add(n, m), o || p
		}
	case KIf:
		if len(t.Args) == 3 {
			c, o := reusePaths(t.Args[0], name, own, sites)
			a, p := reusePaths(t.Args[1], name, own, sites)
			b, q := reusePaths(t.Args[2], name, own, sites)
			return add(c, max(a, b)), o || p || q
		}
	case KMatch:
		if len(t.Args) == 1 {
			n, o := reusePaths(t.Args[0], name, own, sites)
			arms := 0
			for _, cs := range t.Cases {
				if cs == nil || patternNames(cs.Pattern)[name] {
					continue
				}
				m, p := reusePaths(cs.Body, name, own && t.Text != CellReuse, sites)
				arms, o = max(arms, m), o || p
			}
			return add(n, arms), o
		}
	}
	for _, b := range t.Binds {
		if b != nil && b.Name == name {
			return 0, false
		}
	}
	n, o := 0, false
	for _, a := range t.Args {
		m, p := reusePaths(a, name, own, sites)
		n, o = add(n, m), o || p
	}
	for _, cs := range t.Cases {
		if cs == nil || patternNames(cs.Pattern)[name] {
			continue
		}
		m, p := reusePaths(cs.Body, name, own, sites)
		n, o = add(n, m), o || p
	}
	if own && t.Kind == KApp && t.Text == CellReuse {
		n = add(n, 1)
		*sites = append(*sites, t)
	}
	if (t.Kind == KLam || t.Kind == KHandle) && n > 0 {
		n = 2 // the body may run more than once
	}
	return n, o
}

// markCellReuse marks the constructor applications in result position of
// t, an arm of a match on the unique local name whose pattern's
// constructor builds data with fields fields, that fit its cell: one per
// path, none under a closure, a handler, a region (the cell would hold its
// memory) or a nested marked match. It reports whether it marked one.
func markCellReuse(t *Term, name, data string, fields int, ctor func(string) *Term) (*Term, bool) {
	if t == nil {
		return t, false
	}
	switch t.Kind {
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 || t.Binds[0].Name == name {
			return t, false
		}
		body, ok := markCellReuse(t.Args[1], name, data, fields, ctor)
		if !ok {
			return t, false
		}
		return replaceArgs(t, t.Args[0], body), true
	case KIf:
		if len(t.Args) != 3 {
			return t, false
		}
		a, okA := markCellReuse(t.Args[1], name, data, fields, ctor)
		b, okB := markCellReuse(t.Args[2], name, data, fields, ctor)
		if !okA && !okB {
			return t, false
		}
		return replaceArgs(t, t.Args[0], a, b), true
	case KMatch:
		if len(t.Args) != 1 || t.Text == CellReuse {
			return t, false
		}
		var cases []*Case
		for i, cs := range t.Cases {
			if cs == nil || patternNames(cs.Pattern)[name] {
				continue
			}
			body, ok := markCellReuse(cs.Body, name, data, fields, ctor)
			if !ok {
				continue
			}
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			c := *cs
			c.Body = body
			cases[i] = &c
		}
		if cases == nil {
			return t, false
		}
		out := *t
		out.Cases = cases
		return &out, true
	case KCast, KTick, KGradeAnn:
		if len(t.Args) == 0 {
			return t, false
		}
		inner, ok := markCellReuse(t.Args[0], name, data, fields, ctor)
		if !ok {
			return t, false
		}
		args := slices.Clone(t.Args)
		args[0] = inner
		out := *t
		out.Args = args
		return &out, true
	case KApp:
		if len(t.Args) < 2 || t.Args[0].Kind != KVar || t.Text != "" {
			return t, false
		}
		d, f := ctorShape(ctor(t.Args[0].Name))
		if d == "" || d != data || f > fields || len(t.Args)-1 != f {
			return t, false
		}
		out := *t
		out.Text = CellReuse
		return &out, true
	}
	return t, false
}

// sharedCloneSuffix names the clone of a function that calls passing a
// shared value to one of its linear parameters reach (splitSharedCalls).
const sharedCloneSuffix = "%shared"

// splitSharedCalls specializes the module's functions by the uniqueness
// of their callers' arguments. A linear parameter is unique only when
// every call passes a unique value, so one caller passing a shared value
// would make every call of the function copy (a library's push called
// once on a shared vector would copy the buffer of every other caller's
// vector too). Instead, each call of a function only the module calls
// that passes a shared value to a linear parameter calls the function's
// clone f%shared, whose parameters are not unique; the original keeps the
// facts of its other callers (the optimistic facts: moduleUniqueness with
// the redirected calls left out). A clone's own calls are judged with its
// parameters shared, and redirected in turn. Every function keeps its
// meaning — a clone is its original's body under another name — and the
// facts of the result are recomputed from it (the kernel recomputes them
// too), so the split is sound whatever it decides. It returns nil when no
// call is redirected.
func splitSharedCalls(md ModuleData) *ModuleData {
	decls := map[string]*Decl{}
	hasMain := false
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "fn" && d.Body != nil {
			decls[d.Name] = d
			hasMain = hasMain || isMain(d)
		}
	}
	env := moduleUniqueness(md)
	open := openFunctions(md, decls, env)
	for name, d := range decls {
		open[name] = open[name] || externallyCalled(d, hasMain)
	}
	// The optimistic facts: calls that pass a shared value to a linear
	// parameter go to clones, so they lower no fact.
	opt := optimisticUniqueness(md, decls, env, open)
	bad := func(w *uniqueWalk, f *uniqueFn, args []*Term) bool {
		for i, a := range args {
			if i < len(f.params) && f.params[i] && !w.j.value(a) {
				return true
			}
		}
		return false
	}
	// redirect walks d's body with the given parameter facts and returns
	// the calls to send to clones.
	redirect := func(d *Decl, params []bool) map[*Term]bool {
		calls := map[*Term]bool{}
		w := newUniqueWalk(opt)
		w.form = func(t *Term) error {
			if t.Kind != KApp || len(t.Args) == 0 || t.Args[0].Kind != KVar {
				return nil
			}
			name := t.Args[0].Name
			if _, local := w.scope.local(name); local || open[name] || strings.HasSuffix(name, sharedCloneSuffix) {
				return nil
			}
			if f := opt.fns[name]; f != nil && len(t.Args)-1 == len(f.params) && bad(w, f, t.Args[1:]) {
				calls[t] = true
			}
			return nil
		}
		w.params(d.Params, params)
		_ = w.walk(d.Body)
		return calls
	}
	out := md
	out.Decls = slices.Clone(md.Decls)
	index := map[string]int{}
	for i := range out.Decls {
		index[out.Decls[i].Name] = i
	}
	var work []string
	clone := func(name string) string {
		c := name + sharedCloneSuffix
		if _, ok := index[c]; !ok {
			d := *decls[name]
			d.Name = c
			index[c] = len(out.Decls)
			out.Decls = append(out.Decls, d)
			work = append(work, c)
		}
		return c
	}
	changed := false
	rewrite := func(i int, calls map[*Term]bool) {
		if len(calls) == 0 {
			return
		}
		changed = true
		out.Decls[i].Body = renameCalls(out.Decls[i].Body, calls, clone)
	}
	names := make([]string, 0, len(decls))
	for name := range decls {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		rewrite(index[name], redirect(decls[name], opt.fns[name].params))
	}
	for len(work) > 0 {
		c := work[0]
		work = work[1:]
		d := &out.Decls[index[c]]
		// A clone's own recursive calls stay in the clone when they pass
		// its shared parameters on; renameCalls sends them there.
		rewrite(index[c], redirect(d, nil))
	}
	if !changed {
		return nil
	}
	return &out
}

// optimisticUniqueness is moduleUniqueness of md where a call that passes
// a value not unique to a linear parameter of a function not open lowers
// no fact: splitSharedCalls sends it to a clone.
func optimisticUniqueness(md ModuleData, decls map[string]*Decl, env moduleUniqueEnv, open map[string]bool) moduleUniqueEnv {
	opt := moduleUniqueEnv{fns: map[string]*uniqueFn{}, ctors: env.ctors}
	names := make([]string, 0, len(decls))
	for name, d := range decls {
		names = append(names, name)
		f := &uniqueFn{params: make([]bool, len(d.Params)), ret: true}
		for i, p := range d.Params {
			f.params[i] = !open[name] && p.Mult == ir.Linear
		}
		if open[name] {
			copy(f.params, env.fns[name].params)
		}
		opt.fns[name] = f
	}
	slices.Sort(names)
	w := newUniqueWalk(opt)
	next := make(map[string][]bool, len(decls))
	for {
		for name, f := range opt.fns {
			next[name] = append(next[name][:0], f.params...)
		}
		w.call = func(name string, f *uniqueFn, args []*Term) {
			if open[name] {
				return
			}
			ps := next[name]
			for i, a := range args {
				if ps[i] && !w.j.value(a) {
					return // the call goes to the clone
				}
			}
		}
		changed := false
		for _, name := range names {
			d, f := decls[name], opt.fns[name]
			m := w.scope.mark()
			w.params(d.Params, f.params)
			_ = w.walk(d.Body)
			if ret := f.ret && w.j.value(d.Body); ret != f.ret {
				f.ret, changed = ret, true
			}
			w.scope.unbind(m)
		}
		if !changed {
			return opt
		}
	}
}

// renameCalls is t with the head of every application in calls renamed to
// its clone.
func renameCalls(t *Term, calls map[*Term]bool, clone func(string) string) *Term {
	if t == nil {
		return nil
	}
	var args []*Term
	for i, a := range t.Args {
		if na := renameCalls(a, calls, clone); na != a {
			if args == nil {
				args = slices.Clone(t.Args)
			}
			args[i] = na
		}
	}
	var cases []*Case
	for i, c := range t.Cases {
		if c == nil {
			continue
		}
		if nb := renameCalls(c.Body, calls, clone); nb != c.Body {
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			nc := *c
			nc.Body = nb
			cases[i] = &nc
		}
	}
	if args == nil && cases == nil && !calls[t] {
		return t
	}
	out := *t
	if args != nil {
		out.Args = args
	}
	if cases != nil {
		out.Cases = cases
	}
	if calls[t] {
		out.Args = slices.Clone(out.Args)
		head := *out.Args[0]
		head.Name = clone(head.Name)
		out.Args[0] = &head
	}
	return &out
}
