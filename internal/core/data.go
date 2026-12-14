package core

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"

	"hilang/internal/ir"
)

// Inductive families (§2.10, IMPLEMENTATION §3.2).
//
// `data D (x₁ : T₁) … (xₙ : Tₙ) (: Type u)? where C : …` declares D with the
// telescope x₁…xₙ. A telescope position is a parameter when every
// constructor's result type has that very variable there, and an index
// otherwise (in `data Vect (n : Nat) (a : Type)`, `Nil : Vect 0 a` makes n
// an index and a a parameter). A constructor's CORE type abstracts the
// parameters, then the telescope's index variables its declared type
// mentions, as erased implicit arguments, then its fields:
//
//	Cons : {a : Type} → {n : Nat} → a → 1 Vect n a → Vect (n + 1) a
//
// Checks: each constructor builds D with the parameters in place (any
// index terms), D occurs only strictly positively in fields, and every
// field's type lives in D's universe (the universe is inferred as the
// least that holds when D does not declare one). D.rec, the dependent
// eliminator, is generated from the constructors; `induction` derives its
// cases from the same eliminator.
//
// Families that occur in each other's constructor fields form a mutually
// inductive block (a strongly connected component of the occurs-in-a-field
// relation, written in a `mutual … end` block in the source). Its members
// share their parameters, every occurrence of any member must be strictly
// positive, and each member's recursor is the joint one: it takes one
// motive per member and one minor premise per constructor of the block.
//
// A structure (or class) is a family marked `structure` with one
// constructor and no indices; its fields are read by the generated
// projections `S.f` (structures.go), and the normalizer compares its
// values up to η (nbe.go).

type dataInfo struct {
	name      string
	tele      []*Binding
	params    []int // telescope positions that are parameters
	indices   []int
	sort      *Term // Type u or Prop
	ctors     []string
	order     int  // registration order: blocks list their members by it
	structure bool // a structure or class: one constructor, fields read by projections
	class     bool // a class: instances are resolved by instance search
}

type ctorInfo struct {
	name   string
	data   *dataInfo
	params []*Binding // erased: the data type's parameters
	locals []*Binding // erased: index variables the constructor abstracts
	fields []*Binding
	result *Term // D applied to the whole telescope
}

func (d *dataInfo) isParam(i int) bool {
	for _, p := range d.params {
		if p == i {
			return true
		}
	}
	return false
}

// classifyTelescope finds the parameter positions from the raw result
// types of the constructors (before the parameters are abstracted).
func classifyTelescope(tele []*Binding, results []*Term) (params, indices []int) {
	for i, b := range tele {
		param := true
		for _, r := range results {
			if r == nil || r.Kind != KCon || i >= len(r.Args) || r.Args[i].Kind != KVar || r.Args[i].Name != b.Name {
				param = false
				break
			}
		}
		if param {
			params = append(params, i)
		} else {
			indices = append(indices, i)
		}
	}
	return params, indices
}

// ctorResult peels a constructor type's binders.
func ctorResult(ty *Term) *Term {
	for ty != nil && ty.Kind == KPi && len(ty.Args) > 0 {
		ty = ty.Args[0]
	}
	return ty
}

// abstractCtor builds a constructor's CORE type from its declared type:
// the parameters and the index variables it mentions become erased
// implicit binders.
func abstractCtor(raw *Term, tele []*Binding, params []int) *Term {
	free := map[string]bool{}
	freeNames(raw, free)
	ty := raw
	var binds []*Binding
	for _, i := range params {
		b := *tele[i]
		b.Implicit, b.Mult = true, ir.Erased
		binds = append(binds, &b)
	}
	isParam := map[int]bool{}
	for _, i := range params {
		isParam[i] = true
	}
	for i, b := range tele {
		if !isParam[i] && free[b.Name] {
			c := *b
			c.Implicit, c.Mult = true, ir.Erased
			binds = append(binds, &c)
		}
	}
	for i := len(binds) - 1; i >= 0; i-- {
		ty = &Term{Kind: KPi, Binds: []*Binding{binds[i]}, Args: []*Term{ty}, Type: &Term{Kind: KType}}
	}
	return ty
}

// dataInfoOf derives a data declaration's family structure from its
// telescope and constructor types.
func dataInfoOf(d *Decl) (*dataInfo, map[string]*ctorInfo, error) {
	info := &dataInfo{name: d.Name, tele: d.Params, sort: d.Result}
	for _, m := range d.Modifiers {
		switch m {
		case "structure":
			info.structure = true
		case "class":
			info.structure, info.class = true, true
		}
	}
	if info.sort == nil {
		info.sort = &Term{Kind: KType}
	}
	var raws []*Term
	ctors := map[string]*ctorInfo{}
	for _, c := range d.Ctors {
		info.ctors = append(info.ctors, c.Name)
		ci := &ctorInfo{name: c.Name, data: info}
		ty := c.Type
		for ty != nil && ty.Kind == KPi && len(ty.Binds) == 1 && ty.Binds[0].Implicit {
			if len(ci.params) < len(d.Params) && isTeleName(d.Params, ty.Binds[0].Name) && len(ci.locals) == 0 {
				ci.params = append(ci.params, ty.Binds[0])
			} else {
				ci.locals = append(ci.locals, ty.Binds[0])
			}
			ty = ty.Args[0]
		}
		for ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 && len(ty.Args) > 0 {
			for _, b := range ty.Binds {
				ci.fields = append(ci.fields, b)
			}
			ty = ty.Args[0]
		}
		ci.result = ty
		if ty == nil || ty.Kind != KCon || ty.Name != d.Name || len(ty.Args) != len(d.Params) {
			return nil, nil, fmt.Errorf("constructor %s must build %s applied to its %d telescope arguments, not %s", c.Name, d.Name, len(d.Params), ty)
		}
		raws = append(raws, ty)
		ctors[c.Name] = ci
	}
	info.params, info.indices = classifyTelescope(d.Params, raws)
	if len(d.Ctors) == 0 {
		info.params, info.indices = nil, nil
		for i := range d.Params {
			info.params = append(info.params, i)
		}
	}
	for _, c := range d.Ctors {
		ci := ctors[c.Name]
		// The leading implicit binders named after parameters are the
		// parameters, in telescope order; the rest are index variables.
		var params, locals []*Binding
		all := append(append([]*Binding(nil), ci.params...), ci.locals...)
		for _, b := range all {
			if len(params) < len(info.params) && b.Name == d.Params[info.params[len(params)]].Name {
				params = append(params, b)
			} else {
				locals = append(locals, b)
			}
		}
		if len(params) != len(info.params) {
			return nil, nil, fmt.Errorf("constructor %s does not abstract %s's parameters", c.Name, d.Name)
		}
		ci.params, ci.locals = params, locals
	}
	return info, ctors, nil
}

func isTeleName(tele []*Binding, name string) bool {
	for _, b := range tele {
		if b.Name == name {
			return true
		}
	}
	return false
}

// dataTypeOf is the type of the type constructor: Π telescope → sort.
func dataTypeOf(info *dataInfo) *Term {
	ty := info.sort
	for i := len(info.tele) - 1; i >= 0; i-- {
		b := *info.tele[i]
		b.Implicit = false
		ty = &Term{Kind: KPi, Binds: []*Binding{&b}, Args: []*Term{ty}, Type: &Term{Kind: KType}}
	}
	return ty
}

// checkData checks a data declaration: telescope well-formed, constructor
// types well-formed and building D with its parameters in place, strict
// positivity, and the universe of every field.
func checkData(k *kenv, d *Decl) error {
	info, ctors, err := dataInfoOf(d)
	if err != nil {
		return typeError(d.Span, "%v", err)
	}
	inner := k
	for _, b := range d.Params {
		if b.Type == nil {
			return typeError(d.Span, "telescope binder %s of %s has no type", b.Name, d.Name)
		}
		if err := checkType(inner, b.Type); err != nil {
			return err
		}
		inner = inner.bind(b.Name, b.Type, ir.Erased)
	}
	dataSort, err := sortOfSort(info.sort)
	if err != nil {
		return typeError(d.Span, "%s's type %s is not a universe", d.Name, info.sort)
	}
	if info.structure && (len(d.Ctors) != 1 || len(info.indices) != 0) {
		return typeError(d.Span, "structure %s must have exactly one constructor and no indices", d.Name)
	}
	// The members of D's mutually inductive block: an occurrence of any
	// of them in a field must be strictly positive, and they share D's
	// parameters.
	members := map[string]bool{d.Name: true}
	if k.data[d.Name] != nil {
		for _, m := range dataBlock(k, d.Name) {
			members[m.name] = true
			if err := sameParameters(info, m); err != nil {
				return typeError(d.Span, "%v", err)
			}
		}
	}
	for _, c := range d.Ctors {
		ci := ctors[c.Name]
		if err := checkType(k, c.Type); err != nil {
			return typeError(c.Span, "constructor %s: %v", c.Name, err)
		}
		for j, i := range info.params {
			if a := ci.result.Args[i]; a.Kind != KVar || a.Name != ci.params[j].Name {
				return typeError(c.Span, "constructor %s must leave the parameter %s of %s in place", c.Name, info.tele[i].Name, d.Name)
			}
		}
		ck := k
		for _, b := range append(append([]*Binding(nil), ci.params...), ci.locals...) {
			ck = ck.bind(b.Name, b.Type, ir.Erased)
		}
		for _, f := range ci.fields {
			if err := positive(members, f.Type); err != nil {
				return typeError(c.Span, "constructor %s: %v", c.Name, err)
			}
			s, err := inferSort(ck, f.Type)
			if err != nil {
				return typeError(c.Span, "constructor %s: %v", c.Name, err)
			}
			if !dataSort.prop && !s.prop && !s.sprop && s.level > dataSort.level {
				return typeError(c.Span, "universe inconsistency: constructor %s of %s : %s has a field of type %s : Type %d, too large for %s",
					c.Name, d.Name, info.sort, f.Type, s.level, info.sort)
			}
			ck = ck.bind(f.Name, f.Type, f.Mult)
		}
		for _, i := range info.indices {
			if m, ok := firstMentioned(ci.result.Args[i], members); ok {
				return typeError(c.Span, "constructor %s: %s occurs in an index of %s", c.Name, m, d.Name)
			}
		}
	}
	return nil
}

// positive reports a non-strictly-positive occurrence of a member of the
// block in a field type: a member may appear as the field's type (applied
// to arguments that mention no member) or in the codomain of a function
// field, never in a domain or inside another type's arguments.
func positive(block map[string]bool, t *Term) error {
	t = typeBase(t)
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KPi:
		for _, b := range t.Binds {
			if d, ok := firstMentioned(b.Type, block); ok {
				return fmt.Errorf("%s occurs negatively (to the left of an arrow) in %s: the type is not strictly positive", d, t)
			}
		}
		return positive(block, t.Args[0])
	case KCon:
		if block[t.Name] {
			for _, a := range t.Args {
				if d, ok := firstMentioned(a, block); ok {
					return fmt.Errorf("%s occurs inside the arguments of %s in %s", d, t.Name, t)
				}
			}
			return nil
		}
		if t.Name == "Prod" {
			for _, a := range t.Args {
				if err := positive(block, a); err != nil {
					return err
				}
			}
			return nil
		}
	case KSum:
		for _, a := range t.Args {
			if err := positive(block, a); err != nil {
				return err
			}
		}
		return nil
	case KRefine:
		if len(t.Args) > 0 {
			return positive(block, t.Args[0])
		}
	}
	if d, ok := firstMentioned(t, block); ok {
		return fmt.Errorf("%s occurs nested in %s; only direct and function-codomain occurrences are strictly positive", d, t)
	}
	return nil
}

// firstMentioned reports a name of the set that occurs in t.
func firstMentioned(t *Term, names map[string]bool) (string, bool) {
	keys := make([]string, 0, len(names))
	for n := range names {
		keys = append(keys, n)
	}
	sort.Strings(keys)
	for _, n := range keys {
		if mentions(t, n) {
			return n, true
		}
	}
	return "", false
}

// dataBlock is the mutually inductive block of the family name: the
// families that occur in its constructors' fields and in whose fields it
// occurs, transitively, in registration order.
func dataBlock(k *kenv, name string) []*dataInfo {
	edges := func(d *dataInfo) []string {
		var out []string
		for _, cn := range d.ctors {
			ci := k.ctorInfo[cn]
			if ci == nil {
				continue
			}
			for other := range k.data {
				if other == d.name || slices.Contains(out, other) {
					continue
				}
				for _, f := range ci.fields {
					if mentions(f.Type, other) {
						out = append(out, other)
						break
					}
				}
			}
		}
		return out
	}
	reach := func(from string) map[string]bool {
		seen := map[string]bool{from: true}
		stack := []string{from}
		for len(stack) > 0 {
			n := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			d := k.data[n]
			if d == nil {
				continue
			}
			for _, m := range edges(d) {
				if !seen[m] {
					seen[m] = true
					stack = append(stack, m)
				}
			}
		}
		return seen
	}
	var block []*dataInfo
	for other := range reach(name) {
		if other == name || reach(other)[name] {
			if d := k.data[other]; d != nil {
				block = append(block, d)
			}
		}
	}
	sort.Slice(block, func(i, j int) bool { return block[i].order < block[j].order })
	return block
}

// sameParameters checks that two members of a block have the same
// parameters (by position and type), so they share one recursor.
func sameParameters(a, b *dataInfo) error {
	if a.name == b.name {
		return nil
	}
	if len(a.params) != len(b.params) {
		return fmt.Errorf("mutually inductive types %s and %s must have the same parameters", a.name, b.name)
	}
	for j := range a.params {
		pa, pb := a.tele[a.params[j]], b.tele[b.params[j]]
		ta := pa.Type
		for i := 0; i < j; i++ {
			ta = substTerm(ta, a.tele[a.params[i]].Name, &Term{Kind: KVar, Name: b.tele[b.params[i]].Name})
		}
		if !alphaEqual(ta, pb.Type) {
			return fmt.Errorf("mutually inductive types %s and %s must have the same parameters: %s : %s and %s : %s differ",
				a.name, b.name, pa.Name, pa.Type, pb.Name, pb.Type)
		}
	}
	return nil
}

// mentions reports whether name occurs in t (as a variable or type
// constructor).
func mentions(t *Term, name string) bool {
	if t == nil {
		return false
	}
	if (t.Kind == KVar || t.Kind == KCon) && t.Name == name {
		return true
	}
	for _, a := range t.Args {
		if mentions(a, name) {
			return true
		}
	}
	for _, b := range t.Binds {
		if mentions(b.Type, name) {
			return true
		}
	}
	for _, c := range t.Cases {
		if mentions(c.Body, name) {
			return true
		}
	}
	return false
}

type sortInfo struct {
	prop, sprop bool
	level       int
}

func sortOfSort(t *Term) (sortInfo, error) {
	t = typeBase(t)
	switch {
	case t == nil:
		return sortInfo{}, errors.New("missing sort")
	case t.Kind == KType:
		return sortInfo{level: int(t.Universe)}, nil
	case t.Kind == KProp || t.Kind == KCon && t.Name == "Prop":
		return sortInfo{prop: true}, nil
	case t.Kind == KSProp || t.Kind == KCon && t.Name == "SProp":
		return sortInfo{sprop: true}, nil
	}
	return sortInfo{}, fmt.Errorf("%s is not a universe", t)
}

func (s sortInfo) term() *Term {
	switch {
	case s.prop:
		return &Term{Kind: KProp}
	case s.sprop:
		return &Term{Kind: KSProp}
	}
	return &Term{Kind: KType, Universe: uint32(s.level)}
}

// --- Dependent pattern matching. ---

// caseInfo is what a constructor pattern binds for a scrutinee of a
// family type: the constructor's index variables and fields with their
// instantiated types and multiplicities, the definitions that unifying the
// constructor's indices with the scrutinee's makes (n := m + 1), and the
// remaining arithmetic index equations. absurd marks a constructor whose
// indices cannot equal the scrutinee's (Cons for a Vect 0 a).
type caseInfo struct {
	binds  []caseBind
	defs   []caseBind // Value set
	facts  []*Formula
	absurd bool
	ctor   *ctorInfo
}

type caseBind struct {
	name  string
	typ   *Term
	mult  ir.Mult
	value *Term
}

// ctorCase types the constructor pattern p against a scrutinee of type
// scrutTy.
func ctorCase(k *kenv, scrutTy *Term, p *Pattern) (*caseInfo, error) {
	ci := k.ctorInfo[p.Name]
	if ci == nil {
		return nil, typeError(p.Span, "unknown constructor %s in pattern", p.Name)
	}
	st := whnfType(k, scrutTy)
	if st == nil || st.Kind != KCon || st.Name != ci.data.name || len(st.Args) != len(ci.data.tele) {
		return nil, typeError(p.Span, "constructor %s builds %s, not %s", p.Name, ci.data.name, scrutTy)
	}
	nloc := p.Implicit
	if nloc != len(ci.locals) {
		return nil, typeError(p.Span, "pattern %s binds %d index variables, the constructor has %d", p.Name, nloc, len(ci.locals))
	}
	if len(p.Args)-nloc != len(ci.fields) {
		return nil, typeError(p.Span, "constructor %s takes %d fields, pattern has %d", p.Name, len(ci.fields), len(p.Args)-nloc)
	}
	out := &caseInfo{ctor: ci}
	sub := func(t *Term, from string, to *Term) *Term { return substTerm(t, from, to) }
	ren := map[string]*Term{}
	for j, i := range ci.data.params {
		ren[ci.params[j].Name] = st.Args[i]
	}
	apply := func(t *Term) *Term {
		for from, to := range ren {
			t = sub(t, from, to)
		}
		return t
	}
	for i, l := range ci.locals {
		name := p.Args[i].Name
		if p.Args[i].Kind != PatVar {
			return nil, typeError(p.Span, "index variable patterns must be variables")
		}
		out.binds = append(out.binds, caseBind{name: name, typ: apply(l.Type), mult: ir.Erased})
		ren[l.Name] = &Term{Kind: KVar, Name: name}
	}
	for i, f := range ci.fields {
		pa := p.Args[nloc+i]
		ft := apply(f.Type)
		name := pa.Name
		if pa.Kind != PatVar {
			name = "_" // nested patterns are typed by their own case
		}
		out.binds = append(out.binds, caseBind{name: name, typ: ft, mult: f.Mult})
		if pa.Kind == PatVar && f.Name != "" && f.Name != "_" {
			ren[f.Name] = &Term{Kind: KVar, Name: name}
		}
	}
	// Unify the constructor's indices with the scrutinee's.
	ck := k
	for _, b := range out.binds {
		if b.name != "_" {
			ck = ck.bind(b.name, b.typ, b.mult)
		}
	}
	locals := map[string]bool{}
	for _, b := range out.binds[:nloc] {
		locals[b.name] = true
	}
	for _, i := range ci.data.indices {
		lhs, rhs := peelOffsets(apply(ci.result.Args[i]), st.Args[i])
		if defEqIn(ck, lhs, rhs) {
			continue
		}
		switch {
		case rhs.Kind == KVar && isLocalVar(ck, rhs.Name) && !locals[rhs.Name] && !mentions(lhs, rhs.Name):
			def := caseBind{name: rhs.Name, typ: ci.data.tele[i].Type, value: lhs}
			out.defs = append(out.defs, def)
			ck = ck.define(def.name, def.typ, def.value)
		case lhs.Kind == KVar && locals[lhs.Name] && !mentions(rhs, lhs.Name):
			def := caseBind{name: lhs.Name, typ: ci.data.tele[i].Type, value: rhs}
			out.defs = append(out.defs, def)
			ck = ck.define(def.name, def.typ, def.value)
			delete(locals, lhs.Name)
		case isIntType(ci.data.tele[i].Type):
			l, r := termToLin(lhs), termToLin(rhs)
			if l == nil || r == nil {
				return nil, typeError(p.Span, "cannot unify the index %s of %s with %s", lhs, p.Name, rhs)
			}
			out.facts = append(out.facts, atomF(l, CompEq, r))
		default:
			if distinctHeads(ck, lhs, rhs) {
				out.absurd = true
				continue
			}
			return nil, typeError(p.Span, "cannot unify the index %s of %s with %s", lhs, p.Name, rhs)
		}
	}
	if len(out.facts) > 0 {
		// An arithmetic index equation no natural numbers satisfy makes
		// the case impossible.
		var hyps []string
		for _, f := range out.facts {
			if t, err := canonText(f); err == nil {
				hyps = append(hyps, t)
			}
		}
		for _, b := range out.binds {
			if isNatType(b.typ) {
				hyps = append(hyps, b.name+" ≥ 0")
			}
		}
		for i := range ck.bindings {
			if b := &ck.bindings[i]; isNatType(b.Type) && b.Value == nil {
				hyps = append(hyps, b.Name+" ≥ 0")
			}
		}
		if proves("false", hyps) {
			out.absurd = true
		}
	}
	return out, nil
}

// peelOffsets strips a common literal offset from two index terms:
// m + c = n + c holds exactly when m = n (addition of c is injective), so
// unification continues with m and n.
func peelOffsets(a, b *Term) (*Term, *Term) {
	for a.Kind == KPrim && b.Kind == KPrim && a.Name == "+" && b.Name == "+" && len(a.Args) == 2 && len(b.Args) == 2 &&
		a.Args[1].Kind == KLit && b.Args[1].Kind == KLit && a.Args[1].Text == b.Args[1].Text {
		a, b = a.Args[0], b.Args[0]
	}
	return a, b
}

func isLocalVar(k *kenv, name string) bool {
	b, ok := k.lookup(name)
	return ok && b.Value == nil
}

// distinctHeads reports two index terms with different constructor or
// literal heads.
func distinctHeads(k *kenv, a, b *Term) bool {
	e := newEvaluator(k)
	va, vb := e.eval(a, nil), e.eval(b, nil)
	switch {
	case va.kind == vLitV && vb.kind == vLitV:
		return va.name != vb.name
	case va.kind == vCtorV && vb.kind == vCtorV, va.kind == vTyConV && vb.kind == vTyConV:
		return va.name != vb.name
	}
	return false
}

// caseContext extends k with what a pattern binds.
func caseContext(k *kenv, ci *caseInfo) *kenv {
	for _, b := range ci.binds {
		if b.name != "_" {
			k = k.bind(b.name, b.typ, b.mult)
		}
	}
	for _, d := range ci.defs {
		k = k.define(d.name, d.typ, d.value)
	}
	return k
}

// --- The eliminator. ---

// recursorType is the type of D.rec for D in the block (the members of
// D's mutually inductive block; D alone when it is not mutual):
//
//	Π{params} (motive_E : Π indices_E (x : E params indices_E) → Type)_{E ∈ block}
//	  (one minor premise per constructor of the block)
//	  {indices} (x : D params indices) → motive_D indices x
//
// where the minor premise of a constructor C of E is
//
//	Π{locals} fields (one hypothesis motive_F idx f per field f of a
//	  block type F) → motive_E idx_C (C params locals fields).
//
// The parameters are D's; the other members' parameter names are renamed
// to them.
func recursorType(info *dataInfo, block []*dataInfo, ctors map[string]*ctorInfo) *Term {
	pi := func(b *Binding, body *Term) *Term {
		return &Term{Kind: KPi, Binds: []*Binding{b}, Args: []*Term{body}, Type: &Term{Kind: KType}}
	}
	v := func(n string) *Term { return &Term{Kind: KVar, Name: n} }
	app := func(f *Term, args ...*Term) *Term {
		if len(args) == 0 {
			return f
		}
		return &Term{Kind: KApp, Args: append([]*Term{f}, args...)}
	}
	motives := map[string]string{}
	members := map[string]*dataInfo{}
	for j, m := range block {
		motives[m.name] = motiveName(block, j)
		members[m.name] = m
	}
	// rename maps a member's parameter names to D's.
	rename := func(m *dataInfo, t *Term) *Term {
		for j, i := range m.params {
			if from, to := m.tele[i].Name, info.tele[info.params[j]].Name; from != to {
				t = substTerm(t, from, v(to))
			}
		}
		return t
	}
	family := func(m *dataInfo, indexArgs []*Term) *Term {
		out := &Term{Kind: KCon, Name: m.name, Args: make([]*Term, len(m.tele))}
		for j, i := range m.params {
			out.Args[i] = v(info.tele[info.params[j]].Name)
		}
		for j, i := range m.indices {
			out.Args[i] = indexArgs[j]
		}
		return out
	}
	indexVars := func(m *dataInfo) []*Term {
		var out []*Term
		for _, i := range m.indices {
			out = append(out, v(m.tele[i].Name))
		}
		return out
	}
	result := app(v(motives[info.name]), append(indexVars(info), v("$x"))...)
	ty := pi(&Binding{Name: "$x", Mult: ir.Unrestricted, Type: family(info, indexVars(info))}, result)
	for j := len(info.indices) - 1; j >= 0; j-- {
		b := *info.tele[info.indices[j]]
		b.Implicit = true
		ty = pi(&b, ty)
	}
	var all []*ctorInfo
	for _, m := range block {
		for _, cn := range m.ctors {
			all = append(all, ctors[cn])
		}
	}
	for c := len(all) - 1; c >= 0; c-- {
		premise := rename(all[c].data, minorPremise(all[c], motives, members, v, app, pi))
		for j, b := range all[c].params {
			if to := info.tele[info.params[j]].Name; b.Name != to {
				premise = substTerm(premise, b.Name, v(to))
			}
		}
		ty = pi(&Binding{Name: "$minor" + strconv.Itoa(c), Mult: ir.Unrestricted, Type: premise}, ty)
	}
	for j := len(block) - 1; j >= 0; j-- {
		m := block[j]
		// motive_E : Π indices_E (x : E …) → Type
		motiveTy := pi(&Binding{Name: "$x", Mult: ir.Unrestricted, Type: family(m, indexVars(m))}, &Term{Kind: KType})
		for i := len(m.indices) - 1; i >= 0; i-- {
			b := *m.tele[m.indices[i]]
			b.Type = rename(m, b.Type)
			motiveTy = pi(&b, motiveTy)
		}
		ty = pi(&Binding{Name: motives[m.name], Mult: ir.Unrestricted, Type: motiveTy}, ty)
	}
	for j := len(info.params) - 1; j >= 0; j-- {
		b := *info.tele[info.params[j]]
		b.Implicit, b.Mult = true, ir.Erased
		ty = pi(&b, ty)
	}
	return ty
}

// motiveName names the motive of the j-th member of a block.
func motiveName(block []*dataInfo, j int) string {
	if len(block) == 1 {
		return "$motive"
	}
	return "$motive" + strconv.Itoa(j)
}

func minorPremise(ci *ctorInfo, motives map[string]string, members map[string]*dataInfo, v func(string) *Term,
	app func(*Term, ...*Term) *Term, pi func(*Binding, *Term) *Term) *Term {
	indexOf := func(d *dataInfo, t *Term) []*Term {
		var out []*Term
		for _, i := range d.indices {
			out = append(out, t.Args[i])
		}
		return out
	}
	ctorArgs := []*Term{}
	for _, b := range ci.params {
		ctorArgs = append(ctorArgs, v(b.Name))
	}
	for _, b := range ci.locals {
		ctorArgs = append(ctorArgs, v(b.Name))
	}
	for i, f := range ci.fields {
		ctorArgs = append(ctorArgs, v(fieldName(f, i)))
	}
	body := app(v(motives[ci.data.name]), append(indexOf(ci.data, ci.result), app(v(ci.name), ctorArgs...))...)
	for i := len(ci.fields) - 1; i >= 0; i-- {
		f := ci.fields[i]
		if r := typeBase(f.Type); r != nil && r.Kind == KCon && motives[r.Name] != "" {
			ih := app(v(motives[r.Name]), append(indexOf(members[r.Name], r), v(fieldName(f, i)))...)
			body = pi(&Binding{Name: "$ih" + strconv.Itoa(i), Mult: ir.Unrestricted, Type: ih}, body)
		}
	}
	for i := len(ci.fields) - 1; i >= 0; i-- {
		f := *ci.fields[i]
		f.Name = fieldName(ci.fields[i], i)
		body = pi(&f, body)
	}
	for i := len(ci.locals) - 1; i >= 0; i-- {
		b := *ci.locals[i]
		body = pi(&b, body)
	}
	return body
}

func fieldName(f *Binding, i int) string {
	if f.Name != "" && f.Name != "_" {
		return f.Name
	}
	return "$f" + strconv.Itoa(i)
}

// recursor ι-reduces D.rec params motives minors indices (C … fields),
// with C a constructor of a member E of D's block, to C's minor premise
// applied to its index variables, fields and the recursive results (the
// recursor of the member each recursive field belongs to).
func (e *evaluator) recursor(call *value) (*value, bool) {
	name := call.name[:len(call.name)-len(".rec")]
	info := e.k.data[name]
	if info == nil {
		return nil, false
	}
	block := dataBlock(e.k, name)
	nctors := 0
	for _, m := range block {
		nctors += len(m.ctors)
	}
	shared := len(info.params) + len(block) + nctors
	n := shared + len(info.indices) + 1
	if len(call.spine) != n {
		return nil, false
	}
	args := make([]*value, n)
	for i, el := range call.spine {
		if el.kind != eApp {
			return nil, false
		}
		args[i] = el.arg
	}
	major := args[n-1]
	if major.kind != vCtorV {
		return nil, false
	}
	ci := e.k.ctorInfo[major.name]
	if ci == nil || ci.data != info {
		return nil, false
	}
	c, at := -1, 0
	for _, m := range block {
		for _, cn := range m.ctors {
			if cn == major.name {
				c = at
			}
			at++
		}
	}
	minor := args[len(info.params)+len(block)+c]
	own := major.args[len(info.params):]
	if len(own) != len(ci.locals)+len(ci.fields) {
		return nil, false
	}
	out := minor
	for _, a := range own {
		out = e.apply(out, a)
	}
	members := map[string]*dataInfo{}
	for _, m := range block {
		members[m.name] = m
	}
	for i, f := range ci.fields {
		r := typeBase(f.Type)
		if r == nil || r.Kind != KCon || members[r.Name] == nil {
			continue
		}
		rec := &value{kind: vNeu, level: -1, name: r.Name + ".rec"}
		for _, a := range args[:shared] {
			rec = withElim(rec, elim{kind: eApp, arg: a})
		}
		// The recursive field's indices, read from its type under the
		// constructor's own arguments.
		env := (*venv)(nil)
		for j, b := range ci.params {
			env = &venv{name: b.Name, val: args[j], parent: env}
		}
		for j, b := range ci.locals {
			env = &venv{name: b.Name, val: own[j], parent: env}
		}
		for j, g := range ci.fields[:i] {
			env = &venv{name: fieldName(g, j), val: own[len(ci.locals)+j], parent: env}
		}
		for _, ix := range members[r.Name].indices {
			rec = withElim(rec, elim{kind: eApp, arg: e.eval(r.Args[ix], env)})
		}
		rec = withElim(rec, elim{kind: eApp, arg: own[len(ci.locals)+i]})
		if v, ok := e.recursor(rec); ok {
			rec = v
		}
		out = e.apply(out, rec)
	}
	return out, true
}
