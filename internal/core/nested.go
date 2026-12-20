package core

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/ir"
)

// Nested inductive types (Lean 4; the translation of nested inductives to
// mutually inductive ones).
//
// A member of a mutually inductive block may occur in a constructor field
// nested inside a container: as the element type of an Array, or as an
// argument of an inductive family F outside the block at one of F's
// parameters,
//
//	data Rose (a : Type) where
//	  Node : a -> List (Rose a) -> Rose a
//
// Such an occurrence is strictly positive when F's constructors,
// instantiated at the arguments, use them strictly positively in turn:
// each of their fields is checked as a field of the block. `List (Rose a)`
// is then an auxiliary member of the block, the inductive type whose
// constructors are List's at `Rose a`, so every value is still a finite
// tree. Structural recursion extends through it (a Rose's children list
// is smaller than the Rose, its head smaller than the list; termination.go)
// and the block's joint recursor takes a motive for every auxiliary
// member and a minor premise for each of its constructors; D.rec_j, for
// the block's first family D, eliminates the j-th auxiliary member.
//
// An Array's element is a strictly positive position too. An array holds
// its elements by index rather than by constructor, so the recursor
// passes an Array field as data (no hypothesis) and recursion through
// one is well founded on structural size instead: `array_get xs i`, with
// 0 ≤ i < array_len xs proved at the call, is a strict subterm of xs.
//
// The parameter arguments of a nested occurrence may not depend on the
// constructor's own arguments, and the block may occur neither in F's
// index arguments nor in its index types: the auxiliary member is a
// family over the block's parameters, like a declared member.

// maxNesting bounds how deep nested occurrences expand: a container whose
// constructors nest their parameter ever deeper (a non-uniform parameter,
// as Nest (List a) in a field of Nest a) has no finite translation.
const maxNesting = 16

// maxAuxMembers bounds the auxiliary members of one block's recursor.
const maxAuxMembers = 64

// positivity checks the occurrences of a block's members in constructor
// field types (Coquand & Paulin-Mohring's strict positivity).
type positivity struct {
	k     *kenv
	block map[string]bool
	open  []nestedInst // the nested occurrences being expanded, outermost first
}

// field reports a non-strictly-positive occurrence of a member in the
// field type t. bound names the constructor's own arguments in scope, on
// which a nested occurrence's parameters may not depend.
func (p *positivity) field(t *Term, bound map[string]bool) error {
	t = typeBase(t)
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KPi:
		inner := bound
		for _, b := range t.Binds {
			if d, ok := firstMentioned(b.Type, p.block); ok {
				return fmt.Errorf("%s occurs negatively (to the left of an arrow) in %s: the type is not strictly positive", d, t)
			}
			inner = withBound(inner, b.Name)
		}
		return p.field(t.Args[0], inner)
	case KCon:
		if p.block[t.Name] {
			for _, a := range t.Args {
				if d, ok := firstMentioned(a, p.block); ok {
					return fmt.Errorf("%s occurs inside the arguments of %s in %s", d, t.Name, t)
				}
			}
			return nil
		}
		if _, ok := firstMentioned(t, p.block); ok {
			return p.nested(t, bound)
		}
		return nil
	case KSigma:
		// Both components of a pair are strictly positive positions.
		inner := bound
		for _, b := range t.Binds {
			if err := p.field(b.Type, inner); err != nil {
				return err
			}
			inner = withBound(inner, b.Name)
		}
		if len(t.Args) > 0 {
			return p.field(t.Args[0], inner)
		}
		return nil
	case KSum:
		for _, a := range t.Args {
			if err := p.field(a, bound); err != nil {
				return err
			}
		}
		return nil
	case KRefine:
		if len(t.Args) > 0 {
			return p.field(t.Args[0], bound)
		}
	}
	if d, ok := firstMentioned(t, p.block); ok {
		return fmt.Errorf("%s occurs nested in %s; only direct, function-codomain and container-parameter occurrences are strictly positive", d, t)
	}
	return nil
}

// nested checks an occurrence of members in the arguments of the
// container t, a type constructor outside the block.
func (p *positivity) nested(t *Term, bound map[string]bool) error {
	for _, a := range t.Args {
		if _, ok := firstMentioned(a, p.block); ok && mentionsFree(a, bound) {
			return fmt.Errorf("the nested occurrence %s depends on the constructor's own arguments: its parameters may mention only the family's parameters", t)
		}
	}
	if t.Name == "Array" {
		if len(t.Args) != 1 {
			return fmt.Errorf("%s is not an array type", t)
		}
		// An array's element is a strictly positive position.
		return p.field(t.Args[0], bound)
	}
	info := p.k.data.At(t.Name)
	if info == nil {
		d, _ := firstMentioned(t, p.block)
		return fmt.Errorf("%s occurs nested in %s, which is neither an inductive type nor Array: only direct, function-codomain and container-parameter occurrences are strictly positive", d, t)
	}
	if len(t.Args) != len(info.tele) {
		return fmt.Errorf("%s is applied to %d arguments, not its %d", t.Name, len(t.Args), len(info.tele))
	}
	for _, i := range info.indices {
		if d, ok := firstMentioned(t.Args[i], p.block); ok {
			return fmt.Errorf("%s occurs in the index %s of %s in %s: a nested occurrence must be at a parameter", d, info.tele[i].Name, t.Name, t)
		}
	}
	inst := nestedInst{name: t.Name, args: paramArgs(info, t)}
	for _, o := range p.open {
		if o.same(inst) {
			return nil // a recursive occurrence of the auxiliary member being checked
		}
	}
	if len(p.open) == maxNesting {
		return fmt.Errorf("the nested occurrence %s expands more than %d levels deep (a parameter nested ever deeper has no finite translation to mutual inductive types)", t, maxNesting)
	}
	p.open = append(p.open, inst)
	defer func() { p.open = p.open[:len(p.open)-1] }()
	args := inst.args
	ind := instIndices(info, args, func(i int) string { return "$i" + strconv.Itoa(i) })
	for _, b := range ind {
		if d, ok := firstMentioned(b.Type, p.block); ok {
			return fmt.Errorf("%s occurs in the type of the index %s of %s in %s: a nested occurrence must be at a parameter that no index type mentions", d, b.Name, t.Name, t)
		}
	}
	n := 0
	fresh := func() string {
		n++
		return "$v" + strconv.Itoa(n)
	}
	for _, cn := range info.ctors {
		ci := p.k.ctorInfo.At(cn)
		if ci == nil {
			return fmt.Errorf("%s's constructor %s is not registered", t.Name, cn)
		}
		locals, fields, result := instCtor(ci, args, fresh)
		inner := map[string]bool{}
		for _, b := range append(locals, fields...) {
			if err := p.field(b.Type, inner); err != nil {
				return fmt.Errorf("%w (in %s's constructor %s at %s)", err, t.Name, cn, t)
			}
			inner[b.Name] = true
		}
		for _, i := range info.indices {
			if d, ok := firstMentioned(result.Args[i], p.block); ok {
				return fmt.Errorf("%s occurs in the index %s of %s's constructor %s at %s", d, info.tele[i].Name, t.Name, cn, t)
			}
		}
	}
	return nil
}

func withBound(bound map[string]bool, name string) map[string]bool {
	if name == "" || name == "_" || bound[name] {
		return bound
	}
	out := maps.Clone(bound)
	if out == nil {
		out = map[string]bool{}
	}
	out[name] = true
	return out
}

// mentionsFree reports whether t has a free variable of the set.
func mentionsFree(t *Term, names map[string]bool) bool {
	if len(names) == 0 {
		return false
	}
	free := map[string]bool{}
	freeNames(t, free)
	for n := range free {
		if names[n] {
			return true
		}
	}
	return false
}

// paramArgs are the arguments of the family application t at the
// family's parameters.
func paramArgs(info *dataInfo, t *Term) []*Term {
	out := make([]*Term, len(info.params))
	for j, i := range info.params {
		out[j] = t.Args[i]
	}
	return out
}

// nestedInst is an application of a family to parameter arguments: the
// auxiliary member of a nested occurrence, at any indices.
type nestedInst struct {
	name string
	args []*Term // the arguments at the family's parameters
}

func (a nestedInst) same(b nestedInst) bool {
	if a.name != b.name || len(a.args) != len(b.args) {
		return false
	}
	for i := range a.args {
		if !alphaEqual(a.args[i], b.args[i]) {
			return false
		}
	}
	return true
}

// telescope is a constructor's argument binders and result, copied so
// they can be instantiated.
type telescope struct {
	binds  []*Binding
	result *Term
}

func newTelescope(binds []*Binding, result *Term) *telescope {
	tl := &telescope{binds: make([]*Binding, len(binds)), result: result}
	for i, b := range binds {
		c := *b
		tl.binds[i] = &c
	}
	return tl
}

// replace substitutes to for the free name old in the types from binder
// from on and in the result, up to a binder that rebinds old.
func (tl *telescope) replace(from int, old string, to *Term) {
	for j := from; j < len(tl.binds); j++ {
		tl.binds[j].Type = substTerm(tl.binds[j].Type, old, to)
		if tl.binds[j].Name == old {
			return
		}
	}
	tl.result = substTerm(tl.result, old, to)
}

// rename renames binder i (and its occurrences in the later types and
// the result).
func (tl *telescope) rename(i int, name string) {
	old := tl.binds[i].Name
	tl.binds[i].Name = name
	if old != "" && old != "_" {
		tl.replace(i+1, old, &Term{Kind: KVar, Name: name})
	}
}

// instantiate substitutes the arguments for the parameter names
// simultaneously: through fresh intermediates, so an argument mentioning
// another parameter's name is not substituted into again.
func (tl *telescope) instantiate(params []string, args []*Term) {
	for j, p := range params {
		tl.replace(0, p, &Term{Kind: KVar, Name: "$p" + strconv.Itoa(j)})
	}
	for j := range params {
		tl.replace(0, "$p"+strconv.Itoa(j), args[j])
	}
}

// instCtor instantiates the constructor ci of a family at the parameter
// arguments args: its index variables and fields, renamed by fresh so no
// argument's free name is captured, and its result.
func instCtor(ci *ctorInfo, args []*Term, fresh func() string) (locals, fields []*Binding, result *Term) {
	tl := newTelescope(append(append([]*Binding(nil), ci.locals...), ci.fields...), ci.result)
	for i := range tl.binds {
		tl.rename(i, fresh())
	}
	params := make([]string, len(ci.params))
	for j, b := range ci.params {
		params[j] = b.Name
	}
	tl.instantiate(params, args)
	return tl.binds[:len(ci.locals)], tl.binds[len(ci.locals):], tl.result
}

// instIndices instantiates a family's index binders at the parameter
// arguments args, the i-th renamed name(i).
func instIndices(info *dataInfo, args []*Term, name func(int) string) []*Binding {
	var binds []*Binding
	for _, i := range info.indices {
		binds = append(binds, info.tele[i])
	}
	tl := newTelescope(binds, nil)
	for i := range tl.binds {
		tl.rename(i, name(i))
	}
	params := make([]string, len(info.params))
	for j, i := range info.params {
		params[j] = info.tele[i].Name
	}
	tl.instantiate(params, args)
	for _, b := range tl.binds {
		b.Implicit = false
	}
	return tl.binds
}

// recLayout is a block's joint recursor: its members — the families of
// the mutually inductive block, then the auxiliary members of their
// nested occurrences in order of discovery — and their constructors in
// the order of the minor premises, each with the fields its premise
// takes a hypothesis for.
type recLayout struct {
	info    *dataInfo // the family whose parameters the recursor binds
	params  []string  // their names
	members []*recMember
	block   int // the declared members: the first block ones
	nctors  int
}

// recMember is a type of a recursor's block.
type recMember struct {
	data    *dataInfo
	args    []*Term    // an auxiliary member: the arguments at data's parameters (nil for a declared one)
	indices []*Binding // the index binders, named for the recursor
	sort    *Term      // the sort its motive returns
	ctors   []*recCtor
	first   int    // the position of its first constructor's minor premise
	rec     string // its recursor
}

// recCtor is a constructor of a member, instantiated at the member's
// parameters.
type recCtor struct {
	ci     *ctorInfo
	locals []*Binding
	fields []*Binding
	result *Term // the family application the constructor builds
	ihs    []recIH
}

// recIH is a field of a member's type: the minor premise's hypothesis
// for it is the member's motive at the field's indices and the field.
type recIH struct {
	field  int
	member int
	index  []*Term
}

// recLayoutOf lays out the recursor of info, a family of the mutually
// inductive block.
func recLayoutOf(k *kenv, info *dataInfo, block []*dataInfo) *recLayout {
	L := &recLayout{info: info, block: len(block)}
	for _, i := range info.params {
		L.params = append(L.params, info.tele[i].Name)
	}
	vars := make([]*Term, len(L.params))
	for q, p := range L.params {
		vars[q] = &Term{Kind: KVar, Name: p}
	}
	n := 0
	fresh := func() string {
		n++
		return "$v" + strconv.Itoa(n)
	}
	// clash renames the binders of a member's telescope that the
	// recursor's parameter names would be captured by.
	clash := func(m *dataInfo, tl *telescope) {
		if m == info {
			return
		}
		for i, b := range tl.binds {
			if slices.Contains(L.params, b.Name) {
				tl.rename(i, fresh())
			}
		}
	}
	for _, m := range block {
		mem := &recMember{data: m, sort: elimSort(k, m), rec: m.name + ".rec"}
		mp := make([]string, len(m.params))
		for q, i := range m.params {
			mp[q] = m.tele[i].Name
		}
		var ib []*Binding
		for _, i := range m.indices {
			ib = append(ib, m.tele[i])
		}
		tl := newTelescope(ib, nil)
		clash(m, tl)
		if len(mp) == len(vars) {
			tl.instantiate(mp, vars)
		}
		mem.indices = tl.binds
		for _, cn := range m.ctors {
			ci := k.ctorInfo.At(cn)
			if ci == nil || len(ci.params) != len(vars) {
				continue
			}
			nl := len(ci.locals)
			tl := newTelescope(append(append([]*Binding(nil), ci.locals...), ci.fields...), ci.result)
			for i, f := range ci.fields {
				tl.rename(nl+i, fieldName(f, i))
			}
			clash(m, tl)
			cp := make([]string, len(ci.params))
			for q, b := range ci.params {
				cp[q] = b.Name
			}
			tl.instantiate(cp, vars)
			mem.ctors = append(mem.ctors, &recCtor{ci: ci, locals: tl.binds[:nl], fields: tl.binds[nl:], result: tl.result})
		}
		L.members = append(L.members, mem)
	}
	// The members' fields, the auxiliary members' too as they are found.
	for j := 0; j < len(L.members); j++ {
		for _, c := range L.members[j].ctors {
			bound := map[string]bool{}
			for _, b := range append(append([]*Binding(nil), c.locals...), c.fields...) {
				bound[b.Name] = true
			}
			for i, f := range c.fields {
				if t, index, ok := L.recursive(k, f.Type, bound, j, fresh); ok {
					c.ihs = append(c.ihs, recIH{field: i, member: t, index: index})
				}
			}
		}
	}
	for _, m := range L.members {
		m.first = L.nctors
		L.nctors += len(m.ctors)
	}
	return L
}

// recursive classifies a field type: a declared member applied to the
// recursor's parameters, or a family outside the block applied to
// parameter arguments that mention the block (its auxiliary member,
// added when new). It reports the member and the field's index
// arguments. A function, an array or a non-uniform application gets no
// hypothesis.
func (L *recLayout) recursive(k *kenv, t *Term, bound map[string]bool, owner int, fresh func() string) (int, []*Term, bool) {
	r := typeBase(t)
	if r == nil || r.Kind != KCon {
		return 0, nil, false
	}
	for j := range L.block {
		m := L.members[j].data
		if m.name != r.Name {
			continue
		}
		if len(r.Args) != len(m.tele) {
			return 0, nil, false
		}
		for q, i := range m.params {
			if a := r.Args[i]; a.Kind != KVar || a.Name != L.params[q] || bound[a.Name] {
				return 0, nil, false
			}
		}
		return j, indexArgs(m, r), true
	}
	f := k.data.At(r.Name)
	if f == nil || len(r.Args) != len(f.tele) {
		return 0, nil, false
	}
	args := paramArgs(f, r)
	nested := false
	for _, a := range args {
		if mentionsFree(a, bound) {
			return 0, nil, false
		}
		nested = nested || L.mentionsBlock(a)
	}
	if !nested {
		return 0, nil, false
	}
	for _, i := range f.indices {
		if L.mentionsBlock(r.Args[i]) {
			return 0, nil, false
		}
	}
	inst := nestedInst{name: f.name, args: args}
	for j := L.block; j < len(L.members); j++ {
		if (nestedInst{name: L.members[j].data.name, args: L.members[j].args}).same(inst) {
			return j, indexArgs(f, r), true
		}
	}
	if len(L.members)-L.block == maxAuxMembers {
		return 0, nil, false
	}
	mem := &recMember{data: f, sort: L.members[owner].sort,
		rec: L.members[0].data.name + ".rec_" + strconv.Itoa(len(L.members)-L.block+1)}
	for _, a := range args {
		mem.args = append(mem.args, cloneTerm(a))
	}
	mem.indices = instIndices(f, mem.args, func(int) string { return fresh() })
	for _, cn := range f.ctors {
		ci := k.ctorInfo.At(cn)
		if ci == nil || len(ci.params) != len(args) {
			continue
		}
		locals, fields, result := instCtor(ci, mem.args, fresh)
		mem.ctors = append(mem.ctors, &recCtor{ci: ci, locals: locals, fields: fields, result: result})
	}
	L.members = append(L.members, mem)
	return len(L.members) - 1, indexArgs(f, r), true
}

func (L *recLayout) mentionsBlock(t *Term) bool {
	for j := range L.block {
		if mentions(t, L.members[j].data.name) {
			return true
		}
	}
	return false
}

// indexArgs are the arguments of the family application t at the
// family's indices.
func indexArgs(info *dataInfo, t *Term) []*Term {
	out := make([]*Term, len(info.indices))
	for j, i := range info.indices {
		out[j] = t.Args[i]
	}
	return out
}

// member is the position of the declared member info.
func (L *recLayout) member(info *dataInfo) int {
	for j := range L.block {
		if L.members[j].data == info {
			return j
		}
	}
	return -1
}

// family is member m's type at the index arguments.
func (L *recLayout) family(m *recMember, index []*Term) *Term {
	out := &Term{Kind: KCon, Name: m.data.name, Args: make([]*Term, len(m.data.tele))}
	for q, i := range m.data.params {
		if m.args != nil {
			out.Args[i] = cloneTerm(m.args[q])
		} else {
			out.Args[i] = &Term{Kind: KVar, Name: L.params[q]}
		}
	}
	for j, i := range m.data.indices {
		out.Args[i] = index[j]
	}
	return out
}

func (L *recLayout) motive(j int) string {
	if len(L.members) == 1 {
		return "$motive"
	}
	return "$motive" + strconv.Itoa(j)
}

// recursorType is the type of member target's recursor:
//
//	Π{params} (motive_E : Π indices_E (x : E params indices_E) → sort_E)_E
//	  (one minor premise per constructor of every member)
//	  {indices} (x : T params indices) → motive_T indices x
//
// where the minor premise of a constructor C of E is
//
//	Π{locals} fields (one hypothesis motive_F idx f per field f of a
//	  member's type F) → motive_E idx_C (C params locals fields).
func (L *recLayout) recursorType(target int) *Term {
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
	indexVars := func(m *recMember) []*Term {
		out := make([]*Term, len(m.indices))
		for i, b := range m.indices {
			out[i] = v(b.Name)
		}
		return out
	}
	t := L.members[target]
	ty := pi(&Binding{Name: "$x", Mult: ir.Unrestricted, Type: L.family(t, indexVars(t))},
		app(v(L.motive(target)), append(indexVars(t), v("$x"))...))
	for i := len(t.indices) - 1; i >= 0; i-- {
		b := *t.indices[i]
		b.Implicit = true
		ty = pi(&b, ty)
	}
	for j := len(L.members) - 1; j >= 0; j-- {
		m := L.members[j]
		for c := len(m.ctors) - 1; c >= 0; c-- {
			ty = pi(&Binding{Name: "$minor" + strconv.Itoa(m.first+c), Mult: ir.Unrestricted, Type: L.minorPremise(j, m.ctors[c])}, ty)
		}
	}
	for j := len(L.members) - 1; j >= 0; j-- {
		m := L.members[j]
		motiveTy := pi(&Binding{Name: "$x", Mult: ir.Unrestricted, Type: L.family(m, indexVars(m))}, m.sort)
		for i := len(m.indices) - 1; i >= 0; i-- {
			b := *m.indices[i]
			b.Implicit = false
			motiveTy = pi(&b, motiveTy)
		}
		ty = pi(&Binding{Name: L.motive(j), Mult: ir.Unrestricted, Type: motiveTy}, ty)
	}
	for q := len(L.params) - 1; q >= 0; q-- {
		b := *L.info.tele[L.info.params[q]]
		b.Implicit, b.Mult = true, ir.Erased
		ty = pi(&b, ty)
	}
	return ty
}

// minorPremise is the premise of the constructor c of member j.
func (L *recLayout) minorPremise(j int, c *recCtor) *Term {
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
	m := L.members[j]
	var ctorArgs []*Term
	if m.args != nil {
		for _, a := range m.args {
			ctorArgs = append(ctorArgs, cloneTerm(a))
		}
	} else {
		for _, p := range L.params {
			ctorArgs = append(ctorArgs, v(p))
		}
	}
	for _, b := range c.locals {
		ctorArgs = append(ctorArgs, v(b.Name))
	}
	for _, f := range c.fields {
		ctorArgs = append(ctorArgs, v(f.Name))
	}
	body := app(v(L.motive(j)), append(cloneTerms(indexArgs(m.data, c.result)), app(v(c.ci.name), ctorArgs...))...)
	for h := len(c.ihs) - 1; h >= 0; h-- {
		ih := c.ihs[h]
		hyp := app(v(L.motive(ih.member)), append(cloneTerms(ih.index), v(c.fields[ih.field].Name))...)
		body = pi(&Binding{Name: "$ih" + strconv.Itoa(ih.field), Mult: ir.Unrestricted, Type: hyp}, body)
	}
	for i := len(c.fields) - 1; i >= 0; i-- {
		f := *c.fields[i]
		body = pi(&f, body)
	}
	for i := len(c.locals) - 1; i >= 0; i-- {
		b := *c.locals[i]
		body = pi(&b, body)
	}
	return body
}

func cloneTerms(ts []*Term) []*Term {
	out := make([]*Term, len(ts))
	for i, t := range ts {
		out[i] = cloneTerm(t)
	}
	return out
}

// splitRecursor splits a recursor's name: D.rec (aux 0) or D.rec_j, the
// recursor of the j-th auxiliary member of D's block.
func splitRecursor(name string) (family string, aux int, ok bool) {
	if f, found := strings.CutSuffix(name, ".rec"); found {
		return f, 0, true
	}
	i := strings.LastIndex(name, ".rec_")
	if i <= 0 {
		return "", 0, false
	}
	j, err := strconv.Atoi(name[i+len(".rec_"):])
	if err != nil || j < 1 || strconv.Itoa(j) != name[i+len(".rec_"):] {
		return "", 0, false
	}
	return name[:i], j, true
}

// recursor ι-reduces a recursor application T.rec params motives minors
// indices (C … fields), with C a constructor of the member T, to C's minor
// premise applied to its index variables, fields and the recursive results
// (the recursor of the member each such field belongs to).
func (e *evaluator) recursor(call *value) (*value, bool) {
	name, aux, ok := splitRecursor(call.name)
	if !ok {
		return nil, false
	}
	info := e.k.data.At(name)
	if info == nil {
		return nil, false
	}
	block := dataBlock(e.k, name)
	L := recLayoutOf(e.k, info, block)
	target := L.member(info)
	if aux > 0 {
		if target != 0 || L.block+aux > len(L.members) {
			return nil, false
		}
		target = L.block + aux - 1
	}
	if target < 0 {
		return nil, false
	}
	m := L.members[target]
	shared := len(L.params) + len(L.members) + L.nctors
	n := shared + len(m.indices) + 1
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
	ord := slices.IndexFunc(m.ctors, func(c *recCtor) bool { return c.ci.name == major.name })
	if ord < 0 {
		return nil, false
	}
	c := m.ctors[ord]
	if len(major.args) != len(c.ci.params)+len(c.locals)+len(c.fields) {
		return nil, false
	}
	own := major.args[len(c.ci.params):]
	out := args[len(L.params)+len(L.members)+m.first+ord]
	for _, a := range own {
		out = e.apply(out, a)
	}
	// The fields' indices, read from their types under the constructor's
	// own arguments.
	var env *venv
	for q, p := range L.params {
		env = &venv{name: p, val: args[q], parent: env}
	}
	for i, b := range append(append([]*Binding(nil), c.locals...), c.fields...) {
		env = &venv{name: b.Name, val: own[i], parent: env}
	}
	for _, ih := range c.ihs {
		rec := &value{kind: vNeu, level: -1, name: L.members[ih.member].rec}
		for _, a := range args[:shared] {
			rec = withElim(rec, elim{kind: eApp, arg: a})
		}
		for _, ix := range ih.index {
			rec = withElim(rec, elim{kind: eApp, arg: e.eval(ix, env)})
		}
		rec = withElim(rec, elim{kind: eApp, arg: own[len(c.locals)+ih.field]})
		if v, ok := e.recursor(rec); ok {
			rec = v
		}
		out = e.apply(out, rec)
	}
	return out, true
}
