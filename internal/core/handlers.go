package core

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// The term translation of LowerEffects (evidence.go).
//
// A function body is translated in continuation-passing style at compile
// time: tr(t, e, k) generates the code that evaluates t and continues with
// k (a Go function from the value's atom to the rest of the code; nil is
// the identity, ending the region). Where a call can yield, the generated
// code tests the yield cell after it; the rest of the computation is
// materialized once as a join function j%N with its continuation
// constructor K%N, which both the yield path (as a value) and, past a
// branch, the normal path (as a direct call) use. Inline, the normal path
// continues without a call, so code that does not yield runs straight
// through.
//
// A region is the extent a continuation may cover: the function body, or
// the body of a handle whose clauses are reached by yielding. Inside a
// handle region of the same function a perform of the handler's operation
// calls the clause directly, and a yield that reaches the region's end
// enters the handler's prompt function.

type kfn func(v *Term) *Term

type region struct {
	key        string
	handle     *Term // nil: the function body
	h          *handlerInfo
	pf         *promptFn
	cell       string   // this activation's parameter cell
	outerCells []string // the cells the prompt's clauses use, in pf.cells order
}

type clauseEnv struct {
	general bool
	h       *handlerInfo
	pf      *promptFn // general clauses
	cell    string    // the handler's parameter cell
	snaps   []string  // the parameters at clause entry
	k       string    // the continuation (general clauses)
	// A general clause inlined at its perform: resume runs rest, the rest
	// of the handled computation from x.
	rest *Term
	x    string
}

type tenv struct {
	fnKey  string
	root   string
	scope  string           // flow analysis scope of the source function
	vars   map[string]*Term // source local → its translated atom
	abs    absEnv           // source local → the closures it may hold
	ev     evidence
	cells  map[string]string // parameterised handler → its cell variable
	yc     string            // the yield cell variable; "" when nothing can yield
	reg    *region
	clause *clauseEnv
	locals map[string]bool // every local name of the generated function family
	mults  map[string]ir.Mult
	salt   string // distinguishes the copies of an inlined clause body
}

func (e *tenv) with(src string, atom *Term, s closureSet) *tenv {
	n := *e
	n.vars = make(map[string]*Term, len(e.vars)+1)
	for k, v := range e.vars {
		n.vars[k] = v
	}
	n.vars[src] = atom
	n.abs = e.abs.with(src, s)
	return &n
}

type joinFn struct {
	name   string
	ctor   string
	fields []string
	yc     string
}

type promptFn struct {
	key       string
	name      string
	h         *handlerInfo
	ev        evidence
	cells     []string // outer parameterised handlers, sorted
	prop      []string // operations of outer handlers the prompt passes on
	monadic   bool
	clauseFns map[string]string // general clauses by operation
	frame     string            // the continuation constructor of the prompt frame
}

func (l *effLower) fail(err error) {
	if l.err == nil {
		l.err = err
	}
}

// id numbers (p, role) pairs in first-use order; the translation visits
// terms in a fixed order, so generated names are reproducible.
func (l *effLower) id(p any, role string) int {
	key := struct {
		p    any
		role string
	}{p, role}
	if n, ok := l.ids[key]; ok {
		return n
	}
	n := len(l.ids) + 1
	l.ids[key] = n
	return n
}

func (l *effLower) local(e *tenv, base string, p any, role string, mult ir.Mult) string {
	name := fmt.Sprintf("%s%%%d", base, l.id(p, role+e.salt))
	e.locals[name] = true
	if mult == ir.Linear {
		e.mults[name] = mult
	}
	return name
}

func (l *effLower) newName(prefix string) string {
	l.names++
	return fmt.Sprintf("%s%%%d", prefix, l.names)
}

// Term builders.

func mkApp(fn string, args ...*Term) *Term {
	return &Term{Kind: KApp, Args: append([]*Term{varTerm(fn)}, args...)}
}

func mkLet(name string, value, body *Term) *Term {
	return &Term{Kind: KLet, Binds: []*Binding{{Name: name, Mult: ir.Unrestricted}}, Args: []*Term{value, body}, Type: body.Type}
}

func mkIf(c, a, b *Term) *Term {
	return &Term{Kind: KIf, Args: []*Term{c, a, b}, Type: a.Type}
}

func cellGet(cell string, i int) *Term {
	return mkApp(ArrayGetUnchecked, varTerm(cell), intLit(int64(i)))
}

// cellSet stores v at word i of cell before body.
func cellSet(cell string, i int, v, body *Term) *Term {
	return mkLet("_", mkApp(ArraySetInPlaceUnchecked, varTerm(cell), intLit(int64(i)), v), body)
}

func tagIsZero(yc string) *Term {
	return &Term{Kind: KPrim, Name: "≡", Args: []*Term{cellGet(yc, ycTag), intLit(0)}, Type: boolType()}
}

func isAtom(t *Term) bool {
	return t.Kind == KVar || t.Kind == KLit || t.Kind == KUnit
}

func (l *effLower) bindAtom(v, src *Term, e *tenv, k kfn) *Term {
	if k == nil {
		return v
	}
	if isAtom(v) {
		return k(v)
	}
	name := l.local(e, "t", src, "t", ir.Unrestricted)
	return mkLet(name, v, k(&Term{Kind: KVar, Name: name, Type: v.Type}))
}

// mayYield reports whether evaluating t can leave a yield in the cell
// under e.
func (l *effLower) mayYield(t *Term, e *tenv) bool {
	if e.clause != nil && e.clause.general && e.clause.pf.monadic && containsResume(t) {
		return true
	}
	return l.yields(l.opsIn(t, e), e.ev)
}

// opsIn are the operations evaluating t may perform in e. A source term
// has one closure environment per generated function family.
func (l *effLower) opsIn(t *Term, e *tenv) opSet {
	key := termKey{t, e.fnKey}
	if s, ok := l.termOps[key]; ok {
		return s
	}
	var acc opSet
	for {
		acc = opSet{}
		l.absWalk(t, e.scope, e.abs, acc)
		if !l.opsDirty {
			break
		}
		l.settle()
	}
	l.termOps[key] = acc
	return acc
}

// multishotIn reports whether a multishot handler of ev reaches an
// operation of ops by yielding: the continuation may then run twice.
func (l *effLower) multishotIn(ops opSet, ev evidence) bool {
	for op := range ops {
		if h := ev[op]; h != "" && l.general(h, op) && IsMultishot(l.handlers[h].decl) {
			return true
		}
	}
	return false
}

func (l *effLower) inline(e *tenv) bool {
	return e.reg.handle != nil && l.segment != e.reg.key
}

// tr translates t and continues with k.
func (l *effLower) tr(t *Term, e *tenv, k kfn) *Term {
	if l.err != nil {
		return &Term{Kind: KUnit}
	}
	if !l.mayYield(t, e) {
		return l.bindAtom(l.pure(t, e), t, e, k)
	}
	switch t.Kind {
	case KLet:
		b := t.Binds[0]
		set := l.absOf(t.Args[0], e.scope, e.abs)
		return l.tr(t.Args[0], e, func(v *Term) *Term {
			name := l.local(e, b.Name, t, "let", b.Mult)
			return mkLet(name, v, l.tr(t.Args[1], e.with(b.Name, &Term{Kind: KVar, Name: name, Type: b.Type}, set), k))
		})
	case KIf:
		return l.tr(t.Args[0], e, func(c *Term) *Term {
			kb := l.branchCont(k, e, t)
			return mkIf(c, l.tr(t.Args[1], e, kb), l.tr(t.Args[2], e, kb))
		})
	case KMatch:
		return l.tr(t.Args[0], e, func(s *Term) *Term {
			kb := l.branchCont(k, e, t)
			out := &Term{Kind: KMatch, Args: []*Term{s}, Type: t.Type}
			live := l.absOf(t.Args[0], e.scope, e.abs)
			for _, c := range t.Cases {
				if !l.armLive(c, live) {
					continue
				}
				pat, ce := l.renamePattern(c.Pattern, e, c)
				out.Cases = append(out.Cases, &Case{Pattern: pat, Body: l.tr(c.Body, ce, kb), Span: c.Span})
			}
			return out
		})
	case KPerform:
		return l.trArgs(t.Args, e, func(args []*Term) *Term { return l.perform(t, args, e, k) })
	case KApp:
		return l.trArgs(t.Args[1:], e, func(args []*Term) *Term { return l.call(t, args, e, k) })
	case KHandle:
		return l.handle(t, e, k)
	case KResume:
		return l.resume(t, e, k)
	case KNewRegion, KBorrow, KAtomic, KLam:
		l.fail(fmt.Errorf("core: an operation handled outside a %s is performed inside it; its continuation cannot leave it", t.Kind))
		return &Term{Kind: KUnit}
	}
	if len(t.Cases) > 0 || len(t.Binds) > 0 {
		l.fail(fmt.Errorf("core: cannot lower effects through %s", t.Kind))
		return &Term{Kind: KUnit}
	}
	return l.trArgs(t.Args, e, func(args []*Term) *Term {
		n := *t
		n.Args = args
		return l.bindAtom(&n, t, e, k)
	})
}

// trArgs evaluates args left to right. A value computed before a later
// argument that can yield is bound first, so evaluation order is kept.
func (l *effLower) trArgs(args []*Term, e *tenv, done func([]*Term) *Term) *Term {
	var step func(i int, acc []*Term) *Term
	step = func(i int, acc []*Term) *Term {
		if i == len(args) {
			return done(acc)
		}
		a := args[i]
		if !l.mayYield(a, e) {
			v := l.pure(a, e)
			later := false
			for _, b := range args[i+1:] {
				later = later || l.mayYield(b, e)
			}
			if !later || isAtom(v) {
				return step(i+1, append(slices.Clip(acc), v))
			}
			return l.bindAtom(v, a, e, func(x *Term) *Term { return step(i+1, append(slices.Clip(acc), x)) })
		}
		return l.tr(a, e, func(x *Term) *Term { return step(i+1, append(slices.Clip(acc), x)) })
	}
	return step(0, nil)
}

// pure translates a term that cannot yield.
func (l *effLower) pure(t *Term, e *tenv) *Term {
	if t == nil || l.err != nil {
		return t
	}
	if t.IsType() {
		return t
	}
	switch t.Kind {
	case KVar:
		if a := e.vars[t.Name]; a != nil {
			v := *a
			if t.Type != nil {
				v.Type = t.Type
			}
			return &v
		}
		return t
	case KLit, KUnit:
		return t
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		b := t.Binds[0]
		value := l.pure(t.Args[0], e)
		name := l.local(e, b.Name, t, "let", b.Mult)
		nb := *b
		nb.Name = name
		body := l.pure(t.Args[1], e.with(b.Name, &Term{Kind: KVar, Name: name, Type: b.Type}, l.absOf(t.Args[0], e.scope, e.abs)))
		out := *t
		out.Binds = []*Binding{&nb}
		out.Args = []*Term{value, body}
		return &out
	case KMatch:
		out := *t
		out.Args = []*Term{l.pure(t.Args[0], e)}
		out.Cases = nil
		live := l.absOf(t.Args[0], e.scope, e.abs)
		for _, c := range t.Cases {
			if !l.armLive(c, live) {
				continue
			}
			pat, ce := l.renamePattern(c.Pattern, e, c)
			out.Cases = append(out.Cases, &Case{Pattern: pat, Body: l.pure(c.Body, ce), Span: c.Span})
		}
		return &out
	case KNewRegion, KBorrow:
		if len(t.Binds) == 0 || len(t.Args) != 1 {
			break
		}
		b := t.Binds[0]
		name := l.local(e, b.Name, t, "bind", b.Mult)
		nb := *b
		nb.Name = name
		out := *t
		out.Binds = []*Binding{&nb}
		out.Args = []*Term{l.pure(t.Args[0], e.with(b.Name, &Term{Kind: KVar, Name: name, Type: b.Type}, nil))}
		return &out
	case KLam:
		l.fail(fmt.Errorf("core: lambda survived defunctionalization"))
		return t
	case KPerform:
		return l.perform(t, l.pureArgs(t.Args, e), e, nil)
	case KApp:
		if len(t.Args) == 0 {
			return t
		}
		return l.call(t, l.pureArgs(t.Args[1:], e), e, nil)
	case KHandle:
		return l.handle(t, e, nil)
	case KResume:
		return l.resume(t, e, nil)
	}
	out := *t
	out.Args = l.pureArgs(t.Args, e)
	if len(t.Cases) > 0 {
		out.Cases = make([]*Case, len(t.Cases))
		for i, c := range t.Cases {
			nc := *c
			nc.Body = l.pure(c.Body, e)
			out.Cases[i] = &nc
		}
	}
	return &out
}

func (l *effLower) pureArgs(args []*Term, e *tenv) []*Term {
	out := make([]*Term, len(args))
	for i, a := range args {
		out[i] = l.pure(a, e)
	}
	return out
}

func (l *effLower) renamePattern(p *Pattern, e *tenv, c *Case) (*Pattern, *tenv) {
	if p == nil {
		return nil, e
	}
	np := *p
	if p.Kind == PatVar {
		name := l.local(e, p.Name, c, "pat:"+p.Name, ir.Unrestricted)
		np.Name = name
		e = e.with(p.Name, varTerm(name), nil)
	}
	if len(p.Args) > 0 {
		np.Args = make([]*Pattern, len(p.Args))
		for i, a := range p.Args {
			np.Args[i], e = l.renamePattern(a, e, c)
		}
	}
	return &np, e
}

// branchCont is the continuation the branches of t share: the rest is a
// join function each branch calls.
func (l *effLower) branchCont(k kfn, e *tenv, at *Term) kfn {
	if k == nil {
		return nil
	}
	j := l.materialize(k, e, at, l.multishotIn(l.opsIn(at, e), e.ev))
	return func(v *Term) *Term { return l.joinCall(j, v, e) }
}

// joinCall runs the rest of the region from v. In a handle region the
// rest can end in a yield to the handler, which enters the prompt.
func (l *effLower) joinCall(j *joinFn, v *Term, e *tenv) *Term {
	args := make([]*Term, 0, len(j.fields)+2)
	for _, f := range j.fields {
		args = append(args, varTerm(f))
	}
	call := mkApp(j.name, append(args, v, varTerm(e.yc))...)
	if !l.inline(e) {
		return call
	}
	r := l.newName("r")
	e.locals[r] = true
	return mkLet(r, call, mkIf(tagIsZero(e.yc), varTerm(r), l.promptCall(e.reg, intLit(0), e)))
}

// materialize makes the rest of the region from a bind point (k) a join
// function and continuation constructor, once per bind point.
func (l *effLower) materialize(k kfn, e *tenv, at *Term, multishot bool) *joinFn {
	key := e.reg.key + "|" + fmt.Sprint(l.id(at, "bind"))
	if j := l.joins[key]; j != nil {
		return j
	}
	l.names++
	j := &joinFn{name: fmt.Sprintf("j%%%d", l.names), ctor: fmt.Sprintf("K%%%d", l.names), yc: e.yc}
	l.joins[key] = j
	x := l.local(e, "x", at, "x", ir.Unrestricted)
	saved := l.segment
	l.segment = e.reg.key
	body := k(varTerm(x))
	l.segment = saved
	free := map[string]bool{}
	freeLocals(body, e.locals, map[string]int{}, free)
	delete(free, x)
	delete(free, e.yc)
	for f := range free {
		j.fields = append(j.fields, f)
	}
	sort.Strings(j.fields)
	if multishot {
		for _, f := range j.fields {
			if e.mults[f] == ir.Linear {
				l.fail(fmt.Errorf("core: the continuation of a multishot handler's operation captures the linear value %s; it could be used twice", strings.SplitN(f, "%", 2)[0]))
			}
		}
	}
	l.emitFn(j.name, append(append(slices.Clone(j.fields), x), e.yc), body, true)
	pat := &Pattern{Kind: PatCtor, Name: j.ctor}
	args := make([]*Term, 0, len(j.fields)+2)
	for _, f := range j.fields {
		pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: f})
		args = append(args, varTerm(f))
	}
	args = append(args, varTerm("v%"), varTerm(ycParam))
	l.addCont(j.ctor, len(j.fields), &Case{Pattern: pat, Body: mkApp(j.name, args...)})
	return j
}

// contValue is the continuation value for k at a bind point.
func (l *effLower) contValue(k kfn, e *tenv, at *Term, multishot bool) *Term {
	if k == nil {
		l.ensureIdentity()
		return varTerm(contIdentity)
	}
	j := l.materialize(k, e, at, multishot)
	if len(j.fields) == 0 {
		return varTerm(j.ctor)
	}
	args := make([]*Term, len(j.fields))
	for i, f := range j.fields {
		args[i] = varTerm(f)
	}
	return mkApp(j.ctor, args...)
}

// freeLocals collects the names of locals free in t.
func freeLocals(t *Term, locals map[string]bool, bound map[string]int, out map[string]bool) {
	if t == nil || t.IsType() {
		return
	}
	switch t.Kind {
	case KVar:
		if locals[t.Name] && bound[t.Name] == 0 {
			out[t.Name] = true
		}
		return
	case KLet, KNewRegion, KBorrow:
		args := t.Args
		if t.Kind == KLet && len(args) > 0 {
			freeLocals(args[0], locals, bound, out)
			args = args[1:]
		}
		for _, b := range t.Binds {
			bound[b.Name]++
		}
		for _, a := range args {
			freeLocals(a, locals, bound, out)
		}
		for _, b := range t.Binds {
			bound[b.Name]--
		}
		return
	case KMatch:
		freeLocals(t.Args[0], locals, bound, out)
		for _, c := range t.Cases {
			names := patternNames(c.Pattern)
			for n := range names {
				bound[n]++
			}
			freeLocals(c.Body, locals, bound, out)
			for n := range names {
				bound[n]--
			}
		}
		return
	}
	for _, a := range t.Args {
		freeLocals(a, locals, bound, out)
	}
	for _, c := range t.Cases {
		freeLocals(c.Body, locals, bound, out)
	}
}

func (l *effLower) emitFn(name string, params []string, body *Term, effectful bool) {
	bs := make([]*Binding, len(params))
	for i, p := range params {
		bs[i] = &Binding{Name: p, Mult: ir.Unrestricted, Type: con("Int")}
	}
	d := Decl{Kind: "fn", Name: name, Params: bs, Result: con("Int"), Body: body}
	if effectful {
		d.Effect = Row{Labels: []string{evidenceLabel}}
	}
	l.generated = append(l.generated, d)
}

func (l *effLower) addCont(ctor string, fields int, arm *Case) {
	ty := con(contData)
	for i := fields - 1; i >= 0; i-- {
		ty = &Term{Kind: KPi, Binds: []*Binding{{Name: fmt.Sprintf("f%d", i), Mult: ir.Unrestricted, Type: con("Int")}}, Args: []*Term{ty}}
	}
	l.contCtors = append(l.contCtors, &Ctor{Name: ctor, Type: ty})
	l.contCases = append(l.contCases, arm)
}

// ensureIdentity adds the identity continuation and composition.
func (l *effLower) ensureIdentity() {
	for _, c := range l.contCtors {
		if c.Name == contIdentity {
			return
		}
	}
	l.addCont(contIdentity, 0, &Case{Pattern: &Pattern{Kind: PatCtor, Name: contIdentity}, Body: varTerm("v%")})
	// Kcomp%(k1, k2) v = k2 (k1 v), passing a yield of k1 on with k2
	// composed after its continuation.
	first := mkApp(contApply, varTerm("k1%"), varTerm("v%"), varTerm(ycParam))
	then := mkApp(contApply, varTerm("k2%"), varTerm("r%"), varTerm(ycParam))
	compose := cellSet(ycParam, ycCont, mkApp(contCompose, cellGet(ycParam, ycCont), varTerm("k2%")), intLit(0))
	l.addCont(contCompose, 2, &Case{
		Pattern: &Pattern{Kind: PatCtor, Name: contCompose, Args: []*Pattern{{Kind: PatVar, Name: "k1%"}, {Kind: PatVar, Name: "k2%"}}},
		Body:    mkLet("r%", first, mkIf(tagIsZero(ycParam), then, compose)),
	})
}

// yieldTo stores a yield of op in the cell, then continues with tail.
func (l *effLower) yieldTo(op *opInfo, args []*Term, kk *Term, e *tenv, tail *Term) *Term {
	body := tail
	for i := len(args) - 1; i >= 0; i-- {
		body = cellSet(e.yc, ycArgs+i, args[i], body)
	}
	body = cellSet(e.yc, ycCont, kk, body)
	return cellSet(e.yc, ycTag, intLit(int64(op.tag)), body)
}

// afterYield is the code that leaves after a yield is in the cell: in a
// handle region the prompt, elsewhere the return to the caller.
func (l *effLower) afterYield(e *tenv) *Term {
	if l.inline(e) {
		return l.promptCall(e.reg, intLit(0), e)
	}
	return intLit(0)
}

func (l *effLower) promptCall(r *region, v *Term, e *tenv) *Term {
	args := []*Term{v}
	if r.cell != "" {
		args = append(args, varTerm(r.cell))
	}
	for _, c := range r.outerCells {
		args = append(args, varTerm(c))
	}
	return mkApp(r.pf.name, append(args, varTerm(e.yc))...)
}

// bindYield continues with k after c, which can yield: while the cell
// holds a yield, the rest of the region is composed onto its continuation.
func (l *effLower) bindYield(c, at *Term, e *tenv, k kfn, multishot bool) *Term {
	if k == nil && !l.inline(e) {
		return c // a tail call passes the yield on as it is
	}
	r := l.local(e, "r", at, "r", ir.Unrestricted)
	var normal *Term
	switch {
	case k == nil:
		normal = varTerm(r)
	case l.segment == e.reg.key:
		normal = l.joinCall(l.materialize(k, e, at, multishot), varTerm(r), e)
	default:
		normal = k(varTerm(r))
	}
	yielded := l.afterYield(e)
	if k != nil {
		kk := l.contValue(k, e, at, multishot)
		l.ensureIdentity()
		yielded = cellSet(e.yc, ycCont, mkApp(contCompose, cellGet(e.yc, ycCont), kk), yielded)
	}
	return mkLet(r, c, mkIf(tagIsZero(e.yc), normal, yielded))
}

func (l *effLower) unhandled(op string, e *tenv) {
	eff, _ := splitLabel(op)
	l.fail(&UnhandledError{Function: e.root, Op: OperationName(op), Effect: eff})
}

// perform translates a perform whose arguments are the atoms args.
func (l *effLower) perform(t *Term, args []*Term, e *tenv, k kfn) *Term {
	op := l.userOp(t)
	if op == nil {
		n := *t
		n.Args = args
		return l.bindAtom(&n, t, e, k)
	}
	if len(args) != op.arity {
		l.fail(fmt.Errorf("core: %s is performed with %d arguments; it takes %d", op.name, len(args), op.arity))
		return &Term{Kind: KUnit}
	}
	hn := e.ev[op.name]
	if hn == "" {
		if l.native(op.name) {
			// The default handler at the entry: the target performs it.
			n := *t
			n.Args = args
			return l.bindAtom(&n, t, e, k)
		}
		l.unhandled(op.name, e)
		return &Term{Kind: KUnit}
	}
	h := l.handlers[hn]
	if h.inPlace[op.name] {
		if termSize(h.clauses[op.name].Body) <= inlineClauseSize {
			return l.inlineClause(h, op.name, args, t, e, k)
		}
		call := mkApp(l.inPlaceClause(h, op.name), args...)
		if c := e.cells[hn]; c != "" {
			call.Args = append(call.Args, varTerm(c))
		}
		call.Type = t.Type
		return l.bindAtom(call, t, e, k)
	}
	multishot := IsMultishot(h.decl)
	if r := e.reg; l.inline(e) && r.h.clauses[op.name] != nil {
		// The handler is this region's: run its clause now, with the rest
		// of the handled computation inlined at each resume when small.
		if code, ok := l.inlineGeneral(h, op, args, t, e, k); ok {
			return code
		}
		kk := intLit(0)
		if containsResume(h.clauses[op.name].Body) {
			kk = l.contValue(k, e, t, multishot)
		}
		call := mkApp(r.pf.clauseFns[op.name], append(slices.Clone(args), kk)...)
		if r.cell != "" {
			call.Args = append(call.Args, varTerm(r.cell))
		}
		for _, c := range r.outerCells {
			call.Args = append(call.Args, varTerm(c))
		}
		if r.pf.clauseYields(op.name) {
			call.Args = append(call.Args, varTerm(e.yc))
		}
		return call
	}
	return l.yieldTo(op, args, l.contValue(k, e, t, multishot), e, l.afterYield(e))
}

// call translates an application whose arguments are the atoms args.
func (l *effLower) call(t *Term, args []*Term, e *tenv, k kfn) *Term {
	head := t.Args[0]
	if head.Kind != KVar || l.fns[head.Name] == nil {
		n := *t
		n.Args = append([]*Term{l.pure(head, e)}, args...)
		return l.bindAtom(&n, t, e, k)
	}
	argSets := make([]closureSet, len(t.Args)-1)
	for i, a := range t.Args[1:] {
		argSets[i] = l.absOf(a, e.scope, e.abs)
	}
	sets := l.paramSets(head.Name, argSets)
	ops := l.callOps(head.Name, sets)
	for _, op := range ops.sorted() {
		if e.ev[op] == "" && !l.native(op) {
			l.unhandled(op, e)
			return &Term{Kind: KUnit}
		}
	}
	s := l.specFor(head.Name, e.ev, sets, e.root)
	callArgs := append([]*Term{varTerm(s.name)}, args...)
	for _, h := range s.cells {
		callArgs = append(callArgs, varTerm(e.cells[h]))
	}
	if s.monadic {
		callArgs = append(callArgs, varTerm(e.yc))
	}
	c := &Term{Kind: KApp, Args: callArgs, Type: t.Type}
	if len(callArgs) == 1 {
		// A parameterless function needing no evidence: its name is its call.
		c = &Term{Kind: KVar, Name: s.name, Type: t.Type}
	}
	if !s.monadic {
		return l.bindAtom(c, t, e, k)
	}
	return l.bindYield(c, t, e, k, l.multishotIn(ops, e.ev))
}

// handle translates `handle h p… with body`.
func (l *effLower) handle(t *Term, e *tenv, k kfn) *Term {
	h, hargs, err := l.handlerOf(t)
	if err != nil {
		l.fail(err)
		return &Term{Kind: KUnit}
	}
	if l.id(t, "handle") > 0 && !l.counted(t) {
		l.handles++
	}
	return l.trArgs(hargs, e, func(params []*Term) *Term {
		var wrap []func(*Term) *Term
		cell := ""
		if len(params) > 0 {
			cell = l.local(e, "ev", t, "cell", ir.Unrestricted)
			n := len(params)
			wrap = append(wrap, func(b *Term) *Term {
				for i := n - 1; i >= 0; i-- {
					b = cellSet(cell, i, params[i], b)
				}
				return mkLet(cell, mkApp("array_new", intLit(int64(n)), intLit(0)), b)
			})
		}
		inner := *e
		inner.ev = evidence{}
		for op, hn := range e.ev {
			inner.ev[op] = hn
		}
		for _, op := range h.ops {
			inner.ev[op] = h.decl.Name
		}
		inner.cells = map[string]string{}
		for hn, c := range e.cells {
			inner.cells[hn] = c
		}
		if cell != "" {
			inner.cells[h.decl.Name] = cell
		}
		body := t.Args[0]
		bodyOps := l.opsIn(body, &inner)
		finish := func(code *Term) *Term {
			for i := len(wrap) - 1; i >= 0; i-- {
				code = wrap[i](code)
			}
			return code
		}
		if !l.yields(bodyOps, inner.ev) {
			return l.bindAtom(finish(l.pure(body, &inner)), t, e, k)
		}
		pf := l.promptFor(h, e, bodyOps)
		if l.err != nil {
			return &Term{Kind: KUnit}
		}
		ownYC := ""
		if inner.yc == "" {
			ownYC = l.local(e, "yc", t, "yc", ir.Unrestricted)
			inner.yc = ownYC
		}
		reg := &region{key: fmt.Sprintf("%s|h%d", e.fnKey, l.id(t, "handle")), handle: t, h: h, pf: pf, cell: cell}
		for _, hn := range pf.cells {
			reg.outerCells = append(reg.outerCells, e.cells[hn])
		}
		inner.reg = reg
		code := l.tr(body, &inner, nil)
		if ownYC != "" {
			// The region's own yield cell, when anything in it can yield.
			used := map[string]bool{}
			freeLocals(code, e.locals, map[string]int{}, used)
			if used[ownYC] {
				code = mkLet(ownYC, mkApp("array_new", intLit(int64(ycArgs+l.maxArity)), intLit(0)), code)
			}
		}
		code = finish(code)
		if pf.monadic {
			return l.bindYield(code, t, e, k, l.multishotIn(l.opsIn(t, e), e.ev))
		}
		return l.bindAtom(code, t, e, k)
	})
}

func (l *effLower) counted(t *Term) bool {
	key := struct {
		p    any
		role string
	}{t, "counted"}
	if _, ok := l.ids[key]; ok {
		return true
	}
	l.ids[key] = len(l.ids) + 1
	return false
}

// promptFor is the prompt of handler h under the evidence of e for a
// handled computation performing bodyOps, created on first use.
func (l *effLower) promptFor(h *handlerInfo, e *tenv, bodyOps opSet) *promptFn {
	var prop []string
	for _, op := range bodyOps.sorted() {
		if h.clauses[op] == nil && e.ev[op] != "" && l.general(e.ev[op], op) {
			prop = append(prop, op)
		}
	}
	clauseOps := l.handlerClauseOps(h)
	for _, op := range clauseOps.sorted() {
		if e.ev[op] == "" && !l.native(op) {
			l.unhandled(op, e)
			return nil
		}
	}
	need := opSet{}
	for op := range clauseOps {
		need[op] = true
	}
	for _, op := range prop {
		need[op] = true
	}
	ev := e.ev.restrict(need)
	key := h.decl.Name + "|" + ev.key() + "|" + strings.Join(prop, ",")
	if pf := l.prompts[key]; pf != nil {
		return pf
	}
	l.names++
	n := l.names
	pf := &promptFn{
		key: key, name: fmt.Sprintf("prompt%%%s%%%d", h.decl.Name, n), h: h, ev: ev,
		cells: l.cellHandlers(ev), prop: prop, clauseFns: map[string]string{},
		frame: fmt.Sprintf("Kp%%%d", n),
	}
	pf.monadic = len(prop) > 0 || l.yields(clauseOps, ev)
	for _, op := range h.ops {
		if !h.inPlace[op] {
			pf.clauseFns[op] = fmt.Sprintf("clause%%%s%%%s%%%d", h.decl.Name, OperationName(op), n)
		}
	}
	l.prompts[key] = pf
	l.work = append(l.work, func() { l.genPrompt(pf) })
	return pf
}

// clauseYields reports whether pf's clause for op uses the yield cell: it
// resumes (through cont%apply), or yields to an outer handler.
func (pf *promptFn) clauseYields(op string) bool {
	return pf.monadic || containsResume(pf.h.clauses[op].Body)
}

// clauseRest are the parameters of pf's clause for op after its
// arguments and continuation.
func (l *effLower) clauseRest(pf *promptFn, op string) []string {
	rest := l.promptParams(pf)
	if !pf.clauseYields(op) {
		rest = rest[:len(rest)-1]
	}
	return rest
}

// promptParams are the parameters after the first argument(s) of a
// prompt or general clause: the handler's cell, the outer cells, the
// yield cell.
func (l *effLower) promptParams(pf *promptFn) []string {
	var ps []string
	if len(pf.h.decl.Params) > 0 {
		ps = append(ps, "cell%")
	}
	for _, hn := range pf.cells {
		ps = append(ps, "ev%"+hn)
	}
	return append(ps, ycParam)
}

func paramVars(ps []string) []*Term {
	out := make([]*Term, len(ps))
	for i, p := range ps {
		out[i] = varTerm(p)
	}
	return out
}

// genPrompt emits the prompt of pf, its general clauses and its frame:
//
//	prompt(r, …) = r                     no yield
//	             = clause(args, k, …)    a yield of the handler's operation
//	             = 0, with the frame     a yield to an outer handler
//	               composed onto the yield's continuation
func (l *effLower) genPrompt(pf *promptFn) {
	h := pf.h
	rest := l.promptParams(pf)
	var general []string
	for _, op := range h.ops {
		if !h.inPlace[op] {
			general = append(general, op)
		}
	}
	var dispatch *Term
	if len(pf.prop) > 0 {
		// Pass the yield on: the frame re-installs this handler with its
		// current parameters when the continuation runs.
		frameArgs := []*Term{}
		var snaps []string
		if len(h.decl.Params) > 0 {
			frameArgs = append(frameArgs, varTerm("cell%"))
			for i := range h.decl.Params {
				s := fmt.Sprintf("s%%%d", i)
				snaps = append(snaps, s)
				frameArgs = append(frameArgs, varTerm(s))
			}
		}
		for _, hn := range pf.cells {
			frameArgs = append(frameArgs, varTerm("ev%"+hn))
		}
		frameArgs = append(frameArgs, cellGet(ycParam, ycCont))
		dispatch = cellSet(ycParam, ycCont, mkApp(pf.frame, frameArgs...), intLit(0))
		for i := len(snaps) - 1; i >= 0; i-- {
			dispatch = mkLet(snaps[i], cellGet("cell%", i), dispatch)
		}
		l.genFrame(pf, rest)
	}
	for i := len(general) - 1; i >= 0; i-- {
		op := l.ops[general[i]]
		args := make([]*Term, 0, op.arity+len(rest)+1)
		for a := range op.arity {
			args = append(args, cellGet(ycParam, ycArgs+a))
		}
		args = append(args, cellGet(ycParam, ycCont))
		args = append(args, paramVars(l.clauseRest(pf, op.name))...)
		run := cellSet(ycParam, ycTag, intLit(0), mkApp(pf.clauseFns[op.name], args...))
		if dispatch == nil {
			dispatch = run
			continue
		}
		test := &Term{Kind: KPrim, Name: "≡", Args: []*Term{varTerm("tag%"), intLit(int64(op.tag))}, Type: boolType()}
		dispatch = mkIf(test, run, dispatch)
	}
	if dispatch == nil {
		l.fail(fmt.Errorf("core: handler %s has a prompt but no clause reached by yielding", h.decl.Name))
		return
	}
	body := mkLet("tag%", cellGet(ycParam, ycTag), mkIf(
		&Term{Kind: KPrim, Name: "≡", Args: []*Term{varTerm("tag%"), intLit(0)}, Type: boolType()},
		varTerm("r%"), dispatch))
	l.emitFn(pf.name, append([]string{"r%"}, rest...), body, true)
	for _, op := range general {
		l.genClause(pf, op, l.clauseRest(pf, op))
	}
}

// genFrame adds the prompt frame constructor: running it restores the
// handler's parameters and runs the continuation under the prompt again.
func (l *effLower) genFrame(pf *promptFn, rest []string) {
	pat := &Pattern{Kind: PatCtor, Name: pf.frame}
	fields := 0
	var restore []func(*Term) *Term
	if len(pf.h.decl.Params) > 0 {
		pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: "cell%"})
		fields++
		for i := range pf.h.decl.Params {
			s := fmt.Sprintf("s%%%d", i)
			pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: s})
			fields++
			restore = append(restore, func(b *Term) *Term { return cellSet("cell%", i, varTerm(s), b) })
		}
	}
	for _, hn := range pf.cells {
		pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: "ev%" + hn})
		fields++
	}
	pat.Args = append(pat.Args, &Pattern{Kind: PatVar, Name: "pk%"})
	fields++
	resumed := mkApp(contApply, varTerm("pk%"), varTerm("v%"), varTerm(ycParam))
	body := mkApp(pf.name, append([]*Term{resumed}, paramVars(rest)...)...)
	for i := len(restore) - 1; i >= 0; i-- {
		body = restore[i](body)
	}
	l.addCont(pf.frame, fields, &Case{Pattern: pat, Body: body})
}

// genClause emits the general clause of pf for op:
// clause(args…, k, cell, outer cells…, yc), run outside the handler.
func (l *effLower) genClause(pf *promptFn, op string, rest []string) {
	h := pf.h
	c := h.clauses[op]
	e := &tenv{
		fnKey: pf.clauseFns[op], root: pf.name, scope: "h:" + h.decl.Name + ":", vars: map[string]*Term{}, abs: absEnv{}, ev: pf.ev,
		cells: map[string]string{}, locals: map[string]bool{}, mults: map[string]ir.Mult{},
	}
	e.reg = &region{key: e.fnKey + "|fn"}
	if pf.clauseYields(op) {
		e.yc = ycParam
	}
	for _, hn := range pf.cells {
		e.cells[hn] = "ev%" + hn
	}
	ce := &clauseEnv{general: true, h: h, pf: pf, k: "k%"}
	var params []string
	for i, p := range c.Patterns {
		name := fmt.Sprintf("a%%%d", i)
		params = append(params, name)
		if p.Kind == PatVar {
			e.vars[p.Name] = varTerm(name)
		}
	}
	params = append(append(params, "k%"), rest...)
	for _, p := range params {
		e.locals[p] = true
	}
	if len(h.decl.Params) > 0 {
		ce.cell = "cell%"
	}
	loads := l.paramLoads(e, h, c)
	ce.snaps = loads
	e.clause = ce
	body := l.loadParams(l.tr(c.Body, e, nil), ce.cell, loads, e.locals)
	l.emitFn(pf.clauseFns[op], params, body, true)
}

func patternBindsAny(ps []*Pattern, name string) bool {
	for _, p := range ps {
		if patternBinds(p, name) {
			return true
		}
	}
	return false
}

// inlineClauseSize is the largest in-place clause (in CORE nodes) whose
// body replaces its perform rather than being called.
const inlineClauseSize = 48

func termSize(t *Term) int {
	n := 0
	walkTerms(t, func(*Term) { n++ })
	return n
}

// inlineClause runs handler h's in-place clause for op at its perform t:
// the clause body with the arguments bound and each tail resume k e as e.
func (l *effLower) inlineClause(h *handlerInfo, op string, args []*Term, t *Term, e *tenv, k kfn) *Term {
	c := h.clauses[op]
	site := fmt.Sprintf("@%d", l.id(t, "inline"))
	ie := &tenv{
		fnKey: e.fnKey, root: e.root, scope: "h:" + h.decl.Name + ":", vars: map[string]*Term{}, abs: absEnv{},
		ev: evidence{}, cells: map[string]string{}, reg: &region{key: e.fnKey + "|inline" + site},
		locals: e.locals, mults: e.mults, salt: e.salt + site,
	}
	var binds []func(*Term) *Term
	for i, p := range c.Patterns {
		a := args[i]
		if !isAtom(a) {
			name := l.local(ie, "a", c, fmt.Sprintf("arg%d", i), ir.Unrestricted)
			v := a
			binds = append(binds, func(b *Term) *Term { return mkLet(name, v, b) })
			a = varTerm(name)
		}
		if p.Kind == PatVar {
			ie.vars[p.Name] = a
		}
	}
	ce := &clauseEnv{h: h, cell: e.cells[h.decl.Name]}
	loads := l.paramLoads(ie, h, c)
	ie.clause = ce
	body := l.loadParams(l.tr(c.Body, ie, nil), ce.cell, loads, ie.locals)
	for i := len(binds) - 1; i >= 0; i-- {
		body = binds[i](body)
	}
	return l.bindAtom(body, t, e, k)
}

// inlineRestSize bounds the code a general clause inlined at its perform
// may copy: the rest of the handled computation, once per resume.
const inlineRestSize = 96

// inlineGeneral runs the general clause of h for op at perform t, which
// its region's handle handles in the same function: each resume is the
// rest of the region (k) from the resumed value, so no continuation, yield
// cell or prompt is needed. It declines a clause that performs handled
// operations, and a rest too large to copy once per resume.
func (l *effLower) inlineGeneral(h *handlerInfo, op *opInfo, args []*Term, t *Term, e *tenv, k kfn) (*Term, bool) {
	r := e.reg
	c := h.clauses[op.name]
	if len(l.clauseOps(h, c)) > 0 || r.pf.monadic || termSize(c.Body) > inlineClauseSize {
		return nil, false
	}
	x := l.local(e, "x", t, "x", ir.Unrestricted)
	rest := varTerm(x)
	if k != nil {
		rest = k(varTerm(x))
	}
	if termSize(rest)*max(maxResumes(c.Body), 1) > inlineRestSize {
		return nil, false
	}
	site := fmt.Sprintf("@%d", l.id(t, "inline"))
	ie := &tenv{
		fnKey: e.fnKey, root: e.root, scope: "h:" + h.decl.Name + ":", vars: map[string]*Term{}, abs: absEnv{},
		ev: evidence{}, cells: map[string]string{}, reg: &region{key: e.fnKey + "|inline" + site},
		locals: e.locals, mults: e.mults, salt: e.salt + site,
	}
	var binds []func(*Term) *Term
	for i, p := range c.Patterns {
		a := args[i]
		if !isAtom(a) {
			name := l.local(ie, "a", c, fmt.Sprintf("arg%d", i), ir.Unrestricted)
			v := a
			binds = append(binds, func(b *Term) *Term { return mkLet(name, v, b) })
			a = varTerm(name)
		}
		if p.Kind == PatVar {
			ie.vars[p.Name] = a
		}
	}
	loads := l.paramLoads(ie, h, c)
	ie.clause = &clauseEnv{h: h, cell: r.cell, snaps: loads, rest: rest, x: x}
	body := l.loadParams(l.tr(c.Body, ie, nil), r.cell, loads, ie.locals)
	for i := len(binds) - 1; i >= 0; i-- {
		body = binds[i](body)
	}
	return body, true
}

// paramLoads binds h's parameters (those clause c does not shadow) to the
// variables its cell is read into at clause entry.
func (l *effLower) paramLoads(e *tenv, h *handlerInfo, c *Clause) []string {
	loads := make([]string, len(h.decl.Params))
	for i, p := range h.decl.Params {
		loads[i] = l.local(e, p.Name, c, fmt.Sprintf("param%d", i), ir.Unrestricted)
		if !patternBindsAny(c.Patterns, p.Name) {
			e.vars[p.Name] = &Term{Kind: KVar, Name: loads[i], Type: p.Type}
		}
	}
	return loads
}

// loadParams reads into loads the cell words body uses.
func (l *effLower) loadParams(body *Term, cell string, loads []string, locals map[string]bool) *Term {
	if len(loads) == 0 {
		return body
	}
	used := map[string]bool{}
	freeLocals(body, locals, map[string]int{}, used)
	for i := len(loads) - 1; i >= 0; i-- {
		if used[loads[i]] {
			body = mkLet(loads[i], cellGet(cell, i), body)
		}
	}
	return body
}

// inPlaceClause names the function of handler h's in-place clause for op,
// creating it on first use: clause(args…, cell) runs the clause body with
// each tail `resume k e` as e.
func (l *effLower) inPlaceClause(h *handlerInfo, op string) string {
	key := h.decl.Name + "|" + op
	if name := l.clauseFns[key]; name != "" {
		return name
	}
	name := fmt.Sprintf("clause%%%s%%%s%%%d", h.decl.Name, OperationName(op), l.ops[op].tag)
	l.clauseFns[key] = name
	l.work = append(l.work, func() {
		c := h.clauses[op]
		e := &tenv{
			fnKey: name, root: name, scope: "h:" + h.decl.Name + ":", vars: map[string]*Term{}, abs: absEnv{}, ev: evidence{},
			cells: map[string]string{}, locals: map[string]bool{}, mults: map[string]ir.Mult{},
		}
		e.reg = &region{key: name + "|fn"}
		var params []string
		for i, p := range c.Patterns {
			n := fmt.Sprintf("a%%%d", i)
			params = append(params, n)
			if p.Kind == PatVar {
				e.vars[p.Name] = varTerm(n)
			}
		}
		ce := &clauseEnv{h: h}
		if len(h.decl.Params) > 0 {
			params = append(params, "cell%")
			ce.cell = "cell%"
		}
		for _, p := range params {
			e.locals[p] = true
		}
		loads := l.paramLoads(e, h, c)
		e.clause = ce
		body := l.loadParams(l.tr(c.Body, e, nil), ce.cell, loads, e.locals)
		l.emitFn(name, params, body, len(h.decl.Params) > 0)
	})
	return name
}

// resume translates `resume k v` (Args[1:]: new handler parameters).
func (l *effLower) resume(t *Term, e *tenv, k kfn) *Term {
	ce := e.clause
	if ce == nil || len(t.Args) == 0 {
		l.fail(fmt.Errorf("core: resume outside a handler clause"))
		return &Term{Kind: KUnit}
	}
	return l.trArgs(t.Args, e, func(vals []*Term) *Term {
		v, ps := vals[0], vals[1:]
		if ce.rest != nil {
			// The rest of the handled computation, re-entered at v.
			body := mkLet(ce.x, v, cloneTerm(ce.rest))
			for i := len(ce.snaps) - 1; i >= 0; i-- {
				p := varTerm(ce.snaps[i])
				if len(ps) > 0 {
					p = ps[i]
				}
				body = cellSet(ce.cell, i, p, body)
			}
			return l.bindAtom(body, t, e, k)
		}
		if !ce.general {
			// In place: the clause's value is the perform's.
			if len(ps) == 0 {
				return l.bindAtom(v, t, e, k)
			}
			r := l.local(e, "r", t, "r", ir.Unrestricted)
			body := varTerm(r)
			for i := len(ps) - 1; i >= 0; i-- {
				body = cellSet(ce.cell, i, ps[i], body)
			}
			return l.bindAtom(mkLet(r, v, body), t, e, k)
		}
		args := []*Term{mkApp(contApply, varTerm(ce.k), v, varTerm(e.yc))}
		if ce.cell != "" {
			args = append(args, varTerm(ce.cell))
		}
		for _, hn := range ce.pf.cells {
			args = append(args, varTerm(e.cells[hn]))
		}
		args = append(args, varTerm(e.yc))
		code := mkApp(ce.pf.name, args...)
		// Re-install the handler with the given parameters, or with those
		// the clause was entered with.
		for i := len(ce.snaps) - 1; i >= 0; i-- {
			p := varTerm(ce.snaps[i])
			if len(ps) > 0 {
				p = ps[i]
			}
			code = cellSet(ce.cell, i, p, code)
		}
		if ce.pf.monadic {
			return l.bindYield(code, t, e, k, l.multishotIn(opSet(sliceSet(ce.pf.prop)), ce.pf.ev) || IsMultishot(ce.h.decl))
		}
		return l.bindAtom(code, t, e, k)
	})
}

func sliceSet(s []string) map[string]bool {
	out := map[string]bool{}
	for _, x := range s {
		out[x] = true
	}
	return out
}

// translateSpec generates the body of specialization s.
func (l *effLower) translateSpec(s *spec) *Decl {
	d := *s.fn
	e := &tenv{
		fnKey: s.name, root: s.root, scope: "v:" + s.fn.Name + ":", vars: map[string]*Term{}, abs: absEnv{},
		ev: s.ev, cells: map[string]string{}, locals: map[string]bool{}, mults: map[string]ir.Mult{},
	}
	e.reg = &region{key: s.name + "|fn"}
	params := slices.Clone(d.Params)
	for i, p := range d.Params {
		if s.sets[i] != "" {
			e.abs[p.Name] = parseSet(s.sets[i])
		}
		e.locals[p.Name] = true
		if p.Mult == ir.Linear {
			e.mults[p.Name] = p.Mult
		}
	}
	for _, hn := range s.cells {
		name := "ev%" + hn
		e.cells[hn] = name
		e.locals[name] = true
		params = append(params, &Binding{Name: name, Mult: ir.Unrestricted, Type: ArrayOf(con("Int"))})
	}
	if s.monadic {
		e.yc = ycParam
		e.locals[ycParam] = true
		params = append(params, &Binding{Name: ycParam, Mult: ir.Unrestricted, Type: ArrayOf(con("Int"))})
	}
	d.Name = s.name
	d.Params = params
	d.Body = l.tr(s.fn.Body, e, nil)
	if len(s.cells) > 0 || s.monadic {
		d.Effect = rowUnion(d.Effect, Row{Labels: []string{evidenceLabel}})
	}
	return &d
}
