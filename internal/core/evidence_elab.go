package core

import (
	"maps"
	"slices"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Elaboration of handlers (specification.md §2.3 HANDLE).
//
// A handler clause `op name x₁ … xₙ => e` binds the operation's arguments
// at the types of the operation's signature (`name : A₁ -> … -> Aₙ -> B`)
// and the continuation k, which is linear unless the handler is declared
// multishot. `resume k v` passes v : B back to the performing computation;
// `resume k v with p₁, …, pₘ` re-installs a parameterised handler
// (`handler h (s : S) …`, used as `handle h e₀ with …`) with new parameter
// values. The handler's answer type is the type of the clauses that do not
// end in resume; resume has that type.

// clauseScope is the handler clause whose body is being elaborated.
type clauseScope struct {
	handler string
	params  []*Binding // the handler's parameters, re-installed by resume … with
	result  *Term      // the operation's result type: what resume passes back
	answer  *Term      // placeholder for the handler's answer type
}

// IsMultishot reports whether handler d may resume a continuation more
// than once.
func IsMultishot(d *Decl) bool {
	for _, m := range d.Modifiers {
		if strings.EqualFold(m, "multishot") {
			return true
		}
	}
	return false
}

// answerPlaceholder stands for handler h's answer type until its clauses
// fix it.
func answerPlaceholder(h string) *Term { return &Term{Kind: KVar, Name: "answer%" + h} }

func isAnswerPlaceholder(t *Term) bool {
	t = unwrapComputation(t)
	return t != nil && t.Kind == KVar && strings.HasPrefix(t.Name, "answer%")
}

// elabHandlerClauses elaborates the operation clauses of handler d; k
// binds the handler's parameters. A handler declared `: E T…` handles the
// operations of the instance E T…; otherwise each clause names an
// operation of the one unparameterised effect declaring it. The instance
// is recorded in d.Fields (the effect's parameters and their arguments).
func (e *elaborator) elabHandlerClauses(d *Decl, sd *syntax.Decl, k *kenv) error {
	kMult := ir.Linear
	if IsMultishot(d) {
		kMult = ir.Unrestricted
	}
	answer := answerPlaceholder(d.Name)
	eff, inst, err := e.handlerInstance(sd)
	if err != nil {
		return err
	}
	for _, b := range inst {
		d.Fields = append(d.Fields, &Field{Name: b.Name, Type: b.Type, Span: sd.Span})
	}
	for ci := range sd.Clauses {
		c := &sd.Clauses[ci]
		var op *Op
		var label string
		if eff != "" {
			for _, o := range e.effects[eff] {
				if o.Name == c.Name {
					op = o
				}
			}
			if op == nil {
				return typeError(c.Span, "handler %s: effect %s has no operation %s", d.Name, eff, c.Name)
			}
			label = instanceLabel(eff, inst) + "." + op.Name
		} else {
			opEff, o, err := e.resolveOperation(c.Name, Row{}, c.Span)
			if err != nil {
				return err
			}
			if len(e.effectParams[opEff]) > 0 {
				return typeError(c.Span, "handler %s: %s is an operation of the parameterised effect %s; declare the instance handled (`handler %s : %s …`)", d.Name, c.Name, opEff, d.Name, opEff)
			}
			op, label = o, opEff+"."+o.Name
		}
		clause := &Clause{Name: label, Span: c.Span}
		ty := instantiateEffect(op.Type, inst)
		for {
			b, rest, ok := piHead(ty)
			if !ok || !b.Implicit {
				break
			}
			ty = rest
		}
		ck := k.bind("k", con("Continuation"), kMult)
		for i := range c.Patterns {
			p := e.elabPattern(&c.Patterns[i])
			b, rest, ok := piHead(ty)
			if !ok {
				return typeError(c.Span, "handler %s: operation %s takes %d arguments, the clause binds %d", d.Name, op.Name, i, len(c.Patterns))
			}
			switch p.Kind {
			case PatVar:
				ck = ck.bind(p.Name, b.Type, ir.Unrestricted)
				ty = substTerm(rest, b.Name, &Term{Kind: KVar, Name: p.Name, Type: b.Type})
			case PatWildcard:
				ty = rest
			default:
				return typeError(c.Patterns[i].Span, "handler %s: a clause binds the arguments of %s with variables or _", d.Name, op.Name)
			}
			clause.Patterns = append(clause.Patterns, p)
		}
		if b, _, ok := piHead(ty); ok && !b.Implicit {
			return typeError(c.Span, "handler %s: operation %s takes more arguments than the clause binds (%d)", d.Name, op.Name, len(c.Patterns))
		}
		if c.Body != nil {
			saved := e.clause
			e.clause = &clauseScope{handler: d.Name, params: d.Params, result: unwrapComputation(ty), answer: answer}
			body, err := e.checkExpr(ck, c.Body, nil)
			e.clause = saved
			if err != nil {
				return err
			}
			if kMult == ir.Linear && maxResumes(body) > 1 {
				return typeError(c.Span, "handler %s: clause %s resumes its linear continuation more than once; declare the handler multishot", d.Name, c.Name)
			}
			clause.Body = body
			// A handler's effect is what its clauses perform.
			d.Effect = rowUnion(d.Effect, body.Effect)
			// The first clause that does not end in resume fixes the
			// answer type for the clauses after it, so their resumes can
			// be arguments of functions over it (`mix p (resume k true)
			// (resume k false)`). Admission re-checks every clause against it.
			if isAnswerPlaceholder(answer) && body.Type != nil && !isAnswerPlaceholder(body.Type) {
				answer = unwrapComputation(body.Type)
			}
		}
		d.Clauses = append(d.Clauses, clause)
	}
	// The answer type is fixed by a clause that does not end in resume.
	for _, c := range d.Clauses {
		if c.Body != nil && c.Body.Type != nil && !isAnswerPlaceholder(c.Body.Type) {
			d.Result = unwrapComputation(c.Body.Type)
			break
		}
	}
	if d.Result != nil {
		for _, c := range d.Clauses {
			fixAnswerType(c.Body, d.Result)
		}
	}
	return nil
}

// fixAnswerType gives every node typed by the answer placeholder the
// handler's answer type.
func fixAnswerType(t *Term, answer *Term) {
	if t == nil {
		return
	}
	if isAnswerPlaceholder(t.Type) {
		t.Type = answer
	}
	for _, a := range t.Args {
		fixAnswerType(a, answer)
	}
	for _, c := range t.Cases {
		fixAnswerType(c.Body, answer)
	}
}

// maxResumes is the largest number of resumes one evaluation of t can
// perform; a resume under a lambda can run any number of times.
func maxResumes(t *Term) int {
	if t == nil {
		return 0
	}
	switch t.Kind {
	case KLam:
		if containsResume(t) {
			return 2
		}
		return 0
	case KIf:
		if len(t.Args) == 3 {
			return maxResumes(t.Args[0]) + max(maxResumes(t.Args[1]), maxResumes(t.Args[2]))
		}
	case KMatch:
		branch := 0
		for _, c := range t.Cases {
			branch = max(branch, maxResumes(c.Body))
		}
		n := branch
		for _, a := range t.Args {
			n += maxResumes(a)
		}
		return n
	}
	n := 0
	if t.Kind == KResume {
		n = 1
	}
	for _, a := range t.Args {
		n += maxResumes(a)
	}
	for _, c := range t.Cases {
		n += maxResumes(c.Body)
	}
	return n
}

func containsResume(t *Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == KResume {
		return true
	}
	for _, a := range t.Args {
		if containsResume(a) {
			return true
		}
	}
	for _, c := range t.Cases {
		if containsResume(c.Body) {
			return true
		}
	}
	return false
}

// elabResume elaborates `resume k v` and `resume k v with p₁, …, pₘ`
// inside a handler clause. Args[0] is v, Args[1:] the new parameters.
func (e *elaborator) elabResume(k *kenv, x *syntax.Expr) (*Term, error) {
	if e.clause == nil {
		return nil, typeError(x.Span, "resume outside a handler clause")
	}
	if b, ok := k.lookup(x.Name); !ok || b.Type == nil || b.Type.Kind != KCon || b.Type.Name != "Continuation" {
		return nil, typeError(x.Span, "resume %s: %s is not the clause's continuation", x.Name, x.Name)
	}
	out := e.node(KResume, x.Span)
	out.Name = x.Name
	v, err := e.checkExpr(k, x.Value, e.clause.result)
	if err != nil {
		return nil, err
	}
	out.Args = []*Term{v}
	out.Effect = v.Effect
	if len(x.Args) > 0 && len(x.Args) != len(e.clause.params) {
		return nil, typeError(x.Span, "resume … with gives %d parameter values; handler %s has %d parameters", len(x.Args), e.clause.handler, len(e.clause.params))
	}
	for i, a := range x.Args {
		p, err := e.checkExpr(k, a, e.clause.params[i].Type)
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, p)
		out.Effect = rowUnion(out.Effect, p.Effect)
	}
	out.Grade = gradeOne()
	out.Type = e.clause.answer
	return out, nil
}

// Operation labels. A performed operation, a handler clause and an effect
// row name an operation by its label: the effect (with its instance
// arguments when parameterised) and the operation, `State.get` or
// `Reader<Int>.ask`. Rows are sets of labels, so two effects may declare
// operations of the same name and two instances of one effect are
// distinct.

// splitLabel splits a label at its last '.' outside instance brackets:
// the effect and the operation. A bare name has no effect.
func splitLabel(label string) (string, string) {
	depth := 0
	for i := len(label) - 1; i >= 0; i-- {
		switch label[i] {
		case '>':
			depth++
		case '<':
			depth--
		case '.':
			if depth == 0 {
				return label[:i], label[i+1:]
			}
		}
	}
	return "", label
}

// OperationName is the operation a label names (`Reader<Int>.ask` → ask).
func OperationName(label string) string {
	_, op := splitLabel(effectLabelName(label))
	return op
}

// OperationEffect is the effect a label names, without its instance
// arguments (`Reader<Int>.ask` → Reader); "" for a bare name.
func OperationEffect(label string) string {
	eff, _ := splitLabel(effectLabelName(label))
	return effectBase(eff)
}

func effectBase(eff string) string {
	if i := strings.IndexByte(eff, '<'); i >= 0 {
		return eff[:i]
	}
	return eff
}

// instanceLabel is the label of effect eff at instance inst.
func instanceLabel(eff string, inst []*Binding) string {
	if len(inst) == 0 {
		return eff
	}
	parts := make([]string, len(inst))
	for i, b := range inst {
		parts[i] = unwrapComputation(b.Type).String()
	}
	return eff + "<" + strings.Join(parts, ",") + ">"
}

// instantiateEffect substitutes an effect's instance arguments into an
// operation type.
func instantiateEffect(ty *Term, inst []*Binding) *Term {
	for _, b := range inst {
		ty = substTerm(ty, b.Name, b.Type)
	}
	return ty
}

// declareEffect declares an effect by its parameters and the names of its
// operations: its labels, which is all a row needs, so any signature may
// name it before its operation types are elaborated (elabEffectOps).
func (e *elaborator) declareEffect(d *syntax.Decl) error {
	params, _, err := e.declBinders(d, e.env())
	if err != nil {
		return err
	}
	ops := make([]*Op, 0, len(d.Ops))
	for _, op := range d.Ops {
		ops = append(ops, &Op{Name: op.Name, Span: op.Span})
	}
	e.effects[d.Name] = ops
	// An own declaration shadows an imported effect of its name.
	e.native[d.Name] = slices.ContainsFunc(d.Attributes, func(a syntax.Attribute) bool {
		return slices.ContainsFunc(a.Args, func(x syntax.AttrArg) bool { return x.Name == "native" })
	})
	if e.ownEffects == nil {
		e.ownEffects = map[string]bool{}
	}
	e.ownEffects[d.Name] = true
	e.effectParams[d.Name] = params
	e.globals[d.Name] = &Term{Kind: KType, Name: "effect"}
	return nil
}

// elabEffectOps elaborates the operation types of an effect declareEffect
// declared. They may name every type of the module.
func (e *elaborator) elabEffectOps(d *syntax.Decl) error {
	k := e.bindAll(e.env(), e.effectParams[d.Name])
	ops := e.effects[d.Name]
	for i, op := range d.Ops {
		implicits := e.autoImplicits(k, nil, op.Type)
		ok := k
		for _, b := range implicits {
			ok = ok.bind(b.Name, b.Type, ir.Erased)
		}
		ty, err := e.elabType(op.Type, ok, map[string]bool{})
		if err != nil {
			return err
		}
		for i := len(implicits) - 1; i >= 0; i-- {
			ty = &Term{Kind: KPi, Binds: []*Binding{implicits[i]}, Args: []*Term{ty}, Type: &Term{Kind: KType}}
		}
		ops[i].Type = ty
	}
	return nil
}

// registerHandler records a handler and the labels it handles; a handler
// whose effect is declared later gets its labels when it is elaborated.
func (e *elaborator) registerHandler(d *syntax.Decl) {
	e.globals[d.Name] = con("Handler")
	ops := map[string]bool{}
	eff, inst, err := e.handlerInstance(d)
	for _, c := range d.Clauses {
		switch {
		case err != nil:
			ops[c.Name] = true
		case eff != "":
			ops[instanceLabel(eff, inst)+"."+c.Name] = true
		default:
			if opEff, _, err := e.resolveOperation(c.Name, Row{}, c.Span); err == nil {
				ops[opEff+"."+c.Name] = true
			} else {
				ops[c.Name] = true
			}
		}
	}
	e.handlerOps[d.Name] = ops
}

// handlerInstance is the effect instance a handler declares (`: E T…`):
// the effect and its parameters bound to the arguments; "" when the
// handler names no effect.
func (e *elaborator) handlerInstance(sd *syntax.Decl) (string, []*Binding, error) {
	if sd.Path == "" {
		return "", nil, nil
	}
	eff := e.canon(sd.Path)
	if _, ok := e.effects[eff]; !ok {
		return "", nil, typeError(sd.Span, "handler %s: effect %s is not declared", sd.Name, sd.Path)
	}
	params := e.effectParams[eff]
	if len(sd.TypeArgs) != len(params) {
		return "", nil, typeError(sd.Span, "handler %s: effect %s takes %d arguments, given %d", sd.Name, eff, len(params), len(sd.TypeArgs))
	}
	inst := make([]*Binding, len(params))
	for i := range sd.TypeArgs {
		ty, err := e.elabType(&sd.TypeArgs[i], e.env(), map[string]bool{})
		if err != nil {
			return "", nil, err
		}
		inst[i] = &Binding{Name: params[i].Name, Mult: ir.Erased, Type: ty}
	}
	return eff, inst, nil
}

// isOperation reports whether some effect declares an operation name,
// unqualified or as `E.op`.
func (e *elaborator) isOperation(name string) bool {
	effPart, op := splitLabel(name)
	if effPart != "" {
		for _, o := range e.effects[e.canon(effPart)] {
			if o.Name == op {
				return true
			}
		}
		return false
	}
	for _, ops := range e.effects {
		for _, o := range ops {
			if o.Name == name {
				return true
			}
		}
	}
	return false
}

// resolveOperation resolves an operation name: `E.op` is effect E's; a
// bare name is the operation of the one effect declaring it. When several
// effects declare it, the candidates narrow to those the declared row of
// the enclosing function (row; empty outside a function body) admits,
// then to the module's own effects, which shadow imported ones (the
// prelude's Io among them) as its own declarations do. A narrowing that
// would leave none is skipped; more than one candidate left is an error
// naming them.
func (e *elaborator) resolveOperation(name string, row Row, span ir.Span) (string, *Op, error) {
	effPart, opName := splitLabel(effectLabelName(name))
	if effPart != "" {
		eff := e.canon(effPart)
		for _, o := range e.effects[eff] {
			if o.Name == opName {
				return eff, o, nil
			}
		}
		return "", nil, typeError(span, "effect %s has no operation %s", effPart, opName)
	}
	type candidate struct {
		eff string
		op  *Op
	}
	var found []candidate
	for _, eff := range slices.Sorted(maps.Keys(e.effects)) {
		for _, o := range e.effects[eff] {
			if o.Name == opName {
				found = append(found, candidate{eff, o})
			}
		}
	}
	narrow := func(keep func(eff string) bool) {
		if len(found) < 2 {
			return
		}
		var kept []candidate
		for _, c := range found {
			if keep(c.eff) {
				kept = append(kept, c)
			}
		}
		if len(kept) > 0 {
			found = kept
		}
	}
	narrow(func(eff string) bool { return e.rowAdmitsOperation(row, eff, opName) })
	narrow(func(eff string) bool { return e.ownEffects[eff] })
	switch len(found) {
	case 0:
		return "", nil, typeError(span, "effect operation %s is not declared", name)
	case 1:
		return found[0].eff, found[0].op, nil
	}
	names := make([]string, len(found))
	for i, c := range found {
		names[i] = c.eff + "." + opName
	}
	return "", nil, typeError(span, "operation %s is ambiguous: %s; qualify it or declare one effect in the function's row", opName, strings.Join(names, ", "))
}

// rowAdmitsOperation reports whether row admits operation op of effect
// eff: as its label (`E.op`, an instance's `E<T>.op`) or by naming the
// effect.
func (e *elaborator) rowAdmitsOperation(row Row, eff, op string) bool {
	for _, l := range row.Labels {
		le, lop := splitLabel(effectLabelName(l))
		if le == "" {
			le, lop = l, op
		}
		if lop == op && e.canon(effectBase(le)) == eff {
			return true
		}
	}
	return false
}

// elabPerformAt elaborates a perform of operation name with args; want,
// when known, is the expected result type. The instance of a
// parameterised effect is inferred from the arguments and the expected
// type; it is recorded on the term (Binds: the effect's parameters bound
// to the instance) and in its label.
func (e *elaborator) elabPerformAt(k *kenv, name string, args []*syntax.Expr, span ir.Span, want *Term) (*Term, error) {
	eff, op, err := e.resolveOperation(name, e.rowExpect, span)
	if err != nil {
		return nil, err
	}
	params := e.effectParams[eff]
	isParam := map[string]bool{}
	for _, p := range params {
		isParam[p.Name] = true
	}
	inst := map[string]*Term{}
	out := e.node(KPerform, span)
	ty := op.Type
	for {
		b, rest, ok := piHead(ty)
		if !ok || !b.Implicit {
			break
		}
		ty = rest
	}
	session := false
	for i, a := range args {
		b, rest, ok := piHead(ty)
		if i == 0 && a.Kind == syntax.ExprIdent && sessionEndpoint(k, a.Name) && (!ok || !isSessionType(b.Type)) {
			// A session operation acts on the endpoint it is given
			// first; the session checker types the exchange, and the
			// operation's payload follows (a receive has none).
			arg, err := e.inferExpr(k, a)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, arg)
			session = true
			continue
		}
		if !ok {
			return nil, typeError(a.Span, "operation %s takes %d arguments", name, i)
		}
		pt := substInstance(b.Type, inst)
		var arg *Term
		if mentionsAny(pt, isParam, inst) {
			// The argument fixes the instance.
			if arg, err = e.inferExpr(k, a); err != nil {
				return nil, err
			}
			matchInstance(pt, arg.Type, isParam, inst)
		} else if arg, err = e.checkExpr(k, a, pt); err != nil {
			return nil, err
		}
		ty = substTerm(rest, b.Name, arg)
		out.Args = append(out.Args, arg)
		out.Effect = rowUnion(out.Effect, arg.Effect)
	}
	if session {
		ty = resultTypeOf(ty)
	}
	if want != nil {
		matchInstance(substInstance(ty, inst), want, isParam, inst)
	}
	for _, p := range params {
		if inst[p.Name] == nil {
			return nil, typeError(span, "cannot infer the argument %s of effect %s for %s: give the expected type", p.Name, eff, op.Name)
		}
		out.Binds = append(out.Binds, &Binding{Name: p.Name, Mult: ir.Erased, Type: inst[p.Name]})
	}
	out.Name = instanceLabel(eff, out.Binds) + "." + op.Name
	out.Effect = rowUnion(out.Effect, Row{Labels: []string{out.Name}})
	out.Grade = gradeOne()
	out.Type = substInstance(ty, inst)
	return out, nil
}

func substInstance(t *Term, inst map[string]*Term) *Term {
	for name, ty := range inst {
		t = substTerm(t, name, ty)
	}
	return t
}

// mentionsAny reports whether t mentions an effect parameter not yet
// instantiated.
func mentionsAny(t *Term, params map[string]bool, inst map[string]*Term) bool {
	found := false
	walkTerms(t, func(x *Term) {
		if x.Kind == KVar && params[x.Name] && inst[x.Name] == nil {
			found = true
		}
	})
	for _, b := range t.Binds {
		found = found || (b.Type != nil && mentionsAny(b.Type, params, inst))
	}
	return found
}

// matchInstance instantiates the effect parameters in pattern pat from
// the type ty matched against it (first order; refinements are erased).
func matchInstance(pat, ty *Term, params map[string]bool, inst map[string]*Term) {
	pat, ty = unwrapComputation(pat), unwrapComputation(ty)
	for ty != nil && ty.Kind == KRefine && len(ty.Args) > 0 {
		ty = unwrapComputation(ty.Args[0])
	}
	if pat == nil || ty == nil {
		return
	}
	if pat.Kind == KVar && params[pat.Name] {
		if inst[pat.Name] == nil && !isAnswerPlaceholder(ty) {
			inst[pat.Name] = ty
		}
		return
	}
	if pat.Kind != ty.Kind || pat.Name != ty.Name || len(pat.Args) != len(ty.Args) {
		return
	}
	for i := range pat.Args {
		matchInstance(pat.Args[i], ty.Args[i], params, inst)
	}
	for i := range pat.Binds {
		if i < len(ty.Binds) {
			matchInstance(pat.Binds[i].Type, ty.Binds[i].Type, params, inst)
		}
	}
}

// expandRowLabels replaces each effect a row names by its operation
// labels: `E` (unparameterised) and `E<T…>` (an instance) admit their
// operations; `l<E>` (a label over a declared effect, `state<Counter>`)
// admits E's operations and stays; a bare operation name of one effect
// becomes its label.
func (e *elaborator) expandRowLabels(r Row) Row {
	out := Row{Tail: r.Tail, Closed: r.Closed}
	addOps := func(prefix, eff string) {
		for _, op := range e.effects[eff] {
			out.Labels = append(out.Labels, prefix+"."+op.Name)
		}
	}
	for _, l := range r.Labels {
		if eff := e.canon(l); e.effects[eff] != nil {
			addOps(eff, eff)
			continue
		}
		if i := strings.IndexByte(l, '<'); i > 0 && strings.HasSuffix(l, ">") {
			base, arg := e.canon(l[:i]), l[i+1:len(l)-1]
			if e.effects[base] != nil && len(e.effectParams[base]) > 0 {
				addOps(base+l[i:], base)
				continue
			}
			if eff := e.canon(arg); e.effects[eff] != nil && len(e.effectParams[eff]) == 0 {
				addOps(eff, eff)
			}
		}
		if !strings.Contains(l, ".") && e.isOperation(l) {
			if eff, op, err := e.resolveOperation(l, Row{}, ir.Span{}); err == nil && len(e.effectParams[eff]) == 0 {
				out.Labels = append(out.Labels, eff+"."+op.Name)
				continue
			}
		}
		out.Labels = append(out.Labels, l)
	}
	return out.Normalize()
}

// dischargedLabels are the labels of r a handler of the operations ops
// discharges: those operations, and each label `l<E>` over a declared
// effect E whose operations ops all are (`state<Counter>`). resolve names
// E's declaration.
func dischargedLabels(effects *track.Table[[]*Op], resolve func(string) string, r Row, ops map[string]bool) map[string]bool {
	out, cloned := ops, false
	for _, l := range r.Labels {
		i := strings.IndexByte(l, '<')
		if i <= 0 || !strings.HasSuffix(l, ">") || effects.At(resolve(l[:i])) != nil {
			continue
		}
		eff := resolve(l[i+1 : len(l)-1])
		decl := effects.At(eff)
		handled := len(decl) > 0
		for _, op := range decl {
			handled = handled && ops[eff+"."+op.Name]
		}
		if !handled {
			continue
		}
		if !cloned {
			out, cloned = maps.Clone(ops), true
		}
		out[l] = true
	}
	return out
}

// declaredEffect resolves the effect name of a row label: the declared
// effect it is, or the one it is the last path component of.
func declaredEffect(effects *track.Table[[]*Op]) func(string) string {
	return func(name string) string {
		if effects.At(name) != nil {
			return name
		}
		for full := range effects.All() {
			if strings.HasSuffix(full, "::"+name) {
				return full
			}
		}
		return name
	}
}

// handlerHead splits `h` or `h e₁ … eₙ` into the handler name and its
// parameter arguments.
func handlerHead(x *syntax.Expr) (string, []*syntax.Expr) {
	switch {
	case x == nil:
		return "", nil
	case x.Kind == syntax.ExprIdent:
		return x.Name, nil
	case x.Kind == syntax.ExprApp && x.Fn != nil && x.Fn.Kind == syntax.ExprIdent:
		return x.Fn.Name, x.Args
	}
	return "", nil
}

// elabHandle elaborates `handle h e₁ … eₙ with body`. The handler term is
// the handler's name, or its name applied to its parameter values.
func (e *elaborator) elabHandle(k *kenv, x *syntax.Expr) (*Term, error) {
	out := e.node(KHandle, x.Span)
	body, err := e.inferExpr(k, x.Body)
	if err != nil {
		return nil, err
	}
	name, argExprs := handlerHead(x.Value)
	name = e.canon(name) // an imported handler, by alias or opened name
	ops, ok := e.handlerOps[name]
	if !ok {
		span := x.Span
		if x.Value != nil {
			span = x.Value.Span
		}
		return nil, typeError(span, "handle expects a handler name, optionally applied to its parameters")
	}
	h := e.decls[name]
	if h != nil && h.Kind != "handler" {
		return nil, typeError(x.Value.Span, "%s is not a handler", name)
	}
	if h != nil {
		ops = map[string]bool{}
		for _, c := range h.Clauses {
			ops[c.Name] = true
		}
	}
	ref := e.node(KVar, x.Value.Span)
	ref.Name, ref.Type = name, con("Handler")
	handler := ref
	if h != nil && len(argExprs) != len(h.Params) {
		return nil, typeError(x.Value.Span, "handler %s takes %d parameters, given %d", name, len(h.Params), len(argExprs))
	}
	if len(argExprs) > 0 {
		app := e.node(KApp, x.Value.Span)
		app.Args = []*Term{ref}
		app.Type = con("Handler")
		for i, a := range argExprs {
			var arg *Term
			if h != nil {
				arg, err = e.checkExpr(k, a, h.Params[i].Type)
			} else {
				arg, err = e.inferExpr(k, a)
			}
			if err != nil {
				return nil, err
			}
			app.Args = append(app.Args, arg)
			out.Effect = rowUnion(out.Effect, arg.Effect)
		}
		handler = app
	}
	out.Args = []*Term{body, handler}
	out.Type = body.Type
	// The handler discharges the operations it has clauses for, and a
	// label over an effect all of whose operations it handles
	// (`state<Counter>`); its clauses' own effects remain.
	out.Effect = rowUnion(out.Effect, rowSubtract(body.Effect, dischargedLabels(e.kernel.effects, e.canon, body.Effect, ops)))
	if h != nil {
		out.Effect = rowUnion(out.Effect, h.Effect)
		if h.Result != nil && body.Type != nil && !isAnswerPlaceholder(body.Type) {
			got := unwrapComputation(body.Type)
			if !subsumes(k, got, h.Result) && !subsumes(k, h.Result, got) {
				return nil, typeError(x.Span, "handle: the body has type %s but handler %s answers %s", got, name, h.Result)
			}
		}
	}
	return out, nil
}
