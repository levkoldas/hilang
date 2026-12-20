package core

import (
	"fmt"
	"strconv"
	"strings"
)

// Information-flow control for `flow { x : L₁ ⇒ sink : L₂ }` contracts:
// parameter x carries label L₁, and the sink may only receive information
// at or below L₂. A sink is the result (`result`), a component of it
// (`result.2` for a tuple's second component, `result.f` for the field f
// of a constructor's record), or an effect operation (`op` or
// `Effect.op`). Labels are the elements of the security lattice
// (flowLattice): Public ⊑ Secret (implementation.md §3.8).
//
// The analysis is the security type system of Volpano, Smith & Irvine,
// "A Sound Type System for Secure Flow Analysis" (JCS 1996), in its
// inference form over the lattice: the label of a term joins the labels
// of the variables it reads, and a program-counter label pc tracks
// implicit flows — inside a branch on a labelled condition or match
// scrutinee, results and performed operations carry the branch's label.
// Labels are field-sensitive for tuples and constructor applications
// (each component keeps its own label until it is projected or matched).
// Calls are summarized conservatively (the result may depend on every
// argument). The property is termination-insensitive noninterference.
// Linear in the term size.

// secLattice is a finite security lattice: labels 0…n-1, a partial order
// and its joins (least upper bounds), checked to exist when declared.
type secLattice struct {
	names []string
	index map[string]int
	leq   [][]bool
	joins [][]int
	bot   int
}

// newSecLattice declares a lattice by its labels and covering pairs
// (a ⊑ b); the order is their reflexive-transitive closure.
func newSecLattice(names []string, covers [][2]string) *secLattice {
	l := &secLattice{names: names, index: map[string]int{}}
	n := len(names)
	for i, s := range names {
		l.index[s] = i
	}
	l.leq = make([][]bool, n)
	for i := range l.leq {
		l.leq[i] = make([]bool, n)
		l.leq[i][i] = true
	}
	for _, c := range covers {
		l.leq[l.index[c[0]]][l.index[c[1]]] = true
	}
	for m := range n { // Floyd–Warshall closure
		for i := range n {
			for j := range n {
				l.leq[i][j] = l.leq[i][j] || l.leq[i][m] && l.leq[m][j]
			}
		}
	}
	l.joins = make([][]int, n)
	for a := range n {
		l.joins[a] = make([]int, n)
		for b := range n {
			lub := -1
			for u := range n {
				if l.leq[a][u] && l.leq[b][u] && (lub < 0 || l.leq[u][lub]) {
					lub = u
				}
			}
			if lub < 0 {
				panic(fmt.Sprintf("core: security labels %s and %s have no upper bound", names[a], names[b]))
			}
			for u := range n {
				if l.leq[a][u] && l.leq[b][u] && !l.leq[lub][u] {
					panic(fmt.Sprintf("core: security labels %s and %s have no least upper bound", names[a], names[b]))
				}
			}
			l.joins[a][b] = lub
		}
	}
	l.bot = -1
	for i := range n {
		if l.bot < 0 || l.leq[i][l.bot] {
			l.bot = i
		}
	}
	for i := range n {
		if !l.leq[l.bot][i] {
			panic("core: the security lattice has no least label")
		}
	}
	return l
}

func (l *secLattice) join(a, b int) int { return l.joins[a][b] }

func (l *secLattice) flowsTo(a, b int) bool { return l.leq[a][b] }

func (l *secLattice) String() string {
	var parts []string
	for i, a := range l.names {
		for j, b := range l.names {
			if i != j && l.leq[i][j] {
				parts = append(parts, a+" ⊑ "+b)
			}
		}
	}
	return strings.Join(parts, ", ")
}

// flowLattice is the security lattice of flow contracts.
var flowLattice = newSecLattice([]string{"Public", "Secret"}, [][2]string{{"Public", "Secret"}})

// FlowClause is one parsed flow contract.
type FlowClause struct {
	Source, SourceLabel, Sink, SinkLabel string
}

// parseFlowClause reads `x : Secret ⇒ result : Public`.
func parseFlowClause(text string) (FlowClause, error) {
	lhs, rhs, ok := strings.Cut(text, "⇒")
	if !ok {
		lhs, rhs, ok = strings.Cut(text, "=>")
	}
	if !ok {
		return FlowClause{}, fmt.Errorf("flow clause %q needs ⇒", text)
	}
	side := func(s string) (string, string, error) {
		name, label, ok := strings.Cut(s, ":")
		name, label = strings.TrimSpace(name), strings.TrimSpace(label)
		if !ok || name == "" {
			return "", "", fmt.Errorf("flow clause %q: expected name : label", text)
		}
		if _, known := flowLattice.index[label]; !known {
			return "", "", fmt.Errorf("flow clause %q: unknown label %q (the lattice is %s)", text, label, flowLattice)
		}
		return strings.Join(strings.Fields(name), ""), label, nil
	}
	src, sl, err := side(lhs)
	if err != nil {
		return FlowClause{}, err
	}
	sink, kl, err := side(rhs)
	if err != nil {
		return FlowClause{}, err
	}
	return FlowClause{src, sl, sink, kl}, nil
}

func flowClauses(d *Decl) ([]FlowClause, error) {
	var out []FlowClause
	for _, c := range d.Contracts {
		if c.Kind != "flow" {
			continue
		}
		if len(c.Values) != 4 {
			return nil, typeError(c.Span, "malformed flow contract")
		}
		for _, l := range []string{c.Values[1], c.Values[3]} {
			if _, ok := flowLattice.index[l]; !ok {
				return nil, typeError(c.Span, "unknown security label %q (the lattice is %s)", l, flowLattice)
			}
		}
		out = append(out, FlowClause{c.Values[0], c.Values[1], c.Values[2], c.Values[3]})
	}
	return out, nil
}

// flowLabel is a term's label: the join of everything it depends on
// (l), and the labels of its components when it is a tuple or a
// constructor application (parts).
type flowLabel struct {
	l     int
	parts []flowLabel
}

func (f *flowCheck) leaf(l int) flowLabel { return flowLabel{l: l} }

// raise joins l into a label and all its components.
func raise(x flowLabel, l int) flowLabel {
	out := flowLabel{l: flowLattice.join(x.l, l)}
	if len(x.parts) > 0 {
		out.parts = make([]flowLabel, len(x.parts))
		for i, p := range x.parts {
			out.parts[i] = raise(p, l)
		}
	}
	return out
}

// joinLabels is the label of a value that is either a or b.
func joinLabels(a, b flowLabel) flowLabel {
	out := flowLabel{l: flowLattice.join(a.l, b.l)}
	if len(a.parts) > 0 && len(a.parts) == len(b.parts) {
		out.parts = make([]flowLabel, len(a.parts))
		for i := range a.parts {
			out.parts[i] = joinLabels(a.parts[i], b.parts[i])
		}
	}
	return out
}

// checkFlow verifies a declaration's flow contracts.
func checkFlow(k *kenv, d *Decl) error {
	clauses, err := flowClauses(d)
	if err != nil || len(clauses) == 0 || d.Body == nil {
		return err
	}
	params := map[string]bool{}
	for _, b := range d.Params {
		params[b.Name] = true
	}
	f := &flowCheck{decl: d, k: k, sinks: map[string]int{}}
	env := map[string]flowLabel{}
	for _, c := range clauses {
		if !params[c.Source] {
			return typeError(d.Span, "flow source %s is not a parameter of %s", c.Source, d.Name)
		}
		if err := f.checkSink(c.Sink); err != nil {
			return err
		}
		src := flowLattice.index[c.SourceLabel]
		env[c.Source] = f.leaf(flowLattice.join(env[c.Source].l, src))
		bound := flowLattice.index[c.SinkLabel]
		if l, seen := f.sinks[c.Sink]; seen {
			// Two bounds on one sink: both hold, so the meet of them;
			// in a chain that is the lower one.
			if flowLattice.flowsTo(l, bound) {
				bound = l
			} else if !flowLattice.flowsTo(bound, l) {
				return typeError(d.Span, "flow sink %s has incomparable bounds %s and %s", c.Sink, flowLattice.names[l], c.SinkLabel)
			}
		}
		f.sinks[c.Sink] = bound
	}
	for _, b := range d.Params {
		if _, ok := env[b.Name]; !ok {
			env[b.Name] = f.leaf(flowLattice.bot)
		}
	}
	result, err := f.label(d.Body, env, flowLattice.bot)
	if err != nil {
		return err
	}
	for sink, bound := range f.sinks {
		path, ok := strings.CutPrefix(sink, "result")
		if !ok || path != "" && path[0] != '.' {
			continue
		}
		got := result
		for _, step := range strings.Split(strings.TrimPrefix(path, "."), ".") {
			if step == "" {
				continue
			}
			i := f.component(step)
			if i < 0 || i >= len(got.parts) {
				break // the component's own label is not tracked: the whole bounds it
			}
			got = got.parts[i]
		}
		if !flowLattice.flowsTo(got.l, bound) {
			return typeError(d.Span, "flow violation in %s: %s is %s but its sink is %s", d.Name, sink, flowLattice.names[got.l], flowLattice.names[bound])
		}
	}
	return nil
}

// checkSink requires a sink to be the result, a path into it, or a
// declared effect operation.
func (f *flowCheck) checkSink(sink string) error {
	if path, ok := strings.CutPrefix(sink, "result"); ok && (path == "" || path[0] == '.') {
		for _, step := range strings.Split(strings.TrimPrefix(path, "."), ".") {
			if path != "" && f.component(step) < 0 {
				return typeError(f.decl.Span, "flow sink %s: %s is not a component of %s's result", sink, step, f.decl.Name)
			}
		}
		return nil
	}
	if findOperation(f.k.effects, sink) != nil || findOperation(f.k.effects, OperationName(sink)) != nil {
		return nil
	}
	return typeError(f.decl.Span, "flow sink %s is neither the result (or a component of it) nor an effect operation", sink)
}

// component is the index a result path step selects: a tuple position
// (1-based) or a constructor field of the result's data type.
func (f *flowCheck) component(step string) int {
	if n, err := strconv.Atoi(step); err == nil {
		return n - 1
	}
	res := typeBase(unwrapComputation(f.decl.Result))
	if res == nil || res.Kind != KCon || f.k.data.At(res.Name) == nil || len(f.k.data.At(res.Name).ctors) != 1 {
		return -1
	}
	ci := f.k.ctorInfo.At(f.k.data.At(res.Name).ctors[0])
	if ci == nil {
		return -1
	}
	for i, fd := range ci.fields {
		if fd.Name == step {
			return i
		}
	}
	return -1
}

type flowCheck struct {
	decl  *Decl
	k     *kenv
	sinks map[string]int
}

func (f *flowCheck) label(t *Term, env map[string]flowLabel, pc int) (flowLabel, error) {
	if t == nil {
		return f.leaf(pc), nil
	}
	switch t.Kind {
	case KVar:
		if l, ok := env[t.Name]; ok {
			return raise(l, pc), nil
		}
		return f.leaf(pc), nil
	case KLit, KUnit, KType, KCon, KPi, KSigma, KRefine, KProof, KAssume:
		return f.leaf(pc), nil
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		v, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		inner := copyLabels(env)
		inner[t.Binds[0].Name] = v
		return f.label(t.Args[1], inner, pc)
	case KLam:
		inner := copyLabels(env)
		for _, b := range t.Binds {
			inner[b.Name] = f.leaf(flowLattice.bot)
		}
		return f.joinArgs(t.Args, inner, pc)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		c, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		inner := flowLattice.join(pc, c.l)
		a, err := f.label(t.Args[1], env, inner)
		if err != nil {
			return flowLabel{}, err
		}
		b, err := f.label(t.Args[2], env, inner)
		if err != nil {
			return flowLabel{}, err
		}
		return raise(joinLabels(a, b), c.l), nil
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		s, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		// Which arm runs depends on the scrutinee's constructor: the
		// scrutinee as a whole is the branch's label, unless the match
		// cannot tell values apart (a single arm binding a tuple or the
		// only constructor of its family), when only its fields flow.
		inner, tag := pc, pc
		if !f.singleShape(t) {
			inner, tag = flowLattice.join(pc, s.l), s.l
		}
		var out *flowLabel
		for _, cs := range t.Cases {
			scope := copyLabels(env)
			f.bindPattern(cs.Pattern, s, scope)
			l, err := f.label(cs.Body, scope, inner)
			if err != nil {
				return flowLabel{}, err
			}
			if out == nil {
				out = &l
			} else {
				j := joinLabels(*out, l)
				out = &j
			}
		}
		if out == nil {
			return f.leaf(inner), nil
		}
		return raise(*out, tag), nil
	case KProd:
		out := flowLabel{l: pc}
		for _, a := range t.Args {
			l, err := f.label(a, env, pc)
			if err != nil {
				return flowLabel{}, err
			}
			out.parts = append(out.parts, l)
			out.l = flowLattice.join(out.l, l.l)
		}
		return out, nil
	case KProj:
		if len(t.Args) != 1 {
			break
		}
		x, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		if i := int(t.Value) - 1; i >= 0 && i < len(x.parts) {
			return x.parts[i], nil
		}
		return f.leaf(x.l), nil
	case KApp:
		if ci := f.ctor(t); ci != nil && len(t.Args)-1 >= len(ci.fields) {
			out := flowLabel{l: pc}
			for _, a := range t.Args[len(t.Args)-len(ci.fields):] {
				l, err := f.label(a, env, pc)
				if err != nil {
					return flowLabel{}, err
				}
				out.parts = append(out.parts, l)
				out.l = flowLattice.join(out.l, l.l)
			}
			return out, nil
		}
	case KPerform:
		l, err := f.joinArgs(t.Args, env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		for sink, bound := range f.sinks {
			if op := OperationName(t.Name); (sink == t.Name || sink == op || strings.HasSuffix(sink, "."+op)) && !flowLattice.flowsTo(l.l, bound) {
				return flowLabel{}, typeError(t.Span, "flow violation in %s: %s receives %s information but its sink is %s", f.decl.Name, t.Name, flowLattice.names[l.l], flowLattice.names[bound])
			}
		}
		return l, nil
	}
	l, err := f.joinArgs(t.Args, env, pc)
	if err != nil {
		return flowLabel{}, err
	}
	for _, cs := range t.Cases {
		cl, err := f.label(cs.Body, env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		l = f.leaf(flowLattice.join(l.l, cl.l))
	}
	return l, nil
}

// ctor is the constructor an application builds, if any.
func (f *flowCheck) ctor(t *Term) *ctorInfo {
	if len(t.Args) == 0 || t.Args[0].Kind != KVar {
		return nil
	}
	return f.k.ctorInfo.At(t.Args[0].Name)
}

// bindPattern gives a pattern's variables the labels of the parts of the
// scrutinee they bind, or the scrutinee's label.
func (f *flowCheck) bindPattern(p *Pattern, s flowLabel, scope map[string]flowLabel) {
	if p == nil {
		return
	}
	switch p.Kind {
	case PatVar:
		scope[p.Name] = s
		return
	case PatTuple:
		for i, a := range p.Args {
			part := f.leaf(s.l)
			if i < len(s.parts) {
				part = s.parts[i]
			}
			f.bindPattern(a, part, scope)
		}
		return
	case PatCtor:
		fields := p.Args[min(p.Implicit, len(p.Args)):]
		for i, a := range fields {
			part := f.leaf(s.l)
			if len(s.parts) == len(fields) {
				part = s.parts[i]
			}
			f.bindPattern(a, part, scope)
		}
		return
	}
	for n := range patternNames(p) {
		scope[n] = f.leaf(s.l)
	}
}

func (f *flowCheck) joinArgs(args []*Term, env map[string]flowLabel, pc int) (flowLabel, error) {
	out := f.leaf(pc)
	for _, a := range args {
		l, err := f.label(a, env, pc)
		if err != nil {
			return flowLabel{}, err
		}
		out = f.leaf(flowLattice.join(out.l, l.l))
	}
	return out, nil
}

func copyLabels(env map[string]flowLabel) map[string]flowLabel {
	out := make(map[string]flowLabel, len(env)+1)
	for k, v := range env {
		out[k] = v
	}
	return out
}

// singleShape reports whether a match has one arm whose pattern matches
// every value of the scrutinee's type, so taking it reveals nothing.
func (f *flowCheck) singleShape(m *Term) bool {
	return len(m.Cases) == 1 && f.irrefutable(m.Cases[0].Pattern)
}

func (f *flowCheck) irrefutable(p *Pattern) bool {
	if p == nil {
		return true
	}
	switch p.Kind {
	case PatVar, PatWildcard:
		return true
	case PatTuple:
	case PatCtor:
		info := f.k.ctorData(p.Name)
		if info == nil || len(info.ctors) != 1 {
			return false
		}
	default:
		return false
	}
	for _, a := range p.Args {
		if !f.irrefutable(a) {
			return false
		}
	}
	return true
}
