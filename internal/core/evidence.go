package core

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/ir"
)

// LowerEffects compiles effect handlers away (implementation.md §3.5):
// generalized evidence passing (Xie and Leijen, "Generalized Evidence
// Passing for Effect Handlers", ICFP 2021) as a CORE→CORE translation
// over the whole, defunctionalized program, with every handler resolved
// statically.
//
//   - Closures are defunctionalized first (Defunctionalize), so every call
//     is first order; a call of a closure known where it is made runs its
//     body directly (SpecializeKnownClosures), and a closure flow
//     analysis restricts each remaining apply% call to the closures that
//     reach it.
//   - The evidence of a function is the handler of each operation it
//     performs. It is known at every call site, so each function is
//     specialized per evidence (f%eN) and a perform resolves to its
//     handler's clause at compile time: no evidence vector, no lookup.
//   - A clause is tail-resumptive when every path ends in `resume k e` and
//     it performs no handled operation itself. Its perform is a direct call
//     of the clause (clause%h%op), run in place: no continuation exists.
//     A parameterised handler keeps its parameters in one arena cell per
//     activation, which such clauses read and write in place.
//   - Every other clause (non-tail resume, multishot, abort) is reached by
//     yield bubbling: a perform stores the operation, its arguments and
//     the continuation in the yield cell and returns; every caller checks
//     the cell after a call that can yield and, while it is set, composes
//     its own rest of the computation (a defunctionalized continuation
//     K%N of the Cont% data type, run by cont%apply) and returns, until the
//     handler's prompt runs the clause. Continuations are values, so a
//     multishot clause resumes one twice. Only functions whose evidence
//     holds such a clause pay for the check (selective monadic
//     translation); a perform under a handle in the same function calls
//     the clause directly, and an abortive clause leaves the handled
//     computation without building a continuation.
//
// The result has no handle, resume or handled perform left; session
// operations on endpoints, the built-in throw and the unhandled operations
// of native effects remain for the backend. A native effect is declared
// `@[native]` (std::io's Io): its default handler at the entry is the
// target's, which performs the operation directly. entry names the
// program entry, empty for a library: any other operation the entry or a
// function marked ModifierExport performs that no handler handles is an
// *UnhandledError.
func LowerEffects(md ModuleData, entry string) (ModuleData, EffectStats, error) {
	var stats EffectStats
	out, closures, err := Defunctionalize(md)
	if err != nil {
		return md, stats, err
	}
	stats.Closures = closures
	out, stats.KnownClosures = SpecializeKnownClosures(out)
	out = explicitNullaryCalls(out)
	l := newEffLower(out)
	if !l.hasEffects() {
		out.Decls = slices.DeleteFunc(out.Decls, func(d Decl) bool { return d.Kind == "handler" })
		return out, stats, nil
	}
	if err := l.prepare(); err != nil {
		return md, stats, err
	}
	l.flowAnalysis()
	l.classify()
	lowered, err := l.run(entry)
	if err != nil {
		return md, stats, err
	}
	stats.Handlers = l.handles
	stats.Specialized = l.specialized
	stats.Continuations = len(l.contCtors)
	return lowered, stats, nil
}

// explicitNullaryCalls writes each reference to a parameterless function
// as its call, an application without arguments: evaluating the name
// runs the body (performing its effects), so the evidence translation
// specializes and keeps it like any other callee. call turns the
// translated application back into the bare name the backend calls.
func explicitNullaryCalls(md ModuleData) ModuleData {
	var nullary []string
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "fn" && d.Body != nil && len(d.Params) == 0 {
			nullary = append(nullary, d.Name)
		}
	}
	if len(nullary) == 0 {
		return md
	}
	out := md
	out.Decls = slices.Clone(md.Decls)
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Body == nil {
			continue
		}
		for _, name := range nullary {
			d.Body = substTerm(d.Body, name, &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: name}}})
		}
	}
	return out
}

// EffectStats counts what LowerEffects did.
type EffectStats struct {
	Closures      int // closure constructors (Defunctionalize)
	KnownClosures int // functions cloned for a known closure (SpecializeKnownClosures)
	Handlers      int // handle expressions lowered
	Specialized   int // functions specialized to their evidence
	Continuations int // continuation constructors of Cont%
}

// UnhandledError reports an operation the entry performs that no handler
// handles.
type UnhandledError struct {
	Function string
	Op       string
	Effect   string
}

func (e *UnhandledError) Error() string {
	return fmt.Sprintf("entry %s performs %s of effect %s, which no handler handles; native code needs a handler or a built-in effect", e.Function, e.Op, e.Effect)
}

// Generated names; % cannot occur in source names.
const (
	contData      = "Cont%"
	contApply     = "cont%apply"
	contIdentity  = "Kid%"
	contCompose   = "Kcomp%"
	evidenceLabel = "evidence%"
	ycParam       = "yc%"
	// The yield cell: [0] the yielded operation's tag (0: none), [1] the
	// continuation, [2…] the operation's arguments.
	ycTag  = 0
	ycCont = 1
	ycArgs = 2
)

type opInfo struct {
	name   string
	effect string
	arity  int
	tag    int
}

type handlerInfo struct {
	decl    *Decl
	clauses map[string]*Clause
	ops     []string // sorted
	// inPlace: the clause is tail-resumptive and performs no handled
	// operation, so its perform is a direct call.
	inPlace map[string]bool
}

type effLower struct {
	md       ModuleData
	fns      map[string]*Decl // function declarations with a body
	fnOrder  []string
	handlers map[string]*handlerInfo
	effects  map[string]*Decl // effect declarations
	ops      map[string]*opInfo
	ctors    map[string]bool // every data constructor
	closures map[string]bool // Fn% constructors
	maxArity int

	// Analyses.
	flow     map[string]map[string]bool // closure flow: node → Fn% constructors
	spawnSet map[string]bool            // closures spawned
	opsMemo  map[string]opSet           // operations of a call or clause
	opsKeys  []string
	opsJobs  map[string]func() opSet
	opsDirty bool
	termOps  map[termKey]opSet

	// Translation.
	ids         map[any]int
	specs       map[string]*spec
	specList    []*spec // in creation order
	queue       []*spec
	work        []func() // prompts and clauses to generate
	joins       map[string]*joinFn
	prompts     map[string]*promptFn
	clauseFns   map[string]string
	generated   []Decl
	contCtors   []*Ctor
	contCases   []*Case
	segment     string // region whose continuation is being materialized
	names       int
	handles     int
	specialized int
	err         error
}

type opSet map[string]bool

func (s opSet) sorted() []string {
	out := make([]string, 0, len(s))
	for k := range s {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func newEffLower(md ModuleData) *effLower {
	l := &effLower{
		md: md, fns: map[string]*Decl{}, handlers: map[string]*handlerInfo{},
		ops: map[string]*opInfo{}, ctors: map[string]bool{}, closures: map[string]bool{},
		spawnSet: map[string]bool{}, opsMemo: map[string]opSet{}, opsJobs: map[string]func() opSet{},
		termOps: map[termKey]opSet{}, ids: map[any]int{},
		specs: map[string]*spec{}, joins: map[string]*joinFn{}, prompts: map[string]*promptFn{},
		clauseFns: map[string]string{}, effects: map[string]*Decl{},
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch {
		case d.Kind == "effect":
			l.effects[d.Name] = d
		case d.Kind == "handler":
			l.handlers[d.Name] = &handlerInfo{decl: d, clauses: map[string]*Clause{}, inPlace: map[string]bool{}}
		case d.Kind == "data":
			for _, c := range d.Ctors {
				l.ctors[c.Name] = true
				if d.Name == fnDataName {
					l.closures[c.Name] = true
				}
			}
		case d.Body != nil:
			l.fns[d.Name] = d
			l.fnOrder = append(l.fnOrder, d.Name)
		}
	}
	return l
}

// opArity is the number of explicit arguments of an operation type.
func opArity(ty *Term) int {
	n := 0
	for {
		b, rest, ok := piHead(ty)
		if !ok {
			return n
		}
		if !b.Implicit {
			n++
		}
		ty = rest
	}
}

// labelOp is the operation a label names (`E.op`, `E<T>.op`) of a
// declared effect, nil for another label.
func (l *effLower) labelOp(label string) *opInfo {
	if op := l.ops[label]; op != nil {
		return op
	}
	eff, name := splitLabel(label)
	d := l.effects[effectBase(eff)]
	if d == nil {
		return nil
	}
	for _, o := range d.Ops {
		if o.Name == name {
			op := &opInfo{name: label, effect: eff, arity: opArity(o.Type)}
			l.ops[label] = op
			return op
		}
	}
	return nil
}

// native reports whether label is an operation of an effect declared
// `@[native]`, which the target performs when no handler handles it.
func (l *effLower) native(label string) bool {
	eff, _ := splitLabel(label)
	d := l.effects[effectBase(eff)]
	return d != nil && d.HasAttr("native")
}

// hasEffects reports whether anything is left to lower.
func (l *effLower) hasEffects() bool {
	found := false
	for _, name := range l.fnOrder {
		walkTerms(l.fns[name].Body, func(t *Term) {
			if t.Kind == KHandle || t.Kind == KResume || (t.Kind == KPerform && l.userOp(t) != nil) {
				found = true
			}
		})
	}
	return found
}

func walkTerms(t *Term, f func(*Term)) {
	if t == nil {
		return
	}
	f(t)
	for _, a := range t.Args {
		walkTerms(a, f)
	}
	for _, c := range t.Cases {
		walkTerms(c.Body, f)
	}
}

// userOp is the handled operation t performs, or nil for a native one (a
// session operation on an endpoint, the built-in throw, an operation no
// effect or handler declares).
func (l *effLower) userOp(t *Term) *opInfo {
	if t.Kind != KPerform {
		return nil
	}
	if len(t.Args) > 0 && isSessionType(t.Args[0].Type) {
		return nil
	}
	if op := l.labelOp(t.Name); op != nil {
		return op
	}
	for _, h := range l.handlers {
		for _, c := range h.decl.Clauses {
			if c.Name == t.Name {
				return l.clauseOp(c)
			}
		}
	}
	return nil
}

// clauseOp is the operation a clause handles; an operation no effect
// declares takes the clause's arguments.
func (l *effLower) clauseOp(c *Clause) *opInfo {
	if op := l.labelOp(c.Name); op != nil {
		return op
	}
	op := &opInfo{name: c.Name, arity: len(c.Patterns)}
	l.ops[c.Name] = op
	return op
}

// prepare gives every function and clause body unique nodes (a shared
// node would stand for two continuations) and records the handlers'
// clauses.
func (l *effLower) prepare() error {
	for _, name := range l.fnOrder {
		d := *l.fns[name]
		d.Body = cloneTerm(d.Body)
		l.fns[name] = &d
	}
	names := make([]string, 0, len(l.handlers))
	for name := range l.handlers {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		h := l.handlers[name]
		d := *h.decl
		d.Clauses = make([]*Clause, len(h.decl.Clauses))
		for i, c := range h.decl.Clauses {
			nc := *c
			nc.Body = cloneTerm(c.Body)
			d.Clauses[i] = &nc
			if nc.Body == nil {
				return fmt.Errorf("core: handler %s: clause %s has no body", name, c.Name)
			}
			for _, p := range nc.Patterns {
				if p == nil || (p.Kind != PatVar && p.Kind != PatWildcard) {
					return fmt.Errorf("core: handler %s: clause %s binds its arguments with other than variables", name, c.Name)
				}
			}
			op := l.clauseOp(&nc)
			if op.arity != len(nc.Patterns) {
				return fmt.Errorf("core: handler %s: clause %s binds %d arguments; %s takes %d", name, c.Name, len(nc.Patterns), op.name, op.arity)
			}
			h.clauses[op.name] = &nc
			h.ops = append(h.ops, op.name)
		}
		sort.Strings(h.ops)
		h.decl = &d
	}
	ops := make([]string, 0, len(l.ops))
	for name, op := range l.ops {
		ops = append(ops, name)
		l.maxArity = max(l.maxArity, op.arity)
	}
	sort.Strings(ops)
	for i, name := range ops {
		l.ops[name].tag = i + 1
	}
	return nil
}

// handlerOf splits a handle's handler term into the handler and its
// parameter arguments.
func (l *effLower) handlerOf(t *Term) (*handlerInfo, []*Term, error) {
	if len(t.Args) != 2 || t.Args[1] == nil {
		return nil, nil, fmt.Errorf("core: malformed handle")
	}
	ref, args := t.Args[1], []*Term(nil)
	if ref.Kind == KApp && len(ref.Args) > 0 {
		ref, args = ref.Args[0], ref.Args[1:]
	}
	if ref.Kind != KVar || l.handlers[ref.Name] == nil {
		return nil, nil, fmt.Errorf("core: unknown handler %q", ref.String())
	}
	h := l.handlers[ref.Name]
	if len(args) != len(h.decl.Params) {
		return nil, nil, fmt.Errorf("core: handler %s takes %d parameters, given %d", ref.Name, len(h.decl.Params), len(args))
	}
	return h, args, nil
}

func (l *effLower) handlerName(t *Term) string {
	ref := t.Args[1]
	if ref.Kind == KApp {
		ref = ref.Args[0]
	}
	return ref.Name
}

// ---------------------------------------------------------------------
// Closure flow analysis (0-CFA over the defunctionalized program): the set
// of Fn% constructors each value may hold. Nodes are function parameters
// and results, local variables (by function and name), constructor
// fields, operation results and handler variables; values in arrays,
// channels and other builtins flow through one heap node.

type flowState struct {
	l       *effLower
	sets    map[string]map[string]bool
	changed bool
}

func (f *flowState) add(node string, s map[string]bool) {
	if len(s) == 0 {
		return
	}
	dst := f.sets[node]
	if dst == nil {
		dst = map[string]bool{}
		f.sets[node] = dst
	}
	for k := range s {
		if !dst[k] {
			dst[k] = true
			f.changed = true
		}
	}
}

func union(sets ...map[string]bool) map[string]bool {
	out := map[string]bool{}
	for _, s := range sets {
		for k := range s {
			out[k] = true
		}
	}
	return out
}

func (l *effLower) flowAnalysis() {
	f := &flowState{l: l, sets: map[string]map[string]bool{}}
	for f.changed = true; f.changed; {
		f.changed = false
		for _, name := range l.fnOrder {
			d := l.fns[name]
			scope := "v:" + name + ":"
			for i, p := range d.Params {
				if slices.Contains(d.Modifiers, ModifierAddressTaken) {
					// An indirect call may pass any escaped closure.
					f.add("p:"+name+":"+strconv.Itoa(i), f.sets["heap"])
				}
				f.add(scope+p.Name, f.sets["p:"+name+":"+strconv.Itoa(i)])
			}
			f.add("r:"+name, f.val(d.Body, scope))
		}
		for _, h := range l.sortedHandlers() {
			scope := "h:" + h.decl.Name + ":"
			for _, c := range h.decl.Clauses {
				f.add("hans:"+h.decl.Name, f.val(c.Body, scope))
			}
		}
	}
	l.flow = f.sets
	for c := range f.sets["spawn"] {
		if l.closures[c] {
			l.spawnSet[c] = true
		}
	}
}

func (l *effLower) sortedHandlers() []*handlerInfo {
	names := make([]string, 0, len(l.handlers))
	for n := range l.handlers {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]*handlerInfo, len(names))
	for i, n := range names {
		out[i] = l.handlers[n]
	}
	return out
}

func (f *flowState) val(t *Term, scope string) map[string]bool {
	l := f.l
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KVar:
		switch {
		case l.closures[t.Name]:
			return map[string]bool{t.Name: true}
		case l.ctors[t.Name]:
			return nil
		case l.fns[t.Name] != nil:
			return f.sets["r:"+t.Name]
		}
		return f.sets[scope+t.Name]
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			f.add(scope+t.Binds[0].Name, f.val(t.Args[0], scope))
			return f.val(t.Args[1], scope)
		}
	case KMatch:
		s := f.val(t.Args[0], scope)
		var out map[string]bool
		for _, c := range t.Cases {
			f.bindPattern(c.Pattern, s, scope)
			out = union(out, f.val(c.Body, scope))
		}
		return out
	case KIf:
		if len(t.Args) == 3 {
			f.val(t.Args[0], scope)
			return union(f.val(t.Args[1], scope), f.val(t.Args[2], scope))
		}
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar {
			break
		}
		head := t.Args[0].Name
		args := t.Args[1:]
		switch {
		case l.fns[head] != nil:
			for i, a := range args {
				f.add("p:"+head+":"+strconv.Itoa(i), f.val(a, scope))
			}
			return f.sets["r:"+head]
		case l.ctors[head]:
			for i, a := range args {
				f.add("c:"+head+":"+strconv.Itoa(i), f.val(a, scope))
			}
			if l.closures[head] {
				return map[string]bool{head: true}
			}
			return nil
		case head == "spawn" && len(args) == 2:
			fn, arg := f.val(args[0], scope), f.val(args[1], scope)
			f.add("spawn", fn)
			f.add("p:"+applyPrefix+"1:0", fn)
			f.add("p:"+applyPrefix+"1:1", arg)
			return nil
		}
		for _, a := range args {
			f.add("heap", f.val(a, scope))
		}
		return f.sets["heap"]
	case KPerform:
		if op := l.userOp(t); op != nil {
			for _, h := range l.sortedHandlers() {
				c := h.clauses[op.name]
				if c == nil {
					continue
				}
				for i, a := range t.Args {
					if i < len(c.Patterns) && c.Patterns[i].Kind == PatVar {
						f.add("h:"+h.decl.Name+":"+c.Patterns[i].Name, f.val(a, scope))
					}
				}
			}
			return f.sets["op:"+op.name]
		}
		for _, a := range t.Args {
			f.add("heap", f.val(a, scope))
		}
		return f.sets["heap"]
	case KHandle:
		if h, args, err := l.handlerOf(t); err == nil {
			for i, a := range args {
				f.add("h:"+h.decl.Name+":"+h.decl.Params[i].Name, f.val(a, scope))
			}
			return union(f.val(t.Args[0], scope), f.sets["hans:"+h.decl.Name])
		}
	case KResume:
		// Only inside clause bodies, whose scope is h:<handler>:.
		h := strings.TrimSuffix(strings.TrimPrefix(scope, "h:"), ":")
		if info := l.handlers[h]; info != nil && len(t.Args) > 0 {
			for _, c := range info.decl.Clauses {
				if containsTerm(c.Body, t) {
					f.add("op:"+c.Name, f.val(t.Args[0], scope))
				}
			}
			for i, a := range t.Args[1:] {
				if i < len(info.decl.Params) {
					f.add(scope+info.decl.Params[i].Name, f.val(a, scope))
				}
			}
			return f.sets["hans:"+h]
		}
	case KProd:
		for _, a := range t.Args {
			f.add("tuple", f.val(a, scope))
		}
		return nil
	case KProj:
		f.val(t.Args[0], scope)
		return f.sets["tuple"]
	}
	var out map[string]bool
	for _, a := range t.Args {
		out = union(out, f.val(a, scope))
	}
	for _, c := range t.Cases {
		out = union(out, f.val(c.Body, scope))
	}
	return out
}

func containsTerm(root, target *Term) bool {
	found := false
	walkTerms(root, func(t *Term) {
		if t == target {
			found = true
		}
	})
	return found
}

func (f *flowState) bindPattern(p *Pattern, s map[string]bool, scope string) {
	if p == nil {
		return
	}
	switch p.Kind {
	case PatVar:
		f.add(scope+p.Name, s)
	case PatCtor:
		for i, a := range p.Args {
			f.bindPattern(a, f.sets["c:"+p.Name+":"+strconv.Itoa(i)], scope)
		}
	default:
		for _, a := range p.Args {
			f.bindPattern(a, f.sets["tuple"], scope)
		}
	}
}

// ---------------------------------------------------------------------
// Operation analysis: the handled operations a call may perform that it
// does not handle itself. It is polyvariant in closures: a call's key is
// the callee with the closures each of its parameters may hold there, so
// `map f xs` performs what the f of that call performs, and a match on a
// closure considers only the closures that reach it. The operations of all
// keys reached are a least fixpoint.

// closureSet is the set of Fn% constructors a value may hold; nil: not
// tracked locally (the global flow set applies).
type closureSet map[string]bool

// absEnv maps source variables to their closure sets.
type absEnv map[string]closureSet

func (a absEnv) with(name string, s closureSet) absEnv {
	out := make(absEnv, len(a)+1)
	for k, v := range a {
		out[k] = v
	}
	out[name] = s
	return out
}

type termKey struct {
	t  *Term
	fn string
}

func setKey(s map[string]bool) string {
	out := make([]string, 0, len(s))
	for k := range s {
		out = append(out, k)
	}
	sort.Strings(out)
	return strings.Join(out, ",")
}

func parseSet(s string) closureSet {
	if s == "" {
		return nil
	}
	out := closureSet{}
	for _, c := range strings.Split(s, ",") {
		out[c] = true
	}
	return out
}

// absOf is the closure set of t's value in the flow scope with locals a.
func (l *effLower) absOf(t *Term, scope string, a absEnv) closureSet {
	var s closureSet
	switch t.Kind {
	case KVar:
		if v := a[t.Name]; v != nil {
			s = v
		} else if l.closures[t.Name] {
			s = closureSet{t.Name: true}
		} else {
			s = l.flow[scope+t.Name]
		}
	case KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == KVar && l.closures[t.Args[0].Name] {
			s = closureSet{t.Args[0].Name: true}
		}
	case KCast, KTick:
		if len(t.Args) > 0 {
			s = l.absOf(t.Args[0], scope, a)
		}
	}
	if len(s) == 0 {
		return nil
	}
	return s
}

// armLive reports whether match case c can run when the scrutinee holds
// one of s.
func (l *effLower) armLive(c *Case, s closureSet) bool {
	if s == nil || c.Pattern == nil || c.Pattern.Kind != PatCtor || !l.closures[c.Pattern.Name] {
		return true
	}
	return s[c.Pattern.Name]
}

// paramSets are the closure sets of fn's parameters at a call whose
// arguments hold args (nil: the global flow sets).
func (l *effLower) paramSets(fn string, args []closureSet) []string {
	d := l.fns[fn]
	out := make([]string, len(d.Params))
	for i := range d.Params {
		global := l.flow["p:"+fn+":"+strconv.Itoa(i)]
		if len(global) == 0 {
			continue
		}
		s := map[string]bool(global)
		if i < len(args) && args[i] != nil {
			meet := map[string]bool{}
			for c := range args[i] {
				if global[c] {
					meet[c] = true
				}
			}
			if len(meet) > 0 {
				s = meet
			}
		}
		out[i] = setKey(s)
	}
	return out
}

func callKey(fn string, sets []string) string { return fn + "(" + strings.Join(sets, "|") + ")" }

func sameOps(a, b opSet) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if !b[k] {
			return false
		}
	}
	return true
}

// opsJob returns the current approximation of key's operations, adding
// key to the fixpoint on first use.
func (l *effLower) opsJob(key string, job func() opSet) opSet {
	if s, ok := l.opsMemo[key]; ok {
		return s
	}
	l.opsMemo[key] = opSet{}
	l.opsKeys = append(l.opsKeys, key)
	l.opsJobs[key] = job
	l.opsDirty = true
	return l.opsMemo[key]
}

func (l *effLower) opsCallJob(fn string, sets []string) opSet {
	return l.opsJob(callKey(fn, sets), func() opSet {
		d := l.fns[fn]
		a := absEnv{}
		for i, p := range d.Params {
			if sets[i] != "" {
				a[p.Name] = parseSet(sets[i])
			}
		}
		acc := opSet{}
		l.absWalk(d.Body, "v:"+fn+":", a, acc)
		return acc
	})
}

func (l *effLower) opsClauseJob(h *handlerInfo, c *Clause) opSet {
	return l.opsJob("clause:"+h.decl.Name+":"+c.Name, func() opSet {
		acc := opSet{}
		l.absWalk(c.Body, "h:"+h.decl.Name+":", absEnv{}, acc)
		return acc
	})
}

// settle iterates the fixpoint until no key changes.
func (l *effLower) settle() {
	for l.opsDirty {
		l.opsDirty = false
		for i := 0; i < len(l.opsKeys); i++ {
			key := l.opsKeys[i]
			if s := l.opsJobs[key](); !sameOps(s, l.opsMemo[key]) {
				l.opsMemo[key] = s
				l.opsDirty = true
			}
		}
	}
}

// callOps are the operations of calling fn with parameter sets sets.
func (l *effLower) callOps(fn string, sets []string) opSet {
	l.opsCallJob(fn, sets)
	l.settle()
	return l.opsMemo[callKey(fn, sets)]
}

// clauseOps are the operations clause c of h performs.
func (l *effLower) clauseOps(h *handlerInfo, c *Clause) opSet {
	l.opsClauseJob(h, c)
	l.settle()
	return l.opsMemo["clause:"+h.decl.Name+":"+c.Name]
}

func (l *effLower) handlerClauseOps(h *handlerInfo) opSet {
	s := opSet{}
	for _, c := range h.decl.Clauses {
		for k := range l.clauseOps(h, c) {
			s[k] = true
		}
	}
	return s
}

// absWalk adds to acc the operations evaluating t may perform.
func (l *effLower) absWalk(t *Term, scope string, a absEnv, acc opSet) {
	if t == nil || t.IsType() {
		return
	}
	switch t.Kind {
	case KPerform:
		if op := l.userOp(t); op != nil {
			acc[op.name] = true
		}
	case KHandle:
		h, args, err := l.handlerOf(t)
		if err != nil {
			break
		}
		for _, x := range args {
			l.absWalk(x, scope, a, acc)
		}
		body := opSet{}
		l.absWalk(t.Args[0], scope, a, body)
		for k := range body {
			if h.clauses[k] == nil {
				acc[k] = true
			}
		}
		for _, c := range h.decl.Clauses {
			for k := range l.opsClauseJob(h, c) {
				acc[k] = true
			}
		}
		return
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			l.absWalk(t.Args[0], scope, a, acc)
			l.absWalk(t.Args[1], scope, a.with(t.Binds[0].Name, l.absOf(t.Args[0], scope, a)), acc)
			return
		}
	case KMatch:
		l.absWalk(t.Args[0], scope, a, acc)
		s := l.absOf(t.Args[0], scope, a)
		for _, c := range t.Cases {
			if !l.armLive(c, s) {
				continue
			}
			inner := a
			for n := range patternNames(c.Pattern) {
				inner = inner.with(n, nil)
			}
			l.absWalk(c.Body, scope, inner, acc)
		}
		return
	case KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == KVar && l.fns[t.Args[0].Name] != nil {
			fn := t.Args[0].Name
			sets := make([]closureSet, 0, len(t.Args)-1)
			for _, x := range t.Args[1:] {
				l.absWalk(x, scope, a, acc)
				sets = append(sets, l.absOf(x, scope, a))
			}
			for k := range l.opsCallJob(fn, l.paramSets(fn, sets)) {
				acc[k] = true
			}
			return
		}
	}
	for _, x := range t.Args {
		l.absWalk(x, scope, a, acc)
	}
	for _, c := range t.Cases {
		l.absWalk(c.Body, scope, a, acc)
	}
}

// classify marks the clauses that run in place.
func (l *effLower) classify() {
	for _, h := range l.handlers {
		for op, c := range h.clauses {
			h.inPlace[op] = tailResumptive(c.Body) && len(l.clauseOps(h, c)) == 0
		}
	}
}

// tailResumptive reports whether every evaluation path of t ends in
// exactly one resume, in tail position.
func tailResumptive(t *Term) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case KResume:
		for _, a := range t.Args {
			if containsResume(a) {
				return false
			}
		}
		return len(t.Args) >= 1
	case KIf:
		return len(t.Args) == 3 && !containsResume(t.Args[0]) && tailResumptive(t.Args[1]) && tailResumptive(t.Args[2])
	case KLet:
		return len(t.Args) == 2 && !containsResume(t.Args[0]) && tailResumptive(t.Args[1])
	case KMatch:
		if len(t.Args) == 0 || containsResume(t.Args[0]) || len(t.Cases) == 0 {
			return false
		}
		for _, c := range t.Cases {
			if !tailResumptive(c.Body) {
				return false
			}
		}
		return true
	}
	return false
}

// general reports whether handler h reaches its clause for op by yielding.
func (l *effLower) general(h, op string) bool {
	info := l.handlers[h]
	return info != nil && !info.inPlace[op]
}

// ---------------------------------------------------------------------
// Specialization.

// evidence maps each handled operation to its handler.
type evidence map[string]string

func (ev evidence) restrict(ops opSet) evidence {
	out := evidence{}
	for op := range ops {
		if h := ev[op]; h != "" {
			out[op] = h
		}
	}
	return out
}

func (ev evidence) key() string {
	ops := make([]string, 0, len(ev))
	for op := range ev {
		ops = append(ops, op)
	}
	sort.Strings(ops)
	var b strings.Builder
	for _, op := range ops {
		b.WriteString(op + "=" + ev[op] + ";")
	}
	return b.String()
}

// cellHandlers are the parameterised handlers of ev, sorted: one cell
// argument each.
func (l *effLower) cellHandlers(ev evidence) []string {
	seen := map[string]bool{}
	var out []string
	for _, h := range ev {
		if !seen[h] && len(l.handlers[h].decl.Params) > 0 {
			seen[h] = true
			out = append(out, h)
		}
	}
	sort.Strings(out)
	return out
}

// yields reports whether an operation of ops reaches its handler under ev
// by yielding.
func (l *effLower) yields(ops opSet, ev evidence) bool {
	for op := range ops {
		if h := ev[op]; h != "" && l.general(h, op) {
			return true
		}
	}
	return false
}

// spec is one function specialized to its evidence and to the closures
// its parameters may hold.
type spec struct {
	key     string
	name    string
	fn      *Decl
	sets    []string // per parameter: the closures it may hold ("" none)
	ev      evidence
	cells   []string
	monadic bool
	root    string // the root whose translation reached it (for errors)
}

// specFor returns the specialization of fn called under ev with
// parameter sets sets, creating it on first use.
func (l *effLower) specFor(fn string, ev evidence, sets []string, root string) *spec {
	ops := l.callOps(fn, sets)
	ev = ev.restrict(ops)
	key := callKey(fn, sets) + "|" + ev.key()
	if s := l.specs[key]; s != nil {
		return s
	}
	s := &spec{key: key, fn: l.fns[fn], sets: sets, ev: ev, cells: l.cellHandlers(ev), monadic: l.yields(ops, ev), root: root}
	spawned := fn == applyPrefix+"1" && len(l.spawnSet) > 0
	switch {
	case spawned && len(ev) == 0 && len(sets) > 0 && sets[0] == setKey(l.spawnSet):
		// The spawned thread runs apply%1 by name.
		s.name = fn
	case !spawned && len(ev) == 0 && slices.Equal(sets, l.paramSets(fn, nil)):
		s.name = fn
	default:
		l.names++
		s.name = fmt.Sprintf("%s%%e%d", fn, l.names)
		l.specialized++
	}
	l.specs[key] = s
	l.specList = append(l.specList, s)
	l.queue = append(l.queue, s)
	return s
}

// ModifierExport marks a function other objects call (separate
// compilation, backend separate.go): like the entry, it is a root of the
// evidence translation, under its own name and without evidence.
const ModifierExport = "export"

// run translates the program from its roots: the entry (none for a
// library, entry ""), interrupt handlers, exported functions, the
// functions C calls (@[export("c")] and c_function targets, ffi.go), and
// the spawned apply%1.
func (l *effLower) run(entry string) (ModuleData, error) {
	if entry != "" {
		if l.fns[entry] == nil {
			return l.md, fmt.Errorf("core: entry %q has no body", entry)
		}
		l.specFor(entry, evidence{}, l.paramSets(entry, nil), entry)
	}
	calledByC := map[string]bool{}
	for i := range l.md.Decls {
		d := &l.md.Decls[i]
		if _, ok, _ := CExportAttr(d); ok {
			calledByC[d.Name] = true
		}
		visitTerms(d.Body, func(t *Term) bool {
			if name, ok := CFunctionTarget(t); ok {
				calledByC[name] = true
			}
			return true
		})
	}
	for i := range l.md.Decls {
		// Interrupt handlers are entered by the hardware, exported
		// functions by other objects, closure ABI entries by indirect
		// calls and C-callable functions by C: roots like the entry.
		if d := &l.md.Decls[i]; d.Name != entry && l.fns[d.Name] != nil {
			if _, ok := InterruptVector(d); ok || calledByC[d.Name] || slices.Contains(d.Modifiers, ModifierExport) || slices.Contains(d.Modifiers, ModifierAddressTaken) {
				l.specFor(d.Name, evidence{}, l.paramSets(d.Name, nil), d.Name)
			}
		}
	}
	if apply := applyPrefix + "1"; len(l.spawnSet) > 0 && l.fns[apply] != nil {
		sets := l.paramSets(apply, []closureSet{l.spawnSet})
		sets[0] = setKey(l.spawnSet)
		l.specFor(apply, evidence{}, sets, apply)
	}
	bodies := map[string]*Decl{}
	for (len(l.queue) > 0 || len(l.work) > 0) && l.err == nil {
		if len(l.work) > 0 {
			w := l.work[0]
			l.work = l.work[1:]
			w()
			continue
		}
		s := l.queue[0]
		l.queue = l.queue[1:]
		bodies[s.key] = l.translateSpec(s)
	}
	if l.err != nil {
		return l.md, l.err
	}
	out := l.md
	out.Decls = nil
	emitted := map[string]bool{}
	byName := map[string]*spec{}
	for _, s := range l.specList {
		byName[s.name] = s
	}
	for _, d := range l.md.Decls {
		switch {
		case d.Kind == "handler":
		case l.fns[d.Name] != nil:
			// A function the entry does not reach is dropped.
			if s := byName[d.Name]; s != nil {
				out.Decls = append(out.Decls, *bodies[s.key])
				emitted[s.key] = true
			}
		default:
			out.Decls = append(out.Decls, d)
		}
	}
	for _, s := range l.specList {
		if !emitted[s.key] {
			out.Decls = append(out.Decls, *bodies[s.key])
		}
	}
	out.Decls = append(out.Decls, l.generated...)
	if len(l.contCtors) > 0 {
		out.Decls = append(out.Decls, Decl{Kind: "data", Name: contData, Ctors: l.contCtors})
		params := []*Binding{
			{Name: "c%", Mult: ir.Unrestricted, Type: con(contData)},
			{Name: "v%", Mult: ir.Unrestricted, Type: con("Int")},
			{Name: ycParam, Mult: ir.Unrestricted, Type: ArrayOf(con("Int"))},
		}
		out.Decls = append(out.Decls, Decl{
			Kind: "fn", Name: contApply, Params: params, Result: con("Int"),
			Effect: Row{Labels: []string{evidenceLabel}},
			Body:   &Term{Kind: KMatch, Args: []*Term{varTerm("c%")}, Cases: l.contCases},
		})
	}
	return out, nil
}
