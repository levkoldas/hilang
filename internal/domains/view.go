// Package domains implements the specification's domain passes (§§13–52)
// over CORE. A HILANG program states a domain computation in two ways: as
// effect operations whose arguments are typed values (`perform
// property({ name := "safe", formula := Always (Not (Atom Open)) })`), and
// as ordinary total functions whose arithmetic a domain lowers (internal/
// domains/dfg). The View is the read-only typed picture of a module that
// every domain package extracts its own IR from: the declarations with
// their constructors, fields, attributes, rows and contracts, and per
// declaration the ordered trace of performed operations with their
// arguments evaluated to constructor trees and literals.
package domains

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// ValueKind classifies an operation argument.
type ValueKind uint8

const (
	VInt    ValueKind = iota // an Int constant
	VNat                     // a Nat constant
	VBool                    // a Bool constant
	VStr                     // a String literal
	VCtor                    // a constructor application or structure literal
	VRef                     // the result of an earlier event of the same trace
	VGlobal                  // a global function (with parameters)
	VTerm                    // any other expression
)

func (k ValueKind) String() string {
	return [...]string{"Int", "Nat", "Bool", "String", "constructor", "event result", "global", "term"}[k]
}

// Value is an operation argument, read from CORE. Closed constant terms are
// evaluated: literals, arithmetic, conditionals, matches, constructor
// applications, structure literals and applications of total
// effect-free functions, and parameterless total globals through their
// bodies, so a specification can be a named top-level value.
type Value struct {
	Kind ValueKind
	Int  int64  // VInt, VNat
	Bool bool   // VBool
	Str  string // VStr
	// Name is the constructor (VCtor) or the global function (VGlobal).
	Name string
	// Params are a constructor's erased (multiplicity 0) arguments: its
	// type and index arguments, as CORE terms.
	Params []*core.Term
	// Fields are a constructor's runtime arguments in declaration order
	// (a structure's fields).
	Fields []Value
	Ref    int    // VRef: the event index within the trace
	Via    string // the parameterless global the value was read through
	Type   *core.Term
	Term   *core.Term
	Span   ir.Span
	// closure is the environment a λ (a VTerm whose Term is the λ)
	// captured.
	closure map[string]Value
}

// Guard identifies the arm of a conditional an event executes under.
type Guard struct {
	Branch int // conditional number within the declaration
	Arm    int // 0 then, 1 else, ≥0 match case
}

// Event is one performed operation in evaluation order.
type Event struct {
	// Effect is the declaring effect as the module names it (a local
	// effect by its name, an imported one by its qualified path), without
	// instance arguments; Label is the full operation label
	// (`Reader<Int>.ask`).
	Effect string
	Op     string
	Label  string
	// Instance binds the parameters of a parameterised effect to the
	// instance the perform uses.
	Instance []*core.Binding
	// Operation is the declared operation with its elaborated Π type
	// (nil for the built-in exception).
	Operation *core.Op
	Values    []Value
	Type      *core.Term
	Span      ir.Span
	// Term is the perform term itself, for Transform passes that rewrite
	// the operation in place (domains.Replace).
	Term   *core.Term
	Guards []Guard // enclosing conditional arms, outermost first
}

// Trace is the event sequence of one declaration.
type Trace struct {
	Decl   string
	Span   ir.Span
	Events []Event
}

// CtorInfo locates a constructor in its data, structure or class
// declaration.
type CtorInfo struct {
	Data  *core.Decl
	Ctor  *core.Ctor
	Index int // position among the declaration's constructors
}

// View is the typed domain view of a CORE module.
type View struct {
	Module string
	// Data is the decoded module; it is shared and must not be changed.
	Data   *core.ModuleData
	Traces []Trace
	tables *tables
	// refused, when set (TallyRefused), counts the backend optimization
	// changes refused by the native compilations domain passes run on
	// the module (NoteRefused).
	refused *int
}

// TallyRefused makes NoteRefused add to *n.
func (v *View) TallyRefused(n *int) { v.refused = n }

// NoteRefused records the optimization changes the backend refused
// (backend.Report.ChangesRefused) while a domain pass compiled the module
// natively for its check or artifact: strict mode forbids them as it does
// the native artifact's.
func (v *View) NoteRefused(n int) {
	if v.refused != nil {
		*v.refused += n
	}
}

type tables struct {
	decls map[string]*core.Decl
	ctors map[string]CtorInfo
}

// Load builds the view of a decoded module. md must not change while the
// view is in use.
func Load(md *core.ModuleData) *View {
	t := &tables{decls: make(map[string]*core.Decl, len(md.Decls)), ctors: map[string]CtorInfo{}}
	for i := range md.Decls {
		d := &md.Decls[i]
		t.decls[d.Name] = d
		for j, c := range d.Ctors {
			if c != nil {
				t.ctors[c.Name] = CtorInfo{Data: d, Ctor: c, Index: j}
			}
		}
	}
	v := &View{Module: md.Module, Data: md, tables: t}
	ev := &evaluator{tables: t, globals: map[string]globalValue{}}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil {
			continue
		}
		x := extractor{tables: t, eval: ev}
		x.walk(d.Body)
		if len(x.events) > 0 {
			v.Traces = append(v.Traces, Trace{Decl: d.Name, Span: d.Span, Events: x.events})
		}
	}
	return v
}

// Decl returns the named declaration, or nil.
func (v *View) Decl(name string) *core.Decl { return v.tables.decls[name] }

// Ctor locates a constructor.
func (v *View) Ctor(name string) (CtorInfo, bool) {
	c, ok := v.tables.ctors[name]
	return c, ok
}

// Effect returns the declaration of an effect, or nil.
func (v *View) Effect(name string) *core.Decl {
	if d := v.tables.decls[name]; d != nil && d.Kind == "effect" {
		return d
	}
	return nil
}

// EffectPath is the qualified path of an effect: an imported effect keeps
// its path, a local one is qualified by the module (`example::runtime::LTL`).
func (v *View) EffectPath(effect string) string {
	if effect == "" || strings.Contains(effect, "::") || v.Module == "" {
		return effect
	}
	return v.Module + "::" + effect
}

// Attributed returns the declarations carrying the registered attribute
// name, written `@[name]` or `@[name(args)]`, in module order.
func (v *View) Attributed(name string) []*core.Decl {
	var out []*core.Decl
	for i := range v.Data.Decls {
		if d := &v.Data.Decls[i]; d.HasAttr(name) {
			out = append(out, d)
		}
	}
	return out
}

// Eval evaluates a closed CORE term over the module's declarations as
// operation arguments are evaluated: literals, checked arithmetic,
// conditionals, matches, constructors and total effect-free functions.
// ok is false when the term is not a closed constant (or would trap).
func (v *View) Eval(t *core.Term) (Value, bool) {
	e := &evaluator{tables: v.tables, globals: map[string]globalValue{}}
	return e.closed(t, nil)
}

// Evaluator evaluates terms over the view's declarations as Eval does,
// with an environment binding their free variables and one memo of the
// parameterless globals across calls. It is not safe for concurrent use.
type Evaluator struct{ e *evaluator }

// Evaluator returns a new evaluator over the view's declarations.
func (v *View) Evaluator() *Evaluator {
	return &Evaluator{&evaluator{tables: v.tables, globals: map[string]globalValue{}}}
}

// Eval evaluates t with env binding its free local variables; ok is false
// when the result is not a constant (or the evaluation would trap).
func (x *Evaluator) Eval(t *core.Term, env map[string]Value) (Value, bool) {
	return x.e.closed(t, env)
}

// Apply applies a function value — a global function or a λ, as a
// structure's function-typed field holds — to argument values; ok is false
// when the result is not a constant.
func (x *Evaluator) Apply(f Value, args ...Value) (Value, bool) {
	env := make(map[string]Value, len(args)+1)
	env["f%"] = f
	app := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: "f%"}}}
	for i, a := range args {
		name := "a%" + strconv.Itoa(i)
		env[name] = a
		app.Args = append(app.Args, &core.Term{Kind: core.KVar, Name: name})
	}
	return x.e.closed(app, env)
}

// IntList is the std::list List Int value of xs.
func IntList(xs []int64) Value {
	v := Value{Kind: VCtor, Name: "std::list::Nil"}
	for i := len(xs) - 1; i >= 0; i-- {
		v = Value{Kind: VCtor, Name: "std::list::Cons", Fields: []Value{{Kind: VInt, Int: xs[i]}, v}}
	}
	return v
}

// Match binds pattern p against v, extending env; ok is false when v does
// not match.
func Match(p *core.Pattern, v Value, env map[string]Value) (map[string]Value, bool) {
	return matchPattern(p, v, env)
}

// Field returns the named field of a structure value.
func (v *View) Field(val Value, name string) (Value, bool) {
	if val.Kind != VCtor {
		return Value{}, false
	}
	c, ok := v.tables.ctors[val.Name]
	if !ok || !slices.Contains(c.Data.Modifiers, "structure") {
		return Value{}, false
	}
	// The constructor's runtime binders are the fields, in order.
	i := 0
	for ty := c.Ctor.Type; ty != nil && ty.Kind == core.KPi; ty = ty.Args[0] {
		for _, b := range ty.Binds {
			if b == nil || b.Mult == ir.Erased {
				continue
			}
			if b.Name == name && i < len(val.Fields) {
				return val.Fields[i], true
			}
			i++
		}
		if len(ty.Args) == 0 {
			break
		}
	}
	return Value{}, false
}

// selects reports whether an event belongs to one of effects, named as the
// module names them or by qualified path.
func (v *View) selects(ev *Event, want map[string]bool) bool {
	return want[ev.Effect] || want[v.EffectPath(ev.Effect)]
}

// Events returns the traces restricted to the events of effects. A
// reference to an event outside the selection becomes a VTerm.
func (v *View) Events(effects ...string) []Trace {
	want := make(map[string]bool, len(effects))
	for _, e := range effects {
		want[e] = true
	}
	var out []Trace
	for _, t := range v.Traces {
		var events []Event
		remap := map[int]int{}
		for i, ev := range t.Events {
			if !v.selects(&ev, want) {
				continue
			}
			remap[i] = len(events)
			ev.Values = slices.Clone(ev.Values)
			for k := range ev.Values {
				if ev.Values[k].Kind != VRef {
					continue
				}
				if r, ok := remap[ev.Values[k].Ref]; ok {
					ev.Values[k].Ref = r
				} else {
					ev.Values[k] = Value{Kind: VTerm, Type: ev.Values[k].Type, Term: ev.Values[k].Term, Span: ev.Values[k].Span}
				}
			}
			events = append(events, ev)
		}
		if len(events) > 0 {
			out = append(out, Trace{Decl: t.Decl, Span: t.Span, Events: events})
		}
	}
	return out
}

// Select is the view restricted to the events of effects; declarations are
// shared.
func (v *View) Select(effects ...string) *View {
	return &View{Module: v.Module, Data: v.Data, Traces: v.Events(effects...), tables: v.tables}
}

// Exclusive reports whether two events can never both execute: they sit in
// different arms of the same conditional.
func Exclusive(a, b Event) bool {
	for _, ga := range a.Guards {
		for _, gb := range b.Guards {
			if ga.Branch == gb.Branch && ga.Arm != gb.Arm {
				return true
			}
		}
	}
	return false
}

// Diagnostic is a domain error at a source span: a check that rejects the
// program, or an extraction that cannot read it.
func Diagnostic(code string, span ir.Span, format string, args ...any) core.Diagnostic {
	return core.Diagnostic{Code: code, Span: span, Message: fmt.Sprintf(format, args...)}
}

type extractor struct {
	tables   *tables
	eval     *evaluator
	env      map[string]int   // variable -> event producing it
	consts   map[string]Value // let-bound constant values
	events   []Event
	guards   []Guard
	branches int
}

// walk visits t in evaluation order and returns the event index whose
// result t denotes, or -1.
func (x *extractor) walk(t *core.Term) int {
	if t == nil {
		return -1
	}
	switch t.Kind {
	case core.KVar:
		if i, ok := x.env[t.Name]; ok {
			return i
		}
		return -1
	case core.KLet:
		if len(t.Args) != 2 {
			break
		}
		name := ""
		if len(t.Binds) > 0 && t.Binds[0] != nil {
			name = t.Binds[0].Name
		}
		bound := x.walk(t.Args[0])
		var cv Value
		isConst := false
		if bound < 0 {
			cv, isConst = x.eval.closed(t.Args[0], x.consts)
		}
		savedRef, hadRef := x.env[name]
		savedConst, hadConst := x.consts[name]
		delete(x.env, name)
		delete(x.consts, name)
		if name != "" && bound >= 0 {
			if x.env == nil {
				x.env = make(map[string]int)
			}
			x.env[name] = bound
		}
		if name != "" && isConst {
			if x.consts == nil {
				x.consts = make(map[string]Value)
			}
			x.consts[name] = cv
		}
		r := x.walk(t.Args[1])
		delete(x.env, name)
		delete(x.consts, name)
		if hadRef {
			x.env[name] = savedRef
		}
		if hadConst {
			x.consts[name] = savedConst
		}
		return r
	case core.KPerform:
		ev := Event{
			Effect: core.OperationEffect(t.Name), Op: core.OperationName(t.Name), Label: t.Name,
			Instance: t.Binds, Type: t.Type, Span: t.Span, Guards: slices.Clone(x.guards), Term: t,
		}
		if d := x.tables.decls[ev.Effect]; d != nil && d.Kind == "effect" {
			for _, op := range d.Ops {
				if op != nil && op.Name == ev.Op {
					ev.Operation = op
				}
			}
		}
		if len(t.Args) != 0 {
			ev.Values = make([]Value, len(t.Args))
			for i, a := range t.Args {
				ev.Values[i] = x.value(a)
			}
		}
		x.events = append(x.events, ev)
		return len(x.events) - 1
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		x.walk(t.Args[0])
		id := x.branches
		x.branches++
		for arm := range 2 {
			x.guards = append(x.guards, Guard{Branch: id, Arm: arm})
			x.walk(t.Args[1+arm])
			x.guards = x.guards[:len(x.guards)-1]
		}
		return -1
	case core.KMatch:
		for _, a := range t.Args {
			x.walk(a)
		}
		id := x.branches
		x.branches++
		for arm, c := range t.Cases {
			if c == nil {
				continue
			}
			x.guards = append(x.guards, Guard{Branch: id, Arm: arm})
			restore := x.shadow(patternVars(c.Pattern, nil))
			x.walk(c.Body)
			restore()
			x.guards = x.guards[:len(x.guards)-1]
		}
		return -1
	}
	var bound []string
	for _, b := range t.Binds {
		if b != nil {
			bound = append(bound, b.Name)
		}
	}
	restore := x.shadow(bound)
	defer restore()
	for _, a := range t.Args {
		x.walk(a)
	}
	for _, c := range t.Cases {
		if c != nil {
			r := x.shadow(patternVars(c.Pattern, nil))
			x.walk(c.Body)
			r()
		}
	}
	return -1
}

// shadow hides the event results and constants of names (binders of a
// λ, handler or match arm) until restore is called.
func (x *extractor) shadow(names []string) (restore func()) {
	type saved struct {
		name   string
		ref    int
		hasRef bool
		val    Value
		hasVal bool
	}
	var hidden []saved
	for _, n := range names {
		r, hasRef := x.env[n]
		v, hasVal := x.consts[n]
		if hasRef || hasVal {
			hidden = append(hidden, saved{n, r, hasRef, v, hasVal})
			delete(x.env, n)
			delete(x.consts, n)
		}
	}
	return func() {
		for _, h := range hidden {
			if h.hasRef {
				x.env[h.name] = h.ref
			}
			if h.hasVal {
				x.consts[h.name] = h.val
			}
		}
	}
}

// patternVars appends the variables a pattern binds.
func patternVars(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternVars(a, out)
	}
	return out
}

// value reads an operation argument: a closed constant, the result of an
// earlier event, a global function, or an opaque term.
func (x *extractor) value(t *core.Term) Value {
	if v, ok := x.eval.closed(t, x.consts); ok {
		return v
	}
	if r := x.walk(t); r >= 0 {
		return Value{Kind: VRef, Ref: r, Type: t.Type, Term: t, Span: t.Span}
	}
	if t.Kind == core.KVar {
		if d := x.tables.decls[t.Name]; d != nil && d.Kind == "fn" && len(d.Params) > 0 {
			return Value{Kind: VGlobal, Name: t.Name, Type: t.Type, Term: t, Span: t.Span}
		}
	}
	return Value{Kind: VTerm, Type: t.Type, Term: t, Span: t.Span}
}

// String renders a value for diagnostics and artifacts.
func (v Value) String() string {
	switch v.Kind {
	case VInt, VNat:
		return strconv.FormatInt(v.Int, 10)
	case VBool:
		return strconv.FormatBool(v.Bool)
	case VStr:
		return strconv.Quote(v.Str)
	case VCtor:
		if len(v.Fields) == 0 {
			return v.Name
		}
		parts := make([]string, 0, len(v.Fields)+1)
		parts = append(parts, v.Name)
		for _, f := range v.Fields {
			parts = append(parts, f.String())
		}
		return "(" + strings.Join(parts, " ") + ")"
	case VRef:
		return "#" + strconv.Itoa(v.Ref)
	case VGlobal:
		return v.Name
	}
	return v.Term.String()
}

// evalFuel bounds the evaluation of one closed term (applications and
// match steps), so a diverging or huge constant is left unevaluated.
const evalFuel = 1 << 16

type globalValue struct {
	v  Value
	ok bool
}

// evaluator evaluates closed constant CORE terms. Integer arithmetic is
// checked (choices.md C1): a term that would trap is not a constant.
type evaluator struct {
	tables  *tables
	globals map[string]globalValue // memoized parameterless globals
	active  map[string]bool        // globals being evaluated
	fuel    int
	// handler answers the operations of the effects in handles; without
	// one only effect-free functions evaluate.
	handler Handler
	handles map[string]bool
}

// Perform is an operation a handled evaluation performs.
type Perform struct {
	Effect, Op string
	Args       []Value
	Span       ir.Span
}

// Handler answers a performed operation with its result; ok false stops
// the evaluation.
type Handler func(Perform) (Value, bool)

// HandlingEvaluator returns an evaluator that also runs functions
// performing the given effects, answering each operation with h (an
// environment: the tools, the model and the user of an agent).
// Parameterless effectful globals are evaluated afresh at every use.
func (v *View) HandlingEvaluator(effects []string, h Handler) *Evaluator {
	handles := make(map[string]bool, len(effects))
	for _, e := range effects {
		handles[e] = true
	}
	return &Evaluator{&evaluator{tables: v.tables, globals: map[string]globalValue{}, handler: h, handles: handles}}
}

// handled reports whether every label of the row is a handled effect.
func (e *evaluator) handled(r core.Row) bool {
	if e.handler == nil || r.Tail != "" {
		return false
	}
	for _, l := range r.Labels {
		// Rows list operations (`Agent.call`) or whole effects.
		base := core.OperationEffect(l)
		if base == "" {
			base = l
		}
		if i := strings.IndexByte(base, '<'); i >= 0 {
			base = base[:i]
		}
		if !e.handles[base] && !e.handles[base[strings.LastIndex(base, ":")+1:]] {
			return false
		}
	}
	return true
}

// closed evaluates t with the let-bound constants in scope.
func (e *evaluator) closed(t *core.Term, locals map[string]Value) (Value, bool) {
	e.fuel = evalFuel
	return e.eval(t, locals)
}

func (e *evaluator) step() bool {
	e.fuel--
	return e.fuel >= 0
}

func (e *evaluator) eval(t *core.Term, env map[string]Value) (Value, bool) {
	if t == nil || !e.step() {
		return Value{}, false
	}
	switch t.Kind {
	case core.KLit:
		return literal(t)
	case core.KVar:
		if v, ok := env[t.Name]; ok {
			return v, true
		}
		if c, ok := e.tables.ctors[t.Name]; ok {
			if n, _ := ctorArity(c.Ctor.Type); n == 0 {
				return Value{Kind: VCtor, Name: t.Name, Type: t.Type, Term: t, Span: t.Span}, true
			}
			return Value{}, false
		}
		if d := e.tables.decls[t.Name]; d != nil && d.Kind == "fn" && len(d.Params) > 0 {
			// A function with parameters is a value naming it (a
			// structure's function-typed field).
			return Value{Kind: VGlobal, Name: t.Name, Type: t.Type, Term: t, Span: t.Span}, true
		}
		return e.global(t.Name)
	case core.KApp:
		if len(t.Args) == 0 {
			return Value{}, false
		}
		if t.Args[0].Kind != core.KVar {
			// A computed function (`(compose f g) x`): its value applied.
			f, ok := e.eval(t.Args[0], env)
			if !ok {
				return Value{}, false
			}
			return e.applyValues(f, t.Args[1:], env)
		}
		head, args := t.Args[0].Name, t.Args[1:]
		if head == "string_eq" && len(args) == 2 {
			// Byte-wise String equality (std::string.equals).
			a, ok := e.eval(args[0], env)
			if !ok || a.Kind != VStr {
				return Value{}, false
			}
			b, ok := e.eval(args[1], env)
			if !ok || b.Kind != VStr {
				return Value{}, false
			}
			return Value{Kind: VBool, Bool: a.Str == b.Str, Type: t.Type, Term: t, Span: t.Span}, true
		}
		if head == "string_len" && len(args) == 1 {
			// The length in bytes (std::string.byteLength).
			a, ok := e.eval(args[0], env)
			if !ok || a.Kind != VStr {
				return Value{}, false
			}
			return Value{Kind: VInt, Int: int64(len(a.Str)), Type: t.Type, Term: t, Span: t.Span}, true
		}
		if f, local := env[head]; local {
			return e.apply(f, args, env)
		}
		if c, ok := e.tables.ctors[head]; ok {
			return e.construct(t, c, args, env)
		}
		return e.call(head, args, env)
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, false
		}
		b, ok := e.eval(t.Args[0], env)
		if !ok {
			return Value{}, false
		}
		return e.eval(t.Args[1], with(env, t.Binds[0].Name, b))
	case core.KIf:
		if len(t.Args) != 3 {
			return Value{}, false
		}
		c, ok := e.eval(t.Args[0], env)
		if !ok || c.Kind != VBool {
			return Value{}, false
		}
		if c.Bool {
			return e.eval(t.Args[1], env)
		}
		return e.eval(t.Args[2], env)
	case core.KMatch:
		if len(t.Args) != 1 {
			return Value{}, false
		}
		s, ok := e.eval(t.Args[0], env)
		if !ok {
			return Value{}, false
		}
		for _, c := range t.Cases {
			if c == nil {
				continue
			}
			if bound, ok := matchPattern(c.Pattern, s, env); ok {
				return e.eval(c.Body, bound)
			}
		}
		return Value{}, false
	case core.KPrim:
		return e.prim(t, env)
	case core.KLam:
		return Value{Kind: VTerm, Term: t, Type: t.Type, Span: t.Span, closure: env}, true
	case core.KPerform:
		eff := core.OperationEffect(t.Name)
		if e.handler == nil || !e.handles[eff] && !e.handles[eff[strings.LastIndex(eff, ":")+1:]] {
			return Value{}, false
		}
		p := Perform{Effect: eff, Op: core.OperationName(t.Name), Span: t.Span}
		for _, a := range t.Args {
			v, ok := e.eval(a, env)
			if !ok {
				return Value{}, false
			}
			p.Args = append(p.Args, v)
		}
		return e.handler(p)
	}
	return Value{}, false
}

// apply applies a function value — a global function or a λ — to args.
func (e *evaluator) apply(f Value, args []*core.Term, env map[string]Value) (Value, bool) {
	switch {
	case f.Kind == VGlobal:
		return e.call(f.Name, args, env)
	case f.Kind == VTerm && f.Term != nil && f.Term.Kind == core.KLam && len(f.Term.Args) == 1:
		lam := f.Term
		if len(args) < len(lam.Binds) {
			return Value{}, false
		}
		inner := f.closure
		for i, b := range lam.Binds {
			if b == nil {
				return Value{}, false
			}
			a, ok := e.eval(args[i], env)
			if !ok {
				return Value{}, false
			}
			inner = with(inner, b.Name, a)
		}
		r, ok := e.eval(lam.Args[0], inner)
		if !ok || len(args) == len(lam.Binds) {
			return r, ok
		}
		return e.applyValues(r, args[len(lam.Binds):], env)
	}
	return Value{}, false
}

// applyValues applies a function value to further arguments.
func (e *evaluator) applyValues(f Value, args []*core.Term, env map[string]Value) (Value, bool) {
	if !e.step() {
		return Value{}, false
	}
	return e.apply(f, args, env)
}

func with(env map[string]Value, name string, v Value) map[string]Value {
	out := make(map[string]Value, len(env)+1)
	for k, x := range env {
		out[k] = x
	}
	out[name] = v
	return out
}

func literal(t *core.Term) (Value, bool) {
	v := Value{Type: t.Type, Term: t, Span: t.Span}
	switch t.Name {
	case "int", "nat":
		n, err := strconv.ParseInt(t.Text, 0, 64)
		if err != nil {
			if t.Value > math.MaxInt64 {
				return Value{}, false
			}
			n = int64(t.Value)
		}
		v.Kind, v.Int = intKind(t.Name == "nat" || isNat(t.Type)), n
	case "bool":
		v.Kind, v.Bool = VBool, t.Text == "true"
	case "string":
		v.Kind, v.Str = VStr, t.Text
	default:
		return Value{}, false
	}
	return v, true
}

func intKind(nat bool) ValueKind {
	if nat {
		return VNat
	}
	return VInt
}

// isNat reports whether a type is Nat or a refinement of it.
func isNat(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && t.Name == "Nat"
}

// global evaluates a parameterless total effect-free global through its
// body.
func (e *evaluator) global(name string) (Value, bool) {
	if g, ok := e.globals[name]; ok {
		return g.v, g.ok
	}
	d := e.tables.decls[name]
	if !e.pureTotal(d) || len(d.Params) != 0 || e.active[name] {
		return Value{}, false
	}
	if len(d.Effect.Labels) != 0 {
		// An effectful global performs its operations at every use.
		return e.eval(d.Body, nil)
	}
	if e.active == nil {
		e.active = map[string]bool{}
	}
	e.active[name] = true
	v, ok := e.eval(d.Body, nil)
	delete(e.active, name)
	if ok && v.Via == "" {
		v.Via = name
	}
	if ok || e.fuel >= 0 {
		// A result is memoized unless evaluation ran out of fuel, which
		// depends on the caller's remaining budget.
		e.globals[name] = globalValue{v, ok}
	}
	return v, ok
}

// pureTotal reports whether d is a function without effects the
// evaluator may run: a total function, or an instance or one of its
// methods (resolved at compile time and effect-free; the evaluator's fuel
// bounds them like any call).
func (e *evaluator) pureTotal(d *core.Decl) bool {
	if d == nil || d.Kind != "fn" || d.Body == nil {
		return false
	}
	if (len(d.Effect.Labels) != 0 || d.Effect.Tail != "") && !e.handled(d.Effect) {
		return false
	}
	if slices.Contains(d.Modifiers, "total") || slices.Contains(d.Modifiers, "instance") {
		return true
	}
	if i := strings.LastIndex(d.Name, "."); i > 0 {
		inst := e.tables.decls[d.Name[:i]]
		return inst != nil && slices.Contains(inst.Modifiers, "instance")
	}
	return false
}

// construct evaluates a constructor application: its erased arguments are
// kept as terms, its runtime arguments evaluated.
func (e *evaluator) construct(t *core.Term, c CtorInfo, args []*core.Term, env map[string]Value) (Value, bool) {
	n, erased := ctorArity(c.Ctor.Type)
	if len(args) != n {
		return Value{}, false
	}
	v := Value{Kind: VCtor, Name: c.Ctor.Name, Type: t.Type, Term: t, Span: t.Span}
	for i, a := range args {
		if erased[i] {
			v.Params = append(v.Params, a)
			continue
		}
		f, ok := e.eval(a, env)
		if !ok {
			return Value{}, false
		}
		v.Fields = append(v.Fields, f)
	}
	return v, true
}

// ctorArity counts a constructor's Π binders and marks the erased ones.
func ctorArity(ty *core.Term) (int, []bool) {
	var erased []bool
	for ty != nil && ty.Kind == core.KPi {
		for _, b := range ty.Binds {
			erased = append(erased, b != nil && b.Mult == ir.Erased)
		}
		if len(ty.Args) == 0 {
			break
		}
		ty = ty.Args[0]
	}
	return len(erased), erased
}

// call evaluates a full application of a total effect-free function.
func (e *evaluator) call(name string, args []*core.Term, env map[string]Value) (Value, bool) {
	d := e.tables.decls[name]
	if !e.pureTotal(d) || len(args) == 0 {
		return Value{}, false
	}
	if len(d.Params) < len(args) && len(d.Params) > 0 {
		// An application beyond the parameters applies the function
		// the call returns (a class method returning its instance's
		// implementation).
		f, ok := e.call(name, args[:len(d.Params)], env)
		if !ok {
			return Value{}, false
		}
		return e.applyValues(f, args[len(d.Params):], env)
	}
	if len(d.Params) != len(args) {
		return Value{}, false
	}
	callee := make(map[string]Value, len(args))
	for i, p := range d.Params {
		if p == nil {
			return Value{}, false
		}
		if p.Mult == ir.Erased {
			callee[p.Name] = Value{Kind: VTerm, Term: args[i], Span: args[i].Span}
			continue
		}
		a, ok := e.eval(args[i], env)
		if !ok {
			return Value{}, false
		}
		callee[p.Name] = a
	}
	return e.eval(d.Body, callee)
}

// matchPattern binds p against v.
func matchPattern(p *core.Pattern, v Value, env map[string]Value) (map[string]Value, bool) {
	if p == nil {
		return nil, false
	}
	switch p.Kind {
	case core.PatWildcard:
		return env, true
	case core.PatVar:
		return with(env, p.Name, v), true
	case core.PatLiteral:
		switch v.Kind {
		case VInt, VNat:
			n, err := strconv.ParseInt(p.Lit, 0, 64)
			return env, err == nil && n == v.Int
		case VBool:
			return env, p.Lit == strconv.FormatBool(v.Bool)
		case VStr:
			return env, p.Lit == v.Str || p.Lit == strconv.Quote(v.Str)
		}
		return nil, false
	case core.PatCtor:
		if v.Kind == VBool && len(p.Args) == 0 && (p.Name == "true" || p.Name == "false") {
			return env, p.Name == strconv.FormatBool(v.Bool)
		}
		if v.Kind != VCtor || v.Name != p.Name {
			return nil, false
		}
		args := p.Args
		if p.Implicit <= len(args) {
			args = args[p.Implicit:]
		}
		if len(args) != len(v.Fields) {
			return nil, false
		}
		for i, a := range args {
			var ok bool
			if env, ok = matchPattern(a, v.Fields[i], env); !ok {
				return nil, false
			}
		}
		return env, true
	}
	return nil, false
}

func (e *evaluator) prim(t *core.Term, env map[string]Value) (Value, bool) {
	if len(t.Args) != 2 {
		return Value{}, false
	}
	a, ok := e.eval(t.Args[0], env)
	if !ok {
		return Value{}, false
	}
	b, ok := e.eval(t.Args[1], env)
	if !ok {
		return Value{}, false
	}
	out := Value{Type: t.Type, Term: t, Span: t.Span}
	if a.Kind == VBool && b.Kind == VBool {
		out.Kind = VBool
		switch t.Name {
		case "&&", "∧":
			out.Bool = a.Bool && b.Bool
		case "||", "∨":
			out.Bool = a.Bool || b.Bool
		case "=", "==", "≡":
			out.Bool = a.Bool == b.Bool
		case "≠", "!=":
			out.Bool = a.Bool != b.Bool
		default:
			return Value{}, false
		}
		return out, true
	}
	if a.Kind != VInt && a.Kind != VNat || b.Kind != VInt && b.Kind != VNat {
		return Value{}, false
	}
	x, y := a.Int, b.Int
	out.Kind = VBool
	switch t.Name {
	case "=", "==", "≡":
		out.Bool = x == y
		return out, true
	case "≠", "!=":
		out.Bool = x != y
		return out, true
	case "<":
		out.Bool = x < y
		return out, true
	case "≤", "<=":
		out.Bool = x <= y
		return out, true
	case ">":
		out.Bool = x > y
		return out, true
	case "≥", ">=":
		out.Bool = x >= y
		return out, true
	}
	var r int64
	switch t.Name {
	case "+":
		r = x + y
		if (r > x) != (y > 0) {
			return Value{}, false
		}
	case "-":
		r = x - y
		if (r < x) != (y > 0) {
			return Value{}, false
		}
	case "*":
		if x != 0 && y != 0 {
			r = x * y
			if r/y != x || x == -1 && y == math.MinInt64 || y == -1 && x == math.MinInt64 {
				return Value{}, false
			}
		}
	case "/", "%", core.DivUnchecked, core.ModUnchecked:
		if y == 0 || y == -1 && x == math.MinInt64 {
			return Value{}, false
		}
		if t.Name == "/" || t.Name == core.DivUnchecked {
			r = x / y
		} else {
			r = x % y
		}
	case core.PrimAddWrap:
		r = x + y
	case core.PrimSubWrap:
		r = x - y
	case core.PrimMulWrap:
		r = x * y
	case "&":
		r = x & y
	case "|":
		r = x | y
	case "^":
		r = x ^ y
	default:
		return Value{}, false
	}
	out.Kind, out.Int = intKind(isNat(t.Type) || a.Kind == VNat && b.Kind == VNat && r >= 0), r
	return out, true
}
