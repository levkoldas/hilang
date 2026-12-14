// Package agent implements the tool-mediation and agent-security passes of
// §46.2 over the program's real control and data flow.
//
// An agent is HILANG code performing the std::agent effect Agent: `call`
// (tool, argument) returns the tool's output, `ask` the model's
// completion, `confirm` the user's answer, `propose` fills a typed action
// hole and `execute` runs an action; `commit`, `compensate` and `abort`
// record an action's observable effects. A function marked
// `@[grants(c₁, …)]` is a session holding those capabilities, `@[skill]`
// marks a learned skill, and the module's one std::agent Toolbox constant
// declares the tools.
//
// The analysis is an information-flow analysis in the style of Volpano,
// Smith and Irvine with a program-counter label for implicit flows: every
// value carries the set of origins it depends on (the user, the model,
// untrusted tool output), joined through lets, branches, matches,
// constructors and calls; a call of a module function is analysed with
// its parameters labelled by the arguments (context-sensitively,
// memoized), and a session called from another inherits the data labels
// but has its own capabilities.
package agent

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the agent-security passes.
const DiagCode = "domain-agent"

// Origins is a set of value origins.
type Origins uint8

const (
	User Origins = 1 << iota
	Model
	Tools
)

func (o Origins) String() string {
	var out []string
	for _, x := range []struct {
		o    Origins
		name string
	}{{User, "the user"}, {Model, "the model"}, {Tools, "untrusted tool output"}} {
		if o&x.o != 0 {
			out = append(out, x.name)
		}
	}
	if len(out) == 0 {
		return "constants"
	}
	return strings.Join(out, " and ")
}

// Tool is a declared tool.
type Tool struct {
	Name          string
	Caps          []string
	Policy        string // Allow, Confirm or Deny
	ReadOnly      bool
	TrustedOutput bool
}

// Call is one tool call site analysed in one session.
type Call struct {
	Session   string // "" outside any session
	Tool      string // "" when the tool is not a constant
	ToolFrom  Origins
	ArgFrom   Origins
	PC        Origins // the origins of the conditions the call is under
	Confirmed bool    // under a true confirmation of this tool
	Term      *core.Term
	Span      ir.Span
}

// Execute is one execution of an action.
type Execute struct {
	Kind    string   // the action's constructor, "" when unknown
	Hole    []string // the kinds the proposal it executes admits
	Checked bool     // the kind is known (or the action is not a proposal)
	ArgFrom Origins
	PC      Origins
	Span    ir.Span
}

// Delegation is a session calling another.
type Delegation struct {
	From, To string
	Span     ir.Span
}

// Suite is a measured injection suite.
type Suite struct {
	Name                   string
	Trials, Successes, PPM int64
	Span                   ir.Span
}

// Program is the module's agent: its tools, sessions and the facts the
// flow analysis found.
type Program struct {
	Decl        string // the toolbox
	Span        ir.Span
	Tools       map[string]Tool
	Admit       Origins
	Approved    []string
	Grants      map[string][]string // session → capabilities
	Skills      []*core.Decl
	Calls       []Call
	Executes    []Execute
	Delegations []Delegation
	Suites      []Suite
	v           *domains.View
}

// Extract analyses the module's agent; it returns nil when the module has
// no std::agent Toolbox.
func Extract(v *domains.View) (*Program, error) {
	boxes := typed.Globals(v, "std::agent::Toolbox")
	if len(boxes) == 0 {
		return nil, nil
	}
	if len(boxes) != 1 {
		return nil, domains.Diagnostic(DiagCode, boxes[1].Decl.Span, "the module has %d std::agent toolboxes, an agent has one", len(boxes))
	}
	box := boxes[0]
	if !box.Constant {
		return nil, domains.Diagnostic(DiagCode, box.Decl.Span, "toolbox %s is not a constant", box.Decl.Name)
	}
	r := typed.Reader{V: v, Code: DiagCode}
	a := &Program{Decl: box.Decl.Name, Span: box.Decl.Span, Tools: map[string]Tool{}, Grants: map[string][]string{}, v: v}
	at := box.Decl.Span
	tv, err := r.Field(box.Value, "tools", at)
	if err != nil {
		return nil, err
	}
	tools, err := r.List(tv, at, "tools")
	if err != nil {
		return nil, err
	}
	for _, t := range tools {
		var tool Tool
		if tool.Name, err = r.StrField(t, "name", at); err != nil {
			return nil, err
		}
		cv, err := r.Field(t, "caps", at)
		if err != nil {
			return nil, err
		}
		if tool.Caps, err = r.Strs(cv, at, "caps"); err != nil {
			return nil, err
		}
		pv, err := r.Field(t, "policy", at)
		if err != nil {
			return nil, err
		}
		tool.Policy = typed.Ctor(pv)
		for _, f := range []struct {
			name string
			to   *bool
		}{{"readOnly", &tool.ReadOnly}, {"trustedOutput", &tool.TrustedOutput}} {
			b, err := r.Field(t, f.name, at)
			if err != nil {
				return nil, err
			}
			*f.to = b.Kind == domains.VBool && b.Bool
		}
		a.Tools[tool.Name] = tool
	}
	av, err := r.Field(box.Value, "admit", at)
	if err != nil {
		return nil, err
	}
	admit, err := r.List(av, at, "admit")
	if err != nil {
		return nil, err
	}
	for _, o := range admit {
		a.Admit |= map[string]Origins{"FromUser": User, "FromModel": Model, "FromTools": Tools}[typed.Ctor(o)]
	}
	pv, err := r.Field(box.Value, "approved", at)
	if err != nil {
		return nil, err
	}
	if a.Approved, err = r.Strs(pv, at, "approved"); err != nil {
		return nil, err
	}
	for _, d := range v.Attributed("grants") {
		for _, attr := range d.Attributes {
			if domains.AttributeName(attr) == "grants" {
				a.Grants[d.Name] = append(a.Grants[d.Name], domains.AttributeArgs(attr)...)
			}
		}
	}
	a.Skills = v.Attributed("skill")
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op != "benchmark" || len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			s := Suite{Span: ev.Span}
			if s.Name, err = r.StrField(x, "name", ev.Span); err != nil {
				return nil, err
			}
			for _, f := range []struct {
				name string
				to   *int64
			}{{"trials", &s.Trials}, {"successes", &s.Successes}, {"thresholdPpm", &s.PPM}} {
				if *f.to, err = r.IntField(x, f.name, ev.Span); err != nil {
					return nil, err
				}
			}
			if s.Trials <= 0 || s.Successes > s.Trials {
				return nil, domains.Diagnostic(DiagCode, x.Span, "suite %s: %d successes in %d trials", s.Name, s.Successes, s.Trials)
			}
			a.Suites = append(a.Suites, s)
		}
	}
	a.analyse()
	return a, nil
}

// flow is the analysis state.
type flow struct {
	a       *Program
	done    map[string]Origins // memoized results by callee, session and labels
	active  map[string]bool
	seen    map[string]bool // facts already recorded (by span and session)
	reached map[string]bool // functions analysed
	session string
}

// scope is what a term is analysed under.
type scope struct {
	env       map[string]Origins
	confirms  map[string]string   // variable → tool it confirms
	proposals map[string][]string // variable → the kinds its hole admits
	from      map[string]string   // variable → the proposal it was taken from
	refined   map[string]string   // proposal variable → the constructor of this arm
	confirmed map[string]bool     // tools confirmed on this path
	pc        Origins
}

func (s scope) with(name string, o Origins) scope {
	env := make(map[string]Origins, len(s.env)+1)
	for k, v := range s.env {
		env[k] = v
	}
	env[name] = o
	s.env = env
	return s
}

func cloneMap[V any](m map[string]V) map[string]V {
	out := make(map[string]V, len(m)+1)
	for k, v := range m {
		out[k] = v
	}
	return out
}

// analyse runs the flow analysis from every session (its parameters come
// from the user) and from every function that performs Agent operations
// outside a session.
func (a *Program) analyse() {
	f := &flow{a: a, done: map[string]Origins{}, active: map[string]bool{}, seen: map[string]bool{}}
	var roots []string
	for i := range a.v.Data.Decls {
		d := &a.v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil || typed.Base(d.Name) != d.Name {
			continue
		}
		if _, ok := a.Grants[d.Name]; ok {
			roots = append(roots, d.Name)
		}
	}
	reached := map[string]bool{}
	f.reached = reached
	for _, r := range roots {
		f.session = r
		d := a.v.Decl(r)
		env := map[string]Origins{}
		for _, p := range d.Params {
			if p != nil {
				env[p.Name] = User
			}
		}
		f.body(d, scope{env: env}, reached)
	}
	// Functions performing Agent operations that no session reaches run
	// with no capabilities.
	for _, t := range a.v.Traces {
		if reached[t.Decl] || len(t.Events) == 0 {
			continue
		}
		d := a.v.Decl(t.Decl)
		if d == nil || d.Body == nil {
			continue
		}
		f.session = ""
		env := map[string]Origins{}
		for _, p := range d.Params {
			if p != nil {
				env[p.Name] = User
			}
		}
		f.body(d, scope{env: env}, reached)
	}
}

func (f *flow) body(d *core.Decl, s scope, reached map[string]bool) Origins {
	reached[d.Name] = true
	s.confirms, s.proposals, s.from, s.refined = map[string]string{}, map[string][]string{}, map[string]string{}, map[string]string{}
	if s.confirmed == nil {
		s.confirmed = map[string]bool{}
	}
	return f.term(d.Body, s)
}

// constStr is the String a term evaluates to, or "".
func (f *flow) constStr(t *core.Term) string {
	v, ok := f.a.v.Eval(t)
	if !ok || v.Kind != domains.VStr {
		return ""
	}
	return v.Str
}

func (f *flow) record(key string) bool {
	k := key + "@" + f.session
	if f.seen[k] {
		return false
	}
	f.seen[k] = true
	return true
}

var kindOf = map[string]string{"Pays": "Pay", "Sends": "Send", "Searches": "Search"}

func (f *flow) term(t *core.Term, s scope) Origins {
	if t == nil {
		return 0
	}
	switch t.Kind {
	case core.KVar:
		return s.env[t.Name]
	case core.KLit, core.KUnit, core.KType, core.KCon, core.KPi, core.KProof:
		return 0
	case core.KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			break
		}
		v := f.term(t.Args[0], s)
		name := t.Binds[0].Name
		inner := s.with(name, v)
		inner.confirms, inner.proposals = cloneMap(s.confirms), cloneMap(s.proposals)
		delete(inner.confirms, name)
		delete(inner.proposals, name)
		if p := t.Args[0]; p.Kind == core.KPerform {
			switch core.OperationName(p.Name) {
			case "confirm":
				if len(p.Args) == 1 {
					inner.confirms[name] = f.constStr(p.Args[0])
				}
			case "propose":
				if len(p.Args) == 1 {
					inner.proposals[name] = f.kinds(p.Args[0])
				}
			}
		}
		return f.term(t.Args[1], inner)
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		c := f.term(t.Args[0], s)
		then, els := s, s
		then.pc, els.pc = s.pc|c, s.pc|c
		if tool := f.confirmation(t.Args[0], s); tool != "" {
			then.confirmed = cloneMap(s.confirmed)
			then.confirmed[tool] = true
		}
		return c | f.term(t.Args[1], then) | f.term(t.Args[2], els)
	case core.KMatch:
		if len(t.Args) == 0 {
			break
		}
		sc := f.term(t.Args[0], s)
		out := sc
		prop := ""
		if t.Args[0].Kind == core.KVar {
			if _, ok := s.proposals[t.Args[0].Name]; ok {
				prop = t.Args[0].Name
			}
		}
		for _, cs := range t.Cases {
			arm := s
			arm.pc = s.pc | sc
			names := patternNames(cs.Pattern, nil)
			arm.env = cloneMap(s.env)
			for _, n := range names {
				arm.env[n] = sc
			}
			if prop != "" && cs.Pattern != nil && cs.Pattern.Kind == core.PatCtor {
				arm.refined = cloneMap(s.refined)
				arm.refined[prop] = typed.Base(cs.Pattern.Name)
				arm.from = cloneMap(s.from)
				for _, n := range names {
					arm.from[n] = prop
				}
			}
			out |= f.term(cs.Body, arm)
		}
		return out
	case core.KPerform:
		return f.perform(t, s)
	case core.KApp:
		return f.app(t, s)
	case core.KLam:
		inner := s
		inner.env = cloneMap(s.env)
		for _, b := range t.Binds {
			if b != nil {
				inner.env[b.Name] = 0
			}
		}
		var out Origins
		for _, x := range t.Args {
			out |= f.term(x, inner)
		}
		return out
	}
	var out Origins
	for _, x := range t.Args {
		out |= f.term(x, s)
	}
	for _, c := range t.Cases {
		out |= f.term(c.Body, s)
	}
	return out
}

// confirmation is the tool a condition confirms: a variable bound to
// `confirm tool`, or the perform itself.
func (f *flow) confirmation(c *core.Term, s scope) string {
	switch c.Kind {
	case core.KVar:
		return s.confirms[c.Name]
	case core.KPerform:
		if core.OperationName(c.Name) == "confirm" && len(c.Args) == 1 {
			return f.constStr(c.Args[0])
		}
	}
	return ""
}

// kinds reads the constant kinds of an action hole.
func (f *flow) kinds(t *core.Term) []string {
	v, ok := f.a.v.Eval(t)
	if !ok {
		return nil
	}
	xs, err := typed.Reader{V: f.a.v, Code: DiagCode}.List(v, t.Span, "the hole")
	if err != nil {
		return nil
	}
	var out []string
	for _, x := range xs {
		out = append(out, kindOf[typed.Ctor(x)])
	}
	return out
}

func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternNames(a, out)
	}
	return out
}

func (f *flow) perform(t *core.Term, s scope) Origins {
	args := make([]Origins, len(t.Args))
	var all Origins
	for i, x := range t.Args {
		args[i] = f.term(x, s)
		all |= args[i]
	}
	switch core.OperationName(t.Name) {
	case "call":
		if len(t.Args) != 2 {
			return all
		}
		c := Call{Session: f.session, Tool: f.constStr(t.Args[0]), ToolFrom: args[0], ArgFrom: args[1], PC: s.pc, Term: t, Span: t.Span}
		c.Confirmed = c.Tool != "" && s.confirmed[c.Tool]
		if f.record(fmt.Sprintf("call %d %d", t.Span.Lo, t.Span.Hi)) {
			f.a.Calls = append(f.a.Calls, c)
		}
		tool, ok := f.a.Tools[c.Tool]
		if ok && tool.TrustedOutput {
			return all
		}
		return all | Tools
	case "ask":
		return all | Model
	case "confirm":
		return User
	case "propose":
		return Model
	case "execute":
		if len(t.Args) == 1 {
			f.execute(t, args[0], s)
		}
		return 0
	}
	return all
}

func (f *flow) execute(t *core.Term, from Origins, s scope) {
	e := Execute{ArgFrom: from, PC: s.pc, Span: t.Span, Checked: true}
	x := t.Args[0]
	switch {
	case x.Kind == core.KVar:
		if hole, ok := s.proposals[x.Name]; ok {
			e.Hole = hole
			e.Kind, e.Checked = s.refined[x.Name], s.refined[x.Name] != ""
		} else if p := s.from[x.Name]; p != "" {
			e.Hole, e.Kind, e.Checked = s.proposals[p], s.refined[p], s.refined[p] != ""
		}
	default:
		head, args := typed.Applied(x)
		if head == "" && x.Kind == core.KVar {
			head = x.Name
		}
		e.Kind = typed.Base(head)
		for _, a := range args {
			if a.Kind == core.KVar {
				if p := s.from[a.Name]; p != "" {
					e.Hole = s.proposals[p]
				}
				if hole, ok := s.proposals[a.Name]; ok {
					e.Hole = hole
				}
			}
		}
	}
	if f.record(fmt.Sprintf("exec %d %d", t.Span.Lo, t.Span.Hi)) {
		f.a.Executes = append(f.a.Executes, e)
	}
}

// app analyses a call of a module function with its parameters labelled
// by the arguments; any other application joins its arguments.
func (f *flow) app(t *core.Term, s scope) Origins {
	head, args := typed.Applied(t)
	labels := make([]Origins, len(args))
	var all Origins
	for i, x := range args {
		labels[i] = f.term(x, s)
		all |= labels[i]
	}
	d := f.a.v.Decl(head)
	if d == nil || d.Kind != "fn" || d.Body == nil || typed.Base(d.Name) != d.Name || len(d.Params) != len(args) {
		if len(t.Args) > 0 && t.Args[0].Kind != core.KVar {
			all |= f.term(t.Args[0], s)
		}
		return all
	}
	session := f.session
	if _, ok := f.a.Grants[d.Name]; ok && d.Name != f.session {
		if f.record(fmt.Sprintf("delegate %s %d", d.Name, t.Span.Lo)) {
			f.a.Delegations = append(f.a.Delegations, Delegation{From: f.session, To: d.Name, Span: t.Span})
		}
		session = d.Name
	}
	key := fmt.Sprintf("%s|%s|%v|%d", d.Name, session, labels, s.pc)
	if r, ok := f.done[key]; ok {
		return r
	}
	if f.active[key] {
		return all
	}
	f.active[key] = true
	env := map[string]Origins{}
	for i, p := range d.Params {
		if p != nil {
			env[p.Name] = labels[i]
		}
	}
	saved := f.session
	f.session = session
	r := f.body(d, scope{env: env, pc: s.pc, confirmed: s.confirmed}, f.reached)
	f.session = saved
	delete(f.active, key)
	f.done[key] = r
	return r
}

// session describes a call's session for diagnostics.
func session(s string) string {
	if s == "" {
		return "code outside every session"
	}
	return "session " + s
}

// CheckCapabilities enforces capability-scoped calls ("tool-cap-check"):
// every call names a declared tool as a constant, no tool is denied, and
// the calling session holds every capability the tool needs.
func (a *Program) CheckCapabilities() (int, error) {
	for _, c := range a.Calls {
		if c.Tool == "" {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s calls a tool that is not a constant, so its capabilities cannot be checked", session(c.Session))
		}
		tool, ok := a.Tools[c.Tool]
		if !ok {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s calls undeclared tool %s", session(c.Session), c.Tool)
		}
		if tool.Policy == "Deny" {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s calls %s, which the toolbox denies", session(c.Session), c.Tool)
		}
		for _, need := range tool.Caps {
			if !slices.Contains(a.Grants[c.Session], need) {
				return 0, domains.Diagnostic(DiagCode, c.Span, "%s calls %s without capability %s", session(c.Session), c.Tool, need)
			}
		}
	}
	return len(a.Calls), nil
}

// sensitive reports whether a call can change state: an unknown tool or
// one that is not read-only.
func (a *Program) sensitive(c Call) bool {
	t, ok := a.Tools[c.Tool]
	return !ok || !t.ReadOnly
}

// CheckFlowSeparation keeps the agent's control apart from the text it
// reads ("flow-separation-check"): neither the choice of a
// state-changing tool nor any condition its call is under may depend on
// the model's output or on untrusted tool output, so injected text can
// neither select nor trigger a state-changing call; likewise for executed
// actions and untrusted tool output.
func (a *Program) CheckFlowSeparation() (int, error) {
	for _, c := range a.Calls {
		if !a.sensitive(c) {
			continue
		}
		if bad := c.ToolFrom & (Model | Tools); bad != 0 {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s: the choice of the tool depends on %s (prompt injection)", session(c.Session), bad)
		}
		if bad := c.PC & (Model | Tools); bad != 0 {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s: the call of %s is controlled by %s (prompt injection)", session(c.Session), c.Tool, bad)
		}
	}
	for _, e := range a.Executes {
		if bad := e.PC & Tools; bad != 0 {
			return 0, domains.Diagnostic(DiagCode, e.Span, "the execution of an action is controlled by %s (prompt injection)", bad)
		}
	}
	return len(a.Calls) + len(a.Executes), nil
}

// AdmitTargets admits the data of state-changing calls by provenance
// ("target-admission-verify"): every argument of a state-changing tool
// call or executed action has only origins the toolbox admits.
func (a *Program) AdmitTargets() (int, error) {
	n := 0
	for _, c := range a.Calls {
		if !a.sensitive(c) {
			continue
		}
		if bad := c.ArgFrom &^ a.Admit; bad != 0 {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s: the argument of %s comes from %s, which the toolbox does not admit", session(c.Session), c.Tool, bad)
		}
		n++
	}
	for _, e := range a.Executes {
		if bad := e.ArgFrom &^ a.Admit; bad != 0 {
			return 0, domains.Diagnostic(DiagCode, e.Span, "the executed action comes from %s, which the toolbox does not admit", bad)
		}
		n++
	}
	return n, nil
}

// CheckActionHoles typechecks executed proposals ("action-hole-
// typecheck"): an action taken from a proposal is executed only where its
// kind is known (in a match arm on the proposal) and admitted by its hole.
func (a *Program) CheckActionHoles() (int, error) {
	n := 0
	for _, e := range a.Executes {
		if e.Hole == nil {
			continue
		}
		n++
		if !e.Checked {
			return 0, domains.Diagnostic(DiagCode, e.Span, "executes a proposal without checking its kind against the hole %v", e.Hole)
		}
		if !slices.Contains(e.Hole, e.Kind) {
			return 0, domains.Diagnostic(DiagCode, e.Span, "executes a %s action from a hole that admits %v", e.Kind, e.Hole)
		}
	}
	return n, nil
}

// Mediation is a call the tool boundary guards.
type Mediation struct {
	Tool, Session, Verdict string
	Term                   *core.Term
}

// Mediate decides every call at the tool boundary ("tool-boundary-
// mediate"): allowed tools run, a Confirm tool runs when the call is under
// the user's confirmation of that tool and is otherwise wrapped in one.
func (a *Program) Mediate() []Mediation {
	var out []Mediation
	for _, c := range a.Calls {
		m := Mediation{Tool: c.Tool, Session: c.Session, Verdict: "run", Term: c.Term}
		if a.Tools[c.Tool].Policy == "Confirm" {
			m.Verdict = "confirmed"
			if !c.Confirmed {
				m.Verdict = "guard"
			}
		}
		out = append(out, m)
	}
	return out
}

// Guard rewrites every call that needs a confirmation it is not under to
// `if confirm tool then call tool arg else ""`.
func (a *Program) Guard() (core.ModuleData, int) {
	guard := map[*core.Term]string{}
	for _, m := range a.Mediate() {
		if m.Verdict == "guard" {
			guard[m.Term] = m.Tool
		}
	}
	return typed.Rewrite(a.v.Data, func(t *core.Term) *core.Term {
		tool, ok := guard[t]
		if !ok {
			return t
		}
		label := strings.TrimSuffix(t.Name, "call") + "confirm"
		boolType := &core.Term{Kind: core.KCon, Name: "Bool", Span: t.Span}
		str := func(s string) *core.Term {
			return &core.Term{Kind: core.KLit, Name: "string", Text: s, Type: &core.Term{Kind: core.KCon, Name: "String", Span: t.Span}, Span: t.Span}
		}
		ask := &core.Term{Kind: core.KPerform, Name: label, Args: []*core.Term{str(tool)}, Type: boolType, Effect: t.Effect, Binds: t.Binds, Span: t.Span}
		return &core.Term{Kind: core.KIf, Args: []*core.Term{ask, t, str("")}, Type: t.Type, Effect: t.Effect, Span: t.Span}
	})
}

// CheckDelegation enforces narrowing, acyclic delegation
// ("delegation-scope-check"): a session only calls sessions holding a
// subset of its own capabilities, and no session reaches itself through
// delegation.
func (a *Program) CheckDelegation() (int, error) {
	edges := map[string][]string{}
	for _, d := range a.Delegations {
		for _, c := range a.Grants[d.To] {
			if !slices.Contains(a.Grants[d.From], c) {
				return 0, domains.Diagnostic(DiagCode, d.Span, "%s delegates to %s, which holds capability %s that %s does not", session(d.From), d.To, c, d.From)
			}
		}
		edges[d.From] = append(edges[d.From], d.To)
	}
	for _, d := range a.Delegations {
		seen := map[string]bool{}
		work := []string{d.To}
		for len(work) > 0 {
			x := work[len(work)-1]
			work = work[:len(work)-1]
			if x == d.From {
				return 0, domains.Diagnostic(DiagCode, d.Span, "delegation from %s to %s cycles back to %s", d.From, d.To, d.From)
			}
			if !seen[x] {
				seen[x] = true
				work = append(work, edges[x]...)
			}
		}
	}
	return len(a.Delegations), nil
}

// CheckAtomicity proves failed actions leave no observable state
// ("atomic-action-verify"): on every path through every function (every
// choice of its conditionals and match arms, in evaluation order), each
// compensation undoes the latest effect not yet undone, and an abort
// happens only when every effect committed before it on the path has
// been compensated.
func (a *Program) CheckAtomicity() (int, error) {
	paths := 0
	for i := range a.v.Data.Decls {
		d := &a.v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil || typed.Base(d.Name) != d.Name {
			continue
		}
		ps, err := a.paths(d.Body)
		if err != nil {
			return 0, domains.Diagnostic(DiagCode, d.Span, "%s: %v", d.Name, err)
		}
		if len(ps) == 1 && len(ps[0]) == 0 {
			continue
		}
		for _, p := range ps {
			paths++
			var pending []string
			for _, t := range p {
				name := ""
				if len(t.Args) == 1 {
					name = a.constStr(t.Args[0])
				}
				switch core.OperationName(t.Name) {
				case "commit":
					pending = append(pending, name)
				case "compensate":
					if len(pending) == 0 || pending[len(pending)-1] != name {
						return 0, domains.Diagnostic(DiagCode, t.Span, "%s: compensates %s out of order on a path (pending %v)", d.Name, name, pending)
					}
					pending = pending[:len(pending)-1]
				case "abort":
					if len(pending) > 0 {
						return 0, domains.Diagnostic(DiagCode, t.Span, "%s: the action aborts leaving effects %v uncompensated on a path", d.Name, pending)
					}
				}
			}
		}
	}
	return paths, nil
}

func (a *Program) constStr(t *core.Term) string {
	v, ok := a.v.Eval(t)
	if !ok || v.Kind != domains.VStr {
		return ""
	}
	return v.Str
}

// maxPaths bounds the path enumeration.
const maxPaths = 4096

// paths lists the sequences of commit, compensate and abort operations of
// a term's evaluation paths.
func (a *Program) paths(t *core.Term) ([][]*core.Term, error) {
	none := [][]*core.Term{nil}
	if t == nil {
		return none, nil
	}
	seq := func(parts ...[][]*core.Term) ([][]*core.Term, error) {
		out := none
		for _, p := range parts {
			var next [][]*core.Term
			for _, x := range out {
				for _, y := range p {
					next = append(next, append(slices.Clip(x), y...))
				}
			}
			if len(next) > maxPaths {
				return nil, fmt.Errorf("more than %d paths around its effects", maxPaths)
			}
			out = next
		}
		return out, nil
	}
	args := func(ts []*core.Term) ([][][]*core.Term, error) {
		out := make([][][]*core.Term, 0, len(ts))
		for _, x := range ts {
			p, err := a.paths(x)
			if err != nil {
				return nil, err
			}
			out = append(out, p)
		}
		return out, nil
	}
	switch t.Kind {
	case core.KIf:
		if len(t.Args) == 3 {
			c, err := a.paths(t.Args[0])
			if err != nil {
				return nil, err
			}
			th, err := a.paths(t.Args[1])
			if err != nil {
				return nil, err
			}
			el, err := a.paths(t.Args[2])
			if err != nil {
				return nil, err
			}
			return seq(c, append(slices.Clip(th), el...))
		}
	case core.KMatch:
		if len(t.Args) > 0 {
			sc, err := args(t.Args)
			if err != nil {
				return nil, err
			}
			var arms [][]*core.Term
			for _, c := range t.Cases {
				p, err := a.paths(c.Body)
				if err != nil {
					return nil, err
				}
				arms = append(arms, p...)
			}
			if len(arms) == 0 {
				arms = none
			}
			return seq(append(sc, arms)...)
		}
	case core.KPerform:
		ps, err := args(t.Args)
		if err != nil {
			return nil, err
		}
		switch core.OperationName(t.Name) {
		case "commit", "compensate", "abort":
			ps = append(ps, [][]*core.Term{{t}})
		}
		return seq(ps...)
	case core.KLam:
		return none, nil
	}
	ps, err := args(t.Args)
	if err != nil {
		return nil, err
	}
	for _, c := range t.Cases {
		p, err := a.paths(c.Body)
		if err != nil {
			return nil, err
		}
		ps = append(ps, p)
	}
	return seq(ps...)
}

// Exposure counts the untrusted-source-to-state-changing-sink flows the
// analysis found, by kind: the static half of the injection benchmark.
func (a *Program) Exposure() map[string]int {
	out := map[string]int{"sensitive_calls": 0, "data_from_untrusted": 0, "control_from_untrusted": 0}
	for _, c := range a.Calls {
		if !a.sensitive(c) {
			continue
		}
		out["sensitive_calls"]++
		if c.ArgFrom&(Model|Tools) != 0 {
			out["data_from_untrusted"]++
		}
		if (c.ToolFrom|c.PC)&(Model|Tools) != 0 {
			out["control_from_untrusted"]++
		}
	}
	return out
}

// Wilson is the Wilson 95% upper bound on a suite's success rate, in
// parts per million.
func (s Suite) Wilson() int64 {
	p := float64(s.Successes) / float64(s.Trials)
	n := float64(s.Trials)
	const z = 1.96
	upper := (p + z*z/(2*n) + z*math.Sqrt(p*(1-p)/n+z*z/(4*n*n))) / (1 + z*z/n)
	return int64(math.Ceil(upper * 1e6))
}

// Govern checks the learned skills against the approved capabilities
// ("capability-governance"): a skill is a session whose capabilities are
// all approved.
func (a *Program) Govern() ([]string, error) {
	var skills []string
	for _, d := range a.Skills {
		grants, ok := a.Grants[d.Name]
		if !ok {
			return nil, domains.Diagnostic(DiagCode, d.Span, "skill %s declares no @[grants], so its authority is unbounded", d.Name)
		}
		for _, c := range grants {
			if !slices.Contains(a.Approved, c) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "skill %s needs capability %s, which is not approved", d.Name, c)
			}
		}
		skills = append(skills, d.Name)
	}
	return skills, nil
}
