// Package ltl implements the runtime-verification passes of §19.7:
// LTL₃ monitoring by formula progression (Havelund & Roşu's rewriting
// semantics; Bauer, Leucker & Schallhart's three-valued verdicts), a
// monitorability decision (every reachable monitor state can still reach
// a conclusive verdict), monitor synthesis as an explicit deterministic
// automaton over the event alphabet, emitted as HILANG code, and safety
// shields derived from it with a proof that they block exactly the
// violating actions.
//
// Formulas are std::temporal Formula constructor trees. The effect
// `Temporal<e>` (std::temporal) has the operations
//
//	property : String -> Formula e -> Unit   a named property
//	observed : List e -> Unit                an observed run
//
// where the events are the constructors without arguments of the data type
// e: the alphabet, in declaration order.
package ltl

import (
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

type F struct {
	Op   string // atom true false ! & | X G F U
	Atom string
	L, R *F
}

func (f *F) String() string {
	switch f.Op {
	case "atom":
		return f.Atom
	case "true", "false":
		return f.Op
	case "!", "X", "G", "F":
		return "(" + f.Op + " " + f.L.String() + ")"
	}
	return "(" + f.Op + " " + f.L.String() + " " + f.R.String() + ")"
}

// DiagCode is the diagnostic code of the LTL passes.
const DiagCode = "domain-ltl"

// operators maps the formula constructors to their operators and arities.
var operators = map[string]struct {
	op    string
	arity int
}{
	"Top": {"true", 0}, "Bottom": {"false", 0},
	"Not": {"!", 1}, "Next": {"X", 1}, "Always": {"G", 1}, "Eventually": {"F", 1},
	"And": {"&", 2}, "Or": {"|", 2}, "Until": {"U", 2},
}

var (
	tt = &F{Op: "true"}
	ff = &F{Op: "false"}
)

// simplification keeps the progression state space finite: boolean
// constants are propagated, idempotence and absorption applied, and
// conjunct/disjunct sets normalized by sorting.
func and(a, b *F) *F {
	switch {
	case a.Op == "false" || b.Op == "false":
		return ff
	case a.Op == "true":
		return b
	case b.Op == "true":
		return a
	case a.String() == b.String():
		return a
	}
	parts := flatten(&F{Op: "&", L: a, R: b}, "&")
	return rebuild(parts, "&")
}

func or(a, b *F) *F {
	switch {
	case a.Op == "true" || b.Op == "true":
		return tt
	case a.Op == "false":
		return b
	case b.Op == "false":
		return a
	case a.String() == b.String():
		return a
	}
	parts := flatten(&F{Op: "|", L: a, R: b}, "|")
	return rebuild(parts, "|")
}

func flatten(f *F, op string) []*F {
	if f.Op == op {
		return append(flatten(f.L, op), flatten(f.R, op)...)
	}
	return []*F{f}
}

func rebuild(parts []*F, op string) *F {
	seen := map[string]*F{}
	for _, p := range parts {
		seen[p.String()] = p
	}
	var keys []string
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := seen[keys[0]]
	for _, k := range keys[1:] {
		out = &F{Op: op, L: out, R: seen[k]}
	}
	return out
}

func not(a *F) *F {
	switch a.Op {
	case "true":
		return ff
	case "false":
		return tt
	case "!":
		return a.L
	}
	return &F{Op: "!", L: a}
}

// Progress rewrites φ by one event e: prog(φ, e) holds of the suffix iff φ
// holds of e·suffix.
func Progress(f *F, e string) *F {
	switch f.Op {
	case "true", "false":
		return f
	case "atom":
		if f.Atom == e {
			return tt
		}
		return ff
	case "!":
		return not(Progress(f.L, e))
	case "&":
		return and(Progress(f.L, e), Progress(f.R, e))
	case "|":
		return or(Progress(f.L, e), Progress(f.R, e))
	case "X":
		return f.L
	case "G":
		return and(Progress(f.L, e), f)
	case "F":
		return or(Progress(f.L, e), f)
	}
	// U: ψ U χ = χ ∨ (ψ ∧ X(ψ U χ))
	return or(Progress(f.R, e), and(Progress(f.L, e), f))
}

type Spec struct {
	Decl     string
	Span     ir.Span // the declaration
	Formulas map[string]*F
	Spans    map[string]ir.Span // each formula's source
	Alphabet []string
	Events   *core.Decl // the data type of the events
	Traces   [][]string
}

// Extract reads every declaration's properties and observed runs.
func Extract(v *domains.View) ([]Spec, error) {
	var out []Spec
	for _, t := range v.Traces {
		s := Spec{Decl: t.Decl, Span: t.Span, Formulas: map[string]*F{}, Spans: map[string]ir.Span{}}
		active := false
		for _, ev := range t.Events {
			switch ev.Op {
			case "property":
				if len(ev.Values) != 2 || ev.Values[0].Kind != domains.VStr {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: property takes a String name and a formula", t.Decl)
				}
				name, formula := ev.Values[0], ev.Values[1]
				if _, dup := s.Formulas[name.Str]; dup {
					return nil, domains.Diagnostic(DiagCode, name.Span, "%s: property %s is declared twice", t.Decl, name.Str)
				}
				f, err := s.formula(v, formula)
				if err != nil {
					return nil, err
				}
				s.Formulas[name.Str], s.Spans[name.Str] = f, formula.Span
			case "observed":
				if len(ev.Values) != 1 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: observed takes one run", t.Decl)
				}
				run, err := s.run(v, ev.Values[0])
				if err != nil {
					return nil, err
				}
				s.Traces = append(s.Traces, run)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, s)
		}
	}
	return out, nil
}

// event reads an event constructor and fixes the alphabet to its type.
func (s *Spec) event(v *domains.View, e domains.Value) (string, error) {
	c, ok := v.Ctor(e.Name)
	if e.Kind != domains.VCtor || !ok || len(e.Fields) != 0 {
		return "", domains.Diagnostic(DiagCode, e.Span, "%s: an event is a constructor without arguments, not %s", s.Decl, e)
	}
	if s.Events == nil {
		if len(c.Data.Params) != 0 {
			return "", domains.Diagnostic(DiagCode, e.Span, "%s: event type %s has parameters", s.Decl, c.Data.Name)
		}
		for _, k := range c.Data.Ctors {
			if k.Type != nil && k.Type.Kind == core.KPi {
				return "", domains.Diagnostic(DiagCode, e.Span, "%s: event type %s has a constructor %s with arguments", s.Decl, c.Data.Name, k.Name)
			}
			s.Alphabet = append(s.Alphabet, k.Name)
		}
		s.Events = c.Data
	} else if s.Events != c.Data {
		return "", domains.Diagnostic(DiagCode, e.Span, "%s: event %s is a %s; the alphabet is %s", s.Decl, e.Name, c.Data.Name, s.Events.Name)
	}
	return e.Name, nil
}

// formula converts a constructor tree to a formula.
func (s *Spec) formula(v *domains.View, x domains.Value) (*F, error) {
	if x.Kind != domains.VCtor {
		return nil, domains.Diagnostic(DiagCode, x.Span, "%s: a formula is a constructor tree, not %s", s.Decl, x.Kind)
	}
	name := typed.Base(x.Name)
	if name == "Atom" {
		if len(x.Fields) != 1 {
			return nil, domains.Diagnostic(DiagCode, x.Span, "%s: Atom takes one event", s.Decl)
		}
		e, err := s.event(v, x.Fields[0])
		if err != nil {
			return nil, err
		}
		return &F{Op: "atom", Atom: e}, nil
	}
	op, ok := operators[name]
	if !ok {
		return nil, domains.Diagnostic(DiagCode, x.Span, "%s: %s is not an LTL operator", s.Decl, name)
	}
	if len(x.Fields) != op.arity {
		return nil, domains.Diagnostic(DiagCode, x.Span, "%s: %s takes %d formulas", s.Decl, name, op.arity)
	}
	f := &F{Op: op.op}
	var err error
	if op.arity > 0 {
		if f.L, err = s.formula(v, x.Fields[0]); err != nil {
			return nil, err
		}
	}
	if op.arity > 1 {
		if f.R, err = s.formula(v, x.Fields[1]); err != nil {
			return nil, err
		}
	}
	return f, nil
}

// run reads an observed run: a list of events.
func (s *Spec) run(v *domains.View, x domains.Value) ([]string, error) {
	events, err := typed.Reader{V: v, Code: DiagCode}.List(x, x.Span, s.Decl+": an observed run")
	if err != nil {
		return nil, err
	}
	out := make([]string, len(events))
	for i, e := range events {
		if out[i], err = s.event(v, e); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Monitor is a deterministic automaton: states are progressed formulas.
type Monitor struct {
	States  []string
	Verdict map[string]string // "true", "false" or "?"
	Delta   map[string]map[string]string
	Initial string
}

// Synthesize builds the monitor by exploring progression states under
// every event ("ltl-monitor-gen"); bounded at 4096 states.
func Synthesize(f *F, alphabet []string) (Monitor, error) {
	m := Monitor{Verdict: map[string]string{}, Delta: map[string]map[string]string{}, Initial: f.String()}
	forms := map[string]*F{f.String(): f}
	work := []string{f.String()}
	for len(work) > 0 {
		k := work[0]
		work = work[1:]
		if _, done := m.Delta[k]; done {
			continue
		}
		m.States = append(m.States, k)
		switch forms[k].Op {
		case "true", "false":
			m.Verdict[k] = forms[k].Op
		default:
			m.Verdict[k] = "?"
		}
		m.Delta[k] = map[string]string{}
		for _, e := range alphabet {
			n := Progress(forms[k], e)
			nk := n.String()
			m.Delta[k][e] = nk
			if _, seen := forms[nk]; !seen {
				forms[nk] = n
				work = append(work, nk)
			}
		}
		if len(forms) > 4096 {
			return m, fmt.Errorf("ltl: monitor exceeds 4096 states")
		}
	}
	sort.Strings(m.States)
	return m, nil
}

// Monitorable decides monitorability ("monitorability-check"): from every
// reachable state some finite continuation reaches a conclusive verdict
// (Pnueli & Zaks; Bauer et al.). Backward reachability from conclusive
// states over the automaton.
func (m Monitor) Monitorable() ([]string, bool) {
	good := map[string]bool{}
	for s, v := range m.Verdict {
		if v != "?" {
			good[s] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for s, out := range m.Delta {
			if good[s] {
				continue
			}
			for _, t := range out {
				if good[t] {
					good[s], changed = true, true
					break
				}
			}
		}
	}
	var stuck []string
	for _, s := range m.States {
		if !good[s] {
			stuck = append(stuck, s)
		}
	}
	return stuck, len(stuck) == 0
}

// Run feeds a trace to the monitor and returns the verdict.
func (m Monitor) Run(trace []string) (string, error) {
	s := m.Initial
	for _, e := range trace {
		n, ok := m.Delta[s][e]
		if !ok {
			return "", fmt.Errorf("ltl: event %q outside the alphabet", e)
		}
		s = n
	}
	return m.Verdict[s], nil
}

// Shield derives enforcement points ("shield-gen"): in each monitor state,
// the events leading to the false verdict are blocked.
func (m Monitor) Shield() map[string][]string {
	out := map[string][]string{}
	for _, s := range m.States {
		var blocked []string
		for e, n := range m.Delta[s] {
			if m.Verdict[n] == "false" {
				blocked = append(blocked, e)
			}
		}
		sort.Strings(blocked)
		if len(blocked) > 0 {
			out[s] = blocked
		}
	}
	return out
}

// VerifyShield proves the shield blocks only violating executions
// ("shield-verify"): over every trace up to depth k, an event is blocked
// iff taking it makes the property irrevocably false; shielded runs never
// reach false; and the shield never leaves a non-false state without an
// allowed event (no deadlock), checked on all reachable states.
func (m Monitor) VerifyShield(alphabet []string, k int) (int, error) {
	sh := m.Shield()
	blocked := func(s, e string) bool {
		for _, b := range sh[s] {
			if b == e {
				return true
			}
		}
		return false
	}
	for _, s := range m.States {
		if m.Verdict[s] == "false" {
			continue
		}
		allowed := 0
		for _, e := range alphabet {
			if !blocked(s, e) {
				allowed++
			}
		}
		if allowed == 0 {
			return 0, fmt.Errorf("ltl: shield deadlocks in state %s", s)
		}
	}
	runs := 0
	var rec func(s string, depth int) error
	rec = func(s string, depth int) error {
		runs++
		if depth == k {
			return nil
		}
		for _, e := range alphabet {
			n := m.Delta[s][e]
			violates := m.Verdict[n] == "false" && m.Verdict[s] != "false"
			if blocked(s, e) != violates {
				return fmt.Errorf("ltl: shield decision for %s in %s is wrong", e, s)
			}
			if blocked(s, e) {
				continue
			}
			if m.Verdict[n] == "false" {
				return fmt.Errorf("ltl: shielded run reaches a violation")
			}
			if err := rec(n, depth+1); err != nil {
				return err
			}
		}
		return nil
	}
	return runs, rec(m.Initial, 0)
}
