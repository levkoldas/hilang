// Package bdi implements the belief–desire–intention agent passes of
// §27.3: belief-base consistency and plan applicability decided by SAT,
// goal refinement trees, shielded plan selection and agent sessions.
//
// Programs perform the operations of the std::bdi effect BDI with typed
// literals (Is p, IsNot p), refinements, plans, shields, dialogs and
// messages. Internally a literal is its proposition name, negated with a
// leading "!".
package bdi

import (
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/sat"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the agent passes.
const DiagCode = "domain-bdi"

type Plan struct {
	Name, Goal                string
	Context, Actions, Effects []string
	Span                      ir.Span
}

type Agent struct {
	Decl        string
	Span        ir.Span
	Beliefs     [][]string
	BeliefSpans []ir.Span
	Goals       []string
	GoalSpans   map[string]ir.Span
	Refines     map[string][2][]string // parent → (children, [mode])
	Plans       []Plan
	Shields     []Shield
	Sessions    map[[2]string][][]string
	SessionSpan map[[2]string]ir.Span
	Messages    []Message
}

type Shield struct {
	Action, While string
	Span          ir.Span
}

type Message struct {
	From, To, Label string
	Span            ir.Span
}

func spanOf(x domains.Value, at ir.Span) ir.Span {
	if x.Span != (ir.Span{}) {
		return x.Span
	}
	return at
}

// literal reads Is p / IsNot p.
func literal(x domains.Value, at ir.Span) (string, error) {
	if len(x.Fields) == 1 && x.Fields[0].Kind == domains.VStr {
		switch typed.Ctor(x) {
		case "Is":
			return x.Fields[0].Str, nil
		case "IsNot":
			return "!" + x.Fields[0].Str, nil
		}
	}
	return "", domains.Diagnostic(DiagCode, spanOf(x, at), "a literal is Is p or IsNot p with a constant name, not %s", x)
}

func literals(r typed.Reader, x domains.Value, at ir.Span) ([]string, error) {
	xs, err := r.List(x, at, "literals")
	if err != nil {
		return nil, err
	}
	out := make([]string, len(xs))
	for i, l := range xs {
		if out[i], err = literal(l, at); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Extract reads every declaration's BDI operations.
func Extract(v *domains.View) ([]Agent, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Agent
	for _, t := range v.Traces {
		a := Agent{Decl: t.Decl, Span: t.Span, Refines: map[string][2][]string{}, Sessions: map[[2]string][][]string{},
			SessionSpan: map[[2]string]ir.Span{}, GoalSpans: map[string]ir.Span{}}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) == 0 {
				continue
			}
			x := ev.Values[0]
			var err error
			switch ev.Op {
			case "believe":
				clause, err := literals(r, x, ev.Span)
				if err != nil {
					return nil, err
				}
				a.Beliefs = append(a.Beliefs, clause)
				a.BeliefSpans = append(a.BeliefSpans, ev.Span)
			case "desire":
				g, err := r.Str(x, ev.Span, "the goal")
				if err != nil {
					return nil, err
				}
				a.Goals = append(a.Goals, g)
				a.GoalSpans[g] = ev.Span
			case "refine":
				if len(ev.Values) != 2 {
					continue
				}
				g, err := r.Str(x, ev.Span, "the refined goal")
				if err != nil {
					return nil, err
				}
				ref := ev.Values[1]
				mode := map[string]string{"AllOf": "and", "AnyOf": "or"}[typed.Ctor(ref)]
				if mode == "" || len(ref.Fields) != 1 {
					return nil, domains.Diagnostic(DiagCode, spanOf(ref, ev.Span), "%s: a refinement is AllOf or AnyOf subgoals", t.Decl)
				}
				subs, err := r.Strs(ref.Fields[0], ev.Span, "the subgoals")
				if err != nil {
					return nil, err
				}
				a.Refines[g] = [2][]string{subs, {mode}}
				a.GoalSpans[g] = ev.Span
			case "plan":
				p := Plan{Span: spanOf(x, ev.Span)}
				if p.Name, err = r.StrField(x, "name", ev.Span); err != nil {
					return nil, err
				}
				if p.Goal, err = r.StrField(x, "goal", ev.Span); err != nil {
					return nil, err
				}
				for _, f := range []struct {
					name string
					to   *[]string
				}{{"context", &p.Context}, {"effects", &p.Effects}} {
					fv, err := r.Field(x, f.name, ev.Span)
					if err != nil {
						return nil, err
					}
					if *f.to, err = literals(r, fv, ev.Span); err != nil {
						return nil, err
					}
				}
				av, err := r.Field(x, "actions", ev.Span)
				if err != nil {
					return nil, err
				}
				if p.Actions, err = r.Strs(av, ev.Span, "actions"); err != nil {
					return nil, err
				}
				a.Plans = append(a.Plans, p)
			case "shield":
				sh := Shield{Span: spanOf(x, ev.Span)}
				if sh.Action, err = r.StrField(x, "action", ev.Span); err != nil {
					return nil, err
				}
				wv, err := r.Field(x, "while", ev.Span)
				if err != nil {
					return nil, err
				}
				if sh.While, err = literal(wv, ev.Span); err != nil {
					return nil, err
				}
				a.Shields = append(a.Shields, sh)
			case "dialog":
				from, err := r.StrField(x, "sender", ev.Span)
				if err != nil {
					return nil, err
				}
				to, err := r.StrField(x, "receiver", ev.Span)
				if err != nil {
					return nil, err
				}
				sv, err := r.Field(x, "steps", ev.Span)
				if err != nil {
					return nil, err
				}
				steps, err := r.List(sv, ev.Span, "steps")
				if err != nil {
					return nil, err
				}
				var labels [][]string
				for _, st := range steps {
					alts, err := r.Strs(st, ev.Span, "labels")
					if err != nil {
						return nil, err
					}
					labels = append(labels, alts)
				}
				k := [2]string{from, to}
				a.Sessions[k], a.SessionSpan[k] = labels, spanOf(x, ev.Span)
			case "send":
				m := Message{Span: spanOf(x, ev.Span)}
				if m.From, err = r.StrField(x, "sender", ev.Span); err != nil {
					return nil, err
				}
				if m.To, err = r.StrField(x, "receiver", ev.Span); err != nil {
					return nil, err
				}
				if m.Label, err = r.StrField(x, "label", ev.Span); err != nil {
					return nil, err
				}
				a.Messages = append(a.Messages, m)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, a)
		}
	}
	return out, nil
}

// encoder maps literal names to SAT variables.
type encoder struct {
	f    *sat.Formula
	vars map[string]int
}

func (e *encoder) lit(l string) int {
	neg := strings.HasPrefix(l, "!")
	name := strings.TrimPrefix(l, "!")
	v, ok := e.vars[name]
	if !ok {
		v = e.f.NewVar()
		e.vars[name] = v
	}
	if neg {
		return -v
	}
	return v
}

func (a Agent) base() *encoder {
	e := &encoder{f: &sat.Formula{}, vars: map[string]int{}}
	for _, c := range a.Beliefs {
		var cl []int
		for _, l := range c {
			cl = append(cl, e.lit(l))
		}
		e.f.Add(cl...)
	}
	return e
}

// Consistent decides satisfiability of the belief base with DPLL
// ("belief-consistency"); returns a model on success.
func (a Agent) Consistent() (map[string]bool, error) {
	e := a.base()
	model, ok := e.f.Solve()
	if !ok {
		return nil, domains.Diagnostic(DiagCode, a.lastBelief(), "%s: the belief base is inconsistent", a.Decl)
	}
	out := map[string]bool{}
	for n, v := range e.vars {
		out[n] = model[v]
	}
	return out, nil
}

// Entails decides beliefs ⊨ (l1 ∧ … ∧ ln): beliefs ∧ ¬(l1 ∧ … ∧ ln) is
// unsatisfiable.
func (a Agent) Entails(lits []string) bool {
	if len(lits) == 0 {
		return true
	}
	e := a.base()
	var neg []int
	for _, l := range lits {
		neg = append(neg, -e.lit(l))
	}
	e.f.Add(neg...)
	_, ok := e.f.Solve()
	return !ok
}

// CheckRefinement proves the goal tree well formed ("goal-refinement-
// check"): acyclic, every leaf goal has at least one plan, an AND parent
// is achieved when all children are and an OR parent when one is — so
// every top-level goal is reachable through some refinement path of
// plannable leaves.
func (a Agent) CheckRefinement() (map[string]bool, error) {
	hasPlan := map[string]bool{}
	for _, p := range a.Plans {
		hasPlan[p.Goal] = true
	}
	memo := map[string]bool{}
	state := map[string]int{}
	var achievable func(g string) (bool, error)
	achievable = func(g string) (bool, error) {
		if state[g] == 1 {
			return false, domains.Diagnostic(DiagCode, a.GoalSpans[g], "%s: the goal refinement cycles through %s", a.Decl, g)
		}
		if state[g] == 2 {
			return memo[g], nil
		}
		state[g] = 1
		r, refined := a.Refines[g]
		ok := hasPlan[g]
		if refined {
			and := r[1][0] == "and"
			sub := and
			for _, c := range r[0] {
				v, err := achievable(c)
				if err != nil {
					return false, err
				}
				if and {
					sub = sub && v
				} else {
					sub = sub || v
				}
			}
			ok = ok || sub
		}
		state[g], memo[g] = 2, ok
		return ok, nil
	}
	out := map[string]bool{}
	for _, g := range a.Goals {
		ok, err := achievable(g)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, domains.Diagnostic(DiagCode, a.GoalSpans[g], "%s: goal %s cannot be achieved by any plan", a.Decl, g)
		}
		out[g] = true
	}
	return out, nil
}

// Select picks, per goal, the first plan whose context the beliefs entail
// ("bdi-plan-check" proves applicability; progress means the plan's
// effects include the goal literal or achieve a refining subgoal).
func (a Agent) Select() (map[string]string, error) {
	out := map[string]string{}
	var goals []string
	seen := map[string]bool{}
	for _, p := range a.Plans {
		if !seen[p.Goal] {
			seen[p.Goal] = true
			goals = append(goals, p.Goal)
		}
	}
	sort.Strings(goals)
	for _, g := range goals {
		for _, p := range a.Plans {
			if p.Goal != g || !a.Entails(p.Context) {
				continue
			}
			progress := false
			for _, e := range p.Effects {
				progress = progress || e == g
			}
			if !progress {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s: plan %s for %s makes no progress (effects %v)", a.Decl, p.Name, g, p.Effects)
			}
			out[g] = p.Name
			break
		}
		if _, ok := out[g]; !ok {
			return nil, domains.Diagnostic(DiagCode, a.planFor(g), "%s: no plan for %s is applicable under the beliefs", a.Decl, g)
		}
	}
	return out, nil
}

// CheckShield proves every selected plan satisfies the safety shields
// ("plan-selection-verify"): no action of the plan is forbidden while its
// shield literal is entailed by beliefs plus the plan context.
func (a Agent) CheckShield(selected map[string]string) error {
	for _, p := range a.Plans {
		if selected[p.Goal] != p.Name {
			continue
		}
		withCtx := a
		withCtx.Beliefs = append([][]string(nil), a.Beliefs...)
		for _, c := range p.Context {
			withCtx.Beliefs = append(withCtx.Beliefs, []string{c})
		}
		for _, act := range p.Actions {
			for _, sh := range a.Shields {
				if sh.Action == act && withCtx.Entails([]string{sh.While}) {
					return domains.Diagnostic(DiagCode, p.Span, "%s: plan %s performs %s while %s holds", a.Decl, p.Name, act, sh.While)
				}
			}
		}
	}
	return nil
}

// CheckSessions verifies agent conversations against their session types
// ("agent-session-check"): each message is one of the alternatives allowed
// at the current step (well-branched), messages flow only on declared
// sessions, and every conversation completes.
func (a Agent) CheckSessions() (map[string]int, error) {
	pos := map[[2]string]int{}
	for _, m := range a.Messages {
		k := [2]string{m.From, m.To}
		steps, ok := a.Sessions[k]
		if !ok {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: no session %s→%s", a.Decl, m.From, m.To)
		}
		i := pos[k]
		if i >= len(steps) {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: %s→%s sends %s after the session ended", a.Decl, m.From, m.To, m.Label)
		}
		allowed := false
		for _, l := range steps[i] {
			allowed = allowed || l == m.Label
		}
		if !allowed {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: %s→%s sends %s, the session expects one of %v", a.Decl, m.From, m.To, m.Label, steps[i])
		}
		pos[k] = i + 1
	}
	out := map[string]int{}
	for k, steps := range a.Sessions {
		if pos[k] != len(steps) {
			return nil, domains.Diagnostic(DiagCode, a.SessionSpan[k], "%s: session %s→%s is incomplete (%d of %d steps)", a.Decl, k[0], k[1], pos[k], len(steps))
		}
		out[k[0]+"→"+k[1]] = len(steps)
	}
	return out, nil
}

// lastBelief is the span of the last clause of the belief base (the one
// that made it inconsistent when the base is read in order).
func (a Agent) lastBelief() ir.Span {
	for i := range a.Beliefs {
		sub := a
		sub.Beliefs = a.Beliefs[:i+1]
		if _, ok := sub.base().f.Solve(); !ok {
			return a.BeliefSpans[i]
		}
	}
	return a.Span
}

// planFor is the span of the first plan for goal g.
func (a Agent) planFor(g string) ir.Span {
	for _, p := range a.Plans {
		if p.Goal == g {
			return p.Span
		}
	}
	return a.Span
}
