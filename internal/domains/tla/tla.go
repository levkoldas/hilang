// Package tla implements the specification passes of §21.5 over typed
// TLA-style specifications written in HILANG: a state is a value of the
// module's data, the initial state a constant, the next-state relation a
// total function `step : State -> Nat -> State` (action k of the
// `actions` ones; an action that is not enabled returns its state, a
// stutter) and the invariant a total function `State -> Bool`:
//
//	perform model(init, step, actions, invariant)
//	perform refines(abstraction, codeStates)   abstraction : Code -> State
//	perform observed(states)                   a recorded run
//
// with codeStates and states lists (std::list). The functions are
// evaluated by the view's CORE evaluator, so the model checker explores
// exactly the states the HILANG functions compute.
//
//   - tla-model-check explores every reachable state breadth first and
//     rejects a violated invariant with the shortest counterexample trace;
//   - model-code-refine maps the implementation's recorded states through
//     the abstraction and requires each step to be an action or a
//     stutter of the specification, starting from its initial state;
//   - trace-validate checks a recorded run the same way.
package tla

import (
	"fmt"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the specification checks.
const DiagCode = "domain-tla"

// MaxStates bounds the explored state space.
const MaxStates = 1 << 16

// Spec is one specification with the runs to check against it.
type Spec struct {
	Decl      string
	Span      ir.Span
	Init      domains.Value
	Step      string
	Actions   int64
	Invariant string
	// Refines are the implementation's states mapped through the
	// abstraction; Observed the recorded runs.
	Refines  []Run
	Observed []Run
	view     *domains.View
}

// Run is a sequence of specification states.
type Run struct {
	States []domains.Value
	Span   ir.Span
}

func global(v domains.Value) (string, bool) { return v.Name, v.Kind == domains.VGlobal }

// List reads a std::list value.
func List(v domains.Value) ([]domains.Value, bool) {
	var out []domains.Value
	for {
		if v.Kind != domains.VCtor {
			return nil, false
		}
		switch {
		case strings.HasSuffix(v.Name, "Nil") && len(v.Fields) == 0:
			return out, true
		case strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2:
			out = append(out, v.Fields[0])
			v = v.Fields[1]
		default:
			return nil, false
		}
	}
}

// Extract reads the specifications of the view.
func Extract(v *domains.View) ([]Spec, error) {
	var out []Spec
	for _, t := range v.Traces {
		s := Spec{Decl: t.Decl, view: v}
		active := false
		for _, ev := range t.Events {
			vs := ev.Values
			switch ev.Op {
			case "model":
				step, ok1 := "", len(vs) == 4
				inv, ok2 := "", ok1
				if ok1 {
					step, ok1 = global(vs[1])
					inv, ok2 = global(vs[3])
				}
				if !ok1 || !ok2 || vs[0].Kind != domains.VCtor || (vs[2].Kind != domains.VNat && vs[2].Kind != domains.VInt) {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: model takes a constant initial state, the step function, the number of actions and the invariant", t.Decl)
				}
				s.Span, s.Init, s.Step, s.Actions, s.Invariant = ev.Span, vs[0], step, vs[2].Int, inv
			case "refines":
				abs, ok := "", len(vs) == 2
				var code []domains.Value
				if ok {
					abs, ok = global(vs[0])
				}
				if ok {
					code, ok = List(vs[1])
				}
				if !ok {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: refines takes the abstraction function and a constant list of implementation states", t.Decl)
				}
				run := Run{Span: ev.Span}
				for _, c := range code {
					st, ok := Apply(v, abs, c)
					if !ok {
						return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s does not map %s to a state", t.Decl, abs, Show(c))
					}
					run.States = append(run.States, st)
				}
				s.Refines = append(s.Refines, run)
			case "observed":
				states, ok := []domains.Value(nil), len(vs) == 1
				if ok {
					states, ok = List(vs[0])
				}
				if !ok {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: observed takes a constant list of states", t.Decl)
				}
				s.Observed = append(s.Observed, Run{States: states, Span: ev.Span})
			default:
				continue
			}
			active = true
		}
		if !active {
			continue
		}
		if s.Step == "" {
			return nil, domains.Diagnostic(DiagCode, t.Span, "%s: runs without a model", t.Decl)
		}
		out = append(out, s)
	}
	return out, nil
}

// term is the CORE term of a constant value.
func term(v domains.Value) *core.Term {
	switch v.Kind {
	case domains.VInt, domains.VNat:
		name := "int"
		if v.Kind == domains.VNat {
			name = "nat"
		}
		return &core.Term{Kind: core.KLit, Name: name, Text: strconv.FormatInt(v.Int, 10), Value: uint64(v.Int), Type: v.Type}
	case domains.VBool:
		return &core.Term{Kind: core.KLit, Name: "bool", Text: strconv.FormatBool(v.Bool), Type: v.Type}
	case domains.VStr:
		return &core.Term{Kind: core.KLit, Name: "string", Text: v.Str, Type: v.Type}
	case domains.VCtor:
		head := &core.Term{Kind: core.KVar, Name: v.Name}
		if len(v.Fields) == 0 {
			return head
		}
		args := []*core.Term{head}
		for _, f := range v.Fields {
			args = append(args, term(f))
		}
		return &core.Term{Kind: core.KApp, Args: args, Type: v.Type}
	}
	return v.Term
}

// Apply evaluates the global fn applied to constant arguments.
func Apply(v *domains.View, fn string, args ...domains.Value) (domains.Value, bool) {
	ts := []*core.Term{{Kind: core.KVar, Name: fn}}
	for _, a := range args {
		ts = append(ts, term(a))
	}
	return v.Eval(&core.Term{Kind: core.KApp, Args: ts})
}

// Show renders a constant value; equal constants render equally.
func Show(v domains.Value) string {
	switch v.Kind {
	case domains.VCtor:
		name := v.Name
		if i := strings.LastIndex(name, "::"); i >= 0 {
			name = name[i+2:]
		}
		if len(v.Fields) == 0 {
			return name
		}
		parts := []string{name}
		for _, f := range v.Fields {
			parts = append(parts, Show(f))
		}
		return "(" + strings.Join(parts, " ") + ")"
	case domains.VInt, domains.VNat:
		return strconv.FormatInt(v.Int, 10)
	case domains.VBool:
		return strconv.FormatBool(v.Bool)
	case domains.VStr:
		return strconv.Quote(v.Str)
	}
	return v.Kind.String()
}

func (s Spec) next(st domains.Value, k int64) (domains.Value, error) {
	n, ok := Apply(s.view, s.Step, st, domains.Value{Kind: domains.VNat, Int: k})
	if !ok || n.Kind != domains.VCtor {
		return domains.Value{}, domains.Diagnostic(DiagCode, s.Span, "%s: %s does not evaluate on %s with action %d", s.Decl, s.Step, Show(st), k)
	}
	return n, nil
}

func (s Spec) holds(st domains.Value) (bool, error) {
	b, ok := Apply(s.view, s.Invariant, st)
	if !ok || b.Kind != domains.VBool {
		return false, domains.Diagnostic(DiagCode, s.Span, "%s: %s does not evaluate on %s", s.Decl, s.Invariant, Show(st))
	}
	return b.Bool, nil
}

// Check explores every reachable state breadth first ("tla-model-check")
// and returns their number; a state violating the invariant is rejected
// at the model with the shortest trace reaching it.
func (s Spec) Check() (int, error) {
	type node struct {
		st     domains.Value
		parent int
		action int64
	}
	nodes := []node{{st: s.Init, parent: -1}}
	seen := map[string]bool{Show(s.Init): true}
	for i := 0; i < len(nodes); i++ {
		ok, err := s.holds(nodes[i].st)
		if err != nil {
			return 0, err
		}
		if !ok {
			var trace []string
			for j := i; j >= 0; j = nodes[j].parent {
				step := Show(nodes[j].st)
				if nodes[j].parent >= 0 {
					step = fmt.Sprintf("action %d → %s", nodes[j].action, step)
				}
				trace = append([]string{step}, trace...)
			}
			return 0, domains.Diagnostic(DiagCode, s.Span, "%s: invariant %s fails after %d steps: %s", s.Decl, s.Invariant, len(trace)-1, strings.Join(trace, ", "))
		}
		for k := range s.Actions {
			n, err := s.next(nodes[i].st, k)
			if err != nil {
				return 0, err
			}
			if key := Show(n); !seen[key] {
				if len(nodes) >= MaxStates {
					return 0, domains.Diagnostic(DiagCode, s.Span, "%s: more than %d reachable states", s.Decl, MaxStates)
				}
				seen[key] = true
				nodes = append(nodes, node{st: n, parent: i, action: k})
			}
		}
	}
	return len(nodes), nil
}

// validate requires a run to start in the initial state and every step
// to be an action or a stutter; it returns the action of each step (−1:
// stutter).
func (s Spec) validate(r Run) ([]int64, error) {
	if len(r.States) == 0 {
		return nil, nil
	}
	if Show(r.States[0]) != Show(s.Init) {
		return nil, domains.Diagnostic(DiagCode, r.Span, "%s: the run starts in %s, not the initial state %s", s.Decl, Show(r.States[0]), Show(s.Init))
	}
	var steps []int64
	for i := 1; i < len(r.States); i++ {
		from, to := Show(r.States[i-1]), Show(r.States[i])
		action := int64(-1)
		if from != to {
			for k := range s.Actions {
				n, err := s.next(r.States[i-1], k)
				if err != nil {
					return nil, err
				}
				if Show(n) == to {
					action = k
					break
				}
			}
			if action < 0 {
				return nil, domains.Diagnostic(DiagCode, r.Span, "%s: step %d from %s to %s is no action of the specification", s.Decl, i, from, to)
			}
		}
		steps = append(steps, action)
	}
	return steps, nil
}

// Refine checks every implementation run under its abstraction
// ("model-code-refine").
func (s Spec) Refine() ([][]int64, error) {
	var out [][]int64
	for _, r := range s.Refines {
		steps, err := s.validate(r)
		if err != nil {
			return nil, err
		}
		out = append(out, steps)
	}
	return out, nil
}

// ValidateTrace checks every recorded run ("trace-validate").
func (s Spec) ValidateTrace() ([][]int64, error) {
	var out [][]int64
	for _, r := range s.Observed {
		steps, err := s.validate(r)
		if err != nil {
			return nil, err
		}
		out = append(out, steps)
	}
	return out, nil
}
