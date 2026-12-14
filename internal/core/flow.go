package core

import (
	"fmt"
	"strings"
)

// Information-flow control for `flow { x : L₁ ⇒ sink : L₂ }` contracts:
// parameter x carries label L₁, and the sink — `result`, or an effect
// operation `op`/`Effect.op` — may only receive information at or below
// L₂. Labels form the chain public ⊑ internal ⊑ secret ⊑ topsecret.
//
// The analysis is the security type system of Volpano, Smith & Irvine,
// "A Sound Type System for Secure Flow Analysis" (JCS 1996), in its
// inference form: the label of a term joins the labels of the variables
// it reads, and a program-counter label pc tracks implicit flows — inside
// a branch on a labelled condition or match scrutinee, results and
// performed operations carry the branch's label. Calls are summarized
// conservatively (the result may depend on every argument). The property
// is termination-insensitive noninterference. Linear in the term size.

var flowLevels = map[string]int{"public": 0, "internal": 1, "secret": 2, "topsecret": 3}

var flowNames = []string{"public", "internal", "secret", "topsecret"}

// FlowClause is one parsed flow contract.
type FlowClause struct {
	Source, SourceLabel, Sink, SinkLabel string
}

// parseFlowClause reads `x : secret ⇒ result : public`.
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
		if _, known := flowLevels[label]; !known {
			return "", "", fmt.Errorf("flow clause %q: unknown label %q (labels: %s)", text, label, strings.Join(flowNames, " ⊑ "))
		}
		return name, label, nil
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
		out = append(out, FlowClause{c.Values[0], c.Values[1], c.Values[2], c.Values[3]})
	}
	return out, nil
}

// checkFlow verifies a declaration's flow contracts.
func checkFlow(d *Decl) error {
	clauses, err := flowClauses(d)
	if err != nil || len(clauses) == 0 || d.Body == nil {
		return err
	}
	params := map[string]bool{}
	for _, b := range d.Params {
		params[b.Name] = true
	}
	env := map[string]int{}
	sinks := map[string]int{}
	for _, c := range clauses {
		if !params[c.Source] {
			return typeError(d.Span, "flow source %s is not a parameter of %s", c.Source, d.Name)
		}
		if l := flowLevels[c.SourceLabel]; l > env[c.Source] {
			env[c.Source] = l
		}
		if l, seen := sinks[c.Sink]; !seen || flowLevels[c.SinkLabel] < l {
			sinks[c.Sink] = flowLevels[c.SinkLabel]
		}
	}
	f := &flowCheck{decl: d, sinks: sinks}
	result, err := f.label(d.Body, env, 0)
	if err != nil {
		return err
	}
	if bound, ok := sinks["result"]; ok && result > bound {
		return typeError(d.Span, "flow violation in %s: the result is %s but its sink is %s", d.Name, flowNames[result], flowNames[bound])
	}
	return nil
}

type flowCheck struct {
	decl  *Decl
	sinks map[string]int
}

func joinLevel(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (f *flowCheck) label(t *Term, env map[string]int, pc int) (int, error) {
	if t == nil {
		return 0, nil
	}
	switch t.Kind {
	case KVar:
		return env[t.Name], nil
	case KLit, KUnit, KType, KCon, KPi, KSigma, KRefine, KProof, KAssume:
		return 0, nil
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		v, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return 0, err
		}
		inner := copyLevels(env)
		inner[t.Binds[0].Name] = v
		return f.label(t.Args[1], inner, pc)
	case KLam:
		inner := copyLevels(env)
		for _, b := range t.Binds {
			inner[b.Name] = 0
		}
		return f.joinArgs(t.Args, inner, pc)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		c, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return 0, err
		}
		inner := joinLevel(pc, c)
		a, err := f.label(t.Args[1], env, inner)
		if err != nil {
			return 0, err
		}
		b, err := f.label(t.Args[2], env, inner)
		if err != nil {
			return 0, err
		}
		return joinLevel(c, joinLevel(a, b)), nil
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		s, err := f.label(t.Args[0], env, pc)
		if err != nil {
			return 0, err
		}
		inner := joinLevel(pc, s)
		out := s
		for _, cs := range t.Cases {
			scope := copyLevels(env)
			for n := range patternNames(cs.Pattern) {
				scope[n] = s
			}
			l, err := f.label(cs.Body, scope, inner)
			if err != nil {
				return 0, err
			}
			out = joinLevel(out, l)
		}
		return out, nil
	case KPerform:
		l, err := f.joinArgs(t.Args, env, pc)
		if err != nil {
			return 0, err
		}
		l = joinLevel(l, pc)
		for sink, bound := range f.sinks {
			if op := OperationName(t.Name); (sink == t.Name || sink == op || strings.HasSuffix(sink, "."+op)) && l > bound {
				return 0, typeError(t.Span, "flow violation in %s: %s receives %s information but its sink is %s", f.decl.Name, t.Name, flowNames[l], flowNames[bound])
			}
		}
		return l, nil
	}
	l, err := f.joinArgs(t.Args, env, pc)
	if err != nil {
		return 0, err
	}
	for _, cs := range t.Cases {
		cl, err := f.label(cs.Body, env, pc)
		if err != nil {
			return 0, err
		}
		l = joinLevel(l, cl)
	}
	return l, nil
}

func (f *flowCheck) joinArgs(args []*Term, env map[string]int, pc int) (int, error) {
	out := 0
	for _, a := range args {
		l, err := f.label(a, env, pc)
		if err != nil {
			return 0, err
		}
		out = joinLevel(out, l)
	}
	return out, nil
}

func copyLevels(env map[string]int) map[string]int {
	out := make(map[string]int, len(env)+1)
	for k, v := range env {
		out[k] = v
	}
	return out
}
