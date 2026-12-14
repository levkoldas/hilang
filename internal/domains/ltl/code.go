package ltl

import (
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// The absorbing verdict states of generated monitors; every inconclusive
// state is numbered from 0.
const (
	ViolatedState  = -1
	SatisfiedState = -2
)

// Numbering numbers the monitor's states for its code: the violation and
// satisfaction verdicts are ViolatedState and SatisfiedState, the
// inconclusive states are 0, 1, … with the initial state first.
func (m Monitor) Numbering() map[string]int64 {
	out := make(map[string]int64, len(m.States))
	next := int64(0)
	number := func(s string) {
		if _, done := out[s]; done {
			return
		}
		switch m.Verdict[s] {
		case "false":
			out[s] = ViolatedState
		case "true":
			out[s] = SatisfiedState
		default:
			out[s] = next
			next++
		}
	}
	number(m.Initial)
	for _, s := range m.States {
		number(s)
	}
	return out
}

// Code is the monitor of property name as a total CORE function
// ("ltl-monitor-gen") over the states of Numbering:
//
//	name_monitor (s : Int) (e : Events) : Int
//
// returns the successor of state s on event e. A run starts in the initial
// state's number (0 unless no event can change the verdict); its verdict
// is read off the state: ViolatedState, SatisfiedState, or inconclusive
// for every state ≥ 0. Every term carries its type and the span of the
// property's formula; the kernel re-admits the module the function is
// added to.
func (m Monitor) Code(name string, events *core.Decl, span ir.Span) core.Decl {
	number := m.Numbering()
	var states []string // the inconclusive states by number
	for _, s := range m.States {
		if n := number[s]; n >= 0 {
			states = append(states, s)
		}
	}
	slices.SortFunc(states, func(a, b string) int { return int(number[a] - number[b]) })
	decided := len(states) < len(m.States)
	g := gen{span: span}
	evType := &core.Term{Kind: core.KCon, Name: events.Name, Span: span}
	cases := make([]*core.Case, 0, len(events.Ctors))
	for _, c := range events.Ctors {
		var body *core.Term
		if len(states) == 0 {
			// No inconclusive state: the verdict is decided.
			body = g.v("s", g.intType())
		} else {
			next := make([]int64, len(states))
			for i, s := range states {
				next[i] = number[m.Delta[s][c.Name]]
			}
			body = g.table("s", next)
			if decided {
				// Verdict states are absorbing.
				neg := &core.Term{Kind: core.KPrim, Name: "<", Span: span, Type: g.boolType(),
					Args: []*core.Term{g.v("s", g.intType()), g.lit(0)}}
				body = &core.Term{Kind: core.KIf, Span: span, Type: g.intType(), Args: []*core.Term{neg, g.v("s", g.intType()), body}}
			}
		}
		cases = append(cases, &core.Case{Pattern: &core.Pattern{Kind: core.PatCtor, Name: c.Name, Span: span}, Body: body, Span: span})
	}
	param := func(n string, t *core.Term) *core.Binding {
		return &core.Binding{Name: n, Mult: ir.Unrestricted, Type: t, Span: span}
	}
	return core.Decl{
		Kind: "fn", Name: name + "_monitor", Modifiers: []string{"total"},
		Params: []*core.Binding{param("s", g.intType()), param("e", evType)}, Result: g.intType(), Span: span,
		Body: &core.Term{Kind: core.KMatch, Span: span, Type: g.intType(), Args: []*core.Term{g.v("e", evType)}, Cases: cases},
	}
}

// ShieldCode is the safety shield of property name as a total CORE
// function ("shield-gen") over the states of Numbering:
//
//	name_shield (s : Int) (e : Events) : Bool
//
// is false exactly when event e in monitor state s makes the property
// irrevocably false, so a runtime that consults it before each event never
// violates the property; every other event, and every event in a verdict
// state, is allowed. The kernel re-admits the module the function is added
// to.
func (m Monitor) ShieldCode(name string, events *core.Decl, span ir.Span) core.Decl {
	number := m.Numbering()
	g := gen{span: span}
	evType := &core.Term{Kind: core.KCon, Name: events.Name, Span: span}
	cases := make([]*core.Case, 0, len(events.Ctors))
	for _, c := range events.Ctors {
		var blocked []int64
		for _, st := range m.States {
			if m.Verdict[st] == "?" && m.Verdict[m.Delta[st][c.Name]] == "false" {
				blocked = append(blocked, number[st])
			}
		}
		slices.Sort(blocked)
		body := g.boolLit(true)
		for i := len(blocked) - 1; i >= 0; i-- {
			cond := &core.Term{Kind: core.KPrim, Name: "=", Span: span, Type: g.boolType(),
				Args: []*core.Term{g.v("s", g.intType()), g.lit(blocked[i])}}
			body = &core.Term{Kind: core.KIf, Span: span, Type: g.boolType(), Args: []*core.Term{cond, g.boolLit(false), body}}
		}
		cases = append(cases, &core.Case{Pattern: &core.Pattern{Kind: core.PatCtor, Name: c.Name, Span: span}, Body: body, Span: span})
	}
	param := func(n string, t *core.Term) *core.Binding {
		return &core.Binding{Name: n, Mult: ir.Unrestricted, Type: t, Span: span}
	}
	return core.Decl{
		Kind: "fn", Name: name + "_shield", Modifiers: []string{"total"},
		Params: []*core.Binding{param("s", g.intType()), param("e", evType)}, Result: g.boolType(), Span: span,
		Body: &core.Term{Kind: core.KMatch, Span: span, Type: g.boolType(), Args: []*core.Term{g.v("e", evType)}, Cases: cases},
	}
}

type gen struct{ span ir.Span }

func (g gen) intType() *core.Term { return &core.Term{Kind: core.KCon, Name: "Int", Span: g.span} }

func (g gen) boolType() *core.Term { return &core.Term{Kind: core.KCon, Name: "Bool", Span: g.span} }

func (g gen) v(name string, t *core.Term) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: t, Span: g.span}
}

func (g gen) boolLit(b bool) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "bool", Text: strconv.FormatBool(b), Type: g.boolType(), Span: g.span}
}

func (g gen) lit(n int64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10), Value: uint64(n), Type: g.intType(), Span: g.span}
}

// table is the lookup out[s] for s in [0, len(out)): one comparison per
// entry whose value is not the most frequent one, which is the final
// else.
func (g gen) table(s string, out []int64) *core.Term {
	counts := map[int64]int{}
	for _, x := range out {
		counts[x]++
	}
	common := out[0]
	for _, x := range out {
		if counts[x] > counts[common] || counts[x] == counts[common] && x < common {
			common = x
		}
	}
	body := g.lit(common)
	for i := len(out) - 1; i >= 0; i-- {
		if out[i] == common {
			continue
		}
		cond := &core.Term{Kind: core.KPrim, Name: "=", Span: g.span, Type: g.boolType(),
			Args: []*core.Term{g.v(s, g.intType()), g.lit(int64(i))}}
		body = &core.Term{Kind: core.KIf, Span: g.span, Type: g.intType(), Args: []*core.Term{cond, g.lit(out[i]), body}}
	}
	return body
}

// Identifier reports whether name can name generated functions.
func Identifier(name string) bool {
	if name == "" {
		return false
	}
	return !slices.ContainsFunc([]rune(name), func(r rune) bool {
		return !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9')
	}) && (name[0] < '0' || name[0] > '9')
}
