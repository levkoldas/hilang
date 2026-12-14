// Package p4 implements the programmable-switch passes of §28.4 over a
// P4 pipeline given as std::p4 data: parser termination and equivalence,
// match-action policy preservation, stateful register invariants and an
// end-to-end switch theorem with recirculation, all by exhaustive
// exploration of the finite packet space induced by the program's
// constants, and the compilation of the pipeline to P4₁₆ (v1model).
//
// Programs perform the std::p4 operation `install` with a typed Pipeline.
// Header field values are integers; the packet space gives each field the
// constants the pipeline mentions and one other value ("*").
package p4

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the switch passes.
const DiagCode = "domain-p4"

type State struct {
	Field   string
	Next    map[string]string
	Default string
}

type Table struct {
	Name, Field string
	Entries     map[string]string
	Default     string
	Span        ir.Span
}

type Policy struct {
	Field, Value, Decision string
	Span                   ir.Span
}

type Program struct {
	Decl        string
	Span        ir.Span // the pipeline
	Parsers     map[string]map[string]State
	ParserSpans map[string]ir.Span
	Tables      []Table
	Actions     map[string][]string
	ActionOrder []string
	Registers   map[string]int64
	Policies    []Policy
	Recirc      int
}

func spanOf(x domains.Value, at ir.Span) ir.Span {
	if x.Span != (ir.Span{}) {
		return x.Span
	}
	return at
}

// next is a parser successor: a state name, accept or reject.
func next(r typed.Reader, x domains.Value, at ir.Span) (string, error) {
	switch typed.Ctor(x) {
	case "Accept":
		return "accept", nil
	case "Reject":
		return "reject", nil
	case "Goto":
		return r.Str(x.Fields[0], at, "the next state")
	}
	return "", domains.Diagnostic(DiagCode, spanOf(x, at), "a parser successor is Goto, Accept or Reject, not %s", x)
}

// Extract reads every installed pipeline.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op != "install" || len(ev.Values) != 1 {
				continue
			}
			g, err := read(r, t.Decl, ev.Values[0], ev.Span)
			if err != nil {
				return nil, err
			}
			out = append(out, g)
		}
	}
	return out, nil
}

func read(r typed.Reader, decl string, x domains.Value, at ir.Span) (Program, error) {
	g := Program{Decl: decl, Span: spanOf(x, at), Parsers: map[string]map[string]State{}, ParserSpans: map[string]ir.Span{},
		Actions: map[string][]string{}, Registers: map[string]int64{}}
	list := func(v domains.Value, field string) ([]domains.Value, error) {
		f, err := r.Field(v, field, at)
		if err != nil {
			return nil, err
		}
		return r.List(f, at, field)
	}
	parsers, err := list(x, "parsers")
	if err != nil {
		return g, err
	}
	for _, pv := range parsers {
		name, err := r.StrField(pv, "name", at)
		if err != nil {
			return g, err
		}
		if _, dup := g.Parsers[name]; dup {
			return g, domains.Diagnostic(DiagCode, spanOf(pv, at), "%s: parser %s is declared twice", decl, name)
		}
		states := map[string]State{}
		svs, err := list(pv, "states")
		if err != nil {
			return g, err
		}
		for _, sv := range svs {
			sname, err := r.StrField(sv, "name", at)
			if err != nil {
				return g, err
			}
			st := State{Next: map[string]string{}}
			if st.Field, err = r.StrField(sv, "extract", at); err != nil {
				return g, err
			}
			trs, err := list(sv, "select")
			if err != nil {
				return g, err
			}
			for _, tr := range trs {
				val, err := r.IntField(tr, "value", at)
				if err != nil {
					return g, err
				}
				nv, err := r.Field(tr, "next", at)
				if err != nil {
					return g, err
				}
				if st.Next[strconv.FormatInt(val, 10)], err = next(r, nv, at); err != nil {
					return g, err
				}
			}
			ov, err := r.Field(sv, "otherwise", at)
			if err != nil {
				return g, err
			}
			if st.Default, err = next(r, ov, at); err != nil {
				return g, err
			}
			states[sname] = st
		}
		g.Parsers[name], g.ParserSpans[name] = states, spanOf(pv, at)
	}
	tables, err := list(x, "tables")
	if err != nil {
		return g, err
	}
	for _, tv := range tables {
		tb := Table{Entries: map[string]string{}, Span: spanOf(tv, at)}
		if tb.Name, err = r.StrField(tv, "name", at); err != nil {
			return g, err
		}
		if tb.Field, err = r.StrField(tv, "field", at); err != nil {
			return g, err
		}
		if tb.Default, err = r.StrField(tv, "otherwise", at); err != nil {
			return g, err
		}
		es, err := list(tv, "entries")
		if err != nil {
			return g, err
		}
		for _, e := range es {
			key, err := r.IntField(e, "key", at)
			if err != nil {
				return g, err
			}
			if tb.Entries[strconv.FormatInt(key, 10)], err = r.StrField(e, "action", at); err != nil {
				return g, err
			}
		}
		g.Tables = append(g.Tables, tb)
	}
	actions, err := list(x, "actions")
	if err != nil {
		return g, err
	}
	for _, av := range actions {
		name, err := r.StrField(av, "name", at)
		if err != nil {
			return g, err
		}
		body, err := list(av, "body")
		if err != nil {
			return g, err
		}
		var prims []string
		for _, p := range body {
			switch typed.Ctor(p) {
			case "SetField":
				f, err := r.Str(p.Fields[0], at, "the set field")
				if err != nil {
					return g, err
				}
				val, err := r.Int(p.Fields[1], at, "the set value")
				if err != nil {
					return g, err
				}
				prims = append(prims, fmt.Sprintf("set %s %d", f, val))
			case "Forward":
				port, err := r.Int(p.Fields[0], at, "the port")
				if err != nil {
					return g, err
				}
				prims = append(prims, fmt.Sprintf("fwd %d", port))
			case "Drop":
				prims = append(prims, "drop")
			case "Count":
				reg, err := r.Str(p.Fields[0], at, "the counted register")
				if err != nil {
					return g, err
				}
				prims = append(prims, "count "+reg)
			case "Recirculate":
				prims = append(prims, "recirc")
			case "NoOp":
				prims = append(prims, "nop")
			default:
				return g, domains.Diagnostic(DiagCode, spanOf(p, at), "%s: unknown primitive %s", decl, p)
			}
		}
		g.Actions[name] = prims
		g.ActionOrder = append(g.ActionOrder, name)
	}
	regs, err := list(x, "registers")
	if err != nil {
		return g, err
	}
	for _, rv := range regs {
		name, err := r.StrField(rv, "name", at)
		if err != nil {
			return g, err
		}
		if g.Registers[name], err = r.IntField(rv, "limit", at); err != nil {
			return g, err
		}
	}
	pols, err := list(x, "policies")
	if err != nil {
		return g, err
	}
	for _, pv := range pols {
		pol := Policy{Span: spanOf(pv, at)}
		if pol.Field, err = r.StrField(pv, "field", at); err != nil {
			return g, err
		}
		val, err := r.IntField(pv, "value", at)
		if err != nil {
			return g, err
		}
		pol.Value = strconv.FormatInt(val, 10)
		dv, err := r.Field(pv, "decision", at)
		if err != nil {
			return g, err
		}
		switch typed.Ctor(dv) {
		case "Dropped":
			pol.Decision = "drop"
		case "ForwardedTo":
			port, err := r.Int(dv.Fields[0], at, "the port")
			if err != nil {
				return g, err
			}
			pol.Decision = fmt.Sprintf("fwd %d", port)
		}
		g.Policies = append(g.Policies, pol)
	}
	rc, err := r.IntField(x, "recirculations", at)
	if err != nil {
		return g, err
	}
	g.Recirc = int(rc)
	return g, nil
}

// Packet assigns values to header fields; "*" is any other value.
type Packet map[string]string

// Parse runs a parser from "start" on a packet whose fields are read in
// sequence; returns accepted, extracted fields and steps. A parser that
// revisits a state without new input would loop: termination is checked
// separately.
func (g Program) Parse(parser string, pkt Packet) (bool, []string, error) {
	states := g.Parsers[parser]
	cur := "start"
	var fields []string
	for steps := 0; ; steps++ {
		if cur == "accept" {
			return true, fields, nil
		}
		if cur == "reject" {
			return false, fields, nil
		}
		st, ok := states[cur]
		if !ok {
			return false, nil, domains.Diagnostic(DiagCode, g.ParserSpans[parser], "%s: parser %s has no state %s", g.Decl, parser, cur)
		}
		if steps > len(states) {
			return false, nil, domains.Diagnostic(DiagCode, g.ParserSpans[parser], "%s: parser %s does not terminate", g.Decl, parser)
		}
		fields = append(fields, st.Field)
		v := pkt[st.Field]
		if nx, ok := st.Next[v]; ok {
			cur = nx
		} else {
			cur = st.Default
		}
	}
}

// CheckParserTermination proves termination ("p4-parse-verify"): the
// parse graph is acyclic (each state extracts a header, and a P4 parser
// without header stacks cannot extract one header twice), so every run
// ends within |states| steps. Found by DFS with colors.
func (g Program) CheckParserTermination(parser string) error {
	states := g.Parsers[parser]
	color := map[string]int{}
	var dfs func(s string) error
	dfs = func(s string) error {
		if s == "accept" || s == "reject" {
			return nil
		}
		st, ok := states[s]
		if !ok {
			return domains.Diagnostic(DiagCode, g.ParserSpans[parser], "%s: parser %s goes to missing state %s", g.Decl, parser, s)
		}
		color[s] = 1
		var next []string
		for _, n := range st.Next {
			next = append(next, n)
		}
		sort.Strings(next)
		next = append(next, st.Default)
		for _, n := range next {
			if color[n] == 1 {
				return domains.Diagnostic(DiagCode, g.ParserSpans[parser], "%s: parser %s loops through %s→%s", g.Decl, parser, s, n)
			}
			if color[n] == 0 {
				if err := dfs(n); err != nil {
					return err
				}
			}
		}
		color[s] = 2
		return nil
	}
	return dfs("start")
}

// domain returns, per field, the constants the program mentions plus "*"
// (a representative of all other values): the packet space that exhausts
// every distinguishable behaviour.
func (g Program) domain() map[string][]string {
	set := map[string]map[string]bool{}
	add := func(f, v string) {
		if set[f] == nil {
			set[f] = map[string]bool{"*": true}
		}
		set[f][v] = true
	}
	for _, ps := range g.Parsers {
		for _, st := range ps {
			add(st.Field, "*")
			for v := range st.Next {
				add(st.Field, v)
			}
		}
	}
	for _, tb := range g.Tables {
		add(tb.Field, "*")
		for v := range tb.Entries {
			add(tb.Field, v)
		}
	}
	for _, a := range g.Actions {
		for _, p := range a {
			if f := strings.Fields(p); len(f) == 3 && f[0] == "set" {
				add(f[1], f[2])
			}
		}
	}
	for _, p := range g.Policies {
		add(p.Field, p.Value)
	}
	out := map[string][]string{}
	for f, vs := range set {
		for v := range vs {
			out[f] = append(out[f], v)
		}
		sort.Strings(out[f])
	}
	return out
}

// Packets enumerates the finite packet space (bounded at 100 000).
func (g Program) Packets() ([]Packet, error) {
	dom := g.domain()
	var fields []string
	for f := range dom {
		fields = append(fields, f)
	}
	sort.Strings(fields)
	total := 1
	for _, f := range fields {
		total *= len(dom[f])
		if total > 100_000 {
			return nil, domains.Diagnostic(DiagCode, g.Span, "%s: the packet space exceeds 100000 packets", g.Decl)
		}
	}
	out := make([]Packet, 0, total)
	var rec func(i int, cur Packet)
	rec = func(i int, cur Packet) {
		if i == len(fields) {
			c := Packet{}
			for k, v := range cur {
				c[k] = v
			}
			out = append(out, c)
			return
		}
		for _, v := range dom[fields[i]] {
			cur[fields[i]] = v
			rec(i+1, cur)
		}
	}
	rec(0, Packet{})
	return out, nil
}

// ParsersEquivalent decides parser equivalence ("p4-parse-verify") on the
// exhaustive packet space: same accept/reject and same extracted fields.
func (g Program) ParsersEquivalent(a, b string) (int, error) {
	pkts, err := g.Packets()
	if err != nil {
		return 0, err
	}
	for _, p := range pkts {
		oka, fa, err := g.Parse(a, p)
		if err != nil {
			return 0, err
		}
		okb, fb, err := g.Parse(b, p)
		if err != nil {
			return 0, err
		}
		if oka != okb || (oka && strings.Join(fa, ",") != strings.Join(fb, ",")) {
			return 0, domains.Diagnostic(DiagCode, g.ParserSpans[b], "%s: parsers %s and %s differ on %v", g.Decl, a, b, p)
		}
	}
	return len(pkts), nil
}

// Result is the fate of a packet.
type Result struct {
	Decision string // drop, fwd N, or "" (no decision = drop)
	Passes   int
}

// Pipeline runs the match-action stages on a packet with register state,
// recirculating up to the bound.
func (g Program) Pipeline(pkt Packet, regs map[string]int64) (Result, error) {
	p := Packet{}
	for k, v := range pkt {
		p[k] = v
	}
	decision := ""
	for pass := 1; ; pass++ {
		recirc := false
		for _, tb := range g.Tables {
			a, ok := tb.Entries[p[tb.Field]]
			if !ok {
				a = tb.Default
			}
			prims, ok := g.Actions[a]
			if !ok {
				return Result{}, domains.Diagnostic(DiagCode, tb.Span, "%s: table %s uses unknown action %s", g.Decl, tb.Name, a)
			}
			for _, prim := range prims {
				f := strings.Fields(prim)
				switch {
				case len(f) == 3 && f[0] == "set":
					p[f[1]] = f[2]
				case len(f) == 2 && f[0] == "fwd":
					if decision != "drop" {
						decision = "fwd " + f[1]
					}
				case len(f) == 1 && f[0] == "drop":
					decision = "drop"
				case len(f) == 2 && f[0] == "count":
					lim, ok := g.Registers[f[1]]
					if !ok {
						return Result{}, domains.Diagnostic(DiagCode, tb.Span, "%s: action %s of table %s counts in unknown register %s", g.Decl, a, tb.Name, f[1])
					}
					if regs[f[1]] >= lim {
						decision = "drop"
					} else {
						regs[f[1]]++
					}
				case len(f) == 1 && f[0] == "recirc":
					recirc = true
				case len(f) == 1 && f[0] == "nop":
				default:
					return Result{}, domains.Diagnostic(DiagCode, tb.Span, "%s: unknown primitive %q", g.Decl, prim)
				}
			}
		}
		if !recirc || decision == "drop" {
			if decision == "" {
				decision = "drop"
			}
			return Result{decision, pass}, nil
		}
		if pass > g.Recirc {
			return Result{}, domains.Diagnostic(DiagCode, g.Span, "%s: packet %v recirculates more than %d times", g.Decl, pkt, g.Recirc)
		}
	}
}

func (g Program) checkPolicies(pkt Packet, r Result) error {
	for _, pol := range g.Policies {
		if pkt[pol.Field] == pol.Value && r.Decision != pol.Decision {
			return domains.Diagnostic(DiagCode, pol.Span, "%s: the packet %v ends %q, the policy requires %q", g.Decl, pkt, r.Decision, pol.Decision)
		}
	}
	return nil
}

// CheckPolicies proves every action preserves the policy invariants
// ("match-action-verify") over the exhaustive packet space with fresh
// registers.
func (g Program) CheckPolicies() (int, error) {
	pkts, err := g.Packets()
	if err != nil {
		return 0, err
	}
	for _, p := range pkts {
		r, err := g.Pipeline(p, map[string]int64{})
		if err != nil {
			return 0, err
		}
		if err := g.checkPolicies(p, r); err != nil {
			return 0, err
		}
	}
	return len(pkts), nil
}

// CheckStateful proves the multi-packet invariants ("stateful-packet-
// verify"): breadth-first search over the reachable register vectors, one
// packet of any kind per step, checking 0 ≤ r ≤ limit for every register
// and every policy for every packet in every reachable state, so a policy
// that holds on a fresh switch but fails once a counter fills is
// rejected.
func (g Program) CheckStateful() (int, error) {
	states, err := g.reachable()
	if err != nil {
		return 0, err
	}
	pkts, err := g.Packets()
	if err != nil {
		return 0, err
	}
	for _, regs := range states {
		for _, p := range pkts {
			m := make(map[string]int64, len(regs))
			for k, v := range regs {
				m[k] = v
			}
			r, err := g.Pipeline(p, m)
			if err != nil {
				return 0, err
			}
			if err := g.checkPolicies(p, r); err != nil {
				return 0, err
			}
		}
	}
	return len(states), nil
}

func (g Program) reachable() ([]map[string]int64, error) {
	pkts, err := g.Packets()
	if err != nil {
		return nil, err
	}
	var names []string
	for r := range g.Registers {
		names = append(names, r)
	}
	sort.Strings(names)
	key := func(m map[string]int64) string {
		var b strings.Builder
		for _, r := range names {
			fmt.Fprintf(&b, "%d,", m[r])
		}
		return b.String()
	}
	start := map[string]int64{}
	seen := map[string]bool{key(start): true}
	all := []map[string]int64{start}
	for i := 0; i < len(all); i++ {
		cur := all[i]
		for _, p := range pkts {
			next := map[string]int64{}
			for k, v := range cur {
				next[k] = v
			}
			if _, err := g.Pipeline(p, next); err != nil {
				return nil, err
			}
			for _, r := range names {
				if next[r] < 0 || next[r] > g.Registers[r] {
					return nil, domains.Diagnostic(DiagCode, g.Span, "%s: register %s reaches %d outside [0, %d]", g.Decl, r, next[r], g.Registers[r])
				}
			}
			if k := key(next); !seen[k] {
				seen[k] = true
				all = append(all, next)
			}
		}
	}
	return all, nil
}

// CheckSwitch composes the end-to-end theorem ("whole-switch-verify"):
// for every reachable register state and every packet, parsing terminates,
// rejected packets are dropped, accepted ones run the pipeline within the
// recirculation bound, and the final decision satisfies every policy.
func (g Program) CheckSwitch() (int, error) {
	var parsers []string
	for p := range g.Parsers {
		if err := g.CheckParserTermination(p); err != nil {
			return 0, err
		}
		parsers = append(parsers, p)
	}
	sort.Strings(parsers)
	states, err := g.reachable()
	if err != nil {
		return 0, err
	}
	pkts, err := g.Packets()
	if err != nil {
		return 0, err
	}
	checked := 0
	for _, regs := range states {
		for _, p := range pkts {
			accepted := true
			if len(parsers) > 0 {
				ok, _, err := g.Parse(parsers[0], p)
				if err != nil {
					return 0, err
				}
				accepted = ok
			}
			r := Result{Decision: "drop"}
			if accepted {
				m := map[string]int64{}
				for k, v := range regs {
					m[k] = v
				}
				if r, err = g.Pipeline(p, m); err != nil {
					return 0, err
				}
			}
			if err := g.checkPolicies(p, r); err != nil {
				return 0, err
			}
			checked++
		}
	}
	return checked, nil
}
