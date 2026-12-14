// Package dataflow implements the timely/differential dataflow passes of
// §25.5 over std::dataflow: progress tracking with pointstamps (Naiad,
// SOSP 2013), loop termination through feedback summaries, linear
// consumption of differential updates, and incremental-work grades. A
// program declares its operator graph and execution with `perform
// run(d)`, d a constant `Dataflow`.
package dataflow

import (
	"fmt"
	"sort"

	"hilang/internal/domains"
	"hilang/internal/domains/spec"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the dataflow passes.
const DiagCode = "domain-dataflow"

type Event struct {
	Kind string
	S    []string
	N    []int64
	Keys []string // Iteration: the changed keys
	Span ir.Span
}

type Graph struct {
	Decl     string
	Inputs   map[string][]string
	Feedback map[string]bool
	Events   []Event
	Span     ir.Span
}

var steps = map[string]string{"Message": "message", "Deliver": "deliver", "Notify": "notify", "Update": "update", "Take": "take", "Iteration": "iteration"}

func Extract(v *domains.View) ([]Graph, error) {
	var out []Graph
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Flow" || ev.Op != "run" || len(ev.Values) != 1 {
				continue
			}
			r := &spec.Reader{View: v, Code: DiagCode, Decl: t.Decl}
			d := ev.Values[0]
			g := Graph{Decl: t.Decl, Inputs: map[string][]string{}, Feedback: map[string]bool{}, Span: ev.Span}
			for _, op := range r.List(r.Field(d, "operators")) {
				name := r.Str(r.Field(op, "name"))
				g.Inputs[name] = r.Strings(r.Field(op, "inputs"))
				if r.Bool(r.Field(op, "feedback")) {
					g.Feedback[name] = true
				}
			}
			for _, st := range r.List(r.Field(d, "steps")) {
				kind, ok := steps[r.Ctor(st)]
				if !ok {
					r.Fail(st.Span, "unknown step %s", st)
					break
				}
				e := Event{Kind: kind, Span: st.Span}
				if e.Span == (ir.Span{}) {
					e.Span = ev.Span
				}
				for i, f := range st.Fields {
					switch {
					case kind == "iteration" && i == 1:
						e.Keys = r.Strings(f)
					case f.Kind == domains.VStr:
						e.S = append(e.S, f.Str)
					default:
						e.N = append(e.N, r.Int(f))
					}
				}
				g.Events = append(g.Events, e)
			}
			if err := r.Err(); err != nil {
				return nil, err
			}
			out = append(out, g)
		}
	}
	return out, nil
}

func (g Graph) fail(span ir.Span, format string, args ...any) error {
	if span == (ir.Span{}) {
		span = g.Span
	}
	return domains.Diagnostic(DiagCode, span, "%s: %s", g.Decl, fmt.Sprintf(format, args...))
}

// reach reports whether from could result in to: a path in the graph.
// The summary is the number of feedback operators on the cheapest path;
// a timestamp t at from can only produce timestamps ≥ t + summary at to.
func (g Graph) summaries() map[[2]string]int {
	out := map[string][]string{}
	for op, ins := range g.Inputs {
		for _, i := range ins {
			out[i] = append(out[i], op)
		}
	}
	var nodes []string
	for op := range g.Inputs {
		nodes = append(nodes, op)
	}
	sort.Strings(nodes)
	sum := map[[2]string]int{}
	for _, src := range nodes {
		// 0-1 BFS: entering a feedback operator costs 1. Track self-reachability
		// via non-empty paths separately so feedback-free self-loops are detected.
		dist := map[string]int{src: 0}
		selfDist := -1
		deque := []string{src}
		for len(deque) > 0 {
			x := deque[0]
			deque = deque[1:]
			for _, y := range out[x] {
				w := 0
				if g.Feedback[y] {
					w = 1
				}
				nd := dist[x] + w
				if y == src {
					if selfDist < 0 || nd < selfDist {
						selfDist = nd
					}
					continue
				}
				if d, ok := dist[y]; !ok || nd < d {
					dist[y] = nd
					if w == 0 {
						deque = append([]string{y}, deque...)
					} else {
						deque = append(deque, y)
					}
				}
			}
		}
		for dst, d := range dist {
			if dst != src {
				sum[[2]string{src, dst}] = d
			}
		}
		if selfDist >= 0 {
			sum[[2]string{src, src}] = selfDist
		}
	}
	return sum
}

// CheckProgress proves progress ("progress-verify"): every cycle passes
// through a feedback operator (its summary is ≥ 1, so timestamps strictly
// increase around loops and loops terminate once inputs stop), and every
// notification at epoch e is sound — no undelivered message at epoch
// e' ≤ e sits at an operator that could result in the notified one
// within e − e' feedback steps.
func (g Graph) CheckProgress() (int, error) {
	sum := g.summaries()
	for op := range g.Inputs {
		// A cycle through op: some input of op reachable from op.
		for _, in := range g.Inputs[op] {
			if d, ok := sum[[2]string{op, in}]; ok {
				w := d
				if g.Feedback[op] {
					w++
				}
				if w == 0 {
					return 0, g.fail(g.Span, "cycle through %s has no feedback operator", op)
				}
			}
		}
	}
	type stamp struct {
		at    string
		epoch int64
	}
	pending := map[stamp]int{}
	notified := 0
	for _, e := range g.Events {
		switch e.Kind {
		case "message":
			if len(e.S) < 2 || len(e.N) < 1 {
				return 0, g.fail(e.Span, "malformed message event")
			}
			if _, ok := g.Inputs[e.S[1]]; !ok {
				return 0, g.fail(e.Span, "message to unknown %s", e.S[1])
			}
			pending[stamp{e.S[1], e.N[0]}]++
		case "deliver":
			if len(e.S) < 1 || len(e.N) < 1 {
				return 0, g.fail(e.Span, "malformed deliver event")
			}
			k := stamp{e.S[0], e.N[0]}
			if pending[k] == 0 {
				return 0, g.fail(e.Span, "delivery at %s/%d without a message", e.S[0], e.N[0])
			}
			pending[k]--
		case "notify":
			if len(e.S) < 1 || len(e.N) < 1 {
				return 0, g.fail(e.Span, "malformed notify event")
			}
			for k, c := range pending {
				if c == 0 {
					continue
				}
				if k.at == e.S[0] && k.epoch <= e.N[0] {
					return 0, g.fail(e.Span, "%s notified of epoch %d while a message at %s/%d is still pending", e.S[0], e.N[0], k.at, k.epoch)
				}
				d, could := sum[[2]string{k.at, e.S[0]}]
				if could && k.epoch+int64(d) <= e.N[0] {
					return 0, g.fail(e.Span, "%s notified of epoch %d while a message at %s/%d can still reach it", e.S[0], e.N[0], k.at, k.epoch)
				}
			}
			notified++
		}
	}
	return notified, nil
}

// CheckLinear proves each differential update is consumed exactly once
// ("dataflow-linear-check").
func (g Graph) CheckLinear() (int, error) {
	type key struct {
		coll, k string
		epoch   int64
	}
	live := map[key]int{}
	at := map[key]ir.Span{}
	n := 0
	for _, e := range g.Events {
		switch e.Kind {
		case "update":
			if len(e.S) < 2 || len(e.N) < 2 {
				return 0, g.fail(e.Span, "malformed update event")
			}
			k := key{e.S[0], e.S[1], e.N[1]}
			live[k]++
			at[k] = e.Span
			n++
		case "take":
			if len(e.S) < 2 || len(e.N) < 1 {
				return 0, g.fail(e.Span, "malformed take event")
			}
			k := key{e.S[0], e.S[1], e.N[0]}
			if live[k] == 0 {
				return 0, g.fail(e.Span, "%s/%s@%d consumed without a pending update", k.coll, k.k, k.epoch)
			}
			live[k]--
		}
	}
	for _, k := range sortedKeys(live) {
		if live[k] > 0 {
			return 0, g.fail(at[k], "update %s/%s@%d never consumed", k.coll, k.k, k.epoch)
		}
	}
	return n, nil
}

func sortedKeys[K comparable](m map[K]int) []K {
	ks := make([]K, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Slice(ks, func(i, j int) bool { return fmt.Sprint(ks[i]) < fmt.Sprint(ks[j]) })
	return ks
}

// Grade computes saved work across iterations ("incremental-grade"):
// recomputing from scratch touches every key each iteration; incremental
// evaluation touches only changed keys.
func (g Graph) Grade() (map[string]int64, error) {
	var total, touched int64
	for _, e := range g.Events {
		if e.Kind != "iteration" {
			continue
		}
		if len(e.N) < 2 {
			return nil, g.fail(e.Span, "malformed iteration event")
		}
		changed := int64(len(e.Keys))
		if changed > e.N[1] {
			return nil, g.fail(e.Span, "iteration %d changes more keys than exist", e.N[0])
		}
		total += e.N[1]
		touched += changed
	}
	saved := int64(0)
	if total > 0 {
		saved = (total - touched) * 1000 / total
	}
	return map[string]int64{"scratch": total, "incremental": touched, "saved_permille": saved}, nil
}
