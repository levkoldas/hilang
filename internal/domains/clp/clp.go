// Package clp implements the constraint-solving passes of §22.6 with a
// native CLP(FD) engine: interval domains, bounds-consistency propagation
// to a fixpoint (the AC-3 schema of Mackworth 1977 on linear and
// disequality constraints), first-fail labeling, branch and bound on an
// objective, and a bounded search grade. Problems are std::solve
// `Problem` values passed to `perform solve(p)`; a constant problem is
// solved at compile time and the operation replaced by its solution.
package clp

import (
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// Linear is Σ cᵢ·xᵢ  op  k with op one of = <= !=.
type Linear struct {
	Coef map[string]int64
	Op   string
	K    int64
}

// DiagCode is the diagnostic code of a rejected problem.
const DiagCode = "domain-clp"

type Problem struct {
	Decl      string
	Span      ir.Span
	Lo, Hi    map[string]int64
	Vars      []string
	Cons      []Linear
	Objective map[string]int64
	Budget    int
}

// Extract reads the problems of the program's `perform solve(p)`
// operations (std::solve), each with the perform it answers.
func Extract(v *domains.View) ([]Problem, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Problem
	for _, t := range v.Events("Solve") {
		for _, ev := range t.Events {
			if ev.Op != "solve" || len(ev.Values) != 1 {
				continue
			}
			pr, err := read(r, ev.Values[0], ev.Span)
			if err != nil {
				return nil, err
			}
			pr.Decl, pr.Span = t.Decl, ev.Span
			out = append(out, pr)
		}
	}
	return out, nil
}

func read(r typed.Reader, p domains.Value, span ir.Span) (Problem, error) {
	pr := Problem{Lo: map[string]int64{}, Hi: map[string]int64{}}
	field := func(name string) ([]domains.Value, error) {
		f, err := r.Field(p, name, span)
		if err != nil {
			return nil, err
		}
		return r.List(f, span, "a problem's "+name)
	}
	doms, err := field("domains")
	if err != nil {
		return pr, err
	}
	for _, d := range doms {
		name, err := r.StrField(d, "name", span)
		if err != nil {
			return pr, err
		}
		lo, err := r.IntField(d, "lo", span)
		if err != nil {
			return pr, err
		}
		hi, err := r.IntField(d, "hi", span)
		if err != nil {
			return pr, err
		}
		if lo > hi {
			return pr, domains.Diagnostic(DiagCode, span, "the domain of %s is the empty interval [%d, %d]", name, lo, hi)
		}
		if _, dup := pr.Lo[name]; dup {
			return pr, domains.Diagnostic(DiagCode, span, "%s has two domains", name)
		}
		pr.Lo[name], pr.Hi[name] = lo, hi
		pr.Vars = append(pr.Vars, name)
	}
	cons, err := field("constraints")
	if err != nil {
		return pr, err
	}
	for _, c := range cons {
		switch typed.Ctor(c) {
		case "Linear":
			coef, err := coefs(r, c.Fields[0], span)
			if err != nil {
				return pr, err
			}
			k, err := r.Int(c.Fields[2], span, "a constraint's bound")
			if err != nil {
				return pr, err
			}
			switch typed.Ctor(c.Fields[1]) {
			case "Equal":
				pr.Cons = append(pr.Cons, Linear{coef, "=", k})
			case "AtMost":
				pr.Cons = append(pr.Cons, Linear{coef, "<=", k})
			case "Below":
				pr.Cons = append(pr.Cons, Linear{coef, "<=", k - 1})
			case "Differ":
				pr.Cons = append(pr.Cons, Linear{coef, "!=", k})
			default:
				return pr, domains.Diagnostic(DiagCode, span, "%s is not a relation", c.Fields[1])
			}
		case "AllDifferent":
			vs, err := r.Strs(c.Fields[0], span, "the variables of AllDifferent")
			if err != nil {
				return pr, err
			}
			for i := range vs {
				for j := i + 1; j < len(vs); j++ {
					pr.Cons = append(pr.Cons, Linear{map[string]int64{vs[i]: 1, vs[j]: -1}, "!=", 0})
				}
			}
		default:
			return pr, domains.Diagnostic(DiagCode, span, "%s is not a constraint", c)
		}
	}
	obj, err := r.Field(p, "minimize", span)
	if err != nil {
		return pr, err
	}
	if typed.Ctor(obj) == "Cons" {
		if pr.Objective, err = coefs(r, obj, span); err != nil {
			return pr, err
		}
	}
	budget, err := r.IntField(p, "budget", span)
	if err != nil {
		return pr, err
	}
	if budget < 1 {
		return pr, domains.Diagnostic(DiagCode, span, "the search budget %d admits no search", budget)
	}
	pr.Budget = int(budget)
	for _, c := range pr.Cons {
		for x := range c.Coef {
			if _, ok := pr.Lo[x]; !ok {
				return pr, domains.Diagnostic(DiagCode, span, "%s has no domain", x)
			}
		}
	}
	for x := range pr.Objective {
		if _, ok := pr.Lo[x]; !ok {
			return pr, domains.Diagnostic(DiagCode, span, "the objective's %s has no domain", x)
		}
	}
	return pr, nil
}

func coefs(r typed.Reader, v domains.Value, span ir.Span) (map[string]int64, error) {
	items, err := r.List(v, span, "a linear sum")
	if err != nil {
		return nil, err
	}
	out := map[string]int64{}
	for _, it := range items {
		c, err := r.IntField(it, "coeff", span)
		if err != nil {
			return nil, err
		}
		x, err := r.StrField(it, "var", span)
		if err != nil {
			return nil, err
		}
		out[x] += c
	}
	return out, nil
}

type doms struct{ lo, hi map[string]int64 }

func (d doms) clone() doms {
	c := doms{map[string]int64{}, map[string]int64{}}
	for k, v := range d.lo {
		c.lo[k] = v
	}
	for k, v := range d.hi {
		c.hi[k] = v
	}
	return c
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

func ceilDiv(a, b int64) int64 { return -floorDiv(-a, b) }

// propagate narrows bounds until fixpoint; false on an empty domain.
// For Σ cᵢxᵢ ≤ k: cⱼxⱼ ≤ k − Σ_{i≠j} min(cᵢxᵢ). Equality is two
// inequalities. Disequality prunes only when the other side is fixed and
// the value sits on a bound.
func (pr Problem) propagate(d doms) bool {
	minTerm := func(c int64, v string) int64 {
		if c >= 0 {
			return c * d.lo[v]
		}
		return c * d.hi[v]
	}
	leq := func(coef map[string]int64, k int64) (bool, bool) {
		changed := false
		var sumMin int64
		for v, c := range coef {
			sumMin += minTerm(c, v)
		}
		if sumMin > k {
			return false, false
		}
		for v, c := range coef {
			if c == 0 {
				continue
			}
			rest := k - (sumMin - minTerm(c, v))
			if c > 0 {
				if nb := floorDiv(rest, c); nb < d.hi[v] {
					d.hi[v], changed = nb, true
				}
			} else {
				if nb := ceilDiv(rest, c); nb > d.lo[v] {
					d.lo[v], changed = nb, true
				}
			}
			if d.lo[v] > d.hi[v] {
				return false, false
			}
		}
		return true, changed
	}
	for {
		changed := false
		for _, con := range pr.Cons {
			switch con.Op {
			case "<=":
				ok, ch := leq(con.Coef, con.K)
				if !ok {
					return false
				}
				changed = changed || ch
			case "=":
				ok, ch := leq(con.Coef, con.K)
				if !ok {
					return false
				}
				neg := map[string]int64{}
				for v, c := range con.Coef {
					neg[v] = -c
				}
				ok2, ch2 := leq(neg, -con.K)
				if !ok2 {
					return false
				}
				changed = changed || ch || ch2
			case "!=":
				var free string
				var fixedSum int64
				nfree := 0
				for v, c := range con.Coef {
					if c == 0 {
						continue
					}
					if d.lo[v] == d.hi[v] {
						fixedSum += c * d.lo[v]
					} else {
						free = v
						nfree++
					}
				}
				if nfree == 0 && fixedSum == con.K {
					return false
				}
				if nfree == 1 {
					c := con.Coef[free]
					if (con.K-fixedSum)%c == 0 {
						bad := (con.K - fixedSum) / c
						if bad == d.lo[free] {
							d.lo[free]++
							changed = true
						} else if bad == d.hi[free] {
							d.hi[free]--
							changed = true
						}
						if d.lo[free] > d.hi[free] {
							return false
						}
					}
				}
			}
		}
		if !changed {
			return true
		}
	}
}

// Result of a search.
type Result struct {
	Assignment map[string]int64
	Nodes      int
	Objective  int64
	Optimal    bool
}

// Solve runs propagation + first-fail labeling (smallest domain first,
// values ascending); with an objective, branch and bound tightens an
// upper-bound constraint after each solution ("solve-lower").
func (pr Problem) Solve() (Result, error) {
	for _, c := range pr.Cons {
		for v := range c.Coef {
			if _, ok := pr.Lo[v]; !ok {
				return Result{}, domains.Diagnostic(DiagCode, pr.Span, "%s: %s has no domain", pr.Decl, v)
			}
		}
	}
	var best map[string]int64
	var bestObj int64
	nodes := 0
	exhausted := false
	vars := append([]string(nil), pr.Vars...)
	sort.Strings(vars)
	var search func(d doms, extra []Linear) bool
	search = func(d doms, extra []Linear) bool {
		nodes++
		if nodes > pr.Budget {
			exhausted = true
			return true
		}
		q := pr
		q.Cons = append(append([]Linear(nil), pr.Cons...), extra...)
		if !q.propagate(d) {
			return false
		}
		pick := ""
		for _, v := range vars {
			if d.lo[v] < d.hi[v] && (pick == "" || d.hi[v]-d.lo[v] < d.hi[pick]-d.lo[pick]) {
				pick = v
			}
		}
		if pick == "" {
			sol := map[string]int64{}
			for _, v := range vars {
				sol[v] = d.lo[v]
			}
			best = sol
			if pr.Objective != nil {
				bestObj = 0
				for v, c := range pr.Objective {
					bestObj += c * sol[v]
				}
				return false // keep searching for better solutions
			}
			return true
		}
		for x := d.lo[pick]; x <= d.hi[pick]; x++ {
			c := d.clone()
			c.lo[pick], c.hi[pick] = x, x
			ex := extra
			if pr.Objective != nil && best != nil {
				ex = append(append([]Linear(nil), extra...), Linear{pr.Objective, "<=", bestObj - 1})
			}
			if search(c, ex) {
				return true
			}
		}
		return false
	}
	search(doms{pr.Lo, pr.Hi}.clone(), nil)
	if best == nil {
		if exhausted {
			return Result{Nodes: nodes}, domains.Diagnostic(DiagCode, pr.Span, "%s: the search budget of %d nodes is exhausted", pr.Decl, pr.Budget)
		}
		return Result{Nodes: nodes}, domains.Diagnostic(DiagCode, pr.Span, "%s: the problem has no solution", pr.Decl)
	}
	for _, c := range pr.Cons {
		var sum int64
		for v, k := range c.Coef {
			sum += k * best[v]
		}
		ok := map[string]bool{"=": sum == c.K, "<=": sum <= c.K, "!=": sum != c.K}[c.Op]
		if !ok {
			return Result{}, domains.Diagnostic(DiagCode, pr.Span, "%s: the solution violates a constraint", pr.Decl)
		}
	}
	return Result{best, nodes, bestObj, pr.Objective != nil && !exhausted}, nil
}

// Lower replaces every constant `perform solve(p)` by the solution the
// engine found and checked against every constraint ("solve-lower"): the
// values of p's variables in the order of its domains. The operation's
// label leaves the rows once nothing performs it.
func Lower(v *domains.View, ps []Problem) (core.ModuleData, []map[string]any, error) {
	solutions := map[ir.Span][]int64{}
	var record []map[string]any
	for _, pr := range ps {
		res, err := pr.Solve()
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		vals := make([]int64, len(pr.Vars))
		for i, x := range pr.Vars {
			vals[i] = res.Assignment[x]
		}
		solutions[pr.Span] = vals
		record = append(record, map[string]any{"decl": pr.Decl, "solution": vals, "optimal": res.Optimal, "nodes": uint64(res.Nodes)})
	}
	md, _ := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		if t.Kind != core.KPerform || core.OperationName(t.Name) != "solve" || core.OperationEffect(t.Name) != "Solve" {
			return t
		}
		vals, ok := solutions[t.Span]
		if !ok {
			return t
		}
		return intList(vals, t)
	})
	performs := false
	for i := range md.Decls {
		typed.Walk(md.Decls[i].Body, func(t *core.Term) {
			performs = performs || t.Kind == core.KPerform && core.OperationEffect(t.Name) == "Solve"
		})
	}
	if !performs {
		for i := range md.Decls {
			for _, l := range md.Decls[i].Effect.Labels {
				if core.OperationEffect(l) == "Solve" {
					domains.ReplaceLabelInModule(&md, l, core.Row{})
				}
			}
		}
	}
	return md, record, nil
}

// intList is the list term of vals, typed as the perform it replaces.
func intList(vals []int64, at *core.Term) *core.Term {
	span := at.Span
	intT := &core.Term{Kind: core.KCon, Name: "Int", Span: span}
	t := &core.Term{Kind: core.KApp, Span: span, Type: at.Type, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Nil", Span: span}, intT}}
	for i := len(vals) - 1; i >= 0; i-- {
		lit := &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(vals[i]), Value: uint64(vals[i]), Type: intT, Span: span}
		t = &core.Term{Kind: core.KApp, Span: span, Type: at.Type, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Cons", Span: span}, intT, lit, t}}
	}
	return t
}
