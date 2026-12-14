package core

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/hash"
)

// Termination of total recursive functions.
//
// Every recursive call must make a well-founded measure decrease
// (Floyd's ranking functions; Lee, Jones & Ben-Amram's size-change
// principle, POPL 2001, for the structural case):
//
//   - A declared `decreases` metric m (or a tuple, compared
//     lexicographically) must, at each call site and under the call's path
//     condition — the branch conditions leading to it and the `requires`
//     contracts — be non-negative in every component before the call and
//     strictly decrease lexicographically. Non-negativity is what makes
//     descent on ℤ well-founded.
//   - Without a metric, a data-typed parameter decreases structurally when
//     every call passes a variable bound by a constructor pattern of a
//     match on that parameter (or on a value already known smaller); and
//     otherwise an Int or Nat parameter serves as the linear metric.
//
// Obligations are discharged by the kernel's arithmetic prover and their
// certificates replayed. Functions marked partial or performing div are
// exempt.

// Mutually recursive functions — a strongly connected component of the
// call graph, written in a `mutual … end` block — are checked together:
// each member gets a measure (its `decreases` metric, or a candidate
// chosen by search: a structural parameter, or an Int/Nat parameter), all
// structural or all linear, and every call between members must make the
// callee's measure, at the call's arguments, smaller than the caller's.
// Structural descent compares subterms across the block's types (a Tree's
// Forest is smaller than the Tree); linear descent is proved as above.
// Calls through a method of a known instance count as calls of the
// instance's method (structures.go).

// terminationResult records the admitted metric and its decrease proof.
type terminationResult struct {
	Metric *Term
	Proof  *Proof
}

// recCall is one call of a member of the recursive group with the facts
// that hold where it occurs.
type recCall struct {
	callee  *Decl
	args    []*Term
	conds   []string          // path condition formulas
	smaller map[string]string // variable → parameter it is a strict subterm of
}

// exemptFromTermination reports declarations without a termination
// obligation: non-functions, partial functions and those performing div.
func exemptFromTermination(d *Decl) bool {
	return d == nil || d.Body == nil || (d.Kind != "fn" && d.Kind != "research") || d.Effect.Contains("div") || d.isPartial()
}

func checkTermination(k *kenv, d *Decl, functions map[string]*Decl, source hash.Hash) (*terminationResult, error) {
	if exemptFromTermination(d) {
		return nil, nil
	}
	if group := recursionGroup(k, d, functions); len(group) > 1 {
		return mutualTermination(k, d, group, functions, source)
	}
	params := map[string]bool{}
	for _, b := range d.Params {
		params[b.Name] = true
	}
	inner := k
	for _, b := range d.Params {
		inner = inner.bind(b.Name, b.Type, b.Mult)
	}
	calls := recursiveCalls(inner, d.Body, map[string]*Decl{d.Name: d}, params, functions)
	if len(calls) == 0 {
		return nil, nil
	}
	// The parameters' refinements (Nat is non-negative) and the
	// preconditions hold at every call.
	assumptions := declContext(d).hyps
	structural := func(i int) bool {
		for _, c := range calls {
			if i >= len(c.args) || c.args[i].Kind != KVar || c.smaller[c.args[i].Name] != d.Params[i].Name {
				return false
			}
		}
		return true
	}
	if m := d.Metric; m != nil && m.Kind == KVar {
		// A metric naming an inductive parameter: structural descent.
		for i, b := range d.Params {
			if b.Name == m.Name && isInductive(k, b.Type) {
				if !structural(i) {
					return nil, typeError(d.Span, "termination of %s not proved: %s does not shrink structurally at every call", d.Name, b.Name)
				}
				return &terminationResult{Metric: m}, nil
			}
		}
	}
	metricOf := func(m *Term) func(*Decl) *Term { return func(*Decl) *Term { return m } }
	if d.Metric != nil {
		if err := linearDecrease(d, metricOf(d.Metric), calls, assumptions, source); err != nil {
			return nil, typeError(d.Span, "termination of %s not proved: %v", d.Name, err)
		}
		return &terminationResult{Metric: d.Metric, Proof: d.DecreaseProof}, nil
	}
	var reasons []string
	for i, b := range d.Params {
		if !isInductive(k, b.Type) {
			continue
		}
		if structural(i) {
			return &terminationResult{Metric: &Term{Kind: KVar, Name: b.Name}}, nil
		}
		reasons = append(reasons, fmt.Sprintf("%s does not shrink structurally at every call", b.Name))
	}
	// Candidate linear metrics: each integer parameter, then each
	// difference q − p of two of them (an index counting up to a bound).
	ints := intParams(d)
	var candidates []*Term
	for _, p := range ints {
		candidates = append(candidates, &Term{Kind: KVar, Name: p})
	}
	for _, q := range ints {
		for _, p := range ints {
			if p != q {
				candidates = append(candidates, &Term{Kind: KPrim, Name: "-", Args: []*Term{{Kind: KVar, Name: q}, {Kind: KVar, Name: p}}})
			}
		}
	}
	// An index counting up to an array's length: array_len a − i.
	for _, b := range d.Params {
		elem := ArrayElem(b.Type)
		if elem == nil {
			continue
		}
		length := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "array_len"}, elem, {Kind: KVar, Name: b.Name}}}
		for _, p := range ints {
			candidates = append(candidates, &Term{Kind: KPrim, Name: "-", Args: []*Term{length, {Kind: KVar, Name: p}}})
		}
	}
	for _, metric := range candidates {
		err := linearDecrease(d, metricOf(metric), calls, assumptions, source)
		if err == nil {
			return &terminationResult{Metric: metric}, nil
		}
		reasons = append(reasons, fmt.Sprintf("%s: %v", metric, err))
	}
	if len(reasons) == 0 {
		return nil, typeError(d.Span, "recursive function %s has no termination metric", d.Name)
	}
	return nil, typeError(d.Span, "termination of %s not proved: %s", d.Name, strings.Join(reasons, "; "))
}

func intParams(d *Decl) []string {
	var ints []string
	for _, b := range d.Params {
		if b.Type != nil && b.Type.Kind == KCon && (b.Type.Name == "Int" || b.Type.Name == "Nat") {
			ints = append(ints, b.Name)
		}
	}
	return ints
}

// recursionGroup is d's strongly connected component of the call graph
// of the functions with a termination obligation, in source order. An
// edge is a saturated call (a partial application runs nothing; an
// instance is the constructor applied to its methods' partial
// applications), or a reference to a function without parameters.
func recursionGroup(k *kenv, d *Decl, functions map[string]*Decl) []*Decl {
	edges := map[string][]string{}
	callees := func(f *Decl) []string {
		if out, ok := edges[f.Name]; ok {
			return out
		}
		seen := map[string]bool{}
		var out []string
		add := func(name string) {
			if g := functions[name]; g != nil && !exemptFromTermination(g) && !seen[name] {
				seen[name] = true
				out = append(out, name)
			}
		}
		var walk func(t *Term, bound map[string]bool)
		walk = func(t *Term, bound map[string]bool) {
			if t == nil {
				return
			}
			if t.Kind == KApp {
				if r, ok := projectInstance(k, functions, t); ok {
					walk(r, bound)
					return
				}
				if h := t.Args[0]; h.Kind == KVar && !bound[h.Name] {
					if g := functions[h.Name]; g != nil && len(t.Args)-1 >= len(g.Params) {
						add(h.Name)
					}
					for _, a := range t.Args[1:] {
						walk(a, bound)
					}
					return
				}
			}
			if t.Kind == KVar && !bound[t.Name] {
				if g := functions[t.Name]; g != nil && len(g.Params) == 0 {
					add(t.Name)
				}
			}
			inner := bound
			if len(t.Binds) > 0 {
				inner = maps.Clone(bound)
				for _, b := range t.Binds {
					inner[b.Name] = true
				}
			}
			for _, a := range t.Args {
				walk(a, inner)
			}
			for _, c := range t.Cases {
				ci := inner
				if names := patternNames(c.Pattern); len(names) > 0 {
					ci = maps.Clone(inner)
					maps.Copy(ci, names)
				}
				walk(c.Body, ci)
			}
		}
		bound := map[string]bool{}
		for _, b := range f.Params {
			bound[b.Name] = true
		}
		walk(f.Body, bound)
		edges[f.Name] = out
		return out
	}
	reach := func(from string) map[string]bool {
		seen := map[string]bool{}
		stack := []string{from}
		for len(stack) > 0 {
			n := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for _, m := range callees(functions[n]) {
				if !seen[m] {
					seen[m] = true
					stack = append(stack, m)
				}
			}
		}
		return seen
	}
	group := []*Decl{d}
	for name := range reach(d.Name) {
		if name != d.Name && reach(name)[d.Name] {
			group = append(group, functions[name])
		}
	}
	slices.SortFunc(group, func(a, b *Decl) int {
		if a.Span.Lo != b.Span.Lo {
			return int(a.Span.Lo) - int(b.Span.Lo)
		}
		return strings.Compare(a.Name, b.Name)
	})
	return group
}

// measure is a candidate termination measure of one member of a group.
type measure struct {
	structural bool
	pos        int   // structural: the parameter that shrinks
	metric     *Term // linear: the metric
}

func (m measure) String() string {
	if m.metric != nil {
		return m.metric.String()
	}
	return "structural"
}

const maxMeasureAssignments = 4096

// mutualTermination checks a group of mutually recursive functions: some
// assignment of measures must decrease at every call between members.
func mutualTermination(k *kenv, d *Decl, group []*Decl, functions map[string]*Decl, source hash.Hash) (*terminationResult, error) {
	members := map[string]*Decl{}
	var names []string
	for _, g := range group {
		members[g.Name] = g
		names = append(names, g.Name)
	}
	calls := make([][]recCall, len(group))
	hyps := make([][]string, len(group))
	cands := make([][]measure, len(group))
	for i, g := range group {
		params := map[string]bool{}
		inner := k
		for _, b := range g.Params {
			params[b.Name] = true
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
		calls[i] = recursiveCalls(inner, g.Body, members, params, functions)
		hyps[i] = declContext(g).hyps
		if m := g.Metric; m != nil {
			pos := slices.IndexFunc(g.Params, func(b *Binding) bool { return m.Kind == KVar && b.Name == m.Name && isInductive(k, b.Type) })
			if pos >= 0 {
				cands[i] = []measure{{structural: true, pos: pos, metric: m}}
			} else {
				cands[i] = []measure{{metric: m}}
			}
			continue
		}
		for j, b := range g.Params {
			if isInductive(k, b.Type) {
				cands[i] = append(cands[i], measure{structural: true, pos: j, metric: &Term{Kind: KVar, Name: b.Name}})
			}
		}
		for _, p := range intParams(g) {
			cands[i] = append(cands[i], measure{metric: &Term{Kind: KVar, Name: p}})
		}
		if len(cands[i]) == 0 {
			return nil, typeError(g.Span, "termination of the mutually recursive functions %s not proved: %s has no candidate measure (give it a decreases metric)",
				strings.Join(names, ", "), g.Name)
		}
	}
	choice := make([]int, len(group))
	var last error
	for tried := 0; tried < maxMeasureAssignments; tried++ {
		assign := make(map[string]measure, len(group))
		for i, g := range group {
			assign[g.Name] = cands[i][choice[i]]
		}
		err := checkAssignment(group, assign, calls, hyps, source)
		if err == nil {
			return &terminationResult{Metric: assign[d.Name].metric}, nil
		}
		last = err
		// Next assignment (odometer order).
		i := 0
		for ; i < len(choice); i++ {
			choice[i]++
			if choice[i] < len(cands[i]) {
				break
			}
			choice[i] = 0
		}
		if i == len(choice) {
			break
		}
	}
	return nil, typeError(d.Span, "termination of the mutually recursive functions %s not proved: no choice of measures decreases at every call between them (last tried: %v)",
		strings.Join(names, ", "), last)
}

// checkAssignment checks one assignment of measures to a group.
func checkAssignment(group []*Decl, assign map[string]measure, calls [][]recCall, hyps [][]string, source hash.Hash) error {
	structural := assign[group[0].Name].structural
	for _, g := range group {
		if assign[g.Name].structural != structural {
			return fmt.Errorf("the measures of %s and %s are not comparable (one structural, one linear)", group[0].Name, g.Name)
		}
	}
	for i, f := range group {
		mf := assign[f.Name]
		if structural {
			for _, c := range calls[i] {
				mg := assign[c.callee.Name]
				if mg.pos >= len(c.args) || c.args[mg.pos].Kind != KVar || c.smaller[c.args[mg.pos].Name] != f.Params[mf.pos].Name {
					return fmt.Errorf("the call of %s in %s does not pass a strict subterm of %s as %s", c.callee.Name, f.Name, f.Params[mf.pos].Name, c.callee.Params[mg.pos].Name)
				}
			}
			continue
		}
		metricOf := func(g *Decl) *Term { return assign[g.Name].metric }
		if err := linearDecrease(f, metricOf, calls[i], hyps[i], source); err != nil {
			return fmt.Errorf("in %s with measures %s: %w", f.Name, measureList(group, assign), err)
		}
	}
	return nil
}

func measureList(group []*Decl, assign map[string]measure) string {
	parts := make([]string, len(group))
	for i, g := range group {
		parts[i] = g.Name + " ↦ " + assign[g.Name].String()
	}
	return strings.Join(parts, ", ")
}

// linearDecrease proves the caller's (lexicographic) metric bounded and
// the callee's metric, at each call's arguments, lexicographically
// smaller.
func linearDecrease(d *Decl, metricOf func(*Decl) *Term, calls []recCall, assumptions []string, source hash.Hash) error {
	metric := metricOf(d)
	parts := []*Term{metric}
	if metric.Kind == KProd {
		parts = metric.Args
	}
	before := make([]string, len(parts))
	for i, p := range parts {
		l := midLin(p)
		if l == nil {
			return fmt.Errorf("metric %s is not linear arithmetic", p)
		}
		before[i] = l.String()
	}
	for _, c := range calls {
		cm := metricOf(c.callee)
		cparts := []*Term{cm}
		if cm.Kind == KProd {
			cparts = cm.Args
		}
		if len(cparts) != len(parts) {
			return fmt.Errorf("the metrics of %s and %s have different lengths", d.Name, c.callee.Name)
		}
		after := make([]string, len(parts))
		for i, p := range cparts {
			e := cloneTerm(p)
			for j, b := range c.callee.Params {
				if j < len(c.args) {
					e = substTerm(e, b.Name, c.args[j])
				}
			}
			l := midLin(e)
			if l == nil {
				return fmt.Errorf("recursive call argument is not linear arithmetic")
			}
			after[i] = l.String()
		}
		facts := append(append([]string(nil), assumptions...), c.conds...)
		var goals []string
		for i := range parts {
			goals = append(goals, "0 ≤ "+before[i])
		}
		var lex []string
		for i := range parts {
			var conj []string
			for j := 0; j < i; j++ {
				conj = append(conj, after[j]+" = "+before[j])
			}
			conj = append(conj, after[i]+" < "+before[i])
			lex = append(lex, "("+strings.Join(conj, " ∧ ")+")")
		}
		goals = append(goals, strings.Join(lex, " ∨ "))
		for _, g := range goals {
			f, err := decodeFormula(g)
			if err != nil {
				return err
			}
			if g, err = canonText(f); err != nil {
				return err
			}
			if _, _, err := certify(g, facts, nil, source); err != nil {
				return fmt.Errorf("the call %s does not decrease %s: %s fails: %w", c, metric, g, err)
			}
		}
	}
	return nil
}

func (c recCall) String() string {
	parts := []string{c.callee.Name}
	for _, a := range c.args {
		parts = append(parts, a.String())
	}
	return strings.Join(parts, " ")
}

// recursiveCalls collects the calls of the members with their path
// conditions and the structural-subterm facts in force. A method call of
// a known instance is the call of the instance's method.
func recursiveCalls(k *kenv, t *Term, members map[string]*Decl, params map[string]bool, defs map[string]*Decl) []recCall {
	var calls []recCall
	var walk func(k *kenv, x *Term, conds []string, smaller map[string]string)
	walk = func(k *kenv, x *Term, conds []string, smaller map[string]string) {
		if x == nil {
			return
		}
		if x.Kind == KApp {
			if r, ok := projectInstance(k, defs, x); ok {
				walk(k, r, conds, smaller)
				return
			}
		}
		switch {
		case x.Kind == KApp && len(x.Args) > 0 && x.Args[0].Kind == KVar && members[x.Args[0].Name] != nil && !hasLocal(k, x.Args[0].Name):
			calls = append(calls, recCall{callee: members[x.Args[0].Name], args: x.Args[1:], conds: conds, smaller: smaller})
			for _, a := range x.Args[1:] {
				walk(k, a, conds, smaller)
			}
			return
		case x.Kind == KIf && len(x.Args) == 3:
			walk(k, x.Args[0], conds, smaller)
			if f, ok := midCond(x.Args[0]); ok {
				walk(k, x.Args[1], append(append([]string(nil), conds...), f), smaller)
				walk(k, x.Args[2], append(append([]string(nil), conds...), "¬("+f+")"), smaller)
			} else {
				walk(k, x.Args[1], conds, smaller)
				walk(k, x.Args[2], conds, smaller)
			}
			return
		case x.Kind == KLet && len(x.Args) == 2 && len(x.Binds) > 0:
			walk(k, x.Args[0], conds, smaller)
			inner, err := bindLet(k, x)
			if err != nil {
				inner = k.bind(x.Binds[0].Name, x.Binds[0].Type, x.Binds[0].Mult)
			}
			walk(inner, x.Args[1], conds, smaller)
			return
		case x.Kind == KMatch && len(x.Args) > 0:
			walk(k, x.Args[0], conds, smaller)
			root := ""
			if s := x.Args[0]; s.Kind == KVar {
				if params[s.Name] {
					root = s.Name
				} else {
					root = smaller[s.Name]
				}
			}
			scrutTy, tyErr := infer(k, x.Args[0])
			for _, c := range x.Cases {
				inner := smaller
				if root != "" && c.Pattern != nil && c.Pattern.Kind == PatCtor {
					inner = make(map[string]string, len(smaller)+2)
					for k, v := range smaller {
						inner[k] = v
					}
					for v := range patternNames(c.Pattern) {
						inner[v] = root
					}
				}
				ck, armConds := k, conds
				if tyErr == nil && c.Pattern != nil && c.Pattern.Kind == PatCtor && k.ctorInfo[c.Pattern.Name] != nil {
					// The index equations of the arm hold at its calls.
					info, err := ctorCase(k, unwrapComputation(scrutTy), c.Pattern)
					if err != nil || info.absurd {
						continue
					}
					ck = caseContext(k, info)
					armConds = append([]string(nil), conds...)
					for _, d := range info.defs {
						if l := termToLin(d.value); l != nil && isIntType(d.typ) {
							armConds = append(armConds, d.name+" = "+l.String())
						}
					}
					for _, f := range info.facts {
						if text, err := canonText(f); err == nil {
							armConds = append(armConds, text)
						}
					}
					for _, b := range info.binds {
						if isNatType(b.typ) && b.name != "_" {
							armConds = append(armConds, b.name+" ≥ 0")
						}
					}
				} else if tyErr == nil {
					if ctx, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), x.Args[0]); err == nil && !absurd {
						ck = ctx
					}
				}
				walk(ck, c.Body, armConds, inner)
			}
			return
		}
		for _, a := range x.Args {
			walk(k, a, conds, smaller)
		}
		for _, c := range x.Cases {
			walk(k, c.Body, conds, smaller)
		}
	}
	walk(k, t, nil, map[string]string{})
	return calls
}

// isInductive reports whether t is a declared inductive family's type.
func isInductive(k *kenv, t *Term) bool {
	t = whnfType(k, unwrapComputation(t))
	return t != nil && t.Kind == KCon && k.data[t.Name] != nil
}

// termToLin lowers simple arithmetic CORE terms to affine expressions.
func termToLin(t *Term) *LinExpr {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KLit:
		n, err := strconv.ParseInt(t.Text, 0, 64)
		if err != nil {
			// A wire term can contain a scanned prefix rather than a
			// complete integer token. Keep the original scanner's result.
			if _, err := fmt.Sscan(t.Text, &n); err != nil {
				n = 0
			}
		}
		return &LinExpr{Const: n}
	case KVar:
		return &LinExpr{Coeff: map[string]int64{t.Name: 1}}
	case KPrim:
		if len(t.Args) == 2 {
			a, b := termToLin(t.Args[0]), termToLin(t.Args[1])
			if a == nil || b == nil {
				return nil
			}
			switch t.Name {
			case "add", "+":
				if addLinChecked(a, b, 1) != nil {
					return nil
				}
				return a
			case "sub", "-":
				if addLinChecked(a, b, -1) != nil {
					return nil
				}
				return a
			case "*", "mul":
				p, err := mulLin(a, b)
				if err != nil {
					return nil
				}
				return p
			}
		}
	}
	return nil
}
