package core

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/hash"
)

// Termination of total recursive functions: the kernel's check of a
// termination certificate. The certificate is each function's measure,
// its `decreases` metric — written in the source, or found by the
// untrusted search (termsearch.go) and recorded by the elaborator.
//
// Every recursive call must make the measure decrease in a well-founded
// order (Floyd's ranking functions; Lee, Jones & Ben-Amram's size-change
// principle, POPL 2001, for the structural case):
//
//   - A linear metric m (or a tuple, compared lexicographically) must, at
//     each call site and under the call's path condition — the branch
//     conditions leading to it and the `requires` contracts — be
//     non-negative in every component before the call and strictly
//     decrease lexicographically. Non-negativity is what makes descent on
//     ℤ well-founded.
//   - A metric naming a data-typed (or array) parameter decreases
//     structurally when every call passes a variable bound by a
//     constructor pattern of a match on that parameter (or on a value
//     already known smaller).
//   - Structural descent reaches through nested occurrences (nested.go):
//     a List (Rose a) bound in a Rose is smaller than it, and an array
//     element `array_get xs i` is a strict subterm of xs — and of what xs
//     is a subterm of — given the obligation 0 ≤ i < array_len xs at the
//     call. A structural metric may break ties with a linear one
//     (`decreases (xs, array_len xs - i)`): a call that passes the
//     structural parameter itself must decrease the linear metric, which
//     orders the calls lexicographically by (structural size, metric), a
//     well-founded order.
//
// Obligations are discharged by the kernel's arithmetic prover and their
// certificates replayed. Functions marked partial or performing div are
// exempt.
//
// Mutually recursive functions — a strongly connected component of the
// call graph, written in a `mutual … end` block — are checked together:
// their measures are all structural or all linear, and every call between
// members must make the callee's measure, at the call's arguments,
// smaller than the caller's. Structural descent compares subterms across
// the block's types (a Tree's Forest is smaller than the Tree); linear
// descent is proved as above. Calls through a method of a known instance
// count as calls of the instance's method (structures.go).

// terminationResult records the admitted metric.
type terminationResult struct {
	Metric *Term
}

// recCall is one call of a member of the recursive group with the facts
// that hold where it occurs.
type recCall struct {
	callee  *Decl
	args    []*Term
	conds   []string                // path condition formulas
	smaller map[string]string       // variable → parameter it is a strict subterm of
	guards  map[string][]obligation // what a variable's being smaller relies on
}

// obligation is a fact a structural descent through an array relies on:
// an element's index is in bounds, under the path condition where the
// element is taken.
type obligation struct {
	goal  string
	conds []string
}

// exemptFromTermination reports declarations without a termination
// obligation: non-functions, partial functions and those performing div.
func exemptFromTermination(d *Decl) bool {
	return d == nil || d.Body == nil || d.Kind != "fn" || d.Effect.Contains("div") || d.isPartial()
}

func checkTermination(k *kenv, d *Decl, functions *track.Table[*Decl], source hash.Hash, dp *decreaseProofs) (*terminationResult, error) {
	// `total` promises termination; `div` in the row and `partial` declare
	// that the function may not terminate. The two cannot both hold.
	if d != nil && slices.Contains(d.Modifiers, "total") {
		switch {
		case d.Effect.Contains("div"):
			return nil, typeError(d.Span, "%s is declared total but its effect row has div: a total function terminates", d.Name)
		case d.isPartial():
			return nil, typeError(d.Span, "%s is declared both total and partial", d.Name)
		}
	}
	if exemptFromTermination(d) {
		if dp.scripted(d) {
			return nil, typeError(d.Span, "decreasing_by of %s proves nothing: %s has no termination obligation", d.Name, d.Name)
		}
		return nil, nil
	}
	group := recursionGroup(k, d, functions)
	calls, ctxs := groupCalls(k, group, functions)
	if len(group) == 1 && len(calls[0]) == 0 {
		return nil, dp.unused(d, "makes no recursive call")
	}
	assign := make(map[string]measure, len(group))
	for _, g := range group {
		if g.Metric == nil {
			// No certificate: certification proposes and records one
			// (dp.propose), checked below like any other; admission
			// rejects the function.
			if dp == nil || dp.propose == nil {
				return nil, typeError(g.Span, "termination of %s not proved: the module records no measure for it", g.Name)
			}
			var err error
			if assign, err = dp.propose(k, d, group, calls, ctxs, source, dp); err != nil {
				return nil, err
			}
			break
		}
		assign[g.Name] = certifiedMeasure(k, g)
	}
	proved, err := checkAssignment(group, assign, calls, ctxs, source, dp)
	m := assign[d.Name]
	switch {
	case err != nil && len(group) > 1:
		names := make([]string, len(group))
		for i, g := range group {
			names[i] = g.Name
		}
		return nil, typeError(d.Span, "termination of the mutually recursive functions %s not proved: %v", strings.Join(names, ", "), err)
	case err != nil && m.structural && m.lex == nil && strings.HasPrefix(err.Error(), "the call of"):
		return nil, typeError(d.Span, "termination of %s not proved: %s does not shrink structurally at every call (%v)", d.Name, d.Params[m.pos].Name, err)
	case err != nil:
		return nil, typeError(d.Span, "termination of %s not proved: %v", d.Name, err)
	}
	if m.structural {
		for _, g := range group {
			if err := dp.unused(g, "descends structurally"); err != nil && !proved[g.Name] {
				return nil, err
			}
		}
	}
	return &terminationResult{Metric: m.metric}, nil
}

// groupCalls collects the calls between the members of a recursion group
// in each member's body, with each member's context.
func groupCalls(k *kenv, group []*Decl, functions *track.Table[*Decl]) ([][]recCall, []*pctx) {
	members := make(map[string]*Decl, len(group))
	for _, g := range group {
		members[g.Name] = g
	}
	calls := make([][]recCall, len(group))
	ctxs := make([]*pctx, len(group))
	for i, g := range group {
		params := map[string]bool{}
		inner := k
		for _, b := range g.Params {
			params[b.Name] = true
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
		calls[i] = recursiveCalls(inner, g.Body, members, params, functions)
		// The parameters' refinements (Nat is non-negative) and the
		// preconditions hold at every call.
		ctxs[i] = declContext(g)
	}
	return calls, ctxs
}

// certifiedMeasure reads the measure a function's metric certifies: a
// metric naming an inductive or array parameter (followed, in a tuple, by
// the linear metric that breaks its ties) descends structurally; any
// other is linear.
func certifiedMeasure(k *kenv, d *Decl) measure {
	parts := tupleComponents(d.Metric)
	pos := structuralParam(k, d, parts[0])
	if pos < 0 {
		return measure{metric: d.Metric}
	}
	m := measure{structural: true, pos: pos, metric: d.Metric}
	if len(parts) > 1 {
		m.lex = tupleOf(parts[1:])
	}
	return m
}

// isStructural reports a type whose values have a structural size: an
// inductive family or an array.
func isStructural(k *kenv, t *Term) bool {
	return isInductive(k, t) || ArrayElem(t) != nil
}

// structuralParam is the position of the parameter of d that t names when
// its type is structural, else -1.
func structuralParam(k *kenv, d *Decl, t *Term) int {
	if t == nil || t.Kind != KVar {
		return -1
	}
	return slices.IndexFunc(d.Params, func(b *Binding) bool { return b.Name == t.Name && isStructural(k, b.Type) })
}

// tupleOf is the right-nested tuple of the components (a single one
// itself).
func tupleOf(parts []*Term) *Term {
	if len(parts) == 1 {
		return parts[0]
	}
	return &Term{Kind: KProd, Args: []*Term{parts[0], tupleOf(parts[1:])}}
}

// recursionGroup is d's strongly connected component of the call graph
// of the functions with a termination obligation, in source order. An
// edge is a saturated call (a partial application runs nothing; an
// instance is the constructor applied to its methods' partial
// applications), or a reference to a function without parameters.
func recursionGroup(k *kenv, d *Decl, functions *track.Table[*Decl]) []*Decl {
	edges := map[string][]string{}
	callees := func(f *Decl) []string {
		if out, ok := edges[f.Name]; ok {
			return out
		}
		seen := map[string]bool{}
		var out []string
		add := func(name string) {
			if g := functions.At(name); g != nil && !exemptFromTermination(g) && !seen[name] {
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
					if g := functions.At(h.Name); g != nil && len(t.Args)-1 >= len(g.Params) {
						add(h.Name)
					}
					for _, a := range t.Args[1:] {
						walk(a, bound)
					}
					return
				}
			}
			if t.Kind == KVar && !bound[t.Name] {
				if g := functions.At(t.Name); g != nil && len(g.Params) == 0 {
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
			for _, m := range callees(functions.At(n)) {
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
			group = append(group, functions.At(name))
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
	metric     *Term // the metric (structural: the parameter, then lex)
	lex        *Term // structural: the linear metric breaking ties, if any
}

func (m measure) String() string {
	if m.metric != nil {
		return m.metric.String()
	}
	return "structural"
}

// checkAssignment checks one assignment of measures to a group. It
// reports the members whose structural descent had obligations to prove.
func checkAssignment(group []*Decl, assign map[string]measure, calls [][]recCall, ctxs []*pctx, source hash.Hash, dp *decreaseProofs) (map[string]bool, error) {
	structural := assign[group[0].Name].structural
	for _, g := range group {
		if assign[g.Name].structural != structural {
			return nil, fmt.Errorf("the measures of %s and %s are not comparable (one structural, one linear)", group[0].Name, g.Name)
		}
	}
	measureOf := func(g *Decl) measure { return assign[g.Name] }
	metricOf := func(g *Decl) *Term { return assign[g.Name].metric }
	proved := map[string]bool{}
	for i, f := range group {
		var err error
		if structural {
			var goals []decreaseGoal
			if goals, err = structuralGoals(f, assign[f.Name], measureOf, calls[i], ctxs[i]); err != nil {
				return nil, err
			}
			if len(goals) > 0 {
				err = dp.prove(f, goals, source)
				proved[f.Name] = true
			}
		} else {
			err = linearDecrease(f, metricOf, calls[i], ctxs[i], source, dp)
		}
		switch {
		case err != nil && len(group) > 1:
			return nil, fmt.Errorf("in %s with measures %s: %w", f.Name, measureList(group, assign), err)
		case err != nil:
			return nil, err
		}
	}
	return proved, nil
}

// structuralGoals checks the structural measure mf of f at its calls:
// each passes, where the callee descends, a strict subterm of f's
// structural parameter, or — when both measures break ties with a linear
// metric — the parameter itself while the metric decreases. It returns
// the goals left to prove: the obligations of the subterms (array
// indices in bounds) and the tie-breaking decreases.
func structuralGoals(f *Decl, mf measure, measureOf func(*Decl) measure, calls []recCall, ctx *pctx) ([]decreaseGoal, error) {
	root := f.Params[mf.pos].Name
	var goals []decreaseGoal
	var ties []recCall
	for _, c := range calls {
		mg := measureOf(c.callee)
		if !mg.structural || mg.pos >= len(c.args) {
			return nil, fmt.Errorf("the call of %s in %s does not pass a strict subterm of %s", c.callee.Name, f.Name, root)
		}
		strict, obs, ok := c.subterm(c.args[mg.pos], root)
		switch {
		case ok && strict:
			for _, o := range obs {
				g, err := o.decreaseGoal(c, ctx, mf.metric)
				if err != nil {
					return nil, err
				}
				goals = append(goals, g)
			}
		case ok && mf.lex != nil && mg.lex != nil:
			ties = append(ties, c)
		default:
			return nil, fmt.Errorf("the call of %s in %s does not pass a strict subterm of %s as %s", c.callee.Name, f.Name, root, c.callee.Params[mg.pos].Name)
		}
	}
	if len(ties) > 0 {
		tg, err := linearGoals(f, func(g *Decl) *Term { return measureOf(g).lex }, ties, ctx)
		if err != nil {
			return nil, err
		}
		goals = append(goals, tg...)
	}
	return goals, nil
}

// subterm decides whether arg is the parameter root itself (strict
// false) or a strict subterm of it — a variable a match on it bound, or
// an element of an array that is either — with the obligations that make
// it one.
func (c recCall) subterm(arg *Term, root string) (strict bool, obs []obligation, ok bool) {
	if arg.Kind == KVar {
		switch {
		case arg.Name == root:
			return false, nil, true
		case c.smaller[arg.Name] == root:
			return true, c.guards[arg.Name], true
		}
		return false, nil, false
	}
	r, obs, ok := arrayElement(arg, map[string]bool{root: true}, c.smaller, c.guards, c.conds)
	return true, obs, ok && r == root
}

// arrayElement decides whether t is an element array_get xs i of an
// array xs that is one of the roots, a strict subterm of one, or an
// element of either: it reports the root and the obligations, among them
// 0 ≤ i < array_len xs under the path condition conds.
func arrayElement(t *Term, roots map[string]bool, smaller map[string]string, guards map[string][]obligation, conds []string) (string, []obligation, bool) {
	name, args, ok := ArrayCall(t)
	if !ok || name != "array_get" && name != ArrayGetUnchecked || len(args) != 2 {
		return "", nil, false
	}
	xs, i := args[0], args[1]
	var root string
	var obs []obligation
	switch {
	case xs.Kind == KVar && roots[xs.Name]:
		root = xs.Name
	case xs.Kind == KVar && smaller[xs.Name] != "":
		root, obs = smaller[xs.Name], guards[xs.Name]
	default:
		if root, obs, ok = arrayElement(xs, roots, smaller, guards, conds); !ok {
			return "", nil, false
		}
	}
	length := midLin(&Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "array_len"}, xs}})
	index := midLin(i)
	if length == nil || index == nil {
		return "", nil, false
	}
	return root, append(slices.Clip(obs),
		obligation{goal: "0 ≤ " + index.String(), conds: conds},
		obligation{goal: index.String() + " < " + length.String(), conds: conds}), true
}

// decreaseGoal is the obligation as a goal of the call c, under the
// caller's context and the obligation's path condition.
func (o obligation) decreaseGoal(c recCall, ctx *pctx, metric *Term) (decreaseGoal, error) {
	f, err := decodeFormula(o.goal)
	if err != nil {
		return decreaseGoal{}, err
	}
	if f, err = canonFormula(f); err != nil {
		return decreaseGoal{}, err
	}
	facts := append(slices.Clip(ctx.hyps), o.conds...)
	return decreaseGoal{formula: f, ctx: &pctx{hyps: facts, ints: ctx.ints, vars: ctx.vars}, call: c, metric: metric}, nil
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
// smaller, under the caller's context and each call's path condition.
func linearDecrease(d *Decl, metricOf func(*Decl) *Term, calls []recCall, ctx *pctx, source hash.Hash, dp *decreaseProofs) error {
	goals, err := linearGoals(d, metricOf, calls, ctx)
	if err != nil {
		return err
	}
	return dp.prove(d, goals, source)
}

// linearGoals are the goals of linearDecrease.
func linearGoals(d *Decl, metricOf func(*Decl) *Term, calls []recCall, ctx *pctx) ([]decreaseGoal, error) {
	metric := metricOf(d)
	parts := tupleComponents(metric)
	before := make([]string, len(parts))
	for i, p := range parts {
		l := midLin(p)
		if l == nil {
			return nil, fmt.Errorf("metric %s is not linear arithmetic", p)
		}
		before[i] = l.String()
	}
	var goals []decreaseGoal
	quotients := 0
	for _, c := range calls {
		cm := metricOf(c.callee)
		cparts := tupleComponents(cm)
		if len(cparts) != len(parts) {
			return nil, fmt.Errorf("the metrics of %s and %s have different lengths", d.Name, c.callee.Name)
		}
		after := make([]string, len(parts))
		facts := append(slices.Clip(ctx.hyps), c.conds...)
		for i, p := range cparts {
			// The callee's parameters are replaced by the arguments at
			// once: through fresh names, so an argument naming another
			// parameter is not substituted into.
			e := cloneTerm(p)
			for j, b := range c.callee.Params {
				if j < len(c.args) {
					e = substTerm(e, b.Name, &Term{Kind: KVar, Name: "$arg" + strconv.Itoa(j)})
				}
			}
			for j := range c.callee.Params {
				if j < len(c.args) {
					e = substTerm(e, "$arg"+strconv.Itoa(j), c.args[j])
				}
			}
			// A quotient (n / 2, n >> 1) or a wrapping difference
			// (n -% 1) is an unknown bounded by its facts, which hold at
			// the call.
			l, fs := quotientLin(e, midLin, func() *LinExpr {
				quotients++
				return linAtom("q$" + strconv.Itoa(quotients))
			})
			if l == nil {
				return nil, fmt.Errorf("recursive call argument is not linear arithmetic")
			}
			after[i] = l.String()
			facts = append(facts, fs...)
		}

		var texts []string
		for i := range parts {
			texts = append(texts, "0 ≤ "+before[i])
		}
		var lex []string
		for i := range parts {
			var conj []string
			for j := range i {
				conj = append(conj, after[j]+" = "+before[j])
			}
			conj = append(conj, after[i]+" < "+before[i])
			lex = append(lex, "("+strings.Join(conj, " ∧ ")+")")
		}
		texts = append(texts, strings.Join(lex, " ∨ "))
		for _, g := range texts {
			f, err := decodeFormula(g)
			if err != nil {
				return nil, err
			}
			if f, err = canonFormula(f); err != nil {
				return nil, err
			}
			goals = append(goals, decreaseGoal{formula: f, ctx: &pctx{hyps: facts, ints: ctx.ints, vars: ctx.vars}, call: c, metric: metric})
		}
	}
	return goals, nil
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
func recursiveCalls(k *kenv, t *Term, members map[string]*Decl, params map[string]bool, defs *track.Table[*Decl]) []recCall {
	var calls []recCall
	// lets are the pure let-bound values in scope, innermost last. A
	// call's arguments and a condition are read with them substituted, so
	// `let mid = lo + (hi - lo) / 2 in … f mid` decreases exactly as the
	// inlined call does.
	var lets []letValue
	expand := func(t *Term) *Term {
		for i := len(lets) - 1; i >= 0; i-- {
			t = substTerm(t, lets[i].name, lets[i].value)
		}
		return t
	}
	// A binder that rebinds a name in scope is renamed apart first, so a
	// path condition, a let-bound value or a subterm fact about the outer
	// variable never speaks of the inner one.
	renamed := 0
	apart := func(name string, scope map[string]bool) string {
		for {
			renamed++
			if n := name + "$" + strconv.Itoa(renamed); !scope[n] {
				return n
			}
		}
	}
	apartCase := func(c *Case, scope map[string]bool) *Case {
		for v := range patternNames(c.Pattern) {
			if scope[v] {
				n := apart(v, scope)
				c = &Case{Pattern: renamePatVar(c.Pattern, v, n), Body: substFreeName(c.Body, v, n), Span: c.Span}
			}
		}
		return c
	}
	type facts struct {
		smaller map[string]string
		guards  map[string][]obligation
	}
	var walk func(k *kenv, x *Term, conds []string, f facts, scope map[string]bool)
	walk = func(k *kenv, x *Term, conds []string, f facts, scope map[string]bool) {
		if x == nil {
			return
		}
		if x.Kind == KApp {
			if r, ok := projectInstance(k, defs, x); ok {
				walk(k, r, conds, f, scope)
				return
			}
		}
		switch {
		case x.Kind == KApp && len(x.Args) > 0 && x.Args[0].Kind == KVar && members[x.Args[0].Name] != nil && !hasLocal(k, x.Args[0].Name):
			args := x.Args[1:]
			if len(lets) > 0 {
				args = make([]*Term, len(x.Args)-1)
				for i, a := range x.Args[1:] {
					args[i] = expand(a)
				}
			}
			calls = append(calls, recCall{callee: members[x.Args[0].Name], args: args, conds: conds, smaller: f.smaller, guards: f.guards})
			for _, a := range x.Args[1:] {
				walk(k, a, conds, f, scope)
			}
			return
		case x.Kind == KIf && len(x.Args) == 3:
			walk(k, x.Args[0], conds, f, scope)
			if c, ok := midCond(expand(x.Args[0])); ok {
				walk(k, x.Args[1], append(append([]string(nil), conds...), c), f, scope)
				walk(k, x.Args[2], append(append([]string(nil), conds...), "¬("+c+")"), f, scope)
			} else {
				walk(k, x.Args[1], conds, f, scope)
				walk(k, x.Args[2], conds, f, scope)
			}
			return
		case x.Kind == KLet && len(x.Args) == 2 && len(x.Binds) > 0:
			walk(k, x.Args[0], conds, f, scope)
			if b := x.Binds[0]; scope[b.Name] {
				n := apart(b.Name, scope)
				nb := *b
				nb.Name = n
				y := *x
				y.Binds = append([]*Binding{&nb}, x.Binds[1:]...)
				y.Args = []*Term{x.Args[0], substFreeName(x.Args[1], b.Name, n)}
				x = &y
			}
			scope = withBound(scope, x.Binds[0].Name)
			inner, err := bindLet(k, x)
			if err != nil {
				inner = k.bind(x.Binds[0].Name, x.Binds[0].Type, x.Binds[0].Mult)
			}
			if v := x.Args[0]; isPureValue(v) {
				lets = append(lets, letValue{x.Binds[0].Name, v})
				walk(inner, x.Args[1], conds, f, scope)
				lets = lets[:len(lets)-1]
				return
			}
			walk(inner, x.Args[1], conds, f, scope)
			return
		case x.Kind == KMatch && len(x.Args) > 0:
			walk(k, x.Args[0], conds, f, scope)
			// The parameter the scrutinee is a subterm of: a parameter, a
			// variable known smaller, or an element of an array that is
			// either (relying on its index being in bounds).
			root := ""
			var rootGuards []obligation
			if s := x.Args[0]; s.Kind == KVar {
				if params[s.Name] {
					root = s.Name
				} else {
					root, rootGuards = f.smaller[s.Name], f.guards[s.Name]
				}
			} else if r, obs, ok := arrayElement(expand(s), params, f.smaller, f.guards, conds); ok {
				root, rootGuards = r, obs
			}
			scrutTy, tyErr := infer(k, x.Args[0])
			for _, c := range x.Cases {
				c = apartCase(c, scope)
				names := patternNames(c.Pattern)
				cscope := maps.Clone(scope)
				maps.Copy(cscope, names)
				inner := f
				if root != "" && c.Pattern != nil && c.Pattern.Kind == PatCtor {
					inner = facts{smaller: maps.Clone(f.smaller), guards: f.guards}
					if len(rootGuards) > 0 {
						inner.guards = maps.Clone(f.guards)
						if inner.guards == nil {
							inner.guards = map[string][]obligation{}
						}
					}
					for v := range names {
						inner.smaller[v] = root
						if len(rootGuards) > 0 {
							inner.guards[v] = rootGuards
						}
					}
				}
				ck, armConds := k, conds
				if tyErr == nil && c.Pattern != nil && c.Pattern.Kind == PatCtor && k.ctorInfo.At(c.Pattern.Name) != nil {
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
						if b.name == "_" {
							continue
						}
						if isNatType(b.typ) {
							armConds = append(armConds, b.name+" ≥ 0")
						}
						// A field's refinement, the constructor's field type
						// at the scrutinee's type (an Option {j : Nat | φ}
						// holds a j with φ), as in the arm's verification
						// conditions (vcgen.patternContext).
						if fs, err := instPreds(predsOf(b.typ), linAtom(b.name), nil); err == nil {
							for _, f := range fs {
								if text, err := canonText(f); err == nil {
									armConds = append(armConds, text)
								}
							}
						}
					}
				} else if tyErr == nil {
					if ctx, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), x.Args[0]); err == nil && !absurd {
						ck = ctx
					}
				}
				walk(ck, c.Body, armConds, inner, cscope)
			}
			return
		}
		if len(x.Binds) > 0 {
			y := *x
			y.Binds = slices.Clone(x.Binds)
			y.Args = slices.Clone(x.Args)
			for i, b := range x.Binds {
				if scope[b.Name] {
					n := apart(b.Name, scope)
					nb := *b
					nb.Name = n
					y.Binds[i] = &nb
					for j := range y.Args {
						y.Args[j] = substFreeName(y.Args[j], b.Name, n)
					}
				}
				scope = withBound(scope, y.Binds[i].Name)
			}
			x = &y
		}
		for _, a := range x.Args {
			walk(k, a, conds, f, scope)
		}
		for _, c := range x.Cases {
			c = apartCase(c, scope)
			cscope := maps.Clone(scope)
			maps.Copy(cscope, patternNames(c.Pattern))
			walk(k, c.Body, conds, f, cscope)
		}
	}
	walk(k, t, nil, facts{smaller: map[string]string{}}, maps.Clone(params))
	return calls
}

// letValue is a let-bound pure value in scope.
type letValue struct {
	name  string
	value *Term
}

// isPureValue reports whether a let-bound term denotes a value that may
// replace its variable: it performs no effect.
func isPureValue(t *Term) bool {
	return t != nil && len(t.Effect.Labels) == 0 && t.Effect.Tail == ""
}

// isInductive reports whether t is a declared inductive family's type.
func isInductive(k *kenv, t *Term) bool {
	t = whnfType(k, unwrapComputation(t))
	return t != nil && t.Kind == KCon && k.data.At(t.Name) != nil
}

// termToLin lowers simple arithmetic CORE terms to affine expressions; a
// Bool, Char, Float or String literal is its value in the logic
// (literalLin), as a definition evaluates it.
func termToLin(t *Term) *LinExpr {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KLit:
		switch t.Name {
		case "bool", "char", "float", "string":
			l, err := literalLin(t)
			if err != nil {
				return nil
			}
			return l
		}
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
