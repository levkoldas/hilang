// Package sem implements the semantic-tooling passes of §16.11 over the
// module's own functions: normalization by evaluation with the kernel's
// definitional equality (NormCost), interval abstract interpretation of
// refined Int functions that discharges obligations before the solver,
// symbolic execution of their paths into concrete counterexample and fuzz
// seeds, and the K-style rewrite semantics of the module's definitions,
// run as an oracle against the backend's lowering.
package sem

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/domains/lambda"
	"hilang/internal/ir"
	"hilang/internal/presburger"
)

// DiagCode is the diagnostic code of the semantic-tooling passes.
const DiagCode = "domain-sem"

// Total lists the module's own total, effect-free functions with
// parameters.
func Total(md *core.ModuleData) []*core.Decl {
	var out []*core.Decl
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "fn" && d.Body != nil && len(d.Params) > 0 && slices.Contains(d.Modifiers, "total") &&
			len(d.Effect.Labels) == 0 && d.Effect.Tail == "" && !strings.Contains(d.Name, "::") {
			out = append(out, d)
		}
	}
	return out
}

// Normal is the normal form of one function.
type Normal struct {
	Form string `json:"normal_form"`
	Cost int    `json:"norm_cost"`
}

// Normalize normalizes every total function's body by evaluation with
// the kernel's definitional equality (nbe-normalize): the read-back
// normal form, its parameters neutral, and the δ-unfoldings it took.
func Normalize(md *core.ModuleData) (map[string]Normal, error) {
	fns := Total(md)
	if len(fns) == 0 {
		return nil, nil
	}
	p := core.NewProver(md)
	out := map[string]Normal{}
	for _, d := range fns {
		nf, cost, err := p.NormalForm(d.Name)
		if err != nil {
			return nil, err
		}
		out[d.Name] = Normal{nf, cost}
	}
	return out, nil
}

// Interval is a closed integer interval.
type Interval struct{ Lo, Hi int64 }

func (i Interval) String() string { return fmt.Sprintf("[%d, %d]", i.Lo, i.Hi) }

var top = Interval{math.MinInt64, math.MaxInt64}

// paramIntervals reads the bounds a parameter's refinement states on its
// own value (v ≥ c, v ≤ c, v < c, v > c, v = c); Nat is v ≥ 0.
func paramInterval(b *core.Binding) Interval {
	iv := top
	t := b.Type
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		if t.Formula != nil {
			for _, a := range conjuncts(t.Formula) {
				applyBound(&iv, a, t)
			}
		}
		t = t.Args[0]
	}
	if t != nil && t.Kind == core.KCon && t.Name == "Nat" {
		iv.Lo = max(iv.Lo, 0)
	}
	return iv
}

func conjuncts(f *core.Formula) []*core.Formula {
	if f.Kind == core.FormAnd {
		var out []*core.Formula
		for _, a := range f.Args {
			out = append(out, conjuncts(a)...)
		}
		return out
	}
	return []*core.Formula{f}
}

// applyBound narrows iv by an atom c·v ⋈ k over the refinement's binder.
func applyBound(iv *Interval, a *core.Formula, refine *core.Term) {
	if a.Kind != core.FormAtom || a.Left == nil || a.Right == nil {
		return
	}
	v := refine.Name
	if len(refine.Binds) > 0 && refine.Binds[0] != nil {
		v = refine.Binds[0].Name
	}
	if v == "" {
		return
	}
	// l ⋈ r as (l − r) ⋈ 0 = coef·v + k ⋈ 0
	coef := a.Left.Coeff[v] - a.Right.Coeff[v]
	for name, c := range a.Left.Coeff {
		if name != v && c != 0 {
			return
		}
	}
	for name, c := range a.Right.Coeff {
		if name != v && c != 0 {
			return
		}
	}
	if len(a.Left.Terms)+len(a.Right.Terms) > 0 || coef != 1 && coef != -1 {
		return
	}
	k := a.Left.Const - a.Right.Const
	comp := a.Comp
	if coef == -1 {
		k = -k
		comp = flip(comp)
	}
	// v + k ⋈ 0, i.e. v ⋈ -k
	b := -k
	switch comp {
	case core.CompGe:
		iv.Lo = max(iv.Lo, b)
	case core.CompGt:
		iv.Lo = max(iv.Lo, b+1)
	case core.CompLe:
		iv.Hi = min(iv.Hi, b)
	case core.CompLt:
		iv.Hi = min(iv.Hi, b-1)
	case core.CompEq:
		iv.Lo, iv.Hi = max(iv.Lo, b), min(iv.Hi, b)
	}
}

func flip(c core.CompOp) core.CompOp {
	switch c {
	case core.CompLe:
		return core.CompGe
	case core.CompLt:
		return core.CompGt
	case core.CompGe:
		return core.CompLe
	case core.CompGt:
		return core.CompLt
	}
	return c
}

// sat adds with saturation at the Int range.
func sat(x float64) int64 {
	switch {
	case x >= math.MaxInt64:
		return math.MaxInt64
	case x <= math.MinInt64:
		return math.MinInt64
	}
	return int64(x)
}

func (i Interval) bounded() bool { return i.Lo != math.MinInt64 && i.Hi != math.MaxInt64 }

// abstract evaluates node i over intervals: a sound over-approximation of
// every value it takes on arguments in the parameters' intervals
// (Cousot & Cousot's interval domain). A conditional comparing a
// parameter with a constant narrows that parameter in each arm, and the
// arms are joined; budget bounds the work (exhausted: no information).
func abstract(g *dfg.Graph, i int, params map[int]Interval, budget *int) Interval {
	*budget--
	if *budget < 0 {
		return top
	}
	n := g.Nodes[i]
	switch n.Kind {
	case dfg.Param:
		if iv, ok := params[i]; ok {
			return iv
		}
		return top
	case dfg.Const:
		return Interval{n.Value, n.Value}
	case dfg.Select:
		c := abstract(g, n.Args[0], params, budget)
		thenEnv, elseEnv := narrow(g, n.Args[0], params)
		switch {
		case c.Lo == 1 && c.Hi == 1:
			return abstract(g, n.Args[1], thenEnv, budget)
		case c.Lo == 0 && c.Hi == 0:
			return abstract(g, n.Args[2], elseEnv, budget)
		}
		a, b := abstract(g, n.Args[1], thenEnv, budget), abstract(g, n.Args[2], elseEnv, budget)
		return Interval{min(a.Lo, b.Lo), max(a.Hi, b.Hi)}
	case dfg.Prim:
		if len(n.Args) != 2 {
			return top
		}
		return primInterval(n.Op, abstract(g, n.Args[0], params, budget), abstract(g, n.Args[1], params, budget))
	}
	return top
}

// narrow returns the parameter intervals under a condition and under its
// negation, when the condition compares a parameter with a constant.
func narrow(g *dfg.Graph, cond int, params map[int]Interval) (map[int]Interval, map[int]Interval) {
	c := g.Nodes[cond]
	if c.Kind != dfg.Prim || len(c.Args) != 2 {
		return params, params
	}
	p, k, op := c.Args[0], c.Args[1], c.Op
	if g.Nodes[p].Kind == dfg.Const && g.Nodes[k].Kind == dfg.Param {
		p, k, op = k, p, mirror(op)
	}
	if g.Nodes[p].Kind != dfg.Param || g.Nodes[k].Kind != dfg.Const {
		return params, params
	}
	x := g.Nodes[k].Value
	cut := func(op string) map[int]Interval {
		iv := params[p]
		if _, ok := params[p]; !ok {
			iv = top
		}
		switch op {
		case "<":
			iv.Hi = min(iv.Hi, x-1)
		case "≤", "<=":
			iv.Hi = min(iv.Hi, x)
		case ">":
			iv.Lo = max(iv.Lo, x+1)
		case "≥", ">=":
			iv.Lo = max(iv.Lo, x)
		case "=", "==":
			iv.Lo, iv.Hi = max(iv.Lo, x), min(iv.Hi, x)
		default:
			return params
		}
		out := make(map[int]Interval, len(params))
		for k, v := range params {
			out[k] = v
		}
		out[p] = iv
		return out
	}
	return cut(op), cut(negate(op))
}

func mirror(op string) string {
	switch op {
	case "<":
		return ">"
	case "≤", "<=":
		return "≥"
	case ">":
		return "<"
	case "≥", ">=":
		return "≤"
	}
	return op
}

func primInterval(op string, a, b Interval) Interval {
	f := func(x int64) float64 { return float64(x) }
	boolIv := Interval{0, 1}
	switch op {
	case "+", core.PrimAddWrap:
		if !a.bounded() || !b.bounded() {
			return top
		}
		return Interval{sat(f(a.Lo) + f(b.Lo)), sat(f(a.Hi) + f(b.Hi))}
	case "-", core.PrimSubWrap:
		if !a.bounded() || !b.bounded() {
			return top
		}
		return Interval{sat(f(a.Lo) - f(b.Hi)), sat(f(a.Hi) - f(b.Lo))}
	case "*", core.PrimMulWrap:
		if !a.bounded() || !b.bounded() {
			return top
		}
		ps := []float64{f(a.Lo) * f(b.Lo), f(a.Lo) * f(b.Hi), f(a.Hi) * f(b.Lo), f(a.Hi) * f(b.Hi)}
		return Interval{sat(slices.Min(ps)), sat(slices.Max(ps))}
	case "<":
		if a.Hi < b.Lo {
			return Interval{1, 1}
		}
		if a.Lo >= b.Hi {
			return Interval{0, 0}
		}
		return boolIv
	case "≤", "<=":
		if a.Hi <= b.Lo {
			return Interval{1, 1}
		}
		if a.Lo > b.Hi {
			return Interval{0, 0}
		}
		return boolIv
	case ">":
		return primInterval("<", b, a)
	case "≥", ">=":
		return primInterval("≤", b, a)
	case "=", "==", "≠", "!=", "&&", "||", "∧", "∨":
		return boolIv
	}
	return top
}

// Bounds is the abstract interpretation of one function.
type Bounds struct {
	Params      []string `json:"params"`
	Result      string   `json:"result"`
	Obligations int      `json:"obligations"`
	Pruned      int      `json:"pruned"`
}

// Precheck runs interval abstract interpretation on every total Int
// function with a refined parameter (absint-precheck): the result's
// interval from the parameters', and the obligations of the function that
// the intervals already decide — which need no solver. It is never
// trusted: every obligation still carries its kernel-replayed certificate.
func Precheck(md *core.ModuleData) (map[string]Bounds, error) {
	out := map[string]Bounds{}
	for _, d := range Total(md) {
		refined := slices.ContainsFunc(d.Params, func(b *core.Binding) bool { return b != nil && b.Type != nil && b.Type.Kind == core.KRefine })
		if !refined {
			continue
		}
		g, err := dfg.Build(md, d)
		if err != nil {
			continue // not arithmetic: nothing for the interval domain
		}
		ivs := map[string]Interval{}
		params := map[int]Interval{}
		var names []string
		for _, p := range g.Params {
			name := g.Nodes[p].Name
			for _, b := range d.Params {
				if b != nil && b.Name == name {
					iv := paramInterval(b)
					ivs[name] = iv
					params[p] = iv
					names = append(names, name+" ∈ "+iv.String())
				}
			}
		}
		budget := 1 << 14
		pc := Bounds{Params: names, Result: abstract(g, g.Result, params, &budget).String()}
		for _, o := range md.Obligations {
			if o.Span.Lo < d.Span.Lo || o.Span.Hi > d.Span.Hi || o.Formula == nil {
				continue
			}
			pc.Obligations++
			if decided(o.Formula, ivs) {
				pc.Pruned++
			}
		}
		out[d.Name] = pc
	}
	return out, nil
}

// decided reports whether the intervals prove a formula.
func decided(f *core.Formula, ivs map[string]Interval) bool {
	switch f.Kind {
	case core.FormTrue:
		return true
	case core.FormAnd:
		for _, a := range f.Args {
			if !decided(a, ivs) {
				return false
			}
		}
		return true
	case core.FormAtom:
		if f.Left == nil || f.Right == nil || len(f.Left.Terms)+len(f.Right.Terms) > 0 {
			return false
		}
		// l − r over intervals
		lo, hi := float64(f.Left.Const-f.Right.Const), float64(f.Left.Const-f.Right.Const)
		add := func(coeff map[string]int64, sign float64) bool {
			for v, c := range coeff {
				iv, ok := ivs[v]
				if !ok || !iv.bounded() {
					return false
				}
				x, y := sign*float64(c)*float64(iv.Lo), sign*float64(c)*float64(iv.Hi)
				lo += min(x, y)
				hi += max(x, y)
			}
			return true
		}
		if !add(f.Left.Coeff, 1) || !add(f.Right.Coeff, -1) {
			return false
		}
		switch f.Comp {
		case core.CompGe:
			return lo >= 0
		case core.CompGt:
			return lo > 0
		case core.CompLe:
			return hi <= 0
		case core.CompLt:
			return hi < 0
		case core.CompEq:
			return lo == 0 && hi == 0
		case core.CompNe:
			return lo > 0 || hi < 0
		}
	}
	return false
}

// Path is one feasible path of a function: the decision at each
// conditional it reaches (by the conditional's position in the function),
// a concrete witness that takes it, and the result there.
type Path struct {
	Decisions map[int]bool `json:"decisions"`
	Witness   []int64      `json:"witness"`
	Result    int64        `json:"result"`
}

// symBox bounds the witnesses symbolic execution searches.
const symBox = 16

// maxPaths bounds the paths of one function.
const maxPaths = 64

// SymExec enumerates the paths of a @[fuzz] function (symexec): each
// conditional a path reaches splits it on its condition; a path whose
// linear conditions the Omega test refutes is pruned as infeasible; every
// feasible path gets a concrete witness from the parameters' box (the
// fuzz seed and counterexample input), and each witness is replayed on the
// CORE evaluator, which must reach the same result.
func SymExec(v *domains.View, d *core.Decl) ([]Path, int, error) {
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return nil, 0, err
	}
	if len(g.Params) > 3 {
		return nil, 0, domains.Diagnostic(DiagCode, d.Span, "%s: symbolic execution takes at most three parameters", d.Name)
	}
	params := make([]Interval, len(g.Params))
	for i, p := range g.Params {
		params[i] = Interval{-symBox, symBox}
		for _, b := range d.Params {
			if b != nil && b.Name == g.Nodes[p].Name {
				iv := paramInterval(b)
				params[i] = Interval{max(iv.Lo, -symBox), min(iv.Hi, symBox)}
			}
		}
	}
	var all []map[int]bool
	var explore func(stack []int, dec map[int]bool) error
	explore = func(stack []int, dec map[int]bool) error {
		if len(all) > maxPaths {
			return domains.Diagnostic(DiagCode, d.Span, "%s has more than %d paths", d.Name, maxPaths)
		}
		if len(stack) == 0 {
			all = append(all, dec)
			return nil
		}
		i, rest := stack[len(stack)-1], stack[:len(stack)-1]
		n := g.Nodes[i]
		if n.Kind != dfg.Select {
			return explore(append(slices.Clone(rest), n.Args...), dec)
		}
		if taken, ok := dec[i]; ok {
			arm := n.Args[2]
			if taken {
				arm = n.Args[1]
			}
			return explore(append(slices.Clone(rest), arm), dec)
		}
		for _, taken := range []bool{true, false} {
			next := make(map[int]bool, len(dec)+1)
			for k, x := range dec {
				next[k] = x
			}
			next[i] = taken
			arm := n.Args[2]
			if taken {
				arm = n.Args[1]
			}
			if err := explore(append(slices.Clone(rest), arm, n.Args[0]), next); err != nil {
				return err
			}
		}
		return nil
	}
	if err := explore([]int{g.Result}, map[int]bool{}); err != nil {
		return nil, 0, err
	}
	var paths []Path
	pruned := 0
	for _, dec := range all {
		if !feasible(g, dec, len(g.Params)) {
			pruned++
			continue
		}
		w, r, ok := witness(g, dec, params)
		if !ok {
			pruned++
			continue
		}
		paths = append(paths, Path{Decisions: dec, Witness: w, Result: r})
	}
	ev := v.Evaluator()
	for _, p := range paths {
		app := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: d.Name, Type: d.Result}}, Type: d.Result}
		env := map[string]domains.Value{}
		for i, x := range p.Witness {
			name := fmt.Sprintf("w%%%d", i)
			env[name] = domains.Value{Kind: domains.VInt, Int: x}
			app.Args = append(app.Args, &core.Term{Kind: core.KVar, Name: name})
		}
		got, ok := ev.Eval(app, env)
		if !ok || got.Int != p.Result {
			return nil, 0, domains.Diagnostic(DiagCode, d.Span, "%s: the witness %v does not replay on CORE", d.Name, p.Witness)
		}
	}
	return paths, pruned, nil
}

// witness searches the box for arguments taking the path's decisions.
func witness(g *dfg.Graph, dec map[int]bool, params []Interval) ([]int64, int64, bool) {
	args := make([]int64, len(params))
	var rec func(k int) ([]int64, int64, bool)
	rec = func(k int) ([]int64, int64, bool) {
		if k == len(args) {
			r, err := g.Eval(args)
			if err != nil {
				return nil, 0, false
			}
			if taken(g, dec, args) {
				return slices.Clone(args), r, true
			}
			return nil, 0, false
		}
		for x := params[k].Lo; x <= params[k].Hi; x++ {
			args[k] = x
			if w, r, ok := rec(k + 1); ok {
				return w, r, true
			}
		}
		return nil, 0, false
	}
	return rec(0)
}

// taken evaluates the condition of every decided conditional on args and
// compares it with the decision.
func taken(g *dfg.Graph, dec map[int]bool, args []int64) bool {
	for s, want := range dec {
		sub := &dfg.Graph{Decl: g.Decl, Params: g.Params, Nodes: g.Nodes, Result: g.Nodes[s].Args[0]}
		c, err := sub.Eval(args)
		if err != nil || (c != 0) != want {
			return false
		}
	}
	return true
}

// feasible refutes a path whose conditions are linear comparisons of
// parameters with the Omega test; other conditions are left to the
// witness search.
func feasible(g *dfg.Graph, dec map[int]bool, nparams int) bool {
	var p presburger.Problem
	p.Vars = nparams
	for s, want := range dec {
		c := g.Nodes[g.Nodes[s].Args[0]]
		if c.Kind != dfg.Prim || len(c.Args) != 2 {
			continue
		}
		l, okl := linear(g, c.Args[0], nparams)
		r, okr := linear(g, c.Args[1], nparams)
		if !okl || !okr {
			continue
		}
		d := sub(l, r) // l − r
		op := c.Op
		if !want {
			op = negate(op)
		}
		switch op {
		case "≥", ">=":
			p.Cons = append(p.Cons, d)
		case ">":
			d.Const--
			p.Cons = append(p.Cons, d)
		case "≤", "<=":
			p.Cons = append(p.Cons, neg(d))
		case "<":
			n := neg(d)
			n.Const--
			p.Cons = append(p.Cons, n)
		case "=", "==":
			d.Eq = true
			p.Cons = append(p.Cons, d)
		}
	}
	ok, err := p.Satisfiable()
	return ok || err != nil
}

func negate(op string) string {
	switch op {
	case "<":
		return "≥"
	case "≤", "<=":
		return ">"
	case ">":
		return "≤"
	case "≥", ">=":
		return "<"
	case "=", "==":
		return "≠"
	}
	return "?"
}

func linear(g *dfg.Graph, i, nparams int) (presburger.Constraint, bool) {
	n := g.Nodes[i]
	c := presburger.Constraint{Coef: make([]int64, nparams)}
	switch n.Kind {
	case dfg.Const:
		c.Const = n.Value
		return c, true
	case dfg.Param:
		k := slices.Index(g.Params, i)
		if k < 0 {
			return c, false
		}
		c.Coef[k] = 1
		return c, true
	case dfg.Prim:
		if len(n.Args) != 2 {
			return c, false
		}
		a, oka := linear(g, n.Args[0], nparams)
		b, okb := linear(g, n.Args[1], nparams)
		if !oka || !okb {
			return c, false
		}
		switch n.Op {
		case "+":
			return add(a, b), true
		case "-":
			return sub(a, b), true
		case "*":
			if isConst(a) {
				return scale(b, a.Const), true
			}
			if isConst(b) {
				return scale(a, b.Const), true
			}
		}
	}
	return c, false
}

func isConst(c presburger.Constraint) bool {
	for _, x := range c.Coef {
		if x != 0 {
			return false
		}
	}
	return true
}

func add(a, b presburger.Constraint) presburger.Constraint {
	out := presburger.Constraint{Coef: make([]int64, len(a.Coef)), Const: a.Const + b.Const}
	for i := range a.Coef {
		out.Coef[i] = a.Coef[i] + b.Coef[i]
	}
	return out
}

func neg(a presburger.Constraint) presburger.Constraint { return scale(a, -1) }

func sub(a, b presburger.Constraint) presburger.Constraint { return add(a, neg(b)) }

func scale(a presburger.Constraint, k int64) presburger.Constraint {
	out := presburger.Constraint{Coef: make([]int64, len(a.Coef)), Const: a.Const * k}
	for i := range a.Coef {
		out.Coef[i] = a.Coef[i] * k
	}
	return out
}

// Rules are the K-style rewrite rules of the module's functions
// (k-sem-gen): one rule per function, or one per arm of a function that
// matches on a parameter, `f(p̄) => body`, in CORE's notation; the
// semantics of the primitives is HILANG's checked arithmetic.
func Rules(md *core.ModuleData) []string {
	var out []string
	for _, d := range Total(md) {
		var params []string
		for _, b := range d.Params {
			if b != nil && b.Mult != ir.Erased {
				params = append(params, b.Name)
			}
		}
		lhs := func(sub map[string]string) string {
			args := make([]string, len(params))
			for i, p := range params {
				args[i] = p
				if s, ok := sub[p]; ok {
					args[i] = s
				}
			}
			return d.Name + "(" + strings.Join(args, ", ") + ")"
		}
		body := d.Body
		if body.Kind == core.KMatch && len(body.Args) == 1 && body.Args[0].Kind == core.KVar && slices.Contains(params, body.Args[0].Name) {
			x := body.Args[0].Name
			for _, k := range body.Cases {
				out = append(out, fmt.Sprintf("rule %s => %s", lhs(map[string]string{x: patternText(k.Pattern)}), k.Body))
			}
			continue
		}
		out = append(out, fmt.Sprintf("rule %s => %s", lhs(nil), body))
	}
	return out
}

func patternText(p *core.Pattern) string {
	if p == nil {
		return "_"
	}
	switch p.Kind {
	case core.PatVar:
		return p.Name
	case core.PatLiteral:
		return p.Lit
	case core.PatCtor:
		args := p.Args
		if p.Implicit <= len(args) {
			args = args[p.Implicit:]
		}
		if len(args) == 0 {
			return p.Name
		}
		parts := make([]string, len(args))
		for i, a := range args {
			parts[i] = patternText(a)
		}
		return p.Name + "(" + strings.Join(parts, ", ") + ")"
	}
	return "_"
}

// Oracle runs the rules' semantics — the CORE evaluator of the module's
// definitions — as the oracle of a differential test against the
// backend's lowering of the entry (its MIR on the reference
// interpreter); a disagreement is a compiler bug report.
func Oracle(md *core.ModuleData, v *domains.View) (Validation, error) {
	val, ok, err := lambda.Validate(md, v)
	if err != nil {
		return val, err
	}
	if !ok {
		return val, fmt.Errorf("sem: the entry is not a total Int function of at most two Int parameters the oracle evaluates")
	}
	return val, nil
}

// Validation is the outcome of an oracle run.
type Validation = lambda.Validation
