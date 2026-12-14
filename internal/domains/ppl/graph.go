package ppl

import (
	"fmt"
	"math/big"
	"slices"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// ResultVar names the result variable of a factor graph.
const ResultVar = "result"

// maxTable bounds a factor's table: a model whose graph is larger is
// not compiled to a factor graph.
const maxTable = 1 << 16

// Factor is a table over variables in row-major order.
type Factor struct {
	Vars  []string
	Table []*big.Rat
}

// Graph is the factor graph of a model whose draws are a straight-line
// chain of let-bound draws and conditions: one variable per draw (its
// conditional distribution a factor over the draws its distribution
// reads), one factor per condition, and the result variable, a function
// of the draws.
type Graph struct {
	Model   Model
	Vars    []string // the draws in order, then ResultVar
	Spans   map[string]ir.Span
	Card    map[string]int
	Factors []Factor
	// Results are the values of the result variable by index, and
	// Keys their outcomes (resultKey).
	Results []domains.Value
	Keys    []string
}

type binding struct {
	name string
	draw bool
	term *core.Term // a deterministic binding's value
	deps []string   // the draws it reads
}

type graphBuilder struct {
	v      *domains.View
	ev     *domains.Evaluator
	params map[string]domains.Value
	g      *Graph
	binds  []*binding
	byName map[string]*binding
}

// Compile builds the factor graph of m applied to args; ok is false when
// m is not a straight-line chain (a draw under a branch, a call of
// another model).
func Compile(v *domains.View, m Model, args map[string]domains.Value) (*Graph, bool, error) {
	b := &graphBuilder{v: v, ev: v.Evaluator(), params: args, byName: map[string]*binding{},
		g: &Graph{Model: m, Spans: map[string]ir.Span{}, Card: map[string]int{}}}
	ok, err := b.chain(m.Decl.Body)
	if err != nil || !ok {
		return nil, ok, err
	}
	return b.g, true, nil
}

func (b *graphBuilder) chain(t *core.Term) (bool, error) {
	for t.Kind == core.KLet && len(t.Args) == 2 && len(t.Binds) > 0 && t.Binds[0] != nil {
		name, rhs := t.Binds[0].Name, t.Args[0]
		if !performsProb(b.v, rhs.Effect) {
			bd := &binding{name: name, term: rhs, deps: b.deps(rhs)}
			b.binds = append(b.binds, bd)
			b.byName[name] = bd
		} else if ok, err := b.step(name, rhs); err != nil || !ok {
			return ok, err
		}
		t = t.Args[1]
	}
	if performsProb(b.v, t.Effect) {
		h, _ := typed.Applied(t)
		if h != Lib+"sample" && h != Lib+"sampleParam" {
			return false, nil
		}
		if ok, err := b.step(ResultVar+"%draw", t); err != nil || !ok {
			return ok, err
		}
		t = &core.Term{Kind: core.KVar, Name: ResultVar + "%draw", Span: t.Span}
	}
	return true, b.result(t)
}

// step adds the variable or factor of an effectful binding.
func (b *graphBuilder) step(name string, rhs *core.Term) (bool, error) {
	h, args := typed.Applied(rhs)
	switch h {
	case Lib + "sample":
		return true, b.draw(name, rhs, func(env map[string]domains.Value) (Dist, error) {
			x, ok := b.ev.Eval(args[0], env)
			if !ok {
				return Dist{}, domains.Diagnostic(DiagCode, args[0].Span, "%s does not evaluate at compile time", args[0])
			}
			d, err := readDist(x, args[0].Span)
			if err != nil {
				return d, err
			}
			return d, d.check(rhs.Span)
		}, b.deps(args[0]))
	case Lib + "sampleParam":
		return true, b.draw(name, rhs, func(env map[string]domains.Value) (Dist, error) {
			x, ok := b.ev.Eval(args[0], env)
			if !ok {
				return Dist{}, domains.Diagnostic(DiagCode, args[0].Span, "the parameter %s has no value", args[0])
			}
			theta, err := intValue(x, args[0].Span, "a parameter")
			if err != nil {
				return Dist{}, err
			}
			d := Dist{Kind: Bernoulli, P: theta}
			return d, d.check(args[0].Span)
		}, b.deps(args[0]))
	case Lib + "observe":
		deps := union(b.deps(args[0]), b.deps(args[1]))
		return true, b.factor(deps, rhs.Span, func(env map[string]domains.Value) (*big.Rat, error) {
			dv, ok1 := b.ev.Eval(args[0], env)
			xv, ok2 := b.ev.Eval(args[1], env)
			if !ok1 || !ok2 {
				return nil, domains.Diagnostic(DiagCode, rhs.Span, "%s does not evaluate at compile time", rhs)
			}
			d, err := readDist(dv, args[0].Span)
			if err != nil {
				return nil, err
			}
			x, err := intValue(xv, args[1].Span, "an observation")
			if err != nil {
				return nil, err
			}
			if x < 0 || x >= d.support() {
				return nil, domains.Diagnostic(DiagCode, rhs.Span, "observes %d outside the support of %s (%d outcomes): the run would have weight zero", x, d, d.support())
			}
			return big.NewRat(d.weight(x), d.mass()), nil
		})
	case Lib + "condition":
		return true, b.factor(b.deps(args[0]), rhs.Span, func(env map[string]domains.Value) (*big.Rat, error) {
			c, ok := b.ev.Eval(args[0], env)
			if !ok || c.Kind != domains.VBool {
				return nil, domains.Diagnostic(DiagCode, args[0].Span, "condition %s is not a constant Bool", args[0])
			}
			if c.Bool {
				return big.NewRat(1, 1), nil
			}
			return new(big.Rat), nil
		})
	case Lib + "score":
		return true, b.factor(union(b.deps(args[0]), b.deps(args[1])), rhs.Span, func(env map[string]domains.Value) (*big.Rat, error) {
			wv, ok1 := b.ev.Eval(args[0], env)
			tv, ok2 := b.ev.Eval(args[1], env)
			if !ok1 || !ok2 {
				return nil, domains.Diagnostic(DiagCode, rhs.Span, "%s does not evaluate at compile time", rhs)
			}
			w, err := intValue(wv, rhs.Span, "a factor weight")
			if err != nil {
				return nil, err
			}
			n, err := intValue(tv, rhs.Span, "a factor total")
			if err != nil {
				return nil, err
			}
			if n <= 0 || w < 0 {
				return nil, domains.Diagnostic(DiagCode, rhs.Span, "factor %d/%d is not a weight: it needs w ≥ 0 and t > 0", w, n)
			}
			return big.NewRat(w, n), nil
		})
	}
	return false, nil
}

func union(a, b []string) []string {
	out := slices.Clone(a)
	for _, x := range b {
		if !slices.Contains(out, x) {
			out = append(out, x)
		}
	}
	return out
}

// deps are the draws t reads, through deterministic bindings, in draw
// order.
func (b *graphBuilder) deps(t *core.Term) []string {
	free := map[string]bool{}
	freeVars(t, map[string]bool{}, free)
	set := map[string]bool{}
	for name := range free {
		if bd := b.byName[name]; bd != nil {
			if bd.draw {
				set[name] = true
			}
			for _, d := range bd.deps {
				set[d] = true
			}
		}
	}
	var out []string
	for _, v := range b.g.Vars {
		if set[v] {
			out = append(out, v)
		}
	}
	return out
}

// freeVars collects the variables t reads that it does not bind.
func freeVars(t *core.Term, bound map[string]bool, out map[string]bool) {
	if t == nil {
		return
	}
	if t.Kind == core.KVar && !bound[t.Name] {
		out[t.Name] = true
	}
	inner := bound
	if len(t.Binds) > 0 {
		inner = map[string]bool{}
		for k := range bound {
			inner[k] = true
		}
		for _, bd := range t.Binds {
			if bd != nil {
				inner[bd.Name] = true
			}
		}
	}
	for i, a := range t.Args {
		if t.Kind == core.KLet && i == 0 {
			freeVars(a, bound, out)
			continue
		}
		freeVars(a, inner, out)
	}
	for _, c := range t.Cases {
		scope := map[string]bool{}
		for k := range inner {
			scope[k] = true
		}
		patternVars(c.Pattern, scope)
		freeVars(c.Body, scope, out)
	}
}

func patternVars(p *core.Pattern, out map[string]bool) {
	if p == nil {
		return
	}
	if p.Kind == core.PatVar {
		out[p.Name] = true
	}
	for _, a := range p.Args {
		patternVars(a, out)
	}
}

// env is the environment of an assignment of draws: the parameters, the
// draws, and the deterministic bindings that read only assigned draws.
func (b *graphBuilder) env(assign map[string]int64) map[string]domains.Value {
	env := make(map[string]domains.Value, len(b.params)+len(b.binds))
	for k, x := range b.params {
		env[k] = x
	}
	for _, bd := range b.binds {
		if bd.draw {
			if x, ok := assign[bd.name]; ok {
				env[bd.name] = domains.Value{Kind: domains.VNat, Int: x}
			}
			continue
		}
		if !slices.ContainsFunc(bd.deps, func(d string) bool { _, ok := assign[d]; return !ok }) {
			if x, ok := b.ev.Eval(bd.term, env); ok {
				env[bd.name] = x
			}
		}
	}
	return env
}

// each visits every assignment of vars in row-major order.
func each(vars []string, card map[string]int, fn func(map[string]int64, int) error) error {
	size := 1
	for _, v := range vars {
		size *= card[v]
	}
	a := map[string]int64{}
	for i := range size {
		r := i
		for k := len(vars) - 1; k >= 0; k-- {
			a[vars[k]] = int64(r % card[vars[k]])
			r /= card[vars[k]]
		}
		if err := fn(a, i); err != nil {
			return err
		}
	}
	return nil
}

func (b *graphBuilder) tableSize(vars []string, extra int, at ir.Span) error {
	size := extra
	for _, v := range vars {
		size *= b.g.Card[v]
		if size > maxTable {
			return domains.Diagnostic(DiagCode, at, "a factor over %v has more than %d entries: the model is not compiled to a factor graph", vars, maxTable)
		}
	}
	return nil
}

func (b *graphBuilder) draw(name string, site *core.Term, dist func(map[string]domains.Value) (Dist, error), parents []string) error {
	if err := b.tableSize(parents, 1, site.Span); err != nil {
		return err
	}
	// The variable ranges over the largest support of its conditional
	// distributions.
	var ds []Dist
	card := 0
	if err := each(parents, b.g.Card, func(a map[string]int64, _ int) error {
		d, err := dist(b.env(a))
		if err != nil {
			return err
		}
		ds = append(ds, d)
		card = max(card, int(d.support()))
		return nil
	}); err != nil {
		return err
	}
	b.g.Vars = append(b.g.Vars, name)
	b.g.Card[name] = card
	b.g.Spans[name] = site.Span
	bd := &binding{name: name, draw: true}
	b.binds = append(b.binds, bd)
	b.byName[name] = bd
	if err := b.tableSize(parents, card, site.Span); err != nil {
		return err
	}
	f := Factor{Vars: append(slices.Clone(parents), name)}
	for _, d := range ds {
		for x := range int64(card) {
			f.Table = append(f.Table, big.NewRat(d.weight(x), d.mass()))
		}
	}
	b.g.Factors = append(b.g.Factors, f)
	return nil
}

func (b *graphBuilder) factor(vars []string, at ir.Span, weight func(map[string]domains.Value) (*big.Rat, error)) error {
	if err := b.tableSize(vars, 1, at); err != nil {
		return err
	}
	f := Factor{Vars: vars}
	if err := each(vars, b.g.Card, func(a map[string]int64, _ int) error {
		w, err := weight(b.env(a))
		if err != nil {
			return err
		}
		f.Table = append(f.Table, w)
		return nil
	}); err != nil {
		return err
	}
	b.g.Factors = append(b.g.Factors, f)
	return nil
}

// result adds the result variable: a deterministic function of the draws
// its expression reads.
func (b *graphBuilder) result(t *core.Term) error {
	deps := b.deps(t)
	if err := b.tableSize(deps, 1, t.Span); err != nil {
		return err
	}
	var keys []string
	byKey := map[string]domains.Value{}
	if err := each(deps, b.g.Card, func(a map[string]int64, _ int) error {
		x, ok := b.ev.Eval(t, b.env(a))
		if !ok {
			return domains.Diagnostic(DiagCode, t.Span, "%s does not evaluate at compile time", t)
		}
		k, err := resultKey(x, t.Span)
		if err != nil {
			return err
		}
		keys = append(keys, k)
		byKey[k] = x
		return nil
	}); err != nil {
		return err
	}
	distinct := slices.Clone(keys)
	slices.Sort(distinct)
	distinct = slices.Compact(distinct)
	b.g.Keys = distinct
	for _, k := range distinct {
		b.g.Results = append(b.g.Results, byKey[k])
	}
	b.g.Vars = append(b.g.Vars, ResultVar)
	b.g.Card[ResultVar] = len(distinct)
	b.g.Spans[ResultVar] = t.Span
	if err := b.tableSize(deps, len(distinct), t.Span); err != nil {
		return err
	}
	f := Factor{Vars: append(slices.Clone(deps), ResultVar)}
	for _, x := range keys {
		for _, r := range distinct {
			if r == x {
				f.Table = append(f.Table, big.NewRat(1, 1))
			} else {
				f.Table = append(f.Table, new(big.Rat))
			}
		}
	}
	b.g.Factors = append(b.g.Factors, f)
	return nil
}

func (g *Graph) at(f Factor, assign map[string]int64) *big.Rat {
	i := 0
	for _, v := range f.Vars {
		i = i*g.Card[v] + int(assign[v])
	}
	return f.Table[i]
}

// eliminate multiplies the factors over v and sums v out.
func (g *Graph) eliminate(fs []Factor, v string) []Factor {
	var touch, rest []Factor
	for _, f := range fs {
		if slices.Contains(f.Vars, v) {
			touch = append(touch, f)
		} else {
			rest = append(rest, f)
		}
	}
	if len(touch) == 0 {
		return fs
	}
	var vars []string
	for _, x := range g.Vars {
		if x != v && slices.ContainsFunc(touch, func(f Factor) bool { return slices.Contains(f.Vars, x) }) {
			vars = append(vars, x)
		}
	}
	out := Factor{Vars: vars}
	_ = each(vars, g.Card, func(a map[string]int64, _ int) error {
		sum := new(big.Rat)
		for x := range int64(g.Card[v]) {
			a[v] = x
			p := big.NewRat(1, 1)
			for _, f := range touch {
				p.Mul(p, g.at(f, a))
			}
			sum.Add(sum, p)
		}
		delete(a, v)
		out.Table = append(out.Table, sum)
		return nil
	})
	return append(rest, out)
}

// MinFillOrder is an elimination order of the draws by fewest fill-in
// edges, ties by declaration order (Kjærulff 1990).
func (g *Graph) MinFillOrder() []string {
	adj := map[string]map[string]bool{}
	for _, v := range g.Vars {
		adj[v] = map[string]bool{}
	}
	for _, f := range g.Factors {
		for _, a := range f.Vars {
			for _, b := range f.Vars {
				if a != b {
					adj[a][b] = true
				}
			}
		}
	}
	var left []string
	for _, v := range g.Vars {
		if v != ResultVar {
			left = append(left, v)
		}
	}
	var order []string
	for len(left) > 0 {
		best, bestFill := 0, -1
		for i, v := range left {
			ns := make([]string, 0, len(adj[v]))
			for u := range adj[v] {
				ns = append(ns, u)
			}
			sort.Strings(ns)
			fill := 0
			for a := range ns {
				for c := a + 1; c < len(ns); c++ {
					if !adj[ns[a]][ns[c]] {
						fill++
					}
				}
			}
			if bestFill < 0 || fill < bestFill {
				best, bestFill = i, fill
			}
		}
		v := left[best]
		for a := range adj[v] {
			for c := range adj[v] {
				if a != c {
					adj[a][c] = true
				}
			}
			delete(adj[a], v)
		}
		left = slices.Delete(left, best, best+1)
		order = append(order, v)
	}
	return order
}

// DeclarationOrder is the draws in the order the model makes them.
func (g *Graph) DeclarationOrder() []string {
	return slices.DeleteFunc(slices.Clone(g.Vars), func(v string) bool { return v == ResultVar })
}

// Eliminate computes the unnormalised distribution of the result by
// variable elimination in order: result index → weight, summing to the
// evidence.
func (g *Graph) Eliminate(order []string) ([]*big.Rat, error) {
	fs := slices.Clone(g.Factors)
	for _, v := range order {
		if v == ResultVar {
			return nil, fmt.Errorf("ppl: the result variable is not eliminated")
		}
		fs = g.eliminate(fs, v)
	}
	out := make([]*big.Rat, g.Card[ResultVar])
	for i := range out {
		p := big.NewRat(1, 1)
		a := map[string]int64{ResultVar: int64(i)}
		for _, f := range fs {
			if len(f.Vars) == 0 {
				p.Mul(p, f.Table[0])
				continue
			}
			p.Mul(p, g.at(f, a))
		}
		out[i] = p
	}
	return out, nil
}

// Posterior normalises an elimination's result: outcome (resultKey) →
// probability, and the evidence.
func (g *Graph) Posterior(unnormalised []*big.Rat) (map[string]*big.Rat, *big.Rat) {
	z := new(big.Rat)
	for _, w := range unnormalised {
		z.Add(z, w)
	}
	post := map[string]*big.Rat{}
	for i, w := range unnormalised {
		if w.Sign() == 0 {
			continue
		}
		p := new(big.Rat).Set(w)
		if z.Sign() > 0 {
			p.Quo(p, z)
		}
		post[g.Keys[i]] = p
	}
	return post, z
}

// Expect is Σ_r P(result = r, evidence)·leaf(r) from an elimination.
func (g *Graph) Expect(unnormalised []*big.Rat, leaf Leaf) (*big.Rat, error) {
	sum := new(big.Rat)
	for i, w := range unnormalised {
		f, err := leaf.Apply(g.Results[i])
		if err != nil {
			return nil, err
		}
		sum.Add(sum, new(big.Rat).Mul(w, f))
	}
	return sum, nil
}

// Structure is the data flow of a model whose body is a chain of lets
// ending in an application: the draws in order, the draws each draw's
// distribution reads (its causal parents), the draws each argument of the
// final application reads, through deterministic bindings, and every
// binding's direct reads.
type Structure struct {
	Draws   []string
	Spans   map[string]ir.Span
	Parents map[string][]string
	Result  *core.Term
	Args    [][]string
	// Order is every binding in order; Reads the earlier bindings each
	// binding (and ResultVar, the result) reads directly; Terms the value
	// of each deterministic binding.
	Order []string
	Reads map[string][]string
	Terms map[string]*core.Term
}

// directReads are the bindings among known that t reads.
func directReads(t *core.Term, known map[string]bool) []string {
	free := map[string]bool{}
	freeVars(t, map[string]bool{}, free)
	var out []string
	for n := range free {
		if known[n] {
			out = append(out, n)
		}
	}
	slices.Sort(out)
	return out
}

// DataFlow is the Structure of m; ok is false when m's body is not such
// a chain.
func DataFlow(v *domains.View, m Model) (Structure, bool) {
	b := &graphBuilder{v: v, byName: map[string]*binding{}, g: &Graph{Spans: map[string]ir.Span{}, Card: map[string]int{}}}
	s := Structure{Spans: map[string]ir.Span{}, Parents: map[string][]string{}, Reads: map[string][]string{}, Terms: map[string]*core.Term{}}
	known := map[string]bool{}
	t := m.Decl.Body
	for t.Kind == core.KLet && len(t.Args) == 2 && len(t.Binds) > 0 && t.Binds[0] != nil {
		name, rhs := t.Binds[0].Name, t.Args[0]
		h, args := typed.Applied(rhs)
		switch {
		case !performsProb(v, rhs.Effect):
			bd := &binding{name: name, term: rhs, deps: b.deps(rhs)}
			b.binds = append(b.binds, bd)
			b.byName[name] = bd
			s.Reads[name] = directReads(rhs, known)
			s.Terms[name] = rhs
		case (h == Lib+"sample" || h == Lib+"sampleParam") && len(args) == 1:
			s.Parents[name] = b.deps(args[0])
			s.Reads[name] = directReads(args[0], known)
			s.Draws = append(s.Draws, name)
			s.Spans[name] = rhs.Span
			b.g.Vars = append(b.g.Vars, name)
			bd := &binding{name: name, draw: true}
			b.binds = append(b.binds, bd)
			b.byName[name] = bd
		case h == Lib+"observe" || h == Lib+"condition" || h == Lib+"score":
			t = t.Args[1]
			continue
		default:
			return Structure{}, false
		}
		known[name] = true
		s.Order = append(s.Order, name)
		t = t.Args[1]
	}
	if performsProb(v, t.Effect) {
		return Structure{}, false
	}
	s.Result = t
	s.Reads[ResultVar] = directReads(t, known)
	_, args := typed.Applied(t)
	for _, a := range args {
		s.Args = append(s.Args, b.deps(a))
	}
	return s, true
}

// Replay evaluates a straight-line model's deterministic bindings and
// its result with its draws fixed (conditions are not applied): the
// environment and the result, ok false when a value does not evaluate.
func Replay(v *domains.View, m Model, args map[string]domains.Value, draws map[string]int64) (map[string]domains.Value, domains.Value, bool) {
	ev := v.Evaluator()
	env := map[string]domains.Value{}
	for k, x := range args {
		env[k] = x
	}
	t := m.Decl.Body
	for t.Kind == core.KLet && len(t.Args) == 2 && len(t.Binds) > 0 && t.Binds[0] != nil {
		name, rhs := t.Binds[0].Name, t.Args[0]
		h, _ := typed.Applied(rhs)
		switch {
		case !performsProb(v, rhs.Effect):
			x, ok := ev.Eval(rhs, env)
			if !ok {
				return nil, domains.Value{}, false
			}
			env[name] = x
		case h == Lib+"sample" || h == Lib+"sampleParam":
			x, ok := draws[name]
			if !ok {
				return nil, domains.Value{}, false
			}
			env[name] = domains.Value{Kind: domains.VNat, Int: x}
		}
		t = t.Args[1]
	}
	r, ok := ev.Eval(t, env)
	return env, r, ok
}
