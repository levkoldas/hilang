// Package ppl implements the probabilistic-programming passes of §39.3 on
// models written in HILANG. A model is a function whose row has the Prob
// effect of std::dist: it draws with `sample d`, conditions with
// `observe d x`, `condition b` and `score w t`, may draw `sampleParam θ`
// for a parameter θ in thousandths, and returns a first-order value: a
// number, a Boolean, a string or a constructor applied to them (std::fair's
// Decision), its outcomes compared structurally. Programs run inference
// with std::dist's handlers (`handle enumerate with indicator 1 model`);
// expectations (`indicator`, `real`) and `@[posterior(v, lo, hi)]` read a
// numeric result. The passes read the model's own CORE: they run it with
// exact rational weights (the reference semantics of `enumerate`), compile
// it to a factor graph when its draws are a straight-line chain, and
// compile inference sites to code.
package ppl

import (
	"fmt"
	"math/big"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the probabilistic passes.
const DiagCode = "domain-ppl"

// Lib is the path of the library the models use.
const Lib = "std::dist::"

// maxRuns bounds the runs one enumeration visits: a model whose
// enumeration is larger is not compiled at compile time.
const maxRuns = 1 << 20

// maxDepth bounds the nesting of model calls (recursive models).
const maxDepth = 64

// Model is a probabilistic model of the module.
type Model struct {
	Decl *core.Decl
	// Params are the model's parameters; Theta reports, per parameter,
	// whether it is only ever the argument of sampleParam (a parameter
	// the model's distribution is a polynomial in).
	Params []*core.Binding
	Theta  []bool
}

// Name is the model's declaration name.
func (m Model) Name() string { return m.Decl.Name }

// Span is the model's declaration span.
func (m Model) Span() ir.Span { return m.Decl.Span }

// probLabel reports whether a row label is an operation of std::dist's
// Prob (an imported effect keeps its name).
func probLabel(v *domains.View, label string) bool {
	eff := core.OperationEffect(label)
	if eff == Lib+"Prob" {
		return true
	}
	return eff == "Prob" && importsLib(v)
}

// importsLib reports whether the module imports std::dist, whose effect
// keeps its name Prob in the module.
func importsLib(v *domains.View) bool {
	return slices.ContainsFunc(v.Data.Decls, func(d core.Decl) bool { return d.Kind == "import" && d.Name+"::" == Lib })
}

func performsProb(v *domains.View, r core.Row) bool {
	return slices.ContainsFunc(r.Labels, func(l string) bool { return probLabel(v, l) })
}

// Models returns the module's models in declaration order.
func Models(v *domains.View) []Model {
	var out []Model
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil || strings.Contains(d.Name, "::") || !performsProb(v, d.Effect) {
			continue
		}
		m := Model{Decl: d, Params: d.Params, Theta: make([]bool, len(d.Params))}
		for j, p := range d.Params {
			m.Theta[j] = p != nil && thetaOnly(d.Body, p.Name)
		}
		out = append(out, m)
	}
	return out
}

// thetaOnly reports whether every occurrence of name in t is the argument
// of sampleParam.
func thetaOnly(t *core.Term, name string) bool {
	used, ok := false, true
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil || !ok {
			return
		}
		if h, args := typed.Applied(t); h == Lib+"sampleParam" && len(args) == 1 && args[0].Kind == core.KVar && args[0].Name == name {
			used = true
			return
		}
		if t.Kind == core.KVar && t.Name == name {
			ok = false
			return
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, c := range t.Cases {
			walk(c.Body)
		}
	}
	walk(t)
	return used && ok
}

// Choice is one draw of a run: the let-bound name of the draw (or "")
// and the value drawn.
type Choice struct {
	Name  string
	Span  ir.Span
	Value int64
}

// algebra is what a run computes: an enumeration combines the runs of
// a model through it.
type algebra[W any] interface {
	zero() W
	leaf(x domains.Value, choices []Choice) (W, error)
	// flip is the choice of a with probability w/t, else b.
	flip(w, t int64, a, b W) W
	// param is the choice of a with probability θ/1000 (θ the value of
	// the parameter, or symbolic).
	param(theta int64, a, b W) W
	// factor weights a by w/t.
	factor(w, t int64, a W) W
}

// interp runs a model's CORE body with every draw enumerated.
type interp[W any] struct {
	v       *domains.View
	ev      *domains.Evaluator
	alg     algebra[W]
	choices []Choice
	runs    int
	depth   int
	// symbolic marks parameters whose value is symbolic (the algebra's
	// variable): their sampleParam draws pass theta 0.
	symbolic map[string]bool
}

func newInterp[W any](v *domains.View, alg algebra[W]) *interp[W] {
	return &interp[W]{v: v, ev: v.Evaluator(), alg: alg}
}

type cont[W any] func(domains.Value) (W, error)

var unit = domains.Value{Kind: domains.VTerm, Term: &core.Term{Kind: core.KUnit}}

// Run enumerates the model applied to args (bound by parameter name).
func (in *interp[W]) Run(m Model, args map[string]domains.Value) (W, error) {
	env := map[string]domains.Value{}
	for k, x := range args {
		env[k] = x
	}
	return in.run(m.Decl.Body, env, func(x domains.Value) (W, error) {
		in.runs++
		if in.runs > maxRuns {
			return in.alg.zero(), domains.Diagnostic(DiagCode, m.Span(), "%s has more than %d runs: its enumeration is not compiled", m.Name(), maxRuns)
		}
		return in.alg.leaf(x, in.choices)
	})
}

func (in *interp[W]) effectful(t *core.Term) bool { return performsProb(in.v, t.Effect) }

func (in *interp[W]) pure(t *core.Term, env map[string]domains.Value, k cont[W]) (W, error) {
	x, ok := in.ev.Eval(t, env)
	if !ok {
		if t.Kind == core.KUnit {
			return k(unit)
		}
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "%s does not evaluate at compile time: a model computes with total functions over constants", t)
	}
	return k(x)
}

func (in *interp[W]) run(t *core.Term, env map[string]domains.Value, k cont[W]) (W, error) {
	if t == nil {
		return in.alg.zero(), fmt.Errorf("ppl: missing term")
	}
	if !in.effectful(t) && t.Kind != core.KVar {
		return in.pure(t, env, k)
	}
	switch t.Kind {
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			break
		}
		name := t.Binds[0].Name
		return in.run(t.Args[0], env, func(x domains.Value) (W, error) {
			if isDraw(t.Args[0]) && len(in.choices) > 0 && in.choices[len(in.choices)-1].Name == "" {
				in.choices[len(in.choices)-1].Name = name
			}
			return in.run(t.Args[1], with(env, name, x), k)
		})
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		return in.run(t.Args[0], env, func(c domains.Value) (W, error) {
			if c.Kind != domains.VBool {
				return in.alg.zero(), domains.Diagnostic(DiagCode, t.Args[0].Span, "condition %s is not a Bool", t.Args[0])
			}
			if c.Bool {
				return in.run(t.Args[1], env, k)
			}
			return in.run(t.Args[2], env, k)
		})
	case core.KMatch:
		if len(t.Args) != 1 {
			break
		}
		return in.run(t.Args[0], env, func(s domains.Value) (W, error) {
			for _, c := range t.Cases {
				if c == nil {
					continue
				}
				if bound, ok := domains.Match(c.Pattern, s, env); ok {
					return in.run(c.Body, bound, k)
				}
			}
			return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "no case matches %s", s)
		})
	case core.KVar:
		if d := in.v.Decl(t.Name); d != nil && d.Kind == "fn" && d.Body != nil && len(d.Params) == 0 && performsProb(in.v, d.Effect) {
			return in.call(t, d, nil, k)
		}
		return in.pure(t, env, k)
	case core.KPerform:
		return in.perform(t, env, k)
	case core.KApp:
		return in.app(t, env, k)
	case core.KPrim:
		return in.args(t.Args, env, nil, func(xs []domains.Value) (W, error) {
			return in.pure(substituted(t, 0), bindArgs(env, xs), k)
		})
	}
	return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "a model cannot perform %s here: draws and conditions are let-bound, branch or call arguments", t)
}

// isDraw reports whether t is a draw (sample or sampleParam).
func isDraw(t *core.Term) bool {
	h, _ := typed.Applied(t)
	return h == Lib+"sample" || h == Lib+"sampleParam"
}

// args runs terms in order, collecting their values.
func (in *interp[W]) args(ts []*core.Term, env map[string]domains.Value, acc []domains.Value, k func([]domains.Value) (W, error)) (W, error) {
	if len(acc) == len(ts) {
		return k(acc)
	}
	return in.run(ts[len(acc)], env, func(x domains.Value) (W, error) {
		return in.args(ts, env, append(slices.Clone(acc), x), k)
	})
}

// argVar names the i-th evaluated argument of a rebuilt application.
func argVar(i int) string { return fmt.Sprintf("arg%%%d", i) }

// substituted is t with its arguments from index from replaced by the
// variables argVar(0), argVar(1), … .
func substituted(t *core.Term, from int) *core.Term {
	c := *t
	c.Args = slices.Clone(t.Args)
	for i := from; i < len(c.Args); i++ {
		c.Args[i] = &core.Term{Kind: core.KVar, Name: argVar(i - from), Type: t.Args[i].Type, Span: t.Args[i].Span}
	}
	c.Effect = core.Row{}
	return &c
}

func bindArgs(env map[string]domains.Value, xs []domains.Value) map[string]domains.Value {
	out := make(map[string]domains.Value, len(env)+len(xs))
	for k, x := range env {
		out[k] = x
	}
	for i, x := range xs {
		out[argVar(i)] = x
	}
	return out
}

func with(env map[string]domains.Value, name string, x domains.Value) map[string]domains.Value {
	out := make(map[string]domains.Value, len(env)+1)
	for k, y := range env {
		out[k] = y
	}
	out[name] = x
	return out
}

func (in *interp[W]) app(t *core.Term, env map[string]domains.Value, k cont[W]) (W, error) {
	head, _ := typed.Applied(t)
	runtime := typed.Call{Term: t}.Args()
	first := len(t.Args) - len(runtime)
	return in.args(runtime, env, nil, func(xs []domains.Value) (W, error) {
		switch head {
		case Lib + "sample":
			d, err := readDist(xs[0], runtime[0].Span)
			if err != nil {
				return in.alg.zero(), err
			}
			return in.sample(t, d, k)
		case Lib + "sampleParam":
			theta, err := in.paramValue(runtime[0], xs[0])
			if err != nil {
				return in.alg.zero(), err
			}
			return in.flipParam(t, theta, true, k)
		case Lib + "observe":
			d, err := readDist(xs[0], runtime[0].Span)
			if err != nil {
				return in.alg.zero(), err
			}
			x, err := intValue(xs[1], runtime[1].Span, "an observation")
			if err != nil {
				return in.alg.zero(), err
			}
			if x < 0 || x >= d.support() {
				return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "observes %d outside the support of %s (%d outcomes): the run would have weight zero", x, d, d.support())
			}
			r, err := k(unit)
			return in.alg.factor(d.weight(x), d.mass(), r), err
		case Lib + "condition":
			if xs[0].Kind != domains.VBool {
				return in.alg.zero(), domains.Diagnostic(DiagCode, runtime[0].Span, "condition %s is not a Bool", runtime[0])
			}
			if !xs[0].Bool {
				return in.alg.zero(), nil
			}
			return k(unit)
		case Lib + "score":
			return in.factor(t, xs[0], xs[1], k)
		}
		if d := in.v.Decl(head); d != nil && d.Kind == "fn" && d.Body != nil && performsProb(in.v, d.Effect) {
			return in.call(t, d, xs, k)
		}
		return in.pure(substituted(t, first), bindArgs(env, xs), k)
	})
}

// call runs the model or library function d on the values xs.
func (in *interp[W]) call(t *core.Term, d *core.Decl, xs []domains.Value, k cont[W]) (W, error) {
	var runtime []*core.Binding
	for _, p := range d.Params {
		if p != nil && p.Mult != ir.Erased {
			runtime = append(runtime, p)
		}
	}
	if len(runtime) != len(xs) {
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "%s is applied to %d arguments, it takes %d", d.Name, len(xs), len(runtime))
	}
	if in.depth >= maxDepth {
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "model calls nest deeper than %d: enumeration needs a model with finitely many runs", maxDepth)
	}
	env := map[string]domains.Value{}
	for i, p := range runtime {
		env[p.Name] = xs[i]
	}
	for _, p := range d.Params {
		if p != nil && p.Mult == ir.Erased {
			env[p.Name] = domains.Value{Kind: domains.VTerm, Term: &core.Term{Kind: core.KCon, Name: "Unit"}}
		}
	}
	in.depth++
	r, err := in.run(d.Body, env, func(x domains.Value) (W, error) {
		in.depth--
		defer func() { in.depth++ }()
		return k(x)
	})
	in.depth--
	return r, err
}

func (in *interp[W]) perform(t *core.Term, env map[string]domains.Value, k cont[W]) (W, error) {
	if !probLabel(in.v, t.Name) {
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "a model performs only Prob; %s is not compiled", t.Name)
	}
	return in.args(t.Args, env, nil, func(xs []domains.Value) (W, error) {
		switch core.OperationName(t.Name) {
		case "reject":
			return in.alg.zero(), nil
		case "flip":
			w, err := intValue(xs[0], t.Span, "a flip weight")
			if err != nil {
				return in.alg.zero(), err
			}
			n, err := intValue(xs[1], t.Span, "a flip total")
			if err != nil {
				return in.alg.zero(), err
			}
			if n <= 0 || w < 0 || w > n {
				return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "flip(%d, %d) is not a probability: it needs 0 ≤ w ≤ t and t > 0", w, n)
			}
			return in.flip(w, n, func(b bool) (W, error) { return k(domains.Value{Kind: domains.VBool, Bool: b}) })
		case "flipParam":
			theta, err := in.paramValue(t.Args[0], xs[0])
			if err != nil {
				return in.alg.zero(), err
			}
			return in.flipParam(t, theta, false, k)
		case "factor":
			return in.factor(t, xs[0], xs[1], k)
		}
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "unknown operation %s", t.Name)
	})
}

func (in *interp[W]) factor(t *core.Term, wv, tv domains.Value, k cont[W]) (W, error) {
	w, err := intValue(wv, t.Span, "a factor weight")
	if err != nil {
		return in.alg.zero(), err
	}
	n, err := intValue(tv, t.Span, "a factor total")
	if err != nil {
		return in.alg.zero(), err
	}
	if n <= 0 || w < 0 {
		return in.alg.zero(), domains.Diagnostic(DiagCode, t.Span, "factor %d/%d is not a weight: it needs w ≥ 0 and t > 0", w, n)
	}
	r, err := k(unit)
	return in.alg.factor(w, n, r), err
}

// paramValue is the value of a sampleParam argument: symbolic (−1) for a
// parameter the algebra treats as its variable.
func (in *interp[W]) paramValue(arg *core.Term, x domains.Value) (int64, error) {
	if arg.Kind == core.KVar && in.symbolic[arg.Name] {
		return -1, nil
	}
	theta, err := intValue(x, arg.Span, "a parameter")
	if err != nil {
		return 0, err
	}
	if theta < 0 || theta > 1000 {
		return 0, domains.Diagnostic(DiagCode, arg.Span, "parameter %d is not a probability in thousandths (0 … 1000)", theta)
	}
	return theta, nil
}

func (in *interp[W]) flip(w, n int64, k func(bool) (W, error)) (W, error) {
	a, err := k(true)
	if err != nil {
		return a, err
	}
	b, err := k(false)
	if err != nil {
		return b, err
	}
	return in.alg.flip(w, n, a, b), nil
}

// choose runs k on a draw's value, recording it.
func (in *interp[W]) choose(t *core.Term, x int64, k cont[W]) (W, error) {
	in.choices = append(in.choices, Choice{Span: t.Span, Value: x})
	r, err := k(domains.Value{Kind: domains.VNat, Int: x})
	in.choices = in.choices[:len(in.choices)-1]
	return r, err
}

func (in *interp[W]) flipParam(t *core.Term, theta int64, draw bool, k cont[W]) (W, error) {
	branch := func(b bool) (W, error) {
		if !draw {
			return k(domains.Value{Kind: domains.VBool, Bool: b})
		}
		x := int64(0)
		if b {
			x = 1
		}
		return in.choose(t, x, k)
	}
	a, err := branch(true)
	if err != nil {
		return a, err
	}
	b, err := branch(false)
	if err != nil {
		return b, err
	}
	return in.alg.param(theta, a, b), nil
}

// sample draws from d as std::dist's sample does: a chain of flips, each
// between one outcome and the rest of the mass.
func (in *interp[W]) sample(t *core.Term, d Dist, k cont[W]) (W, error) {
	if err := d.check(t.Span); err != nil {
		return in.alg.zero(), err
	}
	switch d.Kind {
	case Bernoulli:
		return in.flip(d.P, 1000, func(b bool) (W, error) {
			if b {
				return in.choose(t, 1, k)
			}
			return in.choose(t, 0, k)
		})
	case Uniform:
		var from func(i int64) (W, error)
		from = func(i int64) (W, error) {
			if i+1 >= d.N {
				return in.choose(t, i, k)
			}
			return in.flip(1, d.N-i, func(b bool) (W, error) {
				if b {
					return in.choose(t, i, k)
				}
				return from(i + 1)
			})
		}
		return from(0)
	}
	var from func(i int, rest int64) (W, error)
	from = func(i int, rest int64) (W, error) {
		if i+1 >= len(d.Weights) {
			return in.choose(t, int64(i), k)
		}
		w := d.Weights[i]
		return in.flip(w, rest, func(b bool) (W, error) {
			if b {
				return in.choose(t, int64(i), k)
			}
			return from(i+1, rest-w)
		})
	}
	return from(0, d.mass())
}

func intValue(x domains.Value, at ir.Span, what string) (int64, error) {
	if x.Kind != domains.VInt && x.Kind != domains.VNat {
		return 0, domains.Diagnostic(DiagCode, at, "%s must be an integer, found %s", what, x)
	}
	return x.Int, nil
}

// resultKey is the outcome a model's result stands for. A result is a
// first-order value — an integer, a Boolean, a string, or a constructor
// applied to such values (a structure such as std::fair's Decision) — and
// two results are the same outcome when they are structurally equal (an
// Int and a Nat of the same number included).
func resultKey(x domains.Value, at ir.Span) (string, error) {
	if !firstOrder(x) {
		return "", domains.Diagnostic(DiagCode, at, "a model's result must be a first-order value (a number, a Boolean, a string or a constructor applied to them), found %s", x)
	}
	return x.String(), nil
}

func firstOrder(x domains.Value) bool {
	switch x.Kind {
	case domains.VInt, domains.VNat, domains.VBool, domains.VStr:
		return true
	case domains.VCtor:
		for _, f := range x.Fields {
			if !firstOrder(f) {
				return false
			}
		}
		return true
	}
	return false
}

// numericKey is the outcome of the integer result n.
func numericKey(n int64) string { return strconv.FormatInt(n, 10) }

// rat is the exact algebra: the run's probability times its weight
// times leaf of its result, summed.
type rat struct {
	leafFn func(domains.Value) (*big.Rat, error)
}

func (rat) zero() *big.Rat { return new(big.Rat) }
func (r rat) leaf(x domains.Value, _ []Choice) (*big.Rat, error) {
	return r.leafFn(x)
}
func (rat) flip(w, t int64, a, b *big.Rat) *big.Rat {
	out := new(big.Rat).Mul(a, big.NewRat(w, t))
	return out.Add(out, new(big.Rat).Mul(b, big.NewRat(t-w, t)))
}
func (r rat) param(theta int64, a, b *big.Rat) *big.Rat { return r.flip(theta, 1000, a, b) }
func (rat) factor(w, t int64, a *big.Rat) *big.Rat {
	return new(big.Rat).Mul(a, big.NewRat(w, t))
}

// Leaf is a result function of an inference site: indicator v, always or
// real.
type Leaf struct {
	Name string // "indicator", "always", "real"
	V    int64  // indicator's value
}

func (l Leaf) String() string {
	if l.Name == "indicator" {
		return fmt.Sprintf("indicator %d", l.V)
	}
	return l.Name
}

// Apply is the leaf's value on a result.
func (l Leaf) Apply(x domains.Value) (*big.Rat, error) {
	switch l.Name {
	case "always":
		return big.NewRat(1, 1), nil
	}
	n, err := intValue(x, x.Span, "a model's result")
	if err != nil {
		return nil, err
	}
	if l.Name == "real" {
		return new(big.Rat).SetInt64(n), nil
	}
	if n == l.V {
		return big.NewRat(1, 1), nil
	}
	return new(big.Rat), nil
}

// Expect is Σ over the runs of m applied to args of the run's probability
// times its weight times leaf of its result: what `handle enumerate with
// leaf (m args)` computes, exactly.
func Expect(v *domains.View, m Model, args map[string]domains.Value, leaf Leaf) (*big.Rat, error) {
	in := newInterp[*big.Rat](v, rat{leafFn: leaf.Apply})
	return in.Run(m, args)
}

// Outcome is one run of a model: its draws, its result and its
// probability times weight.
type Outcome struct {
	Choices []Choice
	Result  domains.Value
	Weight  *big.Rat
}

// runs is the algebra of the runs themselves.
type runs struct{}

func (runs) zero() []Outcome { return nil }
func (runs) leaf(x domains.Value, cs []Choice) ([]Outcome, error) {
	return []Outcome{{Choices: slices.Clone(cs), Result: x, Weight: big.NewRat(1, 1)}}, nil
}
func scaleRuns(os []Outcome, w, t int64) []Outcome {
	if w == 0 {
		return nil
	}
	out := make([]Outcome, len(os))
	for i, o := range os {
		o.Weight = new(big.Rat).Mul(o.Weight, big.NewRat(w, t))
		out[i] = o
	}
	return out
}
func (runs) flip(w, t int64, a, b []Outcome) []Outcome {
	return append(scaleRuns(a, w, t), scaleRuns(b, t-w, t)...)
}
func (r runs) param(theta int64, a, b []Outcome) []Outcome { return r.flip(theta, 1000, a, b) }
func (runs) factor(w, t int64, a []Outcome) []Outcome      { return scaleRuns(a, w, t) }

// Runs enumerates the runs of m applied to args with positive weight.
func Runs(v *domains.View, m Model, args map[string]domains.Value) ([]Outcome, error) {
	in := newInterp[[]Outcome](v, runs{})
	return in.Run(m, args)
}

// Posterior is the distribution of a model's result given its
// conditions, by enumeration: outcome (resultKey) → probability, and the
// evidence (the total weight).
func Posterior(os []Outcome) (map[string]*big.Rat, *big.Rat, error) {
	z := new(big.Rat)
	post := map[string]*big.Rat{}
	for _, o := range os {
		k, err := resultKey(o.Result, o.Result.Span)
		if err != nil {
			return nil, nil, err
		}
		if post[k] == nil {
			post[k] = new(big.Rat)
		}
		post[k].Add(post[k], o.Weight)
		z.Add(z, o.Weight)
	}
	if z.Sign() > 0 {
		for _, p := range post {
			p.Quo(p, z)
		}
	}
	return post, z, nil
}
