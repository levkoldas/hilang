// Package causal implements the structural-causal-model passes of §23.5
// on std::dist models. A structural causal model is a model with one
// parameter `(doX : Option Int)`: its draws are independent exogenous
// noises, its other bindings deterministic mechanisms, and exactly one
// binding, the treatment, is `mechanism doX e` — e when doX is None, the
// forced value under the intervention do(X = v) when it is Some v. An
// interventional query is an inference site on `m (Some v)`.
package causal

import (
	"fmt"
	"math"
	"math/big"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ppl"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// DiagCode is the diagnostic code of the causal passes.
const DiagCode = "domain-causal"

// SCM is a structural causal model of the module.
type SCM struct {
	Model     ppl.Model
	Param     string
	Treatment string
	Flow      ppl.Structure
}

func option(name string) bool {
	return name == "std::option::Option"
}

// SCMs returns the module's structural causal models, checked
// (scm-typecheck): the model is a straight-line chain, its draws read no
// other variable (independent noise: the model is Markovian, so
// interventions and counterfactuals are identified), and exactly one
// binding is the mechanism of the parameter.
func SCMs(v *domains.View) ([]SCM, error) {
	var out []SCM
	for _, m := range ppl.Models(v) {
		if len(m.Params) != 1 || !option(typed.Head(m.Params[0].Type)) {
			continue
		}
		s := SCM{Model: m, Param: m.Params[0].Name}
		flow, ok := ppl.DataFlow(v, m)
		if !ok {
			return nil, domains.Diagnostic(DiagCode, m.Span(), "%s is not a chain of draws and mechanisms: an SCM binds each variable once", m.Name())
		}
		s.Flow = flow
		for _, d := range flow.Draws {
			if len(flow.Reads[d]) != 0 {
				return nil, domains.Diagnostic(DiagCode, flow.Spans[d], "%s: the draw %s reads %v; exogenous noise is independent (write the dependence as a mechanism of noise)", m.Name(), d, flow.Reads[d])
			}
		}
		for _, name := range flow.Order {
			t := flow.Terms[name]
			if t == nil {
				continue
			}
			h, args := typed.Applied(t)
			if h == ppl.Lib+"mechanism" && len(args) == 2 && args[0].Kind == core.KVar && args[0].Name == s.Param {
				if s.Treatment != "" {
					return nil, domains.Diagnostic(DiagCode, t.Span, "%s intervenes on %s and %s: an SCM has one treatment per intervention parameter", m.Name(), s.Treatment, name)
				}
				s.Treatment = name
			}
		}
		if s.Treatment == "" {
			return nil, domains.Diagnostic(DiagCode, m.Span(), "%s takes an intervention %s but binds no `mechanism %s e`", m.Name(), s.Param, s.Param)
		}
		out = append(out, s)
	}
	return out, nil
}

func none() domains.Value { return domains.Value{Kind: domains.VCtor, Name: "std::option::None"} }

func some(x int64) domains.Value {
	return domains.Value{Kind: domains.VCtor, Name: "std::option::Some", Fields: []domains.Value{{Kind: domains.VInt, Int: x}}}
}

// deps are the draws a binding reads transitively, with the bindings of
// cut opaque.
func (s SCM) deps(name string, cut string) map[string]bool {
	out := map[string]bool{}
	var walk func(n string)
	walk = func(n string) {
		for _, r := range s.Flow.Reads[n] {
			if r == cut {
				continue
			}
			if slices.Contains(s.Flow.Draws, r) {
				out[r] = true
			}
			walk(r)
		}
	}
	walk(name)
	return out
}

// AdjustmentSet is the back-door set: the noises the treatment's
// mechanism reads that the result reads other than through the
// treatment (its confounders); the treatment's private noise is left out,
// which keeps every treatment value possible in each stratum.
func (s SCM) AdjustmentSet() []string {
	tx := s.deps(s.Treatment, "")
	ty := s.deps(ppl.ResultVar, s.Treatment)
	var z []string
	for _, d := range s.Flow.Draws {
		if tx[d] && ty[d] {
			z = append(z, d)
		}
	}
	return z
}

type outcome struct {
	draws  map[string]int64
	env    map[string]domains.Value
	result domains.Value
	weight *big.Rat
}

func (s SCM) runs(v *domains.View, arg domains.Value) ([]outcome, error) {
	args := map[string]domains.Value{s.Param: arg}
	os, err := ppl.Runs(v, s.Model, args)
	if err != nil {
		return nil, err
	}
	out := make([]outcome, 0, len(os))
	for _, o := range os {
		draws := map[string]int64{}
		for _, c := range o.Choices {
			draws[c.Name] = c.Value
		}
		env, r, ok := ppl.Replay(v, s.Model, args, draws)
		if !ok {
			return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "%s does not evaluate on the draws %v", s.Model.Name(), draws)
		}
		out = append(out, outcome{draws: draws, env: env, result: r, weight: o.Weight})
	}
	return out, nil
}

func key(draws map[string]int64, z []string) string {
	k := ""
	for _, d := range z {
		k += d + "=" + strconv.FormatInt(draws[d], 10) + ";"
	}
	return k
}

// Adjust is the back-door estimate of E[leaf(result) | do(treatment = x)]
// from the observational model (the parameter None): Σ_z P(z)·E[leaf(Y) |
// X = x, Z = z].
func (s SCM) Adjust(v *domains.View, x int64, leaf ppl.Leaf) (*big.Rat, []string, error) {
	z := s.AdjustmentSet()
	os, err := s.runs(v, none())
	if err != nil {
		return nil, nil, err
	}
	pz := map[string]*big.Rat{}
	num := map[string]*big.Rat{}
	den := map[string]*big.Rat{}
	total := new(big.Rat)
	for _, o := range os {
		k := key(o.draws, z)
		add(pz, k, o.weight)
		total.Add(total, o.weight)
		if tx := o.env[s.Treatment]; tx.Int == x {
			f, err := leaf.Apply(o.result)
			if err != nil {
				return nil, nil, err
			}
			add(num, k, new(big.Rat).Mul(o.weight, f))
			add(den, k, o.weight)
		}
	}
	sum := new(big.Rat)
	for k, p := range pz {
		if den[k] == nil || den[k].Sign() == 0 {
			return nil, z, domains.Diagnostic(DiagCode, s.Model.Span(), "%s: the treatment never takes %d in the stratum %s: the back-door adjustment over %v is not positive", s.Model.Name(), x, k, z)
		}
		term := new(big.Rat).Quo(num[k], den[k])
		sum.Add(sum, term.Mul(term, new(big.Rat).Quo(p, total)))
	}
	return sum, z, nil
}

func add(m map[string]*big.Rat, k string, w *big.Rat) {
	if m[k] == nil {
		m[k] = new(big.Rat)
	}
	m[k].Add(m[k], w)
}

func floatTerm(r *big.Rat) string {
	f, _ := r.Float64()
	if f == 0 {
		return "0.0"
	}
	return fmt.Sprintf("float_from_bits %d", int64(math.Float64bits(f)))
}

// DoTransform is causal-do-transform: every inference site `handle
// enumerate with leaf (m (Some x))` on an SCM without conditions is an
// interventional query; it is identified by the back-door adjustment from
// the observational model, checked equal to graph surgery (running the
// model under the intervention), and replaced by a generated constant.
func DoTransform(v *domains.View) (core.ModuleData, []any, error) {
	scms, err := SCMs(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	byName := map[string]SCM{}
	for _, s := range scms {
		byName[s.Model.Name()] = s
	}
	sites, err := ppl.Sites(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	replace := map[*core.Term]*core.Term{}
	made := map[string]*core.Decl{}
	var record []any
	for _, site := range sites {
		s, ok := byName[site.Model.Name()]
		if !ok || site.Handler != "enumerate" || site.Const == nil || conditioned(s) {
			continue
		}
		arg := site.Const[s.Param]
		if typed.Ctor(arg) != "Some" || len(arg.Fields) != 1 {
			continue
		}
		x := arg.Fields[0].Int
		adjusted, z, err := s.Adjust(v, x, site.Leaf)
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		surgery, err := ppl.Expect(v, site.Model, site.Const, site.Leaf)
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		if adjusted.Cmp(surgery) != 0 {
			return core.ModuleData{}, nil, domains.Diagnostic(DiagCode, site.Term.Span, "the back-door adjustment over %v gives %s, the intervention %s: the effect is not identified by it", z, adjusted.RatString(), surgery.RatString())
		}
		k := fmt.Sprintf("%s|%d|%s", s.Model.Name(), x, site.Leaf)
		d := made[k]
		if d == nil {
			name := domains.FreshName(&out, fmt.Sprintf("%s_do%d_%s", s.Model.Name(), x, leafIdent(site.Leaf)))
			gen, err := splice.Elaborate(fmt.Sprintf("module generated::%s where\n  total fn %s : Float = %s\n", name, name, floatTerm(adjusted)))
			if err != nil {
				return core.ModuleData{}, nil, domains.Diagnostic(DiagCode, site.Term.Span, "%v", err)
			}
			if _, err := splice.Add(&out, gen, site.Term.Span); err != nil {
				return core.ModuleData{}, nil, err
			}
			d = typed.Decl(&out, name)
			made[k] = d
		}
		replace[site.Term] = domains.FnRef(d, site.Term.Span)
		record = append(record, map[string]any{"model": s.Model.Name(), "do": uint64(x), "leaf": site.Leaf.String(),
			"adjust_for": z, "value": adjusted.RatString(), "function": d.Name})
	}
	if len(record) == 0 {
		return core.ModuleData{}, nil, nil
	}
	md, _ := typed.Rewrite(&out, func(t *core.Term) *core.Term {
		if r := replace[t]; r != nil {
			return r
		}
		return t
	})
	return md, record, nil
}

func leafIdent(l ppl.Leaf) string {
	if l.Name == "indicator" {
		return fmt.Sprintf("indicator%d", l.V)
	}
	return l.Name
}

// conditioned reports whether the SCM observes evidence.
func conditioned(s SCM) bool {
	found := false
	typed.Walk(s.Model.Decl.Body, func(t *core.Term) {
		h, _ := typed.Applied(t)
		if h == ppl.Lib+"observe" || h == ppl.Lib+"condition" || h == ppl.Lib+"score" {
			found = true
		}
	})
	return found
}

// Counterfactual is P(result_{treatment ← x} = y | the model's
// conditions) by abduction, action and prediction (Pearl 2009, §7.1):
// the posterior over the noises given the factual conditions, then each
// noise assignment replayed under do(treatment = x) without them.
func (s SCM) Counterfactual(v *domains.View, x, y int64) (*big.Rat, error) {
	os, err := s.runs(v, none())
	if err != nil {
		return nil, err
	}
	num, den := new(big.Rat), new(big.Rat)
	args := map[string]domains.Value{s.Param: some(x)}
	for _, o := range os {
		_, r, ok := ppl.Replay(v, s.Model, args, o.draws)
		if !ok || (r.Kind != domains.VInt && r.Kind != domains.VNat) {
			return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "%s does not evaluate under do(%s = %d)", s.Model.Name(), s.Treatment, x)
		}
		den.Add(den, o.weight)
		if r.Int == y {
			num.Add(num, o.weight)
		}
	}
	if den.Sign() == 0 {
		return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "%s: the factual conditions have probability zero", s.Model.Name())
	}
	return num.Quo(num, den), nil
}

// CheckCounterfactuals is counterfactual-check: each `@[counterfactual(x,
// y, lo, hi)]` of an SCM states that, given its conditions, the result
// would have been y with probability in [lo, hi] thousandths had the
// treatment been x.
func CheckCounterfactuals(v *domains.View, s SCM) (map[string]string, error) {
	out := map[string]string{}
	for _, a := range s.Model.Decl.Attributes {
		if domains.AttributeName(a) != "counterfactual" {
			continue
		}
		args := domains.AttributeArgs(a)
		if len(args) != 4 {
			return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "@[counterfactual(x, y, lo, hi)] takes the treatment value, the result and bounds in thousandths")
		}
		var n [4]int64
		for i, t := range args {
			var err error
			if n[i], err = strconv.ParseInt(t, 10, 64); err != nil {
				return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "@[counterfactual]: %q is not an integer", t)
			}
		}
		p, err := s.Counterfactual(v, n[0], n[1])
		if err != nil {
			return nil, err
		}
		if p.Cmp(big.NewRat(n[2], 1000)) < 0 || p.Cmp(big.NewRat(n[3], 1000)) > 0 {
			f, _ := p.Float64()
			return nil, domains.Diagnostic(DiagCode, s.Model.Span(), "%s: had %s been %d, the result would be %d with probability %s ≈ %.4f, outside [%d, %d]‰",
				s.Model.Name(), s.Treatment, n[0], n[1], p.RatString(), f, n[2], n[3])
		}
		out[fmt.Sprintf("%s=%d→%d", s.Treatment, n[0], n[1])] = p.RatString()
	}
	return out, nil
}
