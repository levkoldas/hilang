package ppl

import (
	"maps"
	"math/big"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/domains"
)

// Instance is a model with the parameter values it is analysed at: none
// for a model without parameters, the constant arguments of each
// inference site otherwise.
type Instance struct {
	Model Model
	Args  map[string]domains.Value
}

// Instances are the closed models of the module: every model without
// parameters, and every model at the constant arguments of its inference
// sites.
func Instances(v *domains.View) ([]Instance, error) {
	var out []Instance
	seen := map[string]bool{}
	for _, m := range Models(v) {
		if len(m.Params) == 0 {
			out = append(out, Instance{Model: m, Args: map[string]domains.Value{}})
			seen[m.Name()] = true
		}
	}
	sites, err := Sites(v)
	if err != nil {
		return nil, err
	}
	for _, s := range sites {
		if s.Const == nil || len(s.Model.Params) == 0 {
			continue
		}
		key := s.Model.Name()
		for _, p := range s.Model.Params {
			key += "|" + s.Const[p.Name].String()
		}
		if !seen[key] {
			seen[key] = true
			out = append(out, Instance{Model: s.Model, Args: s.Const})
		}
	}
	return out, nil
}

// Typecheck is measure-kernel-typecheck: every draw of every run is from
// a distribution, every observation in its distribution's support, every
// factor a non-negative weight, and the evidence positive. A model whose
// distribution is a polynomial in its parameter is checked for every
// parameter value at once. It returns the evidence per instance.
func Typecheck(v *domains.View) (map[string]string, error) {
	out := map[string]string{}
	for _, m := range Models(v) {
		if len(m.Params) != 1 || !m.Theta[0] {
			continue
		}
		z, err := Polynomial(v, m, Leaf{Name: "always"})
		if err != nil {
			return nil, err
		}
		if !slices.ContainsFunc(z, func(c *big.Rat) bool { return c.Sign() != 0 }) {
			return nil, domains.Diagnostic(DiagCode, m.Span(), "%s rejects every run for every parameter: its evidence is zero", m.Name())
		}
		out[m.Name()] = strings.Join(ratStrings(z), " + p·")
	}
	insts, err := Instances(v)
	if err != nil {
		return nil, err
	}
	for _, i := range insts {
		z, err := Expect(v, i.Model, i.Args, Leaf{Name: "always"})
		if err != nil {
			return nil, err
		}
		if z.Sign() == 0 {
			return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s rejects every run: its evidence is zero, so it has no posterior", i.Model.Name())
		}
		out[i.key()] = z.RatString()
	}
	return out, nil
}

func (i Instance) key() string {
	if len(i.Model.Params) == 0 {
		return i.Model.Name()
	}
	parts := make([]string, len(i.Model.Params))
	for j, p := range i.Model.Params {
		parts[j] = i.Args[p.Name].String()
	}
	return i.Model.Name() + "(" + strings.Join(parts, ", ") + ")"
}

// Commutative is commutative-verify. A model's draws and conditions
// commute (Staton 2017) when they are its only effects: a model whose row
// has another effect (I/O, state) makes the order of its draws
// observable and is rejected. For each closed model with a factor graph,
// eliminating in min-fill order, its reverse and declaration order must
// give the same distribution, equal to the enumeration of its code.
func Commutative(v *domains.View) (map[string]any, error) {
	out := map[string]any{}
	for _, m := range Models(v) {
		for _, l := range m.Decl.Effect.Labels {
			if !probLabel(v, l) {
				return nil, domains.Diagnostic(DiagCode, m.Span(), "%s performs %s besides Prob: its draws do not commute with it, so reordering them would change the program", m.Name(), l)
			}
		}
	}
	insts, err := Instances(v)
	if err != nil {
		return nil, err
	}
	for _, i := range insts {
		g, ok, err := Compile(v, i.Model, i.Args)
		if err != nil {
			return nil, err
		}
		if !ok {
			out[i.key()] = map[string]any{"factor_graph": false}
			continue
		}
		post, z, err := enumerated(v, i)
		if err != nil {
			return nil, err
		}
		minfill := g.MinFillOrder()
		rev := slices.Clone(minfill)
		slices.Reverse(rev)
		for _, order := range [][]string{minfill, rev, g.DeclarationOrder()} {
			un, err := g.Eliminate(order)
			if err != nil {
				return nil, err
			}
			p, zz := g.Posterior(un)
			if zz.Cmp(z) != 0 || !samePosterior(p, post) {
				return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s: eliminating in order %v gives a different distribution than enumerating the model", i.Model.Name(), order)
			}
		}
		out[i.key()] = map[string]any{"order": minfill, "variables": uint64(len(g.Vars)), "factors": uint64(len(g.Factors))}
	}
	return out, nil
}

func enumerated(v *domains.View, i Instance) (map[string]*big.Rat, *big.Rat, error) {
	os, err := Runs(v, i.Model, i.Args)
	if err != nil {
		return nil, nil, err
	}
	return Posterior(os)
}

func samePosterior(a, b map[string]*big.Rat) bool {
	for k, x := range a {
		if x.Sign() == 0 {
			continue
		}
		if y := b[k]; y == nil || x.Cmp(y) != 0 {
			return false
		}
	}
	for k, y := range b {
		if y.Sign() != 0 && (a[k] == nil || a[k].Cmp(y) != 0) {
			return false
		}
	}
	return true
}

// Separation is bayesian-sep-verify: a model's `@[independent(x, y)]`
// claims that its draws x and y are independent under its posterior
// (given its conditions); the claim is checked exactly on the posterior
// joint of the two draws, from the enumeration of the model's code.
func Separation(v *domains.View) (map[string]any, error) {
	out := map[string]any{}
	insts, err := Instances(v)
	if err != nil {
		return nil, err
	}
	for _, i := range insts {
		var claims [][]string
		for _, a := range i.Model.Decl.Attributes {
			if domains.AttributeName(a) == "independent" {
				args := domains.AttributeArgs(a)
				if len(args) != 2 {
					return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "@[independent] names two draws of %s", i.Model.Name())
				}
				claims = append(claims, args)
			}
		}
		if len(claims) == 0 {
			continue
		}
		os, err := Runs(v, i.Model, i.Args)
		if err != nil {
			return nil, err
		}
		z := new(big.Rat)
		for _, o := range os {
			z.Add(z, o.Weight)
		}
		if z.Sign() == 0 {
			return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s has no posterior", i.Model.Name())
		}
		var checked []string
		for _, c := range claims {
			joint := map[[2]int64]*big.Rat{}
			ma, mb := map[int64]*big.Rat{}, map[int64]*big.Rat{}
			for _, o := range os {
				x, okx := drawn(o, c[0])
				y, oky := drawn(o, c[1])
				if !okx || !oky {
					return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "@[independent(%s, %s)]: %s does not draw both on every run", c[0], c[1], i.Model.Name())
				}
				addTo(joint, [2]int64{x, y}, o.Weight)
				addTo(ma, x, o.Weight)
				addTo(mb, y, o.Weight)
			}
			for x, px := range ma {
				for y, py := range mb {
					pxy := joint[[2]int64{x, y}]
					if pxy == nil {
						pxy = new(big.Rat)
					}
					// P(x, y)·Z = P(x)·P(y) in unnormalised weights.
					lhs := new(big.Rat).Mul(pxy, z)
					if lhs.Cmp(new(big.Rat).Mul(px, py)) != 0 {
						return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s: %s and %s are not independent given its conditions: P(%s=%d, %s=%d) ≠ P(%s=%d)·P(%s=%d)",
							i.Model.Name(), c[0], c[1], c[0], x, c[1], y, c[0], x, c[1], y)
					}
				}
			}
			checked = append(checked, c[0]+" ⫫ "+c[1])
		}
		out[i.key()] = checked
	}
	return out, nil
}

func addTo[K comparable](m map[K]*big.Rat, k K, w *big.Rat) {
	if m[k] == nil {
		m[k] = new(big.Rat)
	}
	m[k].Add(m[k], w)
}

func drawn(o Outcome, name string) (int64, bool) {
	for _, c := range o.Choices {
		if c.Name == name {
			return c.Value, true
		}
	}
	return 0, false
}

// Refinement is inference-refinement-check: a model's `@[posterior(v,
// lo, hi)]` states that P(result = v | conditions) lies in [lo, hi]
// thousandths. The posterior is computed by variable elimination where
// the model has a factor graph, checked equal to the enumeration of its
// code, and the refinement checked exactly.
func Refinement(v *domains.View) (map[string]any, error) {
	out := map[string]any{}
	insts, err := Instances(v)
	if err != nil {
		return nil, err
	}
	for _, i := range insts {
		post, z, err := enumerated(v, i)
		if err != nil {
			return nil, err
		}
		if g, ok, err := Compile(v, i.Model, i.Args); err != nil {
			return nil, err
		} else if ok {
			un, err := g.Eliminate(g.MinFillOrder())
			if err != nil {
				return nil, err
			}
			if p, zz := g.Posterior(un); zz.Cmp(z) != 0 || !samePosterior(p, post) {
				return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s: variable elimination and enumeration disagree", i.Model.Name())
			}
		}
		record := map[string]string{}
		for x, p := range post {
			record[x] = p.RatString()
		}
		for _, a := range i.Model.Decl.Attributes {
			if domains.AttributeName(a) != "posterior" {
				continue
			}
			args := domains.AttributeArgs(a)
			nums := make([]int64, len(args))
			for j, s := range args {
				n, err := strconv.ParseInt(s, 10, 64)
				if err != nil || len(args) != 3 {
					return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "@[posterior(v, lo, hi)] takes a result value and bounds in thousandths, found %q", a)
				}
				nums[j] = n
			}
			for _, x := range slices.Sorted(maps.Keys(post)) {
				if _, err := strconv.ParseInt(x, 10, 64); err != nil {
					return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s: @[posterior(v, lo, hi)] bounds the probability of a numeric result, but %s returns %s", i.Model.Name(), i.Model.Name(), x)
				}
			}
			p := post[numericKey(nums[0])]
			if p == nil {
				p = new(big.Rat)
			}
			lo, hi := big.NewRat(nums[1], 1000), big.NewRat(nums[2], 1000)
			if p.Cmp(lo) < 0 || p.Cmp(hi) > 0 {
				f, _ := p.Float64()
				return nil, domains.Diagnostic(DiagCode, i.Model.Span(), "%s: P(result = %d | conditions) = %s ≈ %.6f is outside the refinement [%d, %d]‰",
					i.Model.Name(), nums[0], p.RatString(), f, nums[1], nums[2])
			}
		}
		out[i.key()] = record
	}
	return out, nil
}

// verifiedHandlers are std::dist's inference handlers, whose clauses are
// the semantics of Prob.
var verifiedHandlers = []string{Lib + "enumerate", Lib + "importance", Lib + "derivative"}

// Soundness is coredppl-soundness: a program's inference is sound when
// it runs through std::dist's handlers, which implement Prob's
// semantics; a handler of Prob the program declares itself is rejected,
// and every inference site's model must have positive evidence (the
// importance estimate of a model whose runs are all rejected divides by
// zero).
func Soundness(v *domains.View) (map[string]any, error) {
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "handler" || strings.Contains(d.Name, "::") {
			continue
		}
		for _, c := range d.Clauses {
			if c != nil && probLabel(v, c.Name) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "handler %s handles Prob: inference handlers are std::dist's enumerate, importance and derivative, whose clauses are Prob's semantics", d.Name)
			}
		}
	}
	sites, err := Sites(v)
	if err != nil {
		return nil, err
	}
	out := map[string]any{}
	for _, s := range sites {
		if !slices.Contains(verifiedHandlers, Lib+s.Handler) {
			return nil, domains.Diagnostic(DiagCode, s.Term.Span, "%s is not an inference handler", s.Handler)
		}
		if s.Const != nil {
			z, err := Expect(v, s.Model, s.Const, Leaf{Name: "always"})
			if err != nil {
				return nil, err
			}
			if z.Sign() == 0 {
				return nil, domains.Diagnostic(DiagCode, s.Term.Span, "%s has evidence zero: %s inference on it is undefined", s.Model.Name(), s.Handler)
			}
		}
		addCount(out, s.Handler)
	}
	return out, nil
}

func addCount(m map[string]any, k string) {
	n, _ := m[k].(uint64)
	m[k] = n + 1
}

// Density is incremental-density: the work of the compiled inference
// against enumeration — the runs the enumeration of each closed model
// visits, and the table entries variable elimination computes, its
// intermediate factors shared across the result's values.
func Density(v *domains.View) (map[string]any, error) {
	insts, err := Instances(v)
	if err != nil {
		return nil, err
	}
	out := map[string]any{}
	for _, i := range insts {
		os, err := Runs(v, i.Model, i.Args)
		if err != nil {
			return nil, err
		}
		rec := map[string]any{"runs": uint64(len(os))}
		if g, ok, err := Compile(v, i.Model, i.Args); err != nil {
			return nil, err
		} else if ok {
			entries := 0
			fs := slices.Clone(g.Factors)
			for _, x := range g.MinFillOrder() {
				fs = g.eliminate(fs, x)
				entries += len(fs[len(fs)-1].Table)
			}
			rec["eliminated_entries"] = uint64(entries)
		}
		out[i.key()] = rec
	}
	return out, nil
}
