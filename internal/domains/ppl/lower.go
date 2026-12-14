package ppl

import (
	"fmt"
	"math"
	"math/big"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// Site is an inference site of the program: `handle H with leaf (m
// args)`, or `handle derivative with dual (leaf (m args))`.
type Site struct {
	Decl    *core.Decl
	Term    *core.Term
	Handler string // enumerate, importance or derivative
	Leaf    Leaf
	Model   Model
	Args    []*core.Term
	// Const binds the model's parameters when every argument is a
	// constant.
	Const map[string]domains.Value
}

// Sites returns the inference sites of the module's declarations whose
// handled computation is a result function of a model call.
func Sites(v *domains.View) ([]Site, error) {
	models := map[string]Model{}
	for _, m := range Models(v) {
		models[m.Name()] = m
	}
	ev := v.Evaluator()
	var out []Site
	var bad error
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Body == nil || strings.Contains(d.Name, "::") {
			continue
		}
		typed.Walk(d.Body, func(t *core.Term) {
			if t.Kind != core.KHandle || len(t.Args) != 2 || bad != nil {
				return
			}
			h := t.Args[1]
			if h.Kind == core.KApp && len(h.Args) > 0 {
				h = h.Args[0]
			}
			if h.Kind != core.KVar || !strings.HasPrefix(h.Name, Lib) {
				return
			}
			s := Site{Decl: d, Term: t, Handler: strings.TrimPrefix(h.Name, Lib)}
			body := t.Args[0]
			if s.Handler == "derivative" {
				name, args := typed.Applied(body)
				if name != Lib+"dual" || len(args) != 1 {
					return
				}
				body = args[0]
			}
			name, args := typed.Applied(body)
			switch name {
			case Lib + "indicator":
				if len(args) != 2 {
					return
				}
				x, ok := ev.Eval(args[0], nil)
				if !ok || (x.Kind != domains.VInt && x.Kind != domains.VNat) {
					bad = domains.Diagnostic(DiagCode, args[0].Span, "the indicator's value %s is not a constant", args[0])
					return
				}
				s.Leaf = Leaf{Name: "indicator", V: x.Int}
			case Lib + "always", Lib + "real":
				if len(args) != 1 {
					return
				}
				s.Leaf = Leaf{Name: strings.TrimPrefix(name, Lib)}
			default:
				return
			}
			call := args[len(args)-1]
			mname, margs := typed.Applied(call)
			if call.Kind == core.KVar {
				mname, margs = call.Name, nil
			}
			m, ok := models[mname]
			if !ok {
				return
			}
			s.Model, s.Args = m, margs
			consts := map[string]domains.Value{}
			for j, a := range margs {
				x, ok := ev.Eval(a, nil)
				if !ok {
					consts = nil
					break
				}
				consts[m.Params[j].Name] = x
			}
			s.Const = consts
			out = append(out, s)
		})
	}
	return out, bad
}

// floatTerm is HILANG source for the binary64 nearest r.
func floatTerm(r *big.Rat) string {
	f, _ := r.Float64()
	if f == 0 {
		return "0.0"
	}
	bits := int64(math.Float64bits(f))
	if bits < 0 {
		return fmt.Sprintf("float_from_bits (0 - %d)", -bits)
	}
	return fmt.Sprintf("float_from_bits %d", bits)
}

func identifier(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' {
			return r
		}
		return -1
	}, s)
}

func leafName(l Leaf) string {
	if l.Name == "indicator" {
		return fmt.Sprintf("indicator%d", l.V)
	}
	return l.Name
}

// lowering collects generated functions and the sites they replace.
type lowering struct {
	v       *domains.View
	out     core.ModuleData
	byKey   map[string]*core.Decl
	replace map[*core.Term]*core.Term
	record  []any
}

func newLowering(v *domains.View) *lowering {
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	return &lowering{v: v, out: out, byKey: map[string]*core.Decl{}, replace: map[*core.Term]*core.Term{}}
}

// add elaborates and kernel-checks the generated function name (source
// src) once per key, and returns its declaration.
func (l *lowering) add(key, base string, s Site, src func(name string) string) (*core.Decl, error) {
	if d := l.byKey[key]; d != nil {
		return d, nil
	}
	name := domains.FreshName(&l.out, identifier(base))
	gen, err := splice.Elaborate(src(name))
	if err != nil {
		return nil, domains.Diagnostic(DiagCode, s.Term.Span, "%s: %v", name, err)
	}
	if _, err := splice.Add(&l.out, gen, s.Term.Span); err != nil {
		return nil, err
	}
	d := typed.Decl(&l.out, name)
	l.byKey[key] = d
	return d, nil
}

func (l *lowering) finish() (core.ModuleData, int) {
	return typed.Rewrite(&l.out, func(t *core.Term) *core.Term {
		if r := l.replace[t]; r != nil {
			return r
		}
		return t
	})
}

func constKey(s Site) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s|%s|%s", s.Handler, s.Model.Name(), s.Leaf)
	for _, p := range s.Model.Params {
		fmt.Fprintf(&b, "|%s", s.Const[p.Name])
	}
	return b.String()
}

// CompileEnumeration is variable-elim-compile: every `handle enumerate
// with leaf (m args)` whose arguments are constants is computed at
// compile time — by variable elimination over the model's factor graph,
// checked against the exact enumeration of its code — and replaced by a
// call of a generated constant: the exact expectation, correctly rounded
// to binary64.
func CompileEnumeration(v *domains.View) (core.ModuleData, []any, error) {
	sites, err := Sites(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	l := newLowering(v)
	for _, s := range sites {
		if s.Handler != "enumerate" || s.Const == nil {
			continue
		}
		exact, err := Expect(v, s.Model, s.Const, s.Leaf)
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		method := "enumeration"
		var order []string
		if g, ok, err := Compile(v, s.Model, s.Const); err != nil {
			return core.ModuleData{}, nil, err
		} else if ok {
			order = g.MinFillOrder()
			un, err := g.Eliminate(order)
			if err != nil {
				return core.ModuleData{}, nil, err
			}
			ve, err := g.Expect(un, s.Leaf)
			if err != nil {
				return core.ModuleData{}, nil, err
			}
			if ve.Cmp(exact) != 0 {
				return core.ModuleData{}, nil, domains.Diagnostic(DiagCode, s.Term.Span, "variable elimination gives %s, enumeration %s", ve.RatString(), exact.RatString())
			}
			method = "variable elimination"
		}
		d, err := l.add(constKey(s), fmt.Sprintf("%s_%s_enumerate", s.Model.Name(), leafName(s.Leaf)), s, func(name string) string {
			return fmt.Sprintf("module generated::%s where\n  total fn %s : Float = %s\n", name, name, floatTerm(exact))
		})
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		l.replace[s.Term] = domains.FnRef(d, s.Term.Span)
		f, _ := exact.Float64()
		l.record = append(l.record, map[string]any{"model": s.Model.Name(), "leaf": s.Leaf.String(), "method": method,
			"order": order, "value": exact.RatString(), "float_bits": math.Float64bits(f), "function": d.Name})
	}
	md, n := l.finish()
	if n == 0 {
		return core.ModuleData{}, nil, nil
	}
	return md, l.record, nil
}

// poly is a polynomial in p = θ/1000 with exact coefficients, lowest
// degree first.
type poly []*big.Rat

func (a poly) add(b poly) poly {
	out := make(poly, max(len(a), len(b)))
	for i := range out {
		out[i] = new(big.Rat)
		if i < len(a) {
			out[i].Add(out[i], a[i])
		}
		if i < len(b) {
			out[i].Add(out[i], b[i])
		}
	}
	return out.trim()
}

// trim drops zero leading coefficients of the highest degrees.
func (a poly) trim() poly {
	for len(a) > 0 && a[len(a)-1].Sign() == 0 {
		a = a[:len(a)-1]
	}
	return a
}

func (a poly) scale(r *big.Rat) poly {
	out := make(poly, len(a))
	for i, c := range a {
		out[i] = new(big.Rat).Mul(c, r)
	}
	return out.trim()
}

// shift multiplies by p.
func (a poly) shift() poly {
	return append(poly{new(big.Rat)}, a...)
}

// Eval is the polynomial's value at θ (thousandths).
func (a poly) Eval(theta int64) *big.Rat {
	p := big.NewRat(theta, 1000)
	sum := new(big.Rat)
	for i := len(a) - 1; i >= 0; i-- {
		sum.Mul(sum, p)
		sum.Add(sum, a[i])
	}
	return sum
}

// Derivative is d/dθ in thousandths: d/dp divided by 1000.
func (a poly) Derivative() poly {
	if len(a) <= 1 {
		return poly{new(big.Rat)}
	}
	out := make(poly, len(a)-1)
	for i := 1; i < len(a); i++ {
		out[i-1] = new(big.Rat).Mul(a[i], big.NewRat(int64(i), 1000))
	}
	return out
}

// polyAlg enumerates with the parameter symbolic.
type polyAlg struct {
	leafFn func(domains.Value) (*big.Rat, error)
}

func (polyAlg) zero() poly { return nil }
func (a polyAlg) leaf(x domains.Value, _ []Choice) (poly, error) {
	r, err := a.leafFn(x)
	return poly{r}, err
}
func (polyAlg) flip(w, t int64, a, b poly) poly {
	return a.scale(big.NewRat(w, t)).add(b.scale(big.NewRat(t-w, t)))
}
func (x polyAlg) param(theta int64, a, b poly) poly {
	if theta >= 0 {
		return x.flip(theta, 1000, a, b)
	}
	// p·a + (1 − p)·b = b + p·(a − b)
	return b.add(a.add(b.scale(big.NewRat(-1, 1))).shift())
}
func (polyAlg) factor(w, t int64, a poly) poly { return a.scale(big.NewRat(w, t)) }

// thetaModel reports whether m's distribution is a polynomial in its
// parameters: it has none, or one that only sampleParam reads.
func thetaModel(m Model) bool {
	return len(m.Params) == 0 || len(m.Params) == 1 && m.Theta[0]
}

// Polynomial is E[leaf (m θ)] as a polynomial in θ/1000, for a model with
// no parameter or one parameter only sampleParam reads.
func Polynomial(v *domains.View, m Model, leaf Leaf) (poly, error) {
	in := newInterp[poly](v, polyAlg{leafFn: leaf.Apply})
	in.symbolic = map[string]bool{}
	args := map[string]domains.Value{}
	for _, p := range m.Params {
		in.symbolic[p.Name] = true
		args[p.Name] = domains.Value{Kind: domains.VNat}
	}
	return in.Run(m, args)
}

// horner is HILANG source evaluating a polynomial in p.
func horner(a poly) string {
	if len(a) == 0 {
		return "0.0"
	}
	e := floatTerm(a[len(a)-1])
	for i := len(a) - 2; i >= 0; i-- {
		e = fmt.Sprintf("%s + p * (%s)", floatTerm(a[i]), e)
	}
	return e
}

// hornerFloat evaluates horner's code in binary64 at θ.
func hornerFloat(a poly, theta int64) float64 {
	p := float64(theta) / 1000.0
	if len(a) == 0 {
		return 0
	}
	e, _ := a[len(a)-1].Float64()
	for i := len(a) - 2; i >= 0; i-- {
		c, _ := a[i].Float64()
		e = c + p*e
	}
	return e
}

// maxError is the largest difference between the generated code's
// binary64 value and the exact polynomial over θ = 0 … 1000.
func maxError(a poly) float64 {
	worst := 0.0
	for theta := int64(0); theta <= 1000; theta++ {
		exact, _ := a.Eval(theta).Float64()
		worst = max(worst, math.Abs(hornerFloat(a, theta)-exact))
	}
	return worst
}

func paramSignature(m Model) (string, string) {
	if len(m.Params) == 0 {
		return "", ""
	}
	return fmt.Sprintf(" (theta : %s)", m.Params[0].Type), "\n      let p = float_of_int theta / 1000.0 in\n      "
}

func siteCall(d *core.Decl, s Site) *core.Term {
	if len(d.Params) == 0 {
		return domains.FnRef(d, s.Term.Span)
	}
	return domains.Call(d, s.Term.Span, s.Args...)
}

// CompileCircuits is lazy-kc-lower: every `handle enumerate with leaf
// (m e)` whose argument is not a constant, m's distribution a polynomial
// in its parameter, is compiled to the polynomial (the knowledge-compiled
// circuit of the model, its exact coefficients) and replaced by a call of
// the generated function evaluating it.
func CompileCircuits(v *domains.View) (core.ModuleData, []any, error) {
	sites, err := Sites(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	l := newLowering(v)
	for _, s := range sites {
		if s.Handler != "enumerate" || s.Const != nil || !thetaModel(s.Model) {
			continue
		}
		a, err := Polynomial(v, s.Model, s.Leaf)
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		sig, let := paramSignature(s.Model)
		d, err := l.add("kc|"+s.Model.Name()+"|"+s.Leaf.String(), fmt.Sprintf("%s_%s_circuit", s.Model.Name(), leafName(s.Leaf)), s, func(name string) string {
			return fmt.Sprintf("module generated::%s where\n  total fn %s%s : Float\n    = %s%s\n", name, name, sig, let, horner(a))
		})
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		l.replace[s.Term] = siteCall(d, s)
		l.record = append(l.record, map[string]any{"model": s.Model.Name(), "leaf": s.Leaf.String(), "degree": uint64(max(len(a)-1, 0)),
			"coefficients": ratStrings(a), "max_error": math.Float64bits(maxError(a)), "function": d.Name})
	}
	md, n := l.finish()
	if n == 0 {
		return core.ModuleData{}, nil, nil
	}
	return md, l.record, nil
}

func ratStrings(a poly) []string {
	out := make([]string, len(a))
	for i, c := range a {
		out[i] = c.RatString()
	}
	return out
}

// CompileDerivatives is adev-lower: every `handle derivative with dual
// (leaf (m e))` is replaced by a call of a generated function computing
// the expectation and its derivative in θ from the exact polynomial and
// its derivative (forward-mode differentiation of the expectation, done
// at compile time).
func CompileDerivatives(v *domains.View) (core.ModuleData, []any, error) {
	sites, err := Sites(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	l := newLowering(v)
	for _, s := range sites {
		if s.Handler != "derivative" || !thetaModel(s.Model) {
			continue
		}
		a, err := Polynomial(v, s.Model, s.Leaf)
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		da := a.Derivative()
		sig, let := paramSignature(s.Model)
		d, err := l.add("adev|"+s.Model.Name()+"|"+s.Leaf.String(), fmt.Sprintf("%s_%s_derivative", s.Model.Name(), leafName(s.Leaf)), s, func(name string) string {
			return fmt.Sprintf("module generated::%s where\n  @[open] import std::dist\n\n  total fn %s%s : Dual\n    = %sDual.mk (%s) (%s)\n",
				name, name, sig, let, horner(a), horner(da))
		})
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		l.replace[s.Term] = siteCall(d, s)
		l.record = append(l.record, map[string]any{"model": s.Model.Name(), "leaf": s.Leaf.String(),
			"value": ratStrings(a), "slope": ratStrings(da), "max_error": math.Float64bits(max(maxError(a), maxError(da))), "function": d.Name})
	}
	md, n := l.finish()
	if n == 0 {
		return core.ModuleData{}, nil, nil
	}
	return md, l.record, nil
}

// conditions reports whether m conditions its runs (observe, condition,
// score or factor).
func conditions(m Model) bool {
	found := false
	typed.Walk(m.Decl.Body, func(t *core.Term) {
		h, _ := typed.Applied(t)
		switch {
		case h == Lib+"observe", h == Lib+"condition", h == Lib+"score":
			found = true
		case t.Kind == core.KPerform && (core.OperationName(t.Name) == "factor" || core.OperationName(t.Name) == "reject"):
			found = true
		}
	})
	return found
}

// scoreAlg enumerates Σ weight·(Σ score of the run's parameter draws):
// the expectation of the score function at a numeric θ.
type scoreAlg struct{ theta int64 }

type scored struct{ mass, score *big.Rat }

func (scoreAlg) zero() scored { return scored{new(big.Rat), new(big.Rat)} }
func (scoreAlg) leaf(domains.Value, []Choice) (scored, error) {
	return scored{big.NewRat(1, 1), new(big.Rat)}, nil
}
func mixScored(a, b scored, pa, pb *big.Rat) scored {
	m := new(big.Rat).Mul(a.mass, pa)
	m.Add(m, new(big.Rat).Mul(b.mass, pb))
	s := new(big.Rat).Mul(a.score, pa)
	s.Add(s, new(big.Rat).Mul(b.score, pb))
	return scored{m, s}
}
func (scoreAlg) flip(w, t int64, a, b scored) scored {
	return mixScored(a, b, big.NewRat(w, t), big.NewRat(t-w, t))
}
func (x scoreAlg) param(theta int64, a, b scored) scored {
	if theta >= 0 {
		return x.flip(theta, 1000, a, b)
	}
	// The draw's score ∂θ log p: 1/θ when it is 1, −1/(1000 − θ) when 0,
	// added on every run through it.
	pa, pb := big.NewRat(x.theta, 1000), big.NewRat(1000-x.theta, 1000)
	a2 := scored{a.mass, new(big.Rat).Add(a.score, new(big.Rat).Mul(a.mass, big.NewRat(1, x.theta)))}
	b2 := scored{b.mass, new(big.Rat).Sub(b.score, new(big.Rat).Mul(b.mass, big.NewRat(1, 1000-x.theta)))}
	return mixScored(a2, b2, pa, pb)
}
func (scoreAlg) factor(w, t int64, a scored) scored {
	r := big.NewRat(w, t)
	return scored{new(big.Rat).Mul(a.mass, r), new(big.Rat).Mul(a.score, r)}
}

// LogEvidenceGradients is gradinf-transform: for every model whose
// distribution is a polynomial in its parameter and that conditions its
// runs, it adds `<m>_dlogz (theta) : Float`, the derivative of the log
// evidence, ∂θ log Z = Z′(θ)/Z(θ), compiled from the exact polynomial.
// The identity coupling the gradient with inference, ∂θ log Z =
// E_posterior[Σ ∂θ log p(draw)], is checked exactly at θ = 250, 500, 750.
func LogEvidenceGradients(v *domains.View) (core.ModuleData, []any, error) {
	l := newLowering(v)
	for _, m := range Models(v) {
		if len(m.Params) != 1 || !m.Theta[0] || !conditions(m) {
			continue
		}
		z, err := Polynomial(v, m, Leaf{Name: "always"})
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		dz := z.Derivative()
		for _, theta := range []int64{250, 500, 750} {
			in := newInterp[scored](v, scoreAlg{theta: theta})
			in.symbolic = map[string]bool{m.Params[0].Name: true}
			r, err := in.Run(m, map[string]domains.Value{m.Params[0].Name: {Kind: domains.VNat, Int: theta}})
			if err != nil {
				return core.ModuleData{}, nil, err
			}
			zt := z.Eval(theta)
			if zt.Sign() == 0 || r.mass.Cmp(zt) != 0 {
				return core.ModuleData{}, nil, domains.Diagnostic(DiagCode, m.Span(), "%s: the evidence at θ = %d is %s", m.Name(), theta, zt.RatString())
			}
			grad := new(big.Rat).Quo(dz.Eval(theta), zt)
			if post := new(big.Rat).Quo(r.score, r.mass); post.Cmp(grad) != 0 {
				return core.ModuleData{}, nil, domains.Diagnostic(DiagCode, m.Span(), "%s: ∂θ log Z = %s but the posterior score is %s at θ = %d", m.Name(), grad.RatString(), post.RatString(), theta)
			}
		}
		s := Site{Term: &core.Term{Span: m.Span()}}
		d, err := l.add("dlogz|"+m.Name(), m.Name()+"_dlogz", s, func(name string) string {
			return fmt.Sprintf("module generated::%s where\n  total fn %s (theta : %s) : Float\n    = let p = float_of_int theta / 1000.0 in\n      (%s) / (%s)\n",
				name, name, m.Params[0].Type, horner(dz), horner(z))
		})
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		l.record = append(l.record, map[string]any{"model": m.Name(), "evidence": ratStrings(z), "function": d.Name})
	}
	if len(l.record) == 0 {
		return core.ModuleData{}, nil, nil
	}
	return l.out, l.record, nil
}
