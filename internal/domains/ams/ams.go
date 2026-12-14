// Package ams implements the analog/mixed-signal and hybrid-system passes
// of §42.2 for affine continuous dynamics.
//
// A model is the std::analog Hybrid value a program declares with
// `Analog.hybrid`. Its right-hand side is a HILANG function rhs with
// x' = rhs(x) / 1000; the model reads it as a data-flow graph and proves
// it affine, rhs(x) = a·x + b exactly, so the trajectory has the closed
// form every check uses: x(t) = (x₀ + b/a)·e^{a t/1000} − b/a (or
// x₀ + b t/1000 when a = 0), which is monotone in t.
package ams

import (
	"fmt"
	"math"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected model.
const DiagCode = "domain-ams"

type Transition struct {
	From, To  int64
	Threshold float64
	Span      ir.Span
}

type Interval struct {
	Lo, Hi float64
	Span   ir.Span
}

type Crossing struct {
	From, To     int64
	Synchronized bool
	Span         ir.Span
}

type Model struct {
	Decl        string // the declaration performing Analog.hybrid
	Name        string // the global defining the model, else Decl
	Span        ir.Span
	Rhs         string  // the right-hand-side function
	A, B        float64 // rhs(x) = A·x + B, in thousandths per time unit
	Initial     float64
	Horizon     float64
	Modes       []int64
	ModeSpans   []ir.Span
	Transitions []Transition
	Bounds      []Interval
	Unsafe      []Interval
	Clocks      map[int64]int64
	Crossings   []Crossing
	Tolerance   float64 // relative
	HorizonSpan ir.Span
}

// Extract reads the model of every `Analog.hybrid(m)`.
func Extract(v *domains.View) ([]Model, error) {
	var out []Model
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Analog" || ev.Op != "hybrid" {
				continue
			}
			if len(ev.Values) != 1 || ev.Values[0].Kind != domains.VCtor {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: hybrid takes a constant Hybrid value", t.Decl)
			}
			m, err := model(v, t.Decl, ev.Values[0])
			if err != nil {
				return nil, err
			}
			out = append(out, m)
		}
	}
	return out, nil
}

type reader struct {
	v    *domains.View
	decl string
}

func (r reader) field(s domains.Value, name string) (domains.Value, error) {
	f, ok := r.v.Field(s, name)
	if !ok {
		return f, domains.Diagnostic(DiagCode, s.Span, "%s: %s has no field %s", r.decl, s.Name, name)
	}
	return f, nil
}

func (r reader) integer(s domains.Value, name string) (int64, ir.Span, error) {
	f, err := r.field(s, name)
	if err != nil {
		return 0, s.Span, err
	}
	if f.Kind != domains.VInt && f.Kind != domains.VNat {
		return 0, f.Span, domains.Diagnostic(DiagCode, f.Span, "%s: %s is not a constant integer", r.decl, name)
	}
	return f.Int, f.Span, nil
}

func (r reader) list(s domains.Value, name string) ([]domains.Value, error) {
	f, err := r.field(s, name)
	if err != nil {
		return nil, err
	}
	var out []domains.Value
	for f.Kind == domains.VCtor && strings.HasSuffix(f.Name, "Cons") && len(f.Fields) == 2 {
		out = append(out, f.Fields[0])
		f = f.Fields[1]
	}
	return out, nil
}

func model(v *domains.View, decl string, val domains.Value) (Model, error) {
	r := reader{v, decl}
	m := Model{Decl: decl, Name: decl, Span: val.Span, Clocks: map[int64]int64{}}
	if val.Via != "" {
		m.Name = val.Via
	}
	rhs, err := r.field(val, "rhs")
	if err != nil {
		return m, err
	}
	if rhs.Kind != domains.VGlobal {
		return m, domains.Diagnostic(DiagCode, rhs.Span, "%s: the right-hand side is a named total function", decl)
	}
	g, err := dfg.Build(v.Data, v.Decl(rhs.Name))
	if err != nil {
		return m, err
	}
	a, b, err := Affine(g)
	if err != nil {
		return m, domains.Diagnostic(DiagCode, rhs.Span, "%s: %v", decl, err)
	}
	m.Rhs, m.A, m.B = rhs.Name, float64(a), float64(b)
	x0, _, err := r.integer(val, "initial")
	if err != nil {
		return m, err
	}
	h, hs, err := r.integer(val, "horizon")
	if err != nil {
		return m, err
	}
	tol, _, err := r.integer(val, "tolerance")
	if err != nil {
		return m, err
	}
	m.Initial, m.Horizon, m.HorizonSpan, m.Tolerance = float64(x0), float64(h), hs, float64(tol)/1e6
	modes, err := r.list(val, "modes")
	if err != nil {
		return m, err
	}
	for _, md := range modes {
		if md.Kind != domains.VInt && md.Kind != domains.VNat {
			return m, domains.Diagnostic(DiagCode, md.Span, "%s: a mode is a constant number", decl)
		}
		m.Modes = append(m.Modes, md.Int)
		m.ModeSpans = append(m.ModeSpans, md.Span)
	}
	trs, err := r.list(val, "transitions")
	if err != nil {
		return m, err
	}
	for _, tr := range trs {
		var x [3]int64
		for i, f := range []string{"src", "dst", "threshold"} {
			if x[i], _, err = r.integer(tr, f); err != nil {
				return m, err
			}
		}
		m.Transitions = append(m.Transitions, Transition{From: x[0], To: x[1], Threshold: float64(x[2]), Span: tr.Span})
	}
	for _, set := range []struct {
		name string
		into *[]Interval
	}{{"bounds", &m.Bounds}, {"unsafe", &m.Unsafe}} {
		items, err := r.list(val, set.name)
		if err != nil {
			return m, err
		}
		for _, it := range items {
			lo, _, err := r.integer(it, "lo")
			if err != nil {
				return m, err
			}
			hi, _, err := r.integer(it, "hi")
			if err != nil {
				return m, err
			}
			*set.into = append(*set.into, Interval{Lo: float64(lo), Hi: float64(hi), Span: it.Span})
		}
	}
	clocks, err := r.list(val, "clocks")
	if err != nil {
		return m, err
	}
	for _, c := range clocks {
		d, _, err := r.integer(c, "domain")
		if err != nil {
			return m, err
		}
		hz, _, err := r.integer(c, "hertz")
		if err != nil {
			return m, err
		}
		m.Clocks[d] = hz
	}
	crossings, err := r.list(val, "crossings")
	if err != nil {
		return m, err
	}
	for _, c := range crossings {
		from, _, err := r.integer(c, "src")
		if err != nil {
			return m, err
		}
		to, _, err := r.integer(c, "dst")
		if err != nil {
			return m, err
		}
		sync, err := r.field(c, "synchronized")
		if err != nil {
			return m, err
		}
		if sync.Kind != domains.VBool {
			return m, domains.Diagnostic(DiagCode, sync.Span, "%s: synchronized is a constant Bool", decl)
		}
		m.Crossings = append(m.Crossings, Crossing{From: from, To: to, Synchronized: sync.Bool, Span: c.Span})
	}
	return m, nil
}

// Affine proves a one-parameter data-flow graph affine over the integers,
// f(x) = a·x + b exactly: its nodes are the parameter, constants, + and −
// of affine operands, and × by a constant. Division, comparisons and
// conditionals are rejected. Overflow of the coefficients is an error.
func Affine(g *dfg.Graph) (a, b int64, err error) {
	if len(g.Params) != 1 {
		return 0, 0, fmt.Errorf("%s takes the state alone", g.Decl)
	}
	type form struct{ a, b int64 }
	vals := make([]form, len(g.Nodes))
	checked := func(x, y int64, op string) (int64, error) {
		r, err := (&dfg.Graph{Decl: g.Decl, Params: []int{0, 1}, Nodes: []dfg.Node{{Kind: dfg.Param}, {Kind: dfg.Param}, {Kind: dfg.Prim, Op: op, Args: []int{0, 1}}}, Result: 2}).Eval([]int64{x, y})
		return r, err
	}
	for i, n := range g.Nodes {
		switch n.Kind {
		case dfg.Param:
			vals[i] = form{1, 0}
		case dfg.Const:
			vals[i] = form{0, n.Value}
		case dfg.Prim:
			x, y := vals[n.Args[0]], vals[n.Args[1]]
			switch n.Op {
			case "+", "-":
				ra, err := checked(x.a, y.a, n.Op)
				if err != nil {
					return 0, 0, err
				}
				rb, err := checked(x.b, y.b, n.Op)
				if err != nil {
					return 0, 0, err
				}
				vals[i] = form{ra, rb}
			case "*":
				if x.a != 0 && y.a != 0 {
					return 0, 0, fmt.Errorf("%s multiplies the state by itself: the dynamics is not affine", g.Decl)
				}
				if x.a == 0 {
					x, y = y, x
				}
				ra, err := checked(x.a, y.b, "*")
				if err != nil {
					return 0, 0, err
				}
				rb, err := checked(x.b, y.b, "*")
				if err != nil {
					return 0, 0, err
				}
				vals[i] = form{ra, rb}
			default:
				return 0, 0, fmt.Errorf("%s uses %s: the dynamics is not affine", g.Decl, n.Op)
			}
		default:
			return 0, 0, fmt.Errorf("%s uses a %s node: the dynamics is not affine", g.Decl, n.Kind)
		}
	}
	return vals[g.Result].a, vals[g.Result].b, nil
}

// rate is the exponential rate a/1000 per time unit; offset b/1000.
func (m Model) rate() float64   { return m.A / 1000 }
func (m Model) offset() float64 { return m.B / 1000 }

// At is the exact solution at time t.
func (m Model) At(t float64) float64 {
	r, c := m.rate(), m.offset()
	if r == 0 {
		return m.Initial + c*t
	}
	return (m.Initial+c/r)*math.Exp(r*t) - c/r
}

// Range is the exact reachable interval of x over [0, horizon]: the
// solution is monotone, so its extrema are at the endpoints.
func (m Model) Range() (float64, float64) {
	a, b := m.At(0), m.At(m.Horizon)
	return math.Min(a, b), math.Max(a, b)
}

func (m Model) diag(span ir.Span, format string, args ...any) error {
	if span == (ir.Span{}) {
		span = m.Span
	}
	return domains.Diagnostic(DiagCode, span, "%s: "+format, append([]any{m.Decl}, args...)...)
}

// CheckTypes validates the hybrid structure ("hybrid-type-check"): modes
// are distinct and transitions join declared modes.
func (m Model) CheckTypes() error {
	declared := map[int64]bool{}
	for i, id := range m.Modes {
		if declared[id] {
			return m.diag(m.ModeSpans[i], "mode %d declared twice", id)
		}
		declared[id] = true
	}
	for _, tr := range m.Transitions {
		if !declared[tr.From] || !declared[tr.To] {
			return m.diag(tr.Span, "transition %d→%d between undeclared modes", tr.From, tr.To)
		}
	}
	return nil
}

// CrossingTimes computes each transition's zero-crossing time of x(t) −
// threshold ("zero-crossing-verify"), −1 when it is never crossed on the
// horizon. The detector reads only the state, so it is side-effect free;
// the crossing is unique because the solution is strictly monotone (or
// constant).
func (m Model) CrossingTimes() []float64 {
	out := make([]float64, len(m.Transitions))
	r, c := m.rate(), m.offset()
	for i, tr := range m.Transitions {
		out[i] = -1
		var t float64
		switch {
		case r != 0:
			base := m.Initial + c/r
			ratio := (tr.Threshold + c/r) / base
			if base == 0 || ratio <= 0 {
				continue
			}
			t = math.Log(ratio) / r
		case c != 0:
			t = (tr.Threshold - m.Initial) / c
		default:
			continue
		}
		if t >= 0 && t <= m.Horizon {
			out[i] = t
		}
	}
	return out
}

// CheckRefinements discharges bound refinements on the exact reachable
// interval ("ode-refine-check").
func (m Model) CheckRefinements() error {
	lo, hi := m.Range()
	for _, b := range m.Bounds {
		if lo < b.Lo || hi > b.Hi {
			return m.diag(b.Span, "x ranges over [%g, %g], outside bound [%g, %g]", lo, hi, b.Lo, b.Hi)
		}
	}
	return nil
}

// CheckClockDomains rejects unsafe crossings ("clock-domain-verify"): a
// signal crossing between domains with different frequencies (or an
// undeclared domain) needs a synchronizer.
func (m Model) CheckClockDomains() error {
	for _, c := range m.Crossings {
		fa, okA := m.Clocks[c.From]
		fb, okB := m.Clocks[c.To]
		if !okA || !okB {
			return m.diag(c.Span, "crossing %d→%d names an undeclared clock", c.From, c.To)
		}
		if c.From != c.To && fa != fb && !c.Synchronized {
			return m.diag(c.Span, "unsynchronized crossing from %d Hz to %d Hz", fa, fb)
		}
	}
	return nil
}

// CheckSemantics validates the mixed-signal equations ("ams-semantic-
// check"): a positive horizon and a solution that stays finite in float64
// over it.
func (m Model) CheckSemantics() error {
	if m.Horizon <= 0 {
		return m.diag(m.HorizonSpan, "non-positive horizon")
	}
	if v := m.At(m.Horizon); math.IsInf(v, 0) || math.IsNaN(v) {
		return m.diag(m.HorizonSpan, "solution diverges on the horizon")
	}
	return nil
}

// AnalogLowering maps the integrator onto an analog accelerator with an
// 8-bit DAC/ADC ("analog-approx-lower"): the value range is scaled to the
// converter's full scale, so the quantization error is half an LSB of the
// range; the lowering is accepted when that error is within tolerance.
type AnalogLowering struct {
	FullScale float64
	ErrorPPM  float64
}

func (m Model) LowerAnalog() (AnalogLowering, error) {
	lo, hi := m.Range()
	full := math.Max(math.Abs(lo), math.Abs(hi))
	if full == 0 {
		return AnalogLowering{}, nil
	}
	rel := full / 256 / 2 / full
	if rel > m.Tolerance {
		return AnalogLowering{}, m.diag(m.Span, "8-bit analog error %.0f ppm exceeds the %g ppm budget", rel*1e6, m.Tolerance*1e6)
	}
	return AnalogLowering{FullScale: full, ErrorPPM: rel * 1e6}, nil
}

// VerifyReachability proves the trajectory never enters an unsafe set
// ("reachability-verify") using the exact reachable interval.
func (m Model) VerifyReachability() error {
	lo, hi := m.Range()
	for _, u := range m.Unsafe {
		if hi >= u.Lo && lo <= u.Hi {
			return m.diag(u.Span, "reachable [%g, %g] meets unsafe [%g, %g]", lo, hi, u.Lo, u.Hi)
		}
	}
	return nil
}

// Q is the fixed-point scale of generated simulation code: the state x
// is held as x·Q.
const Q = 1 << 20

// Simulation is a generated RK4 step function and its verified error.
type Simulation struct {
	Step     core.Decl // Name_step (x : Int) (h : Int) : Int
	H        int64     // the verified step, in thousandths of a time unit
	Steps    int64
	Samples  []int64 // x·Q after each step (at most 64 kept)
	MaxError float64 // relative to the largest |x|
}

// GenerateSimulation emits sequential simulation code ("hybrid-codegen"):
// a total HILANG function performing one classical Runge–Kutta (RK4) step of
// size h/1000 on the state x·Q, calling the model's rhs (F(X) = rhs(X) +
// rhs(0)·(Q−1) is 1000·dX/dt), with checked integer arithmetic. The step
// size halves until running the generated function itself (eval, the
// CORE evaluator) over the horizon stays within the tolerance of the
// exact solution at every step.
func (m Model) GenerateSimulation(eval func(core.Decl, int64, int64) (int64, bool)) (Simulation, error) {
	d := m.stepFunction()
	scale := math.Max(math.Abs(m.At(0)), math.Abs(m.At(m.Horizon)))
	horizon := int64(m.Horizon * 1000)
	for steps := int64(4); steps <= 1<<12; steps *= 2 {
		if horizon%steps != 0 {
			continue
		}
		h := horizon / steps
		x := int64(m.Initial * Q)
		worst := 0.0
		var samples []int64
		ok := true
		for i := int64(1); i <= steps; i++ {
			next, done := eval(d, x, h)
			if !done {
				ok = false
				break
			}
			x = next
			worst = math.Max(worst, math.Abs(float64(x)/Q-m.At(float64(i*h)/1000)))
			if int64(len(samples)) < 64 {
				samples = append(samples, x)
			}
		}
		if ok && (scale == 0 && worst == 0 || worst/scale <= m.Tolerance) {
			return Simulation{Step: d, H: h, Steps: steps, Samples: samples, MaxError: worst / math.Max(scale, 1e-300)}, nil
		}
	}
	return Simulation{}, m.diag(m.HorizonSpan, "no step size dividing the horizon meets the tolerance in fixed point")
}

// stepFunction is Name_step (x : Int) (h : Int) : Int, one RK4 step.
func (m Model) stepFunction() core.Decl {
	g := gen{span: m.Span}
	intT := g.intType()
	F := func(x *core.Term) *core.Term {
		// rhs(X) + rhs(0)·(Q−1)
		return g.prim("+", g.app(m.Rhs, x), g.prim("*", g.app(m.Rhs, g.lit(0)), g.lit(Q-1)))
	}
	h := g.v("h")
	// X + h·k·num / den
	ahead := func(k *core.Term, den int64) *core.Term {
		return g.prim("+", g.v("x"), g.prim("/", g.prim("*", h, k), g.lit(den)))
	}
	sum := g.prim("+", g.prim("+", g.v("k1"), g.prim("*", g.lit(2), g.v("k2"))), g.prim("+", g.prim("*", g.lit(2), g.v("k3")), g.v("k4")))
	body := g.let("k1", F(g.v("x")),
		g.let("k2", F(ahead(g.v("k1"), 2_000_000)),
			g.let("k3", F(ahead(g.v("k2"), 2_000_000)),
				g.let("k4", F(ahead(g.v("k3"), 1_000_000)),
					g.prim("+", g.v("x"), g.prim("/", g.prim("*", h, sum), g.lit(6_000_000)))))))
	param := func(n string) *core.Binding {
		return &core.Binding{Name: n, Mult: ir.Unrestricted, Type: intT, Span: m.Span}
	}
	return core.Decl{Kind: "fn", Name: m.Name + "_step", Modifiers: []string{"total"},
		Params: []*core.Binding{param("x"), param("h")}, Result: intT, Span: m.Span, Body: body}
}

type gen struct{ span ir.Span }

func (g gen) intType() *core.Term { return &core.Term{Kind: core.KCon, Name: "Int", Span: g.span} }

func (g gen) v(name string) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: g.intType(), Span: g.span}
}

func (g gen) lit(n int64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Type: g.intType(), Span: g.span}
}

func (g gen) prim(op string, a, b *core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: op, Args: []*core.Term{a, b}, Type: g.intType(), Span: g.span}
}

func (g gen) app(fn string, args ...*core.Term) *core.Term {
	head := &core.Term{Kind: core.KVar, Name: fn, Span: g.span}
	return &core.Term{Kind: core.KApp, Args: append([]*core.Term{head}, args...), Type: g.intType(), Span: g.span}
}

func (g gen) let(name string, value, body *core.Term) *core.Term {
	return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name, Mult: ir.Unrestricted, Type: g.intType(), Span: g.span}},
		Args: []*core.Term{value, body}, Type: g.intType(), Span: g.span}
}
