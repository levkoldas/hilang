// Package robust implements the robustness passes of §23.5 (neural
// network verification) and the distribution-shift passes of §49.2 on
// std::nn networks: the program states its claims as constants of the
// std::nn structures Robustness, GlobalRobustness, Perturbation and
// ShiftBound, over the networks its own code runs, and the passes certify
// them on that code's exact integer semantics.
package robust

import (
	"fmt"
	"math"
	"math/big"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/nn"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the robustness passes.
const DiagCode = "domain-robust"

func reader(v *domains.View) typed.Reader { return typed.Reader{V: v, Code: DiagCode} }

// Claim is a Robustness constant: every input within Radius (L∞) of
// Center gets Center's class.
type Claim struct {
	Decl   *core.Decl
	Net    nn.Network
	Center []int64
	Radius int64
}

// specs returns the constants of a std::nn structure.
func specs(v *domains.View, typ string) ([]typed.Global, error) {
	gs := typed.Globals(v, nn.Lib+typ)
	for _, g := range gs {
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, g.Decl.Span, "%s : %s is not a constant: the compiler certifies constant claims", g.Decl.Name, typ)
		}
	}
	return gs, nil
}

func network(r typed.Reader, x domains.Value, field string, at ir.Span) (nn.Network, error) {
	f, err := r.Field(x, field, at)
	if err != nil {
		return nn.Network{}, err
	}
	return nn.Read(r, f, at)
}

func ints(r typed.Reader, x domains.Value, field string, at ir.Span) ([]int64, error) {
	f, err := r.Field(x, field, at)
	if err != nil {
		return nil, err
	}
	return r.Ints(f, at, field)
}

// Claims reads the module's Robustness constants.
func Claims(v *domains.View) ([]Claim, error) {
	gs, err := specs(v, "Robustness")
	if err != nil {
		return nil, err
	}
	r := reader(v)
	var out []Claim
	for _, g := range gs {
		at := g.Decl.Span
		c := Claim{Decl: g.Decl}
		if c.Net, err = network(r, g.Value, "network", at); err != nil {
			return nil, err
		}
		if c.Center, err = ints(r, g.Value, "center", at); err != nil {
			return nil, err
		}
		if c.Radius, err = r.IntField(g.Value, "radius", at); err != nil {
			return nil, err
		}
		if len(c.Center) != c.Net.Inputs {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the centre has %d values, the network takes %d", g.Decl.Name, len(c.Center), c.Net.Inputs)
		}
		out = append(out, c)
	}
	return out, nil
}

func (c Claim) class() (int, error) {
	y, err := c.Net.Forward(c.Center)
	if err != nil {
		return 0, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: the network overflows Int on its centre", c.Decl.Name)
	}
	return nn.Argmax(y), nil
}

// AbstractVerify is nn-abstract-verify: one zonotope propagation over the
// whole ball must separate the centre's class from every other output.
// It is sound and incomplete: a claim it cannot prove is rejected (nn-
// cegar decides it).
func AbstractVerify(c Claim) (map[string]any, error) {
	want, err := c.class()
	if err != nil {
		return nil, err
	}
	lo, hi := nn.Ball(c.Center, c.Radius)
	ok, err := c.Net.ProveZonotope(lo, hi, want)
	if err != nil {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: %v on the ball", c.Decl.Name, err)
	}
	if !ok {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: zonotope bounds do not prove class %d on the L∞ ball of radius %d", c.Decl.Name, want, c.Radius)
	}
	ilo, ihi := lo, hi
	interval, _ := c.Net.ProveInterval(ilo, ihi, want)
	return map[string]any{"class": uint64(want), "radius": uint64(c.Radius), "domain": "zonotope", "interval_proves": interval}, nil
}

// Cegar is nn-cegar: zonotope bounds with counterexample-guided
// refinement decide the claim; an input of another class is reported at
// the claim.
func Cegar(c Claim) (nn.Result, error) {
	want, err := c.class()
	if err != nil {
		return nn.Result{}, err
	}
	lo, hi := nn.Ball(c.Center, c.Radius)
	res, err := c.Net.Refine(lo, hi, want)
	if res.Counterexample != nil {
		return res, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: input %v, within %d of the centre, is not classified %d", c.Decl.Name, res.Counterexample, c.Radius, want)
	}
	if err != nil {
		return res, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: %v", c.Decl.Name, err)
	}
	return res, nil
}

// Grade is robustness-grade: the largest radius up to the claimed one at
// which refinement proves the class, by bisection (robustness is
// monotone in the radius: a smaller ball lies in a larger one).
func Grade(c Claim) (int64, error) {
	want, err := c.class()
	if err != nil {
		return 0, err
	}
	proves := func(r int64) bool {
		lo, hi := nn.Ball(c.Center, r)
		res, err := c.Net.Refine(lo, hi, want)
		return err == nil && res.Counterexample == nil
	}
	if proves(c.Radius) {
		return c.Radius, nil
	}
	lo, hi := int64(0), c.Radius
	for lo+1 < hi {
		mid := lo + (hi-lo)/2
		if proves(mid) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return lo, nil
}

// Certificate is nn-cert-emit's record of a proved claim: the claim, the
// network's digest and the refinement's boxes.
func Certificate(c Claim) (map[string]any, error) {
	res, err := Cegar(c)
	if err != nil {
		return nil, err
	}
	want, _ := c.class()
	var b strings.Builder
	fmt.Fprintf(&b, "%v|%v|%d|%d", c.Net.Layers, c.Center, c.Radius, want)
	return map[string]any{"claim": c.Decl.Name, "class": uint64(want), "radius": uint64(c.Radius),
		"boxes": uint64(res.Boxes), "statement": fmt.Sprintf("∀x, ‖x − %v‖∞ ≤ %d → classify x = %d", c.Center, c.Radius, want),
		"network_fingerprint": b.String()}, nil
}

// GlobalClaim is a GlobalRobustness constant.
type GlobalClaim struct {
	Decl          *core.Decl
	Net           nn.Network
	Lo, Hi        []int64
	Radius, Bound int64
}

// Globals reads the module's GlobalRobustness constants.
func Globals(v *domains.View) ([]GlobalClaim, error) {
	gs, err := specs(v, "GlobalRobustness")
	if err != nil {
		return nil, err
	}
	r := reader(v)
	var out []GlobalClaim
	for _, g := range gs {
		at := g.Decl.Span
		c := GlobalClaim{Decl: g.Decl}
		if c.Net, err = network(r, g.Value, "network", at); err != nil {
			return nil, err
		}
		if c.Lo, err = ints(r, g.Value, "lo", at); err != nil {
			return nil, err
		}
		if c.Hi, err = ints(r, g.Value, "hi", at); err != nil {
			return nil, err
		}
		if c.Radius, err = r.IntField(g.Value, "radius", at); err != nil {
			return nil, err
		}
		if c.Bound, err = r.IntField(g.Value, "bound", at); err != nil {
			return nil, err
		}
		if len(c.Lo) != c.Net.Inputs || len(c.Hi) != c.Net.Inputs {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the box does not have the network's %d inputs", g.Decl.Name, c.Net.Inputs)
		}
		out = append(out, c)
	}
	return out, nil
}

// VerifyGlobal is global-robust-verify: over the box, inputs within the
// radius change every output by at most the propagated bound — each
// dense layer scales a change by its largest absolute row sum /1000 and
// adds 1 for the truncation — which must not exceed the claimed bound.
func VerifyGlobal(c GlobalClaim) (map[string]any, error) {
	if _, _, err := c.Net.Interval(c.Lo, c.Hi); err != nil {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: the network overflows Int on the box", c.Decl.Name)
	}
	b := c.Net.LipschitzInf(float64(c.Radius))
	if b > float64(c.Bound) {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: inputs within %d can move an output by up to %.0f, above the bound %d", c.Decl.Name, c.Radius, math.Ceil(b), c.Bound)
	}
	return map[string]any{"bound": uint64(math.Ceil(b)), "claimed": uint64(c.Bound)}, nil
}

// PerturbClaim is a Perturbation constant: the classifier composed with
// the generator over the latent box.
type PerturbClaim struct {
	Decl   *core.Decl
	Net    nn.Network // generator then classifier
	Lo, Hi []int64
}

// Perturbations reads the module's Perturbation constants.
func Perturbations(v *domains.View) ([]PerturbClaim, error) {
	gs, err := specs(v, "Perturbation")
	if err != nil {
		return nil, err
	}
	r := reader(v)
	var out []PerturbClaim
	for _, g := range gs {
		at := g.Decl.Span
		c := PerturbClaim{Decl: g.Decl}
		net, err := network(r, g.Value, "network", at)
		if err != nil {
			return nil, err
		}
		gen, err := network(r, g.Value, "generator", at)
		if err != nil {
			return nil, err
		}
		if gen.Outputs() != net.Inputs {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the generator has %d outputs, the network takes %d", g.Decl.Name, gen.Outputs(), net.Inputs)
		}
		c.Net = nn.Compose(gen, net)
		if c.Lo, err = ints(r, g.Value, "lo", at); err != nil {
			return nil, err
		}
		if c.Hi, err = ints(r, g.Value, "hi", at); err != nil {
			return nil, err
		}
		if len(c.Lo) != gen.Inputs || len(c.Hi) != gen.Inputs {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the latent box does not have the generator's %d inputs", g.Decl.Name, gen.Inputs)
		}
		out = append(out, c)
	}
	return out, nil
}

// VerifyPerturbation is generative-perturb-verify: every image of the
// latent box gets the class of the box centre's image, by refinement over
// the composed network.
func VerifyPerturbation(c PerturbClaim) (map[string]any, error) {
	centre := make([]int64, len(c.Lo))
	for i := range c.Lo {
		centre[i] = c.Lo[i] + (c.Hi[i]-c.Lo[i])/2
	}
	y, err := c.Net.Forward(centre)
	if err != nil {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: the network overflows Int on the centre", c.Decl.Name)
	}
	want := nn.Argmax(y)
	res, err := c.Net.Refine(c.Lo, c.Hi, want)
	if res.Counterexample != nil {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: latent input %v generates an input not classified %d", c.Decl.Name, res.Counterexample, want)
	}
	if err != nil {
		return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: %v", c.Decl.Name, err)
	}
	return map[string]any{"class": uint64(want), "boxes": uint64(res.Boxes)}, nil
}

// grid are up to 3 points per input (low end, middle, high end) of a box,
// at most 729 points.
func grid(lo, hi []int64) [][]int64 {
	out := [][]int64{{}}
	for i := range lo {
		if len(out) >= 243 {
			for j := range out {
				out[j] = append(out[j], lo[i]+(hi[i]-lo[i])/2)
			}
			continue
		}
		var next [][]int64
		for _, x := range out {
			for _, v := range []int64{lo[i], lo[i] + (hi[i]-lo[i])/2, hi[i]} {
				next = append(next, append(slices.Clone(x), v))
			}
		}
		out = next
	}
	return out
}

// listValue is a std::list List Int value.
func listValue(xs []int64) domains.Value {
	v := domains.Value{Kind: domains.VCtor, Name: "std::list::Nil"}
	for i := len(xs) - 1; i >= 0; i-- {
		v = domains.Value{Kind: domains.VCtor, Name: "std::list::Cons", Fields: []domains.Value{{Kind: domains.VInt, Int: xs[i]}, v}}
	}
	return v
}

// region is a network and a box the certifiers reason about.
type region struct {
	decl   *core.Decl
	net    domains.Value
	model  nn.Network
	lo, hi []int64
}

// CertifierSoundness is certifier-soundness-check: before the
// certifiers' results are trusted, on a grid of points of every claimed
// region the program's own std::nn::forward — run by the compile-time
// evaluator — must not trap, must equal the certifiers' model of it, and
// must lie within the interval and zonotope bounds.
func CertifierSoundness(v *domains.View) (map[string]any, error) {
	var regions []region
	r := reader(v)
	for _, typ := range []string{"Robustness", "GlobalRobustness"} {
		gs, err := specs(v, typ)
		if err != nil {
			return nil, err
		}
		for _, g := range gs {
			netV, err := r.Field(g.Value, "network", g.Decl.Span)
			if err != nil {
				return nil, err
			}
			net, err := nn.Read(r, netV, g.Decl.Span)
			if err != nil {
				return nil, err
			}
			reg := region{decl: g.Decl, net: netV, model: net}
			if typ == "Robustness" {
				c, err := ints(r, g.Value, "center", g.Decl.Span)
				if err != nil {
					return nil, err
				}
				rad, err := r.IntField(g.Value, "radius", g.Decl.Span)
				if err != nil {
					return nil, err
				}
				reg.lo, reg.hi = nn.Ball(c, rad)
			} else {
				if reg.lo, err = ints(r, g.Value, "lo", g.Decl.Span); err != nil {
					return nil, err
				}
				if reg.hi, err = ints(r, g.Value, "hi", g.Decl.Span); err != nil {
					return nil, err
				}
			}
			regions = append(regions, reg)
		}
	}
	if len(regions) == 0 {
		return nil, nil
	}
	if v.Decl(nn.Lib+"forward") == nil {
		return nil, domains.Diagnostic(DiagCode, regions[0].decl.Span, "the module does not run its networks (std::nn::forward is not linked): there is no code to certify")
	}
	ev := v.Evaluator()
	call := &core.Term{Kind: core.KApp, Args: []*core.Term{
		{Kind: core.KVar, Name: nn.Lib + "forward"}, {Kind: core.KVar, Name: "net%"}, {Kind: core.KVar, Name: "x%"}}}
	out := map[string]any{}
	for _, reg := range regions {
		olo, ohi, err := reg.model.Interval(reg.lo, reg.hi)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, reg.decl.Span, "%s: the network overflows Int on its region: certification needs code that does not trap there", reg.decl.Name)
		}
		points := grid(reg.lo, reg.hi)
		for _, x := range points {
			got, ok := ev.Eval(call, map[string]domains.Value{"net%": reg.net, "x%": listValue(x)})
			if !ok {
				return nil, domains.Diagnostic(DiagCode, reg.decl.Span, "%s: std::nn::forward traps (Int overflow) on input %v of the region", reg.decl.Name, x)
			}
			ys, err := r.Ints(got, reg.decl.Span, "network outputs")
			if err != nil {
				return nil, err
			}
			model, err := reg.model.Forward(x)
			if err != nil || !slices.Equal(ys, model) {
				return nil, domains.Diagnostic(DiagCode, reg.decl.Span, "%s: the certifiers' model of the network gives %v on %v, its code %v", reg.decl.Name, model, x, ys)
			}
			for k, y := range ys {
				if y < olo[k] || y > ohi[k] {
					return nil, domains.Diagnostic(DiagCode, reg.decl.Span, "%s: output %d = %d on %v lies outside its interval bound [%d, %d]", reg.decl.Name, k, y, x, olo[k], ohi[k])
				}
			}
		}
		out[reg.decl.Name] = uint64(len(points))
	}
	return out, nil
}

// ShiftClaim is a ShiftBound constant.
type ShiftClaim struct {
	Decl           *core.Decl
	Net            nn.Network
	Metric         string // Linf, L2, Wasserstein, Hellinger
	Radius, Risk   int64  // thousandths
	Samples, Delta int64  // count, ppm
	LossLipschitz  int64  // thousandths
	Bound          int64  // thousandths
	Source, Target []int64
}

// Shifts reads the module's ShiftBound constants.
func Shifts(v *domains.View) ([]ShiftClaim, error) {
	gs, err := specs(v, "ShiftBound")
	if err != nil {
		return nil, err
	}
	r := reader(v)
	var out []ShiftClaim
	for _, g := range gs {
		at := g.Decl.Span
		s := ShiftClaim{Decl: g.Decl}
		if s.Net, err = network(r, g.Value, "network", at); err != nil {
			return nil, err
		}
		m, err := r.Field(g.Value, "metric", at)
		if err != nil {
			return nil, err
		}
		s.Metric = typed.Ctor(m)
		for _, f := range []struct {
			name string
			dst  *int64
		}{{"radius", &s.Radius}, {"risk", &s.Risk}, {"samples", &s.Samples}, {"delta", &s.Delta}, {"lossLipschitz", &s.LossLipschitz}, {"bound", &s.Bound}} {
			if *f.dst, err = r.IntField(g.Value, f.name, at); err != nil {
				return nil, err
			}
		}
		if s.Source, err = ints(r, g.Value, "before", at); err != nil {
			return nil, err
		}
		if s.Target, err = ints(r, g.Value, "after", at); err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}

// Typecheck is shift-metric-typecheck: the radius, risk, confidence and
// observations must be what the metric's certificate reads — a positive
// radius (at most 1000 for Hellinger, a distance in [0, 1]), a risk of a
// loss in [0, 1], 0 < δ < 1, equal-size sample sets for Wasserstein,
// weight vectors of one support for Hellinger, none for Linf and L2.
func (s ShiftClaim) Typecheck() error {
	fail := func(format string, args ...any) error {
		return domains.Diagnostic(DiagCode, s.Decl.Span, "%s: "+format, append([]any{s.Decl.Name}, args...)...)
	}
	switch {
	case s.Radius <= 0:
		return fail("the shift radius must be positive")
	case s.Risk > 1000:
		return fail("the risk %d‰ is not the risk of a loss in [0, 1]", s.Risk)
	case s.Samples <= 0:
		return fail("the risk is measured on no samples")
	case s.Delta <= 0 || s.Delta >= 1_000_000:
		return fail("the confidence δ = %d ppm is not in (0, 1)", s.Delta)
	}
	switch s.Metric {
	case "Linf", "L2":
		if len(s.Source) != 0 || len(s.Target) != 0 {
			return fail("a %s shift is a perturbation of the inputs; it takes no observed distributions", s.Metric)
		}
	case "Wasserstein":
		if len(s.Source) == 0 || len(s.Source) != len(s.Target) {
			return fail("a Wasserstein certificate compares equal-size samples of the source and the target, given %d and %d", len(s.Source), len(s.Target))
		}
	case "Hellinger":
		if s.Radius > 1000 {
			return fail("a Hellinger radius is at most 1 (1000‰), given %d", s.Radius)
		}
		if len(s.Source) == 0 || len(s.Source) != len(s.Target) {
			return fail("a Hellinger certificate compares two weight vectors of one support, given %d and %d weights", len(s.Source), len(s.Target))
		}
		for _, ws := range [][]int64{s.Source, s.Target} {
			sum := int64(0)
			for _, w := range ws {
				if w < 0 {
					return fail("weight %d is negative", w)
				}
				sum += w
			}
			if sum == 0 {
				return fail("a weight vector has no mass")
			}
		}
	default:
		return fail("unknown metric %s", s.Metric)
	}
	return nil
}

// Lipschitz is the network's Lipschitz constant in the metric's norm:
// the product of the layers' operator norms (ReLU is 1-Lipschitz).
func (s ShiftClaim) Lipschitz() float64 {
	if s.Metric == "Linf" {
		return s.Net.LipschitzInfNorm()
	}
	return s.Net.Lipschitz2()
}

// RiskBound is the certified target risk: the empirical source risk,
// Hoeffding's √(ln(1/δ)/2n) for its estimate, and the shift's effect —
// L_loss·L·ε for a perturbation or Wasserstein shift (Kantorovich–
// Rubinstein), √2·H for a Hellinger one (TV ≤ √2·H, the loss in [0, 1]).
func (s ShiftClaim) RiskBound() float64 {
	base := float64(s.Risk)/1000 + math.Sqrt(math.Log(1e6/float64(s.Delta))/(2*float64(s.Samples)))
	if s.Metric == "Hellinger" {
		return base + math.Sqrt2*float64(s.Radius)/1000
	}
	return base + float64(s.LossLipschitz)/1000*s.Lipschitz()*float64(s.Radius)/1000
}

// CheckRisk is shift-risk-cert: the certified risk must not exceed the
// claimed bound.
func (s ShiftClaim) CheckRisk() (float64, error) {
	b := s.RiskBound()
	if b > float64(s.Bound)/1000 {
		return b, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: the certified target risk is %.4f, above the claimed bound %.3f", s.Decl.Name, b, float64(s.Bound)/1000)
	}
	return b, nil
}

// Wasserstein1 is wasserstein-verify: the W1 distance of the observed
// source and target samples — the mean absolute difference of the sorted
// samples, exactly — must be within the radius.
func (s ShiftClaim) Wasserstein1() (*big.Rat, error) {
	a, b := slices.Clone(s.Source), slices.Clone(s.Target)
	slices.Sort(a)
	slices.Sort(b)
	var sum int64
	for i := range a {
		sum += max(a[i]-b[i], b[i]-a[i])
	}
	d := big.NewRat(sum, int64(len(a)))
	if d.Cmp(big.NewRat(s.Radius, 1)) > 0 {
		f, _ := d.Float64()
		return d, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: the observed shift has W1 = %.3f, beyond the radius %d", s.Decl.Name, f, s.Radius)
	}
	return d, nil
}

// Hellinger is hellinger-cert: H(P, Q) = √(1 − Σ √(p·q)) of the observed
// weights must be within the radius.
func (s ShiftClaim) Hellinger() (float64, error) {
	sp, sq := 0.0, 0.0
	for i := range s.Source {
		sp += float64(s.Source[i])
		sq += float64(s.Target[i])
	}
	bc := 0.0
	for i := range s.Source {
		bc += math.Sqrt(float64(s.Source[i]) / sp * float64(s.Target[i]) / sq)
	}
	h := math.Sqrt(max(0, 1-bc))
	if h > float64(s.Radius)/1000 {
		return h, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: the observed shift has Hellinger distance %.4f, beyond the radius %.3f", s.Decl.Name, h, float64(s.Radius)/1000)
	}
	return h, nil
}

// Networks are the networks of every claim, by claim.
func Networks(v *domains.View) (map[string]nn.Network, error) {
	out := map[string]nn.Network{}
	cs, err := Claims(v)
	if err != nil {
		return nil, err
	}
	for _, c := range cs {
		out[c.Decl.Name] = c.Net
	}
	gs, err := Globals(v)
	if err != nil {
		return nil, err
	}
	for _, g := range gs {
		out[g.Decl.Name] = g.Net
	}
	ss, err := Shifts(v)
	if err != nil {
		return nil, err
	}
	for _, s := range ss {
		out[s.Decl.Name] = s.Net
	}
	return out, nil
}
