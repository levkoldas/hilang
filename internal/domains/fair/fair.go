// Package fair implements the algorithmic-fairness passes of §45.3 on
// std::fair population models — std::dist models returning a Decision,
// the classifier an ordinary HILANG function they apply — and on Audit and
// Pipeline constants. Every quantity is exact: the passes enumerate the
// model's code with rational weights.
package fair

import (
	"fmt"
	"math"
	"math/big"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ppl"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the fairness passes.
const DiagCode = "domain-fair"

// Lib is std::fair's path.
const Lib = "std::fair::"

// Population is a model with fairness contracts.
type Population struct {
	Model       ppl.Model
	Parity      int64 // thousandths; −1 without the contract
	Opportunity int64
	Admissible  []string
}

// Name is the model's name.
func (p Population) Name() string { return p.Model.Name() }

// Span is the model's span.
func (p Population) Span() ir.Span { return p.Model.Span() }

// Populations are the module's models with a parity or opportunity
// contract.
func Populations(v *domains.View) ([]Population, error) {
	var out []Population
	for _, m := range ppl.Models(v) {
		p := Population{Model: m, Parity: -1, Opportunity: -1}
		contract := false
		for _, a := range m.Decl.Attributes {
			name, args := domains.AttributeName(a), domains.AttributeArgs(a)
			switch name {
			case "parity", "opportunity":
				if len(args) != 1 {
					return nil, domains.Diagnostic(DiagCode, m.Span(), "@[%s(ε)] takes the bound in thousandths", name)
				}
				eps, err := strconv.ParseInt(args[0], 10, 64)
				if err != nil || eps < 0 || eps > 1000 {
					return nil, domains.Diagnostic(DiagCode, m.Span(), "@[%s(%s)]: the bound is a gap in thousandths (0 … 1000)", name, args[0])
				}
				if name == "parity" {
					p.Parity = eps
				} else {
					p.Opportunity = eps
				}
				contract = true
			case "admissible":
				p.Admissible = append(p.Admissible, args...)
			}
		}
		if contract {
			out = append(out, p)
		}
	}
	return out, nil
}

// Rates are the exact decision rates of a population.
type Rates struct {
	// Group[g] = P(group = g), Positive[g] = P(ŷ = 1 | group = g),
	// Qualified[g] = P(outcome = 1 | group = g), TruePositive[g] =
	// P(ŷ = 1 | group = g, outcome = 1); Joint[g][y][ŷ] =
	// P(outcome = y, ŷ | group = g).
	Group, Positive, Qualified, TruePositive [2]*big.Rat
	Joint                                    [2][2][2]*big.Rat
	Runs                                     int
}

func field(v *domains.View, x domains.Value, name string, at ir.Span) (int64, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	n, err := r.IntField(x, name, at)
	if err != nil {
		return 0, err
	}
	if n != 0 && n != 1 {
		return 0, domains.Diagnostic(DiagCode, at, "a Decision's %s is %d; fairness contracts read 0 or 1", name, n)
	}
	return n, nil
}

// Rates is fairness-contract-check's reading of the model: its result is
// a std::fair Decision of binary fields on every run, and both groups
// have positive probability.
func (p Population) Rates(v *domains.View) (Rates, error) {
	result := p.Model.Decl.Result
	if result != nil && result.Kind == core.KComputation && len(result.Args) > 0 {
		result = result.Args[0]
	}
	if typed.Head(result) != Lib+"Decision" {
		return Rates{}, domains.Diagnostic(DiagCode, p.Span(), "%s has fairness contracts but returns %s, not a std::fair Decision", p.Name(), result)
	}
	if len(p.Model.Params) != 0 {
		return Rates{}, domains.Diagnostic(DiagCode, p.Span(), "%s has parameters: a population model is closed", p.Name())
	}
	os, err := ppl.Runs(v, p.Model, map[string]domains.Value{})
	if err != nil {
		return Rates{}, err
	}
	var w [2][2][2]*big.Rat
	for g := range 2 {
		for y := range 2 {
			for h := range 2 {
				w[g][y][h] = new(big.Rat)
			}
		}
	}
	for _, o := range os {
		g, err := field(v, o.Result, "group", p.Span())
		if err != nil {
			return Rates{}, err
		}
		y, err := field(v, o.Result, "outcome", p.Span())
		if err != nil {
			return Rates{}, err
		}
		h, err := field(v, o.Result, "predicted", p.Span())
		if err != nil {
			return Rates{}, err
		}
		w[g][y][h].Add(w[g][y][h], o.Weight)
	}
	r := Rates{Runs: len(os)}
	total := new(big.Rat)
	for g := range 2 {
		for y := range 2 {
			for h := range 2 {
				total.Add(total, w[g][y][h])
			}
		}
	}
	if total.Sign() == 0 {
		return Rates{}, domains.Diagnostic(DiagCode, p.Span(), "%s has no runs of positive weight", p.Name())
	}
	for g := range 2 {
		mass := new(big.Rat)
		for y := range 2 {
			for h := range 2 {
				mass.Add(mass, w[g][y][h])
			}
		}
		if mass.Sign() == 0 {
			return Rates{}, domains.Diagnostic(DiagCode, p.Span(), "%s never draws group %d: its gaps are undefined", p.Name(), g)
		}
		r.Group[g] = new(big.Rat).Quo(mass, total)
		pos := new(big.Rat).Add(w[g][0][1], w[g][1][1])
		r.Positive[g] = new(big.Rat).Quo(pos, mass)
		qual := new(big.Rat).Add(w[g][1][0], w[g][1][1])
		r.Qualified[g] = new(big.Rat).Quo(qual, mass)
		if qual.Sign() == 0 && p.Opportunity >= 0 {
			return Rates{}, domains.Diagnostic(DiagCode, p.Span(), "%s has no applicant of group %d with outcome 1: equal opportunity is undefined", p.Name(), g)
		}
		r.TruePositive[g] = new(big.Rat)
		if qual.Sign() != 0 {
			r.TruePositive[g].Quo(w[g][1][1], qual)
		}
		for y := range 2 {
			for h := range 2 {
				r.Joint[g][y][h] = new(big.Rat).Quo(w[g][y][h], mass)
			}
		}
	}
	return r, nil
}

func gap(a [2]*big.Rat) *big.Rat {
	d := new(big.Rat).Sub(a[0], a[1])
	return d.Abs(d)
}

// ParityGap and OpportunityGap are the exact gaps.
func (r Rates) ParityGap() *big.Rat      { return gap(r.Positive) }
func (r Rates) OpportunityGap() *big.Rat { return gap(r.TruePositive) }

func milli(r *big.Rat) float64 {
	f, _ := r.Float64()
	return f * 1000
}

// Verify is distribution-fair-verify: the exact gaps meet the contracts.
func (p Population) Verify(r Rates) error {
	for _, c := range []struct {
		name string
		eps  int64
		gap  *big.Rat
	}{{"parity", p.Parity, r.ParityGap()}, {"opportunity", p.Opportunity, r.OpportunityGap()}} {
		if c.eps >= 0 && c.gap.Cmp(big.NewRat(c.eps, 1000)) > 0 {
			return domains.Diagnostic(DiagCode, p.Span(), "%s: the %s gap is %s ≈ %.1f‰, above the contract's %d‰", p.Name(), c.name, c.gap.RatString(), milli(c.gap), c.eps)
		}
	}
	return nil
}

// Graphical is graphical-fair-check: in the model's causal graph (a draw
// is caused by the draws its distribution reads), the prediction must
// not depend on the protected group through any path — directly, or
// through a draw the group influences — except through the admissible
// draws.
func (p Population) Graphical(v *domains.View) (map[string]any, error) {
	s, ok := ppl.DataFlow(v, p.Model)
	if !ok || len(s.Args) != 3 {
		return nil, domains.Diagnostic(DiagCode, p.Span(), "%s is not a chain of draws ending in Decision.mk group outcome prediction: its causal graph is not read", p.Name())
	}
	if len(s.Args[0]) != 1 {
		return nil, domains.Diagnostic(DiagCode, p.Span(), "%s's group is not one draw: the protected attribute must be drawn", p.Name())
	}
	group := s.Args[0][0]
	tainted := map[string]bool{group: true}
	for _, d := range s.Draws {
		if slices.Contains(p.Admissible, d) {
			continue
		}
		for _, parent := range s.Parents[d] {
			if tainted[parent] {
				tainted[d] = true
			}
		}
	}
	for _, d := range s.Args[2] {
		if tainted[d] {
			via := ""
			if d != group {
				via = " through " + d
			}
			return nil, domains.Diagnostic(DiagCode, s.Spans[d], "%s: the prediction depends on the protected %s%s", p.Name(), group, via)
		}
	}
	return map[string]any{"protected": group, "prediction_reads": s.Args[2], "admissible": p.Admissible}, nil
}

// MonitorSource is fairness-monitor-gen's generated runtime monitor: from
// the counts of decisions (n_g) and positive decisions (p_g) per group it
// raises the alarm when |p₀/n₀ − p₁/n₁| exceeds ε, computed without
// division as |p₀·n₁ − p₁·n₀|·1000 > ε·n₀·n₁.
func MonitorSource(name string, eps int64) string {
	return fmt.Sprintf(`module generated::%s where
  /// Whether the observed parity gap exceeds %d‰.
  total fn %s (n0 : Int) (p0 : Int) (n1 : Int) (p1 : Int) : Bool
    = let d = p0 * n1 - p1 * n0 in
      let a = if d < 0 then 0 - d else d in
      n0 > 0 && n1 > 0 && a * 1000 > %d * n0 * n1
`, name, eps, name, eps)
}

// Explain is unfairness-explain-gen's decomposition of the parity gap
// over the outcome: P(ŷ = 1 | g) = Σ_y P(y | g)·P(ŷ = 1 | y, g), so the gap
// splits into the base rates' difference and the error rates'.
func (r Rates) Explain() map[string]any {
	out := map[string]any{"parity_gap": r.ParityGap().RatString()}
	for g := range 2 {
		for y := range 2 {
			out[fmt.Sprintf("P(outcome=%d, predicted=1 | group=%d)", y, g)] = r.Joint[g][y][1].RatString()
		}
		out[fmt.Sprintf("P(outcome=1 | group=%d)", g)] = r.Qualified[g].RatString()
	}
	return out
}

// AuditClaim is an Audit constant.
type AuditClaim struct {
	Decl      *core.Decl
	Decisions [][3]int64
	Epsilon   int64
	Delta     int64
}

// Audits reads the module's Audit constants.
func Audits(v *domains.View) ([]AuditClaim, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []AuditClaim
	for _, g := range typed.Globals(v, Lib+"Audit") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s : Audit is not a constant", g.Decl.Name)
		}
		a := AuditClaim{Decl: g.Decl}
		dv, err := r.Field(g.Value, "decisions", at)
		if err != nil {
			return nil, err
		}
		ds, err := r.List(dv, at, "decisions")
		if err != nil {
			return nil, err
		}
		for _, d := range ds {
			var rec [3]int64
			for i, f := range []string{"group", "outcome", "predicted"} {
				if rec[i], err = field(v, d, f, at); err != nil {
					return nil, err
				}
			}
			a.Decisions = append(a.Decisions, rec)
		}
		if a.Epsilon, err = r.IntField(g.Value, "epsilon", at); err != nil {
			return nil, err
		}
		if a.Delta, err = r.IntField(g.Value, "delta", at); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, nil
}

// Bound is relational-prob-post: with probability at least 1 − δ the
// true parity gap is at most the observed gap plus Hoeffding's
// √(ln(4/δ)/(2n_g)) for each group's rate (a union bound over the two
// estimates, two-sided); the bound must be within ε.
func (a AuditClaim) Bound() (float64, float64, error) {
	var n, pos [2]float64
	for _, d := range a.Decisions {
		n[d[0]]++
		pos[d[0]] += float64(d[2])
	}
	if n[0] == 0 || n[1] == 0 {
		return 0, 0, domains.Diagnostic(DiagCode, a.Decl.Span, "%s observes no decision for group %d", a.Decl.Name, map[bool]int{true: 0, false: 1}[n[0] == 0])
	}
	if a.Delta <= 0 || a.Delta >= 1_000_000 {
		return 0, 0, domains.Diagnostic(DiagCode, a.Decl.Span, "%s: δ = %d ppm is not in (0, 1)", a.Decl.Name, a.Delta)
	}
	observed := math.Abs(pos[0]/n[0] - pos[1]/n[1])
	delta := float64(a.Delta) / 1e6
	bound := observed + math.Sqrt(math.Log(4/delta)/(2*n[0])) + math.Sqrt(math.Log(4/delta)/(2*n[1]))
	if bound > float64(a.Epsilon)/1000 {
		return observed, bound, domains.Diagnostic(DiagCode, a.Decl.Span, "%s: %d decisions certify a parity gap of at most %.3f with confidence %.4f, not %.3f",
			a.Decl.Name, len(a.Decisions), bound, 1-delta, float64(a.Epsilon)/1000)
	}
	return observed, bound, nil
}

// PipelineClaim is a Pipeline constant.
type PipelineClaim struct {
	Decl    *core.Decl
	Stages  []string
	Gaps    []int64
	Epsilon int64
}

// Pipelines reads the module's Pipeline constants.
func Pipelines(v *domains.View) ([]PipelineClaim, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []PipelineClaim
	for _, g := range typed.Globals(v, Lib+"Pipeline") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s : Pipeline is not a constant", g.Decl.Name)
		}
		p := PipelineClaim{Decl: g.Decl}
		sv, err := r.Field(g.Value, "stages", at)
		if err != nil {
			return nil, err
		}
		ss, err := r.List(sv, at, "stages")
		if err != nil {
			return nil, err
		}
		for _, s := range ss {
			name, err := r.StrField(s, "stageName", at)
			if err != nil {
				return nil, err
			}
			d, err := r.IntField(s, "disparity", at)
			if err != nil {
				return nil, err
			}
			p.Stages = append(p.Stages, name)
			p.Gaps = append(p.Gaps, d)
		}
		if p.Epsilon, err = r.IntField(g.Value, "epsilon", at); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, nil
}

// Compose is fair-pipeline-check: parity gaps compose additively along a
// pipeline (the triangle inequality over the stages' rate changes), and
// the sum must be within the pipeline's ε.
func (p PipelineClaim) Compose() (int64, error) {
	var sum int64
	for _, g := range p.Gaps {
		sum += g
	}
	if sum > p.Epsilon {
		return sum, domains.Diagnostic(DiagCode, p.Decl.Span, "%s: its stages add parity gaps of up to %d‰, above %d‰", p.Decl.Name, sum, p.Epsilon)
	}
	return sum, nil
}
