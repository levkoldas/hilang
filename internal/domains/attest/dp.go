package attest

import (
	"math"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
)

// Release is one std::privacy release.
type Release struct {
	Label       string
	query       domains.Value
	Sensitivity int64
	Epsilon     int64 // thousandths
}

// Budget is a std::privacy budget over one dataset.
type Budget struct {
	Decl     *core.Decl
	Records  []int64
	Releases []Release
	Epsilon  int64
	ev       *domains.Evaluator
}

// Budgets reads the module's std::privacy budgets.
func Budgets(v *domains.View) ([]Budget, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Budget
	for _, g := range typed.Globals(v, "std::privacy::Budget") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s: a privacy budget must be a constant", g.Decl.Name)
		}
		b := Budget{Decl: g.Decl, ev: v.Evaluator()}
		rv, err := r.Field(g.Value, "records", at)
		if err != nil {
			return nil, err
		}
		if b.Records, err = r.Ints(rv, at, "records"); err != nil {
			return nil, err
		}
		if b.Epsilon, err = r.IntField(g.Value, "epsilon", at); err != nil {
			return nil, err
		}
		lv, err := r.Field(g.Value, "releases", at)
		if err != nil {
			return nil, err
		}
		rels, err := r.List(lv, at, "releases")
		if err != nil {
			return nil, err
		}
		for _, x := range rels {
			var rel Release
			if rel.Label, err = r.StrField(x, "label", at); err != nil {
				return nil, err
			}
			if rel.query, err = r.Field(x, "query", at); err != nil {
				return nil, err
			}
			if rel.Sensitivity, err = r.IntField(x, "sensitivity", at); err != nil {
				return nil, err
			}
			if rel.Epsilon, err = r.IntField(x, "epsilon", at); err != nil {
				return nil, err
			}
			if rel.Epsilon <= 0 {
				return nil, domains.Diagnostic(DiagCode, at, "%s: release %s spends no privacy (ε = 0)", b.Decl.Name, rel.Label)
			}
			b.Releases = append(b.Releases, rel)
		}
		out = append(out, b)
	}
	return out, nil
}

func (b Budget) run(rel Release, xs []int64) (int64, error) {
	y, ok := b.ev.Apply(rel.query, domains.IntList(xs))
	if !ok || y.Kind != domains.VInt && y.Kind != domains.VNat {
		return 0, domains.Diagnostic(DiagCode, b.Decl.Span, "%s: query %s does not evaluate on %v", b.Decl.Name, rel.Label, xs)
	}
	return y.Int, nil
}

// Check composes the budget and validates each release (dp-sensitivity-
// check): sequential composition adds the releases' ε, which must stay
// within the budget; on the recorded data, removing any one record must
// change each query's result by at most its declared L1 sensitivity Δ
// (each neighbouring dataset is evaluated with the query's own code); and
// each release's Laplace scale is Δ/ε. A violation is rejected at the
// budget.
func (b Budget) Check() (map[string]any, error) {
	var total int64
	scales := map[string]any{}
	for _, rel := range b.Releases {
		total += rel.Epsilon
		base, err := b.run(rel, b.Records)
		if err != nil {
			return nil, err
		}
		for i := range b.Records {
			alt, err := b.run(rel, append(slices.Clone(b.Records[:i]), b.Records[i+1:]...))
			if err != nil {
				return nil, err
			}
			if d := alt - base; d > rel.Sensitivity || -d > rel.Sensitivity {
				return nil, domains.Diagnostic(DiagCode, b.Decl.Span, "%s: release %s declares sensitivity %d, but removing record %d (%d) changes it by %d",
					b.Decl.Name, rel.Label, rel.Sensitivity, i, b.Records[i], int64(math.Abs(float64(d))))
			}
		}
		scales[rel.Label] = uint64(math.Round(float64(rel.Sensitivity) * 1000 * 1000 / float64(rel.Epsilon)))
	}
	if total > b.Epsilon {
		return nil, domains.Diagnostic(DiagCode, b.Decl.Span, "%s: the releases spend ε = %d‰, over the budget of %d‰", b.Decl.Name, total, b.Epsilon)
	}
	return map[string]any{"epsilon_milli": uint64(total), "budget_milli": uint64(b.Epsilon), "laplace_scales_milli": scales}, nil
}
