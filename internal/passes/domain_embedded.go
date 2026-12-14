package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/checks"
	"hilang/internal/domains/embedded"
	"hilang/internal/domains/hrank"
	"hilang/internal/domains/proof"
)

func embeddedDecl(g embedded.Program) string { return g.Decl }
func fpDecl(f embedded.FP) string            { return f.Spec }

// embeddedOf runs fn on each std::embedded program of the module.
func embeddedOf(fn func(embedded.Program) (any, error)) domainRun {
	return scoped([]string{"Embedded"}, eachOf(embedded.Extract, embeddedDecl, func(_ *domains.View, g embedded.Program) (any, error) { return fn(g) }))
}

// embeddedReport is embeddedOf for a Report pass.
func embeddedReport(fn func(embedded.Program) (any, error)) domainRun {
	return scoped([]string{"Embedded"}, reportOf(embedded.Extract, embeddedDecl, func(_ *domains.View, g embedded.Program) (any, error) { return fn(g) }))
}

// The §18.9 passes: the synchronous, intermittent and floating-point
// passes read std::embedded operations and FpSpec constants
// (internal/domains/embedded); higher-rank-elab the module's polymorphic
// functions (internal/domains/hrank); guard-check, spec-ct-check,
// ml-cost-model and gradual-verify its corecursive functions, its machine
// IR, its CostModel constants and its contracts (internal/domains/checks);
// isabelle-export its theorems (internal/domains/proof).
var embeddedDomain = domainTable{
	location: "internal/domains/embedded",
	subject:  "std::embedded operation or FpSpec, polymorphic, @[corecursive] or @[spec_ct] function, CostModel, contract or theorem for this pass",
	passes: map[string]domainPass{
		"sync-clock-check": {class: Check, run: embeddedOf(func(g embedded.Program) (any, error) {
			if len(g.Equations) == 0 {
				return map[string]any{"equations": uint64(0)}, nil
			}
			order, err := g.CheckClocks()
			return map[string]any{"instant_order": order}, err
		})},
		"reactor-schedule": {class: Report, run: embeddedReport(func(g embedded.Program) (any, error) {
			order, bound, err := g.Schedule()
			return map[string]any{"schedule": nonNilStrings(order), "tick_bound_us": uint64(bound)}, err
		})},
		"intermittent-checkpoint": {class: Report, run: embeddedReport(func(g embedded.Program) (any, error) {
			if len(g.Tasks) == 0 {
				return map[string]any{"checkpoints_before": []string{}}, nil
			}
			cps, _, err := g.Checkpoints()
			return map[string]any{"checkpoints_before": nonNilStrings(cps)}, err
		})},
		"energy-grade": {class: Report, run: embeddedReport(func(g embedded.Program) (any, error) {
			if len(g.Tasks) == 0 {
				return map[string]any{"energy_uj": uint64(0)}, nil
			}
			cps, energy, err := g.Checkpoints()
			return map[string]any{"energy_uj": uint64(energy), "checkpoints": uint64(len(cps) + 1)}, err
		})},
		"fp-check": {class: Check, run: eachOf(embedded.ExtractFP, fpDecl, func(_ *domains.View, f embedded.FP) (any, error) {
			b, err := f.Check()
			return map[string]any{"function": f.Function.Name, "error_bound": embedded.FormatBound(b)}, err
		})},
		"precision-tune": {class: Report, run: reportOf(embedded.ExtractFP, fpDecl, func(_ *domains.View, f embedded.FP) (any, error) {
			p, b, err := f.Tune()
			return map[string]any{"function": f.Function.Name, "precision": p, "error_bound": embedded.FormatBound(b)}, err
		})},
		"higher-rank-elab": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			g, ok := hrank.Extract(v)
			if !ok {
				return domainOutcome{}, false, nil
			}
			r, err := g.Check()
			return domainOutcome{artifact: r, fields: r}, true, err
		}},
		"guard-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			c, ok := checks.ExtractCorecursion(v)
			if !ok {
				return domainOutcome{}, false, nil
			}
			r, err := c.CheckGuards()
			return domainOutcome{artifact: map[string]any{"guarded_references": r}}, true, err
		}},
		"spec-ct-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			s, ok, err := checks.ExtractSpeculation(v)
			if err != nil || !ok {
				return domainOutcome{}, ok, err
			}
			r, err := s.CheckSpecCT()
			return domainOutcome{artifact: map[string]any{"loads": r, "window": uint64(s.Window)}}, true, err
		}},
		"ml-cost-model": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			ms, err := checks.ExtractModels(v)
			if err != nil || len(ms) == 0 {
				return domainOutcome{}, err != nil, err
			}
			fields := map[string]any{}
			for _, m := range ms {
				c, err := m.ValidateModel(v.Data)
				if err != nil {
					return domainOutcome{}, true, err
				}
				fields[c.Model] = map[string]any{"suggested_opt": uint64(c.Suggested), "chosen_opt": uint64(c.Chosen), "source": c.Source,
					"regret_blocks": uint64(c.Regret), "predicted": int64Map(c.Predicted), "measured_blocks": int64Map(c.Measured)}
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"gradual-verify": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			cs, ok := checks.Gradual(v)
			if !ok {
				return domainOutcome{}, false, nil
			}
			fields := map[string]any{}
			for _, c := range cs {
				fields[c.Function+" "+c.Kind+" "+c.Text] = c.Mode
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"isabelle-export": {class: Artifact, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			thy, skipped, err := l.Isabelle("Exported")
			if err != nil {
				return domainOutcome{}, err
			}
			return domainOutcome{artifact: map[string]any{"theory": thy, "not_exported": skipped}}, nil
		})},
	},
	emitters: map[string]domainEmitter{
		"isabelle": func(v *domains.View) ([]byte, error) {
			l, ok, err := proof.Extract(v)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("--emit isabelle needs a theorem")
			}
			thy, _, err := l.Isabelle("Exported")
			return []byte(thy), err
		},
	},
}

func int64Map(m map[string]int64) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
