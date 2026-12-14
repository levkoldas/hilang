package passes

import (
	"math"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/fair"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// The fairness passes (§45.3) read the module's std::fair population
// models (std::dist models with @[parity] or @[opportunity] contracts)
// and its Audit and Pipeline constants.
var fairDomain = domainTable{
	location: "internal/domains/fair",
	subject:  "std::fair population model, Audit or Pipeline",
	effects:  nil,
	passes: map[string]domainPass{
		"fairness-contract-check": {class: Check, run: eachPopulation(func(v *domains.View, p fair.Population, r fair.Rates) (any, error) {
			return map[string]any{"parity": p.Parity, "opportunity": p.Opportunity, "runs": uint64(r.Runs)}, nil
		})},
		"distribution-fair-verify": {class: Check, run: eachPopulation(func(v *domains.View, p fair.Population, r fair.Rates) (any, error) {
			return map[string]any{"parity_gap": r.ParityGap().RatString(), "opportunity_gap": r.OpportunityGap().RatString()}, p.Verify(r)
		})},
		"graphical-fair-check": {class: Check, run: eachPopulation(func(v *domains.View, p fair.Population, _ fair.Rates) (any, error) {
			return p.Graphical(v)
		})},
		"sufficient-condition-synth": {class: Report, run: populationReport(func(v *domains.View, p fair.Population, r fair.Rates) (any, error) {
			// The tightest contracts the model meets are its exact gaps.
			return map[string]any{"parity_le_milli": uint64(math.Ceil(ratMilli(r.ParityGap()))), "opportunity_le_milli": uint64(math.Ceil(ratMilli(r.OpportunityGap())))}, nil
		})},
		"unfairness-explain-gen": {class: Report, run: populationReport(func(v *domains.View, p fair.Population, r fair.Rates) (any, error) {
			return r.Explain(), nil
		})},
		"fairness-grade-report": {class: Report, run: populationReport(func(v *domains.View, p fair.Population, r fair.Rates) (any, error) {
			return map[string]any{"parity_gap": r.ParityGap().RatString(), "opportunity_gap": r.OpportunityGap().RatString(),
				"group1_share": r.Group[1].RatString(), "runs": uint64(r.Runs)}, nil
		})},
		"fairness-monitor-gen": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := fair.Populations(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := *v.Data
			out.Decls = append([]core.Decl(nil), v.Data.Decls...)
			var record []any
			for _, p := range ps {
				if p.Parity < 0 {
					continue
				}
				if _, err := p.Rates(v); err != nil {
					return domainOutcome{}, true, err
				}
				name := domains.FreshName(&out, p.Name()+"_alarm")
				gen, err := splice.Elaborate(fair.MonitorSource(name, p.Parity))
				if err != nil {
					return domainOutcome{}, true, domains.Diagnostic(fair.DiagCode, p.Span(), "%v", err)
				}
				if _, err := splice.Add(&out, gen, p.Span()); err != nil {
					return domainOutcome{}, true, err
				}
				record = append(record, map[string]any{"model": p.Name(), "epsilon": uint64(p.Parity), "monitor": typed.Decl(&out, name).Name})
			}
			if len(record) == 0 {
				return domainOutcome{}, false, nil
			}
			return domainOutcome{artifact: record, module: &out}, true, nil
		}},
		"relational-prob-post": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			as, err := fair.Audits(v)
			if err != nil || len(as) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, a := range as {
				observed, bound, err := a.Bound()
				if err != nil {
					return domainOutcome{}, true, err
				}
				out[a.Decl.Name] = map[string]any{"observed_ppm": uint64(math.Round(observed * 1e6)), "bound_ppm": uint64(math.Ceil(bound * 1e6))}
			}
			return domainOutcome{artifact: out}, true, nil
		}},
		"fair-pipeline-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := fair.Pipelines(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, p := range ps {
				sum, err := p.Compose()
				if err != nil {
					return domainOutcome{}, true, err
				}
				out[p.Decl.Name] = map[string]any{"stages": p.Stages, "composed": uint64(sum)}
			}
			return domainOutcome{artifact: out}, true, nil
		}},
	},
}

func ratMilli(r interface{ Float64() (float64, bool) }) float64 {
	f, _ := r.Float64()
	return f * 1000
}

func eachPopulation(fn func(*domains.View, fair.Population, fair.Rates) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := fair.Populations(v)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := map[string]any{}
		for _, p := range ps {
			r, err := p.Rates(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			res, err := fn(v, p, r)
			if err != nil {
				return domainOutcome{}, true, err
			}
			out[p.Name()] = res
		}
		return domainOutcome{artifact: out}, true, nil
	}
}

func populationReport(fn func(*domains.View, fair.Population, fair.Rates) (any, error)) domainRun {
	run := eachPopulation(fn)
	return func(v *domains.View) (domainOutcome, bool, error) {
		o, ok, err := run(v)
		o.fields, _ = o.artifact.(map[string]any)
		return o, ok, err
	}
}
