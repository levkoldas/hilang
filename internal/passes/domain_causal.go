package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/causal"
)

// The structural-causal-model passes (§23.5) read the module's SCMs:
// std::dist models with an intervention parameter `Option Int` bound by
// one `mechanism`.
var causalDomain = domainTable{
	location: "internal/domains/causal",
	subject:  "structural causal model (a std::dist model with an Option Int intervention)",
	effects:  nil,
	passes: map[string]domainPass{
		"scm-typecheck": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			scms, err := causal.SCMs(v)
			if err != nil || len(scms) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, s := range scms {
				out[s.Model.Name()] = map[string]any{"treatment": s.Treatment, "noises": s.Flow.Draws, "adjust_for": s.AdjustmentSet()}
			}
			return domainOutcome{artifact: out}, true, nil
		}},
		"causal-do-transform": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			md, record, err := causal.DoTransform(v)
			if err != nil || len(record) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"counterfactual-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			scms, err := causal.SCMs(v)
			if err != nil || len(scms) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, s := range scms {
				r, err := causal.CheckCounterfactuals(v, s)
				if err != nil {
					return domainOutcome{}, true, err
				}
				if len(r) > 0 {
					out[s.Model.Name()] = r
				}
			}
			if len(out) == 0 {
				return domainOutcome{}, false, nil
			}
			return domainOutcome{artifact: out}, true, nil
		}},
	},
}
