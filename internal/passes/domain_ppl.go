package passes

import (
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ppl"
)

// The probabilistic-programming passes (§39.3) read the module's models —
// functions performing std::dist's Prob — and its inference sites, the
// `handle` expressions running a model under std::dist's handlers.
var pplDomain = domainTable{
	location: "internal/domains/ppl",
	subject:  "std::dist model (a function performing Prob) or inference site",
	effects:  nil,
	passes: map[string]domainPass{
		"measure-kernel-typecheck":   {class: Check, run: pplCheck(ppl.Typecheck)},
		"commutative-verify":         {class: Check, run: pplCheck(ppl.Commutative)},
		"bayesian-sep-verify":        {class: Check, run: pplCheck(ppl.Separation)},
		"inference-refinement-check": {class: Check, run: pplCheck(ppl.Refinement)},
		"coredppl-soundness":         {class: Check, run: pplCheck(ppl.Soundness)},
		"incremental-density": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			r, err := ppl.Density(v)
			if err != nil || len(r) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: r, fields: map[string]any{"models": r}}, true, nil
		}},
		"variable-elim-compile": {class: Transform, run: pplLower(ppl.CompileEnumeration)},
		"lazy-kc-lower":         {class: Transform, run: pplLower(ppl.CompileCircuits)},
		"adev-lower":            {class: Transform, run: pplLower(ppl.CompileDerivatives)},
		"gradinf-transform":     {class: Transform, run: pplLower(ppl.LogEvidenceGradients)},
	},
}

// pplCheck runs a check over the module's models; a module without
// models has nothing for it.
func pplCheck[R any](check func(*domains.View) (R, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		if len(ppl.Models(v)) == 0 {
			return domainOutcome{}, false, nil
		}
		r, err := check(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return domainOutcome{artifact: r}, true, nil
	}
}

// pplLower runs a lowering; one that changes nothing has nothing to do.
func pplLower(lower func(*domains.View) (core.ModuleData, []any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		md, record, err := lower(v)
		if err != nil || len(record) == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: record, module: &md}, true, nil
	}
}
