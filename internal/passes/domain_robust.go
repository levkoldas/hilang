package passes

import (
	"math"

	"hilang/internal/domains"
	"hilang/internal/domains/robust"
)

// The network-verification passes (§23.5) and distribution-shift passes
// (§49.2) read the program's std::nn claims: Robustness, GlobalRobustness,
// Perturbation and ShiftBound constants over its networks.
var robustDomain = domainTable{
	location: "internal/domains/robust",
	subject:  "std::nn Robustness, GlobalRobustness, Perturbation or ShiftBound constant",
	effects:  nil,
	passes: map[string]domainPass{
		"nn-abstract-verify": {class: Check, run: eachClaim(func(c robust.Claim) (any, error) { return robust.AbstractVerify(c) })},
		"nn-cegar": {class: Check, run: eachClaim(func(c robust.Claim) (any, error) {
			res, err := robust.Cegar(c)
			return map[string]any{"boxes": uint64(res.Boxes)}, err
		})},
		"robustness-grade": {class: Report, run: claimReport(func(c robust.Claim) (any, error) {
			r, err := robust.Grade(c)
			return map[string]any{"certified_radius": uint64(r), "claimed_radius": uint64(c.Radius)}, err
		})},
		"nn-cert-emit": {class: Report, run: claimReport(func(c robust.Claim) (any, error) { return robust.Certificate(c) })},
		"shift-metric-typecheck": {class: Check, run: eachShift(func(s robust.ShiftClaim) (any, error) {
			return map[string]any{"metric": s.Metric, "radius": uint64(s.Radius)}, s.Typecheck()
		})},
		"shift-risk-cert": {class: Check, run: eachShift(func(s robust.ShiftClaim) (any, error) {
			if err := s.Typecheck(); err != nil {
				return nil, err
			}
			b, err := s.CheckRisk()
			return map[string]any{"risk_bound_ppm": uint64(math.Ceil(b * 1e6)), "claimed": uint64(s.Bound)}, err
		})},
		"wasserstein-verify": {class: Check, run: eachShift(func(s robust.ShiftClaim) (any, error) {
			if s.Metric != "Wasserstein" {
				return nil, nil
			}
			if err := s.Typecheck(); err != nil {
				return nil, err
			}
			d, err := s.Wasserstein1()
			return map[string]any{"w1": d.RatString()}, err
		})},
		"hellinger-cert": {class: Check, run: eachShift(func(s robust.ShiftClaim) (any, error) {
			if s.Metric != "Hellinger" {
				return nil, nil
			}
			if err := s.Typecheck(); err != nil {
				return nil, err
			}
			h, err := s.Hellinger()
			return map[string]any{"hellinger_ppm": uint64(math.Ceil(h * 1e6)), "tv_bound_ppm": uint64(math.Ceil(math.Sqrt2 * h * 1e6))}, err
		})},
		"generative-perturb-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := robust.Perturbations(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, p := range ps {
				r, err := robust.VerifyPerturbation(p)
				if err != nil {
					return domainOutcome{}, true, err
				}
				out[p.Decl.Name] = r
			}
			return domainOutcome{artifact: out}, true, nil
		}},
		"global-robust-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			gs, err := robust.Globals(v)
			if err != nil || len(gs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, g := range gs {
				r, err := robust.VerifyGlobal(g)
				if err != nil {
					return domainOutcome{}, true, err
				}
				out[g.Decl.Name] = r
			}
			return domainOutcome{artifact: out}, true, nil
		}},
		"certifier-soundness-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			r, err := robust.CertifierSoundness(v)
			if err != nil || len(r) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: r}, true, nil
		}},
		"lipschitz-compose": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			nets, err := robust.Networks(v)
			if err != nil || len(nets) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for name, n := range nets {
				out[name] = map[string]any{"linf_ppm": uint64(math.Ceil(n.LipschitzInfNorm() * 1e6)), "l2_ppm": uint64(math.Ceil(n.Lipschitz2() * 1e6))}
			}
			return domainOutcome{artifact: out, fields: out}, true, nil
		}},
		"shift-grade-report": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			ss, err := robust.Shifts(v)
			if err != nil || len(ss) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, s := range ss {
				if err := s.Typecheck(); err != nil {
					return domainOutcome{}, true, err
				}
				out[s.Decl.Name] = map[string]any{"metric": s.Metric, "radius": uint64(s.Radius),
					"lipschitz_ppm": uint64(math.Ceil(s.Lipschitz() * 1e6)), "risk_bound_ppm": uint64(math.Ceil(s.RiskBound() * 1e6))}
			}
			return domainOutcome{artifact: out, fields: out}, true, nil
		}},
	},
}

func eachClaim(fn func(robust.Claim) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cs, err := robust.Claims(v)
		if err != nil || len(cs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := map[string]any{}
		for _, c := range cs {
			r, err := fn(c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			out[c.Decl.Name] = r
		}
		return domainOutcome{artifact: out}, true, nil
	}
}

func claimReport(fn func(robust.Claim) (any, error)) domainRun {
	run := eachClaim(fn)
	return func(v *domains.View) (domainOutcome, bool, error) {
		o, ok, err := run(v)
		o.fields, _ = o.artifact.(map[string]any)
		return o, ok, err
	}
}

// eachShift runs fn on every ShiftBound claim; claims fn has nothing for
// (nil, nil) are skipped, and a module with none has nothing for the pass.
func eachShift(fn func(robust.ShiftClaim) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ss, err := robust.Shifts(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		out := map[string]any{}
		for _, s := range ss {
			r, err := fn(s)
			if err != nil {
				return domainOutcome{}, true, err
			}
			if r != nil {
				out[s.Decl.Name] = r
			}
		}
		if len(out) == 0 {
			return domainOutcome{}, false, nil
		}
		return domainOutcome{artifact: out}, true, nil
	}
}
