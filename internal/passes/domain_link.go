package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/combsched"
	"hilang/internal/domains/link"
)

// linkRun runs fn on the module linked for verification.
func linkRun(fn func(*link.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		g, ok, err := link.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(g)
		return domainOutcome{artifact: r}, true, err
	}
}

// schedReport runs fn on the scheduling regions of the module's
// @[schedule] functions; the result is also the manifest's report.
func schedReport(fn func(*domains.View, *combsched.Program) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		g, ok, err := combsched.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(v, g)
		return domainOutcome{artifact: r, fields: r}, true, err
	}
}

// The linking passes (§23.5) link the module's real object
// (internal/domains/link); the scheduling passes read the backend's
// scheduling regions (internal/domains/combsched).
var linkDomain = domainTable{
	location: "internal/domains/link",
	subject:  "@[verify_link] or @[schedule] function for this pass",
	passes: map[string]domainPass{
		"mold-link": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			out, ok, err := linkRun(func(g *link.Program) (any, error) { return g.ParallelLink() })(v)
			if err == nil && ok {
				l := out.artifact.(link.Link)
				out.fields = map[string]any{"digest": l.Digest, "bytes": l.Bytes, "inputs": l.Inputs, "sections": l.Sections,
					"symbols": l.Symbols, "relocations": l.Relocations}
				out.artifact = out.fields
			}
			return out, ok, err
		}},
		"bisection-link-verify": {class: Check, run: linkRun(func(g *link.Program) (any, error) { return g.Revalidate() })},
		"scheduler-combinatorial": {class: Report, run: schedReport(func(_ *domains.View, g *combsched.Program) (map[string]any, error) {
			return g.Schedule()
		})},
		"rl-suggest-validate": {class: Report, run: schedReport(func(v *domains.View, g *combsched.Program) (map[string]any, error) {
			ps, err := combsched.ExtractPolicies(v)
			if err != nil {
				return nil, err
			}
			out := map[string]any{}
			for _, p := range ps {
				r, err := p.Validate(g)
				if err != nil {
					return nil, err
				}
				out[p.Decl.Name] = r
			}
			return out, nil
		})},
	},
}
