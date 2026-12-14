package passes

import (
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/poly"
)

var polyDomain = domainTable{
	location: "internal/domains/poly",
	subject:  "@[poly] loop nest",
	passes: map[string]domainPass{
		"poly-lift":     {class: Check, run: polyLift},
		"poly-schedule": {class: Check, run: polySchedule},
		"poly-extract":  {class: Transform, run: polyExtract},
	},
}

// polyNests lifts the module's `@[poly]` loop nests.
func polyNests(v *domains.View) ([]*poly.Nest, bool, error) {
	nests, err := poly.Extract(v)
	return nests, err != nil || len(nests) > 0, err
}

// polyLift lifts every `@[poly]` function to its affine nest and rejects
// one that is not, at the construct that is not affine; the record is
// each nest's loops, parameters, domain size at the sample parameters and
// dependence distances.
func polyLift(v *domains.View) (domainOutcome, bool, error) {
	nests, ok, err := polyNests(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	record := make([]any, 0, len(nests))
	for _, n := range nests {
		loops := make([]any, len(n.Loops))
		for i, l := range n.Loops {
			loops[i] = map[string]any{"var": l.Var, "lo": l.Lo.String(), "hi": l.Hi.String(), "function": l.Fn}
		}
		record = append(record, map[string]any{"decl": n.Decl, "result": map[string]any{
			"loops": loops, "params": n.Params, "sample": n.Sample,
			"domain_points": n.Size(n.Sample), "dependences": n.Dependences(),
		}})
	}
	return domainOutcome{artifact: record}, true, nil
}

// polySchedule decides the legality of every schedule of each nest for
// all parameter values and chooses the one to run: the requested one,
// rejected at the access whose dependence it reverses, or the most local
// legal one.
func polySchedule(v *domains.View) (domainOutcome, bool, error) {
	nests, ok, err := polyNests(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	record := make([]any, 0, len(nests))
	for _, n := range nests {
		chosen, err := n.Choose()
		if err != nil {
			return domainOutcome{}, true, err
		}
		legal := map[string]any{}
		for _, s := range []poly.Schedule{{Kind: poly.Identity}, {Kind: poly.Interchange}, {Kind: poly.Skew}, {Kind: poly.Tile, Size: 2}} {
			legal[s.String()] = n.Legal(s) == nil
		}
		record = append(record, map[string]any{"decl": n.Decl, "result": map[string]any{"schedule": chosen.String(), "legal": legal}})
	}
	return domainOutcome{artifact: record}, true, nil
}

// polyExtract rewrites each nest whose chosen schedule reorders it: the
// generated loop functions are added and the outermost loop function
// calls them (poly.Nest.Code), after the reordering is validated by
// execution; the kernel re-admits the module.
func polyExtract(v *domains.View) (domainOutcome, bool, error) {
	nests, ok, err := polyNests(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, 0, len(nests))
	for _, n := range nests {
		s, err := n.Choose()
		if err != nil {
			return domainOutcome{}, true, err
		}
		if err := n.Validate(s); err != nil {
			return domainOutcome{}, true, err
		}
		decls, body, err := n.Code(s, v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		var names []string
		if body != nil {
			i := slices.IndexFunc(out.Decls, func(d core.Decl) bool { return d.Name == n.Decl })
			out.Decls[i].Body = body
			for _, d := range decls {
				names = append(names, d.Name)
			}
			out.Decls = append(out.Decls, decls...)
		}
		record = append(record, map[string]any{"decl": n.Decl, "result": map[string]any{"schedule": s.String(), "functions": names}})
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}
