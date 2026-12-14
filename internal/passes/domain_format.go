package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/clp"
	"hilang/internal/domains/format"
	"hilang/internal/domains/trs"
)

// The format, constraint and rewriting passes (§22.6) read the program's
// std::grammar formats and examples, its std::solve problems and the
// rewrite system of its @[rewrite] functions and @[law] equations.
var formatDomain = domainTable{
	location: "internal/domains/format",
	subject:  "std::grammar format, std::solve problem or @[rewrite] function",
	passes: map[string]domainPass{
		"parser-gen": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			fs, _, err := format.Extract(v)
			if err != nil || len(fs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			md, added, err := format.Generate(v, fs)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record := map[string]any{}
			for f, names := range added {
				record[f] = names
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"parser-inverse-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			fs, es, err := format.Extract(v)
			if err != nil || len(fs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			byDecl := map[string]format.Format{}
			for _, f := range fs {
				if err := f.Check(); err != nil {
					return domainOutcome{}, true, err
				}
				byDecl[f.Decl] = f
			}
			checked := map[string]any{}
			for _, e := range es {
				f, ok := byDecl[e.Format]
				if !ok {
					return domainOutcome{}, true, domains.Diagnostic(format.DiagCode, e.Span, "%s: the example's layout is not a constant format of the module", e.Decl)
				}
				if err := format.CheckInverse(v, e, f); err != nil {
					return domainOutcome{}, true, err
				}
				checked[e.Decl] = f.Decl
			}
			return domainOutcome{artifact: map[string]any{"formats": uint64(len(fs)), "examples": checked}}, true, nil
		}},
		"format-zero-copy": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			fs, _, err := format.Extract(v)
			if err != nil || len(fs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			fields := map[string]any{}
			for _, f := range fs {
				fields[f.Decl] = f.ZeroCopy()
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"solve-lower": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := clp.Extract(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			md, record, err := clp.Lower(v, ps)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"search-grade": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := clp.Extract(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := make([]any, 0, len(ps))
			fields := map[string]any{}
			for _, p := range ps {
				r, err := p.Solve()
				if err != nil {
					return domainOutcome{}, true, err
				}
				g := map[string]any{"nodes": uint64(r.Nodes), "budget": uint64(p.Budget), "optimal": r.Optimal}
				record = append(record, map[string]any{"decl": p.Decl, "result": g})
				fields[p.Decl] = g
			}
			return domainOutcome{artifact: record, fields: fields}, true, nil
		}},
		"rewrite-termination-check": {class: Check, run: eachSystem(func(s trs.System) (any, error) {
			prec, err := s.Termination()
			return map[string]any{"rules": uint64(len(s.Rules)), "lpo_precedence": prec}, err
		})},
		"rewrite-confluence-check": {class: Check, run: eachSystem(func(s trs.System) (any, error) {
			n, err := s.Confluence()
			return map[string]any{"critical_pairs": uint64(n)}, err
		})},
	},
}

func eachSystem(fn func(trs.System) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ss, err := trs.Extract(v)
		if err != nil || len(ss) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ss))
		for _, s := range ss {
			r, err := fn(s)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": s.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}
