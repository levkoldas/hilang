package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/laws"
	"hilang/internal/domains/online"
	"hilang/internal/domains/prov"
	"hilang/internal/domains/storage"
)

// semiringLaws are the class laws of std::provenance.ProvSemiring.
var semiringLaws = []laws.Law{
	{Name: "commutativity", Statement: "std::provenance::plusOf(I,$1,$2) = std::provenance::plusFlipped(I,$1,$2)"},
	{Name: "distributivity", Statement: "std::provenance::timesOver(I,$1,$2,$3) = std::provenance::timesSpread(I,$1,$2,$3)"},
	{Name: "plus unit", Statement: "std::provenance::plusNone(I,$1) = $1"},
	{Name: "times unit", Statement: "std::provenance::timesSingle(I,$1) = $1"},
}

func onlinePass(fn func(online.Problem) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := online.Extract(v)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ps))
		for _, pr := range ps {
			if _, err := pr.CheckLookahead(); err != nil {
				return domainOutcome{}, true, err
			}
			r, err := fn(pr)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": pr.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func onlineReport(fn func(online.Problem) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := onlinePass(func(p online.Problem) (any, error) { return fn(p) })(v)
		if err != nil || !ok {
			return out, ok, err
		}
		fields := map[string]any{}
		for _, r := range out.artifact.([]any) {
			m := r.(map[string]any)
			fields[m["decl"].(string)] = m["result"]
		}
		out.fields = fields
		return out, true, nil
	}
}

func storagePrograms(v *domains.View) ([]storage.Program, error) {
	gs, err := storage.Extract(v)
	if err != nil {
		return nil, err
	}
	for _, g := range gs {
		if err := g.Code.CheckParams(); err != nil {
			return nil, domains.Diagnostic(storage.DiagCode, g.CodeSpan, "%s: %v", g.Decl, err)
		}
		if len(g.Data) != g.Code.K {
			return nil, domains.Diagnostic(storage.DiagCode, g.CodeSpan, "%s: %d data bytes for k = %d", g.Decl, len(g.Data), g.Code.K)
		}
	}
	return gs, nil
}

func storagePass(fn func(storage.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := storagePrograms(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func provPass(fn func(prov.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := prov.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		for _, g := range gs {
			if err := g.CheckForgery(); err != nil {
				return domainOutcome{}, true, err
			}
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func provReport(fn func(prov.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := provPass(fn)(v)
		if err != nil || !ok {
			return out, ok, err
		}
		fields := map[string]any{}
		for _, r := range out.artifact.([]any) {
			m := r.(map[string]any)
			fields[m["decl"].(string)] = m["result"]
		}
		out.fields = fields
		return out, true, nil
	}
}

// The online-algorithm, erasure-coded storage and provenance passes
// (§33.4) read the std::online, std::storage and std::provenance
// operations of the program and its ProvSemiring instances.
var onlineDomain = domainTable{
	location: "internal/domains/online",
	subject:  "std::online, std::storage or std::provenance operation",
	passes: map[string]domainPass{
		"competitive-type-check": {class: Check, run: onlinePass(func(p online.Problem) (any, error) {
			alg, opt, err := p.CheckCompetitive()
			return map[string]any{"alg_faults": uint64(alg), "opt_faults": uint64(opt)}, err
		})},
		"lookahead-grade": {class: Check, run: onlinePass(func(p online.Problem) (any, error) {
			mode, err := p.CheckLookahead()
			return map[string]any{"mode": mode}, err
		})},
		"env-assumption-check": {class: Check, run: onlinePass(func(p online.Problem) (any, error) {
			return map[string]any{"window": uint64(p.Win), "working_set": uint64(p.WS)}, p.CheckWorkload()
		})},
		"potential-dual-synth": {class: Report, run: onlineReport(func(p online.Problem) (map[string]any, error) {
			ph, err := p.Phases()
			starts := make([]any, len(ph))
			for i, x := range ph {
				starts[i] = uint64(x)
			}
			return map[string]any{"phase_starts": starts}, err
		})},
		"prob-competitive-check": {class: Check, run: onlinePass(func(p online.Problem) (any, error) {
			bound, optLB, err := p.ExpectedMarkingBound()
			return map[string]any{"expected_bound_milli": milli(bound), "opt_lower_milli": milli(optLB)}, err
		})},
		"lower-bound-check": {class: Check, run: onlinePass(func(p online.Problem) (any, error) {
			r, err := p.LowerBound()
			return map[string]any{"ratio_milli": milli(r)}, err
		})},
		"code-param-check": {class: Check, run: storagePass(func(g storage.Program) (any, error) {
			return map[string]any{"n": uint64(g.Code.N), "k": uint64(g.Code.K), "tolerance": uint64(g.Code.Tolerance())}, nil
		})},
		"stripe-typestate-check": {class: Check, run: storagePass(func(g storage.Program) (any, error) {
			return map[string]any{"stripes": uint64(len(g.Stripes))}, g.CheckStripes()
		})},
		"repair-plan-verify": {class: Check, run: storagePass(func(g storage.Program) (any, error) {
			plans, err := g.CheckPlans()
			if err != nil {
				return nil, err
			}
			minimal, err := g.Repair()
			out := map[string]any{}
			for shard, n := range plans {
				out[fmt.Sprint(shard)] = map[string]any{"helpers": uint64(n), "minimal": uint64(minimal[shard])}
			}
			return out, err
		})},
		"durability-effect-check": {class: Check, run: storagePass(func(g storage.Program) (any, error) {
			n, err := g.CheckDurability()
			return map[string]any{"rack_failures_checked": uint64(n)}, err
		})},
		"fault-inject-verify": {class: Check, run: storagePass(func(g storage.Program) (any, error) {
			n, err := g.InjectFaults()
			return map[string]any{"patterns": uint64(n)}, err
		})},
		"code-select": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			gs, err := storagePrograms(v)
			if err != nil || len(gs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			md, record := storage.Lower(v, gs)
			if len(record) == 0 {
				return domainOutcome{}, false, nil
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"provenance-type-check": {class: Check, run: provPass(func(g prov.Program) (any, error) {
			arity, err := g.TypeCheck()
			out := map[string]any{}
			for k, n := range arity {
				out[k] = uint64(n)
			}
			return out, err
		})},
		"forgery-prevent": {class: Check, run: provPass(func(g prov.Program) (any, error) {
			return map[string]any{"tokens": uint64(len(g.Tokens))}, nil
		})},
		"semiring-law-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			insts, err := laws.Check(v, "std::provenance::ProvSemiring", semiringLaws, prov.DiagCode)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record := map[string]any{}
			for _, i := range insts {
				record[i.Decl.Name] = i.Proved
			}
			gs, err := prov.Extract(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			for _, g := range gs {
				n, err := g.CheckLaws()
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[g.Decl] = map[string]any{"triples": uint64(n)}
			}
			return domainOutcome{artifact: record}, len(record) > 0, nil
		}},
		"query-rewrite-verify": {class: Check, run: provPass(func(g prov.Program) (any, error) {
			n, err := g.CheckErasure()
			return map[string]any{"valuations": uint64(n)}, err
		})},
		"trace-provenance-lower": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			gs, err := prov.Extract(v)
			if err != nil || len(gs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			md, record, err := prov.Lower(v, gs)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"lineage-query-plan": {class: Report, run: provReport(func(g prov.Program) (any, error) { return g.LineageIndex() })},
		"provenance-store-opt": {class: Report, run: provReport(func(g prov.Program) (any, error) {
			rows, polys, err := g.Compress()
			return map[string]any{"rows": uint64(rows), "distinct": uint64(polys)}, err
		})},
	},
}
