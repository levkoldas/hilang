package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/temporal"
)

// The bitemporal passes (§30.4) read the program's constant
// std::bitemporal histories and its asOf/validAt/bitemporalAt queries.
var temporalDomain = domainTable{
	location: "internal/domains/temporal",
	subject:  "std::bitemporal history or query",
	passes: map[string]domainPass{
		"temporal-key-check": {class: Check, run: eachHistoryOf(func(v *domains.View, h temporal.History) (any, error) {
			return map[string]any{"facts": uint64(len(h.Facts))}, h.CheckKeys()
		})},
		"bitemporal-nonoverlap": {class: Check, run: eachHistoryOf(func(v *domains.View, h temporal.History) (any, error) {
			n, err := h.CheckNonOverlap()
			return map[string]any{"pairs": uint64(n)}, err
		})},
		"snapshot-equiv": {class: Check, run: eachHistoryOf(func(v *domains.View, h temporal.History) (any, error) {
			if err := h.CheckKeys(); err != nil {
				return nil, err
			}
			n, err := h.CheckErasure(v)
			return map[string]any{"probes": uint64(n)}, err
		})},
		"temporal-query-type": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			qs, err := temporal.Queries(v)
			if err != nil || len(qs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := make([]any, 0, len(qs))
			for _, q := range qs {
				record = append(record, map[string]any{"decl": q.Decl, "query": q.Kind, "type": q.Result})
			}
			return domainOutcome{artifact: record}, true, nil
		}},
	},
}

func eachHistoryOf(fn func(*domains.View, temporal.History) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		hs, err := temporal.Extract(v)
		if err != nil || len(hs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(hs))
		for _, h := range hs {
			r, err := fn(v, h)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": h.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}
