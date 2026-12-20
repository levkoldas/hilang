package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/txn"
)

// txnEffects are the effects of the transaction passes.
var txnEffects = []string{"Txn"}

var txnDomain = domainTable{
	location: "internal/domains/txn",
	effects:  txnEffects,
	passes: map[string]domainPass{
		"transaction-effect-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			local, shared, err := h.Footprints()
			return map[string]any{"local": local, "shared": shared}, err
		})},
		"isolation-level-verify": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"level": h.Level}, h.CheckLevel()
		})},
		"serializability-proof": {class: Check, run: txnRun(serializableOnly(func(h txn.History) (any, error) {
			order, err := h.SerialOrder()
			return map[string]any{"serial_order": order}, err
		}))},
		"separation-iso-verify": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"separated": true}, h.CheckSeparation()
		})},
		"tla-iso-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			e, err := h.ClientCentric()
			return map[string]any{"level": e.Level, "execution": e.Order, "read_states": e.Reads, "explored": e.Explored}, err
		})},
		"blackbox-serial-check": {class: Check, run: txnRun(serializableOnly(func(h txn.History) (any, error) {
			e, pg, err := h.BlackboxSerial()
			edges := make([]any, len(pg.Edges))
			for i, e := range pg.Edges {
				edges[i] = []int64{e[0], e[1]}
			}
			return map[string]any{"witness": e.Order, "edges": edges, "constraints": pg.Constraints, "forced": pg.Forced, "explored": e.Explored}, err
		}))},
		"conflict-policy-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"policies": len(h.Policies)}, h.CheckPolicies()
		})},
		"weak-iso-transform": {class: Transform, run: weakIsoTransform},
		"iso-hierarchy-reduce": {class: Report, run: reported(txnRun(func(h txn.History) (any, error) {
			levels, err := h.Hierarchy()
			out := make([]any, len(levels))
			for i, l := range levels {
				out[i] = map[string]any{"level": l.Level, "holds": l.Holds, "witness": l.Witness}
			}
			return map[string]any{"levels": out}, err
		}))},
	},
}

func txnRun(fn func(txn.History) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		hs, err := txn.Extract(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return perDecl(hs, func(h txn.History) string { return h.Decl }, fn)
	}
}

// serializableOnly applies a serializability obligation to the histories
// that declare the serializable level; a weaker level does not promise it
// (weak-iso-transform makes such programs serializable instead).
func serializableOnly(fn func(txn.History) (any, error)) func(txn.History) (any, error) {
	return func(h txn.History) (any, error) {
		if h.Level != "serializable" {
			return map[string]any{"level": h.Level, "obligation": false}, nil
		}
		return fn(h)
	}
}

// weakIsoTransform promotes the pivot reads of every snapshot-isolation
// history to identity writes and verifies the transformed module's
// histories against the originals.
func weakIsoTransform(v *domains.View) (domainOutcome, bool, error) {
	hs, err := txn.Extract(v)
	if err != nil || len(hs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	var ps []txn.Promotion
	for _, h := range hs {
		ps = append(ps, h.Promotions()...)
	}
	out, err := txn.Promote(v, ps)
	if err != nil {
		return domainOutcome{}, true, err
	}
	after, err := txn.Extract(domains.Load(out).Select(txnEffects...))
	if err != nil {
		return domainOutcome{}, true, err
	}
	if len(after) != len(hs) {
		return domainOutcome{}, true, domains.Diagnostic(txn.DiagCode, hs[0].Span, "%s: the transform changed the number of histories", hs[0].Decl)
	}
	record := make([]any, len(hs))
	for i, h := range hs {
		var mine []txn.Promotion
		var promoted []any
		for _, p := range ps {
			if p.Decl == h.Decl {
				mine = append(mine, p)
				promoted = append(promoted, map[string]any{"tx": p.Tx, "key": p.Key})
			}
		}
		if err := txn.VerifyPromotion(h, after[i], mine); err != nil {
			return domainOutcome{}, true, err
		}
		record[i] = map[string]any{"decl": h.Decl, "result": map[string]any{"level": h.Level, "promoted": promoted}}
	}
	return domainOutcome{artifact: record, module: out}, true, nil
}
