package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/txn"
)

var txnDomain = domainTable{
	location: "internal/domains/txn",
	effects:  []string{"Txn"},
	passes: map[string]domainPass{
		"transaction-effect-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			local, shared, err := h.Footprints()
			return map[string]any{"local": local, "shared": shared}, err
		})},
		"isolation-level-verify": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"level": h.Level}, h.CheckLevel()
		})},
		"serializability-proof": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			order, err := h.SerialOrder()
			return map[string]any{"serial_order": order}, err
		})},
		"separation-iso-verify": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"separated": true}, h.CheckSeparation()
		})},
		"tla-iso-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			order, err := h.CommitOrder()
			return map[string]any{"commit_order": order}, err
		})},
		"blackbox-serial-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			order, err := h.CommitOrder()
			return map[string]any{"witness": order}, err
		})},
		"conflict-policy-check": {class: Check, run: txnRun(func(h txn.History) (any, error) {
			return map[string]any{"policies": len(h.Policies)}, h.CheckPolicies()
		})},
		"weak-iso-transform": {class: Report, run: reported(txnRun(func(h txn.History) (any, error) {
			return map[string]any{"promoted_reads": h.MakeSerializable()}, nil
		}))},
		"iso-hierarchy-reduce": {class: Report, run: reported(txnRun(func(h txn.History) (any, error) {
			return map[string]any{"implied_levels": h.Hierarchy()}, nil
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
