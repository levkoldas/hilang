package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/dist"
	"hilang/internal/domains/ledger"
)

var ledgerDomain = domainTable{
	location: "internal/domains/ledger",
	effects:  []string{"Ledger", "Session", "Replicated", "std::stm::Stm", "Stm"},
	passes: map[string]domainPass{
		"ledger-check":                 {class: Check, run: ledgerCheck},
		"asset-linear-check":           {class: Check, run: assetLinearCheck},
		"mpst-check":                   {class: Check, run: mpstCheck},
		"deterministic-parallel-check": {class: Check, run: deterministicCheck},
		"consensus-check":              {class: Check, run: consensusCheck},
		"stm-lower":                    {class: Transform, run: stmLower},
	},
}

func ledgerCheck(v *domains.View) (domainOutcome, bool, error) {
	ps, err := ledger.Extract(v)
	if err != nil || len(ps) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(ps))
	for _, p := range ps {
		bal, supply, err := p.CheckLedger()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": p.Decl, "result": map[string]any{"balances": bal, "supply": supply}})
	}
	return domainOutcome{artifact: record}, true, nil
}

// assetLinearCheck runs on every module using std::ledger's Asset.
func assetLinearCheck(v *domains.View) (domainOutcome, bool, error) {
	n, err := ledger.CheckAssets(v.Data)
	if err != nil {
		return domainOutcome{}, true, err
	}
	return domainOutcome{artifact: map[string]any{"asset_binders": n}}, n > 0, nil
}

func mpstCheck(v *domains.View) (domainOutcome, bool, error) {
	ss, err := ledger.ExtractSessions(v)
	if err != nil || len(ss) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(ss))
	for _, s := range ss {
		local, err := s.Project()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": s.Decl, "result": local})
	}
	return domainOutcome{artifact: record}, true, nil
}

func deterministicCheck(v *domains.View) (domainOutcome, bool, error) {
	ps := ledger.ExtractParallel(v)
	if len(ps) == 0 {
		return domainOutcome{}, false, nil
	}
	record := make([]any, 0, len(ps))
	for _, p := range ps {
		pairs, err := p.CheckDeterministic()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": p.Decl, "result": map[string]any{"tasks": len(p.Tasks), "pairs": pairs}})
	}
	return domainOutcome{artifact: record}, true, nil
}

// consensusCheck checks consensus<Protocol> clusters with the §50.2
// model: the fault arithmetic, agreement in every reachable state and
// progress.
func consensusCheck(v *domains.View) (domainOutcome, bool, error) {
	ms, err := distModels(v, true)
	if err != nil || len(ms) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(ms))
	for _, m := range ms {
		if err := m.CheckFaultModel(); err != nil {
			return domainOutcome{}, true, err
		}
		n, err := m.Explore(dist.DefaultBounds)
		if err != nil {
			return domainOutcome{}, true, err
		}
		if err := m.CheckLiveness(dist.DefaultBounds); err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": m.Decl, "result": map[string]any{"safety_states": n, "liveness": true}})
	}
	return domainOutcome{artifact: record}, true, nil
}

// stmLower makes the module's std::stm transactions atomic.
func stmLower(v *domains.View) (domainOutcome, bool, error) {
	txs := ledger.ExtractTransactions(v)
	if len(txs) == 0 {
		return domainOutcome{}, false, nil
	}
	ledger.AssignLocks(txs)
	out, err := ledger.LowerSTM(v, txs)
	if err != nil {
		return domainOutcome{}, true, err
	}
	record := make([]any, len(txs))
	for i, tx := range txs {
		record[i] = map[string]any{"decl": tx.Decl, "result": map[string]any{"strategy": tx.Strategy(), "reads": len(tx.Reads), "writes": len(tx.Writes)}}
	}
	return domainOutcome{artifact: record, module: out}, true, nil
}
