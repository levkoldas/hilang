package toolkit

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/fx"
	"hilang/internal/domains/ledger"
	"hilang/internal/domains/structured"
	"hilang/internal/domains/tla"
	"hilang/internal/domains/txn"
)

// The structured-concurrency, effect-handler, transaction and model
// tools read the typed domain view the compiler's passes read
// (internal/domains): task trees, handler declarations, transaction
// histories and TLA-style specifications are HILANG values and code.

func checkSync(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"taskTrees": 0, "scopes": 0, "recursiveWork": 0, "parallelSites": 0, "atomicTasks": 0}}
	eachView(in, &r, "E.SYNC.ELABORATE", func(src Source, v *domains.View) {
		ps, err := structured.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.SYNC.TREE", err))
			return
		}
		for _, p := range ps {
			r.Metrics["taskTrees"]++
			r.Metrics["scopes"] += len(p.Scopes)
			n, err := p.CheckCancel(v)
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, p.Decl, "E.SYNC.CANCEL", err))
				continue
			}
			r.Metrics["recursiveWork"] += n
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d scopes, priorities %v", src.Path, p.Decl, len(p.Scopes), p.Priorities()))
		}
		for _, p := range ledger.ExtractParallel(v) {
			r.Metrics["parallelSites"]++
			r.Metrics["atomicTasks"] += len(p.Tasks)
			if _, err := p.CheckDeterministic(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, p.Decl, "E.SYNC.RACE", err))
			}
		}
	})
	return r, domainExitCode(r)
}

func checkWasmFX(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"handlers": 0, "clauses": 0, "yielding": 0, "handleSites": 0}}
	eachView(in, &r, "E.WASMFX.ELABORATE", func(src Source, v *domains.View) {
		ps, err := fx.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.WASMFX.HANDLER", err))
			return
		}
		for _, p := range ps {
			r.Metrics["handlers"] += len(p.Handlers)
			r.Metrics["handleSites"] += len(p.Sites)
			r.Metrics["yielding"] += len(p.Yielding())
			for _, h := range p.Handlers {
				r.Metrics["clauses"] += len(h.Clauses)
			}
			if _, err := p.CheckMultiShot(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.WASMFX.MULTISHOT", err))
				continue
			}
			for _, rep := range p.SelectRepr() {
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s/%s: %s", src.Path, rep.Handler, rep.Op, rep.Repr))
			}
			if _, err := p.Wasm(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.WASMFX.LOWER", err))
			}
		}
	})
	return r, domainExitCode(r)
}

func checkTx(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"histories": 0, "transactions": 0, "isolated": 0, "stmTransactions": 0}}
	eachView(in, &r, "E.TX.ELABORATE", func(src Source, v *domains.View) {
		hs, err := txn.Extract(v.Select("Txn"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.TX.HISTORY", err))
			return
		}
		for _, h := range hs {
			r.Metrics["histories"]++
			r.Metrics["transactions"] += len(h.Txs)
			if err := h.CheckLevel(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, h.Decl, "E.TX.ISOLATION", err))
				continue
			}
			if err := h.CheckPolicies(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, h.Decl, "E.TX.POLICY", err))
				continue
			}
			r.Metrics["isolated"]++
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s", src.Path, h.Decl, h.Level))
		}
		r.Metrics["stmTransactions"] += len(ledger.ExtractTransactions(v))
	})
	return r, domainExitCode(r)
}

func checkModel(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"specs": 0, "states": 0}}
	eachView(in, &r, "E.MODEL.ELABORATE", func(src Source, v *domains.View) {
		specs, err := tla.Extract(v.Select("TLA"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.MODEL.SPEC", err))
			return
		}
		for _, s := range specs {
			r.Metrics["specs"]++
			n, err := s.Check()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.MODEL.INVARIANT", err))
				continue
			}
			r.Metrics["states"] += n
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d reachable states", src.Path, s.Decl, n))
		}
	})
	return r, domainExitCode(r)
}
