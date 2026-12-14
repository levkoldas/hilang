package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/dataflow"
	"hilang/internal/domains/pim"
	"hilang/internal/domains/sparse"
)

// sec25Models runs fn on each model extract finds and records {decl, result};
// no model declines the pass.
func sec25Models[T any](extract func(*domains.View) ([]T, error), decl func(T) string, fn func(T) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		xs, err := extract(v)
		if err != nil || len(xs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(xs))
		fields := make(map[string]any, len(xs))
		for _, x := range xs {
			r, err := fn(x)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": decl(x), "result": r})
			fields[decl(x)] = r
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}
}

func pimRun(fn func(pim.Program) (any, error)) domainRun {
	return sec25Models(pim.Extract, func(g pim.Program) string { return g.Decl }, func(g pim.Program) (any, error) {
		if err := g.Check(); err != nil {
			return nil, err
		}
		return fn(g)
	})
}

func flowRun(fn func(dataflow.Graph) (any, error)) domainRun {
	return sec25Models(dataflow.Extract, func(g dataflow.Graph) string { return g.Decl }, fn)
}

func tensorRun(fn func(sparse.Tensor) (any, error)) domainRun {
	return sec25Models(sparse.Tensors, func(t sparse.Tensor) string { return t.Name }, func(t sparse.Tensor) (any, error) {
		if err := t.CheckFormat(); err != nil {
			return nil, err
		}
		return fn(t)
	})
}

// pimDomain is §25.5: processing in memory (std::pim), timely dataflow
// (std::dataflow) and sparse tensors (std::sparse). Splitting a program
// between host and memory processors has no target to run on, so
// pim-place reports the placement and pim-codegen writes the split
// program as an artifact; sparse-lower rewrites CORE.
var pimDomain = domainTable{
	location: "internal/domains/pim",
	subject:  "std::pim program, std::dataflow execution or std::sparse matrix for this pass",
	passes: map[string]domainPass{
		"pim-place": {class: Report, run: pimRun(func(g pim.Program) (any, error) {
			side, _, moved, cost, err := g.Place()
			return map[string]any{"sides": side, "moved_bytes": moved, "cost_us": cost}, err
		})},
		"pim-codegen": {class: Artifact, run: pimRun(func(g pim.Program) (any, error) {
			host, dev, err := pimSplit(g)
			return map[string]any{"host": host, "pim": dev}, err
		})},
		"pim-verify": {class: Check, run: pimRun(func(g pim.Program) (any, error) {
			_, stmts, moved, _, err := g.Place()
			if err != nil {
				return nil, err
			}
			return map[string]any{"statements": len(stmts)}, g.Verify(stmts, moved)
		})},
		"transfer-budget-check": {class: Check, run: pimRun(func(g pim.Program) (any, error) {
			_, _, moved, _, err := g.Place()
			return map[string]any{"moved_bytes": moved, "budget": g.Budget}, err
		})},
		"progress-verify": {class: Check, run: flowRun(func(g dataflow.Graph) (any, error) {
			n, err := g.CheckProgress()
			return map[string]any{"notifications": n}, err
		})},
		"incremental-grade": {class: Report, run: flowRun(func(g dataflow.Graph) (any, error) { return g.Grade() })},
		"dataflow-linear-check": {class: Check, run: flowRun(func(g dataflow.Graph) (any, error) {
			n, err := g.CheckLinear()
			return map[string]any{"updates": n}, err
		})},
		"metamorphic-check": {class: Check, run: checkRecord(sparse.Metamorphic)},
		"sparse-format-check": {class: Check, run: tensorRun(func(t sparse.Tensor) (any, error) {
			return map[string]any{"format": t.Format, "nnz": len(t.Entries), "rows": t.Rows, "cols": t.Cols}, nil
		})},
		"sparse-lower": {class: Transform, run: layoutTransform(sparse.Lower)},
		"sparse-composition": {class: Report, run: tensorRun(func(t sparse.Tensor) (any, error) {
			return map[string]any{"composed": "coo→csr→coo→csc→coo"}, t.CheckComposition()
		})},
		"density-grade": {class: Report, run: tensorRun(func(t sparse.Tensor) (any, error) { return t.Density(), nil })},
	},
	emitters: map[string]domainEmitter{"pim": emitPIM},
}

// pimSplit places the program and renders both sides, validated by
// replaying the split.
func pimSplit(g pim.Program) (string, string, error) {
	_, stmts, moved, _, err := g.Place()
	if err != nil {
		return "", "", err
	}
	if err := g.Verify(stmts, moved); err != nil {
		return "", "", err
	}
	host, dev := pim.Codegen(stmts)
	return host, dev, nil
}

// emitPIM writes the split program of the module's one PIM program.
func emitPIM(v *domains.View) ([]byte, error) {
	gs, err := pim.Extract(v)
	if err != nil {
		return nil, err
	}
	if err := single("pim", "std::pim program", len(gs)); err != nil {
		return nil, err
	}
	if err := gs[0].Check(); err != nil {
		return nil, err
	}
	host, dev, err := pimSplit(gs[0])
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, "# host\n%s\n# pim\n%s", host, dev), nil
}
