package compiler

import (
	"fmt"

	"hilang/internal/cert"
	"hilang/internal/hash"
	"hilang/pkg/manifest"
)

type strategyBundle struct {
	name        string
	proposal    manifest.StrategyProposal
	certificate cert.Certificate
}

// buildStrategy synthesizes a deterministic strategy proposal and admits it
// only through a kernel check. The proposal is always derived from content
// hashes, so enabling this option cannot make a build non-reproducible.
func buildStrategy(c config, source, chain hash.Hash) (strategyBundle, error) {
	var b strategyBundle
	p := manifest.StrategyProposal{
		Version: 1,
		Source:  source,
		Basis:   chain,
		Target:  c.target,
		Config:  hash.From(c.digestData()),
	}
	switch chain[0] & 1 {
	case 0:
		p.Name = "llvm-compatible"
		p.Rules = []string{"grade-cost-extraction", "law-egraph"}
	default:
		p.Name = "cranelift-style"
		p.Rules = []string{"cfg-egraph", "branch-shape"}
	}
	p.Hash = hash.From(p)

	cv := manifest.StrategyCertificate(p)
	if err := manifest.CheckStrategy(cv, chain, c.target); err != nil {
		return b, fmt.Errorf("strategy certificate: %w", err)
	}
	return strategyBundle{name: p.Name, proposal: p, certificate: cv}, nil
}
