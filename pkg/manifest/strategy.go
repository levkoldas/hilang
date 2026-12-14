package manifest

import (
	"errors"
	"fmt"

	"hilang/internal/cbor"
	"hilang/internal/cert"
	"hilang/internal/hash"
)

// StrategyProposal is the untrusted output of strategy synthesis. Nothing
// in it is admitted to the law set: only the scheduling choice is used,
// after CheckStrategy proves that the proposal is well formed and bound to
// the compilation's certificate chain.
type StrategyProposal struct {
	Version uint64
	Source  hash.Hash
	Basis   hash.Hash
	Target  string
	Config  hash.Hash
	Name    string
	Rules   []string
	Hash    hash.Hash
}

const (
	strategySolver  = "kernel"
	strategyChecker = "hilang-llm-strategy-kernel"
)

var strategyEnv = hash.From([]byte("hilang-v1"))

// StrategyCertificate is the certificate carrying proposal p.
func StrategyCertificate(p StrategyProposal) cert.Certificate {
	return cert.Certificate{
		Version:   1,
		Source:    p.Source,
		Goal:      strategyGoal(p.Hash, p.Basis, p.Target),
		Solver:    strategySolver,
		Proof:     cbor.EncodeMaps(p),
		Checker:   strategyChecker,
		EnvDigest: strategyEnv,
	}
}

func strategyGoal(proposal, basis hash.Hash, target string) hash.Hash {
	return hash.From(map[string]any{"strategy": proposal, "basis": basis, "target": target})
}

// CheckStrategy is the strategy kernel check: it decodes the proposal from
// cv's proof and accepts it only when it is well formed, names a known
// strategy, is bound to chain (the registry passes' certificate chain) and
// target, and cv proves exactly that goal.
func CheckStrategy(cv cert.Certificate, chain hash.Hash, target string) error {
	p, err := decodeStrategy(cv.Proof)
	if err != nil {
		return err
	}
	if p.Version != 1 {
		return errors.New("strategy proposal: unsupported version")
	}
	if p.Basis != chain {
		return errors.New("strategy proposal: certificate chain mismatch")
	}
	if p.Target != target {
		return errors.New("strategy proposal: target mismatch")
	}
	if p.Name != "llvm-compatible" && p.Name != "cranelift-style" {
		return fmt.Errorf("strategy proposal: unknown strategy %q", p.Name)
	}
	if len(p.Rules) == 0 {
		return errors.New("strategy proposal: empty strategy")
	}
	withoutHash := p
	withoutHash.Hash = hash.Hash{}
	if p.Hash != hash.From(withoutHash) {
		return errors.New("strategy proposal: kernel hash mismatch")
	}
	if cv.Source != p.Source || cv.Solver != strategySolver || cv.Checker != strategyChecker || cv.EnvDigest != strategyEnv {
		return errors.New("strategy certificate: header does not match its proposal")
	}
	return cv.Verify(strategyGoal(p.Hash, p.Basis, p.Target))
}

func decodeStrategy(proof []byte) (StrategyProposal, error) {
	var p StrategyProposal
	v, err := cbor.Decode(proof)
	if err != nil {
		return p, fmt.Errorf("strategy proposal: %w", err)
	}
	r := reader{path: "strategy proposal"}
	m := r.object(v)
	p.Version = r.uint(m, "Version")
	p.Source = r.hash(m, "Source")
	p.Basis = r.hash(m, "Basis")
	p.Target = r.text(m, "Target")
	p.Config = r.hash(m, "Config")
	p.Name = r.text(m, "Name")
	p.Rules = r.texts(m, "Rules")
	p.Hash = r.hash(m, "Hash")
	return p, r.done(m, 8)
}
