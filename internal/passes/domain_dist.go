package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/dist"
	"hilang/internal/hash"
)

var distDomain = domainTable{
	location: "internal/domains/dist",
	effects:  []string{"Distributed", "Replicated"},
	passes: map[string]domainPass{
		"fault-model-typecheck": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			return map[string]any{"replicas": m.Replicas, "quorum": m.Quorum, "faults": m.Faults, "fault_model": m.FaultKind}, m.CheckFaultModel()
		})},
		"state-machine-safety": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			n, err := m.Explore(dist.DefaultBounds)
			return map[string]any{"states": n}, err
		})},
		"linearizability-proof": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			return map[string]any{"operations": len(m.History)}, m.Linearizable()
		})},
		"refinement-map-check": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			return map[string]any{"commits": len(m.Commits)}, m.CheckRefinement()
		})},
		"boundary-assumption-check": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			return map[string]any{"assumptions": len(m.Assumes)}, m.CheckBoundary()
		})},
		"invariant-synth": {class: Report, run: distReport(func(m dist.Model) (any, error) {
			inv, err := m.SynthesizeInvariants(dist.DefaultBounds)
			return map[string]any{"invariants": inv}, err
		})},
		"vst-transfer": {class: Report, run: distReport(func(m dist.Model) (any, error) {
			b := dist.DefaultBounds
			b.Crashes, b.Omissions = m.Faults, 2
			n, err := m.Explore(b)
			return map[string]any{"states_under_faults": n}, err
		})},
		"liveness-proof": {class: Report, run: distReport(func(m dist.Model) (any, error) {
			return map[string]any{"progress": true}, m.CheckLiveness(dist.DefaultBounds)
		})},
		"distributed-extract": {class: Artifact, run: distRun(true, func(m dist.Model) (any, error) {
			code, err := distCode(m)
			return map[string]any{"code": code, "digest": hash.Bytes([]byte(code))}, err
		})},
	},
	emitters: map[string]domainEmitter{"paxos": emitPaxos},
}

// distModels reads the module's consensus models; configured requires a
// cluster configuration.
func distModels(v *domains.View, configured bool) ([]dist.Model, error) {
	ms, err := dist.Extract(v)
	if err != nil {
		return nil, err
	}
	if !configured {
		return ms, nil
	}
	var out []dist.Model
	for _, m := range ms {
		if m.Replicas > 0 {
			out = append(out, m)
		}
	}
	return out, nil
}

func distRun(configured bool, fn func(dist.Model) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ms, err := distModels(v, configured)
		if err != nil || len(ms) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ms))
		for _, m := range ms {
			r, err := fn(m)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": m.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// distReport runs fn on every configured, well-typed cluster and records
// the results in the manifest.
func distReport(fn func(dist.Model) (any, error)) domainRun {
	run := distRun(true, func(m dist.Model) (any, error) {
		if err := m.CheckFaultModel(); err != nil {
			return nil, err
		}
		return fn(m)
	})
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := run(v)
		if ok && err == nil {
			out.fields = map[string]any{"models": out.artifact}
		}
		return out, ok, err
	}
}

// distCode extracts a safe protocol's code and validates it.
func distCode(m dist.Model) (string, error) {
	if err := m.CheckFaultModel(); err != nil {
		return "", err
	}
	if _, err := m.Explore(dist.DefaultBounds); err != nil {
		return "", err
	}
	code := m.Code()
	return code, dist.ValidateCode(code)
}

func emitPaxos(v *domains.View) ([]byte, error) {
	ms, err := distModels(v, true)
	if err != nil {
		return nil, err
	}
	if err := single("paxos", "configured cluster", len(ms)); err != nil {
		return nil, err
	}
	code, err := distCode(ms[0])
	if err != nil {
		return nil, fmt.Errorf("--emit paxos: %w", err)
	}
	return []byte(code), nil
}
