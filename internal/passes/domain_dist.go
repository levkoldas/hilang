package passes

import (
	"fmt"

	"hilang/internal/cbor"
	"hilang/internal/domains"
	"hilang/internal/domains/dist"
)

var distDomain = domainTable{
	location: "internal/domains/dist",
	effects:  []string{"Distributed", "Replicated"},
	passes: map[string]domainPass{
		"fault-model-typecheck": {class: Check, run: distRun(false, func(m dist.Model) (any, error) {
			if err := m.CheckFaultModel(); err != nil {
				return nil, err
			}
			return map[string]any{"replicas": m.Replicas, "quorum": m.Quorum, "faults": m.Faults, "fault_model": m.FaultKind,
				"protocol": m.Protocol != nil}, m.TypecheckProtocol()
		})},
		"state-machine-safety": {class: Check, run: protocolRun(func(m dist.Model) (any, error) {
			g, err := m.Explore(false)
			if err != nil {
				return nil, err
			}
			return map[string]any{"states": g.States(), "fault_model": m.FaultKind, "faults": m.Faults}, nil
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
		"invariant-synth": {class: Report, run: reported(protocolRun(func(m dist.Model) (any, error) {
			g, err := m.Explore(false)
			if err != nil {
				return nil, err
			}
			h, err := m.SynthesizeInvariants(g)
			dropped := make(map[string]any, len(h.Dropped))
			for k, v := range h.Dropped {
				dropped[k] = v
			}
			return map[string]any{"invariants": h.Invariants, "dropped": dropped, "states": g.States()}, err
		}))},
		"vst-transfer": {class: Check, run: protocolRun(func(m dist.Model) (any, error) {
			if m.Protocol.Env == "" {
				return nil, nil
			}
			ideal, err := m.Explore(false)
			if err != nil {
				return nil, err
			}
			real, err := m.Explore(true)
			if err != nil {
				return nil, err
			}
			return map[string]any{"ideal_states": ideal.States(), "realistic_states": real.States(), "network_faults": m.Protocol.EnvActions}, nil
		})},
		"liveness-proof": {class: Check, run: protocolRun(func(m dist.Model) (any, error) {
			g, err := m.Explore(false)
			if err != nil {
				return nil, err
			}
			decided, err := m.CheckLiveness(g)
			return map[string]any{"states": g.States(), "decided_states": decided}, err
		})},
		"distributed-extract": {class: Artifact, run: protocolRun(func(m dist.Model) (any, error) {
			x, err := distExtract(m)
			if err != nil {
				return nil, err
			}
			return map[string]any{"decls": x.Decls, "digests": x.Digests, "states": x.States, "fault_model": x.FaultKind,
				"faults": x.Faults, "system": x.System}, nil
		})},
	},
	emitters: map[string]domainEmitter{"protocol": emitProtocol},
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

// distRun runs fn on every model; a nil result means the model has
// nothing for the pass.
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
			if r != nil {
				record = append(record, map[string]any{"decl": m.Decl, "result": r})
			}
		}
		return domainOutcome{artifact: record}, len(record) > 0, nil
	}
}

// protocolRun runs fn on every configured model with a protocol whose
// configuration and fault model check.
func protocolRun(fn func(dist.Model) (any, error)) domainRun {
	return distRun(true, func(m dist.Model) (any, error) {
		if m.Protocol == nil {
			return nil, nil
		}
		if err := m.CheckFaultModel(); err != nil {
			return nil, err
		}
		return fn(m)
	})
}

// distExtract verifies a protocol's safety and liveness and extracts its
// replica code with the proof.
func distExtract(m dist.Model) (dist.Extraction, error) {
	g, err := m.Explore(false)
	if err != nil {
		return dist.Extraction{}, err
	}
	if _, err := m.CheckLiveness(g); err != nil {
		return dist.Extraction{}, err
	}
	return m.ExtractCode(g)
}

func emitProtocol(v *domains.View) ([]byte, error) {
	ms, err := distModels(v, true)
	if err != nil {
		return nil, err
	}
	var withProtocol []dist.Model
	for _, m := range ms {
		if m.Protocol != nil {
			withProtocol = append(withProtocol, m)
		}
	}
	if err := single("protocol", "configured protocol", len(withProtocol)); err != nil {
		return nil, err
	}
	m := withProtocol[0]
	if err := m.CheckFaultModel(); err != nil {
		return nil, fmt.Errorf("--emit protocol: %w", err)
	}
	x, err := distExtract(m)
	if err != nil {
		return nil, fmt.Errorf("--emit protocol: %w", err)
	}
	return cbor.EncodeMaps(map[string]any{"decl": m.Decl, "decls": x.Decls, "digests": x.Digests, "states": x.States,
		"fault_model": x.FaultKind, "faults": x.Faults, "system": x.System}), nil
}
