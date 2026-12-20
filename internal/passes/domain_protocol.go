package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/protocol"
)

// The protocol passes read the std::protocol models a program declares
// with `CryptoProtocol.verify` and the role implementations it contains
// (§44.3).
var protocolDomain = domainTable{
	location: "internal/domains/protocol",
	effects:  []string{"CryptoProtocol"},
	passes: map[string]domainPass{
		"protocol-model-typecheck": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			return map[string]any{"roles": pr.Roles, "actions": uint64(len(pr.Actions))}, pr.Typecheck()
		})},
		"dy-adversary-check": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			a, err := pr.CheckSecrecyAndAuthentication()
			return map[string]any{"secrets": uint64(len(pr.Secrets)), "sessions": a.Sessions, "states": a.Runs}, err
		})},
		"ifc-secret-proof": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			names, a, err := pr.CheckNoLeak()
			return map[string]any{"protected": names, "states": a.Runs}, err
		})},
		"equiv-by-typing": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			n, err := pr.CheckBranchEquivalence()
			return map[string]any{"branches": uint64(n)}, err
		})},
		"computational-soundness": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			return map[string]any{"ind_cca_conditions": true}, pr.CheckComputationalSoundness()
		})},
		"protocol-impl-verify": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			n, err := pr.CheckImplementation()
			return map[string]any{"implementations": uint64(n)}, err
		})},
		"fs-pcs-verify": {class: Check, run: eachProtocol(func(pr protocol.Protocol) (any, error) {
			a, err := pr.CheckForwardSecrecy()
			return map[string]any{"sessions": a.Sessions, "states": a.Runs}, err
		})},
		"tamarin-proverif-bridge": {class: Artifact, run: proverifModels},
	},
	emitters: map[string]domainEmitter{"proverif": emitProVerif},
}

func eachProtocol(fn func(protocol.Protocol) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := protocol.Extract(v)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ps))
		for _, pr := range ps {
			r, err := fn(pr)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": pr.Name, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// proverifModels renders every protocol for ProVerif, each checked by
// protocol.CheckProVerif and, when ProVerif is installed, by ProVerif.
func proverifModels(v *domains.View) (domainOutcome, bool, error) {
	ps, err := protocol.Extract(v)
	if err != nil || len(ps) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(ps))
	for _, pr := range ps {
		pv, ext, err := proverifModel(pr)
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": pr.Name, "result": map[string]any{"proverif": pv, "external": ext.Record()}})
	}
	return domainOutcome{artifact: record}, true, nil
}

func proverifModel(pr protocol.Protocol) (string, domains.External, error) {
	pv, err := pr.ProVerif()
	if err != nil {
		return "", domains.External{}, err
	}
	if err := protocol.CheckProVerif(pv); err != nil {
		return "", domains.External{}, err
	}
	ext, err := protocol.RunProVerif(pr.Decl, pv)
	return pv, ext, err
}

// emitProVerif writes the module's single protocol as a ProVerif model.
func emitProVerif(v *domains.View) ([]byte, error) {
	ps, err := protocol.Extract(v)
	if err != nil {
		return nil, err
	}
	if err := single("proverif", "protocol", len(ps)); err != nil {
		return nil, err
	}
	pv, _, err := proverifModel(ps[0])
	if err != nil {
		return nil, fmt.Errorf("--emit proverif: %w", err)
	}
	return []byte(pv), nil
}
