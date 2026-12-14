package compiler

import "hilang/internal/core"

// collectSemanticMetadata extracts the semantic facts that must survive to the
// artifact manifest: effect rows, protocols, capabilities, and active contracts.
func collectSemanticMetadata(md core.ModuleData) map[string]any {
	effectRows := map[string]any{}
	protocols := []string{}
	capabilities := []string{}
	contracts := []string{}
	for _, d := range md.Decls {
		if d.Body != nil {
			effectRows[d.Name] = map[string]any{
				"labels": d.Effect.Labels,
				"tail":   d.Effect.Tail,
				"closed": d.Effect.Closed,
				"grade":  d.Grade.String(),
			}
		}
		if d.Kind == "protocol" || d.Kind == "session" {
			protocols = append(protocols, d.Name)
		}
		if d.Kind == "capability" || d.Kind == "cap" {
			capabilities = append(capabilities, d.Name)
		}
		for _, c := range d.Contracts {
			contracts = append(contracts, c.Kind)
		}
	}
	return map[string]any{
		"effect_rows":  effectRows,
		"protocols":    protocols,
		"capabilities": capabilities,
		"contracts":    contracts,
	}
}
