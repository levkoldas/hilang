package compiler

import (
	"hilang/internal/core"
	"hilang/internal/syntax"
)

// collectSemanticMetadata extracts the semantic facts that must survive to the
// artifact manifest: effect rows, the protocols with each role's session
// type, the session endpoints and capabilities the declarations' signatures
// take, and the active contracts.
func collectSemanticMetadata(md core.ModuleData) map[string]any {
	effectRows := map[string]any{}
	protocols := []any{}
	sessions := []any{}
	capabilities := []any{}
	contracts := []string{}
	declarers := map[string][]string{} // role -> the protocols declaring it
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "protocol" {
			roles := make([]any, len(d.Fields))
			for j, f := range d.Fields {
				roles[j] = map[string]any{"role": f.Name, "session": f.Type.String()}
				declarers[f.Name] = append(declarers[f.Name], d.Name)
			}
			protocols = append(protocols, map[string]any{"name": d.Name, "roles": roles})
		}
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body != nil {
			effectRows[d.Name] = map[string]any{
				"labels": d.Effect.Labels,
				"tail":   d.Effect.Tail,
				"closed": d.Effect.Closed,
				"grade":  d.Grade.String(),
			}
		}
		// The authority a signature takes: the capability types and
		// endpoint types `sess r` its parameters, result and operations
		// mention.
		authority := func(position, name string, ty *core.Term) {
			visitTypes(ty, func(t *core.Term) {
				switch {
				case t.Kind == core.KCap:
					capabilities = append(capabilities, map[string]any{
						"decl": d.Name, "position": position, "name": name, "type": t.String(),
						"resource": t.Name, "rights": syntax.Rights(t.Value).String(), "role": t.Text,
					})
				case t.Kind == core.KSess && t.Text == "":
					sessions = append(sessions, map[string]any{
						"decl": d.Name, "position": position, "name": name,
						"role": t.Name, "protocols": declarers[t.Name],
					})
				}
			})
		}
		for _, b := range d.Params {
			authority("param", b.Name, b.Type)
		}
		authority("result", "", d.Result)
		for _, op := range d.Ops {
			authority("op", op.Name, op.Type)
		}
		for _, c := range d.Contracts {
			contracts = append(contracts, c.Kind)
		}
	}
	return map[string]any{
		"effect_rows":  effectRows,
		"protocols":    protocols,
		"sessions":     sessions,
		"capabilities": capabilities,
		"contracts":    contracts,
	}
}

// visitTypes calls f on every node of the type t: its arguments, its
// binders' types and its annotated type.
func visitTypes(t *core.Term, f func(*core.Term)) {
	if t == nil {
		return
	}
	f(t)
	for _, a := range t.Args {
		visitTypes(a, f)
	}
	for _, b := range t.Binds {
		visitTypes(b.Type, f)
	}
	visitTypes(t.Type, f)
}
