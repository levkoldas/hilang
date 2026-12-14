package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/agentloop"
)

// The agent-loop passes (§13.7) read the module's std::synth problems,
// specifications and plans and its @[learned] theorems.
var agentloopDomain = domainTable{
	location: "internal/domains/agentloop",
	subject:  "std::synth problem, Spec or Plan, or @[learned] theorem for this pass",
	passes: map[string]domainPass{
		"hirepair": {class: Report, run: loopPass(func(g *agentloop.Program) (map[string]any, error) {
			return g.Repairs()
		})},
		"cegis-loop":       {class: Report, run: loopPass(func(g *agentloop.Program) (map[string]any, error) { return g.CEGIS() })},
		"joint-proof-plan": {class: Check, run: loopPass(func(g *agentloop.Program) (map[string]any, error) { return g.JointCheck() })},
		"rule-evolve":      {class: Check, run: loopPass(func(g *agentloop.Program) (map[string]any, error) { return g.Admit() })},
		"verina-suite":     {class: Report, run: loopPass(func(g *agentloop.Program) (map[string]any, error) { return g.Suite() })},
	},
}

// loopPass runs fn on the module's agent-loop content; an empty result
// means the module has nothing for the pass. A report's record is also its
// manifest fields.
func loopPass(fn func(*agentloop.Program) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		g, ok, err := agentloop.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(g)
		if err != nil || len(r) == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: r, fields: r}, true, nil
	}
}
