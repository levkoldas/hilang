package passes

import (
	"encoding/json"
	"fmt"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/debuginfo"
	"hilang/internal/domains/qual"
	"hilang/internal/domains/tier"
)

func tierRun(fn func(tier.Program) (any, error)) domainRun {
	return sec25Models(tier.Extract, func(g tier.Program) string { return g.Decl }, func(g tier.Program) (any, error) {
		if err := g.Check(); err != nil {
			return nil, err
		}
		return fn(g)
	})
}

func qualRun(fn func(qual.Program) (any, error)) domainRun {
	return sec25Models(qual.Extract, func(g qual.Program) string { return g.Decl }, fn)
}

func debugRun(fn func(debuginfo.Program) (any, error)) domainRun {
	return sec25Models(debuginfo.Extract, func(g debuginfo.Program) string { return g.Decl }, fn)
}

// suites generates every component's validation suite and rejects any failing suite.
func suites(g qual.Program) (map[string]any, error) {
	out := map[string]any{}
	for _, c := range g.Components {
		progs, pass, fail, err := g.Suite(c.Name, 32)
		if err != nil {
			return nil, err
		}
		if fail > 0 {
			return nil, fmt.Errorf("validation-suite: %s fails %d programs", c.Name, fail)
		}
		out[c.Name] = map[string]any{"programs": progs, "passed": pass, "failed": fail}
	}
	return out, nil
}

// tierDomain is §26.4: memory tiering, tool qualification and debugging
// optimized code. Placement and migration across memory tiers have no
// tiered target to rewrite for, so they report the plan.
var tierDomain = domainTable{
	location: "internal/domains/tier",
	subject:  "Tier, Qual or std::debuginfo operation for this pass",
	effects:  []string{"Debug", "Qual", "Tier"},
	passes: map[string]domainPass{
		"tier-place": {class: Report, run: tierRun(func(g tier.Program) (any, error) {
			pl, cost, err := g.Place()
			return map[string]any{"placement": pl, "latency_ns": cost}, err
		})},
		"tier-migrate": {class: Report, run: tierRun(func(g tier.Program) (any, error) {
			_, steps, _, _, err := g.Plan()
			return steps, err
		})},
		"tier-grade":          {class: Report, run: tierRun(func(g tier.Program) (any, error) { return g.Grade() })},
		"tier-budget-check":   {class: Check, run: tierRun(func(g tier.Program) (any, error) { return g.CheckBudget() })},
		"tool-error-analysis": {class: Report, run: qualRun(func(g qual.Program) (any, error) { return g.TCL() })},
		"validation-suite-gen": {class: Artifact, run: qualRun(func(g qual.Program) (any, error) {
			return suites(g)
		})},
		"qualification-evidence": {class: Artifact, run: qualRun(func(g qual.Program) (any, error) { return evidence(g) })},
		"cert-check": {class: Check, run: qualRun(func(g qual.Program) (any, error) {
			b, err := g.Evidence()
			if err != nil {
				return nil, err
			}
			return map[string]any{"entries": len(b)}, g.CheckBundle(b)
		})},
		"debug-refine": {class: Report, run: debugRun(func(g debuginfo.Program) (any, error) { return g.Refine() })},
		"debug-verify": {class: Check, run: debugRun(func(g debuginfo.Program) (any, error) {
			n, err := g.Verify()
			return map[string]any{"instructions": n}, err
		})},
		"ghost-state-emit": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			return sec25Models(debuginfo.Extract, func(g debuginfo.Program) string { return g.Decl }, func(g debuginfo.Program) (any, error) {
				ghosts := g.Ghosts()
				for _, gh := range ghosts {
					name, _, _ := strings.Cut(gh["evaluateName"], "(")
					if v.Decl(name) == nil {
						return nil, fmt.Errorf("dap-ghosts: %s is not a function of the module", name)
					}
				}
				return ghosts, nil
			})(v)
		}},
		"optimized-debug-check": {class: Report, run: debugRun(func(g debuginfo.Program) (any, error) {
			score, back, err := g.Quality()
			return map[string]any{"score_permille": score, "backward_steps": back}, err
		})},
	},
	emitters: map[string]domainEmitter{"qualification": emitQualification, "validation-suite": emitSuite, "dap-ghosts": emitGhosts},
}

// evidence is the checked evidence bundle.
func evidence(g qual.Program) ([]qual.Entry, error) {
	b, err := g.Evidence()
	if err != nil {
		return nil, err
	}
	return b, g.CheckBundle(b)
}

func oneQual(v *domains.View, emit string) (qual.Program, error) {
	gs, err := qual.Extract(v.Select("Qual"))
	if err != nil {
		return qual.Program{}, err
	}
	if err := single(emit, "Qual declaration", len(gs)); err != nil {
		return qual.Program{}, err
	}
	return gs[0], nil
}

// emitQualification writes the evidence bundle, checked (hash chain,
// suites, no failures) and read back.
func emitQualification(v *domains.View) ([]byte, error) {
	g, err := oneQual(v, "qualification")
	if err != nil {
		return nil, err
	}
	b, err := evidence(g)
	if err != nil {
		return nil, err
	}
	out, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return nil, err
	}
	var back []qual.Entry
	if err := json.Unmarshal(out, &back); err != nil {
		return nil, err
	}
	if err := g.CheckBundle(back); err != nil {
		return nil, fmt.Errorf("qualification: the written bundle does not check: %w", err)
	}
	return append(out, '\n'), nil
}

// emitSuite writes every component's validation programs; a suite with a
// failing program is not written.
func emitSuite(v *domains.View) ([]byte, error) {
	g, err := oneQual(v, "validation-suite")
	if err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, c := range g.Components {
		progs, _, fail, err := g.Suite(c.Name, 32)
		if err != nil {
			return nil, err
		}
		if fail > 0 {
			return nil, fmt.Errorf("validation-suite: %s fails %d programs", c.Name, fail)
		}
		fmt.Fprintf(&b, "# %s\n%s\n", c.Name, strings.Join(progs, "\n"))
	}
	return []byte(b.String()), nil
}

// emitGhosts writes the DAP ghost variables of every function, each
// naming a declared function of the module.
func emitGhosts(v *domains.View) ([]byte, error) {
	gs, err := debuginfo.Extract(v.Select("Debug"))
	if err != nil {
		return nil, err
	}
	var all []map[string]string
	for _, g := range gs {
		for _, gh := range g.Ghosts() {
			name, _, _ := strings.Cut(gh["evaluateName"], "(")
			if v.Decl(name) == nil {
				return nil, fmt.Errorf("dap-ghosts: %s is not a function of the module", name)
			}
			all = append(all, gh)
		}
	}
	if len(all) == 0 {
		return nil, fmt.Errorf("--emit dap-ghosts needs a ghost operation")
	}
	out, err := json.MarshalIndent(all, "", "  ")
	return append(out, '\n'), err
}
