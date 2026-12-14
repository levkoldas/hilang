package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/agent"
)

// agentRun runs fn on the module's agent; it declines when the module has
// no std::agent Toolbox.
func agentRun(fn func(*agent.Program) (domainOutcome, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		a, err := agent.Extract(v)
		if err != nil || a == nil {
			return domainOutcome{}, err != nil, err
		}
		out, err := fn(a)
		return out, true, err
	}
}

// agentCheck is a Check over the agent with its record.
func agentCheck(fn func(*agent.Program) (any, error)) domainRun {
	return agentRun(func(a *agent.Program) (domainOutcome, error) {
		r, err := fn(a)
		return domainOutcome{artifact: map[string]any{"toolbox": a.Decl, "result": r}}, err
	})
}

func counted(n int, err error) (any, error) { return map[string]any{"checked": uint64(n)}, err }

// The agent-security passes (§46.2) read the std::agent Toolbox, the
// sessions and skills, and the Agent operations of the module's code.
var agentDomain = domainTable{
	location: "internal/domains/agent",
	subject:  "std::agent Toolbox",
	effects:  []string{"Agent"},
	passes: map[string]domainPass{
		"tool-cap-check":          {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.CheckCapabilities()) })},
		"action-hole-typecheck":   {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.CheckActionHoles()) })},
		"flow-separation-check":   {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.CheckFlowSeparation()) })},
		"target-admission-verify": {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.AdmitTargets()) })},
		"delegation-scope-check":  {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.CheckDelegation()) })},
		"atomic-action-verify":    {class: Check, run: agentCheck(func(a *agent.Program) (any, error) { return counted(a.CheckAtomicity()) })},
		"capability-governance": {class: Check, run: agentCheck(func(a *agent.Program) (any, error) {
			skills, err := a.Govern()
			return map[string]any{"skills": skills}, err
		})},
		"tool-boundary-mediate": {class: Transform, run: agentRun(func(a *agent.Program) (domainOutcome, error) {
			if _, err := a.CheckCapabilities(); err != nil {
				return domainOutcome{}, err
			}
			md, guarded := a.Guard()
			decisions := make([]any, 0, len(a.Calls))
			for _, m := range a.Mediate() {
				decisions = append(decisions, map[string]any{"session": m.Session, "tool": m.Tool, "verdict": m.Verdict})
			}
			return domainOutcome{artifact: map[string]any{"decisions": decisions, "guarded": uint64(guarded)}, module: &md}, nil
		})},
		"injection-benchmark-run": {class: Report, run: agentRun(func(a *agent.Program) (domainOutcome, error) {
			suites := map[string]any{}
			for _, s := range a.Suites {
				upper := s.Wilson()
				suites[s.Name] = map[string]any{"trials": s.Trials, "successes": s.Successes, "upper_ppm": upper, "within_threshold": upper <= s.PPM}
			}
			fields := map[string]any{"static": a.Exposure(), "suites": suites}
			return domainOutcome{artifact: fields, fields: fields}, nil
		})},
	},
}
