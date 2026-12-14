package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/sched"
)

func schedDecl(g sched.Program) string { return g.Decl }

func slotRecords(slots []sched.Slot) []any {
	out := make([]any, len(slots))
	for i, s := range slots {
		out[i] = map[string]any{"phase": s.Phase, "core": s.Core, "start_us": s.Start, "end_us": s.End, "energy_uj": s.EnergyUJ}
	}
	return out
}

// The energy-scheduling passes (§30.4) read the `@[slo]` pipelines, their
// `@[phase]` calls and the std::energy Platform.
var schedDomain = domainTable{
	location: "internal/domains/sched",
	subject:  "@[slo] pipeline with a std::energy Platform",
	passes: map[string]domainPass{
		"phase-extract": {class: Report, run: reportOf(sched.Extract, schedDecl, func(_ *domains.View, g sched.Program) (any, error) {
			order, crit, err := g.Topo()
			if err != nil {
				return nil, err
			}
			phases := make([]any, len(order))
			for i, o := range order {
				p := g.Phases[o]
				phases[i] = map[string]any{"phase": p.Name, "kcycles": p.KCycles, "after": p.Deps}
			}
			return map[string]any{"phases": phases, "critical_kcycles": crit}, nil
		})},
		"phase-schedule": {class: Report, run: reportOf(sched.Extract, schedDecl, func(_ *domains.View, g sched.Program) (any, error) {
			slots, span, e, err := g.Schedule()
			return map[string]any{"slots": slotRecords(slots), "makespan_us": span, "energy_uj": e}, err
		})},
		"slo-budget": {class: Check, run: eachOf(sched.Extract, schedDecl, func(_ *domains.View, g sched.Program) (any, error) {
			slots, _, _, err := g.Schedule()
			if err != nil {
				return nil, err
			}
			span, err := g.CheckSLO(slots)
			return map[string]any{"makespan_us": span, "slo_us": g.SLO}, err
		})},
		"energy-grade@30.4": {class: Report, run: reportOf(sched.Extract, schedDecl, func(_ *domains.View, g sched.Program) (any, error) {
			slots, _, _, err := g.Schedule()
			if err != nil {
				return nil, err
			}
			total, src := g.Grade(slots)
			return map[string]any{"energy_uj": total, "sources": src}, nil
		})},
	},
}
