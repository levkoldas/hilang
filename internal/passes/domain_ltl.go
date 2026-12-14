package passes

import (
	"maps"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ltl"
	"hilang/internal/domains/resilience"
	"hilang/internal/domains/shape"
	"hilang/internal/domains/splice"
	"hilang/internal/ir"
)

// eachOf runs fn on every model extract reads and records {decl, result};
// it declines when there is none.
func eachOf[T any](extract func(*domains.View) ([]T, error), decl func(T) string, fn func(*domains.View, T) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		xs, err := extract(v)
		if err != nil || len(xs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(xs))
		for _, x := range xs {
			r, err := fn(v, x)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": decl(x), "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// reportOf is eachOf for a Report pass: the results are also the
// manifest's fields, by declaration.
func reportOf[T any](extract func(*domains.View) ([]T, error), decl func(T) string, fn func(*domains.View, T) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := eachOf(extract, decl, fn)(v)
		if err != nil || !ok {
			return out, ok, err
		}
		out.fields = map[string]any{}
		for _, r := range out.artifact.([]any) {
			m := r.(map[string]any)
			out.fields[m["decl"].(string)] = m["result"]
		}
		return out, true, nil
	}
}

// spliceOf is a Transform that adds the HILANG module gen generates from each
// model to the module, kernel-checked by splice, and records the added
// names with fn's result.
func spliceOf[T any](extract func(*domains.View) ([]T, error), decl func(T) string,
	gen func(*domains.View, T) (src string, span ir.Span, result any, err error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		xs, err := extract(v)
		if err != nil || len(xs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := *v.Data
		out.Decls = slices.Clone(v.Data.Decls)
		record := make([]any, 0, len(xs))
		for _, x := range xs {
			src, span, result, err := gen(v, x)
			if err != nil {
				return domainOutcome{}, true, err
			}
			md, err := splice.Elaborate(src)
			if err != nil {
				return domainOutcome{}, true, err
			}
			names, err := splice.Add(&out, md, span)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": decl(x), "functions": names, "result": result})
		}
		return domainOutcome{artifact: record, module: &out}, true, nil
	}
}

func specDecl(s ltl.Spec) string                 { return s.Decl }
func shapeDecl(g shape.Program) string           { return g.Decl }
func resilienceDecl(g resilience.Program) string { return g.Decl }

// eachFormula runs fn on every named formula's monitor, in name order.
func eachFormula(fn func(name string, m ltl.Monitor, s ltl.Spec) (any, error)) func(*domains.View, ltl.Spec) (any, error) {
	return func(_ *domains.View, s ltl.Spec) (any, error) {
		if len(s.Alphabet) == 0 {
			return nil, domains.Diagnostic(ltl.DiagCode, s.Span, "%s: the properties name no event", s.Decl)
		}
		out := map[string]any{}
		for _, n := range slices.Sorted(maps.Keys(s.Formulas)) {
			m, err := ltl.Synthesize(s.Formulas[n], s.Alphabet)
			if err != nil {
				return nil, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: %s: %v", s.Decl, n, err)
			}
			r, err := fn(n, m, s)
			if err != nil {
				return nil, err
			}
			out[n] = r
		}
		return out, nil
	}
}

// The runtime-verification, shape and resilience passes (§19.7) read the
// std::temporal, std::shape and std::resilience operations, the module's
// matrix code and its `@[upgrade(old)]` functions.
var ltlDomain = domainTable{
	location: "internal/domains/ltl",
	subject:  "std::temporal property, matrix code, std::shape region or std::resilience operation for this pass",
	effects:  []string{"Temporal", "Regions", "Resilience"},
	passes: map[string]domainPass{
		"monitorability-check": {class: Check, run: eachOf(ltl.Extract, specDecl, eachFormula(func(n string, m ltl.Monitor, s ltl.Spec) (any, error) {
			if stuck, ok := m.Monitorable(); !ok {
				return nil, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: property %s is not monitorable: from states %v no finite run reaches a verdict",
					s.Decl, n, stuck)
			}
			return map[string]any{"states": uint64(len(m.States))}, nil
		}))},
		"ltl-monitor-gen": {class: Transform, run: monitorGen(false)},
		"shield-gen":      {class: Transform, run: monitorGen(true)},
		"shield-verify": {class: Check, run: eachOf(ltl.Extract, specDecl, eachFormula(func(n string, m ltl.Monitor, s ltl.Spec) (any, error) {
			runs, err := m.VerifyShield(s.Alphabet, 6)
			if err != nil {
				return nil, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: shield of %s: %v", s.Decl, n, err)
			}
			return map[string]any{"runs": uint64(runs)}, nil
		}))},
		"size-type-infer": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			fs, err := shape.Infer(v)
			if err != nil || len(fs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := make([]any, 0, len(fs))
			for _, f := range fs {
				shapes := map[string]any{}
				for _, m := range f.Matrices {
					shapes[m.Name] = []any{m.Shape[0], m.Shape[1]}
				}
				record = append(record, map[string]any{"decl": f.Decl, "shapes": shapes})
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"rank-infer": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			if _, err := shape.Infer(v); err != nil {
				return domainOutcome{}, true, err
			}
			md, done, err := shape.Specialize(v)
			if err != nil || len(done) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := make([]any, 0, len(done))
			for _, r := range done {
				record = append(record, map[string]any{"at": uint64(r.Call.Span.Lo), "axis": r.Axis})
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"logical-region-split": {class: Check, run: eachOf(shape.Extract, shapeDecl, func(_ *domains.View, g shape.Program) (any, error) {
			deps, err := g.SplitRegions()
			if err != nil {
				return nil, err
			}
			out := map[string]any{}
			for r, ps := range deps {
				pairs := make([]any, len(ps))
				for i, p := range ps {
					pairs[i] = []any{p[0], p[1]}
				}
				out[r] = pairs
			}
			return map[string]any{"serialized_pairs": out}, nil
		})},
		"locality-infer": {class: Report, run: reportOf(shape.Extract, shapeDecl, func(_ *domains.View, g shape.Program) (any, error) {
			place, grade, err := g.Locality()
			return map[string]any{"placement": place, "locality_permille": grade}, err
		})},
		"supervisor-lower": {class: Transform, run: spliceOf(resilienceSupervised, resilienceDecl, func(_ *domains.View, g resilience.Program) (string, ir.Span, any, error) {
			restarts, escalated, err := g.Supervise()
			if err != nil {
				return "", ir.Span{}, nil, err
			}
			src, _, err := g.SupervisorSource(g.Decl + "_supervisors")
			counts := map[string]any{}
			for c, n := range restarts {
				counts[c] = uint64(n)
			}
			return src, g.Supervisors[0].Span, map[string]any{"restarts": counts, "escalated": escalated}, err
		})},
		"dsu-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ups, err := resilience.CheckUpgrades(v)
			if err != nil || len(ups) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, u := range ups {
				record[u.New.Name] = u.Old.Name
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"approx-error-verify": {class: Check, run: eachOf(resilienceStaged, resilienceDecl, func(_ *domains.View, g resilience.Program) (any, error) {
			e, r, err := g.Compose()
			return map[string]any{"error_ppm": e, "reliability_ppm": r}, err
		})},
		"qos-monitor-gen": {class: Transform, run: spliceOf(resilienceObserved, resilienceDecl, func(_ *domains.View, g resilience.Program) (string, ir.Span, any, error) {
			src, _, err := g.MonitorSource()
			if err != nil {
				return "", ir.Span{}, nil, err
			}
			alarms := make([]any, 0)
			for _, a := range g.Alarms() {
				alarms = append(alarms, uint64(a))
			}
			return src, g.Goal.Span, map[string]any{"alarms_at": alarms}, nil
		})},
	},
}

// resilienceWith keeps the programs that have what a pass reads.
func resilienceWith(keep func(resilience.Program) bool) func(*domains.View) ([]resilience.Program, error) {
	return func(v *domains.View) ([]resilience.Program, error) {
		gs, err := resilience.Extract(v)
		if err != nil {
			return nil, err
		}
		return slices.DeleteFunc(gs, func(g resilience.Program) bool { return !keep(g) }), nil
	}
}

var (
	resilienceSupervised = resilienceWith(func(g resilience.Program) bool { return len(g.Supervisors) > 0 })
	resilienceStaged     = resilienceWith(func(g resilience.Program) bool { return len(g.Stages) > 0 || g.Goal != nil })
	resilienceObserved   = resilienceWith(func(g resilience.Program) bool { return len(g.Observations) > 0 })
)

// monitorGen adds each property's monitor (ltl.Monitor.Code), or with
// shields its shield (ltl.Monitor.ShieldCode), to the module as HILANG code
// and records the monitors' verdicts on the observed runs.
func monitorGen(shields bool) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		specs, err := ltl.Extract(v)
		if err != nil || len(specs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := *v.Data
		out.Decls = slices.Clone(v.Data.Decls)
		record := make([]any, 0, len(specs))
		for _, s := range specs {
			result := map[string]any{}
			for _, n := range slices.Sorted(maps.Keys(s.Formulas)) {
				m, err := ltl.Synthesize(s.Formulas[n], s.Alphabet)
				if err != nil {
					return domainOutcome{}, true, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: %s: %v", s.Decl, n, err)
				}
				if !ltl.Identifier(n) {
					return domainOutcome{}, true, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: property name %q cannot name its monitor functions", s.Decl, n)
				}
				code := m.Code(n, s.Events, s.Spans[n])
				if shields {
					code = m.ShieldCode(n, s.Events, s.Spans[n])
				}
				if slices.ContainsFunc(out.Decls, func(d core.Decl) bool { return d.Name == code.Name }) {
					return domainOutcome{}, true, domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: the %s of %s would redefine %s", s.Decl, map[bool]string{false: "monitor", true: "shield"}[shields], n, code.Name)
				}
				out.Decls = append(out.Decls, code)
				number := m.Numbering()
				states := make(map[string]any, len(number))
				for st, k := range number {
					states[st] = k
				}
				entry := map[string]any{"function": code.Name, "initial": number[m.Initial], "states": states}
				if shields {
					blocked := map[string]any{}
					for st, es := range m.Shield() {
						if m.Verdict[st] == "?" {
							blocked[st] = es
						}
					}
					entry["blocked"] = blocked
				} else {
					verdicts := make([]any, 0, len(s.Traces))
					for _, tr := range s.Traces {
						verdict, err := m.Run(tr)
						if err != nil {
							return domainOutcome{}, true, err
						}
						verdicts = append(verdicts, verdict)
					}
					entry["verdicts"] = verdicts
				}
				result[n] = entry
			}
			record = append(record, map[string]any{"decl": s.Decl, "result": result})
		}
		return domainOutcome{artifact: record, module: &out}, true, nil
	}
}
