package toolkit

import (
	"fmt"
	"maps"
	"slices"

	"hilang/internal/domains"
	"hilang/internal/domains/agent"
	"hilang/internal/domains/bdi"
	"hilang/internal/domains/edge"
	"hilang/internal/domains/llm"
	"hilang/internal/domains/ltl"
	"hilang/internal/domains/rt"
)

// The specification, real-time, placement and agent tools (himon, hirt,
// hirate, hideploy, hiagent, hiagentsec) read the same typed domain view
// as the compiler's §19.7, §27.3, §29.3, §38.3 and §46.2 passes.

// checkMon synthesizes the monitor and shield of every std::temporal
// property, decides its monitorability and verifies its shield.
func checkMon(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"properties": 0, "states": 0, "monitorable": 0, "shields": 0, "runs": 0}}
	eachView(in, &r, "E.MON.ELABORATE", func(src Source, v *domains.View) {
		specs, err := ltl.Extract(v.Select("Temporal"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.MON.PROPERTY", err))
			return
		}
		for _, s := range specs {
			for _, n := range slices.Sorted(maps.Keys(s.Formulas)) {
				r.Metrics["properties"]++
				m, err := ltl.Synthesize(s.Formulas[n], s.Alphabet)
				if err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.MON.SYNTHESIS", domains.Diagnostic(ltl.DiagCode, s.Spans[n], "%s: %v", n, err)))
					continue
				}
				r.Metrics["states"] += len(m.States)
				if stuck, ok := m.Monitorable(); !ok {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.MON.UNMONITORABLE",
						domains.Diagnostic(ltl.DiagCode, s.Spans[n], "property %s is not monitorable: from %v no finite run reaches a verdict", n, stuck)))
					continue
				}
				r.Metrics["monitorable"]++
				if _, err := m.VerifyShield(s.Alphabet, 6); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.MON.SHIELD", domains.Diagnostic(ltl.DiagCode, s.Spans[n], "shield of %s: %v", n, err)))
					continue
				}
				r.Metrics["shields"]++
				for _, tr := range s.Traces {
					verdict, err := m.Run(tr)
					if err != nil {
						r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.MON.RUN", err))
						continue
					}
					r.Metrics["runs"]++
					r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s on %v: %s", src.Path, s.Decl, n, tr, verdict))
				}
			}
		}
	})
	return r, domainExitCode(r)
}

// checkRT proves every std::rt task set schedulable under its scheduler,
// with its rely-guarantee, path, mode and enforcer obligations, and
// validates its schedule table.
func checkRT(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"taskSets": 0, "tasks": 0, "schedulable": 0, "slots": 0}}
	eachView(in, &r, "E.RT.ELABORATE", func(src Source, v *domains.View) {
		ss, err := rt.Extract(v.Select("RealTime"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.RT.SPEC", err))
			return
		}
		for _, s := range ss {
			if len(s.Tasks) == 0 {
				continue
			}
			r.Metrics["taskSets"]++
			r.Metrics["tasks"] += len(s.Tasks)
			a, err := s.CheckCriticality()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.RT.SCHEDULABILITY", err))
				continue
			}
			failed := false
			for _, check := range []struct {
				code string
				run  func() error
			}{
				{"E.RT.RELY", func() error { _, err := s.CheckRelyGuarantee(); return err }},
				{"E.RT.PATH", func() error { _, err := s.CheckPaths(); return err }},
				{"E.RT.MODE", func() error { _, err := s.CheckModes(); return err }},
				{"E.RT.ENFORCER", func() error { _, err := s.CheckEnforcer(); return err }},
			} {
				if err := check.run(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, check.code, err))
					failed = true
				}
			}
			slots, h, err := s.Table()
			if err == nil {
				err = s.CheckTable(slots, h)
			}
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.RT.SCHEDULE", err))
				continue
			}
			if failed {
				continue
			}
			r.Metrics["schedulable"]++
			r.Metrics["slots"] += len(slots)
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s, hyperperiod %d us", src.Path, s.Decl, a.Scheduler, h))
		}
	})
	return r, domainExitCode(r)
}

// checkRate checks every std::rt stream: balanced rates, bounded and
// deadlock-free buffers within their capacities and the memory, live
// cycles, lossless overflow strategies and synchronous clocks.
func checkRate(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"streams": 0, "channels": 0, "tokens": 0, "clocks": 0}}
	eachView(in, &r, "E.RATE.ELABORATE", func(src Source, v *domains.View) {
		ss, err := rt.Extract(v.Select("RealTime"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.RATE.SPEC", err))
			return
		}
		for _, s := range ss {
			if len(s.Clocks)+len(s.Syncs) > 0 {
				r.Metrics["clocks"] += len(s.Clocks)
				if _, err := s.CheckClocks(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.RATE.CLOCK", err))
				}
			}
			if len(s.Channels) == 0 {
				continue
			}
			r.Metrics["streams"]++
			r.Metrics["channels"] += len(s.Channels)
			q, err := s.Repetitions()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, "E.RATE.MISMATCH", err))
				continue
			}
			for _, check := range []struct {
				code string
				run  func() error
			}{
				{"E.RATE.COMPOSITION", s.CheckComposition},
				{"E.RATE.OVERFLOW", s.CheckOverflow},
				{"E.RATE.BUFFER", func() error { _, err := s.CheckCapacities(); return err }},
				{"E.RATE.SPACE", func() error { n, err := s.CheckSpace(); r.Metrics["tokens"] += int(n); return err }},
			} {
				if err := check.run(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, s.Decl, check.code, err))
				}
			}
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: repetitions %v", src.Path, s.Decl, q))
		}
	})
	return r, domainExitCode(r)
}

// checkDeploy places every std::edge program: its topology, the
// placement and the energy-optimal placement meeting every capacity and
// deadline, the standbys and the replication history.
func checkDeploy(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"topologies": 0, "services": 0, "placed": 0, "standbys": 0}}
	eachView(in, &r, "E.DEPLOY.ELABORATE", func(src Source, v *domains.View) {
		gs, err := edge.Extract(v.Select("Edge"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.DEPLOY.SPEC", err))
			return
		}
		for _, g := range gs {
			if len(g.History) > 0 {
				if _, err := g.CheckReplicas(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.DEPLOY.REPLICA", err))
				}
			}
			if len(g.Nodes) == 0 {
				continue
			}
			r.Metrics["topologies"]++
			r.Metrics["services"] += len(g.Tasks)
			if err := g.CheckTopology(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.DEPLOY.TOPOLOGY", err))
				continue
			}
			place, e, err := g.Place(true)
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.DEPLOY.PLACE", err))
				continue
			}
			r.Metrics["placed"]++
			standby, _, err := g.Failover(place)
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.DEPLOY.FAILOVER", err))
				continue
			}
			r.Metrics["standbys"] += len(standby)
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %v, energy %d", src.Path, g.Decl, place, e))
		}
	})
	return r, domainExitCode(r)
}

// checkAgent audits agent actions: the std::agent agent's capabilities,
// action holes, delegation, compensation and skills and the calls the
// tool boundary mediates, the std::bdi agents' beliefs, goals, plans and
// sessions, and the std::llm schemas, outputs, shields and templates.
func checkAgent(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"calls": 0, "mediated": 0, "agents": 0, "plans": 0, "schemas": 0, "outputs": 0}}
	eachView(in, &r, "E.AGENT.ELABORATE", func(src Source, v *domains.View) {
		a, err := agent.Extract(v.Select("Agent"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.AGENT.TOOLBOX", err))
		} else if a != nil {
			r.Metrics["calls"] += len(a.Calls)
			for _, check := range []struct {
				code string
				run  func() error
			}{
				{"E.AGENT.CAPABILITY", func() error { _, err := a.CheckCapabilities(); return err }},
				{"E.AGENT.HOLE", func() error { _, err := a.CheckActionHoles(); return err }},
				{"E.AGENT.DELEGATION", func() error { _, err := a.CheckDelegation(); return err }},
				{"E.AGENT.ATOMIC", func() error { _, err := a.CheckAtomicity(); return err }},
				{"E.AGENT.SKILL", func() error { _, err := a.Govern(); return err }},
			} {
				if err := check.run(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, a.Decl, check.code, err))
				}
			}
			for _, m := range a.Mediate() {
				if m.Verdict == "guard" {
					r.Metrics["mediated"]++
					r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s calls %s without confirmation: guarded", src.Path, m.Session, m.Tool))
				}
			}
		}
		as, err := bdi.Extract(v.Select("BDI"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.AGENT.BDI", err))
		}
		for _, x := range as {
			r.Metrics["agents"]++
			r.Metrics["plans"] += len(x.Plans)
			if _, err := x.Consistent(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, x.Decl, "E.AGENT.BELIEF", err))
				continue
			}
			sel, err := x.Select()
			if err == nil {
				err = x.CheckShield(sel)
			}
			if err == nil {
				_, err = x.CheckRefinement()
			}
			if err == nil {
				_, err = x.CheckSessions()
			}
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, x.Decl, "E.AGENT.PLAN", err))
			}
		}
		gs, err := llm.Extract(v.Select("LLM"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.AGENT.LLM", err))
		}
		for _, g := range gs {
			for _, n := range slices.Sorted(maps.Keys(g.Schemas)) {
				r.Metrics["schemas"]++
				if _, err := g.Schemas[n].CheckSchema(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.AGENT.SCHEMA", err))
				}
			}
			for _, o := range g.Outputs {
				r.Metrics["outputs"]++
				sc, ok := g.Schemas[o.Schema]
				if !ok {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.AGENT.OUTPUT", domains.Diagnostic(llm.DiagCode, o.Span, "output for unknown schema %s", o.Schema)))
				} else if err := sc.Validate(o.Text); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.AGENT.OUTPUT", domains.Diagnostic(llm.DiagCode, o.Span, "%v", err)))
				}
			}
			for _, f := range g.Fills {
				if _, err := g.Render(f); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.AGENT.TEMPLATE", err))
				}
			}
			for action, verdict := range g.Shield() {
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s: %s", src.Path, g.Decl, action, verdict))
			}
		}
	})
	slices.Sort(r.Evidence)
	return r, domainExitCode(r)
}

// checkAgentSec audits the std::agent agent's security over its control
// and data flow: injected text neither selects nor controls a
// state-changing call, state-changing arguments have admissible
// provenance, and the measured injection suites stay below their
// thresholds.
func checkAgentSec(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"agents": 0, "sensitiveCalls": 0, "untrustedFlows": 0, "suites": 0}}
	eachView(in, &r, "E.AGENTSEC.ELABORATE", func(src Source, v *domains.View) {
		a, err := agent.Extract(v.Select("Agent"))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.AGENTSEC.TOOLBOX", err))
			return
		}
		if a == nil {
			return
		}
		r.Metrics["agents"]++
		exp := a.Exposure()
		r.Metrics["sensitiveCalls"] += exp["sensitive_calls"]
		r.Metrics["untrustedFlows"] += exp["data_from_untrusted"] + exp["control_from_untrusted"]
		if _, err := a.CheckFlowSeparation(); err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, a.Decl, "E.AGENTSEC.INJECTION", err))
		}
		if _, err := a.AdmitTargets(); err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, a.Decl, "E.AGENTSEC.TARGET", err))
		}
		for _, s := range a.Suites {
			r.Metrics["suites"]++
			if upper := s.Wilson(); upper > s.PPM {
				r.Findings = append(r.Findings, domainFindingOf(src, a.Decl, "E.AGENTSEC.BENCHMARK",
					domains.Diagnostic(agent.DiagCode, s.Span, "suite %s: attack success may reach %d ppm (Wilson 95%%), above %d", s.Name, upper, s.PPM)))
			}
		}
	})
	return r, domainExitCode(r)
}
