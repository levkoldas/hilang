package toolkit

import (
	"hilang/internal/domains"
	"hilang/internal/domains/causal"
	"hilang/internal/domains/fair"
	"hilang/internal/domains/federated"
	"hilang/internal/domains/parallel"
	"hilang/internal/domains/ppl"
	"hilang/internal/domains/quant"
	"hilang/internal/domains/robust"
)

// The probabilistic and learning tools (hiprob, hifair, hishift, hifed,
// hiquant, hiparallel, hinet) read the same typed domain view as the
// compiler's §23.5, §32.3, §36.3, §39.3, §45.3 and §49.2 passes and
// report each rejected claim at its source span.

func (r *domainReport) fail(src Source, decl, code string, err error) bool {
	if err == nil {
		return false
	}
	r.Findings = append(r.Findings, domainFindingOf(src, decl, code, err))
	return true
}

// checkProb runs the §39.3 checks on every std::dist model and inference
// site, and the §23.5 structural-causal-model checks.
func checkProb(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"models": 0, "sites": 0, "scms": 0}}
	eachView(in, &r, "E.PROB.ELABORATE", func(src Source, v *domains.View) {
		models := ppl.Models(v)
		if len(models) == 0 {
			return
		}
		r.Metrics["models"] += len(models)
		sites, err := ppl.Sites(v)
		if r.fail(src, "-", "E.PROB.SITE", err) {
			return
		}
		r.Metrics["sites"] += len(sites)
		for _, c := range []struct {
			code  string
			check func(*domains.View) error
		}{
			{"E.PROB.MEASURE", func(v *domains.View) error { _, err := ppl.Typecheck(v); return err }},
			{"E.PROB.COMMUTE", func(v *domains.View) error { _, err := ppl.Commutative(v); return err }},
			{"E.PROB.INDEPENDENCE", func(v *domains.View) error { _, err := ppl.Separation(v); return err }},
			{"E.PROB.POSTERIOR", func(v *domains.View) error { _, err := ppl.Refinement(v); return err }},
			{"E.PROB.HANDLER", func(v *domains.View) error { _, err := ppl.Soundness(v); return err }},
		} {
			if r.fail(src, "-", c.code, c.check(v)) {
				return
			}
		}
		scms, err := causal.SCMs(v)
		if r.fail(src, "-", "E.PROB.SCM", err) {
			return
		}
		r.Metrics["scms"] += len(scms)
		for _, s := range scms {
			_, err := causal.CheckCounterfactuals(v, s)
			r.fail(src, s.Model.Name(), "E.PROB.COUNTERFACTUAL", err)
		}
	})
	return r, domainExitCode(r)
}

// checkFair certifies every std::fair population model's contracts and
// causal graph, and the Audit and Pipeline constants.
func checkFair(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"populations": 0, "audits": 0, "pipelines": 0}}
	eachView(in, &r, "E.FAIR.ELABORATE", func(src Source, v *domains.View) {
		ps, err := fair.Populations(v)
		if r.fail(src, "-", "E.FAIR.CONTRACT", err) {
			return
		}
		for _, p := range ps {
			r.Metrics["populations"]++
			rates, err := p.Rates(v)
			if r.fail(src, p.Name(), "E.FAIR.CONTRACT", err) {
				continue
			}
			if r.fail(src, p.Name(), "E.FAIR.GAP", p.Verify(rates)) {
				continue
			}
			_, err = p.Graphical(v)
			r.fail(src, p.Name(), "E.FAIR.GRAPH", err)
		}
		as, err := fair.Audits(v)
		if r.fail(src, "-", "E.FAIR.AUDIT", err) {
			return
		}
		for _, a := range as {
			r.Metrics["audits"]++
			_, _, err := a.Bound()
			r.fail(src, a.Decl.Name, "E.FAIR.AUDIT", err)
		}
		pls, err := fair.Pipelines(v)
		if r.fail(src, "-", "E.FAIR.PIPELINE", err) {
			return
		}
		for _, p := range pls {
			r.Metrics["pipelines"]++
			_, err := p.Compose()
			r.fail(src, p.Decl.Name, "E.FAIR.PIPELINE", err)
		}
	})
	return r, domainExitCode(r)
}

// checkShift certifies every std::nn ShiftBound: its metric's inputs, the
// risk bound, and the observed shift's distance.
func checkShift(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"shifts": 0, "certified": 0}}
	eachView(in, &r, "E.SHIFT.ELABORATE", func(src Source, v *domains.View) {
		ss, err := robust.Shifts(v)
		if r.fail(src, "-", "E.SHIFT.READ", err) {
			return
		}
		for _, s := range ss {
			r.Metrics["shifts"]++
			if r.fail(src, s.Decl.Name, "E.SHIFT.METRIC", s.Typecheck()) {
				continue
			}
			if _, err := s.CheckRisk(); r.fail(src, s.Decl.Name, "E.SHIFT.RISK", err) {
				continue
			}
			switch s.Metric {
			case "Wasserstein":
				if _, err := s.Wasserstein1(); r.fail(src, s.Decl.Name, "E.SHIFT.DISTANCE", err) {
					continue
				}
			case "Hellinger":
				if _, err := s.Hellinger(); r.fail(src, s.Decl.Name, "E.SHIFT.DISTANCE", err) {
					continue
				}
			}
			r.Metrics["certified"]++
		}
	})
	return r, domainExitCode(r)
}

// checkFed checks every std::federated protocol: its rounds, the shared
// state, the aggregates' monoid laws, the privacy budget and each round's
// Byzantine, verifiability and dropout preconditions.
func checkFed(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"protocols": 0, "rounds": 0}}
	eachView(in, &r, "E.FED.ELABORATE", func(src Source, v *domains.View) {
		ps, err := federated.Extract(v.Select("Federated"))
		if r.fail(src, "-", "E.FED.READ", err) || len(ps) == 0 {
			return
		}
		if _, err := federated.Mergeability(v, ps); r.fail(src, "-", "E.FED.MERGE", err) {
			return
		}
		for _, f := range ps {
			r.Metrics["protocols"]++
			n, err := f.CheckRounds()
			if r.fail(src, f.Decl, "E.FED.ROUND", err) {
				continue
			}
			r.Metrics["rounds"] += n
			if r.fail(src, f.Decl, "E.FED.SHARED", f.CheckFactorization()) {
				continue
			}
			if _, err := f.Account(); r.fail(src, f.Decl, "E.FED.PRIVACY", err) {
				continue
			}
			for _, p := range f.Phases {
				if p.Op != "aggregate" {
					continue
				}
				for _, check := range []func(federated.Phase) error{federated.CheckByzantine, federated.CheckVerifiable, federated.CheckDropouts} {
					r.fail(src, f.Decl, "E.FED.AGGREGATE", check(p))
				}
			}
		}
	})
	return r, domainExitCode(r)
}

// checkQuant allocates the bit widths of every std::nn Quantization
// target and proves its error, overflow, classification and robustness
// bounds; it checks every Controller's quantized loop.
func checkQuant(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"targets": 0, "bits": 0, "controllers": 0}}
	eachView(in, &r, "E.QUANT.ELABORATE", func(src Source, v *domains.View) {
		ts, err := quant.Targets(v)
		if r.fail(src, "-", "E.QUANT.READ", err) {
			return
		}
		for _, t := range ts {
			r.Metrics["targets"]++
			p, _, err := t.Allocate()
			if r.fail(src, t.Decl.Name, "E.QUANT.ERROR", err) {
				continue
			}
			r.Metrics["bits"] += int(t.Cost(p))
			if _, err := t.CheckOverflow(p); r.fail(src, t.Decl.Name, "E.QUANT.OVERFLOW", err) {
				continue
			}
			if r.fail(src, t.Decl.Name, "E.QUANT.CLASS", t.CheckClassification(p)) {
				continue
			}
			_, err = t.CheckRobust(p)
			r.fail(src, t.Decl.Name, "E.QUANT.ROBUST", err)
		}
		cs, err := quant.Controllers(v)
		if r.fail(src, "-", "E.QUANT.READ", err) {
			return
		}
		for _, c := range cs {
			r.Metrics["controllers"]++
			_, err := c.CheckControl()
			r.fail(src, c.Decl.Name, "E.QUANT.CONTROL", err)
		}
	})
	return r, domainExitCode(r)
}

// checkParallel plans every std::parallel Workload — partition,
// placement, 1F1B schedule — and validates the plan, its layout changes
// and its bubble bound.
func checkParallel(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"workloads": 0, "stages": 0}}
	eachView(in, &r, "E.PARALLEL.ELABORATE", func(src Source, v *domains.View) {
		ps, err := parallel.Extract(v)
		if r.fail(src, "-", "E.PARALLEL.READ", err) {
			return
		}
		for _, p := range ps {
			r.Metrics["workloads"]++
			stages, _, err := p.Partition()
			if r.fail(src, p.Decl, "E.PARALLEL.PLAN", p.Fail(err)) {
				continue
			}
			r.Metrics["stages"] += len(stages)
			place, err := p.Place(stages)
			if r.fail(src, p.Decl, "E.PARALLEL.PLAN", p.Fail(err)) {
				continue
			}
			steps, _, err := p.Schedule(stages, place, true)
			if r.fail(src, p.Decl, "E.PARALLEL.PLAN", p.Fail(err)) {
				continue
			}
			if _, err := p.Reshard(); r.fail(src, p.Decl, "E.PARALLEL.RESHARD", p.Fail(err)) {
				continue
			}
			if r.fail(src, p.Decl, "E.PARALLEL.PLAN", p.Fail(p.Validate(stages, place, steps))) {
				continue
			}
			_, _, err = p.Bubble(stages, place)
			r.fail(src, p.Decl, "E.PARALLEL.BUBBLE", p.Fail(err))
		}
	})
	return r, domainExitCode(r)
}

// checkNet certifies every std::nn robustness claim — local (refinement
// over zonotopes), global and generative — after checking the certifier
// against the program's own network code.
func checkNet(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"claims": 0, "certified": 0}}
	eachView(in, &r, "E.NET.ELABORATE", func(src Source, v *domains.View) {
		if _, err := robust.CertifierSoundness(v); r.fail(src, "-", "E.NET.CERTIFIER", err) {
			return
		}
		cs, err := robust.Claims(v)
		if r.fail(src, "-", "E.NET.READ", err) {
			return
		}
		for _, c := range cs {
			r.Metrics["claims"]++
			if _, err := robust.Cegar(c); !r.fail(src, c.Decl.Name, "E.NET.ROBUST", err) {
				r.Metrics["certified"]++
			}
		}
		gs, err := robust.Globals(v)
		if r.fail(src, "-", "E.NET.READ", err) {
			return
		}
		for _, g := range gs {
			r.Metrics["claims"]++
			if _, err := robust.VerifyGlobal(g); !r.fail(src, g.Decl.Name, "E.NET.GLOBAL", err) {
				r.Metrics["certified"]++
			}
		}
		ps, err := robust.Perturbations(v)
		if r.fail(src, "-", "E.NET.READ", err) {
			return
		}
		for _, p := range ps {
			r.Metrics["claims"]++
			if _, err := robust.VerifyPerturbation(p); !r.fail(src, p.Decl.Name, "E.NET.GENERATIVE", err) {
				r.Metrics["certified"]++
			}
		}
	})
	return r, domainExitCode(r)
}
