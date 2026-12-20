package toolkit

import (
	"fmt"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/cgra"
	"hilang/internal/domains/hls"
	"hilang/internal/domains/lang"
	"hilang/internal/domains/prov"
	"hilang/internal/domains/zk"
)

// The synthesis, component, circuit and lineage tools read the same typed
// domain view as the compiler's passes and run the domain packages on it:
// what they report is what the passes verify.

// checkHLS synthesizes every `@[hls]` and `@[hw]` design: its timing
// types, the verified resource-constrained schedule and binding, the flow
// check, and the RTL simulated against the function (hls).
func checkHLS(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"designs": 0, "operations": 0, "cycles": 0, "units": 0, "registers": 0}}
	eachView(in, &r, "E.HLS.ELABORATE", func(src Source, v *domains.View) {
		for _, attr := range []string{hls.HLS, hls.HW} {
			ds, err := hls.Extract(v, attr)
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.HLS.DESIGN", err))
				continue
			}
			for _, d := range ds {
				r.Metrics["designs"]++
				r.Metrics["operations"] += len(d.Nodes)
				if err := d.Typecheck(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, d.Decl, "E.HLS.TYPE", err))
					continue
				}
				critical, _, err := d.Timing()
				if err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, d.Decl, "E.HLS.TIMING", err))
					continue
				}
				s, b, ok, err := d.Scheduled()
				if err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, d.Decl, "E.HLS.SCHEDULE", err))
					continue
				}
				if !ok {
					r.Findings = append(r.Findings, errorFinding(src.Path, d.Decl, "E.HLS.BUDGET",
						fmt.Sprintf("the datapath needs %d cycles on its units; the latency budget is %d", s.Latency, d.Latency), SourceSpan(src.Path, src.Data, d.Span)))
					continue
				}
				units := d.Instances(b)
				if d.Area > 0 && units > d.Area {
					r.Findings = append(r.Findings, errorFinding(src.Path, d.Decl, "E.HLS.AREA",
						fmt.Sprintf("the shared datapath needs %d functional units; the area budget is %d", units, d.Area), SourceSpan(src.Path, src.Data, d.Span)))
					continue
				}
				if err := d.CheckSecurity(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, d.Decl, "E.HLS.FLOW", err))
					continue
				}
				if _, _, err := d.VerifiedVerilog(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, d.Decl, "E.HLS.RTL", err))
					continue
				}
				r.Metrics["cycles"] += s.Latency
				r.Metrics["units"] += units
				r.Metrics["registers"] += b.RegCount
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d operations, critical path %d, latency %d, %d units, %d registers",
					src.Path, d.Decl, len(d.Nodes), critical, s.Latency, units, b.RegCount))
			}
		}
	})
	return r, domainExitCode(r)
}

// checkCGRA maps every `@[cgra]` kernel onto its array: modulo schedule,
// placement and routing at the smallest feasible II, verified as a graph
// minor of the time-extended array (cgra).
func checkCGRA(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"kernels": 0, "ops": 0, "ii": 0, "mii": 0, "routes": 0}}
	eachView(in, &r, "E.CGRA.ELABORATE", func(src Source, v *domains.View) {
		ks, err := cgra.Kernels(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.CGRA.KERNEL", err))
			return
		}
		for _, g := range ks {
			r.Metrics["kernels"]++
			r.Metrics["ops"] += len(g.Nodes)
			m, mii, err := cgra.Map(g.Target, g)
			if err == nil {
				err = cgra.Verify(g.Target, g, m)
			}
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.CGRA.MAP", err))
				continue
			}
			r.Metrics["ii"] += m.II
			r.Metrics["mii"] += mii
			r.Metrics["routes"] += len(m.Routes)
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d ops on %d×%d, II %d (MII %d), PEs %v",
				src.Path, g.Decl, len(g.Nodes), g.Target.Rows, g.Target.Cols, m.II, mii, m.PE))
		}
	})
	return r, domainExitCode(r)
}

// checkComponent generates the component interface of the `@[export]`
// functions — WIT types and canonical ABI core signatures — and validates
// the WIT by reading it back (lang, "component-export").
func checkComponent(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"components": 0, "exports": 0, "params": 0}}
	eachView(in, &r, "E.COMPONENT.ELABORATE", func(src Source, v *domains.View) {
		exports, err := lang.Exports(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.COMPONENT.EXPORT", err))
			return
		}
		if len(exports) == 0 {
			return
		}
		text := lang.WIT(v.Module, exports)
		back, err := lang.ParseWIT(text)
		if err == nil && !lang.SameSignatures(exports, back) {
			err = fmt.Errorf("the emitted interface does not read back as the exports")
		}
		if err != nil {
			r.Findings = append(r.Findings, errorFinding(src.Path, v.Module, "E.COMPONENT.WIT", err.Error(), Span{}))
			return
		}
		r.Metrics["components"]++
		names := make([]string, len(exports))
		for i, e := range exports {
			r.Metrics["exports"]++
			r.Metrics["params"] += len(e.Params)
			names[i] = e.Name
		}
		r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s exports %s", src.Path, v.Module, strings.Join(names, ", ")))
	})
	return r, domainExitCode(r)
}

// checkZK compiles every `@[zk]` function to R1CS, proving the system
// determined and equal to the function, and folds every `@[ivc]` chain
// with committed witnesses (zk).
func checkZK(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"circuits": 0, "constraints": 0, "variables": 0, "chains": 0, "steps": 0}}
	eachView(in, &r, "E.ZK.ELABORATE", func(src Source, v *domains.View) {
		cs, err := zk.Functions(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.ZK.CIRCUIT", err))
			return
		}
		for _, c := range cs {
			md, err := c.Lower()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, c.Name, "E.ZK.CIRCUIT", err))
				continue
			}
			r.Metrics["circuits"]++
			r.Metrics["constraints"] += md.Constraints
			r.Metrics["variables"] += md.Variables
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d constraints, %d variables, digest %s", src.Path, c.Name, md.Constraints, md.Variables, md.Digest))
		}
		ivcs, err := zk.IVCs(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.ZK.IVC", err))
			return
		}
		for _, c := range ivcs {
			res, err := c.IVC()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, c.Name, "E.ZK.IVC", err))
				continue
			}
			r.Metrics["chains"]++
			r.Metrics["steps"] += c.Steps
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d steps folded, witness commitment %s", src.Path, c.Name, c.Steps, res.Witness))
		}
	})
	return r, domainExitCode(r)
}

// checkLineage explores the std::provenance programs: provenance types,
// forgery, the semiring laws, every result row with its provenance
// polynomial and the inverted lineage index (prov).
func checkLineage(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"programs": 0, "relations": 0, "rows": 0, "tokens": 0, "laws": 0}}
	eachView(in, &r, "E.LINEAGE.ELABORATE", func(src Source, v *domains.View) {
		gs, err := prov.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.LINEAGE.PROGRAM", err))
			return
		}
		for _, g := range gs {
			r.Metrics["programs"]++
			if err := g.CheckForgery(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.LINEAGE.FORGERY", err))
				continue
			}
			arities, err := g.TypeCheck()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.LINEAGE.TYPE", err))
				continue
			}
			laws, err := g.CheckLaws()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.LINEAGE.LAWS", err))
				continue
			}
			traced, err := g.Trace()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.LINEAGE.TRACE", err))
				continue
			}
			index, err := g.LineageIndex()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.LINEAGE.INDEX", err))
				continue
			}
			r.Metrics["relations"] += len(arities)
			r.Metrics["laws"] += laws
			r.Metrics["tokens"] += len(index)
			for rel, rows := range traced {
				r.Metrics["rows"] += len(rows)
				for _, row := range rows {
					r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s %s", src.Path, g.Decl, rel, row))
				}
			}
		}
	})
	return r, domainExitCode(r)
}
