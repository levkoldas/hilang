package toolkit

import (
	"errors"
	"fmt"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ams"
	"hilang/internal/domains/protocol"
	"hilang/internal/domains/quantum"
	"hilang/internal/domains/shader"
	"hilang/internal/domains/snn"
	"hilang/internal/domains/tee"
)

// The exploration tools of the quantum, neuromorphic, analog, TEE, shader
// and protocol domains read the same typed domain view as the compiler's
// passes (internal/domains): each source is elaborated and kernel-checked,
// and the domain packages extract their models from it.

// typedView elaborates a source into its domain view.
func typedView(src Source) (*domains.View, error) {
	m, err := core.Elaborate(src.Data, src.Hash)
	if err != nil {
		return nil, err
	}
	md, err := core.CheckAndDecode(m, nil)
	if err != nil {
		return nil, err
	}
	return domains.Load(&md), nil
}

// domainFindingOf turns a domain error into a finding, at its source span
// when it is a diagnostic.
func domainFindingOf(src Source, decl, code string, err error) domainFinding {
	var d core.Diagnostic
	if errors.As(err, &d) {
		return errorFinding(src.Path, decl, code, d.Message, SourceSpan(src.Path, src.Data, d.Span))
	}
	return errorFinding(src.Path, decl, code, err.Error(), Span{})
}

// eachView runs fn on the domain view of every source that elaborates;
// sources that do not are reported under code.
func eachView(in domainInput, r *domainReport, code string, fn func(Source, *domains.View)) {
	for _, src := range in.Sources {
		v, err := typedView(src)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", code, err))
			continue
		}
		fn(src, v)
	}
}

func checkFTQC(in domainInput) (domainReport, int) {
	coreQubits, coreFindings := coreQubitLinearityFindings(in.Sources)
	r := domainReport{
		Metrics:  map[string]int{"circuits": 0, "gates": 0, "qubits": 0, "codes": 0, "tCount": 0, "coreQubits": coreQubits},
		Findings: coreFindings,
	}
	eachView(in, &r, "E.FTQC.ELABORATE", func(src Source, v *domains.View) {
		cs, err := quantum.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.FTQC.CIRCUIT", err))
			return
		}
		codes, err := quantum.ExtractCodes(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.FTQC.CODE", err))
			return
		}
		for _, c := range codes {
			r.Metrics["codes"]++
			if err := c.Typecheck(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, c.Name, "E.FTQC.CODE", err))
			}
		}
		for _, c := range cs {
			r.Metrics["circuits"]++
			r.Metrics["gates"] += len(c.Gates)
			r.Metrics["qubits"] += c.N
			for _, w := range c.Dropped {
				r.Findings = append(r.Findings, errorFinding(src.Path, c.Decl, "E.FTQC.DROP",
					fmt.Sprintf("qubit wire %d is dropped without measurement", w), SourceSpan(src.Path, src.Data, c.Origins[w])))
			}
			g := quantum.Grade(c, 3)
			r.Metrics["tCount"] += g.TCount
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d qubits, %d bits, %d gates, T-count %d, depth %d", src.Path, c.Decl, c.N, c.Bits, len(c.Gates), g.TCount, g.Depth))
		}
	})
	return r, domainExitCode(r)
}

func checkDQC(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"circuits": 0, "links": 0, "bellPairs": 0, "telegates": 0}}
	eachView(in, &r, "E.DQC.ELABORATE", func(src Source, v *domains.View) {
		cs, err := quantum.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.DQC.CIRCUIT", err))
			return
		}
		net, err := quantum.ExtractNetwork(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.DQC.NETWORK", err))
			return
		}
		if len(cs) > 0 {
			r.Metrics["links"] += len(net.Links)
		}
		for _, c := range cs {
			r.Metrics["circuits"]++
			r.Metrics["bellPairs"] += len(c.Pairs)
			if err := quantum.CheckBellProtocol(c, net); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, c.Decl, "E.DQC.BELL", err))
				continue
			}
			units := net.Units
			for _, u := range c.Units {
				units = max(units, u+1)
			}
			part, cut := quantum.Partition(c, units)
			l, err := quantum.LowerTeleGates(c, part)
			if err == nil {
				err = quantum.VerifyLowering(c, part, l)
			}
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, c.Decl, "E.DQC.LOWER", err))
				continue
			}
			r.Metrics["telegates"] += len(l.Instances)
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: partition %v, %d remote gates", src.Path, c.Decl, part, cut))
		}
	})
	return r, domainExitCode(r)
}

func checkNeuro(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"networks": 0, "neurons": 0, "synapses": 0, "spikes": 0}}
	eachView(in, &r, "E.NEURO.ELABORATE", func(src Source, v *domains.View) {
		gs, err := snn.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.NEURO.MODEL", err))
			return
		}
		for _, g := range gs {
			r.Metrics["networks"]++
			r.Metrics["neurons"] += len(g.Neurons)
			r.Metrics["synapses"] += len(g.Synapses)
			if err := errors.Join(g.CheckTopology(), g.CheckDynamics()); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.NEURO.CHECK", err))
				continue
			}
			spikes, err := g.Simulate(g.Horizon())
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.NEURO.SIM", err))
				continue
			}
			for i, s := range spikes {
				r.Metrics["spikes"] += len(s)
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: neuron %d fires at %v", src.Path, g.Decl, i, s))
			}
		}
	})
	return r, domainExitCode(r)
}

func checkAMS(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"models": 0, "verified": 0}}
	eachView(in, &r, "E.AMS.ELABORATE", func(src Source, v *domains.View) {
		ms, err := ams.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.AMS.MODEL", err))
			return
		}
		for _, m := range ms {
			r.Metrics["models"]++
			if err := errors.Join(m.CheckTypes(), m.CheckSemantics(), m.CheckRefinements(), m.CheckClockDomains(), m.VerifyReachability()); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, m.Name, "E.AMS.CHECK", err))
				continue
			}
			r.Metrics["verified"]++
			lo, hi := m.Range()
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: x ∈ [%g, %g] on [0, %g], crossings %v", src.Path, m.Name, lo, hi, m.Horizon, m.CrossingTimes()))
		}
	})
	return r, domainExitCode(r)
}

func checkTEE(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"enclaves": 0, "attested": 0}}
	eachView(in, &r, "E.TEE.ELABORATE", func(src Source, v *domains.View) {
		gs, err := tee.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.TEE.MODEL", err))
			return
		}
		for _, g := range gs {
			r.Metrics["enclaves"]++
			if err := errors.Join(g.CheckPartition(), g.CheckBoundary(), g.CheckDeclassification(), g.CheckSideChannels()); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.TEE.FLOW", err))
			}
		}
		as, err := tee.ExtractAttestations(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.TEE.ATTEST", err))
			return
		}
		for _, a := range as {
			if _, err := a.CheckAttestation(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, a.Name, "E.TEE.ATTEST", err))
				continue
			}
			r.Metrics["attested"]++
		}
	})
	return r, domainExitCode(r)
}

func checkShader(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"kernels": 0, "lowered": 0, "workgroups": 0}}
	eachView(in, &r, "E.SHADER.ELABORATE", func(src Source, v *domains.View) {
		ks, err := shader.Kernels(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.SHADER.KERNEL", err))
			return
		}
		for _, k := range ks {
			r.Metrics["kernels"]++
			module, err := k.SPIRV()
			var ext domains.External
			if err == nil {
				ext, err = shader.Validate(module)
			}
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, k.Decl, "E.SHADER.LOWER", err))
				continue
			}
			r.Metrics["lowered"]++
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %s %s", src.Path, k.Decl, ext.Tool, ext.Status))
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: %d-byte SPIR-V module", src.Path, k.Decl, len(module)))
		}
		ws, err := shader.Workgroups(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.SHADER.WORKGROUP", err))
			return
		}
		for _, w := range ws {
			r.Metrics["workgroups"]++
			if err := errors.Join(w.CheckUniformity(), w.CheckBarriers()); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, w.Decl, "E.SHADER.SYNC", err))
			}
		}
	})
	return r, domainExitCode(r)
}

func checkProto(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"protocols": 0, "verified": 0, "implementations": 0, "sessions": 0, "states": 0}}
	eachView(in, &r, "E.PROTO.ELABORATE", func(src Source, v *domains.View) {
		ps, err := protocol.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PROTO.MODEL", err))
			return
		}
		for _, p := range ps {
			r.Metrics["protocols"]++
			if err := p.Typecheck(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, p.Name, "E.PROTO.MODEL", err))
				continue
			}
			a, err := p.CheckSecrecyAndAuthentication()
			if err == nil {
				_, _, err = p.CheckNoLeak()
			}
			if err == nil {
				_, err = p.CheckForwardSecrecy()
			}
			n, impl := p.CheckImplementation()
			if err := errors.Join(err, impl); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, p.Name, "E.PROTO.CHECK", err))
				continue
			}
			r.Metrics["verified"]++
			r.Metrics["implementations"] += n
			r.Metrics["sessions"] += a.Sessions
			r.Metrics["states"] += a.Runs
		}
	})
	return r, domainExitCode(r)
}
