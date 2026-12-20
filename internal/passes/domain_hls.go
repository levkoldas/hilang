package passes

import (
	"encoding/json"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/hls"
	"hilang/internal/hash"
)

var hlsDomain = domainTable{
	location: "internal/domains/hls",
	subject:  "@[hls], @[hw] or @[fsm] function",
	passes: map[string]domainPass{
		"time-affine-typecheck": {class: Check, run: hlsCheck(func(d hls.Design) (any, error) {
			critical, slack, err := d.Timing()
			return map[string]any{"operations": len(d.Nodes), "inputs": d.Inputs, "critical_path": critical, "slack": slack}, err
		})},
		"hls-schedule-verify": {class: Check, run: hlsCheck(func(d hls.Design) (any, error) {
			s, _, err := scheduledWithin(d)
			return map[string]any{"start": s.Start, "latency": s.Latency}, err
		})},
		"sat-validate-hls": {class: Check, run: hlsCheck(satValidate)},
		"resource-share-verify": {class: Check, run: hlsCheck(func(d hls.Design) (any, error) {
			_, b, err := scheduledWithin(d)
			if err != nil {
				return nil, err
			}
			if n := d.Instances(b); d.Area > 0 && n > d.Area {
				return nil, domains.Diagnostic(hls.DiagCode, d.Span, "%s: the shared datapath needs %d functional units; the area budget is %d", d.Decl, n, d.Area)
			}
			return map[string]any{"instance": b.Instance, "registers": b.Registers, "units": d.Instances(b)}, nil
		})},
		"rewire-effect-verify": {class: Check, run: hlsCheck(func(d hls.Design) (any, error) {
			return map[string]any{"secret_inputs": len(d.High), "secret_result": d.HighResult}, d.CheckSecurity()
		})},
		"device-calc-lower": {class: Artifact, run: hlsArtifact(hls.HLS, func(d hls.Design) (any, error) {
			m, err := mealyOf(d)
			return map[string]any{"states": len(m.States), "registers": m.Registers}, err
		})},
		"rtl-emit": {class: Artifact, run: hlsArtifact(hls.HLS, func(d hls.Design) (any, error) {
			src, err := verilogOf(d)
			return map[string]any{"verilog": src}, err
		})},
		"hw-lower": {class: Artifact, run: hlsArtifact(hls.HW, func(d hls.Design) (any, error) {
			src, err := verilogOf(d)
			if err != nil {
				return nil, err
			}
			s, b, _ := scheduledWithin(d)
			return map[string]any{
				"verilog":       src,
				"area":          map[string]int{"units": d.Instances(b), "registers": b.RegCount},
				"timing_cycles": s.Latency,
			}, nil
		})},
		"fsm-extract":          {class: Transform, run: fsmExtract},
		"hls-correctness-cert": {class: Report, run: hlsCert},
	},
	emitters: map[string]domainEmitter{"verilog": emitVerilog, "mealy": emitMealy},
}

// hlsDesigns reads the module's designs of attr (hls.Extract reports a
// construct with no fixed-latency unit at its span) and type-checks them.
func hlsDesigns(v *domains.View, attr string) ([]hls.Design, error) {
	ds, err := hls.Extract(v, attr)
	if err != nil {
		return nil, err
	}
	for _, d := range ds {
		if err := d.Typecheck(); err != nil {
			return nil, err
		}
	}
	return ds, nil
}

// hlsEach runs fn on every design of attr and records {decl, result}.
func hlsEach(v *domains.View, attr string, fn func(hls.Design) (any, error)) ([]any, bool, error) {
	ds, err := hlsDesigns(v, attr)
	if err != nil || len(ds) == 0 {
		return nil, err != nil, err
	}
	out := make([]any, 0, len(ds))
	for _, d := range ds {
		r, err := fn(d)
		if err != nil {
			return nil, true, err
		}
		out = append(out, map[string]any{"decl": d.Decl, "result": r})
	}
	return out, true, nil
}

// hlsCheck is a check over every `@[hls]` design.
func hlsCheck(fn func(hls.Design) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, ok, err := hlsEach(v, hls.HLS, fn)
		return domainOutcome{artifact: r}, ok, err
	}
}

// hlsArtifact lowers every design of attr to an artifact.
func hlsArtifact(attr string, fn func(hls.Design) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, ok, err := hlsEach(v, attr, fn)
		return domainOutcome{artifact: r}, ok, err
	}
}

// scheduledWithin is the verified schedule and binding of a design; a
// design no schedule fits in its latency budget is rejected at the
// function.
func scheduledWithin(d hls.Design) (hls.Schedule, hls.Binding, error) {
	s, b, ok, err := d.Scheduled()
	if err != nil {
		return s, b, err
	}
	if !ok {
		return s, b, domains.Diagnostic(hls.DiagCode, d.Span, "%s: the datapath needs %d cycles on its units; the latency budget is %d", d.Decl, s.Latency, d.Latency)
	}
	return s, b, nil
}

// satValidate certifies the schedule with SAT: it satisfies the CNF
// encoding of the scheduling constraints, and one cycle less is
// unsatisfiable (optimal). A latency budget below every schedule is
// rejected with the unsatisfiable encoding at the budget as the reason.
func satValidate(d hls.Design) (any, error) {
	cert, latency, ok, err := d.SATValidated()
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, domains.Diagnostic(hls.DiagCode, d.Span, "%s: no schedule meets the latency budget of %d cycles: its SAT encoding is unsatisfiable", d.Decl, d.Latency)
	}
	return map[string]any{"variables": cert.Variables, "clauses": cert.Clauses, "optimal": cert.Optimal, "latency": latency}, nil
}

// verilogOf emits the design's RTL, simulated against its dataflow and
// the function before it is returned (once per design: hls.VerifiedVerilog).
func verilogOf(d hls.Design) (string, error) {
	if err := d.CheckSecurity(); err != nil {
		return "", err
	}
	if _, _, err := scheduledWithin(d); err != nil {
		return "", err
	}
	src, _, err := d.VerifiedVerilog()
	return src, err
}

// mealyOf lowers the design to its Mealy machine, run against the
// dataflow before it is returned.
func mealyOf(d hls.Design) (hls.Mealy, error) {
	s, b, err := scheduledWithin(d)
	if err != nil {
		return hls.Mealy{}, err
	}
	m := d.LowerMealy(s, b)
	return m, d.CheckMealy(m)
}

// hardware is the module's single hardware design, `@[hls]` or `@[hw]`.
func hardware(emit string, v *domains.View) (hls.Design, error) {
	var all []hls.Design
	for _, attr := range []string{hls.HLS, hls.HW} {
		ds, err := hlsDesigns(v, attr)
		if err != nil {
			return hls.Design{}, err
		}
		all = append(all, ds...)
	}
	if err := single(emit, "@[hls] or @[hw] function", len(all)); err != nil {
		return hls.Design{}, err
	}
	return all[0], nil
}

// emitVerilog writes the module's hardware design as Verilog.
func emitVerilog(v *domains.View) ([]byte, error) {
	d, err := hardware("verilog", v)
	if err != nil {
		return nil, err
	}
	src, err := verilogOf(d)
	return []byte(src), err
}

// emitMealy writes the module's hardware design as its Mealy machine.
func emitMealy(v *domains.View) ([]byte, error) {
	d, err := hardware("mealy", v)
	if err != nil {
		return nil, err
	}
	m, err := mealyOf(d)
	if err != nil {
		return nil, err
	}
	return json.MarshalIndent(m, "", " ")
}

// fsmExtract adds each `@[fsm]` function's binary-encoded controller to
// the module (hls.FSM.Code), checked against the function on every state
// and input.
func fsmExtract(v *domains.View) (domainOutcome, bool, error) {
	fsms, err := hls.ExtractFSMs(v)
	if err != nil || len(fsms) == 0 {
		return domainOutcome{}, err != nil, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, len(fsms))
	for i, f := range fsms {
		code := f.Code()
		if slices.ContainsFunc(out.Decls, func(d core.Decl) bool { return d.Name == code.Name }) {
			return domainOutcome{}, true, domains.Diagnostic(hls.DiagCode, f.Span, "%s: its encoded controller would redefine %s", f.Decl, code.Name)
		}
		out.Decls = append(out.Decls, code)
		record[i] = map[string]any{"decl": f.Decl, "result": map[string]any{
			"function": code.Name, "states": f.States, "inputs": f.Inputs, "next": f.Next}}
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}

// hlsCert attaches each design's source-to-RTL chain to the manifest: the
// SAT certificate of the schedule, the verified binding, the flow check and
// the digest of the RTL simulated against the function — the results the
// other passes verified, computed once per design.
func hlsCert(v *domains.View) (domainOutcome, bool, error) {
	ds, err := hlsDesigns(v, hls.HLS)
	if err != nil || len(ds) == 0 {
		return domainOutcome{}, err != nil, err
	}
	fields := make(map[string]any, len(ds))
	record := make([]any, len(ds))
	for i, d := range ds {
		sat, err := satValidate(d)
		if err != nil {
			return domainOutcome{}, true, err
		}
		src, err := verilogOf(d)
		if err != nil {
			return domainOutcome{}, true, err
		}
		_, b, _ := scheduledWithin(d)
		fields[d.Decl] = map[string]any{"sat": sat, "units": d.Instances(b), "registers": b.RegCount,
			"flow": map[string]any{"secret_inputs": len(d.High), "secret_result": d.HighResult},
			"rtl":  hash.Bytes([]byte(src)).String()}
		record[i] = map[string]any{"decl": d.Decl, "result": fields[d.Decl]}
	}
	return domainOutcome{artifact: record, fields: fields}, true, nil
}
