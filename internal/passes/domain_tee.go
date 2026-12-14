package passes

import (
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/tee"
)

// The TEE passes read the enclave functions of a program (those
// performing std::tee `Enclave` operations) and the attestation they
// declare (§35.3).
var teeDomain = domainTable{
	location: "internal/domains/tee",
	effects:  []string{"Enclave", "Host"},
	passes: map[string]domainPass{
		"enclave-partition-check": {class: Check, run: eachEnclave(func(g tee.Program) (any, error) {
			return map[string]any{"host_accesses": uint64(len(g.Host))}, g.CheckPartition()
		})},
		"ifc-boundary-check": {class: Check, run: eachEnclave(func(g tee.Program) (any, error) {
			return map[string]any{"exports": uint64(len(g.Exports))}, g.CheckBoundary()
		})},
		"declassification-verify": {class: Check, run: eachEnclave(func(g tee.Program) (any, error) {
			return map[string]any{"releases": uint64(len(g.Releases))}, g.CheckDeclassification()
		})},
		"side-channel-tee-check": {class: Check, run: eachEnclave(func(g tee.Program) (any, error) {
			return map[string]any{"branches": uint64(len(g.Branches)), "indexes": uint64(len(g.Indexes))}, g.CheckSideChannels()
		})},
		"attestation-proof-check": {class: Check, run: eachAttestation(func(a tee.Attestation) (any, error) {
			comps, err := a.CheckAttestation()
			return map[string]any{"bound": comps}, err
		})},
		"nested-enclave-check": {class: Check, run: eachAttestation(func(a tee.Attestation) (any, error) {
			depth, err := a.CheckNesting()
			out := map[string]any{}
			for k, d := range depth {
				out[k] = uint64(d)
			}
			return out, err
		})},
		"tee-attest-lower": {class: Transform, run: teeAttestLower},
		"tee-unify-lower":  {class: Transform, run: teeUnifyLower},
	},
}

func eachEnclave(fn func(tee.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := tee.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func eachAttestation(fn func(tee.Attestation) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		as, err := tee.ExtractAttestations(v)
		if err != nil || len(as) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(as))
		for _, a := range as {
			r, err := fn(a)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": a.Name, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// teeAttestLower adds each attestation's flow as a HILANG function
// (tee.Attestation.AttestFunction); the kernel re-admits the module.
func teeAttestLower(v *domains.View) (domainOutcome, bool, error) {
	as, err := tee.ExtractAttestations(v)
	if err != nil || len(as) == 0 {
		return domainOutcome{}, err != nil, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, 0, len(as))
	for _, a := range as {
		d, err := a.AttestFunction(v.Data)
		if err != nil {
			return domainOutcome{}, true, err
		}
		if slices.ContainsFunc(out.Decls, func(x core.Decl) bool { return x.Name == d.Name }) {
			return domainOutcome{}, true, domains.Diagnostic(tee.DiagCode, a.Span, "%s: the attestation flow %s would redefine a declaration", a.Name, d.Name)
		}
		out.Decls = append(out.Decls, d)
		record = append(record, map[string]any{"decl": a.Name, "result": map[string]any{"function": d.Name, "platform": a.Platform}})
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}

// teeUnifyLower maps the unified sealing and report operations to the
// platform the module's attestation names (tee.Lower).
func teeUnifyLower(v *domains.View) (domainOutcome, bool, error) {
	as, err := tee.ExtractAttestations(v)
	if err != nil || len(as) == 0 {
		return domainOutcome{}, err != nil, err
	}
	platform := as[0].Platform
	for _, a := range as[1:] {
		if a.Platform != platform {
			return domainOutcome{}, true, domains.Diagnostic(tee.DiagCode, a.Span, "%s: one module targets one platform, not %s and %s", a.Name, platform, a.Platform)
		}
	}
	out, n, err := tee.Lower(v.Data, platform)
	if err != nil {
		return domainOutcome{}, true, err
	}
	record := []any{map[string]any{"decl": as[0].Name, "result": map[string]any{"platform": platform, "lowered": uint64(n)}}}
	return domainOutcome{artifact: record, module: &out}, true, nil
}
