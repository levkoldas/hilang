package core

import (
	"fmt"
	"slices"

	"hilang/internal/core/track"
)

// Recertify proves the verification conditions of a rewritten module that
// its obligations no longer cover. A CORE→CORE rewrite (a domain transform)
// keeps every obligation and certificate of its input — each replays on
// its own goal and assumptions — but the conditions the kernel derives
// from the new terms may hold under different hypotheses (a let the
// rewrite introduced, an array split into columns). Each uncovered
// condition is certified by the in-process prover from the hypotheses
// where it arises and recorded as a new obligation; the kernel's
// re-admission then replays every certificate as usual, so this adds no
// trust. A condition the prover cannot certify is an error: the rewrite
// is not admissible. The rest of what admission asks of the new terms is
// then recorded too (CertifyAdmission).
func Recertify(md ModuleData) (ModuleData, error) {
	out := md
	out.Obligations = slices.Clone(md.Obligations)
	out.Certificates = slices.Clone(md.Certificates)
	proved := map[string][]*Obligation{}
	for i := range out.Obligations {
		proved[out.Obligations[i].Goal] = append(proved[out.Obligations[i].Goal], &out.Obligations[i])
	}
	functions := track.Wrap[*Decl](nil)
	for i := range md.Decls {
		if md.Decls[i].Kind == "fn" {
			functions.Set(md.Decls[i].Name, &md.Decls[i])
		}
	}
	vcs := newVCGen(moduleEnv(md), functions)
	next := uint64(len(out.Obligations)) + 1
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil && len(d.Clauses) == 0 {
			continue
		}
		for _, vc := range vcs.declVCs(d) {
			if vc.Err != nil {
				return md, fmt.Errorf("core: %s: obligation %s cannot be stated: %w", d.Name, vc.Kind, vc.Err)
			}
			if covered(track.Wrap(proved), vc.Goal, vc.Hyps, vc.Ints) {
				continue
			}
			cert, used, err := certify(vc.Goal, vc.Hyps, relevantVCInts(vc), md.Source)
			if err != nil {
				return md, Diagnostic{Code: "core-refinement", Span: vc.Span,
					Message: fmt.Sprintf("%s: obligation %s not discharged after the rewrite: %s: %v", d.Name, vc.Kind, vc.Goal, err)}
			}
			out.Obligations = append(out.Obligations, Obligation{ID: next, Kind: vc.Kind, Goal: vc.Goal, Assumptions: used,
				Formula: formulaOrNil(vc.Goal), Span: vc.Span, CertHash: cert.Hash(), Discharged: true, Solver: cert.Solver})
			next++
			out.Certificates = append(out.Certificates, *cert)
			o := &out.Obligations[len(out.Obligations)-1]
			proved[o.Goal] = append(proved[o.Goal], o)
		}
	}
	return CertifyAdmission(out)
}
