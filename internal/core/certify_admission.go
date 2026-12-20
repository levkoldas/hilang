package core

import (
	"errors"
	"slices"

	"hilang/internal/hash"
)

// Certification — the search half of admission. Admission (Check) runs
// no proof search: every arithmetic question its checks ask is settled by
// an obligation the module records (oracle.go), and every recursive
// function carries its measure. CertifyAdmission produces those records:
// it runs admission's checks with search (certification), proving each
// question no obligation settles and recording its certificate as an
// obligation, and finding the measure of each recursion group that has
// none. Elaboration certifies the module it produces, and the pass
// driver certifies every module a pass rewrites, so that admission of a
// module from either is a replay.

// searchingOracle settles questions by the in-process prover without
// recording them: the oracle of the checks run outside admission.
func searchingOracle() *oracle { return &oracle{search: searchProof} }

// errUnsettled is a decision the prover does not make.
var errUnsettled = errors.New("core: the in-process prover does not prove it")

func searchProof(goal string, hyps, ints []string, explain bool) error {
	if len(ints) == 0 && proves(goal, hyps) {
		return nil
	}
	if !explain {
		return errUnsettled
	}
	_, _, err := certifyWith(goal, hyps, ints, hash.Hash{}, proveOpts{mode: decideFull})
	return err
}

// CertifyAdmission returns md with the obligations and measures its
// admission needs recorded. It certifies the module admission will read,
// md as its payload encodes it. Its checks run until a run records
// nothing new: a question settled from a record made later in a run is
// answered in the next one, so the last run answers every question as
// admission, which reads all the records, will. A check failing is an
// *AdmissionError: admission rejects the module for it.
//
// A declaration this process's kernel admitted before in an environment
// that agrees on everything its check read (declmemo.go) is not certified
// again: what its check asks is recorded already. So certifying the output
// of a pass checks the declarations the pass changed.
func CertifyAdmission(md ModuleData) (ModuleData, error) {
	data := Encode(md)
	for {
		// A decoder of its own: the run records measures in its tree.
		var dec Decoder
		decoded, err := dec.decodeAddressed(data, hash.Bytes(data))
		if err != nil {
			return md, err
		}
		out := *decoded
		r := &recorder{source: out.Source, next: uint64(len(out.Obligations)) + 1, seen: map[hash.Hash]bool{}}
		if err := checkModuleWith(out, dec.declDigests(), &certification{search: r.search, propose: r.propose}); err != nil {
			return md, &AdmissionError{Err: err}
		}
		if len(r.obligations) == 0 && !r.measured {
			return out, nil
		}
		out.Obligations = append(slices.Clip(out.Obligations), r.obligations...)
		out.Certificates = append(slices.Clip(out.Certificates), r.certificates...)
		data = Encode(out)
	}
}

// AdmissionError is one of admission's checks failing on a module being
// certified: the kernel rejects the program, as its admission would.
type AdmissionError struct{ Err error }

func (e *AdmissionError) Error() string { return e.Err.Error() }
func (e *AdmissionError) Unwrap() error { return e.Err }

// recorder is one certifying run's search: what it proves and measures.
type recorder struct {
	source       hash.Hash
	next         uint64
	seen         map[hash.Hash]bool
	obligations  []Obligation
	certificates []Certificate
	measured     bool
}

func (r *recorder) search(goal string, hyps, ints []string, explain bool) error {
	var cert *Certificate
	used := hyps
	if payload, ok := provedPayload(goal, hyps); ok {
		cert = newCertificate(goal, hyps, payload, r.source)
	} else if !explain && len(ints) == 0 {
		return errUnsettled
	} else {
		var err error
		if cert, used, err = certifyWith(goal, hyps, ints, r.source, proveOpts{mode: decideFull}); err != nil {
			return err
		}
	}
	if key := queryKey(goal, used); !r.seen[key] {
		r.seen[key] = true
		r.obligations = append(r.obligations, Obligation{ID: r.next, Kind: "decision", Goal: goal, Assumptions: used,
			Formula: formulaOrNil(goal), CertHash: cert.Hash(), Discharged: true, Solver: cert.Solver})
		r.next++
		r.certificates = append(r.certificates, *cert)
	}
	return nil
}

// propose finds the measures of a recursion group without one and
// records them as the members' metrics.
func (r *recorder) propose(k *kenv, d *Decl, group []*Decl, calls [][]recCall, ctxs []*pctx, source hash.Hash, dp *decreaseProofs) (map[string]measure, error) {
	assign, err := proposeMeasures(k, d, group, calls, ctxs, source, dp)
	if err != nil {
		return nil, err
	}
	for _, g := range group {
		if g.Metric == nil {
			g.Metric = assign[g.Name].metric
			r.measured = true
		}
	}
	return assign, nil
}
