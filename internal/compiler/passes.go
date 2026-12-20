package compiler

import (
	"errors"
	"fmt"
	"sync"

	"hilang/internal/backend"
	"hilang/internal/cert"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/passes"
	"hilang/pkg/manifest"
)

// PassSummary counts what the passes of one compilation did: rewrote the
// module (checked by the kernel), checked it unchanged, analysed its domain
// data, declined (with the reason in the manifest), or ran in the backend
// without a validating proof.
type PassSummary struct {
	Transformed int `json:"transformed"`
	Checked     int `json:"checked"`
	Domain      int `json:"domain"`
	Declined    int `json:"declined"`
	Unverified  int `json:"unverified"`
}

func (s *PassSummary) add(status string) {
	switch pass.Status(status) {
	case pass.Transformed:
		s.Transformed++
	case pass.Checked:
		s.Checked++
	case pass.Domain:
		s.Domain++
	case pass.Declined:
		s.Declined++
	case pass.Unverified:
		s.Unverified++
	}
}

// Total is the number of passes recorded.
func (s PassSummary) Total() int {
	return s.Transformed + s.Checked + s.Domain + s.Declined + s.Unverified
}

func (s PassSummary) String() string {
	return fmt.Sprintf("%d transformed, %d checked, %d domain, %d declined, %d unverified",
		s.Transformed, s.Checked, s.Domain, s.Declined, s.Unverified)
}

func summarize(entries []manifest.Entry) PassSummary {
	var s PassSummary
	for i := range entries {
		if entries[i].Status != "" {
			s.add(entries[i].Status)
		}
	}
	return s
}

type passRun struct {
	Module ir.Module
	Start  hash.Hash
	// Plan is every registered pass in dependency order with whether it
	// runs at this optimization level.
	Plan []passes.Step
	// Names are the passes that ran on CORE.
	Names   []string
	Entries []manifest.Entry
	// Modules are the outputs of the passes that transformed the module.
	Modules     [][]byte
	Diagnostics []string
	// Reports are the manifest fields of the domain report passes, by
	// pass name.
	Reports map[string]any
	// RefusedChanges counts the optimization changes the backend refused
	// in the native compilations the domain passes ran
	// (pass.Context.RefusedChanges).
	RefusedChanges int
}

// passRegistry is shared by concurrent compilations: passes keep their
// execution state in pass.Context.
var passRegistry = sync.OnceValues(passes.NewRegistry)

// runPasses runs the passes of the --opt level's plan that execute on CORE,
// in dependency order, and records every one: a disabled or unimplemented
// pass as declined with its reason. Backend passes are recorded after native
// emission (backendCertificates).
func runPasses(ctx *pass.Context, m ir.Module, c config, loc *locator) (passRun, error) {
	m.Hash = pass.Address(m.Data)
	out := passRun{Start: m.Hash, Reports: map[string]any{}}
	r, err := passRegistry()
	if err != nil {
		return out, fmt.Errorf("pass registry: %w", err)
	}
	if out.Plan, err = passes.Plan(c.opt); err != nil {
		return out, err
	}
	refused := ctx.RefusedChanges()
	out.Entries = make([]manifest.Entry, 0, len(out.Plan))
	var diagnosticText diagnosticBatch
	for _, step := range out.Plan {
		if passes.MechanismOf(step.Name) == passes.Backend {
			continue
		}
		if !step.Enabled {
			out.Entries = append(out.Entries, declinedEntry(step.Name, step.Reason, m.Hash, m.Hash))
			continue
		}
		p, ok := r.Get(step.Name)
		if !ok {
			return out, fmt.Errorf("pass %q is not registered", step.Name)
		}
		res, err := pass.Execute(ctx, p, m)
		if err != nil {
			return out, err
		}
		for _, d := range res.Diagnostics {
			facts := []jsonFact{fact("pass", step.Name), fact("code", d.Code)}
			out.Diagnostics = append(out.Diagnostics, diagnosticText.line("info", "I.PASS", d.Message, loc.span(d.Span), facts))
		}
		if res.Status == pass.Declined {
			out.Entries = append(out.Entries, declinedEntry(step.Name, res.Reason, m.Hash, m.Hash))
			continue
		}
		out.Entries = append(out.Entries, manifest.Entry{
			Pass: step.Name, Status: string(res.Status), Relation: string(res.Relation),
			Before: m.Hash, After: res.Module.Hash, Artifact: hash.Bytes(res.Artifact),
			Hash: res.Certificate.Hash(), Certificate: res.Certificate,
		})
		if res.Status == pass.Transformed {
			out.Modules = append(out.Modules, res.Module.Data)
		}
		if res.Fields != nil {
			out.Reports[step.Name] = res.Fields
		}
		out.Names = append(out.Names, step.Name)
		m = res.Module
	}
	out.Module = m
	out.RefusedChanges = ctx.RefusedChanges() - refused
	return out, nil
}

// declinedEntry records a pass that did not run, and why.
func declinedEntry(name, reason string, before, after hash.Hash) manifest.Entry {
	e := manifest.Entry{Pass: name, Status: string(pass.Declined), Reason: reason, Before: before, After: after}
	e.Hash = e.Certificate.Hash()
	return e
}

type validationChain struct {
	chain, digest hash.Hash
	refl          cert.ReflCert
}

// aggregateCertificates checks every certified entry against the goal
// recomputed from the entry (the strategy certificate against the chain
// before it) and folds the chain into one translation-validation
// certificate. A single invalid certificate rejects the compilation.
func aggregateCertificates(source, start, end hash.Hash, target string, load func(hash.Hash) ([]byte, bool), entries []manifest.Entry) (validationChain, error) {
	if len(entries) == 0 {
		return validationChain{}, errors.New("empty certificate chain")
	}
	for i := range entries {
		e := &entries[i]
		switch {
		case !e.Certified():
		case e.Relation == "validates":
			basis, err := manifest.ChainDigest(entries[:i])
			if err != nil {
				return validationChain{}, err
			}
			if err := manifest.CheckStrategy(e.Certificate, basis, target); err != nil {
				return validationChain{}, fmt.Errorf("certificate for %s: %w", e.Pass, err)
			}
		default:
			if err := e.CheckCertificate(); err != nil {
				return validationChain{}, fmt.Errorf("certificate for %s: %w", e.Pass, err)
			}
		}
	}
	chain, err := manifest.ChainDigest(entries)
	if err != nil {
		return validationChain{}, err
	}
	refl := manifest.PipelineCertificate(source, start, end, chain, entries)
	digest, err := refl.Seal(load, backend.ClaimCheckers())
	if err != nil {
		return validationChain{}, fmt.Errorf("translation validation: %w", err)
	}
	return validationChain{chain: chain, digest: digest, refl: refl}, nil
}
