package passes

import (
	"encoding/json"
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/proof"
)

// The proof-engineering passes (§31.3) read the module's theorems, its
// obligations and its certificates, and decide everything with the proof
// kernel (internal/domains/proof).
var proofDomain = domainTable{
	location: "internal/domains/proof",
	subject:  "theorem or proof obligation",
	passes: map[string]domainPass{
		"proof-state-serialize": {class: Artifact, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			states := l.States()
			if err := l.CheckStates(states); err != nil {
				return domainOutcome{}, err
			}
			return domainOutcome{artifact: map[string]any{"states": uint64(len(states))}}, nil
		})},
		"mcts-proof-search": {class: Report, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			found, err := l.Search()
			if err != nil {
				return domainOutcome{}, err
			}
			fields := map[string]any{}
			for name, r := range found {
				fields[name] = map[string]any{"script": r.Script, "kernel_calls": uint64(r.KernelCalls), "avoided": uint64(r.Avoided),
					"proof_size": uint64(r.ProofSize), "recorded_size": uint64(r.Recorded)}
			}
			return domainOutcome{artifact: fields, fields: fields}, nil
		})},
		"tactic-policy-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			l, ok, err := proof.Extract(v)
			if err != nil || !ok {
				return domainOutcome{}, ok, err
			}
			admitted, any, err := l.CheckProposals()
			if err != nil || !any {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: admitted}, true, nil
		}},
		"proof-replay-verify": {class: Check, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			r, err := l.Replay()
			return domainOutcome{artifact: r}, err
		})},
		"failed-attempt-reuse": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			l, ok, err := proof.Extract(v)
			if err != nil || !ok {
				return domainOutcome{}, ok, err
			}
			attempts := l.FailedAttempts()
			if len(attempts) == 0 {
				return domainOutcome{}, false, nil
			}
			fields := map[string]any{}
			for name, as := range attempts {
				items := make([]any, len(as))
				for i, a := range as {
					items[i] = map[string]any{"script": a.Script, "proved": a.Proved, "diagnostic": a.Diagnostic}
				}
				fields[name] = items
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"declaration-artifact-export": {class: Artifact, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			atoms, err := verifiedAtoms(l)
			if err != nil {
				return domainOutcome{}, err
			}
			hashes := map[string]any{}
			for _, a := range atoms {
				hashes[a.Name] = a.Hash
			}
			return domainOutcome{artifact: hashes}, nil
		})},
		"proof-atom-index": {class: Report, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			atoms, err := l.Atoms()
			if err != nil {
				return domainOutcome{}, err
			}
			byStmt, byDep := proof.Index(atoms)
			fields := map[string]any{"by_obligation": stringLists(byStmt), "by_dependency": stringLists(byDep)}
			return domainOutcome{artifact: fields, fields: fields}, nil
		})},
		"axiom-taint-track": {class: Check, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			taint, err := l.CheckTaint()
			if err != nil {
				return domainOutcome{}, err
			}
			out := map[string]any{}
			for k, s := range taint {
				out[k] = s
			}
			return domainOutcome{artifact: out}, nil
		})},
		"external-kernel-check": {class: Check, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			r, err := l.ExternalCheck()
			return domainOutcome{artifact: r}, err
		})},
		"zk-cert-check": {class: Check, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			bs, err := l.CheckCerts()
			if err != nil {
				return domainOutcome{}, err
			}
			items := make([]any, len(bs))
			for i, b := range bs {
				items[i] = map[string]any{"obligation": b.Obligation, "goal_digest": b.Goal, "checker": b.Checker, "boundary": b.Boundary}
			}
			return domainOutcome{artifact: items}, nil
		})},
		"proof-compress-verify": {class: Report, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			found, err := l.Search()
			if err != nil {
				return domainOutcome{}, err
			}
			cs, err := l.Compress(found)
			if err != nil {
				return domainOutcome{}, err
			}
			fields := map[string]any{}
			for name, c := range cs {
				fields[name] = map[string]any{"before": uint64(c.Before), "after": uint64(c.After), "compressed": c.Compressed, "script": c.Script}
			}
			return domainOutcome{artifact: fields, fields: fields}, nil
		})},
		"provenance-safe-reuse": {class: Report, run: withLibrary(func(l *proof.Library) (domainOutcome, error) {
			reuse, err := l.Reuse()
			if err != nil {
				return domainOutcome{}, err
			}
			fields := map[string]any{}
			for name, m := range reuse {
				deps := map[string]any{}
				for d, s := range m {
					deps[d] = s
				}
				fields[name] = deps
			}
			return domainOutcome{artifact: fields, fields: fields}, nil
		})},
	},
	emitters: map[string]domainEmitter{
		"proof-state": func(v *domains.View) ([]byte, error) {
			l, ok, err := proof.Extract(v)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("--emit proof-state needs a theorem or proof obligation")
			}
			states := l.States()
			if err := l.CheckStates(states); err != nil {
				return nil, err
			}
			return json.MarshalIndent(states, "", "  ")
		},
		"proof-atoms": func(v *domains.View) ([]byte, error) {
			l, ok, err := proof.Extract(v)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("--emit proof-atoms needs a theorem")
			}
			atoms, err := verifiedAtoms(l)
			if err != nil {
				return nil, err
			}
			return json.MarshalIndent(atoms, "", "  ")
		},
	},
}

// withLibrary runs fn on the module's proof library; a module without
// theorems or obligations has nothing for the pass.
func withLibrary(fn func(*proof.Library) (domainOutcome, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		l, ok, err := proof.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		out, err := fn(l)
		return out, true, err
	}
}

// verifiedAtoms builds the declaration atoms and re-verifies each.
func verifiedAtoms(l *proof.Library) ([]proof.Atom, error) {
	atoms, err := l.Atoms()
	if err != nil {
		return nil, err
	}
	for _, a := range atoms {
		if err := l.Verify(a); err != nil {
			return nil, err
		}
	}
	return atoms, nil
}

func stringLists(m map[string][]string) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
