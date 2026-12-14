package toolkit

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/proof"
	"hilang/internal/domains/repo"
	"hilang/internal/domains/secure"
	"hilang/internal/domains/sem"
	"hilang/internal/domains/synth"
	"hilang/internal/domains/types"
)

// The proof, semantics, security, synthesis, repository and grade tools
// (hiproof, himath, hisem, hisecure, hisynth, hirepo, higrad) read the same
// typed domain view as the compiler's §16.11, §22.6, §28.4, §31.3 and §48.2
// passes: each source is elaborated and kernel-checked, the domain packages
// decide with the proof kernel, and every rejection is a finding at its
// source span.

// checkProof reports every theorem's and obligation's proof state and
// re-checks the proofs as the §31.3 checks do: the serialized states,
// proposed tactic scripts (@[propose]), theorems whose hypotheses
// contradict each other (axiom-taint-track), the certificate of every
// obligation bound to its own goal (zk-cert-check), and a replay of every
// theorem from the module's bytes (proof-replay-verify).
func checkProof(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"theorems": 0, "obligations": 0, "certified": 0, "proposals": 0, "replayed": 0}}
	eachView(in, &r, "E.PROOF.ELABORATE", func(src Source, v *domains.View) {
		l, ok, err := proof.Extract(v)
		if r.fail(src, "-", "E.PROOF.LIBRARY", err) || !ok {
			return
		}
		states := l.States()
		for _, s := range states {
			if s.Kind == "obligation" {
				r.Metrics["obligations"]++
			} else {
				r.Metrics["theorems"]++
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s %s : %s", src.Path, s.Kind, s.Name, s.Goal))
			}
		}
		if r.fail(src, "-", "E.PROOF.STATE", l.CheckStates(states)) {
			return
		}
		admitted, any, err := l.CheckProposals()
		if r.fail(src, "-", "E.PROOF.PROPOSAL", err) {
			return
		}
		if any {
			r.Metrics["proposals"] += len(admitted)
		}
		if _, err := l.CheckTaint(); r.fail(src, "-", "E.PROOF.TAINT", err) {
			return
		}
		certs, err := l.CheckCerts()
		if r.fail(src, "-", "E.PROOF.CERT", err) {
			return
		}
		r.Metrics["certified"] += len(certs)
		replay, err := l.Replay()
		if r.fail(src, "-", "E.PROOF.REPLAY", err) {
			return
		}
		r.Metrics["replayed"] += len(replay)
	})
	code := domainExitCode(r)
	if code != ExitOK {
		code = ExitProof
	}
	return r, code
}

// checkMath inspects proof-carrying libraries: the standard library's
// index (every declaration named, typed and content-addressed by its
// checked source, every law stated) and each source's declaration atoms —
// content-addressed statements with their type and proof dependencies,
// each re-verified by the kernel — with what every proof reuses. --name
// filters both by declaration name.
func checkMath(in domainInput) (domainReport, int) {
	filter := ""
	if in.Ctx != nil {
		filter = strings.ToLower(in.Ctx.Flags.String("name"))
	}
	matches := func(name string) bool { return filter == "" || strings.Contains(strings.ToLower(name), filter) }
	r := domainReport{Metrics: map[string]int{"declarations": 0, "matched": 0, "atoms": 0, "invariantErrors": 0}}
	lib, err := DescribeStdlib()
	if err != nil {
		r.Findings = append(r.Findings, errorFinding("-", "-", "E.STDLIB", err.Error(), Span{}))
		return r, domainExitCode(r)
	}
	expected := map[string]string{}
	for _, d := range lib.Declarations {
		expected[d.Name] = d.Hash
	}
	inv := stdlibInvariantFindings(lib, lib.Manifest, expected)
	r.Findings = append(r.Findings, inv...)
	r.Metrics["declarations"] = lib.Count
	r.Metrics["invariantErrors"] = len(inv)
	for _, d := range lib.Declarations {
		if !matches(d.Name) {
			continue
		}
		r.Metrics["matched"]++
		evidence := d.Kind + " " + d.Name + "=" + d.Hash[:12]
		if d.Law != "" {
			evidence += " : " + d.Law
		}
		r.Evidence = append(r.Evidence, evidence)
	}
	eachView(in, &r, "E.MATH.ELABORATE", func(src Source, v *domains.View) {
		l, ok, err := proof.Extract(v)
		if r.fail(src, "-", "E.MATH.LIBRARY", err) || !ok {
			return
		}
		atoms, err := l.Atoms()
		if r.fail(src, "-", "E.MATH.ATOM", err) {
			return
		}
		reuse, err := l.Reuse()
		if r.fail(src, "-", "E.MATH.REUSE", err) {
			return
		}
		for _, a := range atoms {
			if !matches(a.Name) {
				continue
			}
			if r.fail(src, a.Name, "E.MATH.ATOM", l.Verify(a)) {
				continue
			}
			r.Metrics["atoms"]++
			var deps []string
			for _, d := range sortedKeys(reuse[a.Name]) {
				deps = append(deps, d+":"+reuse[a.Name][d])
			}
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s %s=%s : %s uses %v", src.Path, a.Kind, a.Name, a.Hash[:12], a.Statement, deps))
		}
	})
	return r, domainExitCode(r)
}

// checkSem runs the §16.11 semantics passes: every total function's NbE
// normal form (nbe-normalize), interval bounds of its result
// (absint-precheck), the feasible paths of each @[fuzz] function with
// their witnesses replayed on CORE (symexec), and the executable
// semantics differentially tested against the backend on an @[oracle]
// entry (k-sem-gen).
func checkSem(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"normalized": 0, "bounded": 0, "paths": 0, "oracleRuns": 0}}
	eachView(in, &r, "E.SEM.ELABORATE", func(src Source, v *domains.View) {
		nfs, err := sem.Normalize(v.Data)
		if r.fail(src, "-", "E.SEM.NBE", err) {
			return
		}
		r.Metrics["normalized"] += len(nfs)
		bs, err := sem.Precheck(v.Data)
		if r.fail(src, "-", "E.SEM.ABSINT", err) {
			return
		}
		for _, f := range sortedKeys(bs) {
			r.Metrics["bounded"]++
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s %v -> %s", src.Path, f, bs[f].Params, bs[f].Result))
		}
		for _, d := range v.Attributed("fuzz") {
			paths, _, err := sem.SymExec(v, d)
			if r.fail(src, d.Name, "E.SEM.SYMEXEC", err) {
				continue
			}
			r.Metrics["paths"] += len(paths)
		}
		if len(v.Attributed("oracle")) > 0 {
			val, err := sem.Oracle(v.Data, v)
			if r.fail(src, "-", "E.SEM.ORACLE", err) {
				return
			}
			r.Metrics["oracleRuns"] += len(val.Inputs)
		}
	})
	return r, domainExitCode(r)
}

// checkSecure runs the §22.6 secure-compilation checks on the module's
// @[component]s: the claimed contextual equivalences over every context
// of the family, the capability boundaries between domains, and the
// compiler's chain preserving every component's traces (full
// abstraction).
func checkSecure(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"components": 0, "equivalences": 0, "boundaryCalls": 0, "contextRuns": 0}}
	eachView(in, &r, "E.SECURE.ELABORATE", func(src Source, v *domains.View) {
		g, ok, err := secure.Extract(v)
		if r.fail(src, "-", "E.SECURE.COMPONENT", err) || !ok {
			return
		}
		r.Metrics["components"] += len(g.Components)
		claims, err := g.CheckClaims()
		if r.fail(src, "-", "E.SECURE.EQUIV", err) {
			return
		}
		r.Metrics["equivalences"] += len(claims)
		caps, err := g.CheckCapabilities()
		if r.fail(src, "-", "E.SECURE.CAP", err) {
			return
		}
		r.Metrics["boundaryCalls"] += countOf(caps["boundary_calls"])
		comp, err := g.VerifyCompiler()
		if r.fail(src, "-", "E.SECURE.COMPILE", err) {
			return
		}
		r.Metrics["contextRuns"] += countOf(comp["context_runs"])
	})
	return r, domainExitCode(r)
}

// checkSynth reads every std::synth problem, checks its grammar and
// examples, and synthesizes the function the module does not define yet
// (or verifies the definition it has) with the same searches the §48.2
// passes splice into the module.
func checkSynth(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"problems": 0, "synthesized": 0, "verified": 0}}
	eachView(in, &r, "E.SYNTH.ELABORATE", func(src Source, v *domains.View) {
		ps, err := synth.Extract(v)
		if r.fail(src, "-", "E.SYNTH.PROBLEM", err) {
			return
		}
		for _, p := range ps {
			r.Metrics["problems"]++
			if r.fail(src, p.Decl.Name, "E.SYNTH.GRAMMAR", p.CheckGrammar()) {
				continue
			}
			if p.Defined(v) {
				if _, err := p.VerifyDefinition(v); !r.fail(src, p.Decl.Name, "E.SYNTH.VERIFY", err) {
					r.Metrics["verified"]++
				}
				continue
			}
			e, err := p.Synthesize()
			if err != nil {
				r.fail(src, p.Decl.Name, "E.SYNTH.SEARCH", domains.Diagnostic(synth.DiagCode, p.Span(), "%v", err))
				continue
			}
			r.Metrics["synthesized"]++
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s = %s", src.Path, p.Name, e))
		}
	})
	return r, domainExitCode(r)
}

// checkRepo builds the proof-aware repository: across the sources, the
// module import graph (a cycle is an error); within each, the declaration
// graph with what an edit of each declaration makes the kernel recheck,
// the lemma index, and the lemmas retrieved for each goal (§28.4).
func checkRepo(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"files": len(in.Sources), "edges": 0, "cycles": 0, "declarations": 0, "lemmas": 0}}
	graph := map[string][]string{}
	moduleToFile := map[string]string{}
	for i, info := range in.Infos {
		moduleToFile[info.Module] = in.Sources[i].Path
	}
	for i, info := range in.Infos {
		p := in.Sources[i].Path
		graph[p] = []string{}
		for _, imp := range info.Imports {
			r.Metrics["edges"]++
			if target, ok := moduleToFile[imp]; ok {
				graph[p] = append(graph[p], target)
			}
		}
	}
	state := map[string]int{}
	var visit func(string)
	visit = func(n string) {
		state[n] = 1
		for _, m := range graph[n] {
			switch state[m] {
			case 0:
				visit(m)
			case 1:
				r.Metrics["cycles"]++
				r.Findings = append(r.Findings, errorFinding(n, m, "E.REPO.CYCLE", "import cycle in repository graph", Span{}))
			}
		}
		state[n] = 2
	}
	for _, p := range sortedKeys(graph) {
		if state[p] == 0 {
			visit(p)
		}
	}
	eachView(in, &r, "E.REPO.ELABORATE", func(src Source, v *domains.View) {
		rp, ok, err := repo.Extract(v)
		if r.fail(src, "-", "E.REPO.LIBRARY", err) || !ok {
			return
		}
		g := rp.Build()
		r.Metrics["declarations"] += len(g.Digests)
		r.Metrics["lemmas"] += len(rp.Lemmas)
		for _, d := range sortedKeys(g.Invalidates) {
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: editing %s rechecks %v", src.Path, d, g.Invalidates[d]))
		}
		hits := rp.Retrieve()
		for _, goal := range sortedKeys(hits) {
			names := make([]string, len(hits[goal]))
			for i, h := range hits[goal] {
				names[i] = h.Lemma
			}
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s retrieves %v", src.Path, goal, names))
		}
	})
	return r, domainExitCode(r)
}

// checkGrad reports the quantitative grades of each source's CORE: every
// function's grade (declared, or inferred from its body), and the cost
// bounds aara-infer derives
// for its list-recursive functions (a potential in the binomial basis of
// the input's length), with a finding naming why a function has none.
func checkGrad(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"grades": 0, "inferred": 0, "unbounded": 0}}
	eachView(in, &r, "E.GRAD.ELABORATE", func(src Source, v *domains.View) {
		for i := range v.Data.Decls {
			d := &v.Data.Decls[i]
			if d.Kind == "fn" && !strings.Contains(d.Name, "::") && d.Grade.String() != "" {
				r.Metrics["grades"]++
				r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s [%s]", src.Path, d.Name, d.Grade))
			}
		}
		eqs := types.Equations(v)
		if len(eqs) == 0 {
			return
		}
		bounds, unbounded, err := types.Infer(eqs)
		if r.fail(src, "-", "E.GRAD.AARA", err) {
			return
		}
		for _, f := range sortedKeys(bounds) {
			r.Metrics["inferred"]++
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s costs ≤ %s", src.Path, f, binomialText(bounds[f])))
		}
		for _, f := range sortedKeys(unbounded) {
			r.Metrics["unbounded"]++
			d := v.Decl(f)
			r.Findings = append(r.Findings, finding(src.Path, f, "W.GRAD.UNBOUNDED", "no polynomial cost bound: "+unbounded[f], SourceSpan(src.Path, src.Data, d.Span)))
		}
	})
	return r, domainExitCode(r)
}

// binomialText renders Σ cᵢ·C(n, i).
func binomialText(cs []int64) string {
	var parts []string
	for i, c := range cs {
		switch {
		case c == 0:
		case i == 0:
			parts = append(parts, fmt.Sprint(c))
		default:
			parts = append(parts, fmt.Sprintf("%d·C(n,%d)", c, i))
		}
	}
	if len(parts) == 0 {
		return "0"
	}
	return strings.Join(parts, " + ")
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// countOf is a report's count field.
func countOf(v any) int {
	switch n := v.(type) {
	case uint64:
		return int(n)
	case int:
		return n
	}
	return 0
}
