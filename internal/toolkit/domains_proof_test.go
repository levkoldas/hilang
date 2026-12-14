package toolkit

import "testing"

// hiproof, himath, hisem, hisecure, hisynth, hirepo and higrad read the
// typed testdata the §16.11, §22.6, §28.4, §31.3 and §48.2 passes read:
// accepted programs give their models' metrics, rejected ones a finding
// at the source span.
func TestProofDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string // a rejected program, with an error finding expected
		code   string
	}{
		{checkProof, "lemmas.hi", "replayed", 3, "reject/proof_vacuous.hi", "E.PROOF.TAINT"},
		{checkProof, "lemmas.hi", "proposals", 1, "reject/proof_proposal.hi", "E.PROOF.PROPOSAL"},
		{checkMath, "lemmas.hi", "atoms", 4, "", ""},
		{checkSem, "semantics.hi", "paths", 3, "", ""},
		{checkSem, "semantics.hi", "oracleRuns", 3, "", ""},
		{checkSecure, "secure.hi", "contextRuns", 21, "reject/secure_equiv.hi", "E.SECURE.EQUIV"},
		{checkSynth, "synth.hi", "synthesized", 3, "reject/synth_grammar.hi", "E.SYNTH.GRAMMAR"},
		{checkRepo, "switch_repo.hi", "lemmas", 4, "", ""},
		{checkGrad, "typelevel.hi", "inferred", 3, "", ""},
	} {
		r, code := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.file)}})
		if code != 0 || r.Metrics[tc.metric] != tc.want {
			t.Fatalf("%s: exit %d, %s = %d (want %d), findings %v", tc.file, code, tc.metric, r.Metrics[tc.metric], tc.want, r.Findings)
		}
		if tc.reject == "" {
			continue
		}
		bad, code := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.reject)}})
		if code == 0 || len(bad.Findings) == 0 || bad.Findings[0].Code != tc.code || bad.Findings[0].Span.Line == 0 {
			t.Fatalf("%s: exit %d, findings %v", tc.reject, code, bad.Findings)
		}
	}
}

// higrad names why a list-recursive function has no cost bound: typelevel's
// rev appends to its own result, whose length the analysis does not know.
func TestGradReportsUnboundedFunctions(t *testing.T) {
	r, _ := checkGrad(domainInput{Sources: []Source{testdataSource(t, "typelevel.hi")}})
	if r.Metrics["unbounded"] != 1 || len(r.Findings) != 1 || r.Findings[0].Decl != "rev" || r.Findings[0].Code != "W.GRAD.UNBOUNDED" {
		t.Fatalf("metrics %v, findings %v", r.Metrics, r.Findings)
	}
}

// hirepo still rejects an import cycle between the sources.
func TestRepoRejectsImportCycle(t *testing.T) {
	in := domainInput{
		Sources: []Source{{Path: "a.hi"}, {Path: "b.hi"}},
		Infos: []SourceInfo{
			{Module: "example::a", Imports: []string{"example::b"}},
			{Module: "example::b", Imports: []string{"example::a"}},
		},
	}
	r, code := checkRepo(in)
	if code == 0 || r.Metrics["cycles"] == 0 {
		t.Fatalf("exit %d, metrics %v", code, r.Metrics)
	}
}
