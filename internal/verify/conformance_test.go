package verify

import (
	"os"
	"strings"
	"testing"
)

// The live audit is valid and docs/reference/conformance-audit.md is its
// rendering (regenerate with `hitest --suite . --mode conformance --update`).
func TestConformanceAuditIsValidAndSyncedWithDocs(t *testing.T) {
	if testing.Short() {
		t.Skip("the audit runs every probe and its Go tests")
	}
	rep, err := RunConformanceAudit("../..")
	if err != nil {
		t.Fatalf("RunConformanceAudit: %v", err)
	}
	if !rep.Valid {
		t.Fatalf("conformance audit failures: %v", rep.AuditFailures)
	}
	disk, err := os.ReadFile("../../docs/reference/conformance-audit.md")
	if err != nil {
		t.Fatal(err)
	}
	if string(disk) != FormatConformanceMarkdown(rep) {
		t.Fatal("docs/reference/conformance-audit.md is not the live audit: run hitest --suite . --mode conformance --update")
	}
}

func TestConformancePortableEvidence(t *testing.T) {
	rep := ConformanceReport{Valid: true, Entries: []ConformanceEntry{{ID: "A7", Status: StatusConformant, Evidence: "solvers agreed", portableEvidence: "kernel replayed; check local solvers"}}}
	portable := FormatConformanceMarkdown(rep)
	if !strings.Contains(portable, "**partial**") || !strings.Contains(portable, "kernel replayed") || strings.Contains(portable, "solvers agreed") {
		t.Fatal(portable)
	}
	if c := ConformanceCases(rep)[0]; c.Target != "conformant" || c.Detail != "solvers agreed" {
		t.Fatalf("portable rendering changed live evidence: %+v", c)
	}
	rep.Entries[0].Status, rep.Entries[0].Evidence = StatusPartial, "solvers unavailable"
	if FormatConformanceMarkdown(rep) != portable {
		t.Fatal("portable report depends on solver installation")
	}
	rep.Valid = false
	rep.Entries[0].Status, rep.Entries[0].Evidence = StatusFailed, "solver disagreement"
	if got := FormatConformanceMarkdown(rep); !strings.Contains(got, "**failed**") || !strings.Contains(got, "solver disagreement") {
		t.Fatal(got)
	}
}

// Statuses come from evidence: a trap probe reads its exit codes from
// choices.md, choice labels are counted from the document, and the Go
// test runner reports a test that does not exist as not run.
func TestConformanceEvidenceIsMeasured(t *testing.T) {
	codes := trapCodes([]byte("| Code | Trap |\n|---|---|\n| 74 | integer overflow |\n| 76 | division by zero |\n"))
	if codes["integer overflow"] != 74 || codes["division by zero"] != 76 {
		t.Fatalf("trap codes %v", codes)
	}
	dir := t.TempDir()
	if err := os.MkdirAll(dir+"/docs/spec", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dir+"/docs/spec/choices.md", []byte("## C1. A\n## C2. B\n## C2. C\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ev, partial, err := probeChoices(&audit{root: dir})
	if err != nil || ev != "3 choices under 2 labels" || !strings.Contains(partial, "C2 (2 times)") {
		t.Fatalf("choices probe: %q, %q, %v", ev, partial, err)
	}
	results, err := runGoTests("../..", []GoTest{{"internal/verify", "TestParseExpectation"}, {"internal/verify", "TestNoSuchTest"}})
	if err != nil {
		t.Fatal(err)
	}
	if results[GoTest{"internal/verify", "TestParseExpectation"}].action != "pass" {
		t.Fatalf("TestParseExpectation: %+v", results)
	}
	if r := results[GoTest{"internal/verify", "TestNoSuchTest"}]; r.action != "" || !strings.HasPrefix(r.detail, "did not run") {
		t.Fatalf("a missing test: %+v", r)
	}
}
