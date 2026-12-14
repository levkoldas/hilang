package verify

import (
	"os"
	"strings"
	"testing"
)

func TestConformanceAuditIsValidAndSyncedWithDocs(t *testing.T) {
	rep, err := RunConformanceAudit("../..")
	if err != nil {
		t.Fatalf("RunConformanceAudit: %v", err)
	}
	if !rep.Valid {
		t.Fatalf("conformance audit failures: %v", rep.AuditFailures)
	}
	if rep.TotalPasses != 530 {
		t.Fatalf("total passes = %d, want 530", rep.TotalPasses)
	}
	if rep.ToolCount != 55 {
		t.Fatalf("tool count = %d, want 55", rep.ToolCount)
	}
	md := FormatConformanceMarkdown(rep)
	if !strings.Contains(md, "# HILANG Conformance Audit") || !strings.Contains(md, "excluded_by_scope") {
		t.Fatalf("malformed conformance markdown")
	}
	// Verify docs/reference/conformance-audit.md exists and matches the live audit report.
	disk, err := os.ReadFile("../../docs/reference/conformance-audit.md")
	if err != nil {
		t.Fatalf("missing docs/reference/conformance-audit.md: %v", err)
	}
	if string(disk) != md {
		t.Fatalf("docs/reference/conformance-audit.md is out of date with live RunConformanceAudit output")
	}
	t.Logf("Conformance audit verified: %d entries (%v), kernel=%d LOC (core=%d LOC), passes=%d, tools=%d",
		len(rep.Entries), rep.Summary, rep.KernelCoreLOC, rep.CoreTotalLOC, rep.TotalPasses, rep.ToolCount)
}
