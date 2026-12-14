// Command gen regenerates internal/passes/passes.json from docs/spec/implementation.md
// (docs/spec/specification.md Appendix A) and docs/reference/pass-classification.md from
// the registry. It fails unless the extracted inventory has the audited
// 20 frontend + 510 mid-end passes, and the document's own audit row
// agrees, so a documentation edit cannot silently change the registry.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"

	"hilang/internal/passes"
)

var (
	frontAuditRE = regexp.MustCompile(`(?m)^\|\s*Frontend passes\s*\|\s*(\d+)`)
	midAuditRE   = regexp.MustCompile(`(?m)^\|\s*Mid-end passes\s*\|\s*(\d+)`)
)

func main() {
	root, err := repoRoot()
	if err != nil {
		fail(err)
	}
	doc, err := os.ReadFile(filepath.Join(root, "docs", "spec", "implementation.md"))
	if err != nil {
		fail(err)
	}
	specs, err := passes.ExtractSpecs(doc)
	if err != nil {
		fail(err)
	}
	if err := checkCounts(doc, specs); err != nil {
		fail(err)
	}
	data, err := passes.CanonicalJSON(specs)
	if err != nil {
		fail(err)
	}
	if err := os.WriteFile(filepath.Join(root, "internal", "passes", "passes.json"), data, 0o644); err != nil {
		fail(err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "reference", "pass-classification.md"), passes.Classification(specs), 0o644); err != nil {
		fail(err)
	}
	fmt.Printf("generated passes.json (%d passes) and docs/reference/pass-classification.md\n", len(specs))
}

// checkCounts requires 20 frontend and 510 mid-end rows, as Appendix A
// and the document's audit table state.
func checkCounts(doc []byte, specs []passes.Spec) error {
	var front, mid int
	for _, s := range specs {
		if s.Phase == "frontend" {
			front++
		} else {
			mid++
		}
	}
	for _, c := range []struct {
		re   *regexp.Regexp
		got  int
		want int
		what string
	}{{frontAuditRE, front, passes.FrontendCount, "frontend"}, {midAuditRE, mid, passes.MidendCount, "mid-end"}} {
		m := c.re.FindSubmatch(doc)
		if m == nil {
			return fmt.Errorf("docs/spec/implementation.md has no %s pass count", c.what)
		}
		audited, err := strconv.Atoi(string(m[1]))
		if err != nil {
			return err
		}
		if c.got != c.want || audited != c.want {
			return fmt.Errorf("%s passes: extracted %d, audited %d, Appendix A requires %d", c.what, c.got, audited, c.want)
		}
	}
	return nil
}

func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found above the working directory")
		}
		dir = parent
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "gen:", err)
	os.Exit(1)
}
