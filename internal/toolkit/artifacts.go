package toolkit

import (
	"fmt"
	"strings"

	"hilang/internal/compiler"
	"hilang/pkg/manifest"
)

// verifiedArtifact is one source compiled to an artifact whose embedded
// manifest was re-verified. manifest is nil when the source did not
// compile or the manifest could not be decoded; findings say why.
type verifiedArtifact struct {
	source          Source
	manifest        *manifest.Manifest
	report          manifest.Report
	verifiedEntries int
	findings        []domainFinding
}

// verifyArtifacts compiles every source to an ELF for the configured
// target and verifies the certificates of each artifact from its manifest.
// Findings carry codes under prefix (prefix.COMPILE, prefix.VERIFY).
func verifyArtifacts(in domainInput, prefix string) []verifiedArtifact {
	out := make([]verifiedArtifact, 0, len(in.Sources))
	for _, s := range in.Sources {
		a := verifiedArtifact{source: s}
		opt := compiler.Options{
			Target: in.Options.Target, Emit: "elf", Opt: in.Options.Opt, OptSet: true,
			Solver: in.Options.Solver, SourcePath: s.Path,
		}
		if in.Ctx != nil && in.Ctx.Flags != nil {
			opt.ModulePath = in.Ctx.Flags.Strings("module-path")
		}
		elf, rep, err := compiler.Compile(s.Data, opt)
		if err != nil {
			for _, line := range rep.Diagnostics {
				if d := ParseDiagnosticLine(line, prefix+".COMPILE"); d.Severity == "error" {
					a.findings = append(a.findings, errorFinding(s.Path, "-", d.Code, d.Message, d.Span))
				}
			}
			out = append(out, a)
			continue
		}
		m, r := manifest.VerifyArtifact(elf)
		a.report = r
		if m.Raw != nil {
			a.manifest = &m
		}
		for _, check := range r.Checks {
			if strings.HasPrefix(check, "certificate ") {
				a.verifiedEntries++
			}
		}
		for _, f := range r.Failures {
			a.findings = append(a.findings, errorFinding(s.Path, "-", prefix+".VERIFY", f, Span{File: s.Path}))
		}
		out = append(out, a)
	}
	return out
}

// manifestSummary is the text form of a verification report.
func manifestSummary(r manifest.Report) []string {
	lines := make([]string, 0, len(r.Checks)+len(r.Failures))
	for _, c := range r.Checks {
		lines = append(lines, "ok    "+c)
	}
	for _, f := range r.Failures {
		lines = append(lines, "FAIL  "+f)
	}
	return append(lines, fmt.Sprintf("%d check(s), %d failure(s)", len(r.Checks), len(r.Failures)))
}
