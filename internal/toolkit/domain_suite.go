package toolkit

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/verify"
	"hilang/pkg/manifest"
)

// foundationalSuites are the suites every source runs through, before the
// specialized domain tools in domainTools: parse (concrete syntax and
// analysis), check (elaboration and the CORE kernel: types, proofs, QTT
// multiplicities, effect rows, grades, termination), codegen (native code
// for every program) and validation (the embedded manifest of that code).
var foundationalSuites = []string{"parse", "check", "codegen", "validation"}

// domainSuiteResult is one suite's outcome: pass, fail, or skip when
// nothing in the sources is in the suite's scope (the evidence says why).
type domainSuiteResult struct {
	Section  string `json:"section"`
	Name     string `json:"name"`
	Status   string `json:"status"`
	Evidence string `json:"evidence"`
	Hash     string `json:"hash"`
}

func domainSuiteHash(name, evidence string) string {
	h := hash.From(map[string]any{"suite": name, "evidence": evidence})
	return hex.EncodeToString(h[:])[:16]
}

// runFoundationalSuites runs the foundational suites over srcs, in
// foundationalSuites order. A program whose entry performs a user effect
// no handler handles has no native code by the language's definition
// (E.UNHANDLED): codegen lists it as such; every other codegen failure
// fails the suite.
func runFoundationalSuites(srcs []Source, opt compiler.Options) []domainSuiteResult {
	results := make([]domainSuiteResult, 0, len(foundationalSuites))
	add := func(name, status, evidence string) {
		results = append(results, domainSuiteResult{Name: name, Status: status, Evidence: evidence, Hash: domainSuiteHash(name, evidence)})
	}
	compile := func(s Source, emit string) ([]byte, compiler.Report, error) {
		o := opt
		o.Emit, o.Explain, o.SourcePath = emit, false, s.Path
		return compiler.Compile(s.Data, o)
	}

	var failures []string
	for _, s := range srcs {
		if _, diags, err := AnalyzeSource(s, opt.ModulePath); err != nil {
			failures = append(failures, s.Path+": "+err.Error())
		} else if i := slices.IndexFunc(diags, func(d Diagnostic) bool { return d.Severity == "error" }); i >= 0 {
			failures = append(failures, s.Path+": "+diags[i].Code+": "+diags[i].Message)
		}
	}
	add(suiteOutcome("parse", len(srcs), "sources analyzed", failures))

	failures = nil
	obligations := 0
	for _, s := range srcs {
		_, rep, err := compile(s, "check")
		if err != nil {
			failures = append(failures, s.Path+": "+errString(err))
			continue
		}
		obligations += rep.Obligations
	}
	add(suiteOutcome("check", len(srcs), fmt.Sprintf("sources kernel-checked, %d obligations", obligations), failures))

	type artifact struct {
		path string
		data []byte
	}
	var arts []artifact
	var notNative []string
	failures = nil
	programs := 0
	roots, err := programRoots(srcs, opt.ModulePath)
	if err != nil {
		add("codegen", "fail", err.Error())
		add("validation", "skip", "no executable to verify")
		return results
	}
	for _, s := range roots {
		if !verify.IsProgram(s.Data) {
			continue
		}
		programs++
		out, _, err := compile(s, "elf")
		var unhandled *core.UnhandledError
		switch {
		case err == nil:
			arts = append(arts, artifact{s.Path, out})
		case errors.As(err, &unhandled):
			notNative = append(notNative, s.Path)
		default:
			failures = append(failures, s.Path+": "+errString(err))
		}
	}
	name, status, evidence := suiteOutcome("codegen", len(arts), "native executables", failures)
	if len(notNative) > 0 {
		evidence += fmt.Sprintf("; %d programs with unhandled user effects have no native code (E.UNHANDLED): %s", len(notNative), strings.Join(notNative, ", "))
	}
	if programs == 0 {
		status, evidence = "skip", "no source has an entry"
	}
	add(name, status, evidence)

	failures = nil
	checks := 0
	for _, a := range arts {
		_, vrep := manifest.VerifyArtifactWithOptions(a.data, manifest.VerifyOptions{})
		if !vrep.Valid {
			failures = append(failures, a.path+": "+strings.Join(vrep.Failures, "; "))
		}
		checks += len(vrep.Checks)
	}
	name, status, evidence = suiteOutcome("validation", len(arts), fmt.Sprintf("manifests verified, %d checks", checks), failures)
	if len(arts) == 0 {
		status, evidence = "skip", "codegen produced no executable"
	}
	add(name, status, evidence)
	return results
}

// suiteOutcome is a suite's status and evidence: a pass over n inputs
// (what names them) unless there are failures.
func suiteOutcome(name string, n int, what string, failures []string) (string, string, string) {
	if len(failures) > 0 {
		return name, "fail", strings.Join(failures, "; ")
	}
	return name, "pass", fmt.Sprintf("%d %s", n, what)
}

// domainToolOutcome is a domain tool's suite status: it fails when the
// tool exits non-zero, and it passes only when the tool measured
// something (a nonzero metric, evidence or an artifact); a tool that
// found nothing in its scope is skipped, saying so.
func domainToolOutcome(tool string, rpt domainReport, code int) (string, string) {
	var measured []string
	for k, v := range rpt.Metrics {
		if v != 0 {
			measured = append(measured, fmt.Sprintf("%s=%d", k, v))
		}
	}
	slices.Sort(measured)
	if len(rpt.Evidence) > 0 {
		measured = append(measured, fmt.Sprintf("evidence=%d", len(rpt.Evidence)))
	}
	if len(rpt.Artifacts) > 0 {
		measured = append(measured, fmt.Sprintf("artifacts=%d", len(rpt.Artifacts)))
	}
	switch {
	case code != ExitOK:
		var errs []string
		for _, f := range rpt.Findings {
			if f.Severity == "error" {
				errs = append(errs, f.Code+": "+f.Message)
			}
		}
		return "fail", fmt.Sprintf("%s exited %d: %s", tool, code, strings.Join(errs, "; "))
	case len(measured) == 0:
		return "skip", "nothing in the sources is in " + tool + "'s scope (every metric is zero)"
	}
	return "pass", strings.Join(measured, " ")
}

// runDomainSuites runs the foundational suites and then every domain
// tool's suite, returning deterministic records for a build manifest.
func runDomainSuites(ctx *Context, srcs []Source, opt compiler.Options) []domainSuiteResult {
	results := runFoundationalSuites(srcs, opt)
	analyzedSources := make([]Source, 0, len(srcs))
	analyzedInfos := make([]SourceInfo, 0, len(srcs))
	for _, s := range srcs {
		info, diags, err := AnalyzeSource(s, opt.ModulePath)
		if err == nil && !slices.ContainsFunc(diags, func(d Diagnostic) bool { return d.Severity == "error" }) {
			analyzedSources = append(analyzedSources, s)
			analyzedInfos = append(analyzedInfos, info)
		}
	}
	target, targetErr := targetOrHost(ctx.Flags.String("target"))
	for _, tool := range domainTools {
		if targetErr != nil {
			evidence := tool.Name + ": " + targetErr.Error()
			results = append(results, domainSuiteResult{Name: tool.Name, Status: "fail", Evidence: evidence, Hash: domainSuiteHash(tool.Name, evidence)})
			continue
		}
		sub := &Context{
			Tool:   tool.Name,
			Flags:  ctx.Flags,
			Stdout: io.Discard,
			Stderr: io.Discard,
			Stdin:  strings.NewReader(""),
			Dir:    ctx.Dir,
		}
		rpt, code := tool.Check(domainInput{
			Ctx: sub, Sources: analyzedSources, Infos: analyzedInfos,
			Options: CompilerOptionsView{
				Target: target, Emit: "check",
				Opt: ctx.Flags.Int("opt"), Solver: ctx.Flags.String("solver"),
			},
		})
		status, evidence := domainToolOutcome(tool.Name, rpt, code)
		results = append(results, domainSuiteResult{Name: tool.Name, Status: status, Evidence: evidence, Hash: domainSuiteHash(tool.Name, evidence)})
	}
	for i := range results {
		results[i].Section = fmt.Sprintf("%02d", i+1)
	}
	return results
}
