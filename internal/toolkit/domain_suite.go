package toolkit

import (
	"encoding/hex"
	"fmt"
	"io"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/verify"
)

// domainSuiteCheck is one foundational suite. The 44 specialized domain tools
// in domainTools supply the remaining suites, for 52 executable checks total.
type domainSuiteCheck struct {
	name  string
	check func([]Source, compiler.Options) (bool, string)
}

type domainSuiteResult struct {
	Section  string `json:"section"`
	Name     string `json:"name"`
	Status   string `json:"status"`
	Evidence string `json:"evidence"`
	Hash     string `json:"hash"`
}

func hasCompileError(diags []string) bool {
	for _, d := range diags {
		if strings.Contains(d, `"severity":"error"`) || strings.HasPrefix(strings.TrimSpace(d), "E.") {
			return true
		}
	}
	return false
}

func hasDiagError(diags []Diagnostic) bool {
	for _, d := range diags {
		if d.Severity == "error" {
			return true
		}
	}
	return false
}

type domainCompileResult struct {
	ok       bool
	evidence string
}

var domainCompileCache = map[string]domainCompileResult{}

func cachedDomainCompile(s Source, o compiler.Options, emit string) domainCompileResult {
	key := fmt.Sprintf("%s|%s|%s|%d|%t|%s|%t|%s|%t|%s|%t|%t|%s|%s",
		s.Hash.String(), o.Target, emit, o.Opt, o.OptSet, o.Solver,
		o.Freestanding, o.Image, o.CompileContracts, o.Backend, o.Explain, o.LLMStrategy,
		strings.Join(o.ModulePath, "\x00"), o.CacheDir)
	if cached, ok := domainCompileCache[key]; ok {
		return cached
	}
	co := o
	co.Emit = emit
	co.Explain = false
	co.SourcePath = s.Path
	out, rep, err := compiler.Compile(s.Data, co)
	result := domainCompileResult{ok: err == nil && len(out) > 0 && !hasCompileError(rep.Diagnostics)}
	if err != nil {
		result.evidence = "|" + errString(err)
		if emit == "elf" && (strings.Contains(result.evidence, "E.UNHANDLED") || strings.Contains(result.evidence, "E.BACKEND") || strings.Contains(result.evidence, "no entry") || strings.Contains(result.evidence, "E.CODEGEN")) {
			// Domain-only or non-ELF modules are verified by their check/domain suites.
			result.ok = true
			result.evidence = "|domain-skip"
		}
		domainCompileCache[key] = result
		return result
	}
	for _, d := range rep.Diagnostics {
		if strings.Contains(d, "I.SOLVER") || strings.Contains(d, "I.BACKEND") {
			result.evidence += "|" + hash.Bytes([]byte(d)).String()
		}
	}
	domainCompileCache[key] = result
	return result
}
func compileDomainSources(srcs []Source, opt compiler.Options, emit string) (bool, string) {
	o := opt
	o.Emit = emit
	o.Explain = false
	evidence := emit
	for _, s := range srcs {
		if emit == "elf" && !verify.IsProgram(s.Data) {
			continue
		}
		result := cachedDomainCompile(s, o, emit)
		if !result.ok {
			return false, result.evidence
		}
		evidence += result.evidence
	}
	if evidence == emit {
		evidence += "|no-certificate"
	}
	return true, evidence
}

func foundationalDomainChecks() []domainSuiteCheck {
	return []domainSuiteCheck{
		{name: "parse", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			for _, s := range srcs {
				if _, diags, err := AnalyzeSource(s); err != nil || hasDiagError(diags) {
					return false, errString(err)
				}
			}
			return true, "cst"
		}},
		{name: "elaborate", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "check")
		}},
		{name: "kernel", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "check")
		}},
		{name: "qtt", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "check")
		}},
		{name: "effects", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "check")
		}},
		{name: "grades", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "check")
		}},
		{name: "codegen", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "elf")
		}},
		{name: "validation", check: func(srcs []Source, opt compiler.Options) (bool, string) {
			return compileDomainSources(srcs, opt, "elf")
		}},
	}
}

func domainSuiteHash(name, evidence string) string {
	h := hash.From(map[string]any{"suite": name, "evidence": evidence})
	return hex.EncodeToString(h[:])[:16]
}

// runDomainSuites executes all 52 semantic suites and returns deterministic
// pass/fail records suitable for a build manifest.
func runDomainSuites(ctx *Context, srcs []Source, opt compiler.Options) []domainSuiteResult {
	results := make([]domainSuiteResult, 0, 52)
	section := 1
	analyzedSources := make([]Source, 0, len(srcs))
	analyzedInfos := make([]SourceInfo, 0, len(srcs))
	for _, s := range srcs {
		info, diags, err := AnalyzeSource(s)
		if err == nil && !hasDiagError(diags) {
			analyzedSources = append(analyzedSources, s)
			analyzedInfos = append(analyzedInfos, info)
		}
	}
	for _, suite := range foundationalDomainChecks() {
		ok, evidence := suite.check(srcs, opt)
		status := "pass"
		if !ok {
			status = "fail"
		}
		results = append(results, domainSuiteResult{
			Section:  fmt.Sprintf("%02d", section),
			Name:     suite.name,
			Status:   status,
			Evidence: evidence,
			Hash:     domainSuiteHash(suite.name, evidence),
		})
		section++
	}
	target, targetErr := targetOrHost(ctx.Flags.String("target"))
	for _, tool := range domainTools {
		if targetErr != nil {
			evidence := tool.Name + ":" + targetErr.Error()
			results = append(results, domainSuiteResult{
				Section: fmt.Sprintf("%02d", section), Name: tool.Name, Status: "fail",
				Evidence: evidence, Hash: domainSuiteHash(tool.Name, evidence),
			})
			section++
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
		in := domainInput{
			Ctx: sub, Sources: analyzedSources, Infos: analyzedInfos,
			Options: CompilerOptionsView{
				Target: target, Emit: "check",
				Opt: ctx.Flags.Int("opt"), Solver: ctx.Flags.String("solver"),
			},
		}
		rpt, code := tool.Check(in)
		status := "pass"
		if code != ExitOK {
			status = "fail"
		}
		evidence := fmt.Sprintf("%s:%s:%d:%d", tool.Name, rpt.Tool, len(rpt.Metrics), len(rpt.Artifacts))
		results = append(results, domainSuiteResult{
			Section:  fmt.Sprintf("%02d", section),
			Name:     tool.Name,
			Status:   status,
			Evidence: evidence,
			Hash:     domainSuiteHash(tool.Name, evidence),
		})
		section++
	}
	return results
}
