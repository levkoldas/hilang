package toolkit

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/pim"
	"hilang/internal/domains/qual"
	"hilang/internal/domains/tier"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/passes"
	"hilang/internal/stdlib"
	"hilang/internal/syntax"
	"hilang/pkg/manifest"
)

// domainFinding is one domain-specific verification result.
type domainFinding struct {
	Path     string `json:"path"`
	Decl     string `json:"decl"`
	Code     string `json:"code"`
	Severity string `json:"severity"`
	Message  string `json:"message"`
	Span     Span   `json:"span"`
}

// domainReport is emitted as structured JSON by every specialized tool.
type domainReport struct {
	Tool        string           `json:"tool"`
	Files       int              `json:"files"`
	Decls       int              `json:"decls"`
	Obligations int              `json:"obligations"`
	Findings    []domainFinding  `json:"findings"`
	Metrics     map[string]int   `json:"metrics"`
	Evidence    []string         `json:"evidence"`
	Artifacts   []domainArtifact `json:"artifacts"`
}

type domainArtifact struct {
	Path string `json:"path"`
	Hash string `json:"hash"`
}

type domainInput struct {
	Ctx     *Context
	Sources []Source
	Infos   []SourceInfo
	Options CompilerOptionsView
}

// CompilerOptionsView carries the compile configuration used for verification.
type CompilerOptionsView struct {
	Target string
	Emit   string
	Opt    int
	Solver string
}

type domainTool struct {
	Name    string
	Summary string
	Options []Option
	Check   func(domainInput) (domainReport, int)
}

var domainTools = []domainTool{
	{Name: "hicomponent", Summary: "Verify component/WIT boundaries and export declarations.", Check: checkComponent},
	{Name: "higrad", Summary: "Report CORE grades and the cost bounds AARA infers for list-recursive functions.", Check: checkGrad},
	{Name: "hisem", Summary: "Normalize, bound and symbolically execute functions; test the executable semantics.", Check: checkSem},
	{Name: "hizk", Summary: "Build and verify zero-knowledge statement digests from kernel certificates.", Check: checkZK},
	{Name: "hisync", Summary: "Check task trees, cancellation and deterministic parallelism.", Check: checkSync},
	{Name: "himon", Summary: "Synthesize and check monitors and shields of std::temporal properties.", Check: checkMon},
	{Name: "hiprov", Summary: "Inspect SLSA provenance notes and verify material digests.", Check: checkProv},
	{Name: "himodel", Summary: "Model-check TLA-style specifications written in HILANG.", Check: checkModel},
	{Name: "hisecure", Summary: "Check contextual equivalence, capability boundaries and full abstraction of components.", Check: checkSecure},
	{Name: "hinet", Summary: "Certify std::nn networks: local, global and generative robustness.", Check: checkNet},
	{Name: "hipim", Summary: "Report the host/PIM split of std::pim programs.", Check: checkPIM},
	{Name: "hicert", Summary: "Assemble and verify certification bundles.", Check: checkCert},
	{Name: "hiagent", Summary: "Audit std::agent actions and capabilities, std::bdi agents and std::llm schemas.", Check: checkAgent},
	{Name: "hirepo", Summary: "Build the proof-aware repository graph, lemma index and retrieval; detect import cycles.", Check: checkRepo},
	{Name: "hideploy", Summary: "Place std::edge services on device, fog and cloud with standbys.", Check: checkDeploy},
	{Name: "hiproof", Summary: "Re-check proof states, proposed scripts, certificates and replays with the kernel.", Check: checkProof},
	{Name: "himath", Summary: "Inspect the standard library index and the kernel-verified declaration atoms.", Check: checkMath},
	{Name: "hifed", Summary: "Check std::federated round protocols, aggregation laws and DP budgets.", Check: checkFed},
	{Name: "hiftqc", Summary: "Audit fault-tolerant distributed quantum declarations.", Check: checkFTQC},
	{Name: "hionline", Summary: "Report online-algorithm competitive-ratio grades.", Check: checkOnline},
	{Name: "hilineage", Summary: "Trace artifact lineage from provenance and manifests.", Check: checkLineage},
	{Name: "hicodec", Summary: "Verify codec round-trip laws and declarations.", Check: checkCodec},
	{Name: "hipersistent", Summary: "Audit persistent and bitemporal version contracts.", Check: checkPersistent},
	{Name: "hitee", Summary: "Audit TEE capability and attestation contracts.", Check: checkTEE},
	{Name: "hishader", Summary: "Audit shader targets and effect restrictions.", Check: checkShader},
	{Name: "hiquant", Summary: "Allocate bit widths and prove quantization error and overflow bounds.", Check: checkQuant},
	{Name: "hiparallel", Summary: "Plan and validate pipeline-parallel std::parallel workloads.", Check: checkParallel},
	{Name: "hiwasmfx", Summary: "Report handler representations and the WasmFX lowering.", Check: checkWasmFX},
	{Name: "hirt", Summary: "Prove std::rt mixed-criticality task sets schedulable with their schedule tables.", Check: checkRT},
	{Name: "hirate", Summary: "Check std::rt stream rates, buffers, overflow strategies and clocks.", Check: checkRate},
	{Name: "hiprob", Summary: "Check std::dist models: measures, commutativity, independence, posteriors.", Check: checkProb},
	{Name: "hicgra", Summary: "Map array and matrix shapes onto a deterministic CGRA fabric.", Check: checkCGRA},
	{Name: "hineuro", Summary: "Report neuromorphic neuron/synapse mapping.", Check: checkNeuro},
	{Name: "hiams", Summary: "Audit analog/mixed-signal ODE, event, and clock contracts.", Check: checkAMS},
	{Name: "hidqc", Summary: "Audit distributed quantum protocols and fault models.", Check: checkDQC},
	{Name: "hiproto", Summary: "Check session duality and progress contracts.", Check: checkProto},
	{Name: "hifair", Summary: "Certify std::fair parity and opportunity contracts, audits and pipelines.", Check: checkFair},
	{Name: "hiagentsec", Summary: "Check std::agent control and data flow for prompt injection and target admission.", Check: checkAgentSec},
	{Name: "hitx", Summary: "Check transaction histories against their isolation level.", Check: checkTx},
	{Name: "hisynth", Summary: "Check std::synth problems and synthesize their functions from examples and sketches.", Check: checkSynth},
	{Name: "hishift", Summary: "Certify std::nn distribution-shift risk bounds.", Check: checkShift},
	{Name: "hidistributed", Summary: "Verify sources across multiple target triples.", Check: checkDistributed},
	{Name: "hiparse", Summary: "Dump deterministic tokens and concrete syntax trees as JSON.", Check: checkParse},
	{Name: "hihls", Summary: "Estimate HLS latency and area from loop contracts and grades.", Check: checkHLS},
}

func init() {
	for _, t := range domainTools {
		tool := t
		opts := []Option{
			{Name: "verify", Kind: FlagBool, Default: "true", Help: "compile and verify each source"},
			{Name: "target", Kind: FlagValue, Help: "target triple (default: this machine)"},
			{Name: "target-cpu", Kind: FlagValue, Help: "the exact CPU (default: native)"},
			{Name: "opt", Kind: FlagValue, Default: "0", Help: "optimization level"},
			{Name: "solver", Kind: FlagValue, Default: "z3", Help: "z3|cvc5|both"},
			{Name: "cross", Kind: FlagList, Help: "additional target as triple:cpu, e.g. aarch64-unknown-linux-gnu:armv8.1-a (repeatable)"},
			{Name: "rules-only", Kind: FlagBool, Help: "report findings without compile verification"},
			{Name: "out", Kind: FlagValue, Help: "write the JSON report to a file"},
			{Name: "name", Kind: FlagValue, Help: "filter by declaration name"},
			{Name: "bundle", Kind: FlagValue, Help: "write certification bundle"},
			{Name: "cache", Kind: FlagValue, Default: ".hicache", Help: "CAS/provenance directory"},
			{Name: "dump", Kind: FlagValue, Help: "write parse dump"},
			{Name: "root", Kind: FlagValue, Default: ".", Help: "artifact root"},
		}
		opts = append(opts, tool.Options...)
		Register(Command{
			Name: tool.Name, Summary: tool.Summary, Options: opts,
			Run: func(ctx *Context) Result { return runDomain(ctx, tool) },
		})
	}
}

func runDomain(ctx *Context, tool domainTool) Result {
	srcs, ok := loadOrReport(ctx)
	if !ok {
		return Result{Code: ExitError}
	}
	target, err := targetOrHost(ctx.Flags.String("target"))
	if err != nil {
		ctx.Error("E.TARGET", err.Error())
		return Result{Code: ExitTarget}
	}
	in := domainInput{
		Ctx: ctx, Sources: srcs,
		Options: CompilerOptionsView{
			Target: target, Emit: "check",
			Opt: ctx.Flags.Int("opt"), Solver: ctx.Flags.String("solver"),
		},
	}
	compileOpt := CompilerOptions(ctx.Flags)
	compileOpt.Emit = "check"
	compileOpt.Explain = false
	for _, s := range srcs {
		// AnalyzeSource's diagnostics carry its error; a source that does
		// not analyze is not compiled again to report the same error.
		info, diags, err := AnalyzeSource(s)
		in.Infos = append(in.Infos, info)
		for _, d := range diags {
			ctx.Diag(d)
		}
		if err == nil && !ctx.Flags.Bool("rules-only") && ctx.Flags.Bool("verify") {
			cres, _ := Compile(s, compileOpt)
			for _, d := range cres.Diagnostics {
				ctx.Diag(d)
			}
		}
	}
	rpt, code := tool.Check(in)
	rpt.Tool = tool.Name
	rpt.Files = len(srcs)
	for _, d := range in.Infos {
		rpt.Decls += len(d.Decls)
		rpt.Obligations += d.Obligations
	}
	if rpt.Findings == nil {
		rpt.Findings = []domainFinding{}
	}
	if rpt.Metrics == nil {
		rpt.Metrics = map[string]int{}
	}
	if rpt.Evidence == nil {
		rpt.Evidence = []string{}
	}
	if rpt.Artifacts == nil {
		rpt.Artifacts = []domainArtifact{}
	}
	for _, f := range rpt.Findings {
		sev := f.Severity
		if sev == "" {
			sev = "warning"
		}
		ctx.Diag(NewDiagnostic(sev, f.Code, f.Span, f.Message).WithFact("path", f.Path).WithFact("decl", f.Decl))
	}
	if out := ctx.Flags.String("out"); out != "" {
		b, _ := json.MarshalIndent(rpt, "", "  ")
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			ctx.Error("E.IO.WRITE", err.Error())
			code = ExitError
		} else {
			rpt.Artifacts = append(rpt.Artifacts, domainArtifact{Path: out, Hash: hashBytes(b)})
		}
	}
	lines := []string{fmt.Sprintf("files: %d", rpt.Files), fmt.Sprintf("decls: %d", rpt.Decls),
		fmt.Sprintf("obligations: %d", rpt.Obligations), fmt.Sprintf("findings: %d", len(rpt.Findings))}
	keys := make([]string, 0, len(rpt.Metrics))
	for k := range rpt.Metrics {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		lines = append(lines, fmt.Sprintf("%s: %d", k, rpt.Metrics[k]))
	}
	for _, f := range rpt.Findings {
		lines = append(lines, fmt.Sprintf("%s:%s: %s", f.Path, f.Decl, f.Message))
	}
	return Result{Code: code, Data: rpt, Text: textReport(tool.Name, lines)}
}

func finding(src, decl, code, msg string, span Span) domainFinding {
	return domainFinding{Path: src, Decl: decl, Code: code, Severity: "warning", Message: msg, Span: span}
}

func domainExitCode(r domainReport) int {
	for _, f := range r.Findings {
		if f.Severity == "error" {
			return ExitError
		}
	}
	return ExitOK
}

func errorFinding(src, decl, code, msg string, span Span) domainFinding {
	return domainFinding{Path: src, Decl: decl, Code: code, Severity: "error", Message: msg, Span: span}
}

func hasKind(d DeclInfo, kinds ...string) bool {
	for _, k := range kinds {
		if d.Kind == k {
			return true
		}
	}
	return false
}

func hasContract(d DeclInfo, prefixes ...string) bool {
	for _, c := range d.Contracts {
		for _, p := range prefixes {
			if strings.HasPrefix(c, p) {
				return true
			}
		}
	}
	return false
}

func typeContains(d DeclInfo, names ...string) bool {
	for _, n := range names {
		if strings.Contains(d.Type, n) || strings.Contains(d.Name, n) {
			return true
		}
	}
	return false
}

func numericGrade(s string) int {
	n := 0
	for _, r := range s {
		if r >= '0' && r <= '9' {
			n = n*10 + int(r-'0')
		} else if n > 0 {
			break
		}
	}
	return n
}

func allDecls(in domainInput) []struct {
	Info DeclInfo
	Path string
} {
	var out []struct {
		Info DeclInfo
		Path string
	}
	for i, info := range in.Infos {
		for _, d := range info.Decls {
			out = append(out, struct {
				Info DeclInfo
				Path string
			}{d, in.Sources[i].Path})
		}
	}
	return out
}

// checkComponent verifies that component boundaries are explicit.
func checkComponent(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"components": 0, "boundaries": 0, "features": 0}}
	for _, item := range allDecls(in) {
		d := item.Info
		switch {
		case hasKind(d, "research") && strings.Contains(strings.ToLower(d.Name+d.Path), "component"):
			r.Metrics["components"]++
			if len(in.Infos[0].Imports) == 0 && len(d.Contracts) == 0 {
				r.Findings = append(r.Findings, finding(item.Path, d.Name, "W.COMPONENT.BOUNDARY",
					"component has no explicit import boundary or contract", d.Span))
			} else {
				r.Metrics["boundaries"]++
			}
		case hasKind(d, "feature"):
			r.Metrics["features"]++
			if len(d.Contracts) == 0 {
				r.Findings = append(r.Findings, finding(item.Path, d.Name, "W.COMPONENT.WIT",
					"feature has no WIT-facing contract", d.Span))
			}
		}
	}
	return r, domainExitCode(r)
}

// checkPIM reports, for every std::pim program a source offloads, the
// host/PIM split pim-place computes from the same typed domain view as
// the compiler: the side of each array, the bytes moved and the cost, and
// a finding when no split fits the program's data-movement budget
// (transfer-budget-check) or the split does not translation-validate
// (pim-verify).
func checkPIM(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"programs": 0, "kernels": 0, "inMemory": 0, "movedBytes": 0}}
	eachView(in, &r, "E.PIM.ELABORATE", func(src Source, v *domains.View) {
		progs, err := pim.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PIM.PROGRAM", err))
			return
		}
		for _, g := range progs {
			r.Metrics["programs"]++
			r.Metrics["kernels"] += len(g.Kernels)
			sides, stmts, moved, cost, err := g.Place()
			if err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.PIM.PLACE", err))
				continue
			}
			if err := g.Verify(stmts, moved); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.PIM.VERIFY", err))
			}
			for _, side := range sides {
				if side == "pim" {
					r.Metrics["inMemory"]++
				}
			}
			r.Metrics["movedBytes"] += int(moved)
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s: %s: sides %v, %d bytes moved, cost %d us", src.Path, g.Decl, sides, moved, cost))
		}
	})
	return r, domainExitCode(r)
}

// checkCert assembles a certification bundle from the compiled artifacts
// whose manifests verify: per source, its content address, the manifest's
// address and its translation-validation certificate.
func checkCert(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"artifacts": 0, "certificates": 0, "verified": 0, "failed": 0}}
	sources := []map[string]string{}
	for _, a := range verifyArtifacts(in, "E.CERT") {
		r.Findings = append(r.Findings, a.findings...)
		if a.manifest == nil {
			r.Metrics["failed"]++
			continue
		}
		r.Metrics["artifacts"]++
		r.Metrics["certificates"] += len(a.manifest.Validation.Entries)
		r.Metrics["verified"] += a.verifiedEntries
		r.Metrics["failed"] += len(a.report.Failures)
		if a.report.Valid {
			sources = append(sources, map[string]string{
				"path": a.source.Path, "hash": a.source.Hash.String(),
				"manifest":               hash.Bytes(a.manifest.Raw).String(),
				"translation_validation": a.manifest.TranslationValidation.String(),
			})
		}
	}
	qualified := certQualification(in, &r)
	manifest, err := stdlib.ManifestHash()
	if err != nil {
		r.Findings = append(r.Findings, errorFinding("-", "-", "E.STDLIB", err.Error(), Span{}))
	}
	bundle := map[string]any{
		"schema": "hilang.certification-bundle", "version": 1, "toolchain": compiler.Version,
		"stdlib": manifest.String(), "sources": sources, "qualification": qualified,
		"target": in.Options.Target,
	}
	bundle["digest"] = hash.From(bundle).String()
	code := ExitOK
	if r.Metrics["failed"] > 0 {
		code = ExitError
	}
	if in.Ctx != nil && in.Ctx.Flags != nil && code == ExitOK {
		if out := in.Ctx.Flags.String("bundle"); out != "" {
			b, err := json.MarshalIndent(bundle, "", "  ")
			if err != nil {
				r.Findings = append(r.Findings, errorFinding(out, "-", "E.CERT.BUNDLE", err.Error(), Span{}))
				return r, ExitInternal
			}
			if err := writeFileAtomic(out, append(b, '\n'), 0o644); err != nil {
				r.Findings = append(r.Findings, errorFinding(out, "-", "E.CERT.BUNDLE", err.Error(), Span{}))
				return r, ExitInternal
			}
			r.Artifacts = append(r.Artifacts, domainArtifact{Path: out, Hash: hashBytes(b)})
		}
	}
	return r, code
}

// stdlibInvariantFindings checks a standard library index: every
// declaration is named, typed and content-addressed (its hash the one
// recomputed from the checked sources, expected), once; every law states
// its proposition; and the manifest is the expected one.
func stdlibInvariantFindings(lib StdlibReport, expectedManifest string, expected map[string]string) []domainFinding {
	var out []domainFinding
	seen := map[string]bool{}
	for _, d := range lib.Declarations {
		isLaw := d.Kind == "theorem" || d.Kind == "lemma" || d.Kind == "law"
		if d.Name == "" || d.Kind == "" || d.Signature == "" || isLaw && d.Law == "" {
			out = append(out, errorFinding(d.Name, d.Law, "E.MATH.FIELD",
				"standard-library declaration has an empty field", Span{}))
		}
		if seen[d.Name] {
			out = append(out, errorFinding(d.Name, d.Law, "E.MATH.DUPLICATE",
				"duplicate standard-library declaration", Span{}))
		}
		seen[d.Name] = true
		if want, ok := expected[d.Name]; !ok || want != d.Hash {
			out = append(out, errorFinding(d.Name, d.Law, "E.MATH.HASH",
				"standard-library declaration hash does not match its checked source", Span{}))
		}
	}
	if expectedManifest != "" && lib.Manifest != expectedManifest {
		out = append(out, errorFinding("-", "-", "E.MATH.MANIFEST",
			"standard-library manifest does not match declarations", Span{}))
	}
	return out
}

// checkZK verifies the certificates of each compiled artifact: every
// statement is one certificate of an artifact's chain, re-checked from the
// embedded manifest by the independent checkers (manifest.VerifyArtifact),
// and the artifact's statement digest is its translation-validation
// certificate.
func checkZK(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"artifacts": 0, "statements": 0, "verified": 0, "failed": 0}}
	for _, a := range verifyArtifacts(in, "E.ZK") {
		r.Findings = append(r.Findings, a.findings...)
		if a.manifest == nil {
			r.Metrics["failed"]++
			continue
		}
		r.Metrics["artifacts"]++
		r.Metrics["statements"] += len(a.manifest.Validation.Entries)
		r.Metrics["verified"] += a.verifiedEntries
		r.Metrics["failed"] += len(a.report.Failures)
		if a.report.Valid {
			r.Evidence = append(r.Evidence, a.source.Path+"="+a.manifest.TranslationValidation.String())
		}
	}
	code := ExitOK
	if r.Metrics["failed"] > 0 {
		code = ExitError
	}
	return r, code
}

func checkProv(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"notes": 0, "materials": 0, "verified": 0, "mismatched": 0}}
	cache := in.Ctx.Flags.String("cache")
	if cache == "" {
		cache = ".hicache"
	}
	dir := filepath.Join(cache, "provenance")
	entries, err := os.ReadDir(dir)
	if err != nil {
		r.Findings = append(r.Findings, finding(cache, "-", "I.PROV.NONE",
			"no provenance notes in cache", Span{}))
		return r, domainExitCode(r)
	}
	root := in.Ctx.Dir
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var st manifest.Statement
		if err := json.Unmarshal(data, &st); err != nil {
			r.Metrics["mismatched"]++
			r.Findings = append(r.Findings, errorFinding(e.Name(), "-", "E.PROV.DECODE", err.Error(), Span{}))
			continue
		}
		r.Metrics["notes"]++
		r.Metrics["materials"] += len(st.Predicate.BuildDefinition.ResolvedDependencies)
		if err := manifest.CheckStatement(&st); err != nil {
			r.Metrics["mismatched"]++
			r.Findings = append(r.Findings, errorFinding(e.Name(), "-", "E.PROV.INVALID", err.Error(), Span{}))
			continue
		}
		// A subject present in the workspace must be the attested bytes.
		for _, subj := range st.Subject {
			data, err := os.ReadFile(filepath.Join(root, subj.Name))
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				r.Findings = append(r.Findings, errorFinding(subj.Name, "-", "E.PROV.IO", err.Error(), Span{}))
				r.Metrics["mismatched"]++
				continue
			}
			if hash.Bytes(data).String() == subj.Digest[manifest.DigestAlgorithm] {
				r.Metrics["verified"]++
			} else {
				r.Metrics["mismatched"]++
				r.Findings = append(r.Findings, errorFinding(subj.Name, "-", "E.PROV.MISMATCH",
					"workspace file differs from the attested output", Span{}))
			}
		}
		r.Evidence = append(r.Evidence, e.Name())
	}
	return r, domainExitCode(r)
}

func coreQubitLinearityFindings(srcs []Source) (int, []domainFinding) {
	total := 0
	var out []domainFinding
	for _, s := range srcs {
		module, err := core.Elaborate(s.Data, s.Hash)
		if err != nil {
			out = append(out, errorFinding(s.Path, "-", "E.FTQC.ELABORATE", err.Error(), Span{}))
			continue
		}
		data, err := core.Decode(module)
		if err != nil {
			out = append(out, errorFinding(s.Path, "-", "E.FTQC.DECODE", err.Error(), Span{}))
			continue
		}
		for _, d := range data.Decls {
			for _, b := range d.Params {
				if b == nil || b.Type == nil || !strings.Contains(b.Type.String(), "Qubit") {
					continue
				}
				total++
				if b.Mult != ir.Linear {
					out = append(out, errorFinding(s.Path, d.Name, "E.FTQC.QTT",
						fmt.Sprintf("qubit parameter %s is not linear", b.Name), Span{}))
				}
			}
		}
	}
	return total, out
}

func checkLineage(in domainInput) (domainReport, int) {
	sourceEdges, sourceFindings := sourceImportFindings(in)
	r := domainReport{
		Metrics:  map[string]int{"artifacts": 0, "edges": 0, "roots": 0, "sourceEdges": sourceEdges, "cycles": 0},
		Findings: sourceFindings,
	}
	for _, f := range sourceFindings {
		if strings.Contains(f.Code, "CYCLE") {
			r.Metrics["cycles"]++
		}
	}
	root := in.Ctx.Flags.String("root")
	if root == "" {
		root = in.Ctx.Dir
	}
	_ = filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if !strings.HasSuffix(path, ".manifest.json") && !strings.HasSuffix(path, ".json") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		var m map[string]any
		if json.Unmarshal(data, &m) != nil {
			return nil
		}
		if _, ok := m["subject"]; ok {
			r.Metrics["artifacts"]++
			if files, ok := m["sources"].([]any); ok {
				r.Metrics["edges"] += len(files)
			}
			r.Evidence = append(r.Evidence, path)
		}
		return nil
	})
	for i, info := range in.Infos {
		for _, imp := range info.Imports {
			r.Metrics["roots"]++
			r.Evidence = append(r.Evidence, in.Sources[i].Path+" -> "+imp)
		}
	}
	return r, domainExitCode(r)
}

func sourceImportFindings(in domainInput) (int, []domainFinding) {
	byModule := make(map[string]int)
	for i, info := range in.Infos {
		if info.Module != "" {
			byModule[info.Module] = i
		}
	}
	edges := make([][]int, len(in.Infos))
	total := 0
	var out []domainFinding
	for i, info := range in.Infos {
		path := "-"
		if i < len(in.Sources) {
			path = in.Sources[i].Path
		}
		for _, imp := range info.Imports {
			total++
			j, ok := byModule[imp]
			if !ok {
				out = append(out, finding(path, info.Module, "W.LINEAGE.UNRESOLVED",
					"import has no source module in this run", Span{}))
				continue
			}
			if i == j {
				out = append(out, errorFinding(path, info.Module, "E.LINEAGE.CYCLE",
					"module imports itself", Span{}))
				continue
			}
			edges[i] = append(edges[i], j)
		}
	}
	const white, gray, black = 0, 1, 2
	state := make([]int, len(in.Infos))
	var dfs func(int) bool
	dfs = func(i int) bool {
		state[i] = gray
		for _, j := range edges[i] {
			if state[j] == gray {
				return true
			}
			if state[j] == white && dfs(j) {
				return true
			}
		}
		state[i] = black
		return false
	}
	reported := make(map[int]bool)
	for i := range in.Infos {
		if state[i] != white {
			continue
		}
		if dfs(i) {
			for j := range state {
				if state[j] == gray && !reported[j] {
					reported[j] = true
					path := "-"
					if j < len(in.Sources) {
						path = in.Sources[j].Path
					}
					out = append(out, errorFinding(path, in.Infos[j].Module, "E.LINEAGE.CYCLE",
						"module participates in an import cycle", Span{}))
				}
			}
		}
	}
	return total, out
}

func checkCGRA(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"arrays": 0, "tiles": 0, "pes": 0, "schedules": 0, "ii": 0, "ops": 0}}
	for _, src := range in.Sources {
		lines, ii, count, active, err := simulateCGRASchedule(string(src.Data))
		if err != nil {
			r.Findings = append(r.Findings, errorFinding(src.Path, "cgra", "E.CGRA.SCHED", err.Error(), Span{}))
			continue
		}
		if !active {
			continue
		}
		r.Metrics["schedules"]++
		r.Metrics["ii"] += ii
		r.Metrics["ops"] += count
		r.Evidence = append(r.Evidence, cgraEvidence(src.Path, lines))
	}
	for _, item := range allDecls(in) {
		if !typeContains(item.Info, "Array", "Matrix", "SparseTensor") {
			continue
		}
		r.Metrics["arrays"]++
		size := max(1, numericGrade(item.Info.Grade))
		tiles := (size + 31) / 32
		r.Metrics["tiles"] += tiles
		r.Metrics["pes"] += tiles * 32
		r.Evidence = append(r.Evidence, item.Info.Name+": "+fmt.Sprint(tiles)+" tiles")
	}
	return r, domainExitCode(r)
}

func checkDistributed(in domainInput) (domainReport, int) {
	targets := in.Ctx.Flags.Strings("cross")
	if len(targets) == 0 {
		targets = []string{in.Options.Target}
	}
	r := domainReport{Metrics: map[string]int{"targets": len(targets), "verified": 0, "failed": 0}}
	opt := CompilerOptions(in.Ctx.Flags)
	opt.Emit = "obj"
	for _, s := range in.Sources {
		for _, tr := range targets {
			o := opt
			triple, cpu, named := strings.Cut(tr, ":")
			o.Target = triple
			if named {
				o.TargetCPU = cpu
			}
			cres, err := Compile(s, o)
			for _, d := range cres.Diagnostics {
				in.Ctx.Diag(d)
			}
			if err == nil {
				r.Metrics["verified"]++
				r.Evidence = append(r.Evidence, s.Path+"@"+tr+"="+cres.ManifestHash.String()[:12])
			} else {
				r.Metrics["failed"]++
				r.Findings = append(r.Findings, errorFinding(s.Path, tr, "E.DISTRIBUTED.VERIFY",
					err.Error(), Span{}))
			}
		}
	}
	code := ExitOK
	if r.Metrics["failed"] > 0 {
		code = ExitError
	}
	return r, code
}

type parseDump struct {
	Path   string       `json:"path"`
	Module string       `json:"module"`
	Hash   string       `json:"hash"`
	Tokens []parseToken `json:"tokens"`
	Decls  []DeclInfo   `json:"decls"`
}

type parseToken struct {
	Kind   string `json:"kind"`
	Text   string `json:"text"`
	Line   int    `json:"line"`
	Column int    `json:"column"`
}

func checkParse(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"tokens": 0, "decls": 0, "invalidTokens": 0, "roundtrips": 0}}
	dumps := []parseDump{}
	for i, s := range in.Sources {
		// Parse reports the lexical errors too; Lex only supplies the dump.
		toks, _ := syntax.Lex(s.Data, s.Hash)
		dump := parseDump{Path: s.Path, Module: in.Infos[i].Module, Hash: s.Hash.String(),
			Tokens: []parseToken{}, Decls: in.Infos[i].Decls}
		for _, t := range toks {
			if t.Kind == syntax.TokEOF {
				continue
			}
			dump.Tokens = append(dump.Tokens, parseToken{
				Kind: t.Kind.String(), Text: t.Text, Line: t.Line, Column: t.Column,
			})
			if t.Kind == syntax.TokInvalid {
				r.Metrics["invalidTokens"]++
			}
		}
		file, parseErr := syntax.Parse(s.Data, s.Hash)
		if parseErr != nil {
			for _, e := range syntax.Errors(parseErr) {
				f := errorFinding(s.Path, "-", "E.PARSE", e.Message, SourceSpan(s.Path, s.Data, e.Span))
				if len(e.Expected) > 0 {
					f.Message += " (expected " + strings.Join(e.Expected, ", ") + ")"
				}
				r.Findings = append(r.Findings, f)
			}
			continue
		}
		formatted, fmtErr := syntax.Format(file)
		if fmtErr != nil {
			r.Findings = append(r.Findings, errorFinding(s.Path, "-", "E.PARSE.FORMAT",
				fmtErr.Error(), Span{}))
			continue
		}
		// The formatting must reparse to the same tree and be a fixed point.
		second, reErr := syntax.Parse(formatted, s.Hash)
		if reErr != nil {
			r.Findings = append(r.Findings, errorFinding(s.Path, "-", "E.PARSE.ROUNDTRIP",
				reErr.Error(), Span{}))
			continue
		}
		if diff := syntax.TreeDiff(file, second); diff != "" {
			r.Findings = append(r.Findings, errorFinding(s.Path, "-", "E.PARSE.ROUNDTRIP",
				"formatting changed the syntax tree: "+diff, Span{}))
			continue
		}
		if again, err := syntax.Format(second); err != nil || !bytes.Equal(again, formatted) {
			r.Findings = append(r.Findings, errorFinding(s.Path, "-", "E.PARSE.ROUNDTRIP",
				"formatting is not idempotent", Span{}))
			continue
		}
		r.Metrics["roundtrips"]++
		r.Metrics["tokens"] += len(dump.Tokens)
		r.Metrics["decls"] += len(dump.Decls)
		dumps = append(dumps, dump)
	}
	if in.Ctx != nil && in.Ctx.Flags != nil {
		if out := in.Ctx.Flags.String("dump"); out != "" {
			b, _ := json.MarshalIndent(dumps, "", "  ")
			if err := os.WriteFile(out, append(b, '\n'), 0o644); err == nil {
				r.Artifacts = append(r.Artifacts, domainArtifact{Path: out, Hash: hashBytes(b)})
			}
		}
	}
	return r, domainExitCode(r)
}

func checkHLS(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"loops": 0, "pipelined": 0, "cycles": 0, "area": 0}}
	for i, s := range in.Sources {
		lines := strings.Split(string(s.Data), "\n")
		for n, line := range lines {
			trimmed := strings.TrimSpace(line)
			if !strings.HasPrefix(trimmed, "for ") && !strings.HasPrefix(trimmed, "while ") {
				continue
			}
			r.Metrics["loops"]++
			cost := 1
			for _, d := range in.Infos[i].Decls {
				if d.Span.Lo <= uint32(n+1) && uint32(n+1) <= d.Span.Hi {
					cost = max(1, numericGrade(d.Grade))
					if hasContract(d, "pipeline", "unroll") {
						r.Metrics["pipelined"]++
						cost /= 2
					}
				}
			}
			r.Metrics["cycles"] += cost
			r.Metrics["area"] += cost * 8
			r.Evidence = append(r.Evidence, fmt.Sprintf("%s:%d: %d cycles", s.Path, n+1, cost))
		}
	}
	return r, domainExitCode(r)
}

// passCount is used by certification tools that need the authoritative
// pass registry count without constructing a new registry.
func passCount() int {
	r, err := passes.NewRegistry()
	if err != nil {
		return 0
	}
	return r.Len()
}

// certQualification adds the tool-qualification and memory-tiering
// evidence of the sources to a certification bundle, read from the same
// typed domain view as the compiler's passes: per std Qual program its
// tool confidence levels (tool-error-analysis) and the head of its
// hash-chained evidence, verified like cert-check; per Tier program its
// placement, held to its budget (tier-budget-check). A failed check
// counts as a failed certificate. Sources that do not elaborate are left
// to the artifact verification, which reports them.
func certQualification(in domainInput, r *domainReport) []map[string]any {
	var out []map[string]any
	fail := func(src Source, decl, code string, err error) {
		r.Metrics["failed"]++
		r.Findings = append(r.Findings, domainFindingOf(src, decl, code, err))
	}
	for _, src := range in.Sources {
		v, err := typedView(src)
		if err != nil {
			continue
		}
		quals, err := qual.Extract(v)
		if err != nil {
			fail(src, "-", "E.CERT.QUAL", err)
		}
		for _, g := range quals {
			tcl, err := g.TCL()
			if err != nil {
				fail(src, g.Decl, "E.CERT.QUAL", err)
				continue
			}
			chain, err := g.Evidence()
			if err == nil {
				err = g.CheckBundle(chain)
			}
			if err != nil {
				fail(src, g.Decl, "E.CERT.QUAL", err)
				continue
			}
			head := ""
			if len(chain) > 0 {
				head = chain[len(chain)-1].Hash
			}
			out = append(out, map[string]any{"path": src.Path, "program": g.Decl, "tcl": tcl, "evidence": len(chain), "head": head})
		}
		tiers, err := tier.Extract(v)
		if err != nil {
			fail(src, "-", "E.CERT.TIER", err)
		}
		for _, g := range tiers {
			placement, latency, err := g.Place()
			if err == nil {
				_, err = g.CheckBudget()
			}
			if err != nil {
				fail(src, g.Decl, "E.CERT.TIER", err)
				continue
			}
			out = append(out, map[string]any{"path": src.Path, "program": g.Decl, "placement": placement, "latency_ns": latency})
		}
	}
	return out
}
