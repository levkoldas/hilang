package verify

import (
	"bufio"
	"bytes"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/passes"
	"hilang/internal/syntax"
	"hilang/pkg/manifest"
	"hilang/std"
)

// ConformanceStatus is a requirement's audited status.
type ConformanceStatus string

const (
	// StatusConformant: every probe and Go test of the requirement passed.
	StatusConformant ConformanceStatus = "conformant"
	// StatusPartial: everything that ran passed, but part of the
	// requirement could not be established (the evidence says which).
	StatusPartial ConformanceStatus = "partial"
	// StatusFailed: a probe or a Go test failed or did not run.
	StatusFailed ConformanceStatus = "failed"
	// StatusExcludedByScope: excluded from the audit's claims by a scope
	// directive; its probe and tests still run and must pass.
	StatusExcludedByScope ConformanceStatus = "excluded_by_scope"
)

// GoTest names a top-level Go test of a package (its directory relative
// to the module root).
type GoTest struct{ Package, Name string }

func (t GoTest) String() string { return t.Package + "." + t.Name }

// ConformanceEntry is one normative requirement: its implementation, the
// Go tests the audit ran for it, and the evidence the audit measured.
type ConformanceEntry struct {
	ID               string            `json:"id"`
	SpecRef          string            `json:"spec_ref"`
	Requirement      string            `json:"requirement"`
	Status           ConformanceStatus `json:"status"`
	Implementation   []string          `json:"implementation"`
	Tests            []string          `json:"tests"`
	Evidence         string            `json:"evidence"`
	portableEvidence string
}

// ConformanceReport is the conformance audit of a repository.
type ConformanceReport struct {
	Version       string         `json:"version"`
	TotalPasses   int            `json:"total_passes"`
	PassBreakdown map[string]int `json:"pass_breakdown"`
	NonePasses    []string       `json:"none_passes"`
	ToolCount     int            `json:"tool_count"`
	StdModules    int            `json:"std_modules"`
	CoreTotalLOC  int            `json:"core_total_loc"`
	// The trusted base of §8.1 (tcb.go): its lines, the files and
	// packages they lie in, and its uses of forbidden packages.
	KernelLOC       int                `json:"kernel_loc"`
	KernelFiles     int                `json:"kernel_files"`
	KernelPackages  int                `json:"kernel_packages"`
	KernelForbidden []string           `json:"kernel_forbidden,omitempty"`
	Entries         []ConformanceEntry `json:"entries"`
	Summary         map[string]int     `json:"summary"`
	AuditFailures   []string           `json:"audit_failures,omitempty"`
	Valid           bool               `json:"valid"`
}

func countLines(path string) (int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	n := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		n++
	}
	return n, sc.Err()
}

// requirement is an audited requirement: a probe that measures it
// directly and the Go tests that exercise it.
type requirement struct {
	id, specRef, text string
	impl              []string
	tests             []GoTest
	// excluded is the scope directive that excludes the requirement.
	excluded string
	// probe returns the measured evidence and, when part of the
	// requirement could not be established, what (partial).
	probe           func(*audit) (evidence, partial string, err error)
	hostProbe       func(*audit) (evidence, partial string, err error)
	hostRequirement string
	// isolated: the probe varies process-wide state (GOMAXPROCS, the
	// environment), so it runs alone, before the others run concurrently.
	isolated bool
}

// audit holds the evidence the probes share, each computed once.
type audit struct {
	root string
	rep  *ConformanceReport

	kernelOnce sync.Once
	kernel     []Case
	kernelErr  error

	rejectOnce sync.Once
	reject     []Case
	rejectErr  error

	strictOnce sync.Once
	strict     map[string][]byte
	strictErr  error
}

// opt is the compilation the probes use: the kernel replays every
// certificate, independent of the solvers installed here.
func (a *audit) opt() compiler.Options { return compiler.Options{Solver: "kernel"} }

func (a *audit) path(rel string) string { return filepath.Join(a.root, rel) }

func (a *audit) program(rel string) (Program, error) {
	src, err := os.ReadFile(a.path(rel))
	if err != nil {
		return Program{}, err
	}
	return Program{Path: a.path(rel), Src: src, Opt: a.opt()}, nil
}

// kernelCorpus is the kernel accept/reject corpus run (testdata/kernel).
func (a *audit) kernelCorpus() ([]Case, error) {
	a.kernelOnce.Do(func() {
		a.kernel, a.kernelErr = Kernel(a.path("testdata/kernel"), a.opt())
		if a.kernelErr == nil {
			a.kernelErr = failedCases(a.kernel)
		}
	})
	return a.kernel, a.kernelErr
}

// rejectCorpus is the reject suite run: testdata/reject and the testdata
// sources declaring their rejection beside the programs they mirror.
func (a *audit) rejectCorpus() ([]Case, error) {
	a.rejectOnce.Do(func() {
		var fixtures []Program
		for _, dir := range []string{"testdata/reject", "testdata"} {
			paths, err := filepath.Glob(a.path(dir + "/*.hi"))
			if err != nil {
				a.rejectErr = err
				return
			}
			for _, p := range paths {
				f, err := a.program(filepath.Join(dir, filepath.Base(p)))
				if err != nil {
					a.rejectErr = err
					return
				}
				if dir == "testdata/reject" || DeclaresRejection(f.Src) {
					fixtures = append(fixtures, f)
				}
			}
		}
		if len(fixtures) == 0 {
			a.rejectErr = errors.New("testdata has no reject fixture")
			return
		}
		a.reject = RejectSuite(fixtures)
		a.rejectErr = failedCases(a.reject)
	})
	return a.reject, a.rejectErr
}

// failedCases is an error naming every failed case.
func failedCases(cases []Case) error {
	var failed []string
	for _, c := range cases {
		if c.Status != "pass" {
			failed = append(failed, fmt.Sprintf("%s: %s: %s", filepath.Base(c.Name), c.Status, c.Detail))
		}
	}
	if len(failed) > 0 {
		return fmt.Errorf("%d of %d cases did not pass: %s", len(failed), len(cases), strings.Join(failed, "; "))
	}
	return nil
}

// kernelRejects is the evidence that the kernel corpus rejects every
// fixture whose name has one of prefixes with its declared diagnostic.
func (a *audit) kernelRejects(what string, prefixes ...string) (string, error) {
	cases, err := a.kernelCorpus()
	if err != nil {
		return "", err
	}
	var names []string
	for _, c := range cases {
		base := strings.TrimSuffix(filepath.Base(c.Name), ".hi")
		if c.Target == "reject" && slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(base, p) }) {
			names = append(names, base)
		}
	}
	if len(names) == 0 {
		return "", fmt.Errorf("testdata/kernel/reject has no %s fixture (%s*)", what, strings.Join(prefixes, "*, "))
	}
	return fmt.Sprintf("%d %s fixtures (%s) rejected by the kernel with their declared diagnostics", len(names), what, strings.Join(names, ", ")), nil
}

// strictTargets are the targets of the strict build probe and the
// program each builds.
var strictTargets = []struct{ triple, cpu, program string }{
	{"x86_64-unknown-linux-gnu", "x86-64", "testdata/fact.hi"},
	{"x86_64-unknown-none-elf", "x86-64", "testdata/fact.hi"},
	{"aarch64-unknown-linux-gnu", "armv8-a", "testdata/fact.hi"},
	{"riscv64-unknown-linux-gnu", "rv64gc", "testdata/fact.hi"},
	{"wasm32-wasi", "", "testdata/fact.hi"},
	{"wasm64-wasi", "", "testdata/fact.hi"},
	{"bpfel-unknown-none", "", "testdata/operators.hi"},
}

// strictArtifacts builds every strictTargets program --strict and
// verifies its manifest strictly.
func (a *audit) strictArtifacts() (map[string][]byte, error) {
	a.strictOnce.Do(func() {
		a.strict = map[string][]byte{}
		// A program's builds for every target share its front end.
		programs := map[string]Program{}
		for _, t := range strictTargets {
			p, ok := programs[t.program]
			if !ok {
				q, err := a.program(t.program)
				if err != nil {
					a.strictErr = err
					return
				}
				p = q.Shared()
				programs[t.program] = p
			}
			o := p.Opt
			o.Target, o.TargetCPU, o.Emit, o.Strict, o.SourcePath = t.triple, t.cpu, "elf", true, p.Path
			art, rep, err := p.compile(o)
			if err != nil {
				a.strictErr = fmt.Errorf("strict build of %s for %s: %w: %s", t.program, t.triple, err, firstError(rep.Diagnostics))
				return
			}
			if _, vrep := manifest.VerifyArtifactWithOptions(art, manifest.VerifyOptions{Strict: true}); !vrep.Valid {
				a.strictErr = fmt.Errorf("strict manifest verification of %s for %s: %s", t.program, t.triple, strings.Join(vrep.Failures, "; "))
				return
			}
			a.strict[t.triple] = art
		}
	})
	return a.strict, a.strictErr
}

// requirements is the audited mapping of the specification's normative
// requirements.
var requirements = []requirement{
	{
		id: "A1", specRef: "specification.md §0.5 A1, §1, §7.1",
		text:  "Agent-first explicitness: unambiguous syntax, structured diagnostics",
		impl:  []string{"internal/syntax/lexer.go", "internal/syntax/parser.go", "internal/syntax/formatter.go", "internal/compiler/diagspan.go"},
		tests: []GoTest{{"internal/syntax", "TestFormatRoundTripsLayoutForms"}, {"internal/syntax", "TestParseRecoversAndReportsEveryError"}},
		probe: probeExplicitness,
	},
	{
		id: "A2", specRef: "specification.md §0.5 A2, §1.2, §2.3",
		text:  "Total by default: termination metrics checked, divergence declared as the div effect",
		impl:  []string{"internal/core/termination.go", "internal/core/termsearch.go", "internal/core/elaborator.go"},
		tests: []GoTest{{"internal/core", "TestTerminationNeedsAWellFoundedMeasure"}},
		probe: func(a *audit) (string, string, error) {
			ev, err := a.kernelRejects("termination and divergence", "termination_", "effect_div_")
			return ev, "", err
		},
	},
	{
		id: "A3", specRef: "specification.md §0.5 A3, §6, choices.md C1/C2",
		text:  "No undefined behavior: static exclusion or a defined trap exit code (hi_trap)",
		impl:  []string{"internal/core/vcgen.go", "internal/backend/overflow.go", "internal/backend/encode.go"},
		probe: probeTraps,
	},
	{
		id: "A4", specRef: "specification.md §0.5 A4, §2.1, §3.2",
		text:  "Proof irrelevance and erasure: multiplicity-0 terms have no runtime representation",
		impl:  []string{"internal/core/qtt.go", "internal/core/midend.go", "internal/passes/registry.go"},
		tests: []GoTest{{"internal/passes", "TestErasureIsKernelReadmittedAndTamperFails"}},
		probe: func(a *audit) (string, string, error) {
			ev, err := a.kernelRejects("erasure-misuse", "erased_")
			return ev, "", err
		},
	},
	{
		id: "A5", specRef: "specification.md §0.5 A5, §1.3, §2.3",
		text:  "Quantitative type theory: multiplicities 0/1/ω checked on every binder",
		impl:  []string{"internal/core/qtt.go", "internal/core/typecheck.go"},
		tests: []GoTest{{"internal/core", "TestCountUsesBranchAndShadowAware"}, {"internal/core", "TestLinearHandlerArgumentUsedTwiceIsRejected"}},
		probe: func(a *audit) (string, string, error) {
			ev, err := a.kernelRejects("linearity", "linear_", "capability_")
			return ev, "", err
		},
	},
	{
		id: "A6", specRef: "specification.md §0.5 A6, §1.3, §2.7",
		text:  "Algebraic effects with rows: declared rows, user handlers, native and Wasm lowering",
		impl:  []string{"internal/core/effects.go", "internal/domains/fx/fx.go", "internal/backend/build.go"},
		tests: []GoTest{{"internal/compiler", "TestEffectHandlersRunOnHostAndWasm"}, {"internal/core", "TestEffectRowsAreEnforced"}},
		probe: func(a *audit) (string, string, error) {
			ev, err := a.kernelRejects("effect-row escape", "effect_")
			return ev, "", err
		},
	},
	{
		id: "A7", specRef: "specification.md §0.5 A7, §2.5, §8.2",
		text:            "Refinements plus kernel proofs: SMT, dual solvers and the kernel's recheck",
		impl:            []string{"internal/core/refinement.go", "internal/core/prover.go", "internal/solver/solver.go", "internal/compiler/solvers.go"},
		tests:           []GoTest{{"internal/core", "TestUnsoundRefinementsRejected"}, {"internal/core", "TestKernelRejectsForgedPayloads"}},
		probe:           probeRefinements,
		hostProbe:       probeDualSolvers,
		hostRequirement: "dual-solver cross-check with z3 and cvc5",
	},
	{
		id: "A8", specRef: "specification.md §0.5 A8, §2.6, §4.5",
		text:  "Grades first-class: declared cost grades checked against execution",
		impl:  []string{"internal/core/typecheck.go", "internal/verify/cost.go"},
		tests: []GoTest{{"internal/verify", "TestCostAgainstDeclaredGrade"}},
		probe: func(a *audit) (string, string, error) {
			p, err := a.program("testdata/cost.hi")
			if err != nil {
				return "", "", err
			}
			cases := Cost(p)
			if err := failedCases(cases); err != nil {
				return "", "", err
			}
			return fmt.Sprintf("testdata/cost.hi: %d declared cost grades hold on the interpreter's block counts", len(cases)), "", nil
		},
	},
	{
		id: "A9", specRef: "specification.md §0.5 A9, §4.3, §4.4",
		text: "Contracts reach the backend: preconditions and ranges remove checks only with proof",
		impl: []string{"internal/core/midend.go", "internal/backend/ranges.go"},
		tests: []GoTest{
			{"internal/core", "TestBCEAndLifetimePlaceProduceArrayGetLastUnchecked"}, {"internal/core", "TestContractSpecializeIncludesArithChecks"},
			{"internal/backend", "TestRangesClaimProvesLoopIncrement"}, {"internal/backend", "TestRangesClaimRejectsUnprovedRewrites"},
		},
	},
	{
		id: "A10", specRef: "specification.md §0.5 A10, §2.11, §4.3",
		text:  "Effects are the mod/ref summary: rows govern fusion and memory SSA",
		impl:  []string{"internal/core/midend.go", "internal/backend/memssa.go"},
		tests: []GoTest{{"internal/core", "TestEffectFuseDoesNotCrossFuseDistinctEffects"}, {"internal/backend", "TestMemSSAOffsetsBeyondDepth16"}},
	},
	{
		id: "A11", specRef: "specification.md §0.5 A11, §4.1, §7.4, §8.5",
		text:     "Hermetic content-addressed builds: byte-identical across parallelism, environment and path",
		impl:     []string{"internal/hash/hash.go", "internal/cbor/cbor.go", "internal/verify/repro.go"},
		tests:    []GoTest{{"internal/verify", "TestByteIdentical"}},
		probe:    probeRepro,
		isolated: true,
	},
	{
		id: "A12", specRef: "specification.md §0.5 A12, §5.4, §12.4",
		text:  "Verifiable artifacts: embedded manifest with proof chain and pass log",
		impl:  []string{"pkg/manifest/manifest.go", "pkg/manifest/verify.go", "internal/codegen/codegen.go"},
		tests: []GoTest{{"pkg/manifest", "TestVerifyArtifactRejectsATamperedCertificate"}},
		probe: func(a *audit) (string, string, error) {
			arts, err := a.strictArtifacts()
			if err != nil {
				return "", "", err
			}
			return fmt.Sprintf("--strict builds verify their embedded manifests strictly on %s", strings.Join(strictTriples(arts), ", ")), "", nil
		},
	},
	{
		id: "A13", specRef: "specification.md §0.5 A13, §3.4, §6",
		text: "No GC, no RC: no collector or reference-count symbols, no Wasm GC types",
		impl: []string{"pkg/manifest/verify.go", "internal/backend/regions.go", "internal/backend/reclaim.go"},
		probe: func(a *audit) (string, string, error) {
			arts, err := a.strictArtifacts()
			if err != nil {
				return "", "", err
			}
			for _, triple := range strictTriples(arts) {
				if _, vrep := manifest.VerifyArtifact(arts[triple]); !slices.Contains(vrep.Checks, "no-gc-rc") {
					return "", "", fmt.Errorf("%s: the no-gc-rc check did not pass: %s", triple, strings.Join(vrep.Failures, "; "))
				}
			}
			return fmt.Sprintf("the no-gc-rc artifact check passes on %s", strings.Join(strictTriples(arts), ", ")), "", nil
		},
	},
	{
		id: "A14", specRef: "specification.md §0.5 A14, §4.4, §5.1, §5.4, §6",
		text:  "One exact machine: static executables with no interpreter, dynamic section or libc",
		impl:  []string{"internal/backend/cpu.go", "internal/codegen/elf.go", "pkg/manifest/verify.go"},
		probe: probeStatic,
	},
	{
		id: "A15", specRef: "specification.md §0.5 A15, §4.4",
		text:  "The binary over the compiler: --opt defaults to 4; analyses converge within explicit budgets",
		impl:  []string{"internal/backend/budget.go", "internal/backend/api.go", "internal/backend/inline_plan.go"},
		tests: []GoTest{{"internal/backend", "TestInlinePlannerSolvesIndependentEdgesExactly"}, {"internal/backend", "TestDeepLetChainLowersIteratively"}},
		probe: probeDefaultOpt,
	},
	{
		id: "SEC-4.3-4.4", specRef: "specification.md §4.3-§4.4, Appendix A",
		text:  "Pass inventory and classification; domain checks reject what they must",
		impl:  []string{"internal/passes/registry.go", "internal/passes/passes.json", "docs/reference/pass-classification.md"},
		tests: []GoTest{{"internal/passes", "TestInventoryMatchesDocument"}, {"internal/passes", "TestRegistryOrderFollowsDependencies"}},
		probe: func(a *audit) (string, string, error) {
			cases, err := a.rejectCorpus()
			if err != nil {
				return "", "", err
			}
			if m := passes.MechanismOf("cf-protect"); m != passes.Backend {
				return "", "", fmt.Errorf("cf-protect is a %s pass, not a backend pass", m)
			}
			return fmt.Sprintf("%d passes registered %v, cf-protect a backend pass, without a mechanism: %v; %d reject fixtures rejected with their declared diagnostics",
				a.rep.TotalPasses, a.rep.PassBreakdown, a.rep.NonePasses, len(cases)), "", nil
		},
	},
	{
		id: "SEC-5-X86", specRef: "specification.md §5.1-§5.5",
		text: "x86-64 Linux and freestanding, Wasm32/64, eBPF and LLVM paths execute alike",
		impl: []string{"internal/backend/encode.go", "internal/backend/encode_wasm_isa.go", "internal/backend/encode_bpf_isa.go", "internal/codegen/llvm.go"},
		probe: func(a *audit) (string, string, error) {
			p, err := a.program("testdata/operators.hi")
			if err != nil {
				return "", "", err
			}
			cases := append(CrossWithArgs(p, CrossTargets), Differential(p, "custom", "llvm"))
			return targetCases("testdata/operators.hi gives the native outcome", cases)
		},
	},
	{
		id: "SEC-5-ARM-RV", specRef: "specification.md §5.1-§5.5 (ARM64 and RISC-V execution)",
		text: "Native or emulated execution on aarch64 and riscv64",
		impl: []string{"internal/backend/encode_aarch64_isa.go", "internal/backend/encode_riscv_isa.go"},
		tests: []GoTest{{"internal/backend", "TestEncodeArm64Checked"}, {"internal/backend", "TestRiscv64Division"},
			{"internal/compiler", "TestCrossTargetsRunUnderQemu"}},
		probe:           probeArmRiscv,
		hostProbe:       probeArmRiscvExecution,
		hostRequirement: "execution of testdata/operators.hi on AArch64 and RISC-V",
	},
	{
		id: "SEC-7", specRef: "specification.md §7.1-§7.6",
		text:  "Toolchain: every cmd/hi* tool with the shared CLI contract",
		impl:  []string{"internal/toolkit/cli.go", "internal/toolkit/tools_core.go"},
		tests: []GoTest{{"internal/toolkit", "TestHycQuietPrintsErrorsOnly"}},
		probe: probeTools,
	},
	{
		id: "SEC-8.1", specRef: "specification.md §8.1",
		text: "Trusted CORE kernel: the code core.Check reaches, under 10,000 lines, reaching no SMT solver or process execution, rejects what it must",
		impl: []string{"internal/core/validate.go", "internal/verify/tcb.go"},
		tests: []GoTest{
			{"internal/core", "TestBogusProofsRejected"}, {"internal/core", "TestKernelRejectsForgedPayloads"},
			{"internal/verify", "TestKernelTrustedBaseReachesNoSolver"}, {"internal/verify", "TestKernelTrustedBaseFollowsIndirectCalls"},
		},
		probe: func(a *audit) (string, string, error) {
			if len(a.rep.KernelForbidden) > 0 {
				return "", "", fmt.Errorf("the kernel reaches a solver or process execution: %s", strings.Join(a.rep.KernelForbidden, ", "))
			}
			cases, err := a.kernelCorpus()
			if err != nil {
				return "", "", err
			}
			ev := fmt.Sprintf("trusted base: %d lines reachable from core.Check in %d files of %d packages, no solver or process execution reachable (internal/core non-test: %d lines); kernel corpus: %d cases pass",
				a.rep.KernelLOC, a.rep.KernelFiles, a.rep.KernelPackages, a.rep.CoreTotalLOC, len(cases))
			if a.rep.KernelLOC >= kernelLOCLimit {
				return ev, fmt.Sprintf("the trusted base exceeds %d lines", kernelLOCLimit), nil
			}
			return ev, "", nil
		},
	},
	{
		id: "SEC-8.3", specRef: "specification.md §8.3",
		text: "Translation validation: digest-bound claim checkers, tamper-evident artifacts",
		impl: []string{"internal/cert/cert.go", "internal/backend/validation.go", "internal/backend/regalloc_check.go", "pkg/manifest/verify.go"},
		tests: []GoTest{
			{"internal/compiler", "TestDigestBoundClaimCheckersRejectForgedDigests"}, {"internal/compiler", "TestStrictManifestRejectsTamperedWasmCode"},
			{"internal/backend", "TestRegallocCheckCatchesSwap"}, {"internal/backend", "TestReferenceLoweringClaimRejectsAlteredFunction"},
		},
	},
	{
		id: "SEC-8.4-8.6", specRef: "specification.md §8.4, §8.6",
		text: "Test suites: reject fixtures with declared diagnostics, a declared target matrix, semantic suites",
		impl: []string{"internal/verify/reject.go", "internal/verify/cross.go", "internal/toolkit/domain_suite.go"},
		tests: []GoTest{
			{"internal/verify", "TestRejectCorpusDeclaredDiagnostics"}, {"internal/verify", "TestGoldenUpdateThenCompare"},
			{"internal/verify", "TestMetamorphicVariantsAgree"}, {"internal/toolkit", "TestDomainSuiteOutcomes"},
		},
		probe: func(a *audit) (string, string, error) {
			rejects, err := a.rejectCorpus()
			if err != nil {
				return "", "", err
			}
			kernel, err := a.kernelCorpus()
			if err != nil {
				return "", "", err
			}
			declared := 0
			for _, caps := range TargetLimits {
				declared += len(caps)
			}
			return fmt.Sprintf("%d reject and %d kernel corpus cases pass; the target matrix declares %d limits over %d targets",
				len(rejects), len(kernel), declared, len(TargetLimits)), "", nil
		},
	},
	{
		id: "SEC-10-PERF", specRef: "specification.md §10 Phase 8 & 14",
		text: "Per-pass A/B evidence and comparative performance gates",
		impl: []string{"internal/verify/perf.go", "internal/verify/evidence.go", "benchmarks/collatz.hi", "benchmarks/array_reduce.hi", "benchmarks/bitops_hash.hi", "benchmarks/fib_iter.hi", "benchmarks/matmul.hi"},
		probe: func(a *audit) (string, string, error) {
			kernels, err := LoadBenchmarks(a.path("benchmarks"))
			return fmt.Sprintf("%d benchmark kernels", len(kernels)), "", err
		},
		hostProbe:       probePerf,
		hostRequirement: "make test-perf and make test-ab records matching the build and benchmark inputs",
	},
	{
		id: "SEC-10-SELFHOST", specRef: "specification.md §10 Phase 14 (self-hosting)",
		text: "Self-hosting HILANG compiler and bootstrap chain",
		impl: []string{"cmd/hiboot/main.go", "internal/verify/bootstrap.go", "internal/verify/selfhost.go",
			"testdata/bootstrap/hi1/main.hi", "testdata/bootstrap/eval0.hi"},
		tests: []GoTest{{"internal/compiler", "TestEval0AgreesWithGoConstantFolder"}},
		probe: probeSelfHost,
	},
	{
		id: "SEC-11", specRef: "specification.md §11, choices.md",
		text:  "Open choices recorded in docs/spec/choices.md, each under its own label",
		impl:  []string{"docs/spec/choices.md"},
		probe: probeChoices,
	},
	{
		id: "APP-B", specRef: "specification.md Appendix B",
		text:  "Standard library baseline: every std module kernel-checks",
		impl:  []string{"std/prelude.hi", "std/list.hi", "std/io.hi"},
		probe: probeStdlib,
	},
}

// probeExplicitness: formatting is a fixed point on every testdata and
// std source, and every reject fixture fails with exactly the diagnostic
// (code, kernel code, line, message) it declares.
func probeExplicitness(a *audit) (string, string, error) {
	var paths []string
	for _, glob := range []string{"testdata/*.hi", "std/*.hi"} {
		m, err := filepath.Glob(a.path(glob))
		if err != nil {
			return "", "", err
		}
		paths = append(paths, m...)
	}
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			return "", "", err
		}
		once, err := formatSource(src)
		if err != nil {
			return "", "", fmt.Errorf("%s: %w", p, err)
		}
		twice, err := formatSource(once)
		if err != nil {
			return "", "", fmt.Errorf("%s formatted: %w", p, err)
		}
		if !bytes.Equal(once, twice) {
			return "", "", fmt.Errorf("%s: formatting is not a fixed point", p)
		}
	}
	rejects, err := a.rejectCorpus()
	if err != nil {
		return "", "", err
	}
	kernel, err := a.kernelCorpus()
	if err != nil {
		return "", "", err
	}
	declared := len(rejects)
	for _, c := range kernel {
		if c.Target == "reject" {
			declared++
		}
	}
	return fmt.Sprintf("format is a fixed point on %d testdata and std sources; %d reject fixtures fail with the diagnostic they declare (code, kernel code, line, message)", len(paths), declared), "", nil
}

func formatSource(src []byte) ([]byte, error) {
	f, err := syntax.Parse(src, hash.Bytes(src))
	if err != nil {
		return nil, err
	}
	return syntax.Format(f)
}

// trapProbes are programs that reach a trap at run time (argument 5),
// each named by its trap's row in choices.md C2.
var trapProbes = []struct{ trap, src string }{
	{"integer overflow", "module trap::overflow where\n  total fn main (n : Int) : Int = n * 4611686018427387904\n"},
	{"division by zero", "module trap::divzero where\n  fn main (n : Int) : Int = 100 / (n - 5)\n"},
	{"index out of bounds", "module trap::bounds where\n  fn main (n : Int) : Int = array_get (array_new 3 0) n\n"},
}

// trapCodes reads the exit code of every trap in choices.md's C2 table.
func trapCodes(choices []byte) map[string]int {
	codes := map[string]int{}
	row := regexp.MustCompile(`(?m)^\| (\d+) \| ([^|]+) \|$`)
	for _, m := range row.FindAllSubmatch(choices, -1) {
		code, _ := strconv.Atoi(string(m[1]))
		codes[strings.TrimSpace(string(m[2]))] = code
	}
	return codes
}

// probeTraps runs each trap probe natively and requires the exit code
// choices.md C2 defines for its trap.
func probeTraps(a *audit) (string, string, error) {
	choices, err := os.ReadFile(a.path("docs/spec/choices.md"))
	if err != nil {
		return "", "", err
	}
	codes := trapCodes(choices)
	var seen []string
	for _, t := range trapProbes {
		want := -1
		for desc, code := range codes {
			if strings.Contains(desc, t.trap) {
				want = code
			}
		}
		if want < 0 {
			return "", "", fmt.Errorf("choices.md C2 defines no exit code for %s", t.trap)
		}
		p := Program{Path: strings.ReplaceAll(t.trap, " ", "_") + ".hi", Src: []byte(t.src), Opt: a.opt()}
		got, err := p.Native("5")
		if err != nil {
			return "", "", fmt.Errorf("%s probe: %w", t.trap, err)
		}
		if got.Exit != want {
			return "", "", fmt.Errorf("%s probe exited %s, C2 defines %d", t.trap, describe(got), want)
		}
		seen = append(seen, fmt.Sprintf("%s exits %d", t.trap, want))
	}
	return "native runs trap with choices.md C2's codes: " + strings.Join(seen, ", "), "", nil
}

// probeRefinements: a program's refinement obligations are discharged
// with certificates the kernel replays, an unprovable one is rejected,
// and (with z3 and cvc5 installed) the dual-solver cross-check agrees.
func probeRefinements(a *audit) (string, string, error) {
	p, err := a.program("testdata/hi0.hi")
	if err != nil {
		return "", "", err
	}
	host, err := HostTriple()
	if err != nil {
		return "", "", err
	}
	o := p.Opt
	o.Target, o.Emit, o.SourcePath = host, "elf", p.Path
	art, rep, err := compiler.Compile(p.Src, o)
	if err != nil {
		return "", "", fmt.Errorf("%w: %s", err, firstError(rep.Diagnostics))
	}
	if rep.Obligations == 0 {
		return "", "", errors.New("testdata/hi0.hi has no refinement obligation")
	}
	if _, vrep := manifest.VerifyArtifact(art); !vrep.Valid || !slices.Contains(vrep.Checks, "core-kernel") {
		return "", "", fmt.Errorf("the kernel recheck of testdata/hi0.hi's manifest failed: %s", strings.Join(vrep.Failures, "; "))
	}
	rejected, err := a.kernelRejects("unprovable-refinement", "refinement_")
	if err != nil {
		return "", "", err
	}
	ev := fmt.Sprintf("testdata/hi0.hi: %d obligations discharged and the CORE kernel-rechecked from its manifest; %s", rep.Obligations, rejected)
	return ev, "", nil
}

func probeDualSolvers(a *audit) (string, string, error) {
	_, z3 := exec.LookPath("z3")
	_, cvc5 := exec.LookPath("cvc5")
	if z3 != nil || cvc5 != nil {
		return "", "z3 and cvc5 are not both on PATH, so the dual-solver cross-check did not run", nil
	}
	p, err := a.program("testdata/hi0.hi")
	if err != nil {
		return "", "", err
	}
	host, err := HostTriple()
	if err != nil {
		return "", "", err
	}
	if _, err := p.Build(host, func(o *compiler.Options) {
		o.Solver, o.Strict = "both", true
	}); err != nil {
		return "", "", fmt.Errorf("--solver=both --strict: %w", err)
	}
	return "z3 and cvc5 agree on every obligation (--solver=both --strict)", "", nil
}

// probeArmRiscv: the strict aarch64 and riscv64 builds prove every
// function's machine code equal to its MIR and verify strictly, and
// testdata/operators.hi gives the host's outcome on both under qemu-user.
// Without qemu the execution half is not established (partial).
func probeArmRiscv(a *audit) (string, string, error) {
	arts, err := a.strictArtifacts()
	if err != nil {
		return "", "", err
	}
	for _, triple := range armRiscvTargets {
		if len(arts[triple]) == 0 {
			return "", "", fmt.Errorf("missing strict artifact for %s", triple)
		}
	}
	return fmt.Sprintf("testdata/fact.hi builds --strict on %s, every function's machine code proved equal to its MIR, and verifies strictly",
		strings.Join(armRiscvTargets, " and ")), "", nil
}

var armRiscvTargets = []string{"aarch64-unknown-linux-gnu", "riscv64-unknown-linux-gnu"}

func probeArmRiscvExecution(a *audit) (string, string, error) {
	p, err := a.program("testdata/operators.hi")
	if err != nil {
		return "", "", err
	}
	return targetCases("testdata/operators.hi gives the native outcome", CrossWithArgs(p, armRiscvTargets))
}

// probeStatic: the strict x86-64 executables have no program
// interpreter and no dynamic section.
func probeStatic(a *audit) (string, string, error) {
	arts, err := a.strictArtifacts()
	if err != nil {
		return "", "", err
	}
	var checked []string
	for _, triple := range []string{"x86_64-unknown-linux-gnu", "x86_64-unknown-none-elf"} {
		f, err := elf.NewFile(bytes.NewReader(arts[triple]))
		if err != nil {
			return "", "", fmt.Errorf("%s: %w", triple, err)
		}
		for _, p := range f.Progs {
			if p.Type == elf.PT_INTERP || p.Type == elf.PT_DYNAMIC {
				return "", "", fmt.Errorf("%s: the executable has a %s segment", triple, p.Type)
			}
		}
		checked = append(checked, fmt.Sprintf("%s (%s, %d segments)", triple, f.Type, len(f.Progs)))
	}
	return "no PT_INTERP or PT_DYNAMIC segment: " + strings.Join(checked, ", "), "", nil
}

// probeDefaultOpt: a build without --opt is byte-identical to --opt=4.
func probeDefaultOpt(a *audit) (string, string, error) {
	p, err := a.program("testdata/fact.hi")
	if err != nil {
		return "", "", err
	}
	host, err := HostTriple()
	if err != nil {
		return "", "", err
	}
	p = p.Shared()
	o := p.Opt
	o.Target, o.TargetCPU, o.Emit, o.SourcePath = host, baselineCPU[host], "elf", p.Path
	def, rep, err := p.compile(o)
	if err != nil {
		return "", "", fmt.Errorf("%w: %s", err, firstError(rep.Diagnostics))
	}
	o.Opt, o.OptSet = 4, true
	four, rep, err := p.compile(o)
	if err != nil {
		return "", "", fmt.Errorf("--opt=4: %w: %s", err, firstError(rep.Diagnostics))
	}
	if r := ByteIdentical(def, four); !r.OK {
		return "", "", fmt.Errorf("the default build differs from --opt=4: %s", r.Message)
	}
	return "testdata/fact.hi: the default build is byte-identical to --opt=4", "", nil
}

var choiceHeading = regexp.MustCompile(`(?m)^## (C\d+)\. `)

// probeChoices: every choice in choices.md has its own label.
func probeChoices(a *audit) (string, string, error) {
	doc, err := os.ReadFile(a.path("docs/spec/choices.md"))
	if err != nil {
		return "", "", err
	}
	count := map[string]int{}
	var labels []string
	for _, m := range choiceHeading.FindAllSubmatch(doc, -1) {
		l := string(m[1])
		if count[l] == 0 {
			labels = append(labels, l)
		}
		count[l]++
	}
	if len(labels) == 0 {
		return "", "", errors.New("docs/spec/choices.md records no choice (## C<n>. headings)")
	}
	var dups []string
	for _, l := range labels {
		if count[l] > 1 {
			dups = append(dups, fmt.Sprintf("%s (%d times)", l, count[l]))
		}
	}
	ev := fmt.Sprintf("%d choices under %d labels", len(choiceHeading.FindAllIndex(doc, -1)), len(labels))
	if len(dups) > 0 {
		return ev, "labels used more than once: " + strings.Join(dups, ", "), nil
	}
	return ev, "", nil
}

// probeSelfHost builds stage hi1, the front end written in HILANG, with
// this toolchain and holds it to the Go front end on every source of the
// tree. The rest of the compiler is Go, so self-hosting stays partial.
func probeSelfHost(a *audit) (string, string, error) {
	modules, err := filepath.Glob(a.path(filepath.Join(filepath.Dir(FrontEndSource), "*.hi")))
	if err != nil {
		return "", "", err
	}
	lines := 0
	for _, m := range modules {
		n, err := countLines(m)
		if err != nil {
			return "", "", err
		}
		lines += n
	}
	dir, err := os.MkdirTemp("", "hilang-hi1-")
	if err != nil {
		return "", "", err
	}
	defer os.RemoveAll(dir)
	bin := filepath.Join(dir, "hi1")
	if err := BuildFrontEnd(a.root, bin); err != nil {
		return "", "", fmt.Errorf("stage hi1: %w", err)
	}
	suites, err := FrontEndSuites(a.root, dir)
	if err != nil {
		return "", "", err
	}
	reps := make([]FrontEndReport, len(suites))
	for i, s := range suites {
		if reps[i], err = FrontEndDifferential(bin, s.Root, s.Files); err != nil {
			return "", "", fmt.Errorf("stage hi1 departs from the Go front end on the %s: %w", s.Name, err)
		}
	}
	return fmt.Sprintf("stage hi1, the front end written in HILANG (%d modules, %d lines: normalization, lexer, layout, parser, syntax-tree and error encoding), built by this toolchain, writes internal/syntax's output byte for byte on all %d sources of the tree (%d rejected), on %d inputs failing each way the front end fails and on %d truncated sources (%d rejected)",
			len(modules), lines, reps[0].Files, reps[0].Rejected, reps[1].Files, reps[2].Files, reps[2].Rejected),
		"the elaborator, kernel and backend are written in Go, so the compiler does not build itself", nil
}

// probeStdlib: every std module of the tree is the one the compiler
// embeds, elaborates as importers load it, and core.Check admits it in
// this process (a module the library cache supplies is checked in full).
func probeStdlib(a *audit) (string, string, error) {
	paths, err := filepath.Glob(a.path("std/*.hi"))
	if err != nil {
		return "", "", err
	}
	if embedded := std.Modules(); len(embedded) != len(paths) {
		return "", "", fmt.Errorf("the tree has %d std modules, the compiler embeds %d", len(paths), len(embedded))
	}
	errs := make([]error, len(paths))
	var wg sync.WaitGroup
	for i, p := range paths {
		wg.Go(func() {
			mod := std.Prefix + strings.TrimSuffix(filepath.Base(p), ".hi")
			src, err := os.ReadFile(p)
			if err != nil {
				errs[i] = err
				return
			}
			if embedded, ok := std.Source(mod); !ok || !bytes.Equal(embedded, src) {
				errs[i] = fmt.Errorf("%s: the compiler embeds a different source than the tree's", mod)
				return
			}
			m, _, _, err := core.StdModule(mod)
			if err == nil {
				err = core.Check(m)
			}
			if err != nil {
				errs[i] = fmt.Errorf("%s: %w", mod, err)
			}
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return "", "", err
	}
	return fmt.Sprintf("all %d std modules elaborate and the CORE kernel admits them", len(paths)), "", nil
}

// reproPrograms are the representative programs of the reproducibility
// probe: the full matrix over testdata is `make repro`.
var reproPrograms = []string{"testdata/fact.hi", "testdata/operators.hi"}

// probeRepro: each reproPrograms program is byte-identical on every
// cross target across GOMAXPROCS, TZ/LANG and a relocated path.
func probeRepro(a *audit) (string, string, error) {
	var evidence, partial []string
	for _, rel := range reproPrograms {
		p, err := a.program(rel)
		if err != nil {
			return "", "", err
		}
		ev, skipped, err := targetCases(rel+" is byte-identical across GOMAXPROCS, TZ/LANG and a relocated path", ReproMatrix(p, CrossTargets))
		if err != nil {
			return "", "", err
		}
		evidence = append(evidence, ev)
		if skipped != "" {
			partial = append(partial, skipped)
		}
	}
	return strings.Join(evidence, "; "), strings.Join(partial, "; "), nil
}

// probeTools builds every cmd/hi* tool and checks the shared CLI contract
// on each binary: --help prints its usage, --version the compiler
// version, and an unknown flag exits 1.
func probeTools(a *audit) (string, string, error) {
	goTool, err := exec.LookPath("go")
	if err != nil {
		return "", "", err
	}
	tools, err := DiscoverTools(a.root)
	if err != nil {
		return "", "", err
	}
	dir, err := os.MkdirTemp("", "hilang-audit-tools-")
	if err != nil {
		return "", "", err
	}
	defer os.RemoveAll(dir)
	pkgs := make([]string, len(tools))
	for i, t := range tools {
		pkgs[i] = "./cmd/" + t
	}
	build := exec.Command(goTool, append([]string{"build", "-trimpath", "-ldflags=-s -w", "-o", dir + string(filepath.Separator)}, pkgs...)...)
	build.Dir = a.root
	if out, err := build.CombinedOutput(); err != nil {
		return "", "", fmt.Errorf("go build: %w: %s", err, strings.TrimSpace(string(out)))
	}
	errs := make([]error, len(tools))
	var wg sync.WaitGroup
	for i, tool := range tools {
		wg.Go(func() { errs[i] = cliContract(filepath.Join(dir, tool), tool) })
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return "", "", err
	}
	return fmt.Sprintf("all %d cmd/hi* tools build; each prints its usage for --help, %s for --version and exits 1 on an unknown flag", len(tools), compiler.Version), "", nil
}

// cliContract checks the shared CLI contract on the binary of tool.
func cliContract(bin, tool string) error {
	if out, err := exec.Command(bin, "--help").CombinedOutput(); err != nil || !strings.Contains(string(out), tool) {
		return fmt.Errorf("%s --help: %v: %s", tool, err, lastLine(string(out)))
	}
	if out, err := exec.Command(bin, "--version").CombinedOutput(); err != nil || !strings.Contains(string(out), compiler.Version) {
		return fmt.Errorf("%s --version: %v: %s", tool, err, lastLine(string(out)))
	}
	var exit *exec.ExitError
	if err := exec.Command(bin, "--definitely-unknown-flag").Run(); !errors.As(err, &exit) || exit.ExitCode() != 1 {
		return fmt.Errorf("%s with an unknown flag: %v, want exit code 1", tool, err)
	}
	return nil
}

// perfSuites are the recorded benchmark suites of SEC-10-PERF and the
// make targets that record them.
var perfSuites = []struct{ suite, target string }{
	{"perf", "make test-perf"},
	{"ab", "make test-ab"},
}

// probePerf cites the recorded comparative-performance and per-pass A/B
// runs (EvidenceRecord) measured on this exact tree; a missing or stale
// record leaves the requirement partial, a failed one fails it.
func probePerf(a *audit) (string, string, error) {
	inputs, err := TreeInputs(a.root)
	if err != nil {
		return "", "", err
	}
	var evidence []string
	var partial []string
	for _, s := range perfSuites {
		rec, ok, err := readEvidence(a.root, s.suite)
		switch {
		case err != nil:
			return "", "", err
		case !ok:
			partial = append(partial, fmt.Sprintf("no recorded %s run", s.target))
		case rec.Inputs != inputs:
			partial = append(partial, fmt.Sprintf("the recorded %s run measured another tree", s.target))
		case !rec.Passed:
			return "", "", fmt.Errorf("the recorded %s run of this tree failed: %s", s.target, strings.Join(rec.Failed, "; "))
		default:
			evidence = append(evidence, fmt.Sprintf("%s recorded on this tree: %d cases pass, gate %s", s.target, rec.Cases-rec.Skipped, rec.Summary))
			if rec.Skipped > 0 {
				partial = append(partial, fmt.Sprintf("%s skipped %d cases", s.target, rec.Skipped))
			}
		}
	}
	return strings.Join(evidence, "; "), strings.Join(partial, "; "), nil
}

// targetCases is the evidence of per-target cases: every case passes; a
// skipped one (a target without a runner here) makes it partial.
func targetCases(what string, cases []Case) (string, string, error) {
	var passed, skipped []string
	for _, c := range cases {
		switch c.Status {
		case "pass":
			passed = append(passed, c.Target)
		case "skip":
			skipped = append(skipped, c.Target+": "+c.Detail)
		default:
			return "", "", fmt.Errorf("%s [%s]: %s", filepath.Base(c.Name), c.Target, c.Detail)
		}
	}
	ev := fmt.Sprintf("%s on %s", what, strings.Join(passed, ", "))
	if len(skipped) > 0 {
		return ev, "not run: " + strings.Join(skipped, "; "), nil
	}
	return ev, "", nil
}

func strictTriples(arts map[string][]byte) []string {
	var out []string
	for _, t := range strictTargets {
		if _, ok := arts[t.triple]; ok {
			out = append(out, t.triple)
		}
	}
	return out
}

// goTestResult is the outcome of one Go test: pass, fail, skip, or ""
// when it did not run (detail says why).
type goTestResult struct{ action, detail string }

// runGoTests runs tests in the module at root: one `go test -json` per
// package, running exactly the tests named in it, the packages in
// parallel.
func runGoTests(root string, tests []GoTest) (map[GoTest]goTestResult, error) {
	goTool, err := exec.LookPath("go")
	if err != nil {
		return nil, err
	}
	byPkg := map[string][]string{}
	for _, t := range tests {
		if !slices.Contains(byPkg[t.Package], t.Name) {
			byPkg[t.Package] = append(byPkg[t.Package], t.Name)
		}
	}
	results := map[GoTest]goTestResult{}
	var mu sync.Mutex
	var errs []error
	var wg sync.WaitGroup
	for pkg, names := range byPkg {
		wg.Go(func() {
			res, err := runPackageTests(goTool, root, pkg, names)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				errs = append(errs, err)
				return
			}
			maps.Copy(results, res)
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	return results, nil
}

// runPackageTests runs the top-level tests names of package pkg with one
// `go test -json`; a test that did not run says why.
func runPackageTests(goTool, root, pkg string, names []string) (map[GoTest]goTestResult, error) {
	names = slices.Sorted(slices.Values(names))
	cmd := exec.Command(goTool, "test", "-json", "-run", "^("+strings.Join(names, "|")+")$", "./"+pkg)
	cmd.Dir = root
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, runErr := cmd.Output()
	var exit *exec.ExitError
	if runErr != nil && !errors.As(runErr, &exit) {
		return nil, fmt.Errorf("go test ./%s: %w", pkg, runErr)
	}
	results := map[GoTest]goTestResult{}
	var pkgOutput strings.Builder
	for line := range bytes.Lines(out) {
		var ev struct{ Action, Test, Output string }
		if err := json.Unmarshal(line, &ev); err != nil {
			return nil, fmt.Errorf("go test -json ./%s: %q: %w", pkg, line, err)
		}
		switch {
		case ev.Test == "" && ev.Action == "output":
			pkgOutput.WriteString(ev.Output)
		case slices.Contains(names, ev.Test) && slices.Contains([]string{"pass", "fail", "skip"}, ev.Action):
			results[GoTest{pkg, ev.Test}] = goTestResult{action: ev.Action}
		}
	}
	for _, name := range names {
		t := GoTest{pkg, name}
		if _, ok := results[t]; !ok {
			why := strings.TrimSpace(pkgOutput.String())
			if why == "" {
				why = strings.TrimSpace(stderr.String())
			}
			results[t] = goTestResult{detail: "did not run: " + lastLine(why)}
		}
	}
	return results, nil
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return lines[len(lines)-1]
}

// RunConformanceAudit audits the repository at repoRoot against the
// specification: each requirement's status comes from its probe, which
// measures it directly, and its Go tests, which the audit runs; a
// failing or missing probe input, test or referenced file fails the
// requirement and invalidates the audit.
func RunConformanceAudit(repoRoot string) (ConformanceReport, error) {
	absRoot, err := filepath.Abs(repoRoot)
	if err != nil {
		return ConformanceReport{}, err
	}
	rep := ConformanceReport{
		Version:       compiler.Version,
		PassBreakdown: map[string]int{},
		Summary:       map[string]int{},
	}
	for _, name := range passes.AllNames() {
		m := passes.MechanismOf(name)
		rep.PassBreakdown[string(m)]++
		if m == passes.None {
			rep.NonePasses = append(rep.NonePasses, name)
		}
	}
	rep.TotalPasses = len(passes.AllNames())
	slices.Sort(rep.NonePasses)
	tools, err := DiscoverTools(absRoot)
	if err != nil {
		return rep, err
	}
	rep.ToolCount = len(tools)
	std, err := filepath.Glob(filepath.Join(absRoot, "std", "*.hi"))
	if err != nil {
		return rep, err
	}
	rep.StdModules = len(std)
	core, err := filepath.Glob(filepath.Join(absRoot, "internal", "core", "*.go"))
	if err != nil {
		return rep, err
	}
	for _, p := range core {
		if strings.HasSuffix(p, "_test.go") {
			continue
		}
		n, err := countLines(p)
		if err != nil {
			return rep, err
		}
		rep.CoreTotalLOC += n
	}
	tb, err := MeasureKernelTrustedBase(absRoot)
	if err != nil {
		return rep, err
	}
	rep.KernelLOC, rep.KernelFiles, rep.KernelPackages, rep.KernelForbidden = tb.Lines, len(tb.Files), len(tb.Packages), tb.Forbidden

	// The isolated probes run alone first (ReproMatrix varies GOMAXPROCS
	// and the process environment); then the other probes run
	// concurrently, sharing the audit's memoized evidence, while the Go
	// tests run in their own processes.
	a := &audit{root: absRoot, rep: &rep}
	type probed struct {
		evidence, partial string
		err               error
	}
	probes := make([]probed, len(requirements))
	host := make([]probed, len(requirements))
	var all []GoTest
	for i, r := range requirements {
		if r.isolated {
			ev, partial, err := r.probe(a)
			probes[i] = probed{ev, partial, err}
		}
		all = append(all, r.tests...)
	}
	var results map[GoTest]goTestResult
	var testsErr error
	var wg sync.WaitGroup
	wg.Go(func() { results, testsErr = runGoTests(absRoot, all) })
	for i, r := range requirements {
		if r.probe != nil && !r.isolated {
			wg.Go(func() {
				ev, partial, err := r.probe(a)
				probes[i] = probed{ev, partial, err}
				if err == nil && r.hostProbe != nil {
					ev, partial, err := r.hostProbe(a)
					host[i] = probed{ev, partial, err}
				}
			})
		}
	}
	wg.Wait()
	if testsErr != nil {
		return rep, testsErr
	}

	for i, r := range requirements {
		e := ConformanceEntry{ID: r.id, SpecRef: r.specRef, Requirement: r.text, Implementation: r.impl, Tests: []string{}}
		var evidence, failures, partial []string
		if r.excluded != "" {
			evidence = append(evidence, r.excluded)
		}
		if p := probes[i]; p.err != nil {
			failures = append(failures, p.err.Error())
		} else if r.probe != nil {
			evidence = append(evidence, p.evidence)
			if p.partial != "" {
				partial = append(partial, p.partial)
			}
		}
		passed := 0
		for _, t := range r.tests {
			e.Tests = append(e.Tests, t.String())
			switch res := results[t]; res.action {
			case "pass":
				passed++
			case "skip":
				partial = append(partial, t.Name+" skipped")
			case "fail":
				failures = append(failures, t.String()+" failed")
			default:
				failures = append(failures, t.String()+" "+res.detail)
			}
		}
		if len(r.tests) > 0 {
			evidence = append(evidence, fmt.Sprintf("%d of %d Go tests pass", passed, len(r.tests)))
		}
		for _, p := range r.impl {
			if _, err := os.Stat(filepath.Join(absRoot, p)); err != nil {
				failures = append(failures, "missing implementation path "+p)
			}
		}
		if r.hostProbe != nil {
			e.portableEvidence = strings.Join(evidence, "; ") + "; checked on the running host: " + r.hostRequirement + "."
			p := host[i]
			if p.err != nil {
				failures = append(failures, p.err.Error())
			} else {
				if p.evidence != "" {
					evidence = append(evidence, p.evidence)
				}
				if p.partial != "" {
					partial = append(partial, p.partial)
				}
			}
		}
		switch {
		case len(failures) > 0:
			e.Status = StatusFailed
			evidence = append(evidence, "FAILED: "+strings.Join(failures, "; "))
			for _, f := range failures {
				rep.AuditFailures = append(rep.AuditFailures, r.id+": "+f)
			}
		case r.excluded != "":
			e.Status = StatusExcludedByScope
		case len(partial) > 0:
			e.Status = StatusPartial
			evidence = append(evidence, "not established: "+strings.Join(partial, "; "))
		default:
			e.Status = StatusConformant
		}
		e.Evidence = strings.Join(evidence, "; ") + "."
		rep.Summary[string(e.Status)]++
		rep.Entries = append(rep.Entries, e)
	}
	rep.Valid = len(rep.AuditFailures) == 0
	return rep, nil
}

// FormatConformanceMarkdown renders the audit as
// docs/reference/conformance-audit.md.
func FormatConformanceMarkdown(rep ConformanceReport) string {
	entries := slices.Clone(rep.Entries)
	counts := make(map[ConformanceStatus]int)
	for i := range entries {
		e := &entries[i]
		if e.portableEvidence != "" && e.Status != StatusFailed {
			e.Evidence, e.Status = e.portableEvidence, StatusPartial
		}
		counts[e.Status]++
	}
	var b strings.Builder
	b.WriteString("# HILANG Conformance Audit\n\n")
	b.WriteString("> Generated by `internal/verify/conformance.go` (`hitest --suite . --mode conformance --update`). This portable report includes measured probes and the named Go tests. Requirements that also depend on local solvers, emulators or benchmark records remain partial here. Run `hitest --suite . --mode conformance` for their live verdicts and evidence. A failed check fails both reports.\n\n")
	b.WriteString("## Summary\n\n")
	fmt.Fprintf(&b, "- **Compiler version**: `%s`\n", rep.Version)
	fmt.Fprintf(&b, "- **Pass inventory**: `%d` passes (`frontend`: %d, `core`: %d, `domain`: %d, `backend`: %d, `none`: %d — %s)\n",
		rep.TotalPasses, rep.PassBreakdown["frontend"], rep.PassBreakdown["core"], rep.PassBreakdown["domain"], rep.PassBreakdown["backend"], rep.PassBreakdown["none"], formatPaths(rep.NonePasses))
	fmt.Fprintf(&b, "- **Toolchain binaries**: `%d` (`cmd/hi*`)\n", rep.ToolCount)
	fmt.Fprintf(&b, "- **Standard library modules**: `%d` (`std/*.hi`)\n", rep.StdModules)
	fmt.Fprintf(&b, "- **Trusted kernel size (§8.1)**: `%d` lines reachable from `core.Check` in %d files of %d packages (ceiling `%d`; `%d` lines of non-test `internal/core/*.go`)\n",
		rep.KernelLOC, rep.KernelFiles, rep.KernelPackages, kernelLOCLimit, rep.CoreTotalLOC)
	fmt.Fprintf(&b, "- **Status counts**: `conformant`: %d, `partial`: %d, `failed`: %d, `excluded_by_scope`: %d\n",
		counts[StatusConformant], counts[StatusPartial], counts[StatusFailed], counts[StatusExcludedByScope])
	fmt.Fprintf(&b, "- **Audit valid**: `%v` (%d failures)\n\n", rep.Valid, len(rep.AuditFailures))
	b.WriteString("## Requirements\n\n")
	b.WriteString("| ID | Spec reference | Status | Implementation | Go tests run | Measured evidence |\n")
	b.WriteString("|---|---|---|---|---|---|\n")
	for _, e := range entries {
		fmt.Fprintf(&b, "| `%s` | %s | **%s** | %s | %s | %s |\n",
			e.ID, e.SpecRef, e.Status, formatPaths(e.Implementation), formatPaths(e.Tests), strings.ReplaceAll(e.Evidence, "|", `\|`))
	}
	return b.String()
}

func formatPaths(ps []string) string {
	if len(ps) == 0 {
		return "—"
	}
	out := make([]string, len(ps))
	for i, p := range ps {
		out[i] = "`" + p + "`"
	}
	return strings.Join(out, ", ")
}

// ConformanceCases are the hitest --mode conformance cases of rep: a
// failed requirement and every audit failure fail, an excluded one is a
// skip.
func ConformanceCases(rep ConformanceReport) []Case {
	var cases []Case
	for _, e := range rep.Entries {
		status := "pass"
		switch e.Status {
		case StatusFailed:
			status = "fail"
		case StatusExcludedByScope:
			status = "skip"
		}
		cases = append(cases, Case{Name: e.ID, Mode: "conformance", Target: string(e.Status), Status: status, Detail: e.Evidence})
	}
	return cases
}
