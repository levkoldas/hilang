package backend

import (
	"fmt"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// Emit compiles a CORE module through the purpose-built backend and returns
// the relocatable object (machine code, constants, relocations) plus an
// optimization report.
//
// Pipeline: Build (SSA with phis) → [profile: instrument, or apply
// counts] → expandBitCounts → verifySSA → [opt ≥ 1: Optimize, which
// runs verifySSA after every round, inlining and superoptimization] →
// formAndNot → expandOverflowChecks → verifySSA → formTestBranches →
// destroySSA → layoutBlocks → [opt ≥ 1: list scheduling (schedule.go)] →
// Allocate →
// ValidateModule → Encode. Opt 0 keeps the builder's code as is apart from
// removing unreachable blocks.
//
// Every stage that changes a function is translation-validated and every
// check recorded in Report.Validation (validation.go); coreHash is the
// content address of md, the source of the build records.
//
// The optimizer runs on engine's queries; engine must have the backend's
// queries registered (RegisterQueries).
func Emit(md core.ModuleData, coreHash hash.Hash, o Options, engine *query.Engine) (*Object, Report, error) {
	m, report, err := Lower(md, coreHash, o, engine)
	if err != nil {
		return nil, report, err
	}
	if err := lowerFromSSA(m, &report); err != nil {
		return nil, report, err
	}
	if stageRuns(o.Opt, stageSchedule) && !stageDisabled(o.DisableStages, stageSchedule) {
		if err := scheduleModule(m, &report); err != nil {
			return nil, report, err
		}
	}
	var allocReport Report
	if err := runModuleStage(stageRegalloc, m, &report, regFileOf(m), func() error {
		allocReport, err = Allocate(m, o.Opt)
		return err
	}); err != nil {
		return nil, report, err
	}
	report.Merge(allocReport)
	if err := verifySizeBudgets(m); err != nil {
		return nil, report, err
	}
	recordChecks(stageSize, m, &report)
	validation, err := ValidateModule(m)
	if err != nil {
		return nil, report, err
	}
	report.Validation = append(report.Validation, validation.Records...)
	report.ValidationHash = validation.Hash.String()
	obj, err := EncodeObject(m)
	if err != nil {
		return nil, report, err
	}
	if err := validateMachine(m, obj.Text, obj.Funcs, &report); err != nil {
		return nil, report, err
	}
	if err := validateCFProtect(m, obj.Text, obj.Funcs, &report); err != nil {
		return nil, report, err
	}
	report.InstructionsOut = countInstructions(m)
	sigs := m.signatures()
	traps := bpfTraps{}
	if m.Target == BPF {
		traps = bpfTrapsOf(m.Functions, m.Entry)
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		for j := range fn.Blocks {
			for _, inst := range fn.Blocks[j].Insts {
				if inst.Op == OpSys {
					report.Syscalls++
				}
			}
		}
		if m.Target == BPF {
			// The frame below r10: frame blocks, spill slots, helper
			// scratch and the trap word.
			report.StackBytes = max(report.StackBytes, traps.frameBytes(fn))
		} else {
			report.StackBytes = max(report.StackBytes, frameFor(fn, sigs))
		}
		for j := range fn.Blocks {
			if fn.Blocks[j].Cold {
				report.ColdBlocks++
			}
		}
	}
	return obj, report, nil
}

// Options selects what Emit and Lower compile a module into.
type Options struct {
	Target Target
	CPU    Features
	// Constants are the entry's statically known results (Build).
	Constants map[string]uint64
	Opt       int
	Profile   Profiling
	// Freestanding compiles for a machine without an operating system:
	// the entry is the function hi_main, which the startup code calls;
	// exits and traps call hi_halt, console output calls hi_write, and
	// the arena is the startup code's region (codegen runtime.go).
	Freestanding bool
	// CRuntime: C code is linked into the program (codegen crt.go), so
	// every spawned thread gets a TLS area of its own, with its thread
	// pointer and arena record (concurrency.go).
	CRuntime bool
	// DisableStages disables named optimization stages (e.g. "aegraph",
	// "vectorize", "inline", "superopt", "schedule") for per-pass A/B
	// ablation measurements.
	DisableStages []string
}

// Lower runs Emit's pipeline up to the optimized, overflow-expanded SSA
// form: the MIR every code generator starts from (the encoders, through
// register allocation, and the LLVM IR emitter).
func Lower(md core.ModuleData, coreHash hash.Hash, o Options, engine *query.Engine) (*Module, Report, error) {
	if !engine.Has(qOptimize) {
		return nil, Report{}, fmt.Errorf("backend: the query engine lacks the backend's queries")
	}
	target, cpu, constants, opt, profile := o.Target, o.CPU, o.Constants, o.Opt, o.Profile
	// Build may rewrite md's declarations: encode the CORE first.
	in := buildInputs{core: core.Encode(md), target: target, cpu: cpu, constants: constants}
	m, err := Build(md, target, cpu, constants)
	if err != nil {
		return nil, Report{}, err
	}
	m.build = &in
	var report Report
	if err := recordBuild(m, in, coreHash, &report); err != nil {
		return nil, report, err
	}
	switch {
	case profile.Instrument && profile.Counts != nil:
		return nil, report, fmt.Errorf("backend: a build either collects a profile or uses one")
	case profile.Instrument && target == BPF:
		return nil, report, limitf(CapHeap, "backend: eBPF programs cannot be instrumented: they have no arena")
	case profile.Instrument:
		instrument(m)
		report.ProfileCounters = profileBlocks(m)
	case profile.Counts != nil:
		if report.ProfileColdBlocks, report.ProfileHotBlocks, err = applyProfile(m, profile.Counts); err != nil {
			return nil, report, err
		}
	}
	if err := checkPlatformCalls(m, o.Freestanding); err != nil {
		return nil, report, err
	}
	m.CRuntime = o.CRuntime && !o.Freestanding
	if o.Freestanding {
		if err := makeFreestanding(m); err != nil {
			return nil, report, err
		}
	}
	expandBitCounts(m)
	expandMulHigh(m)
	report.InstructionsIn = countInstructions(m)
	report.Closures = m.closures
	report.HandlersExpanded = m.handlersExpanded
	for i := range m.Functions {
		report.RegionResets += m.Functions[i].regionResets
		report.ArraysFreed += m.Functions[i].arraysFreed
		report.ExceptionJoins += m.Functions[i].exnJoins
		report.FencesInserted += m.Functions[i].fences
		report.FencesElided += m.Functions[i].fencesElided
		report.SessionOps += m.Functions[i].sessionOps
		report.TensorRewrites += m.Functions[i].tensorRewrites
		report.TensorFusions += m.Functions[i].tensorFusions
		report.TensorSaturations += m.Functions[i].tensorSaturated
		report.TensorBudgetHits += m.Functions[i].tensorBudgetHit
	}
	if m.data != nil {
		report.DataEnum = m.data.counts[reprEnum]
		report.DataUnboxed = m.data.counts[reprUnboxed]
		report.DataSentinel = m.data.counts[reprSentinel]
		report.DataPacked = m.data.counts[reprPacked]
		report.DataBoxed = m.data.counts[reprBoxed]
	}
	if err := verifyModuleSSA(m); err != nil {
		return nil, report, err
	}
	if _, err := verifyModuleRegions(m, computeModRef(m)); err != nil {
		return nil, report, err
	}
	if stageRuns(opt, stagePipeline) && !stageDisabled(o.DisableStages, stagePipeline) {
		if err := OptimizeWithDisabled(m, opt, o.DisableStages, &report, engine); err != nil {
			return nil, report, err
		}
	} else {
		report.Strategies = append(report.Strategies, "no-opt")
	}
	if err := exposeModuleTailCalls(m, &report); err != nil {
		return nil, report, err
	}
	recordChecks(stageFlow, m, &report)
	if report.ConstantTimeVerified, err = verifyConstantTime(m); err != nil {
		return nil, report, err
	}
	recordChecks(stageCT, m, &report)
	if report.NoAllocVerified, err = verifyNoAlloc(m); err != nil {
		return nil, report, err
	}
	recordChecks(stageNoAlloc, m, &report)
	report.Grades, report.WCET = gradeReport(m, &report)
	if m.Target == BPF {
		if err := placeModuleFrames(m, &report); err != nil {
			return nil, report, err
		}
	}
	if err := runModuleStage(stageAndNot, m, &report, nil, func() error { formAndNot(m); return nil }); err != nil {
		return nil, report, err
	}
	if err := runModuleStage(stageOverflow, m, &report, nil, func() error { expandOverflowChecks(m); return nil }); err != nil {
		return nil, report, err
	}
	if err := verifyModuleSSA(m); err != nil {
		return nil, report, err
	}
	recordChecks(stageSSA, m, &report)
	recordChecks(stageTypes, m, &report)
	sums := computeModRef(m)
	if report.RegionsVerified, err = verifyModuleRegions(m, sums); err != nil {
		return nil, report, err
	}
	if report.calls != nil {
		if err := recordCallSummaries(m, report.calls, &report); err != nil {
			return nil, report, err
		}
	}
	if _, err := verifyReclaim(m, sums); err != nil {
		return nil, report, err
	}
	for _, stage := range reclaimStages {
		recordChecks(stage, m, &report)
	}
	report.InstructionsOut = countInstructions(m)
	return m, report, nil
}

func countInstructions(m *Module) int {
	n := 0
	for i := range m.Functions {
		for j := range m.Functions[i].Blocks {
			n += len(m.Functions[i].Blocks[j].Insts) + 1
		}
	}
	return n
}

// Optimize runs the SSA optimization pipeline over m.
//
// Functions are visited bottom-up over the call graph's strongly connected
// components. Each function is first optimized on its own, then its callees
// are inlined and it is optimized again, so callers always see optimized,
// already-inlined callees (the CGSCC discipline of modern pass managers).
// The per-function pipeline iterates to a fixpoint:
//
//	simplifyCFG → if-conversion → tail-recursion elimination → SCCP →
//	range analysis → aegraph → induction variables / loop deletion → full
//	unrolling → DCE
//
// After inlining, unreachable functions are dropped and every function gets
// a final BDD-verified superoptimization pass on its blocks (opt ≥ 3).
// Each function's pipeline runs as the persistent Optimize query
// (spine.go) on engine.
func stageDisabled(disabled []string, stage string) bool {
	for _, d := range disabled {
		if d == stage {
			return true
		}
	}
	return false
}

func Optimize(m *Module, opt int, rep *Report, engine *query.Engine) error {
	return OptimizeWithDisabled(m, opt, nil, rep, engine)
}

// OptimizeWithDisabled runs Optimize while skipping any stage listed in
// disabled (supporting deterministic per-pass A/B measurements).
func OptimizeWithDisabled(m *Module, opt int, disabled []string, rep *Report, engine *query.Engine) error {
	if m == nil {
		return fmt.Errorf("backend: optimize: nil module")
	}
	pure := removableCalls(m)
	for i := range m.Functions {
		rep.EvidenceSlots += len(m.Functions[i].Facts.EvidenceSlots)
	}
	removeUnusedFunctions(m, rep)
	// Optimization never adds writes or captures, so summaries of the
	// unoptimized module stay sound for the whole pipeline.
	sums := computeModRef(m)
	classes := classifyCalls(m, sums)
	// The provers model calls by these summaries for the rest of the
	// compilation; Lower checks them again on the final MIR.
	calls := computeCallSummaries(m)
	if err := checkCallSummaries(m, calls); err != nil {
		return err
	}
	rep.calls = calls
	sccs := callGraphSCCs(m)
	// The queries exchange functions as MIR text, without positions: they
	// are restored at the end, by value (debug.go).
	positions := valuePositions(m)
	env := &optimizeEnv{m: m, pure: pure, sums: sums, classes: classes, calls: calls, engine: engine, positions: positions}
	in := newInliner(m, sccs, positions)
	keys := newOptimizeKeys(m, in.byName, opt)
	runOpt := func(fi int) error {
		if len(disabled) == 0 {
			return keys.optimizeCached(fi, env, rep)
		}
		return optimizeFunctionWithDisabled(&m.Functions[fi], m, pure, sums, classes, disabled, rep, engine)
	}
	for _, scc := range sccs {
		for _, fi := range scc {
			fn := &m.Functions[fi]
			if err := runOpt(fi); err != nil {
				return err
			}
			inlined := false
			if !stageDisabled(disabled, stageInline) {
				var err error
				inlined, err = runStage(stageInline, fn, m, rep, func() bool { return in.inlineInto(fi, rep) > 0 })
				if err != nil {
					return err
				}
			}
			if inlined {
				if err := verifySSA(fn); err != nil {
					return err
				}
				if err := verifyCalls(m, fn, in.byName); err != nil {
					return err
				}
				if _, err := verifyRegions(fn, sums); err != nil {
					return err
				}
				if err := verifyTypes(fn); err != nil {
					return err
				}
				if err := runOpt(fi); err != nil {
					return err
				}
			}
		}
	}
	removeUnusedFunctions(m, rep)
	if stageRuns(opt, stageSuperopt) && !stageDisabled(disabled, stageSuperopt) {
		if len(m.Functions) != len(keys.digests) {
			keys.reindex(m)
		}
		for i := range m.Functions {
			fn := &m.Functions[i]
			improved, err := runStage(stageSuperopt, fn, m, rep, func() bool { return superoptimizeBlocks(fn, rep) })
			if err != nil {
				return err
			}
			if improved {
				if err := verifySSA(fn); err != nil {
					return err
				}
				if err := runOpt(i); err != nil {
					return err
				}
			}
		}
	}
	for i := range m.Functions {
		settleBindings(&m.Functions[i])
	}
	positions.restore(m)
	return nil
}

const maxPipelineRounds = 64

func optimizeFunction(fn *Function, m *Module, pure map[string]bool, sums map[string]*modRef, classes map[string]callClass, rep *Report, engine *query.Engine) error {
	return optimizeFunctionWithDisabled(fn, m, pure, sums, classes, nil, rep, engine)
}

func optimizeFunctionWithDisabled(fn *Function, m *Module, pure map[string]bool, sums map[string]*modRef, classes map[string]callClass, disabled []string, rep *Report, engine *query.Engine) error {
	// Capture before/beforeHash prior to all rewrites (including constant-result
	// specialization) so the pipeline as a whole is translation-validated.
	before, beforeHash := cloneFunction(fn), fn.Hash()
	var queryErr error
	stages := borrowStageRecorder()
	defer stages.release()
	// Validated on its own like every pass of the rounds: the pipeline's
	// record is left out when unproved as a whole, on the premise that
	// each of its rewrites was.
	if !stageDisabled(disabled, stageSCCP) {
		stages.record(stageSCCP, fn, rep, func() bool {
			if fn.Facts.Constant == nil {
				return false
			}
			pre := cloneFunction(fn)
			if !specializeConstantResult(fn, rep) {
				return false
			}
			// The constant is the CORE's: its claim stands when the
			// provers cannot see it.
			if c, ok := constResultClaim(m, pre); ok {
				rep.ruleClaims = append(rep.ruleClaims, c)
			}
			return true
		})
	}
	seen := map[hash.Hash]bool{beforeHash: true}
	converged := false
	for range maxPipelineRounds {
		rep.PipelineRounds++
		// The CFG rewrites run to their own fixpoint as one query.
		changed := false
		if !stageDisabled(disabled, stageCFG) {
			var err error
			changed, err = cfgEquality(fn, classes, rep, engine)
			if err != nil {
				return err
			}
		}
		// Loops appear during the rounds (tail recursion becomes loops),
		// so vectorization runs in each; a vectorized loop no longer
		// starts at 0 and is not matched again.
		for _, st := range []struct {
			stage string
			pass  func() bool
		}{
			{stageVector, func() bool { return vectorizeLoops(fn, m.Target, vectorLanes(m.Target, m.CPU), rep) }},
			{stageSCCP, func() bool { return sparseConditionalConstantPropagation(fn, rep) }},
			{stageRanges, func() bool { return rangesWithClaim(fn, rep) }},
			{stageMemory, func() bool {
				forwarded := optimizeMemory(fn, sums, rep)
				return scalarReplaceAggregates(fn, rep) || forwarded
			}},
			{stageAegraph, func() bool {
				ch, err := optimizeAegraph(fn, m, pure, rep, engine)
				queryErr = err
				return ch
			}},
			{stageCalls, func() bool { return eliminateRedundantCalls(fn, classes, rep) }},
			{stageIndvars, func() bool { return simplifyInductionVariables(fn, pure, rep) }},
			{stageUnroll, func() bool { return unrollLoops(fn, rep) }},
			{stageDCE, func() bool { return eliminateDeadCode(fn, pure, rep) }},
		} {
			if stageDisabled(disabled, st.stage) {
				continue
			}
			c := stages.record(st.stage, fn, rep, st.pass)
			if queryErr != nil {
				return queryErr
			}
			changed = changed || c
		}
		// flow-check-ir: every round must preserve noninterference.
		if err := verifyFlow(fn); err != nil {
			return err
		}
		if err := verifySSA(fn); err != nil {
			return err
		}
		if _, err := verifyRegions(fn, sums); err != nil {
			return err
		}
		if err := verifyTypes(fn); err != nil {
			return err
		}
		if !changed {
			converged = true
			break
		}
		h := fn.Hash()
		if seen[h] {
			rep.PipelineCycles++
			converged = true
			break
		}
		seen[h] = true
	}
	if !converged {
		rep.PipelineBudgetHits++
	}
	if len(fn.Facts.FlowSecret) > 0 {
		rep.FlowFunctionsVerified++
	}
	return validateChange(stagePipeline, m, before, fn, beforeHash, nil, nil, rep)
}

// specializeConstantResult applies a frontend-proved constant result to every
// value the function returns, and reports whether it changed one. Effects
// inside the function still happen, and a process exit keeps its status:
// a trap's code is not the function's result, and an entry wrapper's
// normal exit already carries the constant (constantExit).
func specializeConstantResult(fn *Function, rep *Report) bool {
	if fn.Facts.Constant == nil {
		return false
	}
	c := immediate(*fn.Facts.Constant)
	changed := false
	for bi := range fn.Blocks {
		t := &fn.Blocks[bi].Term
		if t.Kind == TermReturn && t.Value != c {
			t.Value = c
			rep.ConstantsFolded++
			changed = true
		}
	}
	return changed
}

// lowerFromSSA prepares an SSA module for register allocation.
// Each step runs under translation validation (validation.go).
func lowerFromSSA(m *Module, rep *Report) error {
	if err := runModuleStage(stageTestBranch, m, rep, nil, func() error { formTestBranches(m); return nil }); err != nil {
		return err
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		if _, err := runStage(stageRegions, fn, m, rep, func() bool { expandRegions(fn); return true }); err != nil {
			return err
		}
		var lowerErr error
		if _, err := runStage(stageLower, fn, m, rep, func() bool {
			removeUnreachableBlocks(fn)
			simplifyPhis(fn)
			sinkPhiUpdates(fn)
			lowerErr = destroySSA(fn)
			// LIR carries no effect rows: everything they licensed is done.
			fn.Facts.Effects, fn.Facts.OpenRow, fn.Facts.EvidenceSlots = nil, false, nil
			tieShiftAdds(fn)
			return true
		}); err != nil {
			return err
		}
		if lowerErr != nil {
			return lowerErr
		}
		if _, err := runStage(stageLayout, fn, m, rep, func() bool { layoutBlocks(fn, rep); return true }); err != nil {
			return err
		}
	}
	return nil
}

// verifyModuleRegions runs verifyRegions on every function and returns
// the number of regions checked.
func verifyModuleRegions(m *Module, sums map[string]*modRef) (int, error) {
	total := 0
	for i := range m.Functions {
		n, err := verifyRegions(&m.Functions[i], sums)
		if err != nil {
			return total, err
		}
		total += n
	}
	return total, nil
}

// ParseTarget validates and normalizes a target name for the custom backend.
func ParseTarget(s string) (Target, error) {
	switch s {
	case "x86_64", "x86_64-unknown-linux-gnu", "x86_64-unknown-none-elf":
		return X86_64, nil
	case "aarch64", "aarch64-unknown-linux-gnu", "aarch64-unknown-none-elf":
		return AArch64, nil
	case "riscv64", "riscv64-unknown-linux-gnu", "riscv64-unknown-none-elf":
		return RISCV64, nil
	case "bpf", "bpfel-unknown-none":
		return BPF, nil
	case "wasm32", "wasm32-wasi", "wasm32-wasi-threads":
		return WASM32, nil
	case "wasm64", "wasm64-wasi":
		return WASM64, nil
	default:
		return "", fmt.Errorf("backend: unsupported target %q", s)
	}
}
