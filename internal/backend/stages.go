package backend

import "slices"

// MaxOpt is the highest optimization level.
const MaxOpt = 4

// alwaysStages run at every optimization level: lowering, the checks, the
// representation and memory lowering, and code generation.
var alwaysStages = []string{
	stageBuild, stageTailCalls, stageFlow, stageCT, stageNoAlloc, stageBPFStack, stageAndNot, stageOverflow, stageSSA, stageTypes,
	stageRegions, stageReclaimDrop, stageReclaimRegion, stageReclaimAlign, stageReclaimImplicit,
	stageTestBranch, stageLower, stageLayout, stageRegalloc, stageSize, stageLIR, stageEncode, stageCFProtect,
}

// optimizeStages are the stages of Optimize (opt ≥ 1).
var optimizeStages = []string{
	stageCFG, stageVector, stageSCCP, stageRanges, stageMemory, stageAegraph, stageCalls,
	stageIndvars, stageUnroll, stageDCE, stageInline, stagePipeline, stageSchedule, stageCallSummary,
}

// StagesAt returns the stages Emit runs at optimization level opt: the
// single description of what each level does, which the pass registry's
// plans follow.
func StagesAt(opt int) []string {
	out := slices.Clone(alwaysStages)
	if opt >= 1 {
		out = append(out, optimizeStages...)
	}
	if opt >= 3 {
		out = append(out, stageSuperopt)
	}
	return out
}

// stageRuns reports whether stage runs at opt.
func stageRuns(opt int, stage string) bool { return slices.Contains(StagesAt(opt), stage) }
