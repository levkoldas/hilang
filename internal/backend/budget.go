package backend

// ConvergenceStatus describes why an iterative optimization or proof loop stopped.
type ConvergenceStatus string

const (
	// StatusConverged means the loop reached an exact fixpoint.
	StatusConverged ConvergenceStatus = "converged"
	// StatusCycleDetected means a previously seen canonical IR state repeated,
	// so the loop broke deterministically to prevent oscillation.
	StatusCycleDetected ConvergenceStatus = "cycle-detected"
	// StatusBudgetExhausted means an explicit resource or memory budget was reached.
	StatusBudgetExhausted ConvergenceStatus = "budget-exhausted"
)

// ResourceBudget holds explicit, deterministic resource and memory bounds for
// the backend optimizer and proof engines. Zero fields select DefaultBudget().
type ResourceBudget struct {
	PipelineRounds      int // outer CGSCC per-function fixpoint safety cap
	CFGRounds           int // CFG simplify/if-convert/tailrec fixpoint safety cap
	EGraphNodes         int // maximum e-graph nodes per function
	BaseEGraphNodes     int // cross-function shared e-graph compaction threshold
	TensorNodes         int // maximum tensor e-graph nodes
	InlineSearchEvals   int // unified monotone B&B evaluation budget per connected component
	SuperoptCandidates  int // candidate evaluation budget per peephole window
	MemWalkSteps        int // maximum memory-SSA walk steps per query
	RangeNarrowingCap   int // descending-chain narrowing iteration limit
	VGNodeBudget        int // maximum value-graph nodes per equivalence proof
}

// DefaultBudget returns the principled default resource bounds.
func DefaultBudget() ResourceBudget {
	return ResourceBudget{
		PipelineRounds:     maxPipelineRounds,
		CFGRounds:          maxPipelineRounds,
		EGraphNodes:        egNodeBudget,
		BaseEGraphNodes:    egBaseBudget,
		TensorNodes:        tensorBudget,
		InlineSearchEvals:  inlineSearchBudget,
		SuperoptCandidates: maxSuperoptCandidates,
		MemWalkSteps:       memWalkBudget,
		RangeNarrowingCap:  defaultRangeNarrowingRounds,
		VGNodeBudget:       vgBudget,
	}
}

// normalize fills zero fields with DefaultBudget values.
func (b ResourceBudget) normalize() ResourceBudget {
	d := DefaultBudget()
	if b.PipelineRounds <= 0 {
		b.PipelineRounds = d.PipelineRounds
	}
	if b.CFGRounds <= 0 {
		b.CFGRounds = d.CFGRounds
	}
	if b.EGraphNodes <= 0 {
		b.EGraphNodes = d.EGraphNodes
	}
	if b.BaseEGraphNodes <= 0 {
		b.BaseEGraphNodes = d.BaseEGraphNodes
	}
	if b.TensorNodes <= 0 {
		b.TensorNodes = d.TensorNodes
	}
	if b.InlineSearchEvals <= 0 {
		b.InlineSearchEvals = d.InlineSearchEvals
	}
	if b.SuperoptCandidates <= 0 {
		b.SuperoptCandidates = d.SuperoptCandidates
	}
	if b.MemWalkSteps <= 0 {
		b.MemWalkSteps = d.MemWalkSteps
	}
	if b.RangeNarrowingCap <= 0 {
		b.RangeNarrowingCap = d.RangeNarrowingCap
	}
	if b.VGNodeBudget <= 0 {
		b.VGNodeBudget = d.VGNodeBudget
	}
	return b
}
