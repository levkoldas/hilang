package backend

import (
	"math"
	"strings"
	"testing"

	"hilang/internal/hash"
)

// countedLoop is `i := 0; while i < n { i = i + 1 }; return i` with a
// checked increment, and, when guarded is false, the loop test i ≠ n
// instead (which bounds nothing: n may be negative).
func countedLoop(guarded bool) *Function {
	cmp := CondLt
	if !guarded {
		cmp = CondNe
	}
	return &Function{Name: "count", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Insts: []Inst{
			{Op: OpPhi, Dst: regValue(1), Phi: []PhiArg{{Pred: "entry", Value: immediate(0)}, {Pred: "body", Value: regValue(2)}}},
		}, Term: Term{Kind: TermIf, Cmp: cmp, A: regValue(1), B: regValue(0), Then: "body", Else: "done"}},
		{Label: "body", Insts: []Inst{{Op: OpAddChecked, Dst: regValue(2), A: regValue(1), B: immediate(1)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: regValue(1)}},
	}}
}

// rewriteRanges runs the analysis on a copy of fn and returns the text of
// fn, the rewritten copy and the invariant.
func rewriteRanges(t *testing.T, fn *Function) ([]byte, *Function, []interval) {
	t.Helper()
	after := cloneFunction(fn)
	vals := analyzeRanges(after, &Report{})
	if vals == nil {
		t.Fatal("the analysis changed nothing")
	}
	return fn.appendText(nil), after, vals
}

// The loop guard i < n and the step i + 1 prove the increment never
// overflows: the claim carries the invariant 0 ≤ i ≤ 2^63 − 1 and its
// checker accepts the wrapping add.
func TestRangesClaimProvesLoopIncrement(t *testing.T) {
	fn := countedLoop(true)
	var rep Report
	if !rangesWithClaim(fn, &rep) || rep.OverflowChecksRemoved != 1 || fn.Blocks[2].Insts[0].Op != OpAdd {
		t.Fatalf("check not removed: %v", fn)
	}
	if len(rep.ruleClaims) != 1 || rep.ruleClaims[0].relation != relRanges {
		t.Fatalf("claims %v", rep.ruleClaims)
	}
	if err := ClaimCheckers()[relRanges](hash.Hash{}, hash.Hash{}, rep.ruleClaims[0].payload()); err != nil {
		t.Fatal(err)
	}
}

// An invariant that is not inductive, or a rewrite it does not justify,
// is rejected.
func TestRangesClaimRejectsUnprovedRewrites(t *testing.T) {
	check := func(p []byte) error { return ClaimCheckers()[relRanges](hash.Hash{}, hash.Hash{}, p) }
	before, after, vals := rewriteRanges(t, countedLoop(true))

	// i ≤ 5 is not preserved by i + 1 under i < n.
	small := append([]interval(nil), vals...)
	small[1] = interval{0, 5}
	if err := check(rangesPayload(before, after, small)); err == nil || !strings.Contains(err.Error(), "outside its claim") {
		t.Fatalf("non-inductive invariant accepted: %v", err)
	}

	// A claim on a value no instruction defines.
	ghost := append(append([]interval(nil), vals...), interval{0, 0})
	if err := check(rangesPayload(before, after, ghost)); err == nil {
		t.Fatal("claim on an undefined value accepted")
	}

	// i ≠ n bounds nothing: the same wrapping rewrite is unproved, even
	// with the (true) invariant of the guarded loop.
	unguarded := countedLoop(false)
	forged := cloneFunction(unguarded)
	forged.Blocks[2].Insts[0].Op = OpAdd
	full := make([]interval, len(vals))
	for i := range full {
		full[i] = fullRange
	}
	if err := check(rangesPayload(unguarded.appendText(nil), forged, full)); err == nil || !strings.Contains(err.Error(), "overflow check removed") {
		t.Fatalf("unproved check removal accepted: %v", err)
	}

	// Folding the loop test away needs a decided condition.
	folded := cloneFunction(countedLoop(true))
	folded.Blocks[1].Term = Term{Kind: TermBranch, Then: "body"}
	folded.Blocks = folded.Blocks[:3]
	if err := check(rangesPayload(before, folded, vals)); err == nil || !strings.Contains(err.Error(), "branch folded without proof") {
		t.Fatalf("undecided branch fold accepted: %v", err)
	}

	// Any other change is not a range rewrite.
	other := cloneFunction(after)
	other.Blocks[2].Insts[0].B = immediate(2)
	if err := check(rangesPayload(before, other, vals)); err == nil || !strings.Contains(err.Error(), "changed beyond") {
		t.Fatalf("unrelated change accepted: %v", err)
	}
}

// A comparison with one possible value is replaced by it, and a branch it
// decides becomes a jump; both are accepted with the invariant that
// proves them.
func TestRangesClaimFoldsDecidedComparisons(t *testing.T) {
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
			{Op: OpAnd, Dst: regValue(1), A: regValue(0), B: immediate(15)},
			{Op: OpSetLt, Dst: regValue(2), A: regValue(1), B: immediate(16)},
		}, Term: Term{Kind: TermIf, Cmp: CondGe, A: regValue(1), B: immediate(0), Then: "yes", Else: "no"}},
		{Label: "yes", Term: Term{Kind: TermReturn, Value: regValue(2)}},
		{Label: "no", Term: Term{Kind: TermReturn, Value: immediate(math.MaxUint64)}},
	}}
	var rep Report
	if !rangesWithClaim(fn, &rep) || rep.BranchesFolded != 1 || rep.ConstantsFolded != 1 || len(fn.Blocks) != 2 {
		t.Fatalf("not folded: %v", fn)
	}
	if err := ClaimCheckers()[relRanges](hash.Hash{}, hash.Hash{}, rep.ruleClaims[0].payload()); err != nil {
		t.Fatal(err)
	}
}
