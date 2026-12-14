package backend

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"slices"

	"hilang/internal/hash"
)

// Integer range analysis: interval abstract interpretation over SSA
// (Cousot and Cousot, POPL 1977) with widening at phis and narrowing
// passes, refined at every use by the branch conditions that dominate it —
// the e-SSA idea of Bodík, Gupta and Sarkar's ABCD (PLDI 2000) without
// inserting copies, which SSA makes unnecessary: a condition on a value
// holds wherever the edge that tested it dominates. It removes the checks
// its ranges prove redundant (choices.md C1):
//
//   - a checked add, sub or mul whose exact result provably lies in
//     [-2^63, 2^63) becomes the wrapping instruction;
//   - a conditional branch the ranges decide (Build's division guards,
//     loop-bound tests implied by earlier ones) becomes a jump;
//   - a comparison the ranges decide becomes its constant.
//
// So `i + 1` in a loop guarded by `i < n` is never checked: i ≤ n − 1 ≤
// 2^63 − 2 there.

// interval is the signed range [lo, hi]; lo > hi is empty.
type interval struct{ lo, hi int64 }

var (
	fullRange  = interval{math.MinInt64, math.MaxInt64}
	emptyRange = interval{1, 0}
)

func pointRange(v int64) interval { return interval{v, v} }

func (r interval) empty() bool { return r.lo > r.hi }

func (r interval) union(o interval) interval {
	switch {
	case r.empty():
		return o
	case o.empty():
		return r
	}
	return interval{min(r.lo, o.lo), max(r.hi, o.hi)}
}

func (r interval) intersect(o interval) interval {
	return interval{max(r.lo, o.lo), min(r.hi, o.hi)}
}

// rangeOf128 is the interval of exact 128-bit bounds, ok when it fits.
func exactRange(lo, hi int128) (interval, bool) {
	if !lo.fits() || !hi.fits() {
		return interval{}, false
	}
	return interval{lo.int64(), hi.int64()}, true
}

// int128 is a two's-complement 128-bit integer for exact interval bounds.
type int128 struct {
	hi int64
	lo uint64
}

func wide(v int64) int128 { return int128{hi: v >> 63, lo: uint64(v)} }

func (x int128) fits() bool         { return x.hi == int64(x.lo)>>63 }
func (x int128) int64() int64       { return int64(x.lo) }
func (x int128) less(y int128) bool { return x.hi < y.hi || x.hi == y.hi && x.lo < y.lo }

func (x int128) add(y int128) int128 {
	lo, carry := bits.Add64(x.lo, y.lo, 0)
	return int128{hi: x.hi + y.hi + int64(carry), lo: lo}
}

func (x int128) neg() int128 {
	lo, borrow := bits.Sub64(0, x.lo, 0)
	return int128{hi: -x.hi - int64(borrow), lo: lo}
}

// mul64 is the exact product of two 64-bit values.
func mul64(a, b int64) int128 {
	hi, lo := bits.Mul64(uint64(a), uint64(b))
	h := int64(hi)
	if a < 0 {
		h -= b
	}
	if b < 0 {
		h -= a
	}
	return int128{hi: h, lo: lo}
}

// clampRange is [lo, hi] intersected with the 64-bit range: the results a
// checked operation can return (it traps on the others).
func clampRange(lo, hi int128) interval {
	r := fullRange
	if lo.fits() {
		r.lo = lo.int64()
	} else if !lo.less(wide(0)) {
		return emptyRange
	}
	if hi.fits() {
		r.hi = hi.int64()
	} else if hi.less(wide(0)) {
		return emptyRange
	}
	return r
}

// arithRange is the exact range of a op b over the operand ranges and
// whether every result fits in 64 bits.
func arithRange(op Opcode, a, b interval) (lo, hi int128) {
	switch wrapping(op) {
	case OpAdd:
		return wide(a.lo).add(wide(b.lo)), wide(a.hi).add(wide(b.hi))
	case OpSub:
		return wide(a.lo).add(wide(b.hi).neg()), wide(a.hi).add(wide(b.lo).neg())
	}
	corners := [4]int128{mul64(a.lo, b.lo), mul64(a.lo, b.hi), mul64(a.hi, b.lo), mul64(a.hi, b.hi)}
	lo, hi = corners[0], corners[0]
	for _, c := range corners[1:] {
		if c.less(lo) {
			lo = c
		}
		if hi.less(c) {
			hi = c
		}
	}
	return lo, hi
}

// nonnegMask is [0, 2^k − 1] for the bit length k of v ≥ 0.
func nonnegMask(v int64) int64 {
	return int64(uint64(1)<<bits.Len64(uint64(v)) - 1)
}

// refine narrows r, the range of x, by the fact x cmp o.
func refine(r interval, cmp Cond, o interval) interval {
	if o.empty() {
		return r
	}
	switch cmp {
	case CondLt:
		if o.hi == math.MinInt64 {
			return emptyRange
		}
		r.hi = min(r.hi, o.hi-1)
	case CondLe:
		r.hi = min(r.hi, o.hi)
	case CondGt:
		if o.lo == math.MaxInt64 {
			return emptyRange
		}
		r.lo = max(r.lo, o.lo+1)
	case CondGe:
		r.lo = max(r.lo, o.lo)
	case CondEq:
		r = r.intersect(o)
	case CondNe, CondNZ:
		if o.lo == o.hi {
			if r.lo == o.lo && r.lo < r.hi {
				r.lo++
			} else if r.hi == o.lo && r.lo < r.hi {
				r.hi--
			} else if r.lo == r.hi && r.lo == o.lo {
				return emptyRange
			}
		}
	}
	return r
}

// decide reports whether a cmp b holds for all (holds) or no (!holds)
// values of the ranges; ok is false when it depends on the values.
func decide(cmp Cond, a, b interval) (holds, ok bool) {
	if a.empty() || b.empty() {
		return false, false
	}
	switch cmp {
	case CondLt:
		return a.hi < b.lo, a.hi < b.lo || a.lo >= b.hi
	case CondLe:
		return a.hi <= b.lo, a.hi <= b.lo || a.lo > b.hi
	case CondGt:
		return a.lo > b.hi, a.lo > b.hi || a.hi <= b.lo
	case CondGe:
		return a.lo >= b.hi, a.lo >= b.hi || a.hi < b.lo
	case CondEq:
		same := a.lo == a.hi && b.lo == b.hi && a.lo == b.lo
		return same, same || a.hi < b.lo || b.hi < a.lo
	case CondNe:
		same := a.lo == a.hi && b.lo == b.hi && a.lo == b.lo
		return !same, same || a.hi < b.lo || b.hi < a.lo
	case CondNZ:
		zero := a.lo == 0 && a.hi == 0
		return !zero, zero || a.lo > 0 || a.hi < 0
	}
	return false, false
}

// rangeFact is the fact `a cmp b` on the edge into a block.
type rangeFact struct {
	cmp  Cond
	a, b Value
}

type rangeAnalysis struct {
	fn    *Function
	cfg   *cfgInfo
	vals  []interval // by VReg; empty until defined
	def   []int32    // defining block of each VReg, -1 for none
	set   map[int]*Inst
	facts [][]rangeFact // facts holding in each block, from dominating edges
	known []bool        // facts computed
	widen []uint8       // phi update counts
}

// edgeFacts appends the facts that hold on the edge from block p to s.
func (ra *rangeAnalysis) edgeFacts(out []rangeFact, p, s int) []rangeFact {
	t := &ra.fn.Blocks[p].Term
	if t.Kind != TermIf {
		return out
	}
	taken := ra.cfg.index[t.Then] == s
	cmp, a, b := t.Cmp, t.A, t.B
	if cmp == CondNZ {
		b = immediate(0)
		if set := ra.set[a.ID]; a.Kind == VReg && set != nil {
			c, _ := CondOf(set.Op)
			cmp, a, b = c, set.A, set.B
		} else {
			cmp = CondNe
		}
	}
	if !taken {
		inv, ok := cmp.Inverse()
		if !ok {
			return out
		}
		cmp = inv
	}
	return append(out, rangeFact{cmp: cmp, a: a, b: b})
}

// blockFacts are the facts of every dominating edge into a block with a
// single predecessor.
func (ra *rangeAnalysis) blockFacts(b int) []rangeFact {
	if ra.known[b] {
		return ra.facts[b]
	}
	var out []rangeFact
	if d := ra.cfg.idom[b]; d >= 0 && d != b {
		out = append(out, ra.blockFacts(d)...)
		if preds := ra.cfg.pred[b]; len(preds) == 1 {
			out = ra.edgeFacts(out, preds[0], b)
		}
	}
	ra.facts[b], ra.known[b] = out, true
	return out
}

// value is v's global range.
func (ra *rangeAnalysis) value(v Value) interval {
	switch v.Kind {
	case Immediate:
		return pointRange(int64(v.Imm))
	case VReg:
		if v.ID < len(ra.vals) {
			return ra.vals[v.ID]
		}
	}
	return fullRange
}

// at is v's range where facts hold.
func (ra *rangeAnalysis) at(v Value, facts []rangeFact) interval {
	r := ra.value(v)
	if v.Kind != VReg {
		return r
	}
	for _, f := range facts {
		switch {
		case f.a == v && f.b != v:
			r = refine(r, f.cmp, ra.value(f.b))
		case f.b == v && f.a != v:
			r = refine(r, f.cmp.Swapped(), ra.value(f.a))
		}
	}
	return r
}

// eval is the range of inst's result in block b.
func (ra *rangeAnalysis) eval(inst *Inst, b int, facts []rangeFact) interval {
	if inst.Op == OpPhi {
		r := emptyRange
		for _, arg := range inst.Phi {
			p, ok := ra.cfg.index[arg.Pred]
			if !ok || !ra.cfg.reachable(p) {
				continue
			}
			r = r.union(ra.at(arg.Value, ra.edgeFacts(append([]rangeFact(nil), ra.blockFacts(p)...), p, b)))
		}
		return r
	}
	a, x := ra.at(inst.A, facts), ra.at(inst.B, facts)
	if (a.empty() || x.empty()) && isPureOp(inst.Op) && inst.Op != OpSelect && inst.Op != OpMov {
		return emptyRange
	}
	switch inst.Op {
	case OpMov:
		return a
	case OpAdd, OpSub, OpMul:
		if r, ok := exactRange(arithRange(inst.Op, a, x)); ok {
			return r
		}
	case OpAddChecked, OpSubChecked, OpMulChecked:
		return clampRange(arithRange(inst.Op, a, x))
	case OpAnd:
		switch {
		case a.lo >= 0 && x.lo >= 0:
			return interval{0, min(a.hi, x.hi)}
		case a.lo >= 0:
			return interval{0, a.hi}
		case x.lo >= 0:
			return interval{0, x.hi}
		}
	case OpOr, OpXor:
		if a.lo >= 0 && x.lo >= 0 {
			return interval{0, nonnegMask(max(a.hi, x.hi))}
		}
	case OpShl:
		if x.lo == x.hi && x.lo >= 0 {
			k := uint(x.lo & 63)
			if a.lo<<k>>k == a.lo && a.hi<<k>>k == a.hi {
				return interval{a.lo << k, a.hi << k}
			}
		}
	case OpSar:
		if x.lo == x.hi {
			k := uint(x.lo & 63)
			return interval{a.lo >> k, a.hi >> k}
		}
		if a.lo >= 0 {
			return interval{0, a.hi}
		}
		return interval{min(a.lo, 0), max(a.hi, -1)}
	case OpDiv:
		// The guards exclude a zero divisor and MinInt / -1, so the
		// quotient's magnitude never exceeds the dividend's.
		if x.lo == x.hi && x.lo > 0 {
			return interval{a.lo / x.lo, a.hi / x.lo}
		}
		if a.lo > math.MinInt64 {
			m := max(-a.lo, a.hi)
			return interval{-m, m}
		}
	case OpMod:
		// |a % d| < |d| and the result has the dividend's sign.
		m := uint64(max(absBound(x.lo), absBound(x.hi))) - 1
		r := interval{-int64(min(m, math.MaxInt64)), int64(min(m, math.MaxInt64))}
		if a.lo >= 0 {
			r = interval{0, min(r.hi, a.hi)}
		} else if a.hi <= 0 {
			r = interval{max(r.lo, a.lo), 0}
		}
		return r
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		c, _ := CondOf(inst.Op)
		if holds, ok := decide(c, a, x); ok {
			if holds {
				return pointRange(1)
			}
			return pointRange(0)
		}
		return interval{0, 1}
	case OpSelect:
		return ra.at(inst.C, facts).union(ra.at(inst.D, facts))
	case OpPopcnt, OpClz, OpCtz:
		return interval{0, 64}
	case OpLoadByte:
		return interval{0, 255}
	}
	return fullRange
}

// absBound is |v| as an unsigned bound (|MinInt64| = 2^63).
func absBound(v int64) uint64 {
	if v < 0 {
		return -uint64(v)
	}
	return uint64(v)
}

const defaultRangeNarrowingRounds = 4

// collectThresholds gathers signed immediate constants from branch and
// comparison operands as widening thresholds (Blanchet et al., PLDI 2003),
// keeping widening termination finite (bounded by |thresholds|+2) while
// retaining loop-bound precision.
func collectThresholds(fn *Function) []int64 {
	seen := map[int64]bool{0: true}
	add := func(v Value) {
		if v.Kind == Immediate {
			x := int64(v.Imm)
			seen[x] = true
			if x > math.MinInt64 {
				seen[x-1] = true
			}
			if x < math.MaxInt64 {
				seen[x+1] = true
			}
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			in := &b.Insts[ii]
			if isSetOp(in.Op) {
				add(in.A)
				add(in.B)
			}
		}
		if b.Term.Kind == TermIf {
			add(b.Term.A)
			add(b.Term.B)
		}
	}
	out := make([]int64, 0, len(seen))
	for x := range seen {
		out = append(out, x)
	}
	slices.Sort(out)
	return out
}

func widenLo(v int64, thresholds []int64) int64 {
	// Largest threshold ≤ v, or MinInt64 if none.
	i, found := slices.BinarySearch(thresholds, v)
	if found {
		return thresholds[i]
	}
	if i > 0 {
		return thresholds[i-1]
	}
	return math.MinInt64
}

func widenHi(v int64, thresholds []int64) int64 {
	// Smallest threshold ≥ v, or MaxInt64 if none.
	i, _ := slices.BinarySearch(thresholds, v)
	if i < len(thresholds) {
		return thresholds[i]
	}
	return math.MaxInt64
}

func (ra *rangeAnalysis) solve(rep *Report) {
	thresholds := collectThresholds(ra.fn)
	update := func(widen bool) bool {
		changed := false
		for _, b := range ra.cfg.rpo {
			facts := ra.blockFacts(b)
			blk := &ra.fn.Blocks[b]
			for ii := range blk.Insts {
				inst := &blk.Insts[ii]
				if inst.Dst.Kind != VReg || inst.Dst.ID >= len(ra.vals) {
					continue
				}
				id := inst.Dst.ID
				old, r := ra.vals[id], ra.eval(inst, b, facts)
				if widen {
					r = r.union(old)
					if r != old && inst.Op == OpPhi {
						if ra.widen[id]++; ra.widen[id] > 2 {
							if r.lo < old.lo {
								if ra.widen[id] == 3 {
									r.lo = widenLo(r.lo, thresholds)
								} else {
									r.lo = math.MinInt64
								}
							}
							if r.hi > old.hi {
								if ra.widen[id] == 3 {
									r.hi = widenHi(r.hi, thresholds)
								} else {
									r.hi = math.MaxInt64
								}
							}
						}
					}
				}
				if r != old {
					ra.vals[id] = r
					changed = true
				}
			}
		}
		return changed
	}
	for update(true) {
	}
	// From a post-fixpoint every further application stays one: narrow.
	converged := false
	for range defaultRangeNarrowingRounds {
		if !update(false) {
			converged = true
			break
		}
	}
	if !converged && rep != nil {
		rep.RangeNarrowingCapped++
	}
}

// newRangeAnalysis prepares the analysis of fn with every value defined
// in a reachable block at init and every other value unknown; nil when fn
// has no reachable block.
func newRangeAnalysis(fn *Function, init interval) *rangeAnalysis {
	c := dominatorCFG(fn)
	if len(c.rpo) == 0 {
		return nil
	}
	n := maxVReg(fn) + 1
	ra := &rangeAnalysis{fn: fn, cfg: c, vals: make([]interval, n), set: map[int]*Inst{},
		facts: make([][]rangeFact, len(fn.Blocks)), known: make([]bool, len(fn.Blocks)), widen: make([]uint8, n)}
	for i := range ra.vals {
		ra.vals[i] = fullRange
	}
	// Values without a reachable definition (never read in SSA) are
	// unknown.
	for _, b := range c.rpo {
		blk := &fn.Blocks[b]
		for ii := range blk.Insts {
			inst := &blk.Insts[ii]
			if inst.Dst.Kind == VReg {
				ra.vals[inst.Dst.ID] = init
				if isSetOp(inst.Op) {
					ra.set[inst.Dst.ID] = inst
				}
			}
		}
	}
	return ra
}

// fitsAt reports whether the checked operation inst never overflows in
// block b: its exact result over the operand ranges where facts hold lies
// in [-2^63, 2^63).
func (ra *rangeAnalysis) fitsAt(inst *Inst, facts []rangeFact) bool {
	_, ok := exactRange(arithRange(inst.Op, ra.at(inst.A, facts), ra.at(inst.B, facts)))
	return ok
}

// decideTerm decides the conditional terminator t where facts hold.
func (ra *rangeAnalysis) decideTerm(t *Term, facts []rangeFact) (holds, ok bool) {
	a := ra.at(t.A, facts)
	if t.Cmp == CondNZ {
		return decide(CondNZ, a, a)
	}
	return decide(t.Cmp, a, ra.at(t.B, facts))
}

// analyzeRanges runs the analysis on fn and removes the checks it proves
// redundant. It returns the post-fixpoint that justifies the removals (by
// VReg of fn before the rewrite), nil when nothing changed.
func analyzeRanges(fn *Function, rep *Report) []interval {
	ra := newRangeAnalysis(fn, emptyRange)
	if ra == nil {
		return nil
	}
	ra.solve(rep)
	changed := false
	subst := substitution{}
	for _, b := range ra.cfg.rpo {
		facts := ra.blockFacts(b)
		blk := &fn.Blocks[b]
		kept := blk.Insts[:0]
		for _, inst := range blk.Insts {
			if isCheckedOp(inst.Op) && ra.fitsAt(&inst, facts) {
				inst.Op = wrapping(inst.Op)
				rep.OverflowChecksRemoved++
				changed = true
			}
			if isSetOp(inst.Op) && inst.Dst.Kind == VReg {
				if r := ra.vals[inst.Dst.ID]; r.lo == r.hi {
					subst[inst.Dst.ID] = immediate(uint64(r.lo))
					rep.ConstantsFolded++
					changed = true
					continue
				}
			}
			kept = append(kept, inst)
		}
		blk.Insts = kept
		t := &blk.Term
		if t.Kind != TermIf {
			continue
		}
		holds, ok := ra.decideTerm(t, facts)
		if !ok {
			continue
		}
		live, dead := t.Then, t.Else
		if !holds {
			live, dead = dead, live
		}
		dropPhiPred(&fn.Blocks[ra.cfg.index[dead]], blk.Label)
		*t = Term{Kind: TermBranch, Then: live}
		rep.BranchesFolded++
		changed = true
	}
	if !changed {
		return nil
	}
	if len(subst) > 0 {
		subst.apply(fn)
	}
	if n := removeUnreachableBlocks(fn); n > 0 {
		rep.DeadCodeRemoved += n
	}
	return ra.vals
}

// relRanges: a range-analysis rewrite, proved by an inductive invariant.
// The payload is the function's text before the rewrite, NUL, its text
// after, NUL, and the invariant: a uvarint count of entries, each a
// uvarint VReg and the varint bounds of its claimed interval (an absent
// VReg claims the full range). checkRangesPayload replays it without the
// analysis' fixpoint iteration, widening or narrowing (Besson, Jensen and
// Pichardie, "Proof-carrying code from certified abstract interpretation
// and fixpoint compression", TCS 2006): it checks that the invariant is
// inductive — one pass over the reachable blocks — and that it justifies
// every difference between the two texts.
const relRanges = "ranges"

// rangesWithClaim runs analyzeRanges and records its relRanges claim.
func rangesWithClaim(fn *Function, rep *Report) bool {
	before := fn.appendText(nil)
	vals := analyzeRanges(fn, rep)
	if vals == nil {
		return false
	}
	payload := rangesPayload(before, fn, vals)
	rep.ruleClaims = append(rep.ruleClaims, ruleClaim{relation: relRanges, lhs: payload})
	return true
}

// rangesPayload is the relRanges payload of the rewrite of the function
// with text before into after, justified by the invariant vals.
func rangesPayload(before []byte, after *Function, vals []interval) []byte {
	payload := append(after.appendText(append(before, 0)), 0)
	n := 0
	for _, r := range vals {
		if r != fullRange {
			n++
		}
	}
	payload = binary.AppendUvarint(payload, uint64(n))
	for id, r := range vals {
		if r != fullRange {
			payload = binary.AppendUvarint(payload, uint64(id))
			payload = binary.AppendVarint(binary.AppendVarint(payload, r.lo), r.hi)
		}
	}
	return payload
}

// checkRangesPayload checks a relRanges claim. Both functions must be in
// SSA form with the same header and entry block. The invariant may only
// claim ranges of values defined in reachable blocks, and each claim must
// contain the range of its definition evaluated over the claimed ranges
// of its operands, refined by the branch conditions on the dominating
// edges (for a phi, on each incoming edge) — the induction step; values
// read before any claimed value is defined are unknown, the base case.
// By induction over executions every value then lies in its claim. The
// after text must equal the before text except for what the invariant
// proves: a checked operation whose result fits becomes wrapping, a
// comparison with a single possible result is replaced by it, a decided
// conditional branch becomes a jump to the taken side, and blocks and phi
// arguments no longer reachable are dropped.
func checkRangesPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("backend: ranges claim: "+format, args...)
	}
	beforeText, rest, ok := bytes.Cut(payload, []byte{0})
	afterText, inv, ok2 := bytes.Cut(rest, []byte{0})
	if !ok || !ok2 {
		return fail("want before, after and invariant")
	}
	before, err := ParseFunction(string(beforeText))
	if err != nil {
		return fail("%w", err)
	}
	after, err := ParseFunction(string(afterText))
	if err != nil {
		return fail("%w", err)
	}
	if beforeHash != (hash.Hash{}) && before.Hash() != beforeHash {
		return fail("before function does not match claim digest")
	}
	if afterHash != (hash.Hash{}) && after.Hash() != afterHash {
		return fail("after function does not match claim digest")
	}
	if err := verifySSA(before); err != nil {
		return fail("%w", err)
	}
	if err := verifySSA(after); err != nil {
		return fail("%w", err)
	}
	if !bytes.Equal(before.appendHeader(nil), after.appendHeader(nil)) || before.Blocks[0].Label != after.Blocks[0].Label {
		return fail("the rewrite changed the function's header or entry")
	}
	ra := newRangeAnalysis(before, fullRange)
	if ra == nil {
		return fail("no reachable block")
	}
	defined := make([]bool, len(ra.vals))
	for _, b := range ra.cfg.rpo {
		for _, inst := range before.Blocks[b].Insts {
			if inst.Dst.Kind == VReg {
				defined[inst.Dst.ID] = true
			}
		}
	}
	n, k := binary.Uvarint(inv)
	if k <= 0 {
		return fail("bad invariant")
	}
	inv = inv[k:]
	prev := -1
	for range n {
		id, k := binary.Uvarint(inv)
		if k <= 0 {
			return fail("bad invariant")
		}
		inv = inv[k:]
		lo, k := binary.Varint(inv)
		if k <= 0 {
			return fail("bad invariant")
		}
		inv = inv[k:]
		hi, k := binary.Varint(inv)
		if k <= 0 {
			return fail("bad invariant")
		}
		inv = inv[k:]
		if id >= uint64(len(defined)) || int(id) <= prev || !defined[id] {
			return fail("claim on v%d, which no reachable instruction defines in order", id)
		}
		prev = int(id)
		ra.vals[id] = interval{lo, hi}
	}
	if len(inv) != 0 {
		return fail("trailing invariant bytes")
	}
	for _, b := range ra.cfg.rpo {
		facts := ra.blockFacts(b)
		for ii := range before.Blocks[b].Insts {
			inst := &before.Blocks[b].Insts[ii]
			if inst.Dst.Kind != VReg {
				continue
			}
			r, claim := ra.eval(inst, b, facts), ra.vals[inst.Dst.ID]
			if !r.empty() && (claim.empty() || r.lo < claim.lo || r.hi > claim.hi) {
				return fail("%s: v%d evaluates to [%d, %d], outside its claim [%d, %d]",
					before.Blocks[b].Label, inst.Dst.ID, r.lo, r.hi, claim.lo, claim.hi)
			}
		}
	}
	return ra.checkRewrite(after)
}

// checkRewrite checks that after is ra's function rewritten as
// checkRangesPayload describes, under ra's (checked) invariant.
func (ra *rangeAnalysis) checkRewrite(after *Function) error {
	before := ra.fn
	fail := func(label, format string, args ...any) error {
		return fmt.Errorf("backend: ranges claim: %s: %s", label, fmt.Sprintf(format, args...))
	}
	afterDefs := map[int]bool{}
	preds := map[string]map[string]bool{}
	for bi := range after.Blocks {
		b := &after.Blocks[bi]
		for _, inst := range b.Insts {
			if inst.Dst.Kind == VReg {
				afterDefs[inst.Dst.ID] = true
			}
		}
		for _, s := range successorLabels(&b.Term) {
			if preds[s] == nil {
				preds[s] = map[string]bool{}
			}
			preds[s][b.Label] = true
		}
	}
	// A comparison the rewrite deleted is replaced by its one value.
	kept := map[string]bool{}
	for bi := range after.Blocks {
		kept[after.Blocks[bi].Label] = true
	}
	subst := substitution{}
	for _, b := range ra.cfg.rpo {
		if !kept[before.Blocks[b].Label] {
			continue
		}
		for _, inst := range before.Blocks[b].Insts {
			if inst.Dst.Kind != VReg || afterDefs[inst.Dst.ID] {
				continue
			}
			r := ra.vals[inst.Dst.ID]
			if !isSetOp(inst.Op) || r.lo != r.hi {
				return fail(before.Blocks[b].Label, "v%d removed without a single claimed value", inst.Dst.ID)
			}
			subst[inst.Dst.ID] = immediate(uint64(r.lo))
		}
	}
	rewrite := func(v *Value) { *v = subst.resolve(*v) }
	for bi := range after.Blocks {
		got := &after.Blocks[bi]
		b, ok := ra.cfg.index[got.Label]
		if !ok {
			return fail(got.Label, "block not in the original function")
		}
		orig := &before.Blocks[b]
		if orig.Cold != got.Cold || orig.Hot != got.Hot {
			return fail(got.Label, "block attributes changed")
		}
		var facts []rangeFact
		if ra.cfg.reachable(b) {
			facts = ra.blockFacts(b)
		}
		j := 0
		for ii := range orig.Insts {
			inst := &orig.Insts[ii]
			if _, folded := subst[inst.Dst.ID]; folded && inst.Dst.Kind == VReg {
				continue
			}
			if j == len(got.Insts) {
				return fail(got.Label, "instruction %d removed", ii)
			}
			g := &got.Insts[j]
			j++
			want := *inst
			want.Args = slices.Clone(inst.Args)
			if inst.Phi != nil {
				want.Phi = make([]PhiArg, 0, len(inst.Phi))
				for _, arg := range inst.Phi {
					if preds[got.Label][arg.Pred] {
						want.Phi = append(want.Phi, arg)
					}
				}
			}
			forEachUse(&want, rewrite)
			if isCheckedOp(inst.Op) && g.Op == wrapping(inst.Op) {
				if !ra.cfg.reachable(b) || !ra.fitsAt(inst, facts) {
					return fail(got.Label, "instruction %d: overflow check removed without proof", ii)
				}
				want.Op = g.Op
			}
			if want.Op != g.Op || want.Cmp != g.Cmp || want.Dst != g.Dst || want.A != g.A || want.B != g.B ||
				want.C != g.C || want.D != g.D || want.Target != g.Target || !slices.Equal(want.Args, g.Args) || !slices.Equal(want.Phi, g.Phi) {
				return fail(got.Label, "instruction %d changed beyond the proved rewrites", ii)
			}
		}
		if j != len(got.Insts) {
			return fail(got.Label, "instructions added")
		}
		want := orig.Term
		forEachTermUse(&want, rewrite)
		if orig.Term.Kind == TermIf && got.Term.Kind == TermBranch {
			if !ra.cfg.reachable(b) {
				return fail(got.Label, "branch folded in an unreachable block")
			}
			holds, ok := ra.decideTerm(&orig.Term, facts)
			if !ok {
				return fail(got.Label, "branch folded without proof")
			}
			live := orig.Term.Then
			if !holds {
				live = orig.Term.Else
			}
			want = Term{Kind: TermBranch, Then: live}
		}
		if want != got.Term {
			return fail(got.Label, "terminator changed beyond the proved rewrites")
		}
	}
	return nil
}
