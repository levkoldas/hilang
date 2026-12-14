package backend

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/bv"
)

// Loop vectorization over arena arrays (vectorize) with SIMD instruction
// selection by synthesis (simd-synth).
//
// A canonical counted loop
//
//	head: k = φ(pre: 0, body: k+1); if k < n then body else exit
//	body: loads x = a[k] (and y = b[k]); a small expression; store d[k]
//
// whose index does not escape is split: an OpVector instruction in the
// preheader processes the first n & ~(L−1) elements (none when n < 0) L
// 64-bit lanes at a time, where L is the lane count of the target CPU's vectors
// (vectorLanes), and the original scalar loop, started at n & ~(L−1),
// handles the remaining elements — the epilogue is the program's own
// loop, so it is correct by construction. Fill (d[k] = c) and copy (d[k] = a[k]) are the
// two lane-free idioms.
//
// For an expression the body computes, the vector program is synthesized
// in the manner of Minotaur (Liu et al., "Minotaur: A SIMD-Oriented
// Synthesizing Superoptimizer", OOPSLA 2024): candidate sequences of at
// most two lane operations from the target's instruction catalogue are
// enumerated over the operands {x, y, c}, and a candidate is accepted
// only when the BDD prover shows its lane semantics equal to the scalar
// body for every 64-bit input.
//
// Legality: the destination's allocation differs from every source's, or
// the destination is a source at the same index (an in-place
// elementwise update). Targets: x86-64 (SSE2, or AVX2 with four lanes),
// AArch64 (NEON) and Wasm (SIMD128); RV64GC has no vector unit and keeps
// the scalar loop.

// laneOp is one catalogue entry: a 64-bit lane operation.
type laneOp struct {
	name  string // add, sub, and, or, xor, shl, sar
	shift uint64 // immediate for shl/sar
}

func targetLaneOps(t Target) []laneOp {
	ops := []laneOp{{name: "add"}, {name: "sub"}, {name: "and"}, {name: "or"}, {name: "xor"}}
	// A 64-bit lane multiply: SIMD128 has i64x2.mul; x86-64 composes it
	// from pmuludq and NEON from 32-bit products (neonMul64).
	ops = append(ops, laneOp{name: "mul"})
	for s := uint64(1); s < 64; s++ {
		ops = append(ops, laneOp{name: "shl", shift: s})
		if t != X86_64 { // SSE2 has no 64-bit arithmetic right shift
			ops = append(ops, laneOp{name: "sar", shift: s})
		}
	}
	return ops
}

func vectorTarget(t Target) bool {
	return t == X86_64 || t == "" || t == AArch64 || t == WASM32 || t == WASM64
}

// vectorLanes is the number of 64-bit lanes of the target CPU's widest
// integer vectors: four in a 256-bit AVX2 register, two in the 128-bit
// SSE2, NEON and SIMD128 ones.
func vectorLanes(t Target, cpu Features) int {
	if (t == X86_64 || t == "") && cpu.Has(FeatureAVX2) {
		return 4
	}
	return 2
}

// vectorStep is one instruction of a synthesized program: dst = op(a, b);
// operands are "x", "y", "c" or "t0".
type vectorStep struct {
	op   laneOp
	a, b string
}

func (s vectorStep) String() string {
	if s.op.name == "shl" || s.op.name == "sar" {
		return s.op.name + strconv.FormatUint(s.op.shift, 10) + " " + s.a
	}
	return s.op.name + " " + s.a + " " + s.b
}

// encodeProgram renders a program for OpVector's Target field.
func encodeProgram(kind string, steps []vectorStep) string {
	parts := make([]string, len(steps))
	for i, s := range steps {
		parts[i] = s.String()
	}
	return kind + ":" + strings.Join(parts, ";")
}

func decodeProgram(target string) (string, []vectorStep, error) {
	kind, rest, _ := strings.Cut(target, ":")
	var steps []vectorStep
	for _, part := range strings.Split(rest, ";") {
		if part == "" {
			continue
		}
		f := strings.Fields(part)
		var s vectorStep
		switch {
		case strings.HasPrefix(f[0], "shl") || strings.HasPrefix(f[0], "sar"):
			n, err := strconv.ParseUint(f[0][3:], 10, 64)
			if err != nil || len(f) != 2 {
				return "", nil, fmt.Errorf("bad vector step %q", part)
			}
			s = vectorStep{op: laneOp{name: f[0][:3], shift: n}, a: f[1]}
		case len(f) == 3:
			s = vectorStep{op: laneOp{name: f[0]}, a: f[1], b: f[2]}
		default:
			return "", nil, fmt.Errorf("bad vector step %q", part)
		}
		steps = append(steps, s)
	}
	return kind, steps, nil
}

// laneExpr is a candidate's lane semantics over x (var 0), y (var 1), c
// (var 2).
func laneExpr(steps []vectorStep) *bv.Expr {
	vals := map[string]*bv.Expr{"x": bv.Var(0), "y": bv.Var(1), "c": bv.Var(2)}
	var last *bv.Expr
	for _, s := range steps {
		switch s.op.name {
		case "shl", "sar":
			last = bv.Shift(s.op.name, vals[s.a], s.op.shift)
		default:
			last = bv.Bin(s.op.name, vals[s.a], vals[s.b])
		}
		vals["t0"] = last
	}
	return last
}

// programCost is a lane program's cost: a 64-bit lane multiply is an
// instruction sequence on x86-64 (pmuludq) and AArch64 (neonMul64).
func programCost(steps []vectorStep) int {
	cost := 0
	for _, s := range steps {
		cost++
		if s.op.name == "mul" {
			cost += 3
		}
	}
	return cost
}

// directProgram is the scalar body's own computation of v as a lane
// program, when it is a chain of the target's lane operations over the
// loaded sources (x, y: the lane variables of sourceVar), the loop
// invariant c and the previous step's result t0. Its lane semantics are
// the scalar body's by construction, step for step, which is also what
// the strip-mining proof matches (stripmine.go).
const (
	vecSynthBDDLimit    = 1 << 16
	vecIdentityBDDLimit = 1 << 10
)

func laneOpCommutative(name string) bool {
	switch name {
	case "add", "mul", "and", "or", "xor":
		return true
	}
	return false
}

func directProgram(v Value, defs map[int]*Inst, sourceVar map[int]int, sources int, inv Value, cat []laneOp) ([]vectorStep, bool) {
	visiting := map[int]bool{}
	var walk func(v Value) (string, []vectorStep, bool)
	walk = func(v Value) (string, []vectorStep, bool) {
		if v.Kind == VReg {
			if id, ok := sourceVar[v.ID]; ok {
				return [...]string{"x", "y"}[id], nil, true
			}
			if d := defs[v.ID]; d != nil {
				if visiting[v.ID] {
					return "", nil, false
				}
				visiting[v.ID] = true
				defer delete(visiting, v.ID)
				if d.Op == OpMov {
					return walk(d.A)
				}
				op := laneOp{name: bvOpName(d.Op)}
				a, sa, ok := walk(d.A)
				if !ok {
					return "", nil, false
				}
				step := vectorStep{op: op, a: a}
				steps := sa
				if d.Op == OpShl || d.Op == OpSar {
					if d.B.Kind != Immediate {
						return "", nil, false
					}
					step.op.shift = d.B.Imm
				} else {
					b, sb, ok := walk(d.B)
					if !ok || len(sa) > 0 && len(sb) > 0 {
						return "", nil, false // t0 holds one intermediate
					}
					step.b = b
					steps = append(steps, sb...)
				}
				if !slices.Contains(cat, step.op) {
					return "", nil, false
				}
				return "t0", append(steps, step), true
			}
		}
		// The invariant travels in the vector instruction's C operand,
		// which a second source occupies.
		if v == inv && inv.Kind != NoValue && sources < 2 {
			return "c", nil, true
		}
		return "", nil, false
	}
	_, steps, ok := walk(v)
	return steps, ok && len(steps) > 0
}

// synthesize finds a program of at most two lane operations equal to
// goal, enumerating candidates in order of length. direct, when not nil,
// is the scalar body's own program (directProgram): a candidate is taken
// over it only when it is cheaper.
func synthesize(goal *bv.Expr, operands []string, direct []vectorStep, t Target) ([]vectorStep, bool) {
	if direct != nil && programCost(direct) == 1 {
		return direct, true // nothing is cheaper than one lane operation
	}
	cat := targetLaneOps(t)
	// Candidates are first tested on fixed inputs (cheap, and almost every
	// wrong candidate fails there); only survivors go to the BDD prover.
	samples := [][]uint64{{0, 0, 0}, {1, 2, 3}, {^uint64(0), 7, 1 << 63}, {0x5555, 0xaaaa, 0xff00ff},
		{12345, 678, 9}, {1 << 40, 3, 1 << 20}, {0x0123456789abcdef, 0xfedcba9876543210, 42}}
	want := make([]uint64, len(samples))
	for i, in := range samples {
		want[i] = bv.Eval(goal, in)
	}
	try := func(steps []vectorStep) bool {
		if direct != nil && programCost(steps) >= programCost(direct) {
			return false
		}
		e := laneExpr(steps)
		if e == nil {
			return false
		}
		for i, in := range samples {
			if bv.Eval(e, in) != want[i] {
				return false
			}
		}
		_, ok := bv.Equivalent(e, goal, vecSynthBDDLimit)
		return ok
	}
	var one []vectorStep
	for _, op := range cat {
		comm := laneOpCommutative(op.name)
		for ai, a := range operands {
			if op.name == "shl" || op.name == "sar" {
				one = append(one, vectorStep{op: op, a: a})
				continue
			}
			startB := 0
			if comm {
				startB = ai
			}
			for _, b := range operands[startB:] {
				one = append(one, vectorStep{op: op, a: a, b: b})
			}
		}
	}
	for _, s := range one {
		if try([]vectorStep{s}) {
			return []vectorStep{s}, true
		}
	}
	second := append([]string{"t0"}, operands...)
	for _, s := range one {
		for _, op := range cat {
			for _, b := range second {
				var s2 vectorStep
				if op.name == "shl" || op.name == "sar" {
					if b != "t0" {
						continue
					}
					s2 = vectorStep{op: op, a: "t0"}
				} else {
					s2 = vectorStep{op: op, a: "t0", b: b}
				}
				if try([]vectorStep{s, s2}) {
					return []vectorStep{s, s2}, true
				}
			}
		}
	}
	return direct, direct != nil
}

// vectorizeLoops rewrites canonical counted loops; it reports a change.
func vectorizeLoops(fn *Function, target Target, lanes int, rep *Report) bool {
	if !vectorTarget(target) {
		return false
	}
	changed := false
	for {
		c := analyzeCFG(fn)
		done := true
		for h := range fn.Blocks {
			if c.reachable(h) && vectorizeAt(fn, c, h, target, lanes, rep) {
				changed, done = true, false
				break
			}
		}
		if done {
			return changed
		}
	}
}

func vectorizeAt(fn *Function, c *cfgInfo, h int, target Target, lanes int, rep *Report) bool {
	hb := &fn.Blocks[h]
	if hb.Term.Kind != TermIf || len(c.pred[h]) != 2 || len(hb.Insts) < 1 || len(hb.Insts) > 2 {
		return false
	}
	canonicalLoopTest(&hb.Term, hb.Insts)
	if hb.Term.Cmp != CondLt {
		return false
	}
	// The counter phi, and for a reduction the accumulator phi.
	var phi, accPhi *Inst
	for i := range hb.Insts {
		switch inst := &hb.Insts[i]; {
		case inst.Op != OpPhi || len(inst.Phi) != 2:
			return false
		case inst.Dst == hb.Term.A:
			phi = inst
		default:
			accPhi = inst
		}
	}
	if phi == nil {
		return false
	}
	k := phi.Dst
	body := c.index[hb.Term.Then]
	bb := &fn.Blocks[body]
	if bb.Term.Kind != TermBranch || bb.Term.Then != hb.Label || len(c.pred[body]) != 1 {
		return false
	}
	pre := -1
	var start, next Value
	for _, in := range phi.Phi {
		switch in.Pred {
		case bb.Label:
			next = in.Value
		default:
			pre, start = c.index[in.Pred], in.Value
		}
	}
	n := hb.Term.B
	if pre < 0 || start != immediate(0) || fn.Blocks[pre].Term.Kind != TermBranch || n.Kind == NoValue {
		return false
	}
	// A constant bound below one vector leaves the vector part empty: the
	// scalar loop is the whole loop. (Rewriting it would also leave the
	// counter starting at 0, so the loop would match again forever.)
	if n.Kind == Immediate && int64(n.Imm) < int64(lanes) {
		return false
	}
	defs := map[int]*Inst{}
	for i := range bb.Insts {
		if bb.Insts[i].Dst.Kind == VReg {
			defs[bb.Insts[i].Dst.ID] = &bb.Insts[i]
		}
	}
	// n and the stored invariant must not be defined in the loop.
	inLoop := func(v Value) bool { _, ok := defs[v.ID]; return v.Kind == VReg && (ok || v == k) }
	if inLoop(n) {
		return false
	}
	// A reduction's accumulator: acc' = acc ⊕ e with ⊕ associative and
	// commutative, so lanes may be combined in any order.
	var acc, accNext, accInit Value
	var accOp *Inst
	if accPhi != nil {
		acc = accPhi.Dst
		for _, in := range accPhi.Phi {
			if in.Pred == bb.Label {
				accNext = in.Value
			} else {
				accInit = in.Value
			}
		}
		accOp = defs[accNext.ID]
		if accNext.Kind != VReg || accOp == nil || reductionName(accOp.Op) == "" {
			return false
		}
		if accOp.B == acc {
			accOp.A, accOp.B = accOp.B, accOp.A // ⊕ commutes
		}
		if accOp.A != acc || accOp.B == acc {
			return false
		}
	}
	// The body: loads at [·+k], pure ops, one store at [d+k] (none for a
	// reduction), k+1.
	var store *Inst
	loads := map[int]Value{} // load result → base
	for i := range bb.Insts {
		inst := &bb.Insts[i]
		switch {
		case inst.Op == OpLoad && inst.B == k:
			loads[inst.Dst.ID] = inst.A
		case inst.Op == OpStore && inst.B == k && store == nil:
			store = inst
		case inst.Op == OpAdd && inst.A == k && inst.B == immediate(1) && inst.Dst == next:
		case isPureOp(inst.Op) && inst.Op != OpDiv && inst.Op != OpMod && inst.Op != OpSelect && !isSetOp(inst.Op) && !isCheckedOp(inst.Op):
			// Lanes wrap: a checked operation is vectorized only after
			// the range analysis proved it and made it wrapping.
		default:
			return false
		}
	}
	if next.Kind != VReg || (accPhi == nil) == (store == nil) || (store != nil && inLoop(store.A)) {
		return false
	}
	// The accumulator is read only by its update inside the loop.
	if accPhi != nil {
		for i := range bb.Insts {
			if inst := &bb.Insts[i]; inst != accOp {
				readsAcc := false
				forEachUse(inst, func(v *Value) { readsAcc = readsAcc || *v == acc || *v == accNext })
				if readsAcc {
					return false
				}
			}
		}
	}
	// k must not be used outside the loop (the scalar epilogue keeps its
	// own k) except through the loop's own uses.
	for bi := range fn.Blocks {
		if bi == h || bi == body {
			continue
		}
		used := false
		for ii := range fn.Blocks[bi].Insts {
			forEachUse(&fn.Blocks[bi].Insts[ii], func(v *Value) { used = used || *v == k || *v == next })
		}
		forEachTermUse(&fn.Blocks[bi].Term, func(v *Value) { used = used || *v == k || *v == next })
		if used {
			return false
		}
	}
	// Build the lane expression of the stored value.
	sources := []Value{}
	var inv Value
	sourceVar := map[int]int{}
	visitingExpr := map[int]bool{}
	var expr func(v Value) (*bv.Expr, bool)
	expr = func(v Value) (*bv.Expr, bool) {
		if v.Kind == VReg {
			if base, ok := loads[v.ID]; ok {
				id, seen := sourceVar[v.ID]
				if !seen {
					if len(sources) == 2 {
						return nil, false
					}
					id = len(sources)
					sourceVar[v.ID] = id
					sources = append(sources, base)
				}
				return bv.Var(id), true
			}
			if d := defs[v.ID]; d != nil {
				if visitingExpr[v.ID] {
					return nil, false
				}
				visitingExpr[v.ID] = true
				defer delete(visitingExpr, v.ID)
				a, ok := expr(d.A)
				if !ok {
					return nil, false
				}
				if d.Op == OpMov {
					return a, true
				}
				name := bvOpName(d.Op)
				if name == "" {
					return nil, false
				}
				if d.Op == OpShl || d.Op == OpSar {
					if d.B.Kind != Immediate {
						return nil, false
					}
					return bv.Shift(name, a, d.B.Imm), true
				}
				b, ok := expr(d.B)
				if !ok {
					return nil, false
				}
				return bv.Bin(name, a, b), true
			}
		}
		// Loop invariant: at most one, broadcast as c. The index itself
		// varies by lane and is not supported as an operand.
		if v == k || v == next || (inv.Kind != NoValue && inv != v) {
			return nil, false
		}
		inv = v
		return bv.Var(2), true
	}
	if accPhi != nil {
		direct := func(v Value) []vectorStep {
			steps, _ := directProgram(v, defs, sourceVar, len(sources), inv, targetLaneOps(target))
			return steps
		}
		return vectorizeReduction(fn, pre, phi, accPhi, accOp, accInit, n, expr, direct, &sources, &inv, target, lanes, rep)
	}
	goal, ok := expr(store.C)
	if !ok {
		return false
	}
	var program string
	switch {
	case len(sources) == 0:
		program = "fill:"
	case len(sources) == 1 && goal != nil && isIdentity(goal):
		program = "copy:"
	default:
		operands := []string{"x"}
		if len(sources) == 2 {
			operands = append(operands, "y")
		}
		if inv.Kind != NoValue {
			operands = append(operands, "c")
		}
		direct, _ := directProgram(store.C, defs, sourceVar, len(sources), inv, targetLaneOps(target))
		steps, ok := synthesize(goal, operands, direct, target)
		if !ok {
			return false
		}
		program = encodeProgram("map", steps)
		rep.SIMDSynthesized++
	}
	// Aliasing: the destination may only coincide with a source exactly.
	for _, s := range sources {
		if s != store.A && !distinctAllocations(fn, s, store.A) && !freshFor(fn, store.A, s) && !freshFor(fn, s, store.A) {
			return false
		}
	}
	// Rewrite: the preheader runs the vector op on the first n rounded down
	// to a multiple of the lane count; the loop starts there.
	pb := &fn.Blocks[pre]
	even := vectorCount(fn, pb, n, lanes)
	v := Inst{Op: OpVector, Dst: Value{}, A: store.A, D: even, Target: program}
	if len(sources) > 0 {
		v.B = sources[0]
	}
	if len(sources) > 1 {
		v.C = sources[1]
	} else if inv.Kind != NoValue {
		v.C = inv
	}
	if program == "fill:" {
		v.C = store.C
	}
	pb.Insts = append(pb.Insts, v)
	for i := range phi.Phi {
		if phi.Phi[i].Pred == pb.Label {
			phi.Phi[i].Value = even
		}
	}
	rep.LoopsVectorized++
	return true
}

// vectorCount appends to the preheader pb the number of elements the
// vector instruction processes for a loop over k < n: n rounded down to a
// multiple of lanes, and 0 for a negative n (the loop then runs no
// iteration, and the scalar loop starting at the count must not either).
// A constant n gives a constant; otherwise the sign test is a comparison
// the range analysis folds where a dominating test proves n ≥ 0.
func vectorCount(fn *Function, pb *Block, n Value, lanes int) Value {
	mask := ^uint64(lanes - 1)
	if n.Kind == Immediate {
		if int64(n.Imm) < 0 {
			return immediate(0)
		}
		return immediate(n.Imm & mask)
	}
	next := maxVReg(fn) + 1
	negative, rounded, count := regValue(next), regValue(next+1), regValue(next+2)
	pb.Insts = append(pb.Insts,
		Inst{Op: OpSetLt, Dst: negative, A: n, B: immediate(0)},
		Inst{Op: OpAnd, Dst: rounded, A: n, B: immediate(mask)},
		Inst{Op: OpSelect, Cmp: CondNe, Dst: count, A: negative, B: immediate(0), C: immediate(0), D: rounded})
	return count
}

// canonicalLoopTest rewrites a header test on a phi k against a bound into
// the equivalent `if k < n then stay else leave` (n ≤ k exits, n > k and
// k ≥ n likewise), the form vectorizeAt matches.
func canonicalLoopTest(t *Term, phis []Inst) {
	isPhi := func(v Value) bool {
		for i := range phis {
			if phis[i].Dst == v {
				return true
			}
		}
		return false
	}
	switch {
	case t.Cmp == CondLe && isPhi(t.B) && !isPhi(t.A): // n ≤ k: leave
		t.Cmp, t.A, t.B, t.Then, t.Else = CondLt, t.B, t.A, t.Else, t.Then
	case t.Cmp == CondGt && isPhi(t.B) && !isPhi(t.A): // n > k: stay
		t.Cmp, t.A, t.B = CondLt, t.B, t.A
	case t.Cmp == CondGe && isPhi(t.A) && !isPhi(t.B): // k ≥ n: leave
		t.Cmp, t.Then, t.Else = CondLt, t.Else, t.Then
	}
}

// reductionName is the lane operation of a reduction combining with op,
// or "" when op is not associative and commutative.
func reductionName(op Opcode) string {
	switch op {
	case OpAdd:
		return "add"
	case OpXor:
		return "xor"
	case OpOr:
		return "or"
	case OpAnd:
		return "and"
	}
	return ""
}

// reduceIdentity is the identity of a reduction's combining operation.
func reduceIdentity(name string) uint64 {
	if name == "and" {
		return ^uint64(0)
	}
	return 0
}

// vectorizeReduction rewrites acc = ⊕ e(a[k], …) over k < n: an OpVector
// in the preheader reduces the first n & ~(lanes−1) elements a vector at a
// time (each lane from the identity, combined at the end), the
// accumulator enters the scalar loop as init ⊕ that, and the loop
// finishes from n & ~(lanes−1).
func vectorizeReduction(fn *Function, pre int, phi, accPhi, accOp *Inst, accInit, n Value,
	expr func(Value) (*bv.Expr, bool), direct func(Value) []vectorStep, sources *[]Value, inv *Value, target Target, lanes int, rep *Report) bool {
	goal, ok := expr(accOp.B)
	if !ok || len(*sources) == 0 {
		return false
	}
	var steps []vectorStep
	if len(*sources) != 1 || inv.Kind != NoValue || !isIdentity(goal) {
		operands := []string{"x"}
		if len(*sources) == 2 {
			operands = append(operands, "y")
		}
		if inv.Kind != NoValue {
			operands = append(operands, "c")
		}
		if steps, ok = synthesize(goal, operands, direct(accOp.B), target); !ok {
			return false
		}
		rep.SIMDSynthesized++
	}
	name := reductionName(accOp.Op)
	pb := &fn.Blocks[pre]
	even := vectorCount(fn, pb, n, lanes)
	next := maxVReg(fn) + 1
	partial, start := Value{Kind: VReg, ID: next}, Value{Kind: VReg, ID: next + 1}
	v := Inst{Op: OpVector, Dst: partial, B: (*sources)[0], D: even, Target: encodeProgram("reduce-"+name, steps)}
	if len(*sources) > 1 {
		v.C = (*sources)[1]
	} else if inv.Kind != NoValue {
		v.C = *inv
	}
	pb.Insts = append(pb.Insts, v, Inst{Op: accOp.Op, Dst: start, A: accInit, B: partial})
	for i := range phi.Phi {
		if phi.Phi[i].Pred == pb.Label {
			phi.Phi[i].Value = even
		}
	}
	for i := range accPhi.Phi {
		if accPhi.Phi[i].Pred == pb.Label {
			accPhi.Phi[i].Value = start
		}
	}
	rep.LoopsVectorized++
	return true
}

// reduction reports the combining operation of a reduce program, or "".
func reduction(kind string) string {
	name, ok := strings.CutPrefix(kind, "reduce-")
	if !ok {
		return ""
	}
	return name
}

// distinctAllocations reports whether a and b are addresses derived from
// different OpAlloc results.
func distinctAllocations(fn *Function, a, b Value) bool {
	def := map[int]*Inst{}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if d := &fn.Blocks[bi].Insts[ii]; d.Dst.Kind == VReg {
				def[d.Dst.ID] = d
			}
		}
	}
	root := func(v Value) int {
		seen := map[int]bool{}
		for v.Kind == VReg && !seen[v.ID] {
			seen[v.ID] = true
			d := def[v.ID]
			switch {
			case d == nil:
				return -1
			case d.Op == OpAlloc:
				return v.ID
			case (d.Op == OpAdd || d.Op == OpSub) && d.B.Kind == Immediate, d.Op == OpMov:
				v = d.A
			default:
				return -1
			}
		}
		return -1
	}
	ra, rb := root(a), root(b)
	return ra >= 0 && rb >= 0 && ra != rb
}

// freshFor reports whether a is derived from an allocation made in fn
// that b does not depend on: memory allocated in the function cannot be
// reached through a value computed without it.
func freshFor(fn *Function, a, b Value) bool {
	def := map[int]*Inst{}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if d := &fn.Blocks[bi].Insts[ii]; d.Dst.Kind == VReg {
				def[d.Dst.ID] = d
			}
		}
	}
	alloc := -1
	visited := map[int]bool{}
	for v := a; v.Kind == VReg && !visited[v.ID]; {
		visited[v.ID] = true
		d := def[v.ID]
		if d == nil {
			break
		}
		if d.Op == OpAlloc {
			alloc = v.ID
			break
		}
		if !((d.Op == OpAdd || d.Op == OpSub) && d.B.Kind == Immediate) && d.Op != OpMov {
			break
		}
		v = d.A
	}
	if alloc < 0 {
		return false
	}
	seen := map[int]bool{}
	var depends func(v Value) bool
	depends = func(v Value) bool {
		if v.Kind != VReg || seen[v.ID] {
			return false
		}
		seen[v.ID] = true
		if v.ID == alloc {
			return true
		}
		d := def[v.ID]
		if d == nil {
			return false
		}
		if d.Op == OpLoad || d.Op == OpCall {
			return true // a value read from memory or returned may carry it
		}
		found := false
		forEachUse(d, func(u *Value) { found = found || depends(*u) })
		return found
	}
	return !depends(b)
}

// isIdentity proves goal ≡ x (lane input 0).
func isIdentity(goal *bv.Expr) bool {
	_, ok := bv.Equivalent(goal, bv.Var(0), vecIdentityBDDLimit)
	return ok
}
