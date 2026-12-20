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
// loop, so it is correct by construction. On RISC-V with the vector
// extension the vector loop is vector-length agnostic (RVV 1.0 strip
// mining by vsetvli): it processes all max(n, 0) elements whatever the
// hardware's vector length, and the scalar loop runs no iteration. Fill
// (d[k] = c) and copy (d[k] = a[k]) are the two lane-free idioms.
//
// Lanes hold 64-bit words: integers, or binary64 values (C13 stores a
// Float as its bits), so a lane program may mix the integer operations
// with fadd, fsub, fmul, fdiv and fsqrt (addpd…sqrtpd, NEON fadd…fsqrt
// .2d, f64x2.*, vfadd…vfsqrt). A binary64 lane operation is the same IEEE
// operation, with the same rounding, as the scalar one it replaces, in
// the same operand order, so a float map is exact.
//
// Loop invariants (registers or constants, integer or binary64) are
// broadcast to every lane once before the loop: the first in the C
// operand when no second source occupies it (lane operand c), the others
// in Args (c1 … c8), up to the target's vectorInvariants. So x·3.0 + 1.0
// is fmul x c; fadd t0 c1.
//
// For an integer expression the body computes, the vector program is synthesized
// in the manner of Minotaur (Liu et al., "Minotaur: A SIMD-Oriented
// Synthesizing Superoptimizer", OOPSLA 2024): candidate sequences of at
// most two lane operations from the target's instruction catalogue are
// enumerated over the operands {x, y, c, c1, …}, and a candidate is accepted
// only when the BDD prover shows its lane semantics equal to the scalar
// body for every 64-bit input. A program with binary64 operations is the
// scalar body's own chain of lane operations (directProgram).
//
// Reductions: an accumulator combined by an associative and commutative
// integer operation (add, xor, or, and) is reduced lane-wise from the
// identity and combined at the end. Binary64 addition and multiplication
// are not associative, and no law can make them so (a law is a proved
// equation, and (a + b) + c = a + (b + c) is false in IEEE 754), so a
// float accumulator is folded in order instead: the lanes are computed a
// vector at a time and folded into the accumulator one after the other,
// element 0 first (`fold-fadd`, `fold-fsub`, `fold-fmul`; vfredosum, the
// ordered sum, on RISC-V). The fold starts from the loop's own initial
// value (the A operand), so the result is bit for bit the scalar loop's.
//
// Legality: the destination's allocation differs from every source's, or
// the destination is a source at the same index (an in-place
// elementwise update). Targets: x86-64 (SSE2, or AVX2 with four lanes),
// AArch64 (NEON), Wasm (SIMD128) and RISC-V with V; RV64GC without V has
// no vector unit and keeps the scalar loop.

// laneOp is one catalogue entry: a 64-bit lane operation.
type laneOp struct {
	name  string // add, sub, and, or, xor, mul, shl, sar; fadd, fsub, fmul, fdiv, fsqrt
	shift uint64 // immediate for shl/sar
}

// floatLaneOps are the binary64 lane operations and their scalar opcodes;
// fsqrt reads its first operand only.
var floatLaneOps = map[string]Opcode{"fadd": OpFAdd, "fsub": OpFSub, "fmul": OpFMul, "fdiv": OpFDiv, "fsqrt": OpFSqrt}

// laneName is the lane operation computing op on one lane, or "".
func laneName(op Opcode) string {
	for name, f := range floatLaneOps {
		if f == op {
			return name
		}
	}
	return bvOpName(op)
}

func targetLaneOps(t Target) []laneOp {
	ops := []laneOp{{name: "add"}, {name: "sub"}, {name: "and"}, {name: "or"}, {name: "xor"}}
	// A 64-bit lane multiply: SIMD128 has i64x2.mul and RVV vmul.vv;
	// x86-64 composes it from pmuludq and NEON from 32-bit products
	// (neonMul64).
	ops = append(ops, laneOp{name: "mul"})
	for s := uint64(1); s < 64; s++ {
		ops = append(ops, laneOp{name: "shl", shift: s})
		if t != X86_64 { // SSE2 has no 64-bit arithmetic right shift
			ops = append(ops, laneOp{name: "sar", shift: s})
		}
	}
	for _, name := range []string{"fadd", "fsub", "fmul", "fdiv", "fsqrt"} {
		ops = append(ops, laneOp{name: name})
	}
	return ops
}

// vectorTarget reports whether the target CPU has a vector unit the
// vectorizer selects code for.
func vectorTarget(t Target, cpu Features) bool { return vectorLanes(t, cpu) > 0 }

// vectorLanes is the number of 64-bit lanes of the target CPU's widest
// integer vectors: four in a 256-bit AVX2 register, two in the 128-bit
// SSE2, NEON and SIMD128 ones; 1 for RVV, whose loops are
// vector-length agnostic (any element count is a whole number of
// strips), and 0 for a CPU without vectors.
func vectorLanes(t Target, cpu Features) int {
	switch {
	case (t == X86_64 || t == "") && cpu.Has(FeatureAVX2):
		return 4
	case t == X86_64 || t == "" || t == AArch64 || t == WASM32 || t == WASM64:
		return 2
	case t == RISCV64 && cpu.Has(FeatureV):
		return 1
	}
	return 0
}

// vectorStores reports whether a vector instruction stores its lanes to
// A (fill, copy, map); a reduction or fold returns its result in Dst and
// reads A, a fold's initial accumulator, as a value.
func vectorStores(inst *Inst) bool {
	return !strings.HasPrefix(inst.Target, "reduce-") && !strings.HasPrefix(inst.Target, "fold-")
}

// vectorStep is one instruction of a synthesized program: dst = op(a, b)
// (fsqrt reads a only); operands are "x", "y", "c", "c1" … "c8" or "t0".
type vectorStep struct {
	op   laneOp
	a, b string
}

// maxVectorArgs bounds the loop invariants a vector instruction reads
// besides C: Args[i] is lane operand c(i+1).
const maxVectorArgs = 8

// vectorArg is the Args index of lane operand s (c1 … c8), or -1.
func vectorArg(s string) int {
	n, ok := strings.CutPrefix(s, "c")
	if !ok || n == "" || n[0] == '0' {
		return -1
	}
	i, err := strconv.Atoi(n)
	if err != nil || i < 1 || i > maxVectorArgs {
		return -1
	}
	return i - 1
}

func vectorArgName(i int) string { return "c" + strconv.Itoa(i+1) }

// vectorArgCount is the number of Args a program reads: its highest cN.
func vectorArgCount(steps []vectorStep) int {
	n := 0
	for _, st := range steps {
		n = max(n, vectorArg(st.a)+1, vectorArg(st.b)+1)
	}
	return n
}

// vectorInvariants is the number of loop invariants the target's vector
// loops broadcast, in all (C and Args) and in Args: next to c, the
// registers set aside for them (x86-64 XMM8–XMM15, which also hold a
// binary64 c and a fold's accumulator in place, and AArch64 v18–v25;
// RVV v0 and v28) or Wasm locals.
func vectorInvariants(t Target) (all, args int) {
	if t == RISCV64 {
		return 3, 2
	}
	return 7, 7
}

func (s vectorStep) String() string {
	switch s.op.name {
	case "shl", "sar":
		return s.op.name + strconv.FormatUint(s.op.shift, 10) + " " + s.a
	case "fsqrt":
		return s.op.name + " " + s.a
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

// laneOpcodes maps lane operations to the MIR opcodes computing one lane.
var laneOpcodes = map[string]Opcode{"add": OpAdd, "sub": OpSub, "and": OpAnd, "or": OpOr, "xor": OpXor,
	"mul": OpMul, "shl": OpShl, "sar": OpSar, "fadd": OpFAdd, "fsub": OpFSub, "fmul": OpFMul, "fdiv": OpFDiv, "fsqrt": OpFSqrt}

// vectorStrides are the element strides of a vector instruction's
// sources: lane j reads x = B[sx·j] and y = C[sy·j].
type vectorStrides [2]uint64

// unitStrides reads lane j of each source at element j.
var unitStrides = vectorStrides{1, 1}

// maxVectorStride bounds a source stride, so that the byte offset of a
// strided lane stays far inside the address space.
const maxVectorStride = 1 << 24

// decodeProgram parses the Target of an OpVector whose sources have unit
// strides (decodeStridedProgram); a strided one is an error.
func decodeProgram(target string) (string, []vectorStep, error) {
	kind, steps, strides, err := decodeStridedProgram(target)
	if err == nil && strides != unitStrides {
		err = fmt.Errorf("vector %q: strided sources unsupported", target)
	}
	return kind, steps, err
}

// stridedKind is the kind of a reduction whose sources have strides st:
// kind@sx,sy (kind itself for unit strides).
func stridedKind(kind string, st vectorStrides) string {
	if st == unitStrides {
		return kind
	}
	return kind + "@" + strconv.FormatUint(st[0], 10) + "," + strconv.FormatUint(st[1], 10)
}

// decodeStridedProgram parses OpVector's Target: a kind (fill, copy, map,
// reduce-⊕ with ⊕ ∈ {add, xor, or, and}, fold-⊖ with ⊖ ∈ {fadd, fsub,
// fmul}), for a reduction optionally followed by @sx,sy, its sources'
// strides (1 ≤ s ≤ maxVectorStride, not both 1), and its lane program.
func decodeStridedProgram(target string) (string, []vectorStep, vectorStrides, error) {
	kind, rest, _ := strings.Cut(target, ":")
	strides := unitStrides
	if k, st, ok := strings.Cut(kind, "@"); ok {
		sx, sy, ok := strings.Cut(st, ",")
		x, errX := strconv.ParseUint(sx, 10, 64)
		y, errY := strconv.ParseUint(sy, 10, 64)
		if !ok || errX != nil || errY != nil || x < 1 || y < 1 || x > maxVectorStride || y > maxVectorStride ||
			x == 1 && y == 1 || reduction(k) == "" || strconv.FormatUint(x, 10) != sx || strconv.FormatUint(y, 10) != sy {
			return "", nil, vectorStrides{}, fmt.Errorf("bad vector strides %q", kind)
		}
		kind, strides = k, vectorStrides{x, y}
	}
	steps, err := parseSteps(kind, rest)
	if err != nil {
		return "", nil, vectorStrides{}, err
	}
	if strides[1] != 1 && !slices.ContainsFunc(steps, func(s vectorStep) bool { return s.a == "y" || s.b == "y" }) {
		return "", nil, vectorStrides{}, fmt.Errorf("vector %q: a stride for y, which it does not read", target)
	}
	return kind, steps, strides, nil
}

// parseSteps parses the lane program rest of a vector kind.
func parseSteps(kind, rest string) ([]vectorStep, error) {
	switch {
	case kind == "fill" || kind == "copy" || kind == "map":
	case reduction(kind) != "" && reductionOpcode(reduction(kind)) != 0:
	case fold(kind) != "" && foldOpcode(fold(kind)) != 0:
	default:
		return nil, fmt.Errorf("bad vector kind %q", kind)
	}
	operand := func(s string) bool { return s == "x" || s == "y" || s == "c" || s == "t0" || vectorArg(s) >= 0 }
	var steps []vectorStep
	for _, part := range strings.Split(rest, ";") {
		if part == "" {
			continue
		}
		f := strings.Fields(part)
		var s vectorStep
		switch {
		case len(f) == 2 && (strings.HasPrefix(f[0], "shl") || strings.HasPrefix(f[0], "sar")):
			n, err := strconv.ParseUint(f[0][3:], 10, 64)
			if err != nil || n == 0 || n > 63 {
				return nil, fmt.Errorf("bad vector step %q", part)
			}
			s = vectorStep{op: laneOp{name: f[0][:3], shift: n}, a: f[1]}
		case len(f) == 2 && f[0] == "fsqrt":
			s = vectorStep{op: laneOp{name: f[0]}, a: f[1]}
		case len(f) == 3 && f[0] != "shl" && f[0] != "sar" && f[0] != "fsqrt" && laneOpcodes[f[0]] != 0:
			s = vectorStep{op: laneOp{name: f[0]}, a: f[1], b: f[2]}
			if !operand(s.b) {
				return nil, fmt.Errorf("bad vector step %q", part)
			}
		default:
			return nil, fmt.Errorf("bad vector step %q", part)
		}
		if !operand(s.a) {
			return nil, fmt.Errorf("bad vector step %q", part)
		}
		steps = append(steps, s)
	}
	if kind == "map" && len(steps) == 0 || (kind == "fill" || kind == "copy") && len(steps) != 0 {
		return nil, fmt.Errorf("vector %s with %d steps", kind, len(steps))
	}
	return steps, nil
}

// laneVar is the variable of lane operand s in laneExpr: x 0, y 1, c 2,
// cN 2+N.
func laneVar(s string) int {
	switch s {
	case "x":
		return 0
	case "y":
		return 1
	case "c":
		return 2
	}
	return 3 + vectorArg(s)
}

// laneExpr is an integer candidate's lane semantics over its operands'
// variables (laneVar).
func laneExpr(steps []vectorStep) *bv.Expr {
	var last *bv.Expr
	val := func(s string) *bv.Expr {
		if s == "t0" {
			return last
		}
		return bv.Var(laneVar(s))
	}
	for _, s := range steps {
		switch s.op.name {
		case "shl", "sar":
			last = bv.Shift(s.op.name, val(s.a), s.op.shift)
		default:
			last = bv.Bin(s.op.name, val(s.a), val(s.b))
		}
	}
	return last
}

// laneEval computes one lane of a program over x, y, c and the
// invariants args (c1 …) with the scalar semantics of each step's opcode
// (a NaN result is the canonical quiet NaN, as the interpreter computes
// scalar binary64 operations); with no steps the lane is x.
func laneEval(steps []vectorStep, x, y, c uint64, args []uint64) uint64 {
	vals := [4]uint64{x, y, c}
	at := func(s string) uint64 {
		switch s {
		case "x":
			return vals[0]
		case "y":
			return vals[1]
		case "c":
			return vals[2]
		case "t0":
			return vals[3]
		case "":
			return 0 // the operand fsqrt and shifts do not read
		}
		return args[vectorArg(s)]
	}
	last := x
	for _, s := range steps {
		op := laneOpcodes[s.op.name]
		b := at(s.b)
		if op == OpShl || op == OpSar {
			b = s.op.shift
		}
		if isFloatOp(op) {
			last, _ = evalFloatInterp(op, at(s.a), b)
		} else {
			last, _ = evalOp(op, at(s.a), b)
		}
		vals[3] = last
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
// invariants (named by invName) and the previous step's result t0. Its lane semantics are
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

func directProgram(v Value, defs map[int]*Inst, sourceVar map[int]int, invName map[Value]string, cat []laneOp) ([]vectorStep, bool) {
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
				op := laneOp{name: laneName(d.Op)}
				a, sa, ok := walk(d.A)
				if !ok {
					return "", nil, false
				}
				step := vectorStep{op: op, a: a}
				steps := sa
				switch d.Op {
				case OpShl, OpSar:
					if d.B.Kind != Immediate {
						return "", nil, false
					}
					step.op.shift = d.B.Imm
				case OpFSqrt:
				default:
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
		if name, ok := invName[v]; ok {
			return name, nil, true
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
	// The enumeration grows with the square of the operands: beyond four
	// the body's own program stands.
	if len(operands) > 4 {
		return direct, direct != nil
	}
	cat := slices.DeleteFunc(targetLaneOps(t), func(op laneOp) bool { return floatLaneOps[op.name] != 0 })
	// Candidates are first tested on fixed inputs (cheap, and almost every
	// wrong candidate fails there); only survivors go to the BDD prover.
	samples := [][]uint64{{0, 0, 0}, {1, 2, 3}, {^uint64(0), 7, 1 << 63}, {0x5555, 0xaaaa, 0xff00ff},
		{12345, 678, 9}, {1 << 40, 3, 1 << 20}, {0x0123456789abcdef, 0xfedcba9876543210, 42}}
	vars := 3
	for _, o := range operands {
		vars = max(vars, laneVar(o)+1)
	}
	for i := range samples {
		for v := len(samples[i]); v < vars; v++ {
			samples[i] = append(samples[i], (samples[i][v-1]+uint64(v))*0x9e3779b97f4a7c15)
		}
	}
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

// vectorizeLoops rewrites canonical counted loops for a CPU with lanes
// 64-bit lanes (vectorLanes; 0 for none); it reports a change.
func vectorizeLoops(fn *Function, target Target, lanes int, rep *Report) bool {
	if lanes == 0 {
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

func vectorizeAt(fn *Function, c *cfgInfo, h int, target Target, lanes int, rep *Report) (vectorized bool) {
	hb := &fn.Blocks[h]
	if hb.Term.Kind != TermIf || len(c.pred[h]) != 2 || len(hb.Insts) < 1 || len(hb.Insts) > 2 {
		return false
	}
	// The canonical loop test and a commuted accumulator update are kept
	// only with the rewrite: a loop left scalar keeps its text, since the
	// pass then reports no change.
	term := hb.Term
	var commuted *Inst
	defer func() {
		if !vectorized {
			fn.Blocks[h].Term = term
			if commuted != nil {
				commuted.A, commuted.B = commuted.B, commuted.A
			}
		}
	}()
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
	// commutative, so lanes may be combined in any order; or a binary64
	// fold acc' = acc ⊖ e, combined in order with acc on the left.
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
		if accNext.Kind != VReg || accOp == nil {
			return false
		}
		switch {
		case reductionName(accOp.Op) != "":
			if accOp.B == acc {
				accOp.A, accOp.B = accOp.B, accOp.A // ⊕ commutes
				commuted = accOp
			}
		case foldName(accOp.Op) == "" || !foldSupported(target, foldName(accOp.Op)):
			return false
		}
		if accOp.A != acc || accOp.B == acc {
			return false
		}
	}
	// The body: loads at [·+k], pure ops, one store at [d+k] (none for a
	// reduction), k+1. A reduction or fold reads its sources at any
	// affine index s·k + o (o loop-invariant): from the pointer to
	// element o, with stride s (affineIndex; strides only for an integer
	// reduction gathered by AVX2).
	strided := accPhi != nil && reductionName(accOp.Op) != "" && target == X86_64 && lanes == 4
	var store *Inst
	loads := map[int]vecSource{} // load result → its source
	for i := range bb.Insts {
		inst := &bb.Insts[i]
		switch {
		case inst.Op == OpLoad && accPhi != nil:
			src, ok := affineIndex(inst.B, k, defs, inLoop)
			if !ok || inLoop(inst.A) || src.stride != 1 && !strided {
				return false
			}
			src.base = inst.A
			loads[inst.Dst.ID] = src
		case inst.Op == OpLoad && inst.B == k:
			loads[inst.Dst.ID] = vecSource{base: inst.A, stride: 1}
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
	// Build the lane expression of the stored value: a bit-vector
	// expression over the lanes, or nil when the lane computation has
	// binary64 operations (which the BDD prover does not model).
	var sources []vecSource
	var invs []Value // loop invariants in order of discovery
	invName := map[Value]string{}
	sourceVar := map[int]int{}
	visitingExpr := map[int]bool{}
	var expr func(v Value) (*bv.Expr, bool)
	expr = func(v Value) (*bv.Expr, bool) {
		if v.Kind == VReg {
			if src, ok := loads[v.ID]; ok {
				id, seen := sourceVar[v.ID]
				if !seen {
					if len(sources) == 2 {
						return nil, false
					}
					id = len(sources)
					sourceVar[v.ID] = id
					sources = append(sources, src)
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
				if floatLaneOps[laneName(d.Op)] != 0 {
					if d.Op != OpFSqrt {
						if _, ok := expr(d.B); !ok {
							return nil, false
						}
					}
					return nil, true
				}
				name := bvOpName(d.Op)
				if name == "" {
					return nil, false
				}
				if d.Op == OpShl || d.Op == OpSar {
					if d.B.Kind != Immediate {
						return nil, false
					}
					if a == nil {
						return nil, true
					}
					return bv.Shift(name, a, d.B.Imm), true
				}
				b, ok := expr(d.B)
				if !ok {
					return nil, false
				}
				if a == nil || b == nil {
					return nil, true
				}
				return bv.Bin(name, a, b), true
			}
		}
		// A loop invariant, broadcast to every lane. The index itself
		// varies by lane and is not supported as an operand.
		if v == k || v == next {
			return nil, false
		}
		name, seen := invName[v]
		if !seen {
			invs = append(invs, v)
			invName[v] = ""
		}
		if name == "" {
			return bv.Var(0), true // named once the sources are known
		}
		return bv.Var(laneVar(name)), true
	}
	// analyze is expr of v with the invariants named: the first in C when
	// no second source takes it, the others in Args, as many as the
	// target broadcasts.
	var scalar Value
	var args []Value
	analyze := func(v Value) (*bv.Expr, bool) {
		most, mostArgs := vectorInvariants(target)
		if _, ok := expr(v); !ok {
			return nil, false
		}
		if sourceStrides(sources) != unitStrides {
			most, mostArgs = most-1, mostArgs-1 // the gather's lane offsets take a register
		}
		if len(invs) > most {
			return nil, false
		}
		for i, inv := range invs {
			switch {
			case len(sources) < 2 && i == 0:
				invName[inv], scalar = "c", inv
			default:
				invName[inv] = vectorArgName(len(args))
				args = append(args, inv)
			}
		}
		if len(args) > mostArgs {
			return nil, false
		}
		return expr(v)
	}
	// laneProgram is the lane program computing v once expr has seen it:
	// the scalar body's own chain, or a cheaper synthesized equivalent of
	// a bit-vector expression.
	laneProgram := func(v Value, goal *bv.Expr) ([]vectorStep, bool) {
		direct, _ := directProgram(v, defs, sourceVar, invName, targetLaneOps(target))
		if goal == nil {
			return direct, direct != nil
		}
		operands := []string{"x"}
		if len(sources) == 2 {
			operands = append(operands, "y")
		}
		for _, inv := range invs {
			operands = append(operands, invName[inv])
		}
		return synthesize(goal, operands, direct, target)
	}
	if accPhi != nil {
		goal, ok := analyze(accOp.B)
		if !ok || len(sources) == 0 {
			return false
		}
		var steps []vectorStep
		if len(sources) != 1 || len(invs) > 0 || goal == nil || !isIdentity(goal) {
			if steps, ok = laneProgram(accOp.B, goal); !ok {
				return false
			}
			rep.SIMDSynthesized++
		}
		strides := sourceStrides(sources)
		if strides[0] != 1 && strides[1] != 1 && strides[0] != strides[1] {
			return false // the gathers share their lane offsets
		}
		return vectorizeReduction(fn, pre, phi, accPhi, accOp, accInit, n, steps, sourcePointers(fn, &fn.Blocks[pre], sources), strides, scalar, args, lanes, rep)
	}
	goal, ok := analyze(store.C)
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
		steps, ok := laneProgram(store.C, goal)
		if !ok {
			return false
		}
		program = encodeProgram("map", steps)
		rep.SIMDSynthesized++
	}
	// Aliasing: the destination may only coincide with a source exactly.
	for _, src := range sources {
		s := src.base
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
		v.B = sources[0].base
	}
	if len(sources) > 1 {
		v.C = sources[1].base
	} else {
		v.C = scalar
	}
	if program == "fill:" {
		v.C = store.C
	} else {
		v.Args = args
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
// the range analysis folds where a dominating test proves n ≥ 0. With one
// lane (a vector-length-agnostic loop) the count is max(n, 0).
func vectorCount(fn *Function, pb *Block, n Value, lanes int) Value {
	mask := ^uint64(lanes - 1)
	if n.Kind == Immediate {
		if int64(n.Imm) < 0 {
			return immediate(0)
		}
		return immediate(n.Imm & mask)
	}
	next := maxVReg(fn) + 1
	negative, count := regValue(next), regValue(next+1)
	pb.Insts = append(pb.Insts, Inst{Op: OpSetLt, Dst: negative, A: n, B: immediate(0)})
	rounded := n
	if lanes > 1 {
		rounded = regValue(next + 2)
		pb.Insts = append(pb.Insts, Inst{Op: OpAnd, Dst: rounded, A: n, B: immediate(mask)})
	}
	pb.Insts = append(pb.Insts, Inst{Op: OpSelect, Cmp: CondNe, Dst: count, A: negative, B: immediate(0), C: immediate(0), D: rounded})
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

// reductionOpcode is the opcode combining two lanes of a reduction.
func reductionOpcode(name string) Opcode {
	return map[string]Opcode{"add": OpAdd, "xor": OpXor, "or": OpOr, "and": OpAnd}[name]
}

// foldName is the lane operation of an ordered binary64 fold acc ⊖ e,
// or "".
func foldName(op Opcode) string {
	switch op {
	case OpFAdd:
		return "fadd"
	case OpFSub:
		return "fsub"
	case OpFMul:
		return "fmul"
	}
	return ""
}

// foldOpcode is the opcode of a fold's combining step.
func foldOpcode(name string) Opcode {
	if name == "fmul" || name == "fadd" || name == "fsub" {
		return floatLaneOps[name]
	}
	return 0
}

// foldSupported reports whether the target folds lanes with name in
// order: everywhere by extracting lanes one at a time, except a product
// on RVV, which has an ordered sum (vfredosum) but no ordered product.
func foldSupported(t Target, name string) bool {
	return !(t == RISCV64 && name == "fmul")
}

// vectorizeReduction rewrites acc = ⊕ e(a[k], …) over k < n. For an
// integer reduction an OpVector in the preheader reduces the first
// n & ~(lanes−1) elements a vector at a time (each lane from the
// identity, combined at the end) and the accumulator enters the scalar
// loop as init ⊕ that. A binary64 fold's OpVector starts from init (its A
// operand) and folds the lanes in element order, so its result is the
// accumulator the scalar loop would have after those elements. The loop
// finishes from n & ~(lanes−1).
func vectorizeReduction(fn *Function, pre int, phi, accPhi, accOp *Inst, accInit, n Value, steps []vectorStep,
	sources []Value, strides vectorStrides, c Value, args []Value, lanes int, rep *Report) bool {
	pb := &fn.Blocks[pre]
	even := vectorCount(fn, pb, n, lanes)
	partial := regValue(maxVReg(fn) + 1)
	v := Inst{Op: OpVector, Dst: partial, B: sources[0], D: even, Args: args}
	if len(sources) > 1 {
		v.C = sources[1]
	} else {
		v.C = c
	}
	start := partial
	if name := reductionName(accOp.Op); name != "" {
		v.Target = encodeProgram(stridedKind("reduce-"+name, strides), steps)
		start = regValue(partial.ID + 1)
		pb.Insts = append(pb.Insts, v, Inst{Op: accOp.Op, Dst: start, A: accInit, B: partial})
	} else {
		v.A, v.Target = accInit, encodeProgram("fold-"+foldName(accOp.Op), steps)
		pb.Insts = append(pb.Insts, v)
	}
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

// vecSource is a source of a vector loop over k: the words base[s·k + o]
// for the stride s ≥ 1 and the loop-invariant offset o (none: 0).
type vecSource struct {
	base, off Value
	stride    uint64
}

// affineIndex matches the index of a load in a loop over k, with defs
// the body's definitions and inLoop telling values the loop defines: k,
// s·k (k << c or k·s), or either plus a loop-invariant register. The base
// is left to the caller. A constant offset is not taken: the provers do
// not relate the access through base + 8·c to the loop's (matrix_point's
// point products, testdata/matrix_point.hi).
func affineIndex(index, k Value, defs map[int]*Inst, inLoop func(Value) bool) (vecSource, bool) {
	scaled := func(v Value) (uint64, bool) {
		if v == k {
			return 1, true
		}
		d := defs[v.ID]
		switch {
		case v.Kind != VReg || d == nil:
		case d.Op == OpShl && d.A == k && d.B.Kind == Immediate && d.B.Imm < 64 && 1<<d.B.Imm <= maxVectorStride:
			return 1 << d.B.Imm, true
		case d.Op == OpMul && d.A == k && d.B.Kind == Immediate && d.B.Imm >= 1 && d.B.Imm <= maxVectorStride:
			return d.B.Imm, true
		case d.Op == OpMul && d.B == k && d.A.Kind == Immediate && d.A.Imm >= 1 && d.A.Imm <= maxVectorStride:
			return d.A.Imm, true
		}
		return 0, false
	}
	if s, ok := scaled(index); ok {
		return vecSource{stride: s}, true
	}
	d := defs[index.ID]
	if index.Kind != VReg || d == nil || d.Op != OpAdd {
		return vecSource{}, false
	}
	for _, p := range [2][2]Value{{d.A, d.B}, {d.B, d.A}} {
		if s, ok := scaled(p[0]); ok && !inLoop(p[1]) && p[1].Kind == VReg {
			return vecSource{off: p[1], stride: s}, true
		}
	}
	return vecSource{}, false
}

// sourceStrides is the strides of a vector instruction's sources.
func sourceStrides(sources []vecSource) vectorStrides {
	st := unitStrides
	for i, s := range sources {
		st[i] = s.stride
	}
	return st
}

// sourcePointers appends to the preheader pb the address of each
// source's first element, base + 8·o, and returns the addresses (the
// base itself without an offset): a word access through x + 8·o is the
// access to x at o added to its index, which the provers' scaled-index
// rule relates to the loop's own loads.
func sourcePointers(fn *Function, pb *Block, sources []vecSource) []Value {
	out := make([]Value, len(sources))
	next := maxVReg(fn) + 1
	for i, s := range sources {
		switch {
		case s.off.Kind == NoValue:
			out[i] = s.base
		default:
			scaled := regValue(next)
			out[i] = regValue(next + 1)
			pb.Insts = append(pb.Insts, Inst{Op: OpShl, Dst: scaled, A: s.off, B: immediate(3)},
				Inst{Op: OpAdd, Dst: out[i], A: s.base, B: scaled})
			next += 2
		}
	}
	return out
}

// reduction reports the combining operation of a reduce program, or "".
func reduction(kind string) string {
	name, ok := strings.CutPrefix(kind, "reduce-")
	if !ok {
		return ""
	}
	return name
}

// fold reports the combining operation of an ordered fold program, or "".
func fold(kind string) string {
	name, ok := strings.CutPrefix(kind, "fold-")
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
		if d.Op == OpLoad || isCall(d.Op) {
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
