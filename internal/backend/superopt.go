package backend

import "hilang/internal/bv"

const maxSuperoptInputs = 4
const maxSuperoptCandidates = 20_000

var superoptOps = []Opcode{OpAdd, OpSub, OpMul, OpAnd, OpOr, OpXor, OpShl, OpSar}

var superoptConstants = [...]uint64{0, 1, 2, 3, 4, 8, 9, 16}

var superoptSamples = [...][4]uint64{
	{0, 0, 0, 0},
	{1, 1, 1, 1},
	{0, 1, 2, 3},
	{1, 0, 3, 2},
	{2, 3, 5, 7},
	{5, 7, 11, 13},
	{0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x3333333333333333, 0xCCCCCCCCCCCCCCCC},
	{^uint64(0), 1, ^uint64(1), 0x8000000000000001},
	{0x8000000000000000, 3, 0x7FFFFFFFFFFFFFFF, 0x123456789ABCDEF0},
}

func superoptCommutative(op Opcode) bool {
	switch op {
	case OpAdd, OpMul, OpAnd, OpOr, OpXor:
		return true
	}
	return false
}

func bvOpName(op Opcode) string {
	switch op {
	case OpAdd:
		return "add"
	case OpSub:
		return "sub"
	case OpMul:
		return "mul"
	case OpAnd:
		return "and"
	case OpOr:
		return "or"
	case OpXor:
		return "xor"
	case OpShl:
		return "shl"
	case OpSar:
		return "sar"
	default:
		return ""
	}
}

func exprForOperand(v Value, exprs map[int]*bv.Expr, free map[int]int) (*bv.Expr, bool) {
	switch v.Kind {
	case Immediate:
		return bv.Const(v.Imm), true
	case VReg:
		if exprs[v.ID] != nil {
			return exprs[v.ID], true
		}
		if id, ok := free[v.ID]; ok {
			return bv.Var(id), true
		}
	}
	return nil, false
}

func exprFromInsts(insts []Inst, free map[int]int) (*bv.Expr, bool) {
	exprs := make(map[int]*bv.Expr)
	var last *bv.Expr
	for _, inst := range insts {
		if inst.Dst.Kind != VReg {
			return nil, false
		}
		name := bvOpName(inst.Op)
		if name == "" {
			return nil, false
		}
		a, ok := exprForOperand(inst.A, exprs, free)
		if !ok {
			return nil, false
		}
		b, ok := exprForOperand(inst.B, exprs, free)
		if !ok {
			return nil, false
		}
		if (inst.Op == OpShl || inst.Op == OpSar) && inst.B.Kind != Immediate {
			return nil, false
		}
		if inst.Op == OpMul && inst.A.Kind != Immediate && inst.B.Kind != Immediate {
			return nil, false
		}
		if inst.Op == OpShl || inst.Op == OpSar {
			last = bv.Shift(name, a, inst.B.Imm)
		} else {
			last = bv.Bin(name, a, b)
		}
		if last == nil {
			return nil, false
		}
		exprs[inst.Dst.ID] = last
	}
	return last, true
}

func windowFreeValues(insts []Inst) ([]Value, map[int]int, bool) {
	defs := make(map[int]bool)
	for _, inst := range insts {
		if inst.Dst.Kind == VReg {
			defs[inst.Dst.ID] = true
		}
	}
	var values []Value
	free := make(map[int]int)
	for _, inst := range insts {
		for _, v := range []Value{inst.A, inst.B} {
			if v.Kind != VReg || defs[v.ID] {
				continue
			}
			if _, ok := free[v.ID]; ok {
				continue
			}
			// A replacement of at most two instructions reads at most
			// four distinct values.
			if len(free) >= maxSuperoptInputs {
				return nil, nil, false
			}
			free[v.ID] = len(free)
			values = append(values, v)
		}
	}
	return values, free, true
}

type superoptOperand struct {
	Value
	samples [len(superoptSamples)]uint64
}

// visitSuperoptOps enumerates legal instructions in search order, breaking
// commutative operand symmetry (ai <= bi) to avoid redundant evaluations.
func visitSuperoptOps(pool []superoptOperand, visit func(Opcode, int, *superoptOperand, *superoptOperand) bool) bool {
	for _, op := range superoptOps {
		cost := opCost(op)
		comm := superoptCommutative(op)
		for ai := range pool {
			a := &pool[ai]
			startB := 0
			if comm {
				startB = ai
			}
			for bi := startB; bi < len(pool); bi++ {
				b := &pool[bi]
				if (op == OpShl || op == OpSar) && b.Kind != Immediate {
					continue
				}
				if op == OpMul && a.Kind != Immediate && b.Kind != Immediate {
					continue
				}
				if !visit(op, cost, a, b) {
					return false
				}
			}
		}
	}
	return true
}

// findSuperopt streams the search, building expressions only for cheaper
// candidates that pass every concrete sample. It returns the replacement
// length, expression, candidates evaluated, and whether the budget was hit.
func findSuperopt(window []Inst, values []Value, free map[int]int, original *bv.Expr, next int, seq *[2]Inst) (int, *bv.Expr, int, bool) {
	var pool [maxSuperoptInputs + len(superoptConstants) + 1]superoptOperand
	var target [len(superoptSamples)]uint64
	for i, sample := range superoptSamples {
		target[i] = bv.Eval(original, sample[:])
	}
	for i, value := range values {
		pool[i].Value = value
		if i < len(superoptSamples[0]) {
			for j, sample := range superoptSamples {
				pool[i].samples[j] = sample[i]
			}
		}
	}
	for i, imm := range superoptConstants {
		o := &pool[len(values)+i]
		o.Value = immediate(imm)
		for j := range o.samples {
			o.samples[j] = imm
		}
	}
	size := len(values) + len(superoptConstants)
	budget := sequenceCost(window)
	dst := regValue(next)
	var prover *bv.Prover
	defer func() { prover.Release() }()
	var candidate *bv.Expr
	n := 0
	check := func(length int, op Opcode, a, b *superoptOperand) bool {
		name := bvOpName(op)
		for i, want := range target {
			got, ok := bv.EvalOp(name, a.samples[i], b.samples[i])
			if !ok || got != want {
				return true
			}
		}
		seq[length-1] = Inst{Op: op, Dst: dst, A: a.Value, B: b.Value}
		expr, ok := exprFromInsts(seq[:length], free)
		if !ok {
			return true
		}
		if prover == nil {
			prover, ok = bv.NewProver(original, bv.ClaimLimit)
			if !ok {
				// The original cannot be built within this proof budget.
				// No candidate can change that.
				return false
			}
		}
		if !prover.Equal(expr) {
			return true
		}
		n, candidate = length, expr
		return false
	}
	count := 0
	if !visitSuperoptOps(pool[:size], func(op Opcode, cost int, a, b *superoptOperand) bool {
		count++
		return cost >= budget || check(1, op, a, b)
	}) || len(window) < 3 {
		return n, candidate, count, false
	}
	tmp := &pool[size]
	tmp.Value, dst = dst, regValue(next+1)
	budgetHit := false
	visitSuperoptOps(pool[:size], func(op Opcode, firstCost int, a, b *superoptOperand) bool {
		if firstCost >= budget {
			return true
		}
		seq[0] = Inst{Op: op, Dst: tmp.Value, A: a.Value, B: b.Value}
		name := bvOpName(op)
		for i := range tmp.samples {
			// The sweep includes only non-trapping integer operations.
			tmp.samples[i], _ = bv.EvalOp(name, a.samples[i], b.samples[i])
		}
		return visitSuperoptOps(pool[:size+1], func(op Opcode, cost int, a, b *superoptOperand) bool {
			// A 2-instruction sequence whose 2nd op never reads tmp is
			// redundant with the 1-instruction sweep above.
			if a.Value != tmp.Value && b.Value != tmp.Value {
				return true
			}
			count++
			if count > maxSuperoptCandidates {
				budgetHit = true
				return false
			}
			return firstCost+cost >= budget || check(2, op, a, b)
		})
	})
	return n, candidate, count, budgetHit
}

func sequenceCost(insts []Inst) int {
	c := 0
	for i := range insts {
		c += opCost(insts[i].Op)
	}
	return c
}

func superoptimizeBlock(fn *Function, bi int, uses map[int]int, next *int, rep *Report) bool {
	block := &fn.Blocks[bi]
	for size := 2; size <= 4; size++ {
		for start := 0; start+size <= len(block.Insts); start++ {
			window := block.Insts[start : start+size]
			// Intermediate results must die inside the window.
			valid := true
			for k, inst := range window[:size-1] {
				if inst.Dst.Kind != VReg {
					valid = false
					break
				}
				inside := 0
				for _, later := range window[k+1:] {
					if later.A == inst.Dst {
						inside++
					}
					if later.B == inst.Dst {
						inside++
					}
				}
				if inside == 0 || uses[inst.Dst.ID] != inside {
					valid = false
					break
				}
			}
			if !valid {
				continue
			}
			values, free, ok := windowFreeValues(window)
			if !ok || len(values) == 0 {
				continue
			}
			original, ok := exprFromInsts(window, free)
			if !ok {
				continue
			}
			var replacement [2]Inst
			n, candidate, evals, budgetHit := findSuperopt(window, values, free, original, *next, &replacement)
			rep.SuperoptCandidates += evals
			if budgetHit {
				rep.SuperoptBudgetHits++
			}
			if n == 0 {
				continue
			}
			// The claim records the canonical pair; re-prove it in that
			// variable order so the recorded claim re-checks.
			lhs, rhs, _ := bv.Canonical(original, candidate)
			if !bv.ProveEqual(lhs, rhs, bv.ClaimLimit) {
				continue
			}
			replacement[n-1].Dst = window[size-1].Dst
			*next += n
			insts := make([]Inst, 0, len(block.Insts)-size+n)
			insts = append(insts, block.Insts[:start]...)
			insts = append(insts, replacement[:n]...)
			block.Insts = append(insts, block.Insts[start+size:]...)
			rep.SuperoptRewrites++
			rep.ruleClaims = append(rep.ruleClaims, ruleClaim{relation: relBDD, lhs: lhs.Encode(), rhs: rhs.Encode()})
			return true
		}
	}
	return false
}

// superoptimizeBlocks enumerates cheaper straight-line sequences for the
// windows (two to four instructions) of every block, hot or cold, and
// accepts a replacement only when a BDD proves bit-vector equivalence for
// every input.
func superoptimizeBlocks(fn *Function, rep *Report) bool {
	next := maxVReg(fn) + 1
	changed := false
	for bi := range fn.Blocks {
		if len(fn.Blocks[bi].Insts) < 2 {
			continue
		}
		for superoptimizeBlock(fn, bi, useCounts(fn), &next, rep) {
			changed = true
		}
	}
	if changed {
		rep.Strategies = append(rep.Strategies, "superopt-block")
	}
	return changed
}
