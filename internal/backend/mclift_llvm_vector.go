package backend

import (
	"fmt"
	"slices"
	"strconv"
)

// The LLVM path translates an OpVector into a loop over its elements in
// <L x i64> vectors, L = Module.VectorLanes() (codegen llvmFunc.vector),
// which llc compiles into SIMD instructions that the lifter reads lane
// by lane (mclift_llvm_x86_vector.go). The MIR it is proved against has
// each OpVector expanded into the same loop over the lanes
// (expandLLVMVectors): the expansion is OpVector's semantics (types.go, the
// interpreter's irInterpreter.effect) for an element count that is a
// multiple of L, which every OpVector's count is (vectorCount), in an
// order of the element accesses that no program observes: the
// destination's block is none of the sources' (or a source at the same
// index), so every element is read before it is written and written
// once.
//
// The expanded block ends, before the vector instruction, with a test of
// the count against 0; the loop at label X.vN.loop (X the block's label,
// N the vector instruction's number in it) runs k = 0, L, 2L, … while
// k + L <u D, and X.vN.done continues the block, so the block's
// successors are entered from its last part, as in the IR. An iteration
// reads the words B + 8k + 8j (and C + 8k + 8j when the program reads y)
// for j < L, computes each lane with the scalar operations of the lane
// program (vectorExpansion.lane), and stores lane j at A + 8k + 8j in
// order of j, or combines it into the reduction's accumulator of lane j
// (from the identity; the lanes are combined pairwise by halves at the
// end: lane j with lane j + h for h = L/2, L/4, …, 1) or folds the lanes
// in order of j into the fold's accumulator (from A).

// vectorExpansion writes the MIR of the expanded vector loops of one
// function.
type vectorExpansion struct {
	lanes  int
	target Target
	next   int
	insts  []Inst
}

func (e *vectorExpansion) reg() Value {
	e.next++
	return regValue(e.next - 1)
}

func (e *vectorExpansion) op(op Opcode, a, b Value) Value {
	d := e.reg()
	e.insts = append(e.insts, Inst{Op: op, Dst: d, A: a, B: b})
	return d
}

// lshr is a's logical right shift by n (0 < n < 64), as MIR (which has
// no logical shift) and the lifter write it: the arithmetic shift with
// the copies of the sign masked off.
func (e *vectorExpansion) lshr(a Value, n uint64) Value {
	return e.op(OpAnd, e.op(OpSar, a, immediate(n)), immediate(1<<(64-n)-1))
}

// mul is the 64-bit lane product a·b. x86-64 has no 64-bit lane
// multiply below AVX-512; llc composes it from pmuludq (the product of
// the low 32 bits of each lane) as lo(a)·lo(b) + ((hi(a)·lo(b) +
// hi(b)·lo(a)) << 32), which equals a·b modulo 2⁶⁴ (the term hi(a)·hi(b)
// is a multiple of 2⁶⁴), and the expansion writes it so, pmuludq of x
// and y being lo(x)·lo(y) as the lifter reads it.
func (e *vectorExpansion) mul(a, b Value) Value {
	if e.target != X86_64 {
		return e.op(OpMul, a, b)
	}
	const lo = 1<<32 - 1
	pmuludq := func(x, y Value) Value {
		return e.op(OpMul, e.op(OpAnd, x, immediate(lo)), e.op(OpAnd, y, immediate(lo)))
	}
	cross := e.op(OpAdd, pmuludq(e.lshr(a, 32), b), pmuludq(e.lshr(b, 32), a))
	return e.op(OpAdd, pmuludq(a, b), e.op(OpShl, cross, immediate(32)))
}

// lane computes one lane of the program over the lane operands vals
// (x, y, c, c1…).
func (e *vectorExpansion) lane(p VectorProgram, vals map[string]Value) (Value, error) {
	result := vals["x"]
	if p.Kind == "fill" {
		result = vals["c"]
	}
	for _, st := range p.Steps {
		a, b := vals[st.A], vals[st.B]
		var r Value
		switch st.Op {
		case "mul":
			r = e.mul(a, b)
		case "shl", "sar":
			r = e.op(laneOpcodes[st.Op], a, immediate(st.Shift))
		case "fsqrt":
			r = e.reg()
			e.insts = append(e.insts, Inst{Op: OpFSqrt, Dst: r, A: a})
		default:
			op, ok := laneOpcodes[st.Op]
			if !ok {
				return Value{}, fmt.Errorf("vector step %q", st.Op)
			}
			r = e.op(op, a, b)
		}
		vals["t0"], result = r, r
	}
	return result, nil
}

// expandLLVMVectors is fn with every OpVector expanded into its loop over
// lanes vector lanes, as the LLVM path compiles it for target.
func expandLLVMVectors(fn *Function, lanes int, target Target) (*Function, error) {
	found := false
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			found = found || fn.Blocks[bi].Insts[ii].Op == OpVector
		}
	}
	if !found {
		return fn, nil
	}
	e := &vectorExpansion{lanes: lanes, target: target, next: maxVReg(fn) + 1}
	out := *fn
	out.Blocks = nil
	// The label of each block's last part, which its successors' phis
	// name.
	last := map[string]string{}
	for bi := range fn.Blocks {
		n := 0
		for ii := range fn.Blocks[bi].Insts {
			if fn.Blocks[bi].Insts[ii].Op == OpVector {
				n++
			}
		}
		if n > 0 {
			last[fn.Blocks[bi].Label] = fn.Blocks[bi].Label + ".v" + strconv.Itoa(n-1) + ".done"
		}
	}
	for bi := range fn.Blocks {
		blk := &fn.Blocks[bi]
		cur := Block{Label: blk.Label}
		n := 0
		for _, inst := range blk.Insts {
			if inst.Op == OpPhi && slices.ContainsFunc(inst.Phi, func(a PhiArg) bool { return last[a.Pred] != "" }) {
				phi := slices.Clone(inst.Phi)
				for pi := range phi {
					if l := last[phi[pi].Pred]; l != "" {
						phi[pi].Pred = l
					}
				}
				inst.Phi = phi
			}
			if inst.Op != OpVector {
				cur.Insts = append(cur.Insts, inst)
				continue
			}
			p, err := DecodeVector(inst.Target)
			if err != nil {
				return nil, err
			}
			loop, done := blk.Label+".v"+strconv.Itoa(n)+".loop", blk.Label+".v"+strconv.Itoa(n)+".done"
			n++
			cur.Term = Term{Kind: TermIf, Cmp: CondEq, A: inst.D, B: immediate(0), Then: done, Else: loop}
			out.Blocks = append(out.Blocks, cur)
			blocks, err := e.loop(&inst, p, cur.Label, loop, done)
			if err != nil {
				return nil, err
			}
			out.Blocks = append(out.Blocks, blocks...)
			cur = Block{Label: done, Insts: blocks[len(blocks)-1].Insts}
			out.Blocks = out.Blocks[:len(out.Blocks)-1]
		}
		cur.Term = blk.Term
		out.Blocks = append(out.Blocks, cur)
	}
	return &out, nil
}

// loop writes the loop block of vector instruction inst, entered from
// pre, and the head of its done block (its last element), whose
// instructions define inst's result.
func (e *vectorExpansion) loop(inst *Inst, p VectorProgram, pre, loop, done string) ([]Block, error) {
	e.insts = nil
	k, next := e.reg(), e.reg()
	e.insts = append(e.insts, Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: immediate(0)}, {Pred: loop, Value: next}}})
	accs := make([]Value, e.lanes)
	nexts := make([]Value, e.lanes)
	switch p.Kind {
	case "reduce":
		for j := range accs {
			accs[j], nexts[j] = e.reg(), e.reg()
			e.insts = append(e.insts, Inst{Op: OpPhi, Dst: accs[j], Phi: []PhiArg{{Pred: pre, Value: immediate(p.Identity)}, {Pred: loop, Value: nexts[j]}}})
		}
	case "fold":
		accs[0], nexts[0] = e.reg(), e.reg()
		e.insts = append(e.insts, Inst{Op: OpPhi, Dst: accs[0], Phi: []PhiArg{{Pred: pre, Value: inst.A}, {Pred: loop, Value: nexts[0]}}})
	}
	off := e.op(OpMul, k, immediate(8))
	// words reads the lanes of a source with the given stride: lane j is
	// the word base + 8·stride·(k + j).
	words := func(base Value, stride uint64) []Value {
		scaled := off
		if stride != 1 {
			scaled = e.op(OpMul, off, immediate(stride))
		}
		at := e.op(OpAdd, base, scaled)
		out := make([]Value, e.lanes)
		for j := range out {
			out[j] = e.reg()
			e.insts = append(e.insts, Inst{Op: OpLoad, Dst: out[j], A: at, B: immediate(stride * uint64(j))})
		}
		return out
	}
	var xs, ys []Value
	if p.Kind != "fill" {
		xs = words(inst.B, p.Strides[0])
	}
	if p.UsesY {
		ys = words(inst.C, p.Strides[1])
	}
	results := make([]Value, e.lanes)
	for j := range results {
		vals := map[string]Value{"c": inst.C}
		for i, a := range inst.Args {
			vals[vectorArgName(i)] = a
		}
		if xs != nil {
			vals["x"] = xs[j]
		}
		if ys != nil {
			vals["y"] = ys[j]
		}
		r, err := e.lane(p, vals)
		if err != nil {
			return nil, err
		}
		results[j] = r
	}
	switch p.Kind {
	case "fill", "copy", "map":
		at := e.op(OpAdd, inst.A, off)
		for j, r := range results {
			e.insts = append(e.insts, Inst{Op: OpStore, A: at, B: immediate(uint64(j)), C: r})
		}
	case "reduce":
		for j, r := range results {
			e.insts = append(e.insts, Inst{Op: reductionOpcode(p.Combine), Dst: nexts[j], A: accs[j], B: r})
		}
	case "fold":
		acc := accs[0]
		for j, r := range results {
			if j == len(results)-1 {
				e.insts = append(e.insts, Inst{Op: foldOpcode(p.Combine), Dst: nexts[0], A: acc, B: r})
			} else {
				acc = e.op(foldOpcode(p.Combine), acc, r)
			}
		}
	}
	e.insts = append(e.insts, Inst{Op: OpAdd, Dst: next, A: k, B: immediate(uint64(e.lanes))})
	// k + L <u D, as the signed comparison of both with the sign flipped.
	flip := immediate(1 << 63)
	more := Term{Kind: TermIf, Cmp: CondLt, A: e.op(OpXor, next, flip), B: e.op(OpXor, inst.D, flip), Then: loop, Else: done}
	body := Block{Label: loop, Insts: e.insts, Term: more}

	e.insts = nil
	switch p.Kind {
	case "reduce":
		fins := make([]Value, e.lanes)
		for j := range fins {
			fins[j] = e.reg()
			e.insts = append(e.insts, Inst{Op: OpPhi, Dst: fins[j], Phi: []PhiArg{{Pred: pre, Value: immediate(p.Identity)}, {Pred: loop, Value: nexts[j]}}})
		}
		for width := e.lanes; width > 1; width /= 2 {
			for j := range width / 2 {
				fins[j] = e.op(reductionOpcode(p.Combine), fins[j], fins[j+width/2])
			}
		}
		if inst.Dst.Kind == VReg {
			e.insts = append(e.insts, Inst{Op: OpMov, Dst: inst.Dst, A: fins[0]})
		}
	case "fold":
		if inst.Dst.Kind == VReg {
			e.insts = append(e.insts, Inst{Op: OpPhi, Dst: inst.Dst, Phi: []PhiArg{{Pred: pre, Value: inst.A}, {Pred: loop, Value: nexts[0]}}})
		}
	}
	return []Block{body, {Label: done, Insts: e.insts}}, nil
}
