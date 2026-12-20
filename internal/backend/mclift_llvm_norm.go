package backend

import "slices"

// Normalizations of the AArch64 LLVM path's proofs (proveLLVMFunction):
// each rewrites a function into one every execution of which takes the
// same steps to the same outcome, so that llc's code and its MIR, which
// write some computations differently, build graphs that meet.

// refineEqualEdges is a lifted function with, on each edge where a
// branch found a machine location equal to a constant (cbz, cbnz, b.eq
// and b.ne after a compare with a constant) and from which jumps alone
// lead to an exit or return, that location set to the constant: AArch64
// code returns a register it has just found 0 where the MIR returns 0.
// (Toward a later test the location would become a join of the
// constant and its value, which the test would read in its place.) A copy of the location into the flags' first
// operand (llaFlag0) the block makes and does not overwrite after
// stands for it. isLoc tells the machine's locations.
func refineEqualEdges(fn *Function, isLoc func(int) bool) *Function {
	out := cloneFunction(fn)
	index := map[string]int{}
	for i := range out.Blocks {
		index[out.Blocks[i].Label] = i
	}
	// exits reports whether jumps alone lead from label to an exit or
	// a return.
	exits := func(label string) bool {
		for range len(out.Blocks) {
			i, ok := index[label]
			if !ok {
				return false
			}
			switch t := out.Blocks[i].Term; t.Kind {
			case TermExit, TermReturn:
				return true
			case TermBranch:
				label = t.Then
				continue
			}
			return false
		}
		return false
	}
	n := len(out.Blocks)
	for bi := range n {
		b := &out.Blocks[bi]
		t := b.Term
		if t.Kind != TermIf || t.Cmp != CondEq && t.Cmp != CondNe {
			continue
		}
		if t.Cmp == CondEq && !exits(t.Then) || t.Cmp == CondNe && !exits(t.Else) {
			continue
		}
		a, k := t.A, t.B
		if a.Kind == Immediate {
			a, k = k, a
		}
		if a.Kind != VReg || k.Kind != Immediate {
			continue
		}
		var locs []int
		switch {
		case a.ID == llaFlag0:
			if r, ok := lastCopy(b.Insts, a.ID); ok && isLoc(r) {
				locs = append(locs, r)
			}
		case isLoc(a.ID):
			locs = append(locs, a.ID)
		}
		if len(locs) == 0 {
			continue
		}
		edge := Block{Label: b.Label + ".eq"}
		for _, r := range locs {
			edge.Insts = append(edge.Insts, Inst{Op: OpMov, Dst: regValue(r), A: k})
		}
		if t.Cmp == CondEq {
			edge.Term = Term{Kind: TermBranch, Then: t.Then}
			b.Term.Then = edge.Label
		} else {
			edge.Term = Term{Kind: TermBranch, Then: t.Else}
			b.Term.Else = edge.Label
		}
		out.Blocks = append(out.Blocks, edge)
	}
	return out
}

// lastCopy is the location r whose copy insts last write into loc, when
// neither is written after it.
func lastCopy(insts []Inst, loc int) (int, bool) {
	for i := len(insts) - 1; i >= 0; i-- {
		in := &insts[i]
		if in.Dst.Kind != VReg || in.Dst.ID != loc {
			continue
		}
		if in.Op != OpMov || in.A.Kind != VReg {
			return 0, false
		}
		r := in.A.ID
		for _, after := range insts[i+1:] {
			if after.Dst.Kind == VReg && after.Dst.ID == r {
				return 0, false
			}
		}
		return r, true
	}
	return 0, false
}

// threadConstantExits is fn with every branch into a block B whose test
// its edge decides, toward an exit or return S that has no phis, made a
// branch to S: llc threads a jump whose value it knows (a join's
// constant operand) past the test. In SSA form (the MIR) B holds only
// phis, its test compares one with a constant, the edge's operand is a
// constant and S reads none of B's phis; B keeps another predecessor.
// In lifted code B computes without memory or calls, the edge's
// predecessor ends in a jump to B and holds constants for the test, and
// B's instructions move into it. Either way every execution takes the
// steps it took and ends at S as before.
func threadConstantExits(fn *Function, ssa bool) *Function {
	out := cloneFunction(fn)
	index := map[string]int{}
	for i := range out.Blocks {
		index[out.Blocks[i].Label] = i
	}
	exitBlock := func(label string) (*Block, bool) {
		i, ok := index[label]
		if !ok {
			return nil, false
		}
		s := &out.Blocks[i]
		if s.Term.Kind != TermExit && s.Term.Kind != TermReturn {
			return nil, false
		}
		for _, in := range s.Insts {
			if in.Op == OpPhi {
				return nil, false
			}
		}
		return s, true
	}
	if ssa {
		var clones []Block
		for bi := range out.Blocks {
			b := &out.Blocks[bi]
			if b.Term.Kind != TermIf || len(b.Insts) == 0 {
				continue
			}
			phis := map[int]int{} // phi destination → instruction
			for ii, in := range b.Insts {
				if in.Op != OpPhi || in.Dst.Kind != VReg {
					phis = nil
					break
				}
				phis[in.Dst.ID] = ii
			}
			if phis == nil {
				continue
			}
			tested := -1
			for _, v := range [2]Value{b.Term.A, b.Term.B} {
				if _, ok := phis[v.ID]; ok && v.Kind == VReg {
					tested = v.ID
				}
			}
			if tested < 0 {
				continue
			}
			for _, arg := range slices.Clone(b.Insts[phis[tested]].Phi) {
				if arg.Value.Kind != Immediate || len(b.Insts[phis[tested]].Phi) < 2 {
					continue
				}
				val := func(v Value) (uint64, bool) {
					if v.Kind == Immediate {
						return v.Imm, true
					}
					if v.Kind == VReg && v.ID == tested {
						return arg.Value.Imm, true
					}
					return 0, false
				}
				x, okx := val(b.Term.A)
				y, oky := val(b.Term.B)
				if !okx || !oky && b.Term.Cmp != CondNZ {
					continue
				}
				target := b.Term.Else
				if b.Term.Cmp.Holds(x, y) {
					target = b.Term.Then
				}
				s, ok := exitBlock(target)
				pi, ok2 := index[arg.Pred]
				if !ok || !ok2 || !oneEdge(&out.Blocks[pi].Term, b.Label) {
					continue
				}
				to := s.Label
				if readsAny(s, phis) {
					// The edge's own copy of S, reading B's phis as their
					// operands on the edge.
					sub := map[int]Value{}
					for id, ii := range phis {
						if v, ok := phiInput(&b.Insts[ii], arg.Pred); ok {
							sub[id] = v
						}
					}
					clone := substituted(s, sub)
					clone.Label = s.Label + "." + arg.Pred
					clones = append(clones, clone)
					to = clone.Label
				}
				retarget(&out.Blocks[pi].Term, b.Label, to)
				dropPhiPred(b, arg.Pred)
			}
		}
		out.Blocks = append(out.Blocks, clones...)
		return out
	}
	for pi := range out.Blocks {
		p := &out.Blocks[pi]
		if p.Term.Kind != TermBranch {
			continue
		}
		bi, ok := index[p.Term.Then]
		if !ok || bi == pi || out.Blocks[bi].Label == liftEntry {
			continue
		}
		b := &out.Blocks[bi]
		if b.Term.Kind != TermIf || slices.ContainsFunc(b.Insts, func(in Inst) bool { return !pureInst(in.Op) }) {
			continue
		}
		target, ok := decided(b.Term, slices.Concat(p.Insts, b.Insts))
		if _, exit := exitBlock(target); !ok || !exit {
			continue
		}
		p.Insts = append(slices.Clip(p.Insts), b.Insts...)
		p.Term = Term{Kind: TermBranch, Then: target}
	}
	foldDecidedBranches(out)
	return out
}

// decided is the successor test t takes after insts, when insts leave
// its operands constants (moved into their registers).
func decided(t Term, insts []Inst) (string, bool) {
	known := map[int]uint64{}

	for _, in := range insts {
		if in.Dst.Kind != VReg {
			continue
		}
		delete(known, in.Dst.ID)
		if in.Op != OpMov {
			continue
		}
		if in.A.Kind == Immediate {
			known[in.Dst.ID] = in.A.Imm
		} else if c, ok := known[in.A.ID]; ok && in.A.Kind == VReg {
			known[in.Dst.ID] = c
		}
	}
	val := func(v Value) (uint64, bool) {
		if v.Kind == Immediate {
			return v.Imm, true
		}
		c, ok := known[v.ID]
		return c, ok && v.Kind == VReg
	}
	x, okx := val(t.A)
	y, oky := val(t.B)
	if !okx || !oky && t.Cmp != CondNZ {
		return "", false
	}
	if t.Cmp.Holds(x, y) {
		return t.Then, true
	}
	return t.Else, true
}

// pureInst reports whether op computes from its operands alone: no
// memory, call, system call or exit.
func pureInst(op Opcode) bool {
	switch op {
	case OpMov, OpAdd, OpSub, OpMul, OpAnd, OpOr, OpXor, OpShl, OpSar, OpMulHi, OpUMulHi,
		OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe, OpSelect, OpAndNot,
		OpPopcnt, OpClz, OpCtz, OpFLe, OpFuncAddr, OpDataAddr:
		return true
	}
	return false
}

// readsAny reports whether block s reads one of the registers phis
// defines.
func readsAny(s *Block, phis map[int]int) bool {
	reads := func(v Value) bool {
		_, ok := phis[v.ID]
		return ok && v.Kind == VReg
	}
	for _, in := range s.Insts {
		if reads(in.A) || reads(in.B) || reads(in.C) || reads(in.D) || slices.ContainsFunc(in.Args, reads) {
			return true
		}
	}
	return reads(s.Term.A) || reads(s.Term.B) || reads(s.Term.Value)
}

// oneEdge reports whether t has exactly one edge to label.
func oneEdge(t *Term, label string) bool {
	switch t.Kind {
	case TermBranch:
		return t.Then == label
	case TermIf:
		return (t.Then == label) != (t.Else == label)
	}
	return false
}

// substituted is a copy of block s reading sub[r] wherever it reads
// register r.
func substituted(s *Block, sub map[int]Value) Block {
	at := func(v Value) Value {
		if w, ok := sub[v.ID]; ok && v.Kind == VReg {
			return w
		}
		return v
	}
	out := Block{Label: s.Label, Insts: slices.Clone(s.Insts), Term: s.Term}
	for i := range out.Insts {
		in := &out.Insts[i]
		in.A, in.B, in.C, in.D = at(in.A), at(in.B), at(in.C), at(in.D)
		if in.Args != nil {
			in.Args = slices.Clone(in.Args)
			for k := range in.Args {
				in.Args[k] = at(in.Args[k])
			}
		}
	}
	out.Term.A, out.Term.B, out.Term.Value = at(out.Term.A), at(out.Term.B), at(out.Term.Value)
	return out
}

// foldDecidedBranches makes each test of a lifted function that every
// execution reaching it decides a jump, and drops the blocks no path
// reaches then. Executions reach a test through the chain of blocks
// each the only predecessor of the next, jumping to it, from the test
// of an edge into the chain: the test is decided by the constants the
// chain moves into its operands, or by that edge's test of the same
// operands, which the chain does not write. llc tests a value again
// after each half of an exclusive pair (AArch64) where the MIR's
// compare-and-swap tests it once.
func foldDecidedBranches(fn *Function) {
	for changed := true; changed; {
		changed = false
		index := map[string]int{}
		for i := range fn.Blocks {
			index[fn.Blocks[i].Label] = i
		}
		preds := make([][]int, len(fn.Blocks))
		for i := range fn.Blocks {
			for _, s := range successorLabels(&fn.Blocks[i].Term) {
				if j, ok := index[s]; ok && !slices.Contains(preds[j], i) {
					preds[j] = append(preds[j], i)
				}
			}
		}
		for xi := range fn.Blocks {
			x := &fn.Blocks[xi]
			if x.Term.Kind != TermIf {
				continue
			}
			chain := []int{xi}
			seen := map[int]bool{xi: true}
			var edge Term
			onThen, hasEdge := false, false
			for cur := xi; len(preds[cur]) == 1 && fn.Blocks[cur].Label != liftEntry; {
				p := preds[cur][0]
				pt := fn.Blocks[p].Term
				label := fn.Blocks[cur].Label
				if seen[p] {
					break
				}
				if pt.Kind == TermBranch {
					chain = append([]int{p}, chain...)
					seen[p], cur = true, p
					continue
				}
				if pt.Kind == TermIf && (pt.Then == label) != (pt.Else == label) {
					edge, onThen, hasEdge = pt, pt.Then == label, true
				}
				break
			}
			var insts []Inst
			for _, k := range chain {
				insts = append(insts, fn.Blocks[k].Insts...)
			}
			target, ok := decided(x.Term, insts)
			if !ok && hasEdge {
				target, ok = implied(edge, onThen, x.Term, insts)
			}
			if ok {
				x.Term = Term{Kind: TermBranch, Then: target}
				changed = true
			}
		}
	}
	dropUnreachable(fn)
}

// dropUnreachable drops the blocks of fn no path from its entry reaches.
func dropUnreachable(fn *Function) {
	reachable := map[string]bool{}
	index := map[string]int{}
	for i := range fn.Blocks {
		index[fn.Blocks[i].Label] = i
	}
	work := []string{fn.Blocks[0].Label}
	for len(work) > 0 {
		l := work[len(work)-1]
		work = work[:len(work)-1]
		if reachable[l] {
			continue
		}
		reachable[l] = true
		if i, ok := index[l]; ok {
			work = append(work, successorLabels(&fn.Blocks[i].Term)...)
		}
	}
	fn.Blocks = slices.DeleteFunc(fn.Blocks, func(b Block) bool { return !reachable[b.Label] })
}

// implied is the successor test t takes after the edge of test e on
// its then side (onThen) or else side, when both compare the same
// operands, which insts, run between them, do not write.
func implied(e Term, onThen bool, t Term, insts []Inst) (string, bool) {
	ordered := func(c Cond) bool { return c >= CondEq && c <= CondGe }
	if !ordered(e.Cmp) || !ordered(t.Cmp) || e.A != t.A || e.B != t.B {
		return "", false
	}
	for _, in := range insts {
		if in.Dst.Kind == VReg && (in.Dst == t.A || in.Dst == t.B) {
			return "", false
		}
	}
	var holds bool
	switch t.Cmp {
	case e.Cmp:
		holds = onThen
	case negate(e.Cmp):
		holds = !onThen
	default:
		return "", false
	}
	if holds {
		return t.Then, true
	}
	return t.Else, true
}
