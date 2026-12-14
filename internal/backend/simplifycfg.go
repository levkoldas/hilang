package backend

// simplifyCFG canonicalizes control flow until no rule applies:
//   - conditional branches with equal targets or constant conditions become
//     jumps;
//   - unreachable blocks are deleted;
//   - a block is merged into its unique predecessor when that predecessor
//     has no other successor;
//   - empty forwarding blocks are bypassed (except into loop headers, whose
//     dedicated preheaders loop optimizations rely on);
//   - small return blocks are duplicated into predecessors that jump to them,
//     which removes a jump per call and exposes tail calls;
//   - jumps into a block that only tests its own phis are threaded to the
//     successor the incoming values select.
//
// Each rule strictly shrinks the CFG (blocks or edges), so the loop ends.
func simplifyCFG(fn *Function, rep *Report) bool {
	changed := false
	for {
		step := foldBranches(fn, rep)
		if n := removeUnreachableBlocks(fn); n > 0 {
			rep.DeadCodeRemoved += n
			step = true
		}
		if simplifyPhis(fn) > 0 {
			step = true
		}
		step = mergeBlocks(fn, rep) || step
		step = bypassEmptyBlocks(fn) || step
		step = duplicateReturns(fn) || step
		step = threadJumps(fn, rep) || step
		if !step {
			return changed
		}
		changed = true
	}
}

func blockIndex(fn *Function) map[string]int {
	index := make(map[string]int, len(fn.Blocks))
	for i := range fn.Blocks {
		index[fn.Blocks[i].Label] = i
	}
	return index
}

func foldBranches(fn *Function, rep *Report) bool {
	var index map[string]int
	changed := false
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		t := &b.Term
		if t.Kind != TermIf {
			continue
		}
		if t.Then == t.Else {
			*t = Term{Kind: TermBranch, Then: t.Then}
			rep.BranchesFolded++
			changed = true
			continue
		}
		a, okA := constantOperand(t.A)
		c, okB := constantOperand(t.B)
		if t.Cmp == CondNZ {
			okB = true
		}
		if t.Cmp != CondNZ && t.A.Kind == VReg && t.A == t.B {
			a, c, okA, okB = 0, 0, true, true
		}
		if !okA || !okB {
			continue
		}
		live, dead := t.Then, t.Else
		if !t.Cmp.Holds(a, c) {
			live, dead = dead, live
		}
		if index == nil {
			index = blockIndex(fn)
		}
		dropPhiPred(&fn.Blocks[index[dead]], b.Label)
		*t = Term{Kind: TermBranch, Then: live}
		rep.BranchesFolded++
		changed = true
	}
	return changed
}

func constantOperand(v Value) (uint64, bool) {
	return v.Imm, v.Kind == Immediate
}

// mergeBlocks appends a block to its unique predecessor when that
// predecessor jumps only to it.
func mergeBlocks(fn *Function, rep *Report) bool {
	blocks := fn.Blocks
	if len(blocks) < 2 {
		return false
	}
	type link struct {
		pred       int // one-based sole predecessor, or a sentinel below
		next, tail int // appended instruction fragments, zero ends the list
	}
	const multiple, removed = -1, -2
	var inline [32]link
	links := inline[:min(len(blocks), len(inline))]
	if len(blocks) > len(inline) {
		links = make([]link, len(blocks))
	}
	index := blockIndex(fn)
	for i := range blocks {
		for _, label := range successorLabels(&blocks[i].Term) {
			s := index[label]
			if links[s].pred == 0 {
				links[s].pred = i + 1
			} else {
				links[s].pred = multiple
			}
		}
	}

	// Contracting p -> b transfers b's terminator to p. Every surviving
	// target keeps its incoming edge count and predecessor terminator
	// kinds. The transfer can create a self-edge, but cannot enable a new
	// merge, so one sweep retains the first-eligible-block order.
	var subst substitution
	merged := 0
	for i := 1; i < len(blocks); i++ {
		p := links[i].pred - 1
		if p < 0 || p == i || blocks[p].Term.Kind != TermBranch {
			continue
		}
		dst, blk := &blocks[p], &blocks[i]
		n := phiCount(blk)
		if n != 0 && subst == nil {
			subst = make(substitution)
		}
		for j := range n {
			v, _ := phiArgFor(&blk.Insts[j], dst.Label)
			subst[blk.Insts[j].Dst.ID] = v
		}

		// Splice fragments rather than repeatedly copying a growing
		// suffix when blocks are stored in reverse execution order.
		blk.Insts = blk.Insts[n:]
		if len(blk.Insts) != 0 || links[i].next != 0 {
			end := links[p].tail
			if end == 0 {
				end = p
			}
			links[end].next = i
			tail := links[i].tail
			if tail == 0 {
				tail = i
			}
			links[p].tail = tail
		}
		dst.Term = blk.Term
		dst.Cold = dst.Cold && blk.Cold
		for _, label := range successorLabels(&dst.Term) {
			s := index[label]
			if links[s].pred > 0 {
				links[s].pred = p + 1
			}
			renamePhiPred(&blocks[s], blk.Label, dst.Label)
		}
		links[i].pred = removed
		merged++
	}
	if merged == 0 {
		return false
	}

	// Materialize instructions before compacting: survivors can refer
	// to fragments at any position in the original block slice.
	for i, l := range links {
		if l.pred == removed || l.next == 0 {
			continue
		}
		insts, next := blocks[i].Insts, l.next
		for next != 0 && len(insts) == 0 {
			insts, next = blocks[next].Insts, links[next].next
		}
		size := len(insts)
		for j := next; j != 0; j = links[j].next {
			size += len(blocks[j].Insts)
		}
		if size > cap(insts) {
			buf := make([]Inst, len(insts), size)
			copy(buf, insts)
			insts = buf
		}
		for j := next; j != 0; j = links[j].next {
			insts = append(insts, blocks[j].Insts...)
		}
		blocks[i].Insts = insts
	}
	out := blocks[:0]
	for i := range blocks {
		if links[i].pred != removed {
			out = append(out, blocks[i])
		}
	}
	clear(blocks[len(out):])
	fn.Blocks = out
	// SSA's single definitions let one substitution resolve chains of
	// removed phis in a single scan of the surviving instructions.
	subst.apply(fn)
	rep.BlocksMerged += merged
	return true
}

// bypassEmptyBlocks redirects the predecessors of an instruction-free block
// that only jumps elsewhere straight to that target.
func bypassEmptyBlocks(fn *Function) bool {
	var c *cfgInfo
	var isHeader []bool
	changed := false
	for ei := 1; ei < len(fn.Blocks); ei++ {
		e := &fn.Blocks[ei]
		if len(e.Insts) != 0 || e.Term.Kind != TermBranch {
			continue
		}
		if c == nil {
			c = analyzeCFG(fn)
			if len(c.loops) > 0 {
				isHeader = make([]bool, len(fn.Blocks))
				for _, l := range c.loops {
					isHeader[l.header] = true
				}
			}
		}
		si := c.index[e.Term.Then]
		if si == ei || isHeader != nil && isHeader[si] {
			continue
		}
		s := &fn.Blocks[si]
		for _, p := range c.pred[ei] {
			pred := &fn.Blocks[p]
			conflict := false
			for _, existing := range c.pred[si] {
				if existing == p {
					conflict = true
				}
			}
			if conflict && phiCount(s) > 0 {
				continue
			}
			retarget(&pred.Term, e.Label, s.Label)
			for ii := range phiCount(s) {
				phi := &s.Insts[ii]
				v, _ := phiArgFor(phi, e.Label)
				phi.Phi = append(phi.Phi, PhiArg{Pred: pred.Label, Value: v})
			}
			changed = true
		}
		if changed {
			// Predecessor lists are stale; the caller iterates to a fixpoint.
			return true
		}
	}
	return false
}

// duplicateReturns copies a block that consists only of phis and a return
// (or exit) into every predecessor that jumps to it unconditionally.
func duplicateReturns(fn *Function) bool {
	changed := false
	for ji := 1; ji < len(fn.Blocks); ji++ {
		j := &fn.Blocks[ji]
		if j.Term.Kind != TermReturn && j.Term.Kind != TermExit || len(j.Insts) != phiCount(j) {
			continue
		}
		for pi := range fn.Blocks {
			p := &fn.Blocks[pi]
			if pi == ji || p.Term.Kind != TermBranch || p.Term.Then != j.Label {
				continue
			}
			v := j.Term.Value
			for ii := range j.Insts {
				if v.Kind == VReg && j.Insts[ii].Dst == v {
					v, _ = phiArgFor(&j.Insts[ii], p.Label)
				}
			}
			p.Term = Term{Kind: j.Term.Kind, Value: v}
			dropPhiPred(j, p.Label)
			changed = true
		}
	}
	return changed
}

// threadJumps forwards an unconditional jump into a block J whose only
// instructions are phis and whose conditional terminator is decided by the
// values the jumping predecessor supplies.
func threadJumps(fn *Function, rep *Report) bool {
	var c *cfgInfo
	var uses map[int]bool
	for ji := 1; ji < len(fn.Blocks); ji++ {
		j := &fn.Blocks[ji]
		n := phiCount(j)
		if j.Term.Kind != TermIf || len(j.Insts) != n || n == 0 {
			continue
		}
		if c == nil {
			c = buildCFG(fn)
			uses = phiUseOutside(fn)
		}
		local := make(map[int]*Inst, n)
		for ii := range n {
			local[j.Insts[ii].Dst.ID] = &j.Insts[ii]
		}
		escapes := false
		for id := range local {
			if uses[id] {
				escapes = true
			}
		}
		if escapes {
			continue
		}
		for _, p := range c.pred[ji] {
			pred := &fn.Blocks[p]
			if pred.Term.Kind != TermBranch || p == ji {
				continue
			}
			resolve := func(v Value) Value {
				if v.Kind == VReg {
					if phi := local[v.ID]; phi != nil {
						arg, _ := phiArgFor(phi, pred.Label)
						return arg
					}
				}
				return v
			}
			a, b := resolve(j.Term.A), resolve(j.Term.B)
			if a.Kind != Immediate || j.Term.Cmp != CondNZ && b.Kind != Immediate {
				continue
			}
			target := j.Term.Else
			if j.Term.Cmp.Holds(a.Imm, b.Imm) {
				target = j.Term.Then
			}
			ti := c.index[target]
			t := &fn.Blocks[ti]
			already := false
			for _, q := range c.pred[ti] {
				if q == p {
					already = true
				}
			}
			if already && phiCount(t) > 0 || ti == ji {
				continue
			}
			for ii := range phiCount(t) {
				phi := &t.Insts[ii]
				v, _ := phiArgFor(phi, j.Label)
				phi.Phi = append(phi.Phi, PhiArg{Pred: pred.Label, Value: resolve(v)})
			}
			pred.Term = Term{Kind: TermBranch, Then: target}
			dropPhiPred(j, pred.Label)
			rep.BranchesFolded++
			return true
		}
	}
	return false
}

// phiUseOutside marks registers defined by phis that are used anywhere
// other than their own block's terminator or the phis of its successors.
func phiUseOutside(fn *Function) map[int]bool {
	defBlock := make(map[int]int)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range phiCount(b) {
			defBlock[b.Insts[ii].Dst.ID] = bi
		}
	}
	out := make(map[int]bool)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Op == OpPhi {
				for _, arg := range inst.Phi {
					if arg.Value.Kind != VReg {
						continue
					}
					if d, ok := defBlock[arg.Value.ID]; ok && fn.Blocks[d].Label != arg.Pred {
						out[arg.Value.ID] = true
					}
				}
				continue
			}
			forEachUse(inst, func(v *Value) {
				if v.Kind == VReg {
					if _, phi := defBlock[v.ID]; phi {
						out[v.ID] = true
					}
				}
			})
		}
		if b.Term.Kind == TermReturn || b.Term.Kind == TermExit {
			if v := b.Term.Value; v.Kind == VReg {
				if _, phi := defBlock[v.ID]; phi {
					out[v.ID] = true
				}
			}
		}
		if b.Term.Kind == TermIf {
			for _, v := range []Value{b.Term.A, b.Term.B} {
				if d, ok := defBlock[v.ID]; v.Kind == VReg && ok && d != bi {
					out[v.ID] = true
				}
			}
		}
	}
	return out
}
