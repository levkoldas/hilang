package backend

// eliminateDeadCode is a mark-and-sweep dead-code elimination over SSA form.
// Roots are effects (impure calls, possibly trapping divisions) and values
// read by terminators; liveness flows backwards through operands and phi
// arguments, so dead phi cycles left by loop transformations disappear too,
// which a use-count based pass cannot achieve. Calls to pure functions are
// deletable because HILANG functions are total unless they declare `div`.
// Cost O(instructions + operands).
func eliminateDeadCode(fn *Function, pure map[string]bool, rep *Report) bool {
	def := make(map[int]*Inst)
	var work []int
	live := make(map[int]bool)
	mark := func(v *Value) {
		if v.Kind == VReg && !live[v.ID] {
			live[v.ID] = true
			work = append(work, v.ID)
		}
	}
	root := func(inst *Inst) bool {
		return hasSideEffect(inst, pure) || inst.Dst.Kind != VReg
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Dst.Kind == VReg {
				def[inst.Dst.ID] = inst
			}
			if root(inst) {
				if inst.Dst.Kind == VReg {
					mark(&inst.Dst)
				} else {
					forEachUse(inst, mark)
				}
			}
		}
		forEachTermUse(&b.Term, mark)
	}
	for len(work) > 0 {
		id := work[len(work)-1]
		work = work[:len(work)-1]
		if inst := def[id]; inst != nil {
			forEachUse(inst, mark)
		}
	}
	changed := false
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		kept := b.Insts[:0]
		for _, inst := range b.Insts {
			if inst.Dst.Kind == VReg && !live[inst.Dst.ID] && !root(&inst) {
				rep.DeadCodeRemoved++
				changed = true
				continue
			}
			kept = append(kept, inst)
		}
		b.Insts = kept
	}
	return changed
}
