package backend

import "fmt"

// verifySSA checks the SSA invariants listed at the top of ssa.go, plus that
// parameter loads form the head of the entry block. It runs in
// O(B·d + I + U): one dominator tree (CHK dominators, O(1) interval dominance
// queries) and a linear sweep over instructions and uses. Uses inside
// unreachable blocks, and phi arguments arriving from unreachable
// predecessors, are not checked for dominance since no execution reaches them.
func verifySSA(fn *Function) error {
	fail := func(label, format string, args ...any) error {
		return fmt.Errorf("backend: ssa: %s/%s: %s", fn.Name, label, fmt.Sprintf(format, args...))
	}
	if len(fn.Blocks) == 0 {
		return fail("", "function has no blocks")
	}
	index := make(map[string]int, len(fn.Blocks))
	for bi := range fn.Blocks {
		label := fn.Blocks[bi].Label
		if _, exists := index[label]; exists {
			return fail(label, "duplicate block label")
		}
		index[label] = bi
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for _, s := range successorLabels(&b.Term) {
			if _, exists := index[s]; !exists {
				return fail(b.Label, "branch to unknown block %q", s)
			}
		}
		if b.Term.Kind == TermIf && b.Term.Then == b.Term.Else {
			return fail(b.Label, "conditional branch with identical targets %q", b.Term.Then)
		}
	}
	for _, i := range append(append([]int(nil), fn.Facts.Secret...), fn.Facts.FlowSecret...) {
		if i < 0 || i >= len(fn.Params) {
			return fail("", "secret parameter index %d out of range for %d parameters", i, len(fn.Params))
		}
	}
	for _, i := range fn.Facts.ColdPaths {
		if i < 0 {
			return fail("", "negative cold path index %d", i)
		}
	}
	loaded := make(map[uint64]bool)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if err := checkInst(inst, false); err != nil {
				return fail(b.Label, "%v", err)
			}
			if inst.Op == OpLoadParam {
				if inst.B.Imm >= uint64(len(fn.Params)) {
					return fail(b.Label, "parameter %d out of range for %d parameters", int64(inst.B.Imm), len(fn.Params))
				}
				if loaded[inst.B.Imm] {
					return fail(b.Label, "parameter %d loaded twice", inst.B.Imm)
				}
				loaded[inst.B.Imm] = true
			}
		}
		if err := checkTerm(&b.Term, false); err != nil {
			return fail(b.Label, "%v", err)
		}
	}
	c := &cfgInfo{index: index}
	c.linkEdges(fn.Blocks)
	c.computeRPO()
	c.computeDominators()

	n := maxVReg(fn) + 1
	defBlock := make([]int32, n)
	defPos := make([]int32, n)
	for i := range defBlock {
		defBlock[i] = -1
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		phiHead, paramHead := true, bi == 0
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Op == OpPhi {
				if bi == 0 {
					return fail(b.Label, "phi in the entry block")
				}
				if !phiHead {
					return fail(b.Label, "phi after non-phi")
				}
			} else {
				phiHead = false
			}
			if inst.Op == OpLoadParam {
				if !paramHead {
					return fail(b.Label, "parameter load outside the entry head")
				}
			} else {
				paramHead = false
			}
			if d := inst.Dst; d.Kind == VReg {
				if defBlock[d.ID] >= 0 {
					return fail(b.Label, "v%d defined twice", d.ID)
				}
				defBlock[d.ID], defPos[d.ID] = int32(bi), int32(ii)
			}
		}
	}

	var err error
	check := func(v *Value, useBlock, usePos int) {
		if err != nil || v.Kind != VReg {
			return
		}
		db, dp := int(defBlock[v.ID]), int(defPos[v.ID])
		switch {
		case db < 0:
			err = fail(fn.Blocks[useBlock].Label, "v%d used but never defined", v.ID)
		case db == useBlock:
			if dp >= usePos {
				err = fail(fn.Blocks[useBlock].Label, "v%d used before its definition", v.ID)
			}
		case !c.dominates(db, useBlock):
			err = fail(fn.Blocks[useBlock].Label, "definition of v%d in %q does not dominate use in %q",
				v.ID, fn.Blocks[db].Label, fn.Blocks[useBlock].Label)
		}
	}
	preds := make(map[string]bool)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		clear(preds)
		for _, p := range c.pred[bi] {
			preds[fn.Blocks[p].Label] = false
		}
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Op != OpPhi {
				if c.reachable(bi) {
					forEachUse(inst, func(v *Value) { check(v, bi, ii) })
				}
				continue
			}
			if len(inst.Phi) != len(c.pred[bi]) {
				return fail(b.Label, "phi v%d has %d arguments for %d predecessors", inst.Dst.ID, len(inst.Phi), len(c.pred[bi]))
			}
			for k := range inst.Phi {
				arg := &inst.Phi[k]
				used, ok := preds[arg.Pred]
				if !ok {
					return fail(b.Label, "phi v%d has argument for non-predecessor %q", inst.Dst.ID, arg.Pred)
				}
				if used {
					return fail(b.Label, "phi v%d argument for %q repeated", inst.Dst.ID, arg.Pred)
				}
				preds[arg.Pred] = true
			}
			for k := range inst.Phi {
				arg := &inst.Phi[k]
				if p := c.index[arg.Pred]; c.reachable(bi) && c.reachable(p) {
					check(&arg.Value, p, len(fn.Blocks[p].Insts))
				}
			}
			for k := range inst.Phi {
				preds[inst.Phi[k].Pred] = false
			}
		}
		if c.reachable(bi) {
			forEachTermUse(&b.Term, func(v *Value) { check(v, bi, len(b.Insts)) })
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// verifyModuleSSA runs verifySSA, verifyCalls and verifyTypes on every function and
// returns the first error.
func verifyModuleSSA(m *Module) error {
	byName := functionIndex(m)
	for i := range m.Functions {
		if err := verifySSA(&m.Functions[i]); err != nil {
			return err
		}
		if err := verifyCalls(m, &m.Functions[i], byName); err != nil {
			return err
		}
		if err := verifyTypes(&m.Functions[i]); err != nil {
			return err
		}
	}
	return nil
}

func functionIndex(m *Module) map[string]int {
	byName := make(map[string]int, len(m.Functions))
	for i := range m.Functions {
		byName[m.Functions[i].Name] = i
	}
	return byName
}

// verifyCalls checks that every call and spawn in fn names a function of m
// and that calls pass exactly the callee's parameter count.
func verifyCalls(m *Module, fn *Function, byName map[string]int) error {
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Op != OpCall && inst.Op != OpSpawn && inst.Op != OpFuncAddr {
				continue
			}
			i, ok := byName[inst.Target]
			sig, external := m.External[inst.Target]
			if inst.Op == OpFuncAddr {
				if !ok && !external {
					return fmt.Errorf("backend: calls: %s/%s: address of unknown function %q", fn.Name, b.Label, inst.Target)
				}
				continue
			}
			n := len(sig.Params)
			switch {
			case ok:
				n = len(m.Functions[i].Params)
			case !external || inst.Op == OpSpawn:
				return fmt.Errorf("backend: calls: %s/%s: unresolved call target %q", fn.Name, b.Label, inst.Target)
			}
			if inst.Op == OpCall && len(inst.Args) != n {
				return fmt.Errorf("backend: calls: %s/%s: call to %q with %d arguments: arity %d", fn.Name, b.Label, inst.Target, len(inst.Args), n)
			}
		}
	}
	return nil
}
