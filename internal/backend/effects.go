package backend

// callClass is what a call's effects let the optimizer do with it.
type callClass uint8

const (
	// callPure: no effects; value numbering merges and moves it freely.
	callPure callClass = iota
	// callDeterministic: its only effects are leaving abnormally
	// (exceptions, divergence) and it touches no memory, so a call
	// dominated by an identical one that returned returns the same value.
	// Captured arguments do not matter: without reads or allocation the
	// result is a function of the arguments.
	callDeterministic
	// callEffectful: everything else.
	callEffectful
)

// removableCalls maps each function to whether a call to it whose result
// is unused may be deleted: it is pure and can never exit — no exit block
// (bounds, division and match traps), no checked operation that may
// overflow, no call to a function that may exit. Arena exhaustion is not
// an exit that keeps a call alive, as with an unused allocation.
func removableCalls(m *Module) map[string]bool {
	removable := make(map[string]bool, len(m.Functions))
	for i := range m.Functions {
		fn := &m.Functions[i]
		removable[fn.Name] = fn.Facts.Pure && !exitsLocally(fn)
	}
	for changed := true; changed; {
		changed = false
		for i := range m.Functions {
			fn := &m.Functions[i]
			if !removable[fn.Name] {
				continue
			}
		scan:
			for bi := range fn.Blocks {
				for _, inst := range fn.Blocks[bi].Insts {
					// An indirect callee is unknown: it may exit.
					if inst.Op == OpCall && !removable[inst.Target] || inst.Op == OpCallIndirect {
						removable[fn.Name], changed = false, true
						break scan
					}
				}
			}
		}
	}
	return removable
}

// exitsLocally reports whether fn itself may end the program: an exit
// terminator or a checked operation that may trap.
func exitsLocally(fn *Function) bool {
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		if b.Term.Kind == TermExit {
			return true
		}
		for ii := range b.Insts {
			if inst := &b.Insts[ii]; isCheckedOp(inst.Op) && !isSpeculatable(inst) {
				return true
			}
		}
	}
	return false
}

// abnormalLabels are the effects that only end a computation abnormally.
var abnormalLabels = map[string]bool{"exn": true, "throw": true, "raise": true, "div": true}

// classifyCalls classifies every function of m as a callee.
func classifyCalls(m *Module, sums map[string]*modRef) map[string]callClass {
	classes := make(map[string]callClass, len(m.Functions))
	for i := range m.Functions {
		fn := &m.Functions[i]
		classes[fn.Name] = classifyFunction(fn, sums[fn.Name])
	}
	return classes
}

func classifyFunction(fn *Function, s *modRef) callClass {
	if fn.Facts.Pure {
		return callPure
	}
	if fn.Facts.OpenRow || s == nil || s.writes() || s.reads || s.allocates {
		return callEffectful
	}
	for _, e := range fn.Facts.Effects {
		if !abnormalLabels[canonicalEffectLabel(e)] {
			return callEffectful
		}
	}
	return callDeterministic
}

// eliminateRedundantCalls replaces a deterministic call dominated by an
// identical one with a copy of the earlier result: dominator-based value
// numbering with a scoped hash table (Alpern, Wegman and Zadeck, POPL
// 1988; Click, PLDI 1995), O(I) expected. Pure calls are left to the
// aegraph's value numbering.
func eliminateRedundantCalls(fn *Function, classes map[string]callClass, rep *Report) bool {
	c := dominatorCFG(fn)
	if len(c.rpo) == 0 {
		return false
	}
	scope := map[callKey]Value{}
	changed := false
	var undo []callKey
	var walk func(b int)
	walk = func(b int) {
		mark := len(undo)
		blk := &fn.Blocks[b]
		for ii := range blk.Insts {
			inst := &blk.Insts[ii]
			if inst.Op != OpCall || inst.Dst.Kind != VReg || classes[inst.Target] != callDeterministic {
				continue
			}
			key := keyForCall(inst)
			if v, hit := scope[key]; hit {
				*inst = Inst{Op: OpMov, Dst: inst.Dst, A: v}
				rep.CallsDeduplicated++
				changed = true
				continue
			}
			undo = append(undo, key)
			scope[key] = inst.Dst
		}
		for _, k := range c.children[b] {
			walk(k)
		}
		for _, key := range undo[mark:] {
			delete(scope, key)
		}
		undo = undo[:mark]
	}
	walk(c.rpo[0])
	return changed
}
