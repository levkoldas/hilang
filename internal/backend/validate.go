package backend

// ValidateModule checks the invariants every encoder relies on after
// register allocation: every instruction and terminator has its operand
// shape (checkInst, checkTerm), branch and call targets resolve and calls
// pass the callee's parameter count, every block is reachable, no phi
// survives, no effect row is left, parameter loads sit at the head of the
// entry block, conditional branches have distinct targets, registers are
// colors of the target's register file, stack slots are aligned, every
// register is written on every path before it is read (checkAssigned) and
// registers are used consistently with their types (checkLIRTypes). Its
// hash covers the canonical LIR text of every function and the register
// type preconditions that prove the typing.

import (
	"fmt"

	"hilang/internal/hash"
)

type validationReport struct {
	Checks int
	Hash   hash.Hash
	// Records holds the lir check record of every function.
	Records []PassValidation
}

func ValidateModule(m *Module) (validationReport, error) {
	var out validationReport
	if m == nil {
		return out, fmt.Errorf("backend: validate: nil module")
	}
	rf := regFileOf(m)
	byName := functionIndex(m)
	if _, ok := byName[m.Entry]; !ok && (m.Entry != "" || len(m.Exports) == 0) {
		return out, fmt.Errorf("backend: validate: entry %q is missing", m.Entry)
	}
	var texts, proofs []hash.Hash
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		if len(fn.Blocks) == 0 {
			return out, fmt.Errorf("backend: validate: %s has no blocks", fn.Name)
		}
		if fn.Facts.Effects != nil || fn.Facts.OpenRow || fn.Facts.EvidenceSlots != nil {
			return out, fmt.Errorf("backend: validate: %s: effect row survives lowering", fn.Name)
		}
		if err := verifyCalls(m, fn, byName); err != nil {
			return out, err
		}
		labels := make(map[string]bool, len(fn.Blocks))
		for i := range fn.Blocks {
			if labels[fn.Blocks[i].Label] {
				return out, fmt.Errorf("backend: validate: %s: duplicate block %q", fn.Name, fn.Blocks[i].Label)
			}
			labels[fn.Blocks[i].Label] = true
		}
		fail := func(b *Block, format string, args ...any) error {
			return fmt.Errorf("backend: validate: %s/%s: %s", fn.Name, b.Label, fmt.Sprintf(format, args...))
		}
		var bad error
		check := func(b *Block) func(*Value) {
			return func(v *Value) {
				switch v.Kind {
				case VReg:
					if v.ID < 0 || v.ID > 63 || rf.avail&(1<<uint(v.ID)) == 0 {
						bad = fail(b, "register %d outside the register file", v.ID)
					}
				case StackSlot:
					if v.ID < 0 || v.ID%8 != 0 {
						bad = fail(b, "invalid stack slot %d", v.ID)
					}
				}
				out.Checks++
			}
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			params := bi == 0
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				switch {
				case inst.Op == OpPhi:
					return out, fail(b, "phi after SSA destruction")
				case inst.Op == OpLoadParam && !params:
					return out, fail(b, "parameter load outside the entry head")
				case inst.Op != OpLoadParam:
					params = false
				}
				if err := checkInst(inst, true); err != nil {
					return out, fail(b, "%v", err)
				}
				check(b)(&inst.Dst)
				forEachUse(inst, check(b))
				if bad != nil {
					return out, bad
				}
			}
			t := &b.Term
			if err := checkTerm(t, true); err != nil {
				return out, fail(b, "%v", err)
			}
			for _, label := range successorLabels(t) {
				if !labels[label] {
					return out, fail(b, "unresolved branch target %q", label)
				}
			}
			if t.Kind == TermIf && t.Then == t.Else {
				return out, fail(b, "conditional branch with equal targets")
			}
			forEachTermUse(t, check(b))
			if bad != nil {
				return out, bad
			}
		}
		c := reachableCFG(fn)
		for bi := range fn.Blocks {
			if !c.reachable(bi) {
				return out, fail(&fn.Blocks[bi], "unreachable block")
			}
		}
		acyclic := lirAcyclic(c)
		if err := hiddenTailCall(fn); err != nil {
			return out, err
		}
		if err := checkAssigned(fn, rf, c, acyclic); err != nil {
			return out, err
		}
		pre, err := checkLIRTypes(fn, rf, c, acyclic)
		if err != nil {
			return out, err
		}
		h := fn.Hash()
		texts = append(texts, h)
		proofs = append(proofs, hash.Bytes(pre))
		v := PassValidation{Pass: stageLIR, Function: fn.Name, Before: h, After: h}
		v.claim(relChecked, pre)
		out.Records = append(out.Records, v)
	}
	out.Hash = hash.From(append(texts, proofs...))
	return out, nil
}

// lirAcyclic reports whether reverse postorder is topological: every
// reachable edge must go forward in that order.
func lirAcyclic(c *cfgInfo) bool {
	for i, b := range c.rpo {
		for _, s := range c.succ[b] {
			if c.order[s] <= i {
				return false
			}
		}
	}
	return true
}

// checkAssigned checks that each register read follows a write on every
// path. Entry starts empty; other blocks intersect their predecessors'
// exit masks. Stack slots are not tracked.
func checkAssigned(fn *Function, rf *regFile, c *cfgInfo, acyclic bool) error {
	out := make([]uint64, len(fn.Blocks))
	for i := range out {
		out[i] = ^uint64(0)
	}
	input := func(bi int) uint64 {
		if bi == 0 {
			return 0
		}
		mask := ^uint64(0)
		for _, p := range c.pred[bi] {
			mask &= out[p]
		}
		return mask
	}
	if !acyclic {
		// Summarize each block as in&keep | gen. Only the fixpoint needs
		// those summaries; the final check inspects individual reads.
		type blockTransfer struct{ keep, gen uint64 }
		transfers := make([]blockTransfer, len(fn.Blocks))
		for _, bi := range c.rpo {
			t := blockTransfer{keep: ^uint64(0)}
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				kill := clobberMask(rf, inst)
				t.keep &^= kill
				t.gen &^= kill
				if inst.Dst.Kind == VReg {
					t.gen |= 1 << uint(inst.Dst.ID)
				}
			}
			transfers[bi] = t
		}
		for changed := true; changed; {
			changed = false
			for _, bi := range c.rpo {
				t := transfers[bi]
				o := input(bi)&t.keep | t.gen
				if o != out[bi] {
					out[bi], changed = o, true
				}
			}
		}
	}
	for _, bi := range c.rpo {
		b := &fn.Blocks[bi]
		mask := input(bi)
		var bad error
		read := func(v *Value) {
			if bad == nil && v.Kind == VReg && mask&(1<<uint(v.ID)) == 0 {
				bad = fmt.Errorf("backend: validate: %s/%s: r%d read before it is written", fn.Name, b.Label, v.ID)
			}
		}
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			forEachUse(inst, read)
			if bad != nil {
				return bad
			}
			mask &^= clobberMask(rf, inst)
			if inst.Dst.Kind == VReg {
				mask |= 1 << uint(inst.Dst.ID)
			}
		}
		forEachTermUse(&b.Term, read)
		if bad != nil {
			return bad
		}
		if acyclic {
			out[bi] = mask
		}
	}
	return nil
}
