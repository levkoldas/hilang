package backend

// If-conversion ("branch-shape"): a conditional branch whose arms only
// compute a few pure values that meet in phis is replaced by straight-line
// code that computes both arms and picks the results with selects (CMOV on
// x86-64, CSEL on AArch64). A mispredicted branch costs 15–20 cycles on
// current cores, a select one or two, so small arms win whenever the branch
// is not almost perfectly predictable; arms stay branches when they are cold
// (statically predictable), large, or control a loop.
//
// Shapes handled, with H the branching block and J the join:
//
//	diamond:  H → T → J, H → F → J
//	triangle: H → T → J, H → J   (either arm may be the empty one)
//	returns:  H → T (return), H → F (return): both arms end the function

const (
	ifConvertBudget = 4 // total cost of speculated instructions
	ifConvertPhis   = 3 // selects introduced per conversion
)

// ct-branchless: in a constant_time function every convertible branch is
// converted whatever its size, so no control flow depends on a secret.
func isUnboundedIfConvert(fn *Function) bool {
	return len(fn.Facts.Secret) > 0
}

func exceedsConvertBudget(fn *Function, cost int) bool {
	return !isUnboundedIfConvert(fn) && cost > ifConvertBudget
}

func exceedsConvertPhis(fn *Function, phis int) bool {
	return !isUnboundedIfConvert(fn) && phis > ifConvertPhis
}

func ifConvert(fn *Function, rep *Report) bool {
	changed := false
	for {
		var c *cfgInfo
		done := true
		for h := range fn.Blocks {
			if fn.Blocks[h].Term.Kind != TermIf {
				continue
			}
			if c == nil {
				c = analyzeCFG(fn)
			}
			if c.reachable(h) && tryIfConvert(fn, c, h) {
				rep.BranchesFolded++
				if len(fn.Facts.Secret) > 0 {
					rep.CTBranchesConverted++
				}
				changed, done = true, false
				break
			}
		}
		if done {
			if changed {
				rep.Strategies = append(rep.Strategies, "branch-shape")
			}
			return changed
		}
	}
}

// armCost reports whether block x is a speculatable single-entry arm of h
// and the cost of its instructions.
func armCost(fn *Function, c *cfgInfo, h, x int) (int, bool) {
	b := &fn.Blocks[x]
	if len(c.pred[x]) != 1 || c.pred[x][0] != h || b.Cold {
		return 0, false
	}
	cost := 0
	for i := range b.Insts {
		inst := &b.Insts[i]
		if !floating(inst) {
			return 0, false
		}
		cost += opCost(inst.Op)
	}
	return cost, true
}

// convertibleArm reports whether block x is a speculatable single-entry arm
// of h that jumps to some join; it returns the join and the arm's cost.
func convertibleArm(fn *Function, c *cfgInfo, h, x int) (int, int, bool) {
	b := &fn.Blocks[x]
	if len(c.pred[x]) != 1 || c.pred[x][0] != h || b.Term.Kind != TermBranch || b.Cold {
		return 0, 0, false
	}
	cost := 0
	for i := range b.Insts {
		inst := &b.Insts[i]
		if !floating(inst) {
			return 0, 0, false
		}
		cost += opCost(inst.Op)
	}
	return c.index[b.Term.Then], cost, true
}

func tryIfConvert(fn *Function, c *cfgInfo, h int) bool {
	hb := &fn.Blocks[h]
	t, f := c.index[hb.Term.Then], c.index[hb.Term.Else]
	if tryConvertReturns(fn, c, h, t, f) {
		return true
	}
	var arms []int // blocks whose instructions move into h
	var join int
	cost := 0
	tj, tc, tOK := convertibleArm(fn, c, h, t)
	fj, fc, fOK := convertibleArm(fn, c, h, f)
	switch {
	case tOK && fOK && tj == fj:
		arms, join, cost = []int{t, f}, tj, tc+fc
	case tOK && tj == f:
		arms, join, cost = []int{t}, f, tc
	case fOK && fj == t:
		arms, join, cost = []int{f}, t, fc
	default:
		return false
	}
	if exceedsConvertBudget(fn, cost) || join == h {
		return false
	}
	// Loop control flow stays a branch: the arms and the join must sit in
	// h's loop, so no arm exits or enters a loop. The join may be that
	// loop's header: both arms are then latches carrying different next
	// values (collatz's `n&1 ? 3n+1 : n>>1`), and the select makes h the
	// single latch, trading a data-dependent back-edge choice for a CMOV.
	for _, x := range append(arms, join) {
		if c.loopOf[x] != c.loopOf[h] {
			return false
		}
	}
	jb := &fn.Blocks[join]
	n := phiCount(jb)
	if exceedsConvertPhis(fn, n) {
		return false
	}
	// The label through which each side of the branch reaches the join.
	thenVia, elseVia := hb.Label, hb.Label
	if t != join {
		thenVia = fn.Blocks[t].Label
	}
	if f != join {
		elseVia = fn.Blocks[f].Label
	}
	next := maxVReg(fn) + 1
	var selects []Inst
	for ii := range n {
		phi := &jb.Insts[ii]
		vt, okT := phiArgFor(phi, thenVia)
		vf, okF := phiArgFor(phi, elseVia)
		if !okT || !okF {
			return false
		}
		sel := regValue(next)
		next++
		selects = append(selects, Inst{Op: OpSelect, Cmp: hb.Term.Cmp, Dst: sel,
			A: hb.Term.A, B: hb.Term.B, C: vt, D: vf})
	}
	// Commit: hoist the arms, add the selects, jump straight to the join.
	for _, x := range arms {
		hb.Insts = append(hb.Insts, fn.Blocks[x].Insts...)
		fn.Blocks[x].Insts = nil
	}
	hb.Insts = append(hb.Insts, selects...)
	for ii := range n {
		phi := &jb.Insts[ii]
		kept := phi.Phi[:0]
		for _, arg := range phi.Phi {
			if arg.Pred != thenVia && arg.Pred != elseVia {
				kept = append(kept, arg)
			}
		}
		phi.Phi = append(kept, PhiArg{Pred: hb.Label, Value: selects[ii].Dst})
	}
	hb.Term = Term{Kind: TermBranch, Then: jb.Label}
	removeUnreachableBlocks(fn)
	return true
}

// tryConvertReturns turns `if c then (…; return x) else (…; return y)` with
// small pure arms into `…; …; return select(c, x, y)`.
func tryConvertReturns(fn *Function, c *cfgInfo, h, t, f int) bool {
	hb, tb, fb := &fn.Blocks[h], &fn.Blocks[t], &fn.Blocks[f]
	kind := tb.Term.Kind
	if kind != TermReturn && kind != TermExit || fb.Term.Kind != kind || t == f {
		return false
	}
	tc, okT := armCost(fn, c, h, t)
	fc, okF := armCost(fn, c, h, f)
	if !okT || !okF || exceedsConvertBudget(fn, tc+fc) {
		return false
	}
	sel := Inst{Op: OpSelect, Cmp: hb.Term.Cmp, Dst: regValue(maxVReg(fn) + 1),
		A: hb.Term.A, B: hb.Term.B, C: tb.Term.Value, D: fb.Term.Value}
	hb.Insts = append(hb.Insts, tb.Insts...)
	hb.Insts = append(hb.Insts, fb.Insts...)
	hb.Insts = append(hb.Insts, sel)
	hb.Term = Term{Kind: kind, Value: sel.Dst}
	removeUnreachableBlocks(fn)
	return true
}
