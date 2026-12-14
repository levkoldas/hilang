package backend

// Tail-recursion elimination turns self-recursive calls in tail position into
// branches to a loop header whose phis carry the parameters, so recursion
// runs in constant stack space with no call overhead.
//
// It also performs accumulator recursion elimination (as LLVM's
// TailRecursionElimination does): a recursive call whose result is combined
// with an independent value by an associative and commutative operation
// (add, mul, and, or, xor) right before returning, such as
// `n * fact(n - 1)`, is rewritten to thread a running accumulator through
// the loop; every other return then combines its value with the
// accumulator. Wrapping 64-bit arithmetic keeps these operations associative
// and commutative, so the rewrite is exact.

type tailSite struct {
	block int
	call  int    // index of the recursive call
	acc   Opcode // accumulation operator, or OpMov for a plain tail call
	other Value  // operand combined with the call result
}

func accumulatorIdentity(op Opcode) uint64 {
	switch op {
	case OpMul:
		return 1
	case OpAnd:
		return ^uint64(0)
	}
	return 0
}

func isAccumulator(op Opcode) bool {
	switch op {
	case OpAdd, OpMul, OpAnd, OpOr, OpXor:
		return true
	}
	return false
}

// findTailSite recognizes `r = call self(...); [independent pure code];
// return r` and `r = call self(...); ...; u = r op x; return u`.
func findTailSite(fn *Function, bi int, uses map[int]int) (tailSite, bool) {
	b := &fn.Blocks[bi]
	if b.Term.Kind != TermReturn || b.Term.Value.Kind != VReg {
		return tailSite{}, false
	}
	call := -1
	for ii := len(b.Insts) - 1; ii >= 0; ii-- {
		inst := &b.Insts[ii]
		if inst.Op == OpCall {
			if inst.Target == fn.Name && inst.Dst.Kind == VReg {
				call = ii
			}
			break
		}
		if inst.Op == OpPhi || !isSpeculatable(inst) {
			return tailSite{}, false
		}
	}
	if call < 0 {
		return tailSite{}, false
	}
	r := b.Insts[call].Dst
	ret := b.Term.Value
	if ret == r {
		if uses[r.ID] != 1 {
			return tailSite{}, false
		}
		return tailSite{block: bi, call: call, acc: OpMov}, true
	}
	// Accumulator form: exactly one instruction after the call reads r, it
	// produces the returned value, and nothing else depends on either.
	site := tailSite{block: bi, call: call}
	found := false
	for ii := call + 1; ii < len(b.Insts); ii++ {
		inst := &b.Insts[ii]
		readsR := false
		forEachUse(inst, func(v *Value) {
			if *v == r {
				readsR = true
			}
		})
		if !readsR {
			continue
		}
		if found || inst.Dst != ret || !isAccumulator(inst.Op) || inst.A == inst.B {
			return tailSite{}, false
		}
		site.acc = inst.Op
		site.other = inst.A
		if inst.A == r {
			site.other = inst.B
		}
		found = true
	}
	if !found || uses[r.ID] != 1 || uses[ret.ID] != 1 {
		return tailSite{}, false
	}
	return site, true
}

func useCounts(fn *Function) map[int]int {
	uses := make(map[int]int)
	count := func(v *Value) {
		if v.Kind == VReg {
			uses[v.ID]++
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			forEachUse(&b.Insts[ii], count)
		}
		forEachTermUse(&b.Term, count)
	}
	return uses
}

func eliminateTailRecursion(fn *Function, rep *Report) bool {
	if len(fn.Blocks) == 0 {
		return false
	}
	uses := useCounts(fn)
	var sites []tailSite
	acc := OpMov
	for bi := range fn.Blocks {
		site, ok := findTailSite(fn, bi, uses)
		if !ok {
			continue
		}
		if site.acc != OpMov {
			if acc != OpMov && acc != site.acc {
				continue
			}
			acc = site.acc
		}
		sites = append(sites, site)
	}
	if len(sites) == 0 {
		return false
	}

	// Split the entry: parameters stay in the entry block, everything else
	// moves to a new loop header.
	entry := &fn.Blocks[0]
	params := 0
	for params < len(entry.Insts) && entry.Insts[params].Op == OpLoadParam {
		params++
	}
	used := labelSet(fn)
	headerLabel := uniqueLabel(fn, used, fn.Name+".tailrec")
	header := Block{
		Label: headerLabel,
		Insts: append([]Inst(nil), entry.Insts[params:]...),
		Term:  entry.Term,
	}
	for _, s := range successorLabels(&entry.Term) {
		for bi := range fn.Blocks {
			if fn.Blocks[bi].Label == s {
				renamePhiPred(&fn.Blocks[bi], entry.Label, headerLabel)
			}
		}
	}
	paramLoads := append([]Inst(nil), entry.Insts[:params]...)
	entry.Insts = paramLoads
	entry.Term = Term{Kind: TermBranch, Then: headerLabel}
	// Site block indices shift by one for every site after the entry; a site
	// in the entry itself now lives in the header.
	fn.Blocks = append(fn.Blocks[:1], append([]Block{header}, fn.Blocks[1:]...)...)
	for i := range sites {
		if sites[i].block == 0 {
			sites[i].call -= params
		}
		sites[i].block++
	}

	next := maxVReg(fn) + 1
	fresh := func() Value {
		v := regValue(next)
		next++
		return v
	}
	subst := substitution{}
	paramOf := make(map[int]int) // header phi register -> parameter index
	var phis []Inst
	for _, load := range paramLoads {
		if load.Dst.Kind != VReg {
			continue
		}
		phi := fresh()
		paramOf[phi.ID] = int(load.B.Imm)
		subst[load.Dst.ID] = phi
		phis = append(phis, Inst{Op: OpPhi, Dst: phi, Phi: []PhiArg{{Pred: entry.Label, Value: load.Dst}}})
	}
	var accPhi Value
	if acc != OpMov {
		accPhi = fresh()
		phis = append(phis, Inst{Op: OpPhi, Dst: accPhi, Phi: []PhiArg{{Pred: entry.Label, Value: immediate(accumulatorIdentity(acc))}}})
	}
	h := &fn.Blocks[1]
	h.Insts = append(phis, h.Insts...)
	for i := range sites {
		sites[i].call += len(phis) * boolInt(sites[i].block == 1)
	}
	entryArgs := make([]PhiArg, len(phis))
	for ii := range phis {
		entryArgs[ii] = phis[ii].Phi[0]
	}
	subst.apply(fn)
	// The phis' entry arguments must keep naming the original parameters.
	for ii := range phis {
		h.Insts[ii].Phi[0] = entryArgs[ii]
	}

	isSite := make(map[int]bool, len(sites))
	for _, site := range sites {
		b := &fn.Blocks[site.block]
		isSite[site.block] = true
		call := b.Insts[site.call]
		args := call.Args
		for ii := range phis {
			phi := &h.Insts[ii]
			if phi.Dst == accPhi {
				continue
			}
			arg := phi.Dst
			if idx := paramOf[phi.Dst.ID]; idx < len(args) {
				arg = args[idx]
			}
			phi.Phi = append(phi.Phi, PhiArg{Pred: b.Label, Value: arg})
		}
		rest := append([]Inst(nil), b.Insts[:site.call]...)
		var accArg Value
		for ii := site.call + 1; ii < len(b.Insts); ii++ {
			inst := b.Insts[ii]
			if inst.Dst == b.Term.Value && site.acc != OpMov {
				continue
			}
			rest = append(rest, inst)
		}
		if acc != OpMov {
			accArg = accPhi
			if site.acc != OpMov {
				accArg = fresh()
				rest = append(rest, Inst{Op: acc, Dst: accArg, A: accPhi, B: subst.resolve(site.other)})
			}
			for ii := range phis {
				if h.Insts[ii].Dst == accPhi {
					h.Insts[ii].Phi = append(h.Insts[ii].Phi, PhiArg{Pred: b.Label, Value: accArg})
				}
			}
		}
		b.Insts = rest
		b.Term = Term{Kind: TermBranch, Then: headerLabel}
	}
	if acc != OpMov {
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			if isSite[bi] || b.Term.Kind != TermReturn {
				continue
			}
			v := fresh()
			b.Insts = append(b.Insts, Inst{Op: acc, Dst: v, A: accPhi, B: b.Term.Value})
			b.Term.Value = v
		}
	}
	rep.TailCallsEliminated += len(sites)
	rep.LoopsCreated++
	rep.Strategies = append(rep.Strategies, "tail-recursion")
	return true
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
