package backend

// Sparse conditional constant propagation (Wegman & Zadeck, "Constant
// Propagation with Conditional Branches", TOPLAS 1991). Values move down the
// lattice ⊤ → constant → ⊥ at most twice, and edges become executable only
// when a branch can take them, so the analysis is O(edges + uses) and finds
// every constant that simple propagation and branch folding find, including
// constants that only exist because some paths are dead.

type latticeState uint8

const (
	latTop latticeState = iota
	latConst
	latBottom
)

type lattice struct {
	state latticeState
	value uint64
}

type useSite struct {
	block int
	inst  int // -1 for the terminator
}

type sccp struct {
	fn        *Function
	index     map[string]int
	vals      map[int]lattice
	uses      map[int][]useSite
	execBlock []bool
	execEdge  map[[2]int]bool
	edgeWork  [][2]int
	ssaWork   []int
}

func sparseConditionalConstantPropagation(fn *Function, rep *Report) bool {
	if len(fn.Blocks) == 0 {
		return false
	}
	s := &sccp{
		fn:        fn,
		index:     blockIndex(fn),
		vals:      make(map[int]lattice),
		uses:      make(map[int][]useSite),
		execBlock: make([]bool, len(fn.Blocks)),
		execEdge:  make(map[[2]int]bool),
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			forEachUse(&b.Insts[ii], func(v *Value) {
				if v.Kind == VReg {
					s.uses[v.ID] = append(s.uses[v.ID], useSite{bi, ii})
				}
			})
		}
		forEachTermUse(&b.Term, func(v *Value) {
			if v.Kind == VReg {
				s.uses[v.ID] = append(s.uses[v.ID], useSite{bi, -1})
			}
		})
	}
	s.edgeWork = append(s.edgeWork, [2]int{-1, 0})
	s.solve()
	return s.rewrite(rep)
}

func (s *sccp) solve() {
	for len(s.edgeWork) > 0 || len(s.ssaWork) > 0 {
		for len(s.edgeWork) > 0 {
			e := s.edgeWork[len(s.edgeWork)-1]
			s.edgeWork = s.edgeWork[:len(s.edgeWork)-1]
			if s.execEdge[e] {
				continue
			}
			s.execEdge[e] = true
			b := e[1]
			blk := &s.fn.Blocks[b]
			n := phiCount(blk)
			for ii := range n {
				s.visitPhi(b, ii)
			}
			if s.execBlock[b] {
				continue
			}
			s.execBlock[b] = true
			for ii := n; ii < len(blk.Insts); ii++ {
				s.visitInst(b, ii)
			}
			s.visitTerm(b)
		}
		for len(s.ssaWork) > 0 {
			v := s.ssaWork[len(s.ssaWork)-1]
			s.ssaWork = s.ssaWork[:len(s.ssaWork)-1]
			for _, u := range s.uses[v] {
				if !s.execBlock[u.block] {
					continue
				}
				switch {
				case u.inst < 0:
					s.visitTerm(u.block)
				case s.fn.Blocks[u.block].Insts[u.inst].Op == OpPhi:
					s.visitPhi(u.block, u.inst)
				default:
					s.visitInst(u.block, u.inst)
				}
			}
		}
	}
}

func (s *sccp) operand(v Value) lattice {
	switch v.Kind {
	case Immediate:
		return lattice{state: latConst, value: v.Imm}
	case VReg:
		return s.vals[v.ID]
	}
	return lattice{state: latBottom}
}

func (s *sccp) lower(id int, l lattice) {
	old := s.vals[id]
	if old.state == latBottom || old == l || l.state == latTop {
		return
	}
	if old.state == latConst && l.state == latConst && old.value != l.value {
		l = lattice{state: latBottom}
	}
	if old == l {
		return
	}
	s.vals[id] = l
	s.ssaWork = append(s.ssaWork, id)
}

func (s *sccp) visitPhi(b, ii int) {
	inst := &s.fn.Blocks[b].Insts[ii]
	result := lattice{state: latTop}
	for _, arg := range inst.Phi {
		p, ok := s.index[arg.Pred]
		if !ok || !s.execEdge[[2]int{p, b}] {
			continue
		}
		result = meet(result, s.operand(arg.Value))
		if result.state == latBottom {
			break
		}
	}
	s.lower(inst.Dst.ID, result)
}

func meet(a, b lattice) lattice {
	switch {
	case a.state == latTop:
		return b
	case b.state == latTop:
		return a
	case a.state == latConst && b.state == latConst && a.value == b.value:
		return a
	}
	return lattice{state: latBottom}
}

func (s *sccp) visitInst(b, ii int) {
	inst := &s.fn.Blocks[b].Insts[ii]
	if inst.Dst.Kind != VReg {
		return
	}
	s.lower(inst.Dst.ID, s.evaluate(inst))
}

func (s *sccp) evaluate(inst *Inst) lattice {
	bottom := lattice{state: latBottom}
	if !isPureOp(inst.Op) {
		return bottom
	}
	a := s.operand(inst.A)
	if inst.Op == OpMov {
		return a
	}
	if inst.Op == OpSelect {
		b := lattice{state: latConst}
		if inst.Cmp != CondNZ {
			b = s.operand(inst.B)
		}
		c, d := s.operand(inst.C), s.operand(inst.D)
		switch {
		case a.state == latTop || b.state == latTop:
			return lattice{state: latTop}
		case a.state == latConst && b.state == latConst:
			if inst.Cmp.Holds(a.value, b.value) {
				return c
			}
			return d
		}
		return meet(c, d)
	}
	b := s.operand(inst.B)
	// Absorbing elements decide the result even when the other operand varies.
	if v, ok := absorbing(inst.Op, a, b); ok {
		return lattice{state: latConst, value: v}
	}
	if inst.A.Kind == VReg && inst.A == inst.B {
		if v, ok := selfResult(inst.Op); ok {
			return lattice{state: latConst, value: v}
		}
	}
	if a.state == latTop || b.state == latTop {
		return lattice{state: latTop}
	}
	if a.state == latConst && b.state == latConst {
		if v, ok := evalOp(inst.Op, a.value, b.value); ok {
			return lattice{state: latConst, value: v}
		}
	}
	return bottom
}

func absorbing(op Opcode, a, b lattice) (uint64, bool) {
	isConst := func(l lattice, v uint64) bool { return l.state == latConst && l.value == v }
	switch op {
	case OpMul, OpAnd:
		if isConst(a, 0) || isConst(b, 0) {
			return 0, true
		}
	case OpOr:
		if isConst(a, ^uint64(0)) || isConst(b, ^uint64(0)) {
			return ^uint64(0), true
		}
	case OpShl, OpSar:
		if isConst(a, 0) {
			return 0, true
		}
	}
	return 0, false
}

// selfResult is the value of `x op x` when it does not depend on x.
func selfResult(op Opcode) (uint64, bool) {
	switch op {
	case OpSub, OpXor, OpSetNe, OpSetLt, OpSetGt:
		return 0, true
	case OpSetEq, OpSetLe, OpSetGe:
		return 1, true
	}
	return 0, false
}

func (s *sccp) visitTerm(b int) {
	t := &s.fn.Blocks[b].Term
	switch t.Kind {
	case TermBranch:
		s.edgeWork = append(s.edgeWork, [2]int{b, s.index[t.Then]})
	case TermIf:
		then, els := s.index[t.Then], s.index[t.Else]
		a := s.operand(t.A)
		bb := lattice{state: latConst}
		if t.Cmp != CondNZ {
			bb = s.operand(t.B)
		}
		if t.Cmp != CondNZ && t.A.Kind == VReg && t.A == t.B {
			bb = a
			if a.state != latTop {
				a, bb = lattice{state: latConst}, lattice{state: latConst}
			}
		}
		switch {
		case a.state == latTop || bb.state == latTop:
		case a.state == latConst && bb.state == latConst:
			if t.Cmp.Holds(a.value, bb.value) {
				s.edgeWork = append(s.edgeWork, [2]int{b, then})
			} else {
				s.edgeWork = append(s.edgeWork, [2]int{b, els})
			}
		default:
			s.edgeWork = append(s.edgeWork, [2]int{b, then}, [2]int{b, els})
		}
	}
}

func (s *sccp) rewrite(rep *Report) bool {
	changed := false
	subst := substitution{}
	for id, l := range s.vals {
		if l.state == latConst {
			subst[id] = immediate(l.value)
		}
	}
	for bi := range s.fn.Blocks {
		b := &s.fn.Blocks[bi]
		if !s.execBlock[bi] {
			continue
		}
		kept := b.Insts[:0]
		for _, inst := range b.Insts {
			if inst.Dst.Kind == VReg && (inst.Op == OpPhi || isPureOp(inst.Op)) {
				if _, ok := subst[inst.Dst.ID]; ok {
					rep.ConstantsFolded++
					changed = true
					continue
				}
			}
			kept = append(kept, inst)
		}
		b.Insts = kept
		if b.Term.Kind == TermIf {
			then, els := s.index[b.Term.Then], s.index[b.Term.Else]
			takeThen, takeElse := s.execEdge[[2]int{bi, then}], s.execEdge[[2]int{bi, els}]
			if takeThen != takeElse {
				live, dead := b.Term.Then, b.Term.Else
				if takeElse {
					live, dead = dead, live
				}
				dropPhiPred(&s.fn.Blocks[s.index[dead]], b.Label)
				b.Term = Term{Kind: TermBranch, Then: live}
				rep.BranchesFolded++
				changed = true
			}
		}
	}
	// Phi arguments flowing along edges that never execute are dead even when
	// both blocks are reachable.
	for bi := range s.fn.Blocks {
		b := &s.fn.Blocks[bi]
		if !s.execBlock[bi] {
			continue
		}
		for ii := range phiCount(b) {
			inst := &b.Insts[ii]
			out := inst.Phi[:0]
			for _, arg := range inst.Phi {
				if p, ok := s.index[arg.Pred]; ok && s.execEdge[[2]int{p, bi}] {
					out = append(out, arg)
				} else {
					changed = true
				}
			}
			inst.Phi = out
		}
	}
	if len(subst) > 0 {
		subst.apply(s.fn)
	}
	if n := removeUnreachableBlocks(s.fn); n > 0 {
		rep.DeadCodeRemoved += n
		changed = true
	}
	return changed
}
