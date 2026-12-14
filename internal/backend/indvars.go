package backend

// Induction-variable simplification and loop deletion.
//
// For a counted loop whose header decides the exit, this pass computes the
// trip count N in closed form and replaces every use of a loop-carried value
// after the loop by its exit value, expressed with chains of recurrences
// (Bachmann, Wang & Zima, "Chains of Recurrences", ISSAC 1994):
//
//	i   = {i0, +, s}             exit value i0 + s·N
//	acc = {a0, +, c·i + v}       exit value a0 + N·(c·i0 + v) + c·s·N(N−1)/2
//
// with s = ±1 and the step of acc affine in the induction variable i. A loop
// whose results are all replaced and which has no effects is then deleted:
// HILANG functions are total, so a side-effect-free loop is unobservable apart
// from its results ("dead-total-dce"). This turns accumulation loops such as
// Σ_{k≤n} k from O(n) into O(1). All arithmetic is modulo 2^64, matching the
// IR, and N(N−1)/2 halves whichever factor is even so no bit is lost.

type affineTerm struct {
	v Value
	k uint64
}

// affineForm is coef·i + konst + Σ k·v over loop-invariant values v.
type affineForm struct {
	coef  uint64
	konst uint64
	terms []affineTerm
}

func (f affineForm) scale(k uint64) affineForm {
	out := affineForm{coef: f.coef * k, konst: f.konst * k}
	for _, t := range f.terms {
		out.terms = append(out.terms, affineTerm{t.v, t.k * k})
	}
	return out
}

func (f affineForm) add(g affineForm) affineForm {
	out := affineForm{coef: f.coef + g.coef, konst: f.konst + g.konst}
	out.terms = append(append(out.terms, f.terms...), g.terms...)
	return out
}

func (f affineForm) constant() bool { return f.coef == 0 && len(f.terms) == 0 }

type loopShape struct {
	cfg      *cfgInfo
	loop     int
	header   int
	pre      int
	latch    int
	exit     int
	defs     map[int]*Inst // definitions inside the loop
	defBlock map[int]int
}

func (s *loopShape) inLoop(b int) bool { return s.cfg.inLoop(s.loop, b) }

func (s *loopShape) invariant(v Value) bool {
	if v.Kind == Immediate {
		return true
	}
	if v.Kind != VReg {
		return false
	}
	_, inside := s.defs[v.ID]
	return !inside
}

// affine expresses v as an affine function of the induction variable iv via
// cycle-guarded memoized DFS over loop-body SSA definitions.
func (s *loopShape) affine(v, iv Value) (affineForm, bool) {
	type memoEntry struct {
		form affineForm
		ok   bool
	}
	memo := make(map[int]memoEntry)
	visiting := make(map[int]bool)
	var walk func(v Value) (affineForm, bool)
	walk = func(v Value) (affineForm, bool) {
		switch {
		case v.Kind == Immediate:
			return affineForm{konst: v.Imm}, true
		case v == iv:
			return affineForm{coef: 1}, true
		case s.invariant(v):
			return affineForm{terms: []affineTerm{{v, 1}}}, true
		}
		if m, ok := memo[v.ID]; ok {
			return m.form, m.ok
		}
		if visiting[v.ID] {
			return affineForm{}, false
		}
		inst := s.defs[v.ID]
		if inst == nil {
			return affineForm{}, false
		}
		visiting[v.ID] = true
		var res memoEntry
		switch inst.Op {
		case OpMov:
			res.form, res.ok = walk(inst.A)
		case OpAdd, OpSub:
			a, okA := walk(inst.A)
			b, okB := walk(inst.B)
			if okA && okB {
				if inst.Op == OpSub {
					b = b.scale(^uint64(0))
				}
				res = memoEntry{a.add(b), true}
			}
		case OpMul:
			a, okA := walk(inst.A)
			b, okB := walk(inst.B)
			switch {
			case !okA || !okB:
			case b.constant():
				res = memoEntry{a.scale(b.konst), true}
			case a.constant():
				res = memoEntry{b.scale(a.konst), true}
			}
		case OpShl:
			if inst.B.Kind == Immediate {
				if a, ok := walk(inst.A); ok {
					res = memoEntry{a.scale(1 << (inst.B.Imm & 63)), true}
				}
			}
		}
		delete(visiting, v.ID)
		memo[v.ID] = res
		return res.form, res.ok
	}
	return walk(v)
}

// step recognizes next = phi + Δ (or Δ + phi, or phi − Δ) and returns Δ.
func (s *loopShape) step(phi, next Value, iv Value) (affineForm, bool) {
	inst := s.defs[next.ID]
	if next.Kind != VReg || inst == nil {
		return affineForm{}, false
	}
	var delta Value
	negate := false
	switch {
	case inst.Op == OpAdd && inst.A == phi && inst.B != phi:
		delta = inst.B
	case inst.Op == OpAdd && inst.B == phi && inst.A != phi:
		delta = inst.A
	case inst.Op == OpSub && inst.A == phi && inst.B != phi:
		delta, negate = inst.B, true
	default:
		return affineForm{}, false
	}
	f, ok := s.affine(delta, iv)
	if !ok {
		return affineForm{}, false
	}
	if negate {
		f = f.scale(^uint64(0))
	}
	return f, true
}

func simplifyInductionVariables(fn *Function, pure map[string]bool, rep *Report) bool {
	changed := false
	for {
		c := analyzeCFG(fn)
		done := true
		for l := range c.loops {
			if rewriteCountedLoop(fn, c, l, pure, rep) {
				changed, done = true, false
				break
			}
		}
		if done {
			return changed
		}
	}
}

func (s *loopShape) build(fn *Function, c *cfgInfo, l int) bool {
	s.cfg, s.loop, s.header = c, l, c.loops[l].header
	s.pre, s.latch, s.exit = -1, -1, -1
	if len(c.loops[l].latches) != 1 {
		return false
	}
	s.latch = c.loops[l].latches[0]
	for _, p := range c.pred[s.header] {
		if !s.inLoop(p) {
			if s.pre >= 0 || len(c.succ[p]) != 1 {
				return false
			}
			s.pre = p
		}
	}
	if s.pre < 0 {
		return false
	}
	// The header must be the only exiting block.
	for b := range fn.Blocks {
		if !c.reachable(b) || !s.inLoop(b) {
			continue
		}
		for _, succ := range c.succ[b] {
			if s.inLoop(succ) {
				continue
			}
			if b != s.header || s.exit >= 0 {
				return false
			}
			s.exit = succ
		}
	}
	if s.exit < 0 || fn.Blocks[s.header].Term.Kind != TermIf {
		return false
	}
	s.defs = make(map[int]*Inst)
	for b := range fn.Blocks {
		if !c.reachable(b) || !s.inLoop(b) {
			continue
		}
		for ii := range fn.Blocks[b].Insts {
			inst := &fn.Blocks[b].Insts[ii]
			if inst.Dst.Kind == VReg {
				s.defs[inst.Dst.ID] = inst
			}
		}
	}
	return true
}

// tripCount describes how to compute N from the IV's start value.
type tripCount struct {
	iv    Value
	step  uint64 // 1 or −1
	cond  Cond   // stay condition with iv on the left
	bound Value
}

func (s *loopShape) trip(fn *Function) (tripCount, bool) {
	h := &fn.Blocks[s.header]
	t := h.Term
	a, b, cond := t.A, t.B, t.Cmp
	if cond == CondNZ {
		cond, b = CondNe, immediate(0)
	}
	exitOnTrue := s.cfg.index[t.Then] == s.exit
	if exitOnTrue {
		inv, ok := cond.Inverse()
		if !ok {
			return tripCount{}, false
		}
		cond = inv
	}
	isPhi := func(v Value) bool {
		if v.Kind != VReg {
			return false
		}
		for ii := range phiCount(h) {
			if h.Insts[ii].Dst == v {
				return true
			}
		}
		return false
	}
	switch {
	case isPhi(a) && s.invariant(b):
	case isPhi(b) && s.invariant(a):
		a, b, cond = b, a, cond.Swapped()
	default:
		return tripCount{}, false
	}
	for ii := range phiCount(h) {
		phi := &h.Insts[ii]
		if phi.Dst != a {
			continue
		}
		next, _ := phiArgFor(phi, fn.Blocks[s.latch].Label)
		f, ok := s.step(a, next, a)
		if !ok || !f.constant() || f.konst != 1 && f.konst != ^uint64(0) {
			return tripCount{}, false
		}
		switch {
		case f.konst == ^uint64(0) && (cond == CondGt || cond == CondNe):
		case f.konst == 1 && (cond == CondLt || cond == CondNe):
		default:
			return tripCount{}, false
		}
		return tripCount{iv: a, step: f.konst, cond: cond, bound: b}, true
	}
	return tripCount{}, false
}

// emitter appends straight-line code to the preheader.
type emitter struct {
	insts []Inst
	next  *int
}

func (e *emitter) op(op Opcode, a, b Value) Value {
	dst := regValue(*e.next)
	*e.next++
	e.insts = append(e.insts, Inst{Op: op, Dst: dst, A: a, B: b})
	return dst
}

func (e *emitter) sel(cmp Cond, a, b, t, f Value) Value {
	dst := regValue(*e.next)
	*e.next++
	e.insts = append(e.insts, Inst{Op: OpSelect, Cmp: cmp, Dst: dst, A: a, B: b, C: t, D: f})
	return dst
}

func (e *emitter) materialize(f affineForm, iv Value) Value {
	v := e.op(OpMul, iv, immediate(f.coef))
	v = e.op(OpAdd, v, immediate(f.konst))
	for _, t := range f.terms {
		v = e.op(OpAdd, v, e.op(OpMul, t.v, immediate(t.k)))
	}
	return v
}

func rewriteCountedLoop(fn *Function, c *cfgInfo, l int, pure map[string]bool, rep *Report) bool {
	s := &loopShape{}
	if !s.build(fn, c, l) {
		return false
	}
	tc, ok := s.trip(fn)
	if !ok {
		return false
	}
	h := &fn.Blocks[s.header]
	preLabel, latchLabel := fn.Blocks[s.pre].Label, fn.Blocks[s.latch].Label
	type exitValue struct {
		phi   Value
		start Value
		delta affineForm
	}
	var values []exitValue
	var ivStart Value
	for ii := range phiCount(h) {
		phi := &h.Insts[ii]
		start, _ := phiArgFor(phi, preLabel)
		next, _ := phiArgFor(phi, latchLabel)
		if phi.Dst == tc.iv {
			ivStart = start
			values = append(values, exitValue{phi: phi.Dst, start: start, delta: affineForm{konst: tc.step}})
			continue
		}
		if d, ok := s.step(phi.Dst, next, tc.iv); ok {
			values = append(values, exitValue{phi: phi.Dst, start: start, delta: d})
		}
	}
	// Only values used after the loop are worth replacing.
	usedAfter := s.usesAfterLoop(fn)
	any := false
	for _, v := range values {
		if usedAfter[v.phi.ID] {
			any = true
		}
	}
	if !any {
		return s.deleteIfDead(fn, pure, rep)
	}

	next := maxVReg(fn) + 1
	e := &emitter{next: &next}
	var n Value
	switch {
	case tc.cond == CondNe && tc.step == 1:
		n = e.op(OpSub, tc.bound, ivStart)
	case tc.cond == CondNe:
		n = e.op(OpSub, ivStart, tc.bound)
	case tc.step == 1: // stay while iv < bound
		n = e.sel(CondLt, ivStart, tc.bound, e.op(OpSub, tc.bound, ivStart), immediate(0))
	default: // stay while iv > bound
		n = e.sel(CondGt, ivStart, tc.bound, e.op(OpSub, ivStart, tc.bound), immediate(0))
	}
	// T = N(N−1)/2: halve the even factor with a logical shift.
	odd := e.op(OpAnd, n, immediate(1))
	nm1 := e.op(OpSub, n, immediate(1))
	even := e.sel(CondNZ, odd, Value{}, nm1, n)
	other := e.sel(CondNZ, odd, Value{}, n, nm1)
	half := e.op(OpAnd, e.op(OpSar, even, immediate(1)), immediate(1<<63-1))
	tri := e.op(OpMul, half, other)

	subst := substitution{}
	for _, v := range values {
		if !usedAfter[v.phi.ID] {
			continue
		}
		perIter := e.materialize(v.delta, ivStart)
		total := e.op(OpMul, n, perIter)
		curve := e.op(OpMul, tri, immediate(v.delta.coef*tc.step))
		subst[v.phi.ID] = e.op(OpAdd, v.start, e.op(OpAdd, total, curve))
	}
	pre := &fn.Blocks[s.pre]
	pre.Insts = append(pre.Insts, e.insts...)
	s.replaceAfterLoop(fn, subst)
	rep.Strategies = append(rep.Strategies, "indvars")
	s.cfg = analyzeCFG(fn)
	s.deleteIfDead(fn, pure, rep)
	return true
}

// usesAfterLoop marks registers read outside the loop: by blocks outside it,
// or by phis outside it on edges leaving the loop.
func (s *loopShape) usesAfterLoop(fn *Function) map[int]bool {
	used := make(map[int]bool)
	s.forEachUseAfterLoop(fn, func(v *Value) {
		if v.Kind == VReg {
			used[v.ID] = true
		}
	})
	return used
}

func (s *loopShape) forEachUseAfterLoop(fn *Function, visit func(*Value)) {
	for b := range fn.Blocks {
		if !s.cfg.reachable(b) || s.inLoop(b) {
			continue
		}
		blk := &fn.Blocks[b]
		for ii := range blk.Insts {
			inst := &blk.Insts[ii]
			if inst.Op == OpPhi {
				for k := range inst.Phi {
					visit(&inst.Phi[k].Value)
				}
				continue
			}
			forEachUse(inst, visit)
		}
		forEachTermUse(&blk.Term, visit)
	}
}

func (s *loopShape) replaceAfterLoop(fn *Function, subst substitution) {
	s.forEachUseAfterLoop(fn, func(v *Value) { *v = subst.resolve(*v) })
}

// deleteIfDead removes a loop that has no effects and whose values nothing
// after it reads, sending the preheader straight to the exit.
func (s *loopShape) deleteIfDead(fn *Function, pure map[string]bool, rep *Report) bool {
	for id := range s.usesAfterLoop(fn) {
		if _, inside := s.defs[id]; inside {
			return false
		}
	}
	// Every instruction of the loop, including those without a result
	// (stores), must be free of effects.
	for b := range fn.Blocks {
		if !s.cfg.reachable(b) || !s.inLoop(b) {
			continue
		}
		for i := range fn.Blocks[b].Insts {
			if inst := &fn.Blocks[b].Insts[i]; hasSideEffect(inst, pure) || inst.Op == OpAlloc {
				return false
			}
		}
	}
	for b := range fn.Blocks {
		if s.cfg.reachable(b) && s.inLoop(b) && fn.Blocks[b].Term.Kind != TermIf && fn.Blocks[b].Term.Kind != TermBranch {
			return false
		}
	}
	pre, header, exit := &fn.Blocks[s.pre], &fn.Blocks[s.header], &fn.Blocks[s.exit]
	renamePhiPred(exit, header.Label, pre.Label)
	pre.Term = Term{Kind: TermBranch, Then: exit.Label}
	rep.DeadCodeRemoved += removeUnreachableBlocks(fn)
	rep.Strategies = append(rep.Strategies, "loop-deletion")
	return true
}
