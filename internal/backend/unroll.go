package backend

import (
	"maps"
	"slices"
	"strconv"
)

// Full unrolling of counted loops with a small constant trip count
// ("unroll-by-grade"). The loop is peeled once per iteration: each peeled
// copy runs one iteration on the values of the previous one and falls into
// the next. Afterwards SCCP sees constant inputs at the original header,
// proves its exit test true on entry and deletes the loop, while the
// aegraph folds the straight-line copies. The instruction-cache budget
// bounds the trip count and the size of the unrolled code.

//
// A small innermost loop of pure arithmetic whose trip count is unknown
// ("unroll-twice") has its body copied once into the loop instead: the
// first copy's latch enters the copy of the header, which exits like the
// original or runs the second copy, whose latch closes the loop. Each
// copy then reads the other's values where the loop carried them through
// phis, so a recurrence rotating values between registers (fib's
// a, b ← b, f(a, b)) needs no copies on the back edge, and the counter
// and branch cost half as much per iteration. Loops that access memory
// are left to the vectorizer, which wants their original shape.

const (
	unrollMaxTrip  = 8
	unrollMaxInsts = 96
	// unrollTwiceInsts bounds the size of a loop unrolled twice, so a
	// loop is unrolled at most to about twice this size in all.
	unrollTwiceInsts = 16
)

func unrollLoops(fn *Function, rep *Report) bool {
	c := analyzeCFG(fn)
	for l := range c.loops {
		s := &loopShape{}
		if !s.build(fn, c, l) {
			continue
		}
		size := 0
		for b := range fn.Blocks {
			if c.reachable(b) && s.inLoop(b) {
				size += len(fn.Blocks[b].Insts) + 1
			}
		}
		tc, ok := s.trip(fn)
		var n uint64
		if ok {
			n, ok = s.constantTrip(fn, tc)
		}
		if !ok || n > unrollMaxTrip || size*int(n) > unrollMaxInsts {
			if size <= unrollTwiceInsts && unrollTwiceCandidate(fn, s) {
				toLCSSA(fn, s)
				s.build(fn, analyzeCFG(fn), l)
				unrollTwice(fn, s)
				rep.LoopsUnrolled++
				rep.Strategies = append(rep.Strategies, "unroll-twice")
				return true
			}
			continue
		}
		toLCSSA(fn, s)
		for k := range n {
			s.build(fn, analyzeCFG(fn), l)
			peelIteration(fn, s, k)
		}
		rep.LoopsUnrolled++
		rep.Strategies = append(rep.Strategies, "unroll-by-grade")
		return true
	}
	return false
}

// constantTrip evaluates the trip count when the start and bound are known.
func (s *loopShape) constantTrip(fn *Function, tc tripCount) (uint64, bool) {
	h := &fn.Blocks[s.header]
	var start Value
	for ii := range phiCount(h) {
		if h.Insts[ii].Dst == tc.iv {
			start, _ = phiArgFor(&h.Insts[ii], fn.Blocks[s.pre].Label)
		}
	}
	if start.Kind != Immediate || tc.bound.Kind != Immediate {
		return 0, false
	}
	i0, b := start.Imm, tc.bound.Imm
	switch {
	case tc.cond == CondNe && tc.step == 1:
		return b - i0, true
	case tc.cond == CondNe:
		return i0 - b, true
	case tc.step == 1 && int64(i0) < int64(b):
		return b - i0, true
	case tc.step != 1 && int64(i0) > int64(b):
		return i0 - b, true
	}
	return 0, true
}

// toLCSSA routes every loop value used after the loop through a phi in the
// exit block, so that peeled copies can contribute their own values. Phi
// arguments on edges leaving the loop already have this form.
func toLCSSA(fn *Function, s *loopShape) {
	inLoop := map[string]bool{}
	for b := range fn.Blocks {
		if s.cfg.reachable(b) && s.inLoop(b) {
			inLoop[fn.Blocks[b].Label] = true
		}
	}
	visit := func(f func(*Value)) {
		for b := range fn.Blocks {
			if !s.cfg.reachable(b) || s.inLoop(b) {
				continue
			}
			blk := &fn.Blocks[b]
			for ii := range blk.Insts {
				inst := &blk.Insts[ii]
				if inst.Op != OpPhi {
					forEachUse(inst, f)
					continue
				}
				for k := range inst.Phi {
					if !inLoop[inst.Phi[k].Pred] {
						f(&inst.Phi[k].Value)
					}
				}
			}
			forEachTermUse(&blk.Term, f)
		}
	}
	headerLabel := fn.Blocks[s.header].Label
	next := maxVReg(fn) + 1
	subst := substitution{}
	var phis []Inst
	visit(func(v *Value) {
		if v.Kind != VReg {
			return
		}
		if _, inside := s.defs[v.ID]; !inside {
			return
		}
		if _, done := subst[v.ID]; !done {
			p := regValue(next)
			next++
			subst[v.ID] = p
			phis = append(phis, Inst{Op: OpPhi, Dst: p, Phi: []PhiArg{{Pred: headerLabel, Value: *v}}})
		}
	})
	if len(phis) == 0 {
		return
	}
	visit(func(v *Value) { *v = subst.resolve(*v) })
	fn.witnessSubst(subst)
	exit := &fn.Blocks[s.exit]
	exit.Insts = append(phis, exit.Insts...)
}

// peelIteration copies the loop body in front of the loop as one iteration.
func peelIteration(fn *Function, s *loopShape, k uint64) {
	used := labelSet(fn)
	preLabel := fn.Blocks[s.pre].Label
	headerLabel := fn.Blocks[s.header].Label
	latchLabel := fn.Blocks[s.latch].Label
	next := maxVReg(fn) + 1
	values := substitution{}
	labels := map[string]string{}
	var body []int
	for b := range fn.Blocks {
		if s.cfg.reachable(b) && s.inLoop(b) {
			body = append(body, b)
			labels[fn.Blocks[b].Label] = uniqueLabel(fn, used, fn.Blocks[b].Label+".peel"+strconv.FormatUint(k, 10))
			for _, inst := range fn.Blocks[b].Insts {
				if inst.Dst.Kind == VReg {
					values[inst.Dst.ID] = regValue(next)
					next++
				}
			}
		}
	}
	header := &fn.Blocks[s.header]
	// The peeled header's phis take their preheader inputs.
	for ii := range phiCount(header) {
		v, _ := phiArgFor(&header.Insts[ii], preLabel)
		values[header.Insts[ii].Dst.ID] = v
	}
	if fn.witness != nil {
		// The witness: each peeled block copies its original, holding the
		// original's registers in this iteration's.
		copied := maps.Clone(values)
		for _, b := range body {
			fn.witnessCopy(labels[fn.Blocks[b].Label], fn.Blocks[b].Label, copied)
		}
	}
	mapLabel := func(l string) string {
		if m, ok := labels[l]; ok && l != headerLabel {
			return m
		}
		return l
	}
	var clones []Block
	for _, b := range body {
		orig := &fn.Blocks[b]
		nb := Block{Label: labels[orig.Label], Cold: orig.Cold}
		for _, inst := range orig.Insts {
			if b == s.header && inst.Op == OpPhi {
				continue
			}
			if inst.Phi != nil {
				phi := make([]PhiArg, len(inst.Phi))
				for i, arg := range inst.Phi {
					phi[i] = PhiArg{Pred: labels[arg.Pred], Value: values.resolve(arg.Value)}
				}
				inst.Phi = phi
			}
			inst.Dst = values.resolve(inst.Dst)
			inst.Args = slices.Clone(inst.Args)
			forEachUse(&inst, func(v *Value) { *v = values.resolve(*v) })
			nb.Insts = append(nb.Insts, inst)
		}
		t := orig.Term
		forEachTermUse(&t, func(v *Value) { *v = values.resolve(*v) })
		if t.Then != "" {
			t.Then = mapLabel(t.Then)
		}
		if t.Kind == TermIf {
			t.Else = mapLabel(t.Else)
		}
		// Internal edges into the header become edges into the original loop.
		nb.Term = t
		clones = append(clones, nb)
	}
	// The original header now starts the next iteration: its preheader
	// inputs come from the peeled latch.
	peeledLatch := labels[latchLabel]
	for ii := range phiCount(header) {
		phi := &header.Insts[ii]
		latchValue, _ := phiArgFor(phi, latchLabel)
		for k := range phi.Phi {
			if phi.Phi[k].Pred == preLabel {
				phi.Phi[k] = PhiArg{Pred: peeledLatch, Value: values.resolve(latchValue)}
			}
		}
	}
	// The peeled header may leave through the exit, like the original one.
	exit := &fn.Blocks[s.exit]
	for ii := range phiCount(exit) {
		phi := &exit.Insts[ii]
		v, _ := phiArgFor(phi, headerLabel)
		phi.Phi = append(phi.Phi, PhiArg{Pred: labels[headerLabel], Value: values.resolve(v)})
	}
	retarget(&fn.Blocks[s.pre].Term, headerLabel, labels[headerLabel])
	fn.Blocks = append(fn.Blocks, clones...)
}

// unrollTwiceCandidate reports whether the loop of s is innermost, does
// only pure arithmetic (no memory access, call or trap) and leaves to an
// exit block it alone enters, whose phis then take the second copy too.
func unrollTwiceCandidate(fn *Function, s *loopShape) bool {
	for i := range s.cfg.loops {
		if s.cfg.loops[i].parent == s.loop {
			return false
		}
	}
	if len(s.cfg.pred[s.exit]) != 1 {
		return false
	}
	for b := range fn.Blocks {
		if !s.cfg.reachable(b) || !s.inLoop(b) {
			continue
		}
		for _, inst := range fn.Blocks[b].Insts {
			if inst.Op != OpPhi && !isPureOp(inst.Op) {
				return false
			}
		}
	}
	return true
}

// unrollTwice copies the body of the loop of s into the loop (see above).
func unrollTwice(fn *Function, s *loopShape) {
	used := labelSet(fn)
	headerLabel := fn.Blocks[s.header].Label
	latchLabel := fn.Blocks[s.latch].Label
	next := maxVReg(fn) + 1
	// values renames the second copy's registers: a definition of the
	// loop to a fresh register, a header phi to the value the first
	// copy's latch passes it. A single lookup: a phi's value is the first
	// copy's own register.
	values := map[int]Value{}
	labels := map[string]string{}
	var body []int
	for b := range fn.Blocks {
		if s.cfg.reachable(b) && s.inLoop(b) {
			body = append(body, b)
			labels[fn.Blocks[b].Label] = uniqueLabel(fn, used, fn.Blocks[b].Label+".twice")
			for _, inst := range fn.Blocks[b].Insts {
				if inst.Dst.Kind == VReg {
					values[inst.Dst.ID] = regValue(next)
					next++
				}
			}
		}
	}
	header := &fn.Blocks[s.header]
	for ii := range phiCount(header) {
		values[header.Insts[ii].Dst.ID], _ = phiArgFor(&header.Insts[ii], latchLabel)
	}
	rename := func(v Value) Value {
		if r, ok := values[v.ID]; ok && v.Kind == VReg {
			return r
		}
		return v
	}
	if fn.witness != nil {
		// The witness: each block of the second copy copies its
		// original, holding the original's registers in its own.
		copied := maps.Clone(values)
		for _, b := range body {
			fn.witnessCopy(labels[fn.Blocks[b].Label], fn.Blocks[b].Label, copied)
		}
	}
	mapLabel := func(l string) string {
		if m, ok := labels[l]; ok && l != headerLabel {
			return m
		}
		return l
	}
	var clones []Block
	for _, b := range body {
		orig := &fn.Blocks[b]
		nb := Block{Label: labels[orig.Label], Cold: orig.Cold}
		for _, inst := range orig.Insts {
			if b == s.header && inst.Op == OpPhi {
				continue
			}
			if inst.Phi != nil {
				// The arguments are renamed with the other uses below:
				// once, as a phi's value is the first copy's register.
				phi := make([]PhiArg, len(inst.Phi))
				for i, arg := range inst.Phi {
					phi[i] = PhiArg{Pred: labels[arg.Pred], Value: arg.Value}
				}
				inst.Phi = phi
			}
			inst.Dst = rename(inst.Dst)
			inst.Args = slices.Clone(inst.Args)
			forEachUse(&inst, func(v *Value) { *v = rename(*v) })
			nb.Insts = append(nb.Insts, inst)
		}
		t := orig.Term
		forEachTermUse(&t, func(v *Value) { *v = rename(*v) })
		if t.Then != "" {
			t.Then = mapLabel(t.Then)
		}
		if t.Kind == TermIf {
			t.Else = mapLabel(t.Else)
		}
		// The second copy's back edge enters the original header.
		nb.Term = t
		clones = append(clones, nb)
	}
	// The first copy's latch continues in the second copy's header, and
	// the original header's phis take the second copy's latch values.
	retarget(&fn.Blocks[s.latch].Term, headerLabel, labels[headerLabel])
	for ii := range phiCount(header) {
		phi := &header.Insts[ii]
		for k := range phi.Phi {
			if phi.Phi[k].Pred == latchLabel {
				phi.Phi[k] = PhiArg{Pred: labels[latchLabel], Value: rename(phi.Phi[k].Value)}
			}
		}
	}
	// The second copy's header leaves through the exit too.
	exit := &fn.Blocks[s.exit]
	for ii := range phiCount(exit) {
		phi := &exit.Insts[ii]
		v, _ := phiArgFor(phi, headerLabel)
		phi.Phi = append(phi.Phi, PhiArg{Pred: labels[headerLabel], Value: rename(v)})
	}
	fn.Blocks = append(fn.Blocks, clones...)
}
