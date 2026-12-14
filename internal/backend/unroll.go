package backend

import (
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

const (
	unrollMaxTrip  = 8
	unrollMaxInsts = 96
)

func unrollLoops(fn *Function, rep *Report) bool {
	c := analyzeCFG(fn)
	for l := range c.loops {
		s := &loopShape{}
		if !s.build(fn, c, l) {
			continue
		}
		tc, ok := s.trip(fn)
		if !ok {
			continue
		}
		n, ok := s.constantTrip(fn, tc)
		if !ok || n > unrollMaxTrip {
			continue
		}
		size := 0
		for b := range fn.Blocks {
			if c.reachable(b) && s.inLoop(b) {
				size += len(fn.Blocks[b].Insts) + 1
			}
		}
		if size*int(n) > unrollMaxInsts {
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
