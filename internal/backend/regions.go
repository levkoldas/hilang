package backend

import "fmt"

// expandRegions lowers the MIR region operations to arena operations:
// OpRegionEnter becomes OpHeapMark, OpRegionExit OpHeapReset, and OpFreeTop
// arr the branch-free
//
//	n = load arr, #-1; w = shl n, #3; end = add arr, w; m = heapmark
//	blk = sub arr, #8; t = select.eq end, m, blk, m; heapreset t
//
// which resets the arena below arr when arr ends at the arena pointer and
// to the arena pointer itself, a no-op, otherwise.
func expandRegions(fn *Function) {
	next := maxVReg(fn) + 1
	fresh := func() Value {
		next++
		return regValue(next - 1)
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		expand := false
		for ii := range b.Insts {
			switch b.Insts[ii].Op {
			case OpRegionEnter:
				b.Insts[ii].Op = OpHeapMark
			case OpRegionExit:
				b.Insts[ii].Op = OpHeapReset
			case OpFreeTop:
				expand = true
			}
		}
		if !expand {
			continue
		}
		b.Insts = expandFreeTops(b.Insts, fresh)
	}
}

// expandFreeTops returns insts with each OpFreeTop replaced by its
// expansion (expandRegions), defining the registers fresh returns. The
// value graph builds OpFreeTop as this expansion (vgBuilder.evaluate), so
// the regions stage changes nothing there.
func expandFreeTops(insts []Inst, fresh func() Value) []Inst {
	out := make([]Inst, 0, len(insts)+6)
	for _, inst := range insts {
		if inst.Op != OpFreeTop {
			out = append(out, inst)
			continue
		}
		arr := inst.A
		n, w, end, m, blk, t := fresh(), fresh(), fresh(), fresh(), fresh(), fresh()
		out = append(out,
			Inst{Op: OpLoad, Dst: n, A: arr, B: immediate(^uint64(0))},
			Inst{Op: OpShl, Dst: w, A: n, B: immediate(3)},
			Inst{Op: OpAdd, Dst: end, A: arr, B: w},
			Inst{Op: OpHeapMark, Dst: m},
			Inst{Op: OpSub, Dst: blk, A: arr, B: immediate(8)},
			Inst{Op: OpSelect, Cmp: CondEq, Dst: t, A: end, B: m, C: blk, D: m},
			Inst{Op: OpHeapReset, A: t},
		)
	}
	return out
}

// instPos is an instruction position: block and index, len(Insts) being
// the terminator.
type instPos struct{ b, i int }

// regionExitToken is the token of the region inst ends: an OpRegionExit's
// operand, or the mark an evacuation (isRegionEvacuation) is passed.
func regionExitToken(inst *Inst) (Value, bool) {
	switch {
	case inst.Op == OpRegionExit:
		return inst.A, true
	case isRegionEvacuation(inst):
		return inst.Args[1], true
	}
	return Value{}, false
}

// verifyRegions checks the MIR region discipline and returns the number
// of regions checked:
//
//  1. every region exit (an OpRegionExit, or an evacuation call, whose
//     second argument is the token) releases the token of an
//     OpRegionEnter, and region tokens are used by nothing else;
//  2. no value whose origins include an allocation made inside a region
//     (dominated by its enter, not dominated by its exit) is used after the
//     exit — an evacuation's result is a copy outside the region (its
//     origin is unknown, originsOf);
//  3. no value whose origins include an array released by OpFreeTop is
//     used after the release;
//  4. no store puts a value allocated inside a region into an object that
//     may have been allocated outside it.
//
// "After" is every instruction reachable from the release. Reaching the
// region's enter again (or, for OpFreeTop, an allocation of a released
// object) starts a new object, so the search stops there: every value
// allocated in the region is defined after its enter. originUnknown never
// counts as inside. Cost: O(R·(B+I)) plus originsOf.
func verifyRegions(fn *Function, sums map[string]*modRef) (int, error) {
	enters := map[int]instPos{}
	allocAt := map[int]instPos{} // origin → allocation position
	var exits, frees []instPos
	var o *origins
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			inst := &fn.Blocks[bi].Insts[ii]
			switch {
			case inst.Op == OpRegionEnter:
				enters[inst.Dst.ID] = instPos{bi, ii}
			case inst.Op == OpRegionExit, isRegionEvacuation(inst):
				exits = append(exits, instPos{bi, ii})
			case inst.Op == OpFreeTop:
				frees = append(frees, instPos{bi, ii})
			}
		}
	}
	if len(enters) == 0 && len(frees) == 0 {
		return 0, nil
	}
	c := dominatorCFG(fn)
	fail := func(p instPos, format string, args ...any) error {
		return fmt.Errorf("backend: regions: %s/%s: %s", fn.Name, fn.Blocks[p.b].Label, fmt.Sprintf(format, args...))
	}
	// Rule 1.
	var bad error
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if token, ok := regionExitToken(inst); ok {
				if _, ok := enters[token.ID]; token.Kind != VReg || !ok {
					return 0, fail(instPos{bi, ii}, "region exit of %v, which no region enter defines", token)
				}
				if inst.Op == OpRegionExit {
					continue
				}
			}
			forEachUse(inst, func(v *Value) {
				if _, ok := enters[v.ID]; v.Kind == VReg && ok && bad == nil && !(isRegionEvacuation(inst) && v == &inst.Args[1]) {
					bad = fail(instPos{bi, ii}, "region token v%d used by %s", v.ID, inst.Op)
				}
			})
		}
		forEachTermUse(&b.Term, func(v *Value) {
			if _, ok := enters[v.ID]; v.Kind == VReg && ok && bad == nil {
				bad = fail(instPos{bi, len(b.Insts)}, "region token v%d used by a terminator", v.ID)
			}
		})
	}
	if bad != nil {
		return 0, bad
	}
	o = originsOf(fn, sums)
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if inst := &fn.Blocks[bi].Insts[ii]; inst.Op == OpAlloc && inst.Dst.Kind == VReg {
				allocAt[o.allocs[inst.Dst.ID]] = instPos{bi, ii}
			}
		}
	}
	dominatesAt := func(p, q instPos) bool {
		if p.b == q.b {
			return p.i < q.i
		}
		return c.dominates(p.b, q.b)
	}
	// after reports the first use reachable from start (exclusive) of a
	// register whose origins intersect set, stopping at the cut positions.
	after := func(start instPos, set bitset, cut map[int]int) (instPos, int, bool) {
		hit := func(v Value) bool {
			if v.Kind != VReg {
				return false
			}
			found := false
			o.of(v).forEach(func(k int) { found = found || k != originUnknown && set.has(k) })
			return found
		}
		var at instPos
		reg := -1
		scan := func(bi, from int) bool {
			b := &fn.Blocks[bi]
			limit, stop := len(b.Insts), false
			if k, ok := cut[bi]; ok && k >= from {
				limit, stop = k, true
			}
			for ii := from; ii < limit && reg < 0; ii++ {
				if b.Insts[ii].Op == OpPhi {
					continue
				}
				forEachUse(&b.Insts[ii], func(v *Value) {
					if reg < 0 && hit(*v) {
						at, reg = instPos{bi, ii}, v.ID
					}
				})
			}
			if reg < 0 && !stop {
				forEachTermUse(&b.Term, func(v *Value) {
					if reg < 0 && hit(*v) {
						at, reg = instPos{bi, len(b.Insts)}, v.ID
					}
				})
			}
			return !stop
		}
		visited := make([]bool, len(fn.Blocks))
		var work []int
		edge := func(p, s int) {
			sb := &fn.Blocks[s]
			for ii := range sb.Insts {
				if sb.Insts[ii].Op != OpPhi || reg >= 0 {
					break
				}
				if v, ok := phiArgFor(&sb.Insts[ii], fn.Blocks[p].Label); ok && hit(v) {
					at, reg = instPos{s, ii}, v.ID
				}
			}
			if !visited[s] {
				visited[s] = true
				work = append(work, s)
			}
		}
		if scan(start.b, start.i+1) {
			for _, s := range c.succ[start.b] {
				edge(start.b, s)
			}
		}
		for len(work) > 0 && reg < 0 {
			bi := work[len(work)-1]
			work = work[:len(work)-1]
			if scan(bi, 0) {
				for _, s := range c.succ[bi] {
					edge(bi, s)
				}
			}
		}
		return at, reg, reg >= 0
	}
	regions := 0
	for _, x := range exits {
		if !c.reachable(x.b) {
			continue
		}
		tokenValue, _ := regionExitToken(&fn.Blocks[x.b].Insts[x.i])
		token := tokenValue.ID
		e := enters[token]
		inside := newBitset(o.count)
		for origin, a := range allocAt {
			if dominatesAt(e, a) && !dominatesAt(x, a) {
				inside.set(origin)
			}
		}
		regions++
		if at, v, ok := after(x, inside, map[int]int{e.b: e.i}); ok {
			return regions, fail(at, "v%d allocated in region v%d used after its exit", v, token)
		}
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if (inst.Op != OpStore && inst.Op != OpStoreByte) || inst.C.Kind != VReg {
					continue
				}
				stored, outside := false, false
				o.of(inst.C).forEach(func(k int) { stored = stored || k != originUnknown && inside.has(k) })
				o.of(inst.A).forEach(func(k int) { outside = outside || k == originUnknown || !inside.has(k) })
				if stored && outside {
					return regions, fail(instPos{bi, ii}, "region v%d escapes through a store", token)
				}
			}
		}
	}
	for _, f := range frees {
		if !c.reachable(f.b) {
			continue
		}
		freed := newBitset(o.count)
		cut := map[int]int{}
		o.of(fn.Blocks[f.b].Insts[f.i].A).forEach(func(k int) {
			if k == originUnknown {
				return
			}
			freed.set(k)
			if a, ok := allocAt[k]; ok {
				if old, seen := cut[a.b]; !seen || a.i < old {
					cut[a.b] = a.i
				}
			}
		})
		if at, v, ok := after(f, freed, cut); ok {
			return regions, fail(at, "v%d used after its last-use release", v)
		}
	}
	return regions, nil
}
