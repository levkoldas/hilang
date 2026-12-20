package backend

import (
	"slices"

	"hilang/internal/hash"
)

// Translation validation of loop vectorization (vector.go). The vectorizer
// turns `for k < n: body(k)` into an OpVector over the first e elements
// followed by the scalar loop from e. Its proof relates two reference
// programs by value graph (valueGraphProof):
//
//   - the vectorized function with every OpVector replaced by its
//     reference semantics (expandVectors): a scalar loop over the lanes
//     j = 0, 1, … while j <u e, applying the lane program to each;
//   - the original function with the loop strip-mined (stripMine): a copy
//     of the loop runs while k <u e also holds, then the loop itself
//     continues from the state the copy left. `while c: F` equals
//     `while c ∧ c′: F; while c: F` for every condition c′, so the
//     strip-mined function equals the original by construction.
//
// Vector instructions before already had are expanded on both sides.
// The value graphs then meet when the lane program computes the scalar
// body (the fingerprint rule's bit-level proofs), the copy's exit test
// reduces to j <u e (e ≤ n, e ≥ 0: the vectorizer's bound), the copy's
// counter leaves at e (the counted-exit rule) and a reduction's
// accumulator splits into its initial value combined with a fold from
// the identity (the fold rule; internal/vg).

// signBit flips the sign of a word: x <u y is (x ⊕ 2⁶³) <s (y ⊕ 2⁶³).
const signBit = uint64(1) << 63

// vectorProof proves a vectorize change from before to after.
func vectorProof(before, after *Function) (ruleClaim, bool) {
	split, ok := stripMine(before, after)
	if !ok {
		return ruleClaim{}, false
	}
	// Vector instructions both sides had already mean the same loops.
	if split, ok = expandVectors(split); !ok {
		return ruleClaim{}, false
	}
	ref, ok := expandVectors(after)
	if !ok {
		return ruleClaim{}, false
	}
	return valueGraphProof(split, ref, nil)
}

// vectorProofOf is vectorProof memoized like proveChange (memoProof),
// under the two texts' hashes tagged as a vectorize proof.
func vectorProofOf(before, after *Function, beforeHash, afterHash hash.Hash) []ruleClaim {
	key := [2]hash.Hash{hash.Bytes(append([]byte("vectorize\x00"), beforeHash[:]...)), afterHash}
	return memoProof(key, func() changeProof {
		if c, ok := vectorProof(before, after); ok {
			return changeProof{claims: []ruleClaim{c}}
		}
		return changeProof{}
	}).claims
}

// expandVectors returns fn with every OpVector replaced by its reference
// semantics, the scalar loop the interpreter runs: lane j = 0, 1, … while
// j <u D reads x = B[sx·j] (and y = C[sy·j] when the program reads y,
// else y = C; sx, sy are the sources' strides, 1 unless the reduction
// says otherwise), computes the lane program over x, y and c = C, and stores the
// lane to A[j] (fill: C; copy: x), or for a reduction folds it into an
// accumulator starting at the operation's identity, which is the result,
// or for an ordered fold into an accumulator starting at A. The block
// holding the vector instruction is split at it. ok is false for a
// program the interpreter does not run.
func expandVectors(fn *Function) (*Function, bool) {
	out := cloneFunction(fn)
	used := labelSet(out)
	next := maxVReg(out) + 1
	fresh := func() Value {
		next++
		return regValue(next - 1)
	}
	for bi := 0; bi < len(out.Blocks); bi++ {
		block := &out.Blocks[bi]
		at := slices.IndexFunc(block.Insts, func(in Inst) bool { return in.Op == OpVector })
		if at < 0 {
			continue
		}
		vec := block.Insts[at]
		kind, steps, strides, err := decodeStridedProgram(vec.Target)
		if err != nil {
			return nil, false
		}
		red, fd := reduction(kind), fold(kind)
		head := uniqueLabel(out, used, block.Label+"/vector")
		used[head] = true
		lane := uniqueLabel(out, used, block.Label+"/lane")
		used[lane] = true
		rest := uniqueLabel(out, used, block.Label+"/rest")
		used[rest] = true
		j, j1, xj, xe := fresh(), fresh(), fresh(), fresh()
		var body []Inst
		// Lane j of a source with stride s reads its element s·j.
		load := func(base Value, stride uint64) Value {
			index := j
			if stride != 1 {
				index = fresh()
				body = append(body, Inst{Op: OpMul, Dst: index, A: j, B: immediate(stride)})
			}
			v := fresh()
			body = append(body, Inst{Op: OpLoad, Dst: v, A: base, B: index})
			return v
		}
		var value Value
		switch {
		case kind == "fill":
			value = vec.C
		case len(steps) == 0:
			value = load(vec.B, strides[0])
		default:
			vals := map[string]Value{"x": load(vec.B, strides[0]), "y": vec.C, "c": vec.C}
			for i, arg := range vec.Args {
				vals[vectorArgName(i)] = arg
			}
			for _, s := range steps {
				if s.a == "y" || s.b == "y" {
					vals["y"] = load(vec.C, strides[1])
					break
				}
			}
			for _, s := range steps {
				op, ok := laneOpcodes[s.op.name]
				a, okA := vals[s.a]
				if !ok || !okA {
					return nil, false
				}
				in := Inst{Op: op, Dst: fresh(), A: a}
				switch op {
				case OpShl, OpSar:
					in.B = immediate(s.op.shift)
				case OpFSqrt:
				default:
					if in.B, ok = vals[s.b]; !ok {
						return nil, false
					}
				}
				body = append(body, in)
				vals["t0"] = in.Dst
				value = in.Dst
			}
		}
		phis := []Inst{{Op: OpPhi, Dst: j, Phi: []PhiArg{{Pred: block.Label, Value: immediate(0)}, {Pred: lane, Value: j1}}}}
		var restInsts []Inst
		if red != "" || fd != "" {
			init, op := immediate(reduceIdentity(red)), reductionOpcode(red)
			if fd != "" {
				init, op = vec.A, foldOpcode(fd)
			}
			acc, acc1 := fresh(), fresh()
			phis = append(phis, Inst{Op: OpPhi, Dst: acc, Phi: []PhiArg{{Pred: block.Label, Value: init}, {Pred: lane, Value: acc1}}})
			body = append(body, Inst{Op: op, Dst: acc1, A: acc, B: value})
			if vec.Dst.Kind == VReg {
				restInsts = append(restInsts, Inst{Op: OpMov, Dst: vec.Dst, A: acc})
			}
		} else {
			body = append(body, Inst{Op: OpStore, A: vec.A, B: j, C: value})
		}
		body = append(body, Inst{Op: OpAdd, Dst: j1, A: j, B: immediate(1)})
		restInsts = append(restInsts, block.Insts[at+1:]...)
		for _, s := range successorLabels(&block.Term) {
			for si := range out.Blocks {
				if out.Blocks[si].Label == s {
					renamePhiPred(&out.Blocks[si], block.Label, rest)
				}
			}
		}
		loop := []Block{
			{Label: head, Insts: append(phis, Inst{Op: OpXor, Dst: xj, A: j, B: immediate(signBit)}),
				Term: Term{Kind: TermIf, Cmp: CondLt, A: xj, B: xe, Then: lane, Else: rest}},
			{Label: lane, Insts: body, Term: Term{Kind: TermBranch, Then: head}},
			{Label: rest, Insts: restInsts, Term: block.Term},
		}
		block.Insts = append(block.Insts[:at:at], Inst{Op: OpXor, Dst: xe, A: vec.D, B: immediate(signBit)})
		block.Term = Term{Kind: TermBranch, Then: head}
		out.Blocks = slices.Insert(out.Blocks, bi+1, loop...)
	}
	return out, true
}

// sameInst reports whether two instructions are identical.
func sameInst(a, b Inst) bool {
	return a.Op == b.Op && a.Cmp == b.Cmp && a.Dst == b.Dst && a.A == b.A && a.B == b.B && a.C == b.C && a.D == b.D &&
		a.Target == b.Target && slices.Equal(a.Args, b.Args) && slices.Equal(a.Phi, b.Phi)
}

// stripMine returns before with each loop the vectorizer turned into
// after strip-mined at its vector count: after's preheader P appends
// speculatable instructions and an OpVector over e = D to before's P,
// and the loop's header phi from P takes e. The strip-mined function
// computes the appended instructions the OpVector does not feed in P,
// then runs a copy of the loop whose header also leaves, to the
// original header with the copy's state, when the counter k ≥u e; the
// copy's exits to outside the loop enter the original header too, which
// repeats the test with the same state. The loop must leave only from
// its header, whose instructions after the phis are speculatable.
func stripMine(before, after *Function) (*Function, bool) {
	out := cloneFunction(before)
	split := false
	for ai := range after.Blocks {
		ab := &after.Blocks[ai]
		at := slices.IndexFunc(ab.Insts, func(in Inst) bool { return in.Op == OpVector })
		if at < 0 {
			continue
		}
		vec := ab.Insts[at]
		pi, ok := blockIndex(out)[ab.Label]
		if !ok {
			return nil, false
		}
		pb := &out.Blocks[pi]
		if slices.ContainsFunc(pb.Insts, func(in Inst) bool { return sameInst(in, vec) }) {
			continue
		}
		n := len(pb.Insts)
		if n > at || !slices.EqualFunc(pb.Insts, ab.Insts[:n], sameInst) || pb.Term != ab.Term || ab.Term.Kind != TermBranch {
			return nil, false
		}
		// The appended instructions the vector instruction does not feed.
		fed := map[int]bool{}
		if vec.Dst.Kind == VReg {
			fed[vec.Dst.ID] = true
		}
		var copied []Inst
		for k := n; k < len(ab.Insts); k++ {
			in := ab.Insts[k]
			if k == at {
				continue
			}
			feeds := false
			forEachUse(&in, func(v *Value) { feeds = feeds || v.Kind == VReg && fed[v.ID] })
			switch {
			case feeds:
				if in.Dst.Kind == VReg {
					fed[in.Dst.ID] = true
				}
			case in.Op == OpPhi || in.Op == OpVector || !isSpeculatable(&in):
				return nil, false
			default:
				in.Args = slices.Clone(in.Args)
				copied = append(copied, in)
			}
		}
		c := analyzeCFG(out)
		hi, ok := c.index[ab.Term.Then]
		if !ok || c.loopOf[hi] < 0 || c.loops[c.loopOf[hi]].header != hi {
			return nil, false
		}
		loop := &c.loops[c.loopOf[hi]]
		// The counter: the header phi taking the vector count from P.
		ahi, ok := blockIndex(after)[ab.Term.Then]
		if !ok {
			return nil, false
		}
		counter := Value{}
		for _, in := range after.Blocks[ahi].Insts {
			if in.Op != OpPhi {
				break
			}
			if v, ok := phiArgFor(&in, ab.Label); ok && v == vec.D {
				counter = in.Dst
			}
		}
		if counter.Kind != VReg {
			return nil, false
		}
		if !stripMineLoop(out, c, loop, pi, counter, vec.D, copied, maxVReg(after)) {
			return nil, false
		}
		split = true
	}
	return out, split
}

// stripMineLoop strip-mines loop (of c, over fn) entered from preheader pi
// at counter <u bound, computing copied in the preheader first. copied and
// bound are registers of the vectorized function, numbered up to top: the
// copy's registers are numbered above both functions'.
func stripMineLoop(fn *Function, c *cfgInfo, loop *loopInfo, pi int, counter, bound Value, copied []Inst, top int) bool {
	h := loop.header
	header := &fn.Blocks[h]
	phis := phiCount(header)
	if !slices.ContainsFunc(header.Insts[:phis], func(in Inst) bool { return in.Dst == counter }) {
		return false
	}
	for _, in := range header.Insts[phis:] {
		if !isSpeculatable(&in) {
			return false
		}
	}
	var blocks []int
	for b := range fn.Blocks {
		if !c.reachable(b) || !loop.body.has(b) {
			continue
		}
		blocks = append(blocks, b)
		if b == h {
			continue
		}
		for _, s := range c.succ[b] {
			if !loop.body.has(s) {
				return false
			}
		}
	}
	used := labelSet(fn)
	next := max(maxVReg(fn), top) + 1
	fresh := func() Value {
		next++
		return regValue(next - 1)
	}
	labels := map[string]string{}
	values := substitution{}
	for _, b := range blocks {
		l := fn.Blocks[b].Label
		labels[l] = uniqueLabel(fn, used, l+"/strip")
		used[labels[l]] = true
		for _, in := range fn.Blocks[b].Insts {
			if in.Dst.Kind == VReg {
				values[in.Dst.ID] = fresh()
			}
		}
	}
	hl, pl := header.Label, fn.Blocks[pi].Label
	test := uniqueLabel(fn, used, hl+"/strip/test")
	// A branch target in the copy: the copy's header for a back edge, the
	// original header for an exit.
	target := func(l string) string {
		if m, ok := labels[l]; ok {
			return m
		}
		return hl
	}
	// A phi predecessor in the copy: the copy's test for its header.
	pred := func(l string) string {
		if l == hl {
			return test
		}
		return labels[l]
	}
	cloneInst := func(in Inst) Inst {
		in.Args, in.Phi = slices.Clone(in.Args), slices.Clone(in.Phi)
		in.Dst = values.resolve(in.Dst)
		forEachUse(&in, func(v *Value) { *v = values.resolve(*v) })
		return in
	}
	xe, xk := fresh(), fresh()
	copyHead := Block{Label: labels[hl]}
	for _, in := range header.Insts[:phis] {
		args := make([]PhiArg, len(in.Phi))
		for k, a := range in.Phi {
			if a.Pred == pl {
				args[k] = a
			} else {
				args[k] = PhiArg{Pred: pred(a.Pred), Value: values.resolve(a.Value)}
			}
		}
		copyHead.Insts = append(copyHead.Insts, Inst{Op: OpPhi, Dst: values.resolve(in.Dst), Phi: args})
	}
	copyHead.Insts = append(copyHead.Insts, Inst{Op: OpXor, Dst: xk, A: values.resolve(counter), B: immediate(signBit)})
	copyHead.Term = Term{Kind: TermIf, Cmp: CondLt, A: xk, B: xe, Then: test, Else: hl}
	copyTest := Block{Label: test}
	for _, in := range header.Insts[phis:] {
		copyTest.Insts = append(copyTest.Insts, cloneInst(in))
	}
	clones := []Block{copyHead}
	retargeted := func(t Term) Term {
		forEachTermUse(&t, func(v *Value) { *v = values.resolve(*v) })
		if t.Kind == TermBranch || t.Kind == TermIf {
			t.Then = target(t.Then)
		}
		if t.Kind == TermIf {
			t.Else = target(t.Else)
		}
		return t
	}
	copyTest.Term = retargeted(header.Term)
	clones = append(clones, copyTest)
	for _, b := range blocks {
		if b == h {
			continue
		}
		src := &fn.Blocks[b]
		nb := Block{Label: labels[src.Label], Cold: src.Cold, Hot: src.Hot}
		for _, in := range src.Insts {
			in = cloneInst(in)
			if in.Op == OpPhi {
				for k := range in.Phi {
					in.Phi[k].Pred = pred(in.Phi[k].Pred)
				}
			}
			nb.Insts = append(nb.Insts, in)
		}
		nb.Term = retargeted(src.Term)
		clones = append(clones, nb)
	}
	// The original header continues from the copy's state.
	for ii := range phis {
		in := &header.Insts[ii]
		var args []PhiArg
		for _, a := range in.Phi {
			if a.Pred == pl {
				v := values.resolve(in.Dst)
				args = append(args, PhiArg{Pred: copyHead.Label, Value: v}, PhiArg{Pred: test, Value: v})
			} else {
				args = append(args, a)
			}
		}
		in.Phi = args
	}
	pre := &fn.Blocks[pi]
	pre.Insts = append(append(pre.Insts, copied...), Inst{Op: OpXor, Dst: xe, A: bound, B: immediate(signBit)})
	retarget(&pre.Term, hl, copyHead.Label)
	fn.Blocks = append(fn.Blocks, clones...)
	return true
}
