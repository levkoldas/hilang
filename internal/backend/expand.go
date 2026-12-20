package backend

import (
	"strconv"
)

// expandLimit bounds the instructions of a function with its calls
// expanded (expandCalls).
const expandLimit = 1 << 14

// expandCalls returns fn with every call to a non-recursive function of
// m replaced by the callee's body, recursively: the reference semantics
// of a call, by which inlining is proved (validateChange). The block
// holding the call is split at it; the callee's blocks follow under fresh
// labels and registers, its parameter loads read the call's arguments,
// its returns branch to the continuation, whose phi is the call's
// result, and its exits stay exits. Calls to functions that reach
// themselves, to fn's own name and to functions m does not define stay
// calls. ok is false when the expansion exceeds expandLimit instructions
// or a callee's entry block is a branch target (it would need a
// predecessor for the call).
func expandCalls(fn *Function, m *Module) (*Function, bool) {
	byName := make(map[string]*Function, len(m.Functions))
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	recursive := map[string]bool{}
	var reaches func(from, target string, seen map[string]bool) bool
	reaches = func(from, target string, seen map[string]bool) bool {
		f := byName[from]
		if f == nil || seen[from] {
			return false
		}
		seen[from] = true
		for bi := range f.Blocks {
			for _, inst := range f.Blocks[bi].Insts {
				if inst.Op == OpCall || inst.Op == OpSpawn {
					if inst.Target == target || reaches(inst.Target, target, seen) {
						return true
					}
				}
			}
		}
		return false
	}
	expandable := func(name string) bool {
		if name == fn.Name || byName[name] == nil {
			return false
		}
		r, ok := recursive[name]
		if !ok {
			r = reaches(name, name, map[string]bool{})
			recursive[name] = r
		}
		return !r
	}
	out := cloneFunction(fn)
	used := labelSet(out)
	next := maxVReg(out) + 1
	size := instCount(out)
	for bi := 0; bi < len(out.Blocks); bi++ {
		block := &out.Blocks[bi]
		call := -1
		for ii := range block.Insts {
			if block.Insts[ii].Op == OpCall && expandable(block.Insts[ii].Target) {
				call = ii
				break
			}
		}
		if call < 0 {
			continue
		}
		callee := byName[block.Insts[call].Target]
		if size += instCount(callee); size > expandLimit || len(callee.Blocks) == 0 {
			return nil, false
		}
		for ci := range callee.Blocks {
			for _, t := range successorLabels(&callee.Blocks[ci].Term) {
				if t == callee.Blocks[0].Label {
					return nil, false
				}
			}
		}
		prefix := block.Label + "/" + strconv.Itoa(call) + "/" + callee.Name + "/"
		labels := make([]string, len(callee.Blocks))
		for ci := range callee.Blocks {
			labels[ci] = prefix + callee.Blocks[ci].Label
			if used[labels[ci]] {
				return nil, false
			}
		}
		cont := uniqueLabel(out, used, block.Label+"/"+strconv.Itoa(call)+"/cont")
		for _, l := range labels {
			used[l] = true
		}
		// The callee's registers move above every register in use.
		base := next
		next += maxVReg(callee) + 1
		spliceCall(out, bi, call, callee, labels, cont, base)
	}
	return out, true
}

// spliceCall replaces the call out.Blocks[bi].Insts[call] by callee's
// body, the reference semantics of a call: the block is split at the
// call; callee's blocks follow, block ci labelled labels[ci], with every
// register moved up by base; its parameter loads become copies of the
// call's arguments (0 for a missing one); its returns branch to the
// continuation cont, whose phi is the call's result; its exits stay
// exits. The caller checks that the labels and registers are fresh and
// that callee's entry is no branch target.
func spliceCall(out *Function, bi, call int, callee *Function, labels []string, cont string, base int) {
	block := &out.Blocks[bi]
	inst := block.Insts[call]
	index := make(map[string]string, len(callee.Blocks))
	for ci := range callee.Blocks {
		index[callee.Blocks[ci].Label] = labels[ci]
	}
	label := func(l string) string { return index[l] }
	reg := func(v *Value) {
		if v.Kind == VReg {
			v.ID += base
		}
	}
	var results []PhiArg
	body := make([]Block, 0, len(callee.Blocks)+1)
	for ci := range callee.Blocks {
		src := &callee.Blocks[ci]
		nb := Block{Label: labels[ci], Insts: make([]Inst, 0, len(src.Insts)), Term: src.Term}
		for _, in := range src.Insts {
			in.Args = append([]Value(nil), in.Args...)
			in.Phi = append([]PhiArg(nil), in.Phi...)
			if in.Op == OpLoadParam {
				arg := immediate(0)
				if i := in.B.Imm; i < uint64(len(inst.Args)) {
					arg = inst.Args[i]
				}
				reg(&in.Dst)
				nb.Insts = append(nb.Insts, Inst{Op: OpMov, Dst: in.Dst, A: arg})
				continue
			}
			reg(&in.Dst)
			forEachUse(&in, reg)
			for k := range in.Phi {
				in.Phi[k].Pred = label(in.Phi[k].Pred)
			}
			nb.Insts = append(nb.Insts, in)
		}
		forEachTermUse(&nb.Term, reg)
		switch nb.Term.Kind {
		case TermBranch, TermIf:
			nb.Term.Then = label(nb.Term.Then)
			if nb.Term.Kind == TermIf {
				nb.Term.Else = label(nb.Term.Else)
			}
		case TermReturn:
			results = append(results, PhiArg{Pred: nb.Label, Value: nb.Term.Value})
			nb.Term = Term{Kind: TermBranch, Then: cont}
		}
		body = append(body, nb)
	}
	// The continuation takes the call's result and the rest of the
	// block, whose successors now come from it.
	rest := Block{Label: cont, Term: block.Term}
	if inst.Dst.Kind == VReg && len(results) > 0 {
		rest.Insts = append(rest.Insts, Inst{Op: OpPhi, Dst: inst.Dst, Phi: results})
	}
	rest.Insts = append(rest.Insts, block.Insts[call+1:]...)
	for _, s := range successorLabels(&block.Term) {
		for si := range out.Blocks {
			if out.Blocks[si].Label == s {
				renamePhiPred(&out.Blocks[si], block.Label, cont)
			}
		}
	}
	block.Insts = block.Insts[:call]
	block.Term = Term{Kind: TermBranch, Then: labels[0]}
	tail := append(body, rest)
	out.Blocks = append(out.Blocks[:bi+1], append(tail, out.Blocks[bi+1:]...)...)
}

// accumulation is an operation by which a tail call's result may be
// combined before it is returned: associative and commutative on 64-bit
// words, with its identity.
func accumulation(op Opcode) (identity uint64, ok bool) {
	switch op {
	case OpAdd, OpOr, OpXor:
		return 0, true
	case OpMul:
		return 1, true
	case OpAnd:
		return ^uint64(0), true
	}
	return 0, false
}

// tailCallsAsLoops returns fn with each self call in tail position as a
// branch back to its start, or fn itself when it has none: the reference
// semantics of a tail call (the callee's outcome is the caller's), by
// which tail-recursion elimination is proved. A new entry block loads
// the parameters and enters a header whose phis carry them, from the
// entry and from every tail call's arguments; every parameter load reads
// its phi. A tail call is `r = call self(…)` followed only by
// speculatable instructions and `ret r`, r used nowhere else; or, with
// one accumulation ⊕ for the whole function, followed by `u = r ⊕ o`
// and `ret u`; the return may also come after jumps through blocks of
// only phis, each passing the value on by a phi or, having none for it,
// as itself (the return a join shares). Then f(x) = o ⊕ f(y) unfolds to o₀ ⊕ o₁ ⊕ … ⊕ b, which
// associativity and the identity e turn into a loop carrying
// acc = e ⊕ o₀ ⊕ …: the header carries acc too, an accumulating call
// passes acc ⊕ o, a plain one acc, and every other return returns
// acc ⊕ its value (exits stay exits). An entry block that is a branch
// target, or a parameter load outside it, keeps the calls. A return
// reached by jumps is first copied into the jumping blocks
// (returnsCopied), so a call whose result a shared return block
// combines is in tail position as when the CFG duplicated the return.
func tailCallsAsLoops(fn *Function) *Function {
	if dup := returnsCopied(fn); dup != fn {
		if out := tailCallsIn(dup); out != dup {
			return out
		}
		return fn
	}
	return tailCallsIn(fn)
}

// returnsCopied returns fn with every return block other than the
// entry copied into each predecessor that jumps to it, repeatedly: the
// copy's phis read that predecessor's operands and its definitions take
// fresh registers. It returns fn itself when fn calls itself nowhere or
// has no such return, and when the copies would pass expandLimit
// instructions. Each path runs the same instructions to the same
// return, so the outcome is fn's.
func returnsCopied(fn *Function) *Function {
	self := false
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if in := &fn.Blocks[bi].Insts[ii]; in.Op == OpCall && in.Target == fn.Name {
				self = true
			}
		}
	}
	if !self {
		return fn
	}
	var out *Function
	next := 0
	size := instCount(fn)
	for changed := true; changed; {
		changed = false
		cur := fn
		if out != nil {
			cur = out
		}
		for ji := 1; ji < len(cur.Blocks); ji++ {
			j := &cur.Blocks[ji]
			if j.Term.Kind != TermReturn {
				continue
			}
			copyable := true
			for ii := range j.Insts {
				if in := &j.Insts[ii]; in.Op == OpLoadParam || in.Dst.Kind != VReg && in.Dst.Kind != NoValue {
					copyable = false
				}
			}
			if !copyable {
				continue
			}
			for pi := range cur.Blocks {
				p := &cur.Blocks[pi]
				if pi == ji || p.Term.Kind != TermBranch || p.Term.Then != j.Label {
					continue
				}
				if size += len(j.Insts); size > expandLimit {
					return fn
				}
				if out == nil {
					out = cloneFunction(fn)
					next = maxVReg(out) + 1
					cur = out
					j, p = &cur.Blocks[ji], &cur.Blocks[pi]
				}
				subst := map[int]Value{}
				rename := func(v *Value) {
					if r, ok := subst[v.ID]; ok && v.Kind == VReg {
						*v = r
					}
				}
				for ii := range j.Insts {
					in := j.Insts[ii]
					if in.Op == OpPhi {
						arg, _ := phiInput(&in, p.Label)
						subst[in.Dst.ID] = arg
						continue
					}
					in.Args = append([]Value(nil), in.Args...)
					in.Phi = nil
					forEachUse(&in, rename)
					if in.Dst.Kind == VReg {
						subst[in.Dst.ID] = regValue(next)
						in.Dst = regValue(next)
						next++
					}
					p.Insts = append(p.Insts, in)
				}
				p.Term = j.Term
				forEachTermUse(&p.Term, rename)
				dropPhiPred(j, p.Label)
				changed = true
			}
		}
	}
	if out == nil {
		return fn
	}
	return out
}

// tailCallsIn is tailCallsAsLoops on fn as it is.
func tailCallsIn(fn *Function) *Function {
	if len(fn.Blocks) == 0 {
		return fn
	}
	uses := useCounts(fn)
	index := make(map[string]int, len(fn.Blocks))
	for bi := range fn.Blocks {
		index[fn.Blocks[bi].Label] = bi
	}
	// returned reports whether v, used only there, is returned from
	// block bi: by its return, or after a jump to a block of only phis,
	// passed on by the phi taking it from bi or, when none does, as
	// itself, and returned in turn.
	var returned func(bi int, v Value, depth int) bool
	returned = func(bi int, v Value, depth int) bool {
		b := &fn.Blocks[bi]
		if v.Kind != VReg || uses[v.ID] != 1 || depth > len(fn.Blocks) {
			return false
		}
		switch b.Term.Kind {
		case TermReturn:
			return b.Term.Value == v
		case TermBranch:
			j, ok := index[b.Term.Then]
			if !ok {
				return false
			}
			var passed *Inst
			for ii := range fn.Blocks[j].Insts {
				inst := &fn.Blocks[j].Insts[ii]
				if inst.Op != OpPhi {
					return false
				}
				if in, ok := phiInput(inst, b.Label); ok && in == v {
					passed = inst
				}
			}
			if passed == nil {
				return returned(j, v, depth+1)
			}
			return returned(j, passed.Dst, depth+1)
		}
		return false
	}
	type site struct {
		block, call, combine int // combine: index of u = r ⊕ o, or -1
		other                Value
	}
	var sites []site
	acc := OpMov // the accumulation, OpMov while every site is plain
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		if b.Term.Kind != TermReturn && b.Term.Kind != TermBranch {
			continue
		}
		s := site{block: bi, call: -1, combine: -1}
		for ii := len(b.Insts) - 1; ii >= 0; ii-- {
			inst := &b.Insts[ii]
			if inst.Op == OpCall {
				if inst.Target == fn.Name && inst.Dst.Kind == VReg && uses[inst.Dst.ID] == 1 {
					s.call = ii
				}
				break
			}
			if inst.Op == OpPhi || !isSpeculatable(inst) {
				break
			}
		}
		if s.call < 0 {
			continue
		}
		r := b.Insts[s.call].Dst
		if !returned(bi, r, 0) {
			// The one instruction after the call reading r combines it
			// into the returned value.
			for ii := s.call + 1; ii < len(b.Insts); ii++ {
				inst := &b.Insts[ii]
				reads := false
				forEachUse(inst, func(v *Value) { reads = reads || *v == r })
				if !reads {
					continue
				}
				if _, ok := accumulation(inst.Op); !ok || s.combine >= 0 || !returned(bi, inst.Dst, 0) || inst.A == inst.B {
					s.call = -1
					break
				}
				s.combine, s.other = ii, inst.A
				if inst.A == r {
					s.other = inst.B
				}
			}
			if s.call < 0 || s.combine < 0 {
				continue
			}
			if op := b.Insts[s.combine].Op; acc != OpMov && acc != op {
				continue
			} else {
				acc = op
			}
		}
		sites = append(sites, s)
	}
	if len(sites) == 0 {
		return fn
	}
	entry := fn.Blocks[0].Label
	for bi := range fn.Blocks {
		for _, t := range successorLabels(&fn.Blocks[bi].Term) {
			if t == entry {
				return fn
			}
		}
		if bi > 0 {
			for _, inst := range fn.Blocks[bi].Insts {
				if inst.Op == OpLoadParam {
					return fn
				}
			}
		}
	}
	out := cloneFunction(fn)
	used := labelSet(out)
	start := uniqueLabel(out, used, entry+"/start")
	next := maxVReg(out) + 1
	fresh := func() Value {
		next++
		return regValue(next - 1)
	}
	// One phi per parameter (and the accumulator), in the original
	// entry block (now the loop header); the new entry loads the
	// parameters. A parameter every site passes on unchanged is the
	// loaded parameter itself, as a pass that eliminates the tail calls
	// leaves it once it drops the trivial phi.
	header := &out.Blocks[0]
	paramReg := make([]Value, len(out.Params))
	for ii := range header.Insts {
		if inst := &header.Insts[ii]; inst.Op == OpLoadParam && inst.B.Imm < uint64(len(paramReg)) {
			paramReg[inst.B.Imm] = inst.Dst
		}
	}
	invariant := make([]bool, len(out.Params))
	for i := range invariant {
		invariant[i] = paramReg[i].Kind == VReg
		for _, s := range sites {
			args := out.Blocks[s.block].Insts[s.call].Args
			if i >= len(args) || args[i] != paramReg[i] {
				invariant[i] = false
			}
		}
	}
	pre := Block{Label: start, Term: Term{Kind: TermBranch, Then: entry}}
	loaded := make([]Value, len(out.Params))
	phis := make([]Inst, len(out.Params))
	for i := range phis {
		loaded[i] = fresh()
		pre.Insts = append(pre.Insts, Inst{Op: OpLoadParam, Dst: loaded[i], B: immediate(uint64(i))})
		phis[i] = Inst{Op: OpPhi, Dst: fresh(), Phi: []PhiArg{{Pred: start, Value: loaded[i]}}}
	}
	var accPhi Inst
	if acc != OpMov {
		e, _ := accumulation(acc)
		accPhi = Inst{Op: OpPhi, Dst: fresh(), Phi: []PhiArg{{Pred: start, Value: immediate(e)}}}
	}
	for ii := range header.Insts {
		if inst := &header.Insts[ii]; inst.Op == OpLoadParam {
			v := immediate(0)
			if i := inst.B.Imm; i < uint64(len(phis)) {
				v = phis[i].Dst
				if invariant[i] {
					v = loaded[i]
				}
			}
			*inst = Inst{Op: OpMov, Dst: inst.Dst, A: v}
		}
	}
	isSite := map[int]bool{}
	for _, s := range sites {
		isSite[s.block] = true
		b := &out.Blocks[s.block]
		args := b.Insts[s.call].Args
		for i := range phis {
			if invariant[i] {
				continue
			}
			v := immediate(0)
			if i < len(args) {
				v = args[i]
			}
			phis[i].Phi = append(phis[i].Phi, PhiArg{Pred: b.Label, Value: v})
		}
		var insts []Inst
		for ii, inst := range b.Insts {
			if ii != s.call && ii != s.combine {
				insts = append(insts, inst)
			}
		}
		if acc != OpMov {
			carried := accPhi.Dst
			if s.combine >= 0 {
				carried = fresh()
				insts = append(insts, Inst{Op: acc, Dst: carried, A: accPhi.Dst, B: s.other})
			}
			accPhi.Phi = append(accPhi.Phi, PhiArg{Pred: b.Label, Value: carried})
		}
		b.Insts = insts
		if b.Term.Kind == TermBranch {
			// The join no longer receives the call's result from b.
			for ji := range out.Blocks {
				if out.Blocks[ji].Label == b.Term.Then {
					dropPhiPred(&out.Blocks[ji], b.Label)
				}
			}
		}
		b.Term = Term{Kind: TermBranch, Then: entry}
	}
	if acc != OpMov {
		for bi := range out.Blocks {
			b := &out.Blocks[bi]
			if isSite[bi] || b.Term.Kind != TermReturn {
				continue
			}
			v := fresh()
			b.Insts = append(b.Insts, Inst{Op: acc, Dst: v, A: accPhi.Dst, B: b.Term.Value})
			b.Term.Value = v
		}
		phis = append(phis, accPhi)
	}
	var kept []Inst
	for i, phi := range phis {
		if i >= len(invariant) || !invariant[i] {
			kept = append(kept, phi)
		}
	}
	header.Insts = append(kept, header.Insts...)
	out.Blocks = append([]Block{pre}, out.Blocks...)
	return out
}
