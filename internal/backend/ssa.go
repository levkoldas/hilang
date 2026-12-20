package backend

import (
	"fmt"
	"strconv"
)

// SSA form invariants (established by Build and preserved by every pass up
// to destroySSA):
//   - each VReg has exactly one definition, which dominates all of its uses
//     (a phi argument is used at the end of its predecessor);
//   - phis appear only at the head of a block and carry exactly one argument
//     per predecessor, keyed by the predecessor's label;
//   - no TermIf has Then == Else, so the CFG has no parallel edges.

// maxVReg returns the largest virtual register number used in fn, or -1.
func maxVReg(fn *Function) int {
	max := -1
	note := func(v *Value) {
		if v.Kind == VReg && v.ID > max {
			max = v.ID
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			note(&b.Insts[ii].Dst)
			forEachUse(&b.Insts[ii], note)
		}
		forEachTermUse(&b.Term, note)
	}
	return max
}

// forEachUse visits every input operand of inst, including phi arguments.
func forEachUse(inst *Inst, fn func(*Value)) {
	if inst.Op == OpPhi {
		for i := range inst.Phi {
			fn(&inst.Phi[i].Value)
		}
		return
	}
	if inst.Op == OpCallIndirect {
		fn(&inst.A) // the code address, then the arguments
		for i := range inst.Args {
			fn(&inst.Args[i])
		}
		return
	}
	if inst.Op == OpCall || inst.Op == OpSys || inst.Op == OpAtomic || inst.Op == OpSpawn || inst.Op == OpJoin {
		for i := range inst.Args {
			fn(&inst.Args[i])
		}
		return
	}
	fn(&inst.A)
	fn(&inst.B)
	fn(&inst.C)
	if inst.Op == OpSelect || inst.Op == OpVector {
		fn(&inst.D)
	}
	if inst.Op == OpVector {
		for i := range inst.Args {
			fn(&inst.Args[i]) // the broadcast loop invariants
		}
	}
}

// forEachTermUse visits every operand read by a terminator.
func forEachTermUse(t *Term, fn func(*Value)) {
	switch t.Kind {
	case TermIf:
		fn(&t.A)
		fn(&t.B)
	case TermReturn, TermExit:
		fn(&t.Value)
	}
}

// substitution maps virtual registers to replacement operands. Chains are
// resolved with path compression, so applying it is linear in program size.
type substitution map[int]Value

func (s substitution) resolve(v Value) Value {
	if v.Kind != VReg {
		return v
	}
	r, ok := s[v.ID]
	if !ok {
		return v
	}
	if r.Kind == VReg && r.ID != v.ID {
		if final := s.resolve(r); final != r {
			s[v.ID] = final
			r = final
		}
	}
	return r
}

// apply rewrites every use in fn. Definitions are left alone; callers delete
// the definitions they replaced.
func (s substitution) apply(fn *Function) {
	if len(s) == 0 {
		return
	}
	fn.witnessSubst(s)
	rewrite := func(v *Value) { *v = s.resolve(*v) }
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			forEachUse(&b.Insts[ii], rewrite)
		}
		forEachTermUse(&b.Term, rewrite)
	}
	// The bindings of inlined parameters are uses for the debugger.
	for k := range fn.inlines {
		for i := range fn.inlines[k].params {
			b := &fn.inlines[k].params[i]
			if r := s.resolve(b.v); r != b.v {
				*b = binding{v: r}
			}
		}
	}
}

// successorLabels lists the distinct targets of a terminator.
func successorLabels(t *Term) []string {
	switch t.Kind {
	case TermBranch:
		return []string{t.Then}
	case TermIf:
		return []string{t.Then, t.Else}
	}
	return nil
}

// retarget changes every edge of t that points to from so that it points to to.
func retarget(t *Term, from, to string) {
	if t.Then == from {
		t.Then = to
	}
	if t.Kind == TermIf && t.Else == from {
		t.Else = to
	}
}

// renamePhiPred rewrites the predecessor key from → to in b's phis.
func renamePhiPred(b *Block, from, to string) {
	for ii := range b.Insts {
		inst := &b.Insts[ii]
		if inst.Op != OpPhi {
			return
		}
		for k := range inst.Phi {
			if inst.Phi[k].Pred == from {
				inst.Phi[k].Pred = to
			}
		}
	}
}

// dropPhiPred removes the argument for pred from b's phis.
func dropPhiPred(b *Block, pred string) {
	for ii := range b.Insts {
		inst := &b.Insts[ii]
		if inst.Op != OpPhi {
			return
		}
		out := inst.Phi[:0]
		for _, arg := range inst.Phi {
			if arg.Pred != pred {
				out = append(out, arg)
			}
		}
		inst.Phi = out
	}
}

// phiArgFor returns the value phi takes when arriving from pred.
func phiArgFor(inst *Inst, pred string) (Value, bool) {
	for _, arg := range inst.Phi {
		if arg.Pred == pred {
			return arg.Value, true
		}
	}
	return Value{}, false
}

// phiCount reports how many leading phis b has.
func phiCount(b *Block) int {
	n := 0
	for n < len(b.Insts) && b.Insts[n].Op == OpPhi {
		n++
	}
	return n
}

// removeUnreachableBlocks deletes blocks the entry cannot reach and the phi
// arguments that flowed from them. It returns the number of blocks removed.
func removeUnreachableBlocks(fn *Function) int {
	if len(fn.Blocks) < 2 {
		return 0
	}
	// This pass needs a reachable set, not predecessor lists or an RPO.
	index := blockIndex(fn)
	var seenInline [64]bool
	seen := seenInline[:min(len(fn.Blocks), len(seenInline))]
	if len(fn.Blocks) > len(seenInline) {
		seen = make([]bool, len(fn.Blocks))
	}
	var workInline [32]int
	work := append(workInline[:0], 0)
	seen[0] = true
	visited := 1
	for len(work) > 0 {
		b := work[len(work)-1]
		work = work[:len(work)-1]
		for _, label := range successorLabels(&fn.Blocks[b].Term) {
			dst := index[label]
			if !seen[dst] {
				seen[dst] = true
				visited++
				work = append(work, dst)
			}
		}
	}
	if visited == len(fn.Blocks) {
		return 0
	}
	dead := make(map[string]bool)
	kept := fn.Blocks[:0]
	for i := range fn.Blocks {
		if seen[i] {
			kept = append(kept, fn.Blocks[i])
		} else {
			dead[fn.Blocks[i].Label] = true
		}
	}
	removed := len(fn.Blocks) - len(kept)
	fn.Blocks = kept
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range phiCount(b) {
			inst := &b.Insts[ii]
			out := inst.Phi[:0]
			for _, arg := range inst.Phi {
				if !dead[arg.Pred] {
					out = append(out, arg)
				}
			}
			inst.Phi = out
		}
	}
	return removed
}

// simplifyPhis replaces phis whose arguments are all the same value (ignoring
// self references) with that value. It iterates because removing one phi can
// make another trivial (Braun et al., "Simple and Efficient Construction of
// Static Single Assignment Form", CC 2013, §3.2).
func simplifyPhis(fn *Function) int {
	removed := 0
	for {
		subst := substitution{}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			n := phiCount(b)
			kept := b.Insts[:0]
			for ii := range n {
				inst := b.Insts[ii]
				if same, ok := trivialPhi(&inst, subst); ok {
					subst[inst.Dst.ID] = same
					continue
				}
				kept = append(kept, inst)
			}
			kept = append(kept, b.Insts[n:]...)
			b.Insts = kept
		}
		if len(subst) == 0 {
			return removed
		}
		removed += len(subst)
		subst.apply(fn)
	}
}

func trivialPhi(inst *Inst, subst substitution) (Value, bool) {
	var same Value
	found := false
	for _, arg := range inst.Phi {
		v := subst.resolve(arg.Value)
		if v.Kind == VReg && v.ID == inst.Dst.ID {
			continue
		}
		if found && v != same {
			return Value{}, false
		}
		same, found = v, true
	}
	if !found {
		// Only self references: the value is never defined on any path that
		// reaches a use, so any constant is a correct replacement.
		return immediate(0), true
	}
	return same, true
}

// uniqueLabel returns a block label not yet used in fn.
func uniqueLabel(fn *Function, used map[string]bool, base string) string {
	if !used[base] {
		used[base] = true
		return base
	}
	for i := 1; ; i++ {
		name := base + "." + strconv.Itoa(i)
		if !used[name] {
			used[name] = true
			return name
		}
	}
}

func labelSet(fn *Function) map[string]bool {
	used := make(map[string]bool, len(fn.Blocks))
	for i := range fn.Blocks {
		used[fn.Blocks[i].Label] = true
	}
	return used
}

// splitCriticalEdges inserts an empty block on every edge whose source has
// several successors and whose target has several predecessors and phis.
// Phi copies can then be placed at the end of each predecessor.
func splitCriticalEdges(fn *Function) {
	c := buildCFG(fn)
	used := labelSet(fn)
	var added []Block
	for bi := range fn.Blocks {
		if len(c.succ[bi]) < 2 {
			continue
		}
		from := fn.Blocks[bi].Label
		for _, s := range c.succ[bi] {
			target := &fn.Blocks[s]
			if len(c.pred[s]) < 2 || phiCount(target) == 0 {
				continue
			}
			label := uniqueLabel(fn, used, from+".to."+target.Label)
			added = append(added, Block{
				Label: label,
				Term:  Term{Kind: TermBranch, Then: target.Label},
				Cold:  fn.Blocks[bi].Cold || target.Cold,
			})
			retarget(&fn.Blocks[bi].Term, target.Label, label)
			renamePhiPred(target, from, label)
		}
	}
	fn.Blocks = append(fn.Blocks, added...)
}

// destroySSA replaces phis by parallel copies at the end of each predecessor,
// sequentialized with the algorithm of Boissinot et al., "Revisiting
// Out-of-SSA Translation for Correctness, Code Quality, and Efficiency"
// (CGO 2009, Algorithm 1). A cycle costs one extra copy through a fresh
// temporary; copies are later removed by register coalescing.
func destroySSA(fn *Function) error {
	splitCriticalEdges(fn)
	index := make(map[string]int, len(fn.Blocks))
	for i := range fn.Blocks {
		index[fn.Blocks[i].Label] = i
	}
	next := maxVReg(fn) + 1
	pending := make(map[int][]parallelCopy)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		n := phiCount(b)
		for ii := range n {
			phi := &b.Insts[ii]
			for _, arg := range phi.Phi {
				p, ok := index[arg.Pred]
				if !ok {
					return fmt.Errorf("backend: %s/%s: phi names unknown predecessor %q", fn.Name, b.Label, arg.Pred)
				}
				pending[p] = append(pending[p], parallelCopy{dst: phi.Dst, src: arg.Value})
			}
		}
		b.Insts = b.Insts[n:]
	}
	for p, copies := range pending {
		b := &fn.Blocks[p]
		if b.Term.Kind == TermIf {
			return fmt.Errorf("backend: %s/%s: phi copies on a critical edge", fn.Name, b.Label)
		}
		b.Insts = append(b.Insts, sequentializeCopies(copies, &next)...)
	}
	return nil
}

type parallelCopy struct {
	dst, src Value
}

// sequentializeCopies orders a parallel copy so that no source is overwritten
// before it is read, breaking cycles through a fresh temporary.
func sequentializeCopies(copies []parallelCopy, next *int) []Inst {
	var out []Inst
	var immediates []Inst
	loc := map[int]Value{}  // current location of the value originally in register a
	pred := map[int]Value{} // pred[b] = original source of the copy into b
	var todo, ready []int
	for _, c := range copies {
		if c.src.Kind != VReg {
			immediates = append(immediates, Inst{Op: OpMov, Dst: c.dst, A: c.src})
			continue
		}
		if c.src.ID == c.dst.ID {
			continue
		}
		loc[c.src.ID] = c.src
		pred[c.dst.ID] = c.src
		todo = append(todo, c.dst.ID)
	}
	for _, b := range todo {
		if _, isSource := loc[b]; !isSource {
			ready = append(ready, b)
		}
	}
	for len(todo) > 0 {
		for len(ready) > 0 {
			b := ready[len(ready)-1]
			ready = ready[:len(ready)-1]
			a := pred[b]
			c := loc[a.ID]
			out = append(out, Inst{Op: OpMov, Dst: regValue(b), A: c})
			loc[a.ID] = regValue(b)
			if c.ID == a.ID {
				if _, has := pred[a.ID]; has {
					ready = append(ready, a.ID)
				}
			}
		}
		b := todo[len(todo)-1]
		todo = todo[:len(todo)-1]
		if a := pred[b]; loc[a.ID] != regValue(b) {
			tmp := regValue(*next)
			*next++
			out = append(out, Inst{Op: OpMov, Dst: tmp, A: regValue(b)})
			loc[b] = tmp
			ready = append(ready, b)
		}
	}
	return append(out, immediates...)
}

// sinkPhiUpdates reorders a block that feeds a successor's phis so that each
// incoming value is computed after the last read of the phi it replaces. In
// a loop latch `i' = i - 1` placed before another read of `i` keeps both i
// and i' live at once and forces a copy; computing i' after that read lets
// the allocator give both the same register.
func sinkPhiUpdates(fn *Function) {
	index := blockIndex(fn)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		if b.Term.Kind != TermBranch {
			continue
		}
		succ := &fn.Blocks[index[b.Term.Then]]
		for ii := range phiCount(succ) {
			phi := &succ.Insts[ii]
			arg, ok := phiArgFor(phi, b.Label)
			if !ok || arg.Kind != VReg {
				continue
			}
			def := -1
			for k := phiCount(b); k < len(b.Insts); k++ {
				if b.Insts[k].Dst == arg {
					def = k
				}
			}
			if def < 0 || !isSpeculatable(&b.Insts[def]) {
				continue
			}
			last := -1
			blocked := false
			for k := def + 1; k < len(b.Insts); k++ {
				reads := func(v Value) bool {
					found := false
					forEachUse(&b.Insts[k], func(u *Value) {
						if *u == v {
							found = true
						}
					})
					return found
				}
				if reads(arg) {
					blocked = true
					break
				}
				if reads(phi.Dst) {
					last = k
				}
			}
			if blocked || last < 0 {
				continue
			}
			moved := b.Insts[def]
			copy(b.Insts[def:last], b.Insts[def+1:last+1])
			b.Insts[last] = moved
		}
	}
}

// tieShiftAdds rewrites `t = shl a, k; d = add t, b` (k in 1..3, t used only
// there) into `d = shl a, k; d = add d, b`. The shifted value then shares the
// sum's register, which lets the x86-64 encoder emit one
// `lea d, [b + a*2^k]`. It runs after SSA destruction, where a register may
// have several definitions.
func tieShiftAdds(fn *Function) {
	uses := useCounts(fn)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := 0; ii+1 < len(b.Insts); ii++ {
			shl, add := &b.Insts[ii], &b.Insts[ii+1]
			if shl.Op != OpShl || add.Op != OpAdd || shl.B.Kind != Immediate || shl.B.Imm < 1 || shl.B.Imm > 3 ||
				shl.Dst.Kind != VReg || add.Dst.Kind != VReg || uses[shl.Dst.ID] != 1 || add.Dst == shl.Dst {
				continue
			}
			// Writing d early must not destroy an input still to be read.
			other := add.B
			if add.B == shl.Dst {
				other = add.A
			} else if add.A != shl.Dst {
				continue
			}
			if other == add.Dst || shl.A == add.Dst {
				continue
			}
			if add.A == shl.Dst {
				add.A = add.Dst
			} else {
				add.B = add.Dst
			}
			shl.Dst = add.Dst
		}
	}
}
