package backend

import (
	"slices"
	"strconv"
	"strings"
)

// saturateCFG builds an e-graph whose e-classes are continuations (block
// entries) and whose e-nodes are block shapes: (body fingerprint, terminator
// kind/cond/operands, successor classes). Congruence closure is bisimulation
// minimization of the CFG. Rules:
//
//	R1 bypass: a block with no instructions ending in a jump ≡ its target
//	   (not when the target is a loop header and the block its preheader);
//	R2 if with both successors in one class ≡ jump to that class;
//	R3 cross-jumping: two blocks with equal bodies modulo renaming of
//	   registers used only inside the block and its terminator, and
//	   congruent successors, are one class;
//	R4 return duplication: a return/exit block of ≤ 4 instructions and no
//	   call has, per jumping predecessor, an alternative node with the
//	   block inlined (a copied call site is a second copy of whatever the
//	   inliner expands there, not one instruction);
//
// Extraction picks per class the node minimizing
//
//	Σ_blocks (8^loopDepth · executedBranches) · 4 + size,
//
// ties by lower node id, and rebuilds the CFG. Every member of an R1/R3
// class has the same size and branches except bypassed blocks, which only
// add a branch, so a class's cheapest node is its lowest non-bypassed
// block; an R4 alternative replaces one executed jump of weight 4·8^depth
// by the block's instructions.
func saturateCFG(fn *Function, rep *Report) bool {
	n := len(fn.Blocks)
	if n < 2 {
		return false
	}
	cfg := analyzeCFG(fn)
	g := &cfgEgraph{parent: make([]int, n), bypass: make([]bool, n)}
	for i := range g.parent {
		g.parent[i] = i
	}
	// R1: bypass empty jump blocks.
	for _, b := range cfg.rpo {
		blk := &fn.Blocks[b]
		if b == 0 || len(blk.Insts) != 0 || blk.Term.Kind != TermBranch {
			continue
		}
		t, ok := cfg.index[blk.Term.Then]
		if !ok || t == b || phiCount(&fn.Blocks[t]) > 0 || g.find(t) == g.find(b) || preheaderOf(cfg, b, t) {
			continue
		}
		g.bypass[b] = true
		g.union(b, t)
	}
	// R3: congruence closure over block shapes, to a fixpoint.
	local := cfgLocalBlocks(fn, cfg)
	bodies := make([]string, n)
	for _, b := range cfg.rpo {
		if local[b] {
			bodies[b] = blockFingerprint(&fn.Blocks[b])
		}
	}
	crossJumped := 0
	for changed := true; changed; {
		changed = false
		shapes := map[string]int{}
		for b := range n {
			if !local[b] || g.bypass[b] {
				continue
			}
			shape := g.shape(fn, cfg, b, bodies[b])
			if other, ok := shapes[shape]; ok {
				if g.union(other, b) {
					crossJumped++
					changed = true
				}
				continue
			}
			shapes[shape] = b
		}
	}
	// Extraction: every edge goes to its class's chosen block (R1, R3),
	// and an if whose successors coincide becomes a jump (R2).
	changed := false
	for p := range fn.Blocks {
		t := &fn.Blocks[p].Term
		for _, label := range successorLabels(t) {
			s, ok := cfg.index[label]
			if !ok {
				continue
			}
			if r := g.find(s); r != s {
				retarget(t, label, fn.Blocks[r].Label)
				changed = true
			}
		}
		if t.Kind == TermIf && t.Then == t.Else {
			*t = Term{Kind: TermBranch, Then: t.Then}
			changed = true
		}
	}
	// R4: inline small return/exit blocks into jumping predecessors when
	// the jump costs more than the copied instructions.
	next := maxVReg(fn) + 1
	for r := range fn.Blocks {
		ret := &fn.Blocks[r]
		if !cfg.reachable(r) || g.find(r) != r || len(ret.Insts) > 4 ||
			ret.Term.Kind != TermReturn && ret.Term.Kind != TermExit ||
			slices.ContainsFunc(ret.Insts, func(in Inst) bool { return isCall(in.Op) }) {
			continue
		}
		for p := range fn.Blocks {
			pred := &fn.Blocks[p]
			if p == r || !cfg.reachable(p) || g.find(p) != p || pred.Term.Kind != TermBranch || pred.Term.Then != ret.Label {
				continue
			}
			if 4*(1<<(3*min(cfg.loopDepth(p), 6))) <= len(ret.Insts) {
				continue
			}
			first := next
			var subst substitution
			next, subst = inlineReturn(pred, ret, first)
			if next != first {
				fn.returnCopies = append(fn.returnCopies, returnCopy{first, subst})
			}
			dropPhiPred(ret, pred.Label)
			changed = true
		}
	}
	if !changed {
		return false
	}
	removeUnreachableBlocks(fn)
	simplifyPhis(fn)
	rep.BlocksCrossJumped += crossJumped
	rep.CFGSaturations++
	return true
}

// cfgEgraph is the union-find over block classes. A class is named by its
// chosen block: a non-bypassed member, the lowest index among them.
type cfgEgraph struct {
	parent []int
	bypass []bool
}

func (g *cfgEgraph) find(x int) int {
	for g.parent[x] != x {
		g.parent[x] = g.parent[g.parent[x]]
		x = g.parent[x]
	}
	return x
}

func (g *cfgEgraph) union(a, b int) bool {
	a, b = g.find(a), g.find(b)
	if a == b {
		return false
	}
	if g.bypass[a] && !g.bypass[b] || g.bypass[a] == g.bypass[b] && b < a {
		a, b = b, a
	}
	g.parent[b] = a
	return true
}

// preheaderOf reports whether b, outside the loop headed by t, enters it.
func preheaderOf(cfg *cfgInfo, b, t int) bool {
	for l := range cfg.loops {
		if cfg.loops[l].header == t && !cfg.inLoop(l, b) {
			return true
		}
	}
	return false
}

// cfgLocalBlocks marks the blocks R3 may merge: reachable non-entry blocks
// without phis, threads, atomics or fences (which keep distinct addresses
// for the profile and the debugger), whose registers are all used only
// inside the block.
func cfgLocalBlocks(fn *Function, cfg *cfgInfo) []bool {
	def := map[int]int{}
	for b := range fn.Blocks {
		for _, inst := range fn.Blocks[b].Insts {
			if inst.Dst.Kind == VReg {
				def[inst.Dst.ID] = b
			}
		}
	}
	escapes := make([]bool, len(fn.Blocks))
	for b := range fn.Blocks {
		note := func(v *Value) {
			if v.Kind != VReg {
				return
			}
			if d, ok := def[v.ID]; ok && d != b {
				escapes[d] = true
			}
		}
		for ii := range fn.Blocks[b].Insts {
			inst := &fn.Blocks[b].Insts[ii]
			if inst.Op == OpPhi {
				for _, arg := range inst.Phi {
					if arg.Value.Kind == VReg {
						if d, ok := def[arg.Value.ID]; ok {
							escapes[d] = true
						}
					}
				}
				continue
			}
			forEachUse(inst, note)
		}
		forEachTermUse(&fn.Blocks[b].Term, note)
	}
	local := make([]bool, len(fn.Blocks))
	for b := range fn.Blocks {
		if b == 0 || !cfg.reachable(b) || escapes[b] || phiCount(&fn.Blocks[b]) > 0 {
			continue
		}
		ok := true
		for _, inst := range fn.Blocks[b].Insts {
			if inst.Op == OpSpawn || inst.Op == OpAtomic || inst.Op == OpFence || inst.Op == OpMMIORead || inst.Op == OpMMIOWrite {
				ok = false
				break
			}
		}
		local[b] = ok
	}
	return local
}

// blockFingerprint is the canonical text of b's instructions and
// terminator operands, its registers renumbered in definition order.
func blockFingerprint(b *Block) string {
	names := map[int]int{}
	var sb strings.Builder
	val := func(v Value) {
		if v.Kind == VReg {
			if k, ok := names[v.ID]; ok {
				sb.WriteString(" L" + strconv.Itoa(k))
				return
			}
		}
		sb.WriteString(" " + v.String())
	}
	for ii := range b.Insts {
		inst := b.Insts[ii]
		sb.WriteString(inst.Op.String() + "." + inst.Cmp.String())
		forEachUse(&inst, func(v *Value) { val(*v) })
		if inst.Dst.Kind == VReg {
			names[inst.Dst.ID] = len(names)
		}
		val(inst.Dst)
		if inst.Target != "" {
			sb.WriteString(" @" + strconv.Quote(inst.Target))
		}
		sb.WriteString(" #" + strconv.Itoa(len(inst.Args)) + ";")
	}
	t := &b.Term
	sb.WriteString("|" + strconv.Itoa(int(t.Kind)) + "." + t.Cmp.String())
	forEachTermUse(t, func(v *Value) { val(*v) })
	return sb.String()
}

// shape is b's e-node: its fingerprint, successor classes (one class for
// an if whose successors coincide, R2) and the phi arguments b passes to
// its successors, within b's loop.
func (g *cfgEgraph) shape(fn *Function, cfg *cfgInfo, b int, body string) string {
	blk := &fn.Blocks[b]
	var sb strings.Builder
	sb.WriteString(body)
	sb.WriteString("|loop" + strconv.Itoa(cfg.loopOf[b]))
	succ := successorLabels(&blk.Term)
	if blk.Term.Kind == TermIf {
		th, el := g.find(cfg.index[blk.Term.Then]), g.find(cfg.index[blk.Term.Else])
		if th == el {
			succ = succ[:1]
			sb.WriteString("|R2")
		}
	}
	for _, label := range succ {
		s := cfg.index[label]
		sb.WriteString("|->" + strconv.Itoa(g.find(s)))
		for ii := range phiCount(&fn.Blocks[s]) {
			v, _ := phiArgFor(&fn.Blocks[s].Insts[ii], blk.Label)
			sb.WriteString(" " + v.String())
		}
	}
	return sb.String()
}

// A return copy maps the block's phis to their incoming arguments and
// its other definitions to fresh registers numbered from first.
type returnCopy struct {
	first int
	subst substitution
}

// inlineReturn copies the return or exit block ret into pred, which jumps
// to it, with fresh registers from next; ret's phis become pred's
// arguments. Return the next free register and the renaming for debug info.
func inlineReturn(pred, ret *Block, next int) (int, substitution) {
	subst := substitution{}
	n := phiCount(ret)
	for ii := range n {
		v, _ := phiArgFor(&ret.Insts[ii], pred.Label)
		subst[ret.Insts[ii].Dst.ID] = v
	}
	for ii := n; ii < len(ret.Insts); ii++ {
		inst := ret.Insts[ii]
		if inst.Args != nil {
			inst.Args = append([]Value(nil), inst.Args...)
		}
		forEachUse(&inst, func(v *Value) { *v = subst.resolve(*v) })
		if inst.Dst.Kind == VReg {
			fresh := Value{Kind: VReg, ID: next}
			subst[inst.Dst.ID] = fresh
			inst.Dst = fresh
			next++
		}
		pred.Insts = append(pred.Insts, inst)
	}
	t := ret.Term
	forEachTermUse(&t, func(v *Value) { *v = subst.resolve(*v) })
	pred.Term = t
	return next, subst
}
