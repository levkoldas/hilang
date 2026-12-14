package backend

// Versioned e-graphs: a function's e-graph is saturated on top of the
// saturated e-graph of an earlier version of the function (its base), so
// the rewrites the base already found are not rediscovered (Tamagoyaki-
// style reuse of equality saturation across edits). Leaves are opaque
// registers and every union of a saturated graph is an identity valid for
// all leaf values, so the base's unions hold in the new function too.

// mergeInto re-interns every node of e's e-graph into base, replays e's
// proof forest there, and points e at the merged graph: class maps
// (classOf, termClass, origName keys) are translated through the node
// mapping, origNode and termNode through the nodes themselves, the pending
// set is exactly the nodes new to base, e's claims and justifications are
// appended to base's (re-indexed) and the refused count is reset. Every
// union in base is a universally valid identity over opaque leaves, so it
// holds for the new function too, and base's proofs stay explainable.
func (e *elaborator) mergeInto(base *egraph) {
	g := e.g
	base.witness = map[int32]int32{}
	base.refused = 0
	claimOff, justOff := int32(len(base.claims)), int32(len(base.justs))
	base.claims = append(base.claims, g.claims...)
	for _, j := range g.justs {
		moved := make([]int32, len(j))
		for i, c := range j {
			moved[i] = c + claimOff
		}
		base.justs = append(base.justs, moved)
	}
	// Rules already ran on base's nodes; base.pending keeps only the ones
	// base's own saturation left unprocessed, and opNode/selectNode below
	// add the nodes new to base.
	mapped := make([]int32, len(g.nodes))
	class := func(n int32) int32 { return base.find(mapped[n]) }
	for i := range g.nodes {
		n := &g.nodes[i]
		o := g.orig[i]
		switch {
		case n.kind == egConst:
			mapped[i] = base.konstNode(n.imm)
		case n.kind == egLeaf:
			mapped[i], _ = base.intern(egNode{kind: egLeaf, imm: n.imm})
		case n.op == OpSelect:
			mapped[i] = base.selectNode(class(o[0]), class(o[1]), class(o[2]))
		default:
			mapped[i] = base.opNode(n.op, class(o[0]), class(o[1]))
		}
	}
	for i, next := range g.proofNext {
		if next < 0 {
			continue
		}
		why := g.proofWhy[i]
		if why >= 0 {
			why += justOff
		}
		base.union(mapped[i], mapped[next], why)
	}
	base.rebuild()
	clear(base.witness)
	translate := func(m map[int]int32) {
		for k, c := range m {
			m[k] = class(c)
		}
	}
	translate(e.classOf)
	translate(e.termClass)
	for _, m := range [2]map[int]int32{e.origNode, e.termNode} {
		for k, n := range m {
			m[k] = mapped[n]
		}
	}
	names := make(map[int32][]int, len(e.origName))
	for c, regs := range e.origName {
		k := class(c)
		names[k] = append(names[k], regs...)
	}
	e.origName = names
	e.g = base
}

// egBaseBudget bounds the nodes of the shared base e-graph (compact).
const egBaseBudget = 1 << 17

// rootClasses lists the classes e's function reads: every register's and
// every conditional terminator's class, in key order.
func (e *elaborator) rootClasses() []int32 {
	roots := make([]int32, 0, len(e.classOf)+len(e.termClass))
	var inline [32]int
	keys := inline[:0]
	for _, m := range [2]map[int]int32{e.classOf, e.termClass} {
		keys = appendSortedKeys(keys, m)
		for _, k := range keys {
			roots = append(roots, m[k])
		}
	}
	return roots
}

// compact returns a copy of e's graph of about budget nodes (more when e's
// own classes need them) and remaps e's class and node maps
// onto it: the nodes reachable from e's own classes through member nodes'
// operand classes, then the remaining nodes newest first (highest id),
// closed so every kept node's class and operand classes keep their root,
// which precedes the node. Kept nodes are re-interned in id order; each
// kept non-root member m of a class with root r gets the proof edge (m, r)
// justified by explain(m, r) in the old graph (claims copied and
// re-indexed, unreferenced claims dropped).
func (e *elaborator) compact(budget int) *egraph {
	g := e.g
	keep := make([]bool, len(g.nodes))
	kept := 0
	// keepClosed keeps n with the roots of its class and operand classes,
	// recursively.
	var keepClosed func(n int32)
	keepClosed = func(n int32) {
		if keep[n] {
			return
		}
		keep[n] = true
		kept++
		keepClosed(g.find(n))
		nd := &g.nodes[n]
		for k := range nd.arity() {
			keepClosed(g.find(nd.kids[k]))
		}
	}
	reach := g.reachable(e.rootClasses(), nil)
	for i := range g.nodes {
		if reach[g.find(int32(i))] {
			keepClosed(int32(i))
		}
	}
	for _, m := range [2]map[int]int32{e.origNode, e.termNode} {
		for _, n := range m {
			keepClosed(n)
		}
	}
	for i := len(g.nodes) - 1; i >= 0 && kept < budget; i-- {
		n := int32(i)
		if keep[n] {
			continue
		}
		nd := &g.nodes[n]
		missing := 1 + boolInt(!keep[g.find(n)])
		for k := range nd.arity() {
			if !keep[g.find(nd.kids[k])] {
				missing++
			}
		}
		if kept+missing <= budget {
			keepClosed(n)
		}
	}
	ng := newEgraph(X86_64, g.laws)
	ng.mulHi = g.mulHi
	mapped := make([]int32, len(g.nodes))
	class := func(c int32) int32 { return ng.find(mapped[g.find(c)]) }
	for i := range g.nodes {
		if !keep[i] {
			continue
		}
		nd := g.nodes[i]
		if nd.kind == egOp {
			for k := range nd.arity() {
				nd.kids[k] = class(nd.kids[k])
			}
			if nd.op != OpSelect {
				nd.kids[0], nd.kids[1] = ng.canonicalKids(nd.op, nd.kids[0], nd.kids[1])
			}
		}
		mapped[i], _ = ng.intern(nd)
	}
	memo := map[[2]int32][]int32{}
	claimOf := map[int32]int32{}
	for i := range g.nodes {
		n := int32(i)
		r := g.find(n)
		if !keep[n] || r == n {
			continue
		}
		var just []int32
		for _, c := range g.explain(n, r, memo) {
			nc, ok := claimOf[c]
			if !ok {
				ng.claims = append(ng.claims, g.claims[c])
				nc = int32(len(ng.claims) - 1)
				claimOf[c] = nc
			}
			just = append(just, nc)
		}
		ng.union(mapped[n], mapped[r], ng.just(just...))
	}
	ng.rebuild()
	ng.pending = ng.pending[:0]
	for _, p := range g.pending {
		if keep[p] {
			ng.pending = append(ng.pending, mapped[p])
		}
	}
	for _, m := range [2]map[int]int32{e.classOf, e.termClass} {
		for k, c := range m {
			m[k] = class(c)
		}
	}
	for _, m := range [2]map[int]int32{e.origNode, e.termNode} {
		for k, n := range m {
			m[k] = mapped[n]
		}
	}
	names := make(map[int32][]int, len(e.origName))
	for c, regs := range e.origName {
		k := class(c)
		names[k] = append(names[k], regs...)
	}
	e.origName = names
	return ng
}

// liveLeaves lists the leaf nodes of g that fn's own e-graph build
// creates. A merged e-graph also holds the leaves of earlier versions of
// fn; their registers need not be defined where a class is placed, so
// extraction never chooses them.
func liveLeaves(e *elaborator) []bool {
	live := make([]bool, len(e.g.nodes))
	n := instCount(e.fn)
	var small [64]bool
	seen := small[:min(n, len(small))]
	if n > len(small) {
		seen = make([]bool, n)
	}
	var sparse map[int]bool
	mark := func(reg int) bool {
		if uint(reg) < uint(len(seen)) {
			prior := seen[reg]
			seen[reg] = true
			return prior
		}
		if sparse == nil {
			sparse = make(map[int]bool)
		}
		prior := sparse[reg]
		sparse[reg] = true
		return prior
	}
	leaf := func(reg int) {
		if id, ok := e.g.hash[nodeKey(&egNode{kind: egLeaf, imm: uint64(reg)})]; ok {
			live[id] = true
		}
	}
	// Like build, turn first uses of unknown registers and definitions
	// kept in the skeleton into leaves. Other definitions only mark the
	// register as known; their values come from an expression class.
	use := func(v Value) {
		if v.Kind == VReg && !mark(v.ID) {
			leaf(v.ID)
		}
	}
	for _, bi := range e.cfg.rpo {
		b := &e.fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Dst.Kind != VReg {
				continue
			}
			switch {
			case isCopy(inst):
				use(inst.A)
			case inst.Op == OpSelect:
				use(inst.A)
				if inst.Cmp != CondNZ {
					use(inst.B)
				}
				use(inst.C)
				use(inst.D)
			case floating(inst):
				use(inst.A)
				use(inst.B)
			default:
				leaf(inst.Dst.ID)
			}
			mark(inst.Dst.ID)
		}
	}
	// build handles comparisons only after visiting the instructions.
	for _, bi := range e.cfg.rpo {
		t := &e.fn.Blocks[bi].Term
		if t.Kind == TermIf {
			use(t.A)
			if t.Cmp != CondNZ {
				use(t.B)
			}
		}
	}
	return live
}
