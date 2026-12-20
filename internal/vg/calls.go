package vg

import "math/bits"

// Call rules. The builder models a call by its callee's summary (the
// backend's call summaries, A10: a call does what its row and its writes
// to its parameters' blocks say, and nothing else):
//
//   - "call" (world, none×4, arguments…; Text = callee) with Imm bit 63
//     set writes at most the blocks its arguments j point into for the
//     bits j of Imm below 62, and with Imm 0 may write anything; bit 62
//     marks a total callee, which always returns and performs nothing but
//     allocating (and accessing the blocks it allocates) and writing
//     those blocks (totalCall); a summarized call's operand 1 is then a
//     constant whose bit j marks argument j as one the callee may retain
//     beyond the call (store, return, hand to other code), and arguments
//     from 62 on are retained: an argument it does not retain does not
//     unseal its block (sealedBlock);
//   - "callv" (arguments…; Text = callee) is the result of a callee that
//     always returns and writes, allocates and performs nothing: a value
//     of its arguments, a pure node;
//   - "callr" (world, arguments…; Text = callee) is such a callee's result
//     when it reads memory: like a load, it reads the world and leaves it
//     unchanged.

// summarized reports whether e is a call effect whose Imm lists the
// parameters it may write.
func summarized(e *Node) bool {
	return e.Op == "call" && e.Imm>>63 != 0 && len(e.Kids) >= 5
}

// callWrites returns the arguments whose blocks summarized call e may
// write: bit j for its argument j, operand 5 + j.
func callWrites(e *Node) uint64 { return e.Imm &^ (1<<63 | 1<<62) }

// totalCall reports whether e is a summarized call of a total callee
// that writes no block it did not allocate: when its result is unused,
// the world after it equals the world before it but for blocks nothing
// points into (erase.go).
func totalCall(e *Node) bool {
	return summarized(e) && e.Imm&(1<<62) != 0 && callWrites(e) == 0
}

// passesCall reports whether a load of the word la reads the same after
// the call effect e as before it: e is summarized and every block it may
// write, an argument's, is distinct from la's (distinctBlocks). A call
// that writes nothing passes every load; it may leave abnormally, and
// then the load never runs.
func (p *prover) passesCall(members *classMembers, la wordAddr, e *Node) bool {
	if !summarized(e) {
		return false
	}
	for w := callWrites(e); w != 0; w &= w - 1 {
		j := 5 + bits.TrailingZeros64(w)
		if j >= len(e.Kids) || !p.distinctBlocks(members, la.base, p.find(e.Kids[j])) {
			return false
		}
	}
	return true
}

// keepsMemory reports whether the effect e leaves every word of memory as
// it was when it returns: a checked operation or division (memoryNeutral)
// or a summarized call that writes nothing.
func keepsMemory(e *Node) bool {
	return memoryNeutral(e) || summarized(e) && callWrites(e) == 0
}

// forwardRead rewrites the read callr(w, args…) as forwardLoad,
// distributeLoad and loadOverMu rewrite a load: over an effect that keeps
// memory (keepsMemory) or stores into a sealed block (whose address no
// cell and no argument of a read or retaining call holds, so the callee
// cannot reach it) it reads the
// world before; over a world choice it is the choice of the reads of each
// world; over a world stream mu_d(w₀, w′) with arguments invariant in the
// depth-d loop it is the stream mu_d(callr(w₀, args…), callr(w′, args…)),
// and over the world eta_d(c, w) a depth-d loop leaves it is
// eta_d(c, callr(w, args…)) (loadOverEta).
// A call's result is a function of its operands, so it commutes with a
// choice among worlds and follows a stream iteration by iteration.
func (p *prover) forwardRead(id int32, members *classMembers, variant func(uint64, int32) bool) bool {
	nd := &p.nodes[id]
	k := nd.Kids
	if len(k) == 0 {
		return false
	}
	text := nd.Text
	with := func(w int32) (int32, bool) {
		var buf [8]int32
		kids := append(buf[:0], k...)
		kids[0] = w
		return p.addNode("callr", 0, text, kids)
	}
	if w0, ok := p.memberWith(members, k[0], func(m int32) bool {
		mn := &p.nodes[m]
		if mn.Op != "proj" || mn.Imm != 1 || len(mn.Kids) != 1 {
			return false
		}
		e := &p.nodes[mn.Kids[0]]
		if keepsMemory(e) {
			return true
		}
		return e.Op == "store" && len(e.Kids) >= 4 && p.sealedBlock(members, e.Kids[1])
	}, func(m int32) int32 { return p.nodes[p.nodes[m].Kids[0]].Kids[0] }); ok {
		r, ok := with(w0)
		return ok && p.union(id, r)
	}
	if g, ok := p.memberWith(members, k[0], func(m int32) bool {
		g := &p.nodes[m]
		return g.Op == "gamma" && g.Text == "w" && len(g.Kids) == 3
	}, func(m int32) int32 { return m }); ok {
		gk := p.nodes[g].Kids
		x, ok1 := with(gk[1])
		y, ok2 := with(gk[2])
		if !ok1 || !ok2 {
			return false
		}
		r, ok := p.addNode("gamma", 0, "", []int32{gk[0], x, y})
		return ok && p.union(id, r)
	}
	if e, ok := p.memberWith(members, k[0], func(m int32) bool {
		g := &p.nodes[m]
		return g.Op == "eta" && g.Text == "w" && len(g.Kids) == 2
	}, func(m int32) int32 { return m }); ok {
		d, ek := p.nodes[e].Imm, p.nodes[e].Kids
		for _, a := range k[1:] {
			if variant(d, a) {
				return false
			}
		}
		inner, ok := with(ek[1])
		if !ok {
			return false
		}
		r, ok := p.addNode("eta", d, "", []int32{ek[0], inner})
		return ok && p.union(id, r)
	}
	mu, ok := p.memberWith(members, k[0], func(m int32) bool {
		g := &p.nodes[m]
		return g.Op == "mu" && g.Text == "w" && len(g.Kids) == 2
	}, func(m int32) int32 { return m })
	if !ok {
		return false
	}
	d := p.nodes[mu].Imm
	for _, a := range k[1:] {
		if variant(d, a) {
			return false
		}
	}
	mk := p.nodes[mu].Kids
	first, ok1 := with(mk[0])
	next, ok2 := with(mk[1])
	if !ok1 || !ok2 {
		return false
	}
	r, ok := p.addNode("mu", d, "", []int32{first, next})
	return ok && p.union(id, r)
}

// etaCall rewrites eta(d; c, callv(args…)) into callv(eta(d; c, a)…) and
// eta(d; c, callr(w, args…)) into callr(eta(d; c, w), eta(d; c, a)…): a
// call's result is a function of its operands, so its value at the
// exiting iteration is the call of that iteration's operands (as etaLoad
// for a load). The world's eta keeps termination observable.
func (p *prover) etaCall(id int32, d uint64, c, v int32, members *classMembers) bool {
	m, ok := p.member(members, v, "callv", -1, func(*Node) bool { return true })
	if r, okr := p.member(members, v, "callr", -1, func(n *Node) bool { return len(n.Kids) > 0 }); okr && (!ok || r < m) {
		m, ok = r, true
	}
	if !ok {
		return false
	}
	nd := &p.nodes[m]
	op, text := nd.Op, nd.Text
	var buf [8]int32
	kids := append(buf[:0], nd.Kids...)
	for j, x := range kids {
		w := ""
		if op == "callr" && j == 0 {
			w = "w"
		}
		e, ok := p.addNode("eta", d, w, []int32{c, x})
		if !ok {
			return false
		}
		kids[j] = e
	}
	r, ok := p.addNode(op, 0, text, kids)
	return ok && p.union(id, r)
}
