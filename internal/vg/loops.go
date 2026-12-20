package vg

import (
	"slices"

	"hilang/internal/bv"
)

// Loop rules: sound rewrites of mu and eta that make a loop meet the same
// computation split into two loops (strip mining) or with its iterations
// partly unfolded. Every rule adds the rewritten node and unions it with
// the original.
//
//   - Counted exit: a counter k = mu(d; 0, k + 1) leaves at the first
//     iteration where k ≥u E (E invariant), so eta(d; ¬((k ⊕ 2⁶³) <
//     (E ⊕ 2⁶³)), k) = E: k reaches E before any larger value, since it
//     counts up from 0 ≤u E.
//   - Exit assumptions: eta(d; c, v) is v at an iteration where c holds,
//     so eta(d; c, c) = 1, and a conjunction with ¬c, or ¬c itself, is 0
//     there. Like the invariant-eta rule, it treats a value eta as
//     defined; termination stays observable on the world etas.
//   - Eta distribution: eta(d; c, f(x, y)) with x invariant in loop d and f
//     pure is f(x, eta(d; c, y)) (likewise for y): eta selects one
//     iteration, at which x has its only value.
//   - Fold split: an accumulator a = mu(d; x, a ⊕ g) whose increment g does
//     not depend on a, with ⊕ associative and commutative with identity
//     ε, is x ⊕ a′ for a′ = mu(d; ε, a′ ⊕ g): by induction, x ⊕ ε = x and
//     (x ⊕ a′ₜ) ⊕ gₜ = x ⊕ (a′ₜ ⊕ gₜ).
//   - Bounded index: k <u E implies k <s N whenever E = 0 or 0 ≤s E ≤s N
//     (then 0 ≤ k < E ≤ N), a fact about E and N alone that the BDD
//     decides with k left out; so k <u E ∧ k <s N is k <u E, and
//     k <u E ∧ ¬(k <s N) is 0. A strip-mined loop's exit test needs it,
//     and the BDD of the whole test over k, E and N is too large.
//     Disjunction with 0 and conjunction with 0 fold alike.
//   - Termination: a world eta(d; c, w) whose world w is invariant in
//     loop d is w when the loop terminates: some disjunct of c is a test
//     of a counter k = mu(d; i, k ± 1) against an invariant bound that k
//     reaches without wrapping (k ≥ B counting up, k ≤ B counting down,
//     k = B either way, or a strict test against a constant bound k can
//     pass).
//   - Unfolding: when simulating the mus the exit test of eta(d; c, v)
//     reads shows the loop leaving at an iteration below unfoldLimit, the
//     eta is v at the first iteration (σ(v)) if the loop leaves then, else
//     the eta of the loop shifted by one iteration: every mu m = mu(d; i, n)
//     becomes m′ = mu(d; σ(n), τ(n)), τ renaming the mus to their shifted
//     copies. A loop with a constant trip count thus unfolds into its
//     straight-line iterations, which a fully peeled (unrolled) loop
//     meets. Loops with nested loops do not unfold, and the shifted copy
//     of a loop is shared by all its etas.
//   - Rotation: eta(d; c, v) = gamma(σc, σv, eta(d; νc, νv)), ν reading
//     each mu of loop d at the next iteration (induction.go): the loop
//     leaves at its first iteration with σv when σc holds, and else at
//     the first iteration t at which cₜ₊₁ holds, with vₜ₊₁ (equally when
//     it never leaves). A rotated loop (llc's: the exit test after the
//     body, the first test hoisted into a guard) reads the next values
//     its body computes, so it meets the rotated eta. The rule rewrites
//     the etas of the input graph only, once σc is in a class of the
//     graph before the round and νc is the exit test of another eta of
//     the input graph leaving a loop at depth d (the other program tests
//     both: its guard, and its loop's exit after the body): it does not
//     rotate its own result, nor a loop no rotated loop meets, whose
//     gamma would only feed the gamma rules.

// foldIdentity is the identity of an associative, commutative fold
// operation.
func foldIdentity(op string) (uint64, bool) {
	switch op {
	case "add", "xor", "or":
		return 0, true
	case "mul":
		return 1, true
	case "and":
		return ^uint64(0), true
	}
	return 0, false
}

// loops applies the loop rules to the first n nodes.
func (p *prover) loops(n int32, members *classMembers, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool) bool {
	changed := false
	// Index the members the rules look for by operation and class, in
	// node order: the members of class c applying op k are
	// byOp.nodes[start[c·opKinds+k] : start[c·opKinds+k+1]].
	ix := &p.byOp
	ix.start = slices.Grow(ix.start[:0], int(n)*opKinds+1)[:int(n)*opKinds+1]
	clear(ix.start)
	total := int32(0)
	for i := range n {
		if k := opKind(p.nodes[i].Op); k >= 0 {
			ix.start[int(p.find(i))*opKinds+k]++
			total++
		}
	}
	sum := int32(0)
	for i, c := range ix.start {
		sum += c
		ix.start[i] = sum
	}
	ix.nodes = slices.Grow(ix.nodes[:0], int(total))[:total]
	p.flipOf = slices.Grow(p.flipOf[:0], int(n))[:n]
	clear(p.flipOf)
	if p.steps == nil {
		p.steps = make(map[stepKey]int8)
		p.terminated = make(map[stepKey]bool)
	}
	clear(p.steps)
	clear(p.terminated)
	if p.exitValues == nil {
		p.exitValues = make(map[[2]int32]exitValue)
	}
	clear(p.exitValues)
	if p.distributed == nil {
		p.distributed = make(map[stepKey]int32)
	}
	clear(p.distributed)
	p.exitTestsOK = false
	p.negations.reset(n)
	for i := n - 1; i >= 0; i-- {
		k := opKind(p.nodes[i].Op)
		if k < 0 {
			continue
		}
		root := p.find(i)
		key := int(root)*opKinds + k
		ix.start[key]--
		ix.nodes[ix.start[key]] = i
		// x ⊕ 2⁶³ classes, for the unsigned comparisons: the first such
		// member in node order names x.
		if kids := p.nodes[i].Kids; k == opKind("xor") && len(kids) == 2 && isConst(constOf, kids[1], 1<<63) {
			p.flipOf[root] = kids[0] + 1
		}
	}
	for i := range n {
		nd := p.nodes[i]
		if len(nd.Kids) != 2 {
			continue
		}
		if nd.Op == "eta" {
			changed = p.unfold(i, nd.Imm, nd.Text, nd.Kids[0], nd.Kids[1], constOf, variant) || changed
			changed = p.rotate(i, n, nd.Imm, nd.Text, nd.Kids[0], nd.Kids[1], members, variant) || changed
			if nd.Text == "w" {
				if w, ok := p.invariantMember(members, nd.Imm, nd.Kids[1], variant); ok && p.terminates(nd.Imm, nd.Kids[0], constOf, variant) {
					changed = p.union(i, w) || changed
				}
			}
		}
		if nd.Text == "w" {
			continue
		}
		switch nd.Op {
		case "and", "or":
			changed = p.boundedIndex(i, nd.Op, nd.Kids[0], nd.Kids[1], members, constOf) || changed
		case "eta":
			changed = p.countedExit(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, constOf, variant) || changed
			changed = p.etaAssume(i, nd.Kids[0], nd.Kids[1]) || changed
			changed = p.etaDistribute(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, variant) || changed
			changed = p.etaLoad(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, variant) || changed
			changed = p.etaCall(i, nd.Imm, nd.Kids[0], nd.Kids[1], members) || changed
			changed = p.etaBoolean(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, constOf) || changed
		case "mu":
			changed = p.foldSplit(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, constOf) || changed
		}
	}
	changed = p.knownBits(n, members) || changed
	changed = p.equalArms(n) || changed
	changed = p.xorCancel(n, members) || changed
	changed = p.shiftCounts(n) || changed
	changed = p.masks(n, members) || changed
	return p.introduceMus(n, members, variant) || changed
}

// invariantMember returns a member of class x invariant in loop d.
func (p *prover) invariantMember(members *classMembers, d uint64, x int32, variant func(uint64, int32) bool) (int32, bool) {
	return p.memberWith(members, x, func(m int32) bool { return !variant(d, m) }, func(m int32) int32 { return m })
}

// terminates reports whether the exit test c of loop d holds at some
// iteration: a disjunct of c (over the full cycle-guarded or-DAG) is a
// counter test that cannot be passed over (see the termination rule).
// The world etas of a loop share its exit test, so the answer is decided
// once per round for each (loop, test class): a later union in the round
// that would decide it waits for the next round.
func (p *prover) terminates(d uint64, c int32, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool) bool {
	key := stepKey{d, p.find(c)}
	if ok, done := p.terminated[key]; done {
		return ok
	}
	ok := p.terminatesFrom(d, c, constOf, variant, map[int32]bool{}, map[int32]bool{})
	p.terminated[key] = ok
	return ok
}

// terminatesFrom searches the or-DAG in O(|classes|) using failed + visiting.
func (p *prover) terminatesFrom(d uint64, c int32, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool, failed, visiting map[int32]bool) bool {
	root := p.find(c)
	if failed[root] || visiting[root] {
		return false
	}
	visiting[root] = true
	ok := p.terminatesAt(d, c, constOf, variant, failed, visiting)
	delete(visiting, root)
	if ok {
		return true
	}
	failed[root] = true
	return false
}

// terminatesAt is one step of terminatesFrom.
func (p *prover) terminatesAt(d uint64, c int32, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool, failed, visiting map[int32]bool) bool {
	if _, ok := p.member(nil, c, "or", 2, func(o *Node) bool {
		return p.terminatesFrom(d, o.Kids[0], constOf, variant, failed, visiting) || p.terminatesFrom(d, o.Kids[1], constOf, variant, failed, visiting)
	}); ok {
		return true
	}
	const minInt, maxInt = uint64(1) << 63, uint64(1)<<63 - 1
	invariant := func(b int32) bool { return !variant(d, b) }
	bound := func(b int32, never uint64) bool {
		v, ok := constOf(b)
		return ok && v != never
	}
	// exit k < B (strict) or k ≥ B (negated), and the mirrored tests.
	lt := func(n *Node, negated bool) bool {
		k, b := n.Kids[0], n.Kids[1]
		if negated {
			// ¬(k < B): k ≥ B, reached counting up; ¬(B < k): k ≤ B,
			// reached counting down.
			return invariant(b) && p.counterStep(d, k) == 1 || invariant(k) && p.counterStep(d, b) == -1
		}
		// k < B counting down passes no bound but MIN; B < k counting up
		// none but MAX.
		return bound(b, minInt) && p.counterStep(d, k) == -1 || bound(k, maxInt) && p.counterStep(d, b) == 1
	}
	if _, ok := p.member(nil, c, "xor", 2, func(x *Node) bool {
		if !isConst(constOf, x.Kids[1], 1) {
			return false
		}
		_, ok := p.member(nil, x.Kids[0], "setlt", 2, func(n *Node) bool { return lt(n, true) })
		return ok
	}); ok {
		return true
	}
	if _, ok := p.member(nil, c, "setlt", 2, func(n *Node) bool { return lt(n, false) }); ok {
		return true
	}
	// k = B: a counter by ±1 meets every value.
	_, ok := p.member(nil, c, "seteq", 2, func(n *Node) bool {
		return invariant(n.Kids[1]) && p.counterStep(d, n.Kids[0]) != 0 || invariant(n.Kids[0]) && p.counterStep(d, n.Kids[1]) != 0
	})
	return ok
}

// stepKey names a counterStep or terminates question: loop d, class
// root k.
type stepKey struct {
	d uint64
	k int32
}

// counterStep is s when class k holds a counter mu(d; i, k + s) of loop
// d with s = ±1, else 0. The answer depends on the round's member index
// and the classes; it is decided once per round for each (loop, class
// root), a union later in the round taking effect in the next.
func (p *prover) counterStep(d uint64, k int32) int {
	key := stepKey{d, p.find(k)}
	if step, ok := p.steps[key]; ok {
		return int(step)
	}
	step := 0
	p.member(nil, k, "mu", 2, func(m *Node) bool {
		if m.Imm != d || m.Text == "w" {
			return false
		}
		next := m.Kids[1]
		if _, ok := p.member(nil, next, "add", 2, func(a *Node) bool {
			for j, x := range a.Kids {
				if p.find(x) != p.find(k) {
					continue
				}
				v, ok := p.constOfClass(a.Kids[1-j])
				if ok && (v == 1 || v == ^uint64(0)) {
					step = 1
					if v != 1 {
						step = -1
					}
					return true
				}
			}
			return false
		}); ok {
			return true
		}
		_, ok := p.member(nil, next, "sub", 2, func(a *Node) bool {
			v, ok := p.constOfClass(a.Kids[1])
			if p.find(a.Kids[0]) == p.find(k) && ok && v == 1 {
				step = -1
				return true
			}
			return false
		})
		return ok
	})
	p.steps[key] = int8(step)
	return step
}

// constOfClass is the constant of class x in this round's snapshot.
func (p *prover) constOfClass(x int32) (uint64, bool) {
	return p.konst.at(p.find(x))
}

// opIndex lists the members of each class (at the start of the round)
// applying each opKind, in node order.
type opIndex struct {
	start []int32 // by class·opKinds + kind; one past the end is the total
	nodes []int32
}

// opKinds counts the operations opIndex indexes.
const opKinds = 10

// opKind numbers the operations opIndex indexes, or -1.
func opKind(op string) int {
	switch op {
	case "xor":
		return 0
	case "and":
		return 1
	case "or":
		return 2
	case "setlt":
		return 3
	case "seteq":
		return 4
	case "mu":
		return 5
	case "add":
		return 6
	case "sub":
		return 7
	case "callv":
		return 8
	case "callr":
		return 9
	}
	return -1
}

// member finds the lowest member of class c (at the start of the round)
// with operation op (indexed by loops) and arity kids (any for kids < 0)
// satisfying ok.
func (p *prover) member(_ *classMembers, c int32, op string, kids int, ok func(*Node) bool) (int32, bool) {
	k := opKind(op)
	key := int(p.find(c))*opKinds + k
	if k < 0 || key+1 >= len(p.byOp.start) {
		return 0, false
	}
	for _, m := range p.byOp.nodes[p.byOp.start[key]:p.byOp.start[key+1]] {
		if nd := &p.nodes[m]; (kids < 0 || len(nd.Kids) == kids) && ok(nd) {
			return m, true
		}
	}
	return 0, false
}

// flip returns x when class c (at the start of the round) holds x ⊕ 2⁶³:
// a member's x, or for a constant v the constant v ⊕ 2⁶³ (a builder folds
// the flip of a constant bound).
func (p *prover) flip(c int32) (int32, bool) {
	r := p.find(c)
	if int(r) < len(p.flipOf) && p.flipOf[r] != 0 {
		return p.flipOf[r] - 1, true
	}
	if v, ok := p.konst.at(r); ok {
		return p.addNode("const", v^1<<63, "", nil)
	}
	return 0, false
}

// isConst reports whether class x is the constant v.
func isConst(constOf func(int32) (uint64, bool), x int32, v uint64) bool {
	c, ok := constOf(x)
	return ok && c == v
}

// counter reports whether class k holds a counter of loop d from 0 by 1.
func (p *prover) counter(members *classMembers, k int32, d uint64, constOf func(int32) (uint64, bool)) bool {
	_, ok := p.member(members, k, "mu", 2, func(m *Node) bool {
		if m.Imm != d || m.Text == "w" || !isConst(constOf, m.Kids[0], 0) {
			return false
		}
		_, ok := p.member(members, m.Kids[1], "add", 2, func(a *Node) bool {
			return p.find(a.Kids[0]) == p.find(k) && isConst(constOf, a.Kids[1], 1) ||
				p.find(a.Kids[1]) == p.find(k) && isConst(constOf, a.Kids[0], 1)
		})
		return ok
	})
	return ok
}

// countedExit applies the counted-exit rule to eta(d; c, k).
func (p *prover) countedExit(id int32, d uint64, c, k int32, members *classMembers, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool) bool {
	const sign = uint64(1) << 63
	// Few etas leave with a counter: test it before searching the exit
	// test for its bound.
	if !p.counter(members, k, d, constOf) {
		return false
	}
	bound := int32(-1)
	p.member(members, c, "xor", 2, func(not *Node) bool {
		if !isConst(constOf, not.Kids[1], 1) {
			return false
		}
		_, ok := p.member(members, not.Kids[0], "setlt", 2, func(lt *Node) bool {
			if variant(d, lt.Kids[1]) {
				return false
			}
			_, ok := p.member(members, lt.Kids[0], "xor", 2, func(x *Node) bool {
				return p.find(x.Kids[0]) == p.find(k) && isConst(constOf, x.Kids[1], sign)
			})
			if ok {
				bound = lt.Kids[1]
			}
			return ok
		})
		return ok
	})
	if bound < 0 {
		return false
	}
	// E itself when the bound is written E ⊕ 2⁶³.
	if flipped, ok := p.member(members, bound, "xor", 2, func(x *Node) bool { return isConst(constOf, x.Kids[1], sign) }); ok {
		return p.union(id, p.nodes[flipped].Kids[0])
	}
	s, ok := p.addNode("const", sign, "", nil)
	if !ok {
		return false
	}
	e, ok := p.addNode("xor", 0, "", []int32{bound, s})
	return ok && p.union(id, e)
}

// exitValue is an etaAssume answer for (condition root, value root):
// −1 none, else the constant; valid while the union count is at. The
// answer depends on the classes alone, and the etas of a loop share
// their condition, so it is reused across them within a round.
type exitValue struct {
	at    uint32
	value int8
}

// etaAssume applies the exit-assumption rule to eta(d; c, v).
func (p *prover) etaAssume(id, c, v int32) bool {
	key := [2]int32{p.find(c), p.find(v)}
	m, ok := p.exitValues[key]
	if !ok || m.at != p.unions {
		m = exitValue{p.unions, p.exitAssumption(key[0], key[1])}
		p.exitValues[key] = m
	}
	if m.value < 0 {
		return false
	}
	k, ok := p.addNode("const", uint64(m.value), "", nil)
	return ok && p.union(id, k)
}

// exitAssumption is the value v has at the exit of a loop leaving on c:
// 1 when v is c, 0 when v is ¬c or a conjunction with ¬c, −1 unknown; c
// and v are roots. A class x holds ¬y when y is among x's negation
// partners (negates), so each conjunction is tested by lookups, not by
// scanning the members of c or of its operands.
func (p *prover) exitAssumption(c, v int32) int8 {
	switch {
	case c == v:
		return 1
	case p.negates(v, c) || p.negates(c, v):
		return 0
	}
	if _, ok := p.member(nil, v, "and", 2, func(n *Node) bool {
		a, b := p.find(n.Kids[0]), p.find(n.Kids[1])
		return p.negates(c, a) || p.negates(c, b) || p.negates(a, c) || p.negates(b, c)
	}); ok {
		return 0
	}
	return -1
}

// negationIndex memoizes, per class root of the loop rules' member index
// (opIndex), the sorted roots y of its members y ⊕ 1: spans of arena,
// valid while at equals the union count plus one (they depend on the
// classes only), the arena while epoch does.
type negationIndex struct {
	at    []uint32
	spans [][2]int32
	arena []int32
	epoch uint32
}

// reset sizes the index for the n classes of a round, every entry stale.
func (x *negationIndex) reset(n int32) {
	x.at = resized(x.at, 0, int(n))
	x.spans = slices.Grow(x.spans[:0], int(n))[:n]
	x.arena, x.epoch = x.arena[:0], 0
}

// negates reports whether root x holds y ⊕ 1 for root y.
func (p *prover) negates(x, y int32) bool {
	_, ok := slices.BinarySearch(p.negationPartners(x), y)
	return ok
}

// negationPartners lists the roots y of the members y ⊕ 1 of root x,
// sorted; the slice is valid until the next union.
func (p *prover) negationPartners(x int32) []int32 {
	ix := &p.negations
	if int(x) >= len(ix.at) {
		return nil // a class of this round's nodes: no indexed members
	}
	epoch := p.unions + 1
	if ix.at[x] == epoch {
		s := ix.spans[x]
		return ix.arena[s[0]:s[1]:s[1]]
	}
	if ix.epoch != epoch {
		// Every span of an earlier epoch is stale.
		ix.arena, ix.epoch = ix.arena[:0], epoch
	}
	lo := len(ix.arena)
	p.member(nil, x, "xor", 2, func(n *Node) bool {
		if k, ok := p.konst.at(p.find(n.Kids[1])); ok && k == 1 {
			ix.arena = append(ix.arena, p.find(n.Kids[0]))
		}
		return false
	})
	ps := ix.arena[lo:]
	slices.Sort(ps)
	hi := lo + len(slices.Compact(ps))
	ix.arena = ix.arena[:hi]
	ix.at[x], ix.spans[x] = epoch, [2]int32{int32(lo), int32(hi)}
	return ix.arena[lo:hi:hi]
}

// etaBoolean distributes the value eta(d; c, v) over a conjunction,
// disjunction or negation (⊕ 1) that is a member of v's class: eta
// selects one iteration, at which the operation applies to the
// operands' values (the constant 1 is the same at every iteration).
// Exit conditions then meet as propositions over the etas of their
// tests.
func (p *prover) etaBoolean(id int32, d uint64, c, v int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	for _, op := range [...]string{"and", "or", "xor"} {
		m, ok := p.member(members, v, op, 2, func(nd *Node) bool {
			return op != "xor" || isConst(constOf, nd.Kids[1], 1)
		})
		if !ok {
			continue
		}
		nd := p.nodes[m]
		x, ok := p.addNode("eta", d, "", []int32{c, nd.Kids[0]})
		if !ok {
			return false
		}
		y := nd.Kids[1]
		if op != "xor" {
			if y, ok = p.addNode("eta", d, "", []int32{c, y}); !ok {
				return false
			}
		}
		e, ok := p.addNode(op, 0, "", []int32{x, y})
		return ok && p.union(id, e)
	}
	return false
}

// etaDistribute applies the eta-distribution rule to eta(d; c, v).
func (p *prover) etaDistribute(id int32, d uint64, c, v int32, members *classMembers, variant func(uint64, int32) bool) bool {
	m, ok := p.distributable(d, v, members, variant)
	if !ok {
		return false
	}
	nd := &p.nodes[m]
	op, inv, varying := nd.Op, nd.Kids[0], nd.Kids[1]
	invariantFirst := !variant(d, inv)
	if !invariantFirst {
		inv, varying = varying, inv
	}
	e, ok := p.addNode("eta", d, "", []int32{c, varying})
	if !ok {
		return false
	}
	kids := []int32{inv, e}
	if !invariantFirst {
		kids = []int32{e, inv}
	}
	r, ok := p.addNode(op, 0, "", kids)
	return ok && p.union(id, r)
}

// distributable is the lowest member of class v (at the start of the
// round) applying a pure binary operation to one operand invariant in
// loop d and one varying in it. It depends on the snapshot, the round's
// variance and v's root only, and the etas of a loop share values, so
// it is decided once per round for each (loop, root).
func (p *prover) distributable(d uint64, v int32, members *classMembers, variant func(uint64, int32) bool) (int32, bool) {
	key := stepKey{d, p.find(v)}
	if m, ok := p.distributed[key]; ok {
		return m, m >= 0
	}
	m, ok := p.memberWith(members, v, func(m int32) bool {
		nd := &p.nodes[m]
		return len(nd.Kids) == 2 && pureNode(nd.Op, 2) && variant(d, nd.Kids[0]) != variant(d, nd.Kids[1])
	}, func(m int32) int32 { return m })
	if !ok {
		m = -1
	}
	p.distributed[key] = m
	return m, ok
}

// etaLoad rewrites eta(d; c, load(w, b, i)) into load(eta(d; c, w),
// eta(d; c, b), i) for a loop-invariant index i: a load is a function of
// its operands, so the load at the exiting iteration reads that
// iteration's world and base. The world's eta keeps termination
// observable; a load after a loop so meets the load in its last
// iteration that it repeats.
func (p *prover) etaLoad(id int32, d uint64, c, v int32, members *classMembers, variant func(uint64, int32) bool) bool {
	l, ok := p.memberWith(members, v, func(m int32) bool {
		nd := &p.nodes[m]
		return nd.Op == "load" && len(nd.Kids) == 3 && !variant(d, nd.Kids[2])
	}, func(m int32) int32 { return m })
	if !ok {
		return false
	}
	k := p.nodes[l].Kids
	imm, text := p.nodes[l].Imm, p.nodes[l].Text
	w, ok1 := p.addNode("eta", d, "w", []int32{c, k[0]})
	b, ok2 := p.addNode("eta", d, "", []int32{c, k[1]})
	if !ok1 || !ok2 {
		return false
	}
	r, ok := p.addNode("load", imm, text, []int32{w, b, k[2]})
	return ok && p.union(id, r)
}

// loadOverEta rewrites load(eta(d; c, w), b, i), a load of the world a
// depth-d loop leaves, with b and i invariant in that loop, into
// eta(d; c, load(w, b, i)): the load of the exiting iteration's world, as
// etaLoad in reverse. A load after a loop so meets the loads inside it
// (forwarded there past the effects that keep memory) and the value a
// pass carries out of the loop.
func (p *prover) loadOverEta(load int32, members *classMembers, variant func(uint64, int32) bool) bool {
	l := p.nodes[load].Kids
	e, ok := p.memberWith(members, l[0], func(m int32) bool {
		nd := &p.nodes[m]
		return nd.Op == "eta" && nd.Text == "w" && len(nd.Kids) == 2
	}, func(m int32) int32 { return m })
	if !ok {
		return false
	}
	d, k := p.nodes[e].Imm, p.nodes[e].Kids
	if variant(d, l[1]) || variant(d, l[2]) {
		return false
	}
	inner, ok := p.addNode("load", p.nodes[load].Imm, p.nodes[load].Text, []int32{k[1], l[1], l[2]})
	if !ok {
		return false
	}
	r, ok := p.addNode("eta", d, "", []int32{k[0], inner})
	return ok && p.union(load, r)
}

// foldSplit applies the fold-split rule to a = mu(d; x, next).
func (p *prover) foldSplit(id int32, d uint64, x, next int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	if p.folded[id] {
		return false
	}
	var op string
	var g int32
	if _, ok := p.memberWith(members, next, func(m int32) bool {
		nd := &p.nodes[m]
		identity, ok := foldIdentity(nd.Op)
		if !ok || len(nd.Kids) != 2 || isConst(constOf, x, identity) {
			return false
		}
		switch a := p.find(id); {
		case p.find(nd.Kids[0]) == a:
			g = nd.Kids[1]
		case p.find(nd.Kids[1]) == a:
			g = nd.Kids[0]
		default:
			return false
		}
		op = nd.Op
		return !p.reaches(g, id)
	}, func(m int32) int32 { return m }); !ok {
		return false
	}
	if p.folded == nil {
		p.folded = map[int32]bool{}
	}
	p.folded[id] = true
	identity, _ := foldIdentity(op)
	eps, ok := p.addNode("const", identity, "", nil)
	if !ok {
		return false
	}
	fold, ok := p.addCyclic(Node{Op: "mu", Imm: d})
	if !ok {
		return false
	}
	step, ok := p.addNode(op, 0, "", []int32{fold, g})
	if !ok {
		return false
	}
	p.nodes[fold].Kids = []int32{eps, step}
	r, ok := p.addNode(op, 0, "", []int32{x, fold})
	return ok && p.union(id, r)
}

// reaches reports whether a node of class target is reachable from node
// from through operands.
func (p *prover) reaches(from, target int32) bool {
	t := p.find(target)
	if len(p.reachMark) < len(p.nodes) {
		p.reachMark = slices.Grow(p.reachMark, len(p.nodes)-len(p.reachMark))[:len(p.nodes)]
	}
	p.reachStamp++
	if p.reachStamp == 0 {
		clear(p.reachMark)
		p.reachStamp = 1
	}
	stack := append(p.reachStack[:0], from)
	defer func() { p.reachStack = stack[:0] }()
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if p.find(x) == t {
			return true
		}
		if p.reachMark[x] == p.reachStamp {
			continue
		}
		p.reachMark[x] = p.reachStamp
		stack = append(stack, p.nodes[x].Kids...)
	}
	return false
}

// addCyclic adds a node outside the hash-consing index, whose operands
// the caller sets once the nodes closing its cycle exist.
func (p *prover) addCyclic(n Node) (int32, bool) {
	if len(p.nodes) >= p.budget {
		return 0, false
	}
	id := int32(len(p.nodes))
	p.nodes = append(p.nodes, n)
	p.headerHashes = append(p.headerHashes, nodeHeaderHash(&n))
	p.parent = append(p.parent, id)
	p.chain = append(p.chain, 0)
	return id, true
}

// boundedIndex applies the bounded-index rule (and the folds with 0) to
// x op y, op "and" or "or".
func (p *prover) boundedIndex(id int32, op string, x, y int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	for _, pair := range [2][2]int32{{x, y}, {y, x}} {
		a, b := pair[0], pair[1]
		if isConst(constOf, b, 0) {
			if op == "or" {
				return p.union(id, a)
			}
			return p.union(id, b)
		}
		if op != "and" {
			continue
		}
		if p.implies(a, b, members, constOf) {
			return p.union(id, a)
		}
		if not, ok := p.member(members, b, "xor", 2, func(n *Node) bool { return isConst(constOf, n.Kids[1], 1) }); ok &&
			p.implies(a, p.nodes[not].Kids[0], members, constOf) {
			z, ok := p.addNode("const", 0, "", nil)
			return ok && p.union(id, z)
		}
	}
	return false
}

// implies reports whether class a, some k <u E, implies class b, k <s N,
// by the bounded-index rule.
func (p *prover) implies(a, b int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	unsignedLess := func(x int32) (k, e int32, ok bool) {
		_, ok = p.member(members, x, "setlt", 2, func(lt *Node) bool {
			var okK, okE bool
			k, okK = p.flip(lt.Kids[0])
			e, okE = p.flip(lt.Kids[1])
			return okK && okE
		})
		return
	}
	k, e, ok := unsignedLess(a)
	if !ok {
		return false
	}
	var n int32
	if _, ok := p.member(members, b, "setlt", 2, func(lt *Node) bool {
		n = lt.Kids[1]
		return p.find(lt.Kids[0]) == p.find(k)
	}); !ok {
		return false
	}
	key := [2]int32{p.find(e), p.find(n)}
	if v, ok := p.bounded[key]; ok {
		return v
	}
	// First with N a variable: a vectorizer's bound is computed from N
	// (N rounded down, 0 when negative), and the fact then holds for any
	// N, however large N's own computation; else with N expanded too.
	v := false
	for _, opaque := range [2]bool{true, false} {
		atoms := map[int32]int{}
		memo := map[int32]*bv.Expr{}
		if opaque {
			atoms[p.find(n)] = 0
			memo[p.find(n)] = bv.Var(0)
		}
		visiting := map[int32]bool{}
		ex, nx := p.expr(e, atoms, memo, visiting, members, constOf), p.expr(n, atoms, memo, visiting, members, constOf)
		zero := bv.Const(0)
		fact := bv.Bin("or", bv.Set("eq", ex, zero),
			bv.Bin("and", bv.Set("ge", ex, zero), bv.Set("le", ex, nx)))
		if v = bv.ProveEqual(fact, bv.Const(1), fpLimit); v {
			break
		}
	}
	if p.bounded == nil {
		p.bounded = map[[2]int32]bool{}
	}
	p.bounded[key] = v
	return v
}

// exprOps are the operations expr expands.
var exprOps = map[string]bool{"add": true, "sub": true, "mul": true, "and": true, "or": true, "xor": true}

// expr converts class c to a bit-vector expression via cycle-guarded DAG
// memoization, through the first member that is a constant, a pure arithmetic
// or bitwise operation, a comparison, a shift by a constant or a value gamma;
// any other class (or cycle) is a variable numbered in atoms.
func (p *prover) expr(c int32, atoms map[int32]int, memo map[int32]*bv.Expr, visiting map[int32]bool, members *classMembers, constOf func(int32) (uint64, bool)) *bv.Expr {
	if v, ok := constOf(c); ok {
		return bv.Const(v)
	}
	r := p.find(c)
	if e, ok := memo[r]; ok {
		return e
	}
	atom := func() *bv.Expr {
		id, ok := atoms[r]
		if !ok {
			id = len(atoms)
			atoms[r] = id
		}
		return bv.Var(id)
	}
	if visiting[r] {
		return atom()
	}
	visiting[r] = true
	sub := func(x int32) *bv.Expr { return p.expr(x, atoms, memo, visiting, members, constOf) }
	var out *bv.Expr
	p.memberWith(members, c, func(m int32) bool {
		nd := &p.nodes[m]
		switch {
		case exprOps[nd.Op] && len(nd.Kids) == 2:
			out = bv.Bin(nd.Op, sub(nd.Kids[0]), sub(nd.Kids[1]))
		case (nd.Op == "setlt" || nd.Op == "seteq") && len(nd.Kids) == 2:
			out = bv.Set(nd.Op[3:], sub(nd.Kids[0]), sub(nd.Kids[1]))
		case (nd.Op == "shl" || nd.Op == "sar") && len(nd.Kids) == 2:
			amount, ok := constOf(nd.Kids[1])
			if !ok {
				return false
			}
			out = bv.Shift(nd.Op, sub(nd.Kids[0]), amount&63)
		case nd.Op == "gamma" && len(nd.Kids) == 3 && nd.Text != "w":
			out = bv.Select(sub(nd.Kids[0]), sub(nd.Kids[1]), sub(nd.Kids[2]))
		default:
			return false
		}
		return true
	}, func(m int32) int32 { return m })
	delete(visiting, r)
	if out == nil {
		out = atom()
	}
	memo[r] = out
	return out
}

// unfoldLimit bounds the iterations one loop exit unfolds into.
const unfoldLimit = 16

// unfold applies the unfolding rule to eta(d; c, v) with text w.
func (p *prover) unfold(id int32, d uint64, w string, c, v int32, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool) bool {
	if p.unfoldDone[id] {
		return false
	}
	depth := p.unfoldDepth[id]
	if depth >= unfoldLimit {
		return false
	}
	trip, ok := p.tripCount(c, d, constOf, variant, unfoldLimit-depth)
	if !ok {
		return false
	}
	if p.unfoldDone == nil {
		p.unfoldDone, p.unfoldDepth = map[int32]bool{}, map[int32]int{}
	}
	p.unfoldDone[id] = true
	// One shifted copy per loop: every eta of the loop shares it.
	memo := p.loopMemo(d)
	u := unfolding{p: p, d: d, variant: variant, first: memo.first, shifted: memo.shifted, memo: memo}
	if trip == 0 {
		x, ok := u.sigma(v)
		return ok && p.union(id, x)
	}
	sc, okC := u.tau(c)
	sv, okV := u.tau(v)
	if !okC || !okV || !u.patch() {
		return false
	}
	e, ok := p.addNode("eta", d, w, []int32{sc, sv})
	if !ok {
		return false
	}
	p.unfoldDepth[e] = depth + 1
	return p.union(id, e)
}

// rotateSteps bounds holdsNext's steps for one eta in one round.
const rotateSteps = 256

// exitShape keys the exit tests of loops at depth d by an operation (and
// text) some member of the test's class applies.
type exitShape struct {
	d      uint64
	op, tx string
}

// exitTests lists the classes of the exit tests of the input graph's
// etas by the operations their members apply (exitShape), each class
// once, at the start of the round (rotate): νc can be a test only with
// a member applying c's operation (or c's, for a test c itself reads).
func (p *prover) exitTests(members *classMembers) map[exitShape][]int32 {
	if p.exitTestsOK {
		return p.exitTestsOf
	}
	if p.exitTestsOf == nil {
		p.exitTestsOf = map[exitShape][]int32{}
	}
	clear(p.exitTestsOf)
	done := map[stepKey]bool{}
	for i := range p.graph {
		nd := &p.nodes[i]
		if nd.Op != "eta" || len(nd.Kids) != 2 {
			continue
		}
		r := p.find(nd.Kids[0])
		if done[stepKey{nd.Imm, r}] {
			continue
		}
		done[stepKey{nd.Imm, r}] = true
		for link := members.first(r); link != 0; link = members.next[link-1] {
			m := &p.nodes[link-1]
			k := exitShape{nd.Imm, m.Op, m.Text}
			if list := p.exitTestsOf[k]; len(list) == 0 || list[len(list)-1] != r {
				p.exitTestsOf[k] = append(list, r)
			}
		}
	}
	p.exitTestsOK = true
	return p.exitTestsOf
}

// rotate applies the rotation rule to eta(d; c, v) with text w, an eta
// among the first n nodes. Both tests are retried each round until they
// hold: νc is matched against the other etas' exit tests without adding
// nodes (holdsNext), and σc, built once one holds it, is memoized per
// loop, so a retry adds nothing.
func (p *prover) rotate(id, n int32, d uint64, w string, c, v int32, members *classMembers, variant func(uint64, int32) bool) bool {
	if id >= p.graph || p.rotated[id] {
		return false
	}
	memo := p.loopMemo(d)
	u := unfolding{p: p, d: d, variant: variant, first: memo.first, shifted: memo.shifted, memo: memo}
	// νc is matched against the other etas' exit tests, adding nothing
	// until the rule applies: nodes added for a loop no rotated loop
	// meets would feed the other rules.
	matched, steps := map[[2]int32]bool{}, rotateSteps
	top := &p.nodes[c]
	if !slices.ContainsFunc(p.exitTests(members)[exitShape{d, top.Op, top.Text}], func(y int32) bool {
		return p.find(y) != p.find(c) && u.holdsNext(c, y, members, matched, &steps)
	}) {
		return false
	}
	first, ok := u.sigma(c)
	if ok && p.find(first) >= n {
		return false
	}
	if p.rotated == nil {
		p.rotated = map[int32]bool{}
	}
	p.rotated[id] = true
	if !ok {
		return false
	}
	leave, ok := u.sigma(v)
	if !ok {
		return false
	}
	nc, ok := u.next(c)
	if !ok {
		return false
	}
	nv, ok := u.next(v)
	if !ok {
		return false
	}
	e, ok := p.addNode("eta", d, w, []int32{nc, nv})
	if !ok {
		return false
	}
	g, ok := p.addNode("gamma", 0, w, []int32{first, leave, e})
	return ok && p.union(id, g)
}

// tripCount is the first iteration, below limit, at which the exit test
// c of loop d holds, when c depends only on constants, values invariant
// in loop d and mus of loop d whose values every iteration determines by
// pure operations and value gammas from those: the loop is simulated.
// A value is simulated as an affine form c + Σ kᵢ·xᵢ over the invariant
// values xᵢ (affine): sums, differences and constant multiples stay
// affine, two forms with the same terms are equal exactly when their
// constants are (in 64-bit arithmetic), and every other operation needs
// constant operands. A loop advancing a pointer from an address it does
// not know to that address plus a constant (a strength-reduced counted
// loop) thus has its trip count.
func (p *prover) tripCount(c int32, d uint64, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool, limit int) (int, bool) {
	// The mus c reads, through the next values of each.
	var mus []int32
	seen := map[int32]bool{}
	var scan func(x int32) bool
	scan = func(x int32) bool {
		if _, ok := constOf(x); ok || seen[x] {
			return true
		}
		seen[x] = true
		nd := &p.nodes[x]
		switch {
		case nd.Op == "mu" && nd.Imm == d && len(nd.Kids) == 2:
			mus = append(mus, x)
			return scan(nd.Kids[0]) && scan(nd.Kids[1])
		case !variant(d, x):
			return true
		case nd.Op == "gamma" && nd.Text != "w" && len(nd.Kids) == 3,
			pureNode(nd.Op, len(nd.Kids)) && (len(nd.Kids) == 1 || len(nd.Kids) == 2):
			for _, k := range nd.Kids {
				if !scan(k) {
					return false
				}
			}
			return true
		}
		return false
	}
	if !scan(c) || len(mus) == 0 {
		return 0, false
	}
	env := map[int32]affine{}
	var eval func(x int32, memo map[int32]affine) (affine, bool)
	eval = func(x int32, memo map[int32]affine) (affine, bool) {
		if v, ok := constOf(x); ok {
			return affine{c: v}, true
		}
		if v, ok := memo[x]; ok {
			return v, true
		}
		nd := &p.nodes[x]
		var v affine
		switch {
		case nd.Op == "mu" && nd.Imm == d:
			r, ok := env[x]
			if !ok {
				return affine{}, false
			}
			v = r
		case !variant(d, x):
			// An invariant value: its affine form when its operation
			// gives one (base + 40 meets base + 8·5), else itself.
			v = affine{terms: []affineTerm{{x: p.find(x), k: 1}}}
			if (nd.Op == "add" || nd.Op == "sub" || nd.Op == "mul" || nd.Op == "shl") && len(nd.Kids) == 2 {
				a, okA := eval(nd.Kids[0], memo)
				b, okB := eval(nd.Kids[1], memo)
				if okA && okB {
					if f, ok := a.op(nd.Op, b); ok {
						v = f
					}
				}
			}
		case nd.Op == "gamma":
			cond, ok := eval(nd.Kids[0], memo)
			if !ok || len(cond.terms) > 0 {
				return affine{}, false
			}
			arm := nd.Kids[2]
			if cond.c != 0 {
				arm = nd.Kids[1]
			}
			if v, ok = eval(arm, memo); !ok {
				return affine{}, false
			}
		default:
			a, ok := eval(nd.Kids[0], memo)
			if !ok {
				return affine{}, false
			}
			b := affine{}
			if len(nd.Kids) == 2 {
				if b, ok = eval(nd.Kids[1], memo); !ok {
					return affine{}, false
				}
			}
			if v, ok = a.op(nd.Op, b); !ok {
				return affine{}, false
			}
		}
		memo[x] = v
		return v, true
	}
	// The initial values are outside the loop: no mu of loop d.
	for _, m := range mus {
		v, ok := eval(p.nodes[m].Kids[0], map[int32]affine{})
		if !ok {
			return 0, false
		}
		env[m] = v
	}
	for t := range limit {
		memo := map[int32]affine{}
		exit, ok := eval(c, memo)
		if !ok || len(exit.terms) > 0 {
			return 0, false
		}
		if exit.c != 0 {
			return t, true
		}
		next := make(map[int32]affine, len(mus))
		for _, m := range mus {
			v, ok := eval(p.nodes[m].Kids[1], memo)
			if !ok {
				return 0, false
			}
			next[m] = v
		}
		env = next
	}
	return 0, false
}

// affine is the value c + Σ k·x over its terms, which name distinct
// classes x in increasing order, each with a nonzero k.
type affine struct {
	c     uint64
	terms []affineTerm
}

type affineTerm struct {
	x int32
	k uint64
}

// scaled is a·m.
func (a affine) scaled(m uint64) affine {
	out := affine{c: a.c * m}
	for _, t := range a.terms {
		if k := t.k * m; k != 0 {
			out.terms = append(out.terms, affineTerm{t.x, k})
		}
	}
	return out
}

// plus is a + b.
func (a affine) plus(b affine) affine {
	out := affine{c: a.c + b.c}
	i, j := 0, 0
	for i < len(a.terms) || j < len(b.terms) {
		switch {
		case j == len(b.terms) || i < len(a.terms) && a.terms[i].x < b.terms[j].x:
			out.terms = append(out.terms, a.terms[i])
			i++
		case i == len(a.terms) || b.terms[j].x < a.terms[i].x:
			out.terms = append(out.terms, b.terms[j])
			j++
		default:
			if k := a.terms[i].k + b.terms[j].k; k != 0 {
				out.terms = append(out.terms, affineTerm{a.terms[i].x, k})
			}
			i, j = i+1, j+1
		}
	}
	return out
}

// op applies a pure operation to a and b (b unused by a unary one): ok
// is false when the result is not affine or not decided.
func (a affine) op(op string, b affine) (affine, bool) {
	switch {
	case op == "add":
		return a.plus(b), true
	case op == "sub":
		return a.plus(b.scaled(^uint64(0))), true
	case op == "mul" && len(b.terms) == 0:
		return a.scaled(b.c), true
	case op == "mul" && len(a.terms) == 0:
		return b.scaled(a.c), true
	case op == "shl" && len(b.terms) == 0:
		return a.scaled(1 << (b.c & 63)), true
	case op == "seteq" && slices.Equal(a.terms, b.terms):
		if a.c == b.c {
			return affine{c: 1}, true
		}
		return affine{}, true
	case len(a.terms) == 0 && len(b.terms) == 0:
		v, ok := bv.EvalOp(op, a.c, b.c)
		return affine{c: v}, ok
	}
	return affine{}, false
}

// unfoldMemo holds sigma, tau and next (induction.go) of the nodes of
// the loops at one depth, and the values given mus there.
type unfoldMemo struct {
	first, shifted, next map[int32]int32
	// introduced maps each value given a mu to that mu; pairs lists the
	// values with a mu of the other program starting where they do.
	introduced map[int32]int32
	pairs      [][2]int32
	// fresh: pairs were added since matchedAt, the union count when the
	// pairs were last tried.
	fresh     bool
	matchedAt uint32
}

// unfolding substitutes the mus of loop d: sigma by their initial
// values, tau by the loop shifted one iteration.
type unfolding struct {
	p              *prover
	d              uint64
	variant        func(uint64, int32) bool
	first, shifted map[int32]int32
	memo           *unfoldMemo
	pending        []int32 // mus whose shifted copies await their operands
}

// rebuild applies sub to the operands of x, memoized in memo: loop-d mus
// by mu, nodes invariant in loop d, leaves, outer mus and the etas of
// other loops unchanged. ok is false at a nested loop.
func (u *unfolding) rebuild(x int32, memo map[int32]int32, mu func(int32) (int32, bool)) (int32, bool) {
	if r, ok := memo[x]; ok {
		// −1: x is being rebuilt, a cycle no mu breaks.
		return r, r >= 0
	}
	p := u.p
	nd := p.nodes[x]
	r := x
	switch {
	case !u.variant(u.d, x):
	case len(nd.Kids) == 0:
	case nd.Op == "mu" && nd.Imm == u.d:
		var ok bool
		if r, ok = mu(x); !ok {
			return 0, false
		}
	case nd.Op == "mu" || nd.Op == "eta":
		if nd.Imm > u.d {
			return 0, false
		}
	default:
		memo[x] = -1
		kids := make([]int32, len(nd.Kids))
		same := true
		for k, kid := range nd.Kids {
			nk, ok := u.rebuild(kid, memo, mu)
			if !ok {
				return 0, false
			}
			kids[k] = nk
			same = same && nk == kid
		}
		if !same {
			var ok bool
			if r, ok = p.addNode(nd.Op, nd.Imm, nd.Text, kids); !ok {
				return 0, false
			}
		}
	}
	memo[x] = r
	return r, true
}

// sigma is x at the first iteration of loop d.
func (u *unfolding) sigma(x int32) (int32, bool) {
	return u.rebuild(x, u.first, func(m int32) (int32, bool) { return u.p.nodes[m].Kids[0], true })
}

// holdsNext reports whether class y has a member that is next(x), x at
// the next iteration of loop d, matching x's nodes against the members of
// y's classes in the round's snapshot (members): it adds no node. memo
// holds the pairs decided, false while on the search's path; the search
// takes at most *steps steps (pairs decided and members visited), then
// answers false.
func (u *unfolding) holdsNext(x, y int32, members *classMembers, memo map[[2]int32]bool, steps *int) bool {
	p := u.p
	y = p.find(y)
	key := [2]int32{x, y}
	if r, ok := memo[key]; ok {
		return r
	}
	memo[key] = false
	if *steps <= 0 {
		return false
	}
	*steps--
	nd := &p.nodes[x]
	r := false
	switch {
	case !u.variant(u.d, x), len(nd.Kids) == 0:
		r = p.find(x) == y
	case nd.Op == "mu" && nd.Imm == u.d:
		r = len(nd.Kids) == 2 && p.find(nd.Kids[1]) == y
	case nd.Op == "mu" || nd.Op == "eta":
		r = nd.Imm <= u.d && p.find(x) == y
	default:
		c := CommutedPair(nd.Op, len(nd.Kids))
		for link := members.first(y); link != 0 && !r && *steps > 0; link = members.next[link-1] {
			*steps--
			m := &p.nodes[link-1]
			if m.Op != nd.Op || m.Imm != nd.Imm || m.Text != nd.Text || len(m.Kids) != len(nd.Kids) {
				continue
			}
			r = u.kidsHoldNext(nd.Kids, m.Kids, members, memo, steps)
			if !r && c >= 0 {
				swapped := []int32{m.Kids[c+1], m.Kids[c]}
				r = u.kidsHoldNext(nd.Kids[c:c+2], swapped, members, memo, steps) && u.kidsHoldNext(nd.Kids[:c], m.Kids[:c], members, memo, steps) && u.kidsHoldNext(nd.Kids[c+2:], m.Kids[c+2:], members, memo, steps)
			}
		}
	}
	memo[key] = r
	return r
}

// kidsHoldNext reports whether each of ys holds next of the x beside it.
func (u *unfolding) kidsHoldNext(xs, ys []int32, members *classMembers, memo map[[2]int32]bool, steps *int) bool {
	for k, x := range xs {
		if !u.holdsNext(x, ys[k], members, memo, steps) {
			return false
		}
	}
	return true
}

// tau is x in the loop shifted one iteration.
func (u *unfolding) tau(x int32) (int32, bool) {
	return u.rebuild(x, u.shifted, func(m int32) (int32, bool) {
		nd := u.p.nodes[m]
		if len(nd.Kids) != 2 {
			return 0, false
		}
		s, ok := u.p.addCyclic(Node{Op: "mu", Imm: nd.Imm, Text: nd.Text})
		if ok {
			u.pending = append(u.pending, m)
		}
		return s, ok
	})
}

// patch sets the operands of every shifted mu: its initial value is the
// original's next value at the first iteration, its next value the
// shifted next value.
func (u *unfolding) patch() bool {
	for len(u.pending) > 0 {
		m := u.pending[len(u.pending)-1]
		u.pending = u.pending[:len(u.pending)-1]
		next := u.p.nodes[m].Kids[1]
		init, ok := u.sigma(next)
		if !ok {
			return false
		}
		step, ok := u.tau(next)
		if !ok {
			return false
		}
		u.p.nodes[u.shifted[m]].Kids = []int32{init, step}
	}
	return true
}
