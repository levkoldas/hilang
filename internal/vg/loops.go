package vg

import "hilang/internal/bv"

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
	// node order.
	if p.byOp == nil {
		p.byOp = map[opClass][]int32{}
	}
	for k, v := range p.byOp {
		p.byOp[k] = v[:0]
	}
	if p.flipOf == nil {
		p.flipOf = map[int32]int32{}
	}
	clear(p.flipOf)
	for i := range n {
		switch op := p.nodes[i].Op; op {
		case "xor", "and", "or", "setlt", "seteq", "mu", "add", "sub":
			k := opClass{op, p.find(i)}
			p.byOp[k] = append(p.byOp[k], i)
			// x ⊕ 2⁶³ classes, for the unsigned comparisons.
			if kids := p.nodes[i].Kids; op == "xor" && len(kids) == 2 && isConst(constOf, kids[1], 1<<63) {
				if _, ok := p.flipOf[k.class]; !ok {
					p.flipOf[k.class] = kids[0]
				}
			}
		}
	}
	for i := range n {
		nd := p.nodes[i]
		if len(nd.Kids) != 2 {
			continue
		}
		if nd.Op == "eta" {
			changed = p.unfold(i, nd.Imm, nd.Text, nd.Kids[0], nd.Kids[1], constOf, variant) || changed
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
			changed = p.etaAssume(i, nd.Kids[0], nd.Kids[1], members) || changed
			changed = p.etaDistribute(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, variant) || changed
		case "mu":
			changed = p.foldSplit(i, nd.Imm, nd.Kids[0], nd.Kids[1], members, constOf) || changed
		}
	}
	return changed
}

// invariantMember returns a member of class x invariant in loop d.
func (p *prover) invariantMember(members *classMembers, d uint64, x int32, variant func(uint64, int32) bool) (int32, bool) {
	return p.memberWith(members, x, func(m int32) bool { return !variant(d, m) }, func(m int32) int32 { return m })
}

// terminates reports whether the exit test c of loop d holds at some
// iteration: a disjunct of c (over the full cycle-guarded or-DAG) is a
// counter test that cannot be passed over (see the termination rule).
func (p *prover) terminates(d uint64, c int32, constOf func(int32) (uint64, bool), variant func(uint64, int32) bool) bool {
	return p.terminatesFrom(d, c, constOf, variant, map[int32]bool{}, map[int32]bool{})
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

// counterStep is s when class k holds a counter mu(d; i, k + s) of loop
// d with s = ±1, else 0.
func (p *prover) counterStep(d uint64, k int32) int {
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
	return step
}

// constOfClass is the constant of class x in this round's snapshot.
func (p *prover) constOfClass(x int32) (uint64, bool) {
	v, ok := p.constants[p.find(x)]
	return v, ok
}

// opClass keys the members of a class with one operation.
type opClass struct {
	op    string
	class int32
}

// member finds the lowest member of class c (at the start of the round)
// with operation op (indexed by loops) and arity kids satisfying ok.
func (p *prover) member(_ *classMembers, c int32, op string, kids int, ok func(*Node) bool) (int32, bool) {
	for _, m := range p.byOp[opClass{op, p.find(c)}] {
		if nd := &p.nodes[m]; len(nd.Kids) == kids && ok(nd) {
			return m, true
		}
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
	if bound < 0 || !p.counter(members, k, d, constOf) {
		return false
	}
	// E itself when the bound is written E ⊕ 2⁶³.
	if flipped, ok := p.member(members, bound, "xor", 2, func(x *Node) bool { return isConst(constOf, x.Kids[1], sign) }); ok {
		return p.union(id, p.nodes[flipped].Kids[0])
	}
	s, ok := p.add(Node{Op: "const", Imm: sign})
	if !ok {
		return false
	}
	e, ok := p.add(Node{Op: "xor", Kids: []int32{bound, s}})
	return ok && p.union(id, e)
}

// etaAssume applies the exit-assumption rule to eta(d; c, v).
func (p *prover) etaAssume(id, c, v int32, members *classMembers) bool {
	// negates reports whether class x holds ¬y.
	negates := func(x, y int32) bool {
		_, ok := p.member(members, x, "xor", 2, func(n *Node) bool {
			return p.find(n.Kids[0]) == p.find(y) && p.constOne(n.Kids[1])
		})
		return ok
	}
	value := int64(-1)
	switch {
	case p.find(c) == p.find(v):
		value = 1
	case negates(v, c) || negates(c, v):
		value = 0
	default:
		if _, ok := p.member(members, v, "and", 2, func(n *Node) bool {
			return negates(c, n.Kids[0]) || negates(c, n.Kids[1]) || negates(n.Kids[0], c) || negates(n.Kids[1], c)
		}); ok {
			value = 0
		}
	}
	if value < 0 {
		return false
	}
	k, ok := p.add(Node{Op: "const", Imm: uint64(value)})
	return ok && p.union(id, k)
}

// constOne reports whether class x contains the constant 1.
func (p *prover) constOne(x int32) bool {
	v, ok := p.constants[p.find(x)]
	return ok && v == 1
}

// etaDistribute applies the eta-distribution rule to eta(d; c, v).
func (p *prover) etaDistribute(id int32, d uint64, c, v int32, members *classMembers, variant func(uint64, int32) bool) bool {
	var op string
	var x, y int32
	invariantFirst := false
	if _, ok := p.memberWith(members, v, func(m int32) bool {
		nd := &p.nodes[m]
		if !pureNode(nd.Op, len(nd.Kids)) || len(nd.Kids) != 2 {
			return false
		}
		a, b := variant(d, nd.Kids[0]), variant(d, nd.Kids[1])
		if a == b {
			return false
		}
		op, x, y, invariantFirst = nd.Op, nd.Kids[0], nd.Kids[1], !a
		return true
	}, func(m int32) int32 { return m }); !ok {
		return false
	}
	inv, varying := x, y
	if !invariantFirst {
		inv, varying = y, x
	}
	e, ok := p.add(Node{Op: "eta", Imm: d, Kids: []int32{c, varying}})
	if !ok {
		return false
	}
	kids := []int32{inv, e}
	if !invariantFirst {
		kids = []int32{e, inv}
	}
	r, ok := p.add(Node{Op: op, Kids: kids})
	return ok && p.union(id, r)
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
	eps, ok := p.add(Node{Op: "const", Imm: identity})
	if !ok {
		return false
	}
	fold, ok := p.addCyclic(Node{Op: "mu", Imm: d})
	if !ok {
		return false
	}
	step, ok := p.add(Node{Op: op, Kids: []int32{fold, g}})
	if !ok {
		return false
	}
	p.nodes[fold].Kids = []int32{eps, step}
	r, ok := p.add(Node{Op: op, Kids: []int32{x, fold}})
	return ok && p.union(id, r)
}

// reaches reports whether a node of class target is reachable from node
// from through operands.
func (p *prover) reaches(from, target int32) bool {
	t := p.find(target)
	seen := map[int32]bool{}
	stack := []int32{from}
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if p.find(x) == t {
			return true
		}
		if seen[x] {
			continue
		}
		seen[x] = true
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
			z, ok := p.add(Node{Op: "const"})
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
			k, okK = p.flipOf[p.find(lt.Kids[0])]
			e, okE = p.flipOf[p.find(lt.Kids[1])]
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
	atoms := map[int32]int{}
	memo := map[int32]*bv.Expr{}
	visiting := map[int32]bool{}
	ex, nx := p.expr(e, atoms, memo, visiting, members, constOf), p.expr(n, atoms, memo, visiting, members, constOf)
	zero := bv.Const(0)
	fact := bv.Bin("or", bv.Set("eq", ex, zero),
		bv.Bin("and", bv.Set("ge", ex, zero), bv.Set("le", ex, nx)))
	v := bv.ProveEqual(fact, bv.Const(1), fpLimit)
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
	trip, ok := p.tripCount(c, d, constOf, unfoldLimit-depth)
	if !ok {
		return false
	}
	if p.unfoldDone == nil {
		p.unfoldDone, p.unfoldDepth = map[int32]bool{}, map[int32]int{}
	}
	p.unfoldDone[id] = true
	// One shifted copy per loop: every eta of the loop shares it.
	memo := p.unfoldMemo[d]
	if memo == nil {
		memo = &unfoldMemo{first: map[int32]int32{}, shifted: map[int32]int32{}}
		if p.unfoldMemo == nil {
			p.unfoldMemo = map[uint64]*unfoldMemo{}
		}
		p.unfoldMemo[d] = memo
	}
	u := unfolding{p: p, d: d, variant: variant, first: memo.first, shifted: memo.shifted}
	if trip == 0 {
		x, ok := u.sigma(v)
		return ok && p.union(id, x)
	}
	sc, okC := u.tau(c)
	sv, okV := u.tau(v)
	if !okC || !okV || !u.patch() {
		return false
	}
	e, ok := p.add(Node{Op: "eta", Imm: d, Text: w, Kids: []int32{sc, sv}})
	if !ok {
		return false
	}
	p.unfoldDepth[e] = depth + 1
	return p.union(id, e)
}

// tripCount is the first iteration, below limit, at which the exit test
// c of loop d holds, when c depends only on constants and on mus of loop
// d whose values every iteration determines by pure operations and value
// gammas from constants: the loop is simulated.
func (p *prover) tripCount(c int32, d uint64, constOf func(int32) (uint64, bool), limit int) (int, bool) {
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
	env := map[int32]uint64{}
	var eval func(x int32, memo map[int32]uint64) (uint64, bool)
	eval = func(x int32, memo map[int32]uint64) (uint64, bool) {
		if v, ok := constOf(x); ok {
			return v, true
		}
		if v, ok := memo[x]; ok {
			return v, true
		}
		nd := &p.nodes[x]
		var v uint64
		switch {
		case nd.Op == "mu":
			r, ok := env[x]
			if !ok {
				return 0, false
			}
			v = r
		case nd.Op == "gamma":
			cond, ok := eval(nd.Kids[0], memo)
			if !ok {
				return 0, false
			}
			arm := nd.Kids[2]
			if cond != 0 {
				arm = nd.Kids[1]
			}
			if v, ok = eval(arm, memo); !ok {
				return 0, false
			}
		default:
			a, ok := eval(nd.Kids[0], memo)
			if !ok {
				return 0, false
			}
			b := uint64(0)
			if len(nd.Kids) == 2 {
				if b, ok = eval(nd.Kids[1], memo); !ok {
					return 0, false
				}
			}
			if v, ok = bv.EvalOp(nd.Op, a, b); !ok {
				return 0, false
			}
		}
		memo[x] = v
		return v, true
	}
	// The initial values are outside the loop: no mu of loop d.
	for _, m := range mus {
		v, ok := eval(p.nodes[m].Kids[0], map[int32]uint64{})
		if !ok {
			return 0, false
		}
		env[m] = v
	}
	for t := range limit {
		memo := map[int32]uint64{}
		exit, ok := eval(c, memo)
		if !ok {
			return 0, false
		}
		if exit != 0 {
			return t, true
		}
		next := make(map[int32]uint64, len(mus))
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

// unfoldMemo holds sigma and tau of the nodes of the loops at one depth.
type unfoldMemo struct{ first, shifted map[int32]int32 }

// unfolding substitutes the mus of loop d: sigma by their initial
// values, tau by the loop shifted one iteration.
type unfolding struct {
	p              *prover
	d              uint64
	variant        func(uint64, int32) bool
	first, shifted map[int32]int32
	pending        []int32 // mus whose shifted copies await their operands
}

// rebuild applies sub to the operands of x, memoized in memo: loop-d mus
// by mu, nodes invariant in loop d, leaves, outer mus and the etas of
// other loops unchanged. ok is false at a nested loop.
func (u *unfolding) rebuild(x int32, memo map[int32]int32, mu func(int32) (int32, bool)) (int32, bool) {
	if r, ok := memo[x]; ok {
		return r, true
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
			if r, ok = p.add(Node{Op: nd.Op, Imm: nd.Imm, Text: nd.Text, Kids: kids}); !ok {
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
