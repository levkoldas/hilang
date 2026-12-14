package vg

import "slices"

// Gamma rules: sound rewrites of gated choices that make the gamma trees
// two control-flow shapes of one computation produce meet. A gamma's
// condition is decomposed into its atoms (a negation swaps the arms, a
// conjunction or disjunction of 0/1 values nests), a gamma inside an arm
// that tests the same condition is decided by the arm it sits in, and a
// choice between two applications of one operation becomes the operation
// applied to the choices of its operands (so the same call or arithmetic
// duplicated into each path meets it performed once on merged values).
// Every rule adds the rewritten node and unions it with the original.

// structuralOp reports the nodes the factoring rule never distributes a
// gamma over: leaves, gated and loop nodes, and outcomes.
func structuralOp(op string) bool {
	switch op {
	case "gamma", "mu", "eta", "const", "param", "world0", "none", "entry",
		"argv", "dataaddr", "outcome", "choice":
		return true
	}
	return false
}

// worldOperand reports whether operand k of a node with operation op and
// arity operands is a world: the first operand of an effect (everything
// but pure operations, projections and the structural nodes).
func worldOperand(op string, arity, k int) bool {
	return k == 0 && !pureNode(op, arity) && op != "proj" && !structuralOp(op)
}

// gammaWorld is the text of a gamma choosing between the operands at
// position k of op with arity operands.
func gammaWorld(op string, arity, k int) string {
	if worldOperand(op, arity, k) {
		return "w"
	}
	return ""
}

type gammaRules struct {
	p       *prover
	members *classMembers
	konst   map[int32]uint64
	bools   []int8 // by class: 1 known 0/1, 2 not, 3 in progress (0 unknown)
	// heads indexes a class's factorable members by their header (the
	// first member per header), built on first use.
	heads map[int32]classHeads
	// assumed memoizes assume per (class, condition class, holds).
	assumed map[assumeKey]int32
	// assumeVisiting breaks cycles during assume over cyclic e-classes.
	assumeVisiting map[assumeKey]bool
	// assumeExhausted stops further assume rebuilds once p.add hits its node budget.
	assumeExhausted bool
	// forms memoizes conditionForms per class.
	forms map[int32][]int32
	// gammaOf memoizes firstGamma per class (-1: none).
	gammaOf map[int32]int32
	// atoms memoizes atomic per class: 1 an atom, 2 not.
	atoms map[int32]int8
	// chains memoizes leavesOf per operation (and, or) and class;
	// expanding marks the classes leavesOf is expanding.
	chains    [2]map[int32]chainLeaves
	expanding map[int32]bool
}

// chainLeaves is a class's and/or chain: its operands' classes, sorted;
// ok is false beyond acLeaves operands.
type chainLeaves struct {
	leaves []int32
	ok     bool
}

// gammaMembers bounds the members of one class the factoring rule
// considers.
const gammaMembers = 16

type nodeHead struct {
	op    string
	imm   uint64
	text  string
	arity int
}

type assumeKey struct {
	x, c  int32
	holds bool
}

// classHeads lists a class's factorable members in node order, the
// first per header, and indexes them by header.
type classHeads struct {
	order  []int32
	byHead map[nodeHead]int32
}

// headsOf returns the factorable members of class c.
func (r *gammaRules) headsOf(c int32) classHeads {
	if h, ok := r.heads[c]; ok {
		return h
	}
	h := classHeads{byHead: map[nodeHead]int32{}}
	seen := 0
	for link := r.members.first(c); link != 0 && seen < gammaMembers; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if structuralOp(nd.Op) {
			continue
		}
		seen++
		key := nodeHead{nd.Op, nd.Imm, nd.Text, len(nd.Kids)}
		if _, ok := h.byHead[key]; !ok {
			h.byHead[key] = link - 1
			h.order = append(h.order, link-1)
		}
	}
	r.heads[c] = h
	return h
}

// isBool reports whether class x holds only 0 and 1: a comparison, the
// constant 0 or 1, a conjunction, disjunction or exclusive or of such
// values, a choice between them, or such a value leaving a loop.
func (r *gammaRules) isBool(x int32) bool {
	c := r.p.find(x)
	if int(c) >= len(r.bools) {
		r.bools = append(r.bools, make([]int8, len(r.p.nodes)-len(r.bools))...)
	}
	switch r.bools[c] {
	case 1:
		return true
	case 2, 3:
		return false
	}
	r.bools[c] = 3
	ok := false
	if v, isConst := r.konst[c]; isConst {
		ok = v <= 1
	}
	for link := r.members.first(c); link != 0 && !ok; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		switch nd.Op {
		case "seteq", "setne", "setlt", "setle", "setgt", "setge":
			ok = len(nd.Kids) == 2
		case "and", "or", "xor":
			ok = len(nd.Kids) == 2 && r.isBool(nd.Kids[0]) && r.isBool(nd.Kids[1])
		case "gamma":
			ok = len(nd.Kids) == 3 && nd.Text == "" && r.isBool(nd.Kids[1]) && r.isBool(nd.Kids[2])
		case "eta":
			ok = len(nd.Kids) == 2 && nd.Text == "" && r.isBool(nd.Kids[1])
		}
	}
	r.bools[c] = 2
	if ok {
		r.bools[c] = 1
	}
	return ok
}

func (r *gammaRules) isConst(x int32, v uint64) bool {
	k, ok := r.konst[r.p.find(x)]
	return ok && k == v
}

// gamma adds gamma(c, t, f) with text w.
func (r *gammaRules) gamma(c, t, f int32, w string) (int32, bool) {
	if r.p.find(t) == r.p.find(f) {
		return t, true
	}
	return r.p.add(Node{Op: "gamma", Text: w, Kids: []int32{c, t, f}})
}

// conditionForms lists the members of class c (in the round's snapshot)
// a gamma's condition is decomposed through — the binary xor, seteq, and
// and or nodes — in member order, collected once per class.
func (r *gammaRules) conditionForms(c int32) []int32 {
	if l, ok := r.forms[c]; ok {
		return l
	}
	var l []int32
	for link := r.members.first(c); link != 0; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if len(nd.Kids) != 2 {
			continue
		}
		switch nd.Op {
		case "xor", "seteq", "and", "or":
			l = append(l, link-1)
		}
	}
	r.forms[c] = l
	return l
}

// assume rebuilds x's gamma tree with the condition class c decided as
// holds via cycle-guarded memoized DFS: a gamma on c is replaced by its
// arm. It returns x when nothing changes.
func (r *gammaRules) assume(x, c int32, holds bool) (int32, bool) {
	if r.assumeExhausted {
		return x, false
	}
	root := r.p.find(x)
	key := assumeKey{root, r.p.find(c), holds}
	if y, ok := r.assumed[key]; ok {
		return y, true
	}
	if r.assumeVisiting[key] {
		return x, true
	}
	if r.assumeVisiting == nil {
		r.assumeVisiting = map[assumeKey]bool{}
	}
	r.assumeVisiting[key] = true
	y, ok := r.assumeGamma(x, root, c, holds)
	delete(r.assumeVisiting, key)
	if !ok {
		r.assumeExhausted = true
		return x, false
	}
	r.assumed[key] = y
	return y, true
}

// assumeGamma is assume on the first gamma member of x's class root.
func (r *gammaRules) assumeGamma(x, root, c int32, holds bool) (int32, bool) {
	if m, ok := r.firstGamma(root); ok {
		nd := &r.p.nodes[m]
		k := nd.Kids
		if same, negated := r.p.find(k[0]) == r.p.find(c), r.negates(k[0], c); same || negated {
			arm := k[2]
			if holds != negated {
				arm = k[1]
			}
			return r.assume(arm, c, holds)
		}
		t, ok := r.assume(k[1], c, holds)
		if !ok {
			return x, false
		}
		f, ok := r.assume(k[2], c, holds)
		if !ok {
			return x, false
		}
		if r.p.find(t) == r.p.find(k[1]) && r.p.find(f) == r.p.find(k[2]) {
			return x, true
		}
		return r.gamma(k[0], t, f, r.p.nodes[m].Text)
	}
	return x, true
}

// firstGamma returns the first gamma member of class root (in the round's
// snapshot) on an atomic condition, found once per class. A gamma on
// another condition meets its decomposition into such gammas.
func (r *gammaRules) firstGamma(root int32) (int32, bool) {
	if m, ok := r.gammaOf[root]; ok {
		return m, m >= 0
	}
	m := int32(-1)
	for link := r.members.first(root); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "gamma" && len(nd.Kids) == 3 && r.atomic(nd.Kids[0]) {
			m = link - 1
			break
		}
	}
	r.gammaOf[root] = m
	return m, m >= 0
}

// atomic reports whether condition class c is an atom: no member of it
// negates a 0/1 value or joins two by and or or. A gamma on any other
// condition is only decomposed (gammas), into gammas on atoms that the
// other gamma rules rewrite; rewriting both forms would build the same
// trees again under every form of each condition.
func (r *gammaRules) atomic(c int32) bool {
	c = r.p.find(c)
	if a, ok := r.atoms[c]; ok {
		return a == 1
	}
	_, negation := r.negated(c)
	atom := !negation
	for _, m := range r.conditionForms(c) {
		nd := &r.p.nodes[m]
		if (nd.Op == "and" || nd.Op == "or") && r.isBool(nd.Kids[0]) && r.isBool(nd.Kids[1]) {
			atom = false
		}
	}
	r.atoms[c] = 2
	if atom {
		r.atoms[c] = 1
	}
	return atom
}

// factor rewrites gamma(c, f(a…), f(b…)) to f(gamma(c, a, b)…) for the
// first pair of members of the arms' classes applying one operation, a
// projection of one effect included.
func (r *gammaRules) factor(c, t, f int32) (int32, bool) {
	p := r.p
	ft := r.headsOf(p.find(f)).byHead
	if len(ft) == 0 {
		return 0, false
	}
	for _, at := range r.headsOf(p.find(t)).order {
		a := &p.nodes[at]
		if bf, ok := ft[nodeHead{a.Op, a.Imm, a.Text, len(a.Kids)}]; ok {
			b := &p.nodes[bf]
			if a.Op == "proj" {
				// A projection of one effect: factor the effects.
				ea, eb := &p.nodes[a.Kids[0]], &p.nodes[b.Kids[0]]
				if structuralOp(ea.Op) || pureNode(ea.Op, len(ea.Kids)) || ea.Op == "proj" || ea.Op != eb.Op || ea.Imm != eb.Imm || ea.Text != eb.Text || len(ea.Kids) != len(eb.Kids) {
					continue
				}
				e, ok := r.merged(c, ea, eb)
				if !ok {
					return 0, false
				}
				return p.add(Node{Op: "proj", Imm: a.Imm, Kids: []int32{e}})
			}
			return r.merged(c, a, b)
		}
	}
	return 0, false
}

// merged adds a's operation over gamma(c, aₖ, bₖ) per operand.
func (r *gammaRules) merged(c int32, a, b *Node) (int32, bool) {
	kids := make([]int32, len(a.Kids))
	for k := range a.Kids {
		g, ok := r.gamma(c, a.Kids[k], b.Kids[k], gammaWorld(a.Op, len(a.Kids), k))
		if !ok {
			return 0, false
		}
		kids[k] = g
	}
	return r.p.add(Node{Op: a.Op, Imm: a.Imm, Text: a.Text, Kids: kids})
}

// newGammaRules starts a round's gamma rules over the class snapshot.
func (p *prover) newGammaRules(konst map[int32]uint64, members *classMembers) *gammaRules {
	return &gammaRules{p: p, members: members, konst: konst, bools: make([]int8, len(p.nodes)),
		heads: map[int32]classHeads{}, assumed: map[assumeKey]int32{}, forms: map[int32][]int32{}, gammaOf: map[int32]int32{}, atoms: map[int32]int8{},
		chains: [2]map[int32]chainLeaves{{}, {}}, expanding: map[int32]bool{}}
}

// gammas applies the gamma rules to the first n nodes.
func (p *prover) gammas(n int32, r *gammaRules) bool {
	changed := false
	note := func(i, x int32, ok bool) {
		if ok {
			changed = p.union(i, x) || changed
		}
	}
	for i := range n {
		nd := p.nodes[i]
		if nd.Op != "gamma" || len(nd.Kids) != 3 {
			continue
		}
		c, t, f := p.find(nd.Kids[0]), nd.Kids[1], nd.Kids[2]
		// A condition is decomposed through every negation form but
		// through one conjunction or disjunction only, the first in
		// member order: the class's other and/or forms are the same
		// chain associated differently (flatten makes them meet), and
		// nesting through each would multiply the gammas each round.
		nested := false
		for _, m := range r.conditionForms(c) {
			// Adding nodes may move p.nodes: read the member first.
			op, x, y := p.nodes[m].Op, p.nodes[m].Kids[0], p.nodes[m].Kids[1]
			switch {
			case op == "xor" && r.isConst(y, 1) && r.isBool(x),
				op == "seteq" && r.isConst(y, 0) && r.isBool(x):
				g, ok := r.gamma(x, f, t, nd.Text)
				note(i, g, ok)
			case !nested && (op == "and" || op == "or") && r.isBool(x) && r.isBool(y):
				nested = true
				g, ok := r.nest(op, c, t, f, nd.Text)
				note(i, g, ok)
			}
		}
		if !r.atomic(c) {
			continue
		}
		if t2, ok := r.assume(t, c, true); ok && p.find(t2) != p.find(t) {
			g, ok := r.gamma(c, t2, f, nd.Text)
			note(i, g, ok)
		}
		if f2, ok := r.assume(f, c, false); ok && p.find(f2) != p.find(f) {
			g, ok := r.gamma(c, t, f2, nd.Text)
			note(i, g, ok)
		}
		if g, ok := r.factor(c, t, f); ok {
			note(i, g, ok)
		}
	}
	return p.choices(n, r) || changed
}

// booleans normalizes the 0/1 tests among the first n nodes: over a 0/1
// value z, z = 1 and z ≠ 0 are z, z = 0 is z ⊕ 1, and (z ⊕ 1) ⊕ 1 is z,
// so every negation form of z meets z ⊕ 1 and every double negation z.
func (p *prover) booleans(n int32, r *gammaRules) bool {
	changed := false
	for i := range n {
		nd := &p.nodes[i]
		if len(nd.Kids) != 2 {
			continue
		}
		z, v, ok := r.constOperand(nd)
		if !ok || v > 1 || !r.isBool(z) {
			continue
		}
		switch {
		case nd.Op == "seteq" && v == 1, nd.Op == "setne" && v == 0:
			changed = p.union(i, z) || changed
		case nd.Op == "seteq" && v == 0:
			if not, ok := r.negation(z); ok {
				changed = p.union(i, not) || changed
			}
		case nd.Op == "xor" && v == 1:
			if y, ok := r.negated(z); ok {
				changed = p.union(i, y) || changed
			}
		}
	}
	return changed
}

// constOperand splits a binary node into its other operand and its
// constant operand (either side).
func (r *gammaRules) constOperand(nd *Node) (x int32, v uint64, ok bool) {
	if v, ok := r.konst[r.p.find(nd.Kids[1])]; ok {
		return nd.Kids[0], v, true
	}
	if v, ok := r.konst[r.p.find(nd.Kids[0])]; ok {
		return nd.Kids[1], v, true
	}
	return 0, 0, false
}

// negated returns y when 0/1 class z holds y ⊕ 1 or y = 0 of a 0/1
// value y.
func (r *gammaRules) negated(z int32) (int32, bool) {
	for link := r.members.first(r.p.find(z)); link != 0; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if len(nd.Kids) != 2 || nd.Op != "xor" && nd.Op != "seteq" {
			continue
		}
		y, v, ok := r.constOperand(nd)
		if ok && (nd.Op == "xor" && v == 1 || nd.Op == "seteq" && v == 0) && r.isBool(y) {
			return y, true
		}
	}
	return 0, false
}

// nest decomposes gamma(c, t, f) on the and (or) chain c into gammas on
// its operands in class order, all at once: ∧ᵢ lᵢ is gamma(l₁, gamma(l₂,
// … t …, f), f), ∨ᵢ lᵢ gamma(l₁, t, gamma(l₂, t, … f)), a negated operand
// ¬y testing y with the arms swapped. The nested gammas test operands of
// the chain only, so decomposition never decomposes its own results
// again.
func (r *gammaRules) nest(op string, c, t, f int32, w string) (int32, bool) {
	leaves, ok := r.leavesOf(op, c)
	if !ok || len(leaves) < 2 {
		return 0, false
	}
	for _, l := range leaves {
		if !r.isBool(l) {
			return 0, false
		}
	}
	g := f
	if op == "and" {
		g = t
	}
	for k := len(leaves) - 1; k >= 0; k-- {
		then, els := g, f
		if op == "or" {
			then, els = t, g
		}
		// A negated operand ¬y tests y with the arms swapped.
		cond := leaves[k]
		if y, negated := r.negated(cond); negated {
			cond, then, els = y, els, then
		}
		var ok bool
		if g, ok = r.gamma(cond, then, els, w); !ok {
			return 0, false
		}
	}
	return g, true
}

// sameOperands folds an operation of one class with itself: x − x,
// x ⊕ x and the strict comparisons are 0, x = x and the non-strict ones
// 1, and x ∧ x, x ∨ x are x.
func (p *prover) sameOperands(i int32, nd *Node) bool {
	if len(nd.Kids) != 2 || p.find(nd.Kids[0]) != p.find(nd.Kids[1]) {
		return false
	}
	var v uint64
	switch nd.Op {
	case "sub", "xor", "setne", "setlt", "setgt", "andn":
		v = 0
	case "seteq", "setle", "setge":
		v = 1
	case "and", "or":
		return p.union(i, nd.Kids[0])
	default:
		return false
	}
	c, ok := p.add(Node{Op: "const", Imm: v})
	return ok && p.union(i, c)
}

// acLeaves bounds the operands one flattened and/or chain collects.
const acLeaves = 32

// flatten normalizes the and/or chains among the first n nodes: a chain
// of one associative, commutative and idempotent operation is the set
// of its operands that are not themselves that operation (following the
// first such member of each operand's class), rebuilt left-nested in
// class order. Chains built in different orders (exit and reach
// conditions of differently numbered blocks) then meet. A class met
// again while it is being expanded (y = y ∧ y, 0 = x ∧ 0) is an operand
// itself: y = y ∧ x says only that y implies x, so dropping y would
// claim y = x.
func (p *prover) flatten(n int32, r *gammaRules) bool {
	changed := false
	// Each class's chain is flattened once per operation, through its
	// first member: every operand class is followed through its first
	// member too, so the leaf sets of equal chains meet whichever
	// member a class starts from.
	done := [2][]bool{make([]bool, n), make([]bool, n)}
	for i := range n {
		nd := p.nodes[i]
		if (nd.Op != "and" && nd.Op != "or") || len(nd.Kids) != 2 {
			continue
		}
		if root := p.find(i); root < n {
			k := 0
			if nd.Op == "or" {
				k = 1
			}
			if done[k][root] {
				continue
			}
			done[k][root] = true
		}
		leaves, ok := r.chain(nd.Op, nd.Kids)
		if !ok {
			continue
		}
		var v uint64
		var folded bool
		leaves, v, folded, ok = r.simplifyChain(nd.Op, leaves)
		if !ok {
			return changed
		}
		if folded {
			if c, ok := p.add(Node{Op: "const", Imm: v}); ok {
				changed = p.union(i, c) || changed
			}
			continue
		}
		if nd.Op == "or" {
			if leaves, ok = r.mergeAdjacent(leaves); !ok {
				return changed
			}
		}
		if len(leaves) == 0 {
			continue
		}
		acc, ok := r.rebuild(nd.Op, leaves)
		if !ok {
			return changed
		}
		changed = p.union(i, acc) || changed
	}
	return changed
}

// chain collects the operands of the op chain over the classes of kids
// (at most acLeaves of them; ok is false beyond), sorted, in a slice the
// caller owns.
func (r *gammaRules) chain(op string, kids []int32) (leaves []int32, ok bool) {
	for _, k := range kids {
		l, ok := r.leavesOf(op, k)
		if !ok {
			return nil, false
		}
		if leaves = unionSorted(leaves, l); len(leaves) > acLeaves {
			return nil, false
		}
	}
	return leaves, true
}

// leavesOf is the op chain of class c: c itself unless c has a binary op
// member, else the union of the chains of that member's operands. A
// class met again while it is being expanded is an operand itself
// (y = y ∧ x says only that y implies x). Every result L satisfies
// c = op(L), whatever was being expanded when it was computed, so the
// results are memoized for the round.
func (r *gammaRules) leavesOf(op string, c int32) ([]int32, bool) {
	c = r.p.find(c)
	k := 0
	if op == "or" {
		k = 1
	}
	if m, ok := r.chains[k][c]; ok {
		return m.leaves, m.ok
	}
	if r.expanding[c] {
		return []int32{c}, true
	}
	m := chainLeaves{leaves: []int32{c}, ok: true}
	if inner, found := r.opMember(c, op); found {
		r.expanding[c] = true
		a, okA := r.leavesOf(op, inner.Kids[0])
		b, okB := r.leavesOf(op, inner.Kids[1])
		delete(r.expanding, c)
		m.leaves, m.ok = nil, okA && okB
		if m.ok {
			m.leaves = unionSorted(unionSorted(nil, a), b)
			m.ok = len(m.leaves) <= acLeaves
		}
	}
	r.chains[k][c] = m
	return m.leaves, m.ok
}

// unionSorted returns the sorted union of the sorted sets a and b in a
// new slice.
func unionSorted(a, b []int32) []int32 {
	out := make([]int32, 0, len(a)+len(b))
	i, j := 0, 0
	for i < len(a) || j < len(b) {
		switch {
		case j == len(b) || i < len(a) && a[i] < b[j]:
			out = append(out, a[i])
			i++
		case i == len(a) || b[j] < a[i]:
			out = append(out, b[j])
			j++
		default:
			out = append(out, a[i])
			i, j = i+1, j+1
		}
	}
	return out
}

// opMember returns the first binary member of class c applying op.
func (r *gammaRules) opMember(c int32, op string) (*Node, bool) {
	for link := r.members.first(c); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == op && len(nd.Kids) == 2 {
			return nd, true
		}
	}
	return nil, false
}

// rebuild adds the op chain over leaves, left-nested in class order.
func (r *gammaRules) rebuild(op string, leaves []int32) (int32, bool) {
	slices.Sort(leaves)
	acc := leaves[0]
	for _, l := range leaves[1:] {
		var ok bool
		if acc, ok = r.p.add(Node{Op: op, Kids: []int32{acc, l}}); !ok {
			return 0, false
		}
	}
	return acc, true
}

// mergeAdjacent applies (X ∧ c) ∨ (X ∧ ¬c) = X to the operands of an or
// chain, over 0/1 values, until no two operands merge.
func (r *gammaRules) mergeAdjacent(leaves []int32) ([]int32, bool) {
	sets := make([][]int32, len(leaves))
	for i, l := range leaves {
		if !r.isBool(l) {
			continue
		}
		if _, ok := r.opMember(r.p.find(l), "and"); !ok {
			continue
		}
		set, ok := r.chain("and", []int32{l})
		if !ok || len(set) < 2 {
			continue
		}
		allBool := true
		for _, x := range set {
			allBool = allBool && r.isBool(x)
		}
		if allBool {
			slices.Sort(set)
			sets[i] = set
		}
	}
	for again := true; again; {
		again = false
	search:
		for i := range leaves {
		pairs:
			for j := i + 1; j < len(leaves); j++ {
				a, b := sets[i], sets[j]
				if a == nil || b == nil || len(a) != len(b) {
					continue
				}
				da, db, common := int32(-1), int32(-1), make([]int32, 0, len(a)-1)
				k, m := 0, 0
				for k < len(a) || m < len(b) {
					switch {
					case m == len(b) || k < len(a) && a[k] < b[m]:
						if da >= 0 {
							continue pairs
						}
						da, k = a[k], k+1
					case k == len(a) || b[m] < a[k]:
						if db >= 0 {
							continue pairs
						}
						db, m = b[m], m+1
					default:
						common = append(common, a[k])
						k, m = k+1, m+1
					}
				}
				if da < 0 || db < 0 || !r.negates(da, db) {
					continue
				}
				x, ok := r.rebuild("and", common)
				if !ok {
					return nil, false
				}
				leaves[i], sets[i] = r.p.find(x), common
				if len(common) < 2 {
					sets[i] = nil
				}
				leaves = slices.Delete(leaves, j, j+1)
				sets = slices.Delete(sets, j, j+1)
				again = true
				break search
			}
		}
	}
	slices.Sort(leaves)
	return slices.Compact(leaves), true
}

// simplifyChain folds the constant operands of an and/or chain into one
// and drops it where it is the identity (all ones for and, 0 for or, and
// 1 for and over 0/1 values). folded reports that the chain is the
// constant v: an absorbing constant (0 for and, all ones for or, 1 for
// or over 0/1 values), a 0/1 operand and its negation (x ∧ ¬x is 0;
// x ∨ ¬x is 1 when every operand is 0/1), or constants only. ok is false
// when the budget is exhausted.
func (r *gammaRules) simplifyChain(op string, leaves []int32) (out []int32, v uint64, folded, ok bool) {
	and := op == "and"
	cv := uint64(0)
	if and {
		cv = ^uint64(0)
	}
	out = leaves[:0]
	for _, l := range leaves {
		if k, isConst := r.konst[l]; isConst {
			if and {
				cv &= k
			} else {
				cv |= k
			}
			continue
		}
		out = append(out, l)
	}
	if len(out) == 0 || and && cv == 0 || !and && cv == ^uint64(0) {
		return nil, cv, true, true
	}
	bools := true
	for _, l := range out {
		bools = bools && r.isBool(l)
	}
	for a, x := range out {
		if !and && !bools || !r.isBool(x) {
			continue
		}
		for _, y := range out[a+1:] {
			if r.negates(x, y) {
				if and {
					return nil, 0, true, true
				}
				return nil, 1, true, true
			}
		}
	}
	switch {
	case and && cv == ^uint64(0), !and && cv == 0:
		return out, 0, false, true
	case and && bools:
		if cv&1 == 0 {
			return nil, 0, true, true
		}
		return out, 0, false, true
	case !and && bools && cv&1 == 1:
		return nil, cv, true, true
	}
	c, ok := r.p.add(Node{Op: "const", Imm: cv})
	if !ok {
		return nil, 0, false, false
	}
	out = append(out, c)
	slices.Sort(out)
	return out, 0, false, true
}
