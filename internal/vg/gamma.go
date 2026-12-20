package vg

import "slices"

// Gamma rules: sound rewrites of gated choices that make the gamma trees
// two control-flow shapes of one computation produce meet. A gamma's
// condition is decomposed into its atoms (a negation swaps the arms, a
// conjunction or disjunction of 0/1 values nests), a gamma inside an arm
// that tests the same condition is decided by the arm it sits in, nested
// gammas are reordered to test their atoms in class order (order), and a
// choice between two applications of one operation becomes the operation
// applied to the choices of its operands (so the same call or arithmetic
// duplicated into each path meets it performed once on merged values).
// Every rule adds the rewritten node and unions it with the original.

// structuralOp reports the nodes the factoring rule never distributes a
// gamma over: leaves, gated and loop nodes, and outcomes.
func structuralOp(op string) bool {
	switch op {
	case "gamma", "mu", "eta", "const", "param", "world0", "none", "entry",
		"argv", "dataaddr", "funcaddr", "outcome", "choice":
		return true
	}
	return false
}

// worldOperand reports whether operand k of a node with operation op and
// arity operands is a world: the first operand of an effect or a read
// (everything but pure operations, a value call, projections and the
// structural nodes).
func worldOperand(op string, arity, k int) bool {
	return k == 0 && !pureNode(op, arity) && op != "callv" && op != "proj" && !structuralOp(op)
}

// gammaWorld is the text of a gamma choosing between the operands at
// position k of op with arity operands.
func gammaWorld(op string, arity, k int) string {
	if worldOperand(op, arity, k) {
		return "w"
	}
	return ""
}

// gammaRules holds one round's gamma rules and their memos. Every memo is
// a dense array indexed by class root (grown with the graph), so a lookup
// is an index, not a map probe.
type gammaRules struct {
	p       *prover
	members *classMembers
	konst   *constants
	size    int    // length of every per-class memo below
	bools   []int8 // by class: 1 known 0/1, 2 not, 3 in progress (0 unknown)
	// heads lists a class's factorable members, the first per header,
	// built on first use (spans of headArena).
	heads     []span
	headArena []int32
	// assumed memoizes assume per (class, condition class, holds): y+1
	// once decided, assumeVisiting while it is being rebuilt (which
	// breaks cycles over cyclic e-classes).
	assumed idTable
	// assumeExhausted stops further assume rebuilds once p.add hits its node budget.
	assumeExhausted bool
	// forms memoizes conditionForms per class (spans of formArena).
	forms     []span
	formArena []condForm
	// gammaOf memoizes firstGamma per class: m+1, -1 for none, 0 unknown.
	gammaOf []int32
	// atoms memoizes atomic per class: 1 an atom, 2 not.
	atoms []int8
	// tops memoizes top per class: the condition's node+1, -1 for none,
	// 0 unknown.
	tops []int32
	// negatedOf memoizes negated per class: y+1, -1 for none; valid while
	// negatedAt equals the prover's union count plus one (its answer
	// depends on the classes only).
	negatedOf []int32
	negatedAt []uint32
	// partnerSpans memoizes partners per class (spans of flipArena):
	// valid while flipAt equals the union count plus one, flipArena
	// while flipEpoch does.
	partnerSpans []span
	flipAt       []uint32
	flipArena    []int32
	flipEpoch    uint32
	// conjSpans memoizes conjuncts per class (spans of conjArena): valid
	// while conjAt equals the union count plus one. conjArena holds the
	// round's lists; conjKeys and conjSeen are their deduplication's
	// scratch.
	conjSpans []span
	conjAt    []uint32
	conjArena [][2]int32
	conjKeys  []uint64
	conjSeen  []bool
	// chains memoizes leavesOf per operation (and, or) and class;
	// expanding marks the classes leavesOf is expanding.
	chains      [2][]chainLeaves
	chainArena  []int32
	pairScratch []int32 // simplifyChain's roots and partners
	expanding   []bool
}

// span is a memoized range [lo, hi) of an arena; done marks it computed.
type span struct {
	lo, hi int32
	done   bool
}

const assumeVisiting = -1

// assumeKey packs (class, condition class, holds); classes are
// nonnegative int32, so the condition fits in bits 1..31.
func assumeKey(x, c int32, holds bool) uint64 {
	k := uint64(x)<<32 | uint64(c)<<1
	if holds {
		k |= 1
	}
	return k
}

// chainLeaves is a class's and/or chain: its operands' classes, sorted,
// at chainArena[lo:hi]; ok is false beyond acLeaves operands; set marks
// it computed.
type chainLeaves struct {
	lo, hi  int32
	ok, set bool
}

// gammaMembers bounds the members of one class the factoring rule
// considers.
const gammaMembers = 16

// sameHead reports whether a and b share the header (Op, Imm, Text,
// arity) the factoring rule matches.
func sameHead(a, b *Node) bool {
	return a.Op == b.Op && a.Imm == b.Imm && a.Text == b.Text && len(a.Kids) == len(b.Kids)
}

// fit grows the per-class memos to cover class c (every class is a node).
func (r *gammaRules) fit(c int32) {
	if int(c) < r.size {
		return
	}
	r.resize(max(len(r.p.nodes), 2*r.size))
}

// resize sets every per-class memo to n entries, the new ones unknown.
func (r *gammaRules) resize(n int) {
	r.bools = resized(r.bools, r.size, n)
	r.heads = resized(r.heads, r.size, n)
	r.forms = resized(r.forms, r.size, n)
	r.gammaOf = resized(r.gammaOf, r.size, n)
	r.atoms = resized(r.atoms, r.size, n)
	r.tops = resized(r.tops, r.size, n)
	r.negatedOf = resized(r.negatedOf, r.size, n)
	r.negatedAt = resized(r.negatedAt, r.size, n)
	r.partnerSpans = resized(r.partnerSpans, r.size, n)
	r.flipAt = resized(r.flipAt, r.size, n)
	r.conjSpans = resized(r.conjSpans, r.size, n)
	r.conjAt = resized(r.conjAt, r.size, n)
	r.chains[0] = resized(r.chains[0], r.size, n)
	r.chains[1] = resized(r.chains[1], r.size, n)
	r.expanding = resized(r.expanding, r.size, n)
	r.size = n
}

// resized returns s with length n, its entries from keep on zeroed.
func resized[T any](s []T, keep, n int) []T {
	s = slices.Grow(s[:keep], n-keep)[:n]
	clear(s[keep:])
	return s
}

// headsOf returns the factorable members of class c: the first member
// per header, and for projections the first per effect.
func (r *gammaRules) headsOf(c int32) []int32 {
	r.fit(c)
	if s := r.heads[c]; s.done {
		return r.headArena[s.lo:s.hi:s.hi]
	}
	lo := len(r.headArena)
	seen := 0
	for link := r.members.first(c); link != 0 && seen < gammaMembers; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if structuralOp(nd.Op) {
			continue
		}
		seen++
		dup := false
		for _, m := range r.headArena[lo:] {
			if h := &r.p.nodes[m]; sameHead(h, nd) && (nd.Op != "proj" || r.p.find(h.Kids[0]) == r.p.find(nd.Kids[0])) {
				dup = true
				break
			}
		}
		if !dup {
			r.headArena = append(r.headArena, link-1)
		}
	}
	hi := len(r.headArena)
	r.heads[c] = span{int32(lo), int32(hi), true}
	return r.headArena[lo:hi:hi]
}

// isBool reports whether class x holds only 0 and 1: a comparison, the
// constant 0 or 1, a conjunction, disjunction or exclusive or of such
// values, a choice between them, or such a value leaving a loop.
func (r *gammaRules) isBool(x int32) bool {
	c := r.p.find(x)
	r.fit(c)
	switch r.bools[c] {
	case 1:
		return true
	case 2, 3:
		return false
	}
	r.bools[c] = 3
	ok := false
	if v, isConst := r.konst.at(c); isConst {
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
	k, ok := r.konst.at(r.p.find(x))
	return ok && k == v
}

// gamma adds gamma(c, t, f) with text w: the arm itself when the arms
// meet or c is a constant.
func (r *gammaRules) gamma(c, t, f int32, w string) (int32, bool) {
	if r.p.find(t) == r.p.find(f) {
		return t, true
	}
	if v, ok := r.konst.at(r.p.find(c)); ok {
		if v != 0 {
			return t, true
		}
		return f, true
	}
	return r.p.addNode("gamma", 0, w, []int32{c, t, f})
}

// condForm is a binary xor, seteq, and or or member x op y of a
// condition class.
type condForm struct {
	op   string
	x, y int32
}

// conditionForms lists the members of class c (in the round's snapshot)
// a gamma's condition is decomposed through — the binary xor, seteq, and
// and or nodes — in member order, collected once per class.
func (r *gammaRules) conditionForms(c int32) []condForm {
	r.fit(c)
	if s := r.forms[c]; s.done {
		return r.formArena[s.lo:s.hi:s.hi]
	}
	lo := len(r.formArena)
	for link := r.members.first(c); link != 0; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if len(nd.Kids) != 2 {
			continue
		}
		switch nd.Op {
		case "xor", "seteq", "and", "or":
			r.formArena = append(r.formArena, condForm{nd.Op, nd.Kids[0], nd.Kids[1]})
		}
	}
	hi := len(r.formArena)
	r.forms[c] = span{int32(lo), int32(hi), true}
	return r.formArena[lo:hi:hi]
}

// assume rebuilds x's gamma tree with the condition class c decided as
// holds via cycle-guarded memoized DFS: a gamma on c is replaced by its
// arm. It returns x when nothing changes.
func (r *gammaRules) assume(x, c int32, holds bool) (int32, bool) {
	if r.assumeExhausted {
		return x, false
	}
	root := r.p.find(x)
	key := assumeKey(root, r.p.find(c), holds)
	switch y := r.assumed.get(key); y {
	case 0:
	case assumeVisiting:
		return x, true
	default:
		return y - 1, true
	}
	r.assumed.put(key, assumeVisiting)
	y, ok := r.assumeGamma(x, root, c, holds)
	if !ok {
		r.assumeExhausted = true
		return x, false
	}
	r.assumed.put(key, y+1)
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
	r.fit(root)
	if m := r.gammaOf[root]; m != 0 {
		return m - 1, m > 0
	}
	m := int32(-1)
	for link := r.members.first(root); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "gamma" && len(nd.Kids) == 3 && r.atomic(nd.Kids[0]) {
			m = link - 1
			break
		}
	}
	if m >= 0 {
		r.gammaOf[root] = m + 1
	} else {
		r.gammaOf[root] = -1
	}
	return m, m >= 0
}

// top returns the least condition class (by root) among the gammas of
// class x on atoms, in the round's snapshot, found once per class.
func (r *gammaRules) top(x int32) (int32, bool) {
	root := r.p.find(x)
	r.fit(root)
	switch m := r.tops[root]; {
	case m > 0:
		return r.p.find(m - 1), true
	case m < 0:
		return 0, false
	}
	best := int32(-1)
	for link := r.members.first(root); link != 0; link = r.members.next[link-1] {
		if nd := &r.p.nodes[link-1]; nd.Op == "gamma" && len(nd.Kids) == 3 && r.atomic(nd.Kids[0]) {
			if k := r.p.find(nd.Kids[0]); best < 0 || k < best {
				best = k
			}
		}
	}
	r.tops[root] = best + 1
	if best < 0 {
		r.tops[root] = -1
	}
	return best, best >= 0
}

// order rewrites gamma(c, t, f) on an atom c whose arms hold gammas on a
// lesser atom d (top) into gamma(d, gamma(c, t|d, f|d), gamma(c, t|¬d,
// f|¬d)), x|d being the arm a gamma on d in x's class takes where d
// holds, or x itself (cofactor): both choose t or f by c, and where d
// holds (does not) each arm is its cofactor. Nested gammas so test their
// atoms in class order, as decision diagrams do, and the choices two
// programs nest in different orders meet. The trees it builds can grow
// exponentially, so it runs only in Prove's ordered retry.
func (r *gammaRules) order(c, t, f int32, w string) (int32, bool) {
	c = r.p.find(c)
	d := c
	if x, ok := r.top(t); ok && x < d {
		d = x
	}
	if x, ok := r.top(f); ok && x < d {
		d = x
	}
	if d == c {
		return 0, false
	}
	hi, ok := r.gamma(c, r.cofactor(t, d, true), r.cofactor(f, d, true), w)
	if !ok {
		return 0, false
	}
	lo, ok := r.gamma(c, r.cofactor(t, d, false), r.cofactor(f, d, false), w)
	if !ok {
		return 0, false
	}
	return r.gamma(d, hi, lo, w)
}

// cofactor returns the arm the first gamma member of x's class on the
// atom d (or its negation) takes where d holds (holds) or does not, and
// x when no member tests d.
func (r *gammaRules) cofactor(x, d int32, holds bool) int32 {
	for link := r.members.first(r.p.find(x)); link != 0; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if nd.Op != "gamma" || len(nd.Kids) != 3 {
			continue
		}
		if same, negated := r.p.find(nd.Kids[0]) == d, r.negates(nd.Kids[0], d); same || negated {
			if holds != negated {
				return nd.Kids[1]
			}
			return nd.Kids[2]
		}
	}
	return x
}

// atomic reports whether condition class c is an atom: no member of it
// negates a 0/1 value or joins two by and or or. A gamma on any other
// condition is only decomposed (gammas), into gammas on atoms that the
// other gamma rules rewrite; rewriting both forms would build the same
// trees again under every form of each condition. A condition z and its
// negation z ⊕ 1 each hold a negation of the other once booleans has
// met z with (z ⊕ 1) ⊕ 1; then the smaller class is the atom, so that
// one of the two is. In the ordered retry a chain that decomposes c into
// no other atoms (decomposes) leaves it an atom.
func (r *gammaRules) atomic(c int32) bool {
	c = r.p.find(c)
	r.fit(c)
	if a := r.atoms[c]; a != 0 {
		return a == 1
	}
	y, negation := r.negated(c)
	atom := !negation
	if negation {
		if _, mutual := r.negated(y); mutual {
			atom = c < r.p.find(y)
		}
	}
	for _, fm := range r.conditionForms(c) {
		if (fm.op == "and" || fm.op == "or") && r.isBool(fm.x) && r.isBool(fm.y) && (!r.p.ordered || r.decomposes(fm.op, c)) {
			atom = false
		}
	}
	r.atoms[c] = 2
	if atom {
		r.atoms[c] = 1
	}
	return atom
}

// decomposes reports whether the op chain of class c (leavesOf, which
// nest decomposes a gamma through) has two operands other than c itself
// and constants: 1 ∧ c (a choice's condition split by a holding one) or
// c ∧ x (c implying x) decomposes c into no other atoms.
func (r *gammaRules) decomposes(op string, c int32) bool {
	leaves, ok := r.leavesOf(op, c)
	if !ok {
		return true
	}
	others := 0
	for _, l := range leaves {
		if _, isConst := r.konst.at(l); !isConst && l != c {
			others++
		}
	}
	return others >= 2
}

// factor rewrites gamma(c, f(a…), f(b…)) to f(gamma(c, a, b)…) for the
// first pair of members of the arms' classes applying one operation, a
// projection of one effect included. Of the pairs of projections, one of
// two effects over one world is taken first: the same effect duplicated
// into both paths of a branch.
func (r *gammaRules) factor(c, t, f int32) (int32, bool) {
	p := r.p
	ft := r.headsOf(p.find(f))
	if len(ft) == 0 {
		return 0, false
	}
	effects := func(a, b *Node) (ea, eb *Node, ok bool) {
		ea, eb = &p.nodes[a.Kids[0]], &p.nodes[b.Kids[0]]
		return ea, eb, !structuralOp(ea.Op) && !pureNode(ea.Op, len(ea.Kids)) && ea.Op != "proj" && sameHead(ea, eb)
	}
	var proj [2]int32
	found := false
search:
	for _, at := range r.headsOf(p.find(t)) {
		a := &p.nodes[at]
		for _, m := range ft {
			b := &p.nodes[m]
			if !sameHead(a, b) {
				continue
			}
			if a.Op != "proj" {
				if found {
					break
				}
				return r.merged(c, a, b)
			}
			ea, eb, ok := effects(a, b)
			if !ok {
				continue
			}
			if len(ea.Kids) > 0 && p.find(ea.Kids[0]) == p.find(eb.Kids[0]) {
				proj, found = [2]int32{at, m}, true
				break search
			}
			if !found {
				proj, found = [2]int32{at, m}, true
			}
		}
	}
	if !found {
		return 0, false
	}
	a, b := &p.nodes[proj[0]], &p.nodes[proj[1]]
	ea, eb, _ := effects(a, b)
	e, ok := r.merged(c, ea, eb)
	if !ok {
		return 0, false
	}
	return p.addNode("proj", a.Imm, "", []int32{e})
}

// merged adds a's operation over gamma(c, aₖ, bₖ) per operand.
func (r *gammaRules) merged(c int32, a, b *Node) (int32, bool) {
	var buf [8]int32
	kids := buf[:0]
	for k := range a.Kids {
		g, ok := r.gamma(c, a.Kids[k], b.Kids[k], gammaWorld(a.Op, len(a.Kids), k))
		if !ok {
			return 0, false
		}
		kids = append(kids, g)
	}
	return r.p.addNode(a.Op, a.Imm, a.Text, kids)
}

// identityOp reports whether x op 0 = x for the binary operation op.
func identityOp(op string) bool {
	switch op {
	case "add", "sub", "or", "xor", "shl", "shr", "sar":
		return true
	}
	return false
}

// factorIdentity rewrites gamma(c, f op a, f) to f op gamma(c, a, 0) and
// gamma(c, t, t op b) to t op gamma(c, 0, b) for an operation op with
// right identity 0 (identityOp; either operand order of a commutative
// one): the arm without the operation is the arm with it applied to 0.
// factor pairs only the first member per operation of each arm, which
// misses the arm that is the other's operand.
func (r *gammaRules) factorIdentity(c, t, f int32) (int32, bool) {
	p := r.p
	zero, ok := p.addNode("const", 0, "", nil)
	if !ok {
		return 0, false
	}
	// operand returns a member op(x, a) of class arm, a its operand
	// beside x, with x in class base.
	operand := func(arm, base int32) (nd *Node, a int32, found bool) {
		base = p.find(base)
		seen := 0
		for link := r.members.first(p.find(arm)); link != 0 && seen < gammaMembers; link = r.members.next[link-1] {
			m := &p.nodes[link-1]
			if structuralOp(m.Op) {
				continue
			}
			seen++
			if !identityOp(m.Op) || len(m.Kids) != 2 || m.Text != "" {
				continue
			}
			switch {
			case p.find(m.Kids[0]) == base:
				return m, m.Kids[1], true
			case commutativeOp(m.Op) && p.find(m.Kids[1]) == base:
				return m, m.Kids[0], true
			}
		}
		return nil, 0, false
	}
	if m, a, ok := operand(t, f); ok {
		g, ok := r.gamma(c, a, zero, "")
		if !ok {
			return 0, false
		}
		return p.addNode(m.Op, m.Imm, "", []int32{f, g})
	}
	if m, b, ok := operand(f, t); ok {
		g, ok := r.gamma(c, zero, b, "")
		if !ok {
			return 0, false
		}
		return p.addNode(m.Op, m.Imm, "", []int32{t, g})
	}
	return 0, false
}

// newGammaRules starts a round's gamma rules over the class snapshot,
// reusing the prover's memo arrays.
func (p *prover) newGammaRules(members *classMembers) *gammaRules {
	r := &p.gammaWork
	r.p, r.members, r.konst = p, members, &p.konst
	r.size = 0
	r.resize(len(p.nodes))
	r.headArena, r.formArena, r.chainArena, r.flipArena = r.headArena[:0], r.formArena[:0], r.chainArena[:0], r.flipArena[:0]
	r.conjArena = r.conjArena[:0]
	r.flipEpoch = 0
	r.assumed.reset(r.assumed.used)
	r.assumeExhausted = false
	return r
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
		for _, fm := range r.conditionForms(c) {
			op, x, y := fm.op, fm.x, fm.y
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
		if p.ordered {
			g, ok := r.order(c, t, f, nd.Text)
			note(i, g, ok)
		}
		if g, ok := r.factor(c, t, f); ok {
			note(i, g, ok)
		}
		if g, ok := r.factorIdentity(c, t, f); ok {
			note(i, g, ok)
		}
	}
	return p.choices(n, r) || changed
}

// booleans normalizes the 0/1 tests among the first n nodes: over a 0/1
// value z, z = 1 and z ≠ 0 are z, z = 0 is z ⊕ 1, and (z ⊕ 1) ⊕ 1 is z,
// so every negation form of z meets z ⊕ 1 and every double negation z.
// A value choice of 1 or 0 on a 0/1 condition z — a comparison a branch
// materializes — is z, and of 0 or 1 is z ⊕ 1.
func (p *prover) booleans(n int32, r *gammaRules) bool {
	changed := false
	for i := range n {
		nd := &p.nodes[i]
		if nd.Op == "gamma" && nd.Text == "" && len(nd.Kids) == 3 && r.isBool(nd.Kids[0]) {
			switch z := nd.Kids[0]; {
			case r.isConst(nd.Kids[1], 1) && r.isConst(nd.Kids[2], 0):
				changed = p.union(i, z) || changed
			case r.isConst(nd.Kids[1], 0) && r.isConst(nd.Kids[2], 1):
				if not, ok := r.negation(z); ok {
					changed = p.union(i, not) || changed
				}
			}
			continue
		}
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
			changed = r.deMorgan(i, z) || changed
		case nd.Op == "xor" && v == 1:
			if y, ok := r.negated(z); ok {
				changed = p.union(i, y) || changed
			}
			changed = r.deMorgan(i, z) || changed
		}
	}
	return changed
}

// deMorgan unions the negation i of 0/1 class z with b₁ ∨ b₂ (b₁ ∧ b₂)
// when z holds the conjunction (disjunction) of the negations ¬b₁ and
// ¬b₂: ¬(¬b₁ ∧ ¬b₂) = b₁ ∨ b₂. The result holds no negation, so the
// rule does not apply to it again.
func (r *gammaRules) deMorgan(i, z int32) bool {
	p := r.p
	for link := r.members.first(p.find(z)); link != 0; link = r.members.next[link-1] {
		nd := &p.nodes[link-1]
		if (nd.Op != "and" && nd.Op != "or") || len(nd.Kids) != 2 {
			continue
		}
		b1, ok1 := r.negated(nd.Kids[0])
		b2, ok2 := r.negated(nd.Kids[1])
		if !ok1 || !ok2 {
			continue
		}
		dual := "or"
		if nd.Op == "or" {
			dual = "and"
		}
		d, ok := p.addNode(dual, 0, "", []int32{b1, b2})
		return ok && p.union(i, d)
	}
	return false
}

// constOperand splits a binary node into its other operand and its
// constant operand (either side).
func (r *gammaRules) constOperand(nd *Node) (x int32, v uint64, ok bool) {
	if v, ok := r.konst.at(r.p.find(nd.Kids[1])); ok {
		return nd.Kids[0], v, true
	}
	if v, ok := r.konst.at(r.p.find(nd.Kids[0])); ok {
		return nd.Kids[1], v, true
	}
	return 0, 0, false
}

// negated returns y when 0/1 class z holds y ⊕ 1 or y = 0 of a 0/1
// value y. The answer depends only on the classes (isBool is memoized
// for the round), so it is reused until the next union.
func (r *gammaRules) negated(z int32) (int32, bool) {
	c := r.p.find(z)
	r.fit(c)
	epoch := r.p.unions + 1
	if r.negatedAt[c] == epoch {
		y := r.negatedOf[c]
		return y - 1, y > 0
	}
	y, found := int32(0), false
	for link := r.members.first(c); link != 0; link = r.members.next[link-1] {
		nd := &r.p.nodes[link-1]
		if len(nd.Kids) != 2 || nd.Op != "xor" && nd.Op != "seteq" {
			continue
		}
		x, v, ok := r.constOperand(nd)
		if ok && (nd.Op == "xor" && v == 1 || nd.Op == "seteq" && v == 0) && r.isBool(x) {
			y, found = x, true
			break
		}
	}
	// isBool may have grown the memos; index them afresh.
	r.negatedAt[c] = epoch
	r.negatedOf[c] = -1
	if found {
		r.negatedOf[c] = y + 1
	}
	return y, found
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
	c, ok := p.addNode("const", v, "", nil)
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
			if c, ok := p.addNode("const", v, "", nil); ok {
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
	r.fit(c)
	if m := r.chains[k][c]; m.set {
		return r.chainArena[m.lo:m.hi:m.hi], m.ok
	}
	lo := int32(len(r.chainArena))
	if r.expanding[c] {
		r.chainArena = append(r.chainArena, c)
		return r.chainArena[lo : lo+1 : lo+1], true
	}
	m := chainLeaves{ok: true, set: true}
	if inner, found := r.opMember(c, op); found {
		r.expanding[c] = true
		a, okA := r.leavesOf(op, inner.Kids[0])
		b, okB := r.leavesOf(op, inner.Kids[1])
		r.expanding[c] = false
		m.ok = okA && okB
		if m.ok {
			lo = int32(len(r.chainArena))
			r.chainArena = appendUnion(r.chainArena, a, b)
			m.lo, m.hi = lo, int32(len(r.chainArena))
			m.ok = m.hi-m.lo <= acLeaves
		}
	} else {
		r.chainArena = append(r.chainArena, c)
		m.lo, m.hi = lo, lo+1
	}
	r.chains[k][c] = m
	return r.chainArena[m.lo:m.hi:m.hi], m.ok
}

// unionSorted returns the sorted union of the sorted sets a and b in a
// new slice.
func unionSorted(a, b []int32) []int32 {
	return appendUnion(make([]int32, 0, len(a)+len(b)), a, b)
}

// appendUnion appends the sorted union of the sorted sets a and b to out,
// which must not overlap them beyond its length.
func appendUnion(out, a, b []int32) []int32 {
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
		if acc, ok = r.p.addNode(op, 0, "", []int32{acc, l}); !ok {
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
// x ∨ ¬x ∨ c is 1 | c when every operand is 0/1), or constants only. ok is false
// when the budget is exhausted.
func (r *gammaRules) simplifyChain(op string, leaves []int32) (out []int32, v uint64, folded, ok bool) {
	and := op == "and"
	cv := uint64(0)
	if and {
		cv = ^uint64(0)
	}
	out = leaves[:0]
	for _, l := range leaves {
		if k, isConst := r.konst.at(l); isConst {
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
	// Only a pair one of whose roots lists the other as its x ⊕ 1
	// partner (or has several partners) can negate: the partners are
	// fixed while no union happens, and none happens in this loop.
	roots := r.pairScratch[:0]
	for _, l := range out {
		x := r.p.find(l)
		roots = append(roots, x, r.partner(x))
	}
	r.pairScratch = roots
	for a, x := range out {
		if !and && !bools || !r.isBool(x) {
			continue
		}
		rx, px := roots[2*a], roots[2*a+1]
		for b := a + 1; b < len(out); b++ {
			ry, py := roots[2*b], roots[2*b+1]
			if px != ry+1 && px != -1 && py != rx+1 && py != -1 {
				continue
			}
			if r.negates(x, out[b]) {
				if and {
					return nil, 0, true, true
				}
				return nil, 1 | cv, true, true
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
	c, ok := r.p.addNode("const", cv, "", nil)
	if !ok {
		return nil, 0, false, false
	}
	out = append(out, c)
	slices.Sort(out)
	return out, 0, false, true
}
