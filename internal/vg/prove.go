package vg

import (
	"bytes"
	"math/bits"
	"slices"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/bv"
)

// pureNode reports whether a node applying op to arity operands is a
// pure operation Prove can fold through bv.EvalOp: a division, remainder
// or checked operation is one only with two operands (the builder makes
// it pure where it cannot trap or overflow); otherwise it is an effect
// over the world.
func pureNode(op string, arity int) bool {
	switch op {
	case "div", "mod", "addck", "subck", "mulck":
		return arity == 2
	}
	return pureOp(op)
}

// pureOp reports whether Prove can fold op through bv.EvalOp at any
// arity.
func pureOp(op string) bool {
	switch op {
	case "add", "sub", "mul", "mulhi", "umulhi", "and", "or", "xor",
		"shl", "sar", "andn", "seteq", "setne", "setlt",
		"setle", "setgt", "setge", "popcnt", "clz", "ctz",
		"fadd", "fsub", "fmul", "fdiv", "fsqrt", "feq",
		"fne", "flt", "fle", "itof", "ftoi":
		return true
	}
	return false
}

func commutativeOp(op string) bool {
	switch op {
	case "add", "mul", "mulhi", "umulhi", "and", "or", "xor", "seteq", "setne", "fadd", "fmul", "feq", "fne":
		return true
	}
	return false
}

// CommutedPair returns the index of the first of the two operands of an
// op node with arity operands that commute, or -1: both operands of a
// commutative pure operation, and the two arguments (after the world) of
// a checked add or multiply.
func CommutedPair(op string, arity int) int {
	switch {
	case arity == 2 && commutativeOp(op):
		return 0
	case arity == 5 && (op == "addck" || op == "mulck"):
		return 1
	case arity == 2 && (op == "addck" || op == "mulck"):
		return 0
	}
	return -1
}

type prover struct {
	nodes          []Node
	graph          int32 // nodes of the graph; the rest are the rules'
	headerHashes   []uint64
	hash           chainTable // node hash → one-based node ID of the head
	chain          []int32    // next node with the same hash, one-based
	parent         []int32
	budget         int
	unions         uint32  // successful unions so far
	kidScratch     []int32 // add's canonical operands before a lookup
	kidArena       []int32 // operand storage of the nodes add creates
	konst          constants
	classes        classMembers
	congruenceWork congruenceScratch
	gammaWork      gammaRules
	bisimWork      bisimScratch
	fpWork         fpScratch
	varOffsets     []int // variance's reverse edges, reused per pass
	varUsers       []int32
	folded         map[int32]bool         // mus the fold-split rule rewrote (loops.go)
	bounded        map[[2]int32]bool      // bounded-index facts decided (loops.go)
	unfoldDone     map[int32]bool         // etas unfolded (loops.go)
	rotated        map[int32]bool         // etas rotated or whose rotation failed (loops.go)
	exitTestsOf    map[exitShape][]int32  // exitTests, per round (loops.go)
	exitTestsOK    bool                   // exitTestsOf is computed for this round
	unfoldDepth    map[int32]int          // iterations an unfolded eta is shifted
	unfoldMemo     map[uint64]*unfoldMemo // sigma and tau per loop depth
	byOp           opIndex                // members by operation and class (loops.go)
	flipOf         []int32                // by class: x+1 for a class of x ⊕ 2⁶³, per round (loops.go)
	steps          map[stepKey]int8       // counterStep per (loop, class), per round (loops.go)
	terminated     map[stepKey]bool       // terminates per (loop, exit test class), per round (loops.go)
	exitValues     map[[2]int32]exitValue // etaAssume per (condition, value), per round (loops.go)
	distributed    map[stepKey]int32      // distributable per (loop, class), −1 none, per round (loops.go)
	negations      negationIndex          // exitAssumption's x ⊕ 1 partners per class, per round (loops.go)
	reachMark      []uint32               // reaches' visit marks by node, current when reachStamp
	reachStamp     uint32
	reachStack     []int32
	derived        map[[2]int32]bool // derivedFrom answers, valid while derivedAt = unions+1
	derivedAt      uint32
	sealed         []int32            // by class: an unescaped fresh block's address's web root, else −1, per round (sealedBlock)
	sealedOK       bool               // sealed is computed for this round
	wordSums       map[[2]int32]int32 // word addresses x + 8·i in the graph, by (x, i) classes, per round (indexedWord)
	wordSumsOK     bool               // wordSums is computed for this round
	scaledOf       classMemo          // scaled per class root, per round (address.go)
	scaledBases    classMemo          // scaledBase per class root, per round (address.go)
	displaced      classMemo          // wordAddress's steps per class root, per round
	rangeMemo      rangeWork          // rangeOf and offsetOf per class root, per round (ranges.go)
	// gammaFree skips the gamma rules (flatten, and gammas: decomposition,
	// assumption, factoring and choices) in pass, for a retry's first stage.
	gammaFree bool
	// ordered enables the gamma ordering rules (order, and atomic's
	// degenerate chains) for the last retry of a saturated proof.
	ordered bool
}

// constants maps the class roots of a round's snapshot to the constant
// they hold (the last constant member in node order).
type constants struct {
	val []uint64
	has []bool
}

// at returns the constant of root c, if c held one at the snapshot.
func (k *constants) at(c int32) (uint64, bool) {
	if int(c) < len(k.has) && k.has[c] {
		return k.val[c], true
	}
	return 0, false
}

var proofPool = sync.Pool{New: func() any { return new(prover) }}

func releaseProver(p *prover) {
	if len(p.nodes) > 8<<10 || cap(p.congruenceWork.kids) > 64<<10 {
		return
	}
	// The remaining scratch is numeric. Do not retain the source graph
	// or the nodes and operand storage created during the proof.
	p.nodes, p.kidArena = nil, nil
	proofPool.Put(p)
}

// stagedRounds bounds the rounds of normalizeStaged's first stage: the
// rules it runs alone can expose one new term per round too (an
// unfolding per round, up to unfoldLimit per loop exit).
const stagedRounds = 64

// stepRounds bounds a normalization's work: it visits at most stepRounds
// times the node budget nodes over all its rounds (each round visits
// every node). The node budget alone does not bound the cost of repeated
// full-graph scans: cyclic rewrites can expose one new term per round.
const stepRounds = 4

// Stats reports convergence and resource usage of one value-graph proof.
type Stats struct {
	Rounds          int
	Nodes           int
	Converged       bool
	BudgetExhausted bool
}

// Prove reports whether nodes a and b of g denote the same value: g is
// normalized to a fixpoint (within the node budget and stepRounds times
// the budget node visits) by constant folding, gamma, invariant mu and
// eta, memory forwarding, ring normalization, fingerprint-then-prove
// bit-level identities (fingerprint.go) and congruence, and the two
// classes are then compared by the coarsest bisimulation of the quotient graph. Before
// normalizing, the graph as given and the graph without the allocations
// nothing observes (erase.go) are compared by bisimulation alone. When
// the normalized classes differ, those allocations are erased and the
// proof runs once more on the graph without them; when the
// first normalization reached its fixpoint, once more from the graph
// with the gamma ordering rules (gamma.go). Every step is
// deterministic, so a checker re-running Prove gets the same answer. g
// itself is not modified.
func Prove(g *Graph, a, b int32, budget int) bool {
	ok, _ := ProveWithStats(g, a, b, budget)
	return ok
}

// ProveWithStats runs Prove and returns explicit convergence/resource stats.
func ProveWithStats(g *Graph, a, b int32, budget int) (bool, Stats) {
	if a < 0 || b < 0 || int(a) >= len(g.Nodes) || int(b) >= len(g.Nodes) || len(g.Nodes) > budget {
		return false, Stats{Nodes: len(g.Nodes), BudgetExhausted: len(g.Nodes) > budget}
	}
	if a == b {
		return true, Stats{Nodes: len(g.Nodes), Converged: true}
	}
	p := proofPool.Get().(*prover)
	defer releaseProver(p)
	n := len(g.Nodes)
	// Normalization never mutates existing nodes. An append must detach.
	p.load(g.Nodes[:n:n], budget)
	// Programs wired alike (a machine function and its lifted code) are
	// bisimilar as loaded: the rules' unions change the members that
	// label the classes, and can leave classes the input relates
	// unrelated while the graph grows. When the bisimulation of the
	// input does not meet a and b, the proof starts from the graph
	// itself.
	if p.bisimUnion() {
		if p.find(a) == p.find(b) {
			return true, Stats{Nodes: n, Converged: true}
		}
		p.load(g.Nodes[:n:n], budget)
	}
	// Programs that differ by allocations nothing observes (a block one
	// program keeps in registers, its loads already forwarded where the
	// graph was built) are bisimilar once the allocations are erased.
	if nodes, unions, ea, eb, ok := p.eraseDeadAllocations(a, b); ok {
		p.load(nodes, budget)
		for _, u := range unions {
			p.union(u[0], u[1])
		}
		p.bisimUnion()
		p.congruence()
		if p.find(ea) == p.find(eb) {
			return true, Stats{Nodes: len(nodes), Converged: true}
		}
		p.load(g.Nodes[:n:n], budget)
	}
	st, proved := p.normalize(a, b)
	saturated := !st.BudgetExhausted
	if !proved && st.BudgetExhausted {
		// The gamma rules can grow choice trees over the parts both
		// programs share until the budget runs out before the rules that
		// relate the parts that differ (unfolding, forwarding,
		// bisimulation) meet them. Retry from the graph, those rules
		// first: to their fixpoint without the gamma rules, then all.
		p.load(g.Nodes[:n:n], budget)
		var rst Stats
		rst, proved = p.normalizeStaged(a, b)
		rst.Rounds += st.Rounds
		st = rst
	}
	if proved || p.bisimilar(a, b) || p.memberBisimilar(a, b) {
		return true, st
	}
	if nodes, unions, ea, eb, ok := p.eraseDeadAllocations(a, b); ok {
		p.load(nodes, budget)
		for _, u := range unions {
			p.union(u[0], u[1])
		}
		est, proved := p.normalize(ea, eb)
		est.Rounds += st.Rounds
		st = est
		if proved || p.bisimilar(ea, eb) || p.memberBisimilar(ea, eb) {
			return true, st
		}
	}
	if !saturated {
		return false, st
	}
	// The rules reached their fixpoint without meeting a and b: retry
	// from the graph with the gamma ordering rules (ordered), which meet
	// choices nested in different orders but grow the graph faster, so
	// a proof the other rules find within the budgets keeps them out.
	p.load(g.Nodes[:n:n], budget)
	p.ordered = true
	ost, proved := p.normalize(a, b)
	ost.Rounds += st.Rounds
	return proved || p.bisimilar(a, b) || p.memberBisimilar(a, b), ost
}

// load makes nodes the graph of a new proof, every node its own class.
func (p *prover) load(nodes []Node, budget int) {
	n := len(nodes)
	p.nodes, p.budget, p.graph = nodes, budget, int32(n)
	p.ordered = false
	clear(p.folded)
	clear(p.bounded)
	clear(p.unfoldDone)
	clear(p.rotated)
	clear(p.unfoldDepth)
	clear(p.unfoldMemo)
	// Memos valid until the next union start afresh.
	p.unions++
	p.headerHashes = slices.Grow(p.headerHashes[:0], n)[:n]
	p.parent = slices.Grow(p.parent[:0], n)[:n]
	p.chain = slices.Grow(p.chain[:0], n)[:n]
	p.hash.reset(n)
	for i := range p.nodes {
		n := &p.nodes[i]
		header := nodeHeaderHash(n)
		p.headerHashes[i] = header
		h := hashKids(header, n.Kids)
		slot := p.hash.slot(h)
		head := p.hash.headAt(slot)
		if _, dup := p.lookup(n, head); !dup {
			p.chain[i] = head
			p.hash.setHead(slot, h, int32(i)+1)
		}
		p.parent[i] = int32(i)
	}
}

// normalize rewrites the loaded graph until a and b meet or a round of
// every rule (the cheap ones, then fingerprints, bisimulation and
// congruence) changes nothing, within the node budget and the step
// budget, and reports whether they met.
func (p *prover) normalize(a, b int32) (Stats, bool) {
	return p.normalizeFrom(a, b, Stats{}, stepRounds*p.budget)
}

// normalizeStaged is normalize after a first stage without the gamma
// rules, run to its own fixpoint (cheap passes, then a full one when they
// stall) or for stagedRounds rounds; each stage has the node budget and
// a step budget of its own.
func (p *prover) normalizeStaged(a, b int32) (Stats, bool) {
	var st Stats
	steps := stepRounds * p.budget
	p.gammaFree = true
	for st.Rounds < stagedRounds {
		st.Rounds++
		steps -= len(p.nodes)
		changed := p.pass(false)
		if p.find(a) == p.find(b) {
			p.gammaFree = false
			st.Nodes = len(p.nodes)
			st.Converged = true
			return st, true
		}
		if len(p.nodes) >= p.budget || steps < 2*len(p.nodes) {
			break
		}
		if changed {
			continue
		}
		steps -= len(p.nodes)
		fullChanged := p.pass(true)
		if p.find(a) == p.find(b) {
			p.gammaFree = false
			st.Nodes = len(p.nodes)
			st.Converged = true
			return st, true
		}
		if !fullChanged {
			break
		}
	}
	p.gammaFree = false
	return p.normalizeFrom(a, b, st, stepRounds*p.budget)
}

// normalizeFrom runs normalize's rounds after st's, within steps.
func (p *prover) normalizeFrom(a, b int32, st Stats, steps int) (Stats, bool) {
	// Defer global bisimulation and fingerprint proofs until the cheap
	// rules stall, but give them a turn whenever the graph has doubled
	// since their last one and before the budgets run out. Cheap rules
	// that keep expanding gamma trees grow the graph geometrically, and a
	// global proof found early ends the expansion; the turns cost at most
	// twice the final graph in visits.
	fullAt := len(p.nodes)
	for {
		st.Rounds++
		steps -= len(p.nodes)
		changed := p.pass(false)
		if p.find(a) == p.find(b) {
			st.Nodes = len(p.nodes)
			st.Converged = true
			return st, true
		}
		last := len(p.nodes) >= p.budget || steps < 2*len(p.nodes)
		if changed && !last && len(p.nodes) < 2*fullAt {
			continue
		}
		fullAt = len(p.nodes)
		steps -= len(p.nodes)
		fullChanged := p.pass(true)
		if p.find(a) == p.find(b) {
			st.Nodes = len(p.nodes)
			st.Converged = true
			return st, true
		}
		if !changed && !fullChanged {
			st.Converged = true
			break
		}
		if last {
			break
		}
	}
	st.Nodes = len(p.nodes)
	st.BudgetExhausted = !st.Converged
	return st, false
}

// find returns the root of x's class, halving the path on the way.
func (p *prover) find(x int32) int32 {
	parent := p.parent
	for {
		up := parent[x]
		if up == x {
			return x
		}
		top := parent[up]
		if top == up {
			return up
		}
		parent[x] = top
		x = top
	}
}

// union merges two classes, the smaller id naming the result.
func (p *prover) union(a, b int32) bool {
	a, b = p.find(a), p.find(b)
	if a == b {
		return false
	}
	if b < a {
		a, b = b, a
	}
	p.parent[b] = a
	p.unions++
	return true
}

// addNode returns the node (op, imm, text, operands) over its operands'
// classes, adding it within the budget; ok is false when the budget is
// exhausted. Taking the fields apart keeps the caller's operands on its
// stack: only op and text are retained.
func (p *prover) addNode(op string, imm uint64, text string, operands []int32) (int32, bool) {
	// Operands are named by their classes, so a rule re-deriving a node
	// from other members of the same classes finds it again instead of
	// growing the graph every round. The canonical operands live in
	// scratch until the node turns out to be new.
	var kids []int32
	if len(operands) > 0 {
		kids = append(p.kidScratch[:0], operands...)
		for i, k := range kids {
			kids[i] = p.find(k)
		}
		if c := CommutedPair(op, len(kids)); c >= 0 && kids[c+1] < kids[c] {
			kids[c], kids[c+1] = kids[c+1], kids[c]
		}
		p.kidScratch = kids
	}
	key := Node{Op: op, Imm: imm, Text: text, Kids: kids}
	header := nodeHeaderHash(&key)
	h := hashKids(header, kids)
	slot := p.hash.slot(h)
	head := p.hash.headAt(slot)
	if id, ok := p.lookup(&key, head); ok {
		return id, true
	}
	if len(p.nodes) >= p.budget {
		return 0, false
	}
	if len(kids) > 0 {
		key.Kids = p.ownKids(kids)
	}
	id := int32(len(p.nodes))
	p.nodes = append(p.nodes, key)
	p.headerHashes = append(p.headerHashes, header)
	p.parent = append(p.parent, id)
	p.chain = append(p.chain, head)
	p.hash.setHead(slot, h, id+1)
	return id, true
}

// ownKids copies operands into the proof's operand arena. Chunks are never
// overwritten, so earlier nodes keep their operands when a chunk is full.
func (p *prover) ownKids(kids []int32) []int32 {
	if cap(p.kidArena)-len(p.kidArena) < len(kids) {
		p.kidArena = make([]int32, 0, max(4096, len(kids)))
	}
	start := len(p.kidArena)
	p.kidArena = append(p.kidArena, kids...)
	return p.kidArena[start:len(p.kidArena):len(p.kidArena)]
}

// classMembers is a snapshot of the classes at the start of a round.
// Heads and links are one-based, and members are visited in node order.
// Nodes introduced during the round have no members in this snapshot.
// afterHeads and afterNext list, alike, the members that are the world
// after an effect (proj 1 of it), which the memory rules look for.
type classMembers struct {
	heads, next           []int32
	afterHeads, afterNext []int32
}

func (m *classMembers) first(root int32) int32 {
	if int(root) >= len(m.heads) {
		return 0
	}
	return m.heads[root]
}

// pass applies every rule once over the nodes present at its start and
// reports whether any class changed; with fingerprint, run only the
// global proof rules and congruence.
func (p *prover) pass(fingerprint bool) bool {
	changed := false
	n := int32(len(p.nodes))
	p.sealedOK, p.wordSumsOK = false, false
	p.scaledOf.reset(n)
	p.scaledBases.reset(n)
	p.displaced.reset(n)
	konst := &p.konst
	konst.val = slices.Grow(konst.val[:0], int(n))[:n]
	konst.has = slices.Grow(konst.has[:0], int(n))[:n]
	clear(konst.has)
	members := &p.classes
	members.heads = slices.Grow(members.heads[:0], int(n))[:n]
	clear(members.heads)
	members.next = slices.Grow(members.next[:0], int(n))[:n]
	members.afterHeads = slices.Grow(members.afterHeads[:0], int(n))[:n]
	clear(members.afterHeads)
	members.afterNext = slices.Grow(members.afterNext[:0], int(n))[:n]
	for i := n - 1; i >= 0; i-- {
		r := p.find(i)
		members.next[i], members.heads[r] = members.heads[r], i+1
		if nd := &p.nodes[i]; nd.Op == "proj" && nd.Imm == 1 && len(nd.Kids) == 1 {
			members.afterNext[i], members.afterHeads[r] = members.afterHeads[r], i+1
		}
		if p.nodes[i].Op == "const" && !konst.has[r] {
			// Keep the last constant in node order.
			konst.val[r], konst.has[r] = p.nodes[i].Imm, true
		}
	}
	if fingerprint {
		changed = p.fingerprint(n, members)
		changed = p.bisimUnion() || changed
		return p.congruence() || changed
	}
	constOf := p.constOfClass
	variant := p.variance()
	for i := range n {
		nd := &p.nodes[i]
		k := nd.Kids
		switch {
		case pureNode(nd.Op, len(k)):
			changed = p.sameOperands(i, nd) || changed
			va, ok := constOf(k[0])
			vb := uint64(0)
			if ok && len(k) > 1 {
				vb, ok = constOf(k[1])
			}
			if ok {
				if v, ok := bv.EvalOp(nd.Op, va, vb); ok {
					if c, ok := p.addNode("const", v, "", nil); ok {
						changed = p.union(i, c) || changed
					}
				}
			}
		case nd.Op == "gamma" && len(k) == 3:
			if p.find(k[1]) == p.find(k[2]) {
				changed = p.union(i, k[1]) || changed
			} else if v, ok := constOf(k[0]); ok {
				if v != 0 {
					changed = p.union(i, k[1]) || changed
				} else {
					changed = p.union(i, k[2]) || changed
				}
			}
		case nd.Op == "mu" && len(k) == 2:
			if p.find(k[1]) == p.find(i) {
				changed = p.union(i, k[0]) || changed
			}
		case nd.Op == "eta" && nd.Text != "w" && len(k) == 2:
			if m, ok := p.invariantMember(members, nd.Imm, k[1], variant); ok {
				changed = p.union(i, m) || changed
			}
		case nd.Op == "proj" && nd.Imm == 0 && len(k) == 1:
			changed = p.checkedValue(i, &p.nodes[k[0]]) || changed
		case nd.Op == "proj" && nd.Imm == 1 && len(k) == 1:
			changed = p.untrapped(i, &p.nodes[k[0]], constOf) || changed
		case nd.Op == "callr":
			changed = p.forwardRead(i, members, variant) || changed
		case nd.Op == "load" && len(k) == 3:
			changed = (p.forwardLoad(i, members, constOf) || p.distributeLoad(i, members) ||
				p.loadOverMu(i, members, variant) || p.loadOverEta(i, members, variant)) || changed
			changed = p.canonicalWord(i, members, constOf) || changed
			changed = p.scaledWord(i, members, constOf) || changed
			changed = p.indexedWord(i, n, members, constOf) || changed
		case nd.Op == "store" && len(k) >= 4:
			changed = p.collapseStore(i, func(w int32) (int32, bool) {
				return p.memberWith(members, w, func(m int32) bool {
					return p.nodes[m].Op == "proj" && p.nodes[m].Imm == 1 && len(p.nodes[m].Kids) == 1 &&
						p.nodes[p.nodes[m].Kids[0]].Op == "store"
				}, func(m int32) int32 { return p.nodes[m].Kids[0] })
			}) || changed
			changed = p.canonicalWord(i, members, constOf) || changed
			changed = p.scaledWord(i, members, constOf) || changed
			changed = p.indexedWord(i, n, members, constOf) || changed
		case (nd.Op == "loadb" && len(k) == 3) || (nd.Op == "storeb" && len(k) >= 4):
			changed = p.canonicalByte(i, constOf) || changed
		case nd.Op == "slotload" && len(k) == 2:
			changed = p.forwardSlot(i, members, constOf) || changed
		case nd.Op == "slotstore" && len(k) == 3:
			changed = p.collapseStore(i, func(w int32) (int32, bool) {
				return p.memberWith(members, w, func(m int32) bool { return p.nodes[m].Op == "slotstore" }, func(m int32) int32 { return m })
			}) || changed
		}
	}
	changed = p.loops(n, members, constOf, variant) || changed
	changed = p.ring(n, members) || changed
	r := p.newGammaRules(members)
	changed = p.booleans(n, r) || changed
	changed = p.propositions(n, r) || changed
	p.rangeMemo.reset()
	changed = p.ranges(n, r, &p.rangeMemo) || changed
	if !p.gammaFree {
		changed = p.flatten(n, r) || changed
		changed = p.gammas(n, r) || changed
	}
	return p.congruence() || changed
}

// memberWith finds the lowest member m of class c satisfying ok and
// returns at(m).
func (p *prover) memberWith(members *classMembers, c int32, ok func(int32) bool, at func(int32) int32) (int32, bool) {
	for link := members.first(p.find(c)); link != 0; link = members.next[link-1] {
		m := link - 1
		if ok(m) {
			return at(m), true
		}
	}
	return 0, false
}

// effectBefore finds the lowest member of world class w that is the
// world after an effect e (proj 1 of e) for which ok(e, its node) holds,
// and returns e.
func (p *prover) effectBefore(members *classMembers, w int32, ok func(e int32, nd *Node) bool) (int32, bool) {
	r := p.find(w)
	if int(r) >= len(members.afterHeads) {
		return 0, false
	}
	for link := members.afterHeads[r]; link != 0; link = members.afterNext[link-1] {
		if e := p.nodes[link-1].Kids[0]; ok(e, &p.nodes[e]) {
			return e, true
		}
	}
	return 0, false
}

// forwardLoad rewrites load(w, b, i) when w is the world after
// store(w0, b', i', v, …): when the two words are one (wordAddress) the
// value is v; when they are distinct words, or words of distinct blocks
// (distinctBlocks), the load reads w0 instead. A world after an effect
// that writes no memory (memoryNeutral) is read as the world before it:
// the effect either leaves memory as it was or traps, and then the load
// never runs. So is a world after an allocation of a block other than
// the load's: a fresh block holds no word of another.
func (p *prover) forwardLoad(load int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	l := p.nodes[load].Kids
	if len(l) < 3 {
		return false
	}
	readsBefore := func(w0 int32) bool {
		kids := slices.Clone(l)
		kids[0] = w0
		earlier, ok := p.addNode("load", p.nodes[load].Imm, p.nodes[load].Text, kids)
		return ok && p.union(load, earlier)
	}
	if e, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool { return memoryNeutral(e) }); ok {
		return readsBefore(p.nodes[e].Kids[0])
	}
	la := p.wordAddress(l[1], l[2], members, constOf)
	if e, ok := p.effectBefore(members, l[0], func(a int32, e *Node) bool {
		return e.Op == "alloc" && len(e.Kids) > 0 && p.outsideBlock(members, la.base, p.find(a))
	}); ok {
		return readsBefore(p.nodes[e].Kids[0])
	}
	if e, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool {
		return p.passesAtomic(members, la, e, constOf) || p.passesCall(members, la, e)
	}); ok {
		return readsBefore(p.nodes[e].Kids[0])
	}
	// An effect that is not an access cannot reach a sealed block. The
	// block's seal is decided once, at the first such effect.
	sealed := 0 // 1 sealed, −1 not, 0 undecided
	if e, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool {
		if len(e.Kids) == 0 {
			return false
		}
		switch e.Op {
		case "store", "storeb", "alloc", "heapreset", "regionexit", "freetop":
			return false
		}
		if sealed == 0 {
			sealed = -1
			if p.sealedBlock(members, la.base) {
				sealed = 1
			}
		}
		return sealed > 0 && !p.receivesSealed(e, la.base)
	}); ok {
		return readsBefore(p.nodes[e].Kids[0])
	}
	if f, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool {
		return e.Op == "vector" && len(e.Kids) >= 5 && !strings.HasPrefix(e.Text, "reduce-") && !strings.HasPrefix(e.Text, "fold-")
	}); ok {
		return p.forwardVector(load, f, la, readsBefore, members, constOf)
	}
	if sb, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool {
		return e.Op == "storeb" && len(e.Kids) >= 4
	}); ok {
		s := p.nodes[sb].Kids
		if f, ok := p.byteBlock(members, s[1], s[2], constOf); ok && p.outsideBlock(members, la.base, f) {
			return readsBefore(s[0])
		}
		return false
	}
	st, ok := p.effectBefore(members, l[0], func(_ int32, e *Node) bool { return e.Op == "store" })
	if !ok {
		return false
	}
	// Every store of the store's class is the one store, its address
	// split as each program (or an address rule) wrote it: the first
	// whose split decides the load's word decides it.
	for link := members.first(p.find(st)); link != 0; link = members.next[link-1] {
		if p.nodes[link-1].Op != "store" || len(p.nodes[link-1].Kids) < 4 {
			continue
		}
		s := p.nodes[link-1].Kids
		sa := p.wordAddress(s[1], s[2], members, constOf)
		switch p.sameWord(la, sa) {
		case wordsEqual:
			return p.union(load, s[3])
		case wordsDistinct:
			return readsBefore(s[0])
		}
		if p.distinctBlocks(members, la.base, sa.base) {
			return readsBefore(s[0])
		}
	}
	return false
}

// byteBlock returns the allocation class of the block a byte access at
// base + index writes: of the address's terms (flattened through adds,
// constants dropped), exactly one is in a fresh block (an allocation's
// address plus constant multiples of 8), whose block it is. Memory
// safety keeps the access within the block its address derives from;
// the other terms are its offset. Two terms in fresh blocks, or none,
// name no block.
func (p *prover) byteBlock(members *classMembers, base, index int32, constOf func(int32) (uint64, bool)) (int32, bool) {
	block, found, ok := int32(0), false, true
	var walk func(x int32, depth int)
	walk = func(x int32, depth int) {
		if !ok {
			return
		}
		if _, isConst := constOf(x); isConst {
			return
		}
		if f, fresh := p.freshBlock(members, p.wordAddress(x, x, members, constOf).base); fresh {
			if found {
				ok = false
			}
			block, found = f, true
			return
		}
		if nd := &p.nodes[x]; nd.Op == "add" && len(nd.Kids) == 2 && depth < 16 {
			walk(nd.Kids[0], depth+1)
			walk(nd.Kids[1], depth+1)
		}
	}
	walk(base, 0)
	walk(index, 0)
	return block, ok && found
}

// passesAtomic reports whether a load of the word la reads the same over
// the atomic access e ("atomic" (world, none×4, block, word, operands…);
// Text get, set, add or cas) as before it. In this thread e writes at
// most its own word, none for a get, so a distinct word (sameWord,
// distinctBlocks) keeps its value. Other threads write plain words only
// where the runtime hands them on under the output lock: a program shares
// with its threads only values (arrays copied on update, a linear array
// passed to spawn consumed) and Shared words, accessed only atomically
// (concurrency.go: programs are data-race free), so no acquiring atomic
// publishes another thread's write of a word a plain load reads. The
// builder marks the runtime's atomics Imm 1, and the lock's buffers are
// data symbols: neither passes a load.
func (p *prover) passesAtomic(members *classMembers, la wordAddr, e *Node, constOf func(int32) (uint64, bool)) bool {
	if e.Op != "atomic" || e.Imm != 0 || len(e.Kids) < 7 {
		return false
	}
	if _, ok := p.memberWith(members, la.base, func(m int32) bool { return p.nodes[m].Op == "dataaddr" }, func(m int32) int32 { return m }); ok {
		return false
	}
	if e.Text == "get" {
		return true
	}
	aa := p.wordAddress(e.Kids[5], e.Kids[6], members, constOf)
	return p.sameWord(la, aa) == wordsDistinct || p.distinctBlocks(members, la.base, aa.base)
}

// forwardVector rewrites a load at la over the world after the vector
// store f (world, destination, source, value, count, invariants…; the
// program stores count words from the destination, and the "fill:"
// program stores the value to each, "copy:" the source's word at the
// same index): a word of a block distinct from the destination's, or of
// its block outside the range with a constant count, is read before the
// store; a filled word is the value, and a copied word of a source in a
// distinct block the source's word before the copy.
func (p *prover) forwardVector(load, f int32, la wordAddr, readsBefore func(int32) bool, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	k := p.nodes[f].Kids
	// The word just past the range, destination + 8·count, normalized.
	end := p.wordAddress(k[1], k[4], members, constOf)
	if p.distinctBlocks(members, la.base, end.base) {
		return readsBefore(k[0])
	}
	n, ok := constOf(k[4])
	if !ok || n >= 1<<60 || la.base != end.base || la.index != -1 || end.index != -1 {
		return false
	}
	w := int64(la.off - (end.off - n))
	if w < 0 || w >= int64(n) {
		return readsBefore(k[0])
	}
	switch text := p.nodes[f].Text; {
	case text == "fill:" && len(k) == 5:
		return p.union(load, k[3])
	case text == "copy:" && len(k) == 5 && p.distinctBlocks(members, p.wordAddress(k[2], k[4], members, constOf).base, end.base):
		i, ok := p.addNode("const", uint64(w), "", nil)
		if !ok {
			return false
		}
		src, ok := p.addNode("load", p.nodes[load].Imm, p.nodes[load].Text, []int32{k[0], k[2], i})
		return ok && p.union(load, src)
	}
	return false
}

// freshBlock returns the allocation class whose block class c is: the
// one allocation every allocation's proj 0 in c comes from.
func (p *prover) freshBlock(members *classMembers, c int32) (int32, bool) {
	e, found := int32(0), false
	for link := members.first(p.find(c)); link != 0; link = members.next[link-1] {
		nd := &p.nodes[link-1]
		if nd.Op == "proj" && nd.Imm == 0 && len(nd.Kids) == 1 && p.nodes[nd.Kids[0]].Op == "alloc" {
			k := p.find(nd.Kids[0])
			if found && k != e {
				return 0, false
			}
			e, found = k, true
		}
	}
	return e, found
}

func (p *prover) isParam(members *classMembers, c int32) bool {
	_, ok := p.memberWith(members, c, func(m int32) bool { return p.nodes[m].Op == "param" }, func(m int32) int32 { return m })
	return ok
}

// outsideBlock reports whether the block of base class b is not the one
// allocation class e allocates: another allocation's, a parameter's,
// which existed before the function ran, or one whose address is not
// derived from the allocation (derivedFrom). Memory safety (an access
// stays within the block its address derives from, never after the
// block's release) makes accesses of distinct blocks distinct words.
func (p *prover) outsideBlock(members *classMembers, b, e int32) bool {
	if f, ok := p.freshBlock(members, b); ok {
		return f != e
	}
	return p.isParam(members, b) || !p.derivedFrom(b, e)
}

// derivedFrom reports whether the address class b may derive from the
// allocation class e: whether a node of e's class is reachable from b's
// root node through operands, worlds included. An address computed
// without the allocation's result or any world after it holds no
// pointer into the block, which did not exist when the address's
// operands did or is not reachable from them, and memory safety lets no
// computation turn other pointers into one. Answers hold until the next
// union.
func (p *prover) derivedFrom(b, e int32) bool {
	if epoch := p.unions + 1; p.derivedAt != epoch {
		if p.derived == nil {
			p.derived = map[[2]int32]bool{}
		}
		clear(p.derived)
		p.derivedAt = epoch
	}
	key := [2]int32{p.find(b), p.find(e)}
	if d, ok := p.derived[key]; ok {
		return d
	}
	d := p.reaches(key[0], key[1])
	p.derived[key] = d
	return d
}

// sealedBlock reports whether base class b is the address of a fresh
// allocation of its web (closedAddresses), whose addresses only ever
// serve as the base of accesses (accesses: word and byte loads and
// stores, vector arrays), directly or through value choices (gamma),
// loop streams (mu), loop exits (eta) and constant displacements (x + c)
// of such addresses, and as arguments of summarized calls whose callees do not
// retain them: no other effect receives them, no store writes them, no
// result or condition is one. Memory safety (an access stays within the
// block its address derives from) then leaves the blocks to those
// accesses and calls alone: any other effect neither reads nor writes
// them (receivesSealed). The addresses joined by a gamma or a stream
// form one web, sealed only as a whole; the webs are computed once per
// round over its snapshot.
func (p *prover) sealedBlock(members *classMembers, b int32) bool {
	if !p.sealedOK {
		p.sealOnce(int32(len(members.heads)))
	}
	r := p.find(b)
	return int(r) < len(p.sealed) && p.sealed[r] >= 0
}

// receivesSealed reports whether the effect e takes an address of sealed
// base class b's web as an operand: a summarized call that does not
// retain it (retained) may still access the block, so only passesCall
// takes a load past it.
func (p *prover) receivesSealed(e *Node, b int32) bool {
	r := p.sealed[p.find(b)]
	for _, k := range e.Kids {
		if c := p.find(k); int(c) < len(p.sealed) && p.sealed[c] == r {
			return true
		}
	}
	return false
}

// retained reports whether operand j of nd escapes with its callee: an
// argument of a summarized call whose callee may retain it (operand 1,
// a constant, lists the arguments it may retain, calls.go), or of any
// other call.
func (p *prover) retained(nd *Node, j int) bool {
	if !summarized(nd) || j < 5 || j-5 >= 62 {
		return true
	}
	keeps, ok := p.constOfClass(nd.Kids[1])
	return !ok || keeps&(1<<(j-5)) != 0
}

// carries reports whether operand j of nd passes an address on: the arms
// of a value gamma, both operands of a value mu, an eta's value, and the
// address of a displaced address x + c (c constant), which memory safety
// keeps within x's block.
func (p *prover) carries(nd *Node, j int) bool {
	switch {
	case nd.Text != "":
		return false
	case nd.Op == "gamma" && len(nd.Kids) == 3:
		return j > 0
	case nd.Op == "mu" && len(nd.Kids) == 2:
		return true
	case nd.Op == "eta" && len(nd.Kids) == 2:
		return j == 1
	case nd.Op == "add" && len(nd.Kids) == 2 && j < 2:
		_, ok := p.konst.at(p.find(nd.Kids[1-j]))
		return ok
	}
	return false
}

// accesses reports whether operand j of nd is only the base of the
// memory it accesses, its value used for nothing else: a word or byte
// load's or store's base, and the arrays of a vector program
// ("vector" (world, A, B, C, D, invariants…), backend vector.go): the
// array B it reads, the array A it writes (unless it folds, which
// reads A as its accumulator) and the array C when the program reads
// it as its second array y and never as the scalar c (a fill stores C).
func accesses(nd *Node, j int) bool {
	switch nd.Op {
	case "load", "store", "loadb", "storeb":
		return j == 1
	case "vector":
		kind, prog, _ := strings.Cut(nd.Text, ":")
		switch {
		case len(nd.Kids) < 5:
			return false
		case j == 1:
			return !strings.HasPrefix(kind, "fold-")
		case j == 2:
			return true
		case j == 3 && kind != "fill":
			y := false
			for _, f := range strings.FieldsFunc(prog, func(r rune) bool { return r == ';' || r == ' ' }) {
				switch f {
				case "c":
					return false
				case "y":
					y = true
				}
			}
			return y
		}
	}
	return false
}

// sealOnce computes sealed for the first n nodes.
func (p *prover) sealOnce(n int32) {
	p.sealedOK = true
	p.sealed = slices.Grow(p.sealed[:0], int(n))[:n]
	for i := range p.sealed {
		p.sealed[i] = -1
	}
	web := make([]int32, n) // union-find over the classes of addresses
	for i := range web {
		web[i] = -1
	}
	var root func(c int32) int32
	root = func(c int32) int32 {
		for web[c] != c {
			web[c] = web[web[c]]
			c = web[c]
		}
		return c
	}
	for i := range n {
		nd := &p.nodes[i]
		if nd.Op == "proj" && nd.Imm == 0 && len(nd.Kids) == 1 && p.nodes[nd.Kids[0]].Op == "alloc" {
			if c := p.find(i); c < n {
				web[c] = c
			}
		}
	}
	// Addresses carried by an address are addresses of its web.
	for changed := true; changed; {
		changed = false
		for i := range n {
			nd := &p.nodes[i]
			c := p.find(i)
			if c >= n {
				continue
			}
			for j, k := range nd.Kids {
				kc := p.find(k)
				if kc >= n || web[kc] < 0 || !p.carries(nd, j) {
					continue
				}
				if web[c] < 0 {
					web[c] = c
					changed = true
				}
				if x, y := root(c), root(kc); x != y {
					web[max(x, y)] = min(x, y)
					changed = true
				}
			}
		}
	}
	escaped := make([]bool, n)
	for i := range n {
		nd := &p.nodes[i]
		for j, k := range nd.Kids {
			kc := p.find(k)
			if kc >= n || web[kc] < 0 || p.carries(nd, j) || accesses(nd, j) || nd.Op == "call" && !p.retained(nd, j) {
				continue
			}
			escaped[root(kc)] = true
		}
	}
	closed := closedAddresses(p, n, web)
	for c := range n {
		if web[c] >= 0 && closed[c] && !escaped[root(c)] {
			p.sealed[c] = root(c)
		}
	}
}

// closedAddresses marks the classes among the first n whose every value
// is the address of an allocation of their web (web ≥ 0): a class with
// an allocation's proj 0, a value gamma, eta or displacement x + c
// whose carried operands are such classes, or a value mu whose initial value is one
// and whose next value is one given that the mu is (a stream's value at
// iteration k+1 is its next value at iteration k). Other members do not
// count: a class may hold a gamma of itself and an allocation
// without every value being the allocation's. The mus assumed closed
// shrink until each assumption holds.
func closedAddresses(p *prover, n int32, web []int32) []bool {
	closed := make([]bool, n)
	assumed := make([]bool, n)
	value := func(nd *Node, op string, kids int) bool {
		return nd.Text == "" && nd.Op == op && len(nd.Kids) == kids
	}
	for i := range n {
		if nd := &p.nodes[i]; value(nd, "mu", 2) {
			if c := p.find(i); c < n && web[c] >= 0 {
				assumed[c] = true
			}
		}
	}
	isClosed := func(k int32) bool {
		c := p.find(k)
		return c < n && closed[c]
	}
	for {
		clear(closed)
		for changed := true; changed; {
			changed = false
			for i := range n {
				c := p.find(i)
				if c >= n || web[c] < 0 || closed[c] {
					continue
				}
				nd := &p.nodes[i]
				var ok bool
				switch {
				case nd.Op == "proj" && nd.Imm == 0 && len(nd.Kids) == 1 && p.nodes[nd.Kids[0]].Op == "alloc":
					ok = true
				case value(nd, "gamma", 3):
					ok = isClosed(nd.Kids[1]) && isClosed(nd.Kids[2])
				case value(nd, "eta", 2):
					ok = isClosed(nd.Kids[1])
				case value(nd, "add", 2):
					ok = p.carries(nd, 0) && isClosed(nd.Kids[0]) || p.carries(nd, 1) && isClosed(nd.Kids[1])
				case value(nd, "mu", 2):
					ok = assumed[c] && isClosed(nd.Kids[0])
				}
				if ok {
					closed[c] = true
					changed = true
				}
			}
		}
		// Each assumed mu needs a member whose operands are closed.
		held := make([]bool, n)
		for i := range n {
			if nd := &p.nodes[i]; value(nd, "mu", 2) && isClosed(nd.Kids[0]) && isClosed(nd.Kids[1]) {
				if c := p.find(i); c < n {
					held[c] = true
				}
			}
		}
		dropped := false
		for c := range n {
			if assumed[c] && !held[c] {
				assumed[c] = false
				dropped = true
			}
		}
		if !dropped {
			return closed
		}
	}
}

// distinctBlocks reports whether base classes x and y address distinct
// blocks: two allocations', or an allocation's and a parameter's.
func (p *prover) distinctBlocks(members *classMembers, x, y int32) bool {
	if e, ok := p.freshBlock(members, y); ok {
		return p.outsideBlock(members, x, e)
	}
	if _, ok := p.freshBlock(members, x); ok {
		return p.isParam(members, y)
	}
	return false
}

// distributeLoad rewrites load(w, gamma(c, b₁, b₂), i) into
// gamma(c, load(w₁, b₁, i), load(w₂, b₂, i)), where w is gamma(c, w₁, w₂)
// when a world choice on the same condition is a member of its class and
// w₁ = w₂ = w otherwise; a load of a base that is no choice over a world
// choice gamma(c, w₁, w₂) becomes gamma(c, load(w₁, b, i), load(w₂, b,
// i)): a load is a function of its operands, so it commutes with a
// choice among them. A load through a phi of pointers so becomes a phi
// of loads, each forwarded on its own path, and so does a load after a
// join of paths that write memory differently.
func (p *prover) distributeLoad(load int32, members *classMembers) bool {
	l := p.nodes[load].Kids
	worldGamma := func(c int32) (int32, bool) {
		return p.memberWith(members, l[0], func(m int32) bool {
			nd := &p.nodes[m]
			return nd.Op == "gamma" && nd.Text == "w" && len(nd.Kids) == 3 && (c < 0 || p.find(nd.Kids[0]) == c)
		}, func(m int32) int32 { return m })
	}
	var c, w1, w2, b1, b2 int32
	if g, ok := p.memberWith(members, l[1], func(m int32) bool {
		nd := &p.nodes[m]
		return nd.Op == "gamma" && nd.Text == "" && len(nd.Kids) == 3
	}, func(m int32) int32 { return m }); ok {
		gk := p.nodes[g].Kids
		c, b1, b2 = gk[0], gk[1], gk[2]
		w1, w2 = l[0], l[0]
		if wg, ok := worldGamma(p.find(c)); ok {
			w1, w2 = p.nodes[wg].Kids[1], p.nodes[wg].Kids[2]
		}
	} else if wg, ok := worldGamma(-1); ok {
		wk := p.nodes[wg].Kids
		c, w1, w2 = wk[0], wk[1], wk[2]
		b1, b2 = l[1], l[1]
	} else {
		return false
	}
	imm, text := p.nodes[load].Imm, p.nodes[load].Text
	x, ok1 := p.addNode("load", imm, text, []int32{w1, b1, l[2]})
	y, ok2 := p.addNode("load", imm, text, []int32{w2, b2, l[2]})
	if !ok1 || !ok2 {
		return false
	}
	d, ok := p.addNode("gamma", 0, "", []int32{c, x, y})
	return ok && p.union(load, d)
}

// loadOverMu rewrites load(w, b, i), with w a world mu_d(w₀, w′) and i
// invariant in the depth-d loop, into mu_d(load(w₀, b₀, i), load(w′,
// b′, i)), where b is a value mu_d(b₀, b′) of the same depth or b₀ = b′
// = b invariant: at a program point every mu of depth d reads the
// current iteration k of the depth-d loop enclosing it, so the load's
// stream is load(w₀, b₀, i) at k = 0 and, at k + 1, the load of the next
// world and base computed at iteration k. A load through a loop header's
// phi of pointers so becomes a phi of loads, each forwarded on its own
// edge, and a load of a word the loop does not write becomes the load
// before the loop.
func (p *prover) loadOverMu(load int32, members *classMembers, variant func(uint64, int32) bool) bool {
	l := p.nodes[load].Kids
	w, ok := p.memberWith(members, l[0], func(m int32) bool {
		nd := &p.nodes[m]
		return nd.Op == "mu" && nd.Text == "w" && len(nd.Kids) == 2
	}, func(m int32) int32 { return m })
	if !ok {
		return false
	}
	depth := p.nodes[w].Imm
	if variant(depth, l[2]) {
		return false
	}
	wk := p.nodes[w].Kids
	b0, b1 := l[1], l[1]
	if variant(depth, l[1]) {
		b, ok := p.memberWith(members, l[1], func(m int32) bool {
			nd := &p.nodes[m]
			return nd.Op == "mu" && nd.Text == "" && nd.Imm == depth && len(nd.Kids) == 2
		}, func(m int32) int32 { return m })
		if !ok {
			return false
		}
		b0, b1 = p.nodes[b].Kids[0], p.nodes[b].Kids[1]
	}
	imm, text := p.nodes[load].Imm, p.nodes[load].Text
	first, ok1 := p.addNode("load", imm, text, []int32{wk[0], b0, l[2]})
	next, ok2 := p.addNode("load", imm, text, []int32{wk[1], b1, l[2]})
	if !ok1 || !ok2 {
		return false
	}
	m, ok := p.addNode("mu", depth, "", []int32{first, next})
	return ok && p.union(load, m)
}

// untrapped unions the world after a checked operation or a division e
// over constant operands with the world before it when the operation
// does not trap on them (bv.EvalOp defines it there): it then only
// returns its value, as the pure form the builder gives such an
// operation with immediate operands.
func (p *prover) untrapped(proj int32, e *Node, constOf func(int32) (uint64, bool)) bool {
	switch e.Op {
	case "addck", "subck", "mulck", "div", "mod":
	default:
		return false
	}
	if len(e.Kids) != 5 {
		return false
	}
	x, ok1 := constOf(e.Kids[1])
	y, ok2 := constOf(e.Kids[2])
	if !ok1 || !ok2 {
		return false
	}
	if _, ok := bv.EvalOp(e.Op, x, y); !ok {
		return false
	}
	return p.union(proj, e.Kids[0])
}

// checkedValue unions the value of a checked operation or a division
// over the world, proj 0 of e, with the operation on its operands: when
// it returns, it returns that value (its pure form folds only where it
// cannot trap).
func (p *prover) checkedValue(proj int32, e *Node) bool {
	op := e.Op
	switch op {
	case "addck":
		op = "add"
	case "subck":
		op = "sub"
	case "mulck":
		op = "mul"
	case "div", "mod":
	default:
		return false
	}
	if len(e.Kids) != 5 {
		return false
	}
	v, ok := p.addNode(op, 0, "", []int32{e.Kids[1], e.Kids[2]})
	return ok && p.union(proj, v)
}

// memoryNeutral reports whether effect node e writes no memory
// (MemoryNeutral).
func memoryNeutral(e *Node) bool {
	arity := 3
	if e.Op == "vector" {
		arity = 5
	}
	return MemoryNeutral(e.Op, e.Imm, e.Text) && len(e.Kids) >= arity
}

// MemoryNeutral reports whether an effect node (op, imm, text) writes no
// memory: a checked operation or a division over the world, which returns
// its value or traps, or a vector reduction or fold, which returns its
// result and stores nothing. The graph builder threads loads past such
// effects.
func MemoryNeutral(op string, imm uint64, text string) bool {
	switch op {
	case "addck", "subck", "mulck", "div", "mod", "idiv":
		return true
	case "vector":
		return imm == 0 && (strings.HasPrefix(text, "reduce-") || strings.HasPrefix(text, "fold-"))
	}
	return false
}

// wordAddr is the word base + 8·(index + off) of a load or store:
// index is a class, or -1 when the index is the constant off alone.
type wordAddr struct {
	base, index int32
	off         uint64
}

// wordAddress normalizes the word b + 8·i: constant multiples of 8 added
// to the base move into the index offset, so b + 8 indexed by -1 is b
// indexed by 0.
func (p *prover) wordAddress(b, i int32, members *classMembers, constOf func(int32) (uint64, bool)) wordAddr {
	a := wordAddr{base: p.find(b), index: p.find(i)}
	if v, ok := constOf(i); ok {
		a.index, a.off = -1, v
	}
	// The chain of displaced bases is short; a cycle (a class holding
	// x + c and, through it, itself) ends it.
	var seenBuf [8]int32
	seen := append(seenBuf[:0], a.base)
	for {
		next, c, ok := p.displacement(members, a.base, constOf)
		if !ok {
			break
		}
		root := p.find(next)
		if slices.Contains(seen, root) {
			break
		}
		seen = append(seen, root)
		a.base, a.off = root, a.off+uint64(int64(c)>>3)
	}
	return a
}

// displacement returns x and c when the first member of class root
// adding a constant multiple c of 8 is x + c (either operand order). The
// answer depends on the round's members and the classes only, so it is
// reused per class root until the next union.
func (p *prover) displacement(members *classMembers, root int32, constOf func(int32) (uint64, bool)) (int32, uint64, bool) {
	memo := members == &p.classes
	if memo {
		if x, c, known := p.displaced.get(root, p.unions); known {
			return x - 1, c, x > 0
		}
	}
	var c uint64
	next, ok := p.memberWith(members, root, func(m int32) bool {
		nd := &p.nodes[m]
		if nd.Op != "add" || len(nd.Kids) != 2 {
			return false
		}
		for _, k := range nd.Kids {
			if v, isConst := constOf(k); isConst && v%8 == 0 {
				c = v
				return true
			}
		}
		return false
	}, func(m int32) int32 {
		nd := &p.nodes[m]
		if v, isConst := constOf(nd.Kids[0]); isConst && v == c {
			return nd.Kids[1]
		}
		return nd.Kids[0]
	})
	if memo {
		x := int32(-1)
		if ok {
			x = next + 1
		}
		p.displaced.put(root, p.unions, x, c)
	}
	return next, c, ok
}

// classMemo memoizes an answer per class root of a round's snapshot
// (val, with aux beside it), valid while the union count is the one it
// was stored at: the answers depend on the round's members and the
// classes only. Classes of nodes added during the round are not kept.
type classMemo struct {
	at  []uint32 // union count + 1 at the store, 0 none
	val []int32
	aux []uint64
}

// reset sizes the memo for the n classes of a round, every entry unknown.
func (m *classMemo) reset(n int32) {
	m.at = resized(m.at, 0, int(n))
	m.val = slices.Grow(m.val[:0], int(n))[:n]
	m.aux = slices.Grow(m.aux[:0], int(n))[:n]
}

// get returns root's entry when it was stored at union count unions.
func (m *classMemo) get(root int32, unions uint32) (int32, uint64, bool) {
	if int(root) >= len(m.at) || m.at[root] != unions+1 {
		return 0, 0, false
	}
	return m.val[root], m.aux[root], true
}

// put stores root's entry at union count unions.
func (m *classMemo) put(root int32, unions uint32, val int32, aux uint64) {
	if int(root) < len(m.at) {
		m.at[root], m.val[root], m.aux[root] = unions+1, val, aux
	}
}

const (
	wordsUnknown = iota
	wordsEqual
	wordsDistinct
)

// sameWord decides whether two word addresses over one base are the same
// word: indices that differ by a constant d are distinct words exactly
// when 8·d ≠ 0 modulo 2⁶⁴.
func (p *prover) sameWord(x, y wordAddr) int {
	if x.base != y.base || x.index != y.index {
		return wordsUnknown
	}
	if (x.off-y.off)<<3 == 0 {
		return wordsEqual
	}
	return wordsDistinct
}

// forwardSlot is forwardLoad for slotload(w, off) over slotstore(w0, off', v).
func (p *prover) forwardSlot(load int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	l := p.nodes[load].Kids
	st, ok := p.memberWith(members, l[0], func(m int32) bool { return p.nodes[m].Op == "slotstore" }, func(m int32) int32 { return m })
	if !ok {
		return false
	}
	s := p.nodes[st].Kids
	if p.find(s[1]) == p.find(l[1]) {
		return p.union(load, s[2])
	}
	vi, ok1 := constOf(l[1])
	vs, ok2 := constOf(s[1])
	if !ok1 || !ok2 || vi == vs {
		return false
	}
	earlier, ok := p.addNode("slotload", 0, "", []int32{s[0], l[1]})
	return ok && p.union(load, earlier)
}

// collapseStore rewrites store(w, b, i, v2) over w the world after
// store(w0, b, i, v1) into store(w0, b, i, v2) (slotstore alike); prior
// finds the earlier store of a world class.
func (p *prover) collapseStore(id int32, prior func(int32) (int32, bool)) bool {
	k := p.nodes[id].Kids
	st, ok := prior(k[0])
	if !ok {
		return false
	}
	s := p.nodes[st].Kids
	last := len(k) - 1
	if p.nodes[id].Op == "store" {
		last = 3
	}
	for j := 1; j < last; j++ {
		if p.find(s[j]) != p.find(k[j]) {
			return false
		}
	}
	kids := slices.Clone(k)
	kids[0] = s[0]
	merged, ok := p.addNode(p.nodes[id].Op, p.nodes[id].Imm, p.nodes[id].Text, kids)
	return ok && p.union(id, merged)
}

// variance returns variant(d, x): whether a mu of depth d is reachable
// from node x other than through an eta of depth d (which leaves that
// loop). Computed per depth as a least fixpoint by reverse propagation
// from the depth-d mus, so cycles through other loops are exact.
func (p *prover) variance() func(d uint64, x int32) bool {
	// Snapshot the original nodes. Only a value eta needs reverse edges,
	// and straight-line graphs never ask for them.
	nodes := p.nodes
	var offsets []int
	var users []int32
	byDepth := map[uint64][]bool{}
	return func(d uint64, x int32) bool {
		v, ok := byDepth[d]
		if !ok {
			if offsets == nil {
				offsets = slices.Grow(p.varOffsets[:0], len(nodes)+1)[:len(nodes)+1]
				clear(offsets)
				for i := range nodes {
					for _, k := range nodes[i].Kids {
						offsets[k]++
					}
				}
				total := 0
				for i, count := range offsets {
					total += count
					offsets[i] = total
				}
				// Fill rows backward so users retain their node order.
				users = slices.Grow(p.varUsers[:0], total)[:total]
				p.varOffsets, p.varUsers = offsets, users
				for i := len(nodes) - 1; i >= 0; i-- {
					for _, k := range nodes[i].Kids {
						offsets[k]--
						users[offsets[k]] = int32(i)
					}
				}
			}
			v = make([]bool, len(p.nodes))
			var stack []int32
			for i := range p.nodes {
				if p.nodes[i].Op == "mu" && p.nodes[i].Imm == d {
					v[i] = true
					stack = append(stack, int32(i))
				}
			}
			for len(stack) > 0 {
				n := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if int(n) >= len(nodes) {
					continue // a mu the rules added this round has no recorded users
				}
				for _, u := range users[offsets[n]:offsets[n+1]] {
					un := &p.nodes[u]
					if v[u] || un.Op == "eta" && un.Imm == d {
						continue
					}
					v[u] = true
					stack = append(stack, u)
				}
			}
			byDepth[d] = v
		}
		return int(x) >= len(v) || v[x]
	}
}

// ring unions the add/sub/mul/shl-by-constant nodes among the first n
// whose ring normal forms are equal, their non-ring operands named by
// class (bv.RingKey).
func (p *prover) ring(n int32, members *classMembers) bool {
	konst := &p.konst
	isRing := func(m int32) bool {
		nd := &p.nodes[m]
		switch nd.Op {
		case "add", "sub", "mul":
			return len(nd.Kids) == 2
		case "shl":
			_, ok := konst.at(p.find(nd.Kids[1]))
			return len(nd.Kids) == 2 && ok
		}
		return false
	}
	memo := map[int32]*bv.Expr{}
	onStack := map[int32]bool{}
	atoms := map[int32]*bv.Expr{}
	names := map[*bv.Expr]string{}
	atom := func(c int32) *bv.Expr {
		if e, ok := atoms[c]; ok {
			return e
		}
		e := bv.Var(int(c))
		atoms[c] = e
		names[e] = "c" + strconv.Itoa(int(c))
		return e
	}
	var classExpr func(c int32) *bv.Expr
	var nodeExpr func(m int32) *bv.Expr
	nodeExpr = func(m int32) *bv.Expr {
		nd := &p.nodes[m]
		a := classExpr(nd.Kids[0])
		if nd.Op == "shl" {
			v, _ := konst.at(p.find(nd.Kids[1]))
			return bv.Shift("shl", a, v&63)
		}
		return bv.Bin(nd.Op, a, classExpr(nd.Kids[1]))
	}
	classExpr = func(c int32) *bv.Expr {
		c = p.find(c)
		if v, ok := konst.at(c); ok {
			return bv.Const(v)
		}
		if e, ok := memo[c]; ok {
			return e
		}
		if onStack[c] {
			return atom(c)
		}
		e := atom(c)
		for link := members.first(c); link != 0; link = members.next[link-1] {
			m := link - 1
			if isRing(m) {
				onStack[c] = true
				e = nodeExpr(m)
				onStack[c] = false
				break
			}
		}
		memo[c] = e
		return e
	}
	// Only atom variables are non-ring subterms of these expressions.
	name := func(e *bv.Expr) string { return names[e] }
	byKey := map[string]int32{}
	changed := false
	for i := range n {
		if !isRing(i) {
			continue
		}
		k, ok := bv.RingKey(nodeExpr(i), name)
		if !ok {
			continue
		}
		if j, seen := byKey[k]; seen {
			changed = p.union(i, j) || changed
		} else {
			byKey[k] = i
		}
		if v, ok := ringConst(k); ok {
			if c, ok := p.addNode("const", v, "", nil); ok {
				changed = p.union(i, c) || changed
			}
		}
		if c, ok := ringAtom(k); ok {
			changed = p.union(i, c) || changed
		}
	}
	return changed
}

// ringAtom recognizes the RingKey of a single atom with coefficient 1:
// the node equals that class.
func ringAtom(k string) (int32, bool) {
	rest, ok := strings.CutPrefix(k, "c")
	if !ok {
		return 0, false
	}
	digits, ok := strings.CutSuffix(rest, ":1;")
	if !ok {
		return 0, false
	}
	c, err := strconv.ParseInt(digits, 10, 32)
	return int32(c), err == nil
}

// ringConst recognizes the RingKey of a constant polynomial.
func ringConst(k string) (uint64, bool) {
	if k == "" {
		return 0, true
	}
	if len(k) < 3 || k[0] != ':' || k[len(k)-1] != ';' {
		return 0, false
	}
	for _, c := range k[1 : len(k)-1] {
		if c == ';' || c == ':' {
			return 0, false
		}
	}
	v, err := strconv.ParseUint(k[1:len(k)-1], 16, 64)
	return v, err == nil
}

// congruenceScratch is reused across normalization rounds of one proof.
type congruenceScratch struct {
	seen    chainTable // hash → one-based ID of the last node with it
	next    []int32
	offsets []int
	kids    []int32
}

// congruence rehashes every node over its operand classes (commutative
// operands sorted) and unions collisions, egg-style.
func (p *prover) congruence() bool {
	// Most hashes have one entry. Keep its ID inline and use the dense
	// links only for distinct nodes that share a hash.
	w := &p.congruenceWork
	n := len(p.nodes)
	seen := &w.seen
	seen.reset(n)
	next := slices.Grow(w.next[:0], n)[:n]
	// Every live link in next is written this round. Operand ranges are
	// rebuilt in node order, starting at offset zero.
	off := slices.Grow(w.offsets[:0], n+1)[:n+1]
	off[0] = 0
	canon := w.kids[:0]
	changed := false
	for i := range p.nodes {
		nd := &p.nodes[i]
		start := len(canon)
		for _, k := range nd.Kids {
			canon = append(canon, p.find(k))
		}
		off[i+1] = len(canon)
		kids := canon[start:]
		if c := CommutedPair(nd.Op, len(kids)); c >= 0 && kids[c+1] < kids[c] {
			kids[c], kids[c+1] = kids[c+1], kids[c]
		}
		if nd.Op == "choice" {
			sortChoicePairs(kids)
		}
		h := hashKids(p.headerHashes[i], kids)
		slot := seen.slot(h)
		head := seen.headAt(slot)
		found := false
		for link := head; link != 0; link = next[link-1] {
			j := link - 1
			if sameNode(&p.nodes[j], canon[off[j]:off[j+1]], nd, kids) {
				changed = p.union(int32(i), j) || changed
				found = true
				break
			}
		}
		if !found {
			next[i] = head
			seen.setHead(slot, h, int32(i)+1)
		}
	}
	w.next, w.offsets, w.kids = next, off, canon
	return changed
}

func appendBisimLabel(out []byte, n *Node) []byte {
	out = append(out, n.Op...)
	out = append(out, 0)
	out = strconv.AppendUint(out, n.Imm, 16)
	out = append(out, 0)
	out = append(out, n.Text...)
	out = append(out, 0)
	return strconv.AppendInt(out, int64(len(n.Kids)), 10)
}

func compareBisimLabels(a, b *Node) int {
	if a.Op == b.Op && a.Imm == b.Imm && a.Text == b.Text && len(a.Kids) == len(b.Kids) {
		return 0
	}
	if a.Op != b.Op && strings.IndexByte(a.Op, 0) < 0 && strings.IndexByte(b.Op, 0) < 0 {
		return strings.Compare(a.Op, b.Op)
	}
	// Use the refinement's label order, including lexical numeric order.
	var left, right [64]byte
	return bytes.Compare(appendBisimLabel(left[:0], a), appendBisimLabel(right[:0], b))
}

func equalBisimLabels(a, b *Node) bool {
	if a.Op == b.Op {
		return a.Imm == b.Imm && a.Text == b.Text && len(a.Kids) == len(b.Kids)
	}
	return compareBisimLabels(a, b) == 0
}

// bisimPairFind follows one-based links; nonpositive entries are root ranks.
func bisimPairFind(parent []int32, x int32) int32 {
	for parent[x] > 0 {
		y := parent[x] - 1
		if parent[y] > 0 {
			parent[x] = parent[y]
		}
		x = y
	}
	return x
}

func (p *prover) bisimOperands(rep, kids []int32, commute bool) (a, b int32, tied bool) {
	a, b = p.find(kids[0]), p.find(kids[1])
	if commute && a != b {
		c := compareBisimLabels(&p.nodes[rep[a]], &p.nodes[rep[b]])
		tied = c == 0
		if c > 0 || tied && a > b {
			a, b = b, a
		}
	}
	return a, b, tied
}

// orderedBisimilar tests only the initial operand order, following the
// equivalence obligations from the two roots (Hopcroft–Karp). Matching
// pairs are merged, so the outgoing edges of a losing class are charged
// once. A class on a cycle that does not descend (bad, by class) is
// related to no other. A mismatch is final only if the walk has not used
// a commutative choice between equally labelled successors.
func (p *prover) orderedBisimilar(rep []int32, bad []bool, a, b int32) (equal, decided bool) {
	if bad[a] || bad[b] || !equalBisimLabels(&p.nodes[rep[a]], &p.nodes[rep[b]]) {
		return false, true
	}
	var small [64]int32
	parent := small[:min(len(p.nodes), len(small))]
	if len(p.nodes) > len(small) {
		parent = make([]int32, len(p.nodes))
	}
	type pair struct{ a, b int32 }
	var stack [16]pair
	pending := append(stack[:0], pair{a, b})
	ambiguous := false
	for len(pending) > 0 {
		cur := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if cur.a == cur.b {
			continue
		}
		x, y := bisimPairFind(parent, cur.a), bisimPairFind(parent, cur.b)
		if x == y {
			continue
		}
		na, nb := &p.nodes[rep[cur.a]], &p.nodes[rep[cur.b]]
		if bad[cur.a] || bad[cur.b] || !equalBisimLabels(na, nb) {
			return false, !ambiguous
		}
		if parent[x] > parent[y] {
			x, y = y, x
		}
		if parent[x] == parent[y] {
			parent[x]--
		}
		parent[y] = x + 1
		if c := CommutedPair(na.Op, len(na.Kids)); c >= 0 {
			a0, a1, at := p.bisimOperands(rep, na.Kids[c:c+2], true)
			b0, b1, bt := p.bisimOperands(rep, nb.Kids[c:c+2], true)
			ambiguous = ambiguous || at || bt
			pending = append(pending, pair{a0, b0}, pair{a1, b1})
		}
		for k, kid := range na.Kids {
			if c := CommutedPair(na.Op, len(na.Kids)); c >= 0 && (k == c || k == c+1) {
				continue
			}
			x, y := p.find(kid), p.find(nb.Kids[k])
			if x != y {
				pending = append(pending, pair{x, y})
			}
		}
	}
	return true, true
}

// bisimilar decides whether the classes of a and b are bisimilar in the
// quotient graph: states are classes labelled by their representative's
// (Op, Imm, Text, arity), the k-th transition goes to the class of the
// representative's k-th operand, except that a state on a cycle that does
// not descend (bisim.go) is related to no other. When the initial order
// is inconclusive, refine the partition to resolve ties among
// commutative operands.
func (p *prover) bisimilar(a, b int32) bool {
	aRoot, bRoot := p.find(a), p.find(b)
	if aRoot == bRoot {
		return true
	}
	// A member bound to its own class (selfBound) comes after all others.
	rank := func(i int32) int {
		r := 2
		switch p.nodes[i].Op {
		case "const":
			r = 0
		case "param":
			r = 1
		}
		if p.selfBound(i) {
			r += 3
		}
		return r
	}
	rep := make([]int32, len(p.nodes))
	for i := range rep {
		rep[i] = -1
	}
	for i := range p.nodes {
		id := int32(i)
		r := p.find(id)
		if cur := rep[r]; cur < 0 || rank(id) < rank(cur) {
			rep[r] = id
		}
	}
	if !equalBisimLabels(&p.nodes[rep[aRoot]], &p.nodes[rep[bRoot]]) {
		return false
	}

	// States are the classes reachable from a and b through their
	// representatives' operands, numbered in ascending class order.
	seen := make([]bool, len(p.nodes))
	stack := []int32{aRoot, bRoot}
	seen[stack[0]], seen[stack[1]] = true, true
	nEdges := 0
	for len(stack) > 0 {
		c := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		kids := p.nodes[rep[c]].Kids
		nEdges += len(kids)
		for _, k := range kids {
			if k = p.find(k); !seen[k] {
				seen[k] = true
				stack = append(stack, k)
			}
		}
	}
	var roots []int32
	state := make([]int, len(p.nodes))
	for c := range seen {
		if seen[c] {
			state[c] = len(roots)
			roots = append(roots, int32(c))
		}
	}
	n := len(roots)
	// The representatives' operand edges and their moves, to find the
	// states on a cycle that does not descend: each is related to no
	// other state, so it has a label of its own.
	kidStart := make([]int32, n+1)
	kids := make([]int32, 0, nEdges)
	moves := make([]loopMove, 0, nEdges)
	for s, r := range roots {
		nd := &p.nodes[rep[r]]
		kidStart[s] = int32(len(kids))
		for k, kid := range nd.Kids {
			kids, moves = append(kids, int32(state[p.find(kid)])), append(moves, moveOf(nd, k))
		}
	}
	kidStart[n] = int32(len(kids))
	badState := make([]bool, n)
	var descent descentScratch
	descent.markUndescending(kidStart, kids, moves, badState)
	bad := make([]bool, len(p.nodes))
	for s, r := range roots {
		bad[r] = badState[s]
	}
	if equal, decided := p.orderedBisimilar(rep, bad, aRoot, bRoot); decided {
		return equal
	}
	labels := make([]string, n)
	delta := make([][]int, n)
	edges := make([]int, nEdges)
	var labelBuf strings.Builder
	labelBuf.Grow(16 * n)
	var label [64]byte
	symbols := 0
	for s, r := range roots {
		nd := &p.nodes[rep[r]]
		start := labelBuf.Len()
		labelBuf.Write(appendBisimLabel(label[:0], nd))
		if badState[s] {
			// appendBisimLabel ends in the arity's digits.
			labelBuf.WriteByte(1)
			labelBuf.WriteString(strconv.Itoa(s))
		}
		labels[s] = labelBuf.String()[start:]
		arity := len(nd.Kids)
		delta[s], edges = edges[:arity:arity], edges[arity:]
		for k := range arity {
			delta[s][k] = int(kids[kidStart[s]+int32(k)])
		}
		symbols = max(symbols, arity)
	}
	sa, sb := state[aRoot], state[bRoot]
	// Commutative operands are first ordered by their own labels, which
	// bisimilar states share, so x+1 and 1+y match when x ~ y.
	var commut [][]int
	for s, r := range roots {
		if c := CommutedPair(p.nodes[rep[r]].Op, len(delta[s])); c >= 0 {
			d := delta[s][c : c+2]
			if labels[d[0]] == labels[d[1]] && d[0] != d[1] {
				commut = append(commut, d)
			}
			if labels[d[1]] < labels[d[0]] || labels[d[1]] == labels[d[0]] && d[1] < d[0] {
				d[0], d[1] = d[1], d[0]
			}
		}
	}
	// Order ties by state ID just as the stable sort of the original
	// state order did. All rounds restart from this same label order.
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if c := strings.Compare(labels[a], labels[b]); c != 0 {
			return c
		}
		return a - b
	})
	work := make([]int, 4*n)
	elems, pos := work[:n], work[n:2*n]
	blockOf, count := work[2*n:3*n], work[3*n:]
	var targets, start, end, marked []int
	// The incoming edges of target t are inKeys[inStart[t]:inStart[t+1]],
	// keyed symbol·n + source and ascending, so bucket (symbol, target)
	// lists its sources in ascending order. Operand swaps rebuild them.
	inStart := make([]int, n+1)
	inKeys := make([]int, nEdges)
	cursor := make([]int, n)
	bucket := func(k, t int) []int {
		in := inKeys[inStart[t]:inStart[t+1]]
		lo, _ := slices.BinarySearch(in, k*n)
		hi, _ := slices.BinarySearch(in[lo:], (k+1)*n)
		return in[lo : lo+hi]
	}
	// A splitter is queued only for a symbol with an edge into its
	// block: one without has no sources and splits nothing, and blocks
	// only shrink, so leaving it out changes no split (nor the order of
	// the others). symbolsInto lists the symbols with an edge into
	// states, ascending.
	var syms []int
	symbolsInto := func(states []int) []int {
		syms = syms[:0]
		for _, t := range states {
			for _, key := range inKeys[inStart[t]:inStart[t+1]] {
				syms = append(syms, key/n)
			}
		}
		slices.Sort(syms)
		return slices.Compact(syms)
	}
	type splitter struct{ block, symbol int }
	var queue []splitter
	// inQueue holds a bit per (block, symbol), words per block.
	words := (symbols + 63) / 64
	inQueue := make([]uint64, n*words)
	refine := func() {
		clear(inStart)
		for _, d := range delta {
			for _, t := range d {
				inStart[t+1]++
			}
		}
		for t := range n {
			inStart[t+1] += inStart[t]
		}
		copy(cursor, inStart[:n])
		for s, d := range delta {
			for k, t := range d {
				inKeys[cursor[t]] = k*n + s
				cursor[t]++
			}
		}
		for t := range n {
			if in := inKeys[inStart[t]:inStart[t+1]]; len(in) > 1 {
				slices.Sort(in)
			}
		}

		// Partition: elems grouped by block, blocks [start, end).
		copy(elems, order)
		start, end = start[:0], end[:0]
		for i, s := range elems {
			pos[s] = i
			if i == 0 || labels[s] != labels[elems[i-1]] {
				start = append(start, i)
				end = append(end, i)
			}
			blockOf[s] = len(start) - 1
			end[len(end)-1] = i + 1
		}
		queue = queue[:0]
		next := 0
		queued := func(s splitter) bool {
			return inQueue[s.block*words+s.symbol/64]&(1<<(s.symbol%64)) != 0
		}
		push := func(s splitter) {
			w, bit := s.block*words+s.symbol/64, uint64(1)<<(s.symbol%64)
			if inQueue[w]&bit == 0 {
				inQueue[w] |= bit
				// Reclaim consumed entries when they can pay for moving
				// the live suffix. Keep the exact FIFO order.
				if len(queue) == cap(queue) && next >= len(queue)-next {
					queue = queue[:copy(queue, queue[next:])]
					next = 0
				}
				queue = append(queue, s)
			}
		}
		for blk := range start {
			for _, k := range symbolsInto(elems[start[blk]:end[blk]]) {
				push(splitter{blk, k})
			}
		}
		clear(count)
		marked = marked[:0]
		for next < len(queue) {
			sp := queue[next]
			next++
			inQueue[sp.block*words+sp.symbol/64] &^= 1 << (sp.symbol % 64)
			// Marking sources may reorder the active target block.
			targets = append(targets[:0], elems[start[sp.block]:end[sp.block]]...)
			for _, blk := range marked {
				count[blk] = 0
			}
			marked = marked[:0]
			for _, t := range targets {
				for _, key := range bucket(sp.symbol, t) {
					s := key - sp.symbol*n
					blk := blockOf[s]
					// Move s into the marked prefix of its block.
					if pos[s] < start[blk]+count[blk] {
						continue
					}
					if count[blk] == 0 {
						marked = append(marked, blk)
					}
					dst := start[blk] + count[blk]
					other := elems[dst]
					elems[dst], elems[pos[s]] = s, other
					pos[other], pos[s] = pos[s], dst
					count[blk]++
				}
			}
			slices.Sort(marked)
			for _, blk := range marked {
				c := count[blk]
				if c == end[blk]-start[blk] {
					continue
				}
				nb := len(start)
				start = append(start, start[blk])
				end = append(end, start[blk]+c)
				start[blk] += c
				for _, s := range elems[start[nb]:end[nb]] {
					blockOf[s] = nb
				}
				// Per symbol: the new block when the old one is queued or
				// the new one is the smaller, else the old one.
				if end[nb]-start[nb] <= end[blk]-start[blk] {
					for _, k := range symbolsInto(elems[start[nb]:end[nb]]) {
						push(splitter{nb, k})
					}
					continue
				}
				ks := symbolsInto(elems[start[blk]:end[blk]])
				for w, word := range inQueue[blk*words : (blk+1)*words] {
					for ; word != 0; word &= word - 1 {
						ks = append(ks, w*64+bits.TrailingZeros64(word))
					}
				}
				slices.Sort(ks)
				for _, k := range slices.Compact(ks) {
					if queued(splitter{blk, k}) {
						push(splitter{nb, k})
					} else {
						push(splitter{blk, k})
					}
				}
			}
		}
	}
	refine()
	// Operands with equal labels may still be ordered wrongly; any order
	// of a commutative operation is valid, so re-sort them by their
	// blocks and refine again until fixpoint or an orientation cycle.
	orientHash := func() uint64 {
		h := uint64(fnvOffset)
		for _, d := range commut {
			h = (h ^ uint64(d[0])) * fnvPrime
			h = (h ^ uint64(d[1])) * fnvPrime
		}
		return h
	}
	seenOrient := map[uint64]bool{orientHash(): true}
	for range max(4, len(commut)+1) {
		if blockOf[sa] == blockOf[sb] {
			return true
		}
		swapped := false
		for _, d := range commut {
			if blockOf[d[1]] < blockOf[d[0]] || blockOf[d[1]] == blockOf[d[0]] && d[1] < d[0] {
				d[0], d[1] = d[1], d[0]
				swapped = true
			}
		}
		if !swapped {
			break
		}
		h := orientHash()
		if seenOrient[h] {
			break
		}
		seenOrient[h] = true
		refine()
	}
	return blockOf[sa] == blockOf[sb]
}
