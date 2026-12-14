package vg

import (
	"bytes"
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

// commutedPair returns the index of the first of the two operands of an
// op node with arity operands that commute, or -1: both operands of a
// commutative pure operation, and the two arguments (after the world) of
// a checked add or multiply.
func commutedPair(op string, arity int) int {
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
	hash           map[uint64]int32 // one-based node ID of the head
	chain          []int32          // next node with the same hash, one-based
	parent         []int32
	budget         int
	constants      map[int32]uint64
	classes        classMembers
	congruenceWork congruenceScratch
	folded         map[int32]bool         // mus the fold-split rule rewrote (loops.go)
	bounded        map[[2]int32]bool      // bounded-index facts decided (loops.go)
	unfoldDone     map[int32]bool         // etas unfolded (loops.go)
	unfoldDepth    map[int32]int          // iterations an unfolded eta is shifted
	unfoldMemo     map[uint64]*unfoldMemo // sigma and tau per loop depth
	byOp           map[opClass][]int32
	flipOf         map[int32]int32 // class of x ⊕ 2⁶³ → x, per round (loops.go)    // members by operation and class (loops.go)
}

var proofPool = sync.Pool{New: func() any { return new(prover) }}

func releaseProver(p *prover) {
	if len(p.nodes) > 8<<10 || cap(p.congruenceWork.kids) > 64<<10 {
		return
	}
	// The remaining scratch is numeric. Do not retain the source graph
	// or the nodes and operand storage created during the proof.
	p.nodes = nil
	proofPool.Put(p)
}

// The node budget alone does not bound the cost of repeated full-graph
// scans tightly: cyclic rewrites can expose one new term per round.
const maxPasses = 16

// Stats reports convergence and resource usage of one value-graph proof.
type Stats struct {
	Rounds          int
	Nodes           int
	Converged       bool
	BudgetExhausted bool
}

// Prove reports whether nodes a and b of g denote the same value: g is
// normalized to a fixpoint (at most maxPasses rounds, at most budget
// nodes) by constant folding, gamma, invariant mu and eta, memory
// forwarding, ring normalization, fingerprint-then-prove bit-level
// identities (fingerprint.go) and congruence, and the two classes are
// then compared by the coarsest bisimulation of the quotient graph. Every
// step is deterministic, so a checker re-running Prove gets the same
// answer. g itself is not modified.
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
	p.nodes, p.budget, p.graph = g.Nodes[:n:n], budget, int32(n)
	clear(p.folded)
	clear(p.bounded)
	clear(p.unfoldDone)
	clear(p.unfoldDepth)
	clear(p.unfoldMemo)
	p.headerHashes = slices.Grow(p.headerHashes[:0], n)[:n]
	p.parent = slices.Grow(p.parent[:0], n)[:n]
	p.chain = slices.Grow(p.chain[:0], n)[:n]
	if p.hash == nil {
		p.hash = make(map[uint64]int32, n)
	} else {
		clear(p.hash)
	}
	for i := range p.nodes {
		n := &p.nodes[i]
		header := nodeHeaderHash(n)
		p.headerHashes[i] = header
		h := hashKids(header, n.Kids)
		head := p.hash[h]
		if _, dup := p.lookup(n, head); !dup {
			p.chain[i] = head
			p.hash[h] = int32(i) + 1
		}
		p.parent[i] = int32(i)
	}
	var st Stats
	// Defer global bisimulation and fingerprint proofs until the cheap
	// rules stall, but give them a turn even if the graph keeps growing.
	for round := range maxPasses {
		st.Rounds = round + 1
		changed := p.pass(false)
		if p.find(a) == p.find(b) {
			st.Nodes = len(p.nodes)
			st.Converged = true
			return true, st
		}
		if changed && round+1 < maxPasses {
			continue
		}
		fullChanged := p.pass(true)
		if p.find(a) == p.find(b) {
			st.Nodes = len(p.nodes)
			st.Converged = true
			return true, st
		}
		if !fullChanged {
			st.Converged = true
			break
		}
	}
	st.Nodes = len(p.nodes)
	st.BudgetExhausted = len(p.nodes) >= budget || (!st.Converged && st.Rounds >= maxPasses)
	return p.bisimilar(a, b), st
}

func (p *prover) find(x int32) int32 {
	for p.parent[x] != x {
		p.parent[x] = p.parent[p.parent[x]]
		x = p.parent[x]
	}
	return x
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
	return true
}

// add returns the node equal to n over its operands' classes, adding it
// within the budget; ok is false when the budget is exhausted.
func (p *prover) add(n Node) (int32, bool) {
	// Operands are named by their classes, so a rule re-deriving a node
	// from other members of the same classes finds it again instead of
	// growing the graph every round.
	if len(n.Kids) > 0 {
		kids := make([]int32, len(n.Kids))
		for i, k := range n.Kids {
			kids[i] = p.find(k)
		}
		if c := commutedPair(n.Op, len(kids)); c >= 0 && kids[c+1] < kids[c] {
			kids[c], kids[c+1] = kids[c+1], kids[c]
		}
		n.Kids = kids
	}
	header := nodeHeaderHash(&n)
	h := hashKids(header, n.Kids)
	head := p.hash[h]
	if id, ok := p.lookup(&n, head); ok {
		return id, true
	}
	if len(p.nodes) >= p.budget {
		return 0, false
	}
	id := int32(len(p.nodes))
	p.nodes = append(p.nodes, n)
	p.headerHashes = append(p.headerHashes, header)
	p.parent = append(p.parent, id)
	p.chain = append(p.chain, head)
	p.hash[h] = id + 1
	return id, true
}

// classMembers is a snapshot of the classes at the start of a round.
// Heads and links are one-based, and members are visited in node order.
// Nodes introduced during the round have no members in this snapshot.
type classMembers struct {
	heads, next []int32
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
	konst := p.constants
	if konst == nil {
		konst = make(map[int32]uint64)
		p.constants = konst
	} else {
		clear(konst)
	}
	members := &p.classes
	members.heads = append(members.heads[:0], make([]int32, n)...)
	members.next = slices.Grow(members.next[:0], int(n))[:n]
	for i := n - 1; i >= 0; i-- {
		r := p.find(i)
		members.next[i], members.heads[r] = members.heads[r], i+1
		if p.nodes[i].Op == "const" {
			// Keep the last constant in node order.
			if _, ok := konst[r]; !ok {
				konst[r] = p.nodes[i].Imm
			}
		}
	}
	if fingerprint {
		changed = p.fingerprint(n, konst, members)
		changed = p.bisimUnion() || changed
		return p.congruence() || changed
	}
	constOf := func(x int32) (uint64, bool) {
		v, ok := konst[p.find(x)]
		return v, ok
	}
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
					if c, ok := p.add(Node{Op: "const", Imm: v}); ok {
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
		case nd.Op == "load" && len(k) == 3:
			changed = p.forwardLoad(i, members, constOf) || changed
		case nd.Op == "store" && len(k) >= 4:
			changed = p.collapseStore(i, func(w int32) (int32, bool) {
				return p.memberWith(members, w, func(m int32) bool {
					return p.nodes[m].Op == "proj" && p.nodes[m].Imm == 1 && len(p.nodes[m].Kids) == 1 &&
						p.nodes[p.nodes[m].Kids[0]].Op == "store"
				}, func(m int32) int32 { return p.nodes[m].Kids[0] })
			}) || changed
		case nd.Op == "slotload" && len(k) == 2:
			changed = p.forwardSlot(i, members, constOf) || changed
		case nd.Op == "slotstore" && len(k) == 3:
			changed = p.collapseStore(i, func(w int32) (int32, bool) {
				return p.memberWith(members, w, func(m int32) bool { return p.nodes[m].Op == "slotstore" }, func(m int32) int32 { return m })
			}) || changed
		}
	}
	changed = p.loops(n, members, constOf, variant) || changed
	changed = p.ring(n, konst, members) || changed
	r := p.newGammaRules(konst, members)
	changed = p.booleans(n, r) || changed
	changed = p.flatten(n, r) || changed
	changed = p.gammas(n, r) || changed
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

// forwardLoad rewrites load(w, b, i) when w is the world after
// store(w0, b', i', v, …): when the two words are one (wordAddress) the
// value is v; when they are distinct words the load reads w0 instead. A
// world after an effect that writes no memory (memoryNeutral) is read
// as the world before it: the effect either leaves memory as it was or
// traps, and then the load never runs.
func (p *prover) forwardLoad(load int32, members *classMembers, constOf func(int32) (uint64, bool)) bool {
	l := p.nodes[load].Kids
	if len(l) < 3 {
		return false
	}
	if w0, ok := p.memberWith(members, l[0], func(m int32) bool {
		mn := &p.nodes[m]
		return mn.Op == "proj" && mn.Imm == 1 && len(mn.Kids) == 1 && memoryNeutral(&p.nodes[mn.Kids[0]])
	}, func(m int32) int32 { return p.nodes[p.nodes[m].Kids[0]].Kids[0] }); ok {
		kids := slices.Clone(l)
		kids[0] = w0
		earlier, ok := p.add(Node{Op: "load", Imm: p.nodes[load].Imm, Text: p.nodes[load].Text, Kids: kids})
		return ok && p.union(load, earlier)
	}
	st, ok := p.memberWith(members, l[0], func(m int32) bool {
		mn := &p.nodes[m]
		return mn.Op == "proj" && mn.Imm == 1 && len(mn.Kids) == 1 && p.nodes[mn.Kids[0]].Op == "store"
	}, func(m int32) int32 { return p.nodes[m].Kids[0] })
	if !ok {
		return false
	}
	s := p.nodes[st].Kids
	switch p.sameWord(p.wordAddress(l[1], l[2], members, constOf), p.wordAddress(s[1], s[2], members, constOf)) {
	case wordsEqual:
		return p.union(load, s[3])
	case wordsDistinct:
		kids := slices.Clone(l)
		kids[0] = s[0]
		earlier, ok := p.add(Node{Op: "load", Imm: p.nodes[load].Imm, Text: p.nodes[load].Text, Kids: kids})
		return ok && p.union(load, earlier)
	}
	return false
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
	v, ok := p.add(Node{Op: op, Kids: []int32{e.Kids[1], e.Kids[2]}})
	return ok && p.union(proj, v)
}

// memoryNeutral reports whether effect node e writes no memory: a checked
// operation or a division over the world, which returns its value or
// traps.
func memoryNeutral(e *Node) bool {
	switch e.Op {
	case "addck", "subck", "mulck", "div", "mod", "idiv":
		return len(e.Kids) >= 3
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
	seen := map[int32]bool{a.base: true}
	for {
		var c uint64
		next, ok := p.memberWith(members, a.base, func(m int32) bool {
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
		if !ok {
			break
		}
		root := p.find(next)
		if seen[root] {
			break
		}
		seen[root] = true
		a.base, a.off = root, a.off+uint64(int64(c)>>3)
	}
	return a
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
	earlier, ok := p.add(Node{Op: "slotload", Kids: []int32{s[0], l[1]}})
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
	merged, ok := p.add(Node{Op: p.nodes[id].Op, Imm: p.nodes[id].Imm, Text: p.nodes[id].Text, Kids: kids})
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
				offsets = make([]int, len(nodes)+1)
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
				users = make([]int32, total)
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
func (p *prover) ring(n int32, konst map[int32]uint64, members *classMembers) bool {
	isRing := func(m int32) bool {
		nd := &p.nodes[m]
		switch nd.Op {
		case "add", "sub", "mul":
			return len(nd.Kids) == 2
		case "shl":
			_, ok := konst[p.find(nd.Kids[1])]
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
			return bv.Shift("shl", a, konst[p.find(nd.Kids[1])]&63)
		}
		return bv.Bin(nd.Op, a, classExpr(nd.Kids[1]))
	}
	classExpr = func(c int32) *bv.Expr {
		c = p.find(c)
		if v, ok := konst[c]; ok {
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
			if c, ok := p.add(Node{Op: "const", Imm: v}); ok {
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
	seen    map[uint64]int32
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
	if w.seen == nil {
		w.seen = make(map[uint64]int32, n)
	} else {
		clear(w.seen)
	}
	seen := w.seen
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
		if c := commutedPair(nd.Op, len(kids)); c >= 0 && kids[c+1] < kids[c] {
			kids[c], kids[c+1] = kids[c+1], kids[c]
		}
		if nd.Op == "choice" {
			sortChoicePairs(kids)
		}
		h := hashKids(p.headerHashes[i], kids)
		head := seen[h]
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
			next[i], seen[h] = head, int32(i)+1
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
// once. A mismatch is final only if the walk has not used a commutative
// choice between equally labelled successors.
func (p *prover) orderedBisimilar(rep []int32, a, b int32) (equal, decided bool) {
	if !equalBisimLabels(&p.nodes[rep[a]], &p.nodes[rep[b]]) {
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
		if !equalBisimLabels(na, nb) {
			return false, !ambiguous
		}
		if parent[x] > parent[y] {
			x, y = y, x
		}
		if parent[x] == parent[y] {
			parent[x]--
		}
		parent[y] = x + 1
		if c := commutedPair(na.Op, len(na.Kids)); c >= 0 {
			a0, a1, at := p.bisimOperands(rep, na.Kids[c:c+2], true)
			b0, b1, bt := p.bisimOperands(rep, nb.Kids[c:c+2], true)
			ambiguous = ambiguous || at || bt
			pending = append(pending, pair{a0, b0}, pair{a1, b1})
		}
		for k, kid := range na.Kids {
			if c := commutedPair(na.Op, len(na.Kids)); c >= 0 && (k == c || k == c+1) {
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
// representative's k-th operand. When the initial order is inconclusive,
// refine the partition to resolve ties among commutative operands.
func (p *prover) bisimilar(a, b int32) bool {
	aRoot, bRoot := p.find(a), p.find(b)
	if aRoot == bRoot {
		return true
	}
	rank := func(op string) int {
		switch op {
		case "const":
			return 0
		case "param":
			return 1
		}
		return 2
	}
	rep := make([]int32, len(p.nodes))
	for i := range rep {
		rep[i] = -1
	}
	for i := range p.nodes {
		id := int32(i)
		r := p.find(id)
		if cur := rep[r]; cur < 0 || rank(p.nodes[id].Op) < rank(p.nodes[cur].Op) {
			rep[r] = id
		}
	}
	if equal, decided := p.orderedBisimilar(rep, aRoot, bRoot); decided {
		return equal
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
		labels[s] = labelBuf.String()[start:]
		arity := len(nd.Kids)
		delta[s], edges = edges[:arity:arity], edges[arity:]
		for k, kid := range nd.Kids {
			delta[s][k] = state[p.find(kid)]
		}
		symbols = max(symbols, len(nd.Kids))
	}
	sa, sb := state[aRoot], state[bRoot]
	// Commutative operands are first ordered by their own labels, which
	// bisimilar states share, so x+1 and 1+y match when x ~ y.
	var commut [][]int
	for s, r := range roots {
		if c := commutedPair(p.nodes[rep[r]].Op, len(delta[s])); c >= 0 {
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
	// Bucket (symbol*n + target) enumerates its incoming states in
	// ascending order. Counts become ends, then starts as the buckets
	// are filled backward. Operand swaps require rebuilding only these
	// two arrays, not reallocating one slice per bucket.
	offsets := make([]int, symbols*n+1)
	sources := make([]int, nEdges)
	type splitter struct{ block, symbol int }
	var queue []splitter
	inQueue := make([]bool, n*symbols)
	refine := func() {
		clear(offsets)
		for _, d := range delta {
			for k, t := range d {
				offsets[k*n+t]++
			}
		}
		total := 0
		for i, count := range offsets[:len(offsets)-1] {
			total += count
			offsets[i] = total
		}
		offsets[len(offsets)-1] = total
		for s := n - 1; s >= 0; s-- {
			for k, t := range delta[s] {
				bucket := k*n + t
				offsets[bucket]--
				sources[offsets[bucket]] = s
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
		queue = slices.Grow(queue[:0], len(start)*symbols)
		next := 0
		queued := func(s splitter) bool {
			i := s.block*symbols + s.symbol
			return inQueue[i]
		}
		push := func(s splitter) {
			i := s.block*symbols + s.symbol
			if !inQueue[i] {
				inQueue[i] = true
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
			for k := range symbols {
				push(splitter{blk, k})
			}
		}
		clear(count)
		marked = marked[:0]
		for next < len(queue) {
			sp := queue[next]
			next++
			inQueue[sp.block*symbols+sp.symbol] = false
			// Marking sources may reorder the active target block.
			targets = append(targets[:0], elems[start[sp.block]:end[sp.block]]...)
			for _, blk := range marked {
				count[blk] = 0
			}
			marked = marked[:0]
			for _, t := range targets {
				bucket := sp.symbol*n + t
				for _, s := range sources[offsets[bucket]:offsets[bucket+1]] {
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
				for k := range symbols {
					if queued(splitter{blk, k}) || end[nb]-start[nb] <= end[blk]-start[blk] {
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
