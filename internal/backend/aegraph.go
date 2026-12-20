package backend

import "slices"

// Acyclic e-graph optimization ("aegraph"), after the design Cranelift uses
// for its mid-end (Fallin, "ægraphs: Acyclic E-graphs for Efficient
// Optimization in a Production Compiler", EGRAPHS 2023).
//
// Every speculatable pure instruction becomes an e-node that has no location.
// Side-effecting, trapping and control-dependent instructions (calls,
// parameters, phis, divisions that may trap) form a skeleton that keeps its
// order; their results enter the e-graph as opaque leaves. Nodes are
// hash-consed, so syntactically equal computations anywhere in the function
// share an e-class (global value numbering). Rewrite rules then run by
// equality saturation (saturate): each iteration matches every rule
// against the nodes created or re-canonicalized by the previous one and
// unions the derived equivalent nodes into their classes (constant
// folding, algebraic identities, reassociation of constants, strength
// reduction of multiplication and constant division, user laws); an
// egg-style rebuild then restores congruence. Saturation stops at a
// fixpoint, after egMaxIters iterations or at the node budget.
//
// Extraction picks, for each class, the member with the lowest tree cost by
// Knuth's generalization of Dijkstra's algorithm to superior functions
// ("A Generalization of Dijkstra's Algorithm", IPL 1977), O(N log N).
//
// Elaboration then walks the dominator tree with a scoped table of already
// materialized classes. A class needed by the skeleton is reused when an
// equivalent value dominates the use, and otherwise materialized as late as
// its first use but hoisted to the preheader of the outermost loop in which
// all of its operands are invariant. Expressions that nothing needs are never
// materialized, so dead pure code disappears as a side effect. Together this
// subsumes constant folding, CSE, GVN, LICM, algebraic simplification and
// strength reduction.

type egKind uint8

const (
	egConst egKind = iota
	egLeaf
	egOp
)

type egNode struct {
	kind egKind
	op   Opcode
	kids [3]int32 // two operands; OpSelect uses (condition, then, else)
	imm  uint64   // constant value, or leaf register number
}

// arity is the number of operand classes of an operation node.
func (n *egNode) arity() int {
	switch {
	case n.kind != egOp:
		return 0
	case n.op == OpSelect:
		return 3
	}
	return 2
}

type egKey struct {
	kind       egKind
	op         Opcode
	k0, k1, k2 int32
	imm        uint64
}

const (
	// The e-graph saturates to a fixpoint; only memory bounds it.
	egNodeBudget = 1 << 20
	egMaxIters   = 1 << 20
)

type egraph struct {
	nodes    []egNode
	parent   []int32 // union-find over node ids; a class is named by its root
	next     []int32 // circular list linking the members of a class
	isConst  []bool  // per root: class holds a constant
	constVal []uint64
	hash     map[egKey]int32
	mulHi    bool
	laws     []egLaw
	// uses lists, per root, the nodes having a member of the class as an
	// operand; dirty the roots whose class grew since the last rebuild;
	// pending the nodes whose rules have not seen their current operands.
	uses    [][]int32
	dirty   []int32
	pending []int32
	// Proof-gated rules (rules.go): witness maps a class to the member a
	// rule matched or built, magic is the division triple of the rule
	// being applied, claims records the
	// proved unions and refused counts the unions no proof supported.
	witness map[int32]int32
	magic   [3]int64
	claims  []ruleClaim
	refused int
	// Proof forest (Flatt et al., "Small Proofs from Congruence Closure",
	// FMCAD 2022; egraph_proof.go): orig keeps each node's operand nodes
	// as interned, proofNext links a node to its proof-forest parent (-1
	// at a root) and proofWhy justifies that edge: an index into justs
	// (sets of claim indices), whyCongruence or whyFold.
	orig      [][3]int32
	proofNext []int32
	proofWhy  []int32
	justs     [][]int32
	// foldClaims maps each folded node to its fold claim (foldClaim).
	foldClaims map[int32]int32
}

// Proof-forest edge justifications that are not claim sets.
const (
	whyCongruence int32 = -1
	whyFold       int32 = -2
)

func newEgraph(target Target, laws []egLaw) *egraph {
	return &egraph{hash: make(map[egKey]int32), mulHi: targetHasMulHi(target), laws: laws,
		witness: map[int32]int32{}}
}

func (g *egraph) find(x int32) int32 {
	for g.parent[x] != x {
		g.parent[x] = g.parent[g.parent[x]]
		x = g.parent[x]
	}
	return x
}

// union merges the classes of nodes a and b, justified by why, keeping the
// smaller id as the root, and reports whether they were distinct. The
// proof forest gains the edge a—b. Congruence is restored later by
// rebuild.
func (g *egraph) union(a, b int32, why int32) bool {
	if g.find(a) == g.find(b) {
		return false
	}
	g.reroot(a)
	g.proofNext[a], g.proofWhy[a] = b, why
	a, b = g.find(a), g.find(b)
	if b < a {
		a, b = b, a
	}
	g.parent[b] = a
	g.next[a], g.next[b] = g.next[b], g.next[a]
	if g.isConst[b] && !g.isConst[a] {
		g.isConst[a], g.constVal[a] = true, g.constVal[b]
	}
	if len(g.uses[b]) > len(g.uses[a]) {
		g.uses[a], g.uses[b] = g.uses[b], g.uses[a]
	}
	g.uses[a] = append(g.uses[a], g.uses[b]...)
	g.uses[b] = nil
	g.dirty = append(g.dirty, a)
	return true
}

func (g *egraph) constOf(c int32) (uint64, bool) {
	c = g.find(c)
	return g.constVal[c], g.isConst[c]
}

// members visits every node of c's class.
func (g *egraph) members(c int32, fn func(int32) bool) {
	start := c
	for n := start; ; {
		if !fn(n) {
			return
		}
		n = g.next[n]
		if n == start {
			return
		}
	}
}

func nodeKey(n *egNode) egKey {
	return egKey{kind: n.kind, op: n.op, k0: n.kids[0], k1: n.kids[1], k2: n.kids[2], imm: n.imm}
}

func (g *egraph) intern(n egNode) (int32, bool) {
	key := nodeKey(&n)
	if id, ok := g.hash[key]; ok {
		return id, false
	}
	id := int32(len(g.nodes))
	g.nodes = append(g.nodes, n)
	g.parent = append(g.parent, id)
	g.next = append(g.next, id)
	g.isConst = append(g.isConst, n.kind == egConst)
	g.constVal = append(g.constVal, n.imm)
	g.uses = append(g.uses, nil)
	g.orig = append(g.orig, n.kids)
	g.proofNext = append(g.proofNext, -1)
	g.proofWhy = append(g.proofWhy, 0)
	g.hash[key] = id
	for k := range n.arity() {
		kid := g.find(n.kids[k])
		g.uses[kid] = append(g.uses[kid], id)
	}
	return id, true
}

func (g *egraph) konst(v uint64) int32 { return g.find(g.konstNode(v)) }

// konstNode is the node of the constant v.
func (g *egraph) konstNode(v uint64) int32 {
	id, _ := g.intern(egNode{kind: egConst, imm: v})
	return id
}

func (g *egraph) leaf(reg int) int32 {
	id, _ := g.intern(egNode{kind: egLeaf, imm: uint64(reg)})
	return g.find(id)
}

// canonicalKids orders the operands of a commutative operation: constants
// second, otherwise the smaller class first.
func (g *egraph) canonicalKids(op Opcode, a, b int32) (int32, int32) {
	a, b = g.find(a), g.find(b)
	if isCommutative(op) {
		_, aConst := g.constOf(a)
		_, bConst := g.constOf(b)
		if (aConst && !bConst) || (aConst == bConst && b < a) {
			a, b = b, a
		}
	}
	return a, b
}

// op adds the node `a op b`. A new node with constant operands is folded;
// every new node waits in pending for the rules of the next saturation
// iteration.
func (g *egraph) op(op Opcode, a, b int32) int32 { return g.find(g.opNode(op, a, b)) }

// opNode is op returning the node rather than its class.
func (g *egraph) opNode(op Opcode, a, b int32) int32 {
	a, b = g.canonicalKids(op, a, b)
	id, fresh := g.intern(egNode{kind: egOp, op: op, kids: [3]int32{a, b, -1}})
	g.witness[g.find(id)] = id
	if !fresh {
		return id
	}
	g.pending = append(g.pending, id)
	g.fold(id)
	return id
}

// fold unions the operation node id with its constant value when its
// operands are constants.
func (g *egraph) fold(id int32) bool {
	n := &g.nodes[id]
	if n.op == OpSelect {
		return false
	}
	va, ok := g.constOf(n.kids[0])
	if !ok {
		return false
	}
	vb, ok := g.constOf(n.kids[1])
	if !ok {
		return false
	}
	v, ok := evalOp(n.op, va, vb)
	if ok {
		g.union(id, g.konstNode(v), whyFold)
	}
	return ok
}

// selectOp adds `cond ? t : f`, where cond is any class tested against
// zero. Its simplifications are rules (rewriteBuiltin), so each carries a
// claim.
func (g *egraph) selectOp(cond, t, f int32) int32 { return g.find(g.selectNode(cond, t, f)) }

// selectNode is selectOp returning the node rather than its class.
func (g *egraph) selectNode(cond, t, f int32) int32 {
	cond, t, f = g.find(cond), g.find(t), g.find(f)
	id, fresh := g.intern(egNode{kind: egOp, op: OpSelect, kids: [3]int32{cond, t, f}})
	g.witness[g.find(id)] = id
	if fresh {
		g.pending = append(g.pending, id)
	}
	return id
}

// rebuild restores the congruence invariant after unions, as egg does
// (Willsey et al., "egg: Fast and Extensible Equality Saturation", POPL
// 2021, §3): every parent of a merged class is re-canonicalized and
// re-hashed, and a parent whose key now collides with another node is
// merged with it. Each re-canonicalized parent goes back to pending, so
// the next iteration matches rules against its new operands (semi-naive
// matching). Amortized O(n log n) over all unions.
func (g *egraph) rebuild() {
	for len(g.dirty) > 0 {
		r := g.find(g.dirty[len(g.dirty)-1])
		g.dirty = g.dirty[:len(g.dirty)-1]
		list := g.uses[r]
		g.uses[r] = nil
		for _, p := range list {
			n := &g.nodes[p]
			if old := nodeKey(n); g.hash[old] == p {
				delete(g.hash, old)
			}
			if n.op == OpSelect {
				for k := range 3 {
					n.kids[k] = g.find(n.kids[k])
				}
			} else {
				n.kids[0], n.kids[1] = g.canonicalKids(n.op, n.kids[0], n.kids[1])
			}
			key := nodeKey(n)
			if q, ok := g.hash[key]; ok && q != p {
				g.union(p, q, whyCongruence)
			} else {
				g.hash[key] = p
			}
			g.pending = append(g.pending, p)
		}
		slices.Sort(list)
		list = slices.Compact(list)
		root := g.find(r)
		g.uses[root] = append(g.uses[root], list...)
	}
}

// saturate runs the rewrite rules to a fixpoint: each iteration applies
// every rule to the pending nodes, then rebuilds. It stops when no node is
// pending (saturated), after maxIters iterations, or at the node budget.
func (g *egraph) saturate(maxIters int) (iters int, saturated bool) {
	g.rebuild()
	for iters < maxIters {
		if len(g.pending) == 0 {
			return iters, true
		}
		batch := g.pending
		g.pending = nil
		slices.Sort(batch)
		batch = slices.Compact(batch)
		iters++
		for _, id := range batch {
			if len(g.nodes) >= egNodeBudget {
				return iters, false
			}
			g.rewrite(id)
		}
		g.rebuild()
	}
	return iters, len(g.pending) == 0
}

// boolean reports whether c only takes the values 0 and 1.
func (g *egraph) boolean(c int32) bool {
	if v, ok := g.constOf(c); ok {
		return v <= 1
	}
	found := false
	g.members(g.find(c), func(m int32) bool {
		n := &g.nodes[m]
		if n.kind == egOp && isSetOp(n.op) {
			found = true
			g.witness[g.find(c)] = m
			return false
		}
		return true
	})
	return found
}

// memberOp finds a member of class c computed by op with a constant second
// operand and returns its first operand and the constant.
func (g *egraph) memberOpConst(c int32, op Opcode) (int32, uint64, bool) {
	var x int32
	var k uint64
	found := false
	g.members(g.find(c), func(m int32) bool {
		n := g.nodes[m]
		if n.kind != egOp || n.op != op {
			return true
		}
		if v, ok := g.constOf(n.kids[1]); ok {
			x, k, found = n.kids[0], v, true
			g.witness[g.find(c)] = m
			return false
		}
		return true
	})
	return x, k, found
}

func (g *egraph) memberSet(c int32) (egNode, bool) {
	var out egNode
	found := false
	g.members(g.find(c), func(m int32) bool {
		n := g.nodes[m]
		if n.kind == egOp && isSetOp(n.op) {
			out, found = n, true
			g.witness[g.find(c)] = m
			return false
		}
		return true
	})
	return out, found
}

// lowBitsRemainder finds in class c a remainder x % ±2^j (j ≥ 1) and its
// division-free form x − ((x + bias) & −2^j) (ruleModMagic), which it
// makes the class's witness, so that the claim of a test of the
// remainder against zero unfolds to bit-vector operations. It returns x
// and the mask 2^j − 1, or false before the division-free form exists.
func (g *egraph) lowBitsRemainder(c int32) (int32, uint64, bool) {
	c = g.find(c)
	var x int32
	var mask uint64
	found := false
	g.members(c, func(m int32) bool {
		n := &g.nodes[m]
		if n.kind != egOp || n.op != OpMod {
			return true
		}
		d, ok := g.constOf(n.kids[1])
		if !ok {
			return true
		}
		if int64(d) < 0 {
			d = -d
		}
		if d < 2 || !isPowerOfTwo(d) {
			return true
		}
		x, mask, found = n.kids[0], d-1, true
		return false
	})
	if !found {
		return 0, 0, false
	}
	expanded := false
	g.members(c, func(m int32) bool {
		n := &g.nodes[m]
		if n.kind == egOp && n.op == OpSub && g.find(n.kids[0]) == g.find(x) {
			g.witness[c] = m
			expanded = true
			return false
		}
		return true
	})
	return x, mask, expanded
}

func (g *egraph) memberOp(c int32, op Opcode) (egNode, bool) {
	var out egNode
	found := false
	g.members(g.find(c), func(m int32) bool {
		n := g.nodes[m]
		if n.kind == egOp && n.op == op {
			out, found = n, true
			g.witness[g.find(c)] = m
			return false
		}
		return true
	})
	return out, found
}

func invertSet(op Opcode) Opcode {
	c, _ := CondOf(op)
	inv, _ := c.Inverse()
	set, _ := SetOf(inv)
	return set
}

func swapSet(op Opcode) Opcode {
	c, _ := CondOf(op)
	set, _ := SetOf(c.Swapped())
	return set
}

// rewrite derives equivalent forms of node id. Every rule is an identity of
// 64-bit two's-complement arithmetic; the e-graph keeps both sides and lets
// extraction choose.
func (g *egraph) rewrite(id int32) {
	if g.nodes[id].kind != egOp {
		return
	}
	clear(g.witness)
	g.rewriteBuiltin(id)
	g.applyLaws(id)
}

func (g *egraph) rewriteBuiltin(id int32) {
	n := g.nodes[id]
	a, b := n.kids[0], n.kids[1]
	ca, aConst := g.constOf(a)
	cb, bConst := g.constOf(b)
	same := g.find(a) == g.find(b)
	eq := func(rule ruleID, r int32) { g.ruleUnion(rule, id, r) }
	k := g.konst
	op := g.op

	if n.op == OpSelect {
		cond, t, f := n.kids[0], n.kids[1], n.kids[2]
		if v, ok := g.constOf(cond); ok {
			if v != 0 {
				eq(ruleSelectConst, t)
			} else {
				eq(ruleSelectConst, f)
			}
			return
		}
		if g.find(t) == g.find(f) {
			eq(ruleSelectSame, t)
			return
		}
		vt, tConst := g.constOf(t)
		vf, fConst := g.constOf(f)
		if s, ok := g.memberSet(cond); ok && tConst && fConst {
			switch {
			case vt == 1 && vf == 0:
				eq(ruleSelectBool, cond)
			case vt == 0 && vf == 1:
				eq(ruleSelectNotBool, op(invertSet(s.op), s.kids[0], s.kids[1]))
			}
		}
		return
	}
	if aConst && bConst && g.fold(id) {
		// Constant folding is evaluation, not a rule.
		return
	}

	switch n.op {
	case OpAdd:
		if bConst && cb == 0 {
			eq(ruleAddZero, a)
		}
		if bConst {
			if x, c1, ok := g.memberOpConst(a, OpAdd); ok {
				eq(ruleAddReassoc, op(OpAdd, x, k(c1+cb)))
			}
		}
		if neg, ok := g.memberOp(b, OpSub); ok {
			if v, isConst := g.constOf(neg.kids[0]); isConst && v == 0 {
				eq(ruleAddNeg, op(OpSub, a, neg.kids[1]))
			}
		}
	case OpSub:
		if same {
			eq(ruleSubSelf, k(0))
		}
		if bConst {
			eq(ruleSubConst, op(OpAdd, a, k(-cb)))
		}
		if neg, ok := g.memberOp(b, OpSub); ok {
			if v, isConst := g.constOf(neg.kids[0]); isConst && v == 0 {
				if aConst && ca == 0 {
					eq(ruleNegNeg, neg.kids[1])
				} else {
					eq(ruleSubNeg, op(OpAdd, a, neg.kids[1]))
				}
			}
		}
	case OpMul:
		if !bConst {
			break
		}
		switch {
		case cb == 0:
			eq(ruleMulZero, k(0))
		case cb == 1:
			eq(ruleMulOne, a)
		case cb == ^uint64(0):
			eq(ruleMulNegOne, op(OpSub, k(0), a))
		case isPowerOfTwo(cb):
			eq(ruleMulPow2, op(OpShl, a, k(log2(cb))))
		case isPowerOfTwo(-cb):
			eq(ruleMulNegPow2, op(OpSub, k(0), op(OpShl, a, k(log2(-cb)))))
		case isPowerOfTwo(cb - 1):
			eq(ruleMulPow2Plus1, op(OpAdd, op(OpShl, a, k(log2(cb-1))), a))
		case isPowerOfTwo(cb + 1):
			eq(ruleMulPow2Minus1, op(OpSub, op(OpShl, a, k(log2(cb+1))), a))
		}
		if x, c1, ok := g.memberOpConst(a, OpMul); ok {
			eq(ruleMulReassoc, op(OpMul, x, k(c1*cb)))
		}
		if x, c1, ok := g.memberOpConst(a, OpShl); ok {
			eq(ruleMulShl, op(OpMul, x, k(cb<<(c1&63))))
		}
	case OpAnd, OpOr, OpXor:
		g.rewriteBitwise(id, n.op, a, b, cb, bConst, same)
	case OpCtz:
		// The lowest set bit of x | c with c odd is bit 0.
		if _, c1, ok := g.memberOpConst(a, OpOr); ok && c1&1 == 1 {
			eq(ruleCtzOdd, k(0))
		}
	case OpShl, OpSar:
		switch {
		case aConst && ca == 0:
			eq(ruleShiftZero, k(0))
		case bConst && cb > 63:
			eq(ruleShiftMask, op(n.op, a, k(cb&63)))
		case bConst && cb == 0:
			eq(ruleShiftByZero, a)
		case bConst:
			if x, c1, ok := g.memberOpConst(a, n.op); ok {
				total := c1 + cb
				switch {
				case n.op == OpSar:
					eq(ruleShiftCombine, op(OpSar, x, k(min(total, 63))))
				case total > 63:
					eq(ruleShiftCombine, k(0))
				default:
					eq(ruleShiftCombine, op(OpShl, x, k(total)))
				}
			}
		}
	case OpDiv:
		if bConst && safeDivisor(immediate(cb)) {
			if q, magic := g.divideByConstant(a, int64(cb)); q >= 0 {
				g.magic = magic
				eq(ruleDivMagic, q)
			}
		}
	case OpMod:
		if !bConst || !safeDivisor(immediate(cb)) {
			break
		}
		abs := cb
		if int64(cb) < 0 {
			abs = -cb
		}
		switch {
		case abs == 1:
			g.magic = [3]int64{int64(cb), 0, 0}
			eq(ruleModMagic, k(0))
		case isPowerOfTwo(abs):
			// Truncating remainder keeps the dividend's sign:
			// x - ((x + bias) & -2^k) with bias = (x >>s 63) & (2^k - 1).
			bias := op(OpAnd, op(OpSar, a, k(63)), k(abs-1))
			g.magic = [3]int64{int64(cb), 0, int64(log2(abs))}
			eq(ruleModMagic, op(OpSub, a, op(OpAnd, op(OpAdd, a, bias), k(-abs))))
		default:
			if q, magic := g.divideByConstant(a, int64(cb)); q >= 0 {
				g.magic = magic
				eq(ruleModMagic, op(OpSub, a, op(OpMul, q, k(cb))))
			}
		}
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		if same {
			v, _ := selfResult(n.op)
			eq(ruleSetSelf, k(v))
			break
		}
		if aConst && !bConst {
			eq(ruleSetSwap, op(swapSet(n.op), b, a))
			break
		}
		if n.op != OpSetEq && n.op != OpSetNe || !bConst {
			break
		}
		if cb == 0 {
			if s, ok := g.memberSet(a); ok {
				if n.op == OpSetNe {
					eq(ruleSetOfSet, op(s.op, s.kids[0], s.kids[1]))
				} else {
					eq(ruleSetOfSet, op(invertSet(s.op), s.kids[0], s.kids[1]))
				}
			}
			if diff, ok := g.memberOp(a, OpSub); ok {
				eq(ruleSetOfDiff, op(n.op, diff.kids[0], diff.kids[1]))
			}
			// A remainder by ±2^j is zero exactly when the low j bits
			// of the dividend are: x % 2^j = 0 is (x & (2^j − 1)) = 0,
			// a single bit test.
			if x, mask, ok := g.lowBitsRemainder(a); ok {
				eq(ruleModTest, op(n.op, op(OpAnd, x, k(mask)), k(0)))
			}
		}
		if cb == 1 && g.boolean(a) {
			if n.op == OpSetEq {
				eq(ruleSetBoolOne, a)
			} else if s, ok := g.memberSet(a); ok {
				eq(ruleSetBoolOne, op(invertSet(s.op), s.kids[0], s.kids[1]))
			}
		}
	}
}

func (g *egraph) rewriteBitwise(id int32, o Opcode, a, b int32, cb uint64, bConst, same bool) {
	eq := func(rule ruleID, r int32) { g.ruleUnion(rule, id, r) }
	k := g.konst
	op := g.op
	all := ^uint64(0)
	switch o {
	case OpAnd:
		switch {
		case same:
			eq(ruleBitIdempotent, a)
		case bConst && cb == 0:
			eq(ruleBitAbsorb, k(0))
		case bConst && cb == all:
			eq(ruleBitIdentity, a)
		case bConst && cb&1 == 1 && g.boolean(a):
			eq(ruleAndBool, a)
		}
	case OpOr:
		switch {
		case same:
			eq(ruleBitIdempotent, a)
		case bConst && cb == 0:
			eq(ruleBitIdentity, a)
		case bConst && cb == all:
			eq(ruleBitAbsorb, k(all))
		}
	case OpXor:
		switch {
		case same:
			eq(ruleXorSelf, k(0))
		case bConst && cb == 0:
			eq(ruleBitIdentity, a)
		case bConst && cb == 1:
			if s, ok := g.memberSet(a); ok {
				eq(ruleXorBool, op(invertSet(s.op), s.kids[0], s.kids[1]))
			}
		}
	}
	if !bConst {
		return
	}
	if x, c1, ok := g.memberOpConst(a, o); ok {
		v, _ := evalOp(o, c1, cb)
		eq(ruleBitReassoc, op(o, x, k(v)))
	}
}

// divideByConstant builds a division-free quotient a / d for a constant d
// that is neither 0 nor -1, or returns -1 when no cheaper form exists. The
// triple is (d, magic multiplier, shift), with multiplier 0 for a power of
// two, for the division's proof claim.
func (g *egraph) divideByConstant(a int32, d int64) (int32, [3]int64) {
	k := g.konst
	op := g.op
	abs := uint64(d)
	if d < 0 {
		abs = -abs
	}
	if abs == 1 {
		return a, [3]int64{d, 0, 0}
	}
	if isPowerOfTwo(abs) {
		// Round toward zero: add 2^k-1 to negative dividends before shifting.
		bias := op(OpAnd, op(OpSar, a, k(63)), k(abs-1))
		q := op(OpSar, op(OpAdd, a, bias), k(log2(abs)))
		if d < 0 {
			q = op(OpSub, k(0), q)
		}
		return q, [3]int64{d, 0, int64(log2(abs))}
	}
	if !g.mulHi {
		return -1, [3]int64{}
	}
	m, s := signedMagic(d)
	q := op(OpMulHi, a, k(uint64(m)))
	if d > 0 && m < 0 {
		q = op(OpAdd, q, a)
	}
	if d < 0 && m > 0 {
		q = op(OpSub, q, a)
	}
	if s > 0 {
		q = op(OpSar, q, k(s))
	}
	return op(OpSub, q, op(OpSar, q, k(63))), [3]int64{d, m, int64(s)}
}

// --- extraction ---------------------------------------------------------

type egChoice struct {
	cost int
	node int32
}

type egItem struct {
	cost  int
	class int32
}

type egQueue []egItem

func (x egItem) less(y egItem) bool {
	return x.cost < y.cost || x.cost == y.cost && x.class < y.class
}

func (q *egQueue) push(x egItem) {
	i := len(*q)
	items := slices.Grow(*q, 1)[:i+1]
	for i > 0 {
		p := (i - 1) / 2
		if !x.less(items[p]) {
			break
		}
		items[i] = items[p]
		i = p
	}
	items[i] = x
	*q = items
}

func (q *egQueue) pop() egItem {
	items := *q
	root, x := items[0], items[len(items)-1]
	items = items[:len(items)-1]
	*q = items
	if len(items) == 0 {
		return root
	}
	i := 0
	for child := 1; child < len(items); child = 2*i + 1 {
		if right := child + 1; right < len(items) && items[right].less(items[child]) {
			child = right
		}
		if !items[child].less(x) {
			break
		}
		items[i] = items[child]
		i = child
	}
	items[i] = x
	return root
}

func (g *egraph) nodeCost(n *egNode) int {
	if n.kind != egOp {
		return 0
	}
	return opCost(n.op)
}

// treeCost scores a node from its operands' scores. The primary key is the
// latency of the critical path through the expression (which, unlike a sum,
// counts an operand shared inside the expression DAG once, so `(q<<1)+q`
// beats `q*3`); the secondary key is the total number of operations, which
// prefers fewer instructions among equally fast forms. Both are packed into
// one integer, latency in the high bits.
func (g *egraph) treeCost(n *egNode, best []egChoice) int {
	const workBits = 20
	const workMask = 1<<workBits - 1
	longest, work := 0, 1
	for k := range n.arity() {
		c := best[g.find(n.kids[k])].cost
		longest = max(longest, c>>workBits)
		work += c & workMask
	}
	return (g.nodeCost(n)+longest)<<workBits | min(work, workMask)
}

// extract computes the cheapest usable member of every reachable class.
// Only reachable members contribute dependencies; the result and the
// parent-row index use the original node IDs.
func (g *egraph) extract(live []bool, roots []int32) []egChoice {
	const inf = int(^uint(0) >> 2)
	best := make([]egChoice, len(g.nodes))
	for i := range best {
		best[i] = egChoice{cost: inf, node: -1}
	}
	pending := make([]int8, len(g.nodes))
	offsets := make([]int, len(g.nodes)+1)
	g.reachable(roots, func(root, id int32, n *egNode) {
		if n.kind == egOp {
			arity := n.arity()
			pending[id] = int8(arity)
			for _, kid := range n.kids[:arity] {
				offsets[g.find(kid)]++
			}
		} else if n.kind == egConst || live[id] {
			// Seed with a constant before a leaf, then with the lowest ID.
			prev := best[root].node
			if prev < 0 || n.kind < g.nodes[prev].kind || n.kind == g.nodes[prev].kind && id < prev {
				best[root] = egChoice{node: id}
			}
		}
	})
	// Counted row ends become row starts as entries are filled backwards.
	// This preserves ascending parent IDs when alternatives finish together.
	for i := 1; i < len(offsets); i++ {
		offsets[i] += offsets[i-1]
	}
	parents := make([]int32, offsets[len(g.nodes)])
	for i := len(g.nodes) - 1; i >= 0; i-- {
		if pending[i] == 0 {
			continue
		}
		for _, kid := range g.nodes[i].kids[:pending[i]] {
			r := g.find(kid)
			offsets[r]--
			parents[offsets[r]] = int32(i)
		}
	}
	// All initial choices cost zero; ascending class IDs already form a heap.
	var small [32]egItem
	q := egQueue(small[:0])
	for i, choice := range best {
		if choice.node >= 0 {
			q = append(q, egItem{class: int32(i)})
		}
	}
	done := make([]bool, len(g.nodes))
	for len(q) > 0 {
		item := q.pop()
		c := item.class
		if done[c] || item.cost != best[c].cost {
			continue
		}
		done[c] = true
		// Every occurrence of the same operand is consumed on this pop.
		for _, p := range parents[offsets[c]:offsets[c+1]] {
			pending[p]--
			if pending[p] != 0 {
				continue
			}
			n := &g.nodes[p]
			cost := g.treeCost(n, best)
			root := g.find(p)
			if !done[root] && cost < best[root].cost {
				best[root] = egChoice{cost: cost, node: p}
				q.push(egItem{cost: cost, class: root})
			}
		}
	}
	return best
}

// reachable marks the class roots reachable through the operand classes of
// every member. If visit is non-nil, it sees each reachable member once.
func (g *egraph) reachable(roots []int32, visit func(root, id int32, n *egNode)) []bool {
	reach := make([]bool, len(g.nodes))
	var stack []int32
	push := func(c int32) {
		if c = g.find(c); !reach[c] {
			reach[c] = true
			stack = append(stack, c)
		}
	}
	for _, r := range roots {
		push(r)
	}
	for len(stack) > 0 {
		c := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		g.members(c, func(m int32) bool {
			n := &g.nodes[m]
			if visit != nil {
				visit(c, m, n)
			}
			for k := range n.arity() {
				push(n.kids[k])
			}
			return true
		})
	}
	return reach
}

// --- driver -------------------------------------------------------------

// insertPreheaders gives every loop a dedicated preheader: a block outside
// the loop whose only successor is the header and which is the header's only
// predecessor from outside the loop. Loops headed by the entry block are left
// alone (their parameters must stay at the function head). It returns the
// number of preheaders created.
func insertPreheaders(fn *Function) int {
	c := analyzeCFG(fn)
	used := labelSet(fn)
	created := 0
	for li := range c.loops {
		l := &c.loops[li]
		h := l.header
		if h == 0 {
			continue
		}
		var outside []int
		for _, p := range c.pred[h] {
			if !l.body.has(p) {
				outside = append(outside, p)
			}
		}
		if len(outside) == 1 && len(c.succ[outside[0]]) == 1 {
			continue
		}
		header := &fn.Blocks[h]
		label := uniqueLabel(fn, used, header.Label+".pre")
		pre := Block{Label: label, Term: Term{Kind: TermBranch, Then: header.Label}, Cold: header.Cold}
		next := maxVReg(fn) + 1
		outsideLabels := make(map[string]bool, len(outside))
		for _, p := range outside {
			outsideLabels[fn.Blocks[p].Label] = true
		}
		for ii := range phiCount(header) {
			phi := &header.Insts[ii]
			var moved, kept []PhiArg
			for _, arg := range phi.Phi {
				if outsideLabels[arg.Pred] {
					moved = append(moved, arg)
				} else {
					kept = append(kept, arg)
				}
			}
			if len(moved) == 0 {
				continue
			}
			v := moved[0].Value
			if len(moved) > 1 {
				v = regValue(next)
				next++
				pre.Insts = append(pre.Insts, Inst{Op: OpPhi, Dst: v, Phi: moved})
			}
			phi.Phi = append(kept, PhiArg{Pred: label, Value: v})
		}
		for _, p := range outside {
			retarget(&fn.Blocks[p].Term, header.Label, label)
		}
		fn.Blocks = append(fn.Blocks, pre)
		created++
		// Indices into fn.Blocks are stable (the preheader is appended), but
		// predecessor lists changed; recompute before the next loop.
		c = analyzeCFG(fn)
	}
	return created
}

// blocksEquivalent compares two versions of a function body up to a
// consistent renaming of virtual registers.
func blocksEquivalent(a, b []Block) bool {
	if len(a) != len(b) {
		return false
	}
	fwd := map[int]int{}
	bwd := map[int]int{}
	match := func(x, y Value) bool {
		if x.Kind != y.Kind {
			return false
		}
		if x.Kind != VReg {
			return x == y
		}
		if m, ok := fwd[x.ID]; ok {
			return m == y.ID
		}
		if m, ok := bwd[y.ID]; ok {
			return m == x.ID
		}
		fwd[x.ID], bwd[y.ID] = y.ID, x.ID
		return true
	}
	// Definitions first so that phi arguments referring to later blocks map
	// consistently.
	for i := range a {
		if a[i].Label != b[i].Label || len(a[i].Insts) != len(b[i].Insts) {
			return false
		}
		for j := range a[i].Insts {
			if !match(a[i].Insts[j].Dst, b[i].Insts[j].Dst) {
				return false
			}
		}
	}
	for i := range a {
		for j := range a[i].Insts {
			x, y := &a[i].Insts[j], &b[i].Insts[j]
			if x.Op != y.Op || x.Target != y.Target || len(x.Args) != len(y.Args) || len(x.Phi) != len(y.Phi) {
				return false
			}
			if x.Cmp != y.Cmp || !match(x.A, y.A) || !match(x.B, y.B) || !match(x.C, y.C) || !match(x.D, y.D) {
				return false
			}
			for k := range x.Args {
				if !match(x.Args[k], y.Args[k]) {
					return false
				}
			}
			for k := range x.Phi {
				if x.Phi[k].Pred != y.Phi[k].Pred || !match(x.Phi[k].Value, y.Phi[k].Value) {
					return false
				}
			}
		}
		ta, tb := &a[i].Term, &b[i].Term
		if ta.Kind != tb.Kind || ta.Cmp != tb.Cmp || ta.Then != tb.Then || ta.Else != tb.Else {
			return false
		}
		if !match(ta.A, tb.A) || !match(ta.B, tb.B) || !match(ta.Value, tb.Value) {
			return false
		}
	}
	return true
}

// callKey identifies a pure call by target and argument list; args is the
// printed argument list, so keys stay comparable for any arity.
type callKey struct {
	target string
	args   string
}

func keyForCall(inst *Inst) callKey {
	var storage [64]byte
	args := append(storage[:0], '[')
	for i, v := range inst.Args {
		if i != 0 {
			args = append(args, ' ')
		}
		args = v.appendText(args)
	}
	return callKey{target: inst.Target, args: string(append(args, ']'))}
}

// elaborator rebuilds the function from the skeleton and the extracted
// e-classes. Every needed class is computed exactly once, at the block chosen
// by Click's global code motion ("Global Code Motion / Global Value
// Numbering", PLDI 1995): between its earliest legal block (the deepest
// dominator holding all operands) and its latest one (the dominator-tree LCA
// of all uses), take the block with the shallowest loop nest, preferring the
// latest. This hoists loop invariants into preheaders, merges equal
// computations of sibling branches into their common dominator, and never
// duplicates code.
type elaborator struct {
	fn        *Function
	cfg       *cfgInfo
	g         *egraph
	best      []egChoice
	classOf   map[int]int32
	termClass map[int]int32 // condition class of each conditional terminator
	origName  map[int32][]int
	// origNode and termNode name the node build created for each
	// register and each comparison terminator: the left sides of the
	// explanations extraction certifies.
	origNode map[int]int32
	termNode map[int]int32
	pure     map[string]bool

	defBlock        map[int]int // block defining each skeleton register
	domDepth        []int
	needed          map[int32]bool
	order           []int32 // needed op classes, operands before users
	early           map[int32]int
	uses            map[int32][]int         // blocks reading each class
	places          map[int32]placementSpan // spans in placementBlocks
	placementBlocks []int
	preJoin         map[int32]map[int]bool // placements that merge predecessor copies by a phi
	fused           []bool                 // TermIf whose set-on-compare is fused into the branch

	value   map[int32]placementValues
	defined map[int]bool // skeleton registers already emitted
	alias   map[int]Value
	next    int
	reused  int
	hoisted int
}

func (e *elaborator) operandClass(v Value) int32 {
	switch v.Kind {
	case Immediate:
		return e.g.konst(v.Imm)
	case VReg:
		if c, ok := e.classOf[v.ID]; ok {
			return c
		}
		c := e.g.leaf(v.ID)
		e.classOf[v.ID] = c
		return c
	}
	return e.g.konst(0)
}

// floating reports whether inst may be detached from its position.
func floating(inst *Inst) bool {
	return inst.Op != OpPhi && isSpeculatable(inst) && inst.Dst.Kind == VReg
}

func isCopy(inst *Inst) bool {
	return inst.Op == OpMov && inst.A.Kind != NoValue && inst.Dst.Kind == VReg
}

func (e *elaborator) build() {
	e.origName = make(map[int32][]int)
	e.origNode = make(map[int]int32)
	e.termNode = make(map[int]int32)
	for _, b := range e.cfg.rpo {
		blk := &e.fn.Blocks[b]
		for ii := range blk.Insts {
			inst := &blk.Insts[ii]
			if inst.Dst.Kind != VReg {
				continue
			}
			switch {
			case isCopy(inst):
				e.classOf[inst.Dst.ID] = e.operandClass(inst.A)
			case inst.Op == OpSelect:
				cond := e.operandClass(inst.A)
				if inst.Cmp != CondNZ {
					set, _ := SetOf(inst.Cmp)
					cond = e.g.op(set, cond, e.operandClass(inst.B))
				}
				n := e.g.selectNode(cond, e.operandClass(inst.C), e.operandClass(inst.D))
				c := e.g.find(n)
				e.classOf[inst.Dst.ID] = c
				e.origNode[inst.Dst.ID] = n
				e.origName[c] = append(e.origName[c], inst.Dst.ID)
			case floating(inst):
				n := e.g.opNode(inst.Op, e.operandClass(inst.A), e.operandClass(inst.B))
				c := e.g.find(n)
				e.classOf[inst.Dst.ID] = c
				e.origNode[inst.Dst.ID] = n
				e.origName[c] = append(e.origName[c], inst.Dst.ID)
			default:
				n, _ := e.g.intern(egNode{kind: egLeaf, imm: uint64(inst.Dst.ID)})
				e.classOf[inst.Dst.ID] = e.g.find(n)
				e.origNode[inst.Dst.ID] = n
			}
		}
	}
	// Terminator conditions take part in rewriting so that set/test pairs and
	// inverted comparisons simplify before fusion.
	for _, b := range e.cfg.rpo {
		t := &e.fn.Blocks[b].Term
		if t.Kind != TermIf {
			continue
		}
		if t.Cmp == CondNZ {
			e.termClass[b] = e.operandClass(t.A)
		} else {
			set, _ := SetOf(t.Cmp)
			n := e.g.opNode(set, e.operandClass(t.A), e.operandClass(t.B))
			e.termClass[b] = e.g.find(n)
			e.termNode[b] = n
		}
	}
}

func (e *elaborator) chosen(c int32) egNode {
	c = e.g.find(c)
	if int(c) >= len(e.best) || e.best[c].node < 0 {
		return e.g.nodes[c]
	}
	return e.g.nodes[e.best[c].node]
}

// inputs lists the classes an operation class reads when materialized. A
// select whose condition is a comparison reads the compared operands
// directly (the comparison fuses into the select).
func (e *elaborator) inputs(nd egNode) ([4]int32, int) {
	if nd.op == OpSelect {
		if set, ok := e.fusedSet(nd.kids[0]); ok {
			return [4]int32{set.kids[0], set.kids[1], nd.kids[1], nd.kids[2]}, 4
		}
		return [4]int32{nd.kids[0], nd.kids[1], nd.kids[2]}, 3
	}
	return [4]int32{nd.kids[0], nd.kids[1]}, 2
}

// fusedSet returns the comparison chosen for condition class c, if any.
func (e *elaborator) fusedSet(c int32) (egNode, bool) {
	c = e.g.find(c)
	if _, isConst := e.g.constOf(c); isConst {
		return egNode{}, false
	}
	nd := e.chosen(c)
	return nd, nd.kind == egOp && isSetOp(nd.op)
}

// lca returns the nearest common dominator of a and b (-1 is "none yet").
func (e *elaborator) lca(a, b int) int {
	if a < 0 {
		return b
	}
	for e.domDepth[a] > e.domDepth[b] {
		a = e.cfg.idom[a]
	}
	for e.domDepth[b] > e.domDepth[a] {
		b = e.cfg.idom[b]
	}
	for a != b {
		a, b = e.cfg.idom[a], e.cfg.idom[b]
	}
	return a
}

// skeletonUses calls use for every class the skeleton of block b reads.
func (e *elaborator) skeletonUses(b int, use func(int32)) {
	blk := &e.fn.Blocks[b]
	for ii := range blk.Insts {
		inst := &blk.Insts[ii]
		if inst.Op == OpPhi || floating(inst) || isCopy(inst) {
			continue
		}
		forEachUse(inst, func(v *Value) {
			if v.Kind == VReg {
				use(e.operandClass(*v))
			}
		})
	}
	for _, s := range successorLabels(&blk.Term) {
		succ := &e.fn.Blocks[e.cfg.index[s]]
		for ii := range phiCount(succ) {
			if v, ok := phiArgFor(&succ.Insts[ii], blk.Label); ok && v.Kind == VReg {
				use(e.operandClass(v))
			}
		}
	}
	switch t := &blk.Term; t.Kind {
	case TermReturn, TermExit:
		if t.Value.Kind == VReg {
			use(e.operandClass(t.Value))
		}
	case TermIf:
		c := e.g.find(e.termClass[b])
		if _, isConst := e.g.constOf(c); isConst {
			return
		}
		if n := e.chosen(c); n.kind == egOp && isSetOp(n.op) {
			e.fused[b] = true
			use(n.kids[0])
			use(n.kids[1])
			return
		}
		use(c)
	}
}

// schedule computes the needed classes and their placement. It reports
// false when some extracted form is not available where it is needed (an
// equivalence across different registers); the caller then keeps the
// original code.
func (e *elaborator) schedule() bool {
	n := len(e.fn.Blocks)
	e.domDepth = make([]int, n)
	for _, b := range e.cfg.rpo[1:] {
		e.domDepth[b] = e.domDepth[e.cfg.idom[b]] + 1
	}
	e.needed = make(map[int32]bool)
	e.uses = make(map[int32][]int)
	e.early = make(map[int32]int)
	e.preJoin = make(map[int32]map[int]bool)
	e.fused = make([]bool, n)
	var visit func(c int32)
	visit = func(c int32) {
		c = e.g.find(c)
		if e.needed[c] {
			return
		}
		e.needed[c] = true
		if nd := e.chosen(c); nd.kind == egOp {
			inputs, count := e.inputs(nd)
			for _, k := range inputs[:count] {
				visit(k)
			}
			e.order = append(e.order, c)
		}
	}
	for _, b := range e.cfg.rpo {
		e.skeletonUses(b, func(c int32) {
			c = e.g.find(c)
			visit(c)
			if row := e.uses[c]; len(row) == 0 || row[len(row)-1] != b {
				e.uses[c] = append(row, b)
			}
		})
	}
	// Earliest legal block: the deepest operand definition.
	earliest := func(c int32) (int, bool) {
		c = e.g.find(c)
		switch nd := e.chosen(c); nd.kind {
		case egConst:
			return 0, true
		case egLeaf:
			b, ok := e.defBlock[int(nd.imm)]
			return b, ok
		}
		b, ok := e.early[c]
		return b, ok
	}
	for _, c := range e.order {
		best := 0
		inputs, count := e.inputs(e.chosen(c))
		for _, k := range inputs[:count] {
			b, ok := earliest(k)
			if !ok {
				return false
			}
			if e.domDepth[b] > e.domDepth[best] {
				best = b
			}
		}
		e.early[c] = best
	}
	// Users before operands: fix each class's blocks, then record them as
	// uses of its operands.
	e.places = make(map[int32]placementSpan, len(e.order))
	e.placementBlocks = make([]int, 0, len(e.order))
	for i := len(e.order) - 1; i >= 0; i-- {
		c := e.order[i]
		uses := dedupe(e.uses[c])
		e.uses[c] = uses
		if len(uses) == 0 {
			return false
		}
		early := e.early[c]
		for _, u := range uses {
			if !e.cfg.dominates(early, u) {
				return false
			}
		}
		start := len(e.placementBlocks)
		e.placementBlocks = e.placeGroups(c, uses, early, e.placementBlocks)
		places := e.placementBlocks[start:]
		operandUses := e.mergePartialRedundancy(c, places, early)
		e.places[c] = placementSpan{start, len(e.placementBlocks)}
		inputs, count := e.inputs(e.chosen(c))
		for _, k := range inputs[:count] {
			k = e.g.find(k)
			e.uses[k] = append(e.uses[k], operandUses...)
		}
	}
	// Leaves must be defined where they are used.
	for c := range e.needed {
		nd := e.chosen(c)
		if nd.kind != egLeaf {
			continue
		}
		def, ok := e.defBlock[int(nd.imm)]
		if !ok {
			return false
		}
		for _, u := range e.uses[c] {
			if !e.cfg.dominates(def, u) {
				return false
			}
		}
	}
	return true
}

// dedupe removes repeated block uses in place, preserving their first order.
func dedupe(xs []int) []int {
	if len(xs) < 2 {
		return xs
	}
	out := xs[:0]
	if len(xs) <= 8 {
		for _, x := range xs {
			if !slices.Contains(out, x) {
				out = append(out, x)
			}
		}
		return out
	}
	seen := make(map[int]bool, len(xs))
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

// speculatable reports whether computing c on paths that do not need it is
// acceptable: single-cycle operations are cheaper than the branch structure
// needed to avoid them.
func (e *elaborator) speculatable(c int32) bool { return opCost(e.chosen(c).op) <= 1 }

// anticipated reports whether every path from b reaches a block of uses
// before leaving the region b dominates (Morel & Renvoise down-safety).
// Paths that cycle back without leaving count as anticipating.
func (e *elaborator) anticipated(b int, uses []int) bool {
	inUses := make(map[int]bool, len(uses))
	for _, u := range uses {
		inUses[u] = true
	}
	state := map[int]uint8{} // 1 visiting, 2 yes, 3 no
	var ant func(x int) bool
	ant = func(x int) bool {
		switch state[x] {
		case 1, 2:
			return true
		case 3:
			return false
		}
		if inUses[x] {
			state[x] = 2
			return true
		}
		succ := e.cfg.succ[x]
		if len(succ) == 0 {
			state[x] = 3
			return false
		}
		state[x] = 1
		for _, s := range succ {
			if !e.cfg.dominates(b, s) || !ant(s) {
				state[x] = 3
				return false
			}
		}
		state[x] = 2
		return true
	}
	return ant(b)
}

type placementSpan struct{ start, end int }

func (e *elaborator) placements(c int32) []int {
	p := e.places[c]
	return e.placementBlocks[p.start:p.end]
}

// placeGroups chooses the blocks computing c. A use set is served by its
// dominator-tree LCA when that is down-safe (or c is cheap enough to
// speculate), hoisted toward the operands' earliest block as far as that
// lowers the loop depth without losing down-safety. Otherwise the uses are
// split by the LCA's dominator-tree children and placed separately, so an
// expensive computation never runs on a path that does not use it: lazy
// code motion's safety criterion inside Click's GCM.
func (e *elaborator) placeGroups(c int32, uses []int, early int, out []int) []int {
	l := uses[0]
	for _, u := range uses[1:] {
		l = e.lca(l, u)
	}
	cheap := e.speculatable(c)
	if cheap || e.anticipated(l, uses) {
		pick := l
		for b := l; ; b = e.cfg.idom[b] {
			if e.cfg.loopDepth(b) < e.cfg.loopDepth(pick) && (cheap || e.anticipated(b, uses)) {
				pick = b
			}
			if b == early {
				break
			}
		}
		if pick != l {
			e.hoisted++
		}
		return append(out, pick)
	}
	groups := map[int][]int{}
	var order []int
	for _, u := range uses {
		child := u
		for e.cfg.idom[child] != l {
			child = e.cfg.idom[child]
		}
		if _, ok := groups[child]; !ok {
			order = append(order, child)
		}
		groups[child] = append(groups[child], u)
	}
	for _, child := range order {
		out = e.placeGroups(c, groups[child], early, out)
	}
	return out
}

// preMerge is a phi created by partial-redundancy elimination.
type preMerge struct {
	class int32
	dst   Value
}

// mergePartialRedundancy turns a placement p at a join into a phi when the
// value is already available on some incoming edges: the computation is
// inserted on the other (single-successor) predecessors, which is safe
// because p is down-safe, and the phi replaces the recomputation (Knoop,
// Rüthing & Steffen, "Lazy Code Motion", PLDI 1992). It returns the blocks
// at which c's operands are read.
func (e *elaborator) mergePartialRedundancy(c int32, places []int, early int) []int {
	if len(places) == 1 {
		return places // no other placement can supply an incoming edge
	}
	var operandUses []int
	available := func(pred, self int) bool {
		for _, q := range places {
			if q != self && e.cfg.dominates(q, pred) {
				return true
			}
		}
		return false
	}
	for _, p := range places {
		preds := e.cfg.pred[p]
		if len(preds) < 2 || p == early || !e.cfg.dominates(early, p) {
			operandUses = append(operandUses, p)
			continue
		}
		var missing []int
		ok := true
		for _, q := range preds {
			if e.cfg.dominates(p, q) {
				ok = false // a back edge: the merge would feed itself
				break
			}
			if available(q, p) {
				continue
			}
			if len(e.cfg.succ[q]) != 1 {
				ok = false
				break
			}
			missing = append(missing, q)
		}
		if !ok || len(missing) == len(preds) {
			operandUses = append(operandUses, p)
			continue
		}
		if e.preJoin[c] == nil {
			e.preJoin[c] = map[int]bool{}
		}
		e.preJoin[c][p] = true
		operandUses = append(operandUses, missing...)
	}
	return operandUses
}

func (e *elaborator) fresh(c int32) Value {
	for len(e.origName[c]) > 0 {
		id := e.origName[c][0]
		e.origName[c] = e.origName[c][1:]
		return regValue(id)
	}
	v := regValue(e.next)
	e.next++
	return v
}

// placementValues keeps the common single materialization in the class row.
// Only split placements and PRE predecessors need the secondary map.
type placementValues struct {
	primary Value
	block   int
	extra   map[int]Value
}

func (e *elaborator) setValue(c int32, b int, v Value) {
	row, ok := e.value[c]
	if !ok || row.block == b {
		row.primary, row.block = v, b
		e.value[c] = row
		return
	}
	if row.extra == nil {
		row.extra = make(map[int]Value)
		e.value[c] = row
	}
	row.extra[b] = v
}

func (e *elaborator) valueAt(c int32, b int) (Value, bool) {
	row := e.value[c]
	if row.primary.Kind != NoValue && row.block == b {
		return row.primary, true
	}
	v, ok := row.extra[b]
	return v, ok
}

// operand returns the value of class c, emitting it (and operands placed in
// the same block) into out when it belongs to block b.
func (e *elaborator) operand(c int32, b int, out *[]Inst) (Value, bool) {
	c = e.g.find(c)
	nd := e.chosen(c)
	switch nd.kind {
	case egConst:
		return immediate(nd.imm), true
	case egLeaf:
		reg := int(nd.imm)
		if v, ok := e.alias[reg]; ok {
			return v, true
		}
		if e.defBlock[reg] == b && !e.defined[reg] {
			return Value{}, false
		}
		return regValue(reg), true
	}
	// The placement serving b is the one that dominates it; a join
	// placement merged by a phi has its value from the block start.
	place := -1
	for _, p := range e.placements(c) {
		if e.cfg.dominates(p, b) && (place < 0 || e.domDepth[p] > e.domDepth[place]) {
			place = p
		}
	}
	if v, ok := e.valueAt(c, place); ok {
		return v, true
	}
	if place != b {
		// A predecessor feeding a merge phi computes its own copy.
		if !e.insertingFor(c, b) {
			return Value{}, false
		}
		place = b
	}
	ins, n := e.inputs(nd)
	var vals [4]Value
	for i, k := range ins[:n] {
		v, ok := e.operand(k, b, out)
		if !ok {
			return Value{}, false
		}
		vals[i] = v
	}
	inst := Inst{Op: nd.op, Dst: e.fresh(c)}
	switch {
	case nd.op != OpSelect:
		inst.A = vals[0]
		if opShapes[nd.op].b != opdNone {
			inst.B = vals[1]
		}
	case n == 4:
		set, _ := e.fusedSet(nd.kids[0])
		inst.Cmp, _ = CondOf(set.op)
		inst.A, inst.B, inst.C, inst.D = vals[0], vals[1], vals[2], vals[3]
		if inst.A.Kind == Immediate && inst.B.Kind != Immediate {
			inst.A, inst.B, inst.Cmp = inst.B, inst.A, inst.Cmp.Swapped()
		}
	default:
		inst.Cmp, inst.A, inst.C, inst.D = CondNZ, vals[0], vals[1], vals[2]
	}
	*out = append(*out, inst)
	e.setValue(c, place, inst.Dst)
	return inst.Dst, true
}

// valueAtEnd is c's materialized value available at the end of block b.
func (e *elaborator) valueAtEnd(c int32, b int) (Value, bool) {
	nd := e.chosen(c)
	if nd.kind == egConst {
		return immediate(nd.imm), true
	}
	row := e.value[c]
	best, v := -1, Value{}
	if row.primary.Kind != NoValue && e.cfg.dominates(row.block, b) {
		best, v = row.block, row.primary
	}
	for p, w := range row.extra {
		if e.cfg.dominates(p, b) && (best < 0 || e.domDepth[p] > e.domDepth[best]) {
			best, v = p, w
		}
	}
	return v, best >= 0
}

// insertingFor reports whether b is a predecessor that must compute c for a
// partial-redundancy merge phi in one of its successors.
func (e *elaborator) insertingFor(c int32, b int) bool {
	for p := range e.preJoin[c] {
		for _, q := range e.cfg.pred[p] {
			if q == b {
				return true
			}
		}
	}
	return false
}

// elaborate rewrites every reachable block. It reports false (leaving fn
// untouched) when the extracted program cannot be scheduled.
func (e *elaborator) elaborate() bool {
	count := 0
	for bi := range e.fn.Blocks {
		for ii := range e.fn.Blocks[bi].Insts {
			inst := &e.fn.Blocks[bi].Insts[ii]
			if !floating(inst) && !isCopy(inst) {
				if e.cfg.reachable(bi) {
					count++
				}
				if inst.Dst.Kind == VReg {
					e.defBlock[inst.Dst.ID] = bi
				}
			}
		}
	}
	if !e.schedule() {
		return false
	}
	e.value = make(map[int32]placementValues, len(e.order))
	e.defined = make(map[int]bool)
	e.alias = make(map[int]Value)
	e.next = maxVReg(e.fn) + 1
	nblocks := len(e.fn.Blocks)
	byBlock := make([][]int32, nblocks)
	prePhis := make([][]preMerge, nblocks)
	for _, c := range e.order {
		for _, p := range e.placements(c) {
			count++
			if e.preJoin[c][p] {
				dst := regValue(e.next)
				e.next++
				e.setValue(c, p, dst)
				prePhis[p] = append(prePhis[p], preMerge{class: c, dst: dst})
				for _, q := range e.cfg.pred[p] {
					byBlock[q] = append(byBlock[q], c)
					count++
				}
				continue
			}
			byBlock[p] = append(byBlock[p], c)
		}
	}
	// Stage all rewritten blocks in one instruction buffer. Record
	// offsets rather than slices, since an append can move the buffer.
	type stagedBlock struct {
		start, end, prePhiStart int
		term                    Term
	}
	out := make([]stagedBlock, nblocks)
	list := make([]Inst, 0, count)
	phiArgs := make(map[*PhiArg]Value)
	scope := make(map[callKey]Value)
	var undo []callKey

	var walk func(b int) bool
	walk = func(b int) bool {
		blk := &e.fn.Blocks[b]
		start, mark := len(list), len(undo)
		nphi := phiCount(blk)
		list = append(list, blk.Insts[:nphi]...)
		for _, m := range prePhis[b] {
			list = append(list, Inst{Op: OpPhi, Dst: m.dst})
		}
		for ii := range nphi {
			e.defined[blk.Insts[ii].Dst.ID] = true
		}
		for ii := nphi; ii < len(blk.Insts); ii++ {
			inst := blk.Insts[ii]
			if floating(&inst) || isCopy(&inst) {
				continue
			}
			ok := true
			inst.Args = slices.Clone(inst.Args)
			forEachUse(&inst, func(v *Value) {
				if v.Kind == VReg && ok {
					*v, ok = e.operand(e.operandClass(*v), b, &list)
				}
			})
			if !ok {
				return false
			}
			if inst.Op == OpCall && e.pure[inst.Target] && inst.Dst.Kind == VReg {
				key := keyForCall(&inst)
				if v, hit := scope[key]; hit {
					e.alias[inst.Dst.ID] = v
					e.defined[inst.Dst.ID] = true
					e.reused++
					continue
				}
				undo = append(undo, key)
				scope[key] = inst.Dst
			}
			list = append(list, inst)
			if inst.Dst.Kind == VReg {
				e.defined[inst.Dst.ID] = true
			}
		}
		// Phi arguments and terminator operands are read at the end of b.
		for _, s := range successorLabels(&blk.Term) {
			succ := &e.fn.Blocks[e.cfg.index[s]]
			for ii := range phiCount(succ) {
				phi := &succ.Insts[ii]
				for k := range phi.Phi {
					arg := &phi.Phi[k]
					if arg.Pred != blk.Label || arg.Value.Kind != VReg {
						continue
					}
					v, ok := e.operand(e.operandClass(arg.Value), b, &list)
					if !ok {
						return false
					}
					phiArgs[arg] = v
				}
			}
		}
		t := blk.Term
		switch t.Kind {
		case TermReturn, TermExit:
			if t.Value.Kind == VReg {
				v, ok := e.operand(e.operandClass(t.Value), b, &list)
				if !ok {
					return false
				}
				t.Value = v
			}
		case TermIf:
			c := e.g.find(e.termClass[b])
			if k, isConst := e.g.constOf(c); isConst {
				t.Cmp, t.A, t.B = CondNZ, immediate(k), Value{}
				break
			}
			if e.fused[b] {
				nd := e.chosen(c)
				a, okA := e.operand(nd.kids[0], b, &list)
				bb, okB := e.operand(nd.kids[1], b, &list)
				if !okA || !okB {
					return false
				}
				cond, _ := CondOf(nd.op)
				if a.Kind == Immediate && bb.Kind != Immediate {
					a, bb, cond = bb, a, cond.Swapped()
				}
				t.Cmp, t.A, t.B = cond, a, bb
				break
			}
			v, ok := e.operand(c, b, &list)
			if !ok {
				return false
			}
			t.Cmp, t.A, t.B = CondNZ, v, Value{}
		}
		// Classes placed here for the benefit of dominated blocks.
		for _, c := range byBlock[b] {
			if _, ok := e.operand(c, b, &list); !ok {
				return false
			}
		}
		out[b] = stagedBlock{start: start, end: len(list), prePhiStart: start + nphi, term: t}
		for _, child := range e.cfg.children[b] {
			if !walk(child) {
				return false
			}
		}
		for _, key := range undo[mark:] {
			delete(scope, key)
		}
		undo = undo[:mark]
		return true
	}
	if !walk(0) {
		return false
	}
	// Populate every new phi before publishing any block: a predecessor
	// without an available value must leave the input function unchanged.
	for _, b := range e.cfg.rpo {
		for i, m := range prePhis[b] {
			phi := &list[out[b].prePhiStart+i]
			preds := e.cfg.pred[b]
			phi.Phi = make([]PhiArg, len(preds))
			for j, q := range preds {
				v, ok := e.valueAtEnd(m.class, q)
				if !ok {
					return false
				}
				phi.Phi[j] = PhiArg{Pred: e.fn.Blocks[q].Label, Value: v}
			}
		}
	}
	for _, b := range e.cfg.rpo {
		row, blk := &out[b], &e.fn.Blocks[b]
		blk.Insts = nil
		if row.start != row.end {
			blk.Insts = list[row.start:row.end:row.end]
		}
		blk.Term = row.term
	}
	for arg, v := range phiArgs {
		arg.Value = v
	}
	return true
}
