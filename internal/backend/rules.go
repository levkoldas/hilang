package backend

import (
	"encoding/binary"
	"sync"

	"hilang/internal/bv"
)

// ruleID names one built-in rewrite rule site of the e-graph.
type ruleID uint16

const (
	ruleSelectConst ruleID = iota + 1
	ruleSelectSame
	ruleSelectBool
	ruleSelectNotBool
	ruleAddZero
	ruleAddReassoc
	ruleAddNeg
	ruleSubSelf
	ruleSubConst
	ruleNegNeg
	ruleSubNeg
	ruleMulZero
	ruleMulOne
	ruleMulNegOne
	ruleMulPow2
	ruleMulNegPow2
	ruleMulPow2Plus1
	ruleMulPow2Minus1
	ruleMulReassoc
	ruleMulShl
	ruleShiftZero
	ruleShiftMask
	ruleShiftByZero
	ruleShiftCombine
	ruleDivMagic
	ruleModMagic
	ruleSetSelf
	ruleSetSwap
	ruleSetOfSet
	ruleSetOfDiff
	ruleSetBoolOne
	ruleBitIdempotent
	ruleBitAbsorb
	ruleBitIdentity
	ruleAndBool
	ruleXorSelf
	ruleXorBool
	ruleBitReassoc
	ruleLaw
	ruleModTest
	ruleCtzOdd
	ruleCount
)

var ruleNames = [ruleCount]string{
	ruleSelectConst: "select-const", ruleSelectSame: "select-same", ruleSelectBool: "select-bool",
	ruleSelectNotBool: "select-not-bool", ruleAddZero: "add-zero", ruleAddReassoc: "add-reassoc",
	ruleAddNeg: "add-neg", ruleSubSelf: "sub-self", ruleSubConst: "sub-const", ruleNegNeg: "neg-neg",
	ruleSubNeg: "sub-neg", ruleMulZero: "mul-zero", ruleMulOne: "mul-one", ruleMulNegOne: "mul-neg-one",
	ruleMulPow2: "mul-pow2", ruleMulNegPow2: "mul-neg-pow2", ruleMulPow2Plus1: "mul-pow2-plus-1",
	ruleMulPow2Minus1: "mul-pow2-minus-1", ruleMulReassoc: "mul-reassoc", ruleMulShl: "mul-shl",
	ruleShiftZero: "shift-zero", ruleShiftMask: "shift-mask", ruleShiftByZero: "shift-by-zero",
	ruleShiftCombine: "shift-combine", ruleDivMagic: "div-magic", ruleModMagic: "mod-magic",
	ruleSetSelf: "set-self", ruleSetSwap: "set-swap", ruleSetOfSet: "set-of-set", ruleSetOfDiff: "set-of-diff",
	ruleSetBoolOne: "set-bool-one", ruleBitIdempotent: "bit-idempotent", ruleBitAbsorb: "bit-absorb",
	ruleBitIdentity: "bit-identity", ruleAndBool: "and-bool", ruleXorSelf: "xor-self", ruleXorBool: "xor-bool",
	ruleBitReassoc: "bit-reassoc", ruleLaw: "law", ruleModTest: "mod-test",
	ruleCtzOdd: "ctz-odd",
}

func (r ruleID) String() string { return ruleNames[r] }

// Claim relations of rule unions.
const (
	relBDD   = "bdd"
	relRing  = "ring"
	relMagic = "magic-division"
	// relFold: a constant-operand node equals its folded value; the
	// payload is "<op> <a> <b> <result>" in decimal.
	relFold = "fold"
)

// ruleClaim is the proof record of one union: the rule, how it was proved
// and the payload a checker re-proves it from (the prefix encodings of both
// sides; for magic-division the triple and the quotient over Var(0)).
type ruleClaim struct {
	rule     ruleID
	relation string
	lhs, rhs []byte
	magic    [3]int64
}

// payload is the claim's proof payload: for bdd and ring two
// length-prefixed bv encodings; for magic-division a byte (0 division, 1
// remainder), the varint triple and the length-prefixed rhs encoding.
func (c ruleClaim) payload() []byte {
	if c.relation == relFold || c.relation == relValueGraph || c.relation == relRanges || c.relation == relBlockOrder || c.relation == relOverflow || c.relation == relBPFStack ||
		c.relation == relConstResult || c.relation == relWitness {
		return c.lhs
	}
	var b []byte
	if c.relation == relMagic {
		kind := byte(0)
		if c.rule == ruleModMagic {
			kind = 1
		}
		b = append(b, kind)
		for _, v := range c.magic {
			b = binary.AppendVarint(b, v)
		}
	} else {
		b = binary.AppendUvarint(b, uint64(len(c.lhs)))
		b = append(b, c.lhs...)
	}
	b = binary.AppendUvarint(b, uint64(len(c.rhs)))
	return append(b, c.rhs...)
}

// proofCache memoizes proofs of canonical (variable-renumbered) claims for
// the whole process: a proof depends only on the two expressions.
var proofCache sync.Map // [2]string → proofResult

type proofResult struct {
	relation string
	ok       bool
}

// proveRule proves lhs ≡ rhs, first refuting cheaply on sample inputs,
// then by bv.Equivalent; it returns the relation that proved it.
func proveRule(lhs, rhs *bv.Expr, vars int, lk, rk string) (string, bool) {
	key := [2]string{lk, rk}
	if v, ok := proofCache.Load(key); ok {
		r := v.(proofResult)
		return r.relation, r.ok
	}
	var r proofResult
	refuted := false
	inputs := make([]uint64, vars)
	for s := range superoptSamples {
		for i := range inputs {
			inputs[i] = superoptSamples[(s+i)%len(superoptSamples)][i%2] + uint64(i)
		}
		if bv.Eval(lhs, inputs) != bv.Eval(rhs, inputs) {
			refuted = true
			break
		}
	}
	if !refuted {
		r.relation, r.ok = bv.Equivalent(lhs, rhs, bv.ClaimLimit)
	}
	proofCache.Store(key, r)
	return r.relation, r.ok
}

const (
	// egProofDepth bounds how far a side is unfolded into a bv expression;
	// deeper classes become variables.
	egProofDepth = 16
	// egShallowDepth is the unfolding depth of the second attempt at a
	// rule instance the full unfolding did not prove: its operands' own
	// operands become variables, so a rule that holds whatever they are
	// (ctz(x | 1) = 0) is proved however large x's BDD would be.
	egShallowDepth = 2
	// egMagicDepth bounds the unfolding of a magic-division quotient, deep
	// enough for the whole emitted template.
	egMagicDepth = 16
)

// ruleUnion unions node id with class r when rule's instance is proved:
// by bv.Equivalent over both sides unfolded to bv expressions (to
// egProofDepth, then, if that fails, to egShallowDepth: an identity over
// variables holds for every value of the classes they stand for), or, for
// constant division and remainder, by the Granlund–Montgomery hypothesis
// on the recorded triple together with the quotient's match against the
// emitted template. An unproved union is refused.
func (g *egraph) ruleUnion(rule ruleID, id, r int32) {
	if g.find(id) == g.find(r) {
		return
	}
	relation := ""
	var lhs, rhs []byte
	if rule == ruleDivMagic || rule == ruleModMagic {
		dividend := g.find(g.nodes[id].kids[0])
		_, rhsExpr, _ := bv.Canonical(bv.Var(int(dividend)), g.unfoldClassDeep(r, dividend, 0))
		if bv.DivisionMatches(rule == ruleModMagic, g.magic[0], g.magic[1], uint64(g.magic[2]), rhsExpr, bv.ClaimLimit) {
			relation, rhs = relMagic, rhsExpr.Encode()
		}
	} else {
		for _, start := range [...]int{0, egProofDepth - egShallowDepth} {
			lhsExpr, rhsExpr, vars := bv.Canonical(g.unfoldNode(id, start), g.unfoldClass(r, start))
			lhs, rhs = lhsExpr.Encode(), rhsExpr.Encode()
			if relation, _ = proveRule(lhsExpr, rhsExpr, vars, string(lhs), string(rhs)); relation != "" {
				break
			}
		}
	}
	if relation == "" {
		g.refused++
		return
	}
	g.claims = append(g.claims, ruleClaim{rule: rule, relation: relation, lhs: lhs, rhs: rhs, magic: g.magic})
	g.union(id, r, g.just(int32(len(g.claims)-1)))
}

// lawUnion unions id with r by the kernel-proved user law l, recorded as a
// ring claim over l's two sides. Every kernel-proved ℤ identity of + - * is
// a polynomial identity, so a law the ring normal form rejects is a
// frontend bug and its union is refused.
func (g *egraph) lawUnion(l egLaw, id, r int32) {
	if g.find(id) == g.find(r) {
		return
	}
	vars := map[string]int{}
	from, to := lawExpr(l.from, vars), lawExpr(l.to, vars)
	if !bv.RingEqual(from, to) {
		g.refused++
		return
	}
	g.claims = append(g.claims, ruleClaim{rule: ruleLaw, relation: relRing, lhs: from.Encode(), rhs: to.Encode()})
	g.union(id, r, g.just(int32(len(g.claims)-1)))
}

// lawExpr renders a law side as a bv expression, its variables numbered
// in first appearance.
func lawExpr(p *lawPattern, vars map[string]int) *bv.Expr {
	switch {
	case p.isVar:
		k, ok := vars[p.name]
		if !ok {
			k = len(vars)
			vars[p.name] = k
		}
		return bv.Var(k)
	case p.isConst:
		return bv.Const(p.value)
	}
	return bv.Bin(p.op.String(), lawExpr(p.kids[0], vars), lawExpr(p.kids[1], vars))
}

// unfoldClassDeep renders class c for a magic-division claim: the class
// stop (the dividend) is a variable, every other class the member the
// rule built (its witness), its constant, or else an opaque variable.
func (g *egraph) unfoldClassDeep(c, stop int32, depth int) *bv.Expr {
	root := g.find(c)
	if root == stop || depth >= egMagicDepth {
		return bv.Var(int(root))
	}
	if n, ok := g.witness[root]; ok && g.find(n) == root && g.nodes[n].kind == egOp {
		nd := &g.nodes[n]
		kid := func(k int) *bv.Expr { return g.unfoldClassDeep(nd.kids[k], stop, depth+1) }
		switch nd.op {
		case OpAdd, OpSub, OpAnd, OpMul:
			return bv.Bin(nd.op.String(), kid(0), kid(1))
		case OpMulHi:
			return bv.MulHi(kid(0), kid(1))
		case OpUMulHi:
			return bv.UMulHi(kid(0), kid(1))
		case OpSar:
			if v, ok := g.constOf(nd.kids[1]); ok {
				return bv.Shift("sar", kid(0), v)
			}
		}
	}
	if v, ok := g.constOf(root); ok {
		return bv.Const(v)
	}
	return bv.Var(int(root))
}

// unfoldClass renders class c as a bv expression: the member a rule
// matched or built if any (witness), else the class's first node; past
// egProofDepth a constant class is its constant, any other a variable.
func (g *egraph) unfoldClass(c int32, depth int) *bv.Expr {
	root := g.find(c)
	if depth >= egProofDepth {
		if v, ok := g.constOf(root); ok {
			return bv.Const(v)
		}
		return bv.Var(int(root))
	}
	n, ok := g.witness[root]
	if !ok || g.find(n) != root {
		n = root
	}
	return g.unfoldNode(n, depth)
}

// unfoldNode renders node n; operations without a bv counterpart, and
// shifts by a variable amount, are variables named by their class.
func (g *egraph) unfoldNode(n int32, depth int) *bv.Expr {
	nd := &g.nodes[n]
	opaque := bv.Var(int(g.find(n)))
	switch nd.kind {
	case egConst:
		return bv.Const(nd.imm)
	case egLeaf:
		return opaque
	}
	kid := func(k int) *bv.Expr { return g.unfoldClass(nd.kids[k], depth+1) }
	switch nd.op {
	case OpAdd, OpSub, OpAnd, OpOr, OpXor:
		return bv.Bin(nd.op.String(), kid(0), kid(1))
	case OpMul:
		if v, ok := g.constOf(nd.kids[1]); ok {
			return bv.Bin("mul", kid(0), bv.Const(v))
		}
		if v, ok := g.constOf(nd.kids[0]); ok {
			return bv.Bin("mul", kid(1), bv.Const(v))
		}
	case OpShl, OpSar:
		if v, ok := g.constOf(nd.kids[1]); ok {
			return bv.Shift(nd.op.String(), kid(0), v)
		}
	case OpMulHi:
		return bv.MulHi(kid(0), kid(1))
	case OpUMulHi:
		return bv.UMulHi(kid(0), kid(1))
	case OpAndNot:
		return bv.Bin("and", kid(0), bv.Not(kid(1)))
	case OpCtz:
		return bv.Ctz(kid(0))
	case OpSelect:
		return bv.Select(kid(0), kid(1), kid(2))
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		c, _ := CondOf(nd.op)
		return bv.Set(c.String(), kid(0), kid(1))
	}
	return opaque
}
