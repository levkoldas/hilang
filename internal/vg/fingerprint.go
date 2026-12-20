package vg

import (
	"encoding/binary"
	"slices"
	"sync"

	"hilang/internal/bv"
)

// Fingerprint-then-prove (as in Souper and Peggy): every pure integer
// node's acyclic cone — add, sub, mul, mulhi, and, or, xor, and-not,
// shifts by constants, comparisons and non-world gammas — cut at fpDepth
// with other classes as atoms, is evaluated on fpVectors fixed
// pseudo-random atom assignments; nodes of different classes with equal
// signatures are then proved equal exactly by fpEqual. Every choice is
// deterministic, so a checker re-running Prove makes the same unions.
const (
	fpDepth   = 6
	fpVectors = 8
	fpCalls   = 256     // equality proofs per pass
	fpAtoms   = 12      // most atoms a bitwise equality enumerates
	fpLimit   = 1 << 14 // BDD node limit of one non-bitwise proof
	fpSeed    = 0x9E3779B97F4A7C15
)

const (
	fpMemoBytes      = 64 << 20 // key bytes the process-wide proof memo retains
	fpMaxTree        = 1 << 15  // most expression nodes a non-bitwise proof expands
	fpScratchExprs   = 2048
	fpShareThreshold = 64 // avoid rebuilding small expression pairs for the BDD
	fpProbes         = 64 // structured atom assignments tried before a proof
	fpProbeRounds    = 16 // rounds of fpProbes assignments tried before a BDD
)

// Term operations.
const (
	fpAtom uint8 = iota
	fpConst
	fpAnd
	fpOr
	fpXor
	fpAndn
	fpAdd
	fpSub
	fpMul
	fpMulHi
	fpShl // by the constant val
	fpSar // by the constant val
	fpSet // comparison val (an index into fpSets) of a and b
	fpGamma
)

// fpOpOf is the term operation of a node operation: for a comparison,
// set is its index into fpSets.
func fpOpOf(op string) (t uint8, set uint64, ok bool) {
	switch op {
	case "and":
		return fpAnd, 0, true
	case "or":
		return fpOr, 0, true
	case "xor":
		return fpXor, 0, true
	case "andn":
		return fpAndn, 0, true
	case "add":
		return fpAdd, 0, true
	case "sub":
		return fpSub, 0, true
	case "mul":
		return fpMul, 0, true
	case "mulhi":
		return fpMulHi, 0, true
	case "shl":
		return fpShl, 0, true
	case "sar":
		return fpSar, 0, true
	case "seteq":
		return fpSet, fpEq, true
	case "setne":
		return fpSet, fpNe, true
	case "setlt":
		return fpSet, fpLt, true
	case "setle":
		return fpSet, fpLe, true
	case "setgt":
		return fpSet, fpGt, true
	case "setge":
		return fpSet, fpGe, true
	case "gamma":
		return fpGamma, 0, true
	}
	return 0, 0, false
}

// Comparisons of an fpSet term, indices into fpSets.
const (
	fpEq = iota
	fpNe
	fpLt
	fpLe
	fpGt
	fpGe
)

var fpSets = [...]string{fpEq: "eq", fpNe: "ne", fpLt: "lt", fpLe: "le", fpGt: "gt", fpGe: "ge"}

// fpExpandable reports whether the fingerprint cone expands nd; shifts
// expand only by a constant (konst).
func fpExpandable(nd *Node, konst func(int32) (uint64, bool)) bool {
	op, _, ok := fpOpOf(nd.Op)
	switch {
	case !ok:
		return false
	case op == fpGamma:
		return len(nd.Kids) == 3 && nd.Text != "w"
	case op == fpShl || op == fpSar:
		_, k := konst(nd.Kids[1])
		return len(nd.Kids) == 2 && k
	}
	return len(nd.Kids) == 2
}

// splitmix64 is Steele, Lea and Flood's SplitMix64 finalizer.
func splitmix64(x uint64) uint64 {
	x += 0x9E3779B97F4A7C15
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ^ (x >> 27)) * 0x94D049BB133111EB
	return x ^ (x >> 31)
}

// fpTerm is one term node: an atom (val = class), a constant (val) or an
// operation on terms a, b (and c for a gamma), with its signature and
// whether every operation in it is bitwise.
type fpTerm struct {
	op      uint8
	a, b, c int32
	val     uint64
	sig     [fpVectors]uint64
	bitwise bool
}

// fpEval applies one operation to concrete operands.
func fpEval(t *fpTerm, x, y, z uint64) uint64 {
	switch t.op {
	case fpAnd:
		return x & y
	case fpOr:
		return x | y
	case fpXor:
		return x ^ y
	case fpAndn:
		return x &^ y
	case fpAdd:
		return x + y
	case fpSub:
		return x - y
	case fpMul:
		return x * y
	case fpShl:
		return x << (t.val & 63)
	case fpSar:
		return uint64(int64(x) >> (t.val & 63))
	case fpGamma:
		if x != 0 {
			return y
		}
		return z
	case fpMulHi:
		v, _ := bv.EvalOp("mulhi", x, y)
		return v
	}
	var holds bool
	switch t.val {
	case fpEq:
		holds = x == y
	case fpNe:
		holds = x != y
	case fpLt:
		holds = int64(x) < int64(y)
	case fpLe:
		holds = int64(x) <= int64(y)
	case fpGt:
		holds = int64(x) > int64(y)
	default:
		holds = int64(x) >= int64(y)
	}
	if holds {
		return 1
	}
	return 0
}

type fpNodeState struct {
	memo, atom int32 // class term and atom term, one-based
	term, next int32 // candidate's term and one-based bucket link
	onStack    bool
}

type fpBucket struct{ first, last int32 } // one-based node IDs

type fpScratch struct {
	terms   []fpTerm
	exprs   []bv.Expr
	nodes   []fpNodeState
	buckets idTable // signature hash → one-based index into order
	order   []fpBucket
	key     []byte
	cone    []int32
	vals    [][fpProbes]uint64

	// Per-term and per-atom-class state of one proof, valid where its
	// mark equals the current stamp, so no walk needs clearing: term
	// visits (key numbering, expanded tree sizes, probe slots, bitwise
	// evaluation) and the atoms' variable numbers.
	termStamp, atomStamp, evalStamp uint32
	termMark, atomMark, evalMark    []uint32
	first, size, probe              []int32
	atomVar                         []int32
	evalVal                         []uint64
	atoms                           int // variables numbered in this proof
	firstVisits                     int32
	count                           int // bv.Expr nodes of the expanded trees
}

// nextStamp advances a stamp, clearing its marks when it wraps.
func nextStamp(stamp *uint32, marks []uint32) {
	*stamp++
	if *stamp == 0 {
		clear(marks)
		*stamp = 1
	}
}

// beginTerms starts a term walk over n terms.
func (w *fpScratch) beginTerms(n int) {
	if len(w.termMark) < n {
		w.termMark = make([]uint32, n)
		w.first, w.size, w.probe = make([]int32, n), make([]int32, n), make([]int32, n)
		w.termStamp = 0
	}
	nextStamp(&w.termStamp, w.termMark)
}

// visit marks term t visited in the current walk and reports whether it
// was new.
func (w *fpScratch) visit(t int32) bool {
	if w.termMark[t] == w.termStamp {
		return false
	}
	w.termMark[t] = w.termStamp
	return true
}

// atomVariable numbers atom class c in first-visit order.
func (w *fpScratch) atomVariable(c uint64) int {
	if int(c) >= len(w.atomMark) {
		n := max(int(c)+1, 2*len(w.atomMark))
		w.atomMark = append(w.atomMark, make([]uint32, n-len(w.atomMark))...)
		w.atomVar = append(w.atomVar, make([]int32, n-len(w.atomVar))...)
	}
	if w.atomMark[c] != w.atomStamp {
		w.atomMark[c] = w.atomStamp
		w.atomVar[c] = int32(w.atoms)
		w.atoms++
	}
	return int(w.atomVar[c])
}

// fpProofs memoizes non-bitwise decisions for the whole process: every
// pass, function, optimization level and module that meets the same pair
// of terms (encoded in prefix order over densely numbered atoms) reuses
// the decision. A decision is a function of the key alone — the ring
// normal form and the BDD build are deterministic in the encoded trees —
// so a hit answers exactly what a recomputation would. The memo is
// cleared once its keys exceed fpMemoBytes.
var fpProofs struct {
	sync.RWMutex
	decided map[string]bool
	bytes   int
}

func fpRecall(key []byte) (proved, ok bool) {
	fpProofs.RLock()
	proved, ok = fpProofs.decided[string(key)]
	fpProofs.RUnlock()
	return proved, ok
}

func fpRemember(key []byte, proved bool) {
	fpProofs.Lock()
	defer fpProofs.Unlock()
	if fpProofs.decided == nil || fpProofs.bytes+len(key) > fpMemoBytes {
		fpProofs.decided = make(map[string]bool)
		fpProofs.bytes = 0
	}
	if _, ok := fpProofs.decided[string(key)]; !ok {
		fpProofs.decided[string(key)] = proved
		fpProofs.bytes += len(key)
	}
}

// fpProbe is the value of atom class c under probe p. The uniformly
// random signature vectors almost never draw small integers, equal
// operands, powers of two or the signed extremes, so comparisons and masks
// of different classes often share signatures; these assignments tell most
// of them apart concretely, before any proof is attempted. A quarter of
// the probes draw every atom from {0, 1, -1, 2}, which satisfies
// conjunctions of equality tests with useful probability.
func fpProbe(c uint64, p int) uint64 {
	h := splitmix64(fpSeed ^ 0x5851F42D4C957F2D ^ (c*fpProbes + uint64(p)))
	k := h >> 58 // 0..63
	switch p % 4 {
	case 0:
		return [4]uint64{0, 1, ^uint64(0), 2}[h&3]
	case 1:
		return uint64(int64(h&31) - 16) // -16..15
	case 2:
		switch h & 7 {
		case 0, 1:
			return 1 << k
		case 2, 3:
			return (1 << k) - 1
		case 4:
			return -(uint64(1) << k)
		case 5:
			return (1 << 63) + (h >> 8 & 7) // near the minimum
		default:
			return (1<<63 - 1) - (h >> 8 & 7) // near the maximum
		}
	}
	return splitmix64(h)
}

// fpRefuted reports whether x and y differ under some fpProbe assignment
// of the rounds [from, to) of fpProbes assignments each. Terms are
// appended after their operands, so ascending term IDs are a topological
// order of the cone.
func (w *fpScratch) fpRefuted(terms []fpTerm, x, y int32, from, to int) bool {
	w.beginTerms(len(terms))
	cone := w.cone[:0]
	var collect func(t int32)
	collect = func(t int32) {
		if t < 0 || !w.visit(t) {
			return
		}
		cone = append(cone, t)
		tt := &terms[t]
		if tt.op != fpAtom && tt.op != fpConst {
			collect(tt.a)
			collect(tt.b)
			collect(tt.c)
		}
	}
	collect(x)
	collect(y)
	slices.Sort(cone)
	w.cone = cone
	vals := slices.Grow(w.vals[:0], len(cone))[:len(cone)]
	w.vals = vals
	for i, t := range cone {
		w.probe[t] = int32(i)
	}
	for round := from; round < to; round++ {
		if w.probeRound(terms, cone, vals, round) && vals[w.probe[x]] != vals[w.probe[y]] {
			return true
		}
	}
	return false
}

// probeRound evaluates the cone under the probe assignments of round.
func (w *fpScratch) probeRound(terms []fpTerm, cone []int32, vals [][fpProbes]uint64, round int) bool {
	for i, t := range cone {
		tt := &terms[t]
		out := &vals[i]
		switch tt.op {
		case fpAtom:
			for p := range fpProbes {
				out[p] = fpProbe(tt.val, round*fpProbes+p)
			}
		case fpConst:
			for p := range fpProbes {
				out[p] = tt.val
			}
		default:
			a := &vals[w.probe[tt.a]]
			b, c := &fpZeros, &fpZeros
			if tt.b >= 0 {
				b = &vals[w.probe[tt.b]]
			}
			if tt.c >= 0 {
				c = &vals[w.probe[tt.c]]
			}
			fpEvalProbes(tt, out, a, b, c)
		}
	}
	return true
}

// fpZeros stands for an absent operand of a probe evaluation.
var fpZeros [fpProbes]uint64

// fpEvalProbes is fpEval over every probe, the operation dispatched once.
func fpEvalProbes(t *fpTerm, out, a, b, c *[fpProbes]uint64) {
	switch t.op {
	case fpAnd:
		for p := range out {
			out[p] = a[p] & b[p]
		}
	case fpOr:
		for p := range out {
			out[p] = a[p] | b[p]
		}
	case fpXor:
		for p := range out {
			out[p] = a[p] ^ b[p]
		}
	case fpAndn:
		for p := range out {
			out[p] = a[p] &^ b[p]
		}
	case fpAdd:
		for p := range out {
			out[p] = a[p] + b[p]
		}
	case fpSub:
		for p := range out {
			out[p] = a[p] - b[p]
		}
	case fpMul:
		for p := range out {
			out[p] = a[p] * b[p]
		}
	case fpShl:
		s := t.val & 63
		for p := range out {
			out[p] = a[p] << s
		}
	case fpSar:
		s := t.val & 63
		for p := range out {
			out[p] = uint64(int64(a[p]) >> s)
		}
	case fpGamma:
		for p := range out {
			if a[p] != 0 {
				out[p] = b[p]
			} else {
				out[p] = c[p]
			}
		}
	default:
		for p := range out {
			out[p] = fpEval(t, a[p], b[p], c[p])
		}
	}
}

// fingerprint applies the rule to the first n nodes.
func (p *prover) fingerprint(n int32, members *classMembers) bool {
	// The scratch lives with the prover, whose pool bounds what it retains.
	w := &p.fpWork
	terms := slices.Grow(w.terms[:0], int(n))
	order := w.order[:0]
	states := slices.Grow(w.nodes[:0], len(p.nodes))[:len(p.nodes)]
	clear(states)
	defer func() { w.terms, w.nodes, w.order = terms[:0], states[:0], order[:0] }()
	konst := &p.konst
	constOf := p.constOfClass
	// A class's term is built once, at the depth of its first visit (the
	// scan order is fixed, so the cut is deterministic; any cut is sound).
	// Constants can share a term at any depth. Exact proofs still visit
	// and convert each occurrence independently.
	add := func(t fpTerm) int32 {
		terms = append(terms, t)
		return int32(len(terms) - 1)
	}
	atom := func(c int32) int32 {
		if t := states[c].atom; t != 0 {
			return t - 1
		}
		t := fpTerm{op: fpAtom, val: uint64(c), bitwise: true}
		for v := range fpVectors {
			t.sig[v] = splitmix64(fpSeed ^ (uint64(c)*fpVectors + uint64(v)))
		}
		id := add(t)
		states[c].atom = id + 1
		return id
	}
	var classTerm func(c int32, depth int) int32
	nodeTerm := func(m int32, depth int) int32 {
		nd := &p.nodes[m]
		op, set, _ := fpOpOf(nd.Op)
		t := fpTerm{op: op, a: classTerm(nd.Kids[0], depth-1), b: -1, c: -1}
		switch t.op {
		case fpShl, fpSar:
			t.val, _ = constOf(nd.Kids[1])
			t.val &= 63
		case fpSet:
			t.val = set
			t.b = classTerm(nd.Kids[1], depth-1)
		case fpGamma:
			t.b, t.c = classTerm(nd.Kids[1], depth-1), classTerm(nd.Kids[2], depth-1)
		default:
			t.b = classTerm(nd.Kids[1], depth-1)
		}
		t.bitwise = t.op <= fpAndn && terms[t.a].bitwise && terms[t.b].bitwise
		for v := range fpVectors {
			var y, z uint64
			if t.b >= 0 {
				y = terms[t.b].sig[v]
			}
			if t.c >= 0 {
				z = terms[t.c].sig[v]
			}
			t.sig[v] = fpEval(&t, terms[t.a].sig[v], y, z)
		}
		return add(t)
	}
	classTerm = func(c int32, depth int) int32 {
		c = p.find(c)
		if v, ok := konst.at(c); ok {
			if t := states[c].memo; t != 0 {
				return t - 1
			}
			t := fpTerm{op: fpConst, val: v, bitwise: true}
			for i := range t.sig {
				t.sig[i] = v
			}
			id := add(t)
			states[c].memo = id + 1
			return id
		}
		if depth == 0 || states[c].onStack {
			return atom(c)
		}
		if t := states[c].memo; t != 0 {
			return t - 1
		}
		t := int32(-1)
		for link := members.first(c); link != 0; link = members.next[link-1] {
			m := link - 1
			if fpExpandable(&p.nodes[m], constOf) {
				states[c].onStack = true
				t = nodeTerm(m, depth)
				states[c].onStack = false
				break
			}
		}
		if t < 0 {
			t = atom(c)
		}
		states[c].memo = t + 1
		return t
	}
	// Link candidates by node ID, keeping both bucket and member order.
	// The proof-call budget makes that order part of the proof's behavior.
	// Buckets are found by a hash of the signature; a bucket whose first
	// node has another signature moves the probe to the next key.
	buckets := &w.buckets
	buckets.reset(int(n))
	for i := range n {
		if !fpExpandable(&p.nodes[i], constOf) {
			continue
		}
		t := nodeTerm(i, fpDepth)
		states[i].term = t
		s := &terms[t].sig
		h := uint64(fnvOffset)
		for _, v := range s {
			h = fnvWord(h, v)
		}
		for {
			slot := buckets.slot(h)
			j := buckets.valAt(slot) - 1
			if j < 0 {
				buckets.setSlot(slot, h, int32(len(order))+1)
				order = append(order, fpBucket{first: i + 1, last: i + 1})
				break
			}
			if b := &order[j]; terms[states[b.first-1].term].sig == *s {
				states[b.last-1].next = i + 1
				b.last = i + 1
				break
			}
			h++
		}
	}
	changed := false
	calls := 0
	failed := map[[2]int32]bool{}
	var firstBuf [8]int32
	firsts := firstBuf[:0]
	for _, b := range order {
		if b.first == b.last {
			continue
		}
		// firsts holds the first node of each class met in the bucket,
		// so finding a node's partner scans past at most the classes
		// merged into its own since.
		firsts = append(firsts[:0], b.first-1)
		for link := states[b.first-1].next; link != 0; link = states[link-1].next {
			i := link - 1
			root := p.find(i)
			partner := int32(-1)
			for _, j := range firsts {
				if p.find(j) != root {
					partner = j
					break
				}
			}
			if partner < 0 {
				continue
			}
			pair := [2]int32{p.find(partner), p.find(i)}
			if calls == fpCalls {
				return changed
			}
			if failed[pair] {
				firsts = append(firsts, i)
				continue
			}
			calls++
			if w.fpEqual(terms, states[partner].term, states[i].term) {
				changed = p.union(i, partner) || changed
			} else {
				failed[pair] = true
				firsts = append(firsts, i)
			}
		}
	}
	return changed
}

// Each bit of a packed word represents a different assignment to the
// six low atoms. Higher atoms are fixed separately for each word.
var fpAtomPatterns = [...]uint64{
	0xaaaaaaaaaaaaaaaa, 0xcccccccccccccccc, 0xf0f0f0f0f0f0f0f0,
	0xff00ff00ff00ff00, 0xffff0000ffff0000, 0xffffffff00000000,
}

var fpBinNames = [...]string{
	fpAnd: "and", fpOr: "or", fpXor: "xor",
	fpAdd: "add", fpSub: "sub", fpMul: "mul",
}

// fpEqual proves terms x and y equal for all atom values. For bitwise
// terms, each bit depends only on that bit of the atoms and constants,
// so we exhaustively test the Boolean functions. Other pairs go through
// ring normalization and then the budgeted BDD.
func (w *fpScratch) fpEqual(terms []fpTerm, x, y int32) bool {
	// Atoms are numbered in prefix order of x then y; the bitwise
	// check and the key number them alike.
	nextStamp(&w.atomStamp, w.atomMark)
	w.atoms = 0
	if terms[x].bitwise && terms[y].bitwise {
		if proved, decided := w.fpBitwiseEqual(terms, x, y); decided {
			return proved
		}
	}
	// Number atoms and size the expression arena while encoding. Keep
	// operand order: the BDD budget depends on construction order.
	w.beginTerms(len(terms))
	w.count, w.firstVisits = 0, 0
	key := w.appendTerm(w.key[:0], terms, x)
	key = w.appendTerm(key, terms, y)
	w.key = key
	count := w.count
	if proved, ok := fpRecall(key); ok {
		return proved
	}
	if count > fpMaxTree || w.fpRefuted(terms, x, y, 0, 1) {
		fpRemember(key, false)
		return false
	}
	// Keep distinct tree occurrences distinct, even if they came from
	// the same term. Ring atom keys distinguish shared references in the
	// encoding, so memoizing the conversion would change proof decisions.
	var nodes []bv.Expr
	if count <= fpScratchExprs {
		if cap(w.exprs) < count {
			w.exprs = make([]bv.Expr, min(fpScratchExprs, max(count, 2*cap(w.exprs))))
		}
		nodes = w.exprs[:count]
	} else {
		nodes = make([]bv.Expr, count)
	}
	next := 0
	save := func(e *bv.Expr) *bv.Expr {
		p := &nodes[next]
		next++
		*p = *e
		return p
	}
	var shared map[int32]*bv.Expr
	var expr func(t int32) *bv.Expr
	expr = func(t int32) *bv.Expr {
		if shared != nil {
			if out := shared[t]; out != nil {
				return out
			}
		}
		tt := &terms[t]
		var out *bv.Expr
		switch tt.op {
		case fpAtom:
			out = save(bv.Var(int(w.atomVar[tt.val])))
		case fpConst:
			out = save(bv.Const(tt.val))
		case fpShl:
			out = save(bv.Shift("shl", expr(tt.a), tt.val))
		case fpSar:
			out = save(bv.Shift("sar", expr(tt.a), tt.val))
		case fpGamma:
			out = save(bv.Select(expr(tt.a), expr(tt.b), expr(tt.c)))
		case fpSet:
			out = save(bv.Set(fpSets[tt.val], expr(tt.a), expr(tt.b)))
		case fpMulHi:
			out = save(bv.MulHi(expr(tt.a), expr(tt.b)))
		case fpAndn:
			out = save(bv.Bin("and", expr(tt.a), save(bv.Not(expr(tt.b)))))
		default:
			out = save(bv.Bin(fpBinNames[tt.op], expr(tt.a), expr(tt.b)))
		}
		if shared != nil {
			shared[t] = out
		}
		return out
	}
	a, b := expr(x), expr(y)
	ok := bv.RingEqual(a, b)
	if !ok {
		if count > fpShareThreshold {
			// Ring comparison is done. Reuse the arena for the original
			// DAG: in the BDD a repeated successful subtree cannot use
			// more nodes, and the first build order is unchanged.
			next = 0
			shared = make(map[int32]*bv.Expr)
			a, b = expr(x), expr(y)
		}
		// Pairs that reach the BDD are mostly conjunctions of
		// conditions against a constant that rarely holds; more probe
		// rounds find most of their witnesses far more cheaply.
		if w.fpRefuted(terms, x, y, 1, fpProbeRounds) {
			fpRemember(key, false)
			return false
		}
		ok = w.setsAbstractedEqual(terms, x, y) || bv.ProveEqual(a, b, fpLimit)
	}
	fpRemember(key, ok)
	return ok
}

// setsAbstractedEqual proves terms x and y equal with every comparison
// term replaced by a fresh 0/1 variable v ∧ 1, one per term (a term is
// one value). An identity for every 0/1 value of the variables holds in
// particular for the comparisons' own values. The BDD of a choice on a
// conjunction of word comparisons repeats the comparisons' bits under
// each of the 64 result bits and outgrows its budget, while two choice
// trees on the same disjoint conditions, nested in either order (the
// paths of a branch chain the two programs number differently), are
// equal over the conditions as propositions. It declines (false) when
// neither side compares.
func (w *fpScratch) setsAbstractedEqual(terms []fpTerm, x, y int32) bool {
	vars := map[int32]*bv.Expr{}
	built := map[int32]*bv.Expr{}
	var expr func(t int32) *bv.Expr
	expr = func(t int32) *bv.Expr {
		if out := built[t]; out != nil {
			return out
		}
		tt := &terms[t]
		var out *bv.Expr
		switch tt.op {
		case fpAtom:
			out = bv.Var(int(w.atomVar[tt.val]))
		case fpConst:
			out = bv.Const(tt.val)
		case fpSet:
			out = vars[t]
			if out == nil {
				out = bv.Bin("and", bv.Var(w.atoms+len(vars)), bv.Const(1))
				vars[t] = out
			}
		case fpShl:
			out = bv.Shift("shl", expr(tt.a), tt.val)
		case fpSar:
			out = bv.Shift("sar", expr(tt.a), tt.val)
		case fpGamma:
			out = bv.Select(expr(tt.a), expr(tt.b), expr(tt.c))
		case fpMulHi:
			out = bv.MulHi(expr(tt.a), expr(tt.b))
		case fpAndn:
			out = bv.Bin("and", expr(tt.a), bv.Not(expr(tt.b)))
		default:
			out = bv.Bin(fpBinNames[tt.op], expr(tt.a), expr(tt.b))
		}
		built[t] = out
		return out
	}
	a, b := expr(x), expr(y)
	return len(vars) > 0 && bv.ProveEqual(a, b, fpLimit)
}

// fpBitwiseEqual decides x = y exhaustively when both are bitwise: each
// bit depends only on that bit of the atoms and constants. It numbers the
// atoms (atomVariable, prefix order) and declines with more than fpAtoms.
func (w *fpScratch) fpBitwiseEqual(terms []fpTerm, x, y int32) (proved, decided bool) {
	groups := [64]uint64{^uint64(0)}
	nGroups := 1
	w.beginTerms(len(terms))
	var collect func(t int32)
	collect = func(t int32) {
		if t < 0 || !w.visit(t) {
			return
		}
		switch tt := &terms[t]; tt.op {
		case fpAtom:
			w.atomVariable(tt.val)
		case fpConst:
			if tt.val != 0 && tt.val != ^uint64(0) {
				// Bit positions remain interchangeable only if all
				// constants have the same value on those positions.
				for i, g := range groups[:nGroups] {
					lo, hi := g&^tt.val, g&tt.val
					if lo != 0 && hi != 0 {
						groups[i], groups[nGroups] = lo, hi
						nGroups++
					}
				}
			}
		default:
			collect(tt.a)
			collect(tt.b)
			collect(tt.c)
		}
	}
	collect(x)
	collect(y)
	atoms := w.atoms
	if atoms > fpAtoms {
		return false, false
	}
	var values [fpAtoms]uint64
	var bit uint64
	if len(w.evalMark) < len(terms) {
		w.evalMark, w.evalVal = make([]uint32, len(terms)), make([]uint64, len(terms))
		w.evalStamp = 0
	}
	// One evaluation per assignment, each term once (the terms are a DAG).
	var eval func(int32) uint64
	eval = func(t int32) uint64 {
		if w.evalMark[t] == w.evalStamp {
			return w.evalVal[t]
		}
		var v uint64
		switch tt := &terms[t]; tt.op {
		case fpAtom:
			v = values[w.atomVar[tt.val]]
		case fpConst:
			switch {
			case bit == 0:
				v = tt.val
			case tt.val&bit != 0:
				v = ^uint64(0)
			}
		default:
			v = fpEval(tt, eval(tt.a), eval(tt.b), 0)
		}
		w.evalMark[t], w.evalVal[t] = w.evalStamp, v
		return v
	}
	differ := func() bool {
		nextStamp(&w.evalStamp, w.evalMark)
		return eval(x) != eval(y)
	}
	// If there are more groups than assignments per packed word,
	// testing all original bit positions together is cheaper.
	if nGroups > 1<<min(len(fpAtomPatterns), atoms) {
		for mask := range uint64(1) << atoms {
			for i := range atoms {
				values[i] = -(mask >> i & 1)
			}
			if differ() {
				return false, true
			}
		}
		return true, true
	}
	low := copy(values[:atoms], fpAtomPatterns[:])
	for _, g := range groups[:nGroups] {
		bit = g & -g // pick one bit position with this constant pattern
		for mask := range uint64(1) << (atoms - low) {
			for i := low; i < atoms; i++ {
				values[i] = -(mask >> (i - low) & 1)
			}
			if differ() {
				return false, true
			}
		}
	}
	return true, true
}

// fpRef marks a repeated term in a key: its first-visit number follows.
const fpRef = 0xFF

// appendTerm encodes one term DAG in prefix order (in the walk beginTerms
// started); a term met again is a reference to its first visit, so the
// key is linear in the DAG while determining the expanded tree exactly.
// Operation arities delimit both terms without separators. w.count
// accumulates the number of bv.Expr nodes, expanded tree occurrences
// included.
func (w *fpScratch) appendTerm(dst []byte, terms []fpTerm, id int32) []byte {
	if !w.visit(id) {
		// Saturate: past fpMaxTree the size only has to stay too large.
		// The count never decreases (first visits count past the cap):
		// a lowered count would make the size of a term still being
		// walked negative, and a later reference to it undercount.
		w.count = max(w.count, min(w.count+int(w.size[id]), 2*fpMaxTree))
		return binary.AppendUvarint(append(dst, fpRef), uint64(w.first[id]))
	}
	w.first[id] = w.firstVisits
	w.firstVisits++
	start := w.count
	dst = w.appendNode(dst, terms, id)
	w.size[id] = int32(w.count - start)
	return dst
}

func (w *fpScratch) appendNode(dst []byte, terms []fpTerm, id int32) []byte {
	w.count++
	t := &terms[id]
	dst = append(dst, t.op)
	switch t.op {
	case fpAtom:
		return binary.AppendUvarint(dst, uint64(w.atomVariable(t.val)))
	case fpConst:
		return binary.AppendUvarint(dst, t.val)
	case fpShl, fpSar:
		return w.appendTerm(binary.AppendUvarint(dst, t.val), terms, t.a)
	case fpSet:
		dst = append(dst, byte(t.val))
	case fpAndn:
		w.count++ // the bit-vector expression has a separate Not
	}
	dst = w.appendTerm(dst, terms, t.a)
	dst = w.appendTerm(dst, terms, t.b)
	if t.op == fpGamma {
		dst = w.appendTerm(dst, terms, t.c)
	}
	return dst
}
