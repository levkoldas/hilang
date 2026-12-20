// Package bv provides reduced ordered BDDs for proving equivalence of
// quantifier-free 64-bit bit-vector expressions. It is used by the backend
// superoptimizer and exposed to compiler proof tooling.
package bv

import (
	"encoding/binary"
	"errors"
	"math/big"
	"math/bits"
	"sync"
)

type op uint8

const (
	opConst op = iota
	opVar
	opAdd
	opSub
	opMul
	opAnd
	opOr
	opXor
	opShl
	opSar
	opNot
	opSetEq
	opSetNe
	opSetLt
	opSetLe
	opSetGt
	opSetGe
	opSelectNZ
	opMulHi
	// opRef refers back to the n-th distinct node of an encoding, in
	// first-visit prefix order; it never appears in an Expr.
	opRef
	// opCtz follows opRef so that the encodings of the earlier ops stay
	// what they were.
	opCtz
	opCount
)

// Expr is a 64-bit symbolic expression over numbered inputs.
type Expr struct {
	op      op
	imm     uint64
	varID   int
	a, b, c *Expr
}

func Const(v uint64) *Expr { return &Expr{op: opConst, imm: v} }
func Var(id int) *Expr     { return &Expr{op: opVar, varID: id} }
func Bin(op string, a, b *Expr) *Expr {
	switch op {
	case "add":
		return &Expr{op: opAdd, a: a, b: b}
	case "sub":
		return &Expr{op: opSub, a: a, b: b}
	case "mul":
		return &Expr{op: opMul, a: a, b: b}
	case "and":
		return &Expr{op: opAnd, a: a, b: b}
	case "or":
		return &Expr{op: opOr, a: a, b: b}
	case "xor":
		return &Expr{op: opXor, a: a, b: b}
	}
	return nil
}

// Not is the bitwise complement of a.
func Not(a *Expr) *Expr { return &Expr{op: opNot, a: a} }

// Set is the signed comparison op (eq, ne, lt, le, gt, ge) of a and b: 1
// when it holds, 0 otherwise.
func Set(name string, a, b *Expr) *Expr {
	o, ok := setOps[name]
	if !ok {
		return nil
	}
	return &Expr{op: o, a: a, b: b}
}

var setOps = map[string]op{"eq": opSetEq, "ne": opSetNe, "lt": opSetLt, "le": opSetLe, "gt": opSetGt, "ge": opSetGe}

// Select is t when c is nonzero and f otherwise.
func Select(c, t, f *Expr) *Expr { return &Expr{op: opSelectNZ, a: c, b: t, c: f} }

// Ctz is the number of trailing zero bits of a (64 for zero).
func Ctz(a *Expr) *Expr { return &Expr{op: opCtz, a: a} }

// MulHi is the high word of the signed 128-bit product of a and b.
func MulHi(a, b *Expr) *Expr { return &Expr{op: opMulHi, a: a, b: b} }

// UMulHi is the high word of the unsigned 128-bit product of a and b,
// expressed through the signed one (Hacker's Delight 8-3): the signed high
// word plus b when a is negative and plus a when b is negative.
func UMulHi(a, b *Expr) *Expr {
	neg := func(x *Expr) *Expr { return Set("lt", x, Const(0)) }
	return Bin("add", MulHi(a, b), Bin("add", Select(neg(a), b, Const(0)), Select(neg(b), a, Const(0))))
}

func Shift(op string, a *Expr, n uint64) *Expr {
	if op == "shl" {
		return &Expr{op: opShl, a: a, imm: n}
	}
	if op == "sar" {
		return &Expr{op: opSar, a: a, imm: n}
	}
	return nil
}

type node struct {
	variable int
	lo, hi   int
	parent   int    // root of the trie of nodes whose larger child is this node
	next     [2]int // links within this node's own parent's trie
	neg      int    // complement, or zero when not yet computed
}

type leafWord struct {
	value uint64
	word  int // one-based arena index; zero if empty
	kind  op
}

type bdd struct {
	nodes    []node
	literals [128][2]int // variable node IDs for (false,true) and (true,false)
	applyMem [opXor - opAnd + 1]gateMemo
	limit    int
	stride   int
	// Keep the DAG memo's words inline in the arena rather than boxing a
	// full [64]int separately for every expression in the map.
	memo   map[*Expr]int
	words  [][64]int
	leaves [32]leafWord // share words for equal literals or input IDs

	varSeen map[*Expr]struct{} // reusable scratch for large variable scans
}

// The computed table retains exact operand pairs, including budget
// failures. Groups of eight one-byte fingerprints let a probe rule out
// most slots without loading their keys, as in a Swiss table.
type gateEntry struct {
	key    uint64
	result int
}

type gateMemo struct {
	tags  []uint64
	slots []gateEntry
	used  int
	// A direct-mapped front cache avoids probing the full table for
	// recently used pairs. Eviction does not remove their exact entries.
	hot [256]gateEntry
}

const (
	gateGroupSize = 8
	gateBytes     = 0x0101010101010101
	gateHigh      = 0x8080808080808080
)

func gateHash(key uint64) uint64 {
	// Fold both halves of a single wide multiply into the probe and tag bits.
	// Table hits still compare the full operand pair.
	hi, lo := bits.Mul64(key^0x9e3779b97f4a7c15, 0xd6e8feb86659fd93)
	return hi ^ lo
}

// find returns an exact hit or the bitwise complement of the first group
// with room. Recursion may fill slots in that group before insertion.
func (m *gateMemo) find(key, hash uint64) int {
	tag := gateBytes * (hash&127 | 128)
	mask := len(m.tags) - 1
	// Triangular probing visits every group in a power-of-two table.
	for group, step := int(hash>>7)&mask, 1; ; step++ {
		word := m.tags[group]
		x := word ^ tag
		// A borrow may add candidates but cannot hide true matches.
		for matches := (x - gateBytes) &^ x & gateHigh; matches != 0; matches &= matches - 1 {
			slot := group*gateGroupSize + bits.TrailingZeros64(matches)/8
			e := &m.slots[slot]
			if e.key == key {
				return slot
			}
		}
		if word&gateHigh != gateHigh {
			return ^group
		}
		group = (group + step) & mask
	}
}

// vacant is for keys known to be absent. Only the occupancy bits matter.
func (m *gateMemo) vacant(hash uint64) int {
	mask := len(m.tags) - 1
	for group, step := int(hash>>7)&mask, 1; ; step++ {
		if empty := gateHigh &^ m.tags[group]; empty != 0 {
			return group*gateGroupSize + bits.TrailingZeros64(empty)/8
		}
		group = (group + step) & mask
	}
}

func (m *gateMemo) store(e gateEntry, hash uint64, slot int) {
	m.tags[slot/gateGroupSize] |= (hash&127 | 128) << (slot % gateGroupSize * 8)
	m.slots[slot] = e
}

func (m *gateMemo) grow() {
	tags, slots := m.tags, m.slots
	m.tags = make([]uint64, max(8, len(tags)*2))
	m.slots = make([]gateEntry, len(m.tags)*gateGroupSize)
	for group, word := range tags {
		for occupied := word & gateHigh; occupied != 0; occupied &= occupied - 1 {
			e := slots[group*gateGroupSize+bits.TrailingZeros64(occupied)/8]
			h := gateHash(e.key)
			m.store(e, h, m.vacant(h))
		}
	}
}

func (m *gateMemo) insert(key, hash uint64, result, group, size int) {
	// Recursion can fill this group or resize the table, but cannot
	// insert this key: each recursive step moves past a variable.
	if len(m.tags) == size && m.used < size*(gateGroupSize-1) {
		if empty := gateHigh &^ m.tags[group]; empty != 0 {
			m.store(gateEntry{key, result}, hash, group*gateGroupSize+bits.TrailingZeros64(empty)/8)
			m.used++
			return
		}
	}
	m.insertSlow(key, hash, result)
}

//go:noinline
func (m *gateMemo) insertSlow(key, hash uint64, result int) {
	if m.used >= len(m.tags)*(gateGroupSize-1) {
		m.grow()
	}
	m.store(gateEntry{key, result}, hash, m.vacant(hash))
	m.used++
}

func (d *bdd) reset(stride, limit int) {
	if len(d.nodes) > 2 {
		clear(d.literals[:])
	}
	d.nodes = append(d.nodes[:0], node{variable: -1}, node{variable: -1})
	clear(d.leaves[:])
	d.limit = max(limit, 2)
	d.stride = max(stride, 1)
}

// Proofs borrow scratch, not results. Node IDs, gate entries and
// expression pointers from one proof must never be visible in the next.
var proofScratch = sync.Pool{New: func() any { return new(bdd) }}

func releaseProofScratch(d *bdd) {
	// A compiler proof can use 250,000 nodes. Reuse that arena, but
	// don't retain larger ones or raise the computed table's memory cap.
	if cap(d.nodes) > 1<<18 {
		return
	}
	for i := range d.applyMem {
		m := &d.applyMem[i]
		if len(m.slots) > 1<<18 {
			*m = gateMemo{}
		} else if m.used != 0 {
			// Old entries are unreachable until their tags are installed.
			clear(m.tags)
			clear(m.hot[:])
			m.used = 0
		}
	}
	if len(d.memo) > 256 {
		d.memo = nil
		d.words = nil
	} else {
		clear(d.memo)
		d.words = d.words[:0]
	}
	proofScratch.Put(d)
}

func (d *bdd) mk(variable, lo, hi int) int {
	if lo == hi {
		return lo
	}
	if lo|hi < 0 {
		return -1
	}
	child := max(lo, hi)
	var link *int
	if child == 1 && uint(variable) < uint(len(d.literals)) {
		// The children are distinct terminals. Index common variable
		// levels directly instead of putting them all in the same trie.
		link = &d.literals[variable][lo&1]
		if id := *link; id != 0 {
			return id
		}
	} else {
		// Index the unique table by the larger child. The short tries
		// keep lookup local without copying each (variable, lo, hi) key.
		link = &d.nodes[child].parent
		if id := *link; id != 0 {
			n := &d.nodes[id]
			if n.variable == variable && n.lo == lo && n.hi == hi {
				return id
			}
			// Mix both child positions so opposite edges follow
			// different probe paths.
			h := uint64(variable)*0x9e3779b97f4a7c15 ^
				uint64(lo)*0xbf58476d1ce4e5b9 ^ uint64(hi)*0x94d049bb133111eb
			for link = &n.next[h>>63]; *link != 0; link = &n.next[h>>63] {
				id := *link
				n = &d.nodes[id]
				if n.variable == variable && n.lo == lo && n.hi == hi {
					return id
				}
				h = bits.RotateLeft64(h, 1)
			}
		}
	}
	id := len(d.nodes)
	if id >= d.limit {
		return -1
	}
	*link = id // growth copies the updated link to the new arena
	if id == cap(d.nodes) {
		d.growNodes(id)
	}
	// Capacity is guaranteed here. Resize directly instead of generating
	// a second growth path in this hot insertion loop.
	d.nodes = d.nodes[:id+1]
	d.nodes[id] = node{variable: variable, lo: lo, hi: hi}
	return id
}

//go:noinline
func (d *bdd) growNodes(size int) {
	// Double geometrically up to the proof budget to avoid repeatedly
	// copying the same large prefix.
	nodes := make([]node, size, size+min(size, d.limit-size))
	copy(nodes, d.nodes)
	d.nodes = nodes
}

func (d *bdd) apply(op op, a, b int) int {
	// Binary gates are commutative. Sort once for the memo and use
	// the smaller operand for terminal and budget failure checks.
	if a > b {
		a, b = b, a
	}
	if a < 0 {
		return -1
	}
	if a == b {
		if op == opXor {
			return 0
		}
		return a
	}
	if a < 2 {
		if a == 0 {
			if op == opAnd {
				return 0
			}
			return b
		}
		switch op {
		case opAnd:
			return b
		case opOr:
			return 1
		default: // XOR with true
			return d.complement(b)
		}
	}
	var mem *gateMemo
	var key, hash uint64
	size, group, hot := 0, 0, 0
	// The operands are sorted. Pack them without losing identity; skip
	// memoization rather than restricting the node limit of wider proofs.
	if uint64(b) <= 1<<32-1 {
		mem = &d.applyMem[op-opAnd]
		key = uint64(a)<<32 | uint64(b)
		hash = gateHash(key)
		hot = int(hash) & (len(mem.hot) - 1)
		// Neither operand is a terminal, so the key cannot be zero.
		if entry := &mem.hot[hot]; entry.key == key {
			return entry.result
		}
		size = len(mem.tags)
		if size != 0 {
			slot := mem.find(key, hash)
			if slot >= 0 {
				mem.hot[hot] = mem.slots[slot]
				return mem.hot[hot].result
			}
			group = ^slot
		}
	}
	na, nb := &d.nodes[a], &d.nodes[b]
	variable := na.variable
	alo, ahi, blo, bhi := a, a, b, b
	if na.variable < nb.variable {
		alo, ahi = na.lo, na.hi
	} else if na.variable > nb.variable {
		variable = nb.variable
		blo, bhi = nb.lo, nb.hi
	} else {
		alo, ahi, blo, bhi = na.lo, na.hi, nb.lo, nb.hi
	}
	id := -1
	if lo := d.apply(op, alo, blo); lo >= 0 {
		id = d.mk(variable, lo, d.apply(op, ahi, bhi))
	}
	if mem != nil {
		mem.insert(key, hash, id, group, size)
		mem.hot[hot] = gateEntry{key, id}
	}
	return id
}

func (d *bdd) complement(a int) int {
	if a < 0 {
		return -1
	}
	if a < 2 {
		return a ^ 1
	}
	n := &d.nodes[a]
	if n.neg != 0 {
		return n.neg
	}
	variable, low, high := n.variable, n.lo, n.hi
	id := -1
	if lo := d.complement(low); lo >= 0 {
		id = d.mk(variable, lo, d.complement(high))
	}
	d.nodes[a].neg = id
	if id >= 2 {
		d.nodes[id].neg = a
	}
	return id
}

const maxVariableID = int(^uint(0) >> 1)

type variableScan struct {
	maxID, stop, remaining int
}

// tree avoids hashing small expressions. Bound the number of visits so
// cross-branch DAG sharing cannot turn the scan into an exponential walk.
func (s *variableScan) tree(e *Expr) bool {
	if e == nil || s.maxID >= s.stop {
		return true
	}
	if s.remaining == 0 {
		return false
	}
	s.remaining--
	if e.op == opVar {
		s.maxID = max(s.maxID, e.varID)
	}
	if e.a != nil && !s.tree(e.a) {
		return false
	}
	if e.b != nil && e.b != e.a && !s.tree(e.b) {
		return false
	}
	return e.c == nil || e.c == e.a || e.c == e.b || s.tree(e.c)
}

func (s *variableScan) dag(e *Expr, seen map[*Expr]struct{}) {
	if e == nil || s.maxID >= s.stop {
		return
	}
	if e.op == opVar {
		s.maxID = max(s.maxID, e.varID)
	}
	if e.a == nil && e.b == nil && e.c == nil {
		return
	}
	if _, ok := seen[e]; ok {
		return
	}
	seen[e] = struct{}{}
	s.dag(e.a, seen)
	s.dag(e.b, seen)
	s.dag(e.c, seen)
}

// maxVariable walks both roots and may stop once it reaches stop.
func (d *bdd) maxVariable(a, b *Expr, stop int) int {
	s := variableScan{maxID: -1, stop: stop, remaining: 2048}
	if s.tree(a) && (a == b || s.tree(b)) {
		return s.maxID
	}
	if d.varSeen == nil {
		d.varSeen = make(map[*Expr]struct{})
	}
	s.dag(a, d.varSeen)
	s.dag(b, d.varSeen)
	if len(d.varSeen) > 4096 {
		d.varSeen = nil
	} else {
		clear(d.varSeen)
	}
	return s.maxID
}

// addBit elides terminal gates without changing the order of gates that
// can allocate nodes. In particular, keep the same budget failure points.
func (d *bdd) addBit(a, b, carry int) (int, int) {
	if a == 0 {
		return d.apply(opXor, b, carry), d.apply(opAnd, b, carry)
	}
	if b == 0 {
		return d.apply(opXor, a, carry), d.apply(opAnd, a, carry)
	}
	if a == b && a >= 0 {
		return carry, a
	}
	x := d.apply(opXor, a, b)
	if carry == 0 && x >= 0 {
		return x, d.apply(opAnd, a, b)
	}
	return d.apply(opXor, x, carry), d.apply(opOr, d.apply(opAnd, a, b), d.apply(opAnd, x, carry))
}

// addBits sets out to a + b + carry (0 or 1). It permits out to alias an
// input; each bit is read before writing it.
func (d *bdd) addBits(out, a, b *[64]int, carry int) bool {
	for i := range out {
		out[i], carry = d.addBit(a[i], b[i], carry)
		if out[i] < 0 || carry < 0 {
			return false
		}
	}
	return true
}

// build returns a read-only word. A pointer to a completed word stays
// valid if a sibling build grows the arena.
func (d *bdd) build(e *Expr) (*[64]int, bool) {
	if i, ok := d.memo[e]; ok {
		return &d.words[i], true
	}
	var leaf *leafWord
	var value uint64
	if e != nil && (e.op == opVar || e.op == opConst) {
		value = e.imm
		if e.op == opVar {
			value = uint64(e.varID)
		}
		h := gateHash(value + uint64(e.op)*0x9e3779b97f4a7c15)
		leaf = &d.leaves[h&uint64(len(d.leaves)-1)]
		if leaf.word != 0 && leaf.kind == e.op && leaf.value == value {
			i := leaf.word - 1
			d.memo[e] = i
			return &d.words[i], true
		}
	}
	var out [64]int
	if !d.buildNode(e, &out) {
		return nil, false
	}
	if d.memo == nil {
		d.memo = make(map[*Expr]int)
	}
	i := len(d.words)
	d.memo[e] = i
	d.words = append(d.words, out)
	if leaf != nil {
		*leaf = leafWord{value: value, word: i + 1, kind: e.op}
	}
	return &d.words[i], true
}

func (d *bdd) buildNode(e *Expr, out *[64]int) bool {
	if e == nil {
		return false
	}
	switch e.op {
	case opConst:
		for i := range out {
			out[i] = int(e.imm >> uint(i) & 1)
		}
	case opVar:
		if e.varID < 0 {
			return false
		}
		for i := range out {
			id := d.mk(i*d.stride+e.varID, 0, 1)
			if id < 0 {
				return false
			}
			out[i] = id
		}
	case opAnd, opOr, opXor:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		b, ok := d.build(e.b)
		if !ok {
			return false
		}
		if a == b {
			if e.op != opXor {
				*out = *a
			}
			return true
		}
		for i := range out {
			out[i] = d.apply(e.op, a[i], b[i])
			if out[i] < 0 {
				return false
			}
		}
	case opAdd:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		b, ok := d.build(e.b)
		if !ok {
			return false
		}
		return d.addBits(out, a, b, 0)
	case opSub:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		b, ok := d.build(e.b)
		if !ok {
			return false
		}
		// a + ^b + 1
		var nb [64]int
		for i := range b {
			if nb[i] = d.complement(b[i]); nb[i] < 0 {
				return false
			}
		}
		return d.addBits(out, a, &nb, 1)
	case opMul:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		if e.b == nil || e.b.op != opConst {
			return false
		}
		mask := e.b.imm
		if mask == 0 {
			return true
		}
		// The first partial product needs no gates. Later additions
		// begin at the first nonzero bit of the shifted input, with
		// zero carry. Preserve the order of all nontrivial gates.
		bit := bits.TrailingZeros64(mask)
		copy(out[bit:], a[:64-bit])
		for mask &= mask - 1; mask != 0; mask &= mask - 1 {
			bit := bits.TrailingZeros64(mask)
			carry := 0
			for i := bit; i < len(out); i++ {
				out[i], carry = d.addBit(out[i], a[i-bit], carry)
				if out[i] < 0 || carry < 0 {
					return false
				}
			}
		}
	case opNot:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		for i := range out {
			if out[i] = d.complement(a[i]); out[i] < 0 {
				return false
			}
		}
	case opSetEq, opSetNe, opSetLt, opSetLe, opSetGt, opSetGe:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		b, ok := d.build(e.b)
		if !ok {
			return false
		}
		var bit int
		switch e.op {
		case opSetEq, opSetNe:
			bit = d.equalBits(a, b)
			if e.op == opSetNe {
				bit = d.complement(bit)
			}
		case opSetLt, opSetGe:
			bit = d.lessBits(a, b)
			if e.op == opSetGe {
				bit = d.complement(bit)
			}
		case opSetGt, opSetLe:
			bit = d.lessBits(b, a)
			if e.op == opSetLe {
				bit = d.complement(bit)
			}
		}
		if bit < 0 {
			return false
		}
		out[0] = bit
	case opSelectNZ:
		c, ok := d.build(e.a)
		if !ok {
			return false
		}
		t, ok := d.build(e.b)
		if !ok {
			return false
		}
		f, ok := d.build(e.c)
		if !ok {
			return false
		}
		nz := 0
		for i := range c {
			nz = d.apply(opOr, nz, c[i])
		}
		z := d.complement(nz)
		for i := range out {
			out[i] = d.apply(opOr, d.apply(opAnd, nz, t[i]), d.apply(opAnd, z, f[i]))
			if out[i] < 0 {
				return false
			}
		}
	case opMulHi:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		b, ok := d.build(e.b)
		if !ok {
			return false
		}
		return d.mulHiBits(out, a, b)
	case opCtz:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		// From 64 (no bit set), each bit i from the top down selects i
		// when set: the lowest set bit is the last to select. The
		// result needs seven bits.
		r := [7]int{6: 1}
		for i := 63; i >= 0; i-- {
			clear := d.complement(a[i])
			if clear < 0 {
				return false
			}
			for b := range r {
				if i>>b&1 == 1 {
					r[b] = d.apply(opOr, a[i], r[b])
				} else {
					r[b] = d.apply(opAnd, clear, r[b])
				}
				if r[b] < 0 {
					return false
				}
			}
		}
		copy(out[:], r[:])
	case opShl, opSar:
		a, ok := d.build(e.a)
		if !ok {
			return false
		}
		n := int(e.imm & 63)
		for i := 0; i < 64; i++ {
			if e.op == opShl {
				if i >= n {
					out[i] = a[i-n]
				}
			} else {
				out[i] = a[min(i+n, 63)]
			}
		}
	default:
		return false
	}
	return true
}

// equalBits is the BDD of a == b.
func (d *bdd) equalBits(a, b *[64]int) int {
	if a == b {
		return 1
	}
	r := 1
	for i := range a {
		r = d.apply(opAnd, r, d.complement(d.apply(opXor, a[i], b[i])))
	}
	return r
}

// lessBits is the BDD of the signed a < b: the sign of a - b corrected
// for overflow, N xor V.
func (d *bdd) lessBits(a, b *[64]int) int {
	var nb [64]int
	for i := range b {
		nb[i] = d.complement(b[i])
	}
	// a + ^b + 1
	var diff int
	carry := 1
	for i := range a {
		diff, carry = d.addBit(a[i], nb[i], carry)
		if diff < 0 || carry < 0 {
			return -1
		}
	}
	v := d.apply(opAnd, d.apply(opXor, a[63], b[63]), d.apply(opXor, a[63], diff))
	return d.apply(opXor, diff, v)
}

// mulHiBits is the high word of the signed product: the sum of the
// partial products of both operands sign-extended to 128 bits, modulo
// 2^128.
func (d *bdd) mulHiBits(out, a, b *[64]int) bool {
	var acc [128]int
	for j := range 128 {
		bj := b[min(j, 63)]
		if bj == 0 {
			continue
		}
		carry := 0
		for i := j; i < 128; i++ {
			p := d.apply(opAnd, a[min(i-j, 63)], bj)
			var sum int
			sum, carry = d.addBit(acc[i], p, carry)
			if sum < 0 || carry < 0 {
				return false
			}
			acc[i] = sum
		}
	}
	copy(out[:], acc[64:])
	return true
}

// Eval evaluates an expression under concrete inputs.
func Eval(e *Expr, inputs []uint64) uint64 {
	if e == nil {
		return 0
	}
	switch e.op {
	case opConst:
		return e.imm
	case opVar:
		if e.varID < len(inputs) {
			return inputs[e.varID]
		}
		return 0
	case opAdd:
		return Eval(e.a, inputs) + Eval(e.b, inputs)
	case opSub:
		return Eval(e.a, inputs) - Eval(e.b, inputs)
	case opMul:
		return Eval(e.a, inputs) * Eval(e.b, inputs)
	case opAnd:
		return Eval(e.a, inputs) & Eval(e.b, inputs)
	case opOr:
		return Eval(e.a, inputs) | Eval(e.b, inputs)
	case opXor:
		return Eval(e.a, inputs) ^ Eval(e.b, inputs)
	case opShl:
		return Eval(e.a, inputs) << (e.imm & 63)
	case opSar:
		return uint64(int64(Eval(e.a, inputs)) >> (e.imm & 63))
	case opNot:
		return ^Eval(e.a, inputs)
	case opSetEq, opSetNe, opSetLt, opSetLe, opSetGt, opSetGe:
		x, y := Eval(e.a, inputs), Eval(e.b, inputs)
		var r bool
		switch e.op {
		case opSetEq:
			r = x == y
		case opSetNe:
			r = x != y
		case opSetLt:
			r = int64(x) < int64(y)
		case opSetLe:
			r = int64(x) <= int64(y)
		case opSetGt:
			r = int64(x) > int64(y)
		case opSetGe:
			r = int64(x) >= int64(y)
		}
		if r {
			return 1
		}
		return 0
	case opSelectNZ:
		if Eval(e.a, inputs) != 0 {
			return Eval(e.b, inputs)
		}
		return Eval(e.c, inputs)
	case opCtz:
		return uint64(bits.TrailingZeros64(Eval(e.a, inputs)))
	case opMulHi:
		x, y := Eval(e.a, inputs), Eval(e.b, inputs)
		hi, _ := bits.Mul64(x, y)
		if int64(x) < 0 {
			hi -= y
		}
		if int64(y) < 0 {
			hi -= x
		}
		return hi
	}
	return 0
}

// Canonical renumbers the variables of a and b densely, in order of first
// appearance in a then b, so equal claims over different variable names
// encode identically. It returns the renamed expressions and the number of
// variables.
func Canonical(a, b *Expr) (*Expr, *Expr, int) {
	names := map[int]int{}
	done := map[*Expr]*Expr{}
	var walk func(e *Expr) *Expr
	walk = func(e *Expr) *Expr {
		if e == nil {
			return nil
		}
		if r, ok := done[e]; ok {
			return r
		}
		var r *Expr
		if e.op == opVar {
			id, ok := names[e.varID]
			if !ok {
				id = len(names)
				names[e.varID] = id
			}
			r = Var(id)
		} else {
			r = &Expr{op: e.op, imm: e.imm, a: walk(e.a), b: walk(e.b), c: walk(e.c)}
		}
		done[e] = r
		return r
	}
	ca := walk(a)
	cb := walk(b)
	return ca, cb, len(names)
}

// Encode serializes e in prefix order: the op byte, then a varint for a
// constant, variable or shift amount, then the operands. Each distinct node
// is numbered in first-visit order; a repeated visit emits opRef and the
// number, so DAGs encode in linear size.
func (e *Expr) Encode() []byte {
	index := map[*Expr]uint64{}
	var put func(b []byte, e *Expr) []byte
	put = func(b []byte, e *Expr) []byte {
		if i, ok := index[e]; ok {
			b = append(b, byte(opRef))
			return binary.AppendUvarint(b, i)
		}
		index[e] = uint64(len(index))
		b = append(b, byte(e.op))
		switch e.op {
		case opConst, opShl, opSar:
			b = binary.AppendUvarint(b, e.imm)
		case opVar:
			b = binary.AppendUvarint(b, uint64(e.varID))
		}
		for _, k := range [...]*Expr{e.a, e.b, e.c} {
			if k != nil {
				b = put(b, k)
			}
		}
		return b
	}
	return put(nil, e)
}

// arity is the number of operands of an op.
func arity(o op) int {
	switch o {
	case opConst, opVar, opRef:
		return 0
	case opShl, opSar, opNot, opCtz:
		return 1
	case opSelectNZ:
		return 3
	}
	return 2
}

// Decode inverts Encode.
func Decode(b []byte) (*Expr, error) {
	var table []*Expr
	e, rest, err := decode(b, 0, &table)
	if err != nil {
		return nil, err
	}
	if len(rest) != 0 {
		return nil, errors.New("bv: trailing bytes")
	}
	return e, nil
}

func decode(b []byte, depth int, table *[]*Expr) (*Expr, []byte, error) {
	if len(b) == 0 {
		return nil, nil, errors.New("bv: truncated expression")
	}
	if depth > 1<<12 {
		return nil, nil, errors.New("bv: expression too deep")
	}
	o := op(b[0])
	if o >= opCount {
		return nil, nil, errors.New("bv: unknown op")
	}
	b = b[1:]
	if o == opRef {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			return nil, nil, errors.New("bv: truncated varint")
		}
		if v >= uint64(len(*table)) || !complete((*table)[v]) {
			return nil, nil, errors.New("bv: bad reference")
		}
		return (*table)[v], b[n:], nil
	}
	e := &Expr{op: o}
	*table = append(*table, e)
	switch e.op {
	case opConst, opShl, opSar, opVar:
		v, n := binary.Uvarint(b)
		if n <= 0 {
			return nil, nil, errors.New("bv: truncated varint")
		}
		b = b[n:]
		if e.op == opVar {
			if v > 1<<20 {
				return nil, nil, errors.New("bv: variable out of range")
			}
			e.varID = int(v)
		} else {
			e.imm = v
		}
	}
	kids := [...]**Expr{&e.a, &e.b, &e.c}
	for k := range arity(e.op) {
		var err error
		if *kids[k], b, err = decode(b, depth+1, table); err != nil {
			return nil, nil, err
		}
	}
	return e, b, nil
}

// complete reports whether every operand of a decoded node is present: a
// reference to a node still being decoded (an ancestor) would build a cycle.
func complete(e *Expr) bool {
	kids := [...]*Expr{e.a, e.b, e.c}
	for k := range arity(e.op) {
		if kids[k] == nil {
			return false
		}
	}
	return true
}

// MagicValid checks the Granlund–Montgomery hypothesis for signed
// division by the constant d with magic multiplier m and shift s (Hacker's
// Delight, 2nd ed., §10-1, Theorem DC2 with W = 64, p = 64 + s): taking m'
// as the unsigned multiplier for |d| (m for d > 0 and -m for d < 0, read
// modulo 2^64), it must satisfy 2^p < m'·|d| ≤ 2^p + 2^(s+1).
//
// A zero multiplier stands for the shift form of division by a power of
// two, valid when |d| = 2^s.
func MagicValid(d int64, m int64, s uint64) bool {
	if m == 0 {
		return s <= 62 && d != -1 && (d == int64(1)<<s || d == -(int64(1)<<s))
	}
	if d == 0 || d == -1 || d == 1 || s > 63 {
		return false
	}
	ad := new(big.Int).Abs(big.NewInt(d))
	mm := big.NewInt(m)
	if d < 0 {
		mm.Neg(mm)
	}
	two64 := new(big.Int).Lsh(big.NewInt(1), 64)
	mm.Mod(mm, two64)
	lhs := new(big.Int).Mul(mm, ad)
	lo := new(big.Int).Lsh(big.NewInt(1), uint(64+s))
	hi := new(big.Int).Add(lo, new(big.Int).Lsh(big.NewInt(1), uint(s+1)))
	return lhs.Cmp(lo) > 0 && lhs.Cmp(hi) <= 0
}

// Prover holds a canonical BDD for one expression.
// It must not be copied or used concurrently.
type Prover struct {
	d      *bdd
	target [64]int
}

// NewProver builds a prover for expr. The limit caps BDD nodes.
// Call Release when the prover is no longer needed.
func NewProver(expr *Expr, limit int) (*Prover, bool) {
	d := proofScratch.Get().(*bdd)
	d.reset(d.maxVariable(expr, nil, maxVariableID)+1, limit)
	target, ok := d.build(expr)
	if !ok {
		releaseProofScratch(d)
		return nil, false
	}
	return &Prover{d: d, target: *target}, true
}

// Release returns the prover's scratch storage for reuse. A released
// prover cannot prove any further equalities. Release accepts nil.
func (p *Prover) Release() {
	if p != nil && p.d != nil {
		d := p.d
		p.d = nil
		releaseProofScratch(d)
	}
}

// ClaimLimit caps the BDD of every recorded equivalence claim: producers
// prove with it and cert re-proves with it, so a recorded claim re-checks.
const ClaimLimit = 1 << 21

// Equal proves bit-vector equality for all inputs.
func (p *Prover) Equal(expr *Expr) bool {
	if p == nil || p.d == nil || expr == nil || p.d.maxVariable(expr, nil, p.d.stride) >= p.d.stride {
		return false // variables outside the interleaving would alias
	}
	candidate, ok := p.d.build(expr)
	if !ok {
		return false
	}
	return p.target == *candidate
}

// ProveEqual proves two expressions equivalent for all inputs: with the
// operations both sides share abstracted first, then with its products
// abstracted (abstract.go), then as they are.
func ProveEqual(a, b *Expr, limit int) bool {
	if a == nil || b == nil {
		return false
	}
	d := proofScratch.Get().(*bdd)
	maxID := d.maxVariable(a, b, maxVariableID)
	stride := max(maxID+1, 1)
	// Only an overflowing maximum can leave b outside the interleaving.
	if maxID == maxVariableID && d.maxVariable(b, nil, stride) >= stride {
		releaseProofScratch(d)
		return false
	}
	if maxID < 1<<30 { // the abstractions' variables are numbered after maxID
		if sa, sb, n := abstractShared(a, b, maxID+1); n > 0 {
			equal, _ := d.prove(sa, sb, maxID+n+1, limit)
			releaseProofScratch(d)
			if equal {
				return true
			}
			d = proofScratch.Get().(*bdd)
		}
		if aa, ab, n := abstractOpaque(a, b, maxID+1); n > 0 {
			equal, diff := d.prove(aa, ab, maxID+n+1, limit)
			if equal {
				releaseProofScratch(d)
				return true
			}
			if diff >= 2 {
				memo := map[*Expr]uint64{}
				for _, in := range d.witnesses(diff, maxID+n+1) {
					clear(memo)
					x := evalShared(a, in, memo)
					if x != evalShared(b, in, memo) {
						releaseProofScratch(d)
						return false
					}
				}
			}
			releaseProofScratch(d)
			d = proofScratch.Get().(*bdd)
		}
	}
	equal, _ := d.prove(a, b, stride, limit)
	releaseProofScratch(d)
	return equal
}

// prove decides a ≡ b by their BDDs over stride variables. When both
// build and differ, diff is the BDD of one differing bit (a node from
// which true is reachable), or -1 when the budget ran out computing it.
func (d *bdd) prove(a, b *Expr, stride, limit int) (equal bool, diff int) {
	d.reset(stride, limit)
	target, ok := d.build(a)
	if !ok {
		return false, -1
	}
	candidate, ok := d.build(b)
	if !ok {
		return false, -1
	}
	if *target == *candidate {
		return true, 0
	}
	for i := range target {
		if target[i] != candidate[i] {
			return false, d.apply(opXor, target[i], candidate[i])
		}
	}
	return false, -1
}
