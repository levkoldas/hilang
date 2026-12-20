package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
)

// The e-graph blob is the persistent form of an elaborator between build,
// saturation and extraction (spine.go). Layout, every integer a varint:
//
//	"HILEG2" fn-text mulHi laws nodes parent proof-forest claims justs
//	pending classOf termClass origNode termNode defBlock origName pure
//
// laws are a count and per law its name and both patterns in prefix order;
// nodes a count and per node kind, op, three kids and imm; parent, pending
// counted lists; classOf, termClass and defBlock counted (key, value) pairs
// in key order; origName counted (class, register list) pairs in class
// order; pure the sorted names of the mergeable callees (mergeableBlob). Saturation rebuilds
// every index. Extraction keeps the member lists, constants and proof
// forest but does not need the indexes for adding or merging operations.
const egBlobMagic = "HILEG2"

type blobWriter struct{ b []byte }

func (w *blobWriter) u(v uint64) {
	switch {
	case v < 0x80:
		w.b = append(w.b, byte(v))
	case v < 0x4000:
		w.b = append(w.b, byte(v)|0x80, byte(v>>7))
	default:
		w.b = binary.AppendUvarint(w.b, v)
	}
}

func (w *blobWriter) i(v int64)    { w.u(uint64(v)<<1 ^ uint64(v>>63)) }
func (w *blobWriter) str(s string) { w.u(uint64(len(s))); w.b = append(w.b, s...) }
func (w *blobWriter) bytes(p []byte) {
	w.u(uint64(len(p)))
	w.b = append(w.b, p...)
}

func (w *blobWriter) function(fn *Function, extra int) {
	buf := fn.borrowText()
	w.b = slices.Grow(w.b, binary.MaxVarintLen64+len(*buf)+extra)
	w.bytes(*buf)
	releaseMIRText(buf)
}

func (w *blobWriter) pattern(p *lawPattern) {
	switch {
	case p.isVar:
		w.u(0)
		w.str(p.name)
	case p.isConst:
		w.u(1)
		w.u(p.value)
	default:
		w.u(2)
		w.u(uint64(p.op))
		w.pattern(p.kids[0])
		w.pattern(p.kids[1])
	}
}

func appendSortedKeys[K ~int | ~int32, V any](keys []K, m map[K]V) []K {
	keys = slices.Grow(keys[:0], len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func writeIntMap[V ~int | ~int32](w *blobWriter, m map[int]V, keys []int) []int {
	w.u(uint64(len(m)))
	keys = appendSortedKeys(keys, m)
	for _, k := range keys {
		w.i(int64(k))
		w.i(int64(m[k]))
	}
	return keys
}

// encodeLaws is the canonical prefix encoding of a law set.
func encodeLaws(laws []egLaw) []byte {
	var w blobWriter
	w.laws(laws)
	return w.b
}

func (w *blobWriter) laws(laws []egLaw) {
	w.u(uint64(len(laws)))
	for _, l := range laws {
		w.str(l.name)
		w.pattern(l.from)
		w.pattern(l.to)
	}
}

// encode leaves prefix bytes before the blob for an enclosing wire header.
func (e *elaborator) encode(prefix int) []byte {
	g := e.g
	buf := e.fn.borrowText()
	n := len(g.nodes)
	// Node records use at least 12 bytes. Estimate extra space for wide
	// node IDs and the large variable-length sections to avoid buffer copies.
	idWidth := 1
	if n > 64 {
		idWidth++
	}
	if n > 8192 {
		idWidth++
	}
	extra := (12+5*(idWidth-1))*n + idWidth*len(g.pending) + 32
	extra += 2 * idWidth * (len(e.classOf) + len(e.termClass) + len(e.origNode) + len(e.termNode) + len(e.defBlock) + len(e.origName))
	for _, c := range g.claims {
		extra += 7 + len(c.relation) + len(c.lhs) + len(c.rhs)
	}
	for _, j := range g.justs {
		extra += 1 + len(j)
	}
	w := &blobWriter{b: make([]byte, prefix, prefix+len(egBlobMagic)+binary.MaxVarintLen64+len(*buf)+extra)}
	w.b = append(w.b, egBlobMagic...)
	w.bytes(*buf)
	releaseMIRText(buf)
	if g.mulHi {
		w.u(1)
	} else {
		w.u(0)
	}
	w.laws(g.laws)
	w.u(uint64(len(g.nodes)))
	for _, n := range g.nodes {
		w.u(uint64(n.kind))
		w.u(uint64(n.op))
		for _, k := range n.kids {
			w.i(int64(k))
		}
		w.u(n.imm)
	}
	for _, p := range g.parent {
		w.i(int64(p))
	}
	for i := range g.nodes {
		for _, k := range g.orig[i] {
			w.i(int64(k))
		}
		w.i(int64(g.proofNext[i]))
		w.i(int64(g.proofWhy[i]))
	}
	w.claims(g.claims)
	w.u(uint64(len(g.justs)))
	for _, j := range g.justs {
		w.u(uint64(len(j)))
		for _, c := range j {
			w.u(uint64(c))
		}
	}
	w.u(uint64(len(g.pending)))
	for _, p := range g.pending {
		w.i(int64(p))
	}
	var inlineKeys [32]int
	keys := inlineKeys[:0]
	keys = writeIntMap(w, e.classOf, keys)
	keys = writeIntMap(w, e.termClass, keys)
	keys = writeIntMap(w, e.origNode, keys)
	keys = writeIntMap(w, e.termNode, keys)
	writeIntMap(w, e.defBlock, keys)
	w.u(uint64(len(e.origName)))
	var inlineNames [32]int32
	for _, c := range appendSortedKeys(inlineNames[:0], e.origName) {
		w.i(int64(c))
		w.u(uint64(len(e.origName[c])))
		for _, r := range e.origName[c] {
			w.i(int64(r))
		}
	}
	var inlinePure [8]string
	pure := inlinePure[:0]
	for name, ok := range e.pure {
		if ok {
			pure = append(pure, name)
		}
	}
	slices.Sort(pure)
	w.u(uint64(len(pure)))
	for _, name := range pure {
		w.str(name)
	}
	return w.b
}

// claims encodes a claim table: rule, relation, both sides and the magic
// triple of each.
func (w *blobWriter) claims(cs []ruleClaim) {
	w.u(uint64(len(cs)))
	for _, c := range cs {
		w.u(uint64(c.rule))
		w.str(c.relation)
		w.bytes(c.lhs)
		w.bytes(c.rhs)
		for _, v := range c.magic {
			w.i(v)
		}
	}
}

// claims inverts blobWriter.claims.
func (r *blobReader) claims() []ruleClaim {
	n := r.count()
	out := make([]ruleClaim, 0, n)
	for range n {
		c := ruleClaim{rule: ruleID(r.u()), relation: r.str(),
			lhs: append([]byte{}, r.bytes()...), rhs: append([]byte{}, r.bytes()...)}
		for k := range c.magic {
			c.magic[k] = r.i()
		}
		if int(c.rule) >= int(ruleCount) {
			r.fail("bad rule")
		}
		out = append(out, c)
	}
	return out
}

type blobReader struct {
	b   []byte
	err error
}

func (r *blobReader) fail(msg string) {
	if r.err == nil {
		r.err = fmt.Errorf("backend: egraph blob: %s", msg)
	}
}

func (r *blobReader) u() uint64 {
	if r.err != nil {
		return 0
	}
	if len(r.b) != 0 && r.b[0] < 0x80 {
		v := r.b[0]
		r.b = r.b[1:]
		return uint64(v)
	}
	if len(r.b) >= 2 && r.b[1] < 0x80 {
		lo, hi := r.b[0], r.b[1]
		r.b = r.b[2:]
		return uint64(lo&0x7f) | uint64(hi)<<7
	}
	return r.wideU()
}

//go:noinline
func (r *blobReader) wideU() uint64 {
	v, n := binary.Uvarint(r.b)
	if n <= 0 {
		r.fail("truncated varint")
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *blobReader) i() int64 {
	v := r.u()
	return int64(v>>1) ^ -int64(v&1)
}

// count reads a length and checks it against the bytes left, each element
// taking at least one byte.
func (r *blobReader) count() int {
	n := r.u()
	if n > uint64(len(r.b)) {
		r.fail("length out of range")
		return 0
	}
	return int(n)
}

func (r *blobReader) str() string { return string(r.bytes()) }

// bytes borrows one framed field. To retain independent, mutable bytes,
// callers must copy the returned slice.
func (r *blobReader) bytes() []byte {
	n := r.count()
	if r.err != nil {
		return nil
	}
	s := r.b[:n:n]
	r.b = r.b[n:]
	return s
}

func (r *blobReader) pattern(depth int) *lawPattern {
	if depth > 64 {
		r.fail("law pattern too deep")
		return nil
	}
	switch r.u() {
	case 0:
		return &lawPattern{isVar: true, name: r.str()}
	case 1:
		return &lawPattern{isConst: true, value: r.u()}
	case 2:
		op := Opcode(r.u())
		a := r.pattern(depth + 1)
		b := r.pattern(depth + 1)
		return &lawPattern{op: op, kids: [2]*lawPattern{a, b}}
	}
	r.fail("bad law pattern")
	return nil
}

func (r *blobReader) laws() []egLaw {
	n := r.count()
	laws := make([]egLaw, 0, n)
	for range n {
		name := r.str()
		from := r.pattern(0)
		to := r.pattern(0)
		laws = append(laws, egLaw{name: name, from: from, to: to})
	}
	return laws
}

func (r *blobReader) classMap(nodes int) map[int]int32 {
	n := r.count()
	m := make(map[int]int32, n)
	for range n {
		k, v := r.i(), r.i()
		if v < 0 || v >= int64(nodes) {
			r.fail("class out of range")
		}
		m[int(k)] = int32(v)
	}
	return m
}

// cyclicLinks checks a range-validated successor forest without modifying
// its links. Reentering this walk's stamp means a cycle; reaching a prior
// walk means the remaining path was already checked.
func cyclicLinks(links, seen []int32, selfRoot bool) bool {
	for i, next := range links {
		start := int32(i)
		if next < 0 || selfRoot && next == start || seen[i] != 0 {
			continue
		}
		stamp := start + 1
		seen[i] = stamp
		for next >= 0 && seen[next] == 0 {
			p := links[next]
			if selfRoot && p == next {
				break
			}
			seen[next] = stamp
			next = p
		}
		if next >= 0 && seen[next] == stamp {
			return true
		}
	}
	return false
}

// decodeElaborator restores the graph for further saturation.
func decodeElaborator(b []byte) (*elaborator, error) {
	return decodeEgraphBlob(b, false)
}

// decodeEgraphBlob validates the same wire format for both consumers.
// Extraction only looks up constants and leaves, including when resolving
// a missing register class; it never interns or merges operation nodes.
func decodeEgraphBlob(b []byte, extractOnly bool) (*elaborator, error) {
	if len(b) < len(egBlobMagic) || string(b[:len(egBlobMagic)]) != egBlobMagic {
		return nil, fmt.Errorf("backend: egraph blob: bad magic")
	}
	r := &blobReader{b: b[len(egBlobMagic):]}
	text := r.str()
	mulHi := r.u() == 1
	laws := r.laws()
	if r.err != nil {
		return nil, r.err
	}
	fn, err := ParseFunction(text)
	if err != nil {
		return nil, fmt.Errorf("backend: egraph blob: %v", err)
	}
	g := &egraph{mulHi: mulHi, laws: laws}
	n := r.count()
	nonOperations := 0
	g.nodes = make([]egNode, n)
	for i := range g.nodes {
		nd := &g.nodes[i]
		nd.kind = egKind(r.u())
		if extractOnly && nd.kind != egOp {
			nonOperations++
		}
		nd.op = Opcode(r.u())
		for k := range nd.kids {
			nd.kids[k] = int32(r.i())
		}
		nd.imm = r.u()
		if nd.kind > egOp || int(nd.op) >= len(opShapes) {
			r.fail("bad node")
		}
		for k := range nd.arity() {
			if nd.kids[k] < 0 || int(nd.kids[k]) >= n {
				r.fail("operand out of range")
			}
		}
	}
	// The four lists grow independently after decode.
	links := make([]int32, 4*n)
	g.parent, g.next, g.proofNext, g.proofWhy = links[:n:n], links[n:2*n:2*n], links[2*n:3*n:3*n], links[3*n:]
	forwardParent := false
	for i := range g.parent {
		p := r.i()
		if p < 0 || p >= int64(n) {
			r.fail("parent out of range")
		}
		g.parent[i] = int32(p)
		forwardParent = forwardParent || p > int64(i)
	}
	g.orig = make([][3]int32, n)
	for i := range n {
		for k := range g.orig[i] {
			g.orig[i][k] = int32(r.i())
		}
		for k := range g.nodes[i].arity() {
			if g.orig[i][k] < 0 || g.orig[i][k] >= int32(i) && g.nodes[i].kind == egOp {
				r.fail("original operand out of range")
			}
		}
		g.proofNext[i], g.proofWhy[i] = int32(r.i()), int32(r.i())
		if g.proofNext[i] < -1 || g.proofNext[i] >= int32(n) || g.proofWhy[i] < whyFold {
			r.fail("proof edge out of range")
		}
	}
	g.claims = r.claims()
	g.justs = make([][]int32, r.count())
	for i := range g.justs {
		j := make([]int32, r.count())
		for k := range j {
			c := r.u()
			if c >= uint64(len(g.claims)) {
				r.fail("justification out of range")
			}
			j[k] = int32(c)
		}
		g.justs[i] = j
	}
	for i := range n {
		if g.proofNext[i] >= 0 && g.proofWhy[i] >= int32(len(g.justs)) {
			r.fail("proof justification out of range")
		}
	}
	if count := r.count(); count != 0 {
		if !extractOnly {
			g.pending = make([]int32, count)
		}
		for i := range count {
			p := r.i()
			if p < 0 || p >= int64(n) {
				r.fail("pending node out of range")
			}
			if !extractOnly {
				g.pending[i] = int32(p)
			}
		}
	}
	e := &elaborator{fn: fn, g: g}
	e.classOf = r.classMap(n)
	e.termClass = r.classMap(n)
	e.origNode = r.classMap(n)
	e.termNode = r.classMap(n)
	defs := r.count()
	e.defBlock = make(map[int]int, defs)
	for range defs {
		k, v := r.i(), r.i()
		e.defBlock[int(k)] = int(v)
	}
	names := r.count()
	e.origName = make(map[int32][]int, names)
	for range names {
		c := r.i()
		regs := make([]int, r.count())
		for i := range regs {
			regs[i] = int(r.i())
		}
		e.origName[int32(c)] = regs
	}
	pure := r.count()
	e.pure = make(map[string]bool, pure)
	for range pure {
		e.pure[r.str()] = true
	}
	if r.err != nil {
		return nil, r.err
	}
	if len(r.b) != 0 {
		return nil, fmt.Errorf("backend: egraph blob: %d trailing bytes", len(r.b))
	}
	// Reuse member-list storage for cycle stamps, then for class roots.
	if cyclicLinks(g.proofNext, g.next, false) {
		return nil, fmt.Errorf("backend: egraph blob: cyclic proof forest")
	}
	// Compiler-produced parents never point forward, so their only
	// possible cycles are the self-links that designate roots.
	if forwardParent {
		clear(g.next)
		if cyclicLinks(g.parent, g.next, true) {
			return nil, fmt.Errorf("backend: egraph blob: cyclic union-find")
		}
		for i := range g.parent {
			root := g.find(int32(i))
			if root > int32(i) {
				return nil, fmt.Errorf("backend: egraph blob: class root above member")
			}
			g.next[i] = root
		}
	} else {
		// Every earlier parent already names its final root.
		for i, parent := range g.parent {
			root := g.parent[parent]
			g.parent[i], g.next[i] = root, root
		}
	}
	g.isConst = make([]bool, n)
	g.constVal = make([]uint64, n)
	indexed := n
	if extractOnly {
		indexed = nonOperations
	} else {
		g.reserveDecodedUses(g.next)
	}
	g.hash = make(map[egKey]int32, indexed)
	// Insert backwards so duplicate keys still name their first node.
	for i := n - 1; i >= 0; i-- {
		nd := &g.nodes[i]
		if !extractOnly || nd.kind != egOp {
			g.hash[nodeKey(nd)] = int32(i)
		}
	}
	rootOf := func(i int32) int32 {
		if forwardParent {
			return g.find(i)
		}
		return g.parent[i]
	}
	for i := range n {
		id := int32(i)
		g.next[i] = id
		nd := &g.nodes[i]
		root := rootOf(id)
		if root != id {
			g.next[i], g.next[root] = g.next[root], id
		}
		if nd.kind == egConst && !g.isConst[root] {
			g.isConst[root], g.constVal[root] = true, nd.imm
		}
		if !extractOnly {
			for _, k := range nd.kids[:nd.arity()] {
				kid := rootOf(k)
				g.uses[kid] = append(g.uses[kid], id)
			}
		}
	}
	return e, nil
}

// reserveDecodedUses backs the parent-use rows with one allocation without
// letting later appends during saturation overwrite another row.
func (g *egraph) reserveDecodedUses(roots []int32) {
	n := len(g.nodes)
	g.uses = make([][]int32, n)
	var small [64]int
	var counts []int
	total := 0
	for i := range g.nodes {
		nd := &g.nodes[i]
		arity := nd.arity()
		if arity == 0 {
			continue
		}
		if counts == nil {
			if n <= len(small) {
				counts = small[:n]
			} else {
				counts = make([]int, n)
			}
		}
		total += arity
		for _, kid := range nd.kids[:arity] {
			counts[roots[kid]]++
		}
	}
	reserveRows(g.uses, counts, make([]int32, total))
}
