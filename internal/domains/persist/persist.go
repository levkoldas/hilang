// Package persist implements the persistent-data-structure passes of
// §34.3: a 32-way persistent vector with path copying and transient
// batching (Bagwell & Rompf's RRB/Clojure design), a measured 2–3 finger
// tree (Hinze & Paterson, JFP 2006), ghost ownership of shared cells and
// durable linearizability of persistent-memory histories.
//
// The trace of `Persist` operations:
//
//	push(v), assoc(i, v), snapshot("name")      vector updates and named versions
//	transient(), persistent()                   open/close a transient batch
//	cons(v), snoc(v)                            finger-tree updates
//	cell("c", "owner"), mutate("c", "thread")   shared cells and their writers
//	pwrite(k), pflush(k), pfence(), complete(k), crash()   persistent-memory history
package persist

import (
	"fmt"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

const (
	bitsPer = 5
	width   = 1 << bitsPer
	mask    = width - 1
)

type node struct {
	kids  []*node
	vals  []int64
	edit  *int // transient owner token, nil when persistent
	count int  // measure: number of elements below
}

// Vector is an immutable persistent vector.
type Vector struct {
	root  *node
	size  int
	shift uint
}

// Stats counts copied and allocated nodes.
type Stats struct{ Copied int }

func (st *Stats) clone(n *node, edit *int) *node {
	if edit != nil && n.edit == edit {
		return n // owned by the open transient: mutate in place
	}
	st.Copied++
	c := &node{edit: edit, count: n.count}
	c.kids = append([]*node(nil), n.kids...)
	c.vals = append([]int64(nil), n.vals...)
	return c
}

// Push appends v, copying the path from the root to the rightmost leaf.
func (v Vector) Push(x int64, st *Stats, edit *int) Vector {
	if v.root == nil {
		return Vector{root: &node{vals: []int64{x}, edit: edit, count: 1}, size: 1}
	}
	if v.size == width<<v.shift {
		// Root overflow: grow a level.
		root := &node{kids: []*node{v.root}, edit: edit, count: v.size}
		st.Copied++
		v = Vector{root: root, size: v.size, shift: v.shift + bitsPer}
	}
	v.root = v.pushAt(v.root, v.shift, x, st, edit)
	v.size++
	return v
}

func (v Vector) pushAt(n *node, shift uint, x int64, st *Stats, edit *int) *node {
	c := st.clone(n, edit)
	c.count++
	if shift == 0 {
		c.vals = append(c.vals, x)
		return c
	}
	i := (v.size >> shift) & mask
	if i < len(c.kids) {
		c.kids[i] = v.pushAt(c.kids[i], shift-bitsPer, x, st, edit)
	} else {
		c.kids = append(c.kids, v.fresh(shift-bitsPer, x, st, edit))
	}
	return c
}

func (v Vector) fresh(shift uint, x int64, st *Stats, edit *int) *node {
	st.Copied++
	if shift == 0 {
		return &node{vals: []int64{x}, edit: edit, count: 1}
	}
	return &node{kids: []*node{v.fresh(shift-bitsPer, x, st, edit)}, edit: edit, count: 1}
}

// Assoc replaces element i.
func (v Vector) Assoc(i int, x int64, st *Stats, edit *int) (Vector, error) {
	if i < 0 || i >= v.size {
		return v, fmt.Errorf("persist: index %d out of range %d", i, v.size)
	}
	var rec func(n *node, shift uint) *node
	rec = func(n *node, shift uint) *node {
		c := st.clone(n, edit)
		if shift == 0 {
			c.vals[i&mask] = x
			return c
		}
		k := (i >> shift) & mask
		c.kids[k] = rec(c.kids[k], shift-bitsPer)
		return c
	}
	v.root = rec(v.root, v.shift)
	return v, nil
}

// Get reads element i.
func (v Vector) Get(i int) int64 {
	n := v.root
	for s := v.shift; s > 0; s -= bitsPer {
		n = n.kids[(i>>s)&mask]
	}
	return n.vals[i&mask]
}

// Slice materializes the vector.
func (v Vector) Slice() []int64 {
	out := make([]int64, v.size)
	for i := range out {
		out[i] = v.Get(i)
	}
	return out
}

// CheckMeasure proves measure coherence ("measure-index-check"): every
// node's cached count equals the sum of its children's (leaf: its values),
// and the root's equals the size.
func (v Vector) CheckMeasure() error {
	var rec func(n *node) (int, error)
	rec = func(n *node) (int, error) {
		sum := len(n.vals)
		for _, k := range n.kids {
			c, err := rec(k)
			if err != nil {
				return 0, err
			}
			sum += c
		}
		if sum != n.count {
			return 0, fmt.Errorf("persist: node measure %d ≠ %d", n.count, sum)
		}
		return sum, nil
	}
	if v.root == nil {
		return nil
	}
	n, err := rec(v.root)
	if err == nil && n != v.size {
		err = fmt.Errorf("persist: root measure %d ≠ size %d", n, v.size)
	}
	return err
}

// Finger tree over int64 with the size measure.
type digit []ftElem

type ftElem struct {
	leaf  int64
	node  []ftElem // a 2- or 3-node for deeper levels
	isLf  bool
	count int
}

type finger struct {
	empty  bool
	single *ftElem
	pre    digit
	mid    *finger
	suf    digit
	count  int
}

func leaf(x int64) ftElem { return ftElem{leaf: x, isLf: true, count: 1} }

func node3(a, b, c ftElem) ftElem {
	return ftElem{node: []ftElem{a, b, c}, count: a.count + b.count + c.count}
}

func sizeOf(d digit) int {
	n := 0
	for _, e := range d {
		n += e.count
	}
	return n
}

func emptyFinger() *finger { return &finger{empty: true} }

func (t *finger) cons(a ftElem) *finger {
	switch {
	case t.empty:
		return &finger{single: &a, count: a.count}
	case t.single != nil:
		return &finger{pre: digit{a}, mid: emptyFinger(), suf: digit{*t.single}, count: a.count + t.count}
	case len(t.pre) == 4:
		n := node3(t.pre[1], t.pre[2], t.pre[3])
		return &finger{pre: digit{a, t.pre[0]}, mid: t.mid.cons(n), suf: t.suf, count: t.count + a.count}
	}
	pre := append(digit{a}, t.pre...)
	return &finger{pre: pre, mid: t.mid, suf: t.suf, count: t.count + a.count}
}

func (t *finger) snoc(a ftElem) *finger {
	switch {
	case t.empty:
		return &finger{single: &a, count: a.count}
	case t.single != nil:
		return &finger{pre: digit{*t.single}, mid: emptyFinger(), suf: digit{a}, count: a.count + t.count}
	case len(t.suf) == 4:
		n := node3(t.suf[0], t.suf[1], t.suf[2])
		return &finger{pre: t.pre, mid: t.mid.snoc(n), suf: digit{t.suf[3], a}, count: t.count + a.count}
	}
	suf := append(append(digit(nil), t.suf...), a)
	return &finger{pre: t.pre, mid: t.mid, suf: suf, count: t.count + a.count}
}

// checkFinger proves the finger-tree invariants ("finger-tree-invariant-
// check"): digits hold 1–4 elements, inner nodes have 2–3 children of the
// level below (leaves at depth 0, nodes of depth d at level d), and every
// cached measure is the sum of its parts. The structural recursion on the
// spine terminates because each level's middle tree is strictly smaller.
func checkFinger(t *finger, depth int) (int, error) {
	var elem func(e ftElem, d int) (int, error)
	elem = func(e ftElem, d int) (int, error) {
		if d == 0 {
			if !e.isLf || e.count != 1 {
				return 0, fmt.Errorf("persist: expected a leaf at depth 0")
			}
			return 1, nil
		}
		if e.isLf || len(e.node) < 2 || len(e.node) > 3 {
			return 0, fmt.Errorf("persist: node of arity %d at depth %d", len(e.node), d)
		}
		sum := 0
		for _, c := range e.node {
			n, err := elem(c, d-1)
			if err != nil {
				return 0, err
			}
			sum += n
		}
		if sum != e.count {
			return 0, fmt.Errorf("persist: node measure %d ≠ %d", e.count, sum)
		}
		return sum, nil
	}
	switch {
	case t.empty:
		if t.count != 0 {
			return 0, fmt.Errorf("persist: empty tree with measure %d", t.count)
		}
		return 0, nil
	case t.single != nil:
		n, err := elem(*t.single, depth)
		if err == nil && n != t.count {
			err = fmt.Errorf("persist: single measure mismatch")
		}
		return n, err
	}
	sum := 0
	for _, d := range []digit{t.pre, t.suf} {
		if len(d) < 1 || len(d) > 4 {
			return 0, fmt.Errorf("persist: digit of %d elements", len(d))
		}
		for _, e := range d {
			n, err := elem(e, depth)
			if err != nil {
				return 0, err
			}
			sum += n
		}
	}
	m, err := checkFinger(t.mid, depth+1)
	if err != nil {
		return 0, err
	}
	sum += m
	if sum != t.count {
		return 0, fmt.Errorf("persist: tree measure %d ≠ %d", t.count, sum)
	}
	return sum, nil
}

func (t *finger) toSlice(out []int64) []int64 {
	var elem func(e ftElem)
	elem = func(e ftElem) {
		if e.isLf {
			out = append(out, e.leaf)
			return
		}
		for _, c := range e.node {
			elem(c)
		}
	}
	switch {
	case t.empty:
	case t.single != nil:
		elem(*t.single)
	default:
		for _, e := range t.pre {
			elem(e)
		}
		out = t.mid.toSlice(out)
		for _, e := range t.suf {
			elem(e)
		}
	}
	return out
}

// DiagCode is the diagnostic code of a rejected history or structure.
const DiagCode = "domain-persist"

// Op is one std::persistent `Persist` operation at its span.
type Op struct {
	Kind string
	S    []string
	N    []int64
	Span ir.Span
}

type Program struct {
	Decl string
	Ops  []Op
}

// kinds maps the Persist operations to the model's operations.
var kinds = map[string]string{
	"push": "push", "assoc": "assoc", "snapshot": "snapshot", "beginBatch": "transient", "endBatch": "persistent",
	"cons": "cons", "snoc": "snoc", "cell": "cell", "mutate": "mutate",
	"pwrite": "pwrite", "pflush": "pflush", "pfence": "pfence", "complete": "complete", "crash": "crash",
}

// Extract reads the Persist histories of the program, one per declaration.
func Extract(p *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range p.Events("Persist") {
		g := Program{Decl: t.Decl}
		for _, ev := range t.Events {
			kind, ok := kinds[ev.Op]
			if !ok {
				continue
			}
			op := Op{Kind: kind, Span: ev.Span}
			for _, a := range ev.Values {
				switch a.Kind {
				case domains.VStr:
					op.S = append(op.S, a.Str)
				case domains.VInt, domains.VNat:
					op.N = append(op.N, a.Int)
				default:
					if a.Type != nil && a.Type.Kind == core.KCon && a.Type.Name == "Unit" {
						continue // the argument of a nullary operation
					}
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: the arguments of %s must be constants, found %s", t.Decl, ev.Op, a)
				}
			}
			g.Ops = append(g.Ops, op)
		}
		if len(g.Ops) > 0 {
			out = append(out, g)
		}
	}
	return out, nil
}

// Report summarizes a vector run.
type Report struct {
	Size     int
	Versions int
	Copied   int
	Updates  int
	Sharing  int // nodes shared between the final version and its predecessor, in ‰ of reachable nodes
	Contents []int64
}

func reachable(n *node, seen map[*node]bool) {
	if n == nil || seen[n] {
		return
	}
	seen[n] = true
	for _, k := range n.kids {
		reachable(k, seen)
	}
}

// RunVector replays the vector operations, checking that every snapshot
// still reads exactly what it held when taken after all later updates
// ("structural-sharing-verify"), that no transient batch leaks an alias
// (no snapshot inside an open transient; "transient-batch-verify"), and
// that the measure stays coherent. It returns copy and sharing grades
// ("path-copy-grade").
func (g Program) RunVector() (Report, error) {
	var v Vector
	var st Stats
	var edit *int
	snaps := map[string]Vector{}
	expect := map[string][]int64{}
	taken := map[string]ir.Span{}
	var last ir.Span
	var prev Vector
	updates := 0
	for _, op := range g.Ops {
		last = op.Span
		var err error
		switch op.Kind {
		case "push":
			prev = v
			v = v.Push(op.N[0], &st, edit)
			updates++
		case "assoc":
			prev = v
			v, err = v.Assoc(int(op.N[0]), op.N[1], &st, edit)
			updates++
		case "snapshot":
			if edit != nil {
				return Report{}, domains.Diagnostic(DiagCode, op.Span, "%s: snapshot %s taken inside a transient batch would alias mutable nodes", g.Decl, op.S[0])
			}
			snaps[op.S[0]] = v
			expect[op.S[0]] = v.Slice()
			taken[op.S[0]] = op.Span
		case "transient":
			if edit != nil {
				return Report{}, domains.Diagnostic(DiagCode, op.Span, "%s: nested transient", g.Decl)
			}
			edit = new(int)
		case "persistent":
			if edit == nil {
				return Report{}, domains.Diagnostic(DiagCode, op.Span, "%s: persistent() without transient()", g.Decl)
			}
			edit = nil
		}
		if err != nil {
			return Report{}, domains.Diagnostic(DiagCode, op.Span, "%s: %v", g.Decl, err)
		}
	}
	if edit != nil {
		return Report{}, domains.Diagnostic(DiagCode, last, "%s: transient batch never closed", g.Decl)
	}
	for name, s := range snaps {
		got := s.Slice()
		want := expect[name]
		if len(got) != len(want) {
			return Report{}, domains.Diagnostic(DiagCode, taken[name], "%s: version %s changed size", g.Decl, name)
		}
		for i := range got {
			if got[i] != want[i] {
				return Report{}, domains.Diagnostic(DiagCode, taken[name], "%s: version %s mutated at %d", g.Decl, name, i)
			}
		}
		if err := s.CheckMeasure(); err != nil {
			return Report{}, err
		}
	}
	if err := v.CheckMeasure(); err != nil {
		return Report{}, err
	}
	a, b := map[*node]bool{}, map[*node]bool{}
	reachable(v.root, a)
	reachable(prev.root, b)
	shared := 0
	for n := range a {
		if b[n] {
			shared++
		}
	}
	sharing := 0
	if len(a) > 0 {
		sharing = shared * 1000 / len(a)
	}
	return Report{Size: v.size, Versions: len(snaps), Copied: st.Copied, Updates: updates, Sharing: sharing, Contents: v.Slice()}, nil
}

// RunFinger replays cons/snoc on a finger tree, checking the invariants
// after every step and the sequence against a reference slice.
func (g Program) RunFinger() (int, error) {
	t := emptyFinger()
	var ref []int64
	steps := 0
	for _, op := range g.Ops {
		switch op.Kind {
		case "cons":
			t = t.cons(leaf(op.N[0]))
			ref = append([]int64{op.N[0]}, ref...)
		case "snoc":
			t = t.snoc(leaf(op.N[0]))
			ref = append(ref, op.N[0])
		default:
			continue
		}
		steps++
		if _, err := checkFinger(t, 0); err != nil {
			return steps, domains.Diagnostic(DiagCode, op.Span, "%s: %v", g.Decl, err)
		}
		got := t.toSlice(nil)
		if len(got) != len(ref) {
			return steps, domains.Diagnostic(DiagCode, op.Span, "%s: finger tree lost elements", g.Decl)
		}
		for i := range got {
			if got[i] != ref[i] {
				return steps, domains.Diagnostic(DiagCode, op.Span, "%s: finger tree reorders elements", g.Decl)
			}
		}
	}
	return steps, nil
}

// CheckGhost requires ghost ownership for interior mutability ("ghost-
// ownership-check"): a shared cell is mutated only by the thread holding
// its ghost token.
func (g Program) CheckGhost() (int, error) {
	owner := map[string]string{}
	n := 0
	for _, op := range g.Ops {
		switch op.Kind {
		case "cell":
			owner[op.S[0]] = op.S[1]
		case "mutate":
			o, ok := owner[op.S[0]]
			if !ok {
				return n, domains.Diagnostic(DiagCode, op.Span, "%s: mutation of undeclared cell %s", g.Decl, op.S[0])
			}
			if o != op.S[1] {
				return n, domains.Diagnostic(DiagCode, op.Span, "%s: %s mutates %s owned by %s", g.Decl, op.S[1], op.S[0], o)
			}
			n++
		}
	}
	return n, nil
}

// CheckDurable checks durable linearizability (Izraelevitz, Mendes &
// Scott, DISC 2016) of a persistent-memory history ("durable-
// linearizability-check"): an operation may complete only after its write
// was flushed and a later fence ordered the flush; then every completed
// operation survives any crash, so the persisted history is a prefix
// containing all completed operations.
func (g Program) CheckDurable() (int, error) {
	written, flushed, fenced := map[int64]bool{}, map[int64]bool{}, map[int64]bool{}
	completed := 0
	for _, op := range g.Ops {
		switch op.Kind {
		case "pwrite":
			written[op.N[0]] = true
		case "pflush":
			if !written[op.N[0]] {
				return completed, domains.Diagnostic(DiagCode, op.Span, "%s: flush of unwritten %d", g.Decl, op.N[0])
			}
			flushed[op.N[0]] = true
		case "pfence":
			for k := range flushed {
				fenced[k] = true
			}
		case "complete":
			if !fenced[op.N[0]] {
				return completed, domains.Diagnostic(DiagCode, op.Span, "%s: operation %d completes before it is durable", g.Decl, op.N[0])
			}
			completed++
		case "crash":
			// Unfenced data is lost; fenced data survives.
			written, flushed = map[int64]bool{}, map[int64]bool{}
			for k := range fenced {
				written[k], flushed[k] = true, true
			}
		}
	}
	return completed, nil
}
