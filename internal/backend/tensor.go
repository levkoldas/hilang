package backend

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
)

// Matrices (core/builtins.go) are blocks [rows, cols, data…] in the arena,
// row-major; a matrix value points at the data, so rows is the word at
// index −2 and cols at −1, and element (i, j) is the word i·cols + j.
//
// Expressions of the whole-matrix operations (add, sub, mul, transpose,
// scale) are optimized as a unit by a tensor e-graph (tgraph): every
// maximal tree of them is saturated with identities of the matrix ring over
// Z/2^64, the cheapest equivalent tree is extracted by a shape-aware cost,
// and only its products and its root are materialized; transposes, sums,
// differences and scalings are fused into the loops reading them.

// tensorOps are the whole-matrix operations with their arities.
var tensorOps = map[string]int{"matrix_add": 2, "matrix_sub": 2, "matrix_mul": 2, "matrix_transpose": 1, "matrix_scale": 2}

// Tensor rule names, which label unions (the rewrites counted); the claim
// of a rewritten tree is its tensor-equal payload (tgraph.claim).
const (
	trTT         = "T(Ta)=a"
	trTSum       = "T(a±b)=Ta±Tb"
	trTScale     = "T(ka)=kTa"
	trTMul       = "T(ab)=TbTa"
	trAssoc      = "(ab)c=a(bc)"
	trLeftDist   = "ab+ac=a(b+c)"
	trRightDist  = "ac+bc=(a+b)c"
	trScaleMul   = "k(ab)=(ka)b=a(kb)"
	trScaleSum   = "k(a+b)=ka+kb"
	trCommute    = "a+b=b+a"
	tensorIters  = 1 << 20 // to a fixpoint; tensorBudget bounds the graph
	tensorBudget = 1 << 16
)

// --- scalar matrix primitives ------------------------------------------

// matrixWords allocates an r×c matrix block, stores its header and returns
// the data address. zero fills the data with zeros.
func (b *builder) allocMatrix(r, c Value, zero bool) (Value, Value) {
	n := b.newVReg()
	b.emit(OpMul, n, r, c)
	words := b.newVReg()
	b.emit(OpAdd, words, n, immValue(2))
	block := b.newVReg()
	b.emit(OpAlloc, block, words, Value{})
	b.emit(OpStore, Value{}, block, immValue(0)).C = r
	b.emit(OpStore, Value{}, block, immValue(1)).C = c
	m := b.newVReg()
	b.emit(OpAdd, m, block, immValue(16))
	if zero {
		b.countedLoop(n, func(k Value) {
			b.emit(OpStore, Value{}, m, k).C = immValue(0)
		})
	}
	return m, n
}

// matrixDims loads m's dimensions, or uses the known ones.
func (b *builder) matrixDims(m Value) (Value, Value) {
	if d, ok := b.matDims[m]; ok {
		return immValue(d[0]), immValue(d[1])
	}
	r, c := b.newVReg(), b.newVReg()
	b.emit(OpLoad, r, m, immValue(^uint64(1)))
	b.emit(OpLoad, c, m, immValue(^uint64(0)))
	return r, c
}

// matrixIndex is i·cols + j.
func (b *builder) matrixIndex(i, j, cols Value) Value {
	row := b.newVReg()
	b.emit(OpMul, row, i, cols)
	idx := b.newVReg()
	b.emit(OpAdd, idx, row, j)
	return idx
}

// lowerMatrix lowers the element-level matrix primitives.
func (b *builder) lowerMatrix(name string, args []Value) (Value, bool) {
	switch name {
	case "matrix_new":
		b.trapUnless(CondGe, args[0], immValue(0), "shape")
		b.trapUnless(CondGe, args[1], immValue(0), "shape")
		m, _ := b.allocMatrix(args[0], args[1], true)
		if args[0].Kind == Immediate && args[1].Kind == Immediate {
			b.matDims[m] = [2]uint64{args[0].Imm, args[1].Imm}
		}
		return m, true
	case "matrix_rows", "matrix_cols":
		r, c := b.matrixDims(args[0])
		if name == "matrix_rows" {
			return r, true
		}
		return c, true
	case "matrix_get":
		r, c := b.matrixDims(args[0])
		b.matrixBounds(args[1], args[2], r, c)
		v := b.newVReg()
		b.emit(OpLoad, v, args[0], b.matrixIndex(args[1], args[2], c))
		return v, true
	case "matrix_set":
		src := args[0]
		r, c := b.matrixDims(src)
		b.matrixBounds(args[1], args[2], r, c)
		dst, n := b.allocMatrix(r, c, false)
		b.countedLoop(n, func(k Value) {
			v := b.newVReg()
			b.emit(OpLoad, v, src, k)
			b.emit(OpStore, Value{}, dst, k).C = v
		})
		b.emit(OpStore, Value{}, dst, b.matrixIndex(args[1], args[2], c)).C = args[3]
		if d, ok := b.matDims[src]; ok {
			b.matDims[dst] = d
		}
		return dst, true
	}
	return Value{}, false
}

// matrixBounds traps unless 0 ≤ i < r and 0 ≤ j < c.
func (b *builder) matrixBounds(i, j, r, c Value) {
	b.trapUnless(CondGe, i, immValue(0), "bounds_lo")
	b.trapUnless(CondLt, i, r, "bounds_hi")
	b.trapUnless(CondGe, j, immValue(0), "bounds_lo")
	b.trapUnless(CondLt, j, c, "bounds_hi")
}

// --- the tensor e-graph -------------------------------------------------

type tOp uint8

const (
	tLeaf   tOp = iota // a matrix lowered before the expression
	tScalar            // the scalar of a scale
	tAdd
	tSub
	tMul
	tT
	tScale // kids: scalar, matrix
)

type tnode struct {
	op   tOp
	kids [2]int32
	leaf int // index into the leaves for tLeaf and tScalar
}

// tgraph is a hash-consed e-graph of matrix expressions with a union-find
// over classes and egg-style rebuilding (as egraph in aegraph.go). Each
// class has a shape (r, c) of dimension variables, unified by a second
// union-find: a product unifies the inner dimensions, a sum both.
type tgraph struct {
	nodes  []tnode
	parent []int32
	hash   map[tnode]int32
	rows   []int // per node: the dimension variables of its shape
	cols   []int
	dims   []int    // dimension union-find
	known  []uint64 // per dimension root: its value when concrete
	isKnow []bool
	rules  []string // one per applied rule union
	before string   // the tree as written (encode), before saturation
	point  bool     // extract costs one element (extract)
}

func (g *tgraph) find(x int32) int32 {
	for g.parent[x] != x {
		g.parent[x] = g.parent[g.parent[x]]
		x = g.parent[x]
	}
	return x
}

func (g *tgraph) dim(d int) int {
	for g.dims[d] != d {
		g.dims[d] = g.dims[g.dims[d]]
		d = g.dims[d]
	}
	return d
}

func (g *tgraph) newDim(v uint64, known bool) int {
	g.dims = append(g.dims, len(g.dims))
	g.known = append(g.known, v)
	g.isKnow = append(g.isKnow, known)
	return len(g.dims) - 1
}

func (g *tgraph) unifyDim(a, b int) {
	a, b = g.dim(a), g.dim(b)
	if a == b {
		return
	}
	if b < a {
		a, b = b, a
	}
	g.dims[b] = a
	if !g.isKnow[a] && g.isKnow[b] {
		g.known[a], g.isKnow[a] = g.known[b], true
	}
}

// add interns n (operands canonical) and returns its class.
func (g *tgraph) add(n tnode) int32 {
	for k := range n.kids {
		if n.op >= tAdd && (k == 0 || n.op != tT) {
			n.kids[k] = g.find(n.kids[k])
		}
	}
	if id, ok := g.hash[n]; ok {
		return g.find(id)
	}
	id := int32(len(g.nodes))
	r, c := -1, -1
	a, bb := n.kids[0], n.kids[1]
	switch n.op {
	case tAdd, tSub:
		g.unifyDim(g.rows[a], g.rows[bb])
		g.unifyDim(g.cols[a], g.cols[bb])
		r, c = g.rows[a], g.cols[a]
	case tMul:
		g.unifyDim(g.cols[a], g.rows[bb])
		r, c = g.rows[a], g.cols[bb]
	case tT:
		r, c = g.cols[a], g.rows[a]
	case tScale:
		r, c = g.rows[bb], g.cols[bb]
	}
	g.nodes = append(g.nodes, n)
	g.parent = append(g.parent, id)
	g.rows = append(g.rows, r)
	g.cols = append(g.cols, c)
	g.hash[n] = id
	return id
}

// union merges two classes for rule and reports whether they were distinct.
func (g *tgraph) union(a, b int32, rule string) bool {
	a, b = g.find(a), g.find(b)
	if a == b {
		return false
	}
	if b < a {
		a, b = b, a
	}
	g.parent[b] = a
	if g.rows[a] >= 0 && g.rows[b] >= 0 {
		g.unifyDim(g.rows[a], g.rows[b])
		g.unifyDim(g.cols[a], g.cols[b])
	}
	if rule != "" {
		g.rules = append(g.rules, rule)
	}
	return true
}

// rebuild restores congruence: nodes whose canonical operands coincide
// are one class.
func (g *tgraph) rebuild() {
	for changed := true; changed; {
		changed = false
		h := make(map[tnode]int32, len(g.nodes))
		for i := range g.nodes {
			n := g.nodes[i]
			if n.op >= tAdd {
				n.kids[0] = g.find(n.kids[0])
				if n.op != tT {
					n.kids[1] = g.find(n.kids[1])
				}
			}
			g.nodes[i] = n
			if j, ok := h[n]; ok {
				if g.union(int32(i), j, "") {
					changed = true
				}
			} else {
				h[n] = int32(i)
			}
		}
		g.hash = h
	}
}

// saturate applies the tensor rules to a fixpoint within tensorBudget nodes.
// It returns true when an exact fixpoint was reached and false on budget exhaustion.
func (g *tgraph) saturate() bool {
	for range tensorIters {
		members := map[int32][]int32{}
		for i := range g.nodes {
			r := g.find(int32(i))
			members[r] = append(members[r], int32(i))
		}
		of := func(c int32, op tOp) []tnode {
			var out []tnode
			for _, m := range members[g.find(c)] {
				if g.nodes[m].op == op {
					out = append(out, g.nodes[m])
				}
			}
			return out
		}
		grew := false
		eq := func(x, y int32, rule string) {
			if g.union(x, y, rule) {
				grew = true
			}
		}
		mk := func(op tOp, a, b int32) int32 { return g.add(tnode{op: op, kids: [2]int32{a, b}}) }
		tr := func(a int32) int32 { return mk(tT, a, 0) }
		n := len(g.nodes)
		budgetHit := false
		for i := range n {
			if len(g.nodes) >= tensorBudget {
				budgetHit = true
				break
			}
			x, nd := int32(i), g.nodes[i]
			a, b := nd.kids[0], nd.kids[1]
			switch nd.op {
			case tT:
				for _, m := range of(a, tT) {
					eq(x, m.kids[0], trTT)
				}
				for _, op := range []tOp{tAdd, tSub} {
					for _, m := range of(a, op) {
						eq(x, mk(op, tr(m.kids[0]), tr(m.kids[1])), trTSum)
					}
				}
				for _, m := range of(a, tScale) {
					eq(x, mk(tScale, m.kids[0], tr(m.kids[1])), trTScale)
				}
				for _, m := range of(a, tMul) {
					eq(x, mk(tMul, tr(m.kids[1]), tr(m.kids[0])), trTMul)
				}
			case tMul:
				for _, m := range of(a, tMul) {
					eq(x, mk(tMul, m.kids[0], mk(tMul, m.kids[1], b)), trAssoc)
				}
				for _, m := range of(b, tMul) {
					eq(x, mk(tMul, mk(tMul, a, m.kids[0]), m.kids[1]), trAssoc)
				}
				for _, m := range of(b, tAdd) {
					eq(x, mk(tAdd, mk(tMul, a, m.kids[0]), mk(tMul, a, m.kids[1])), trLeftDist)
				}
				for _, m := range of(a, tAdd) {
					eq(x, mk(tAdd, mk(tMul, m.kids[0], b), mk(tMul, m.kids[1], b)), trRightDist)
				}
				for _, m := range of(a, tScale) {
					eq(x, mk(tScale, m.kids[0], mk(tMul, m.kids[1], b)), trScaleMul)
				}
				for _, m := range of(b, tScale) {
					eq(x, mk(tScale, m.kids[0], mk(tMul, a, m.kids[1])), trScaleMul)
				}
			case tAdd:
				eq(x, mk(tAdd, b, a), trCommute)
				for _, p := range of(a, tMul) {
					for _, q := range of(b, tMul) {
						if g.find(p.kids[0]) == g.find(q.kids[0]) {
							eq(x, mk(tMul, p.kids[0], mk(tAdd, p.kids[1], q.kids[1])), trLeftDist)
						}
						if g.find(p.kids[1]) == g.find(q.kids[1]) {
							eq(x, mk(tMul, mk(tAdd, p.kids[0], q.kids[0]), p.kids[1]), trRightDist)
						}
					}
				}
				for _, p := range of(a, tScale) {
					for _, q := range of(b, tScale) {
						if g.find(p.kids[0]) == g.find(q.kids[0]) {
							eq(x, mk(tScale, p.kids[0], mk(tAdd, p.kids[1], q.kids[1])), trScaleSum)
						}
					}
				}
			case tScale:
				for _, m := range of(b, tMul) {
					eq(x, mk(tMul, mk(tScale, a, m.kids[0]), m.kids[1]), trScaleMul)
					eq(x, mk(tMul, m.kids[0], mk(tScale, a, m.kids[1])), trScaleMul)
				}
				for _, m := range of(b, tAdd) {
					eq(x, mk(tAdd, mk(tScale, a, m.kids[0]), mk(tScale, a, m.kids[1])), trScaleSum)
				}
				for _, m := range of(b, tT) {
					eq(x, tr(mk(tScale, a, m.kids[0])), trTScale)
				}
			}
		}
		g.rebuild()
		if budgetHit {
			return false
		}
		if !grew && len(g.nodes) == n {
			return true
		}
	}
	return false
}

// tcost is a polynomial in the symbolic dimensions: monomial (sorted,
// comma-joined dimension roots; "" for the constant) → coefficient.
type tcost map[string]uint64

func (p tcost) plus(q tcost) tcost {
	out := make(tcost, len(p)+len(q))
	for k, v := range p {
		out[k] += v
	}
	for k, v := range q {
		out[k] += v
	}
	return out
}

// times is the polynomial product p·q; monomials multiply by merging
// their dimension lists (sorted, as in product).
func (p tcost) times(q tcost) tcost {
	dims := func(m string) []int {
		if m == "" {
			return nil
		}
		var ds []int
		for f := range strings.SplitSeq(m, ",") {
			d, _ := strconv.Atoi(f) // monomials are built by product from ints
			ds = append(ds, d)
		}
		return ds
	}
	out := make(tcost, len(p)*len(q))
	for mp, cp := range p {
		for mq, cq := range q {
			ds := append(dims(mp), dims(mq)...)
			slices.Sort(ds)
			parts := make([]string, len(ds))
			for i, d := range ds {
				parts[i] = strconv.Itoa(d)
			}
			out[strings.Join(parts, ",")] += cp * cq
		}
	}
	return out
}

func degree(m string) int {
	if m == "" {
		return 0
	}
	return strings.Count(m, ",") + 1
}

// less compares costs: numerically when both are constants, else by
// highest degree, then the number of highest-degree monomials, then the
// number of monomials.
func (p tcost) less(q tcost) bool {
	key := func(c tcost) [3]int {
		maxd, atMax := 0, 0
		for m := range c {
			switch d := degree(m); {
			case d > maxd:
				maxd, atMax = d, 1
			case d == maxd:
				atMax++
			}
		}
		return [3]int{maxd, atMax, len(c)}
	}
	kp, kq := key(p), key(q)
	if kp[0] == 0 && kq[0] == 0 {
		return p[""] < q[""]
	}
	return kp[0] < kq[0] || kp[0] == kq[0] && (kp[1] < kq[1] || kp[1] == kq[1] && kp[2] < kq[2])
}

// product is the cost monomial of the dimensions ds.
func (g *tgraph) product(ds ...int) tcost {
	coef := uint64(1)
	var sym []int
	for _, d := range ds {
		d = g.dim(d)
		if g.isKnow[d] {
			coef *= g.known[d]
		} else {
			sym = append(sym, d)
		}
	}
	if coef == 0 {
		return tcost{}
	}
	slices.Sort(sym)
	parts := make([]string, len(sym))
	for i, d := range sym {
		parts[i] = strconv.Itoa(d)
	}
	return tcost{strings.Join(parts, ","): coef}
}

// nodeCost: a product r·k·c multiply-adds, a sum r·c additions,
// transposes and scalings nothing (fused), leaves nothing. A point product
// is costed by treeCost.
func (g *tgraph) nodeCost(n tnode) tcost {
	switch n.op {
	case tMul:
		return g.product(g.rows[n.kids[0]], g.cols[n.kids[0]], g.cols[n.kids[1]])
	case tAdd, tSub:
		return g.product(g.rows[n.kids[0]], g.cols[n.kids[0]])
	}
	return tcost{}
}

type tchoice struct {
	cost tcost
	node int32
}

// treeCost is node i's cost with each operand at its class's best, false
// while an operand has none. At a point, a product of inner dimension k
// evaluates both operands at k points, one multiply-add each:
// k·(1 + cost(a) + cost(b)), so nested products cost multiplicatively.
func (g *tgraph) treeCost(i int, best map[int32]tchoice) (tcost, bool) {
	n := g.nodes[i]
	if g.point && n.op == tMul {
		cost := tcost{"": 1}
		for _, k := range n.kids[:2] {
			c, has := best[g.find(k)]
			if !has {
				return nil, false
			}
			cost = cost.plus(c.cost)
		}
		return g.product(g.cols[n.kids[0]]).times(cost), true
	}
	cost := g.nodeCost(n)
	if n.op < tAdd {
		return cost, true
	}
	kids := []int32{n.kids[0]}
	if n.op != tT {
		kids = append(kids, n.kids[1])
	}
	for _, k := range kids {
		c, has := best[g.find(k)]
		if !has {
			return nil, false
		}
		cost = cost.plus(c.cost)
	}
	return cost, true
}

// reaches reports whether node n's chosen operand trees contain class c.
func (g *tgraph) reaches(n, c int32, best map[int32]tchoice) bool {
	seen := map[int32]bool{}
	var walk func(n int32) bool
	walk = func(n int32) bool {
		nd := g.nodes[n]
		if nd.op < tAdd {
			return false
		}
		kids := []int32{nd.kids[0]}
		if nd.op != tT {
			kids = append(kids, nd.kids[1])
		}
		for _, k := range kids {
			k = g.find(k)
			if k == c {
				return true
			}
			if !seen[k] {
				seen[k] = true
				if walk(best[k].node) {
					return true
				}
			}
		}
		return false
	}
	return walk(n)
}

// extract chooses per class its cheapest node, ties by lower node id. The
// root's choice also pays for materializing it: an r·c copy unless it is
// a leaf or a product (which is materialized anyway). With point, the
// tree is evaluated at one element instead: a product costs one dot
// product (its inner dimension) and nothing is materialized.
func (g *tgraph) extract(root int32, point bool) map[int32]int32 {
	g.point = point
	defer func() { g.point = false }()
	best := map[int32]tchoice{}
	for changed := true; changed; {
		changed = false
		for i := range g.nodes {
			cost, ok := g.treeCost(i, best)
			if !ok {
				continue
			}
			r := g.find(int32(i))
			if cur, has := best[r]; !has || cost.less(cur.cost) {
				best[r] = tchoice{cost, int32(i)}
				changed = true
			}
		}
	}
	root = g.find(root)
	var top *tchoice
	for i := range g.nodes {
		if g.find(int32(i)) != root {
			continue
		}
		cost, ok := g.treeCost(i, best)
		if !ok {
			continue
		}
		if op := g.nodes[i].op; !point && op != tLeaf && op != tMul {
			cost = cost.plus(g.product(g.rows[root], g.cols[root]))
		}
		if g.reaches(int32(i), root, best) {
			continue // its operands' choices go through the root class
		}
		if top == nil || cost.less(top.cost) {
			top = &tchoice{cost, int32(i)}
		}
	}
	best[root] = *top
	out := make(map[int32]int32, len(best))
	for c, ch := range best {
		out[c] = ch.node
	}
	return out
}

// --- lowering -------------------------------------------------------------

// tensorLowering is the state of lowering one extracted tensor tree.
type tensorLowering struct {
	b       *builder
	g       *tgraph
	choice  map[int32]int32
	leaves  []Value
	dims    map[int32][2]Value // runtime shape per class
	mat     map[int32]Value    // materialized classes
	matDone int
	// point evaluates one element: products are dot products in elem,
	// never materialized.
	point bool
}

// termLowering lowers a term that is not a whole-matrix operation: the
// builder's lowering, or the reference lowering's (reference.go), which
// expands the whole-matrix operations as the builder does.
type termLowering func(t *core.Term, depth int) (Value, error)

// tensorTree collects a maximal tree of whole-matrix operations into a
// tensor e-graph and saturates it. Leaves are lowered by lower in
// evaluation order; a let-bound tensor expression fused into its use
// (fusibleLet) is collected in place of its variable. It returns the
// graph, the leaves, the root class and the number of operations.
func (b *builder) tensorTree(t *core.Term, byName map[string]*core.Decl, lower termLowering, depth int) (*tgraph, []Value, int32, int, error) {
	g := &tgraph{hash: map[tnode]int32{}}
	var leaves []Value
	ops := 0
	var collect func(t *core.Term, scalar bool, depth int) (int32, error)
	collect = func(t *core.Term, scalar bool, depth int) (int32, error) {
		if !scalar && t.Kind == core.KVar {
			if lazy, ok := b.lazyTensor[t.Name]; ok {
				delete(b.lazyTensor, t.Name)
				return collect(lazy, false, depth+1)
			}
		}
		if !scalar && b.isTensorApp(t, byName) {
			name := t.Args[0].Name
			if len(t.Args)-1 != tensorOps[name] {
				return 0, fmt.Errorf("backend: %s takes %d arguments", name, tensorOps[name])
			}
			var kids [2]int32
			for k, a := range t.Args[1:] {
				c, err := collect(a, name == "matrix_scale" && k == 0, depth+1)
				if err != nil {
					return 0, err
				}
				kids[k] = c
			}
			ops++
			op := map[string]tOp{"matrix_add": tAdd, "matrix_sub": tSub, "matrix_mul": tMul, "matrix_transpose": tT, "matrix_scale": tScale}[name]
			return g.add(tnode{op: op, kids: kids}), nil
		}
		v, err := lower(t, depth+1)
		if err != nil {
			return 0, err
		}
		// One matrix read twice is one leaf, so rules see the sharing.
		if i := slices.Index(leaves, v); i >= 0 && v.Kind == VReg {
			n := tnode{op: tLeaf, leaf: i}
			if scalar {
				n.op = tScalar
			}
			if id, ok := g.hash[n]; ok {
				return g.find(id), nil
			}
		}
		leaves = append(leaves, v)
		n := tnode{op: tLeaf, leaf: len(leaves) - 1}
		if scalar {
			n.op = tScalar
			return g.add(n), nil
		}
		id := g.add(n)
		d, known := b.matDims[v]
		g.rows[id], g.cols[id] = g.newDim(d[0], known), g.newDim(d[1], known)
		return id, nil
	}
	root, err := collect(t, false, depth)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	g.before = g.encode(root, nil)
	if g.saturate() {
		b.tensorSaturated++
	} else {
		b.tensorBudgetHit++
	}
	return g, leaves, g.find(root), ops, nil
}

// isTensorApp reports whether t applies a whole-matrix operation that no
// declaration shadows.
func (b *builder) isTensorApp(t *core.Term, byName map[string]*core.Decl) bool {
	return t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar &&
		tensorOps[t.Args[0].Name] > 0 && byName[t.Args[0].Name] == nil
}

// isTensorTerm reports whether t is a tensor application or a fused
// let-bound tensor variable.
func (b *builder) isTensorTerm(t *core.Term, byName map[string]*core.Decl) bool {
	if t.Kind == core.KVar {
		_, ok := b.lazyTensor[t.Name]
		return ok
	}
	return b.isTensorApp(t, byName)
}

// fusibleLet reports whether the let t may bind its tensor value lazily,
// fusing it into its single use: the bound value is a tensor application
// that does not mention the binder, the binder occurs exactly once in the
// body, and the body is a tensor application or a matrix_get of one whose
// operands are, through tensor operations, only variables and literals —
// so deferring the bound value reorders no effect.
func (b *builder) fusibleLet(t *core.Term, byName map[string]*core.Decl) bool {
	name, bound, body := t.Binds[0].Name, t.Args[0], t.Args[1]
	if !b.isTensorApp(bound, byName) || mentions(bound, name) {
		return false
	}
	var operands func(t *core.Term) (int, bool)
	operands = func(t *core.Term) (int, bool) {
		switch {
		case t.Kind == core.KVar:
			if t.Name == name {
				return 1, true
			}
			return 0, true
		case t.Kind == core.KLit:
			return 0, true
		case b.isTensorApp(t, byName):
			n := 0
			for _, a := range t.Args[1:] {
				k, ok := operands(a)
				if !ok {
					return 0, false
				}
				n += k
			}
			return n, true
		}
		return 0, false
	}
	var n int
	var ok bool
	switch {
	case b.isTensorApp(body, byName):
		n, ok = operands(body)
	case body.Kind == core.KApp && len(body.Args) == 4 && body.Args[0].Kind == core.KVar &&
		body.Args[0].Name == "matrix_get" && byName["matrix_get"] == nil && b.isTensorApp(body.Args[1], byName):
		n, ok = 0, true
		for _, a := range body.Args[1:] {
			k, okA := operands(a)
			n, ok = n+k, ok && okA
		}
	}
	return ok && n == 1
}

// mentions reports whether any variable named name occurs in t (binders
// included, which only makes it conservative).
func mentions(t *core.Term, name string) bool {
	if t == nil {
		return false
	}
	if t.Kind == core.KVar && t.Name == name {
		return true
	}
	for _, b := range t.Binds {
		if b != nil && b.Name == name {
			return true
		}
	}
	for _, a := range t.Args {
		if mentions(a, name) {
			return true
		}
	}
	return false
}

// lowerTensor lowers a maximal tree of whole-matrix operations through the
// tensor e-graph.
func (b *builder) lowerTensor(t *core.Term, byName map[string]*core.Decl, lower termLowering, depth int) (Value, error) {
	g, leaves, root, ops, err := b.tensorTree(t, byName, lower, depth)
	if err != nil {
		return Value{}, err
	}
	l := &tensorLowering{b: b, g: g, choice: g.extract(root, false), leaves: leaves, dims: map[int32][2]Value{}, mat: map[int32]Value{}}
	l.prepare(root)
	result := l.materializeRoot(g.find(root))
	b.tensorRewrites += len(g.rules)
	b.tensorClaims = g.claim(root, l.choice, b.tensorClaims)
	b.tensorFusions += max(0, ops-l.matDone)
	rd, cd := g.dim(g.rows[g.find(root)]), g.dim(g.cols[g.find(root)])
	if g.isKnow[rd] && g.isKnow[cd] {
		b.matDims[result] = [2]uint64{g.known[rd], g.known[cd]}
	}
	return result, nil
}

// lowerTensorPoint lowers matrix_get(e, i, j) of a tensor expression e by
// evaluating e at (i, j) alone: the tree is extracted with the point cost,
// the shape traps and bounds checks run as for the materialized form, and
// products become dot products over their inner dimension.
func (b *builder) lowerTensorPoint(t *core.Term, byName map[string]*core.Decl, lower termLowering, depth int) (Value, error) {
	g, leaves, root, ops, err := b.tensorTree(t.Args[1], byName, lower, depth)
	if err != nil {
		return Value{}, err
	}
	l := &tensorLowering{b: b, g: g, choice: g.extract(root, true), leaves: leaves, dims: map[int32][2]Value{},
		mat: map[int32]Value{}, point: true}
	// Shape traps first, then the indices, as the materialized form
	// evaluates them.
	d := l.prepare(root)
	var idx [2]Value
	for k := range idx {
		if idx[k], err = lower(t.Args[2+k], depth+1); err != nil {
			return Value{}, err
		}
	}
	b.matrixBounds(idx[0], idx[1], d[0], d[1])
	v := l.elem(root, idx[0], idx[1])
	b.tensorRewrites += len(g.rules)
	b.tensorClaims = g.claim(root, l.choice, b.tensorClaims)
	b.tensorFusions += ops
	return v, nil
}

func (l *tensorLowering) node(c int32) tnode { return l.g.nodes[l.choice[l.g.find(c)]] }

// encode renders the tree at c in the tensor-equal notation of
// cert/tensor.go: through the extraction choice, or, with choice nil, as
// the nodes were added (before saturation, a node's id is its class).
func (g *tgraph) encode(c int32, choice map[int32]int32) string {
	n := g.nodes[c]
	if choice != nil {
		n = g.nodes[choice[g.find(c)]]
	}
	switch n.op {
	case tLeaf:
		return "L" + strconv.Itoa(n.leaf)
	case tScalar:
		return "S" + strconv.Itoa(n.leaf)
	case tT:
		return "T(" + g.encode(n.kids[0], choice) + ")"
	case tScale:
		return "k(" + g.encode(n.kids[0], choice) + "," + g.encode(n.kids[1], choice) + ")"
	}
	op := map[tOp]string{tAdd: "+", tSub: "-", tMul: "*"}[n.op]
	return op + "(" + g.encode(n.kids[0], choice) + "," + g.encode(n.kids[1], choice) + ")"
}

// claim appends the tensor-equal payload of a tree whose extraction
// differs from what was written: both expressions, which the certificate
// checker proves equal by normalization.
func (g *tgraph) claim(root int32, choice map[int32]int32, claims []string) []string {
	after := g.encode(root, choice)
	if after == g.before {
		return claims
	}
	return append(claims, g.before+"\n"+after)
}

// prepare computes the runtime shape of every class of the extracted tree,
// operands first, emitting the shape traps and materializing products.
func (l *tensorLowering) prepare(c int32) [2]Value {
	c = l.g.find(c)
	if d, ok := l.dims[c]; ok {
		return d
	}
	b := l.b
	n := l.node(c)
	var d [2]Value
	switch n.op {
	case tScalar:
		return d
	case tLeaf:
		r, cc := b.matrixDims(l.leaves[n.leaf])
		d = [2]Value{r, cc}
	case tT:
		a := l.prepare(n.kids[0])
		d = [2]Value{a[1], a[0]}
	case tScale:
		d = l.prepare(n.kids[1])
	case tAdd, tSub:
		a, bb := l.prepare(n.kids[0]), l.prepare(n.kids[1])
		b.trapUnless(CondEq, a[0], bb[0], "shape")
		b.trapUnless(CondEq, a[1], bb[1], "shape")
		d = a
	case tMul:
		a, bb := l.prepare(n.kids[0]), l.prepare(n.kids[1])
		b.trapUnless(CondEq, a[1], bb[0], "shape")
		d = [2]Value{a[0], bb[1]}
		l.dims[c] = d
		if l.point {
			return d
		}
		l.mat[c] = l.matmul(n.kids[0], n.kids[1], a[0], a[1], bb[1])
		l.matDone++
		return d
	}
	l.dims[c] = d
	return d
}

// matmul materializes A·B (r×k times k×c). With a 64-bit lane multiply
// (targetLaneOps) every element is a dot product of a row of A and a row
// of the packed transpose Bᵀ, both contiguous, as a reduction loop the
// loop vectorizer maps to an OpVector reduce over `mul x y`; otherwise the
// loop order is i–k–j, so the innermost loop walks rows of B and C
// contiguously.
func (l *tensorLowering) matmul(a, bm int32, r, k, c Value) Value {
	b := l.b
	if slices.ContainsFunc(targetLaneOps(b.target), func(op laneOp) bool { return op.name == "mul" }) && vectorTarget(b.target, b.data.cpu) {
		return l.matmulDot(a, bm, r, k, c)
	}
	out, _ := b.allocMatrix(r, c, true)
	b.countedLoop(r, func(i Value) {
		b.countedLoop(k, func(kk Value) {
			x := l.elem(a, i, kk)
			b.countedLoop(c, func(j Value) {
				idx := b.matrixIndex(i, j, c)
				old, prod, sum := b.newVReg(), b.newVReg(), b.newVReg()
				b.emit(OpLoad, old, out, idx)
				b.emit(OpMul, prod, x, l.elem(bm, kk, j))
				b.emit(OpAdd, sum, old, prod)
				b.emit(OpStore, Value{}, out, idx).C = sum
			})
		})
	})
	return out
}

// matmulDot materializes A·B as dot products over the packed rows of A
// (A itself when it is a matrix in memory) and of Bᵀ.
func (l *tensorLowering) matmulDot(a, bm int32, r, k, c Value) Value {
	b := l.b
	pack := func(rows, cols Value, at func(i, j Value) Value) Value {
		m, _ := b.allocMatrix(rows, cols, false)
		b.countedLoop(rows, func(i Value) {
			b.countedLoop(cols, func(j Value) {
				v := at(i, j)
				b.emit(OpStore, Value{}, m, b.matrixIndex(i, j, cols)).C = v
			})
		})
		return m
	}
	var rowsA Value
	if m, ok := l.mat[l.g.find(a)]; ok {
		rowsA = m
	} else if n := l.node(a); n.op == tLeaf {
		rowsA = l.leaves[n.leaf]
	} else {
		rowsA = pack(r, k, func(i, kk Value) Value { return l.elem(a, i, kk) })
	}
	bt := pack(c, k, func(j, kk Value) Value { return l.elem(bm, kk, j) })
	// row(m, i) is the address of row i of an n-column matrix m.
	row := func(m, i, n Value) Value {
		words, bytes, p := b.newVReg(), b.newVReg(), b.newVReg()
		b.emit(OpMul, words, i, n)
		b.emit(OpShl, bytes, words, immValue(3))
		b.emit(OpAdd, p, m, bytes)
		return p
	}
	out, _ := b.allocMatrix(r, c, false)
	b.countedLoop(r, func(i Value) {
		ra := row(rowsA, i, k)
		b.countedLoop(c, func(j Value) {
			rb := row(bt, j, k)
			dot := b.countedLoopAcc(k, immValue(0), func(kk, acc Value) Value {
				x, y, prod, sum := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
				b.emit(OpLoad, x, ra, kk)
				b.emit(OpLoad, y, rb, kk)
				b.emit(OpMul, prod, x, y)
				b.emit(OpAdd, sum, acc, prod)
				return sum
			})
			b.emit(OpStore, Value{}, out, b.matrixIndex(i, j, c)).C = dot
		})
	})
	return out
}

// elem emits element (i, j) of class c's fused expression.
func (l *tensorLowering) elem(c int32, i, j Value) Value {
	c = l.g.find(c)
	b := l.b
	if m, ok := l.mat[c]; ok {
		v := b.newVReg()
		b.emit(OpLoad, v, m, b.matrixIndex(i, j, l.dims[c][1]))
		return v
	}
	n := l.node(c)
	switch n.op {
	case tLeaf:
		v := b.newVReg()
		b.emit(OpLoad, v, l.leaves[n.leaf], b.matrixIndex(i, j, l.dims[c][1]))
		return v
	case tT:
		return l.elem(n.kids[0], j, i)
	case tScale:
		k := l.leaves[l.node(n.kids[0]).leaf]
		v := b.newVReg()
		b.emit(OpMul, v, k, l.elem(n.kids[1], i, j))
		return v
	case tMul:
		// Only point lowering leaves products unmaterialized: one dot
		// product over the inner dimension.
		a, bm := n.kids[0], n.kids[1]
		return b.countedLoopAcc(l.dims[l.g.find(a)][1], immValue(0), func(kk, acc Value) Value {
			prod, sum := b.newVReg(), b.newVReg()
			b.emit(OpMul, prod, l.elem(a, i, kk), l.elem(bm, kk, j))
			b.emit(OpAdd, sum, acc, prod)
			return sum
		})
	}
	op := OpAdd
	if n.op == tSub {
		op = OpSub
	}
	v := b.newVReg()
	b.emit(op, v, l.elem(n.kids[0], i, j), l.elem(n.kids[1], i, j))
	return v
}

// materializeRoot returns the tree's value: a leaf or product as is, any
// other expression written element by element into a fresh matrix.
func (l *tensorLowering) materializeRoot(c int32) Value {
	if m, ok := l.mat[c]; ok {
		return m
	}
	if n := l.node(c); n.op == tLeaf {
		return l.leaves[n.leaf]
	}
	b := l.b
	d := l.dims[c]
	out, n := b.allocMatrix(d[0], d[1], false)
	if l.flat(c) {
		// Every operand is row-major of the root's shape: one counted
		// loop over the data in the canonical form the loop vectorizer
		// turns into an elementwise OpVector map.
		b.countedLoop(n, func(k Value) {
			v := l.flatElem(c, k)
			b.emit(OpStore, Value{}, out, k).C = v
		})
		l.matDone++
		return out
	}
	b.countedLoop(d[0], func(i Value) {
		b.countedLoop(d[1], func(j Value) {
			v := l.elem(c, i, j)
			b.emit(OpStore, Value{}, out, b.matrixIndex(i, j, d[1])).C = v
		})
	})
	l.matDone++
	return out
}

// flat reports whether class c's fused expression reads its matrices
// without transposition, so element k of the result is the expression over
// element k of each operand.
func (l *tensorLowering) flat(c int32) bool {
	c = l.g.find(c)
	if _, ok := l.mat[c]; ok {
		return true
	}
	switch n := l.node(c); n.op {
	case tLeaf:
		return true
	case tScale:
		return l.flat(n.kids[1])
	case tAdd, tSub:
		return l.flat(n.kids[0]) && l.flat(n.kids[1])
	}
	return false
}

// flatElem emits element k of class c's fused expression (flat).
func (l *tensorLowering) flatElem(c int32, k Value) Value {
	c = l.g.find(c)
	b := l.b
	load := func(m Value) Value {
		v := b.newVReg()
		b.emit(OpLoad, v, m, k)
		return v
	}
	if m, ok := l.mat[c]; ok {
		return load(m)
	}
	n := l.node(c)
	v := b.newVReg()
	switch n.op {
	case tLeaf:
		return load(l.leaves[n.leaf])
	case tScale:
		b.emit(OpMul, v, l.leaves[l.node(n.kids[0]).leaf], l.flatElem(n.kids[1], k))
	case tAdd:
		b.emit(OpAdd, v, l.flatElem(n.kids[0], k), l.flatElem(n.kids[1], k))
	default:
		b.emit(OpSub, v, l.flatElem(n.kids[0], k), l.flatElem(n.kids[1], k))
	}
	return v
}
