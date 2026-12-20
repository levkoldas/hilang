package bv

// Word-level abstraction of the products a BDD cannot represent. The BDD
// of a product of two non-constant words, and of the high word of any
// product, grows exponentially with the word size (Bryant 1991), so a
// claim containing one usually exhausts its node budget. Most claims over
// such a product hold whatever its value is: the rewrite works on the
// bits around it. ProveEqual therefore first proves the claim with every
// outermost product replaced by a fresh variable, structurally equal
// products by the same one. That proof is sound — an identity for every
// value of the variable holds in particular for the product's value — and
// small. When it fails, counterexamples of it are evaluated on the original
// sides: a difference refutes the claim at once; otherwise they
// may exist only for values the product cannot take, and the
// claim is decided by the BDD of the products themselves.

// opaque reports whether e's BDD is exponential in its operands' bits.
func opaque(e *Expr) bool {
	return e.op == opMulHi || e.op == opMul && e.a.op != opConst && e.b.op != opConst
}

// abstractOpaque replaces every outermost opaque subterm of a and b by a
// variable numbered from next, structurally equal subterms by the same
// variable. It returns the number of variables introduced; with none, the
// results are a and b themselves.
func abstractOpaque(a, b *Expr, next int) (*Expr, *Expr, int) {
	var atom func(*Expr) string
	vars := map[string]*Expr{}
	done := map[*Expr]*Expr{}
	var walk func(e *Expr) *Expr
	walk = func(e *Expr) *Expr {
		if e == nil || e.op == opConst || e.op == opVar {
			return e
		}
		if r, ok := done[e]; ok {
			return r
		}
		r := e
		if opaque(e) {
			if atom == nil {
				atom = structuralAtoms()
			}
			k := atom(e)
			if r = vars[k]; r == nil {
				r = Var(next + len(vars))
				vars[k] = r
			}
		} else if ra, rb, rc := walk(e.a), walk(e.b), walk(e.c); ra != e.a || rb != e.b || rc != e.c {
			c := *e
			c.a, c.b, c.c = ra, rb, rc
			r = &c
		}
		done[e] = r
		return r
	}
	ra, rb := walk(a), walk(b)
	return ra, rb, len(vars)
}

// abstractShared replaces, on each side, every outermost operation that
// also occurs (structurally) in the other side by a variable numbered from
// next, structurally equal subterms by the same variable. A claim between
// the results holds for every value of those variables, so in particular
// for the subterms' own values: it is a substitution instance away from
// the original claim. Rewrites usually relate their sides through such
// shared operands (x − y = 0 ⇔ x = y), whose own BDDs (products, quotient
// templates) may be far larger than the identity. It returns the number of
// variables introduced; with none, the results are a and b themselves.
func abstractShared(a, b *Expr, next int) (*Expr, *Expr, int) {
	id := structuralIDs()
	occurs := func(root *Expr) map[int32]bool {
		set := map[int32]bool{}
		seen := map[*Expr]bool{}
		var mark func(*Expr)
		mark = func(e *Expr) {
			if e == nil || e.op == opConst || e.op == opVar || seen[e] {
				return
			}
			seen[e] = true
			set[id(e)] = true
			mark(e.a)
			mark(e.b)
			mark(e.c)
		}
		mark(root)
		return set
	}
	inA, inB := occurs(a), occurs(b)
	vars := map[int32]*Expr{}
	abstract := func(root *Expr, other map[int32]bool) *Expr {
		done := map[*Expr]*Expr{}
		var walk func(*Expr) *Expr
		walk = func(e *Expr) *Expr {
			if e == nil || e.op == opConst || e.op == opVar {
				return e
			}
			if r, ok := done[e]; ok {
				return r
			}
			r := e
			if k := id(e); other[k] {
				if r = vars[k]; r == nil {
					r = Var(next + len(vars))
					vars[k] = r
				}
			} else if ra, rb, rc := walk(e.a), walk(e.b), walk(e.c); ra != e.a || rb != e.b || rc != e.c {
				c := *e
				c.a, c.b, c.c = ra, rb, rc
				r = &c
			}
			done[e] = r
			return r
		}
		return walk(root)
	}
	ra, rb := abstract(a, inB), abstract(b, inA)
	return ra, rb, len(vars)
}

// witnessCount is how many counterexamples of an abstract proof are
// evaluated on the original sides before the products' own BDD is built.
const witnessCount = 32

// witnesses returns witnessCount assignments of the variables 0…n-1
// under which BDD node x (not the constant false) is true, each a path to
// the true terminal with the bits off the path filled in: the first
// prefers low edges over zero bits, the second high edges over one bits,
// the rest choose edges and fill bits from a fixed pseudo-random stream
// (splitmix64), so the witnesses are a function of x alone.
func (d *bdd) witnesses(x, n int) [][]uint64 {
	out := make([][]uint64, 0, witnessCount)
	state := uint64(0x9e3779b97f4a7c15)
	random := func() uint64 {
		state += 0x9e3779b97f4a7c15
		z := state
		z = (z ^ z>>30) * 0xbf58476d1ce4e5b9
		z = (z ^ z>>27) * 0x94d049bb133111eb
		return z ^ z>>31
	}
	for k := range witnessCount {
		in := make([]uint64, n)
		for i := range in {
			switch k {
			case 0:
			case 1:
				in[i] = ^uint64(0)
			default:
				in[i] = random()
			}
		}
		for id := x; id >= 2; {
			nd := &d.nodes[id]
			high := nd.lo == 0
			if nd.hi != 0 && !high {
				switch k {
				case 0:
				case 1:
					high = true
				default:
					high = random()&1 == 1
				}
			}
			next, value := nd.lo, uint64(0)
			if high {
				next, value = nd.hi, 1
			}
			bit, v := uint(nd.variable/d.stride), nd.variable%d.stride
			in[v] = in[v]&^(1<<bit) | value<<bit
			id = next
		}
		out = append(out, in)
	}
	return out
}

// evalShared is Eval memoized by node, linear in the size of a DAG.
func evalShared(e *Expr, inputs []uint64, memo map[*Expr]uint64) uint64 {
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
	}
	if v, ok := memo[e]; ok {
		return v
	}
	n := *e
	n.a, n.b, n.c = constOf(e.a, inputs, memo), constOf(e.b, inputs, memo), constOf(e.c, inputs, memo)
	v := Eval(&n, nil)
	memo[e] = v
	return v
}

// constOf is operand e of a node evaluated to a constant (nil stays nil).
func constOf(e *Expr, inputs []uint64, memo map[*Expr]uint64) *Expr {
	if e == nil {
		return nil
	}
	return Const(evalShared(e, inputs, memo))
}
