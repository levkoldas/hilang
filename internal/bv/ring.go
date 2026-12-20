package bv

import (
	"slices"
	"strconv"
	"strings"
)

// ringLimit caps the monomials of any normal form; ringProductLimit caps
// the monomial pairs one product visits. Both are checked on sizes alone,
// never during map iteration, so a normalization's success is a function
// of its input.
const (
	ringLimit        = 4096
	ringProductLimit = 1 << 16
)

// poly is a polynomial over Z/2^64: monomial → nonzero coefficient. A
// monomial is the sorted, monoSep-joined list of its atom names with
// repetition; the empty key is the constant term.
type poly map[string]uint64

// monoSep separates atom names inside a monomial key.
const monoSep = "\x1f"

// ringNormalizer computes normal forms: atom names come from atom,
// normal forms are memoized by node.
type ringNormalizer struct {
	atom func(*Expr) string
	memo map[*Expr]poly
}

// structuralAtoms names atoms by dense first-appearance ids of their
// structure: subterms with equal operations, immediates and operand
// structure share an atom whether or not the expression shares them as
// one pointer. Each subterm is interned once (bottom-up, memoized by
// pointer), so naming every atom of a tree costs time linear in its size.
func structuralAtoms() func(*Expr) string {
	intern := structuralIDs()
	names := map[int32]string{}
	return func(e *Expr) string {
		id := intern(e)
		name, ok := names[id]
		if !ok {
			name = strconv.Itoa(len(names))
			names[id] = name
		}
		return name
	}
}

// structuralIDs interns subterms by structure: equal operations,
// immediates and operand structure get one id (nil gets -1), memoized by
// pointer, so interning a DAG costs time linear in its size.
func structuralIDs() func(*Expr) int32 {
	type shape struct {
		op      op
		imm     uint64
		varID   int
		a, b, c int32
	}
	ids := map[*Expr]int32{}
	shapes := map[shape]int32{}
	var intern func(e *Expr) int32
	intern = func(e *Expr) int32 {
		if e == nil {
			return -1
		}
		if id, ok := ids[e]; ok {
			return id
		}
		s := shape{op: e.op, imm: e.imm, varID: e.varID, a: intern(e.a), b: intern(e.b), c: intern(e.c)}
		id, ok := shapes[s]
		if !ok {
			id = int32(len(shapes))
			shapes[s] = id
		}
		ids[e] = id
		return id
	}
	return intern
}

// RingKey is a canonical string of e's ring normal form, whose atoms
// (non-ring subterms) are named by atom(e) — callers name them by their own
// equivalence classes. Equal keys ⇔ RingEqual under that atom naming.
// ok is false when the polynomial exceeds ringLimit monomials.
func RingKey(e *Expr, atom func(*Expr) string) (key string, ok bool) {
	if e == nil {
		return "", false
	}
	r := &ringNormalizer{atom: atom, memo: map[*Expr]poly{}}
	p, ok := r.normal(e)
	if !ok {
		return "", false
	}
	monos := make([]string, 0, len(p))
	for m := range p {
		monos = append(monos, m)
	}
	slices.Sort(monos)
	var sb strings.Builder
	for _, m := range monos {
		sb.WriteString(m)
		sb.WriteByte(':')
		sb.WriteString(strconv.FormatUint(p[m], 16))
		sb.WriteByte(';')
	}
	return sb.String(), true
}

// RingEqual decides a ≡ b over Z/2^64 when both are polynomials in their
// non-ring subterms: normal forms of + - * (and shl by a constant = *2^k,
// not = -x-1) as sparse maps monomial→coefficient, other subterms atoms
// keyed by their canonical Encode. Complete for commutative-ring identities
// (Grégoire & Mahboubi, "Proving equalities in a commutative ring done
// right in Coq", TPHOLs 2005). Cost O(|p|·|q|) per product.
func RingEqual(a, b *Expr) bool {
	if a == nil || b == nil {
		return false
	}
	if !ringOp(a.op) && !ringOp(b.op) {
		// Two atoms: their normal forms are equal exactly when they are
		// the same atom.
		var equal map[[2]*Expr]bool
		return sameStructure(a, b, &equal)
	}
	r := &ringNormalizer{atom: structuralAtoms(), memo: map[*Expr]poly{}}
	pa, ok := r.normal(a)
	if !ok {
		return false
	}
	pb, ok := r.normal(b)
	if !ok || len(pa) != len(pb) {
		return false
	}
	for k, v := range pa {
		if pb[k] != v {
			return false
		}
	}
	return true
}

// ringOp reports whether the ring normal form looks inside o rather than
// treating it as an atom.
func ringOp(o op) bool {
	switch o {
	case opConst, opAdd, opSub, opMul, opShl, opNot:
		return true
	}
	return false
}

// sameStructure reports whether a and b are equal trees: the same
// operations, immediates and variables. *equal memoizes the pairs found
// equal (allocated on the first), so shared subterms are compared once.
func sameStructure(a, b *Expr, equal *map[[2]*Expr]bool) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil || a.op != b.op || a.imm != b.imm || a.varID != b.varID {
		return false
	}
	if (*equal)[[2]*Expr{a, b}] {
		return true
	}
	if !sameStructure(a.a, b.a, equal) || !sameStructure(a.b, b.b, equal) || !sameStructure(a.c, b.c, equal) {
		return false
	}
	if *equal == nil {
		*equal = map[[2]*Expr]bool{}
	}
	(*equal)[[2]*Expr{a, b}] = true
	return true
}

func (r *ringNormalizer) normal(e *Expr) (poly, bool) {
	if p, ok := r.memo[e]; ok {
		return p, true
	}
	var p poly
	ok := true
	switch e.op {
	case opConst:
		p = poly{}
		if e.imm != 0 {
			p[""] = e.imm
		}
	case opAdd, opSub, opMul:
		var pa, pb poly
		if pa, ok = r.normal(e.a); !ok {
			return nil, false
		}
		if pb, ok = r.normal(e.b); !ok {
			return nil, false
		}
		switch e.op {
		case opAdd:
			p = addPoly(pa, pb, 1)
		case opSub:
			p = addPoly(pa, pb, ^uint64(0))
		default:
			p, ok = mulPoly(pa, pb)
		}
	case opShl:
		var pa poly
		if pa, ok = r.normal(e.a); !ok {
			return nil, false
		}
		p = scalePoly(pa, uint64(1)<<(e.imm&63))
	case opNot:
		var pa poly
		if pa, ok = r.normal(e.a); !ok {
			return nil, false
		}
		p = addPoly(scalePoly(pa, ^uint64(0)), poly{"": ^uint64(0)}, 1)
	default:
		p = poly{r.atom(e): 1}
	}
	if !ok || len(p) > ringLimit {
		return nil, false
	}
	r.memo[e] = p
	return p, true
}

// addPoly is a + k·b.
func addPoly(a, b poly, k uint64) poly {
	out := make(poly, len(a)+len(b))
	for m, c := range a {
		out[m] = c
	}
	for m, c := range b {
		if v := out[m] + k*c; v != 0 {
			out[m] = v
		} else {
			delete(out, m)
		}
	}
	return out
}

func scalePoly(a poly, k uint64) poly {
	out := make(poly, len(a))
	for m, c := range a {
		if v := c * k; v != 0 {
			out[m] = v
		}
	}
	return out
}

func mulPoly(a, b poly) (poly, bool) {
	if len(a)*len(b) > ringProductLimit {
		return nil, false
	}
	out := poly{}
	for ma, ca := range a {
		for mb, cb := range b {
			m := mulMonomial(ma, mb)
			if v := out[m] + ca*cb; v != 0 {
				out[m] = v
			} else {
				delete(out, m)
			}
		}
	}
	return out, true
}

// mulMonomial merges two sorted atom lists.
func mulMonomial(a, b string) string {
	if a == "" {
		return b
	}
	if b == "" {
		return a
	}
	names := strings.Split(a+monoSep+b, monoSep)
	slices.Sort(names)
	return strings.Join(names, monoSep)
}

// Equivalent proves a ≡ b: ring normal form first (cheap, complete for
// polynomial identities incl. variable×variable products), then the BDD.
func Equivalent(a, b *Expr, limit int) (relation string, ok bool) {
	if RingEqual(a, b) {
		return "ring", true
	}
	if ProveEqual(a, b, limit) {
		return "bdd", true
	}
	return "", false
}

// SignedDivTemplate is the division-free quotient x / d over x = Var(0)
// exactly as the backend emits it: the shift form for |d| a power of two
// (m == 0), else the Granlund–Montgomery multiply-high form with magic
// multiplier m and shift s.
func SignedDivTemplate(d, m int64, s uint64) *Expr {
	x := Var(0)
	abs := uint64(d)
	if d < 0 {
		abs = -abs
	}
	if m == 0 {
		if abs == 1 {
			return x
		}
		bias := Bin("and", Shift("sar", x, 63), Const(abs-1))
		q := Shift("sar", Bin("add", x, bias), s)
		if d < 0 {
			q = Bin("sub", Const(0), q)
		}
		return q
	}
	q := MulHi(x, Const(uint64(m)))
	if d > 0 && m < 0 {
		q = Bin("add", q, x)
	}
	if d < 0 && m > 0 {
		q = Bin("sub", q, x)
	}
	if s > 0 {
		q = Shift("sar", q, s)
	}
	return Bin("sub", q, Shift("sar", q, 63))
}

// SignedModTemplate is the division-free remainder x % d over x = Var(0)
// as the backend emits it.
func SignedModTemplate(d, m int64, s uint64) *Expr {
	x := Var(0)
	abs := uint64(d)
	if d < 0 {
		abs = -abs
	}
	if abs == 1 {
		return Const(0)
	}
	if m == 0 {
		bias := Bin("and", Shift("sar", x, 63), Const(abs-1))
		return Bin("sub", x, Bin("and", Bin("add", x, bias), Const(-abs)))
	}
	return Bin("sub", x, Bin("mul", SignedDivTemplate(d, m, s), Const(uint64(d))))
}

// commutative reports whether op's two operands may be swapped.
func commutative(o op) bool {
	switch o {
	case opAdd, opMul, opAnd, opOr, opXor, opMulHi, opSetEq, opSetNe:
		return true
	}
	return false
}

// SameUpToCommutation reports whether a and b are the same expression up
// to swapping the operands of commutative operations. Pairs are memoized,
// so DAGs cost O(|a|·|b|) at worst.
func SameUpToCommutation(a, b *Expr) bool {
	memo := map[[2]*Expr]bool{}
	var same func(a, b *Expr) bool
	same = func(a, b *Expr) bool {
		if a == b {
			return true
		}
		if a == nil || b == nil || a.op != b.op || a.imm != b.imm || a.varID != b.varID {
			return false
		}
		key := [2]*Expr{a, b}
		if r, ok := memo[key]; ok {
			return r
		}
		memo[key] = false // a cycle cannot occur; this only breaks re-entry
		r := same(a.a, b.a) && same(a.b, b.b) && same(a.c, b.c) ||
			commutative(a.op) && same(a.a, b.b) && same(a.b, b.a)
		memo[key] = r
		return r
	}
	return same(a, b)
}

// DivisionMatches checks a magic-division claim: (d, m, s) satisfies the
// Granlund–Montgomery hypothesis and rhs, over the dividend Var(0), is the
// emitted quotient (or remainder when mod) template — syntactically up to
// commutation, else by a BDD proof capped at limit nodes.
func DivisionMatches(mod bool, d, m int64, s uint64, rhs *Expr, limit int) bool {
	if rhs == nil || !MagicValid(d, m, s) {
		return false
	}
	t := SignedDivTemplate(d, m, s)
	if mod {
		t = SignedModTemplate(d, m, s)
	}
	ct, cr, _ := Canonical(t, rhs)
	return SameUpToCommutation(ct, cr) || ProveEqual(ct, cr, limit)
}
