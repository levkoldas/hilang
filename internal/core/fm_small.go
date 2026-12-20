package core

import (
	"math"
	"math/big"
	"math/bits"
	"slices"
	"sort"
	"sync"
)

// fmSmall is fmProject over fixed-width rows: the same eliminations,
// cuts, duplicate removal and budget, on dense int64 coefficient vectors
// and 128-bit constants (which hold the Int range bounds and their
// combinations) instead of maps of big integers. A number that leaves
// its width — or a coefficient of zero kept in a row, which fmProject
// counts as an atom — makes it give up
// (ok false), and the caller runs fmProject, which then computes the same
// rows: every operation here is exact where it succeeds. Derived rows are
// materialized as irows (with their combinations) only when they become
// a contradiction a refutation is built from.
type fmSmall struct {
	names []string
	n     int // atoms
	// stride is the words of a row: its n coefficients, then its
	// constant's high and low words (i128).
	stride int
	vals   []int64 // the rows' words
	rows   []fmsRow
	// base is the number of rows of the case (rows[:base]), cur and next
	// the rows of an elimination round.
	base     int
	cur      []int32
	bufs     [2][]int32
	pos, neg []int32 // an elimination's candidates
	count    []int   // the positive and negative rows of each atom
	// seen indexes the rows by content: hash → first row, chained by next.
	seen map[uint64]int32
}

type fmsRow struct {
	nnz  int32
	next int32 // the next row with the same hash, or -1
	hash uint64
	// src is the row of the case a base row was loaded from; tight
	// records that its cut differs from it (a new irow).
	src   *irow
	tight bool
	// unindexed is a derived contradiction, not in seen.
	unindexed bool
	from      [2]int32
	w         [2]int64
	mat       *irow
}

var fmSmalls = sync.Pool{New: func() any { return new(fmSmall) }}

func (f *fmSmall) release() {
	if cap(f.vals) > 1<<16 || cap(f.rows) > 4*intRowBudget {
		return
	}
	clear(f.rows) // drop the rows' irows
	f.rows = f.rows[:0]
	fmSmalls.Put(f)
}

func (f *fmSmall) words(i int32) []int64 {
	o := int(i) * f.stride
	return f.vals[o : o+f.stride]
}

// constant is the constant of the row with words v.
func (f *fmSmall) constant(v []int64) i128 { return i128{v[f.n], uint64(v[f.n+1])} }

func (f *fmSmall) setConstant(v []int64, c i128) { v[f.n], v[f.n+1] = c.hi, int64(c.lo) }

func fmHash(v []int64) uint64 {
	h := uint64(14695981039346656037)
	for _, x := range v {
		h ^= uint64(x)
		h *= 1099511628211
		h ^= h >> 29
	}
	return h
}

// add records the row whose words were appended last unless an equal row
// exists; it reports whether the row is new.
func (f *fmSmall) add(r fmsRow) (int32, bool) {
	i := int32(len(f.rows))
	v := f.words(i)
	h := fmHash(v)
	head, ok := f.seen[h]
	for j := head; ok && j >= 0; j = f.rows[j].next {
		if slices.Equal(f.words(j), v) {
			f.vals = f.vals[:len(f.vals)-f.stride]
			return j, false
		}
	}
	r.hash, r.next = h, -1
	if ok {
		r.next = head
	}
	f.seen[h] = i
	f.rows = append(f.rows, r)
	return i, true
}

// tightenTail applies tighten to the row whose words were appended last:
// the coefficients divided by their gcd, the constant rounded up. It
// reports the number of nonzero coefficients, whether it divided, and
// false when a coefficient is MinInt64.
func (f *fmSmall) tightenTail() (nnz int32, divided, ok bool) {
	v := f.vals[len(f.vals)-f.stride:]
	var g int64
	for _, x := range v[:f.n] {
		if x == 0 {
			continue
		}
		if x == math.MinInt64 {
			return 0, false, false
		}
		nnz++
		g = gcd64(g, x)
	}
	if g <= 1 {
		return nnz, false, true
	}
	for k := range v[:f.n] {
		v[k] /= g
	}
	f.setConstant(v, f.constant(v).ceilDiv(g))
	return nnz, true, true
}

// loadFMSmall loads the rows of a case: each cut, contradictions and
// atomless rows checked, duplicates removed, as fmProject does before
// eliminating. contra is a contradictory row of the case.
func loadFMSmall(base []*irow) (f *fmSmall, contra *irow, ok bool) {
	f = fmSmalls.Get().(*fmSmall)
	f.names = f.names[:0]
	for _, r := range base {
		for k, v := range r.coef {
			if v.Sign() == 0 || !v.IsInt64() {
				f.release()
				return nil, nil, false
			}
			f.names = append(f.names, k)
		}
		if r.c.BitLen() > 126 {
			f.release()
			return nil, nil, false
		}
	}
	sort.Strings(f.names)
	f.names = slices.Compact(f.names)
	f.n = len(f.names)
	f.stride = f.n + 2
	f.vals, f.rows, f.cur = f.vals[:0], f.rows[:0], f.cur[:0]
	if f.seen == nil {
		f.seen = map[uint64]int32{}
	}
	clear(f.seen)
	for _, r := range base {
		o := len(f.vals)
		f.vals = append(f.vals, make([]int64, f.stride)...)
		for k, v := range r.coef {
			i, _ := slices.BinarySearch(f.names, k)
			f.vals[o+i] = v.Int64()
		}
		f.setConstant(f.vals[o:], i128FromBig(r.c))
		nnz, divided, fits := f.tightenTail()
		if !fits {
			f.release()
			return nil, nil, false
		}
		if nnz == 0 {
			// No atom: a row the cut leaves as it is.
			f.vals = f.vals[:o]
			if r.contradiction() {
				f.release()
				return nil, r, true
			}
			continue
		}
		if i, fresh := f.add(fmsRow{nnz: nnz, src: r, tight: divided, from: [2]int32{-1, -1}}); fresh {
			f.cur = append(f.cur, i)
		}
	}
	f.base = len(f.rows)
	return f, nil, true
}

// eliminate eliminates every atom but keep from the case loaded, as
// fmProject does: it returns a contradiction derived, or the rows left
// (indices into f.rows, valid until the next eliminate), or exceeded
// when the rows outgrew intRowBudget. ok is false when a number left
// int64.
func (f *fmSmall) eliminate(keep string) (contra *irow, left []int32, exceeded, ok bool) {
	// Forget the rows an earlier elimination derived.
	for i := len(f.rows) - 1; i >= f.base; i-- {
		if r := &f.rows[i]; !r.unindexed {
			if r.next >= 0 {
				f.seen[r.hash] = r.next
			} else {
				delete(f.seen, r.hash)
			}
		}
	}
	f.rows = f.rows[:f.base]
	f.vals = f.vals[:f.base*f.stride]
	keepAt := -1
	if i, found := slices.BinarySearch(f.names, keep); found {
		keepAt = i
	}
	if cap(f.count) < 2*f.n {
		f.count = make([]int, 2*f.n)
	}
	count := f.count[:2*f.n]
	rows := append(f.bufs[0][:0], f.cur...)
	next := f.bufs[1][:0]
	defer func() { f.bufs[0], f.bufs[1] = rows[:0], next[:0] }()
	for {
		clear(count)
		atoms := false
		for _, r := range rows {
			for k, x := range f.words(r)[:f.n] {
				if x == 0 || k == keepAt {
					continue
				}
				atoms = true
				if x > 0 {
					count[2*k]++
				} else {
					count[2*k+1]++
				}
			}
		}
		if !atoms {
			return nil, rows, false, true
		}
		x, best := -1, -1
		for k := range f.n {
			p, q := count[2*k], count[2*k+1]
			if p+q == 0 {
				continue
			}
			if prod := p * q; best < 0 || prod < best {
				x, best = k, prod
			}
		}
		pos, neg := f.pos[:0], f.neg[:0]
		next = next[:0]
		for _, r := range rows {
			switch v := f.words(r)[x]; {
			case v == 0:
				next = append(next, r)
			case v > 0:
				pos = append(pos, r)
			default:
				neg = append(neg, r)
			}
		}
		f.pos, f.neg = pos, neg
		for _, p := range pos {
			for _, q := range neg {
				a, b := f.words(p)[x], f.words(q)[x]
				if b == math.MinInt64 {
					return nil, nil, false, false
				}
				b = -b
				g := gcd64(a, b)
				wa, wb := b/g, a/g
				o := len(f.vals)
				f.vals = append(f.vals, make([]int64, f.stride)...)
				vp, vq, out := f.words(p), f.words(q), f.vals[o:]
				for k := range f.n {
					s, fits := mulAdd(vp[k], wa, vq[k], wb)
					if !fits {
						return nil, nil, false, false
					}
					out[k] = s
				}
				cp, fits := f.constant(vp).mul(wa)
				if fits {
					var cq i128
					if cq, fits = f.constant(vq).mul(wb); fits {
						cp, fits = cp.add(cq)
					}
				}
				if !fits {
					return nil, nil, false, false
				}
				f.setConstant(out, cp)
				nnz, _, fits := f.tightenTail()
				if !fits {
					return nil, nil, false, false
				}
				derived := fmsRow{nnz: nnz, from: [2]int32{p, q}, w: [2]int64{wa, wb}}
				if nnz == 0 {
					if f.constant(f.vals[o:]).sign() > 0 {
						derived.unindexed = true
						f.rows = append(f.rows, derived)
						return f.materialize(int32(len(f.rows) - 1)), nil, false, true
					}
					f.vals = f.vals[:o]
					continue
				}
				if i, fresh := f.add(derived); fresh {
					next = append(next, i)
				}
				if len(next) > intRowBudget {
					return nil, nil, true, true
				}
			}
		}
		rows, next = next, rows
	}
}

// mulAdd is a·x + b·y, and whether it fits in int64.
func mulAdd(a, x, b, y int64) (int64, bool) {
	if mulOverflows(a, x) || mulOverflows(b, y) {
		return 0, false
	}
	s, t := a*x, b*y
	r := s + t
	if (s >= 0) == (t >= 0) && (r >= 0) != (s >= 0) {
		return 0, false
	}
	return r, true
}

// materialize is row i as an irow: a row of the case itself, its cut, or
// the cut of its combination, each materialized once.
func (f *fmSmall) materialize(i int32) *irow {
	if m := f.rows[i].mat; m != nil {
		return m
	}
	r := f.rows[i]
	if r.src != nil && !r.tight {
		f.rows[i].mat = r.src
		return r.src
	}
	v := f.words(i)
	out := &irow{coef: make(map[string]*big.Int, r.nnz), c: f.constant(v).big()}
	for k, x := range v[:f.n] {
		if x != 0 {
			out.coef[f.names[k]] = big.NewInt(x)
		}
	}
	if r.src != nil {
		out.from = []ipar{{r.src, 1}}
	} else {
		out.from = []ipar{{f.materialize(r.from[0]), r.w[0]}, {f.materialize(r.from[1]), r.w[1]}}
	}
	f.rows[i].mat = out
	return out
}

// i128 is a two's-complement 128-bit integer whose magnitude stays below
// 2^127 (every operation that would leave that range reports it).
type i128 struct {
	hi int64
	lo uint64
}

func i128FromBig(b *big.Int) i128 {
	m := new(big.Int).Abs(b)
	r := i128{hi: int64(new(big.Int).Rsh(m, 64).Uint64()), lo: m.Uint64()}
	if b.Sign() < 0 {
		return r.neg()
	}
	return r
}

func (a i128) big() *big.Int {
	m := a
	if a.hi < 0 {
		m = a.neg()
	}
	b := new(big.Int).SetUint64(uint64(m.hi))
	b.Lsh(b, 64).Or(b, new(big.Int).SetUint64(m.lo))
	if a.hi < 0 {
		b.Neg(b)
	}
	return b
}

func (a i128) sign() int {
	switch {
	case a.hi < 0:
		return -1
	case a.hi == 0 && a.lo == 0:
		return 0
	}
	return 1
}

func (a i128) neg() i128 {
	lo := ^a.lo + 1
	hi := ^a.hi
	if lo == 0 {
		hi++
	}
	return i128{hi, lo}
}

// abs is the magnitude of a, which is below 2^127.
func (a i128) abs() (hi, lo uint64) {
	if a.hi < 0 {
		a = a.neg()
	}
	return uint64(a.hi), a.lo
}

// signed is the magnitude hi:lo with the sign of negative, and whether
// the magnitude is below 2^127.
func signed(hi, lo uint64, negative bool) (i128, bool) {
	if hi >= 1<<63 {
		return i128{}, false
	}
	r := i128{int64(hi), lo}
	if negative {
		r = r.neg()
	}
	return r, true
}

// mul is a·w, and whether it fits.
func (a i128) mul(w int64) (i128, bool) {
	ah, al := a.abs()
	uw := uint64(w)
	if w < 0 {
		uw = -uw
	}
	carry, lo := bits.Mul64(al, uw)
	over, mid := bits.Mul64(ah, uw)
	hi, c := bits.Add64(mid, carry, 0)
	if over != 0 || c != 0 {
		return i128{}, false
	}
	return signed(hi, lo, (a.hi < 0) != (w < 0) && (hi|lo) != 0)
}

// add is a+b, and whether it fits.
func (a i128) add(b i128) (i128, bool) {
	lo, c := bits.Add64(a.lo, b.lo, 0)
	hi := a.hi + b.hi + int64(c)
	// Both operands lie in (−2^127, 2^127), so the true sum lies in
	// (−2^128, 2^128) and its 129-bit sign is recoverable: the sum
	// overflowed when the operands share a sign the result lacks.
	if (a.hi >= 0) == (b.hi >= 0) && (hi >= 0) != (a.hi >= 0) {
		return i128{}, false
	}
	r := i128{hi, lo}
	if hi == math.MinInt64 && lo == 0 {
		return i128{}, false // −2^127: no magnitude below 2^127
	}
	return r, true
}

// ceilDiv is ⌈a/g⌉ for g > 1.
func (a i128) ceilDiv(g int64) i128 {
	ah, al := a.abs()
	ug := uint64(g)
	qh, r := ah/ug, ah%ug
	ql, r := bits.Div64(r, al, ug)
	if a.hi < 0 {
		// ⌈−m/g⌉ = −⌊m/g⌋.
		q, _ := signed(qh, ql, true)
		return q
	}
	if r != 0 {
		var c uint64
		ql, c = bits.Add64(ql, 1, 0)
		qh += c
	}
	q, _ := signed(qh, ql, false)
	return q
}
