package vg

import (
	"encoding/binary"
	"slices"
)

// Value ranges: a 0/1 class built by and, or and negation from
// comparisons of one value x, offset by constants (x + c, x ⊕ 2⁶³ =
// x + 2⁶³), with constants denotes x ∈ S for a set S of 64-bit values, a
// union of intervals. Two such classes over the same x with the same S
// are equal, whatever comparisons built them: a chain of equality tests
// against the cases of a switch and the range check that replaces two of
// them (x = 0 ∨ x = 1 against x <u 2), or the two bounds checked one
// after the other (conditional compares) against the subtraction and
// unsigned bound of the range check. The rules that need a test of a set
// build its canonical form (rangeTest).
//
// A choice pair whose condition pins x to a few values splits into one
// pair per value, x replaced by that value in the pair's value (it is
// that value wherever the condition holds): a choice between two cases
// of a switch meets the merged case that returns x itself.

// interval is the values lo ≤ v ≤ hi (unsigned).
type interval struct{ lo, hi uint64 }

// valueSet is a set of 64-bit values: sorted, disjoint, non-adjacent
// intervals.
type valueSet []interval

// rangeIntervals bounds the intervals of one set, rangeSplit the values
// a choice pair splits into, and rangeSubstitution the nodes one
// substitution adds.
const (
	rangeIntervals    = 8
	rangeSplit        = 4
	rangeSubstitution = 64
)

func fullSet() valueSet { return valueSet{{0, ^uint64(0)}} }

// complement is the values s does not hold.
func (s valueSet) complement() valueSet {
	var out valueSet
	next := uint64(0)
	for _, iv := range s {
		if iv.lo > next {
			out = append(out, interval{next, iv.lo - 1})
		}
		if iv.hi == ^uint64(0) {
			return out
		}
		next = iv.hi + 1
	}
	return append(out, interval{next, ^uint64(0)})
}

// intersect is the values both s and t hold.
func (s valueSet) intersect(t valueSet) valueSet {
	var out valueSet
	i, j := 0, 0
	for i < len(s) && j < len(t) {
		lo, hi := max(s[i].lo, t[j].lo), min(s[i].hi, t[j].hi)
		if lo <= hi {
			out = append(out, interval{lo, hi})
		}
		if s[i].hi < t[j].hi {
			i++
		} else {
			j++
		}
	}
	return out
}

// union is the values s or t holds.
func (s valueSet) union(t valueSet) valueSet {
	return s.complement().intersect(t.complement()).complement()
}

// shift is {v + c : v ∈ s} (modulo 2⁶⁴).
func (s valueSet) shift(c uint64) valueSet {
	if c == 0 {
		return s
	}
	var parts valueSet
	for _, iv := range s {
		lo, hi := iv.lo+c, iv.hi+c
		if lo <= hi {
			parts = append(parts, interval{lo, hi})
		} else {
			parts = append(parts, interval{0, hi}, interval{lo, ^uint64(0)})
		}
	}
	slices.SortFunc(parts, func(a, b interval) int {
		if a.lo < b.lo {
			return -1
		}
		if a.lo > b.lo {
			return 1
		}
		return 0
	})
	var out valueSet
	for _, iv := range parts {
		if n := len(out); n > 0 && out[n-1].hi != ^uint64(0) && iv.lo <= out[n-1].hi+1 {
			out[n-1].hi = max(out[n-1].hi, iv.hi)
			continue
		}
		out = append(out, iv)
	}
	return out
}

// values lists the values of s when it holds at most limit of them.
func (s valueSet) values(limit int) ([]uint64, bool) {
	var out []uint64
	for _, iv := range s {
		if iv.hi-iv.lo >= uint64(limit) {
			return nil, false
		}
		for v := iv.lo; ; v++ {
			if len(out) == limit {
				return nil, false
			}
			out = append(out, v)
			if v == iv.hi {
				break
			}
		}
	}
	return out, true
}

// cyclic lists s as intervals of the cyclic order: a set holding 0 and
// 2⁶⁴ − 1 (and some value between) lists the two ends as one interval
// lo..hi with lo > hi, wrapping past 2⁶⁴ − 1.
func (s valueSet) cyclic() []interval {
	out := slices.Clone([]interval(s))
	if n := len(out); n > 1 && out[0].lo == 0 && out[n-1].hi == ^uint64(0) {
		out[0].lo = out[n-1].lo
		out = out[:n-1]
	}
	return out
}

// rangeFact is x ∈ set for a class: atom is x's class root.
type rangeFact struct {
	atom int32
	set  valueSet
	ok   bool
}

// rangeWork is one round's range memos, by class root.
type rangeWork struct {
	facts    map[int32]rangeFact
	visiting map[int32]bool
	offsets  map[int32]offsetAtom
}

// offsetAtom is a class as atom + off.
type offsetAtom struct {
	atom int32
	off  uint64
}

const signBit = uint64(1) << 63

// offsetOf writes class y as x + c, following the first member of each
// class adding a constant (x + c, c + x, x − c, x ⊕ 2⁶³) to a class
// without one. A cycle of such members (x = (x − c) + c) ends at its
// least class, so every class of the cycle names the same atom.
func (p *prover) offsetOf(y int32, w *rangeWork) offsetAtom {
	y = p.find(y)
	if a, ok := w.offsets[y]; ok {
		return a
	}
	type step struct {
		class int32
		off   uint64 // y = class + off
	}
	var path []step
	at, off := y, uint64(0)
	for {
		if a, ok := w.offsets[at]; ok {
			off += a.off
			at = a.atom
			break
		}
		if k := slices.IndexFunc(path, func(s step) bool { return s.class == at }); k >= 0 {
			// The cycle path[k:] returns to at: its least class is the
			// atom, and each class of it is the atom plus its offset.
			least := k
			for j := k; j < len(path); j++ {
				if path[j].class < path[least].class {
					least = j
				}
			}
			at, off = path[least].class, path[least].off
			break
		}
		path = append(path, step{at, off})
		next, c, found := p.constAddend(at)
		if !found {
			break
		}
		at, off = p.find(next), off+c
	}
	// y = at + off and y = s.class + s.off, so s.class = at + (off −
	// s.off).
	for _, s := range path {
		w.offsets[s.class] = offsetAtom{at, off - s.off}
	}
	return w.offsets[y]
}

// constAddend returns x and c when class root holds x + c with c a
// constant (its first such member in node order).
func (p *prover) constAddend(root int32) (int32, uint64, bool) {
	for link := p.classes.first(root); link != 0; link = p.classes.next[link-1] {
		nd := &p.nodes[link-1]
		if len(nd.Kids) != 2 {
			continue
		}
		a, b := nd.Kids[0], nd.Kids[1]
		switch nd.Op {
		case "add":
			if v, ok := p.constOfClass(b); ok {
				return a, v, true
			}
			if v, ok := p.constOfClass(a); ok {
				return b, v, true
			}
		case "sub":
			if v, ok := p.constOfClass(b); ok {
				return a, -v, true
			}
		case "xor":
			if v, ok := p.constOfClass(b); ok && v == signBit {
				return a, signBit, true
			}
			if v, ok := p.constOfClass(a); ok && v == signBit {
				return b, signBit, true
			}
		}
	}
	return 0, 0, false
}

// below is {v : v <s k} and above {v : k <s v}, signed.
func below(k uint64) valueSet {
	if k == signBit {
		return nil
	}
	return valueSet{{0, k + signBit - 1}}.shift(signBit)
}

func above(k uint64) valueSet {
	if k == signBit-1 {
		return nil
	}
	return valueSet{{k + signBit + 1, ^uint64(0)}}.shift(signBit)
}

// rangeOf decides class c as x ∈ S through its first member that is a
// comparison of x + d with a constant, a negation, conjunction or
// disjunction of such classes over the same x, or a choice among them
// (rangeOfGamma).
func (p *prover) rangeOf(c int32, r *gammaRules, w *rangeWork) rangeFact {
	c = p.find(c)
	if f, ok := w.facts[c]; ok {
		return f
	}
	if w.visiting[c] || !r.isBool(c) {
		return rangeFact{}
	}
	w.visiting[c] = true
	var f rangeFact
	for link := p.classes.first(c); link != 0 && !f.ok; link = p.classes.next[link-1] {
		f = p.rangeOfNode(&p.nodes[link-1], r, w)
	}
	delete(w.visiting, c)
	w.facts[c] = f
	return f
}

// rangeOfNode decides one member as rangeOf does.
func (p *prover) rangeOfNode(nd *Node, r *gammaRules, w *rangeWork) rangeFact {
	if nd.Op == "gamma" && len(nd.Kids) == 3 && nd.Text == "" {
		return p.rangeOfGamma(nd, r, w)
	}
	if len(nd.Kids) != 2 {
		return rangeFact{}
	}
	a, b := nd.Kids[0], nd.Kids[1]
	ka, constA := p.constOfClass(a)
	kb, constB := p.constOfClass(b)
	// compare is x ∈ S for y (= x + d) ∈ s.
	compare := func(y int32, s valueSet) rangeFact {
		at := p.offsetOf(y, w)
		return rangeFact{atom: at.atom, set: s.shift(-at.off), ok: true}
	}
	negate := func(f rangeFact) rangeFact {
		f.set = f.set.complement()
		return f
	}
	switch nd.Op {
	case "and", "or":
		if !r.isBool(a) || !r.isBool(b) {
			return rangeFact{}
		}
		fa, fb := p.rangeOf(a, r, w), p.rangeOf(b, r, w)
		if !fa.ok || !fb.ok || fa.atom != fb.atom {
			return rangeFact{}
		}
		s := fa.set.intersect(fb.set)
		if nd.Op == "or" {
			s = fa.set.union(fb.set)
		}
		if len(s) > rangeIntervals {
			return rangeFact{}
		}
		return rangeFact{atom: fa.atom, set: s, ok: true}
	case "xor":
		if constB && kb == 1 && r.isBool(a) {
			if f := p.rangeOf(a, r, w); f.ok {
				return negate(f)
			}
		}
		return rangeFact{}
	case "seteq", "setne":
		var f rangeFact
		switch {
		case constA && constB:
			return rangeFact{}
		case constB && kb <= 1 && r.isBool(a):
			if f = p.rangeOf(a, r, w); f.ok && kb == 0 {
				f = negate(f)
			}
		case constA && ka <= 1 && r.isBool(b):
			if f = p.rangeOf(b, r, w); f.ok && ka == 0 {
				f = negate(f)
			}
		}
		if !f.ok {
			switch {
			case constB:
				f = compare(a, valueSet{{kb, kb}})
			case constA:
				f = compare(b, valueSet{{ka, ka}})
			default:
				return rangeFact{}
			}
		}
		if nd.Op == "setne" {
			f = negate(f)
		}
		return f
	case "setlt", "setge", "setgt", "setle":
		// a < b, ¬(a < b), b < a, ¬(b < a).
		lt := nd.Op == "setlt" || nd.Op == "setge"
		if !lt {
			a, b, ka, kb, constA, constB = b, a, kb, ka, constB, constA
		}
		var f rangeFact
		switch {
		case constA == constB:
			return rangeFact{}
		case constB:
			f = compare(a, below(kb))
		default:
			f = compare(b, above(ka))
		}
		if nd.Op == "setge" || nd.Op == "setle" {
			f = negate(f)
		}
		return f
	}
	return rangeFact{}
}

// rangeOfGamma decides a choice gamma(c, t, f) between 0/1 values as
// x ∈ (C ∩ T) ∪ (¬C ∩ F) when c is x ∈ C and t and f are x ∈ T and x ∈
// F or the constants 0 (∅) and 1 (every x): a character class tested by
// a chain of branches (whitespace, digits) is the set of its members.
func (p *prover) rangeOfGamma(nd *Node, r *gammaRules, w *rangeWork) rangeFact {
	c, t, f := nd.Kids[0], nd.Kids[1], nd.Kids[2]
	if !r.isBool(c) || !r.isBool(t) || !r.isBool(f) {
		return rangeFact{}
	}
	fc := p.rangeOf(c, r, w)
	if !fc.ok {
		return rangeFact{}
	}
	arm := func(x int32) (valueSet, bool) {
		if v, ok := p.constOfClass(x); ok {
			if v == 0 {
				return nil, true
			}
			return fullSet(), true
		}
		fx := p.rangeOf(x, r, w)
		return fx.set, fx.ok && fx.atom == fc.atom
	}
	ts, ok := arm(t)
	if !ok {
		return rangeFact{}
	}
	fs, ok := arm(f)
	if !ok {
		return rangeFact{}
	}
	s := fc.set.intersect(ts).union(fc.set.complement().intersect(fs))
	if len(s) > rangeIntervals {
		return rangeFact{}
	}
	return rangeFact{atom: fc.atom, set: s, ok: true}
}

// rangeTest adds the canonical test x ∈ s: 0 or 1 for the empty and the
// full set; else the disjunction (in cyclic order) of one test per
// cyclic interval lo..hi — x = lo for one value, x <u hi + 1 from 0,
// x <s hi + 1 from the least signed value, hi <u … to the greatest
// unsigned, lo − 1 <s x to the greatest signed, (x − lo) <u (hi − lo +
// 1) otherwise — or the negation of the complement's test when that has
// fewer intervals.
func (p *prover) rangeTest(x int32, s valueSet) (int32, bool) {
	switch {
	case len(s) == 0:
		return p.addNode("const", 0, "", nil)
	case len(s) == 1 && s[0] == interval{0, ^uint64(0)}:
		return p.addNode("const", 1, "", nil)
	}
	ivs, other := s.cyclic(), s.complement().cyclic()
	if len(other) < len(ivs) {
		t, ok := p.rangeTest(x, s.complement())
		if !ok {
			return 0, false
		}
		return p.addNode("xor", 0, "", []int32{t, p.konstNode(1)})
	}
	unsigned := func(v int32) (int32, bool) { return p.addNode("xor", 0, "", []int32{v, p.konstNode(signBit)}) }
	acc := int32(-1)
	for _, iv := range ivs {
		var t int32
		ok := true
		switch width := iv.hi - iv.lo + 1; {
		case width == 1:
			t, ok = p.addNode("seteq", 0, "", []int32{x, p.konstNode(iv.lo)})
		case iv.lo == 0:
			var u int32
			if u, ok = unsigned(x); ok {
				t, ok = p.addNode("setlt", 0, "", []int32{u, p.konstNode((iv.hi + 1) ^ signBit)})
			}
		case iv.lo == signBit:
			t, ok = p.addNode("setlt", 0, "", []int32{x, p.konstNode(iv.hi + 1)})
		case iv.hi == ^uint64(0):
			var u int32
			if u, ok = unsigned(x); ok {
				t, ok = p.addNode("setlt", 0, "", []int32{p.konstNode((iv.lo - 1) ^ signBit), u})
			}
		case iv.hi == signBit-1:
			t, ok = p.addNode("setlt", 0, "", []int32{p.konstNode(iv.lo - 1), x})
		default:
			var d, u int32
			if d, ok = p.addNode("add", 0, "", []int32{x, p.konstNode(-iv.lo)}); ok {
				if u, ok = unsigned(d); ok {
					t, ok = p.addNode("setlt", 0, "", []int32{u, p.konstNode(width ^ signBit)})
				}
			}
		}
		if !ok {
			return 0, false
		}
		if acc < 0 {
			acc = t
		} else if acc, ok = p.addNode("or", 0, "", []int32{acc, t}); !ok {
			return 0, false
		}
	}
	return acc, true
}

// reset starts a round's range memos.
func (w *rangeWork) reset() {
	if w.facts == nil {
		w.facts, w.visiting, w.offsets = map[int32]rangeFact{}, map[int32]bool{}, map[int32]offsetAtom{}
	}
	clear(w.facts)
	clear(w.visiting)
	clear(w.offsets)
}

// ranges unions the 0/1 comparison, negation, conjunction and
// disjunction classes among the first n nodes that rangeOf decides as
// one set of one value: like the truth tables (propositions), the key
// meets equal classes without building a canonical test.
func (p *prover) ranges(n int32, r *gammaRules, w *rangeWork) bool {
	changed := false
	done := make([]bool, n)
	first := map[string]int32{}
	var key []byte
	for i := range n {
		switch nd := &p.nodes[i]; nd.Op {
		case "seteq", "setne", "setlt", "setle", "setgt", "setge", "and", "or", "xor":
		case "gamma":
			if nd.Text != "" {
				continue
			}
		default:
			continue
		}
		root := p.find(i)
		if root >= n || done[root] {
			continue
		}
		done[root] = true
		f := p.rangeOf(root, r, w)
		if !f.ok {
			continue
		}
		key = f.appendKey(key[:0])
		if j, ok := first[string(key)]; ok {
			changed = p.union(i, j) || changed
		} else {
			first[string(key)] = i
		}
	}
	return changed
}

// appendKey appends f's atom and set to key.
func (f rangeFact) appendKey(key []byte) []byte {
	key = binary.LittleEndian.AppendUint32(key, uint32(f.atom))
	for _, iv := range f.set {
		key = binary.LittleEndian.AppendUint64(key, iv.lo)
		key = binary.LittleEndian.AppendUint64(key, iv.hi)
	}
	return key
}

// substitute rebuilds class v with class x replaced by the constant k,
// through the first member of each class that is no loop, choice or
// outcome node, adding at most budget nodes; classes that do not reach x
// stay. Any occurrence of x may stay: x is k wherever the result is
// used.
func (p *prover) substitute(v, x int32, k uint64, memo map[int32]int32, budget *int) (int32, bool) {
	v = p.find(v)
	if y, ok := memo[v]; ok {
		return y, true
	}
	if v == p.find(x) {
		c, ok := p.addNode("const", k, "", nil)
		memo[v] = c
		return c, ok
	}
	memo[v] = v // a cycle keeps the class
	if int(v) >= len(p.classes.heads) {
		return v, true
	}
	for link := p.classes.first(v); link != 0; link = p.classes.next[link-1] {
		nd := &p.nodes[link-1]
		switch nd.Op {
		case "mu", "eta", "choice", "outcome":
			continue
		}
		if len(nd.Kids) == 0 {
			break
		}
		kids := make([]int32, len(nd.Kids))
		same := true
		for j, kid := range nd.Kids {
			y, ok := p.substitute(kid, x, k, memo, budget)
			if !ok {
				return v, false
			}
			kids[j] = y
			same = same && p.find(y) == p.find(kid)
		}
		if same {
			break
		}
		if *budget == 0 {
			return v, false
		}
		*budget--
		y, ok := p.addNode(nd.Op, nd.Imm, nd.Text, kids)
		if !ok {
			return v, false
		}
		memo[v] = y
		return y, true
	}
	return v, true
}

// splitRanges splits each pair c ↦ v whose condition pins a value x to
// between 2 and rangeSplit values kᵢ into the pairs x = kᵢ ↦ v[x := kᵢ],
// when that changes v.
func (r *gammaRules) splitRanges(pairs []choicePair, w *rangeWork) ([]choicePair, bool) {
	p := r.p
	out := make([]choicePair, 0, len(pairs))
	split := false
	for _, pr := range pairs {
		f := p.rangeOf(pr.c, r, w)
		ks, ok := f.set.values(rangeSplit)
		if !f.ok || !ok || len(ks) < 2 || len(out)+len(ks) > choiceSplitArms {
			out = append(out, pr)
			continue
		}
		parts := make([]choicePair, 0, len(ks))
		changes := false
		for _, k := range ks {
			budget := rangeSubstitution
			y, ok := p.substitute(pr.x, f.atom, k, map[int32]int32{}, &budget)
			if !ok {
				return nil, false
			}
			changes = changes || p.find(y) != p.find(pr.x)
			c, ok := p.rangeTest(f.atom, valueSet{{k, k}})
			if !ok {
				return nil, false
			}
			parts = append(parts, choicePair{c, y})
		}
		if !changes {
			out = append(out, pr)
			continue
		}
		out = append(out, parts...)
		split = true
	}
	return out, split
}
