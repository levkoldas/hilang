package vg

import (
	"encoding/binary"
	"slices"
)

// Propositional equivalence: a 0/1 class built from 0/1 atoms by and, or
// and negation (x ⊕ 1, x = 0) denotes a boolean function of its atoms,
// which its truth table over them decides. Two classes with one table
// over the same atoms are equal, whatever the and/or shapes the two
// control flows built them in (R ∧ (a ∨ b) against (R ∧ a) ∨ (R ∧ b) when
// a duplicated block is merged); a table that is constant is that
// constant. Tables are exact (64 bits: at most propAtoms atoms), and the
// atoms a table does not depend on are dropped, so equal functions have
// equal keys.

// propAtoms bounds the atoms of one table.
const propAtoms = 6

// proposition is a truth table: bit s of table is the value under the
// assignment s, whose bit k is the value of atoms[k] (sorted class roots).
type proposition struct {
	atoms []int32
	table uint64
	ok    bool
}

// tableMask has one bit per assignment of k atoms.
func tableMask(k int) uint64 {
	if k >= propAtoms {
		return ^uint64(0)
	}
	return 1<<(1<<k) - 1
}

// combine applies op (and, or) to two tables over the union of their
// atoms, dropping the atoms the result does not depend on.
func combine(op string, a, b proposition) proposition {
	atoms := appendUnion(nil, a.atoms, b.atoms)
	if len(atoms) > propAtoms {
		return proposition{}
	}
	at := func(f proposition, s int) bool {
		idx := 0
		for k, x := range f.atoms {
			j, _ := slices.BinarySearch(atoms, x)
			if s>>j&1 != 0 {
				idx |= 1 << k
			}
		}
		return f.table>>idx&1 != 0
	}
	var table uint64
	for s := range 1 << len(atoms) {
		x, y := at(a, s), at(b, s)
		if op == "and" && x && y || op == "or" && (x || y) {
			table |= 1 << s
		}
	}
	return reduced(proposition{atoms: atoms, table: table, ok: true})
}

// reduced drops the atoms f does not depend on.
func reduced(f proposition) proposition {
	for k := len(f.atoms) - 1; k >= 0; k-- {
		n := len(f.atoms)
		depends := false
		for s := range 1 << n {
			if s>>k&1 == 0 && (f.table>>s&1) != (f.table>>(s|1<<k)&1) {
				depends = true
				break
			}
		}
		if depends {
			continue
		}
		var table uint64
		for s := range 1 << (n - 1) {
			low := s & (1<<k - 1)
			src := low | (s>>k)<<(k+1)
			table |= (f.table >> src & 1) << s
		}
		f.atoms = slices.Delete(slices.Clone(f.atoms), k, k+1)
		f.table = table
	}
	return f
}

// propositions unions the 0/1 and, or and negation classes among the
// first n nodes that have one truth table, and those of a constant table
// with the constant.
func (p *prover) propositions(n int32, r *gammaRules) bool {
	memo := map[int32]proposition{}
	visiting := map[int32]bool{}
	atom := func(c int32) proposition {
		return proposition{atoms: []int32{c}, table: 0b10, ok: true}
	}
	var form func(c int32) proposition
	form = func(c int32) proposition {
		c = p.find(c)
		if f, ok := memo[c]; ok {
			return f
		}
		if v, ok := r.konst.at(c); ok && v <= 1 {
			return proposition{table: v, ok: true}
		}
		if !r.isBool(c) {
			return proposition{}
		}
		if visiting[c] {
			return atom(c)
		}
		visiting[c] = true
		f := atom(c)
		if y, ok := r.negated(c); ok {
			g := form(y)
			f = proposition{atoms: g.atoms, table: ^g.table & tableMask(len(g.atoms)), ok: g.ok}
		} else {
			for link := r.members.first(c); link != 0; link = r.members.next[link-1] {
				nd := &p.nodes[link-1]
				if (nd.Op == "and" || nd.Op == "or") && len(nd.Kids) == 2 && r.isBool(nd.Kids[0]) && r.isBool(nd.Kids[1]) {
					x, y := form(nd.Kids[0]), form(nd.Kids[1])
					if x.ok && y.ok {
						if g := combine(nd.Op, x, y); g.ok {
							f = g
						}
					}
					break
				}
			}
		}
		delete(visiting, c)
		memo[c] = f
		return f
	}
	changed := false
	first := map[string]int32{}
	var key []byte
	for i := range n {
		nd := &p.nodes[i]
		if len(nd.Kids) != 2 {
			continue
		}
		switch nd.Op {
		case "and", "or", "xor", "seteq":
		default:
			continue
		}
		if !r.isBool(i) {
			continue
		}
		f := form(i)
		if !f.ok {
			continue
		}
		if len(f.atoms) == 0 {
			if c, ok := p.addNode("const", f.table, "", nil); ok {
				changed = p.union(i, c) || changed
			}
			continue
		}
		key = binary.LittleEndian.AppendUint64(key[:0], f.table)
		for _, a := range f.atoms {
			key = binary.LittleEndian.AppendUint32(key, uint32(a))
		}
		if j, ok := first[string(key)]; ok {
			changed = p.union(i, j) || changed
		} else {
			first[string(key)] = i
		}
	}
	return changed
}
