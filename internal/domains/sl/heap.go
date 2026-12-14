// Package sl implements the separation-logic and persistent-memory passes
// of §16.11 on real HILANG code. sl-check symbolically executes the std::heap
// operations a function performs over symbolic heaps with points-to and
// list-segment predicates and decides the entailment of its postcondition
// in the decidable Smallfoot fragment (Berdine, Calcagno & O'Hearn,
// FSTTCS 2004; APLAS 2005) by normalization and frame matching.
// pmem-check enumerates every persistent state a crash can leave between
// the std::pmem operations a function performs and runs the program's own
// recovery and invariant on each.
package sl

import (
	"fmt"
	"strings"
)

// Atom is a spatial atom: pts (X ↦ Y) or lseg (X, Y).
type Atom struct {
	Kind string
	X, Y string
}

// Heap is a symbolic heap: spatial atoms plus pure (dis)equalities.
type Heap struct {
	Spatial []Atom
	Eq      [][2]string
	Neq     [][2]string
}

func (h Heap) String() string {
	var parts []string
	for _, a := range h.Spatial {
		if a.Kind == "pts" {
			parts = append(parts, a.X+"|->"+a.Y)
		} else {
			parts = append(parts, "lseg("+a.X+","+a.Y+")")
		}
	}
	if len(parts) == 0 {
		parts = []string{"emp"}
	}
	s := strings.Join(parts, " * ")
	for _, e := range h.Eq {
		s += " & " + e[0] + "==" + e[1]
	}
	for _, e := range h.Neq {
		s += " & " + e[0] + "!=" + e[1]
	}
	return s
}

// uf resolves equalities.
type uf map[string]string

func (u uf) find(x string) string {
	for u[x] != "" && u[x] != x {
		x = u[x]
	}
	return x
}

func (u uf) union(a, b string) {
	ra, rb := u.find(a), u.find(b)
	if ra == rb {
		return
	}
	if rb == "nil" {
		u[ra] = rb
	} else {
		u[rb] = ra
	}
}

// normalize substitutes equalities, drops empty segments lseg(x,x),
// and detects inconsistency: x ↦ _ with x = nil, two cells at one
// address, or a violated disequality.
func normalize(h Heap) (Heap, bool) {
	u := uf{}
	for _, e := range h.Eq {
		u.union(e[0], e[1])
	}
	var out Heap
	alloc := map[string]bool{}
	for _, a := range h.Spatial {
		a.X, a.Y = u.find(a.X), u.find(a.Y)
		if a.Kind == "lseg" && a.X == a.Y {
			continue
		}
		if a.Kind == "pts" {
			if a.X == "nil" || alloc[a.X] {
				return out, false
			}
			alloc[a.X] = true
		}
		out.Spatial = append(out.Spatial, a)
	}
	for _, n := range h.Neq {
		a, b := u.find(n[0]), u.find(n[1])
		if a == b {
			return out, false
		}
		out.Neq = append(out.Neq, [2]string{a, b})
	}
	// Allocated cells are non-nil and pairwise distinct.
	for x := range alloc {
		out.Neq = append(out.Neq, [2]string{x, "nil"})
	}
	return out, true
}

func (h Heap) distinct(a, b string) bool {
	if a == b {
		return false
	}
	for _, n := range h.Neq {
		if (n[0] == a && n[1] == b) || (n[0] == b && n[1] == a) {
			return true
		}
	}
	// Two allocated cells are distinct.
	ca, cb := false, false
	for _, s := range h.Spatial {
		if s.Kind == "pts" {
			ca = ca || s.X == a
			cb = cb || s.X == b
		}
	}
	return ca && cb
}

// Entails decides P ⊢ Q for the fragment: after normalizing P (an
// inconsistent P entails anything), every Q atom is matched against P's
// atoms: a points-to by an identical points-to; lseg(x,z) by a chain of
// P cells/segments from x to z (each step's start distinct from z, which
// is the soundness side condition for folding segments), consuming them;
// the remaining P atoms must be empty (no garbage: the fragment is
// precise), and Q's disequalities must follow from P.
func Entails(p, q Heap) error {
	np, ok := normalize(p)
	if !ok {
		return nil
	}
	u := uf{}
	for _, e := range p.Eq {
		u.union(e[0], e[1])
	}
	rest := append([]Atom(nil), np.Spatial...)
	take := func(kind, x string) (Atom, bool) {
		for i, a := range rest {
			if a.X == x && (kind == "" || a.Kind == kind) {
				rest = append(rest[:i:i], rest[i+1:]...)
				return a, true
			}
		}
		return Atom{}, false
	}
	for _, qa := range q.Spatial {
		x, y := u.find(qa.X), u.find(qa.Y)
		if qa.Kind == "pts" {
			a, ok := take("pts", x)
			if !ok || u.find(a.Y) != y {
				return fmt.Errorf("sl: cannot find %s|->%s in %s", x, y, np)
			}
			continue
		}
		cur := x
		for cur != y {
			if !np.distinct(cur, y) && !(y == "nil") {
				return fmt.Errorf("sl: cannot fold lseg(%s,%s): %s may alias %s", x, y, cur, y)
			}
			a, ok := take("", cur)
			if !ok {
				return fmt.Errorf("sl: lseg(%s,%s) has no cell at %s in %s", x, y, cur, np)
			}
			cur = a.Y
		}
	}
	if len(rest) > 0 {
		return fmt.Errorf("sl: leftover heap %v not described by the postcondition", rest)
	}
	for _, n := range q.Neq {
		if !np.distinct(u.find(n[0]), u.find(n[1])) {
			return fmt.Errorf("sl: cannot prove %s != %s", n[0], n[1])
		}
	}
	return nil
}
