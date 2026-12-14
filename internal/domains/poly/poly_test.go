package poly

import (
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// legalByEnumeration is legality at the given parameters: every dependent
// pair of actual iterations keeps its order.
func legalByEnumeration(n *Nest, s Schedule, params map[string]int64) bool {
	pts := n.Points(params, -1)
	writes, reads := map[string][]int{}, map[string][]int{}
	for i, p := range pts {
		w := n.cell(n.Write, params, p)
		writes[w] = append(writes[w], i)
		for _, r := range n.Reads {
			c := n.cell(r, params, p)
			reads[c] = append(reads[c], i)
		}
	}
	ordered := func(a, b int) bool {
		if a == b {
			return true
		}
		if a > b {
			a, b = b, a
		}
		ta, tb := n.Time(s, params, pts[a]), n.Time(s, params, pts[b])
		d := make([]int64, len(ta))
		for k := range d {
			d[k] = tb[k] - ta[k]
		}
		return lexPositive(d)
	}
	for c, ws := range writes {
		for _, w := range ws {
			for _, other := range append(slices.Clone(ws), reads[c]...) {
				if !ordered(w, other) {
					return false
				}
			}
		}
	}
	return true
}

// Symbolic legality (for every N and lower bound L) agrees with
// enumeration over a range of N and L on random uniform-dependence
// stencils: legal symbolically means legal at every point of the range,
// and illegal means some small instance exhibits the reversal.
func TestSymbolicLegalityMatchesEnumeration(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	off := func(v string) Aff { return varAff(v).add(constAff(int64(r.IntN(5)-2)), 1) }
	legal, illegal := 0, 0
	for iter := range 300 {
		n := &Nest{
			Decl:   "n" + strconv.Itoa(iter),
			Loops:  []Loop{{Var: "i", Lo: varAff("L"), Hi: varAff("N")}, {Var: "j", Lo: constAff(0), Hi: varAff("N")}},
			Params: []string{"L", "N"},
			Write:  Access{Index: []Aff{off("i"), off("j")}},
		}
		for range 1 + r.IntN(2) {
			n.Reads = append(n.Reads, Access{Index: []Aff{off("i"), off("j")}})
		}
		for _, s := range []Schedule{{Kind: Identity}, {Kind: Interchange}, {Kind: Skew}, {Kind: Tile, Size: 2}} {
			symbolic := n.Legal(s) == nil
			everywhere := true
			for lo := int64(-1); lo <= 1; lo++ {
				for size := int64(1); size <= 7; size++ {
					everywhere = everywhere && legalByEnumeration(n, s, map[string]int64{"L": lo, "N": size})
				}
			}
			if symbolic != everywhere {
				t.Fatalf("%+v %s: symbolic %v, enumeration over N ≤ 7 %v", n, s, symbolic, everywhere)
			}
			if symbolic {
				legal++
			} else {
				illegal++
			}
		}
	}
	if legal < 50 || illegal < 50 {
		t.Fatalf("unbalanced sample: %d legal, %d illegal", legal, illegal)
	}
}
