package backend

import (
	"math"
	"testing"

	"hilang/internal/vg"
)

func (s simSet) has(v int64) bool {
	for _, iv := range s {
		if iv.lo <= v && v <= iv.hi {
			return true
		}
	}
	return false
}

// TestWitnessRangeSets checks boolSet, the exact set of a term at which a
// condition holds, against evaluating the condition: across the wrap of
// additions and the ends of shifts, a set that is not exact would let
// decideRange rule out a feasible path.
func TestWitnessRangeSets(t *testing.T) {
	k := &simCheck{g: &vg.Graph{}}
	x := k.g.Add(vg.Node{Op: "param", Imm: simSymAfter})
	op := func(name string, kids ...int32) int32 { return k.g.Add(vg.Node{Op: name, Kids: kids}) }
	c := func(v int64) int32 { return k.konst(uint64(v)) }
	eval := func(n int32, v int64) int64 {
		var ev func(n int32) int64
		ev = func(n int32) int64 {
			nd := k.g.Nodes[n]
			switch nd.Op {
			case "param":
				return v
			case "const":
				return int64(nd.Imm)
			}
			a := ev(nd.Kids[0])
			b := int64(0)
			if len(nd.Kids) > 1 {
				b = ev(nd.Kids[1])
			}
			switch nd.Op {
			case "add":
				return a + b
			case "sar":
				return a >> (uint64(b) & 63)
			case "setlt":
				if a < b {
					return 1
				}
				return 0
			case "seteq":
				if a == b {
					return 1
				}
				return 0
			case "xor":
				return a ^ b
			case "and":
				return a & b
			case "or":
				return a | b
			case "gamma":
				if a != 0 {
					return b
				}
				return ev(nd.Kids[2])
			}
			t.Fatalf("op %s", nd.Op)
			return 0
		}
		return ev(n)
	}
	near := func(v int64) []int64 { return []int64{v - 2, v - 1, v, v + 1, v + 2} }
	var samples []int64
	for _, v := range []int64{math.MinInt64, math.MaxInt64, 0, 55296, 57343, 1114111, 1 << 40, -(1 << 40), math.MaxInt64 >> 11, math.MinInt64 >> 11} {
		samples = append(samples, near(v)...)
		samples = append(samples, near(v<<11)...)
		samples = append(samples, near(v-math.MaxInt64+5)...)
	}
	big := int64(math.MaxInt64 - 3)
	shifted := op("sar", op("add", x, c(big)), c(11))
	conds := []int32{
		op("seteq", op("sar", x, c(11)), c(27)),
		op("setlt", op("add", x, c(big)), c(7)),
		op("setlt", c(-9), op("add", x, c(math.MinInt64+1))),
		op("seteq", shifted, c(math.MaxInt64>>11)),
		op("setlt", shifted, c(math.MinInt64>>11)),
		op("xor", op("seteq", op("gamma", op("setlt", c(1114111), x), c(0),
			op("gamma", op("setlt", x, c(55296)), c(1), op("setlt", c(57343), x))), c(0)), c(1)),
		op("and", op("setlt", x, c(5)), op("xor", op("setlt", x, c(-5)), c(1))),
	}
	for i, cond := range conds {
		s, ok := k.boolSet(cond, x, 0)
		if !ok {
			t.Fatalf("condition %d: no set", i)
		}
		for _, v := range samples {
			if got, want := s.has(v), eval(cond, v) == 1; got != want {
				t.Fatalf("condition %d at %d: set says %v, evaluation %v", i, v, got, want)
			}
		}
	}
}
