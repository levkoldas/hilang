package zk

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
)

// PLONKish arithmetization (Gabizon, Williamson & Ciobotaru, "PLONK:
// Permutations over Lagrange-bases for Oecumenical Noninteractive arguments
// of Knowledge", ePrint 2019/953) derived from the R1CS: every row is the
// gate qL·a + qR·b + qO·c + qM·a·b + qC = 0 over wire values a, b, c, and
// the copy constraints are the permutation σ of wire slots that cycles
// through every slot holding the same variable. Linear combinations are
// summed by addition rows, two terms at a time, into fresh variables; a
// product row multiplies the summed A and B into the summed C.

// Gate is one PLONK row: selectors and the variables on wires a, b, c.
type Gate struct {
	QL, QR, QO, QM, QC uint64
	A, B, C            int  // variable indices; −1 for an unused wire
	sum                bool // defines C as qL·a + qR·b + qC
}

// Plonk is a gate table with its copy-constraint permutation over slots
// 3·row + {0, 1, 2}.
type Plonk struct {
	Names  []string // variables: those of the R1CS, then sums
	Gates  []Gate
	Sigma  []int
	Public []string
}

// Plonk arithmetizes r.
func (r *R1CS) Plonk() *Plonk {
	p := &Plonk{Names: append([]string(nil), r.Names...), Public: r.Public}
	fresh := func() int {
		p.Names = append(p.Names, fmt.Sprintf("%%s%d", len(p.Names)))
		return len(p.Names) - 1
	}
	// wire reduces a linear combination to one variable (a single term
	// with coefficient 1 needs no row) or, for a constant, nothing (−1 and
	// the constant).
	var wire func(l LC) (int, uint64, bool)
	wire = func(l LC) (int, uint64, bool) {
		var vars []int
		for v := range l {
			if v != 0 && l[v] != 0 {
				vars = append(vars, v)
			}
		}
		sort.Ints(vars)
		k := l[0]
		if len(vars) == 0 {
			return -1, k, true
		}
		if len(vars) == 1 && l[vars[0]] == 1 && k == 0 {
			return vars[0], 0, false
		}
		// acc = c₁x₁ + c₂x₂ (+ k), then acc' = acc + cᵢxᵢ …
		acc := fresh()
		g := Gate{QL: l[vars[0]], QO: P - 1, A: vars[0], B: -1, C: acc, sum: true}
		rest := vars[1:]
		if len(rest) > 0 {
			g.QR, g.B, rest = l[rest[0]], rest[0], rest[1:]
		}
		g.QC = k
		p.Gates = append(p.Gates, g)
		for _, v := range rest {
			next := fresh()
			p.Gates = append(p.Gates, Gate{QL: 1, QR: l[v], QO: P - 1, A: acc, B: v, C: next, sum: true})
			acc = next
		}
		return acc, 0, false
	}
	for _, con := range r.Cons {
		a, ka, ca := wire(con.A)
		b, kb, cb := wire(con.B)
		c, kc, cc := wire(con.C)
		g := Gate{A: a, B: b, C: c}
		switch {
		case ca && cb: // k_a·k_b = C
			g.QO, g.QC = P-1, mul(ka, kb)
		case ca: // k_a·b = C
			g.QR, g.QO = ka, P-1
		case cb: // a·k_b = C
			g.QL, g.QO = kb, P-1
		default:
			g.QM, g.QO = 1, P-1
		}
		if cc {
			// C is the constant k_c: move it into qC and drop the wire.
			g.QO, g.C, g.QC = 0, -1, sub(g.QC, kc)
		}
		p.Gates = append(p.Gates, g)
	}
	// σ: the slots of each variable form one cycle.
	slots := map[int][]int{}
	for i, g := range p.Gates {
		for j, v := range []int{g.A, g.B, g.C} {
			if v >= 0 {
				slots[v] = append(slots[v], 3*i+j)
			}
		}
	}
	p.Sigma = make([]int, 3*len(p.Gates))
	for i := range p.Sigma {
		p.Sigma[i] = i
	}
	for _, s := range slots {
		for i, slot := range s {
			p.Sigma[slot] = s[(i+1)%len(s)]
		}
	}
	return p
}

// Assignment extends an R1CS witness z with the sums.
func (p *Plonk) Assignment(z []uint64) []uint64 {
	w := append(make([]uint64, 0, len(p.Names)), z...)
	w = append(w, make([]uint64, len(p.Names)-len(z))...)
	value := func(v int) uint64 {
		if v < 0 {
			return 0
		}
		return w[v]
	}
	for _, g := range p.Gates {
		if g.sum {
			w[g.C] = add(add(mul(g.QL, value(g.A)), mul(g.QR, value(g.B))), g.QC)
		}
	}
	return w
}

// Satisfied checks every gate on the wire values w and that σ only links
// slots holding equal values (what the permutation argument proves).
func (p *Plonk) Satisfied(w []uint64) error {
	slot := make([]uint64, 3*len(p.Gates))
	for i, g := range p.Gates {
		for j, v := range []int{g.A, g.B, g.C} {
			if v >= 0 {
				slot[3*i+j] = w[v]
			}
		}
		a, b, c := slot[3*i], slot[3*i+1], slot[3*i+2]
		sum := add(add(add(mul(g.QL, a), mul(g.QR, b)), mul(g.QO, c)), add(mul(g.QM, mul(a, b)), g.QC))
		if sum != 0 {
			return fmt.Errorf("zk: gate %d unsatisfied", i)
		}
	}
	for i, j := range p.Sigma {
		if slot[i] != slot[j] {
			return fmt.Errorf("zk: copy constraint between slots %d and %d broken", i, j)
		}
	}
	return nil
}

// field renders a field element as a decimal string (JSON numbers lose
// precision above 2⁵³).
func field(x uint64) string { return strconv.FormatUint(x, 10) }

// R1CSJSON exports r in the shape snarkjs' r1cs export uses: the prime,
// variable names (index 0 is the constant 1), public variables and each
// constraint as three sparse maps from variable index to coefficient.
func (r *R1CS) R1CSJSON() ([]byte, error) {
	lc := func(l LC) map[string]string {
		out := map[string]string{}
		for v, k := range l {
			if k != 0 {
				out[strconv.Itoa(v)] = field(k)
			}
		}
		return out
	}
	cons := make([][3]map[string]string, len(r.Cons))
	for i, c := range r.Cons {
		cons[i] = [3]map[string]string{lc(c.A), lc(c.B), lc(c.C)}
	}
	return json.MarshalIndent(map[string]any{
		"prime":       field(P),
		"variables":   r.Names,
		"public":      r.Public,
		"constraints": cons,
	}, "", " ")
}

// JSON exports the gate table and permutation.
func (p *Plonk) JSON() ([]byte, error) {
	type row struct {
		QL, QR, QO, QM, QC string
		A, B, C            int
	}
	rows := make([]row, len(p.Gates))
	for i, g := range p.Gates {
		rows[i] = row{field(g.QL), field(g.QR), field(g.QO), field(g.QM), field(g.QC), g.A, g.B, g.C}
	}
	return json.MarshalIndent(map[string]any{
		"prime":     field(P),
		"variables": p.Names,
		"public":    p.Public,
		"gates":     rows,
		"sigma":     p.Sigma,
	}, "", " ")
}
