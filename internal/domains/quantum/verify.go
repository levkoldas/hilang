package quantum

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
)

// MaxVerifyQubits bounds the simulation-based equivalence proof: the
// circuit's wires plus one reference qubit per input.
const MaxVerifyQubits = 12

// ErrTooLarge reports a circuit beyond MaxVerifyQubits.
var ErrTooLarge = errors.New("quantum: circuit too large for the simulation proof")

// Equivalent proves that circuit b implements circuit a as a quantum
// channel: on the Choi state (each input wire maximally entangled with a
// reference qubit), for every outcome of a's measurements (bit i of a is
// bit bitOf[i] of b; nil is the identity), the unnormalized density
// matrices of the references and a's unmeasured wires agree, with every
// other qubit traced out. Equality of Choi matrices is equality of
// channels (Choi, Lin. Alg. Appl. 10, 1975), so the proof covers every
// input state. b may measure extra bits (they are summed over). flip
// lists bits of b whose recorded value is the negated measurement.
func Equivalent(a, b Circuit, bitOf []int, flip map[int]bool) error {
	if a.Inputs != b.Inputs {
		return fmt.Errorf("quantum: %s: %d inputs against %d", a.Decl, a.Inputs, b.Inputs)
	}
	if max(a.N, b.N)+a.Inputs > MaxVerifyQubits {
		return ErrTooLarge
	}
	keep := a.unmeasured()
	for _, w := range keep {
		if w >= b.N || slices.Contains(b.measuredWires(), w) {
			return fmt.Errorf("quantum: %s: the rewritten circuit measures output wire %d", a.Decl, w)
		}
	}
	ra, err := a.choi(keep, func(bits []bool) string { return bitKey(bits, nil, nil) }, nil)
	if err != nil {
		return err
	}
	rb, err := b.choi(keep, func(bits []bool) string { return bitKey(bits, bitOf, flip) }, flip)
	if err != nil {
		return err
	}
	for k, m := range ra {
		n, ok := rb[k]
		if !ok {
			n = make([]complex128, len(m))
		}
		for i := range m {
			if cmplx.Abs(m[i]-n[i]) > 1e-7 {
				return fmt.Errorf("quantum: %s: the rewritten circuit differs on outcome %s", a.Decl, k)
			}
		}
	}
	for k, n := range rb {
		if _, ok := ra[k]; ok {
			continue
		}
		for _, x := range n {
			if cmplx.Abs(x) > 1e-7 {
				return fmt.Errorf("quantum: %s: the rewritten circuit has outcome %s the original never has", a.Decl, k)
			}
		}
	}
	return nil
}

func bitKey(bits []bool, bitOf []int, flip map[int]bool) string {
	if bitOf == nil {
		out := make([]byte, len(bits))
		for i, b := range bits {
			out[i] = '0'
			if b != flip[i] {
				out[i] = '1'
			}
		}
		return string(out)
	}
	out := make([]byte, len(bitOf))
	for i, j := range bitOf {
		out[i] = '0'
		if bits[j] != flip[j] {
			out[i] = '1'
		}
	}
	return string(out)
}

func (c Circuit) measuredWires() []int {
	var out []int
	for _, g := range c.Gates {
		if g.Name == "measure" {
			out = append(out, g.Qubits[0])
		}
	}
	return out
}

// unmeasured lists the wires no measurement consumes.
func (c Circuit) unmeasured() []int {
	m := c.measuredWires()
	var out []int
	for w := range c.N {
		if !slices.Contains(m, w) {
			out = append(out, w)
		}
	}
	return out
}

// choi runs c on its Choi state, branching on every measurement, and
// returns per outcome key the density matrix over the reference qubits
// and keep. A measured bit's recorded value is the outcome, negated for
// the bits in flip.
func (c Circuit) choi(keep []int, key func([]bool) string, flip map[int]bool) (map[string][]complex128, error) {
	n := c.N + c.Inputs
	s := make(State, 1<<n)
	amp := complex(1/math.Sqrt(float64(int(1)<<c.Inputs)), 0)
	for i := range 1 << c.Inputs {
		s[i|i<<c.N] = amp
	}
	kept := append([]int(nil), keep...)
	for r := range c.Inputs {
		kept = append(kept, c.N+r)
	}
	out := map[string][]complex128{}
	dim := 1 << len(kept)
	var run func(s State, from int, bits []bool) error
	run = func(s State, from int, bits []bool) error {
		for i := from; i < len(c.Gates); i++ {
			g := c.Gates[i]
			if g.Cond != nil && bits[g.Cond.Bit] != (g.Cond.Value != flip[g.Cond.Bit]) {
				continue
			}
			switch g.Name {
			case "alloc":
				continue
			case "measure":
				for outcome := range 2 {
					t := append(State(nil), s...)
					if t.Project(g.Qubits[0], outcome) < 1e-14 {
						continue
					}
					nb := append([]bool(nil), bits...)
					nb[g.Bit] = outcome == 1
					if err := run(t, i+1, nb); err != nil {
						return err
					}
				}
				return nil
			}
			if err := s.Apply(g); err != nil {
				return err
			}
		}
		k := key(bits)
		rho := out[k]
		if rho == nil {
			rho = make([]complex128, dim*dim)
			out[k] = rho
		}
		// ρ += Σ_rest v_rest v_rest† with v_rest the amplitudes over kept.
		vecs := map[int][]complex128{}
		for idx, a := range s {
			if a == 0 {
				continue
			}
			sub, rest := 0, idx
			for j, q := range kept {
				if idx>>q&1 == 1 {
					sub |= 1 << j
					rest &^= 1 << q
				}
			}
			v := vecs[rest]
			if v == nil {
				v = make([]complex128, dim)
				vecs[rest] = v
			}
			v[sub] += a
		}
		for _, v := range vecs {
			for i := range dim {
				if v[i] == 0 {
					continue
				}
				for j := range dim {
					rho[i*dim+j] += v[i] * cmplx.Conj(v[j])
				}
			}
		}
		return nil
	}
	return out, run(s, 0, make([]bool, c.Bits))
}

// SameOrder proves that b reorders a's operations without changing the
// computation: the same operations, each wire's operations and each bit's
// measurement-before-use order kept. Operations on disjoint wires and
// bits commute, so b implements a exactly.
func SameOrder(a, b Circuit) error {
	if len(a.Gates) != len(b.Gates) || a.N != b.N || a.Bits != b.Bits {
		return fmt.Errorf("quantum: %s: the schedule changes the circuit's size", a.Decl)
	}
	perWire := func(c Circuit) [][]string {
		out := make([][]string, c.N+c.Bits)
		for _, g := range c.Gates {
			sig := fmt.Sprint(g.Name, g.Qubits, g.Bit, g.Cond != nil && g.Cond.Value)
			for _, q := range g.Qubits {
				out[q] = append(out[q], sig)
			}
			if g.Name == "measure" {
				out[c.N+g.Bit] = append(out[c.N+g.Bit], sig)
			}
			if g.Cond != nil {
				out[c.N+g.Cond.Bit] = append(out[c.N+g.Cond.Bit], sig)
			}
		}
		return out
	}
	x, y := perWire(a), perWire(b)
	for i := range x {
		if !slices.Equal(x[i], y[i]) {
			return fmt.Errorf("quantum: %s: the schedule reorders operations on wire or bit %d", a.Decl, i)
		}
	}
	return nil
}
