package quantum

import (
	"fmt"
	"math"
	"math/cmplx"
)

// State is a state vector over n qubits; qubit q is bit q of the index.
type State []complex128

// Basis returns |k⟩ over n qubits.
func Basis(n int, k int) State {
	s := make(State, 1<<n)
	s[k] = 1
	return s
}

var (
	invSqrt2 = complex(1/math.Sqrt2, 0)
	tPhase   = cmplx.Exp(complex(0, math.Pi/4))
)

// apply1 applies the 2×2 matrix [[a b] [c d]] to qubit q.
func (s State) apply1(q int, a, b, c, d complex128) {
	bit := 1 << q
	for i := range s {
		if i&bit != 0 {
			continue
		}
		x, y := s[i], s[i|bit]
		s[i], s[i|bit] = a*x+b*y, c*x+d*y
	}
}

// Apply applies a unitary gate, or prepares a Bell pair on two fresh
// qubits. Measurement is not unitary; see Project.
func (s State) Apply(g Gate) error {
	q := g.Qubits
	switch g.Name {
	case "h":
		s.apply1(q[0], invSqrt2, invSqrt2, invSqrt2, -invSqrt2)
	case "x":
		s.apply1(q[0], 0, 1, 1, 0)
	case "y":
		s.apply1(q[0], 0, -1i, 1i, 0)
	case "z":
		s.apply1(q[0], 1, 0, 0, -1)
	case "s":
		s.apply1(q[0], 1, 0, 0, 1i)
	case "sdg":
		s.apply1(q[0], 1, 0, 0, -1i)
	case "t":
		s.apply1(q[0], 1, 0, 0, tPhase)
	case "tdg":
		s.apply1(q[0], 1, 0, 0, cmplx.Conj(tPhase))
	case "cnot":
		c, t := 1<<q[0], 1<<q[1]
		for i := range s {
			if i&c != 0 && i&t == 0 {
				s[i], s[i|t] = s[i|t], s[i]
			}
		}
	case "cz":
		a, b := 1<<q[0], 1<<q[1]
		for i := range s {
			if i&a != 0 && i&b != 0 {
				s[i] = -s[i]
			}
		}
	case "bell":
		// The Bell pair (|00⟩ + |11⟩)/√2 on two fresh qubits.
		s.apply1(q[0], invSqrt2, invSqrt2, invSqrt2, -invSqrt2)
		c, t := 1<<q[0], 1<<q[1]
		for i := range s {
			if i&c != 0 && i&t == 0 {
				s[i], s[i|t] = s[i|t], s[i]
			}
		}
	case "swap":
		a, b := 1<<q[0], 1<<q[1]
		for i := range s {
			if i&a != 0 && i&b == 0 {
				j := i&^a | b
				s[i], s[j] = s[j], s[i]
			}
		}
	default:
		return fmt.Errorf("quantum: %s is not a unitary gate", g.Name)
	}
	return nil
}

// Project keeps the component where qubit q reads outcome and returns its
// probability (the state is left unnormalized).
func (s State) Project(q, outcome int) float64 {
	bit := 1 << q
	p := 0.0
	for i := range s {
		if (i&bit != 0) != (outcome == 1) {
			s[i] = 0
			continue
		}
		p += real(s[i] * cmplx.Conj(s[i]))
	}
	return p
}

// EqualUpToPhase compares two states up to a global phase.
func EqualUpToPhase(a, b State, eps float64) bool {
	if len(a) != len(b) {
		return false
	}
	var phase complex128
	for i := range a {
		if cmplx.Abs(b[i]) > eps {
			phase = a[i] / b[i]
			break
		}
	}
	if phase == 0 {
		return false
	}
	for i := range a {
		if cmplx.Abs(a[i]-phase*b[i]) > eps {
			return false
		}
	}
	return true
}
