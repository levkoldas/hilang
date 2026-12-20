package quantum

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"
)

// VerifyPauliFrame checks a Pauli-frame rewrite of c gate by gate, for any
// number of qubits: it replays the frame through c and proves each step by
// a matrix identity on the gate's own qubits (2×2 or 4×4), up to global
// phase:
//
//   - a Clifford gate G carries the frame P to G·P·G†, which must be a
//     Pauli (the rewrite emits G);
//   - a T or T† gate meeting a frame X emits the gate and the S correction,
//     and G·X ≅ X·C·G for the correction C (the frame stays X);
//   - a measurement records the negated outcome exactly when the frame
//     holds X or Y on its qubit, and the frame's Z part is irrelevant to
//     it;
//   - a classically controlled gate, and every unmeasured qubit at the
//     end, first receive the frame as physical Z then X gates.
//
// Composing the local identities gives the same channel as c, so the
// rewrite out with the recorded flip bits is proved equivalent without
// simulating the state, whose size grows exponentially.
func VerifyPauliFrame(c, out Circuit, flip map[int]bool) error {
	if c.N > 64 {
		return fmt.Errorf("quantum: %s: the frame certificate covers at most 64 qubits", c.Decl)
	}
	var fx, fz uint64
	var want []Gate
	wantFlip := map[int]bool{}
	emit := func(q int, g Gate) {
		if fz>>q&1 == 1 {
			want = append(want, Gate{Name: "z", Qubits: []int{q}, Span: g.Span})
		}
		if fx>>q&1 == 1 {
			want = append(want, Gate{Name: "x", Qubits: []int{q}, Span: g.Span})
		}
		fx &^= 1 << q
		fz &^= 1 << q
	}
	for _, g := range c.Gates {
		if g.Cond != nil {
			for _, q := range g.Qubits {
				emit(q, g)
			}
			want = append(want, g)
			continue
		}
		switch g.Name {
		case "x", "y", "z":
			q := g.Qubits[0]
			if g.Name != "z" {
				fx ^= 1 << q
			}
			if g.Name != "x" {
				fz ^= 1 << q
			}
			continue
		case "alloc", "bell":
			for _, q := range g.Qubits {
				if fx>>q&1 == 1 || fz>>q&1 == 1 {
					return fmt.Errorf("quantum: %s: a frame on qubit %d reaches its preparation", c.Decl, q)
				}
			}
		case "measure":
			q := g.Qubits[0]
			if fx>>q&1 == 1 {
				wantFlip[g.Bit] = true
			}
			fx &^= 1 << q
			fz &^= 1 << q
		case "t", "tdg":
			q := g.Qubits[0]
			if fx>>q&1 == 1 {
				corr := "sdg"
				if g.Name == "tdg" {
					corr = "s"
				}
				gm, cm := gateMatrix(g.Name), gateMatrix(corr)
				// G·X ≅ X·C·G.
				if !samePhase(mul2(gm, pauli1(1, 0)), mul2(pauli1(1, 0), mul2(cm, gm))) {
					return fmt.Errorf("quantum: %s: %s with a frame X is not X·%s·%s", c.Decl, g.Name, corr, g.Name)
				}
				want = append(want, g, Gate{Name: corr, Qubits: []int{q}, Span: g.Span})
				continue
			}
		default:
			x, z, err := conjugateByMatrix(g, fx, fz)
			if err != nil {
				return fmt.Errorf("quantum: %s: %w", c.Decl, err)
			}
			fx, fz = x, z
		}
		want = append(want, g)
	}
	measured := c.measuredWires()
	for q := range c.N {
		if !slices.Contains(measured, q) {
			emit(q, Gate{Span: c.src.span()})
		}
	}
	if len(want) != len(out.Gates) {
		return fmt.Errorf("quantum: %s: the frame rewrite has %d gates, the certificate %d", c.Decl, len(out.Gates), len(want))
	}
	for i, g := range want {
		h := out.Gates[i]
		if g.Name != h.Name || !slices.Equal(g.Qubits, h.Qubits) || (g.Name == "measure" && g.Bit != h.Bit) ||
			(g.Cond == nil) != (h.Cond == nil) || g.Cond != nil && *g.Cond != *h.Cond {
			return fmt.Errorf("quantum: %s: gate %d of the frame rewrite is %s %v, the certificate's %s %v", c.Decl, i, h.Name, h.Qubits, g.Name, g.Qubits)
		}
	}
	for b := range c.Bits {
		if flip[b] != wantFlip[b] {
			return fmt.Errorf("quantum: %s: bit %d is recorded negated %v, the frame says %v", c.Decl, b, flip[b], wantFlip[b])
		}
	}
	return nil
}

type mat [][]complex128

// gateMatrix is the unitary of a gate on its own qubits (first qubit most
// significant); nil for gates without one here.
func gateMatrix(name string) mat {
	r := complex(1/math.Sqrt2, 0)
	w := cmplx.Exp(complex(0, math.Pi/4))
	switch name {
	case "h":
		return mat{{r, r}, {r, -r}}
	case "s":
		return mat{{1, 0}, {0, 1i}}
	case "sdg":
		return mat{{1, 0}, {0, -1i}}
	case "t":
		return mat{{1, 0}, {0, w}}
	case "tdg":
		return mat{{1, 0}, {0, cmplx.Conj(w)}}
	case "cnot":
		return mat{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}, {0, 0, 1, 0}}
	case "cz":
		return mat{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, -1}}
	case "swap":
		return mat{{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}}
	}
	return nil
}

// pauli1 is X^x·Z^z.
func pauli1(x, z uint64) mat {
	m := mat{{1, 0}, {0, 1}}
	if z == 1 {
		m = mat{{1, 0}, {0, -1}}
	}
	if x == 1 {
		m = mul2(mat{{0, 1}, {1, 0}}, m)
	}
	return m
}

func kron(a, b mat) mat {
	n, m := len(a), len(b)
	out := make(mat, n*m)
	for i := range out {
		out[i] = make([]complex128, n*m)
	}
	for i := range n {
		for j := range n {
			for k := range m {
				for l := range m {
					out[i*m+k][j*m+l] = a[i][j] * b[k][l]
				}
			}
		}
	}
	return out
}

func mul2(a, b mat) mat {
	n := len(a)
	out := make(mat, n)
	for i := range n {
		out[i] = make([]complex128, n)
		for j := range n {
			for k := range n {
				out[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return out
}

func dagger(a mat) mat {
	n := len(a)
	out := make(mat, n)
	for i := range n {
		out[i] = make([]complex128, n)
		for j := range n {
			out[i][j] = cmplx.Conj(a[j][i])
		}
	}
	return out
}

// samePhase reports a = c·b for a unit complex c.
func samePhase(a, b mat) bool {
	var c complex128
	for i := range a {
		for j := range a[i] {
			if cmplx.Abs(b[i][j]) > 1e-9 {
				c = a[i][j] / b[i][j]
			}
		}
	}
	if math.Abs(cmplx.Abs(c)-1) > 1e-9 {
		return false
	}
	for i := range a {
		for j := range a[i] {
			if cmplx.Abs(a[i][j]-c*b[i][j]) > 1e-9 {
				return false
			}
		}
	}
	return true
}

// conjugateByMatrix carries the frame (fx, fz) through the Clifford gate g
// by computing G·P·G† on g's qubits and finding the Pauli it equals up to
// phase.
func conjugateByMatrix(g Gate, fx, fz uint64) (uint64, uint64, error) {
	u := gateMatrix(g.Name)
	if u == nil || len(u) != 1<<len(g.Qubits) {
		return 0, 0, fmt.Errorf("%s on %d qubits has no unitary the frame can pass", g.Name, len(g.Qubits))
	}
	p := mat{{1}}
	for _, q := range g.Qubits {
		p = kron(p, pauli1(fx>>q&1, fz>>q&1))
	}
	image := mul2(mul2(u, p), dagger(u))
	k := len(g.Qubits)
	for code := range uint64(1) << (2 * k) {
		cand := mat{{1}}
		for i := range k {
			cand = kron(cand, pauli1(code>>(2*i)&1, code>>(2*i+1)&1))
		}
		if !samePhase(image, cand) {
			continue
		}
		for i, q := range g.Qubits {
			fx = fx&^(1<<q) | (code>>(2*i)&1)<<q
			fz = fz&^(1<<q) | (code>>(2*i+1)&1)<<q
		}
		return fx, fz, nil
	}
	return 0, 0, fmt.Errorf("%s does not carry the frame to a Pauli: it is not a Clifford gate", g.Name)
}
