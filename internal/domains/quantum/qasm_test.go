package quantum

import (
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"
)

// Random circuits survive OpenQASM 3 emission and reading: the same gates
// in the same order, hence the same state on every basis input.
func TestQASMRoundTrip(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	names := []string{"h", "x", "y", "z", "s", "sdg", "t", "tdg", "cnot", "cz", "swap"}
	for iter := range 200 {
		c := Circuit{Decl: "c", N: 1 + r.IntN(4)}
		for range r.IntN(12) {
			name := names[r.IntN(len(names))]
			if arity[name] == 2 && c.N < 2 {
				continue
			}
			g := Gate{Name: name, Qubits: []int{r.IntN(c.N)}}
			if arity[name] == 2 {
				other := (g.Qubits[0] + 1 + r.IntN(c.N-1)) % c.N
				g.Qubits = append(g.Qubits, other)
			}
			c.Gates = append(c.Gates, g)
		}
		text, err := QASM(c)
		if err != nil {
			t.Fatal(err)
		}
		back, err := ParseQASM(text)
		if err != nil {
			t.Fatalf("%d: %v\n%s", iter, err, text)
		}
		if back.N != c.N || !reflect.DeepEqual(back.Gates, c.Gates) {
			t.Fatalf("%d: read back %+v from\n%s", iter, back, text)
		}
		for k := range 1 << c.N {
			a, b := Basis(c.N, k), Basis(c.N, k)
			for i := range c.Gates {
				if err := a.Apply(c.Gates[i]); err != nil {
					t.Fatal(err)
				}
				if err := b.Apply(back.Gates[i]); err != nil {
					t.Fatal(err)
				}
			}
			if !EqualUpToPhase(a, b, 1e-9) {
				t.Fatalf("%d: states differ on |%d⟩", iter, k)
			}
		}
	}
}

func TestQASMMeasurementsAndErrors(t *testing.T) {
	c := Circuit{Decl: "bell", N: 3, Bits: 2, Gates: []Gate{gate("h", 0), gate("cnot", 0, 1), measure(0, 0), measure(1, 1),
		gate("alloc", 2), {Name: "x", Qubits: []int{2}, Cond: &Control{Bit: 1, Value: false}}}}
	text, err := QASM(c)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"OPENQASM 3.0;", `include "stdgates.inc";`, "qubit[3] q;", "bit[2] c;", "cx q[0], q[1];", "c[1] = measure q[1];",
		"reset q[2];", "if (!c[1]) x q[2];"} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %q in\n%s", want, text)
		}
	}
	back, err := ParseQASM(text)
	if err != nil || !reflect.DeepEqual(back.Gates, c.Gates) {
		t.Fatalf("read back %+v (%v)", back.Gates, err)
	}
	for _, bad := range []string{
		"qubit[1] q;\nh q[0];",                             // no version
		"OPENQASM 3.0;\nqubit[1] q;\nh q[1];",              // out of range
		"OPENQASM 3.0;\nqubit[2] q;\ncx q[0];",             // arity
		"OPENQASM 3.0;\nqubit[1] q;\nfoo q[0];",            // unknown gate
		"OPENQASM 3.0;\nqubit[1] q;\nc[0] = measure q[0];", // undeclared bits
	} {
		if _, err := ParseQASM(bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}
