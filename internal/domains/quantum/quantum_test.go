package quantum

import (
	"strings"
	"testing"
)

func gate(name string, qs ...int) Gate { return Gate{Name: name, Qubits: qs} }

func measure(q, bit int) Gate { return Gate{Name: "measure", Qubits: []int{q}, Bit: bit} }

func TestTeleGateGadgetImplementsCNOT(t *testing.T) {
	if err := VerifyTeleGate(); err != nil {
		t.Fatal(err)
	}
}

func TestPartitionKeepsInteractingQubitsTogether(t *testing.T) {
	c := Circuit{N: 4, Inputs: 4, Gates: []Gate{
		gate("cnot", 0, 1), gate("cnot", 0, 1), gate("cnot", 2, 3), gate("cnot", 2, 3), gate("cnot", 1, 2),
	}}
	part, cut := Partition(c, 2)
	if cut != 1 || part[0] != part[1] || part[2] != part[3] || part[0] == part[2] {
		t.Fatalf("partition %v cut %d", part, cut)
	}
	l, err := LowerTeleGates(c, part)
	if err != nil {
		t.Fatal(err)
	}
	if err := VerifyLowering(c, part, l); err != nil {
		t.Fatal(err)
	}
	if len(l.Instances) != 1 {
		t.Fatalf("instances %v", l.Instances)
	}
}

// A wrong lowering — the gadget's Z correction dropped — is not the same
// channel.
func TestVerifyLoweringRejectsAMissingCorrection(t *testing.T) {
	c := Circuit{N: 2, Inputs: 2, Gates: []Gate{gate("h", 0), gate("cnot", 0, 1)}}
	part := []int{0, 1}
	l, err := LowerTeleGates(c, part)
	if err != nil {
		t.Fatal(err)
	}
	last := len(l.Circuit.Gates) - 1
	if l.Circuit.Gates[last].Name != "z" {
		t.Fatalf("gadget ends in %v", l.Circuit.Gates[last])
	}
	l.Circuit.Gates = l.Circuit.Gates[:last]
	if err := VerifyLowering(c, part, l); err == nil || !strings.Contains(err.Error(), "differs") {
		t.Fatalf("missing correction accepted: %v", err)
	}
}

func TestLifetimeMinimizationDelaysLateQubits(t *testing.T) {
	c := Circuit{N: 2, Inputs: 2, Gates: []Gate{gate("x", 1), gate("h", 0), gate("h", 0), gate("cnot", 0, 1)}}
	out, times, total, err := Reschedule(c)
	if err != nil {
		t.Fatal(err)
	}
	// q0 lives for its three gates; q1's x moves next to the cnot.
	if total != 5 || times[0] != 1 || out.Gates[0].Name != "h" || out.Gates[1].Name != "x" {
		t.Fatalf("times %v total %d order %v", times, total, out.Gates)
	}
	if err := Equivalent(c, out, nil, nil); err != nil {
		t.Fatal(err)
	}
	swapped := out
	swapped.Gates = []Gate{out.Gates[0], out.Gates[1], out.Gates[3], out.Gates[2]}
	if SameOrder(c, swapped) == nil {
		t.Fatal("a reordering across a shared qubit accepted")
	}
}

func TestMapTopologyPrefersAdjacentUnits(t *testing.T) {
	net := Network{Units: 3, Links: map[[2]int]bool{{0, 1}: true, {1, 2}: true}}
	c := Circuit{N: 3, Gates: []Gate{gate("cnot", 0, 2)}}
	part := []int{0, 1, 2}
	phi, cost := MapTopology(c, part, net)
	if cost != 1 {
		t.Fatalf("phi %v cost %d, want logical 0 and 2 on adjacent units", phi, cost)
	}
}

// pauli reads a Pauli string such as "XZZXI" (qubit 0 first).
func pauli(t *testing.T, s string) Pauli {
	t.Helper()
	p := Pauli{N: len(s)}
	for i, r := range s {
		switch r {
		case 'I':
		case 'X':
			p.X |= 1 << i
		case 'Z':
			p.Z |= 1 << i
		case 'Y':
			p.X |= 1 << i
			p.Z |= 1 << i
		default:
			t.Fatalf("%q is not a Pauli string", s)
		}
	}
	return p
}

func fiveQubitCode(t *testing.T) Code {
	t.Helper()
	c := Code{Decl: "c5", N: 5}
	for _, s := range []string{"XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"} {
		c.Stabilizer = append(c.Stabilizer, pauli(t, s))
	}
	c.LogicalX, c.LogicalZ = []Pauli{pauli(t, "XXXXX")}, []Pauli{pauli(t, "ZZZZZ")}
	return c
}

func TestFiveQubitCode(t *testing.T) {
	c := fiveQubitCode(t)
	if err := c.Typecheck(); err != nil {
		t.Fatal(err)
	}
	if c.K() != 1 {
		t.Fatalf("k = %d", c.K())
	}
	d, err := c.Distance()
	if err != nil || d != 3 {
		t.Fatalf("distance %d %v, want 3", d, err)
	}
	if err := c.VerifySyndromeExtraction(d); err != nil {
		t.Fatal(err)
	}
	bad := c
	bad.Stabilizer = append(append([]Pauli(nil), c.Stabilizer...), Pauli{X: 1, N: 5})
	if bad.Typecheck() == nil {
		t.Fatal("anticommuting generator accepted")
	}
}

// The frame lowering of a circuit with Pauli gates before measurements
// and on its outputs is the same channel, with no Pauli gate left before
// a measurement.
func TestPauliFrameIsTheSameChannel(t *testing.T) {
	c := Circuit{N: 3, Inputs: 2, Bits: 1, Gates: []Gate{
		gate("h", 0), gate("x", 0), gate("t", 0), gate("z", 1), gate("cnot", 0, 1),
		gate("y", 1), gate("s", 1), gate("tdg", 1), gate("h", 1), gate("alloc", 2), gate("x", 2), gate("cnot", 2, 0),
		measure(2, 0), {Name: "x", Qubits: []int{1}, Cond: &Control{Bit: 0, Value: true}},
	}}
	lowered, flip, err := PauliFrame(c)
	if err != nil {
		t.Fatal(err)
	}
	if !flip[0] {
		t.Fatalf("the X on the measured qubit is not a flipped bit: %v", flip)
	}
	if err := Equivalent(c, lowered, nil, flip); err != nil {
		t.Fatal(err)
	}
	if Equivalent(c, lowered, nil, nil) == nil {
		t.Fatal("the lowering without its bit flips accepted")
	}
}
