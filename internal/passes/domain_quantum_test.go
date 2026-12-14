package passes

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/quantum"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

// domainCheckRejects runs the check pass name on the testdata program
// file and requires a diagnostic of code at the source text at (a text
// ending in … gives the start of a longer one).
func domainCheckRejects(t *testing.T, file, name, code, at string) {
	t.Helper()
	path := "../../testdata/" + file
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if c, _ := DomainClassOf(name); c != Check {
		t.Fatalf("%s is %s, not a check", name, c)
	}
	m := coreModuleFrom(t, path)
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, ok := r.Get(name)
	if !ok {
		t.Fatalf("%s is not registered", name)
	}
	_, err = pass.Execute(&pass.Context{}, p, m)
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != code {
		t.Fatalf("%s on %s: %v", name, file, err)
	}
	got := string(src[d.Span.Lo:d.Span.Hi])
	if prefix, long := strings.CutSuffix(at, "…"); long && strings.HasPrefix(got, prefix) {
		return
	}
	if got != at {
		t.Fatalf("%s on %s rejected at %q, want %q (%s)", name, file, got, at, d.Message)
	}
}

func TestQuantumPasses(t *testing.T) {
	qec := runDomainPasses(t, coreModuleFrom(t, "../../testdata/qec.hi"), "quantum-linear-check",
		"qec-code-typecheck", "distance-proof-check", "syndrome-extract-verify", "decoder-interface-check",
		"pauli-frame-lower", "qubit-lifetime-milp", "magic-state-plan", "surface-map", "qft-resource-grade")
	if d, ok := qec.get("distance-proof-check").items[0].get("result").get("distance").uintValue(); !ok || d != 3 {
		t.Fatalf("distance %d", d)
	}
	// x on c before its measurement becomes the flipped bit of n.
	if f := qec.get("pauli-frame-lower").items[0].get("result").get("flipped_bits"); len(f.items) != 1 {
		t.Fatalf("flipped bits %+v", f)
	}
	dqc := runDomainPasses(t, coreModuleFrom(t, "../../testdata/dqc.hi"), "quantum-linear-check", "dqc-partition",
		"epr-schedule", "topology-map", "telegate-lower", "network-program-lower", "dqc-verify", "bell-protocol-check")
	var remote *cval
	for _, it := range dqc.get("telegate-lower").items {
		if it.get("decl").text == "remote" {
			remote = it.get("result")
		}
	}
	if n, _ := remote.get("telegates").uintValue(); n != 1 {
		t.Fatalf("remote: %+v", remote)
	}
	runDomainPasses(t, coreModuleFrom(t, "../../testdata/kernels2_quantum.hi"), "quantum-linear-check", "qubit-lifetime-milp")
}

// A qubit cloned into two gate operands is rejected by the QTT kernel
// itself: the gate's result is linear because it consumed a linear qubit.
func TestClonedQubitIsRejectedByQTT(t *testing.T) {
	src := []byte(`module example::clone where
  @[open] import std::quantum

  total fn clone (1 a : Qubit) : Qubits ! {Quantum}
    = let a1 = perform h(a) in perform cnot(a1, a1)
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err == nil {
		_, err = core.CheckAndDecode(m, nil)
	}
	if err == nil || !strings.Contains(err.Error(), "linear variable a1 used more than once") {
		t.Fatalf("cloned qubit: %v", err)
	}
}

func TestQuantumChecksRejectAtSource(t *testing.T) {
	domainCheckRejects(t, "quantum_dropped.hi", "quantum-linear-check", quantum.DiagCode, "(1 b : Qubit")
	domainCheckRejects(t, "qec_anticommuting.hi", "qec-code-typecheck", quantum.DiagCode, "Z (I Done)")
	domainCheckRejects(t, "qec_overclaimed.hi", "distance-proof-check", quantum.DiagCode, "3")
	domainCheckRejects(t, "qec_overclaimed.hi", "syndrome-extract-verify", quantum.DiagCode, "3")
	domainCheckRejects(t, "qec_decoder.hi", "decoder-interface-check", quantum.DiagCode, "true")
	domainCheckRejects(t, "dqc_unlinked.hi", "bell-protocol-check", quantum.DiagCode, "perform entangle(0, 2)")
	domainCheckRejects(t, "dqc_controlled.hi", "dqc-verify", quantum.DiagCode, "perform cnot(a, b)")
}

// The transforms rewrite each circuit's function into CORE the kernel
// re-admits, and the rewritten function's circuit is the one the pass
// proved: the Pauli frame leaves no Pauli gate before a measurement, the
// TeleGate lowering adds its Bell pair, and both are the original channel.
func TestQuantumTransformsRewriteCircuits(t *testing.T) {
	for _, tc := range []struct{ file, pass, decl string }{
		{"qec.hi", "pauli-frame-lower", "kernel"},
		{"dqc.hi", "telegate-lower", "remote"},
		{"qec.hi", "qubit-lifetime-milp", "kernel"},
	} {
		m := coreModuleFrom(t, "../../testdata/"+tc.file)
		res := runPass(t, &pass.Context{}, tc.pass, m)
		if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
			t.Fatalf("%s: %s %s (%s)", tc.pass, res.Status, res.Relation, res.Reason)
		}
		if err := pass.Check(tc.pass, res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
			t.Fatal(err)
		}
		before, after := circuitOf(t, m, tc.decl), circuitOf(t, res.Module, tc.decl)
		// An original bit is the rewritten circuit's measurement at the
		// same source span; the Pauli frame's flipped bits are measured raw
		// and negated by the rewritten function.
		bits := make([]int, before.Bits)
		for _, g := range before.Gates {
			if g.Name != "measure" {
				continue
			}
			i := slices.IndexFunc(after.Gates, func(h quantum.Gate) bool { return h.Name == "measure" && h.Span == g.Span })
			if i < 0 {
				t.Fatalf("%s: the measurement of bit %d is gone", tc.pass, g.Bit)
			}
			bits[g.Bit] = after.Gates[i].Bit
		}
		flip := map[int]bool{}
		switch tc.pass {
		case "pauli-frame-lower":
			for _, f := range decodeArtifact(t, res.Artifact).items[0].get("result").get("flipped_bits").items {
				flip[bits[int(f.u)]] = true
			}
			for i, g := range after.Gates {
				if (g.Name == "x" || g.Name == "y" || g.Name == "z") && g.Cond == nil && i+1 < len(after.Gates) && after.Gates[i+1].Name == "measure" {
					t.Fatalf("a Pauli gate before a measurement survived: %v", after.Gates)
				}
			}
		case "telegate-lower":
			if len(after.Pairs) != len(before.Pairs)+1 {
				t.Fatalf("telegate-lower: %d Bell pairs, want %d", len(after.Pairs), len(before.Pairs)+1)
			}
		}
		if err := quantum.Equivalent(before, after, bits, flip); err != nil {
			t.Fatalf("%s: %v", tc.pass, err)
		}
		// The rewritten function still feeds measured bits to its
		// decoder, so the real-time QEC loop type-checks after the rewrite.
		if len(before.Decoders) > 0 {
			md, err := core.DecodeData(res.Module.Data)
			if err != nil {
				t.Fatal(err)
			}
			codes, err := quantum.ExtractCodes(domains.Load(&md))
			if err != nil {
				t.Fatal(err)
			}
			if err := quantum.CheckDecoderInterface(after, codes); err != nil {
				t.Fatalf("%s: %v", tc.pass, err)
			}
		}
	}
}

func circuitOf(t *testing.T, m ir.Module, decl string) quantum.Circuit {
	t.Helper()
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	cs, err := quantum.Extract(domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cs {
		if c.Decl == decl {
			return c
		}
	}
	t.Fatalf("no circuit %s", decl)
	return quantum.Circuit{}
}

// The report class end to end: the resource grade of a circuit is the
// pass's manifest fields, per declaration.
func TestQuantumResourceReport(t *testing.T) {
	if c, _ := DomainClassOf("qft-resource-grade"); c != Report {
		t.Fatalf("qft-resource-grade is %s", c)
	}
	m := coreModuleFrom(t, "../../testdata/quantum.hi")
	res := runPass(t, &pass.Context{}, "qft-resource-grade", m)
	if res.Status != pass.Domain {
		t.Fatalf("status %s (%s)", res.Status, res.Reason)
	}
	bell, ok := res.Fields["bell"].(map[string]any)
	if !ok {
		t.Fatalf("fields %v", res.Fields)
	}
	// H, CNOT on two logical qubits at distance 3: two Clifford gates,
	// no T gate, one lattice-surgery operation.
	if bell["logical_qubits"] != uint64(2) || bell["t_count"] != uint64(0) || bell["clifford_count"] != uint64(2) || bell["bandwidth"] != uint64(1) {
		t.Fatalf("grade %v", bell)
	}
}
