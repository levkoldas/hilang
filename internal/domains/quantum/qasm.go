package quantum

import (
	"fmt"
	"strconv"
	"strings"
)

// OpenQASM 3 (Cross et al., "OpenQASM 3: A broader and deeper quantum
// assembly language", ACM TQC 3(3), 2022; https://openqasm.com). A circuit
// becomes one program over a qubit register q and, when it measures, a bit
// register c with one bit per measurement in order. Gates use the
// stdgates.inc names (cnot is cx).

var qasmGate = map[string]string{
	"h": "h", "x": "x", "y": "y", "z": "z", "s": "s", "sdg": "sdg", "t": "t", "tdg": "tdg",
	"cnot": "cx", "cz": "cz", "swap": "swap",
}

// QASM renders c as an OpenQASM 3 program: wire w is q[w], bit b is
// c[b]; an allocated wire is reset first, a classically controlled gate
// is guarded by `if (c[b])` or `if (!c[b])`.
func QASM(c Circuit) (string, error) {
	var w strings.Builder
	fmt.Fprintf(&w, "// %s\nOPENQASM 3.0;\ninclude \"stdgates.inc\";\n", c.Decl)
	if c.N > 0 {
		fmt.Fprintf(&w, "qubit[%d] q;\n", c.N)
	}
	if c.Bits > 0 {
		fmt.Fprintf(&w, "bit[%d] c;\n", c.Bits)
	}
	for _, g := range c.Gates {
		operands := make([]string, len(g.Qubits))
		for i, q := range g.Qubits {
			if q < 0 || q >= c.N {
				return "", fmt.Errorf("quantum: %s: wire %d outside the register", c.Decl, q)
			}
			operands[i] = fmt.Sprintf("q[%d]", q)
		}
		if g.Cond != nil {
			if g.Cond.Bit < 0 || g.Cond.Bit >= c.Bits {
				return "", fmt.Errorf("quantum: %s: condition on bit %d outside the register", c.Decl, g.Cond.Bit)
			}
			neg := "!"
			if g.Cond.Value {
				neg = ""
			}
			fmt.Fprintf(&w, "if (%sc[%d]) ", neg, g.Cond.Bit)
		}
		switch g.Name {
		case "measure":
			if g.Bit < 0 || g.Bit >= c.Bits {
				return "", fmt.Errorf("quantum: %s: measurement into bit %d outside the register", c.Decl, g.Bit)
			}
			fmt.Fprintf(&w, "c[%d] = measure %s;\n", g.Bit, operands[0])
			continue
		case "alloc":
			fmt.Fprintf(&w, "reset %s;\n", operands[0])
			continue
		case "bell":
			fmt.Fprintf(&w, "reset %s;\nreset %s;\nh %s;\ncx %s, %s;\n", operands[0], operands[1], operands[0], operands[0], operands[1])
			continue
		}
		name, ok := qasmGate[g.Name]
		if !ok {
			return "", fmt.Errorf("quantum: %s: no OpenQASM gate for %s", c.Decl, g.Name)
		}
		fmt.Fprintf(&w, "%s %s;\n", name, strings.Join(operands, ", "))
	}
	return w.String(), nil
}

// Expand is c with every Bell pair's creation spelled out as the
// allocation of its two qubits, h and cnot: the gate list QASM writes.
func (c Circuit) Expand() Circuit {
	out := c
	out.Gates = make([]Gate, 0, len(c.Gates))
	for _, g := range c.Gates {
		if g.Name != "bell" {
			out.Gates = append(out.Gates, g)
			continue
		}
		a, b := g.Qubits[0], g.Qubits[1]
		out.Gates = append(out.Gates, Gate{Name: "alloc", Qubits: []int{a}, Span: g.Span}, Gate{Name: "alloc", Qubits: []int{b}, Span: g.Span},
			Gate{Name: "h", Qubits: []int{a}, Span: g.Span}, Gate{Name: "cnot", Qubits: []int{a, b}, Span: g.Span})
	}
	return out
}

// ParseQASM reads an OpenQASM 3 program over stdgates.inc gates, single
// qubit and bit registers, resets, measurements and gates guarded by one
// bit into a circuit, checking that declarations precede uses, indices
// are in range and gate arities match.
func ParseQASM(src string) (Circuit, error) {
	fromQASM := map[string]string{}
	for ours, theirs := range qasmGate {
		fromQASM[theirs] = ours
	}
	fromQASM["cnot"] = "cnot"
	var c Circuit
	var qubits, bits = -1, -1
	qreg, creg := "", ""
	version := false
	index := func(ref, reg string, size int) (int, error) {
		name, rest, ok := strings.Cut(strings.TrimSpace(ref), "[")
		if !ok || name != reg || !strings.HasSuffix(rest, "]") {
			return 0, fmt.Errorf("quantum: qasm: %q is not an element of %s", ref, reg)
		}
		i, err := strconv.Atoi(strings.TrimSuffix(rest, "]"))
		if err != nil || i < 0 || i >= size {
			return 0, fmt.Errorf("quantum: qasm: %q is out of range", ref)
		}
		return i, nil
	}
	for n, line := range strings.Split(src, "\n") {
		if i := strings.Index(line, "//"); i >= 0 {
			if n == 0 && strings.HasPrefix(line, "//") {
				c.Decl = strings.TrimSpace(line[2:])
			}
			line = line[:i]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if !strings.HasSuffix(line, ";") {
			return c, fmt.Errorf("quantum: qasm: line %d does not end in ;", n+1)
		}
		stmt := strings.TrimSpace(strings.TrimSuffix(line, ";"))
		var cond *Control
		if rest, ok := strings.CutPrefix(stmt, "if ("); ok {
			test, body, ok := strings.Cut(rest, ")")
			if !ok {
				return c, fmt.Errorf("quantum: qasm: line %d: unclosed condition", n+1)
			}
			test = strings.TrimSpace(test)
			value := !strings.HasPrefix(test, "!")
			b, err := index(strings.TrimPrefix(test, "!"), creg, bits)
			if err != nil {
				return c, err
			}
			cond, stmt = &Control{Bit: b, Value: value}, strings.TrimSpace(body)
		}
		switch {
		case stmt == "OPENQASM 3.0" || stmt == "OPENQASM 3":
			version = true
		case !version:
			return c, fmt.Errorf("quantum: qasm: the version must come first")
		case stmt == `include "stdgates.inc"`:
		case cond == nil && (strings.HasPrefix(stmt, "qubit[") || strings.HasPrefix(stmt, "bit[")):
			kind, rest, _ := strings.Cut(stmt, "[")
			size, name, ok := strings.Cut(rest, "]")
			k, err := strconv.Atoi(size)
			if !ok || err != nil || k <= 0 {
				return c, fmt.Errorf("quantum: qasm: bad declaration %q", stmt)
			}
			if kind == "qubit" {
				qubits, qreg, c.N = k, strings.TrimSpace(name), k
			} else {
				bits, creg, c.Bits = k, strings.TrimSpace(name), k
			}
		case strings.Contains(stmt, "= measure"):
			target, source, _ := strings.Cut(stmt, "= measure")
			b, err := index(target, creg, bits)
			if err != nil {
				return c, err
			}
			q, err := index(source, qreg, qubits)
			if err != nil {
				return c, err
			}
			c.Gates = append(c.Gates, Gate{Name: "measure", Qubits: []int{q}, Bit: b, Cond: cond})
		case strings.HasPrefix(stmt, "reset "):
			q, err := index(strings.TrimPrefix(stmt, "reset "), qreg, qubits)
			if err != nil {
				return c, err
			}
			c.Gates = append(c.Gates, Gate{Name: "alloc", Qubits: []int{q}, Cond: cond})
		default:
			name, args, _ := strings.Cut(stmt, " ")
			gate, ok := fromQASM[name]
			if !ok {
				return c, fmt.Errorf("quantum: qasm: unknown gate %q", name)
			}
			g := Gate{Name: gate, Cond: cond}
			for _, a := range strings.Split(args, ",") {
				q, err := index(a, qreg, qubits)
				if err != nil {
					return c, err
				}
				g.Qubits = append(g.Qubits, q)
			}
			if len(g.Qubits) != arity[gate] {
				return c, fmt.Errorf("quantum: qasm: %s takes %d qubits", name, arity[gate])
			}
			c.Gates = append(c.Gates, g)
		}
	}
	if !version {
		return c, fmt.Errorf("quantum: qasm: no OPENQASM version")
	}
	return c, nil
}
