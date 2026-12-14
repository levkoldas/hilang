package quantum

import (
	"fmt"
	"maps"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Function is the declaration a (possibly rewritten) circuit of c's function
// compiles back to: the same signature, with a body performing c's gates
// in order — a gate binds its result to a fresh linear variable, a
// two-qubit gate is matched against Both, a classically controlled gate
// is `if b then g(q) else q`, a measurement binds its bit — and the
// function's classical statements, each placed after the measurements of
// the bits it reads, then its result. bitOf maps each bit of the
// function's own statements to the bit of c holding it (nil: the
// identity); flip lists bits of c whose measured value is negated (a Pauli
// frame X on the measured qubit). The kernel re-admits the module the
// declaration goes into.
func Function(c Circuit, bitOf []int, flip map[int]bool) (core.Decl, error) {
	s := c.src
	if s == nil {
		return core.Decl{}, fmt.Errorf("quantum: %s: the circuit was not extracted from a function", c.Decl)
	}
	if len(s.inputs) != c.Inputs {
		return core.Decl{}, fmt.Errorf("quantum: %s: the circuit has %d inputs, the function %d", c.Decl, c.Inputs, len(s.inputs))
	}
	g := &codegen{c: c, s: s, wireVar: make([]string, c.N), bitVar: make([]string, c.Bits), taken: map[string]bool{}}
	g.span = s.decl.Span
	for _, p := range s.decl.Params {
		g.taken[p.Name] = true
	}
	walk(s.decl.Body, func(t *core.Term) {
		for _, b := range t.Binds {
			if b != nil {
				g.taken[b.Name] = true
			}
		}
		for _, cs := range t.Cases {
			if cs != nil {
				for _, n := range patternNames(cs.Pattern, nil) {
					g.taken[n] = true
				}
			}
		}
	})
	for i, name := range s.inputs {
		g.wireVar[i] = name
	}
	measured := make([]bool, c.Bits)
	pending := s.stmts
	mapBit := func(b int) int {
		if bitOf == nil {
			return b
		}
		return bitOf[b]
	}
	ready := func(st stmt) bool {
		for _, v := range st.free {
			if v.kind == vBit && !measured[mapBit(v.bit)] {
				return false
			}
		}
		return true
	}
	var steps []func(*core.Term) *core.Term
	flush := func(final bool) {
		for len(pending) > 0 && (pending[0].bind != nil || final) && ready(pending[0]) {
			st := pending[0]
			pending = pending[1:]
			steps = append(steps, g.rebind(st, mapBit)...)
			if st.bind == nil {
				steps = append(steps, func(*core.Term) *core.Term { return st.value })
				continue
			}
			steps = append(steps, g.let(st.bind.Name, st.bind.Mult, st.bind.Type, st.value))
		}
	}
	flush(false)
	for _, gate := range c.Gates {
		step, err := g.gate(gate, flip)
		if err != nil {
			return core.Decl{}, err
		}
		steps = append(steps, step)
		if gate.Name == "measure" {
			measured[gate.Bit] = true
			flush(false)
		}
	}
	flush(true)
	if s.resultQ != nil {
		if len(pending) > 0 {
			return core.Decl{}, fmt.Errorf("quantum: %s: classical statements left after the circuit", c.Decl)
		}
		r, err := g.value(*s.resultQ, mapBit)
		if err != nil {
			return core.Decl{}, err
		}
		steps = append(steps, func(*core.Term) *core.Term { return r })
	} else if len(pending) > 0 {
		return core.Decl{}, fmt.Errorf("quantum: %s: a statement reads a bit the rewritten circuit does not measure", c.Decl)
	}
	var body *core.Term
	for i := len(steps) - 1; i >= 0; i-- {
		body = steps[i](body)
	}
	d := *s.decl
	d.Body = body
	return d, nil
}

type codegen struct {
	c       Circuit
	s       *source
	span    ir.Span
	wireVar []string
	bitVar  []string
	taken   map[string]bool
	next    int
}

func (g *codegen) fresh(base string) string {
	for {
		name := base + strconv.Itoa(g.next)
		g.next++
		if !g.taken[name] {
			g.taken[name] = true
			return name
		}
	}
}

func (g *codegen) v(name string, ty *core.Term) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: ty, Span: g.span}
}

// let binds name to value around the continuation.
func (g *codegen) let(name string, mult ir.Mult, ty, value *core.Term) func(*core.Term) *core.Term {
	return func(k *core.Term) *core.Term {
		return &core.Term{Kind: core.KLet, Span: value.Span, Type: g.s.resultTy,
			Binds: []*core.Binding{{Name: name, Mult: mult, Type: ty, Span: value.Span}}, Args: []*core.Term{value, k}}
	}
}

func (g *codegen) perform(op string, ty *core.Term, span ir.Span, args ...*core.Term) *core.Term {
	label := g.s.labels[op]
	if label == "" {
		label = "Quantum." + op
	}
	return &core.Term{Kind: core.KPerform, Name: label, Type: ty, Span: span, Args: args}
}

func (g *codegen) wire(w int) (*core.Term, error) {
	if g.wireVar[w] == "" {
		return nil, fmt.Errorf("quantum: %s: wire %d is used before it exists", g.c.Decl, w)
	}
	return g.v(g.wireVar[w], g.s.types.qubit), nil
}

// gate is the binding step of one circuit operation.
func (g *codegen) gate(gt Gate, flip map[int]bool) (func(*core.Term) *core.Term, error) {
	t := g.s.types
	span := gt.Span
	if span == (ir.Span{}) {
		span = g.span
	}
	switch gt.Name {
	case "alloc":
		name := g.fresh("_q")
		g.wireVar[gt.Qubits[0]] = name
		unit := &core.Term{Kind: core.KUnit, Type: &core.Term{Kind: core.KCon, Name: "Unit", Span: span}, Span: span}
		return g.let(name, ir.Linear, t.qubit, g.perform("qalloc", t.qubit, span, unit)), nil
	case "measure":
		q, err := g.wire(gt.Qubits[0])
		if err != nil {
			return nil, err
		}
		g.wireVar[gt.Qubits[0]] = ""
		m := g.perform("mz", t.boolean, span, q)
		name := g.fresh("_m")
		g.bitVar[gt.Bit] = name
		if !flip[gt.Bit] {
			return g.let(name, ir.Unrestricted, t.boolean, m), nil
		}
		raw := g.fresh("_m")
		neg := &core.Term{Kind: core.KIf, Type: t.boolean, Span: span, Args: []*core.Term{g.v(raw, t.boolean), g.boolLit(false), g.boolLit(true)}}
		first, second := g.let(raw, ir.Unrestricted, t.boolean, m), g.let(name, ir.Unrestricted, t.boolean, neg)
		return func(k *core.Term) *core.Term { return first(second(k)) }, nil
	}
	if gt.Name == "bell" {
		return g.bell(gt, span)
	}
	if !gt.Unitary() || arity[gt.Name] != len(gt.Qubits) {
		return nil, fmt.Errorf("quantum: %s: no operation for %s", g.c.Decl, gt.Name)
	}
	operands := make([]*core.Term, len(gt.Qubits))
	for i, q := range gt.Qubits {
		v, err := g.wire(q)
		if err != nil {
			return nil, err
		}
		operands[i] = v
	}
	resultTy := t.qubit
	if len(gt.Qubits) == 2 {
		resultTy = t.qubits
	}
	var value *core.Term = g.perform(gt.Name, resultTy, span, operands...)
	if gt.Cond != nil {
		bv := g.bitVar[gt.Cond.Bit]
		if bv == "" {
			return nil, fmt.Errorf("quantum: %s: gate %s is controlled by bit %d before its measurement", g.c.Decl, gt.Name, gt.Cond.Bit)
		}
		// The untaken branch passes the qubits through unchanged.
		idle := make([]*core.Term, len(gt.Qubits))
		for i, q := range gt.Qubits {
			idle[i] = g.v(g.wireVar[q], t.qubit)
		}
		var pass *core.Term = idle[0]
		if len(idle) == 2 {
			pass = g.both(idle[0], idle[1])
		}
		then, els := value, pass
		if !gt.Cond.Value {
			then, els = pass, value
		}
		value = &core.Term{Kind: core.KIf, Type: resultTy, Span: span, Args: []*core.Term{g.v(bv, t.boolean), then, els}}
	}
	if len(gt.Qubits) == 1 {
		name := g.fresh("_q")
		g.wireVar[gt.Qubits[0]] = name
		return g.let(name, ir.Linear, t.qubit, value), nil
	}
	return g.split(gt.Qubits, value, span), nil
}

// split matches a pair-valued term against Both, binding wires qs[0] and
// qs[1] to fresh variables around the continuation.
func (g *codegen) split(qs []int, value *core.Term, span ir.Span) func(*core.Term) *core.Term {
	t := g.s.types
	a, b := g.fresh("_q"), g.fresh("_q")
	g.wireVar[qs[0]], g.wireVar[qs[1]] = a, b
	pat := &core.Pattern{Kind: core.PatCtor, Name: t.both, Lit: t.both, Span: span, Args: []*core.Pattern{
		{Kind: core.PatVar, Name: a, Lit: a, Span: span}, {Kind: core.PatVar, Name: b, Lit: b, Span: span}}}
	return func(k *core.Term) *core.Term {
		return &core.Term{Kind: core.KMatch, Span: span, Type: g.s.resultTy, Args: []*core.Term{value},
			Cases: []*core.Case{{Pattern: pat, Body: k, Span: span}}}
	}
}

// bell creates a Bell pair: with Net.entangle between the wires' units
// when the function creates its pairs that way, else locally (two
// allocations, h and cnot), which is the same state.
func (g *codegen) bell(gt Gate, span ir.Span) (func(*core.Term) *core.Term, error) {
	t := g.s.types
	if label := g.s.labels["entangle"]; label != "" {
		ua, ub := g.c.Units[gt.Qubits[0]], g.c.Units[gt.Qubits[1]]
		if ua < 0 || ub < 0 {
			return nil, fmt.Errorf("quantum: %s: a Bell pair without units", g.c.Decl)
		}
		value := &core.Term{Kind: core.KPerform, Name: label, Type: t.qubits, Span: span, Args: []*core.Term{g.natLit(ua, span), g.natLit(ub, span)}}
		return g.split(gt.Qubits, value, span), nil
	}
	var steps []func(*core.Term) *core.Term
	for _, gate := range []Gate{
		{Name: "alloc", Qubits: gt.Qubits[:1], Span: span}, {Name: "alloc", Qubits: gt.Qubits[1:], Span: span},
		{Name: "h", Qubits: gt.Qubits[:1], Span: span}, {Name: "cnot", Qubits: gt.Qubits, Span: span},
	} {
		step, err := g.gate(gate, nil)
		if err != nil {
			return nil, err
		}
		steps = append(steps, step)
	}
	return func(k *core.Term) *core.Term {
		for i := len(steps) - 1; i >= 0; i-- {
			k = steps[i](k)
		}
		return k
	}, nil
}

func (g *codegen) natLit(n int, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "nat", Text: strconv.Itoa(n), Value: uint64(n),
		Type: &core.Term{Kind: core.KCon, Name: "Nat", Span: span}, Span: span}
}

func (g *codegen) both(a, b *core.Term) *core.Term {
	t := g.s.types
	return &core.Term{Kind: core.KApp, Type: t.qubits, Span: g.span,
		Args: []*core.Term{g.v(t.both, nil), a, b}}
}

func (g *codegen) boolLit(b bool) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "bool", Text: strconv.FormatBool(b), Type: g.s.types.boolean, Span: g.span}
}

// rebind binds the free variables of a statement that held circuit
// values to the variables now holding them.
func (g *codegen) rebind(st stmt, mapBit func(int) int) []func(*core.Term) *core.Term {
	var out []func(*core.Term) *core.Term
	for _, name := range slices.Sorted(maps.Keys(st.free)) {
		v := st.free[name]
		switch v.kind {
		case vBit:
			out = append(out, g.let(name, ir.Unrestricted, g.s.types.boolean, g.v(g.bitVar[mapBit(v.bit)], g.s.types.boolean)))
		case vWire:
			out = append(out, g.let(name, ir.Linear, g.s.types.qubit, g.v(g.wireVar[v.wires[0]], g.s.types.qubit)))
		case vPair:
			out = append(out, g.let(name, ir.Linear, g.s.types.qubits, g.both(g.v(g.wireVar[v.wires[0]], g.s.types.qubit), g.v(g.wireVar[v.wires[1]], g.s.types.qubit))))
		}
	}
	return out
}

// value is the term of a quantum result.
func (g *codegen) value(v val, mapBit func(int) int) (*core.Term, error) {
	switch v.kind {
	case vWire:
		return g.wire(v.wires[0])
	case vPair:
		a, err := g.wire(v.wires[0])
		if err != nil {
			return nil, err
		}
		b, err := g.wire(v.wires[1])
		if err != nil {
			return nil, err
		}
		return g.both(a, b), nil
	case vBit:
		return g.v(g.bitVar[mapBit(v.bit)], g.s.types.boolean), nil
	}
	return nil, fmt.Errorf("quantum: %s: the result is not a circuit value", g.c.Decl)
}
