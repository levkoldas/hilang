// Package quantum implements the quantum domain passes: circuit extraction
// from the qubit dataflow of HILANG functions over std::quantum, a
// state-vector simulator used as the proof oracle, distributed quantum
// computing (§43.3) and fault-tolerant compilation (§32.3).
//
// A circuit is a function performing `Quantum` operations of
// std::quantum. Its qubit parameters are the input wires in order; each
// `qalloc(())` adds a wire in |0⟩; a gate (h, x, y, z, s, sdg, t, tdg on
// one qubit, cnot, cz, swap on two) consumes its operands and binds its
// results to the same wires; `mz` measures a wire into the next classical
// bit. `if b then g(q) else q`, with b a measured bit, is a classically
// controlled gate. The function's remaining classical computation — lets
// over bits and constants, QEC decoder calls, and its result expression —
// is kept as written, so a rewritten circuit becomes CORE again (Function).
package quantum

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Gate is one circuit operation. Besides the gates and "measure", "alloc"
// adds a fresh wire in |0⟩.
type Gate struct {
	Name   string
	Qubits []int
	Bit    int      // measure: the classical bit written
	Cond   *Control // classically controlled: applied only when the bit has Value
	Span   ir.Span
}

// Control is a classical condition on a measured bit.
type Control struct {
	Bit   int
	Value bool
}

// Circuit is a gate list over wires 0..N-1 and classical bits 0..Bits-1.
type Circuit struct {
	Decl   string
	N      int
	Bits   int
	Inputs int // wires 0..Inputs-1 are the function's qubit parameters
	Gates  []Gate
	// Units places a wire on a processing unit (Net.entangle halves), -1
	// when the program does not say.
	Units []int
	// Pairs are the Bell pairs Net.entangle created.
	Pairs []BellPair
	// Decoders are the QEC decoder calls on measured syndromes.
	Decoders []Decoder
	// Dropped are the wires the function discards without measuring or
	// returning them; Origins is where each wire comes from (its parameter
	// or allocation).
	Dropped []int
	Origins []ir.Span
	src     *source
}

// BellPair is an entangled pair over units A and B on wires Wires.
type BellPair struct {
	A, B  int
	Wires [2]int
	Span  ir.Span
}

// Decoder is one `QEC.decode` of measured syndrome bits and the
// `QEC.correct` calls applying its result.
type Decoder struct {
	Syndrome []int // the measured bit of each syndrome element; -1 when not a measured bit
	Spans    []ir.Span
	Span     ir.Span
	Applied  bool
}

var arity = map[string]int{
	"h": 1, "x": 1, "y": 1, "z": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1, "measure": 1, "alloc": 1,
	"cnot": 2, "cz": 2, "swap": 2, "bell": 2,
}

// IsTwoQubit reports whether g is a gate on two existing qubits (a Bell
// pair's creation is not).
func (g Gate) IsTwoQubit() bool { return len(g.Qubits) == 2 && g.Name != "bell" }

// Clifford reports whether g is a Clifford gate (or a measurement).
func (g Gate) Clifford() bool { return g.Name != "t" && g.Name != "tdg" }

// Unitary reports whether g is a gate (not a measurement, an allocation
// or a Bell pair's creation).
func (g Gate) Unitary() bool { return g.Name != "measure" && g.Name != "alloc" && g.Name != "bell" }

// DiagCode is the diagnostic code of a malformed or rejected circuit.
const DiagCode = "domain-quantum"

// The std::quantum declarations a circuit is read against.
const (
	QubitType  = "std::quantum::Qubit"
	QubitsType = "std::quantum::Qubits"
	BothCtor   = "std::quantum::Both"
	CodeType   = "std::quantum::QCode"
)

// Extract returns the circuit of every declaration that performs
// std::quantum `Quantum` (or `Net`) operations and is not itself called by
// another such declaration (a callee's gates are inlined into its
// callers' circuits). A qubit used after it was consumed, a qubit flowing
// into a construct the circuit model does not have, and other effects in
// a circuit are reported at their source span.
func Extract(v *domains.View) ([]Circuit, error) {
	if !stdQuantum(v) {
		return nil, nil
	}
	quantumDecls := map[string]bool{}
	for _, t := range v.Traces {
		if slices.ContainsFunc(t.Events, func(e domains.Event) bool { return e.Effect == "Quantum" || e.Op == "entangle" }) {
			quantumDecls[t.Decl] = true
		}
	}
	called := map[string]bool{}
	for name := range quantumDecls {
		walk(v.Decl(name).Body, func(t *core.Term) {
			if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar && quantumDecls[t.Args[0].Name] && t.Args[0].Name != name {
				called[t.Args[0].Name] = true
			}
		})
	}
	var out []Circuit
	for _, t := range v.Traces {
		if !quantumDecls[t.Decl] || called[t.Decl] {
			continue
		}
		c, err := extractCircuit(v, v.Decl(t.Decl))
		if err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, nil
}

// stdQuantum reports whether the module's Quantum effect is std::quantum's
// (its qubits are std::quantum::Qubit).
func stdQuantum(v *domains.View) bool {
	e := v.Effect("Quantum")
	if e == nil {
		return false
	}
	for _, op := range e.Ops {
		if op != nil && op.Name == "qalloc" {
			return op.Type != nil && op.Type.Kind == core.KPi && len(op.Type.Args) > 0 && conName(op.Type.Args[0]) == QubitType
		}
	}
	return false
}

func conName(t *core.Term) string {
	for t != nil && (t.Kind == core.KComputation || t.Kind == core.KMult || t.Kind == core.KGradeAnn) && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil || t.Kind != core.KCon {
		return ""
	}
	return t.Name
}

func walk(t *core.Term, f func(*core.Term)) {
	if t == nil {
		return
	}
	f(t)
	for _, a := range t.Args {
		walk(a, f)
	}
	for _, c := range t.Cases {
		if c != nil {
			walk(c.Body, f)
		}
	}
}

// valKind classifies what a variable of a circuit function holds.
type valKind uint8

const (
	vClassical valKind = iota // no quantum data
	vWire
	vPair
	vBit
	vDecode // the result of a QEC.decode
)

type val struct {
	kind  valKind
	wires [2]int
	bit   int
	dec   int // vDecode: the decoder index
}

// source is what code generation needs of the function a circuit came
// from: its parameters, the wire each input parameter feeds, the
// classical statements and the result expression with the circuit values
// their variables held.
type source struct {
	decl     *core.Decl
	inputs   []string // the parameter of each input wire
	labels   map[string]string
	types    types
	stmts    []stmt // classical lets in order, then the result (name "")
	resultQ  *val   // the result when it is a quantum value itself
	resultTy *core.Term
}

// stmt is a classical let (or the result, with no binder) with the
// circuit values its free variables held; code generation places it
// after the measurements of the bits it reads.
type stmt struct {
	bind  *core.Binding
	value *core.Term
	free  map[string]val
}

type types struct {
	qubit, qubits, boolean *core.Term
	both                   string
}

type extractor struct {
	v        *domains.View
	c        *Circuit
	src      *source
	live     map[int]bool
	depth    int
	inBranch bool
}

func extractCircuit(v *domains.View, d *core.Decl) (Circuit, error) {
	c := Circuit{Decl: d.Name}
	x := &extractor{v: v, c: &c, live: map[int]bool{},
		src: &source{decl: d, labels: map[string]string{}, resultTy: d.Result}}
	x.src.types = types{
		qubit:   &core.Term{Kind: core.KCon, Name: QubitType, Span: d.Span},
		qubits:  &core.Term{Kind: core.KCon, Name: QubitsType, Span: d.Span},
		boolean: &core.Term{Kind: core.KCon, Name: "Bool", Span: d.Span},
		both:    BothCtor,
	}
	env := map[string]val{}
	for _, p := range d.Params {
		if conName(p.Type) == QubitType {
			w := x.wire(-1, p.Span)
			c.Inputs++
			x.src.inputs = append(x.src.inputs, p.Name)
			env[p.Name] = val{kind: vWire, wires: [2]int{w}}
			continue
		}
		if strings.Contains(fmt.Sprint(p.Type), QubitType) {
			return c, domains.Diagnostic(DiagCode, p.Span, "%s: parameter %s holds qubits inside %s; a circuit takes its qubits as Qubit parameters", d.Name, p.Name, p.Type)
		}
		env[p.Name] = val{kind: vClassical}
	}
	if err := x.body(d.Body, env); err != nil {
		return c, err
	}
	// The result owns the qubits it returns.
	if r := x.src.resultQ; r != nil && (r.kind == vWire || r.kind == vPair) {
		x.live[r.wires[0]] = false
		if r.kind == vPair {
			x.live[r.wires[1]] = false
		}
	}
	for _, st := range x.src.stmts {
		for _, v := range st.free {
			if v.kind == vWire || v.kind == vPair {
				x.live[v.wires[0]] = false
				if v.kind == vPair {
					x.live[v.wires[1]] = false
				}
			}
		}
	}
	for w := range c.N {
		if x.live[w] {
			c.Dropped = append(c.Dropped, w)
		}
	}
	c.src = x.src
	return c, nil
}

func (x *extractor) wire(unit int, origin ir.Span) int {
	w := x.c.N
	x.c.N++
	x.c.Units = append(x.c.Units, unit)
	x.c.Origins = append(x.c.Origins, origin)
	x.live[w] = true
	return w
}

func (x *extractor) gate(g Gate) {
	x.c.Gates = append(x.c.Gates, g)
}

func (x *extractor) diag(span ir.Span, format string, args ...any) error {
	return domains.Diagnostic(DiagCode, span, "%s: "+format, append([]any{x.c.Decl}, args...)...)
}

// body reads the statements of a circuit function: lets, pair matches,
// then the result.
func (x *extractor) body(t *core.Term, env map[string]val) error {
	for {
		switch {
		case t != nil && t.Kind == core.KLet && len(t.Args) == 2 && len(t.Binds) > 0:
			b := t.Binds[0]
			if dec, ok, err := x.qec(t.Args[0], env); ok || err != nil {
				if err != nil {
					return err
				}
				x.classical(b, t.Args[0], env)
				env = with(env, b.Name, dec)
				t = t.Args[1]
				continue
			}
			if !x.quantum(t.Args[0]) && !x.mentionsWire(t.Args[0], env) {
				x.classical(b, t.Args[0], env)
				// A name bound to another names the same value: an alias
				// of a measured bit is that bit, of a decoder result that
				// result.
				v := val{kind: vClassical}
				if a := t.Args[0]; a.Kind == core.KVar {
					if aliased, ok := env[a.Name]; ok {
						v = aliased
					}
				}
				env = with(env, b.Name, v)
				t = t.Args[1]
				continue
			}
			r, err := x.expr(t.Args[0], env)
			if err != nil {
				return err
			}
			env = with(env, b.Name, r)
			t = t.Args[1]
		case t != nil && t.Kind == core.KMatch && len(t.Args) == 1 && len(t.Cases) == 1 && x.pairPattern(t.Cases[0].Pattern):
			r, err := x.expr(t.Args[0], env)
			if err != nil {
				return err
			}
			if r.kind != vPair {
				return x.diag(t.Args[0].Span, "only a two-qubit gate's result is matched against Both")
			}
			p := t.Cases[0].Pattern.Args
			env = with(with(env, p[0].Name, val{kind: vWire, wires: [2]int{r.wires[0]}}), p[1].Name, val{kind: vWire, wires: [2]int{r.wires[1]}})
			t = t.Cases[0].Body
		default:
			if t == nil {
				return x.diag(x.src.decl.Span, "has no body")
			}
			if !x.quantum(t) && !x.mentionsWire(t, env) {
				x.src.stmts = append(x.src.stmts, stmt{value: t, free: x.freeVals(t, env)})
				return nil
			}
			r, err := x.expr(t, env)
			if err != nil {
				return err
			}
			x.src.resultQ = &r
			return nil
		}
	}
}

func with(env map[string]val, name string, v val) map[string]val {
	out := make(map[string]val, len(env)+1)
	for k, x := range env {
		out[k] = x
	}
	out[name] = v
	return out
}

func (x *extractor) pairPattern(p *core.Pattern) bool {
	return p != nil && p.Kind == core.PatCtor && p.Name == BothCtor && len(p.Args) == 2 &&
		p.Args[0].Kind == core.PatVar && p.Args[1].Kind == core.PatVar
}

// classical records a classical let after the circuit so far.
func (x *extractor) classical(b *core.Binding, value *core.Term, env map[string]val) {
	x.src.stmts = append(x.src.stmts, stmt{bind: b, value: value, free: x.freeVals(value, env)})
}

// quantum reports whether t performs an operation of the circuit effects
// other than QEC's classical decoder calls.
func (x *extractor) quantum(t *core.Term) bool {
	found := false
	walk(t, func(s *core.Term) {
		if s.Kind == core.KPerform {
			switch core.OperationEffect(s.Name) {
			case "Quantum", "Net":
				found = true
			}
		}
	})
	return found
}

// mentions reports whether t reads a variable holding a qubit, pair,
// measured bit or decoder result.
func (x *extractor) mentions(t *core.Term, env map[string]val) bool {
	for _, v := range x.freeVals(t, env) {
		if v.kind != vClassical {
			return true
		}
	}
	return false
}

func (x *extractor) mentionsWire(t *core.Term, env map[string]val) bool {
	for _, v := range x.freeVals(t, env) {
		if v.kind == vWire || v.kind == vPair {
			return true
		}
	}
	return false
}

// freeVals maps the free variables of t that env binds to their values.
func (x *extractor) freeVals(t *core.Term, env map[string]val) map[string]val {
	out := map[string]val{}
	var visit func(t *core.Term, bound map[string]bool)
	visit = func(t *core.Term, bound map[string]bool) {
		if t == nil {
			return
		}
		if t.Kind == core.KVar {
			if v, ok := env[t.Name]; ok && !bound[t.Name] {
				out[t.Name] = v
			}
			return
		}
		inner := bound
		if len(t.Binds) > 0 && (t.Kind == core.KLam || t.Kind == core.KLet) {
			inner = cloneSet(bound)
			for _, b := range t.Binds {
				if b != nil {
					inner[b.Name] = true
				}
			}
		}
		for i, a := range t.Args {
			if t.Kind == core.KLet && i == 0 {
				visit(a, bound)
				continue
			}
			visit(a, inner)
		}
		for _, c := range t.Cases {
			if c == nil {
				continue
			}
			cb := cloneSet(inner)
			for _, n := range patternNames(c.Pattern, nil) {
				cb[n] = true
			}
			visit(c.Body, cb)
		}
	}
	visit(t, map[string]bool{})
	return out
}

func cloneSet(m map[string]bool) map[string]bool {
	out := make(map[string]bool, len(m)+1)
	for k, v := range m {
		out[k] = v
	}
	return out
}

func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternNames(a, out)
	}
	return out
}

// qec reads a QEC decoder call: `decode(syndrome)` with every syndrome
// element a measured bit, and `correct(d)` of a decoder result d.
func (x *extractor) qec(t *core.Term, env map[string]val) (val, bool, error) {
	if t.Kind != core.KPerform || core.OperationEffect(t.Name) != "QEC" || len(t.Args) != 1 {
		return val{}, false, nil
	}
	switch core.OperationName(t.Name) {
	case "decode":
		d := Decoder{Span: t.Span}
		for l := t.Args[0]; ; {
			if l.Kind == core.KApp && len(l.Args) >= 3 && l.Args[0].Kind == core.KVar && strings.HasSuffix(l.Args[0].Name, "Cons") {
				// Cons [type] head tail: the runtime arguments are the last two.
				e := l.Args[len(l.Args)-2]
				bit := -1
				if e.Kind == core.KVar {
					if v, ok := env[e.Name]; ok && v.kind == vBit {
						bit = v.bit
					}
				}
				d.Syndrome = append(d.Syndrome, bit)
				d.Spans = append(d.Spans, e.Span)
				l = l.Args[len(l.Args)-1]
				continue
			}
			if l.Kind == core.KVar && strings.HasSuffix(l.Name, "Nil") || l.Kind == core.KApp && len(l.Args) > 0 && l.Args[0].Kind == core.KVar && strings.HasSuffix(l.Args[0].Name, "Nil") {
				break
			}
			return val{}, true, x.diag(l.Span, "the syndrome of decode is a list of measured bits written out with Cons and Nil")
		}
		x.c.Decoders = append(x.c.Decoders, d)
		return val{kind: vDecode, dec: len(x.c.Decoders) - 1}, true, nil
	case "correct":
		a := t.Args[0]
		if a.Kind == core.KVar {
			if v, ok := env[a.Name]; ok && v.kind == vDecode {
				x.c.Decoders[v.dec].Applied = true
				return val{kind: vClassical}, true, nil
			}
		}
		return val{}, true, x.diag(a.Span, "correct applies a decoder's result: its argument must be bound to a decode of measured syndrome bits")
	}
	return val{}, false, nil
}

// consume takes the wire a variable holds.
func (x *extractor) consume(t *core.Term, env map[string]val) (int, error) {
	if t.Kind != core.KVar {
		r, err := x.expr(t, env)
		if err != nil {
			return 0, err
		}
		if r.kind != vWire {
			return 0, x.diag(t.Span, "a gate operand is a qubit")
		}
		x.live[r.wires[0]] = false
		return r.wires[0], nil
	}
	v, ok := env[t.Name]
	if !ok || v.kind != vWire {
		return 0, x.diag(t.Span, "gate operand %s is not a qubit of the circuit", t.Name)
	}
	if !x.live[v.wires[0]] {
		return 0, x.diag(t.Span, "qubit %s (wire %d) is used after it was consumed: a qubit cannot be cloned", t.Name, v.wires[0])
	}
	x.live[v.wires[0]] = false
	return v.wires[0], nil
}

// expr evaluates a quantum expression: a variable, a performed operation,
// a classically controlled gate, a Both pair or an inlined call. The
// qubits of its value are live: owned by whatever binds it.
func (x *extractor) expr(t *core.Term, env map[string]val) (val, error) {
	r, err := x.operation(t, env)
	if err == nil && (r.kind == vWire || r.kind == vPair) {
		x.live[r.wires[0]] = true
		if r.kind == vPair {
			x.live[r.wires[1]] = true
		}
	}
	return r, err
}

func (x *extractor) operation(t *core.Term, env map[string]val) (val, error) {
	switch t.Kind {
	case core.KVar:
		v, ok := env[t.Name]
		if !ok {
			return val{}, x.diag(t.Span, "%s is not a value of the circuit", t.Name)
		}
		switch v.kind {
		case vWire:
			if _, err := x.consume(t, env); err != nil {
				return val{}, err
			}
		case vPair:
			for _, w := range v.wires {
				if !x.live[w] {
					return val{}, x.diag(t.Span, "qubit pair %s is used after it was consumed", t.Name)
				}
				x.live[w] = false
			}
		}
		return v, nil
	case core.KPerform:
		return x.perform(t, env)
	case core.KIf:
		return x.controlled(t, env)
	case core.KApp:
		if len(t.Args) == 3 && t.Args[0].Kind == core.KVar && t.Args[0].Name == BothCtor {
			a, err := x.consume(t.Args[1], env)
			if err != nil {
				return val{}, err
			}
			b, err := x.consume(t.Args[2], env)
			if err != nil {
				return val{}, err
			}
			return val{kind: vPair, wires: [2]int{a, b}}, nil
		}
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			if d := x.v.Decl(t.Args[0].Name); d != nil && d.Kind == "fn" && d.Body != nil {
				return x.inline(t, d, env)
			}
		}
	}
	return val{}, x.diag(t.Span, "a qubit flows into a %s, which a circuit does not have: qubits pass through gates, measurements, Both pairs, classically controlled gates and calls of circuit functions", kindName(t.Kind))
}

func kindName(k core.TermKind) string {
	switch k {
	case core.KMatch:
		return "match"
	case core.KLam:
		return "function"
	case core.KProd:
		return "tuple"
	case core.KPrim:
		return "primitive operation"
	case core.KHandle:
		return "handler"
	}
	return "term"
}

// perform reads one gate, measurement, allocation or Bell-pair creation.
func (x *extractor) perform(t *core.Term, env map[string]val) (val, error) {
	eff, op := core.OperationEffect(t.Name), core.OperationName(t.Name)
	if eff == "Net" && op == "entangle" {
		if x.inBranch {
			return val{}, x.diag(t.Span, "entangle under a classical condition")
		}
		units := [2]int{}
		for i, a := range t.Args {
			u, ok := x.v.Eval(a)
			if !ok || (u.Kind != domains.VNat && u.Kind != domains.VInt) || u.Int < 0 || i > 1 {
				return val{}, x.diag(a.Span, "entangle takes two constant unit numbers")
			}
			units[i] = int(u.Int)
		}
		x.src.labels["entangle"] = t.Name
		a, b := x.wire(units[0], t.Span), x.wire(units[1], t.Span)
		x.gate(Gate{Name: "bell", Qubits: []int{a, b}, Span: t.Span})
		x.c.Pairs = append(x.c.Pairs, BellPair{A: units[0], B: units[1], Wires: [2]int{a, b}, Span: t.Span})
		return val{kind: vPair, wires: [2]int{a, b}}, nil
	}
	if eff != "Quantum" {
		return val{}, x.diag(t.Span, "performs %s, which is not an operation of a circuit", t.Name)
	}
	x.src.labels[op] = t.Name
	switch op {
	case "qalloc":
		if x.inBranch {
			return val{}, x.diag(t.Span, "qalloc under a classical condition")
		}
		w := x.wire(-1, t.Span)
		x.gate(Gate{Name: "alloc", Qubits: []int{w}, Span: t.Span})
		return val{kind: vWire, wires: [2]int{w}}, nil
	case "mz":
		if x.inBranch {
			return val{}, x.diag(t.Span, "a measurement under a classical condition")
		}
		w, err := x.consume(t.Args[0], env)
		if err != nil {
			return val{}, err
		}
		b := x.c.Bits
		x.c.Bits++
		x.gate(Gate{Name: "measure", Qubits: []int{w}, Bit: b, Span: t.Span})
		return val{kind: vBit, bit: b}, nil
	}
	n, ok := arity[op]
	if !ok || len(t.Args) != n {
		return val{}, x.diag(t.Span, "%s is not a gate", t.Name)
	}
	g := Gate{Name: op, Span: t.Span}
	for _, a := range t.Args {
		w, err := x.consume(a, env)
		if err != nil {
			return val{}, err
		}
		g.Qubits = append(g.Qubits, w)
	}
	x.gate(g)
	if n == 2 {
		return val{kind: vPair, wires: [2]int{g.Qubits[0], g.Qubits[1]}}, nil
	}
	return val{kind: vWire, wires: [2]int{g.Qubits[0]}}, nil
}

// controlled reads `if b then e₁ else e₂` over a measured bit b, whose
// branches apply gates to the same qubits: the gates of e₁ run when b is
// true, those of e₂ when it is false.
func (x *extractor) controlled(t *core.Term, env map[string]val) (val, error) {
	if len(t.Args) != 3 || t.Args[0].Kind != core.KVar || env[t.Args[0].Name].kind != vBit {
		return val{}, x.diag(t.Span, "a conditional over qubits tests a measured bit variable")
	}
	if x.inBranch {
		return val{}, x.diag(t.Span, "nested classical control")
	}
	bit := env[t.Args[0].Name].bit
	live := make(map[int]bool, len(x.live))
	for k, v := range x.live {
		live[k] = v
	}
	var results [2]val
	var after [2]map[int]bool
	x.inBranch = true
	defer func() { x.inBranch = false }()
	for arm := range 2 {
		x.live = make(map[int]bool, len(live))
		for k, v := range live {
			x.live[k] = v
		}
		from := len(x.c.Gates)
		r, err := x.expr(t.Args[1+arm], env)
		if err != nil {
			return val{}, err
		}
		for i := from; i < len(x.c.Gates); i++ {
			x.c.Gates[i].Cond = &Control{Bit: bit, Value: arm == 0}
		}
		results[arm], after[arm] = r, x.live
	}
	if results[0] != results[1] || !equalLive(after[0], after[1]) {
		return val{}, x.diag(t.Span, "the branches of a classically controlled gate act on different qubits")
	}
	return results[0], nil
}

func equalLive(a, b map[int]bool) bool {
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	for k, v := range b {
		if a[k] != v {
			return false
		}
	}
	return true
}

// inline reads a call of another circuit function: its qubit parameters
// take the argument wires and its body must be a quantum expression.
func (x *extractor) inline(t *core.Term, d *core.Decl, env map[string]val) (val, error) {
	if x.depth > 32 {
		return val{}, x.diag(t.Span, "circuit calls nest deeper than 32 (recursion)")
	}
	args := t.Args[1:]
	if len(args) != len(d.Params) {
		return val{}, x.diag(t.Span, "%s is applied partially", d.Name)
	}
	inner := map[string]val{}
	for i, p := range d.Params {
		if conName(p.Type) == QubitType {
			w, err := x.consume(args[i], env)
			if err != nil {
				return val{}, err
			}
			x.live[w] = true
			inner[p.Name] = val{kind: vWire, wires: [2]int{w}}
			continue
		}
		if x.mentions(args[i], env) {
			return val{}, x.diag(args[i].Span, "a circuit value passed as classical argument %s of %s", p.Name, d.Name)
		}
		if _, ok := x.v.Eval(args[i]); !ok {
			return val{}, x.diag(args[i].Span, "classical argument %s of the inlined circuit %s is not a constant", p.Name, d.Name)
		}
		inner[p.Name] = val{kind: vClassical}
	}
	x.depth++
	defer func() { x.depth-- }()
	b := d.Body
	for b != nil && b.Kind == core.KLet && len(b.Args) == 2 && len(b.Binds) > 0 && (x.quantum(b.Args[0]) || x.mentions(b.Args[0], inner)) {
		r, err := x.expr(b.Args[0], inner)
		if err != nil {
			return val{}, err
		}
		inner = with(inner, b.Binds[0].Name, r)
		b = b.Args[1]
	}
	if b == nil || !x.quantum(b) && !x.mentionsWire(b, inner) {
		return val{}, x.diag(t.Span, "the inlined circuit %s must end in a quantum operation or qubit", d.Name)
	}
	return x.expr(b, inner)
}

// Network is the quantum interconnect of processing units.
type Network struct {
	Units int
	Links map[[2]int]bool
}

// ExtractNetwork collects the `Net.link(a, b)` links of the program. A
// program that performs no Net operation runs on one processing unit: its
// circuits are not distributed, so no TeleGate or Bell pair is added. A
// program that entangles across units without declaring any link has the
// two units 0 and 1 joined by one link.
func ExtractNetwork(p *domains.View) (Network, error) {
	n := Network{Links: map[[2]int]bool{}}
	networked := false
	for _, t := range p.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Net" {
				continue
			}
			networked = true
			if ev.Op != "link" {
				continue
			}
			if len(ev.Values) != 2 {
				return n, domains.Diagnostic(DiagCode, ev.Span, "%s: link takes two units", t.Decl)
			}
			var u [2]int
			for i, a := range ev.Values {
				if a.Kind != domains.VNat && a.Kind != domains.VInt || a.Int < 0 || a.Int > 1<<10 {
					return n, domains.Diagnostic(DiagCode, a.Span, "%s: a unit is a constant number below 1024, not %s", t.Decl, a.Kind)
				}
				u[i] = int(a.Int)
			}
			if u[0] == u[1] {
				return n, domains.Diagnostic(DiagCode, ev.Span, "%s: a link joins two different units", t.Decl)
			}
			n.Links[link(u[0], u[1])] = true
			n.Units = max(n.Units, u[0]+1, u[1]+1)
		}
	}
	switch {
	case !networked:
		n.Units = 1
	case len(n.Links) == 0:
		n.Units = 2
		n.Links[link(0, 1)] = true
	}
	return n, nil
}

func link(a, b int) [2]int {
	if a > b {
		a, b = b, a
	}
	return [2]int{a, b}
}

// Distances returns all-pairs hop distances (Floyd–Warshall); unreachable
// pairs get Units.
func (n Network) Distances() [][]int {
	d := make([][]int, n.Units)
	for i := range d {
		d[i] = make([]int, n.Units)
		for j := range d[i] {
			switch {
			case i == j:
			case n.Links[link(i, j)]:
				d[i][j] = 1
			default:
				d[i][j] = n.Units
			}
		}
	}
	for k := range n.Units {
		for i := range n.Units {
			for j := range n.Units {
				d[i][j] = min(d[i][j], d[i][k]+d[k][j])
			}
		}
	}
	return d
}

// Layers assigns each gate its ASAP layer: one more than the latest layer
// of an earlier gate sharing a qubit or reading a bit it depends on.
func (c Circuit) Layers() []int {
	last := make([]int, c.N)
	for i := range last {
		last[i] = -1
	}
	bitAt := make([]int, c.Bits)
	out := make([]int, len(c.Gates))
	for i, g := range c.Gates {
		l := 0
		for _, q := range g.Qubits {
			l = max(l, last[q]+1)
		}
		if g.Cond != nil {
			l = max(l, bitAt[g.Cond.Bit]+1)
		}
		out[i] = l
		for _, q := range g.Qubits {
			last[q] = l
		}
		if g.Name == "measure" {
			bitAt[g.Bit] = l
		}
	}
	return out
}
