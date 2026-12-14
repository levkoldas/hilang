package hls

import (
	"encoding/json"
	"fmt"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// CheckSecurity checks the hardware effect discipline ("rewire-effect-
// verify"): taint from the inputs labelled secret propagates through the
// dataflow, and a public output must stay untainted. Because the schedule
// is static, timing never depends on data, so the check covers timing
// channels too. A leak is reported at the first operation that combines
// secret data on its way to the output.
func (d Design) CheckSecurity() error {
	if d.HighResult || len(d.High) == 0 {
		return nil
	}
	tainted := map[string]bool{}
	for x := range d.High {
		tainted[x] = true
	}
	var entry []int // operations reading a secret input directly
	for i, n := range d.Nodes {
		for _, a := range n.Args {
			if tainted[a] {
				if d.High[a] {
					entry = append(entry, i)
				}
				tainted[n.Name] = true
			}
		}
	}
	out := d.Outputs[0]
	if !tainted[out] {
		return nil
	}
	// The output's ancestors, so the reported entry lies on a path to it.
	reaches := map[string]bool{out: true}
	for i := len(d.Nodes) - 1; i >= 0; i-- {
		if reaches[d.Nodes[i].Name] {
			for _, a := range d.Nodes[i].Args {
				reaches[a] = true
			}
		}
	}
	for _, i := range entry {
		if n := d.Nodes[i]; reaches[n.Name] {
			var secret []string
			for _, a := range n.Args {
				if d.High[a] && !slices.Contains(secret, a) {
					secret = append(secret, a)
				}
			}
			return domains.Diagnostic(DiagCode, d.Spans[n.Name], "%s: secret %v flows here into the public result", d.Decl, secret)
		}
	}
	return domains.Diagnostic(DiagCode, d.Span, "%s: secret data flows into the public result", d.Decl)
}

// Operand is a source of a register transfer: an input, a constant or a
// register, as Kind says.
type Operand struct {
	Kind     string // "input", "const" or "register"
	Input    string
	Const    uint64
	Register int
}

// MarshalJSON writes the operand's kind and its one value.
func (o Operand) MarshalJSON() ([]byte, error) {
	switch o.Kind {
	case "input":
		return json.Marshal(map[string]any{"input": o.Input})
	case "const":
		return json.Marshal(map[string]any{"const": strconv.FormatUint(o.Const, 10)})
	}
	return json.Marshal(map[string]any{"register": o.Register})
}

// Action is one register transfer of a Mealy state: instance Instance of
// unit class Unit completes operation Node and writes its result to
// register Dest.
type Action struct {
	Unit     string    `json:"unit"`
	Instance int       `json:"instance"`
	Node     string    `json:"node"`
	Op       string    `json:"op"`
	Dest     int       `json:"dest"`
	Srcs     []Operand `json:"srcs"`
}

// Mealy is the cycle-accurate controller and datapath ("device-calc-
// lower"): one state per cycle, each firing the register transfers of the
// operations completing in it; all of a state's sources are read before
// any of its destinations is written. The output is read from register
// Output after the last state.
type Mealy struct {
	Module    string     `json:"module"`
	Inputs    []string   `json:"inputs"`
	Registers int        `json:"registers"`
	States    [][]Action `json:"states"`
	Output    int        `json:"output"`
}

var classOp = map[string]string{"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^"}

// LowerMealy builds the Mealy machine of a scheduled, bound design.
func (d Design) LowerMealy(s Schedule, b Binding) Mealy {
	m := Mealy{Module: d.Decl, Inputs: d.Inputs, Registers: b.RegCount, States: make([][]Action, s.Latency)}
	for c := range m.States {
		m.States[c] = []Action{}
	}
	for i, n := range d.Nodes {
		end := s.Start[i] + d.Units[n.Class].Latency - 1
		a := Action{Unit: n.Class, Instance: b.Instance[i], Node: n.Name, Op: classOp[n.Class], Dest: b.Registers[i]}
		for _, x := range n.Args {
			switch j, isNode := d.index[x]; {
			case isNode:
				a.Srcs = append(a.Srcs, Operand{Kind: "register", Register: b.Registers[j]})
			default:
				if v, isConst := d.Consts[x]; isConst {
					a.Srcs = append(a.Srcs, Operand{Kind: "const", Const: v})
				} else {
					a.Srcs = append(a.Srcs, Operand{Kind: "input", Input: x})
				}
			}
		}
		m.States[end] = append(m.States[end], a)
	}
	m.Output = b.Registers[d.index[d.Outputs[0]]]
	return m
}

// Run executes the machine on its inputs.
func (m Mealy) Run(inputs map[string]uint64) (uint64, error) {
	regs := make([]uint64, max(m.Registers, 1))
	next := make([]uint64, 0, 8)
	for c, acts := range m.States {
		next = next[:0]
		for _, a := range acts {
			var acc uint64
			for k, src := range a.Srcs {
				var v uint64
				switch src.Kind {
				case "register":
					v = regs[src.Register]
				case "const":
					v = src.Const
				case "input":
					x, ok := inputs[src.Input]
					if !ok {
						return 0, fmt.Errorf("hls: mealy %s: state %d reads unknown input %s", m.Module, c, src.Input)
					}
					v = x
				}
				if k == 0 {
					acc = v
					continue
				}
				switch a.Op {
				case "+":
					acc += v
				case "-":
					acc -= v
				case "*":
					acc *= v
				case "&":
					acc &= v
				case "|":
					acc |= v
				case "^":
					acc ^= v
				}
			}
			next = append(next, acc)
		}
		for k, a := range acts {
			regs[a.Dest] = next[k]
		}
	}
	return regs[m.Output], nil
}

// CheckMealy runs the machine against the design's dataflow on
// pseudorandom inputs.
func (d Design) CheckMealy(m Mealy) error {
	val := map[string]uint64{}
	x := uint64(0x9E3779B97F4A7C15)
	for trial := range 32 {
		clear(val)
		in := make(map[string]uint64, len(d.Inputs))
		for _, name := range d.Inputs {
			x ^= x << 13
			x ^= x >> 7
			x ^= x << 17
			v := x
			if trial == 0 {
				v = 0
			}
			in[name], val[name] = v, v
		}
		got, err := m.Run(in)
		if err != nil {
			return err
		}
		d.runDataflow(val)
		if want := val[d.Outputs[0]]; got != want {
			return fmt.Errorf("hls: %s: the Mealy machine computes %d, the design %d, on %v", d.Decl, got, want, in)
		}
	}
	return nil
}

// FSM is a controller extracted from an `@[fsm]` function: a total
// function from a state and inputs over enumerations (data types of
// constant constructors) or Bool to the next state.
type FSM struct {
	Decl   string
	Span   ir.Span
	States []string   // the state type's constructors, numbered in order
	Inputs [][]string // per input parameter, its values in order
	// Next is the next state's number per state and input combination,
	// the first input varying slowest.
	Next []int
}

// ExtractFSMs evaluates every `@[fsm]` function on all states and inputs
// ("fsm-extract"): the transition table is the function's, so it is
// deterministic and complete by construction.
func ExtractFSMs(v *domains.View) ([]FSM, error) {
	var out []FSM
	for _, d := range v.Attributed("fsm") {
		f, err := extractFSM(v, d)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, nil
}

// values lists the values of a finite type as CORE terms and names.
func values(v *domains.View, t *core.Term) ([]*core.Term, []string, bool) {
	if t == nil || t.Kind != core.KCon || len(t.Args) != 0 {
		return nil, nil, false
	}
	if t.Name == "Bool" {
		lit := func(b string) *core.Term { return &core.Term{Kind: core.KLit, Name: "bool", Text: b, Type: t} }
		return []*core.Term{lit("false"), lit("true")}, []string{"false", "true"}, true
	}
	d := v.Decl(t.Name)
	if d == nil || d.Kind != "data" || len(d.Ctors) == 0 {
		return nil, nil, false
	}
	var terms []*core.Term
	var names []string
	for _, c := range d.Ctors {
		if c.Type != nil && c.Type.Kind == core.KPi {
			return nil, nil, false
		}
		terms = append(terms, &core.Term{Kind: core.KVar, Name: c.Name, Type: t})
		names = append(names, c.Name)
	}
	return terms, names, true
}

func extractFSM(v *domains.View, d *core.Decl) (FSM, error) {
	f := FSM{Decl: d.Name, Span: d.Span}
	bad := func(format string, args ...any) error {
		return domains.Diagnostic(DiagCode, d.Span, "%s: "+format, append([]any{d.Name}, args...)...)
	}
	if len(d.Params) < 1 || d.Body == nil {
		return f, bad("an FSM is a function of its state")
	}
	stateTerms, states, ok := values(v, d.Params[0].Type)
	if !ok || d.Result == nil || d.Result.String() != d.Params[0].Type.String() {
		return f, bad("an FSM maps a state of an enumeration to the next state of the same type")
	}
	f.States = states
	domain := [][]*core.Term{stateTerms}
	for _, p := range d.Params[1:] {
		terms, names, ok := values(v, p.Type)
		if !ok {
			return f, domains.Diagnostic(DiagCode, p.Span, "%s: input %s has type %s; FSM inputs are enumerations or Bool", d.Name, p.Name, p.Type)
		}
		domain = append(domain, terms)
		f.Inputs = append(f.Inputs, names)
	}
	index := map[string]int{}
	for i, s := range states {
		index[s] = i
	}
	args := make([]*core.Term, len(domain))
	var walk func(k int) error
	walk = func(k int) error {
		if k == len(domain) {
			call := &core.Term{Kind: core.KApp, Args: append([]*core.Term{{Kind: core.KVar, Name: d.Name}}, args...)}
			r, ok := v.Eval(call)
			if !ok || r.Kind != domains.VCtor {
				return bad("cannot evaluate %s", call)
			}
			f.Next = append(f.Next, index[r.Name])
			return nil
		}
		for _, t := range domain[k] {
			args[k] = t
			if err := walk(k + 1); err != nil {
				return err
			}
		}
		return nil
	}
	return f, walk(0)
}

// Code is the FSM as a synthesizable binary-encoded CORE function
// `<name>_encoded (s : Int) (x₁ : Int) … : Int`: states and input values
// are numbered in declaration order (false 0, true 1) and the body is a
// decision table over the numbers. Every term carries its type and the
// function's span.
func (f FSM) Code() core.Decl {
	span := f.Span
	intT := func() *core.Term { return &core.Term{Kind: core.KCon, Name: "Int", Span: span} }
	boolT := &core.Term{Kind: core.KCon, Name: "Bool", Span: span}
	v := func(n string) *core.Term { return &core.Term{Kind: core.KVar, Name: n, Type: intT(), Span: span} }
	lit := func(n int) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.Itoa(n), Value: uint64(n), Type: intT(), Span: span}
	}
	names := []string{"s"}
	sizes := []int{len(f.States)}
	for i, in := range f.Inputs {
		names = append(names, "x"+strconv.Itoa(i+1))
		sizes = append(sizes, len(in))
	}
	// table decides variable k over the rows [lo, lo + span) of Next.
	var table func(k, lo, width int) *core.Term
	table = func(k, lo, width int) *core.Term {
		if k == len(names) {
			return lit(f.Next[lo])
		}
		step := width / sizes[k]
		body := table(k+1, lo+(sizes[k]-1)*step, step)
		for x := sizes[k] - 2; x >= 0; x-- {
			cond := &core.Term{Kind: core.KPrim, Name: "=", Args: []*core.Term{v(names[k]), lit(x)}, Type: boolT, Span: span}
			body = &core.Term{Kind: core.KIf, Args: []*core.Term{cond, table(k+1, lo+x*step, step), body}, Type: intT(), Span: span}
		}
		return body
	}
	params := make([]*core.Binding, len(names))
	for i, n := range names {
		params[i] = &core.Binding{Name: n, Mult: ir.Unrestricted, Type: intT(), Span: span}
	}
	return core.Decl{Kind: "fn", Name: f.Decl + "_encoded", Modifiers: []string{"total"}, Params: params, Result: intT(),
		Body: table(0, 0, len(f.Next)), Span: span}
}
