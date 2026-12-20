package hls

import (
	"cmp"
	"fmt"
	"math/rand/v2"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The Verilog that Verilog emits is checked by executing it: a cycle
// simulator for exactly that subset (one state counter, a register file,
// one case statement of non-blocking register updates per state, output
// assigns) runs the module on random inputs, and its outputs must equal
// the design's dataflow evaluated directly. This validates scheduling,
// register binding and the RTL text together, the way RTL simulation does
// in an HLS flow.

var (
	rtlPort   = regexp.MustCompile(`(input|output) \[63:0\] (\w+)`)
	rtlState  = regexp.MustCompile(`^(\d+): begin$`)
	rtlUpdate = regexp.MustCompile(`^r\[(\d+)\] <= (.+);$`)
	rtlAssign = regexp.MustCompile(`^assign out_(\w+) = (.+);$`)
	rtlMux    = regexp.MustCompile(`^(\S+) \? (\S+) : (\S+)$`)
	rtlSigned = regexp.MustCompile(`^\$signed\((\S+)\) (<|<=|>|>=) \$signed\((\S+)\)$`)
	rtlEqual  = regexp.MustCompile(`^(\S+) (==|!=) (\S+)$`)
	rtlOps    = map[string]string{"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne",
		" + ": "add", " - ": "sub", " * ": "mul", " & ": "and", " | ": "or", " ^ ": "xor"}
)

type rtlExpr struct {
	start, end int    // span in the module's operand table
	op         string // ops.go; "" for a plain operand
	err        error  // reported only if the simulator executes this expression
}

type rtlWrite struct {
	dest int
	rhs  rtlExpr
}

type rtlModule struct {
	inputs           []string
	consts           []rtlConst
	args             []int
	writes           []rtlWrite
	ends             []int // one end offset per state that writes registers
	outputs          map[string]rtlExpr
	slots, maxWrites int
}

// rtlConst is a constant operand's slot and value.
type rtlConst struct {
	slot  int
	value uint64
}

func parseRTL(src string) (*rtlModule, error) {
	type update struct {
		state, reg int
		rhs        string
	}
	m := &rtlModule{}
	var updates []update
	outputs := map[string]string{}
	state, limit := -1, 0
	for line := range strings.SplitSeq(src, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(line, "module "):
			for _, p := range rtlPort.FindAllStringSubmatch(line, -1) {
				if p[1] == "input" {
					m.inputs = append(m.inputs, p[2])
				}
			}
		case strings.HasPrefix(line, "r["):
			if u := rtlUpdate.FindStringSubmatch(line); u != nil {
				if state < 0 {
					return nil, fmt.Errorf("hls: rtl: register update outside a state: %q", line)
				}
				reg, _ := strconv.Atoi(u[1])
				updates = append(updates, update{state, reg, u[2]})
			}
		case strings.HasPrefix(line, "assign out_"):
			if a := rtlAssign.FindStringSubmatch(line); a != nil {
				outputs[a[1]] = a[2]
			}
		default:
			if len(line) > 0 && line[0] >= '0' && line[0] <= '9' {
				if a := rtlState.FindStringSubmatch(line); a != nil {
					state, _ = strconv.Atoi(a[1])
					limit = max(limit, state+1)
				}
			}
		}
	}

	// Resolve operands to compact slots once. Register indices in the
	// source can be sparse; even registers that are only read start at zero.
	m.slots = len(m.inputs)
	registers := map[int]int{}
	regSlot := func(reg int) int {
		if slot, ok := registers[reg]; ok {
			return slot
		}
		slot := m.slots
		m.slots++
		registers[reg] = slot
		return slot
	}
	inputs := make(map[string]int, len(m.inputs))
	for i, name := range m.inputs {
		inputs[name] = i
	}
	operand := func(s string) (int, error) {
		s = strings.TrimSpace(s)
		if k, ok := strings.CutPrefix(s, "r["); ok {
			reg, err := strconv.Atoi(strings.TrimSuffix(k, "]"))
			if err != nil {
				return 0, fmt.Errorf("hls: rtl: bad register %q", s)
			}
			return regSlot(reg), nil
		}
		if slot, ok := inputs[s]; ok {
			return slot, nil
		}
		if k, ok := strings.CutPrefix(s, "64'd"); ok {
			v, err := strconv.ParseUint(k, 10, 64)
			if err != nil {
				return 0, fmt.Errorf("hls: rtl: bad constant %q", s)
			}
			m.consts = append(m.consts, rtlConst{m.slots, v})
			m.slots++
			return m.slots - 1, nil
		}
		return 0, fmt.Errorf("hls: rtl: unknown operand %q", s)
	}
	compile := func(src string) rtlExpr {
		e := rtlExpr{start: len(m.args)}
		push := func(s string) bool {
			slot, err := operand(s)
			if err != nil {
				e.err = err
				return false
			}
			m.args = append(m.args, slot)
			return true
		}
		operands := func(op string, parts ...string) rtlExpr {
			e.op = op
			for _, p := range parts {
				if !push(p) {
					break
				}
			}
			e.end = len(m.args)
			return e
		}
		if x := rtlMux.FindStringSubmatch(src); x != nil {
			return operands("mux", x[1], x[2], x[3])
		}
		if x := rtlSigned.FindStringSubmatch(src); x != nil {
			return operands(rtlOps[x[2]], x[1], x[3])
		}
		if x := rtlEqual.FindStringSubmatch(src); x != nil {
			return operands(rtlOps[x[2]], x[1], x[3])
		}
		// The arithmetic and logic operations fold left to right.
		for _, op := range []string{" + ", " - ", " * ", " & ", " | ", " ^ "} {
			if strings.Contains(src, op) {
				return operands(rtlOps[op], strings.Split(src, op)...)
			}
		}
		return operands("", src)
	}

	// Empty states have no effect on the register file. Preserve source
	// order within each state, including multiple writes to one register.
	slices.SortStableFunc(updates, func(a, b update) int { return cmp.Compare(a.state, b.state) })
	m.writes = make([]rtlWrite, 0, len(updates))
	for i := 0; i < len(updates) && updates[i].state < limit; {
		state, start := updates[i].state, len(m.writes)
		for i < len(updates) && updates[i].state == state {
			u := updates[i]
			m.writes = append(m.writes, rtlWrite{dest: regSlot(u.reg), rhs: compile(u.rhs)})
			i++
		}
		m.ends = append(m.ends, len(m.writes))
		m.maxWrites = max(m.maxWrites, len(m.writes)-start)
	}
	m.outputs = make(map[string]rtlExpr, len(outputs))
	for name, src := range outputs {
		m.outputs[name] = compile(src)
	}
	return m, nil
}

func (e rtlExpr) eval(args []int, values []uint64) (uint64, error) {
	if e.err != nil {
		return 0, e.err
	}
	operands := args[e.start:e.end]
	if e.op == "" {
		return values[operands[0]], nil
	}
	vals := make([]uint64, len(operands))
	for i, slot := range operands {
		vals[i] = values[slot]
	}
	return evalOp(e.op, vals), nil
}

// run clocks the module through just the states that write registers.
func (m *rtlModule) run(values, next []uint64, out map[string]uint64) error {
	start := 0
	for _, end := range m.ends {
		writes := m.writes[start:end]
		// Non-blocking: all right-hand sides read the old registers.
		for i, w := range writes {
			v, err := w.rhs.eval(m.args, values)
			if err != nil {
				return err
			}
			next[i] = v
		}
		for i, w := range writes {
			values[w.dest] = next[i]
		}
		start = end
	}
	for name, expr := range m.outputs {
		v, err := expr.eval(m.args, values)
		if err != nil {
			return err
		}
		out[name] = v
	}
	return nil
}

// runDataflow evaluates the design directly, starting with its inputs.
func (d Design) runDataflow(val map[string]uint64) {
	for name, v := range d.Consts {
		val[name] = v
	}
	for _, n := range d.Nodes {
		args := make([]uint64, len(n.Args))
		for i, a := range n.Args {
			args[i] = val[a]
		}
		val[n.Name] = evalOp(n.Op, args)
	}
}

// CheckVerilog simulates the emitted RTL against the design's dataflow
// on a fixed set of pseudorandom inputs ("rtl-emit"); the dataflow of a
// design read from a function is checked against the function on the
// same inputs.
func (d Design) CheckVerilog(src string) error {
	m, err := parseRTL(src)
	if err != nil {
		return err
	}
	values := make([]uint64, m.slots)
	next := make([]uint64, m.maxWrites)
	got := make(map[string]uint64, len(m.outputs))
	val := make(map[string]uint64, len(m.inputs)+len(d.Nodes))
	outputs := make(map[string]struct{}, len(d.Outputs))
	for _, name := range d.Outputs {
		outputs[name] = struct{}{}
	}
	r := rand.New(rand.NewPCG(uint64(len(d.Nodes)), 1))
	for trial := range 64 {
		clear(values[len(m.inputs):])
		for _, c := range m.consts {
			values[c.slot] = c.value
		}
		clear(val)
		for i, name := range m.inputs {
			v := r.Uint64()
			if trial == 0 {
				v = 0
			}
			values[i], val[name] = v, v
		}
		if err := m.run(values, next, got); err != nil {
			return err
		}
		d.runDataflow(val)
		if err := d.checkFunction(val); err != nil {
			return err
		}
		for o := range outputs {
			if v := val[o]; got[o] != v {
				in := make(map[string]uint64, len(m.inputs))
				for i, name := range m.inputs {
					in[name] = values[i]
				}
				return fmt.Errorf("hls: %s: the RTL computes %s = %d, the design %d, on inputs %v", d.Decl, o, got[o], v, in)
			}
		}
	}
	return nil
}

// checkFunction compares the dataflow's output, evaluated at val, with
// the function the design was read from, where the function returns:
// the datapath computes modulo 2⁶⁴, which checked arithmetic agrees with
// whenever it does not trap.
func (d Design) checkFunction(val map[string]uint64) error {
	if d.eval == nil {
		return nil
	}
	args := make([]int64, len(d.Inputs))
	for i, name := range d.Inputs {
		args[i] = int64(val[name])
	}
	want, err := d.eval(args)
	if err != nil {
		return nil // the function traps on these inputs: no result to agree with
	}
	if got := val[d.Outputs[0]]; got != uint64(want) {
		return fmt.Errorf("hls: %s: the datapath computes %d, the function %d, on %v", d.Decl, int64(got), want, args)
	}
	return nil
}
