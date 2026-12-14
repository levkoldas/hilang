// Package driver implements the device-driver passes of §22.6 over
// std::driver: MMIO accesses replayed on a device's protocol state
// machine, and driver verification — isolation (every access hits a
// mapped register inside the driver's window, the separation-logic
// footprint of the driver) and functional correctness (the device ends in
// its goal state).
//
// A driver performs `device(d)` with a std::driver Device value and then
// its accesses, `access(Write address value)` and `access(Read address
// value)`, in order.
package driver

import (
	"fmt"
	"slices"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the driver passes.
const DiagCode = "domain-driver"

// Access is one MMIO access the driver performs.
type Access struct {
	Write bool
	Addr  int64
	Value int64
	Span  ir.Span
}

func (a Access) kind() string {
	if a.Write {
		return "write"
	}
	return "read"
}

// Step is a protocol step: a write or read of a register by name, with an
// exact value or any value.
type Step struct {
	Write bool
	Reg   string
	Any   bool
	Value int64
}

func (s Step) String() string {
	k := "read"
	if s.Write {
		k = "write"
	}
	if s.Any {
		return fmt.Sprintf("%s %s *", k, s.Reg)
	}
	return fmt.Sprintf("%s %s %d", k, s.Reg, s.Value)
}

// Transition is one edge of the device protocol.
type Transition struct {
	From string
	Step Step
	To   string
}

// Register is a named device register.
type Register struct {
	Name string
	Addr int64
	Span ir.Span
}

// Device is one driver: its device and its recorded accesses.
type Device struct {
	Decl        string
	Span        ir.Span // the device(d) operation
	Name        string
	Regs        []Register
	Base, Size  int64
	Protocol    []Transition
	Start, Goal string
	Trace       []Access
}

// Extract reads every declaration that performs a std::driver device
// operation with its accesses.
func Extract(v *domains.View) ([]Device, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Device
	for _, t := range v.Traces {
		var d *Device
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			switch ev.Op {
			case "device":
				if d != nil {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: a driver drives one device", t.Decl)
				}
				dev, err := readDevice(r, x, ev.Span)
				if err != nil {
					return nil, err
				}
				dev.Decl, dev.Span = t.Decl, ev.Span
				d = &dev
			case "access":
				if d == nil {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: an access before the device is declared", t.Decl)
				}
				a, err := readAccess(r, x, ev.Span)
				if err != nil {
					return nil, err
				}
				d.Trace = append(d.Trace, a)
			}
		}
		if d != nil {
			out = append(out, *d)
		}
	}
	return out, nil
}

func readDevice(r typed.Reader, x domains.Value, at ir.Span) (Device, error) {
	var d Device
	var err error
	if d.Name, err = r.StrField(x, "name", at); err != nil {
		return d, err
	}
	if d.Base, err = r.IntField(x, "base", at); err != nil {
		return d, err
	}
	if d.Size, err = r.IntField(x, "size", at); err != nil {
		return d, err
	}
	if d.Start, err = r.StrField(x, "start", at); err != nil {
		return d, err
	}
	if d.Goal, err = r.StrField(x, "goal", at); err != nil {
		return d, err
	}
	regs, err := r.Field(x, "registers", at)
	if err != nil {
		return d, err
	}
	rs, err := r.List(regs, at, "registers")
	if err != nil {
		return d, err
	}
	for _, rv := range rs {
		var reg Register
		if reg.Name, err = r.StrField(rv, "name", at); err != nil {
			return d, err
		}
		if reg.Addr, err = r.IntField(rv, "address", at); err != nil {
			return d, err
		}
		reg.Span = spanOr(rv.Span, at)
		for _, o := range d.Regs {
			if o.Name == reg.Name || o.Addr == reg.Addr {
				return d, domains.Diagnostic(DiagCode, reg.Span, "device %s maps %s and %s to the same name or address", d.Name, o.Name, reg.Name)
			}
		}
		d.Regs = append(d.Regs, reg)
	}
	ts, err := r.Field(x, "transitions", at)
	if err != nil {
		return d, err
	}
	tl, err := r.List(ts, at, "transitions")
	if err != nil {
		return d, err
	}
	for _, tv := range tl {
		var tr Transition
		if tr.From, err = r.StrField(tv, "source", at); err != nil {
			return d, err
		}
		if tr.To, err = r.StrField(tv, "next", at); err != nil {
			return d, err
		}
		sv, err := r.Field(tv, "step", at)
		if err != nil {
			return d, err
		}
		if tr.Step, err = readStep(r, sv, spanOr(tv.Span, at)); err != nil {
			return d, err
		}
		if _, ok := d.register(tr.Step.Reg); !ok {
			return d, domains.Diagnostic(DiagCode, spanOr(tv.Span, at), "device %s: the protocol names the unknown register %s", d.Name, tr.Step.Reg)
		}
		d.Protocol = append(d.Protocol, tr)
	}
	return d, nil
}

func readStep(r typed.Reader, v domains.Value, at ir.Span) (Step, error) {
	var s Step
	switch typed.Ctor(v) {
	case "WriteReg":
		s.Write = true
	case "ReadReg":
	default:
		return s, domains.Diagnostic(DiagCode, at, "a protocol step must be WriteReg or ReadReg, found %s", v)
	}
	var err error
	if s.Reg, err = r.Str(v.Fields[0], at, "the register"); err != nil {
		return s, err
	}
	switch e := v.Fields[1]; typed.Ctor(e) {
	case "AnyValue":
		s.Any = true
	case "Exactly":
		if s.Value, err = r.Int(e.Fields[0], at, "the expected value"); err != nil {
			return s, err
		}
	default:
		return s, domains.Diagnostic(DiagCode, at, "the admitted values must be Exactly v or AnyValue, found %s", e)
	}
	return s, nil
}

func readAccess(r typed.Reader, v domains.Value, at ir.Span) (Access, error) {
	a := Access{Span: at}
	switch typed.Ctor(v) {
	case "Write":
		a.Write = true
	case "Read":
	default:
		return a, domains.Diagnostic(DiagCode, at, "an access must be Write or Read, found %s", v)
	}
	var err error
	if a.Addr, err = r.Int(v.Fields[0], at, "the address"); err != nil {
		return a, err
	}
	if a.Value, err = r.Int(v.Fields[1], at, "the value"); err != nil {
		return a, err
	}
	return a, nil
}

func spanOr(s, at ir.Span) ir.Span {
	if s == (ir.Span{}) {
		return at
	}
	return s
}

func (d Device) register(name string) (Register, bool) {
	for _, r := range d.Regs {
		if r.Name == name {
			return r, true
		}
	}
	return Register{}, false
}

func (d Device) at(addr int64) (Register, bool) {
	for _, r := range d.Regs {
		if r.Addr == addr {
			return r, true
		}
	}
	return Register{}, false
}

// Run replays the accesses on the device protocol ("device-protocol-
// check"): each access must match a transition from the current state —
// the same kind, the register at its address, and the exact value or any
// value — and the protocol must be deterministic for it. It returns the
// visited states, or a diagnostic at the access the device does not
// accept.
func (d Device) Run() ([]string, error) {
	cur := d.Start
	states := []string{cur}
	for i, a := range d.Trace {
		reg, ok := d.at(a.Addr)
		if !ok {
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: access %d (%s %#x) hits no register of %s", d.Decl, i, a.kind(), a.Addr, d.Name)
		}
		var next []string
		var allowed []string
		for _, tr := range d.Protocol {
			if tr.From != cur {
				continue
			}
			allowed = append(allowed, tr.Step.String())
			if tr.Step.Write == a.Write && tr.Step.Reg == reg.Name && (tr.Step.Any || tr.Step.Value == a.Value) {
				next = append(next, tr.To)
			}
		}
		slices.Sort(next)
		next = slices.Compact(next)
		switch len(next) {
		case 0:
			slices.Sort(allowed)
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: in state %s, %s does not accept %s %s %d (it accepts %v)", d.Decl, cur, d.Name, a.kind(), reg.Name, a.Value, allowed)
		case 1:
		default:
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: the protocol of %s is ambiguous in state %s for %s %s %d (next %v)", d.Decl, d.Name, cur, a.kind(), reg.Name, a.Value, next)
		}
		cur = next[0]
		states = append(states, cur)
	}
	return states, nil
}

// Verify proves isolation and functional correctness ("driver-verify"):
// every register and every access lies inside the driver's window — its
// footprint, disjoint from every other device's memory — the protocol
// accepts the accesses, and the run ends in the goal state.
func (d Device) Verify() (map[string]any, error) {
	end := d.Base + d.Size
	for _, r := range d.Regs {
		if r.Addr < d.Base || r.Addr+8 > end {
			return nil, domains.Diagnostic(DiagCode, r.Span, "%s: register %s at %#x lies outside the driver's window [%#x, %#x)", d.Decl, r.Name, r.Addr, d.Base, end)
		}
	}
	for i, a := range d.Trace {
		if a.Addr < d.Base || a.Addr+8 > end {
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: access %d at %#x lies outside the driver's window [%#x, %#x)", d.Decl, i, a.Addr, d.Base, end)
		}
	}
	states, err := d.Run()
	if err != nil {
		return nil, err
	}
	if final := states[len(states)-1]; final != d.Goal {
		at := d.Span
		if len(d.Trace) > 0 {
			at = d.Trace[len(d.Trace)-1].Span
		}
		return nil, domains.Diagnostic(DiagCode, at, "%s: %s ends in state %s, not its goal %s", d.Decl, d.Name, final, d.Goal)
	}
	return map[string]any{"states": states, "footprint": []any{uint64(d.Base), uint64(d.Size)}}, nil
}
