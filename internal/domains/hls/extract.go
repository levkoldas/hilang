package hls

import (
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the HLS passes.
const DiagCode = "domain-hls"

// Attributes selecting designs: HLS designs with budgets (§52) and the
// hardware lowering (§17.9).
const (
	HLS = "hls"
	HW  = "hw"
)

// DefaultUnits is one unit of each class; the multiplier takes two
// cycles, every other unit one.
func DefaultUnits() map[string]Unit {
	return map[string]Unit{
		"add": {1, 1}, "sub": {1, 1}, "mul": {1, 2}, "and": {1, 1}, "or": {1, 1}, "xor": {1, 1},
	}
}

// classes maps the data-flow operators to unit classes.
var classes = map[string]string{
	"+": "add", core.PrimAddWrap: "add", "-": "sub", core.PrimSubWrap: "sub", "*": "mul", core.PrimMulWrap: "mul",
	"&": "and", "|": "or", "^": "xor",
}

// Extract reads the designs of the view's functions marked attr (HLS or
// HW). A construct with no fixed-latency unit is reported at its span
// (time-affine-typecheck): division and remainder (variable latency,
// trapping), comparisons, conditionals, calls and array builtins.
func Extract(v *domains.View, attr string) ([]Design, error) {
	var out []Design
	for _, d := range v.Attributed(attr) {
		des, err := extract(v, d, attr)
		if err != nil {
			return nil, err
		}
		out = append(out, des)
	}
	return out, nil
}

func isInt(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && (t.Name == "Int" || t.Name == "Nat")
}

func extract(v *domains.View, d *core.Decl, attr string) (Design, error) {
	des := Design{Decl: d.Name, Span: d.Span, Units: DefaultUnits(), Consts: map[string]uint64{},
		Spans: map[string]ir.Span{}, High: map[string]bool{}, index: map[string]int{}}
	if err := des.attributes(v, d, attr); err != nil {
		return Design{}, err
	}
	if !isInt(d.Result) {
		return Design{}, domains.Diagnostic(DiagCode, d.Span, "%s returns %s: a datapath computes an Int", d.Name, d.Result)
	}
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return Design{}, err
	}
	des.eval = g.Eval
	name := map[int]string{}
	for _, id := range g.Params {
		n := &g.Nodes[id]
		if !isInt(n.Type) {
			return Design{}, domains.Diagnostic(DiagCode, n.Span, "%s: input %s has type %s; datapath inputs are Int", d.Name, n.Name, n.Type)
		}
		name[id] = n.Name
		des.Inputs = append(des.Inputs, n.Name)
	}
	for id := range g.Nodes {
		n := &g.Nodes[id]
		if _, ok := name[id]; ok {
			continue
		}
		if n.Kind == dfg.Const && isInt(n.Type) {
			lit := "64'd" + strconv.FormatUint(uint64(n.Value), 10)
			des.Consts[lit] = uint64(n.Value)
			name[id] = lit
			continue
		}
		class, ok := classes[n.Op]
		if n.Kind != dfg.Prim || !ok || len(n.Args) != 2 {
			what := n.Kind.String()
			if n.Op != "" {
				what += " " + n.Op
			}
			return Design{}, domains.Diagnostic(DiagCode, n.Span, "%s: %s has no fixed-latency unit: a datapath uses +, -, *, &, | and ^ on Int", d.Name, what)
		}
		nm := "n" + strconv.Itoa(id)
		des.index[nm] = len(des.Nodes)
		des.Nodes = append(des.Nodes, Node{Name: nm, Class: class, Args: []string{name[n.Args[0]], name[n.Args[1]]}})
		des.Spans[nm] = n.Span
		name[id] = nm
	}
	if _, ok := des.index[name[g.Result]]; !ok {
		return Design{}, domains.Diagnostic(DiagCode, d.Span, "%s computes no operation: its result is an input or a constant", d.Name)
	}
	des.Outputs = []string{name[g.Result]}
	return des, nil
}

// attributes reads the budgets, units and labels of a design.
func (des *Design) attributes(v *domains.View, d *core.Decl, attr string) error {
	for _, a := range d.Attributes {
		args := domains.AttributeArgs(a)
		switch domains.AttributeName(a) {
		case "secret":
			for _, x := range args {
				if x == "result" {
					des.HighResult = true
					continue
				}
				if !hasParam(d, x) {
					return domains.Diagnostic(DiagCode, d.Span, "%s: @[secret(%s)] names no parameter", d.Name, x)
				}
				des.High[x] = true
			}
		case attr:
			if attr != HLS && len(args) > 0 {
				return domains.Diagnostic(DiagCode, d.Span, "%s: @[%s] takes no arguments", d.Name, attr)
			}
			if len(args) > 3 {
				return domains.Diagnostic(DiagCode, d.Span, "%s: @[hls(latency, area, units)] takes at most three arguments", d.Name)
			}
			for i, x := range args {
				if i == 2 {
					units, err := unitsOf(v, d, x)
					if err != nil {
						return err
					}
					des.Units = units
					continue
				}
				n, err := strconv.Atoi(x)
				if err != nil || n < 1 {
					return domains.Diagnostic(DiagCode, d.Span, "%s: the %s budget %q is not a positive integer", d.Name, [2]string{"latency", "area"}[i], x)
				}
				if i == 0 {
					des.Latency = n
				} else {
					des.Area = n
				}
			}
		}
	}
	return nil
}

func hasParam(d *core.Decl, name string) bool {
	for _, p := range d.Params {
		if p.Name == name {
			return true
		}
	}
	return false
}

// unitsOf evaluates the global name to a std::hw.Units value: per class,
// the count and latency of its units (logic covers &, | and ^).
func unitsOf(v *domains.View, d *core.Decl, name string) (map[string]Unit, error) {
	bad := func(format string, args ...any) error {
		return domains.Diagnostic(DiagCode, d.Span, "%s: units %s: "+format, append([]any{d.Name, name}, args...)...)
	}
	g := v.Decl(name)
	if g == nil || g.Body == nil || len(g.Params) != 0 {
		return nil, bad("not a global value")
	}
	val, ok := v.Eval(g.Body)
	if !ok {
		return nil, bad("not a constant")
	}
	out := map[string]Unit{}
	for field, cls := range map[string][]string{"add": {"add"}, "sub": {"sub"}, "mul": {"mul"}, "logic": {"and", "or", "xor"}} {
		u, ok := v.Field(val, field)
		if !ok {
			return nil, bad("not a std::hw.Units value")
		}
		count, ok1 := v.Field(u, "count")
		lat, ok2 := v.Field(u, "latency")
		if !ok1 || !ok2 || count.Int < 1 || lat.Int < 1 {
			return nil, bad("the %s units need a count and a latency of at least 1", field)
		}
		for _, c := range cls {
			out[c] = Unit{Count: int(count.Int), Latency: int(lat.Int)}
		}
	}
	return out, nil
}
