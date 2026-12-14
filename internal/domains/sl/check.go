package sl

import (
	"fmt"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the separation-logic passes.
const DiagCode = "domain-sl"

// HeapEffect is the effect whose operations sl-check executes, by its
// qualified name (a module that opens std::heap names it Heap).
const HeapEffect = "std::heap::Heap"

// Command is one heap operation of a function, in evaluation order.
type Command struct {
	Op   string   // new, load, store, free
	Args []string // symbolic locations: a parameter, an earlier result r<k>, or nil
	Span ir.Span
}

// Function is a function with a separation-logic specification.
type Function struct {
	Decl      *core.Decl
	Pre, Post Heap
	Commands  []Command
	Result    string // the symbolic location the function returns, or ""
}

// Extract reads the @[sl(spec)] functions: the specification constant they
// name and the heap operations they perform. Branching code is outside the
// checked fragment and is rejected at the branch's operation.
func Extract(v *domains.View) ([]Function, error) {
	traces := map[string]domains.Trace{}
	for _, t := range v.Events("Heap", HeapEffect) {
		traces[t.Decl] = t
	}
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Function
	for _, d := range v.Attributed("sl") {
		var spec string
		for _, a := range d.Attributes {
			if domains.AttributeName(a) == "sl" {
				if args := domains.AttributeArgs(a); len(args) == 1 {
					spec = args[0]
				}
			}
		}
		sd := v.Decl(spec)
		if sd == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "@[sl(%s)]: no specification constant %s", spec, spec)
		}
		val, ok := v.Eval(&core.Term{Kind: core.KVar, Name: sd.Name, Type: sd.Result, Span: sd.Span})
		if !ok {
			return nil, domains.Diagnostic(DiagCode, sd.Span, "%s is not a constant std::heap Spec", sd.Name)
		}
		f := Function{Decl: d}
		params := map[string]bool{}
		for _, p := range d.Params {
			if p != nil {
				params[p.Name] = true
			}
		}
		t := traces[d.Name]
		res, err := result(d, t)
		if err != nil {
			return nil, err
		}
		f.Result = res
		loc := func(x domains.Value) (string, error) {
			switch typed.Ctor(x) {
			case "Null":
				return "nil", nil
			case "Var":
				name, err := r.Str(x.Fields[0], sd.Span, "location name")
				if err != nil {
					return "", err
				}
				if name == "result" {
					if f.Result == "" {
						return "", domains.Diagnostic(DiagCode, sd.Span, "%s mentions result, but %s returns no location", sd.Name, d.Name)
					}
					return f.Result, nil
				}
				if !params[name] {
					return "", domains.Diagnostic(DiagCode, sd.Span, "%s mentions %s, which is not a parameter of %s", sd.Name, name, d.Name)
				}
				return name, nil
			}
			return "", domains.Diagnostic(DiagCode, sd.Span, "%s: %s is not a std::heap location", sd.Name, x)
		}
		var assert func(x domains.Value, h *Heap) error
		assert = func(x domains.Value, h *Heap) error {
			c := typed.Ctor(x)
			switch c {
			case "Emp":
				return nil
			case "Star":
				if err := assert(x.Fields[0], h); err != nil {
					return err
				}
				return assert(x.Fields[1], h)
			case "PointsTo", "Lseg", "Distinct":
				a, err := loc(x.Fields[0])
				if err != nil {
					return err
				}
				b, err := loc(x.Fields[1])
				if err != nil {
					return err
				}
				switch c {
				case "PointsTo":
					h.Spatial = append(h.Spatial, Atom{"pts", a, b})
				case "Lseg":
					h.Spatial = append(h.Spatial, Atom{"lseg", a, b})
				default:
					h.Neq = append(h.Neq, [2]string{a, b})
				}
				return nil
			}
			return domains.Diagnostic(DiagCode, sd.Span, "%s: %s is not a std::heap assertion", sd.Name, x)
		}
		for _, side := range []struct {
			name string
			h    *Heap
		}{{"pre", &f.Pre}, {"post", &f.Post}} {
			x, err := r.Field(val, side.name, sd.Span)
			if err != nil {
				return nil, err
			}
			if err := assert(x, side.h); err != nil {
				return nil, err
			}
		}
		for _, ev := range t.Events {
			if len(ev.Guards) > 0 {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: a heap operation under a conditional is outside the checked fragment", d.Name)
			}
			cmd := Command{Op: ev.Op, Span: ev.Span}
			for _, a := range ev.Values {
				s, err := symbol(a, params, ev.Span)
				if err != nil {
					return nil, err
				}
				cmd.Args = append(cmd.Args, s)
			}
			f.Commands = append(f.Commands, cmd)
		}
		out = append(out, f)
	}
	return out, nil
}

// symbol is the symbolic location of an operation argument.
func symbol(a domains.Value, params map[string]bool, at ir.Span) (string, error) {
	switch a.Kind {
	case domains.VRef:
		return fmt.Sprintf("r%d", a.Ref), nil
	case domains.VInt, domains.VNat:
		if a.Int == 0 {
			return "nil", nil
		}
	case domains.VTerm:
		if a.Term != nil && a.Term.Kind == core.KVar && params[a.Term.Name] {
			return a.Term.Name, nil
		}
	}
	return "", domains.Diagnostic(DiagCode, at, "%s is not a location (a parameter, an earlier heap result or 0)", a)
}

// result is the symbolic location the function returns: a parameter or
// the result of one of its heap operations.
func result(d *core.Decl, t domains.Trace) (string, error) {
	lets := map[string]*core.Term{}
	body := d.Body
	for body != nil && body.Kind == core.KLet && len(body.Args) == 2 && len(body.Binds) > 0 && body.Binds[0] != nil {
		lets[body.Binds[0].Name] = body.Args[0]
		body = body.Args[1]
	}
	if body == nil || body.Kind != core.KVar {
		if body != nil && body.Kind == core.KPerform {
			if k := slices.IndexFunc(t.Events, func(e domains.Event) bool { return e.Span == body.Span }); k >= 0 {
				return fmt.Sprintf("r%d", k), nil
			}
		}
		return "", nil
	}
	if val, ok := lets[body.Name]; ok {
		if k := slices.IndexFunc(t.Events, func(e domains.Event) bool { return e.Span == val.Span }); k >= 0 {
			return fmt.Sprintf("r%d", k), nil
		}
		return "", nil
	}
	for _, p := range d.Params {
		if p != nil && p.Name == body.Name {
			return p.Name, nil
		}
	}
	return "", nil
}

// Exec symbolically executes the commands from the precondition: new adds
// a fresh cell, load and store need the cell present (unfolding a list
// segment whose start is known distinct from its end), free removes it.
// An access to a cell the heap does not own is rejected at the operation.
func (f Function) Exec() (Heap, error) {
	cur := f.Pre
	fresh := 0
	cell := func(x string, at ir.Span) (int, error) {
		n, ok := normalize(cur)
		if !ok {
			return -1, nil
		}
		cur = n
		for i, a := range cur.Spatial {
			if a.X == x && a.Kind == "pts" {
				return i, nil
			}
		}
		for i, a := range cur.Spatial {
			if a.X == x && a.Kind == "lseg" && cur.distinct(a.X, a.Y) {
				fresh++
				v := fmt.Sprintf("_v%d", fresh)
				cur.Spatial[i] = Atom{"pts", x, v}
				cur.Spatial = append(cur.Spatial, Atom{"lseg", v, a.Y})
				return i, nil
			}
		}
		return -1, domains.Diagnostic(DiagCode, at, "%s: the cell at %s is not provably owned here (%s)", f.Decl.Name, x, cur)
	}
	for k, c := range f.Commands {
		res := fmt.Sprintf("r%d", k)
		switch c.Op {
		case "new":
			cur.Spatial = append(cur.Spatial, Atom{"pts", res, c.Args[0]})
		case "load":
			i, err := cell(c.Args[0], c.Span)
			if err != nil || i < 0 {
				return cur, err
			}
			cur.Eq = append(cur.Eq, [2]string{res, cur.Spatial[i].Y})
		case "store":
			i, err := cell(c.Args[0], c.Span)
			if err != nil || i < 0 {
				return cur, err
			}
			cur.Spatial[i].Y = c.Args[1]
		case "free":
			i, err := cell(c.Args[0], c.Span)
			if err != nil || i < 0 {
				return cur, err
			}
			cur.Spatial = append(cur.Spatial[:i:i], cur.Spatial[i+1:]...)
		default:
			return cur, domains.Diagnostic(DiagCode, c.Span, "%s: %s is not a std::heap operation", f.Decl.Name, c.Op)
		}
	}
	return cur, nil
}

// Check executes the function from its precondition and proves the
// postcondition by entailment (sl-check); a failure is rejected at the
// function.
func (f Function) Check() (string, error) {
	final, err := f.Exec()
	if err != nil {
		return "", err
	}
	if err := Entails(final, f.Post); err != nil {
		return "", domains.Diagnostic(DiagCode, f.Decl.Span, "%s: the final heap %s does not entail the postcondition %s: %v", f.Decl.Name, final, f.Post, err)
	}
	return final.String(), nil
}
