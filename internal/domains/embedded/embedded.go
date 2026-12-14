// Package embedded implements the synchronous, intermittent and
// floating-point passes of §18.9 over std::embedded: clock calculus and
// causality of synchronous dataflow equations (Lustre/Esterel: every
// instantaneous dependency cycle must be broken by a `Pre` delay), static
// reactor schedules with per-tick time bounds (Lingua Franca), minimal
// checkpoint placement for intermittently powered devices with idempotence
// (WAR) constraints and energy grades, and the rounding-error analysis and
// precision tuning of Float functions.
package embedded

import (
	"fmt"
	"math"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the embedded passes.
const DiagCode = "domain-embedded"

// Read is one variable an equation reads: now, or one instant late.
type Read struct {
	Var string
	Pre bool
}

// Equation defines Var on Clock from its reads.
type Equation struct {
	Var, Clock string
	Reads      []Read
	Span       ir.Span
}

// Reaction is one reactor reaction.
type Reaction struct {
	Name     string
	Priority int64
	WCET     int64
	After    []string
	Span     ir.Span
}

// Task is one task of an intermittent chain.
type Task struct {
	Name          string
	Energy        int64
	Reads, Writes []string
	Span          ir.Span
}

// Program is one declaration's synchronous and intermittent model.
type Program struct {
	Decl      string
	Span      ir.Span
	Equations []Equation
	Reactions []Reaction
	Tasks     []Task
	Capacitor int64
	CkptCost  int64
	Harvest   bool
}

// Extract reads every declaration performing std::embedded operations.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl, Span: t.Span}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x, at := ev.Values[0], ev.Span
			var err error
			switch ev.Op {
			case "equation":
				var e Equation
				e.Span = at
				if e.Var, err = r.StrField(x, "var", at); err != nil {
					return nil, err
				}
				if e.Clock, err = r.StrField(x, "clock", at); err != nil {
					return nil, err
				}
				rv, err := r.Field(x, "reads", at)
				if err != nil {
					return nil, err
				}
				rs, err := r.List(rv, at, "reads")
				if err != nil {
					return nil, err
				}
				for _, f := range rs {
					c := typed.Ctor(f)
					if (c != "Now" && c != "Pre") || len(f.Fields) != 1 {
						return nil, domains.Diagnostic(DiagCode, at, "a read is Now x or Pre x, found %s", f)
					}
					name, err := r.Str(f.Fields[0], at, "the variable")
					if err != nil {
						return nil, err
					}
					e.Reads = append(e.Reads, Read{Var: name, Pre: c == "Pre"})
				}
				g.Equations = append(g.Equations, e)
			case "reaction":
				re := Reaction{Span: at}
				if re.Name, err = r.StrField(x, "name", at); err != nil {
					return nil, err
				}
				if re.Priority, err = r.IntField(x, "priority", at); err != nil {
					return nil, err
				}
				if re.WCET, err = r.IntField(x, "wcet", at); err != nil {
					return nil, err
				}
				av, err := r.Field(x, "after", at)
				if err != nil {
					return nil, err
				}
				if re.After, err = r.Strs(av, at, "after"); err != nil {
					return nil, err
				}
				g.Reactions = append(g.Reactions, re)
			case "harvest":
				if g.Capacitor, err = r.IntField(x, "capacitor", at); err != nil {
					return nil, err
				}
				if g.CkptCost, err = r.IntField(x, "checkpoint", at); err != nil {
					return nil, err
				}
				g.Harvest = true
			case "task":
				tk := Task{Span: at}
				if tk.Name, err = r.StrField(x, "name", at); err != nil {
					return nil, err
				}
				if tk.Energy, err = r.IntField(x, "energy", at); err != nil {
					return nil, err
				}
				rv, err := r.Field(x, "reads", at)
				if err != nil {
					return nil, err
				}
				if tk.Reads, err = r.Strs(rv, at, "reads"); err != nil {
					return nil, err
				}
				wv, err := r.Field(x, "writes", at)
				if err != nil {
					return nil, err
				}
				if tk.Writes, err = r.Strs(wv, at, "writes"); err != nil {
					return nil, err
				}
				g.Tasks = append(g.Tasks, tk)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, g)
		}
	}
	return out, nil
}

// CheckClocks proves clock consistency and causality ("sync-clock-
// check"): every instantaneous read is of a variable on the same clock (or
// the base clock "base", which every clock samples), and the
// instantaneous dependency graph (without Pre reads) is acyclic. It
// returns an evaluation order for one instant.
func (g Program) CheckClocks() ([]string, error) {
	def := map[string]Equation{}
	var names []string
	for _, e := range g.Equations {
		if _, dup := def[e.Var]; dup {
			return nil, domains.Diagnostic(DiagCode, e.Span, "%s: %s is defined twice", g.Decl, e.Var)
		}
		def[e.Var] = e
		names = append(names, e.Var)
	}
	for _, e := range g.Equations {
		for _, d := range e.Reads {
			dd, ok := def[d.Var]
			if !ok || d.Pre {
				continue // an input, or a delayed read
			}
			if dd.Clock != e.Clock && dd.Clock != "base" {
				return nil, domains.Diagnostic(DiagCode, e.Span, "%s: %s on clock %s reads %s on clock %s in the same instant", g.Decl, e.Var, e.Clock, d.Var, dd.Clock)
			}
		}
	}
	state := map[string]int{}
	var order []string
	var visit func(x string) error
	visit = func(x string) error {
		state[x] = 1
		for _, d := range def[x].Reads {
			if d.Pre {
				continue
			}
			if _, ok := def[d.Var]; !ok {
				continue
			}
			switch state[d.Var] {
			case 1:
				return domains.Diagnostic(DiagCode, def[x].Span, "%s: %s and %s read each other in the same instant; a Pre must break the cycle", g.Decl, x, d.Var)
			case 0:
				if err := visit(d.Var); err != nil {
					return err
				}
			}
		}
		state[x] = 2
		order = append(order, x)
		return nil
	}
	for _, v := range names {
		if state[v] == 0 {
			if err := visit(v); err != nil {
				return nil, err
			}
		}
	}
	return order, nil
}

// Schedule computes the static reactor schedule ("reactor-schedule"): a
// topological order of the reaction precedences, ties broken by priority
// (lower first) then name — deterministic, as Lingua Franca requires —
// and the per-tick time bound Σ WCET.
func (g Program) Schedule() ([]string, int64, error) {
	idx := map[string]int{}
	for i, r := range g.Reactions {
		if _, dup := idx[r.Name]; dup {
			return nil, 0, domains.Diagnostic(DiagCode, r.Span, "%s: reaction %s is declared twice", g.Decl, r.Name)
		}
		idx[r.Name] = i
	}
	indeg := make([]int, len(g.Reactions))
	users := make([][]int, len(g.Reactions))
	for i, r := range g.Reactions {
		for _, a := range r.After {
			j, ok := idx[a]
			if !ok {
				return nil, 0, domains.Diagnostic(DiagCode, r.Span, "%s: %s follows the unknown reaction %s", g.Decl, r.Name, a)
			}
			indeg[i]++
			users[j] = append(users[j], i)
		}
	}
	var ready []int
	for i := range g.Reactions {
		if indeg[i] == 0 {
			ready = append(ready, i)
		}
	}
	var order []string
	var bound int64
	for len(ready) > 0 {
		slices.SortFunc(ready, func(a, b int) int {
			ra, rb := g.Reactions[a], g.Reactions[b]
			if ra.Priority != rb.Priority {
				return int(ra.Priority - rb.Priority)
			}
			if ra.Name < rb.Name {
				return -1
			}
			return 1
		})
		i := ready[0]
		ready = ready[1:]
		order = append(order, g.Reactions[i].Name)
		bound += g.Reactions[i].WCET
		for _, u := range users[i] {
			if indeg[u]--; indeg[u] == 0 {
				ready = append(ready, u)
			}
		}
	}
	if len(order) != len(g.Reactions) {
		for i, d := range indeg {
			if d > 0 {
				return nil, 0, domains.Diagnostic(DiagCode, g.Reactions[i].Span, "%s: the precedences through %s are cyclic", g.Decl, g.Reactions[i].Name)
			}
		}
	}
	return order, bound, nil
}

// Checkpoints places the fewest checkpoints ("intermittent-checkpoint"):
// between consecutive checkpoints the energy (with the checkpoint's own
// cost) must fit the capacitor, and a write after a read of the same
// nonvolatile location within one region would make re-execution after a
// power failure non-idempotent, so a checkpoint must separate them
// (Ratchet, Van Der Woude & Hicks, OSDI 2016). Greedy placement as late
// as possible is optimal for this interval cover. It returns the tasks a
// checkpoint precedes and the energy grade, with the final commit.
func (g Program) Checkpoints() ([]string, int64, error) {
	if !g.Harvest || g.Capacitor <= 0 {
		return nil, 0, domains.Diagnostic(DiagCode, g.Span, "%s: the task chain needs a harvest with a capacitor", g.Decl)
	}
	var cps []string
	var used, total int64
	readSet := map[string]bool{}
	for i, t := range g.Tasks {
		if t.Energy+g.CkptCost > g.Capacitor {
			return nil, 0, domains.Diagnostic(DiagCode, t.Span, "%s: task %s needs %d µJ with its checkpoint, more than the %d µJ capacitor", g.Decl, t.Name, t.Energy+g.CkptCost, g.Capacitor)
		}
		war := false
		for _, w := range t.Writes {
			war = war || readSet[w]
		}
		if i > 0 && (war || used+t.Energy+g.CkptCost > g.Capacitor) {
			cps = append(cps, t.Name)
			total += g.CkptCost
			used, readSet = 0, map[string]bool{}
		}
		used += t.Energy
		total += t.Energy
		for _, r := range t.Reads {
			readSet[r] = true
		}
		// A task's own read-then-write is atomic within the task.
		for _, w := range t.Writes {
			delete(readSet, w)
		}
	}
	return cps, total + g.CkptCost, nil
}

// FP is the error specification of one Float function.
type FP struct {
	Spec      string // the FpSpec constant
	Function  *core.Decl
	Params    []string
	Ranges    [][2]float64
	Tolerance float64
	Span      ir.Span
	expr      *fexpr
}

// ExtractFP reads the module's FpSpec constants with their functions.
func ExtractFP(v *domains.View) ([]FP, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []FP
	for _, gl := range typed.Globals(v, "std::embedded::FpSpec") {
		at := gl.Decl.Span
		if !gl.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s must be a constant FpSpec", gl.Decl.Name)
		}
		f := FP{Spec: gl.Decl.Name, Span: at}
		fv, err := r.Field(gl.Value, "function", at)
		if err != nil {
			return nil, err
		}
		if fv.Kind != domains.VGlobal {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the function must be a global Float function", gl.Decl.Name)
		}
		f.Function = v.Decl(fv.Name)
		if f.Function == nil || f.Function.Body == nil {
			return nil, domains.Diagnostic(DiagCode, at, "%s: %s has no body", gl.Decl.Name, fv.Name)
		}
		for _, p := range f.Function.Params {
			if p == nil || p.Mult == ir.Erased {
				continue
			}
			if !isFloat(p.Type) {
				return nil, domains.Diagnostic(DiagCode, f.Function.Span, "%s: parameter %s is not a Float", f.Function.Name, p.Name)
			}
			f.Params = append(f.Params, p.Name)
		}
		rv, err := r.Field(gl.Value, "ranges", at)
		if err != nil {
			return nil, err
		}
		rs, err := r.List(rv, at, "ranges")
		if err != nil {
			return nil, err
		}
		if len(rs) != len(f.Params) {
			return nil, domains.Diagnostic(DiagCode, at, "%s: %s takes %d arguments but the specification gives %d ranges", gl.Decl.Name, f.Function.Name, len(f.Params), len(rs))
		}
		for _, x := range rs {
			lo, err := r.IntField(x, "lo", at)
			if err != nil {
				return nil, err
			}
			hi, err := r.IntField(x, "hi", at)
			if err != nil {
				return nil, err
			}
			if lo > hi {
				return nil, domains.Diagnostic(DiagCode, at, "%s: the range [%d, %d] is empty", gl.Decl.Name, lo, hi)
			}
			f.Ranges = append(f.Ranges, [2]float64{float64(lo) / 1000, float64(hi) / 1000})
		}
		tol, err := r.IntField(gl.Value, "tolerance", at)
		if err != nil {
			return nil, err
		}
		f.Tolerance = float64(tol) * 1e-12
		if f.expr, err = parseF(f.Function.Body, f.Params, map[string]*fexpr{}); err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, nil
}

func isFloat(t *core.Term) bool {
	return t != nil && (t.Kind == core.KCon || t.Kind == core.KVar) && t.Name == "Float"
}

// fexpr is a Float expression: an operation (+ - * / neg sqrt) on its
// operands, an argument, or a constant.
type fexpr struct {
	op   string
	arg  int
	c    float64
	l, r *fexpr
	span ir.Span
}

// parseF reads a Float function body: Float arithmetic, float_sqrt,
// literals, the parameters and lets of Float values.
func parseF(t *core.Term, params []string, lets map[string]*fexpr) (*fexpr, error) {
	bad := func() error {
		return domains.Diagnostic(DiagCode, t.Span, "fp-check reads Float arithmetic (+ - * / negation, float_sqrt), literals, parameters and lets, not %s", t)
	}
	switch t.Kind {
	case core.KLit:
		if t.Name != "float" {
			return nil, bad()
		}
		c, err := strconv.ParseFloat(t.Text, 64)
		if err != nil {
			return nil, bad()
		}
		return &fexpr{op: "c", c: c, span: t.Span}, nil
	case core.KVar:
		if e, ok := lets[t.Name]; ok {
			return e, nil
		}
		if i := slices.Index(params, t.Name); i >= 0 {
			return &fexpr{op: "v", arg: i, span: t.Span}, nil
		}
		return nil, bad()
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 || t.Binds[0] == nil {
			return nil, bad()
		}
		v, err := parseF(t.Args[0], params, lets)
		if err != nil {
			return nil, err
		}
		inner := make(map[string]*fexpr, len(lets)+1)
		for k, x := range lets {
			inner[k] = x
		}
		inner[t.Binds[0].Name] = v
		return parseF(t.Args[1], params, inner)
	case core.KPrim:
		op, ok := map[string]string{"fadd": "+", "fsub": "-", "fmul": "*", "fdiv": "/", "fneg": "neg"}[t.Name]
		if !ok || (op == "neg") != (len(t.Args) == 1) || op != "neg" && len(t.Args) != 2 {
			return nil, bad()
		}
		l, err := parseF(t.Args[0], params, lets)
		if err != nil {
			return nil, err
		}
		if op == "neg" {
			return &fexpr{op: op, l: l, span: t.Span}, nil
		}
		r, err := parseF(t.Args[1], params, lets)
		if err != nil {
			return nil, err
		}
		return &fexpr{op: op, l: l, r: r, span: t.Span}, nil
	case core.KApp:
		if len(t.Args) == 2 && t.Args[0].Kind == core.KVar && t.Args[0].Name == "float_sqrt" {
			l, err := parseF(t.Args[1], params, lets)
			if err != nil {
				return nil, err
			}
			return &fexpr{op: "sqrt", l: l, span: t.Span}, nil
		}
	}
	return nil, bad()
}

// bound computes the value interval and an absolute error bound of e in a
// precision with unit roundoff u, by interval arithmetic on values and
// the standard model fl(x∘y) = (x∘y)(1+δ), |δ| ≤ u, propagating input
// errors (first-order forward analysis, as in FPTaylor and Rosa without
// the symbolic Taylor term).
func (f FP) bound(e *fexpr, u float64) (lo, hi, err float64, e2 error) {
	switch e.op {
	case "c":
		// A literal is rounded once on input.
		return e.c, e.c, math.Abs(e.c) * u, nil
	case "v":
		r := f.Ranges[e.arg]
		return r[0], r[1], 0, nil
	}
	mag := func(l, h float64) float64 { return math.Max(math.Abs(l), math.Abs(h)) }
	al, ah, ae, err1 := f.bound(e.l, u)
	if err1 != nil {
		return 0, 0, 0, err1
	}
	switch e.op {
	case "neg":
		return -ah, -al, ae, nil
	case "sqrt":
		if al < 0 {
			return 0, 0, 0, domains.Diagnostic(DiagCode, e.span, "%s: float_sqrt of an interval reaching below 0", f.Function.Name)
		}
		lo, hi = math.Sqrt(al), math.Sqrt(ah)
		if al-ae <= 0 {
			err = math.Sqrt(ae)
		} else {
			err = ae / (2 * math.Sqrt(al-ae))
		}
		return lo, hi, err + hi*u, nil
	}
	bl, bh, be, err2 := f.bound(e.r, u)
	if err2 != nil {
		return 0, 0, 0, err2
	}
	switch e.op {
	case "+":
		lo, hi, err = al+bl, ah+bh, ae+be
	case "-":
		lo, hi, err = al-bh, ah-bl, ae+be
	case "*":
		ps := []float64{al * bl, al * bh, ah * bl, ah * bh}
		lo, hi = slices.Min(ps), slices.Max(ps)
		err = mag(al, ah)*be + mag(bl, bh)*ae + ae*be
	case "/":
		if bl-be <= 0 && bh+be >= 0 {
			return 0, 0, 0, domains.Diagnostic(DiagCode, e.span, "%s: division by an interval that contains 0", f.Function.Name)
		}
		ps := []float64{al / bl, al / bh, ah / bl, ah / bh}
		lo, hi = slices.Min(ps), slices.Max(ps)
		minB := math.Min(math.Abs(bl), math.Abs(bh))
		err = (ae + mag(al, ah)*be/(minB-be)) / minB
	}
	return lo, hi, err + mag(lo, hi)*u, nil
}

// Precisions maps the IEEE 754 binary formats to their unit roundoff.
var Precisions = []struct {
	Name string
	U    float64
	Bits int // significand bits
}{{"binary16", math.Ldexp(1, -11), 11}, {"binary32", math.Ldexp(1, -24), 24}, {"binary64", math.Ldexp(1, -53), 53}}

// Check proves the rounding-error bound of the function in binary64 —
// the precision HILANG's Float computes in, operation by operation as
// written: the CORE mid-end and the backend never reassociate or contract
// Float arithmetic ("fp-check") — and rejects a specification whose
// tolerance the bound exceeds.
func (f FP) Check() (float64, error) {
	_, _, b, err := f.bound(f.expr, Precisions[2].U)
	if err != nil {
		return 0, err
	}
	if b > f.Tolerance {
		return 0, domains.Diagnostic(DiagCode, f.Span, "%s: the rounding error of %s can reach %.3g, above the %.3g tolerated", f.Spec, f.Function.Name, b, f.Tolerance)
	}
	return b, nil
}

// Tune selects the lowest precision whose bound meets the tolerance
// ("precision-tune") and validates the choice by evaluating the function
// in that precision (rounding every operation to its significand; the
// arguments are the grid points themselves) against binary64 on a grid
// over the argument ranges.
func (f FP) Tune() (string, float64, error) {
	for _, p := range Precisions {
		_, _, b, err := f.bound(f.expr, p.U)
		if err != nil {
			return "", 0, err
		}
		if b > f.Tolerance {
			continue
		}
		if err := f.validate(p.Bits, b); err != nil {
			return "", 0, err
		}
		return p.Name, b, nil
	}
	return "", 0, domains.Diagnostic(DiagCode, f.Span, "%s: no precision meets the tolerance of %s", f.Spec, f.Function.Name)
}

func roundTo(x float64, bits int) float64 {
	if bits >= 53 || x == 0 || math.IsInf(x, 0) || math.IsNaN(x) {
		return x
	}
	m, e := math.Frexp(x)
	scale := math.Ldexp(1, bits)
	return math.Ldexp(math.RoundToEven(m*scale)/scale, e)
}

func (f FP) eval(e *fexpr, args []float64, bits int) float64 {
	var v float64
	switch e.op {
	case "c":
		v = e.c
	case "v":
		return args[e.arg]
	case "neg":
		return -f.eval(e.l, args, bits)
	case "sqrt":
		v = math.Sqrt(f.eval(e.l, args, bits))
	default:
		a, b := f.eval(e.l, args, bits), f.eval(e.r, args, bits)
		switch e.op {
		case "+":
			v = a + b
		case "-":
			v = a - b
		case "*":
			v = a * b
		case "/":
			v = a / b
		}
	}
	return roundTo(v, bits)
}

func (f FP) validate(bits int, bound float64) error {
	const steps = 4
	args := make([]float64, len(f.Ranges))
	var rec func(i int) error
	rec = func(i int) error {
		if i == len(args) {
			if d := math.Abs(f.eval(f.expr, args, bits) - f.eval(f.expr, args, 53)); d > bound*(1+1e-9) {
				return domains.Diagnostic(DiagCode, f.Span, "%s: %s evaluated with %d significand bits at %v is off by %.3g, beyond its bound %.3g", f.Spec, f.Function.Name, bits, args, d, bound)
			}
			return nil
		}
		r := f.Ranges[i]
		for s := 0; s <= steps; s++ {
			args[i] = r[0] + (r[1]-r[0])*float64(s)/steps
			if err := rec(i + 1); err != nil {
				return err
			}
		}
		return nil
	}
	return rec(0)
}

// FormatBound renders an error bound for reports.
func FormatBound(x float64) string { return fmt.Sprintf("%.6g", x) }
