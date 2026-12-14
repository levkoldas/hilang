// Package synth implements the verified-synthesis passes of §48.2 over
// std::synth problems: typed constructor trees for the grammar, the
// examples, the sketch and the candidates of an Int function. A
// synthesized body is spliced into the module as HILANG code with one
// theorem per example, which the kernel proves (`by { simp }` unfolds the
// function on the example's inputs), so a synthesized function enters the
// program only as kernel-checked code.
package synth

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the synthesis passes.
const DiagCode = "domain-synth"

// ProblemType is the qualified name of std::synth's problem structure.
const ProblemType = "std::synth::Problem"

// Op is an expression node kind.
type Op uint8

const (
	OpVar Op = iota
	OpLit
	OpAdd
	OpSub
	OpMul
	OpIte  // Args[0] < Args[1] ? Args[2] : Args[3]
	OpHole // an integer hole of a sketch
	OpCall // a library component applied to Args
)

// Expr is an integer expression over the function's parameters.
type Expr struct {
	Op   Op
	N    int64  // OpVar: the parameter; OpLit: the value; OpHole: the hole
	Fn   string // OpCall: the component
	Args []*Expr
}

// Component is a library function the component synthesis composes: a
// std::int function whose result refinement the kernel proved.
type Component struct {
	Name  string // qualified
	Arity int
	Eval  func([]int64) int64
}

// Components are the law-checked library components (std::int).
var Components = []Component{
	{"std::int::maxInt", 2, func(a []int64) int64 { return max(a[0], a[1]) }},
	{"std::int::minInt", 2, func(a []int64) int64 { return min(a[0], a[1]) }},
	{"std::int::abs", 1, func(a []int64) int64 { return absInt(a[0]) }},
}

func absInt(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

func component(name string) *Component {
	for i := range Components {
		if Components[i].Name == name {
			return &Components[i]
		}
	}
	return nil
}

// Size counts the nodes.
func (e *Expr) Size() int {
	n := 1
	for _, a := range e.Args {
		n += a.Size()
	}
	return n
}

// Holes is the number of holes (one more than the largest hole number).
func (e *Expr) Holes() int {
	n := 0
	if e.Op == OpHole {
		n = int(e.N) + 1
	}
	for _, a := range e.Args {
		n = max(n, a.Holes())
	}
	return n
}

// String renders the expression as HILANG source over parameters x0, x1, ….
func (e *Expr) String() string {
	switch e.Op {
	case OpVar:
		return "x" + strconv.FormatInt(e.N, 10)
	case OpLit:
		if e.N < 0 {
			return "(" + strconv.FormatInt(e.N, 10) + ")"
		}
		return strconv.FormatInt(e.N, 10)
	case OpAdd, OpSub, OpMul:
		op := map[Op]string{OpAdd: "+", OpSub: "-", OpMul: "*"}[e.Op]
		return "(" + e.Args[0].String() + " " + op + " " + e.Args[1].String() + ")"
	case OpIte:
		return fmt.Sprintf("(if %s < %s then %s else %s)", e.Args[0], e.Args[1], e.Args[2], e.Args[3])
	case OpHole:
		return "?" + strconv.FormatInt(e.N, 10)
	}
	parts := []string{e.Fn}
	for _, a := range e.Args {
		parts = append(parts, a.String())
	}
	return "(" + strings.Join(parts, " ") + ")"
}

// Eval computes the expression on inputs with holes filled. ok is false
// when the checked arithmetic would trap (an Int overflow): such a term
// computes nothing on those inputs.
func (e *Expr) Eval(xs, holes []int64) (int64, bool) {
	switch e.Op {
	case OpVar:
		if int(e.N) >= len(xs) {
			return 0, false
		}
		return xs[e.N], true
	case OpLit:
		return e.N, true
	case OpHole:
		if int(e.N) >= len(holes) {
			return 0, false
		}
		return holes[e.N], true
	}
	vals := make([]int64, len(e.Args))
	for i, a := range e.Args {
		v, ok := a.Eval(xs, holes)
		if !ok {
			return 0, false
		}
		vals[i] = v
	}
	switch e.Op {
	case OpAdd:
		r := vals[0] + vals[1]
		return r, (r > vals[0]) == (vals[1] > 0)
	case OpSub:
		r := vals[0] - vals[1]
		return r, (r < vals[0]) == (vals[1] > 0)
	case OpMul:
		if vals[0] == 0 || vals[1] == 0 {
			return 0, true
		}
		r := vals[0] * vals[1]
		return r, r/vals[1] == vals[0] && !(vals[0] == -1 && vals[1] == math.MinInt64) && !(vals[1] == -1 && vals[0] == math.MinInt64)
	case OpIte:
		if vals[0] < vals[1] {
			return vals[2], true
		}
		return vals[3], true
	case OpCall:
		c := component(e.Fn)
		if c == nil {
			return 0, false
		}
		if c.Name == "std::int::abs" && vals[0] == math.MinInt64 {
			return 0, false
		}
		return c.Eval(vals), true
	}
	return 0, false
}

// Fill replaces the holes by values.
func (e *Expr) Fill(holes []int64) *Expr {
	if e.Op == OpHole {
		return &Expr{Op: OpLit, N: holes[e.N]}
	}
	c := *e
	c.Args = make([]*Expr, len(e.Args))
	for i, a := range e.Args {
		c.Args[i] = a.Fill(holes)
	}
	return &c
}

// Example is one input/output pair.
type Example struct {
	In  []int64
	Out int64
}

// Grammar is the productions a body may use.
type Grammar struct {
	Add, Sub, Mul, Ite bool
	Consts             []int64
}

// Candidate is an expression an agent proposed, with where it is written.
type Candidate struct {
	Expr *Expr
	Span ir.Span
}

// Problem is a synthesis problem.
type Problem struct {
	Decl       *core.Decl // the Problem global
	Name       string     // the function to synthesize
	Arity      int
	Grammar    Grammar
	Examples   []Example
	Feedback   []Example
	Sketch     *Expr
	Candidates []Candidate
}

// Span is where the problem is declared.
func (p Problem) Span() ir.Span { return p.Decl.Span }

// Extract reads the module's std::synth problems.
func Extract(v *domains.View) ([]Problem, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Problem
	for _, g := range typed.Globals(v, ProblemType) {
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, g.Decl.Span, "%s: a synthesis problem must be a constant", g.Decl.Name)
		}
		p, err := readProblem(r, g.Decl, g.Value)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, nil
}

// ExtractValue reads a problem value declared by d (the field of a
// specification).
func ExtractValue(v *domains.View, d *core.Decl, val domains.Value) (Problem, error) {
	return readProblem(typed.Reader{V: v, Code: DiagCode}, d, val)
}

func readProblem(r typed.Reader, d *core.Decl, val domains.Value) (Problem, error) {
	at := d.Span
	p := Problem{Decl: d}
	var err error
	if p.Name, err = r.StrField(val, "name", at); err != nil {
		return p, err
	}
	if !validName(p.Name) {
		return p, domains.Diagnostic(DiagCode, at, "%s: %q is not a function name", d.Name, p.Name)
	}
	arity, err := r.IntField(val, "arity", at)
	if err != nil {
		return p, err
	}
	if arity < 1 || arity > 6 {
		return p, domains.Diagnostic(DiagCode, at, "%s: arity %d is outside 1…6", d.Name, arity)
	}
	p.Arity = int(arity)
	gv, err := r.Field(val, "grammar", at)
	if err != nil {
		return p, err
	}
	prods, err := r.List(gv, at, "grammar")
	if err != nil {
		return p, err
	}
	for _, pr := range prods {
		switch typed.Ctor(pr) {
		case "PAdd":
			p.Grammar.Add = true
		case "PSub":
			p.Grammar.Sub = true
		case "PMul":
			p.Grammar.Mul = true
		case "PIte":
			p.Grammar.Ite = true
		case "PConst":
			n, err := r.Int(pr.Fields[0], at, "constant")
			if err != nil {
				return p, err
			}
			p.Grammar.Consts = append(p.Grammar.Consts, n)
		}
	}
	for _, f := range []string{"examples", "feedback"} {
		ev, err := r.Field(val, f, at)
		if err != nil {
			return p, err
		}
		exs, err := r.List(ev, at, f)
		if err != nil {
			return p, err
		}
		for _, x := range exs {
			in, err := r.Field(x, "inputs", at)
			if err != nil {
				return p, err
			}
			ins, err := r.Ints(in, at, "inputs")
			if err != nil {
				return p, err
			}
			if len(ins) != p.Arity {
				return p, domains.Diagnostic(DiagCode, spanOr(x.Span, at), "%s: an example has %d inputs, the function takes %d", d.Name, len(ins), p.Arity)
			}
			o, err := r.IntField(x, "output", at)
			if err != nil {
				return p, err
			}
			if f == "examples" {
				p.Examples = append(p.Examples, Example{ins, o})
			} else {
				p.Feedback = append(p.Feedback, Example{ins, o})
			}
		}
	}
	sv, err := r.Field(val, "sketch", at)
	if err != nil {
		return p, err
	}
	if typed.Ctor(sv) == "Some" {
		if p.Sketch, err = readExpr(r, sv.Fields[0], at); err != nil {
			return p, err
		}
	}
	cv, err := r.Field(val, "candidates", at)
	if err != nil {
		return p, err
	}
	cands, err := r.List(cv, at, "candidates")
	if err != nil {
		return p, err
	}
	for _, c := range cands {
		e, err := readExpr(r, c, at)
		if err != nil {
			return p, err
		}
		if e.Holes() > 0 {
			return p, domains.Diagnostic(DiagCode, spanOr(c.Span, at), "%s: candidate %s has holes", d.Name, e)
		}
		p.Candidates = append(p.Candidates, Candidate{e, spanOr(c.Span, at)})
	}
	return p, nil
}

func spanOr(s, def ir.Span) ir.Span {
	if s == (ir.Span{}) {
		return def
	}
	return s
}

func validName(s string) bool {
	if s == "" || !(s[0] == '_' || s[0] >= 'a' && s[0] <= 'z') {
		return false
	}
	for _, c := range s {
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

func readExpr(r typed.Reader, v domains.Value, at ir.Span) (*Expr, error) {
	sub := func(i int) (*Expr, error) { return readExpr(r, v.Fields[i], at) }
	switch c := typed.Ctor(v); c {
	case "X", "Lit", "Hole":
		n, err := r.Int(v.Fields[0], at, c+" argument")
		if err != nil {
			return nil, err
		}
		return &Expr{Op: map[string]Op{"X": OpVar, "Lit": OpLit, "Hole": OpHole}[c], N: n}, nil
	case "Add", "Sub", "Mul", "IteLt":
		e := &Expr{Op: map[string]Op{"Add": OpAdd, "Sub": OpSub, "Mul": OpMul, "IteLt": OpIte}[c]}
		for i := range v.Fields {
			a, err := sub(i)
			if err != nil {
				return nil, err
			}
			e.Args = append(e.Args, a)
		}
		return e, nil
	}
	return nil, domains.Diagnostic(DiagCode, spanOr(v.Span, at), "%s is not a constant std::synth expression", v)
}

// CheckGrammar validates the sketch and the candidates against the
// grammar and the function's parameters (sygu-grammar-check): every
// operator must be a production of the grammar, every literal a declared
// constant (sketch holes stand for any constant), every parameter one the
// function has.
func (p Problem) CheckGrammar() error {
	check := func(e *Expr, at ir.Span, what string) error {
		var bad string
		var walk func(e *Expr)
		walk = func(e *Expr) {
			switch e.Op {
			case OpVar:
				if e.N < 0 || int(e.N) >= p.Arity {
					bad = fmt.Sprintf("parameter X %d (the function takes %d)", e.N, p.Arity)
				}
			case OpLit:
				if !slices.Contains(p.Grammar.Consts, e.N) {
					bad = fmt.Sprintf("constant %d", e.N)
				}
			case OpAdd:
				if !p.Grammar.Add {
					bad = "addition"
				}
			case OpSub:
				if !p.Grammar.Sub {
					bad = "subtraction"
				}
			case OpMul:
				if !p.Grammar.Mul {
					bad = "multiplication"
				}
			case OpIte:
				if !p.Grammar.Ite {
					bad = "a conditional"
				}
			}
			for _, a := range e.Args {
				walk(a)
			}
		}
		walk(e)
		if bad != "" {
			return domains.Diagnostic(DiagCode, at, "%s: %s %s uses %s, which the grammar of %s does not produce", p.Decl.Name, what, e, bad, p.Name)
		}
		return nil
	}
	if p.Sketch != nil {
		if err := check(p.Sketch, p.Span(), "the sketch"); err != nil {
			return err
		}
	}
	for _, c := range p.Candidates {
		if err := check(c.Expr, c.Span, "candidate"); err != nil {
			return err
		}
	}
	return nil
}

// Spec is every example: the given ones and the feedback.
func (p Problem) Spec() []Example { return append(slices.Clone(p.Examples), p.Feedback...) }

// Counterexample is the first example of exs that e fails, or nil.
func Counterexample(e *Expr, exs []Example) *Example {
	for i := range exs {
		if got, ok := e.Eval(exs[i].In, nil); !ok || got != exs[i].Out {
			return &exs[i]
		}
	}
	return nil
}

// Refinement renders an example as the refinement it elaborates to
// (example-refine-elab): `name 1 2 = 3`.
func (p Problem) Refinement(ex Example) string {
	parts := []string{p.Name}
	for _, x := range ex.In {
		parts = append(parts, lit(x))
	}
	return strings.Join(parts, " ") + " = " + lit(ex.Out)
}

func lit(x int64) string {
	if x < 0 {
		return "(" + strconv.FormatInt(x, 10) + ")"
	}
	return strconv.FormatInt(x, 10)
}

// Source is the HILANG module defining name with body e and one theorem per
// example, proved by unfolding the definition.
func (p Problem) Source(e *Expr) string {
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::synth_%s where\n  @[open] import std::int\n\n", p.Name)
	params := make([]string, p.Arity)
	for i := range params {
		params[i] = fmt.Sprintf("(x%d : Int)", i)
	}
	fmt.Fprintf(&b, "  total fn %s %s : Int = %s\n\n", p.Name, strings.Join(params, " "), e)
	for i, ex := range p.Spec() {
		fmt.Fprintf(&b, "  theorem %s_example%d : %s := by { simp }\n", p.Name, i+1, p.Refinement(ex))
	}
	return b.String()
}

// Splice adds the synthesized function and its example theorems to md:
// the generated code is elaborated and kernel-checked (each example
// theorem proved), then added. It returns the generated names.
func (p Problem) Splice(md *core.ModuleData, e *Expr) ([]string, error) {
	gen, err := splice.Elaborate(p.Source(e))
	if err != nil {
		return nil, domains.Diagnostic(DiagCode, p.Span(), "%s: the synthesized %s = %s is not admitted: %v", p.Decl.Name, p.Name, e, err)
	}
	return splice.Add(md, gen, p.Span())
}

// Defined reports whether the module already defines the problem's
// function (written by hand, or synthesized by an earlier pass).
func (p Problem) Defined(v *domains.View) bool { return v.Decl(p.Name) != nil }

// VerifyDefinition proves the problem's function sound on its examples
// (type-example-verify): a function the module defines (synthesized or
// written) is evaluated on every example, its type must be Int in each
// parameter and result; before synthesis the synthesized term is checked
// instead. A failing example is rejected at the problem.
func (p Problem) VerifyDefinition(v *domains.View) (map[string]any, error) {
	d := v.Decl(p.Name)
	if d == nil {
		e, err := p.Synthesize()
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, p.Span(), "%v", err)
		}
		return map[string]any{"term": e.String(), "examples": uint64(len(p.Spec())), "defined": false}, nil
	}
	if d.Kind != "fn" || len(d.Params) != p.Arity || !isInt(d.Result) {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s is not a function of %d Int parameters returning Int, as %s requires", p.Name, p.Arity, p.Decl.Name)
	}
	for _, b := range d.Params {
		if !isInt(b.Type) {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: parameter %s is not an Int, as %s requires", p.Name, b.Name, p.Decl.Name)
		}
	}
	ev := v.Evaluator()
	for _, ex := range p.Spec() {
		env := map[string]domains.Value{}
		app := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: p.Name, Type: d.Result}}}
		for i, x := range ex.In {
			name := fmt.Sprintf("in%%%d", i)
			env[name] = domains.Value{Kind: domains.VInt, Int: x}
			app.Args = append(app.Args, &core.Term{Kind: core.KVar, Name: name})
		}
		got, ok := ev.Eval(app, env)
		if !ok || got.Kind != domains.VInt && got.Kind != domains.VNat {
			return nil, domains.Diagnostic(DiagCode, p.Span(), "%s: %s does not evaluate on the example's inputs", p.Decl.Name, p.Name)
		}
		if got.Int != ex.Out {
			return nil, domains.Diagnostic(DiagCode, p.Span(), "%s: %s gives %d, the example requires %s", p.Decl.Name, p.Name, got.Int, p.Refinement(ex))
		}
	}
	return map[string]any{"function": p.Name, "examples": uint64(len(p.Spec())), "defined": true}, nil
}

func isInt(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && t.Name == "Int"
}
