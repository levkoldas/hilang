// Package shader implements the GPU shader passes of §35.3 over HILANG code:
// compute kernels (`@[shader]` total functions over Int, read as data-flow
// graphs), the workgroup code performing std::shader `Gpu` operations,
// and the frame-typed geometry of std::shader points and directions.
package shader

import (
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected shader.
const DiagCode = "domain-shader"

// Kernel is a compute kernel: one invocation computes the function on
// its inputs; Ranges are the parameters' declared ranges.
type Kernel struct {
	Decl   string
	Span   ir.Span
	Graph  *dfg.Graph
	Ranges []Interval
}

// Interval is a closed integer interval.
type Interval struct{ Lo, Hi int64 }

// The lanes of the GPU lowering are 32-bit.
var i32 = Interval{math.MinInt32, math.MaxInt32}

func (a Interval) within(b Interval) bool { return a.Lo >= b.Lo && a.Hi <= b.Hi }

// Kernels returns every `@[shader]` function as a kernel.
func Kernels(v *domains.View) ([]Kernel, error) {
	var out []Kernel
	for _, d := range v.Attributed("shader") {
		g, err := dfg.Build(v.Data, d)
		if err != nil {
			return nil, err
		}
		k := Kernel{Decl: d.Name, Span: d.Span, Graph: g}
		for _, p := range d.Params {
			if p.Mult == ir.Erased {
				continue
			}
			k.Ranges = append(k.Ranges, paramRange(p))
		}
		out = append(out, k)
	}
	return out, nil
}

// paramRange reads a parameter's range from its refinement type (bounds
// on the bound variable in a conjunction), within the 32-bit lanes the
// kernel's inputs arrive in.
func paramRange(p *core.Binding) Interval {
	r := i32
	t := p.Type
	if t == nil || t.Kind != core.KRefine || t.Formula == nil {
		return r
	}
	v := t.Name
	if len(t.Binds) > 0 && t.Binds[0] != nil {
		v = t.Binds[0].Name
	}
	var visit func(f *core.Formula)
	visit = func(f *core.Formula) {
		switch f.Kind {
		case core.FormAnd:
			for _, a := range f.Args {
				visit(a)
			}
		case core.FormAtom:
			// c·v + k (comp) 0, from Left − Right; atoms over other
			// variables bound nothing here.
			if f.Left == nil || f.Right == nil {
				return
			}
			for _, side := range []*core.LinExpr{f.Left, f.Right} {
				for name := range side.Coeff {
					if name != v {
						return
					}
				}
			}
			c, k := f.Left.Coeff[v]-f.Right.Coeff[v], f.Left.Const-f.Right.Const
			if c != 1 && c != -1 {
				return
			}
			bound := -k * c // v (comp′) bound
			comp := f.Comp
			if c == -1 {
				comp = map[core.CompOp]core.CompOp{core.CompLe: core.CompGe, core.CompLt: core.CompGt, core.CompGe: core.CompLe, core.CompGt: core.CompLt, core.CompEq: core.CompEq, core.CompNe: core.CompNe}[comp]
			}
			switch comp {
			case core.CompLe:
				r.Hi = min(r.Hi, bound)
			case core.CompLt:
				r.Hi = min(r.Hi, bound-1)
			case core.CompGe:
				r.Lo = max(r.Lo, bound)
			case core.CompGt:
				r.Lo = max(r.Lo, bound+1)
			case core.CompEq:
				r.Lo, r.Hi = max(r.Lo, bound), min(r.Hi, bound)
			}
		}
	}
	visit(t.Formula)
	return r
}

// Ranges computes every node's interval (interval analysis of the
// kernel over its parameter ranges) and proves the 32-bit lowering exact
// ("shader-numeric-check"): every node stays in 32 bits and no divisor
// can be zero (or −1 over a minimal dividend), so the GPU computes HILANG's
// checked Int result bit for bit and needs no trap checks. Both arms of a
// conditional are checked: the GPU evaluates them both.
func (k Kernel) Check() ([]Interval, error) {
	g := k.Graph
	iv := make([]Interval, len(g.Nodes))
	for i, p := range g.Params {
		iv[p] = k.Ranges[i]
	}
	for i, n := range g.Nodes {
		switch n.Kind {
		case dfg.Param:
			continue
		case dfg.Const:
			iv[i] = Interval{n.Value, n.Value}
		case dfg.Select:
			a, b := iv[n.Args[1]], iv[n.Args[2]]
			iv[i] = Interval{min(a.Lo, b.Lo), max(a.Hi, b.Hi)}
		case dfg.Prim:
			r, err := primInterval(n.Op, iv[n.Args[0]], iv[n.Args[1]])
			if err != nil {
				return nil, domains.Diagnostic(DiagCode, n.Span, "%s: %v", k.Decl, err)
			}
			iv[i] = r
		default:
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: a %s node (%s) has no GPU lowering", k.Decl, n.Kind, n.Op)
		}
		if !iv[i].within(i32) {
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: %s ranges over [%d, %d], beyond the 32-bit lanes", k.Decl, nodeText(n), iv[i].Lo, iv[i].Hi)
		}
	}
	return iv, nil
}

func nodeText(n dfg.Node) string {
	if n.Kind == dfg.Prim {
		return "this " + n.Op
	}
	return "this " + n.Kind.String()
}

// primInterval is the interval of a primitive over operand intervals (in
// 128-bit-safe float arithmetic: every operand is within 32 bits).
func primInterval(op string, a, b Interval) (Interval, error) {
	corners := func(f func(x, y float64) float64) Interval {
		vs := []float64{f(float64(a.Lo), float64(b.Lo)), f(float64(a.Lo), float64(b.Hi)), f(float64(a.Hi), float64(b.Lo)), f(float64(a.Hi), float64(b.Hi))}
		lo, hi := slices.Min(vs), slices.Max(vs)
		return Interval{int64(max(lo, math.MinInt64/2)), int64(min(hi, math.MaxInt64/2))}
	}
	switch op {
	case "+", core.PrimAddWrap:
		return Interval{a.Lo + b.Lo, a.Hi + b.Hi}, nil
	case "-", core.PrimSubWrap:
		return Interval{a.Lo - b.Hi, a.Hi - b.Lo}, nil
	case "*", core.PrimMulWrap:
		return corners(func(x, y float64) float64 { return x * y }), nil
	case "/", "%", core.DivUnchecked, core.ModUnchecked:
		if b.Lo <= 0 && b.Hi >= 0 {
			return Interval{}, fmt.Errorf("the divisor ranges over [%d, %d], which contains 0", b.Lo, b.Hi)
		}
		if op == "/" || op == core.DivUnchecked {
			return corners(func(x, y float64) float64 { return math.Trunc(x / y) }), nil
		}
		m := max(abs(b.Lo), abs(b.Hi)) - 1
		lo, hi := -m, m
		if a.Lo >= 0 {
			lo = 0
		}
		if a.Hi <= 0 {
			hi = 0
		}
		return Interval{max(lo, -max(abs(a.Lo), abs(a.Hi))), min(hi, max(abs(a.Lo), abs(a.Hi)))}, nil
	case "&", "|", "^":
		if a.Lo < 0 || b.Lo < 0 {
			return i32, nil
		}
		top := int64(1)
		for top <= max(a.Hi, b.Hi) {
			top <<= 1
		}
		if op == "&" {
			return Interval{0, min(a.Hi, b.Hi)}, nil
		}
		return Interval{0, top - 1}, nil
	case "=", "==", "≡", "≠", "!=", "<", "≤", "<=", ">", "≥", ">=", "&&", "∧", "||", "∨":
		return Interval{0, 1}, nil
	}
	return Interval{}, fmt.Errorf("the operator %s has no GPU lowering", op)
}

func abs(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

// differentiable reports the primitives with a derivative.
var differentiable = map[string]bool{"+": true, "-": true, "*": true, core.PrimAddWrap: true, core.PrimSubWrap: true, core.PrimMulWrap: true}

// TypeAD types a `@[differentiable]` function (SLANG.D-style,
// "shader-ad-type-check"): every node on a path from a parameter to the
// result is differentiable — parameters, constants, +, −, ×, and
// conditionals whose condition is not differentiated — and it returns the
// forward-mode derivative of each such node with respect to each
// parameter as a data-flow graph size.
func TypeAD(v *domains.View) ([]map[string]any, error) {
	var out []map[string]any
	for _, d := range v.Attributed("differentiable") {
		g, err := dfg.Build(v.Data, d)
		if err != nil {
			return nil, err
		}
		active := make([]bool, len(g.Nodes)) // depends on a parameter
		for i, n := range g.Nodes {
			switch n.Kind {
			case dfg.Param:
				active[i] = true
			case dfg.Select:
				active[i] = active[n.Args[1]] || active[n.Args[2]]
			default:
				active[i] = slices.ContainsFunc(n.Args, func(a int) bool { return active[a] })
			}
		}
		// Nodes the result's derivative reads: walk back from the result
		// through differentiated operands (not conditions).
		need := make([]bool, len(g.Nodes))
		need[g.Result] = true
		tangents := 0
		for i := len(g.Nodes) - 1; i >= 0; i-- {
			if !need[i] || !active[i] {
				continue
			}
			n := g.Nodes[i]
			switch n.Kind {
			case dfg.Param:
			case dfg.Select:
				need[n.Args[1]], need[n.Args[2]] = true, true
			case dfg.Prim:
				if !differentiable[n.Op] {
					return nil, domains.Diagnostic(DiagCode, n.Span, "%s: %s is not differentiable, and the result depends on it through a parameter", d.Name, n.Op)
				}
				for _, a := range n.Args {
					need[a] = true
				}
			default:
				return nil, domains.Diagnostic(DiagCode, n.Span, "%s: a %s node (%s) has no derivative", d.Name, n.Kind, n.Op)
			}
			tangents++
		}
		out = append(out, map[string]any{"decl": d.Name, "tangent_nodes": tangents, "parameters": len(g.Params)})
	}
	return out, nil
}

// Fusion is a fused kernel k2 ∘ k1.
type Fusion struct {
	First, Second string
	Graph         *dfg.Graph
	Span          ir.Span
}

// Fusions reads every `Shader.fuse(k1, k2)` and composes the kernels'
// graphs into one (k2's parameter is k1's result).
func Fusions(v *domains.View) ([]Fusion, error) {
	var out []Fusion
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Shader" || ev.Op != "fuse" {
				continue
			}
			if len(ev.Values) != 2 || ev.Values[0].Kind != domains.VGlobal || ev.Values[1].Kind != domains.VGlobal {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: fuse takes two named kernels", t.Decl)
			}
			var gs [2]*dfg.Graph
			for i, val := range ev.Values {
				g, err := dfg.Build(v.Data, v.Decl(val.Name))
				if err != nil {
					return nil, err
				}
				if len(g.Params) != 1 {
					return nil, domains.Diagnostic(DiagCode, val.Span, "%s: a fused kernel takes one input", t.Decl)
				}
				gs[i] = g
			}
			out = append(out, Fusion{First: gs[0].Decl, Second: gs[1].Decl, Graph: compose(gs[0], gs[1]), Span: ev.Span})
		}
	}
	return out, nil
}

// compose is the graph of b ∘ a: a's nodes, then b's with b's parameter
// replaced by a's result.
func compose(a, b *dfg.Graph) *dfg.Graph {
	g := &dfg.Graph{Decl: a.Decl + "_" + b.Decl + "_fused", Params: slices.Clone(a.Params), Span: a.Span}
	g.Nodes = slices.Clone(a.Nodes)
	remap := make([]int, len(b.Nodes))
	for i, n := range b.Nodes {
		if n.Kind == dfg.Param {
			remap[i] = a.Result
			continue
		}
		n.Args = slices.Clone(n.Args)
		for j, x := range n.Args {
			n.Args[j] = remap[x]
		}
		remap[i] = len(g.Nodes)
		g.Nodes = append(g.Nodes, n)
	}
	g.Result = remap[b.Result]
	return g
}

// Function is the fused kernel as a HILANG function over the parameter of
// first: one let per graph node in order, a conditional for a select.
func (f Fusion) Function(first *core.Decl) (core.Decl, error) {
	g := f.Graph
	name := func(i int) string { return fmt.Sprintf("_n%d", i) }
	param := first.Params[0]
	terms := make([]*core.Term, len(g.Nodes))
	for i, n := range g.Nodes {
		ty := n.Type
		switch n.Kind {
		case dfg.Param:
			terms[i] = &core.Term{Kind: core.KVar, Name: param.Name, Type: param.Type, Span: n.Span}
		case dfg.Const:
			if isBool(ty) {
				terms[i] = &core.Term{Kind: core.KLit, Name: "bool", Text: fmt.Sprint(n.Value != 0), Type: ty, Span: n.Span}
			} else {
				terms[i] = &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n.Value), Value: uint64(n.Value), Type: ty, Span: n.Span}
			}
		case dfg.Prim:
			terms[i] = &core.Term{Kind: core.KPrim, Name: n.Op, Args: []*core.Term{ref(g, n.Args[0], name), ref(g, n.Args[1], name)}, Type: ty, Span: n.Span}
		case dfg.Select:
			terms[i] = &core.Term{Kind: core.KIf, Args: []*core.Term{ref(g, n.Args[0], name), ref(g, n.Args[1], name), ref(g, n.Args[2], name)}, Type: ty, Span: n.Span}
		default:
			return core.Decl{}, domains.Diagnostic(DiagCode, n.Span, "%s: a %s node cannot be fused", g.Decl, n.Kind)
		}
	}
	var body *core.Term
	if g.Nodes[g.Result].Kind == dfg.Param {
		body = terms[g.Result]
	} else {
		body = ref(g, g.Result, name)
	}
	for i := len(g.Nodes) - 1; i >= 0; i-- {
		if g.Nodes[i].Kind == dfg.Param {
			continue
		}
		n := g.Nodes[i]
		body = &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name(i), Mult: ir.Unrestricted, Type: n.Type, Span: n.Span}},
			Args: []*core.Term{terms[i], body}, Type: first.Result, Span: n.Span}
	}
	d := core.Decl{Kind: "fn", Name: g.Decl, Modifiers: []string{"total"}, Params: []*core.Binding{param}, Result: first.Result, Span: f.Span, Body: body}
	return d, nil
}

func ref(g *dfg.Graph, i int, name func(int) string) *core.Term {
	n := g.Nodes[i]
	if n.Kind == dfg.Param {
		return &core.Term{Kind: core.KVar, Name: n.Name, Type: n.Type, Span: n.Span}
	}
	return &core.Term{Kind: core.KVar, Name: name(i), Type: n.Type, Span: n.Span}
}

func isBool(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && t.Name == "Bool"
}

// Workgroup is a function performing Gpu operations, with its
// uniformity facts.
type Workgroup struct {
	Decl     string
	Barriers []Use // each barrier, NonUniform when control flow reaching it diverges
	Races    []ir.Span
	Depth    int // deepest nesting of divergent conditionals
}

// Use is an operation at a span under uniform or divergent control.
type Use struct {
	Span       ir.Span
	NonUniform bool
}

// Workgroups analyzes every function performing Gpu operations: the
// uniformity of each value (WGSL uniformity analysis: the invocation
// index and shared-memory loads vary per invocation, uniform inputs and
// parameters do not), barriers under divergent control, loads of shared
// memory stored since the last barrier, and the divergence depth.
func Workgroups(v *domains.View) ([]Workgroup, error) {
	var out []Workgroup
	for _, t := range v.Traces {
		if !slices.ContainsFunc(t.Events, func(e domains.Event) bool { return e.Effect == "Gpu" }) {
			continue
		}
		d := v.Decl(t.Decl)
		w := &Workgroup{Decl: d.Name}
		a := &uniformity{w: w}
		a.value(d.Body, map[string]bool{}, false, 0)
		out = append(out, *w)
	}
	return out, nil
}

type uniformity struct {
	w      *Workgroup
	stored bool // a shared-memory store since the last barrier
}

// value returns whether t varies across invocations (non-uniform); div is
// whether control is divergent, depth the divergent nesting.
func (a *uniformity) value(t *core.Term, env map[string]bool, div bool, depth int) bool {
	if t == nil {
		return false
	}
	a.w.Depth = max(a.w.Depth, depth)
	switch t.Kind {
	case core.KVar:
		return env[t.Name]
	case core.KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			x := a.value(t.Args[0], env, div, depth)
			inner := maps.Clone(env)
			inner[t.Binds[0].Name] = x
			return a.value(t.Args[1], inner, div, depth)
		}
	case core.KIf:
		if len(t.Args) == 3 {
			c := a.value(t.Args[0], env, div, depth)
			d := depth
			if c {
				d++
			}
			x := a.value(t.Args[1], env, div || c, d)
			y := a.value(t.Args[2], env, div || c, d)
			return c || x || y
		}
	case core.KPerform:
		var arg bool
		for _, x := range t.Args {
			arg = a.value(x, env, div, depth) || arg
		}
		if core.OperationEffect(t.Name) != "Gpu" {
			return arg
		}
		switch core.OperationName(t.Name) {
		case "invocation":
			return true
		case "uniform":
			return false
		case "barrier":
			a.w.Barriers = append(a.w.Barriers, Use{Span: t.Span, NonUniform: div})
			a.stored = false
			return false
		case "store":
			a.stored = true
			return false
		case "load":
			if a.stored {
				a.w.Races = append(a.w.Races, t.Span)
			}
			return true
		}
		return arg
	}
	var any bool
	for _, x := range t.Args {
		any = a.value(x, env, div, depth) || any
	}
	for _, c := range t.Cases {
		if c != nil {
			any = a.value(c.Body, env, div, depth) || any
		}
	}
	return any
}

// CheckUniformity enforces the WGSL rule that barriers are reached in
// uniform control flow ("uniformity-check").
func (w Workgroup) CheckUniformity() error {
	for _, b := range w.Barriers {
		if b.NonUniform {
			return domains.Diagnostic(DiagCode, b.Span, "%s: a barrier under control flow that diverges across invocations", w.Decl)
		}
	}
	return nil
}

// CheckBarriers proves producer-consumer synchronization ("barrier-sync-
// verify"): a load of shared memory is separated by a barrier from every
// store before it, so no invocation reads a slot another may still write.
func (w Workgroup) CheckBarriers() error {
	if len(w.Races) > 0 {
		return domains.Diagnostic(DiagCode, w.Races[0], "%s: this load reads shared memory stored since the last barrier", w.Decl)
	}
	return nil
}

// CheckGeometry rejects frame laundering ("geometry-type-check"): the
// type checker already keeps points, directions and frames apart; here a
// point or direction is rejected when it is built from the coordinates of
// one in another frame — only transform changes frames.
func CheckGeometry(v *domains.View) (int, error) {
	checked := 0
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Body == nil || strings.Contains(d.Name, "::") {
			continue
		}
		g := &geometry{decl: d.Name}
		if err := g.term(d.Body, map[string]string{}); err != nil {
			return checked, err
		}
		if g.used {
			checked++
		}
	}
	return checked, nil
}

type geometry struct {
	decl string
	used bool
}

// frameOf is the frame of a Point or Dir type, "" for other types.
func frameOf(t *core.Term) string {
	for t != nil && (t.Kind == core.KComputation || t.Kind == core.KRefine) && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil || t.Kind != core.KCon || len(t.Args) != 1 {
		return ""
	}
	if t.Name != "std::shader::Point" && t.Name != "std::shader::Dir" {
		return ""
	}
	return t.Args[0].String()
}

// term checks t, where env gives the frame of each coordinate variable.
func (g *geometry) term(t *core.Term, env map[string]string) error {
	if t == nil {
		return nil
	}
	if frameOf(t.Type) != "" {
		g.used = true
	}
	switch t.Kind {
	case core.KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			if err := g.term(t.Args[0], env); err != nil {
				return err
			}
			inner := maps.Clone(env)
			inner[t.Binds[0].Name] = g.frames(t.Args[0], env)
			return g.term(t.Args[1], inner)
		}
	case core.KMatch:
		if len(t.Args) == 1 {
			if err := g.term(t.Args[0], env); err != nil {
				return err
			}
			f := frameOf(t.Args[0].Type)
			for _, c := range t.Cases {
				inner := maps.Clone(env)
				if f != "" {
					g.used = true
					for _, n := range patternNames(c.Pattern, nil) {
						inner[n] = f
					}
				} else {
					for _, n := range patternNames(c.Pattern, nil) {
						delete(inner, n)
					}
				}
				if err := g.term(c.Body, inner); err != nil {
					return err
				}
			}
			return nil
		}
	case core.KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar && (t.Args[0].Name == "std::shader::Pt" || t.Args[0].Name == "std::shader::Dv") {
			g.used = true
			want := frameOf(t.Type)
			for _, x := range t.Args[1:] {
				if f := g.frames(x, env); f != "" && f != want {
					return domains.Diagnostic(DiagCode, t.Span, "%s: a coordinate of frame %s builds a value of frame %s; only transform changes frames", g.decl, f, want)
				}
			}
		}
	}
	for _, x := range t.Args {
		if err := g.term(x, env); err != nil {
			return err
		}
	}
	for _, c := range t.Cases {
		if c != nil {
			if err := g.term(c.Body, env); err != nil {
				return err
			}
		}
	}
	return nil
}

// frames is the frame the coordinates t reads come from ("" for none, the
// first one found otherwise).
func (g *geometry) frames(t *core.Term, env map[string]string) string {
	if t == nil {
		return ""
	}
	if t.Kind == core.KVar {
		return env[t.Name]
	}
	for _, x := range t.Args {
		if f := g.frames(x, env); f != "" {
			return f
		}
	}
	return ""
}

func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, x := range p.Args {
		out = patternNames(x, out)
	}
	return out
}

// Fuzz differentially tests the GPU lowering ("shader-backend-fuzz"): n
// random inputs within the parameters' ranges (their bounds included)
// run through every node of the graph with HILANG's checked semantics —
// both arms of a conditional, as the GPU evaluates them — and through the
// emitted SPIR-V (Run); an operation that traps on an input is rejected
// at its node with the input, and the two results must agree.
func (k Kernel) Fuzz(module []byte, n int, seed uint64) (int, error) {
	g := k.Graph
	r := rand.New(rand.NewPCG(seed, uint64(len(g.Nodes))))
	pick := func(iv Interval, i int) int64 {
		switch i {
		case 0:
			return iv.Lo
		case 1:
			return iv.Hi
		}
		return iv.Lo + r.Int64N(iv.Hi-iv.Lo+1)
	}
	for c := range n {
		args := make([]int64, len(g.Params))
		input := make([]int32, len(args))
		for i, iv := range k.Ranges {
			args[i] = pick(iv, (c+i)%max(n, 3))
			input[i] = int32(args[i])
		}
		want, err := evalAll(g, args)
		if err != nil {
			return c, domains.Diagnostic(DiagCode, err.node.Span, "%s: on input %v this %s traps (%v)", k.Decl, args, nodeName(err.node), err.err)
		}
		got, rerr := Run(module, input, 0)
		if rerr != nil {
			return c, domains.Diagnostic(DiagCode, k.Span, "%s: on input %v the SPIR-V lowering fails: %v", k.Decl, args, rerr)
		}
		if int64(got) != want {
			return c, domains.Diagnostic(DiagCode, k.Span, "%s: on input %v HILANG computes %d, the SPIR-V lowering %d", k.Decl, args, want, got)
		}
	}
	return n, nil
}

func nodeName(n dfg.Node) string {
	if n.Kind == dfg.Prim {
		return n.Op
	}
	return n.Kind.String()
}

type nodeError struct {
	node dfg.Node
	err  error
}

// evalAll evaluates every node in order with checked semantics.
func evalAll(g *dfg.Graph, args []int64) (int64, *nodeError) {
	vals := make([]int64, len(g.Nodes))
	for i, p := range g.Params {
		vals[p] = args[i]
	}
	for i, n := range g.Nodes {
		switch n.Kind {
		case dfg.Const:
			vals[i] = n.Value
		case dfg.Select:
			if vals[n.Args[0]] != 0 {
				vals[i] = vals[n.Args[1]]
			} else {
				vals[i] = vals[n.Args[2]]
			}
		case dfg.Prim:
			one := &dfg.Graph{Decl: g.Decl, Params: []int{0, 1}, Result: 2,
				Nodes: []dfg.Node{{Kind: dfg.Param}, {Kind: dfg.Param}, {Kind: dfg.Prim, Op: n.Op, Args: []int{0, 1}}}}
			v, err := one.Eval([]int64{vals[n.Args[0]], vals[n.Args[1]]})
			if err != nil {
				return 0, &nodeError{n, err}
			}
			vals[i] = v
		}
	}
	return vals[g.Result], nil
}
