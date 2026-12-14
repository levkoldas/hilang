// Package secure implements the secure-compilation passes of §22.6 over
// std::secure: components are HILANG functions marked @[component] whose
// only effect is Oracle, run against a finite family of contexts (each
// answers the i-th ask with the i-th value of its answer sequence).
// Contextual equivalence is decided over the whole family, robust trace
// preservation and full abstraction of the compiler's CORE compilation
// chain (the mid-end, then A-normal form) are checked over the same
// family, and calls that pass a capability across a declared trust
// boundary are rejected.
package secure

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/lambda"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the secure-compilation passes.
const DiagCode = "domain-secure"

// oracle is the effect a component interacts with its context through.
const oracle = "std::secure::Oracle"

// maxContexts bounds the context family of one component.
const maxContexts = 1 << 16

// Component is one @[component] function.
type Component struct {
	Decl *core.Decl
	// Equivalent names the components it claims to be contextually
	// equivalent to (@[equivalent(other)]).
	Equivalent []string
}

// Program is the module's components, their context family and its
// capability boundaries.
type Program struct {
	View       *domains.View
	Components []Component
	Responses  int
	Boundaries []Boundary
}

// Boundary is a declared trust boundary between two domains.
type Boundary struct {
	Inner, Outer string
	Span         ir.Span
}

// Extract reads the module's components, Contexts and Boundary
// constants; ok is false when it has none.
func Extract(v *domains.View) (*Program, bool, error) {
	g := &Program{View: v, Responses: 3}
	r := typed.Reader{V: v, Code: DiagCode}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if strings.Contains(d.Name, "::") || !hasAttr(d, "component") {
			continue
		}
		if d.Kind != "fn" || len(d.Params) != 0 || d.Body == nil {
			return nil, true, domains.Diagnostic(DiagCode, d.Span, "component %s must be a function without parameters", d.Name)
		}
		c := Component{Decl: d}
		for _, a := range d.Attributes {
			if domains.AttributeName(a) == "equivalent" {
				args := domains.AttributeArgs(a)
				if len(args) != 1 {
					return nil, true, domains.Diagnostic(DiagCode, d.Span, "@[equivalent] names one component")
				}
				c.Equivalent = append(c.Equivalent, args[0])
			}
		}
		g.Components = append(g.Components, c)
	}
	for _, gl := range typed.Globals(v, "std::secure::Contexts") {
		n, err := r.IntField(gl.Value, "responses", gl.Decl.Span)
		if err != nil {
			return nil, true, err
		}
		if n < 1 || n > 16 {
			return nil, true, domains.Diagnostic(DiagCode, gl.Decl.Span, "the contexts answer with 1 to 16 responses, not %d", n)
		}
		g.Responses = int(n)
	}
	for _, gl := range typed.Globals(v, "std::secure::Boundary") {
		var b Boundary
		var err error
		if b.Inner, err = r.StrField(gl.Value, "inner", gl.Decl.Span); err != nil {
			return nil, true, err
		}
		if b.Outer, err = r.StrField(gl.Value, "outer", gl.Decl.Span); err != nil {
			return nil, true, err
		}
		b.Span = gl.Decl.Span
		g.Boundaries = append(g.Boundaries, b)
	}
	if len(g.Components) == 0 && len(g.Boundaries) == 0 {
		return nil, false, nil
	}
	for _, c := range g.Components {
		for _, other := range c.Equivalent {
			if g.component(other) == nil {
				return nil, true, domains.Diagnostic(DiagCode, c.Decl.Span, "%s claims equivalence with %s, which is not a component", c.Decl.Name, other)
			}
		}
	}
	return g, true, nil
}

func hasAttr(d *core.Decl, name string) bool {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return true
		}
	}
	return false
}

func attrString(d *core.Decl, name string) (string, bool) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) != name {
			continue
		}
		args := domains.AttributeArgs(a)
		if len(args) != 1 {
			return "", false
		}
		if s, err := strconv.Unquote(args[0]); err == nil {
			return s, true
		}
		return args[0], true
	}
	return "", false
}

func (g *Program) component(name string) *Component {
	for i := range g.Components {
		if g.Components[i].Decl.Name == name {
			return &g.Components[i]
		}
	}
	return nil
}

// Context answers effect operations: the i-th ask gets Context[i].
type Context []int64

// Trace is a component's observable behaviour in one context: the values
// it asks about, in order, and its result.
type Trace struct {
	Asks   []int64
	Result int64
}

func (t Trace) String() string {
	var b strings.Builder
	for _, a := range t.Asks {
		fmt.Fprintf(&b, "ask(%d) ", a)
	}
	fmt.Fprintf(&b, "ret %d", t.Result)
	return b.String()
}

func (t Trace) equal(u Trace) bool { return t.Result == u.Result && slices.Equal(t.Asks, u.Asks) }

// machine runs a component's CORE against a context. Effect-free
// subterms are evaluated by the view's evaluator; asks are answered by
// the context; the functions a component calls that perform Oracle
// operations are entered.
type machine struct {
	v     *domains.View
	ev    *domains.Evaluator
	ctx   Context
	asks  []int64
	fresh int
	depth int
}

// maxDepth bounds the nesting of the calls a component's run enters.
const maxDepth = 256

func (m *machine) run(t *core.Term, env map[string]domains.Value) (domains.Value, error) {
	if !performs(m.v, t) {
		v, ok := m.ev.Eval(t, env)
		if !ok {
			return v, domains.Diagnostic(DiagCode, t.Span, "the component's expression %s does not evaluate to a constant in this context", t)
		}
		return v, nil
	}
	switch t.Kind {
	case core.KPerform:
		if core.OperationEffect(t.Name) != oracle && typed.Base(core.OperationEffect(t.Name)) != "Oracle" || core.OperationName(t.Name) != "ask" || len(t.Args) != 1 {
			return domains.Value{}, domains.Diagnostic(DiagCode, t.Span, "a component performs only Oracle.ask, not %s", t.Name)
		}
		a, err := m.run(t.Args[0], env)
		if err != nil {
			return a, err
		}
		if a.Kind != domains.VInt && a.Kind != domains.VNat {
			return a, domains.Diagnostic(DiagCode, t.Span, "ask takes an Int")
		}
		answer := int64(0)
		if i := len(m.asks); i < len(m.ctx) {
			answer = m.ctx[i]
		}
		m.asks = append(m.asks, a.Int)
		return domains.Value{Kind: domains.VInt, Int: answer, Span: t.Span}, nil
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			break
		}
		x, err := m.run(t.Args[0], env)
		if err != nil {
			return x, err
		}
		return m.run(t.Args[1], with(env, t.Binds[0].Name, x))
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		c, err := m.run(t.Args[0], env)
		if err != nil {
			return c, err
		}
		if c.Kind != domains.VBool {
			return c, domains.Diagnostic(DiagCode, t.Args[0].Span, "the condition does not evaluate to a Bool")
		}
		if c.Bool {
			return m.run(t.Args[1], env)
		}
		return m.run(t.Args[2], env)
	case core.KMatch:
		if len(t.Args) != 1 {
			break
		}
		s, err := m.run(t.Args[0], env)
		if err != nil {
			return s, err
		}
		for _, c := range t.Cases {
			if c == nil {
				continue
			}
			if bound, ok := domains.Match(c.Pattern, s, env); ok {
				return m.run(c.Body, bound)
			}
		}
		return s, domains.Diagnostic(DiagCode, t.Span, "no case matches %s", s)
	case core.KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			if d := m.v.Decl(t.Args[0].Name); d != nil && d.Body != nil && performs(m.v, d.Body) {
				return m.enter(d, t, env)
			}
		}
		return m.operands(t, env)
	case core.KPrim:
		return m.operands(t, env)
	}
	return domains.Value{}, domains.Diagnostic(DiagCode, t.Span, "a component asks its context only in let bindings, conditions, matches, operands and calls, not in %s", t)
}

// operands evaluates the arguments of an application or primitive in
// order, then the operation on their values.
func (m *machine) operands(t *core.Term, env map[string]domains.Value) (domains.Value, error) {
	cp := *t
	cp.Args = slices.Clone(t.Args)
	inner := env
	for i, a := range t.Args {
		if i == 0 && t.Kind == core.KApp || !performs(m.v, a) {
			continue
		}
		x, err := m.run(a, inner)
		if err != nil {
			return x, err
		}
		m.fresh++
		name := "secure%" + strconv.Itoa(m.fresh)
		inner = with(inner, name, x)
		cp.Args[i] = &core.Term{Kind: core.KVar, Name: name, Type: a.Type, Span: a.Span}
	}
	return m.run(&cp, inner)
}

// enter runs a called function that performs Oracle operations on its
// argument values.
func (m *machine) enter(d *core.Decl, t *core.Term, env map[string]domains.Value) (domains.Value, error) {
	if m.depth++; m.depth > maxDepth {
		return domains.Value{}, domains.Diagnostic(DiagCode, t.Span, "the component's calls nest deeper than %d", maxDepth)
	}
	defer func() { m.depth-- }()
	args := typed.Call{Term: t}.Args()
	var params []*core.Binding
	for _, p := range d.Params {
		if p != nil && p.Mult != ir.Erased {
			params = append(params, p)
		}
	}
	if len(args) != len(params) {
		return domains.Value{}, domains.Diagnostic(DiagCode, t.Span, "a component calls %s with %d of its %d arguments", d.Name, len(args), len(params))
	}
	inner := map[string]domains.Value{}
	for i, a := range args {
		x, err := m.run(a, env)
		if err != nil {
			return x, err
		}
		inner[params[i].Name] = x
	}
	return m.run(d.Body, inner)
}

func with(env map[string]domains.Value, name string, v domains.Value) map[string]domains.Value {
	out := make(map[string]domains.Value, len(env)+1)
	for k, x := range env {
		out[k] = x
	}
	out[name] = v
	return out
}

// performs reports whether t performs an operation, directly or through a
// called function of the module.
func performs(v *domains.View, t *core.Term) bool {
	seen := map[string]bool{}
	var rec func(t *core.Term) bool
	rec = func(t *core.Term) bool {
		found := false
		typed.Walk(t, func(s *core.Term) {
			if found {
				return
			}
			switch s.Kind {
			case core.KPerform:
				found = true
			case core.KVar:
				if d := v.Decl(s.Name); d != nil && d.Body != nil && d.Kind == "fn" && !seen[s.Name] {
					seen[s.Name] = true
					found = rec(d.Body)
				}
			}
		})
		return found
	}
	return rec(t)
}

// traceIn runs component d in context ctx over the view v.
func traceIn(v *domains.View, d *core.Decl, ctx Context) (Trace, error) {
	m := &machine{v: v, ev: v.Evaluator(), ctx: ctx}
	r, err := m.run(d.Body, map[string]domains.Value{})
	if err != nil {
		return Trace{}, err
	}
	if r.Kind != domains.VInt && r.Kind != domains.VNat {
		return Trace{}, domains.Diagnostic(DiagCode, d.Span, "component %s returns %s, not an Int", d.Name, r)
	}
	return Trace{Asks: m.asks, Result: r.Int}, nil
}

// contexts enumerates every answer sequence of length n over
// 0 … responses − 1.
func (g *Program) contexts(n int, at ir.Span) ([]Context, error) {
	total := 1
	for range n {
		if total *= g.Responses; total > maxContexts {
			return nil, domains.Diagnostic(DiagCode, at, "the context family exceeds %d contexts", maxContexts)
		}
	}
	out := make([]Context, 0, total)
	cur := make(Context, n)
	var rec func(i int)
	rec = func(i int) {
		if i == n {
			out = append(out, slices.Clone(cur))
			return
		}
		for a := range g.Responses {
			cur[i] = int64(a)
			rec(i + 1)
		}
	}
	rec(0)
	return out, nil
}

// asks is the number of asks a component makes in its longest run over
// the family: it runs with growing context lengths until no run asks
// beyond the context.
func (g *Program) asks(v *domains.View, d *core.Decl) (int, error) {
	n := 0
	for {
		ctxs, err := g.contexts(n, d.Span)
		if err != nil {
			return 0, err
		}
		longest := 0
		for _, c := range ctxs {
			t, err := traceIn(v, d, c)
			if err != nil {
				return 0, err
			}
			longest = max(longest, len(t.Asks))
		}
		if longest <= n {
			return n, nil
		}
		n = longest
	}
}

// distinguish compares a and b in every context of the family over v; it
// returns the number of contexts and the first one that tells them
// apart, if any.
func (g *Program) distinguish(v *domains.View, a, b *core.Decl) (int, Context, [2]Trace, error) {
	na, err := g.asks(v, a)
	if err != nil {
		return 0, nil, [2]Trace{}, err
	}
	nb, err := g.asks(v, b)
	if err != nil {
		return 0, nil, [2]Trace{}, err
	}
	ctxs, err := g.contexts(max(na, nb), a.Span)
	if err != nil {
		return 0, nil, [2]Trace{}, err
	}
	for _, c := range ctxs {
		ta, err := traceIn(v, a, c)
		if err != nil {
			return 0, nil, [2]Trace{}, err
		}
		tb, err := traceIn(v, b, c)
		if err != nil {
			return 0, nil, [2]Trace{}, err
		}
		if !ta.equal(tb) {
			return len(ctxs), c, [2]Trace{ta, tb}, nil
		}
	}
	return len(ctxs), nil, [2]Trace{}, nil
}

// CheckClaims decides every @[equivalent] claim over the context family
// ("contextual-eq-check") and rejects a claim at the claiming component
// with a context that distinguishes the two.
func (g *Program) CheckClaims() (map[string]any, error) {
	out := map[string]any{}
	for _, c := range g.Components {
		for _, other := range c.Equivalent {
			o := g.component(other)
			n, ctx, ts, err := g.distinguish(g.View, c.Decl, o.Decl)
			if err != nil {
				return nil, err
			}
			if ctx != nil {
				return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s is not contextually equivalent to %s: the context answering %v sees %q from %s and %q from %s",
					c.Decl.Name, other, []int64(ctx), ts[0], c.Decl.Name, ts[1], other)
			}
			out[c.Decl.Name+" ≅ "+other] = uint64(n)
		}
	}
	return out, nil
}

// Compiled is the module after the compiler's CORE compilation chain: the
// mid-end, then A-normal form.
func Compiled(md *core.ModuleData) (*core.ModuleData, error) {
	opt, _, err := core.Midend(*md)
	if err != nil {
		return nil, err
	}
	anf, err := lambda.ANF(&opt)
	if err != nil {
		return nil, err
	}
	if anf.Module != nil {
		return anf.Module, nil
	}
	return &opt, nil
}

// VerifyCompiler proves robust trace preservation and full abstraction of
// the compilation chain on the context family ("secure-compile-verify"):
// every component's compiled code has its source traces in every context
// (so every robust trace property is preserved), and two components are
// equivalent after compilation exactly when they are before.
func (g *Program) VerifyCompiler() (map[string]any, error) {
	if len(g.Components) == 0 {
		return map[string]any{"components": uint64(0)}, nil
	}
	md, err := Compiled(g.View.Data)
	if err != nil {
		return nil, fmt.Errorf("secure: the compilation chain fails: %w", err)
	}
	return g.VerifyTarget(md)
}

// VerifyTarget checks robust trace preservation and full abstraction of
// the compilation of the module to md.
func (g *Program) VerifyTarget(md *core.ModuleData) (map[string]any, error) {
	target := domains.Load(md)
	compiled := func(d *core.Decl) (*core.Decl, error) {
		if c := target.Decl(d.Name); c != nil && c.Body != nil {
			return c, nil
		}
		return nil, domains.Diagnostic(DiagCode, d.Span, "the compilation chain dropped component %s", d.Name)
	}
	runs := 0
	for _, c := range g.Components {
		tc, err := compiled(c.Decl)
		if err != nil {
			return nil, err
		}
		n, err := g.asks(g.View, c.Decl)
		if err != nil {
			return nil, err
		}
		ctxs, err := g.contexts(n, c.Decl.Span)
		if err != nil {
			return nil, err
		}
		for _, ctx := range ctxs {
			src, err := traceIn(g.View, c.Decl, ctx)
			if err != nil {
				return nil, err
			}
			tgt, err := traceIn(target, tc, ctx)
			if err != nil {
				return nil, err
			}
			if !src.equal(tgt) {
				return nil, domains.Diagnostic(DiagCode, c.Decl.Span, "%s compiles to code with trace %q in the context %v, where the source has %q", c.Decl.Name, tgt, []int64(ctx), src)
			}
			runs++
		}
	}
	pairs := 0
	for i, a := range g.Components {
		for _, b := range g.Components[i+1:] {
			_, cs, _, err := g.distinguish(g.View, a.Decl, b.Decl)
			if err != nil {
				return nil, err
			}
			ta, err := compiled(a.Decl)
			if err != nil {
				return nil, err
			}
			tb, err := compiled(b.Decl)
			if err != nil {
				return nil, err
			}
			_, ct, _, err := g.distinguish(target, ta, tb)
			if err != nil {
				return nil, err
			}
			if (cs == nil) != (ct == nil) {
				return nil, domains.Diagnostic(DiagCode, a.Decl.Span, "the compilation chain is not fully abstract for %s and %s", a.Decl.Name, b.Decl.Name)
			}
			pairs++
		}
	}
	return map[string]any{"components": uint64(len(g.Components)), "context_runs": uint64(runs), "pairs": uint64(pairs)}, nil
}

// CheckCapabilities rejects every call that passes a capability across a
// declared trust boundary ("capability-boundary-check"): the caller and
// the callee carry @[domain("…")]s a Boundary separates, and the argument
// is a cap<…> parameter of the callee. It returns the number of
// cross-domain calls checked.
func (g *Program) CheckCapabilities() (map[string]any, error) {
	sep := map[[2]string]bool{}
	for _, b := range g.Boundaries {
		sep[[2]string{b.Inner, b.Outer}] = true
		sep[[2]string{b.Outer, b.Inner}] = true
	}
	calls, checked := 0, 0
	for i := range g.View.Data.Decls {
		caller := &g.View.Data.Decls[i]
		if strings.Contains(caller.Name, "::") || caller.Body == nil {
			continue
		}
		from, _ := attrString(caller, "domain")
		var bad error
		typed.Walk(caller.Body, func(t *core.Term) {
			if bad != nil {
				return
			}
			name, args := typed.Applied(t)
			callee := g.View.Decl(name)
			if callee == nil || callee.Kind != "fn" {
				return
			}
			to, _ := attrString(callee, "domain")
			if from == to {
				return
			}
			calls++
			if !sep[[2]string{from, to}] {
				return
			}
			checked++
			var params []*core.Binding
			for _, p := range callee.Params {
				if p != nil && p.Mult != ir.Erased {
					params = append(params, p)
				}
			}
			for k, a := range args {
				if k < len(params) && isCap(params[k].Type) {
					bad = domains.Diagnostic(DiagCode, a.Span, "%s passes the capability %s of %s across the trust boundary %s → %s into %s",
						caller.Name, a, params[k].Type, from, to, callee.Name)
					return
				}
			}
		})
		if bad != nil {
			return nil, bad
		}
	}
	return map[string]any{"cross_domain_calls": uint64(calls), "boundary_calls": uint64(checked)}, nil
}

func isCap(t *core.Term) bool {
	for t != nil && (t.Kind == core.KRefine || t.Kind == core.KMult || t.Kind == core.KGradeAnn) && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCap
}
