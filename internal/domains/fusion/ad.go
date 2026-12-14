package fusion

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Automatic differentiation (ad-lower, §15.4): every `@[grad]` function f
// of Float parameters gets a generated forward-mode derivative f_jvp,
// which takes the point and a tangent per parameter and returns the
// directional derivative (a Jacobian-vector product). The derivative is
// built from f's CORE body by the chain rule on each operation, in
// A-normal form so every intermediate value is computed once; calls of
// other `@[grad]` functions use their derivatives. Each derivative is
// checked against central finite differences of f before it is added.
// std::ad's `jvp f x dx` and `jvp2 f x y dx dy` operations are then
// replaced by calls of f_jvp and leave every row: the compiler is the
// handler of the AD effect.

// adNode is a differentiable expression.
type adNode struct {
	op   string // lit var add sub mul div neg sqrt let if call; conditions: cmp and or bool
	text string // lit: the literal; var, let: the name; call: the callee; cmp: the operator
	val  float64
	args []*adNode // operands; let: value, body; if: condition, then, else
}

// Grad is one differentiated function.
type Grad struct {
	Decl     string
	Function string // the generated derivative
	Params   []string
	Checked  int // finite-difference comparisons
	Span     ir.Span
}

// adFunc is a `@[grad]` function read as a differentiable expression.
type adFunc struct {
	decl   *core.Decl
	params []string
	body   *adNode
	jvp    string
}

var adCompare = map[string]string{"flt": "<", "fle": "≤", "fgt": ">", "fge": "≥", "feq": "=", "fne": "≠"}

// adParse reads a CORE expression of a `@[grad]` function.
func adParse(t *core.Term, locals map[string]bool, grads map[string]*adFunc) (*adNode, error) {
	bad := func(what string) error {
		return domains.Diagnostic(DiagCode, t.Span, "%s is not differentiable: ad-lower reads Float arithmetic, float_sqrt, let, if on comparisons and calls of @[grad] functions", what)
	}
	parse := func(xs ...*core.Term) ([]*adNode, error) {
		out := make([]*adNode, len(xs))
		for i, x := range xs {
			n, err := adParse(x, locals, grads)
			if err != nil {
				return nil, err
			}
			out[i] = n
		}
		return out, nil
	}
	switch t.Kind {
	case core.KLit:
		switch t.Name {
		case "float":
			v, err := strconv.ParseFloat(t.Text, 64)
			if err != nil {
				return nil, bad("the literal " + t.Text)
			}
			return &adNode{op: "lit", text: t.Text, val: v}, nil
		case "bool":
			return &adNode{op: "bool", text: t.Text}, nil
		}
		return nil, bad("the literal " + t.Text)
	case core.KVar:
		if locals[t.Name] {
			return &adNode{op: "var", text: t.Name}, nil
		}
		return nil, bad(t.Name)
	case core.KPrim:
		args, err := parse(t.Args...)
		if err != nil {
			return nil, err
		}
		switch op := map[string]string{"fadd": "add", "fsub": "sub", "fmul": "mul", "fdiv": "div", "fneg": "neg", "∧": "and", "&&": "and", "∨": "or", "||": "or"}[t.Name]; {
		case op == "neg" && len(args) == 1, op != "" && op != "neg" && len(args) == 2:
			return &adNode{op: op, args: args}, nil
		}
		if c, ok := adCompare[t.Name]; ok && len(args) == 2 {
			return &adNode{op: "cmp", text: c, args: args}, nil
		}
		if (t.Name == "=" || t.Name == "≠") && len(args) == 2 && args[1].op == "bool" {
			return &adNode{op: "cmp", text: t.Name, args: args}, nil
		}
		return nil, bad("the operator " + t.Name)
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 || t.Binds[0].Type == nil || t.Binds[0].Type.Kind != core.KCon || t.Binds[0].Type.Name != "Float" {
			return nil, bad("a binding of a non-Float value")
		}
		v, err := adParse(t.Args[0], locals, grads)
		if err != nil {
			return nil, err
		}
		inner := bound(locals, t.Binds)
		body, err := adParse(t.Args[1], inner, grads)
		if err != nil {
			return nil, err
		}
		return &adNode{op: "let", text: t.Binds[0].Name, args: []*adNode{v, body}}, nil
	case core.KIf:
		args, err := parse(t.Args...)
		if err != nil {
			return nil, err
		}
		if len(args) != 3 {
			return nil, bad("this conditional")
		}
		return &adNode{op: "if", args: args}, nil
	case core.KApp:
		callee := t.Args[0]
		args, err := parse(t.Args[1:]...)
		if err != nil {
			return nil, err
		}
		switch {
		case callee.Kind == core.KVar && callee.Name == "float_sqrt" && len(args) == 1:
			return &adNode{op: "sqrt", args: args}, nil
		case callee.Kind == core.KVar && callee.Name == "float_of_int" && len(t.Args) == 2 && t.Args[1].Kind == core.KLit && t.Args[1].Name == "int":
			v, err := strconv.ParseInt(t.Args[1].Text, 10, 64)
			if err != nil {
				return nil, bad("the literal " + t.Args[1].Text)
			}
			return &adNode{op: "lit", text: strconv.FormatFloat(float64(v), 'f', 1, 64), val: float64(v)}, nil
		case callee.Kind == core.KVar && grads[callee.Name] != nil && len(args) == len(grads[callee.Name].params):
			return &adNode{op: "call", text: callee.Name, args: args}, nil
		}
		return nil, bad("this call")
	}
	return nil, bad("this expression")
}

// adEval evaluates an expression in binary64; conditions are 1 or 0.
func adEval(n *adNode, env map[string]float64, grads map[string]*adFunc) float64 {
	ev := func(i int) float64 { return adEval(n.args[i], env, grads) }
	truth := func(b bool) float64 {
		if b {
			return 1
		}
		return 0
	}
	switch n.op {
	case "lit":
		return n.val
	case "bool":
		return truth(n.text == "true")
	case "var":
		return env[n.text]
	case "add":
		return ev(0) + ev(1)
	case "sub":
		return ev(0) - ev(1)
	case "mul":
		return ev(0) * ev(1)
	case "div":
		return ev(0) / ev(1)
	case "neg":
		return -ev(0)
	case "sqrt":
		return math.Sqrt(ev(0))
	case "and":
		return truth(ev(0) != 0 && ev(1) != 0)
	case "or":
		return truth(ev(0) != 0 || ev(1) != 0)
	case "cmp":
		a, b := ev(0), ev(1)
		switch n.text {
		case "<":
			return truth(a < b)
		case "≤":
			return truth(a <= b)
		case ">":
			return truth(a > b)
		case "≥":
			return truth(a >= b)
		case "=":
			return truth(a == b)
		}
		return truth(a != b)
	case "let":
		inner := make(map[string]float64, len(env)+1)
		for k, v := range env {
			inner[k] = v
		}
		inner[n.text] = ev(0)
		return adEval(n.args[1], inner, grads)
	case "if":
		if ev(0) != 0 {
			return ev(1)
		}
		return ev(2)
	case "call":
		g := grads[n.text]
		inner := make(map[string]float64, len(g.params))
		for i, p := range g.params {
			inner[p] = ev(i)
		}
		return adEval(g.body, inner, grads)
	}
	panic("fusion: unknown AD node " + n.op)
}

// adPrint writes an expression as HILANG source.
func adPrint(n *adNode) string {
	p := func(i int) string { return adPrint(n.args[i]) }
	switch n.op {
	case "lit", "var", "bool":
		return n.text
	case "add", "sub", "mul", "div", "and", "or":
		op := map[string]string{"add": "+", "sub": "-", "mul": "*", "div": "/", "and": "∧", "or": "∨"}[n.op]
		return "(" + p(0) + " " + op + " " + p(1) + ")"
	case "cmp":
		return "(" + p(0) + " " + n.text + " " + p(1) + ")"
	case "neg":
		return "(- " + p(0) + ")"
	case "sqrt":
		return "(float_sqrt " + p(0) + ")"
	case "let":
		return "(let " + n.text + " = " + p(0) + " in " + p(1) + ")"
	case "if":
		return "(if " + p(0) + " then " + p(1) + " else " + p(2) + ")"
	case "call":
		parts := []string{n.text}
		for i := range n.args {
			parts = append(parts, p(i))
		}
		return "(" + strings.Join(parts, " ") + ")"
	}
	panic("fusion: unknown AD node " + n.op)
}

// jvpEmitter writes the A-normal form of an expression with its tangent:
// bindings, then the primal and tangent atoms ("" is a zero tangent).
type jvpEmitter struct {
	prefix string
	fresh  *int
	lets   []string
	tan    map[string]string
	grads  map[string]*adFunc
}

func (e *jvpEmitter) bind(expr string) string {
	*e.fresh++
	name := fmt.Sprintf("%s%d", e.prefix, *e.fresh)
	e.lets = append(e.lets, "let "+name+" = "+expr+" in ")
	return name
}

// sub is an emitter for a branch: its bindings stay in the branch.
func (e *jvpEmitter) sub() *jvpEmitter {
	tan := make(map[string]string, len(e.tan))
	for k, v := range e.tan {
		tan[k] = v
	}
	return &jvpEmitter{prefix: e.prefix, fresh: e.fresh, tan: tan, grads: e.grads}
}

func (e *jvpEmitter) block(result string) string {
	return "(" + strings.Join(e.lets, "") + result + ")"
}

// cond writes a condition over the primal values.
func (e *jvpEmitter) cond(n *adNode) string {
	switch n.op {
	case "bool":
		return n.text
	case "and", "or":
		op := map[string]string{"and": "∧", "or": "∨"}[n.op]
		return "(" + e.cond(n.args[0]) + " " + op + " " + e.cond(n.args[1]) + ")"
	case "cmp":
		if n.args[1].op == "bool" {
			return "(" + e.cond(n.args[0]) + " " + n.text + " " + n.args[1].text + ")"
		}
		a, _ := e.expr(n.args[0])
		b, _ := e.expr(n.args[1])
		return "(" + a + " " + n.text + " " + b + ")"
	}
	panic("fusion: not a condition: " + n.op)
}

// expr returns the primal and tangent atoms of n.
func (e *jvpEmitter) expr(n *adNode) (string, string) {
	switch n.op {
	case "lit":
		return n.text, ""
	case "var":
		return n.text, e.tan[n.text]
	case "add", "sub":
		a, da := e.expr(n.args[0])
		b, db := e.expr(n.args[1])
		op := map[string]string{"add": "+", "sub": "-"}[n.op]
		p := e.bind(a + " " + op + " " + b)
		switch {
		case da == "" && db == "":
			return p, ""
		case db == "":
			return p, da
		case da == "" && n.op == "add":
			return p, db
		case da == "":
			return p, e.bind("(- " + db + ")")
		}
		return p, e.bind(da + " " + op + " " + db)
	case "mul":
		a, da := e.expr(n.args[0])
		b, db := e.expr(n.args[1])
		p := e.bind(a + " * " + b)
		switch {
		case da == "" && db == "":
			return p, ""
		case db == "":
			return p, e.bind(da + " * " + b)
		case da == "":
			return p, e.bind(a + " * " + db)
		}
		return p, e.bind(da + " * " + b + " + " + a + " * " + db)
	case "div":
		a, da := e.expr(n.args[0])
		b, db := e.expr(n.args[1])
		p := e.bind(a + " / " + b)
		switch {
		case da == "" && db == "":
			return p, ""
		case db == "":
			return p, e.bind(da + " / " + b)
		case da == "":
			return p, e.bind("(- (" + p + " * " + db + ")) / " + b)
		}
		return p, e.bind("(" + da + " - " + p + " * " + db + ") / " + b)
	case "neg":
		a, da := e.expr(n.args[0])
		p := e.bind("(- " + a + ")")
		if da == "" {
			return p, ""
		}
		return p, e.bind("(- " + da + ")")
	case "sqrt":
		a, da := e.expr(n.args[0])
		p := e.bind("float_sqrt " + a)
		if da == "" {
			return p, ""
		}
		return p, e.bind(da + " / (2.0 * " + p + ")")
	case "call":
		g := e.grads[n.text]
		var args, tans []string
		zero := true
		for _, a := range n.args {
			x, dx := e.expr(a)
			args = append(args, x)
			if dx == "" {
				dx = "0.0"
			} else {
				zero = false
			}
			tans = append(tans, dx)
		}
		p := e.bind(n.text + " " + strings.Join(args, " "))
		if zero {
			return p, ""
		}
		return p, e.bind(g.jvp + " " + strings.Join(args, " ") + " " + strings.Join(tans, " "))
	case "let":
		v, dv := e.expr(n.args[0])
		e.lets = append(e.lets, "let "+n.text+" = "+v+" in ")
		e.tan[n.text] = dv
		return e.expr(n.args[1])
	case "if":
		c := e.cond(n.args[0])
		then, els := e.sub(), e.sub()
		p1, d1 := then.expr(n.args[1])
		p2, d2 := els.expr(n.args[2])
		p := e.bind("if " + c + " then " + then.block(p1) + " else " + els.block(p2))
		if d1 == "" && d2 == "" {
			return p, ""
		}
		zero := func(d string) string {
			if d == "" {
				return "0.0"
			}
			return d
		}
		return p, e.bind("if " + c + " then " + then.block(zero(d1)) + " else " + els.block(zero(d2)))
	}
	panic("fusion: unknown AD node " + n.op)
}

// names collects the variables an expression binds or reads.
func (n *adNode) names(out map[string]bool) {
	if n.op == "var" || n.op == "let" {
		out[n.text] = true
	}
	for _, a := range n.args {
		a.names(out)
	}
}

// freshPrefix is a prefix no name of the function starts with.
func freshPrefix(base string, used map[string]bool) string {
	for p := base; ; p += "_" {
		clash := false
		for n := range used {
			clash = clash || strings.HasPrefix(n, p)
		}
		if !clash {
			return p
		}
	}
}

// Differentiate generates the derivative of every `@[grad]` function,
// checks each against finite differences, and replaces std::ad's jvp and
// jvp2 operations by calls of the derivatives.
func Differentiate(v *domains.View) (*core.ModuleData, []Grad, error) {
	decls := v.Attributed("grad")
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	if len(decls) == 0 {
		// An operation with no @[grad] function to differentiate is
		// rejected at the operation.
		return nil, nil, replaceJVP(&out, nil)
	}
	grads := map[string]*adFunc{}
	var order []*adFunc
	for _, d := range decls {
		f := &adFunc{decl: d}
		if d.Kind != "fn" || d.Body == nil || d.Result == nil || d.Result.Kind != core.KCon || d.Result.Name != "Float" {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[grad] %s is not a function returning Float", d.Name)
		}
		for _, p := range d.Params {
			if p.Mult == ir.Erased || p.Type == nil || p.Type.Kind != core.KCon || p.Type.Name != "Float" {
				return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[grad] %s: parameter %s is not a Float", d.Name, p.Name)
			}
			f.params = append(f.params, p.Name)
		}
		f.jvp = d.Name + "_jvp"
		for k := 2; domains.FreshName(&out, f.jvp) != f.jvp || grads[f.jvp] != nil; k++ {
			f.jvp = fmt.Sprintf("%s_jvp%d", d.Name, k)
		}
		grads[d.Name] = f
		grads[f.jvp] = nil
		order = append(order, f)
	}
	for _, f := range order {
		delete(grads, f.jvp)
	}
	for _, f := range order {
		body, err := adParse(f.decl.Body, bound(nil, f.decl.Params), grads)
		if err != nil {
			return nil, nil, err
		}
		f.body = body
	}
	order, err := adTopological(order, grads)
	if err != nil {
		return nil, nil, err
	}
	// The generated module repeats the primal functions so the
	// derivatives that call them elaborate.
	var primals strings.Builder
	primals.WriteString("module ad::generated where\n")
	for _, f := range order {
		var ps []string
		for _, p := range f.params {
			ps = append(ps, "("+p+" : Float)")
		}
		fmt.Fprintf(&primals, "  total fn %s %s : Float = %s\n\n", f.decl.Name, strings.Join(ps, " "), adPrint(f.body))
	}
	for _, f := range order {
		used := map[string]bool{}
		for _, p := range f.params {
			used[p] = true
		}
		f.body.names(used)
		fresh := 0
		e := &jvpEmitter{prefix: freshPrefix("ad", used), fresh: &fresh, tan: map[string]string{}, grads: grads}
		tanPrefix := freshPrefix("tan_", used)
		var params []string
		for _, p := range f.params {
			params = append(params, "("+p+" : Float)")
		}
		for _, p := range f.params {
			e.tan[p] = tanPrefix + p
			params = append(params, "("+tanPrefix+p+" : Float)")
		}
		_, d := e.expr(f.body)
		if d == "" {
			d = "0.0"
		}
		fmt.Fprintf(&primals, "  total fn %s %s : Float\n    = %s\n\n", f.jvp, strings.Join(params, " "), e.block(d))
	}
	src := primals.String()
	var record []Grad
	// Callees first: a derivative's check evaluates the derivatives it
	// calls.
	for _, f := range order {
		gen, err := domains.Generate(src, f.decl.Span, f.jvp)
		if err != nil {
			return nil, nil, fmt.Errorf("fusion: the derivative of %s: %w", f.decl.Name, err)
		}
		g := Grad{Decl: f.decl.Name, Function: f.jvp, Params: f.params, Span: f.decl.Span}
		if g.Checked, err = f.checkFiniteDifferences(grads, &gen[0]); err != nil {
			return nil, nil, err
		}
		out.Decls = append(out.Decls, gen[0])
		record = append(record, g)
	}
	if err := replaceJVP(&out, grads); err != nil {
		return nil, nil, err
	}
	return &out, record, nil
}

// adTopological orders the `@[grad]` functions callees first and rejects
// recursion among them: a derivative would recurse without the
// termination measure of its function.
func adTopological(fs []*adFunc, grads map[string]*adFunc) ([]*adFunc, error) {
	state := map[string]int{}
	var order []*adFunc
	var visit func(f *adFunc) error
	var calls func(n *adNode) error
	calls = func(n *adNode) error {
		if n.op == "call" {
			if err := visit(grads[n.text]); err != nil {
				return err
			}
		}
		for _, a := range n.args {
			if err := calls(a); err != nil {
				return err
			}
		}
		return nil
	}
	visit = func(f *adFunc) error {
		switch state[f.decl.Name] {
		case 1:
			return domains.Diagnostic(DiagCode, f.decl.Span, "@[grad] %s is recursive: ad-lower differentiates non-recursive functions", f.decl.Name)
		case 2:
			return nil
		}
		state[f.decl.Name] = 1
		if err := calls(f.body); err != nil {
			return err
		}
		state[f.decl.Name] = 2
		order = append(order, f)
		return nil
	}
	for _, f := range fs {
		if err := visit(f); err != nil {
			return nil, err
		}
	}
	return order, nil
}

// adPoints are the coordinates of the finite-difference checks.
var adPoints = []float64{0.7, 1.3, 2.9, -1.7, 4.1}

// checkFiniteDifferences compares the derivative with central finite
// differences of f along every unit tangent at sample points; points
// where f is not finite nearby are skipped.
func (f *adFunc) checkFiniteDifferences(grads map[string]*adFunc, jvp *core.Decl) (int, error) {
	jf := &adFunc{decl: jvp}
	for _, p := range jvp.Params {
		jf.params = append(jf.params, p.Name)
	}
	body, err := adParse(jvp.Body, bound(nil, jvp.Params), grads)
	if err != nil {
		return 0, fmt.Errorf("fusion: the derivative of %s does not read back: %w", f.decl.Name, err)
	}
	jf.body = body
	grads[f.jvp] = jf
	checked := 0
	n := len(f.params)
	for k := range len(adPoints) {
		env := map[string]float64{}
		for i, p := range f.params {
			env[p] = adPoints[(k+i)%len(adPoints)]
		}
		for dir := range n {
			jenv := map[string]float64{}
			for i, p := range f.params {
				jenv[p] = env[p]
				jenv[jvp.Params[n+i].Name] = 0
			}
			jenv[jvp.Params[n+dir].Name] = 1
			got := adEval(jf.body, jenv, grads)
			x := env[f.params[dir]]
			h := 1e-6 * math.Max(1, math.Abs(x))
			shift := func(d float64) float64 {
				e := map[string]float64{}
				for k, v := range env {
					e[k] = v
				}
				e[f.params[dir]] = x + d
				return adEval(f.body, e, grads)
			}
			hi, lo := shift(h), shift(-h)
			want := (hi - lo) / (2 * h)
			if math.IsNaN(want) || math.IsInf(want, 0) || math.IsNaN(got) || math.IsInf(got, 0) {
				continue
			}
			if math.Abs(got-want) > 1e-4*math.Max(1, math.Abs(want)) {
				return 0, domains.Diagnostic(DiagCode, f.decl.Span, "the derivative of %s along %s at %v is %g, finite differences give %g", f.decl.Name, f.params[dir], env, got, want)
			}
			checked++
		}
	}
	return checked, nil
}

// replaceJVP replaces std::ad's operations by calls of the derivatives
// and removes the AD effect from every row.
func replaceJVP(md *core.ModuleData, grads map[string]*adFunc) error {
	if !slices.ContainsFunc(md.Decls, isADEffect) {
		return nil
	}
	byName := map[string]*core.Decl{}
	for i := range md.Decls {
		byName[md.Decls[i].Name] = &md.Decls[i]
	}
	var rewrite func(t *core.Term) (*core.Term, error)
	rewrite = func(t *core.Term) (*core.Term, error) {
		if t == nil {
			return nil, nil
		}
		if t.Kind == core.KPerform && adLabels[t.Name] {
			if len(t.Args) == 0 || t.Args[0].Kind != core.KVar || grads[t.Args[0].Name] == nil {
				return nil, domains.Diagnostic(DiagCode, t.Span, "%s differentiates a @[grad] function named at the operation", t.Name)
			}
			f := grads[t.Args[0].Name]
			if len(t.Args)-1 != 2*len(f.params) {
				return nil, domains.Diagnostic(DiagCode, t.Span, "%s takes %s's %d parameters and as many tangents", t.Name, f.decl.Name, len(f.params))
			}
			args := make([]*core.Term, 0, len(t.Args)-1)
			for _, a := range t.Args[1:] {
				r, err := rewrite(a)
				if err != nil {
					return nil, err
				}
				args = append(args, r)
			}
			call := domains.Call(byName[f.jvp], t.Span, args...)
			call.Type = t.Type
			call.Effect = core.Row{}
			return call, nil
		}
		c := *t
		changed := false
		if len(t.Args) > 0 {
			c.Args = slices.Clone(t.Args)
			for i, a := range t.Args {
				r, err := rewrite(a)
				if err != nil {
					return nil, err
				}
				if r != a {
					c.Args[i], changed = r, true
				}
			}
		}
		if len(t.Cases) > 0 {
			c.Cases = slices.Clone(t.Cases)
			for i, k := range t.Cases {
				r, err := rewrite(k.Body)
				if err != nil {
					return nil, err
				}
				if r != k.Body {
					nk := *k
					nk.Body = r
					c.Cases[i], changed = &nk, true
				}
			}
		}
		if !changed {
			return t, nil
		}
		return &c, nil
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil {
			continue
		}
		body, err := rewrite(d.Body)
		if err != nil {
			return err
		}
		d.Body = body
	}
	for l := range adLabels {
		domains.ReplaceLabelInModule(md, l, core.Row{})
	}
	// Nothing performs the effect any more: its declaration goes too, as
	// no target implements it.
	md.Decls = slices.DeleteFunc(md.Decls, isADEffect)
	return nil
}

// isADEffect reports std::ad's effect declaration: the native effect AD
// with the operations jvp and jvp2.
func isADEffect(d core.Decl) bool {
	if d.Kind != "effect" || d.Name != "AD" || !slices.Contains(d.Attributes, "native") || len(d.Ops) != 2 {
		return false
	}
	for _, op := range d.Ops {
		if op == nil || op.Name != "jvp" && op.Name != "jvp2" {
			return false
		}
	}
	return true
}

// adLabels are the row labels of std::ad's effect and its operations.
var adLabels = map[string]bool{"AD": true, "AD.jvp": true, "AD.jvp2": true}
