package zk

import (
	"fmt"
	"math/rand/v2"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/hash"
)

// Output is the public output variable of a function circuit.
const Output = "out"

// DiagCode is the diagnostic code of a function that is not a circuit.
const DiagCode = "domain-zk"

// The field operations of std::field (p = P): a call of one is one
// operation of the circuit.
var fieldOps = map[string]byte{"std::field::add": '+', "std::field::sub": '-', "std::field::mul": '*'}

// Evaluator runs a function of the view on Int arguments with HILANG's
// checked semantics; ok is false when the call traps.
type Evaluator func(args []int64) (int64, bool)

// evaluator calls d through the view's evaluator of closed terms.
func evaluator(v *domains.View, d *core.Decl) Evaluator {
	return func(args []int64) (int64, bool) {
		call := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: d.Name}}}
		for _, a := range args {
			call.Args = append(call.Args, &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(a, 10), Value: uint64(a),
				Type: &core.Term{Kind: core.KCon, Name: "Int"}})
		}
		r, ok := v.Eval(call)
		if !ok || (r.Kind != domains.VInt && r.Kind != domains.VNat) {
			return 0, false
		}
		return r.Int, true
	}
}

// Functions compiles every `@[zk]` function of the view to a circuit, in
// module order.
func Functions(v *domains.View) ([]*Circuit, error) {
	var out []*Circuit
	for _, d := range v.Attributed("zk") {
		g, err := dfg.Build(v.Data, d)
		if err != nil {
			return nil, err
		}
		c, err := FromGraph(g, evaluator(v, d))
		if err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, nil
}

// IVCs compiles every `@[ivc(n, s₁, …, s_k)]` function of the view to an
// incrementally verifiable computation: the function of k Int
// parameters is the step of the recurrence (x₁, …, x_k) ↦ (x₂, …, x_k,
// f(x₁, …, x_k)), run n ≥ 1 times from the state (s₁, …, s_k).
func IVCs(v *domains.View) ([]*Circuit, error) {
	var out []*Circuit
	for _, d := range v.Attributed("ivc") {
		args, _ := d.Attr("ivc")
		g, err := dfg.Build(v.Data, d)
		if err != nil {
			return nil, err
		}
		c, err := FromGraph(g, evaluator(v, d))
		if err != nil {
			return nil, err
		}
		nums := make([]int64, len(args))
		for i, a := range args {
			n, err := strconv.ParseInt(a, 10, 64)
			if err != nil {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[ivc(%s)]: %v", d.Name, a, err)
			}
			nums[i] = n
		}
		if len(nums) != 1+len(c.Private) || nums[0] < 1 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[ivc(n, s₁, …, s_%d)] needs n ≥ 1 steps and an initial value per parameter", d.Name, len(c.Private))
		}
		c.Steps, c.Init = int(nums[0]), nums[1:]
		c.StepIn = c.Private
		c.StepOut = append(append([]string(nil), c.Private[1:]...), Output)
		out = append(out, c)
	}
	return out, nil
}

// FromGraph builds the circuit of a function's data-flow graph: its Int
// parameters are the private inputs, its result the public output Output.
// A value used more than once is assigned to its own variable; every
// other operation stays inside the expression that uses it. +, − and × on
// Int and the std::field operations are circuit operations; anything
// else is reported at its source span. The witness is a sample input;
// CompileChecked also checks the circuit against eval, the function's
// checked evaluation, on further samples.
func FromGraph(g *dfg.Graph, eval Evaluator) (*Circuit, error) {
	c := &Circuit{Name: g.Decl, Public: []string{Output}, Witness: map[string]int64{}, eval: eval, field: fieldEvaluator(g)}
	names := map[int]string{}
	for _, p := range g.Params {
		n := &g.Nodes[p]
		if n.Name == Output {
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: parameter %s is the name of the circuit's output", g.Decl, Output)
		}
		if !isInt(n.Type) {
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: parameter %s has type %s; circuit inputs are Int", g.Decl, n.Name, n.Type)
		}
		names[p] = n.Name
		c.Private = append(c.Private, n.Name)
	}
	var tree func(id int) (*expr, error)
	tree = func(id int) (*expr, error) {
		if v, ok := names[id]; ok {
			return &expr{op: 'v', v: v}, nil
		}
		n := &g.Nodes[id]
		op, field := fieldOps[n.Op]
		switch {
		case n.Kind == dfg.Const && isInt(n.Type):
			return &expr{op: 'n', n: n.Value}, nil
		case n.Kind == dfg.Prim && (n.Op == "+" || n.Op == "-" || n.Op == "*") && len(n.Args) == 2,
			n.Kind == dfg.Call && field && len(n.Args) == 2:
			if !field {
				op = n.Op[0]
			}
			l, err := tree(n.Args[0])
			if err != nil {
				return nil, err
			}
			r, err := tree(n.Args[1])
			if err != nil {
				return nil, err
			}
			return &expr{op: op, l: l, r: r}, nil
		}
		what := n.Kind.String()
		if n.Op != "" {
			what += " " + n.Op
		}
		return nil, domains.Diagnostic(DiagCode, n.Span, "%s: %s is not an arithmetic circuit operation (+, -, * on Int or a std::field operation)", g.Decl, what)
	}
	define := func(name string, id int) error {
		e, err := tree(id)
		if err != nil {
			return err
		}
		c.Assigns = append(c.Assigns, Assign{Target: name, Expr: e})
		return nil
	}
	uses := g.Uses()
	for id := range g.Nodes {
		n := &g.Nodes[id]
		if id == g.Result || len(uses[id]) < 2 || (n.Kind != dfg.Prim && n.Kind != dfg.Call) {
			continue
		}
		name := fmt.Sprintf("%%v%d", id)
		if err := define(name, id); err != nil {
			return nil, err
		}
		names[id] = name
	}
	if err := define(Output, g.Result); err != nil {
		return nil, err
	}
	for i, p := range c.Private {
		c.Witness[p] = sample(witnessSample, i)
	}
	return c, nil
}

// isInt reports Int, Nat and their refinements.
func isInt(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && (t.Name == "Int" || t.Name == "Nat")
}

// fieldEvaluator evaluates the data-flow graph directly in F_p: the
// reference the compiled constraint system is tested against.
func fieldEvaluator(g *dfg.Graph) func([]uint64) uint64 {
	return func(in []uint64) uint64 {
		vals := make([]uint64, len(g.Nodes))
		for i, p := range g.Params {
			vals[p] = in[i]
		}
		param := make(map[int]bool, len(g.Params))
		for _, p := range g.Params {
			param[p] = true
		}
		for id := range g.Nodes {
			n := &g.Nodes[id]
			if param[id] {
				continue
			}
			switch {
			case n.Kind == dfg.Const:
				vals[id] = elem(n.Value)
			case len(n.Args) == 2:
				op := n.Op[0]
				if f, ok := fieldOps[n.Op]; ok {
					op = f
				}
				a, b := vals[n.Args[0]], vals[n.Args[1]]
				switch op {
				case '+':
					vals[id] = add(a, b)
				case '-':
					vals[id] = sub(a, b)
				default:
					vals[id] = mul(a, b)
				}
			}
		}
		return vals[g.Result]
	}
}

// Samples the function's checked integer semantics is compared on: input
// j of sample k is 3k + j − 3, so the samples cover negative, zero and
// positive inputs; the field identity is tested at random points.
const (
	graphSamples  = 4
	witnessSample = 2
	fieldPoints   = 32
)

func sample(k, j int) int64 { return int64(3*k+j) - 3 }

// checkFunction proves a function circuit computes its function:
//
//   - the constraint system determines its witness from the inputs
//     (CheckDetermined), over all constraints;
//   - it computes the function's polynomial: at fieldPoints random points
//     of F_pⁿ the generated witness satisfies every constraint and its
//     output equals the data-flow graph evaluated directly in the field.
//     Two distinct polynomials of degree d agree on a random point with
//     probability at most d/p (Schwartz–Zippel), so a wrong compilation
//     survives with probability at most (d/p)^fieldPoints;
//   - the graph is the function: on the small samples where the function's
//     checked integer evaluation returns, the circuit's output is its
//     result in the field.
func (c *Circuit) checkFunction(r *R1CS) error {
	if err := r.CheckDetermined(c.Name, c.Private); err != nil {
		return err
	}
	seed := hash.Bytes([]byte(fmt.Sprint(c.Name, len(r.Cons), len(r.Names))))
	rng := rand.New(rand.NewChaCha8(seed))
	in := make([]uint64, len(c.Private))
	inputs := make(map[string]int64, len(c.Private))
	for range fieldPoints {
		for j, p := range c.Private {
			in[j] = rng.Uint64N(P)
			inputs[p] = int64(in[j])
		}
		z, err := c.WitnessVector(r, inputs)
		if err != nil {
			return err
		}
		if err := r.Satisfied(z, 1, nil); err != nil {
			return fmt.Errorf("zk: %s at %v: %w", c.Name, in, err)
		}
		if got, want := z[r.Index[Output]], c.field(in); got != want {
			return fmt.Errorf("zk: %s at %v: the circuit computes %d, the function's graph %d in F_p", c.Name, in, got, want)
		}
	}
	checked := 0
	args := make([]int64, len(c.Private))
	for k := range graphSamples {
		for j, p := range c.Private {
			args[j] = sample(k, j)
			inputs[p] = args[j]
		}
		want, ok := c.eval(args)
		if !ok {
			continue
		}
		z, err := c.WitnessVector(r, inputs)
		if err != nil {
			return err
		}
		if got := z[r.Index[Output]]; got != elem(want) {
			return fmt.Errorf("zk: %s on %v: the circuit computes %d, the function %d", c.Name, args, got, want)
		}
		checked++
	}
	if checked == 0 {
		return fmt.Errorf("zk: %s traps on every sample input; the circuit is unchecked", c.Name)
	}
	return nil
}
