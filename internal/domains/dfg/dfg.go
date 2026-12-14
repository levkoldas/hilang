// Package dfg is the code view of the domain passes: the typed data-flow
// graph of a total, effect-free HILANG function. Parameters, literals,
// primitive operators, conditionals, array and matrix builtins and calls
// become nodes; let bindings become edges. Identical pure nodes are shared,
// so the graph is the function's arithmetic with common subexpressions
// merged. The arithmetic domains (polyhedral, CGRA, HLS, zero-knowledge,
// homomorphic and multi-party circuits, neuromorphic and analog targets)
// lower from it instead of from a description written in strings.
package dfg

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Kind classifies a node.
type Kind uint8

const (
	Param   Kind = iota // a parameter of the function
	Const               // an Int, Nat or Bool literal
	Prim                // a primitive operator: + - * / % comparisons, Boolean and bitwise operators
	Select              // if Args[0] then Args[1] else Args[2]
	Builtin             // an array, matrix or bit builtin (array_get, matrix_mul, popcount, …)
	Call                // a call of another total effect-free function
)

func (k Kind) String() string {
	return [...]string{"param", "const", "prim", "select", "builtin", "call"}[k]
}

// Node is one value of the graph.
type Node struct {
	Kind  Kind
	Op    string // Prim: the operator; Builtin and Call: the callee
	Args  []int  // operand nodes, in order
	Value int64  // Const: the value (Bool: 0 or 1)
	Name  string // Param: the parameter's name
	Type  *core.Term
	Span  ir.Span
}

// Graph is the data-flow graph of one function. Nodes are in topological
// order: every operand precedes its user.
type Graph struct {
	Decl   string
	Params []int // the Param node of each runtime parameter, in order
	Nodes  []Node
	Result int
	Span   ir.Span
}

// Code is the diagnostic code of a function the graph cannot represent.
const Code = "domain-dfg"

// Build returns the data-flow graph of function d of module md. d must be
// total and effect-free; a construct that is not an arithmetic, array or
// call node is reported as a core.Diagnostic at its span.
func Build(md *core.ModuleData, d *core.Decl) (*Graph, error) {
	if d == nil || d.Body == nil || d.Kind != "fn" {
		return nil, errors.New("dfg: not a function with a body")
	}
	if !slices.Contains(d.Modifiers, "total") {
		return nil, diag(d.Span, "%s is not total: only total functions have a data-flow graph", d.Name)
	}
	if !pure(d.Effect) {
		return nil, diag(d.Span, "%s performs %s: only effect-free functions have a data-flow graph", d.Name, d.Effect)
	}
	b := &builder{md: md, g: &Graph{Decl: d.Name, Span: d.Span}, shared: map[string]int{}}
	env := map[string]int{}
	for _, p := range d.Params {
		if p == nil || p.Mult == ir.Erased {
			continue
		}
		id := b.add(Node{Kind: Param, Name: p.Name, Type: p.Type, Span: p.Span}, false)
		env[p.Name] = id
		b.g.Params = append(b.g.Params, id)
	}
	r, err := b.node(d.Body, env)
	if err != nil {
		return nil, err
	}
	b.g.Result = r
	return b.g, nil
}

func pure(r core.Row) bool { return len(r.Labels) == 0 && r.Tail == "" }

func diag(span ir.Span, format string, args ...any) core.Diagnostic {
	return core.Diagnostic{Code: Code, Span: span, Message: fmt.Sprintf(format, args...)}
}

type builder struct {
	md     *core.ModuleData
	g      *Graph
	shared map[string]int // structural key → node, for pure nodes
}

// add appends n, or returns the identical node already in the graph.
func (b *builder) add(n Node, share bool) int {
	var key string
	if share {
		var k strings.Builder
		k.WriteString(n.Kind.String())
		k.WriteByte(' ')
		k.WriteString(n.Op)
		k.WriteByte(' ')
		k.WriteString(strconv.FormatInt(n.Value, 10))
		k.WriteByte(' ')
		k.WriteString(typeKey(n.Type))
		for _, a := range n.Args {
			k.WriteByte(',')
			k.WriteString(strconv.Itoa(a))
		}
		key = k.String()
		if id, ok := b.shared[key]; ok {
			return id
		}
	}
	b.g.Nodes = append(b.g.Nodes, n)
	id := len(b.g.Nodes) - 1
	if share {
		b.shared[key] = id
	}
	return id
}

func typeKey(t *core.Term) string {
	if t == nil {
		return ""
	}
	return t.String()
}

func (b *builder) node(t *core.Term, env map[string]int) (int, error) {
	switch t.Kind {
	case core.KLit:
		var v int64
		switch t.Name {
		case "int", "nat":
			n, err := strconv.ParseInt(t.Text, 0, 64)
			if err != nil {
				if t.Value > math.MaxInt64 {
					return 0, diag(t.Span, "literal %s is out of range", t.Text)
				}
				n = int64(t.Value)
			}
			v = n
		case "bool":
			if t.Text == "true" {
				v = 1
			}
		default:
			return 0, diag(t.Span, "a %s literal is not a data-flow value", t.Name)
		}
		return b.add(Node{Kind: Const, Value: v, Type: t.Type, Span: t.Span}, true), nil
	case core.KVar:
		if id, ok := env[t.Name]; ok {
			return id, nil
		}
		if d := b.decl(t.Name); d != nil && d.Kind == "fn" && len(d.Params) == 0 {
			if err := b.callable(d, t.Span); err != nil {
				return 0, err
			}
			return b.add(Node{Kind: Call, Op: d.Name, Type: t.Type, Span: t.Span}, true), nil
		}
		return 0, diag(t.Span, "%s is not a parameter, a let binding or a constant", t.Name)
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			break
		}
		v, err := b.node(t.Args[0], env)
		if err != nil {
			return 0, err
		}
		inner := make(map[string]int, len(env)+1)
		for k, x := range env {
			inner[k] = x
		}
		inner[t.Binds[0].Name] = v
		return b.node(t.Args[1], inner)
	case core.KPrim:
		args, err := b.operands(t.Args, env)
		if err != nil {
			return 0, err
		}
		return b.add(Node{Kind: Prim, Op: t.Name, Args: args, Type: t.Type, Span: t.Span}, true), nil
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		args, err := b.operands(t.Args, env)
		if err != nil {
			return 0, err
		}
		return b.add(Node{Kind: Select, Args: args, Type: t.Type, Span: t.Span}, true), nil
	case core.KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != core.KVar {
			break
		}
		head := t.Args[0].Name
		if _, local := env[head]; local {
			return 0, diag(t.Span, "%s is a local function: higher-order code has no data-flow graph", head)
		}
		var runtime []*core.Term
		for _, a := range t.Args[1:] {
			if !a.IsType() {
				runtime = append(runtime, a)
			}
		}
		args, err := b.operands(runtime, env)
		if err != nil {
			return 0, err
		}
		if isBuiltin(head) && b.decl(head) == nil {
			return b.add(Node{Kind: Builtin, Op: head, Args: args, Type: t.Type, Span: t.Span}, true), nil
		}
		d := b.decl(head)
		if d == nil || d.Kind != "fn" {
			return 0, diag(t.Span, "%s is not a function: constructors and data have no data-flow graph", head)
		}
		if err := b.callable(d, t.Span); err != nil {
			return 0, err
		}
		return b.add(Node{Kind: Call, Op: head, Args: args, Type: t.Type, Span: t.Span}, true), nil
	}
	return 0, diag(t.Span, "%s is not an arithmetic, array or call node", t.Kind)
}

func (b *builder) operands(ts []*core.Term, env map[string]int) ([]int, error) {
	out := make([]int, len(ts))
	for i, a := range ts {
		id, err := b.node(a, env)
		if err != nil {
			return nil, err
		}
		out[i] = id
	}
	return out, nil
}

// callable requires a callee to be total and effect-free, so the call is a
// pure node.
func (b *builder) callable(d *core.Decl, span ir.Span) error {
	if !slices.Contains(d.Modifiers, "total") || !pure(d.Effect) {
		return diag(span, "%s is not a total effect-free function", d.Name)
	}
	return nil
}

func (b *builder) decl(name string) *core.Decl {
	for i := range b.md.Decls {
		if b.md.Decls[i].Name == name {
			return &b.md.Decls[i]
		}
	}
	return nil
}

// isBuiltin reports the array, matrix and bit builtins (core/builtins.go).
func isBuiltin(name string) bool {
	switch name {
	case "popcount", "clz", "ctz":
		return true
	}
	return strings.HasPrefix(name, "array_") || strings.HasPrefix(name, "matrix_")
}

// Uses returns, per node, the nodes that use it.
func (g *Graph) Uses() [][]int {
	out := make([][]int, len(g.Nodes))
	for i, n := range g.Nodes {
		for _, a := range n.Args {
			if !slices.Contains(out[a], i) {
				out[a] = append(out[a], i)
			}
		}
	}
	return out
}

// Eval runs the graph on integer arguments with HILANG's checked semantics
// (choices.md C1): an operation that would trap is an error naming the
// trap. Only the selected arm of a conditional is evaluated. Graphs with
// builtins or calls are not evaluated.
func (g *Graph) Eval(args []int64) (int64, error) {
	if len(args) != len(g.Params) {
		return 0, fmt.Errorf("dfg: %s takes %d arguments, got %d", g.Decl, len(g.Params), len(args))
	}
	vals := make([]int64, len(g.Nodes))
	done := make([]bool, len(g.Nodes))
	for i, p := range g.Params {
		vals[p], done[p] = args[i], true
	}
	var eval func(int) (int64, error)
	eval = func(id int) (int64, error) {
		if done[id] {
			return vals[id], nil
		}
		n := &g.Nodes[id]
		var r int64
		switch n.Kind {
		case Const:
			r = n.Value
		case Select:
			c, err := eval(n.Args[0])
			if err != nil {
				return 0, err
			}
			arm := n.Args[2]
			if c != 0 {
				arm = n.Args[1]
			}
			if r, err = eval(arm); err != nil {
				return 0, err
			}
		case Prim:
			if len(n.Args) != 2 {
				return 0, fmt.Errorf("dfg: %s: %s takes two operands", g.Decl, n.Op)
			}
			a, err := eval(n.Args[0])
			if err != nil {
				return 0, err
			}
			b, err := eval(n.Args[1])
			if err != nil {
				return 0, err
			}
			if r, err = prim(n.Op, a, b); err != nil {
				return 0, fmt.Errorf("dfg: %s: %w", g.Decl, err)
			}
		default:
			return 0, fmt.Errorf("dfg: %s: a %s node (%s) is not evaluated", g.Decl, n.Kind, n.Op)
		}
		vals[id], done[id] = r, true
		return r, nil
	}
	return eval(g.Result)
}

// Trap errors of Eval (choices.md C2).
var (
	ErrOverflow = errors.New("integer overflow (trap 74)")
	ErrDivZero  = errors.New("division by zero (trap 76)")
)

func prim(op string, a, b int64) (int64, error) {
	bool64 := func(c bool) int64 {
		if c {
			return 1
		}
		return 0
	}
	switch op {
	case "+":
		r := a + b
		if (r > a) != (b > 0) {
			return 0, ErrOverflow
		}
		return r, nil
	case "-":
		r := a - b
		if (r < a) != (b > 0) {
			return 0, ErrOverflow
		}
		return r, nil
	case "*":
		if a == 0 || b == 0 {
			return 0, nil
		}
		r := a * b
		if r/b != a || a == math.MinInt64 && b == -1 || b == math.MinInt64 && a == -1 {
			return 0, ErrOverflow
		}
		return r, nil
	case "/", "%", core.DivUnchecked, core.ModUnchecked:
		if b == 0 {
			return 0, ErrDivZero
		}
		if b == -1 && a == math.MinInt64 {
			return 0, ErrOverflow
		}
		if op == "/" || op == core.DivUnchecked {
			return a / b, nil
		}
		return a % b, nil
	case core.PrimAddWrap:
		return a + b, nil
	case core.PrimSubWrap:
		return a - b, nil
	case core.PrimMulWrap:
		return a * b, nil
	case "&":
		return a & b, nil
	case "|":
		return a | b, nil
	case "^":
		return a ^ b, nil
	case "=", "==", "≡":
		return bool64(a == b), nil
	case "≠", "!=":
		return bool64(a != b), nil
	case "<":
		return bool64(a < b), nil
	case "≤", "<=":
		return bool64(a <= b), nil
	case ">":
		return bool64(a > b), nil
	case "≥", ">=":
		return bool64(a >= b), nil
	case "&&", "∧":
		return bool64(a != 0 && b != 0), nil
	case "||", "∨":
		return bool64(a != 0 || b != 0), nil
	}
	return 0, fmt.Errorf("operator %s is not evaluated", op)
}
