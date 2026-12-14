package fusion

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Tensor lowering (tensor-lower, §15.7): reading one element of a matrix
// expression — `matrix_get e i j` with e a tree of matrix_add, matrix_sub,
// matrix_mul, matrix_transpose and matrix_scale — becomes a generated
// loop nest that computes that element alone in index notation: a sum or
// difference reads both operands at (i, j), a transpose swaps the
// indices, a scaling multiplies, and a product is a loop over the inner
// dimension. No intermediate matrix is materialized, so reading an element
// of a product of n×n matrices costs O(n) instead of the O(n³) of the
// product. The element arithmetic is the matrices' (modulo 2^64), and the
// shape and bounds checks of every operation run first: they all trap
// with exit code 70, so their order is immaterial, and the indices are
// pure and cannot trap, so they may be computed before them.

// tensorOps are the whole-matrix operations by builtin name.
var tensorOps = map[string]string{"matrix_add": "add", "matrix_sub": "sub", "matrix_mul": "mul", "matrix_transpose": "transpose", "matrix_scale": "scale"}

// tnode is a node of a matrix expression.
type tnode struct {
	op   string // leaf add sub mul transpose scale
	leaf int    // leaf: the parameter index
	args []*tnode
	// scale: the parameter index of the factor
	factor int
	mul    int // mul: the loop's number
}

// Lowered is one lowered element read.
type Lowered struct {
	Decl     string
	Function string
	Products int // products computed by loops
	Span     ir.Span
}

type tensorLowering struct {
	purity *purity
	out    *core.ModuleData
	lowers []Lowered
}

// LowerTensors lowers every element read of a matrix expression in the
// module's declarations.
func LowerTensors(v *domains.View) (*core.ModuleData, []Lowered, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	l := &tensorLowering{purity: newPurity(v), out: &out}
	for i := range len(v.Data.Decls) {
		d := &out.Decls[i]
		if d.Body == nil || strings.Contains(d.Name, "::") {
			continue
		}
		body, err := l.rewrite(d.Name, d.Body)
		if err != nil {
			return nil, nil, err
		}
		d.Body = body
	}
	return &out, l.lowers, nil
}

// pureIndex reports whether an index is computed without effect or trap.
func (l *tensorLowering) pureIndex(t *core.Term) bool {
	s, ok := l.purity.term(t, map[string]bool{})
	return ok && s.none()
}

func (l *tensorLowering) rewrite(decl string, t *core.Term) (*core.Term, error) {
	if t == nil || t.IsType() {
		return t, nil
	}
	if calleeName(t) == "matrix_get" && len(t.Args) == 4 && tensorOps[calleeName(t.Args[1])] != "" &&
		l.pureIndex(t.Args[2]) && l.pureIndex(t.Args[3]) {
		return l.lower(decl, t)
	}
	c := *t
	changed := false
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i, a := range t.Args {
			r, err := l.rewrite(decl, a)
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
			r, err := l.rewrite(decl, k.Body)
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

// tensorSource writes the lowered element read.
type tensorSource struct {
	params []string // parameter declarations, the leaves and factors in evaluation order
	names  []string
	args   []*core.Term
	muls   []*tnode
	name   string
}

// tree reads a matrix expression; its leaves and factors become the
// generated function's parameters in evaluation order.
func (s *tensorSource) tree(t *core.Term) *tnode {
	op := tensorOps[calleeName(t)]
	if op == "" {
		s.args = append(s.args, t)
		name := fmt.Sprintf("m%d", len(s.args))
		s.names = append(s.names, name)
		s.params = append(s.params, "("+name+" : Matrix)")
		return &tnode{op: "leaf", leaf: len(s.args) - 1}
	}
	n := &tnode{op: op}
	args := t.Args[1:]
	if op == "scale" {
		s.args = append(s.args, args[0])
		name := fmt.Sprintf("k%d", len(s.args))
		s.names = append(s.names, name)
		s.params = append(s.params, "("+name+" : Int)")
		n.factor = len(s.args) - 1
		args = args[1:]
	}
	for _, a := range args {
		n.args = append(n.args, s.tree(a))
	}
	if op == "mul" {
		s.muls = append(s.muls, n)
		n.mul = len(s.muls)
	}
	return n
}

// dims is the source of a node's rows and columns.
func (s *tensorSource) dims(n *tnode) (string, string) {
	switch n.op {
	case "leaf":
		m := s.names[n.leaf]
		return "(matrix_rows " + m + ")", "(matrix_cols " + m + ")"
	case "transpose":
		r, c := s.dims(n.args[0])
		return c, r
	case "mul":
		r, _ := s.dims(n.args[0])
		_, c := s.dims(n.args[1])
		return r, c
	}
	return s.dims(n.args[0])
}

// shapes collects the shape conditions of every operation.
func (s *tensorSource) shapes(n *tnode, out []string) []string {
	for _, a := range n.args {
		out = s.shapes(a, out)
	}
	switch n.op {
	case "add", "sub":
		r1, c1 := s.dims(n.args[0])
		r2, c2 := s.dims(n.args[1])
		out = append(out, r1+" = "+r2, c1+" = "+c2)
	case "mul":
		_, c1 := s.dims(n.args[0])
		r2, _ := s.dims(n.args[1])
		out = append(out, c1+" = "+r2)
	}
	return out
}

// elem is the source of element (i, j) of a node.
func (s *tensorSource) elem(n *tnode, i, j string) string {
	switch n.op {
	case "leaf":
		return "(matrix_get " + s.names[n.leaf] + " " + i + " " + j + ")"
	case "add":
		return "(" + s.elem(n.args[0], i, j) + " +% " + s.elem(n.args[1], i, j) + ")"
	case "sub":
		return "(" + s.elem(n.args[0], i, j) + " -% " + s.elem(n.args[1], i, j) + ")"
	case "transpose":
		return s.elem(n.args[0], j, i)
	case "scale":
		return "(" + s.names[n.factor] + " *% " + s.elem(n.args[0], i, j) + ")"
	}
	_, inner := s.dims(n.args[0])
	return fmt.Sprintf("(%s%d %s %s %s 0 %s 0)", s.name, n.mul, strings.Join(s.names, " "), i, j, inner)
}

// lower replaces one element read by a call of its generated loop nest.
func (l *tensorLowering) lower(decl string, t *core.Term) (*core.Term, error) {
	name := freshFamily(l.out, "tensorElem", "Mul1", "Mul2", "Mul3", "Mul4", "Mul5", "Mul6", "Mul7", "Mul8")
	s := &tensorSource{name: name + "Mul"}
	root := s.tree(t.Args[1])
	if len(s.muls) > 8 {
		return t, nil
	}
	rows, cols := s.dims(root)
	conds := append(s.shapes(root, nil), "0 ≤ i", "i < "+rows, "0 ≤ j", "j < "+cols)
	var b strings.Builder
	b.WriteString("module tensor::generated where\n")
	all := strings.Join(s.params, " ")
	// A failed check traps where the operation would: reading a leaf one
	// row past its last.
	fmt.Fprintf(&b, "  total fn %s %s (i : Int) (j : Int) : Int\n    = if %s then %s else matrix_get %s (matrix_rows %s) 0\n\n",
		name, all, strings.Join(conds, " ∧ "), s.elem(root, "i", "j"), s.names[0], s.names[0])
	names := []string{name}
	for _, m := range s.muls {
		loop := fmt.Sprintf("%s%d", s.name, m.mul)
		names = append(names, loop)
		fmt.Fprintf(&b, "  total fn %s %s (i : Int) (j : Int) (k : Int) (n : Int) (acc : Int) : Int\n    decreases n - k\n    = if n ≤ k then acc else %s %s i j (k + 1) n (acc +%% %s *%% %s)\n\n",
			loop, all, loop, strings.Join(s.names, " "), s.elem(m.args[0], "i", "k"), s.elem(m.args[1], "k", "j"))
	}
	gen, err := domains.Generate(b.String(), t.Span, names...)
	if err != nil {
		return nil, fmt.Errorf("fusion: %s: the lowered matrix expression: %w", decl, err)
	}
	l.out.Decls = append(l.out.Decls, gen...)
	args := make([]*core.Term, 0, len(s.args)+2)
	for _, a := range s.args {
		r, err := l.rewrite(decl, a)
		if err != nil {
			return nil, err
		}
		args = append(args, r)
	}
	args = append(args, t.Args[2], t.Args[3])
	call := domains.Call(&gen[0], t.Span, args...)
	call.Type, call.Effect = t.Type, t.Effect
	l.lowers = append(l.lowers, Lowered{Decl: decl, Function: name, Products: len(s.muls), Span: t.Span})
	return call, nil
}
