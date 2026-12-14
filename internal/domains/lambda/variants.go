package lambda

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/domains/splice"
)

// commutative operators, whose operands a variant may exchange.
var commutative = map[string]bool{"+": true, "*": true, "&": true, "|": true, "^": true, "=": true, "==": true, "≠": true, "!=": true, "&&": false}

// Variants adds the variants every @[diverse(n)] function requests
// (variant-gen): n distinct functions computing the same result with the
// operands of different commutative operations exchanged, so their
// instruction sequences and register assignments differ. Each variant
// comes with a theorem `<f>_v<k>_equiv` stating it equals f, proved by
// unfolding both: the kernel re-checks the proof against the module's own
// f when it re-admits the module.
func Variants(v *domains.View) (core.ModuleData, map[string][]string, error) {
	md := *v.Data
	md.Decls = slices.Clone(v.Data.Decls)
	added := map[string][]string{}
	for _, d := range v.Attributed("diverse") {
		n, err := diverseCount(d)
		if err != nil {
			return md, nil, err
		}
		src, err := variantSource(v, d, n)
		if err != nil {
			return md, nil, err
		}
		gen, err := splice.Elaborate(src)
		if err != nil {
			return md, nil, Diagnostic(d, "%s: the variants are not admitted: %v", d.Name, err)
		}
		// The generated module restates f to prove the variants equal to
		// it; the module's own f is the one the theorems refer to.
		gen.Decls = slices.DeleteFunc(gen.Decls, func(x core.Decl) bool { return x.Name == d.Name })
		names, err := splice.Add(&md, gen, d.Span)
		if err != nil {
			return md, nil, err
		}
		added[d.Name] = names
	}
	return md, added, nil
}

func diverseCount(d *core.Decl) (int, error) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) != "diverse" {
			continue
		}
		args := domains.AttributeArgs(a)
		if len(args) != 1 {
			return 0, Diagnostic(d, "@[diverse(n)] takes the number of variants")
		}
		n, err := strconv.Atoi(args[0])
		if err != nil || n < 1 {
			return 0, Diagnostic(d, "@[diverse(%s)]: the number of variants must be a positive integer", args[0])
		}
		return n, nil
	}
	return 0, Diagnostic(d, "%s has no @[diverse(n)]", d.Name)
}

// variantSource writes f and its n variants as a HILANG module.
func variantSource(v *domains.View, d *core.Decl, n int) (string, error) {
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return "", err
	}
	if !isIntType(d.Result) {
		return "", Diagnostic(d, "%s: variants are generated for Int functions", d.Name)
	}
	var params []string
	var names []string
	for _, p := range g.Params {
		node := g.Nodes[p]
		if !isIntType(node.Type) {
			return "", Diagnostic(d, "%s: variants are generated for Int parameters, %s is not one", d.Name, node.Name)
		}
		params = append(params, fmt.Sprintf("(%s : Int)", node.Name))
		names = append(names, node.Name)
	}
	var comm []int
	for i, node := range g.Nodes {
		if node.Kind == dfg.Prim && commutative[node.Op] && len(node.Args) == 2 && node.Args[0] != node.Args[1] {
			comm = append(comm, i)
		}
	}
	if len(comm) == 0 || n > 1<<min(len(comm), 20)-1 {
		return "", Diagnostic(d, "%s has %d commutative operations: at most %d distinct variants exist", d.Name, len(comm), 1<<min(len(comm), 20)-1)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_variants where\n\n", d.Name)
	orig, err := render(g, g.Result, nil)
	if err != nil {
		return "", Diagnostic(d, "%s: %v", d.Name, err)
	}
	sig := strings.Join(params, " ")
	fmt.Fprintf(&b, "  total fn %s %s : Int = %s\n\n", d.Name, sig, orig)
	call := strings.Join(append([]string{d.Name}, names...), " ")
	for k := 1; k <= n; k++ {
		swap := map[int]bool{}
		for i, node := range comm {
			swap[node] = k&(1<<i) != 0
		}
		body, err := render(g, g.Result, swap)
		if err != nil {
			return "", Diagnostic(d, "%s: %v", d.Name, err)
		}
		vname := fmt.Sprintf("%s_v%d", d.Name, k)
		fmt.Fprintf(&b, "  total fn %s %s : Int = %s\n", vname, sig, body)
		fmt.Fprintf(&b, "  theorem %s_equiv %s : %s = %s := by { simp }\n\n", vname, sig,
			strings.Join(append([]string{vname}, names...), " "), call)
	}
	return b.String(), nil
}

func isIntType(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && t.Name == "Int"
}

// render writes node i as HILANG source, exchanging the operands of the
// nodes in swap.
func render(g *dfg.Graph, i int, swap map[int]bool) (string, error) {
	node := g.Nodes[i]
	args := make([]string, len(node.Args))
	for k, a := range node.Args {
		s, err := render(g, a, swap)
		if err != nil {
			return "", err
		}
		args[k] = s
	}
	switch node.Kind {
	case dfg.Param:
		return node.Name, nil
	case dfg.Const:
		if node.Type != nil && node.Type.Kind == core.KCon && node.Type.Name == "Bool" {
			return strconv.FormatBool(node.Value != 0), nil
		}
		if node.Value < 0 {
			return "(" + strconv.FormatInt(node.Value, 10) + ")", nil
		}
		return strconv.FormatInt(node.Value, 10), nil
	case dfg.Select:
		return fmt.Sprintf("(if %s then %s else %s)", args[0], args[1], args[2]), nil
	case dfg.Prim:
		if len(args) == 1 {
			return "(" + node.Op + args[0] + ")", nil
		}
		if swap[i] {
			args[0], args[1] = args[1], args[0]
		}
		op := node.Op
		if op == core.DivUnchecked {
			op = "/"
		} else if op == core.ModUnchecked {
			op = "%"
		}
		return "(" + args[0] + " " + op + " " + args[1] + ")", nil
	}
	return "", fmt.Errorf("%s %s has no source form in a variant", node.Kind, node.Op)
}
