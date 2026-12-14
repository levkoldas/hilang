package proof

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"hilang/internal/core"
	"hilang/internal/domains/dfg"
)

// Isabelle renders the module's local theorems as an Isabelle/HOL theory
// (isabelle-export): every function a statement mentions becomes a
// definition over int when its body is non-recursive arithmetic (its data-
// flow graph), the statement a lemma over int variables with its
// hypotheses as assumptions, and the kernel's proof the matching proof
// method: unfoldings become `simp add: f_def`, an induction `induct`, a
// certificate `arith`. A theorem whose functions do not translate (a
// recursive or non-arithmetic definition) is listed as not exported, so
// the theory never contains a lemma it cannot state faithfully. Every
// exported lemma's proof is replayed in the kernel before the theory is
// returned.
func (l *Library) Isabelle(theory string) (string, map[string]string, error) {
	defs := map[string]string{}
	skipped := map[string]string{}
	var lemmas []string
	var order []string
	for _, t := range l.Theorems {
		if !t.Local || t.Statement == "" {
			continue
		}
		fns := slices.Clone(t.TypeDeps)
		fns = append(fns, t.ProofDeps...)
		ok := true
		for _, f := range fns {
			d := l.decl(f)
			if d == nil || d.Kind != "fn" {
				continue
			}
			if _, done := defs[f]; done {
				continue
			}
			def, err := l.isaDefinition(d)
			if err != nil {
				skipped[t.Decl.Name] = err.Error()
				ok = false
				break
			}
			defs[f] = def
			order = append(order, f)
		}
		if !ok {
			continue
		}
		stmt, err := isaFormula(t.Statement)
		if err != nil {
			skipped[t.Decl.Name] = err.Error()
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "lemma %s:\n", isaName(t.Decl.Name))
		var vars []string
		for _, p := range t.Decl.Params {
			if p != nil && p.Type != nil && p.Type.Kind == core.KCon && (p.Type.Name == "Int" || p.Type.Name == "Nat") {
				vars = append(vars, isaName(p.Name))
			}
		}
		if len(vars) > 0 {
			fmt.Fprintf(&b, "  fixes %s :: int\n", strings.Join(vars, " "))
		}
		for _, h := range t.Hyps {
			hf, err := isaFormula(h)
			if err != nil {
				return "", nil, err
			}
			fmt.Fprintf(&b, "  assumes \"%s\"\n", hf)
		}
		fmt.Fprintf(&b, "  shows \"%s\"\n  %s\n", stmt, isaMethod(t.Decl.Proof, t.ProofDeps))
		if err := l.prover.Check(t.Decl.Name); err != nil {
			return "", nil, fmt.Errorf("proof: %s does not replay before export: %w", t.Decl.Name, err)
		}
		lemmas = append(lemmas, b.String())
	}
	var out strings.Builder
	fmt.Fprintf(&out, "theory %s\n  imports Main\nbegin\n\n", theory)
	for _, f := range order {
		out.WriteString(defs[f])
		out.WriteString("\n")
	}
	for _, lm := range lemmas {
		out.WriteString(lm)
		out.WriteString("\n")
	}
	out.WriteString("end\n")
	return out.String(), skipped, nil
}

// isaDefinition renders a non-recursive arithmetic function over int.
func (l *Library) isaDefinition(d *core.Decl) (string, error) {
	g, err := dfg.Build(l.Data, d)
	if err != nil {
		return "", fmt.Errorf("%s has no arithmetic definition to export: %v", d.Name, err)
	}
	var params []string
	for _, p := range g.Params {
		params = append(params, isaName(g.Nodes[p].Name))
	}
	var expr func(i int) (string, error)
	expr = func(i int) (string, error) {
		n := g.Nodes[i]
		args := make([]string, len(n.Args))
		for k, a := range n.Args {
			s, err := expr(a)
			if err != nil {
				return "", err
			}
			args[k] = s
		}
		switch n.Kind {
		case dfg.Param:
			return isaName(n.Name), nil
		case dfg.Const:
			if n.Value < 0 {
				return "(" + strconv.FormatInt(n.Value, 10) + ")", nil
			}
			return strconv.FormatInt(n.Value, 10), nil
		case dfg.Select:
			return fmt.Sprintf("(if %s then %s else %s)", args[0], args[1], args[2]), nil
		case dfg.Prim:
			op, ok := isaOps[n.Op]
			if !ok || len(args) != 2 {
				if n.Op == "neg" && len(args) == 1 {
					return "(- " + args[0] + ")", nil
				}
				return "", fmt.Errorf("%s uses %s, which the export does not translate", d.Name, n.Op)
			}
			return "(" + args[0] + " " + op + " " + args[1] + ")", nil
		}
		return "", fmt.Errorf("%s calls %s, which the export does not translate", d.Name, n.Op)
	}
	body, err := expr(g.Result)
	if err != nil {
		return "", err
	}
	sig := strings.Repeat("int ⇒ ", len(params)) + "int"
	lhs := strings.Join(append([]string{isaName(d.Name)}, params...), " ")
	return fmt.Sprintf("definition %s :: \"%s\" where\n  \"%s = %s\"\n", isaName(d.Name), sig, lhs, body), nil
}

var isaOps = map[string]string{
	"+": "+", "-": "-", "*": "*", "/": "div", "%": "mod", core.DivUnchecked: "div", core.ModUnchecked: "mod",
	"=": "=", "==": "=", "≠": "≠", "!=": "≠", "<": "<", "≤": "≤", "<=": "≤", ">": ">", "≥": "≥", ">=": "≥",
	"&&": "∧", "∧": "∧", "||": "∨", "∨": "∨",
}

// isaMethod maps the kernel's proof to an Isabelle proof method.
func isaMethod(p *core.Proof, deps []string) string {
	var simps []string
	for _, d := range deps {
		simps = append(simps, isaName(d)+"_def")
	}
	add := ""
	if len(simps) > 0 {
		add = " add: " + strings.Join(simps, " ")
	}
	switch p.Kind {
	case core.PInduction:
		return fmt.Sprintf("by (induct %s) (simp_all%s)", isaName(p.Tactic), add)
	case core.PSimp, core.PRewrite:
		return "by (simp" + add + ")"
	case core.PRefl:
		return "by simp"
	}
	if add != "" {
		return "by (simp" + add + ")"
	}
	return "by arith"
}

// isaFormula translates a kernel formula's text: applications f(a, b)
// become (f a b), the connectives and comparisons Isabelle's.
func isaFormula(s string) (string, error) {
	rs := []rune(s)
	var b strings.Builder
	depth := []bool{} // per open parenthesis: an application's argument list
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		switch {
		case r == '(':
			depth = append(depth, false)
			b.WriteRune('(')
		case r == ')':
			if len(depth) == 0 {
				return "", fmt.Errorf("unbalanced formula %s", s)
			}
			depth = depth[:len(depth)-1]
			b.WriteRune(')')
		case r == ',' && len(depth) > 0 && depth[len(depth)-1]:
			b.WriteRune(' ')
		case isIdent(r) && !unicode.IsDigit(r):
			j := i
			for j < len(rs) && (isIdent(rs[j]) || rs[j] == ':') {
				j++
			}
			name := string(rs[i:j])
			switch name {
			case "true":
				name = "True"
			case "false":
				name = "False"
			default:
				name = isaName(name)
			}
			if j < len(rs) && rs[j] == '(' {
				b.WriteString("(" + name + " ")
				depth = append(depth, true)
				j++
			} else {
				b.WriteString(name)
			}
			i = j - 1
		case r == '¬':
			b.WriteString("¬ ")
		default:
			b.WriteRune(r)
		}
	}
	if len(depth) != 0 {
		return "", fmt.Errorf("unbalanced formula %s", s)
	}
	return b.String(), nil
}

// isaName is an Isabelle identifier for a HILANG name.
func isaName(n string) string {
	n = strings.ReplaceAll(n, "::", "_")
	n = strings.ReplaceAll(n, "'", "_")
	return "hi_" + n
}
