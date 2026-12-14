package prov

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
)

// Source lowers the program's provenance to HILANG ("trace-provenance-
// lower"): for every derived relation R a function prov_R generic in the
// provenance semiring (an instance of std::provenance.ProvSemiring) taking
// one value per base token and returning the annotations of R's rows in
// row order, each the row's N[X] polynomial written with plus, times,
// none and single. Instantiated at the counting semiring it counts
// derivations; at any other it evaluates the same lineage.
func (g Program) Source() (string, []string, error) {
	rels, err := g.Run()
	if err != nil {
		return "", nil, err
	}
	tokens := make([]string, 0, len(g.Tokens))
	for t := range g.Tokens {
		tokens = append(tokens, t)
	}
	sort.Strings(tokens)
	var params []string
	for _, t := range tokens {
		params = append(params, fmt.Sprintf("(%s : a)", t))
	}
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_lineage where\n  @[open] import std::provenance\n  @[open] import std::list\n\n", g.Decl)
	var names []string
	for _, st := range g.Steps {
		r := rels[st.Output]
		keys := make([]string, 0, len(r.Rows))
		for k := range r.Rows {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		list := "Nil"
		for i := len(keys) - 1; i >= 0; i-- {
			list = fmt.Sprintf("(Cons (%s) %s)", expr(r.Rows[keys[i]]), list)
		}
		name := "prov_" + identifier(st.Output)
		if contains(names, name) {
			continue
		}
		names = append(names, name)
		fmt.Fprintf(&b, "  /// The provenance of %s's rows.\n  total fn %s [s : ProvSemiring a] %s : List a = %s\n\n", st.Output, name, strings.Join(params, " "), list)
	}
	return b.String(), names, nil
}

func contains(xs []string, x string) bool {
	for _, y := range xs {
		if y == x {
			return true
		}
	}
	return false
}

func identifier(s string) string {
	var b strings.Builder
	for _, r := range s {
		if r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' {
			b.WriteRune(r)
		} else {
			b.WriteRune('_')
		}
	}
	return b.String()
}

// expr writes a polynomial with the semiring operations.
func expr(p Poly) string {
	monos := make([]string, 0, len(p))
	for m := range p {
		monos = append(monos, m)
	}
	sort.Strings(monos)
	sum := "none"
	for _, m := range monos {
		prod := "single"
		if m != "" {
			fs := strings.Split(m, "·")
			prod = fs[0]
			for _, f := range fs[1:] {
				prod = fmt.Sprintf("times %s %s", wrap(prod), f)
			}
		}
		for range p[m] {
			if sum == "none" {
				sum = prod
			} else {
				sum = fmt.Sprintf("plus %s %s", wrap(sum), wrap(prod))
			}
		}
	}
	return sum
}

func wrap(e string) string {
	if strings.Contains(e, " ") {
		return "(" + e + ")"
	}
	return e
}

// Lower adds every program's lineage functions to the module.
func Lower(v *domains.View, gs []Program) (core.ModuleData, map[string]any, error) {
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	record := map[string]any{}
	for _, g := range gs {
		if err := g.CheckForgery(); err != nil {
			return out, nil, err
		}
		src, names, err := g.Source()
		if err != nil {
			return out, nil, err
		}
		gen, err := splice.Elaborate(src)
		if err != nil {
			return out, nil, domains.Diagnostic(DiagCode, g.Span, "%s: %v", g.Decl, err)
		}
		if _, err := splice.Add(&out, gen, g.Span); err != nil {
			return out, nil, err
		}
		record[g.Decl] = names
	}
	return out, record, nil
}
