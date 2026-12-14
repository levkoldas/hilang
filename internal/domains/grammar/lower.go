package grammar

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// Source is the DFA as a HILANG module recognising the grammar's language
// ("derivative-parser-lower"): `<name>_step` is the transition function
// (−1 is the rejecting sink), `<name>_run` reads the tokens one at a time
// in a loop, and `<name>_accepts` starts it at the start state.
func (d *DFA) Source(name string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_parser where\n  @[open] import std::string\n  @[open] import std::list\n\n", name)
	fmt.Fprintf(&b, "  /// The state after reading t in state s.\n  total fn %s_step (s : Int) (t : String) : Int\n    = ", name)
	for s, next := range d.Next {
		fmt.Fprintf(&b, "if s = %d then ", s)
		toks := make([]string, 0, len(next))
		for t := range next {
			toks = append(toks, t)
		}
		slices.Sort(toks)
		for _, t := range toks {
			fmt.Fprintf(&b, "(if equals t %s then %d else ", strconv.Quote(t), next[t])
		}
		b.WriteString("(0 - 1)")
		b.WriteString(strings.Repeat(")", len(toks)))
		b.WriteString("\n      else ")
	}
	b.WriteString("(0 - 1)\n\n")
	var accepting []string
	for s, ok := range d.Accept {
		if ok {
			accepting = append(accepting, fmt.Sprintf("s = %d", s))
		}
	}
	accept := "false"
	if len(accepting) > 0 {
		accept = strings.Join(accepting, " || ")
	}
	fmt.Fprintf(&b, "  /// Whether the tokens ts lead from state s to an accepting state.\n  total fn %s_run (s : Int) (ts : List String) : Bool\n    = match ts with\n      | Nil => %s\n      | Cons t more => if s < 0 then false else %s_run (%s_step s t) more\n\n", name, accept, name, name)
	fmt.Fprintf(&b, "  /// Whether the grammar accepts ts.\n  total fn %s_accepts (ts : List String) : Bool = %s_run %d ts\n", name, name, d.Start)
	return b.String()
}

// Recognized returns the grammars the module runs the library recognizer
// on (`recognize g ts` with g a constant grammar of the module), with the
// calls.
func Recognized(v *domains.View, p Program) map[*Grammar][]typed.Call {
	byDecl := map[string]*Grammar{}
	for _, g := range p.Grammars {
		byDecl[g.Name] = g
	}
	out := map[*Grammar][]typed.Call{}
	for _, c := range typed.Calls(v, lib+"recognize") {
		args := c.Args()
		if len(args) == 2 && args[0].Kind == core.KVar {
			if g := byDecl[args[0].Name]; g != nil {
				out[g] = append(out[g], c)
			}
		}
	}
	return out
}

// CheckRecognized rejects a recognition the library cannot decide
// ("parse-total-check"): std::grammar.recognize searches right-linear
// grammars only, so a call on another grammar is rejected at the call.
func CheckRecognized(v *domains.View, p Program) (int, error) {
	n := 0
	for g, calls := range Recognized(v, p) {
		if !g.Regular() {
			return n, domains.Diagnostic(DiagCode, calls[0].Term.Span,
				"%s: recognize decides right-linear grammars only, and %s is not one", calls[0].Decl.Name, g.Name)
		}
		n += len(calls)
	}
	return n, nil
}

// Lower adds the DFA code of every recognised grammar and replaces each
// `recognize g ts` by `<g>_accepts ts` ("derivative-parser-lower"). The
// automaton is checked against the Earley parser on the grammar's
// sentences and on every sentence up to six tokens first.
func Lower(v *domains.View, p Program) (core.ModuleData, map[string]any, error) {
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	record := map[string]any{}
	accepts := map[string]*core.Decl{}
	for g := range Recognized(v, p) {
		d, err := g.Derivatives()
		if err != nil {
			return out, nil, err
		}
		for _, s := range append(append([][]string(nil), g.Samples...), sentences(g, 6)...) {
			_, err := g.Earley(s)
			if d.Matches(s) != (err == nil) {
				return out, nil, domains.Diagnostic(DiagCode, g.Span, "%s: the automaton disagrees with the grammar on %q", g.Name, strings.Join(s, " "))
			}
		}
		gen, err := splice.Elaborate(d.Source(g.Name))
		if err != nil {
			return out, nil, domains.Diagnostic(DiagCode, g.Span, "%s: %v", g.Name, err)
		}
		if _, err := splice.Add(&out, gen, g.Span); err != nil {
			return out, nil, err
		}
		accepts[g.Name] = typed.Decl(&out, g.Name+"_accepts")
		record[g.Name] = map[string]any{"states": uint64(len(d.Accept)), "function": g.Name + "_accepts"}
	}
	md, _ := typed.Rewrite(&out, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		if name != lib+"recognize" || len(args) != 2 || args[0].Kind != core.KVar || accepts[args[0].Name] == nil {
			return t
		}
		return domains.Call(accepts[args[0].Name], t.Span, args[1])
	})
	return md, record, nil
}

// sentences are the grammar's sentences up to n tokens.
func sentences(g *Grammar, n int) [][]string {
	var out [][]string
	for _, s := range Sorted(g.Strings(n)) {
		out = append(out, strings.Fields(s))
	}
	return out
}

// Sentences are the grammar's sentences up to n tokens.
func Sentences(g *Grammar, n int) [][]string { return sentences(g, n) }

// Derivation renders a tree as its leftmost derivation: the rule
// applications in preorder, each `nonterminal/alternative`.
func Derivation(t *Tree) string {
	var b strings.Builder
	var walk func(*Tree)
	walk = func(n *Tree) {
		if n.Children == nil {
			return
		}
		fmt.Fprintf(&b, "%s/%d ", n.Symbol, n.Alt)
		for _, c := range n.Children {
			walk(c)
		}
	}
	walk(t)
	return strings.TrimSpace(b.String())
}

// Replay checks a leftmost derivation against the grammar independently
// of the parser: starting from the start symbol it expands the leftmost
// nonterminal by each step's alternative (whose nonterminal must be the
// one expanded) and returns the sentence derived.
func (g *Grammar) Replay(derivation string) ([]string, error) {
	form := []string{g.Start}
	for _, step := range strings.Fields(derivation) {
		sym, alt, ok := strings.Cut(step, "/")
		k, err := strconv.Atoi(alt)
		if !ok || err != nil {
			return nil, fmt.Errorf("grammar: %s: malformed step %q", g.Name, step)
		}
		i := slices.IndexFunc(form, g.IsNonterminal)
		if i < 0 || form[i] != sym || k < 0 || k >= len(g.Rules[sym]) {
			return nil, fmt.Errorf("grammar: %s: step %s does not expand the leftmost nonterminal", g.Name, step)
		}
		form = slices.Concat(form[:i], g.Rules[sym][k], form[i+1:])
	}
	if slices.ContainsFunc(form, g.IsNonterminal) {
		return nil, fmt.Errorf("grammar: %s: the derivation leaves nonterminals", g.Name)
	}
	return form, nil
}
