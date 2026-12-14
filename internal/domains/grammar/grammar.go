// Package grammar implements the parsing passes of §51.2 over the
// program's std::grammar grammars: constant `Grammar` values (tokens and
// nonterminals are distinct constructors), the `Sentence`s each must
// accept and the `Equivalence`s claimed between them.
package grammar

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected grammar.
const DiagCode = "domain-grammar"

const lib = "std::grammar::"

// Grammar is a context-free grammar.
type Grammar struct {
	Name    string // its declaration
	Span    ir.Span
	Start   string
	Rules   map[string][][]string
	Order   []string
	Tokens  map[string]bool
	Samples [][]string
	Spans   []ir.Span // of the samples
}

func (g *Grammar) IsNonterminal(s string) bool { _, ok := g.Rules[s]; return ok }

// Program holds the grammars of a module and the equivalences claimed
// between them.
type Program struct {
	Grammars []*Grammar
	Equivs   []Equivalence
}

// Equivalence is a claim that two grammars define one language.
type Equivalence struct {
	Decl        string
	Span        ir.Span
	Left, Right *Grammar
}

// Extract reads the module's grammars, sentences and equivalences.
func Extract(v *domains.View) (Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var p Program
	byDecl := map[string]*Grammar{}
	for _, g := range typed.Globals(v, lib+"Grammar") {
		if !g.Constant {
			continue
		}
		gr, err := read(r, g.Value, g.Decl.Name, g.Decl.Span)
		if err != nil {
			return p, err
		}
		p.Grammars = append(p.Grammars, gr)
		byDecl[gr.Name] = gr
	}
	of := func(val domains.Value, decl string, span ir.Span) (*Grammar, error) {
		if g := byDecl[val.Via]; g != nil {
			return g, nil
		}
		return nil, domains.Diagnostic(DiagCode, span, "%s: the grammar must be a constant grammar of the module, by name", decl)
	}
	for _, s := range typed.Globals(v, lib+"Sentence") {
		if !s.Constant {
			continue
		}
		lang, err := r.Field(s.Value, "language", s.Decl.Span)
		if err != nil {
			return p, err
		}
		g, err := of(lang, s.Decl.Name, s.Decl.Span)
		if err != nil {
			return p, err
		}
		toks, err := r.Field(s.Value, "tokens", s.Decl.Span)
		if err != nil {
			return p, err
		}
		ts, err := r.Strs(toks, s.Decl.Span, "a sentence's tokens")
		if err != nil {
			return p, err
		}
		g.Samples = append(g.Samples, ts)
		g.Spans = append(g.Spans, s.Decl.Span)
	}
	for _, e := range typed.Globals(v, lib+"Equivalence") {
		if !e.Constant {
			continue
		}
		var sides [2]*Grammar
		for i, f := range []string{"left", "right"} {
			val, err := r.Field(e.Value, f, e.Decl.Span)
			if err != nil {
				return p, err
			}
			if sides[i], err = of(val, e.Decl.Name, e.Decl.Span); err != nil {
				return p, err
			}
		}
		p.Equivs = append(p.Equivs, Equivalence{Decl: e.Decl.Name, Span: e.Decl.Span, Left: sides[0], Right: sides[1]})
	}
	return p, nil
}

func read(r typed.Reader, v domains.Value, decl string, span ir.Span) (*Grammar, error) {
	g := &Grammar{Name: decl, Span: span, Rules: map[string][][]string{}, Tokens: map[string]bool{}}
	var err error
	if g.Start, err = r.StrField(v, "start", span); err != nil {
		return nil, err
	}
	rv, err := r.Field(v, "rules", span)
	if err != nil {
		return nil, err
	}
	rules, err := r.List(rv, span, "a grammar's rules")
	if err != nil {
		return nil, err
	}
	var used []string
	for _, rule := range rules {
		lhs, err := r.StrField(rule, "lhs", span)
		if err != nil {
			return nil, err
		}
		rhs, err := r.Field(rule, "rhs", span)
		if err != nil {
			return nil, err
		}
		syms, err := r.List(rhs, span, "an alternative")
		if err != nil {
			return nil, err
		}
		var alt []string
		for _, s := range syms {
			if len(s.Fields) != 1 {
				return nil, domains.Diagnostic(DiagCode, span, "%s: %s is not a symbol", decl, s)
			}
			name, err := r.Str(s.Fields[0], span, "a symbol name")
			if err != nil {
				return nil, err
			}
			switch typed.Ctor(s) {
			case "Tok":
				g.Tokens[name] = true
			case "NonTerm":
				used = append(used, name)
			default:
				return nil, domains.Diagnostic(DiagCode, span, "%s: %s is not a symbol", decl, s)
			}
			alt = append(alt, name)
		}
		if _, ok := g.Rules[lhs]; !ok {
			g.Order = append(g.Order, lhs)
		}
		g.Rules[lhs] = append(g.Rules[lhs], alt)
	}
	for _, n := range used {
		if _, ok := g.Rules[n]; !ok {
			return nil, domains.Diagnostic(DiagCode, span, "%s: the nonterminal %s has no rule", decl, n)
		}
	}
	for t := range g.Tokens {
		if _, ok := g.Rules[t]; ok {
			return nil, domains.Diagnostic(DiagCode, span, "%s: %s is both a token and a nonterminal", decl, t)
		}
	}
	return g, nil
}

// Typecheck checks well-formedness ("grammar-typecheck"): the start symbol
// is defined, every nonterminal is productive (derives some terminal
// string) and reachable from the start symbol. Both are least fixpoints.
func (g *Grammar) Typecheck() error {
	if !g.IsNonterminal(g.Start) {
		return domains.Diagnostic(DiagCode, g.Span, "%s: start symbol %s has no rule", g.Name, g.Start)
	}
	productive := map[string]bool{}
	for changed := true; changed; {
		changed = false
		for lhs, alts := range g.Rules {
			if productive[lhs] {
				continue
			}
			for _, alt := range alts {
				ok := true
				for _, s := range alt {
					if g.IsNonterminal(s) && !productive[s] {
						ok = false
						break
					}
				}
				if ok {
					productive[lhs], changed = true, true
					break
				}
			}
		}
	}
	reachable := map[string]bool{g.Start: true}
	work := []string{g.Start}
	for len(work) > 0 {
		n := work[len(work)-1]
		work = work[:len(work)-1]
		for _, alt := range g.Rules[n] {
			for _, s := range alt {
				if g.IsNonterminal(s) && !reachable[s] {
					reachable[s] = true
					work = append(work, s)
				}
			}
		}
	}
	for _, n := range g.Order {
		if !productive[n] {
			return domains.Diagnostic(DiagCode, g.Span, "%s: nonterminal %s derives no string", g.Name, n)
		}
		if !reachable[n] {
			return domains.Diagnostic(DiagCode, g.Span, "%s: nonterminal %s is unreachable", g.Name, n)
		}
	}
	return nil
}

// Nullable computes the nullable nonterminals (least fixpoint).
func (g *Grammar) Nullable() map[string]bool {
	null := map[string]bool{}
	for changed := true; changed; {
		changed = false
		for lhs, alts := range g.Rules {
			if null[lhs] {
				continue
			}
			for _, alt := range alts {
				all := true
				for _, s := range alt {
					if !null[s] {
						all = false
						break
					}
				}
				if all {
					null[lhs], changed = true, true
					break
				}
			}
		}
	}
	return null
}

// LeftRecursive reports the nonterminals that can derive a sentential form
// starting with themselves (A ⇒⁺ A α), via the "left corner" graph with
// nullable prefixes taken into account.
func (g *Grammar) LeftRecursive() []string {
	null := g.Nullable()
	edges := map[string]map[string]bool{}
	for lhs, alts := range g.Rules {
		edges[lhs] = map[string]bool{}
		for _, alt := range alts {
			for _, s := range alt {
				if g.IsNonterminal(s) {
					edges[lhs][s] = true
				}
				if !null[s] {
					break
				}
			}
		}
	}
	var out []string
	for _, a := range g.Order {
		seen := map[string]bool{}
		work := []string{}
		for b := range edges[a] {
			work = append(work, b)
		}
		for len(work) > 0 {
			b := work[len(work)-1]
			work = work[:len(work)-1]
			if b == a {
				out = append(out, a)
				break
			}
			if seen[b] {
				continue
			}
			seen[b] = true
			for c := range edges[b] {
				work = append(work, c)
			}
		}
	}
	return out
}

// Earley recognizes and parses tokens (Earley, CACM 1970) with the
// Aycock–Horspool nullable fix; it terminates on every grammar, including
// left-recursive ones ("parse-total-check"), in O(n³). It returns a parse
// tree for the start symbol or an error.
func (g *Grammar) Earley(tokens []string) (*Tree, error) {
	type item struct {
		lhs   string
		alt   int
		dot   int
		start int
	}
	null := g.Nullable()
	sets := make([][]item, len(tokens)+1)
	seen := make([]map[item]bool, len(tokens)+1)
	for i := range seen {
		seen[i] = map[item]bool{}
	}
	add := func(i int, it item) {
		if !seen[i][it] {
			seen[i][it] = true
			sets[i] = append(sets[i], it)
		}
	}
	for a := range g.Rules[g.Start] {
		add(0, item{g.Start, a, 0, 0})
	}
	for i := 0; i <= len(tokens); i++ {
		for k := 0; k < len(sets[i]); k++ {
			it := sets[i][k]
			alt := g.Rules[it.lhs][it.alt]
			if it.dot == len(alt) {
				for _, p := range sets[it.start] {
					palt := g.Rules[p.lhs][p.alt]
					if p.dot < len(palt) && palt[p.dot] == it.lhs {
						add(i, item{p.lhs, p.alt, p.dot + 1, p.start})
					}
				}
				continue
			}
			sym := alt[it.dot]
			if g.IsNonterminal(sym) {
				for a := range g.Rules[sym] {
					add(i, item{sym, a, 0, i})
				}
				if null[sym] {
					add(i, item{it.lhs, it.alt, it.dot + 1, it.start})
				}
			} else if i < len(tokens) && tokens[i] == sym {
				add(i+1, item{it.lhs, it.alt, it.dot + 1, it.start})
			}
		}
	}
	accepted := false
	for _, it := range sets[len(tokens)] {
		if it.lhs == g.Start && it.start == 0 && it.dot == len(g.Rules[it.lhs][it.alt]) {
			accepted = true
		}
	}
	if !accepted {
		return nil, domains.Diagnostic(DiagCode, g.Span, "%s rejects %q", g.Name, strings.Join(tokens, " "))
	}
	// Recover a tree by memoized top-down search over completed spans.
	done := map[[2]int]map[string][]int{}
	for i, set := range sets {
		for _, it := range set {
			if it.dot == len(g.Rules[it.lhs][it.alt]) {
				key := [2]int{it.start, i}
				if done[key] == nil {
					done[key] = map[string][]int{}
				}
				done[key][it.lhs] = append(done[key][it.lhs], it.alt)
			}
		}
	}
	b := &builder{g: g, tokens: tokens, done: done, active: map[activeKey]bool{}}
	t := b.build(g.Start, 0, len(tokens))
	if t == nil {
		return nil, domains.Diagnostic(DiagCode, g.Span, "%s: no derivation tree for %q", g.Name, strings.Join(tokens, " "))
	}
	return t, nil
}

// Tree is a parse tree; leaves carry terminals.
type Tree struct {
	Symbol   string
	Alt      int
	Children []*Tree
}

type builder struct {
	g      *Grammar
	tokens []string
	done   map[[2]int]map[string][]int
	active map[activeKey]bool
}

type activeKey struct {
	sym           string
	from, to, alt int
}

func (b *builder) build(sym string, from, to int) *Tree {
	for _, alt := range b.done[[2]int{from, to}][sym] {
		key := activeKey{sym, from, to, alt}
		if b.active[key] {
			continue // cyclic ε-derivation
		}
		b.active[key] = true
		kids := b.split(b.g.Rules[sym][alt], from, to)
		b.active[key] = false
		if kids != nil {
			return &Tree{Symbol: sym, Alt: alt, Children: kids}
		}
	}
	return nil
}

func (b *builder) split(syms []string, from, to int) []*Tree {
	if len(syms) == 0 {
		if from == to {
			return []*Tree{}
		}
		return nil
	}
	s := syms[0]
	if !b.g.IsNonterminal(s) {
		if from < to && b.tokens[from] == s {
			if rest := b.split(syms[1:], from+1, to); rest != nil {
				return append([]*Tree{{Symbol: s}}, rest...)
			}
		}
		return nil
	}
	for mid := from; mid <= to; mid++ {
		if _, ok := b.done[[2]int{from, mid}][s]; !ok {
			continue
		}
		head := b.build(s, from, mid)
		if head == nil {
			continue
		}
		if rest := b.split(syms[1:], mid, to); rest != nil {
			return append([]*Tree{head}, rest...)
		}
	}
	return nil
}

// Yield is the terminal string of a tree (the pretty-printer).
func (t *Tree) Yield() []string {
	// Terminal leaves have nil children; ε-expansions have an empty list.
	var out []string
	var walk func(*Tree, bool)
	walk = func(n *Tree, root bool) {
		if n.Children == nil && !root {
			out = append(out, n.Symbol)
			return
		}
		for _, c := range n.Children {
			walk(c, false)
		}
	}
	walk(t, true)
	return out
}

// Check validates a tree against the grammar ("parser-sound-complete"
// evidence): every node expands by one of its rules and the yield is the
// input.
func (g *Grammar) Check(t *Tree, tokens []string) error {
	var check func(n *Tree) error
	check = func(n *Tree) error {
		if !g.IsNonterminal(n.Symbol) {
			return nil
		}
		if n.Alt >= len(g.Rules[n.Symbol]) {
			return fmt.Errorf("grammar: %s has no alternative %d", n.Symbol, n.Alt)
		}
		alt := g.Rules[n.Symbol][n.Alt]
		if len(alt) != len(n.Children) {
			return fmt.Errorf("grammar: node %s has %d children, rule has %d symbols", n.Symbol, len(n.Children), len(alt))
		}
		for i, c := range n.Children {
			if c.Symbol != alt[i] {
				return fmt.Errorf("grammar: node %s child %d is %s, rule says %s", n.Symbol, i, c.Symbol, alt[i])
			}
			if err := check(c); err != nil {
				return err
			}
		}
		return nil
	}
	if err := check(t); err != nil {
		return err
	}
	if strings.Join(t.Yield(), " ") != strings.Join(tokens, " ") {
		return fmt.Errorf("grammar: tree yield differs from the input")
	}
	return nil
}

// Strings enumerates the language up to length n (for bounded
// equivalence), breadth-first over leftmost derivations with pruning on
// the terminal prefix length.
func (g *Grammar) Strings(n int) map[string]bool {
	out := map[string]bool{}
	type form []string
	queue := []form{{g.Start}}
	seen := map[string]bool{g.Start: true}
	for len(queue) > 0 && len(seen) < 200000 {
		f := queue[0]
		queue = queue[1:]
		idx := -1
		terms := 0
		for i, s := range f {
			if g.IsNonterminal(s) {
				if idx < 0 {
					idx = i
				}
			} else {
				terms++
			}
		}
		if terms > n {
			continue
		}
		if idx < 0 {
			out[strings.Join(f, " ")] = true
			continue
		}
		for _, alt := range g.Rules[f[idx]] {
			next := append(append(append(form{}, f[:idx]...), alt...), f[idx+1:]...)
			key := strings.Join(next, " ")
			if len(next) <= 3*n+2 && !seen[key] {
				seen[key] = true
				queue = append(queue, next)
			}
		}
	}
	return out
}

// Sorted lists a string set deterministically.
func Sorted(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for s := range m {
		out = append(out, s)
	}
	sort.Strings(out)
	return out
}
