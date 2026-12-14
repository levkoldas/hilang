package grammar

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/domains"
)

const endMarker = "$"

// first computes FIRST sets of nonterminals (terminals are their own).
func (g *Grammar) first() map[string]map[string]bool {
	null := g.Nullable()
	f := map[string]map[string]bool{}
	for n := range g.Rules {
		f[n] = map[string]bool{}
	}
	for changed := true; changed; {
		changed = false
		for lhs, alts := range g.Rules {
			for _, alt := range alts {
				for _, s := range alt {
					if !g.IsNonterminal(s) {
						if !f[lhs][s] {
							f[lhs][s], changed = true, true
						}
						break
					}
					for t := range f[s] {
						if !f[lhs][t] {
							f[lhs][t], changed = true, true
						}
					}
					if !null[s] {
						break
					}
				}
			}
		}
	}
	return f
}

type lrItem struct {
	lhs       string
	alt, dot  int
	lookahead string
}

// LR1 is a canonical LR(1) automaton (Knuth, 1965).
type LR1 struct {
	g       *Grammar
	states  [][]lrItem
	goto_   []map[string]int
	actions []map[string]string // terminal -> "s<n>", "r<lhs>/<alt>", "acc"
}

// BuildLR1 constructs the automaton and reports every conflict.
func (g *Grammar) BuildLR1() (*LR1, []string) {
	const aug = "S'"
	rules := map[string][][]string{aug: {{g.Start}}}
	for k, v := range g.Rules {
		rules[k] = v
	}
	ag := &Grammar{Name: g.Name, Start: aug, Rules: rules}
	first, null := ag.first(), ag.Nullable()
	firstOf := func(syms []string, la string) []string {
		out := map[string]bool{}
		all := true
		for _, s := range syms {
			if !ag.IsNonterminal(s) {
				out[s] = true
				all = false
				break
			}
			for t := range first[s] {
				out[t] = true
			}
			if !null[s] {
				all = false
				break
			}
		}
		if all {
			out[la] = true
		}
		res := make([]string, 0, len(out))
		for t := range out {
			res = append(res, t)
		}
		sort.Strings(res)
		return res
	}
	closure := func(items []lrItem) []lrItem {
		seen := map[lrItem]bool{}
		for _, it := range items {
			seen[it] = true
		}
		for k := 0; k < len(items); k++ {
			it := items[k]
			alt := ag.Rules[it.lhs][it.alt]
			if it.dot >= len(alt) || !ag.IsNonterminal(alt[it.dot]) {
				continue
			}
			for _, la := range firstOf(alt[it.dot+1:], it.lookahead) {
				for a := range ag.Rules[alt[it.dot]] {
					n := lrItem{alt[it.dot], a, 0, la}
					if !seen[n] {
						seen[n] = true
						items = append(items, n)
					}
				}
			}
		}
		sort.Slice(items, func(i, j int) bool { return fmt.Sprint(items[i]) < fmt.Sprint(items[j]) })
		return items
	}
	key := func(items []lrItem) string { return fmt.Sprint(items) }
	a := &LR1{g: ag}
	index := map[string]int{}
	start := closure([]lrItem{{aug, 0, 0, endMarker}})
	a.states = append(a.states, start)
	index[key(start)] = 0
	var conflicts []string
	for s := 0; s < len(a.states); s++ {
		a.goto_ = append(a.goto_, map[string]int{})
		a.actions = append(a.actions, map[string]string{})
		bySym := map[string][]lrItem{}
		for _, it := range a.states[s] {
			alt := ag.Rules[it.lhs][it.alt]
			if it.dot < len(alt) {
				sym := alt[it.dot]
				bySym[sym] = append(bySym[sym], lrItem{it.lhs, it.alt, it.dot + 1, it.lookahead})
				continue
			}
			act := fmt.Sprintf("r%s/%d", it.lhs, it.alt)
			if it.lhs == aug {
				act = "acc"
			}
			if prev, ok := a.actions[s][it.lookahead]; ok && prev != act {
				conflicts = append(conflicts, fmt.Sprintf("state %d on %s: %s vs %s", s, it.lookahead, prev, act))
			}
			a.actions[s][it.lookahead] = act
		}
		syms := make([]string, 0, len(bySym))
		for sym := range bySym {
			syms = append(syms, sym)
		}
		sort.Strings(syms)
		for _, sym := range syms {
			next := closure(bySym[sym])
			k := key(next)
			id, ok := index[k]
			if !ok {
				id = len(a.states)
				index[k] = id
				a.states = append(a.states, next)
			}
			a.goto_[s][sym] = id
			if !ag.IsNonterminal(sym) {
				act := fmt.Sprintf("s%d", id)
				if prev, ok := a.actions[s][sym]; ok && prev != act {
					conflicts = append(conflicts, fmt.Sprintf("state %d on %s: %s vs %s", s, sym, prev, act))
				}
				a.actions[s][sym] = act
			}
		}
	}
	return a, conflicts
}

// Accepts runs the LR(1) automaton on tokens.
func (a *LR1) Accepts(tokens []string) bool {
	input := append(append([]string(nil), tokens...), endMarker)
	stack := []int{0}
	pos := 0
	for steps := 0; steps < 100000; steps++ {
		act, ok := a.actions[stack[len(stack)-1]][input[pos]]
		if !ok {
			return false
		}
		switch act[0] {
		case 'a':
			return true
		case 's':
			var n int
			fmt.Sscanf(act[1:], "%d", &n)
			stack = append(stack, n)
			pos++
		case 'r':
			parts := strings.SplitN(act[1:], "/", 2)
			var alt int
			fmt.Sscanf(parts[1], "%d", &alt)
			stack = stack[:len(stack)-len(a.g.Rules[parts[0]][alt])]
			next, ok := a.goto_[stack[len(stack)-1]][parts[0]]
			if !ok {
				return false
			}
			stack = append(stack, next)
		}
	}
	return false
}

// States is the automaton size.
func (a *LR1) States() int { return len(a.states) }

// Regular reports whether the grammar is right-linear (every alternative is
// ε, terminals, or terminals followed by one final nonterminal).
func (g *Grammar) Regular() bool {
	for _, alts := range g.Rules {
		for _, alt := range alts {
			for i, s := range alt {
				if g.IsNonterminal(s) && i != len(alt)-1 {
					return false
				}
			}
		}
	}
	return true
}

// DFA is a deterministic automaton over tokens.
type DFA struct {
	Start  int
	Accept []bool
	Next   []map[string]int
}

// Derivatives lowers a right-linear grammar to a DFA by Brzozowski
// derivatives on grammar states ("derivative-parser-lower"): a state is a
// set of pending suffixes (positions inside alternatives); the derivative
// by a token advances every suffix that starts with it; a state accepts
// when some suffix is empty. Distinct states are explored once, so the
// construction terminates (Brzozowski, JACM 1964).
func (g *Grammar) Derivatives() (*DFA, error) {
	if !g.Regular() {
		return nil, domains.Diagnostic(DiagCode, g.Span, "%s is not right-linear", g.Name)
	}
	type suffix struct {
		lhs      string
		alt, pos int
	}
	expand := func(set map[suffix]bool) map[suffix]bool {
		out := map[suffix]bool{}
		var add func(s suffix)
		add = func(s suffix) {
			if out[s] {
				return
			}
			out[s] = true
			alt := g.Rules[s.lhs][s.alt]
			if s.pos < len(alt) && g.IsNonterminal(alt[s.pos]) {
				for a := range g.Rules[alt[s.pos]] {
					add(suffix{alt[s.pos], a, 0})
				}
			}
		}
		for s := range set {
			add(s)
		}
		return out
	}
	keyOf := func(set map[suffix]bool) string {
		keys := make([]string, 0, len(set))
		for s := range set {
			keys = append(keys, fmt.Sprint(s))
		}
		sort.Strings(keys)
		return strings.Join(keys, ";")
	}
	init := map[suffix]bool{}
	for a := range g.Rules[g.Start] {
		init[suffix{g.Start, a, 0}] = true
	}
	d := &DFA{}
	states := []map[suffix]bool{expand(init)}
	index := map[string]int{keyOf(states[0]): 0}
	for i := 0; i < len(states); i++ {
		d.Next = append(d.Next, map[string]int{})
		accept := false
		byTok := map[string]map[suffix]bool{}
		for s := range states[i] {
			alt := g.Rules[s.lhs][s.alt]
			if s.pos == len(alt) {
				accept = true
				continue
			}
			if t := alt[s.pos]; !g.IsNonterminal(t) {
				if byTok[t] == nil {
					byTok[t] = map[suffix]bool{}
				}
				byTok[t][suffix{s.lhs, s.alt, s.pos + 1}] = true
			}
		}
		d.Accept = append(d.Accept, accept)
		toks := make([]string, 0, len(byTok))
		for t := range byTok {
			toks = append(toks, t)
		}
		sort.Strings(toks)
		for _, t := range toks {
			next := expand(byTok[t])
			k := keyOf(next)
			id, ok := index[k]
			if !ok {
				id = len(states)
				index[k] = id
				states = append(states, next)
			}
			d.Next[i][t] = id
		}
	}
	return d, nil
}

// Matches runs the DFA.
func (d *DFA) Matches(tokens []string) bool {
	s := d.Start
	for _, t := range tokens {
		n, ok := d.Next[s][t]
		if !ok {
			return false
		}
		s = n
	}
	return d.Accept[s]
}

// Equivalent decides language equivalence of two DFAs by a synchronized
// breadth-first walk of their product (Hopcroft–Karp style): they differ
// iff some reachable pair disagrees on acceptance. A missing transition
// goes to a rejecting sink. It returns a distinguishing string when they
// differ.
func Equivalent(a, b *DFA) (bool, []string) {
	type pair struct{ x, y int }
	const sink = -1
	acc := func(d *DFA, s int) bool { return s != sink && d.Accept[s] }
	step := func(d *DFA, s int, t string) int {
		if s == sink {
			return sink
		}
		if n, ok := d.Next[s][t]; ok {
			return n
		}
		return sink
	}
	type node struct {
		p    pair
		path []string
	}
	seen := map[pair]bool{{a.Start, b.Start}: true}
	queue := []node{{pair{a.Start, b.Start}, nil}}
	for len(queue) > 0 {
		n := queue[0]
		queue = queue[1:]
		if acc(a, n.p.x) != acc(b, n.p.y) {
			return false, n.path
		}
		toks := map[string]bool{}
		if n.p.x != sink {
			for t := range a.Next[n.p.x] {
				toks[t] = true
			}
		}
		if n.p.y != sink {
			for t := range b.Next[n.p.y] {
				toks[t] = true
			}
		}
		for _, t := range Sorted(toks) {
			next := pair{step(a, n.p.x, t), step(b, n.p.y, t)}
			if !seen[next] {
				seen[next] = true
				queue = append(queue, node{next, append(append([]string(nil), n.path...), t)})
			}
		}
	}
	return true, nil
}
