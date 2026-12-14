package passes

import (
	"fmt"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/grammar"
)

// The parsing passes (§51.2) read the program's std::grammar grammars,
// sentences, equivalences and recognize calls.
var grammarDomain = domainTable{
	location: "internal/domains/grammar",
	subject:  "std::grammar grammar",
	passes: map[string]domainPass{
		"grammar-typecheck": {class: Check, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			return map[string]any{"nonterminals": uint64(len(g.Rules)), "tokens": uint64(len(g.Tokens))}, g.Typecheck()
		})},
		"parse-total-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			p, err := grammar.Extract(v)
			if err != nil || len(p.Grammars) == 0 {
				return domainOutcome{}, err != nil, err
			}
			n, err := grammar.CheckRecognized(v, p)
			record := map[string]any{"recognize_calls": uint64(n)}
			for _, g := range p.Grammars {
				// Earley parsing terminates on every grammar, left
				// recursion included.
				record[g.Name] = map[string]any{"left_recursive": g.LeftRecursive(), "regular": g.Regular()}
			}
			return domainOutcome{artifact: record}, true, err
		}},
		"intrinsic-parser-verify": {class: Check, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			trees, err := parseSamples(g)
			return map[string]any{"checked_trees": uint64(len(trees))}, err
		})},
		"grammar-equiv-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			p, err := grammar.Extract(v)
			if err != nil || len(p.Equivs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, e := range p.Equivs {
				r, err := equivalent(e)
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[e.Decl] = r
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"parser-sound-complete": {class: Check, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			trees, err := parseSamples(g)
			if err != nil {
				return nil, err
			}
			// Completeness: every short sentence of the grammar parses.
			for _, s := range grammar.Sentences(g, 5) {
				if _, err := g.Earley(s); err != nil {
					return nil, domains.Diagnostic(grammar.DiagCode, g.Span, "%s: the parser rejects its sentence %q", g.Name, strings.Join(s, " "))
				}
			}
			return map[string]any{"samples": uint64(len(trees))}, nil
		})},
		"parse-trace-cert": {class: Artifact, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			return parseTraces(g)
		})},
		"lr1-validate": {class: Check, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			a, conflicts := g.BuildLR1()
			if len(conflicts) > 0 {
				return nil, domains.Diagnostic(grammar.DiagCode, g.Span, "%s is not LR(1): %s", g.Name, conflicts[0])
			}
			for _, s := range append(append([][]string(nil), g.Samples...), grammar.Sentences(g, 5)...) {
				_, err := g.Earley(s)
				if a.Accepts(s) != (err == nil) {
					return nil, domains.Diagnostic(grammar.DiagCode, g.Span, "%s: the LR(1) automaton disagrees with the grammar on %q", g.Name, strings.Join(s, " "))
				}
			}
			return map[string]any{"states": uint64(a.States())}, nil
		})},
		"printer-roundtrip-verify": {class: Check, run: eachGrammar(func(g *grammar.Grammar) (any, error) {
			trees, err := parseSamples(g)
			if err != nil {
				return nil, err
			}
			for _, t := range trees {
				printed := t.Yield()
				again, err := g.Earley(printed)
				if err != nil || grammar.Derivation(again) != grammar.Derivation(t) {
					return nil, domains.Diagnostic(grammar.DiagCode, g.Span, "%s: printing and reparsing %q changes the tree", g.Name, strings.Join(printed, " "))
				}
			}
			return map[string]any{"round_trips": uint64(len(trees))}, nil
		})},
		"derivative-parser-lower": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			p, err := grammar.Extract(v)
			if err != nil || len(grammar.Recognized(v, p)) == 0 {
				return domainOutcome{}, err != nil, err
			}
			if _, err := grammar.CheckRecognized(v, p); err != nil {
				return domainOutcome{}, true, err
			}
			md, record, err := grammar.Lower(v, p)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
	},
	emitters: map[string]domainEmitter{"parse-trace": emitParseTraces},
}

// eachGrammar runs fn on every grammar of the module.
func eachGrammar(fn func(*grammar.Grammar) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		p, err := grammar.Extract(v)
		if err != nil || len(p.Grammars) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := map[string]any{}
		for _, g := range p.Grammars {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record[g.Name] = r
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// parseSamples parses every sentence of the grammar and checks each tree,
// rejecting a sentence the grammar does not accept at its declaration.
func parseSamples(g *grammar.Grammar) ([]*grammar.Tree, error) {
	var trees []*grammar.Tree
	for i, s := range g.Samples {
		t, err := g.Earley(s)
		if err != nil {
			return nil, domains.Diagnostic(grammar.DiagCode, g.Spans[i], "%s does not accept the sentence %q", g.Name, strings.Join(s, " "))
		}
		if err := g.Check(t, s); err != nil {
			return nil, domains.Diagnostic(grammar.DiagCode, g.Spans[i], "%v", err)
		}
		trees = append(trees, t)
	}
	return trees, nil
}

// parseTraces certifies each sentence's parse by its leftmost derivation,
// validated by replaying it against the grammar without the parser.
func parseTraces(g *grammar.Grammar) (map[string]any, error) {
	trees, err := parseSamples(g)
	if err != nil {
		return nil, err
	}
	var traces []any
	for i, t := range trees {
		d := grammar.Derivation(t)
		got, err := g.Replay(d)
		if err != nil || strings.Join(got, " ") != strings.Join(g.Samples[i], " ") {
			return nil, domains.Diagnostic(grammar.DiagCode, g.Spans[i], "%s: the derivation %q does not replay to the sentence (%v)", g.Name, d, err)
		}
		traces = append(traces, d)
	}
	return map[string]any{"derivations": traces}, nil
}

// emitParseTraces writes one line per sentence: the grammar, the tokens
// and the replayed leftmost derivation.
func emitParseTraces(v *domains.View) ([]byte, error) {
	p, err := grammar.Extract(v)
	if err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, g := range p.Grammars {
		r, err := parseTraces(g)
		if err != nil {
			return nil, err
		}
		for i, d := range r["derivations"].([]any) {
			fmt.Fprintf(&b, "%s\t%s\t%s\n", g.Name, strings.Join(g.Samples[i], " "), d)
		}
	}
	if b.Len() == 0 {
		return nil, fmt.Errorf("--emit parse-trace needs a std::grammar sentence")
	}
	return []byte(b.String()), nil
}

// equivalent decides a claimed equivalence of regular grammars by their
// automata, and bounds it for context-free ones (undecidable in general):
// the languages are compared exhaustively up to a length.
func equivalent(e grammar.Equivalence) (map[string]any, error) {
	a, b := e.Left, e.Right
	if a.Regular() && b.Regular() {
		da, err := a.Derivatives()
		if err != nil {
			return nil, err
		}
		db, err := b.Derivatives()
		if err != nil {
			return nil, err
		}
		if eq, w := grammar.Equivalent(da, db); !eq {
			return nil, domains.Diagnostic(grammar.DiagCode, e.Span, "%s: %s and %s differ on %q", e.Decl, a.Name, b.Name, strings.Join(w, " "))
		}
		return map[string]any{"decided": true}, nil
	}
	const bound = 8
	la, lb := a.Strings(bound), b.Strings(bound)
	for _, s := range grammar.Sorted(la) {
		if !lb[s] {
			return nil, domains.Diagnostic(grammar.DiagCode, e.Span, "%s: %q is in %s but not in %s", e.Decl, s, a.Name, b.Name)
		}
	}
	for _, s := range grammar.Sorted(lb) {
		if !la[s] {
			return nil, domains.Diagnostic(grammar.DiagCode, e.Span, "%s: %q is in %s but not in %s", e.Decl, s, b.Name, a.Name)
		}
	}
	return map[string]any{"equal_up_to_length": uint64(bound)}, nil
}
