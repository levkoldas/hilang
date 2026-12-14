package grammar

import (
	"strings"
	"testing"
)

func gram(start string, rules ...string) *Grammar {
	g := &Grammar{Name: "g", Start: start, Rules: map[string][][]string{}}
	for _, r := range rules {
		parts := strings.SplitN(r, "->", 2)
		lhs := strings.TrimSpace(parts[0])
		g.Order = append(g.Order, lhs)
		for _, alt := range strings.Split(parts[1], "|") {
			g.Rules[lhs] = append(g.Rules[lhs], strings.Fields(alt))
		}
	}
	return g
}

func TestEarleyLeftRecursionAndLR1(t *testing.T) {
	g := gram("E", "E -> E + T | T", "T -> n | ( E )")
	if err := g.Typecheck(); err != nil {
		t.Fatal(err)
	}
	if lr := g.LeftRecursive(); len(lr) != 1 || lr[0] != "E" {
		t.Fatalf("left recursive %v", lr)
	}
	in := strings.Fields("n + ( n + n )")
	tree, err := g.Earley(in)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Check(tree, in); err != nil {
		t.Fatal(err)
	}
	a, conflicts := g.BuildLR1()
	if len(conflicts) != 0 {
		t.Fatalf("conflicts %v", conflicts)
	}
	if !a.Accepts(in) || a.Accepts(strings.Fields("n +")) {
		t.Fatal("LR(1) automaton disagrees")
	}
	if _, err := g.Earley(strings.Fields("n +")); err == nil {
		t.Fatal("Earley accepted a bad input")
	}
}

func TestNullableAndDerivatives(t *testing.T) {
	g := gram("S", "S -> a S b |")
	tree, err := g.Earley(strings.Fields("a a b b"))
	if err != nil || g.Check(tree, strings.Fields("a a b b")) != nil {
		t.Fatalf("balanced parse: %v", err)
	}
	r1 := gram("A", "A -> a A | b")
	r2 := gram("B", "B -> a C | b", "C -> a B | a a C | b")
	d1, err := r1.Derivatives()
	if err != nil {
		t.Fatal(err)
	}
	d2, err := r2.Derivatives()
	if err != nil {
		t.Fatal(err)
	}
	if eq, _ := Equivalent(d1, d2); !eq {
		t.Fatal("a*b grammars judged different")
	}
	r3 := gram("A", "A -> a a A | b")
	d3, _ := r3.Derivatives()
	if eq, w := Equivalent(d1, d3); eq || strings.Join(w, " ") != "a b" {
		t.Fatalf("expected witness a b, got %v %v", eq, w)
	}
}
