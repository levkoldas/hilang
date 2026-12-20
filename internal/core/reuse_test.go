package core

import (
	"strings"
	"testing"
)

const reuseLib = `module t::r where
  data L where
    Nil : L
    Cons : Int -> (1 tail : L) -> L
  total fn inc (1 xs : L) : L
    = match xs with
      | Nil => Nil
      | Cons h t => Cons (h + 1) (inc t)
  total fn sum (xs : L) : Int
    = match xs with
      | Nil => 0
      | Cons h t => h + sum t
`

// markedSites counts the constructor applications marked for cell reuse
// in t, and reports whether a match is marked.
func markedSites(t *Term) (int, bool) {
	if t == nil {
		return 0, false
	}
	n, match := 0, t.Kind == KMatch && t.Text == CellReuse
	if t.Kind == KApp && t.Text == CellReuse {
		n++
	}
	for _, a := range t.Args {
		m, k := markedSites(a)
		n, match = n+m, match || k
	}
	for _, c := range t.Cases {
		m, k := markedSites(c.Body)
		n, match = n+m, match || k
	}
	return n, match
}

// A match on a unique list builds the cons its arm returns in the matched
// cell; the kernel admits the marked module. A shared list is not reused:
// its caller calls the clone inc%shared, which builds fresh cells.
func TestCellReuseBuildsInMatchedCell(t *testing.T) {
	for _, tc := range []struct {
		main  string
		reuse bool
	}{
		{"  fn main : Int = sum (inc (Cons 1 (Cons 2 Nil)))\n", true},
		{"  fn main : Int = let l = Cons 1 (Cons 2 Nil) in sum (inc l) + sum l\n", false},
	} {
		md := checkedModule(t, reuseLib+tc.main)
		out, rep, err := Midend(md)
		if err != nil {
			t.Fatal(err)
		}
		n, marked := markedSites(declNamed(out, calledVersion("inc", tc.reuse)).Body)
		if got := n == 1 && marked; got != tc.reuse {
			t.Fatalf("%s: %d sites (match marked %t, %d reported), want reuse %t", tc.main, n, marked, rep.CellsReused, tc.reuse)
		}
		if err := checkModule(out); err != nil {
			t.Fatalf("%s: the kernel rejects the mid-end's cell reuse: %v", tc.main, err)
		}
	}
}

// The kernel re-checks every marked match, whoever marked it: the cell of
// a shared value, a cell reused twice on one path, and a cell too small
// for the new value are rejected.
func TestKernelRejectsForgedCellReuse(t *testing.T) {
	mark := func(t *Term) *Term {
		c := *t
		c.Text = CellReuse
		return &c
	}
	// arm is inc's Cons arm in md.
	arm := func(md ModuleData) *Case { return declNamed(md, "inc").Body.Cases[1] }
	shared := checkedModule(t, reuseLib+"  fn main : Int = let l = Cons 1 Nil in sum (inc l) + sum l\n")
	d := declNamed(shared, "inc")
	d.Body = mark(d.Body)
	arm(shared).Body = mark(arm(shared).Body)
	if err := checkModule(shared); err == nil || !strings.Contains(err.Error(), "not unique") {
		t.Fatalf("reuse of a shared cell admitted: %v", err)
	}

	const unique = "  fn main : Int = sum (inc (Cons 1 (Cons 2 Nil)))\n"
	twice := checkedModule(t, reuseLib+unique)
	d = declNamed(twice, "inc")
	d.Body = mark(d.Body)
	cons := mark(arm(twice).Body)
	inner := *cons
	inner.Args = append(inner.Args[:2:2], &Term{Kind: KApp, Text: CellReuse, Args: []*Term{cons.Args[0], cons.Args[1], cons.Args[2]}, Type: cons.Type, Span: cons.Span})
	arm(twice).Body = &inner
	if err := checkModule(twice); err == nil || !strings.Contains(err.Error(), "more than once") {
		t.Fatalf("a cell reused twice on one path admitted: %v", err)
	}

	small := checkedModule(t, reuseLib+"  data P where\n    Two : Int -> Int -> Int -> P\n"+
		"  total fn grow (1 xs : L) : L\n    = match xs with\n      | Nil => Nil\n      | Cons h t => match Two h h h with\n        | Two a b c => inc t\n"+unique)
	g := declNamed(small, "grow")
	g.Body = mark(g.Body)
	inner2 := *g.Body.Cases[1].Body
	inner2.Args = []*Term{mark(inner2.Args[0])}
	g.Body.Cases[1].Body = &inner2
	if err := checkModule(small); err == nil || !strings.Contains(err.Error(), "does not fit") {
		t.Fatalf("a value of another type built in a list's cell admitted: %v", err)
	}
}
