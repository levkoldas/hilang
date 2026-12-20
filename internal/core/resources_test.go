package core

import (
	"errors"
	"os"
	"strings"
	"testing"

	"hilang/internal/hash"
)

// rejectedAt elaborates and checks src and returns the source text of
// the span the diagnostic points at.
func rejectedAt(t *testing.T, src string) (string, error) {
	t.Helper()
	err := checkSource(src)
	if err == nil {
		return "", nil
	}
	var d Diagnostic
	if !errors.As(err, &d) || d.Span.Hi <= d.Span.Lo || int(d.Span.Hi) > len(src) {
		t.Fatalf("%s\nrejected without a source span: %v", src, err)
	}
	return src[d.Span.Lo:d.Span.Hi], err
}

func TestResourceBoundsAreMeasured(t *testing.T) {
	const head = "module t::g where\n"
	depth := func(bound string) string {
		return "  total fn depth (n : Nat) : Nat\n    stack ≤ " + bound + "\n    = if n = 0 then 0 else 1 + depth (n - 1)\n"
	}
	cases := []struct {
		body string
		at   string // the rejected span's text; "" when accepted
		want string // in the error
	}{
		// A leaf occupies one frame and allocates nothing.
		{"  total fn ident (x : Int) : Int\n    stack ≤ 3, allocation ≤ 0\n    = x\n", "", ""},
		{"  total fn ident (x : Int) : Int\n    stack ≤ 0\n    = x\n", "stack ≤ 0", "occupy 1 frames"},
		// An allocation the bound denies is rejected where it happens.
		{"  total fn mk (n : Nat) : Int\n    allocation ≤ 0\n    = let a = array_new 1000 n in array_len a\n", "array_new 1000 n", "8008 bytes"},
		{"  total fn mk (n : Nat) : Int\n    no_alloc\n    = let a = array_new 2 n in array_len a\n", "no_alloc", "performs alloc"},
		// A length in the parameters needs a bound in them.
		{"  total fn mk (n : Nat) : Int\n    allocation ≤ 8 * n + 8\n    = array_len (array_new n 0)\n", "", ""},
		{"  total fn mk (n : Nat) : Int\n    allocation ≤ 8 * n\n    = array_len (array_new n 0)\n", "array_new n 0", "8 + 8*n bytes"},
		// A callee's declared bound is its cost at the call's arguments.
		{"  total fn mk (n : Nat) : Int\n    allocation ≤ 8 * n + 8\n    = array_len (array_new n 0)\n  total fn two (m : Nat) : Int\n    allocation ≤ 8 * m + 24\n    = mk m + mk 1\n", "", ""},
		{"  total fn mk (n : Nat) : Int\n    allocation ≤ 8 * n + 8\n    = array_len (array_new n 0)\n  total fn two (m : Nat) : Int\n    allocation ≤ 8 * m + 16\n    = mk m + mk 1\n", "", "24 + 8*m"},
		// A boxed constructor allocates although no row says alloc.
		{"  data L where\n    Nil : L\n    Cons : Int -> L -> L\n  total fn one (n : Int) : L\n    allocation ≤ 24\n    = Cons n Nil\n", "Nil", "32 bytes"},
		// Pairs and injections are boxed too: a block of the components,
		// a tag word and the payload.
		{"  total fn p (n : Int) : Int ** Int\n    allocation ≤ 16\n    = (n, n)\n", "", ""},
		{"  total fn p (n : Int) : Int ** Int\n    allocation ≤ 8\n    = (n, n)\n", "(n, n)", "16 bytes"},
		// Recursion: the declared bound at the call is the induction
		// hypothesis.
		{depth("n + 1"), "", ""},
		{depth("2"), "depth (n - 1)", "occupy"},
		// A callee without a bound is measured; a recursive one is not.
		{"  total fn leaf (x : Int) : Int = x\n  total fn f (x : Int) : Int\n    stack ≤ 2\n    = leaf (leaf x)\n", "", ""},
		{"  total fn leaf (x : Int) : Int = x\n  total fn f (x : Int) : Int\n    stack ≤ 1\n    = leaf x\n", "leaf x", "occupy 2 frames"},
		{"  total fn down (n : Nat) : Nat = if n = 0 then 0 else down (n - 1)\n  total fn f (n : Nat) : Nat\n    stack ≤ 100\n    = down n\n", "down (n - 1)", "declares no stack bound"},
		// Bounds name Int or Nat parameters and stay in linear arithmetic.
		{"  total fn f (n : Nat) : Nat\n    stack ≤ m\n    = n\n", "stack ≤ m", "not an Int or Nat parameter"},
		{"  total fn f (n : Nat) : Nat\n    stack ≤ ⌈sqrt(n)⌉\n    = n\n", "stack ≤ ⌈sqrt(n)⌉", "not linear arithmetic"},
		// ⌈log₂ x⌉ is an unknown with its facts: non-negative, 0 up to 1,
		// monotone, and one less at half the argument.
		{"  total fn f (n : Nat) : Nat\n    stack ≤ 1 + ⌈log2(n)⌉\n    = n\n", "", ""},
		{"  total fn f (n : Nat) : Nat\n    stack ≤ ⌈log2(n)⌉\n    = n\n", "stack ≤ ⌈log2(n)⌉", "occupy 1 frames"},
		{"  total fn f (m : Nat) : Nat\n    stack ≤ 1 + ⌈log2(m)⌉\n    = m\n  total fn g (n : Nat) : Nat\n    stack ≤ 2 + ⌈log2(n)⌉\n    = if n = 0 then 0 else f (n - 1)\n", "", ""},
		{"  total fn f (m : Nat) : Nat\n    stack ≤ 1 + ⌈log2(m)⌉\n    = m\n  total fn g (n : Nat) : Nat\n    stack ≤ 2 + ⌈log2(n)⌉\n    = f (n + 1)\n", "f (n + 1)", "occupy"},
		{"  total fn f (m : Nat) : Nat\n    stack ≤ 1 + ⌈log2(m)⌉\n    = m\n  total fn g (n : Nat) : Nat\n    requires 2 ≤ n\n    stack ≤ 1 + ⌈log2(n)⌉\n    = let h = n / 2 in f h\n", "", ""},
		{"  total fn f (n : Nat) : Nat\n    stack ≤ ⌈log2(8)⌉\n    = n\n", "", ""},
		{"  total fn f (n : Nat) : Nat\n    stack ≤ max(n, 1)\n    = n\n", "", ""},
		// A bound may subtract: it is linear arithmetic, proved
		// non-negative under the function's hypotheses.
		{"  total fn walk (lo : Int) (hi : Int) : Int\n    requires lo ≤ hi\n    termination_by hi - lo\n    stack ≤ hi - lo + 1\n    = if hi ≤ lo then 0 else walk (lo + 1) hi\n", "", ""},
		{"  total fn walk (lo : Int) (hi : Int) : Int\n    termination_by hi - lo\n    stack ≤ hi - lo + 1\n    = if hi ≤ lo then 0 else walk (lo + 1) hi\n", "stack ≤ hi - lo + 1", "may be negative"},
		// A let-bound midpoint is its value: the halving recursion is
		// within the logarithmic bound.
		{"  total fn half (lo : Int) (hi : Int) : Int\n    requires lo ≤ hi\n    termination_by hi - lo\n    stack ≤ 1 + ⌈log2(hi - lo + 1)⌉\n    = if hi ≤ lo then lo else let mid = lo + (hi - lo) / 2 in if mid = lo then lo else half lo mid\n", "", ""},
		// Effect exclusions match labels by their effect.
		{"  total fn f (n : Int) : Int\n    no_syscall\n    = print_int n\n", "no_syscall", "performs io"},
	}
	for _, c := range cases {
		src := head + c.body
		at, err := rejectedAt(t, src)
		switch {
		case c.at == "" && c.want == "" && err != nil:
			t.Fatalf("%s\nrejected: %v", src, err)
		case (c.at != "" || c.want != "") && err == nil:
			t.Fatalf("%s\naccepted", src)
		case c.at != "" && !strings.HasPrefix(at, c.at):
			t.Fatalf("%s\nrejected at %q, want %q: %v", src, at, c.at, err)
		case c.want != "" && !strings.Contains(err.Error(), c.want):
			t.Fatalf("%s\nerror %v, want %q", src, err, c.want)
		}
	}
}

func TestRejectFixturesPointAtTheFault(t *testing.T) {
	for file, want := range map[string]string{
		"grade_alloc.hi":       "array_new 1000 n",
		"grade_stack.hi":       "depth (n - 1)",
		"grade_nonlinear.hi":   "stack ≤ 1 + ⌈sqrt(n)⌉",
		"decreasing_unused.hi": "total fn id",
		"halving_stuck.hi":     "total fn stuck",
	} {
		src, err := os.ReadFile("../../testdata/reject/" + file)
		if err != nil {
			t.Fatal(err)
		}
		at, err := rejectedAt(t, string(src))
		if err == nil || !strings.HasPrefix(at, want) {
			t.Fatalf("%s: rejected at %q, want %q (%v)", file, at, want, err)
		}
	}
	for _, file := range []string{"grades.hi", "halving.hi"} {
		src, err := os.ReadFile("../../testdata/" + file)
		if err != nil {
			t.Fatal(err)
		}
		if err := checkSource(string(src)); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
	}
}

func TestDecreasingByRunsInTheKernel(t *testing.T) {
	const head = "module t::d where\n  total fn f (n : Int) : Int\n    termination_by n\n"
	const body = "    = if n ≤ 0 then 0 else f (n - 1)\n"
	for script, ok := range map[string]bool{
		"    decreasing_by omega\n":                                               true,
		"    decreasing_by { linarith }\n":                                        true,
		"    decreasing_by by { omega }\n":                                        true,
		"    decreasing_by refl\n":                                                false, // refl proves no inequality
		"    decreasing_by omega; omega\n":                                        false, // nothing left for the second
		"    decreases n, decreasing_by omega\n":                                  true,
		"    decreases n + 1\n":                                                   false, // conflicts with termination_by n
		"    decreases n + 1\n    decreasing_by omega\n    decreasing_by omega\n": false,
	} {
		src := head + script + body
		if err := checkSource(src); ok != (err == nil) {
			t.Fatalf("%s\naccepted=%v, error %v", src, err == nil, err)
		}
	}
	// The script's proofs are kept and checked again on admission: a
	// module whose decrease proof was dropped or altered is rejected.
	src := head + "    decreasing_by omega\n" + body
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	f := &md.Decls[len(md.Decls)-1]
	if f.DecreaseProof == nil || f.DecreaseProof.Kind != PDecrease || len(f.DecreaseProof.Args) == 0 {
		t.Fatalf("decrease proof not kept: %+v", f.DecreaseProof)
	}
	f.DecreaseProof.Args = f.DecreaseProof.Args[1:]
	if err := checkModule(md); err == nil || !strings.Contains(err.Error(), "decrease goals") {
		t.Fatalf("admitted a decrease proof with a goal missing: %v", err)
	}
	md, _ = Decode(m)
	f = &md.Decls[len(md.Decls)-1]
	f.DecreaseProof.Args[0] = &Proof{Kind: PRefl}
	if err := checkModule(md); err == nil {
		t.Fatal("admitted a forged decrease proof")
	}
}

func TestRowsComposeAndMatch(t *testing.T) {
	// Two row variables compose into a tail of both, which a row with
	// one of them does not admit.
	both := rowUnion(Row{Tail: "a"}, Row{Labels: []string{"io"}, Tail: "b"})
	if both.Tail != "a+b" || !rowIncludes(Row{Labels: []string{"io"}, Tail: "b+a"}, both) || rowIncludes(Row{Labels: []string{"io"}, Tail: "a"}, both) {
		t.Fatalf("union %v", both)
	}
	// A tail admits no label of its own.
	if rowIncludes(Row{Tail: "e"}, Row{Labels: []string{"io"}}) {
		t.Fatal("a row variable absorbed a concrete label")
	}
	// Matching instantiates only the callee's variables: a caller
	// variable of the same name stays the caller's.
	s := map[string]Row{}
	matchRows(Row{Tail: "e"}, Row{Labels: []string{"io"}, Tail: "e"}, s)
	if got := rowSubst(Row{Labels: []string{"exn<Int>"}, Tail: "e"}, s); got.Tail != "e" || !got.Contains("io") || !got.Contains("exn<Int>") {
		t.Fatalf("instantiated %v", got)
	}
	// A variable matched by two arguments stands for both.
	matchRows(Row{Tail: "e"}, Row{Labels: []string{"Log.emit"}}, s)
	if got := rowSubst(Row{Tail: "e+f"}, s); got.Tail != "e+f" || !got.Contains("io") || !got.Contains("Log.emit") {
		t.Fatalf("instantiated %v", got)
	}
}

func TestEffectfulArrowAndTick(t *testing.T) {
	const head = "module t::a where\n"
	for body, want := range map[string]string{
		// `=>` is the effectful arrow: calling f performs io.
		"  total fn apply (f : Int => Int) (x : Int) : Int ! {}\n    = f x\n": "not included",
		"  total fn apply (f : Int -> Int) (x : Int) : Int ! {}\n    = f x\n": "",
		// tick e is e: its type and its obligations.
		"  total fn f (x : Int) : Int = tick (x + 1)\n": "",
		// A zero divisor traps at run time (choices.md): tick changes nothing.
		"  total fn f (x : Int) : Int = tick (10 / 0)\n": "",
		// Grades over the cost grade's variables are decided, not zeroed.
		"  total fn f (x : Int) : Int [n + 1] = tick x\n": "",
		"  total fn f (x : Int) : Int [0] = tick x\n":     "exceeds bound",
	} {
		err := checkSource(head + body)
		if want == "" && err != nil {
			t.Fatalf("%s\nrejected: %v", body, err)
		}
		if want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Fatalf("%s\nexpected %q, got %v", body, want, err)
		}
	}
}

func TestTerminationByQuotients(t *testing.T) {
	const head = "module t::q where\n"
	for body, ok := range map[string]bool{
		"  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else 1 + f (n >> 1)\n":      true,
		"  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else 1 + f (n / 2)\n":       true,
		"  total fn f (n : Nat) : Nat\n    = if n ≤ 1 then 0 else 1 + f ((n + 1) / 2)\n": true,
		"  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else 1 + f (n / 1)\n":       false,
		"  total fn f (n : Nat) : Nat\n    = if n = 0 then 0 else f ((n + 1) / 2)\n":     false, // 1 ↦ 1
		// A pure let-bound value is seen through: its variable is the
		// value, in the call's arguments and in the conditions.
		"  total fn f (n : Int) : Int\n    = let h = n / 2 in if n ≤ 0 then 0 else 1 + f h\n": true,
		"  total fn f (n : Int) : Int\n    = let m = n - 1 in if m < 0 then 0 else 1 + f m\n": true,
		"  total fn f (n : Int) : Int\n    = let m = n + 1 in if n ≤ 0 then 0 else 1 + f m\n": false,
	} {
		if err := checkSource(head + body); ok != (err == nil) {
			t.Fatalf("%s\naccepted=%v, error %v", body, err == nil, err)
		}
	}
}
