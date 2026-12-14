package passes

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/poly"
	"hilang/internal/pass"
)

// rejectedAt runs the pass on a testdata program and requires it to fail
// with a diagnostic of code at the source text want; a want ending in …
// is the start of the text (a whole declaration).
func rejectedAt(t *testing.T, path, name, code, want string) {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m := coreModuleFrom(t, path)
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, _ := r.Get(name)
	_, err = pass.Execute(&pass.Context{}, p, m)
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != code {
		t.Fatalf("%s on %s: %v, want a %s diagnostic", name, path, err, code)
	}
	got := string(src[d.Span.Lo:d.Span.Hi])
	if prefix, ok := strings.CutSuffix(want, "…"); ok && strings.HasPrefix(got, prefix) {
		return
	}
	if got != want {
		t.Fatalf("%s on %s: rejected at %q, want %q (%v)", name, path, got, want, err)
	}
}

func TestPolyhedralPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/polyhedral.hi")
	arts := runDomainPasses(t, m, "poly-lift", "poly-schedule", "poly-extract")
	lift := arts.get("poly-lift")
	// The wavefront's dependences: (0, 1) along a row, (1, −1) across.
	deps := lift.items[1].get("result").get("dependences")
	if len(deps.items) != 2 {
		t.Fatalf("stencil dependences %+v", deps)
	}
	if n, _ := lift.items[0].get("result").get("domain_points").uintValue(); n != 64*64 {
		t.Fatalf("init domain %d points at the call's parameters", n)
	}
	sched := arts.get("poly-schedule")
	if s := sched.items[0].get("result").get("schedule").text; s != "interchange" {
		t.Fatalf("init schedule %q", s)
	}
	st := sched.items[1].get("result")
	if st.get("schedule").text != "skew" || st.get("legal").get("interchange").b || !st.get("legal").get("skew").b || st.get("legal").get("tile:2").b {
		t.Fatalf("stencil schedules %+v", st.get("legal").fields)
	}
	fns := arts.get("poly-extract").items[0].get("result").get("functions")
	if len(fns.items) != 2 {
		t.Fatalf("generated %+v", fns)
	}
}

// poly-extract rewrites the column-order nest to walk rows: the kernel
// re-admits the module, whose init now enters the interchanged loops,
// and the generated nest is lifted back with rows outermost.
func TestPolyExtractInterchangesInCore(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/polyhedral.hi")
	res := runPass(t, &pass.Context{}, "poly-extract", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("poly-extract: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	initFn := v.Decl("init")
	if initFn.Body.Kind != core.KApp || initFn.Body.Args[0].Name != "init_poly1" {
		t.Fatalf("init = %s", initFn.Body)
	}
	// Lift the generated nest (as if it were marked instead of init,
	// which now only enters it) and compare its loop order and accesses
	// with the original's.
	initFn.Attributes = nil
	outer := v.Decl("init_poly1")
	outer.Attributes = append(outer.Attributes, poly.Attribute)
	nests, err := poly.Extract(v)
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(nests, func(n *poly.Nest) bool { return n.Decl == "init_poly1" })
	if i < 0 {
		t.Fatal("the generated nest is not a loop nest")
	}
	n := nests[i]
	if len(n.Loops) != 2 || n.Loops[0].Fn != "init_poly1" || n.Loops[1].Fn != "init_poly2" {
		t.Fatalf("generated loops %+v", n.Loops)
	}
	// Rows outermost: the inner loop's index has coefficient 1 in the
	// subscript, the outer loop's 64.
	w := n.Write.Index[0]
	if w.Coef[n.Loops[0].Var] != 64 || w.Coef[n.Loops[1].Var] != 1 {
		t.Fatalf("generated subscript %s over loops %s, %s", w, n.Loops[0].Var, n.Loops[1].Var)
	}
}

func TestPolyRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/poly_interchange.hi", "poly-schedule", poly.DiagCode, "array_get a ((i - 1) * 16 + j + 1)")
	rejectedAt(t, "../../testdata/reject/poly_nonaffine.hi", "poly-lift", poly.DiagCode, "i * j")
}
