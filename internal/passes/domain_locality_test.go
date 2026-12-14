package passes

import (
	"slices"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/datalayout"
	"hilang/internal/domains/lang"
	"hilang/internal/domains/rewrite"
	"hilang/internal/pass"
)

// transformedDecls runs a transform on path and returns the rewritten
// declarations by name.
func transformedDecls(t *testing.T, path, name string) (map[string]*core.Decl, *cval) {
	t.Helper()
	m := coreModuleFrom(t, path)
	res := runPass(t, &pass.Context{}, name, m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("%s: %s %s (%s)", name, res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	decls := map[string]*core.Decl{}
	for i := range md.Decls {
		decls[md.Decls[i].Name] = &md.Decls[i]
	}
	return decls, decodeArtifact(t, res.Artifact)
}

// calls reports the applications of head in t.
func calls(t *core.Term, head string) []*core.Term {
	var out []*core.Term
	rewrite.Walk(t, func(n *core.Term) bool {
		if h, _ := rewrite.Head(n); h == head && n.Kind == core.KApp {
			out = append(out, n)
		}
		return true
	})
	return out
}

// The gather and the page stride get prefetches; the unit stride, which
// the hardware streams, gets none, and the record says why.
func TestPrefetchPlace(t *testing.T) {
	decls, art := transformedDecls(t, "../../testdata/locality.hi", "prefetch-place")
	recs := map[string]*cval{}
	for _, r := range art.items {
		recs[r.get("Decl").text] = r
	}
	if g := recs["gather"]; g.get("Kind").text != "indirect" {
		t.Fatalf("gather %+v", g.fields)
	}
	if d, _ := recs["gather"].get("Distance").uintValue(); d < 4 || d > 64 {
		t.Fatalf("gather distance %d", d)
	}
	// 512 words a step: at most 32 KiB ahead is 8 iterations.
	if d, _ := recs["columnSum"].get("Distance").uintValue(); d < 1 || d > 8 {
		t.Fatalf("columnSum distance %d", d)
	}
	if d, _ := recs["rowSum"].get("Distance").uintValue(); d != 0 || recs["rowSum"].get("Declined").text == "" {
		t.Fatalf("rowSum %+v", recs["rowSum"].fields)
	}
	for name, want := range map[string]int{"gather": 1, "columnSum": 1, "rowSum": 0} {
		if n := len(calls(decls[name].Body, "array_prefetch")); n != want {
			t.Fatalf("%s has %d prefetches, want %d", name, n, want)
		}
	}
	// The gather's prefetch reads the index array only under its guard.
	pf := calls(decls["gather"].Body, "array_prefetch")[0]
	guarded := false
	rewrite.Walk(decls["gather"].Body, func(n *core.Term) bool {
		guarded = guarded || n.Kind == core.KIf && len(n.Args) == 3 && n.Args[1] == pf
		return true
	})
	if !guarded {
		t.Fatal("the gather's prefetch is not guarded")
	}
}

// The region gets its pages bound before it allocates: 64 words and the
// length word.
func TestNUMAPlace(t *testing.T) {
	decls, art := transformedDecls(t, "../../testdata/locality.hi", "numa-place")
	p := art.items[0]
	if n, _ := p.get("Bytes").uintValue(); p.get("Decl").text != "scratch" || p.get("Scope").text != "region" || n != 520 {
		t.Fatalf("placement %+v", p.fields)
	}
	bind := calls(decls["scratch"].Body, "numa_bind")
	if len(bind) != 1 || bind[0].Args[1].Value != 0 || bind[0].Args[2].Value != 520 {
		t.Fatalf("numa_bind %v", bind)
	}
}

// The read is preceded by Io.poll, and the reader and its caller carry
// the operation in their rows.
func TestPollVsIntr(t *testing.T) {
	decls, art := transformedDecls(t, "../../testdata/locality.hi", "poll-vs-intr")
	if r := art.items[0]; r.get("Decl").text != "command" || r.get("Read").text != "std::io::readStdin" {
		t.Fatalf("polled reads %+v", r.fields)
	}
	polls := 0
	rewrite.Walk(decls["command"].Body, func(n *core.Term) bool {
		if n.Kind == core.KPerform && n.Name == "Io.poll" {
			polls++
		}
		return true
	})
	if polls != 1 {
		t.Fatalf("command polls %d times", polls)
	}
	for _, name := range []string{"command", "main"} {
		if !slices.Contains(decls[name].Effect.Labels, "Io.poll") {
			t.Fatalf("%s row %v", name, decls[name].Effect.Labels)
		}
	}
}

// A reference read through the table it came from loses its check; one
// read after a free keeps it.
func TestGenerationalRef(t *testing.T) {
	decls, art := transformedDecls(t, "../../testdata/genref.hi", "generational-ref")
	got := map[string][2]uint64{}
	for _, r := range art.items {
		c, _ := r.get("Checked").uintValue()
		p, _ := r.get("Proved").uintValue()
		got[r.get("Decl").text] = [2]uint64{c, p}
	}
	if got["fresh"] != [2]uint64{0, 1} || got["afterFree"] != [2]uint64{1, 0} {
		t.Fatalf("checks %v", got)
	}
	if len(calls(decls["fresh"].Body, "std::genref::genGet")) != 0 || len(calls(decls["afterFree"].Body, "std::genref::genGet")) != 1 {
		t.Fatal("generation checks not where expected")
	}
}

func TestLocalityRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/numa_unbounded.hi", "numa-place", datalayout.DiagCode, "let a = array_new n 0…")
	rejectedAt(t, "../../testdata/reject/prefetch_noloop.hi", "prefetch-place", datalayout.DiagCode, "@[prefetch]…")
	rejectedAt(t, "../../testdata/reject/genref_write.hi", "generational-ref", lang.DiagCode, "array_set gens s 0")
}
