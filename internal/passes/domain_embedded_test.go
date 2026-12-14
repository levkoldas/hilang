package passes

import (
	"testing"

	"hilang/internal/domains/checks"
	"hilang/internal/domains/embedded"
)

func TestEmbeddedPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/firmware.hi"), "sync-clock-check", "reactor-schedule",
		"intermittent-checkpoint", "energy-grade", "fp-check", "precision-tune")
	sched := byDecl(t, arts.get("reactor-schedule"), "controller")
	if got := sched.get("schedule").items; len(got) != 4 || got[0].text != "sample" || got[1].text != "control" || got[3].text != "log" {
		t.Fatalf("schedule %+v", got)
	}
	if b, _ := sched.get("tick_bound_us").uintValue(); b != 240 {
		t.Fatalf("tick bound %d", b)
	}
	// read and filter fit the capacitor with their checkpoint (70 + 10);
	// update would not (95 + 10). update's write of the state it reads is
	// atomic within the task, so send joins it (75 + 10).
	cps := byDecl(t, arts.get("intermittent-checkpoint"), "sensing").get("checkpoints_before").items
	if len(cps) != 1 || cps[0].text != "update" {
		t.Fatalf("checkpoints %+v", cps)
	}
	// 145 µJ of work, one checkpoint and the final commit of 10 µJ each.
	if e, _ := byDecl(t, arts.get("energy-grade"), "sensing").get("energy_uj").uintValue(); e != 165 {
		t.Fatalf("energy %d", e)
	}
	if p := arts.get("precision-tune").items[0].get("result").get("precision").text; p != "binary32" {
		t.Fatalf("precision %s, want binary32", p)
	}
}

func TestCompilerStructureChecks(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/codegen_checks.hi"), "higher-rank-elab", "guard-check",
		"spec-ct-check", "ml-cost-model", "gradual-verify")
	hr := arts.get("higher-rank-elab")
	if r, _ := hr.get("twice").get("rank").uintValue(); r != 1 || hr.get("twice").get("type").text != "(forall a. ((a -> a) -> (a -> a)))" {
		t.Fatalf("twice %+v", hr.get("twice"))
	}
	if n, _ := arts.get("guard-check").get("guarded_references").get("nats").uintValue(); n != 1 {
		t.Fatalf("guarded references of nats %d", n)
	}
	c := arts.get("ml-cost-model").get("model")
	if c.get("source").text != "model" {
		t.Fatalf("cost model %+v", c)
	}
	g := arts.get("gradual-verify")
	if g.get("half ensures result ≥ 0").text != "static" {
		t.Fatalf("gradual %+v", g)
	}
}

// rank2.hi's apply and pick take polymorphic functions (`∀ a. a -> a`):
// the Dunfield–Krishnaswami algorithm re-infers the body's instantiations
// of the rank-2 parameter, at Int and Bool, from the erased CORE.
func TestHigherRankElaboration(t *testing.T) {
	hr := runDomainPasses(t, coreModuleFrom(t, "../../testdata/rank2.hi"), "higher-rank-elab").get("higher-rank-elab")
	for f, ty := range map[string]string{
		"apply": "((forall a. (a -> a)) -> Int)",
		"pick":  "((forall a. (a -> (a -> a))) -> (Int -> Int))",
		"twice": "((forall a. (a -> a)) -> Int)",
	} {
		if r, _ := hr.get(f).get("rank").uintValue(); r != 2 || hr.get(f).get("type").text != ty {
			t.Fatalf("%s %+v, want rank 2 at %s", f, hr.get(f), ty)
		}
	}
	if r, _ := hr.get("ident").get("rank").uintValue(); r != 1 {
		t.Fatalf("ident %+v", hr.get("ident"))
	}
}

func TestEmbeddedChecksRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"embedded_cycle.hi", "sync-clock-check", embedded.DiagCode, `perform equation({ var := "y", clock := "base", reads := Cons (Now "x") Nil })`},
		{"embedded_fp.hi", "fp-check", embedded.DiagCode, "total fn polySpec : FpSpec (Float -> Float -> Float -> Float)…"},
		{"corec_unguarded.hi", "guard-check", checks.DiagCode, "skip"},
		{"spectre_gadget.hi", "spec-ct-check", checks.DiagCode, "@[spec_ct]\n  total fn gadget…"},
	} {
		t.Run(c.file, func(t *testing.T) { domainCheckRejects(t, "reject/"+c.file, c.pass, c.code, c.at) })
	}
}

// byDecl is the result a per-declaration pass recorded for decl.
func byDecl(t *testing.T, record *cval, decl string) *cval {
	t.Helper()
	for _, it := range record.items {
		if it.get("decl").text == decl {
			return it.get("result")
		}
	}
	t.Fatalf("no result for %s in %+v", decl, record)
	return nil
}
