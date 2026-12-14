package passes

import (
	"strconv"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ltl"
	"hilang/internal/pass"
)

func TestRuntimeVerificationShapesResiliencePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/runtime.hi")
	arts := runDomainPasses(t, m, "monitorability-check", "ltl-monitor-gen", "shield-gen", "shield-verify",
		"size-type-infer", "rank-infer", "logical-region-split", "locality-infer",
		"supervisor-lower", "dsu-check", "approx-error-verify", "qos-monitor-gen")
	// rest_for_one: crashing cache restarts cache and web; crashing web restarts web.
	r := arts.get("supervisor-lower").items[0].get("result").get("restarts")
	if w, _ := r.get("web").uintValue(); w != 2 {
		t.Fatalf("web restarted %d times", w)
	}
	// (n × k)·(k × 4) + (n × 4), reduced along axis 0.
	shapes := arts.get("size-type-infer").items[0].get("shapes")
	if c := shapes.get("c").items; len(c) != 2 || c[0].text != "n" || c[1].text != "4" {
		t.Fatalf("shape of c: %v", shapes.get("c"))
	}
	// The second observation (7000 ppm) exceeds the 5000 ppm bound.
	if a := arts.get("qos-monitor-gen").items[0].get("result").get("alarms_at").items; len(a) != 1 {
		t.Fatalf("alarms %v", a)
	}
}

// The transform class end to end: ltl-monitor-gen adds each property's
// monitor and shield-gen its shield to CORE, the kernel re-admits the
// module, and the generated functions compute the synthesized automaton.
func TestMonitorAndShieldGenerationTransformsCore(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/runtime.hi")
	before, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	specs, err := ltl.Extract(domains.Load(&before).Select("Temporal"))
	if err != nil || len(specs) != 1 {
		t.Fatalf("specs %v %v", specs, err)
	}
	spec := specs[0]
	views := map[string]*domains.View{}
	for _, name := range []string{"ltl-monitor-gen", "shield-gen"} {
		res := runPass(t, &pass.Context{}, name, m)
		if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
			t.Fatalf("%s: %s %s (%s)", name, res.Status, res.Relation, res.Reason)
		}
		if err := pass.Check(name, res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
			t.Fatal(err)
		}
		after, err := core.DecodeData(res.Module.Data)
		if err != nil {
			t.Fatal(err)
		}
		views[name] = domains.Load(&after)
	}
	call := func(v *domains.View, fn string, s int64, e string) domains.Value {
		got, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{
			{Kind: core.KVar, Name: fn},
			{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(s, 10)},
			{Kind: core.KVar, Name: e},
		}})
		if !ok {
			t.Fatalf("%s %d %s does not evaluate", fn, s, e)
		}
		return got
	}
	for _, name := range []string{"safe", "noreuse"} {
		mon, err := ltl.Synthesize(spec.Formulas[name], spec.Alphabet)
		if err != nil {
			t.Fatal(err)
		}
		number := mon.Numbering()
		for _, s := range mon.States {
			if mon.Verdict[s] != "?" {
				continue
			}
			for _, e := range spec.Alphabet {
				next := mon.Delta[s][e]
				if got := call(views["ltl-monitor-gen"], name+"_monitor", number[s], e); got.Int != number[next] {
					t.Fatalf("%s_monitor %d %s = %d, want %d", name, number[s], e, got.Int, number[next])
				}
				allowed := mon.Verdict[next] != "false"
				if got := call(views["shield-gen"], name+"_shield", number[s], e); got.Bool != allowed {
					t.Fatalf("%s_shield %d %s = %v, want %v", name, number[s], e, got.Bool, allowed)
				}
			}
		}
	}
}

// The generated supervisor and QoS monitor functions compute the policies
// the passes simulate.
func TestSupervisorAndQoSMonitorCode(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/runtime.hi")
	eval := func(v *domains.View, fn string, args ...int64) domains.Value {
		terms := []*core.Term{{Kind: core.KVar, Name: fn}}
		for _, a := range args {
			terms = append(terms, &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(a, 10)})
		}
		got, ok := v.Eval(&core.Term{Kind: core.KApp, Args: terms})
		if !ok {
			t.Fatalf("%s %v does not evaluate", fn, args)
		}
		return got
	}
	view := func(name string) *domains.View {
		res := runPass(t, &pass.Context{}, name, m)
		if res.Status != pass.Transformed {
			t.Fatalf("%s: %s (%s)", name, res.Status, res.Reason)
		}
		after, err := core.DecodeData(res.Module.Data)
		if err != nil {
			t.Fatal(err)
		}
		return domains.Load(&after)
	}
	sup := view("supervisor-lower")
	// rest_for_one over db, cache, web: a crash of cache (1) restarts
	// cache and web, not db.
	for child, want := range []bool{false, true, true} {
		if got := eval(sup, "root_restarts", 1, int64(child)); got.Bool != want {
			t.Fatalf("root_restarts 1 %d = %v", child, got.Bool)
		}
	}
	if !eval(sup, "root_escalates", 4).Bool || eval(sup, "root_escalates", 3).Bool {
		t.Fatal("root_escalates disagrees with the budget of 3")
	}
	qos := view("qos-monitor-gen")
	if eval(qos, "service_qosAlarm", 1, 1, 1200).Bool || !eval(qos, "service_qosAlarm", 2, 1, 7000).Bool {
		t.Fatal("service_qosAlarm disagrees with the 5000 ppm bound")
	}
	if got := eval(qos, "service_qosWithin", 1, 1200); got.Int != 2 {
		t.Fatalf("service_qosWithin 1 1200 = %d", got.Int)
	}
}

// rank-infer replaces the reduction along a known axis by its loop nest.
func TestRankInferSpecializesReduction(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/runtime.hi")
	res := runPass(t, &pass.Context{}, "rank-infer", m)
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	layer := domains.Load(&after).Decl("layer")
	calls := map[string]bool{}
	var walk func(*core.Term)
	walk = func(x *core.Term) {
		if x == nil {
			return
		}
		if x.Kind == core.KVar {
			calls[x.Name] = true
		}
		for _, a := range x.Args {
			walk(a)
		}
	}
	walk(layer.Body)
	if calls["std::shape::reduceAxis"] || !calls["std::shape::sumCols"] {
		t.Fatalf("layer still dispatches on the axis: %v", calls)
	}
}

// Each check rejects its negative at the source construct.
func TestRuntimeVerificationRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/ltl_unmonitorable.hi", "monitorability-check", ltl.DiagCode, "Always (Eventually (Atom Ack))")
	rejectedAt(t, "../../testdata/reject/ltl_shield_deadlock.hi", "shield-verify", ltl.DiagCode, "Always (And (Not (Atom Open)) (Next (Atom Open)))")
	rejectedAt(t, "../../testdata/reject/shape_mismatch.hi", "size-type-infer", "domain-shape", "matrix_mul a b")
	rejectedAt(t, "../../testdata/reject/region_overlap.hi", "logical-region-split", "domain-shape", "{ name := \"cells\"…")
	rejectedAt(t, "../../testdata/reject/dsu_active.hi", "dsu-check", "domain-resilience", "perform upgrade(())")
	rejectedAt(t, "../../testdata/reject/approx_goal.hi", "approx-error-verify", "domain-resilience", "{ maxErrorPpm := 5000, minReliabilityPpm := 990000 }")
}
