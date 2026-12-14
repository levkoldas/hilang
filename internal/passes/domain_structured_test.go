package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/structured"
	"hilang/internal/domains/tla"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

// checkCoreModule admits md through the kernel, as a transformed module is
// re-admitted.
func checkCoreModule(md core.ModuleData) error {
	data := core.Encode(md)
	return core.Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)})
}

func TestStructuredTLACFIPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/services.hi")
	arts := runDomainPasses(t, m, "structured-lower", "cancel-check", "priority-propagate", "task-local-lower",
		"tla-model-check", "model-code-refine", "trace-validate", "cfi-derive", "cfi-instrument")
	// The logger inherits its enclosing scope's priority 5.
	prio := arts.get("priority-propagate").items[0].get("result").items
	if len(prio) != 3 || prio[0].u != 7 || prio[1].u != 5 || prio[2].u != 5 {
		t.Fatalf("effective priorities %v", dumpPriorities(prio))
	}
	if n, _ := arts.get("tla-model-check").items[0].get("result").get("states").uintValue(); n != 5 {
		t.Fatalf("%d reachable states, want 5", n)
	}
	var targets []string
	for _, s := range arts.get("cfi-derive").get("sites").items {
		if s.get("decl").text == "area" {
			for _, x := range s.get("targets").items {
				targets = append(targets, x.text)
			}
		}
	}
	if len(targets) != 2 {
		t.Fatalf("area dispatches to %v, want circle and square", targets)
	}
	if n, _ := arts.get("cfi-instrument").get("landing_pads").uintValue(); n == 0 {
		t.Fatal("no endbr64 landing pad under IBT")
	}
}

func dumpPriorities(xs []*cval) []uint64 {
	out := make([]uint64, len(xs))
	for i, x := range xs {
		out[i] = x.u
	}
	return out
}

// structured-lower replaces std::task.run of a constant tree by spawn/join
// code that the kernel re-admits and that computes what the reference
// interpreter computes.
func TestStructuredLowerGeneratesJoinPoints(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/services.hi")
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	ps, err := structured.Extract(v)
	if err != nil || len(ps) != 1 {
		t.Fatalf("%d trees, %v", len(ps), err)
	}
	out, names, err := structured.Lower(v, ps)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkCoreModule(*out); err != nil {
		t.Fatalf("kernel: %v", err)
	}
	var gen *core.Decl
	for i := range out.Decls {
		if out.Decls[i].Name == names[0] {
			gen = &out.Decls[i]
		}
	}
	body := gen.Body.String()
	if strings.Count(body, "spawn") != 2 || strings.Count(body, "join") != 2 || strings.Count(body, "shared_new") != 2 {
		t.Fatalf("scope function: %s", body)
	}
	for _, d := range out.Decls {
		if d.Name == "server" && strings.Contains(d.Body.String(), "std::task::run") {
			t.Fatalf("server still runs the interpreter: %v", d.Body)
		}
	}
}

func TestStructuredTLARejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/structured_nocancel.hi", "cancel-check", structured.DiagCode, "Work 1 spin n")
	rejectedAt(t, "../../testdata/reject/tla_invariant.hi", "tla-model-check", tla.DiagCode, "perform model(C 0, step, 2, small)")
	rejectedAt(t, "../../testdata/reject/tla_refine.hi", "model-code-refine", tla.DiagCode, "perform refines(abstract, Cons 0 (Cons 1 (Cons 3 Nil)))")
	rejectedAt(t, "../../testdata/reject/tla_refine.hi", "trace-validate", tla.DiagCode, "perform observed(Cons (C 1) (Cons (C 2) Nil))")
}

// The model checker's counterexample is the shortest trace to the
// violation: two steps of action 1 (0 → 2 → 4).
func TestTLACounterexampleTrace(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/reject/tla_invariant.hi")
	r, _ := NewRegistry()
	p, _ := r.Get("tla-model-check")
	_, err := pass.Execute(&pass.Context{}, p, m)
	if err == nil || !strings.Contains(err.Error(), "fails after 2 steps: (C 0), action 1 → (C 2), action 1 → (C 4)") {
		t.Fatalf("counterexample: %v", err)
	}
}
