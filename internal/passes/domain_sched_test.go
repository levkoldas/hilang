package passes

import "testing"

func TestEnergySchedulingPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/lifetimes_energy.hi"), "phase-extract", "phase-schedule", "slo-budget", "energy-grade@30.4")
	// encode reads decode's and filter's results, both of which read load's.
	phases := arts.get("phase-extract").items[0].get("result").get("phases").items
	if len(phases) != 4 || phases[3].get("phase").text != "encode" || len(phases[3].get("after").items) != 2 {
		t.Fatalf("phases %v", phases)
	}
	if v, _ := arts.get("phase-extract").items[0].get("result").get("critical_kcycles").uintValue(); v != 2200 {
		t.Fatalf("critical path %d kcycles, want 2200", v)
	}
	if src := arts.get("energy-grade@30.4").items[0].get("result").get("sources").get("load").text; src != "measured on big" {
		t.Fatalf("load energy %q", src)
	}
}

func TestEnergySchedulingRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/energy_slo.hi", "slo-budget", "domain-sched", "@[slo(2000)]…")
}
