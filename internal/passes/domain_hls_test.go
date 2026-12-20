package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/hls"
	"hilang/internal/pass"
)

func TestHLSPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/fir.hi")
	arts := runDomainPasses(t, m, "time-affine-typecheck", "hls-schedule-verify", "sat-validate-hls", "resource-share-verify",
		"device-calc-lower", "rewire-effect-verify", "fsm-extract", "rtl-emit", "hls-correctness-cert")
	// Three products on one 2-cycle multiplier: 0, 2, 4; adds after: latency 7.
	if l, _ := arts.get("hls-schedule-verify").items[0].get("result").get("latency").uintValue(); l != 7 {
		t.Fatalf("latency %d", l)
	}
	if o := arts.get("sat-validate-hls").items[0].get("result").get("optimal"); o == nil || !o.b {
		t.Fatal("latency not certified optimal")
	}
	if u, _ := arts.get("resource-share-verify").items[0].get("result").get("units").uintValue(); u != 2 {
		t.Fatalf("units %d", u)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	for _, emit := range []string{"verilog", "mealy"} {
		if _, err := EmitDomain(emit, v); err != nil {
			t.Fatalf("--emit %s: %v", emit, err)
		}
	}
}

// fsm-extract adds the binary-encoded controller; the kernel re-admits it
// and it computes the function's transitions.
func TestFSMExtractAddsEncodedController(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/fir.hi")
	res := runPass(t, &pass.Context{}, "fsm-extract", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("fsm-extract: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	lit := func(n int64) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: []string{"0", "1"}[n], Value: uint64(n), Type: &core.Term{Kind: core.KCon, Name: "Int"}}
	}
	// control (Idle | Run) start done: Idle→Run on start, Run→Idle on done.
	for s := range int64(2) {
		for start := range int64(2) {
			for done := range int64(2) {
				want := s
				if s == 0 && start == 1 {
					want = 1
				}
				if s == 1 && done == 1 {
					want = 0
				}
				call := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: "control_encoded"}, lit(s), lit(start), lit(done)}}
				if got, ok := v.Eval(call); !ok || got.Int != want {
					t.Fatalf("control_encoded %d %d %d = %v, want %d", s, start, done, got, want)
				}
			}
		}
	}
}

// Comparisons and conditionals synthesize onto comparators and
// multiplexers: the inner comparison and conditional feed the outer
// conditional (a 3-cycle critical path), the two comparisons share one
// comparator and the two conditionals one multiplexer; the RTL compares
// signed and selects.
func TestHLSComparisonsAndMultiplexers(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/hls_clamp.hi")
	arts := runDomainPasses(t, m, "time-affine-typecheck", "hls-schedule-verify", "sat-validate-hls", "resource-share-verify",
		"device-calc-lower", "rtl-emit", "hls-correctness-cert")
	ta := arts.get("time-affine-typecheck").items[0].get("result")
	if c, _ := ta.get("critical_path").uintValue(); c != 3 {
		t.Fatalf("critical path %d, want compare, select, select", c)
	}
	if l, _ := arts.get("hls-schedule-verify").items[0].get("result").get("latency").uintValue(); l != 3 {
		t.Fatalf("latency %d, want 3 with one comparator and one multiplexer", l)
	}
	src := arts.get("rtl-emit").items[0].get("result").get("verilog").text
	for _, want := range []string{"$signed(x) < $signed(lo)", "$signed(x) > $signed(hi)", " ? "} {
		if !strings.Contains(src, want) {
			t.Fatalf("RTL lacks %q:\n%s", want, src)
		}
	}
	if u, _ := arts.get("resource-share-verify").items[0].get("result").get("units").uintValue(); u != 2 {
		t.Fatalf("units %d, want one comparator and one multiplexer", u)
	}
}

// A latency budget below the critical path is a timing type error at the
// operation that cannot complete in time, whatever the resources.
func TestHLSTimingTypes(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/hls_clamp.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	ds, err := hls.Extract(domains.Load(&md), hls.HLS)
	if err != nil {
		t.Fatal(err)
	}
	d := ds[0]
	d.Latency = 2
	if _, _, err := d.Timing(); err == nil || !strings.Contains(err.Error(), "completes at cycle 3 at the earliest") {
		t.Fatalf("a 2-cycle budget for a 3-cycle path: %v", err)
	}
}

func TestHWLower(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/hwmac.hi"), "hw-lower")
	r := arts.get("hw-lower").items[0].get("result")
	// a·b on the two-cycle multiplier, then the add: three cycles.
	if c, _ := r.get("timing_cycles").uintValue(); c != 3 {
		t.Fatalf("timing %d", c)
	}
}

func TestHLSRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/hls_div.hi", "time-affine-typecheck", hls.DiagCode, "x / y")
	rejectedAt(t, "../../testdata/reject/hls_budget.hi", "hls-schedule-verify", hls.DiagCode, "@[hls(5)]\n  total fn fir …")
	rejectedAt(t, "../../testdata/reject/hls_budget.hi", "sat-validate-hls", hls.DiagCode, "@[hls(5)]\n  total fn fir …")
	rejectedAt(t, "../../testdata/reject/hls_area.hi", "resource-share-verify", hls.DiagCode, "@[hls(20, 1)]\n  total fn mac …")
	rejectedAt(t, "../../testdata/reject/hls_leak.hi", "rewire-effect-verify", hls.DiagCode, "x * 3 + key")
}
