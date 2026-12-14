package passes

import (
	"strconv"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/pass"
)

func TestRealTimePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/avionics.hi")
	arts := runDomainPasses(t, m, "criticality-level-check", "rely-guarantee-verify", "deadline-path-check", "mode-transition-verify",
		"timing-enforcer-verify", "schedule-carry-lower", "hybrid-sync-refine", "cert-evidence-gen", "rate-inclusion-check",
		"buffer-bound-verify", "backpressure-lower", "clock-calc-check", "space-bound-check", "collection-bound-verify",
		"stream-composition-check", "overflow-strategy-verify")
	// adc fires 3×, filt 2×, out 1× per iteration (2·3 = 3·2, 1·2 = 2·1).
	q := arts.get("rate-inclusion-check").items[0].get("result")
	if a, _ := q.get("adc").uintValue(); a != 3 {
		t.Fatalf("adc repetitions %d", a)
	}
	// AMC-rtb: log (LO) sees ctl and nav in LO mode: 6 + 2·2 + 3 = 13.
	resp := arts.get("criticality-level-check").items[0].get("result").get("response_us")
	if r, _ := resp.get("log").uintValue(); r != 13 {
		t.Fatalf("log response %d µs, want 13", r)
	}
}

// EDF-VD schedules a set plain EDF with HI budgets cannot: the HI tasks
// get virtual deadlines x·D with x = 0.35 / 0.625 = 0.56.
func TestEDFVDSchedulesMixedCriticality(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/rt_edfvd.hi"), "criticality-level-check", "schedule-carry-lower")
	r := arts.get("criticality-level-check").items[0].get("result")
	if s := r.get("scheduler").text; s != "EDF-VD" {
		t.Fatalf("scheduler %q", s)
	}
	if x, _ := r.get("x_permille").uintValue(); x != 560 {
		t.Fatalf("x = %d‰, want 560", x)
	}
	if d, _ := r.get("virtual_deadlines_us").get("attitude").uintValue(); d != 5 {
		t.Fatalf("virtual deadline of attitude %d", d)
	}
}

// --emit rt-schedule writes the validated hyperperiod table; every job of
// every task gets its LO budget before its deadline.
func TestScheduleCarryingTable(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/avionics.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("rt-schedule", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if !strings.HasPrefix(lines[0], "# schedule of flight: hyperperiod 40 us") {
		t.Fatalf("header %q", lines[0])
	}
	got := map[string]int64{}
	for _, l := range lines[1:] {
		f := strings.Fields(l)
		start, _ := strconv.ParseInt(f[0], 10, 64)
		end, _ := strconv.ParseInt(f[1], 10, 64)
		got[f[2]] += end - start
	}
	// Over 40 µs: ctl 4 jobs × 2, nav 2 × 3, log 1 × 6.
	if got["ctl"] != 8 || got["nav"] != 6 || got["log"] != 6 {
		t.Fatalf("time per task %v", got)
	}
	if _, err := EmitDomain("rt-evidence", domains.Load(&md)); err != nil {
		t.Fatal(err)
	}
}

// backpressure-lower's generated protocol implements each channel's
// overflow strategy.
func TestBackpressureProtocolCode(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/avionics.hi")
	res := runPass(t, &pass.Context{}, "backpressure-lower", m)
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&after)
	offer := func(fn string, n int64) int64 {
		got, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: fn},
			{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10)}}})
		if !ok {
			t.Fatalf("%s %d does not evaluate", fn, n)
		}
		return got.Int
	}
	// adc→filt blocks at its capacity 4; filt→out drops the oldest at 1.
	if offer("adc_filt_offer", 3) != 4 || offer("adc_filt_offer", 4) != 4 || offer("filt_out_offer", 1) != 1 || offer("filt_out_offer", 0) != 1 {
		t.Fatal("the offer functions disagree with the overflow strategies")
	}
}

func TestRealTimeRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, at string }{
		{"rt_overload", "criticality-level-check", `{ name := "log"…`},
		{"rt_rely", "rely-guarantee-verify", `perform arrival("ctl", 8)`},
		{"rt_path", "deadline-path-check", `{ name := "ctl"…`},
		{"rt_mode", "mode-transition-verify", `perform transition("nominal", "degraded")`},
		{"rt_budget", "timing-enforcer-verify", `{ name := "ctl"…`},
		{"rt_crossing", "hybrid-sync-refine", `{ signal := "alt"…`},
		{"rt_rates", "rate-inclusion-check", `{ source := "b", sink := "c"…`},
		{"rt_deadlock", "buffer-bound-verify", `total fn sensors…`},
		{"rt_clocks", "clock-calc-check", `perform sync("slow", "other")`},
		{"rt_space", "space-bound-check", `perform memory(8)`},
		{"rt_capacity", "collection-bound-verify", `{ source := "adc", sink := "filt"…`},
		{"rt_cycle", "stream-composition-check", `{ source := "plant", sink := "ctl"…`},
		{"rt_lossless", "overflow-strategy-verify", `{ source := "adc", sink := "filt"…`},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, "domain-rt", c.at)
	}
}
