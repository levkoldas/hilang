package passes

import (
	"encoding/json"
	"fmt"
	"strings"

	"hilang/internal/cbor"
	"hilang/internal/domains"
	"hilang/internal/domains/rt"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

func rtDecl(s rt.System) string { return s.Decl }

// rtWith keeps the systems that have what a pass reads.
func rtWith(keep func(rt.System) bool) func(*domains.View) ([]rt.System, error) {
	return func(v *domains.View) ([]rt.System, error) {
		ss, err := rt.Extract(v)
		if err != nil {
			return nil, err
		}
		out := ss[:0]
		for _, s := range ss {
			if keep(s) {
				out = append(out, s)
			}
		}
		return out, nil
	}
}

var (
	rtTasks     = rtWith(func(s rt.System) bool { return len(s.Tasks) > 0 })
	rtModes     = rtWith(func(s rt.System) bool { return len(s.Transitions) > 0 })
	rtCrossings = rtWith(func(s rt.System) bool { return len(s.Crossings) > 0 })
	rtStreams   = rtWith(func(s rt.System) bool { return len(s.Channels) > 0 })
	rtClocks    = rtWith(func(s rt.System) bool { return len(s.Clocks)+len(s.Syncs) > 0 })
)

func analysisRecord(a rt.Analysis) map[string]any {
	out := map[string]any{"scheduler": a.Scheduler}
	if a.Response != nil {
		out["response_us"] = a.Response
	}
	if a.Virtual != nil {
		out["x_permille"] = a.X
		out["virtual_deadlines_us"] = a.Virtual
	}
	return out
}

// validatedTable is a task set's schedule table, validated independently
// of the simulation that produced it.
func validatedTable(s rt.System) ([]rt.Slot, int64, error) {
	slots, h, err := s.Table()
	if err != nil {
		return nil, 0, err
	}
	if err := s.CheckTable(slots, h); err != nil {
		return nil, 0, domains.Diagnostic(rt.DiagCode, s.Span, "%s: the schedule table is invalid: %v", s.Decl, err)
	}
	return slots, h, nil
}

// scheduleText is the schedule-carrying table: the hyperperiod, then one
// `start end task` line per slot.
func scheduleText(s rt.System, slots []rt.Slot, h int64) []byte {
	var b strings.Builder
	fmt.Fprintf(&b, "# schedule of %s: hyperperiod %d us\n", s.Decl, h)
	for _, sl := range slots {
		fmt.Fprintf(&b, "%d %d %s\n", sl.Start, sl.End, sl.Task)
	}
	return []byte(b.String())
}

// rtEvidence runs every timing obligation of a task set; the
// certification evidence is the analysis, its digest and the digest of
// the validated schedule table.
func rtEvidence(s rt.System) (map[string]any, error) {
	a, err := s.CheckCriticality()
	if err != nil {
		return nil, err
	}
	if _, err := s.CheckRelyGuarantee(); err != nil {
		return nil, err
	}
	paths, err := s.CheckPaths()
	if err != nil {
		return nil, err
	}
	if _, err := s.CheckModes(); err != nil {
		return nil, err
	}
	u, err := s.CheckEnforcer()
	if err != nil {
		return nil, err
	}
	slots, h, err := validatedTable(s)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"decl":            s.Decl,
		"analysis":        analysisRecord(a),
		"analysis_digest": hash.Bytes(cbor.Encode(analysisRecord(a))).String(),
		"schedule_digest": hash.Bytes(scheduleText(s, slots, h)).String(),
		"worst_paths_us":  paths,
		"budget_permille": u,
	}, nil
}

// The real-time and stream passes (§38.3) read the std::rt RealTime
// operations.
var rtDomain = domainTable{
	location: "internal/domains/rt",
	effects:  []string{"RealTime"},
	passes: map[string]domainPass{
		"criticality-level-check": {class: Check, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			a, err := s.CheckCriticality()
			return analysisRecord(a), err
		})},
		"rely-guarantee-verify": {class: Check, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			n, err := s.CheckRelyGuarantee()
			return map[string]any{"arrivals": uint64(n)}, err
		})},
		"deadline-path-check": {class: Check, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return s.CheckPaths()
		})},
		"mode-transition-verify": {class: Check, run: eachOf(rtModes, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			n, err := s.CheckModes()
			return map[string]any{"transitions": uint64(n)}, err
		})},
		"timing-enforcer-verify": {class: Check, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			u, err := s.CheckEnforcer()
			return map[string]any{"utilization_permille": u}, err
		})},
		"schedule-carry-lower": {class: Artifact, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			slots, h, err := validatedTable(s)
			if err != nil {
				return nil, err
			}
			return map[string]any{"hyperperiod_us": h, "slots": uint64(len(slots)), "digest": hash.Bytes(scheduleText(s, slots, h)).String()}, nil
		})},
		"hybrid-sync-refine": {class: Check, run: eachOf(rtCrossings, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return s.CheckZeroCrossings()
		})},
		"cert-evidence-gen": {class: Artifact, run: eachOf(rtTasks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return rtEvidence(s)
		})},
		"rate-inclusion-check": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return s.Repetitions()
		})},
		"buffer-bound-verify": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			peak, order, err := s.Buffers()
			return map[string]any{"peak": peak, "schedule": order}, err
		})},
		"backpressure-lower": {class: Transform, run: spliceOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (string, ir.Span, any, error) {
			src, _, err := s.BackpressureSource()
			if err != nil {
				return "", ir.Span{}, nil, err
			}
			return src, s.Channels[0].Span, map[string]any{"channels": uint64(len(s.Channels))}, nil
		})},
		"clock-calc-check": {class: Check, run: eachOf(rtClocks, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return s.CheckClocks()
		})},
		"space-bound-check": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			n, err := s.CheckSpace()
			return map[string]any{"tokens": n}, err
		})},
		"collection-bound-verify": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			peak, err := s.CheckCapacities()
			return map[string]any{"peak": peak}, err
		})},
		"stream-composition-check": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return map[string]any{"channels": uint64(len(s.Channels))}, s.CheckComposition()
		})},
		"overflow-strategy-verify": {class: Check, run: eachOf(rtStreams, rtDecl, func(_ *domains.View, s rt.System) (any, error) {
			return map[string]any{"channels": uint64(len(s.Channels))}, s.CheckOverflow()
		})},
	},
	emitters: map[string]domainEmitter{
		// The schedule-carrying table, validated against every job's
		// release, budget and deadline before it is written.
		"rt-schedule": func(v *domains.View) ([]byte, error) {
			ss, err := rtTasks(v)
			if err != nil {
				return nil, err
			}
			if err := single("rt-schedule", "std::rt task set", len(ss)); err != nil {
				return nil, err
			}
			slots, h, err := validatedTable(ss[0])
			if err != nil {
				return nil, err
			}
			return scheduleText(ss[0], slots, h), nil
		},
		// The certification evidence of every task set, produced only when
		// every timing obligation holds.
		"rt-evidence": func(v *domains.View) ([]byte, error) {
			ss, err := rtTasks(v)
			if err != nil {
				return nil, err
			}
			if len(ss) == 0 {
				return nil, fmt.Errorf("--emit rt-evidence needs a std::rt task set")
			}
			out := make([]any, 0, len(ss))
			for _, s := range ss {
				e, err := rtEvidence(s)
				if err != nil {
					return nil, err
				}
				out = append(out, e)
			}
			b, err := json.MarshalIndent(out, "", "  ")
			if err != nil {
				return nil, err
			}
			return append(b, '\n'), nil
		},
	},
}
