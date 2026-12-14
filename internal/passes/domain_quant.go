package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/parallel"
	"hilang/internal/domains/quant"
)

// The quantization passes (§36.3) read the program's std::nn Quantization
// targets and Controllers; the planning passes its std::parallel
// Workloads.
var quantDomain = domainTable{
	location: "internal/domains/quant",
	subject:  "std::nn Quantization or Controller constant, or std::parallel Workload",
	effects:  nil,
	passes: map[string]domainPass{
		"bitwidth-alloc": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			md, record, err := quant.Lower(v)
			if err != nil || len(record) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"quant-error-bound": {class: Check, run: eachTarget(func(t quant.Target, p quant.Plan, e int64) (any, error) {
			return map[string]any{"error": uint64(e), "tolerance": uint64(t.Tolerance)}, nil
		})},
		"overflow-freedom-verify": {class: Check, run: eachTarget(func(t quant.Target, p quant.Plan, _ int64) (any, error) {
			accs, err := t.CheckOverflow(p)
			return map[string]any{"accumulators": accs, "bits": uint64(t.Accumulator)}, err
		})},
		"classification-preserve-check": {class: Check, run: eachTarget(func(t quant.Target, p quant.Plan, _ int64) (any, error) {
			return map[string]any{"samples": uint64(len(t.Samples))}, t.CheckClassification(p)
		})},
		"certified-robust-quant": {class: Check, run: eachTarget(func(t quant.Target, p quant.Plan, _ int64) (any, error) {
			boxes, err := t.CheckRobust(p)
			return map[string]any{"radius": uint64(t.Radius), "boxes": uint64(boxes)}, err
		})},
		"hw-quant-select": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			ts, err := quant.Targets(v)
			if err != nil || len(ts) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, t := range ts {
				cands, chosen, err := t.Uniform()
				if err != nil {
					return domainOutcome{}, true, err
				}
				cands["uniform"] = uint64(chosen)
				out[t.Decl.Name] = cands
			}
			return domainOutcome{artifact: out, fields: out}, true, nil
		}},
		"qnn-verifier-lower": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			lp, err := qnnMILP(v)
			if err != nil || lp == nil {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: map[string]any{"qnn-milp": string(lp)}}, true, nil
		}},
		"precision-cps-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			cs, err := quant.Controllers(v)
			if err != nil || len(cs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := map[string]any{}
			for _, c := range cs {
				worst, err := c.CheckControl()
				if err != nil {
					return domainOutcome{}, true, err
				}
				out[c.Decl.Name] = map[string]any{"gain": c.QuantizedGain(), "worst_next": uint64(worst)}
			}
			return domainOutcome{artifact: out}, true, nil
		}},
		"stage-partition": {class: Report, run: eachPlan(func(p parallel.Plan, st [][]parallel.Layer, _ parallel.Placement) (map[string]any, error) {
			_, cost, err := p.Partition()
			return map[string]any{"stages": stageNames(st), "bottleneck_flops": cost}, err
		})},
		"device-place": {class: Report, run: eachPlan(func(p parallel.Plan, _ [][]parallel.Layer, pl parallel.Placement) (map[string]any, error) {
			return map[string]any{"devices": pl.Devices, "transfer_us": pl.Cost}, nil
		})},
		"microbatch-schedule": {class: Report, run: eachPlan(func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (map[string]any, error) {
			steps, span, err := p.Schedule(st, pl, false)
			return map[string]any{"steps": uint64(len(steps)), "makespan_us": span}, err
		})},
		"comm-overlap": {class: Report, run: eachPlan(func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (map[string]any, error) {
			_, serial, err := p.Schedule(st, pl, false)
			if err != nil {
				return nil, err
			}
			_, overlapped, err := p.Schedule(st, pl, true)
			if err != nil {
				return nil, err
			}
			if overlapped > serial {
				return nil, fmt.Errorf("parallel: %s: overlap lengthens the schedule", p.Decl)
			}
			return map[string]any{"serial_us": serial, "overlapped_us": overlapped}, nil
		})},
		"reshard-lower": {class: Report, run: eachPlan(func(p parallel.Plan, _ [][]parallel.Layer, _ parallel.Placement) (map[string]any, error) {
			cs, err := p.Reshard()
			out := make([]any, len(cs))
			for i, c := range cs {
				out[i] = map[string]any{"tensor": c.Tensor, "from": c.From, "to": c.To, "collective": c.Op}
			}
			return map[string]any{"collectives": out}, err
		})},
		"recompute-place": {class: Report, run: eachPlan(func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (map[string]any, error) {
			r, err := p.Recompute(st, pl)
			return map[string]any{"recomputed": r}, err
		})},
		"bubble-bound": {class: Check, run: eachPlanCheck(func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (any, error) {
			measured, bound, err := p.Bubble(st, pl)
			return map[string]any{"bubble_ppm": measured, "lower_bound_ppm": bound}, err
		})},
		"parallel-plan-verify": {class: Check, run: eachPlanCheck(func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (any, error) {
			steps, _, err := p.Schedule(st, pl, true)
			if err != nil {
				return nil, err
			}
			if _, err := p.Reshard(); err != nil {
				return nil, err
			}
			return map[string]any{"steps": uint64(len(steps))}, p.Validate(st, pl, steps)
		})},
	},
	emitters: map[string]domainEmitter{"qnn-milp": func(v *domains.View) ([]byte, error) {
		lp, err := qnnMILP(v)
		if err == nil && lp == nil {
			err = fmt.Errorf("--emit qnn-milp needs a std::nn Quantization target with samples")
		}
		return lp, err
	}},
}

// qnnMILP is the validated MILP of the module's quantization targets, or
// nil without one.
func qnnMILP(v *domains.View) ([]byte, error) {
	ts, err := quant.Targets(v)
	if err != nil || len(ts) == 0 {
		return nil, err
	}
	var out []byte
	for _, t := range ts {
		p, _, err := t.Allocate()
		if err != nil {
			return nil, err
		}
		lp, _, err := t.MILP(p)
		if err != nil {
			return nil, err
		}
		if err := quant.ValidateLP(lp); err != nil {
			return nil, err
		}
		out = append(out, lp...)
	}
	return out, nil
}

// eachTarget runs fn on every Quantization target with its allocation
// and error bound; a target without an allocation within its tolerance
// is rejected.
func eachTarget(fn func(quant.Target, quant.Plan, int64) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ts, err := quant.Targets(v)
		if err != nil || len(ts) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := map[string]any{}
		for _, t := range ts {
			p, e, err := t.Allocate()
			if err != nil {
				return domainOutcome{}, true, err
			}
			r, err := fn(t, p, e)
			if err != nil {
				return domainOutcome{}, true, err
			}
			out[t.Decl.Name] = r
		}
		return domainOutcome{artifact: out}, true, nil
	}
}

func planned(v *domains.View, fn func(parallel.Plan, [][]parallel.Layer, parallel.Placement) (any, error)) (map[string]any, bool, error) {
	ps, err := parallel.Extract(v)
	if err != nil || len(ps) == 0 {
		return nil, err != nil, err
	}
	out := map[string]any{}
	for _, p := range ps {
		stages, _, err := p.Partition()
		if err != nil {
			return nil, true, p.Fail(err)
		}
		place, err := p.Place(stages)
		if err != nil {
			return nil, true, p.Fail(err)
		}
		r, err := fn(p, stages, place)
		if err != nil {
			return nil, true, p.Fail(err)
		}
		out[p.Decl] = r
	}
	return out, true, nil
}

func eachPlan(fn func(parallel.Plan, [][]parallel.Layer, parallel.Placement) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := planned(v, func(p parallel.Plan, st [][]parallel.Layer, pl parallel.Placement) (any, error) { return fn(p, st, pl) })
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		return domainOutcome{artifact: out, fields: out}, true, nil
	}
}

func eachPlanCheck(fn func(parallel.Plan, [][]parallel.Layer, parallel.Placement) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := planned(v, fn)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		return domainOutcome{artifact: out}, true, nil
	}
}

func stageNames(stages [][]parallel.Layer) [][]string {
	out := make([][]string, len(stages))
	for i, st := range stages {
		for _, l := range st {
			out[i] = append(out[i], l.Name)
		}
	}
	return out
}
