package passes

import (
	"fmt"
	"math"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/ams"
)

// milli renders a real as integer thousandths: artifacts stay integral so
// CORE decoders and hashes never see floating-point encodings.
func milli(x float64) int64 { return int64(math.Round(x * 1000)) }

// The AMS passes read the std::analog Hybrid model a program declares
// with `Analog.hybrid` (§42.2).
var amsDomain = domainTable{
	location: "internal/domains/ams",
	effects:  []string{"Analog"},
	passes: map[string]domainPass{
		"hybrid-type-check": {class: Check, run: eachModel(func(m ams.Model) (any, error) {
			return map[string]any{"modes": uint64(len(m.Modes)), "transitions": uint64(len(m.Transitions))}, m.CheckTypes()
		})},
		"zero-crossing-verify": {class: Check, run: eachModel(zeroCrossings)},
		"ode-refine-check": {class: Check, run: eachModel(func(m ams.Model) (any, error) {
			lo, hi := m.Range()
			return map[string]any{"range_milli": []int64{milli(lo), milli(hi)}}, m.CheckRefinements()
		})},
		"clock-domain-verify": {class: Check, run: eachModel(func(m ams.Model) (any, error) {
			return map[string]any{"crossings": uint64(len(m.Crossings))}, m.CheckClockDomains()
		})},
		"ams-semantic-check": {class: Check, run: eachModel(func(m ams.Model) (any, error) {
			return map[string]any{"rate_milli": milli(m.A / 1000), "offset_milli": milli(m.B / 1000)}, m.CheckSemantics()
		})},
		"reachability-verify": {class: Check, run: eachModel(func(m ams.Model) (any, error) {
			return map[string]any{"unsafe_sets": uint64(len(m.Unsafe))}, m.VerifyReachability()
		})},
		"hybrid-codegen":      {class: Transform, run: hybridCodegen},
		"analog-approx-lower": {class: Artifact, run: artifactOf(lowerableAnalog)},
	},
	emitters: map[string]domainEmitter{"analog": emitAnalog},
}

func eachModel(fn func(ams.Model) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ms, err := ams.Extract(v)
		if err != nil || len(ms) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ms))
		for _, m := range ms {
			r, err := fn(m)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": m.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// zeroCrossings proves every transition's event is detected: its
// threshold is crossed on the horizon (at the reported time). The
// detector reads the state alone, so it is side-effect free.
func zeroCrossings(m ams.Model) (any, error) {
	times := m.CrossingTimes()
	out := make([]int64, len(times))
	for i, t := range times {
		if t < 0 {
			tr := m.Transitions[i]
			return nil, domains.Diagnostic(ams.DiagCode, tr.Span, "%s: x never crosses %g on the horizon: transition %d→%d is never taken", m.Decl, tr.Threshold, tr.From, tr.To)
		}
		out[i] = milli(t)
	}
	return map[string]any{"crossing_milli": out}, nil
}

// hybridCodegen adds each model's verified RK4 step function to the
// module (ams.Model.GenerateSimulation): the function is run through the
// CORE evaluator to choose the step size, and the kernel re-admits the
// module.
func hybridCodegen(v *domains.View) (domainOutcome, bool, error) {
	ms, err := ams.Extract(v)
	if err != nil || len(ms) == 0 {
		return domainOutcome{}, err != nil, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, 0, len(ms))
	for _, m := range ms {
		sim, err := m.GenerateSimulation(func(d core.Decl, x, h int64) (int64, bool) {
			return evalWith(v.Data, d, x, h)
		})
		if err != nil {
			return domainOutcome{}, true, err
		}
		if slices.ContainsFunc(out.Decls, func(d core.Decl) bool { return d.Name == sim.Step.Name }) {
			return domainOutcome{}, true, domains.Diagnostic(ams.DiagCode, m.Span, "%s: the simulation step %s would redefine a declaration", m.Decl, sim.Step.Name)
		}
		out.Decls = append(out.Decls, sim.Step)
		record = append(record, map[string]any{"decl": m.Decl, "result": map[string]any{
			"function": sim.Step.Name, "step_milli": sim.H, "steps": sim.Steps, "samples_q20": sim.Samples,
			"max_error_ppm": int64(math.Round(sim.MaxError * 1e6)),
		}})
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}

// evalWith evaluates d applied to two Int arguments in the module md
// extended with d.
func evalWith(md *core.ModuleData, d core.Decl, a, b int64) (int64, bool) {
	ext := *md
	ext.Decls = append(slices.Clone(md.Decls), d)
	lit := func(n int64) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Type: &core.Term{Kind: core.KCon, Name: "Int"}}
	}
	call := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: d.Name}, lit(a), lit(b)}}
	r, ok := domains.Load(&ext).Eval(call)
	return r.Int, ok && r.Kind == domains.VInt
}

// analogConfig is the analog accelerator configuration of a model: the
// integrator's gain and offset, the converters' full scale and the
// quantization error they introduce.
type analogConfig struct {
	Decl      string `json:"decl"`
	GainMilli int64  `json:"gain_milli"`   // a/1000 per time unit, in thousandths
	BiasMilli int64  `json:"offset_milli"` // b/1000, in thousandths
	Initial   int64  `json:"initial_milli"`
	FullScale int64  `json:"full_scale_milli"`
	Bits      int    `json:"converter_bits"` // magnitude bits, plus a sign

	ErrorPPM int64 `json:"error_ppm"`
}

// analogConfigs lowers every approximable model onto an 8-bit analog
// integrator: one whose tolerance the converter's quantization error
// meets. Each configuration is validated by quantizing the exact
// trajectory to its converter and comparing with the tolerance. A model
// with a tighter budget is not approximable at that precision and stays
// digital (hybrid-codegen's code); unlowered holds why, per model.
func analogConfigs(v *domains.View) (configs []any, unlowered []error, err error) {
	ms, err := ams.Extract(v)
	if err != nil {
		return nil, nil, err
	}
	for _, m := range ms {
		if err := m.CheckSemantics(); err != nil {
			return nil, nil, err
		}
		l, err := m.LowerAnalog()
		if err != nil {
			unlowered = append(unlowered, err)
			continue
		}
		cfg := analogConfig{Decl: m.Decl, GainMilli: int64(m.A), BiasMilli: int64(m.B), Initial: milli(m.Initial),
			FullScale: milli(l.FullScale), Bits: 8, ErrorPPM: int64(math.Ceil(l.ErrorPPM))}
		if err := checkAnalog(m, cfg); err != nil {
			return nil, nil, err
		}
		configs = append(configs, cfg)
	}
	return configs, unlowered, nil
}

// lowerableAnalog is the analog-approx-lower artifact: the configurations
// of the approximable models.
func lowerableAnalog(v *domains.View) ([]any, error) {
	configs, _, err := analogConfigs(v)
	return configs, err
}

// emitAnalog writes the --emit analog artifact; a module none of whose
// models is approximable is an error naming why the first is not.
func emitAnalog(v *domains.View) ([]byte, error) {
	configs, unlowered, err := analogConfigs(v)
	if err != nil {
		return nil, err
	}
	if len(configs) == 0 && len(unlowered) > 0 {
		return nil, unlowered[0]
	}
	return emitJSON(func(*domains.View) ([]any, error) { return configs, nil })(v)
}

// checkAnalog quantizes the trajectory to the configuration's converter
// at 256 points and bounds the error by the configured error and the
// model's tolerance.
func checkAnalog(m ams.Model, cfg analogConfig) error {
	full := float64(cfg.FullScale) / 1000
	if full == 0 {
		return nil
	}
	// Sign and magnitude: the magnitude's LSB is full scale / 2^bits.
	lsb := full / float64(int(1)<<cfg.Bits)
	worst := 0.0
	for i := range 257 {
		x := m.At(m.Horizon * float64(i) / 256)
		q := math.Round(x/lsb) * lsb
		worst = math.Max(worst, math.Abs(q-x))
	}
	rel := worst / full
	if rel*1e6 > float64(cfg.ErrorPPM)+1 || rel > m.Tolerance {
		return fmt.Errorf("analog: %s: quantization error %.0f ppm exceeds the configured %d ppm or the tolerance", m.Decl, rel*1e6, cfg.ErrorPPM)
	}
	return nil
}
