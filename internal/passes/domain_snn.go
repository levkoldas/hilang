package passes

import (
	"encoding/json"
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/snn"
)

// The SNN passes read the std::snn network a program declares with
// `Neural.spiking` (§41.2).
var snnDomain = domainTable{
	location: "internal/domains/snn",
	effects:  []string{"Neural"},
	passes: map[string]domainPass{
		"snn-topology-typecheck":    {class: Check, run: eachNetwork(func(g snn.Network) (any, error) { return counts(g), g.CheckTopology() })},
		"neuron-dynamics-typecheck": {class: Check, run: eachNetwork(func(g snn.Network) (any, error) { return counts(g), g.CheckDynamics() })},
		"crossbar-fit":              {class: Check, run: eachNetwork(crossbarFit)},
		"snn-ir-build":              {class: Artifact, run: artifactOf(snnIRs)},
		"neuromorphic-lower":        {class: Artifact, run: artifactOf(coreConfigs)},
		"core-map":                  {class: Report, run: snnReport(coreMap)},
		"spike-route":               {class: Report, run: snnReport(spikeRoute)},
		"maxplus-timing":            {class: Report, run: snnReport(maxplusTiming)},
	},
	emitters: map[string]domainEmitter{
		"snn-ir": emitJSON(snnIRs),
		"neuro":  emitJSON(coreConfigs),
	},
}

func counts(g snn.Network) map[string]any {
	return map[string]any{"neurons": uint64(len(g.Neurons)), "synapses": uint64(len(g.Synapses))}
}

func eachNetwork(fn func(snn.Network) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := snn.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// snnReport records a mapping report per network in the manifest.
func snnReport(fn func(snn.Network) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := snn.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		fields := map[string]any{}
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
			fields[g.Decl] = r
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}
}

func coreMap(g snn.Network) (map[string]any, error) {
	core, loads, err := g.MapCores(snn.DefaultCore)
	if err != nil {
		return nil, err
	}
	ls := make([]any, len(loads))
	for i, l := range loads {
		ls[i] = uints(l[:])
	}
	return map[string]any{"core": uints(core), "loads": ls}, nil
}

func spikeRoute(g snn.Network) (map[string]any, error) {
	core, _, err := g.MapCores(snn.DefaultCore)
	if err != nil {
		return nil, err
	}
	hops, worst := g.RouteSpikes(core)
	return map[string]any{"hops": uint64(hops), "bandwidth": uint64(worst)}, nil
}

func maxplusTiming(g snn.Network) (map[string]any, error) {
	latency, mean := g.Timing()
	return map[string]any{"latency": uint64(latency), "cycle_mean_milli": uint64(mean * 1000)}, nil
}

func crossbarFit(g snn.Network) (any, error) {
	core, _, err := g.MapCores(snn.DefaultCore)
	if err != nil {
		return nil, err
	}
	axons, pruned, err := g.FitCrossbars(snn.DefaultCore, core)
	if err != nil {
		return nil, err
	}
	return map[string]any{"axons": uints(axons), "pruned": uint64(pruned)}, nil
}

// snnIRs builds every network's IR; each is read back (snn.ReadIR) and
// must fire like the network it came from.
func snnIRs(v *domains.View) ([]any, error) {
	gs, err := snn.Extract(v)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, g := range gs {
		if err := g.CheckDynamics(); err != nil {
			return nil, err
		}
		ir, err := g.BuildIR()
		if err != nil {
			return nil, err
		}
		data, err := json.Marshal(ir)
		if err != nil {
			return nil, err
		}
		back, err := snn.ReadIR(data)
		if err != nil {
			return nil, err
		}
		if err := g.SameSpikes(back); err != nil {
			return nil, fmt.Errorf("snn-ir: %w", err)
		}
		out = append(out, ir)
	}
	return out, nil
}

// coreConfigs maps every network onto Loihi-like cores; each
// configuration is read back (snn.ReadConfig) and must fire like the
// network.
func coreConfigs(v *domains.View) ([]any, error) {
	gs, err := snn.Extract(v)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, g := range gs {
		if err := g.CheckDynamics(); err != nil {
			return nil, err
		}
		core, _, err := g.MapCores(snn.DefaultCore)
		if err != nil {
			return nil, err
		}
		if _, _, err := g.FitCrossbars(snn.DefaultCore, core); err != nil {
			return nil, err
		}
		cfg, err := g.Lower(core)
		if err != nil {
			return nil, err
		}
		data, err := json.Marshal(cfg)
		if err != nil {
			return nil, err
		}
		back, err := snn.ReadConfig(data)
		if err != nil {
			return nil, err
		}
		if err := g.SameSpikes(back); err != nil {
			return nil, fmt.Errorf("neuromorphic-lower: %w", err)
		}
		out = append(out, cfg)
	}
	return out, nil
}
