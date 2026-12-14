package passes

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/edge"
	"hilang/internal/domains/norms"
	"hilang/internal/ir"
)

func institutionDecl(in norms.Institution) string { return in.Decl }
func edgeDecl(g edge.Program) string              { return g.Decl }

// institutions keeps the declarations that establish an institution.
func institutions(v *domains.View) ([]norms.Institution, error) {
	is, err := norms.Extract(v)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(is, func(in norms.Institution) bool { return in.Span == (ir.Span{}) }), nil
}

// placements keeps the programs with a type-checked topology and
// services.
func placements(v *domains.View) ([]edge.Program, error) {
	gs, err := edge.Extract(v)
	if err != nil {
		return nil, err
	}
	gs = slices.DeleteFunc(gs, func(g edge.Program) bool { return len(g.Nodes) == 0 })
	for _, g := range gs {
		if err := g.CheckTopology(); err != nil {
			return nil, err
		}
	}
	return gs, nil
}

// placed is a program's placement, validated: the energy-optimal one or
// the first in device → fog → cloud preference.
func placed(g edge.Program, minimize bool) (map[string]string, int64, error) {
	place, e, err := g.Place(minimize)
	if err != nil {
		return nil, 0, err
	}
	if err := g.Feasible(place); err != nil {
		return nil, 0, domains.Diagnostic(edge.DiagCode, g.Span, "%s: the placement is infeasible: %v", g.Decl, err)
	}
	return place, e, nil
}

// placementText writes one `service node tier` line per service, after a
// header naming the program.
func placementText(what string, g edge.Program, place map[string]string, extra func(service string) string) []byte {
	var b strings.Builder
	fmt.Fprintf(&b, "# %s of %s\n", what, g.Decl)
	for _, t := range g.Tasks {
		fmt.Fprintf(&b, "%s %s%s\n", t.Name, place[t.Name], extra(t.Name))
	}
	return []byte(b.String())
}

// edgeEmitter writes an --emit artifact of the one placement program.
func edgeEmitter(emit string, write func(edge.Program) ([]byte, error)) domainEmitter {
	return func(v *domains.View) ([]byte, error) {
		gs, err := placements(v)
		if err != nil {
			return nil, err
		}
		if err := single(emit, "std::edge topology", len(gs)); err != nil {
			return nil, err
		}
		return write(gs[0])
	}
}

func edgePlacementText(g edge.Program) ([]byte, error) {
	place, _, err := placed(g, false)
	if err != nil {
		return nil, err
	}
	tiers := g.Tiers(place)
	return placementText("placement", g, place, func(s string) string {
		for tier, ss := range tiers {
			if slices.Contains(ss, s) {
				return " " + tier
			}
		}
		return ""
	}), nil
}

func energyPlacementText(g edge.Program) ([]byte, error) {
	place, e, err := placed(g, true)
	if err != nil {
		return nil, err
	}
	out := placementText("energy-optimal placement", g, place, func(string) string { return "" })
	return append(out, fmt.Sprintf("# energy %d\n", e)...), nil
}

func failoverText(g edge.Program) ([]byte, error) {
	place, _, err := placed(g, false)
	if err != nil {
		return nil, err
	}
	standby, bound, err := g.Failover(place)
	if err != nil {
		return nil, err
	}
	return placementText("failover plan", g, place, func(s string) string {
		if n, ok := standby[s]; ok {
			return fmt.Sprintf(" standby %s within %d us", n, bound[s])
		}
		return ""
	}), nil
}

// The institution (§29.3 norms) and placement (§29.3 edge) passes read
// the std::norms Institutional and std::edge Edge operations.
var normsDomain = domainTable{
	location: "internal/domains/norms",
	effects:  []string{"Institutional", "Edge"},
	passes: map[string]domainPass{
		"deontic-consistency": {class: Check, run: eachOf(institutions, institutionDecl, func(_ *domains.View, in norms.Institution) (any, error) {
			n, err := in.CheckConsistency()
			return map[string]any{"norms": uint64(n)}, err
		})},
		"role-mission-check": {class: Check, run: eachOf(institutions, institutionDecl, func(_ *domains.View, in norms.Institution) (any, error) {
			return in.CheckMissions()
		})},
		"obligation-liveness": {class: Check, run: eachOf(institutions, institutionDecl, func(_ *domains.View, in norms.Institution) (any, error) {
			return in.CheckLiveness()
		})},
		"norm-conflict-check": {class: Check, run: eachOf(institutions, institutionDecl, func(_ *domains.View, in norms.Institution) (any, error) {
			resolved, err := in.CheckConflicts()
			return map[string]any{"resolved": resolved}, err
		})},
		"sanction-lower": {class: Transform, run: spliceOf(institutions, institutionDecl, func(_ *domains.View, in norms.Institution) (string, ir.Span, any, error) {
			if _, err := in.CheckConsistency(); err != nil {
				return "", ir.Span{}, nil, err
			}
			src, _ := in.SanctionSource()
			return src, in.Span, map[string]any{"sanctions": uint64(len(in.Sanctions))}, nil
		})},
		"topology-typecheck": {class: Check, run: eachOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			return map[string]any{"nodes": uint64(len(g.Nodes)), "links": uint64(len(g.Links) / 2)}, nil
		})},
		"qos-solve": {class: Report, run: reportOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			place, _, err := placed(g, false)
			if err != nil {
				return nil, err
			}
			lat, err := g.Latencies(place)
			return map[string]any{"placement": place, "latency_us": lat}, err
		})},
		"edge-place": {class: Artifact, run: eachOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			place, _, err := placed(g, false)
			if err != nil {
				return nil, err
			}
			return g.Tiers(place), nil
		})},
		"failover-plan": {class: Artifact, run: eachOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			place, _, err := placed(g, false)
			if err != nil {
				return nil, err
			}
			standby, bound, err := g.Failover(place)
			return map[string]any{"standby": standby, "failover_us": bound}, err
		})},
		"shadow-replica-check": {class: Check, run: eachOf(edgeReplicated, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			return g.CheckReplicas()
		})},
		"energy-place": {class: Artifact, run: eachOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			place, e, err := placed(g, true)
			return map[string]any{"placement": place, "energy": e}, err
		})},
		"placement-verify": {class: Check, run: eachOf(placements, edgeDecl, func(_ *domains.View, g edge.Program) (any, error) {
			place, _, err := placed(g, true)
			if err != nil {
				return nil, err
			}
			return g.Latencies(place)
		})},
	},
	emitters: map[string]domainEmitter{
		"edge-placement":   edgeEmitter("edge-placement", edgePlacementText),
		"energy-placement": edgeEmitter("energy-placement", energyPlacementText),
		"failover-plan":    edgeEmitter("failover-plan", failoverText),
	},
}

// edgeReplicated keeps the programs with a replication history.
func edgeReplicated(v *domains.View) ([]edge.Program, error) {
	gs, err := edge.Extract(v)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(gs, func(g edge.Program) bool { return len(g.History) == 0 }), nil
}
