// Package tier implements the memory-tiering passes of §26.4: placement
// of objects across DRAM/CXL/NVM tiers, phase-wise migration at safe
// points, latency and migration grades, and budget checks.
//
// The trace of `Tier` operations:
//
//	tier("name", latency_ns, capacity_mb, migrate_ns_per_mb)
//	object("o", size_mb)
//	access("phase", "o", count)        accesses in a program phase (phases in order)
//	borrowed("o", "phase")             o is borrowed at the start of phase: no migration there
//	budget(latency_us, migration_us)
package tier

import (
	"fmt"
	"sort"

	"hilang/internal/domains"
	"hilang/internal/ir"
)

type Tier struct {
	Name                  string
	Latency, Capacity, MB int64
}

type Program struct {
	Decl     string
	Span     ir.Span
	Tiers    []Tier
	Sizes    map[string]int64
	Objects  []string
	Phases   []string
	Access   map[string]map[string]int64 // phase → object → count
	Borrowed map[[2]string]bool
	Budget   [2]int64
}

// DiagCode is the diagnostic code of the tier passes.
const DiagCode = "domain-tier"

func (g Program) fail(format string, args ...any) error {
	return domains.Diagnostic(DiagCode, g.Span, "%s: %s", g.Decl, fmt.Sprintf(format, args...))
}

func Extract(p *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range p.Traces {
		g := Program{Decl: t.Decl, Sizes: map[string]int64{}, Access: map[string]map[string]int64{}, Borrowed: map[[2]string]bool{}}
		active := false
		var span ir.Span
		for _, ev := range t.Events {
			if ev.Effect != "Tier" {
				continue
			}
			var s []string
			var n []int64
			for _, a := range ev.Values {
				switch a.Kind {
				case domains.VStr:
					s = append(s, a.Str)
				case domains.VInt, domains.VNat:
					n = append(n, a.Int)
				default:
					return nil, domains.Diagnostic(DiagCode, a.Span, "%s: %s takes names and integer constants, not %s", t.Decl, ev.Op, a)
				}
			}
			shape := map[string][2]int{"tier": {1, 3}, "object": {1, 1}, "access": {2, 1}, "borrowed": {2, 0}, "budget": {0, 2}}
			want, ok := shape[ev.Op]
			if !ok {
				continue
			}
			if len(s) != want[0] || len(n) != want[1] {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %d names and %d integers", t.Decl, ev.Op, want[0], want[1])
			}
			switch ev.Op {
			case "tier":
				g.Tiers = append(g.Tiers, Tier{s[0], n[0], n[1], n[2]})
			case "object":
				g.Sizes[s[0]] = n[0]
				g.Objects = append(g.Objects, s[0])
			case "access":
				if g.Access[s[0]] == nil {
					g.Access[s[0]] = map[string]int64{}
					g.Phases = append(g.Phases, s[0])
				}
				g.Access[s[0]][s[1]] += n[0]
			case "borrowed":
				g.Borrowed[[2]string{s[0], s[1]}] = true
			case "budget":
				g.Budget = [2]int64{n[0], n[1]}
			}
			if !active {
				span = ev.Span
			}
			active = true
		}
		if active {
			g.Span = span
			out = append(out, g)
		}
	}
	return out, nil
}

// Check validates the declaration.
func (g Program) Check() error {
	if len(g.Tiers) == 0 {
		return g.fail("no tiers")
	}
	for _, ph := range g.Phases {
		for o := range g.Access[ph] {
			if _, ok := g.Sizes[o]; !ok {
				return g.fail("access to undeclared object %s", o)
			}
		}
	}
	if len(g.Objects) > 14 {
		return g.fail("exact placement limited to 14 objects")
	}
	return nil
}

// place solves one phase exactly: minimize Σ accesses·latency subject to
// tier capacities, by branch and bound over objects in decreasing access
// density with the fractional bound (every remaining object on the
// fastest tier) — a generalized-assignment search, exponential in the
// worst case but tight on these sizes. initial, if non-nil, adds the
// migration cost of moving away from it.
func (g Program) place(acc map[string]int64, initial, pinned map[string]string) (map[string]string, int64, error) {
	objs := append([]string(nil), g.Objects...)
	sort.SliceStable(objs, func(i, j int) bool {
		return acc[objs[i]]*g.Sizes[objs[j]] > acc[objs[j]]*g.Sizes[objs[i]]
	})
	fastest := g.Tiers[0].Latency
	for _, t := range g.Tiers {
		fastest = min(fastest, t.Latency)
	}
	suffix := make([]int64, len(objs)+1)
	for i := len(objs) - 1; i >= 0; i-- {
		suffix[i] = suffix[i+1] + acc[objs[i]]*fastest
	}
	used := map[string]int64{}
	cur := map[string]string{}
	var best map[string]string
	bestCost := int64(-1)
	var rec func(i int, cost int64)
	rec = func(i int, cost int64) {
		if bestCost >= 0 && cost+suffix[i] >= bestCost {
			return
		}
		if i == len(objs) {
			best, bestCost = map[string]string{}, cost
			for k, v := range cur {
				best[k] = v
			}
			return
		}
		o := objs[i]
		pin := pinned[o]
		for _, t := range g.Tiers {
			if pin != "" && t.Name != pin {
				continue
			}
			if used[t.Name]+g.Sizes[o] > t.Capacity {
				continue
			}
			c := cost + acc[o]*t.Latency
			if initial != nil && initial[o] != "" && initial[o] != t.Name {
				c += g.migrate(o, initial[o], t.Name)
			}
			used[t.Name] += g.Sizes[o]
			cur[o] = t.Name
			rec(i+1, c)
			used[t.Name] -= g.Sizes[o]
			delete(cur, o)
		}
	}
	rec(0, 0)
	if best == nil {
		return nil, 0, g.fail("objects do not fit the tiers")
	}
	return best, bestCost, nil
}

func (g Program) tier(name string) Tier {
	for _, t := range g.Tiers {
		if t.Name == name {
			return t
		}
	}
	return Tier{}
}

// migrate is the cost (ns) to move o: size times the slower tier's rate.
func (g Program) migrate(o, from, to string) int64 {
	return g.Sizes[o] * max(g.tier(from).MB, g.tier(to).MB)
}

// Place chooses a single placement for the whole run from total accesses
// ("tier-place").
func (g Program) Place() (map[string]string, int64, error) {
	total := map[string]int64{}
	for _, ph := range g.Phases {
		for o, c := range g.Access[ph] {
			total[o] += c
		}
	}
	return g.place(total, nil, nil)
}

// Step is a migration between phases.
type Step struct {
	Before, Object, From, To string
}

// Plan computes a per-phase placement that accounts for migration cost
// and inserts migrations only at safe points ("tier-migrate"): before a
// phase, an object may move unless it is borrowed then (its linear token
// is lent out), in which case it stays put for that phase.
func (g Program) Plan() ([]map[string]string, []Step, int64, int64, error) {
	var placements []map[string]string
	var steps []Step
	var latency, migration int64
	var prev map[string]string
	for _, ph := range g.Phases {
		var pinned map[string]string
		if prev != nil {
			for _, o := range g.Objects {
				if g.Borrowed[[2]string{o, ph}] {
					if pinned == nil {
						pinned = map[string]string{}
					}
					pinned[o] = prev[o]
				}
			}
		}
		pl, _, err := g.place(g.Access[ph], prev, pinned)
		if err != nil {
			if len(pinned) > 0 {
				return nil, nil, 0, 0, g.fail("pinning borrowed objects leaves no feasible placement before %s", ph)
			}
			return nil, nil, 0, 0, err
		}
		if prev != nil {
			for _, o := range g.Objects {
				if pl[o] != prev[o] {
					steps = append(steps, Step{ph, o, prev[o], pl[o]})
					migration += g.migrate(o, prev[o], pl[o])
				}
			}
		}
		for o, c := range g.Access[ph] {
			latency += c * g.tier(pl[o]).Latency
		}
		placements = append(placements, pl)
		prev = pl
	}
	return placements, steps, latency, migration, nil
}

// Grade reports TierLatency and MigrationCost bounds in µs ("tier-
// grade") for the migrating plan and the static placement.
func (g Program) Grade() (map[string]int64, error) {
	_, _, lat, mig, err := g.Plan()
	if err != nil {
		return nil, err
	}
	_, static, err := g.Place()
	if err != nil {
		return nil, err
	}
	return map[string]int64{"latency_us": lat / 1000, "migration_us": mig / 1000, "static_latency_us": static / 1000}, nil
}

// CheckBudget rejects plans exceeding the latency or migration budget
// ("tier-budget-check").
func (g Program) CheckBudget() (map[string]int64, error) {
	gr, err := g.Grade()
	if err != nil {
		return nil, err
	}
	if g.Budget[0] > 0 && gr["latency_us"] > g.Budget[0] {
		return gr, g.fail("latency %dµs exceeds the budget %dµs", gr["latency_us"], g.Budget[0])
	}
	if g.Budget[1] > 0 && gr["migration_us"] > g.Budget[1] {
		return gr, g.fail("migration %dµs exceeds the budget %dµs", gr["migration_us"], g.Budget[1])
	}
	return gr, nil
}
