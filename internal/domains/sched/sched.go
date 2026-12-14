// Package sched implements the energy-aware phase scheduling passes of
// §30.4: phase extraction from the data flow of a pipeline function, an
// exact energy-minimal schedule under a latency SLO on heterogeneous
// cores, SLO budgets and auditable energy grades.
//
// A pipeline is a function marked `@[slo(µs)]`; the phases are the calls
// of functions marked `@[phase(kilocycles)]` in its body, and a phase
// depends on the phases whose results reach its arguments through the
// body's let bindings. The cores and measured samples are the program's
// std::energy Platform constant.
package sched

import (
	"fmt"
	"slices"
	"sort"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the scheduling passes.
const DiagCode = "domain-sched"

type Phase struct {
	Name    string
	KCycles int64
	Deps    []string
	Span    ir.Span // the call
}

type Core struct {
	Name    string
	MHz, MW int64
}

type Program struct {
	Decl    string
	Span    ir.Span
	Phases  []Phase
	Cores   []Core
	SLO     int64
	Samples map[[2]string]int64
}

// attrInt reads the one integer argument of attribute name of d.
func attrInt(d *core.Decl, name string) (int64, bool, error) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) != name {
			continue
		}
		args := domains.AttributeArgs(a)
		if len(args) != 1 {
			return 0, true, domains.Diagnostic(DiagCode, d.Span, "%s: @[%s] takes one integer", d.Name, name)
		}
		n, err := strconv.ParseInt(args[0], 10, 64)
		if err != nil || n <= 0 {
			return 0, true, domains.Diagnostic(DiagCode, d.Span, "%s: @[%s(%s)] is not a positive integer", d.Name, name, args[0])
		}
		return n, true, nil
	}
	return 0, false, nil
}

// platform reads the module's one std::energy Platform constant.
func platform(v *domains.View) ([]Core, map[[2]string]int64, error) {
	gs := typed.Globals(v, "std::energy::Platform")
	if len(gs) != 1 {
		return nil, nil, fmt.Errorf("a pipeline needs exactly one std::energy Platform constant, the module has %d", len(gs))
	}
	g := gs[0]
	r := typed.Reader{V: v, Code: DiagCode}
	if !g.Constant {
		return nil, nil, domains.Diagnostic(DiagCode, g.Decl.Span, "platform %s is not a constant", g.Decl.Name)
	}
	cv, err := r.Field(g.Value, "cores", g.Decl.Span)
	if err != nil {
		return nil, nil, err
	}
	cs, err := r.List(cv, g.Decl.Span, "cores")
	if err != nil {
		return nil, nil, err
	}
	var cores []Core
	for _, c := range cs {
		var k Core
		if k.Name, err = r.StrField(c, "name", g.Decl.Span); err != nil {
			return nil, nil, err
		}
		if k.MHz, err = r.IntField(c, "mhz", g.Decl.Span); err != nil {
			return nil, nil, err
		}
		if k.MW, err = r.IntField(c, "milliwatts", g.Decl.Span); err != nil {
			return nil, nil, err
		}
		if k.MHz <= 0 {
			return nil, nil, domains.Diagnostic(DiagCode, g.Decl.Span, "core %s has no clock", k.Name)
		}
		cores = append(cores, k)
	}
	sv, err := r.Field(g.Value, "samples", g.Decl.Span)
	if err != nil {
		return nil, nil, err
	}
	ss, err := r.List(sv, g.Decl.Span, "samples")
	if err != nil {
		return nil, nil, err
	}
	samples := map[[2]string]int64{}
	for _, s := range ss {
		p, err := r.StrField(s, "phase", g.Decl.Span)
		if err != nil {
			return nil, nil, err
		}
		c, err := r.StrField(s, "core", g.Decl.Span)
		if err != nil {
			return nil, nil, err
		}
		if samples[[2]string{p, c}], err = r.IntField(s, "microjoules", g.Decl.Span); err != nil {
			return nil, nil, err
		}
	}
	return cores, samples, nil
}

// Extract reads every `@[slo]` pipeline: its phases with their data
// dependences, and the platform.
func Extract(v *domains.View) ([]Program, error) {
	pipes := v.Attributed("slo")
	if len(pipes) == 0 {
		return nil, nil
	}
	cores, samples, err := platform(v)
	if err != nil {
		if _, ok := err.(core.Diagnostic); !ok {
			err = domains.Diagnostic(DiagCode, pipes[0].Span, "%s: %v", pipes[0].Name, err)
		}
		return nil, err
	}
	var out []Program
	for _, d := range pipes {
		slo, _, err := attrInt(d, "slo")
		if err != nil {
			return nil, err
		}
		g := Program{Decl: d.Name, Span: d.Span, SLO: slo, Cores: cores, Samples: samples}
		x := extractor{v: v, g: &g, count: map[string]int{}}
		if _, err := x.walk(d.Body, map[string][]string{}); err != nil {
			return nil, err
		}
		if len(g.Phases) == 0 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the pipeline calls no @[phase] function", d.Name)
		}
		out = append(out, g)
	}
	return out, nil
}

// extractor finds the phase calls of a body; the environment maps each
// let-bound variable to the phases its value depends on.
type extractor struct {
	v     *domains.View
	g     *Program
	count map[string]int
}

func union(a, b []string) []string {
	for _, x := range b {
		if !slices.Contains(a, x) {
			a = append(a, x)
		}
	}
	return a
}

// walk returns the phases t's value depends on, recording phase calls in
// evaluation order.
func (x *extractor) walk(t *core.Term, env map[string][]string) ([]string, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case core.KVar:
		return env[t.Name], nil
	case core.KLet:
		if len(t.Args) >= 2 && len(t.Binds) > 0 {
			deps, err := x.walk(t.Args[0], env)
			if err != nil {
				return nil, err
			}
			inner := make(map[string][]string, len(env)+1)
			for k, v := range env {
				inner[k] = v
			}
			inner[t.Binds[0].Name] = deps
			return x.walk(t.Args[1], inner)
		}
	case core.KApp:
		if name, args := typed.Applied(t); name != "" {
			if d := x.v.Decl(name); d != nil {
				kc, ok, err := attrInt(d, "phase")
				if err != nil {
					return nil, err
				}
				if ok {
					var deps []string
					for _, a := range args {
						ds, err := x.walk(a, env)
						if err != nil {
							return nil, err
						}
						deps = union(deps, ds)
					}
					x.count[name]++
					id := typed.Base(name)
					if n := x.count[name]; n > 1 {
						id += "#" + strconv.Itoa(n)
					}
					sort.Strings(deps)
					x.g.Phases = append(x.g.Phases, Phase{Name: id, KCycles: kc, Deps: deps, Span: t.Span})
					return []string{id}, nil
				}
			}
		}
	}
	var deps []string
	for _, a := range t.Args {
		ds, err := x.walk(a, env)
		if err != nil {
			return nil, err
		}
		deps = union(deps, ds)
	}
	for _, c := range t.Cases {
		ds, err := x.walk(c.Body, env)
		if err != nil {
			return nil, err
		}
		deps = union(deps, ds)
	}
	return deps, nil
}

// Topo orders phases (Kahn's algorithm) and returns the critical path in
// kilocycles ("phase-extract").
func (g Program) Topo() ([]int, int64, error) {
	idx := map[string]int{}
	for i, p := range g.Phases {
		idx[p.Name] = i
	}
	indeg := make([]int, len(g.Phases))
	users := make([][]int, len(g.Phases))
	for i, p := range g.Phases {
		for _, d := range p.Deps {
			j, ok := idx[d]
			if !ok {
				return nil, 0, domains.Diagnostic(DiagCode, p.Span, "%s: %s depends on unknown %s", g.Decl, p.Name, d)
			}
			indeg[i]++
			users[j] = append(users[j], i)
		}
	}
	var order, ready []int
	for i := range g.Phases {
		if indeg[i] == 0 {
			ready = append(ready, i)
		}
	}
	for len(ready) > 0 {
		sort.Ints(ready)
		i := ready[0]
		ready = ready[1:]
		order = append(order, i)
		for _, u := range users[i] {
			if indeg[u]--; indeg[u] == 0 {
				ready = append(ready, u)
			}
		}
	}
	if len(order) != len(g.Phases) {
		return nil, 0, domains.Diagnostic(DiagCode, g.Span, "%s: the phase graph has a cycle", g.Decl)
	}
	finish := make([]int64, len(g.Phases))
	var crit int64
	for _, i := range order {
		var start int64
		for _, d := range g.Phases[i].Deps {
			start = max(start, finish[idx[d]])
		}
		finish[i] = start + g.Phases[i].KCycles
		crit = max(crit, finish[i])
	}
	return order, crit, nil
}

// Slot is one scheduled phase.
type Slot struct {
	Phase, Core string
	Start, End  int64 // µs
	EnergyUJ    int64
}

// duration in µs of kcycles on a core: kcycles·1000 / MHz.
func dur(kc int64, c Core) int64 { return (kc*1000 + c.MHz - 1) / c.MHz }

func (g Program) energy(p Phase, c Core) int64 {
	if e, ok := g.Samples[[2]string{p.Name, c.Name}]; ok {
		return e
	}
	return dur(p.KCycles, c) * c.MW / 1000
}

// simulate list-schedules phases in topological order under an
// assignment: each phase starts when its inputs are done and its core is
// free.
func (g Program) simulate(order []int, assign []int) ([]Slot, int64) {
	idx := map[string]int{}
	for i, p := range g.Phases {
		idx[p.Name] = i
	}
	finish := make([]int64, len(g.Phases))
	free := make([]int64, len(g.Cores))
	slots := make([]Slot, 0, len(order))
	var span int64
	for _, i := range order {
		p, c := g.Phases[i], g.Cores[assign[i]]
		start := free[assign[i]]
		for _, d := range p.Deps {
			start = max(start, finish[idx[d]])
		}
		end := start + dur(p.KCycles, c)
		finish[i], free[assign[i]] = end, end
		span = max(span, end)
		slots = append(slots, Slot{p.Name, c.Name, start, end, g.energy(p, c)})
	}
	return slots, span
}

// Schedule finds the energy-minimal assignment of phases to cores whose
// list schedule meets the SLO ("phase-schedule"), by branch and bound over
// assignments (|cores|^|phases|, pruned by the energy of the best complete
// schedule; ≤ 12 phases). Energy is additive per phase, so the partial sum
// is an admissible bound.
func (g Program) Schedule() ([]Slot, int64, int64, error) {
	if len(g.Cores) == 0 {
		return nil, 0, 0, domains.Diagnostic(DiagCode, g.Span, "%s: the platform has no cores", g.Decl)
	}
	if len(g.Phases) > 12 {
		return nil, 0, 0, domains.Diagnostic(DiagCode, g.Span, "%s: exact scheduling is limited to 12 phases, the pipeline has %d", g.Decl, len(g.Phases))
	}
	order, _, err := g.Topo()
	if err != nil {
		return nil, 0, 0, err
	}
	assign := make([]int, len(g.Phases))
	best := int64(-1)
	var bestAssign []int
	var rec func(k int, e int64)
	rec = func(k int, e int64) {
		if best >= 0 && e >= best {
			return
		}
		if k == len(order) {
			if _, span := g.simulate(order, assign); g.SLO == 0 || span <= g.SLO {
				best, bestAssign = e, append([]int(nil), assign...)
			}
			return
		}
		i := order[k]
		for c := range g.Cores {
			assign[i] = c
			rec(k+1, e+g.energy(g.Phases[i], g.Cores[c]))
		}
	}
	rec(0, 0)
	if best < 0 {
		return nil, 0, 0, domains.Diagnostic(DiagCode, g.Span, "%s: no assignment of phases to cores meets the %dµs SLO", g.Decl, g.SLO)
	}
	slots, span := g.simulate(order, bestAssign)
	return slots, span, best, nil
}

// CheckSLO rechecks a schedule independently ("slo-budget"): dependencies
// respected, no overlap on a core, makespan within the SLO.
func (g Program) CheckSLO(slots []Slot) (int64, error) {
	end := map[string]int64{}
	byCore := map[string][]Slot{}
	var span int64
	for _, s := range slots {
		end[s.Phase] = s.End
		byCore[s.Core] = append(byCore[s.Core], s)
		span = max(span, s.End)
	}
	for _, s := range slots {
		for _, p := range g.Phases {
			if p.Name != s.Phase {
				continue
			}
			for _, d := range p.Deps {
				if end[d] > s.Start {
					return 0, domains.Diagnostic(DiagCode, g.Span, "%s: %s starts before %s ends", g.Decl, s.Phase, d)
				}
			}
		}
	}
	for c, ss := range byCore {
		sort.Slice(ss, func(i, j int) bool { return ss[i].Start < ss[j].Start })
		for i := 1; i < len(ss); i++ {
			if ss[i].Start < ss[i-1].End {
				return 0, domains.Diagnostic(DiagCode, g.Span, "%s: overlapping phases on %s", g.Decl, c)
			}
		}
	}
	if g.SLO > 0 && span > g.SLO {
		return span, domains.Diagnostic(DiagCode, g.Span, "%s: makespan %dµs exceeds the SLO %dµs", g.Decl, span, g.SLO)
	}
	return span, nil
}

// Grade is the auditable energy grade ("energy-grade"): total µJ with each
// term's source (measured sample or power·time model).
func (g Program) Grade(slots []Slot) (int64, map[string]string) {
	var total int64
	src := map[string]string{}
	for _, s := range slots {
		total += s.EnergyUJ
		if _, ok := g.Samples[[2]string{s.Phase, s.Core}]; ok {
			src[s.Phase] = "measured on " + s.Core
		} else {
			src[s.Phase] = "modeled on " + s.Core
		}
	}
	return total, src
}
