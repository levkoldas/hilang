// Package resilience implements the fault-tolerance and quality passes of
// §19.7: supervision trees with restart strategies and failure budgets
// (Erlang/OTP semantics) lowered to HILANG restart functions, dynamic
// software update safety (type-preserving replacement of real functions
// and quiescence of the update point over the call graph),
// approximate-computing error/reliability composition, and runtime QoS
// monitors generated as HILANG code.
//
// Programs perform the operations of the std::resilience effect
// Resilience with typed Supervisor, Stage and QoS values; a function
// marked `@[upgrade(old)]` replaces old.
package resilience

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the resilience passes.
const DiagCode = "domain-resilience"

// Supervisor is a supervision node.
type Supervisor struct {
	Name     string
	Strategy string // OneForOne, OneForAll or RestForOne
	Children []string
	Max      int64 // restarts allowed within Window
	Window   int64
	Span     ir.Span
}

// Crash is a child failure at a time.
type Crash struct {
	Child string
	At    int64
	Span  ir.Span
}

// Stage is an approximate stage.
type Stage struct {
	Name          string
	ErrorPPM, Rel int64
	Span          ir.Span
}

// Goal is the QoS contract.
type Goal struct {
	MaxErrorPPM, MinRelPPM int64
	Span                   ir.Span
}

// Observation is one measured run error.
type Observation struct {
	ErrorPPM int64
	Span     ir.Span
}

// Program is one declaration's Resilience operations.
type Program struct {
	Decl         string
	Span         ir.Span
	Supervisors  []Supervisor
	Crashes      []Crash
	Stages       []Stage
	Goal         *Goal
	Observations []Observation
}

// Extract reads the Resilience operations of every declaration (the
// update points are read by CheckUpgrades).
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl, Span: t.Span}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) == 0 {
				continue
			}
			x := ev.Values[0]
			var err error
			switch ev.Op {
			case "supervise":
				s := Supervisor{Span: x.Span}
				if s.Name, err = r.StrField(x, "name", ev.Span); err != nil {
					return nil, err
				}
				st, err := r.Field(x, "strategy", ev.Span)
				if err != nil {
					return nil, err
				}
				s.Strategy = typed.Ctor(st)
				cs, err := r.Field(x, "children", ev.Span)
				if err != nil {
					return nil, err
				}
				if s.Children, err = r.Strs(cs, ev.Span, "children"); err != nil {
					return nil, err
				}
				if s.Max, err = r.IntField(x, "maxRestarts", ev.Span); err != nil {
					return nil, err
				}
				if s.Window, err = r.IntField(x, "window", ev.Span); err != nil {
					return nil, err
				}
				g.Supervisors = append(g.Supervisors, s)
			case "crash":
				if len(ev.Values) != 2 {
					continue
				}
				c := Crash{Span: ev.Span}
				if c.Child, err = r.Str(x, ev.Span, "the crashed child"); err != nil {
					return nil, err
				}
				if c.At, err = r.Int(ev.Values[1], ev.Span, "the crash time"); err != nil {
					return nil, err
				}
				g.Crashes = append(g.Crashes, c)
			case "stage":
				s := Stage{Span: x.Span}
				if s.Name, err = r.StrField(x, "name", ev.Span); err != nil {
					return nil, err
				}
				if s.ErrorPPM, err = r.IntField(x, "errorPpm", ev.Span); err != nil {
					return nil, err
				}
				if s.Rel, err = r.IntField(x, "reliabilityPpm", ev.Span); err != nil {
					return nil, err
				}
				g.Stages = append(g.Stages, s)
			case "goal":
				q := Goal{Span: x.Span}
				if q.MaxErrorPPM, err = r.IntField(x, "maxErrorPpm", ev.Span); err != nil {
					return nil, err
				}
				if q.MinRelPPM, err = r.IntField(x, "minReliabilityPpm", ev.Span); err != nil {
					return nil, err
				}
				g.Goal = &q
			case "observe":
				o := Observation{Span: x.Span}
				if o.ErrorPPM, err = r.Int(x, ev.Span, "the observed error"); err != nil {
					return nil, err
				}
				g.Observations = append(g.Observations, o)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, g)
		}
	}
	return out, nil
}

// tree indexes the supervisors and checks them: known strategies, a child
// supervised once, no supervisor declared twice.
func (g Program) tree() (map[string]*Supervisor, map[string]string, error) {
	sups := map[string]*Supervisor{}
	parent := map[string]string{}
	for i := range g.Supervisors {
		s := &g.Supervisors[i]
		switch s.Strategy {
		case "OneForOne", "OneForAll", "RestForOne":
		default:
			return nil, nil, domains.Diagnostic(DiagCode, s.Span, "%s: supervisor %s has no restart strategy", g.Decl, s.Name)
		}
		if _, dup := sups[s.Name]; dup {
			return nil, nil, domains.Diagnostic(DiagCode, s.Span, "%s: supervisor %s is declared twice", g.Decl, s.Name)
		}
		if s.Window <= 0 {
			return nil, nil, domains.Diagnostic(DiagCode, s.Span, "%s: supervisor %s has an empty restart window", g.Decl, s.Name)
		}
		sups[s.Name] = s
		for _, c := range s.Children {
			if p, dup := parent[c]; dup {
				return nil, nil, domains.Diagnostic(DiagCode, s.Span, "%s: %s is supervised by both %s and %s", g.Decl, c, p, s.Name)
			}
			parent[c] = s.Name
		}
	}
	return sups, parent, nil
}

// Supervise simulates the supervision tree ("supervisor-lower"): on a
// crash, the child's supervisor restarts per its strategy — the child
// alone, all children, or the child and the children started after it —
// and counts restarts in a sliding window; exceeding the budget escalates
// (the supervisor itself fails). Returns restarts per child and the
// escalations that reach the root.
func (g Program) Supervise() (map[string]int, []string, error) {
	sups, parent, err := g.tree()
	if err != nil {
		return nil, nil, err
	}
	restarts := map[string]int{}
	history := map[string][]int64{}
	var escalated []string
	var fail func(name string, at int64)
	fail = func(name string, at int64) {
		supName, ok := parent[name]
		if !ok {
			escalated = append(escalated, name)
			return
		}
		sup := sups[supName]
		var restart []string
		switch sup.Strategy {
		case "OneForOne":
			restart = []string{name}
		case "OneForAll":
			restart = sup.Children
		case "RestForOne":
			restart = sup.Children[slices.Index(sup.Children, name):]
		}
		var recent []int64
		for _, t := range append(history[supName], at) {
			if t > at-sup.Window {
				recent = append(recent, t)
			}
		}
		if int64(len(recent)) > sup.Max {
			history[supName] = nil
			fail(supName, at) // budget exhausted: escalate
			return
		}
		history[supName] = recent
		for _, c := range restart {
			restarts[c]++
		}
	}
	for _, c := range g.Crashes {
		if _, ok := parent[c.Child]; !ok {
			return nil, nil, domains.Diagnostic(DiagCode, c.Span, "%s: crash of unsupervised %s", g.Decl, c.Child)
		}
		fail(c.Child, c.At)
	}
	return restarts, escalated, nil
}

// SupervisorSource is the HILANG module of the supervisors' restart policies
// ("supervisor-lower"): for supervisor s with children numbered in start
// order,
//
//	s_restarts (crashed : Int) (child : Int) : Bool   child restarts when crashed fails
//	s_escalates (recent : Int) : Bool                  recent restarts in the window exceed the budget
//	s_inWindow (now : Int) (t : Int) : Bool            a restart at t counts at now
//
// It returns the source and the generated names; a supervisor whose name
// cannot name functions is rejected at its declaration.
func (g Program) SupervisorSource(module string) (string, []string, error) {
	if _, _, err := g.tree(); err != nil {
		return "", nil, err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s where\n", module)
	var names []string
	for _, s := range g.Supervisors {
		if !identifier(s.Name) {
			return "", nil, domains.Diagnostic(DiagCode, s.Span, "%s: supervisor name %q cannot name its restart functions", g.Decl, s.Name)
		}
		var restarts string
		switch s.Strategy {
		case "OneForOne":
			restarts = "child = crashed"
		case "OneForAll":
			restarts = "child ≥ 0"
		case "RestForOne":
			restarts = "child ≥ crashed"
		}
		fmt.Fprintf(&b, "  /// %s: whether child (in start order, of %d) restarts when crashed fails.\n", s.Strategy, len(s.Children))
		fmt.Fprintf(&b, "  total fn %s_restarts (crashed : Int) (child : Int) : Bool = %s\n", s.Name, restarts)
		fmt.Fprintf(&b, "  /// Whether recent restarts within the window exceed the budget of %d.\n", s.Max)
		fmt.Fprintf(&b, "  total fn %s_escalates (recent : Int) : Bool = recent > %d\n", s.Name, s.Max)
		fmt.Fprintf(&b, "  /// Whether a restart at t counts against the budget at now.\n")
		fmt.Fprintf(&b, "  total fn %s_inWindow (now : Int) (t : Int) : Bool = t > now - %d\n", s.Name, s.Window)
		names = append(names, s.Name+"_restarts", s.Name+"_escalates", s.Name+"_inWindow")
	}
	return b.String(), names, nil
}

func identifier(name string) bool {
	if name == "" || name[0] >= '0' && name[0] <= '9' {
		return false
	}
	for _, r := range name {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

// Compose bounds approximate pipelines ("approx-error-verify"): relative
// errors compose as Π(1 + εᵢ) − 1 (the exact worst case for multiplicative
// error propagation through stages), reliability as Π rᵢ (independent
// failures); both must meet the QoS contract. The products are exact
// integer arithmetic in parts per million, rounded against the program.
func (g Program) Compose() (int64, int64, error) {
	if len(g.Stages) == 0 {
		return 0, 1_000_000, nil
	}
	errBound, rel := int64(1_000_000), int64(1_000_000)
	for _, s := range g.Stages {
		if s.ErrorPPM < 0 || s.Rel < 0 || s.Rel > 1_000_000 {
			return 0, 0, domains.Diagnostic(DiagCode, s.Span, "%s: stage %s has invalid bounds", g.Decl, s.Name)
		}
		errBound = (errBound*(1_000_000+s.ErrorPPM) + 999_999) / 1_000_000 // rounded up
		rel = rel * s.Rel / 1_000_000                                      // rounded down
	}
	eppm := errBound - 1_000_000
	if g.Goal != nil {
		if eppm > g.Goal.MaxErrorPPM {
			return eppm, rel, domains.Diagnostic(DiagCode, g.Goal.Span, "%s: composed error %d ppm exceeds the goal's %d", g.Decl, eppm, g.Goal.MaxErrorPPM)
		}
		if rel < g.Goal.MinRelPPM {
			return eppm, rel, domains.Diagnostic(DiagCode, g.Goal.Span, "%s: composed reliability %d ppm is below the goal's %d", g.Decl, rel, g.Goal.MinRelPPM)
		}
	}
	return eppm, rel, nil
}

// MinRuns is the number of observations before the reliability target is
// enforced: 1/(1 − r), at least 1.
func (q Goal) MinRuns() int64 { return 1_000_000 / max(1, 1_000_000-q.MinRelPPM) }

// MonitorSource is the HILANG module of the runtime QoS monitor
// ("qos-monitor-gen"): with runs and within counting the observations so
// far including this one and those within the error bound,
//
//	decl_qosWithin (within : Int) (errPpm : Int) : Int   the updated count of in-bound runs
//	decl_qosAlarm (runs : Int) (within : Int) (errPpm : Int) : Bool
//
// alarm when the observation exceeds the error bound, or when at least
// MinRuns runs were observed and the fraction of in-bound runs is below
// the reliability target.
func (g Program) MonitorSource() (string, []string, error) {
	if g.Goal == nil {
		return "", nil, domains.Diagnostic(DiagCode, g.Span, "%s: QoS observations without a goal", g.Decl)
	}
	q := *g.Goal
	name := typed.Base(g.Decl)
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_qos where\n", name)
	fmt.Fprintf(&b, "  /// The in-bound run count after an observation (error bound %d ppm).\n", q.MaxErrorPPM)
	fmt.Fprintf(&b, "  total fn %s_qosWithin (within : Int) (errPpm : Int) : Int = if errPpm ≤ %d then within + 1 else within\n", name, q.MaxErrorPPM)
	fmt.Fprintf(&b, "  /// Whether an observation raises the alarm (reliability target %d ppm after %d runs).\n", q.MinRelPPM, q.MinRuns())
	fmt.Fprintf(&b, "  total fn %s_qosAlarm (runs : Int) (within : Int) (errPpm : Int) : Bool\n", name)
	fmt.Fprintf(&b, "    = if errPpm > %d then true else if runs ≥ %d then within * 1000000 < runs * %d else false\n", q.MaxErrorPPM, q.MinRuns(), q.MinRelPPM)
	return b.String(), []string{name + "_qosWithin", name + "_qosAlarm"}, nil
}

// Alarms runs the monitor's semantics on the observed errors and returns
// the observation numbers (from 1) that raise the alarm.
func (g Program) Alarms() []int {
	q := *g.Goal
	var runs, within int64
	var out []int
	for i, o := range g.Observations {
		runs++
		if o.ErrorPPM <= q.MaxErrorPPM {
			within++
		}
		if o.ErrorPPM > q.MaxErrorPPM || runs >= q.MinRuns() && within*1_000_000 < runs*q.MinRelPPM {
			out = append(out, i+1)
		}
	}
	return out
}

// Upgrade is a function replaced by dynamic update.
type Upgrade struct {
	New, Old *core.Decl
}

// CheckUpgrades proves every `@[upgrade(old)]` replacement safe
// ("dsu-check"): the new function has old's parameter and result types and
// no effect old lacks (so every client keeps type-checking), and no
// function reachable from old performs the update point, so the update
// never happens while a frame of old is active (quiescence).
func CheckUpgrades(v *domains.View) ([]Upgrade, error) {
	var ups []Upgrade
	for _, d := range v.Attributed("upgrade") {
		var args []string
		for _, a := range d.Attributes {
			if domains.AttributeName(a) == "upgrade" {
				args = domains.AttributeArgs(a)
			}
		}
		if len(args) != 1 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[upgrade(old)] names the one function it replaces", d.Name)
		}
		old := v.Decl(args[0])
		if old == nil || old.Kind != "fn" {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s replaces %s, which is not a function of the module", d.Name, args[0])
		}
		if err := sameType(old, d); err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s cannot replace %s: %v", d.Name, old.Name, err)
		}
		ups = append(ups, Upgrade{New: d, Old: old})
	}
	if len(ups) == 0 {
		return nil, nil
	}
	points := map[string][]ir.Span{}
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op == "upgrade" {
				points[t.Decl] = append(points[t.Decl], ev.Span)
			}
		}
	}
	for _, u := range ups {
		for _, f := range reachable(v, u.Old.Name) {
			if spans := points[f]; len(spans) > 0 {
				return nil, domains.Diagnostic(DiagCode, spans[0], "update point in %s, reached from %s: %s is active when it is replaced by %s", f, u.Old.Name, u.Old.Name, u.New.Name)
			}
		}
	}
	return ups, nil
}

// sameType compares two functions' parameter and result types and
// effects.
func sameType(old, nw *core.Decl) error {
	if len(old.Params) != len(nw.Params) {
		return fmt.Errorf("%d parameters for %d", len(nw.Params), len(old.Params))
	}
	for i, p := range old.Params {
		if a, b := p.Type.String(), nw.Params[i].Type.String(); a != b {
			return fmt.Errorf("parameter %d has type %s for %s", i+1, b, a)
		}
	}
	if a, b := old.Result.String(), nw.Result.String(); a != b {
		return fmt.Errorf("result type %s for %s", b, a)
	}
	for _, l := range nw.Effect.Labels {
		if !slices.Contains(old.Effect.Labels, l) {
			return fmt.Errorf("effect %s that %s does not have", l, old.Name)
		}
	}
	return nil
}

// reachable lists the module functions reachable from fn through calls,
// fn included, in discovery order.
func reachable(v *domains.View, fn string) []string {
	seen := map[string]bool{fn: true}
	order := []string{fn}
	for i := 0; i < len(order); i++ {
		d := v.Decl(order[i])
		if d == nil || d.Body == nil {
			continue
		}
		typed.Walk(d.Body, func(t *core.Term) {
			if t.Kind != core.KVar || seen[t.Name] {
				return
			}
			if c := v.Decl(t.Name); c != nil && c.Kind == "fn" {
				seen[t.Name] = true
				order = append(order, t.Name)
			}
		})
	}
	return order
}
