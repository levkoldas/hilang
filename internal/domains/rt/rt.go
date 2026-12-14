// Package rt implements the real-time and stream passes of §38.3: mixed-
// criticality schedulability (AMC-rtb under fixed priorities, EDF-VD under
// EDF), timing contracts, a schedule-carrying hyperperiod table, hybrid
// zero-crossings, synchronous-dataflow stream rates and buffers, and the
// channels' backpressure protocol lowered to HILANG code.
//
// Programs perform the operations of the std::rt effect RealTime with
// typed Task, Mode, Crossing, Channel and Clock values; times are in µs.
package rt

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the real-time passes.
const DiagCode = "domain-rt"

type Task struct {
	Name             string
	High             bool
	Period, Deadline int64
	WCETLo, WCETHi   int64
	Paths            [][]int64
	Budget           int64
	Span             ir.Span
}

type Channel struct {
	From, To                       string
	Produce, Consume, Initial, Cap int64
	Overflow                       string // Block, DropOldest or Fail
	Lossless                       bool
	Span                           ir.Span
}

// Name is the channel's identifier in generated code.
func (c *Channel) Name() string { return c.From + "_" + c.To }

type Crossing struct {
	Signal                       string
	Init, Rate, Threshold, Bound int64
	Span                         ir.Span
}

type Clock struct {
	Base  string
	Every int64
	Span  ir.Span
}

type Mode struct {
	Tasks []string
	Span  ir.Span
}

type pair struct {
	A, B string
	Span ir.Span
}

type System struct {
	Decl        string
	Span        ir.Span
	EDF         bool // the scheduler is EDF-VD, otherwise fixed priorities
	Tasks       []Task
	Arrivals    map[string]int64
	ArrivalSpan map[string]ir.Span
	Modes       map[string]Mode
	Transitions []pair
	Crossings   []Crossing
	Channels    []*Channel
	Clocks      map[string]Clock
	Syncs       []pair
	Memory      int64
	MemorySpan  ir.Span
}

// Extract reads the RealTime operations of every declaration.
func Extract(v *domains.View) ([]System, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []System
	for _, t := range v.Traces {
		s := System{Decl: t.Decl, Span: t.Span, Arrivals: map[string]int64{}, ArrivalSpan: map[string]ir.Span{},
			Modes: map[string]Mode{}, Clocks: map[string]Clock{}}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) == 0 {
				continue
			}
			x := ev.Values[0]
			var err error
			switch ev.Op {
			case "scheduler":
				s.EDF = typed.Ctor(x) == "EdfVd"
			case "task":
				task, err := readTask(r, x, ev.Span)
				if err != nil {
					return nil, err
				}
				if _, dup := s.task(task.Name); dup {
					return nil, domains.Diagnostic(DiagCode, x.Span, "%s: task %s is declared twice", t.Decl, task.Name)
				}
				s.Tasks = append(s.Tasks, task)
			case "arrival":
				name, err := r.Str(x, ev.Span, "the arriving task")
				if err != nil {
					return nil, err
				}
				if len(ev.Values) != 2 {
					continue
				}
				if s.Arrivals[name], err = r.Int(ev.Values[1], ev.Span, "the inter-arrival time"); err != nil {
					return nil, err
				}
				s.ArrivalSpan[name] = ev.Span
			case "mode":
				name, err := r.StrField(x, "name", ev.Span)
				if err != nil {
					return nil, err
				}
				tv, err := r.Field(x, "tasks", ev.Span)
				if err != nil {
					return nil, err
				}
				tasks, err := r.Strs(tv, ev.Span, "tasks")
				if err != nil {
					return nil, err
				}
				s.Modes[name] = Mode{Tasks: tasks, Span: x.Span}
			case "transition", "sync":
				if len(ev.Values) != 2 {
					continue
				}
				var p pair
				if p.A, err = r.Str(x, ev.Span, ev.Op); err != nil {
					return nil, err
				}
				if p.B, err = r.Str(ev.Values[1], ev.Span, ev.Op); err != nil {
					return nil, err
				}
				p.Span = ev.Span
				if ev.Op == "sync" {
					s.Syncs = append(s.Syncs, p)
				} else {
					s.Transitions = append(s.Transitions, p)
				}
			case "crossing":
				c := Crossing{Span: x.Span}
				if c.Signal, err = r.StrField(x, "signal", ev.Span); err != nil {
					return nil, err
				}
				for _, f := range []struct {
					name string
					to   *int64
				}{{"init", &c.Init}, {"rate", &c.Rate}, {"threshold", &c.Threshold}, {"bound", &c.Bound}} {
					if *f.to, err = r.IntField(x, f.name, ev.Span); err != nil {
						return nil, err
					}
				}
				s.Crossings = append(s.Crossings, c)
			case "channel":
				c := &Channel{Span: x.Span}
				if c.From, err = r.StrField(x, "source", ev.Span); err != nil {
					return nil, err
				}
				if c.To, err = r.StrField(x, "sink", ev.Span); err != nil {
					return nil, err
				}
				for _, f := range []struct {
					name string
					to   *int64
				}{{"produced", &c.Produce}, {"consumed", &c.Consume}, {"initial", &c.Initial}, {"capacity", &c.Cap}} {
					if *f.to, err = r.IntField(x, f.name, ev.Span); err != nil {
						return nil, err
					}
				}
				ov, err := r.Field(x, "overflow", ev.Span)
				if err != nil {
					return nil, err
				}
				c.Overflow = typed.Ctor(ov)
				lv, err := r.Field(x, "lossless", ev.Span)
				if err != nil {
					return nil, err
				}
				c.Lossless = lv.Kind == domains.VBool && lv.Bool
				s.Channels = append(s.Channels, c)
			case "clock":
				sig, err := r.StrField(x, "signal", ev.Span)
				if err != nil {
					return nil, err
				}
				c := Clock{Span: x.Span}
				if c.Base, err = r.StrField(x, "base", ev.Span); err != nil {
					return nil, err
				}
				if c.Every, err = r.IntField(x, "every", ev.Span); err != nil {
					return nil, err
				}
				s.Clocks[sig] = c
			case "memory":
				if s.Memory, err = r.Int(x, ev.Span, "the memory limit"); err != nil {
					return nil, err
				}
				s.MemorySpan = ev.Span
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, s)
		}
	}
	return out, nil
}

func readTask(r typed.Reader, x domains.Value, at ir.Span) (Task, error) {
	t := Task{Span: x.Span}
	var err error
	if t.Name, err = r.StrField(x, "name", at); err != nil {
		return t, err
	}
	lv, err := r.Field(x, "level", at)
	if err != nil {
		return t, err
	}
	t.High = typed.Ctor(lv) == "Hi"
	for _, f := range []struct {
		name string
		to   *int64
	}{{"period", &t.Period}, {"deadline", &t.Deadline}, {"wcetLo", &t.WCETLo}, {"wcetHi", &t.WCETHi}, {"budget", &t.Budget}} {
		if *f.to, err = r.IntField(x, f.name, at); err != nil {
			return t, err
		}
	}
	pv, err := r.Field(x, "paths", at)
	if err != nil {
		return t, err
	}
	paths, err := r.List(pv, at, "paths")
	if err != nil {
		return t, err
	}
	for _, p := range paths {
		costs, err := r.Ints(p, at, "path costs")
		if err != nil {
			return t, err
		}
		t.Paths = append(t.Paths, costs)
	}
	if t.Period <= 0 || t.Deadline <= 0 || t.WCETLo <= 0 {
		return t, domains.Diagnostic(DiagCode, x.Span, "task %s needs a positive period, deadline and WCET", t.Name)
	}
	return t, nil
}

func (s System) task(name string) (Task, bool) {
	for _, t := range s.Tasks {
		if t.Name == name {
			return t, true
		}
	}
	return Task{}, false
}

func (s System) channel(a, b string) *Channel {
	for _, c := range s.Channels {
		if c.From == a && c.To == b {
			return c
		}
	}
	return nil
}

// byDeadline orders tasks deadline-monotonically (optimal fixed priorities
// for constrained deadlines, Leung & Whitehead 1982).
func byDeadline(ts []Task) []Task {
	out := slices.Clone(ts)
	sort.SliceStable(out, func(i, j int) bool { return out[i].Deadline < out[j].Deadline })
	return out
}

func ceilDiv(a, b int64) int64 { return (a + b - 1) / b }

// response is classic response-time analysis (Joseph & Pandya 1986):
// R = C + Σ_{j ∈ hp} ⌈R/T_j⌉ C_j, iterated to a fixpoint or past D.
func response(c int64, hp []Task, wcet func(Task) int64, d int64) (int64, bool) {
	r := c
	for {
		next := c
		for _, j := range hp {
			next += ceilDiv(r, j.Period) * wcet(j)
		}
		if next > d {
			return next, false
		}
		if next == r {
			return r, true
		}
		r = next
	}
}

// checkTasks checks each task's own parameters.
func (s System) checkTasks(ts []Task) error {
	for _, t := range ts {
		if t.WCETLo > t.WCETHi || (!t.High && t.WCETHi != t.WCETLo) {
			return domains.Diagnostic(DiagCode, t.Span, "%s: task %s has inconsistent budgets (LO %d, HI %d)", s.Decl, t.Name, t.WCETLo, t.WCETHi)
		}
		if t.Deadline > t.Period {
			return domains.Diagnostic(DiagCode, t.Span, "%s: task %s has an unconstrained deadline", s.Decl, t.Name)
		}
	}
	return nil
}

// Analysis is the schedulability evidence of a task set.
type Analysis struct {
	Scheduler string
	// Response is each task's worst-case response time (fixed
	// priorities): LO mode for LO tasks, across the mode switch for HI
	// tasks.
	Response map[string]int64
	// X is EDF-VD's virtual-deadline scaling factor in ‰ and Virtual the
	// HI tasks' virtual deadlines.
	X       int64
	Virtual map[string]int64
}

// CheckCriticality proves mixed-criticality schedulability
// ("criticality-level-check") under the declared scheduler: AMC-rtb
// (Baruah, Burns & Davis, RTSS 2011) under deadline-monotonic priorities
// — every task meets its deadline in LO mode with LO budgets, every HI
// task across the mode switch with LO tasks' interference capped at their
// LO-mode response time — or EDF-VD (Baruah et al., ECRTS 2012) — with
// densities u = C/D, x = U_HI^LO / (1 − U_LO^LO) and x·U_LO^LO + U_HI^HI ≤ 1,
// the HI tasks running with virtual deadlines x·D in LO mode.
func (s System) CheckCriticality() (Analysis, error) {
	if err := s.checkTasks(s.Tasks); err != nil {
		return Analysis{}, err
	}
	if s.EDF {
		return s.edfVD(s.Tasks)
	}
	return s.amc(s.Tasks)
}

func (s System) amc(tasks []Task) (Analysis, error) {
	order := byDeadline(tasks)
	resp := map[string]int64{}
	for i, t := range order {
		rlo, ok := response(t.WCETLo, order[:i], func(j Task) int64 { return j.WCETLo }, t.Deadline)
		if !ok {
			return Analysis{}, domains.Diagnostic(DiagCode, t.Span, "%s: %s misses its deadline in LO mode (R ≥ %d > %d)", s.Decl, t.Name, rlo, t.Deadline)
		}
		resp[t.Name] = rlo
		if !t.High {
			continue
		}
		r := t.WCETHi
		for {
			next := t.WCETHi
			for _, j := range order[:i] {
				if j.High {
					next += ceilDiv(r, j.Period) * j.WCETHi
				} else {
					next += ceilDiv(rlo, j.Period) * j.WCETLo
				}
			}
			if next > t.Deadline {
				return Analysis{}, domains.Diagnostic(DiagCode, t.Span, "%s: HI task %s misses its deadline across the mode switch (R ≥ %d > %d)", s.Decl, t.Name, next, t.Deadline)
			}
			if next == r {
				break
			}
			r = next
		}
		resp[t.Name] = r
	}
	return Analysis{Scheduler: "AMC-rtb", Response: resp}, nil
}

// edfVD runs the EDF-VD test with exact rational arithmetic: utilizations
// are sums of C/D over the common denominator of the deadlines.
func (s System) edfVD(tasks []Task) (Analysis, error) {
	// Densities scaled by 10⁹ keep the test exact for µs parameters to a
	// part per billion; the comparisons round against schedulability.
	const one = int64(1_000_000_000)
	var uLoLo, uHiLo, uHiHi int64
	for _, t := range tasks {
		if t.High {
			uHiLo += ceilDiv(t.WCETLo*one, t.Deadline)
			uHiHi += ceilDiv(t.WCETHi*one, t.Deadline)
		} else {
			uLoLo += ceilDiv(t.WCETLo*one, t.Deadline)
		}
	}
	virtual := map[string]int64{}
	if uLoLo+uHiHi <= one {
		// Plain EDF with HI budgets everywhere suffices: x = 1.
		for _, t := range tasks {
			if t.High {
				virtual[t.Name] = t.Deadline
			}
		}
		return Analysis{Scheduler: "EDF-VD", X: 1000, Virtual: virtual}, nil
	}
	if uLoLo+uHiLo > one || uLoLo >= one {
		return Analysis{}, domains.Diagnostic(DiagCode, s.Span, "%s: the LO-mode utilization %d‰ exceeds the processor", s.Decl, (uLoLo+uHiLo)/1_000_000)
	}
	// x = U_HI^LO / (1 − U_LO^LO), rounded up.
	x := ceilDiv(uHiLo*one, one-uLoLo)
	if ceilDiv(x*uLoLo, one)+uHiHi > one {
		return Analysis{}, domains.Diagnostic(DiagCode, s.Span, "%s: EDF-VD cannot schedule the task set: x·U_LO + U_HI(HI) = %d‰ > 1000‰ with x = %d‰",
			s.Decl, (ceilDiv(x*uLoLo, one)+uHiHi)/1_000_000, x/1_000_000)
	}
	for _, t := range tasks {
		if t.High {
			virtual[t.Name] = max(t.WCETLo, t.Deadline*x/one)
		}
	}
	return Analysis{Scheduler: "EDF-VD", X: ceilDiv(x, 1_000_000), Virtual: virtual}, nil
}

// CheckRelyGuarantee discharges the timing rely-guarantee obligations
// ("rely-guarantee-verify"): each task's analysis relies on its period as
// the minimum inter-arrival time, which its environment must guarantee.
func (s System) CheckRelyGuarantee() (int, error) {
	for _, t := range s.Tasks {
		p, ok := s.Arrivals[t.Name]
		if !ok {
			return 0, domains.Diagnostic(DiagCode, t.Span, "%s: the environment guarantees no arrival bound for %s", s.Decl, t.Name)
		}
		if p < t.Period {
			return 0, domains.Diagnostic(DiagCode, s.ArrivalSpan[t.Name], "%s: %s arrives every %dµs, its analysis relies on ≥ %dµs", s.Decl, t.Name, p, t.Period)
		}
	}
	for name, sp := range s.ArrivalSpan {
		if _, ok := s.task(name); !ok {
			return 0, domains.Diagnostic(DiagCode, sp, "%s: arrival bound for unknown task %s", s.Decl, name)
		}
	}
	return len(s.Arrivals), nil
}

// CheckPaths proves path-insensitive deadlines ("deadline-path-check"):
// the task's WCET at its own level covers its most expensive path.
func (s System) CheckPaths() (map[string]int64, error) {
	out := map[string]int64{}
	for _, t := range s.Tasks {
		wcet := t.WCETLo
		if t.High {
			wcet = t.WCETHi
		}
		for _, p := range t.Paths {
			var sum int64
			for _, c := range p {
				sum += c
			}
			if sum > wcet {
				return nil, domains.Diagnostic(DiagCode, t.Span, "%s: a path of %s costs %dµs above its WCET %d", s.Decl, t.Name, sum, wcet)
			}
			out[t.Name] = max(out[t.Name], sum)
		}
	}
	return out, nil
}

// CheckModes proves safe mode transitions ("mode-transition-verify"): the
// destination keeps every HI task of the source and its task set is
// schedulable on its own.
func (s System) CheckModes() (int, error) {
	for _, tr := range s.Transitions {
		from, ok1 := s.Modes[tr.A]
		to, ok2 := s.Modes[tr.B]
		if !ok1 || !ok2 {
			return 0, domains.Diagnostic(DiagCode, tr.Span, "%s: transition between undeclared modes %s→%s", s.Decl, tr.A, tr.B)
		}
		for _, n := range from.Tasks {
			if t, ok := s.task(n); ok && t.High && !slices.Contains(to.Tasks, n) {
				return 0, domains.Diagnostic(DiagCode, tr.Span, "%s: %s→%s drops HI task %s", s.Decl, tr.A, tr.B, n)
			}
		}
		var sub []Task
		for _, n := range to.Tasks {
			t, ok := s.task(n)
			if !ok {
				return 0, domains.Diagnostic(DiagCode, to.Span, "%s: mode %s names unknown task %s", s.Decl, tr.B, n)
			}
			sub = append(sub, t)
		}
		var err error
		if s.EDF {
			_, err = s.edfVD(sub)
		} else {
			_, err = s.amc(sub)
		}
		if err != nil {
			return 0, err
		}
	}
	return len(s.Transitions), nil
}

// CheckEnforcer verifies the CPU-budget contract ("timing-enforcer-
// verify"): each enforced budget is at least the task's own-criticality
// WCET (no false overrun) and the budgets' utilization is at most 1. It
// returns the utilization in ‰ (rounded up).
func (s System) CheckEnforcer() (int64, error) {
	const one = int64(1_000_000_000)
	var u int64
	for _, t := range s.Tasks {
		if t.Budget == 0 {
			continue
		}
		need := t.WCETLo
		if t.High {
			need = t.WCETHi
		}
		if t.Budget < need {
			return 0, domains.Diagnostic(DiagCode, t.Span, "%s: budget %d of %s is below its WCET %d", s.Decl, t.Budget, t.Name, need)
		}
		u += ceilDiv(t.Budget*one, t.Period)
	}
	if u > one {
		return ceilDiv(u, 1_000_000), domains.Diagnostic(DiagCode, s.Span, "%s: enforced budgets exceed the CPU (U = %d‰)", s.Decl, ceilDiv(u, 1_000_000))
	}
	return ceilDiv(u, 1_000_000), nil
}

func gcd(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// Slot is one entry of a static schedule.
type Slot struct {
	Start, End int64
	Task       string
}

// hyperperiod is the least common multiple of the periods.
func (s System) hyperperiod() (int64, error) {
	h := int64(1)
	for _, t := range s.Tasks {
		h = h / gcd(h, t.Period) * t.Period
		if h > 10_000_000 {
			return 0, domains.Diagnostic(DiagCode, t.Span, "%s: the hyperperiod exceeds 10 s at task %s", s.Decl, t.Name)
		}
	}
	return h, nil
}

// Table simulates the scheduler with LO budgets over one hyperperiod of
// synchronous periodic releases and returns the schedule-carrying table
// ("schedule-carry-lower"): deadline-monotonic preemptive priorities, or
// EDF on the EDF-VD deadlines (virtual for HI tasks); every job must
// finish by its deadline.
func (s System) Table() ([]Slot, int64, error) {
	if len(s.Tasks) == 0 {
		return nil, 0, nil
	}
	h, err := s.hyperperiod()
	if err != nil {
		return nil, 0, err
	}
	a, err := s.CheckCriticality()
	if err != nil {
		return nil, 0, err
	}
	order := byDeadline(s.Tasks)
	deadline := func(i int) int64 {
		if d, ok := a.Virtual[order[i].Name]; ok {
			return d
		}
		return order[i].Deadline
	}
	remaining := make([]int64, len(order))
	release := make([]int64, len(order))
	var slots []Slot
	for now := int64(0); now < h; {
		for i, t := range order {
			if now%t.Period == 0 {
				if remaining[i] > 0 {
					return nil, 0, domains.Diagnostic(DiagCode, t.Span, "%s: %s overruns its period at %dµs", s.Decl, t.Name, now)
				}
				remaining[i], release[i] = t.WCETLo, now
			}
		}
		run := -1
		for i := range order {
			if remaining[i] == 0 {
				continue
			}
			if run < 0 || s.EDF && release[i]+deadline(i) < release[run]+deadline(run) {
				run = i
			}
		}
		next := h
		for _, t := range order {
			next = min(next, (now/t.Period+1)*t.Period)
		}
		if run < 0 {
			now = next
			continue
		}
		end := min(next, now+remaining[run])
		remaining[run] -= end - now
		if n := len(slots); n > 0 && slots[n-1].Task == order[run].Name && slots[n-1].End == now {
			slots[n-1].End = end
		} else {
			slots = append(slots, Slot{now, end, order[run].Name})
		}
		if remaining[run] == 0 && end > release[run]+order[run].Deadline {
			return nil, 0, domains.Diagnostic(DiagCode, order[run].Span, "%s: %s finishes at %dµs after its deadline", s.Decl, order[run].Name, end)
		}
		now = end
	}
	return slots, h, nil
}

// CheckTable validates a schedule table independently of the simulation
// that produced it: slots are ordered and disjoint within [0, h), and each
// job of each task (released every period from 0) receives its LO WCET
// between its release and its deadline.
func (s System) CheckTable(slots []Slot, h int64) error {
	var at int64
	for _, sl := range slots {
		if sl.Start < at || sl.End <= sl.Start || sl.End > h {
			return fmt.Errorf("slot [%d, %d) of %s overlaps or leaves the hyperperiod", sl.Start, sl.End, sl.Task)
		}
		at = sl.End
	}
	for _, t := range s.Tasks {
		for r := int64(0); r < h; r += t.Period {
			var got int64
			for _, sl := range slots {
				if sl.Task == t.Name {
					got += max(0, min(sl.End, r+t.Deadline)-max(sl.Start, r))
				}
			}
			if got < t.WCETLo {
				return fmt.Errorf("the job of %s released at %d gets %dµs of %d before its deadline", t.Name, r, got, t.WCETLo)
			}
		}
	}
	return nil
}

// CheckZeroCrossings refines hybrid synchronization ("hybrid-sync-
// refine"): for x' = rate from init, the zero-crossing of x − threshold
// happens at t = (threshold − init)·1000/rate µs, which must exist
// (crossing in the direction of flow) and lie within the declared bound.
func (s System) CheckZeroCrossings() (map[string]int64, error) {
	out := map[string]int64{}
	for _, o := range s.Crossings {
		gap := o.Threshold - o.Init
		if o.Rate == 0 || gap != 0 && (gap > 0) != (o.Rate > 0) {
			return nil, domains.Diagnostic(DiagCode, o.Span, "%s: %s never crosses %d", s.Decl, o.Signal, o.Threshold)
		}
		t := ceilDiv(gap*1000, o.Rate)
		if gap < 0 {
			t = ceilDiv(-gap*1000, -o.Rate)
		}
		if t > o.Bound {
			return nil, domains.Diagnostic(DiagCode, o.Span, "%s: %s crosses at %dµs, after its bound %dµs", s.Decl, o.Signal, t, o.Bound)
		}
		out[o.Signal] = t
	}
	return out, nil
}

// Repetitions solves the SDF balance equations q_a·produce = q_b·consume
// (Lee & Messerschmitt, Proc. IEEE 1987) by propagating rationals over the
// connected graph and scaling to the least integers ("rate-inclusion-
// check"); an inconsistent cycle means the rates do not match.
func (s System) Repetitions() (map[string]int64, error) {
	type frac struct{ n, d int64 }
	norm := func(f frac) frac { g := gcd(f.n, f.d); return frac{f.n / g, f.d / g} }
	q := map[string]frac{}
	adj := map[string][]*Channel{}
	for _, c := range s.Channels {
		if c.Produce <= 0 || c.Consume <= 0 {
			return nil, domains.Diagnostic(DiagCode, c.Span, "%s: channel %s→%s has a non-positive rate", s.Decl, c.From, c.To)
		}
		adj[c.From] = append(adj[c.From], c)
		adj[c.To] = append(adj[c.To], c)
	}
	actors := make([]string, 0, len(adj))
	for a := range adj {
		actors = append(actors, a)
	}
	sort.Strings(actors)
	for _, root := range actors {
		if _, ok := q[root]; ok {
			continue
		}
		q[root] = frac{1, 1}
		work := []string{root}
		for len(work) > 0 {
			a := work[len(work)-1]
			work = work[:len(work)-1]
			for _, c := range adj[a] {
				var other string
				var f frac
				if c.From == a {
					other, f = c.To, norm(frac{q[a].n * c.Produce, q[a].d * c.Consume})
				} else {
					other, f = c.From, norm(frac{q[a].n * c.Consume, q[a].d * c.Produce})
				}
				if g, ok := q[other]; ok {
					if g != f {
						return nil, domains.Diagnostic(DiagCode, c.Span, "%s: the rates of %s and %s are inconsistent: this channel makes %s fire %d/%d times per firing of %s, the other channels %d/%d", s.Decl, a, other, other, f.n, f.d, root, g.n, g.d)
					}
					continue
				}
				q[other] = f
				work = append(work, other)
			}
		}
	}
	l := int64(1)
	for _, f := range q {
		l = l / gcd(l, f.d) * f.d
	}
	out := map[string]int64{}
	var g int64
	for a, f := range q {
		out[a] = f.n * l / f.d
		g = gcd(g, out[a])
	}
	for a := range out {
		out[a] /= g
	}
	return out, nil
}

// Buffers simulates one iteration of a sequential schedule (fire a ready
// actor, consumers before sources, then by name) and returns each
// channel's peak occupancy ("buffer-bound-verify"); deadlock (no actor can
// fire before the iteration completes) is an error.
func (s System) Buffers() (map[string]int64, []string, error) {
	q, err := s.Repetitions()
	if err != nil {
		return nil, nil, err
	}
	tokens := map[*Channel]int64{}
	peak := map[string]int64{}
	for _, c := range s.Channels {
		tokens[c] = c.Initial
		peak[c.Name()] = c.Initial
	}
	left := map[string]int64{}
	var actors []string
	total := int64(0)
	for a, n := range q {
		left[a] = n
		actors = append(actors, a)
		total += n
	}
	// Demand-driven order: a ready consumer fires before any source, which
	// keeps occupancy minimal on chains.
	hasInput := map[string]bool{}
	for _, c := range s.Channels {
		hasInput[c.To] = true
	}
	sort.Slice(actors, func(i, j int) bool {
		if hasInput[actors[i]] != hasInput[actors[j]] {
			return hasInput[actors[i]]
		}
		return actors[i] < actors[j]
	})
	var order []string
	for range total {
		fired := false
		for _, a := range actors {
			if left[a] == 0 {
				continue
			}
			ready := true
			for _, c := range s.Channels {
				if c.To == a && tokens[c] < c.Consume {
					ready = false
				}
			}
			if !ready {
				continue
			}
			for _, c := range s.Channels {
				if c.To == a {
					tokens[c] -= c.Consume
				}
			}
			for _, c := range s.Channels {
				if c.From == a {
					tokens[c] += c.Produce
					peak[c.Name()] = max(peak[c.Name()], tokens[c])
				}
			}
			left[a]--
			order = append(order, a)
			fired = true
			break
		}
		if !fired {
			return nil, nil, domains.Diagnostic(DiagCode, s.Span, "%s: the dataflow graph deadlocks after %v", s.Decl, order)
		}
	}
	return peak, order, nil
}

// CheckCapacities proves collection length bounds ("collection-bound-
// verify"): every blocking channel's peak occupancy fits its capacity.
func (s System) CheckCapacities() (map[string]int64, error) {
	peak, _, err := s.Buffers()
	if err != nil {
		return nil, err
	}
	for _, c := range s.Channels {
		if p := peak[c.Name()]; p > c.Cap && c.Overflow == "Block" {
			return nil, domains.Diagnostic(DiagCode, c.Span, "%s: %s→%s needs %d slots, has %d", s.Decl, c.From, c.To, p, c.Cap)
		}
	}
	return peak, nil
}

// CheckSpace bounds total buffer memory ("space-bound-check"): each
// channel is linear (owned by exactly one producer and consumer), so the
// space is the sum of capacities, which must fit the memory limit.
func (s System) CheckSpace() (int64, error) {
	seen := map[string]bool{}
	var sum int64
	for _, c := range s.Channels {
		if seen[c.Name()] {
			return 0, domains.Diagnostic(DiagCode, c.Span, "%s: channel %s→%s is declared twice (shared, not linear)", s.Decl, c.From, c.To)
		}
		seen[c.Name()] = true
		sum += c.Cap
	}
	if s.Memory > 0 && sum > s.Memory {
		return sum, domains.Diagnostic(DiagCode, s.MemorySpan, "%s: the buffers need %d tokens, the memory holds %d", s.Decl, sum, s.Memory)
	}
	return sum, nil
}

// CheckComposition checks ordered composition ("stream-composition-
// check"): every directed cycle carries enough initial tokens for one
// firing (otherwise no actor on it can ever fire), found by DFS on the
// token-free subgraph.
func (s System) CheckComposition() error {
	adj := map[string][]*Channel{}
	for _, c := range s.Channels {
		if c.Initial < c.Consume {
			adj[c.From] = append(adj[c.From], c)
		}
	}
	state := map[string]int{}
	var visit func(string) error
	visit = func(a string) error {
		state[a] = 1
		for _, c := range adj[a] {
			if state[c.To] == 1 {
				return domains.Diagnostic(DiagCode, c.Span, "%s: the cycle through %s→%s carries no initial tokens", s.Decl, a, c.To)
			}
			if state[c.To] == 0 {
				if err := visit(c.To); err != nil {
					return err
				}
			}
		}
		state[a] = 2
		return nil
	}
	keys := make([]string, 0, len(adj))
	for a := range adj {
		keys = append(keys, a)
	}
	sort.Strings(keys)
	for _, a := range keys {
		if state[a] == 0 {
			if err := visit(a); err != nil {
				return err
			}
		}
	}
	return nil
}

// CheckOverflow proves the overflow strategy preserves the channel
// contract ("overflow-strategy-verify"): a lossless channel never drops.
func (s System) CheckOverflow() error {
	for _, c := range s.Channels {
		switch c.Overflow {
		case "Block", "Fail", "DropOldest":
		default:
			return domains.Diagnostic(DiagCode, c.Span, "%s: channel %s→%s has no overflow strategy", s.Decl, c.From, c.To)
		}
		if c.Lossless && c.Overflow == "DropOldest" {
			return domains.Diagnostic(DiagCode, c.Span, "%s: lossless channel %s→%s drops its oldest token on overflow", s.Decl, c.From, c.To)
		}
	}
	return nil
}

// BackpressureSource is the HILANG module of the channels' producer protocol
// ("backpressure-lower"): for channel a→b with capacity c,
//
//	a_b_accepts (count : Int) : Bool   a token can enter without blocking or loss
//	a_b_offer (count : Int) : Int      the occupancy after offering a token
//
// Block refuses (the occupancy stays, the producer retries), DropOldest
// replaces the oldest token (the occupancy stays at c), and Fail returns
// −1, the overflow error the producer must handle.
func (s System) BackpressureSource() (string, []string, error) {
	if err := s.CheckOverflow(); err != nil {
		return "", nil, err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_backpressure where\n", typed.Base(s.Decl))
	var names []string
	for _, c := range s.Channels {
		if !identifier(c.Name()) {
			return "", nil, domains.Diagnostic(DiagCode, c.Span, "%s: channel %s→%s cannot name its protocol functions", s.Decl, c.From, c.To)
		}
		full := "count"
		switch c.Overflow {
		case "Block":
			full = "count"
		case "DropOldest":
			full = fmt.Sprint(c.Cap)
		case "Fail":
			full = "0 - 1"
		}
		fmt.Fprintf(&b, "  /// Whether %s→%s (capacity %d, %s) takes a token without waiting or loss.\n", c.From, c.To, c.Cap, c.Overflow)
		fmt.Fprintf(&b, "  total fn %s_accepts (count : Int) : Bool = count < %d\n", c.Name(), c.Cap)
		fmt.Fprintf(&b, "  /// The occupancy of %s→%s after a token is offered (%s when full).\n", c.From, c.To, c.Overflow)
		fmt.Fprintf(&b, "  total fn %s_offer (count : Int) : Int = if count < %d then count + 1 else %s\n", c.Name(), c.Cap, full)
		names = append(names, c.Name()+"_accepts", c.Name()+"_offer")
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

// CheckClocks checks the clock calculus ("clock-calc-check"): each signal
// is a periodic subsampling of a base clock; resolving to the root gives a
// period, the clock tree must be acyclic, and synchronized signals must
// resolve to the same root and period.
func (s System) CheckClocks() (map[string]int64, error) {
	var resolve func(sig string, depth int) (string, int64, error)
	resolve = func(sig string, depth int) (string, int64, error) {
		c, ok := s.Clocks[sig]
		if !ok {
			return sig, 1, nil
		}
		if depth > len(s.Clocks) {
			return "", 0, domains.Diagnostic(DiagCode, c.Span, "%s: the clock of %s is defined through itself", s.Decl, sig)
		}
		if c.Every <= 0 {
			return "", 0, domains.Diagnostic(DiagCode, c.Span, "%s: the clock of %s has a non-positive period", s.Decl, sig)
		}
		r, p, err := resolve(c.Base, depth+1)
		return r, p * c.Every, err
	}
	period := map[string]int64{}
	for _, sig := range slices.Sorted(mapsKeys(s.Clocks)) {
		_, p, err := resolve(sig, 0)
		if err != nil {
			return nil, err
		}
		period[sig] = p
	}
	for _, sy := range s.Syncs {
		ra, pa, err := resolve(sy.A, 0)
		if err != nil {
			return nil, err
		}
		rb, pb, err := resolve(sy.B, 0)
		if err != nil {
			return nil, err
		}
		if ra != rb || pa != pb {
			return nil, domains.Diagnostic(DiagCode, sy.Span, "%s: %s (every %d of %s) and %s (every %d of %s) are not synchronous", s.Decl, sy.A, pa, ra, sy.B, pb, rb)
		}
	}
	return period, nil
}

func mapsKeys(m map[string]Clock) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}
