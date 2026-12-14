// Package parallel implements the pipeline-parallel planning passes of
// §36.3 on std::parallel Workload constants: stage partitioning, device
// placement, 1F1B micro-batch schedules, communication overlap,
// resharding, recomputation and bubble bounds, with translation
// validation of the whole plan.
package parallel

import (
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
)

// DiagCode is the diagnostic code of the planning passes.
const DiagCode = "domain-parallel"

// Lib is std::parallel's path.
const Lib = "std::parallel::"

type Layer struct {
	Name       string
	Flops, Act int64
	Deps       []string
}

type Device struct {
	Name          string
	Memory, Speed int64
}

type Plan struct {
	Decl         string
	Def          *core.Decl
	Layers       []Layer
	Devices      []Device
	Links        map[[2]string]int64
	Stages       int
	Microbatches int
	Layouts      [][3]string
	MaxBubble    int64
}

// shardings name the std::parallel Sharding constructors in the layout
// lattice.
var shardings = map[string]string{"Shard0": "S0", "Shard1": "S1", "Replicated": "R", "PartialSum": "P"}

// Extract reads the module's Workload constants.
func Extract(v *domains.View) ([]Plan, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Plan
	for _, g := range typed.Globals(v, Lib+"Workload") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s : Workload is not a constant", g.Decl.Name)
		}
		p := Plan{Decl: g.Decl.Name, Def: g.Decl, Links: map[[2]string]int64{}}
		field := func(name string) ([]domains.Value, error) {
			x, err := r.Field(g.Value, name, at)
			if err != nil {
				return nil, err
			}
			return r.List(x, at, name)
		}
		ops, err := field("ops")
		if err != nil {
			return nil, err
		}
		for i, o := range ops {
			name, err := r.StrField(o, "opName", at)
			if err != nil {
				return nil, err
			}
			l := Layer{Name: name}
			if l.Flops, err = r.IntField(o, "flops", at); err != nil {
				return nil, err
			}
			if l.Act, err = r.IntField(o, "activation", at); err != nil {
				return nil, err
			}
			in, err := r.Field(o, "inputs", at)
			if err != nil {
				return nil, err
			}
			deps, err := r.Ints(in, at, "inputs")
			if err != nil {
				return nil, err
			}
			for _, d := range deps {
				if d < 0 || d >= int64(i) {
					return nil, domains.Diagnostic(DiagCode, at, "%s: operation %s reads operation %d, which is not an earlier one", g.Decl.Name, name, d)
				}
				l.Deps = append(l.Deps, p.Layers[d].Name)
			}
			p.Layers = append(p.Layers, l)
		}
		devs, err := field("devices")
		if err != nil {
			return nil, err
		}
		for _, d := range devs {
			name, err := r.StrField(d, "deviceName", at)
			if err != nil {
				return nil, err
			}
			dev := Device{Name: name}
			if dev.Memory, err = r.IntField(d, "memory", at); err != nil {
				return nil, err
			}
			if dev.Speed, err = r.IntField(d, "speed", at); err != nil {
				return nil, err
			}
			p.Devices = append(p.Devices, dev)
		}
		links, err := field("links")
		if err != nil {
			return nil, err
		}
		for _, l := range links {
			var ab [3]int64
			for i, f := range []string{"endA", "endB", "bandwidth"} {
				if ab[i], err = r.IntField(l, f, at); err != nil {
					return nil, err
				}
			}
			if ab[0] >= int64(len(p.Devices)) || ab[1] >= int64(len(p.Devices)) {
				return nil, domains.Diagnostic(DiagCode, at, "%s: a link names device %d of %d", g.Decl.Name, max(ab[0], ab[1]), len(p.Devices))
			}
			a, b := p.Devices[ab[0]].Name, p.Devices[ab[1]].Name
			p.Links[[2]string{a, b}] = ab[2]
			p.Links[[2]string{b, a}] = ab[2]
		}
		reshards, err := field("reshards")
		if err != nil {
			return nil, err
		}
		for _, x := range reshards {
			t, err := r.StrField(x, "tensor", at)
			if err != nil {
				return nil, err
			}
			before, err := r.Field(x, "before", at)
			if err != nil {
				return nil, err
			}
			after, err := r.Field(x, "after", at)
			if err != nil {
				return nil, err
			}
			p.Layouts = append(p.Layouts, [3]string{t, shardings[typed.Ctor(before)], shardings[typed.Ctor(after)]})
		}
		for _, f := range []struct {
			name string
			dst  *int
		}{{"stages", &p.Stages}, {"microbatches", &p.Microbatches}} {
			n, err := r.IntField(g.Value, f.name, at)
			if err != nil {
				return nil, err
			}
			*f.dst = int(n)
		}
		if p.MaxBubble, err = r.IntField(g.Value, "maxBubble", at); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, nil
}

// Fail is err as a diagnostic at the workload (nil for nil).
func (p Plan) Fail(err error) error {
	if err == nil {
		return nil
	}
	if _, ok := err.(core.Diagnostic); ok {
		return err
	}
	return domains.Diagnostic(DiagCode, p.Def.Span, "%v", err)
}

// Topo orders the layers topologically (Kahn), rejecting cycles and
// unknown dependencies; ties keep declaration order.
func (p Plan) Topo() ([]Layer, error) {
	idx := map[string]int{}
	for i, l := range p.Layers {
		idx[l.Name] = i
	}
	indeg := make([]int, len(p.Layers))
	users := make([][]int, len(p.Layers))
	for i, l := range p.Layers {
		for _, d := range l.Deps {
			j, ok := idx[d]
			if !ok {
				return nil, fmt.Errorf("parallel: %s: %s depends on unknown %s", p.Decl, l.Name, d)
			}
			indeg[i]++
			users[j] = append(users[j], i)
		}
	}
	var ready []int
	for i := range p.Layers {
		if indeg[i] == 0 {
			ready = append(ready, i)
		}
	}
	var out []Layer
	for len(ready) > 0 {
		sort.Ints(ready)
		i := ready[0]
		ready = ready[1:]
		out = append(out, p.Layers[i])
		for _, u := range users[i] {
			if indeg[u]--; indeg[u] == 0 {
				ready = append(ready, u)
			}
		}
	}
	if len(out) != len(p.Layers) {
		return nil, fmt.Errorf("parallel: %s: the computation graph has a cycle", p.Decl)
	}
	return out, nil
}

// Partition splits the topological order into k contiguous stages
// minimizing the largest stage cost — the linear partition problem, solved
// exactly by dynamic programming in O(n²·k) ("stage-partition"). Contiguous
// cuts of a topological order keep every dependency pointing forward.
func (p Plan) Partition() ([][]Layer, int64, error) {
	order, err := p.Topo()
	if err != nil {
		return nil, 0, err
	}
	n, k := len(order), p.Stages
	if k < 1 || k > n {
		return nil, 0, fmt.Errorf("parallel: %s: %d stages for %d layers", p.Decl, k, n)
	}
	prefix := make([]int64, n+1)
	for i, l := range order {
		prefix[i+1] = prefix[i] + l.Flops
	}
	const inf = int64(1) << 62
	best := make([][]int64, k+1)
	cut := make([][]int, k+1)
	for j := range best {
		best[j] = make([]int64, n+1)
		cut[j] = make([]int, n+1)
		for i := range best[j] {
			best[j][i] = inf
		}
	}
	best[0][0] = 0
	for j := 1; j <= k; j++ {
		for i := j; i <= n; i++ {
			for c := j - 1; c < i; c++ {
				if best[j-1][c] == inf {
					continue
				}
				v := max(best[j-1][c], prefix[i]-prefix[c])
				if v < best[j][i] {
					best[j][i], cut[j][i] = v, c
				}
			}
		}
	}
	stages := make([][]Layer, k)
	i := n
	for j := k; j >= 1; j-- {
		c := cut[j][i]
		stages[j-1] = order[c:i]
		i = c
	}
	return stages, best[k][n], nil
}

// Placement maps stages to devices.
type Placement struct {
	Devices []string
	Cost    int64 // µs of inter-stage transfer per micro-batch
}

// Place assigns consecutive stages to devices ("device-place"): it searches
// every injective assignment (k ≤ 8 devices, branch and bound) for the one
// minimizing activation-transfer time over links, subject to each device
// holding one micro-batch of its stage's activations — the floor that
// recomputation can reach.
func (p Plan) Place(stages [][]Layer) (Placement, error) {
	k := len(stages)
	if len(p.Devices) < k {
		return Placement{}, fmt.Errorf("parallel: %s: %d stages, %d devices", p.Decl, k, len(p.Devices))
	}
	if len(p.Devices) > 8 {
		return Placement{}, fmt.Errorf("parallel: %s: exhaustive placement limited to 8 devices", p.Decl)
	}
	mem := make([]int64, k)
	out := make([]int64, k)
	for s, st := range stages {
		for _, l := range st {
			mem[s] += l.Act // the floor with full recomputation
		}
		out[s] = st[len(st)-1].Act
	}
	best := Placement{Cost: -1}
	used := make([]bool, len(p.Devices))
	cur := make([]int, k)
	var rec func(s int, cost int64)
	rec = func(s int, cost int64) {
		if best.Cost >= 0 && cost >= best.Cost {
			return
		}
		if s == k {
			names := make([]string, k)
			for i, d := range cur {
				names[i] = p.Devices[d].Name
			}
			best = Placement{names, cost}
			return
		}
		for d := range p.Devices {
			if used[d] || p.Devices[d].Memory < mem[s] {
				continue
			}
			c := cost
			if s > 0 {
				bw := p.Links[[2]string{p.Devices[cur[s-1]].Name, p.Devices[d].Name}]
				if bw == 0 {
					continue
				}
				c += (out[s-1] + bw - 1) / bw
			}
			used[d], cur[s] = true, d
			rec(s+1, c)
			used[d] = false
		}
	}
	rec(0, 0)
	if best.Cost < 0 {
		return best, fmt.Errorf("parallel: %s: no placement fits memory and links", p.Decl)
	}
	return best, nil
}

// Step is one entry of a pipeline schedule.
type Step struct {
	Stage, Micro int
	Backward     bool
	Start, End   int64
}

// Schedule emits the 1F1B schedule (Narayanan et al., PipeDream-Flush,
// SOSP 2019) and simulates it as a list schedule: forward of micro-batch m
// on stage s needs forward (s−1, m) and a transfer; backward needs
// backward (s+1, m) and the stage's own forward; each stage runs its ops
// in 1F1B order (k−s warm-up forwards, then alternate). A stage whose next
// op is never enabled is a deadlock ("microbatch-schedule"). With overlap,
// transfers run on the link concurrently with compute ("comm-overlap");
// without, the receiving stage idles during the transfer.
func (p Plan) Schedule(stages [][]Layer, pl Placement, overlap bool) ([]Step, int64, error) {
	k, m := len(stages), p.Microbatches
	if m < 1 {
		return nil, 0, fmt.Errorf("parallel: %s: no micro-batches", p.Decl)
	}
	dur := make([]int64, k)
	xfer := make([]int64, k)
	for s, st := range stages {
		var f int64
		for _, l := range st {
			f += l.Flops
		}
		dev := p.device(pl.Devices[s])
		dur[s] = (f + dev.Speed - 1) / dev.Speed
		if s > 0 {
			bw := p.Links[[2]string{pl.Devices[s-1], pl.Devices[s]}]
			act := stages[s-1][len(stages[s-1])-1].Act
			xfer[s] = (act + bw - 1) / bw
		}
	}
	// Per-stage op sequence.
	seq := make([][]Step, k)
	for s := range k {
		warm := min(k-s, m)
		f, b := 0, 0
		for range warm {
			seq[s] = append(seq[s], Step{Stage: s, Micro: f})
			f++
		}
		for b < m {
			seq[s] = append(seq[s], Step{Stage: s, Micro: b, Backward: true})
			b++
			if f < m {
				seq[s] = append(seq[s], Step{Stage: s, Micro: f})
				f++
			}
		}
	}
	fwdDone := map[[2]int]int64{}
	bwdDone := map[[2]int]int64{}
	free := make([]int64, k)
	pos := make([]int, k)
	var out []Step
	for progress := true; progress; {
		progress = false
		for s := range k {
			if pos[s] == len(seq[s]) {
				continue
			}
			st := seq[s][pos[s]]
			ready := free[s]
			if !st.Backward {
				if s > 0 {
					t, ok := fwdDone[[2]int{s - 1, st.Micro}]
					if !ok {
						continue
					}
					arrive := t + xfer[s]
					if !overlap {
						// The receiver blocks for the transfer once its
						// previous op finished.
						arrive = max(t, free[s]) + xfer[s]
					}
					ready = max(ready, arrive)
				}
			} else {
				t, ok := fwdDone[[2]int{s, st.Micro}]
				if !ok {
					continue
				}
				ready = max(ready, t)
				if s < k-1 {
					u, ok := bwdDone[[2]int{s + 1, st.Micro}]
					if !ok {
						continue
					}
					arrive := u + xfer[s+1]
					if !overlap {
						arrive = max(u, free[s]) + xfer[s+1]
					}
					ready = max(ready, arrive)
				}
			}
			d := dur[s]
			if st.Backward {
				d *= 2
			}
			st.Start, st.End = ready, ready+d
			if st.Backward {
				bwdDone[[2]int{s, st.Micro}] = st.End
			} else {
				fwdDone[[2]int{s, st.Micro}] = st.End
			}
			free[s] = st.End
			pos[s]++
			out = append(out, st)
			progress = true
		}
	}
	for s := range k {
		if pos[s] != len(seq[s]) {
			return nil, 0, fmt.Errorf("parallel: %s: stage %d deadlocks at op %d", p.Decl, s, pos[s])
		}
	}
	var span int64
	for _, st := range out {
		span = max(span, st.End)
	}
	return out, span, nil
}

func (p Plan) device(name string) Device {
	for _, d := range p.Devices {
		if d.Name == name {
			return d
		}
	}
	return Device{}
}

// Bubble measures the idle fraction of the bottleneck stage and proves it
// against the 1F1B lower bound (k−1)/(m+k−1) for balanced stages without
// communication ("bubble-bound"); the bound must be within the workload's
// allowed bubble. Returned in parts per million.
func (p Plan) Bubble(stages [][]Layer, pl Placement) (int64, int64, error) {
	steps, span, err := p.Schedule(stages, pl, true)
	if err != nil {
		return 0, 0, err
	}
	busy := make([]int64, len(stages))
	for _, st := range steps {
		busy[st.Stage] += st.End - st.Start
	}
	var most int64
	for _, b := range busy {
		most = max(most, b)
	}
	k, m := int64(len(stages)), int64(p.Microbatches)
	measured := (span - most) * 1_000_000 / span
	bound := (k - 1) * 1_000_000 / (m + k - 1)
	if measured+1 < bound {
		return measured, bound, fmt.Errorf("parallel: %s: bubble %d ppm below the proven lower bound %d", p.Decl, measured, bound)
	}
	if bound > p.MaxBubble {
		return measured, bound, fmt.Errorf("parallel: %s: %d stages over %d micro-batches idle at least %d ppm, above the allowed %d ppm", p.Decl, k, m, bound, p.MaxBubble)
	}
	return measured, bound, nil
}

// Collective is a resharding step.
type Collective struct {
	Tensor, From, To, Op string
}

// Reshard lowers each layout change to the collective that implements it
// ("reshard-lower"), typed by the layout lattice: S→R all-gather, R→S
// local slice, Si→Sj all-to-all, P→R all-reduce, P→S reduce-scatter;
// nothing converts into a partial sum.
func (p Plan) Reshard() ([]Collective, error) {
	var out []Collective
	for _, l := range p.Layouts {
		from, to := l[1], l[2]
		valid := func(x string) bool { return x == "S0" || x == "S1" || x == "R" || x == "P" }
		if !valid(from) || !valid(to) {
			return nil, fmt.Errorf("parallel: %s: unknown layout in %s→%s", p.Decl, from, to)
		}
		var op string
		switch {
		case from == to:
			op = "identity"
		case to == "P":
			return nil, fmt.Errorf("parallel: %s: %s cannot become a partial sum", p.Decl, l[0])
		case from == "P" && to == "R":
			op = "all-reduce"
		case from == "P":
			op = "reduce-scatter"
		case to == "R":
			op = "all-gather"
		case from == "R":
			op = "slice"
		default:
			op = "all-to-all"
		}
		out = append(out, Collective{l[0], from, to, op})
	}
	return out, nil
}

// Recompute chooses activations to drop and recompute when a stage's
// activation memory exceeds its device ("recompute-place"): greedily by
// least recompute flops per byte freed — the fractional-knapsack order,
// exact for the relaxation — until the stage fits.
func (p Plan) Recompute(stages [][]Layer, pl Placement) (map[string]int64, error) {
	k := len(stages)
	out := map[string]int64{}
	for s, st := range stages {
		dev := p.device(pl.Devices[s])
		inflight := int64(k - s)
		var mem int64
		for _, l := range st {
			mem += l.Act * inflight
		}
		cand := append([]Layer(nil), st...)
		sort.SliceStable(cand, func(i, j int) bool { return cand[i].Flops*cand[j].Act < cand[j].Flops*cand[i].Act })
		for _, l := range cand {
			if mem <= dev.Memory {
				break
			}
			mem -= l.Act * (inflight - 1)
			out[l.Name] = l.Flops
		}
		if mem > dev.Memory {
			return nil, fmt.Errorf("parallel: %s: stage %d does not fit even with recomputation", p.Decl, s)
		}
	}
	return out, nil
}

// Validate translation-validates the plan against the original graph
// ("parallel-plan-verify"): every layer is in exactly one stage, every
// dependency stays within a stage or points to a later one, every device is
// used once, and the schedule runs each (stage, micro-batch) forward and
// backward exactly once with forward before backward.
func (p Plan) Validate(stages [][]Layer, pl Placement, steps []Step) error {
	where := map[string]int{}
	for s, st := range stages {
		for _, l := range st {
			if _, dup := where[l.Name]; dup {
				return fmt.Errorf("parallel: %s: %s placed twice", p.Decl, l.Name)
			}
			where[l.Name] = s
		}
	}
	for _, l := range p.Layers {
		s, ok := where[l.Name]
		if !ok {
			return fmt.Errorf("parallel: %s: %s is in no stage", p.Decl, l.Name)
		}
		for _, d := range l.Deps {
			if where[d] > s {
				return fmt.Errorf("parallel: %s: %s runs before its input %s", p.Decl, l.Name, d)
			}
		}
	}
	seen := map[string]bool{}
	for _, d := range pl.Devices {
		if seen[d] {
			return fmt.Errorf("parallel: %s: device %s used twice", p.Decl, d)
		}
		seen[d] = true
	}
	fwd := map[[2]int]int64{}
	bwd := map[[2]int]bool{}
	for _, st := range steps {
		key := [2]int{st.Stage, st.Micro}
		if st.Backward {
			if bwd[key] {
				return fmt.Errorf("parallel: %s: backward %v twice", p.Decl, key)
			}
			if f, ok := fwd[key]; !ok || f > st.Start {
				return fmt.Errorf("parallel: %s: backward %v before forward", p.Decl, key)
			}
			bwd[key] = true
		} else {
			if _, dup := fwd[key]; dup {
				return fmt.Errorf("parallel: %s: forward %v twice", p.Decl, key)
			}
			fwd[key] = st.End
		}
	}
	if len(fwd) != len(stages)*p.Microbatches || len(bwd) != len(fwd) {
		return fmt.Errorf("parallel: %s: schedule incomplete", p.Decl)
	}
	return nil
}
