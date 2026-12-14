// Package edge implements the device/fog/cloud placement passes of §29.3:
// topology typing, QoS-constrained placement (exact constraint search),
// tier partitioning, energy-optimal placement, failover planning with
// shadow replicas and replica consistency.
//
// Programs perform the operations of the std::edge effect Edge: `deploy`
// with a typed Topology, `service` per service and `replicate` with the
// replication history of shadowed services.
package edge

import (
	"fmt"
	"math"
	"sort"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the placement passes.
const DiagCode = "domain-edge"

type Node struct {
	Name, Tier      string
	Capacity, Speed int64
	MW              int64
	Span            ir.Span
}

type Task struct {
	Name     string
	Ops      int64
	Deps     []string
	OutBytes int64
	Span     ir.Span
}

type link struct {
	Latency, Bandwidth int64
	Span               ir.Span
}

type Program struct {
	Decl     string
	Span     ir.Span
	Nodes    []Node
	Links    map[[2]string]link
	Tasks    []Task
	Pins     map[string]string
	QoS      map[string]int64
	Shadows  map[string]bool
	History  []Event
	Topology ir.Span
}

type Event struct {
	Kind, Task string
	Seq        int64
	Span       ir.Span
}

func spanOf(x domains.Value, at ir.Span) ir.Span {
	if x.Span != (ir.Span{}) {
		return x.Span
	}
	return at
}

// Extract reads every declaration's topology, services and replication
// history.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl, Span: t.Span, Links: map[[2]string]link{}, Pins: map[string]string{}, QoS: map[string]int64{}, Shadows: map[string]bool{}}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			var err error
			switch ev.Op {
			case "deploy":
				err = g.topology(r, x, ev.Span)
			case "service":
				err = g.service(r, x, ev.Span)
			case "replicate":
				e := Event{Kind: typed.Ctor(x), Span: spanOf(x, ev.Span)}
				if len(x.Fields) == 0 {
					return nil, domains.Diagnostic(DiagCode, e.Span, "%s: a replication event names its service", t.Decl)
				}
				if e.Task, err = r.Str(x.Fields[0], e.Span, "the replicated service"); err != nil {
					return nil, err
				}
				if len(x.Fields) == 2 {
					if e.Seq, err = r.Int(x.Fields[1], e.Span, "the write number"); err != nil {
						return nil, err
					}
				}
				g.History = append(g.History, e)
			default:
				continue
			}
			if err != nil {
				return nil, err
			}
			active = true
		}
		if active {
			out = append(out, g)
		}
	}
	return out, nil
}

func (g *Program) topology(r typed.Reader, x domains.Value, at ir.Span) error {
	g.Topology = spanOf(x, at)
	nv, err := r.Field(x, "nodes", at)
	if err != nil {
		return err
	}
	nodes, err := r.List(nv, at, "nodes")
	if err != nil {
		return err
	}
	for _, n := range nodes {
		node := Node{Span: spanOf(n, at)}
		if node.Name, err = r.StrField(n, "name", at); err != nil {
			return err
		}
		tier, err := r.Field(n, "tier", at)
		if err != nil {
			return err
		}
		node.Tier = typed.Ctor(tier)
		for _, f := range []struct {
			name string
			to   *int64
		}{{"capacity", &node.Capacity}, {"opsPerUs", &node.Speed}, {"milliwatts", &node.MW}} {
			if *f.to, err = r.IntField(n, f.name, at); err != nil {
				return err
			}
		}
		g.Nodes = append(g.Nodes, node)
	}
	lv, err := r.Field(x, "links", at)
	if err != nil {
		return err
	}
	links, err := r.List(lv, at, "links")
	if err != nil {
		return err
	}
	for _, l := range links {
		a, err := r.StrField(l, "a", at)
		if err != nil {
			return err
		}
		b, err := r.StrField(l, "b", at)
		if err != nil {
			return err
		}
		k := link{Span: spanOf(l, at)}
		if k.Latency, err = r.IntField(l, "latencyUs", at); err != nil {
			return err
		}
		if k.Bandwidth, err = r.IntField(l, "bytesPerUs", at); err != nil {
			return err
		}
		g.Links[[2]string{a, b}] = k
		g.Links[[2]string{b, a}] = k
	}
	return nil
}

func (g *Program) service(r typed.Reader, x domains.Value, at ir.Span) error {
	t := Task{Span: spanOf(x, at)}
	var err error
	if t.Name, err = r.StrField(x, "name", at); err != nil {
		return err
	}
	if t.Ops, err = r.IntField(x, "ops", at); err != nil {
		return err
	}
	dv, err := r.Field(x, "after", at)
	if err != nil {
		return err
	}
	if t.Deps, err = r.Strs(dv, at, "after"); err != nil {
		return err
	}
	if t.OutBytes, err = r.IntField(x, "outBytes", at); err != nil {
		return err
	}
	pin, err := r.Field(x, "pin", at)
	if err != nil {
		return err
	}
	if typed.Ctor(pin) == "Some" {
		if g.Pins[t.Name], err = r.Str(pin.Fields[0], t.Span, "the pinned node"); err != nil {
			return err
		}
	}
	dl, err := r.Field(x, "deadlineUs", at)
	if err != nil {
		return err
	}
	if typed.Ctor(dl) == "Some" {
		if g.QoS[t.Name], err = r.Int(dl.Fields[0], t.Span, "the deadline"); err != nil {
			return err
		}
	}
	sh, err := r.Field(x, "shadow", at)
	if err != nil {
		return err
	}
	if sh.Kind == domains.VBool && sh.Bool {
		g.Shadows[t.Name] = true
	}
	g.Tasks = append(g.Tasks, t)
	return nil
}

// CheckTopology validates the topology ("topology-typecheck"): positive
// capacities and speeds, unique nodes, links between declared nodes with
// positive bandwidth, a connected network, and services that read
// declared services and pin declared nodes.
func (g Program) CheckTopology() error {
	names := map[string]bool{}
	for _, n := range g.Nodes {
		if n.Capacity <= 0 || n.Speed <= 0 {
			return domains.Diagnostic(DiagCode, n.Span, "%s: node %s needs a positive capacity and speed", g.Decl, n.Name)
		}
		if names[n.Name] {
			return domains.Diagnostic(DiagCode, n.Span, "%s: node %s is declared twice", g.Decl, n.Name)
		}
		names[n.Name] = true
	}
	for _, k := range g.linkKeys() {
		l := g.Links[k]
		if !names[k[0]] || !names[k[1]] {
			return domains.Diagnostic(DiagCode, l.Span, "%s: link %s–%s to an undeclared node", g.Decl, k[0], k[1])
		}
		if l.Bandwidth <= 0 {
			return domains.Diagnostic(DiagCode, l.Span, "%s: link %s–%s has no bandwidth", g.Decl, k[0], k[1])
		}
	}
	if len(g.Nodes) > 0 {
		seen := map[string]bool{g.Nodes[0].Name: true}
		work := []string{g.Nodes[0].Name}
		for len(work) > 0 {
			x := work[len(work)-1]
			work = work[:len(work)-1]
			for k := range g.Links {
				if k[0] == x && !seen[k[1]] {
					seen[k[1]] = true
					work = append(work, k[1])
				}
			}
		}
		for _, n := range g.Nodes {
			if !seen[n.Name] {
				return domains.Diagnostic(DiagCode, n.Span, "%s: node %s is not connected to %s", g.Decl, n.Name, g.Nodes[0].Name)
			}
		}
	}
	tasks := map[string]bool{}
	for _, t := range g.Tasks {
		tasks[t.Name] = true
	}
	for _, t := range g.Tasks {
		for _, d := range t.Deps {
			if !tasks[d] {
				return domains.Diagnostic(DiagCode, t.Span, "%s: service %s reads undeclared service %s", g.Decl, t.Name, d)
			}
		}
		if p, ok := g.Pins[t.Name]; ok && !names[p] {
			return domains.Diagnostic(DiagCode, t.Span, "%s: service %s is pinned to undeclared node %s", g.Decl, t.Name, p)
		}
	}
	return nil
}

func (g Program) linkKeys() [][2]string {
	keys := make([][2]string, 0, len(g.Links))
	for k := range g.Links {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i][0]+"\x00"+keys[i][1] < keys[j][0]+"\x00"+keys[j][1] })
	return keys
}

// paths computes all-pairs shortest latency with the bottleneck
// bandwidth of that path (Floyd–Warshall, O(V³)).
func (g Program) paths() (map[[2]string]int64, map[[2]string]int64) {
	lat := map[[2]string]int64{}
	bw := map[[2]string]int64{}
	for _, a := range g.Nodes {
		for _, b := range g.Nodes {
			k := [2]string{a.Name, b.Name}
			if a.Name == b.Name {
				lat[k], bw[k] = 0, math.MaxInt64
			} else if l, ok := g.Links[k]; ok {
				lat[k], bw[k] = l.Latency, l.Bandwidth
			} else {
				lat[k], bw[k] = math.MaxInt64/4, 0
			}
		}
	}
	for _, m := range g.Nodes {
		for _, a := range g.Nodes {
			for _, b := range g.Nodes {
				am, mb, ab := [2]string{a.Name, m.Name}, [2]string{m.Name, b.Name}, [2]string{a.Name, b.Name}
				if lat[am]+lat[mb] < lat[ab] {
					lat[ab] = lat[am] + lat[mb]
					bw[ab] = min(bw[am], bw[mb])
				}
			}
		}
	}
	return lat, bw
}

func (g Program) task(name string) Task {
	for _, t := range g.Tasks {
		if t.Name == name {
			return t
		}
	}
	return Task{}
}

func (g Program) node(name string) Node {
	for _, n := range g.Nodes {
		if n.Name == name {
			return n
		}
	}
	return Node{}
}

// Latencies computes each task's completion latency under a placement:
// max over dependencies of (their latency + path latency + transfer
// time) plus compute time ops/speed.
func (g Program) Latencies(place map[string]string) (map[string]int64, error) {
	lat, bw := g.paths()
	done := map[string]int64{}
	var visit func(t Task, depth int) (int64, error)
	byName := map[string]Task{}
	for _, t := range g.Tasks {
		byName[t.Name] = t
	}
	visit = func(t Task, depth int) (int64, error) {
		if v, ok := done[t.Name]; ok {
			return v, nil
		}
		if depth > len(g.Tasks) {
			return 0, domains.Diagnostic(DiagCode, t.Span, "%s: the service graph has a cycle through %s", g.Decl, t.Name)
		}
		var start int64
		for _, d := range t.Deps {
			dt, ok := byName[d]
			if !ok {
				return 0, domains.Diagnostic(DiagCode, t.Span, "%s: %s reads undeclared service %s", g.Decl, t.Name, d)
			}
			end, err := visit(dt, depth+1)
			if err != nil {
				return 0, err
			}
			k := [2]string{place[d], place[t.Name]}
			xfer := int64(0)
			if place[d] != place[t.Name] {
				if bw[k] == 0 {
					return 0, domains.Diagnostic(DiagCode, t.Span, "%s: no path %s→%s for the input of %s", g.Decl, k[0], k[1], t.Name)
				}
				xfer = lat[k] + (dt.OutBytes+bw[k]-1)/bw[k]
			}
			start = max(start, end+xfer)
		}
		n := g.node(place[t.Name])
		v := start + (t.Ops+n.Speed-1)/n.Speed
		done[t.Name] = v
		return v, nil
	}
	for _, t := range g.Tasks {
		if _, err := visit(t, 0); err != nil {
			return nil, err
		}
	}
	return done, nil
}

// Feasible checks capacities, pins and QoS bounds of a placement
// ("placement-verify").
func (g Program) Feasible(place map[string]string) error { return g.feasible(place, "") }

// feasible checks a placement, exempting one task from its pin (a standby
// replaces a pinned task exactly when its pinned node has failed).
func (g Program) feasible(place map[string]string, unpinned string) error {
	load := map[string]int64{}
	for _, t := range g.Tasks {
		n, ok := place[t.Name]
		if !ok {
			return fmt.Errorf("edge: %s: %s unplaced", g.Decl, t.Name)
		}
		if p, pinned := g.Pins[t.Name]; pinned && p != n && t.Name != unpinned {
			return fmt.Errorf("edge: %s: %s pinned to %s, placed on %s", g.Decl, t.Name, p, n)
		}
		load[n] += t.Ops
	}
	for n, l := range load {
		if l > g.node(n).Capacity {
			return fmt.Errorf("edge: %s: node %s overloaded (%d > %d)", g.Decl, n, l, g.node(n).Capacity)
		}
	}
	lat, err := g.Latencies(place)
	if err != nil {
		return err
	}
	for t, bound := range g.QoS {
		if lat[t] > bound {
			return fmt.Errorf("edge: %s: %s completes at %dµs, QoS bound %dµs", g.Decl, t, lat[t], bound)
		}
	}
	return nil
}

// Energy of a placement: Σ compute time · node power.
func (g Program) Energy(place map[string]string) int64 {
	var e int64
	for _, t := range g.Tasks {
		n := g.node(place[t.Name])
		e += (t.Ops + n.Speed - 1) / n.Speed * n.MW
	}
	return e
}

// Place searches all placements by backtracking with capacity pruning
// ("qos-solve"); with minimize it returns the energy-optimal feasible
// placement ("energy-place"), otherwise the first feasible one in
// device→fog→cloud preference ("edge-place").
func (g Program) Place(minimize bool) (map[string]string, int64, error) {
	if len(g.Tasks) > 12 {
		return nil, 0, domains.Diagnostic(DiagCode, g.Span, "%s: exact placement is limited to 12 services, the program has %d", g.Decl, len(g.Tasks))
	}
	nodes := append([]Node(nil), g.Nodes...)
	rank := map[string]int{"device": 0, "fog": 1, "cloud": 2}
	sort.SliceStable(nodes, func(i, j int) bool { return rank[nodes[i].Tier] < rank[nodes[j].Tier] })
	place := map[string]string{}
	load := map[string]int64{}
	var best map[string]string
	bestE := int64(-1)
	var rec func(i int) bool
	rec = func(i int) bool {
		if i == len(g.Tasks) {
			if g.Feasible(place) != nil {
				return false
			}
			e := g.Energy(place)
			if bestE < 0 || e < bestE {
				best, bestE = map[string]string{}, e
				for k, v := range place {
					best[k] = v
				}
			}
			return !minimize
		}
		t := g.Tasks[i]
		for _, n := range nodes {
			if p, ok := g.Pins[t.Name]; ok && p != n.Name {
				continue
			}
			if load[n.Name]+t.Ops > n.Capacity {
				continue
			}
			place[t.Name] = n.Name
			load[n.Name] += t.Ops
			stop := rec(i + 1)
			load[n.Name] -= t.Ops
			delete(place, t.Name)
			if stop {
				return true
			}
		}
		return false
	}
	rec(0)
	if best == nil {
		return nil, 0, domains.Diagnostic(DiagCode, g.Span, "%s: no placement satisfies the capacities, pins and deadlines", g.Decl)
	}
	return best, bestE, nil
}

// Tiers partitions a placement by tier.
func (g Program) Tiers(place map[string]string) map[string][]string {
	out := map[string][]string{}
	for t, n := range place {
		tier := g.node(n).Tier
		out[tier] = append(out[tier], t)
	}
	for k := range out {
		sort.Strings(out[k])
	}
	return out
}

// Failover plans standby placements ("failover-plan"): for every node
// that hosts shadowed tasks, re-place those tasks on other nodes so that
// the whole placement stays feasible when that node fails; the failover
// bound is the link latency from primary to standby.
func (g Program) Failover(place map[string]string) (map[string]string, map[string]int64, error) {
	lat, _ := g.paths()
	standby := map[string]string{}
	bound := map[string]int64{}
	var shadowed []string
	for t := range g.Shadows {
		shadowed = append(shadowed, t)
	}
	sort.Strings(shadowed)
	for _, t := range shadowed {
		primary, ok := place[t]
		if !ok {
			return nil, nil, domains.Diagnostic(DiagCode, g.Span, "%s: shadowed %s is unplaced", g.Decl, t)
		}
		found := false
		for _, n := range g.Nodes {
			if n.Name == primary {
				continue
			}
			trial := map[string]string{}
			for k, v := range place {
				trial[k] = v
			}
			trial[t] = n.Name
			if g.feasible(trial, t) == nil {
				standby[t], bound[t] = n.Name, lat[[2]string{primary, n.Name}]
				found = true
				break
			}
		}
		if !found {
			return nil, nil, domains.Diagnostic(DiagCode, g.task(t).Span, "%s: no standby node for %s keeps every deadline when %s fails", g.Decl, t, primary)
		}
	}
	return standby, bound, nil
}

// CheckReplicas verifies shadow replica consistency ("shadow-replica-
// check"): the shadow syncs sequence numbers in order without gaps, a
// commit of seq requires the shadow to have synced it (synchronous
// replication), and after failover the shadow holds every committed write.
func (g Program) CheckReplicas() (map[string]int64, error) {
	synced := map[string]int64{}
	committed := map[string]int64{}
	for _, e := range g.History {
		switch e.Kind {
		case "Sync":
			if e.Seq != synced[e.Task]+1 {
				return nil, domains.Diagnostic(DiagCode, e.Span, "%s: the shadow of %s syncs write %d after %d", g.Decl, e.Task, e.Seq, synced[e.Task])
			}
			synced[e.Task] = e.Seq
		case "Commit":
			if e.Seq > synced[e.Task] {
				return nil, domains.Diagnostic(DiagCode, e.Span, "%s: %s commits write %d before its shadow has it", g.Decl, e.Task, e.Seq)
			}
			committed[e.Task] = max(committed[e.Task], e.Seq)
		case "Failover":
			if synced[e.Task] < committed[e.Task] {
				return nil, domains.Diagnostic(DiagCode, e.Span, "%s: the failover of %s would lose committed writes", g.Decl, e.Task)
			}
		}
	}
	return synced, nil
}
