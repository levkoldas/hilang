package quantum

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Partition assigns wires to processing units ("dqc-partition"): the
// halves of Bell pairs stay on the units they were created for; the other
// wires are balanced (at most ⌈N/K⌉ per unit) minimizing the number of
// two-qubit gates whose operands land on different units. A greedy seed
// places the most-interacting wires together; Kernighan–Lin pairwise
// swaps then improve the cut until no swap helps (Kernighan & Lin, BSTJ
// 1970).
func Partition(c Circuit, units int) ([]int, int) {
	weight := make([][]int, c.N)
	for i := range weight {
		weight[i] = make([]int, c.N)
	}
	for _, g := range c.Gates {
		if g.IsTwoQubit() {
			a, b := g.Qubits[0], g.Qubits[1]
			weight[a][b]++
			weight[b][a]++
		}
	}
	pinned := func(q int) bool { return q < len(c.Units) && c.Units[q] >= 0 }
	free := 0
	for q := range c.N {
		if !pinned(q) {
			free++
		}
	}
	capacity := max(1, (free+units-1)/units)
	part := make([]int, c.N)
	load := make([]int, units)
	for i := range part {
		part[i] = -1
		if pinned(i) {
			part[i] = c.Units[i]
		}
	}
	order := make([]int, 0, c.N)
	for i := range c.N {
		if !pinned(i) {
			order = append(order, i)
		}
	}
	degree := func(q int) int {
		d := 0
		for _, w := range weight[q] {
			d += w
		}
		return d
	}
	sort.SliceStable(order, func(i, j int) bool { return degree(order[i]) > degree(order[j]) })
	for _, q := range order {
		best, bestGain := -1, -1
		for u := range units {
			if load[u] >= capacity {
				continue
			}
			gain := 0
			for r := range c.N {
				if part[r] == u {
					gain += weight[q][r]
				}
			}
			if gain > bestGain || gain == bestGain && load[u] < load[best] {
				best, bestGain = u, gain
			}
		}
		part[q] = best
		load[best]++
	}
	cut := func() int {
		n := 0
		for _, g := range c.Gates {
			if g.IsTwoQubit() && part[g.Qubits[0]] != part[g.Qubits[1]] {
				n++
			}
		}
		return n
	}
	current := cut()
	for improved := true; improved; {
		improved = false
		for _, a := range order {
			for _, b := range order {
				if b <= a || part[a] == part[b] {
					continue
				}
				part[a], part[b] = part[b], part[a]
				if n := cut(); n < current {
					current, improved = n, true
				} else {
					part[a], part[b] = part[b], part[a]
				}
			}
		}
	}
	return part, current
}

// RemoteGate is a two-qubit gate whose operands sit on different units.
type RemoteGate struct {
	Index    int // gate index in the circuit
	From, To int // units of the first and second operand
	Layer    int
}

func remoteGates(c Circuit, part []int) []RemoteGate {
	layers := c.Layers()
	var out []RemoteGate
	for i, g := range c.Gates {
		if g.IsTwoQubit() && part[g.Qubits[0]] != part[g.Qubits[1]] {
			out = append(out, RemoteGate{Index: i, From: part[g.Qubits[0]], To: part[g.Qubits[1]], Layer: layers[i]})
		}
	}
	return out
}

// EPRPair is one entangled pair generated on a link at a time step.
type EPRPair struct {
	Gate int
	Link [2]int
	Step int
}

// ScheduleEPR plans the Bell pairs every remote gate consumes
// ("epr-schedule"): one pair per hop of the shortest path between the
// units, each link producing one pair per time step, as late as possible
// before the gate's layer so stored pairs decohere least; when the link is
// busy the pair moves earlier (or after layer 0, delaying nothing but
// counted as stall). It returns the plan and the total EPR cost.
func ScheduleEPR(c Circuit, part []int, net Network) ([]EPRPair, int, error) {
	busy := map[[3]int]bool{}
	var out []EPRPair
	for _, r := range remoteGates(c, part) {
		hops := net.path(r.From, r.To)
		if hops == nil {
			return nil, 0, fmt.Errorf("quantum: %s: units %d and %d are not connected", c.Decl, r.From, r.To)
		}
		for _, l := range hops {
			step := r.Layer - 1
			for step >= 0 && busy[[3]int{l[0], l[1], step}] {
				step--
			}
			if step < 0 {
				for step = r.Layer; busy[[3]int{l[0], l[1], step}]; step++ {
				}
			}
			busy[[3]int{l[0], l[1], step}] = true
			out = append(out, EPRPair{Gate: r.Index, Link: l, Step: step})
		}
	}
	return out, len(out), nil
}

// path returns the links of a shortest path between units (BFS), or nil
// when b is unreachable.
func (n Network) path(a, b int) [][2]int {
	prev := make([]int, n.Units)
	for i := range prev {
		prev[i] = -1
	}
	prev[a] = a
	queue := []int{a}
	for len(queue) > 0 && prev[b] < 0 {
		u := queue[0]
		queue = queue[1:]
		for v := range n.Units {
			if prev[v] < 0 && n.Links[link(u, v)] {
				prev[v] = u
				queue = append(queue, v)
			}
		}
	}
	if prev[b] < 0 {
		return nil
	}
	var out [][2]int
	for v := b; v != a; v = prev[v] {
		out = append([][2]int{link(prev[v], v)}, out...)
	}
	return out
}

// Op is one step of a lowered distributed program: a gate (with its
// classical control) on a unit, or a classical message.
type Op struct {
	Gate Gate
	Unit int
	Send int // ≥ 0: send this classical bit from Unit to To
	To   int
}

// Lowered is a circuit lowered to local operations, Bell pairs and
// classical messages ("telegate-lower"): Circuit is the lowered circuit
// (the original wires and bits, then two fresh ancillas and two bits per
// remote gate), Ops its operations placed on units with the messages
// between them.
type Lowered struct {
	Circuit   Circuit
	Ops       []Op
	Instances []int // first op index of each remote-gate gadget
}

// LowerTeleGates replaces every remote gate by the TeleGate protocol
// ("telegate-lower", Eisert et al., PRA 62 052317): a Bell pair between the
// units on two fresh ancillas, one local CNOT and measurement on each side,
// two classical bits sent across and Pauli corrections. CZ and SWAP use
// their CNOT decompositions. part places every wire on a unit.
func LowerTeleGates(c Circuit, part []int) (Lowered, error) {
	lc := Circuit{Decl: c.Decl, N: c.N, Bits: c.Bits, Inputs: c.Inputs, Units: slices.Clone(part), Pairs: slices.Clone(c.Pairs),
		Decoders: c.Decoders, Dropped: c.Dropped, Origins: slices.Clone(c.Origins), src: c.src}
	l := Lowered{}
	emit := func(g Gate, unit int) {
		lc.Gates = append(lc.Gates, g)
		l.Ops = append(l.Ops, Op{Gate: g, Unit: unit, Send: -1})
	}
	send := func(bit, from, to int) {
		l.Ops = append(l.Ops, Op{Unit: from, Send: bit, To: to})
	}
	remoteCNOT := func(ctl, tgt int, span ir.Span) {
		ua, ub := part[ctl], part[tgt]
		l.Instances = append(l.Instances, len(l.Ops))
		ea, eb := lc.N, lc.N+1
		lc.N += 2
		lc.Units = append(lc.Units, ua, ub)
		lc.Origins = append(lc.Origins, span, span)
		m1, m2 := lc.Bits, lc.Bits+1
		lc.Bits += 2
		lc.Pairs = append(lc.Pairs, BellPair{A: ua, B: ub, Wires: [2]int{ea, eb}, Span: span})
		emit(Gate{Name: "bell", Qubits: []int{ea, eb}, Span: span}, ua)
		emit(Gate{Name: "cnot", Qubits: []int{ctl, ea}, Span: span}, ua)
		emit(Gate{Name: "measure", Qubits: []int{ea}, Bit: m1, Span: span}, ua)
		send(m1, ua, ub)
		emit(Gate{Name: "x", Qubits: []int{eb}, Cond: &Control{Bit: m1, Value: true}, Span: span}, ub)
		emit(Gate{Name: "cnot", Qubits: []int{eb, tgt}, Span: span}, ub)
		emit(Gate{Name: "h", Qubits: []int{eb}, Span: span}, ub)
		emit(Gate{Name: "measure", Qubits: []int{eb}, Bit: m2, Span: span}, ub)
		send(m2, ub, ua)
		emit(Gate{Name: "z", Qubits: []int{ctl}, Cond: &Control{Bit: m2, Value: true}, Span: span}, ua)
	}
	// The units holding each bit: a classically controlled gate on another
	// unit than the measurement receives the bit first.
	holders := map[int]map[int]bool{}
	for _, g := range c.Gates {
		if g.Cond != nil {
			u := part[g.Qubits[0]]
			if hs := holders[g.Cond.Bit]; !hs[u] {
				for from := range hs {
					send(g.Cond.Bit, from, u)
					break
				}
				hs[u] = true
			}
		}
		if g.Name == "measure" {
			holders[g.Bit] = map[int]bool{part[g.Qubits[0]]: true}
		}
		if !g.IsTwoQubit() || part[g.Qubits[0]] == part[g.Qubits[1]] {
			emit(g, part[g.Qubits[0]])
			continue
		}
		if g.Cond != nil {
			return l, domains.Diagnostic(DiagCode, g.Span, "%s: a classically controlled %s between units %d and %d has no TeleGate lowering", c.Decl, g.Name, part[g.Qubits[0]], part[g.Qubits[1]])
		}
		a, b := g.Qubits[0], g.Qubits[1]
		switch g.Name {
		case "cnot":
			remoteCNOT(a, b, g.Span)
		case "cz":
			emit(Gate{Name: "h", Qubits: []int{b}, Span: g.Span}, part[b])
			remoteCNOT(a, b, g.Span)
			emit(Gate{Name: "h", Qubits: []int{b}, Span: g.Span}, part[b])
		case "swap":
			remoteCNOT(a, b, g.Span)
			remoteCNOT(b, a, g.Span)
			remoteCNOT(a, b, g.Span)
		}
	}
	l.Circuit = lc
	return l, nil
}

// VerifyTeleGate proves the TeleGate gadget implements CNOT: the lowered
// circuit of one remote CNOT is the same channel as the CNOT
// (Equivalent, on its Choi state, every outcome of the gadget's
// measurements summed over).
func VerifyTeleGate() error {
	c := Circuit{Decl: "telegate", N: 2, Inputs: 2, Gates: []Gate{{Name: "cnot", Qubits: []int{0, 1}}}}
	l, err := LowerTeleGates(c, []int{0, 1})
	if err != nil {
		return err
	}
	return Equivalent(c, l.Circuit, []int{}, nil)
}

// VerifyLowering proves that a lowered program implements its circuit
// ("dqc-verify"): small programs by simulation (Equivalent on the whole
// program), larger ones compositionally — local operations appear
// unchanged and in order, every remote gate is replaced by a gadget
// instance on its operands (proved by VerifyTeleGate), each operation runs
// on the unit holding its wires, and every classical bit a unit tests was
// measured there or sent to it before.
func VerifyLowering(c Circuit, part []int, l Lowered) error {
	switch err := Equivalent(c, l.Circuit, identity(c.Bits), nil); {
	case err == nil:
	case errors.Is(err, ErrTooLarge):
		if err := VerifyTeleGate(); err != nil {
			return err
		}
		expected, err := LowerTeleGates(c, part)
		if err != nil {
			return err
		}
		if len(expected.Ops) != len(l.Ops) {
			return fmt.Errorf("quantum: %s: lowered program has %d operations, want %d", c.Decl, len(l.Ops), len(expected.Ops))
		}
		for i := range l.Ops {
			a, b := l.Ops[i], expected.Ops[i]
			if gateKey(a.Gate) != gateKey(b.Gate) || a.Send != b.Send || a.Unit != b.Unit || a.To != b.To {
				return fmt.Errorf("quantum: %s: lowered operation %d differs from the gadget expansion", c.Decl, i)
			}
		}
	default:
		return err
	}
	units := 0
	for _, u := range l.Circuit.Units {
		units = max(units, u+1)
	}
	for _, o := range l.Ops {
		units = max(units, o.Unit+1, o.To+1)
	}
	known := make([]map[int]bool, units)
	for i := range known {
		known[i] = map[int]bool{}
	}
	for i, o := range l.Ops {
		if o.Send >= 0 {
			if !known[o.Unit][o.Send] {
				return fmt.Errorf("quantum: %s: operation %d sends bit %d its unit %d does not hold", c.Decl, i, o.Send, o.Unit)
			}
			known[o.To][o.Send] = true
			continue
		}
		for _, q := range o.Gate.Qubits {
			if o.Gate.Name != "bell" && l.Circuit.Units[q] != o.Unit {
				return fmt.Errorf("quantum: %s: operation %d acts on wire %d of unit %d from unit %d", c.Decl, i, q, l.Circuit.Units[q], o.Unit)
			}
		}
		if o.Gate.Cond != nil && !known[o.Unit][o.Gate.Cond.Bit] {
			return fmt.Errorf("quantum: %s: operation %d on unit %d tests bit %d it never received", c.Decl, i, o.Unit, o.Gate.Cond.Bit)
		}
		if o.Gate.Name == "measure" {
			known[o.Unit][o.Gate.Bit] = true
		}
	}
	return nil
}

func identity(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

func gateKey(g Gate) string {
	return fmt.Sprint(g.Name, g.Qubits, g.Bit, g.Cond)
}

// MapTopology assigns logical units to physical units ("topology-map")
// minimizing Σ traffic(i, j) · distance(φ(i), φ(j)): exhaustively over all
// permutations for up to 8 units, else by pairwise-swap descent.
func MapTopology(c Circuit, part []int, net Network) ([]int, int) {
	k := net.Units
	traffic := make([][]int, k)
	for i := range traffic {
		traffic[i] = make([]int, k)
	}
	for _, r := range remoteGates(c, part) {
		traffic[r.From][r.To]++
		traffic[r.To][r.From]++
	}
	dist := net.Distances()
	cost := func(phi []int) int {
		s := 0
		for i := range k {
			for j := i + 1; j < k; j++ {
				s += traffic[i][j] * dist[phi[i]][phi[j]]
			}
		}
		return s
	}
	phi := make([]int, k)
	for i := range phi {
		phi[i] = i
	}
	best := append([]int(nil), phi...)
	bestCost := cost(phi)
	if k <= 8 {
		var permute func(int)
		permute = func(i int) {
			if i == k {
				if c := cost(phi); c < bestCost {
					bestCost = c
					copy(best, phi)
				}
				return
			}
			for j := i; j < k; j++ {
				phi[i], phi[j] = phi[j], phi[i]
				permute(i + 1)
				phi[i], phi[j] = phi[j], phi[i]
			}
		}
		permute(0)
		return best, bestCost
	}
	for improved := true; improved; {
		improved = false
		for i := range k {
			for j := i + 1; j < k; j++ {
				best[i], best[j] = best[j], best[i]
				if c := cost(best); c < bestCost {
					bestCost, improved = c, true
				} else {
					best[i], best[j] = best[j], best[i]
				}
			}
		}
	}
	return best, bestCost
}

// NodePrograms emits the per-unit instruction streams of a lowered program
// ("network-program-lower"), in the style of QNodeOS: local gates, Bell-pair
// requests, measurements into classical registers, and send/receive pairs.
func NodePrograms(l Lowered, units int) [][]string {
	out := make([][]string, units)
	for _, o := range l.Ops {
		qs := make([]string, len(o.Gate.Qubits))
		for i, q := range o.Gate.Qubits {
			qs[i] = fmt.Sprint("q", q)
		}
		guard := ""
		if c := o.Gate.Cond; c != nil {
			guard = fmt.Sprintf("if c%d=%d ", c.Bit, map[bool]int{false: 0, true: 1}[c.Value])
		}
		switch {
		case o.Send >= 0:
			out[o.Unit] = append(out[o.Unit], fmt.Sprintf("send c%d -> unit%d", o.Send, o.To))
			out[o.To] = append(out[o.To], fmt.Sprintf("recv c%d <- unit%d", o.Send, o.Unit))
		case o.Gate.Name == "bell":
			a, b := l.Circuit.Units[o.Gate.Qubits[0]], l.Circuit.Units[o.Gate.Qubits[1]]
			out[a] = append(out[a], fmt.Sprintf("epr %s <-> unit%d", qs[0], b))
			out[b] = append(out[b], fmt.Sprintf("epr %s <-> unit%d", qs[1], a))
		case o.Gate.Name == "measure":
			out[o.Unit] = append(out[o.Unit], fmt.Sprintf("%smeasure %s -> c%d", guard, qs[0], o.Gate.Bit))
		default:
			out[o.Unit] = append(out[o.Unit], guard+o.Gate.Name+" "+strings.Join(qs, ","))
		}
	}
	return out
}

// CheckBellProtocol verifies the entanglement discipline of a distributed
// circuit ("bell-protocol-check"): every Bell pair joins two different
// units connected by a path of links, and neither half is left dangling —
// each is measured or returned, never dropped (no-cloning makes a dropped
// half unrecoverable entanglement).
func CheckBellProtocol(c Circuit, net Network) error {
	for _, p := range c.Pairs {
		if p.A == p.B {
			return domains.Diagnostic(DiagCode, p.Span, "%s: a Bell pair within unit %d", c.Decl, p.A)
		}
		if p.A >= net.Units || p.B >= net.Units || net.path(p.A, p.B) == nil {
			return domains.Diagnostic(DiagCode, p.Span, "%s: units %d and %d have no path of links for a Bell pair", c.Decl, p.A, p.B)
		}
		for _, w := range p.Wires {
			if slices.Contains(c.Dropped, w) {
				return domains.Diagnostic(DiagCode, p.Span, "%s: the half of the Bell pair at unit %d is never measured or returned", c.Decl, c.Units[w])
			}
		}
	}
	return nil
}

// VerifyNodePrograms proves the distributed program the units run
// ("dqc-verify"): each unit is a sequential process over its own wires —
// local gates, measurements into its classical registers, EPR generation
// (a rendezvous with the peer unit's matching half) and sends and receives
// over point-to-point FIFO channels — composed in parallel (CSP). The
// processes are straight-line and the channels FIFO, so the network is a
// Kahn process network and every fair schedule reaches the same final
// state: running one to completion proves it deadlock-free. Along the
// run the Hoare conditions of every step are checked: a gate acts only on
// wires of its unit, a classically controlled gate tests a bit its unit
// holds (measured there or received), a send sends a bit the sender holds
// and a receive gets the bit it expects. The run's gates, read in firing
// order, are l.Circuit's gates with each wire's operations in the same
// order, so the network computes the lowered circuit (VerifyLowering
// proves that one implements c). It returns the number of steps.
func VerifyNodePrograms(c Circuit, l Lowered) (int, error) {
	units := 0
	for _, u := range l.Circuit.Units {
		units = max(units, u+1)
	}
	for _, o := range l.Ops {
		units = max(units, o.Unit+1, o.To+1)
	}
	type step struct {
		op   int  // index into l.Ops
		recv bool // the receiving side of a send
		half int  // epr: the half (0 or 1) this unit holds
	}
	procs := make([][]step, units)
	for i, o := range l.Ops {
		switch {
		case o.Send >= 0:
			procs[o.Unit] = append(procs[o.Unit], step{op: i})
			procs[o.To] = append(procs[o.To], step{op: i, recv: true})
		case o.Gate.Name == "bell":
			a, b := l.Circuit.Units[o.Gate.Qubits[0]], l.Circuit.Units[o.Gate.Qubits[1]]
			procs[a] = append(procs[a], step{op: i})
			procs[b] = append(procs[b], step{op: i, half: 1})
		default:
			procs[o.Unit] = append(procs[o.Unit], step{op: i})
		}
	}
	pc := make([]int, units)
	held := make([]map[int]bool, units)
	for u := range held {
		held[u] = map[int]bool{}
	}
	channels := map[[2]int][]int{}
	var fired []Gate
	steps := 0
	for progress := true; progress; {
		progress = false
		for u := range units {
		run:
			for pc[u] < len(procs[u]) {
				s := procs[u][pc[u]]
				o := l.Ops[s.op]
				switch {
				case o.Send >= 0 && !s.recv:
					if !held[u][o.Send] {
						return steps, fmt.Errorf("quantum: %s: unit %d sends bit %d it does not hold", c.Decl, u, o.Send)
					}
					ch := [2]int{u, o.To}
					channels[ch] = append(channels[ch], o.Send)
				case o.Send >= 0:
					ch := [2]int{o.Unit, u}
					if len(channels[ch]) == 0 {
						break run
					}
					if got := channels[ch][0]; got != o.Send {
						return steps, fmt.Errorf("quantum: %s: unit %d expects bit %d from unit %d and receives bit %d", c.Decl, u, o.Send, o.Unit, got)
					}
					channels[ch] = channels[ch][1:]
					held[u][o.Send] = true
				case o.Gate.Name == "bell":
					a, b := l.Circuit.Units[o.Gate.Qubits[0]], l.Circuit.Units[o.Gate.Qubits[1]]
					peer := b
					if s.half == 1 {
						peer = a
					}
					// The rendezvous fires from the first half once the peer
					// waits at the matching half.
					if s.half == 1 || pc[peer] >= len(procs[peer]) || procs[peer][pc[peer]].op != s.op {
						break run
					}
					pc[peer]++
					fired = append(fired, o.Gate)
				default:
					for _, q := range o.Gate.Qubits {
						if l.Circuit.Units[q] != u {
							return steps, fmt.Errorf("quantum: %s: unit %d acts on wire %d of unit %d", c.Decl, u, q, l.Circuit.Units[q])
						}
					}
					if cond := o.Gate.Cond; cond != nil && !held[u][cond.Bit] {
						return steps, fmt.Errorf("quantum: %s: unit %d tests bit %d before it holds it", c.Decl, u, cond.Bit)
					}
					if o.Gate.Name == "measure" {
						held[u][o.Gate.Bit] = true
					}
					fired = append(fired, o.Gate)
				}
				pc[u]++
				steps++
				progress = true
			}
		}
	}
	for u := range units {
		if pc[u] < len(procs[u]) {
			o := l.Ops[procs[u][pc[u]].op]
			what := o.Gate.Name
			if o.Send >= 0 {
				what = fmt.Sprintf("message of bit %d", o.Send)
			}
			return steps, fmt.Errorf("quantum: %s: the network deadlocks with unit %d waiting at its %s", c.Decl, u, what)
		}
	}
	perWire := func(gs []Gate) map[int][]string {
		out := map[int][]string{}
		for _, g := range gs {
			for _, q := range g.Qubits {
				out[q] = append(out[q], gateKey(g))
			}
		}
		return out
	}
	got, want := perWire(fired), perWire(l.Circuit.Gates)
	for q, w := range want {
		if !slices.Equal(got[q], w) {
			return steps, fmt.Errorf("quantum: %s: the network applies %v to wire %d, the lowered circuit %v", c.Decl, got[q], q, w)
		}
	}
	return steps, nil
}
