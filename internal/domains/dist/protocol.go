package dist

import (
	"fmt"
	"math/bits"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/tla"
	"hilang/internal/ir"
)

// Protocol is the module's replicated state machine, written in HILANG and
// evaluated by the view's CORE evaluator (TLA+-style: a state is a value of
// the module's data):
//
//	init : State                       the initial state (a constant)
//	step : State -> Nat -> State       action k (a disabled action returns its state)
//	actions : Nat                      the number of actions
//	actor : Nat -> Nat                 the replica (0 … n−1) performing action k
//	decision : State -> Nat -> Int     replica r's decided value, 0 while undecided
//
// with, optionally, `adversary(byz, k)` — byz : State -> Nat -> Nat ->
// State, action j < k of a Byzantine replica r, e.g. an equivocating vote —
// `network(env, k)` — env : State -> Nat -> State, the network faults
// (loss, duplication, reordering) of the realistic model — and
// `candidate(inv)` — inv : State -> Bool — the candidate invariants.
//
// The checker adds the faults of the declared model as transitions: under
// Crash faults up to f replicas stop (their actions are disabled from then
// on); under Byzantine faults up to f replicas are corrupted, keep their
// protocol actions and gain the adversary's.
type Protocol struct {
	Span       ir.Span
	Init       domains.Value
	Step       string
	Actions    int64
	Actor      string
	Decision   string
	Adversary  string
	AdvActions int64
	Env        string
	EnvActions int64
	EnvSpan    ir.Span
	Candidates []Candidate
	view       *domains.View
}

// Candidate is a candidate invariant.
type Candidate struct {
	Name string
	Span ir.Span
}

func global(v domains.Value) (string, bool) { return v.Name, v.Kind == domains.VGlobal }

func count(v domains.Value) (int64, bool) {
	return v.Int, (v.Kind == domains.VNat || v.Kind == domains.VInt) && v.Int >= 0
}

func (m *Model) protocolEvent(v *domains.View, decl string, ev domains.Event) error {
	vs := ev.Values
	bad := func(shape string) error {
		return domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %s", decl, ev.Op, shape)
	}
	if m.Protocol == nil {
		m.Protocol = &Protocol{view: v}
	}
	p := m.Protocol
	switch ev.Op {
	case "machine":
		if p.Step != "" {
			return domains.Diagnostic(DiagCode, ev.Span, "%s: a second machine", decl)
		}
		ok := len(vs) == 5 && vs[0].Kind == domains.VCtor
		var step, actor, decision string
		var n int64
		if ok {
			var ok1, ok2, ok3, ok4 bool
			step, ok1 = global(vs[1])
			n, ok2 = count(vs[2])
			actor, ok3 = global(vs[3])
			decision, ok4 = global(vs[4])
			ok = ok1 && ok2 && ok3 && ok4
		}
		if !ok {
			return bad("a constant initial state, the step function, the number of actions, the actor function and the decision function")
		}
		p.Span, p.Init, p.Step, p.Actions, p.Actor, p.Decision = ev.Span, vs[0], step, n, actor, decision
	case "adversary", "network":
		fn, ok := "", len(vs) == 2
		var n int64
		if ok {
			var ok2 bool
			fn, ok = global(vs[0])
			n, ok2 = count(vs[1])
			ok = ok && ok2
		}
		if !ok {
			return bad("a fault function and its number of actions")
		}
		if ev.Op == "adversary" {
			p.Adversary, p.AdvActions = fn, n
		} else {
			p.Env, p.EnvActions, p.EnvSpan = fn, n, ev.Span
		}
	case "candidate":
		fn, ok := "", len(vs) == 1
		if ok {
			fn, ok = global(vs[0])
		}
		if !ok {
			return bad("a predicate on states")
		}
		p.Candidates = append(p.Candidates, Candidate{Name: fn, Span: ev.Span})
	}
	return nil
}

// MaxStates bounds an exploration.
const MaxStates = 1 << 18

// node is an explored state: the protocol state and the faulty replicas.
type node struct {
	st     domains.Value
	faulty uint64
	parent int
	label  string // the transition from the parent
	succ   []edge
}

type edge struct {
	to      int
	correct bool // a protocol action of a correct replica
}

// Graph is an explored transition system.
type Graph struct {
	nodes []node
}

// States is the number of explored states.
func (g *Graph) States() int { return len(g.nodes) }

func (m Model) nat(k int64) domains.Value { return domains.Value{Kind: domains.VNat, Int: k} }

func (m Model) apply(fn string, args ...domains.Value) (domains.Value, error) {
	p := m.Protocol
	out, ok := tla.Apply(p.view, fn, args...)
	if !ok {
		parts := make([]string, len(args))
		for i, a := range args {
			parts[i] = tla.Show(a)
		}
		return domains.Value{}, domains.Diagnostic(DiagCode, p.Span, "%s: %s does not evaluate on %s", m.Decl, fn, strings.Join(parts, " "))
	}
	return out, nil
}

func (m Model) state(fn string, args ...domains.Value) (domains.Value, error) {
	out, err := m.apply(fn, args...)
	if err == nil && out.Kind != domains.VCtor {
		err = domains.Diagnostic(DiagCode, m.Protocol.Span, "%s: %s returns %s, not a state", m.Decl, fn, tla.Show(out))
	}
	return out, err
}

// actors evaluates the actor of every action ("fault-model-typecheck"
// requires each to name a replica of the cluster).
func (m Model) actors() ([]int, error) {
	p := m.Protocol
	out := make([]int, p.Actions)
	for k := range p.Actions {
		r, err := m.apply(p.Actor, m.nat(k))
		if err != nil {
			return nil, err
		}
		if (r.Kind != domains.VNat && r.Kind != domains.VInt) || r.Int < 0 || r.Int >= int64(m.Replicas) {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: action %d is performed by %s, not one of the %d replicas", m.Decl, k, tla.Show(r), m.Replicas)
		}
		out[k] = int(r.Int)
	}
	return out, nil
}

// decisions evaluates every replica's decision.
func (m Model) decisions(st domains.Value) ([]int64, error) {
	out := make([]int64, m.Replicas)
	for r := range m.Replicas {
		d, err := m.apply(m.Protocol.Decision, st, m.nat(int64(r)))
		if err != nil {
			return nil, err
		}
		if d.Kind != domains.VInt && d.Kind != domains.VNat {
			return nil, domains.Diagnostic(DiagCode, m.Protocol.Span, "%s: %s returns %s, not a value", m.Decl, m.Protocol.Decision, tla.Show(d))
		}
		out[r] = d.Int
	}
	return out, nil
}

// TypecheckProtocol checks the protocol against the declared fault model:
// every action belongs to a replica of the cluster, the decision function
// is defined on the initial state with every replica undecided, and a
// Byzantine fault model declares what a corrupted replica may do.
func (m Model) TypecheckProtocol() error {
	p := m.Protocol
	if p == nil {
		return nil
	}
	if m.Replicas == 0 {
		return domains.Diagnostic(DiagCode, p.Span, "%s: a protocol without a cluster configuration", m.Decl)
	}
	if m.Replicas > 64 {
		return domains.Diagnostic(DiagCode, m.Span, "%s: the model checker explores at most 64 replicas", m.Decl)
	}
	if _, err := m.actors(); err != nil {
		return err
	}
	ds, err := m.decisions(p.Init)
	if err != nil {
		return err
	}
	for r, d := range ds {
		if d != 0 {
			return domains.Diagnostic(DiagCode, p.Span, "%s: replica %d has decided %d in the initial state", m.Decl, r, d)
		}
	}
	if m.FaultKind == "byzantine" && p.Adversary == "" {
		return domains.Diagnostic(DiagCode, p.Span, "%s: a Byzantine fault model needs the adversary's actions", m.Decl)
	}
	if m.FaultKind != "byzantine" && p.Adversary != "" {
		return domains.Diagnostic(DiagCode, p.Span, "%s: adversary actions under a %s fault model", m.Decl, m.FaultKind)
	}
	return nil
}

// Explore builds the reachable transition system under the fault model,
// with the network faults when network is set, checking agreement in
// every state: crash faults require uniform agreement (no two replicas
// ever decide differently), Byzantine faults agreement among the correct
// replicas. A violation is reported with the shortest trace reaching it.
func (m Model) Explore(network bool) (*Graph, error) {
	if err := m.TypecheckProtocol(); err != nil {
		return nil, err
	}
	p := m.Protocol
	actors, err := m.actors()
	if err != nil {
		return nil, err
	}
	g := &Graph{nodes: []node{{st: p.Init, parent: -1}}}
	index := map[string]int{key(p.Init, 0): 0}
	byz := m.FaultKind == "byzantine"
	for i := 0; i < len(g.nodes); i++ {
		n := g.nodes[i]
		if err := m.agreement(g, i, byz); err != nil {
			return nil, err
		}
		add := func(st domains.Value, faulty uint64, label string, correct bool) error {
			k := key(st, faulty)
			j, seen := index[k]
			if !seen {
				if len(g.nodes) >= MaxStates {
					return domains.Diagnostic(DiagCode, p.Span, "%s: more than %d reachable states", m.Decl, MaxStates)
				}
				j = len(g.nodes)
				index[k] = j
				g.nodes = append(g.nodes, node{st: st, faulty: faulty, parent: i, label: label})
			}
			if j != i {
				g.nodes[i].succ = append(g.nodes[i].succ, edge{to: j, correct: correct})
			}
			return nil
		}
		for k := range p.Actions {
			r := actors[k]
			down := n.faulty&(1<<r) != 0
			if down && !byz {
				continue
			}
			st, err := m.state(p.Step, n.st, m.nat(k))
			if err != nil {
				return nil, err
			}
			if err := add(st, n.faulty, fmt.Sprintf("action %d of replica %d", k, r), !down); err != nil {
				return nil, err
			}
		}
		if bits.OnesCount64(n.faulty) < m.Faults {
			verb := "crash"
			if byz {
				verb = "corrupt"
			}
			for r := range m.Replicas {
				if n.faulty&(1<<r) == 0 {
					if err := add(n.st, n.faulty|1<<r, fmt.Sprintf("%s replica %d", verb, r), false); err != nil {
						return nil, err
					}
				}
			}
		}
		if byz {
			for r := range m.Replicas {
				if n.faulty&(1<<r) == 0 {
					continue
				}
				for k := range p.AdvActions {
					st, err := m.state(p.Adversary, n.st, m.nat(int64(r)), m.nat(k))
					if err != nil {
						return nil, err
					}
					if err := add(st, n.faulty, fmt.Sprintf("adversary action %d of replica %d", k, r), false); err != nil {
						return nil, err
					}
				}
			}
		}
		if network {
			for k := range p.EnvActions {
				st, err := m.state(p.Env, n.st, m.nat(k))
				if err != nil {
					return nil, err
				}
				if err := add(st, n.faulty, fmt.Sprintf("network fault %d", k), false); err != nil {
					return nil, err
				}
			}
		}
	}
	return g, nil
}

func key(st domains.Value, faulty uint64) string {
	return tla.Show(st) + "|" + strconv.FormatUint(faulty, 16)
}

// trace renders the shortest path to node i.
func (g *Graph) trace(i int) string {
	var steps []string
	for j := i; j >= 0; j = g.nodes[j].parent {
		s := tla.Show(g.nodes[j].st)
		if g.nodes[j].parent >= 0 {
			s = g.nodes[j].label + " → " + s
		}
		steps = append([]string{s}, steps...)
	}
	return strings.Join(steps, ", ")
}

func (m Model) agreement(g *Graph, i int, byz bool) error {
	n := g.nodes[i]
	ds, err := m.decisions(n.st)
	if err != nil {
		return err
	}
	first := -1
	for r, d := range ds {
		if d == 0 || byz && n.faulty&(1<<r) != 0 {
			continue
		}
		if first < 0 {
			first = r
			continue
		}
		if d != ds[first] {
			return domains.Diagnostic(DiagCode, m.Protocol.Span, "%s: replicas %d and %d decide %d and %d: %s", m.Decl, first, r, ds[first], d, g.trace(i))
		}
	}
	return nil
}

// CheckLiveness proves progress ("liveness-proof"): from every reachable
// state (at most f faults, the idealized network) the correct replicas'
// own actions alone reach a state where every correct replica has decided
// (AG EF decided, by backward reachability over the correct transitions).
// On a finite transition system this is termination of every run that is
// strongly fair to the correct replicas' actions: the states such a run
// visits infinitely often are closed under correct transitions, so they
// contain a decided state, whatever the faulty replicas do meanwhile.
func (m Model) CheckLiveness(g *Graph) (int, error) {
	byz := m.FaultKind == "byzantine"
	good := make([]bool, len(g.nodes))
	rev := make([][]int, len(g.nodes))
	var work []int
	for i, n := range g.nodes {
		for _, e := range n.succ {
			if e.correct {
				rev[e.to] = append(rev[e.to], i)
			}
		}
		ds, err := m.decisions(n.st)
		if err != nil {
			return 0, err
		}
		done := true
		for r, d := range ds {
			if d == 0 && n.faulty&(1<<r) == 0 {
				done = false
			}
		}
		if done {
			good[i] = true
			work = append(work, i)
		}
	}
	decided := len(work)
	for len(work) > 0 {
		j := work[len(work)-1]
		work = work[:len(work)-1]
		for _, i := range rev[j] {
			if !good[i] {
				good[i] = true
				work = append(work, i)
			}
		}
	}
	for i := range g.nodes {
		if !good[i] {
			what := "crashed"
			if byz {
				what = "corrupted"
			}
			return 0, domains.Diagnostic(DiagCode, m.Protocol.Span, "%s: the correct replicas can never all decide after %s (%d %s)", m.Decl, g.trace(i), bits.OnesCount64(g.nodes[i].faulty), what)
		}
	}
	return decided, nil
}

// Houdini is the outcome of invariant synthesis.
type Houdini struct {
	Invariants []string
	Dropped    map[string]string // candidate -> the reachable state refuting it
}

// SynthesizeInvariants runs Houdini (Flanagan and Leino, FME 2001) over the
// exact reachable transition system ("invariant-synth"): a candidate false
// in some reachable state is dropped with that state as its
// counterexample; the survivors hold in every reachable state and are
// closed under every transition, so their conjunction is an inductive
// invariant of the explored system.
func (m Model) SynthesizeInvariants(g *Graph) (Houdini, error) {
	p := m.Protocol
	h := Houdini{Dropped: map[string]string{}}
	for _, c := range p.Candidates {
		alive := true
		for i, n := range g.nodes {
			b, err := m.apply(c.Name, n.st)
			if err != nil {
				return Houdini{}, err
			}
			if b.Kind != domains.VBool {
				return Houdini{}, domains.Diagnostic(DiagCode, c.Span, "%s: candidate %s returns %s, not a Bool", m.Decl, c.Name, tla.Show(b))
			}
			if !b.Bool {
				h.Dropped[c.Name] = g.trace(i)
				alive = false
				break
			}
		}
		if alive {
			h.Invariants = append(h.Invariants, c.Name)
		}
	}
	return h, nil
}
