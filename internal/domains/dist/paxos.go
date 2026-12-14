// Package dist implements the distributed-protocol verification passes of
// §50.2 on single-decree consensus (Paxos/Raft's agreement core), checked
// by exhaustive explicit-state model checking of bounded instances.
//
// A protocol is the typed trace of a declaration:
//
//	cluster(c)               c : std::consensus::Consensus F Agreement, `Cluster n f`;
//	                         F is Crash or Byzantine, the quorum is n − f
//	assumes(x), guarantee(x), trusted(x)   interface contracts (constructors)
//	invoke(client, access, value), respond(client, value)   client history
//	                         (access a Read or Write constructor)
//	commit(index, value)     implementation log commits
package dist

import (
	"fmt"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

type Model struct {
	Decl       string
	Span       ir.Span // the cluster configuration
	Replicas   int
	Quorum     int
	FaultKind  string
	Faults     int
	Assumes    []Contract
	Guarantees map[string]bool
	Trusted    map[string]bool
	History    []Event
	Commits    []Commit
}

// Contract is an interface assumption or guarantee.
type Contract struct {
	Name string
	Span ir.Span
}

// Commit is one implementation log commit.
type Commit struct {
	Index, Value int64
	Span         ir.Span
}

type Event struct {
	Client int64
	Kind   string // invoke-read, invoke-write, respond
	Value  int64
	Span   ir.Span
}

// DiagCode is the diagnostic code of the distributed-protocol checks.
const DiagCode = "domain-dist"

const consensusType = "std::consensus::Consensus"

func intValue(v domains.Value) (int64, bool) {
	return v.Int, v.Kind == domains.VInt || v.Kind == domains.VNat
}

func ctorName(v domains.Value) (string, bool) {
	return v.Name, v.Kind == domains.VCtor && len(v.Fields) == 0
}

// Extract reads every consensus model.
func Extract(p *domains.View) ([]Model, error) {
	var out []Model
	for _, t := range p.Traces {
		m := Model{Decl: t.Decl, Span: t.Span, Guarantees: map[string]bool{}, Trusted: map[string]bool{}}
		active := false
		for _, ev := range t.Events {
			bad := func(shape string) error {
				return domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %s", t.Decl, ev.Op, shape)
			}
			vs := ev.Values
			switch ev.Op {
			case "cluster":
				if len(vs) != 1 || vs[0].Kind != domains.VCtor || len(vs[0].Fields) != 2 || len(vs[0].Params) != 2 {
					return nil, bad("a constant std::consensus Cluster")
				}
				n, ok1 := intValue(vs[0].Fields[0])
				f, ok2 := intValue(vs[0].Fields[1])
				if !ok1 || !ok2 {
					return nil, bad("a constant std::consensus Cluster")
				}
				fault := vs[0].Params[0]
				switch {
				case fault.Kind == core.KCon && fault.Name == "std::consensus::Crash":
					m.FaultKind = "crash"
				case fault.Kind == core.KCon && fault.Name == "std::consensus::Byzantine":
					m.FaultKind = "byzantine"
				default:
					return nil, domains.Diagnostic(DiagCode, vs[0].Span, "%s: fault model %v is not Crash or Byzantine", t.Decl, fault)
				}
				m.Replicas, m.Faults, m.Quorum, m.Span = int(n), int(f), int(n-f), vs[0].Span
			case "assumes", "guarantee", "trusted":
				name, ok := "", len(vs) == 1
				if ok {
					name, ok = ctorName(vs[0])
				}
				if !ok {
					return nil, bad("a contract constructor")
				}
				switch ev.Op {
				case "assumes":
					m.Assumes = append(m.Assumes, Contract{Name: name, Span: ev.Span})
				case "guarantee":
					m.Guarantees[name] = true
				default:
					m.Trusted[name] = true
				}
			case "invoke":
				if len(vs) != 3 {
					return nil, bad("a client, an access and a value")
				}
				c, ok1 := intValue(vs[0])
				access, ok2 := ctorName(vs[1])
				v, ok3 := intValue(vs[2])
				if !ok1 || !ok2 || !ok3 {
					return nil, bad("a client, an access and a value")
				}
				m.History = append(m.History, Event{Client: c, Kind: "invoke-" + strings.ToLower(access), Value: v, Span: ev.Span})
			case "respond", "commit":
				if len(vs) != 2 {
					return nil, bad("two integers")
				}
				a, ok1 := intValue(vs[0])
				b, ok2 := intValue(vs[1])
				if !ok1 || !ok2 {
					return nil, bad("two integers")
				}
				if ev.Op == "respond" {
					m.History = append(m.History, Event{Client: a, Kind: "respond", Value: b, Span: ev.Span})
				} else {
					m.Commits = append(m.Commits, Commit{Index: a, Value: b, Span: ev.Span})
				}
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, m)
		}
	}
	return out, nil
}

// CheckFaultModel checks the replication degree against the fault model
// ("fault-model-typecheck"): crash and omission faults need n ≥ 2f + 1 and
// a quorum of more than half; Byzantine faults need n ≥ 3f + 1 and quorums
// of at least 2f + 1; a quorum must stay reachable with f replicas down.
func (m Model) CheckFaultModel() error {
	n, q, f := m.Replicas, m.Quorum, m.Faults
	if n < 1 || q < 1 || q > n {
		return domains.Diagnostic(DiagCode, m.Span, "%s: %d replicas with quorum %d", m.Decl, n, q)
	}
	switch m.FaultKind {
	case "crash", "omission", "":
		if n < 2*f+1 || 2*q <= n {
			return domains.Diagnostic(DiagCode, m.Span, "%s: %s faults f=%d need n ≥ 2f+1 replicas and a majority quorum, the cluster has %d", m.Decl, m.FaultKind, f, n)
		}
	case "byzantine":
		if n < 3*f+1 || q < 2*f+1 {
			return domains.Diagnostic(DiagCode, m.Span, "%s: Byzantine f=%d needs n ≥ 3f+1 replicas and a quorum ≥ 2f+1, the cluster has %d", m.Decl, f, n)
		}
	default:
		return domains.Diagnostic(DiagCode, m.Span, "%s: unknown fault model %q", m.Decl, m.FaultKind)
	}
	if n-f < q {
		return domains.Diagnostic(DiagCode, m.Span, "%s: with %d replicas down no quorum of %d remains", m.Decl, f, q)
	}
	return nil
}

// state of bounded single-decree Paxos: per acceptor the highest promised
// ballot and the last accepted (ballot, value); per ballot the value its
// proposer picked (0 = not yet), the set of acceptors that promised and
// the acceptors that accepted. Ballots are 1..B, ballot b belongs to
// proposer b and values are 1..V.
type state struct {
	promised []int8
	accBal   []int8
	accVal   []int8
	proposal []int8
	promises []uint16 // bitmask per ballot
	accepts  []uint16
	crashed  uint16
	lost     uint8 // omission budget used
}

func (s state) key() string {
	var b strings.Builder
	for _, xs := range [][]int8{s.promised, s.accBal, s.accVal, s.proposal} {
		for _, x := range xs {
			b.WriteByte(byte(x + 64))
		}
		b.WriteByte('|')
	}
	for _, xs := range [][]uint16{s.promises, s.accepts} {
		for _, x := range xs {
			fmt.Fprintf(&b, "%x,", x)
		}
		b.WriteByte('|')
	}
	fmt.Fprintf(&b, "%x|%d", s.crashed, s.lost)
	return b.String()
}

func (s state) clone() state {
	c := s
	c.promised = append([]int8(nil), s.promised...)
	c.accBal = append([]int8(nil), s.accBal...)
	c.accVal = append([]int8(nil), s.accVal...)
	c.proposal = append([]int8(nil), s.proposal...)
	c.promises = append([]uint16(nil), s.promises...)
	c.accepts = append([]uint16(nil), s.accepts...)
	return c
}

func popcount(x uint16) int {
	n := 0
	for x != 0 {
		x &= x - 1
		n++
	}
	return n
}

// Bounds of the explored instance.
type Bounds struct {
	Ballots, Values int
	Crashes         int
	Omissions       int
}

// chosen returns the values accepted by a quorum at some ballot.
func (m Model) chosen(s state) map[int8]bool {
	out := map[int8]bool{}
	for b, acc := range s.accepts {
		if popcount(acc) >= m.Quorum {
			out[s.proposal[b]] = true
		}
	}
	return out
}

func (m Model) initial(bd Bounds) state {
	n := m.Replicas
	return state{
		promised: make([]int8, n), accBal: make([]int8, n), accVal: make([]int8, n),
		proposal: make([]int8, bd.Ballots+1), promises: make([]uint16, bd.Ballots+1), accepts: make([]uint16, bd.Ballots+1),
	}
}

// successors enumerates every protocol step: an acceptor promises a ballot
// (phase 1b), a proposer with a promise quorum picks the value of the
// highest accepted ballot among its promisers or any value (phase 2a), an
// acceptor accepts (phase 2b), a replica crashes, or a message is lost.
func (m Model) successors(s state, bd Bounds) []state {
	var out []state
	n := m.Replicas
	for b := 1; b <= bd.Ballots; b++ {
		for a := range n {
			if s.crashed>>a&1 == 1 {
				continue
			}
			if int(s.promised[a]) < b && s.promises[b]>>a&1 == 0 {
				c := s.clone()
				c.promised[a] = int8(b)
				c.promises[b] |= 1 << a
				out = append(out, c)
			}
			if s.proposal[b] != 0 && int(s.promised[a]) <= b && s.accepts[b]>>a&1 == 0 {
				c := s.clone()
				c.promised[a] = int8(b)
				c.accBal[a], c.accVal[a] = int8(b), s.proposal[b]
				c.accepts[b] |= 1 << a
				out = append(out, c)
			}
		}
		if s.proposal[b] == 0 && popcount(s.promises[b]) >= m.Quorum {
			var best, bestVal int8
			for a := range n {
				if s.promises[b]>>a&1 == 1 && s.accBal[a] > best {
					best, bestVal = s.accBal[a], s.accVal[a]
				}
			}
			for v := int8(1); v <= int8(bd.Values); v++ {
				if best != 0 && v != bestVal {
					continue
				}
				c := s.clone()
				c.proposal[b] = v
				out = append(out, c)
			}
		}
	}
	if popcount(s.crashed) < bd.Crashes {
		for a := range n {
			if s.crashed>>a&1 == 0 {
				c := s.clone()
				c.crashed |= 1 << a
				out = append(out, c)
			}
		}
	}
	if int(s.lost) < bd.Omissions {
		// A lost message leaves state unchanged but consumes budget: the
		// interleavings above already include every delivery order, so loss
		// is modeled as the step never happening.
		c := s.clone()
		c.lost++
		out = append(out, c)
	}
	return out
}

// Explore runs breadth-first search over all reachable states, checking
// agreement (at most one value is chosen) in every state. It returns the
// number of states and a counterexample depth on violation.
func (m Model) Explore(bd Bounds) (int, error) {
	start := m.initial(bd)
	seen := map[string]bool{start.key(): true}
	queue := []state{start}
	for len(queue) > 0 {
		s := queue[0]
		queue = queue[1:]
		if len(m.chosen(s)) > 1 {
			return len(seen), domains.Diagnostic(DiagCode, m.Span, "%s: two different values are chosen (quorum %d of %d)", m.Decl, m.Quorum, m.Replicas)
		}
		if len(seen) > 2_000_000 {
			return len(seen), fmt.Errorf("dist: %s: state space exceeds the bound", m.Decl)
		}
		for _, c := range m.successors(s, bd) {
			if k := c.key(); !seen[k] {
				seen[k] = true
				queue = append(queue, c)
			}
		}
	}
	return len(seen), nil
}

// DefaultBounds is the explored instance: two ballots and two values, the
// smallest that exhibits every agreement violation of single-decree Paxos.
var DefaultBounds = Bounds{Ballots: 2, Values: 2}

// Invariant is a candidate inductive invariant.
type Invariant struct {
	Name  string
	Holds func(m Model, s state) bool
}

// Candidates is the template set for Houdini.
var Candidates = []Invariant{
	{"accepted-was-proposed", func(m Model, s state) bool {
		for a := range s.accBal {
			if s.accBal[a] != 0 && s.proposal[s.accBal[a]] != s.accVal[a] {
				return false
			}
		}
		return true
	}},
	{"promise-dominates-accept", func(m Model, s state) bool {
		for a := range s.accBal {
			if s.accBal[a] > s.promised[a] {
				return false
			}
		}
		return true
	}},
	{"chosen-is-safe", func(m Model, s state) bool {
		// If v is chosen at ballot b, every proposal at a higher ballot is v.
		for b, acc := range s.accepts {
			if popcount(acc) < m.Quorum {
				continue
			}
			for c := b + 1; c < len(s.proposal); c++ {
				if s.proposal[c] != 0 && s.proposal[c] != s.proposal[b] {
					return false
				}
			}
		}
		return true
	}},
	{"no-accept-without-quorum-of-promises", func(m Model, s state) bool {
		for b := range s.proposal {
			if s.proposal[b] != 0 && popcount(s.promises[b]) < m.Quorum {
				return false
			}
		}
		return true
	}},
}

// SynthesizeInvariants runs Houdini (Flanagan & Leino, FME 2001) over the
// exact reachable state space of the bounded instance ("invariant-synth"):
// candidates false in some reachable state are dropped; the survivors hold
// in every reachable state, so their conjunction is an inductive invariant
// of the instance (every successor of a reachable state is reachable).
// Agreement must follow, i.e. chosen-is-safe must survive.
func (m Model) SynthesizeInvariants(bd Bounds) ([]string, error) {
	alive := make([]bool, len(Candidates))
	for i := range alive {
		alive[i] = true
	}
	start := m.initial(bd)
	seen := map[string]bool{start.key(): true}
	queue := []state{start}
	for len(queue) > 0 {
		s := queue[0]
		queue = queue[1:]
		for i, inv := range Candidates {
			if alive[i] && !inv.Holds(m, s) {
				alive[i] = false
			}
		}
		for _, c := range m.successors(s, bd) {
			if k := c.key(); !seen[k] {
				seen[k] = true
				queue = append(queue, c)
			}
		}
	}
	var names []string
	for i, inv := range Candidates {
		if alive[i] {
			names = append(names, inv.Name)
		} else if inv.Name == "chosen-is-safe" {
			return nil, fmt.Errorf("dist: %s: no inductive invariant implies agreement", m.Decl)
		}
	}
	return names, nil
}

// CheckLiveness proves progress under fairness ("liveness-proof"): from
// every reachable state with at most f crashes, some value can still be
// chosen (AG EF decided), so a fair scheduler that eventually runs one
// proposer without interference decides.
func (m Model) CheckLiveness(bd Bounds) error {
	bd.Crashes = m.Faults
	start := m.initial(bd)
	index := map[string]int{start.key(): 0}
	states := []state{start}
	var edges [][]int
	for i := 0; i < len(states); i++ {
		var succ []int
		for _, c := range m.successors(states[i], bd) {
			k := c.key()
			j, ok := index[k]
			if !ok {
				j = len(states)
				index[k] = j
				states = append(states, c)
			}
			succ = append(succ, j)
		}
		edges = append(edges, succ)
		if len(states) > 2_000_000 {
			return fmt.Errorf("dist: %s: state space exceeds the bound", m.Decl)
		}
	}
	// Backward reachability from decided states.
	rev := make([][]int, len(states))
	for i, succ := range edges {
		for _, j := range succ {
			rev[j] = append(rev[j], i)
		}
	}
	good := make([]bool, len(states))
	var work []int
	for i, s := range states {
		if len(m.chosen(s)) > 0 {
			good[i] = true
			work = append(work, i)
		}
	}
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
	for i := range states {
		if !good[i] {
			return fmt.Errorf("dist: %s: a reachable state can never decide", m.Decl)
		}
	}
	return nil
}

// CheckBoundary certifies verified/unverified boundaries
// ("boundary-assumption-check"): every assumption is either guaranteed by a
// verified component or explicitly trusted.
func (m Model) CheckBoundary() error {
	for _, a := range m.Assumes {
		if !m.Guarantees[a.Name] && !m.Trusted[a.Name] {
			return domains.Diagnostic(DiagCode, a.Span, "%s: assumption %s is neither guaranteed nor trusted", m.Decl, a.Name)
		}
	}
	return nil
}

// CheckRefinement discharges the refinement map from the implementation
// log to the replicated-log spec ("refinement-map-check"): indices start at
// 1 and grow by one, and no index is committed with two values.
func (m Model) CheckRefinement() error {
	vals := map[int64]int64{}
	next := int64(1)
	for _, c := range m.Commits {
		if v, ok := vals[c.Index]; ok {
			if v != c.Value {
				return domains.Diagnostic(DiagCode, c.Span, "%s: index %d committed with %d and %d", m.Decl, c.Index, v, c.Value)
			}
			continue
		}
		if c.Index != next {
			return domains.Diagnostic(DiagCode, c.Span, "%s: commit index %d skips %d", m.Decl, c.Index, next)
		}
		vals[c.Index] = c.Value
		next++
	}
	return nil
}

// Linearizable checks the client history of a read/write register with the
// Wing–Gong algorithm (JPDC 1993): search for an order of the operations,
// consistent with real time (an operation responding before another is
// invoked comes first), in which every read returns the latest write.
//
// The error is at the first response whose history prefix has no
// linearization.
func (m Model) Linearizable() error {
	for i, e := range m.History {
		if e.Kind != "respond" {
			continue
		}
		ok, err := linearizable(m.Decl, m.History[:i+1])
		if err != nil {
			return domains.Diagnostic(DiagCode, e.Span, "%v", err)
		}
		if !ok {
			return domains.Diagnostic(DiagCode, e.Span, "%s: the client history is not linearizable from this response on: client %d's response %d", m.Decl, e.Client, e.Value)
		}
	}
	return nil
}

// linearizable decides whether a history has a linearization; pending
// invocations may take effect or not.
func linearizable(decl string, history []Event) (bool, error) {
	type op struct {
		client    int64
		write     bool
		value     int64
		inv, resp int
	}
	var ops []op
	open := map[int64]int{}
	for pos, e := range history {
		switch e.Kind {
		case "invoke-read", "invoke-write":
			open[e.Client] = len(ops)
			ops = append(ops, op{client: e.Client, write: e.Kind == "invoke-write", value: e.Value, inv: pos, resp: 1 << 30})
		case "respond":
			i, ok := open[e.Client]
			if !ok {
				return false, fmt.Errorf("%s: response without invocation", decl)
			}
			ops[i].resp = pos
			if !ops[i].write {
				ops[i].value = e.Value
			}
			delete(open, e.Client)
		}
	}
	if len(ops) > 16 {
		return false, fmt.Errorf("%s: linearizability search limited to 16 operations", decl)
	}
	done := make([]bool, len(ops))
	var search func(n int, reg int64) bool
	search = func(n int, reg int64) bool {
		if n == len(ops) {
			return true
		}
		// A pending write may never take effect.
		pendingOnly := true
		for i, o := range ops {
			if !done[i] && o.resp != 1<<30 {
				pendingOnly = false
			}
		}
		if pendingOnly {
			return true
		}
		for i, o := range ops {
			if done[i] {
				continue
			}
			// o can go next only if no pending op responded before o was invoked.
			minimal := true
			for j, p := range ops {
				if !done[j] && j != i && p.resp < o.inv {
					minimal = false
					break
				}
			}
			if !minimal || (!o.write && o.value != reg) {
				continue
			}
			done[i] = true
			next := reg
			if o.write {
				next = o.value
			}
			if search(n+1, next) {
				return true
			}
			done[i] = false
		}
		return false
	}
	return search(0, 0), nil
}

// Code renders the verified protocol's acceptor and proposer steps as a
// HILANG module ("distributed-extract"), parameterized by the checked
// quorum: an acceptor promises a ballot above its promise, accepts at or
// above it, and a proposer adopts the value of the highest accepted
// ballot among a quorum of promises.
func (m Model) Code() string {
	return fmt.Sprintf(`module extracted::paxos where
  /// Replicas and the quorum that decides (%s faults: %d).
  total fn replicas : Int = %d
  total fn quorum : Int = %d

  /// The promise for ballot b: b when it is above the promised ballot, −1 to refuse.
  total fn onPrepare (promised : Int) (b : Int) : Int = if b ≤ promised then -1 else b

  /// Whether ballot b is accepted.
  total fn onAccept (promised : Int) (b : Int) : Bool = b ≥ promised

  /// The value a proposer adopts: the value of the highest accepted
  /// ballot reported, its own when none was accepted.
  total fn choose (bestBallot : Int) (bestValue : Int) (mine : Int) : Int = if bestBallot > 0 then bestValue else mine

  /// Whether votes decide.
  total fn decided (votes : Int) : Bool = votes ≥ %d
`, m.FaultKind, m.Faults, m.Replicas, m.Quorum, m.Quorum)
}

// ValidateCode elaborates and kernel-checks extracted code.
func ValidateCode(src string) error {
	mod, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return fmt.Errorf("dist: extracted code: %w", err)
	}
	return core.Check(mod)
}
