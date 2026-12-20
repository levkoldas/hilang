// Package dist implements the distributed-protocol verification passes of
// §50.2: the configuration's fault arithmetic, explicit-state model
// checking of the module's own replicated state machine under the declared
// fault model, and the checks of its client history and log.
//
// A protocol is the typed trace of a declaration:
//
//	cluster(c)               c : std::consensus::Consensus F Agreement, `Cluster n f`;
//	                         F is Crash or Byzantine, the quorum is n − f
//	machine(init, step, actions, actor, decision)
//	                         the replicated state machine (protocol.go)
//	adversary(byz, k)        what a Byzantine replica may do besides the protocol
//	network(env, k)          the faults of the realistic network
//	candidate(inv)           a candidate inductive invariant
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
	Protocol   *Protocol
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
			case "machine", "adversary", "network", "candidate":
				if err := m.protocolEvent(p, t.Decl, ev); err != nil {
					return nil, err
				}
			default:
				continue
			}
			active = true
		}
		if !active {
			continue
		}
		if pr := m.Protocol; pr != nil && pr.Step == "" {
			return nil, domains.Diagnostic(DiagCode, t.Span, "%s: adversary, network or candidate without a machine", t.Decl)
		}
		out = append(out, m)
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
