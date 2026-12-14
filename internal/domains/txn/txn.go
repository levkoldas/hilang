// Package txn implements the transaction and isolation passes of §47.2.
//
// A history is the typed trace of `Txn` operations in execution order
// (keys and policies are constructors of the module's data, levels those
// of std::transaction):
//
//	begin(tx)                  start transaction tx
//	read(tx, key, value)       tx reads value of key
//	write(tx, key, value)      tx writes value to key
//	incr(tx, key, delta)       commutative increment
//	commit(tx), abort(tx)
//	isolation(level)           SerializableLevel, SnapshotLevel or ReadCommittedLevel
//	policy(key, mode)          conflict policy: Abort, Retry or Merge
//
// The initial value of every key is 0, written by a virtual transaction 0.
package txn

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/ir"
)

type Op struct {
	Kind  string // read, write, incr
	Tx    int64
	Key   string
	Value int64
	Pos   int
	Span  ir.Span
}

// DiagCode is the diagnostic code of the transaction checks.
const DiagCode = "domain-txn"

// levels are std::transaction's isolation levels.
var levels = map[string]string{"SerializableLevel": "serializable", "SnapshotLevel": "snapshot", "ReadCommittedLevel": "read_committed"}

func ctorName(v domains.Value) (string, bool) {
	n := v.Name
	if i := strings.LastIndex(n, "::"); i >= 0 {
		n = n[i+2:]
	}
	return n, v.Kind == domains.VCtor && len(v.Fields) == 0
}

type Tx struct {
	ID        int64
	Begin     int
	End       int // commit/abort position
	Committed bool
	Ops       []Op
}

type History struct {
	Decl     string
	Span     ir.Span
	Txs      map[int64]*Tx
	Order    []int64 // transactions in begin order
	Ops      []Op
	Level    string
	Policies map[string]string
}

var txnOps = map[string]bool{"begin": true, "read": true, "write": true, "incr": true, "commit": true,
	"abort": true, "isolation": true, "policy": true}

// Extract reads every history.
func Extract(p *domains.View) ([]History, error) {
	var out []History
	for _, t := range p.Traces {
		h := History{Decl: t.Decl, Span: t.Span, Txs: map[int64]*Tx{}, Policies: map[string]string{}}
		active := false
		for pos, ev := range t.Events {
			if !txnOps[ev.Op] {
				continue
			}
			active = true
			a := ev.Values
			intAt := func(i int) (int64, bool) {
				if i < len(a) && (a[i].Kind == domains.VInt || a[i].Kind == domains.VNat) {
					return a[i].Int, true
				}
				return 0, false
			}
			nameAt := func(i int) (string, bool) {
				if i < len(a) {
					return ctorName(a[i])
				}
				return "", false
			}
			switch ev.Op {
			case "isolation":
				lvl, ok := nameAt(0)
				if !ok || levels[lvl] == "" {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: isolation takes a std::transaction level", t.Decl)
				}
				h.Level = levels[lvl]
				continue
			case "policy":
				key, ok1 := nameAt(0)
				mode, ok2 := nameAt(1)
				if !ok1 || !ok2 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: policy takes a key and a conflict policy", t.Decl)
				}
				h.Policies[key] = strings.ToLower(mode)
				continue
			}
			id, ok := intAt(0)
			if !ok || id <= 0 {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s needs a positive transaction id", t.Decl, ev.Op)
			}
			tx := h.Txs[id]
			switch ev.Op {
			case "begin":
				if tx != nil {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: transaction %d begins twice", t.Decl, id)
				}
				h.Txs[id] = &Tx{ID: id, Begin: pos, End: -1}
				h.Order = append(h.Order, id)
			case "commit", "abort":
				if tx == nil || tx.End >= 0 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s of transaction %d that is not running", t.Decl, ev.Op, id)
				}
				tx.End, tx.Committed = pos, ev.Op == "commit"
			default:
				if tx == nil || tx.End >= 0 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s outside transaction %d", t.Decl, ev.Op, id)
				}
				key, ok := nameAt(1)
				val, ok2 := intAt(2)
				if !ok || !ok2 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes a transaction, a key and a value", t.Decl, ev.Op)
				}
				op := Op{Kind: ev.Op, Tx: id, Key: key, Value: val, Pos: pos, Span: ev.Span}
				tx.Ops = append(tx.Ops, op)
				h.Ops = append(h.Ops, op)
			}
		}
		if active {
			out = append(out, h)
		}
	}
	return out, nil
}

func (h History) committed() []*Tx {
	var out []*Tx
	for _, id := range h.Order {
		if tx := h.Txs[id]; tx.Committed {
			out = append(out, tx)
		}
	}
	return out
}

// Footprints separates locations ("transaction-effect-check"): keys touched
// by one transaction only are local, others shared. Every transaction must
// end.
func (h History) Footprints() (local, shared []string, err error) {
	users := map[string]map[int64]bool{}
	for _, op := range h.Ops {
		if users[op.Key] == nil {
			users[op.Key] = map[int64]bool{}
		}
		users[op.Key][op.Tx] = true
	}
	for _, id := range h.Order {
		if h.Txs[id].End < 0 {
			return nil, nil, domains.Diagnostic(DiagCode, h.Span, "%s: transaction %d never ends", h.Decl, id)
		}
	}
	for k, u := range users {
		if len(u) > 1 {
			shared = append(shared, k)
		} else {
			local = append(local, k)
		}
	}
	sort.Strings(local)
	sort.Strings(shared)
	return local, shared, nil
}

// conflictGraph builds the precedence graph of committed transactions:
// an edge T→U for every pair of conflicting operations (same key, at least
// one write) where T's operation comes first. Increments commute with each
// other.
func (h History) conflictGraph() map[int64]map[int64]bool {
	g := map[int64]map[int64]bool{}
	var ops []Op
	for _, op := range h.Ops {
		if h.Txs[op.Tx].Committed {
			ops = append(ops, op)
		}
	}
	for i, a := range ops {
		for _, b := range ops[i+1:] {
			if a.Tx == b.Tx || a.Key != b.Key {
				continue
			}
			if a.Kind == "read" && b.Kind == "read" || a.Kind == "incr" && b.Kind == "incr" {
				continue
			}
			if g[a.Tx] == nil {
				g[a.Tx] = map[int64]bool{}
			}
			g[a.Tx][b.Tx] = true
		}
	}
	return g
}

// SerialOrder proves conflict-serializability ("serializability-proof"):
// the precedence graph is acyclic and its topological order (Kahn, smallest
// id first) is an equivalent serial schedule.
func (h History) SerialOrder() ([]int64, error) {
	g := h.conflictGraph()
	indeg := map[int64]int{}
	txs := h.committed()
	for _, t := range txs {
		indeg[t.ID] += 0
		for v := range g[t.ID] {
			indeg[v]++
		}
	}
	var ready, order []int64
	for _, t := range txs {
		if indeg[t.ID] == 0 {
			ready = append(ready, t.ID)
		}
	}
	for len(ready) > 0 {
		sort.Slice(ready, func(i, j int) bool { return ready[i] < ready[j] })
		v := ready[0]
		ready = ready[1:]
		order = append(order, v)
		succ := make([]int64, 0, len(g[v]))
		for w := range g[v] {
			succ = append(succ, w)
		}
		sort.Slice(succ, func(i, j int) bool { return succ[i] < succ[j] })
		for _, w := range succ {
			indeg[w]--
			if indeg[w] == 0 {
				ready = append(ready, w)
			}
		}
	}
	if len(order) != len(txs) {
		return nil, domains.Diagnostic(DiagCode, h.Span, "%s: the conflict graph has a cycle; the history is not serializable", h.Decl)
	}
	return order, nil
}

func concurrent(a, b *Tx) bool { return a.Begin < b.End && b.Begin < a.End }

// CheckLevel proves the declared isolation level on the history
// ("isolation-level-verify"): serializable via SerialOrder; snapshot
// isolation as first-committer-wins (no two concurrent committed
// transactions write a common key) with reads seeing the snapshot at
// begin; read committed as no read of a value written by a transaction
// that had not committed at the time of the read.
func (h History) CheckLevel() error {
	switch h.Level {
	case "serializable":
		_, err := h.SerialOrder()
		return err
	case "snapshot":
		if err := h.firstCommitterWins(); err != nil {
			return err
		}
		return h.snapshotReads()
	case "read_committed":
		return h.noDirtyReads()
	case "":
		return domains.Diagnostic(DiagCode, h.Span, "%s: no isolation level declared", h.Decl)
	}
	return domains.Diagnostic(DiagCode, h.Span, "%s: unknown isolation level %q", h.Decl, h.Level)
}

func writes(t *Tx) map[string]bool {
	w := map[string]bool{}
	for _, op := range t.Ops {
		if op.Kind != "read" {
			w[op.Key] = true
		}
	}
	return w
}

func (h History) firstCommitterWins() error {
	txs := h.committed()
	for i, a := range txs {
		for _, b := range txs[i+1:] {
			if !concurrent(a, b) {
				continue
			}
			wb := writes(b)
			for k := range writes(a) {
				if wb[k] {
					return domains.Diagnostic(DiagCode, h.Span, "%s: concurrent transactions %d and %d both write %s", h.Decl, a.ID, b.ID, k)
				}
			}
		}
	}
	return nil
}

// valueAt is the committed value of key visible at position pos, plus the
// transaction's own earlier writes.
func (h History) valueAt(key string, pos int, self int64, ownUntil int) int64 {
	var v int64
	type ev struct {
		pos int
		op  Op
	}
	var evs []ev
	for _, t := range h.committed() {
		if t.End >= pos || t.ID == self {
			continue
		}
		for _, op := range t.Ops {
			if op.Key == key && op.Kind != "read" {
				evs = append(evs, ev{t.End, op})
			}
		}
	}
	if tx := h.Txs[self]; tx != nil {
		for _, op := range tx.Ops {
			if op.Key == key && op.Kind != "read" && op.Pos < ownUntil {
				evs = append(evs, ev{op.Pos, op})
			}
		}
	}
	sort.SliceStable(evs, func(i, j int) bool { return evs[i].pos < evs[j].pos })
	for _, e := range evs {
		if e.op.Kind == "write" {
			v = e.op.Value
		} else {
			v += e.op.Value
		}
	}
	return v
}

func (h History) snapshotReads() error {
	for _, op := range h.Ops {
		if op.Kind != "read" || !h.Txs[op.Tx].Committed {
			continue
		}
		if want := h.valueAt(op.Key, h.Txs[op.Tx].Begin, op.Tx, op.Pos); want != op.Value {
			return domains.Diagnostic(DiagCode, op.Span, "%s: transaction %d reads %s = %d, its snapshot holds %d", h.Decl, op.Tx, op.Key, op.Value, want)
		}
	}
	return nil
}

func (h History) noDirtyReads() error {
	for _, op := range h.Ops {
		if op.Kind != "read" {
			continue
		}
		// Under Read Committed, a read may observe the state at op.Pos, or
		// the state produced by any prefix of transactions committed by op.Pos
		// combined with the transaction's own preceding writes.
		visible := map[int64]bool{
			h.valueAt(op.Key, 0, op.Tx, op.Pos):      true,
			h.valueAt(op.Key, op.Pos, op.Tx, op.Pos): true,
		}
		for _, tx := range h.committed() {
			if tx.End <= op.Pos {
				visible[h.valueAt(op.Key, tx.End+1, op.Tx, op.Pos)] = true
			}
		}
		if !visible[op.Value] {
			return domains.Diagnostic(DiagCode, op.Span, "%s: transaction %d reads %s = %d, not a committed value", h.Decl, op.Tx, op.Key, op.Value)
		}
	}
	return nil
}

// MakeSerializable applies the static fix of Fekete et al. ("Making
// snapshot isolation serializable", TODS 2005) ("weak-iso-transform"): in
// every dangerous structure — a transaction with an incoming and an
// outgoing read-write antidependency between concurrent transactions — the
// read of the pivot's incoming edge is promoted to an identity write, which
// turns the write skew into a write-write conflict that first-committer-
// wins aborts. It returns the promoted (transaction, key) pairs.
func (h History) MakeSerializable() [][2]string {
	type edge struct {
		from, to *Tx
		key      string
	}
	var rw []edge
	txs := h.committed()
	for _, a := range txs {
		for _, b := range txs {
			if a == b || !concurrent(a, b) {
				continue
			}
			wb := writes(b)
			for _, op := range a.Ops {
				if op.Kind == "read" && wb[op.Key] {
					rw = append(rw, edge{a, b, op.Key})
				}
			}
		}
	}
	promoted := map[[2]string]bool{}
	for _, in := range rw {
		for _, out := range rw {
			if in.to == out.from {
				promoted[[2]string{fmt.Sprint(out.from.ID), out.key}] = true
			}
		}
	}
	keys := make([][2]string, 0, len(promoted))
	for k := range promoted {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i][0]+keys[i][1] < keys[j][0]+keys[j][1] })
	return keys
}

// CheckSeparation proves isolation by separation ("separation-iso-verify"):
// concurrent transactions are isolated when their footprints are disjoint
// apart from shared read-only locations and commuting increments, which is
// the frame condition of a concurrent separation-logic proof.
func (h History) CheckSeparation() error {
	txs := h.committed()
	for i, a := range txs {
		for _, b := range txs[i+1:] {
			if !concurrent(a, b) {
				continue
			}
			for _, x := range a.Ops {
				for _, y := range b.Ops {
					if x.Key != y.Key || x.Kind == "read" && y.Kind == "read" || x.Kind == "incr" && y.Kind == "incr" {
						continue
					}
					return domains.Diagnostic(DiagCode, h.Span, "%s: transactions %d and %d share %s without separation", h.Decl, a.ID, b.ID, x.Key)
				}
			}
		}
	}
	return nil
}

// CommitOrder searches the client-centric commit test (Crooks et al.,
// "Seeing is Believing", PODC 2017) for serializability ("tla-iso-check",
// "blackbox-serial-check"): some total order of the committed transactions
// in which every read returns the value of the latest preceding write.
// The search tries orders depth-first with pruning on the first wrong read
// (exponential in the worst case, the problem being NP-complete; Papadimitriou
// 1979), bounded to 10 transactions.
func (h History) CommitOrder() ([]int64, error) {
	txs := h.committed()
	if len(txs) > 10 {
		return nil, domains.Diagnostic(DiagCode, h.Span, "%s: commit-order search limited to 10 transactions", h.Decl)
	}
	used := make([]bool, len(txs))
	state := map[string]int64{}
	var order []int64
	var search func() bool
	search = func() bool {
		if len(order) == len(txs) {
			return true
		}
		for i, t := range txs {
			if used[i] {
				continue
			}
			saved := map[string]int64{}
			ok := true
			for _, op := range t.Ops {
				if _, seen := saved[op.Key]; !seen {
					saved[op.Key] = state[op.Key]
				}
				switch op.Kind {
				case "read":
					if state[op.Key] != op.Value {
						ok = false
					}
				case "write":
					state[op.Key] = op.Value
				case "incr":
					state[op.Key] += op.Value
				}
				if !ok {
					break
				}
			}
			if ok {
				used[i] = true
				order = append(order, t.ID)
				if search() {
					return true
				}
				order = order[:len(order)-1]
				used[i] = false
			}
			for k, v := range saved {
				state[k] = v
			}
		}
		return false
	}
	if !search() {
		return nil, domains.Diagnostic(DiagCode, h.Span, "%s: no serial order explains the observed reads", h.Decl)
	}
	return order, nil
}

// Hierarchy lists the levels a proof at the declared level implies
// ("iso-hierarchy-reduce"): serializable ⊂ snapshot ⊂ read committed in
// the sense of allowed histories, so a stronger proof is reused for every
// weaker level.
func (h History) Hierarchy() []string {
	switch h.Level {
	case "serializable":
		return []string{"serializable", "snapshot", "read_committed"}
	case "snapshot":
		return []string{"snapshot", "read_committed"}
	case "read_committed":
		return []string{"read_committed"}
	}
	return nil
}

// CheckPolicies validates conflict policies against the effects
// ("conflict-policy-check"): "merge" needs every update of the key to be a
// commutative increment; "abort" and "retry" apply to any key; a policy
// for a key no transaction touches is dead.
func (h History) CheckPolicies() error {
	touched := map[string]bool{}
	for _, op := range h.Ops {
		touched[op.Key] = true
		if op.Kind == "write" && h.Policies[op.Key] == "merge" {
			return domains.Diagnostic(DiagCode, op.Span, "%s: key %s merges conflicts but has a non-commutative write", h.Decl, op.Key)
		}
	}
	for k, mode := range h.Policies {
		switch mode {
		case "abort", "retry", "merge":
		default:
			return domains.Diagnostic(DiagCode, h.Span, "%s: unknown conflict policy %q", h.Decl, mode)
		}
		if !touched[k] {
			return domains.Diagnostic(DiagCode, h.Span, "%s: policy for untouched key %s", h.Decl, k)
		}
	}
	return nil
}
