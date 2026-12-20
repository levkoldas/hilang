package txn

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/domains"
)

// The client-centric checks read a history as its clients observe it
// (Crooks, Pu, Alvisi and Clement, "Seeing is Believing: A Client-Centric
// Specification of Database Isolation", PODC 2017, formalised in TLA+ as
// ClientCentric.tla): an execution is a total order of the committed
// transactions, s₀ … sₙ the states it produces from the all-zero initial
// state, and a level is a commit test every transaction must pass against
// the states before it. A history satisfies a level when some execution
// passes every commit test.

// MaxExplored bounds the execution searches; a search that exhausts it
// fails rather than accepting.
const MaxExplored = 1 << 20

// external is a read of a transaction from the database: base is the
// value its read state must hold for the key (the observed value minus
// the transaction's own earlier increments of the key).
type external struct {
	op   Op
	base int64
}

// reads splits a transaction's reads: reads after its own write of the key
// must return that write (an internal read, checked here), the others are
// external.
func (h History) reads(t *Tx) ([]external, error) {
	own := map[string]int64{}
	wrote := map[string]bool{}
	pending := map[string]int64{}
	var out []external
	for _, op := range t.Ops {
		switch op.Kind {
		case "read":
			if wrote[op.Key] {
				if own[op.Key] != op.Value {
					return nil, domains.Diagnostic(DiagCode, op.Span, "%s: transaction %d reads %s = %d after writing %d itself", h.Decl, t.ID, op.Key, op.Value, own[op.Key])
				}
				continue
			}
			out = append(out, external{op, op.Value - pending[op.Key]})
		case "write":
			own[op.Key], wrote[op.Key] = op.Value, true
		case "incr":
			if wrote[op.Key] {
				own[op.Key] += op.Value
			} else {
				pending[op.Key] += op.Value
			}
		}
	}
	return out, nil
}

// apply runs t's updates on a copy of s.
func apply(s map[string]int64, t *Tx) map[string]int64 {
	n := make(map[string]int64, len(s)+len(t.Ops))
	for k, v := range s {
		n[k] = v
	}
	for _, op := range t.Ops {
		switch op.Kind {
		case "write":
			n[op.Key] = op.Value
		case "incr":
			n[op.Key] += op.Value
		}
	}
	return n
}

func stateKey(s map[string]int64) string {
	keys := make([]string, 0, len(s))
	for k, v := range s {
		if v != 0 {
			keys = append(keys, k)
		}
	}
	slices.Sort(keys)
	var b strings.Builder
	for _, k := range keys {
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(strconv.FormatInt(s[k], 10))
		b.WriteByte(';')
	}
	return b.String()
}

// commitTest decides a level's commit test for t (its external reads rs)
// after the executed prefix, whose states are states[0..len(prefix)]. It
// returns the index of the read state t observes.
func commitTest(level string, t *Tx, rs []external, prefix []*Tx, states []map[string]int64) (int, bool) {
	p := len(prefix)
	holds := func(i int) bool {
		for _, r := range rs {
			if states[i][r.op.Key] != r.base {
				return false
			}
		}
		return true
	}
	switch level {
	case "serializable":
		// CT_SER: every read reads the parent state.
		return p, holds(p)
	case "snapshot":
		// CT_SI: all reads read one state s ≤ parent, and no transaction
		// between s and the parent writes a key t writes (NO-CONF).
		w := writes(t)
		for i := p; i >= 0; i-- {
			if holds(i) {
				return i, true
			}
			if i > 0 && overlaps(writes(prefix[i-1]), w) {
				return 0, false
			}
		}
		return 0, false
	case "read_committed":
		// CT_RC: every read reads some committed state ≤ parent
		// (PREREAD), and the first such states never go back in t's
		// operation order.
		last := 0
		for _, r := range rs {
			first := -1
			for i := 0; i <= p; i++ {
				if states[i][r.op.Key] == r.base {
					first = i
					break
				}
			}
			if first < 0 || first < last {
				return 0, false
			}
			last = first
		}
		return last, true
	}
	return 0, false
}

func overlaps(a, b map[string]bool) bool {
	for k := range a {
		if b[k] {
			return true
		}
	}
	return false
}

// Execution is a witness for a level: the committed transactions in
// execution order, and for each the index of the state it read from.
type Execution struct {
	Level    string
	Order    []int64
	Reads    []int
	Explored int
}

// executor searches executions depth first. A transaction is placed only
// after its required predecessors (the polygraph's edges for
// serializability); for serializability the outcome of the rest of the
// search depends only on the placed set and the current state, so failed
// (set, state) pairs are memoised (Biswas and Enea, "On the Complexity of
// Checking Transactional Consistency", OOPSLA 2019).
type executor struct {
	h        History
	level    string
	txs      []*Tx
	reads    [][]external
	pred     [][]int
	placed   []bool
	order    []int
	readAt   []int
	states   []map[string]int64
	failed   map[string]bool
	explored int
}

func (h History) executor(level string, pred [][]int) (*executor, error) {
	txs := h.committed()
	x := &executor{h: h, level: level, txs: txs, reads: make([][]external, len(txs)), pred: pred,
		placed: make([]bool, len(txs)), states: []map[string]int64{{}}}
	if pred == nil {
		x.pred = make([][]int, len(txs))
	}
	if level == "serializable" {
		x.failed = map[string]bool{}
	}
	for i, t := range txs {
		rs, err := h.reads(t)
		if err != nil {
			return nil, err
		}
		x.reads[i] = rs
	}
	return x, nil
}

func (x *executor) memo() string {
	var b strings.Builder
	for i, p := range x.placed {
		if p {
			b.WriteString(strconv.Itoa(i))
			b.WriteByte(',')
		}
	}
	b.WriteByte('|')
	b.WriteString(stateKey(x.states[len(x.states)-1]))
	return b.String()
}

func (x *executor) search() (bool, error) {
	if len(x.order) == len(x.txs) {
		return true, nil
	}
	x.explored++
	if x.explored > MaxExplored {
		return false, domains.Diagnostic(DiagCode, x.h.Span, "%s: the %s execution search exceeded %d states", x.h.Decl, x.level, MaxExplored)
	}
	key := ""
	if x.failed != nil {
		key = x.memo()
		if x.failed[key] {
			return false, nil
		}
	}
	prefix := make([]*Tx, len(x.order))
	for i, j := range x.order {
		prefix[i] = x.txs[j]
	}
next:
	for i, t := range x.txs {
		if x.placed[i] {
			continue
		}
		for _, p := range x.pred[i] {
			if !x.placed[p] {
				continue next
			}
		}
		at, ok := commitTest(x.level, t, x.reads[i], prefix, x.states)
		if !ok {
			continue
		}
		x.placed[i] = true
		x.order = append(x.order, i)
		x.readAt = append(x.readAt, at)
		x.states = append(x.states, apply(x.states[len(x.states)-1], t))
		found, err := x.search()
		if found || err != nil {
			return found, err
		}
		x.placed[i] = false
		x.order = x.order[:len(x.order)-1]
		x.readAt = x.readAt[:len(x.readAt)-1]
		x.states = x.states[:len(x.states)-1]
	}
	if x.failed != nil {
		x.failed[key] = true
	}
	return false, nil
}

func (x *executor) run() (Execution, bool, error) {
	found, err := x.search()
	if err != nil || !found {
		return Execution{Level: x.level, Explored: x.explored}, false, err
	}
	e := Execution{Level: x.level, Reads: x.readAt, Explored: x.explored}
	for _, i := range x.order {
		e.Order = append(e.Order, x.txs[i].ID)
	}
	return e, true, nil
}

// ClientCentric checks the declared isolation level with its client-centric
// commit test ("tla-iso-check"): CT_SER (every transaction reads its parent
// state), CT_SI (one read state, no conflicting writer after it) or CT_RC
// (every read from a committed earlier state, in non-decreasing order).
func (h History) ClientCentric() (Execution, error) {
	switch h.Level {
	case "serializable", "snapshot", "read_committed":
	case "":
		return Execution{}, domains.Diagnostic(DiagCode, h.Span, "%s: no isolation level declared", h.Decl)
	default:
		return Execution{}, domains.Diagnostic(DiagCode, h.Span, "%s: unknown isolation level %q", h.Decl, h.Level)
	}
	x, err := h.executor(h.Level, nil)
	if err != nil {
		return Execution{}, err
	}
	e, ok, err := x.run()
	if err != nil {
		return Execution{}, err
	}
	if !ok {
		return Execution{}, domains.Diagnostic(DiagCode, h.Span, "%s: no execution passes the %s commit test of every transaction (%d states explored)", h.Decl, h.Level, e.Explored)
	}
	return e, nil
}

// Polygraph is the dependency structure of a history known from its
// observed values (Papadimitriou 1979; Tan et al., "Cobra: Making
// Transactional Key-Value Stores Verifiably Serializable", OSDI 2020): an
// edge U → T when T reads a value only U writes (write-read), with T → W
// for every other writer W of a key T read initially, and for every other
// writer W of the key the constraint W → U ∨ T → W.
type Polygraph struct {
	Edges       [][2]int64 // known and forced edges
	Constraints int        // constraints of the polygraph
	Forced      int        // constraints decided by acyclicity
}

// BlackboxSerial decides serializability from the observed values alone
// ("blackbox-serial-check"): it builds the polygraph of the history, forces
// constraints whose other side would close a cycle until a fixpoint
// (rejecting a cycle of forced edges as the witness of non-serializability)
// and searches the serial orders that respect the resulting graph, with
// memoised (placed set, state) pairs. Keys updated by increments have no
// unique writer per value; the search decides them.
func (h History) BlackboxSerial() (Execution, Polygraph, error) {
	txs := h.committed()
	index := map[int64]int{}
	for i, t := range txs {
		index[t.ID] = i
	}
	counter := map[string]bool{}
	final := make([]map[string]int64, len(txs)) // last written value per key
	writers := map[string][]int{}
	for i, t := range txs {
		final[i] = map[string]int64{}
		for _, op := range t.Ops {
			switch op.Kind {
			case "write":
				if _, seen := final[i][op.Key]; !seen {
					writers[op.Key] = append(writers[op.Key], i)
				}
				final[i][op.Key] = op.Value
			case "incr":
				counter[op.Key] = true
			}
		}
	}
	n := len(txs)
	adj := make([]map[int]bool, n)
	for i := range adj {
		adj[i] = map[int]bool{}
	}
	var pg Polygraph
	type constraint struct{ a, b, c, d int } // a→b ∨ c→d
	var cs []constraint
	for i, t := range txs {
		rs, err := h.reads(t)
		if err != nil {
			return Execution{}, Polygraph{}, err
		}
		for _, r := range rs {
			k := r.op.Key
			if counter[k] {
				continue
			}
			var cand []int
			for _, u := range writers[k] {
				if u != i && final[u][k] == r.base {
					cand = append(cand, u)
				}
			}
			initial := r.base == 0
			switch {
			case len(cand) == 0 && !initial:
				return Execution{}, Polygraph{}, domains.Diagnostic(DiagCode, r.op.Span, "%s: transaction %d reads %s = %d, which no committed transaction leaves as its final write", h.Decl, t.ID, k, r.base)
			case len(cand) == 0 && initial:
				for _, w := range writers[k] {
					if w != i {
						adj[i][w] = true
					}
				}
			case len(cand) == 1 && !initial:
				u := cand[0]
				adj[u][i] = true
				for _, w := range writers[k] {
					if w != i && w != u {
						cs = append(cs, constraint{w, u, i, w})
					}
				}
			}
		}
	}
	pg.Constraints = len(cs)
	reach := func(from, to int) bool {
		seen := make([]bool, n)
		stack := []int{from}
		for len(stack) > 0 {
			v := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if v == to {
				return true
			}
			if seen[v] {
				continue
			}
			seen[v] = true
			for w := range adj[v] {
				stack = append(stack, w)
			}
		}
		return false
	}
	cycle := func() []int64 {
		color := make([]int, n)
		parent := make([]int, n)
		var found []int64
		var dfs func(v int) bool
		dfs = func(v int) bool {
			color[v] = 1
			succ := make([]int, 0, len(adj[v]))
			for w := range adj[v] {
				succ = append(succ, w)
			}
			slices.Sort(succ)
			for _, w := range succ {
				if color[w] == 1 {
					found = []int64{txs[w].ID}
					for u := v; u != w; u = parent[u] {
						found = append(found, txs[u].ID)
					}
					found = append(found, txs[w].ID)
					slices.Reverse(found)
					return true
				}
				if color[w] == 0 {
					parent[w] = v
					if dfs(w) {
						return true
					}
				}
			}
			color[v] = 2
			return false
		}
		for v := range n {
			if color[v] == 0 && dfs(v) {
				return found
			}
		}
		return nil
	}
	reject := func(c []int64) error {
		parts := make([]string, len(c))
		for i, id := range c {
			parts[i] = strconv.FormatInt(id, 10)
		}
		return domains.Diagnostic(DiagCode, h.Span, "%s: the polygraph forces the cycle %s; the history is not serializable", h.Decl, strings.Join(parts, " → "))
	}
	if c := cycle(); c != nil {
		return Execution{}, Polygraph{}, reject(c)
	}
	open := make([]bool, len(cs))
	for i := range open {
		open[i] = true
	}
	for changed := true; changed; {
		changed = false
		for i, c := range cs {
			if !open[i] {
				continue
			}
			if reach(c.a, c.b) || reach(c.c, c.d) {
				open[i] = false
				continue
			}
			left, right := reach(c.b, c.a), reach(c.d, c.c)
			switch {
			case left && right:
				adj[c.a][c.b] = true
				return Execution{}, Polygraph{}, reject(cycle())
			case left:
				adj[c.c][c.d] = true
			case right:
				adj[c.a][c.b] = true
			default:
				continue
			}
			open[i], changed = false, true
			pg.Forced++
		}
	}
	pred := make([][]int, n)
	for u := range n {
		for v := range adj[u] {
			pred[v] = append(pred[v], u)
			pg.Edges = append(pg.Edges, [2]int64{txs[u].ID, txs[v].ID})
		}
	}
	slices.SortFunc(pg.Edges, func(a, b [2]int64) int {
		if a[0] != b[0] {
			return int(a[0] - b[0])
		}
		return int(a[1] - b[1])
	})
	x, err := h.executor("serializable", pred)
	if err != nil {
		return Execution{}, Polygraph{}, err
	}
	e, ok, err := x.run()
	if err != nil {
		return Execution{}, Polygraph{}, err
	}
	if !ok {
		return Execution{}, Polygraph{}, domains.Diagnostic(DiagCode, h.Span, "%s: no serial order respecting the polygraph explains the observed reads (%d states explored)", h.Decl, e.Explored)
	}
	return e, pg, nil
}

// levelOrder lists the client-centric levels strongest first; an execution
// passing a level's commit tests passes those of every later level.
var levelOrder = []string{"serializable", "snapshot", "read_committed"}

// Reuse is one level of the hierarchy: whether the history satisfies it,
// and the level whose witness execution proves it.
type Reuse struct {
	Level   string `json:"level"`
	Holds   bool   `json:"holds"`
	Witness string `json:"witness"` // the level whose execution was searched
}

// Hierarchy decides every level of the history reusing the hierarchy of
// the commit tests ("iso-hierarchy-reduce"): levels are tried strongest
// first; once an execution is found it is replayed against the commit tests
// of every weaker level instead of searching again (CT_SER ⇒ CT_SI ⇒ CT_RC
// on the same execution), and the replay must pass.
func (h History) Hierarchy() ([]Reuse, error) {
	var out []Reuse
	var witness *Execution
	var from string
	for _, level := range levelOrder {
		if witness != nil {
			if err := h.replay(level, *witness); err != nil {
				return nil, err
			}
			out = append(out, Reuse{Level: level, Holds: true, Witness: from})
			continue
		}
		x, err := h.executor(level, nil)
		if err != nil {
			return nil, err
		}
		e, ok, err := x.run()
		if err != nil {
			return nil, err
		}
		if ok {
			witness, from = &e, level
		}
		out = append(out, Reuse{Level: level, Holds: ok, Witness: level})
	}
	return out, nil
}

// replay checks an execution against the commit tests of level.
func (h History) replay(level string, e Execution) error {
	states := []map[string]int64{{}}
	var prefix []*Tx
	for _, id := range e.Order {
		t := h.Txs[id]
		rs, err := h.reads(t)
		if err != nil {
			return err
		}
		if _, ok := commitTest(level, t, rs, prefix, states); !ok {
			return fmt.Errorf("%s: the %s execution fails the %s commit test of transaction %d", h.Decl, e.Level, level, id)
		}
		prefix = append(prefix, t)
		states = append(states, apply(states[len(states)-1], t))
	}
	return nil
}
