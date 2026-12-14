// Package ledger implements the ledger and concurrency passes of §17.9
// over typed HILANG:
//
//   - ledger-check replays the `Ledger` operations of a declaration on
//     every path through its conditionals (accounts are constructors of
//     the module's data, amounts integers): balances never go negative,
//     transfers conserve the supply and mint/burn change it by their
//     amount;
//   - asset-linear-check requires every binder, field and operation
//     parameter of type std::ledger::Asset to be linear (multiplicity 1),
//     so QTT makes a double spend a type error;
//   - mpst-check projects a global protocol (a constructor tree of
//     messages between roles) onto each role and checks the recorded
//     messages against it (Honda, Yoshida and Carbone, POPL 2008);
//   - deterministic-parallel-check reads the threads a `@[deterministic]`
//     function spawns and their atomic accesses to Shared words: tasks
//     running together may share a word only through atomic_add
//     (commutative) or reads;
//   - stm-lower makes every `handle memory s with tx` of std::stm atomic
//     with lock words chosen from the transactions' TVar footprints.
package ledger

import (
	"fmt"
	"maps"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the ledger and concurrency checks.
const DiagCode = "domain-ledger"

// AssetType is the linear asset type of std::ledger.
const AssetType = "std::ledger::Asset"

// Op is one ledger operation.
type Op struct {
	Kind     string // open, transfer, mint, burn
	Accounts []string
	Amount   int64
	Guards   []domains.Guard
	Span     ir.Span
}

// Program is the ledger operations of one declaration.
type Program struct {
	Decl string
	Ops  []Op
}

var ledgerShape = map[string]int{"open": 1, "transfer": 2, "mint": 1, "burn": 1}

// ctorName is a constructor argument's name (accounts, roles, labels).
func ctorName(v domains.Value) (string, bool) {
	if v.Kind != domains.VCtor || len(v.Fields) != 0 {
		return "", false
	}
	return v.Name, true
}

// Extract reads the `Ledger` operations: open(account, balance),
// transfer(from, to, amount), mint(account, amount), burn(account, amount).
func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range v.Traces {
		p := Program{Decl: t.Decl}
		for _, ev := range t.Events {
			accounts, ok := ledgerShape[ev.Op]
			if !ok {
				continue
			}
			if len(ev.Values) != accounts+1 {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %d accounts and an amount", t.Decl, ev.Op, accounts)
			}
			op := Op{Kind: ev.Op, Guards: ev.Guards, Span: ev.Span}
			for _, a := range ev.Values[:accounts] {
				name, ok := ctorName(a)
				if !ok {
					return nil, domains.Diagnostic(DiagCode, a.Span, "%s: an account is a constant constructor, not %v", t.Decl, a)
				}
				op.Accounts = append(op.Accounts, name)
			}
			amt := ev.Values[accounts]
			if amt.Kind != domains.VInt && amt.Kind != domains.VNat {
				return nil, domains.Diagnostic(DiagCode, amt.Span, "%s: the amount of %s is not a constant", t.Decl, ev.Op)
			}
			op.Amount = amt.Int
			p.Ops = append(p.Ops, op)
		}
		if len(p.Ops) > 0 {
			out = append(out, p)
		}
	}
	return out, nil
}

// paths enumerates the executions through the declaration's conditionals:
// each is the operations whose guards agree with one choice of arm per
// conditional.
func (g Program) paths() [][]Op {
	branches := map[int][]int{}
	for _, op := range g.Ops {
		for _, gd := range op.Guards {
			if !slices.Contains(branches[gd.Branch], gd.Arm) {
				branches[gd.Branch] = append(branches[gd.Branch], gd.Arm)
			}
		}
	}
	keys := slices.Sorted(maps.Keys(branches))
	var out [][]Op
	choice := map[int]int{}
	var rec func(i int)
	rec = func(i int) {
		if i == len(keys) {
			var path []Op
			for _, op := range g.Ops {
				if !slices.ContainsFunc(op.Guards, func(gd domains.Guard) bool { return choice[gd.Branch] != gd.Arm }) {
					path = append(path, op)
				}
			}
			out = append(out, path)
			return
		}
		for _, arm := range branches[keys[i]] {
			choice[keys[i]] = arm
			rec(i + 1)
		}
	}
	rec(0)
	return out
}

// CheckLedger replays the operations on every path ("ledger-check"):
// accounts open once with a non-negative balance, operations name open
// accounts with positive amounts, no balance goes negative, transfers
// conserve the supply and mint/burn change it by exactly their amount.
// It returns the final balances and supply of the first path.
func (g Program) CheckLedger() (map[string]int64, int64, error) {
	var first map[string]int64
	var firstSupply int64
	for i, path := range g.paths() {
		bal := map[string]int64{}
		var supply int64
		for _, op := range path {
			if op.Kind == "open" {
				if _, dup := bal[op.Accounts[0]]; dup {
					return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: account %s opened twice", g.Decl, op.Accounts[0])
				}
				if op.Amount < 0 {
					return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: negative opening balance", g.Decl)
				}
				bal[op.Accounts[0]] = op.Amount
				supply += op.Amount
				continue
			}
			if op.Amount <= 0 {
				return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: %s of non-positive amount %d", g.Decl, op.Kind, op.Amount)
			}
			for _, a := range op.Accounts {
				if _, ok := bal[a]; !ok {
					return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: %s on unopened account %s", g.Decl, op.Kind, a)
				}
			}
			switch op.Kind {
			case "transfer":
				bal[op.Accounts[0]] -= op.Amount
				bal[op.Accounts[1]] += op.Amount
			case "mint":
				bal[op.Accounts[0]] += op.Amount
				supply += op.Amount
			case "burn":
				bal[op.Accounts[0]] -= op.Amount
				supply -= op.Amount
			}
			var total int64
			for _, b := range bal {
				total += b
			}
			if total != supply {
				return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: %s breaks conservation (%d held, supply %d)", g.Decl, op.Kind, total, supply)
			}
			if b := bal[op.Accounts[0]]; b < 0 {
				return nil, 0, domains.Diagnostic(DiagCode, op.Span, "%s: %s overdraws %s to %d", g.Decl, op.Kind, op.Accounts[0], b)
			}
		}
		if i == 0 {
			first, firstSupply = bal, supply
		}
	}
	return first, firstSupply, nil
}

// CheckAssets requires linearity of every asset binder in the module
// ("asset-linear-check"): declaration and lambda parameters, let and
// match binders, constructor fields and operation parameters of type
// std::ledger::Asset have multiplicity 1, so the QTT kernel rejects any
// program that uses an asset twice (a double spend) or drops it. It
// returns the number of asset binders.
func CheckAssets(md *core.ModuleData) (int, error) {
	n := 0
	var bad *core.Binding
	var where string
	visit := func(b *core.Binding, owner string) {
		if b == nil || b.Type == nil || bad != nil || !isAsset(b.Type) {
			return
		}
		n++
		if b.Mult != ir.Linear {
			bad, where = b, owner
		}
	}
	var walk func(t *core.Term, owner string)
	walk = func(t *core.Term, owner string) {
		if t == nil {
			return
		}
		for _, b := range t.Binds {
			visit(b, owner)
		}
		for _, a := range t.Args {
			walk(a, owner)
		}
		for _, c := range t.Cases {
			walk(c.Body, owner)
		}
	}
	for _, d := range md.Decls {
		for _, p := range d.Params {
			visit(p, d.Name)
		}
		walk(d.Body, d.Name)
		for _, c := range d.Ctors {
			if c != nil {
				walk(c.Type, c.Name)
			}
		}
		for _, o := range d.Ops {
			if o != nil {
				walk(o.Type, o.Name)
			}
		}
		if bad != nil {
			span := bad.Span
			if span == (ir.Span{}) {
				span = d.Span
			}
			return 0, domains.Diagnostic(DiagCode, span, "%s: %s binds an asset with multiplicity %v: an asset must be linear (1), or it could be spent twice",
				where, bad.Name, multName(bad.Mult))
		}
	}
	return n, nil
}

func multName(m ir.Mult) string {
	switch m {
	case ir.Erased:
		return "0"
	case ir.Linear:
		return "1"
	}
	return "ω"
}

func isAsset(t *core.Term) bool {
	return t.Kind == core.KCon && t.Name == AssetType
}

// Message is one message of a global protocol.
type Message struct {
	From, To, Label string
	Span            ir.Span
}

// Session is a global protocol and the messages a declaration records.
type Session struct {
	Decl   string
	Global []Message
	Sent   []Message
}

// ExtractSessions reads `global(protocol)` and `sent(from, to, label)`:
// the global protocol is a constructor chain `Msg from to label rest`
// ending in a nullary constructor; roles and labels are constructors.
func ExtractSessions(v *domains.View) ([]Session, error) {
	var out []Session
	for _, t := range v.Traces {
		s := Session{Decl: t.Decl}
		for _, ev := range t.Events {
			switch ev.Op {
			case "global":
				if len(ev.Values) != 1 {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: global takes the global type", t.Decl)
				}
				for m := ev.Values[0]; ; m = m.Fields[3] {
					if m.Kind != domains.VCtor {
						return nil, domains.Diagnostic(DiagCode, ev.Values[0].Span, "%s: the global protocol is not a constant constructor tree", t.Decl)
					}
					if len(m.Fields) == 0 {
						break
					}
					msg, err := message(t.Decl, m.Fields[:3], ev.Values[0].Span)
					if err != nil || len(m.Fields) != 4 {
						return nil, domains.Diagnostic(DiagCode, ev.Values[0].Span, "%s: a global message is `Msg from to label rest`", t.Decl)
					}
					s.Global = append(s.Global, msg)
				}
			case "sent":
				msg, err := message(t.Decl, ev.Values, ev.Span)
				if err != nil {
					return nil, err
				}
				s.Sent = append(s.Sent, msg)
			}
		}
		if len(s.Global) > 0 || len(s.Sent) > 0 {
			out = append(out, s)
		}
	}
	return out, nil
}

func message(decl string, vs []domains.Value, span ir.Span) (Message, error) {
	if len(vs) != 3 {
		return Message{}, domains.Diagnostic(DiagCode, span, "%s: a message is from, to and label", decl)
	}
	var names [3]string
	for i, x := range vs {
		n, ok := ctorName(x)
		if !ok {
			return Message{}, domains.Diagnostic(DiagCode, x.Span, "%s: roles and labels are constant constructors", decl)
		}
		names[i] = n
	}
	return Message{From: names[0], To: names[1], Label: names[2], Span: span}, nil
}

// Project computes each role's local type from the global protocol (the
// !to:label and ?from:label actions it takes part in, in order) and checks
// the recorded messages follow the protocol, so every role's actions are
// exactly its local type ("mpst-check").
func (s Session) Project() (map[string][]string, error) {
	if len(s.Global) == 0 {
		return nil, domains.Diagnostic(DiagCode, s.Sent[0].Span, "%s: messages without a global protocol", s.Decl)
	}
	local := map[string][]string{}
	for _, m := range s.Global {
		if m.From == m.To {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: %s sends %s to itself", s.Decl, m.From, m.Label)
		}
		local[m.From] = append(local[m.From], "!"+m.To+":"+m.Label)
		local[m.To] = append(local[m.To], "?"+m.From+":"+m.Label)
	}
	for i, m := range s.Sent {
		if i >= len(s.Global) {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: message %s->%s:%s after the protocol ended", s.Decl, m.From, m.To, m.Label)
		}
		w := s.Global[i]
		if m.From != w.From || m.To != w.To || m.Label != w.Label {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: message %d is %s->%s:%s, the protocol expects %s->%s:%s",
				s.Decl, i+1, m.From, m.To, m.Label, w.From, w.To, w.Label)
		}
	}
	if n := len(s.Sent); n > 0 && n != len(s.Global) {
		return nil, domains.Diagnostic(DiagCode, s.Sent[n-1].Span, "%s: the protocol stops after %d of %d messages", s.Decl, n, len(s.Global))
	}
	return local, nil
}

// Access is one atomic access of a Shared word.
type Access struct {
	Kind  string // get, set, add, cas
	Index int64  // -1: not a constant
}

// Footprint is the atomic accesses of a spawned task.
type Footprint struct {
	Fn       string
	Span     ir.Span
	Reads    map[int64]bool
	Writes   map[int64]bool
	Adds     map[int64]bool
	Anywhere bool // an access whose word is not a constant
}

// Parallel is the tasks a `@[deterministic]` function spawns.
type Parallel struct {
	Decl  string
	Tasks []Footprint
}

// ExtractParallel reads the spawn sites of every `@[deterministic]`
// function and the atomic accesses each spawned closure makes, through
// the functions it calls.
func ExtractParallel(v *domains.View) []Parallel {
	var out []Parallel
	for _, d := range v.Attributed("deterministic") {
		p := Parallel{Decl: d.Name}
		walk(d.Body, func(t *core.Term) {
			if head(t) != "spawn" || len(t.Args) < 2 {
				return
			}
			f := Footprint{Fn: t.Args[1].String(), Span: t.Span, Reads: map[int64]bool{}, Writes: map[int64]bool{}, Adds: map[int64]bool{}}
			f.collect(v, t.Args[1], map[string]bool{})
			p.Tasks = append(p.Tasks, f)
		})
		if len(p.Tasks) > 0 {
			out = append(out, p)
		}
	}
	return out
}

func head(t *core.Term) string {
	if t != nil && t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
		return t.Args[0].Name
	}
	return ""
}

func walk(t *core.Term, f func(*core.Term)) {
	if t == nil || t.IsType() {
		return
	}
	f(t)
	for _, a := range t.Args {
		walk(a, f)
	}
	for _, c := range t.Cases {
		walk(c.Body, f)
	}
}

func (f *Footprint) collect(v *domains.View, t *core.Term, seen map[string]bool) {
	walk(t, func(x *core.Term) {
		name := head(x)
		switch name {
		case "atomic_get", "atomic_set", "atomic_add", "atomic_cas":
			idx := int64(-1)
			if len(x.Args) > 2 {
				if c, ok := v.Eval(x.Args[2]); ok && (c.Kind == domains.VInt || c.Kind == domains.VNat) {
					idx = c.Int
				}
			}
			if idx < 0 {
				f.Anywhere = true
				return
			}
			switch name {
			case "atomic_get":
				f.Reads[idx] = true
			case "atomic_add":
				f.Adds[idx] = true
			default:
				f.Writes[idx] = true
			}
			return
		}
		callee := name
		if x.Kind == core.KVar {
			callee = x.Name
		}
		if d := v.Decl(callee); d != nil && d.Kind == "fn" && d.Body != nil && !seen[callee] {
			seen[callee] = true
			f.collect(v, d.Body, seen)
		}
	})
}

// CheckDeterministic proves the spawned tasks of each function
// deterministic ("deterministic-parallel-check"): two tasks may both
// touch a word only when neither writes it with atomic_set or
// atomic_cas and they do not mix reads with atomic_add, so every
// interleaving gives the same result (atomic_add commutes with itself).
func (p Parallel) CheckDeterministic() (int, error) {
	pairs := 0
	for i, a := range p.Tasks {
		for _, b := range p.Tasks[:i] {
			pairs++
			if a.Anywhere || b.Anywhere {
				if len(a.Writes)+len(a.Adds)+len(b.Writes)+len(b.Adds) > 0 || a.Anywhere && b.Anywhere {
					return 0, domains.Diagnostic(DiagCode, a.Span, "%s: a task accesses a Shared word that is not a constant, so it may race with %s", p.Decl, b.Fn)
				}
			}
			conflict := func(x, y Footprint) (int64, bool) {
				for w := range x.Writes {
					if y.Reads[w] || y.Writes[w] || y.Adds[w] {
						return w, true
					}
				}
				for w := range x.Adds {
					if y.Reads[w] {
						return w, true
					}
				}
				return 0, false
			}
			w, bad := conflict(a, b)
			if !bad {
				w, bad = conflict(b, a)
			}
			if bad {
				return 0, domains.Diagnostic(DiagCode, a.Span, "%s: this task and the one spawned by %s race on Shared word %d", p.Decl, b.Fn, w)
			}
		}
	}
	return pairs, nil
}

// Transaction is one `handle memory s with tx` of std::stm.
type Transaction struct {
	Decl   string
	Handle *core.Term
	Reads  map[int64]bool
	Writes map[int64]bool
	Any    bool // a TVar index that is not a constant
	Lock   int64
}

const (
	stmHandler = "std::stm::memory"
	stmLocks   = 8
)

// ExtractTransactions reads the module's std::stm transactions and the
// TVars each reads and writes, through the functions it calls.
func ExtractTransactions(v *domains.View) []*Transaction {
	var out []*Transaction
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		walk(d.Body, func(t *core.Term) {
			if t.Kind != core.KHandle || len(t.Args) != 2 {
				return
			}
			ref := t.Args[1]
			if ref.Kind == core.KApp && len(ref.Args) > 0 {
				ref = ref.Args[0]
			}
			if ref.Kind != core.KVar || ref.Name != stmHandler {
				return
			}
			tx := &Transaction{Decl: d.Name, Handle: t, Reads: map[int64]bool{}, Writes: map[int64]bool{}}
			tx.collect(v, t.Args[0], map[string]bool{})
			out = append(out, tx)
		})
	}
	return out
}

func (tx *Transaction) collect(v *domains.View, t *core.Term, seen map[string]bool) {
	walk(t, func(x *core.Term) {
		if x.Kind == core.KPerform {
			op := core.OperationName(x.Name)
			if core.OperationEffect(x.Name) != "Stm" && core.OperationEffect(x.Name) != "std::stm::Stm" {
				return
			}
			if len(x.Args) == 0 {
				return
			}
			c, ok := v.Eval(x.Args[0])
			if !ok || (c.Kind != domains.VInt && c.Kind != domains.VNat) {
				tx.Any = true
				return
			}
			if op == "store" {
				tx.Writes[c.Int] = true
			} else {
				tx.Reads[c.Int] = true
			}
			return
		}
		callee := head(x)
		if x.Kind == core.KVar {
			callee = x.Name
		}
		if d := v.Decl(callee); d != nil && d.Kind == "fn" && d.Body != nil && !seen[callee] {
			seen[callee] = true
			tx.collect(v, d.Body, seen)
		}
	})
}

// Strategy is how a transaction runs: unlocked (a read of one TVar, one
// atomic load) or holding its lock word.
func (tx *Transaction) Strategy() string {
	if !tx.Any && len(tx.Writes) == 0 && len(tx.Reads) <= 1 {
		return "single-load"
	}
	return "lock " + strconv.FormatInt(tx.Lock, 10)
}

// AssignLocks gives transactions with overlapping footprints the same
// lock word and disjoint ones distinct words (modulo the 8 lock words): a
// transaction whose footprint is not constant shares the lock of every
// other.
func AssignLocks(txs []*Transaction) {
	parent := make([]int, len(txs))
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	touches := func(tx *Transaction) map[int64]bool {
		m := maps.Clone(tx.Reads)
		maps.Copy(m, tx.Writes)
		return m
	}
	for i, a := range txs {
		for j := range i {
			b := txs[j]
			shared := a.Any || b.Any
			for w := range touches(a) {
				shared = shared || b.Reads[w] || b.Writes[w]
			}
			if shared {
				parent[find(i)] = find(j)
			}
		}
	}
	number := map[int]int64{}
	for i, tx := range txs {
		r := find(i)
		if _, ok := number[r]; !ok {
			number[r] = int64(len(number)) % stmLocks
		}
		tx.Lock = number[r]
	}
}

// LowerSTM makes every transaction atomic ("stm-lower"): a transaction
// that writes, or reads more than one TVar, becomes
//
//	let l = stm_lock s w in let r = handle memory s with tx in let u = stm_unlock s w in r
//
// with stm_lock spinning on atomic_cas s w 0 1 and stm_unlock storing 0;
// a read of one TVar stays one atomic load. The lock functions are
// elaborated from HILANG and added to the module, and the functions running
// a locked transaction take the lock's effects (shared, div).
func LowerSTM(v *domains.View, txs []*Transaction) (*core.ModuleData, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	locked := false
	for _, tx := range txs {
		locked = locked || tx.Strategy() != "single-load"
	}
	if !locked {
		return &out, nil
	}
	lockName, unlockName := domains.FreshName(&out, "stm_lock"), domains.FreshName(&out, "stm_unlock")
	src := fmt.Sprintf("module stm::generated where\n  partial fn %s (s : Shared) (w : Int) : Int = if atomic_cas s w 0 1 = 0 then 0 else %s s w\n  total fn %s (s : Shared) (w : Int) : Int = let u = atomic_set s w 0 in 0\n",
		lockName, lockName, unlockName)
	span := txs[0].Handle.Span
	gen, err := domains.Generate(src, span, lockName, unlockName)
	if err != nil {
		return nil, fmt.Errorf("ledger: stm lock functions: %w", err)
	}
	lock, unlock := &gen[0], &gen[1]
	out.Decls = append(out.Decls, *lock, *unlock)
	effects := domains.UnionRow(lock.Effect, unlock.Effect)
	changed := map[string]bool{}
	for _, tx := range txs {
		if tx.Strategy() == "single-load" {
			continue
		}
		i := slices.IndexFunc(out.Decls, func(d core.Decl) bool { return d.Name == tx.Decl })
		h := tx.Handle
		s := h.Args[1].Args[1]
		intT := &core.Term{Kind: core.KCon, Name: "Int", Span: h.Span}
		lit := &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(tx.Lock, 10), Value: uint64(tx.Lock), Type: intT, Span: h.Span}
		call := func(d *core.Decl) *core.Term {
			return &core.Term{Kind: core.KApp, Args: []*core.Term{domains.FnRef(d, h.Span), s, lit}, Type: intT, Effect: d.Effect, Span: h.Span}
		}
		bind := func(name string, value, body *core.Term) *core.Term {
			return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name, Mult: ir.Unrestricted, Type: value.Type, Span: h.Span}},
				Args: []*core.Term{value, body}, Type: body.Type, Effect: domains.UnionRow(value.Effect, body.Effect), Span: h.Span}
		}
		r := &core.Term{Kind: core.KVar, Name: "r%stm", Type: h.Type, Span: h.Span}
		wrapped := bind("l%stm", call(lock), bind("r%stm", h, bind("u%stm", call(unlock), r)))
		out.Decls[i].Body = domains.Replace(out.Decls[i].Body, h, wrapped)
		changed[tx.Decl] = true
	}
	// The rows of the functions running locked transactions, and of their
	// callers, take the lock's effects.
	for grew := true; grew; {
		grew = false
		for i := range out.Decls {
			d := &out.Decls[i]
			if changed[d.Name] || d.Body == nil {
				continue
			}
			found := false
			walk(d.Body, func(t *core.Term) {
				if t.Kind == core.KVar && changed[t.Name] {
					found = true
				}
			})
			if found {
				changed[d.Name], grew = true, true
			}
		}
	}
	for i := range out.Decls {
		if changed[out.Decls[i].Name] {
			out.Decls[i].Effect = domains.UnionRow(out.Decls[i].Effect, effects)
		}
	}
	return &out, nil
}
