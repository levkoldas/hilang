package txn

import (
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Promotion is a read of a snapshot-isolation program promoted to an
// identity write.
type Promotion struct {
	Decl string
	Tx   int64
	Key  string
	Span ir.Span
	read Op
}

// rw is a read-write antidependency from the reader to a concurrent
// committed writer of the key.
type rw struct {
	from, to *Tx
	read     Op
}

func (h History) antidependencies() []rw {
	var out []rw
	txs := h.committed()
	for _, a := range txs {
		for _, b := range txs {
			if a == b || !concurrent(a, b) {
				continue
			}
			wb := writes(b)
			for _, op := range a.Ops {
				if op.Kind == "read" && wb[op.Key] {
					out = append(out, rw{a, b, op})
				}
			}
		}
	}
	return out
}

// Promotions finds the dangerous structures of a snapshot-isolation history
// (Fekete, Liarokapis, O'Neil, O'Neil and Shasha, "Making Snapshot Isolation
// Serializable", TODS 2005): a pivot transaction with an incoming and an
// outgoing read-write antidependency between concurrent transactions. The
// read of the pivot's outgoing edge is promoted, one promotion per
// (transaction, key).
func (h History) Promotions() []Promotion {
	if h.Level != "snapshot" {
		return nil
	}
	edges := h.antidependencies()
	seen := map[[2]any]bool{}
	var out []Promotion
	for _, in := range edges {
		for _, o := range edges {
			if in.to != o.from {
				continue
			}
			k := [2]any{o.from.ID, o.read.Key}
			if seen[k] {
				continue
			}
			seen[k] = true
			out = append(out, Promotion{Decl: h.Decl, Tx: o.from.ID, Key: o.read.Key, Span: o.read.Span, read: o.read})
		}
	}
	slices.SortFunc(out, func(a, b Promotion) int {
		if a.Tx != b.Tx {
			return int(a.Tx - b.Tx)
		}
		return strings.Compare(a.Key, b.Key)
	})
	return out
}

// Promote rewrites every promoted read `perform read(tx, k, v)` of the
// module to `let r = perform read(tx, k, v) in let w = perform write(tx, k,
// v) in r` ("weak-iso-transform"): the identity write leaves every value
// the program computes unchanged and turns the write skew through the pivot
// into a write-write conflict that snapshot isolation's first-committer-wins
// rule aborts.
func Promote(v *domains.View, ps []Promotion) (*core.ModuleData, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	for _, p := range ps {
		r := p.read.Term
		if r == nil || len(r.Args) != 3 {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: the read of %s by transaction %d is not a perform of three arguments", p.Decl, p.Key, p.Tx)
		}
		label, ok := strings.CutSuffix(r.Name, "read")
		if !ok {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: %s is not a read operation", p.Decl, r.Name)
		}
		effect := v.Effect(core.OperationEffect(r.Name))
		var write *core.Op
		if effect != nil {
			for _, op := range effect.Ops {
				if op != nil && op.Name == "write" {
					write = op
				}
			}
		}
		if write == nil {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: effect %s has no write operation to promote the read of %s to", p.Decl, core.OperationEffect(r.Name), p.Key)
		}
		result := write.Type
		for range 3 {
			if result == nil || result.Kind != core.KPi || len(result.Args) != 1 {
				return nil, domains.Diagnostic(DiagCode, write.Span, "%s: write does not take a transaction, a key and a value", p.Decl)
			}
			result = result.Args[0]
		}
		w := &core.Term{Kind: core.KPerform, Name: label + "write", Binds: r.Binds, Args: slices.Clone(r.Args),
			Type: result, Effect: r.Effect, Span: r.Span}
		bind := func(name string, value, body *core.Term) *core.Term {
			return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name, Mult: ir.Unrestricted, Type: value.Type, Span: r.Span}},
				Args: []*core.Term{value, body}, Type: body.Type, Effect: domains.UnionRow(value.Effect, body.Effect), Span: r.Span}
		}
		ref := &core.Term{Kind: core.KVar, Name: "r%promote", Type: r.Type, Span: r.Span}
		wrapped := bind("r%promote", r, bind("w%promote", w, ref))
		i := slices.IndexFunc(out.Decls, func(d core.Decl) bool { return d.Name == p.Decl })
		if i < 0 {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: declaration not found", p.Decl)
		}
		body := domains.Replace(out.Decls[i].Body, r, wrapped)
		if body == out.Decls[i].Body {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: the read of %s by transaction %d is not in the declaration body", p.Decl, p.Key, p.Tx)
		}
		out.Decls[i].Body = body
	}
	return &out, nil
}

// VerifyPromotion checks the transformed history after against the
// original before: (1) semantics — removing the identity writes inserted
// for the promotions gives back exactly the original operations, each
// identity write writing the value its read returned; (2) the theorem —
// every dangerous structure left in the transformed history has its
// pivot's outgoing antidependency doubled by a write-write conflict between
// the same concurrent transactions, so first-committer-wins aborts one of
// them and every snapshot-isolation execution of the program is
// serializable.
func VerifyPromotion(before, after History, ps []Promotion) error {
	inserted := map[[2]any]bool{}
	for _, p := range ps {
		inserted[[2]any{p.Tx, p.Key}] = true
	}
	var kept []Op
	for i, op := range after.Ops {
		if op.Kind == "write" && i > 0 {
			prev := after.Ops[i-1]
			if prev.Kind == "read" && prev.Tx == op.Tx && prev.Key == op.Key && prev.Value == op.Value && prev.Span == op.Span && inserted[[2]any{op.Tx, op.Key}] {
				continue
			}
		}
		kept = append(kept, op)
	}
	if len(kept) != len(before.Ops) {
		return domains.Diagnostic(DiagCode, before.Span, "%s: the transformed history has %d operations besides the identity writes, the original %d", before.Decl, len(kept), len(before.Ops))
	}
	for i, op := range kept {
		o := before.Ops[i]
		if op.Kind != o.Kind || op.Tx != o.Tx || op.Key != o.Key || op.Value != o.Value {
			return domains.Diagnostic(DiagCode, o.Span, "%s: the transform changed %s(%d, %s, %d)", before.Decl, o.Kind, o.Tx, o.Key, o.Value)
		}
	}
	edges := after.antidependencies()
	for _, in := range edges {
		for _, o := range edges {
			if in.to != o.from {
				continue
			}
			if !writes(o.from)[o.read.Key] {
				return domains.Diagnostic(DiagCode, o.read.Span, "%s: the pivot %d still reads %s, which %d writes concurrently, without a write-write conflict", after.Decl, o.from.ID, o.read.Key, o.to.ID)
			}
		}
	}
	return nil
}
