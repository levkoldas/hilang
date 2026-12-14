// Package temporal implements the bitemporal-data passes of §30.4 over the
// program's std::bitemporal histories (`Bitemporal T V Tx` values) and its
// queries (`asOf`, `validAt`, `bitemporalAt`): lifespan and append-only
// constraints, valid-time non-overlap per key and transaction, the
// distinct types of truth and belief, and the erasure of bitemporal
// queries to one-axis selections.
package temporal

import (
	"fmt"
	"sort"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected history or query.
const DiagCode = "domain-temporal"

const lib = "std::bitemporal::"

// Fact is one recorded fact.
type Fact struct {
	Key, From, To, Recorded int64
	Value                   string
	Span                    ir.Span
}

// History is a constant bitemporal history of the program, newest record
// first.
type History struct {
	Decl  string
	Span  ir.Span
	Facts []Fact
}

// Extract returns the program's constant histories.
func Extract(v *domains.View) ([]History, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []History
	for _, g := range typed.Globals(v, lib+"Bitemporal") {
		if !g.Constant {
			continue
		}
		h := History{Decl: g.Decl.Name, Span: g.Decl.Span}
		if typed.Ctor(g.Value) != "History" || len(g.Value.Fields) != 1 {
			return nil, domains.Diagnostic(DiagCode, g.Decl.Span, "%s: a history must be a constant History", g.Decl.Name)
		}
		facts, err := r.List(g.Value.Fields[0], g.Decl.Span, "a history's facts")
		if err != nil {
			return nil, err
		}
		for _, f := range facts {
			span := f.Span
			if span == (ir.Span{}) {
				span = g.Decl.Span
			}
			x := Fact{Span: span}
			for name, dst := range map[string]*int64{"key": &x.Key, "validFrom": &x.From, "validTo": &x.To, "recordedAt": &x.Recorded} {
				if *dst, err = r.IntField(f, name, span); err != nil {
					return nil, err
				}
			}
			val, err := r.Field(f, "value", span)
			if err != nil {
				return nil, err
			}
			x.Value = val.String()
			h.Facts = append(h.Facts, x)
		}
		out = append(out, h)
	}
	return out, nil
}

// CheckKeys proves the lifespan constraints ("temporal-key-check"): every
// fact's valid interval is non-empty, its transaction time is not
// negative, and the history is append-only — newest record first, so
// transaction times never increase along it.
func (h History) CheckKeys() error {
	for i, f := range h.Facts {
		if f.From >= f.To {
			return domains.Diagnostic(DiagCode, f.Span, "%s: key %d holds during the empty interval [%d, %d)", h.Decl, f.Key, f.From, f.To)
		}
		if f.Recorded < 0 {
			return domains.Diagnostic(DiagCode, f.Span, "%s: key %d is recorded at %d, before the clock starts", h.Decl, f.Key, f.Recorded)
		}
		if i > 0 && f.Recorded > h.Facts[i-1].Recorded {
			return domains.Diagnostic(DiagCode, f.Span, "%s: a record at %d follows one at %d: the history is newest first and append-only",
				h.Decl, f.Recorded, h.Facts[i-1].Recorded)
		}
	}
	return nil
}

// CheckNonOverlap requires that one transaction never asserts two values
// for a key at the same valid time ("bitemporal-nonoverlap"): facts of a
// key recorded at the same transaction time have disjoint valid
// intervals. It returns the number of pairs compared.
func (h History) CheckNonOverlap() (int, error) {
	pairs := 0
	for i, a := range h.Facts {
		for _, b := range h.Facts[i+1:] {
			if a.Key != b.Key || a.Recorded != b.Recorded {
				continue
			}
			pairs++
			if a.From < b.To && b.From < a.To {
				return pairs, domains.Diagnostic(DiagCode, b.Span, "%s: the transaction at %d records key %d over [%d, %d) and [%d, %d), which overlap",
					h.Decl, a.Recorded, a.Key, a.From, a.To, b.From, b.To)
			}
		}
	}
	return pairs, nil
}

// At is the Go model of bitemporalAt: the newest fact of key recorded by
// tx that is valid at vt.
func (h History) At(key, vt, tx int64) (string, bool) {
	for _, f := range h.Facts {
		if f.Key == key && f.Recorded <= tx && f.From <= vt && vt < f.To {
			return f.Value, true
		}
	}
	return "", false
}

// Probes are the keys and times at which every query's answer can change:
// each fact's key, its interval ends and its transaction time, and the
// times just before.
func (h History) Probes() (keys, times []int64) {
	ks, ts := map[int64]bool{}, map[int64]bool{}
	for _, f := range h.Facts {
		ks[f.Key] = true
		for _, t := range []int64{f.From, f.To, f.Recorded} {
			ts[t], ts[t-1] = true, true
		}
	}
	for k := range ks {
		keys = append(keys, k)
	}
	for t := range ts {
		times = append(times, t)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
	return keys, times
}

func lit(x int64, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(x, 10), Value: uint64(x), Span: span,
		Type: &core.Term{Kind: core.KCon, Name: "Int"}}
}

// optional reads an Option value.
func optional(v domains.Value) (string, bool, error) {
	switch typed.Ctor(v) {
	case "None":
		return "", false, nil
	case "Some":
		if len(v.Fields) == 1 {
			return v.Fields[0].String(), true, nil
		}
	}
	return "", false, fmt.Errorf("not an Option: %s", v)
}

// CheckErasure validates the erasure of bitemporal queries
// ("snapshot-equiv"): at every probe key and pair of times it evaluates
// the library's bitemporalAt, holdsAt ∘ asOf and believedBy ∘ validAt on
// the history and requires all three to agree with each other and with
// the model. The library proves the two equations (bitemporal_asOf,
// bitemporal_validAt); this re-checks them on the program's data through
// the code that runs. It returns the number of probes.
func (h History) CheckErasure(v *domains.View) (int, error) {
	keys, times := h.Probes()
	b := &core.Term{Kind: core.KVar, Name: h.Decl, Span: h.Span}
	n := 0
	for _, k := range keys {
		for _, vt := range times {
			for _, tx := range times {
				want, wantOK := h.At(k, vt, tx)
				kt, vtt, txt := lit(k, h.Span), lit(vt, h.Span), lit(tx, h.Span)
				queries := map[string]*core.Term{
					"bitemporalAt":         typed.Apply(v, lib+"bitemporalAt", h.Span, kt, vtt, txt, b),
					"holdsAt (asOf)":       typed.Apply(v, lib+"holdsAt", h.Span, vtt, typed.Apply(v, lib+"asOf", h.Span, kt, txt, b)),
					"believedBy (validAt)": typed.Apply(v, lib+"believedBy", h.Span, txt, typed.Apply(v, lib+"validAt", h.Span, kt, vtt, b)),
				}
				for name, q := range queries {
					val, ok := v.Eval(q)
					if !ok {
						return n, domains.Diagnostic(DiagCode, h.Span, "%s: %s does not evaluate on the history", h.Decl, name)
					}
					got, gotOK, err := optional(val)
					if err != nil {
						return n, domains.Diagnostic(DiagCode, h.Span, "%s: %s: %v", h.Decl, name, err)
					}
					if gotOK != wantOK || got != want {
						return n, domains.Diagnostic(DiagCode, h.Span, "%s: %s of key %d at valid time %d as of %d is %s, the snapshot holds %s",
							h.Decl, name, k, vt, tx, show(got, gotOK), show(want, wantOK))
					}
					n++
				}
			}
		}
	}
	return n, nil
}

func show(s string, ok bool) string {
	if !ok {
		return "nothing"
	}
	return s
}

// Query is a call of a bitemporal query in the program.
type Query struct {
	Decl, Kind string
	Result     string // the type constructor of its result
	Span       ir.Span
}

// queryResult is the type each query returns.
var queryResult = map[string]string{"asOf": lib + "Valid", "validAt": lib + "Tx", "bitemporalAt": "std::option::Option"}

// Queries types the program's bitemporal queries ("temporal-query-type"):
// asOf returns a valid-time history (Valid), validAt a transaction-time
// history (Tx) and bitemporalAt a value, and nothing else may build the
// first two: a history of beliefs assembled by the program's own
// ValidHistory or TxHistory would pass belief off as truth (or the
// reverse), so the constructors are rejected outside the library.
func Queries(v *domains.View) ([]Query, error) {
	for _, ctor := range []string{"ValidHistory", "TxHistory"} {
		if calls := typed.Calls(v, lib+ctor); len(calls) > 0 {
			c := calls[0]
			return nil, domains.Diagnostic(DiagCode, c.Term.Span, "%s: %s builds a %s history the bitemporal queries did not produce",
				c.Decl.Name, ctor, map[string]string{"ValidHistory": "valid-time", "TxHistory": "transaction-time"}[ctor])
		}
	}
	var out []Query
	for _, kind := range []string{"asOf", "validAt", "bitemporalAt"} {
		for _, c := range typed.Calls(v, lib+kind) {
			got := typed.Head(c.Term.Type)
			if got != queryResult[kind] {
				return nil, domains.Diagnostic(DiagCode, c.Term.Span, "%s: %s returns %s, not %s", c.Decl.Name, kind, got, queryResult[kind])
			}
			out = append(out, Query{Decl: c.Decl.Name, Kind: kind, Result: got, Span: c.Term.Span})
		}
	}
	return out, nil
}
