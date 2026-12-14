// Package mech implements the mechanism-design passes of §28.4 for
// single-parameter auctions of k identical items on a finite value grid,
// whose allocation and payment rules are HILANG functions (std::mech): the
// allocation's feasibility and monotonicity, dominant-strategy incentive
// compatibility and individual rationality checked as relational
// properties (truthful utility ≥ 0 and ≥ the utility of any misreport) by
// evaluating the program's own rules on every profile, Myerson
// critical-value payments synthesized as HILANG code, and the declared
// tie-breaking rule.
//
// Programs perform the std::mech operation `auction` with a Mechanism.
package mech

import (
	"fmt"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the mechanism passes.
const DiagCode = "domain-mech"

// Market is one declared mechanism with its rules as HILANG values.
type Market struct {
	Decl    string
	Span    ir.Span // the mechanism
	N, K, V int
	Rule    domains.Value // the allocation rule
	Pricing string        // FirstPrice, CriticalValue or PayBy
	Pay     domains.Value
	Lowest  bool // ties go to the lowest index
	v       *domains.View
	ev      *domains.Evaluator
	alloc   map[string][]bool
	pays    map[string]int
}

// Extract reads every declared mechanism.
func Extract(v *domains.View) ([]*Market, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []*Market
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op != "auction" || len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			m := &Market{Decl: t.Decl, Span: x.Span, v: v, ev: v.Evaluator(), alloc: map[string][]bool{}, pays: map[string]int{}}
			if m.Span == (ir.Span{}) {
				m.Span = ev.Span
			}
			for _, f := range []struct {
				name string
				to   *int
			}{{"bidders", &m.N}, {"items", &m.K}, {"grid", &m.V}} {
				n, err := r.IntField(x, f.name, ev.Span)
				if err != nil {
					return nil, err
				}
				*f.to = int(n)
			}
			var err error
			if m.Rule, err = r.Field(x, "allocate", ev.Span); err != nil {
				return nil, err
			}
			pay, err := r.Field(x, "payment", ev.Span)
			if err != nil {
				return nil, err
			}
			m.Pricing = typed.Ctor(pay)
			if m.Pricing == "PayBy" {
				m.Pay = pay.Fields[0]
			}
			ties, err := r.Field(x, "ties", ev.Span)
			if err != nil {
				return nil, err
			}
			m.Lowest = typed.Ctor(ties) == "LowestIndex"
			if m.N < 1 || m.N > 4 || m.V < 1 || m.V > 12 {
				return nil, domains.Diagnostic(DiagCode, m.Span, "%s: exhaustive checking needs 1 ≤ bidders ≤ 4 and 1 ≤ grid ≤ 12", t.Decl)
			}
			if m.K < 1 || m.K > m.N {
				return nil, domains.Diagnostic(DiagCode, m.Span, "%s: %d items for %d bidders", t.Decl, m.K, m.N)
			}
			out = append(out, m)
		}
	}
	return out, nil
}

func key(bids []int) string {
	var b strings.Builder
	for _, x := range bids {
		b.WriteString(strconv.Itoa(x))
		b.WriteByte(',')
	}
	return b.String()
}

// list is the CORE term of a list of Int literals.
func (m *Market) list(xs []int) *core.Term { return IntList(m.v, xs) }

// IntList is the CORE term of a std::list List Int of literals in v: each
// constructor applied to Int for its erased element type.
func IntList(v *domains.View, xs []int) *core.Term {
	ctor := func(name string, args ...*core.Term) *core.Term {
		if _, ok := v.Ctor(name); !ok {
			name = "std::list::" + name
		}
		head := []*core.Term{{Kind: core.KVar, Name: name}}
		if c, ok := v.Ctor(name); ok {
			for ty := c.Ctor.Type; ty != nil && ty.Kind == core.KPi && len(ty.Binds) > 0 && ty.Binds[0] != nil && ty.Binds[0].Mult == ir.Erased; {
				head = append(head, &core.Term{Kind: core.KCon, Name: "Int"})
				if len(ty.Args) == 0 {
					break
				}
				ty = ty.Args[0]
			}
		}
		if len(head) == 1 && len(args) == 0 {
			return head[0]
		}
		return &core.Term{Kind: core.KApp, Args: append(head, args...)}
	}
	out := ctor("Nil")
	for i := len(xs) - 1; i >= 0; i-- {
		out = ctor("Cons", &core.Term{Kind: core.KLit, Name: "int", Text: strconv.Itoa(xs[i])}, out)
	}
	return out
}

// call applies a function value to arguments.
func (m *Market) call(f domains.Value, args ...*core.Term) (domains.Value, error) {
	t := &core.Term{Kind: core.KApp, Args: append([]*core.Term{{Kind: core.KVar, Name: "f"}}, args...)}
	out, ok := m.ev.Eval(t, map[string]domains.Value{"f": f})
	if !ok {
		return domains.Value{}, domains.Diagnostic(DiagCode, m.Span, "%s: the mechanism's rule does not evaluate on %s", m.Decl, t)
	}
	return out, nil
}

// Allocate evaluates the program's allocation rule on a bid profile.
func (m *Market) Allocate(bids []int) ([]bool, error) {
	k := key(bids)
	if w, ok := m.alloc[k]; ok {
		return w, nil
	}
	val, err := m.call(m.Rule, m.list(bids))
	if err != nil {
		return nil, err
	}
	xs, err := typed.Reader{V: m.v, Code: DiagCode}.List(val, m.Span, "the allocation")
	if err != nil {
		return nil, err
	}
	if len(xs) != len(bids) {
		return nil, domains.Diagnostic(DiagCode, m.Span, "%s: the allocation of %v has %d entries for %d bidders", m.Decl, bids, len(xs), len(bids))
	}
	w := make([]bool, len(xs))
	winners := 0
	for i, x := range xs {
		if x.Kind != domains.VBool {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: the allocation of %v is not a list of Bool", m.Decl, bids)
		}
		w[i] = x.Bool
		if x.Bool {
			winners++
		}
	}
	if winners > m.K {
		return nil, domains.Diagnostic(DiagCode, m.Span, "%s: the allocation of %v gives %d items, the mechanism has %d", m.Decl, bids, winners, m.K)
	}
	m.alloc[k] = w
	return w, nil
}

// Critical is bidder i's critical value: the least bid on the grid at
// which i still wins given the others' bids (Myerson 1981).
func (m *Market) Critical(bids []int, i int) (int, bool, error) {
	b := append([]int(nil), bids...)
	for v := 0; v <= m.V; v++ {
		b[i] = v
		w, err := m.Allocate(b)
		if err != nil {
			return 0, false, err
		}
		if w[i] {
			return v, true, nil
		}
	}
	return 0, false, nil
}

// Payment is what bidder i pays under the profile and the declared rule.
func (m *Market) Payment(bids []int, i int) (int, error) {
	w, err := m.Allocate(bids)
	if err != nil {
		return 0, err
	}
	switch m.Pricing {
	case "FirstPrice":
		if !w[i] {
			return 0, nil
		}
		return bids[i], nil
	case "CriticalValue":
		if !w[i] {
			return 0, nil
		}
		c, _, err := m.Critical(bids, i)
		return c, err
	case "PayBy":
		k := key(bids) + strconv.Itoa(i)
		if p, ok := m.pays[k]; ok {
			return p, nil
		}
		val, err := m.call(m.Pay, m.list(bids), &core.Term{Kind: core.KLit, Name: "int", Text: strconv.Itoa(i)})
		if err != nil {
			return 0, err
		}
		if val.Kind != domains.VInt && val.Kind != domains.VNat {
			return 0, domains.Diagnostic(DiagCode, m.Span, "%s: the payment is not an integer", m.Decl)
		}
		m.pays[k] = int(val.Int)
		return int(val.Int), nil
	}
	return 0, domains.Diagnostic(DiagCode, m.Span, "%s: the mechanism has no payment rule", m.Decl)
}

func (m *Market) profiles(fn func([]int) error) error {
	b := make([]int, m.N)
	var rec func(i int) error
	rec = func(i int) error {
		if i == m.N {
			return fn(b)
		}
		for v := 0; v <= m.V; v++ {
			b[i] = v
			if err := rec(i + 1); err != nil {
				return err
			}
		}
		return nil
	}
	return rec(0)
}

// CheckMonotone proves the allocation monotone in each bidder's own bid
// ("monotonicity-infer") and returns the witness: per bidder and opponent
// profile, a threshold (critical value) above which the bidder wins.
func (m *Market) CheckMonotone() (int, error) {
	thresholds := 0
	err := m.profiles(func(b []int) error {
		for i := range b {
			if b[i] != 0 {
				continue // one check per opponent profile
			}
			won := false
			c := append([]int(nil), b...)
			for v := 0; v <= m.V; v++ {
				c[i] = v
				w, err := m.Allocate(c)
				if err != nil {
					return err
				}
				if won && !w[i] {
					return domains.Diagnostic(DiagCode, m.Span, "%s: the allocation is not monotone: bidder %d wins at a lower bid but loses at %d against %v", m.Decl, i, v, c)
				}
				won = won || w[i]
			}
			thresholds++
		}
		return nil
	})
	return thresholds, err
}

func (m *Market) utility(bids []int, i, value int) (int, error) {
	w, err := m.Allocate(bids)
	if err != nil || !w[i] {
		return 0, err
	}
	p, err := m.Payment(bids, i)
	return value - p, err
}

// CheckIC proves dominant-strategy incentive compatibility and individual
// rationality as relational properties ("ic-refinement-check"): for every
// profile of others' bids, true value v and misreport r of every bidder,
// u(v, v) ≥ u(v, r) and u(v, v) ≥ 0 with quasi-linear utility v·x − p.
// Exhaustive over the grid: O(n·(V+1)^(n+1)) evaluations.
func (m *Market) CheckIC() (int, error) {
	checks := 0
	err := m.profiles(func(b []int) error {
		for i := range b {
			v := b[i]
			truth, err := m.utility(b, i, v)
			if err != nil {
				return err
			}
			if truth < 0 {
				return domains.Diagnostic(DiagCode, m.Span, "%s: not individually rational: bidder %d bidding its value %d against %v has utility %d", m.Decl, i, v, b, truth)
			}
			c := append([]int(nil), b...)
			for r := 0; r <= m.V; r++ {
				c[i] = r
				u, err := m.utility(c, i, v)
				if err != nil {
					return err
				}
				if u > truth {
					return domains.Diagnostic(DiagCode, m.Span, "%s: not truthful: bidder %d with value %d gains by bidding %d (utility %d > %d) against %v", m.Decl, i, v, r, u, truth, b)
				}
				checks++
			}
		}
		return nil
	})
	return checks, err
}

// PaymentSource is the HILANG module of the mechanism's critical-value
// payment ("payment-synth"):
//
//	decl_payment (allocate : List Int -> List Bool) (bids : List Int) (i : Int) : Int
//
// std::mech.criticalPayment specialized to the mechanism's grid; applied
// to the allocation rule it is the unique payment that makes a monotone
// allocation truthful with losers paying nothing.
func (m *Market) PaymentSource() (string, string) {
	name := typed.Base(m.Decl) + "_payment"
	return fmt.Sprintf(`module generated::%s where
  @[open] import std::list
  @[open] import std::mech

  /// The critical-value payment of bidder i on the grid 0..%d.
  total fn %s (allocate : List Int -> List Bool) (bids : List Int) (i : Int) : Int = criticalPayment allocate %d bids i
`, name, m.V, name, m.V), name
}

// SynthesizePayments proves the allocation monotone and the critical-value
// payments truthful and individually rational ("payment-synth"), and
// checks the synthesized HILANG payment (evaluated by pay) against them on
// every profile.
func (m *Market) SynthesizePayments(pay func(bids []int, i int) (int, error)) (int, error) {
	if _, err := m.CheckMonotone(); err != nil {
		return 0, err
	}
	c := *m
	c.Pricing = "CriticalValue"
	n, err := c.CheckIC()
	if err != nil {
		return 0, err
	}
	err = m.profiles(func(b []int) error {
		for i := range b {
			want, err := c.Payment(b, i)
			if err != nil {
				return err
			}
			got, err := pay(b, i)
			if err != nil {
				return err
			}
			if got != want {
				return domains.Diagnostic(DiagCode, m.Span, "%s: the synthesized payment of bidder %d on %v is %d, the critical value %d", m.Decl, i, b, got, want)
			}
		}
		return nil
	})
	return n, err
}

// CheckTies proves the allocation follows the declared tie-breaking rule
// ("tie-break-verify"): whenever two bidders bid the same and exactly one
// of them wins, the winner is the lower index (LowestIndex) or the higher
// (HighestIndex).
func (m *Market) CheckTies() (int, error) {
	ties := 0
	err := m.profiles(func(b []int) error {
		w, err := m.Allocate(b)
		if err != nil {
			return err
		}
		for i := range b {
			for j := i + 1; j < len(b); j++ {
				if b[i] != b[j] || w[i] == w[j] {
					continue
				}
				ties++
				if w[i] != m.Lowest {
					rule, winner := "HighestIndex", i
					if m.Lowest {
						rule, winner = "LowestIndex", j
					}
					return domains.Diagnostic(DiagCode, m.Span, "%s: on %v bidders %d and %d tie and %d wins, against %s", m.Decl, b, i, j, winner, rule)
				}
			}
		}
		return nil
	})
	return ties, err
}
