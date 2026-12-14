// Package protocol implements the security-protocol passes of §44.3 over
// the symbolic Dolev–Yao model.
//
// A protocol is the std::protocol SecurityProtocol value a program
// declares with `CryptoProtocol.verify`: fresh and long-term names, the
// attacker's initial knowledge, secrecy claims, and roles whose steps
// send and receive Msg terms — atoms, pair, enc(k, m) (symmetric
// encryption), aenc(pk(k), m), h(m), and Diffie–Hellman exp(g, x) /
// exp(exp(g, x), y) — and raise authentication events. An implementation
// of a role is a HILANG function that starts with `implement "role"` and
// exchanges messages with `transmit` and `receive`.
package protocol

import (
	"slices"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// Term is a message term.
type Term struct {
	Fn    string // "" for atoms
	Name  string
	Args  []*Term
	Input int // > 0: the message an implementation received in its Input-th receive
	Span  ir.Span
}

func (t *Term) String() string {
	if t.Input > 0 {
		return "input" + strings.Repeat("'", t.Input)
	}
	if t.Fn == "" {
		return t.Name
	}
	parts := make([]string, len(t.Args))
	for i, a := range t.Args {
		parts[i] = a.String()
	}
	return t.Fn + "(" + strings.Join(parts, ", ") + ")"
}

// normalize applies the Diffie–Hellman equation exp(exp(g, x), y) =
// exp(exp(g, y), x): nested exponents are flattened to exp(g, x·y) with the
// exponent factors sorted (represented as exp(base, pair-free product
// "mul" of sorted atoms).
func normalize(t *Term) *Term {
	for i, a := range t.Args {
		t.Args[i] = normalize(a)
	}
	if t.Fn != "exp" {
		return t
	}
	base, factors := t.Args[0], slices.Clone(t.Args[1:])
	for base.Fn == "exp" {
		factors = append(factors, base.Args[1:]...)
		base = base.Args[0]
	}
	sort.Slice(factors, func(i, j int) bool { return factors[i].String() < factors[j].String() })
	return &Term{Fn: "exp", Args: append([]*Term{base}, factors...), Span: t.Span}
}

// Knowledge is the attacker's saturated knowledge.
type Knowledge struct {
	set map[string]*Term
}

// NewKnowledge closes terms under Dolev–Yao analysis: projection of pairs
// and decryption with derivable keys, to a fixpoint (the "analysis then
// synthesis" normal form of Paulson's inductive method).
func NewKnowledge(terms []*Term) *Knowledge {
	k := &Knowledge{set: map[string]*Term{}}
	for _, t := range terms {
		k.set[t.String()] = t
	}
	for changed := true; changed; {
		changed = false
		for _, t := range k.list() {
			var parts []*Term
			switch t.Fn {
			case "pair":
				parts = t.Args
			case "enc":
				if k.Derives(t.Args[0]) {
					parts = []*Term{t.Args[1]}
				}
			case "aenc":
				if key := t.Args[0]; key.Fn == "pk" && k.Derives(key.Args[0]) {
					parts = []*Term{t.Args[1]}
				}
			}
			for _, p := range parts {
				if _, ok := k.set[p.String()]; !ok {
					k.set[p.String()] = p
					changed = true
				}
			}
		}
	}
	return k
}

func (k *Knowledge) list() []*Term {
	keys := make([]string, 0, len(k.set))
	for s := range k.set {
		keys = append(keys, s)
	}
	sort.Strings(keys)
	out := make([]*Term, len(keys))
	for i, s := range keys {
		out[i] = k.set[s]
	}
	return out
}

// Derives decides whether the attacker can synthesize t: known terms,
// constructors applied to derivable arguments, public keys and the DH
// rule (exp(g, x·y) from exp(g, x·…) and the missing factors).
func (k *Knowledge) Derives(t *Term) bool {
	if _, ok := k.set[t.String()]; ok {
		return true
	}
	switch t.Fn {
	case "":
		return false
	case "exp":
		base, factors := t.Args[0], t.Args[1:]
		if !k.Derives(base) {
			return false
		}
		// Some known exp(base, S) with S ⊆ factors plus the rest derivable.
		for _, known := range k.set {
			if known.Fn != "exp" || known.Args[0].String() != base.String() {
				continue
			}
			if rest, ok := subtract(factors, known.Args[1:]); ok && allDerivable(k, rest) {
				return true
			}
		}
		return allDerivable(k, factors)
	}
	for _, a := range t.Args {
		if !k.Derives(a) {
			return false
		}
	}
	return true
}

func allDerivable(k *Knowledge, ts []*Term) bool {
	for _, t := range ts {
		if !k.Derives(t) {
			return false
		}
	}
	return true
}

// subtract removes the multiset b from a.
func subtract(a, b []*Term) ([]*Term, bool) {
	left := append([]*Term(nil), a...)
	for _, x := range b {
		found := false
		for i, y := range left {
			if y.String() == x.String() {
				left = append(left[:i], left[i+1:]...)
				found = true
				break
			}
		}
		if !found {
			return nil, false
		}
	}
	return left, true
}
