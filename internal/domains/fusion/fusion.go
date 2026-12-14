// Package fusion implements the program transformations and the
// convergence and memory-model checks of §15.9:
//
//   - stream-fuse and vector-fuse (stream.go, vector.go): pipelines of
//     std::list and std::vector stages become one generated loop;
//   - incr-name (incr.go): self-adjusting memoization of `@[incr]`
//     functions, each call named by its arguments;
//   - ad-lower (ad.go): forward-mode derivatives of `@[grad]` functions;
//   - sfi-lower (sfi.go): guarded array accesses in `@[sfi]` functions;
//   - tensor-lower (tensor.go): elements of matrix expressions computed
//     by loop nests instead of materialized products and sums;
//   - crdt-law-check (this file): the join-semilattice laws of CRDT
//     merges, the library's and merge functions written in HILANG.
//
// The CRDTs are the typed trace of a `Crdt` effect:
//
//	crdt(kind)            kind a constructor GCounter, PNCounter, ORSet or LWW
//	merge(f, samples)     f a total function Int -> Int -> Int, samples a constant std::list of states
package fusion

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the fusion passes.
const DiagCode = "domain-fusion"

// CRDT is a library CRDT a declaration uses.
type CRDT struct {
	Decl, Kind string
	Span       ir.Span
}

// crdtKinds are the library CRDTs by constructor name.
var crdtKinds = map[string]string{"GCounter": "gcounter", "PNCounter": "pncounter", "ORSet": "orset", "LWW": "lww"}

// list reads a std::list value.
func list(v domains.Value) ([]domains.Value, bool) {
	var out []domains.Value
	for v.Kind == domains.VCtor {
		switch {
		case strings.HasSuffix(v.Name, "Nil") && len(v.Fields) == 0:
			return out, true
		case strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2:
			out = append(out, v.Fields[0])
			v = v.Fields[1]
		default:
			return nil, false
		}
	}
	return nil, false
}

// CRDTs reads the library CRDTs the module's traces name.
func CRDTs(v *domains.View) ([]CRDT, error) {
	var out []CRDT
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op != "crdt" {
				continue
			}
			name := ""
			if len(ev.Values) == 1 && ev.Values[0].Kind == domains.VCtor && len(ev.Values[0].Fields) == 0 {
				name = ev.Values[0].Name
				if i := strings.LastIndex(name, "::"); i >= 0 {
					name = name[i+2:]
				}
			}
			kind, ok := crdtKinds[name]
			if !ok {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: crdt takes GCounter, PNCounter, ORSet or LWW", t.Decl)
			}
			out = append(out, CRDT{Decl: t.Decl, Kind: kind, Span: ev.Span})
		}
	}
	return out, nil
}

// crdtState is a replica state for the supported CRDTs over 2 replicas.
type crdtState struct {
	P, N [2]int          // counters per replica
	Add  map[string]bool // OR-set: unique tag "elem#tag"
	Rem  map[string]bool
	TS   int
	Val  int
}

func merge(kind string, a, b crdtState) crdtState {
	switch kind {
	case "gcounter", "pncounter":
		var c crdtState
		for i := range 2 {
			c.P[i], c.N[i] = max(a.P[i], b.P[i]), max(a.N[i], b.N[i])
		}
		return c
	case "orset":
		c := crdtState{Add: map[string]bool{}, Rem: map[string]bool{}}
		for k := range a.Add {
			c.Add[k] = true
		}
		for k := range b.Add {
			c.Add[k] = true
		}
		for k := range a.Rem {
			c.Rem[k] = true
		}
		for k := range b.Rem {
			c.Rem[k] = true
		}
		return c
	}
	if a.TS > b.TS || (a.TS == b.TS && a.Val >= b.Val) { // LWW with value tie-break
		return a
	}
	return b
}

func key(kind string, s crdtState) string {
	switch kind {
	case "gcounter", "pncounter":
		return fmt.Sprint(s.P, s.N)
	case "orset":
		var a, r []string
		for k := range s.Add {
			a = append(a, k)
		}
		for k := range s.Rem {
			r = append(r, k)
		}
		sort.Strings(a)
		sort.Strings(r)
		return fmt.Sprint(a, r)
	}
	return fmt.Sprint(s.TS, s.Val)
}

// Check proves the join-semilattice laws of the CRDT's merge —
// commutativity, associativity, idempotence — exhaustively over small
// states (a finite model of the state lattice), which implies strong
// eventual consistency (Shapiro et al., SSS 2011) ("crdt-law-check").
func (g CRDT) Check() (int, error) {
	kind := g.Kind
	var states []crdtState
	switch kind {
	case "gcounter", "pncounter":
		for a := range 3 {
			for b := range 3 {
				for c := range 2 {
					s := crdtState{P: [2]int{a, b}}
					if kind == "pncounter" {
						s.N = [2]int{c, 1 - c}
					}
					states = append(states, s)
				}
			}
		}
	case "orset":
		tags := []string{"x#1", "x#2", "y#1"}
		for m := 0; m < 1<<len(tags); m++ {
			for r := 0; r < 1<<len(tags); r++ {
				if r&^m != 0 {
					continue // removals only of observed adds
				}
				s := crdtState{Add: map[string]bool{}, Rem: map[string]bool{}}
				for i, t := range tags {
					if m>>i&1 == 1 {
						s.Add[t] = true
					}
					if r>>i&1 == 1 {
						s.Rem[t] = true
					}
				}
				states = append(states, s)
			}
		}
	case "lww":
		for ts := range 3 {
			for v := range 3 {
				states = append(states, crdtState{TS: ts, Val: v})
			}
		}
	default:
		return 0, fmt.Errorf("fusion: %s: unknown CRDT %q", g.Decl, kind)
	}
	checks := 0
	for _, a := range states {
		if key(kind, merge(kind, a, a)) != key(kind, a) {
			return 0, domains.Diagnostic(DiagCode, g.Span, "%s: %s merge is not idempotent", g.Decl, kind)
		}
		for _, b := range states {
			if key(kind, merge(kind, a, b)) != key(kind, merge(kind, b, a)) {
				return 0, domains.Diagnostic(DiagCode, g.Span, "%s: %s merge is not commutative", g.Decl, kind)
			}
			for _, c := range states {
				if key(kind, merge(kind, merge(kind, a, b), c)) != key(kind, merge(kind, a, merge(kind, b, c))) {
					return 0, domains.Diagnostic(DiagCode, g.Span, "%s: %s merge is not associative", g.Decl, kind)
				}
				checks++
			}
		}
	}
	return checks, nil
}

// Merge is a state-based CRDT given as HILANG: its merge function over Int
// states and sample states.
type Merge struct {
	Decl, Fn string
	Samples  []int64
	Span     ir.Span
}

// Merges reads `merge(f, samples)`: f a total function Int -> Int -> Int,
// samples a constant list of states.
func Merges(v *domains.View) ([]Merge, error) {
	var out []Merge
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Op != "merge" {
				continue
			}
			xs, ok := []domains.Value(nil), len(ev.Values) == 2 && ev.Values[0].Kind == domains.VGlobal
			if ok {
				xs, ok = list(ev.Values[1])
			}
			m := Merge{Decl: t.Decl, Span: ev.Span}
			for _, x := range xs {
				ok = ok && (x.Kind == domains.VInt || x.Kind == domains.VNat)
				m.Samples = append(m.Samples, x.Int)
			}
			if !ok {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: merge takes a function and a constant list of states", t.Decl)
			}
			m.Fn = ev.Values[0].Name
			out = append(out, m)
		}
	}
	return out, nil
}

// CheckMerge proves the merge a join-semilattice operation on the samples
// ("crdt-law-check"): commutative, associative and idempotent, so
// replicas converge whatever the order and repetition of merges. It
// evaluates the HILANG function with the view's CORE evaluator.
func (m Merge) CheckMerge(v *domains.View) (int, error) {
	call := func(a, b int64) (int64, error) {
		lit := func(n int64) *core.Term {
			return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10), Value: uint64(n)}
		}
		r, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: m.Fn}, lit(a), lit(b)}})
		if !ok || (r.Kind != domains.VInt && r.Kind != domains.VNat) {
			return 0, domains.Diagnostic(DiagCode, m.Span, "%s: %s %d %d does not evaluate", m.Decl, m.Fn, a, b)
		}
		return r.Int, nil
	}
	laws := 0
	for _, a := range m.Samples {
		aa, err := call(a, a)
		if err != nil {
			return 0, err
		}
		if aa != a {
			return 0, domains.Diagnostic(DiagCode, m.Span, "%s: %s is not idempotent: %s %d %d = %d", m.Decl, m.Fn, m.Fn, a, a, aa)
		}
		for _, b := range m.Samples {
			ab, err := call(a, b)
			if err != nil {
				return 0, err
			}
			ba, err := call(b, a)
			if err != nil {
				return 0, err
			}
			if ab != ba {
				return 0, domains.Diagnostic(DiagCode, m.Span, "%s: %s is not commutative on %d and %d", m.Decl, m.Fn, a, b)
			}
			for _, c := range m.Samples {
				bc, err := call(b, c)
				if err != nil {
					return 0, err
				}
				l, err := call(ab, c)
				if err != nil {
					return 0, err
				}
				r, err := call(a, bc)
				if err != nil {
					return 0, err
				}
				if l != r {
					return 0, domains.Diagnostic(DiagCode, m.Span, "%s: %s is not associative on %d, %d and %d", m.Decl, m.Fn, a, b, c)
				}
				laws++
			}
		}
	}
	return laws, nil
}
