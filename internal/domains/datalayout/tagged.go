package datalayout

import (
	"math"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// Tagged is the representation tagged-repr chose for one data type.
type Tagged struct {
	Type string
	Repr string // the repr hint added
}

// sentinelCandidates are the sentinel values tried, cheapest compare
// first (a zero or minus-one test).
var sentinelCandidates = []int64{0, -1, math.MinInt64, math.MaxInt64}

// Tag chooses a word representation for every data declaration marked
// `@[layout(tagged)]` ("tagged-repr") from its constructors' range
// refinements and adds it as the representation hint the backend lays the
// values out by (core/repr.go; backend/data.go):
//
//   - one nullary and one unary constructor: the nullary value becomes a
//     sentinel the payload's refinement excludes, so the value is the
//     payload word itself (no tag, no allocation);
//   - otherwise every constructor's tag and fields packed into one word,
//     each field in its proved bit range (small-integer unboxing).
//
// A choice is kept only when the kernel's prover validates it (sentinel
// uniqueness; every field's range within its share of the word), the same
// check every repr hint gets (F18). A type with no provable word
// representation is an error at its declaration; one that already has a
// repr hint is left as written.
func Tag(v *domains.View) (*core.ModuleData, []Tagged, error) {
	var out *core.ModuleData
	var chosen []Tagged
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		args, ok := attr(d, "layout")
		if !ok || !slices.Contains(args, "tagged") {
			continue
		}
		if d.Kind != "data" {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[layout(tagged)] applies to data and structure declarations", d.Name)
		}
		if _, has := attr(d, "repr"); has {
			continue
		}
		var candidates []string
		if sentinelShape(d) {
			for _, n := range sentinelCandidates {
				candidates = append(candidates, "repr(sentinel, "+strconv.FormatInt(n, 10)+")")
			}
		}
		candidates = append(candidates, "repr(packed, 64)")
		var lastErr error
		picked := ""
		for _, c := range candidates {
			trial := *d
			trial.Attributes = append(slices.Clone(d.Attributes), c)
			if _, err := core.ReprOf(&trial); err != nil {
				lastErr = err
				continue
			}
			picked = c
			break
		}
		if picked == "" {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: no word representation is provable from the refinements: %v", d.Name, lastErr)
		}
		if out == nil {
			md := *v.Data
			md.Decls = slices.Clone(v.Data.Decls)
			out = &md
		}
		out.Decls[i].Attributes = append(slices.Clone(d.Attributes), picked)
		chosen = append(chosen, Tagged{Type: d.Name, Repr: picked})
	}
	return out, chosen, nil
}

// sentinelShape reports whether a data type has one nullary and one unary
// constructor.
func sentinelShape(d *core.Decl) bool {
	if len(d.Ctors) != 2 {
		return false
	}
	a, b := fieldCount(d.Ctors[0].Type), fieldCount(d.Ctors[1].Type)
	return a+b == 1
}

func fieldCount(t *core.Term) int {
	n := 0
	for t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0 {
		if t.Binds[0].Mult != 0 {
			n++
		}
		t = t.Args[0]
	}
	return n
}
