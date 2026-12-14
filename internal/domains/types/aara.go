package types

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// Path is one way through an arm: its constant cost and the analyzed
// functions it applies to the matched list's tail (with repetition).
type Path struct {
	Cost  int64
	Calls []string // sorted
}

// Equation is the cost recurrence of a function that recurses on a list
// parameter: the worst-case cost of its Nil arm, and the paths through
// its Cons arm. A conditional costs its condition plus the costlier of
// its branches, so an arm has one path per combination of branches that
// call different functions on the tail.
type Equation struct {
	Decl  *core.Decl
	Param int // the list parameter it matches on
	Nil   int64
	Cons  []Path
	// Unbounded names a call the analysis cannot size: an analyzed
	// function applied to a list other than the tail (its length is not
	// known from the input's).
	Unbounded string
}

// Equations derives the cost recurrences of the module's list-recursive
// functions from their CORE: a function whose body matches on a List
// parameter; the cost of an arm counts its primitive operations, calls
// and constructor applications (one each), except the calls that pass the
// matched list's tail as a callee's list argument, which contribute that
// callee's cost on a list one shorter.
func Equations(v *domains.View) []Equation {
	var cands []*core.Decl
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind == "fn" && d.Body != nil && !strings.Contains(d.Name, "::") && listParam(d) >= 0 {
			cands = append(cands, d)
		}
	}
	names := map[string]int{}
	for _, d := range cands {
		names[d.Name] = listParam(d)
	}
	var out []Equation
	for _, d := range cands {
		eq := Equation{Decl: d, Param: listParam(d)}
		for _, c := range d.Body.Cases {
			if c.Pattern == nil || c.Pattern.Kind != core.PatCtor {
				continue
			}
			switch short(c.Pattern.Name) {
			case "Nil":
				a := analysis{fns: names, unbounded: &eq.Unbounded}
				for _, p := range a.paths(c.Body) {
					eq.Nil = max(eq.Nil, p.Cost)
				}
			case "Cons":
				args := c.Pattern.Args
				if c.Pattern.Implicit <= len(args) {
					args = args[c.Pattern.Implicit:]
				}
				a := analysis{fns: names, unbounded: &eq.Unbounded}
				if len(args) == 2 && args[1] != nil && args[1].Kind == core.PatVar {
					a.tail = args[1].Name
				}
				eq.Cons = a.paths(c.Body)
			}
		}
		out = append(out, eq)
	}
	return out
}

// listParam is the List parameter the body matches on, or -1.
func listParam(d *core.Decl) int {
	if d.Body.Kind != core.KMatch || len(d.Body.Args) != 1 || d.Body.Args[0].Kind != core.KVar {
		return -1
	}
	for i, p := range d.Params {
		if p != nil && p.Name == d.Body.Args[0].Name && p.Type != nil {
			if b, _ := base(p.Type); b != nil && short(headName(b)) == "List" {
				return i
			}
		}
	}
	return -1
}

func headName(t *core.Term) string {
	for t != nil && t.Kind == core.KApp && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil {
		return ""
	}
	return t.Name
}

// analysis computes the paths of an arm's body.
type analysis struct {
	tail      string
	fns       map[string]int
	unbounded *string
}

// paths is the set of ways through t: sequential parts add their costs
// and calls, the branches of a conditional or match are alternatives. Of
// two paths with the same calls only the costlier is kept, so the set
// stays as small as the distinct call combinations.
func (a analysis) paths(t *core.Term) []Path {
	if t == nil {
		return []Path{{}}
	}
	switch t.Kind {
	case core.KIf:
		if len(t.Args) == 3 {
			return seq(a.paths(t.Args[0]), alt(a.paths(t.Args[1]), a.paths(t.Args[2])))
		}
	case core.KMatch:
		ps := []Path{{}}
		for _, s := range t.Args {
			ps = seq(ps, a.paths(s))
		}
		var arms []Path
		for _, c := range t.Cases {
			arms = alt(arms, a.paths(c.Body))
		}
		if arms == nil {
			return ps
		}
		return seq(ps, arms)
	}
	ps := []Path{{}}
	switch t.Kind {
	case core.KPrim:
		ps[0].Cost++
	case core.KApp:
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			head := t.Args[0].Name
			if k, ok := a.fns[head]; ok {
				var rt []*core.Term
				for _, x := range t.Args[1:] {
					if !x.IsType() {
						rt = append(rt, x)
					}
				}
				if a.tail != "" && k < len(rt) && rt[k].Kind == core.KVar && rt[k].Name == a.tail {
					ps[0].Calls = []string{head}
					for i, x := range rt {
						if i != k {
							ps = seq(ps, a.paths(x))
						}
					}
					return ps
				}
				if *a.unbounded == "" {
					*a.unbounded = head + " is applied to a list whose length the analysis does not know"
				}
			}
			ps[0].Cost++
		}
	}
	for _, x := range t.Args {
		if !x.IsType() {
			ps = seq(ps, a.paths(x))
		}
	}
	for _, c := range t.Cases {
		ps = seq(ps, a.paths(c.Body))
	}
	return ps
}

// seq is every path of xs followed by every path of ys.
func seq(xs, ys []Path) []Path {
	var out []Path
	for _, x := range xs {
		for _, y := range ys {
			calls := append(slices.Clone(x.Calls), y.Calls...)
			sort.Strings(calls)
			out = alt(out, []Path{{Cost: x.Cost + y.Cost, Calls: calls}})
		}
	}
	return out
}

// alt is the union of two path sets, keeping the costlier of two paths
// with the same calls.
func alt(xs, ys []Path) []Path {
	out := slices.Clone(xs)
next:
	for _, y := range ys {
		for i := range out {
			if slices.Equal(out[i].Calls, y.Calls) {
				out[i].Cost = max(out[i].Cost, y.Cost)
				continue next
			}
		}
		out = append(out, y)
	}
	return out
}

// Infer derives a potential for each function (aara-infer): a polynomial
// in the input list's length n, in the binomial basis of univariate AARA
// potentials (Hoffmann & Hofmann), cost(n) ≤ Σ cᵢ·C(n, i). Since every
// C(n, i) is non-negative, a potential that covers each path coefficient
// by coefficient covers their maximum:
//
//   - q₀ ≥ the Nil arm's cost;
//   - a path that calls the function itself once on the tail needs
//     ΔΦ(n) = Φ(n) − Φ(n−1) ≥ its cost plus its other callees' potentials
//     at n−1, and ΔC(n, i+1) = C(n−1, i), so q_{i+1} ≥ that sum's i-th
//     coefficient;
//   - a path that does not call the function itself needs Φ(n) ≥ its cost
//     plus its callees' potentials at n−1 ≤ at n, so q_i ≥ that sum's i-th
//     coefficient.
//
// The bound is then checked against the recurrence's worst case at every
// length up to 24. Functions with an unbounded call or calling one, a path
// calling themselves twice on the tail (exponential cost), or callees in
// a cycle get no bound: their names map to the reason in the second
// result.
func Infer(eqs []Equation) (map[string][]int64, map[string]string, error) {
	byName := map[string]*Equation{}
	for i := range eqs {
		byName[eqs[i].Decl.Name] = &eqs[i]
	}
	bounds := map[string][]int64{}
	unbounded := map[string]string{}
	state := map[string]int{} // 1 in progress, 2 done
	var solve func(f string) bool
	solve = func(f string) bool {
		switch state[f] {
		case 1:
			unbounded[f] = "its cost recurrence is mutually recursive on the same list"
			return false
		case 2:
			return unbounded[f] == ""
		}
		state[f] = 1
		defer func() { state[f] = 2 }()
		e := byName[f]
		if e.Unbounded != "" {
			unbounded[f] = e.Unbounded
			return false
		}
		q := []int64{e.Nil}
		for _, p := range e.Cons {
			self := 0
			sum := []int64{p.Cost}
			for _, g := range p.Calls {
				if g == f {
					self++
					continue
				}
				if !solve(g) {
					if unbounded[f] == "" {
						unbounded[f] = "it calls " + g + ", which has no bound"
					}
					return false
				}
				sum = addPoly(sum, bounds[g])
			}
			switch self {
			case 0:
				q = maxPoly(q, sum)
			case 1:
				q = maxPoly(q, append([]int64{0}, sum...))
			default:
				unbounded[f] = fmt.Sprintf("a path calls %s %d times on the tail: its cost is exponential in the length", f, self)
				return false
			}
		}
		for len(q) > 1 && q[len(q)-1] == 0 {
			q = q[:len(q)-1]
		}
		bounds[f] = q
		return true
	}
	names := make([]string, 0, len(eqs))
	for _, e := range eqs {
		names = append(names, e.Decl.Name)
	}
	sort.Strings(names)
	for _, f := range names {
		solve(f)
	}
	worst := map[string][]int64{}
	for _, f := range names {
		if _, ok := bounds[f]; !ok {
			continue
		}
		vals := worstCase(byName, worst, f)
		for n, c := range vals {
			if p := evalBinomial(bounds[f], n); p < c {
				return nil, nil, fmt.Errorf("types: the potential %v of %s gives %d at length %d, below its worst-case cost %d", bounds[f], f, p, n, c)
			}
		}
	}
	return bounds, unbounded, nil
}

// worstCase is f's worst-case cost at lengths 0…24 from its recurrence;
// f and its callees are bounded, so the recursion is well-founded.
func worstCase(eqs map[string]*Equation, memo map[string][]int64, f string) []int64 {
	if v, ok := memo[f]; ok {
		return v
	}
	const N = 24
	e := eqs[f]
	vals := make([]int64, N+1)
	vals[0] = e.Nil
	callees := map[string][]int64{}
	for _, p := range e.Cons {
		for _, g := range p.Calls {
			if g != f && callees[g] == nil {
				callees[g] = worstCase(eqs, memo, g)
			}
		}
	}
	for n := 1; n <= N; n++ {
		for _, p := range e.Cons {
			c := p.Cost
			for _, g := range p.Calls {
				if g == f {
					c += vals[n-1]
				} else {
					c += callees[g][n-1]
				}
			}
			vals[n] = max(vals[n], c)
		}
	}
	memo[f] = vals
	return vals
}

func addPoly(a, b []int64) []int64 {
	out := make([]int64, max(len(a), len(b)))
	for i := range out {
		if i < len(a) {
			out[i] += a[i]
		}
		if i < len(b) {
			out[i] += b[i]
		}
	}
	return out
}

func maxPoly(a, b []int64) []int64 {
	out := make([]int64, max(len(a), len(b)))
	for i := range out {
		if i < len(a) {
			out[i] = a[i]
		}
		if i < len(b) {
			out[i] = max(out[i], b[i])
		}
	}
	return out
}

// evalBinomial is Σ cᵢ·C(n, i).
func evalBinomial(cs []int64, n int) int64 {
	var p, binom int64 = 0, 1
	for i, c := range cs {
		if i > 0 {
			binom = binom * int64(n-i+1) / int64(i)
		}
		p += c * binom
	}
	return p
}
