// Package poly implements the polyhedral passes of §13.1 on HILANG loop
// nests. A loop is a total recursive function over one array whose index
// parameter counts up to an affine bound:
//
//	@[poly]
//	total fn rows (1 a : Array Int) (i : Int) (n : Int) : Array Int
//	  = if n ≤ i then a else rows (cols a i 0 n) (i + 1) n
//
// its step is either an inner loop called with affine arguments or one
// statement `array_set a w e` whose subscript w and reads `array_get a r`
// in e are affine in the parameters and indices. Extract lifts such nests
// from CORE (poly-lift); Legal decides a schedule — interchange, skewing or
// rectangular tiling of the outer two loops — for every value of the
// parameters as emptiness of dependence polyhedra by the Omega test
// (Feautrier 1992; Pluto's tiling-legality condition, Bondhugula et al.,
// PLDI 2008) (poly-schedule); Code rewrites the nest in CORE to run in the
// scheduled order (poly-extract), validated by executing both orders.
package poly

import (
	"fmt"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
	"hilang/internal/presburger"
)

// DiagCode is the diagnostic code of the polyhedral passes.
const DiagCode = "domain-poly"

// Loop is one loop of a nest: Var runs over [Lo, Hi).
type Loop struct {
	Var    string
	Lo, Hi Aff
	Fn     string  // the loop function
	Span   ir.Span // its body
}

// Access is one array access: the cell at Index (one subscript per
// dimension) of the nest's array.
type Access struct {
	Index []Aff
	Span  ir.Span
}

// ScheduleKind is a loop transformation.
type ScheduleKind uint8

const (
	Identity ScheduleKind = iota
	Interchange
	Skew
	Tile
)

// Schedule is a transformation of the outer two loops: identity,
// interchange (i, j) → (j, i), skewing (i, j) → (i, i + j), or tiling by
// Size × Size tiles (⌊(i − lo_i)/b⌋, ⌊(j − lo_j)/b⌋, i, j).
type Schedule struct {
	Kind ScheduleKind
	Size int64 // Tile
}

func (s Schedule) String() string {
	switch s.Kind {
	case Interchange:
		return "interchange"
	case Skew:
		return "skew"
	case Tile:
		return "tile:" + strconv.FormatInt(s.Size, 10)
	}
	return "identity"
}

// Nest is a lifted loop nest.
type Nest struct {
	Decl   string // the outermost loop function
	Span   ir.Span
	Array  string   // the array parameter's name
	Params []string // symbolic parameters, sorted
	// Sample is a parameter assignment the domain is measured at: the
	// arguments of a call with constant arguments, if there is one.
	Sample map[string]int64
	Loops  []Loop
	Write  Access
	Reads  []Access
	// Context is what the refinements of the outermost function's
	// parameters and its preconditions say about the parameters (proved
	// at every call): the facts legality is decided under.
	Context []Fact
	// Requested is the schedule `@[poly(…)]` names, if any.
	Requested *Schedule
	code      *nestCode
}

// Fact is Aff ≥ 0, or Aff = 0 when Eq.
type Fact struct {
	Aff Aff
	Eq  bool
}

func (f Fact) holds(env map[string]int64) bool {
	x := f.Aff.eval(env)
	return x == 0 || !f.Eq && x > 0
}

func (f Fact) String() string {
	if f.Eq {
		return f.Aff.String() + " = 0"
	}
	return f.Aff.String() + " ≥ 0"
}

// env is the parameters of an assignment and the indices of a point.
func (n *Nest) env(params map[string]int64, pt []int64) map[string]int64 {
	env := make(map[string]int64, len(params)+len(pt))
	for k, v := range params {
		env[k] = v
	}
	for i, x := range pt {
		env[n.Loops[i].Var] = x
	}
	return env
}

// Points enumerates the iteration domain at the parameters in original
// lexicographic order, stopping after limit points (limit < 0: all).
func (n *Nest) Points(params map[string]int64, limit int) [][]int64 {
	var out [][]int64
	env := n.env(params, nil)
	cur := make([]int64, 0, len(n.Loops))
	var rec func(d int) bool
	rec = func(d int) bool {
		if d == len(n.Loops) {
			out = append(out, slices.Clone(cur))
			return limit < 0 || len(out) < limit
		}
		l := n.Loops[d]
		for x, hi := l.Lo.eval(env), l.Hi.eval(env); x < hi; x++ {
			env[l.Var] = x
			cur = append(cur, x)
			ok := rec(d + 1)
			cur = cur[:d]
			if !ok {
				return false
			}
		}
		delete(env, l.Var)
		return true
	}
	rec(0)
	return out
}

// Size counts the iteration domain at the parameters.
func (n *Nest) Size(params map[string]int64) int64 {
	env := n.env(params, nil)
	var rec func(d int) int64
	rec = func(d int) int64 {
		if d == len(n.Loops) {
			return 1
		}
		l := n.Loops[d]
		lo, hi := l.Lo.eval(env), l.Hi.eval(env)
		if d == len(n.Loops)-1 {
			return max(hi-lo, 0)
		}
		var s int64
		for x := lo; x < hi; x++ {
			env[l.Var] = x
			s += rec(d + 1)
		}
		delete(env, l.Var)
		return s
	}
	return rec(0)
}

// cell is the cell an access touches at a point, as a map key.
func (n *Nest) cell(a Access, params map[string]int64, pt []int64) string {
	env := n.env(params, pt)
	key := make([]byte, 0, 8*len(a.Index))
	for _, ix := range a.Index {
		key = strconv.AppendInt(key, ix.eval(env), 10)
		key = append(key, ',')
	}
	return string(key)
}

// validation is the parameter assignment validation and dependence
// enumeration run at: the sample with every value clamped to [−k, k] for
// the least k ∈ {16, 32, …} that satisfies the context with at most 2¹⁸
// points, else the sample itself.
func (n *Nest) validation() map[string]int64 {
	for k := int64(16); k <= 1<<12; k *= 2 {
		out := make(map[string]int64, len(n.Sample))
		for p, v := range n.Sample {
			out[p] = min(max(v, -k), k)
		}
		if n.satisfies(out) && n.Size(out) <= 1<<18 {
			return out
		}
	}
	return n.Sample
}

// satisfies reports whether a parameter assignment satisfies the context.
func (n *Nest) satisfies(params map[string]int64) bool {
	for _, f := range n.Context {
		if !f.holds(params) {
			return false
		}
	}
	return true
}

// Dependences enumerates the distinct dependence distance vectors at the
// validation parameters: pairs of iterations touching the same cell with
// at least one write (flow, anti and output dependences), source first.
func (n *Nest) Dependences() [][]int64 {
	params := n.validation()
	pts := n.Points(params, -1)
	writes := map[string][]int{}
	reads := map[string][]int{}
	for i, p := range pts {
		w := n.cell(n.Write, params, p)
		writes[w] = append(writes[w], i)
		for _, r := range n.Reads {
			c := n.cell(r, params, p)
			reads[c] = append(reads[c], i)
		}
	}
	seen := map[string]bool{}
	var out [][]int64
	add := func(a, b int) {
		if a == b {
			return
		}
		if a > b {
			a, b = b, a
		}
		d := make([]int64, len(pts[a]))
		for k := range d {
			d[k] = pts[b][k] - pts[a][k]
		}
		if k := fmt.Sprint(d); !seen[k] {
			seen[k] = true
			out = append(out, d)
		}
	}
	for c, ws := range writes {
		for _, w := range ws {
			for _, w2 := range ws {
				add(w, w2)
			}
			for _, r := range reads[c] {
				add(w, r)
			}
		}
	}
	slices.SortFunc(out, func(a, b []int64) int { return slices.Compare(a, b) })
	return out
}

func lexPositive(d []int64) bool {
	for _, x := range d {
		if x > 0 {
			return true
		}
		if x < 0 {
			return false
		}
	}
	return false
}

// floorDiv is ⌊x/b⌋ for b > 0.
func floorDiv(x, b int64) int64 {
	q := x / b
	if x%b != 0 && x < 0 {
		q--
	}
	return q
}

// Time maps a point to its time vector under s at the parameters.
func (n *Nest) Time(s Schedule, params map[string]int64, p []int64) []int64 {
	if len(p) < 2 || s.Kind == Identity {
		return p
	}
	i, j := p[0], p[1]
	rest := p[2:]
	switch s.Kind {
	case Interchange:
		return append([]int64{j, i}, rest...)
	case Skew:
		return append([]int64{i, i + j}, rest...)
	}
	env := n.env(params, p)
	ti := floorDiv(i-n.Loops[0].Lo.eval(env), s.Size)
	tj := floorDiv(j-n.Loops[1].Lo.eval(env), s.Size)
	return append([]int64{ti, tj, i, j}, rest...)
}

// Legal decides a schedule's legality for every value of the parameters
// (poly-schedule): no two iterations touching the same cell, at least one
// of them writing, may have their order reversed (or merged) by the
// schedule. Each case — which accesses, at which loop level the source
// precedes the sink, at which level the new time order fails — is a
// conjunction of affine constraints over the parameters and both
// iteration vectors (with the quotients of tiling as existential
// variables), decided exactly by the Omega test. A schedule is legal only
// when every case is unsatisfiable. The error is a diagnostic at the
// statement.
func (n *Nest) Legal(s Schedule) error {
	d := len(n.Loops)
	if s.Kind != Identity && d < 2 {
		return domains.Diagnostic(DiagCode, n.Span, "%s: %s needs a nest of two loops", n.Decl, s)
	}
	if s.Kind == Tile && s.Size < 1 {
		return domains.Diagnostic(DiagCode, n.Span, "%s: tile size %d is not positive", n.Decl, s.Size)
	}
	sp := newSpace(n)
	src, snk := sp.iteration(), sp.iteration()
	type pair struct{ from, to Access }
	pairs := []pair{{n.Write, n.Write}}
	for _, r := range n.Reads {
		pairs = append(pairs, pair{n.Write, r}, pair{r, n.Write})
	}
	tsrc, tsnk := sp.schedule(s, src), sp.schedule(s, snk)
	for _, pr := range pairs {
		for level := range d {
			for fail := 0; fail <= len(tsrc); fail++ {
				var cons []presburger.Constraint
				for _, f := range n.Context {
					cons = append(cons, sp.row(sp.expr(f.Aff, src), f.Eq))
				}
				cons = append(cons, sp.domain(src)...)
				cons = append(cons, sp.domain(snk)...)
				cons = append(cons, sp.tiles...)
				for k, ix := range pr.from.Index {
					cons = append(cons, sp.eq(sp.expr(ix, src), sp.expr(pr.to.Index[k], snk)))
				}
				// The source runs first: equal outer indices, then a
				// strictly smaller one at level.
				for k := range level {
					cons = append(cons, sp.eq(src.at(k), snk.at(k)))
				}
				cons = append(cons, sp.less(src.at(level), snk.at(level)))
				// The new order does not put the sink after the source:
				// equal times (fail = len), or equal up to fail and
				// earlier there.
				for k := range min(fail, len(tsrc)) {
					cons = append(cons, sp.eq(tsrc[k], tsnk[k]))
				}
				if fail < len(tsrc) {
					cons = append(cons, sp.less(tsnk[fail], tsrc[fail]))
				}
				ok, err := presburger.Problem{Vars: sp.vars, Cons: cons}.Satisfiable()
				if err != nil {
					return domains.Diagnostic(DiagCode, pr.to.Span, "%s: %s: %v", n.Decl, s, err)
				}
				if ok {
					return domains.Diagnostic(DiagCode, pr.to.Span, "%s: %s reverses a dependence of this access on the write at loop level %d (for some parameter values)",
						n.Decl, s, level)
				}
			}
		}
	}
	return nil
}

// space numbers the variables of a nest's dependence problems.
type space struct {
	n     *Nest
	vars  int
	index map[string]int // parameter → variable
	tiles []presburger.Constraint
}

// affExpr is Σ coef·var + c over a space's variables.
type affExpr struct {
	coef map[int]int64
	c    int64
}

// iterVec is one iteration vector: loop k's index is variable vars[k].
type iterVec struct{ vars []int }

func (v iterVec) at(k int) affExpr { return affExpr{coef: map[int]int64{v.vars[k]: 1}} }

func newSpace(n *Nest) *space {
	sp := &space{n: n, index: map[string]int{}}
	for _, p := range n.Params {
		sp.index[p] = sp.fresh()
	}
	return sp
}

func (sp *space) fresh() int {
	sp.vars++
	return sp.vars - 1
}

func (sp *space) iteration() iterVec {
	v := iterVec{}
	for range sp.n.Loops {
		v.vars = append(v.vars, sp.fresh())
	}
	return v
}

// expr is an affine form over parameters and the indices of it.
func (sp *space) expr(a Aff, it iterVec) affExpr {
	out := affExpr{coef: map[int]int64{}, c: a.Const}
	for name, k := range a.Coef {
		if v, ok := sp.index[name]; ok {
			out.coef[v] += k
			continue
		}
		for l, loop := range sp.n.Loops {
			if loop.Var == name {
				out.coef[it.vars[l]] += k
			}
		}
	}
	return out
}

func (sp *space) row(e affExpr, eq bool) presburger.Constraint {
	c := presburger.Constraint{Coef: make([]int64, sp.vars), Const: e.c, Eq: eq}
	for v, k := range e.coef {
		c.Coef[v] += k
	}
	return c
}

func sub(a, b affExpr) affExpr {
	out := affExpr{coef: map[int]int64{}, c: a.c - b.c}
	for v, k := range a.coef {
		out.coef[v] += k
	}
	for v, k := range b.coef {
		out.coef[v] -= k
	}
	return out
}

// eq is a = b; less is a < b, that is b − a − 1 ≥ 0.
func (sp *space) eq(a, b affExpr) presburger.Constraint { return sp.row(sub(a, b), true) }
func (sp *space) less(a, b affExpr) presburger.Constraint {
	d := sub(b, a)
	d.c--
	return sp.row(d, false)
}

// domain bounds every index of it: lo ≤ x < hi.
func (sp *space) domain(it iterVec) []presburger.Constraint {
	var out []presburger.Constraint
	for k, l := range sp.n.Loops {
		x := it.at(k)
		out = append(out,
			sp.row(sub(x, sp.expr(l.Lo, it)), false),
			sp.less(x, sp.expr(l.Hi, it)))
	}
	return out
}

// schedule maps an iteration vector to its time vector under s; tiling
// introduces the quotients ⌊(i − lo_i)/b⌋, ⌊(j − lo_j)/b⌋ as variables q
// with b·q ≤ x − lo ≤ b·q + b − 1, recorded in tiles.
func (sp *space) schedule(s Schedule, it iterVec) []affExpr {
	var out []affExpr
	for k := range it.vars {
		out = append(out, it.at(k))
	}
	if len(it.vars) < 2 {
		return out
	}
	i, j := it.at(0), it.at(1)
	rest := out[2:]
	switch s.Kind {
	case Interchange:
		return append([]affExpr{j, i}, rest...)
	case Skew:
		return append([]affExpr{i, {coef: map[int]int64{it.vars[0]: 1, it.vars[1]: 1}}}, rest...)
	case Tile:
		b := s.Size
		quotient := func(x affExpr, lo Aff) affExpr {
			off := sub(x, sp.expr(lo, it))
			q := sp.fresh()
			qe := affExpr{coef: map[int]int64{q: b}}
			hi := qe
			hi.c = b - 1
			sp.tiles = append(sp.tiles, sp.row(sub(off, qe), false), sp.row(sub(hi, off), false))
			return affExpr{coef: map[int]int64{q: 1}}
		}
		return append([]affExpr{quotient(i, sp.n.Loops[0].Lo), quotient(j, sp.n.Loops[1].Lo), i, j}, rest...)
	}
	return out
}

// Execute runs the nest in the given order on deterministic initial
// memory and returns the final memory: the reference semantics of the
// statement's access pattern (the written cell becomes a function of the
// cells read, in order).
func (n *Nest) Execute(params map[string]int64, order [][]int64) map[string]int64 {
	mem := map[string]int64{}
	get := func(c string) int64 {
		if v, ok := mem[c]; ok {
			return v
		}
		var h int64 = 7
		for _, ch := range c {
			h = h*31 + int64(ch)
		}
		return h % 97
	}
	for _, p := range order {
		var v int64
		for _, r := range n.Reads {
			v = v*3 + get(n.cell(r, params, p))
		}
		mem[n.cell(n.Write, params, p)] = v + 1
	}
	return mem
}

// Order is the domain at the parameters sorted by time under s.
func (n *Nest) Order(s Schedule, params map[string]int64) [][]int64 {
	pts := n.Points(params, -1)
	type timed struct{ t, p []int64 }
	ts := make([]timed, len(pts))
	for i, p := range pts {
		ts[i] = timed{n.Time(s, params, p), p}
	}
	slices.SortStableFunc(ts, func(a, b timed) int { return slices.Compare(a.t, b.t) })
	out := make([][]int64, len(ts))
	for i, x := range ts {
		out[i] = x.p
	}
	return out
}

// Validate executes the nest in its original and its scheduled order at
// the validation parameters; the final memories must agree.
func (n *Nest) Validate(s Schedule) error {
	params := n.validation()
	want := n.Execute(params, n.Points(params, -1))
	got := n.Execute(params, n.Order(s, params))
	if len(want) != len(got) {
		return fmt.Errorf("poly: %s: %s changes the cells written", n.Decl, s)
	}
	for c, v := range want {
		if got[c] != v {
			return fmt.Errorf("poly: %s: %s changes cell %s at parameters %v", n.Decl, s, c, params)
		}
	}
	return nil
}

// strideCost scores the innermost loop of a schedule for locality: per
// access, the distance in cells between consecutive innermost iterations
// (0 for an invariant access), so stride-1 inner loops cost least.
func (n *Nest) strideCost(s Schedule) int64 {
	inner := n.Loops[len(n.Loops)-1].Var
	if len(n.Loops) == 2 && s.Kind == Interchange {
		inner = n.Loops[0].Var
	}
	var cost int64
	for _, a := range append([]Access{n.Write}, n.Reads...) {
		if len(a.Index) > 0 {
			c := a.Index[len(a.Index)-1].Coef[inner]
			cost += max(c, -c)
		}
	}
	return cost
}

// Choose selects the schedule to run: the requested one, or else
// interchange when it is legal, can be generated and gives the innermost
// loop a smaller stride.
func (n *Nest) Choose() (Schedule, error) {
	if n.Requested != nil {
		s := *n.Requested
		if err := n.Legal(s); err != nil {
			return s, err
		}
		if err := n.generatable(s); err != nil {
			return s, err
		}
		return s, nil
	}
	best := Schedule{Kind: Identity}
	if len(n.Loops) < 2 {
		return best, nil
	}
	s := Schedule{Kind: Interchange}
	if n.strideCost(s) < n.strideCost(best) && n.Legal(s) == nil && n.generatable(s) == nil {
		best = s
	}
	return best, nil
}

// generatable reports whether Code can generate s: the outer two loops
// must be rectangular (the inner bounds do not use the outer index) to be
// interchanged or tiled.
func (n *Nest) generatable(s Schedule) error {
	if s.Kind != Interchange && s.Kind != Tile {
		return nil
	}
	l := n.Loops[1]
	if l.Lo.uses(n.Loops[0].Var) || l.Hi.uses(n.Loops[0].Var) {
		return domains.Diagnostic(DiagCode, l.Span, "%s: the bounds of loop %s depend on %s: only rectangular loops are %sd",
			n.Decl, l.Var, n.Loops[0].Var, map[ScheduleKind]string{Interchange: "interchange", Tile: "tile"}[s.Kind])
	}
	return nil
}

// isArrayType reports the Array type.
func isArrayType(t *core.Term) bool { return t != nil && t.Kind == core.KCon && t.Name == "Array" }
